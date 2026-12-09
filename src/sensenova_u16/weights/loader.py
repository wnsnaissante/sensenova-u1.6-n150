"""Load one expert at a time, packing each TT layer before reading the next.

TT fuses Q/K/V by default. Set KTT_FUSED_QKV=0 or KTT_FUSED_LINEAR=0 to keep them separate.
"""

import gc
import json
import logging
import os
from collections.abc import Callable, KeysView
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from typing import Self

import torch
from safetensors import safe_open
from torch import Tensor, nn

from ..model import GenerationBackbone, SenseNovaU16Config, UnderstandingBackbone
from ..model.attention import fuse_qkv_linear
from .lora import LoRAMerger


def resolve_checkpoint_dir(model_id_or_path: str | Path, *, download: bool = False) -> Path:
    """Resolve a local file/directory, or opt into a Hub snapshot with download=True."""
    path = Path(model_id_or_path).expanduser()
    if path.exists():
        return path
    if not download:
        raise FileNotFoundError(f"checkpoint {path} does not exist locally")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=str(model_id_or_path),
        allow_patterns=[
            "*.safetensors", "model.safetensors.index.json", "config.json",
            "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
            "added_tokens.json", "special_tokens_map.json",
        ],
    ))


class CheckpointIndex:
    """CPU tensor lookup with one lazily opened handle per visited shard. Use with 'with'."""

    def __init__(self, checkpoint: str | Path) -> None:
        path = resolve_checkpoint_dir(checkpoint)
        if path.is_dir():
            index = path / "model.safetensors.index.json"
            if index.is_file():
                path = index
            else:
                files = list(path.glob("*.safetensors"))
                if len(files) != 1:
                    raise ValueError(f"expected one safetensors file or model.safetensors.index.json in {path}")
                path = files[0]
        self.root = path.parent
        self._handles: dict[str, safe_open] = {}
        self._stack = ExitStack()
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt", device="cpu") as handle:
                self._weight_map = dict.fromkeys(handle.keys(), path.name)
        elif path.name.endswith(".safetensors.index.json"):
            self._weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
            for shard in set(self._weight_map.values()):
                if Path(shard).is_absolute() or ".." in Path(shard).parts:
                    raise ValueError(f"expected a relative checkpoint shard path, got {shard!r}")
        else:
            raise ValueError(f"unrecognized safetensors checkpoint: {path}")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()
        self._handles.clear()

    def keys(self) -> KeysView[str]:
        return self._weight_map.keys()

    def shard_for_key(self, key: str) -> str:
        """Return the relative shard path for a key without opening the shard."""
        return self._weight_map[key]

    def get_tensor(self, key: str) -> Tensor:
        shard = self.shard_for_key(key)
        if shard not in self._handles:
            self._handles[shard] = self._stack.enter_context(
                safe_open(self.root / shard, framework="pt", device="cpu")
            )
        return self._handles[shard].get_tensor(key)


def _load_weights(
    module: nn.Module, prefix: str, index: CheckpointIndex, device: torch.device,
    dtype: torch.dtype, merge: Callable[[str, Tensor], Tensor] | None,
) -> None:
    state = {}
    for name, expected in module.state_dict().items():
        key = f"{prefix}.{name}"
        weight = index.get_tensor(key)
        if weight.shape != expected.shape:
            raise ValueError(f"{key}: expected shape {expected.shape}, found {weight.shape}")
        if merge is not None:
            weight = merge(key, weight)
        if weight.is_floating_point():
            weight = weight.to(dtype=dtype)
        state[name] = weight.to(device=device)
    module.load_state_dict(state, strict=True, assign=True)


def _load_branch[T: (UnderstandingBackbone, GenerationBackbone)](
    branch_type: type[T], checkpoint: str | Path, config: SenseNovaU16Config | None, *,
    device: str | torch.device, quant: str | None, dtype: torch.dtype,
    lora: LoRAMerger | str | Path | None, repeat_kv: bool, fused_qk_rope: bool,
    keep_embed_on_cpu: bool = True, load_lm_head: bool = False, quantize_lm_head: bool = True,
) -> T:
    if quant not in (None, "bf16", "bfp8", "bfp4"):
        raise ValueError(f"unknown weight format {quant!r}")
    # Kohaku registers the device type on import. A string selects a single chip,
    # while an already opened kohakutt.device()/mesh() can be passed directly.
    if isinstance(device, str) and device.split(":")[0] == "tt":
        import kohakutt

        device = kohakutt.device(torch.device(device).index or 0)
    device = torch.device(device)
    pack = None
    if device.type == "tt" and quant in ("bfp8", "bfp4"):
        from kohakutt import block_float_linears

        if dtype != torch.bfloat16:
            raise ValueError("TT block-float conversion requires BF16 weights")
        pack = block_float_linears

    with ExitStack() as stack:
        index = stack.enter_context(CheckpointIndex(checkpoint))
        if config is None:
            config_path = index.root / "config.json"
            config = (
                SenseNovaU16Config.from_hf_config_json(config_path)
                if config_path.is_file() else SenseNovaU16Config()
            )
        merger = LoRAMerger(lora) if isinstance(lora, (str, Path)) else lora
        merge = stack.enter_context(merger.reader()) if merger is not None else None
        with torch.device("meta"):
            branch = branch_type(config, repeat_kv=repeat_kv).requires_grad_(False).eval()

        def load(module: nn.Module, name: str, destination: torch.device = device) -> None:
            _load_weights(module, name, index, destination, dtype, merge)

        model = branch.language_model.model
        if isinstance(branch, UnderstandingBackbone):
            embed_device = torch.device("cpu") if keep_embed_on_cpu else device
            load(model.embed_tokens, "language_model.model.embed_tokens", embed_device)
            # Pack the largest linear while there is still room for its BF16 transpose.
            if load_lm_head:
                head = branch.language_model.lm_head
                load(head, "language_model.lm_head")
                if pack is not None and quantize_lm_head:
                    pack(head, quant)
            else:
                branch.language_model.lm_head = None
            load(branch.vision_model, "vision_model")
            load(model.norm, "language_model.model.norm")
        else:
            load(model.norm_mot_gen, "language_model.model.norm_mot_gen")
            for name, module in branch.fm_modules.items():
                load(module, f"fm_modules.{name}")

        fuse_rope = (fused_qk_rope and device.type == "tt" and dtype == torch.bfloat16
                     and config.head_dim == 128 and os.environ.get("KTT_FUSED_QK_ROPE") != "0")
        fuse_qkv = (device.type == "tt" and os.environ.get("KTT_FUSED_QKV") != "0"
                    and os.environ.get("KTT_FUSED_LINEAR") != "0")
        for i, layer in enumerate(model.layers):
            name = f"language_model.model.layers.{i}"
            if fuse_rope or fuse_qkv:
                load(layer, name, torch.device("cpu"))
                if fuse_rope:
                    from ..model.fused_qk_rope import prepare_fused_qk_rope

                    prepare_fused_qk_rope(layer.self_attn)
                if fuse_qkv:
                    fuse_qkv_linear(layer.self_attn)
                layer.to(device=device)
            else:
                load(layer, name)
            if pack is not None:
                pack(layer, quant)

        if merger is not None:
            logging.getLogger(__name__).info(
                "LoRA targets matched: %d; unmatched: %s",
                len(merger.matched_targets), sorted(merger.unmatched_targets),
            )
    return branch


def load_understanding_branch(
    checkpoint: str | Path, config: SenseNovaU16Config | None = None, *,
    device: str | torch.device = "tt:0", quant: str | None = "bfp8", dtype: torch.dtype = torch.bfloat16,
    lora: LoRAMerger | str | Path | None = None, keep_embed_on_cpu: bool = True,
    load_lm_head: bool = False, quantize_lm_head: bool = True, repeat_kv: bool = False,
    fused_qk_rope: bool = True,
) -> UnderstandingBackbone:
    """Load a local checkpoint for prefix prefill. Enable load_lm_head for text logits.

    BFP formats apply only on TT. Pass a LoRAMerger to set the scale or inspect matches.
    Set KTT_FUSED_QK_ROPE=0 to disable the fused TT kernel for both branches.
    """
    return _load_branch(
        UnderstandingBackbone, checkpoint, config, device=device, quant=quant, dtype=dtype,
        lora=lora, keep_embed_on_cpu=keep_embed_on_cpu, load_lm_head=load_lm_head,
        quantize_lm_head=quantize_lm_head, repeat_kv=repeat_kv, fused_qk_rope=fused_qk_rope,
    )


def load_generation_branch(
    checkpoint: str | Path, config: SenseNovaU16Config | None = None, *,
    device: str | torch.device = "tt:0", quant: str | None = "bfp8", dtype: torch.dtype = torch.bfloat16,
    lora: LoRAMerger | str | Path | None = None, repeat_kv: bool = False, fused_qk_rope: bool = True,
) -> GenerationBackbone:
    """Load the generation expert and flow-matching modules from a local checkpoint."""
    return _load_branch(
        GenerationBackbone, checkpoint, config, device=device, quant=quant, dtype=dtype,
        lora=lora, repeat_kv=repeat_kv, fused_qk_rope=fused_qk_rope,
    )


def unload_branch(module: nn.Module, device: str | torch.device | None = None) -> None:
    """Release branch-owned parameters and buffers in place. Caller-owned KV caches survive."""
    if isinstance(module, GenerationBackbone):
        module._fused_rope_cache.clear()
    if device is None:
        device = next((t.device for t in chain(module.parameters(), module.buffers())
                       if t.device.type == "tt"), None)
    for child in module.modules():
        names = [name for name, _ in chain(
            child.named_parameters(recurse=False, remove_duplicate=False),
            child.named_buffers(recurse=False, remove_duplicate=False),
        )]
        for name in names:
            setattr(child, name, None)
    gc.collect()
    if device is not None and torch.device(device).type == "tt":
        import kohakutt

        kohakutt.synchronize(device)
