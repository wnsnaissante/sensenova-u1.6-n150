"""Offline regression tests for branch staging and LoRA merging."""

import json
import subprocess
import sys
import weakref
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from sensenova_u16.model import GenerationBackbone, SenseNovaU16Config, UnderstandingBackbone
from sensenova_u16.weights import (
    CheckpointIndex, LoRAMerger, load_generation_branch, load_understanding_branch,
    resolve_checkpoint_dir, unload_branch,
)


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(13)
    config = SenseNovaU16Config.tiny()
    understanding = UnderstandingBackbone(config).bfloat16().eval()
    generation = GenerationBackbone(config).bfloat16().eval()
    state = understanding.state_dict() | generation.state_dict()
    names = list(state)
    weight_map = {}
    for i in range(2):
        shard = f"shard-{i}.safetensors"
        shard_state = {name: state[name] for name in names[i::2]}
        save_file(shard_state, tmp_path / shard)
        weight_map.update(dict.fromkeys(shard_state, shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return tmp_path, config, understanding, generation


def assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_branches_and_prefix_cache(checkpoint):
    path, config, understanding, generation = checkpoint
    prefix = load_understanding_branch(path, config, device="cpu")
    text = load_understanding_branch(path, config, device="cpu", load_lm_head=True)
    image = load_generation_branch(path, config, device="cpu")
    assert prefix.language_model.lm_head is None
    assert prefix.language_model.model.embed_tokens.weight.device.type == "cpu"
    for loaded, reference in ((text, understanding), (image, generation)):
        assert_exact(loaded.state_dict(), reference.state_dict())
        assert not loaded.training
        assert all(not p.requires_grad for p in loaded.parameters())

    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        logits, cache = understanding(ids)
        assert_exact(text(ids), (logits, cache))
        empty_logits, headless_cache = prefix(ids)
        assert empty_logits is None
        assert_exact(headless_cache, cache)
        assert_exact(prefix(ids[:, :1], headless_cache)[1], text(ids[:, :1], cache)[1])
        pixels = torch.randn(1, 3, 32, 32).bfloat16()
        time = torch.tensor([0.25])
        assert_exact(image(pixels, time, headless_cache), generation(pixels, time, cache))

    # Exercise CPU lookup followed by transfer, using meta as a second device.
    model = prefix.language_model.model
    model.layers.to("meta")
    model.norm.to("meta")
    assert prefix(ids)[1].next_time.device.type == "meta"


def test_lora_across_experts(checkpoint):
    path, config, understanding, generation = checkpoint
    plain = "language_model.model.layers.0.self_attn.q_proj"
    gen = plain + "_mot_gen"
    adapter = {}
    expected = {}
    for name, base, spelling, a, b, alpha in (
        (plain, understanding, "base_model.model." + plain, "lora_A", "lora_B", 7.5),
        (gen, generation, "diffusion_model." + gen, "lora_down", "lora_up", None),
    ):
        weight = base.state_dict()[name + ".weight"]
        rank = 3
        down = torch.randn(rank, weight.size(1)).bfloat16()
        up = torch.randn(weight.size(0), rank).bfloat16()
        adapter[f"{spelling}.{a}.weight"] = down
        adapter[f"{spelling}.{b}.weight"] = up
        if alpha is not None:
            adapter[f"{spelling}.alpha"] = torch.tensor(alpha)
        multiplier = 0.375 * ((alpha if alpha is not None else rank) / rank)
        expected[name] = (weight.float() + multiplier * (up.float() @ down.float())).to(weight.dtype)
    adapter["unused.lora_down.weight"] = torch.ones(1, 1)
    adapter["unused.lora_up.weight"] = torch.ones(1, 1)
    adapter_file = path / "adapter.safetensors"
    save_file(adapter, adapter_file)
    merger = LoRAMerger(adapter_file, scale=0.375)
    assert merger.matched_targets == set()
    for name, load in ((plain, load_understanding_branch), (gen, load_generation_branch)):
        branch = load(path, config, device="cpu", lora=merger)
        assert_exact(branch.state_dict()[name + ".weight"], expected[name])
    assert merger.matched_targets == {plain, gen}
    assert merger.unmatched_targets == {"unused"}


@pytest.mark.parametrize("copy_unmodified", [False, True])
def test_offline_lora_merge(tmp_path, copy_unmodified):
    source = tmp_path / "base"
    source.mkdir()
    target = "model.proj.weight"
    modified_shard = "shard-1.safetensors"
    unmodified_shard = "shard-2.safetensors"
    metadata = {"format": "pt", "description": "tiny checkpoint"}
    weight_map = {}
    for shard, tensors in (
        (modified_shard, {
            target: torch.tensor([[0.5, -1.0], [2.0, 0.25]], dtype=torch.bfloat16),
            "model.proj.bias": torch.zeros(2, dtype=torch.bfloat16),
        }),
        (unmodified_shard, {"model.other.weight": torch.ones(1, 2, dtype=torch.bfloat16)}),
    ):
        save_file(tensors, source / shard, metadata=metadata)
        weight_map.update(dict.fromkeys(tensors, shard))

    auxiliary_files = {
        "model.safetensors.index.json": json.dumps({"weight_map": weight_map}),
        "config.json": "{}",
        "tokenizer_config.json": "{}",
        "tokenizer.json": "{}",
        "vocab.json": "{}",
        "merges.txt": "#version: 0.2\n",
        "added_tokens.json": "{}",
        "special_tokens_map.json": "{}",
    }
    for name, content in auxiliary_files.items():
        (source / name).write_text(content, encoding="utf-8")

    lora = tmp_path / "adapter.safetensors"
    scale = 0.375
    save_file({
        "lora_unet_model_proj.lora_down.weight": torch.tensor([[1.25, -0.75]], dtype=torch.bfloat16),
        "lora_unet_model_proj.lora_up.weight": torch.tensor([[0.5], [-2.0]], dtype=torch.bfloat16),
        "lora_unet_model_proj.alpha": torch.tensor(2.5),
        "unused.lora_A.weight": torch.ones(1, 1),
        "unused.lora_B.weight": torch.ones(1, 1),
    }, lora)

    output = tmp_path / "merged"
    script = Path(__file__).resolve().parents[1] / "scripts" / "merge_lora.py"
    command = [sys.executable, str(script), "--model", str(source), "--lora", str(lora),
               "--scale", str(scale), "--output", str(output)]
    if copy_unmodified:
        output.mkdir()
        command.append("--copy-unmodified")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "LoRA targets matched 1, unmatched 1" in result.stdout
    assert str(output) in result.stdout

    merger = LoRAMerger(lora, scale=scale)
    with CheckpointIndex(source) as base, CheckpointIndex(output) as merged, merger.reader() as merge:
        assert set(merged.keys()) == set(base.keys())
        for key in base.keys():
            assert_exact(merged.get_tensor(key), merge(key, base.get_tensor(key)))
        assert not torch.equal(merged.get_tensor(target), base.get_tensor(target))

    assert not (output / modified_shard).is_symlink()
    with safe_open(output / modified_shard, framework="pt", device="cpu") as shard:
        assert shard.metadata() == metadata
    for name in [unmodified_shard, *auxiliary_files]:
        destination = output / name
        assert destination.read_bytes() == (source / name).read_bytes()
        assert destination.is_symlink() is not copy_unmodified
        if not copy_unmodified:
            assert destination.resolve() == source / name

    assert json.loads((output / "lora_merge_info.json").read_text(encoding="utf-8")) == {
        "source_model": str(source),
        "lora_path": str(lora),
        "scale": scale,
        "matched_count": 1,
        "unmatched_count": 1,
        "modified_shards": [modified_shard],
        "symlinked_shards": [] if copy_unmodified else [unmodified_shard],
    }


@pytest.mark.parametrize(("load", "quant", "options", "head_packed"), [
    (load_understanding_branch, "bfp8", {}, False),
    (load_understanding_branch, "bfp4", {"load_lm_head": True}, True),
    (load_understanding_branch, "bfp8", {"load_lm_head": True, "quantize_lm_head": False}, False),
    (load_generation_branch, "bfp4", {}, False),
])
def test_streaming_order(checkpoint, monkeypatch, load, quant, options, head_packed):
    import kohakutt

    for name in ("KTT_FUSED_LINEAR", "KTT_FUSED_QKV"):
        monkeypatch.delenv(name, raising=False)
    path, config, understanding, generation = checkpoint
    # Registering the TT device type requires no board. Redirect TT copies to CPU.
    device = torch.device("tt:0")
    original_to = torch.Tensor.to
    original_read = CheckpointIndex.get_tensor
    read_layers = []
    packed = []
    read_keys = set()

    def to(tensor, *args, **kwargs):
        if args and args[0] == device:
            args = (torch.device("cpu"), *args[1:])
        if kwargs.get("device") == device:
            kwargs["device"] = torch.device("cpu")
        return original_to(tensor, *args, **kwargs)

    def read(index, key):
        assert key not in read_keys
        read_keys.add(key)
        if key.startswith("language_model.model.layers."):
            i = int(key.split(".")[3])
            if not read_layers or read_layers[-1] != i:
                assert len(packed) == i + int(head_packed)
                read_layers.append(i)
        return original_read(index, key)

    def pack(module, fmt):
        assert fmt == quant
        assert all(p.device.type == "cpu" and p.dtype == torch.bfloat16 for p in module.parameters())
        if hasattr(module, "self_attn"):
            attn = module.self_attn
            assert attn.qkv_proj is not None
            assert all(getattr(attn, name + attn.suffix) is None for name in ("q_proj", "k_proj", "v_proj"))
        packed.append(module)

    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(CheckpointIndex, "get_tensor", read)
    monkeypatch.setattr(kohakutt, "block_float_linears", pack)
    with patch.object(kohakutt, "device", return_value=device) as open_device:
        branch = load(path, config, device="tt:0", quant=quant, **options)
        open_device.assert_called_once_with(0)
    expected = list(branch.language_model.model.layers)
    if head_packed:
        expected.insert(0, branch.language_model.lm_head)
    assert packed == expected
    assert read_layers == list(range(config.num_hidden_layers))
    reference = understanding if load is load_understanding_branch else generation
    expected_keys = set(reference.state_dict())
    if reference is understanding and not options.get("load_lm_head"):
        expected_keys.remove("language_model.lm_head.weight")
    assert read_keys == expected_keys


def test_index_cleanup_resolution_and_unload(checkpoint):
    path, config, reference, _ = checkpoint
    single = path / "single.safetensors"
    save_file(reference.state_dict(), single)
    text = load_understanding_branch(single, config, device="cpu", load_lm_head=True)
    assert_exact(text.state_dict(), reference.state_dict())

    with CheckpointIndex(path) as index:
        for key in index.keys():
            index.get_tensor(key)
        handles = list(index._handles.values())
        assert len(handles) == 2
    for handle in handles:
        with pytest.raises(SafetensorError, match="clos"):
            handle.get_tensor(key)

    with patch("huggingface_hub.snapshot_download", return_value=str(path)) as download:
        assert resolve_checkpoint_dir(single, download=True) == single
        with pytest.raises(FileNotFoundError):
            resolve_checkpoint_dir("test/model")
        download.assert_not_called()
        assert resolve_checkpoint_dir("test/model", download=True) == path
        download.assert_called_once()
        assert {"tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json",
                "special_tokens_map.json", "tokenizer.json"} <= set(download.call_args.kwargs["allow_patterns"])

    ref = weakref.ref(text.language_model.model.embed_tokens.weight)
    with patch("kohakutt.synchronize") as synchronize:
        unload_branch(text, device="tt:0")
        synchronize.assert_called_once_with("tt:0")
    assert ref() is None
    assert not list(text.parameters())
