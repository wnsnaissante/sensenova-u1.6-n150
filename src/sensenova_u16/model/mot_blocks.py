"""Independently loadable understanding and flow-matching generation branches."""

import math
import os
from contextlib import nullcontext
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import LayerKV, MoTAttention, RMSNorm
from .config import SenseNovaU16Config
from .rope import FoldedQKRope, MRoPE, prepare_mrope
from .vision import RGBDecoderHead, VisionPatchEncoder, pad_to_merged_patch_size


class PrefixCache(NamedTuple):
    """Per-layer [B, KV heads, T, D] pairs and the next temporal index per sample."""

    layers: tuple[LayerKV, ...]
    next_time: Tensor


class FusedPrefixCache(PrefixCache):
    """The key tensors use the fused H0 W0 H1 W1 spatial channel order."""

    __slots__ = ()


def _check_key_layout(prefix: PrefixCache, fused: bool) -> None:
    if isinstance(prefix, FusedPrefixCache) != fused:
        raise ValueError("prefix key layout must match the branch's fused_qk_rope setting")


def _generation_sdpa(tokens: Tensor, head_dim: int):
    """Select TT-NN only for unmasked generation, respecting caller kernel scopes."""
    # TT-NN's FP32 destination counts padding on the last, often partial, key tile.
    if (tokens.device.type != "tt" or tokens.dtype != torch.bfloat16 or head_dim != 128
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or os.environ.get("KTT_GEN_SDPA") != "ttnn"
            or os.environ.get("KTT_SDPA_FP32_DEST") == "1"):
        return nullcontext()
    import kohakutt

    if kohakutt.current_numerics().attention_kernels != kohakutt.Numerics().attention_kernels:
        return nullcontext()
    return kohakutt.sdpa_kernel("ttnn")


class SwiGLUMLP(nn.Module):
    def __init__(self, config: SenseNovaU16Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.gate_proj(x)
        if gate.device.type == "tt" and gate.dtype == torch.bfloat16:
            from .fused_ops import fused_swiglu_enabled, swiglu_tt

            if fused_swiglu_enabled():
                return self.down_proj(swiglu_tt(gate, self.up_proj(x)))
        return self.down_proj(F.silu(gate) * self.up_proj(x))


class SinusoidalMLPEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_dim: int = 256, max_period: float = 10000.0) -> None:
        super().__init__()
        if frequency_dim < 2 or frequency_dim % 2:
            raise ValueError("frequency_dim must be a positive even number")
        self.frequency_dim = frequency_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )

    def forward(self, values: Tensor) -> Tensor:
        half = self.frequency_dim // 2
        index = torch.arange(half, device=values.device, dtype=torch.float32)
        frequencies = torch.exp(-math.log(self.max_period) * index / half)
        angles = values[:, None].float() * frequencies
        features = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return self.mlp(features.to(self.mlp[0].weight.dtype))


class UnderstandingLayer(nn.Module):
    def __init__(self, config: SenseNovaU16Config, *, repeat_kv: bool = False) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = MoTAttention(config, repeat_kv=repeat_kv)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self, x: Tensor, rope: MRoPE | FoldedQKRope, past_kv: LayerKV | None, attention_mask: Tensor | None,
    ) -> tuple[Tensor, LayerKV]:
        attended, cache = self.self_attn(self.input_layernorm(x), rope, past_kv, attention_mask)
        x, normed = self.post_attention_layernorm.add_residual(x, attended)
        return x + self.mlp(normed), cache


class UnderstandingBackbone(nn.Module):
    def __init__(self, config: SenseNovaU16Config, *, repeat_kv: bool = False) -> None:
        super().__init__()
        self.config = config
        self.vision_model = VisionPatchEncoder(config)
        self.language_model = nn.Module()
        model = self.language_model.model = nn.Module()
        model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        model.layers = nn.ModuleList(
            UnderstandingLayer(config, repeat_kv=repeat_kv) for _ in range(config.num_hidden_layers)
        )
        model.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.language_model.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self, input_ids: Tensor | None = None, past_key_values: PrefixCache | None = None, *,
        inputs_embeds: Tensor | None = None, position_ids: Tensor | None = None,
        attention_mask: Tensor | None = None, logits_to_keep: int = 0,
    ) -> tuple[Tensor | None, PrefixCache]:
        """Prefill or append tokens, returning logits and a cache shared with generation.

        For a multimodal prefix, insert vision_model(image) tokens in inputs_embeds,
        supply [B, 3, T] temporal/row/column indices and the full prefix visibility mask.
        Text defaults to increasing time and zero spatial coordinates. logits_to_keep
        selects the last N token logits (zero selects all) without truncating the cache.
        A branch loaded without the LM head returns (None, cache).
        """
        model = self.language_model.model
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("supply exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = model.embed_tokens(input_ids.to(model.embed_tokens.weight.device))
        x = inputs_embeds.to(model.norm.weight.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(x.device)
        batch, length, _ = x.shape
        if past_key_values is not None and (
            len(past_key_values.layers) != len(model.layers)
            or past_key_values.next_time.shape != (batch,)
        ):
            raise ValueError("cache depth or batch size does not match the understanding input")
        if logits_to_keep < 0 or length == 0:
            raise ValueError("expected a nonempty token sequence and nonnegative logits_to_keep")
        if position_ids is None:
            time = torch.arange(length, device=x.device).expand(batch, -1)
            if past_key_values is not None:
                time = time + past_key_values.next_time[:, None]
            zeros = torch.zeros_like(time)
            position_ids = torch.stack((time, zeros, zeros), dim=1)
        else:
            if position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(0)
            position_ids = position_ids.to(x.device).expand(batch, -1, -1)
            if position_ids.shape[1:] != (3, length):
                raise ValueError("position_ids must supply a T/H/W triple for each input token")
        fused = bool(model.layers) and model.layers[0].self_attn.fused_qk_rope
        if past_key_values is not None:
            _check_key_layout(past_key_values, fused)
        rope = prepare_mrope(position_ids, self.config, torch.float32 if fused else x.dtype)
        if fused:
            from .fused_qk_rope import fold_qk_tables, paired_tables

            tables = paired_tables(rope)
        next_time = position_ids[:, 0].amax(dim=-1) + 1
        if past_key_values is not None:
            next_time = torch.maximum(next_time, past_key_values.next_time)

        cache = []
        for i, layer in enumerate(model.layers):
            past_kv = None if past_key_values is None else past_key_values.layers[i]
            layer_rope = fold_qk_tables(layer.self_attn, tables) if fused else rope
            x, kv = layer(x, layer_rope, past_kv, attention_mask)
            cache.append(kv)
        prefix_type = FusedPrefixCache if fused else PrefixCache
        prefix = prefix_type(tuple(cache), next_time)
        if self.language_model.lm_head is None:
            return None, prefix
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
        logits = self.language_model.lm_head(model.norm(x))
        return logits, prefix


class GenerationLayer(nn.Module):
    def __init__(self, config: SenseNovaU16Config, *, repeat_kv: bool = False) -> None:
        super().__init__()
        self.input_layernorm_mot_gen = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = MoTAttention(config, generation=True, repeat_kv=repeat_kv)
        self.post_attention_layernorm_mot_gen = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp_mot_gen = SwiGLUMLP(config)

    def forward(self, x: Tensor, rope: MRoPE | FoldedQKRope, prefix_kv: LayerKV) -> Tensor:
        attended, _ = self.self_attn(self.input_layernorm_mot_gen(x), rope, prefix_kv)
        x, normed = self.post_attention_layernorm_mot_gen.add_residual(x, attended)
        return x + self.mlp_mot_gen(normed)


class GenerationBackbone(nn.Module):
    def __init__(self, config: SenseNovaU16Config, *, repeat_kv: bool = False) -> None:
        super().__init__()
        self.config = config
        self.language_model = nn.Module()
        model = self.language_model.model = nn.Module()
        model.layers = nn.ModuleList(
            GenerationLayer(config, repeat_kv=repeat_kv) for _ in range(config.num_hidden_layers)
        )
        model.norm_mot_gen = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.fm_modules = nn.ModuleDict({
            "vision_model_mot_gen": VisionPatchEncoder(config),
            "timestep_embedder": SinusoidalMLPEmbedder(config.hidden_size),
            "noise_scale_embedder": SinusoidalMLPEmbedder(config.hidden_size),
            "fm_head": RGBDecoderHead(config),
        })
        # Two grids cover alternating conditional and unconditional denoising calls.
        self._fused_rope_cache: dict[tuple, tuple[FoldedQKRope, ...]] = {}

    def _image_rope(
        self, next_time: Tensor, batch: int, rows: int, cols: int, device: torch.device, dtype: torch.dtype,
    ) -> MRoPE:
        grid = torch.arange(rows * cols, device=device).expand(batch, -1)
        variants = batch // next_time.size(0)
        time = next_time.repeat_interleave(variants) if variants > 1 else next_time
        positions = torch.stack((time[:, None].expand_as(grid), grid // cols, grid % cols), dim=1)
        return prepare_mrope(positions, self.config, dtype)

    @torch.compiler.disable
    def _fused_image_ropes(
        self, next_time: Tensor, batch: int, rows: int, cols: int, device: torch.device,
    ) -> tuple[FoldedQKRope, ...]:
        from .fused_qk_rope import fold_qk_tables, paired_tables

        # A prefix is fixed during denoising. Holding next_time itself prevents id reuse.
        version = None if next_time.is_inference() else next_time._version
        key = (next_time, version, batch, rows, cols, device)
        cached = self._fused_rope_cache.get(key)
        if cached is not None:
            return cached
        if len(self._fused_rope_cache) >= 2:
            del self._fused_rope_cache[next(iter(self._fused_rope_cache))]
        rope = self._image_rope(next_time, batch, rows, cols, device, torch.float32)
        tables = paired_tables(rope)
        folded = tuple(fold_qk_tables(layer.self_attn, tables) for layer in self.language_model.model.layers)
        self._fused_rope_cache[key] = folded
        return folded

    def forward(self, image: Tensor, timesteps: Tensor, prefix_kv: PrefixCache) -> Tensor:
        """Predict ComfyUI flow velocity for NCHW noisy RGB images at fractional times [B]."""
        batch, _, height, width = image.shape
        prefix_batch = prefix_kv.next_time.size(0)
        model = self.language_model.model
        fused = bool(model.layers) and model.layers[0].self_attn.fused_qk_rope
        _check_key_layout(prefix_kv, fused)
        if prefix_batch == 0 or batch == 0 or batch % prefix_batch:
            raise ValueError("image batch must be a positive multiple of prefix batch")
        if timesteps.shape != (batch,) or len(prefix_kv.layers) != len(model.layers):
            raise ValueError("expected one timestep per image and one prefix KV pair per layer")
        variants = batch // prefix_batch
        size = self.config.merged_patch_size
        padded = pad_to_merged_patch_size(image, size)
        rows, cols = padded.size(-2) // size, padded.size(-1) // size
        tokens = self.fm_modules["vision_model_mot_gen"](padded)
        relative_area = rows * cols / self.config.noise_scale_base_image_seq_len
        scale = self.config.noise_scale * math.sqrt(relative_area)
        scale = min(scale, self.config.noise_scale_max_value) / 16.0
        if not timesteps.is_floating_point():
            timesteps = timesteps.float()
        cond = self.fm_modules["timestep_embedder"](timesteps)
        cond = cond + self.fm_modules["noise_scale_embedder"](torch.full_like(timesteps, scale))
        tokens = tokens + cond[:, None, :]

        if fused:
            ropes = self._fused_image_ropes(prefix_kv.next_time, batch, rows, cols, image.device)
        else:
            rope = self._image_rope(prefix_kv.next_time, batch, rows, cols, image.device, tokens.dtype)
            ropes = (rope,) * len(model.layers)
        with _generation_sdpa(tokens, self.config.head_dim):
            for layer, (key, value), rope in zip(model.layers, prefix_kv.layers, ropes, strict=True):
                if variants > 1:
                    key = key.repeat_interleave(variants, dim=0)
                    value = value.repeat_interleave(variants, dim=0)
                tokens = layer(tokens, rope, (key, value))
        tokens = model.norm_mot_gen(tokens)
        features = tokens.transpose(1, 2).reshape(batch, self.config.hidden_size, rows, cols)
        predicted = self.fm_modules["fm_head"](features)[..., :height, :width]
        denominator = (1.0 - timesteps).clamp_min(0.02).reshape(batch, 1, 1, 1)
        return (image - predicted) / denominator
