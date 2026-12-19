"""Grouped-query attention with compact, already-rotated prefix keys."""

import os

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import SenseNovaU16Config
from .linear import combine_projections
from .rope import FoldedQKRope, MRoPE, apply_split_half

type LayerKV = tuple[Tensor, Tensor]


class RMSNorm(nn.RMSNorm):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__(dim, eps=eps)

    def _use_fused(self, x: Tensor) -> bool:
        if x.device.type != "tt" or x.dtype != torch.bfloat16:
            return False
        from .fused_ops import fused_norm_enabled

        return (
            fused_norm_enabled() and x.numel() > 0 and x.size(-1) % 32 == 0
            and self.weight.dtype == x.dtype and self.weight.device == x.device
        )

    def forward(self, x: Tensor, *, fused_delta: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        if fused_delta is not None:
            from .fused_ops import add_rms_norm_tt

            return add_rms_norm_tt(x, fused_delta, self.weight, self.eps)
        if self._use_fused(x):
            from .fused_ops import rms_norm_tt

            return rms_norm_tt(x, self.weight, self.eps)
        return super().forward(x)

    def add_residual(self, x: Tensor, delta: Tensor) -> tuple[Tensor, Tensor]:
        """Run the post-attention norm through Module.__call__ on both paths for hooks."""
        if (self._use_fused(x) and delta.shape == x.shape
                and delta.dtype == x.dtype and delta.device == x.device):
            return self(x, fused_delta=delta)
        hidden = x + delta
        return hidden, self(hidden)


class MoTAttention(nn.Module):
    """One expert's projections, registered under their checkpoint names."""

    def __init__(
        self, config: SenseNovaU16Config, *, generation: bool = False, repeat_kv: bool = False
    ) -> None:
        super().__init__()
        self.config = config
        self.generation = generation
        self.repeat_kv = repeat_kv
        self.fused_qk_rope = False  # Set when the loader prepares both Q/K weights.
        self.suffix = "_mot_gen" if generation else ""
        q_dim = config.num_attention_heads * config.head_dim
        kv_dim = config.num_key_value_heads * config.head_dim
        self.qkv_dims = (q_dim, kv_dim, kv_dim)
        self.qkv_proj: nn.Linear | None = None
        for name, in_dim, out_dim in (
            ("q_proj", config.hidden_size, q_dim),
            ("k_proj", config.hidden_size, kv_dim),
            ("v_proj", config.hidden_size, kv_dim),
            ("o_proj", q_dim, config.hidden_size),
        ):
            self.add_module(name + self.suffix, nn.Linear(in_dim, out_dim, bias=False))
        for name in ("q_norm", "q_norm_hw", "k_norm", "k_norm_hw"):
            self.add_module(name + self.suffix, RMSNorm(config.head_dim // 2, config.rms_norm_eps))

    def _apply_rotary(self, projected: Tensor, name: str, heads: int, rope: MRoPE | FoldedQKRope) -> Tensor:
        projected = projected.unflatten(-1, (heads, self.config.head_dim))
        if isinstance(rope, FoldedQKRope):
            from .fused_qk_rope import apply_fused_projection

            return apply_fused_projection(projected, getattr(rope, name), self.config.rms_norm_eps)
        norm_t = getattr(self, name + "_norm" + self.suffix)
        norm_hw = getattr(self, name + "_norm_hw" + self.suffix)
        time, spatial = projected.chunk(2, dim=-1)
        time = norm_t(time).transpose(1, 2)
        height, width = norm_hw(spatial).transpose(1, 2).chunk(2, dim=-1)
        return torch.cat((
            apply_split_half(time, rope[0]),
            apply_split_half(height, rope[1]),
            apply_split_half(width, rope[2]),
        ), dim=-1)

    def forward(
        self, x: Tensor, rope: MRoPE | FoldedQKRope, prefix_kv: LayerKV | None = None,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, LayerKV]:
        """An explicit prefix mask supplies the entire SDPA visibility rule (True = visible)."""
        batch, length, _ = x.shape
        if self.fused_qk_rope and not isinstance(rope, FoldedQKRope):
            from .fused_qk_rope import fold_qk_tables, paired_tables

            rope = fold_qk_tables(self, paired_tables(rope))
        kv_heads = self.config.num_key_value_heads
        if self.qkv_proj is None:
            query = getattr(self, "q_proj" + self.suffix)(x)
            key = getattr(self, "k_proj" + self.suffix)(x)
            value = getattr(self, "v_proj" + self.suffix)(x)
            projection = value
        else:
            projection = self.qkv_proj(x)
            query, key, value = projection.split(self.qkv_dims, dim=-1)
            if prefix_kv is None:
                # A returned V cache must not keep the entire QKV allocation alive.
                value = value.clone(memory_format=torch.contiguous_format)
        query = self._apply_rotary(query, "q", self.config.num_attention_heads, rope)
        key = self._apply_rotary(key, "k", kv_heads, rope)
        if (self.generation and prefix_kv is not None and key.device.type == "tt"
                and key.dtype == torch.bfloat16 and self.config.head_dim == 128
                and length > 0 and length % 32 == 0 and prefix_kv[0].size(2) > 0
                and not torch.is_grad_enabled() and os.environ.get("KTT_FUSED_KV") != "0"):
            from .fused_kv import join_prefix_kv

            key, value = join_prefix_kv.op(*prefix_kv, key, projection)
        else:
            value = value.reshape(batch, length, kv_heads, self.config.head_dim).transpose(1, 2)
            if prefix_kv is not None:
                key = torch.cat((prefix_kv[0], key), dim=2)
                value = torch.cat((prefix_kv[1], value), dim=2)
        del projection  # Release the full QKV allocation before SDPA.
        cache = (key, value)

        causal = False
        if attention_mask is not None:
            if self.generation:
                raise ValueError("generation attention spans the entire prefix and image")
            if attention_mask.ndim == 3:  # [B, Q, K]
                attention_mask = attention_mask.unsqueeze(1)
        elif not self.generation:
            if prefix_kv is None:
                causal = True
            elif length > 1:
                # SDPA's is_causal aligns at the upper left. Cached chunks align at the right.
                positions = torch.arange(key.size(2), device=x.device)
                attention_mask = positions[None, :] <= positions[-length:, None]

        if self.repeat_kv:
            repeats = self.config.num_attention_heads // kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, is_causal=causal, enable_gqa=not self.repeat_kv
        )
        out = out.transpose(1, 2).reshape(batch, length, -1)
        return getattr(self, "o_proj" + self.suffix)(out), cache


def fuse_qkv_linear(attn: MoTAttention) -> None:
    """Combine the current Q/K row layout and V after any RoPE permutation."""
    if attn.qkv_proj is None:
        names = [name + attn.suffix for name in ("q_proj", "k_proj", "v_proj")]
        attn.qkv_proj = combine_projections(attn, *names)
