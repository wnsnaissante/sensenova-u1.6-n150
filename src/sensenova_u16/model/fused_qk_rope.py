"""Tile-row split Q/K RMSNorm and mRoPE for SenseNova's 128-wide heads."""

import kohakutt.dsl as kd
import torch
from torch import Tensor, nn

from .attention import MoTAttention
from .rope import FoldedQKRope, MRoPE, RotaryTables


@kd.kernel
def norm_rope64(
    x: kd.Tensor, c: kd.Tensor, s: kd.Tensor, out: kd.Out,
    eps: kd.Runtime[float], batched: kd.Static[int] = 1,
):
    """Rotate one 64-channel group. A single shared table can specialize with batched=0.

    The general row index handles either one table or one per batch. The DSL
    allocates out with x's shape and dtype.
    """
    for t in kd.grid(kd.num_tile_rows(x)):
        a = kd.load(x.tiles[t, :], pad=0).cast(kd.f32)
        r = kd.rsqrt(kd.reduce_sum(a * a, dim=-1, exact=True) / kd.size(x, -1) + eps)
        h = kd.size(x, -1) // 2
        rot = kd.cat([-a[..., h:], a[..., :h]])
        if batched:
            # Each batch owns a table of ceil(S/32) rows shared by all its heads.
            rows = kd.cdiv(kd.size(x, -2), 32)
            heads = kd.num_tile_rows(x) // kd.num_tile_rows(c)
            ct = t // (heads * rows) * rows + t % rows
        else:
            ct = t % kd.num_tile_rows(c)
        y = a * kd.load(c.tiles[ct, :]) + rot * kd.load(s.tiles[ct, :])
        kd.store(out.tiles[t, :], (y * r.col()).cast(out.dtype))


def prepare_fused_qk_rope(module: nn.Module) -> None:
    """Prepare CPU checkpoint weights for TT inference, before transfer and BFP packing."""
    for attn in module.modules():
        if not isinstance(attn, MoTAttention) or attn.config.head_dim != 128 or attn.fused_qk_rope:
            continue
        # Checkpoint spatial order is H0 H1 W0 W1. Exchange the middle two blocks
        # within each head so rotate_half pairs H0 with H1 and W0 with W1.
        spatial = torch.arange(64, device="cpu").view(4, 16)[[0, 2, 1, 3]].flatten()
        order = torch.cat((torch.arange(64, device="cpu"), spatial + 64))
        replacements = []
        for name in ("q", "k"):
            proj = getattr(attn, name + "_proj" + attn.suffix)
            norm = getattr(attn, name + "_norm_hw" + attn.suffix)
            if proj.weight.device.type != "cpu" or norm.weight.device.type != "cpu":
                raise ValueError("prepare fused Q/K weights on CPU before transferring them to TT")
            weight = proj.weight.detach().unflatten(0, (-1, 128))
            rows = weight.index_select(1, order).flatten(0, 1)
            gamma = norm.weight.detach().index_select(0, spatial)
            replacements.extend(((proj, rows), (norm, gamma)))
        for target, data in replacements:
            target.weight = nn.Parameter(data, requires_grad=target.weight.requires_grad)
        attn.fused_qk_rope = True


def paired_tables(rope: MRoPE) -> tuple[RotaryTables, RotaryTables]:
    """Put the shared H/W tables in the same channel order as the projections."""
    def spatial(height: Tensor, width: Tensor) -> Tensor:
        h0, h1 = height.chunk(2, dim=-1)
        w0, w1 = width.chunk(2, dim=-1)
        return torch.cat((h0, w0, h1, w1), dim=-1)

    h, w = rope[1:]
    return rope[0], (spatial(h[0], w[0]), spatial(h[1], w[1]))


def fold_qk_tables(attn: MoTAttention, tables: tuple[RotaryTables, RotaryTables]) -> FoldedQKRope:
    def fold(pair: RotaryTables, weight: Tensor) -> RotaryTables:
        gamma = weight.float()
        lo, hi = gamma.chunk(2)
        return pair[0].float() * gamma, pair[1].float() * torch.cat((hi, lo))

    def projection(name: str) -> tuple[RotaryTables, RotaryTables]:
        time = getattr(attn, name + "_norm" + attn.suffix)
        spatial = getattr(attn, name + "_norm_hw" + attn.suffix)
        return fold(tables[0], time.weight), fold(tables[1], spatial.weight)

    return FoldedQKRope(projection("q"), projection("k"))


def apply_fused_projection(projected: Tensor, tables: tuple[RotaryTables, RotaryTables], eps: float) -> Tensor:
    time, spatial = projected.transpose(1, 2).chunk(2, dim=-1)
    batched = int(tables[0][0].size(0) > 1)
    return torch.cat((
        norm_rope64(time.contiguous(), *tables[0], eps, batched),
        norm_rope64(spatial.contiguous(), *tables[1], eps, batched),
    ), dim=-1)
