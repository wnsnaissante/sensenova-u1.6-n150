"""Tile kernels for the MoT residual stream and gated MLP."""

import os

import kohakutt.dsl as kd
from torch import Tensor


@kd.kernel
def rms_norm_kernel(x: kd.Tensor, scale: kd.Tensor, out: kd.Out, eps: kd.Runtime[float]):
    g = kd.resident(scale.tiles[0, :])
    for t in kd.grid(kd.num_tile_rows(x)):
        row = kd.load(x.tiles[t, :], pad=0).cast(kd.f32)
        ms = kd.reduce_sum(row * row, dim=-1, exact=True) / kd.size(x, -1)
        r = kd.rsqrt(ms + eps)
        kd.store(out.tiles[t, :], (row * r.col() * g.row()).cast(out.dtype))


@kd.kernel
def add_rms_norm_kernel(
    x: kd.Tensor, delta: kd.Tensor, scale: kd.Tensor, out_sum: kd.Out,
    out_norm: kd.Out, eps: kd.Runtime[float],
):
    g = kd.resident(scale.tiles[0, :])
    for t in kd.grid(kd.num_tile_rows(x)):
        a = kd.load(x.tiles[t, :], pad=0).cast(kd.f32)
        b = kd.load(delta.tiles[t, :], pad=0).cast(kd.f32)
        # Normalize the same rounded residual that the caller will carry forward.
        row = (a + b).cast(out_sum.dtype)
        ms = kd.reduce_sum(row * row, dim=-1, exact=True) / kd.size(x, -1)
        r = kd.rsqrt(ms + eps)
        kd.store(out_sum.tiles[t, :], row)
        kd.store(out_norm.tiles[t, :], (row * r.col() * g.row()).cast(out_norm.dtype))


@kd.kernel
def swiglu_kernel(gate: kd.Tensor, up: kd.Tensor, out: kd.Out):
    for t in kd.grid(kd.num_tiles(out), block=1):
        a = kd.load(gate.tiles[t])
        b = kd.load(up.tiles[t])
        kd.store(out.tiles[t], a * kd.sigmoid(a) * b)


def fused_norm_enabled() -> bool:
    return os.environ.get("KTT_FUSED_NORM") != "0"


def fused_swiglu_enabled() -> bool:
    return os.environ.get("KTT_FUSED_SWIGLU") != "0"


def rms_norm_tt(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    if weight.shape != (x.size(-1),) or x.size(-1) % 32:
        raise ValueError("fused RMSNorm needs one scale per channel and a tile-aligned width")
    return rms_norm_kernel(x, weight, eps)


def add_rms_norm_tt(x: Tensor, delta: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    if x.shape != delta.shape or weight.shape != (x.size(-1),) or x.size(-1) % 32:
        raise ValueError("fused residual RMSNorm needs matching residuals and a tile-aligned scale")
    return add_rms_norm_kernel(x, delta, weight, eps)


def swiglu_tt(gate: Tensor, up: Tensor) -> Tensor:
    if gate.shape != up.shape:
        raise ValueError("fused SwiGLU needs gate and up projections of the same shape")
    return swiglu_kernel(gate, up)
