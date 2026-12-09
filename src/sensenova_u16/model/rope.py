"""Real-valued split-half language RoPE and adjacent-pair vision RoPE."""

from typing import NamedTuple

import torch
from torch import Tensor

from .config import SenseNovaU16Config

type RotaryTables = tuple[Tensor, Tensor]
type MRoPE = tuple[RotaryTables, RotaryTables, RotaryTables]


class FoldedQKRope(NamedTuple):
    """Per-projection (temporal, spatial) tables including the RMSNorm weights."""

    q: tuple[RotaryTables, RotaryTables]
    k: tuple[RotaryTables, RotaryTables]


def _angles(positions: Tensor, dim: int, base: float) -> Tensor:
    powers = torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim
    return positions.float().unsqueeze(-1) * (base ** -powers)


def prepare_mrope(position_ids: Tensor, config: SenseNovaU16Config, dtype: torch.dtype) -> MRoPE:
    """Build tables once per stack from [B, 3, T] or shared [3, T] indices."""
    if position_ids.ndim == 2:
        position_ids = position_ids.unsqueeze(0)
    if position_ids.ndim != 3 or position_ids.size(1) != 3:
        raise ValueError("position_ids must have shape [batch, 3, tokens] or [3, tokens]")

    def tables(axis: int, dim: int, base: float) -> RotaryTables:
        angles = _angles(position_ids[:, axis], dim, base)
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        return angles.cos().to(dtype), angles.sin().to(dtype)

    return (
        tables(0, config.head_dim // 2, config.rope_theta),
        tables(1, config.head_dim // 4, config.rope_theta_hw),
        tables(2, config.head_dim // 4, config.rope_theta_hw),
    )


def apply_split_half(value: Tensor, tables: RotaryTables) -> Tensor:
    first, second = value.chunk(2, dim=-1)
    cosine, sine = tables
    return value * cosine + torch.cat((-second, first), dim=-1) * sine


def apply_vision_rope(patches: Tensor, height: int, width: int, base: float) -> Tensor:
    """Rotate horizontal pairs in the first channel half and vertical pairs in the second."""
    index = torch.arange(height * width, device=patches.device)

    def rotate(value: Tensor, positions: Tensor) -> Tensor:
        angles = _angles(positions, value.size(-1), base)
        cosine, sine = angles.cos(), angles.sin()
        even, odd = value.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)

    x, y = patches.chunk(2, dim=-1)
    return torch.cat((rotate(x, index % width), rotate(y, index // width)), dim=-1).to(patches.dtype)
