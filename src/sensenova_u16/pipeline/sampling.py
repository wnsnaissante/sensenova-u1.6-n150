"""Shifted flow-matching schedule in the generation backbone's velocity convention."""

import math

import torch
from torch import Tensor


def time_snr_shift[T: (float, Tensor)](shift: float, value: T) -> T:
    if shift == 1.0:
        return value
    return shift * value / (1.0 + (shift - 1.0) * value)


def inverse_time_snr_shift[T: (float, Tensor)](shift: float, value: T) -> T:
    if shift == 1.0:
        return value
    return value / (shift - (shift - 1.0) * value)


def upstream_timesteps(
    steps: int, shift: float = 3.0, device: str | torch.device = "cpu",
) -> Tensor:
    if steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("steps and shift must be positive and finite")
    base = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32, device=device)
    return 1.0 - time_snr_shift(shift, 1.0 - base)


def upstream_sigmas(steps: int, shift: float = 3.0, device: str | torch.device = "cpu") -> Tensor:
    return 1.0 - upstream_timesteps(steps, shift, device)


def resolution_noise_scale(
    height: int, width: int, base_seq_len: int = 64, noise_scale: float = 1.0, maximum: float = 16.0,
) -> float:
    if min(height, width, base_seq_len) < 1:
        raise ValueError("image dimensions and base sequence length must be positive")
    area = math.ceil(height / 32) * math.ceil(width / 32)
    return min(maximum, noise_scale * math.sqrt(area / base_seq_len))


class FlowMatchingEulerScheduler:
    def __init__(self, steps: int, shift: float = 3.0) -> None:
        self.timesteps = upstream_timesteps(steps, shift)
        self.sigmas = 1.0 - self.timesteps

    def initial_noise(
        self, height: int, width: int, seed: int, *, device: str | torch.device = "cpu",
        base_seq_len: int = 64, noise_scale: float = 1.0, maximum: float = 16.0,
    ) -> Tensor:
        scale = resolution_noise_scale(height, width, base_seq_len, noise_scale, maximum)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((1, 3, height, width), generator=rng, device="cpu", dtype=torch.float32)
        return (noise * scale).to(device)

    @staticmethod
    def mix_cfg(positive: Tensor, negative: Tensor | None, cfg_scale: float) -> Tensor:
        if cfg_scale == 1.0:
            return positive
        if negative is None:
            raise ValueError("CFG requires a negative prediction")
        return negative + cfg_scale * (positive - negative)

    def step(self, image: Tensor, velocity: Tensor, index: int) -> Tensor:
        delta = (self.sigmas[index + 1] - self.sigmas[index]).item()
        return image + delta * velocity
