"""Lazy, CPU-side LoRA merging for SenseNova checkpoint tensors."""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor


_FACTOR = re.compile(r"(.+)\.(?:(lora_A|lora_B|lora_down|lora_up)(?:\.\w+)?\.weight|alpha)")
_ROLE = {"lora_A": "down", "lora_down": "down", "lora_B": "up", "lora_up": "up", "alpha": "alpha"}


class LoRAMerger:
    """Merge one adapter at a time. Diagnostics accumulate across both branch loads.

    Pass an instance to the loaders to inspect matched_targets and unmatched_targets.
    Use merge_into_weight() for one weight or reader() to share a file handle across a load.
    Missing per-target alpha defaults to rank (unit multiplier before user scale).
    """

    def __init__(
        self, path: str | Path, scale: float = 1.0, *,
        prefixes: tuple[str, ...] = ("base_model.model.", "diffusion_model."),
    ) -> None:
        if "" in prefixes:
            raise ValueError("LoRA prefixes must be nonempty")
        self.path = Path(path)
        self.scale = scale
        self.prefixes = prefixes
        self._targets: dict[str, dict[str, str]] = {}
        self._matched: set[str] = set()
        with safe_open(self.path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if match := _FACTOR.fullmatch(key):
                    target = self._normalize(match[1])
                    role = _ROLE[match[2] or "alpha"]
                    factors = self._targets.setdefault(target, {})
                    if role in factors:
                        raise ValueError(f"duplicate LoRA {role} for {target}")
                    factors[role] = key
        for target, factors in self._targets.items():
            if not {"up", "down"} <= factors.keys():
                raise ValueError(f"incomplete LoRA pair for {target}")
        if not self._targets:
            raise ValueError(f"no LoRA targets found in {self.path}")

    def _normalize(self, name: str) -> str:
        while prefix := next((p for p in self.prefixes if name.startswith(p)), None):
            name = name.removeprefix(prefix)
        return name

    @property
    def matched_targets(self) -> frozenset[str]:
        return frozenset(self._matched)

    @property
    def unmatched_targets(self) -> frozenset[str]:
        return frozenset(self._targets.keys() - self._matched)

    @contextmanager
    def reader(self) -> Iterator[Callable[[str, Tensor], Tensor]]:
        with safe_open(self.path, framework="pt", device="cpu") as handle:
            yield partial(self._merge, handle)

    def merge_into_weight(self, key: str, weight: Tensor) -> Tensor:
        """Return a merged CPU weight in its original dtype, or the untouched weight."""
        with self.reader() as merge:
            return merge(key, weight)

    merge = merge_into_weight

    def targets_weight(self, key: str) -> bool:
        """Check whether the adapter targets a checkpoint key without reading tensors."""
        return self._target_for_weight(key) is not None

    def _target_for_weight(self, key: str) -> str | None:
        if not key.endswith(".weight"):
            return None
        target = self._normalize(key.removesuffix(".weight"))
        if target in self._targets:
            return target
        # Kohya exports also encode the dotted module path with underscores.
        target = "lora_unet_" + target.replace(".", "_")
        return target if target in self._targets else None

    def _merge(self, handle: safe_open, key: str, weight: Tensor) -> Tensor:
        target = self._target_for_weight(key)
        if target is None:
            return weight
        factors = self._targets[target]
        if weight.device.type != "cpu" or not weight.is_floating_point():
            raise ValueError(f"LoRA target {key} requires a floating-point CPU weight")
        down = handle.get_tensor(factors["down"])
        up = handle.get_tensor(factors["up"])
        # Also support Conv2d adapters with a spatial down kernel and pointwise up.
        if (
            weight.ndim < 2 or down.ndim < 2 or up.ndim < 2 or down.size(0) == 0
            or down.shape[1:] != weight.shape[1:]
            or up.shape[:2] != (weight.size(0), down.size(0))
            or any(size != 1 for size in up.shape[2:])
        ):
            raise ValueError(f"incompatible LoRA shapes for {key}: {weight.shape}, {down.shape}, {up.shape}")
        rank = down.size(0)
        alpha = handle.get_tensor(factors["alpha"]).item() if "alpha" in factors else rank
        with torch.autocast("cpu", enabled=False):
            delta = up.float().reshape(-1, rank) @ down.float().flatten(1)
            delta.mul_(self.scale * (alpha / rank))
            merged = delta.view_as(weight).add_(weight.float()).to(weight.dtype)
        self._matched.add(target)
        return merged
