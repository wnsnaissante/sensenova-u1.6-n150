"""Architecture of the SenseNova NEO-unify understanding and generation experts."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self


@dataclass(frozen=True)
class SenseNovaU16Config:
    vocab_size: int = 151936
    pad_token_id: int = 151643
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 42
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    rope_theta_hw: float = 10_000.0
    vision_hidden_size: int = 1024
    rope_theta_vision: float = 10_000.0
    patch_size: int = 16
    num_channels: int = 3
    noise_scale_base_image_seq_len: int = 64
    noise_scale: float = 1.0
    noise_scale_max_value: float = 16.0

    def __post_init__(self) -> None:
        if self.num_key_value_heads <= 0 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("query heads must be a multiple of KV heads")
        if self.head_dim % 8 or self.vision_hidden_size % 4:
            raise ValueError("rotary dimensions must contain complete pairs on every axis")
        if self.hidden_size % 16 or self.patch_size != 16:
            raise ValueError("the RGB head requires hidden_size divisible by 16 and patch_size 16")

    @property
    def merged_patch_size(self) -> int:
        return 2 * self.patch_size

    @classmethod
    def from_hf_config_dict(cls, data: Mapping[str, Any]) -> Self:
        llm = data["llm_config"]
        vision = data["vision_config"]
        return cls(
            **{name: llm[name] for name in (
                "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "head_dim", "rms_norm_eps",
                "rope_theta", "rope_theta_hw",
            )},
            pad_token_id=data["pad_token_id"],
            vision_hidden_size=vision["hidden_size"],
            patch_size=vision["patch_size"],
            num_channels=vision["num_channels"],
            rope_theta_vision=vision["rope_theta_vision"],
            noise_scale_base_image_seq_len=data["noise_scale_base_image_seq_len"],
            noise_scale=data["noise_scale"],
            noise_scale_max_value=data["noise_scale_max_value"],
        )

    @classmethod
    def from_hf_config_json(cls, path: str | Path) -> Self:
        return cls.from_hf_config_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def tiny(cls) -> Self:
        return cls(
            vocab_size=128, pad_token_id=0, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, vision_hidden_size=32,
        )
