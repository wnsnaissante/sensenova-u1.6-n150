"""Patch encoding and RGB reconstruction for the two NEO-unify experts."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import SenseNovaU16Config
from .rope import apply_vision_rope


def pad_to_merged_patch_size(image: Tensor, size: int = 32) -> Tensor:
    """Pad the bottom/right edges, replicating sub-patch inputs before wrapping."""
    if size < 2 or size % 2:
        raise ValueError("a merged patch must contain two equally sized patches per axis")
    height, width = image.shape[-2:]
    minimum = size // 2
    if height == 0 or width == 0:
        image = image.new_zeros((*image.shape[:-2], max(height, minimum), max(width, minimum)))
    else:
        if height < minimum:
            edge = image[..., -1:, :].expand(*image.shape[:-2], minimum - height, width)
            image = torch.cat((image, edge), dim=-2)
        if width < minimum:
            edge = image[..., -1:].expand(*image.shape[:-1], minimum - width)
            image = torch.cat((image, edge), dim=-1)
    pad_h, pad_w = (-image.size(-2)) % size, (-image.size(-1)) % size
    if pad_h:
        image = torch.cat((image, image[..., :pad_h, :]), dim=-2)
    if pad_w:
        image = torch.cat((image, image[..., :pad_w]), dim=-1)
    return image


class VisionPatchEncoder(nn.Module):
    """Encode an NCHW image as row-major merged-patch tokens."""

    def __init__(self, config: SenseNovaU16Config) -> None:
        super().__init__()
        self.config = config
        self.embeddings = nn.Module()
        self.embeddings.patch_embedding = nn.Conv2d(
            config.num_channels, config.vision_hidden_size, config.patch_size, stride=config.patch_size
        )
        self.embeddings.dense_embedding = nn.Conv2d(
            config.vision_hidden_size, config.hidden_size, 2, stride=2
        )

    def forward(self, image: Tensor) -> Tensor:
        image = pad_to_merged_patch_size(image, self.config.merged_patch_size)
        patches = F.gelu(self.embeddings.patch_embedding(image))
        batch, channels, height, width = patches.shape
        patches = apply_vision_rope(
            patches.flatten(2).transpose(1, 2), height, width, self.config.rope_theta_vision
        )
        grid = patches.transpose(1, 2).reshape(batch, channels, height, width)
        return self.embeddings.dense_embedding(grid).flatten(2).transpose(1, 2)


class RGBDecoderHead(nn.Module):
    def __init__(self, config: SenseNovaU16Config) -> None:
        super().__init__()
        channels = config.hidden_size // 4
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels // 4, config.num_channels * 8**2, 3, padding=1)

    def forward(self, grid: Tensor) -> Tensor:
        grid = F.gelu(self.conv1(F.pixel_shuffle(grid, 2)))
        return F.pixel_shuffle(self.conv2(F.pixel_shuffle(grid, 2)), 8)
