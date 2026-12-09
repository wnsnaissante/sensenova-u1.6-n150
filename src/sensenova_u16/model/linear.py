"""Combine checkpoint projections while their weights are still on the host."""

import torch
from torch import nn


def combine_projections(module: nn.Module, *names: str) -> nn.Linear:
    weights = [getattr(module, name).weight for name in names]
    if any(w.device.type != "cpu" for w in weights):
        raise ValueError("combine projections on CPU before transfer and block-float packing")
    weight = torch.cat([w.detach() for w in weights])
    out_features, in_features = weight.shape
    fused = nn.Linear(in_features, out_features, bias=False, device="meta")
    fused.weight = nn.Parameter(weight, requires_grad=weights[0].requires_grad)
    for name in names:
        setattr(module, name, None)
    return fused.train(module.training)
