"""Wormhole plans and opt-in device parity for the MoT activation kernels."""

import os

import kohakutt
import kohakutt.dsl as kd
import pytest
import torch
from kohakutt.dsl.metal import N150S_WORKER
from torch.nn import functional as F

from sensenova_u16.metrics import tensor_parity_metrics
from sensenova_u16.model import RMSNorm
from sensenova_u16.model import fused_ops as fused


SHAPES = [(1, 1024, 4096), (1, 262, 4096), (1, 1, 4096), (1, 1024, 12288)]
EPS = 1e-6


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kernel", [fused.rms_norm_kernel, fused.add_rms_norm_kernel, fused.swiglu_kernel],
                         ids=lambda k: k.name)
def test_wormhole_plan_and_cpp(shape, kernel):
    _, rows, width = shape
    x, scale = kd.like(shape), kd.like((width,))
    tile_rows = (rows + 31) // 32
    tiles = tile_rows * (width // 32)
    if kernel is fused.swiglu_kernel:
        args = (x, x)
    elif kernel is fused.add_rms_norm_kernel:
        args = (x, x, scale, EPS)
    else:
        args = (x, scale, EPS)

    plan = kernel.plan(*args, machine=N150S_WORKER)
    assert "launches 1" in plan.report()
    if kernel is fused.swiglu_kernel:
        assert plan.units == tiles and plan.block == 1
    else:
        assert plan.units == tile_rows and plan.group == 8
        assert "exact" in plan.report() and "fp32" in plan.report()
    outputs = 2 if kernel is fused.add_rms_norm_kernel else 1
    assert plan.bytes_written == outputs * tiles * 32 * 32 * 2
    for role in ("dm0", "compute", "dm1"):
        source = kernel.source(*args, role=role, machine=N150S_WORKER)
        assert "#include" in source and "kernel_main" in source.lower()


def test_independent_env_toggles(monkeypatch):
    monkeypatch.delenv("KTT_FUSED_NORM", raising=False)
    monkeypatch.delenv("KTT_FUSED_SWIGLU", raising=False)
    assert fused.fused_norm_enabled() and fused.fused_swiglu_enabled()
    monkeypatch.setenv("KTT_FUSED_NORM", "0")
    assert not fused.fused_norm_enabled() and fused.fused_swiglu_enabled()
    monkeypatch.setenv("KTT_FUSED_NORM", "1")
    monkeypatch.setenv("KTT_FUSED_SWIGLU", "0")
    assert fused.fused_norm_enabled() and not fused.fused_swiglu_enabled()


def test_residual_kernel_runs_inside_norm_hooks(monkeypatch):
    norm = RMSNorm(32)
    x, delta = torch.randn(2, 1, 3, 32).unbind()
    expected = x + delta
    events = []

    def residual_kernel(x, delta, weight, eps):
        events.append("kernel")
        hidden = x + delta
        return hidden, F.rms_norm(hidden, weight.shape, weight, eps)

    monkeypatch.setattr(norm, "_use_fused", lambda _: True)
    monkeypatch.setattr(fused, "add_rms_norm_tt", residual_kernel)
    with norm.register_forward_pre_hook(lambda *_: events.append("enter")), \
            norm.register_forward_hook(lambda *_: events.append("leave")):
        hidden, normed = norm.add_residual(x, delta)
    assert events == ["enter", "kernel", "leave"]
    torch.testing.assert_close(hidden, expected)
    torch.testing.assert_close(normed, F.rms_norm(expected, (32,), norm.weight, norm.eps))


@pytest.fixture(scope="module")
def tt():
    device = kohakutt.device(0)
    try:
        yield device
    finally:
        kohakutt.close(device)


def assert_parity(actual, expected):
    assert actual.device.type == "tt" and actual.dtype == expected.dtype
    metrics = tensor_parity_metrics(actual, expected)
    assert metrics["finite"] and metrics["cosine"] > 0.999, metrics
    assert metrics["rel_l2"] < 0.02, metrics
    assert 0.99 <= metrics["rms_ratio"] <= 1.01, metrics


@pytest.mark.hw
@pytest.mark.skipif(os.environ.get("KTT_HW") != "1", reason="set KTT_HW=1 to run on tt:0")
@pytest.mark.parametrize("shape", SHAPES)
@torch.no_grad()
def test_wormhole_parity(tt, shape):
    gen = torch.Generator().manual_seed(413)
    x = torch.randn(shape, generator=gen).bfloat16()
    delta = torch.randn(shape, generator=gen).bfloat16()
    scale = torch.randn(shape[-1], generator=gen).bfloat16()
    x_tt, delta_tt, scale_tt = x.to(tt), delta.to(tt), scale.to(tt)

    assert_parity(fused.rms_norm_tt(x_tt, scale_tt, EPS), F.rms_norm(x, scale.shape, scale, EPS))
    hidden, normed = fused.add_rms_norm_tt(x_tt, delta_tt, scale_tt, EPS)
    expected = x + delta
    assert_parity(hidden, expected)
    assert_parity(normed, F.rms_norm(expected, scale.shape, scale, EPS))
    assert_parity(fused.swiglu_tt(x_tt, delta_tt), F.silu(x) * delta)
