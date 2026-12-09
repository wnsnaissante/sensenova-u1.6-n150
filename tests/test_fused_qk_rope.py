"""Offline checks for the TT projection layout, fused arithmetic and denoising cache."""

import copy
import os
from dataclasses import replace
from unittest.mock import patch

import kohakutt
import kohakutt.dsl as kd
import pytest
import torch
from kohakutt.dsl.metal import N150S_WORKER
from safetensors.torch import save_file

from sensenova_u16.model import GenerationBackbone, MoTAttention, SenseNovaU16Config, UnderstandingBackbone
from sensenova_u16.model import fused_qk_rope as fused
from sensenova_u16.model.rope import prepare_mrope
from sensenova_u16.pipeline.generation import _move_cache
from sensenova_u16.weights import load_generation_branch, load_understanding_branch, unload_branch


CONFIG = replace(SenseNovaU16Config.tiny(), head_dim=128, num_hidden_layers=1)


def cpu_norm_rope64(x, c, s, eps, batched):
    assert x.is_contiguous() and x.size(-1) == 64
    assert c.dtype == s.dtype == torch.float32
    assert c.shape == s.shape == (x.size(0), 1, x.size(2), 64)
    assert batched == int(c.size(0) > 1)
    a = x.float()
    lo, hi = a.chunk(2, dim=-1)
    r = torch.rsqrt(a.square().mean(dim=-1, keepdim=True) + eps)
    return ((a * c + torch.cat((-hi, lo), dim=-1) * s) * r).to(x.dtype)


def spatial_order(x):
    t, h0, h1, w0, w1 = x.split((64, 16, 16, 16, 16), dim=-1)
    return torch.cat((t, h0, w0, h1, w1), dim=-1)


@pytest.mark.parametrize(("dtype", "batch"), [(torch.float32, 2), (torch.bfloat16, 1), (torch.bfloat16, 2)])
@torch.no_grad()
def test_projection_and_attention_parity(dtype, batch, monkeypatch):
    torch.manual_seed(412)
    ref = MoTAttention(CONFIG).to(dtype)
    for name in ("q_norm", "k_norm", "q_norm_hw", "k_norm_hw"):
        getattr(ref, name).weight.normal_()
    target = copy.deepcopy(ref)
    fused.prepare_fused_qk_rope(target)
    fused.prepare_fused_qk_rope(target)  # Preparation is idempotent.
    monkeypatch.setattr(fused, "norm_rope64", cpu_norm_rope64)
    # Different coordinates on every axis and in every batch, crossing a tile boundary.
    x = torch.randn(batch, 35, CONFIG.hidden_size, dtype=dtype)
    positions = torch.randint(0, 200, (batch, 3, 35))
    rope = prepare_mrope(positions, CONFIG, torch.float32)
    ref_rope = prepare_mrope(positions, CONFIG, dtype)
    folded = fused.fold_qk_tables(target, fused.paired_tables(rope))
    for name, heads in (("q", CONFIG.num_attention_heads), ("k", CONFIG.num_key_value_heads)):
        actual = target._apply_rotary(getattr(target, name + "_proj")(x), name, heads, folded)
        expected = spatial_order(ref._apply_rotary(getattr(ref, name + "_proj")(x), name, heads, ref_rope))
        # The eager BF16 path rounds normalization, table values, products and their sum.
        atol = 2e-6 if dtype == torch.float32 else 0.035
        rtol = 2e-6 if dtype == torch.float32 else 0.012
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    output, (key, value) = target(x, rope)
    expected, (ref_key, ref_value) = ref(x, ref_rope)
    torch.testing.assert_close(key, spatial_order(ref_key), atol=atol, rtol=rtol)
    torch.testing.assert_close(value, ref_value, atol=0, rtol=0)
    torch.testing.assert_close(output, expected, atol=2e-6 if dtype == torch.float32 else 0.008, rtol=rtol)


@pytest.mark.parametrize("batch", [1, 3])
def test_wormhole_offline_plan_and_cpp(batch):
    x = kd.like((batch, 8, 65, 64), torch.bfloat16)
    table = kd.like((batch, 1, 65, 64), torch.float32)
    args = x, table, table, 1e-6, int(batch > 1)
    report = fused.norm_rope64.plan(*args, machine=N150S_WORKER).report()
    assert "exact sum of squares" in report and "launches 1" in report
    for role in ("dm0", "compute", "dm1"):
        source = fused.norm_rope64.source(*args, role=role, machine=N150S_WORKER)
        assert "#include" in source and "kernel_main" in source.lower()


@pytest.mark.hw
@pytest.mark.skipif(os.environ.get("KTT_HW") != "1", reason="set KTT_HW=1 to run on tt:0")
def test_kernel_on_device():
    device = kohakutt.device(0)
    try:
        for batch in (1, 3):
            x = torch.randn(batch, 4, 65, 64).bfloat16()
            c, s = torch.randn(2, batch, 1, 65, 64).unbind()
            batched = int(batch > 1)
            expected = cpu_norm_rope64(x, c, s, 1e-6, batched)
            got = fused.norm_rope64(x.to(device), c.to(device), s.to(device), 1e-6, batched)
            torch.testing.assert_close(got.cpu(), expected, atol=0.015625, rtol=0.008)
    finally:
        kohakutt.close(device)


@torch.no_grad()
def test_branches_share_key_layout_and_reuse_tables(monkeypatch):
    torch.manual_seed(91)
    reference = UnderstandingBackbone(CONFIG).eval()
    gen_ref = GenerationBackbone(CONFIG).eval()
    und, gen = copy.deepcopy(reference), copy.deepcopy(gen_ref)
    for branch in (und, gen):
        fused.prepare_fused_qk_rope(branch)
    monkeypatch.setattr(fused, "norm_rope64", cpu_norm_rope64)
    prefixes = []
    for length in (3, 7):
        ids = torch.randint(0, CONFIG.vocab_size, (1, length))
        logits, cache = und(ids)
        ref_logits, standard = reference(ids)
        torch.testing.assert_close(logits, ref_logits)
        staged = _move_cache(cache, "cpu", torch.float32)
        torch.testing.assert_close(und(ids[:, :1], staged)[0], reference(ids[:, :1], standard)[0])
        prefixes.append((staged, standard))

    image, times = torch.randn(2, 3, 37, 65), torch.tensor([0.1, 0.3])
    with patch.object(fused, "fold_qk_tables", wraps=fused.fold_qk_tables) as fold:
        for step in range(8):
            for cache, standard in prefixes:
                velocity = gen(image, times + step / 100, cache)
                expected = gen_ref(image, times + step / 100, standard)
                torch.testing.assert_close(velocity, expected, atol=1e-5, rtol=1e-5)
        assert fold.call_count == 2 * CONFIG.num_hidden_layers
        # The same number of tokens in a transposed grid needs different H/W phases.
        gen(image.transpose(2, 3), times, prefixes[1][0])
        assert fold.call_count == 3 * CONFIG.num_hidden_layers
    with pytest.raises(ValueError, match="prefix key layout"):
        gen(image, times, prefixes[0][1])
    unload_branch(gen)
    assert not gen._fused_rope_cache


@pytest.mark.parametrize(("load", "branch_type", "quant", "disable"), [
    (load_understanding_branch, UnderstandingBackbone, "bfp8", False),
    (load_generation_branch, GenerationBackbone, "bf16", False),
    (load_generation_branch, GenerationBackbone, "bfp8", True),
])
def test_loader_prepares_cpu_weights_before_packing(tmp_path, monkeypatch, load, branch_type, quant, disable):
    ref = branch_type(CONFIG).bfloat16().eval()
    path = tmp_path / "model.safetensors"
    save_file(ref.state_dict(), path)
    monkeypatch.setenv("KTT_FUSED_QK_ROPE", "0" if disable else "1")
    monkeypatch.setenv("KTT_FUSED_LINEAR", "0")  # Inspect the individual prepared projections.
    device = torch.device("tt:0")
    real_to = torch.Tensor.to

    def redirect(tensor, *args, **kwargs):
        if args and args[0] == device:
            args = (torch.device("cpu"), *args[1:])
        if kwargs.get("device") == device:
            kwargs["device"] = torch.device("cpu")
        return real_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", redirect)

    def check(layer):
        attn = layer.self_attn
        assert attn.fused_qk_rope == (not disable)
        for name in ("q_proj", "k_proj"):
            key = name + attn.suffix
            weight = getattr(ref.language_model.model.layers[0].self_attn, key).weight
            expected = spatial_order(weight.T.unflatten(-1, (-1, 128))).flatten(-2).T
            torch.testing.assert_close(getattr(attn, key).weight, weight if disable else expected)

    with patch.object(kohakutt, "block_float_linears", side_effect=lambda layer, _: check(layer)) as pack:
        branch = load(path, CONFIG, device=device, quant=quant)
    check(branch.language_model.model.layers[0])
    assert pack.call_count == int(quant == "bfp8")
