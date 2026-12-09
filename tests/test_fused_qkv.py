"""CPU and opt-in Wormhole checks for the fused QKV projection."""

import os
from dataclasses import replace

import kohakutt
import pytest
import torch
from safetensors.torch import save_file

from scripts.audit_ops import make_reference
from sensenova_u16.metrics import tensor_parity_metrics
from sensenova_u16.model import (
    GenerationBackbone, GenerationLayer, MoTAttention, SenseNovaU16Config,
    UnderstandingBackbone, UnderstandingLayer, fused_qk_rope,
)
from sensenova_u16.model.attention import fuse_qkv_linear
from sensenova_u16.model.rope import prepare_mrope
from sensenova_u16.weights import load_generation_branch, load_understanding_branch
from test_fused_qk_rope import cpu_norm_rope64, spatial_order


CONFIG = replace(SenseNovaU16Config.tiny(), head_dim=128)


@pytest.mark.parametrize("fused_rope", [False, True])
@pytest.mark.parametrize("generation", [False, True])
@torch.no_grad()
def test_qkv_attention_parity(monkeypatch, fused_rope, generation):
    torch.manual_seed(19)
    attn = MoTAttention(CONFIG, generation=generation).bfloat16().requires_grad_(False).eval()
    x = torch.randn(2, 35, CONFIG.hidden_size, dtype=torch.bfloat16)
    next_x = torch.randn_like(x[:, :1])
    if fused_rope:
        fused_qk_rope.prepare_fused_qk_rope(attn)
        monkeypatch.setattr(fused_qk_rope, "norm_rope64", cpu_norm_rope64)
    positions = torch.randint(0, 100, (2, 3, 36))
    rope_dtype = torch.float32 if fused_rope else x.dtype
    rope = prepare_mrope(positions[..., :-1], CONFIG, rope_dtype)
    next_rope = prepare_mrope(positions[..., -1:], CONFIG, rope_dtype)
    expected = attn(x, rope)
    expected_next = attn(next_x, next_rope, expected[1])

    fuse_qkv_linear(attn)
    projection = attn.qkv_proj
    fuse_qkv_linear(attn)
    assert attn.qkv_proj is projection
    assert not projection.weight.requires_grad and not projection.training
    actual = attn(x, rope)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(attn(next_x, next_rope, actual[1]), expected_next, atol=0, rtol=0)
    value = actual[1][1]
    assert value.untyped_storage().nbytes() == value.numel() * value.element_size()


@pytest.mark.parametrize(("branch_type", "layer_type", "load"), [
    (UnderstandingBackbone, UnderstandingLayer, load_understanding_branch),
    (GenerationBackbone, GenerationLayer, load_generation_branch),
])
@pytest.mark.parametrize(("flags", "fused_qkv"), [
    pytest.param({}, True, id="default"),
    pytest.param({"KTT_FUSED_QKV": "0"}, False, id="qkv-disabled"),
    pytest.param({"KTT_FUSED_LINEAR": "0", "KTT_FUSED_QKV": "1"}, False, id="linear-disabled"),
])
def test_streamed_qkv_before_transfer_and_packing(
    tmp_path, monkeypatch, branch_type, layer_type, load, flags, fused_qkv,
):
    reference = branch_type(CONFIG).bfloat16().eval()
    path = tmp_path / "model.safetensors"
    save_file(reference.state_dict(), path)
    for name in ("KTT_FUSED_LINEAR", "KTT_FUSED_QKV", "KTT_FUSED_QK_ROPE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in flags.items():
        monkeypatch.setenv(name, value)
    device = torch.device("tt:0")
    tensor_to = torch.Tensor.to
    layer_to = layer_type.to
    transferred, packed = [], []

    def redirect(tensor, *args, **kwargs):
        if args and args[0] == device:
            args = (torch.device("cpu"), *args[1:])
        if kwargs.get("device") == device:
            kwargs["device"] = torch.device("cpu")
        return tensor_to(tensor, *args, **kwargs)

    def check_projection(layer, index):
        attn = layer.self_attn
        original = reference.language_model.model.layers[index].self_attn.state_dict()
        expected_keys = set(original)
        assert attn.fused_qk_rope
        assert (attn.qkv_proj is not None) == fused_qkv
        weights = []
        for name in ("q", "k", "v"):
            projection = f"{name}_proj{attn.suffix}"
            key = f"{projection}.weight"
            weight = original[key]
            if name != "v":
                weight = spatial_order(weight.T.unflatten(-1, (-1, CONFIG.head_dim))).flatten(-2).T
            if fused_qkv:
                assert getattr(attn, projection) is None
                expected_keys.remove(key)
                weights.append(weight)
            else:
                torch.testing.assert_close(getattr(attn, projection).weight, weight, atol=0, rtol=0)
        if fused_qkv:
            expected_keys.add("qkv_proj.weight")
            torch.testing.assert_close(attn.qkv_proj.weight, torch.cat(weights), atol=0, rtol=0)
        assert attn.state_dict().keys() == expected_keys

    def transfer(layer, *, device):
        assert device.type == "tt" and len(transferred) == len(packed)
        assert all(p.device.type == "cpu" for p in layer.parameters())
        check_projection(layer, len(transferred))
        transferred.append(layer)
        return layer_to(layer, device=device)

    def pack(layer, quant):
        assert quant == "bfp8" and transferred[-1] is layer
        check_projection(layer, len(packed))
        packed.append(layer)

    monkeypatch.setattr(torch.Tensor, "to", redirect)
    monkeypatch.setattr(layer_type, "to", transfer)
    monkeypatch.setattr(kohakutt, "block_float_linears", pack)
    loaded = load(path, CONFIG, device=device, quant="bfp8")
    assert transferred == packed == list(loaded.language_model.model.layers)


@pytest.mark.hw
@pytest.mark.skipif(os.environ.get("KTT_HW") != "1", reason="set KTT_HW=1 to run on tt:0")
@torch.no_grad()
def test_wormhole_fused_qkv_bfp8_layer_parity(tmp_path, monkeypatch):
    for name in ("KTT_FUSED_LINEAR", "KTT_FUSED_QKV", "KTT_FUSED_QK_ROPE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KTT_CPU_FALLBACK", "1")
    config = replace(SenseNovaU16Config(), num_hidden_layers=1, vocab_size=128, pad_token_id=0)
    reference = make_reference(UnderstandingBackbone, config)
    path = tmp_path / "model.safetensors"
    save_file(reference.state_dict(), path)
    generator = torch.Generator().manual_seed(20)
    x = torch.randn(1, 33, config.hidden_size, generator=generator).bfloat16()
    positions = torch.randint(0, 64, (1, 3, 33), generator=generator, dtype=torch.int32)
    ref_layer = reference.language_model.model.layers[0]
    ref_out, (ref_key, ref_value) = ref_layer(x, prepare_mrope(positions, config, x.dtype), None, None)

    device = kohakutt.device(0)
    try:
        kohakutt.reset_fallback_counts()
        target = load_understanding_branch(path, config, device=device, quant="bfp8")
        layer = target.language_model.model.layers[0]
        attn = layer.self_attn
        assert attn.fused_qk_rope
        assert attn.q_proj is attn.k_proj is attn.v_proj is None
        weight = attn.qkv_proj.weight
        assert weight.shape == (6144, 4096) and weight.device == device
        assert kohakutt.storage_format(weight) == "bfp8"
        rope = prepare_mrope(positions.to(device), config, torch.float32)
        out, (key, value) = layer(x.to(device), rope, None, None)
        kohakutt.synchronize(device)
        for actual, expected in ((out, ref_out), (key, spatial_order(ref_key)), (value, ref_value)):
            assert actual.device == device and actual.dtype == torch.bfloat16
            metrics = tensor_parity_metrics(actual, expected)
            assert metrics["finite"] and metrics["cosine"] > 0.999, metrics
            assert metrics["rel_l2"] < 0.02 and 0.99 <= metrics["rms_ratio"] <= 1.01, metrics
        assert kohakutt.fallback_counts() == {}
    finally:
        kohakutt.close(device)
