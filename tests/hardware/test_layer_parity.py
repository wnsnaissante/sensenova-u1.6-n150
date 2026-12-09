"""Opt-in Wormhole parity checks with synthetic weights and a small streaming checkpoint."""

import os

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from scripts.audit_ops import copy_to_device, denoise_rgb, full_layer_config, make_reference
from sensenova_u16.metrics import image_parity_metrics, logit_parity_metrics, tensor_parity_metrics
from sensenova_u16.model import GenerationBackbone, PrefixCache, SenseNovaU16Config, UnderstandingBackbone
from sensenova_u16.pipeline.sampling import FlowMatchingEulerScheduler
from sensenova_u16.weights import CheckpointIndex, load_generation_branch, load_understanding_branch


pytestmark = [
    pytest.mark.hw,
    pytest.mark.skipif(os.environ.get("KTT_HW") != "1", reason="set KTT_HW=1 to run on tt:0"),
]


@pytest.fixture(scope="module")
def tt():
    import kohakutt

    device = kohakutt.device(0)
    yield kohakutt, device
    kohakutt.close(device)


def assert_parity(actual, expected, quant):
    metrics = tensor_parity_metrics(actual, expected)
    assert metrics["finite"] is True, metrics
    assert metrics["cosine"] > 0.99, metrics
    assert metrics["rel_l2"] < (0.05 if quant == "bf16" else 0.10), metrics
    assert 0.95 <= metrics["rms_ratio"] <= 1.05, metrics


def assert_logit_parity(actual, expected, quant, layers=1):
    actual = actual.cpu()
    assert_parity(actual, expected, quant)
    metrics = logit_parity_metrics(actual, expected)
    if quant == "bfp8" and layers > 1:
        # Synthetic Gaussian logits over 151,936 tokens have small top-1 margins.
        assert metrics["top1_match_rate"] >= 0.85, metrics
        assert metrics["top5_overlap"] >= 0.90, metrics
        assert metrics["kl_div"] < 1e-3, metrics
    else:
        assert metrics["top1_match_rate"] >= (1.0 if quant == "bf16" else 0.95), metrics
        assert metrics["kl_div"] < 0.05, metrics


def assert_rgb_parity(actual, expected, quant):
    actual = actual.cpu()
    assert_parity(actual, expected, quant)
    metrics = image_parity_metrics(actual, expected)
    assert metrics["psnr_db"] > (30.0 if quant == "bf16" else 25.0), metrics
    assert metrics["ssim"] > 0.98, metrics


@pytest.mark.parametrize(("quant", "layers", "prefill_length"), [
    ("bf16", 1, 17),
    ("bfp8", 1, 33),
    pytest.param("bfp8", 4, 33, id="bfp8-4-layer-compounding"),
])
@torch.no_grad()
def test_full_dimension_understanding_prefill_and_decode(tt, quant, layers, prefill_length):
    _, device = tt
    config = full_layer_config(layers)
    assert config.hidden_size == 4096
    reference = make_reference(UnderstandingBackbone, config)
    target = copy_to_device(reference, device, quant)
    ids = torch.randint(1, config.vocab_size, (1, prefill_length),
                        generator=torch.Generator().manual_seed(7), dtype=torch.int32)
    ref_logits, ref_cache = reference(ids)
    logits, cache = target(ids.to(device))
    assert logits.device == device
    assert_logit_parity(logits, ref_logits, quant, layers=layers)

    next_id = ref_logits[:, -1:].argmax(dim=-1).int()
    ref_step, ref_step_cache = reference(next_id, ref_cache)
    step, step_cache = target(next_id.to(device), cache)
    assert_logit_parity(step, ref_step, quant, layers=layers)

    for got, expected, length in ((cache, ref_cache, prefill_length), (step_cache, ref_step_cache, prefill_length + 1)):
        torch.testing.assert_close(got.next_time.cpu(), expected.next_time, check_dtype=False)
        assert len(got.layers) == len(expected.layers) == layers
        for (key, value), (ref_key, ref_value) in zip(got.layers, expected.layers, strict=True):
            assert key.shape == value.shape == (1, config.num_key_value_heads, length, config.head_dim)
            assert_parity(key, ref_key, quant)
            assert_parity(value, ref_value, quant)


@pytest.mark.parametrize("quant", ["bf16", "bfp8"])
@torch.no_grad()
def test_full_layer_generation_without_cpu_fallbacks(tt, quant, monkeypatch):
    kohakutt, device = tt
    monkeypatch.setenv("KTT_CPU_FALLBACK", "1")
    kohakutt.reset_fallback_counts()

    config = full_layer_config()
    reference = make_reference(GenerationBackbone, config)
    target = copy_to_device(reference, device, quant)
    generator = torch.Generator().manual_seed(8)
    image = (0.125 * torch.randn(1, 3, 47, 65, generator=generator)).bfloat16()
    time = torch.tensor([0.375])
    shape = (1, config.num_key_value_heads, 17, config.head_dim)
    key, value = (torch.randn(shape, generator=generator).bfloat16() for _ in range(2))
    next_time = torch.tensor([17], dtype=torch.int32)
    prefix = PrefixCache(((key, value),), next_time)
    tt_prefix = PrefixCache(((key.to(device), value.to(device)),), next_time.to(device))

    expected = reference(image, time, prefix)
    actual = target(image.to(device), time.to(device), tt_prefix)
    kohakutt.synchronize(device)
    assert actual.device == device
    assert actual.shape == image.shape
    actual = actual.cpu()
    assert_parity(actual, expected, quant)
    scale = (1 - time).view(-1, 1, 1, 1)
    assert_rgb_parity(image.float() - actual * scale, image.float() - expected * scale, quant)

    schedule = FlowMatchingEulerScheduler(4)
    noise = schedule.initial_noise(*image.shape[-2:], seed=8)
    expected_rgb = denoise_rgb(reference, noise, prefix, schedule)
    actual_rgb = denoise_rgb(target, noise.to(device), tt_prefix, schedule)
    assert actual_rgb.device == device
    assert_rgb_parity(actual_rgb, expected_rgb, quant)
    assert kohakutt.fallback_counts() == {}


@pytest.mark.parametrize(("branch_type", "load"), [
    (UnderstandingBackbone, load_understanding_branch),
    (GenerationBackbone, load_generation_branch),
])
def test_streaming_packs_each_layer_in_bfp8_on_device(tt, tmp_path, monkeypatch, branch_type, load):
    kohakutt, device = tt
    for name in ("KTT_FUSED_LINEAR", "KTT_FUSED_QKV"):
        monkeypatch.delenv(name, raising=False)
    config = SenseNovaU16Config.tiny()
    reference = make_reference(branch_type, config)
    path = tmp_path / "branch.safetensors"
    save_file(reference.state_dict(), path)
    real_read = CheckpointIndex.get_tensor
    real_pack = kohakutt.block_float_linears
    layer_prefix = "language_model.model.layers."
    read_layers = []
    packed_layers = []

    def read(index, key):
        if key.startswith(layer_prefix):
            layer = int(key.removeprefix(layer_prefix).split(".", 1)[0])
            if not read_layers or layer != read_layers[-1]:
                assert len(packed_layers) == layer
                read_layers.append(layer)
        return real_read(index, key)

    def pack(module, fmt):
        assert fmt == "bfp8"
        attn = module.self_attn
        expected = {"self_attn.qkv_proj", "self_attn.o_proj" + attn.suffix}
        expected.update(f"mlp{attn.suffix}.{name}_proj" for name in ("gate", "up", "down"))
        linears = {name: linear for name, linear in module.named_modules() if isinstance(linear, nn.Linear)}
        assert linears.keys() == expected
        assert all(linear.weight.device == device for linear in linears.values())
        assert all(kohakutt.storage_format(linear.weight) == "BFloat16" for linear in linears.values())
        packed = real_pack(module, fmt)
        assert set(packed) == expected
        assert all(kohakutt.storage_format(linear.weight) == "bfp8" for linear in linears.values())
        packed_layers.append(module)
        return packed

    monkeypatch.setattr(CheckpointIndex, "get_tensor", read)
    monkeypatch.setattr(kohakutt, "block_float_linears", pack)
    loaded = load(path, config, device=device, quant="bfp8")
    kohakutt.synchronize(device)
    assert read_layers == list(range(config.num_hidden_layers))
    assert packed_layers == list(loaded.language_model.model.layers)
