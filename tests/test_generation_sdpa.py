"""Generation-only TT-NN selection and ragged, unmasked grouped attention."""

import os
from types import SimpleNamespace

import kohakutt
import pytest
import torch
from torch.nn import functional as F

from sensenova_u16.model.mot_blocks import _generation_sdpa


@pytest.fixture
def tt_tokens(monkeypatch):
    monkeypatch.setenv("KTT_GEN_SDPA", "ttnn")
    monkeypatch.delenv("KTT_SDPA_FP32_DEST", raising=False)
    return SimpleNamespace(device=torch.device("tt:0"), dtype=torch.bfloat16, shape=(1, 1024, 4096))


@torch.inference_mode()
def test_generation_sdpa_scope_and_restore(tt_tokens):
    original = kohakutt.current_numerics()
    with _generation_sdpa(tt_tokens, 128):
        assert kohakutt.current_numerics().attention_kernels == ("ttnn",)
    assert kohakutt.current_numerics() == original
    with kohakutt.sdpa_kernel("flash"), _generation_sdpa(tt_tokens, 128):
        assert kohakutt.current_numerics().attention_kernels == ("flash",)
    assert kohakutt.current_numerics() == original


@torch.inference_mode()
def test_generation_sdpa_guards(tt_tokens, monkeypatch):
    original = kohakutt.current_numerics()
    with _generation_sdpa(torch.empty(1, 1024, 128, dtype=torch.bfloat16), 128):
        assert kohakutt.current_numerics() == original
    with _generation_sdpa(tt_tokens, 16):
        assert kohakutt.current_numerics() == original
    monkeypatch.setenv("KTT_SDPA_FP32_DEST", "1")
    with _generation_sdpa(tt_tokens, 128):
        assert kohakutt.current_numerics() == original
    monkeypatch.delenv("KTT_SDPA_FP32_DEST")
    monkeypatch.setenv("KTT_GEN_SDPA", "auto")
    with _generation_sdpa(tt_tokens, 128):
        assert kohakutt.current_numerics() == original


@pytest.mark.hw
@pytest.mark.skipif(os.environ.get("KTT_HW") != "1", reason="set KTT_HW=1 to run on tt:0")
@torch.inference_mode()
def test_wormhole_generation_sdpa_ragged_gqa(monkeypatch):
    monkeypatch.setenv("KTT_GEN_SDPA", "ttnn")
    monkeypatch.delenv("KTT_SDPA_FP32_DEST", raising=False)
    monkeypatch.setenv("KTT_CPU_FALLBACK", "1")
    # Uniform scores. Only the six real rows of the last key tile contribute.
    query = torch.zeros(1, 8, 1024, 128, dtype=torch.bfloat16)
    key = torch.zeros(1, 2, 1286, 128, dtype=query.dtype)
    value = torch.zeros_like(key)
    value[:, 0, -6:] = 128
    value[:, 1, -6:] = -128
    expected = value.float().mean(dim=2, keepdim=True).repeat_interleave(4, dim=1).expand_as(query)

    device = kohakutt.device(0)
    try:
        kohakutt.reset_fallback_counts()
        q, k, v = (tensor.to(device) for tensor in (query, key, value))
        before = kohakutt.counters()["attention_ttnn"]
        with _generation_sdpa(q[:, 0], 128):
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        kohakutt.synchronize(device)
        assert kohakutt.counters()["attention_ttnn"] == before + 1
        assert out.device == device and out.dtype == query.dtype
        torch.testing.assert_close(out.cpu().float(), expected, rtol=0.015, atol=0)
        assert kohakutt.fallback_counts() == {}
    finally:
        kohakutt.close(device)
