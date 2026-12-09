"""Offline checks for tensor, logit, and image parity metrics."""

import math

import pytest
import torch

from sensenova_u16.metrics import image_parity_metrics, logit_parity_metrics, tensor_parity_metrics


def test_tensor_identity():
    ref = torch.tensor([[1, -2], [3, -4]], dtype=torch.bfloat16)
    metrics = tensor_parity_metrics(ref.clone(), ref)
    assert metrics == pytest.approx({
        "finite": True, "cosine": 1.0, "rel_l2": 0.0, "rmse": 0.0, "rms_ratio": 1.0,
        "mean_abs_diff": 0.0, "p99_abs_diff": 0.0, "p999_abs_diff": 0.0,
        "max_abs_diff": 0.0, "allclose_rate": 1.0,
    })
    assert metrics["finite"] is True


def test_tensor_scale_drift_with_perfect_cosine():
    ref = torch.tensor([3.0, -4.0])
    metrics = tensor_parity_metrics(ref * 1.25, ref)
    assert metrics["cosine"] == 1.0
    assert metrics["rel_l2"] == pytest.approx(0.25)
    assert metrics["rms_ratio"] == pytest.approx(1.25)


def test_tensor_error_distribution_and_allclose():
    ref = torch.tensor([0.0, 2.0, -2.0, 0.0])
    actual = torch.tensor([0.125, 2.375, -2.5, 0.25])
    metrics = tensor_parity_metrics(actual, ref, rtol=0.125, atol=0.125)
    assert metrics["allclose_rate"] == 0.5
    assert metrics["rmse"] == pytest.approx(math.sqrt((1 + 9 + 16 + 4) / 256))
    assert metrics["mean_abs_diff"] == pytest.approx(0.3125)
    assert metrics["p99_abs_diff"] == pytest.approx(0.49625)
    assert metrics["p999_abs_diff"] == pytest.approx(0.499625)
    assert metrics["max_abs_diff"] == 0.5


def test_tensor_zero_reference_and_nonfinite_values():
    zero = torch.zeros(1)
    assert tensor_parity_metrics(zero, zero)["cosine"] == 1.0
    metrics = tensor_parity_metrics(torch.ones(1), zero)
    assert metrics["cosine"] == 0.0
    assert metrics["rel_l2"] == metrics["rms_ratio"] == 1e12

    actual = torch.tensor([0, float("inf"), 1, float("nan")])
    ref = torch.tensor([0, 1, float("inf"), 0])
    metrics = tensor_parity_metrics(actual, ref)
    assert metrics["finite"] is False
    assert metrics["allclose_rate"] == 0.25
    assert math.isnan(metrics["rel_l2"])


def test_logit_identity_with_small_vocabulary():
    ref = torch.tensor([0.0, 1.0, 2.0], dtype=torch.bfloat16)
    assert logit_parity_metrics(ref.clone(), ref) == {
        "top1_match_rate": 1.0, "top5_overlap": 1.0, "kl_div": 0.0,
    }


def test_logit_rank_overlap_and_kl_direction():
    ref = torch.tensor([[[6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6]]], dtype=torch.bfloat16)
    actual = torch.tensor([[[7, 5, 4, 3, 1, 2], [6, 2, 3, 4, 5, 1]]], dtype=torch.bfloat16)
    metrics = logit_parity_metrics(actual, ref)
    normalizer = sum(math.exp(i) for i in range(1, 7))
    actual_normalizer = normalizer + math.exp(7) - math.exp(6)
    first_kl = (math.exp(2) - math.exp(1) - math.exp(6)) / normalizer + math.log(actual_normalizer / normalizer)
    second_kl = 5 * (math.exp(6) - math.exp(1)) / normalizer
    expected_kl = (first_kl + second_kl) / 2
    assert metrics == pytest.approx({"top1_match_rate": 0.5, "top5_overlap": 0.8, "kl_div": expected_kl})


def test_logit_kl_with_zero_reference_probability():
    metrics = logit_parity_metrics(torch.zeros(2), torch.tensor([0.0, -math.inf]))
    assert metrics["kl_div"] == pytest.approx(math.log(2))


def test_image_identity():
    ref = torch.linspace(-1, 1, 3 * 11 * 13).reshape(1, 3, 11, 13)
    assert image_parity_metrics(ref.clone(), ref) == {"psnr_db": math.inf, "ssim": 1.0}


def test_image_psnr_and_ssim_for_constant_small_images():
    ref = torch.full((3, 2, 5), 0.25)
    metrics = image_parity_metrics(ref * 2, ref, data_range=1.0)
    assert metrics["psnr_db"] == pytest.approx(20 * math.log10(4))
    assert metrics["ssim"] == pytest.approx((2 * 0.5 * 0.25 + 0.01**2) / (0.5**2 + 0.25**2 + 0.01**2))


def test_ssim_distinguishes_spatial_arrangements_with_equal_psnr():
    ref = torch.zeros(1, 3, 21, 21)
    localized, spread = ref.clone(), ref.clone()
    localized[..., :7, :7] = 1
    spread[..., ::3, ::3] = 1
    localized_metrics = image_parity_metrics(localized, ref)
    spread_metrics = image_parity_metrics(spread, ref)
    assert localized_metrics["psnr_db"] == pytest.approx(spread_metrics["psnr_db"])
    assert localized_metrics["ssim"] > spread_metrics["ssim"]
