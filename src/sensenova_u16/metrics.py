"""Compare activations, token distributions, and RGB images across devices."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def _comparison_pair(actual: Tensor, ref: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    if actual.shape != ref.shape:
        raise ValueError(f"shape mismatch {tuple(actual.shape)} vs {tuple(ref.shape)}")
    if actual.numel() == 0:
        raise ValueError("parity metrics require nonempty tensors")
    return actual.detach().cpu().to(dtype), ref.detach().cpu().to(dtype)


def tensor_parity_metrics(
    actual: Tensor, ref: Tensor, rtol: float = 1e-2, atol: float = 1e-2,
) -> dict[str, float | bool]:
    """Compare flattened tensors, assigning cosine 1 to a pair of zero tensors.

    Nonfinite elements fail the allclose comparison and leave the error statistics undefined.
    """
    actual, ref = (tensor.flatten() for tensor in _comparison_pair(actual, ref, torch.float64))
    valid = torch.isfinite(actual) & torch.isfinite(ref)
    finite = valid.all().item()
    abs_diff = (actual - ref).abs()
    allclose_rate = (valid & (abs_diff <= atol + rtol * ref.abs())).double().mean().item()

    if finite:
        count_sqrt = math.sqrt(actual.numel())
        actual_norm, ref_norm = actual.norm().item(), ref.norm().item()
        diff_norm = abs_diff.norm().item()
        if actual_norm and ref_norm:
            cosine = (torch.dot(actual, ref) / (actual_norm * ref_norm)).clamp(-1, 1).item()
        else:
            cosine = float(actual_norm == ref_norm)
        rel_l2 = diff_norm / max(ref_norm, 1e-12)
        rmse = diff_norm / count_sqrt
        rms_ratio = (actual_norm / count_sqrt) / max(ref_norm / count_sqrt, 1e-12)
        mean_abs_diff = abs_diff.mean().item()

        # Use linear interpolation over sorted errors without a tensor size limit.
        sorted_diff = abs_diff.sort().values
        ranks = sorted_diff.new_tensor([0.99, 0.999]) * (sorted_diff.numel() - 1)
        lower, upper = ranks.floor().long(), ranks.ceil().long()
        p99_abs_diff, p999_abs_diff = sorted_diff[lower].lerp(sorted_diff[upper], ranks - lower).tolist()
        max_abs_diff = sorted_diff[-1].item()
    else:
        cosine = rel_l2 = rmse = rms_ratio = mean_abs_diff = math.nan
        p99_abs_diff = p999_abs_diff = max_abs_diff = math.nan

    return {
        "finite": finite,
        "cosine": cosine,
        "rel_l2": rel_l2,
        "rmse": rmse,
        "rms_ratio": rms_ratio,
        "mean_abs_diff": mean_abs_diff,
        "p99_abs_diff": p99_abs_diff,
        "p999_abs_diff": p999_abs_diff,
        "max_abs_diff": max_abs_diff,
        "allclose_rate": allclose_rate,
    }


def logit_parity_metrics(actual_logits: Tensor, ref_logits: Tensor) -> dict[str, float]:
    """Compare logits over all positions, with vocabulary along the last dimension."""
    actual, ref = _comparison_pair(actual_logits, ref_logits, torch.float32)
    if actual.ndim == 0:
        raise ValueError("logits require a vocabulary dimension")

    top1_match = actual.argmax(dim=-1) == ref.argmax(dim=-1)
    k = min(5, actual.size(-1))
    actual_top = actual.topk(k, dim=-1).indices
    ref_top = ref.topk(k, dim=-1).indices
    top5_match = (actual_top.unsqueeze(-1) == ref_top.unsqueeze(-2)).any(dim=-1)
    ref_log_probs = ref.log_softmax(dim=-1)
    kl = F.kl_div(actual.log_softmax(dim=-1), ref_log_probs, reduction="none", log_target=True)
    kl = kl.masked_fill(ref_log_probs.isneginf(), 0.0)
    return {
        "top1_match_rate": top1_match.float().mean().item(),
        "top5_overlap": top5_match.float().mean().item(),
        "kl_div": kl.sum(dim=-1).mean().clamp_min(0).item(),
    }


@torch.autocast(device_type="cpu", enabled=False)
def image_parity_metrics(actual_rgb: Tensor, ref_rgb: Tensor, data_range: float = 2.0) -> dict[str, float]:
    """Return PSNR and 7x7 Gaussian SSIM for CHW or NCHW images."""
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive and finite")
    actual, ref = _comparison_pair(actual_rgb, ref_rgb, torch.float64)
    if actual.ndim not in (3, 4):
        raise ValueError("expected CHW or NCHW images")
    rmse = (actual - ref).norm().item() / math.sqrt(actual.numel())
    psnr = math.inf if rmse == 0 else 20 * (math.log10(data_range) - math.log10(rmse))

    actual, ref = actual.float(), ref.float()
    if actual.ndim == 3:
        actual, ref = actual.unsqueeze(0), ref.unsqueeze(0)

    coords = torch.arange(-3, 4, dtype=torch.float32, device="cpu")
    gaussian = (-0.5 * (coords / 1.5).square()).exp()
    gaussian /= gaussian.sum()
    channels, height, width = actual.shape[-3:]
    window = torch.outer(gaussian, gaussian).expand(channels, 1, 7, 7).contiguous()
    # Center each channel for more accurate FP32 variances in nearly flat regions.
    actual_offset = actual.mean(dim=(-2, -1), keepdim=True)
    ref_offset = ref.mean(dim=(-2, -1), keepdim=True)
    actual, ref = actual - actual_offset, ref - ref_offset
    moments = torch.cat((actual, ref, actual.square(), ref.square(), actual * ref), dim=0)
    if height < 7 or width < 7:
        moments = F.pad(moments, (0, max(7 - width, 0), 0, max(7 - height, 0)), mode="replicate")
    local_actual, local_ref, actual_second, ref_second, cross = F.conv2d(moments, window, groups=channels).chunk(5)
    actual_mean, ref_mean = local_actual + actual_offset, local_ref + ref_offset
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    luminance = (2 * actual_mean * ref_mean + c1) / (actual_mean.square() + ref_mean.square() + c1)
    covariance = cross - local_actual * local_ref
    variance_sum = (actual_second - local_actual.square()) + (ref_second - local_ref.square())
    structure = (2 * covariance + c2) / (variance_sum + c2)
    return {"psnr_db": psnr, "ssim": (luminance * structure).mean().clamp(-1, 1).item()}
