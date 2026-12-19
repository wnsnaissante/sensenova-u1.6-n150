"""Guard the full-model comparison against mixed runs and silent rerouting."""

import pytest

from scripts.benchmark_backends import ROUTES, validate_reports
from scripts.profile_e2e import kernel_counts


def test_counts_are_per_stage():
    prefill = dict(programs=504, attention_flash=42, attention_ttnn=0)
    finished = dict(programs=4020, attention_flash=42, attention_ttnn=378)
    assert kernel_counts(prefill, finished) == {
        "own_programs": 3516, "attention_calls": {"attention_ttnn": 378},
    }


@pytest.fixture
def reports():
    settings = dict(resolved_checkpoint="merged", lora=None, lora_scale=1, device="tt:0",
                    effective_quant="bfp8", prompt="robot", height=1024, width=1024, seed=42,
                    steps=8, cfg=1, shift=3, compile=False, profile_breakdown=True)
    reports = {}
    for name in ("ttnn", "cat_flash"):
        route = "attention_ttnn" if name == "ttnn" else "attention_flash"
        reports[name] = {
            "settings": dict(settings, kernel_env=ROUTES[name].copy(), attention_env={"KTT_GEN_SDPA": None}),
            "understanding": {"attention_calls": {route: 42}, "own_programs": 0},
            "generation": {"attention_calls": {route: 378}, "own_programs": 0},
            "fallback_counts": {},
        }
    return reports


@pytest.mark.parametrize(("section", "key", "value", "error"), [
    ("settings", "seed", 7, "seed"),
    ("settings", "kernel_env", {}, "kernel environment"),
    ("understanding", "attention_calls", {"attention_flash": 42}, "SDPA"),
    ("generation", "own_programs", 54, "custom kernels"),
])
def test_comparison_rejects_incompatible_profiles(reports, section, key, value, error):
    validate_reports(reports)
    reports["ttnn"][section][key] = value
    with pytest.raises(SystemExit, match=error):
        validate_reports(reports)


def test_cpu_fallback_disqualifies_a_run(reports):
    reports["cat_flash"]["fallback_counts"] = {"aten::example": 1}
    with pytest.raises(SystemExit, match="CPU fallbacks"):
        validate_reports(reports)
