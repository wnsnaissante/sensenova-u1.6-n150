"""Compare the Wormhole backends in fresh processes on a single card."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

UNFUSED = dict(KTT_FUSED_QK_ROPE="0", KTT_FUSED_NORM="0", KTT_FUSED_SWIGLU="0",
               KTT_FUSED_QKV="0", KTT_FUSED_KV="0")
TTNN_RGB = dict(UNFUSED, KTT_CUSTOM_KERNELS="0", KTT_GEMM="0", KTT_OWN_ATTENTION="0")
ROUTES = {
    # Convolution and pixel shuffle have separate switches in the RGB head.
    "ttnn": dict(TTNN_RGB, KTT_OWN_CONV="0", KTT_OWN_UPSAMPLE="0", KTT_CONV_COLUMNS="0"),
    "ttnn_rgb": TTNN_RGB,
    "kohaku": UNFUSED,
    "fused": {},
    "fused_ttnn": {"KTT_GEN_SDPA": "ttnn"},
    "cat_flash": {"KTT_FUSED_KV": "0"},  # SSIM reference
}


def profile(model: Path, out: Path) -> None:
    env = os.environ.copy()
    for key in {*ROUTES["ttnn"], "KTT_FUSED_LINEAR", "KTT_GEN_SDPA", "KTT_FLASH", "KTT_SDPA_FP32_DEST"}:
        env.pop(key, None)
    env["KTT_CPU_FALLBACK"] = "1"
    for name, overrides in ROUTES.items():
        print(f"\n=== {name} ===", flush=True)
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("profile_e2e.py")),
            "--model", str(model), "--device", "tt:0", "--quant", "bfp8",
            "--height", "1024", "--width", "1024", "--steps", "8", "--cfg", "1",
            "--shift", "3", "--seed", "42", "--profile-breakdown",
            "--prompt", "A clean poster titled Hello Wormhole with a minimalist robot",
            "--output", str(out / f"{name}.png"), "--json-out", str(out / f"{name}.json"),
        ], env=env | overrides, check=True)


def validate_reports(reports: dict) -> None:
    shared = ("resolved_checkpoint", "lora", "lora_scale", "device", "effective_quant", "prompt",
              "height", "width", "seed", "steps", "cfg", "shift", "compile", "profile_breakdown")
    reference = reports["cat_flash"]["settings"]
    for name, report in reports.items():
        settings = report["settings"]
        for key in shared:
            if settings[key] != reference[key]:
                raise SystemExit(f"{name}: {key} does not match the SSIM reference")
        env = settings["kernel_env"] | settings["attention_env"]
        if {key: val for key, val in env.items() if val is not None} != ROUTES[name]:
            raise SystemExit(f"{name}: unexpected kernel environment, check {name}.json")
        if report["fallback_counts"] != {}:
            raise SystemExit(f"{name}: check CPU fallbacks before comparing runs")
        for stage, calls in (("understanding", 42), ("generation", 378)):
            use_ttnn = name in ("ttnn", "ttnn_rgb") or (stage == "generation" and name == "fused_ttnn")
            route = "attention_ttnn" if use_ttnn else "attention_flash"
            if report[stage]["attention_calls"] != {route: calls}:
                raise SystemExit(f"{name}: unexpected {stage} SDPA counts, check {name}.json")
            if name == "ttnn" and report[stage]["own_programs"]:
                raise SystemExit(f"TT-NN baseline ran custom kernels in {stage}")


def summarize(out: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image

    from sensenova_u16.metrics import image_parity_metrics

    def rgb(name: str) -> torch.Tensor:
        with Image.open(out / f"{name}.png") as image:
            return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)

    reports = {name: json.loads((out / f"{name}.json").read_text()) for name in ROUTES}
    validate_reports(reports)
    baseline = reports["ttnn"]["generation"]["warm_ms"]["mean"]
    reference = rgb("cat_flash")
    print(f"{'Route':<12} {'Warm ms/step':>13} {'vs TT-NN':>9} {'E2E s':>8} {'SSIM':>9}")
    for name, report in reports.items():
        step = report["generation"]["warm_ms"]["mean"]
        e2e = report["e2e_excluding_breakdown_ms"] / 1000
        ssim = image_parity_metrics(rgb(name), reference, data_range=255)["ssim"]
        print(f"{name:<12} {step:13.2f} {baseline / step:8.2f}x {e2e:8.2f} {ssim:9.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/sensenova-u1.6-8b-mot-8step"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/backends"))
    parser.add_argument("--summarize-only", action="store_true", help="reuse existing profiles and PNGs")
    args = parser.parse_args()
    if not args.summarize_only:
        profile(args.model, args.output_dir)
    summarize(args.output_dir)
