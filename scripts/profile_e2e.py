"""Benchmark staged SenseNova-U1.6-8B-MoT text-to-image inference on Kohaku-TT.

Set KTT_FUSED_KV=0 to compare against torch.cat. Set KTT_GEN_SDPA=ttnn to
benchmark TT-NN instead of the backend's normal generation SDPA selection.
"""

import argparse
import json
import math
import os
import re
import resource
import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import torch
from PIL import Image
from torch import Tensor, nn

from sensenova_u16.model import GenerationBackbone, PrefixCache
from sensenova_u16.pipeline import FlowMatchingEulerScheduler, GenerationRequest, SenseNovaU16Pipeline
from sensenova_u16.pipeline.conditioning import (
    build_generation_prompt, build_unconditional_prompt, condition_input_ids, thw_indexes,
)
from sensenova_u16.pipeline.generation import Denoiser, _move_cache
from sensenova_u16.weights import LoRAMerger, resolve_checkpoint_dir

MIB = 1024 ** 2
type Synchronize = Callable[[], None]


def elapsed_ms(start: float) -> float:
    return (perf_counter() - start) * 1000


def kernel_counts(before: dict, after: dict) -> dict:
    """Kohaku-TT's own program launches and SDPA routes during one stage."""
    return {
        "own_programs": after["programs"] - before["programs"],
        "attention_calls": {
            name: value - before[name] for name, value in after.items()
            if name.startswith("attention_") and value != before[name]
        },
    }


def profile_understanding(
    checkpoint: Path, args: argparse.Namespace, request: GenerationRequest,
    device: torch.device, synchronize: Synchronize,
) -> tuple[SenseNovaU16Pipeline, dict[str, PrefixCache], dict]:
    start = perf_counter()
    pipeline = SenseNovaU16Pipeline(
        checkpoint, device=device, quant=args.quant, compile_denoiser=args.compile,
    )
    unconditional = build_unconditional_prompt()
    prompts = {"conditional": build_generation_prompt(request.prompt) if request.prompt else unconditional}
    if request.cfg_scale != 1.0:
        prompts["unconditional"] = unconditional

    inputs = {}
    for name, prompt in prompts.items():
        # Match conditioning.prefill's text-only path, with tokenization and THW indexing timed on CPU.
        tokens = [token for token in pipeline.understanding.tokenizer.encode(prompt, add_special_tokens=False)
                  if token != 151643]
        ids = condition_input_ids(torch.tensor([tokens], device="cpu"), ())
        inputs[name] = ids, thw_indexes(ids, ()).int()
    conditioning_ms = elapsed_ms(start)

    prefixes = {}
    prefill_ms = snapshot_ms = 0.0
    start = perf_counter()
    with pipeline.understanding.branch(load_lm_head=False) as branch:
        synchronize()
        load_ms = elapsed_ms(start)
        for name, (ids, positions) in inputs.items():
            start = perf_counter()
            _, cache = branch(ids, position_ids=positions, logits_to_keep=1)
            synchronize()
            prefill_ms += elapsed_ms(start)

            start = perf_counter()
            prefixes[name] = _move_cache(cache, "cpu", torch.bfloat16)
            del cache
            synchronize()
            snapshot_ms += elapsed_ms(start)
        start = perf_counter()
    unload_ms = elapsed_ms(start)

    prefix_info = {
        name: {"tokens": inputs[name][0].size(1), "kv_mib": sum(
            tensor.numel() * tensor.element_size() for pair in cache.layers for tensor in pair
        ) / MIB}
        for name, cache in prefixes.items()
    }
    return pipeline, prefixes, {
        "conditioning_ms": conditioning_ms,
        "load_ms": load_ms,
        "prefill_ms": prefill_ms,
        "snapshot_and_unload_ms": snapshot_ms + unload_ms,
        "prefix_tokens": sum(info["tokens"] for info in prefix_info.values()),
        "prefix_kv_mib": sum(info["kv_mib"] for info in prefix_info.values()),
        "prefixes": prefix_info,
    }


def denoise_step(
    denoiser: Denoiser, image: Tensor, index: int, schedule: FlowMatchingEulerScheduler,
    request: GenerationRequest, dtype: torch.dtype, prefixes: dict[str, PrefixCache],
) -> Tensor:
    t = schedule.timesteps[index:index + 1].to(image.device)
    sample = image.to(dtype)
    cond = denoiser(sample, t, prefixes["conditional"]).float()
    negative = prefixes.get("unconditional")
    uncond = denoiser(sample, t, negative).float() if negative is not None else None
    velocity = schedule.mix_cfg(cond, uncond, request.cfg_scale)
    return schedule.step(image, velocity, index)


def module_breakdown(
    gen: GenerationBackbone, step: Callable[[], Tensor], synchronize: Synchronize,
) -> dict:
    """Attribute exclusive wall time at synchronized module entry and exit boundaries."""
    totals = dict.fromkeys(("VisionStem", "Embedders", "Attention", "MLP", "Norms", "RGBHead", "Other"), 0.0)
    active = ["Other"]
    boundary = 0.0

    def checkpoint() -> None:
        nonlocal boundary
        synchronize()
        now = perf_counter()
        totals[active[-1]] += now - boundary
        boundary = now

    with ExitStack() as hooks:
        def track(module: nn.Module, group: str) -> None:
            def enter(*_args) -> None:
                checkpoint()
                active.append(group)

            def leave(*_args) -> None:
                checkpoint()
                active.pop()

            hooks.callback(module.register_forward_pre_hook(enter).remove)
            hooks.callback(module.register_forward_hook(leave).remove)

        model = gen.language_model.model
        track(gen.fm_modules["vision_model_mot_gen"], "VisionStem")
        track(gen.fm_modules["timestep_embedder"], "Embedders")
        track(gen.fm_modules["noise_scale_embedder"], "Embedders")
        for layer in model.layers:
            # The layer's exclusive time includes both RMSNorms and both functional residual adds.
            track(layer, "Norms")
            track(layer.self_attn, "Attention")
            track(layer.mlp_mot_gen, "MLP")
        track(model.norm_mot_gen, "RGBHead")
        track(gen.fm_modules["fm_head"], "RGBHead")

        synchronize()
        start = boundary = perf_counter()
        profiled_image = step()
        checkpoint()
        del profiled_image
        duration = boundary - start

    return {
        "step_ms": duration * 1000,
        "groups": {name: {"ms": seconds * 1000, "percent": 100 * seconds / duration}
                   for name, seconds in totals.items()},
    }


def profile_generation(
    pipeline: SenseNovaU16Pipeline, cpu_prefixes: dict[str, PrefixCache], args: argparse.Namespace,
    request: GenerationRequest, synchronize: Synchronize,
) -> dict:
    start = perf_counter()
    if args.lora is not None:
        pipeline.lora = LoRAMerger(args.lora.expanduser(), scale=args.lora_scale)
    with pipeline._generation_branch() as gen:
        synchronize()
        load_ms = elapsed_ms(start)
        config = gen.config
        weight = gen.language_model.model.norm_mot_gen.weight
        device, dtype = weight.device, weight.dtype
        del weight

        start = perf_counter()
        prefixes = {name: _move_cache(cache, device, dtype) for name, cache in cpu_prefixes.items()}
        synchronize()
        upload_ms = elapsed_ms(start)

        start = perf_counter()
        schedule = FlowMatchingEulerScheduler(request.steps, request.shift)
        image = schedule.initial_noise(
            request.height, request.width, request.seed, device=device,
            base_seq_len=config.noise_scale_base_image_seq_len,
            noise_scale=config.noise_scale, maximum=config.noise_scale_max_value,
        )
        synchronize()
        noise_ms = elapsed_ms(start)

        step_ms = []
        probe_input = None
        denoise_start = step_start = perf_counter()
        with pipeline._denoiser(gen) as denoiser:
            for i in range(request.steps):
                if args.profile_breakdown and i == request.steps - 1:
                    probe_input = image
                image = denoise_step(denoiser, image, i, schedule, request, dtype, prefixes)
                synchronize()
                now = perf_counter()
                step_ms.append((now - step_start) * 1000)
                step_start = now
        del denoiser
        denoise_ms = (step_start - denoise_start) * 1000
        trace_release_ms = elapsed_ms(step_start) if args.compile else None

        start = perf_counter()
        rgb = ((image[0].cpu().float().clamp(-1, 1) + 1) * 127.5).round().byte()
        output = Image.fromarray(rgb.permute(1, 2, 0).contiguous().numpy())
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            output.save(args.output, format="PNG")
        del image
        postprocess_ms = elapsed_ms(start)

        breakdown = None
        if probe_input is not None:
            start = perf_counter()
            breakdown = module_breakdown(gen, lambda: denoise_step(
                gen, probe_input, request.steps - 1, schedule, request, dtype, prefixes,
            ), synchronize)
            del probe_input
            breakdown.update(step_index=request.steps - 1, wall_ms=elapsed_ms(start))

        start = perf_counter()
        del prefixes
    unload_ms = elapsed_ms(start)

    warm = step_ms[1:]
    warm_stats = None
    if warm:
        warm_stats = {"mean": fmean(warm), "min": min(warm), "max": max(warm), "median": median(warm)}
    return {
        "layers": config.num_hidden_layers,
        "load_ms": load_ms,
        "prefix_upload_ms": upload_ms,
        "noise_setup_ms": noise_ms,
        "step_ms": step_ms,
        "cold_ms": step_ms[0],
        "warm_ms": warm_stats,
        "denoise_ms": denoise_ms,
        "trace_release_ms": trace_release_ms,
        "postprocess_and_save_ms": postprocess_ms,
        "breakdown": breakdown,
        "unload_ms": unload_ms,
    }


@torch.inference_mode()
def benchmark(args: argparse.Namespace, request: GenerationRequest) -> dict:
    start = perf_counter()
    checkpoint = resolve_checkpoint_dir(args.model, download=True)
    checkpoint_ms = elapsed_ms(start)
    count_fallbacks = os.environ.get("KTT_CPU_FALLBACK") == "1"
    fallbacks = {} if count_fallbacks else None
    if args.device == "cpu":
        device = torch.device("cpu")
        synchronize = lambda: None
        kohakutt = None
    else:
        import kohakutt

        chip = int(args.device.partition(":")[2] or 0)
        device = kohakutt.device(chip)
        synchronize = lambda: kohakutt.synchronize(device)

    try:
        if kohakutt is not None:
            if count_fallbacks:
                kohakutt.reset_fallback_counts()
            before_prefill = kohakutt.counters()
        pipeline, prefixes, understanding = profile_understanding(checkpoint, args, request, device, synchronize)
        if kohakutt is not None:
            before_generation = kohakutt.counters()
            understanding.update(kernel_counts(before_prefill, before_generation))
        generation = profile_generation(pipeline, prefixes, args, request, synchronize)
        if kohakutt is not None:
            generation.update(kernel_counts(before_generation, kohakutt.counters()))
        if kohakutt is not None and count_fallbacks:
            fallbacks = kohakutt.fallback_counts()
    finally:
        if kohakutt is not None:
            kohakutt.close(device)

    e2e_ms = elapsed_ms(start)
    breakdown = generation["breakdown"]
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    settings = vars(args) | {
        "resolved_checkpoint": str(checkpoint),
        "effective_quant": "bf16" if device.type == "cpu" else args.quant,
        "denoiser_calls_per_step": 1 if request.cfg_scale == 1.0 else 2,
        "attention_env": {name: os.environ.get(name) for name in (
            "KTT_FUSED_KV", "KTT_GEN_SDPA", "KTT_SDPA_FP32_DEST",
        )},
        "kernel_env": {name: os.environ.get(name) for name in (
            "KTT_CUSTOM_KERNELS", "KTT_GEMM", "KTT_OWN_ATTENTION", "KTT_FLASH",
            "KTT_OWN_CONV", "KTT_OWN_UPSAMPLE", "KTT_CONV_COLUMNS",
            "KTT_FUSED_QK_ROPE", "KTT_FUSED_NORM", "KTT_FUSED_SWIGLU", "KTT_FUSED_QKV", "KTT_FUSED_LINEAR",
        )},
    }
    return {
        "settings": settings,
        "checkpoint_resolution_ms": checkpoint_ms,
        "understanding": understanding,
        "generation": generation,
        "e2e_ms": e2e_ms,
        "e2e_excluding_breakdown_ms": e2e_ms - breakdown["wall_ms"] if breakdown else e2e_ms,
        "host_peak_rss_mib": max_rss * (1 if sys.platform == "darwin" else 1024) / MIB,
        "fallback_counts": fallbacks,
    }


def print_report(report: dict) -> None:
    def timing(label: str, ms: float) -> None:
        print(f"  {label:<43} {ms:>10.2f} ms")

    def timings(section: dict, fields: dict[str, str]) -> None:
        for key, label in fields.items():
            timing(label, section[key])

    understanding, generation = report["understanding"], report["generation"]
    settings = report["settings"]
    print(f"\n{settings['device']} · {settings['effective_quant'].upper()} · {generation['layers']} layers · "
          f"{settings['width']}×{settings['height']} · CFG {settings['cfg']:g} · "
          f"{settings['denoiser_calls_per_step']} denoiser call(s)/step")
    timing("Checkpoint resolution", report["checkpoint_resolution_ms"])
    print("\nStage 1  Understanding")
    timings(understanding, {
        "conditioning_ms": "Tokenizer + CPU conditioning prep",
        "load_ms": "Streaming load + packing",
        "prefill_ms": "Synchronized prefix prefill",
        "snapshot_and_unload_ms": "Prefix KV snapshot to CPU + unload",
    })
    print(f"  Prefix cache  {understanding['prefix_tokens']} tokens, {understanding['prefix_kv_mib']:.3f} MiB KV")
    if len(understanding["prefixes"]) > 1:
        for name, prefix in understanding["prefixes"].items():
            print(f"    {name:<14} {prefix['tokens']} tokens, {prefix['kv_mib']:.3f} MiB KV")

    print("\nStage 2  Generation")
    timings(generation, {
        "load_ms": "Streaming load + LoRA merge + packing",
        "prefix_upload_ms": "Prefix KV upload to device",
        "noise_setup_ms": "Schedule + initial noise setup",
    })
    cold_suffix = " (cold/compile)" if settings["compile"] else " (cold)"
    for i, ms in enumerate(generation["step_ms"]):
        timing(f"Step {i}{cold_suffix if i == 0 else ''}", ms)
    if warm := generation["warm_ms"]:
        print(f"  Steps 1–{settings['steps'] - 1} warm (ms/step)  "
              f"mean {warm['mean']:.2f} · min {warm['min']:.2f} · max {warm['max']:.2f} · median {warm['median']:.2f}")
        if settings["compile"]:
            print("  Warm steps can include Kohaku-TT trace capture.")
    else:
        print("  Warm steps  n/a")
    timing("Total denoising", generation["denoise_ms"])
    if "attention_calls" in generation:
        for label, stage in (("Understanding", understanding), ("Generation", generation)):
            print(f"  {label} SDPA calls (all passes)  {stage['attention_calls']}")
            print(f"  {label} Kohaku-TT program launches  {stage['own_programs']}")
    if generation["trace_release_ms"] is not None:
        timing("Compiled trace release", generation["trace_release_ms"])
    timing("Image postprocessing & save", generation["postprocess_and_save_ms"])

    if breakdown := generation["breakdown"]:
        print(f"\n  Synchronized eager breakdown · replay of step {breakdown['step_index']}")
        for name, result in breakdown["groups"].items():
            print(f"    {name:<13} {result['ms']:>10.2f} ms  {result['percent']:>6.2f}%")
        timing("  Total instrumented step", breakdown["step_ms"])
        print("  Other includes shared RoPE setup, tensor preparation, CFG, and the Euler update.")
    timing("Generation unload", generation["unload_ms"])

    print()
    timing("Total E2E wall clock", report["e2e_ms"])
    if breakdown is not None:
        timing("E2E excluding the breakdown pass", report["e2e_excluding_breakdown_ms"])
    print(f"  Host peak RSS                               {report['host_peak_rss_mib']:>10.2f} MiB")
    if report["fallback_counts"] is not None:
        print(f"  Kohaku-TT CPU fallback counts  {json.dumps(report['fallback_counts'], sort_keys=True)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", required=True, help="local checkpoint path or Hugging Face repo ID")
    parser.add_argument("--lora", type=Path, help="optional generation LoRA safetensors")
    parser.add_argument("--lora-scale", type=float, default=1.0, help="adapter weight multiplier")
    parser.add_argument("--prompt", default="A clean poster titled Hello Wormhole with a minimalist robot",
                        help="text-to-image prompt")
    parser.add_argument("--height", type=int, default=1024, help="image height in pixels")
    parser.add_argument("--width", type=int, default=1024, help="image width in pixels")
    parser.add_argument("--steps", type=int, default=8, help="Euler denoising steps")
    parser.add_argument("--cfg", type=float, default=1.0, help="classifier-free guidance scale")
    parser.add_argument("--shift", type=float, default=3.0, help="flow schedule shift")
    parser.add_argument("--seed", type=int, default=42, help="initial noise seed")
    parser.add_argument("--quant", choices=("bfp8", "bfp4", "bf16"), default="bfp8", help="TT weight format")
    parser.add_argument("--device", default="tt:0", help="tt, tt:N, or cpu (uses BF16 on CPU)")
    parser.add_argument("--compile", action="store_true", help="compile the TT denoiser with ktt_tt, dynamic=False")
    parser.add_argument("--profile-breakdown", action="store_true",
                        help="replay the final step with synchronized eager hooks")
    parser.add_argument("--output", type=Path, help="optional PNG output path")
    parser.add_argument("--json-out", type=Path, help="optional structured timing JSON path")
    args = parser.parse_args()

    if args.device != "cpu" and not re.fullmatch(r"tt(?::[0-9]+)?", args.device):
        parser.error("--device must be cpu, tt, or tt:N")
    if args.compile and args.device == "cpu":
        parser.error("--compile requires a TT device")
    if not math.isfinite(args.shift) or args.shift <= 0:
        parser.error("--shift must be positive and finite")
    if not math.isfinite(args.lora_scale):
        parser.error("--lora-scale must be finite")
    try:
        request = GenerationRequest(
            args.prompt, height=args.height, width=args.width, steps=args.steps,
            cfg_scale=args.cfg, shift=args.shift, seed=args.seed,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.output is not None:
        args.output = args.output.expanduser()
    if args.json_out is not None:
        args.json_out = args.json_out.expanduser()
        if args.output is not None and args.output.resolve() == args.json_out.resolve():
            parser.error("--output and --json-out must use different paths")

    report = benchmark(args, request)
    print_report(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, default=str, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
