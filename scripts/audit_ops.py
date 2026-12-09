"""Audit SenseNova operations and BF16 parity without downloading a checkpoint.

Example: KTT_CPU_FALLBACK=1 python scripts/audit_ops.py --mode full-1layer --quant bfp8
"""

import argparse
import math
import os
import re
from dataclasses import replace
from time import perf_counter

import torch
from torch import nn

from sensenova_u16.metrics import image_parity_metrics, logit_parity_metrics, tensor_parity_metrics
from sensenova_u16.model import GenerationBackbone, SenseNovaU16Config, UnderstandingBackbone
from sensenova_u16.pipeline.conditioning import block_causal_mask
from sensenova_u16.pipeline.sampling import FlowMatchingEulerScheduler


def full_layer_config(layers=1):
    return replace(SenseNovaU16Config(), num_hidden_layers=layers)


@torch.no_grad()
def make_reference(branch_type, config, *, seed=42, outlier_scale=1.0):
    """Allocate and initialize deterministic CPU BF16 weights directly."""
    with torch.device("meta"):
        branch = branch_type(config).eval().requires_grad_(False)
    branch.bfloat16().to_empty(device="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for module in branch.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
            if outlier_scale > 1.0 and isinstance(module, nn.Linear):
                # Packing transposes linear weights, so these rows become outliers
                # among adjacent output channels in the same block.
                module.weight[::64].mul_(outlier_scale)
    return branch


def copy_to_device(reference, device, quant, *, repeat_kv=False):
    with torch.device("meta"):
        branch = type(reference)(reference.config, repeat_kv=repeat_kv).eval().requires_grad_(False)
    branch.load_state_dict(
        {name: weight.to(device) for name, weight in reference.state_dict().items()}, assign=True,
    )
    if device.type == "tt" and quant != "bf16":
        from kohakutt import block_float_linears

        block_float_linears(branch, quant)
    return branch


def report_parity(name, actual, reference, *, extra_metrics=None):
    actual, reference = actual.cpu(), reference.cpu()
    metrics = tensor_parity_metrics(actual, reference)
    if extra_metrics is not None:
        metrics.update(extra_metrics(actual, reference))
    values = " ".join(f"{key}={value if isinstance(value, bool) else format(value, '.6g')}"
                      for key, value in metrics.items())
    print(f"  {name:<18} {values}")
    if not metrics["finite"]:
        raise ValueError(f"non-finite output in {name} parity comparison")


def report_understanding(actual, reference):
    logits, cache = actual
    ref_logits, ref_cache = reference
    report_parity("logits", logits, ref_logits, extra_metrics=logit_parity_metrics)
    next_time = cache.next_time.cpu()
    report_parity("next time", next_time, ref_cache.next_time)
    torch.testing.assert_close(next_time, ref_cache.next_time, check_dtype=False)
    for i, ((key, value), (ref_key, ref_value)) in enumerate(zip(cache.layers, ref_cache.layers, strict=True)):
        report_parity(f"layer {i} key", key, ref_key)
        report_parity(f"layer {i} value", value, ref_value)


def time_step(name, step, synchronize, *, repetitions, warmups):
    print(name, flush=True)
    for _ in range(warmups):
        step()
    synchronize()
    start = perf_counter()
    for _ in range(repetitions):
        result = step()
        synchronize()
    latency = (perf_counter() - start) * 1000 / repetitions
    print(f"  {latency:.3f} ms per warm step ({repetitions} calls)")
    return result


def reference_positions(text_length, rows, cols, before_image):
    text = torch.arange(text_length, dtype=torch.int32)
    grid = torch.arange(rows * cols, dtype=torch.int32)
    time = torch.cat((text[:before_image], torch.full_like(grid, before_image), text[before_image:] + 1))
    zeros = torch.zeros_like(text)
    height = torch.cat((zeros[:before_image], grid // cols, zeros[before_image:]))
    width = torch.cat((zeros[:before_image], grid % cols, zeros[before_image:]))
    return torch.stack((time, height, width)).unsqueeze(0)


def image_prefill(branch, forward, ids, image, positions, mask, before_image):
    embeds = branch.language_model.model.embed_tokens(ids)
    patches = branch.vision_model(image)
    inputs = torch.cat((embeds[:, :before_image], patches, embeds[:, before_image:]), dim=1)
    output = forward(inputs_embeds=inputs, position_ids=positions, attention_mask=mask, logits_to_keep=1)
    return output, patches


def audit_understanding(args, config, device, image, sample, timed, compile_step):
    reference = make_reference(UnderstandingBackbone, config, outlier_scale=args.outlier_scale)
    target = copy_to_device(reference, device, args.quant, repeat_kv=args.repeat_kv)
    forward = compile_step(target)
    ids = torch.randint(1, config.vocab_size, (1, 17), generator=sample, dtype=torch.int32)
    ids_tt = ids.to(device)

    text_ref = reference(ids)
    text = timed("Understanding text-only causal prefill", lambda: forward(ids_tt))
    report_understanding(text, text_ref)

    next_id = text_ref[0][:, -1:].argmax(dim=-1).int()
    next_id_tt = next_id.to(device)
    decoded_ref = reference(next_id, text_ref[1])
    decoded = timed("Understanding cached decode", lambda: forward(next_id_tt, text[1]))
    report_understanding(decoded, decoded_ref)

    before_image = 3
    size = config.merged_patch_size
    rows, cols = (args.height + size - 1) // size, (args.width + size - 1) // size
    pos = reference_positions(ids.size(1), rows, cols, before_image)
    mask = block_causal_mask(pos, image.dtype)
    image_tt, pos_tt, mask_tt = image.to(device), pos.to(device), mask.to(device)
    block_ref, patches_ref = image_prefill(reference, reference, ids, image, pos, mask, before_image)
    block, patches = timed(
        "Understanding reference-image block-causal prefill",
        lambda: image_prefill(target, forward, ids_tt, image_tt, pos_tt, mask_tt, before_image),
    )
    report_parity("vision patches", patches, patches_ref)
    report_understanding(block, block_ref)
    return block_ref[1], block[1]


def denoise_rgb(forward, image, prefix, schedule):
    """Run Euler updates in FP32 and pass BF16 images to the denoiser."""
    for i, time in enumerate(schedule.timesteps[:-1].split(1)):
        velocity = forward(image.bfloat16(), time.to(image.device), prefix).float()
        image = schedule.step(image, velocity, i)
    return image


def audit_generation(args, config, device, image, prefixes, timed, compile_step):
    reference = make_reference(GenerationBackbone, config, seed=43, outlier_scale=args.outlier_scale)
    target = copy_to_device(reference, device, args.quant, repeat_kv=args.repeat_kv)
    forward = compile_step(target)
    cpu_prefix, target_prefix = prefixes
    time = torch.tensor([0.375], dtype=torch.float32)
    image_tt, time_tt = image.to(device), time.to(device)
    expected = reference(image, time, cpu_prefix)
    actual = timed(
        "Generation unmasked rectangular attention and RGB decode",
        lambda: forward(image_tt, time_tt, target_prefix),
    )
    actual = actual.cpu()
    report_parity("velocity", actual, expected)
    # Recover the cropped RGB prediction so the shared input image cannot hide decoder error.
    scale = (1 - time).view(-1, 1, 1, 1)
    report_parity("predicted RGB", image.float() - actual * scale, image.float() - expected * scale,
                  extra_metrics=image_parity_metrics)

    print(f"Generation {args.denoise_steps}-step flow-matching Euler denoising", flush=True)
    schedule = FlowMatchingEulerScheduler(args.denoise_steps)
    noise = schedule.initial_noise(
        args.height, args.width, seed=123, base_seq_len=config.noise_scale_base_image_seq_len,
        noise_scale=config.noise_scale, maximum=config.noise_scale_max_value,
    )
    ref_rgb = denoise_rgb(reference, noise, cpu_prefix, schedule)
    rgb = denoise_rgb(forward, noise.to(device), target_prefix, schedule)
    report_parity("final denoised RGB", rgb, ref_rgb, extra_metrics=image_parity_metrics)


@torch.no_grad()
def run_audit(args, device, synchronize):
    config = full_layer_config() if args.mode == "full-1layer" else SenseNovaU16Config.tiny()
    if args.layers is not None:
        config = replace(config, num_hidden_layers=args.layers)
    print(f"Layers={config.num_hidden_layers}, outlier scale={args.outlier_scale:g}")
    sample = torch.Generator().manual_seed(123)
    image = (0.125 * torch.randn(1, 3, args.height, args.width, generator=sample)).bfloat16()
    if args.compile:
        from kohakutt.torch_backend import compiler

        compiler.register()

    def compile_step(model):
        if args.compile:
            return torch.compile(model, backend="ktt_tt", dynamic=False)
        return model

    def timed(name, step):
        # A compiled graph runs eagerly twice, then captures, then replays.
        return time_step(name, step, synchronize, repetitions=args.steps, warmups=4 if args.compile else 1)

    prefixes = audit_understanding(args, config, device, image, sample, timed, compile_step)
    if args.compile:
        compiler.release()
        torch.compiler.reset()
    audit_generation(args, config, device, image, prefixes, timed, compile_step)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="tt:0", help="tt, tt:N, or cpu (uses BF16 on CPU)")
    parser.add_argument("--mode", choices=("tiny", "full-1layer"), default="tiny")
    parser.add_argument("--layers", type=positive_int, help="transformer layers (default: 1 for full-1layer, 2 for tiny)")
    parser.add_argument("--quant", choices=("bf16", "bfp8", "bfp4"), default="bf16")
    parser.add_argument("--outlier-scale", type=float, default=1.0,
                        help="scale sparse linear output channels before quantization when greater than 1")
    parser.add_argument("--repeat-kv", action="store_true", help="expand KV heads before attention")
    parser.add_argument("--compile", action="store_true", help="compile expert forwards with the ktt_tt backend")
    parser.add_argument("--height", type=positive_int, default=47)
    parser.add_argument("--width", type=positive_int, default=65)
    parser.add_argument("--steps", type=positive_int, default=3, help="timed steps per case after warm-up")
    parser.add_argument("--denoise-steps", type=positive_int, default=4, help="Euler denoising steps (default: 4)")
    args = parser.parse_args()
    if not math.isfinite(args.outlier_scale):
        parser.error("--outlier-scale must be finite")

    if args.device == "cpu":
        if args.compile:
            parser.error("--compile requires a TT device")
        print(f"{args.mode} on CPU with BF16 weights, repeat KV={args.repeat_kv}")
        run_audit(args, torch.device("cpu"), lambda: None)
        return
    if not re.fullmatch(r"tt(?::[0-9]+)?", args.device):
        parser.error("--device must be cpu, tt, or tt:N")

    import kohakutt

    chip = int(args.device.split(":")[-1]) if ":" in args.device else 0
    device = kohakutt.device(chip)
    count_fallbacks = os.environ.get("KTT_CPU_FALLBACK") == "1"
    print(f"{args.mode} on TT chip {chip} with {args.quant.upper()} weights, repeat KV={args.repeat_kv}")
    try:
        if count_fallbacks:
            kohakutt.reset_fallback_counts()
        run_audit(args, device, lambda: kohakutt.synchronize(device))
    finally:
        try:
            if count_fallbacks:
                print(f"Kohaku-TT CPU fallback counts {kohakutt.fallback_counts()}", flush=True)
        finally:
            kohakutt.close(device)


if __name__ == "__main__":
    main()
