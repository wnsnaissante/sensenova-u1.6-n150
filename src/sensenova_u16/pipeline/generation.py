"""Two-stage text-to-image generation and reference image editing."""

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from ..model import GenerationBackbone, PrefixCache, SenseNovaU16Config, UnderstandingBackbone
from ..weights import LoRAMerger, load_generation_branch, unload_branch
from .conditioning import (
    TokenizerProtocol, build_generation_prompt, build_unconditional_prompt, encode_references,
    prefill, reference_grid,
)
from .sampling import FlowMatchingEulerScheduler
from .understanding import UnderstandingPipeline

type Denoiser = Callable[[torch.Tensor, torch.Tensor, PrefixCache], torch.Tensor]


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    reference_images: Sequence[Image.Image] = ()
    height: int = 1024
    width: int = 1024
    steps: int = 50
    cfg_scale: float = 4.0
    shift: float = 3.0
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.height, self.width, self.steps) < 1:
            raise ValueError("height, width and steps must be positive")
        if not math.isfinite(self.cfg_scale):
            raise ValueError("cfg_scale must be finite")


@dataclass(frozen=True)
class GenerationResult:
    image: Image.Image
    seed: int


def _move_cache(cache: PrefixCache, device: str | torch.device, dtype: torch.dtype) -> PrefixCache:
    layers = tuple((k.to(device=device, dtype=dtype), v.to(device=device, dtype=dtype))
                   for k, v in cache.layers)
    return PrefixCache(layers, cache.next_time.to(device=device, dtype=torch.int32))


class SenseNovaU16Pipeline:
    def __init__(
        self, model: str | Path | None = None, *, config: SenseNovaU16Config | None = None,
        tokenizer: TokenizerProtocol | None = None, device: str | torch.device = "tt:0",
        quant: str = "bfp8", lora: LoRAMerger | str | Path | None = None, lora_scale: float = 1.0,
        repeat_kv: bool = False, compile_denoiser: bool = False, stage_branches: bool = True,
        understanding: UnderstandingBackbone | None = None, generation: GenerationBackbone | None = None,
    ) -> None:
        self.understanding = UnderstandingPipeline(
            model, config=config, tokenizer=tokenizer, device=device, quant=quant,
            repeat_kv=repeat_kv, understanding=understanding,
        )
        self.lora = LoRAMerger(lora, scale=lora_scale) if isinstance(lora, (str, Path)) else lora
        if generation is not None and self.lora is not None:
            raise ValueError("merge the LoRA into the injected generation branch before use")
        self._injected = generation
        self.stage_branches = stage_branches
        self.compile_denoiser = compile_denoiser

    @contextmanager
    def _generation_branch(self) -> Iterator[GenerationBackbone]:
        if self._injected is not None:
            yield self._injected
            return
        source = self.understanding
        if source.model is None:
            raise ValueError("provide a model path to load the generation branch")
        branch = load_generation_branch(
            source.model, source.config, device=source.device, quant=source.quant, lora=self.lora,
            repeat_kv=source.repeat_kv,
        )
        try:
            yield branch
        finally:
            unload_branch(branch)

    def _prefixes(
        self, branch: UnderstandingBackbone, request: GenerationRequest, stage_branches: bool,
    ) -> tuple[PrefixCache, PrefixCache | None]:
        grids = [reference_grid(image, branch.config.merged_patch_size) for image in request.reference_images]
        features = encode_references(branch, request.reference_images)
        unconditional = build_unconditional_prompt()

        def encode(prompt: str, image_only: bool = False) -> PrefixCache:
            _, cache = prefill(branch, self.understanding.tokenizer, prompt, grids, features,
                               image_only=image_only)
            return _move_cache(cache, "cpu", torch.bfloat16) if stage_branches else cache

        positive = encode(build_generation_prompt(request.prompt) if request.prompt else unconditional)
        negative = encode(unconditional, image_only=bool(grids)) if request.cfg_scale != 1.0 else None
        return positive, negative

    @contextmanager
    def _denoiser(self, gen: GenerationBackbone) -> Iterator[Denoiser]:
        if not self.compile_denoiser:
            yield gen
            return
        from kohakutt.torch_backend.compiler import CAPTURED

        # ktt_tt retains captured traces (and their static weight inputs) globally.
        # Isolate this load's compilation and release its traces before unstaging.
        existing = set(CAPTURED)
        weights = {id(p) for p in gen.parameters()}
        try:
            yield torch.compile(gen, backend="ktt_tt", dynamic=False, isolate_recompiles=True)
        finally:
            for trace in set(CAPTURED) - existing:
                if any(id(t) in weights for t in trace.inputs):
                    trace.release()
                    CAPTURED.remove(trace)

    def _denoise(
        self, gen: GenerationBackbone, denoiser: Denoiser, request: GenerationRequest,
        schedule: FlowMatchingEulerScheduler,
        positive: PrefixCache, negative: PrefixCache | None,
    ) -> Image.Image:
        weight = gen.language_model.model.norm_mot_gen.weight
        positive = _move_cache(positive, weight.device, weight.dtype)
        if negative is not None:
            negative = _move_cache(negative, weight.device, weight.dtype)
        config = gen.config
        image = schedule.initial_noise(
            request.height, request.width, request.seed, device=weight.device,
            base_seq_len=config.noise_scale_base_image_seq_len,
            noise_scale=config.noise_scale, maximum=config.noise_scale_max_value,
        )
        for i in range(request.steps):
            t = schedule.timesteps[i:i + 1].to(weight.device)
            sample = image.to(weight.dtype)
            cond = denoiser(sample, t, positive).float()
            uncond = denoiser(sample, t, negative).float() if negative is not None else None
            velocity = schedule.mix_cfg(cond, uncond, request.cfg_scale)
            image = schedule.step(image, velocity, i)
        rgb = ((image[0].cpu().float().clamp(-1, 1) + 1) * 127.5).round().byte()
        return Image.fromarray(rgb.permute(1, 2, 0).contiguous().numpy())

    @torch.inference_mode()
    def generate(
        self, request: GenerationRequest, *, stage_branches: bool | None = None,
    ) -> GenerationResult:
        schedule = FlowMatchingEulerScheduler(request.steps, request.shift)
        staged = self.stage_branches if stage_branches is None else stage_branches
        with ExitStack() as resident:
            # A staged prefill releases all owned weights before opening the denoiser.
            with ExitStack() as prefill_stage:
                owner = prefill_stage if staged else resident
                branch = owner.enter_context(self.understanding.branch(load_lm_head=False))
                positive, negative = self._prefixes(branch, request, staged)
            with self._generation_branch() as gen, self._denoiser(gen) as denoiser:
                image = self._denoise(gen, denoiser, request, schedule, positive, negative)
        return GenerationResult(image, request.seed)

    __call__ = generate
