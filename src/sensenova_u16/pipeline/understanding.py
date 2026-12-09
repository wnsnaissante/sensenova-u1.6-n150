"""Multimodal prefill and single-token cached decoding with the understanding expert."""

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor

from ..model import SenseNovaU16Config, UnderstandingBackbone
from ..weights import load_understanding_branch, unload_branch
from .conditioning import (
    IM_END_ID, TokenizerProtocol, build_understanding_prompt, encode_references, load_tokenizer,
    prefill, reference_grid,
)


def _sample(logits: Tensor, temperature: float, top_p: float, rng: torch.Generator | None) -> int:
    scores = logits[0, -1].cpu().float()
    if temperature == 0:
        return int(scores.argmax().item())
    probs, indices = (scores / temperature).softmax(-1).sort(descending=True)
    # Include the token whose probability crosses the nucleus threshold.
    probs.masked_fill_(probs.cumsum(0) - probs >= top_p, 0)
    return int(indices[torch.multinomial(probs, 1, generator=rng)].item())


class UnderstandingPipeline:
    def __init__(
        self, model: str | Path | None = None, *, config: SenseNovaU16Config | None = None,
        tokenizer: TokenizerProtocol | None = None, device: str | torch.device = "tt:0",
        quant: str = "bfp8", repeat_kv: bool = False, understanding: UnderstandingBackbone | None = None,
    ) -> None:
        if tokenizer is None:
            if model is None:
                raise ValueError("provide a local model path or a tokenizer")
            tokenizer = load_tokenizer(model)
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        self.device = device
        self.quant = quant
        self.repeat_kv = repeat_kv
        self._injected = understanding

    @contextmanager
    def branch(self, *, load_lm_head: bool) -> Iterator[UnderstandingBackbone]:
        """Stream and release owned weights. Injected modules remain caller-owned."""
        if self._injected is not None:
            if load_lm_head and self._injected.language_model.lm_head is None:
                raise ValueError("decoding requires an injected branch with an LM head")
            yield self._injected
            return
        if self.model is None:
            raise ValueError("provide a model path to load the understanding branch")
        branch = load_understanding_branch(
            self.model, self.config, device=self.device, quant=self.quant, repeat_kv=self.repeat_kv,
            load_lm_head=load_lm_head, keep_embed_on_cpu=True,
        )
        try:
            yield branch
        finally:
            unload_branch(branch)

    @torch.inference_mode()
    def understand(
        self, prompt: str, images: Sequence[Image.Image] = (), *, max_new_tokens: int = 256,
        temperature: float = 0.0, top_p: float = 1.0, seed: int | None = None,
    ) -> str:
        if max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("expected nonnegative token limit and temperature, and top_p in (0, 1]")
        if not max_new_tokens:
            return ""
        rng = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
        output: list[int] = []
        with self.branch(load_lm_head=True) as branch:
            grids = [reference_grid(image, branch.config.merged_patch_size) for image in images]
            logits, cache = prefill(branch, self.tokenizer, build_understanding_prompt(prompt),
                                    grids, encode_references(branch, images))
            for step in range(max_new_tokens):
                if logits is None:
                    raise ValueError("understanding branch returned no logits")
                token = _sample(logits, temperature, top_p, rng)
                if token == IM_END_ID:
                    break
                output.append(token)
                if step + 1 < max_new_tokens:
                    t = cache.next_time
                    zero = torch.zeros_like(t)
                    position = torch.stack((t, zero, zero), dim=1).unsqueeze(-1)
                    logits, cache = branch(torch.tensor([[token]], device="cpu"),
                                           cache, position_ids=position, logits_to_keep=1)
        return self.tokenizer.decode(output, skip_special_tokens=True)

    __call__ = understand
