"""Review each generated image with the model, then apply its requested edit."""

import re
from dataclasses import dataclass, replace

from PIL import Image

from .conditioning import build_critique_prompt
from .generation import GenerationRequest, SenseNovaU16Pipeline


@dataclass(frozen=True)
class SelfCorrectionPass:
    """One generated image, plus the review of that image when available."""

    index: int
    image: Image.Image
    critique: str | None = None
    correction: str | None = None

    @property
    def approved(self) -> bool:
        return self.critique is not None and self.correction is None


@dataclass(frozen=True)
class SelfCorrectionResult:
    image: Image.Image
    passes: tuple[SelfCorrectionPass, ...]

    @property
    def approved(self) -> bool:
        return self.passes[-1].approved


def parse_critique(text: str) -> str | None:
    """Return the edit instruction or None for an explicit approval."""
    answer = text.strip()
    if re.fullmatch(r"APPROVED[.!]?", answer, re.IGNORECASE):
        return None
    edit = re.fullmatch(r"EDIT\s*:\s*(.+)", answer, re.IGNORECASE | re.DOTALL)
    if edit and edit[1].strip():
        return edit[1].strip()
    raise ValueError(f"expected APPROVED or EDIT: <instruction> in model critique, received {text!r}")


class SelfCorrectionPipeline:
    def __init__(self, generation: SenseNovaU16Pipeline) -> None:
        self.generation = generation

    def run(self, request: GenerationRequest, *, max_passes: int = 5) -> SelfCorrectionResult:
        if max_passes < 0:
            raise ValueError("max_passes must be nonnegative")
        current = self.generation.generate(request, stage_branches=True).image
        history = [SelfCorrectionPass(0, current)]
        for i in range(1, max_passes + 1):
            critique = self.generation.understanding.understand(build_critique_prompt(request.prompt), [current])
            edit = parse_critique(critique)
            history[-1] = replace(history[-1], critique=critique, correction=edit)
            if edit is None:
                break
            revision = replace(request, prompt=edit, reference_images=(current,))
            current = self.generation.generate(revision, stage_branches=True).image
            history.append(SelfCorrectionPass(i, current))
        return SelfCorrectionResult(current, tuple(history))

    __call__ = run
