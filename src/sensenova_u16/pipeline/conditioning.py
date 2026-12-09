"""SenseNova chat templates, CPU prefix metadata and multimodal prefill."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image
from torch import Tensor

from ..model import PrefixCache, UnderstandingBackbone

IMAGE_CONTEXT_ID = 151669
IMAGE_START_ID = 151670
IMAGE_END_ID = 151671
IM_START_ID = 151644
IM_END_ID = 151645
NEWLINE_ID = 198
type Grid = tuple[int, int]


SYSTEM_MESSAGE = (
    "You are an image generation and editing assistant that accurately understands and executes "
    "user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you "
    "MUST start with a <think></think> block. Put all reasoning inside the block using plain text. "
    "DO NOT include any image tags. Keep it reasonable and directly useful for producing the final "
    "image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\n"
    "Task Types:\n\nA. Text-to-Image Generation:\n"
    "- Generate a high-quality image based on the user's description.\n"
    "- Ensure visual clarity, semantic consistency, and completeness.\n"
    "- DO NOT introduce elements that contradict or override the user's intent.\n\n"
    "B. Image Editing:\n"
    "- Use the provided image(s) as input or reference for modification or transformation.\n"
    "- The result can be an edited image or a new image based on the reference(s).\n"
    "- Preserve all unspecified attributes unless explicitly changed.\n\n"
    "General Rules:\n"
    "- For any visible text in the image, follow the language specified for the rendered text in "
    "the user's description, not the language of the prompt. If no language is specified, use the "
    "user's input language."
)


def build_generation_prompt(text: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n<img>"
    )


def build_unconditional_prompt() -> str:
    return "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<img>"


class TokenizerProtocol(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str: ...


def load_tokenizer(checkpoint: str | Path) -> TokenizerProtocol:
    """Load a local or cached Qwen tokenizer with SenseNova's image token IDs."""
    from transformers import AutoTokenizer

    path = Path(checkpoint).expanduser()
    source = path.parent if path.is_file() else path
    tokenizer = AutoTokenizer.from_pretrained(
        source, tokenizer_type="qwen2", local_files_only=True, trust_remote_code=False,
        split_special_tokens=False,
    )
    image_tokens = {"<IMG_CONTEXT>": IMAGE_CONTEXT_ID, "<img>": IMAGE_START_ID, "</img>": IMAGE_END_ID}
    extra = [*image_tokens, "<quad>", "</quad>", "<ref>", "</ref>",
             "<box>", "</box>", "<|action_start|>", "<|action_end|>", "<|plugin|>", "<|interpreter|>"]
    extra.extend(f"<FAKE_PAD_{i}>" for i in range(254))
    tokenizer.add_special_tokens({"extra_special_tokens": extra}, replace_extra_special_tokens=False)
    for token, expected in image_tokens.items():
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if encoded != [expected]:
            raise ValueError(
                f"SenseNova tokenizer must encode {token} as {expected}, got {encoded} from {source}. "
                "Use the tokenizer files from the matching checkpoint, including tokenizer_config.json."
            )
    return tokenizer


def build_understanding_prompt(text: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def build_critique_prompt(original_prompt: str) -> str:
    """User turn for the understanding branch's image review."""
    return (
        f"The original image request was:\n{original_prompt}\n\n"
        "Inspect the supplied image against this request, including visible text. "
        "If it satisfies the request, reply with APPROVED. Otherwise reply with "
        "EDIT: followed by one specific instruction that fixes the discrepancies "
        "while preserving everything already correct."
    )


def preprocess_reference(image: Image.Image) -> Tensor:
    """Return CPU float32 ImageNet-normalized RGB, shaped [1, 3, H, W]."""
    rgb = image.convert("RGB")
    pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    pixels = pixels.reshape(rgb.height, rgb.width, 3).permute(2, 0, 1).unsqueeze(0).float() / 255
    mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (pixels - mean) / std


def reference_grid(image: Image.Image, merged_patch_size: int = 32) -> Grid:
    return ((image.height + merged_patch_size - 1) // merged_patch_size,
            (image.width + merged_patch_size - 1) // merged_patch_size)


def _image_block(grid: Grid) -> list[int]:
    h, w = grid
    if min(h, w) < 1:
        raise ValueError("reference grid dimensions must be positive")
    return [IMAGE_START_ID, *([IMAGE_CONTEXT_ID] * (h * w)), IMAGE_END_ID]


def build_image_only_negative_prompt(reference_grids: Sequence[Grid]) -> Tensor:
    """Tokenized editing negative. Adjacent reference blocks have no labels or newlines."""
    values = [IM_START_ID, 872, NEWLINE_ID]
    for grid in reference_grids:
        values.extend(_image_block(grid))
    values.extend((IM_END_ID, NEWLINE_ID, IM_START_ID, 77091, NEWLINE_ID, IMAGE_START_ID))
    return torch.tensor([values], dtype=torch.long, device="cpu")


def condition_input_ids(input_ids: Tensor, reference_grids: Sequence[Grid], image_only: bool = False) -> Tensor:
    if image_only:
        return build_image_only_negative_prompt(reference_grids)
    ids = input_ids.to(device="cpu", dtype=torch.long)
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("expected one tokenized prompt of shape [1, length]")
    if not reference_grids:
        return ids
    values = ids[0].tolist()
    starts = [i for i, token in enumerate(values) if token == IM_START_ID]
    insert_at = starts[1] + 3 if len(starts) > 1 else len(values)
    blocks = []
    for i, grid in enumerate(reference_grids, start=1):
        if len(reference_grids) > 1:
            # Qwen encodes "Image-N:" with one token per decimal digit.
            blocks.extend((1906, 12, *(15 + int(d) for d in str(i)), 25))
        blocks.extend(_image_block(grid))
        blocks.append(NEWLINE_ID)
    values[insert_at:insert_at] = blocks
    return torch.tensor([values], dtype=torch.long, device="cpu")


def thw_indexes(input_ids: Tensor, reference_grids: Sequence[Grid]) -> Tensor:
    values = input_ids[0].cpu()
    selected = values == IMAGE_CONTEXT_ID
    starts = torch.zeros_like(values)
    starts[1:] = values[:-1] == IMAGE_START_ID
    time = (starts + (~selected).long()).cumsum(0) - 1
    height, width = torch.zeros_like(time), torch.zeros_like(time)
    if selected.sum().item() != sum(h * w for h, w in reference_grids):
        raise ValueError("image context token count does not match reference grids")
    if reference_grids:
        positions = [torch.arange(h * w, device="cpu") for h, w in reference_grids]
        height[selected] = torch.cat([p // w for p, (_, w) in zip(positions, reference_grids)])
        width[selected] = torch.cat([p % w for p, (_, w) in zip(positions, reference_grids)])
    return torch.stack((time, height, width)).unsqueeze(0)


def block_causal_mask(time_indexes: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    time = time_indexes[0, 0].cpu()
    pos = torch.arange(time.numel(), device="cpu")
    allowed = (time[:, None] == time[None, :]) | (pos[:, None] >= pos[None, :])
    mask = torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, float("-inf"))
    return mask[None, None]


def encode_references(branch: UnderstandingBackbone, images: Sequence[Image.Image]) -> list[Tensor]:
    weight = branch.vision_model.embeddings.patch_embedding.weight
    return [branch.vision_model(preprocess_reference(image).to(weight)).cpu() for image in images]


def prefill(
    branch: UnderstandingBackbone, tokenizer: TokenizerProtocol, prompt: str,
    grids: Sequence[Grid], features: Sequence[Tensor], *, image_only: bool = False,
) -> tuple[Tensor | None, PrefixCache]:
    tokens = [t for t in tokenizer.encode(prompt, add_special_tokens=False) if t != 151643]
    ids = condition_input_ids(torch.tensor([tokens], device="cpu"), grids, image_only)
    positions = thw_indexes(ids, grids)
    model = branch.language_model.model
    # Keep image-slot replacement and all data-dependent indexing on the host.
    embeds = model.embed_tokens(ids.to(model.embed_tokens.weight.device))
    if features:
        embeds = embeds.cpu()
        embeds[ids == IMAGE_CONTEXT_ID] = torch.cat(features, dim=1)[0].to(embeds.dtype)
    # Pure text can use the backbone's fused causal SDPA path.
    mask = block_causal_mask(positions, embeds.dtype) if grids else None
    return branch(inputs_embeds=embeds, position_ids=positions.int(),
                  attention_mask=mask, logits_to_keep=1)
