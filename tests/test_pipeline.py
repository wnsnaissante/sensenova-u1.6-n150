"""Offline checks for ComfyUI conditioning, flow direction and staged inference."""

import json
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from sensenova_u16.model import GenerationBackbone, SenseNovaU16Config, UnderstandingBackbone
from sensenova_u16.pipeline import (
    FlowMatchingEulerScheduler, GenerationRequest, SelfCorrectionPipeline, SenseNovaU16Pipeline,
)
from sensenova_u16.pipeline import conditioning as cond
from sensenova_u16.pipeline import generation, understanding
from sensenova_u16.pipeline.sampling import inverse_time_snr_shift, resolution_noise_scale, time_snr_shift


class TinyTokenizer:
    """Short chat turns with the checkpoint's actual control-token IDs."""

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        ids = [cond.IM_START_ID, 872, 198]
        if text.startswith("<|im_start|>system"):
            ids = [cond.IM_START_ID, 5, 198, 6, cond.IM_END_ID, 198] + ids + [7]
        ids += [cond.IM_END_ID, 198, cond.IM_START_ID, 77091, 198]
        if text.endswith("<img>"):
            ids.append(cond.IMAGE_START_ID)
        return ids

    def decode(self, token_ids, *, skip_special_tokens=True):
        return { (1,): "EDIT: Add a blue handle.", (2,): "APPROVED" }.get(
            tuple(token_ids), " ".join(map(str, token_ids))
        )


@pytest.fixture
def tiny(tmp_path):
    config = replace(SenseNovaU16Config.tiny(), vocab_size=151936, hidden_size=16)
    with torch.random.fork_rng():
        torch.manual_seed(13)
        u = UnderstandingBackbone(config).bfloat16().eval()
        g = GenerationBackbone(config).bfloat16().eval()
    path = tmp_path / "model.safetensors"
    save_file(u.state_dict() | g.state_dict(), path)
    return path, config, u, g


def test_load_tokenizer_preserves_checkpoint_ids_without_added_tokens_file(tmp_path):
    from transformers import AutoTokenizer

    # Qwen's BPE vocabulary ends immediately before the added-token range.
    vocab = {f"unused_{index}": index for index in range(151643)}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    added_tokens = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        *(f"<reserved_{index}>" for index in range(23)),
        "<IMG_CONTEXT>", "<img>", "</img>",
    ]
    config = {
        "tokenizer_class": "Qwen2Tokenizer",
        "split_special_tokens": True,
        "added_tokens_decoder": {
            index: {"content": token, "special": True, "normalized": False}
            for index, token in enumerate(added_tokens, start=151643)
        },
    }
    config_path = tmp_path / "tokenizer_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with patch.object(AutoTokenizer, "from_pretrained", wraps=AutoTokenizer.from_pretrained) as load:
        tokenizer = cond.load_tokenizer(tmp_path)
    assert load.call_args.kwargs["trust_remote_code"] is False
    assert tokenizer.encode("<img><IMG_CONTEXT></img>", add_special_tokens=False) == [151670, 151669, 151671]

    config["added_tokens_decoder"][151669]["content"] = "<img>"
    config["added_tokens_decoder"][151670]["content"] = "<IMG_CONTEXT>"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=r"must encode <IMG_CONTEXT> as 151669, got \[151670\]"):
        cond.load_tokenizer(tmp_path)


def test_image_blocks_and_flow():
    images = [Image.new("L", (33, 1), 255), Image.new("RGBA", (2, 33), (50, 80, 70, 0))]
    grids = [cond.reference_grid(i) for i in images]
    assert grids == [(1, 2), (2, 1)]
    torch.testing.assert_close(cond.preprocess_reference(images[0])[0, :, 0, 0],
                               (1 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225]))
    ids = torch.tensor([TinyTokenizer().encode(cond.build_generation_prompt("cat"))])
    positive = cond.condition_input_ids(ids, grids)
    negative = cond.condition_input_ids(ids, grids, image_only=True)
    assert positive[0, 9:14].tolist() == [1906, 12, 16, 25, cond.IMAGE_START_ID]
    assert negative[0, 6:8].tolist() == [cond.IMAGE_END_ID, cond.IMAGE_START_ID]
    positions = cond.thw_indexes(positive, grids)
    selected = positive[0] == cond.IMAGE_CONTEXT_ID
    assert positions[0, 1:, selected].tolist() == [[0, 0, 0, 1], [0, 1, 0, 0]]
    mask = cond.block_causal_mask(positions)
    assert mask[0, 0, 14, 15] == 0 and mask[0, 0, 14, 16].isneginf()
    assert mask[0, 0, 16, 14] == 0

    schedule = FlowMatchingEulerScheduler(2)
    torch.testing.assert_close(schedule.timesteps, torch.tensor([0., .25, 1.]))
    torch.testing.assert_close(schedule.sigmas, torch.tensor([1., .75, 0.]))
    torch.testing.assert_close(inverse_time_snr_shift(3., time_snr_shift(3., schedule.sigmas)), schedule.sigmas)
    assert resolution_noise_scale(33, 33) == .25
    assert resolution_noise_scale(8192, 8192) == 16.
    image = schedule.initial_noise(33, 33, 123)
    assert torch.equal(schedule.initial_noise(33, 33, 123), image)
    assert not torch.equal(schedule.initial_noise(33, 33, 124), image)
    target = torch.ones_like(image)
    velocity = schedule.mix_cfg(target, -target, 2.)
    assert torch.equal(velocity, target * 3)
    for i in range(2):
        image = schedule.step(image, (image - target) / schedule.sigmas[i], i)
    torch.testing.assert_close(image, target)


def test_staged_generation_edit_and_review(tiny, monkeypatch):
    path, config, _, _ = tiny
    pipeline = SenseNovaU16Pipeline(path, config=config, tokenizer=TinyTokenizer(), device="cpu")
    request = GenerationRequest("a teapot", height=33, width=31, steps=2, cfg_scale=1)
    live = []
    events = []

    def track(loader):
        def load(*args, **kwargs):
            assert not live
            module = loader(*args, **kwargs)
            live.append(module)
            events.append(("load", type(module), kwargs.get("load_lm_head")))
            return module
        return load

    def unload(module):
        assert live.pop() is module
        original_unload(module)
        assert not list(module.parameters())
        events.append(("unload", type(module)))

    original_unload = generation.unload_branch
    monkeypatch.setattr(generation, "load_generation_branch", track(generation.load_generation_branch))
    monkeypatch.setattr(understanding, "load_understanding_branch", track(understanding.load_understanding_branch))
    for module in (understanding, generation):
        monkeypatch.setattr(module, "unload_branch", unload)

    with patch.object(GenerationBackbone, "forward", autospec=True, side_effect=GenerationBackbone.forward) as denoise:
        first = pipeline(request).image
        assert first.size == (31, 33) and first.mode == "RGB"
        assert denoise.call_count == 2
        prefix = denoise.call_args.args[-1]
        assert len(prefix.layers) == config.num_hidden_layers
        assert all(k.dtype == v.dtype == torch.bfloat16 for k, v in prefix.layers)
        edited = pipeline(replace(request, reference_images=(first, first), cfg_scale=3.)).image
        assert edited.size == first.size and denoise.call_count == 6
    assert not live
    sampled = pipeline.understanding("What is depicted?", [first], max_new_tokens=2,
                                     temperature=0.8, top_p=0.95, seed=7)
    assert isinstance(sampled, str)
    events.clear()
    # Random weights exercise real multimodal prefill and KV decoding. Script only
    # the sampled tokens to force a meaningful edit followed by an early approval.
    with patch.object(understanding, "_sample", side_effect=[1, cond.IM_END_ID, 2, cond.IM_END_ID]):
        reviewed = SelfCorrectionPipeline(pipeline)(request, max_passes=5)
    assert reviewed.approved and len(reviewed.passes) == 2
    assert reviewed.passes[0].correction == "Add a blue handle."
    assert reviewed.image is reviewed.passes[1].image
    assert [e[2] for e in events if e[0] == "load"] == [False, None, True, False, None, True]
    assert not live
    with patch.object(understanding, "_sample", side_effect=[1, cond.IM_END_ID] * 2):
        capped = SelfCorrectionPipeline(pipeline)(request, max_passes=2)
    assert len(capped.passes) == 3 and not capped.approved
    assert capped.passes[-1].critique is None and capped.image is capped.passes[-1].image
    assert not live


def test_injected_branches_and_failures(tiny):
    path, config, u, g = tiny
    live = SenseNovaU16Pipeline(tokenizer=TinyTokenizer(), understanding=u, generation=g, stage_branches=False)
    req = GenerationRequest("cat", height=16, width=20, steps=1)
    image = live(req).image
    staged = SenseNovaU16Pipeline(path, config=config, tokenizer=TinyTokenizer(), device="cpu")
    assert staged(req).image.tobytes() == image.tobytes()
    assert list(u.parameters()) and list(g.parameters())
    with patch.object(generation, "unload_branch", wraps=generation.unload_branch) as release:
        with patch.object(GenerationBackbone, "forward", side_effect=RuntimeError("denoise failed")):
            with pytest.raises(RuntimeError, match="denoise failed"):
                staged(req)
        assert release.call_count == 1
