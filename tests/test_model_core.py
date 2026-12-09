"""CPU coverage for rotary embeddings, patch processing, and both MoT experts."""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from sensenova_u16.model import (
    GenerationBackbone,
    MoTAttention,
    SenseNovaU16Config,
    UnderstandingBackbone,
    VisionPatchEncoder,
    pad_to_merged_patch_size,
)
from sensenova_u16.model.rope import apply_split_half, prepare_mrope
from sensenova_u16.pipeline.conditioning import block_causal_mask


@pytest.fixture
def config():
    return SenseNovaU16Config.tiny()


@pytest.fixture(autouse=True)
def seeded_cpu():
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(42)
        yield


def test_mrope_split_half(config):
    positions = torch.tensor([
        [[0, 2, 7], [0, 3, 4], [0, 5, 1]],
        [[0, 6, 1], [0, 2, 5], [0, 1, 4]],
    ])
    tables = prepare_mrope(positions, config, torch.float32)
    shared = prepare_mrope(positions[0], config, torch.float32)
    for axis, (dim, base) in enumerate(((8, config.rope_theta), (4, 10000), (4, 10000))):
        cosine, sine = tables[axis]
        assert cosine.shape == sine.shape == (2, 1, 3, dim)
        torch.testing.assert_close(shared[axis], (cosine[:1], sine[:1]))

        value = torch.randn(2, 4, 3, dim)
        rotated = apply_split_half(value, (cosine, sine))
        assert rotated.shape == value.shape
        assert rotated.dtype == value.dtype and not rotated.is_complex()
        torch.testing.assert_close(rotated[:, :, 0], value[:, :, 0])
        torch.testing.assert_close(rotated.norm(dim=-1), value.norm(dim=-1))
        for channel in range(dim // 2):
            partner = channel + dim // 2
            angle = positions[:, axis, None, :] * base ** (-2 * channel / dim)
            x, y = value[..., channel], value[..., partner]
            torch.testing.assert_close(rotated[..., channel], x * angle.cos() - y * angle.sin())
            torch.testing.assert_close(rotated[..., partner], x * angle.sin() + y * angle.cos())


@pytest.mark.parametrize(("axis", "start", "end"), [(0, 0, 8), (1, 8, 12), (2, 12, 16)])
def test_attention_rotates_only_the_selected_thw_channels(config, axis, start, end):
    attention = MoTAttention(config).eval()
    x = torch.randn(1, 3, config.hidden_size)
    positions = torch.zeros(1, 3, 3, dtype=torch.long)
    _, (original, _) = attention(x, prepare_mrope(positions, config, x.dtype))
    positions[:, axis] = torch.tensor([1, 3, 5])
    _, (rotated, _) = attention(x, prepare_mrope(positions, config, x.dtype))

    torch.testing.assert_close(rotated[..., :start], original[..., :start], rtol=0, atol=0)
    torch.testing.assert_close(rotated[..., end:], original[..., end:], rtol=0, atol=0)
    assert not torch.allclose(rotated[..., start:end], original[..., start:end])
    torch.testing.assert_close(
        rotated[..., start:end].norm(dim=-1), original[..., start:end].norm(dim=-1)
    )


@pytest.mark.parametrize(("height", "width"), [(15, 37), (64, 96), (33, 17), (1, 7)])
def test_vision_patch_padding_and_2d_rope(config, monkeypatch, height, width):
    pad = F.pad

    def no_circular_pad(input, padding, mode="constant", value=None):
        assert mode != "circular", "wrap with slices and concatenation"
        return pad(input, padding, mode, value)

    monkeypatch.setattr(F, "pad", no_circular_pad)
    encoder = VisionPatchEncoder(config).eval()
    image = torch.randn(2, config.num_channels, height, width)
    rows, cols = (height + 31) // 32, (width + 31) // 32
    y = (torch.arange(rows * 32) % max(height, 16)).clamp_max(height - 1)
    x = (torch.arange(cols * 32) % max(width, 16)).clamp_max(width - 1)
    padded = image.index_select(-2, y).index_select(-1, x)
    torch.testing.assert_close(pad_to_merged_patch_size(image), padded, rtol=0, atol=0)

    patches = F.gelu(encoder.embeddings.patch_embedding(padded))
    rotated = torch.empty_like(patches)
    axis_width = config.vision_hidden_size // 2
    for channel in range(0, config.vision_hidden_size, 2):
        if channel < axis_width:
            positions = torch.arange(2 * cols)[None, :]
        else:
            positions = torch.arange(2 * rows)[:, None]
        angle = positions * config.rope_theta_vision ** (-(channel % axis_width) / axis_width)
        even, odd = patches[:, channel], patches[:, channel + 1]
        rotated[:, channel] = even * angle.cos() - odd * angle.sin()
        rotated[:, channel + 1] = even * angle.sin() + odd * angle.cos()
    expected = encoder.embeddings.dense_embedding(rotated).flatten(2).transpose(1, 2)
    actual = encoder(image)
    assert actual.shape == (2, rows * cols, config.hidden_size)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("repeat_kv", [False, True])
def test_understanding_text_prefill_and_cached_decode(config, repeat_kv):
    model = UnderstandingBackbone(config, repeat_kv=repeat_kv).eval()
    ids = torch.randint(1, config.vocab_size, (2, 9))
    full_logits, full_cache = model(ids)
    prefix_logits, prefix = model(ids[:, :5])
    step_logits, step = model(ids[:, 5:6], prefix)
    chunk_logits, chunk = model(ids[:, 6:], step)
    last_logits, last_cache = model(ids[:, 6:], step, logits_to_keep=1)

    torch.testing.assert_close(torch.cat((prefix_logits, step_logits, chunk_logits), dim=1), full_logits)
    torch.testing.assert_close(last_logits, full_logits[:, -1:])
    torch.testing.assert_close(last_cache, chunk)
    for cache, length in ((prefix, 5), (step, 6), (chunk, 9)):
        assert cache.next_time.tolist() == [length, length]
        assert len(cache.layers) == config.num_hidden_layers
        for (key, value), (full_key, full_value) in zip(cache.layers, full_cache.layers, strict=True):
            assert key.shape == value.shape == (2, config.num_key_value_heads, length, config.head_dim)
            torch.testing.assert_close(key, full_key[:, :, :length])
            torch.testing.assert_close(value, full_value[:, :, :length])


def test_understanding_reference_image_block_causal_prefill(config):
    model = UnderstandingBackbone(config).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    text = model.language_model.model.embed_tokens(ids)
    vision = model.vision_model(torch.randn(1, 3, 39, 57))
    embeds = torch.cat((text[:, :2], vision, text[:, 2:]), dim=1)
    positions = torch.tensor([[
        [0, 1, 2, 2, 2, 2, 3, 4],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 1, 0, 0],
    ]])
    mask = block_causal_mask(positions)
    visible = torch.ones(8, 8, dtype=torch.bool).tril()
    visible[2:6, 2:6] = True
    assert torch.equal(mask[0, 0] == 0, visible)
    assert torch.isneginf(mask[0, 0][~visible]).all()

    logits, cache = model(inputs_embeds=embeds, position_ids=positions, attention_mask=mask)
    changed = embeds.clone()
    changed[:, 5] = torch.randn_like(changed[:, 5])
    image_logits, _ = model(inputs_embeds=changed, position_ids=positions, attention_mask=mask)
    torch.testing.assert_close(image_logits[:, :2], logits[:, :2], rtol=0, atol=0)
    assert not torch.allclose(image_logits[:, 2], logits[:, 2])

    changed = embeds.clone()
    changed[:, -1] = torch.randn_like(changed[:, -1])
    tail_logits, _ = model(inputs_embeds=changed, position_ids=positions, attention_mask=mask)
    torch.testing.assert_close(tail_logits[:, :-1], logits[:, :-1], rtol=0, atol=0)

    _, prefix = model(
        inputs_embeds=embeds[:, :6], position_ids=positions[:, :, :6], attention_mask=mask[..., :6, :6],
    )
    assert prefix.next_time.tolist() == [3]
    decoded, appended = model(ids[:, 2:], prefix)
    torch.testing.assert_close(decoded, logits[:, -2:])
    torch.testing.assert_close(appended, cache)


@pytest.mark.parametrize(("height", "width"), [(15, 37), (64, 96)])
def test_generation_prefix_attention_rgb_crop_and_velocity_clamp(config, height, width):
    und = UnderstandingBackbone(config).eval()
    model = GenerationBackbone(config).eval()
    _, prefix = und(torch.tensor([[1, 2, 3, 4, 5]]))
    image = torch.randn(3, 3, height, width)
    timesteps = torch.tensor([0.25, 0.99, 1.0])
    rows, cols = (height + 31) // 32, (width + 31) // 32
    rgb = []
    head = model.fm_modules["fm_head"]
    with (
        head.register_forward_hook(lambda _module, _args, output: rgb.append(output)),
        patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa,
    ):
        velocity = model(image, timesteps, prefix)

    assert len(rgb) == 1
    assert rgb[0].shape == (3, 3, rows * 32, cols * 32)
    assert torch.isfinite(rgb[0]).all()
    assert velocity.shape == image.shape
    assert torch.isfinite(velocity).all()
    denominator = torch.tensor([0.75, 0.02, 0.02]).view(3, 1, 1, 1)
    expected = (image - rgb[0][..., :height, :width]) / denominator
    torch.testing.assert_close(velocity, expected, rtol=0, atol=0)

    assert sdpa.call_count == config.num_hidden_layers
    for call, (prefix_key, prefix_value) in zip(sdpa.call_args_list, prefix.layers, strict=True):
        query, key, value = call.args
        assert query.shape == (3, config.num_attention_heads, rows * cols, config.head_dim)
        assert key.shape == value.shape == (
            3, config.num_key_value_heads, 5 + rows * cols, config.head_dim,
        )
        torch.testing.assert_close(key[:, :, :5], prefix_key.expand(3, -1, -1, -1))
        torch.testing.assert_close(value[:, :, :5], prefix_value.expand(3, -1, -1, -1))
        assert call.kwargs == {"attn_mask": None, "is_causal": False, "enable_gqa": True}


def test_default_checkpoint_key_coverage_on_meta():
    # SenseNova-U1.6-8B-MoT model.safetensors.index.json, with layer names expanded below.
    config = SenseNovaU16Config()
    with torch.device("meta"):
        understanding = UnderstandingBackbone(config).state_dict()
        generation = GenerationBackbone(config).state_dict()

    expected_understanding = {
        "language_model.lm_head.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.model.norm.weight",
    }
    expected_generation = {"language_model.model.norm_mot_gen.weight"}
    for root, expected in (
        ("vision_model", expected_understanding),
        ("fm_modules.vision_model_mot_gen", expected_generation),
    ):
        expected.update(
            f"{root}.embeddings.{name}.{parameter}"
            for name in ("patch_embedding", "dense_embedding")
            for parameter in ("weight", "bias")
        )
    expected_generation.update(
        f"fm_modules.{name}.{parameter}"
        for name in ("fm_head.conv1", "fm_head.conv2", "timestep_embedder.mlp.0",
                     "timestep_embedder.mlp.2", "noise_scale_embedder.mlp.0", "noise_scale_embedder.mlp.2")
        for parameter in ("weight", "bias")
    )
    for i in range(42):
        for suffix, expected in (("", expected_understanding), ("_mot_gen", expected_generation)):
            layer = f"language_model.model.layers.{i}"
            expected.update(
                f"{layer}.self_attn.{name}{suffix}.weight"
                for name in ("q_proj", "k_proj", "v_proj", "o_proj",
                             "q_norm", "q_norm_hw", "k_norm", "k_norm_hw")
            )
            expected.update(
                f"{layer}.{name}{suffix}.weight" for name in ("input_layernorm", "post_attention_layernorm")
            )
            expected.update(
                f"{layer}.mlp{suffix}.{name}.weight" for name in ("gate_proj", "up_proj", "down_proj")
            )

    assert understanding.keys() == expected_understanding
    assert generation.keys() == expected_generation
    state = understanding | generation
    assert len(state) == 1116
    assert all(tensor.is_meta for tensor in state.values())
