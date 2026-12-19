"""Check the byte layout of the Wormhole KV join and its exact device results."""

import os

import kohakutt
import kohakutt.dsl.metal as km
import pytest
import torch

from sensenova_u16.model.fused_kv import _kv_program, _spans, join_prefix_kv


def _tile_bytes(tile):
    """TT stores four 16×16 faces per tile, in row-major order."""
    return tile.reshape(2, 16, 2, 16).transpose(1, 2).contiguous().view(torch.uint8).flatten()


def test_every_prefix_remainder_copies_exact_rows_and_verifies_on_wormhole():
    rows = torch.arange(64 * 32, dtype=torch.int16).reshape(64, 32)
    first, second = map(_tile_bytes, rows.chunk(2))
    formats = dict.fromkeys(("pk", "pv", "key", "value", "keys", "values"), "bfloat16")
    for shift in range(32):
        _kv_program.trace(km.N150S_WORKER, formats, shift=shift)
        out = torch.full_like(first, 255)
        for tile, start, offset, count in (
            (first, 32 - shift, 0, shift),
            (second, 0, shift, 32 - shift),
        ):
            for src, dst, size in _spans(start, offset, count):
                assert src % 64 == (dst + (shift % 2) * 32) % 64
                out[dst:dst + size] = tile[src:src + size]
        assert torch.equal(out, _tile_bytes(rows[32 - shift:64 - shift]))


def test_kv_plan_checks_shapes_before_launch():
    prefix = torch.empty(1, 2, 17, 128, dtype=torch.bfloat16)
    key = torch.empty(1, 2, 64, 128, dtype=prefix.dtype)
    projection = torch.empty(1, 64, 1024, dtype=prefix.dtype)
    plan = join_prefix_kv(prefix, prefix, key, projection)
    assert plan.outputs["keys"] == plan.outputs["values"] == ([1, 2, 81, 128], prefix.dtype)
    for args in (
        (prefix, prefix[:, :, :-1], key, projection),
        (prefix, prefix, key[:, :, :-1], projection[:, :-1]),
        (prefix, prefix, key, projection[:, :, :128]),
        (prefix, prefix, key, projection.float()),
    ):
        with pytest.raises(ValueError):
            join_prefix_kv(*args)


@pytest.mark.hw
@pytest.mark.skipif(os.environ.get("KTT_HW") != "1", reason="set KTT_HW=1 to run on tt:0")
@torch.inference_mode()
def test_wormhole_prefix_join_matches_cat(monkeypatch):
    monkeypatch.setenv("KTT_CPU_FALLBACK", "1")
    device = kohakutt.device(0)
    generator = torch.Generator().manual_seed(27)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)

    try:
        kohakutt.reset_fallback_counts()
        # V-only and fused QKV projections, including multiple batches and face boundaries.
        for batch, heads, prefix, length, width in (
            (1, 8, 262, 1024, 6144), (2, 2, 1, 32, 256), (2, 2, 16, 64, 1024),
            (2, 2, 31, 96, 256), (2, 2, 32, 64, 1024), (2, 2, 49, 64, 1024),
        ):
            pk, pv = (rand(batch, heads, prefix, 128) for _ in range(2))
            key = rand(batch, heads, length, 128)
            projection = rand(batch, length, width)
            value = projection[..., -heads * 128:].unflatten(-1, (heads, 128)).transpose(1, 2)
            got = join_prefix_kv.op(*(t.to(device) for t in (pk, pv, key, projection)))
            for out, expected in zip(got, (torch.cat((pk, key), 2), torch.cat((pv, value), 2)), strict=True):
                assert out.device == device
                assert torch.equal(out.cpu(), expected)
        assert kohakutt.fallback_counts() == {}
    finally:
        kohakutt.close(device)
