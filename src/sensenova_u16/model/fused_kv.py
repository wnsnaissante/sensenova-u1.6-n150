"""Assemble prefix-first K and V in parallel on Wormhole's two data movers.

Each output tile belongs to one core. K is already rotated and head-major.
V occupies the final H * 128 columns of either a V or a fused QKV projection.
Read those columns directly so V never needs a separate transpose or copy.
"""

import kohakutt.dsl.metal as km
import torch
from torch import Tensor


def _spans(src: int, dst: int, rows: int):
    """Split a BF16 tile-row copy at each source and destination 16×16 face boundary."""
    while rows:
        count = min(rows, 16 - src % 16, 16 - dst % 16)
        # Each face occupies 512 bytes. Its 16 columns occupy 32 bytes per row.
        for half in (0, 512):
            yield (src // 16 * 1024 + half + src % 16 * 32,
                   dst // 16 * 1024 + half + dst % 16 * 32, count * 32)
        src, dst, rows = src + count, dst + count, rows - count


@km.program("sensenova_packed_kv")
def _kv_program(
    p, pk: km.TensorRef, pv: km.TensorRef, key: km.TensorRef, value: km.TensorRef,
    keys: km.Out, values: km.Out, shift: km.Static[int],
):
    full_prefix, image_rows = p.runtime("full_prefix"), p.runtime("image_rows")
    total_rows, tiles = p.runtime("total_rows"), p.runtime("tiles")
    heads, width = p.runtime("heads"), p.runtime("width")
    prefix_rows = full_prefix + int(shift != 0)
    # A DRAM read needs congruent source and target offsets modulo 64 bytes.
    # Odd shifts move a face row by 32 bytes. Realign these tiles within local L1.
    skew = (shift % 2) * 32
    here = p.core_ref(lambda x, y: (x, y)) if skew else None

    def copy(k, index, prefix, image, out):
        dst = p.cb(index, like=image, pages=1).reserve(1)
        if skew:
            stage = p.cb(index + 2, like=image, pages=2, name="stage_" + image.name).reserve(2)
        else:
            stage = dst

        def read_image(page, start, offset, count):
            for src_byte, dst_byte, size in _spans(start, offset, count):
                k.read(image.span(page, src_byte, size), stage.at(dst_byte + skew))

        for tile in k.range(tiles, start=p.core, step=p.core_count_value):
            head = k.let("head", tile // (total_rows * 4))  # Includes the batch index.
            row = k.let("row", tile // 4 % total_rows)
            col = k.let("col", tile % 4)
            if image is value:
                batch_start = head // heads * image_rows * width
                v_start = width - heads * 4
                base = k.let("base", batch_start + v_start + head % heads * 4 + col)
                stride = width
            else:
                base = k.let("base", head * image_rows * 4 + col)
                stride = 4
            with k.when(row < full_prefix):
                k.read(prefix.page((head * prefix_rows + row) * 4 + col), dst)
            with k.otherwise():
                i = k.let("irow", row - full_prefix)
                if shift:
                    # The first 'shift' rows come from the previous image tile, or
                    # from the prefix on the one tile that straddles the boundary.
                    with k.when(i.ne(0)):
                        read_image(base + (i - 1) * stride, 32 - shift, 0, shift)
                    # Reuse a valid page for the last tile's implicit padding.
                    current = k.let("current", k.min(i, image_rows - 1))
                    read_image(base + current * stride, 0, shift, 32 - shift)
                    if skew:
                        k.reads_done()
                        k.fetch(stage.at(skew), here, dst, 2048)
                        k.reads_done()
                    with k.when(i.eq(0)):
                        page = (head * prefix_rows + full_prefix) * 4 + col
                        for src_byte, dst_byte, size in _spans(0, 0, shift):
                            k.read(prefix.span(page, src_byte, size), dst.at(dst_byte))
                else:
                    k.read(image.page(base + i * stride), dst)
            k.reads_done()
            k.write(dst, out.page(tile))
            k.writes_done()

    @p.dm0
    def copy_keys(k):
        copy(k, 0, pk, key, keys)

    @p.dm1
    def copy_values(k):
        copy(k, 1, pv, value, values)


@km.op("sensenova::packed_kv(Tensor pk, Tensor pv, Tensor key, Tensor value) -> (Tensor, Tensor)", _kv_program)
def join_prefix_kv(pk: Tensor, pv: Tensor, key: Tensor, value: Tensor) -> km.Call:
    """Build a dual-output call for [B,H,P,D] prefixes, [B,H,T,D] K and [B,T,C] V/QKV."""
    batch, heads, length, dim = key.shape
    prefix = pk.size(2)
    if (min(batch, heads, length, prefix) < 1 or dim != 128 or length % 32
            or pk.shape != (batch, heads, prefix, dim) or pv.shape != pk.shape
            or value.ndim != 3 or value.shape[:2] != (batch, length)
            or value.size(2) % 32 or value.size(2) < heads * dim
            or any(t.dtype != torch.bfloat16 or t.device != key.device for t in (pk, pv, key, value))):
        raise ValueError("expected matching BF16 [B,H,S,128] KV pairs and a tile-aligned image sequence")
    output = ([batch, heads, prefix + length, dim], key.dtype)
    rows = (prefix + length + 31) // 32
    return km.Call(
        inputs=dict(pk=pk, pv=pv, key=key, value=value),
        outputs=dict(keys=output, values=output),
        static=dict(shift=prefix % 32),
        runtime=dict(
            heads=heads, width=value.size(2) // 32, full_prefix=prefix // 32,
            image_rows=length // 32, total_rows=rows, tiles=batch * heads * rows * 4,
        ),
    )
