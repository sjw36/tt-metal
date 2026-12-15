# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 decode pool: the caches of the users a mesh row decodes together (``tt/v41/batch_decode.py``).

The batched decode step runs one 32-row tile per chip, row ``u`` the user in slot ``u`` of that chip's mesh row
(``users_per_rank`` slots, the rest of the tile padding): the SP ranks hold different users and TP splits the
hidden dim and heads as in prefill, so a user's caches live on the four chips of one mesh row. Per KV source the
rank's pool is one row-major tensor of ``users_per_rank`` slots, each laid out as::

    rows [ring_base(l), ring_base(l) + 128)   layer l's window ring: 128 slots, one per consumer layer of the source
    rows [comp_base, comp_base + cap)         compressed KV row j at comp_base + j, cap = max_seq_len / ratio

so one ``sparse_sdpa`` over the pool reads a user's window and selected rows with per-row indices (row ``u`` of the
index rows offset by ``u * slot_rows``). A window ring is indexed by the global step: the step writes every user's
window row at ring slot ``step % 128`` and the window always covers the whole ring, so the window index rows are a
constant per layer and no carry is shifted. Index keys are a ``[users_per_rank, 1, cap, idim]`` tensor per source
(slot ``u`` selected by ``cache_batch_idx`` in the indexer), ratio-0 layers share a ring-only tensor.

Rows reach the pool through :func:`scatter_rows` (``kernels/scatter_rows.cpp``): the destination row of each source
row comes from a device tensor, so the captured step writes where the step's inputs say, and a join copies a
prefill state's rows into one rank's slot with the other ranks' indices set to the sentinel. The destination may
store its logical rows as row-major rows, as tiled bf16 (each row lands in its tile's faces, so a pool the indexer
scores stays tiled and is never converted again) or as block pages of ``BLOCK_ROWS`` rows (the pages the candidate
scorer gathers); a user's rows are addressed as logical rows ``u * (cap + 32) + t`` in every form.

``TT_V41_POOL_INDEX_FORMAT=bfp8``: the index keys in
``bfloat8_b`` instead of bf16, in both stores. ``index_k[src]`` keeps its shape as standard bfloat8_b tiles (read
whole by ``indexer_score_dsa``, which takes a bfp8 K); the candidate source's block pages are one bfloat8_b tile a
page, ``[1, pages, 32, 32]``, block ``p``'s key ``kk`` dims ``32 j .. 32 j + 31`` at tile row ``8 j + kk`` (the order
``candidate_scores``' bfp8 gather copies whole runs from). 136 B a key in each against 256. Every key is an FP4
E2M1 QDQ value with a power-of-two scale a 32-group, which bfp8 holds exactly, so the stores change bytes,
not values. A step's one key a user is written by a read-modify-write of its tile or page (``scatter_bfp8_keys``);
a join encodes the state's rows and copies whole tiles and pages (``copy_pages``). Unset: bf16, as before.
"""

import os
from dataclasses import dataclass

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl, per_axis_topology
from models.demos.deepseek_v3_d_p.tt.v41.cache import KV_REGROUP, WINDOW_SLOT, V41PrefillState, replicated_zeros
from models.demos.deepseek_v3_d_p.tt.v41.ccl import fabric_num_links
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import _cores, _split
from models.demos.deepseek_v3_d_p.tt.v41.layout import SP_AXIS, V41MeshLayout
from models.demos.deepseek_v3_d_p.tt.v41.pool_split import POOL_SPLIT, SplitOwners

POOL_DEAD = os.environ.get("V41_POOL_DEAD", "")  # drop the never-read tiled index keys
assert POOL_DEAD in ("", "drop"), POOL_DEAD
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, MlaKvCacheGeometry

ROWS = 32  # the decode tile
RING = 128  # window ring slots per layer: the sliding window (SLIDING_WINDOW <= 128, asserted)
SENTINEL = 0xFFFFFFFF
_KERNEL = "models/demos/deepseek_v3_d_p/tt/v41/kernels/scatter_rows.cpp"
_COPY_KERNEL = "models/demos/deepseek_v3_d_p/tt/v41/kernels/copy_pages.cpp"


BLOCK_ROWS = 8  # logical rows per block page (CANDIDATE_BLOCK_SIZE: the candidate scorer reads a block as one page)
RESTORE_PIECE = 65536  # the restore's piece (tokens; at most this many rows a source per gather)
# TT_V41_RESTORE_CCL=own: the restore's gathers on their own global semaphores, not the
# TT_CCL pool the captured steps' gathers were baked from
RESTORE_CCL = os.environ.get("TT_V41_RESTORE_CCL", "shared")


BFP8_ROW_STAGE = 576  # scatter_rows mode 3: a staged bfp8 half-tile row (the tile's 64 exponent bytes, 512 mantissas)


def is_bfp8_rows(t) -> bool:
    """``t`` is a BFP8_ROWS tensor: bfloat8_b TILE ``[1, 1, 16 * rows, 32]``, two 512-wide logical rows a tile."""
    return t.dtype == ttnn.bfloat8_b and t.layout == ttnn.TILE_LAYOUT and t.shape[3] == 32 and t.shape[1] == 1


# --- the index keys in bfp8 (TT_V41_POOL_INDEX_FORMAT=bfp8) --------------------------------------------------------
POOL_INDEX_FORMAT = "TT_V41_POOL_INDEX_FORMAT"
BFP8_TILE_BYTES = 1088  # a bfloat8_b 32 x 32 tile: 64 exponent bytes (one a face row), four 256-byte mantissa faces


def pool_index_format() -> str:
    """The decode pool's index-key format: ``bf16`` (unset, the default) or ``bfp8``."""
    value = os.environ.get(POOL_INDEX_FORMAT, "") or "bf16"
    assert value in ("bf16", "bfp8"), f"{POOL_INDEX_FORMAT}={value}: bf16 or bfp8"
    return value


def is_bfp8_key_tiles(t) -> bool:
    """``t`` holds index keys as standard bfloat8_b tiles: ``[..., rows, 128]`` TILE."""
    return t.dtype == ttnn.bfloat8_b and t.layout == ttnn.TILE_LAYOUT and t.shape[3] == 128


def is_bfp8_key_pages(t) -> bool:
    """``t`` holds index keys as bfloat8_b block pages: ``[1, pages, 32, 32]`` TILE, one tile a block of 8 keys."""
    return (
        t.dtype == ttnn.bfloat8_b
        and t.layout == ttnn.TILE_LAYOUT
        and tuple(t.shape)[2:] == (32, 32)
        and t.shape[0] == 1
        and t.shape[1] > 1
    )


def to_bfp8_key_tiles(keys):
    """Index keys ``[1, 1, n, 128]`` bf16 (any layout, ``n`` a multiple of 32) -> bfloat8_b TILE ``[1, 1, n, 128]``:
    each exponent group the 16 dims of one key a face row holds."""
    assert keys.shape[3] == 128 and keys.shape[2] % 32 == 0, tuple(keys.shape)
    rm = keys if keys.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.to_layout(keys, ttnn.ROW_MAJOR_LAYOUT)
    out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    if rm is not keys:
        ttnn.deallocate(rm)
    return out


def to_bfp8_key_pages(keys):
    """Index keys ``[1, 1, n, 128]`` bf16 (``n`` a multiple of 8) -> bfloat8_b block pages ``[1, n / 8, 32, 32]``:
    page ``p`` the keys ``8 p .. 8 p + 7``, key ``kk``'s dims ``32 j .. 32 j + 31`` at tile row ``8 j + kk`` (each
    exponent group the same 16 dims of one key as in ``to_bfp8_key_tiles``). The keys are rounded by
    ``to_bfp8_key_tiles`` first, so both stores hold the same values for any input: the device's bfp8 conversion of a
    ``[pages, 32, 32]`` tensor was found to round non-exact values differently from that of ``[n, 128]``
    (test_v41_bfp8_index.py, the ``spread`` keys; the pool's FP4 keys are exact either way)."""
    n = keys.shape[2]
    assert keys.shape[3] == 128 and n % BLOCK_ROWS == 0 and n // BLOCK_ROWS > 1, tuple(keys.shape)
    if n % 32 == 0:
        tiles = to_bfp8_key_tiles(keys)
        rm = ttnn.to_layout(ttnn.typecast(tiles, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)  # bfp8-exact bf16
        ttnn.deallocate(tiles)
    else:
        rm = keys if keys.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.to_layout(keys, ttnn.ROW_MAJOR_LAYOUT)
    blocks = ttnn.reshape(rm, (n // BLOCK_ROWS, BLOCK_ROWS, 4, 32))
    ordered = ttnn.permute(blocks, (0, 2, 1, 3))  # [n / 8, 4 (dims tile j), 8 (key kk), 32]
    pages = ttnn.reshape(ordered, (1, n // BLOCK_ROWS, 32, 32))
    out = ttnn.to_layout(pages, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    ttnn.deallocate(ordered)
    if rm is not keys:
        ttnn.deallocate(rm)
    return out


def from_bfp8_key_pages(t):
    """The inverse of ``to_bfp8_key_pages``: ``[1, 1, 8 pages, 128]`` bf16 row-major (exact)."""
    assert is_bfp8_key_pages(t), (t.dtype, t.layout, tuple(t.shape))
    pages = t.shape[1]
    rm = ttnn.to_layout(ttnn.typecast(t, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
    ordered = ttnn.permute(ttnn.reshape(rm, (pages, 4, BLOCK_ROWS, 32)), (0, 2, 1, 3))
    return ttnn.reshape(ordered, (1, 1, pages * BLOCK_ROWS, 128))


def scatter_bfp8_keys(src, dst, idx, dst_base: int = 0, stride: int = 0, rows: int | None = None):
    """``scatter_rows`` for bfp8 index keys: key ``i`` of ``src`` (bfloat8_b TILE ``[1, 1, n, 128]``,
    ``to_bfp8_key_tiles``) to logical row ``dst_base + i * stride + idx[i]`` of ``dst``, an ``index_k`` store
    (bfloat8_b tiles, ``kernels/scatter_rows.cpp`` mode 4) or block pages (``to_bfp8_key_pages``' layout, mode 5),
    skipping sentinel entries; in place. A key's exponent bytes are single bytes (tiles) or 8-byte runs (pages) and a
    Blackhole DRAM write needs 16-byte alignment, so each row is a read-modify-write of its destination tile(s) in
    L1, all rows on one core in order with a write barrier between them: exact for any index. For the step's one key
    a user (the join copies pages instead: ``copy_pages``)."""
    assert is_bfp8_key_tiles(src) and src.shape[2] % 32 == 0, (src.dtype, src.layout, tuple(src.shape))
    if is_bfp8_key_tiles(dst):
        mode = 4
    else:
        assert is_bfp8_key_pages(dst), (dst.dtype, dst.layout, tuple(dst.shape))
        mode = 5
    for t, what in ((src, "src"), (dst, "dst"), (idx, "idx")):
        memory = t.memory_config()
        assert memory.buffer_type == ttnn.BufferType.DRAM and not memory.is_sharded(), f"scatter_bfp8_keys {what}"
    assert idx.dtype == ttnn.uint32 and idx.layout == ttnn.ROW_MAJOR_LAYOUT and idx.shape[2] == 1, tuple(idx.shape)
    n = idx.shape[3] if rows is None else rows
    assert 0 < n <= idx.shape[3] and n <= src.shape[2] and n <= 64, (n, tuple(idx.shape), tuple(src.shape))
    coords, cores = _cores(src.device(), 1)
    args = ttnn.RuntimeArgs()
    cx, cy = coords[0]
    args[cx][cy] = [src.buffer_address(), dst.buffer_address(), idx.buffer_address(), 0, dst_base, stride, 0, n, n]
    accessors = (
        ttnn.TensorAccessorArgs(src).get_compile_time_args()
        + ttnn.TensorAccessorArgs(dst).get_compile_time_args()
        + ttnn.TensorAccessorArgs(idx).get_compile_time_args()
    )
    kernel = ttnn.KernelDescriptor(
        kernel_source=_KERNEL,
        core_ranges=cores,
        compile_time_args=[0, BFP8_TILE_BYTES, mode, BLOCK_ROWS, 4] + accessors + [0],  # OWN_TP 0
        runtime_args=args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    # the index window (64-byte lines), the source's key tile row (4 tiles), the destination tiles (4, or 1 page)
    scratch = 64 + (n * 4 + 16 * 4 + 63) // 64 * 64 + 8 * BFP8_TILE_BYTES
    page = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
    cbs = [ttnn.CBDescriptor(total_size=scratch, core_ranges=cores, format_descriptors=[page])]
    return ttnn.generic_op([src, idx, dst], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))


def copy_pages(
    src, dst, idx, dst_page: int, row0: int, pages_per_group: int, rows_per_group: int, src_stream=None, n_pages=None
):
    """Copy every page ``j`` of ``src`` (bfloat8_b tiles, DRAM-interleaved) to page ``dst_page + j`` of ``dst`` unless
    ``idx[row0 + (j // pages_per_group) * rows_per_group]`` is the sentinel (``kernels/copy_pages.cpp``): the bfp8
    join's whole tiles (``pages_per_group`` 4, ``rows_per_group`` 32) and block pages (1 and 8), skipped on the ranks
    whose comp index is the sentinel, as ``scatter_rows`` skips rows. In place on ``dst``. ``src_stream`` (``(LPC,
    T)``, V41_POOL_SPLIT=...,agpg): ``src`` is uint32 tiles of 4 KB holding
    the bfp8 pages packed end to end, ``LPC`` pages a column in ``T`` tiles a column (``pool_split.kv_gather``
    packed, all-gathered): page j at byte ``(j // LPC) * T * 4096 + (j % LPC) * 1088`` of the tiles' stream;
    ``n_pages`` the bfp8 pages to copy."""
    assert dst.dtype == ttnn.bfloat8_b and src.layout == dst.layout == ttnn.TILE_LAYOUT
    assert src.dtype == (ttnn.uint32 if src_stream else ttnn.bfloat8_b), (src.dtype, src_stream)
    assert idx.dtype == ttnn.uint32 and idx.layout == ttnn.ROW_MAJOR_LAYOUT and idx.shape[2] == 1
    if src_stream is None:
        total = 1
        for d in src.shape:
            total *= d
        n_pages = total // 1024
    assert n_pages % pages_per_group == 0, (n_pages, pages_per_group)
    groups = n_pages // pages_per_group
    assert row0 + (groups - 1) * rows_per_group < idx.shape[3], (row0, groups, rows_per_group, tuple(idx.shape))
    coords, cores = _cores(src.device(), min(groups, 64))
    args = ttnn.RuntimeArgs()
    for (cx, cy), (first, count) in zip(coords, _split(groups, len(coords))):
        args[cx][cy] = [src.buffer_address(), dst.buffer_address(), idx.buffer_address(), dst_page, row0, first, count]
    accessors = (
        ttnn.TensorAccessorArgs(src).get_compile_time_args()
        + ttnn.TensorAccessorArgs(dst).get_compile_time_args()
        + ttnn.TensorAccessorArgs(idx).get_compile_time_args()
    )
    kernel = ttnn.KernelDescriptor(
        kernel_source=_COPY_KERNEL,
        core_ranges=cores,
        compile_time_args=[0, BFP8_TILE_BYTES, pages_per_group, rows_per_group]
        + accessors
        + (list(src_stream) if src_stream else [0, 0]),
        runtime_args=args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    scratch = 64 + 64 + 8 * BFP8_TILE_BYTES  # one index line, then up to eight pages in flight
    page = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
    cbs = [ttnn.CBDescriptor(total_size=scratch, core_ranges=cores, format_descriptors=[page])]
    return ttnn.generic_op([src, idx, dst], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))


def join_bfp8_keys(state_k, index_k, blocks, comp, u: int, cap: int, n: int, piece: int = 65536):
    """The join's index keys into a bfp8 pool: rows ``0 .. n`` of the state's bf16 keys ``state_k`` ``[1, 1, T, 128]``
    row-major, in pieces of ``piece`` rows (a transient of 136 B a row a store), encoded and copied as whole tiles into
    slot ``u`` of ``index_k`` and, if given, as block pages into ``blocks`` (the slot's rows start at ``u * (cap +
    32)``, a tile and a page boundary); a tile or page whose first row's ``comp`` entry is the sentinel is skipped (the
    other ranks' chips). Rows past ``n`` in the last tile are the state's own rows past it (zeros past the state),
    never visible to the slot's scorers."""
    total = state_k.shape[2]
    base = u * (cap + 32)
    for a in range(0, n, piece):
        m = -(-(min(a + piece, n) - a) // 32) * 32
        avail = min(m, total - a)
        # a slice of the whole tensor is the tensor itself (no copy), so only what this loop made is deallocated
        part = ttnn.slice(state_k, [0, 0, a, 0], [1, 1, a + avail, 128])
        own = part is not state_k and part.buffer_address() != state_k.buffer_address()
        if avail < m:
            padded = ttnn.pad(part, [(0, 0), (0, 0), (0, m - avail), (0, 0)], 0.0)
            if own:
                ttnn.deallocate(part)
            part, own = padded, True
        if index_k is not None:  # None: dropped (V41_POOL_DEAD=drop)
            tiles = to_bfp8_key_tiles(part)
            copy_pages(tiles, index_k, comp, dst_page=(base + a) // 32 * 4, row0=a, pages_per_group=4, rows_per_group=32)
            ttnn.deallocate(tiles)
        if blocks is not None:
            pages = to_bfp8_key_pages(part)
            copy_pages(
                pages, blocks, comp, dst_page=(base + a) // BLOCK_ROWS, row0=a, pages_per_group=1, rows_per_group=8
            )
            ttnn.deallocate(pages)
        if own:
            ttnn.deallocate(part)


def join_bfp8_state_keys(state, src: int, index_k, blocks, comp, u: int, cap: int, n: int):
    """The join's index keys from a bfp8 prefill state (``TT_V41_STATE_INDEX_FORMAT=bfp8``) into a
    bfp8 pool: the state's own bfp8 tiles (and, for the candidate source, block pages) copied as whole tiles and pages
    into slot ``u`` (``copy_pages``; a page whose first row's ``comp`` entry is the sentinel skipped), no encode: the
    same bytes ``join_bfp8_keys`` writes from the bf16 keys of the same values. Rows past ``n`` in the last tile are
    the state's rows past it, never visible to the slot's scorers."""
    base = u * (cap + 32)
    m = -(-n // 32) * 32
    if m == 0:
        return
    store = state.index_k[src]
    if index_k is not None:  # None: dropped (V41_POOL_DEAD=drop)
        tiles = ttnn.slice(store, [0, 0, 0, 0], [1, 1, m, store.shape[3]])  # never the whole store (a tile past its rows)
        copy_pages(tiles, index_k, comp, dst_page=base // 32 * 4, row0=0, pages_per_group=4, rows_per_group=32)
        ttnn.deallocate(tiles)
    if blocks is not None:
        sp = state.index_k_blocks[src]
        whole = m // BLOCK_ROWS == sp.shape[1]  # a full-range slice is the store itself: never freed
        pages = sp if whole else ttnn.slice(sp, [0, 0, 0, 0], [1, m // BLOCK_ROWS, 32, 32])
        copy_pages(pages, blocks, comp, dst_page=base // BLOCK_ROWS, row0=0, pages_per_group=1, rows_per_group=8)
        if not whole:
            ttnn.deallocate(pages)


def to_bfp8_rows(rows, regroup: bool | None = None):
    """Logical ``[1, 1, n, 512]`` rows (bf16, any layout; ``n`` even) -> the BFP8_ROWS tensor ``[1, 1, 16 n, 32]``: row
    ``r`` the 16 x 32 block of face pair ``r % 2`` of tile ``r // 2``, each 16-element exponent group 16 consecutive
    dims of the row (``sparse_sdpa``'s BFP8_ROWS layout). The block's row ``i`` holds dims ``32 i .. 32 i + 31``, or
    under ``regroup`` (default ``V41_KV_REGROUP``, cache.py) dims ``16 i .. 16 i + 15`` then ``256 + 16 i ..
    256 + 16 i + 15``: the same exponent groups, so the same bytes in another order."""
    n, width = rows.shape[2], rows.shape[3]
    assert width == 512 and n % 2 == 0, tuple(rows.shape)
    rm = ttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT)
    if KV_REGROUP if regroup is None else regroup:
        # [n, half h, row i, 16 dims] -> [n, i, h, 16]: block row i = dims 16 i .., then 256 + 16 i ..
        rm = ttnn.permute(ttnn.reshape(rm, (n, 2, 16, 16)), (0, 2, 1, 3))
    blocks = ttnn.reshape(rm, (1, 1, n * 16, 32))
    return ttnn.to_layout(blocks, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)


def from_bfp8_rows(t, regroup: bool | None = None):
    """The inverse of ``to_bfp8_rows`` (the same ``regroup``): ``[1, 1, n, 512]`` bf16 row-major (exact: every bfp8
    value is a bf16)."""
    assert is_bfp8_rows(t), (t.dtype, t.layout, tuple(t.shape))
    rm = ttnn.to_layout(ttnn.typecast(t, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
    n = t.shape[2] // 16
    if KV_REGROUP if regroup is None else regroup:
        rm = ttnn.permute(ttnn.reshape(rm, (n, 16, 2, 16)), (0, 2, 1, 3))
    return ttnn.reshape(rm, (1, 1, n, 512))


def _dst_mode(dst, src_width: int, row_bytes: int) -> int:
    """How ``dst`` stores a logical row of ``src_width`` elements (``row_bytes``): 0 row-major rows, 1 tiled bf16,
    2 block pages (``BLOCK_ROWS`` rows a page, compared in bytes: a page tensor may carry another dtype), 3 bfp8
    half-tile rows (BFP8_ROWS)."""
    if is_bfp8_rows(dst):
        return 3
    if dst.layout == ttnn.TILE_LAYOUT:
        assert dst.dtype == ttnn.bfloat16 and dst.shape[3] == src_width, (dst.dtype, tuple(dst.shape), src_width)
        return 1
    if dst.shape[3] == src_width:
        return 0
    assert dst.shape[3] * dst.element_size() == BLOCK_ROWS * row_bytes, (tuple(dst.shape), dst.dtype, row_bytes)
    return 2


def scatter_rows(
    src,
    dst,
    idx,
    src_base: int = 0,
    dst_base: int = 0,
    stride: int = 0,
    rows: int | None = None,
    src_pages: bool = False,
    shuffle: int = 0,
    export_idx=None,
    own_tp: int = 0,
):
    """Copy row ``src_base + i`` of ``src`` to logical row ``dst_base + i * stride + idx[i]`` of ``dst`` for ``i``
    below ``rows`` (default: ``idx``'s length), skipping the rows whose ``idx`` is the sentinel; in place on ``dst``.
    ``src`` row-major DRAM-interleaved; ``idx`` ``[1, 1, 1, n]`` uint32 row-major (per chip: a sharded index tensor
    scatters differently on each chip). ``dst`` DRAM-interleaved in one of three forms of the same logical rows
    (``kernels/scatter_rows.cpp``): row-major rows of ``src``'s width; tiled bf16 of that width (the row lands in
    its tile's faces); or row-major block pages of ``BLOCK_ROWS * width`` (row ``r`` at page ``r // BLOCK_ROWS``,
    the layout ``candidate_scores`` reads). ``src_pages``: ``src`` holds its rows as block pages of ``BLOCK_ROWS``
    rows too (``[1, 1, n / BLOCK_ROWS, BLOCK_ROWS * width]``; ``dst`` then row-major rows: the restore of a parked
    prefix). ``shuffle`` (BFP8_ROWS only): 1 reorders each row from
    the baseline's half-tile order to D4-a's regrouped order on its way (``src`` encoded by ``to_bfp8_rows(regroup=
    False)``, ``dst`` regrouped), 2 the reverse; 0 the baseline program (no define). One data-movement op.
    ``export_idx``: unused here (the pp4 harness's export hook reads it: the step's index of a write made through
    another, V41_POOL_SPLIT=kv). ``own_tp`` (V41_POOL_SPLIT=...,ownw): row i
    written only on mesh column ``i % own_tp``, at ``dst_base + (i // own_tp) * stride + idx[i]`` (``own_writes``'
    words, without their program); a per-chip column argument."""
    del export_idx
    bfp8 = is_bfp8_rows(dst)
    assert bfp8 == is_bfp8_rows(src), ("bfp8 half-tile rows go to and from bfp8 half-tile rows", src.dtype, dst.dtype)
    for t, what in ((src, "src"), (dst, "dst"), (idx, "idx")):
        memory = t.memory_config()
        assert memory.buffer_type == ttnn.BufferType.DRAM and not memory.is_sharded(), f"scatter_rows {what}: DRAM"
        if what != "dst" and not (bfp8 and what == "src"):
            assert t.layout == ttnn.ROW_MAJOR_LAYOUT, f"scatter_rows {what}: row-major, got {t.layout}"
    assert idx.dtype == ttnn.uint32 and idx.shape[2] == 1, tuple(idx.shape)
    assert shuffle in (0, 1, 2) and (bfp8 or not shuffle), (shuffle, src.dtype)
    if bfp8:
        assert not src_pages
        width, row_bytes = 512, BFP8_ROW_STAGE
        src_rows = src.shape[2] // 16
    elif src_pages:
        width, row_bytes = dst.shape[3], dst.shape[3] * dst.element_size()
        assert dst.layout == ttnn.ROW_MAJOR_LAYOUT and src.shape[3] * src.element_size() == BLOCK_ROWS * row_bytes, (
            tuple(src.shape),
            src.dtype,
            tuple(dst.shape),
            dst.dtype,
        )
        src_rows = src.shape[2] * BLOCK_ROWS
    else:
        width, row_bytes = src.shape[3], src.shape[3] * src.element_size()
        src_rows = src.shape[2]
    mode = _dst_mode(dst, width, row_bytes)
    src_mode = 3 if bfp8 else (2 if src_pages else 0)
    assert mode == 2 or src_pages or dst.dtype == src.dtype, (src.dtype, dst.dtype)  # pages carry bytes
    assert mode != 1 or row_bytes % 64 == 0, row_bytes  # whole tiles across
    n = idx.shape[3] if rows is None else rows
    assert 0 < n <= idx.shape[3] and src_base + n <= src_rows, (n, tuple(idx.shape), src_base, tuple(src.shape))
    coords, cores = _cores(src.device(), min(n, 64))
    assert own_tp == 0 or (shuffle == 0 and int(src.device().shape[1]) == own_tp), (own_tp, shuffle)
    accessors = (
        ttnn.TensorAccessorArgs(src).get_compile_time_args()
        + ttnn.TensorAccessorArgs(dst).get_compile_time_args()
        + ttnn.TensorAccessorArgs(idx).get_compile_time_args()
    )

    def kernel_for(col):
        args = ttnn.RuntimeArgs()
        for (cx, cy), (first, count) in zip(coords, _split(n, len(coords))):
            args[cx][cy] = [
                src.buffer_address(),
                dst.buffer_address(),
                idx.buffer_address(),
                src_base,
                dst_base,
                stride,
                first,
                count,
                n,
            ] + ([col] if own_tp else [])
        return ttnn.KernelDescriptor(
            kernel_source=_KERNEL,
            core_ranges=cores,
            compile_time_args=[0, row_bytes, mode, BLOCK_ROWS, src_mode] + accessors + [own_tp],
            runtime_args=args,
            config=ttnn.ReaderConfigDescriptor(),
            **({"defines": [("RGP_SHUFFLE", str(shuffle))]} if shuffle else {}),
        )

    per_core = max(count for _, count in _split(n, len(coords))) + 16  # a core's index window, line-aligned
    buffers = max((4 if shuffle else 2) * ((row_bytes + 63) // 64 * 64), (BLOCK_ROWS * row_bytes + 63) // 64 * 64 if src_pages else 0)
    scratch = 64 + (per_core * 4 + 63) // 64 * 64 + buffers
    page = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
    cbs = [ttnn.CBDescriptor(total_size=scratch, core_ranges=cores, format_descriptors=[page])]
    if not own_tp:
        return ttnn.generic_op([src, idx, dst], ttnn.ProgramDescriptor(kernels=[kernel_for(0)], semaphores=[], cbs=cbs))
    mpd = ttnn.MeshProgramDescriptor()
    mesh_rows, mesh_cols = tuple(src.device().shape)
    for r in range(mesh_rows):
        for c in range(mesh_cols):
            coord = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=[kernel_for(c)], semaphores=[], cbs=cbs
            )
    return ttnn.generic_op([src, idx, dst], mpd)


@dataclass(frozen=True)
class SlotLayout:
    """One KV source's slot: its consumer layers' rings, then the compressed rows."""

    layers: tuple  # consumer layers in order (ring index = position in this tuple)
    cap: int  # compressed rows (0 for the ratio-0 tensor)
    ring_slots: int = RING  # ring slots per consumer layer (RING; the verify rows of speculative decode take more)

    @property
    def comp_base(self) -> int:
        return self.ring_slots * len(self.layers)

    @property
    def rows(self) -> int:
        return self.comp_base + self.cap

    def ring_base(self, layer: int) -> int:
        return self.ring_slots * self.layers.index(layer)


class V41DecodePool:
    def __init__(
        self,
        mesh_device,
        config,
        max_seq_len: int,
        layers: list[int],
        users_per_rank: int,
        kv_format,
        ring_slots: int = RING,
        parking: bool = False,
        index_format: str | None = None,
    ):
        """The pool of ``users_per_rank`` slots per mesh row for the layer schedule ``layers`` (all of a model's
        layers in serving) up to ``max_seq_len`` positions per user, compressed rows in ``kv_format``.
        ``ring_slots`` (>= RING): the window ring's slots per layer; with ``position_rings`` set, a position's slot is
        ``position % ring_slots`` (the join places the carry there) instead of the global step's (speculative
        decode's verify rows, ``tt/v41/spec_verify.py``: rows of one slot at consecutive positions in one step).
        ``parking`` (``TT_V41_DEFER_FINAL``): one replicated copy of the 40 window carries per
        slot, the state a parked request's final chunk restores from (``park_carries`` / ``unpark_carries``),
        allocated here, before any capture; the slot's rings are not a durable copy, since every decode step writes
        every slot's ring at ``step % RING``, live or idle. ``index_format``: the index keys' format, ``bf16`` or
        ``bfp8`` (default ``TT_V41_POOL_INDEX_FORMAT``, unset bf16; the module docstring)."""
        assert 0 < users_per_rank <= ROWS, users_per_rank
        assert config.SLIDING_WINDOW <= RING and WINDOW_SLOT == RING
        assert ring_slots >= RING, ring_slots
        self.ring_slots = ring_slots
        self.position_rings = False
        self.mesh_device, self.config = mesh_device, config
        self.layout = V41MeshLayout.of(mesh_device)
        self.sp, self.tp = self.layout.sp, self.layout.tp
        self.max_seq_len, self.layers, self.users = max_seq_len, list(layers), users_per_rank
        self.kv_format = kv_format
        self.kv_geometry = MlaKvCacheGeometry(latent_dim=config.HEAD_DIM, rope_dim=0)  # as V41PrefillState
        idim = config.INDEX_HEAD_DIM
        # every KV source the layers read: for a full or source-complete schedule exactly the sources in it; for a
        # pipeline stage also the sources of an earlier stage its consumers read (their rows carried in per step)
        sources = sorted({config.kv_source(l) for l in self.layers if config.compress_ratio(l)})
        self.slots: dict[int, SlotLayout] = {}  # source (or -1 for ratio 0) -> layout
        for src in sources:
            ratio = config.compress_ratio(src)
            consumers = tuple(l for l in self.layers if config.compress_ratio(l) and config.kv_source(l) == src)
            self.slots[src] = SlotLayout(consumers, max_seq_len // ratio, ring_slots)
        swa = tuple(l for l in self.layers if config.compress_ratio(l) == 0)
        if swa:
            self.slots[-1] = SlotLayout(swa, 0, ring_slots)
        self.kv = {}
        # the index keys, [users, 1, cap + 32, idim] bf16 tiled (slot u = cache_batch_idx u of the dense scorer), kept
        # tiled by every write; and, for the candidate source, the same rows as block pages [1, 1, users * (cap + 32)
        # / BLOCK_ROWS, BLOCK_ROWS * idim] bf16 row-major (the pages the candidate scorer gathers). The logical row of
        # user u's compressed row t is u * (cap + 32) + t in both.
        self.index_k = {}
        self.index_k_blocks = {}
        # TT_V41_POOL_KV_FORMAT=bfp8_rows: the compressed sources' rows as bfp8 half-tiles, a TILE
        # tensor of 16 rows of 32 a logical row; the prefill states stay bf16 and the join encodes their rows
        assert kv_format != MlaKvCacheFormat.BFP8_ROWS or not parking, "BFP8_ROWS pool: no parking"
        # TT_V41_POOL_INDEX_FORMAT=bfp8: both index-key stores in bfloat8_b; no parking (the
        # restore reads the keys back into a bf16 state)
        self.index_format = index_format or pool_index_format()
        assert self.index_format in ("bf16", "bfp8"), self.index_format
        assert self.index_format == "bf16" or not parking, "bfp8 index keys: no parking"
        # V41_POOL_SPLIT=index (tt/v41/pool_split.py): the index keys and
        # pages split by user over the TP columns, column u % tp holding slot u at local slot u // tp; bf16 or bfp8 keys
        # (bf16: the baseline's keys; no parking, the restore is not split)
        self.split = SplitOwners(mesh_device, users_per_rank, ROWS) if "index" in POOL_SPLIT else None
        key_users = users_per_rank if self.split is None else self.split.local_users
        # V41_POOL_SPLIT=index,kv (pool_split.stage_rows): the compressed rows split too; a compressed
        # source's tensor is [users x the rings][local users x cap][users x INDEX_TOPK staging rows]
        self.kv_split = self.split is not None and "kv" in POOL_SPLIT
        self.topk = config.INDEX_TOPK
        if self.kv_split:
            assert kv_format == MlaKvCacheFormat.BFP8_ROWS, "V41_POOL_SPLIT=kv: BFP8_ROWS rows only"
            assert self.split.local_users == 1, "V41_POOL_SPLIT=kv: one user a column (the gather's order)"
            print(f"V41_POOL_SPLIT kv: {key_users} of {users_per_rank} slots' compressed rows a column, {self.topk} staged rows a user")
        # V41_POOL_DEAD=drop: no tiled index keys for a source no index
        # layer of this pool scores densely (a stage's carried-in source whose layers reuse the carried selection;
        # the candidate source below a candidate stage's consumers once their published lists are live): its key
        # writes skip it and nothing reads it. The candidate source's block pages are kept.
        self.dead: set = set()
        if POOL_DEAD == "drop":
            for src in sources:
                cap = max_seq_len // config.compress_ratio(src)
                cand_live = (cap + 32) // config.CANDIDATE_BLOCK_SIZE > config.CANDIDATE_TOPK_BLOCKS
                readers = [
                    l
                    for l in self.layers
                    if l in config.INDEX_SOURCE_LAYERS
                    and config.kv_source(l) == src
                    and not (0 <= config.CANDIDATE_SOURCE_LAYER < l and cand_live)
                ]
                if not readers:
                    self.dead.add(src)
            print(f"V41_POOL_DEAD drop: no tiled index keys for sources {sorted(self.dead)} (layers {self.layers[0]}..{self.layers[-1]})")
        if self.split is not None:
            assert not parking, "V41_POOL_SPLIT=index: no parking (the restore reads the replicated keys)"
            print(
                f"V41_POOL_SPLIT index: {key_users} of {users_per_rank} slots' {self.index_format} index keys a column "
                f"(slot u on column u % {self.tp})"
            )
        for src, slot in self.slots.items():
            fmt = kv_format if src >= 0 else MlaKvCacheFormat.BF16_RM
            w = fmt.storage_width(self.kv_geometry) if src >= 0 else config.HEAD_DIM
            rows = users_per_rank * slot.rows * fmt.rows_per_row
            if self.kv_split and src >= 0:
                rows = (users_per_rank * slot.comp_base + key_users * slot.cap + users_per_rank * self.topk) * fmt.rows_per_row
            if fmt == MlaKvCacheFormat.BFP8_ROWS:
                # zeros filled on device: replicated_zeros' slice_write of its block leaves a bfloat8_b tensor
                # labelled bf16 (test_v41_bfp8_rows.py::test_bfp8_allocation_routes)
                self.kv[src] = ttnn.zeros(
                    [1, 1, rows, w],
                    dtype=fmt.storage_dtype,
                    layout=fmt.storage_layout,
                    device=mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            else:
                self.kv[src] = replicated_zeros(mesh_device, rows, w, fmt.storage_dtype, fmt.storage_layout)
            assert self.kv[src].dtype == fmt.storage_dtype, (src, self.kv[src].dtype, fmt)
            if src >= 0:
                # cap + 32 rows per slot: the indexer's causal window starts past the slot's rows, the last tile
                # (never written, zero keys) is what it scores there
                assert (slot.cap + 32) % 32 == 0, slot.cap  # a user's rows start on a tile and a block page
                rows = key_users * (slot.cap + 32)
                if self.index_format == "bfp8":
                    # zeros filled on device (replicated_zeros' slice_write would relabel a bfp8 tensor bf16)
                    def zeros(shape):
                        return ttnn.zeros(
                            shape,
                            dtype=ttnn.bfloat8_b,
                            layout=ttnn.TILE_LAYOUT,
                            device=mesh_device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )

                    if src not in self.dead:
                        self.index_k[src] = zeros([key_users, 1, slot.cap + 32, idim])
                    if src == config.CANDIDATE_SOURCE_LAYER:
                        self.index_k_blocks[src] = zeros([1, rows // BLOCK_ROWS, 32, 32])
                    assert all(t.dtype == ttnn.bfloat8_b for t in (*self.index_k.values(), *self.index_k_blocks.values()))
                else:
                    # bf16 keys: the split's key_users slots, and V41_POOL_DEAD's
                    # dropped stores not allocated, as in the bfp8 branch above
                    if src not in self.dead:
                        tiled = replicated_zeros(mesh_device, rows, idim, ttnn.bfloat16, ttnn.TILE_LAYOUT)
                        self.index_k[src] = ttnn.reshape(tiled, (key_users, 1, slot.cap + 32, idim))
                    if src == config.CANDIDATE_SOURCE_LAYER:
                        self.index_k_blocks[src] = replicated_zeros(
                            mesh_device, rows // BLOCK_ROWS, BLOCK_ROWS * idim, ttnn.bfloat16
                        )
        # fp32 (kv, score) projections of every ratio-2 source's last token per slot row (the compressor carry)
        self.carry = {
            src: tuple(self._replicated(torch.zeros(1, 1, ROWS, config.HEAD_DIM), ttnn.float32) for _ in range(2))
            for src in sources
            if config.compress_ratio(src) > 1 and src in self.layers  # a source's own carry: only where it runs
        }
        self._window = {l: self._window_rows(l) for l in self.layers}
        self._offsets = {} if self.kv_split else {src: self._user_offsets(src) for src in sources}
        if self.kv_split:
            # stage_rows' constants, allocated before any capture
            self._zero_page = self._replicated(torch.zeros(1, 1, 1, 32, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            iota = torch.arange(self.topk, dtype=torch.int32).view(1, 1, 1, -1).expand(1, 1, ROWS, self.topk)
            self._topk_iota = self._replicated(iota.contiguous(), ttnn.int32)
        self._init_ccl(mesh_device)
        self.step = 0  # the global step: the ring slot every user's next window row goes to is step % RING
        # the parking buffers: per slot, per layer, the carry's shape and format (as V41PrefillState.window_carry)
        self.parked: dict[int, dict[int, ttnn.Tensor]] = {}
        if parking:
            for slot in range(self.sp * users_per_rank):
                self.parked[slot] = {}
                for l in self.layers:
                    fmt = kv_format if config.compress_ratio(l) else MlaKvCacheFormat.BF16_RM
                    self.parked[slot][l] = replicated_zeros(
                        mesh_device, WINDOW_SLOT, fmt.storage_width(self.kv_geometry), fmt.storage_dtype
                    )
        # the restore's identity index page, allocated here, before any capture: a persistent tensor allocated
        # after a capture may be overwritten by that capture's replay (the second
        # restore of a cohort hung on an index page the first restore had allocated lazily and the final chunk's
        # and the join's replays had since clobbered)
        self.restore_piece = RESTORE_PIECE
        self._iota = None
        if parking:
            host = torch.arange(RESTORE_PIECE, dtype=torch.int32).view(1, 1, 1, RESTORE_PIECE)
            self._iota = self._replicated(host, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def _replicated(self, host, dtype, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            host,
            device=self.mesh_device,
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def per_rank(self, host: torch.Tensor, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=True):
        """``host`` ``[sp, ...]`` -> each mesh row its slice (replicated over TP), as ``[1, ...]`` per chip."""
        assert host.shape[0] == self.sp, (tuple(host.shape), self.sp)
        return ttnn.from_torch(
            host,
            device=self.mesh_device if device else None,
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, (self.sp, self.tp), dims=(0, None)),
        )

    def _init_ccl(self, mesh_device) -> None:
        self.mesh_device, self.sp = mesh_device, tuple(mesh_device.shape)[0]
        self._ccl = get_tt_ccl(mesh_device) if self.sp > 1 else None
        self._num_links = fabric_num_links()
        self._sp_topology = per_axis_topology()[SP_AXIS]
        # TT_V41_RESTORE_CCL=own: the restore's own double-buffered gather and barrier semaphores (TT_CCL's form)
        self._own_semaphores = None
        self._own_idx = 0
        if self._ccl is not None and RESTORE_CCL == "own":
            crs = self._ccl.sub_device_crs
            self._own_semaphores = [
                (
                    [ttnn.create_global_semaphore(mesh_device, crs, 0) for _ in range(2)],
                    ttnn.create_global_semaphore(mesh_device, crs, 0),
                )
                for _ in range(2)
            ]

    def _semaphores(self):
        """The (gather handles, barrier handle) of the next gather: the pool's own if ``TT_V41_RESTORE_CCL=own``,
        else TT_CCL's cycled pair for the SP axis."""
        if self._own_semaphores is not None:
            pair = self._own_semaphores[self._own_idx]
            self._own_idx = (self._own_idx + 1) % 2
            return pair
        return (
            self._ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
            self._ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=SP_AXIS),
        )

    def gather_sp(self, t, dim: int):
        """Concatenate ``t`` over the mesh rows along ``dim`` (rank order) on every chip."""
        if self._ccl is None:
            return t
        ag, barrier = self._semaphores()
        return ttnn.experimental.all_gather_async(
            t,
            dim=dim,
            multi_device_global_semaphore=ag,
            barrier_semaphore=barrier,
            num_links=self._num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self._sp_topology,
            cluster_axis=SP_AXIS,
        )

    # --- addressing ----------------------------------------------------------------------------------------
    def source_of(self, layer: int) -> int:
        ratio = self.config.compress_ratio(layer)
        return self.config.kv_source(layer) if ratio else -1

    def kv_tensor(self, layer: int):
        return self.kv[self.source_of(layer)]

    def slot_rows(self, layer: int) -> int:
        """A user's stride in ``layer``'s tensor (its rings; under V41_POOL_SPLIT=kv a compressed source's rings
        alone, the compressed rows living past every user's rings)."""
        src = self.source_of(layer)
        return self.slots[src].comp_base if self.kv_split and src >= 0 else self.slots[src].rows

    def ring_row(self, layer: int) -> int:
        """Row of ring slot 0 of ``layer`` in user 0's slot (user u: + u * slot_rows)."""
        return self.slots[self.source_of(layer)].ring_base(layer)

    def comp_row(self, source: int) -> int:
        """User 0's compressed row 0 (user u: + u * slots[source].rows); under V41_POOL_SPLIT=kv the first local
        slot's (local slot j: + j * cap)."""
        if self.kv_split:
            return self.users * self.slots[source].comp_base
        return self.slots[source].comp_base

    def staging_row(self, source: int) -> int:
        """V41_POOL_SPLIT=kv: the staging region's row 0 (user u's selection i at + u * INDEX_TOPK + i)."""
        assert self.kv_split
        return self.comp_row(source) + self.split.local_users * self.slots[source].cap

    def zero_page(self):
        return self._zero_page

    def topk_iota(self, k: int):
        assert k == self.topk, (k, self.topk)
        return self._topk_iota

    def write_comp_rows(self, source: int, rows, idx, n: int) -> None:
        """The step's compressed rows of ``source`` (row i user i's, written at its compressed row ``idx[i]``; the
        sentinel skips); under V41_POOL_SPLIT=kv on the owner column's local slot only."""
        if not self.kv_split:
            scatter_rows(rows, self.kv[source], idx, dst_base=self.comp_row(source), stride=self.slots[source].rows, rows=n)
            return
        own = self.split.own_writes(idx, self.slots[source].cap)
        scatter_rows(rows, self.kv[source], own, dst_base=self.comp_row(source), stride=0, rows=n)
        ttnn.deallocate(own)

    def _window_rows(self, layer: int):
        """``sparse_sdpa`` index rows ``[1, 1, ROWS, RING]`` uint32 row-major of ``layer``'s window: row u (a user)
        its ring's rows; pad rows read user 0's ring."""
        base = self.ring_row(layer)
        rows = torch.arange(RING, dtype=torch.int32).view(1, -1) + base
        users = torch.arange(ROWS, dtype=torch.int32).clamp(max=self.users - 1).view(-1, 1) * self.slot_rows(layer)
        return self._replicated((rows + users)[None, None].contiguous(), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def window_rows(self, layer: int):
        return self._window[layer]

    def _user_offsets(self, source: int):
        users = torch.arange(ROWS, dtype=torch.int32).clamp(max=self.users - 1) * self.slots[source].rows
        rows = (users + self.comp_row(source)).view(1, 1, ROWS, 1).expand(1, 1, ROWS, self.config.INDEX_TOPK)
        return self._replicated(rows.contiguous(), ttnn.int32)

    def user_offsets(self, source: int):
        """``[1, 1, ROWS, INDEX_TOPK]`` int32 tiled: row u's offset of its compressed row 0 in the KV pool of
        ``source``, on every column."""
        return self._offsets[source]

    # --- joining ----------------------------------------------------------------------------------------------
    def write_index_keys(
        self, source: int, keys, idx, dst_base: int = 0, stride: int = 0, rows: int | None = None, owned: bool = False
    ):
        """``scatter_rows`` of row-major index keys into every representation of ``source``'s pool (the tiled slots,
        and the block pages of the candidate source): logical row ``dst_base + i * stride + idx[i]``. In a bfp8 pool the
        keys (bf16, at most a step's tile of them) are encoded once and written by ``scatter_bfp8_keys``. Under
        V41_POOL_SPLIT=index a step's write (row i user i's) goes to user i's owner column's local slot; ``owned``: ``idx``
        is already per chip (the join's keys index, the sentinel off the owner) and ``dst_base`` the local slot's."""
        if self.index_format == "bfp8":
            assert keys.shape[2] <= 64, ("bfp8 index keys: the step's rows; a join copies pages", tuple(keys.shape))
            own = None
            if self.split is not None:
                # V41_POOL_SPLIT=index: user i's key to its owner column's local slot i // tp, skipped elsewhere
                assert dst_base == 0, dst_base
                own = idx = self.split.own_writes(idx, stride)
                stride = 0
            encoded = to_bfp8_key_tiles(keys)
            if source in self.index_k:  # V41_POOL_DEAD=drop: a dropped store is not written
                scatter_bfp8_keys(encoded, self.index_k[source], idx, dst_base=dst_base, stride=stride, rows=rows)
            if source in self.index_k_blocks:
                scatter_bfp8_keys(
                    encoded, self.index_k_blocks[source], idx, dst_base=dst_base, stride=stride, rows=rows
                )
            ttnn.deallocate(encoded)
            if own is not None:
                ttnn.deallocate(own)
            return
        own = None
        if self.split is not None and not owned:
            # V41_POOL_SPLIT=index on bf16 keys: as the bfp8 branch above
            assert dst_base == 0, dst_base
            own = idx = self.split.own_writes(idx, stride)
            stride = 0
        if source in self.index_k:  # V41_POOL_DEAD=drop: a dropped store is not written
            scatter_rows(keys, self.index_k[source], idx, dst_base=dst_base, stride=stride, rows=rows)
        if source in self.index_k_blocks:
            scatter_rows(keys, self.index_k_blocks[source], idx, dst_base=dst_base, stride=stride, rows=rows)
        if own is not None:
            ttnn.deallocate(own)

    def join_inputs(self, slot: int, state: V41PrefillState, width: int | None = None) -> dict:
        """The host index tensors of ``join``: per rank (the slot's rank gets the rows, the others the sentinel)
        the ring slots of the carry's 128 rows (position ``state.start - 128 + k`` at ring slot ``(step + k) %
        RING``, so the next step's token, at ``step % RING``, replaces position ``start - 128``), per ratio the
        compressed rows written so far (sentinel past them), the slot's row of the carry buffers. ``width``
        (tokens, default the pool's ``max_seq_len``; at least ``state.start``): the compressed index covers
        ``width // ratio`` rows, so a join of a short prompt uploads a short index."""
        rank, u = divmod(slot, self.users)
        assert 0 <= rank < self.sp, slot
        width = self.max_seq_len if width is None else width
        assert state.start <= width <= self.max_seq_len, (state.start, width, self.max_seq_len)

        def index(n: int, values: torch.Tensor):
            host = torch.full((self.sp, 1, 1, n), -1, dtype=torch.int32)  # -1: the sentinel as uint32
            host[rank, 0, 0, : values.numel()] = values.to(torch.int32)
            return self.per_rank(host, ttnn.uint32, device=False)

        carried = any(c is not None for c in state.compressor_carry.values())  # an odd prompt's trailing token
        # the carry's row k is position start - RING + k: at ring slot (step + k) % RING, or, with position rings,
        # at the position's own slot
        first = state.start - RING if self.position_rings else self.step
        inputs = {
            "ring": index(RING, (torch.arange(RING) + first) % self.ring_slots),
            "row": index(1, torch.tensor([u])) if carried else index(1, torch.zeros(0)),
        }
        for ratio in sorted({self.config.compress_ratio(src) for src in self.slots if src >= 0}):
            inputs[f"comp{ratio}"] = index(width // ratio, torch.zeros(state.start // ratio))
            if self.split is not None:
                # V41_POOL_SPLIT=index: the keys' copy on the slot's own column alone
                inputs[f"keys{ratio}"] = self.split.join_index(
                    rank, u, width // ratio, torch.zeros(state.start // ratio), self.sp
                )
        return inputs

    def join_ops(self, slot: int, state: V41PrefillState, idx: dict) -> None:
        """The device ops of ``join`` on the index buffers ``idx`` (as ``join_inputs``, on device): the same graph
        for every state of the geometry and every step (capturable per state, slot and index width)."""
        bfp8 = self.kv_format == MlaKvCacheFormat.BFP8_ROWS
        # a BFP8_ROWS pool joins bf16 states (their rows encoded here) or BFP8_ROWS states (their rows copied as they
        # are); every other pool joins its own format
        state_bfp8 = state.compressed_kv_format == MlaKvCacheFormat.BFP8_ROWS
        assert state.compressed_kv_format == self.kv_format or (
            bfp8 and state.compressed_kv_format == MlaKvCacheFormat.BF16_RM
        ), (
            state.compressed_kv_format,
            self.kv_format,
        )
        state_keys_bfp8 = getattr(state, "index_format", "bf16") == "bfp8"
        assert not state_keys_bfp8 or self.index_format == "bfp8", "a bfp8 state's keys join a bfp8-key pool"
        assert state.geometry.max_seq_len <= self.max_seq_len, (state.geometry.max_seq_len, self.max_seq_len)
        cfg, g = self.config, state.geometry
        u = slot % self.users
        for src in state.kv:
            ratio = cfg.compress_ratio(src)
            comp, cap = idx[f"comp{ratio}"], self.slots[src].cap
            n = min(cap, g.compressed_rows(ratio), comp.shape[3])  # the index width bounds the rows copied
            base = u * self.slots[src].rows + self.comp_row(src)
            if self.kv_split:  # the slot's compressed rows on its own column alone (the key index), local slot
                comp, base = idx[f"keys{ratio}"], self.comp_row(src) + self.split.local(u) * cap
            if state_bfp8:
                # the state's rows are the pool's format already: a row copy (mode 3), sentinel rows skipped
                scatter_rows(
                    state.kv[src],
                    self.kv[src],
                    comp,
                    src_base=g.kv_row_of_compressed(0),
                    dst_base=base,
                    stride=1,
                    rows=n,
                )
            elif bfp8:
                self._join_bfp8_rows(state.kv[src], self.kv[src], comp, g.kv_row_of_compressed(0), base, n)
            else:
                scatter_rows(
                    state.kv[src],
                    self.kv[src],
                    comp,
                    src_base=g.kv_row_of_compressed(0),
                    dst_base=base,
                    stride=1,
                    rows=n,
                )
            # V41_POOL_SPLIT=index: the keys to the slot's column alone (the others' index the sentinel), its local slot
            kcomp, ku = (comp, u) if self.split is None else (idx[f"keys{ratio}"], self.split.local(u))
            if state_keys_bfp8:
                join_bfp8_state_keys(state, src, self.index_k.get(src), self.index_k_blocks.get(src), kcomp, ku, cap, n)
            elif self.index_format == "bfp8":
                join_bfp8_keys(state.index_k[src], self.index_k.get(src), self.index_k_blocks.get(src), kcomp, ku, cap, n)
            else:
                # bf16 keys: under V41_POOL_SPLIT=index the keys index and the local slot
                self.write_index_keys(
                    src, state.index_k[src], kcomp, dst_base=ku * (cap + 32), stride=1, rows=n, owned=self.split is not None
                )
        carry0 = state.window_carry[self.layers[0]]
        assert carry0.shape[2] // (16 if is_bfp8_rows(carry0) else 1) == RING, tuple(carry0.shape)  # logical rows
        for layer in self.layers:
            base = u * self.slot_rows(layer) + self.ring_row(layer)
            carry = state.window_carry[layer]
            if state_bfp8 and self.source_of(layer) >= 0:
                scatter_rows(carry, self.kv_tensor(layer), idx["ring"], dst_base=base)  # bfp8 rows to bfp8 rings
            elif bfp8 and self.source_of(layer) >= 0:
                encoded = to_bfp8_rows(carry)
                scatter_rows(encoded, self.kv_tensor(layer), idx["ring"], dst_base=base)
                ttnn.deallocate(encoded)
            else:
                scatter_rows(carry, self.kv_tensor(layer), idx["ring"], dst_base=base)
        for src, dst_pair in self.carry.items():
            # the state's carry buffers (stale after a prefill of complete groups: then idx["row"] is the sentinel
            # and the slot's first step, which starts a group, writes the carry)
            for t, dst in zip(state.carry_buffers[src], dst_pair):
                assert t.shape[2] == 1, tuple(t.shape)  # a prefill's row
                src_rows = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
                dst_rows = ttnn.to_layout(dst, ttnn.ROW_MAJOR_LAYOUT)
                scatter_rows(src_rows, dst_rows, idx["row"])
                ttnn.copy(ttnn.to_layout(dst_rows, ttnn.TILE_LAYOUT), dst)
                ttnn.deallocate(src_rows)
                ttnn.deallocate(dst_rows)

    @staticmethod
    def _join_bfp8_rows(state_kv, pool_kv, comp, first: int, base: int, n: int, piece: int = RESTORE_PIECE):
        """The join's compressed rows into a BFP8_ROWS pool: rows ``first .. first + n`` of the bf16 state, in pieces
        of ``piece`` rows (the encoded copy is a transient of 544 B a row), each encoded and scattered to logical
        row ``base + i + comp[i]`` as the bf16 join does (rows whose ``comp`` entry is the sentinel are skipped)."""
        for a in range(0, n, piece):
            b = min(a + piece, n)
            m = b - a + (b - a) % 2  # an even row count (the encoding packs two rows a tile); the spare row is skipped
            m = min(m, state_kv.shape[2] - first - a)
            part = ttnn.slice(state_kv, [0, 0, first + a, 0], [1, 1, first + a + m, state_kv.shape[3]])
            if m % 2:
                part = ttnn.pad(part, [(0, 0), (0, 0), (0, 1), (0, 0)], 0.0)
            encoded = to_bfp8_rows(part)
            ttnn.deallocate(part)
            idx = comp if a == 0 else ttnn.slice(comp, [0, 0, 0, a], [1, 1, 1, comp.shape[3]])
            scatter_rows(encoded, pool_kv, idx, dst_base=base + a, stride=1, rows=b - a)
            ttnn.deallocate(encoded)
            if a:
                ttnn.deallocate(idx)

    # --- parking and restoring (TT_V41_DEFER_FINAL) ----------------------------------------
    def park_carries(self, slot: int, state: V41PrefillState) -> None:
        """Copy ``state``'s window carries into ``slot``'s parking buffers (after the slot's join)."""
        for layer, dst in self.parked[slot].items():
            ttnn.copy(state.window_carry[layer], dst)

    def unpark_carries(self, slot: int, state: V41PrefillState) -> None:
        for layer, src in self.parked[slot].items():
            ttnn.copy(src, state.window_carry[layer])

    def iota(self, n: int):
        """The ``[1, 1, 1, RESTORE_PIECE]`` uint32 row-major ``0 .. RESTORE_PIECE - 1`` page on every chip (the
        restore's destination index; ``scatter_rows(..., rows=n)`` reads its first ``n`` entries)."""
        assert self._iota is not None and 0 < n <= self.restore_piece, (n, self.restore_piece)
        return self._iota

    def restore_ops(
        self, slot: int, state: V41PrefillState, length: int, piece: int = RESTORE_PIECE, probe=None
    ) -> dict:
        """The device ops of a restore: ``slot``'s first ``length`` tokens of compressed KV and index keys (the
        bulk chunks of a parked request, or the width bucket holding them: the rows past the prefix are the
        slot's stale rows, which nothing reads before the final chunk overwrites its own and attention masks the
        rest, as the serial path's state keeps stale rows past ``start``) back into ``state``'s caches on every
        chip, in pieces of at most ``piece`` tokens. Per source and piece: the slot's rows sliced on every rank
        (each rank its own slot ``u``), gathered over the SP axis (``[1, 1, sp * n, W]``: the owning rank's
        segment is at ``rank * n``), and the owner's segment scattered into the state (KV: row-major into
        row-major; index keys: the tiled rows into ``index_k_tiled`` and, untilized, into the row-major
        ``index_k``). Then the window carries from the parking buffers. The host fields are ``restore_host``'s
        (so the ops can be captured per width and replayed for any prefix in the bucket). ``probe(tag)`` is called
        after each gather (a memory probe). Returns the op counts."""
        assert state.compressed_kv_format == self.kv_format, (state.compressed_kv_format, self.kv_format)
        assert self.index_format == "bf16", "a restore reads bf16 index keys back (TT_V41_POOL_INDEX_FORMAT unset)"
        assert state.geometry.max_seq_len <= self.max_seq_len, (state.geometry.max_seq_len, self.max_seq_len)
        assert length % 32 == 0 and 0 < length <= state.geometry.max_seq_len, length
        cfg, g = self.config, state.geometry
        rank, u = divmod(slot, self.users)
        assert 0 < piece <= self.restore_piece, (piece, self.restore_piece)
        counts = {"gathers": 0, "scatters": 0, "layouts": 0, "pieces": 0}
        for src in state.kv:
            ratio = cfg.compress_ratio(src)
            n_rows = length // ratio
            step_rows = piece // ratio
            assert step_rows % 32 == 0 and n_rows % 32 == 0, (step_rows, n_rows)
            kv, cap = self.kv[src], self.slots[src].cap
            w = kv.shape[3]
            idim = cfg.INDEX_HEAD_DIM
            base = u * self.slots[src].rows + self.comp_row(src)
            assert n_rows <= cap, (n_rows, cap)
            for a in range(0, n_rows, step_rows):
                b = min(a + step_rows, n_rows)
                n = b - a
                counts["pieces"] += 1
                # the compressed KV rows: 528-byte FP8 pages, which the gather refuses (a DRAM page must be a
                # multiple of 64 bytes on Blackhole), so the slot's rows are packed eight to a 4,224-byte page
                # (``scatter_rows`` into block pages), the pages gathered, and the owner's rows unpacked into the
                # state (``scatter_rows`` from block pages, ``src_pages``)
                assert n % BLOCK_ROWS == 0 and (BLOCK_ROWS * w * kv.element_size()) % 2 == 0, (n, w)
                pages = ttnn.allocate_tensor_on_device(  # bf16 pages of the FP8 rows' bytes: a dtype the CCL moves
                    ttnn.Shape([1, 1, n // BLOCK_ROWS, BLOCK_ROWS * w * kv.element_size() // 2]),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                    self.mesh_device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                scatter_rows(kv, pages, self.iota(n), src_base=base + a, rows=n)
                gathered = self.gather_sp(pages, dim=2)
                ttnn.deallocate(pages)
                if probe is not None:
                    probe(f"kv[{src}] {a}:{b}")
                scatter_rows(
                    gathered,
                    state.kv[src],
                    self.iota(n),
                    src_base=rank * n,
                    dst_base=g.kv_row_of_compressed(a),
                    rows=n,
                    src_pages=True,
                )
                ttnn.deallocate(gathered)
                counts["gathers"] += 1
                counts["scatters"] += 2
                # the index keys: tiled in the pool, both forms in the state
                tiles = ttnn.slice(self.index_k[src], [u, 0, a, 0], [u + 1, 1, b, idim])
                gathered = self.gather_sp(tiles, dim=2)
                ttnn.deallocate(tiles)
                if probe is not None:
                    probe(f"index_k[{src}] {a}:{b}")
                part = ttnn.slice(gathered, [0, 0, rank * n, 0], [1, 1, (rank + 1) * n, idim])
                ttnn.deallocate(gathered)
                if src in state.index_k_tiled:
                    ttnn.experimental.slice_write(
                        part, state.index_k_tiled[src], [0, 0, a, 0], [1, 1, b, idim], [1, 1, 1, 1]
                    )
                rm = ttnn.to_layout(part, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(part)
                ttnn.experimental.slice_write(rm, state.index_k[src], [0, 0, a, 0], [1, 1, b, idim], [1, 1, 1, 1])
                ttnn.deallocate(rm)
                counts["gathers"] += 1
                counts["layouts"] += 1
        self.unpark_carries(slot, state)
        return counts

    @staticmethod
    def restore_host(state: V41PrefillState, length: int) -> None:
        """The host side of a restore of a ``length``-token prefix (a multiple of the chunk): ``state.start``; no
        selection, Engram history (re-seeded from the tokens by the final chunk's host pipeline) or compressor
        carry (a bulk ends on a chunk boundary)."""
        assert length % state.geometry.chunk == 0 and 0 < length <= state.geometry.max_seq_len, length
        state.start = length
        state.selection = {}
        state.engram_history = None
        for src in state.compressor_carry:
            state.compressor_carry[src] = None

    def join(self, slot: int, state: V41PrefillState) -> None:
        """Copy ``state`` (a prefill's caches, replicated on every chip) into pool slot ``slot`` (rank ``slot //
        users``, row ``slot % users``), eagerly: ``join_ops`` on ``join_inputs`` uploaded for this join."""
        idx = {k: ttnn.to_device(v, self.mesh_device) for k, v in self.join_inputs(slot, state).items()}
        self.join_ops(slot, state, idx)
        for t in idx.values():
            ttnn.deallocate(t)
