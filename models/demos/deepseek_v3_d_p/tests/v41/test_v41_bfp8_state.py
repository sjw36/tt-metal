# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""bfp8 prefill states (``TT_V41_KV_FORMAT=bfp8_rows``, ``TT_V41_STATE_INDEX_FORMAT=bfp8``):
the state's rows in sparse_sdpa's BFP8_ROWS half-tiles and its index keys in bfloat8_b tiles (and pages),
written by the chunk, read by the prefill attention and indexer, and joined into a bfp8 pool as a copy. Judged
exactly:

* a state's writes over two chunks and a padded tail: every compressed and window row reads back equal to the device's
  own bfp8 encoding of the same rows (and agrees with the host's bfp8 rounding up to ties), every carry likewise, and
  FP4 index keys read back unchanged from the tiles and the pages;
* ``sparse_sdpa`` at the prefill shape (hundreds of query rows a chip) over a BFP8_ROWS state tensor equals the op over
  a bf16 tensor of the same rounded values bit for bit, as at the decode shape (tests/ttnn's
  test_sparse_sdpa_bfp8_rows);
* ``indexer_score_dsa`` over a bfp8 key slice with the prefill's query rows equals bf16 tiles of the same keys bit for
  bit, and ``candidate_scores`` over bfp8 pages from page 0 equals bf16 pages likewise;
* the join as a copy: a bfp8 state's rows and keys copied into zero bfp8 pool tensors give the same bytes as the
  encoded join (``V41DecodePool._join_bfp8_rows``, ``join_bfp8_keys``) of the bf16 rows and keys of the same values."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.v41.cache import WINDOW_SLOT, V41PrefillState, bfp8_zeros
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import candidate_scores
from models.demos.deepseek_v3_d_p.tt.v41.pool import (
    V41DecodePool,
    from_bfp8_rows,
    join_bfp8_keys,
    join_bfp8_state_keys,
    scatter_rows,
    to_bfp8_key_pages,
    to_bfp8_key_tiles,
    to_bfp8_rows,
)
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

D, IDIM = C.HEAD_DIM, C.INDEX_HEAD_DIM


def _fp4_keys(n: int, g) -> torch.Tensor:
    """[n, 128] bf16 FP4 E2M1 codes with one power-of-two scale a 32-dim group (the pool's keys)."""
    codes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    v = codes[torch.randint(0, 8, (n, IDIM), generator=g)] * torch.where(
        torch.rand(n, IDIM, generator=g) < 0.5, -1.0, 1.0
    )
    scale = 2.0 ** torch.randint(-12, 3, (n, IDIM // 32, 1), generator=g).float()
    return (v.view(n, IDIM // 32, 32) * scale).view(n, IDIM).to(torch.bfloat16)


def _spread_rows(n: int, g) -> torch.Tensor:
    """[n, 512] bf16 rows that bfp8 rounds: exponents spread across each 16-dim group."""
    return (torch.randn(n, D, generator=g) * torch.logspace(-3, 1, D).view(1, D)).to(torch.bfloat16)


def _host(t) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()[0, 0]


def _host_bfp8_rows(rows: torch.Tensor) -> torch.Tensor:
    """``rows`` [n, 512] rounded to bfloat8_b by ttnn's host conversion of the BFP8_ROWS layout."""
    n = rows.shape[0]
    t = ttnn.from_torch(rows.reshape(1, 1, 16 * n, 32), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).float().reshape(n, D)


def _replicated(mesh_device, t: torch.Tensor, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(
        t, device=mesh_device, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
    )


MESHES = galaxy_meshes()


@pytest.mark.parametrize("index_format", ["bfp8", "bf16"])
@pytest.mark.parametrize("mesh_device, device_params", MESHES, indirect=True)
def test_bfp8_state_writes_over_chunks(mesh_device, device_params, index_format):
    """test_cache_layout.py::test_state_writes_over_chunks for a bfp8 state: two full chunks and a padded tail through
    SP-sharded rows; the rows equal the device's own encoding of them, the keys exact. ``index_format``: the
    state's keys in bfp8 or bf16 (the rows alone: TT_V41_KV_FORMAT=bfp8_rows with
    TT_V41_STATE_INDEX_FORMAT unset)."""
    chunk, max_seq = 1024, 3072
    layers = [0, 2, 3, 20]  # ratio 0, ratio-2 source, its consumer, the ratio-1 candidate source
    state = V41PrefillState(
        mesh_device, C, max_seq, chunk, layers, kv_format=MlaKvCacheFormat.BFP8_ROWS, index_format=index_format
    )
    key_dtype = ttnn.bfloat8_b if index_format == "bfp8" else ttnn.bfloat16
    assert state.kv[20].dtype == ttnn.bfloat8_b and state.index_k[20].dtype == key_dtype
    assert state.swa_scratch.dtype == ttnn.bfloat16 and (20 in state.index_k_blocks) == (index_format == "bfp8")
    shape = tuple(mesh_device.shape)
    g = torch.Generator().manual_seed(3)
    expect_kv = {l: torch.zeros(state.geometry.kv_rows(C.compress_ratio(l)), D) for l in (2, 20)}
    expect_idx = {l: torch.zeros(state.geometry.compressed_rows(C.compress_ratio(l)), IDIM) for l in (2, 20)}
    expect_carry = {l: torch.zeros(WINDOW_SLOT, D) for l in layers}

    def sp_sharded(t):
        return ttnn.from_torch(
            t[None, None],
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, shape, dims=(2, None)),
        )

    def encoded(rows: torch.Tensor) -> torch.Tensor:
        """The device's bfp8 encoding of ``rows`` [n, 512] (n even), read back: what the state must hold."""
        return _host(from_bfp8_rows(to_bfp8_rows(_replicated(mesh_device, rows[None, None])))).reshape(-1, D)

    def logical(t) -> torch.Tensor:
        return _host(from_bfp8_rows(t)).reshape(-1, D) if t.dtype == ttnn.bfloat8_b else _host(t)

    ties = []
    for length in (chunk, chunk, 700):
        start = state.start
        for source in (2, 20):
            r = C.compress_ratio(source)
            rows_kv = _spread_rows(chunk // r, g)
            rows_ik = _fp4_keys(chunk // r, g)
            state.write_compressed(source, sp_sharded(rows_kv), sp_sharded(rows_ik), length)
            first, count = state.geometry.new_compressed_rows(start, length, r)
            w = state.geometry.window_rows
            enc = encoded(rows_kv)
            expect_kv[source][w + first : w + first + count] = enc[:count]
            expect_idx[source][first : first + count] = rows_ik[:count].float()
            ties.append(float((enc != _host_bfp8_rows(rows_kv)).float().mean()))
        for layer in layers:
            window = _spread_rows(chunk, g)
            dst = state.write_window(layer, sp_sharded(window))
            win = encoded(window) if dst.dtype == ttnn.bfloat8_b else window.float()
            region = torch.cat([expect_carry[layer], win])
            got = logical(dst)[: state.geometry.window_rows]
            assert torch.equal(got, region), f"layer {layer} window region"
            state.update_window_carry(layer, length)
            expect_carry[layer] = region[length : length + WINDOW_SLOT]
            assert torch.equal(logical(state.window_carry[layer]), expect_carry[layer]), f"layer {layer} carry"
        state.advance(length)

    for source in (2, 20):
        w = state.geometry.window_rows
        rows = expect_idx[source].shape[0]
        assert torch.equal(logical(state.kv[source])[w:], expect_kv[source][w:]), f"compressed KV of {source}"
        if index_format == "bfp8":
            keys = _host(ttnn.typecast(state.index_k[source], ttnn.bfloat16))[:rows]
            assert torch.equal(keys, expect_idx[source]), f"index-K tiles of {source}"
        assert torch.equal(_host(state.index_k_rows(source, 0, rows)), expect_idx[source]), f"index_k_rows {source}"
    if index_format == "bfp8":
        pages = state.index_k_blocks[20]
        from models.demos.deepseek_v3_d_p.tt.v41.pool import from_bfp8_key_pages

        assert torch.equal(_host(from_bfp8_key_pages(pages)), expect_idx[20]), "candidate source pages"
    print(f"bfp8 state writes: exact over 3 chunks; device encoding differs from the host's rounding (ties) in {ties}")


@pytest.mark.parametrize("H, S, T, topk", [(64, 320, 10368, 640), (32, 640, 6272, 640)])
def test_prefill_sparse_sdpa_bfp8_rows(device, H, S, T, topk):
    """sparse_sdpa at the prefill shape over a BFP8_ROWS state tensor vs a bf16 tensor of the same values."""
    g = torch.Generator().manual_seed(S)
    q = torch.randn(1, H, S, D, generator=g).to(torch.bfloat16)
    kv = _spread_rows(T, g)
    cache = ttnn.from_torch(
        kv.reshape(1, 1, 16 * T, 32),
        device=device,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    exact = ttnn.to_torch(cache).to(torch.bfloat16).reshape(1, 1, T, D)
    exact_dev = ttnn.from_torch(exact, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    idx = torch.full((1, 1, S, topk), -1, dtype=torch.int32)
    for s in range(S):
        n = 1 + (s * 37) % topk
        idx[0, 0, s, :n] = torch.randperm(T, generator=g)[:n].to(torch.int32)
    tq = ttnn.from_torch(q, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    ti = ttnn.from_torch(idx, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    def run(kvt, fmt):
        return ttnn.to_torch(
            ttnn.transformer.sparse_sdpa(tq, kvt, ti, D, kv_format=fmt, scale=D**-0.5, k_chunk_size=128)
        )

    a = run(cache, ttnn.transformer.SparseKVFormat.BFP8_ROWS)
    b = run(exact_dev, ttnn.transformer.SparseKVFormat.BF16)
    print(f"prefill sparse_sdpa H{H} S{S} T{T}: BFP8_ROWS bit-identical to bf16 of the same values {torch.equal(a, b)}")
    assert torch.equal(a, b)


def test_prefill_scorers_bfp8_keys(device):
    """indexer_score_dsa with the prefill's query rows (no cache_batch_idx) over a bfp8 key slice vs bf16 tiles, and
    candidate_scores over bfp8 pages from page 0 vs bf16 pages: bit-identical."""
    g = torch.Generator().manual_seed(11)
    width, qrows = 2048, 256
    keys = _fp4_keys(width, g)
    q = _fp4_keys(32 * qrows, g).view(1, 32, qrows, IDIM)
    w = (torch.randn(1, 1, qrows, 32, generator=g) * 0.05).to(torch.bfloat16)

    def tile(t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            t, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    config = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=256, head_group_size=0)
    outs = []
    for k in (tile(keys.view(1, 1, width, IDIM)), tile(keys.view(1, 1, width, IDIM), ttnn.bfloat8_b)):
        s = ttnn.experimental.indexer_score_dsa(
            tile(q), k, tile(w), chunk_start_idx=width - qrows, seq_shard_axes=[], program_config=config
        )
        outs.append(ttnn.to_torch(s).float())
    same_dsa = torch.equal(outs[0], outs[1])
    # candidate_scores: 32 query rows over 64 candidate blocks of the slot's 256, from page 0
    rows, nk, blocks_u = 32, 64, width // 8
    qc = _fp4_keys(rows * 32, g).view(rows, 32 * IDIM)
    wc = (torch.randn(rows, 32, generator=g) * 0.05).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(blocks_u, generator=g)[:nk] for _ in range(rows)]).to(torch.int32)
    rm = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
        t.reshape(1, 1, *t.shape[-2:]), device=device, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    pin = rm(torch.full((1, rows), width - 1, dtype=torch.int32), ttnn.uint32)
    p16 = rm(keys.reshape(blocks_u, 8 * IDIM))
    p8 = to_bfp8_key_pages(rm(keys))
    c = [
        ttnn.to_torch(candidate_scores(rm(qc), rm(wc), p, rm(ids, ttnn.uint32), pin, 0, width, block_base=0)).float()
        for p in (p16, p8)
    ]
    same_cand = torch.equal(c[0], c[1])
    print(f"prefill scorers over bfp8 keys: indexer_score_dsa bit-identical {same_dsa}, candidate_scores {same_cand}")
    assert same_dsa and same_cand


def test_join_as_copy_equals_encoded_join(device):
    """A bfp8 state's rows (BFP8_ROWS) and keys (bfp8 tiles and pages) copied into zero pool tensors (the join as a copy)
    give the bytes the encoded join of the bf16 rows and keys of the same values writes."""
    g = torch.Generator().manual_seed(5)
    n, cap, u = 1000, 2016, 1  # a slot of 2,016 rows (cap + 32 a multiple of 32), slot 1
    rows = _spread_rows(n, g)
    keys = torch.cat(
        [_fp4_keys(n, g), torch.zeros(-(-n // 32) * 32 - n, IDIM, dtype=torch.bfloat16)]
    )  # a state: zeros past n
    rm = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
        t.reshape(1, 1, *t.shape[-2:]),
        device=device,
        dtype=dt,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    comp = rm(torch.cat([torch.arange(n), torch.full((24,), -1)]).to(torch.int32).view(1, -1), ttnn.uint32)
    base = u * (cap + 32)
    slots = 2 * (cap + 32)
    # rows: the encoded join encodes the bf16 state's rows; the join as a copy copies the bfp8 state's rows
    pool_a, pool_b = bfp8_zeros(device, (1, 1, 16 * slots, 32)), bfp8_zeros(device, (1, 1, 16 * slots, 32))
    V41DecodePool._join_bfp8_rows(rm(rows), pool_a, comp, 0, base, n)
    state_rows = to_bfp8_rows(rm(torch.cat([rows, torch.zeros(n % 2, D, dtype=torch.bfloat16)])))
    scatter_rows(state_rows, pool_b, comp, src_base=0, dst_base=base, stride=1, rows=n)
    same_rows = torch.equal(ttnn.to_torch(pool_a), ttnn.to_torch(pool_b))
    # keys: tiles and pages
    ka, kb = bfp8_zeros(device, (2, 1, cap + 32, IDIM)), bfp8_zeros(device, (2, 1, cap + 32, IDIM))
    pa, pb = bfp8_zeros(device, (1, slots // 8, 32, 32)), bfp8_zeros(device, (1, slots // 8, 32, 32))
    join_bfp8_keys(rm(keys[:n]), ka, pa, comp, u, cap, n)

    class _State:
        index_k = {20: to_bfp8_key_tiles(rm(torch.cat([keys, torch.zeros(32, IDIM, dtype=torch.bfloat16)])))}
        index_k_blocks = {20: to_bfp8_key_pages(rm(keys))}

    join_bfp8_state_keys(_State, 20, kb, pb, comp, u, cap, n)
    same_tiles = torch.equal(ttnn.to_torch(ka), ttnn.to_torch(kb))
    same_pages = torch.equal(ttnn.to_torch(pa), ttnn.to_torch(pb))
    print(f"join as a copy against the encoded join: rows {same_rows}, key tiles {same_tiles}, pages {same_pages}")
    assert same_rows and same_tiles and same_pages
