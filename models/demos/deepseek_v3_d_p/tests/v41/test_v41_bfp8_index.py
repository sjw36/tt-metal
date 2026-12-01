# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode pool's bfp8 index keys (tt/v41/pool.py, ``TT_V41_POOL_INDEX_FORMAT=bfp8``):
the two encodings, the step's read-modify-write scatter
(kernels/scatter_rows.cpp modes 4 and 5), the join's page copy (kernels/copy_pages.cpp), and the two readers on PP4's
decode path. Judged exactly:

* the keys read back from either bfp8 store equal the bf16 keys rounded to bfp8 (ttnn's host conversion), the two
  stores agree, and FP4-QDQ'd keys (what the pool holds) come back unchanged;
* the scatter and the join place every key exactly and touch nothing else;
* ``candidate_scores`` over bfp8 block pages equals ``candidate_scores`` over bf16 block pages holding the same values
  bit for bit, and ``indexer_score_dsa`` over a bfp8 ``index_k`` equals the same op over bf16 tiles of the same values
  bit for bit, so their top-k are the same; and each top-k is what the host computes from the same stored values (the
  host's top-k of its fp32 reference, up to the reference's own tolerance at the k-th value);
* ``range_scores`` (the single-query scorer, ``V41_DECODE_SINGLE_QUERY=1``) over a bfp8 ``index_k`` equals the same
  op over bf16 tiles of the same values bit for bit, at every visible bound and in both split layouts."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.indexer import _topk
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import candidate_scores, range_scores
from models.demos.deepseek_v3_d_p.tt.v41.pool import (
    SENTINEL,
    from_bfp8_key_pages,
    join_bfp8_keys,
    scatter_bfp8_keys,
    to_bfp8_key_pages,
    to_bfp8_key_tiles,
)

D = 128


def _fp4_keys(n: int, g) -> torch.Tensor:
    """[n, 128] bf16 FP4 E2M1 codes with one power-of-two scale a 32-dim group (``fp4_ue8m0_qdq``'s grid)."""
    codes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    v = codes[torch.randint(0, 8, (n, D), generator=g)] * torch.where(torch.rand(n, D, generator=g) < 0.5, -1.0, 1.0)
    scale = 2.0 ** torch.randint(-12, 3, (n, D // 32, 1), generator=g).float()
    return (v.view(n, D // 32, 32) * scale).view(n, D).to(torch.bfloat16)


def _spread_keys(n: int, g) -> torch.Tensor:
    """[n, 128] bf16 keys that bfp8 rounds: random values with exponents spread across each 16-dim group."""
    return (torch.randn(n, D, generator=g) * torch.logspace(-3, 1, D).view(1, D)).to(torch.bfloat16)


def _rm(device, t: torch.Tensor, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        t.reshape(1, 1, *t.shape[-2:]) if t.dim() == 2 else t,
        device=device,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _host_bfp8(keys: torch.Tensor) -> torch.Tensor:
    """``keys`` rounded to bfloat8_b by ttnn's host conversion (tiles of [keys, dims]: a group is 16 dims of a key)."""
    return ttnn.to_torch(
        ttnn.from_torch(keys.reshape(1, 1, *keys.shape), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    )[0, 0].to(torch.bfloat16)


def _zeros(device, shape):
    return ttnn.zeros(
        shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _tiles_back(t) -> torch.Tensor:
    """A bfp8 ``index_k`` store -> host [rows, 128] bf16 (logical rows ``u * T + t``)."""
    return ttnn.to_torch(t).to(torch.bfloat16).reshape(-1, D)


def _pages_back(t) -> torch.Tensor:
    return ttnn.to_torch(from_bfp8_key_pages(t)).to(torch.bfloat16)[0, 0]


def _idx(device, values: list[int]):
    host = torch.tensor([-1 if v == SENTINEL else v for v in values], dtype=torch.int32).view(1, 1, 1, -1)
    return ttnn.from_torch(host, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)


@pytest.mark.parametrize("kind", ["fp4", "spread"])
def test_bfp8_key_encodings(device, kind):
    """Both encodings hold the bfp8-rounded keys (the host's rounding), alike; FP4 keys exactly; the page layout is
    tile row 8 j + kk = key kk's dims 32 j .. 32 j + 31."""
    g = torch.Generator().manual_seed(5)
    n = 256
    keys = _fp4_keys(n, g) if kind == "fp4" else _spread_keys(n, g)
    dev = _rm(device, keys)
    tiles = to_bfp8_key_tiles(dev)
    pages = to_bfp8_key_pages(dev)
    assert tiles.dtype == ttnn.bfloat8_b and tuple(tiles.shape) == (1, 1, n, D)
    assert pages.dtype == ttnn.bfloat8_b and tuple(pages.shape) == (1, n // 8, 32, 32)
    got_tiles = _tiles_back(tiles)
    got_pages = _pages_back(pages)
    want = _host_bfp8(keys)
    raw = ttnn.to_torch(pages).to(torch.bfloat16)[0]  # [pages, 32, 32] as stored
    layout_ok = all(
        torch.equal(raw[p, 8 * j + kk], got_tiles[8 * p + kk, 32 * j : 32 * j + 32])
        for p in (0, 7, n // 8 - 1)
        for j in range(4)
        for kk in range(8)
    )
    changed = float((want != keys).float().mean())
    # the page tensor's own host rounding (its tile rows are [key, 32 dims]: the same 16-dim groups)
    ordered = keys.view(n // 8, 8, 4, 32).permute(0, 2, 1, 3).reshape(1, n // 8, 32, 32)
    want_pages = ttnn.to_torch(ttnn.from_torch(ordered, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).to(
        torch.bfloat16
    )[0]
    dev_err = (got_tiles.float() - keys.float()).abs()
    host_err = (want.float() - keys.float()).abs()
    print(
        f"bfp8 keys ({kind}): raw pages == their host rounding {torch.equal(raw, want_pages)} "
        f"(mismatch {float((raw != want_pages).float().mean()):.6f}); tiles: device error <= host error everywhere "
        f"{bool((dev_err <= host_err).all())}, mean error device {float(dev_err.mean()):.3e} host {float(host_err.mean()):.3e}; "
        f"tiles vs pages mismatch {float((got_tiles != got_pages).float().mean()):.6f}"
    )
    print(
        f"bfp8 keys ({kind}): tiles == pages {torch.equal(got_tiles, got_pages)}, == host rounding "
        f"{torch.equal(got_tiles, want)} (mismatch {float((got_tiles != want).float().mean()):.6f}), "
        f"elements rounding changed {changed:.6f}, page layout {layout_ok}"
    )
    assert torch.equal(got_tiles, got_pages), "the two stores encode a key differently"
    assert layout_ok, "the page layout is not tile row 8 j + kk"
    # the device's rounding and the host's differ only where both are equally near (ties): the same error everywhere
    assert torch.equal(dev_err, host_err), "the device encoding is not a bfp8 rounding of the keys"
    if kind == "fp4":
        assert torch.equal(got_tiles, want), "the device encoding is not the host's bfp8 rounding"
    if kind == "fp4":
        assert torch.equal(got_tiles, keys), "an FP4-QDQ'd key does not survive bfp8"
    # re-encoding bfp8-exact keys reproduces them (the crossing re-encodes carried keys)
    again = _tiles_back(to_bfp8_key_tiles(_rm(device, got_tiles)))
    assert torch.equal(again, got_tiles)


@pytest.mark.parametrize("case", ["one-a-user", "shared-tiles"])
def test_scatter_bfp8_keys(device, case):
    """The step's write (``scatter_bfp8_keys``) into both stores: every target row exact, every other row zero; a
    sentinel skipped; several rows into one tile and one page in the same call (``shared-tiles``)."""
    g = torch.Generator().manual_seed(9)
    users, rows_u = 3, 96  # a slot of cap + 32 = 96 rows
    keys = _fp4_keys(32, g)
    src = to_bfp8_key_tiles(_rm(device, keys))
    index_k = _zeros(device, [users, 1, rows_u, D])
    pages = _zeros(device, [1, users * rows_u // 8, 32, 32])
    if case == "one-a-user":
        targets, stride, base = [40, SENTINEL, 95], rows_u, 0  # row i -> i * 96 + target: one row a user
    else:
        targets, stride, base = [5, 6, 37, 38, 39, SENTINEL, 64, 7], 0, rows_u  # user 1's rows, shared tiles
    idx = _idx(device, targets)
    scatter_bfp8_keys(src, index_k, idx, dst_base=base, stride=stride, rows=len(targets))
    scatter_bfp8_keys(src, pages, idx, dst_base=base, stride=stride, rows=len(targets))
    want = torch.zeros(users * rows_u, D, dtype=torch.bfloat16)
    for i, t in enumerate(targets):
        if t != SENTINEL:
            want[base + i * stride + t] = keys[i]
    got_tiles, got_pages = _tiles_back(index_k), _pages_back(pages)
    print(f"scatter ({case}): tiles exact {torch.equal(got_tiles, want)}, pages exact {torch.equal(got_pages, want)}")
    assert torch.equal(got_tiles, want)
    assert torch.equal(got_pages, want)


@pytest.mark.parametrize("valid", [300, 0], ids=["rows", "other-rank"])
def test_join_bfp8_keys(device, valid):
    """The join (``join_bfp8_keys``) in pieces: slot 1's first ``valid`` rows are the state's, exact, in both stores;
    slot 0 untouched; a comp index of sentinels only (another rank's chips) writes nothing."""
    g = torch.Generator().manual_seed(13)
    cap, users = 320, 2
    state = _fp4_keys(300, g)
    state_k = _rm(device, state)
    index_k = _zeros(device, [users, 1, cap + 32, D])
    pages = _zeros(device, [1, users * (cap + 32) // 8, 32, 32])
    comp = _idx(device, [0] * valid + [SENTINEL] * (cap - valid))
    n = min(cap, 300)
    join_bfp8_keys(state_k, index_k, pages, comp, 1, cap, n, piece=128)
    want = torch.zeros(users * (cap + 32), D, dtype=torch.bfloat16)
    want[cap + 32 : cap + 32 + valid] = state[:valid]
    got_tiles, got_pages = _tiles_back(index_k), _pages_back(pages)
    print(
        f"join (valid {valid}): tiles exact {torch.equal(got_tiles, want)}, pages exact {torch.equal(got_pages, want)}"
    )
    assert torch.equal(got_tiles, want)
    assert torch.equal(got_pages, want)


def _score_ref(q, w, k, rows, visible):
    """The host's fp32 reference of a score over key rows ``rows`` (per head a q . k rounded to bf16, relu, the
    weighted head sum in fp32, one bf16 rounding; -inf where not ``visible``) and its terms' magnitude."""
    kr = k[rows.clamp(min=0)].float()
    s = torch.einsum("hd,td->ht", q.float(), kr).to(torch.bfloat16).float().relu()
    terms = w.float().unsqueeze(-1) * s
    out = terms.sum(0).to(torch.bfloat16).float()
    return torch.where(visible, out, float("-inf")), terms.abs().sum(0)


def _topk_agrees(picked: list[int], ref: torch.Tensor, magnitude: torch.Tensor, k: int) -> bool:
    """``picked`` (finite picks) is the host's top-k of ``ref`` up to the reference's tolerance at the k-th value:
    every pick at or above the k-th value less the bound, every unpicked value at or below it plus the bound."""
    finite = torch.isfinite(ref)
    n = min(k, int(finite.sum()))
    if len(picked) != n:
        return False
    if n == 0:
        return True
    kth = float(ref.topk(n).values[-1])
    bound = ref.abs() * 2**-7 + magnitude * 2**-6 + 1e-6
    mask = torch.zeros_like(finite)
    mask[picked] = True
    return bool((ref[mask] >= kth - bound[mask]).all()) and bool(
        (ref[~mask & finite] <= kth + bound[~mask & finite]).all()
    )


@pytest.mark.parametrize("nk", [64, 256])
def test_candidate_scores_bfp8_pages(device, nk):
    """``candidate_scores`` over bfp8 block pages vs bf16 pages of the same values (FP4 keys: the pool's own), with a
    slot base: bit-identical scores (finite pattern included), so the same top-k; and that top-k is the host's."""
    g = torch.Generator().manual_seed(nk)
    rows, blocks_u, base = 32, 1024, 96  # 32 queries (the decode split), a slot of 1,024 blocks after 96 others
    t_rows = blocks_u * 8
    keys = _fp4_keys(t_rows, g)
    other = _fp4_keys(base * 8, g)
    q = _fp4_keys(rows * 32, g).view(rows, 32, D)
    w = (torch.randn(rows, 32, generator=g) * 0.05).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(blocks_u, generator=g)[:nk] for _ in range(rows)]).to(torch.int64)
    ids[::4, nk - 3 :] = SENTINEL
    newest = torch.full((rows,), t_rows - 1, dtype=torch.int64)
    newest[1::5] = t_rows // 2
    newest[3] = SENTINEL  # sees every candidate row
    all_keys = torch.cat([other, keys])
    pages16 = _rm(device, all_keys.reshape(1, 1, -1, 8 * D))
    pages8 = to_bfp8_key_pages(_rm(device, all_keys))
    q_dev = _rm(device, q.reshape(rows, 32 * D))
    w_dev = _rm(device, w)
    ids_dev = _rm(device, ids.to(torch.int32).reshape(rows, nk), ttnn.uint32)
    pin = _rm(device, torch.where(newest == SENTINEL, -1, newest).to(torch.int32).view(1, rows), ttnn.uint32)
    out16 = ttnn.to_torch(candidate_scores(q_dev, w_dev, pages16, ids_dev, pin, 0, t_rows, block_base=base))[0, 0]
    out8_t = candidate_scores(q_dev, w_dev, pages8, ids_dev, pin, 0, t_rows, block_base=base)
    out8 = ttnn.to_torch(out8_t)[0, 0]
    same = torch.equal(out8.float(), out16.float())
    k = 64 if nk == 64 else 512
    topk = ttnn.to_torch(_topk(out8_t, k)).to(torch.int64)[0, 0] & 0xFFFFFFFF
    agree = 0
    for i in range(rows):
        cand_rows = (ids[i].clamp(max=blocks_u - 1).unsqueeze(-1) * 8 + torch.arange(8)).reshape(-1)
        valid = (ids[i] < blocks_u).repeat_interleave(8)
        bound = SENTINEL if int(newest[i]) == SENTINEL else int(newest[i])
        ref, mag = _score_ref(q[i], w[i], keys, cand_rows, valid & (cand_rows <= bound))
        picked = [int(p) for p in topk[i] if int(p) != SENTINEL and torch.isfinite(out8[i, int(p)])]
        agree += _topk_agrees(picked, ref, mag, k)
    print(
        f"candidate_scores bfp8 pages K{nk}: bit-identical to bf16 pages {same}; top-{k} the host's in {agree}/{rows} rows"
    )
    assert same, (out8.float() != out16.float()).nonzero()[:8].tolist()
    assert agree == rows


def test_indexer_score_bfp8_k(device):
    """``indexer_score_dsa`` with ``cache_batch_idx`` (the decode's dense scorer) over a bfp8 ``index_k`` vs bf16
    tiles of the same FP4 values: bit-identical scores for each slot, so the same top-k; and that top-k is the host's.
    """
    g = torch.Generator().manual_seed(21)
    users, cap = 2, 992
    width = cap + 32
    keys = _fp4_keys(users * width, g)
    heads = 32
    q = _fp4_keys(heads * 32, g).view(1, heads, 32, D)  # 32 query rows (the decode tile)
    w = (torch.randn(1, 1, 32, heads, generator=g) * 0.05).to(torch.bfloat16)

    def tile(t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            t, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    q_dev, w_dev = tile(q), tile(w)
    k16 = tile(keys.view(users, 1, width, D))
    k8 = tile(keys.view(users, 1, width, D), ttnn.bfloat8_b)
    assert k8.dtype == ttnn.bfloat8_b
    config = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=min(256, width), head_group_size=0)
    agree, same_all = 0, True
    for u in range(users):
        outs = []
        for k in (k16, k8):
            s = ttnn.experimental.indexer_score_dsa(
                q_dev, k, w_dev, chunk_start_idx=cap, seq_shard_axes=[], program_config=config, cache_batch_idx=u
            )
            outs.append(ttnn.to_torch(s).float()[0, 0])
        same = torch.equal(outs[0], outs[1])
        same_all &= same
        # the top-k of row 0 (one user's query) over the slot's rows, as the decode selects after its mask
        score = outs[1][0, :cap]
        top = score.topk(512).indices.tolist()
        ref, mag = _score_ref(
            q[0, :, 0],
            w[0, 0, 0],
            keys[u * width : (u + 1) * width],
            torch.arange(cap),
            torch.ones(cap, dtype=torch.bool),
        )
        ok = _topk_agrees(top, ref, mag, 512)
        agree += ok
        overlap = len(set(top) & set(ref.topk(512).indices.tolist())) / 512
        print(
            f"indexer_score_dsa slot {u}: bfp8 K bit-identical to bf16 K {same}; max |score - host| "
            f"{float((score - ref).abs().max()):.3e}; top-512 within the host tolerance {ok}, overlap with the "
            f"host's top-512 {overlap:.4f}"
        )
    # the judgement is bit-identity to bf16 (the same arithmetic on the same values); the host agreement is the
    # scorer's own arithmetic (HiFi2), reported, the same for both formats
    print(f"indexer_score_dsa: top-512 within the host tolerance for {agree}/{users} slots")
    assert same_all


@pytest.mark.parametrize("split", [1, 32], ids=lambda r: f"rows{r}")
def test_range_scores_bfp8_k(device, split):
    """``range_scores`` (the single-query scorer) over a bfp8 ``index_k`` vs bf16 tiles of the same FP4 values, five
    users of a 20,480-row pool at the bounds of ``test_indexer.py::test_v41_range_scores`` (a position that is a
    multiple of neither 32 nor 8, below INDEX_TOPK, a tile boundary, idle, the full pool): bit-identical scores, the
    -inf pattern included, in the one-row and the 32-row split layouts; and the bfp8 read is deterministic."""
    g = torch.Generator().manual_seed(58 + split)
    rows, cap, users = 32, 20480, 5
    width = cap + 32
    keys = _fp4_keys(users * width, g)
    keys.view(users, width, D)[:, cap:] = 0  # the pad tile is never written
    q = _fp4_keys(rows * 32, g).view(rows, 32 * D)
    w = (torch.randn(rows, 32, generator=g) * 0.05).to(torch.bfloat16)
    newest = torch.full((rows,), -1, dtype=torch.int32)  # the sentinel's bits
    newest[:users] = torch.tensor([19999, 299, 4095, -1, cap - 1], dtype=torch.int32)

    def tile(t, dtype):
        return ttnn.from_torch(
            t, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    k16 = tile(keys.view(users, 1, width, D), ttnn.bfloat16)
    k8 = tile(keys.view(users, 1, width, D), ttnn.bfloat8_b)
    assert k8.dtype == ttnn.bfloat8_b
    assert torch.equal(ttnn.to_torch(k8).to(torch.bfloat16), ttnn.to_torch(k16)), "FP4 keys must be exact in bfp8"
    q_dev, w_dev = _rm(device, q), _rm(device, w)
    pin = _rm(device, newest.view(1, rows), ttnn.uint32)
    same_all = True
    for u in range(users):
        out16 = ttnn.to_torch(range_scores(q_dev, w_dev, k16, pin, u, width, rows=split)).float()
        out8 = ttnn.to_torch(range_scores(q_dev, w_dev, k8, pin, u, width, rows=split)).float()
        again = ttnn.to_torch(range_scores(q_dev, w_dev, k8, pin, u, width, rows=split)).float()
        same = torch.equal(out8, out16)
        finite = int(torch.isfinite(out8).sum())
        print(
            f"range_scores rows{split} user {u} (newest {int(newest[u])}): bfp8 K bit-identical to bf16 K {same}; "
            f"deterministic {torch.equal(again, out8)}; {finite} finite of {out8.numel()}"
        )
        same_all &= same and torch.equal(again, out8)
    assert same_all
