# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""V41_DECODE_INDEX_BOUND=topk:
the decode's dense index top-k bounded to a user's visible prefix by a
length read on device must return, for that user's row, exactly the full-width top-k of the masked score.

The decode scores all 32 tile rows against user u's keys, adds the per-row mask (-inf at and past each row's visible
count) and keeps row u of the top-k (``TtV41BatchDecoder._index``); the bound is the newest page's word u plus one.
Here the masked score is built on the host with ties (scores quantized to a few values), the newest page as the step
stages it (``[1, 1, 1, 32]`` uint32 row-major) and sliced as ``_index`` slices it, and both selections run through the
model's ``indexer._topk``. Every row whose visible count is at most the bound's must match bit for bit (row u
included); widths are the 5,120 pool's ratio-2 slot (2,592), the 266,240 pool's ratio-2 (133,152) and ratio-1
(266,272) slots."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.indexer import _topk

K = 512
ROWS = 32


def _score(width: int, visible: list[int], seed: int, levels: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, levels, (1, 1, ROWS, width), generator=g).float() / levels - 0.5
    cols = torch.arange(width).view(1, 1, 1, -1)
    vis = torch.tensor(visible).view(1, 1, ROWS, 1)
    s = torch.where(cols >= vis, torch.tensor(float("-inf")), s)
    return s.to(torch.bfloat16)


def _visible(width: int, seed: int) -> list[int]:
    g = torch.Generator().manual_seed(seed + 1)
    fixed = [1, 2, 31, 32, 33, 255, 511, 512, 513, 1000, 1024, 2049, 4097, width - 32, width - 33, width - 1]
    fixed = [v for v in fixed if 0 < v <= width - 32]
    rand = torch.randint(1, width - 31, (ROWS - len(fixed),), generator=g).tolist()
    return (fixed + rand)[:ROWS]


@pytest.mark.parametrize("width", [2592, 133152, 266272])
@pytest.mark.parametrize("seed,levels", [(0, 7), (1, 64), (2, 4096)])
def test_v41_index_bound_topk_matches_full_width(device, width, seed, levels):
    visible = _visible(width, seed)
    score = _score(width, visible, seed, levels)
    tt_score = ttnn.from_torch(score, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    full = ttnn.to_torch(_topk(tt_score, K)).to(torch.int64) & 0xFFFFFFFF
    newest = torch.tensor(visible, dtype=torch.int32).view(1, 1, 1, ROWS) - 1
    page = ttnn.from_torch(
        newest, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    checked = 0
    for u in range(ROWS):
        length = ttnn.slice(page, [0, 0, 0, u], [1, 1, 1, u + 1])
        bounded = ttnn.to_torch(_topk(tt_score, K, length)).to(torch.int64) & 0xFFFFFFFF
        rows = [r for r in range(ROWS) if visible[r] <= visible[u]]
        for r in rows:
            assert torch.equal(bounded[0, 0, r], full[0, 0, r]), (width, seed, u, r, visible[u], visible[r])
            checked += 1
        # the lanes past a short row's prefix are the sentinel in both
        if visible[u] < K:
            assert bool((bounded[0, 0, u, visible[u] :] == 0xFFFFFFFF).all()), (width, u, visible[u])
    assert checked >= ROWS


def test_v41_index_bound_sentinel_newest_scans_full_width(device):
    """An idle row's newest is the sentinel: the kernel's bound check fails and the full width is scanned."""
    width = 2592
    visible = _visible(width, 3)
    score = _score(width, visible, 3, 64)
    tt_score = ttnn.from_torch(score, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    full = ttnn.to_torch(_topk(tt_score, K)).to(torch.int64) & 0xFFFFFFFF
    page = ttnn.from_torch(
        torch.full((1, 1, 1, 1), -1, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    bounded = ttnn.to_torch(_topk(tt_score, K, page)).to(torch.int64) & 0xFFFFFFFF
    assert torch.equal(bounded, full)


@pytest.mark.parametrize("order", [1, 2, 4, 6, 10, 18, 34, 66])
@pytest.mark.parametrize("width", [2592, 8352, 33280, 133152, 225312, 266272])
@pytest.mark.parametrize("seed,levels", [(0, 7), (1, 64), (2, 4096)])
def test_v41_index_bound_ordered_topk_is_the_full_width(device, width, seed, levels, order):
    """The exact order (``tail_order`` 1 and 2): the bounded top-k equals the full-width top-k of the masked score bit
    for bit, indices in order, on every row whose visible count is at most the bound's (row u included), at widths of
    one chunk group (2,592, 8,352) and of the Classic body (33,280 and up), ties at three score granularities, visible
    counts below and above k, short and long."""
    visible = _visible(width, seed)
    score = _score(width, visible, seed, levels)
    tt_score = ttnn.from_torch(score, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    full = ttnn.to_torch(_topk(tt_score, K)).to(torch.int64) & 0xFFFFFFFF
    newest = torch.tensor(visible, dtype=torch.int32).view(1, 1, 1, ROWS) - 1
    page = ttnn.from_torch(
        newest, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    checked = 0
    for u in range(ROWS):
        length = ttnn.slice(page, [0, 0, 0, u], [1, 1, 1, u + 1])
        bounded = ttnn.to_torch(_topk(tt_score, K, length, order)).to(torch.int64) & 0xFFFFFFFF
        for r in range(ROWS):
            if visible[r] <= visible[u]:
                assert torch.equal(bounded[0, 0, r], full[0, 0, r]), (width, seed, order, u, r, visible[u], visible[r])
                checked += 1
    assert checked >= ROWS


def _bf16_bits(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).contiguous().view(torch.int16)


@pytest.mark.parametrize("cap", [2560, 133120])
@pytest.mark.parametrize("seed", [0, 1])
def test_v41_index_bound_score_matches_full_width(device, cap, seed):
    """V41_DECODE_INDEX_BOUND=score (A2): ``indexer_score_dsa`` with ``kv_len_tensor`` (the newest page, offset 1)
    writes the same bits as the full-width score in every column below the derived bound (ceil32 of the visible
    count), for each user slot of the decode's dense call (``cache_batch_idx=u``, ``chunk_start_idx=cap``); a sentinel
    newest scores the full width. The columns past the bound are not written and are not compared."""
    users, heads, dim = 4, 16, 128
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, heads, ROWS, dim, generator=g)
    k = torch.randn(users, 1, cap + 32, dim, generator=g)
    w = torch.randn(1, 1, ROWS, heads, generator=g)
    tq, tk, tw = (ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (q, k, w))
    config = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=min(256, cap + 32), head_group_size=0)
    common = dict(chunk_start_idx=cap, seq_shard_axes=[], program_config=config)

    def page(newest: int):
        return ttnn.from_torch(
            torch.tensor([[[[newest]]]], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    visible = [v for v in (1, 31, 32, 33, 511, 513, 2049, 4097, cap - 1, cap) if v <= cap]
    for u in range(users):
        full = ttnn.to_torch(ttnn.experimental.indexer_score_dsa(tq, tk, tw, cache_batch_idx=u, **common))
        for v in visible:
            bounded = ttnn.to_torch(
                ttnn.experimental.indexer_score_dsa(
                    tq, tk, tw, cache_batch_idx=u, kv_len_tensor=page(v - 1), kv_len_offset=1, **common
                )
            )
            n = -(-v // 32) * 32
            assert torch.equal(_bf16_bits(bounded[..., :n]), _bf16_bits(full[..., :n])), (cap, seed, u, v)
        sentinel = ttnn.to_torch(
            ttnn.experimental.indexer_score_dsa(
                tq, tk, tw, cache_batch_idx=u, kv_len_tensor=page(-1), kv_len_offset=1, **common
            )
        )
        assert torch.equal(_bf16_bits(sentinel), _bf16_bits(full)), (cap, seed, u, "sentinel")
