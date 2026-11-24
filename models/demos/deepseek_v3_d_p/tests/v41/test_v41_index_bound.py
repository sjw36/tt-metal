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
