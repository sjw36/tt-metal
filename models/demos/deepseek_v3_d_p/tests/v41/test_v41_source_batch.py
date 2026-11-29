# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""V41_DECODE_SOURCE_BATCH=users: the
candidate source's selection for the tile's users in one chain (``batch_decode.select_source_users``) must return,
for every user u, exactly the per-user call's row u: the top-k (indices in order) and the published candidate blocks.

The per-user call is ``TtV41BatchDecoder._index``'s for the candidate source past CANDIDATE_TOPK_BLOCKS blocks a slot:
user u's 32-row score (every tile row against u's keys), Tilize, the step's additive mask, Untilize, then
``TtV41Indexer.select`` with the tile's per-row pins (``DecodePins``) and ``seg_bound`` (V41_DECODE_INDEX_BOUND=all),
row u kept. Here the scores are built on the host at the served pool's ratio-1 width (266,272 columns; and the
450,560 pool's 450,592, whose rows a row-major ttnn.pad cannot hold in L1), for 4 and for 16 users, with ties
(values quantized to a few levels), negative zeros, and finite garbage past each user's visible count (the columns
the bounded scorer does not write), each user's 31 other rows different garbage; the mask and the pins as the step
builds them (-inf at and past each row's visible count; newest = visible - 1, the sentinel for an idle row)."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tt.v41.batch_decode import select_source_users
from models.demos.deepseek_v3_d_p.tt.v41.decode import ROWS
from models.demos.deepseek_v3_d_p.tt.v41.indexer import DecodePins, TtV41Indexer

WIDTH = 266240 + 32  # the served pool's source-20 slot plus its pad tile
WIDTH_450 = 450560 + 32  # the 450,560 pool's
SENTINEL = 0xFFFFFFFF
# case -> (score width, every user's visible count): 4 users a rank as the served 8-row step, 16 as the harness's 32
CASES = {
    "1k": (WIDTH, [1028, 1029, 700, 1500]),
    "16k": (WIDTH, [16388, 16389, 16000, 17000]),
    "64k": (WIDTH, [65539, 65540, 60000, 65536]),
    "long": (WIDTH, [200000, 199999, 150000, 266000]),
    "mixed": (WIDTH, [1028, 65539, 16388, 266240]),
    "16users": (WIDTH, [1028 + 997 * i for i in range(15)] + [266240]),
    "450k-16users": (WIDTH_450, [1028 + 30011 * i for i in range(15)] + [450560]),
}


def _indexer(device):
    ind = object.__new__(TtV41Indexer)  # the selection reads only the config (no weights, no collectives)
    ind.mesh_device, ind.config, ind.layer = device, C, C.CANDIDATE_SOURCE_LAYER
    ind.is_candidate_source, ind.uses_candidates, ind.ratio, ind._split_consts = True, False, 1, {}
    return ind


def _score(u: int, visible: int, seed: int, levels: int, width: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 * seed + u)
    s = torch.randint(0, levels, (1, 1, ROWS, width), generator=g).float() / levels - 0.25
    s = torch.where(s == 0, torch.tensor(-0.0), s)  # negative zeros where the level is zero
    stale = torch.randn((1, 1, 1, width), generator=g) * 50  # the unwritten columns: finite garbage
    cols = torch.arange(width).view(1, 1, 1, -1)
    row_u = torch.where(cols >= visible, stale, s[:, :, u : u + 1])
    s[:, :, u : u + 1] = row_u
    return s.to(torch.bfloat16)


def _u32(t) -> torch.Tensor:
    return ttnn.to_torch(t).to(torch.int64) & SENTINEL


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("seed,levels", [(0, 8), (1, 4096)])
@pytest.mark.parametrize("seg_bound", [True, False])
def test_v41_source_batch_matches_per_user(device, case, seed, levels, seg_bound):
    width, vis_users = CASES[case]
    users = len(vis_users)
    visible = vis_users + [0] * (ROWS - users)
    ind = _indexer(device)
    cols = torch.arange(width).view(1, 1, 1, -1)
    mask = torch.where(cols >= torch.tensor(visible).view(1, 1, ROWS, 1), float("-inf"), 0.0).to(torch.bfloat16)
    mask = ttnn.from_torch(mask, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    newest = torch.tensor([v - 1 if v else -1 for v in visible], dtype=torch.int32).view(1, 1, 1, ROWS)
    page = ttnn.from_torch(
        newest, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    pins = DecodePins(page)
    host = [_score(u, vis_users[u], seed, levels, width) for u in range(users)]

    def dev(s):
        return ttnn.from_torch(
            s, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    # the per-user calls, as _index makes them
    ref_topk, ref_ids = [], []
    for u in range(users):
        masked = ttnn.to_layout(ttnn.add(ttnn.to_layout(dev(host[u]), ttnn.TILE_LAYOUT), mask), ttnn.ROW_MAJOR_LAYOUT)
        topk, blocks = ind.select(masked, pins, 0, C.INDEX_TOPK, None, seg_bound=seg_bound)
        assert blocks.ids is not None
        ref_topk.append(_u32(topk)[0, 0, u].clone())
        ref_ids.append(_u32(blocks.ids)[0, 0, u].clone())
    # one chain for the users
    topk, blocks = select_source_users(ind, [dev(h) for h in host], mask, pins, C.INDEX_TOPK, seg_bound)
    got_topk, got_ids = _u32(topk), _u32(blocks.ids)
    assert tuple(got_topk.shape) == (1, 1, ROWS, C.INDEX_TOPK), tuple(got_topk.shape)
    assert tuple(got_ids.shape) == (1, 1, ROWS, C.CANDIDATE_TOPK_BLOCKS), tuple(got_ids.shape)
    for u in range(users):
        assert torch.equal(got_topk[0, 0, u], ref_topk[u]), (case, seed, u, "top-k")
        assert torch.equal(got_ids[0, 0, u], ref_ids[u]), (case, seed, u, "published ids")
        valid = int((ref_topk[u] != SENTINEL).sum())
        blocks_valid = int((ref_ids[u] != SENTINEL).sum())
        print(
            f"{case} seed {seed} levels {levels} seg_bound {seg_bound} user {u}: visible {vis_users[u]}, "
            f"{valid} picks, {blocks_valid} blocks: bit-identical"
        )
