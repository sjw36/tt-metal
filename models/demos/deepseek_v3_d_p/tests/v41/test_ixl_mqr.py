# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of ``V41_IXL=idmap,cand,row``:
each new program against the chain it replaces, word for word on every chip of a stage's (2, 4)
submesh, on random data at the decode's shapes, and both timed traced (``_trace_us``):

* M ``id_map`` against indexer.py's rank -> id chain (tilize, shift, minimum, untilize, gather, tilize, multiply,
  add, and, keep-sentinel, untilize) at the three decode sites (shift 2, 2,048 picks of a 2,048 table; shift 3, 512
  picks of a 516 table; shift 3, 512 picks of a 2,048 table), positions with the sentinel and past the table, tables
  with the sentinel; and with 32 output rows (the pad rows the sentinel);
* Q ``q_rows`` against ``decode_query``'s rows, and ``select_users_rows`` (q_rows, candidate_scores_users, the
  top-k of the users' rows, id_map) against ``select_users_in_blocks`` + the pad rows, 4 users, 32 rows a user, 2,048
  published blocks a user (sentinel tails), bf16 block pages, a pin each (one the sentinel);
* R ``score_rr`` with ``row`` against row u of the full 32-row call, over the bound's columns, 4 users of keys
  [4, 1, 266,272, 128], bound 65,539.

Results in ``$V41_IXL_OUT`` (JSON) and the log."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41 import indexer_kernels as ik
from models.demos.deepseek_v3_d_p.tt.v41.indexer import (
    SENTINEL,
    TtV41Indexer,
    _gather_cols,
    _keep_sentinel,
    _min,
)
from models.demos.deepseek_v3_d_p.tt.v41.ska_index import score_rr

USERS = 4


def _put(sub, t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(
        t, device=sub, dtype=dtype, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(sub),
    )


def _u32(sub, t):
    return _put(sub, (t & 0xFFFFFFFF).to(torch.int64).to(torch.int32), ttnn.uint32)


def _words(a, b, rows=None, cols=None):
    out = []
    for da, db in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
        ta, tb = ttnn.to_torch(da), ttnn.to_torch(db)
        if rows is not None:
            ta, tb = ta[..., :rows, :], tb[..., :rows, :]
        if cols is not None:
            ta, tb = ta[..., :cols], tb[..., :cols]
        ta, tb = ta.contiguous().view(-1), tb.contiguous().view(-1)
        if ta.dtype == torch.bfloat16:
            ta, tb = ta.view(torch.int16), tb.view(torch.int16)
        out.append(int((ta != tb).sum()))
    return out


def _chain(pos, table, shift):
    """indexer.py's map (candidates' tail and _topk_in_rows' tail), as they run it."""
    pos_t = ttnn.to_layout(pos, ttnn.TILE_LAYOUT)
    rank = _min(ttnn.bitwise_right_shift(pos_t, shift), table.shape[3] - 1)
    c = ttnn.to_layout(_gather_cols(table, ttnn.to_layout(rank, ttnn.ROW_MAJOR_LAYOUT)), ttnn.TILE_LAYOUT)
    ids = ttnn.add(ttnn.multiply(c, 1 << shift), ttnn.bitwise_and(pos_t, (1 << shift) - 1))
    return ttnn.to_layout(_keep_sentinel(ids, pos_t), ttnn.ROW_MAJOR_LAYOUT)


class _Ix(TtV41Indexer):
    """A TtV41Indexer with only the attributes the two batched selections read (no weights)."""

    def __init__(self, sub):
        self.mesh_device, self.config, self.ratio, self.uses_candidates, self._split_consts = sub, C, 1, True, {}


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=128 * 1024 * 1024), indirect=True)
def test_ixl_mqr(mesh_device, device_params):
    assert not ik.IXL, f"run the probe with V41_IXL unset ({sorted(ik.IXL)})"
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    g = torch.Generator().manual_seed(410)
    res, ok = {}, True

    # ---- M ----
    for name, shift, n, length in (("sb", 2, 2048, 2048), ("blk516", 3, 512, 516), ("cand", 3, 512, 2048)):
        span = length << shift
        pos = torch.randint(0, span, (USERS, n), generator=g)
        pos[:, -5:] = SENTINEL
        pos[:, :3] = span + torch.arange(3)  # past the table: the rank is capped
        pos[2, 100:400] = SENTINEL
        table = torch.randint(0, 1 << 20, (USERS, length), generator=g)
        table[:, -7:] = SENTINEL
        table[3, :50] = SENTINEL  # sentinel ids that valid positions hit
        pos[3, 3:20] = torch.arange(17) << shift
        p_d, t_d = _u32(sub, pos.view(1, 1, USERS, n)), _u32(sub, table.view(1, 1, USERS, length))
        ref = _chain(p_d, t_d, shift)
        new = ik.id_map(p_d, t_d, shift)
        new32 = ik.id_map(p_d, t_d, shift, rows_out=32)
        w = _words(new, ref)
        w32 = _words(new32, ref, rows=USERS)
        pad = [int((ttnn.to_torch(d)[..., USERS:, :].to(torch.int64) & 0xFFFFFFFF != SENTINEL).sum()) for d in ttnn.get_device_tensors(new32)]
        res[f"M_{name}"] = {"words": w, "words_rows32": w32, "pad_not_sentinel": pad}
        ok &= sum(w) == 0 and sum(w32) == 0 and sum(pad) == 0
        res[f"M_{name}_chain_us"] = _trace_us(sub, lambda: _chain(p_d, t_d, shift), 8, 10)
        res[f"M_{name}_idmap_us"] = _trace_us(sub, lambda: ik.id_map(p_d, t_d, shift), 8, 10)
        logger.info(f"V41_IXL probe M {name}: {res[f'M_{name}']}; chain {res[f'M_{name}_chain_us']} idmap {res[f'M_{name}_idmap_us']}")

    # ---- Q ----
    slot = 32768  # rows of a user's slot (a multiple of 8): 4,096 blocks a user
    nblk = slot // 8
    q = _put(sub, (torch.randn(1, 32, 32, 128, generator=g) * 0.5).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    w_t = _put(sub, torch.randn(1, 1, 32, 32, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    blocks = _put(sub, torch.randn(1, 1, USERS * nblk, 8 * 128, generator=g).to(torch.bfloat16), ttnn.bfloat16)
    ids = torch.randint(0, nblk, (USERS, C.CANDIDATE_TOPK_BLOCKS), generator=g)
    ids[1, 1500:] = SENTINEL
    ids[3, 200:] = SENTINEL
    ids_d = _u32(sub, ids.view(1, 1, USERS, -1))
    newest = torch.full((32,), SENTINEL, dtype=torch.int64)
    newest[:USERS] = torch.tensor([slot - 33, 20000, 1027, SENTINEL])
    newest_d = _u32(sub, newest.view(1, 1, 1, 32))
    ix = _Ix(sub)
    q_rm, w_rm = TtV41Indexer.decode_query(ix, q, w_t)
    qr = ik.q_rows(q, USERS)
    res["Q_qrows_words"] = _words(qr, q_rm, rows=USERS)
    ok &= sum(res["Q_qrows_words"]) == 0
    pad_topk = _put(sub, torch.full((1, 1, 32 - USERS, C.INDEX_TOPK), -1, dtype=torch.int32), ttnn.uint32)

    def old():
        picks = TtV41Indexer.select_users_in_blocks(
            ix, q_rm, w_rm, blocks, newest_d, [ids_d] * USERS, USERS, slot - 32, slot, C.INDEX_TOPK
        )
        return ttnn.concat(picks + [pad_topk], dim=2)

    def new():
        return TtV41Indexer.select_users_rows(ix, q, w_t, blocks, newest_d, ids_d, USERS, slot, C.INDEX_TOPK, 32)

    a, b = old(), new()
    res["Q_select_words"] = _words(b, a)
    res["Q_select_rerun_words"] = _words(b, new())
    ok &= sum(res["Q_select_words"]) == 0 and sum(res["Q_select_rerun_words"]) == 0

    def old_with_query():
        qm, wm = TtV41Indexer.decode_query(ix, q, w_t)
        return TtV41Indexer.select_users_in_blocks(
            ix, qm, wm, blocks, newest_d, [ids_d] * USERS, USERS, slot - 32, slot, C.INDEX_TOPK
        )[0]

    res["Q_old_us"] = _trace_us(sub, old_with_query, 4, 10)
    res["Q_new_us"] = _trace_us(sub, new, 4, 10)
    logger.info(f"V41_IXL probe Q: q_rows {res['Q_qrows_words']} select {res['Q_select_words']} rerun {res['Q_select_rerun_words']}; old {res['Q_old_us']} new {res['Q_new_us']}")

    # ---- R ----
    width, bound = 266272, 65539
    blk = _put(sub, torch.randn(1, 1, 8192, 128, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    k = ttnn.repeat(blk, ttnn.Shape([USERS, 1, width // 8192 + 1, 1]))
    k = ttnn.slice(k, [0, 0, 0, 0], [USERS, 1, width, 128])
    ttnn.deallocate(blk)
    qs = _put(sub, torch.randn(1, 32, 32, 128, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    ws = _put(sub, torch.randn(1, 1, 32, 32, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    page = _u32(sub, torch.tensor([bound - 1] * 32, dtype=torch.int64).view(1, 1, 1, 32))
    cols = -(-bound // 32) * 32
    shared = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, USERS, width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, sub, ttnn.DRAM_MEMORY_CONFIG
    )
    rw = []
    for u in range(USERS):
        length = ttnn.slice(page, [0, 0, 0, u], [1, 1, 1, u + 1])
        full = score_rr(qs, k, ws, width - 32, u, length, 1, 256)
        score_rr(qs, k, ws, width - 32, u, length, 1, 256, out=shared, row=u)
        ru = ttnn.slice(full, [0, 0, u, 0], [1, 1, u + 1, width])
        su = ttnn.slice(shared, [0, 0, u, 0], [1, 1, u + 1, width])
        rw.append(_words(su, ru, cols=cols))
        for t in (full, ru, su):
            ttnn.deallocate(t)
    res["R_words"] = rw
    ok &= sum(sum(x) for x in rw) == 0
    length1 = ttnn.slice(page, [0, 0, 0, 1], [1, 1, 1, 2])
    res["R_full_us"] = _trace_us(sub, lambda: score_rr(qs, k, ws, width - 32, 1, length1, 1, 256), 4, 10)

    def row1():
        score_rr(qs, k, ws, width - 32, 1, length1, 1, 256, out=shared, row=1)
        return ttnn.slice(page, [0, 0, 0, 0], [1, 1, 1, 1])  # something to deallocate

    res["R_row_us"] = _trace_us(sub, row1, 4, 10)
    logger.info(f"V41_IXL probe R: words {rw}; full {res['R_full_us']} row {res['R_row_us']}")

    logger.info("V41_IXL_PROBE " + json.dumps(res))
    path = os.environ.get("V41_IXL_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
    assert ok, res
