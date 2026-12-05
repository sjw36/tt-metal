# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of ``V41_IXL=topk``:
``sq_topk`` (the two-stage top-512 over the grid) against ``topk_rows`` (itopk's one program, a row a core, with
the exact order) on the same one-row scores (``sq_scores``), a stage's (2, 4) submesh, the ratio-2 slot (133,152
keys), 4 users bounded at 32,770, 4,100, 1,028 and 65,540 keys, plus an idle user's sentinel pin. The reordered class:
it reports, per user, how many of the 512 picks are the same set, how many sit in the same place, whether any pick
lies past the user's bound, the sentinel pad rows; and both timed traced. Results in ``$V41_IXL_OUT`` and the log."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_ixl_sq import _fp4ish, _put
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41 import indexer_kernels as ik
from models.demos.deepseek_v3_d_p.tt.v41.ska_index import topk_rows

USERS = 4
SENT = 0xFFFFFFFF


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=128 * 1024 * 1024), indirect=True)
def test_ixl_topk(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    g = torch.Generator().manual_seed(414)
    width = 133152
    res = {}
    for case, bounds in (("live", [32770, 4100, 1028, 65540]), ("idle", [32770, 4100, 1028, None])):
        q = _put(sub, _fp4ish((1, 32, 32, 128), g, 0.25), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        k = _put(sub, _fp4ish((USERS, 1, width, 128), g, 0.125), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        w = _put(sub, (torch.randn(1, 1, 32, 32, generator=g) * 0.02).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        newest = torch.full((1, 1, 1, 32), -1, dtype=torch.int32)
        for u, b in enumerate(bounds):
            if b is not None:
                newest[0, 0, 0, u] = b - 1
        page = _put(sub, newest, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        q_rm = ik.q_rows(q, USERS)
        w_rm = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
        lengths = [ttnn.slice(page, [0, 0, 0, u], [1, 1, 1, u + 1]) for u in range(USERS)]
        sc = ik.sq_scores(q_rm, w_rm, k, page, USERS)
        ref = topk_rows([sc] * USERS, lengths, 512, 2)
        new = ik.sq_topk(q_rm, w_rm, k, page, USERS, 512, 32)
        chips = []
        for d in ttnn.get_device_tensors(new):
            chips.append(ttnn.to_torch(d)[0, 0].to(torch.int64) & 0xFFFFFFFF)
        a = ttnn.to_torch(ttnn.get_device_tensors(ref)[0])[0, 0].to(torch.int64) & 0xFFFFFFFF
        b = chips[0]
        res[f"{case}_chips_equal"] = [int(torch.equal(c, b)) for c in chips]
        res[f"{case}_pad_rows_sentinel"] = int((b[USERS:] == SENT).all())
        for u, bound in enumerate(bounds):
            sa, sb = set(a[u].tolist()), set(b[u].tolist())
            res[f"{case}_user{u}"] = {
                "bound": bound,
                "same_set": len(sa & sb),
                "same_place": int((a[u] == b[u]).sum()),
                "past_bound": int(((b[u] != SENT) & (b[u] >= (bound or 0))).sum()) if bound else None,
                "sentinels_new": int((b[u] == SENT).sum()),
                "sentinels_ref": int((a[u] == SENT).sum()),
            }
        if case == "live":

            def old():
                s = ik.sq_scores(q_rm, w_rm, k, page, USERS)
                t = topk_rows([s] * USERS, lengths, 512, 2)
                ttnn.deallocate(s)
                return t

            res["sq_plus_topk_rows_us"] = _trace_us(sub, old, 2, 10)
            res["sq_topk_us"] = _trace_us(sub, lambda: ik.sq_topk(q_rm, w_rm, k, page, USERS, 512, 32), 2, 10)
        for t in (sc, ref, new, k, q_rm, w_rm):
            ttnn.deallocate(t)
        logger.info(f"V41_IXL probe T {case}: " + json.dumps({x: y for x, y in res.items() if x.startswith(case)}))
    logger.info("V41_IXL_PROBE_T " + json.dumps(res))
    path = os.environ.get("V41_IXL_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
    assert all(res["live_chips_equal"]) and res["live_pad_rows_sentinel"], res
    assert all(res[f"live_user{u}"]["past_bound"] == 0 for u in range(USERS)), res
