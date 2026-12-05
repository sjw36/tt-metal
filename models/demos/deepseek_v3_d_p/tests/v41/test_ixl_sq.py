# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of ``V41_IXL=sq``:
``sq_scores`` (each user's own query alone, its heads as the Q tile's rows) against ``score_rr``'s row u, the decode's
dense score, on a stage's (2, 4) submesh at the ratio-2 slot (133,152 keys) and 4 users of different bounds (64K's
32,770 keys among them), and the bounded top-512 (``topk_rows``) of both. Not bit-identical by design (the
regrouped-sums class): it reports, per user, the score words that differ, the PCC and the largest difference over the
bound, and the top-512 sets' overlap; and both timed traced. Results in ``$V41_IXL_OUT`` and the log."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41 import indexer_kernels as ik
from models.demos.deepseek_v3_d_p.tt.v41.ska_index import score_rr, topk_rows

USERS = 4


def _put(sub, t, dtype, layout):
    return ttnn.from_torch(t, device=sub, dtype=dtype, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(sub))


def _fp4ish(shape, g, scale):
    """Values with 2 significant bits times a power of two (the QDQ'd query and keys' kind)."""
    m = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])[torch.randint(0, 8, shape, generator=g)]
    sign = torch.where(torch.rand(shape, generator=g) < 0.5, -1.0, 1.0)
    return (m * sign * scale).to(torch.bfloat16)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=128 * 1024 * 1024), indirect=True)
def test_ixl_sq(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    g = torch.Generator().manual_seed(412)
    width = 133152
    bounds = [32770, 4100, 1028, 65540]
    q_t = _fp4ish((1, 32, 32, 128), g, 0.25)
    k_t = _fp4ish((USERS, 1, width, 128), g, 0.125)
    w_t = (torch.randn(1, 1, 32, 32, generator=g) * 0.02).to(torch.bfloat16)
    q = _put(sub, q_t, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    k = _put(sub, k_t, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    w = _put(sub, w_t, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    newest = torch.full((1, 1, 1, 32), -1, dtype=torch.int32)
    newest[0, 0, 0, :USERS] = torch.tensor([b - 1 for b in bounds], dtype=torch.int32)
    page = _put(sub, newest, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    q_rm = ik.q_rows(q, USERS)
    w_rm = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
    sq = ik.sq_scores(q_rm, w_rm, k, page, USERS)
    sq_h = ttnn.to_torch(ttnn.get_device_tensors(sq)[0])[0, 0].float()
    lengths = [ttnn.slice(page, [0, 0, 0, u], [1, 1, 1, u + 1]) for u in range(USERS)]
    res = {"bounds": bounds}
    fulls = []
    for u in range(USERS):
        f = score_rr(q, k, w, width - 32, u, lengths[u], 1, 256)
        fulls.append(f)
        ref = ttnn.to_torch(ttnn.get_device_tensors(f)[0])[0, 0, u].float()[: bounds[u]]
        new = sq_h[u, : bounds[u]]
        diff = (ref != new).sum().item()
        pcc = torch.corrcoef(torch.stack([ref.double(), new.double()]))[0, 1].item()
        res[f"user{u}"] = {"words_differing": int(diff), "of": bounds[u], "pcc": round(pcc, 7),
                           "max_abs": float((ref - new).abs().max()), "ref_max_abs": float(ref.abs().max())}
    # chips agree (the program runs on every chip)
    res["chips_equal"] = [int(torch.equal(ttnn.to_torch(d)[0, 0].float()[:, :1028], sq_h[:, :1028]))
                          for d in ttnn.get_device_tensors(sq)]
    t_ref = topk_rows(fulls, lengths, 512, 2)
    t_new = topk_rows([sq] * USERS, lengths, 512, 2)
    a = ttnn.to_torch(ttnn.get_device_tensors(t_ref)[0])[0, 0].to(torch.int64) & 0xFFFFFFFF
    b = ttnn.to_torch(ttnn.get_device_tensors(t_new)[0])[0, 0].to(torch.int64) & 0xFFFFFFFF
    for u in range(USERS):
        sa, sb = set(a[u].tolist()), set(b[u].tolist())
        res[f"user{u}"]["top512_same_set"] = len(sa & sb)
        res[f"user{u}"]["top512_same_order"] = int((a[u] == b[u]).sum())

    def old():
        outs = [score_rr(q, k, w, width - 32, u, lengths[u], 1, 256) for u in range(USERS)]
        for o in outs[1:]:
            ttnn.deallocate(o)
        return outs[0]

    def new():
        qr = ik.q_rows(q, USERS)
        wr = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
        out = ik.sq_scores(qr, wr, k, page, USERS)
        ttnn.deallocate(qr)
        ttnn.deallocate(wr)
        return out

    res["old_4_scores_us"] = _trace_us(sub, old, 2, 10)
    res["sq_us"] = _trace_us(sub, new, 2, 10)
    logger.info("V41_IXL_PROBE_SQ " + json.dumps(res))
    path = os.environ.get("V41_IXL_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
    assert all(res["chips_equal"]), res
    assert all(res[f"user{u}"]["pcc"] > 0.999 for u in range(USERS)), res
