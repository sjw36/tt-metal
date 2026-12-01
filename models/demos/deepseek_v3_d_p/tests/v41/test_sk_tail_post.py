# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Probe of ``SkMoeTail`` with the FFN site's ``hc_post`` as its epilogue (tt/v41/sk_moe.py ``post=``)
on a stage's (2, 4) submesh: the new streams against ``fused_hc_post`` on the
program's own ``y``, word for word; ``y`` against the program without the epilogue; traced replays against eager;
the traced time a call of the tail alone, the tail then ``fused_hc_post``, and the tail with the epilogue."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.mhc import fused_hc_post
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SkMoeTail


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_tail_post(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    TT, K, H, EV, real = 64, 6, 5120, 480, 16
    W = 4 * H // tp
    sk = SkMoeTail(sub, tp, H)
    result = {"mesh": [sp, tp], "workers": sk.NW, "tpc": sk.TPC}

    def put(t, dtype, layout):
        return ttnn.from_torch(
            t,
            device=sub,
            dtype=dtype,
            layout=layout,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, 1)),
        )

    def inputs(seed):
        g = torch.Generator().manual_seed(seed)
        comb = torch.randn(sp, tp, TT, K, H, generator=g).bfloat16()
        sc = torch.rand(sp, tp * TT, K, generator=g).bfloat16()
        ix = torch.randint(0, EV, (sp, tp * TT, K), generator=g)
        ix.view(sp, tp, TT, K)[:, :, real:] = EV
        tab = torch.where(
            torch.rand(sp, tp, EV + 1, generator=g) < 0.25, torch.randint(0, 96, (sp, tp, EV + 1), generator=g), -1
        )
        tab[..., EV] = -1
        sh = torch.randn(sp, tp * TT, H, generator=g).bfloat16()
        dev = (
            put(comb, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            put(sc, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            put(ix.to(torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT),
            put(tab.view(sp, tp, EV + 1).to(torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            put(sh, ttnn.bfloat16, ttnn.TILE_LAYOUT),
        )
        post = (
            put(torch.randn(sp, tp, 32, W, generator=g), ttnn.float32, ttnn.TILE_LAYOUT),
            put(torch.rand(sp, tp, 32, 4, generator=g) * 2, ttnn.float32, ttnn.TILE_LAYOUT),
            put(torch.rand(sp, tp, 32, 16, generator=g), ttnn.float32, ttnn.TILE_LAYOUT),
        )
        return dev, post

    def chips(t):
        return [ttnn.to_torch(d).float().reshape(32, -1) for d in ttnn.get_device_tensors(t)]

    def differ(a, b):
        return sum(int((x != y).sum()) for x, y in zip(chips(a), chips(b)))

    result["trials"] = []
    for trial in range(3):
        dev, post = inputs(trial)
        y, st = sk(*dev, post=post)
        y0 = sk(*dev)
        ref = fused_hc_post(y, *post, 4)
        entry = {
            "trial": trial,
            "streams_words_differ": differ(st, ref),
            "y_words_differ_from_plain_tail": differ(y, y0),
            "streams_max_abs": max(float(a.abs().max()) for a in chips(ref)),
        }
        result["trials"].append(entry)
        logger.info(f"V41_SK_TRIAL {json.dumps(entry)}")
        for t in (y, st, y0, ref) + dev + post:
            ttnn.deallocate(t)

    calls = int(os.environ.get("V41_SK_CALLS", 10))
    sets = [inputs(100 + i) for i in range(calls)]
    eager = [chips(sk(*d, post=p)[1]) for d, p in sets]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    outs = [sk(*d, post=p)[1] for d, p in sets]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = 0
    for rep in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for i, o in enumerate(outs):
            bad += sum(int((a != b).sum()) for a, b in zip(chips(o), eager[i]))
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager_words_differ"] = bad
    logger.info(f"V41_SK_TRACED {bad}")
    d, p = sets[0]
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    for rep in range(2):
        result[f"tail_us_{rep}"] = _trace_us(sub, lambda: sk(*d), calls, replays)
        result[f"tail_then_hc_post_us_{rep}"] = _trace_us(sub, lambda: fused_hc_post(sk(*d), *p, 4), calls, replays)
        result[f"tail_post_us_{rep}"] = _trace_us(sub, lambda: sk(*d, post=p)[1], calls, replays)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    for entry in result["trials"]:
        assert entry["streams_words_differ"] == 0 and entry["y_words_differ_from_plain_tail"] == 0, entry
    assert bad == 0, bad
