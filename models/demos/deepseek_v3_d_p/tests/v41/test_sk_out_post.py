# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Probe of ``SkOut`` with the attention site's ``hc_post`` as its epilogue (tt/v41/sk_attn.py ``post=``)
on a stage's (2, 4) submesh, in the model's form (column-sharded weights, the
defaults of ``sk_out_for``): the new streams against ``fused_hc_post`` on the program's own ``y``, word for word;
``y`` against the program without the epilogue; traced replays against eager; the traced time a call of SkOut
alone, SkOut then ``fused_hc_post``, and SkOut with the epilogue."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.mhc import fused_hc_post
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkOut, _column_copy

GROUPS, IN_PER_GROUP, RANK, HIDDEN = 8, 4096, 1024, 5120


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_out_post(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rows, tp = tuple(sub.shape)
    torch.manual_seed(309)
    W = 4 * HIDDEN // tp
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))
    wo_a = ttnn.from_torch(
        torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5,
        device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1),
    )
    wo_b = ttnn.from_torch(
        torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5,
        device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2),
    )
    sk = SkOut(_column_copy(wo_a, sub), _column_copy(wo_b, sub), sub, tp=tp)
    result = {"submesh": [rows, tp]}

    def put(t):
        return ttnn.from_torch(
            t, device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(0, 1)),
        )

    def inputs(seed):
        g = torch.Generator().manual_seed(seed)
        o = ttnn.from_torch(
            torch.randn(1, GROUPS, 32, IN_PER_GROUP, generator=g).to(torch.bfloat16),
            device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        post = (
            put(torch.randn(rows, tp, 32, W, generator=g)),
            put(torch.rand(rows, tp, 32, 4, generator=g) * 2),
            put(torch.rand(rows, tp, 32, 16, generator=g)),
        )
        return o, post

    def chips(t):
        return [ttnn.to_torch(d).float().reshape(32, -1) for d in ttnn.get_device_tensors(t)]

    def differ(a, b):
        return sum(int((x != y).sum()) for x, y in zip(chips(a), chips(b)))

    result["trials"] = []
    for trial in range(3):
        o, post = inputs(trial)
        y, st = sk(o, post=post)
        y0 = sk(o)
        ref = fused_hc_post(y, *post, 4)
        entry = {
            "trial": trial,
            "streams_words_differ": differ(st, ref),
            "y_words_differ_from_plain": differ(y, y0),
            "streams_max_abs": max(float(a.abs().max()) for a in chips(ref)),
        }
        result["trials"].append(entry)
        logger.info(f"V41_SK_TRIAL {json.dumps(entry)}")
        for t in (y, st, y0, ref, o) + post:
            ttnn.deallocate(t)

    sets = [inputs(100 + i) for i in range(calls)]
    eager = [chips(sk(o, post=p)[1]) for o, p in sets]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    outs = [sk(o, post=p)[1] for o, p in sets]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = 0
    for rep in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for i, t in enumerate(outs):
            bad += sum(int((a != b).sum()) for a, b in zip(chips(t), eager[i]))
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager_words_differ"] = bad
    logger.info(f"V41_SK_TRACED {bad}")
    o, p = sets[0]
    for rep in range(2):
        result[f"out_us_{rep}"] = _trace_us(sub, lambda: sk(o), calls, replays)
        result[f"out_then_hc_post_us_{rep}"] = _trace_us(sub, lambda: fused_hc_post(sk(o), *p, 4), calls, replays)
        result[f"out_post_us_{rep}"] = _trace_us(sub, lambda: sk(o, post=p)[1], calls, replays)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    for entry in result["trials"]:
        assert entry["streams_words_differ"] == 0 and entry["y_words_differ_from_plain"] == 0, entry
    assert bad == 0, bad
