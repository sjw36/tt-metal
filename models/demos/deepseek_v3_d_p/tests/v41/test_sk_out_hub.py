# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of ``SkOut``'s ``hub_index`` (tt/v41/sk_attn.py): the program with its
chip hub on another core (default the first core the P1 segment leaves idle, index 58 = (10, 4) on the 12 x 10 grid;
``V41_SK_OUT_HUB``) against the program as it stood (hub core 0), with the attention site's ``hc_post`` epilogue:
``y`` and ``streams`` word for word on every chip, traced against eager, and the traced time of both. The shapes and
inputs are test_sk_out_post's."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkOut, _column_copy

GROUPS, IN_PER_GROUP, RANK, HIDDEN = 8, 4096, 1024, 5120


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_out_hub(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    hub = int(os.environ.get("V41_SK_OUT_HUB", 58))
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rows, tp = tuple(sub.shape)
    torch.manual_seed(309)
    W = 4 * HIDDEN // tp
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))
    wo_a = ttnn.from_torch(torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5, device=sub, dtype=ttnn.bfloat8_b,
                           layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1))
    wo_b = ttnn.from_torch(torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5, device=sub, dtype=ttnn.bfloat8_b,
                           layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2))
    wa, wb = _column_copy(wo_a, sub), _column_copy(wo_b, sub)
    sk0 = SkOut(wa, wb, sub, tp=tp)
    skh = SkOut(wa, wb, sub, tp=tp, hub_index=hub)
    logger.info(f"V41_SK_OUT_HUB hub {hub} = {(skh.hub_logical.x, skh.hub_logical.y)}; units a core: hub {len(skh.bunits[hub])}, core 0 {len(skh.bunits[0])}, max {skh.ub_max} (default: core 0 {len(sk0.bunits[0])}, max {sk0.ub_max})")

    def put(t):
        return ttnn.from_torch(t, device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(0, 1)))

    def inputs(seed):
        g = torch.Generator().manual_seed(seed)
        o = ttnn.from_torch(torch.randn(1, GROUPS, 32, IN_PER_GROUP, generator=g).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        post = (put(torch.randn(rows, tp, 32, W, generator=g)), put(torch.rand(rows, tp, 32, 4, generator=g) * 2),
                put(torch.rand(rows, tp, 32, 16, generator=g)))
        return o, post

    chips = lambda t: [ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(t)]
    differ = lambda a, b: sum(int((x != y).sum()) for x, y in zip(chips(a), chips(b)))
    result = {"submesh": [rows, tp], "hub": hub, "hub_xy": [skh.hub_logical.x, skh.hub_logical.y], "trials": []}
    for trial in range(3):
        o, post = inputs(trial)
        y0, st0 = sk0(o, post=post)
        y1, st1 = skh(o, post=post)
        y1b, st1b = skh(o, post=post)
        entry = {"trial": trial, "y_words_differ": differ(y0, y1), "streams_words_differ": differ(st0, st1),
                 "moved_hub_twice": [differ(y1, y1b), differ(st1, st1b)], "words": [sum(c.numel() for c in chips(y0)), sum(c.numel() for c in chips(st0))]}
        result["trials"].append(entry)
        logger.info(f"V41_SK_OUT_HUB trial {json.dumps(entry)}")
        for t in (y0, st0, y1, st1, y1b, st1b, o) + post:
            ttnn.deallocate(t)
    sets = [inputs(100 + i) for i in range(calls)]
    eager = [[chips(t) for t in skh(o, post=p)] for o, p in sets]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    outs = [skh(o, post=p) for o, p in sets]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = 0
    for rep in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for i, pair in enumerate(outs):
            for j, t in enumerate(pair):
                bad += sum(int((a != b).sum()) for a, b in zip(chips(t), eager[i][j]))
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager_words_differ"] = bad
    logger.info(f"V41_SK_OUT_HUB traced {bad}")
    o, p = sets[0]
    keep = lambda pair: (ttnn.deallocate(pair[0]), pair[1])[1]
    for rep in range(2):
        result[f"hub0_us_{rep}"] = _trace_us(sub, lambda: keep(sk0(o, post=p)), calls, replays)
        result[f"hub{hub}_us_{rep}"] = _trace_us(sub, lambda: keep(skh(o, post=p)), calls, replays)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert all(e["y_words_differ"] == 0 and e["streams_words_differ"] == 0 for e in result["trials"]), result["trials"]
    assert bad == 0, bad
