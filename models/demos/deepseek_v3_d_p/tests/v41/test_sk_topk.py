# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of ``SkTopk`` (tt/v41/sk_moe.py): the decode router's top-k on a stage's (2, 4)
submesh, outside the model, against ``moe_grouped_topk`` as the gate calls it (one expert group, the 64-row tile in
L1, a padding config of 16 real rows a chip): rows whose index sets differ, the weights' difference where they agree,
traced against eager, the traced time of both."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SkTopk, compare_topk


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_topk(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    rows, E, real = 64, 384, 16
    g = torch.Generator().manual_seed(7)
    bias = ttnn.from_torch(
        (torch.randn(E, generator=g) * 0.05).repeat(rows, 1),
        device=sub,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(sub),
    )
    cfg = SimpleNamespace(
        n_expert_groups=1, n_limited_groups=1, score_func="sqrtsoftplus", n_routed_experts=E, n_activated_experts=6,
        route_scale=1.5,
    )
    gate = SimpleNamespace(config=cfg, mesh_device=sub, bias=bias)
    sk = SkTopk(gate)
    pad = ttnn.from_torch(
        torch.tensor([[real, 0]] * sp, dtype=torch.int32),
        device=sub,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, None)),
    )

    def logits(seed):
        gen = torch.Generator().manual_seed(seed)
        half = torch.randn(sp, tp, 32, E, generator=gen) * 2.0
        t = ttnn.from_torch(
            torch.cat([half, half], dim=2),
            device=sub,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, 1)),
        )
        return ttnn.reshape(t, (rows, E))

    result = {"trials": []}
    for trial in range(4):
        x = logits(trial)
        w, i = sk(x, padding_config=pad)
        rw, ri = sk.reference(x, pad)
        entry = {"trial": trial, "real": compare_topk(w, i, rw, ri, real=real), "all": compare_topk(w, i, rw, ri)}
        result["trials"].append(entry)
        logger.info(f"V41_SK_TRIAL {json.dumps(entry)}")
        for t in (x, w, i, rw, ri):
            ttnn.deallocate(t)

    calls = int(os.environ.get("V41_SK_CALLS", 10))
    xs = [logits(100 + c) for c in range(calls)]
    chips = lambda t: [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]
    eager = [[chips(t) for t in sk(xi, padding_config=pad)] for xi in xs]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    outs = [sk(xi, padding_config=pad) for xi in xs]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = 0
    for rep in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for c, o in enumerate(outs):
            for k, t in enumerate(o):
                bad += sum(int((a != b).sum()) for a, b in zip(chips(t), eager[c][k]))
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager_words_differ"] = bad
    x = xs[0]

    def run(fn):
        def f():
            a, b = fn()
            ttnn.deallocate(b)
            return a

        return f

    for rep in range(2):
        result[f"sk_topk_us_{rep}"] = _trace_us(sub, run(lambda: sk(x, padding_config=pad)), calls, 20)
        result[f"reference_us_{rep}"] = _trace_us(sub, run(lambda: sk.reference(x, pad)), calls, 20)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert bad == 0, bad
