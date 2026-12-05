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
from models.demos.deepseek_v3_d_p.tt.v41.expert_replica import ReplicaPlan, replica_route
from models.demos.deepseek_v3_d_p.tt.v41 import expert_replica as R
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SK_MOE, SkTopk, compare_topk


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
    # the route (V41_SK_MOE=route): SkTopk with the replica route against moe_grouped_topk, the SP all-gather and
    # replica_route, every output word for word
    # the arm from the environment (V41_SKM_REPLICAS names a set file; default partner12)
    plan = ReplicaPlan(3, R.ARM if R.ARM != "0" else "partner12")
    gm = torch.Generator().manual_seed(11)
    mask_rows = torch.where(torch.rand(tp, plan.EV, generator=gm) < 0.25, torch.arange(plan.EV).repeat(tp, 1), -1)
    dev = lambda t, dt, mapper: ttnn.from_torch(
        t, device=sub, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
    )
    mask = dev(mask_rows.to(torch.int32), ttnn.int32, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    table = dev(plan.table(), ttnn.int32, ttnn.ReplicateTensorToMesh(sub))
    pins = torch.zeros(sp, 1, 1, 8, dtype=torch.int32)
    pins[:, 0, 0, 0] = torch.arange(sp)
    pin = dev(pins, ttnn.uint32, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, None)))
    route = SimpleNamespace(fused=True, _mask=mask, _table=table, _plan=plan)
    skr = SkTopk(gate, route=route)
    result["route"] = []
    # every chip's virtual tiles and pages also against the host's copy of the route
    # (ReplicaPlan.route_host: the greedy, and with V41_SK_MOE=...,repair the one-move repair), word for word
    repair = "repair" in SK_MOE
    result["rankroute"] = int(skr.rankroute)
    host_bad = 0
    for trial in range(3):
        x = logits(300 + trial)
        w, i, v, pages = skr(x, padding_config=pad)
        rw, ri = sk.reference(x, pad)
        gathered = ttnn.all_gather(
            ttnn.reshape(ri, (1, 1, rows, 6)), dim=2, cluster_axis=0, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        rv, *rpages = replica_route(gathered, table, mask, pin, plan.E, plan.EV, plan.epcv, plan.chips, 6, rows)
        words = lambda a, b: sum(int((p != q).sum()) for p, q in zip(chips(a), chips(b)))
        ic, vc, pc = chips(i), chips(v), [chips(p) for p in pages]
        rvc, rpc = chips(rv), [chips(p) for p in rpages]
        hv = hp = gs = 0  # gs: the host's greedy (no repair) against the stock replica_route, the host model's own check
        for h in range(sp):
            for c in range(tp):
                d = h * tp + c
                ranks = [[[int(e) for e in row] for row in ic[q * tp + c].reshape(rows, 6).tolist()] for q in range(sp)]
                mrow = [int(m) for m in mask_rows[c].tolist()]
                mine, *hpages = plan.route_host(ranks, h, mrow, repair=repair)
                got = [[int(e) & 0xFFFF for e in row] for row in vc[d].reshape(rows, 6).tolist()]
                hv += sum(int(a != b) for ra, rb in zip(got, mine) for a, b in zip(ra, rb))
                for pg, hpg in zip(pc, hpages):
                    gp = [int(e) & 0xFFFFFFFF for e in pg[d].reshape(-1).tolist()][: plan.EV]
                    hp += sum(int(a != b) for a, b in zip(gp, hpg))
                moves = plan.moves
                gmine, *gpages = plan.route_host(ranks, h, mrow, repair=False)
                sgot = [[int(e) & 0xFFFF for e in row] for row in rvc[d].reshape(rows, 6).tolist()]
                gs += sum(int(a != b) for ra, rb in zip(sgot, gmine) for a, b in zip(ra, rb))
                for pg, hpg in zip(rpc, gpages):
                    gp = [int(e) & 0xFFFFFFFF for e in pg[d].reshape(-1).tolist()][: plan.EV]
                    gs += sum(int(a != b) for a, b in zip(gp, hpg))
        host_bad += hv + hp
        entry = {
            "trial": trial,
            "slot_indices_words_differ": words(i, ri),
            "virtual_words_differ": words(v, rv),
            "pages_words_differ": [words(a, b) for a, b in zip(pages, rpages)],
            "host_virtual_words_differ": hv,
            "host_pages_words_differ": hp,
            "host_repair_moves": moves,
            "host_greedy_vs_stock_words_differ": gs,
            "weights": compare_topk(w, i, rw, ri, real=real),
        }
        result["route"].append(entry)
        logger.info(f"V41_SK_ROUTE {json.dumps(entry)}")
    if skr.timer is not None:  # the out core's phase stamps of the last call, cycles from its start
        stamps = []
        for d in ttnn.get_device_tensors(skr.timer):
            t = ttnn.to_torch(d).reshape(-1).to(torch.int64) & 0xFFFFFFFF
            for rank in range(sp):
                row = t[rank * 16 : rank * 16 + 9]
                if int(row[0]):
                    stamps.append([int(v - row[0]) & 0xFFFFFFFF for v in row])
        result["route_stamps"] = stamps
        logger.info(f"V41_SK_STAMPS {json.dumps(stamps)}")
    x = xs[0]

    def run_route():
        w, i, v, pages = skr(x, padding_config=pad)
        for t in (i, v) + tuple(pages):
            ttnn.deallocate(t)
        return w

    def run_ref():
        rw, ri = sk.reference(x, pad)
        gathered = ttnn.all_gather(
            ttnn.reshape(ri, (1, 1, rows, 6)), dim=2, cluster_axis=0, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        rv, *rpages = replica_route(gathered, table, mask, pin, plan.E, plan.EV, plan.epcv, plan.chips, 6, rows)
        for t in [ri, gathered, rv] + rpages:
            ttnn.deallocate(t)
        return rw

    for rep in range(2):
        result[f"sk_route_us_{rep}"] = _trace_us(sub, run_route, calls, 20)
        result[f"reference_route_us_{rep}"] = _trace_us(sub, run_ref, calls, 20)
    result["host_route_words_differ"] = host_bad
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert bad == 0, bad
    assert host_bad == 0, host_bad
