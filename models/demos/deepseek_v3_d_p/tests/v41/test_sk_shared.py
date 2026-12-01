# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of the router program's x exchange and shared expert (``V41_SK_MOE=...,gate,shared``; tt/v41/sk_moe.py
``SkTopk(fold=True, shared=...)``) on a stage's (2, 4) submesh: the gathered x against
the host's concatenation (word for word), the shared partial against the record's ops on the same x (three
``ttnn.matmul`` and ``clamped_silu_glu`` as ``SkSharedPartial.partial`` runs them, before its TP reduce) and against
a host fp32 reference, the router's outputs against the gate fold alone (word for word), traced against eager, and
the traced time of the program with and without the shared phase."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.expert_replica import ReplicaPlan
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import _column_copy
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SkTopk


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_shared(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp_, tp = tuple(sub.shape)
    rows, E, real, K, hidden, inter = 64, 384, 16, 6, 5120, 2304
    kc = hidden // tp
    g = torch.Generator().manual_seed(7)
    dev = lambda t, dt, layout, mapper, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t, device=sub, dtype=dt, layout=layout, memory_config=mc, mesh_mapper=mapper
    )
    rep = ttnn.ReplicateTensorToMesh(sub)
    bias = dev((torch.randn(E, generator=g) * 0.05).repeat(rows, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, rep)
    w_gate = dev(
        (torch.randn(hidden, E, generator=g) * 0.02).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT,
        ttnn.ShardTensor2dMesh(sub, (sp_, tp), dims=(None, 0)),
    )
    shard_cols = ttnn.ShardTensor2dMesh(sub, (sp_, tp), dims=(None, 1))
    shard_rows = ttnn.ShardTensor2dMesh(sub, (sp_, tp), dims=(None, 0))
    wg = dev(torch.randn(hidden, inter, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, shard_cols)
    wu = dev(torch.randn(hidden, inter, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, shard_cols)
    wd = dev(torch.randn(inter, hidden, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, shard_rows)
    cols = tuple(_column_copy(w, sub) for w in (wg, wu, wd))
    cfg = SimpleNamespace(
        n_expert_groups=1, n_limited_groups=1, score_func="sqrtsoftplus", n_routed_experts=E, n_activated_experts=K,
        route_scale=1.5,
    )
    gate = SimpleNamespace(config=cfg, mesh_device=sub, bias=bias, weight=w_gate)
    pad = dev(torch.tensor([[real, 0]] * sp_, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
              ttnn.ShardTensor2dMesh(sub, (sp_, tp), dims=(0, None)))
    plan = ReplicaPlan(3, "partner12")
    gm = torch.Generator().manual_seed(11)
    mask_rows = torch.where(torch.rand(tp, plan.EV, generator=gm) < 0.25, torch.arange(plan.EV).repeat(tp, 1), -1)
    mask = dev(mask_rows.to(torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp_, tp), dims=(None, 0)))
    table = dev(plan.table(), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, rep)
    route = SimpleNamespace(fused=True, _mask=mask, _table=table, _plan=plan)
    os.environ["V41_SK_GATE_KS"] = "2"
    skf = SkTopk(gate, route=route, fold=True)
    sks = SkTopk(gate, route=route, fold=True, shared=cols)
    logger.info(f"V41_SK_SHARED cores: router {sks.n}, rows {sks.Y0} to {sks.Y0 + 4}, NI {sks.NI}, grid x {sks.gx}")

    def x_host(seed):
        gen = torch.Generator().manual_seed(seed)
        return (torch.randn(sp_, tp, 32, kc, generator=gen)).to(torch.bfloat16)

    def x_dev(xh):
        t = dev(torch.cat([xh, xh], dim=2), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp_, tp), dims=(0, 1)))
        return ttnn.reshape(t, (1, rows, kc))

    chips = lambda t: [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]
    words = lambda a, b: sum(int((p != q).sum()) for p, q in zip(chips(a), chips(b)))
    hifi2 = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
    )
    wq = [[ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(w)] for w in (wg, wu, wd)]

    def reference(xg):  # the record's ops on the gathered x (SkSharedPartial.partial without its program configs)
        mm = lambda a, w: ttnn.matmul(a, w, compute_kernel_config=hifi2)
        act = ttnn.clamped_silu_glu(mm(xg, wg), mm(xg, wu), 10.0)
        return mm(act, wd)

    def stats(a, b):
        a, b = a.double().flatten(), b.double().flatten()
        return {
            "pcc": round(torch.corrcoef(torch.stack([a, b]))[0, 1].item(), 7),
            "max_abs": round((a - b).abs().max().item(), 5),
            "ref_max": round(b.abs().max().item(), 4),
        }

    result = {"trials": []}
    for trial in range(3):
        xh = x_host(trial)
        x = x_dev(xh)
        sks.pending_xq = x
        w1, i1, v1, p1 = sks(ttnn.reshape(x, (rows, kc)), padding_config=pad)
        xg, spart = sks.out
        sks.out = None
        if sks.dbg is not None:  # V41_SK_SHARED_DBG: each phase core's record, then stop
            for chip, t in enumerate(chips(sks.dbg)):
                t = t.reshape(-1, 64).to(torch.int64) & 0xFFFFFFFF
                rows_ = [[hex(int(v)) for v in t[i, :8]] + [hex(int(v)) for v in t[i, 32:35]] for i in range(t.shape[0])]
                bad_ = [(i, r_) for i, r_ in enumerate(rows_) if r_[1] != "0x0" or r_[9] != "0x0" or r_[0] != "0xd0000004"]
                logger.info(f"V41_SK_DBG chip {chip}: {len(bad_)} cores off the end state: {bad_[:20]}")
            return
        w0, i0, v0, p0 = skf(ttnn.reshape(x, (rows, kc)), padding_config=pad)
        ref = reference(xg)
        entry = {"trial": trial}
        # the gathered x: chip (r, c) holds every quarter of its SP row, both tile rows
        xg_bad = 0
        for idx, t in enumerate(chips(xg)):
            r = idx // tp
            want = torch.cat([xh[r, q] for q in range(tp)], dim=-1)
            xg_bad += int((t.reshape(rows, hidden)[:32] != want).sum()) + int((t.reshape(rows, hidden)[32:] != want).sum())
        entry["gathered_x_words_differ"] = xg_bad
        entry["router_words_differ"] = [words(a, b) for a, b in [(w1, w0), (i1, i0), (v1, v0)] + list(zip(p1, p0))]
        sk_c, ref_c, host_c = [], [], []
        for idx, (a, b) in enumerate(zip(chips(spart), chips(ref))):
            r, c = divmod(idx, tp)
            xf = torch.cat([xh[r, q] for q in range(tp)], dim=-1).float()
            gg = (xf @ wq[0][idx]).to(torch.bfloat16).float()
            uu = (xf @ wq[1][idx]).to(torch.bfloat16).float()
            a_ = (torch.nn.functional.silu(gg.clamp(max=10.0)) * uu.clamp(-10.0, 10.0)).to(torch.bfloat16).float()
            host = a_ @ wq[2][idx]
            sk_c.append(a.reshape(-1, hidden)[:32].float())
            ref_c.append(b.reshape(-1, hidden)[:32].float())
            host_c.append(host)
        entry["sk_vs_record"] = stats(torch.stack(sk_c), torch.stack(ref_c))
        entry["sk_vs_host"] = stats(torch.stack(sk_c), torch.stack(host_c))
        entry["record_vs_host"] = stats(torch.stack(ref_c), torch.stack(host_c))
        result["trials"].append(entry)
        logger.info(f"V41_SK_SHARED {json.dumps(entry)}")
        for t in [x, w1, i1, v1, w0, i0, v0, xg, spart, ref] + list(p1) + list(p0):
            ttnn.deallocate(t)
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    xs = [x_dev(x_host(100 + c)) for c in range(calls)]

    def call(xi):
        sks.pending_xq = xi
        out = sks(ttnn.reshape(xi, (rows, kc)), padding_config=pad)
        xg, spart = sks.out
        sks.out = None
        return list(out[:3]) + [xg, spart]

    eager = [[chips(t) for t in call(xi)] for xi in xs]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    outs = [call(xi) for xi in xs]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = 0
    for rep_ in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for c, o in enumerate(outs):
            for k, t in enumerate(o):
                bad += sum(int((a != b).sum()) for a, b in zip(chips(t), eager[c][k]))
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager_words_differ"] = bad
    x = xs[0]

    def run_shared():
        sks.pending_xq = x
        w, i, v, pages = sks(ttnn.reshape(x, (rows, kc)), padding_config=pad)
        xg, spart = sks.out
        sks.out = None
        for t in (i, v, xg, spart) + tuple(pages):
            ttnn.deallocate(t)
        return w

    def run_fold():
        w, i, v, pages = skf(ttnn.reshape(x, (rows, kc)), padding_config=pad)
        for t in (i, v) + tuple(pages):
            ttnn.deallocate(t)
        return w

    for rep_ in range(2):
        result[f"shared_us_{rep_}"] = _trace_us(sub, run_shared, calls, 20)
        result[f"fold_us_{rep_}"] = _trace_us(sub, run_fold, calls, 20)
    xg0 = ttnn.concat([x] * tp, dim=-1)
    for rep_ in range(2):
        result[f"record_shared_ops_us_{rep_}"] = _trace_us(sub, lambda: reference(xg0), calls, 20)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert bad == 0, bad
    assert all(t["gathered_x_words_differ"] == 0 for t in result["trials"])
