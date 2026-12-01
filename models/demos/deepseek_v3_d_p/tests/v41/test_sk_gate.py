# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of the gate fold (``V41_SK_MOE=route,gate``; tt/v41/sk_moe.py ``SkTopk(fold=True)``):
the router's program taking the gate's x ([64, 1280] a chip, rows 32 to 63 repeating 0 to 31) on a stage's
(2, 4) submesh, against the same program without the fold fed host logits that emulate the fold's arithmetic (each
chip's partial rounded to bf16, then (p0 + p1) + (p2 + p3) in fp32, rounded to bf16): every output word for word,
the weights where the index sets agree, traced against eager, and the traced time of both programs and of the gate
matmul alone (``ttnn.matmul``, the baseline's first gate op)."""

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
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SkTopk, compare_topk


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_gate(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    rows, E, real, K, hidden = 64, 384, 16, 6, 5120
    kc = hidden // tp
    g = torch.Generator().manual_seed(7)
    bias = ttnn.from_torch(
        (torch.randn(E, generator=g) * 0.05).repeat(rows, 1),
        device=sub,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(sub),
    )
    w_host = (torch.randn(hidden, E, generator=g) * 0.02).to(torch.bfloat16)
    weight = ttnn.from_torch(
        w_host,
        device=sub,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)),
    )
    cfg = SimpleNamespace(
        n_expert_groups=1, n_limited_groups=1, score_func="sqrtsoftplus", n_routed_experts=E, n_activated_experts=K,
        route_scale=1.5,
    )
    gate = SimpleNamespace(config=cfg, mesh_device=sub, bias=bias, weight=weight)
    pad = ttnn.from_torch(
        torch.tensor([[real, 0]] * sp, dtype=torch.int32),
        device=sub,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, None)),
    )
    plan = ReplicaPlan(3, "partner12")
    gm = torch.Generator().manual_seed(11)
    mask_rows = torch.where(torch.rand(tp, plan.EV, generator=gm) < 0.25, torch.arange(plan.EV).repeat(tp, 1), -1)
    dev = lambda t, dt, mapper: ttnn.from_torch(
        t, device=sub, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
    )
    mask = dev(mask_rows.to(torch.int32), ttnn.int32, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    table = dev(plan.table(), ttnn.int32, ttnn.ReplicateTensorToMesh(sub))
    route = SimpleNamespace(fused=True, _mask=mask, _table=table, _plan=plan)
    skr = SkTopk(gate, route=route)

    def x_host(seed):
        gen = torch.Generator().manual_seed(seed)
        return (torch.randn(sp, tp, 32, kc, generator=gen) * 1.0).to(torch.bfloat16)

    def x_dev(xh):
        t = ttnn.from_torch(
            torch.cat([xh, xh], dim=2),
            device=sub,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, 1)),
        )
        return ttnn.reshape(t, (rows, kc))

    def logits_emulated(xh):
        """[sp, 64, E]: the fold's arithmetic on the host (each chip's partial to bf16, then the fixed-order sum)."""
        out = []
        for r in range(sp):
            p = [
                (xh[r, c].float() @ w_host[c * kc : (c + 1) * kc].float()).to(torch.bfloat16).float() for c in range(tp)
            ]
            s = ((p[0] + p[1]) + (p[2] + p[3])).to(torch.bfloat16)
            out.append(torch.cat([s, s], dim=0))
        return torch.stack(out)

    def logits_dev(lh):
        t = ttnn.from_torch(
            lh,
            device=sub,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, None)),
        )
        return ttnn.reshape(t, (rows, E))

    chips = lambda t: [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]
    words = lambda a, b: sum(int((p != q).sum()) for p, q in zip(chips(a), chips(b)))
    result = {"ks": {}}
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    for ks in [int(v) for v in os.environ.get("V41_SK_GATE_KS_LIST", "4,2,5").split(",")]:
        os.environ["V41_SK_GATE_KS"] = str(ks)
        skf = SkTopk(gate, route=route, fold=True)
        res = {"cores": skf.n, "trials": []}
        for trial in range(4):
            xh = x_host(trial)
            x, lg = x_dev(xh), logits_dev(logits_emulated(xh))
            w, i, v, pages = skf(x, padding_config=pad)
            rw, ri, rv, rpages = skr(lg, padding_config=pad)
            entry = {
                "trial": trial,
                "slot_indices_words_differ": words(i, ri),
                "virtual_words_differ": words(v, rv),
                "pages_words_differ": [words(a, b) for a, b in zip(pages, rpages)],
                "weights_words_differ": words(w, rw),
                "weights": compare_topk(w, i, rw, ri, real=real),
            }
            if skf.rmout:  # the row-major and the SP-gathered virtual indices, against the ops they replace
                vrm, vg = skf.rm_out
                ref_rm = ttnn.to_layout(v, ttnn.ROW_MAJOR_LAYOUT)
                ref_g = ttnn.all_gather(
                    ttnn.reshape(v, (1, 1, rows, K)), dim=2, cluster_axis=0, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                entry["rmout_words_differ"] = [words(vrm, ref_rm), words(vg, ref_g)]
                for t in (vrm, vg, ref_rm, ref_g):
                    ttnn.deallocate(t)
            res["trials"].append(entry)
            logger.info(f"V41_SK_GATE ks {ks} {json.dumps(entry)}")
            for t in [x, lg, w, i, v, rw, ri, rv] + list(pages) + list(rpages):
                ttnn.deallocate(t)
        xs = [x_dev(x_host(100 + c)) for c in range(calls)]
        eager = [[chips(t) for t in skf(xi, padding_config=pad)[:3]] for xi in xs]
        ttnn.synchronize_device(sub)
        tid = ttnn.begin_trace_capture(sub, cq_id=0)
        outs = [skf(xi, padding_config=pad) for xi in xs]
        ttnn.end_trace_capture(sub, tid, cq_id=0)
        bad = 0
        for rep in range(3):
            ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(sub)
            for c, o in enumerate(outs):
                for k, t in enumerate(o[:3]):
                    bad += sum(int((a != b).sum()) for a, b in zip(chips(t), eager[c][k]))
        ttnn.release_trace(sub, tid)
        res["traced_vs_eager_words_differ"] = bad
        x = xs[0]

        def run_fold():
            w, i, v, pages = skf(x, padding_config=pad)
            for t in (i, v) + tuple(pages):
                ttnn.deallocate(t)
            return w

        for rep in range(2):
            res[f"fold_us_{rep}"] = _trace_us(sub, run_fold, calls, 20)
        result["ks"][str(ks)] = res
        logger.info(f"V41_SK_GATE ks {ks} cores {skf.n} traced bad {bad} {res.get('fold_us_1')}")
    lg = logits_dev(logits_emulated(x_host(0)))

    def run_route():
        w, i, v, pages = skr(lg, padding_config=pad)
        for t in (i, v) + tuple(pages):
            ttnn.deallocate(t)
        return w

    xg = ttnn.to_memory_config(x_dev(x_host(0)), ttnn.L1_MEMORY_CONFIG)
    hifi4 = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    for rep in range(2):
        result[f"route_us_{rep}"] = _trace_us(sub, run_route, calls, 20)
        result[f"gate_matmul_us_{rep}"] = _trace_us(
            sub,
            lambda: ttnn.matmul(xg, weight, compute_kernel_config=hifi4, memory_config=ttnn.L1_MEMORY_CONFIG),
            calls,
            20,
        )
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert all(r["traced_vs_eager_words_differ"] == 0 for r in result["ks"].values())
