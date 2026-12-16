# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of the router program's x exchange and shared expert (``V41_SK_MOE=...,gate,shared``; tt/v41/sk_moe.py
``SkTopk(fold=True, shared=...)``) on a stage's (2, 4) submesh: the gathered x against
the host's concatenation (word for word), the shared partial against the record's ops on the same x (three
``ttnn.matmul`` and ``clamped_silu_glu`` as ``SkSharedPartial.partial`` runs them, before its TP reduce) and against
a host fp32 reference, the router's outputs against the gate fold alone (word for word), traced against eager, and
the traced time of the program with and without the shared phase.

``V41_WRM_PROBE=1`` (the ceiling
probe): the job sets the served router words (``V41_SK_MOE`` as the baseline serves it, ``V41_SK_CBS=arena``) and
``V41_SK_MOE_TIMERS=1``; the shared form is called ``standalone=True`` so ``one`` does not defer it; the router's
outputs compared word for word include the out core's row-major and gathered tiles (``rmout``, ``wgx``); and each
traced replay (20 of 10 calls, two passes, each form) reads the last call's stamps: the out core's start, choice and
counts, and the shared cores' reader and writer ends. No kernel, CB, semaphore or L1 change.

``V41_WRM_FORMS`` (the split probe): ``split`` (the default) adds four shared forms (``V41_SK_SHARED_SKIP``
16, ``V41_SK_SHARED_FAKEX``, ``SKIP`` 12, ``SKIP`` 16 with ``FAKEX``), each with its router outputs checked against
the fold alone and timed as the controls in the same pass; ``control`` runs the two controls only; ``p2``
the forms ``sh`` and ``sh.r`` beside the controls, each checked word for word against the shared control
(router outputs, ``xg``, ``sp``) and timed in the same pass, with the shared cores' "W landed" stamps."""

import json
import os
import statistics
import time
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.expert_replica import ReplicaPlan
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import _column_copy
from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SkTopk

WRM = os.environ.get("V41_WRM_PROBE", "0") == "1"
WRM_MHZ = 1350.0  # the 32-bit wall clock


def _rel(a: int, b: int) -> float:
    """b - a in us, signed (32-bit wall clock)."""
    d = (b - a) & 0xFFFFFFFF
    if d >= 1 << 31:
        d -= 1 << 32
    return d / WRM_MHZ


def _page(t) -> list:
    """a timer page, every chip of its mesh (row-major): [[uint32 words] a chip]"""
    return [[int(v) & 0xFFFFFFFF for v in ttnn.to_torch(d).flatten().tolist()] for d in ttnn.get_device_tensors(t)]


def _stamps(sk, tp: int) -> list:
    """the last call's stamps a chip: {start, choice, counts (us from start), s_end (us from the choice: the last
    shared core's reader or writer end), s_rd_end / s_wr_end (the same, readers / writers only)}"""
    tk = _page(sk.timer)
    sh = _page(sk.stimer) if sk.stimer is not None else None
    ns = 5 * sk.gx if sk.shared is not None else 0
    out = []
    for c, words in enumerate(tk):
        r = c // tp  # SP rank = mesh row
        t = words[16 * r : 16 * r + 12]
        e = {"chip": c, "raw_start": t[0], "raw_choice": t[6], "raw_counts": t[9]}
        if t[0] and t[6]:
            e["choice"] = round(_rel(t[0], t[6]), 3)
            e["counts"] = round(_rel(t[0], t[9]), 3) if t[9] else None
        if sh is not None and t[6]:
            w = sh[c]
            rd = [w[16 * i] for i in range(ns) if w[16 * i]]
            wr = [w[16 * (ns + i)] for i in range(ns) if w[16 * (ns + i)]]
            e["s_cores"] = [len(rd), len(wr)]
            e["s_rd_end"] = round(max(_rel(t[6], x) for x in rd), 3) if rd else None
            e["s_wr_end"] = round(max(_rel(t[6], x) for x in wr), 3) if wr else None
            ends = rd + wr
            e["s_end"] = round(max(_rel(t[6], x) for x in ends), 3) if ends else None
            # the "W landed" stamp, word 2 of a reader's slot (0 on kernels without the stamp)
            wl = [w[16 * i + 2] for i in range(ns) if w[16 * i] and w[16 * i + 2]]
            e["s_wl_cores"] = len(wl)
            e["s_wl"] = round(max(_rel(t[6], x) for x in wl), 3) if wl else None
        out.append(e)
    return out


def _trace_stamped(mesh_device, fn, calls: int, replays: int, sk, tp: int) -> dict:
    """test_sk_chain._trace_us's timing (median of ``replays`` replays of ``calls`` calls), and after each replay
    (outside the timed span) the last call's stamps on every chip"""
    for _ in range(2):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = [fn() for _ in range(calls)]
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    times, stamps = [], []
    for _ in range(replays):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        times.append((time.perf_counter() - t0) / calls * 1e6)
        stamps.append(_stamps(sk, tp))
    ttnn.release_trace(mesh_device, tid)
    for o in outs:
        ttnn.deallocate(o)
    flat = [e for s in stamps for e in s]
    med = lambda k: round(statistics.median([e[k] for e in flat if e.get(k) is not None]), 3) if any(
        e.get(k) is not None for e in flat) else None
    res = {
        "us": {"best": round(min(times), 1), "median": round(statistics.median(times), 1), "max": round(max(times), 1)},
        "choice_from_start": med("choice"), "counts_from_start": med("counts"),
        "choice_per_chip": [round(statistics.median([s[c]["choice"] for s in stamps if "choice" in s[c]]), 3)
                            for c in range(len(stamps[0]))],
        "n_stamped": sum(1 for e in flat if "choice" in e),
        "stamps": stamps,
    }
    if sk.shared is not None:
        res["s_end_from_choice"] = med("s_end")
        res["s_end_from_choice_max"] = max(e["s_end"] for e in flat if e.get("s_end") is not None)
        res["s_rd_end_from_choice"] = med("s_rd_end")
        res["s_wr_end_from_choice"] = med("s_wr_end")
        res["s_wl_from_choice"] = med("s_wl")
        wls = [e["s_wl"] for e in flat if e.get("s_wl") is not None]
        res["s_wl_from_choice_max"] = max(wls) if wls else None
    return res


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
    if WRM:  # the served router words and the timers, set by the job before the import
        need = {"route", "gate", "shared", "rmout", "wgx", "repair"}
        assert need <= sk_moe.SK_MOE and sk_moe.MOE_TIMERS, (sorted(sk_moe.SK_MOE), sk_moe.MOE_TIMERS)
        logger.info(f"V41_WRM words: V41_SK_MOE={os.environ.get('V41_SK_MOE')} "
                    f"V41_SK_CBS={os.environ.get('V41_SK_CBS')} timers {sk_moe.MOE_TIMERS} one {sk_moe.ONE}")
    skf = SkTopk(gate, route=route, fold=True)
    sks = SkTopk(gate, route=route, fold=True, shared=cols)
    logger.info(f"V41_SK_SHARED cores: router {sks.n}, rows {sks.Y0} to {sks.Y0 + 4}, NI {sks.NI}, grid x {sks.gx}")
    if WRM:
        logger.info(f"V41_WRM forms: rankroute {sks.rankroute} / {skf.rankroute}, rmout {sks.rmout} / {skf.rmout}, "
                    f"wgx {sks.wgx} / {skf.wgx}, KS {sks.KS} / {skf.KS}, timers {sks.timer is not None} / "
                    f"{skf.timer is not None}, shared timer {sks.stimer is not None}")
    alone = {"standalone": True}  # V41_SK_MOE=one would defer the shared form's call to an FFN that is not here

    def rm(sk):  # the out core's row-major indices, gathered index tiles and gathered weight tiles (rmout, wgx)
        got = [t for t in (sk.rm_out or ()) if t is not None]
        sk.rm_out = None
        return got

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
        w1, i1, v1, p1 = sks(ttnn.reshape(x, (rows, kc)), padding_config=pad, **alone)
        xg, spart = sks.out
        sks.out = None
        r1 = rm(sks)
        if sks.dbg is not None:  # V41_SK_SHARED_DBG: each phase core's record, then stop
            for chip, t in enumerate(chips(sks.dbg)):
                t = t.reshape(-1, 64).to(torch.int64) & 0xFFFFFFFF
                rows_ = [[hex(int(v)) for v in t[i, :8]] + [hex(int(v)) for v in t[i, 32:35]] for i in range(t.shape[0])]
                bad_ = [(i, r_) for i, r_ in enumerate(rows_) if r_[1] != "0x0" or r_[9] != "0x0" or r_[0] != "0xd0000004"]
                logger.info(f"V41_SK_DBG chip {chip}: {len(bad_)} cores off the end state: {bad_[:20]}")
            return
        w0, i0, v0, p0 = skf(ttnn.reshape(x, (rows, kc)), padding_config=pad)
        r0 = rm(skf)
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
        assert len(r1) == len(r0), (len(r1), len(r0))
        entry["router_rm_words_differ"] = [words(a, b) for a, b in zip(r1, r0)]  # rmout, wgx: [] when off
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
        for t in [x, w1, i1, v1, w0, i0, v0, xg, spart, ref] + list(p1) + list(p0) + r1 + r0:
            ttnn.deallocate(t)
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    xs = [x_dev(x_host(100 + c)) for c in range(calls)]

    def call(xi):
        sks.pending_xq = xi
        out = sks(ttnn.reshape(xi, (rows, kc)), padding_config=pad, **alone)
        xg, spart = sks.out
        sks.out = None
        return list(out[:3]) + [xg, spart] + rm(sks)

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
        w, i, v, pages = sks(ttnn.reshape(x, (rows, kc)), padding_config=pad, **alone)
        xg, spart = sks.out
        sks.out = None
        for t in (i, v, xg, spart) + tuple(pages) + tuple(rm(sks)):
            ttnn.deallocate(t)
        return w

    def run_fold():
        w, i, v, pages = skf(ttnn.reshape(x, (rows, kc)), padding_config=pad)
        for t in (i, v) + tuple(pages) + tuple(rm(skf)):
            ttnn.deallocate(t)
        return w

    # V41_WRM_FORMS=split (the default under V41_WRM_PROBE; the split probe): four more
    # shared forms beside the controls, each read against the control in the same pass: V41_SK_SHARED_SKIP=16 (no
    # weight reads: the stream), a second router built under V41_SK_SHARED_FAKEX=1 (no fabric x exchange),
    # SKIP=12 (no partial sends, no activated row), and SKIP=16 on the FAKEX router. =control: the controls only
    SPLIT = WRM and os.environ.get("V41_WRM_FORMS", "split") == "split"
    # V41_WRM_FORMS=p2: the forms sh (SkTopk.sh = 1, the weights on the shared
    # writers) and sh.r (2, the role-0 readers' weights after their x quarter) beside the controls, each with its
    # router outputs, xg and sp compared word for word with the shared control's on three inputs
    # =p2d: sh.r and sh.r.d (SkTopk.sh = 3, only the gate / up reads after the x quarter) instead
    P2D = WRM and os.environ.get("V41_WRM_FORMS", "split") == "p2d"
    P2 = WRM and os.environ.get("V41_WRM_FORMS", "split") == "p2" or P2D
    forms = {}
    if P2:
        from models.demos.deepseek_v3_d_p.tt.v41 import sk_attn

        assert not sk_attn.DNW and not sks.sh, f"V41_DNW={sorted(sk_attn.DNW)}: the probe builds its forms itself"
        for name, v in ((("sh.r", 2), ("sh.r.d", 3)) if P2D else (("sh", 1), ("sh.r", 2))):
            skf_ = SkTopk(gate, route=route, fold=True, shared=cols)
            skf_.sh = v
            forms[name] = (skf_, 0)
    if SPLIT:
        os.environ["V41_SK_SHARED_FAKEX"] = "1"
        try:
            sksx = SkTopk(gate, route=route, fold=True, shared=cols)
        finally:
            os.environ.pop("V41_SK_SHARED_FAKEX")
        assert sksx.fakex and not sks.fakex and sksx.stimer is not None
        forms = {"skip16": (sks, 16), "fakex": (sksx, 0), "skip12": (sks, 12), "skip16_fakex": (sksx, 16)}

    def form_call(sk, bits, xi):
        sk.pending_xq = xi
        if bits:
            os.environ["V41_SK_SHARED_SKIP"] = str(bits)  # read when the program is built (sk_moe._shared_pieces)
        try:
            w, i, v, pages = sk(ttnn.reshape(xi, (rows, kc)), padding_config=pad, **alone)
        finally:
            os.environ.pop("V41_SK_SHARED_SKIP", None)
        xg, spart = sk.out
        sk.out = None
        return [w, i, v] + list(pages) + rm(sk), [xg, spart]

    def run_form(sk, bits):
        r_, sh_ = form_call(sk, bits, x)
        for t in r_[1:] + sh_:
            ttnn.deallocate(t)
        return r_[0]

    if P2:  # each form's router outputs, xg and sp against the shared control's, every chip, three inputs
        result["p2_words_differ"] = {}
        for name, (sk, bits) in forms.items():
            diffs = []
            for xi in xs[:3]:
                r_, sh_ = form_call(sk, bits, xi)
                c_, cs_ = form_call(sks, 0, xi)
                diffs.append([words(a, b) for a, b in zip(r_ + sh_, c_ + cs_, strict=True)])
                for t in r_ + sh_ + c_ + cs_:
                    ttnn.deallocate(t)
            result["p2_words_differ"][name] = diffs
            logger.info(f"V41_WRM p2 {name}: router, xg and sp words differ from the shared control {diffs}")
    if SPLIT and forms:  # each split form's router outputs against the fold alone, word for word, on three inputs
        result["split_router_words_differ"] = {}
        for name, (sk, bits) in forms.items():
            diffs = []
            for xi in xs[:3]:
                r_, sh_ = form_call(sk, bits, xi)
                w0, i0, v0, p0 = skf(ttnn.reshape(xi, (rows, kc)), padding_config=pad)
                r0_ = [w0, i0, v0] + list(p0) + rm(skf)
                assert len(r_) == len(r0_), (len(r_), len(r0_))
                diffs.append([words(a, b) for a, b in zip(r_, r0_, strict=True)])
                for t in r_ + sh_ + r0_:
                    ttnn.deallocate(t)
            result["split_router_words_differ"][name] = diffs
            logger.info(f"V41_WRM split {name}: router words differ from the fold alone {diffs}")

    for rep_ in range(2):
        if WRM:  # the ceiling probe: C = (choice - R start) with the shared phase minus without, a pass
            s = _trace_stamped(sub, run_shared, calls, 20, sks, tp)
            f = _trace_stamped(sub, run_fold, calls, 20, skf, tp)
            result[f"shared_us_{rep_}"], result[f"fold_us_{rep_}"] = s["us"], f["us"]
            result[f"wrm_shared_{rep_}"], result[f"wrm_fold_{rep_}"] = s, f
            c_us = round(s["choice_from_start"] - f["choice_from_start"], 3)
            result[f"wrm_C_us_{rep_}"] = c_us
            logger.info(f"V41_WRM pass {rep_}: C {c_us} us; choice - R start shared {s['choice_from_start']} "
                        f"fold {f['choice_from_start']} (per chip {s['choice_per_chip']} / {f['choice_per_chip']}); "
                        f"counts {s['counts_from_start']} / {f['counts_from_start']}; S end from the choice "
                        f"{s['s_end_from_choice']} (max {s['s_end_from_choice_max']}; readers "
                        f"{s['s_rd_end_from_choice']}, writers {s['s_wr_end_from_choice']}); W landed "
                        f"{s['s_wl_from_choice']} (max {s['s_wl_from_choice_max']}); stamped "
                        f"{s['n_stamped']} / {f['n_stamped']}; traced {s['us']} / {f['us']}")
            for name, (sk, bits) in forms.items():
                g = _trace_stamped(sub, lambda sk=sk, bits=bits: run_form(sk, bits), calls, 20, sk, tp)
                part = round(s["choice_from_start"] - g["choice_from_start"], 3)
                result[f"wrm_{name}_{rep_}"] = g
                result[f"wrm_part_{name}_us_{rep_}"] = part
                logger.info(f"V41_WRM pass {rep_} {name}: choice - R start {g['choice_from_start']} (per chip "
                            f"{g['choice_per_chip']}); shared minus this {part} us; counts {g['counts_from_start']}; "
                            f"S end from the choice {g['s_end_from_choice']} (max {g['s_end_from_choice_max']}; "
                            f"readers {g['s_rd_end_from_choice']}, writers {g['s_wr_end_from_choice']}); W landed "
                            f"{g['s_wl_from_choice']} (max {g['s_wl_from_choice_max']}); stamped "
                            f"{g['n_stamped']}; traced {g['us']}")
        else:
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
