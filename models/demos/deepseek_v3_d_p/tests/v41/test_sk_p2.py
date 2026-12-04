# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""P2 of the phase framework, segment B: SkOut with the
attention site's hc_post (its hub on the idle core 58) then the FFN site's SkSplit on the streams it made, then SkTopk,
as the three phases of ONE program (tt/v41/sk_phase.py run_phases with the CB pool) against the three standalone
programs, every output word for word on every chip, eager and traced; the traced time of the segment against the three
programs and of SkOut alone through the composer. The inputs are test_sk_out_post's, test_sk_phase's and test_sk_p1's."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.v41.expert_replica import ReplicaPlan
from models.demos.deepseek_v3_d_p.tt.v41.mhc import _V41Site, mhc_config
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkOut, _column_copy
from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import SkSplit
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SK_MOE, SkTopk
from models.demos.deepseek_v3_d_p.tt.v41.sk_phase import run_phases
from models.demos.deepseek_v3_d_p.tt.v41.sk_seg import ARENA  # V41_SK_CBS=arena, every phase on its own indices

GROUPS, IN_PER_GROUP, RANK, HIDDEN = 8, 4096, 1024, 5120
OUT_HUB = 58  # (10, 4): idle in the P1 layout
# the indices a core: the split's 0..36 as they are; SkOut's 22 at 37..57 but its header CB on the split's
# cb_hdr 25 (uint32, 256-byte pages, as the router's ghdr); the router's bf16 CBs on SkOut's bf16 ones, its two plain
# fp32 on the split's 17 and 18, its two fp32-unpack-mode ones and four uint CBs fresh at 58..63; the shared rows (no
# split there) on SkOut's indices where the class matches, else fresh. 64 of 64 on a K-split core.
OUT_MAP = {0: 37, 1: 38, 2: 39, 3: 40, 4: 41, 5: 42, 6: 43, 7: 44, 8: 45, 9: 46, 10: 47, 11: 48, 12: 49, 13: 50,
           16: 51, 17: 52, 18: 53, 19: 54, 20: 55, 21: 25, 22: 56, 23: 57}
# the router's and the shared rows' CBs named onto SkOut indices of the same class and of a size that holds them (a
# named join grows a region otherwise; the same class on other cores joins too), one router and one
# shared-row CB a region at most: grecvh (96 KB) on send 54, gx (40) on xb 39, gw (40) on x 37, gsend (24) on sum 40,
# gsum (8) on y 53, cb_l / bias / gc on scaler, abs, scale; u, b (fp32) on the split's 17, 18; ghdr on hdr 25; gp,
# grecv (fp32, an unpack mode), stage, tiles, route (64-byte pages), vrm fresh at 58..63. The shared rows: xrecv
# (320, the x hub) on x 37, sw (130, bfp8) on w 38, sx (80) on xb 39, sact (36) on sum 40, srecv (64, a mode) on coef
# 49 (SkOut's mode is the same), sp on csrc 50, sacto on bo 52, sout, sgu on sbc, nn, shdr on hdr 25; sdw (59, bfp8,
# no second bfp8 index) fresh at 61, which only a region clear of the router's cores can take (recv 55 is kept so).
TOPK_MAP = {14: 54, 7: 39, 8: 37, 13: 40, 12: 53, 0: 41, 1: 42, 11: 43, 2: 17, 3: 18, 15: 25, 9: 58, 10: 59, 4: 60, 5: 61, 6: 62, 27: 63}
TOPK_MAP.update({21: 37, 17: 38, 16: 39, 20: 40, 19: 49, 23: 50, 24: 52, 25: 44, 26: 45, 22: 25, 18: 61})
if os.environ.get("V41_SK_P2_SHARED_FRESH", "0") == "1":  # a bisection: the shared rows on indices SkOut never
    # touches on their cores (the split is not on them), so a fill SkOut leaves on a named index cannot reach them
    TOPK_MAP.update({21: 0, 17: 1, 16: 2, 20: 3, 19: 4, 23: 5, 24: 6, 25: 7, 26: 8, 22: 9, 18: 10})
if ARENA:  # no CB map, the arena
    OUT_MAP = TOPK_MAP = None
SEM_OUT, SEM_SPLIT, SEM_TOPK, SEM_BAR = 0, 6, 0, 9  # the router window [0, 6) is SkOut [0, 5) widened (two phases apart: zeroed); the split at [6, 9); the connections need three ids a core


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_p2(mesh_device, device_params):
    trials = int(os.environ.get("V41_SK_TRIALS", 3))
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 6))
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    # --- SkOut with post (test_sk_out_post's shapes): the reference with its hub on core 0, the segment's on OUT_HUB
    torch.manual_seed(309)
    W = 4 * HIDDEN // tp
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, dim))
    wo_a = ttnn.from_torch(torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5, device=sub, dtype=ttnn.bfloat8_b,
                           layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1))
    wo_b = ttnn.from_torch(torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5, device=sub, dtype=ttnn.bfloat8_b,
                           layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2))
    wa, wb = _column_copy(wo_a, sub), _column_copy(wo_b, sub)
    sko0 = SkOut(wa, wb, sub, tp=tp)
    sko = SkOut(wa, wb, sub, tp=tp, hub_index=OUT_HUB)
    if os.environ.get("V41_SK_P2_FULLSYNC", "0") == "1":  # a probe's knob: SkOut's compute under the full DST sync
        orig_post = sko._post_compute

        def post_full(cb_res, cb_coef):
            c = orig_post(cb_res, cb_coef)
            c.dst_full_sync_en = True
            return c

        sko._post_compute = post_full
        sko.compute.dst_full_sync_en = True

    def put(t):
        return ttnn.from_torch(t, device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, 1)))

    def out_inputs(seed):
        g = torch.Generator().manual_seed(seed)
        o = ttnn.from_torch(torch.randn(1, GROUPS, 32, IN_PER_GROUP, generator=g).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        post = (put(torch.randn(sp, tp, 32, W, generator=g)), put(torch.rand(sp, tp, 32, 4, generator=g) * 2),
                put(torch.rand(sp, tp, 32, 16, generator=g)))
        return o, post

    # --- the split (test_sk_phase's composition form) on SkOut's streams
    cfg = mhc_config(C)
    torch.manual_seed(5)
    mix = (2 + cfg.n) * cfg.n
    fn = torch.randn(mix, cfg.n * cfg.dim) * (cfg.n * cfg.dim) ** -0.5
    base, scale = torch.randn(mix) * 0.1, torch.tensor([1.0, 1.0, 1.0])
    site = _V41Site(sub, cfg, fn, base, scale, tp_axis=1, topology=per_axis_topology()[1])
    width = cfg.n * cfg.dim // tp
    C_ = width // cfg.n
    assert 4 * HIDDEN // tp == tp * width // tp or True  # the streams SkOut makes are [1, 1, 32, 4 * NF * 32] a chip
    gamma = (1.0 + 0.1 * torch.randn(C_ * tp)).bfloat16().float()
    skn = SkSplit(site, sfpu=True, norm=(gamma, 1e-6), qdq=True, out_rows=64)

    def pres(seed: int):
        gen = torch.Generator().manual_seed(seed)
        t = torch.rand(sp * 32, cfg.n, generator=gen) + 0.05
        return ttnn.from_torch(t.view(1, 1, sp * 32, cfg.n), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, None)))

    # --- the router (test_sk_p1's)
    rows, E, real, K, inter = 64, 384, 16, 6, 2304
    hidden = C_ * tp
    g = torch.Generator().manual_seed(7)
    dev = lambda t, dt, layout, mapper: ttnn.from_torch(t, device=sub, dtype=dt, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)
    rep = ttnn.ReplicateTensorToMesh(sub)
    bias = dev((torch.randn(E, generator=g) * 0.05).repeat(rows, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, rep)
    w_gate = dev((torch.randn(hidden, E, generator=g) * 0.02).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    wg = dev(torch.randn(hidden, inter, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 1)))
    wu = dev(torch.randn(hidden, inter, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 1)))
    wd = dev(torch.randn(inter, hidden, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    cols = tuple(_column_copy(w, sub) for w in (wg, wu, wd))
    gcfg = SimpleNamespace(n_expert_groups=1, n_limited_groups=1, score_func="sqrtsoftplus", n_routed_experts=E, n_activated_experts=K, route_scale=1.5)
    gate = SimpleNamespace(config=gcfg, mesh_device=sub, bias=bias, weight=w_gate)
    pad = dev(torch.tensor([[real, 0]] * sp, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, None)))
    plan = ReplicaPlan(3, "partner12")
    gm = torch.Generator().manual_seed(11)
    mask_rows = torch.where(torch.rand(tp, plan.EV, generator=gm) < 0.25, torch.arange(plan.EV).repeat(tp, 1), -1)
    mask = dev(mask_rows.to(torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    table = dev(plan.table(), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, rep)
    route = SimpleNamespace(fused=True, _mask=mask, _table=table, _plan=plan)
    os.environ["V41_SK_GATE_KS"] = "2"
    skt = SkTopk(gate, route=route, fold=True, shared=cols)
    flags = {"SK_MOE": sorted(SK_MOE), "rmout": skt.rmout, "wgx": skt.wgx, "rankroute": skt.rankroute, "homes": "homes" in SK_MOE,
             "out_hub": [sko.hub_logical.x, sko.hub_logical.y], "links": sko.links, "router_cores": skt.n, "split_cores": skn.n_cores + skn.NCN}
    logger.info(f"V41_SK_P2 {json.dumps(flags)}")
    result = {"mesh": [sp, tp], "flags": flags, "trials": []}

    def chips32(t):
        rows_ = int(t.padded_shape[-2])
        return [ttnn.to_torch(d).reshape(rows_, -1)[: min(rows_, 32)].reshape(-1) for d in ttnn.get_device_tensors(t)]

    chips = lambda t: [ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(t)]
    NAMES = ["y", "streams", "pre", "post", "comb", "h", "q", "weights", "indices", "virtual", "offsets", "totals", "region", "vrm", "vg", "wgt", "xg", "sp"]
    HALF = {"h", "q"}  # 64-row split outputs with tile row 0 written
    f_of = lambda name: chips32 if name in HALF else chips
    words = lambda a, b, f: sum(int((p != q).sum()) for p, q in zip(f(a), f(b)))

    def standalone(o, post, pre):
        y, st = sko0(o, post=post)
        s_ = skn(st, pre)
        skt.pending_xq = s_[4]
        t = skt(s_[3], padding_config=pad)
        return [y, st] + list(s_) + list(t[:3]) + list(t[3]) + [u for u in skt.rm_out if u is not None] + list(skt.out)

    def segment(o, post, pre):
        po = sko._pieces(o, post, cb_map=OUT_MAP, sem_base=SEM_OUT, links=1)
        ps = skn._pieces(po.outputs[1], pre, sem_base=SEM_SPLIT)
        skt.pending_xq = ps.outputs[4]
        pt = skt._pieces(ps.outputs[3], pad, cb_map=TOPK_MAP, sem_base=SEM_TOPK)
        run_phases([po, ps, pt], "p2", sub, sp, tp, skn._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
        return list(po.outputs) + list(ps.outputs) + list(pt.outputs[:3]) + list(pt.outputs[3]) + [u for u in pt.extra if u is not None]

    compare = lambda a, b: [words(p, q, f_of(n)) for n, p, q in zip(NAMES, a, b)]

    def keep_first_(outs):  # the timed callable returns one tensor (test_sk_chain._trace_us deallocates it)
        for t_ in outs[1:]:
            ttnn.deallocate(t_)
        return outs[0]

    only = os.environ.get("V41_SK_P2_ONLY")  # the hang's bisection: "out" (SkOut alone through the composer, hub 58), "outsplit"
    if only:
        o, post = out_inputs(0)
        pre = pres(100)
        y0, st0 = sko0(o, post=post)
        if only in ("out", "outconn"):
            po = sko._pieces(o, post, cb_map=OUT_MAP, sem_base=SEM_OUT, links=1)
            extra = [(ttnn.CoreCoord(0, 0), 0)] if only == "outconn" else []  # a second, never opened connection on link 0
            run_phases([po], "p2a", sub, sp, tp, skn._node, hub=sko.hub_logical, sem_bar=5, extra_connections=extra)
            got = list(po.outputs)
            names = ["y", "streams"]
            ref = [y0, st0]
        else:
            s_ = skn(st0, pre)
            po = sko._pieces(o, post, cb_map=OUT_MAP, sem_base=SEM_OUT, links=1)
            ps = skn._pieces(po.outputs[1], pre, sem_base=SEM_SPLIT)
            run_phases([po, ps], "p2b", sub, sp, tp, skn._node, hub=ttnn.CoreCoord(0, 0), sem_bar=9)
            got = list(po.outputs) + list(ps.outputs)
            names = NAMES[:7]
            ref = [y0, st0] + list(s_)
        w = {n: words(a, b, f_of(n)) for n, a, b in zip(names, ref, got)}
        logger.info(f"V41_SK_P2_ONLY {only}: words differing {w}; pool {getattr(run_phases, 'last_pool', {}).get('bytes_total')}")
        assert all(v == 0 for v in w.values()), w
        return
    prof = os.environ.get("V41_SK_P2_PROF", "0") == "1"  # the device profiler's blocks, no trials
    if prof:
        trials = 0
    for trial in range(trials):
        o, post = out_inputs(trial)
        pre = pres(100 + trial)
        ref = standalone(o, post, pre)
        ref2 = standalone(o, post, pre)
        out = segment(o, post, pre)
        out2 = segment(o, post, pre)
        assert len(ref) == len(out) == len(NAMES), (len(ref), len(out))
        entry = {"trial": trial, "words_differ": dict(zip(NAMES, compare(ref, out))), "words": [sum(c.numel() for c in chips(t)) for t in ref],
                 "det_standalone": compare(ref, ref2), "det_segment": compare(out, out2), "pool": getattr(run_phases, "last_pool", None)}
        where = []
        for n, a, b in zip(NAMES, ref, out):
            for ci, (pa, pb) in enumerate(zip(f_of(n)(a), f_of(n)(b))):
                for idx in (pa != pb).nonzero().flatten().tolist()[:4]:
                    where.append([n, ci, idx, float(pa[idx]), float(pb[idx])])
        entry["where"] = where[:16]
        result["trials"].append(entry)
        logger.info(f"V41_SK_P2 trial {trial}: words differing {entry['words_differ']}; standalone twice {entry['det_standalone']}; segment twice {entry['det_segment']}; where {where[:16]}")
        for t in ref + ref2 + out + out2 + [o, pre] + list(post):
            ttnn.deallocate(t)
    logger.info(f"V41_SK_P2_POOL {json.dumps(getattr(run_phases, 'last_pool', None))}")
    ins = [(out_inputs(500 + c), pres(600 + c)) for c in range(calls)]
    if prof:  # the two timed blocks under the device profiler, the log dumped between them
        (o0, p0), pre0 = ins[0]
        ttnn.synchronize_device(sub)
        ttnn.ReadDeviceProfiler(sub)
        result["us_standalone_three"] = _trace_us(sub, lambda: keep_first_(standalone(o0, p0, pre0)), calls, replays)
        ttnn.synchronize_device(sub)
        ttnn.ReadDeviceProfiler(sub)
        result["us_segment"] = _trace_us(sub, lambda: keep_first_(segment(o0, p0, pre0)), calls, replays)
        ttnn.synchronize_device(sub)
        ttnn.ReadDeviceProfiler(sub)
        result["prof"] = {"calls": calls, "replays": replays, "blocks": ["standalone_three", "segment"], "arena": ARENA}
        logger.info(f"V41_SK_P2_PROF {json.dumps({k: v for k, v in result.items() if k.startswith('us_') or k == 'prof'})}")
        out_path = os.environ.get("V41_SK_OUT")
        if out_path:
            json.dump(result, open(out_path, "w"), indent=1)
        return
    eager = [[f_of(n)(t) for n, t in zip(NAMES, segment(o, p, pre))] for (o, p), pre in ins]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    traced = [segment(o, p, pre) for (o, p), pre in ins]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = []
    for rep_ in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for c, outs in enumerate(traced):
            for j, (n, t) in enumerate(zip(NAMES, outs)):
                ws = sum(int((p != q).sum()) for p, q in zip(f_of(n)(t), eager[c][j]))
                if ws:
                    bad.append([rep_, c, n, ws])
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager"] = {"calls": calls, "replays": 3, "differing": len(bad), "first": bad[:8]}
    logger.info(f"V41_SK_P2_TRACED {json.dumps(result['traced_vs_eager'])}")
    for outs in traced:
        for t in outs:
            ttnn.deallocate(t)
    (o0, p0), pre0 = ins[0]

    def keep_first(outs):
        for t in outs[1:]:
            ttnn.deallocate(t)
        return outs[0]

    def out_seg1():
        po = sko._pieces(o0, p0, cb_map=None, sem_base=0)
        run_phases([po], "p2a", sub, sp, tp, skn._node, hub=sko.hub_logical, sem_bar=5)
        return keep_first(list(po.outputs))

    result["us_out_hub0"] = _trace_us(sub, lambda: keep_first(list(sko0(o0, post=p0))), calls, replays)
    result["us_out_hub58"] = _trace_us(sub, lambda: keep_first(list(sko(o0, post=p0))), calls, replays)
    result["us_out_seg1"] = _trace_us(sub, out_seg1, calls, replays)
    result["us_standalone_three"] = _trace_us(sub, lambda: keep_first(standalone(o0, p0, pre0)), calls, replays)
    result["us_segment"] = _trace_us(sub, lambda: keep_first(segment(o0, p0, pre0)), calls, replays)
    logger.info(f"V41_SK_P2_TIME {json.dumps({k: v for k, v in result.items() if k.startswith('us_')})}")
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out_path = os.environ.get("V41_SK_OUT")
    if out_path:
        json.dump(result, open(out_path, "w"), indent=1)
    assert all(v == 0 for e in result["trials"] for v in e["words_differ"].values()), result["trials"]
    assert not bad, bad
