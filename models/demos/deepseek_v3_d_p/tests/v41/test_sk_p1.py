# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""P1 of the phase framework: the FFN site's SkSplit
(the norm, the FP8 QDQ, the 64-row tile) then SkTopk (the route program: the gate fold, the shared expert, and rmout,
wgx, fixed, homes as V41_SK_MOE says) as the two phases of ONE program (tt/v41/sk_phase.py run_phases) against the
two standalone programs, every output word for word on every chip, eager and traced; the traced time of the segment
against the two programs. The split is test_sk_phase's composition form, the router test_sk_shared's synthetic one."""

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
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import _column_copy
from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import SkSplit
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SK_MOE, SkTopk
from models.demos.deepseek_v3_d_p.tt.v41.sk_phase import run_phases

# the router's CBs after the split's 0..36: the router cores' 17 (0..15, 27) and the shared rows' 11 (16..26), the latter
# on their own cores, so both start at 37
TOPK_CB_MAP = {i: 37 + j for j, i in enumerate(list(range(16)) + [27])}
TOPK_CB_MAP.update({i: 37 + (i - 16) for i in range(16, 27)})
SPLIT_SEMS, TOPK_SEMS, SEM_BAR = 0, 3, 9  # the split's window [0, 3), the router's [3, 9), the barrier 9 and 10


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_p1(mesh_device, device_params):
    trials = int(os.environ.get("V41_SK_TRIALS", 3))
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 6))
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    # --- the split: test_sk_phase's composition form
    cfg = mhc_config(C)
    torch.manual_seed(5)
    mix = (2 + cfg.n) * cfg.n
    fn = torch.randn(mix, cfg.n * cfg.dim) * (cfg.n * cfg.dim) ** -0.5
    base, scale = torch.randn(mix) * 0.1, torch.tensor([1.0, 1.0, 1.0])
    site = _V41Site(sub, cfg, fn, base, scale, tp_axis=1, topology=per_axis_topology()[1])
    width = cfg.n * cfg.dim // tp
    C_ = width // cfg.n
    gamma = (1.0 + 0.1 * torch.randn(C_ * tp)).bfloat16().float()
    eps = 1e-6
    skn = SkSplit(site, sfpu=True, norm=(gamma, eps), qdq=True, out_rows=64)

    def streams(seed: int):
        gen = torch.Generator().manual_seed(seed)
        t = torch.randn(sp * 32, tp * width, generator=gen)
        return ttnn.from_torch(t.view(1, 1, sp * 32, tp * width), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, 3)))

    def pres(seed: int):
        gen = torch.Generator().manual_seed(seed)
        t = torch.rand(sp * 32, cfg.n, generator=gen) + 0.05
        return ttnn.from_torch(t.view(1, 1, sp * 32, cfg.n), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, None)))

    # --- the router: test_sk_shared's synthetic gate, route and shared weights on the split's h (64 rows, C_ wide a chip)
    rows, E, real, K, inter = 64, 384, 16, 6, 2304
    hidden = C_ * tp
    g = torch.Generator().manual_seed(7)
    dev = lambda t, dt, layout, mapper, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t, device=sub, dtype=dt, layout=layout, memory_config=mc, mesh_mapper=mapper
    )
    rep = ttnn.ReplicateTensorToMesh(sub)
    bias = dev((torch.randn(E, generator=g) * 0.05).repeat(rows, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, rep)
    w_gate = dev((torch.randn(hidden, E, generator=g) * 0.02).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                 ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    shard_cols = ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 1))
    shard_rows = ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0))
    wg = dev(torch.randn(hidden, inter, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, shard_cols)
    wu = dev(torch.randn(hidden, inter, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, shard_cols)
    wd = dev(torch.randn(inter, hidden, generator=g) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, shard_rows)
    cols = tuple(_column_copy(w, sub) for w in (wg, wu, wd))
    gcfg = SimpleNamespace(n_expert_groups=1, n_limited_groups=1, score_func="sqrtsoftplus", n_routed_experts=E,
                           n_activated_experts=K, route_scale=1.5)
    gate = SimpleNamespace(config=gcfg, mesh_device=sub, bias=bias, weight=w_gate)
    pad = dev(torch.tensor([[real, 0]] * sp, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
              ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, None)))
    plan = ReplicaPlan(3, "partner12")
    gm = torch.Generator().manual_seed(11)
    mask_rows = torch.where(torch.rand(tp, plan.EV, generator=gm) < 0.25, torch.arange(plan.EV).repeat(tp, 1), -1)
    mask = dev(mask_rows.to(torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    table = dev(plan.table(), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, rep)
    route = SimpleNamespace(fused=True, _mask=mask, _table=table, _plan=plan)
    os.environ["V41_SK_GATE_KS"] = "2"
    skt = SkTopk(gate, route=route, fold=True, shared=cols)
    flags = {"SK_MOE": sorted(SK_MOE), "rmout": skt.rmout, "wgx": skt.wgx, "rankroute": skt.rankroute, "homes": "homes" in SK_MOE,
             "router_cores": skt.n, "shared_rows": [skt.Y0, skt.Y0 + 4], "split_cores": skn.n_cores + skn.NCN, "C": C_, "KT": skt.KT}
    logger.info(f"V41_SK_P1 {json.dumps(flags)}")
    result = {"mesh": [sp, tp], "flags": flags, "trials": []}

    def chips32(t):  # a 64-row split output has its tile row 0 written only
        rows_ = int(t.padded_shape[-2])
        return [ttnn.to_torch(d).reshape(rows_, -1)[: min(rows_, 32)].reshape(-1) for d in ttnn.get_device_tensors(t)]

    chips = lambda t: [ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(t)]
    words = lambda a, b, f: sum(int((p != q).sum()) for p, q in zip(f(a), f(b)))
    NAMES = ["pre", "post", "comb", "h", "q", "weights", "indices", "virtual", "offsets", "totals", "region", "vrm", "vg", "wgt", "xg", "sp"]

    def standalone(x, pre):
        o = skn(x, pre)
        skt.pending_xq = o[4]
        t = skt(o[3], padding_config=pad)
        return list(o) + list(t[:3]) + list(t[3]) + [u for u in skt.rm_out if u is not None] + list(skt.out)

    def segment(x, pre):
        ps = skn._pieces(x, pre, sem_base=SPLIT_SEMS)
        skt.pending_xq = ps.outputs[4]
        pt = skt._pieces(ps.outputs[3], pad, cb_map=TOPK_CB_MAP, sem_base=TOPK_SEMS)
        run_phases([ps, pt], "p1", sub, sp, tp, skn._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
        return list(ps.outputs) + list(pt.outputs[:3]) + list(pt.outputs[3]) + [u for u in pt.extra if u is not None]

    def compare(a, b):
        return [words(p, q, chips32 if j < 5 else chips) for j, (p, q) in enumerate(zip(a, b))]

    for trial in range(trials):
        x, pre = streams(10 * trial), pres(100 + 10 * trial)
        ref = standalone(x, pre)
        ref2 = standalone(x, pre)
        out = segment(x, pre)
        out2 = segment(x, pre)
        assert len(ref) == len(out) == len(NAMES), (len(ref), len(out))
        w = compare(ref, out)
        entry = {"trial": trial, "words_differ": dict(zip(NAMES, w)), "words": [sum(c.numel() for c in chips(t)) for t in ref],
                 "det_standalone": compare(ref, ref2), "det_segment": compare(out, out2)}
        where = []
        for j, (a, b) in enumerate(zip(ref, out)):
            f = chips32 if j < 5 else chips
            for ci, (pa, pb) in enumerate(zip(f(a), f(b))):
                for idx in (pa != pb).nonzero().flatten().tolist()[:4]:
                    where.append([NAMES[j], ci, idx, float(pa[idx]), float(pb[idx])])
        entry["where"] = where[:16]
        result["trials"].append(entry)
        logger.info(f"V41_SK_P1 trial {trial}: words differing {entry['words_differ']}; standalone twice {entry['det_standalone']}; segment twice {entry['det_segment']}; where {where[:16]}")
        for t in ref + ref2 + out + out2 + [x, pre]:
            ttnn.deallocate(t)
    # eager against traced: the segment captured once a call and replayed
    ins = [(streams(500 + c), pres(600 + c)) for c in range(calls)]
    eager = [[chips(t) for t in segment(x, p)] for x, p in ins]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    traced = [segment(x, p) for x, p in ins]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = []
    for rep in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for c, outs in enumerate(traced):
            for j, t in enumerate(outs):
                f = chips32 if j < 5 else chips
                ws = sum(int((p != q).sum()) for p, q in zip(f(t), [e.reshape(int(t.padded_shape[-2]), -1)[: min(int(t.padded_shape[-2]), 32)].reshape(-1) if j < 5 else e for e in eager[c][j]]))
                if ws:
                    bad.append([rep, c, NAMES[j], ws])
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager"] = {"calls": calls, "replays": 3, "differing": len(bad), "first": bad[:8]}
    logger.info(f"V41_SK_P1_TRACED {json.dumps(result['traced_vs_eager'])}")
    for outs in traced:
        for t in outs:
            ttnn.deallocate(t)
    x0, p0 = ins[0]

    def keep_first(outs):
        for t in outs[1:]:
            ttnn.deallocate(t)
        return outs[0]

    def split_only():
        return keep_first(list(skn(x0, p0)))

    def topk_only():
        o = skn(x0, p0)
        skt.pending_xq = o[4]
        t = skt(o[3], padding_config=pad)
        for u in list(o) + list(t[1:3]) + list(t[3]) + [u for u in skt.rm_out if u is not None] + list(skt.out):
            ttnn.deallocate(u)
        return t[0]

    def split_seg1():  # the split alone through the composer (one phase, the kernels seg_p0a_*)
        ps = skn._pieces(x0, p0, sem_base=SPLIT_SEMS)
        run_phases([ps], "p0a", sub, sp, tp, skn._node, hub=ttnn.CoreCoord(0, 0), sem_bar=3)
        return keep_first(list(ps.outputs))

    def topk_seg1():  # the router alone through the composer (one phase, seg_p1a_*), on the standalone split's h and q
        o = skn(x0, p0)
        skt.pending_xq = o[4]
        pt = skt._pieces(o[3], pad, sem_base=0)
        run_phases([pt], "p1a", sub, sp, tp, skn._node, hub=skt._out_logical(), sem_bar=6)
        for u in list(o) + list(pt.outputs[1:3]) + list(pt.outputs[3]) + [u for u in pt.extra if u is not None]:
            ttnn.deallocate(u)
        return pt.outputs[0]

    result["us_split"] = _trace_us(sub, split_only, calls, replays)
    result["us_split_seg1"] = _trace_us(sub, split_seg1, calls, replays)
    result["us_split_then_topk_seg1"] = _trace_us(sub, topk_seg1, calls, replays)
    result["us_standalone_pair"] = _trace_us(sub, lambda: keep_first(standalone(x0, p0)), calls, replays)
    result["us_segment"] = _trace_us(sub, lambda: keep_first(segment(x0, p0)), calls, replays)
    result["us_split_then_topk_keep_weights"] = _trace_us(sub, topk_only, calls, replays)
    logger.info(f"V41_SK_P1_TIME {json.dumps({k: v for k, v in result.items() if k.startswith('us_')})}")
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out_path = os.environ.get("V41_SK_OUT")
    if out_path:
        json.dump(result, open(out_path, "w"), indent=1)
    assert all(v == 0 for e in result["trials"] for v in e["words_differ"].values()), result["trials"]
    assert not bad, bad
