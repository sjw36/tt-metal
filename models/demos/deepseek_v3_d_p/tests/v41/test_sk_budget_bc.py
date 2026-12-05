# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The L1, index and semaphore budget of segments B and C together (the
arena; a whole-layer budget probe): the five pieces built as test_sk_p2 and test_sk_c
build them (SkOut with post, SkSplit, SkTopk, SkEpFfn, SkMoeTail), then, with no program run: (1) the CB indices every
core would need with the probes' maps (B's 62 on the hub core plus C's 30: over 64, the question); (2) a re-indexing by
class, each phase's CBs given indices other phases' CBs of the same (format, page) hold on the same cores (one class an
index a core, as the pool requires), and the composer's pool on the re-indexed specs: the regions, the L1 a core, the
indices a core; (3) the program semaphore ids a core under a five-window plan with the connection cores' three. Opens the
devices (the pieces allocate their outputs); runs no kernel."""
import json
import os
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.v41.sk_seg import ARENA
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_c import EPC, GROWS, INTER, K, NTRIPLE, ROWS_D, TAIL_MAP
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_c import E as E_C
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_c import H as H_C
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_p2 import GROUPS, HIDDEN, IN_PER_GROUP, OUT_HUB, OUT_MAP, RANK, TOPK_MAP
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.v41 import sk_phase
from models.demos.deepseek_v3_d_p.tt.v41.expert_replica import ReplicaPlan
from models.demos.deepseek_v3_d_p.tt.v41.mhc import _V41Site, mhc_config
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkOut, _column_copy
from models.demos.deepseek_v3_d_p.tt.v41.sk_ep import SkEpFfn
from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import SkSplit
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SK_MOE, SkMoeTail, SkTopk

# the five windows of a layer's B then C, 16 ids a core: SkOut [0, 5), the split [5, 8), the router [8, 14), the FFN [0, 7)
# (two phases after SkOut: zeroed), the tail [7, 14) (two after the router: zeroed), the barrier 14 and 15; the loop's
# wrap-around (the tail then the next layer's SkOut, [7, 14) then [0, 5)) is disjoint
WINDOWS = {"out": 0, "split": 5, "router": 8, "ffn": 0, "tail": 7}
SEM_BAR = 14
NAMES = ["out", "split", "router", "ffn", "tail"]


def _cores(crs) -> frozenset:
    return frozenset(sk_phase._cores_of(crs))


BIG = int(os.environ.get("V41_SK_BUDGET_BIG", "3"))  # the N largest CBs of a phase take indices of their own (the arena's)


def _reindex(specs_by_phase: list, big: int = BIG) -> tuple:
    """a class-based re-indexing, chip-wide: every (format, page) class owns a list of indices; a phase's CBs of a class
    take that class's indices in order (its first CB the class's first index, and so on, the list growing when a phase
    has more CBs of the class than any before), so an index means one class on every core of the program, which is the
    pool's rule ("one class an index"); within a phase two CBs never share an index"""
    owners = {}  # class -> [indices]
    maps = []
    next_free = 0
    per_core = defaultdict(set)
    for specs in specs_by_phase:
        m, taken = {}, defaultdict(int)  # class -> how many of its indices this phase has used
        for rank, s in enumerate(sorted(specs, key=lambda s: -s["total"])):
            cores = _cores(s["cores"])
            for pos, (old, f, pg) in enumerate(zip(s["idx"], s["fmt"], s["page"])):
                if old in m:
                    continue
                # a descriptor of several indices (the split's cb_x / cb_xsq pair) is one region in the pool, so its indices
                # must home together: its class carries the descriptor's arity and the index's position in it
                cls = (str(f), int(pg)) if len(s["idx"]) == 1 else (str(f), int(pg), len(s["idx"]), pos)
                if rank < big and len(s["idx"]) == 1:  # the arena's: the phase's largest CBs on indices of their own, so the
                    # pool's least-cost join stacks them into the largest regions other phases opened (an index shared by
                    # class pinned a big CB to a small CB's region, 2.04 MB a core)
                    cls = ("big", len(owners))
                lst = owners.setdefault(cls, [])
                n = taken[cls]
                if n == len(lst):
                    assert next_free < 64, ("64 indices", cls)
                    lst.append(next_free)
                    next_free += 1
                m[old] = lst[n]
                taken[cls] = n + 1
                for c in cores:
                    per_core[c].add(lst[n])
        maps.append(m)
    return maps, {c: len(v) for c, v in per_core.items()}, {" ".join(str(x) for x in k): len(v) for k, v in owners.items()}, next_free


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_budget_bc(mesh_device, device_params):
    os.environ.setdefault("V41_EP_FFN_NOC", "split")
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    assert {"tail", "ep", "epx", "xs", "pre", "gate", "shared"} <= SK_MOE, sorted(SK_MOE)
    rep = ttnn.ReplicateTensorToMesh(sub)
    dev = lambda t, dt, layout, mapper: ttnn.from_torch(t, device=sub, dtype=dt, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)  # noqa: E731
    # --- B's pieces, test_sk_p2's builders
    torch.manual_seed(309)
    W = 4 * HIDDEN // tp
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, dim))  # noqa: E731
    wo_a = ttnn.from_torch(torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1))
    wo_b = ttnn.from_torch(torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2))
    out_hub = int(os.environ.get("V41_SK_BUDGET_OUT_HUB", "119"))  # the FFN's x hub core (11, 9) = 119; 58 is the earlier one
    recv_dram = os.environ.get("V41_SK_BUDGET_RECV_DRAM", "1") == "1"  # the hub's receive area in DRAM
    sko = SkOut(_column_copy(wo_a, sub), _column_copy(wo_b, sub), sub, tp=tp, hub_index=out_hub, recv_dram=recv_dram)
    put = lambda t: ttnn.from_torch(t, device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, 1)))  # noqa: E731
    g = torch.Generator().manual_seed(1)
    o = ttnn.from_torch(torch.randn(1, GROUPS, 32, IN_PER_GROUP, generator=g).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    post = (put(torch.randn(sp, tp, 32, W, generator=g)), put(torch.rand(sp, tp, 32, 4, generator=g) * 2), put(torch.rand(sp, tp, 32, 16, generator=g)))
    cfg = mhc_config(C)
    torch.manual_seed(5)
    mix = (2 + cfg.n) * cfg.n
    fn = torch.randn(mix, cfg.n * cfg.dim) * (cfg.n * cfg.dim) ** -0.5
    base, scale = torch.randn(mix) * 0.1, torch.tensor([1.0, 1.0, 1.0])
    site = _V41Site(sub, cfg, fn, base, scale, tp_axis=1, topology=per_axis_topology()[1])
    width = cfg.n * cfg.dim // tp
    C_ = width // cfg.n
    gamma = (1.0 + 0.1 * torch.randn(C_ * tp)).bfloat16().float()
    skn = SkSplit(site, sfpu=True, norm=(gamma, 1e-6), qdq=True, out_rows=64)
    pre = ttnn.from_torch((torch.rand(sp * 32, cfg.n, generator=g) + 0.05).view(1, 1, sp * 32, cfg.n), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, None)))
    rows, E, real, Kr, inter = 64, 384, 16, 6, 2304
    hidden = C_ * tp
    g7 = torch.Generator().manual_seed(7)
    bias = dev((torch.randn(E, generator=g7) * 0.05).repeat(rows, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, rep)
    w_gate = dev((torch.randn(hidden, E, generator=g7) * 0.02).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    wg = dev(torch.randn(hidden, inter, generator=g7) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 1)))
    wu = dev(torch.randn(hidden, inter, generator=g7) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 1)))
    wd = dev(torch.randn(inter, hidden, generator=g7) * 0.02, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 0)))
    cols = tuple(_column_copy(w, sub) for w in (wg, wu, wd))
    gcfg = SimpleNamespace(n_expert_groups=1, n_limited_groups=1, score_func="sqrtsoftplus", n_routed_experts=E, n_activated_experts=Kr, route_scale=1.5)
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
    po = sko._pieces(o, post, cb_map=OUT_MAP, sem_base=WINDOWS["out"], links=1)
    ps = skn._pieces(po.outputs[1], pre, sem_base=WINDOWS["split"])
    skt.pending_xq = ps.outputs[4]
    pt = skt._pieces(ps.outputs[3], pad, cb_map=TOPK_MAP, sem_base=WINDOWS["router"])
    # --- C's pieces, test_sk_c's builders
    shard_c = ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, 1))
    gw = torch.Generator().manual_seed(344)
    triples = []
    for _ in range(NTRIPLE):
        g_ = dev(torch.randn(1, 1, H_C, INTER, generator=gw) * 0.02, ttnn.bfloat4_b, ttnn.TILE_LAYOUT, rep)
        u_ = dev(torch.randn(1, 1, H_C, INTER, generator=gw) * 0.02, ttnn.bfloat4_b, ttnn.TILE_LAYOUT, rep)
        d_ = dev(torch.randn(1, 1, INTER, H_C, generator=gw) * 0.02, ttnn.bfloat4_b, ttnn.TILE_LAYOUT, rep)
        triples.append((g_, u_, d_))
    tab = torch.zeros(sp, tp, 1, EPC, dtype=torch.int32)
    for r in range(sp):
        for c in range(tp):
            tab[r, c, 0] = torch.arange(EPC) + (r * tp + c) * EPC
    etable = dev(tab, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, shard_c)
    routed = SimpleNamespace(gate_projs=[triples[l % NTRIPLE][0] for l in range(EPC)], up_projs=[triples[l % NTRIPLE][1] for l in range(EPC)],
                             down_projs=[triples[l % NTRIPLE][2] for l in range(EPC)], global_expert_idx_table=etable, experts_per_chip=EPC)
    ffn = SkEpFfn(routed, sub, H_C, EPC, E_C, ROWS_D, stationary=(sp, GROWS))
    tail = SkMoeTail(sub, tp, H_C)
    x_rm = dev(torch.zeros(ROWS_D, H_C), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, rep)
    region = dev(torch.zeros(sp, tp, 1, E_C, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, shard_c)
    L = 16
    gc = torch.Generator().manual_seed(21)
    ids = torch.full((sp, tp, GROWS, K), E_C, dtype=torch.int32)
    wts = torch.zeros(sp, tp, GROWS, K)
    for r in range(sp):
        for c in range(tp):
            for t_ in range(L):
                e = torch.randperm(E_C, generator=gc)[:K]
                ids[r, c, t_] = e
                ids[r, c, 32 + t_] = e
                wv = torch.rand(K, generator=gc) * 0.9 + 0.1
                wts[r, c, t_] = wv
                wts[r, c, 32 + t_] = wv
    gat = torch.zeros(sp, tp, sp * GROWS, K, dtype=torch.int32)
    wg_ = torch.zeros(sp, tp, sp * GROWS, K)
    cnt = torch.zeros(sp, tp, 1, E_C, dtype=torch.int32)
    for c in range(tp):
        col_ids = torch.cat([ids[h, c] for h in range(sp)], 0)
        col_w = torch.cat([wts[h, c] for h in range(sp)], 0)
        counts = torch.bincount(col_ids[col_ids < E_C].flatten(), minlength=E_C + 1)[:E_C]
        for r in range(sp):
            gat[r, c] = col_ids
            wg_[r, c] = col_w
            cnt[r, c, 0] = counts
    xg_t = torch.zeros(sp, tp, 2 * 32, H_C)
    xg_t[:, :, :L] = torch.randn(sp, tp, L, H_C, generator=gc)
    WC = 4 * H_C // tp
    t = {"gathered": dev(gat, ttnn.uint16, ttnn.TILE_LAYOUT, shard_c), "wg": dev(wg_, ttnn.bfloat16, ttnn.TILE_LAYOUT, shard_c),
         "counts": dev(cnt, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, shard_c), "xg": dev(xg_t, ttnn.bfloat16, ttnn.TILE_LAYOUT, shard_c),
         "shared": dev(torch.randn(sp, tp, 32, H_C, generator=gc), ttnn.bfloat16, ttnn.TILE_LAYOUT, shard_c),
         "res": dev(torch.randn(sp, tp, 32, WC, generator=gc), ttnn.float32, ttnn.TILE_LAYOUT, shard_c),
         "pst": dev(torch.rand(sp, tp, 32, 4, generator=gc) * 2, ttnn.float32, ttnn.TILE_LAYOUT, shard_c),
         "cmb": dev(torch.rand(sp, tp, 32, 16, generator=gc), ttnn.float32, ttnn.TILE_LAYOUT, shard_c)}
    pf = ffn._pieces(x_rm, t["counts"], region, t["gathered"], t["wg"], t["xg"], sem_base=WINDOWS["ffn"], hub_role=True, sparse_sems=True)
    ptl = tail._pieces(pf.outputs[0], pf.outputs[0], t["gathered"], pf.outputs[0], t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(pf.outputs[0], t["gathered"], E_C),
                       cb_map=TAIL_MAP, sem_base=WINDOWS["tail"], hub_role=True, sparse_sems=True)
    pieces = [po, ps, pt, pf, ptl]
    result = {"mesh": [sp, tp], "windows": WINDOWS, "sem_bar": SEM_BAR, "out_hub": [sko.hub_logical.x, sko.hub_logical.y], "recv_dram": recv_dram, "ffn_x_hub": [ffn.xh_logical.x, ffn.xh_logical.y]}
    if os.environ.get("V41_SK_BC_TWO", "0") == "1":
        # the layer's five programs against B and C as two
        # programs, traced, so the record knows what a per-layer program boundary costs on this tree; the words of the
        # tail's outputs between the two forms
        from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us

        calls, replays = int(os.environ.get("V41_SK_CALLS", 4)), int(os.environ.get("V41_SK_REPLAYS", 20))

        def keep(outs, first):
            for u in outs:
                if u is not None and u is not first:
                    ttnn.deallocate(u)
            return first

        def five():
            y, st = sko(o, post=post)
            sp_ = skn(st, pre)
            skt.pending_xq = sp_[4]
            tw = skt(sp_[3], padding_config=pad)
            out = ffn(x_rm, t["counts"], region, t["gathered"], t["wg"], xg=t["xg"])
            y2, st2 = tail(out, out, t["gathered"], out, t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(out, t["gathered"], E_C))
            return keep([y, st] + list(sp_) + list(tw[:3]) + list(tw[3]) + [u for u in skt.rm_out if u is not None] + list(skt.out) + [out, st2], y2)

        def seg_b():
            po2 = sko._pieces(o, post, cb_map=None if ARENA else OUT_MAP, sem_base=WINDOWS["out"], links=1)  # the arena takes no map
            ps2 = skn._pieces(po2.outputs[1], pre, sem_base=WINDOWS["split"])
            skt.pending_xq = ps2.outputs[4]
            pt2 = skt._pieces(ps2.outputs[3], pad, cb_map=None if ARENA else TOPK_MAP, sem_base=WINDOWS["router"])
            sk_phase.run_phases([po2, ps2, pt2], "p2", sub, sp, tp, skn._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
            return keep(list(po2.outputs) + list(ps2.outputs) + list(pt2.outputs[1:3]) + list(pt2.outputs[3]) + [u for u in pt2.extra if u is not None], pt2.outputs[0])

        def seg_c():
            pf2 = ffn._pieces(x_rm, t["counts"], region, t["gathered"], t["wg"], t["xg"], sem_base=WINDOWS["ffn"], hub_role=True, sparse_sems=True)
            ptl2 = tail._pieces(pf2.outputs[0], pf2.outputs[0], t["gathered"], pf2.outputs[0], t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(pf2.outputs[0], t["gathered"], E_C),
                                cb_map=None if ARENA else TAIL_MAP, sem_base=WINDOWS["tail"], hub_role=True, sparse_sems=True)
            sk_phase.run_phases([pf2, ptl2], "c", sub, sp, tp, tail._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
            return keep([pf2.outputs[0], ptl2.outputs[1]], ptl2.outputs[0])

        def two():
            b = seg_b()
            ttnn.deallocate(b)
            return seg_c()

        def bst():  # the model's form, segment B then the standalone FFN and tail
            b = seg_b()
            ttnn.deallocate(b)
            out = ffn(x_rm, t["counts"], region, t["gathered"], t["wg"], xg=t["xg"])
            y2, st2 = tail(out, out, t["gathered"], out, t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(out, t["gathered"], E_C))
            return keep([out, st2], y2)

        ONE = os.environ.get("V41_SK_BC_ONE", "0") == "1"  # B and C as ONE program, the five phases through the composer

        def one():
            po3 = sko._pieces(o, post, cb_map=None if ARENA else OUT_MAP, sem_base=WINDOWS["out"], links=1)
            ps3 = skn._pieces(po3.outputs[1], pre, sem_base=WINDOWS["split"])
            skt.pending_xq = ps3.outputs[4]
            pt3 = skt._pieces(ps3.outputs[3], pad, cb_map=None if ARENA else TOPK_MAP, sem_base=WINDOWS["router"])
            pf3 = ffn._pieces(x_rm, t["counts"], region, t["gathered"], t["wg"], t["xg"], sem_base=WINDOWS["ffn"], hub_role=True, sparse_sems=True)
            ptl3 = tail._pieces(pf3.outputs[0], pf3.outputs[0], t["gathered"], pf3.outputs[0], t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(pf3.outputs[0], t["gathered"], E_C),
                                cb_map=None if ARENA else TAIL_MAP, sem_base=WINDOWS["tail"], hub_role=True, sparse_sems=True)
            sk_phase.run_phases([po3, ps3, pt3, pf3, ptl3], "bc", sub, sp, tp, tail._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
            return keep(list(po3.outputs) + list(ps3.outputs) + list(pt3.outputs[1:3]) + list(pt3.outputs[3]) + [u for u in pt3.extra if u is not None]
                        + [pf3.outputs[0], ptl3.outputs[1]], ptl3.outputs[0])

        if os.environ.get("V41_SK_BC_WPF", "0") == "1":  # the wo_a overlap probe (tt/v41/sk_wpf.py)
            import statistics
            import time

            from models.demos.deepseek_v3_d_p.tt.v41.sk_wpf import WpfPlan

            assert ARENA, "the overlap needs the arena (V41_SK_CBS=arena): one CB base in both programs"
            prof = os.environ.get("V41_SK_BC_PROF", "0") == "1"

            def keep2(outs, kept):
                for u in outs:
                    if u is not None and not any(u is k for k in kept):
                        ttnn.deallocate(u)
                return kept

            tag = ttnn.create_global_semaphore(sub, sko.cores, 0)
            tag_addr = ttnn.get_global_semaphore_address(tag)
            po_l = sko._pieces(o, post, cb_map=None, sem_base=WINDOWS["out"], links=1, wres_tag=tag_addr)
            pf_l = ffn._pieces(x_rm, t["counts"], region, t["gathered"], t["wg"], t["xg"], sem_base=WINDOWS["ffn"], hub_role=True, sparse_sems=True)
            ptl_l = tail._pieces(pf_l.outputs[0], pf_l.outputs[0], t["gathered"], pf_l.outputs[0], t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(pf_l.outputs[0], t["gathered"], E_C),
                                 cb_map=None, sem_base=WINDOWS["tail"], hub_role=True, sparse_sems=True)
            wplan = WpfPlan(sko, po_l, ptl_l, tail, tag_addr)
            keep2(list(po_l.outputs) + [pf_l.outputs[0]] + list(ptl_l.outputs), [])
            wr = {"calls": calls, "replays": replays, "tag": tag_addr, "plan": wplan.summary}
            logger.info(f"V41_SK_WPF plan {json.dumps({k: v for k, v in wplan.summary.items() if k != 'tail_extents'})}")
            logger.info(f"V41_SK_WPF tail extents {json.dumps(wplan.summary['tail_extents'])}")

            def seg_b_k(wres):
                po2 = sko._pieces(o, post, cb_map=None, sem_base=WINDOWS["out"], links=1, wres_tag=tag_addr if wres else 0)
                ps2 = skn._pieces(po2.outputs[1], pre, sem_base=WINDOWS["split"])
                skt.pending_xq = ps2.outputs[4]
                pt2 = skt._pieces(ps2.outputs[3], pad, cb_map=None, sem_base=WINDOWS["router"])
                sk_phase.run_phases([po2, ps2, pt2], "p2", sub, sp, tp, skn._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
                kept = [po2.outputs[0], po2.outputs[1], pt2.outputs[0]]
                return keep2(list(ps2.outputs) + list(pt2.outputs[1:3]) + list(pt2.outputs[3]) + [u for u in pt2.extra if u is not None], kept)

            def seg_c_k(wpf):
                pf2 = ffn._pieces(x_rm, t["counts"], region, t["gathered"], t["wg"], t["xg"], sem_base=WINDOWS["ffn"], hub_role=True, sparse_sems=True)
                ptl2 = tail._pieces(pf2.outputs[0], pf2.outputs[0], t["gathered"], pf2.outputs[0], t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(pf2.outputs[0], t["gathered"], E_C),
                                    cb_map=None, sem_base=WINDOWS["tail"], hub_role=True, sparse_sems=True)
                sk_phase.run_phases([pf2, ptl2] + ([wplan.pieces()] if wpf else []), "cw" if wpf else "c", sub, sp, tp, tail._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
                return keep2([pf2.outputs[0], ptl2.outputs[1]], [ptl2.outputs[0]])

            def two_k(wpf):  # [SkOut y, SkOut streams, the router's first output, the tail's y]
                return seg_b_k(wpf) + seg_c_k(wpf)

            def five_k():
                y, st = sko(o, post=post)
                sp_ = skn(st, pre)
                skt.pending_xq = sp_[4]
                tw = skt(sp_[3], padding_config=pad)
                out = ffn(x_rm, t["counts"], region, t["gathered"], t["wg"], xg=t["xg"])
                y2, st2 = tail(out, out, t["gathered"], out, t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(out, t["gathered"], E_C))
                return keep2(list(sp_) + list(tw[:3]) + list(tw[3]) + [u for u in skt.rm_out if u is not None] + list(skt.out) + [out, st2], [y, st, None, y2])

            def bits(x):
                x = x.contiguous()
                if x.dtype in (torch.bfloat16, torch.float16):
                    return x.view(torch.int16)
                if x.dtype == torch.float32:
                    return x.view(torch.int32)
                return x

            def words(a, b):  # bit for bit (a NaN equal to itself)
                return sum(int((bits(ttnn.to_torch(x).reshape(-1)) != bits(ttnn.to_torch(y).reshape(-1))).sum()) for x, y in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)))

            def read(o4, ref, ctl):
                return {"skout_y_vs_five": words(o4[0], ref[0]), "skout_streams_vs_five": words(o4[1], ref[1]), "tail_y_vs_five": words(o4[3], ref[3]),
                        "router_out0_vs_two": words(o4[2], ctl[2])}

            # the words, eagerly: the five, the unmodified two programs, then three calls of the overlap form after a tag reset
            # (the first finds no tag and reads its weights itself; the second and third find the previous C's)
            ttnn.reset_global_semaphore_value(tag, 0)
            ref = five_k()
            ctl = two_k(False)
            ex = {"two_vs_five": read(ctl, ref, ctl)}
            logger.info(f"V41_SK_WPF words two_vs_five {json.dumps(ex['two_vs_five'])}")
            ttnn.reset_global_semaphore_value(tag, 0)
            for c in range(3):
                w = two_k(True)
                ttnn.synchronize_device(sub)
                ex[f"wpf_call{c + 1}"] = read(w, ref, ctl)
                logger.info(f"V41_SK_WPF words wpf_call{c + 1} {json.dumps(ex[f'wpf_call{c + 1}'])}")
                keep2(w, [])
            wr["eager"] = ex

            def trace_keep(fn):  # test_sk_chain._trace_us, the outputs of the last replay kept for the words
                for _ in range(2):
                    keep2(fn(), [])
                ttnn.synchronize_device(sub)
                tid = ttnn.begin_trace_capture(sub, cq_id=0)
                outs = [fn() for _ in range(calls)]
                ttnn.end_trace_capture(sub, tid, cq_id=0)
                ttnn.synchronize_device(sub)
                times = []
                for _ in range(replays):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(sub)
                    times.append((time.perf_counter() - t0) / calls * 1e6)
                ttnn.release_trace(sub, tid)
                return {"best": round(min(times), 1), "median": round(statistics.median(times), 1), "max": round(max(times), 1)}, outs

            for name, wpf in (("us_two_programs", False), ("us_two_wpf", True)):
                if prof:
                    ttnn.synchronize_device(sub)
                    ttnn.ReadDeviceProfiler(sub)
                ttnn.reset_global_semaphore_value(tag, 0)
                tm, outs = trace_keep(lambda wpf=wpf: two_k(wpf))
                wr[name] = tm
                wr[f"words_{name}"] = {}
                for c, o4 in enumerate(outs):
                    wr[f"words_{name}"][f"call{c + 1}"] = read(o4, ref, ctl)
                    keep2(o4, [])
                logger.info(f"V41_SK_WPF {name} {json.dumps(tm)} words {json.dumps(wr[f'words_{name}'])}")
            if prof:
                ttnn.synchronize_device(sub)
                ttnn.ReadDeviceProfiler(sub)
            keep2(ref + ctl, [])
            result["wpf"] = wr
            logger.info(f"V41_SK_WPF {json.dumps({k: v for k, v in wr.items() if k != 'plan'})}")
            out_p = os.environ.get("V41_SK_OUT")
            if out_p:
                json.dump(result, open(out_p, "w"), indent=1)
            return

        if os.environ.get("V41_SK_BC_PROF", "0") == "1":  # the three forms under the device profiler, the log dumped between them
            prof_r = {"calls": calls, "replays": replays, "blocks": ["five_standalone", "segb_ffn_tail", "two_programs"] + (["one_program"] if ONE else [])}
            if ONE:  # the words of the tail's y, one program against the five, before the timed blocks
                chips1 = lambda u: [ttnn.to_torch(dv).reshape(-1) for dv in ttnn.get_device_tensors(u)]  # noqa: E731
                y5, y1 = five(), one()
                prof_r["words_tail_y_one_vs_five"] = sum(int((a != b).sum()) for a, b in zip(chips1(y5), chips1(y1)))
                ttnn.deallocate(y5)
                ttnn.deallocate(y1)
                logger.info(f"V41_SK_BC_ONE words_tail_y_one_vs_five {prof_r['words_tail_y_one_vs_five']}")
            for name, fn in (("us_five_standalone", five), ("us_segb_ffn_tail", bst), ("us_two_programs", two)) + ((("us_one_program", one),) if ONE else ()):
                ttnn.synchronize_device(sub)
                ttnn.ReadDeviceProfiler(sub)
                prof_r[name] = _trace_us(sub, fn, calls, replays)
            ttnn.synchronize_device(sub)
            ttnn.ReadDeviceProfiler(sub)
            result["prof"] = prof_r
            logger.info(f"V41_SK_BC_PROF {json.dumps(prof_r)}")
            out_p = os.environ.get("V41_SK_OUT")
            if out_p:
                json.dump(result, open(out_p, "w"), indent=1)
            return

        chips = lambda u: [ttnn.to_torch(dv).reshape(-1) for dv in ttnn.get_device_tensors(u)]  # noqa: E731
        y5, y2 = five(), two()
        words = sum(int((a != b).sum()) for a, b in zip(chips(y5), chips(y2)))
        ttnn.deallocate(y5)
        ttnn.deallocate(y2)
        two_r = {"words_tail_y_two_vs_five": words, "us_five_standalone": _trace_us(sub, five, calls, replays), "us_b": _trace_us(sub, seg_b, calls, replays),
                 "us_c": _trace_us(sub, seg_c, calls, replays), "us_two_programs": _trace_us(sub, two, calls, replays)}
        result["two_programs"] = two_r
        logger.info(f"V41_SK_BC_TWO {json.dumps(two_r)}")
    # --- (1) the indices a core with the probes' maps
    demand = defaultdict(set)
    classes_per_core = defaultdict(lambda: defaultdict(set))
    for k, p in enumerate(pieces):
        for s in p.cb_specs:
            for c in _cores(s["cores"]):
                for i, f, pg in zip(s["idx"], s["fmt"], s["page"]):
                    demand[c].add(i)
                    classes_per_core[c][(str(f), int(pg))].add((k, i))
    worst = max(demand.items(), key=lambda kv: len(kv[1]))
    result["indices_probe_maps"] = {"max_a_core": len(worst[1]), "worst_core": list(worst[0]), "cores_over_64": sum(1 for v in demand.values() if len(v) > 64),
                                    "a_phase": [sorted({i for s in p.cb_specs for i in s["idx"]}) for p in pieces]}
    result["classes_worst_core"] = {f"{f} {pg}": len(v) for (f, pg), v in sorted(classes_per_core[worst[0]].items(), key=lambda kv: -len(kv[1]))}
    logger.info(f"V41_SK_BUDGET_BC indices with the probes' maps: {json.dumps(result['indices_probe_maps'])}; classes on the worst core {json.dumps(result['classes_worst_core'])}")
    # --- (2) the re-indexing by class and the pool on it
    specs_by_phase = [list(p.cb_specs) for p in pieces]
    # every CB of every phase as the arena sees it (index list, formats, pages, total bytes, cores)
    result["cb_specs"] = [[{"idx": [int(i) for i in sp_["idx"]], "fmt": [str(f).split(".")[-1] for f in sp_["fmt"]], "page": [int(pg) for pg in sp_["page"]],
                            "total": int(sp_["total"]), "cores": len(_cores(sp_["cores"])), "core_list": sorted(_cores(sp_["cores"]))} for sp_ in specs] for specs in specs_by_phase]
    maps, per_core, owners, nidx = _reindex(specs_by_phase)
    result["reindex"] = {"big_a_phase": BIG, "indices_chip_wide": nidx, "max_indices_a_core": max(per_core.values()), "indices_a_class": owners, "maps": [{str(a): b for a, b in m.items()} for m in maps]}
    logger.info(f"V41_SK_BUDGET_BC re-indexed by class, chip-wide (the {BIG} largest CBs of a phase on indices of their own): {nidx} indices in all, max {max(per_core.values())} a core; a class {json.dumps(owners)}; maps {json.dumps(result['reindex']['maps'])}")
    fakes = []
    for k, p in enumerate(pieces):
        specs = []
        for s in p.cb_specs:
            specs.append(dict(s, idx=[maps[k][i] for i in s["idx"]]))
        fakes.append(SimpleNamespace(cb_specs=specs, aliases=getattr(p, "aliases", [])))
    try:
        cbs, regions, pc = sk_phase.pool_cbs(fakes)
        bytes_a_core = {}
        for c in pc:
            bytes_a_core[str(c)] = sum(r["size"] for r in regions if c in r["cores"])
        w = max(bytes_a_core.items(), key=lambda kv: kv[1])
        result["pool_bc"] = {"regions": len(regions), "bytes_total": sum(r["size"] for r in regions), "worst_core": w[0], "worst_bytes": w[1],
                             "max_indices_a_core": max(len(v) for v in pc.values()),
                             "region_list": [{"size": r["size"], "cores": len(r["cores"]), "idx": sorted(r["classes"]), "phases": sorted(r["members"])} for r in regions]}
        logger.info(f"V41_SK_BUDGET_BC pool: {len(regions)} regions, {result['pool_bc']['bytes_total']} B in all, worst core {w[0]} {w[1]} B, "
                    f"max {result['pool_bc']['max_indices_a_core']} indices a core; regions {result['pool_bc']['region_list']}")
    except AssertionError as e:  # noqa: BLE001
        result["pool_bc"] = {"error": str(e)[:400]}
        logger.info(f"V41_SK_BUDGET_BC pool refused: {str(e)[:400]}")
    # the pool of B alone and of C alone on the same framework, for the comparison
    for name, sel in (("b", [0, 1, 2]), ("c", [3, 4])):
        cbs_, regs_, pc_ = sk_phase.pool_cbs([pieces[k] for k in sel])
        bac = {str(c): sum(r["size"] for r in regs_ if c in r["cores"]) for c in pc_}
        w = max(bac.items(), key=lambda kv: kv[1])
        result[f"pool_{name}"] = {"regions": len(regs_), "bytes_total": sum(r["size"] for r in regs_), "worst_core": w[0], "worst_bytes": w[1], "max_indices_a_core": max(len(v) for v in pc_.values())}
    # --- (2b) the arena bound: on each core, the phases' CBs ranked by size; slot i holds every phase's i-th largest, sized
    # by the largest of them; the core's L1 is the sum over slots (what a placement by rank reaches, the pool's greedy
    # least-cost join being what it is); the indices: one an (slot, class) pair present in the slot, plus the pairs
    arena = {}
    for c in demand:
        per_phase = []
        for k, p in enumerate(pieces):
            sizes = sorted([(int(sp_["total"]), (str(sp_["fmt"][0]), int(sp_["page"][0])), len(sp_["idx"])) for sp_ in p.cb_specs if c in _cores(sp_["cores"])], reverse=True)
            per_phase.append(sizes)
        depth = max(len(v) for v in per_phase)
        slots, idx = [], 0
        for i in range(depth):
            members = [v[i] for v in per_phase if i < len(v)]
            slots.append(max(m[0] for m in members))
            idx += len({(m[1], m[2]) for m in members}) + sum(m[2] - 1 for m in {(m[1], m[2]): m for m in members}.values())
        arena[c] = {"bytes": sum(slots), "slots": depth, "indices": idx, "largest_slots": slots[:6]}
    w = max(arena.items(), key=lambda kv: kv[1]["bytes"])
    result["arena_bound"] = {"worst_core": list(w[0]), **w[1], "max_indices_a_core": max(v["indices"] for v in arena.values()),
                            "cores_over_l1": sum(1 for v in arena.values() if v["bytes"] > 1572864 - 110 * 1024)}
    logger.info(f"V41_SK_BUDGET_BC arena bound (a placement by rank): {json.dumps(result['arena_bound'])}")
    # --- (2c) the composer's rank arena (sk_phase.pool_rank, the pool the bc segment would be built with)
    L1_FREE = 1572864 - 112 * 1024  # the CB area starts about 100 to 112 KB up
    try:
        rcbs, rregions, rpc, rmaps = sk_phase.pool_rank(pieces)
        bac = {c: sum(r["size"] for r in rregions if c in r["cores"]) for c in rpc}
        w = max(bac.items(), key=lambda kv: kv[1])
        nidx = max(max(m.values()) for m in rmaps.values()) + 1
        result["pool_rank"] = {"regions": len(rregions), "bytes_total": sum(r["size"] for r in rregions), "worst_core": list(w[0]), "worst_bytes": w[1],
                               "margin_on_worst": L1_FREE - w[1], "cores_over_free": sum(1 for v in bac.values() if v > L1_FREE),
                               "bytes_hub_cores": {str(c): bac.get(c) for c in [(sko.hub_logical.x, sko.hub_logical.y), (ffn.xh_logical.x, ffn.xh_logical.y), (0, 0), (tail.sp_logical.x, tail.sp_logical.y)]},
                               "indices_chip_wide": nidx, "max_indices_a_core": max(len(v) for v in rpc.values()),
                               "slots": [{"size": r["size"], "cores": len(r["cores"]), "idx": sorted(r["classes"]), "phases": sorted(r["members"])} for r in rregions]}
        logger.info(f"V41_SK_BUDGET_BC rank arena (sk_phase.pool_rank): {json.dumps({k: v for k, v in result['pool_rank'].items() if k != 'slots'})}; slots {json.dumps(result['pool_rank']['slots'][:10])}")
    except AssertionError as e:  # noqa: BLE001
        result["pool_rank"] = {"error": str(e)[:400]}
        logger.info(f"V41_SK_BUDGET_BC rank arena refused: {str(e)[:400]}")
        # the arena without the cap, so the slots and their classes can be read where the indices go
        rcbs, rregions, rpc, rmaps = sk_phase.pool_rank(pieces, max_indices=10**6)
        result["pool_rank_uncapped"] = {"indices_chip_wide": max(max(m.values()) for m in rmaps.values()) + 1,
                                        "max_indices_a_core": max(len(v) for v in rpc.values()),
                                        "slots": [{"size": r["size"], "cores": len(r["cores"]), "idx": sorted(r["classes"]), "classes": {str(i): [str(r["classes"][i][0]), int(r["classes"][i][1])] for i in sorted(r["classes"])},
                                                   "members": {str(k): [[len(cs), list(ix)] for cs, ix in v] for k, v in r["members"].items()}} for r in rregions]}
        logger.info(f"V41_SK_BUDGET_BC rank arena uncapped: {json.dumps({k: v for k, v in result['pool_rank_uncapped'].items() if k != 'slots'})}")
    # --- (3) the semaphore ids a core under the windows, plus three a connection core
    ids_per_core = defaultdict(set)
    conn_chip = defaultdict(lambda: defaultdict(set))  # (r, col) -> core -> {(kind, link, direction)}
    for k, p in enumerate(pieces):
        for s, cores in sk_phase._sem_descs(p):
            for c in _cores(cores):
                ids_per_core[c].add(s)
        for r in range(sp):
            for col in range(tp):
                # a connection is to the TP neighbours (kind 0) or the SP partner (kind 1); each direction it has
                # costs three ids (fabric.cpp setup_fabric_connection, one call a direction), once a program (connection-once)
                spn = str(sko._node(1 - r, col)[0]) if sp == 2 else None
                for role, risc, core, link, dirs, index_word in sk_phase._connections(p, r, col):
                    for d, (has, nb) in enumerate(dirs):
                        if has:
                            conn_chip[(r, col)][(core.x, core.y)].add((int(str(nb) == spn), link, d))
    # the barrier's words are global semaphores, no ids
    # the worst chip's directions a core (a middle column has both TP directions; the SP partner is one direction a chip)
    conn_cores = defaultdict(set)
    for chip, per_core_c in conn_chip.items():
        for c, dirs in per_core_c.items():
            if len(dirs) > len(conn_cores[c]):
                conn_cores[c] = set(dirs)
    need = {c: len(v) + 3 * len(conn_cores.get(c, ())) for c, v in ids_per_core.items()}  # 3 a (kind, link, direction)
    w = max(need.items(), key=lambda kv: kv[1])
    result["semaphores"] = {"max_ids_a_core_with_connections": w[1], "worst_core": list(w[0]), "cores_over_16": sum(1 for v in need.values() if v > 16),
                            "over_16": {str(c): n for c, n in need.items() if n > 16}, "declared_on_worst": len(ids_per_core[w[0]]),
                            "connection_cores": {str(c): sorted(v) for c, v in conn_cores.items()},
                            "ids_on_worst": sorted(ids_per_core[w[0]]),
                            # every core over 16, its declared ids and its connection directions, for the design
                            "ids_over_16": {str(c): {"declared": sorted(ids_per_core[c]), "directions": sorted(conn_cores.get(c, ()))} for c, n in need.items() if n > 16},
                            "declared_max_without_connections": max(len(v) for v in ids_per_core.values())}
    logger.info(f"V41_SK_BUDGET_BC semaphores: {json.dumps(result['semaphores'])}")
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)
