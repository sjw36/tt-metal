# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The L1 budget of segment B: the CBs of SkOut
(with the attention site's hc_post), the FFN site's SkSplit and the route SkTopk on each class of core, as the three
programs declare them on a stage's (2, 4) submesh with the model's shapes, and what a pool that aliases one phase's
CB regions to another's would need; against the L1 the allocator offers. No kernel runs: the descriptors are built and
summed on the host."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.v41.expert_replica import ReplicaPlan
from models.demos.deepseek_v3_d_p.tt.v41.mhc import _V41Site, mhc_config
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkOut, _column_copy
from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import SkSplit
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SkTopk

GROUPS, IN_PER_GROUP, RANK, HIDDEN = 8, 4096, 1024, 5120  # test_sk_out_post's: the model's shapes


def _cores_of(crs) -> set:
    out = set()
    for r in crs.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                out.add((x, y))
    return out


def _regions(cbs, core) -> list:
    """(index tuple, bytes, format name, page) of each CB declared on ``core``"""
    out = []
    for d in cbs:
        if core in _cores_of(d.core_ranges):
            f = d.format_descriptors
            out.append((tuple(x.buffer_index for x in f), int(d.total_size), "", int(f[0].page_size)))  # the format is not convertible from the binding
    return out


def _pool(phases: list) -> dict:
    """phases = [regions a phase]: the largest phase's regions are the pool; each other phase's CBs go, largest first,
    into the smallest free region of the pool that holds them (one CB a phase a region), or open a new region. The
    pool's total is the segment's L1 for CBs if every region may alias across phases (one CBDescriptor, a format
    descriptor a phase)."""
    order = sorted(range(len(phases)), key=lambda k: -sum(b for _, b, _, _ in phases[k]))
    regions = [b for _, b, _, _ in phases[order[0]]]
    grown = 0
    for k in order[1:]:
        free = list(range(len(regions)))
        for _, b, _, _ in sorted(phases[k], key=lambda t: -t[1]):
            fit = [i for i in free if regions[i] >= b]
            if fit:
                i = min(fit, key=lambda i: regions[i])
                free.remove(i)
            else:
                grow = [i for i in free]
                if grow:  # enlarge the largest free one to fit
                    i = max(grow, key=lambda i: regions[i])
                    grown += b - regions[i]
                    regions[i] = b
                    free.remove(i)
                else:
                    regions.append(b)
                    grown += b
    return {"regions": len(regions), "bytes": sum(regions), "grown_over_largest": grown, "largest_phase": order[0]}


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_budget(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    # --- SkOut with post (test_sk_out_post's shapes)
    torch.manual_seed(309)
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, dim))
    wo_a = ttnn.from_torch(torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5, device=sub, dtype=ttnn.bfloat8_b,
                           layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1))
    wo_b = ttnn.from_torch(torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5, device=sub, dtype=ttnn.bfloat8_b,
                           layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2))
    sko = SkOut(_column_copy(wo_a, sub), _column_copy(wo_b, sub), sub, tp=tp)
    out_cbs = sko._cbs(True)
    # --- the split (test_sk_phase's composition form) and the router (test_sk_p1's)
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
    gen = torch.Generator().manual_seed(1)
    x = ttnn.from_torch(torch.randn(1, 1, sp * 32, tp * width, generator=gen), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, 3)))
    pre = ttnn.from_torch(torch.rand(1, 1, sp * 32, cfg.n, generator=gen) + 0.05, device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, None)))
    ps = skn._pieces(x, pre)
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
    skt.pending_xq = ps.outputs[4]
    pt = skt._pieces(ps.outputs[3], pad)
    # --- the core classes and the sums
    gx, gy = sko.gx, sko.gy
    split_cores = {(c.x, c.y) for c in skn.split_coords}
    cn_cores = {(c.x, c.y) for c in skn.cn_coords}
    router_cores = {(i % gx, i // gx) for i in range(skt.n)}
    shared_cores = {(xx, yy) for yy in range(skt.Y0, skt.Y0 + 5) for xx in range(gx)}
    classes = {"hub (0, 0)": (0, 0), "a K-split core": min(split_cores), "a collapse core": min(cn_cores),
               "a router-only core": min(router_cores - split_cores - cn_cores - {(0, 0)}),
               "the x hub": (gx - 1, skt.Y0 + 4), "a shared-row core": (0, skt.Y0),
               "an idle core": min({(xx, yy) for yy in range(gy) for xx in range(gx)} - router_cores - shared_cores)}
    phases = {"SkOut+post": out_cbs, "SkSplit": ps.cbs, "SkTopk": pt.cbs}
    alloc = sub.allocator() if hasattr(sub, "allocator") else None
    l1_base = None
    try:
        l1_base = int(alloc.get_base_allocator_addr(ttnn.BufferType.L1))
    except Exception as e:  # noqa: BLE001
        l1_base = f"unknown ({type(e).__name__})"
    result = {"mesh": [sp, tp], "l1_size": 1536 * 1024, "l1_allocator_base": l1_base, "classes": {}}
    for name, core in classes.items():
        regs = {k: _regions(v, core) for k, v in phases.items()}
        sums = {k: sum(b for _, b, _, _ in r) for k, r in regs.items()}
        counts = {k: len(r) for k, r in regs.items()}
        pool = _pool([regs["SkOut+post"], regs["SkSplit"], regs["SkTopk"]])
        pool12 = _pool([regs["SkSplit"], regs["SkTopk"]])
        big = {k: sorted([b for _, b, _, _ in r], reverse=True)[:6] for k, r in regs.items()}
        entry = {"core": list(core), "cb_bytes": sums, "cbs": counts, "sum_all": sum(sums.values()), "pool_three": pool,
                 "pool_split_router": pool12, "largest_regions": big,
                 "indices_used": sorted({i for r in regs.values() for idx, _, _, _ in r for i in idx})}
        result["classes"][name] = entry
        logger.info(f"V41_SK_BUDGET {name}: {json.dumps(entry)}")
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
