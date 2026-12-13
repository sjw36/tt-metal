# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The LM head's vocab projection split 8 ways over a stage, probed on a stage's (2, 4) submesh.
A measurement:
no model file changes.

Today (``tt/v41/head.py``, ``tt/tt_lm_head.py:386``) every chip (r, c) projects its rank's 32-row tile x ``[32, 5,120]``
fp32 (HiFi4, fp32 accumulation) through the TP column's 32,320-wide bf16 shard, the same shard on both SP rows. Split
8 ways, chip (r, c) holds vocab block ``2c + r`` (16,160 columns): x is gathered over SP (``[64, 5,120]``, rank order),
projected through the block, and the result handed back to the ranks.

Timed, each traced (``LMH_CALLS`` calls in one capture, the best of ``LMH_REPLAYS`` replays, a call's share; a chip's
time is the mesh's, the slowest chip), in us:

* (a) the projection: 4-way (``[32, 5,120] x [5,120, 32,320]``), 8-way unpacked (``[64, 5,120] x [5,120, 16,160]``) and
  8-way packed (32 rows: the time of a packed tile, no pack op); the 8-way columns compared with the 4-way's bit for
  bit, under the library's own config and under pinned 1D configs; a DRAM-sharded config, timed and compared;
* (b) the SP all-gather of x;
* (c) form A: the all-to-all over SP that hands each rank its own 32 rows of the TP column's 32,320 columns (fp32, the
  logits path; bf16 after the typecast, the sampled path) and the whole chain against the 4-way projection: its tile
  must equal today's, bit for bit, on every chip;
* (d) form B: each chip's top-32 of its 16,160 columns for all 64 rows, the candidates (values, global ids) handed to
  the ranks by the same all-to-all, the top-32 of the 64 and the ids gathered at its positions, against today's top-32
  of the 32,320 (``DeviceSampler.candidates``'s ``ttnn.topk``); on the probe's projection and on tie-heavy logits: the
  values, the id sets, the order and the top-1 compared row by row, every difference checked to be a tie.

Writes ``LMH_RESULT`` (JSON). Fails only if the probe itself cannot run; the verdicts are in the JSON."""

import json
import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.v41.ccl import V41Collectives
from models.demos.deepseek_v3_d_p.tt.v41.head import HEAD_COMPUTE_CONFIG

D, VOCAB, SP, TP, ROWS, K = 5120, 129280, 2, 4, 32, 32
W4, W8 = VOCAB // TP, VOCAB // (SP * TP)  # 32,320 and 16,160
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _time_us(dev, fn, calls: int, replays: int) -> dict:
    """A call's share of the best replay of ``calls`` calls captured in one trace; ``fn`` returns one tensor (freed)."""
    for _ in range(2):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    outs = [fn() for _ in range(calls)]
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    times = []
    for _ in range(replays):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        times.append((time.perf_counter() - t0) / calls * 1e6)
    ttnn.release_trace(dev, tid)
    for o in outs:
        ttnn.deallocate(o)
    times.sort()
    return {"best": round(times[0], 1), "median": round(times[len(times) // 2], 1), "max": round(times[-1], 1)}


def _chips(t) -> list:
    """The mesh tensor's per-chip host tensors, mesh row-major (chip (r, c) at r * TP + c)."""
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def _bits(a: torch.Tensor, b: torch.Tensor) -> int:
    a, b = a.contiguous(), b.contiguous()
    if a.dtype == torch.float32:
        return int((a.view(torch.int32) != b.view(torch.int32)).sum())
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def _try(res: dict, key: str, fn):
    try:
        res[key] = fn()
    except Exception as e:  # noqa: BLE001 - recorded: the probe reports what it could not run
        res[key] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
        logger.warning(f"lmh probe {key}: {res[key]['error']}")
    logger.info(f"lmh probe {key}: {json.dumps(res[key])[:600]}")
    return res[key]


def _cmp_cols(l4: list, l8: list, rows8: int) -> dict:
    """8-way output (chip (r, c): ``rows8`` rows, rank order when 64, else rank r's own) against the 4-way's matching
    columns: chip (r, c) row 32 r' + u, column j <-> 4-way chip (r', c) row u, column 16,160 r + j."""
    bad, words = 0, 0
    for r in range(SP):
        for c in range(TP):
            got = l8[r * TP + c].reshape(rows8, -1)[:, :W8].float()
            for rp in range(SP) if rows8 == 2 * ROWS else (r,):
                want = l4[rp * TP + c].reshape(ROWS, -1)[:, r * W8 : (r + 1) * W8].float()
                part = got[rp * ROWS : (rp + 1) * ROWS] if rows8 == 2 * ROWS else got
                bad += _bits(part, want)
                words += want.numel()
    return {"differing_words": bad, "words": words}


def _cand_cmp(today: list, merged: list) -> dict:
    """Per chip (r, c) and row u of rank r: today's (values, ids) top-32 against form B's; every difference classed."""
    out = {"rows": 0, "values_differ": 0, "id_sets_differ": 0, "order_differs": 0, "top1_differs": 0, "not_a_tie": 0}
    for i in range(SP * TP):
        (vt, it), (vm, im) = today[i], merged[i]
        for u in range(ROWS):
            out["rows"] += 1
            a, b = vt[u].float(), vm[u].float()
            ia, ib = it[u].long(), im[u].long()
            if not torch.equal(a, b):
                out["values_differ"] += 1
            if set(ia.tolist()) != set(ib.tolist()):
                out["id_sets_differ"] += 1
            if not torch.equal(ia, ib):
                out["order_differs"] += 1
                # a tie explains it when every differing position holds equal values in both lists
                diff = (ia != ib).nonzero().flatten()
                if not torch.equal(a[diff], b[diff]) or not all(
                    int((a == a[p]).sum()) > 1 or p == K - 1 for p in diff.tolist()
                ):
                    out["not_a_tie"] += 1
            if int(ia[0]) != int(ib[0]):
                out["top1_differs"] += 1
    return out


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_lmh_probe(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(SP, TP), ttnn.MeshCoordinate(0, 0))
    ccl = V41Collectives(sub)
    calls = int(os.environ.get("LMH_CALLS", 8))
    replays = int(os.environ.get("LMH_REPLAYS", 10))
    g = torch.Generator().manual_seed(581)
    res = {"calls": calls, "replays": replays, "us": {}, "checks": {}, "info": {}}
    us, chk, info = res["us"], res["checks"], res["info"]
    cg, dg = sub.compute_with_storage_grid_size(), sub.dram_grid_size()
    info["grid"], info["dram_grid"] = [cg.x, cg.y], [dg.x, dg.y]

    def put(t, dtype, mapper, layout=ttnn.TILE_LAYOUT, mem=DRAM):
        return ttnn.from_torch(t, device=sub, dtype=dtype, layout=layout, memory_config=mem, mesh_mapper=mapper)

    # --- the weights: one random bf16 head, laid out 4 ways (today) and 8 ways (block 2c + r on chip (r, c))
    t0 = time.time()
    w = (torch.randn(D, VOCAB, generator=g) * 0.02).to(torch.bfloat16)
    w4 = put(w.view(1, 1, D, VOCAB), ttnn.bfloat16, ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(None, 3)))
    w8h = w.view(D, TP, SP, W8).permute(2, 0, 1, 3).reshape(SP, 1, D, TP * W8).contiguous()
    w8 = put(w8h, ttnn.bfloat16, ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(0, 3)))
    info["weights_s"] = round(time.time() - t0, 1)
    info["w4_shape"], info["w8_shape"] = list(w4.shape), list(w8.shape)

    # --- x: each rank's normalised, TP-gathered tile (fp32, rows 0 to 3 its users, the rest its padding rows)
    xh = torch.randn(SP, 1, ROWS, D, generator=g)
    x4 = put(xh, ttnn.float32, ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(0, None)))

    def gather_x(x):
        return ttnn.experimental.all_gather_async(
            x,
            dim=2,
            multi_device_global_semaphore=ccl.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=0),
            barrier_semaphore=ccl.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=0),
            num_links=ccl.num_links,
            memory_config=DRAM,
            topology=ccl.sp_topology,
            cluster_axis=0,
        )

    def a2a(t):
        """Rows split over SP (each rank keeps its own 32), columns concatenated in rank order."""
        return ttnn.experimental.all_to_all_async_generic(
            t,
            in_dim=3,
            out_dim=2,
            num_links=ccl.num_links,
            memory_config=DRAM,
            topology=ccl.sp_topology,
            cluster_axis=0,
        )

    def mm(x, wt, **kw):
        return ttnn.matmul(x, wt, compute_kernel_config=HEAD_COMPUTE_CONFIG, **kw)

    # --- (a) the projection, bit for bit
    l4 = mm(x4, w4)
    x64 = gather_x(x4)
    chk["x_gather_rank_order"] = _bits(
        torch.cat([c.reshape(2 * ROWS, D) for c in _chips(x64)[:1]]), xh.reshape(2 * ROWS, D)
    )
    l8 = mm(x64, w8)
    l4h, l8h = _chips(l4), _chips(l8)
    chk["auto_8way_vs_4way"] = _cmp_cols(l4h, l8h, 2 * ROWS)
    l8p = mm(x4, w8)  # packed-size (32 rows: rank r's own rows on block 2c + r), for the columns' check and time
    chk["auto_8way_32rows_vs_4way"] = _cmp_cols(l4h, _chips(l8p), ROWS)
    ttnn.deallocate(l8p)
    info["l4_shape"], info["l8_shape"] = list(l4.shape), list(l8.shape)

    grid = sub.compute_with_storage_grid_size()
    ncores = grid.x * grid.y
    kt = D // 32

    def pinned(nt, mt, bw):
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=grid,
            in0_block_w=bw,
            out_subblock_h=1,
            out_subblock_w=1,
            per_core_M=mt,
            per_core_N=math.ceil(nt / ncores),
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        )

    for bw in (2, 4, 8):

        def one(bw=bw):
            p4 = _chips(mm(x4, w4, program_config=pinned(W4 // 32, 1, bw)))
            p8 = _chips(mm(x64, w8, program_config=pinned(W8 // 32, 2, bw)))
            return {
                "pinned4_vs_auto4": {"differing_words": sum(_bits(a, b) for a, b in zip(p4, l4h))},
                "pinned8_vs_pinned4": _cmp_cols(p4, p8, 2 * ROWS),
                "pinned8_vs_auto4": _cmp_cols(l4h, p8, 2 * ROWS),
            }

        _try(chk, f"pinned_in0_block_w{bw}", one)

    us["mm4"] = _time_us(sub, lambda: mm(x4, w4), calls, replays)
    us["mm8_64rows"] = _time_us(sub, lambda: mm(x64, w8), calls, replays)
    us["mm8_32rows"] = _time_us(sub, lambda: mm(x4, w8), calls, replays)
    for bw in (2, 4, 8):
        if "error" not in chk.get(f"pinned_in0_block_w{bw}", {"error": 1}):
            us[f"mm4_pinned{bw}"] = _time_us(
                sub, lambda bw=bw: mm(x4, w4, program_config=pinned(W4 // 32, 1, bw)), calls, replays
            )
            us[f"mm8_64rows_pinned{bw}"] = _time_us(
                sub, lambda bw=bw: mm(x64, w8, program_config=pinned(W8 // 32, 2, bw)), calls, replays
            )

    # the DRAM-sharded config: weights width-sharded over the DRAM banks (N padded to 32 x banks x 4), x width-sharded
    # in L1 over 32 cores, timed and compared (padded columns dropped)
    def dram_sharded():
        banks = sub.dram_grid_size().x
        out = {}
        for tag, wsrc, n, xin, mt in (
            ("4way", w.view(D, VOCAB), W4, x4, 1),
            ("8way", None, W8, x64, 2),
        ):
            npad = math.ceil(n / (32 * banks * 4)) * 32 * banks * 4
            if tag == "4way":
                host = w.view(D, TP, W4)
                host = torch.nn.functional.pad(host, (0, npad - W4)).reshape(1, 1, D, TP * npad)
                mapper = ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(None, 3))
            else:
                host = torch.nn.functional.pad(w8h.view(SP, D, TP, W8), (0, npad - W8)).reshape(SP, 1, D, TP * npad)
                mapper = ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(0, 3))
            spec = ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}),
                (D, npad // banks),
                ttnn.ShardOrientation.ROW_MAJOR,
            )
            wmem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
            wd = put(host.contiguous(), ttnn.bfloat16, mapper, mem=wmem)
            cores = 32
            xmem = ttnn.create_sharded_memory_config(
                (mt * 32, D // cores),
                core_grid=ttnn.CoreGrid(y=4, x=8),
                strategy=ttnn.ShardStrategy.WIDTH,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            cfg = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                in0_block_w=kt // cores, per_core_M=mt, per_core_N=npad // 32 // cores, fused_activation=None
            )

            def call(xin=xin, wd=wd, cfg=cfg, xmem=xmem):
                xs = ttnn.to_memory_config(xin, xmem)
                o = ttnn.matmul(
                    xs,
                    wd,
                    program_config=cfg,
                    compute_kernel_config=HEAD_COMPUTE_CONFIG,
                    memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                )
                ttnn.deallocate(xs)
                return o

            o = _chips(call())
            o = [t.reshape(mt * 32, -1)[:, :n] for t in o]
            out[f"{tag}_vs_auto"] = (
                {"differing_words": sum(_bits(a, b.reshape(32, -1)) for a, b in zip(o, l4h))}
                if tag == "4way"
                else _cmp_cols(l4h, o, 2 * ROWS)
            )
            out[f"{tag}_npad"] = npad
            out[f"{tag}_us"] = _time_us(sub, call, calls, replays)
            ttnn.deallocate(wd)
        return out

    if os.environ.get("LMH_DRAM_SHARDED", "1") == "1":
        _try(chk, "dram_sharded", dram_sharded)

    # --- (b) the SP gather of x
    us["gather_x"] = _time_us(sub, lambda: gather_x(x4), calls, replays)

    # --- (c) form A: the all-to-all hands rank r its rows of the column's 32,320; equal to today's tile
    def form_a():
        out = {}
        back = a2a(l8)
        out["fp32_tile_vs_today"] = {
            "differing_words": sum(_bits(a.reshape(ROWS, W4), b.reshape(ROWS, W4)) for a, b in zip(_chips(back), l4h)),
            "shape": list(back.shape),
        }
        ttnn.deallocate(back)
        b16 = a2a(ttnn.typecast(l8, ttnn.bfloat16))
        t16 = ttnn.typecast(l4, ttnn.bfloat16)
        out["bf16_tile_vs_today"] = {
            "differing_words": sum(
                _bits(a.reshape(ROWS, W4), b.reshape(ROWS, W4)) for a, b in zip(_chips(b16), _chips(t16))
            )
        }
        for t in (b16, t16):
            ttnn.deallocate(t)
        return out

    _try(chk, "form_a", form_a)
    l8b = ttnn.typecast(l8, ttnn.bfloat16)

    def chain_a():
        xg = gather_x(x4)
        lo = mm(xg, w8)
        ttnn.deallocate(xg)
        o = a2a(lo)
        ttnn.deallocate(lo)
        return o

    def chain_a_sampled():
        xg = gather_x(x4)
        lo = mm(xg, w8)
        ttnn.deallocate(xg)
        lb = ttnn.typecast(lo, ttnn.bfloat16)
        ttnn.deallocate(lo)
        o = a2a(lb)
        ttnn.deallocate(lb)
        return o

    def base_sampled():
        lo = mm(x4, w4)
        o = ttnn.typecast(lo, ttnn.bfloat16)
        ttnn.deallocate(lo)
        return o

    for key, fn in (
        ("a2a_fp32", lambda: a2a(l8)),
        ("a2a_bf16", lambda: a2a(l8b)),
        ("typecast_bf16_4way", lambda: ttnn.typecast(l4, ttnn.bfloat16)),
        ("typecast_bf16_8way_64rows", lambda: ttnn.typecast(l8, ttnn.bfloat16)),
        ("chain_a_logits", chain_a),
        ("chain_a_sampled", chain_a_sampled),
        ("base_sampled", base_sampled),
    ):
        _try(us, key, lambda fn=fn: _time_us(sub, fn, calls, replays))

    # --- (d) form B: the candidates merged
    off4 = put(
        (torch.arange(TP, dtype=torch.int32) * W4).view(1, TP, 1, 1).expand(1, TP, ROWS, K).contiguous(),
        ttnn.int32,
        ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(None, 1)),
    )
    blk = torch.tensor([[2 * c + r for c in range(TP)] for r in range(SP)], dtype=torch.int32) * W8
    off8 = put(
        blk.view(SP, TP, 1, 1).expand(SP, TP, 2 * ROWS, K).contiguous(),
        ttnn.int32,
        ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(0, 1)),
    )

    def today_cands(lb):
        v, i = ttnn.topk(lb, K, dim=-1, largest=True, sorted=True)
        ids = ttnn.add(ttnn.typecast(i, ttnn.int32), off4)
        ttnn.deallocate(i)
        return v, ids

    def merged_cands(lb8):
        v, i = ttnn.topk(lb8, K, dim=-1, largest=True, sorted=True)
        ids = ttnn.typecast(ttnn.add(ttnn.typecast(i, ttnn.int32), off8), ttnn.float32)
        ttnn.deallocate(i)
        va, ia = a2a(v), a2a(ids)  # [32, 64]: rank r's rows, block 2c's candidates then block 2c + 1's
        for t in (v, ids):
            ttnn.deallocate(t)
        v2, pos = ttnn.topk(va, K, dim=-1, largest=True, sorted=True, stable=True)
        ids2 = ttnn.gather(ia, -1, ttnn.typecast(pos, ttnn.uint32))
        for t in (va, ia, pos):
            ttnn.deallocate(t)
        return v2, ids2

    def cmp_b(lb4, lb8):
        vt, it = today_cands(lb4)
        vm, im = merged_cands(lb8)
        today = list(
            zip(
                [t.reshape(ROWS, K) for t in _chips(vt)],
                [t.reshape(ROWS, K) for t in _chips(ttnn.to_layout(it, ttnn.ROW_MAJOR_LAYOUT))],
            )
        )
        merged = list(zip([t.reshape(ROWS, K) for t in _chips(vm)], [t.reshape(ROWS, K) for t in _chips(im)]))
        return _cand_cmp(today, merged)

    _try(chk, "form_b_probe_logits", lambda: cmp_b(ttnn.typecast(l4, ttnn.bfloat16), l8b))

    def tie_heavy():
        # logits on a 1/4 grid (bf16-exact): many equal values in every top-32; the 4-way and 8-way layouts of the
        # same logits, as the projection would lay them out
        lg = (torch.randn(SP, ROWS, VOCAB, generator=g) * 2.0 * 4).round() / 4  # [rank, row, vocab]
        h4 = lg.view(SP, ROWS, TP, W4).permute(0, 2, 1, 3).reshape(SP, TP, ROWS, W4)
        h8 = (
            lg.view(SP, ROWS, TP, SP, W8)  # [rank r', row, c, half r, col]
            .permute(3, 2, 0, 1, 4)  # [r, c, r', row, col]
            .reshape(SP, TP, SP * ROWS, W8)
        )
        lb4 = put(h4.to(torch.bfloat16).contiguous(), ttnn.bfloat16, ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(0, 1)))
        lb8 = put(h8.to(torch.bfloat16).contiguous(), ttnn.bfloat16, ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(0, 1)))
        return cmp_b(lb4, lb8)

    _try(chk, "form_b_tie_heavy", tie_heavy)

    l4b = ttnn.typecast(l4, ttnn.bfloat16)

    def first(pair):
        ttnn.deallocate(pair[1])
        return pair[0]

    def chain_b():
        xg = gather_x(x4)
        lo = mm(xg, w8)
        ttnn.deallocate(xg)
        lb = ttnn.typecast(lo, ttnn.bfloat16)
        ttnn.deallocate(lo)
        out = first(merged_cands(lb))
        ttnn.deallocate(lb)
        return out

    def base_b():
        lo = mm(x4, w4)
        lb = ttnn.typecast(lo, ttnn.bfloat16)
        ttnn.deallocate(lo)
        out = first(today_cands(lb))
        ttnn.deallocate(lb)
        return out

    for key, fn in (
        ("topk_32320_32rows", lambda: first(ttnn.topk(l4b, K, dim=-1, largest=True, sorted=True))),
        ("topk_16160_64rows", lambda: first(ttnn.topk(l8b, K, dim=-1, largest=True, sorted=True))),
        ("today_candidates_local", lambda: first(today_cands(l4b))),
        ("form_b_merge", lambda: first(merged_cands(l8b))),
        ("chain_b_sampled", chain_b),
        ("base_b_sampled", base_b),
    ):
        _try(us, key, lambda fn=fn: _time_us(sub, fn, calls, replays))

    # --- verdicts against the stops
    def best(k):
        v = us.get(k, {})
        return v.get("best") if isinstance(v, dict) else None

    columns_ok = chk["auto_8way_vs_4way"]["differing_words"] == 0 or any(
        isinstance(chk.get(f"pinned_in0_block_w{bw}"), dict)
        and chk[f"pinned_in0_block_w{bw}"].get("pinned8_vs_pinned4", {}).get("differing_words") == 0
        for bw in (2, 4, 8)
    )
    res["verdict"] = {
        "ratio_mm8_64rows_over_mm4": round(best("mm8_64rows") / best("mm4"), 3) if best("mm4") else None,
        "ratio_mm8_32rows_over_mm4": round(best("mm8_32rows") / best("mm4"), 3) if best("mm4") else None,
        "columns_bitwise_some_config": bool(columns_ok),
        "form_a_added_us": (
            round(best("chain_a_logits") - best("mm8_64rows"), 1)
            if best("chain_a_logits") and best("mm8_64rows")
            else None
        ),
        "form_a_sampled_net_us": (
            round(best("chain_a_sampled") - best("base_sampled"), 1)
            if best("chain_a_sampled") and best("base_sampled")
            else None
        ),
        "form_b_sampled_net_us": (
            round(best("chain_b_sampled") - best("base_b_sampled"), 1)
            if best("chain_b_sampled") and best("base_b_sampled")
            else None
        ),
    }
    path = os.environ.get("LMH_RESULT")
    if path:
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
    logger.info(f"lmh probe result: {json.dumps(res)}")
