# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Segment C of the phase framework: the FFN program
SkEpFfn (V41_SK_MOE ep, epx, xs, pre: the chip's routed experts as its weighted partial of the column's tokens, the x
row swapped over SP by the x hub) then the MoE tail SkMoeTail (ep, post: the SP exchange, the shared partial, the TP
reduce-scatter and the FFN site's hc_post as the owners' epilogue) as the two phases of ONE program
(tt/v41/sk_phase.py run_phases with the CB pool; the FFN phase's matmuls pinned at LoFi inside the tail's HiFi4 compute
kernel, kernels/phase/sk_mm_fid.hpp) against the two standalone programs, every output word for word on every chip,
eager and traced; each program alone through the composer (segments ca and ct); the traced time of the pair and of the
segment. Outside the model, on a stage's (2, 4) submesh: four synthetic bfp4 expert triples cycled over the chip's 48
experts, a synthetic routing of L live tokens a chip (L a trial), the tail's hc_post inputs as test_sk_tail_post's.
The FFN has no probe of its own (it ran only in the model): here it is read against itself
(twice, and through the composer) and, once, against a loose host reference of its arithmetic (a PCC, not a bar)."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.sk_ep import SkEpFfn
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SK_MOE, SkMoeTail
from models.demos.deepseek_v3_d_p.tt.v41.sk_phase import run_phases

H, INTER, E, EPC, K, GROWS, ROWS_D, NTRIPLE = 5120, 2304, 384, 48, 6, 64, 2048, 4
# the tail's CB indices after the FFN's (0..13, 16): every tail index + 20 (20..32, 36..40); the FFN's own as they are
TAIL_MAP = {i: 20 + i for i in list(range(13)) + [16, 17, 18, 19, 20]}
SEM_FFN, SEM_TAIL, SEM_BAR = 0, 7, 14  # the FFN's window [0, 7), the tail's [7, 14), the barrier 14 and 15: 16 of 16


@pytest.mark.timeout(1500)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_c(mesh_device, device_params):
    trials = int(os.environ.get("V41_SK_TRIALS", 3))
    replays = int(os.environ.get("V41_SK_REPLAYS", 10))
    calls = int(os.environ.get("V41_SK_CALLS", 3))
    only = os.environ.get("V41_SK_C_ONLY", "")  # ffn | tail | seg: a bisection knob
    os.environ.setdefault("V41_EP_FFN_NOC", "split")  # EpFfnDecode's arm (the baseline's)
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    assert {"tail", "ep", "epx", "xs", "pre"} <= SK_MOE, sorted(SK_MOE)
    rep = ttnn.ReplicateTensorToMesh(sub)
    shard = ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, 1))
    dev = lambda t, dt, layout, mapper: ttnn.from_torch(t, device=sub, dtype=dt, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)  # noqa: E731
    # --- the routed experts: NTRIPLE distinct bfp4 triples, replicated, cycled over the chip's EPC experts; the chip's table
    gw = torch.Generator().manual_seed(344)
    triples = []
    for _ in range(NTRIPLE):
        g_ = dev(torch.randn(1, 1, H, INTER, generator=gw) * 0.02, ttnn.bfloat4_b, ttnn.TILE_LAYOUT, rep)
        u_ = dev(torch.randn(1, 1, H, INTER, generator=gw) * 0.02, ttnn.bfloat4_b, ttnn.TILE_LAYOUT, rep)
        d_ = dev(torch.randn(1, 1, INTER, H, generator=gw) * 0.02, ttnn.bfloat4_b, ttnn.TILE_LAYOUT, rep)
        triples.append((g_, u_, d_))
    tab = torch.zeros(sp, tp, 1, EPC, dtype=torch.int32)
    for r in range(sp):
        for c in range(tp):
            tab[r, c, 0] = torch.arange(EPC) + (r * tp + c) * EPC
    table = dev(tab, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, shard)
    routed = SimpleNamespace(gate_projs=[triples[l % NTRIPLE][0] for l in range(EPC)], up_projs=[triples[l % NTRIPLE][1] for l in range(EPC)],
                             down_projs=[triples[l % NTRIPLE][2] for l in range(EPC)], global_expert_idx_table=table, experts_per_chip=EPC)
    ffn = SkEpFfn(routed, sub, H, EPC, E, ROWS_D, stationary=(sp, GROWS))
    tail = SkMoeTail(sub, tp, H)
    assert ffn.epx and ffn.xs and tail.ep, (ffn.epx, ffn.xs, tail.ep)
    assert ffn.fidelity == "lofi", ffn.fidelity  # the FFN phase header pins LoFi (kernels/phase/sk_mm_fid.hpp)
    W = 4 * H // tp
    flags = {"SK_MOE": sorted(SK_MOE), "fidelity": ffn.fidelity, "grid": [ffn.gx, ffn.gy], "x_hub": [ffn.xh_logical.x, ffn.xh_logical.y],
             "x_row_hub": None, "tail_workers": tail.NW, "tail_tpc": tail.TPC, "sp_hub": [tail.sp_logical.x, tail.sp_logical.y],
             "payload": tail.PAYLOAD, "xpayload": ffn.XPAYLOAD, "scr_page": ffn.scr_page, "npass_max": ffn.npass_max}
    logger.info(f"V41_SK_C {json.dumps(flags)}")
    result = {"mesh": [sp, tp], "flags": flags, "trials": []}
    x_rm = dev(torch.zeros(ROWS_D, H), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, rep)  # the dispatch buffer: unused under epx
    region = dev(torch.zeros(sp, tp, 1, E, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, shard)  # unused under pre

    def inputs(seed: int, L: int):
        """the column's routing (ids and weights, both SP ranks', the rows 32 .. 47 repeating 0 .. 15 as the decode MoE's tile
        does), its expert counts, each chip's live x rows, the shared partial and the hc_post inputs"""
        g = torch.Generator().manual_seed(seed)
        ids = torch.full((sp, tp, GROWS, K), E, dtype=torch.int32)
        wts = torch.zeros(sp, tp, GROWS, K)
        for r in range(sp):
            for c in range(tp):
                for t in range(L):
                    e = torch.randperm(E, generator=g)[:K]
                    ids[r, c, t] = e
                    ids[r, c, 32 + t] = e
                    wv = torch.rand(K, generator=g) * 0.9 + 0.1
                    wts[r, c, t] = wv
                    wts[r, c, 32 + t] = wv
        gat = torch.zeros(sp, tp, sp * GROWS, K, dtype=torch.int32)
        wg_ = torch.zeros(sp, tp, sp * GROWS, K)
        cnt = torch.zeros(sp, tp, 1, E, dtype=torch.int32)
        for c in range(tp):
            col_ids = torch.cat([ids[h, c] for h in range(sp)], 0)  # [sp * GROWS, K]: rank h's rows at h * GROWS
            col_w = torch.cat([wts[h, c] for h in range(sp)], 0)
            counts = torch.bincount(col_ids[col_ids < E].flatten(), minlength=E + 1)[:E]
            for r in range(sp):
                gat[r, c] = col_ids
                wg_[r, c] = col_w
                cnt[r, c, 0] = counts
        xg_t = torch.zeros(sp, tp, 2 * 32, H)
        xg_t[:, :, :L] = torch.randn(sp, tp, L, H, generator=g)
        host = {"ids": ids, "wts": wts, "xg": xg_t, "L": L}
        t = {
            "gathered": dev(gat, ttnn.uint16, ttnn.TILE_LAYOUT, shard),
            "wg": dev(wg_, ttnn.bfloat16, ttnn.TILE_LAYOUT, shard),
            "counts": dev(cnt, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, shard),
            "xg": dev(xg_t, ttnn.bfloat16, ttnn.TILE_LAYOUT, shard),
            "shared": dev(torch.randn(sp, tp, 32, H, generator=g), ttnn.bfloat16, ttnn.TILE_LAYOUT, shard),
            "res": dev(torch.randn(sp, tp, 32, W, generator=g), ttnn.float32, ttnn.TILE_LAYOUT, shard),
            "pst": dev(torch.rand(sp, tp, 32, 4, generator=g) * 2, ttnn.float32, ttnn.TILE_LAYOUT, shard),
            "cmb": dev(torch.rand(sp, tp, 32, 16, generator=g), ttnn.float32, ttnn.TILE_LAYOUT, shard),
        }
        return host, t

    chips = lambda t: [ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(t)]  # noqa: E731
    words = lambda a, b: sum(int((p != q).sum()) for p, q in zip(chips(a), chips(b)))  # noqa: E731
    NAMES = ["out", "y", "streams"]

    def ffn_std(t):
        return ffn(x_rm, t["counts"], region, t["gathered"], t["wg"], xg=t["xg"])

    def tail_std(t, out):
        y, st = tail(out, out, t["gathered"], out, t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(out, t["gathered"], E))
        return y, st

    def standalone(t):
        out = ffn_std(t)
        y, st = tail_std(t, out)
        return [out, y, st]

    def ffn_pieces(t, sem_base, hub_role=True):
        return ffn._pieces(x_rm, t["counts"], region, t["gathered"], t["wg"], t["xg"], sem_base=sem_base, hub_role=hub_role, sparse_sems=True)

    def tail_pieces(t, out, sem_base, cb_map=None, hub_role=True):
        return tail._pieces(out, out, t["gathered"], out, t["shared"], post=(t["res"], t["pst"], t["cmb"]), ep=(out, t["gathered"], E),
                            cb_map=cb_map, sem_base=sem_base, hub_role=hub_role, sparse_sems=True)

    def segment(t):
        pf = ffn_pieces(t, SEM_FFN)
        pt = tail_pieces(t, pf.outputs[0], SEM_TAIL, cb_map=TAIL_MAP)
        run_phases([pf, pt], "c", sub, sp, tp, tail._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
        return [pf.outputs[0], pt.outputs[0], pt.outputs[1]]

    def ffn_seg(t):
        pf = ffn_pieces(t, 0)
        run_phases([pf], "ca", sub, sp, tp, tail._node, hub=ttnn.CoreCoord(0, 0), sem_bar=7)
        return pf.outputs[0]

    def tail_seg(t, out):
        pt = tail_pieces(t, out, 0)
        run_phases([pt], "ct", sub, sp, tp, tail._node, hub=ttnn.CoreCoord(0, 0), sem_bar=7)
        return pt.outputs[0], pt.outputs[1]

    def note(e, key, value):  # logged at once: a later hang must not lose a reading
        e[key] = value
        logger.info(f"V41_SK_C trial {e['trial']} {key} = {json.dumps(value)}")

    def reference(host, out, which):
        """the FFN's arithmetic in fp32 on the dequantized weights, chips ``which``: silu(x Wg) * (x Wu) Wd weighted and summed
        over the chip's selected experts (no clamp; LoFi, bfp4 and the clamp make this a PCC reading, not a bar)"""
        deq = [tuple(ttnn.to_torch(ttnn.get_device_tensors(w)[0]).float().reshape(a, b) for w, (a, b) in zip(tr, ((H, INTER), (H, INTER), (INTER, H)))) for tr in triples]
        got = [ttnn.to_torch(d).float().reshape(32, H) for d in ttnn.get_device_tensors(out)]
        ids, wts, xg_t, L = host["ids"], host["wts"], host["xg"], host["L"]
        pccs, maxabs, masked = [], [], []
        for ci in which:
            r, c = ci // tp, ci % tp
            local0 = (r * tp + c) * EPC
            ref = torch.zeros(32, H)
            x = torch.zeros(32, H)
            for h in range(sp):
                x[16 * h : 16 * h + L] = xg_t[h, c, :L].bfloat16().float()
            for l in range(EPC):
                e = local0 + l
                w = torch.zeros(32)
                for h in range(sp):
                    for t in range(L):
                        m = ids[h, c, t] == e
                        if m.any():
                            w[16 * h + t] = wts[h, c, t][m].sum()
                if not (w > 0).any():
                    continue
                wg_, wu_, wd_ = deq[l % NTRIPLE]
                gte, up = x @ wg_, x @ wu_
                act = (torch.nn.functional.silu(gte) * up).bfloat16().float()
                ref += w[:, None] * (act @ wd_)
            a, b = got[ci].flatten().double(), ref.flatten().double()
            ok = torch.isfinite(a)
            pccs.append(float(torch.corrcoef(torch.stack([a[ok], b[ok]]))[0, 1]) if int(ok.sum()) > 1 else None)
            maxabs.append(float((a[ok] - b[ok]).abs().max()) if int(ok.sum()) else None)
            masked.append(int((~ok).sum()))
        return {"chips": list(which), "pcc": pccs, "max_abs": maxabs, "non_finite_masked": masked, "ref_max": float(ref.abs().max())}

    for trial in range(trials):
        L = (16, 12, 16)[trial % 3]
        host, t = inputs(1000 + trial, L)
        e = {"trial": trial, "L": L}
        keep = []
        if only in ("", "ffn", "seg"):
            o1, o2 = ffn_std(t), ffn_std(t)
            note(e, "ffn_standalone_twice_words", words(o1, o2))
            fin = []
            for ci, pa in enumerate(chips(o1)):  # inf words in the FFN's output; where are they?
                bad_ = (~torch.isfinite(pa.float())).nonzero().flatten()
                rows_ = sorted({int(i) // H for i in bad_.tolist()})[:8]
                cols_ = sorted({int(i) % H // 32 for i in bad_.tolist()})
                fin.append({"chip": ci, "non_finite": int(bad_.numel()), "rows": rows_, "col_tiles": cols_[:8], "n_col_tiles": len(cols_),
                            "finite_max": float(pa.float()[torch.isfinite(pa.float())].abs().max()) if bad_.numel() < pa.numel() else None})
            note(e, "ffn_non_finite", fin)
            keep += [o1, o2]
            if only != "seg":
                o3 = ffn_seg(t)
                note(e, "ffn_seg_ca_vs_standalone_words", words(o1, o3))
                note(e, "pool_ca", getattr(run_phases, "last_pool", None))
                keep.append(o3)
            if trial == 0 and only != "seg":
                note(e, "ffn_vs_host_reference", reference(host, o1, list(range(sp * tp))))
        if only in ("", "tail", "seg"):
            if only == "tail":
                o1 = ffn_std(t)
                keep.append(o1)
            y1, s1 = tail_std(t, o1)
            y2, s2 = tail_std(t, o1)
            note(e, "tail_standalone_twice_words", [words(y1, y2), words(s1, s2)])
            keep += [y1, s1, y2, s2]
            if only != "seg":
                y3, s3 = tail_seg(t, o1)
                note(e, "tail_seg_ct_vs_standalone_words", [words(y1, y3), words(s1, s3)])
                note(e, "pool_ct", getattr(run_phases, "last_pool", None))
                keep += [y3, s3]
        if only in ("", "seg"):
            seg1 = segment(t)
            note(e, "pool_c", getattr(run_phases, "last_pool", None))
            note(e, "segment_vs_standalone_words", dict(zip(NAMES, [words(a, b) for a, b in zip([o1, y1, s1], seg1)])))
            seg2 = segment(t)
            note(e, "segment_twice_words", dict(zip(NAMES, [words(a, b) for a, b in zip(seg1, seg2)])))
            where = []
            for n, a, b in zip(NAMES, [o1, y1, s1], seg1):
                for ci, (pa, pb) in enumerate(zip(chips(a), chips(b))):
                    for idx in (pa != pb).nonzero().flatten().tolist()[:3]:
                        where.append([n, ci, idx, float(pa[idx]), float(pb[idx])])
            note(e, "where", where[:12])
            keep += seg1 + seg2
        result["trials"].append(e)
        for u in keep + list(t.values()):
            ttnn.deallocate(u)
    if only in ("", "seg"):
        ins = [inputs(2000 + i, 16)[1] for i in range(calls)]
        eager = [[chips(u) for u in segment(t)] for t in ins]
        ttnn.synchronize_device(sub)
        tid = ttnn.begin_trace_capture(sub, cq_id=0)
        traced = [segment(t) for t in ins]
        ttnn.end_trace_capture(sub, tid, cq_id=0)
        bad = []
        for rep_ in range(3):
            ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(sub)
            for c, outs in enumerate(traced):
                for n, u, ref in zip(NAMES, outs, eager[c]):
                    ws = sum(int((p != q).sum()) for p, q in zip(chips(u), ref))
                    if ws:
                        bad.append([rep_, c, n, ws])
        ttnn.release_trace(sub, tid)
        result["traced_vs_eager"] = {"calls": calls, "replays": 3, "differing": len(bad), "first": bad[:8]}
        logger.info(f"V41_SK_C_TRACED {json.dumps(result['traced_vs_eager'])}")
        for outs in traced:
            for u in outs:
                ttnn.deallocate(u)
        t0 = ins[0]

        def keep_first(outs):
            for u in outs[1:]:
                ttnn.deallocate(u)
            return outs[0]

        result["us_ffn_standalone"] = _trace_us(sub, lambda: ffn_std(t0), calls, replays)
        result["us_pair_standalone"] = _trace_us(sub, lambda: keep_first(standalone(t0)), calls, replays)
        result["us_segment"] = _trace_us(sub, lambda: keep_first(segment(t0)), calls, replays)
        logger.info(f"V41_SK_C_TIME {json.dumps({k: v for k, v in result.items() if k.startswith('us_')})}")
        for t in ins:
            for u in t.values():
                ttnn.deallocate(u)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out_path = os.environ.get("V41_SK_OUT")
    if out_path:
        json.dump(result, open(out_path, "w"), indent=1)
    for e in result["trials"]:
        for k, v in e.items():
            if k.endswith("_words"):
                assert all(x == 0 for x in (v.values() if isinstance(v, dict) else v if isinstance(v, list) else [v])), (k, v)
    if "traced_vs_eager" in result:
        assert result["traced_vs_eager"]["differing"] == 0, result["traced_vs_eager"]
