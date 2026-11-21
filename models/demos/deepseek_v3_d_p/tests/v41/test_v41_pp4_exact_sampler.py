# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The exact sampler against the device kernel on one carved (2,4) stage of the (4,8) parent
(stage 3 by default, the stage the served step samples on). In order:

1. **candidates**: every row's 128 fp32 candidates (``DeviceSampler.exact_candidates``) read back against each TP
   chip's fp32 top-32 of the same host logits: values bit for bit, ids as a set, on random logits with near ties;
2. **control law** (``V41_SAMPLER=kernel``): an earlier law test of ``ttnn.sampling`` reproduced (seed
   12345, its three settings in its order, 400 calls of rank 0's 32 rows, 12,800 draws a setting) and a fourth
   setting on a nucleus edge (T 1, p 0.95: the exact top-3 cumulative 0.94961, 0.00039 under p and 0.0004 over
   bf16(0.95)); the frequencies against ``spec_sample.served_probs``, the 0.02 bar and the chi-square;
3. **deterministic bar** (``mode="exact"``): every row's probability vector, support and drawn id, read back from
   the host half (``ExactDraws.last``), against ``served_probs`` and ``draw`` computed here from the same fp32 logits
   and the same uniform, at the four settings and on random rows with random (k, p, T): the largest probability
   deviation (bar ``TOL``), the supports equal, the ids equal;
4. **statistical bar** (exact): the law test of 2 on the exact arm: 0.02 a candidate and chi-square p >= 0.01;
5. **greedy identity**: argmax rows (k 1, p 0, temperature 0) under the exact arm read the kernel's ids, equal to a
   kernel-mode sampler's on the same logits on every row (and how often the kernel's bf16 argmax differs from the
   fp32 one, recorded);
6. **cost of the sampler alone**: eager calls and a captured trace's replays of each arm (device time with a
   synchronize, the read and the host draw apart), 32 rows a rank at the step's shapes;
7. **arm A's ops** (information for the design): ``ttnn.exp`` in fp32 (accurate mode) against ``math.exp`` in
   ulps, and the fp32 sums of ``ttnn.cumsum`` (SFPU) and ``ttnn.sum`` (FPU) against float64.

Every part runs in its own guard so a failure is recorded and the parts after it still run; the bars are asserted at
the end. ``V41_SAMPLING_OUT``: the JSON of every figure. ``V41_PP4_STAGE`` (3), ``V41_SAMPLING_CALLS`` (400),
``V41_XS_PARTS`` (comma list of 1..7, default all).
"""

import json
import os
import struct
import time
from collections import Counter

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import STAGE_SHAPE, carve_stages, release_stages
from models.demos.deepseek_v3_d_p.tests.v41.spec_sample import draw, served_probs
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_sampling import _chi_square, _rows_tensor
from models.demos.deepseek_v3_d_p.tt.v41.batch_decode import ROWS, DeviceSampler
from models.demos.deepseek_v3_d_p.tt.v41.ccl import V41Collectives
from models.demos.deepseek_v3_d_p.tt.v41.exact_sampler import GATHERED, PACKED
from models.demos.deepseek_v3_d_p.tt.v41.pool import V41DecodePool

STAGE = int(os.environ.get("V41_PP4_STAGE", 3))
CALLS = int(os.environ.get("V41_SAMPLING_CALLS", 400))
PARTS = {int(x) for x in os.environ.get("V41_XS_PARTS", "1,2,3,4,5,6,7").split(",") if x}
TOL = 1e-5  # the deterministic bar: |p_arm - p_served_probs| a candidate (over fp32 rounding, under bf16's 1e-3)
LIVE = [4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5]  # eight candidates
# the nucleus edge: bf16-exact logits whose exact top-3 cumulative at T 1 is 0.94961 (0.00039 under p = 0.95, 0.0004
# over bf16(0.95) = 0.94921875): the exact nucleus keeps four, a nucleus cut at bf16 p keeps three
LIVE_EDGE = [4.0, 3.25, 2.75, 0.78125, 0.28125, -0.21875, -0.71875, -1.21875]
FILL = -24.0
# (top_k as the plugin sends it: 0 is none, p, temperature, the live logits): the law test's three, in its order, and the edge
SETTINGS = {
    "t0.6-p0.95": (0, 0.95, 0.6, LIVE),
    "t1.0-p1.0": (0, 1.0, 1.0, LIVE),
    "t1.0-k4-p0.9": (4, 0.9, 1.0, LIVE),
    "t1.0-p0.95-edge": (0, 0.95, 1.0, LIVE_EDGE),
}


def _k_eff(k: int) -> int:
    return max(1, min(k, 32)) if k > 0 else 32


def _sampler(stage, mode: str, seed: int):
    ccl = V41Collectives(stage)
    pool_like = V41DecodePool.__new__(V41DecodePool)  # only gather_sp is needed
    V41DecodePool._init_ccl(pool_like, stage)
    return DeviceSampler(stage, C, ccl, pool_like.gather_sp, seed=seed, mode=mode)


def _buffers(stage, sampler, sp: int, k, p, temp_inv):
    inputs = sampler.host_inputs(k, p, temp_inv)
    return {name: ttnn.to_device(v, stage) for name, v in inputs.items()}


def _settings_inputs(sp: int, k: int, p: float, temperature: float):
    kk = torch.full((sp * ROWS,), _k_eff(k), dtype=torch.int32)
    return kk, torch.full((sp * ROWS,), p), torch.full((sp * ROWS,), 1.0 / temperature)


def _row_logits(sp: int, vocab: int, ids: torch.Tensor, live: list) -> torch.Tensor:
    logits = torch.full((sp, ROWS, vocab), FILL)
    for u in range(ROWS):
        logits[:, u, ids[u]] = torch.tensor(live)
    return logits


def _reference(row: torch.Tensor, k: int, p: float, temperature: float):
    """``served_probs`` on the row's fp32 logits -> [(global id, probability)] in the law's order: the top-32 by
    (-value, id), handed to served_probs already in that order (its own stable sort keeps it)."""
    order = torch.argsort(-row.to(torch.float64), stable=True)[:32]
    cand = [float(x) for x in row[order].tolist()]
    dist = served_probs(cand, k, p, temperature)
    return [(int(order[i]), q) for i, q in dist]


def _parse(gathered, sp: int):
    """The packed read tile -> (values [sp, ROWS, 128] float64, ids [sp, ROWS, 128] int64, kernel [sp, ROWS])."""
    t = ttnn.to_torch(ttnn.get_device_tensors(gathered)[0])[0, 0].to(torch.float64).view(sp, ROWS, PACKED)
    return t[:, :, :GATHERED], t[:, :, GATHERED : 2 * GATHERED].round().to(torch.int64), t[:, 0, 2 * GATHERED :]


def _law_test(stage, sampler, sp: int, vocab: int, ids: torch.Tensor, exact: bool) -> dict:
    """law test at every setting on ``sampler`` (rank 0's 32 rows, CALLS calls)."""
    results = {}
    for name, (k, p, temperature, live) in SETTINGS.items():
        t = _rows_tensor(stage, _row_logits(sp, vocab, ids, live))
        buffers = _buffers(stage, sampler, sp, *_settings_inputs(sp, k, p, temperature))
        if exact:
            sampler.set_rows({(r, u): (_k_eff(k), p, temperature) for r in range(sp) for u in range(ROWS)})
        law = {i: q for i, (_, q) in enumerate(served_probs(live + [FILL] * 24, k, p, temperature))}
        counts, same, total = Counter(), 0, 0
        for _ in range(CALLS):
            got = sampler.read_rows(sampler(ttnn.clone(t), buffers)).view(sp, ROWS)
            for u in range(ROWS):
                where = (ids[u] == int(got[0, u])).nonzero().flatten().tolist()
                counts[where[0] if where else -1] += 1
            same += int((got[1:] == got[0]).sum())
            total += (sp - 1) * ROWS
        n = CALLS * ROWS
        stat, df, pval = _chi_square(counts, law, n)
        res = {
            "draws": n,
            "chi2": round(stat, 1),
            "df": df,
            "p": pval,
            "hist": {i: counts[i] / n for i in sorted(counts)},
            "law": {i: round(q, 6) for i, q in law.items()},
            "support_drawn": sorted(i for i in counts if i >= 0),
            "outside": counts[-1] + sum(c for i, c in counts.items() if i >= 0 and i not in law),
            "max_abs_dev": max(abs(counts[i] / n - law.get(i, 0.0)) for i in range(len(live))),
            "other_ranks_same_draw": same / total,
        }
        res["bar_002"] = res["outside"] == 0 and res["max_abs_dev"] < 0.02
        res["bar_chi2"] = pval >= 0.01
        results[name] = res
        logger.info(f"exact sampler law {'exact' if exact else 'kernel'} {name}: {res}")
        ttnn.deallocate(t)
        if exact:
            sampler.set_rows({})
    return results


def _guard(results: dict, part: str, fn) -> None:
    t0 = time.time()
    try:
        results[part] = fn()
    except Exception as e:  # recorded; the bars at the end see the part missing
        logger.exception(f"exact sampler part {part} failed")
        results[part] = {"error": repr(e)}
    results.setdefault("part_s", {})[part] = round(time.time() - t0, 1)


@pytest.mark.timeout(int(os.environ.get("V41_SAMPLING_TIMEOUT", 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_v41_pp4_exact_sampler(mesh_device, device_params):
    stages = carve_stages(mesh_device)
    stage = stages[STAGE]
    assert tuple(stage.shape) == STAGE_SHAPE
    sp, tp = tuple(stage.shape)
    vocab = C.VOCAB_SIZE
    per_chip = vocab // tp
    results: dict = {"stage": STAGE, "calls": CALLS, "tol": TOL, "settings": {k: v[:3] for k, v in SETTINGS.items()}}
    torch.manual_seed(0)
    ids = torch.stack([torch.randperm(vocab)[: len(LIVE)] for _ in range(ROWS)])  # candidate ids
    try:
        # 2 first: the kernel's seeded stream is the law test's only if nothing seeded the cores before it
        if 2 in PARTS:
            _guard(
                results,
                "control_law",
                lambda: _law_test(stage, _sampler(stage, "kernel", 12345), sp, vocab, ids, False),
            )

        exact = _sampler(stage, "exact", 12345)
        exact.draws.record = True

        def candidates() -> dict:
            g = torch.Generator().manual_seed(1)
            logits = torch.randn(sp, ROWS, vocab, generator=g) * 3
            # near ties: a few rows with the top values within a few fp32 ulps of each other, and exact ties
            for u in range(0, ROWS, 4):
                top = int(logits[0, u].argmax())
                logits[:, u, (top + 7) % vocab] = logits[0, u, top] - 1e-6
                logits[:, u, (top + 11) % vocab] = logits[0, u, top]
            t = _rows_tensor(stage, logits)
            values, cids = exact.exact_candidates(t)
            # per rank: chip (r, 0)'s copy (the gathered candidates are the same on a rank's TP chips)
            bad_values, bad_sets, rows = 0, 0, 0
            for r in range(sp):
                vr = ttnn.to_torch(ttnn.get_device_tensors(values)[r * tp])[0, 0]
                ir = ttnn.to_torch(ttnn.get_device_tensors(cids)[r * tp])[0, 0].round().to(torch.int64)
                for u in range(ROWS):
                    rows += 1
                    want_v, want_i = [], []
                    for j in range(tp):
                        shard = logits[r, u, j * per_chip : (j + 1) * per_chip]
                        order = torch.argsort(-shard.to(torch.float64), stable=True)[:32]
                        want_v.append(shard[order])
                        want_i.append(order + j * per_chip)
                    want_v, want_i = torch.cat(want_v), torch.cat(want_i)
                    got = dict(zip(ir[u].tolist(), vr[u].tolist()))
                    want = dict(zip(want_i.tolist(), want_v.tolist()))
                    if set(got) != set(want):
                        bad_sets += 1
                    elif any(struct_bits(got[x]) != struct_bits(want[x]) for x in want):
                        bad_values += 1
            for x in (t, values, cids):
                ttnn.deallocate(x)
            return {"rows": rows, "id_sets_differ": bad_sets, "values_differ_bitwise": bad_values}

        if 1 in PARTS:
            _guard(results, "candidates", candidates)

        def deterministic() -> dict:
            out = {}
            g = torch.Generator().manual_seed(2)
            cases = []
            for name, (k, p, temperature, live) in SETTINGS.items():
                logits = _row_logits(sp, vocab, ids, live)
                cases.append((name, logits, {(r, u): (k, p, temperature) for r in range(sp) for u in range(ROWS)}))
            logits = torch.randn(sp, ROWS, vocab, generator=g) * 3
            params = {}
            ks, ps, ts = [0, 1, 4, 8, 32], [1.0, 0.95, 0.9, 0.5], [0.6, 1.0, 1.5]
            for r in range(sp):
                for u in range(ROWS):
                    pick = torch.randint(0, 60, (3,), generator=g).tolist()
                    params[(r, u)] = (ks[pick[0] % 5], ps[pick[1] % 4], ts[pick[2] % 3])
            cases.append(("random", logits, params))
            for name, logits, params in cases:
                t = _rows_tensor(stage, logits)
                k = torch.tensor([_k_eff(params[(r, u)][0]) for r in range(sp) for u in range(ROWS)], dtype=torch.int32)
                p = torch.tensor([params[(r, u)][1] for r in range(sp) for u in range(ROWS)])
                ti = torch.tensor([1.0 / params[(r, u)][2] for r in range(sp) for u in range(ROWS)])
                buffers = _buffers(stage, exact, sp, k, p, ti)
                exact.set_rows({key: (_k_eff(a), b, c) for key, (a, b, c) in params.items()})
                worst, support_bad, id_order_bad, draw_bad, n = 0.0, 0, 0, 0, 0
                refs = {key: _reference(logits[key[0], key[1]], *params[key]) for key in params}
                for _ in range(10):
                    exact.read_rows(exact(ttnn.clone(t), buffers))
                    for rec in exact.draws.last:
                        key = tuple(rec["row"])
                        ref = refs[key]
                        n += 1
                        if rec["support"] != len(ref):
                            support_bad += 1
                            continue
                        if rec["ids"][: len(ref)] != [a for a, _ in ref]:
                            id_order_bad += 1
                            continue
                        dev = max(abs(rec["probs"][j] - q) for j, (_, q) in enumerate(ref))
                        dev = max(dev, max((abs(x) for x in rec["probs"][len(ref) :]), default=0.0))
                        worst = max(worst, dev)
                        if draw(ref, rec["u"]) != rec["token"]:
                            draw_bad += 1
                out[name] = {
                    "rows_checked": n,
                    "max_prob_dev": worst,
                    "support_differs": support_bad,
                    "support_ids_differ": id_order_bad,
                    "draw_differs": draw_bad,
                    "bar": worst <= TOL and support_bad == 0 and id_order_bad == 0 and draw_bad == 0,
                }
                logger.info(f"exact sampler deterministic {name}: {out[name]}")
                exact.set_rows({})
                ttnn.deallocate(t)
            return out

        if 3 in PARTS:
            _guard(results, "deterministic", deterministic)
        if 4 in PARTS:
            exact.draws.record = False
            _guard(results, "exact_law", lambda: _law_test(stage, exact, sp, vocab, ids, True))
            exact.draws.record = True

        def greedy() -> dict:
            g = torch.Generator().manual_seed(3)
            logits = torch.randn(sp, ROWS, vocab, generator=g) * 4
            # near ties in bf16: the runner-up within half a bf16 ulp of the max on every other row
            for u in range(0, ROWS, 2):
                top = int(logits[0, u].argmax())
                v = float(logits[0, u, top])
                logits[:, u, (top + 5) % vocab] = v * (1 - 2**-10)
            t = _rows_tensor(stage, logits)
            kern = _sampler(stage, "kernel", 7)
            args = (torch.ones(sp * ROWS, dtype=torch.int32), torch.zeros(sp * ROWS), torch.ones(sp * ROWS))
            bk = _buffers(stage, kern, sp, *args)
            be = _buffers(stage, exact, sp, *args)
            exact.set_rows({})
            a = kern.read_rows(kern(ttnn.clone(t), bk)).view(sp, ROWS)
            b = exact.read_rows(exact(ttnn.clone(t), be)).view(sp, ROWS)
            fp32 = logits.argmax(dim=-1)
            ttnn.deallocate(t)
            return {
                "rows": sp * ROWS,
                "exact_equals_kernel": int((a == b).sum()),
                "kernel_differs_from_fp32_argmax": int((a != fp32).sum()),
            }

        if 5 in PARTS:
            _guard(results, "greedy", greedy)

        def cost() -> dict:
            out = {}
            g = torch.Generator().manual_seed(4)
            logits = torch.randn(sp, ROWS, vocab, generator=g) * 3
            t = _rows_tensor(stage, logits)
            args = _settings_inputs(sp, 0, 1.0, 1.0)  # T 1, no nucleus on every row: the sweep's sampling
            every = {(r, u): (32, 1.0, 1.0) for r in range(sp) for u in range(ROWS)}
            exact.draws.record = False  # the step's draw records nothing (recording took 5 ms)
            for mode in ("kernel", "exact"):
                s = exact if mode == "exact" else _sampler(stage, "kernel", 11)
                b = _buffers(stage, s, sp, *args)
                s.set_rows(every)
                for _ in range(3):
                    s.read_rows(s(ttnn.clone(t), b))
                dev, read, host = [], [], []
                for _ in range(30):
                    x = ttnn.clone(t)
                    ttnn.synchronize_device(stage)
                    t0 = time.perf_counter()
                    gathered = s(x, b)
                    ttnn.synchronize_device(stage)
                    t1 = time.perf_counter()
                    s.read_rows(gathered)
                    t2 = time.perf_counter()
                    dev.append(t1 - t0)
                    read.append(t2 - t1)
                    host.append(s.draws.last_s if s.exact else 0.0)
                    ttnn.deallocate(gathered)
                rec = {
                    "eager_issue_and_device_ms": round(1e3 * sorted(dev)[len(dev) // 2], 3),
                    "read_and_host_ms": round(1e3 * sorted(read)[len(read) // 2], 3),
                    "host_draw_ms": round(1e3 * sorted(host)[len(host) // 2], 3),
                }
                # traced: the clone and the sampler captured once, replayed
                try:
                    x0 = ttnn.clone(t)
                    tid = ttnn.begin_trace_capture(stage, cq_id=0)
                    gathered = s(ttnn.clone(x0), b)
                    ttnn.end_trace_capture(stage, tid, cq_id=0)
                    tid2 = ttnn.begin_trace_capture(stage, cq_id=0)
                    y = ttnn.clone(x0)
                    ttnn.end_trace_capture(stage, tid2, cq_id=0)
                    for _ in range(3):
                        ttnn.execute_trace(stage, tid, cq_id=0, blocking=True)
                    rep, clone_only, rd = [], [], []
                    for _ in range(50):
                        ttnn.synchronize_device(stage)
                        t0 = time.perf_counter()
                        ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
                        ttnn.synchronize_device(stage)
                        t1 = time.perf_counter()
                        s.read_rows(gathered)
                        rd.append(time.perf_counter() - t1)
                        rep.append(t1 - t0)
                        t0 = time.perf_counter()
                        ttnn.execute_trace(stage, tid2, cq_id=0, blocking=False)
                        ttnn.synchronize_device(stage)
                        clone_only.append(time.perf_counter() - t0)
                    rec["traced_replay_ms"] = round(1e3 * sorted(rep)[len(rep) // 2], 3)
                    rec["traced_clone_only_ms"] = round(1e3 * sorted(clone_only)[len(clone_only) // 2], 3)
                    rec["traced_read_and_host_ms"] = round(1e3 * sorted(rd)[len(rd) // 2], 3)
                    ttnn.release_trace(stage, tid)
                    ttnn.release_trace(stage, tid2)
                    ttnn.deallocate(y)
                except Exception as e:
                    rec["traced_error"] = repr(e)
                s.set_rows({})
                out[mode] = rec
                logger.info(f"exact sampler cost {mode}: {rec}")
            ttnn.deallocate(t)
            return out

        if 6 in PARTS:
            _guard(results, "cost", cost)

        def arm_a_ops() -> dict:
            out = {}
            mapper = ttnn.ReplicateTensorToMesh(stage)
            x = torch.linspace(-30.0, 0.0, ROWS * 1024).view(1, 1, ROWS, 1024).to(torch.float32)
            tx = ttnn.from_torch(x, device=stage, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
            e = ttnn.to_torch(ttnn.get_device_tensors(ttnn.exp(tx, fast_and_approximate_mode=False))[0]).double()
            want = torch.exp(x.double())
            ulp = (torch.nextafter(want.float(), torch.tensor(float("inf"))).double() - want.float().double()).abs()
            err = ((e - want).abs() / ulp).flatten()
            rel = ((e - want).abs() / want).flatten()
            out["exp_fp32_accurate"] = {
                "max_ulps": float(err.max()),
                "median_ulps": float(err.median()),
                "max_rel": float(rel.max()),
            }
            w = torch.rand(1, 1, ROWS, 32, generator=torch.Generator().manual_seed(5)).to(torch.float32)
            tw = ttnn.from_torch(w, device=stage, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
            want_c = torch.cumsum(w.double(), dim=-1)
            for name, fn in (
                ("cumsum", lambda: ttnn.cumsum(tw, dim=3)),
                ("sum_fpu", lambda: ttnn.sum(tw, dim=3, keepdim=True)),
            ):
                try:
                    got = ttnn.to_torch(ttnn.get_device_tensors(fn())[0]).double()
                    ref = want_c if name == "cumsum" else want_c[..., -1:]
                    got = got[..., : ref.shape[-1]]
                    out[name] = {"max_rel_err": float(((got - ref).abs() / ref.abs()).max()), "fp32_eps": 2**-23}
                except Exception as ex:
                    out[name] = {"error": repr(ex)}
            return out

        if 7 in PARTS:
            _guard(results, "arm_a_ops", arm_a_ops)
    finally:
        release_stages(mesh_device, stages)
    logger.info("V41_EXACT_SAMPLER_RESULT " + json.dumps(results, default=str))
    out_path = os.environ.get("V41_SAMPLING_OUT")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1, default=str)
    # the bars: the exact arm passes both, the control is recorded (miss)
    failures = [p for p, r in results.items() if isinstance(r, dict) and "error" in r]
    assert not failures, f"parts failed: {failures}"
    if 1 in PARTS:
        c = results["candidates"]
        assert c["id_sets_differ"] == 0 and c["values_differ_bitwise"] == 0, c
    if 3 in PARTS:
        bad = {k: v for k, v in results["deterministic"].items() if not v["bar"]}
        assert not bad, f"deterministic bar missed: {bad}"
    if 4 in PARTS:
        bad = {k: v for k, v in results["exact_law"].items() if not (v["bar_002"] and v["bar_chi2"])}
        assert not bad, f"statistical bar missed on the exact arm: {list(bad)}"
    if 5 in PARTS:
        assert results["greedy"]["exact_equals_kernel"] == results["greedy"]["rows"], results["greedy"]


def struct_bits(x: float) -> int:
    """An fp32 value's bits (the candidates are compared bit for bit)."""
    return struct.unpack("<I", struct.pack("<f", x))[0]
