# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The q / kv projection chain as one program a chip (``SkQKV``,
``tt/v41/sk_attn.py``), on a stage's (2, 4) submesh with the model's shapes (hidden 5,120, q_lora 1,280, head_dim 512,
64 heads; random weights, bfp8). Against the stage decoder's ops (``batch_decode._attention``'s first three lines:
``ttnn.linear`` on ``attention.dense_program_config``, ``V41Collectives.tp_all_reduce``, ``ttnn.rms_norm``,
``fp8_qdq``), both after the same ``xq = fp8_qdq(x)``:

* closeness of ``qr``, ``kv``, ``q`` (PCC, relative error, max |diff|, the share of bit-equal values);
* checks of the program's own parts: ``q`` against ``DecodeDense(wq_b)(fp8_qdq(qr))`` on the program's own ``qr``
  (the in-kernel QDQ and the wq_b product: bit-identical expected), every chip of a TP row equal (the all-reduce);
* time under trace (``test_sk_chain._trace_us``): the reference's eight programs and the one program.

Results: ``V41_SK_RESULT`` in the log and ``V41_SK_OUT``."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _stats, _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.attention import DENSE_COMPUTE_CONFIG, dense_program_config
from models.demos.deepseek_v3_d_p.tt.v41.ccl import V41Collectives
from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import DecodeDense
from models.demos.deepseek_v3_d_p.tt.v41.qdq import fp8_qdq
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkQKV

HIDDEN, Q_LORA, HEAD_DIM, HEADS, EPS = 5120, 1280, 512, 64, 1e-6


def _per_chip(t):
    return [ttnn.to_torch(d).float()[0, 0] for d in ttnn.get_device_tensors(t)]


def _cmp(got, ref):
    g, r = torch.stack(got), torch.stack(ref)
    s = _stats(g, r)
    s["bit_equal_share"] = round((g == r).double().mean().item(), 6)
    return s


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_qkv(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rows, tp = tuple(sub.shape)
    torch.manual_seed(287)
    grid = sub.compute_with_storage_grid_size()
    result = {"submesh": [rows, tp], "grid": [grid.x, grid.y]}
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))
    replicate = ttnn.ReplicateTensorToMesh(sub)

    def weight(k, n, dim):
        w = torch.randn(1, 1, k, n) / k**0.5
        return ttnn.from_torch(w, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(dim))

    wq_a, wkv = weight(HIDDEN, Q_LORA, 2), weight(HIDDEN, HEAD_DIM, 2)
    wq_b = weight(Q_LORA, HEADS * HEAD_DIM, 3)
    gamma = lambda n: ttnn.from_torch(
        (1 + 0.1 * torch.randn(1, 1, 1, n)).to(torch.bfloat16),
        device=sub,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=replicate,
    )
    q_norm, kv_norm = gamma(Q_LORA), gamma(HEAD_DIM)
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, HIDDEN).to(torch.bfloat16),
        device=sub,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=shard(3),
    )
    ccl = V41Collectives(sub)

    def dense(t, w, block, one_d=False):
        cfg = dense_program_config(t.shape[-2], w.shape[-2], w.shape[-1], block, one_d=one_d)
        return ttnn.linear(t, w, program_config=cfg, compute_kernel_config=DENSE_COMPUTE_CONFIG)

    def reference(xq):  # batch_decode._attention's first three lines, V41_DECODE_DENSE=linear
        qr = ttnn.rms_norm(ccl.tp_all_reduce(dense(xq, wq_a, 5)), weight=q_norm, epsilon=EPS)
        q = dense(fp8_qdq(qr), wq_b, 5, one_d=True)
        kv = ttnn.rms_norm(ccl.tp_all_reduce(dense(xq, wkv, 5)), weight=kv_norm, epsilon=EPS)
        return qr, kv, q

    sk = SkQKV(wq_a, wkv, wq_b, q_norm, kv_norm, EPS, sub, wqb_late=False, timers=True, fidelity="hifi4")
    sk_late = SkQKV(wq_a, wkv, wq_b, q_norm, kv_norm, EPS, sub, wqb_late=True, timers=True, fidelity="hifi4")
    sk_h2 = SkQKV(wq_a, wkv, wq_b, q_norm, kv_norm, EPS, sub, wqb_late=False, fidelity="hifi2")
    sk_after = SkQKV(wq_a, wkv, wq_b, q_norm, kv_norm, EPS, sub, wqb_late=2, timers=True, fidelity="hifi4")
    result.update({"payload": sk.PAYLOAD, "ring_blocks": sk.RING, "blk": sk.BLK, "x_senders": sk.X_SENDERS})
    xq = fp8_qdq(x)
    ref = [_per_chip(t) for t in reference(xq)]
    outs = sk(xq)
    got = [_per_chip(t) for t in outs]
    failures = []
    for name, g, r in zip(("qr", "kv", "q"), got, ref):
        result[name] = _cmp(g, r)
    # the all-reduce: every chip of a TP row the same qr and kv
    same = [all(torch.equal(g[r * tp], g[r * tp + c]) for c in range(tp)) for g in got[:2] for r in range(rows)]
    result["tp_rows_equal"] = f"{sum(same)}/{len(same)}"
    if not all(same):
        failures.append("qr / kv differ between the chips of a TP row")
    # the in-kernel QDQ and the wq_b product, on the program's own qr
    q_own = _per_chip(DecodeDense(wq_b, sub, segments=1)(fp8_qdq(outs[0])))
    eq = [torch.equal(a, b) for a, b in zip(got[2], q_own)]
    result["q_vs_decode_dense_on_own_qr"] = f"{sum(eq)}/{len(eq)} chips bit-identical"
    result["q_vs_decode_dense_on_own_qr_stats"] = _cmp(got[2], q_own)
    # a host check of the norm on the program's own all-reduce (fp32 statistics; the program's y is not an output)
    for name in ("qr", "kv"):
        if result[name]["pcc"] < 0.999:
            failures.append(f"{name}: PCC {result[name]['pcc']}")
    # the HiFi4 form's q against DecodeDense at HiFi2 on the same qr: bit-identical means HiFi4 changes nothing in the
    # bf16 x bfp8 products (recorded, not a failure)

    def ref_fn():
        qr, kv, q = reference(xq)
        ttnn.deallocate(qr)
        ttnn.deallocate(kv)
        return q

    def sk_fn(m):
        def fn():
            qr, kv, q = m(xq)
            ttnn.deallocate(qr)
            ttnn.deallocate(kv)
            return q

        return fn

    # an fp32 host truth for qr and kv on TP row 0 (the device's xq and dequantized bfp8 weights, fp32 sums and norm):
    # how far each device path is from it
    xs, was, wks = _per_chip(xq), _per_chip(wq_a), _per_chip(wkv)
    gq, gk = (_per_chip(g)[0][0] for g in (q_norm, kv_norm))
    host = {}
    for name, ws_, g in (("qr", was, gq), ("kv", wks, gk)):
        y = sum(xs[c].double() @ ws_[c].double() for c in range(tp))
        host[name] = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS) * g.double()).float()
    for i, name in enumerate(("qr", "kv")):
        result[f"{name}_ref_vs_host"] = _cmp([ref[i][0]], [host[name]])
        result[f"{name}_sk_vs_host"] = _cmp([got[i][0]], [host[name]])
    # the HiFi2 form: its closeness to the reference, beside the HiFi4 form's above
    h2 = [_per_chip(t) for t in sk_h2(xq)]
    for name, g, r in zip(("qr", "kv", "q"), h2, ref):
        result[f"{name}_hifi2"] = _cmp(g, r)
    for i, name in enumerate(("qr", "kv")):
        result[f"{name}_sk_hifi2_vs_host"] = _cmp([h2[i][0]], [host[name]])
    # the late form: the same values (only when wq_b's reads are issued changes)
    late = [_per_chip(t) for t in sk_late(xq)] + [_per_chip(t) for t in sk_after(xq)]
    eq = [torch.equal(a, b) for g, h in zip(got + got, late) for a, b in zip(g, h)]
    result["late_vs_early"] = f"{sum(eq)}/{len(eq)} chip outputs bit-identical"
    if not all(eq):
        failures.append("the late form differs from the early one")
    arms = (
        ("reference_us", ref_fn),
        ("sk_qkv_us", sk_fn(sk)),
        ("sk_qkv_late_us", sk_fn(sk_late)),
        ("sk_qkv_hifi2_us", sk_fn(sk_h2)),
        ("sk_qkv_after_us", sk_fn(sk_after)),
    )
    for rep in (1, 2):
        for name, fn in arms:
            result[f"{name}_{rep}"] = _trace_us(sub, fn, calls, replays)
    med = lambda n: [result[f"{n}_{r}"]["median"] for r in (1, 2)]
    result["saved_us"] = round(min(med("reference_us")) - max(med("sk_qkv_us")), 1)
    result["saved_late_us"] = round(min(med("reference_us")) - max(med("sk_qkv_late_us")), 1)
    result["saved_after_us"] = round(min(med("reference_us")) - max(med("sk_qkv_after_us")), 1)
    # the hub's phase timestamps, cycles from the hub reader's start, every chip: the last traced call of each form
    # (an eager call's cross-chip launch skew inflates the exchange)
    names = ["row_mcast", "partials_in", "exchange_done", "stats_in", "r_mcast", "qr_in", "wqb_row_mcast", "hub_wqb_in"]
    for label, m in (("early", sk), ("late", sk_late), ("after", sk_after)):
        chips = []
        for d in ttnn.get_device_tensors(m.timer):
            v = ttnn.to_torch(d).flatten().to(torch.int64) & 0xFFFFFFFF
            ts = v[4:13].tolist()
            chips.append([(ts[i + 1] - ts[0]) & 0xFFFFFFFF for i in range(len(names))])
        result[f"hub_cycles_{label}_traced"] = {n: [c[i] for c in chips] for i, n in enumerate(names)}
    # which reference op is imprecise: the bf16-accumulated ttnn.linear partials against fp32 host partials (TP row 0)
    for name, w, ws_ in (("wq_a", wq_a, was), ("wkv", wkv, wks)):
        part = _per_chip(dense(xq, w, 5))
        truth = [(xs[c].double() @ ws_[c].double()).float() for c in range(tp)]
        result[f"{name}_linear_partial_vs_host"] = _cmp(part[:tp], truth)
        result[f"{name}_decode_dense_partial_vs_host"] = _cmp(_per_chip(DecodeDense(w, sub, segments=1)(xq))[:tp], truth)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures
