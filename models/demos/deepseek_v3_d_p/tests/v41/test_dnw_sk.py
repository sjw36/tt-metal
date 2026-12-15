# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The
op-level probe of ``V41_DNW=qkv`` / ``qkv.n`` (``SkQKV``'s wq_b read by the writer, NoC 1) and ``V41_DNW=out``
(``SkOut``'s wo_b read by the writer), each against the served form in the same job, on a stage's (2, 4) submesh with
``test_sk_qkv.py``'s and ``test_sk_out.py``'s shapes and data (random weights, bfp8):

* exactness: every output of every chip bit-identical to the served form's (the bytes and their L1 addresses are the
  same; only which RISC and NoC fetch them changes);
* time under trace (``test_sk_chain._trace_us``), two passes in the order served, candidates, served, candidates;
* the hub's phase timestamps (and ``SkOut``'s core 1), the last traced call of each form.

``V41_DNW_PARTS`` (default ``qkv,out``) selects the parts. Results: ``V41_DNW_SK`` in the log and ``V41_DNW_OUT``."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import column_memory_config
from models.demos.deepseek_v3_d_p.tt.v41.qdq import fp8_qdq
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import DNW, SkOut, SkQKV

HIDDEN, Q_LORA, HEAD_DIM, HEADS, EPS = 5120, 1280, 512, 64, 1e-6  # test_sk_qkv.py
GROUPS, IN_PER_GROUP, RANK = 8, 4096, 1024  # test_sk_out.py
QKV_STAMPS = ["row_mcast", "partials_in", "exchange_done", "stats_in", "r_mcast", "qr_in", "wqb_row_mcast", "hub_wqb_in"]
OUT_HUB = ["group_row", "wa_in", "fabric_open", "qr_in", "wob_row", "wob_in", "parts_in", "ready", "exchange_done", "end"]
OUT_CORE1 = ["group_row", "wa_in", "after_fabric", "wob_row", "wob_in", "end"]


def _raw(t):
    """every chip's tensor as raw words (bit equality, NaN-safe)"""
    out = []
    for d in ttnn.get_device_tensors(t):
        x = ttnn.to_torch(d)
        out.append(x.view(torch.int16) if x.dtype == torch.bfloat16 else x.view(torch.int32))
    return out


def _differ(a, b):
    """chips whose words differ, and how many words"""
    return {i: int((x != y).sum()) for i, (x, y) in enumerate(zip(a, b)) if not torch.equal(x, y)}


def _timer(m, names, first, base):
    chips = []
    for d in ttnn.get_device_tensors(m.timer):
        v = (ttnn.to_torch(d).flatten().to(torch.int64) & 0xFFFFFFFF).tolist()
        chips.append([(v[first + i] - v[base]) & 0xFFFFFFFF for i in range(len(names))])
    return {n: [c[i] for c in chips] for i, n in enumerate(names)}


def _times(sub, arms, calls, replays, result):
    for rep in (1, 2):
        for name, fn in arms:
            result[f"{name}_us_{rep}"] = _trace_us(sub, fn, calls, replays)
    ref = arms[0][0]
    for name, _ in arms[1:]:
        result[f"{name}_saved_us"] = [
            round(result[f"{ref}_us_{r}"]["median"] - result[f"{name}_us_{r}"]["median"], 1) for r in (1, 2)
        ]


def _qkv(sub, rows, tp, calls, replays, result, failures):
    torch.manual_seed(287)
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))

    def weight(k, n, dim):
        w = torch.randn(1, 1, k, n) / k**0.5
        return ttnn.from_torch(w, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(dim))

    wq_a, wkv = weight(HIDDEN, Q_LORA, 2), weight(HIDDEN, HEAD_DIM, 2)
    wq_b = weight(Q_LORA, HEADS * HEAD_DIM, 3)
    gamma = lambda n: ttnn.from_torch(
        (1 + 0.1 * torch.randn(1, 1, 1, n)).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(sub),
    )
    q_norm, kv_norm = gamma(Q_LORA), gamma(HEAD_DIM)
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, HIDDEN).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        mesh_mapper=shard(3),
    )
    xq = fp8_qdq(x)
    forms = {
        "after": SkQKV(wq_a, wkv, wq_b, q_norm, kv_norm, EPS, sub, wqb_late="after", timers=True, fidelity="hifi4", dnw=0),
        "qkv": SkQKV(wq_a, wkv, wq_b, q_norm, kv_norm, EPS, sub, wqb_late="after", timers=True, fidelity="hifi4", dnw=1),
        "qkv_n": SkQKV(wq_a, wkv, wq_b, q_norm, kv_norm, EPS, sub, wqb_late="after", timers=True, fidelity="hifi4", dnw=2),
    }
    sk = forms["after"]
    result["qkv_shape"] = {"KT": sk.KT, "NA": sk.NA, "NK": sk.NK, "KB": sk.KB, "NQ": sk.NQ, "BLK": sk.BLK, "RING": sk.RING,
                           "cores": sk.n_cores, "units": [len(u) for u in sk.qunits]}
    ref = [_raw(t) for t in sk(xq)]
    for name in ("qkv", "qkv_n"):
        for rep in range(3):  # three eager calls: the flag word is reset every call
            got = [_raw(t) for t in forms[name](xq)]
            d = {o: _differ(g, r) for o, g, r in zip(("qr", "kv", "q"), got, ref)}
            result[f"qkv_{name}_call{rep}_differ"] = {o: v for o, v in d.items() if v}
            if any(d.values()):
                failures.append(f"SkQKV {name} call {rep} differs from after: {d}")

    def fn(m):
        def f():
            qr, kv, q = m(xq)
            ttnn.deallocate(qr)
            ttnn.deallocate(kv)
            return q

        return f

    _times(sub, [(f"qkv_{n}", fn(m)) for n, m in forms.items()], calls, replays, result)
    for n, m in forms.items():
        result[f"qkv_{n}_hub_cycles"] = _timer(m, QKV_STAMPS, 5, 4)


def _out(sub, rows, tp, calls, replays, result, failures):
    torch.manual_seed(292)
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))
    wo_a = ttnn.from_torch(
        torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5,
        device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1),
    )
    wo_b = ttnn.from_torch(
        torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5,
        device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2),
    )
    o = ttnn.from_torch(
        torch.randn(1, GROUPS, 32, IN_PER_GROUP).to(torch.bfloat16),
        device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1),
    )
    # the served form (sk_out_for: V41_SK_OUT_COL=1, V41_SK_WOB=balanced, V41_SK_WA=start, one link, blocking sends)
    wa_col = ttnn.to_device(ttnn.from_device(wo_a), sub, memory_config=column_memory_config(sub, IN_PER_GROUP))
    wb_col = ttnn.to_device(ttnn.from_device(wo_b), sub, memory_config=column_memory_config(sub, GROUPS * RANK // tp))
    kw = dict(wob_late="balanced", wa_late="start", links=1, nb_send=0, fidelity="hifi4", timers=True)
    forms = {"col": SkOut(wa_col, wb_col, sub, dnw=0, **kw), "out": SkOut(wa_col, wb_col, sub, dnw=1, **kw)}
    sk = forms["col"]
    result["out_shape"] = {"G": sk.G, "KA": sk.KA, "NA": sk.NA, "KB": sk.KB, "NB": sk.NB, "BLK": sk.BLK, "RING": sk.RING,
                           "col": sk.col, "units": [len(u) for u in sk.bunits]}
    ref = _raw(sk(o))
    for rep in range(3):
        d = _differ(_raw(forms["out"](o)), ref)
        result[f"out_out_call{rep}_differ"] = d
        if d:
            failures.append(f"SkOut out call {rep} differs from col: {d}")
    _times(sub, [(f"out_{n}", (lambda m: lambda: m(o))(m)) for n, m in forms.items()], calls, replays, result)
    for n, m in forms.items():
        result[f"out_{n}_hub_cycles"] = _timer(m, OUT_HUB, 5, 4)
        result[f"out_{n}_core1_cycles"] = _timer(m, OUT_CORE1, 21, 20)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_dnw_sk(mesh_device, device_params):
    assert not DNW, f"V41_DNW={sorted(DNW)}: the probe builds its forms itself; run it with V41_DNW unset"
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    parts = [p for p in os.environ.get("V41_DNW_PARTS", "qkv,out").split(",") if p]
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rows, tp = tuple(sub.shape)
    grid = sub.compute_with_storage_grid_size()
    result = {"submesh": [rows, tp], "grid": [grid.x, grid.y], "parts": parts, "calls": calls, "replays": replays}
    failures = []
    for part in parts:
        {"qkv": _qkv, "out": _out}[part](sub, rows, tp, calls, replays, result, failures)
    result["failures"] = failures
    logger.info(f"V41_DNW_SK {json.dumps(result)}")
    out = os.environ.get("V41_DNW_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures
