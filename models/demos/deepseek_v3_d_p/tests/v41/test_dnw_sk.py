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

``V41_DNW_PARTS`` (default ``qkv,out``) selects the parts; ``qkvs`` and ``outs`` (correction) are
the two programs in the served short arm's form, run under the baseline's words. Results: ``V41_DNW_SK`` in the log and ``V41_DNW_OUT``."""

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


def _qkvs(sub, rows, tp, calls, replays, result, failures):
    """SkQKV as the served short arm runs it (correction): built as ``sk_qkv_for`` builds it (the env's
    defaults; run under the baseline's words), called as ``batch_decode._attention`` calls it: ``kvw`` (BFP8_ROWS pool,
    the compressed layers) with ``xrows`` (their index rows, written by the writers of the cores with no projection
    column, which are ``qkv.n``'s), and ``kvw16`` (a BF16_RM pool, layers 0 and 1, no ``xrows``); q where ``l1q``
    puts it. Each form writes its own copy of the pool; every output and the whole pool compared, every chip."""
    from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig
    from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat
    from models.demos.deepseek_v3_d_p.tt.v41.rope import cos_sin

    torch.manual_seed(683)
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))
    rep = ttnn.ReplicateTensorToMesh(sub)
    dram = ttnn.DRAM_MEMORY_CONFIG

    def weight(k, n, dim):
        w = torch.randn(1, 1, k, n) / k**0.5
        return ttnn.from_torch(w, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(dim))

    wq_a, wkv = weight(HIDDEN, Q_LORA, 2), weight(HIDDEN, HEAD_DIM, 2)
    wq_b = weight(Q_LORA, HEADS * HEAD_DIM, 3)
    gamma = lambda n: ttnn.from_torch(
        (1 + 0.1 * torch.randn(1, 1, 1, n)).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT, mesh_mapper=rep,
    )
    q_norm, kv_norm = gamma(Q_LORA), gamma(HEAD_DIM)
    forms = {n: SkQKV(wq_a, wkv, wq_b, q_norm, kv_norm, EPS, sub, tp=tp, timers=True, dnw=d) for n, d in
             (("served", 0), ("qkv_n", 2))}
    sk = forms["served"]
    result["qkvs_shape"] = {"wqb_late": sk.wqb_late, "cores": sk.n_cores, "NP": sk.NP,
                            "units": [len(u) for u in sk.qunits]}
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, HIDDEN).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        mesh_mapper=shard(3),
    )
    xq = fp8_qdq(x)
    trans = ttnn.from_torch(get_rot_transformation_mat(), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            mesh_mapper=rep)
    cos, sin = (
        ttnn.from_torch(t.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        for t in cos_sin(DeepSeekV41FlashConfig, True, torch.randint(0, 266240, (32,)))
    )
    stride, dst_base, pool_rows = 64, 130, 2304
    ring = ttnn.from_torch(torch.randperm(stride)[:32].to(torch.int32).view(1, 1, 1, 32), device=sub,
                           dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram, mesh_mapper=rep)
    # xrows: test_v41_index_rows' shapes and draws (32 rows, a 128-wide window, 512 selected, the sentinel)
    S = 0xFFFFFFFF
    g = torch.Generator().manual_seed(683)
    window = torch.randint(0, 1 << 20, (1, 1, 32, 128), generator=g, dtype=torch.int64)
    window[torch.rand(window.shape, generator=g) < 0.1] = S
    comp = torch.randint(0, 2176, (1, 1, 32, 512), generator=g, dtype=torch.int64)
    comp[torch.rand(comp.shape, generator=g) < 0.2] = S
    u32 = lambda t: ttnn.from_torch(t.where(t < (1 << 31), t - (1 << 32)).to(torch.int32), device=sub,
                                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram,
                                    mesh_mapper=rep)
    xrows = dict(window=u32(window), compressed=u32(comp), base=4096, stride=2176, users=32)
    pool8 = torch.randn(1, 1, 16 * pool_rows, 32)
    pool16 = torch.randn(1, 1, pool_rows, 512).to(torch.bfloat16)
    pools = {
        (case, n): ttnn.from_torch(
            pool8 if case == "kvw" else pool16, device=sub, dtype=ttnn.bfloat8_b if case == "kvw" else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT if case == "kvw" else ttnn.ROW_MAJOR_LAYOUT, memory_config=dram, mesh_mapper=rep)
        for case in ("kvw", "kvw16") for n in forms
    }

    def call(case, n):
        kw = dict(kvw=dict(cos=cos, sin=sin, trans=trans, pool=pools[(case, n)], ring=ring, dst_base=dst_base,
                           stride=stride, users=32))
        if case == "kvw":
            kw["xrows"] = xrows
        return forms[n](xq, **kw)

    for case in ("kvw", "kvw16"):
        ref = [_raw(t) for t in call(case, "served")]
        for rep_i in range(3):  # three eager calls: the flag word is reset every call
            got = [_raw(t) for t in call(case, "qkv_n")]
            d = {o: _differ(a, b) for o, a, b in zip(("qr", "kv", "q", "xr"), got, ref)}
            result[f"qkvs_{case}_call{rep_i}_differ"] = {o: v for o, v in d.items() if v}
            if any(d.values()):
                failures.append(f"SkQKV {case} qkv_n call {rep_i} differs from served: {d}")
        dp = _differ(_raw(pools[(case, "qkv_n")]), _raw(pools[(case, "served")]))
        result[f"qkvs_{case}_pool_differ"] = dp
        if dp:
            failures.append(f"SkQKV {case}: the qkv_n pool differs from served: {dp}")

        def fn(c, n):
            def f():
                outs = call(c, n)
                for t in outs[:2] + outs[3:]:
                    ttnn.deallocate(t)
                return outs[2]

            return f

        _times(sub, [(f"qkvs_{case}_{n}", fn(case, n)) for n in forms], calls, replays, result)
        for n, m in forms.items():
            result[f"qkvs_{case}_{n}_hub_cycles"] = _timer(m, QKV_STAMPS, 5, 4)


def _outs(sub, rows, tp, calls, replays, result, failures):
    """SkOut as the served short arm runs it (correction): built as ``sk_out_for`` builds it (column copies,
    the env's defaults, ``recv_dram`` the env's), o L1-interleaved (``l1o``), called with the attention site's
    ``hc_post`` as its epilogue (``post``; test_sk_out_post's inputs): ``y`` and the streams compared, every chip."""
    from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import RECV_DRAM, _column_copy

    torch.manual_seed(684)
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))
    wo_a = ttnn.from_torch(
        torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5,
        device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1),
    )
    wo_b = ttnn.from_torch(
        torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5,
        device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2),
    )
    wa, wb = _column_copy(wo_a, sub), _column_copy(wo_b, sub)
    forms = {n: SkOut(wa, wb, sub, tp=tp, recv_dram=RECV_DRAM, timers=True, dnw=d) for n, d in (("served", 0),
                                                                                                ("out", 1))}
    sk = forms["served"]
    result["outs_shape"] = {"recv_dram": RECV_DRAM, "units": [len(u) for u in sk.bunits]}
    W = 4 * HIDDEN // tp
    put = lambda t: ttnn.from_torch(
        t, device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(0, 1)),
    )
    g = torch.Generator().manual_seed(684)
    o = ttnn.from_torch(
        torch.randn(1, GROUPS, 32, IN_PER_GROUP, generator=g).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1), memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    post = (
        put(torch.randn(rows, tp, 32, W, generator=g)),
        put(torch.rand(rows, tp, 32, 4, generator=g) * 2),
        put(torch.rand(rows, tp, 32, 16, generator=g)),
    )
    ref = [_raw(t) for t in sk(o, post=post)]
    for rep_i in range(3):
        got = [_raw(t) for t in forms["out"](o, post=post)]
        d = {n: _differ(a, b) for n, a, b in zip(("y", "streams"), got, ref)}
        result[f"outs_call{rep_i}_differ"] = {n: v for n, v in d.items() if v}
        if any(d.values()):
            failures.append(f"SkOut out (served form) call {rep_i} differs from served: {d}")

    def fn(m):
        def f():
            y, st = m(o, post=post)
            ttnn.deallocate(y)
            return st

        return f

    _times(sub, [(f"outs_{n}", fn(m)) for n, m in forms.items()], calls, replays, result)
    for n, m in forms.items():
        result[f"outs_{n}_hub_cycles"] = _timer(m, OUT_HUB, 5, 4)
        result[f"outs_{n}_core1_cycles"] = _timer(m, OUT_CORE1, 21, 20)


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
        {"qkv": _qkv, "out": _out, "qkvs": _qkvs, "outs": _outs}[part](sub, rows, tp, calls, replays, result, failures)
    result["failures"] = failures
    logger.info(f"V41_DNW_SK {json.dumps(result)}")
    out = os.environ.get("V41_DNW_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures
