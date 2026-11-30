# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The attention's output chain as one program a chip (``SkOut``,
``tt/v41/sk_attn.py``), on a stage's (2, 4) submesh with the model's shapes (8 groups of 4,096, rank 1,024, hidden
5,120; random weights, bfp8). Against ``TtV41Attention._o_proj``'s ops on the decode tile with
``V41_DECODE_CONCAT=qdq``: ``wo_a`` (``ttnn.linear``, 1D config, block 8), ``fp8_qdq`` into the concatenated shape,
``wo_b`` (``ttnn.linear``), ``tp_reduce_scatter``. Closeness (PCC, relative error, the share of bit-equal values),
the wo_b product checked against ``DecodeDense`` on the program's own row, and time under trace for the two
``wo_b`` read orders. Results: ``V41_SK_RESULT`` and ``V41_SK_OUT``."""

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
from models.demos.deepseek_v3_d_p.tt.v41.qdq import fp8_qdq
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkOut

GROUPS, IN_PER_GROUP, RANK, HIDDEN = 8, 4096, 1024, 5120


def _per_chip(t):
    return [ttnn.to_torch(d).float()[0] for d in ttnn.get_device_tensors(t)]


def _cmp(got, ref):
    g, r = torch.stack(got), torch.stack(ref)
    s = _stats(g, r)
    s["bit_equal_share"] = round((g == r).double().mean().item(), 6)
    return s


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_out(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rows, tp = tuple(sub.shape)
    torch.manual_seed(292)
    grid = sub.compute_with_storage_grid_size()
    result = {"submesh": [rows, tp], "grid": [grid.x, grid.y]}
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
    ccl = V41Collectives(sub)
    g_local = GROUPS // tp

    def reference():  # TtV41Attention._o_proj, decode tile, V41_DECODE_CONCAT=qdq
        cfg = dense_program_config(32, IN_PER_GROUP, RANK, 8, one_d=True)
        low = ttnn.linear(o, wo_a, program_config=cfg, compute_kernel_config=DENSE_COMPUTE_CONFIG)
        quant = fp8_qdq(low, out_shape=(1, 1, 32, g_local * RANK))
        ttnn.deallocate(low)
        out = ttnn.linear(quant, wo_b, compute_kernel_config=DENSE_COMPUTE_CONFIG)
        ttnn.deallocate(quant)
        y = ccl.tp_reduce_scatter(out)
        ttnn.deallocate(out)
        return y

    sk = SkOut(wo_a, wo_b, sub, wob_late=1, fidelity="hifi4", timers=True)  # form
    sk_early = SkOut(wo_a, wo_b, sub, wob_late=0, fidelity="hifi4")
    sk_h2 = SkOut(wo_a, wo_b, sub, wob_late=1, fidelity="hifi2")
    sk_h2e = SkOut(wo_a, wo_b, sub, wob_late=0, fidelity="hifi2")
    from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import column_memory_config

    wa_col = ttnn.to_device(ttnn.from_device(wo_a), sub, memory_config=column_memory_config(sub, IN_PER_GROUP))
    wb_col = ttnn.to_device(ttnn.from_device(wo_b), sub, memory_config=column_memory_config(sub, GROUPS * RANK // tp))
    sk_row_wa = SkOut(wa_col, wb_col, sub, wob_late=2, fidelity="hifi4", timers=True, wa_late=1)  # column-sharded
    sk_col = SkOut(wa_col, wb_col, sub, wob_late=2, fidelity="hifi4", timers=True)
    sk_bal = SkOut(wa_col, wb_col, sub, wob_late=3, fidelity="hifi4", timers=True, wa_late=1)  # col, row first
    sk_bal_wa = SkOut(wa_col, wb_col, sub, wob_late=3, fidelity="hifi4", timers=True, wa_late=1, links=2)  # and two links
    result.update({"payload": sk.PAYLOAD, "ring_blocks": sk.RING, "blk": sk.BLK, "per_group": sk.per_group})
    ref = _per_chip(reference())
    got = _per_chip(sk(o))
    got_e = _per_chip(sk_early(o))
    failures = []
    result["y"] = _cmp(got, ref)
    got_b = _per_chip(sk_bal(o)) + _per_chip(sk_bal_wa(o)) + _per_chip(sk_row_wa(o)) + _per_chip(sk_col(o))
    eq = [torch.equal(a, b) for a, b in zip(got * 7, got_e + got_b + _per_chip(sk_h2(o)) + _per_chip(sk_h2e(o)))]
    result["forms_vs_hifi4_row"] = f"{sum(eq)}/{len(eq)} chip outputs bit-identical (early, HiFi2 row, HiFi2 early)"
    result["hifi4_forms_vs_row"] = f"{sum(eq[: 5 * len(got)])}/{5 * len(got)} (early, col row-first, col row-first 2 links, col wa-late, col)"
    if not all(eq[: 5 * len(got)]):  # the HiFi4 forms must agree; HiFi2 truncates the bf16 input
        failures.append("the HiFi4 forms differ")
    if result["y"]["pcc"] < 0.999:
        failures.append(f"y: PCC {result['y']['pcc']}")

    def sk_fn(m):
        return lambda: m(o)

    arms = (
        ("reference_us", reference),
        ("sk_out_us", sk_fn(sk)),
        ("sk_out_early_us", sk_fn(sk_early)),
        ("sk_out_hifi2_us", sk_fn(sk_h2)),
        ("sk_out_hifi2_early_us", sk_fn(sk_h2e)),
        ("sk_out_col_rowfirst_us", sk_fn(sk_bal)),
        ("sk_out_col_rowfirst_2link_us", sk_fn(sk_bal_wa)),
        ("sk_out_col_wa_late_us", sk_fn(sk_row_wa)),
        ("sk_out_col_us", sk_fn(sk_col)),
    )
    for rep in (1, 2):
        for name, fn in arms:
            result[f"{name}_{rep}"] = _trace_us(sub, fn, calls, replays)
    med = lambda n: [result[f"{n}_{r}"]["median"] for r in (1, 2)]
    result["saved_us"] = round(min(med("reference_us")) - max(med("sk_out_us")), 1)
    result["saved_early_us"] = round(min(med("reference_us")) - max(med("sk_out_early_us")), 1)
    result["saved_hifi2_us"] = round(min(med("reference_us")) - max(med("sk_out_hifi2_us")), 1)
    result["saved_hifi2_early_us"] = round(min(med("reference_us")) - max(med("sk_out_hifi2_early_us")), 1)
    # the hub's and core 1's phase timestamps, cycles from each one's start, every chip: the last traced call
    hub_names = ["group_row", "wa_in", "fabric_open", "qr_in", "wob_row", "wob_in", "parts_in", "ready", "exchange_done", "end"]
    probe_names = ["group_row", "wa_in", "after_fabric", "wob_row", "wob_in", "end"]
    for n in ("col_rowfirst", "col_rowfirst_2link", "col_wa_late", "col"):
        result[f"saved_{n}_us"] = round(min(med("reference_us")) - max(med(f"sk_out_{n}_us")), 1)
    for label, m in (("row", sk), ("col_rowfirst", sk_bal), ("col_rowfirst_2link", sk_bal_wa), ("col_wa_late", sk_row_wa), ("col", sk_col)):
        hub, prb = [], []
        for d in ttnn.get_device_tensors(m.timer):
            v = (ttnn.to_torch(d).flatten().to(torch.int64) & 0xFFFFFFFF).tolist()
            hub.append([(v[5 + i] - v[4]) & 0xFFFFFFFF for i in range(len(hub_names))])
            prb.append([(v[21 + i] - v[20]) & 0xFFFFFFFF for i in range(len(probe_names))])
        result[f"hub_cycles_{label}_traced"] = {n: [c[i] for c in hub] for i, n in enumerate(hub_names)}
        result[f"core1_cycles_{label}_traced"] = {n: [c[i] for c in prb] for i, n in enumerate(probe_names)}
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures
