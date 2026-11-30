# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The inline TP exchange:
``DenseChainTP`` (``tt/v41/stage_chain.py``), a column-parallel chain over TP
groups of 4 chips in each mesh row, the all-gather between products done inside the one program a chip over the
fabric. On the Galaxy's (4, 8) mesh: eight TP groups at once, each with its own rows. Exactness: each chip's last
product bit-identical to the same chain run as separate programs (``DecodeDense`` on the chip's column slice, the
row gathered on the host between products). Time under trace (as ``test_sk_chain.py``): the chain with the
exchange, the same program without it (``exchange=False``, a wrong row: the exchange's cost is the difference),
and ten ``DecodeDense`` programs on the slice (no gather). Results: ``V41_SK_RESULT`` in the log, ``V41_SK_OUT``."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _stats, _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import DecodeDense, column_memory_config
from models.demos.deepseek_v3_d_p.tt.v41.stage_chain import DenseChainTP

TP = 4
W_TILE_BYTES = 1088 / 1024


def _per_chip(t, rows, cols):
    d = ttnn.get_device_tensors(t)
    return [[ttnn.to_torch(d[r * cols + c]).float()[0, 0] for c in range(cols)] for r in range(rows)]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_tp(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 8))
    layers = int(os.environ.get("V41_SK_LAYERS", 10))
    dims = [int(d) for d in os.environ.get("V41_SK_DIMS", "1024,2048,5120").split(",")]
    rows, cols = tuple(mesh_device.shape)
    groups = cols // TP
    torch.manual_seed(283)
    grid = mesh_device.compute_with_storage_grid_size()
    result = {"mesh": [rows, cols], "grid": [grid.x, grid.y], "tp": TP, "layers": layers, "dims": {}}
    mapper_w = ttnn.ShardTensor2dMesh(mesh_device, (rows, cols), dims=(None, 1))
    mapper_x = ttnn.ShardTensor2dMesh(mesh_device, (rows, cols), dims=(0, 1))
    failures = []
    for D in dims:
        DC = D // TP
        ws = []
        for _ in range(layers):
            w_full = torch.randn(D, D) / D**0.5
            w_host = torch.stack([w_full[:, (c % TP) * DC : (c % TP + 1) * DC] for c in range(cols)]).unsqueeze(0)
            w_h = ttnn.from_torch(w_host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper_w)
            ws.append(ttnn.to_device(w_h, mesh_device, memory_config=column_memory_config(mesh_device, D)))
        xg = torch.randn(rows, groups, 32, D).to(torch.bfloat16)  # one row block a TP group
        x_host = torch.stack([torch.stack([xg[r, c // TP] for c in range(cols)]) for r in range(rows)])
        x = ttnn.from_torch(x_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper_x)

        # the reference: separate programs, the row gathered on the host between products
        dds = [DecodeDense(w, mesh_device, segments=1) for w in ws]
        h = x
        for li, dd in enumerate(dds):
            yd = dd(h)
            parts = _per_chip(yd, rows, cols)  # [r][c] -> [32, DC]
            if li + 1 < layers:
                nxt = torch.stack(
                    [torch.stack([torch.cat(parts[r][(c // TP) * TP : (c // TP + 1) * TP], -1) for c in range(cols)]) for r in range(rows)]
                ).to(torch.bfloat16)
                if h is not x:
                    ttnn.deallocate(h)
                h = ttnn.from_torch(nxt, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper_x)
                ttnn.deallocate(yd)
            else:
                ref = parts
        chain = DenseChainTP(ws, mesh_device, tp=TP, exchange=True)
        probe = DenseChainTP(ws, mesh_device, tp=TP, exchange=False)
        chain_m = DenseChainTP(ws, mesh_device, tp=TP, exchange=True, mcast=True)  # the second form
        got = _per_chip(chain(x), rows, cols)
        eq = [torch.equal(got[r][c], ref[r][c]) for r in range(rows) for c in range(cols)]
        got_m = _per_chip(chain_m(x), rows, cols)
        eq_m = [torch.equal(got_m[r][c], ref[r][c]) for r in range(rows) for c in range(cols)]
        g_all = torch.stack([torch.stack(row) for row in got])
        r_all = torch.stack([torch.stack(row) for row in ref])
        mb_chip = D * DC * W_TILE_BYTES / 1e6
        entry = {
            "D": D,
            "cols_a_chip": DC,
            "payload": chain.PAYLOAD,
            "row_part_bytes_a_chip": DC * 32 * 2,
            "mb_a_product_a_chip": round(mb_chip, 3),
            "equal_chips": f"{sum(eq)}/{len(eq)}",
            "mcast_equal_chips": f"{sum(eq_m)}/{len(eq_m)}",
            "vs_ref": _stats(g_all, r_all),
        }
        if not all(eq):
            failures.append(f"D={D}: not bit-identical on {len(eq) - sum(eq)} chips")
        if not all(eq_m):
            failures.append(f"D={D}: the multicast form not bit-identical on {len(eq_m) - sum(eq_m)} chips")

        def dd_chain():  # ten DecodeDense programs on the slice, the input row reused (no gather): the compute's time
            outs = [d(x) for d in dds]
            for o in outs[:-1]:
                ttnn.deallocate(o)
            return outs[-1]

        arms = (
            ("tp_chain", lambda: chain(x)),
            ("tp_chain_mcast", lambda: chain_m(x)),
            ("tp_probe_no_exchange", lambda: probe(x)),
            ("dd_x10", dd_chain),
        )
        for name, fn in arms:
            t = _trace_us(mesh_device, fn, calls, replays)
            entry[f"{name}_us"] = t
            entry[f"{name}_us_a_product"] = round(t["median"] / layers, 2)
        ex = entry["tp_chain_us"]["median"] - entry["tp_probe_no_exchange_us"]["median"]
        entry["exchange_us_a_call"] = round(ex, 1)
        entry["exchange_us_each"] = round(ex / (layers - 1), 2)  # layers - 1 exchanges a call (and one ready round)
        entry["exchange_gbps_a_chip_out"] = round(DC * 32 * 2 * (TP - 1) / (ex / (layers - 1)) / 1e3, 2) if ex > 0 else None
        exm = entry["tp_chain_mcast_us"]["median"] - entry["tp_probe_no_exchange_us"]["median"]
        entry["mcast_exchange_us_a_call"] = round(exm, 1)
        entry["mcast_exchange_us_each"] = round(exm / (layers - 1), 2)
        logger.info(f"sk tp D={D}: {entry}")
        result["dims"][str(D)] = entry
        for w in ws:
            ttnn.deallocate(w)
        ttnn.deallocate(x)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures
