# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The chain probe, column-sharded:
``DenseChain`` (core 0's hand-off, one K segment a column) on
column-sharded weights (``decode_dense.column_memory_config``: a column's K tiles one contiguous shard, a block one
read) against the same chain on interleaved weights, the ``DecodeDense`` chain on both layouts and the
``ttnn.linear`` chain, on every chip of the Galaxy (no fabric). The same seed, rows and weights as
``test_sk_chain.py``. Exactness: the column-sharded chain bit-identical to the interleaved chain and to the
column-sharded DecodeDense chain on every chip (the arithmetic is the same; only the read changes). Time under
trace as ``test_sk_chain.py``. Results: ``V41_SK_RESULT`` in the log, ``V41_SK_OUT``."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _host, _stats, _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.attention import DENSE_COMPUTE_CONFIG
from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import DecodeDense, column_memory_config
from models.demos.deepseek_v3_d_p.tt.v41.stage_chain import DenseChain

W_TILE_BYTES = 1088 / 1024


def _chain(fns, x):
    def run():
        h = x
        for f in fns:
            n = f(h)
            if h is not x:
                ttnn.deallocate(h)
            h = n
        return h

    return run


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_chain_col(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 8))
    layers = int(os.environ.get("V41_SK_LAYERS", 10))
    dims = [int(d) for d in os.environ.get("V41_SK_DIMS", "1024,2048,5120").split(",")]
    sp, tp = tuple(mesh_device.shape)
    chips = sp * tp
    torch.manual_seed(278)  # test_sk_chain's seed: the same weights and rows
    grid = mesh_device.compute_with_storage_grid_size()
    result = {"mesh": [sp, tp], "grid": [grid.x, grid.y], "layers": layers, "dims": {}}
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    shard = ttnn.ShardTensor2dMesh(mesh_device, (sp, tp), dims=(0, 1))
    failures = []
    for D in dims:
        ws, wcs = [], []
        for _ in range(layers):
            w_host = torch.randn(1, 1, D, D) / D**0.5
            w_h = ttnn.from_torch(w_host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=replicate)
            ws.append(ttnn.to_device(w_h, mesh_device))
            wcs.append(ttnn.to_device(w_h, mesh_device, memory_config=column_memory_config(mesh_device, D)))
        x_host = torch.randn(sp, tp, 32, D).to(torch.bfloat16)
        x = ttnn.from_torch(x_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard)
        mb = D * D * W_TILE_BYTES / 1e6
        bytes_us = mb / 400e3 * 1e6
        chain, chain_col = DenseChain(ws, mesh_device), DenseChain(wcs, mesh_device)
        assert chain_col.col_contig and not chain.col_contig
        dd = [DecodeDense(w, mesh_device, segments=1) for w in ws]
        dd_col = [DecodeDense(w, mesh_device, segments=1) for w in wcs]
        got = _host(chain(x)).view(chips, 32, D)
        got_col = _host(chain_col(x)).view(chips, 32, D)
        got_dd_col = _host(_chain(dd_col, x)()).view(chips, 32, D)
        eq_chain = [bool(torch.equal(got_col[c], got[c])) for c in range(chips)]
        eq_dd = [bool(torch.equal(got_col[c], got_dd_col[c])) for c in range(chips)]
        entry = {
            "D": D,
            "mb_a_product": round(mb, 3),
            "bytes_us_at_400": round(bytes_us, 2),
            "chain_col_equal_chain_chips": f"{sum(eq_chain)}/{chips}",
            "chain_col_equal_dd_col_chips": f"{sum(eq_dd)}/{chips}",
            "chain_col_vs_chain": _stats(got_col, got),
        }
        if not (all(eq_chain) and all(eq_dd)):
            failures.append(f"D={D}: column-sharded chain not bit-identical ({entry})")
        arms = {
            "chain": lambda: chain(x),
            "chain_col": lambda: chain_col(x),
            "dd": _chain(dd, x),
            "dd_col": _chain(dd_col, x),
            "linear": _chain(
                [lambda h, w=w: ttnn.linear(h, w, compute_kernel_config=DENSE_COMPUTE_CONFIG) for w in ws], x
            ),
        }
        for name, fn in arms.items():
            t = _trace_us(mesh_device, fn, calls, replays)
            entry[f"{name}_us"] = t
            entry[f"{name}_us_a_product"] = round(t["median"] / layers, 2)
            entry[f"{name}_gbps"] = round(mb * layers / t["median"] * 1e3, 1)
        for ref in ("dd", "dd_col"):
            over = entry[f"{ref}_us_a_product"] - bytes_us
            saved = entry[f"{ref}_us_a_product"] - entry["chain_col_us_a_product"]
            entry[f"chain_col_saved_share_of_{ref}_overhead"] = round(saved / over, 3) if over > 0 else None
        entry["chain_col_above_bytes_us_a_product"] = round(entry["chain_col_us_a_product"] - bytes_us, 2)
        logger.info(f"sk chain col D={D}: {entry}")
        result["dims"][str(D)] = entry
        for w in ws + wcs:
            ttnn.deallocate(w)
        ttnn.deallocate(x)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures
