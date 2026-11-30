# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The chain probe:
``x <- x @ W_l`` for ``V41_SK_LAYERS`` products as ONE persistent program a chip
(``tt/v41/stage_chain.py`` DenseChain) against the same chain as that many ``DecodeDense`` programs and as that many
``ttnn.linear`` programs on the served dense compute config, on every chip of the Galaxy (no fabric), for square bfp8
weights of side ``V41_SK_DIMS``. Exactness: DenseChain's output bit-identical to the DecodeDense chain's on every
chip; the distance of each to an fp32 reference of the dequantized weights. Time: each chain under trace
(``V41_SK_REPLAYS`` replays of ``V41_SK_CALLS`` calls, the best and the median a call). No model weights; minutes on
the Galaxy. Results: ``V41_SK_RESULT`` in the log, ``V41_SK_OUT``."""

import json
import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.v41.attention import DENSE_COMPUTE_CONFIG
from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import DecodeDense
from models.demos.deepseek_v3_d_p.tt.v41.stage_chain import DenseChain


def _trace_us(mesh_device, fn, calls: int, replays: int) -> dict:
    for _ in range(2):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = [fn() for _ in range(calls)]
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    times = []
    for _ in range(replays):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        times.append((time.perf_counter() - t0) / calls * 1e6)
    ttnn.release_trace(mesh_device, tid)
    for o in outs:
        ttnn.deallocate(o)
    return {"best": round(min(times), 1), "median": round(statistics.median(times), 1), "max": round(max(times), 1)}


def _stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.double().flatten(), b.double().flatten()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rel = ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
    return {"pcc": round(pcc, 7), "rel": round(rel, 6), "max_abs": round((a - b).abs().max().item(), 5)}


def _host(t) -> torch.Tensor:
    return torch.cat([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)])


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_chain(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 8))
    layers = int(os.environ.get("V41_SK_LAYERS", 10))
    dims = [int(d) for d in os.environ.get("V41_SK_DIMS", "1024,2048,5120").split(",")]
    sp, tp = tuple(mesh_device.shape)
    chips = sp * tp
    torch.manual_seed(278)
    grid = mesh_device.compute_with_storage_grid_size()
    result = {"mesh": [sp, tp], "grid": [grid.x, grid.y], "layers": layers, "dims": {}}
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    shard = ttnn.ShardTensor2dMesh(mesh_device, (sp, tp), dims=(0, 1))
    failures = []
    for D in dims:
        ws, w_deq = [], []
        for _ in range(layers):
            w_host = torch.randn(1, 1, D, D) / D**0.5
            w = ttnn.to_device(
                ttnn.from_torch(w_host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=replicate),
                mesh_device,
            )
            ws.append(w)
            w_deq.append(ttnn.to_torch(ttnn.get_device_tensors(w)[0]).float()[0, 0])
        x_host = torch.randn(sp, tp, 32, D).to(torch.bfloat16)
        x = ttnn.from_torch(x_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard)
        chain = DenseChain(ws, mesh_device)
        dds = [DecodeDense(w, mesh_device) for w in ws]
        assert all(d.S == 1 for d in dds), [d.S for d in dds]

        def run_dd():
            h = x
            for d in dds:
                n = d(h)
                if h is not x:
                    ttnn.deallocate(h)
                h = n
            return h

        def run_linear():
            h = x
            for w in ws:
                n = ttnn.linear(h, w, compute_kernel_config=DENSE_COMPUTE_CONFIG)
                if h is not x:
                    ttnn.deallocate(h)
                h = n
            return h

        # the fp32 reference: the dequantized weights, the row in fp32 throughout
        ref = x_host.view(chips, 32, D).float()
        for wd in w_deq:
            ref = ref @ wd
        got_chain = _host(chain(x)).view(chips, 32, D)
        got_dd = _host(run_dd()).view(chips, 32, D)
        got_lin = _host(run_linear()).view(chips, 32, D)
        equal_chips = [bool(torch.equal(got_chain[c], got_dd[c])) for c in range(chips)]
        mb = D * D * W_TILE_BYTES / 1e6
        entry = {
            "D": D,
            "KT": chain.KT,
            "blk": chain.BLK,
            "cores_with_columns": sum(1 for u in chain.units if u),
            "mb_a_product": round(mb, 3),
            "chain_equal_dd_chips": f"{sum(equal_chips)}/{chips}",
            "chain_vs_ref": _stats(got_chain, ref),
            "dd_vs_ref": _stats(got_dd, ref),
            "linear_vs_ref": _stats(got_lin, ref),
            "chain_vs_linear": _stats(got_chain, got_lin),
        }
        for name, fn in (("chain", lambda: chain(x)), ("dd", run_dd), ("linear", run_linear)):
            t = _trace_us(mesh_device, fn, calls, replays)
            entry[f"{name}_us"] = t
            entry[f"{name}_us_a_product"] = round(t["median"] / layers, 2)
        bytes_us = mb / 400e3 * 1e6  # the product's weight bytes at 400 GB/s (best measured dense rate)
        entry["bytes_us_at_400"] = round(bytes_us, 2)
        over = entry["dd_us_a_product"] - bytes_us
        saved = entry["dd_us_a_product"] - entry["chain_us_a_product"]
        entry["dd_overhead_us_a_product"] = round(over, 2)
        entry["saved_us_a_product"] = round(saved, 2)
        entry["saved_share_of_overhead"] = round(saved / over, 3) if over > 0 else None
        entry["chain_gbps"] = round(mb * layers / entry["chain_us"]["median"] * 1e3, 1)
        entry["dd_gbps"] = round(mb * layers / entry["dd_us"]["median"] * 1e3, 1)
        logger.info(f"sk chain D={D}: {entry}")
        result["dims"][str(D)] = entry
        if not all(equal_chips):
            failures.append(f"D={D}: chain not bit-identical to the DecodeDense chain on {chips - sum(equal_chips)} chips")
        for w in ws:
            ttnn.deallocate(w)
        ttnn.deallocate(x)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures


W_TILE_BYTES = 1088 / 1024
