# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The
balanced persistent chain ``DenseChain2`` (K segments over the grid, the hand-off by each owner's multicast) at
S = 1 and at DecodeDense's balanced S, against ``DenseChain``, the ``DecodeDense`` chain at the same S and
at S = 1, and the ``ttnn.linear`` chain, on every chip of the Galaxy (no fabric). Exactness: DenseChain2 at S
bit-identical to the DecodeDense chain at S on every chip; at S > 1 its distance to the bit-identical chain
(PCC, the share of equal values, and whether each row's argmax over the output agrees). Time under trace as
``test_sk_chain.py``. Results: ``V41_SK_RESULT`` in the log, ``V41_SK_OUT``."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _host, _stats, _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.attention import DENSE_COMPUTE_CONFIG
from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import DecodeDense
from models.demos.deepseek_v3_d_p.tt.v41.stage_chain import DenseChain, DenseChain2, balanced_segments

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
def test_sk_chain2(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 8))
    layers = int(os.environ.get("V41_SK_LAYERS", 10))
    dims = [int(d) for d in os.environ.get("V41_SK_DIMS", "1024,2048,5120").split(",")]
    sp, tp = tuple(mesh_device.shape)
    chips = sp * tp
    torch.manual_seed(278)  # test_sk_chain's seed: the same weights and rows
    grid = mesh_device.compute_with_storage_grid_size()
    n_cores = grid.x * grid.y
    result = {"mesh": [sp, tp], "grid": [grid.x, grid.y], "layers": layers, "dims": {}}
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    shard = ttnn.ShardTensor2dMesh(mesh_device, (sp, tp), dims=(0, 1))
    failures = []
    for D in dims:
        ws = []
        for _ in range(layers):
            w_host = torch.randn(1, 1, D, D) / D**0.5
            ws.append(
                ttnn.to_device(
                    ttnn.from_torch(w_host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=replicate),
                    mesh_device,
                )
            )
        x_host = torch.randn(sp, tp, 32, D).to(torch.bfloat16)
        x = ttnn.from_torch(x_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard)
        KT = D // 32
        S_bal = balanced_segments(KT, KT, n_cores)
        mb = D * D * W_TILE_BYTES / 1e6
        bytes_us = mb / 400e3 * 1e6
        entry = {"D": D, "S_balanced": S_bal, "mb_a_product": round(mb, 3), "bytes_us_at_400": round(bytes_us, 2)}
        chain1 = DenseChain(ws, mesh_device)
        got_chain1 = _host(chain1(x)).view(chips, 32, D)
        dd1 = [DecodeDense(w, mesh_device, segments=1) for w in ws]
        arms = {"chain1": lambda: chain1(x), "dd_S1": _chain(dd1, x)}
        for S in sorted({1, S_bal}):
            c2 = DenseChain2(ws, mesh_device, segments=S)
            dds = dd1 if S == 1 else [DecodeDense(w, mesh_device, segments=S) for w in ws]
            got_c2 = _host(c2(x)).view(chips, 32, D)
            got_dd = _host(_chain(dds, x)()).view(chips, 32, D)
            eq = [bool(torch.equal(got_c2[c], got_dd[c])) for c in range(chips)]
            a2, a1 = got_c2.argmax(-1), got_chain1.argmax(-1)
            entry[f"chain2_S{S}"] = {
                "cores_with_units": c2.cores_with_units,
                "busiest_core_tiles": c2.busiest_tiles,
                "equal_dd_same_S_chips": f"{sum(eq)}/{chips}",
                "vs_chain1": _stats(got_c2, got_chain1),
                "vs_chain1_equal_values": round(float((got_c2 == got_chain1).float().mean()), 6),
                "vs_chain1_row_argmax_equal": f"{int((a2 == a1).sum())}/{a1.numel()}",
            }
            if not all(eq):
                failures.append(f"D={D} S={S}: not bit-identical to DecodeDense(S={S}) on {chips - sum(eq)} chips")
            arms[f"chain2_S{S}"] = (lambda c=c2: c(x))
            if S != 1:
                arms[f"dd_S{S}"] = _chain(dds, x)
        arms["linear"] = _chain([lambda h, w=w: ttnn.linear(h, w, compute_kernel_config=DENSE_COMPUTE_CONFIG) for w in ws], x)
        for name, fn in arms.items():
            t = _trace_us(mesh_device, fn, calls, replays)
            entry[f"{name}_us"] = t
            entry[f"{name}_us_a_product"] = round(t["median"] / layers, 2)
            entry[f"{name}_gbps"] = round(mb * layers / t["median"] * 1e3, 1)
        dd = entry["dd_S1_us_a_product"]
        over = dd - bytes_us
        for S in sorted({1, S_bal}):
            saved = dd - entry[f"chain2_S{S}_us_a_product"]
            entry[f"chain2_S{S}"]["saved_share_of_dd_S1_overhead"] = round(saved / over, 3) if over > 0 else None
            entry[f"chain2_S{S}"]["above_bytes_us_a_product"] = round(entry[f"chain2_S{S}_us_a_product"] - bytes_us, 2)
        logger.info(f"sk chain2 D={D}: {entry}")
        result["dims"][str(D)] = entry
        for w in ws:
            ttnn.deallocate(w)
        ttnn.deallocate(x)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures
