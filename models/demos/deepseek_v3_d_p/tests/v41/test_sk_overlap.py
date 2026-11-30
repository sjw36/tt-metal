# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The weight-overlap probe:
can the persistent program read a product's weights while it runs a phase that
reads none? ``OverlapChain`` (``tt/v41/stage_chain.py``), ten products on column-sharded square bfp8 weights, with a
compute-only phase of ``R`` tile matmuls before each layer's products, at ``V41_SK_DIMS`` and ``V41_SK_PHASES``:

  hand-off   no weights read, no phase: the hand-offs and the products' compute on what lies in L1;
  products   no phase: the chain (bit-identical to DenseChain);
  phase      no weights read, the phase: the phase and the hand-offs;
  serial     the phase, nothing read ahead of the row;
  overlap    the phase, each core's whole share of the product read ahead of the row.

The phase's time is ``phase - hand-off``, the weight reads' ``products - hand-off``; the overlap hides
``serial - overlap`` of the smaller of the two. Every arm that reads the weights must equal DenseChain's output on
every chip. Time under trace as ``test_sk_chain.py``. Results: ``V41_SK_RESULT`` in the log, ``V41_SK_OUT``."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _host, _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import column_memory_config
from models.demos.deepseek_v3_d_p.tt.v41.stage_chain import DenseChain, OverlapChain

W_TILE_BYTES = 1088 / 1024


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_overlap(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 8))
    layers = int(os.environ.get("V41_SK_LAYERS", 10))
    dims = [int(d) for d in os.environ.get("V41_SK_DIMS", "2048,5120").split(",")]
    phases = [int(r) for r in os.environ.get("V41_SK_PHASES", "64,256,1024").split(",")]
    sp, tp = tuple(mesh_device.shape)
    chips = sp * tp
    torch.manual_seed(278)  # test_sk_chain's seed (the weights of a D differ from when 1,024 is not run first)
    grid = mesh_device.compute_with_storage_grid_size()
    result = {"mesh": [sp, tp], "grid": [grid.x, grid.y], "layers": layers, "dims": {}}
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    shard = ttnn.ShardTensor2dMesh(mesh_device, (sp, tp), dims=(0, 1))
    failures = []
    for D in dims:
        ws = []
        for _ in range(layers):
            w_host = torch.randn(1, 1, D, D) / D**0.5
            w_h = ttnn.from_torch(w_host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=replicate)
            ws.append(ttnn.to_device(w_h, mesh_device, memory_config=column_memory_config(mesh_device, D)))
        x_host = torch.randn(sp, tp, 32, D).to(torch.bfloat16)
        x = ttnn.from_torch(x_host, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard)
        ref = _host(DenseChain(ws, mesh_device)(x)).view(chips, 32, D)
        mb = D * D * W_TILE_BYTES / 1e6
        probe = OverlapChain(ws, mesh_device)
        full = probe.blocks_a_core
        entry = {"D": D, "mb_a_product": round(mb, 3), "blocks_a_core": full, "phases": {}}

        def timed(name, chain, check):
            if check:
                got = _host(chain(x)).view(chips, 32, D)
                eq = sum(bool(torch.equal(got[c], ref[c])) for c in range(chips))
                entry[f"{name}_equal_chips"] = f"{eq}/{chips}"
                if eq != chips:
                    failures.append(f"D={D} {name}: {chips - eq} chips differ from DenseChain")
            t = _trace_us(mesh_device, lambda: chain(x), calls, replays)
            return t["median"]

        handoff = timed("handoff", OverlapChain(ws, mesh_device, noread=True), False)
        products = timed("products", OverlapChain(ws, mesh_device), True)
        products_ahead = timed("products_ahead", OverlapChain(ws, mesh_device, pre=full), True)
        entry.update(handoff_us=handoff, products_us=products, products_ahead_us=products_ahead)
        for R in phases:
            phase = timed(f"phase{R}", OverlapChain(ws, mesh_device, phase_r=R, noread=True), False)
            serial = timed(f"serial{R}", OverlapChain(ws, mesh_device, phase_r=R), True)
            overlap = timed(f"overlap{R}", OverlapChain(ws, mesh_device, phase_r=R, pre=full), True)
            p_us, w_us = phase - handoff, products - handoff
            hidden = serial - overlap
            entry["phases"][str(R)] = {
                "phase_us": phase,
                "serial_us": serial,
                "overlap_us": overlap,
                "phase_alone_us": round(p_us, 1),
                "products_alone_us": round(w_us, 1),
                "hidden_us": round(hidden, 1),
                "hidden_share_of_min": round(hidden / min(p_us, w_us), 3) if min(p_us, w_us) > 0 else None,
                "overlap_vs_ideal_us": round(overlap - (handoff + max(p_us, w_us)), 1),
            }
        logger.info(f"sk overlap D={D}: {entry}")
        result["dims"][str(D)] = entry
        for w in ws:
            ttnn.deallocate(w)
        ttnn.deallocate(x)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not failures, failures
