# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What one crossing costs on the pipeline's own transport, as a function of its bytes: the two answers priced.

A cross-layer
source served from another stage reaches its consumers either as a **replica** in the consuming stage, kept
current by carrying only the rows each chunk or step adds, or by **carrying it per step**, the whole visible
state crossing whenever it is read. Both run on the pipeline's transport (tests/v41/pp4_pipeline.Boundary: a
``ttnn.D2DStreamService`` pair per carried quantity, leased links, child to child) and differ only in what
crosses, so one sweep over the bytes of a carry prices both: the delta rows a chunk or a step writes, and the
whole source at a list of contexts.

Every pair here is on boundary 2 -> 3, the boundary source 20's crossing takes under both cuts (two hops along
parent axis 0); the literal cut's other crossing boundary, 0 -> 1, is also two hops. The KV payloads are the
pool's and the prefill state's own form, bf16 row-major ``[1, 1, rows, 512]`` replicated over the stage; the
stream pair is the pipeline's ``xp`` (the stream and the pre-mix, fp32 tiled, sharded). No weights.

* ``V41_PP4_XP_ROWS``     rows of the stream pair a chip (2560: the 5,120-row chunk at SP=2); 0 skips it
* ``V41_PP4_KV_ROWS``     KV payload rows, comma separated (at most six pairs a chip with the stream pair)
* ``V41_PP4_REPS``        carries a pair, the first reported apart (it pays the program build)
* ``V41_PP4_OUT``         JSON destination
"""

import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import carve_stages, release_stages, save_json
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import Boundary

XP_ROWS = int(os.environ.get("V41_PP4_XP_ROWS", 2560))
KV_ROWS = [int(x) for x in os.environ.get("V41_PP4_KV_ROWS", "32,5120,16384,65536,262144").split(",") if x.strip()]
REPS = int(os.environ.get("V41_PP4_REPS", 12))
OUT = os.environ.get("V41_PP4_OUT")
B = 2  # boundary 2 -> 3


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_pp4_crossing_price(mesh_device, device_params):
    assert len(KV_ROWS) + (1 if XP_ROWS else 0) <= 6, "a chip has 7 claimable service cores"
    meshes = carve_stages(mesh_device)
    sender, receiver = meshes[B], meshes[B + 1]
    sp, tp = tuple(sender.shape)
    bd = Boundary(sender, receiver, B)
    payloads = {}
    result = {"label": "PP4_CROSSING_PRICE", "boundary": f"{B}->{B + 1}", "reps": REPS, "pairs": []}
    try:
        # every pair before any traffic
        if XP_ROWS:
            width = C.HC_MULT * C.EMB_SIZE // tp + ttnn.TILE_SIZE
            bd.open("xp", (1, 1, XP_ROWS, width), ttnn.float32, ttnn.TILE_LAYOUT, "sharded")
            payloads["xp"] = (
                ttnn.from_torch(
                    torch.randn(1, 1, XP_ROWS * sp, width * tp),
                    device=sender,
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(sender, (sp, tp), dims=(2, 3)),
                ),
                "sharded",
            )
        for rows in KV_ROWS:
            name = f"kv{rows}"
            bd.open(name, (1, 1, rows, C.HEAD_DIM), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "replicated")
            payloads[name] = (
                ttnn.from_torch(
                    torch.randn(1, 1, rows, C.HEAD_DIM),
                    device=sender,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(sender),
                ),
                "replicated",
            )
        ttnn.synchronize_device(sender)
        for name, (t, kind) in payloads.items():
            times, exact = [], None
            for rep in range(REPS):
                ttnn.synchronize_device(sender)
                ttnn.synchronize_device(receiver)
                t0 = time.perf_counter()
                got = bd.carry(name, t, kind)
                ttnn.synchronize_device(receiver)
                times.append(time.perf_counter() - t0)
                if rep == REPS - 1:
                    # every receiver chip's shard against the sender's, no tolerance
                    a = [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]
                    b = [ttnn.to_torch(s) for s in ttnn.get_device_tensors(got)]
                    exact = all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
            steady = sorted(times[1:])
            rec = {
                "name": name,
                "kind": kind,
                "bytes_a_chip": bd.bytes[name],
                "local_shape": list(bd.local[name]),
                "first_s": round(times[0], 5),
                "median_s": round(steady[len(steady) // 2], 5),
                "min_s": round(steady[0], 5),
                "max_s": round(steady[-1], 5),
                "all_s": [round(x, 5) for x in times],
                "bit_exact": exact,
            }
            result["pairs"].append(rec)
            logger.info(f"crossing price {rec}")
        logger.info("V41_PP4_CROSSING_PRICE_RESULT " + json.dumps(result))
        if OUT:
            save_json(OUT, result)
        assert all(r["bit_exact"] for r in result["pairs"]), result["pairs"]
    finally:
        bd.close()
        if OUT and not result["pairs"]:
            save_json(OUT, result)
        release_stages(mesh_device, meshes)
