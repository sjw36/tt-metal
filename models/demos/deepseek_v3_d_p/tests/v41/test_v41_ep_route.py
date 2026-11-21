# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused routing setup (``V41_EP_ROUTE_OFFSETS=1``)
against the separate ops, bit for bit.

On stage 0 of the declared (4,8) parent, one layer's decode-shaped ``TtV41Moe`` (``V41_EP_TEST_LAYER``, built from
the bfp4 cache as test_v41_ep_replicas.py builds it) is installed with replication twice under each arm of
``V41_EP_TEST_ARMS``: with the stock routing setup (``replica_choice`` -> ``masked_bincount`` -> ``offset_cumsum``)
and fused (``replica_route``). Both are fed the same index tiles, the gate's output shape (uint16 TILE, 64 rows a
rank, K columns, the pad rows the sentinel 384): ``V41_EP_TEST_TRIALS`` random tiles (``V41_EP_TEST_USERS`` live rows
a rank, the tile repeated as the decode step repeats it) and, when ``V41_EP_TEST_ROUTING_PT`` names a routing record
(test_v41_tp_experts_routing.py's), up to ``V41_EP_TEST_REAL`` decode calls of the layer
recorded from 32 distinct users. Compared on every chip: the virtual index tiles, the dispatch offsets, the totals
and the region offsets. Without replication, ``routing.DecodeRoutingSetup`` (one all-gather, ``route_offsets``,
every row counted) against the stock setup at E = 384 on the same tiles. Then each path is timed eagerly (a bound on
the device time; the stage profile is the measure). One ``V41_EP_ROUTE {json}`` line an arm; ``V41_EP_TEST_OUT`` the
JSON. The test fails on any differing value."""

import copy
import json
import os
import time
from typing import Any

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    PARENT_SHAPE,
    carve_stages,
    release_stages,
    save_json,
)
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_ep_replicas import (
    ARMS,
    CACHE,
    LAYER,
    MOE_ROWS,
    OUT,
    ROWS,
    USERS,
    build,
)
from models.demos.deepseek_v3_d_p.tt.v41 import expert_replica as R
from models.demos.deepseek_v3_d_p.tt.v41.routing import DecodeRoutingSetup

TRIALS = int(os.environ.get("V41_EP_TEST_TRIALS", "16"))
REAL = int(os.environ.get("V41_EP_TEST_REAL", "16"))
PT = os.environ.get("V41_EP_TEST_ROUTING_PT", "")
TIMED = int(os.environ.get("V41_EP_TEST_TIMED", "20"))
E, K = 384, 6


def random_tiles(sp: int, seed: int) -> torch.Tensor:
    """``[sp, MOE_ROWS, K]`` int32: rows 0 .. USERS - 1 of each rank K distinct experts, the rest the sentinel,
    the 32-row tile repeated (tt/v41/decode.py's MOE_ROWS)."""
    g = torch.Generator().manual_seed(seed)
    t = torch.full((sp, ROWS, K), E, dtype=torch.int32)
    for r in range(sp):
        for u in range(USERS):
            t[r, u] = torch.randperm(E, generator=g)[:K].to(torch.int32)
    return torch.cat([t] * (MOE_ROWS // ROWS), dim=1)


def real_tiles(sp: int) -> list[torch.Tensor]:
    """The layer's decode calls of the routing record, ``[sp, MOE_ROWS, K]`` each (rank r's rows at 64 r ..)."""
    if not PT:
        return []
    recs = torch.load(PT, weights_only=False)
    out = []
    for r in recs:
        if int(r["layer"]) == LAYER and int(r["rows"]) == MOE_ROWS * int(r["sp"]) and int(r["sp"]) == sp:
            out.append(r["ids"].to(torch.int32).reshape(sp, MOE_ROWS, K))
            if len(out) >= REAL:
                break
    return out


def to_device(stage: Any, t: torch.Tensor) -> Any:
    sp = tuple(stage.shape)[0]
    return ttnn.from_torch(
        t.reshape(sp * MOE_ROWS, K),
        device=stage,
        dtype=ttnn.uint16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(stage, mesh_shape=stage.shape, dims=(0, None)),
    )


def chips(t: Any) -> list[torch.Tensor]:
    return [ttnn.to_torch(c, dtype=torch.int64) for c in ttnn.get_device_tensors(t)]


def differing(a: list[torch.Tensor], b: list[torch.Tensor]) -> int:
    """Chips on which the two differ."""
    return sum(int(not torch.equal(x, y)) for x, y in zip(a, b, strict=True))


def timed(stage: Any, fn, n: int) -> float:
    """Microseconds a call, eagerly (host dispatch included: a bound)."""
    for _ in range(2):
        fn()
    ttnn.synchronize_device(stage)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    ttnn.synchronize_device(stage)
    return (time.perf_counter() - t0) / n * 1e6


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_ep_route(mesh_device: Any, device_params: Any) -> None:
    assert tuple(mesh_device.shape) == PARENT_SHAPE, tuple(mesh_device.shape)
    stages = carve_stages(mesh_device)
    stage = stages[0]
    sp, tp = tuple(stage.shape)
    result: dict[str, Any] = {
        "label": "EP_ROUTE",
        "layer": LAYER,
        "trials": TRIALS,
        "users_per_rank": USERS,
        "arms": {},
    }
    failures: list[str] = []
    try:
        moe = build(stage)
        k = moe.moe.num_experts_per_tok
        assert k == K and moe.moe.num_routed_experts == E, (k, moe.moe.num_routed_experts)
        sets = [("random", random_tiles(sp, s)) for s in range(TRIALS)]
        reals = real_tiles(sp)
        sets += [("real", t) for t in reals]
        result["real_calls"] = len(reals)
        result["routing_pt"] = PT
        tiles = [(kind, to_device(stage, t)) for kind, t in sets]

        # the stock gate's tiles at E = 384: the stock setup against DecodeRoutingSetup (route_offsets)
        rs0 = moe.moe.routing_setup
        dec = DecodeRoutingSetup(rs0, stage, MOE_ROWS, k, None)
        bad = {"offsets": 0, "totals": 0, "region": 0}
        for _, t in tiles:
            a = rs0(ttnn_top_k_experts_indices=t, num_routed_experts=E, num_experts_per_tok=k)
            b = dec(ttnn_top_k_experts_indices=t, num_routed_experts=E, num_experts_per_tok=k)
            for name, x, y in zip(("offsets", "totals", "region"), a[:3], b[:3], strict=True):
                bad[name] += differing(chips(x), chips(y))
            for x in list(a) + list(b):
                if x is not None:
                    ttnn.deallocate(x)
        plain: dict[str, Any] = {
            "calls": len(tiles),
            "chip_calls_differing": bad,
            "us_stock": round(
                timed(stage, lambda: [ttnn.deallocate(x) for x in rs0(tiles[0][1], E, k) if x is not None], TIMED), 1
            ),
            "us_route_offsets": round(
                timed(stage, lambda: [ttnn.deallocate(x) for x in dec(tiles[0][1], E, k) if x is not None], TIMED), 1
            ),
        }
        if any(bad.values()):
            failures.append(f"no replication: route_offsets differs from the stock setup on {bad} chip-calls")
        logger.info("V41_EP_ROUTE " + json.dumps({"arm": "0", **plain}))
        result["arms"]["0"] = plain

        for arm in ARMS:
            sep, fus = copy.copy(moe), copy.copy(moe)
            plan = R.install_replication(sep, LAYER, CACHE, arm, fused=False)
            R.install_replication(fus, LAYER, CACHE, arm, fused=True)
            ttnn.synchronize_device(stage)
            EV = plan.EV
            bad = {"virtual": 0, "offsets": 0, "totals": 0, "region": 0}
            per_kind = {"random": 0, "real": 0}
            for kind, t in tiles:
                v1 = sep.moe.gate._choose(t)
                a = sep.moe.routing_setup(ttnn_top_k_experts_indices=v1, num_routed_experts=EV, num_experts_per_tok=k)
                v2 = fus.moe.gate._choose(t)
                b = fus.moe.routing_setup(ttnn_top_k_experts_indices=v2, num_routed_experts=EV, num_experts_per_tok=k)
                d = differing(chips(v1), chips(v2))
                bad["virtual"] += d
                for name, x, y in zip(("offsets", "totals", "region"), a[:3], b[:3], strict=True):
                    dd = differing(chips(x), chips(y))
                    bad[name] += dd
                    d += dd
                per_kind[kind] += int(d > 0)
                for x in [v1, v2] + list(a) + list(b):
                    if x is not None:
                        ttnn.deallocate(x)

            def sep_call(t=tiles[0][1]):
                v = sep.moe.gate._choose(t)
                for x in sep.moe.routing_setup(v, EV, k):
                    if x is not None:
                        ttnn.deallocate(x)
                ttnn.deallocate(v)

            def fus_call(t=tiles[0][1]):
                v = fus.moe.gate._choose(t)
                for x in fus.moe.routing_setup(v, EV, k):
                    if x is not None:
                        ttnn.deallocate(x)
                ttnn.deallocate(v)

            rec = {
                "arm": arm,
                "virtual_experts": EV,
                "calls": len(tiles),
                "calls_differing": per_kind,
                "chip_calls_differing": bad,
                "us_separate": round(timed(stage, sep_call, TIMED), 1),
                "us_fused": round(timed(stage, fus_call, TIMED), 1),
            }
            if any(bad.values()):
                failures.append(f"{arm}: the fused routing setup differs from the separate ops on {bad} chip-calls")
            logger.info("V41_EP_ROUTE " + json.dumps(rec))
            result["arms"][arm] = rec
            if OUT:
                save_json(OUT, result)
    finally:
        if OUT:
            save_json(OUT, result)
        release_stages(mesh_device, stages)
    assert not failures, failures
