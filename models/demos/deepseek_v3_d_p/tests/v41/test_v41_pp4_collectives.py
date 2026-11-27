# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A stage's TP and SP collectives, isolated, on either layout of the four (2,4) stages.

The declared layout
(V41_PP4_LAYOUT=ring, ids fabric2d-mesh-4x8) puts a stage's TP group along half of the native 8-long axis, a 4-chip
chain on which the collectives issue Linear; the row-pair layout (V41_PP4_LAYOUT=rowpair, ids torus-xy-8x4) puts it
along the whole native 4-long axis, which the TorusXY fabric closes into a ring, and the collectives issue Ring on
both axes (tt_ccl.per_axis_topology reads the fabric, not the child). This measures what that buys a stage, with no
weights and no model, through the model's own wrapper (V41Collectives: num_links 2, DRAM, the model's semaphores):

* ``tp_all_gather``     [1, 1, R, 1280] a chip -> [1, 1, R, 5120] (dim 3), the hidden gathered over TP;
* ``tp_reduce_scatter`` [1, 1, R, 5120] -> [1, 1, R, 1280], row-parallel partial sums scattered over TP;
* ``tp_all_reduce``     the two in sequence (V41Collectives.tp_all_reduce);
* ``sp_all_gather``     [1, 1, R, 1280] -> [1, 1, 2R, 1280] (dim 2) over the stage's two SP chips;

bf16 TILE in DRAM, at R = 32 (the decode tile) and R = 2,560 (a 5,120-row prefill chunk over SP=2), on each stage
named in V41_PP4_CC_STAGES. Every chip holds a different shard (seeded, so both layouts see the same values), and
every output is checked against torch: a gather bit for bit, a reduction against the fp32 sum (max |diff|, PCC) and
by a sha256 of its bits, so the two layouts' reductions can be compared bit for bit across processes.

Timing, all isolated (nothing else in flight) and on the stage's own child mesh:
* ``single``: one call, then a synchronize of the stage; the median of V41_PP4_CC_REPS (host dispatch included);
* ``burst``: V41_PP4_CC_REPS calls back to back, one synchronize; wall / calls (dispatch overlapped);
* ``traced`` (V41_PP4_CC_TRACE=1): the burst captured once and replayed; wall / calls (no host dispatch), the form a
  traced decode step pays.

V41_PP4_CC_TOPOLOGY=linear forces Linear on both axes (legal on either fabric), so the row-pair geometry can be
measured with the declared layout's algorithm; ``fabric`` (default) is what the model issues.

``tp_reduce_scatter_legacy`` is the decode MoE's
own TP reduce-scatter as ``TtReduceModule`` issues it after ``post_combine_reduce``: ``ttnn.reduce_scatter(x, dim=-1,
cluster_axis=TP, num_links, topology)`` with the model's links and the fabric's TP topology. It takes the same input
as ``tp_reduce_scatter`` (the same seed), so the two records' ``sha`` say whether ``V41_DECODE_MOE_RS=minimal`` is bit
for bit the legacy program's sum.
"""

import hashlib
import json
import os
import statistics
import time
from typing import Any

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    LAYOUT,
    PARENT_SHAPE,
    SP,
    TP,
    carve_stages,
    release_stages,
    save_json,
)
from models.demos.deepseek_v3_d_p.tt.v41.ccl import V41Collectives
from models.demos.deepseek_v3_d_p.tt.v41.layout import SP_AXIS, TP_AXIS

ROWS = [int(r) for r in os.environ.get("V41_PP4_CC_ROWS", "32,2560").split(",") if r.strip()]
STAGE_LIST = [int(s) for s in os.environ.get("V41_PP4_CC_STAGES", "0,1,2,3").split(",") if s.strip()]
CASES = [
    c
    for c in os.environ.get("V41_PP4_CC_CASES", "tp_all_gather,tp_reduce_scatter,tp_all_reduce,sp_all_gather").split(
        ","
    )
    if c
]
REPS = int(os.environ.get("V41_PP4_CC_REPS", "20"))
WARM = int(os.environ.get("V41_PP4_CC_WARM", "3"))
TRACE = os.environ.get("V41_PP4_CC_TRACE", "1") not in ("0", "", "no")
TOPOLOGY = os.environ.get("V41_PP4_CC_TOPOLOGY", "fabric")
OUT = os.environ.get("V41_PP4_CC_OUT", "")
W = C.EMB_SIZE  # 5120, the hidden
TRACE_REGION = 256 * 1024 * 1024


def bits_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:16]


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def shards(t: Any) -> list[torch.Tensor]:
    """The stage's device tensors in the child's row-major (sp, tp) order."""
    return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]


def make_input(stage: Any, case: str, rows: int, seed: int) -> tuple[Any, torch.Tensor]:
    """A different shard a chip: the host tensor [1, 1, rows * SP, width * TP] sharded rows over SP, columns over TP."""
    width = W if case.startswith("tp_reduce_scatter") or case == "tp_all_reduce" else W // TP
    g = torch.Generator().manual_seed(seed)
    host = torch.randn(1, 1, rows * SP, width * TP, generator=g).to(torch.bfloat16)
    t = ttnn.from_torch(
        host,
        device=stage,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(stage, (SP, TP), dims=(2, 3)),
    )
    return t, host


def call(coll: V41Collectives, case: str, x: Any) -> Any:
    if case == "tp_all_gather":
        return coll.tp_all_gather(x, dim=3)
    if case == "tp_reduce_scatter":
        return coll.tp_reduce_scatter(x, dim=3)
    if case == "tp_reduce_scatter_legacy":
        return ttnn.reduce_scatter(x, dim=-1, cluster_axis=TP_AXIS, num_links=coll.num_links, topology=coll.tp_topology)
    if case == "tp_all_reduce":
        return coll.tp_all_reduce(x)
    if case == "sp_all_gather":
        return ttnn.experimental.all_gather_async(
            x,
            dim=2,
            multi_device_global_semaphore=coll.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
            barrier_semaphore=coll.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=SP_AXIS),
            num_links=coll.num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=coll.sp_topology,
            cluster_axis=SP_AXIS,
        )
    raise ValueError(case)


def expected(case: str, host: torch.Tensor, rows: int) -> list[torch.Tensor]:
    """What chip (r, c) of the stage must hold, in row-major (sp, tp) order; reductions in fp32."""
    out = []
    width = host.shape[3] // TP
    for r in range(SP):
        for c in range(TP):
            block = lambda rr, cc: host[:, :, rr * rows : (rr + 1) * rows, cc * width : (cc + 1) * width]  # noqa: E731
            if case == "tp_all_gather":
                out.append(host[:, :, r * rows : (r + 1) * rows, :])
            elif case == "sp_all_gather":
                out.append(torch.cat([block(rr, c) for rr in range(SP)], dim=2))
            else:
                total = sum(block(r, cc).float() for cc in range(TP))  # [1, 1, rows, W]
                if case.startswith("tp_reduce_scatter"):
                    q = W // TP
                    out.append(total[:, :, :, c * q : (c + 1) * q])
                else:
                    out.append(total)
    return out


def check(case: str, got: list[torch.Tensor], want: list[torch.Tensor]) -> dict[str, Any]:
    rec: dict[str, Any] = {"sha": bits_sha(torch.stack([g.to(torch.bfloat16) for g in got]))}
    if case.endswith("all_gather"):
        rec["exact"] = all(g.shape == w.shape and torch.equal(g, w) for g, w in zip(got, want, strict=True))
    else:
        rec["max_abs_diff"] = max(float((g.float() - w).abs().max()) for g, w in zip(got, want, strict=True))
        rec["pcc"] = min(pcc(g.float(), w) for g, w in zip(got, want, strict=True))
        rec["shapes_ok"] = all(list(g.shape) == list(w.shape) for g, w in zip(got, want, strict=True))
    return rec


def measure(stage: Any, coll: V41Collectives, case: str, rows: int, seed: int) -> dict[str, Any]:
    x, host = make_input(stage, case, rows, seed)
    rec: dict[str, Any] = {"case": case, "rows": rows, "in_bytes_per_chip": rows * (host.shape[3] // TP) * 2}
    y = call(coll, case, x)  # compile, and the checked output
    ttnn.synchronize_device(stage)
    rec.update(check(case, shards(y), expected(case, host, rows)))
    ttnn.deallocate(y)
    for _ in range(WARM):
        ttnn.deallocate(call(coll, case, x))
    ttnn.synchronize_device(stage)
    single = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        y = call(coll, case, x)
        ttnn.synchronize_device(stage)
        single.append(time.perf_counter() - t0)
        ttnn.deallocate(y)
    rec["single_us"] = round(1e6 * statistics.median(single), 1)
    rec["single_us_min"] = round(1e6 * min(single), 1)
    outs = []
    t0 = time.perf_counter()
    for _ in range(REPS):
        outs.append(call(coll, case, x))
    ttnn.synchronize_device(stage)
    rec["burst_us"] = round(1e6 * (time.perf_counter() - t0) / REPS, 1)
    for t in outs:
        ttnn.deallocate(t)
    logger.info("V41_PP4_CC_UNTRACED " + json.dumps(rec))  # in the record even if the capture below fails
    if TRACE:
        outs = []
        tid = ttnn.begin_trace_capture(stage, cq_id=0)
        for _ in range(REPS):
            outs.append(call(coll, case, x))
        ttnn.end_trace_capture(stage, tid, cq_id=0)
        ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)  # warm replay
        ttnn.synchronize_device(stage)
        replays = []
        for _ in range(5):
            t0 = time.perf_counter()
            ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(stage)
            replays.append(time.perf_counter() - t0)
        rec["traced_us"] = round(1e6 * statistics.median(replays) / REPS, 1)
        ttnn.release_trace(stage, tid)
        for t in outs:
            ttnn.deallocate(t)
    ttnn.deallocate(x)
    return rec


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_REGION), indirect=True)
def test_v41_pp4_collectives(mesh_device: Any, device_params: Any) -> None:
    assert tuple(mesh_device.shape) == PARENT_SHAPE, tuple(mesh_device.shape)
    result: dict[str, Any] = {
        "label": "PP4_COLLECTIVES_isolated",
        "layout": LAYOUT,
        "topology_override": TOPOLOGY,
        "reps": REPS,
        "trace": TRACE,
        "records": [],
    }
    stages = carve_stages(mesh_device)
    try:
        for s in STAGE_LIST:
            stage = stages[s]
            coll = V41Collectives(stage)
            if TOPOLOGY == "linear":
                coll.sp_topology = coll.tp_topology = ttnn.Topology.Linear
            else:
                assert TOPOLOGY == "fabric", f"V41_PP4_CC_TOPOLOGY={TOPOLOGY!r}: fabric or linear"
            result.setdefault("topology", {})[s] = {"sp": str(coll.sp_topology), "tp": str(coll.tp_topology)}
            for rows in ROWS:
                for k, case in enumerate(CASES):
                    # the legacy reduce-scatter reads the minimal one's input (its seed), so their sha compare
                    base = "tp_reduce_scatter" if case == "tp_reduce_scatter_legacy" else case
                    seed = 1000 * rows + (CASES.index(base) if base in CASES else k)
                    rec = measure(stage, coll, case, rows, seed=seed)
                    rec.update(
                        stage=s,
                        devices=list(stage.get_device_ids()),
                        sp=str(coll.sp_topology),
                        tp=str(coll.tp_topology),
                    )
                    logger.info("V41_PP4_CC " + json.dumps(rec))
                    result["records"].append(rec)
                    if OUT:
                        save_json(OUT, result)
        logger.info("V41_PP4_CC_RESULT " + json.dumps(result))
    finally:
        if OUT:
            save_json(OUT, result)
        release_stages(mesh_device, stages)
