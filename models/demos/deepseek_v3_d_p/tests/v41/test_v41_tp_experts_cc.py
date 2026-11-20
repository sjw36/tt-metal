# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The collectives tensor-parallel experts would issue, on a PP4 stage.

Today's decode MoE gathers the
hidden over TP before the gate (``all_gather_async``, cluster axis 1), dispatches and combines over SP (the custom
all-to-alls), and reduce-scatters the routed partials over TP (``TtReduceModule``: ``ttnn.reduce_scatter``, cluster
axis 1). Tensor-parallel experts keep the TP gather and the TP reduce-scatter, drop dispatch and combine, and add the
SP axis to both: every chip needs all eight users' rows (the two SP rows hold different users) and every chip's
partial sums cover all eight. This times those collectives on one (2,4) stage of the declared (4,8) parent, through
the model's wrapper (``V41Collectives``: two links, DRAM, the model's semaphores, the fabric's topology), bf16 TILE,
each in isolation, at ``R`` rows a chip (``V41_TE_CC_ROWS``: 32, the decode tile; 2,560, a 5,120-row prefill chunk
over SP=2):

* ``tp_all_gather``      [R, 1280] -> [R, 5120] (dim 3), today's MoE input gather;
* ``sp_all_gather``      [R, 5120] -> [2R, 5120] (dim 2), the users of the other SP row;
* ``stage_all_gather``   the two in sequence, [R, 1280] -> [2R, 5120]: every chip all eight users' full rows;
* ``tp_reduce_scatter_moe``  [R, 5120] -> [R, 1280], today's routed reduce-scatter op (``ttnn.reduce_scatter``) in
  isolation (in the step it also absorbs the expert imbalance: it waits for the slowest chip);
* ``tp_reduce_scatter``  the same through ``reduce_scatter_minimal_async`` (``V41Collectives.tp_reduce_scatter``);
* ``sp_reduce_scatter``  [2R, 5120] -> [R, 5120] (dim 2, minimal async), the other SP row's users' partials home;
* ``stage_reduce_scatter``  SP then TP, [2R, 5120] -> [R, 1280]: every chip's partials summed over eight chips, each
  chip keeping its own users and its own hidden slice;
* ``stage_all_reduce``   ``stage_reduce_scatter`` then ``stage_all_gather``'s inverse order (TP gather, SP gather):
  the eight-chip sum on every chip, [2R, 5120] -> [2R, 5120].

Every chip holds a different shard (seeded) and every output is checked against torch (a gather bit for bit, a
reduction against the fp32 sum: max |diff| and PCC). Timing (``test_v41_pp4_collectives.py``'s): ``single`` one call
and a synchronize, the median of ``V41_TE_CC_REPS``; ``burst`` that many calls and one synchronize; ``traced`` the
burst captured and replayed, wall / calls. One ``V41_TE_CC {json}`` line a case; ``V41_TE_CC_OUT`` the JSON.
"""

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
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_pp4_collectives import bits_sha, pcc, shards
from models.demos.deepseek_v3_d_p.tt.v41.ccl import V41Collectives
from models.demos.deepseek_v3_d_p.tt.v41.layout import SP_AXIS, TP_AXIS

W = C.EMB_SIZE
ROWS = [int(r) for r in os.environ.get("V41_TE_CC_ROWS", "32,2560").split(",") if r.strip()]
STAGE_LIST = [int(s) for s in os.environ.get("V41_TE_CC_STAGES", "0").split(",") if s.strip()]
ALL = (
    "tp_all_gather,sp_all_gather,stage_all_gather,tp_reduce_scatter_moe,tp_reduce_scatter,sp_reduce_scatter,"
    "stage_reduce_scatter,stage_all_reduce"
)
CASES = [c for c in os.environ.get("V41_TE_CC_CASES", ALL).split(",") if c]
REPS = int(os.environ.get("V41_TE_CC_REPS", "20"))
WARM = int(os.environ.get("V41_TE_CC_WARM", "3"))
OUT = os.environ.get("V41_TE_CC_OUT", "")
TRACE_REGION = 256 * 1024 * 1024

# (input rows a chip as a multiple of R, input width a chip, output rows, output width)
SHAPES = {
    "tp_all_gather": (1, W // TP, 1, W),
    "sp_all_gather": (1, W, 2, W),
    "stage_all_gather": (1, W // TP, 2, W),
    "tp_reduce_scatter_moe": (1, W, 1, W // TP),
    "tp_reduce_scatter": (1, W, 1, W // TP),
    "sp_reduce_scatter": (2, W, 1, W),
    "stage_reduce_scatter": (2, W, 1, W // TP),
    "stage_all_reduce": (2, W, 2, W),
}


def sp_all_gather(coll: V41Collectives, x: Any) -> Any:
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


def sp_reduce_scatter(coll: V41Collectives, x: Any) -> Any:
    return ttnn.experimental.reduce_scatter_minimal_async(
        x,
        persistent_output_buffers=None,
        dim=2,
        multi_device_global_semaphore=coll.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=SP_AXIS),
        barrier_semaphore=coll.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=SP_AXIS),
        num_links=coll.num_links,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        topology=coll.sp_topology,
        cluster_axis=SP_AXIS,
    )


def chain(*steps):
    """Run ``steps`` in order, freeing each intermediate."""

    def run(coll, x):
        y = x
        for i, s in enumerate(steps):
            z = s(coll, y)
            if i:
                ttnn.deallocate(y)
            y = z
        return y

    return run


CALLS = {
    "tp_all_gather": lambda coll, x: coll.tp_all_gather(x, dim=3),
    "sp_all_gather": sp_all_gather,
    "stage_all_gather": chain(lambda coll, x: coll.tp_all_gather(x, dim=3), sp_all_gather),
    "tp_reduce_scatter_moe": lambda coll, x: ttnn.reduce_scatter(
        x, dim=-1, cluster_axis=TP_AXIS, num_links=coll.num_links, topology=coll.tp_topology
    ),
    "tp_reduce_scatter": lambda coll, x: coll.tp_reduce_scatter(x, dim=3),
    "sp_reduce_scatter": sp_reduce_scatter,
    "stage_reduce_scatter": chain(sp_reduce_scatter, lambda coll, x: coll.tp_reduce_scatter(x, dim=3)),
    "stage_all_reduce": chain(
        sp_reduce_scatter,
        lambda coll, x: coll.tp_reduce_scatter(x, dim=3),
        lambda coll, x: coll.tp_all_gather(x, dim=3),
        sp_all_gather,
    ),
}


def make_input(stage: Any, case: str, rows: int, seed: int) -> tuple[Any, torch.Tensor]:
    """A different shard a chip: host [1, 1, in_rows * SP, in_width * TP], rows over SP, columns over TP."""
    rin, win, _, _ = SHAPES[case]
    g = torch.Generator().manual_seed(seed)
    host = torch.randn(1, 1, rin * rows * SP, win * TP, generator=g).to(torch.bfloat16)
    t = ttnn.from_torch(
        host,
        device=stage,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(stage, (SP, TP), dims=(2, 3)),
    )
    return t, host


def expected(case: str, host: torch.Tensor, rows: int) -> list[torch.Tensor]:
    """What chip (r, c) must hold, row-major (sp, tp) order; reductions in fp32."""
    rin, win, _, _ = SHAPES[case]
    h = rin * rows

    def block(r: int, c: int) -> torch.Tensor:
        return host[:, :, r * h : (r + 1) * h, c * win : (c + 1) * win]

    out = []
    for r in range(SP):
        for c in range(TP):
            if case == "tp_all_gather":
                out.append(torch.cat([block(r, cc) for cc in range(TP)], dim=3))
            elif case == "sp_all_gather":
                out.append(torch.cat([block(rr, c) for rr in range(SP)], dim=2))
            elif case == "stage_all_gather":
                out.append(
                    torch.cat([torch.cat([block(rr, cc) for cc in range(TP)], dim=3) for rr in range(SP)], dim=2)
                )
            elif case in ("tp_reduce_scatter_moe", "tp_reduce_scatter"):
                total = sum(block(r, cc).float() for cc in range(TP))
                q = W // TP
                out.append(total[:, :, :, c * q : (c + 1) * q])
            else:
                total = sum(block(rr, cc).float() for rr in range(SP) for cc in range(TP))  # [1, 1, 2R, W]
                if case == "sp_reduce_scatter":
                    total = sum(block(rr, c).float() for rr in range(SP))
                    out.append(total[:, :, r * rows : (r + 1) * rows, :])
                elif case == "stage_reduce_scatter":
                    q = W // TP
                    out.append(total[:, :, r * rows : (r + 1) * rows, c * q : (c + 1) * q])
                else:  # stage_all_reduce
                    out.append(total)
    return out


def check(case: str, got: list[torch.Tensor], want: list[torch.Tensor]) -> dict[str, Any]:
    rec: dict[str, Any] = {"sha": bits_sha(torch.stack([g.to(torch.bfloat16) for g in got]))}
    rec["shapes"] = sorted({str(list(g.shape)) for g in got})
    if "gather" in case:
        rec["exact"] = all(g.shape == w.shape and torch.equal(g, w) for g, w in zip(got, want, strict=True))
    else:
        rec["shapes_ok"] = all(list(g.shape) == list(w.shape) for g, w in zip(got, want, strict=True))
        if rec["shapes_ok"]:
            rec["max_abs_diff"] = max(float((g.float() - w).abs().max()) for g, w in zip(got, want, strict=True))
            rec["pcc"] = min(pcc(g.float(), w) for g, w in zip(got, want, strict=True))
    return rec


def measure(stage: Any, coll: V41Collectives, case: str, rows: int, seed: int) -> dict[str, Any]:
    call = CALLS[case]
    x, host = make_input(stage, case, rows, seed)
    rin, win, rout, wout = SHAPES[case]
    rec: dict[str, Any] = {
        "case": case,
        "rows": rows,
        "in_shape_per_chip": [rin * rows, win],
        "out_shape_per_chip": [rout * rows, wout],
        "in_bytes_per_chip": rin * rows * win * 2,
    }
    y = call(coll, x)
    ttnn.synchronize_device(stage)
    rec.update(check(case, shards(y), expected(case, host, rows)))
    ttnn.deallocate(y)
    for _ in range(WARM):
        ttnn.deallocate(call(coll, x))
    ttnn.synchronize_device(stage)
    single = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        y = call(coll, x)
        ttnn.synchronize_device(stage)
        single.append(time.perf_counter() - t0)
        ttnn.deallocate(y)
    rec["single_us"] = round(1e6 * statistics.median(single), 1)
    rec["single_us_min"] = round(1e6 * min(single), 1)
    outs = []
    t0 = time.perf_counter()
    for _ in range(REPS):
        outs.append(call(coll, x))
    ttnn.synchronize_device(stage)
    rec["burst_us"] = round(1e6 * (time.perf_counter() - t0) / REPS, 1)
    for t in outs:
        ttnn.deallocate(t)
    logger.info("V41_TE_CC_UNTRACED " + json.dumps(rec))
    outs = []
    tid = ttnn.begin_trace_capture(stage, cq_id=0)
    for _ in range(REPS):
        outs.append(call(coll, x))
    ttnn.end_trace_capture(stage, tid, cq_id=0)
    ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(stage)
    replays = []
    for _ in range(5):
        t0 = time.perf_counter()
        ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(stage)
        replays.append(time.perf_counter() - t0)
    per = [1e6 * r / REPS for r in replays]
    rec["traced_us"] = round(statistics.median(per), 1)
    rec["traced_us_min"] = round(min(per), 1)
    rec["traced_us_max"] = round(max(per), 1)
    ttnn.release_trace(stage, tid)
    for t in outs:
        ttnn.deallocate(t)
    ttnn.deallocate(x)
    return rec


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_REGION), indirect=True)
def test_v41_tp_experts_cc(mesh_device: Any, device_params: Any) -> None:
    assert tuple(mesh_device.shape) == PARENT_SHAPE, tuple(mesh_device.shape)
    result: dict[str, Any] = {"label": "TP_EXPERTS_CC", "layout": LAYOUT, "reps": REPS, "records": []}
    stages = carve_stages(mesh_device)
    try:
        for s in STAGE_LIST:
            stage = stages[s]
            coll = V41Collectives(stage)
            result.setdefault("topology", {})[s] = {"sp": str(coll.sp_topology), "tp": str(coll.tp_topology)}
            for rows in ROWS:
                for k, case in enumerate(CASES):
                    try:
                        rec = measure(stage, coll, case, rows, seed=1000 * rows + k)
                    except Exception as e:  # a refused shape is a result; the next case still runs
                        rec = {"case": case, "rows": rows, "error": f"{type(e).__name__}: {e}"[:2000]}
                    rec.update(stage=s, devices=list(stage.get_device_ids()))
                    logger.info("V41_TE_CC " + json.dumps(rec))
                    result["records"].append(rec)
                    if OUT:
                        save_json(OUT, result)
        logger.info("V41_TE_CC_RESULT " + json.dumps(result))
    finally:
        if OUT:
            save_json(OUT, result)
        release_stages(mesh_device, stages)
