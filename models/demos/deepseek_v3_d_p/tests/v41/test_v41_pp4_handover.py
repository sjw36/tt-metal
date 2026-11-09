# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""How a stage's own output -- a child-mesh tensor -- reaches the next stage, with no host copy.

The boundary probe moved parent-mesh tensors
the probe itself uploaded; a stage computes on its (2,4) child mesh, so its
output is a child tensor, and point_to_point's validate() requires the input's
mesh to hold both coordinates. Reading the tree before running anything found
two hazards in "the boundary buffers are parent-mesh tensors" that the boundary probe
did not have:

* **Every mesh has its own allocator.** MeshDeviceImpl::create_submesh calls
  submesh->initialize(), which builds a fresh L1BankingAllocator
  (tt_metal/distributed/mesh_device.cpp). Parent and children allocate DRAM and
  L1 independently over the same chips, so a parent tensor and a child tensor
  can sit at the same address on the same chip. point_to_point allocates on the
  parent: its intermediate tensor (when none is passed) and, at each program
  cache miss, a GlobalSemaphore over every worker core in L1
  (point_to_point_device_op.cpp, create_workload_descriptor).
* **A child's own wait hangs after parent work**.

Two arms, selected by V41_PP4_HO_MODE:

* ``alias`` -- the declared design, made safe by construction: allocate the
  boundary pair and the op's intermediate on the parent first and warm every
  send so its semaphores exist, then replay the same allocations on each child
  so the child allocators skip that region and the child placeholder of a
  parent tensor *is* that tensor's block (checked by buffer address and by the
  memory views). A stage writes its output into its placeholder on the child,
  point_to_point moves it on the parent, the next stage reads its placeholder
  on the child. Then the child-side waits that were found hanging are asked
  for, last, because a hang there ends the job.
* ``d2d`` -- ttnn.D2DStreamService.create_pair between two child meshes, in
  this process, with no parent work at all: the transport the in-tree prefill
  runner pipelines with (models/demos/common/prefill/runners), exercised by
  models/demos/deepseek_v3_d_p/tests/test_d2d_socket_sync.py on two halves of an
  8x4 Galaxy.

Both carry a stage's real boundary shape: the mHC-expanded fp32 residual
stream, [1, 1, rows/sp, hc*hidden/tp] a chip. V41_PP4_HO_ROWS sets the rows: 32
(the decode tile) and 10,240 (the prefill chunk: 100 MiB a chip, 800 MiB a
boundary). Every received shard is compared with what the sender held, with no
tolerance. Untraced and isolated, like every boundary figure so far.
"""

import json
import os
import time
from typing import Any

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    PARENT_SHAPE,
    SP,
    STAGE_OFFSETS,
    STAGES,
    TP,
    carve_stages,
    release_stages,
    save_json,
)

MODE = os.environ.get("V41_PP4_HO_MODE", "alias")
ROWS = [int(r) for r in os.environ.get("V41_PP4_HO_ROWS", "32,10240").split(",") if r.strip()]
REPS = int(os.environ.get("V41_PP4_HO_REPS", "3"))
# d2d only: boundary 3 is stage 3 -> stage 0, which no pipeline carries (the next token goes through the host); it
# measures the wrap (2 hops under V41_PP4_LAYOUT=rowpair, 4 under the declared layout).
BOUNDARIES = [int(b) for b in os.environ.get("V41_PP4_HO_BOUNDARIES", "0,1,2").split(",") if b.strip()]
# alias only: ask for the child-side waits found hanging (a hang ends the job; it runs last)
CHILD_WAITS = os.environ.get("V41_PP4_HO_CHILD_WAITS", "1") not in ("0", "", "no")
OUT = os.environ.get("V41_PP4_HO_OUT", "")
WIDTH = C.HC_MULT * C.EMB_SIZE // TP  # a chip's columns of the mHC-expanded stream


def mem(mesh: Any, kind: Any) -> dict[str, int]:
    v = ttnn.get_memory_view(mesh, kind)
    return {
        "allocated_per_bank": int(v.total_bytes_allocated_per_bank),
        "free_per_bank": int(v.total_bytes_free_per_bank),
        "largest_free_block_per_bank": int(v.largest_contiguous_bytes_free_per_bank),
    }


def shard_rows(rows: int) -> int:
    assert rows % (32 * SP) == 0 or rows == 32, rows
    return max(rows // SP, 32)  # the decode tile keeps 32 rows a chip


def child_tensor(stage: Any, rows: int, seed: int) -> tuple[Any, list[torch.Tensor]]:
    """A stage's own output: fp32 TILE DRAM on the child, each chip a different shard."""
    r = shard_rows(rows)
    g = torch.Generator().manual_seed(seed)
    host = torch.randn(1, 1, r * SP, WIDTH * TP, generator=g)
    t = ttnn.from_torch(
        host,
        device=stage,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(stage, (SP, TP), dims=(2, 3)),
    )
    # a stage *computes* its output: one op on the child, so the data is device-produced
    out = ttnn.multiply(t, 2.0)
    ttnn.deallocate(t)
    expect = [
        (host[:, :, i * r : (i + 1) * r, j * WIDTH : (j + 1) * WIDTH] * 2.0) for i in range(SP) for j in range(TP)
    ]
    return out, expect


def compare(received: list[torch.Tensor], expect: list[torch.Tensor]) -> dict[str, Any]:
    exact = [bool(torch.equal(a.float(), b.float())) for a, b in zip(received, expect, strict=True)]
    worst = max(float((a.float() - b.float()).abs().max()) for a, b in zip(received, expect, strict=True))
    return {"chips": len(exact), "exact": sum(exact), "worst_abs_diff": worst}


def stage_coords(stage: int) -> list[tuple[int, int]]:
    r0, c0 = STAGE_OFFSETS[stage]
    return [(r0 + i, c0 + j) for i in range(SP) for j in range(TP)]


# --- alias ---------------------------------------------------------------------------------------
def run_alias(parent: Any, stages: list[Any], rows: int, result: dict[str, Any], last: bool) -> None:
    r = shard_rows(rows)
    shape = ttnn.Shape([1, 1, r, WIDTH])  # a chip's block; every mesh allocates it per device
    rec: dict[str, Any] = {"rows": rows, "per_chip_shape": [1, 1, r, WIDTH], "bytes_per_chip": r * WIDTH * 4}
    rec["parent_dram_before"] = mem(parent, ttnn.BufferType.DRAM)
    rec["parent_l1_before"] = mem(parent, ttnn.BufferType.L1)
    rec["child_dram_before"] = [mem(s, ttnn.BufferType.DRAM) for s in stages]

    def alloc(mesh: Any) -> Any:
        return ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)

    # 1. the parent's side, first: send buffer, landing buffer, the op's intermediate
    send, land = alloc(parent), alloc(parent)
    ispec = ttnn.p2p_compute_intermediate_tensor_spec(
        send, ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(2, 0), ttnn.Topology.Linear
    )
    inter = ttnn.allocate_tensor_on_device(ispec, parent)
    rec["intermediate_spec"] = str(ispec)
    # warm every send of the measured boundaries, so every GlobalSemaphore the op parks in its cached workload
    # exists before any child allocates (a later cache miss would allocate one over a child's L1)
    pairs = [(s, d) for b in BOUNDARIES for s, d in zip(stage_coords(b), stage_coords(b + 1), strict=True)]
    for s, d in pairs:
        ttnn.point_to_point(
            send,
            ttnn.MeshCoordinate(*s),
            ttnn.MeshCoordinate(*d),
            output_tensor=land,
            intermediate_tensor=inter,
            topology=ttnn.Topology.Linear,
        )
    ttnn.synchronize_device(parent)
    rec["warm_sends"] = len(pairs)
    rec["parent_dram_after"] = mem(parent, ttnn.BufferType.DRAM)
    rec["parent_l1_after"] = mem(parent, ttnn.BufferType.L1)
    # the op's semaphore spans every worker core of sub-device 0: the full compute grid here
    grid = parent.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})

    # 2. replay the parent's allocations on every child, in the same order
    mirrors = []
    for s in stages:
        m = {"send": alloc(s), "land": alloc(s), "inter": ttnn.allocate_tensor_on_device(ispec, s)}
        m["sems"] = [ttnn.create_global_semaphore(s, cores, 0) for _ in pairs]
        mirrors.append(m)
    rec["addresses"] = {
        "parent": {"send": send.buffer_address(), "land": land.buffer_address(), "inter": inter.buffer_address()},
        "children": [{k: m[k].buffer_address() for k in ("send", "land", "inter")} for m in mirrors],
    }
    rec["child_dram_after_mirror"] = [mem(s, ttnn.BufferType.DRAM) for s in stages]
    rec["child_l1_after_mirror"] = [mem(s, ttnn.BufferType.L1) for s in stages]
    # one more semaphore on the parent and on a child: equal addresses mean the two L1 allocators are in step
    probe_p = ttnn.create_global_semaphore(parent, cores, 0)
    probe_c = [ttnn.create_global_semaphore(s, cores, 0) for s in stages]
    rec["next_semaphore_address"] = {
        "parent": ttnn.get_global_semaphore_address(probe_p),
        "children": [ttnn.get_global_semaphore_address(p) for p in probe_c],
    }
    aliased = all(rec["addresses"]["children"][i] == rec["addresses"]["parent"] for i in range(STAGES))
    l1_in_step = all(a == rec["next_semaphore_address"]["parent"] for a in rec["next_semaphore_address"]["children"])
    rec["aliased"], rec["l1_in_step"] = aliased, l1_in_step
    logger.info(f"alias rows={rows}: addresses {rec['addresses']}; next semaphore {rec['next_semaphore_address']}")
    assert aliased, f"child placeholders are not at the parent's addresses: {rec['addresses']}"
    assert l1_in_step, f"child L1 allocators are not in step with the parent's: {rec['next_semaphore_address']}"

    # 3. the handover: stage b computes on its child into its placeholder, the parent sends, stage b+1 reads its own
    rec["boundaries"] = []
    for b in BOUNDARIES:
        times, checks = [], []
        for rep in range(REPS):
            out, expect = child_tensor(stages[b], rows, seed=1000 * b + rep)
            ttnn.copy(out, mirrors[b]["send"])  # on-device, on the child: the stage's output into its block
            ttnn.deallocate(out)
            ttnn.synchronize_device(parent)
            t0 = time.perf_counter()
            for s, d in zip(stage_coords(b), stage_coords(b + 1), strict=True):
                ttnn.point_to_point(
                    send,
                    ttnn.MeshCoordinate(*s),
                    ttnn.MeshCoordinate(*d),
                    output_tensor=land,
                    intermediate_tensor=inter,
                    topology=ttnn.Topology.Linear,
                )
            ttnn.synchronize_device(parent)
            times.append(time.perf_counter() - t0)
            # read stage b+1's landing block through the PARENT tensor (a parent read; the child read is step 4)
            by_coord = dict(zip(parent.get_device_ids(), ttnn.get_device_tensors(land)))
            received = [ttnn.to_torch(by_coord[i]) for i in stages[b + 1].get_device_ids()]
            checks.append(compare(received, expect))
            logger.info(f"alias rows={rows} {b}->{b + 1} rep {rep}: {times[-1] * 1e3:.2f} ms, {checks[-1]}")
        rec["boundaries"].append({"boundary": f"{b}->{b + 1}", "s": [round(t, 5) for t in times], "checks": checks})
    # a child allocation made after the handover must not disturb the landing block (no overlap by construction)
    extra, _ = child_tensor(stages[BOUNDARIES[-1] + 1], rows, seed=7)
    by_coord = dict(zip(parent.get_device_ids(), ttnn.get_device_tensors(land)))
    after = [ttnn.to_torch(by_coord[i]) for i in stages[BOUNDARIES[-1] + 1].get_device_ids()]
    rec["landing_intact_after_child_alloc"] = all(torch.equal(a, b) for a, b in zip(after, received, strict=True))
    ttnn.deallocate(extra)
    result.setdefault("alias", []).append(rec)
    if OUT:
        save_json(OUT, result)  # before the waits below: a hang there must not lose the measurement

    # 4. the child-side reads and waits, last: stage b+1 reads its own placeholder as a child tensor
    if CHILD_WAITS and last:
        b = BOUNDARIES[-1]
        logger.info(f"alias: reading stage {b + 1}'s landing placeholder on its CHILD mesh...")
        t0 = time.perf_counter()
        child_read = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(mirrors[b + 1]["land"])]
        rec["child_read_s"] = round(time.perf_counter() - t0, 4)
        rec["child_read_matches"] = all(torch.equal(a, c) for a, c in zip(after, child_read, strict=True))
        logger.info(f"alias: child read returned in {rec['child_read_s']} s, matches={rec['child_read_matches']}")
        logger.info(f"alias: synchronize_device(stage {b + 1}) after parent work...")
        t0 = time.perf_counter()
        ttnn.synchronize_device(stages[b + 1])
        rec["child_sync_s"] = round(time.perf_counter() - t0, 4)
        logger.info(f"alias: child synchronize returned in {rec['child_sync_s']} s")


# --- d2d -----------------------------------------------------------------------------------------
def run_d2d(stages: list[Any], rows: int, result: dict[str, Any]) -> None:
    r = shard_rows(rows)
    rec: dict[str, Any] = {"rows": rows, "per_chip_shape": [1, 1, r, WIDTH], "bytes_per_chip": r * WIDTH * 4}
    spec = ttnn.TensorSpec(
        shape=ttnn.Shape([1, 1, r * SP, WIDTH * TP]),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    workers = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))
    rec["boundaries"] = []
    for b in BOUNDARIES:
        snd, rcv = stages[b], stages[(b + 1) % STAGES]
        t0 = time.perf_counter()
        sender, receiver = ttnn.D2DStreamService.create_pair(
            sender_mesh=snd,
            receiver_mesh=rcv,
            global_spec=spec,
            mapper=ttnn.create_mesh_mapper(
                snd, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(2), ttnn.PlacementShard(3)])
            ),
            fifo_size_bytes=16384,
            sender_worker_cores=workers,
            receiver_worker_cores=workers,
            socket_buffer_type=ttnn.BufferType.L1,
            metadata_size_bytes=0,
            share_fabric_links=False,
        )
        setup = time.perf_counter() - t0
        times, checks = [], []
        try:
            for rep in range(REPS):
                out, expect = child_tensor(snd, rows, seed=1000 * b + rep)
                ttnn.synchronize_device(snd)
                t0 = time.perf_counter()
                ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(sender, out)
                got = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(receiver)[0]
                ttnn.synchronize_device(rcv)
                times.append(time.perf_counter() - t0)
                checks.append(compare([ttnn.to_torch(t) for t in ttnn.get_device_tensors(got)], expect))
                ttnn.deallocate(out)
                logger.info(
                    f"d2d rows={rows} {b}->{(b + 1) % STAGES} rep {rep}: {times[-1] * 1e3:.2f} ms, {checks[-1]}"
                )
        finally:
            del receiver
            del sender
        rec["boundaries"].append(
            {
                "boundary": f"{b}->{(b + 1) % STAGES}",
                "setup_s": round(setup, 3),
                "s": [round(t, 5) for t in times],
                "checks": checks,
            }
        )
    result.setdefault("d2d", []).append(rec)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_pp4_handover(mesh_device: Any, device_params: Any) -> None:
    assert tuple(mesh_device.shape) == PARENT_SHAPE, tuple(mesh_device.shape)
    result: dict[str, Any] = {
        "label": f"PP4_HANDOVER_{MODE}_untraced_isolated",
        "mode": MODE,
        "rows": ROWS,
        "reps": REPS,
        "boundaries": BOUNDARIES,
        "per_chip_width": WIDTH,
    }
    stages = carve_stages(mesh_device)
    try:
        for k, rows in enumerate(ROWS):
            if MODE == "alias":
                run_alias(mesh_device, stages, rows, result, last=k == len(ROWS) - 1)
            elif MODE == "d2d":
                run_d2d(stages, rows, result)
            else:
                raise AssertionError(f"V41_PP4_HO_MODE={MODE!r}: alias or d2d")
            if OUT:
                save_json(OUT, result)
        logger.info("V41_PP4_HANDOVER_RESULT " + json.dumps(result))
    finally:
        if OUT:
            save_json(OUT, result)
        release_stages(mesh_device, stages, parent_work=MODE == "alias")
