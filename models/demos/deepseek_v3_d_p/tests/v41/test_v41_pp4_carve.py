# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The (4,8) parent carved into four (1,8) pipeline stages, and one boundary on the fabric.

The first PP=4 probe:
no weights, no model, none of the V4.1
path's kernels. It answers the two questions the phase cannot proceed without.

1. Do four disjoint (1,8) children of the (4,8) parent realize at all? The
   carve, the per-stage device ids, their disjointness and that their union is
   the parent's are checked here, the way an earlier PP2 prototype
   checked two 4x4 children of the 8x4 parent
   (in
   test_mapping_pp2.py's pp2_stage_meshes). create_submesh is a method on the
   parent, not a free function.
2. What does one boundary crossing cost **on the fabric**? A stage boundary is
   eight ttnn.point_to_point sends, one per TP column, each moving a shard one
   hop along the parent's axis 0 from row r to row r+1. The payload is the
   shape and dtype the prototype's handoff carries (fp32, TILE), sized by
   V41_PP4_PROBE_PAYLOAD_MIB (default 10 MiB, the prototype's ~10 MiB decode
   handoff). All three boundaries are measured, because nothing yet says they
   cost the same.

**The host bounce is not on this path.** The PP2 prototype moved the boundary
through the host (~10 MiB a decode handoff, a host barrier and a host bounce at
every handoff); three of those a token is the first thing a pipeline cannot
afford, so it is the correctness reference for the split and never the
transport. What replaces it is above, and it imposes one design fact worth
stating before any code reads it: **the boundary buffers live on the parent
mesh, not on a stage.** point_to_point's validate() requires the input tensor's
mesh to contain both the sender and the receiver coordinate, and a preallocated
output to be on that same mesh
(ttnn/cpp/ttnn/operations/point_to_point/device/host/point_to_point_device_op.cpp:111-134);
a stage's child mesh is one row and contains neither its neighbour's
coordinates nor its own as parent coordinates. So each stage computes on its
child mesh and the carried state crosses on a parent tensor, which is why this
probe allocates the boundary pair on the parent and why the next action's
question is how a stage's own output reaches that tensor without a host copy.

The topology assertion is load-bearing: tt_ccl derives topology from the
globally active fabric and not from the child view, so a TorusXY parent returns
Ring even for a child (api-evidence.md, "Fabric and expert placement"). This
mapping requires Linear on both axes, which is what ~/v41env-pp4.sh's RELAXED
mesh descriptor with PREFILL_TORUS_XY_CERTIFIED unset asks for. Confirm it; do
not assume it.

Timings here are a single boundary measured with no other work in flight, with
the output tensors preallocated and reused, untraced. They are the cost of one
crossing in isolation, not a pipelined time, and no sum of them is one either.
There is deliberately no host-bounce arm, not even as a control: the
prototype's figures are in its own record and are cited from there, and a host
path that exists in the harness is a host path somebody later measures by
accident.
"""

import json
import os
import time
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

STAGES = 4
TP = 8
PAYLOAD_MIB = float(os.environ.get("V41_PP4_PROBE_PAYLOAD_MIB", "10"))
REPS = int(os.environ.get("V41_PP4_PROBE_REPS", "5"))
# A new transport is tried one send at a time: the first run of this probe hung
# for its whole 30-minute bound with no output after the payload line, so there
# was nothing to say which step hung. Every step now logs before and
# after, and this caps the sends.
MAX_SENDS = int(os.environ.get("V41_PP4_PROBE_MAX_SENDS", "0")) or None
BOUNDARIES = [int(b) for b in os.environ.get("V41_PP4_PROBE_BOUNDARIES", "0,1,2").split(",") if b.strip()]
# Which (sender -> receiver) steps to try, in order, before the boundary carry.
# A single-hop send along the parent's axis 0 was found to enqueue in 5 ms and
# then never complete on device, so the question is whether the op works at all
# on this mesh or only fails in that direction. "self" is the documented
# degenerate case (a local on-device copy, no fabric), "axis1" is a step inside
# one stage's row, "axis0" is the step a stage boundary needs.
PATTERNS = [p for p in os.environ.get("V41_PP4_PROBE_PATTERNS", "").split(",") if p]
# Whether the op allocates its own output ("op") or takes the preallocated one
# ("pre", the default and what a captured graph needs). Earlier runs found no fabric
# hop completing with a preallocated output, and point_to_point.cpp carries its
# own program-cache audit for that branch (issue #28945), so the plain
# documented path is worth one job before the transport is abandoned.
ALLOC = os.environ.get("V41_PP4_PROBE_ALLOC", "pre")
assert ALLOC in ("pre", "op"), ALLOC
OUT = os.environ.get("V41_PP4_PROBE_OUT", "")


def shards(t: Any) -> list[torch.Tensor]:
    """Per-device host copies, in device order (the PP2 support module's helper)."""
    return [ttnn.to_torch(s).clone() for s in ttnn.get_device_tensors(t)]


def payload_shape(mib: float) -> tuple[int, int, int, int]:
    """[1, 1, rows, cols] of fp32 whose ONE BOUNDARY carries about ``mib`` MiB.

    ``mib`` is what a boundary moves -- the eight shards of one row together,
    which is the quantity to compare with the prototype's ~10 MiB handoff --
    not what one shard carries. The first run of this probe sized a *shard* at
    the requested 10 MiB and so moved 79.875 MiB a boundary, eight times the
    intent.

    Sharded (2, 3) over the parent, every one of the 32 shards is a whole
    number of 32x32 tiles, so no shard carries padding that the transfer would
    move but the model would not.
    """
    per_shard_tiles = max(1, round(mib * 1024 * 1024 / TP / 4 / (32 * 32)))
    rows_in_tiles = max(1, round(per_shard_tiles**0.5))
    cols_in_tiles = max(1, round(per_shard_tiles / rows_in_tiles))
    return (1, 1, rows_in_tiles * 32 * STAGES, cols_in_tiles * 32 * TP)


def on_parent(host: torch.Tensor, parent: Any) -> Any:
    """``host`` sharded (rows over the stages, columns over TP) on the parent, fp32 TILE DRAM.

    Interleaved, not sharded memory: point_to_point rejects a sharded config
    (point_to_point_device_op.cpp:103).
    """
    return ttnn.from_torch(
        host,
        device=parent,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(parent, (STAGES, TP), dims=(2, 3)),
    )


@pytest.fixture
def pp4_stage_meshes(mesh_device: Any) -> Iterator[list[Any]]:
    """The common fixture opens all 32 devices; only this fixture carves the stages.

    The marker stays 4x8: the common conftest rejects a standalone 8-chip mesh
    on a 32-chip Blackhole, so a stage is carved, never opened. Offsets are in
    the parent's logical coordinates, one row a stage.
    """
    assert tuple(mesh_device.shape) == (STAGES, TP), f"parent is {tuple(mesh_device.shape)}, expected (4, 8)"
    assert ttnn.get_fabric_config() == ttnn.FabricConfig.FABRIC_2D
    assert per_axis_topology() == (ttnn.Topology.Linear, ttnn.Topology.Linear), (
        f"this mapping requires Linear on both axes; the active fabric reports {per_axis_topology()}. "
        "PREFILL_TORUS_XY_CERTIFIED or the TorusXY descriptor is still in the environment."
    )
    stages = [mesh_device.create_submesh(ttnn.MeshShape(1, TP), ttnn.MeshCoordinate(r, 0)) for r in range(STAGES)]
    ids = [list(s.get_device_ids()) for s in stages]
    for r, (stage, sid) in enumerate(zip(stages, ids, strict=True)):
        assert stage.get_num_devices() == TP, f"stage {r} has {stage.get_num_devices()} devices, expected {TP}"
        assert tuple(stage.shape) == (1, TP), f"stage {r} is {tuple(stage.shape)}, expected (1, 8)"
        assert len(set(sid)) == TP, f"stage {r} repeats a device id: {sid}"
        logger.info(f"stage {r}: devices {sid}")
    flat = [d for sid in ids for d in sid]
    assert len(set(flat)) == STAGES * TP, "the four stages are not disjoint"
    assert set(flat) == set(mesh_device.get_device_ids()), "the stages' union is not the parent"
    try:
        yield stages
    finally:
        for stage in stages:
            stage.clear_loaded_sub_device_manager()
            ttnn.synchronize_device(stage)
        # Parent and children share CQs: quiesce before the fixture closes the parent.
        if hasattr(mesh_device, "quiesce_devices"):
            mesh_device.quiesce_devices()


def carry(parent: Any, source: Any, landing: Any, row: int) -> float:
    """One boundary crossing: every TP column's shard sent from ``row`` to ``row + 1``.

    Returns the wall time of the eight sends plus the parent's synchronize. The
    landing tensor is preallocated by the caller and reused: anything a captured
    graph will read or write has to exist before the first capture, and a
    boundary buffer is exactly that (the validate skill's trace rules).
    """
    ttnn.synchronize_device(parent)
    t0 = time.perf_counter()
    for col in range(TP):
        if MAX_SENDS is not None and col >= MAX_SENDS:
            logger.info(f"carry {row}->{row + 1}: stopping after {MAX_SENDS} send(s) by V41_PP4_PROBE_MAX_SENDS")
            break
        logger.info(f"carry {row}->{row + 1} col {col}: point_to_point issued...")
        ttnn.point_to_point(
            source,
            ttnn.MeshCoordinate(row, col),
            ttnn.MeshCoordinate(row + 1, col),
            output_tensor=landing,
            topology=ttnn.Topology.Linear,
        )
        logger.info(f"carry {row}->{row + 1} col {col}: returned")
    logger.info(f"carry {row}->{row + 1}: synchronizing the parent...")
    ttnn.synchronize_device(parent)
    return time.perf_counter() - t0


def send_one(
    parent: Any, source: Any, landing: Any, sender: tuple[int, int], receiver: tuple[int, int], label: str
) -> dict[str, Any]:
    """One point_to_point, logged either side of the issue and of the synchronize.

    The synchronize is where a never-completing transfer shows: the op is
    asynchronous, so it returns whether or not the device finishes it.
    """
    logger.info(f"{label}: point_to_point {sender} -> {receiver} issuing (output={ALLOC})...")
    t0 = time.perf_counter()
    out = ttnn.point_to_point(
        source,
        ttnn.MeshCoordinate(*sender),
        ttnn.MeshCoordinate(*receiver),
        topology=ttnn.Topology.Linear,
        **({"output_tensor": landing} if ALLOC == "pre" else {}),
    )
    issued = time.perf_counter() - t0
    logger.info(f"{label}: returned in {issued * 1000:.1f} ms; synchronizing the parent (a hang shows here)...")
    ttnn.synchronize_device(parent)
    total = time.perf_counter() - t0
    logger.info(f"{label}: COMPLETED in {total * 1000:.1f} ms (issue {issued * 1000:.1f} ms)")
    return {
        "label": label,
        "sender": list(sender),
        "receiver": list(receiver),
        "issue_ms": round(issued * 1000, 3),
        "total_ms": round(total * 1000, 3),
    }


@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_pp4_carve(mesh_device: Any, device_params: Any, pp4_stage_meshes: list[Any]) -> None:
    """Carve the four stages, then carry one payload across each boundary on the fabric."""
    stages = pp4_stage_meshes
    shape = payload_shape(PAYLOAD_MIB)
    per_shard = shape[2] // STAGES * (shape[3] // TP) * 4
    logger.info(
        f"parent {tuple(mesh_device.shape)} fabric={ttnn.get_fabric_config()} topology={per_axis_topology()}; "
        f"payload {shape} fp32; a boundary carries {TP} shards of {per_shard / 1024 / 1024:.3f} MiB "
        f"= {TP * per_shard / 1024 / 1024:.3f} MiB"
    )

    # Distinct content in every shard, so a transfer that did not happen cannot pass.
    torch.manual_seed(0)
    logger.info("building the host payload...")
    host = torch.randn(shape, dtype=torch.float32)
    logger.info("uploading the source tensor to the parent...")
    source = on_parent(host, mesh_device)
    logger.info("uploading the landing tensor to the parent...")
    landing = on_parent(torch.zeros_like(host), mesh_device)
    ttnn.synchronize_device(mesh_device)
    logger.info("reading the source's 32 shards back to the host...")
    sent = shards(source)
    assert len(sent) == STAGES * TP
    logger.info(f"setup done: {len(sent)} shards read; boundaries to carry: {BOUNDARIES}")

    if PATTERNS:
        steps = {"self": ((0, 0), (0, 0)), "axis1": ((0, 0), (0, 1)), "axis0": ((0, 0), (1, 0))}
        probes = []
        for name in PATTERNS:
            assert name in steps, f"unknown pattern {name!r}; known: {sorted(steps)}"
            sender, receiver = steps[name]
            probes.append(send_one(mesh_device, source, landing, sender, receiver, f"pattern {name}"))
        result["patterns"] = probes
        logger.info("V41_PP4_PATTERNS_RESULT " + json.dumps(probes))

    records: list[dict[str, Any]] = []
    for row in BOUNDARIES:
        for rep in range(REPS):
            elapsed = carry(mesh_device, source, landing, row)
            landed = shards(landing)
            for col in range(TP if MAX_SENDS is None else min(MAX_SENDS, TP)):
                # Only the receiver shard of the output is written by the op.
                torch.testing.assert_close(
                    landed[(row + 1) * TP + col], sent[row * TP + col], rtol=0, atol=0, equal_nan=True
                )
            records.append({"boundary": f"{row}->{row + 1}", "rep": rep, "fabric_s": elapsed, "exact": True})
            logger.info(
                f"boundary {row}->{row + 1} rep {rep}: {elapsed * 1000:.3f} ms for "
                f"{TP * per_shard / 1024 / 1024:.3f} MiB ({TP * per_shard / elapsed / 1e9:.2f} GB/s), exact"
            )

    per_boundary = {
        f"{r}->{r + 1}": sorted(x["fabric_s"] for x in records if x["boundary"] == f"{r}->{r + 1}") for r in BOUNDARIES
    }
    result: dict[str, Any] = {
        "label": "PP4_CARVE_AND_FABRIC_BOUNDARY_isolated_untraced_not_a_pipelined_time",
        "transport": "ttnn.point_to_point on the parent mesh, 8 sends a boundary, Linear",
        "parent_shape": list(mesh_device.shape),
        "stage_device_ids": [list(s.get_device_ids()) for s in stages],
        "fabric_config": str(ttnn.get_fabric_config()),
        "per_axis_topology": [str(t) for t in per_axis_topology()],
        "payload_shape": list(shape),
        "boundary_bytes": TP * per_shard,
        "bytes_per_shard": per_shard,
        "reps": records,
        "max_sends_per_boundary": MAX_SENDS,
        "boundaries": BOUNDARIES,
        "boundary_median_s": {k: v[len(v) // 2] for k, v in per_boundary.items()},
        "boundary_min_s": {k: v[0] for k, v in per_boundary.items()},
    }

    logger.info(f"V41_PP4_PROBE_RESULT {json.dumps(result)}")
    ttnn.deallocate(landing)
    ttnn.deallocate(source)
    if OUT:
        with open(OUT, "w") as fh:
            json.dump(result, fh, indent=2)
