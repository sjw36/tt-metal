# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The (4,8) parent carved into four (2,4) pipeline stages, and one boundary across them.

The first PP=4 probe:
no weights, no model, none of the V4.1
path's kernels. It answers the two questions the phase cannot proceed without.

1. Do four disjoint (2,4) children of the (4,8) parent realize at all? The
   carve, the per-stage device ids, their disjointness and that their union is
   the parent's are checked here, the way an earlier PP2 prototype
   checked two 4x4 children of the 8x4 parent
   (in
   test_mapping_pp2.py's pp2_stage_meshes). create_submesh is a method on the
   parent, not a free function.
2. What does one boundary crossing cost? Two arms, selected by
   V41_PP4_PROBE_TRANSPORT. "p2p" is the design: eight ttnn.point_to_point
   sends, one a chip of the stage, each to the chip at the same stage-local
   position in the next stage. It completed no hop that left a chip
   until the op was fixed -- it wrote a 1D
   hop-count route into the 2D fabric's mesh header -- and it now carries a
   boundary bit-exact in 2 to 5 ms at 1.0x the bytes. "collective" is the
   alternative: one all_gather along the
   boundary's parent axis, which worked while the send did not, moves
   axis-length times the bytes, and is currently faster in wall time because it
   is one op against eight issues. Both arms stay: the comparison is live until
   a traced ladder settles it. The payload is the shape and dtype the prototype's handoff carries
   (fp32, TILE), sized by V41_PP4_PROBE_PAYLOAD_MIB (default 10 MiB, the
   prototype's ~10 MiB decode handoff). All three boundaries are measured,
   because nothing says they cost the same -- and under the (2,4) stage they
   demonstrably do not: two boundaries translate along the parent's axis 0 and
   one along its axis 1.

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
from models.demos.deepseek_v3_d_p.tt.v41.ccl import fabric_num_links

STAGES = 4
PARENT_SHAPE = (4, 8)
# A stage is a (2,4) block of the parent, not the (1,8) row this probe first
# carved: a (1,8) stage cannot build the model at all
# (too few local heads for the SDPA). Another file owns the
# declaration and mapping_pp4_support.py carves it for the stage harness; these
# are kept here rather than imported because this probe deliberately imports
# none of the model path.
STAGE_SHAPE = (2, 4)  # (sp, tp)
SP, TP = STAGE_SHAPE
CHIPS_PER_STAGE = SP * TP
STAGE_OFFSETS = ((0, 0), (2, 0), (2, 4), (0, 4))
# The parent axis each boundary translates along, and the only reason the
# offsets above are the ones chosen: every consecutive pair of stages differs on
# exactly one axis, so a boundary is a single-axis move (2, 4, 2 hops) and a
# collective along that axis can express it. The length of that axis is also the
# multiple of the bytes the collective stopgap moves against the ideal.
BOUNDARY_AXES = tuple(0 if STAGE_OFFSETS[b][0] != STAGE_OFFSETS[b + 1][0] else 1 for b in range(STAGES - 1))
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
# Which transport carries a boundary. "p2p" is the design
# and works again since
# the point_to_point fix; "collective" is the
# alternative, which was the
# stopgap while the send completed no hop that leaves a chip. The collective
# moves a stage's state to every chip on the boundary's axis rather than to the
# next stage, so it moves `axis length` times the bytes an ideal send would: 4x
# on an axis-0 boundary, 8x on an axis-1 one. It is wrong as a design and its
# result is labelled, so no figure taken over it is reported as the mapping's
# boundary cost -- but it is one op against the send's eight, so it is the
# wall-time arm to beat.
TRANSPORT = os.environ.get("V41_PP4_PROBE_TRANSPORT", "p2p")
assert TRANSPORT in ("p2p", "collective"), TRANSPORT
# Whether to read the 32 shards back and verify them. On by default: a transport
# that moves the wrong bytes quickly is worse than none. Off makes a pure timing
# run, which is the only thing that should ever be timed at scale, since the
# readback is host work an order of magnitude above the transfer.
CHECK = os.environ.get("V41_PP4_PROBE_CHECK", "1") not in ("0", "", "no")
OUT = os.environ.get("V41_PP4_PROBE_OUT", "")


def shards(t: Any) -> list[torch.Tensor]:
    """Per-device host copies, in device order (the PP2 support module's helper)."""
    return [ttnn.to_torch(s).clone() for s in ttnn.get_device_tensors(t)]


def payload_shape(mib: float) -> tuple[int, int, int, int]:
    """[1, 1, rows, cols] of fp32 whose ONE BOUNDARY carries about ``mib`` MiB.

    ``mib`` is what a boundary moves -- the eight shards of one stage together,
    which is the quantity to compare with the prototype's ~10 MiB handoff --
    not what one shard carries. The first run of this probe sized a *shard* at
    the requested 10 MiB and so moved 79.875 MiB a boundary, eight times the
    intent.

    Sharded (2, 3) over the parent, every one of the 32 shards is a whole
    number of 32x32 tiles, so no shard carries padding that the transfer would
    move but the model would not.
    """
    per_shard_tiles = max(1, round(mib * 1024 * 1024 / CHIPS_PER_STAGE / 4 / (32 * 32)))
    rows_in_tiles = max(1, round(per_shard_tiles**0.5))
    cols_in_tiles = max(1, round(per_shard_tiles / rows_in_tiles))
    return (1, 1, rows_in_tiles * 32 * PARENT_SHAPE[0], cols_in_tiles * 32 * PARENT_SHAPE[1])


def on_parent(host: torch.Tensor, parent: Any) -> Any:
    """``host`` sharded over the parent's own (4,8) grid, dim 2 by row and dim 3 by column, fp32 TILE DRAM.

    Over the **parent**, not over a stage: a boundary moves the shards of one
    stage, but the tensor the shards live in spans every chip, and sharding it
    (STAGES, TP) left 16 of the 32 chips empty once a stage stopped being a row.

    Interleaved, not sharded memory: point_to_point rejects a sharded config
    (point_to_point_device_op.cpp:103).
    """
    return ttnn.from_torch(
        host,
        device=parent,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(parent, PARENT_SHAPE, dims=(2, 3)),
    )


@pytest.fixture
def pp4_stage_meshes(mesh_device: Any) -> Iterator[list[Any]]:
    """The common fixture opens all 32 devices; only this fixture carves the stages.

    The marker stays 4x8: the common conftest rejects a standalone 8-chip mesh
    on a 32-chip Blackhole, so a stage is carved, never opened. Offsets are in
    the parent's logical coordinates, one (2,4) block a stage.
    """
    assert tuple(mesh_device.shape) == PARENT_SHAPE, f"parent is {tuple(mesh_device.shape)}, expected {PARENT_SHAPE}"
    assert ttnn.get_fabric_config() == ttnn.FabricConfig.FABRIC_2D
    assert per_axis_topology() == (ttnn.Topology.Linear, ttnn.Topology.Linear), (
        f"this mapping requires Linear on both axes; the active fabric reports {per_axis_topology()}. "
        "PREFILL_TORUS_XY_CERTIFIED or the TorusXY descriptor is still in the environment."
    )
    stages = [mesh_device.create_submesh(ttnn.MeshShape(SP, TP), ttnn.MeshCoordinate(r, c)) for r, c in STAGE_OFFSETS]
    ids = [list(s.get_device_ids()) for s in stages]
    for r, (stage, sid) in enumerate(zip(stages, ids, strict=True)):
        assert (
            stage.get_num_devices() == CHIPS_PER_STAGE
        ), f"stage {r} has {stage.get_num_devices()} devices, expected {CHIPS_PER_STAGE}"
        assert tuple(stage.shape) == STAGE_SHAPE, f"stage {r} is {tuple(stage.shape)}, expected {STAGE_SHAPE}"
        assert len(set(sid)) == CHIPS_PER_STAGE, f"stage {r} repeats a device id: {sid}"
        logger.info(f"stage {r} at {STAGE_OFFSETS[r]}: devices {sid}")
    flat = [d for sid in ids for d in sid]
    assert len(set(flat)) == STAGES * CHIPS_PER_STAGE, "the four stages are not disjoint"
    assert set(flat) == set(mesh_device.get_device_ids()), "the stages' union is not the parent"
    try:
        yield stages
    finally:
        # Synchronize the PARENT, not each child. Parent and children share
        # command queues, so the parent's synchronize covers the children's
        # work -- and a child's own synchronize hangs once any work has been
        # issued on the parent, which every run of this probe does
        # (three runs and
        # a no-transport control all ended at their wrapper bound in
        # `ttnn.synchronize_device(stage)`, two of them after a clean PASSED and
        # a written result). Measurements are complete and logged before this
        # runs, so if this ever hangs again, a job's exit code is not a verdict
        # on its measurement: read the log and the JSON.
        logger.info("teardown: synchronizing the parent...")
        ttnn.synchronize_device(mesh_device)
        logger.info("teardown: releasing the stages...")
        for stage in stages:
            stage.clear_loaded_sub_device_manager()
        if hasattr(mesh_device, "quiesce_devices"):
            logger.info("teardown: quiescing...")
            mesh_device.quiesce_devices()
        logger.info("teardown: done")


def stage_coords(stage: int) -> list[tuple[int, int]]:
    """The parent coordinates of one stage's chips, in stage-local order."""
    r0, c0 = STAGE_OFFSETS[stage]
    return [(r0 + i, c0 + j) for i in range(SP) for j in range(TP)]


def carry(parent: Any, source: Any, landing: Any, boundary: int) -> float:
    """One boundary crossing the ideal way: a stage's shard sent chip to corresponding chip.

    Eight sends, one a chip of the stage, each from stage ``boundary``'s chip
    to the chip of stage ``boundary + 1`` holding the same stage-local
    position. Returns the wall time of the sends plus the parent's synchronize.
    The landing tensor is preallocated by the caller and reused: anything a
    captured graph will read or write has to exist before the first capture,
    and a boundary buffer is exactly that.

    This is the design. No point_to_point hop
    that leaves a chip completed on this mesh
    until the op's 2D route was fixed. It is the
    served boundary again.
    """
    senders, receivers = stage_coords(boundary), stage_coords(boundary + 1)
    label = f"carry {boundary}->{boundary + 1}"
    ttnn.synchronize_device(parent)
    t0 = time.perf_counter()
    for k, (snd, rcv) in enumerate(zip(senders, receivers, strict=True)):
        if MAX_SENDS is not None and k >= MAX_SENDS:
            logger.info(f"{label}: stopping after {MAX_SENDS} send(s) by V41_PP4_PROBE_MAX_SENDS")
            break
        logger.info(f"{label} chip {k} {snd} -> {rcv}: point_to_point issued...")
        ttnn.point_to_point(
            source,
            ttnn.MeshCoordinate(*snd),
            ttnn.MeshCoordinate(*rcv),
            output_tensor=landing,
            topology=ttnn.Topology.Linear,
        )
        logger.info(f"{label} chip {k}: returned")
    logger.info(f"{label}: synchronizing the parent...")
    ttnn.synchronize_device(parent)
    return time.perf_counter() - t0


def carry_collective(parent: Any, source: Any, boundary: int) -> tuple[Any, float]:
    """One boundary crossing as a collective: an all-gather along the boundary's axis.

    THE ALTERNATIVE, NOT THE DESIGN (formerly the stopgap;
    the design works again since the point_to_point fix).
    Every consecutive pair of stages differs on exactly one parent axis, so one
    all-gather along that axis puts a producing stage's state on every chip of
    the axis, the consuming stage's among them. It was the only transport with
    evidence behind it while point_to_point completed no hop at all; it is now
    the cheaper of the two in wall time and by far the more expensive in
    bytes.

    What it costs, and why no figure from it is the mapping's boundary cost: an
    all-gather along an axis of length L leaves L shards on every chip of that
    axis where an ideal send would have put one shard on one chip, so it moves
    L times the bytes (L = 4 on an axis-0 boundary, 8 on an axis-1 one) and it
    delivers them to chips that are not the consumer. Returns the gathered
    tensor and the wall time of the issue plus the parent's synchronize.

    The slice that picks a consumer's own piece out of the gathered tensor is a
    read-time offset into it, different on each chip of the consuming stage, so
    it is not a transfer and is not timed here. A design that instead needs the
    state re-sharded into the consumer's own layout pays one more op, which the
    numerics ladder will see.
    """
    axis = BOUNDARY_AXES[boundary]
    dim = 2 if axis == 0 else 3  # rows are sharded over axis 0, columns over axis 1
    label = f"collective {boundary}->{boundary + 1}"
    ttnn.synchronize_device(parent)
    logger.info(f"{label}: all_gather on cluster_axis={axis} dim={dim} issuing...")
    t0 = time.perf_counter()
    gathered = ttnn.all_gather(
        source,
        dim=dim,
        cluster_axis=axis,
        num_links=fabric_num_links(),
        topology=ttnn.Topology.Linear,
    )
    issued = time.perf_counter() - t0
    logger.info(f"{label}: returned in {issued * 1000:.1f} ms; synchronizing the parent (a hang shows here)...")
    ttnn.synchronize_device(parent)
    elapsed = time.perf_counter() - t0
    logger.info(f"{label}: COMPLETED in {elapsed * 1000:.1f} ms (issue {issued * 1000:.1f} ms)")
    return gathered, elapsed


def check_collective(gathered: Any, sent: list[torch.Tensor], boundary: int) -> dict[str, Any]:
    """Every chip of the consuming stage holds the producing stage's state, bit for bit.

    After an all-gather on the boundary's axis, the chip at parent (r, c) holds
    the concatenation, along the gathered dim, of every shard on its own line of
    that axis -- which includes the shard the chip at the same position in the
    producing stage sent. Checked on the consuming stage's chips, against the
    host payload, with no tolerance.

    Every comparison is logged **before** it is asserted, with both shapes and
    the worst difference. pytest keeps a failed assertion's traceback for its
    end-of-session summary, and a fixture teardown that then hangs means the
    summary is never printed: the first run of this check failed and said
    nothing at all about why. A probe for a transport that may not
    work has to report in the log, as it goes.
    """
    axis = BOUNDARY_AXES[boundary]
    dim = 2 if axis == 0 else 3
    landed = shards(gathered)
    rows, cols = PARENT_SHAPE
    logger.info(
        f"check {boundary}->{boundary + 1}: gathered global {tuple(gathered.shape)}, "
        f"{len(landed)} device tensors, first local {tuple(landed[0].shape)}, axis {axis} dim {dim}"
    )
    worst = 0.0
    for r, c in stage_coords(boundary + 1):
        line = [sent[rr * cols + c] for rr in range(rows)] if axis == 0 else [sent[r * cols + cc] for cc in range(cols)]
        want = torch.cat(line, dim=dim)
        got = landed[r * cols + c]
        if tuple(got.shape) != tuple(want.shape):
            logger.error(
                f"check {boundary}->{boundary + 1} chip ({r},{c}): got {tuple(got.shape)} want {tuple(want.shape)}"
            )
            raise AssertionError(
                f"boundary {boundary}->{boundary + 1} chip ({r},{c}): the gathered local shape "
                f"{tuple(got.shape)} is not the {tuple(want.shape)} an all-gather of the axis would give"
            )
        diff = float((got - want).abs().max())
        worst = max(worst, diff)
        logger.info(f"check {boundary}->{boundary + 1} chip ({r},{c}): shapes agree, max abs diff {diff}")
        if diff != 0.0:
            raise AssertionError(f"boundary {boundary}->{boundary + 1} chip ({r},{c}): max abs diff {diff}, not exact")
    logger.info(f"check {boundary}->{boundary + 1}: all {CHIPS_PER_STAGE} consumer chips exact")
    return {"consumer_chips_checked": CHIPS_PER_STAGE, "worst_abs_diff": worst}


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
    rows, cols = PARENT_SHAPE
    per_shard = shape[2] // rows * (shape[3] // cols) * 4
    logger.info(
        f"parent {tuple(mesh_device.shape)} fabric={ttnn.get_fabric_config()} topology={per_axis_topology()}; "
        f"payload {shape} fp32; transport {TRANSPORT}; a boundary carries {CHIPS_PER_STAGE} shards of "
        f"{per_shard / 1024 / 1024:.3f} MiB = {CHIPS_PER_STAGE * per_shard / 1024 / 1024:.3f} MiB"
    )
    # Declared before the first arm runs: pattern probe assigned into
    # `result` before it existed, which would have been a NameError the moment a
    # pattern run got past the hang.
    result: dict[str, Any] = {
        "label": (
            "PP4_CARVE_AND_COLLECTIVE_STOPGAP_BOUNDARY_isolated_untraced_not_a_pipelined_time"
            if TRANSPORT == "collective"
            else "PP4_CARVE_AND_FABRIC_BOUNDARY_isolated_untraced_not_a_pipelined_time"
        ),
        "transport": (
            "STOPGAP: ttnn.all_gather along the boundary's parent axis, Linear, "
            "axis-length times the bytes of an ideal send, delivered to every chip of the axis "
            "; NOT the design's boundary cost"
            if TRANSPORT == "collective"
            else "ttnn.point_to_point on the parent mesh, one send a chip of the stage, Linear"
        ),
        "transport_arm": TRANSPORT,
        "parent_shape": list(mesh_device.shape),
        "stage_shape": list(STAGE_SHAPE),
        "stage_offsets": [list(o) for o in STAGE_OFFSETS],
        "boundary_axes": list(BOUNDARY_AXES),
        "stage_device_ids": [list(s.get_device_ids()) for s in stages],
        "fabric_config": str(ttnn.get_fabric_config()),
        "per_axis_topology": [str(t) for t in per_axis_topology()],
        "payload_shape": list(shape),
        "boundary_bytes": CHIPS_PER_STAGE * per_shard,
        "bytes_per_shard": per_shard,
        "max_sends_per_boundary": MAX_SENDS,
        "boundaries": BOUNDARIES,
    }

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
    assert len(sent) == PARENT_SHAPE[0] * PARENT_SHAPE[1], (
        f"{len(sent)} device tensors for a {PARENT_SHAPE} parent: the payload is sharded over the parent, "
        "not over a stage"
    )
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

    ideal_bytes = CHIPS_PER_STAGE * per_shard
    records: list[dict[str, Any]] = []
    for b in BOUNDARIES:
        axis = BOUNDARY_AXES[b]
        # Two figures, because one of them is easy to overstate. After an
        # all-gather on an axis of length L every chip of the mesh holds L
        # shards, so L * per_shard * 32 bytes are *resident*; of those each chip
        # received L - 1 (its own shard was already there). The ideal is one
        # delivery of a stage's own shards, so the stopgap's cost is the second
        # figure against that, and the first is what it occupies.
        length = PARENT_SHAPE[axis]
        resident = length * per_shard * (rows * cols) if TRANSPORT == "collective" else ideal_bytes
        moved = (length - 1) * per_shard * (rows * cols) if TRANSPORT == "collective" else ideal_bytes
        for rep in range(REPS):
            if TRANSPORT == "collective":
                gathered, elapsed = carry_collective(mesh_device, source, b)
                try:
                    if CHECK:
                        check_collective(gathered, sent, b)
                finally:
                    # A live parent-mesh tensor left behind by a failed check is
                    # the difference between a reported failure and a fixture
                    # teardown that hangs on a stage synchronize.
                    ttnn.deallocate(gathered)
            else:
                elapsed = carry(mesh_device, source, landing, b)
                landed = shards(landing)
                senders, receivers = stage_coords(b), stage_coords(b + 1)
                for k in range(CHIPS_PER_STAGE if MAX_SENDS is None else min(MAX_SENDS, CHIPS_PER_STAGE)):
                    sr, sc = senders[k]
                    rr, rc = receivers[k]
                    # Only the receiver shard of the output is written by the op.
                    torch.testing.assert_close(
                        landed[rr * cols + rc], sent[sr * cols + sc], rtol=0, atol=0, equal_nan=True
                    )
            records.append(
                {
                    "boundary": f"{b}->{b + 1}",
                    "axis": axis,
                    "rep": rep,
                    "fabric_s": elapsed,
                    "bytes_received": moved,
                    "bytes_resident_after": resident,
                    "received_multiple": round(moved / ideal_bytes, 2),
                    "resident_multiple": round(resident / ideal_bytes, 2),
                    "exact": True,
                }
            )
            logger.info(
                f"boundary {b}->{b + 1} (axis {axis}) rep {rep}: {elapsed * 1000:.3f} ms; "
                f"{ideal_bytes / 1024 / 1024:.3f} MiB of state, {moved / 1024 / 1024:.3f} MiB received "
                f"({moved / ideal_bytes:.1f}x) and {resident / 1024 / 1024:.3f} MiB resident "
                f"({resident / ideal_bytes:.1f}x), {ideal_bytes / elapsed / 1e9:.2f} GB/s of state, exact"
            )

    per_boundary = {
        f"{r}->{r + 1}": sorted(x["fabric_s"] for x in records if x["boundary"] == f"{r}->{r + 1}") for r in BOUNDARIES
    }
    result["reps"] = records
    result["ideal_boundary_bytes"] = ideal_bytes
    result["boundary_median_s"] = {k: v[len(v) // 2] for k, v in per_boundary.items()}
    result["boundary_min_s"] = {k: v[0] for k, v in per_boundary.items()}

    logger.info(f"V41_PP4_PROBE_RESULT {json.dumps(result)}")
    ttnn.deallocate(landing)
    ttnn.deallocate(source)
    if OUT:
        with open(OUT, "w") as fh:
            json.dump(result, fh, indent=2)
