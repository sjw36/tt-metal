# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""PP=4 prefill across four (2,4) child meshes, the boundary and the cut's crossings carried child to child.

The pipeline the numerics ladder judges. Each stage is a
mapping_pp4_support.PP4Stage on its own child mesh (stage 0 with the embedding, the last with the head); a
boundary carries the stage's output stream and pre-mix, and the crossings its cut has, over
ttnn.D2DStreamService, which issues nothing on the parent mesh
(parent and child work cannot be interleaved).

What crosses a boundary b -> b+1 is read from the implementation, not from a table:

* ``x`` [1, 1, S/sp, hc*hidden/tp] fp32 and ``pre`` [1, 1, S/sp, hc] fp32: always;
* the KV tensor of every KV source the next stage's layers read but do not hold
  (mapping_pp4_support.external_sources), whole, after the chunk wrote its rows, into the consuming stage's
  replica (PP4StageState) -- and that source's index-K cache when an index source of the next stage scores it;
* the top-k an index source of this stage published, when the next stage's leading consumers reuse it
  (external_topk_source).
* the candidate source's published candidate list, across every boundary between the stage that runs the
  candidate source and the last stage with a candidate index source (``candidates`` in the plan; the literal cut's
  2 -> 3: source 20's list, read by L32 and L36). While every visible block is a candidate (at most
  CANDIDATE_TOPK_BLOCKS x CANDIDATE_BLOCK_SIZE = 16,384 compressed rows) ``CandidateBlocks.ids`` is None and the
  object crosses as it is, holding no tensor. Past that it is ``ids`` [1, 1, S/(sp*tp), CANDIDATE_TOPK_BLOCKS]
  uint32 row-major, the queries' head->sequence layout, which is the same on both stages: it rides in the
  boundary's uint32 selection pair (``sel``) beside the top-k, at fixed columns, and is sliced back on the next
  stage (copies: exact). The top-k and the list share one pair because a chip offers 7 claimable service cores and
  each pair claims one on every chip of both stages; literal stage 2 already uses all 7.

**The crossing form** (``V41_PP4_CROSSING``). ``delta`` (the default): a
boundary carries only the rows of each crossing source that the chunk or the step wrote, into the consuming stage's
replica, through two pairs whose size does not depend on ``max_seq``:

* ``delta`` (prefill) ``[1, 1, chunk / r_min, sum of widths]`` row-major, replicated: a chunk's new compressed rows of
  every crossing source side by side in fixed columns (``delta_columns``: the KV rows, then the index keys when the
  next stage scores the source), the rows ``[start / r, start / r + chunk / r)`` of each (the chunk's own window of
  the source's compressed rows, which holds every row the chunk wrote), written into the replica at the same rows;
* ``ddelta`` (decode) ``[1, 1, 32, the same widths]``: the step's 32-row tile of each source's new row and index
  keys (``rows<src>``, ``keys<src>`` of pp4_decode.StageDecoder) in the same columns.

The two take one service core each, where the whole form takes one a crossing tensor (``kv<src>``, ``index_k<src>``)
and borrows them for decode: at the literal cut that is 7 of 7 on stages 1 and 2 either way. The window region of a
source's KV tensor (its first WINDOW_SLOT + chunk rows) is not carried: every consumer layer rewrites it with its own
window before its attention reads it (V41PrefillState.write_window). ``whole``: the form before this branch, every
crossing tensor carried whole each chunk, and each decode crossing carried in an envelope of the whole prefill
state's size. The two must give bit-identical logits and selections (copies either way).

Each carried quantity is its own D2D pair (a pair is one fixed spec), created before any traffic, except the
selection pair, which packs the top-k and the candidate list of a boundary that carries both, and the delta pairs,
which pack a boundary's sources. Untraced: the
host issues every stage in turn and the device overlaps what the queues allow. Correctness is judged against the
same layer schedule run unsplit on one stage's mesh (``prefill_reference``), bit for bit, and at full depth by
next-token accuracy on the real text.

**The schedule** (``V41_PP4_SCHEDULE``). ``serial`` (the default): a chunk
crosses every stage and boundary before the next chunk starts, as above. ``microbatch``: the chunks fill the pipeline.
At tick ``k`` stage ``s`` runs chunk ``k - s``; the host issues every busy stage's chunk without waiting, so the four
child meshes compute at once, then synchronizes them all and carries 2->3, 1->2, 0->1. A carry drains both of its
stages (the D2D lease: ``release_fabric_links`` only once the stage's queue is finished), so a tick is the slowest
stage's chunk plus the carries. The carries run in reverse order, each stage's own outgoing carry before the carry
into it, because ``advance`` clears the selection a carry delivers: a stage sends its top-k, advances, then receives
the next chunk's. The chunks' arithmetic and carries are the serial schedule's; only their order in time changes, so
the two are bit-identical. ``prefill(timed=True)`` then records each tick: every stage's issue time (host), the time
its synchronize returned, the carries and the tick (``tick_records``).
"""

import os
import time
from typing import Any, Sequence

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    PP4Stage,
    external_sources,
    external_topk_source,
    stage_chunks,
)
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand
from models.demos.deepseek_v3_d_p.tt.v41.indexer import CandidateBlocks

_WORKERS = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))
_FIFO = 16384
# V41_PP4_CHECK_CROSSING=1: after each carry of a selection, read what was sent and what arrived to the host and
# compare them bit for bit, chip by chip (a unit check of the crossing inside a real pipeline; costs host reads)
CHECK_CROSSING = os.environ.get("V41_PP4_CHECK_CROSSING", "0") == "1"
# V41_DECODE_INPUT_TIMING=1: ``carry_parts`` holds the host time of each pair of the
# last decode carry (ms), from its packing to its slices back; timing only
CARRY_TIMING = os.environ.get("V41_DECODE_INPUT_TIMING", "0") == "1"
# V41_PP4_CROSSING: ``delta`` (default) or ``whole`` (the module docstring, "The crossing form")
CROSSING = os.environ.get("V41_PP4_CROSSING", "delta")
# V41_PP4_PREFILL_STEP_LOG=1 (diagnosis): prefill
# synchronizes each stage after its layers and each boundary after its carry, and logs both, so a hang names its place
PREFILL_STEP_LOG = os.environ.get("V41_PP4_PREFILL_STEP_LOG", "0") == "1"
assert CROSSING in ("delta", "whole"), f"V41_PP4_CROSSING must be delta or whole, not {CROSSING!r}"
# V41_PP4_SCHEDULE: ``serial`` (default) or ``microbatch`` (the module docstring, "The schedule")
SCHEDULE = os.environ.get("V41_PP4_SCHEDULE", "serial")
# The prefill wave's host timers:
# tests/v41/pp4_wave.py sets this to its clock while a wave runs
# under V41_PP4_WAVE_TIMES, and ``Boundary.carry_start`` / ``carry`` mark each pair's drain and end on it. None (the
# default): nothing is marked. A mark is a host clock read; no device call is added or moved.
WAVE_CLOCK = None
# tests/v41/pp4_wave.py sets this False while a wave's carries are issued under
# V41_PP4_WAVE_CARRY=queued; ``carry`` then starts each pair with no host drain of the receiver. True (the default):
# as before.
PREFILL_DRAIN = True
assert SCHEDULE in ("serial", "microbatch"), f"V41_PP4_SCHEDULE must be serial or microbatch, not {SCHEDULE!r}"
ROWS = ttnn.TILE_SIZE  # the decode tile


def delta_columns(plan: dict, probe: Any) -> tuple[dict[str, tuple[int, int]], Any, Any]:
    """The delta pairs' columns at one boundary: ``kv<src>`` (the source's KV row width) then ``index_k<src>`` (when
    the next stage scores the source), per crossing source in plan order; and the one dtype and layout they share,
    read from the consuming stage's own state tensors (``probe``). Empty when the boundary carries no source."""
    cols, a, kinds = {}, 0, set()
    for source in plan["kv"]:
        names = [(f"kv{source}", probe.kv[source])]
        if source in plan["index_k"]:
            names.append((f"index_k{source}", probe.index_k[source]))
        for name, t in names:
            if t.dtype == ttnn.bfloat8_b:
                # a bfp8 state's rows and keys cross as their logical bf16 rows (exact), the
                # rows 512 wide and the keys 128, and are encoded again on the consuming stage, as a bfp8 pool's
                # decode rows are (pp4_decode)
                w, kind = (C.HEAD_DIM if name.startswith("kv") else C.INDEX_HEAD_DIM), (
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                )
            else:
                w, kind = int(t.shape[-1]), (t.dtype, t.layout)
            cols[name] = (a, w)
            a += w
            kinds.add(kind)
    if not cols:
        return {}, None, None
    if len(kinds) != 1:
        # e.g. TT_V41_KV_FORMAT=scaled_fp8 states (uint8 KV rows beside bf16 index keys): one pair holds one dtype
        raise NotImplementedError(f"the delta pair packs one dtype, the crossing has {sorted(map(str, kinds))}")
    dtype, layout = kinds.pop()
    assert layout == ttnn.ROW_MAJOR_LAYOUT, layout
    return cols, dtype, layout


def _free_slice(part: Any, whole: Any) -> None:
    """Free a ``ttnn.slice`` result, unless it spans the whole tensor: a full-range slice is the input itself (the last
    chunk's window of a source's index keys is all of them), and freeing it would free the state."""
    if tuple(part.shape) != tuple(whole.shape):
        ttnn.deallocate(part)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """A host tensor's bit pattern, so a comparison is bit for bit (NaN payloads and signed zeros included)."""
    if t.dtype in (torch.float32, torch.int32):
        return t.view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16, torch.int16):
        return t.view(torch.int16)
    return t


def _bfp8_state(state: Any) -> bool:
    """A prefill state holding rows or keys in bfp8."""
    return getattr(state, "index_format", "bf16") == "bfp8" or any(t.dtype == ttnn.bfloat8_b for t in state.kv.values())


def selection_columns(plan: dict) -> dict[str, tuple[int, int]]:
    """The uint32 selection pair's column ranges at a boundary that carries the candidate list: the top-k first
    (when the boundary carries one), then the CANDIDATE_TOPK_BLOCKS ids. Empty when the boundary carries no list
    (its top-k, if any, then crosses in its own ``topk`` pair as before)."""
    if not plan["candidates"]:
        return {}
    cols, a = {}, 0
    if plan["topk"] is not None:
        cols["topk"] = (0, C.INDEX_TOPK)
        a = C.INDEX_TOPK
    cols["cand"] = (a, a + C.CANDIDATE_TOPK_BLOCKS)
    return cols


def chip_tensors(t: Any) -> torch.Tensor:
    """Every chip's local tensor of ``t``, stacked in the mesh's device order on the host, for a bit-for-bit
    comparison (the D2D pair carries chip (r, c) of one stage to chip (r, c) of the next). An integer tensor comes
    back as int64 holding its uint32 values: torch reads a uint32 device tensor as torch.uint32, which sorts and
    reduces in almost no kernel."""
    chips = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]
    if not chips[0].is_floating_point():
        chips = [c.to(torch.int64) & 0xFFFFFFFF for c in chips]
    return torch.stack(chips)


def _alloc(mesh: Any, shape: Sequence[int], dtype: Any, layout: Any) -> Any:
    return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)


def _placements(kind: str) -> list[Any]:
    return {
        "sharded": [ttnn.PlacementShard(2), ttnn.PlacementShard(3)],  # rows over SP, columns over TP
        "rows": [ttnn.PlacementShard(2), ttnn.PlacementReplicate()],  # rows over SP, replicated over TP
        "replicated": [ttnn.PlacementReplicate(), ttnn.PlacementReplicate()],
    }[kind]


def _global_shape(local: Sequence[int], kind: str, sp: int, tp: int) -> list[int]:
    a, b, r, c = (int(d) for d in local)
    if kind == "sharded":
        return [a, b, r * sp, c * tp]
    if kind == "rows":
        return [a, b, r * sp, c]
    return [a, b, r, c]


class Boundary:
    """The D2D pairs of one boundary, one a carried quantity, created on first use with that tensor's spec."""

    def __init__(self, sender: Any, receiver: Any, index: int):
        self.sender, self.receiver, self.index = sender, receiver, index
        self.pairs: dict[str, tuple[Any, Any]] = {}
        self.bytes: dict[str, int] = {}
        self.local: dict[str, tuple[int, ...]] = {}

    def open(self, name: str, local: Sequence[int], dtype: Any, layout: Any, kind: str) -> None:
        """Create the pair for one carried quantity, from its per-chip shape. Every pair is opened before any
        traffic: creating one while carries were in flight hung inside create_pair
        on the device."""
        assert name not in self.pairs, name
        self._create(name, local, dtype, layout, kind)

    def _pair(self, name: str, t: Any, kind: str) -> tuple[Any, Any]:
        assert name in self.pairs, f"boundary {self.index}->{self.index + 1}: no pair {name!r} opened"
        sender, receiver = self.pairs[name]
        assert tuple(t.shape) == self.local[name], (name, tuple(t.shape), self.local[name])
        return sender, receiver

    def _create(self, name: str, local: Sequence[int], dtype: Any, layout: Any, kind: str) -> None:
        sp, tp = tuple(self.sender.shape)
        spec = ttnn.TensorSpec(
            shape=ttnn.Shape(_global_shape(local, kind, sp, tp)),
            dtype=dtype,
            layout=layout,
            buffer_type=ttnn.BufferType.DRAM,
        )
        t0 = time.perf_counter()
        self.pairs[name] = ttnn.D2DStreamService.create_pair(
            sender_mesh=self.sender,
            receiver_mesh=self.receiver,
            global_spec=spec,
            mapper=ttnn.create_mesh_mapper(self.sender, ttnn.MeshMapperConfig(placements=_placements(kind))),
            fifo_size_bytes=_FIFO,
            sender_worker_cores=_WORKERS,
            receiver_worker_cores=_WORKERS,
            socket_buffer_type=ttnn.BufferType.L1,
            metadata_size_bytes=0,
            # Leased, not owned: an OWN-mode pair holds its fabric link for good, and the stage's own collectives
            # then never get it (a run waited forever in the first distributed RMS norm once ten pairs were
            # open). The in-tree prefill runner leases too (models/demos/common/prefill/runners).
            share_fabric_links=True,
        )
        elem = {ttnn.float32: 4, ttnn.uint32: 4, ttnn.bfloat16: 2}.get(dtype, 0)
        n = 1
        for d in local:
            n *= int(d)
        self.bytes[name] = n * elem  # a chip's logical bytes (tile padding not counted)
        self.local[name] = tuple(int(d) for d in local)
        logger.info(
            f"boundary {self.index}->{self.index + 1}: pair {name!r} {kind} local {tuple(local)} {dtype} "
            f"{layout} created in {time.perf_counter() - t0:.2f} s ({len(self.pairs)} pairs)"
        )

    def carry(self, name: str, t: Any, kind: str) -> Any:
        """Push ``t`` from the sender stage and return the receiver's tensor (the pair's backing tensor: copy or
        consume it before this pair carries again)."""
        got = self.carry_finish(self.carry_start(name, t, kind, drain=PREFILL_DRAIN))
        if WAVE_CLOCK is not None:
            WAVE_CLOCK.mark(f"c{self.index}{name}")
        return got

    def carry_start(self, name: str, t: Any, kind: str, drain: bool = True) -> tuple:
        """``carry``'s first half: the outbound op, the receiver drained, both leases granted, the inbound op. The
        transfer runs from here; ``carry_finish`` waits for it. Two boundaries over disjoint stages may be started
        together and finished together (V41_PP4_CARRY=paired). ``drain=False`` (V41_PP4_TICK=queued):
        the receiver is not drained by the host; the grants, the inbound op and the fences are
        command-queue work (D2DStreamService{Sender,Receiver}::release_fabric_links / wait_for_fabric_links enqueue
        kernels, non-blocking), so each runs behind whatever its stage already has queued, and the host does not
        wait."""
        sender, receiver = self._pair(name, t, kind)
        ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(sender, t)
        # Lease the links for exactly this transfer, with no collective of either stage in flight: the sending
        # service forwards only once the outbound op (queued behind the stage's layers) marks the data ready, and
        # the receiving stage is drained before its link is granted. Both leases are reclaimed before the host
        # issues anything else, so the next stage's collectives find the links free. Serial, and correct first.
        # Without the drain the receiver's grant is ordered behind its stage's queued work by the queue itself.
        clock = WAVE_CLOCK
        if drain:
            if clock is not None:
                clock.mark(f"d{self.index}{name}<")
            ttnn.synchronize_device(self.receiver)
            if clock is not None:
                clock.mark(f"d{self.index}{name}>")
        sender.release_fabric_links()
        receiver.release_fabric_links()
        got = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(receiver)[0]
        return sender, receiver, got

    @staticmethod
    def carry_finish(handle: tuple) -> Any:
        """``carry``'s second half: both leases back -> the receiver's tensor."""
        sender, receiver, got = handle
        sender.wait_for_fabric_links()
        receiver.wait_for_fabric_links()
        return got

    def close(self) -> None:
        for name in list(self.pairs):
            sender, receiver = self.pairs.pop(name)
            del receiver
            del sender


def stage_plan(layers_per_stage: Sequence[Sequence[int]]) -> list[dict[str, Any]]:
    """Per boundary b -> b+1, what crosses: the KV sources (and which need their index-K) and the top-k source.

    Every crossing must be produced in the stage right before its consumer, as it is under both declared cuts; a
    schedule that would need a crossing to skip a stage is rejected here rather than silently starved. The
    candidate list is the exception that may pass through: it crosses every boundary from the stage that runs the
    candidate source to the last stage holding a candidate index source (``candidates``), since only the source
    writes it and a stage in between forwards what it received.
    """
    plan = []
    src = C.CANDIDATE_SOURCE_LAYER
    consumers = [l for l in C.INDEX_SOURCE_LAYERS if 0 <= src < l]
    for b in range(len(layers_per_stage) - 1):
        nxt = list(layers_per_stage[b + 1])
        here = set(layers_per_stage[b])
        kv = external_sources(nxt)
        assert all(s in here for s in kv), f"stage {b + 1} reads KV sources {kv} not all made in stage {b}"
        idx = [s for s in kv if any(l in C.INDEX_SOURCE_LAYERS and C.kv_source(l) == s for l in nxt)]
        topk = external_topk_source(nxt)
        assert topk is None or topk in here, f"stage {b + 1} reuses index source {topk}'s top-k, not in stage {b}"
        # the top-k a stage leaves in state.selection is its LAST index source's; it must be the one consumed
        if topk is not None:
            last = [l for l in layers_per_stage[b] if l in C.INDEX_SOURCE_LAYERS][-1]
            assert last == topk, f"stage {b} ends on index source {last}, stage {b + 1} needs {topk}'s top-k"
        needs_candidates = any(l in C.INDEX_SOURCE_LAYERS and l > C.CANDIDATE_SOURCE_LAYER for l in nxt)
        before = {l for st in layers_per_stage[: b + 1] for l in st}
        after = {l for st in layers_per_stage[b + 1 :] for l in st}
        carries = src in before and any(l in after for l in consumers)
        plan.append(
            {"kv": kv, "index_k": idx, "topk": topk, "candidates_possible": needs_candidates, "candidates": carries}
        )
    return plan


class PP4Pipeline:
    """Stages built on their child meshes; ``prefill`` runs a prompt through all of them, chunk by chunk."""

    def __init__(self, meshes: Sequence[Any], layers_per_stage: Sequence[Sequence[int]], build: Any):
        """``build(mesh, layers, embedding, head) -> PP4Stage``; ``meshes[s]`` holds stage s."""
        assert len(meshes) == len(layers_per_stage) >= 1
        self.layers_per_stage = [list(l) for l in layers_per_stage]
        self.plan = stage_plan(self.layers_per_stage)
        n = len(self.layers_per_stage)
        self.stages: list[PP4Stage] = [
            build(meshes[s], self.layers_per_stage[s], embedding=s == 0, head=s == n - 1) for s in range(n)
        ]
        self.boundaries = [Boundary(meshes[b], meshes[b + 1], b) for b in range(n - 1)]
        self._topk_wide: dict[int, Any] = {}
        self._sel_wide: dict[int, Any] = {}
        self.sel_cols = [selection_columns(p) for p in self.plan]
        self.crossing_checks: list[dict] = []  # V41_PP4_CHECK_CROSSING: one record a carried selection
        self.decode_envelopes: dict[int, dict[str, Any]] = {}
        self.crossing = CROSSING
        self.delta_cols: list[dict[str, tuple[int, int]]] = [{} for _ in self.plan]  # the delta form's columns
        self._delta_env: dict[int, Any] = {}  # the prefill delta's fixed sender buffer, per boundary
        self._open_pairs()
        self.stage_s: list[list[float]] = [[] for _ in range(n)]  # per stage, per chunk: issue + device, synced
        self.boundary_s: list[list[float]] = [[] for _ in range(n - 1)]
        self.tick_records: list[dict] = []  # the microbatch schedule's, per tick (timed)

    def _open_pairs(self) -> None:
        """Every boundary's pairs, from the stage geometry and a consuming stage's own state tensors, before any
        traffic. The top-k is carried at INDEX_TOPK wide; a narrower one (a short prompt's source, fewer visible
        rows) is padded into a fixed buffer for the carry and sliced back after."""
        for b, bd in enumerate(self.boundaries):
            st = self.stages[b + 1]
            sp, tp = tuple(st.mesh_device.shape)
            rows = st.chunk // sp
            probe = st.new_state()
            plan = self.plan[b]
            mesh = self.stages[b].mesh_device
            if self.crossing == "whole":
                for source in plan["kv"]:
                    t = probe.kv[source]
                    bd.open(f"kv{source}", tuple(t.shape), t.dtype, t.layout, "replicated")
                for source in plan["index_k"]:
                    t = probe.index_k[source]
                    bd.open(f"index_k{source}", tuple(t.shape), t.dtype, t.layout, "replicated")
            else:
                dcols, dtype, layout = delta_columns(plan, probe)
                self.delta_cols[b] = dcols
                if dcols:
                    # a chunk's new rows of the boundary's lowest-ratio source bound the delta's rows; the decode
                    # step's are the 32-row tile. Both are fixed: neither depends on max_seq
                    rows_p = st.chunk // min(C.compress_ratio(s) for s in plan["kv"])
                    width = max(a + w for a, w in dcols.values())
                    bd.open("delta", (1, 1, rows_p, width), dtype, layout, "replicated")
                    bd.open("ddelta", (1, 1, ROWS, width), dtype, layout, "replicated")
                    self._delta_env[b] = _alloc(mesh, (1, 1, rows_p, width), dtype, layout)
            cols = self.sel_cols[b]
            if cols:
                # the top-k (if any) and the candidate list, side by side in one uint32 pair (the service-core
                # budget: the module docstring), written into this fixed sender buffer and sliced back after
                shape = (1, 1, st.chunk // (sp * tp), max(e for _, e in cols.values()))
                bd.open("sel", shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "sharded")
                self._sel_wide[b] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(list(shape)),
                    ttnn.uint32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    self.stages[b].mesh_device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
            elif plan["topk"] is not None:
                shape = (1, 1, st.chunk // (sp * tp), C.INDEX_TOPK)
                bd.open("topk", shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "sharded")
                self._topk_wide[b] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(list(shape)),
                    ttnn.uint32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    self.stages[b].mesh_device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
            # the stream and the pre-mix cross as one pair, side by side: a chip offers 7 claimable service cores and
            # each pair claims one on every chip of both stages (the 8th failed). The pre-mix is
            # HC_MULT = 4 wide in a 32-wide tile and a pair's spec must fill its buffer, so it rides padded to a tile
            width = C.HC_MULT * C.EMB_SIZE // tp + ttnn.TILE_SIZE
            bd.open("xp", (1, 1, rows, width), ttnn.float32, ttnn.TILE_LAYOUT, "sharded")
            # the decode step's own: the 32-row tile's stream and pre-mix; its crossings travel in the ``ddelta`` pair
            # (the delta form) or in the prefill pairs of the same name (the whole form), written into these
            # sender-side envelopes (decode_envelopes, carry_decode)
            bd.open("dxp", (1, 1, ttnn.TILE_SIZE, width), ttnn.float32, ttnn.TILE_LAYOUT, "sharded")
            env = {}
            if self.crossing == "whole":
                # the envelopes of the whole form: the decode's 32 rows ride at the head of a whole prefill state
                for source in plan["kv"]:
                    t = probe.kv[source]
                    env[f"kv{source}"] = ttnn.allocate_tensor_on_device(t.spec, mesh)
                for source in plan["index_k"]:
                    t = probe.index_k[source]
                    env[f"index_k{source}"] = ttnn.allocate_tensor_on_device(t.spec, mesh)
            elif self.delta_cols[b]:
                dwidth = max(a + w for a, w in self.delta_cols[b].values())
                env["ddelta"] = _alloc(mesh, (1, 1, ROWS, dwidth), dtype, layout)
            if self.sel_cols[b]:
                env["sel"] = self._sel_wide[b]
            elif plan["topk"] is not None:
                env["topk"] = self._topk_wide[b]
            self.decode_envelopes[b] = env
            del probe

    def close(self) -> None:
        for b in self.boundaries:
            b.close()

    def prefill(
        self,
        tokens: torch.Tensor,
        scored: int = 1,
        timed: bool = False,
        states: list | None = None,
        schedule: str | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """tokens [S] -> (fp32 logits [scored, vocab] of the last ``scored`` positions, the final x / pre on host).

        ``timed``: synchronize each stage after its layers and each boundary after its carry, so the per-stage
        and per-boundary seconds are isolated -- a serial pipeline, the right instrument for cadence, not for
        overlap. ``schedule``: ``serial`` or ``microbatch`` (default ``V41_PP4_SCHEDULE``; the module docstring);
        under ``microbatch`` ``timed`` synchronizes each carry's receiving stage after it, and every tick is
        recorded in ``tick_records``."""
        schedule = schedule or SCHEDULE
        assert schedule in ("serial", "microbatch"), schedule
        n = len(self.stages)
        gens = [stage_chunks(st, tokens, scored) for st in self.stages]
        if states is None:
            states = [st.new_state() for st in self.stages]
        else:  # a request pool's states (allocated before any capture), reset to what a fresh request starts from
            for st, state in zip(self.stages, states, strict=True):
                st.reset_state(state)
        first_scored = int(tokens.numel()) - scored
        if schedule == "microbatch":
            scored_rows, final = self._prefill_ticks(gens, states, tokens, first_scored, timed)
            last = self.stages[-1]
            ttnn.synchronize_device(last.mesh_device)
            self.last_states = states
            return last._logits(scored_rows), final
        scored_rows: list = []
        final: dict = {}
        for inputs in zip(*gens, strict=True):
            x = pre = None
            for s, (st, (host, ids, engram, _)) in enumerate(zip(self.stages, inputs, strict=True)):
                state = states[s]
                if s == 0:
                    x = mhc_expand(ttnn.typecast(st.embedding(ids), ttnn.float32), C.HC_MULT)
                    pre = st.pre_mix
                t0 = time.perf_counter()
                taps = []
                for layer, block in zip(st.layers, st.blocks, strict=True):
                    if layer in st.engram:
                        x = st.engram[layer](x, engram[layer])
                    if st.dspark is not None and layer in C.DSPARK_TARGET_LAYER_IDS:
                        taps.append(st.dspark.tap(x))  # the DSpark tap: the block's input
                    x, pre = block(x, pre, state, host.length)
                if st.dspark is not None:
                    self._seed_dspark(st, state, taps, host)
                if PREFILL_STEP_LOG:
                    logger.info(
                        f"PP4 prefill step: chunk at {host.start} (+{host.length}) stage {s} issued; synchronizing"
                    )
                    ttnn.synchronize_device(st.mesh_device)
                    logger.info(f"PP4 prefill step: chunk at {host.start} stage {s} done")
                if timed:
                    ttnn.synchronize_device(st.mesh_device)
                    self.stage_s[s].append(time.perf_counter() - t0)
                if s < n - 1:
                    t0 = time.perf_counter()
                    x, pre = self._carry(s, x, pre, state, states[s + 1])
                    if PREFILL_STEP_LOG:
                        logger.info(
                            f"PP4 prefill step: chunk at {host.start} boundary {s}->{s + 1} carried; synchronizing"
                        )
                        ttnn.synchronize_device(self.stages[s + 1].mesh_device)
                        logger.info(f"PP4 prefill step: chunk at {host.start} boundary {s}->{s + 1} done")
                    if timed:
                        ttnn.synchronize_device(self.stages[s + 1].mesh_device)
                        self.boundary_s[s].append(time.perf_counter() - t0)
                else:
                    scored_rows += self._head(st, x, pre, host.start, host.length, first_scored)
                    if host.start + host.length >= int(tokens.numel()):
                        final = {"x": x, "pre": pre}
            for state, (host, *_rest) in zip(states, inputs, strict=True):
                state.advance(host.length)
        last = self.stages[-1]
        if PREFILL_STEP_LOG:
            logger.info("PP4 prefill step: the head issued; synchronizing the last stage")
        ttnn.synchronize_device(last.mesh_device)
        if PREFILL_STEP_LOG:
            logger.info("PP4 prefill step: prefill done")
        self.last_states = states  # each stage's prefill state, for a decode pool's join
        return last._logits(scored_rows), final

    @staticmethod
    def _seed_dspark(st: PP4Stage, state: Any, taps: list, host: Any) -> None:
        """The stage holding the DSpark taps (``st.dspark``, a ``TtV41DSpark``; the literal cut's stage 3) seeds the
        drafter's window rings from this chunk as ``TtV41Transformer._chunk_forward`` does on one mesh:
        the state's ``dspark_rings`` (made on the first chunk) take the chunk's last
        ``min(length, 128)`` positions' ``main_kv``."""
        assert len(taps) == len(C.DSPARK_TARGET_LAYER_IDS), f"stage {st.layers}: taps {len(taps)}"
        if getattr(state, "dspark_rings", None) is None:
            state.dspark_rings = st.dspark.new_rings()
        st.dspark.seed(taps, host.start, host.length, state.dspark_rings, st.dspark.seed_rope(host.start, host.length))

    def _prefill_ticks(self, gens: list, states: list, tokens: torch.Tensor, first_scored: int, timed: bool):
        """The microbatch schedule of ``prefill`` (the module docstring): chunk ``k - s`` on stage ``s`` at tick
        ``k``, every busy stage issued before any is awaited, then the carries in reverse order. -> (the scored rows,
        the final x / pre)."""
        n = len(self.stages)
        assert all(st.dspark is None for st in self.stages), "the DSpark seeding runs in the serial prefill only"
        chunks = -(-int(tokens.numel()) // self.stages[0].chunk)
        hosts: list = [None] * n
        outs: list = [None] * n  # (x, pre) each busy stage produced this tick
        recv: list = [None] * n  # (x, pre) the carry into stage s landed, for its next chunk
        scored_rows: list = []
        final: dict = {}
        self.tick_records = []
        for k in range(chunks + n - 1):
            k0 = time.perf_counter()
            busy = [s for s in range(n) if 0 <= k - s < chunks]
            issue, staging, done = [None] * n, [None] * n, [None] * n
            for s in busy:
                st, state = self.stages[s], states[s]
                i0 = time.perf_counter()
                host, ids, engram, staged = next(gens[s])  # the host staging, then a sync of this (idle) stage
                hosts[s] = host
                if s == 0:
                    x = mhc_expand(ttnn.typecast(st.embedding(ids), ttnn.float32), C.HC_MULT)
                    pre = st.pre_mix
                else:
                    (x, pre), recv[s] = recv[s], None
                for layer, block in zip(st.layers, st.blocks, strict=True):
                    if layer in st.engram:
                        x = st.engram[layer](x, engram[layer])
                    x, pre = block(x, pre, state, host.length)
                if s == n - 1:
                    scored_rows += self._head(st, x, pre, host.start, host.length, first_scored)
                    if host.start + host.length >= int(tokens.numel()):
                        final = {"x": x, "pre": pre}
                outs[s] = (x, pre)
                issue[s] = round(time.perf_counter() - i0, 4)
                staging[s] = round(staged, 4)
            for s in busy:
                ttnn.synchronize_device(self.stages[s].mesh_device)
                done[s] = round(time.perf_counter() - k0, 4)
            if n - 1 in busy:
                states[n - 1].advance(hosts[n - 1].length)
            carry = [None] * (n - 1)
            for b in reversed(range(n - 1)):  # each stage sends, then advances, then receives
                if b in busy:
                    c0 = time.perf_counter()
                    x, pre = outs[b]
                    recv[b + 1] = self._carry(b, x, pre, states[b], states[b + 1])
                    if timed:
                        ttnn.synchronize_device(self.stages[b + 1].mesh_device)
                    carry[b] = round(time.perf_counter() - c0, 4)
                    states[b].advance(hosts[b].length)
            outs = [None] * n
            rec = {
                "k": k,
                "chunks": [k - s if s in busy else None for s in range(n)],
                "issue_s": issue,
                "staging_s": staging,
                "done_s": done,
                "carry_s": carry,
                "tick_s": round(time.perf_counter() - k0, 4),
            }
            self.tick_records.append(rec)
            logger.info(f"pp4 prefill tick {k}: {rec}")
        for s, gen in enumerate(gens):  # every stage consumed exactly ``chunks`` chunks
            assert next(gen, None) is None, f"stage {s}: chunks left after {chunks}"
        return scored_rows, final

    def _carry(self, b: int, x: Any, pre: Any, state: Any, nxt: Any) -> tuple[Any, Any]:
        """Boundary b -> b+1: the stream, the pre-mix and the crossings, into the next stage."""
        bd, plan = self.boundaries[b], self.plan[b]
        if self.crossing == "whole":
            assert not _bfp8_state(state), "bfp8 prefill states cross in the delta form"
            for source in plan["kv"]:
                ttnn.copy(bd.carry(f"kv{source}", state.kv[source], "replicated"), nxt.kv[source])
            for source in plan["index_k"]:
                ttnn.copy(bd.carry(f"index_k{source}", state.index_k[source], "replicated"), nxt.index_k[source])
        elif self.delta_cols[b]:
            self._carry_delta(b, state, nxt)
        if CHECK_CROSSING and plan["kv"]:
            self._check_replica(b, state, nxt)
        if self.sel_cols[b]:
            self._carry_selection(b, state, nxt)
        elif plan["topk"] is not None:
            # a short prompt's source has fewer visible rows than INDEX_TOPK and publishes a narrower top-k: it is
            # written into the pair's fixed-width buffer, carried, and sliced back to its own width (copies: exact)
            topk = state.selection["topk"]
            rows, width = int(topk.shape[-2]), int(topk.shape[-1])
            assert width <= C.INDEX_TOPK, width
            if width < C.INDEX_TOPK:
                if b not in self._topk_wide:
                    raise AssertionError("the fixed-width top-k buffer is allocated at construction")
                wide = self._topk_wide[b]
                ttnn.experimental.slice_write(topk, wide, [0, 0, 0, 0], [1, 1, rows, width], [1, 1, 1, 1])
                got = bd.carry("topk", wide, "sharded")
                nxt.selection["topk"] = ttnn.slice(got, [0, 0, 0, 0], [1, 1, rows, width])
            else:
                nxt.selection["topk"] = ttnn.clone(bd.carry("topk", topk, "sharded"))
        candidates = state.selection.get("candidates")
        if plan["candidates_possible"] and not plan["candidates"] and candidates is not None:
            # a next stage with candidate index sources that runs the candidate source itself: nothing crosses
            assert candidates.ids is None, f"boundary {b}->{b + 1}: a candidate list the plan does not carry"
            nxt.selection["candidates"] = candidates
        rows, width = int(x.shape[-2]), int(x.shape[-1])
        padded = ttnn.pad(pre, [(0, 0), (0, 0), (0, 0), (0, ttnn.TILE_SIZE - C.HC_MULT)], 0.0)
        xp = ttnn.concat([x, padded], dim=3)
        got = bd.carry("xp", xp, "sharded")
        x_next = ttnn.slice(got, [0, 0, 0, 0], [1, 1, rows, width])
        pre_next = ttnn.slice(got, [0, 0, 0, width], [1, 1, rows, width + C.HC_MULT])
        ttnn.deallocate(padded)
        ttnn.deallocate(xp)
        return x_next, pre_next

    @staticmethod
    def _delta_rows(state: Any, source: int) -> tuple[int, int]:
        """(first, count) of the compressed rows of ``source`` a chunk starting at ``state.start`` may write: the
        chunk's own window of them, ``chunk / ratio`` rows from ``start / ratio`` (V41CacheGeometry.new_compressed_rows
        writes a subset of it: the complete groups of the chunk's valid length)."""
        r, g = C.compress_ratio(source), state.geometry
        assert r >= 1 and state.start % r == 0, (source, r, state.start)
        first = state.start // r
        return first, min(g.chunk // r, g.compressed_rows(r) - first)

    def _carry_delta(self, b: int, state: Any, nxt: Any) -> None:
        """The delta form's prefill crossing: each crossing source's rows of this chunk's window (``_delta_rows``),
        KV and index keys, sliced from the sender's state into the fixed sender buffer at their columns, carried once
        in the ``delta`` pair, and written into the consuming stage's replica at the same rows (copies: exact)."""
        bd, plan, cols, env = self.boundaries[b], self.plan[b], self.delta_cols[b], self._delta_env[b]
        assert nxt.start == state.start, (b, nxt.start, state.start)  # the stages advance in lockstep
        if _bfp8_state(state):
            return self._carry_delta_bfp8(b, state, nxt)
        landing = []
        for source in plan["kv"]:
            first, n = self._delta_rows(state, source)
            items = [
                (
                    f"kv{source}",
                    state.kv[source],
                    nxt.kv[source],
                    state.geometry.kv_row_of_compressed(first),
                    nxt.geometry.kv_row_of_compressed(first),
                )
            ]
            if source in plan["index_k"]:
                items.append((f"index_k{source}", state.index_k[source], nxt.index_k[source], first, first))
            for name, src, dst, so, do in items:
                a, w = cols[name]
                assert int(src.shape[-1]) == w == int(dst.shape[-1]), (name, tuple(src.shape), tuple(dst.shape), w)
                assert n <= int(env.shape[-2]), (name, n, tuple(env.shape))
                rows = ttnn.slice(src, [0, 0, so, 0], [1, 1, so + n, w])
                ttnn.experimental.slice_write(rows, env, [0, 0, 0, a], [1, 1, n, a + w], [1, 1, 1, 1])
                _free_slice(rows, src)
                landing.append((dst, do, n, a, w))
        got = bd.carry("delta", env, "replicated")
        for dst, do, n, a, w in landing:
            rows = ttnn.slice(got, [0, 0, 0, a], [1, 1, n, a + w])
            ttnn.experimental.slice_write(rows, dst, [0, 0, do, 0], [1, 1, do + n, w], [1, 1, 1, 1])
            _free_slice(rows, got)

    def _carry_delta_bfp8(self, b: int, state: Any, nxt: Any) -> None:
        """``_carry_delta`` for bfp8 states: the same rows and columns, read from the sender's
        bfp8 tensors as logical bf16 rows (``V41PrefillState.kv_rows_logical`` / ``index_k_rows``, exact), carried in
        the bf16 ``delta`` pair, and written into the consuming stage's bfp8 replica (``write_kv_rows_logical`` /
        ``write_index_k_rows``, encoded: the same bytes as the sender's)."""
        bd, plan, cols, env = self.boundaries[b], self.plan[b], self.delta_cols[b], self._delta_env[b]
        landing = []
        for source in plan["kv"]:
            first, n = self._delta_rows(state, source)
            assert n <= int(env.shape[-2]), (source, n, tuple(env.shape))
            items = [
                ("kv", f"kv{source}", state.kv_rows_logical(source, state.geometry.kv_row_of_compressed(first), n))
            ]
            if source in plan["index_k"]:
                items.append(("index_k", f"index_k{source}", state.index_k_rows(source, first, n)))
            for kind, name, rows in items:
                a, w = cols[name]
                assert int(rows.shape[-1]) == w, (name, tuple(rows.shape), w)
                ttnn.experimental.slice_write(rows, env, [0, 0, 0, a], [1, 1, n, a + w], [1, 1, 1, 1])
                ttnn.deallocate(rows)
                landing.append((kind, source, first, n, a, w))
        got = bd.carry("delta", env, "replicated")
        for kind, source, first, n, a, w in landing:
            rows = ttnn.slice(got, [0, 0, 0, a], [1, 1, n, a + w])
            if kind == "kv":
                nxt.write_kv_rows_logical(source, rows, nxt.geometry.kv_row_of_compressed(first))
            else:
                nxt.write_index_k_rows(source, rows, first)
            _free_slice(rows, got)

    def _check_replica(self, b: int, state: Any, nxt: Any) -> None:
        """V41_PP4_CHECK_CROSSING, prefill: after the carry, the consuming stage's replica of every crossing source
        against the sender's state, every chip, bit for bit, over every compressed row up to the end of this chunk's
        window (KV and index keys). The window region is each consumer layer's own scratch and is not compared."""
        rec = {"boundary": b, "phase": "prefill-replica", "crossing": self.crossing, "start": int(state.start)}
        plan = self.plan[b]
        if _bfp8_state(state):
            # bfp8 states: both sides' logical rows, every chip, bit for bit
            for source in plan["kv"]:
                first, n = self._delta_rows(state, source)
                end = first + n
                pairs = [
                    (
                        f"kv{source}",
                        state.kv_rows_logical(source, state.geometry.kv_row_of_compressed(0), end),
                        nxt.kv_rows_logical(source, nxt.geometry.kv_row_of_compressed(0), end),
                    )
                ]
                if source in plan["index_k"]:
                    pairs.append(
                        (f"index_k{source}", state.index_k_rows(source, 0, end), nxt.index_k_rows(source, 0, end))
                    )
                for name, sa, sz in pairs:
                    equal, chips = True, 0
                    for da, dz in zip(ttnn.get_device_tensors(sa), ttnn.get_device_tensors(sz), strict=True):
                        equal &= bool(torch.equal(_bits(ttnn.to_torch(da)), _bits(ttnn.to_torch(dz))))
                        chips += 1
                    ttnn.deallocate(sa)
                    ttnn.deallocate(sz)
                    rec[name] = {"rows": end, "window": [first, end], "chips": chips, "equal": equal, "bfp8": True}
            self.crossing_checks.append(rec)
            logger.info(f"crossing check: {rec}")
            assert all(v["equal"] for v in rec.values() if isinstance(v, dict)), rec
            return
        for source in plan["kv"]:
            first, n = self._delta_rows(state, source)
            end = first + n
            items = [
                (
                    f"kv{source}",
                    state.kv[source],
                    nxt.kv[source],
                    state.geometry.kv_row_of_compressed(0),
                    nxt.geometry.kv_row_of_compressed(0),
                )
            ]
            if source in plan["index_k"]:
                items.append((f"index_k{source}", state.index_k[source], nxt.index_k[source], 0, 0))
            for name, a, z, oa, oz in items:
                w = int(a.shape[-1])
                sa = ttnn.slice(a, [0, 0, oa, 0], [1, 1, oa + end, w])
                sz = ttnn.slice(z, [0, 0, oz, 0], [1, 1, oz + end, w])
                equal, chips, nonzero = True, 0, 0
                for da, dz in zip(ttnn.get_device_tensors(sa), ttnn.get_device_tensors(sz), strict=True):
                    ha, hz = _bits(ttnn.to_torch(da)), _bits(ttnn.to_torch(dz))
                    equal &= bool(torch.equal(ha, hz))
                    if chips == 0:  # the chunk's window on the first chip: rows the sender holds non-zero
                        nonzero = int(ha[0, 0, first:end].ne(0).any(-1).sum())
                    chips += 1
                _free_slice(sa, a)
                _free_slice(sz, z)
                rec[name] = {
                    "rows": end,
                    "window": [first, end],
                    "window_rows_nonzero": nonzero,
                    "chips": chips,
                    "equal": equal,
                }
        self.crossing_checks.append(rec)
        logger.info(f"crossing check: {rec}")
        assert all(v["equal"] for v in rec.values() if isinstance(v, dict)), rec

    def _carry_selection(self, b: int, state: Any, nxt: Any) -> None:
        """The selection pair of a boundary that carries the candidate list: the top-k (narrower ones padded into
        their columns, as the ``topk`` pair does) and, when the candidate source published one this chunk, the list
        ``ids``, written into the fixed sender buffer at their columns, carried, and sliced back (copies: exact). A
        chunk whose every visible block is a candidate publishes ``CandidateBlocks(None)``, which crosses as the
        object it is; the pair then carries the top-k and stale columns nobody reads."""
        bd, plan, cols, wide = self.boundaries[b], self.plan[b], self.sel_cols[b], self._sel_wide[b]
        rows = int(wide.shape[-2])
        sent = {}
        if plan["topk"] is not None:
            topk = state.selection["topk"]
            r, w = int(topk.shape[-2]), int(topk.shape[-1])
            a, e = cols["topk"]
            assert r == rows and w <= e - a, (tuple(topk.shape), tuple(wide.shape))
            ttnn.experimental.slice_write(topk, wide, [0, 0, 0, a], [1, 1, r, a + w], [1, 1, 1, 1])
            sent["topk"] = (topk, a, w)
        candidates = state.selection.get("candidates")
        live = candidates is not None and candidates.ids is not None
        if live:
            ids = candidates.ids
            a, e = cols["cand"]
            assert tuple(ids.shape) == (1, 1, rows, e - a), (tuple(ids.shape), rows, e - a)
            ttnn.experimental.slice_write(ids, wide, [0, 0, 0, a], [1, 1, rows, e], [1, 1, 1, 1])
            sent["cand"] = (ids, a, e - a)
        got = bd.carry("sel", wide, "sharded")
        recv = {name: ttnn.slice(got, [0, 0, 0, a], [1, 1, rows, a + w]) for name, (_, a, w) in sent.items()}
        if "topk" in recv:
            nxt.selection["topk"] = recv["topk"]
        if live:
            nxt.selection["candidates"] = CandidateBlocks(recv["cand"])
        elif candidates is not None:
            nxt.selection["candidates"] = candidates  # CandidateBlocks(None): no tensor to carry
        if CHECK_CROSSING:
            self._check(b, sent, recv, "prefill")

    def _check(self, b: int, sent: dict, recv: dict, phase: str) -> None:
        """V41_PP4_CHECK_CROSSING: what left stage b and what arrived on stage b+1, every chip, bit for bit."""
        rec = {"boundary": b, "phase": phase}
        for name, (t, _, _) in sent.items():
            a, z = chip_tensors(t), chip_tensors(recv[name])
            rec[name] = {"shape": list(a.shape), "equal": bool(torch.equal(_bits(a), _bits(z)))}
            if a.is_floating_point():  # a source's rows or index keys (decode): how many rows hold anything
                rec[name]["nonzero_rows"] = int(a.reshape(-1, a.shape[-1]).ne(0).any(-1).sum())
            else:
                rec[name].update({"sentinels": int(a.eq(0xFFFFFFFF).sum()), "distinct": int(a.unique().numel())})
        self.crossing_checks.append(rec)
        logger.info(f"crossing check: {rec}")
        assert all(v["equal"] for k, v in rec.items() if isinstance(v, dict)), rec

    def carry_decode(self, b: int, outb: dict, drain: bool = True) -> dict:
        """Boundary b -> b+1 of a decode step: ``outb`` (pp4_decode.StageDecoder's out-buffers: ``x``, ``pre``
        padded to a tile, ``rows<src>``, ``keys<src>``, ``topk``, ``cand``) -> the same names on the next stage. The
        stream and pre-mix cross in their own pair. The delta form: every source's rows and keys at their columns of
        the ``ddelta`` envelope (32 rows), carried once; the whole form: each written into the head of its prefill
        pair's whole-state envelope and carried. The top-k and the list ride the selection pair as before. Sliced back
        either way (copies: exact). ``drain``: Boundary.carry_start's (False: every op of the carry enqueued, nothing
        awaited by the host)."""
        steps = self._carry_decode_steps(b, outb, drain)
        for _ in steps:
            pass
        return self._carried

    def carry_decode_together(self, items: list) -> list:
        """``carry_decode`` of several boundaries over disjoint stages (``items``: (b, outb) pairs), their pairs
        started together and finished together, one round a pair (V41_PP4_CARRY=paired in the microbatch decode).
        Each boundary's own pairs keep their order. -> each boundary's received tensors, in ``items``' order."""
        gens = [self._carry_decode_steps(b, outb) for b, outb in items]
        results: list = [None] * len(gens)
        live = list(range(len(gens)))
        while live:
            nxt = []
            for i in live:  # start every live boundary's next pair (or finish the boundary)
                try:
                    next(gens[i])
                    nxt.append(i)
                except StopIteration as stop:
                    results[i] = stop.value
            live = nxt
        return results

    def _carry_decode_steps(self, b: int, outb: dict, drain: bool = True):
        """``carry_decode`` as a generator: it yields once a pair, between ``carry_start`` and ``carry_finish``, so a
        caller may start another boundary's pair in between; its return value (and ``self._carried``) is the
        received tensors."""
        bd, env = self.boundaries[b], self.decode_envelopes[b]
        dcols = self.delta_cols[b] if getattr(self, "crossing", "whole") == "delta" else {}
        self.carry_parts, tp0 = {}, time.perf_counter()
        xp = ttnn.concat([outb["x"], outb["pre"]], dim=3)
        handle = bd.carry_start("dxp", xp, "sharded", drain=drain)
        yield
        got = bd.carry_finish(handle)
        ttnn.deallocate(xp)
        rows, width = int(outb["x"].shape[-2]), int(outb["x"].shape[-1])
        out = {
            "x": ttnn.slice(got, [0, 0, 0, 0], [1, 1, rows, width]),
            "pre": ttnn.slice(got, [0, 0, 0, width], [1, 1, rows, width + ttnn.TILE_SIZE]),
        }
        if CARRY_TIMING:
            self.carry_parts["dxp"], tp0 = round(1e3 * (time.perf_counter() - tp0), 3), time.perf_counter()
        cols = self.sel_cols[b]
        groups: dict[str, list] = {}  # envelope (its pair's name) -> the out-buffers it carries, at their columns
        for name, t in outb.items():
            if name in ("x", "pre"):
                continue
            # the prefill pair a source's crossing is named for: rows<src> -> kv<src>, keys<src> -> index_k<src>
            crossing = (
                "kv" + name[4:]
                if name.startswith("rows")
                else ("index_k" + name[4:] if name.startswith("keys") else None)
            )
            if name in cols:  # the top-k and the candidate list, in the selection pair
                key, (a, e) = "sel", cols[name]
                assert int(t.shape[-1]) == e - a, (name, tuple(t.shape), cols)
            elif crossing is not None and dcols:  # the delta form: the step's rows and keys, side by side
                key, (a, w) = "ddelta", dcols[crossing]
                assert int(t.shape[-1]) == w and t.dtype == env[key].dtype, (name, tuple(t.shape), t.dtype, dcols)
            else:
                key = "topk" if name == "topk" else crossing
                a = 0
            groups.setdefault(key, []).append((name, t, a))
        sent, recv = {}, {}
        for key, items in groups.items():
            buf = env[key]
            packed = key in ("sel", "ddelta")
            for name, t, a in items:
                r, w = int(t.shape[-2]), int(t.shape[-1])
                assert (packed or w == int(buf.shape[-1])) and r <= int(buf.shape[-2]), (name, t.shape, buf.shape)
                ttnn.experimental.slice_write(t, buf, [0, 0, 0, a], [1, 1, r, a + w], [1, 1, 1, 1])
            handle = bd.carry_start(key, buf, "sharded" if key in ("topk", "sel") else "replicated", drain=drain)
            yield
            got = bd.carry_finish(handle)
            for name, t, a in items:
                r, w = int(t.shape[-2]), int(t.shape[-1])
                out[name] = ttnn.slice(got, [0, 0, 0, a], [1, 1, r, a + w])
                sent[name], recv[name] = (t, a, w), out[name]  # every crossing is checked, in either form
            if CARRY_TIMING:
                self.carry_parts[f"{key}x{len(items)}"] = round(1e3 * (time.perf_counter() - tp0), 3)
                tp0 = time.perf_counter()
        if CHECK_CROSSING and sent:
            self._check(b, sent, recv, "decode")
        self._carried = out
        return out

    @staticmethod
    def _head(st: PP4Stage, x: Any, pre: Any, start: int, length: int, first_scored: int) -> list:
        """TtV41Transformer._chunk_forward's scoring, on the last stage."""
        if start + length <= first_scored:
            return []
        final = ttnn.typecast(st.blocks[-1].residual.final_collapse(x, pre), ttnn.bfloat16)
        rows = list(range(max(first_scored - start, 0), length))
        out = []
        while rows:
            logits, (sp_row, offset) = st.head(final, rows[0])
            first = rows[0] - offset
            tile = [r for r in rows if r < first + ttnn.TILE_SIZE]
            logits = st.head.scored_rows(logits, tile[0] - first, len(tile))
            out.append((logits, sp_row, tile[0], tile))
            rows = rows[len(tile) :]
        return out


def stream_to_host(t: Any, mesh: Any) -> torch.Tensor:
    """A stage's [1, 1, S/sp, W/tp] stream (or [1, 1, S/sp, hc] pre-mix: ``replicated_tp``) gathered to the host."""
    sp, tp = tuple(mesh.shape)
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(sp, tp), dims=(2, 3)))
