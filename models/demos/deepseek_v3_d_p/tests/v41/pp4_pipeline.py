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

Each carried quantity is its own D2D pair (a pair is one fixed spec), created before any traffic, except the
selection pair, which packs the top-k and the candidate list of a boundary that carries both. Untraced: the
host issues every stage in turn and the device overlaps what the queues allow. Correctness is judged against the
same layer schedule run unsplit on one stage's mesh (``prefill_reference``), bit for bit, and at full depth by
next-token accuracy on the real text.
"""

import os
import time
from typing import Any, Sequence

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tt.v41.indexer import CandidateBlocks
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    PP4Stage,
    external_sources,
    external_topk_source,
    stage_chunks,
)
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand

_WORKERS = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))
_FIFO = 16384
# V41_PP4_CHECK_CROSSING=1: after each carry of a selection, read what was sent and what arrived to the host and
# compare them bit for bit, chip by chip (a unit check of the crossing inside a real pipeline; costs host reads)
CHECK_CROSSING = os.environ.get("V41_PP4_CHECK_CROSSING", "0") == "1"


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
        sender, receiver = self._pair(name, t, kind)
        ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(sender, t)
        # Lease the links for exactly this transfer, with no collective of either stage in flight: the sending
        # service forwards only once the outbound op (queued behind the stage's layers) marks the data ready, and
        # the receiving stage is drained before its link is granted. Both leases are reclaimed before the host
        # issues anything else, so the next stage's collectives find the links free. Serial, and correct first.
        ttnn.synchronize_device(self.receiver)
        sender.release_fabric_links()
        receiver.release_fabric_links()
        got = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(receiver)[0]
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
        self._open_pairs()
        self.stage_s: list[list[float]] = [[] for _ in range(n)]  # per stage, per chunk: issue + device, synced
        self.boundary_s: list[list[float]] = [[] for _ in range(n - 1)]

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
            for source in plan["kv"]:
                t = probe.kv[source]
                bd.open(f"kv{source}", tuple(t.shape), t.dtype, t.layout, "replicated")
            for source in plan["index_k"]:
                t = probe.index_k[source]
                bd.open(f"index_k{source}", tuple(t.shape), t.dtype, t.layout, "replicated")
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
            # the decode step's own: the 32-row tile's stream and pre-mix; its crossings travel in the prefill pairs
            # of the same name, written into these sender-side envelopes (decode_envelopes, carry_decode)
            bd.open("dxp", (1, 1, ttnn.TILE_SIZE, width), ttnn.float32, ttnn.TILE_LAYOUT, "sharded")
            mesh = self.stages[b].mesh_device
            env = {}
            for source in plan["kv"]:
                t = probe.kv[source]
                env[f"kv{source}"] = ttnn.allocate_tensor_on_device(t.spec, mesh)
            for source in plan["index_k"]:
                t = probe.index_k[source]
                env[f"index_k{source}"] = ttnn.allocate_tensor_on_device(t.spec, mesh)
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
        self, tokens: torch.Tensor, scored: int = 1, timed: bool = False, states: list | None = None
    ) -> tuple[torch.Tensor, dict]:
        """tokens [S] -> (fp32 logits [scored, vocab] of the last ``scored`` positions, the final x / pre on host).

        ``timed``: synchronize each stage after its layers and each boundary after its carry, so the per-stage
        and per-boundary seconds are isolated -- a serial pipeline, the right instrument for cadence, not for
        overlap."""
        n = len(self.stages)
        gens = [stage_chunks(st, tokens, scored) for st in self.stages]
        if states is None:
            states = [st.new_state() for st in self.stages]
        else:  # a request pool's states (allocated before any capture), reset to what a fresh request starts from
            for st, state in zip(self.stages, states, strict=True):
                st.reset_state(state)
        first_scored = int(tokens.numel()) - scored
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
                for layer, block in zip(st.layers, st.blocks, strict=True):
                    if layer in st.engram:
                        x = st.engram[layer](x, engram[layer])
                    x, pre = block(x, pre, state, host.length)
                if timed:
                    ttnn.synchronize_device(st.mesh_device)
                    self.stage_s[s].append(time.perf_counter() - t0)
                if s < n - 1:
                    t0 = time.perf_counter()
                    x, pre = self._carry(s, x, pre, state, states[s + 1])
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
        ttnn.synchronize_device(last.mesh_device)
        self.last_states = states  # each stage's prefill state, for a decode pool's join
        return last._logits(scored_rows), final

    def _carry(self, b: int, x: Any, pre: Any, state: Any, nxt: Any) -> tuple[Any, Any]:
        """Boundary b -> b+1: the stream, the pre-mix and the crossings, into the next stage."""
        bd, plan = self.boundaries[b], self.plan[b]
        for source in plan["kv"]:
            ttnn.copy(bd.carry(f"kv{source}", state.kv[source], "replicated"), nxt.kv[source])
        for source in plan["index_k"]:
            ttnn.copy(bd.carry(f"index_k{source}", state.index_k[source], "replicated"), nxt.index_k[source])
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
            rec[name] = {
                "shape": list(a.shape),
                "equal": bool(torch.equal(a, z)),
                "sentinels": int(a.eq(0xFFFFFFFF).sum()),
                "distinct": int(a.unique().numel()),
            }
        self.crossing_checks.append(rec)
        logger.info(f"crossing check: {rec}")
        assert all(v["equal"] for k, v in rec.items() if isinstance(v, dict)), rec

    def carry_decode(self, b: int, outb: dict) -> dict:
        """Boundary b -> b+1 of a decode step: ``outb`` (pp4_decode.StageDecoder's out-buffers: ``x``, ``pre``
        padded to a tile, ``rows<src>``, ``keys<src>``, ``topk``) -> the same names on the next stage. The stream
        and pre-mix cross in their own pair; each crossing is written into the head of its prefill pair's envelope,
        carried, and sliced back (copies: exact)."""
        bd, env = self.boundaries[b], self.decode_envelopes[b]
        xp = ttnn.concat([outb["x"], outb["pre"]], dim=3)
        got = bd.carry("dxp", xp, "sharded")
        ttnn.deallocate(xp)
        rows, width = int(outb["x"].shape[-2]), int(outb["x"].shape[-1])
        out = {
            "x": ttnn.slice(got, [0, 0, 0, 0], [1, 1, rows, width]),
            "pre": ttnn.slice(got, [0, 0, 0, width], [1, 1, rows, width + ttnn.TILE_SIZE]),
        }
        cols = self.sel_cols[b]
        groups: dict[str, list] = {}  # envelope (its pair's name) -> the out-buffers it carries, at their columns
        for name, t in outb.items():
            if name in ("x", "pre"):
                continue
            if name in cols:  # the top-k and the candidate list, in the selection pair
                key, (a, e) = "sel", cols[name]
                assert int(t.shape[-1]) == e - a, (name, tuple(t.shape), cols)
            else:
                key = "topk" if name == "topk" else ("kv" + name[4:] if name.startswith("rows") else "index_k" + name[4:])
                a = 0
            groups.setdefault(key, []).append((name, t, a))
        sent, recv = {}, {}
        for key, items in groups.items():
            buf = env[key]
            for name, t, a in items:
                r, w = int(t.shape[-2]), int(t.shape[-1])
                assert (key == "sel" or w == int(buf.shape[-1])) and r <= int(buf.shape[-2]), (name, t.shape, buf.shape)
                ttnn.experimental.slice_write(t, buf, [0, 0, 0, a], [1, 1, r, a + w], [1, 1, 1, 1])
            got = bd.carry(key, buf, "sharded" if key in ("topk", "sel") else "replicated")
            for name, t, a in items:
                r, w = int(t.shape[-2]), int(t.shape[-1])
                out[name] = ttnn.slice(got, [0, 0, 0, a], [1, 1, r, a + w])
                if key == "sel":
                    sent[name], recv[name] = (t, a, w), out[name]
        if CHECK_CROSSING and sent:
            self._check(b, sent, recv, "decode")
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
