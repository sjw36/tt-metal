# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""PP=4 decode: one TtV41BatchDecoder per pipeline stage, the 32-row tile carried child to child each token.

Each stage's decoder is the inherited batch decoder over its
PP4Stage (only that stage's layers; tt/v41/pool.py keeps the external KV sources its layers read), with
``_forward`` changed at its two ends only: a stage past the first starts from its in-buffers (the stream and the
pre-mix the previous stage produced) instead of the embedding, and a stage before the last ends by copying its
stream, pre-mix and crossings into its out-buffers instead of projecting the head. Every in- and out-buffer is
allocated at construction, before any capture, so a stage's step can be traced and replayed (the validate
skill's trace rules); the copies into the in-buffers run between replays.

What crosses a boundary b -> b+1 each token, read from the implementation as the prefill pipeline reads it
(pp4_pipeline.stage_plan):

* ``x`` [1, 1, 32, hc*hidden/tp] fp32 and ``pre`` [1, 1, 32, hc] fp32 (crossing padded to a tile);
* for every KV source the next stage reads but does not hold: the compressed row the source wrote this step,
  ``[1, 1, 32, W]`` row-major (one row a slot of the rank, the sentinel index where no group completed), and its
  index keys ``[1, 1, 32, index_head_dim]`` when an index source of the next stage scores that source. The next
  stage writes them into its own pool with its own slot geometry and the step's own write indices (the pools'
  slot layouts differ, so the rows are re-scattered, never copied);
* the top-k the stage's last index source published, ``[1, 1, 32, INDEX_TOPK]`` uint32, when the next stage's
  leading consumers reuse it;
* the candidate list the candidate source published for each user, across every boundary the plan's
  ``candidates`` names (literal: 2 -> 3, read by L32 and L36). A pool whose candidate source holds more than
  CANDIDATE_TOPK_BLOCKS blocks a slot (16,384 rows, so every pool past ~16K tokens a slot, whatever the prompt)
  publishes a real list at every step: user ``u``'s ``[1, 1, 1, CANDIDATE_TOPK_BLOCKS]`` uint32 ids (the source's
  own row of its tile when it scores the whole tile) are written into row ``u`` of the out-buffer ``cand``
  ``[1, 1, 32, CANDIDATE_TOPK_BLOCKS]`` inside the step, the buffer crosses in the boundary's selection pair beside
  the top-k (pp4_pipeline.carry_decode), and the next stage's step reads user ``u``'s list as row ``u`` of its
  in-buffer, so a traced step carries it with no host work. A smaller pool publishes ``CandidateBlocks(None)``
  (every block a candidate), which holds no tensor and is handed over as the object (``candidates_in``).

Every stage is stepped with the same slots and tokens, so positions, ring slots and write indices stay in lockstep.

**The four-microbatch schedule** (``V41_PP4_SCHEDULE=microbatch`` in test_v41_pp4_decode.py;
see there): a stage holds one StageDecoder a microbatch, each with its own pool, buffers
and capture, and ``moes`` (one dict a stage) shares the stage's decode MoEs between them: they never run at once on
one stage, so one set of gate and shared-expert weights serves all four. A replayed step can be split so the host
issues every stage before it waits for any: ``prepare`` (the host inputs, staged on this stage's command queue behind
whatever it runs), ``launch`` (the replay, not awaited) and, once the caller has synchronized the stage, ``finish``
(the logits read on the last stage, the slots advanced). Together they are ``decode()``'s replay path without its two
synchronizations, which the stage's one command queue makes unnecessary for ordering.

``V41_PP4_SEL_DUMP``: every index source of the
stage copies its step's top-k ``[1, 1, 32, INDEX_TOPK]`` and the candidate source its users' published lists (row
``u`` of ``[1, 1, 32, CANDIDATE_TOPK_BLOCKS]``) into out-buffers allocated before any capture, inside the step, so a
traced step exports its selections with no host work; the test reads them back between steps (``selections``) to
compare two runs' selections layer by layer.
"""

import os
import time
from typing import Any

import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand
from models.demos.deepseek_v3_d_p.tt.v41 import batch_decode as bd
from models.demos.deepseek_v3_d_p.tt.v41 import spec_verify as sv
from models.demos.deepseek_v3_d_p.tt.v41.batch_decode import TtV41BatchDecoder
from models.demos.deepseek_v3_d_p.tt.v41.decode import ROWS
from models.demos.deepseek_v3_d_p.tt.v41.indexer import CandidateBlocks
from models.demos.deepseek_v3_d_p.tt.v41 import indexer_kernels as _ik  # V41_IXL
from models.demos.deepseek_v3_d_p.tt.v41 import engram_kernels as _egf  # V41_ENGRAM_FUSE
from models.demos.deepseek_v3_d_p.tt.v41.pool import from_bfp8_rows, is_bfp8_rows, to_bfp8_rows

# the source rows a step writes, copied out for the next stage: id(pool.kv[src]) -> (decoder, comp key, buffer)
_EXPORT_ROWS: dict[int, tuple[Any, str, Any]] = {}
_scatter = bd.scatter_rows


def _scatter_exporting(src, dst, idx, *args, **kwargs):  # ``rows`` is scatter_rows' own keyword: not a name here
    hit = _EXPORT_ROWS.get(id(dst))
    step_idx = kwargs.get("export_idx")  # V41_POOL_SPLIT=kv writes through the column's own index
    if step_idx is None:
        step_idx = idx
    if hit is not None and hit[0].stepping and step_idx is hit[0].inputs.get(hit[1]):
        if is_bfp8_rows(src):
            # a BFP8_ROWS pool's rows cross as bf16 logical rows (exact), in the bf16 envelopes, and are encoded
            # again on the next stage
            rows = from_bfp8_rows(src)
            ttnn.copy(rows, hit[2])
            ttnn.deallocate(rows)
        else:
            ttnn.copy(src, hit[2])
    return _scatter(src, dst, idx, *args, **kwargs)


bd.scatter_rows = _scatter_exporting  # batch_decode's module-level name; a pass-through for every other write
# the verify decoder imports scatter_rows itself (tests/v41/pp4_spec.py): the same wrapper there, so
# a verify stage's crossing rows are exported too (keyed on its own index name, ``_export_key``)
sv.scatter_rows = _scatter_exporting

# V41_PP4_READ: ``logits`` (default) reads the last stage's fp32 logits of
# every slot to the host; ``argmax`` reads each slot's argmax only, taken on the device (``_logits_to_host``)
READ = os.environ.get("V41_PP4_READ", "logits")
assert READ in ("logits", "argmax"), f"V41_PP4_READ must be logits or argmax, not {READ!r}"
# V41_PP4_READ_AT: when a split replayed step (``prepare`` / ``launch`` / ``finish``) issues the
# last stage's read. ``finish`` (default): in ``finish``, after the caller synchronized the stage, as before. ``launch``:
# in ``launch``, right behind the replay on the stage's command queue: the device argmax (V41_PP4_READ=argmax), a
# non-blocking read of chip 0's ids or logits and an event; ``finish`` then waits on that event only, so the read is
# not issued after the stage drained and is not queued behind what the caller enqueues on the stage after the step.
# The same ops on the same data either way; ``decode()`` (the serial schedule) is unchanged.
READ_AT = os.environ.get("V41_PP4_READ_AT", "finish")
# V41_PP4_LAUNCH=tick (default) | ahead: with ``ahead`` the queued tick
# launches stages 1 to 3 of the next tick as soon as this tick's read is in, before stage 0's inputs are staged (and,
# served, before vLLM's work between calls); stage 0 is launched at its tick as before. Each stage's command queue
# receives the same commands in the same order as with ``tick`` (its step, its carries, the next inputs' writes, its
# next step): only the host's moment of enqueueing a step moves, earlier, so the device never waits on stage 0's
# staging for stages 1 to 3.
LAUNCH = os.environ.get("V41_PP4_LAUNCH", "tick")
assert LAUNCH in ("tick", "ahead"), f"V41_PP4_LAUNCH must be tick or ahead, not {LAUNCH!r}"
assert READ_AT in ("finish", "launch"), f"V41_PP4_READ_AT must be finish or launch, not {READ_AT!r}"
# V41_PP4_CARRY=fabric: every decode carry b -> b+1 is written by stage b's step over the fabric
# straight into the same group's in-buffers on stage b+1 (tt/v41/sk_carry.py, ``link_fabric``): the send is the step's
# last program, the receiver's wait its first and the credit back after its layers, so a captured step carries its
# own crossings and the host issues nothing for them (no socket pair, no copy). The harness's ``turn`` / ``paired``
# (its own reading of the variable) are the socket carries. V41_PP4_CARRY_CORES: the sender's cores (and fabric
# links) a chip, default 2.
CARRY = os.environ.get("V41_PP4_CARRY", "turn")
FABRIC = CARRY == "fabric"
CARRY_CORES = int(os.environ.get("V41_PP4_CARRY_CORES", "2"))
# V41_PP4_STAGE_MASKS: ``read`` builds a
# stage step's per-ratio index masks lazily, the first time an index source reads one (``bd._LazyMasks``); ``all``
# (the default) builds every ratio's mask the stage's pool holds, as before. The declared V41_DECODE_STAGE_MASKS=read
# is read by ``DecodeStep._forward`` only, never by this stage decoder's ``_forward``.
STAGE_MASKS = os.environ.get("V41_PP4_STAGE_MASKS", "all")
# count each layer's device operations and programs on a decoder's first step
SK_COUNT = os.environ.get("V41_SK_COUNT", "0") in ("1", "2")
SK_COUNT_ORDER = os.environ.get("V41_SK_COUNT", "0") == "2"  # the ordered list as well
_SK_CALLERS: list = []


def _sk_caller() -> str:
    import sys

    f = sys._getframe(2)
    while f is not None:
        name = f.f_code.co_filename
        if "deepseek_v3_d_p" in name and not name.endswith("sk_check.py"):
            owner = f.f_locals.get("self")
            cls = f"{type(owner).__name__}." if owner is not None else ""
            return f"{os.path.basename(name)}:{cls}{f.f_code.co_name}"
        f = f.f_back
    return "?"


def _sk_count_begin():
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    if SK_COUNT_ORDER and not hasattr(ttnn, "_sk_generic_op"):
        ttnn._sk_generic_op = ttnn.generic_op

        def counted(*a, **k):
            _SK_CALLERS.append(_sk_caller())
            return ttnn._sk_generic_op(*a, **k)

        ttnn.generic_op = counted
    _SK_CALLERS.clear()


def _sk_count_line(stage, layer, graph) -> str:
    import collections
    import json

    ops = collections.Counter()
    programs = 0
    for node in graph:
        kind = node.get("node_type")
        if kind == "function_start":
            name = str(node.get("params", {}).get("name", ""))
            if name.endswith("Operation"):
                ops[name.split("::")[-1]] += 1
        elif kind == "circular_buffer_deallocate_all":
            programs += 1
    if SK_COUNT_ORDER:
        seq, k = [], 0
        for node in graph:
            if node.get("node_type") == "function_start":
                name = str(node.get("params", {}).get("name", "")).split("::")[-1]
                if name.endswith("Operation"):
                    name = name.replace("DeviceOperation", "").replace("Operation", "")
                    if name == "GenericOp":
                        name += "@" + (_SK_CALLERS[k] if k < len(_SK_CALLERS) else "?")
                        k += 1
                    seq.append(name)
        order = " order " + json.dumps(seq)
    else:
        order = ""
    return (
        f"V41_SK_COUNT stage {stage} layer {layer}: device operations {sum(ops.values())} programs {programs} "
        f"{json.dumps(dict(sorted(ops.items())))}{order}"
    )
assert STAGE_MASKS in ("all", "read"), f"V41_PP4_STAGE_MASKS must be all or read, not {STAGE_MASKS!r}"


def link_fabric(parent, meshes, groups: list) -> list:
    """V41_PP4_CARRY=fabric: a FabricCarry (tt/v41/sk_carry.py) for every boundary of every group, ``groups[m][s]``
    group m's StageDecoder on stage s, made before any of their steps (the global semaphores before any capture)
    -> the carries. Each group's stage b sends its out-buffers into the same group's stage b + 1 in-buffers."""
    from loguru import logger

    from models.demos.deepseek_v3_d_p.tt.v41.sk_carry import FabricCarry

    assert FABRIC, "link_fabric: V41_PP4_CARRY is not fabric"
    carries = []
    for g in groups:
        for b in range(len(g) - 1):
            assert g[b].fabric_out is None and g[b + 1].fabric_in is None, "link_fabric: linked twice"
            fc = FabricCarry(parent, meshes, b, g[b].outb, g[b + 1].inb, ncores=CARRY_CORES)
            g[b].fabric_out, g[b + 1].fabric_in = fc, fc
            carries.append(fc)
    logger.info(
        f"V41_PP4_CARRY=fabric: {len(carries)} carries ({len(groups)} groups); "
        + "; ".join(fc.describe() for fc in carries[: len(groups[0]) - 1])
    )
    return carries


def fabric_status(carries: list) -> dict:
    """Every FabricCarry's status words -> {"ok": bool, "bad": [(group-major index, status)]}."""
    bad = []
    for i, fc in enumerate(carries):
        st = fc.check()
        if not st["ok"]:
            bad.append((i, st))
    return {"ok": not bad, "carries": len(carries), "bad": bad}


def _empty(candidates) -> bool:
    if candidates is None:
        return True
    if isinstance(candidates, dict):
        return all(c is None or c.ids is None for c in candidates.values())
    return candidates.ids is None


def _alloc(mesh, shape, dtype, layout):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)


class StageDecoder(TtV41BatchDecoder):
    """The batch decoder of one pipeline stage. ``plan_in`` / ``plan_out``: the boundary plans (stage_plan entries)
    of the boundary into and out of this stage, or None at the ends. ``sample_on_device`` (keyword, default False):
    the last stage's step ends in the device sampler (``DeviceSampler``: every slot's argmax with no sampling
    parameters) and ``decode`` returns token ids, as the verify decoder's rows do.

    The device sampler:
    a last stage with ``sample_on_device`` holds two variants of its step, chosen by the step's mode: ``sampled``
    (a step given ``sampling``: it ends in the sampler, ``decode`` / ``finish`` return ids) and ``full`` (a step
    without: it ends in the logits gather, as a stage without the sampler, for the plugin's host fallback). Each is
    captured after its own eager steps; ``prepare`` / ``launch`` / ``finish`` replay the prepared step's variant,
    and with ``V41_PP4_READ_AT=launch`` the sampler's gathered tile is read with the launch exactly as the logits
    are, the host draw (``DeviceSampler.read_host``) made in ``finish``."""

    def __init__(
        self,
        model,
        root,
        users_per_rank: int,
        plan_in: dict | None,
        plan_out: dict | None,
        moes: dict | None = None,
        **kw,
    ):
        # ``moes``: the stage's shared decode MoEs (layer -> TtV41Moe), filled by the first decoder built with it; set
        # before the base class builds them (``_decode_moe``)
        self._shared_moes = moes
        self.prepared = None  # the tokens of a step ``prepare`` staged and ``finish`` has not yet closed
        self._pending = None  # V41_PP4_READ_AT=launch: (device ids or None, the read's host tensor, its event)
        self.step_sampled = False  # sample_on_device: the step's mode (given sampling: the sampler's variant)
        self.prepared_variant = None
        self.sel_idx: dict = {}  # V41_SKM_SEL / _SERVED: variant -> the capture's index in the routers' sel_kept
        kw.setdefault("sample_on_device", False)
        super().__init__(model, root, users_per_rank=users_per_rank, **kw)
        mesh, tp = self.mesh_device, tuple(self.mesh_device.shape)[1]
        # not self.last: the batch decoder's own step record
        self.is_first, self.is_last = model.embedding is not None, model.head is not None
        self.plan_in, self.plan_out = plan_in, plan_out
        self.stepping = False
        self.candidates_out = None
        # V41_PP4_CARRY=fabric: the FabricCarry into this stage's in-buffers and out of its out-buffers (link_fabric)
        self.fabric_in = None
        self.fabric_out = None
        # whether this pool's candidate source publishes a real list at every step (its score is a slot's cap + 32
        # rows wide, TtV41BatchDecoder._index): decided by the pool, the same on every stage (one max_seq)
        src = C.CANDIDATE_SOURCE_LAYER
        self.cand_live = (
            src in self.pool.slots
            and (self.pool.slots[src].cap + 32) // C.CANDIDATE_BLOCK_SIZE > C.CANDIDATE_TOPK_BLOCKS
        )
        width = C.HC_MULT * C.EMB_SIZE // tp
        # the crossing rows' buffers: the pool's row format, except a BFP8_ROWS pool's rows cross as bf16 rows
        self.bfp8_rows = self.pool.kv_format.rows_per_row > 1
        kvw = C.HEAD_DIM if self.bfp8_rows else self.pool.kv_format.storage_width(self.pool.kv_geometry)
        kvd = ttnn.bfloat16 if self.bfp8_rows else self.pool.kv_format.storage_dtype
        rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT

        def buffers(plan):
            b = {
                "x": _alloc(mesh, (1, 1, ROWS, width), ttnn.float32, tile),
                "pre": _alloc(mesh, (1, 1, ROWS, ttnn.TILE_SIZE), ttnn.float32, tile),
            }
            for src in plan["kv"]:
                b[f"rows{src}"] = _alloc(mesh, (1, 1, ROWS, kvw), kvd, rm)
            for src in plan["index_k"]:
                b[f"keys{src}"] = _alloc(mesh, (1, 1, ROWS, C.INDEX_HEAD_DIM), ttnn.bfloat16, rm)
            if plan["topk"] is not None:
                b["topk"] = _alloc(mesh, (1, 1, ROWS, C.INDEX_TOPK), ttnn.uint32, rm)
            if plan["candidates"] and self.cand_live:
                b["cand"] = _alloc(mesh, (1, 1, ROWS, C.CANDIDATE_TOPK_BLOCKS), ttnn.uint32, rm)
            return b

        self.inb = buffers(plan_in) if plan_in is not None else {}
        self.outb = buffers(plan_out) if plan_out is not None else {}
        # what a stage before the last returns from its step: a tile per rank, so that a step reading ids
        # (``DeviceSampler.rows_to_host``) parses it; its values are never used
        self.dummy = _alloc(mesh, (1, 1, ROWS * self.sp, 32), ttnn.float32, tile)
        # V41_PP4_SEL_DUMP: the step's selections, layer by layer (the module docstring)
        self.sel_dump: dict[int, Any] = {}
        self.cand_dump = None
        if os.environ.get("V41_PP4_SEL_DUMP"):
            for layer in model.layers:
                if layer in C.INDEX_SOURCE_LAYERS:
                    self.sel_dump[layer] = _alloc(mesh, (1, 1, ROWS, C.INDEX_TOPK), ttnn.uint32, rm)
            if C.CANDIDATE_SOURCE_LAYER in model.layers:
                self.cand_dump = _alloc(mesh, (1, 1, ROWS, C.CANDIDATE_TOPK_BLOCKS), ttnn.uint32, rm)
            index = self._index

            def index_dumping(indexer, *a, **k):
                topk, published = index(indexer, *a, **k)
                if self.stepping and indexer.layer in self.sel_dump:
                    ttnn.copy(topk, self.sel_dump[indexer.layer])
                    if (
                        self.cand_dump is not None
                        and indexer.layer == C.CANDIDATE_SOURCE_LAYER
                        and not _empty(published)
                    ):
                        kb = C.CANDIDATE_TOPK_BLOCKS
                        for u in range(self.users):
                            ids = published[u].ids  # the tile's [1, 1, ROWS, kb] (row u the user's) or [1, 1, 1, kb]
                            row = ids if int(ids.shape[2]) == 1 else ttnn.slice(ids, [0, 0, u, 0], [1, 1, u + 1, kb])
                            ttnn.experimental.slice_write(
                                row, self.cand_dump, [0, 0, u, 0], [1, 1, u + 1, kb], [1, 1, 1, 1]
                            )
                return topk, published

            self._index = index_dumping

        if plan_out is not None:
            for src in plan_out["kv"]:
                _EXPORT_ROWS[id(self.pool.kv[src])] = (self, self._export_key(src), self.outb[f"rows{src}"])
            keys_out = set(plan_out["index_k"])
            write = self.pool.write_index_keys

            def write_exporting(source, keys, idx, *a, **k):
                if self.stepping and source in keys_out:
                    ttnn.copy(keys, self.outb[f"keys{source}"])
                return write(source, keys, idx, *a, **k)

            self.pool.write_index_keys = write_exporting

    def selections(self) -> dict:
        """The last step's exported selections (``V41_PP4_SEL_DUMP``) on the host: per index source ``[sp, users,
        INDEX_TOPK]`` and, for the candidate source, ``"cand"`` ``[sp, users, CANDIDATE_TOPK_BLOCKS]``, int64 uint32
        values (the sentinel 0xFFFFFFFF), chip ``(r, 0)`` of each mesh row (TP chips hold the same selection)."""
        from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import chip_tensors

        sp, tp = tuple(self.mesh_device.shape)
        out = {}
        named = dict(self.sel_dump)
        if self.cand_dump is not None:
            named["cand"] = self.cand_dump
        for name, buf in named.items():
            chips = chip_tensors(buf).reshape(sp, tp, ROWS, -1)
            out[name] = chips[:, 0, : self.users].clone()
        return out

    @staticmethod
    def _export_key(src: int) -> str:
        """The step input a source's compressed-row write is indexed by (the batched step's per-ratio index)."""
        return f"comp{C.compress_ratio(src)}"

    def _decode_moe(self, block, layer: int, root, dtype):
        """The base class's decode MoE, or the one the stage's first decoder built (``moes``): its padding is the
        slots' real rows, so only decoders with the same ``users_per_rank`` share."""
        shared = self._shared_moes
        if shared is None:
            return super()._decode_moe(block, layer, root, dtype)
        key = (layer, self.moe_real_rows())
        if key not in shared:
            shared[key] = super()._decode_moe(block, layer, root, dtype)
        return shared[key]

    # --- a replayed step, split (the microbatch schedule) ----------------------------------------------------------
    def prepare(self, tokens: dict, sampling: dict | None = None) -> None:
        """``decode()``'s host half for a replayed step: the step's host inputs, staged into the fixed buffers (copies
        enqueued on this stage's command queue, behind what it runs). No synchronization. ``sampling`` (a last stage
        with ``sample_on_device``): slot -> (k, p, temperature[, generator]); given, the step is the sampled
        variant's."""
        assert self.prepared is None, "prepare: the last prepared step has not been finished"
        self.step_sampled = bool(self.sample_on_device and sampling is not None)
        variant = self.variant(tokens)
        assert (
            self.trace and self.captures.get(variant) is not None
        ), f"prepare: only a captured step is split ({variant})"
        self.prepared_variant = variant
        for slot in tokens:
            assert self.slots[slot].position < self.pool.max_seq_len, f"slot {slot}: the pool is full"
        self.items = {}
        t0 = time.perf_counter()
        inputs = self._host_inputs(tokens, sampling if self.step_sampled else None)
        t1 = time.perf_counter()
        self._stage(inputs)
        t2 = time.perf_counter()
        self.prepared = dict(tokens)
        self.last = {"mode": "replay", "variant": variant, "inputs_s": round(t1 - t0, 4), "stage_s": round(t2 - t1, 4)}
        if self.input_timing:  # V41_DECODE_INPUT_TIMING=1: the per-item host times
            self.last["items"] = dict(self.items)

    def launch(self) -> None:
        """The captured step on the staged buffers, not awaited."""
        assert self.prepared is not None, "launch: nothing prepared"
        t0 = time.perf_counter()
        self.captures[self.prepared_variant].controller.replay(blocking=False)
        self.last["issue_s"] = round(time.perf_counter() - t0, 4)
        if READ_AT == "launch" and self.is_last:
            t0 = time.perf_counter()
            self._issue_read(self.captures[self.prepared_variant].logits)
            self.last["read_issue_s"] = round(time.perf_counter() - t0, 4)

    def _issue_read(self, logits) -> None:
        """V41_PP4_READ_AT=launch: the last stage's read enqueued behind the replay, not awaited: the device argmax
        (V41_PP4_READ=argmax) or the gathered logits (the same on every chip), chip 0's copy read to the host
        non-blocking, and an event recorded after it."""
        assert self._pending is None, "a read is already pending"
        # the sampled variant's output is the sampler's gathered tile: read as it is
        ids = ttnn.argmax(logits, dim=-1, keepdim=False) if READ == "argmax" and not self.step_sampled else None
        chip0 = ttnn.get_device_tensors(ids if ids is not None else logits)[0]
        host = ttnn.from_device(chip0, blocking=False)
        self._pending = (ids, chip0, host, ttnn.record_event(self.mesh_device))

    def _pending_to_host(self, tokens) -> dict:
        """The read ``_issue_read`` enqueued, once its event completed -> what ``_logits_to_host`` returns."""
        ids, chip0, host, event = self._pending
        self._pending = None
        ttnn.event_synchronize(event)
        if self.step_sampled:  # the sampler's tile: the host draw, slot -> id
            t0 = time.perf_counter()
            row = self.sampler.read_host(ttnn.to_torch(host))
            self.last["draw_s"] = round(time.perf_counter() - t0, 5)
            return {slot: int(row[slot // self.users, slot % self.users]) for slot in tokens}
        if ids is not None:
            row = ttnn.to_torch(host).reshape(-1).to(torch.int64)
            ttnn.deallocate(ids)
            return {slot: int(row[slot]) for slot in tokens}
        rows = ttnn.to_torch(host)[0, 0].float()
        return {slot: rows[slot] for slot in tokens}

    def finish(self) -> dict:
        """After the caller synchronized this stage (or, with V41_PP4_READ_AT=launch, without it): ``decode()``'s
        closing half -> its result (slot -> logits on the last stage, ``{}`` elsewhere); the slots' positions, Engram
        histories and the pool's step advance."""
        tokens, self.prepared = self.prepared, None
        assert tokens is not None, "finish: nothing launched"
        t0 = time.perf_counter()
        if self._pending is not None:
            out = self._pending_to_host(tokens)
        elif self.sample_on_device:
            # the device sampler's ids, or the
            # logits of a step without sampling
            out = self._tokens_to_host(self.captures[self.prepared_variant].logits, tokens) if self.is_last else {}
        else:
            out = self._logits_to_host(self.captures[self.prepared_variant].logits, tokens)
        self.last["read_s"] = round(time.perf_counter() - t0, 4)
        if self.model.engram and tokens:
            assert set(self.next_histories) == set(tokens), (set(self.next_histories), set(tokens))
            for slot, history in self.next_histories.items():
                self.slots[slot].engram_history = history
            self.next_histories = {}
        for slot in tokens:
            self.slots[slot].position += 1
        self.pool.step += 1
        return out

    # --- the two ends of the step ---------------------------------------------------------------------------------
    def variant(self, tokens: dict) -> str:
        # the one-live-row MoE variant is not split per stage; a last stage with the sampler has a sampled variant
        return "sampled" if self.step_sampled else "full"

    def decode(self, tokens: dict, sampling: dict | None = None) -> dict:
        """The base class's step with the step's mode set first (``variant``): sampled when ``sampling`` is given to
        a stage with ``sample_on_device``."""
        self.step_sampled = bool(self.sample_on_device and sampling is not None)
        before = len(self.captures)
        out = super().decode(tokens, sampling if self.step_sampled else None)
        if len(self.captures) > before:  # this call captured its variant: the routers' last kept call is the capture's
            from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe

            n = [len(sk.sel_kept) for mid, _, sk in sk_moe.SEL_SKS if mid == id(self.mesh_device)]
            if n:
                self.sel_idx[self.last_variant] = min(n) - 1
        return out

    def _tokens_to_host(self, ids, tokens: dict) -> dict:
        if not self.step_sampled:  # a sample_on_device stage's step without sampling: its logits (or none)
            return self._logits_to_host(ids, tokens)
        return super()._tokens_to_host(ids, tokens)

    def _forward(self, on_block, c1: bool = False):
        assert not c1
        model, pool = self.model, self.pool
        if self.packer is not None:
            self.inputs = dict(self.packer.unpack(self.buffers), engram=self.buffers.get("engram", {}))
            self.inputs["token"] = ttnn.reshape(self.inputs["token"], (1, 1, ROWS))
        else:
            self.inputs = self.buffers
        if self.sk_inputs:  # V41_SK_INPUTS: the page's fields, the gathered RoPE rows
            self.inputs = bd.sk_inputs.Inputs(
                self.buffers, self.buffers[bd.sk_inputs.PAGE], self.sk_inputs, self.iota, self.sk_tables
            )
        self._neg_sin = {}
        if self.single_query:
            masks = {ratio: None for ratio in self.iota}
        elif STAGE_MASKS == "read":
            # V41_PP4_STAGE_MASKS=read: a ratio's mask built the first time an index source reads it, as
            # V41_DECODE_STAGE_MASKS=read does for DecodeStep._forward (bd._LazyMasks); a mask no source of the stage
            # reads (V41_DECODE_INDEX_MASK=drop, the candidate consumers) costs nothing
            masks = bd._LazyMasks(self._mask, self.iota)
        else:
            masks = {ratio: self._mask(ratio) for ratio in self.iota}
        selection = {}
        engram_kv = {}
        if self.is_first:
            h = model.embedding(self.inputs["token"])
            x = mhc_expand(ttnn.typecast(h, ttnn.float32), self.config.HC_MULT)
            pre = self.pre_mix
        else:
            if "h" in _egf.FUSE:
                # V41_ENGRAM_FUSE=h: a later stage's Engram token
                # halves (rows, QDQ, wkv: the step's inputs only) issued before the carry wait, so they run while the
                # stage waits for the previous one; the same programs on the same inputs, reordered
                engram_kv = {
                    layer: model.engram[layer].kv(self.inputs["engram"][layer])
                    for layer in model.layers
                    if layer in model.engram
                }
            if self.fabric_in is not None:  # V41_PP4_CARRY=fabric: the in-buffers have landed
                self.fabric_in.wait()
            x = ttnn.clone(self.inb["x"])
            pre = ttnn.slice(self.inb["pre"], [0, 0, 0, 0], [1, 1, ROWS, C.HC_MULT])
            # the external sources' rows of this step, into this stage's pool with its own slot geometry
            for src in self.plan_in["kv"]:
                idx = self.inputs[f"comp{C.compress_ratio(src)}"]
                # V41_POOL_SPLIT=kv: each user's row on its owner column alone
                pool.write_comp_rows(
                    src, to_bfp8_rows(self.inb[f"rows{src}"]) if self.bfp8_rows else self.inb[f"rows{src}"], idx, self.users
                )
                if src in self.plan_in["index_k"]:
                    pool.write_index_keys(
                        src, self.inb[f"keys{src}"], idx, stride=pool.slots[src].cap + 32, rows=self.users
                    )
            if self.plan_in["topk"] is not None:
                selection["topk"] = self.inb["topk"]
            if "cand" in self.inb:
                # every user's carried list, row u of the in-buffer (slices inside the step: trace-safe)
                k, ids = C.CANDIDATE_TOPK_BLOCKS, self.inb["cand"]
                if "cand" in _ik.IXL:
                    # V41_IXL=cand: one list for the tile, row u user u's,
                    # so the candidate layers here take select_users_rows as stage 2's do (each consumer that reads a
                    # user's list alone slices row u itself)
                    shared = CandidateBlocks(ids)
                    selection["candidates"] = {u: shared for u in range(self.users)}
                else:
                    selection["candidates"] = {
                        u: CandidateBlocks(ttnn.slice(ids, [0, 0, u, 0], [1, 1, u + 1, k])) for u in range(self.users)
                    }
            elif self.candidates_in is not None:
                selection["candidates"] = self.candidates_in
        self.stepping = True
        self._kv_staged = {}  # V41_POOL_SPLIT=kv: the staged selections of this step (batch_decode._index_rows)
        try:
            counting = SK_COUNT and not getattr(self, "_sk_counted", False)
            for layer, block, moe in zip(model.layers, model.blocks, self.moes):
                if counting:
                    _sk_count_begin()
                if layer in model.engram:
                    x = model.engram[layer](x, self.inputs["engram"][layer], kv=engram_kv.get(layer))
                attn_norm, ffn_norm = self.decode_norms.get(layer, (block.attn_norm, block.ffn_norm))
                if "norm" in bd.SK_MHC:  # V41_SK_MHC=...,norm hook here too
                    block.residual._sk_norms = (attn_norm, ffn_norm)
                x, pre = block.residual(
                    x,
                    pre,
                    attention=lambda h, a=block.attn, n=attn_norm: self._attention(a, bd._sk_n(n, h), masks, selection),
                    ffn=lambda h, m=moe, n=ffn_norm: self._ffn(m, bd._sk_n(n, h)),
                )
                if on_block is not None:
                    on_block(layer, x)
                if counting:
                    from loguru import logger

                    logger.info(_sk_count_line(getattr(self, "stage", "?"), layer, ttnn.graph.end_graph_capture()))
            if counting:
                self._sk_counted = True
        finally:
            self.stepping = False
        if self.fabric_in is not None:  # every read of the in-buffers is behind: the sender may overwrite them
            self.fabric_in.credit()
        if not self.is_last:
            ttnn.copy(x, self.outb["x"])
            ttnn.copy(ttnn.pad(pre, [(0, 0), (0, 0), (0, 0), (0, ttnn.TILE_SIZE - C.HC_MULT)], 0.0), self.outb["pre"])
            if self.plan_out["topk"] is not None:
                ttnn.copy(selection["topk"], self.outb["topk"])
            candidates = selection.get("candidates")
            if self.plan_out["candidates"]:
                live = not _empty(candidates)
                assert live == ("cand" in self.outb), (
                    f"the step published {'a' if live else 'no'} candidate list against a pool sized for "
                    f"{'one' if 'cand' in self.outb else 'none'}"
                )
                if live:
                    k, out = C.CANDIDATE_TOPK_BLOCKS, self.outb["cand"]
                    # V41_POOL_SPLIT=index: a column's lists are its own users', row j local slot
                    # j's, carried chip to chip to the same column of the next stage
                    split = self.pool.split
                    for u in range(self.users if split is None else split.local_users):
                        ids = candidates[u].ids  # [1, 1, 1, k] (single query) or the tile's [1, 1, ROWS, k]
                        row = ids if int(ids.shape[2]) == 1 else ttnn.slice(ids, [0, 0, u, 0], [1, 1, u + 1, k])
                        ttnn.experimental.slice_write(row, out, [0, 0, u, 0], [1, 1, u + 1, k], [1, 1, 1, 1])
            self.candidates_out = candidates
            if self.fabric_out is not None:  # V41_PP4_CARRY=fabric: the out-buffers into the next stage's in-buffers
                self.fabric_out.send()
            return ttnn.clone(self.dummy)
        final = ttnn.typecast(model.blocks[-1].residual.final_collapse(x, pre), ttnn.bfloat16)
        logits = model.head.decode_logits(final, check=getattr(self, "last", {}).get("mode") == "eager")  # V41_LMH
        if self.sample_on_device and self.step_sampled:
            return self.sampler(logits, self.inputs)  # every slot's sampled id (argmax without sampling parameters)
        ccl = model.blocks[0].attn.ccl
        rows = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        if self.users < ROWS:
            part = ttnn.slice(rows, [0, 0, 0, 0], [1, 1, self.users, rows.shape[3]])
            ttnn.deallocate(rows)
            rows = part
        rows = self.pool.gather_sp(rows, dim=2)
        return ccl.tp_all_gather(rows, dim=3)

    candidates_in = None

    def _logits_to_host(self, logits, tokens):
        if not self.is_last:
            return {}
        if READ == "argmax":
            # V41_PP4_READ=argmax: the step's argmax taken on the device (the gathered logits are the same on every
            # chip) and one id a slot read, instead of the full-vocabulary fp32 rows: what a device-sampled step reads
            ids = ttnn.argmax(logits, dim=-1, keepdim=False)
            row = ttnn.to_torch(ttnn.get_device_tensors(ids)[0]).reshape(-1).to(torch.int64)
            ttnn.deallocate(ids)
            return {slot: int(row[slot]) for slot in tokens}
        return super()._logits_to_host(logits, tokens)
