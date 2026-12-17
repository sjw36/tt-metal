# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The served PP=4 prefill as waves: a call's prompts and their chunks streamed through the four stages, traced.

``TracedPipeline`` (tests/v41/pp4_traced) generalized from one prompt
length to the prompts of a served call: one ``SubDeviceTraceController`` per (stage, chunk start, chunk valid length)
-- a chunk's graph depends on its position and valid length, not on the prompt's total, so chunk 0 of every prompt
longer than a chunk is one capture -- recorded against ONE state a stage (the generator's prefill set 0) and fixed
device input buffers. The schedule is ``TracedPipeline.overlapped``'s: item ``(r, c)`` (prompt ``r``'s chunk ``c``,
items in request order) on stage ``s`` at wave ``item + s``; every busy stage's replay issued without waiting; the
last stage's head on a prompt's last chunk read at once; then the carries 2->3, 1->2, 0->1, each stage advancing
after its own outgoing carry, a prompt's first chunk resetting the receiving stage's state before the carry lands.

Served, two things join the schedule, both host work between replays:

* ``on_stage_done(r, s)``: called once prompt ``r``'s last chunk has left stage ``s`` (after the stage's outgoing
  carry; on the last stage after its head), before the next prompt's first chunk resets the stage's state: the
  generator joins the prompt into its decode slot on that stage there (and, on the last stage, loads the drafter's
  rings). A stage holds one prompt at a time, so one state a stage serves the wave at any depth.
* the DSpark seeding of the stage that carries ``dspark`` (the literal cut's stage 3, under the speculative round)
  inside its captured chunk, as ``TtV41Transformer._chunk_forward`` does on one mesh: the taps and ``seed`` are device
  ops on the stage's own state; the seed rows' RoPE pair depends on the chunk's position only and is made per
  geometry by ``prepare``, before any capture (``V41PrefillTrace``'s ``buffers["dspark_rope"]`` on one mesh).

The order the hang fix's rule asks, both ways:

* ``prepare(lengths)`` runs each length's chunks eagerly through the wave's own state and buffers, so every tensor
  that lives across a replay is made: the staging buffers, the carries' in-buffers (stream, pre-mix, a carried top-k
  per geometry, a carried candidate list), the seed ropes. The generator calls it BEFORE its decode capture, with
  every chunk length of those prompts' MoE padding configs pinned before it;
* ``capture(lengths)`` captures every geometry not yet captured, AFTER every other capture of the generator (the
  drafter's last): a capture's own outputs (the stream, the published selection, the compressor carry) may then sit
  in the decode captures' freed intermediates, which is harmless, since a replay writes them and they are read
  before any decode replay (inside one call);
* between replays the carries, the staging, the head and the joins touch only those fixed tensors or transients
  consumed before the next replay on their mesh.

A prompt whose geometries are not all captured is the caller's (``covers``): the generator runs it through the
serial eager prefill after the call's wave has synchronized.
"""

import json
import os
import time
from typing import Any, Callable, Sequence

import torch
from loguru import logger

import models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline as pp4_pipeline
import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import PP4Pipeline
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand
from models.demos.deepseek_v3_d_p.tt.v41.indexer import CandidateBlocks
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController


def _med(v: Sequence[float]) -> float | None:
    v = sorted(v)
    return v[len(v) // 2] if v else None


# The device profiler in a window of prefill waves:
# V41_PP4_PROFILE_WAVES=<call>:<first>:<count> (unset by default: nothing here
# changes) needs TT_METAL_DEVICE_PROFILER=1. In the <call>-th ``run`` of this process (from 1), every stage's mesh is
# synchronized and read once before wave <first> (the discard read: it empties the per-core buffers), then after each
# of waves <first> to <first> + <count> - 1, and nowhere else: the waves' programs, every stage, are read whole. As
# V41_PP4_PROFILE_TICKS (tests/v41/pp4_groups.py) for decode ticks; a read drains the wave, so the
# window's waves are not the served wave's wall: the kernel times and the stages' idle are what it is for. The device
# log's size after each read is logged.
PROFILE_WAVES = os.environ.get("V41_PP4_PROFILE_WAVES")

# The wave's host timers:
# V41_PP4_WAVE_TIMES=<path> (unset by default: nothing here changes)
# appends one JSON line a wave to <path>: the process's run, the wave, the busy stages and their items, and the host
# clock (ms from the wave's start) at each mark: i<s> before stage s's issue, h<s> after its host chunk, r<s> after
# its staging and replay; H after the head; L< L> around the last chunk's sync of stage 3, Lj after its logits and
# join; b<b>< at boundary b's start, b<b>r after the receiver's reset, d<b><pair>< and d<b><pair>> around each
# pair's receiver drain and c<b><pair> after the pair (tests/v41/pp4_pipeline.py), b<b>> after the hand-over,
# j<b> after the join; S< S> around the closing sync. A mark is a clock read and a list append: no device call is
# added, removed or moved.
WAVE_TIMES = os.environ.get("V41_PP4_WAVE_TIMES")


class _WaveClock:
    """V41_PP4_WAVE_TIMES' marks of one wave at a time, a JSON line a wave."""

    def __init__(self, path: str):
        self.out = open(path, "a", buffering=1)
        self.t0 = 0.0
        self.ev: list = []

    def begin(self) -> None:
        self.ev = []
        self.t0 = time.perf_counter()

    def mark(self, tag: str) -> None:
        self.ev.append((tag, round((time.perf_counter() - self.t0) * 1e3, 3)))

    def end(self, run: int, w: int, busy: dict) -> None:
        rec = {"run": run, "w": w, "busy": {s: list(busy[s][:2]) for s in sorted(busy)}, "ev": self.ev}
        self.out.write(json.dumps(rec) + "\n")


WAVE_CLOCK = _WaveClock(WAVE_TIMES) if WAVE_TIMES else None

# V41_PP4_WAVE_CARRY=queued (default drained: as
# before) runs the wave's carries with no host drain of the receiver (``Boundary.carry_start(drain=False)``, the
# decode groups' queued carries, tests/v41/pp4_groups.py; V41_PP4_TICK=queued): the grants, the
# inbound op and the fences are command-queue work behind each stage's queued chunk, the host does not wait between
# pairs, and the wave's closing sync of every busy stage is kept. The device ops and their order on each mesh are
# unchanged.
CARRY_QUEUED = os.environ.get("V41_PP4_WAVE_CARRY", "drained") == "queued"
assert os.environ.get("V41_PP4_WAVE_CARRY", "drained") in ("drained", "queued"), "V41_PP4_WAVE_CARRY: drained or queued"

# V41_PP4_WAVE_PREP=ahead (default inline: as
# before) builds the next wave's host chunks (token ids, the Engram hash, row gather and shards: tokens only) right
# after this wave's replays are issued, while the devices run, instead of in the next wave's issue loop before each
# stage's replay. Each stage's generators are advanced in the same order, one chunk earlier; no device call is
# added, removed or moved (the staging writes stay in the issue loop).
PREP_AHEAD = os.environ.get("V41_PP4_WAVE_PREP", "inline") == "ahead"
assert os.environ.get("V41_PP4_WAVE_PREP", "inline") in ("inline", "ahead"), "V41_PP4_WAVE_PREP: inline or ahead"

# The 1M wave's memory.
# V41_PP4_WAVE_SHARED_OUT=1 (unset by default: nothing here changes) keeps ONE pair of output buffers a stage (a pair
# a distinct output spec) for every geometry, in place of each capture's own (x, pre): the stage's fp32 stream, 52 MB a
# chip a geometry, held for the life of the process, which at 1M's 222 geometries is more DRAM than a chip has. The
# buffers are allocated in ``prepare`` (before every capture, from the specs its eager passes saw); a capture copies
# its stream and pre-mix into them as its last ops and frees its own, which become the capture's intermediates. A
# replay then writes the shared pair, which the wave reads (the carry, the head) before that stage's next replay, in
# its command-queue order: the discipline ``x_in`` and ``pre_in`` already keep. The copies are exact.
SHARED_OUT = os.environ.get("V41_PP4_WAVE_SHARED_OUT", "0") == "1"
# V41_PP4_WAVE_MEM=<n> (unset by default) logs every stage's DRAM free and largest free block a bank, and the trace
# region in use, at prepare's and capture's edges, after each length's capture pass and every <n> new captures, and on
# a failed capture before the error propagates.
MEM_EVERY = int(os.environ.get("V41_PP4_WAVE_MEM", "0"))


def _spec_key(t: Any) -> tuple:
    return (tuple(int(d) for d in t.shape), str(t.dtype), str(t.layout), str(t.memory_config()))


class PrefillWave:
    """The captures and the schedule of the served prefill wave over ``pipe`` (the module docstring)."""

    def __init__(self, pipe: PP4Pipeline, states: list):
        """``states``: one prefill state a stage (allocated before any capture), the one every capture is recorded
        against and every waved prompt runs through."""
        self.pipe, self.stages, self.states = pipe, pipe.stages, states
        n = len(self.stages)
        assert len(states) == n
        self.chunk = self.stages[0].chunk
        self.buffers: list[dict] = [{} for _ in range(n)]  # the staging buffers, one set a stage for every geometry
        self.x_in: list[Any] = [None] * n
        self.pre_in: list[Any] = [None] * n
        self.topk_in: dict[tuple, Any] = {}  # (stage, geometry) -> a carried top-k's fixed buffer (its width varies)
        self.cand_in: dict[tuple, Any] = {}  # (stage, geometry) -> a carried candidate list's fixed buffer
        self.rope: dict[tuple, tuple] = {}  # geometry -> the seeding stage's seed-row RoPE pair
        self.controllers: dict[tuple, Any] = {}  # (stage, geometry) -> its capture
        self.outputs: dict[tuple, Any] = {}
        self.selection: dict[tuple, dict] = {}
        self.carry: dict[tuple, dict] = {}
        self.prepared: set[int] = set()  # prompt lengths ``prepare`` ran
        self.out_specs: list[dict] = [{} for _ in range(n)]  # V41_PP4_WAVE_SHARED_OUT: (slot, spec key) -> spec
        self.out_fixed: dict[tuple, Any] = {}  # (stage, slot, spec key) -> the shared output buffer
        self.hand_checks = 0  # hand-overs reported (V41_PP4_WAVE_SHARED_OUT)
        self.captures = 0
        self.last: dict = {}
        self.runs = 0  # V41_PP4_PROFILE_WAVES: this process's calls of ``run``
        self.profile_window = None
        if PROFILE_WAVES:
            assert os.environ.get("TT_METAL_DEVICE_PROFILER") == "1", "V41_PP4_PROFILE_WAVES needs the device profiler"
            self.profile_window = tuple(int(x) for x in PROFILE_WAVES.split(":"))
            assert len(self.profile_window) == 3 and min(self.profile_window) >= 0, PROFILE_WAVES
            logger.info(
                f"PP4 profile wave window: run {self.profile_window[0]}, waves {self.profile_window[1]} to "
                f"{self.profile_window[1] + self.profile_window[2] - 1}, read before and after each"
            )

    def _profile_read(self, what: str) -> None:
        t0 = time.perf_counter()
        for st in self.stages:
            ttnn.synchronize_device(st.mesh_device)
        for st in self.stages:
            ttnn.ReadDeviceProfiler(st.mesh_device)
        log = os.path.join(os.environ.get("TT_METAL_PROFILER_DIR", ""), ".logs", "profile_log_device.csv")
        size = os.path.getsize(log) if os.path.exists(log) else None
        logger.info(
            f"PP4 profile wave window: read {what} in {time.perf_counter() - t0:.2f} s; device log bytes {size}"
        )

    def mem(self, tag: str) -> None:
        """V41_PP4_WAVE_MEM: each stage's DRAM free and largest free block a bank, and its trace region in use."""
        if not MEM_EVERY:
            return
        out = []
        for st in self.stages:
            try:
                d = ttnn.get_memory_view(st.mesh_device, ttnn.BufferType.DRAM)
                t = ttnn.get_memory_view(st.mesh_device, ttnn.BufferType.TRACE)
                out.append(
                    f"[free {d.total_bytes_free_per_bank * d.num_banks / 1e9:.3f} GB, largest "
                    f"{d.largest_contiguous_bytes_free_per_bank / 1e6:.1f} MB a bank, trace "
                    f"{t.total_bytes_allocated_per_bank * t.num_banks / 1e6:.1f} of {t.total_bytes_per_bank * t.num_banks / 1e6:.1f} MB]"
                )
            except Exception as e:  # never fail a load on a report
                out.append(f"[unavailable: {e}]")
        logger.info(f"PP4 wave mem {tag}: {len(self.controllers)} captures; by stage {' '.join(out)}")

    def _fixed(self, s: int, slot: int, t: Any) -> Any:
        """V41_PP4_WAVE_SHARED_OUT: ``t`` copied into stage ``s``'s shared buffer of its spec. ``t`` is released with
        its last handle, not deallocated: with ``ttnn.deallocate(t)`` the next capture of the stage met an output that
        was not allocated, so ``t``'s storage is held by a handle the model keeps, freed only with it."""
        st = self.stages[s]
        if any(t is p for p in (self.x_in[s], self.pre_in[s], getattr(st, "pre_mix", None))):
            return t  # an input buffer passed through: already one a stage
        buf = self.out_fixed[(s, slot, _spec_key(t))]
        if not (t.is_allocated() and buf.is_allocated()):
            raise RuntimeError(
                f"PP4 wave shared out: stage {s} slot {slot}: output allocated {t.is_allocated()}, "
                f"shared buffer allocated {buf.is_allocated()}"
            )
        ttnn.copy(t, buf)
        return buf

    def _shared_ok(self, where: str) -> None:
        """V41_PP4_WAVE_SHARED_OUT: every shared output buffer still allocated, or an error naming ``where``
        (host checks only)."""
        lost = [k[:2] for k, b in self.out_fixed.items() if not b.is_allocated()]
        if lost:
            raise RuntimeError(f"PP4 wave shared out: buffers {lost} unallocated {where}")

    # ------------------------------------------------------------------ geometry
    def geometries(self, n: int) -> list[tuple[int, int]]:
        """(start, valid length) of each chunk of a prompt of ``n`` tokens."""
        return [(start, min(self.chunk, n - start)) for start in range(0, n, self.chunk)]

    def covers(self, n: int) -> bool:
        """Whether every chunk of a prompt of ``n`` tokens has a capture on every stage."""
        return all((s, g) in self.controllers for g in self.geometries(n) for s in range(len(self.stages)))

    def trace_bytes(self) -> list[int | None]:
        """Each stage's trace-region bytes in use a chip (every capture on the mesh, the decode ones included)."""
        out = []
        for st in self.stages:
            c = next((ctl for (s, _), ctl in self.controllers.items() if self.stages[s] is st), None)
            out.append(int(c.trace_bytes()) if c is not None else None)
        return out

    # ------------------------------------------------------------------ one stage, one chunk
    def _reset(self, s: int) -> None:
        st, state = self.stages[s], self.states[s]
        st.reset_state(state)
        state.selection = {}

    def _forward(self, s: int, host: Any, ids: Any, engram: dict) -> tuple[Any, Any]:
        st, state = self.stages[s], self.states[s]
        g = (host.start, host.length)
        if s == 0:
            x = mhc_expand(ttnn.typecast(st.embedding(ids), ttnn.float32), C.HC_MULT)
            pre = st.pre_mix
        else:
            x, pre = self.x_in[s], self.pre_in[s]
            topk = self.topk_in.get((s, g))
            if topk is not None:
                state.selection["topk"] = topk
        taps = []
        for layer, block in zip(st.layers, st.blocks, strict=True):
            if layer in st.engram:
                x = st.engram[layer](x, engram[layer])
            if st.dspark is not None and layer in C.DSPARK_TARGET_LAYER_IDS:
                taps.append(st.dspark.tap(x))
            x, pre = block(x, pre, state, host.length)
        if st.dspark is not None:
            assert len(taps) == len(C.DSPARK_TARGET_LAYER_IDS), f"stage {st.layers}: taps {len(taps)}"
            if getattr(state, "dspark_rings", None) is None:
                raise AssertionError("the wave's seeding state has no DSpark rings (made with the set)")
            st.dspark.seed(taps, host.start, host.length, state.dspark_rings, self.rope[g])
        return x, pre

    def _capture(self, s: int, host: Any, ids: Any, engram: dict) -> tuple[Any, Any]:
        st = self.stages[s]
        g = (host.start, host.length)
        controller = SubDeviceTraceController(st.mesh_device)
        moes = [block.ffn for block in st.blocks]
        for moe in moes:
            moe.set_trace_controller(controller)
        ttnn.synchronize_device(st.mesh_device)
        controller.begin_capture()
        try:
            out = self._forward(s, host, ids, engram)
            if SHARED_OUT:  # the capture's last ops: its stream and pre-mix into the stage's shared pair
                out = tuple(self._fixed(s, slot, t) for slot, t in enumerate(out))
        except Exception:
            self.mem(f"at a failed capture of stage {s} geometry {g}")
            raise
        finally:
            controller.end_capture()
            for moe in moes:
                moe.set_trace_controller(None)
        self.controllers[(s, g)] = controller
        self.outputs[(s, g)] = out
        self.captures += 1
        if MEM_EVERY and self.captures % MEM_EVERY == 0:
            self.mem(f"after capture of stage {s} geometry {g}")
        # the capture's outputs the host keeps handles to (TracedPipeline._capture): the published selection and the
        # compressor carry; a replay rewrites them in place and runs no host bookkeeping
        self.selection[(s, g)] = dict(self.states[s].selection)
        self.carry[(s, g)] = dict(self.states[s].compressor_carry)
        return out

    def _step(self, s: int, host: Any, mode: str) -> tuple[Any, Any]:
        """Stage ``s``'s chunk ``host``: its inputs staged, then forward (``eager``), capture, or replay (``wave``:
        replay when captured, else capture: the capture pass)."""
        st, state = self.stages[s], self.states[s]
        g = (host.start, host.length)
        if SHARED_OUT:
            self._shared_ok(f"before stage {s}'s {mode} of {g}")
        ids, engram = st._stage(host, self.buffers[s])
        if mode == "wave":
            mode = "replay" if (s, g) in self.controllers else "capture"
        if mode == "replay":
            self.controllers[(s, g)].replay(blocking=False)
            state.selection = dict(self.selection[(s, g)])
            state.compressor_carry.update(self.carry[(s, g)])
            return self.outputs[(s, g)]
        if mode == "capture":
            return self._capture(s, host, ids, engram)
        out = self._forward(s, host, ids, engram)
        if SHARED_OUT:  # the specs the shared buffers are made for
            for slot, t in enumerate(out):
                self.out_specs[s].setdefault((slot, _spec_key(t)), t.spec)
        return out

    def _hand_over(self, b: int, host: Any, x: Any, pre: Any) -> None:
        """Boundary b -> b+1 through the pipeline's own carry, landed in the next stage's fixed in-buffers
        (TracedPipeline._hand_over, with a top-k and a candidate list buffer per geometry)."""
        nxt_state = self.states[b + 1]
        g = (host.start, host.length)
        if SHARED_OUT:
            # the carry pads the pre-mix and frees the pad (pp4_pipeline._carry); it is handed a copy, so the stage's
            # shared pre-mix is never what is padded (the shared pre-mix was found freed after a hand-over)
            pre_c = ttnn.clone(pre)
            x_next, pre_next = self.pipe._carry(b, x, pre_c, self.states[b], nxt_state)
            freed = not pre_c.is_allocated()
            if self.hand_checks < 8 and any(pre is v for v in self.out_fixed.values()):
                self.hand_checks += 1
                logger.info(
                    f"PP4 wave shared out: hand-over {b} of {g}: the carry left its pre-mix copy "
                    f"{'freed' if freed else 'allocated'}; shared stream allocated {x.is_allocated()}, shared pre-mix "
                    f"allocated {pre.is_allocated()}"
                )
            if not freed:
                ttnn.deallocate(pre_c)
        else:
            x_next, pre_next = self.pipe._carry(b, x, pre, self.states[b], nxt_state)
        mesh = self.stages[b + 1].mesh_device
        if self.x_in[b + 1] is None:
            self.x_in[b + 1] = ttnn.allocate_tensor_on_device(x_next.spec, mesh)
            self.pre_in[b + 1] = ttnn.allocate_tensor_on_device(pre_next.spec, mesh)
        ttnn.copy(x_next, self.x_in[b + 1])
        ttnn.copy(pre_next, self.pre_in[b + 1])
        ttnn.deallocate(x_next)
        ttnn.deallocate(pre_next)
        if SHARED_OUT:
            self._shared_ok(f"after hand-over {b} of {g}")
        key = (b + 1, g)
        topk = nxt_state.selection.get("topk")
        if topk is not None and topk is not self.topk_in.get(key):
            if key not in self.topk_in:
                self.topk_in[key] = ttnn.allocate_tensor_on_device(topk.spec, mesh)
            ttnn.copy(topk, self.topk_in[key])
            nxt_state.selection["topk"] = self.topk_in[key]
        cand = nxt_state.selection.get("candidates")
        if cand is not None and cand.ids is not None and cand.ids is not self.cand_in.get(key):
            if key not in self.cand_in:
                self.cand_in[key] = ttnn.allocate_tensor_on_device(cand.ids.spec, mesh)
            ttnn.copy(cand.ids, self.cand_in[key])
            nxt_state.selection["candidates"] = CandidateBlocks(self.cand_in[key])

    # ------------------------------------------------------------------ build-time passes
    def _serial(self, tokens: torch.Tensor, mode: str) -> None:
        """One prompt through every stage, chunk by chunk, serially, through the wave's state and buffers; no head."""
        n = len(self.stages)
        for s in range(n):
            self._reset(s)
        hosts = [list(st._host_chunks(st._request(tokens, 1))) for st in self.stages]
        for c in range(len(hosts[0])):
            for s in range(n):
                x, pre = self._step(s, hosts[s][c], mode)
                if s < n - 1:
                    self._hand_over(s, hosts[s][c], x, pre)
            for s in range(n):
                self.states[s].advance(hosts[s][c].length)
        for st in self.stages:
            ttnn.synchronize_device(st.mesh_device)

    def prepare(self, lengths: Sequence[int], seed: int = 0) -> None:
        """Before the generator's decode capture: every length's chunks eagerly, twice (compile, then steady-state
        persistent resources), through the wave's state and buffers, so every tensor a capture reads or the schedule
        keeps across a replay exists (the module docstring); the seed ropes made first."""
        t0 = time.time()
        last = self.stages[-1]
        for n in lengths:
            for g in self.geometries(n):
                if last.dspark is not None and g not in self.rope:
                    self.rope[g] = last.dspark.seed_rope(*g)
        gen = torch.Generator().manual_seed(seed)
        self.mem("before prepare")
        for n in lengths:
            tokens = torch.randint(1, C.VOCAB_SIZE, (n,), generator=gen)
            for _ in range(2):
                self._serial(tokens, "eager")
            self.prepared.add(int(n))
        if SHARED_OUT:
            for s, specs in enumerate(self.out_specs):
                for (slot, key), spec in specs.items():
                    if (s, slot, key) not in self.out_fixed:
                        mesh = self.stages[s].mesh_device
                        buf = ttnn.allocate_tensor_on_device(spec, mesh)
                        # the capture's copy into it, run once now: a capture may load no program not yet cached
                        # ("Cannot load new binaries during trace capture")
                        tmp = ttnn.allocate_tensor_on_device(spec, mesh)
                        ttnn.copy(tmp, buf)
                        ttnn.deallocate(tmp)
                        self.out_fixed[(s, slot, key)] = buf
            for st in self.stages:
                ttnn.synchronize_device(st.mesh_device)
            logger.info(
                f"PP4 prefill wave: shared output buffers {len(self.out_fixed)} "
                f"({sorted({(s, slot, k[0]) for (s, slot, k) in self.out_fixed})})"
            )
        self.mem("after prepare")
        logger.info(f"PP4 prefill wave: prepared {sorted(self.prepared)} in {time.time() - t0:.0f} s")

    def capture(self, lengths: Sequence[int], seed: int = 1) -> None:
        """After every other capture of the generator: each length's chunks once more eagerly, then through the
        wave's capture pass (a geometry already captured replays, so a later geometry is recorded against the
        outputs it reads in service)."""
        t0 = time.time()
        gen = torch.Generator().manual_seed(seed)
        self.mem("before capture")
        for n in lengths:
            assert int(n) in self.prepared, f"length {n} was not prepared before the decode capture"
            tokens = torch.randint(1, C.VOCAB_SIZE, (n,), generator=gen)
            self._serial(tokens, "eager")
            if n > 300000:
                self.mem(f"after the eager pass of {n}")
            self._serial(tokens, "wave")
            if n > 300000:
                self.mem(f"after the capture pass of {n}")
        self.mem("after capture")
        geos = sorted({g for (_, g) in self.controllers})
        logger.info(
            f"PP4 prefill wave: {len(geos)} geometries a stage captured ({geos}) in {time.time() - t0:.0f} s; "
            f"trace region in use a chip by stage {self.trace_bytes()}"
        )

    # ------------------------------------------------------------------ the served schedule
    def run(self, prompts: Sequence[torch.Tensor], on_stage_done: Callable[[int, int], None] | None = None) -> list:
        """``prompts`` (each covered) streamed through the four stages -> each prompt's fp32 logits of its last
        position [1, vocab], in order. ``on_stage_done(r, s)``: the module docstring."""
        n = len(self.stages)
        assert prompts and all(self.covers(int(p.numel())) for p in prompts)
        hosts = [[st._host_chunks(st._request(p, 1)) for st in self.stages] for p in prompts]
        chunks = [len(self.geometries(int(p.numel()))) for p in prompts]
        items = [(r, c) for r in range(len(prompts)) for c in range(chunks[r])]
        waves = len(items) + n - 1
        current: list[Any] = [None] * n  # the host chunk each stage runs this wave
        ahead: list[Any] = [None] * n  # V41_PP4_WAVE_PREP=ahead: each stage's host chunk for the next wave
        logits: list = [None] * len(prompts)
        rows: list = []
        wave_s, done_s = [], []
        t_start = time.perf_counter()
        self.runs += 1
        win = self.profile_window if self.profile_window and self.profile_window[0] == self.runs else None
        for w in range(waves):
            if win and w == win[1]:
                self._profile_read(f"before wave {w} of run {self.runs} (discard)")
            t0 = time.perf_counter()
            clock = WAVE_CLOCK
            if clock is not None:
                clock.begin()
                pp4_pipeline.WAVE_CLOCK = clock
            if CARRY_QUEUED:
                pp4_pipeline.PREFILL_DRAIN = False
            mark = clock.mark if clock is not None else (lambda tag: None)
            busy: dict[int, tuple] = {}
            for s in range(n):  # issue: every busy stage's replay, not awaited
                i = w - s
                if 0 <= i < len(items):
                    r, c = items[i]
                    mark(f"i{s}")
                    if s == 0 and c == 0:
                        self._reset(0)
                    host = ahead[s] if ahead[s] is not None else next(hosts[r][s])
                    ahead[s] = None
                    mark(f"h{s}")
                    current[s] = host
                    busy[s] = (r, c, self._step(s, host, "replay"))
                    mark(f"r{s}")
            if PREP_AHEAD:  # the next wave's host chunks, while the devices run this wave's
                for s in range(n):
                    i = w + 1 - s
                    if 0 <= i < len(items):
                        ahead[s] = next(hosts[items[i][0]][s])
                mark("P")
            if n - 1 in busy:
                r, c, (x, pre) = busy[n - 1]
                host = current[n - 1]
                rows += self.pipe._head(self.stages[-1], x, pre, host.start, host.length, int(prompts[r].numel()) - 1)
                self.states[n - 1].advance(host.length)
                mark("H")
                if c == chunks[r] - 1:
                    last = self.stages[-1]
                    mark("L<")
                    ttnn.synchronize_device(last.mesh_device)
                    mark("L>")
                    logits[r] = last._logits(rows)  # read now: nothing allocated here may outlive a replay
                    rows = []
                    if on_stage_done is not None:
                        on_stage_done(r, n - 1)
                    mark("Lj")
            for b in reversed(range(n - 1)):  # carry: in reverse, each stage sends, advances, then receives
                if b in busy:
                    r, c, (x, pre) = busy[b]
                    host = current[b]
                    mark(f"b{b}<")
                    if c == 0:
                        self._reset(b + 1)
                    mark(f"b{b}r")
                    self.states[b].selection = dict(self.selection[(b, (host.start, host.length))])
                    self._hand_over(b, host, x, pre)
                    self.states[b].advance(host.length)
                    mark(f"b{b}>")
                    if c == chunks[r] - 1 and on_stage_done is not None:
                        on_stage_done(r, b)
                        mark(f"j{b}")
            pp4_pipeline.PREFILL_DRAIN = True
            mark("S<")
            for s in busy:
                ttnn.synchronize_device(self.stages[s].mesh_device)
            mark("S>")
            wave_s.append(time.perf_counter() - t0)
            if clock is not None:
                pp4_pipeline.WAVE_CLOCK = None
                clock.end(self.runs, w, busy)
            if win and win[1] <= w < win[1] + win[2]:
                self._profile_read(
                    f"after wave {w} of run {self.runs} (busy {sorted(busy)}, items {[busy[s][:2] for s in sorted(busy)]}, {wave_s[-1]:.4f} s)"
                )
            done_s.append(time.perf_counter() - t_start)
        for r, per in enumerate(hosts):  # every stage consumed exactly its chunks
            for s, gen in enumerate(per):
                assert next(gen, None) is None, f"prompt {r} stage {s}: chunks left"
        full = wave_s[n - 1 : len(items)]
        self.last = {
            "prompts": len(prompts),
            "chunks": chunks,
            "waves": waves,
            "total_s": round(time.perf_counter() - t_start, 4),
            "fill_s": round(done_s[n - 1], 4) if len(done_s) >= n else None,
            "steady_wave_median_s": round(_med(full), 4) if full else None,
            "wave_s_min_max": [round(min(wave_s), 4), round(max(wave_s), 4)],
        }
        return logits

    def release(self) -> None:
        for controller in self.controllers.values():
            controller.release()
        self.controllers = {}
