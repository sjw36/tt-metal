# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The PP=4 prefill pipeline with every stage's chunk traced, run serially and overlapped.

A driver over
tests/v41/pp4_pipeline.PP4Pipeline -- its stages, its D2D pairs and its ``_carry`` -- that captures each stage's
layers for each chunk of a prompt of one length, as tt/v41/transformer.V41PrefillTrace does for one mesh: one
``SubDeviceTraceController`` per (stage, chunk), recorded against one state per stage and fixed device input
buffers. What a captured graph reads or writes is allocated before the first capture on its mesh (the validate
skill's trace rules): the stage states (and in them the consumer's replicas of another stage's sources), the
token and Engram buffers, and, on every stage past the first, the in-buffers the boundary's carry is copied into
(the stream, the pre-mix, a carried top-k and a carried candidate list). The carries, the staging and the head stay untraced, between
replays, and touch only those fixed tensors or transients consumed before the next replay on their mesh.

Three schedules over the same captures:

* ``run(mode="eager")`` -- the same chunk loop untraced (the warm-up, and the reference the traced runs must
  equal bit for bit);
* ``run(mode="replay", timed=True)`` -- serial: each stage's replay synchronized, then its carry; the traced
  per-stage chunk time and the boundaries, the cadence term taken traced;
* ``overlapped(requests)`` -- a stream of requests of the traced length, item ``(r, c)`` entering stage ``s`` at
  wave ``r * chunks + c + s``. Every wave issues each busy stage's replay without waiting, then carries each
  boundary in reverse order, each stage advancing after its own outgoing carry (a carry drains its receiving
  stage first, so it lands after that stage's replay of the wave), so the four stages run at once on their
  disjoint meshes and a wave costs about the slowest replay plus the carries. The wave time in steady state is
  the pipelined prefill rate.

Every request's state is its stage's one state, reset when the request's first chunk reaches that stage: a stage
processes the items in order, so a state is never shared by two requests in flight.
"""

import time
from typing import Any

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import PP4Pipeline
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand
from models.demos.deepseek_v3_d_p.tt.v41.indexer import CandidateBlocks
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController


class TracedPipeline:
    def __init__(self, pipe: PP4Pipeline, tokens: torch.Tensor, scored: int = 1):
        self.pipe, self.tokens, self.scored = pipe, tokens, scored
        self.stages = pipe.stages
        n = len(self.stages)
        self.states = [st.new_state() for st in self.stages]
        self.buffers: list[dict] = [{} for _ in self.stages]
        self.hosts = [list(st._host_chunks(st._request(tokens, scored))) for st in self.stages]
        self.chunks = len(self.hosts[0])
        assert all(len(h) == self.chunks for h in self.hosts)
        self.first_scored = int(tokens.numel()) - scored
        # fixed in-buffers of every stage past the first, allocated on the first carry (an eager run: before any
        # capture)
        self.x_in: list[Any] = [None] * n
        self.pre_in: list[Any] = [None] * n
        self.topk_in: list[Any] = [None] * n
        self.cand_in: list[Any] = [None] * n  # the candidate list's ids, where a boundary carries one
        self.controllers: list[list[Any]] = [[None] * self.chunks for _ in range(n)]
        self.outputs: list[list[Any]] = [[None] * self.chunks for _ in range(n)]
        self.selection: list[list[Any]] = [[None] * self.chunks for _ in range(n)]
        self.carry: list[list[Any]] = [[None] * self.chunks for _ in range(n)]
        self.stage_s: list[list[float]] = [[] for _ in range(n)]
        self.boundary_s: list[list[float]] = [[] for _ in range(n - 1)]

    # ------------------------------------------------------------------ one stage, one chunk
    def _stage_inputs(self, s: int, c: int):
        st = self.stages[s]
        ids, engram = st._stage(self.hosts[s][c], self.buffers[s])
        return ids, engram

    def _forward(self, s: int, c: int, ids, engram):
        st, state, host = self.stages[s], self.states[s], self.hosts[s][c]
        if s == 0:
            x = mhc_expand(ttnn.typecast(st.embedding(ids), ttnn.float32), C.HC_MULT)
            pre = st.pre_mix
        else:
            x, pre = self.x_in[s], self.pre_in[s]
            if self.topk_in[s] is not None:
                state.selection["topk"] = self.topk_in[s]
        for layer, block in zip(st.layers, st.blocks, strict=True):
            if layer in st.engram:
                x = st.engram[layer](x, engram[layer])
            x, pre = block(x, pre, state, host.length)
        return x, pre

    def _capture(self, s: int, c: int, ids, engram):
        st = self.stages[s]
        controller = SubDeviceTraceController(st.mesh_device)
        moes = [block.ffn for block in st.blocks]
        for moe in moes:
            moe.set_trace_controller(controller)
        ttnn.synchronize_device(st.mesh_device)
        controller.begin_capture()
        try:
            out = self._forward(s, c, ids, engram)
        finally:
            controller.end_capture()
            for moe in moes:
                moe.set_trace_controller(None)
        self.controllers[s][c] = controller
        self.outputs[s][c] = out
        # the capture's own outputs the host keeps handles to: the published selection (a carried top-k is read
        # from it) and the compressor carry; a replay rewrites them in place and runs no host bookkeeping
        self.selection[s][c] = dict(self.states[s].selection)
        self.carry[s][c] = dict(self.states[s].compressor_carry)
        return out

    def _step(self, s: int, c: int, mode: str, timed: bool):
        """Stage ``s``'s chunk ``c``: inputs staged, then forward, capture or replay. -> (x, pre) on the stage."""
        st, state = self.stages[s], self.states[s]
        ids, engram = self._stage_inputs(s, c)
        if timed:
            ttnn.synchronize_device(st.mesh_device)
        t0 = time.perf_counter()
        if mode == "replay":
            self.controllers[s][c].replay(blocking=False)
            state.selection = dict(self.selection[s][c])
            state.compressor_carry.update(self.carry[s][c])
            out = self.outputs[s][c]
        elif mode == "capture":
            out = self._capture(s, c, ids, engram)
        else:
            out = self._forward(s, c, ids, engram)
        if timed:
            ttnn.synchronize_device(st.mesh_device)
            self.stage_s[s].append(time.perf_counter() - t0)
        return out

    def _hand_over(self, b: int, x, pre, timed: bool) -> None:
        """Boundary b -> b+1 through the pipeline's own carry, landed in the next stage's fixed in-buffers."""
        t0 = time.perf_counter()
        nxt_state = self.states[b + 1]
        x_next, pre_next = self.pipe._carry(b, x, pre, self.states[b], nxt_state)
        mesh = self.stages[b + 1].mesh_device
        if self.x_in[b + 1] is None:
            self.x_in[b + 1] = ttnn.allocate_tensor_on_device(x_next.spec, mesh)
            self.pre_in[b + 1] = ttnn.allocate_tensor_on_device(pre_next.spec, mesh)
        ttnn.copy(x_next, self.x_in[b + 1])
        ttnn.copy(pre_next, self.pre_in[b + 1])
        ttnn.deallocate(x_next)
        ttnn.deallocate(pre_next)
        topk = nxt_state.selection.get("topk")
        if topk is not None and topk is not self.topk_in[b + 1]:
            if self.topk_in[b + 1] is None:
                self.topk_in[b + 1] = ttnn.allocate_tensor_on_device(topk.spec, mesh)
            ttnn.copy(topk, self.topk_in[b + 1])
            nxt_state.selection["topk"] = self.topk_in[b + 1]
        cand = nxt_state.selection.get("candidates")
        if cand is not None and cand.ids is not None and cand.ids is not self.cand_in[b + 1]:
            # a chunk past CANDIDATE_TOPK_BLOCKS blocks: the list the pipeline carried, into its fixed in-buffer (the
            # first such chunk allocates it, in the eager run before any capture; a prompt's chunks before it read
            # CandidateBlocks(None), which holds no tensor)
            if self.cand_in[b + 1] is None:
                self.cand_in[b + 1] = ttnn.allocate_tensor_on_device(cand.ids.spec, mesh)
            ttnn.copy(cand.ids, self.cand_in[b + 1])
            nxt_state.selection["candidates"] = CandidateBlocks(self.cand_in[b + 1])
        if timed:
            ttnn.synchronize_device(mesh)
            self.boundary_s[b].append(time.perf_counter() - t0)

    def _score(self, c: int, x, pre) -> list:
        st = self.stages[-1]
        host = self.hosts[-1][c]
        return self.pipe._head(st, x, pre, host.start, host.length, self.first_scored)

    # ------------------------------------------------------------------ schedules
    def _reset(self, s: int) -> None:
        st, state = self.stages[s], self.states[s]
        st.reset_state(state)
        state.selection = {}

    def run(self, mode: str = "eager", timed: bool = False) -> torch.Tensor:
        """One prompt through every stage, chunk by chunk, serially. -> fp32 logits of the scored positions."""
        assert mode in ("eager", "capture", "replay"), mode
        n = len(self.stages)
        for s in range(n):
            self._reset(s)
        rows: list = []
        for c in range(self.chunks):
            for s in range(n):
                x, pre = self._step(s, c, mode, timed)
                if s < n - 1:
                    self._hand_over(s, x, pre, timed)
                else:
                    rows += self._score(c, x, pre)
            for s in range(n):
                self.states[s].advance(self.hosts[s][c].length)
        last = self.stages[-1]
        ttnn.synchronize_device(last.mesh_device)
        return last._logits(rows)

    def capture(self) -> None:
        self.run(mode="capture")

    def overlapped(self, requests: int) -> dict:
        """``requests`` prompts of the traced length streamed through the four stages, replays not awaited.

        -> per-wave wall seconds, the total, and every request's logits (fp32, on the host)."""
        n, k = len(self.stages), self.chunks
        items = [(r, c) for r in range(requests) for c in range(k)]
        waves = len(items) + n - 1
        wave_s, logits = [], []
        rows: list = []
        for s in range(n):
            self._reset(s)
        for m in self.stages:
            ttnn.synchronize_device(m.mesh_device)
        t_start = time.perf_counter()
        for w in range(waves):
            t0 = time.perf_counter()
            busy = {}
            # issue: every busy stage's replay, not awaited
            for s in range(n):
                i = w - s
                if 0 <= i < len(items):
                    r, c = items[i]
                    if s == 0 and c == 0:
                        self._reset(0)
                    busy[s] = (r, c, self._step(s, c, "replay", timed=False))
            if n - 1 in busy:
                r, c, (x, pre) = busy[n - 1]
                rows += self._score(c, x, pre)
                if c == k - 1:
                    last = self.stages[-1]
                    ttnn.synchronize_device(last.mesh_device)
                    logits.append(last._logits(rows))  # read now: nothing allocated here may outlive a replay
                    rows = []
                self.states[n - 1].advance(self.hosts[n - 1][c].length)
            # carry: boundary by boundary in reverse, each drains its receiving stage, so it lands after that
            # stage's replay. A stage advances right after its own outgoing carry and before the carry into it:
            # the delta carry reads the sender's chunk window at its start and requires the receiver to have reached
            # the same start (advancing at issue, as this loop did before the delta crossings,
            # put the sender a chunk ahead), and advance() clears the selection the carry into it delivers. A
            # request's first chunk resets the receiving stage's state first (its previous request is done there)
            for b in reversed(range(n - 1)):
                if b in busy:
                    _, c, (x, pre) = busy[b]
                    if c == 0:
                        self._reset(b + 1)
                    self.states[b].selection = dict(self.selection[b][c])
                    self._hand_over(b, x, pre, timed=False)
                    self.states[b].advance(self.hosts[b][c].length)
            for s in busy:
                ttnn.synchronize_device(self.stages[s].mesh_device)
            wave_s.append(time.perf_counter() - t0)
        total = time.perf_counter() - t_start
        return {"wave_s": wave_s, "total_s": total, "logits": logits, "items": len(items), "waves": waves}

    def release(self) -> None:
        for per_stage in self.controllers:
            for controller in per_stage:
                if controller is not None:
                    controller.release()
        self.controllers = [[None] * self.chunks for _ in self.stages]
        logger.info("traced pipeline: captures released")
