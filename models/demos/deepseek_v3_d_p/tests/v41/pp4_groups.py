# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The served four-microbatch overlap: decode groups ticked one a call (the PP4 generator's TT_V41_PP4_DECODE_GROUPS).

``groups[m][s]`` is group ``m``'s ``StageDecoder`` on stage ``s`` (an
8-slot pool each, the stage's decode MoEs shared), as test_v41_pp4_decode.run_microbatches builds them. Where that
harness runs a whole filled pipeline in one loop, the served engine hands the generator one group's tokens a call,
known only at the call (vLLM samples the previous step's logits on the host), and collects a call's logits later
(vLLM's batch queue, four deep). So:

* ``tick(m, tokens)``: one tick of the harness's queued tick with the read at launch (``V41_PP4_TICK=queued``,
  ``V41_PP4_READ_AT=launch``): stage 0's inputs for group ``m`` staged from ``tokens``, every
  busy stage launched (stage 0 the call's group, stage ``s`` the group that left stage ``s - 1`` the tick before),
  stage 3's logits read enqueued behind its replay, the carries 2->3, 1->2, 0->1 enqueued with no host drain and
  landed in the next stage's decoder of the same group, the next tick's inputs of stages 1 to 3 staged, then every
  busy stage finished: stages 0 to 2 are host bookkeeping, stage 3 waits for its read's event. The group that left
  stage 3 has its logits stored under its ticket. ``tick(None)`` is a flush tick: stage 0 idle.
* ``resolve(ticket)``: the ticket's logits (slot -> fp32 ``[vocab]``), after flush ticks if its group has not left
  stage 3 yet.
* ``drain()``: flush ticks until no group is in flight, then every stage synchronized (before a prefill).
* ``serial_step(m, tokens)``: group ``m``'s step through the four stages serially, each stage synchronized (the
  warm-up's eager steps and capture, as the generator's ``_step``).

**Sampled tickets**:
``tick(m, tokens, sampling)`` with ``sampling`` (slot -> (k, p,
temperature[, generator]), the plugin's device sampling of the call) carries it on the ticket to stage 3's
``prepare``, a tick ahead as every input past stage 0; stage 3's decoder (built with ``sample_on_device``) then
replays its sampled variant and ``resolve`` returns slot -> token id. A ticket without ``sampling`` replays the
logits variant and returns slot -> logits, so host-sampled and device-sampled calls can be in flight together.

The same ops on the same data as the harness's tick (bit-identical to the serial driver there);
only when the host issues them changes. ``records`` holds each tick's host times (``log_every`` ticks are
summarized in one log line).

**The device profiler in a window of ticks**:
``V41_PP4_PROFILE_TICKS=<first>:<count>`` (unset by default: nothing here changes) needs
``TT_METAL_DEVICE_PROFILER=1``. The profiler is on from the device's open, and its per-core DRAM buffers drop markers
once full, so the warm-up, the wave and the ticks before the window fill them and are dropped unread. Before tick
``<first>`` every stage's mesh is synchronized and read once (the discard read: it empties the buffers), then after
each of ticks ``<first>`` to ``<first> + <count> - 1`` again, so each stage's captured step of those ticks is read
whole; nothing else reads. A read drains the pipeline, so the window's ticks are not the served interval: the kernel
times are what it is for. The device log's size after each read is logged, so an extraction can take the window's
bytes alone.
"""

import atexit
import os
import threading
import time
from dataclasses import dataclass, field

from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41 import pp4_decode
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import STAGES

# V41_SKM_SEL_SERVED=<path>: every busy stage's MoE selections after each tick, in
# parts of 128 stage steps (<path>.partNNNN); the stages are synchronized to read them, so that run's tick is not a reading
SEL_SERVED = os.environ.get("V41_SKM_SEL_SERVED", "")

PROFILE_TICKS = os.environ.get("V41_PP4_PROFILE_TICKS")  # "<first>:<count>": the profiler's window; unset: off


@dataclass
class Ticket:
    """One decode call of one group: what the generator hands back for vLLM's deferred readback."""

    seq: int
    group: int
    tokens: dict  # slot -> token
    sampling: dict | None = None  # slot -> (k, p, temperature[, generator]): stage 3 samples; None: its logits
    rows: dict = field(default_factory=dict)  # the call's batch row -> slot
    num_rows: int = 0


def _med(v: list) -> float | None:
    v = sorted(x for x in v if x is not None)
    return round(v[len(v) // 2], 4) if v else None


class DecodeGroups:
    def __init__(self, pipe, groups: list, log_every: int = 256):
        assert pp4_decode.READ == "logits", "the served overlap reads the logits (vLLM samples on the host)"
        self.pipe, self.groups = pipe, groups
        self.meshes = [st.mesh_device for st in pipe.stages]
        self.at: list = [None] * STAGES  # at[s] (s >= 1): the ticket whose inputs sit in stage s's in-buffers
        self.inflight: dict[int, Ticket] = {}  # group -> its ticket in the pipeline
        self.out: dict[int, dict] = {}  # ticket seq -> slot -> logits, once its group left stage 3
        self.seq = 0
        self.lock = threading.RLock()
        self.records: list = []
        self.log_every = log_every
        self.last_end = None
        self.ahead: set = set()  # V41_PP4_LAUNCH=ahead: the stages whose step of the next tick is already launched
        self.counts = {"ticks": 0, "flush": 0, "full": 0}
        self.sel_records: list = []
        self.sel_parts = 0
        if SEL_SERVED:
            atexit.register(self._sel_flush)
        self.profile_window = None
        if PROFILE_TICKS:
            assert os.environ.get("TT_METAL_DEVICE_PROFILER") == "1", "V41_PP4_PROFILE_TICKS needs the device profiler"
            first, count = (int(x) for x in PROFILE_TICKS.split(":"))
            assert first >= 1 and count >= 1, PROFILE_TICKS
            self.profile_window = (first, count)
            logger.info(
                f"PP4 profile window: the device profiler is read before tick {first} and after ticks {first} "
                f"to {first + count - 1}, nothing else"
            )

    def _profile_read(self, what: str) -> None:
        t0 = time.perf_counter()
        for mesh in self.meshes:
            ttnn.synchronize_device(mesh)
        for mesh in self.meshes:
            ttnn.ReadDeviceProfiler(mesh)
        log = os.path.join(os.environ.get("TT_METAL_PROFILER_DIR", ""), ".logs", "profile_log_device.csv")
        size = os.path.getsize(log) if os.path.exists(log) else None
        logger.info(f"PP4 profile window: read {what} in {time.perf_counter() - t0:.2f} s; device log bytes {size}")

    def busy(self) -> bool:
        return any(t is not None for t in self.at[1:])

    # --- the tick ---------------------------------------------------------------------------------------------
    def tick(self, m: int | None, tokens: dict | None = None, sampling: dict | None = None) -> Ticket | None:
        with self.lock:
            return self._tick(m, tokens, sampling)

    @staticmethod
    def _sampling(s: int, ticket: Ticket):
        return ticket.sampling if s == STAGES - 1 else None

    def _tick(self, m, tokens, sampling=None):
        if self.profile_window and self.counts["ticks"] + 1 == self.profile_window[0]:
            self._profile_read(f"before tick {self.counts['ticks'] + 1} (discard)")
        t0 = time.perf_counter()
        gap = None if self.last_end is None else t0 - self.last_end
        busy: dict[int, Ticket] = {}
        ticket = None
        if m is not None:
            assert m not in self.inflight, f"group {m} is already in flight"
            self.seq += 1
            ticket = Ticket(self.seq, m, dict(tokens), None if sampling is None else dict(sampling))
            self.groups[m][0].prepare(ticket.tokens, self._sampling(0, ticket))
            busy[0] = ticket
            self.inflight[m] = ticket
        for s in range(1, STAGES):
            if self.at[s] is not None:
                busy[s] = self.at[s]
        t1 = time.perf_counter()
        for s in sorted(busy):
            if s in self.ahead:  # launched by the last tick (V41_PP4_LAUNCH=ahead)
                continue
            self._launch(s, busy[s])
        self.ahead = set()
        t2 = time.perf_counter()
        for b in reversed(range(STAGES - 1)):
            if b in busy:
                g = busy[b].group
                nxt = self.groups[g][b + 1]
                if not pp4_decode.FABRIC:  # V41_PP4_CARRY=fabric: the steps carry their own crossings
                    recv = self.pipe.carry_decode(b, self.groups[g][b].outb, drain=False)
                    for name, buf in nxt.inb.items():
                        ttnn.copy(recv[name], buf)
                nxt.candidates_in = self.groups[g][b].candidates_out
        t3 = time.perf_counter()
        self.at = [None] + [busy.get(s - 1) for s in range(1, STAGES)]
        for s in range(1, STAGES):
            if self.at[s] is not None:
                self.groups[self.at[s].group][s].prepare(self.at[s].tokens, self._sampling(s, self.at[s]))
        t4 = time.perf_counter()
        draw = None
        for s in sorted(busy):
            got = self.groups[busy[s].group][s].finish()
            if s == STAGES - 1:
                draw = self.groups[busy[s].group][s].last.get("draw_s")
                left = busy[s]
                self.out[left.seq] = got
                self.inflight.pop(left.group, None)
        t5 = time.perf_counter()
        if SEL_SERVED:  # each busy stage's selections, its step waited for, before any launch ahead
            self._sel_record(busy)
        if pp4_decode.LAUNCH == "ahead":  # the next tick's steps of stages 1 to 3, staged above, launched now
            for s in range(1, STAGES):
                if self.at[s] is not None and self.groups[self.at[s].group][s].prepared is not None:
                    self._launch(s, self.at[s])
                    self.ahead.add(s)
            t5 = time.perf_counter()
        self.last_end = t5
        kind = "full" if len(busy) == STAGES else ("flush" if m is None else "part")
        self.counts["ticks"] += 1
        if kind in self.counts:
            self.counts[kind] += 1
        self.records.append(
            {
                "kind": kind,
                "busy": len(busy),
                "gap_s": None if gap is None else round(gap, 4),  # the host's time between ticks (vLLM's own work)
                "prep0_s": round(t1 - t0, 4),
                "launch_s": round(t2 - t1, 4),
                "carries_s": round(t3 - t2, 4),
                "prep_next_s": round(t4 - t3, 4),
                "read_wait_s": round(t5 - t4, 4),  # stage 3's read awaited (the device), and the copy to the host
                "draw_s": draw,  # a sampled ticket's host draw, inside read_wait_s
                "tick_s": round(t5 - t0, 4),
            }
        )
        if self.profile_window:
            first, count = self.profile_window
            if first <= self.counts["ticks"] < first + count:
                self._profile_read(
                    f"after tick {self.counts['ticks']} ({kind}, busy {sorted(busy)}, groups "
                    f"{[busy[s].group for s in sorted(busy)]})"
                )
        if self.log_every and len(self.records) >= self.log_every:
            self.summary()
        return ticket

    def _sel_record(self, busy: dict) -> None:
        """V41_SKM_SEL_SERVED: the busy stages' routers read after their steps (each stage synchronized)."""
        from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe

        for s in sorted(busy):
            dec = self.groups[busy[s].group][s]
            which = dec.sel_idx.get(dec.last.get("variant"))
            if which is None:
                continue
            ttnn.synchronize_device(dec.mesh_device)
            self.sel_records.append(
                {"seq": busy[s].seq, "group": busy[s].group, "stage": s, "tick": self.counts["ticks"] + 1,
                 "t": time.time(), "sel": sk_moe.sel_live(dec.mesh_device, which)}
            )
        if len(self.sel_records) >= 128:
            self._sel_flush()

    def _sel_flush(self) -> None:
        if not self.sel_records:
            return
        import torch

        path = f"{SEL_SERVED}.part{self.sel_parts:04d}"
        torch.save({"records": self.sel_records}, path + ".tmp")
        os.replace(path + ".tmp", path)
        logger.info(f"V41_SKM_SEL_SERVED: {len(self.sel_records)} stage steps to {path}")
        self.sel_records = []
        self.sel_parts += 1

    def _launch(self, s: int, ticket: Ticket) -> None:
        dec = self.groups[ticket.group][s]
        if dec.prepared is None:  # every stage past 0 is staged a tick ahead; this is the fallback
            dec.prepare(ticket.tokens, self._sampling(s, ticket))
        dec.launch()
        if s == STAGES - 1 and pp4_decode.READ_AT != "launch":
            dec._issue_read(dec.captures[dec.prepared_variant].logits)  # the prepared step's variant

    def summary(self) -> None:
        rs, self.records = self.records, []
        full = [r for r in rs if r["kind"] == "full"]
        if not rs:
            return
        keys = ("gap_s", "prep0_s", "launch_s", "carries_s", "prep_next_s", "read_wait_s", "draw_s", "tick_s")
        med = {k: _med([r[k] for r in full]) for k in keys}
        logger.info(
            f"PP4 decode groups: {len(rs)} ticks ({len(full)} full, {sum(r['kind'] == 'flush' for r in rs)} flush, "
            f"{sum(r['kind'] == 'part' for r in rs)} part); full ticks' medians {med}; totals {self.counts}"
        )

    # --- readback, flush, drain -------------------------------------------------------------------------------
    def resolve(self, ticket: Ticket) -> dict:
        with self.lock:
            while ticket.seq not in self.out:
                assert self.busy() or ticket.group in self.inflight, f"ticket {ticket.seq} is nowhere"
                self._tick(None, None)
            return self.out.pop(ticket.seq)

    def drain(self) -> None:
        with self.lock:
            while self.busy():
                self._tick(None, None)
            for mesh in self.meshes:
                ttnn.synchronize_device(mesh)
            self.last_end = None

    # --- a group's serial step (the warm-up) ------------------------------------------------------------------
    def serial_step(self, m: int, tokens: dict, sampling: dict | None = None) -> dict:
        """``sampling``: stage 3's (the sampled variant's eager steps and capture)."""
        with self.lock:
            assert not self.busy(), "serial_step: the pipeline is not drained"
            recv, out = None, None
            g = self.groups[m]
            for s, dec in enumerate(g):
                if s:
                    for name, buf in dec.inb.items() if recv is not None else ():
                        ttnn.copy(recv[name], buf)
                    dec.candidates_in = g[s - 1].candidates_out
                out = dec.decode(tokens, sampling if s == STAGES - 1 else None)
                if s < STAGES - 1:
                    recv = None if pp4_decode.FABRIC else self.pipe.carry_decode(s, dec.outb)
            return out
