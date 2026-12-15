# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""L1 intermediates (to remove the dead writes and evaluate the feasibility of moving intermediates for 'router outputs, xg,
shared partial, expert-FFN output' into L1). Three switches, independent of one another, every one off by default
(the baseline code then runs unchanged):

``V41_L1R_DEADW=1`` (candidate N): the decode programs skip the writes nothing reads. ``SkQKV``'s ``qr`` on a layer
that is not an index source (its only reader is the indexer, ``batch_decode._attention``), its ``kv`` where ``kvw`` /
``kvw16`` write the pool from the same tiles (the baseline's chain that reads ``kv`` then does not run), and the ``y`` of
``SkOut`` and ``SkMoeTail`` when they build the residual streams as their ``hc_post`` epilogue (``V41_SK_MHC=post``:
``TtV41HyperConnections.forward`` then takes the streams and never reads ``y``). The tensors are still allocated (the
programs' arguments do not move); their pages are not written. Refused where a reader of those outputs is on: the
post check (``V41_SK_POST_CHECK``), the MoE tail's check (``V41_SK_MOE_CHECK``), the trace check
(``V41_SK_TRACECHECK``), and without the programs and the epilogue it is written for.

``V41_L1R_VIEW=<n>``: instrumentation only. At ``SkOut``, ``tf`` (the composed router and FFN) and ``SkMoeTail``,
log the L1 allocator's view of the mesh with the call's intermediates allocated: the bytes allocated a bank, the
largest free block, the lowest allocated address (every program's circular buffers must end under it), for the first
``n`` calls of each site eagerly and the first ``n`` calls of each site inside a trace capture
(``V41_SAC_L1VIEW``, ported and extended to the capture).

``V41_L1R_C=<groups>`` (candidate C, a feasibility trial): the named groups of ``tf``'s handoffs as L1-interleaved
tensors in place of DRAM-interleaved; the same kernels, whose TensorAccessors take the bank type from the tensor.
``ffn``: ``xg`` (the router's gathered x, read by the FFN phase), ``sp`` (the shared expert's partial, read by the
tail) and ``SkEpFfn``'s output (read by the tail); ``rt``: the router's handoffs read by JIT kernels only (``virtual``,
the three pages, ``vrm``, ``vg``, ``wgt``). The router's ``weights`` and ``indices`` stay DRAM: ``TtMoe.forward``
copies both to DRAM (``ttnn.to_memory_config``), so in L1 they would add two programs a layer. The tail's DRAM asserts
accept an L1-interleaved tensor under the switch."""

import os

import ttnn

DEADW = os.environ.get("V41_L1R_DEADW", "0") == "1"
VIEW = int(os.environ.get("V41_L1R_VIEW", "0") or 0)
C = frozenset(p for p in os.environ.get("V41_L1R_C", "").split(",") if p)
assert C <= {"ffn", "rt"}, C

if DEADW:
    from models.demos.deepseek_v3_d_p.tt.v41 import sk_post

    assert sk_post.SK_POST, "V41_L1R_DEADW: y is dead only when the epilogue builds the streams (V41_SK_MHC=...,post)"
    for _var in ("V41_SK_POST_CHECK", "V41_SK_MOE_CHECK", "V41_SK_TRACECHECK"):
        assert not int(os.environ.get(_var, "0") or 0), f"V41_L1R_DEADW: {_var} reads the outputs whose writes it drops"
    assert os.environ.get("V41_SK_SEG", "") != "b", "V41_L1R_DEADW: SkOut's deferred segment form is not covered"


def mc(group: str):
    """The memory config of one of C's groups: L1-interleaved when the group is on, else DRAM-interleaved."""
    return ttnn.L1_MEMORY_CONFIG if group in C else ttnn.DRAM_MEMORY_CONFIG


def dram_or_l1(t) -> bool:
    """The tail's input check: DRAM-interleaved, or under ``V41_L1R_C`` L1-interleaved."""
    m = t.memory_config()
    ok = (ttnn.BufferType.DRAM, ttnn.BufferType.L1) if C else (ttnn.BufferType.DRAM,)
    return not m.is_sharded() and m.buffer_type in ok


_SAID: set = set()


def say(what: str) -> None:
    """One line a kind, the first time a switch acts on it."""
    if what not in _SAID:
        _SAID.add(what)
        print(f"V41_L1R {what}")


_CAPTURING = [0]
_N: dict = {}

if VIEW:
    from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController as _Ctl

    _begin, _end = _Ctl.begin_capture, _Ctl.end_capture

    def _begin_capture(self):
        _CAPTURING[0] += 1
        return _begin(self)

    def _end_capture(self):
        _CAPTURING[0] -= 1
        return _end(self)

    _Ctl.begin_capture, _Ctl.end_capture = _begin_capture, _end_capture


def view(mesh, where: str, note: str = "") -> None:
    """``V41_L1R_VIEW``: one line of the L1 allocator's view, the first n calls of the site eager and in a capture."""
    if not VIEW:
        return
    mode = "capture" if _CAPTURING[0] > 0 else "eager"
    k = (where, mode)
    if _N.get(k, 0) >= VIEW:
        return
    _N[k] = _N.get(k, 0) + 1
    try:
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        used = [int(b["address"]) for b in v.block_table if b["allocated"] == "yes"]
        print(
            f"V41_L1R_VIEW {where} {mode} {_N[k]}: allocated {v.total_bytes_allocated_per_bank} B a bank of "
            f"{v.total_bytes_per_bank}, largest free {v.largest_contiguous_bytes_free_per_bank}, lowest allocated "
            f"{min(used) if used else None}, {len(used)} blocks{note}"
        )
    except Exception as e:  # a convenience: its absence is not a fault
        print(f"V41_L1R_VIEW {where} {mode}: unavailable ({type(e).__name__}: {e})")
