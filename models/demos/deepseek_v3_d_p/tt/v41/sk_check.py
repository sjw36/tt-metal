# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Eager against traced, in the model, for the stage-kernel programs.

``V41_SK_TRACECHECK=1``: every call of a wrapped program copies its inputs and outputs into buffers kept per
microbatch (allocated at its first eager step, so before any capture; the copies are in the capture too). After the
run, :func:`report` re-runs the program eagerly on each kept input and compares the result with the kept output, word
for word (eager against the last traced replay, on the same input), and, where a reference is given, the reference
on the same input against the kept output. The decode test calls :func:`report` after its replays."""

import os

import ttnn

TRACECHECK = os.environ.get("V41_SK_TRACECHECK", "0") == "1"
MICRO = int(os.environ.get("V41_PP4_MICROBATCHES", 4))
_ENTRIES = []


class _Entry:
    def __init__(self, label, index, fn, ref):
        self.label, self.index, self.fn, self.ref = label, index, fn, ref
        self.calls = 0
        self.bufs = {}  # microbatch -> (inputs, outputs)


def _dram(t):
    mc = t.memory_config()
    assert not mc.is_sharded(), mc
    return t if mc.buffer_type == ttnn.BufferType.DRAM else ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)


def _like(t):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(t.shape)), t.dtype, t.layout, t.device(), ttnn.DRAM_MEMORY_CONFIG
    )


def _flat(outs):
    return list(outs) if isinstance(outs, (tuple, list)) else [outs]


def run(owner, label, fn, inputs, ref=None):
    """``fn(*inputs)``; with ``V41_SK_TRACECHECK=1`` the call's inputs and outputs are kept for :func:`report`."""
    outs = fn(*inputs)
    if not TRACECHECK:
        return outs
    key = f"_sk_tc_{label}"
    e = owner.__dict__.get(key)
    if e is None:
        e = _Entry(label, sum(1 for x in _ENTRIES if x.label == label), fn, ref)
        owner.__dict__[key] = e
        _ENTRIES.append(e)
    m = e.calls % MICRO
    if e.calls < MICRO:
        e.bufs[m] = ([_like(t) for t in inputs], [_like(t) for t in _flat(outs)])
    e.calls += 1
    if e.calls == 1:
        e.in_mc = [t.memory_config() for t in inputs]
    ins_b, outs_b = e.bufs[m]
    for s, d in zip(inputs, ins_b):
        ttnn.copy(_dram(s), d)
    for s, d in zip(_flat(outs), outs_b):
        ttnn.copy(_dram(s), d)
    return outs


def _diff(a_list, b_list):
    """Per output, per chip: (words differing, max abs, rows differing)."""
    res = []
    for a_t, b_t in zip(a_list, b_list):
        per = []
        for da, db in zip(ttnn.get_device_tensors(a_t), ttnn.get_device_tensors(b_t)):
            ta = ttnn.to_torch(da).float().reshape(32, -1)
            tb = ttnn.to_torch(db).float().reshape(32, -1)
            ne = (ta != tb) & ~(ta.isnan() & tb.isnan())
            rows = sorted(set(ne.nonzero()[:, 0].tolist()))
            mx = float((ta - tb).abs().nan_to_num(0.0).max()) if ne.any() else 0.0
            per.append((int(ne.sum()), mx, rows))
        res.append(per)
    return res


def report():
    """Re-run every kept call eagerly; return and log the comparisons."""
    from loguru import logger

    out = []
    for e in _ENTRIES:
        for m in sorted(e.bufs):
            ins_b, outs_b = e.bufs[m]
            ins_b = [ttnn.to_memory_config(t, mc) for t, mc in zip(ins_b, e.in_mc)]
            again = _flat(e.fn(*ins_b))
            d_eager = _diff(outs_b, again)
            d_ref = _diff(outs_b, _flat(e.ref(*ins_b))) if e.ref is not None else None
            n_e = sum(w for per in d_eager for (w, _, _) in per)
            n_r = sum(w for per in d_ref for (w, _, _) in per) if d_ref is not None else None
            rec = {
                "label": e.label,
                "index": e.index,
                "calls": e.calls,
                "microbatch": m,
                "eager_vs_traced_words": n_e,
                "ref_vs_traced_words": n_r,
            }
            if n_e:
                rec["eager_vs_traced"] = d_eager
            if n_r:
                rec["ref_vs_traced"] = d_ref
            logger.info(f"V41_SK_TRACECHECK {rec}")
            out.append(rec)
    return out
