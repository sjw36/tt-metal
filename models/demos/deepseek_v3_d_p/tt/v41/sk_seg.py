# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The phase framework's segments in the model.

``V41_SK_SEG=b``: segment B without ``SkOut``. The FFN site's
``SkSplit`` (the norm, the FP8 QDQ, the 64-row tile) and the route program ``SkTopk`` run as the two phases of ONE
program a chip (``sk_phase.run_phases``, the kernels ``seg_p1_*``; the split's semaphores at [0, 3), the
router's at [3, 9), the barrier 9 and 10; the router's CBs after the split's through ``TOPK_CB_MAP``), in place of the
two programs. The split's call is deferred: at the FFN site ``SkSplit.__call__`` builds its pieces (its outputs are
allocated there) and keeps them here (:func:`pend_split`), returning the outputs as before; the router's call
(``SkTopk.__call__``) finds the pending split whose ``h`` is its ``logits`` (the same buffer: TtMoe's ``view`` and
``squeeze`` are views) and runs the segment (:func:`run_b`). Nothing between the two calls reads the split's outputs on
the device: the sublayer's norm passes ``h`` through (``prenormed``), ``TtV41Moe`` takes the split's ``q`` by id
(``take_qdq``) and hands it to the router (``pending_xq``), and ``hc_post`` reads ``post`` / ``comb`` after the MoE.
Default off: without the switch neither class changes.

``V41_SK_SEG_CHECK=<n>``: the first ``n`` composed calls of each router also run the two standalone programs on the
same inputs and log the words differing on every output (sixteen), eager steps only (a host read)."""

import os

SK_SEG = frozenset(p for p in os.environ.get("V41_SK_SEG", "").split(",") if p)
assert SK_SEG <= {"b"}, SK_SEG
SEG_B = "b" in SK_SEG
CHECK = int(os.environ.get("V41_SK_SEG_CHECK", "0") or 0)
# test_sk_p1: the router's CBs after the split's 0..36: the router cores' 17 (0..15, 27) and the shared rows'
# 11 (16..26), the latter on their own cores, so both start at 37; the semaphore windows and the barrier pair
TOPK_CB_MAP = {i: 37 + j for j, i in enumerate(list(range(16)) + [27])}
TOPK_CB_MAP.update({i: 37 + (i - 16) for i in range(16, 27)})
SPLIT_SEMS, TOPK_SEMS, SEM_BAR = 0, 3, 9
SEGMENT = "p1"  # the generated kernels seg_p1_<group>_<risc>.cpp, unchanged
_PENDING = []  # [(SplitPieces, x, pre_prev)]: FFN-site splits whose program has not run yet
_LOGGED = set()  # ids of the routers that logged their first composed call


def pend_split(pieces, x, pre_prev) -> None:
    """The FFN site's split, deferred to its router's call (its outputs are allocated, not written)."""
    assert not _PENDING, "V41_SK_SEG=b: a deferred split was never composed (its consumer did not reach the router)"
    _PENDING.append((pieces, x, pre_prev))


def take_split(logits):
    """The pending split whose ``h`` is ``logits`` (the same device buffer), or None."""
    for k, (ps, _, _) in enumerate(_PENDING):
        h = ps.outputs[3]
        if h.buffer_address() == logits.buffer_address() and tuple(h.padded_shape)[-2:] == tuple(logits.padded_shape)[-2:]:
            return _PENDING.pop(k)
    return None


def run_b(topk, entry, logits, padding_config):
    """Segment B without SkOut: the pending split's pieces then the router's as one program; the router's outputs."""
    import ttnn
    from loguru import logger

    from models.demos.deepseek_v3_d_p.tt.v41.sk_phase import run_phases

    ps, x, pre_prev = entry
    sk = ps.split
    assert getattr(ps, "sem_base", 0) == SPLIT_SEMS, ps.sem_base
    assert sk._node(0, 0)[1:] == topk._node(0, 0)[1:] and sk.tp == topk.TP and sk.rows == topk.sp, "one stage mesh a segment"
    pt = topk._pieces(logits, padding_config, cb_map=TOPK_CB_MAP, sem_base=TOPK_SEMS)
    run_phases([ps, pt], SEGMENT, sk.mesh, sk.rows, sk.tp, sk._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
    if id(topk) not in _LOGGED:
        _LOGGED.add(id(topk))
        layer = int(getattr(getattr(topk.route, "_plan", None), "layer", -1))
        logger.info(f"V41_SK_SEG b: the FFN split and the route program as one program ({SEGMENT}), layer {layer}, "
                    f"{sk.n_cores + sk.NCN} split cores, {topk.n} router cores, CB map {min(TOPK_CB_MAP.values())}..{max(TOPK_CB_MAP.values())}")
    n = topk.__dict__.get("_seg_checked", 0)
    if n < CHECK:
        topk._seg_checked = n + 1
        _check(topk, sk, ps, pt, x, pre_prev, padding_config, n)
    return pt.outputs


NAMES = ["pre", "post", "comb", "h", "q", "weights", "indices", "virtual", "offsets", "totals", "region", "vrm", "vg", "wgt", "xg", "sp"]


def _check(topk, sk, ps, pt, x, pre_prev, padding_config, call) -> None:
    """The two standalone programs on the segment's inputs, every output against the segment's, word for word
    (comparison; the 64-row outputs on their written tile row 0)."""
    import ttnn
    from loguru import logger

    from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe

    assert not sk_moe.SEL, "V41_SK_SEG_CHECK with V41_SKM_SEL: the reference call would keep its indices too"
    saved = (getattr(topk, "rm_out", None), getattr(topk, "out", None), topk.calls)
    ro = list(sk(x, pre_prev, standalone=True))
    topk.pending_xq = ro[4]
    rt = topk(ro[3], padding_config=padding_config, standalone=True)
    ref = ro + list(rt[:3]) + list(rt[3]) + [u for u in topk.rm_out if u is not None] + list(topk.out)
    topk.rm_out, topk.out, topk.calls = saved
    seg = list(ps.outputs) + list(pt.outputs[:3]) + list(pt.outputs[3]) + [u for u in pt.extra if u is not None]
    assert len(ref) == len(seg) == len(NAMES), (len(ref), len(seg))

    def chips(t, j):
        rows = int(t.padded_shape[-2])
        if j < 5:  # a 64-row split output has its tile row 0 written only
            return [ttnn.to_torch(d).reshape(rows, -1)[: min(rows, 32)].reshape(-1) for d in ttnn.get_device_tensors(t)]
        return [ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(t)]

    words = {}
    for j, (a, b) in enumerate(zip(ref, seg)):
        words[NAMES[j]] = sum(int((p != q).sum()) for p, q in zip(chips(a, j), chips(b, j)))
    layer = int(getattr(getattr(topk.route, "_plan", None), "layer", -1))
    logger.info(f"V41_SK_SEG check layer {layer} call {call}: words differing (segment against the two programs) {words}")
    for t in ref:
        ttnn.deallocate(t)
