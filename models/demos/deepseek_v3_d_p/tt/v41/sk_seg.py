# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The phase framework's segments in the model.

``V41_SK_SEG=b1``: segment B without ``SkOut``.
``V41_SK_SEG=b``: segment B whole:
the attention site's ``SkOut`` with its hc_post epilogue (:func:`pend_out` at its call, its ``y`` and ``streams``
allocated, not written), then the FFN split on those streams, then the route program, as the three phases of one program
(the kernels ``seg_p2_*``). The split's call finds the pending SkOut by its input buffer (:func:`take_out`). The form b1: The FFN site's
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
assert SK_SEG <= {"b", "b1"} and len(SK_SEG) <= 1, SK_SEG
SEG_B = bool(SK_SEG)  # a segment B of either form: the FFN split deferred to the router's call
WITH_OUT = "b" in SK_SEG  # SkOut's call deferred too, segment B whole
CHECK = int(os.environ.get("V41_SK_SEG_CHECK", "0") or 0)
# ``V41_SK_CBS=arena`` composes a segment on ONE host CB, the
# arena (index 63 over the program's cores, sized by the largest phase), every other index a phase's OWN (no cb_map): the
# kernels write each phase's extents into their cb_interface at every boundary from a per-core table in the runtime
# arguments and the compute threads take the formats from it (kernels/phase/seg_table.hpp, skp_fmt.hpp's shims;
# sk_phase.run_phases builds the tables). Default ``pool``: the CB pool, the maps below.
CBS = os.environ.get("V41_SK_CBS", "pool")
assert CBS in ("pool", "arena"), CBS
ARENA = CBS == "arena"
# With the arena, the CB tables as COMMON runtime arguments (one copy a kernel group in the
# kernel config ring instead of one a core; the kernels built with -DSK_ARENA_CRTA)
CRTA = ARENA and os.environ.get("V41_SK_CRTA", "0") == "1"
if WITH_OUT:
    # test_sk_p2: SkOut's 24 CBs on 37..57 (its hdr on 25), the split's 0..36 as they are, the router's and
    # the shared rows' named onto SkOut's where the pool joins them (the comment of test_sk_p2 has each join); the
    # windows SkOut [0, 5), the split [6, 9), the router [0, 6) (two phases apart: zeroed), the barrier 9 and 10;
    # SkOut's hub on the idle core 58 = (10, 4)
    OUT_CB_MAP = {0: 37, 1: 38, 2: 39, 3: 40, 4: 41, 5: 42, 6: 43, 7: 44, 8: 45, 9: 46, 10: 47, 11: 48, 12: 49, 13: 50,
                  16: 51, 17: 52, 18: 53, 19: 54, 20: 55, 21: 25, 22: 56, 23: 57}
    TOPK_CB_MAP = {14: 54, 7: 39, 8: 37, 13: 40, 12: 53, 0: 41, 1: 42, 11: 43, 2: 17, 3: 18, 15: 25, 9: 58, 10: 59, 4: 60, 5: 61, 6: 62, 27: 63}
    TOPK_CB_MAP.update({21: 37, 17: 38, 16: 39, 20: 40, 19: 49, 23: 50, 24: 52, 25: 44, 26: 45, 22: 25, 18: 61})
    OUT_SEMS, SPLIT_SEMS, TOPK_SEMS, SEM_BAR = 0, 6, 0, 9
    OUT_HUB = 58
    SEGMENT = "p2"  # the generated kernels seg_p2_<group>_<risc>.cpp
    if ARENA:  # every phase on its own indices
        OUT_CB_MAP = TOPK_CB_MAP = None
else:
    # test_sk_p1: the router's CBs after the split's 0..36: the router cores' 17 (0..15, 27) and the shared rows'
    # 11 (16..26), the latter on their own cores, so both start at 37; the semaphore windows and the barrier pair
    OUT_CB_MAP = None
    TOPK_CB_MAP = {i: 37 + j for j, i in enumerate(list(range(16)) + [27])}
    TOPK_CB_MAP.update({i: 37 + (i - 16) for i in range(16, 27)})
    OUT_SEMS, SPLIT_SEMS, TOPK_SEMS, SEM_BAR = 0, 0, 3, 9
    OUT_HUB = 0
    SEGMENT = "p1"  # the generated kernels seg_p1_<group>_<risc>.cpp, unchanged
    if ARENA:
        TOPK_CB_MAP = None
_PENDING = []  # [(SplitPieces, x, pre_prev)]: FFN-site splits whose program has not run yet
_PENDING_OUT = []  # [(SkOut, OutPieces, o, post)]: attention SkOuts whose program has not run yet
_LOGGED = set()  # ids of the routers that logged their first composed call


def pend_out(sk, pieces, o, post) -> None:
    """the attention site's SkOut (with its hc_post epilogue), deferred to the router's call of the same layer;
    its ``y`` and ``streams`` are allocated, not written."""
    assert not _PENDING_OUT, "V41_SK_SEG=b: a deferred SkOut was never composed (the layer's router was not reached)"
    _PENDING_OUT.append((sk, pieces, o, post))


def take_out(x):
    """The pending SkOut whose ``streams`` is ``x`` (the same device buffer: the FFN split's input), or None."""
    for k, (_, po, _, _) in enumerate(_PENDING_OUT):
        st = po.outputs[1]
        if st.buffer_address() == x.buffer_address():
            return _PENDING_OUT.pop(k)
    return None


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
    oe = None
    if WITH_OUT:  # the attention's SkOut whose streams the split reads is the first phase
        oe = take_out(x)
        assert oe is not None, "V41_SK_SEG=b: the FFN split's input is not a deferred SkOut's streams"
        sko, po, o, post = oe
        assert getattr(po, "sem_base", 0) == OUT_SEMS, po.sem_base
        phases = [po, ps, pt]
    else:
        phases = [ps, pt]
    run_phases(phases, SEGMENT, sk.mesh, sk.rows, sk.tp, sk._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEM_BAR)
    if id(topk) not in _LOGGED:
        _LOGGED.add(id(topk))
        layer = int(getattr(getattr(topk.route, "_plan", None), "layer", -1))
        what = "SkOut, the FFN split and the route program" if WITH_OUT else "the FFN split and the route program"
        cbs = f"the arena, {run_phases.last_pool.get('arena')} B" if ARENA else f"CB map {min(TOPK_CB_MAP.values())}..{max(TOPK_CB_MAP.values())}"
        logger.info(f"V41_SK_SEG {'b' if WITH_OUT else 'b1'}: {what} as one program ({SEGMENT}), layer {layer}, "
                    f"{sk.n_cores + sk.NCN} split cores, {topk.n} router cores, {cbs}")
    n = topk.__dict__.get("_seg_checked", 0)
    if n < CHECK:
        topk._seg_checked = n + 1
        _check(topk, sk, ps, pt, x, pre_prev, padding_config, n, oe)
    return pt.outputs


NAMES = ["pre", "post", "comb", "h", "q", "weights", "indices", "virtual", "offsets", "totals", "region", "vrm", "vg", "wgt", "xg", "sp"]
NAMES_OUT = ["y", "streams"]  # SkOut's two, ahead of the sixteen


def _check(topk, sk, ps, pt, x, pre_prev, padding_config, call, oe=None) -> None:
    """The standalone programs on the segment's inputs, every output against the segment's, word for word
    (the 64-row outputs on their written tile row 0). With ``oe`` SkOut's standalone
    program runs first and the split's reference reads its streams."""
    import ttnn
    from loguru import logger

    from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe

    assert not sk_moe.SEL, "V41_SK_SEG_CHECK with V41_SKM_SEL: the reference call would keep its indices too"
    saved = (getattr(topk, "rm_out", None), getattr(topk, "out", None), topk.calls)
    names, ref, seg, nsplit0 = list(NAMES), [], [], 0
    xr = x
    if oe is not None:
        sko, po, o, post = oe
        y0, st0 = sko(o, post=post, standalone=True)
        ref += [y0, st0]
        seg += [po.outputs[0], po.outputs[1]]
        names = NAMES_OUT + names
        nsplit0 = 2
        xr = st0
    ro = list(sk(xr, pre_prev, standalone=True))
    topk.pending_xq = ro[4]
    rt = topk(ro[3], padding_config=padding_config, standalone=True)
    ref += ro + list(rt[:3]) + list(rt[3]) + [u for u in topk.rm_out if u is not None] + list(topk.out)
    topk.rm_out, topk.out, topk.calls = saved
    seg += list(ps.outputs) + list(pt.outputs[:3]) + list(pt.outputs[3]) + [u for u in pt.extra if u is not None]
    assert len(ref) == len(seg) == len(names), (len(ref), len(seg))

    def chips(t, j):
        rows = int(t.padded_shape[-2])
        if nsplit0 <= j < nsplit0 + 5:  # a 64-row split output has its tile row 0 written only
            return [ttnn.to_torch(d).reshape(rows, -1)[: min(rows, 32)].reshape(-1) for d in ttnn.get_device_tensors(t)]
        return [ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(t)]

    words = {}
    for j, (a, b) in enumerate(zip(ref, seg)):
        words[names[j]] = sum(int((p != q).sum()) for p, q in zip(chips(a, j), chips(b, j)))
    layer = int(getattr(getattr(topk.route, "_plan", None), "layer", -1))
    logger.info(f"V41_SK_SEG check layer {layer} call {call}: words differing (segment against the two programs) {words}")
    for t in ref:
        ttnn.deallocate(t)
