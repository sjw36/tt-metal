# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The wo_a overlap's host side: the ``wpf`` phase's pieces, a reader phase that
segment C's last core-local step runs (the segment ``cw``: the FFN, the tail, ``wpf``), reading the next program's SkOut
weights (``cb_w``: the owner's ``wo_a`` column and its ``wo_b`` units) into that program's ``cb_w`` place in the arena and
tagging it (kernels/phase/sk_wpf_reader.hpp); SkOut built with ``wres_tag`` (sk_attn.py) then skips its reads where the
tag matches its write pointer. Arena form only (both programs' one host CB at one base)."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41 import sk_phase
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import NONE, W_TILE


def arena_extents(piece) -> list:
    """``piece``'s CB extents as ``sk_phase.arena_tables`` lays them: [(base, end, cores, indices)], offsets in bytes
    from the arena's base, chip-wide (a spec's base is the same on every core it reaches)."""
    top, out = 0, []
    for s in piece.cb_specs:
        top = -(-top // sk_phase.ARENA_ALIGN) * sk_phase.ARENA_ALIGN
        out.append((top, top + int(s["total"]), sk_phase._cores_of(s["cores"]), list(s["idx"])))
        top += int(s["total"])
    return out


class WpfPieces:
    """The ``wpf`` phase's pieces in the composer's form (``sk_phase.run_phases``): one role ``wpf``, a reader header
    only (the writer's and the compute's lists empty; the compute config is the tail's, for the group's merge), the same
    runtime lists on every chip, no CB, no semaphore, no connection."""

    def __init__(self, cores, ct, rd, compute_cfg, io):
        self.roles = {"wpf": {"cores": sk_phase._rect_set(sorted(cores)),
                              "reader": ("sk_wpf_reader", ct, ttnn.ReaderConfigDescriptor()),
                              "writer": ("none", [], ttnn.WriterConfigDescriptor()),
                              "compute": ("none", [], compute_cfg)}}
        self._rt = {"wpf": {"reader": dict(rd), "writer": {c: [] for c in rd}, "compute": {c: [] for c in rd}}}
        self.cbs, self.cb_specs, self.sems, self.sem_base = [], [], [], 0
        self.io, self.outputs = list(io), ()

    def order(self):
        return ["wpf"]

    def sem_descs(self):
        return []

    def rt(self, r, col):
        return self._rt


class WpfPlan:
    """Which cores prefetch, from where, to where. ``po``: a SkOut piece of the consuming program (its layout and its
    per-core reader words; the chip-invariant ones are used: the two weights' addresses, g, the column, the units),
    ``ptl``: the tail piece of the producing program (its arena extents), ``tail``: its SkMoeTail (the SP hub),
    ``tag_addr``: the tag (a global semaphore over the cores). A core is left out (it reads its own weights, its tag
    stays 0) when its read range [OFF, OFF + W) meets the tail's cb_info extent (the tail hub multicasts it to every core
    at the tail's start, possibly after an idle core has passed its boundary), or, on the tail hub and the SP hub (whose
    L1 the others still read after the hub's kernel ends), any tail extent of that core."""

    def __init__(self, sko, po, ptl, tail, tag_addr: int, tail_hub=(0, 0)):
        tp = sko.tp
        ct_out = po.roles["out"]["reader"][1]
        cbw = ct_out[1]  # sk_out_reader's compile-time word 1
        ext_b = arena_extents(po)
        off, cbw_end, _, _ = next(e for e in ext_b if cbw in e[3])
        self.off, self.cbw_bytes = off, cbw_end - off
        trole = "tail" if "tail" in ptl.roles else next(iter(ptl.roles))
        info = ptl.roles[trole]["reader"][1][7]  # sk_tail_reader's compile-time word 7: cb_info
        ext_t = arena_extents(ptl)
        hubs = {tuple(tail_hub), (tail.sp_logical.x, tail.sp_logical.y)}
        nb_arg = 28 + 3 * tp  # sk_out_reader's n_b word
        rd_out = po.rt(0, 0)["out"]["reader"]
        self.rd, self.dropped, self.none = {}, {}, []
        total = 0
        for core, a in sorted(rd_out.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            a_col, n_b = int(a[18]), int(a[nb_arg])
            units = [int(j) for j in a[nb_arg + 1: nb_arg + 1 + n_b]]
            nblk = (sko.NBA if a_col != NONE else 0) + n_b * sko.NBB
            if nblk == 0:
                self.none.append(core)
                continue
            w = nblk * sko.BLK * W_TILE
            assert w <= self.cbw_bytes, (core, w, self.cbw_bytes)
            lo, hi = off, off + w
            clash = [(e[0], e[1], e[3]) for e in ext_t if core in e[2] and e[0] < hi and lo < e[1] and (core in hubs or info in e[3])]
            if clash:
                self.dropped[core] = clash
                continue
            self.rd[core] = [int(a[1]), int(a[2]), int(a[17]), a_col, n_b] + units
            total += w
        self.bytes_a_chip = total
        wa, wb = sko.ws
        self.ct = [sko.KA, sko.NA, sko.KB, sko.NB, sko.BLK, W_TILE, sko.col[0], sko.col[1], off, int(tag_addr)]
        for t in (wa, wb):
            self.ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        self.compute_cfg = ptl.roles[trole]["compute"][2]
        self.io = [wa, wb]
        self.summary = {"off": off, "cb_w": self.cbw_bytes, "cores": len(self.rd), "bytes_a_chip": total,
                        "no_reads": [list(c) for c in self.none], "dropped": {f"{c[0]},{c[1]}": [[x[0], x[1], x[2]] for x in v] for c, v in self.dropped.items()},
                        "tail_extents": [[e[0], e[1], e[3], len(e[2])] for e in ext_t]}

    def pieces(self) -> WpfPieces:
        return WpfPieces(list(self.rd), self.ct, self.rd, self.compute_cfg, self.io)
