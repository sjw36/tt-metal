# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode MoE's routed experts as weighted partials, without the combine (the MoE
segment).

``V41_SK_MOE=...,ep`` (needs ``tail`` and the stationary pipe, ``V41_EP_FFN_READER=pipe``). On the baseline's decode
MoE each chip of a TP column holds the experts of that column, the stationary pipe (``moe_c1.EpFfnDecode``) runs a
chip's selected experts on the column's 32 tokens (rows ``16 h + t``, ``h`` the SP rank) as one x row, and puts each
expert's outputs into the dispatch buffer's region order (bfp8); the ``Combine`` returns every (token, slot) row to
its token's chip, and the tail weights the slots, adds the shared partial and reduce-scatters over TP.

Here the FFN (:class:`SkEpFfn`, kernels ``sk_ep_{reader,compute,writer}.cpp``) multiplies each pass's output by the
pass's routing weights (a row-broadcast weight tile built by the reader from the SP all-gather of the weights) and
sums the passes in fp32: one bf16 tile row a chip, the column's tokens' sum over this chip's experts. The tail
(``SkMoeTail`` with ``ep``) takes this chip's tokens' half of it, receives the SP partner's half for the same tokens
over the fabric (live rows only), adds the shared partial and reduce-scatters over TP as before. The ``Combine`` is
not run. Not bit-identical: no bfp8 rounding of the expert outputs, the weighting in fp32 per chip, two bf16 chip
partials summed per column (the bar of record is book top-1, plan header).

The dispatch still places the x rows (the pipe reads them from the regions); the weights' SP all-gather is a
``ttnn.all_gather`` of the tiled weights here (a later step folds both into the router's program)."""

import os

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41 import l1r  # V41_L1R_C, V41_L1R_VIEW
from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe
from models.demos.deepseek_v3_d_p.tt.v41.ccl import fabric_num_links
from models.demos.deepseek_v3_d_p.tt.v41.layout import SP_AXIS
from models.demos.deepseek_v3_d_p.tt.v41.moe_c1 import EpFfnDecode, PipeRoutedExpert, _accessors

_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_TILE = 32


class SkEpFfn(EpFfnDecode):
    """:class:`EpFfnDecode` in its stationary mode whose output is the chip's weighted partial (module docstring)."""

    OUT_TILE = 2048  # bf16

    def __init__(self, routed, device, hidden: int, epc: int, E: int, rows: int, stationary: tuple):
        super().__init__(routed, device, hidden, epc, E, rows, stationary=stationary)
        self.device = device  # the fabric node ids of the pieces
        self.scr_page += self.gtiles * 2048  # the gathered weight tiles after the index tiles
        # epx: the x exchange's core, the grid's last (no gate / up column, no down column, not a sender)
        self.epx = "epx" in sk_moe.SK_MOE
        self.xs = "xs" in sk_moe.SK_MOE  # the x senders build core 0's x row
        self.XH = self.n_cores - 1
        c = self.per_core[self.XH]
        assert c["ngu"] == self.NONE and c["nd_count"] == 0 and not c["x_sender"], c
        self.xh_logical = ttnn.CoreCoord(self.XH % self.gx, self.XH // self.gx)
        assert 2 * self.KT * 16 * 32 * 2 <= self.KT * 2048, "the send and receive areas fit the core's x CB"
        self.XPAYLOAD = min(8192, int(ttnn.get_tt_fabric_max_payload_size_bytes()))
        # 64 words, core 0's extra stamps (SKM_TIMER_X) after word 32
        self.timer = sk_moe.timer_page(device, "ffn", words=64) if sk_moe.MOE_TIMERS else None
        if self.epx:
            xh = ttnn.CoreRangeSet([ttnn.CoreRange(self.xh_logical, self.xh_logical)])
            self.gsem_xready = ttnn.create_global_semaphore(device, xh, 0)
            self.gsem_xrx = ttnn.create_global_semaphore(device, xh, 0)
        # the FFN's semaphores as global semaphores on its cores: 0 xgo,
        # 1 act, 2 actgo, 3 done, 4 xready, 5 xfree (unused), 6 the xs release, 7 the reader's epoch word
        self.gsem_ffn = [ttnn.create_global_semaphore(device, self.cores, 0) for _ in range(8)]
        self.early_defines = None
        if sk_moe.EARLY:  # the early flag, one word a core of the grid; set by the router's
            # out core (its noc_semaphore_set_multicast over the grid's rectangle), reset by each reader after its wait
            self.gsem_early = ttnn.create_global_semaphore(device, self.cores, 0)
            ea = ttnn.get_global_semaphore_address(self.gsem_early)
            self.early_defines = [("SKM_EARLY", str(ea))] + [(f"SKM_EARLY_{k}", str(v)) for k, v in zip(("X0", "Y0", "X1", "Y1"), self.rect)] + [("SKM_EARLY_N", str(self.n_cores))]
            if sk_moe.EARLYC:  # the flag at the counts; the out core reads the chip's expert table itself
                self.early_defines += [("SKM_EARLYC", "1"), ("SKM_EARLYC_TAB", str(self.table.buffer_address())), ("SKM_EARLYC_EPC", str(self.epc))]

    def _node(self, r, c):
        n = self.device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        return n, int(n.chip_id), int(n.mesh_id)

    def _pieces(self, x_rm, counts, region, gathered, wg, xg=None, cb_map=None, sem_base: int = 0, hub_role: bool = False, sparse_sems: bool = False, early: bool = False):
        """The FFN program's pieces (the phase framework;
        ``SkTopk._pieces`` is the pattern): the one role ``ffn`` on the grid with its three (header, compile-time list,
        config), ``rt(r, col)`` the per-core runtime lists a chip (the SP rank, the x hub's and the x row hub's words
        under ``epx``), ``connections(r, col)`` (the x hub's to its SP partner, link 0, read through the index word
        after its arguments, so a later phase may run on that core), the CBs through ``cb_map`` with their specs for
        the pool, the seven program semaphores at the window ``sem_base`` (the kernels take the ids 0 to 6 relative to
        it: the reader's six runtime ids and its literal 6 are both windowed by SEMO), the io tensors and the output.
        ``defines``: the reader's and the writer's kernel defines (``SKM_XS``, ``SKM_PRE``, the timers), which the
        standalone program passes and which a segment kernel must carry itself (``gen_seg.py``'s ``DEFINES``: the
        composer passes none). ``fidelity_in_kernel``: the compute header pins its matmuls at LoFi
        (kernels/phase/sk_mm_fid.hpp), so a segment's compute kernel may be another phase's fidelity; the standalone
        wrapper passes the kernel's."""
        GA = [ttnn.get_global_semaphore_address(g) for g in self.gsem_ffn]  # the global semaphores' addresses
        assert x_rm.dtype == ttnn.bfloat16 and x_rm.layout == ttnn.ROW_MAJOR_LAYOUT, (x_rm.dtype, x_rm.layout)
        assert gathered.dtype == ttnn.uint16 and gathered.layout == ttnn.TILE_LAYOUT, (gathered.dtype, gathered.layout)
        assert wg.dtype == ttnn.bfloat16 and wg.layout == ttnn.TILE_LAYOUT, (wg.dtype, wg.layout)
        assert int(gathered.shape[-2]) == self.stationary[0] * self.stationary[1], tuple(gathered.shape)
        assert int(wg.padded_shape[-2]) == int(gathered.padded_shape[-2]), (tuple(wg.padded_shape), tuple(gathered.padded_shape))
        epx = xg is not None  # the x row from the router's gathered x and the SP partner's
        assert epx == self.epx, (epx, self.epx)
        if epx:
            assert xg.dtype == ttnn.bfloat16 and xg.layout == ttnn.TILE_LAYOUT, (xg.dtype, xg.layout)
            assert int(xg.padded_shape[-1]) == self.hidden, tuple(xg.padded_shape)
        else:
            assert tuple(x_rm.shape)[-2:] == (self.rows, self.hidden), (tuple(x_rm.shape), self.rows, self.hidden)
        device = x_rm.device()
        m = (lambda i: i) if cb_map is None else (lambda i: cb_map[i])
        out = ttnn.allocate_tensor_on_device(  # V41_L1R_C=ffn: L1-interleaved
            ttnn.Shape([1, 1, _TILE, self.hidden]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, l1r.mc("ffn")
        )
        X_TILE, RM_TILE, W_TILE, ACT_TILE = 2048, 2048, 576, 2048
        cb_x, cb_gate, cb_up, cb_down, cb_act, cb_actf, cb_scr, cb_done, cb_stage = (m(i) for i in range(9))
        cb_xrm, cb_xt, cb_P, cb_yx, cb_acc, cb_out = (m(i) for i in (9, 10, 11, 12, 13, 16))
        ngu_cores = -(-self.NT_GU // self.tpc)
        full_rows, part = divmod(ngu_cores, self.gx)
        noc = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
        assert full_rows > 0, (ngu_cores, self.gx)
        mc1_y1 = noc(0, full_rows - 1).y
        mc2 = [noc(part - 1, full_rows).x, noc(0, full_rows).y, part] if part > 0 else [0, 0, 0]
        allargs, cm = {}, {}
        for c in self.per_core:
            cx, cy = c["xy"]
            args = (
                [
                    x_rm.buffer_address(),
                    counts.buffer_address(),
                    self.table.buffer_address(),
                    region.buffer_address(),
                    out.buffer_address(),
                    c["ngu"],
                    c["nd"][0],
                    c["nd"][1],
                    int(cx == 0 and cy == 0),
                    self.rect[0],
                    self.rect[1],
                ]
                + self.rect
                + GA[:6] + [c["x_sender"], c["x_first"], mc1_y1]  # the six global semaphores' addresses
                + mc2
                + self.waddr
                + [gathered.buffer_address(), wg.buffer_address()]
                + [int(epx and c is self.per_core[self.XH]), 0, xg.buffer_address() if epx else 0]
            )
            if epx and not self.xs:
                args[21] = 0  # no x senders: the x exchange's core writes core 0's row
            allargs[(cx, cy)] = args
            cm[(cx, cy)] = [c["ngu"], c["nd_count"], 0 if epx else c["x_sender"]]
        if epx and self.xs:  # the x senders on cores that read no weights (theirs queue behind their own)
            idle = [c["xy"] for c in self.per_core if c["ngu"] == self.NONE and c["nd_count"] == 0 and c is not self.per_core[self.XH]]
            assert len(idle) > self.X_SENDERS, (len(idle), self.X_SENDERS)
            self.xr_xy = idle[self.X_SENDERS]  # the x row hub, outside the gate / up rectangles
            assert self.xr_xy[1] * self.gx + self.xr_xy[0] >= self.NT_GU, self.xr_xy
            for c in self.per_core:
                allargs[c["xy"]][21] = 0
            for k, xy in enumerate(idle[: self.X_SENDERS]):
                allargs[xy][21], allargs[xy][22] = 1, k * self.X_PER_SENDER
        common = [self.epc, self.E, self.KT, self.NT_GU, self.NGU_FULL, self.KD, self.NT_D, self.ND_FULL]
        ct = (
            [cb_x, cb_gate, cb_up, cb_down, cb_act, cb_actf, cb_scr, cb_done, cb_stage]
            + common
            + [self.BLK_GU, self.BLK_D, self.n_cores, X_TILE, W_TILE, ACT_TILE, self.ACT_SLOTS, self.probe]
            + [self.tpc, self.shard_gu, self.shard_d, self.RING_GU, self.RING_D, self.X_SENDERS, self.X_PER_SENDER]
            + [cb_xrm, cb_xt, self.hidden * 2, self.npass_max, cb_out, self.OUT_TILE]
            + _accessors(x_rm, self.routed.gate_projs[0], self.routed.up_projs[0], self.routed.down_projs[0])
            + _accessors(counts, self.table, region, out)
            + [self.stationary[0], self.stationary[1], cb_P, cb_yx, int(gathered.shape[-1])]
            + _accessors(gathered)
            + _accessors(wg)
            + [int(epx)]
            + _accessors(xg if epx else wg)
            + [self.XPAYLOAD, GA[6], GA[7]]  # the xs release flag and the epoch word
        )
        ct_cm = (
            [cb_x, cb_gate, cb_up, cb_down, cb_act, cb_actf, cb_scr, cb_done, cb_out]
            + [self.epc, self.E, self.KT, self.NT_GU, self.KD, self.BLK_GU, self.BLK_D, self.probe, self.tpc]
            + [cb_xrm, cb_xt, self.X_PER_SENDER, self.npass_max, cb_P, cb_yx, cb_acc]
        )
        wdl = [("SKM_TIMER", str(self.timer.buffer_address()))] if self.timer is not None else []
        # the reader's stamps (timers) and V41_SK_MOE=...,pre
        rdl = ([("SKM_TIMER", str(self.timer.buffer_address()))] if self.timer is not None else [])
        rdl += [("SKM_TIMER_X", "1")] if self.timer is not None else []
        rdl += [("SKM_PRE", "1")] if "pre" in sk_moe.SK_MOE else []
        rdl += [("SKM_XS", "1")] if self.xs else []
        rdl += [("SKM_TBL", "1")] if "tbl" in sk_moe.SK_MOE else []  # the FFN's tables read once a chip
        # the FFN readers' early flag, in segment tf only (``early``): a standalone FFN program (install_sk_ep's
        # warm-up) has no router phase to set it, and its readers would wait on it for ever
        rdl += [("SKM_EARLY", d[1]) for d in (self.early_defines or [])[:1]] if early else []
        rdl += [("SKM_EARLYC", "1")] if early and sk_moe.EARLYC else []
        fmt_of = {}  # (index, cores) -> (format, page) for the pool

        def cb(index, fmt, pages, page):
            fmt_of[(index, str(self.cores))] = (fmt, page)
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=self.cores, format_descriptors=[f])

        bf16, bfp4, f32, u32 = ttnn.bfloat16, ttnn.bfloat4_b, ttnn.float32, ttnn.uint32
        cbs = [
            cb(cb_x, bf16, self.KT, X_TILE),
            cb(cb_gate, bfp4, self.RING_GU * self.BLK_GU * self.tpc, W_TILE),
            cb(cb_up, bfp4, self.RING_GU * self.BLK_GU * self.tpc, W_TILE),
            cb(cb_down, bfp4, self.RING_D * self.BLK_D * 2, W_TILE),
            cb(cb_act, bf16, 2 * self.tpc, ACT_TILE),
            cb(cb_actf, bf16, self.ACT_SLOTS * self.NT_GU, ACT_TILE),
            cb(cb_scr, u32, 1, self.scr_page),
            cb(cb_done, u32, 2, 64),
            cb(cb_stage, bf16, self.NT_GU, ACT_TILE),
            cb(cb_xrm, bf16, 2 * self.X_PER_SENDER, RM_TILE),
            cb(cb_xt, bf16, self.X_PER_SENDER, X_TILE),
            cb(cb_out, bf16, 4, self.OUT_TILE),
            cb(cb_P, bf16, 2, X_TILE),  # the pass's weight tile
            cb(cb_acc, f32, 4, 4096),  # the call's partial between passes
        ]
        triple = {"reader": ("sk_ep_reader", ct, ttnn.ReaderConfigDescriptor()),
                  "writer": ("sk_ep_writer", ct, ttnn.WriterConfigDescriptor()),
                  "compute": ("sk_ep_compute", ct_cm, self.compute)}
        roles = {"ffn": dict(cores=self.cores, **triple)}
        hub_xy = (0, 0)
        if hub_role:  # core 0 as a role of its own, ``ffnh``, so the composer's hub group is that core alone
            hub_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
            roles = {"ffn": dict(cores=sk_moe._cores_but(self.gx, self.gy, hub_xy), **triple), "ffnh": dict(cores=hub_set, **triple)}
        sems = []  # no program semaphores (``self.gsem_ffn``); the sparse sets below are kept for the record
        if False and sparse_sems:
            # a fabric connection takes three program semaphore ids on its core (fabric.cpp's
            # find_available_semaphore_id), so a segment declares each id only where a kernel waits on it or a remote
            # write lands: 0 (xgo) on the gate / up multicast rows, 1 (act), 3 (done) on core 0, 4 (xready) on core 0
            # and the x row hub, 2 (actgo) and 6 (the xs release) everywhere (grid multicasts); 5 (xfree) is read by no
            # kernel and is not declared. The standalone program keeps declaring all of them everywhere.
            rect = lambda x0, y0, x1, y1: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])  # noqa: E731
            core0 = rect(0, 0, 0, 0)
            gu_rows = rect(0, 0, self.gx - 1, full_rows - 1 + (1 if part else 0))
            xready = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))] + (
                [ttnn.CoreRange(ttnn.CoreCoord(*self.xr_xy), ttnn.CoreCoord(*self.xr_xy))] if epx and self.xs else []))
            sems = [(sem_base + 0, gu_rows), (sem_base + 1, core0), (sem_base + 2, self.cores), (sem_base + 3, core0), (sem_base + 4, xready)]
            if self.xs:
                sems.append((sem_base + 6, self.cores))
        hx, hy = self.xh_logical.x, self.xh_logical.y
        xh_noc = device.worker_core_from_logical_core(self.xh_logical)
        gready = ttnn.get_global_semaphore_address(self.gsem_xready) if epx else 0
        grx = ttnn.get_global_semaphore_address(self.gsem_xrx) if epx else 0
        this = self

        def rt(r, col):
            """every kernel's runtime arguments on chip (r, col): {role: {risc: {(x, y): [...]}}}; under epx the SP rank,
            the x hub's partner words (its connection index word follows: the standalone appends it, the composer places
            it) and the x row hub's coordinates"""
            rd2, wr2 = {}, {}
            for (cx, cy), a in allargs.items():
                a = list(a)
                if epx:
                    a[-2] = r  # this chip's SP rank
                    q = 1 - r
                    _, pchip, pmesh = this._node(q, col)
                    if (cx, cy) == (hx, hy):
                        a += [gready, grx, pchip, pmesh, int(q > r)]
                    elif this.xs:  # the x hub's and the x row hub's coordinates, the hub's flag
                        xr_noc = device.worker_core_from_logical_core(ttnn.CoreCoord(*this.xr_xy))
                        a += [xh_noc.x, xh_noc.y, xr_noc.x, xr_noc.y, int((cx, cy) == tuple(this.xr_xy))]
                rd2[(cx, cy)] = a
                wr2[(cx, cy)] = list(a)
            cm2 = {k: list(v) for k, v in cm.items()}
            if hub_role:
                return {"ffn": {"reader": {k: v for k, v in rd2.items() if k != hub_xy}, "writer": {k: v for k, v in wr2.items() if k != hub_xy},
                                "compute": {k: v for k, v in cm2.items() if k != hub_xy}},
                        "ffnh": {"reader": {hub_xy: rd2[hub_xy]}, "writer": {hub_xy: wr2[hub_xy]}, "compute": {hub_xy: cm2[hub_xy]}}}
            return {"ffn": {"reader": rd2, "writer": wr2, "compute": cm2}}

        def connections(r, col):
            """the x hub's fabric connection to its SP partner (link 0), read through the index word after its
            arguments (index_word True): (role, risc, logical core, link, [(has, neighbour node)], True); none without epx"""
            if not epx:
                return []
            q = 1 - r
            pn, _, _ = this._node(q, col)
            return [("ffn", "reader", this.xh_logical, 0, [(q > r, pn if q > r else None), (q < r, pn if q < r else None)], True)]

        io = [x_rm, counts, self.table, region, out, gathered, wg] + ([xg] if epx else [])
        from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import cb_specs_of

        pieces = EpPieces(self, roles, rt, connections, cbs, sems, io, (out,), sem_base)
        pieces.cb_specs = cb_specs_of(cbs, fmt_of)
        pieces.defines = {("ffn", "reader"): rdl, ("ffn", "writer"): wdl}
        pieces.fidelity_in_kernel = {"ffn", "ffnh"}  # kernels/phase/sk_ep_compute.hpp: the matmuls at LoFi whatever the kernel's
        pieces.pinned_fidelity = "lofi"
        return pieces

    def _kernels(self, pieces, rt):
        """The three kernel descriptors of the standalone program from the pieces and one chip's runtime lists."""
        kernels = []
        for risc in ("reader", "writer", "compute"):
            name, ct, config = pieces.roles["ffn"][risc]
            ra = ttnn.RuntimeArgs()
            for (x, y), args in rt["ffn"][risc].items():
                ra[x][y] = list(args)
            dl = pieces.defines.get(("ffn", risc), [])
            kernels.append(ttnn.KernelDescriptor(kernel_source=f"{_KERNELS}/{name}.cpp", core_ranges=pieces.roles["ffn"]["cores"],
                                                 compile_time_args=ct, runtime_args=ra, config=config, **({"defines": dl} if dl else {})))
        return kernels

    def __call__(self, x_rm, counts, region, gathered, wg, xg=None):
        """``wg``: the SP all-gather of the routing weights, bf16 TILE ``[1, 1, chips * rows, 32]`` (columns ``k < K``
        the weights, the index tiles' layout). Returns bf16 TILE ``[1, 1, 32, hidden]``: row ``16 h + t`` is token
        ``(h, t)``'s sum over this chip's selected experts of weight x output. The standalone program from the pieces
        is: without ``epx`` one program for every chip, with it a program a chip (the x exchange core's SP
        rank, partner and fabric connection)."""
        if sk_moe.ONE and sk_moe.TF_PENDING:  # the deferred router call and this one as ONE
            # program, segment tf. A call with no deferred router call (install_sk_ep's warm-up) runs standalone
            from loguru import logger

            from models.demos.deepseek_v3_d_p.tt.v41.sk_phase import run_phases

            assert xg is not None and len(sk_moe.TF_PENDING) == 1, "V41_SK_MOE=one: one deferred router call, with x"
            sk, pt = sk_moe.TF_PENDING.pop()
            assert sk._node(0, 0)[1:] == self._node(0, 0)[1:], "one stage mesh a segment"
            pieces = self._pieces(x_rm, counts, region, gathered, wg, xg, hub_role=True, early=sk_moe.EARLY)
            mrows, mcols = tuple(self.device.shape)
            last = run_phases.__dict__.get("last_pool") or {}
            l1r.view(self.device, "tf", f"; tf's arena at the last call {last.get('arena')} B")  # V41_L1R_VIEW
            try:
                run_phases([pt, pieces], "tf", self.device, mrows, mcols, self._node, hub=ttnn.CoreCoord(0, 0), sem_bar=sk_moe.SEG1_BAR, finish=False)
            finally:
                freed = pt.guard.release()  # the frees skipped while the router call was deferred, now in order
            if not getattr(self, "_one_freed_logged", False):
                self._one_freed_logged = True
                logger.info(f"V41_SK_MOE one: {freed} skipped frees of the deferred call's tensors done after the composed call")
            if not getattr(self, "_one_logged", False):
                self._one_logged = True
                logger.info(f"V41_SK_MOE one{',early' if sk_moe.EARLY else ''}: SkTopk and SkEpFfn as one program (tf), "
                            f"the arena {run_phases.last_pool.get('arena')} B, phases {run_phases.last_pool.get('phase_bytes')}")
            return pieces.outputs[0]
        if sk_moe.SEG1:  # through the composer as segment ca (the hub core 0 its own role)
            from loguru import logger

            from models.demos.deepseek_v3_d_p.tt.v41.sk_phase import run_phases

            assert xg is not None, "V41_SK_MOE=seg: the epx form"
            pieces = self._pieces(x_rm, counts, region, gathered, wg, xg, hub_role=True)
            mrows, mcols = tuple(self.device.shape)
            run_phases([pieces], "ca", self.device, mrows, mcols, self._node, hub=ttnn.CoreCoord(0, 0), sem_bar=sk_moe.SEG1_BAR)
            if not getattr(self, "_seg1_logged", False):
                self._seg1_logged = True
                logger.info(f"V41_SK_MOE seg: SkEpFfn through the composer (ca), the arena {run_phases.last_pool.get('arena')} B")
            return pieces.outputs[0]
        pieces = self._pieces(x_rm, counts, region, gathered, wg, xg)
        sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cores, initial_value=0) for s, cores in pieces.sems]
        if xg is None:
            ttnn.generic_op(pieces.io, ttnn.ProgramDescriptor(kernels=self._kernels(pieces, pieces.rt(0, 0)), semaphores=sems, cbs=pieces.cbs))
            return pieces.outputs[0]
        mrows, mcols = tuple(self.device.shape)
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(mrows):
            for col in range(mcols):
                me, _, _ = self._node(r, col)
                rt = pieces.rt(r, col)
                prog = ttnn.ProgramDescriptor(kernels=self._kernels(pieces, rt), semaphores=sems, cbs=pieces.cbs)
                for role, risc, core, link, dirs, index_word in pieces.connections(r, col):
                    ref = prog.kernels[0].runtime_args[core.x][core.y]
                    if index_word:  # the word after the arguments holds the connection words' index
                        ref.append(len(rt[role][risc][(core.x, core.y)]) + 1)
                    for has, nb in dirs:
                        ref.append(int(has))
                        if has:
                            ref.extend(ttnn.setup_fabric_connection(me, nb, link, prog, core))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op(pieces.io, mpd)
        return pieces.outputs[0]


class EpPieces:
    """What :meth:`SkEpFfn._pieces` returns: ``roles["ffn"]`` = {"cores", "reader": (phase name, compile-time
    list, config), "writer": ..., "compute": ...}; ``rt(r, col)``; ``connections(r, col)``; ``cbs`` (+ ``cb_specs``);
    ``sems`` [(id, cores)]; ``io``; ``outputs``; ``sem_base``; ``defines`` {(role, risc): [(name, value)]};
    ``fidelity_in_kernel``."""

    def __init__(self, ffn, roles, rt, connections, cbs, sems, io, outputs, sem_base):
        self.ffn, self.roles, self.rt, self.connections, self.cbs, self.sems = ffn, roles, rt, connections, cbs, sems
        self.io, self.outputs, self.sem_base = io, outputs, sem_base

    def order(self):
        return [r for r in ("ffn", "ffnh") if r in self.roles]

    def sem_descs(self):
        return list(self.sems)

    def finish(self):
        pass


class SkEpRouted:
    """The MoE's routed expert for ``ep``: :class:`SkEpFfn` on the dispatch buffer, the call's weights (captured at
    the dispatch) gathered over SP; the partial and the gathered index tiles wait in ``pending`` for the tail."""

    def __init__(self, pipe: PipeRoutedExpert, ffn: SkEpFfn, mesh):
        self._pipe, self.ffn, self.mesh = pipe, ffn, mesh
        self.scores = None
        self.x = None  # epx: the router's gathered x, kept past TtMoe's deallocation (sk_keep_x)
        self.pending = None
        self.calls = 0
        self.wg_source = None  # V41_SK_MOE=...,wgx: the router's gathered weights

    def __getattr__(self, name):
        return getattr(self._pipe, name)

    def gather_weights(self, scores):
        T, K = int(scores.shape[-2]), int(scores.shape[-1])
        t = ttnn.to_layout(ttnn.reshape(scores, (1, 1, T, K)), ttnn.TILE_LAYOUT)
        g = ttnn.all_gather(t, dim=2, cluster_axis=SP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG, num_links=fabric_num_links())
        ttnn.deallocate(t)
        return g

    def forward(self, dispatched_buffer, expert_token_counts, expert_region_offsets):
        g, self._pipe.gathered = self._pipe.gathered, None
        assert g is not None, "V41_SK_MOE=ep: the gathered index tiles (StashRoutingSetup)"
        scores, self.scores = self.scores, None
        assert scores is not None, "V41_SK_MOE=ep: the dispatch's weights"
        wg = self.wg_source() if self.wg_source is not None else self.gather_weights(scores)
        xg, self.x = self.x, None
        if self.ffn.epx:
            assert xg is not None, "V41_SK_MOE=epx: the router's gathered x"
        y = self.ffn(dispatched_buffer, expert_token_counts, expert_region_offsets, g, wg, xg=xg)
        ttnn.deallocate(wg)
        if xg is not None:
            ttnn.deallocate(xg, force=True)
        assert self.pending is None, "the previous partial was not consumed by the tail"
        self.pending = (y, g)
        self.calls += 1
        return ttnn.reshape(y, (1, 32, int(y.shape[-1])))  # TtMoe unsqueezes it twice for the combine

    __call__ = forward


class _CaptureScores:
    """The dispatch module, noting the call's weights for :class:`SkEpRouted`."""

    def __init__(self, dispatch, routed: SkEpRouted):
        self._dispatch, self._routed = dispatch, routed

    def __getattr__(self, name):
        return getattr(self._dispatch, name)

    def __call__(self, x, scores, *args, **kwargs):
        self._routed.scores = scores
        if self._routed.ffn.epx:  # no dispatch; the FFN reads x itself (TtMoe frees this placeholder)
            self._routed.x = x
            mesh = self._routed.mesh
            tiny = lambda: ttnn.allocate_tensor_on_device(  # noqa: E731
                ttnn.Shape([1, 1, _TILE, _TILE]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            return tiny(), tiny()  # the buffer and the metadata placeholders (TtMoe logs their shapes)
        return self._dispatch(x, scores, *args, **kwargs)


class _NoCombine:
    """The combine skipped: the routed expert's partial goes to the tail as it is."""

    def __init__(self, combine):
        self._combine = combine

    def __getattr__(self, name):
        return getattr(self._combine, name)

    def __call__(self, expert_outputs, *args, **kwargs):
        return expert_outputs


def install_sk_ep(v41_moe) -> None:
    """``V41_SK_MOE=...,ep`` on a decode MoE, right after the pipe (``install_pipe_ffn``): the FFN program and the
    weights' all-gather are built here on the pipe's L1 (the pipe's rule, moe_c1.install_pipe_ffn), with no selected
    expert. :func:`link_sk_ep` hands the partial to the tail once it is installed."""
    import torch
    from loguru import logger

    moe = v41_moe.moe
    if isinstance(moe.routed_expert, SkEpRouted):
        return
    pipe = moe.routed_expert
    assert isinstance(pipe, PipeRoutedExpert) and pipe.pipe.stationary is not None, "V41_SK_MOE=ep: the stationary pipe"
    p = pipe.pipe
    mesh = moe.mesh_device
    ffn = SkEpFfn(p.routed, mesh, p.hidden, p.epc, p.E, p.rows, stationary=p.stationary)
    routed = SkEpRouted(pipe, ffn, mesh)
    gh, seq = p.stationary
    k = moe.num_experts_per_tok
    rep = ttnn.ReplicateTensorToMesh(mesh)
    dram = ttnn.DRAM_MEMORY_CONFIG
    scores = ttnn.from_torch(torch.zeros(seq, k), device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram, mesh_mapper=rep)
    wg = routed.gather_weights(scores)
    ttnn.deallocate(scores)
    gidx = ttnn.from_torch(torch.full((1, 1, gh * seq, k), p.E, dtype=torch.int32), device=mesh, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, memory_config=dram, mesh_mapper=rep)
    warm = ttnn.from_torch(torch.zeros(p.rows, p.hidden), device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram, mesh_mapper=rep)
    none = ttnn.from_torch(torch.zeros(1, p.E, dtype=torch.int32), device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram, mesh_mapper=rep)
    xg = None
    if ffn.epx:
        xg = ttnn.from_torch(torch.zeros(1, 1, 2 * _TILE, p.hidden), device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=dram, mesh_mapper=rep)
    for t in (ffn(warm, none, none, gidx, wg, xg=xg), warm, none, gidx, wg) + ((xg,) if xg is not None else ()):
        ttnn.deallocate(t)
    if ffn.epx:
        moe.sk_keep_x = True  # TtMoe.forward leaves x to SkEpRouted
    moe.routed_expert = routed
    moe.dispatch_module = _CaptureScores(moe.dispatch_module, routed)
    moe.combine_module = _NoCombine(moe.combine_module)
    logger.info(f"SkEpFfn installed: the weighted partial, no combine (E {p.E}, EPC {p.epc}, stationary {p.stationary})")


def link_sk_ep(v41_moe) -> None:
    """The tail takes the partial (after ``install_sk_moe_tail``)."""
    from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe

    moe = v41_moe.moe
    assert isinstance(moe.routed_expert, SkEpRouted), "V41_SK_MOE=ep: install_sk_ep first"
    assert isinstance(moe.reduce_module, sk_moe.SkTailReduce), "V41_SK_MOE=ep needs tail"
    moe.reduce_module.ep = moe.routed_expert
    moe.reduce_module.ep_esent = moe.routed_expert.ffn.E
