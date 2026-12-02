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
        self.timer = sk_moe.timer_page(device, "ffn") if sk_moe.MOE_TIMERS else None  # stage-kernel-moe
        if self.epx:
            xh = ttnn.CoreRangeSet([ttnn.CoreRange(self.xh_logical, self.xh_logical)])
            self.gsem_xready = ttnn.create_global_semaphore(device, xh, 0)
            self.gsem_xrx = ttnn.create_global_semaphore(device, xh, 0)

    def __call__(self, x_rm, counts, region, gathered, wg, xg=None):
        """``wg``: the SP all-gather of the routing weights, bf16 TILE ``[1, 1, chips * rows, 32]`` (columns ``k < K``
        the weights, the index tiles' layout). Returns bf16 TILE ``[1, 1, 32, hidden]``: row ``16 h + t`` is token
        ``(h, t)``'s sum over this chip's selected experts of weight x output."""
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
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.hidden]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        X_TILE, RM_TILE, W_TILE, ACT_TILE = 2048, 2048, 576, 2048
        cb_x, cb_gate, cb_up, cb_down, cb_act, cb_actf, cb_scr, cb_done, cb_stage = range(9)
        cb_xrm, cb_xt, cb_P, cb_yx, cb_acc, cb_out = 9, 10, 11, 12, 13, 16
        ngu_cores = -(-self.NT_GU // self.tpc)
        full_rows, part = divmod(ngu_cores, self.gx)
        noc = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
        assert full_rows > 0, (ngu_cores, self.gx)
        mc1_y1 = noc(0, full_rows - 1).y
        mc2 = [noc(part - 1, full_rows).x, noc(0, full_rows).y, part] if part > 0 else [0, 0, 0]
        rd, wr, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        allargs = {}
        for c in self.per_core:
            cx, cy = c["xy"]
            rd[cx][cy] = args = (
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
                + [0, 1, 2, 3, 4, 5, c["x_sender"], c["x_first"], mc1_y1]
                + mc2
                + self.waddr
                + [gathered.buffer_address(), wg.buffer_address()]
                + [int(epx and c is self.per_core[self.XH]), 0, xg.buffer_address() if epx else 0]
            )
            if epx and not self.xs:
                args[21] = 0  # no x senders: the x exchange's core writes core 0's row
            wr[cx][cy] = args
            allargs[(cx, cy)] = args
            cm[cx][cy] = [c["ngu"], c["nd_count"], 0 if epx else c["x_sender"]]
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
            + [self.XPAYLOAD]
        )
        wdef = {"defines": [("SKM_TIMER", str(self.timer.buffer_address()))]} if self.timer is not None else {}
        # the reader's stamps (timers) and V41_SK_MOE=...,pre
        rdl = ([("SKM_TIMER", str(self.timer.buffer_address()))] if self.timer is not None else [])
        rdl += [("SKM_PRE", "1")] if "pre" in sk_moe.SK_MOE else []
        rdl += [("SKM_XS", "1")] if self.xs else []
        rdef = {"defines": rdl} if rdl else {}

        def mk(rd, wr, cm):
            return [
                ttnn.KernelDescriptor(
                    kernel_source=f"{_KERNELS}/sk_ep_reader.cpp",
                    core_ranges=self.cores,
                    compile_time_args=ct,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                    **rdef,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=f"{_KERNELS}/sk_ep_writer.cpp",
                    core_ranges=self.cores,
                    compile_time_args=ct,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                    **wdef,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=f"{_KERNELS}/sk_ep_compute.cpp",
                    core_ranges=self.cores,
                    compile_time_args=[cb_x, cb_gate, cb_up, cb_down, cb_act, cb_actf, cb_scr, cb_done, cb_out]
                    + [self.epc, self.E, self.KT, self.NT_GU, self.KD, self.BLK_GU, self.BLK_D, self.probe, self.tpc]
                    + [cb_xrm, cb_xt, self.X_PER_SENDER, self.npass_max, cb_P, cb_yx, cb_acc],
                    runtime_args=cm,
                    config=self.compute,
                ),
            ]

        kernels = mk(rd, wr, cm)

        def cb(index, fmt, pages, page):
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
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.cores, initial_value=0) for i in range(7 if self.xs else 6)]
        if not epx:
            ttnn.generic_op(
                [x_rm, counts, self.table, region, out, gathered, wg],
                ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
            )
            return out
        # epx: a program a chip, the x exchange core's SP rank, partner and fabric connection
        mesh = device
        mrows, mcols = tuple(mesh.shape)
        hx, hy = self.xh_logical.x, self.xh_logical.y
        xh_noc = device.worker_core_from_logical_core(self.xh_logical)
        gready = ttnn.get_global_semaphore_address(self.gsem_xready)
        grx = ttnn.get_global_semaphore_address(self.gsem_xrx)
        node = lambda r, c: mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))  # noqa: E731
        mpd = ttnn.MeshProgramDescriptor()
        base_rd = allargs
        for r in range(mrows):
            for col in range(mcols):
                q = 1 - r
                pn = node(q, col)
                rd2, wr2 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for (cx, cy), a in base_rd.items():
                    a = list(a)
                    a[-2] = r  # this chip's SP rank
                    if (cx, cy) == (hx, hy):
                        a += [gready, grx, int(pn.chip_id), int(pn.mesh_id), int(q > r)]
                    elif self.xs:  # the x hub's and the x row hub's coordinates, the hub's flag
                        xr_noc = device.worker_core_from_logical_core(ttnn.CoreCoord(*self.xr_xy))
                        a += [xh_noc.x, xh_noc.y, xr_noc.x, xr_noc.y, int((cx, cy) == tuple(self.xr_xy))]
                    rd2[cx][cy] = a
                    wr2[cx][cy] = list(a)
                prog = ttnn.ProgramDescriptor(kernels=mk(rd2, wr2, cm), semaphores=sems, cbs=cbs)
                ref = prog.kernels[0].runtime_args[hx][hy]
                me = node(r, col)
                for has in (q > r, q < r):
                    ref.append(int(has))
                    if has:
                        ref.extend(ttnn.setup_fabric_connection(me, pn, 0, prog, self.xh_logical))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([x_rm, counts, self.table, region, out, gathered, wg, xg], mpd)
        return out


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
