# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The mHC site's split as ONE program a chip.

``V41_SK_MHC=split`` replaces, on the decode tile, ``_V41Site.split``'s

    fused_project (K split over 20 cores) -> ttnn.sum (the splits) -> all_gather + ttnn.sum (the TP group, gather)
    -> the rsqrt mix (_stream_mix, coef_rsqrt) -> mhc_split_sinkhorn

(five to six programs a site, two sites a layer) with :class:`SkSplit`, one JIT ``generic_op`` program a chip over the
stage's TP rows (``MeshProgramDescriptor``). Logical core 0 is the hub; cores 1 .. S run ``fused_project``'s reader and
compute unchanged on the same K blocks, and send their partial tile to the hub (``kernels/sk_split_writer.cpp``). The
hub (``kernels/sk_split_hub_{reader,compute}.cpp``, the library's Sinkhorn writer) sums the partials, exchanges the
chip's sum with the TP group's other hubs over the fabric (one 4 KB unicast a peer), adds the four
in chip order, applies the rsqrt mix and runs the Sinkhorn (``mhc_split_sinkhorn_compute.cpp``'s matmul form, its
helpers copied). Outputs: ``pre``, ``post``, ``comb`` as the library op's. Not bit-identical by construction: the
partial and TP sums are exact fp32 adds in a fixed order where the reference uses ``ttnn.sum``."""

import os
import struct

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41 import sk_seg  # V41_SK_SEG=b

SK_MHC = frozenset(p for p in os.environ.get("V41_SK_MHC", "").split(",") if p)
assert SK_MHC <= {"split", "sfpu", "norm", "post", "qdq"}, SK_MHC
assert "qdq" not in SK_MHC or "norm" in SK_MHC, "V41_SK_MHC=qdq is the norm cores' epilogue"
_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
# the hub writer: the library writer (ttnn/cpp/.../mhc_split_sinkhorn/device/kernels/dataflow/writer_mhc_split_sinkhorn.cpp)
# as kernels/sk_split_hub_writer.cpp, the one-phase wrapper of kernels/phase/sk_split_hub_writer.hpp
F_TILE = 4096
_PROJ_BK, _PROJ_X_BLOCKS = 8, 6  # mhc.py's
_GSEMS = {}  # mesh id -> (gsem_ready, gsem_rx): made once, before any capture, shared by every SkSplit of the mesh
# V41_SKZ=all (every SkSplit) or alt (the even-numbered layer pairs of construction: SkSplit k
# zoned when (k // 2) % 2 == 0, so both sites of a layer agree) compiles the kernels with -DSKZ_ZONES, the device
# profiler's zones around each wait and phase (kernels/phase/skz.hpp); unset, the descriptors are the baseline's
SKZ = os.environ.get("V41_SKZ", "")
assert SKZ in ("", "all", "alt"), f"V41_SKZ={SKZ!r}: all or alt"
assert not SKZ or not sk_seg.SEG_B, "V41_SKZ: the standalone SkSplit only (V41_SK_SEG unset)"
_SKZ_N = [0]
# V41_SK_STAT2=1 exchanges the projection's chip sum over the TP group without waiting for
# the norm statistic; the statistic follows in a second round to each chip's head collapse core, which sums the four
# tiles (the hub's sum_tiles) and broadcasts the sum in the hub's place (-DSKSZ_STAT2 in the hub reader and the
# collapse kernels; unset, the descriptors are the baseline's). V41_SK_STAT2_CHECK=<n>: the first n calls of each
# SkSplit (eager) also run a twin without it on the same inputs and compare every output word for word.
STAT2 = os.environ.get("V41_SK_STAT2", "0") == "1"
assert os.environ.get("V41_SK_STAT2", "0") in ("0", "1"), "V41_SK_STAT2: 0 or 1"
assert not STAT2 or ("split" in SK_MHC and "norm" in SK_MHC), "V41_SK_STAT2: the split with the norm (V41_SK_MHC=split,norm)"
assert not STAT2 or not sk_seg.SEG_B, "V41_SK_STAT2: the standalone SkSplit only (V41_SK_SEG unset)"
STAT2_CHECK = int(os.environ.get("V41_SK_STAT2_CHECK", "0") or 0)


def _f32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


class SkSplit:
    def __init__(self, site, timers: bool = False, sfpu=None, norm=None, qdq=False, out_rows=32, stat2=None, twin=False):
        """``norm``: ``(gamma, eps)``, the sublayer norm's full-width weight (a torch vector of n_tp * C) and epsilon;
        then the program also collapses the streams with the previous site's ``pre`` and norms the result:
        ``__call__(x, pre_prev)`` returns ``(pre, post, comb, h)``."""
        self.site, self.mesh = site, site.device
        self.rows, self.tp = tuple(self.mesh.shape)
        assert site.tp_factor == self.tp and site.tp_axis == 1, (site.tp_factor, site.tp_axis)
        fn_T = site.fn_T
        assert fn_T.dtype == ttnn.float32 and fn_T.layout == ttnn.TILE_LAYOUT
        self.K = int(fn_T.padded_shape[-2])
        assert int(fn_T.padded_shape[-1]) == 32 and site.mix_hc < 32, (tuple(fn_T.padded_shape), site.mix_hc)
        self.KT = self.K // 32
        self.BK = max(b for b in range(1, _PROJ_BK + 1) if self.KT % b == 0)
        self.NB = self.KT // self.BK
        grid = self.mesh.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        self.S = min(self.NB, self.gx * self.gy - 1)  # fused_project's splits at one tile row, the hub beside them
        self.n_cores = self.S + 1
        self.norm = norm
        # the norm cores also write the FP8 QDQ of h (``qdq``); ``out_rows`` 64 at the FFN site of the
        # 64-row MoE tile: h (and its QDQ) allocated with 64 rows, tile row 0 written (the only one read: the
        # router's gate and expert-input phases), so the decoder's concat of h to 64 rows goes
        self.qdq, self.out_rows = qdq, out_rows
        assert out_rows in (32, 64) and (norm is not None or not qdq), (out_rows, qdq)
        self.C = self.K // site.n  # a stream's width a chip
        self.NU = 2  # column tiles a collapse core
        self.NCN = (self.C // 32) // self.NU if norm is not None else 0
        assert self.NCN == 0 or (self.C // 32) % self.NU == 0 and self.NCN <= self.S, (self.C, self.NCN, self.S)
        self.cores = ttnn.num_cores_to_corerangeset(self.n_cores + self.NCN, grid, row_wise=True)
        self.cn_coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(self.n_cores, self.n_cores + self.NCN)]
        self.cn = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cn_coords]) if self.NCN else None
        self.gamma = None
        self.E = None
        if self.NCN:  # the ones column, E[c, 0] = 1: a tile's row sums are its product with E
            import torch

            e = torch.zeros(1, 1, 32, 32)
            e[0, 0, :, 0] = 1.0
            self.E = ttnn.from_torch(e, device=self.mesh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        self.hub = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        split_cores = [ttnn.CoreCoord(i % self.gx, i // self.gx) for i in range(1, self.n_cores)]
        self.splits = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in split_cores])
        self.split_coords = split_cores
        self.hub_noc = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        key = id(self.mesh)
        if key not in _GSEMS:
            _GSEMS[key] = (
                ttnn.create_global_semaphore(self.mesh, self.hub, 0),
                ttnn.create_global_semaphore(self.mesh, self.hub, 0),
            )
        self.gsem_ready, self.gsem_rx = _GSEMS[key]
        # the split's three semaphores (sem_p, sem_n / sem_c, sem_k) as
        # global semaphores on its cores, counters their waiters reset; the kernels take the addresses in the id slots
        self.gsem_split = [ttnn.create_global_semaphore(self.mesh, self.cores, 0) for _ in range(3)]
        # the Sinkhorn on the SFPU (mhc_sinkhorn_sfpu.h; V41_SK_MHC=split,sfpu) or in its matmul form (bit-identical)
        self.sfpu = ("sfpu" in SK_MHC) if sfpu is None else bool(sfpu)
        self.zones = not twin and (SKZ == "all" or (SKZ == "alt" and (_SKZ_N[0] // 2) % 2 == 0))
        # form A (V41_SK_STAT2): only with the norm (the collapse cores carry the second round)
        self.stat2 = (STAT2 if stat2 is None else bool(stat2)) and norm is not None
        self.gsem_t = ttnn.create_global_semaphore(self.mesh, self.cores, 0) if self.stat2 else None
        self._twin, self._stat2_checked = None, 0
        if SKZ and not twin:
            from loguru import logger

            logger.info(f"V41_SKZ={SKZ}: SkSplit {_SKZ_N[0]} on mesh {id(self.mesh)} zones {int(self.zones)}")
            _SKZ_N[0] += 1
        self.timer = None
        if timers:
            import torch

            self.timer = ttnn.from_torch(
                torch.zeros(1, 1, 1, 16, dtype=torch.int32),
                device=self.mesh,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )

    def _node(self, r, c):
        n = self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        return n, int(n.chip_id), int(n.mesh_id)

    def _gamma(self):
        """gamma as fp32 tiles a chip: [32, C], every row the chip's slice (built at the first call, eager)."""
        if self.gamma is None:
            import torch

            g = self.norm[0].float().reshape(-1)
            assert g.numel() == self.C * self.tp, (g.numel(), self.C, self.tp)
            self.gamma = ttnn.from_torch(
                g.view(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous(),
                device=self.mesh,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, (self.rows, self.tp), dims=(None, 3)),
            )
        return self.gamma

    def _pieces(self, x, pre_prev=None, sem_base: int = 0, cb_map=None):
        """The program's pieces (the phase framework): per role (``proj`` the K-split cores, ``hub``, ``cn`` the
        collapse cores) and RISC, the phase header's name, its compile-time list, its per-core runtime lists a chip
        (``rt(r, col)``) and its compute config; the CBs; the program semaphore ids (``sem_base`` on); the io tensors and
        the outputs. :meth:`__call__` builds the standalone program from them; ``sk_phase.SplitSegment`` builds one
        program from several."""
        site = self.site
        S0 = sem_base  # the window is unused; the kernels take the global semaphores' addresses (``GA``)
        GA = [ttnn.get_global_semaphore_address(g) for g in self.gsem_split]
        assert x.dtype == ttnn.float32 and x.layout == ttnn.TILE_LAYOUT and not x.memory_config().is_sharded()
        assert tuple(int(d) for d in x.padded_shape) == (1, 1, 32, self.K), (tuple(x.padded_shape), self.K)
        n = site.n
        alloc = lambda w: ttnn.allocate_tensor_on_device(
            ttnn.Shape([32, w]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        pre, post, comb = alloc(n), alloc(n), alloc(n * n)
        NORM = self.norm is not None
        if NORM:
            assert pre_prev is not None and pre_prev.dtype == ttnn.float32 and not pre_prev.memory_config().is_sharded()
            gamma = self._gamma()
            h_out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.out_rows, self.C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            q_out = None
            if self.qdq:
                q_out = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([self.out_rows, self.C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
        fn_T, consts = site.fn_T, site.consts
        # CBs on every core of the program (the same L1 addresses everywhere: the split cores write the hub's cb_p)
        m = (lambda i: i) if cb_map is None else (lambda i: cb_map[i])  # the arena's indices (sk_phase.pool_rank's maps)
        cb_x, cb_xsq, cb_w, cb_const, cb_mix, cb_hi, cb_lo = (m(i) for i in range(7))  # mhc.py's projection
        cb_p, cb_s, cb_t, cb_r, cb_r2, cb_coef, cb_mixes, cb_consts = (m(i) for i in range(8, 16))
        cb_out = m(16)  # mhc.py's _CB_OUT: the projection's partial
        cb_pre, cb_post, cb_comb, cb_ma, cb_mb, cb_rs, cb_recip, cb_tmp, cb_hdr = (m(i) for i in range(17, 26))
        cb_log, cb_skin, cb_skout = (m(i) for i in (26, 27, 28))
        fmt_of = {}  # (index, cores) -> (format, page), what the pool needs and the binding does not read back
        cores_key = str(self.cores)  # every CB of this program is on self.cores

        def page(i, fmt=ttnn.float32, size=F_TILE):
            fmt_of[(i, cores_key)] = (fmt, size)
            return ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=size)

        cb = lambda i, pages: ttnn.CBDescriptor(total_size=pages * F_TILE, core_ranges=self.cores, format_descriptors=[page(i)])
        cbs = [
            ttnn.CBDescriptor(
                total_size=_PROJ_X_BLOCKS * self.BK * F_TILE, core_ranges=self.cores, format_descriptors=[page(cb_x), page(cb_xsq)]
            ),
            cb(cb_w, 2 * self.BK),
            cb(cb_const, 1),
            cb(cb_mix, 1),
            cb(cb_hi, 1),
            cb(cb_lo, 1),
            cb(cb_out, 2),
            cb(cb_p, self.S),
            cb(cb_s, 1),
            cb(cb_t, self.tp),
            cb(cb_r, 1),
            cb(cb_r2, 1),
            cb(cb_coef, 1),
            cb(cb_mixes, 1),
            cb(cb_consts, 8),
            cb(cb_pre, 1),
            cb(cb_post, 1),
            cb(cb_comb, 1),
            cb(cb_ma, 2),
            cb(cb_mb, 2),
            cb(cb_rs, 2),
            cb(cb_recip, 2),
            cb(cb_tmp, 2),
            cb(cb_log, 1),
            cb(cb_skin, 1),
            cb(cb_skout, 1),
            ttnn.CBDescriptor(total_size=3 * 256, core_ranges=self.cores, format_descriptors=[page(cb_hdr, ttnn.uint32, 256)]),
        ]
        # the norm part: the collapse cores reuse the projection's CBs (same pages) and add three bf16 ones
        cb_h, cb_nsb, cb_o = (m(i) for i in (29, 30, 31))
        B_TILE = 2048
        cb_scaler, cb_abs, cb_scale, cb_sbc, cb_q = (m(i) for i in range(32, 37))  # the QDQ epilogue
        qdq_fix = int(os.environ.get("V41_SK_QDQ_FIX", "0"))  # bit 8 = the scale-tile diagnostic, 0 = none
        if NORM and self.qdq:
            for i in (cb_scaler, cb_abs, cb_scale, cb_sbc, cb_q):
                pages = 2
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=pages * B_TILE, core_ranges=self.cores, format_descriptors=[page(i, ttnn.bfloat16, B_TILE)]
                    )
                )
        if NORM:
            for i, pages in ((cb_h, self.NU), (cb_nsb, 1), (cb_o, self.NU)):
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=pages * B_TILE, core_ranges=self.cores, format_descriptors=[page(i, ttnn.bfloat16, B_TILE)]
                    )
                )
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        width = self.K * self.tp
        eps_part = site.norm_eps / self.tp
        # the projection's kernels as fused_project builds them (mhc.py), at one tile row
        proj_compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[cb_xsq] = modes[cb_mix] = ttnn.UnpackToDestMode.UnpackToDestFp32
        proj_compute.unpack_to_dest_mode = modes
        proj_ct = [cb_x, cb_xsq, cb_w, cb_const, cb_mix, cb_hi, cb_lo, cb_out, self.KT, self.BK]
        proj_ct += [_f32(1.0 / width), _f32(eps_part / 32 / self.S)]
        hub_compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        hmodes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (cb_p, cb_t, cb_r2, cb_coef):
            hmodes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        hub_compute.unpack_to_dest_mode = hmodes
        hub_ct = [cb_p, cb_s, cb_t, cb_r, cb_r2, cb_coef, cb_mixes, cb_consts, cb_pre, cb_post, cb_comb]
        hub_ct += [cb_ma, cb_mb, cb_rs, cb_recip, cb_tmp, self.S, self.tp, site.iters, _f32(site.eps)]
        hub_ct += [int(self.sfpu), cb_log, cb_skin, cb_skout]
        rd_ct = [cb_p, cb_s, cb_t, cb_r, cb_coef, cb_consts, cb_hdr, self.S, self.tp, site.mix_hc]
        rd_ct += [int(self.sfpu), cb_comb, cb_log, cb_skin, cb_skout] + acc(consts)
        SCOL = 31
        assert site.mix_hc < SCOL
        rd_ct += [int(NORM), cb_nsb, cb_hi, SCOL, GA[1], self.NCN]
        cn_noc = [self.mesh.worker_core_from_logical_core(c) for c in self.cn_coords]
        cn_xy = [v for c in cn_noc for v in (c.x, c.y)]
        if NORM:
            cn_compute = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
            )
            cmodes = [ttnn.UnpackToDestMode.Default] * 64
            for i in (cb_x, cb_w, cb_p, cb_lo, cb_t):
                cmodes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if self.stat2:  # form A: the head's copies of the second round's tiles, exact fp32 (as the hub's cb_t)
                cmodes[cb_consts] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cn_compute.unpack_to_dest_mode = cmodes
            cn_rd_ct = [cb_x, cb_w, cb_const, cb_t, cb_p, cb_hi, cb_lo, self.C // 32, n, self.NU, self.NCN, SCOL]
            cn_rd_ct += acc(x) + acc(pre_prev) + acc(gamma) + acc(self.E)
            cn_cp_ct = [cb_x, cb_w, cb_h, cb_out, cb_const, cb_mix, cb_p, cb_nsb, cb_lo, cb_t, cb_o, n, self.NU, self.NCN]
            cn_cp_ct += [_f32(1.0 / (self.C * self.tp)), _f32(self.norm[1])]
            cn_cp_ct += [int(self.qdq), cb_scaler, cb_abs, cb_scale, cb_sbc, cb_q]
            cn_cp_ct += [qdq_fix]  # bit 8 the scale-tile diagnostic, 0 = none
            cn_wr_ct = [cb_mix, cb_p, cb_nsb, cb_o, self.NU] + acc(h_out)
            cn_wr_ct += [int(self.qdq), cb_q] + acc(q_out if q_out is not None else h_out)
            cn_wr_ct += [int(bool(qdq_fix & 8)), self.C // 32]  # diagnostic: the scale tiles into q_out's tile row 1
            cn_rd_ct += [int(self.qdq), cb_scaler]
            head = cn_noc[0]
        gready = ttnn.get_global_semaphore_address(self.gsem_ready)
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        timer = self.timer.buffer_address() if self.timer is not None else 0
        h = self.hub_noc
        nb = self.NB
        S_ = self.S
        split_coords, cn_coords, hubxy = self.split_coords, self.cn_coords, h
        norm_t = (gamma, h_out, q_out, head) if NORM else None
        split_io = [x, fn_T, consts, pre, post, comb]
        if NORM:
            split_io += [pre_prev, gamma, h_out] + ([q_out] if q_out is not None else [])
        outputs = (pre, post, comb) if not NORM else ((pre, post, comb, h_out, q_out) if q_out is not None else (pre, post, comb, h_out))
        this = self

        def rt(r, col):
            """every kernel's runtime arguments on chip (r, col): {role: {risc: {(x, y): [...]}}}; the hub reader's list
            ends with the index word of its fabric connection arguments, which the builder appends."""
            peers = []
            for pc in range(this.tp):
                if pc != col:
                    _, chip, mesh = this._node(r, pc)
                    peers += [chip, mesh, int(pc > col)]
            pr, pw, pc_args = {}, {}, {}
            for s, c in enumerate(split_coords):
                nb_start = s * (nb // S_) + min(s, nb % S_)
                nb_count = nb // S_ + (s < nb % S_)
                pr[(c.x, c.y)] = [x.buffer_address(), 0, 1, nb_start, nb_count]
                pw[(c.x, c.y)] = [fn_T.buffer_address(), nb_start, nb_count, s, hubxy.x, hubxy.y, GA[0]]
                pc_args[(c.x, c.y)] = [1, nb_count]
            hr = [consts.buffer_address(), GA[0], col, gready, grx, hubxy.x, hubxy.y, timer] + cn_xy + peers
            out = {
                "proj": {"reader": pr, "writer": pw, "compute": pc_args},
                "hub": {"reader": {(0, 0): hr}, "writer": {(0, 0): [pre.buffer_address(), post.buffer_address(), comb.buffer_address(), 1, 0]},
                        "compute": {(0, 0): []}},
            }
            if NORM:
                cr, cw, cc = {}, {}, {}
                for j, c in enumerate(cn_coords):
                    col0 = j * this.NU
                    cr[(c.x, c.y)] = [x.buffer_address(), pre_prev.buffer_address(), gamma.buffer_address(), col0, int(j == 0), GA[0], GA[1],
                                      this.E.buffer_address(), j, GA[2]] + cn_xy
                    cw[(c.x, c.y)] = [h_out.buffer_address(), col0, j, head.x, head.y, hubxy.x, hubxy.y, int(j == 0), GA[0], GA[1]]
                    cw[(c.x, c.y)] = cw[(c.x, c.y)] + ([q_out.buffer_address()] if q_out is not None else [])
                    if this.stat2:  # form A: the head's broadcast list (SKSZ_XY0 = the index of its first word)
                        cw[(c.x, c.y)] = cw[(c.x, c.y)] + cn_xy
                    cc[(c.x, c.y)] = [int(j == 0)]
                out["cn"] = {"reader": cr, "writer": cw, "compute": cc}
            return out

        roles = {
            "proj": {"cores": self.splits,
                     "reader": ("mhc_proj_reader", [cb_x, cb_xsq, cb_const, self.KT, self.BK, site.mix_hc] + acc(x), ttnn.ReaderConfigDescriptor()),
                     "writer": ("sk_split_writer", [cb_w, cb_out, cb_p, self.KT, self.BK] + acc(fn_T), ttnn.WriterConfigDescriptor()),
                     "compute": ("mhc_proj_compute", proj_ct, proj_compute)},
            "hub": {"cores": self.hub,
                    "reader": ("sk_split_hub_reader", rd_ct, ttnn.ReaderConfigDescriptor()),
                    "writer": ("sk_split_hub_writer", [cb_pre, cb_post, cb_comb] + acc(pre) + acc(post) + acc(comb), ttnn.WriterConfigDescriptor()),
                    "compute": ("sk_split_hub_compute", hub_ct, hub_compute)},
        }
        if NORM:
            roles["cn"] = {"cores": self.cn,
                           "reader": ("sk_cn_reader", cn_rd_ct, ttnn.ReaderConfigDescriptor()),
                           "writer": ("sk_cn_writer", cn_wr_ct, ttnn.WriterConfigDescriptor()),
                           "compute": ("sk_cn_compute", cn_cp_ct, cn_compute)}
        # the defines a role and RISC carries (none on the baseline's path: its descriptors unchanged)
        defs = {}
        for role in ("proj", "hub", "cn"):
            for risc in ("reader", "writer", "compute"):
                d = [("SKZ_ZONES", "1")] if self.zones else []
                if self.stat2 and (role == "cn" or (role, risc) == ("hub", "reader")):
                    gt = ttnn.get_global_semaphore_address(self.gsem_t)
                    d += [("SKSZ_STAT2", "1"), ("SKSZ_SEM_T", str(gt)), ("SKSZ_TP", str(self.tp)), ("SKSZ_CB_TS", str(cb_consts)),
                          ("SKSZ_CB_TR", str(cb_r2)), ("SKSZ_CB_NR", str(cb_hi)), ("SKSZ_NCN", str(self.NCN)),
                          ("SKSZ_XY0", str(10 + (1 if (NORM and q_out is not None) else 0)))]
                if d:
                    defs[(role, risc)] = d
        sems = []  # no program semaphores (the window S0 is only the word the segment kernels are told)
        pieces = SplitPieces(self, roles, rt, cbs, sems, split_io, outputs, norm_t)
        pieces.cb_specs = cb_specs_of(cbs, fmt_of)
        pieces.defines = defs
        pieces.sem_base = sem_base  # the window the segment kernels are told (unused by these headers)
        return pieces

    def __call__(self, x, pre_prev=None, standalone=False):
        """The standalone program (the kernels ``kernels/<name>.cpp``, each the one-phase wrapper of its header); at the
        FFN site under ``V41_SK_SEG=b`` the pieces are kept for the router's call, which runs them as the first
        phase of segment B (``sk_seg``), and the outputs come back allocated, not written; ``standalone`` forces the
        program (the segment check's reference)."""
        if not standalone and self.__dict__.get("_defer", False):
            pieces = self._pieces(x, pre_prev, sem_base=sk_seg.SPLIT_SEMS)  # the segment's window for the split
            sk_seg.pend_split(pieces, x, pre_prev)
            return pieces.outputs
        pieces = self._pieces(x, pre_prev)
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for col in range(self.tp):
                me, _, _ = self._node(r, col)
                rt = pieces.rt(r, col)
                kernels = []
                for role in pieces.order():
                    for risc in ("reader", "writer", "compute"):
                        name, ct, config = pieces.roles[role][risc]
                        ra = ttnn.RuntimeArgs()
                        for (cx, cy), args in rt[role][risc].items():
                            ra[cx][cy] = list(args)
                        dl = pieces.defines.get((role, risc), [])  # V41_SKZ's zones, V41_SK_STAT2's exchange
                        zd = {"defines": dl} if dl else {}
                        kernels.append(ttnn.KernelDescriptor(kernel_source=f"{_KERNELS}/{name}.cpp", core_ranges=pieces.roles[role]["cores"],
                                                             compile_time_args=ct, runtime_args=ra, config=config, **zd))
                sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=self.cores, initial_value=0) for s in pieces.sems]
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=pieces.cbs)
                ref = prog.kernels[3].runtime_args[0][0]  # the hub reader: the index word, then the connections
                ref.append(len(rt["hub"]["reader"][(0, 0)]) + 1)
                for nb_col, has in ((col + 1, col + 1 < self.tp), (col - 1, col > 0)):
                    ref.append(int(has))
                    if has:
                        nb, _, _ = self._node(r, nb_col)
                        ref.extend(ttnn.setup_fabric_connection(me, nb, 0, prog, ttnn.CoreCoord(0, 0)))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op(pieces.io, mpd)
        if self.stat2 and self._stat2_checked < STAT2_CHECK:
            self._stat2_check(x, pre_prev, pieces.outputs)
        return pieces.outputs

    def _stat2_check(self, x, pre_prev, outs):
        """Form A's in-model check (V41_SK_STAT2_CHECK, eager calls): a twin SkSplit without it, on the same inputs,
        every output word for word (h and its QDQ: the first 32 rows, the only ones written)."""
        import torch
        from loguru import logger

        self._stat2_checked += 1
        if self._twin is None:
            self._twin = SkSplit(self.site, sfpu=self.sfpu, norm=self.norm, qdq=self.qdq, out_rows=self.out_rows, stat2=False, twin=True)
        ref = self._twin(x, pre_prev, standalone=True)
        names = ["pre", "post", "comb", "h", "q"]
        diff = {}
        for k, (a_t, b_t) in enumerate(zip(outs, ref, strict=True)):
            n = 0
            for da, db in zip(ttnn.get_device_tensors(a_t), ttnn.get_device_tensors(b_t), strict=True):
                ta, tb = ttnn.to_torch(da), ttnn.to_torch(db)
                ta, tb = ta.reshape(-1, ta.shape[-1])[:32].contiguous(), tb.reshape(-1, tb.shape[-1])[:32].contiguous()
                iv = torch.int32 if ta.dtype == torch.float32 else torch.int16
                n += int((ta.view(iv) != tb.view(iv)).sum())
            diff[names[k]] = n
        for t in ref:
            ttnn.deallocate(t)
        logger.info(f"V41_SK_STAT2 check SkSplit {id(self)} rows {self.out_rows} call {self._stat2_checked}: words differing {diff}"
                    f"{' EXACT' if not any(diff.values()) else ' DIFFER'}")


def cb_specs_of(cbs, fmt_of) -> list:
    """The CB pool: a CBDescriptor list as specs the composer can re-shape: {"idx": [indices], "fmt":
    [formats], "page": [page sizes], "total": bytes, "cores": CoreRangeSet}; ``fmt_of`` maps (index, str(cores)) to
    the (format, page) recorded where the descriptor was built (the binding does not read a format back; the same
    index on other cores is another CB, so the cores are part of the key: a composed program hung on the router's
    classes overwritten by the shared rows')."""
    out = []
    for d in cbs:
        idx = [f.buffer_index for f in d.format_descriptors]
        key = str(d.core_ranges)
        out.append({"idx": idx, "fmt": [fmt_of[(i, key)][0] for i in idx], "page": [fmt_of[(i, key)][1] for i in idx],
                    "total": int(d.total_size), "cores": d.core_ranges})
    return out


class SplitPieces:
    """What :meth:`SkSplit._pieces` returns: ``roles[role]`` = {"cores", "reader": (phase name, compile-time list,
    config), "writer": ..., "compute": ...}; ``rt(r, col)``; ``cbs``; ``sems`` (program semaphore ids); ``io``;
    ``outputs``."""

    def __init__(self, split, roles, rt, cbs, sems, io, outputs, norm_t):
        self.split, self.roles, self.rt, self.cbs, self.sems, self.io, self.outputs, self.norm_t = split, roles, rt, cbs, sems, io, outputs, norm_t

    def order(self):
        return [r for r in ("proj", "hub", "cn") if r in self.roles]

    def sem_descs(self):
        """The program semaphores as (id, cores): none, the split's three (sem_p, sem_n / sem_c, sem_k)
        are global semaphores (``SkSplit.gsem_split``), counters their waiters reset."""
        return []

    def connections(self, r, col):
        """The hub reader's fabric connections to the TP peers (link 0), read through the index word at the end of
        its block (``index_word`` True): (role, risc, logical core, link, [(has, neighbour node)], index_word)"""
        sk = self.split
        dirs = []
        for nb_col, has in ((col + 1, col + 1 < sk.tp), (col - 1, col > 0)):
            dirs.append((has, sk._node(r, nb_col)[0] if has else None))
        return [("hub", "reader", ttnn.CoreCoord(0, 0), 0, dirs, True)]


def sk_split_for(site, norm=None) -> SkSplit:
    """The site's :class:`SkSplit` (with ``norm``: the one with the collapse and the norm), built at its first decode
    call (an eager step, before any capture)."""
    key = "_sk_split" if norm is None else "_sk_split_norm"
    sk = getattr(site, key, None)
    if sk is None:
        qdq = norm is not None and "qdq" in SK_MHC
        rows = 32
        if qdq and getattr(site, "_sk_ffn", False):  # the FFN site writes the MoE's 64-row tile
            from models.demos.deepseek_v3_d_p.tt.v41.decode import MOE_ROWS
            from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SK_MOE

            # only where nothing reads rows 32 on: the router's gate fold and its expert-input phase
            rows = MOE_ROWS if {"gate", "shared"} <= SK_MOE else 32
        sk = SkSplit(site, norm=None if norm is None else decode_norm_params(norm, site), qdq=qdq, out_rows=rows)
        setattr(site, key, sk)
        if norm is not None:
            from loguru import logger

            extra = f", the FP8 QDQ out, {rows} rows" if qdq else ""
            if sk_seg.SEG_B and rows == 64:  # segment B, run at the router's call (sk_seg.run_b)
                for var in ("V41_SK_TRACECHECK", "V41_SK_MHC_CHECK", "V41_SK_QDQ_CHECK"):
                    assert not int(os.environ.get(var, "0") or 0), f"V41_SK_SEG=b: {var} would read the split's outputs before the router writes them"
                sk._defer = True
                extra += f", deferred to the router's call (V41_SK_SEG={'b' if sk_seg.WITH_OUT else 'b1'})"
            logger.info(f"SkSplit with the collapse and the norm: site {id(site)}, {sk.NCN} collapse cores{extra}")
    return sk


def decode_norm_params(norm, site):
    """``(gamma, eps)`` of a ``DecodeRmsNorm`` (or such a pair as given): the full-width weight from the chips of
    the mesh's first row, in TP order."""
    if isinstance(norm, tuple):
        return norm
    import torch

    # a DecodeRmsNorm wraps the block's TtDistributedRmsNorm; the baseline's arm uses the latter directly
    n = getattr(norm, "_norm", norm)
    width = getattr(norm, "width", None) or n.emb_dim // int(site.device.shape[1])
    tp = int(site.device.shape[1])
    chips = [ttnn.to_torch(d).float().reshape(-1) for d in ttnn.get_device_tensors(n.weight)]
    if chips[0].numel() == width * tp:  # replicated whole
        g = chips[0]
    else:
        assert chips[0].numel() >= width, (chips[0].numel(), width)
        g = torch.cat([c[:width] for c in chips[:tp]])
    return g, float(n.epsilon)


QDQ_OF = {}  # id(h) -> (h, the FP8 QDQ of h) the norm cores wrote, taken once by the consumer


def register_qdq(h, q) -> None:
    QDQ_OF[id(h)] = (h, q)


def take_qdq(h):
    """The FP8 QDQ of ``h`` written by the split's norm cores, or None."""
    entry = QDQ_OF.pop(id(h), None)
    if entry is None or entry[0] is not h:
        return None
    return entry[1]


PRENORMED = set()  # ids of SkSplit-normed tensors the sublayer's own norm passes through


def prenormed(t):
    PRENORMED.add(id(t))
    return t


def take_prenormed(t) -> bool:
    if id(t) in PRENORMED:
        PRENORMED.discard(id(t))
        return True
    return False
