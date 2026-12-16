# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The attention's q / kv projection chain as ONE program a chip.

``V41_SK_ATTN=qkv`` replaces, on the decode tile, the stage decoder's

    qr = rms_norm(tp_all_reduce(xq @ wq_a), q_norm);  q = fp8_qdq(qr) @ wq_b;  kv = rms_norm(tp_all_reduce(xq @ wkv), kv_norm)

(``xq = fp8_qdq(x)`` stays the model's op) with :class:`SkQKV`, one JIT ``generic_op`` program a chip over the stage's
TP rows (``MeshProgramDescriptor``). Per chip, logical core 0 is the hub; cores 1 .. NP own one projection column
each (``wq_a``'s 40 then ``wkv``'s 16); every core owns ``wq_b`` columns ``j % n_cores``:

1. the row ``xq`` gathered by the first cores into the hub and multicast (``DenseChain``'s hand-off);
2. each owner's dot product over the chip's K quarter (fp32 in DST, ``DecodeDense``'s order), packed bf16 (the
   reference's partial is bf16 too) into the hub's receive buffer at [chip position][column];
3. the all-reduce: the hub sends its chip's 56 partial tiles to the TP group's other hubs over the fabric (a
   line multicast), waits for theirs, and each owner pulls its column's four partials and sums them in
   a fixed order, ``(p0 + p1) + (p2 + p3)`` by chip position, fp32, packed bf16: every chip gets the same sum;
4. the RMS norm: each owner's row sums of squares (``(y * y) @ ones``) written as one column of the hub's statistics
   tiles; the hub's ``rsqrt(sum / W + eps)`` (fp32) multicast back; each owner ``y * r * gamma``, written to ``qr`` /
   ``kv`` in DRAM;
5. each ``qr`` owner's FP8 QDQ of its tile (``kernels/qdq_compute.cpp``'s code, group 32 = a tile row, so a tile is
   local), gathered into the hub and multicast as ``wq_b``'s row;
6. ``wq_b``'s columns (their weight blocks were read from the program's start, under steps 1 to 5), written to ``q``.

Kernels ``kernels/sk_qkv_{reader,compute,writer}.cpp``. Not bit-identical to the reference: the products accumulate
in fp32 over the whole K (``ttnn.linear`` in bf16 blocks), the all-reduce's order is fixed but not the
reduce-scatter's, and the norm is computed here, not by ``ttnn.rms_norm``."""

import os
import struct

import ttnn
from loguru import logger

from models.demos.deepseek_v3_d_p.tt.v41 import l1r  # V41_L1R_DEADW, V41_L1R_VIEW
from models.demos.deepseek_v3_d_p.tt.v41 import sk_seg  # V41_SK_SEG=b
from models.demos.deepseek_v3_d_p.tt.v41.cache import KV_REGROUP  # V41_KV_REGROUP: kvw

SK_ATTN = frozenset(p for p in os.environ.get("V41_SK_ATTN", "").split(",") if p)
# itopk: read by batch_decode._index (tt/v41/ska_index.py)
# iscore: read by batch_decode._index (ska_index.score_rr)
# imask: read by batch_decode._index (select_source_users)
# kvw: SkQKV's KV-row epilogue, read by batch_decode._attention
# irows: L20's selection on the live rows, read by batch_decode._index
# isplit: segment_max's chunks dealt over cores (indexer_kernels)
# xrows: a plain layer's sparse_sdpa index rows written by SkQKV's
# writers on R idle cores at its start, in place of fused_index_rows' program (read by batch_decode._attention)
# kvw16: kvw on a BF16_RM pool (L0 and L1): the QDQ'd rows written as
# bf16 by the kv owners, in place of the seven-program write (read by batch_decode._attention)
# l1q / l1o: SkQKV's q (read by
# q_heads) and o_heads' o (read by SkOut) as L1-interleaved tensors in place of DRAM-interleaved; the same kernels,
# whose TensorAccessors take the bank type from the tensor (read by SkQKV.__call__ and batch_decode._attention)
assert SK_ATTN <= {
    "qkv", "o", "itopk", "iscore", "imask", "kvw", "irows", "isplit", "xrows", "kvw16", "l1q", "l1o"
}, SK_ATTN
L1Q, L1O = "l1q" in SK_ATTN, "l1o" in SK_ATTN
assert not l1r.DEADW or {"qkv", "o"} <= SK_ATTN, "V41_L1R_DEADW: SkQKV's and SkOut's writes (V41_SK_ATTN=qkv,o)"


def interleaved_dram_or_l1(t) -> bool:
    """An interleaved (not sharded) tensor in DRAM or, under l1q / l1o, in L1."""
    mc = t.memory_config()
    return not mc.is_sharded() and mc.buffer_type in (ttnn.BufferType.DRAM, ttnn.BufferType.L1)
# V41_SAC_CHECK=<n>: the first n calls of each of the attention chain's switched sites (eager
# steps, before any capture) also run the baseline code and compare the two outputs word for word, every word of every
# row of every chip (sac_check)
SAC_CHECK = int(os.environ.get("V41_SAC_CHECK", "0") or 0)
_sac_checked: dict = {}  # (word, site) -> checks done
_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_TILE = 32
X_TILE, W_TILE, F_TILE = 2048, 1088, 4096  # bf16, bfp8, fp32 tiles
SENTINEL = 0xFFFFFFFF  # pool.py's: a ring index that writes nothing
NONE = 0xFFFF
# V41_DNW: a weight stream read
# by the writer (NoC 1) instead of the reader (NoC 0), into the same cb_w slots, the hand-off one L1 word (the shared
# gsem_rx's, used only on the hub, core 0, which reads no such weight). Off when unset; the baseline programs otherwise.
#   qkv    SkQKV's wq_b on every core's writer, issued at its start
#   qkv.n  SkQKV's wq_b on the writers of the cores with no projection column; the owners as V41_SK_WQB says
#   out    SkOut's wo_b on every core's writer, issued at its start; wo_a stays on the reader
#   sh     the router program's shared expert: its weights on the
#          writers of every shared core but the x hub (sk_moe.SkTopk, kernels/phase/sk_shared_*.hpp)
#   sh.r   the same weights on the readers, the role-0 cores' issued after their x quarter is in
#   sh.r.d as sh.r for the role-0 cores' gate / up reads only, their down reads at the start
DNW = frozenset(p for p in os.environ.get("V41_DNW", "").split(",") if p)
_DNW_WORDS = {"qkv", "qkv.n", "out", "sh", "sh.r", "sh.r.d"}
assert not DNW - _DNW_WORDS, f"V41_DNW: unknown words {sorted(DNW - _DNW_WORDS)}"
assert not {"qkv", "qkv.n"} <= DNW, "V41_DNW: qkv or qkv.n, not both"
assert len({"sh", "sh.r", "sh.r.d"} & DNW) <= 1, "V41_DNW: one of sh, sh.r, sh.r.d"
_SH = {"sh", "sh.r", "sh.r.d"} & DNW
assert not _SH or not sk_seg.SK_SEG, f"V41_DNW={sorted(_SH)}: not with V41_SK_SEG={sorted(sk_seg.SK_SEG)}"


def _dnw_safe():
    """The flag word is gsem_rx's on a non-hub core: only SkOut's and SkQKV's hubs (core 0 standalone) take a peer's
    increment there. A segment (V41_SK_SEG) may move SkOut's hub, so the words refuse it."""
    assert not sk_seg.SK_SEG, f"V41_DNW: not with V41_SK_SEG={sorted(sk_seg.SK_SEG)} (the flag word)"
# kvw's RoPE roundings, "<products>,<sum>": 0 none (the packer's), 1
# nearest even, 2 truncate, 3 half away (kernels/ska_round.hpp); products 4: rotary_embedding_llama's own HiFi4
# bf16-DST product, fitted, computed in the SFPU; a kvw dict's "rnd" overrides it (the probe's)
KVW_RND = tuple(int(v) for v in os.environ.get("V41_SKA_KVW_RND", "0,0").split(","))
assert len(KVW_RND) == 2 and 0 <= KVW_RND[0] <= 4 and 0 <= KVW_RND[1] <= 3, KVW_RND
_GSEMS = {}  # mesh id -> (gsem_ready, gsem_rx): made once, before any capture, shared by every SkQKV of the mesh


def _f32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def sac_checking(word: str, site) -> bool:
    """Whether the next call of ``word`` at ``site`` is checked (V41_SAC_CHECK)."""
    return _sac_checked.get((word, site), 0) < SAC_CHECK


def sac_check(word: str, site, new, ref):
    """V41_SAC_CHECK: ``new`` (the switched output) against ``ref`` (the baseline code's) word for word, the whole
    tensor (every row of the tile, not only the users'), on every chip; said as ``V41_SAC check <word> <site> <n>: ...
    words differing per chip [...]``."""
    import torch

    def raw(d):
        a = ttnn.to_torch(d).contiguous().view(-1)
        if a.dtype.is_floating_point:
            a = a.view({2: torch.int16, 4: torch.int32}[a.element_size()])
        return a

    n = _sac_checked.get((word, site), 0) + 1
    _sac_checked[(word, site)] = n
    words = []
    for da, db in zip(ttnn.get_device_tensors(new), ttnn.get_device_tensors(ref)):
        a, b = raw(da), raw(db)
        words.append(int((a != b).sum()) if a.shape == b.shape else -1)
    logger.info(
        f"V41_SAC check {word} {site} {n}: {tuple(new.shape)} {new.dtype} {new.layout} against {tuple(ref.shape)} "
        f"{ref.dtype} {ref.layout}: words differing per chip {words}"
    )
    return words


class SkQKV:
    def __init__(
        self, wq_a, wkv, wq_b, q_norm, kv_norm, eps: float, mesh_device, tp: int = 4, wqb_late=None, timers=False, fidelity=None,
        dnw=None,
    ):
        for w in (wq_a, wkv, wq_b):
            assert w.dtype == ttnn.bfloat8_b and w.layout == ttnn.TILE_LAYOUT, (w.dtype, w.layout)
            assert not w.memory_config().is_sharded() and w.memory_config().buffer_type == ttnn.BufferType.DRAM
        sa, sk, sb = (tuple(int(d) for d in w.padded_shape) for w in (wq_a, wkv, wq_b))
        assert sa[2] == sk[2], (sa, sk)
        self.KT, self.NA, self.NK = sa[2] // _TILE, sa[3] // _TILE, sk[3] // _TILE
        self.KB, self.NQ = sb[2] // _TILE, sb[3] // _TILE
        assert self.KB == self.NA, (sb, sa)  # wq_b reads qr
        self.NP = self.NA + self.NK
        assert int(q_norm.padded_shape[-1]) == sa[3] and int(kv_norm.padded_shape[-1]) == sk[3]
        self.ws, self.gs = (wq_a, wkv, wq_b), (q_norm, kv_norm)
        self.eps, self.mesh, self.tp = eps, mesh_device, tp
        self.rows, self.cols = tuple(mesh_device.shape)
        assert self.cols == tp, (self.cols, tp)
        self.BLK = max(b for b in (32, 20, 16, 10, 8, 5, 4, 2, 1) if self.KT % b == 0 and self.KB % b == 0)
        self.NBK, self.NBB = self.KT // self.BLK, self.KB // self.BLK
        grid = mesh_device.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        self.n_cores = self.gx * self.gy
        assert self.n_cores > self.NP, (self.n_cores, self.NP)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        self.hub = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        noc = lambda x, y: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        self.noc = [noc(i % self.gx, i // self.gx) for i in range(self.n_cores)]
        c00, c11 = self.noc[0], self.noc[-1]
        self.rect = [c00.x, c00.y, c11.x, c11.y]
        self.X_SENDERS = min(self.gy, self.KT)
        stripe, extra = divmod(self.KT, self.X_SENDERS)
        self.x_parts, first = [], 0
        for i in range(self.n_cores):
            count = (stripe + (i < extra)) if i < self.X_SENDERS else 0
            self.x_parts.append((first, count))
            first += count
        # wq_b's columns on every core but the hub (its NoC port serves the exchange while the others read)
        self.qunits = [[]] + [[j for j in range(self.NQ) if j % (self.n_cores - 1) == i - 1] for i in range(1, self.n_cores)]
        self.uq_max = max(len(u) for u in self.qunits)
        self.RING = self.NBK + self.uq_max * self.NBB  # every block a core reads, issued at the start
        max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        part = self.NP * X_TILE
        self.PAYLOAD = max(p for p in (4 * X_TILE, 2 * X_TILE, X_TILE) if p <= max_payload and part % p == 0)
        key = id(mesh_device)
        if key not in _GSEMS:
            all_cores = ttnn.num_cores_to_corerangeset(self.n_cores, grid, row_wise=True)
            _GSEMS[key] = (
                ttnn.create_global_semaphore(mesh_device, all_cores, 0),
                ttnn.create_global_semaphore(mesh_device, all_cores, 0),
            )
        self.gsem_ready, self.gsem_rx = _GSEMS[key]
        # wq_b's reads issued after the chip's projection products (V41_SK_WQB=late) or at the start (early)
        # when wq_b's reads are issued (V41_SK_WQB): early (0, the start), late (1, after the chip's projection
        # products), after (2, after the exchange; default)
        modes = {"early": 0, "late": 1, "after": 2}
        mode = os.environ.get("V41_SK_WQB", "after") if wqb_late is None else wqb_late
        self.wqb_late = modes[mode] if isinstance(mode, str) else int(mode)
        # V41_DNW=qkv (1) or qkv.n (2): wq_b's reads on the writer; 0 off
        if dnw is None:
            dnw = 1 if "qkv" in DNW else (2 if "qkv.n" in DNW else 0)
        self.dnw = int(dnw)
        assert self.dnw in (0, 1, 2), self.dnw
        if self.dnw:
            _dnw_safe()
            assert not self.qunits[0], "the hub (core 0) reads no wq_b: its gsem_rx word is the exchange's"
            logger.info(f"V41_DNW: SkQKV dnw={self.dnw} ({'qkv' if self.dnw == 1 else 'qkv.n'}) on mesh {id(mesh_device)}")
        self.timer = None
        if timers:  # the hub's phase timestamps (sk_qkv_reader.cpp), one DRAM page a chip
            import torch

            self.timer = ttnn.from_torch(
                torch.zeros(1, 1, 1, 16, dtype=torch.int32),
                device=mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
        # one fidelity for the whole compute kernel: HiFi2 is DecodeDense's for the bf16 x bfp8 products, but it
        # truncates the norm's fp32 operands; HiFi4 by default (V41_SK_FIDELITY)
        self.fidelity = fidelity or os.environ.get("V41_SK_FIDELITY", "hifi4")
        math = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}[self.fidelity]
        self.compute = ttnn.ComputeConfigDescriptor(math_fidelity=math, fp32_dest_acc_en=True, math_approx_mode=False)

    def _node(self, r, c):
        n = self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        return n, int(n.chip_id), int(n.mesh_id)

    def _kvw(self, kvw):
        """Checks ``kvw`` (``V41_SK_ATTN=...,kvw``): a dict of ``cos``,
        ``sin`` (the step's RoPE rows, ``[1, 1, 32, 64]`` bf16 tiles, row u user u's), ``trans`` (the 32 x 32
        rotation), ``pool`` (the layer's BFP8_ROWS KV tensor), ``ring`` (``[1, 1, 1, n]`` uint32, user u's ring
        slot or the sentinel), ``dst_base``, ``stride``, ``users``. Row ``u < users`` of the normed kv is then RoPE'd
        (its last 64 dims), FP8 QDQ'd, packed bfloat8_b and written to pool row ``dst_base + u * stride + ring[u]``,
        as ``batch_decode._attention``'s ``_rope``, ``fp8_qdq``, ``to_bfp8_rows``, ``scatter_rows`` do. Every step is
        row-local (the RoPE, the QDQ's 32-dim groups, the 16-dim exponent groups): a live row's write does not read
        another row, and rows at or past ``users`` are not written."""
        assert self.NK == 16, self.NK  # a 512-wide kv row: one exponent byte per owner a face row
        for k in ("cos", "sin"):
            t = kvw[k]
            assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, (k, t.dtype, t.layout)
            assert tuple(int(d) for d in t.padded_shape) == (1, 1, _TILE, 2 * _TILE), (k, tuple(t.padded_shape))
        tr = kvw["trans"]
        assert tr.dtype == ttnn.bfloat16 and tuple(int(d) for d in tr.padded_shape)[-2:] == (_TILE, _TILE)
        pool, ring = kvw["pool"], kvw["ring"]
        if pool.dtype == ttnn.bfloat16:  # V41_SK_ATTN=...,kvw16: BF16_RM
            assert pool.layout == ttnn.ROW_MAJOR_LAYOUT and int(pool.shape[3]) == self.NK * 32, tuple(pool.shape)
        else:
            assert pool.dtype == ttnn.bfloat8_b and pool.layout == ttnn.TILE_LAYOUT and int(pool.shape[3]) == _TILE
        assert ring.dtype == ttnn.uint32 and ring.layout == ttnn.ROW_MAJOR_LAYOUT and int(ring.shape[2]) == 1
        users = int(kvw["users"])
        assert 0 < users <= min(_TILE, int(ring.shape[3])), (users, tuple(ring.shape))
        for t in (pool, ring, kvw["cos"], kvw["sin"], tr):
            mc = t.memory_config()
            assert mc.buffer_type == ttnn.BufferType.DRAM and not mc.is_sharded(), mc
        return users

    def _xrows(self, xrows):
        """Checks ``xrows`` (``V41_SK_ATTN=...,xrows``): a dict of
        ``window`` ``[1, 1, R, W]`` and ``compressed`` ``[1, 1, R, C]`` (uint32 row-major, DRAM-interleaved, the
        sentinel 0xFFFFFFFF), ``base``, ``stride``, ``users``, as ``index_rows.fused_index_rows`` takes them. Row u of
        the ``[1, 1, R, W + C]`` result is written by the writer of core ``n_cores - R + u``, a core with no
        projection column (its writer is idle until its wq_b columns), at the program's start, with
        ``index_rows_fused.cpp``'s moves: bit-identical to that program by construction."""
        win, comp = xrows["window"], xrows["compressed"]
        for t in (win, comp):
            mc = t.memory_config()
            assert t.layout == ttnn.ROW_MAJOR_LAYOUT and t.dtype == ttnn.uint32, (t.layout, t.dtype)
            assert mc.buffer_type == ttnn.BufferType.DRAM and not mc.is_sharded(), mc
        r, w, c = int(win.shape[2]), int(win.shape[3]), int(comp.shape[3])
        users = int(xrows["users"])
        assert int(comp.shape[2]) == r and (w * 4) % 64 == 0 and 0 < users <= r, (tuple(win.shape), tuple(comp.shape))
        assert self.n_cores - r > self.NP, (self.n_cores, r, self.NP)  # the row cores have no projection column
        return r, w, c, users

    def __call__(self, xq, kvw=None, xrows=None, q_l1=None, dead=(False, False)):
        """``dead``: (qr, kv), whose writes are skipped (``V41_L1R_DEADW``; the caller knows which has no reader)."""
        assert xq.dtype == ttnn.bfloat16 and xq.layout == ttnn.TILE_LAYOUT, (xq.dtype, xq.layout)
        assert tuple(int(d) for d in xq.padded_shape) == (1, 1, _TILE, self.KT * _TILE), xq.padded_shape
        assert not xq.memory_config().is_sharded()
        alloc = lambda nt: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, nt * _TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        qr, kv = alloc(self.NA), alloc(self.NK)
        q_mc = ttnn.L1_MEMORY_CONFIG if (L1Q if q_l1 is None else q_l1) else ttnn.DRAM_MEMORY_CONFIG  # l1q
        q = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.NQ * _TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, q_mc
        )
        wa, wk, wb = self.ws
        KVW = int(kvw is not None)
        users = self._kvw(kvw) if KVW else 0
        K16 = int(KVW and kvw["pool"].dtype == ttnn.bfloat16)  # kvw16: bf16 rows, no exponent groups, no regroup
        rnd = tuple(kvw.get("rnd", KVW_RND)) if KVW else (0, 0)
        assert len(rnd) == 2 and 0 <= rnd[0] <= 4 and 0 <= rnd[1] <= 3, rnd
        k_in = (kvw["cos"], kvw["sin"], kvw["trans"]) if KVW else (xq, xq, xq)
        k_out = (kvw["pool"], kvw["ring"]) if KVW else (xq, xq)
        gq, gk = self.gs
        XR = int(xrows is not None)
        if XR:
            xr_r, xr_w, xr_c, xr_users = self._xrows(xrows)
            xr_out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, xr_r, xr_w + xr_c]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            xr_io = [xrows["window"], xrows["compressed"], xr_out]
        # all-core CBs first (so their addresses are the same on every core), the hub's last
        cb_x, cb_w, cb_xb, cb_sum, cb_ones, cb_r, cb_g, cb_scaler, cb_a, cb_info = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
        cb_t32, cb_z, cb_abs, cb_scale, cb_sbc, cb_nn = 10, 11, 12, 13, 14, 15
        cb_part, cb_y, cb_stat, cb_n, cb_q8, cb_rout, cb_qo = 16, 17, 18, 19, 20, 21, 22
        cb_recv, cb_hdr = 23, 24
        cb_cos, cb_sin, cb_trans, cb_rot, cb_sini, cb_cosi, cb_nr, cb_k8, cb_ring, cb_exp, cb_line = range(25, 36)
        cb_xr = 36  # xrows: one index row's scratch (64-byte aligned), every core, last
        gready = ttnn.get_global_semaphore_address(self.gsem_ready)
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        h = self.noc[0]
        ct_reader = (
            [cb_x, cb_w, cb_xb, cb_sum, cb_ones, cb_r, cb_g, cb_scaler, cb_a, cb_info, cb_recv, cb_hdr, cb_rout]
            + [self.KT, self.KB, self.NA, self.NK, self.NQ, self.BLK, self.RING, self.n_cores, self.X_SENDERS]
            + [X_TILE, W_TILE, self.tp, self.NP, self.PAYLOAD, int(self.wqb_late)]
            + [self.timer.buffer_address() if self.timer is not None else 0]
        )
        for t in (xq, wa, wk, wb, gq, gk):
            ct_reader += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_reader += [KVW, cb_cos, cb_sin, cb_trans]
        for t in k_in:
            ct_reader += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_writer = [cb_part, cb_stat, cb_n, cb_q8, cb_qo, cb_a, cb_xb, cb_info, X_TILE, self.NA, self.NP, self.tp]
        for t in (qr, kv, q):
            ct_writer += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        # K8_TILE: the pool's page, a bfp8 tile, or under kvw16 one bf16 row (the define), so W_TILE when it is off
        ct_writer += [KVW, cb_k8, cb_ring, cb_exp, cb_line, self.NK, self.NK * 64 if K16 else W_TILE]
        for t in k_out:
            ct_writer += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        if XR:  # appended only when on (with the define), so the baseline writer is unchanged otherwise
            ct_writer += [cb_xr, xr_w, xr_c]
            for t in xr_io:
                ct_writer += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            # V41_POOL_SPLIT=...,xrows: the selection's position in place of
            # its word, as fused_index_rows(..., positional=True)
            ct_writer += [int(bool(xrows.get("positional", False)))]
        # V41_DNW=qkv / qkv.n: the writer's wq_b words appended last, at offset V41_DNW_CTO; its runtime words
        # [wq_b address, flag address] after every other (V41_DNW_RTX words past the units)
        dnw_cto = len(ct_writer)
        if self.dnw:
            ct_writer += [cb_w, self.NBK, self.NBB, self.BLK, self.NQ, W_TILE]
            ct_writer += list(ttnn.TensorAccessorArgs(wb).get_compile_time_args())
        ct_compute = [cb_x, cb_w, cb_xb, cb_sum, cb_ones, cb_r, cb_g, cb_scaler, cb_a, cb_t32, cb_z, cb_abs]
        ct_compute += [cb_scale, cb_sbc, cb_nn, cb_part, cb_y, cb_stat, cb_n, cb_q8, cb_rout, cb_qo]
        ct_compute += [self.KT, self.KB, self.BLK, self.NA, _f32(self.eps), _f32(1.0 / (self.NA * _TILE))]
        ct_compute += [_f32(1.0 / (self.NK * _TILE))]
        ct_compute += [KVW, self.NK, cb_cos, cb_sin, cb_trans, cb_rot, cb_sini, cb_cosi, cb_nr, cb_k8, rnd[0], rnd[1]]
        addrs = [xq.buffer_address(), wa.buffer_address(), wk.buffer_address(), wb.buffer_address()]
        addrs += [gq.buffer_address(), gk.buffer_address()]

        def cb(index, fmt, pages, page, cores=None):
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(
                total_size=pages * page, core_ranges=cores or self.cores, format_descriptors=[f]
            )

        bf, f32 = ttnn.bfloat16, ttnn.float32
        cbs = [
            cb(cb_x, bf, self.KT, X_TILE),
            cb(cb_w, ttnn.bfloat8_b, self.RING * self.BLK, W_TILE),
            cb(cb_xb, bf, self.KB, X_TILE),
            cb(cb_sum, bf, self.tp, X_TILE),
            cb(cb_ones, bf, 1, X_TILE),
            cb(cb_r, f32, 2, F_TILE),
            cb(cb_g, bf, 1, X_TILE),
            cb(cb_scaler, bf, 1, X_TILE),
            cb(cb_a, f32, 3, F_TILE),
            cb(cb_info, ttnn.uint32, 1, 64),
            cb(cb_t32, f32, 2, F_TILE),
            cb(cb_z, f32, 1, F_TILE),
            cb(cb_abs, bf, 1, X_TILE),
            cb(cb_scale, bf, 1, X_TILE),
            cb(cb_sbc, bf, 1, X_TILE),
            cb(cb_nn, bf, 1, X_TILE),
            cb(cb_part, bf, 1, X_TILE),
            cb(cb_y, bf, 1, X_TILE),
            cb(cb_stat, f32, 1, F_TILE),
            cb(cb_n, bf, 1, X_TILE),
            cb(cb_q8, bf, 1, X_TILE),
            cb(cb_rout, f32, 2, F_TILE),
            cb(cb_qo, bf, 2, X_TILE),
            cb(cb_recv, bf, self.tp * self.NP, X_TILE, self.hub),
            cb(cb_hdr, ttnn.uint32, 3, 256, self.hub),
        ]
        if KVW:
            cbs += [cb(i, bf, 1, X_TILE) for i in (cb_cos, cb_sin, cb_trans, cb_rot, cb_sini, cb_cosi, cb_nr)]
            ring_bytes = (int(kvw["ring"].shape[3]) * 4 + 63) // 64 * 64
            cbs += [
                cb(cb_k8, bf, 1, X_TILE) if K16 else cb(cb_k8, ttnn.bfloat8_b, 1, W_TILE),  # kvw16: packed bf16
                cb(cb_ring, ttnn.uint32, 1, ring_bytes),
                cb(cb_exp, ttnn.uint32, 1, self.NK * 64),  # the gatherer's: each kv owner's 64 exponent bytes
                cb(cb_line, ttnn.uint32, 1, _TILE * 32),  # the gatherer's: each user's 32 exponent bytes
            ]
            gath = self.noc[1 + self.NA]  # the kv owner of column 0
            k_rd = [t.buffer_address() for t in k_in]
            k_wr = [kvw["pool"].buffer_address(), kvw["ring"].buffer_address(), int(kvw["dst_base"])]
            k_wr += [int(kvw["stride"]), users, gath.x, gath.y, ring_bytes]
        if XR:
            xr_scratch = 64 + (xr_w + xr_c) * 4
            cbs.append(cb(cb_xr, ttnn.uint32, 1, xr_scratch))
            xr_first = self.n_cores - xr_r
            xr_addrs = [xrows["window"].buffer_address(), xrows["compressed"].buffer_address(), xr_out.buffer_address()]
            xr_addrs += [int(xrows["base"]), int(xrows["stride"]), xr_users]
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for col in range(self.cols):
                pos = col
                me, _, _ = self._node(r, col)
                peers = []
                for nb_col, n_targets in ((col + 1, self.tp - 1 - pos), (col - 1, pos)):
                    if n_targets == 0:
                        peers += [0] * 7
                        continue
                    nb, chip, mesh = self._node(r, nb_col)
                    hops = [0, 0, 0, 0]
                    hops[ttnn.get_eth_forwarding_direction(me, nb)] = n_targets
                    peers += [1, chip, mesh] + hops
                rd, wr, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for i in range(self.n_cores):
                    cx, cy = i % self.gx, i // self.gx
                    p = i - 1 if 1 <= i <= self.NP else NONE
                    x_first, x_count = self.x_parts[i]
                    mn = self.noc[i]
                    units = self.qunits[i]
                    rd[cx][cy] = (
                        addrs
                        + [int(i == 0), h.x, h.y]
                        + self.rect
                        + [int(x_count > 0), x_first, x_count, p, pos, gready, grx, mn.x, mn.y]
                        + peers
                        + [len(units)]
                        + units
                        + (k_rd if KVW and p != NONE and p >= self.NA else [])  # never the hub's (fabric args follow)
                    )
                    w_args = [qr.buffer_address(), kv.buffer_address(), q.buffer_address(), h.x, h.y, p, pos] + [
                        len(units)
                    ] + units + (k_wr if KVW else [])
                    if XR:  # [has a row, u, window, compressed, out, base, stride, users]
                        # built here and assigned once: an entry of RuntimeArgs reads back as a VectorUInt32, which
                        # takes no += of a list
                        w_args += [int(i >= xr_first), max(i - xr_first, 0)] + xr_addrs
                    if self.dnw:  # [wq_b, the flag word]
                        w_args += [wb.buffer_address(), grx]
                    wr[cx][cy] = w_args
                    cm[cx][cy] = [int(i == 0), p, len(units)]
                kernels = [
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/sk_qkv_reader.cpp",
                        core_ranges=self.cores,
                        compile_time_args=ct_reader,
                        runtime_args=rd,
                        config=ttnn.ReaderConfigDescriptor(),
                        # V41_DNW=qkv / qkv.n; no define otherwise
                        **({"defines": [("V41_DNW_WQB", str(self.dnw))]} if self.dnw else {}),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/sk_qkv_writer.cpp",
                        core_ranges=self.cores,
                        compile_time_args=ct_writer,
                        runtime_args=wr,
                        config=ttnn.WriterConfigDescriptor(),
                        # V41_KV_REGROUP=1: kvw writes the regrouped half-tile; no define
                        # otherwise, so the program is the baseline one
                        # V41_SK_ATTN=...,xrows: the index rows' moves; no define
                        # otherwise
                        # V41_SK_ATTN=...,kvw16: bf16 rows, never the regroup (bf16 rows
                        # have no exponent groups); no define otherwise
                        # V41_L1R_DEADW: qr's / kv's write skipped; no define otherwise
                        # V41_DNW=qkv / qkv.n: the writer's wq_b reads; no define otherwise
                        **(
                            {
                                "defines": [("V41_KV_REGROUP", "1")] * (KVW and KV_REGROUP and not K16)
                                + [("V41_SAC_KVW16", "1")] * K16
                                + [("V41_SAC_XROWS", "1")] * XR
                                + [("V41_L1R_DEADW_QR", "1")] * int(bool(dead[0]))
                                + [("V41_L1R_DEADW_KV", "1")] * int(bool(dead[1]))
                                + (
                                    [("V41_DNW_WQB", str(self.dnw)), ("V41_DNW_CTO", str(dnw_cto))]
                                    + [("V41_DNW_RTX", str((8 if KVW else 0) + (8 if XR else 0)))]
                                    if self.dnw
                                    else []
                                )
                            }
                            if (KVW and KV_REGROUP and not K16) or K16 or XR or any(dead) or self.dnw
                            else {}
                        ),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/sk_qkv_compute.cpp",
                        core_ranges=self.cores,
                        compile_time_args=ct_compute,
                        runtime_args=cm,
                        config=self.compute,
                    ),
                ]
                sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=self.cores, initial_value=0) for s in range(5 + KVW)]
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
                ref = prog.kernels[0].runtime_args[0][0]
                for nb_col, has in ((col + 1, pos + 1 < self.tp), (col - 1, pos > 0)):
                    ref.append(int(has))
                    if has:
                        nb, _, _ = self._node(r, nb_col)
                        ref.extend(ttnn.setup_fabric_connection(me, nb, 0, prog, ttnn.CoreCoord(0, 0)))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        extra = [kvw["cos"], kvw["sin"], kvw["trans"], kvw["ring"], kvw["pool"]] if KVW else []
        ttnn.generic_op([xq, wa, wk, wb, gq, gk] + extra + (xr_io if XR else []) + [qr, kv, q], mpd)
        return (qr, kv, q, xr_out) if XR else (qr, kv, q)


def sk_qkv_for(attn) -> SkQKV:
    """The layer's :class:`SkQKV` (``attn`` a ``TtV41Attention``), built at its first decode call (an eager step,
    before any capture: the global semaphores are made then)."""
    sk = getattr(attn, "_sk_qkv", None)
    if sk is None:
        sk = attn._sk_qkv = SkQKV(
            attn.wq_a, attn.wkv, attn.wq_b, attn.q_norm, attn.kv_norm, attn.eps, attn.mesh_device, tp=attn.tp
        )
        logger.info(f"SkQKV installed (layer {getattr(attn, 'layer', None)})")  # a line a layer to confirm it took
    return sk


class SkOut:
    """The attention's output chain as ONE program a chip (``V41_SK_ATTN=...,o``), replacing on the decode
    tile ``tp_reduce_scatter(fp8_qdq(concat(o @ wo_a)) @ wo_b)`` (``TtV41Attention._o_proj`` with
    ``V41_DECODE_CONCAT=qdq``). ``o`` is ``o_heads``' output ``[1, G, 32, KA * 32]`` (this chip's G groups);
    ``wo_a`` ``[1, G, KA * 32, NA * 32]``, ``wo_b`` ``[1, 1, G * NA * 32, NB * 32]``; the result ``[1, 1, 32, NB / TP
    * 32]``. Kernels ``kernels/sk_out_{reader,compute,writer}.cpp``:

    1. each group's row gathered by its group hub (group g's cores are grid rows g * gy / G ..) and multicast in its
       rows; owner ``g * NA + n`` (core ``g * per_group + 1 + n``) computes ``wo_a``'s column n of group g, its FP8
       QDQ (tile-local), and writes it into the chip hub's (core 0) ``wo_b`` row at page ``g * NA + n``;
    2. the hub multicasts ``wo_b``'s row; every core but the hub computes its ``wo_b`` columns ``j % (n - 1)``;
    3. the reduce-scatter: column j belongs to chip ``j // (NB / TP)``; a partial for this chip goes to its final
       owner's ``cb_sum`` (the core that computed it), the others into the hub's send area ``[chip][s]``; each hub
       sends each peer its 40 tiles (fabric unicast), the final owners pull the three received partials and sum
       ``(p0 + p1) + (p2 + p3)`` by chip position in fp32, written bf16 to the output."""

    def __init__(
        self, wo_a, wo_b, mesh_device, tp: int = 4, wob_late=None, fidelity=None, timers=False, wa_late=None, recv_dram=False,
        links=None, nb_send=None, hub_index: int = 0, dnw=None,
    ):
        from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import is_column_sharded

        for w in (wo_a, wo_b):  # DRAM-interleaved, or column-sharded (a block one request)
            assert w.dtype == ttnn.bfloat8_b and w.layout == ttnn.TILE_LAYOUT, (w.dtype, w.layout)
            assert w.memory_config().buffer_type == ttnn.BufferType.DRAM
            assert not w.memory_config().is_sharded() or is_column_sharded(w), w.memory_config()
        self.col = [int(is_column_sharded(w)) for w in (wo_a, wo_b)]
        sa, sb = (tuple(int(d) for d in w.padded_shape) for w in (wo_a, wo_b))
        self.G, self.KA, self.NA = sa[1], sa[2] // _TILE, sa[3] // _TILE
        self.KB, self.NB = sb[2] // _TILE, sb[3] // _TILE
        assert self.KB == self.G * self.NA and self.NB % tp == 0, (sa, sb)
        self.NF = self.NB // tp  # this chip's output tiles
        self.ws, self.mesh, self.tp = (wo_a, wo_b), mesh_device, tp
        self.rows, self.cols = tuple(mesh_device.shape)
        assert self.cols == tp
        self.BLK = max(b for b in (32, 16, 8, 4, 2, 1) if self.KA % b == 0 and self.KB % b == 0 and b <= 16)
        self.NBA, self.NBB = self.KA // self.BLK, self.KB // self.BLK
        grid = mesh_device.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        self.n_cores = self.gx * self.gy
        assert self.gy % self.G == 0, (self.gy, self.G)
        self.per_group = self.gx * (self.gy // self.G)
        assert self.per_group > self.NA, (self.per_group, self.NA)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        # the chip hub (wo_b's row, the reduce-scatter's send and receive areas, the fabric connections) is core
        # ``hub_index`` (row-wise), 0 as the program stood; a segment puts it on a core no other phase uses (its L1)
        self.hub_index = int(hub_index)
        assert 0 <= self.hub_index < self.n_cores, (self.hub_index, self.n_cores)
        self.hub_logical = ttnn.CoreCoord(self.hub_index % self.gx, self.hub_index // self.gx)
        self.hub = ttnn.CoreRangeSet([ttnn.CoreRange(self.hub_logical, self.hub_logical)])
        noc = lambda x, y: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        self.noc = [noc(i % self.gx, i // self.gx) for i in range(self.n_cores)]
        self.X_SENDERS = min(self.gx, self.KA)
        modes = {"early": 0, "row": 1, "balanced": 2, "row_first": 3}
        self.links = int(os.environ.get("V41_SK_LINKS", 1) if links is None else links)
        assert self.links in (1, 2), self.links
        self.nb_send = int(os.environ.get("V41_SK_NBSEND", 0) if nb_send is None else nb_send)
        mode = os.environ.get("V41_SK_WOB", "balanced") if wob_late is None else wob_late
        self.wob_late = modes[mode] if isinstance(mode, str) else int(mode)
        wa_mode = os.environ.get("V41_SK_WA", "start") if wa_late is None else wa_late
        self.wa_late = {"start": 0, "row": 1}[wa_mode] if isinstance(wa_mode, str) else int(wa_mode)
        if self.wob_late in (2, 3):
            # wo_b's columns on the cores with no wo_a column first, two each, then one each on the owners;
            # a core's two columns are more than NF apart, so at most one is a final column of this chip
            owner = lambda i: 1 <= i % self.per_group <= self.NA
            others = [i for i in range(self.n_cores) if i != self.hub_index]  # the hub computes no wo_b column
            free = [i for i in others if not owner(i)]
            order = free + free + [i for i in others if owner(i)] * 2
            assert len(free) > self.NF and len(order) >= self.NB, (len(free), self.NF, len(order))
            self.bunits = [[] for _ in range(self.n_cores)]
            for j in range(self.NB):
                self.bunits[order[j]].append(j)
        else:
            others = [i for i in range(self.n_cores) if i != self.hub_index]
            self.bunits = [[] for _ in range(self.n_cores)]
            for rank, i in enumerate(others):
                self.bunits[i] = [j for j in range(self.NB) if j % (self.n_cores - 1) == rank]
        self.ub_max = max(len(u) for u in self.bunits)
        self.RING = self.NBA + self.ub_max * self.NBB
        max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        part = self.NF * X_TILE
        self.PAYLOAD = max(p for p in (4 * X_TILE, 2 * X_TILE, X_TILE) if p <= max_payload and part % p == 0)
        key = id(mesh_device)
        if key not in _GSEMS:
            all_cores = ttnn.num_cores_to_corerangeset(self.n_cores, grid, row_wise=True)
            _GSEMS[key] = (
                ttnn.create_global_semaphore(mesh_device, all_cores, 0),
                ttnn.create_global_semaphore(mesh_device, all_cores, 0),
            )
        self.gsem_ready, self.gsem_rx = _GSEMS[key]
        # SkOut's five semaphores as global semaphores on its cores (GO,
        # XREADY, GGO, QR, PARTS) and the reader's epoch word; the kernels take the addresses as compile-time words
        self.gsem_out = [ttnn.create_global_semaphore(mesh_device, self.cores, 0) for _ in range(6)]
        # V41_DNW=out: wo_b's reads on the writer; the standalone program only
        self.dnw = int("out" in DNW if dnw is None else dnw)
        if self.dnw:
            _dnw_safe()
            assert self.hub_index == 0 and not self.bunits[0], "V41_DNW=out: the hub on core 0, with no wo_b unit"
            logger.info(f"V41_DNW: SkOut dnw=1 (out) on mesh {id(mesh_device)}")
        self.fidelity = fidelity or os.environ.get("V41_SK_FIDELITY", "hifi4")
        math = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}[self.fidelity]
        self.compute = ttnn.ComputeConfigDescriptor(math_fidelity=math, fp32_dest_acc_en=True, math_approx_mode=False)
        self.timer = None
        if timers:  # the hub's and core 1's phase timestamps (sk_out_reader.cpp), one DRAM page a chip
            import torch

            self.timer = ttnn.from_torch(
                torch.zeros(1, 1, 1, 32, dtype=torch.int32),
                device=mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
        # the hub's receive area as a
        # per-chip DRAM buffer, tp - 1 pages of a peer's slice (NF tiles) each, replicated so its address is the same on
        # every chip (the peers' hubs write it through the fabric at this chip's address); one buffer a SkOut, so a layer's
        # exchange never meets another layer's, and the next step's is a model step away. cb_recv leaves the CB set.
        self.recv_dram = bool(recv_dram)
        self.recv_buf = None
        if self.recv_dram:
            import torch

            self.recv_buf = ttnn.from_torch(
                torch.zeros(self.tp - 1, self.NF * X_TILE // 2, dtype=torch.bfloat16),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )

    def _node(self, r, c):
        n = self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        return n, int(n.chip_id), int(n.mesh_id)

    def _pieces(self, o, post=None, cb_map=None, sem_base: int = 0, links=None, wres_tag: int = 0):
        """The program's pieces (the phase framework; ``SkTopk._pieces`` is the pattern): the one
        role ``out`` on the grid with its three (header, compile-time list, config), ``rt(r, col)``, ``connections(r,
        col)`` (the hub's, one a link, read through an index word), the CBs through ``cb_map`` with their specs, the
        five semaphores at the window ``sem_base`` and the io tensors and outputs. ``post``: ``(residual, post, comb)``
        of the attention site's ``hc_post``: then the outputs are ``(y, streams)``, ``streams`` =
        ``fused_hc_post(y, residual, post, comb, 4)`` built by the final owners as an epilogue; else ``(y,)``."""
        assert o.dtype == ttnn.bfloat16 and o.layout == ttnn.TILE_LAYOUT, (o.dtype, o.layout)
        assert tuple(int(d) for d in o.padded_shape) == (1, self.G, _TILE, self.KA * _TILE), o.padded_shape
        assert interleaved_dram_or_l1(o), o.memory_config()  # l1o: o in L1 (its accessor says so)
        m = (lambda i: i) if cb_map is None else (lambda i: cb_map[i])
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.NF * _TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        wa, wb = self.ws
        cb_x, cb_w, cb_xb, cb_sum, cb_scaler, cb_abs, cb_scale, cb_sbc, cb_nn, cb_t32 = (m(i) for i in range(10))
        cb_info, cb_a8, cb_bo, cb_y = m(10), m(16), m(17), m(18)
        cb_send, cb_recv, cb_hdr = m(19), m(20), m(21)
        cb_res, cb_coef, cb_csrc, cb_h, cb_new = m(11), m(12), m(13), m(22), m(23)  # post only
        streams = None
        if post is not None:
            res, pst, cmb = post
            for t in (res, pst, cmb):
                assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
                mc = t.memory_config()
                assert not mc.is_sharded() and mc.buffer_type == ttnn.BufferType.DRAM, mc
            assert tuple(int(d) for d in res.padded_shape)[-2:] == (_TILE, 4 * self.NF * _TILE), tuple(res.padded_shape)
            streams = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, _TILE, 4 * self.NF * _TILE]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            post_t = (res, pst, cmb)
            l1r.view(self.mesh, "SkOut")  # V41_L1R_VIEW
        else:
            post_t = (o, o, o)
        gready = ttnn.get_global_semaphore_address(self.gsem_ready)
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        ct_reader = [cb_x, cb_w, cb_xb, cb_sum, cb_scaler, cb_send, cb_recv, cb_hdr]
        ct_reader += [self.G, self.KA, self.NA, self.KB, self.NB, self.NF, self.BLK, self.RING, self.n_cores]
        ct_reader += [self.X_SENDERS, X_TILE, W_TILE, self.tp, self.PAYLOAD, self.wob_late, cb_info]
        ct_reader += [self.timer.buffer_address() if self.timer is not None else 0, self.noc[1].x, self.noc[1].y]
        # the segment composes SkOut on one fabric
        # link (``links=1``); the standalone keeps the object's (``self.links``)
        links = self.links if links is None else int(links)
        ct_reader += [self.wa_late] + self.col + [links, self.nb_send]
        for t in (o, wa, wb):
            ct_reader += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_reader += [int(post is not None), cb_res, cb_coef, cb_csrc, F_TILE]
        for t in post_t:
            ct_reader += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        # the DRAM receive area, appended after the post accessors (every earlier word keeps its place)
        ct_reader += [int(self.recv_dram), self.recv_buf.buffer_address() if self.recv_dram else 0]
        ct_reader += list(ttnn.TensorAccessorArgs(self.recv_buf if self.recv_dram else o).get_compile_time_args())
        GO_ = [ttnn.get_global_semaphore_address(g) for g in self.gsem_out]
        ct_reader += GO_  # GO, XREADY, GGO, QR, PARTS, the reader's epoch
        # WRES and the tag's address (a global semaphore): the weights left resident by the previous program's
        # wpf phase (sk_wpf.py); [0, 0] reads them as before
        ct_reader += [int(bool(wres_tag)), int(wres_tag)]
        ct_writer = [cb_a8, cb_bo, cb_y, cb_xb, cb_sum, cb_info, X_TILE, self.NA, self.NF, self.tp]
        ct_writer += list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
        ct_writer += [int(post is not None), cb_new, F_TILE]
        ct_writer += list(ttnn.TensorAccessorArgs(streams if streams is not None else y).get_compile_time_args())
        ct_writer += [GO_[3], GO_[4]]  # QR, PARTS
        # V41_DNW=out: the writer's wo_b words appended last, at offset V41_DNW_CTO (standalone: CTO = 0);
        # its runtime words [wo_b address, flag address] after every other
        dnw_cto = len(ct_writer)
        dnw = bool(self.dnw)
        if dnw:
            assert cb_map is None and not wres_tag, "V41_DNW=out: the standalone program, no wpf"
            ct_writer += [cb_w, self.NBA, self.NBB, self.BLK, self.NB, W_TILE, self.col[1]]
            ct_writer += list(ttnn.TensorAccessorArgs(wb).get_compile_time_args())
        self._dnw_cto = dnw_cto
        ct_compute = [cb_x, cb_w, cb_xb, cb_sum, cb_scaler, cb_abs, cb_scale, cb_sbc, cb_nn, cb_t32, cb_a8, cb_bo, cb_y]
        ct_compute += [self.KA, self.KB, self.BLK, self.tp]
        ct_compute += [int(post is not None), cb_res, cb_coef, cb_h, cb_new]
        h = self.noc[self.hub_index]

        cbs = self._cbs(post is not None, cb_map)
        post_rd = [res.buffer_address(), pst.buffer_address(), cmb.buffer_address()] if post is not None else []
        post_wr = [streams.buffer_address()] if post is not None else []
        rows_per_group = self.gy // self.G
        this = self
        X_SENDERS = self.X_SENDERS

        def rt(r, col):
            """every kernel's runtime arguments on chip (r, col): {"out": {risc: {(x, y): [...]}}}; the hub reader's
            list ends with its units: the index word of its connection words follows (the builder's)"""
            pos = col
            peers = []
            for q in range(this.tp):
                if q == pos:
                    peers += [0, 0, 0]
                else:
                    _, chip, mesh = this._node(r, q)
                    peers += [chip, mesh, int(q > pos)]
            rd, wr, cm = {}, {}, {}
            for i in range(this.n_cores):
                cx, cy = i % this.gx, i // this.gx
                g = cy // rows_per_group
                ghub = this.noc[g * this.per_group]
                r0, r1 = this.noc[g * this.per_group], this.noc[(g + 1) * this.per_group - 1]
                local = i - g * this.per_group
                a_col = local - 1 if 1 <= local <= this.NA else NONE  # wo_a's column of group g, or none
                x_sender = local < X_SENDERS
                stripe, extra = divmod(this.KA, X_SENDERS)
                x_first = local * stripe + min(local, extra) if x_sender else 0
                x_count = (stripe + (local < extra)) if x_sender else 0
                units = this.bunits[i]
                fin = [j % this.NF for j in units if j // this.NF == pos]  # the final column this core owns
                mn = this.noc[i]
                rd[(cx, cy)] = (
                    [o.buffer_address(), wa.buffer_address(), wb.buffer_address(), int(i == this.hub_index), int(local == 0)]
                    + [h.x, h.y, ghub.x, ghub.y, r0.x, r0.y, r1.x, r1.y]
                    + list(this.noc_rect())
                    + [g, a_col, int(x_sender), x_first, x_count, pos, gready, grx, mn.x, mn.y]
                    + [fin[0] if fin else NONE]
                    + peers
                    + [len(units)]
                    + units
                    + (post_rd if fin else [])  # never the hub's: its index word and fabric args follow its units
                )
                wr[(cx, cy)] = [y.buffer_address(), h.x, h.y, g, a_col, pos, fin[0] if fin else NONE, len(units)] + units + post_wr
                if dnw:  # [wo_b, the flag word]
                    wr[(cx, cy)] = wr[(cx, cy)] + [wb.buffer_address(), grx]
                cm[(cx, cy)] = [a_col, len(units), int(bool(fin))]
            return {"out": {"reader": rd, "writer": wr, "compute": cm}}

        def connections(r, col):
            """the hub's fabric connections, one a link, to the TP neighbours, read through the index word after the
            hub reader's units (index_word True): (role, risc, logical core, link, [(has, neighbour node)], True)"""
            out_c = []
            for link in range(links):  # a connection manager a link (the segment's one)
                dirs = []
                for nb_col, has in ((col + 1, col + 1 < this.tp), (col - 1, col > 0)):
                    dirs.append((has, this._node(r, nb_col)[0] if has else None))
                out_c.append(("out", "reader", this.hub_logical, link, dirs, True))
            return out_c

        roles = {"out": {"cores": self.cores,
                         "reader": ("sk_out_reader", ct_reader, ttnn.ReaderConfigDescriptor()),
                         "writer": ("sk_out_writer", ct_writer, ttnn.WriterConfigDescriptor()),
                         "compute": ("sk_out_compute", ct_compute, self.compute if post is None else self._post_compute(cb_res, cb_coef))}}
        # sparse declarations: each id only where a kernel waits on
        # it or a remote write lands. GO (0) and GGO (2): every core (the hub's and the group hubs' multicasts, every reader
        # waits); XREADY (1): the group hubs (the x senders' increments); QR (3): the hub (the owners' writers'); PARTS (4):
        # the hub (the finals' writers') and every core with units (a final owner's own writer increments its own): a core
        # is a final on some chip's column, so the union over chips. The standalone program has the same sets.
        sems = []  # no program semaphores (``self.gsem_out``)
        io = [o, wa, wb] + ([res, pst, cmb] if post is not None else []) + ([self.recv_buf] if self.recv_dram else []) + [y] + ([streams] if streams is not None else [])
        outputs = (y, streams) if post is not None else (y,)
        from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import cb_specs_of

        pieces = OutPieces(self, roles, rt, connections, cbs, sems, io, outputs, sem_base)
        pieces.cb_specs = cb_specs_of(cbs, self._fmt_of)
        # the arena's first step: when the hub computes nothing (no wo_a column, not an x sender: the idle-core
        # hub of a segment), its send and receive areas are the only buffers it uses after the x multicast, so they may
        # share L1 with its weight ring and x row, which it never writes or reads; a pool may put them in one region
        hg = (self.hub_index // self.gx) // rows_per_group
        hub_local = self.hub_index - hg * self.per_group
        if not (1 <= hub_local <= self.NA) and hub_local >= X_SENDERS and not self.bunits[self.hub_index]:
            pieces.aliases = [(cb_send, cb_w)] + ([] if self.recv_dram else [(cb_recv, cb_x)])
        return pieces

    def __call__(self, o, post=None, standalone=False):
        """The standalone program from the pieces (its kernels the one-phase wrappers): ``y``, or ``(y,
        streams)`` with ``post``. Under ``V41_SK_SEG=b`` the decode tile's call with ``post`` is deferred: the
        pieces are kept for the layer's router call, which runs them as the first phase of segment B (``sk_seg``), and
        ``y`` and ``streams`` come back allocated, not written; ``standalone`` forces the program (the check's reference)."""
        if not standalone and self.__dict__.get("_defer", False):
            assert post is not None, "V41_SK_SEG=b: SkOut without its hc_post epilogue cannot head segment B"
            pieces = self._pieces(o, post, cb_map=sk_seg.OUT_CB_MAP, sem_base=sk_seg.OUT_SEMS, links=1)  # the segment's one link
            sk_seg.pend_out(self, pieces, o, post)
            return pieces.outputs
        pieces = self._pieces(o, post)
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for col in range(self.cols):
                me, _, _ = self._node(r, col)
                rt = pieces.rt(r, col)
                kernels, index = [], {}
                for role in pieces.order():
                    for risc in ("reader", "writer", "compute"):
                        name, ct, config = pieces.roles[role][risc]
                        ra = ttnn.RuntimeArgs()
                        for (x, yy), args in rt[role][risc].items():
                            ra[x][yy] = list(args)
                        index[(role, risc)] = len(kernels)
                        from models.demos.deepseek_v3_d_p.tt.v41.sk_carry import skx_defines

                        dl = skx_defines(self, exchange=True) if name in ("sk_out_reader", "sk_out_writer") else []
                        if name == "sk_out_writer" and l1r.DEADW and post is not None:  # y unread: the streams are
                            dl = list(dl) + [("V41_L1R_DEADW_Y", "1")]
                        if self.dnw and name in ("sk_out_reader", "sk_out_writer"):  # V41_DNW=out
                            dl = list(dl) + [("V41_DNW_WOB", "1")]
                            if name == "sk_out_writer":
                                dl = dl + [("V41_DNW_CTO", str(self._dnw_cto))]
                        kernels.append(ttnn.KernelDescriptor(kernel_source=f"{_KERNELS}/{name}.cpp", core_ranges=pieces.roles[role]["cores"],
                                                             compile_time_args=ct, runtime_args=ra, config=config, **({"defines": dl} if dl else {})))
                sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cores, initial_value=0) for s, cores in pieces.sems]
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=pieces.cbs)
                hl = self.hub_logical
                ref = prog.kernels[index[("out", "reader")]].runtime_args[hl.x][hl.y]
                ref.append(len(ref) + 1)  # the index word: the connection words follow it
                for role, risc, core, link, dirs, _index_word in pieces.connections(r, col):
                    for has, nb in dirs:
                        ref.append(int(has))
                        if has:
                            ref.extend(ttnn.setup_fabric_connection(me, nb, link, prog, core))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op(pieces.io, mpd)
        return pieces.outputs if post is not None else pieces.outputs[0]

    def _cbs(self, post: bool, cb_map=None) -> list:
        """The program's CBs (also read by the budget probe), indices as :meth:`__call__` names them, through
        ``cb_map`` (a segment relocates them); ``self._fmt_of`` records each index's (format, page) for the pool."""
        m = (lambda i: i) if cb_map is None else (lambda i: cb_map[i])
        cb_x, cb_w, cb_xb, cb_sum, cb_scaler, cb_abs, cb_scale, cb_sbc, cb_nn, cb_t32 = (m(i) for i in range(10))
        cb_info, cb_a8, cb_bo, cb_y = m(10), m(16), m(17), m(18)
        cb_send, cb_recv, cb_hdr = m(19), m(20), m(21)
        cb_res, cb_coef, cb_csrc, cb_h, cb_new = m(11), m(12), m(13), m(22), m(23)  # post only
        fmt_of = self._fmt_of = {}

        def cb(index, fmt, pages, page, cores=None):
            fmt_of[(index, str(cores or self.cores))] = (fmt, page)
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores or self.cores, format_descriptors=[f])

        bf = ttnn.bfloat16
        cbs = [
            cb(cb_x, bf, self.KA, X_TILE),
            cb(cb_w, ttnn.bfloat8_b, self.RING * self.BLK, W_TILE),
            cb(cb_xb, bf, self.KB, X_TILE),
            cb(cb_sum, bf, self.tp, X_TILE),
            cb(cb_scaler, bf, 1, X_TILE),
            cb(cb_abs, bf, 1, X_TILE),
            cb(cb_scale, bf, 1, X_TILE),
            cb(cb_sbc, bf, 1, X_TILE),
            cb(cb_nn, bf, 1, X_TILE),
            cb(cb_t32, ttnn.float32, 2, F_TILE),
            cb(cb_info, ttnn.uint32, 1, 64),
            cb(cb_a8, bf, 1, X_TILE),
            cb(cb_bo, bf, 2, X_TILE),
            cb(cb_y, bf, 1, X_TILE),
            cb(cb_send, bf, (self.tp - 1) * self.NF, X_TILE, self.hub),
            cb(cb_hdr, ttnn.uint32, 6 + (self.tp - 1) * (self.NF * X_TILE // self.PAYLOAD), 256, self.hub),
        ]
        if not self.recv_dram:  # with the receive area in DRAM the hub has no cb_recv
            cbs.append(cb(cb_recv, bf, (self.tp - 1) * self.NF, X_TILE, self.hub))
        if post:
            f32 = ttnn.float32
            cbs += [
                cb(cb_res, f32, 4, F_TILE),
                cb(cb_coef, f32, 20, F_TILE),
                cb(cb_csrc, f32, 2, F_TILE),
                cb(cb_h, bf, 1, X_TILE),
                cb(cb_new, f32, 4, F_TILE),
            ]
        return cbs

    def _post_compute(self, cb_res, cb_coef):
        """``self.compute`` with the epilogue's fp32 operands unpacked straight to DST."""
        c = ttnn.ComputeConfigDescriptor(
            math_fidelity=self.compute.math_fidelity, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[cb_res] = modes[cb_coef] = ttnn.UnpackToDestMode.UnpackToDestFp32
        c.unpack_to_dest_mode = modes
        return c

    def noc_rect(self):
        c00, c11 = self.noc[0], self.noc[-1]
        return c00.x, c00.y, c11.x, c11.y




class OutPieces:
    """What :meth:`SkOut._pieces` returns: ``roles["out"]`` = {"cores", "reader": (phase name, compile-time
    list, config), "writer": ..., "compute": ...}; ``rt(r, col)``; ``connections(r, col)``; ``cbs`` (+ ``cb_specs``);
    ``sems`` [(id, cores)]; ``io``; ``outputs``; ``sem_base``."""

    def __init__(self, out, roles, rt, connections, cbs, sems, io, outputs, sem_base):
        self.out, self.roles, self.rt, self.connections, self.cbs, self.sems = out, roles, rt, connections, cbs, sems
        self.io, self.outputs, self.sem_base = io, outputs, sem_base

    def order(self):
        return ["out"]

    def sem_descs(self):
        return list(self.sems)

    def role_mask(self, role, rt_role, core) -> int:
        """the core's roles as bits from its reader arguments: 0 the chip hub, 1 a wo_a owner, 2 an x sender, 3
        a final owner, 4 a core with wo_b units, 5 a group hub (sk_out_reader.cpp's argument order)"""
        rd = rt_role["reader"][core]
        tp = self.out.tp
        n_b = rd[28 + 3 * tp]
        return (int(rd[3]) | (int(rd[18] != NONE) << 1) | (int(rd[19]) << 2) | (int(rd[27] != NONE) << 3)
                | (int(n_b > 0) << 4) | (int(rd[4]) << 5))


def _column_copy(w, mesh_device):
    """A column-sharded DRAM copy of ``w`` (``decode_dense.column_memory_config``), made at build, before any
    capture: a block of a column's K tiles is one request (111.9 us against 124.6 interleaved)."""
    from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import column_memory_config

    mc = column_memory_config(mesh_device, int(w.padded_shape[-2]))
    return ttnn.to_device(ttnn.from_device(w), mesh_device, memory_config=mc)


RECV_DRAM = os.environ.get("V41_SK_OUT_RECV_DRAM", "0") == "1"  # the hub's receive area in DRAM


def sk_out_for(attn) -> SkOut:
    """The layer's :class:`SkOut`, built at its first decode call (before any capture). ``V41_SK_OUT_COL`` (default
    1): on column-sharded copies of ``wo_a`` / ``wo_b`` (20 MB a chip a layer more DRAM), else the layer's own."""
    sk = getattr(attn, "_sk_out", None)
    if sk is None:
        wa, wb = attn.wo_a, attn.wo_b
        if os.environ.get("V41_SK_OUT_COL", "1") == "1":
            wa, wb = _column_copy(wa, attn.mesh_device), _column_copy(wb, attn.mesh_device)
        extra = ""
        if sk_seg.WITH_OUT:  # segment B whole: the hub on the idle core, the call deferred to the router's
            for var in ("V41_SK_POST_CHECK", "V41_SK_CHECK"):
                assert not int(os.environ.get(var, "0") or 0), f"V41_SK_SEG=b: {var} would read SkOut's outputs before the segment writes them"
            sk = attn._sk_out = SkOut(wa, wb, attn.mesh_device, tp=attn.tp, hub_index=sk_seg.OUT_HUB, recv_dram=RECV_DRAM)
            sk._defer = True
            extra = f", hub {sk_seg.OUT_HUB}, deferred to the router's call (V41_SK_SEG=b)"
        else:
            sk = attn._sk_out = SkOut(wa, wb, attn.mesh_device, tp=attn.tp, recv_dram=RECV_DRAM)
        if RECV_DRAM:
            extra += ", the receive area in DRAM (V41_SK_OUT_RECV_DRAM=1)"
        from models.demos.deepseek_v3_d_p.tt.v41.sk_carry import XTRIM

        if XTRIM:
            extra += f", the exchange trimmed to rows 0-{int(XTRIM) - 1} (V41_L1I_XTRIM={XTRIM})"
        logger.info(f"SkOut installed (layer {getattr(attn, 'layer', None)}){extra}")  # a line a layer to confirm it took
    return sk
