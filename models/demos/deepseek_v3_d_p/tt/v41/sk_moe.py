# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode MoE's phases as one program a chip.

``V41_SK_MOE=tail``: the MoE's tail. On the baseline's decode MoE (the stock ``TtMoe`` with replicated experts, a
64-row tile whose rows 32 to 63 repeat 0 to 31) the tail is

    post_combine_reduce (the weighted top-k sum, 64 rows)  ->  the legacy TP reduce-scatter (64 rows)
    the shared expert's three matmuls and activation        ->  its own TP reduce-scatter
    the add of the two, then the decoder's slice to 32 rows

:class:`SkMoeTail` is one JIT ``generic_op`` program a chip (``MeshProgramDescriptor`` over the stage's TP rows) on
the first 32 rows only: each worker core builds its column tiles' K weighted products from the combine rows
(``moe_tail.py``'s reader) and the shared expert's partial as a (K + 1)-th product of weight 1.0, accumulates them
in fp32, and the TP reduce-scatter is ``SkOut``'s in-program exchange (the hub sends each peer its quarter over the
fabric; each final owner sums the four chip partials ``(p0 + p1) + (p2 + p3)`` in fp32). The shared expert runs its
matmuls as before but leaves its partial (:class:`SkSharedPartial`) instead of reduce-scattering it, and returns
None so ``TtMoe.forward`` skips the add. Kernels ``kernels/sk_tail_{reader,compute,writer}.cpp``.

Not bit-identical: the reference sums the products in ``post_combine_reduce``'s order, rounds to bf16, reduces
the chips in the collective's order and adds the separately reduced shared output in bf16; here one fp32 sum a
chip, one bf16 rounding of the chip partial, a fixed chip order.

``V41_SK_MOE=topk``: the router's ``moe_grouped_topk`` (one expert group; two cores, one 32-row tile each, 79.9 us
a call on stage 0) as :class:`SkTopk`, a program over 45 cores (``kernels/sk_topk_*.cpp``).
``V41_SK_MOE=route`` (implies ``topk``): the same program also does the replica gate's SP index all-gather and
``replica_route`` (``expert_replica.py``) on its out core, with a fabric exchange between the column's SP chips.

``V41_SK_MOE=gate`` (with ``route``): the gate's matvec and its TP all-reduce in the same program
(``_device_matmul``'s ``ttnn.matmul`` and ``all_reduce_async`` replaced): column core n and ``KS - 1`` helpers each
take a K segment of logits column n (rows 0 to 31), the column core sums them (fp32) into the bf16 chip partial, a
hub sends the 12 chip partials to the TP peers over the fabric, and each column core sums the four in a fixed order
(fp32), so every chip gets the same logits. ``V41_SK_GATE_KS`` sets ``KS`` (default 4).

``V41_SK_MOE=shared`` (with ``gate`` and ``tail``): the same program also exchanges the qdq'd expert input
over TP (the x all-gather the dispatch reads) and runs the shared expert on five grid rows beside the router's cores
(kernels/sk_shared_*.cpp): the gate / up columns by K quarter, the GLU on owner cores, the down columns on every core,
the chip partial left for the tail (``TtMoe``'s all-gather and the shared expert's three matmuls and GLU replaced).

``V41_SK_MOE=rmout`` (with ``route``): the out core also writes the virtual indices row-major (the
dispatch's layout: ``TtMoe``'s untilize skipped) and the SP all-gather of the virtual index tiles (the stationary
pipe's: ``StashRoutingSetup``'s all-gather replaced), word for word what those programs make.

``V41_SK_MOE_CHECK=<n>``: the first ``n`` calls a layer also run the reference tail and log the difference over
the real rows (eager steps only: a host read)."""

import os

import ttnn

SK_MOE = frozenset(p for p in os.environ.get("V41_SK_MOE", "").split(",") if p)
assert SK_MOE <= {
    "tail", "topk", "route", "gate", "shared", "rmout", "ep", "epx", "rank", "fixed", "wgx", "pre", "xs", "homes",
    "repair", "tbl", "seg", "one", "early", "earlyc",
}, SK_MOE
# V41_SK_MOE=...,homes: fixed's static homes read from V41_SKM_HOMES, a JSON
# {layer: {slot: 0 | 1}} (1: the second home) fitted on recorded selections, in place of the order's parity
HOMES = os.environ.get("V41_SKM_HOMES", "")
assert "homes" not in SK_MOE or "fixed" in SK_MOE, "V41_SK_MOE=homes: fixed's homes from a table"
assert ("homes" in SK_MOE) == bool(HOMES), "V41_SK_MOE=homes and V41_SKM_HOMES=<json> go together"
assert not ({"rank", "fixed"} & SK_MOE) or "route" in SK_MOE, "V41_SK_MOE=rank / fixed is the route's choice"
assert not {"rank", "fixed"} <= SK_MOE, "V41_SK_MOE: rank or fixed, not both"
# V41_SK_MOE=...,repair: after the step's greedy choice the
# out core runs the one-move repair (RANKROUTE 3; expert_replica.ReplicaPlan.choose(repair=True) is its host copy). The
# per-step choice's refinement: not with rank or fixed, which replace the choice
assert "repair" not in SK_MOE or ("route" in SK_MOE and not {"rank", "fixed"} & SK_MOE), (
    "V41_SK_MOE=repair refines the route's per-step choice: with route, without rank / fixed")
assert "xs" not in SK_MOE or "epx" in SK_MOE, "V41_SK_MOE=xs: the x senders build the epx x row"
assert "pre" not in SK_MOE or "epx" in SK_MOE, "V41_SK_MOE=pre: the FFN prologue without the placement (epx)"
# V41_SK_MOE=...,tbl: the FFN's tables read once a chip (core 0)
# and multicast, not read by all 120 cores; the standalone SkEpFfn only (a segment's kernels carry no such define)
assert "tbl" not in SK_MOE or "ep" in SK_MOE, "V41_SK_MOE=tbl: the FFN's table hand-out (ep)"
# V41_SK_MOE=...,seg: SkTopk (with the shared expert) and SkEpFfn each run through the
# phase composer as a one-phase segment (sk_phase.run_phases: segments p1a and ca, gen_seg.py's kernels), on the arena's
# generic CBs (V41_SK_CBS=arena: one host CB a program, each role's extents written into the cores' CB interface from
# the phase's table), still two programs: the CB layer proved before any merge
SEG1 = "seg" in SK_MOE
assert not SEG1 or {"ep", "epx", "xs", "pre", "shared"} <= SK_MOE, "V41_SK_MOE=seg: the composed forms of the baseline's programs"
assert not SEG1 or os.environ.get("V41_SK_CBS", "pool") == "arena", "V41_SK_MOE=seg runs on the arena (V41_SK_CBS=arena)"
assert not SEG1 or not ({"tbl"} & SK_MOE), "V41_SK_MOE=seg: the segment kernels carry no tbl define"
# V41_SK_MOE=...,one: SkTopk (with the shared expert) and SkEpFfn as ONE program, the
# segment tf (gen_seg.py: the router's or the shared expert's phase, then the FFN's) on the arena; SkTopk's call is
# deferred (its outputs allocated, its program not run) and composed with the FFN's call that follows it in the decode
# MoE (no device operation between them reads its outputs). ``early``: the FFN phase's readers issue their first
# pass's gate / up reads once the router's out core has written the counts and set their early flag, not at the gate.
ONE = "one" in SK_MOE
EARLY = "early" in SK_MOE
assert not ONE or {"ep", "epx", "xs", "pre", "shared", "rmout", "wgx"} <= SK_MOE, "V41_SK_MOE=one: the baseline's MoE"
assert not ONE or os.environ.get("V41_SK_CBS", "pool") == "arena", "V41_SK_MOE=one runs on the arena (V41_SK_CBS=arena)"
assert not (ONE and SEG1), "V41_SK_MOE: one or seg"
assert not EARLY or ONE, "V41_SK_MOE=early is one's"
# ``earlyc``: the out core raises the early flag at
# the counts, carrying the first pass's expert; the FFN readers issue without reading anything, core 0 after its tables
EARLYC = "earlyc" in SK_MOE
assert not EARLYC or EARLY, "V41_SK_MOE=earlyc is early's"
TF_PENDING: list = []  # one's deferred router call: [(SkTopk, its pieces)], at most one
SEG1_BAR = 9  # the composer's barrier ids (free on every core of both programs: the router's six and the shared six at 0)


def _tf_addr(t):
    try:
        return int(t.buffer_address())
    except Exception:  # a host tensor, or a tensor whose buffer is gone: matched by identity only
        return None


class _TfFreeGuard:
    """The fix: while a router call is deferred (``one``), a host-side
    ``ttnn.deallocate`` of any tensor the deferred program reads or writes (its ``io``, matched by identity or buffer
    address, so views count) is recorded, not done, and done after the composed call (:meth:`release`). TtMoe frees the
    gate's logits (the router's input under ``fold``) and ReplicaGate the top-k indices (an output) between the two
    calls. Installed only on the deferral; with ``one`` off nothing here runs."""

    logged = False

    def __init__(self, io):
        self.held = [t for t in io if t is not None]
        self.ids = {id(t) for t in self.held}
        self.addrs = {a for a in (_tf_addr(t) for t in self.held) if a is not None}
        self.skipped: list = []
        self.real = ttnn.deallocate
        ttnn.deallocate = self

    def __call__(self, t, *args, **kwargs):
        if id(t) in self.ids or _tf_addr(t) in self.addrs:
            self.skipped.append((t, args, kwargs))
            if not _TfFreeGuard.logged:
                import traceback

                from loguru import logger

                _TfFreeGuard.logged = True
                where = traceback.extract_stack(limit=2)[0]  # the caller
                logger.warning(f"V41_SK_MOE one: a free of the deferred router call's tensor skipped until the composed "
                               f"call (first only): {tuple(t.shape)} {t.dtype} {t.layout} address {_tf_addr(t)}, "
                               f"io index {next((i for i, h in enumerate(self.held) if h is t), None)}, "
                               f"from {where.filename}:{where.lineno} {where.line}")
            return None
        return self.real(t, *args, **kwargs)

    def release(self) -> int:
        """the composed call is enqueued: ttnn.deallocate back, then the skipped frees, in their order"""
        ttnn.deallocate = self.real
        for t, args, kwargs in self.skipped:
            self.real(t, *args, **kwargs)
        return len(self.skipped)


assert "wgx" not in SK_MOE or {"rmout", "ep"} <= SK_MOE, "V41_SK_MOE=wgx: the out core's gathered tiles for ep's FFN"
assert "epx" not in SK_MOE or {"ep", "shared"} <= SK_MOE, "V41_SK_MOE=epx: ep's FFN, x from the router (shared)"
assert "ep" not in SK_MOE or "tail" in SK_MOE, "V41_SK_MOE=ep: the tail sums the partials (tt/v41/sk_ep.py)"
assert "rmout" not in SK_MOE or "route" in SK_MOE, "V41_SK_MOE=rmout is the route's out core"
assert "shared" not in SK_MOE or {"gate", "tail"} <= SK_MOE, "V41_SK_MOE=shared needs gate and tail"
assert "gate" not in SK_MOE or "route" in SK_MOE, "V41_SK_MOE=gate is folded into the route's program"
CHECK = int(os.environ.get("V41_SK_MOE_CHECK", "0"))
# V41_SK_MOE_TIMERS=1: wall-clock stamps of the MoE's programs, a DRAM page a program a
# layer (the router's out core: SkTopk's twelve phase stamps; the FFN's core 0 and the tail's first final owner:
# their writer's start and end), read once after the run by read_timers()
MOE_TIMERS = os.environ.get("V41_SK_MOE_TIMERS", "0") == "1"
# V41_SKM_SEL=<path>: every SkTopk call's row-major virtual indices kept alive
# (sel_kept), so the harness can read a captured step's selections after each replay (sel_read). Debug only
# V41_SKM_SEL_SERVED=<path>: the served decode's selections, read by pp4_groups.DecodeGroups after each tick
SEL_SERVED = os.environ.get("V41_SKM_SEL_SERVED", "")
SEL = bool(os.environ.get("V41_SKM_SEL", "") or SEL_SERVED)
SEL_SKS = []  # (mesh id, layer, SkTopk) in first-call order
TIMERS = []  # (kind, mesh id, tensor) in creation order
from models.demos.deepseek_v3_d_p.tt.v41 import l1r  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41 import sk_post  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41 import sk_seg  # noqa: E402  (V41_SK_SEG=b)

assert not l1r.DEADW or "tail" in SK_MOE, "V41_L1R_DEADW: the tail's y (V41_SK_MOE=...,tail)"
# V41_DNW=sh / sh.r (the words are sk_attn.DNW's, checked there): the
# shared phase's weights on the writers (1) or issued after the x quarter (2); SkTopk.sh, 0 the baseline program
_DNW = frozenset(p for p in os.environ.get("V41_DNW", "").split(",") if p)
DNW_SH = 1 if "sh" in _DNW else 2 if "sh.r" in _DNW else 3 if "sh.r.d" in _DNW else 0  # 3: sh.r.d
assert not DNW_SH or not sk_seg.SK_SEG, "V41_DNW=sh / sh.r: not with V41_SK_SEG (the flag word)"
assert not l1r.C or {"one", "ep", "epx", "shared", "rmout", "wgx", "tail"} <= SK_MOE, "V41_L1R_C: the baseline's tf"

_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_TILE = 32
X_TILE, F_TILE = 2048, 4096
_GSEMS = {}  # mesh id -> (gsem_ready, gsem_rx), made once before any capture
_GSEMS_SP = {}  # mesh id -> (gsem_sp_ready, gsem_sp_rx) on the tail's SP hub (V41_SK_MOE=ep)


def timer_page(mesh, kind, words: int = 32):
    """A zeroed page (``words`` uint32, one page) in DRAM bank 0 of every chip of ``mesh``, registered for
    :func:`read_timers`."""
    import torch

    t = ttnn.from_torch(
        torch.zeros(1, 1, 1, words, dtype=torch.int32), device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    TIMERS.append((kind, id(mesh), mesh, t))
    return t


def sel_count(mesh) -> int:
    """V41_SKM_SEL: how many calls each of ``mesh``'s routers has kept."""
    return min(len(sk.sel_kept) for mid, _, sk in SEL_SKS if mid == id(mesh))


def sel_read(mesh, which: int) -> dict:
    """V41_SKM_SEL: ``{layer: int32 tensor [chips * rows, K]}``, call ``which`` of each of ``mesh``'s routers, every
    chip in the mesh's row-major order."""
    import torch

    out = {}
    for mid, layer, sk in SEL_SKS:
        if mid == id(mesh):
            h = ttnn.to_torch(sk.sel_kept[which], mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
            out[layer] = h.to(torch.int32) & 0xFFFF
    return out


def sel_live(mesh, which: int) -> dict:
    """V41_SKM_SEL_SERVED: ``sel_read`` reduced to the live rows of one chip a mesh row (the TP columns hold
    the same rows): int16 ``{layer: [live rows, K]}``; a row is live when none of its ids is the router's EV."""
    import torch

    out = {}
    rows, cols = int(mesh.shape[0]), int(mesh.shape[1])
    for mid, layer, sk in SEL_SKS:
        if mid == id(mesh):
            h = ttnn.to_torch(sk.sel_kept[which], mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
            h = h.to(torch.int32) & 0xFFFF
            ch = h.view(rows * cols, -1, h.shape[-1])
            one = torch.cat([ch[r * cols] for r in range(rows)])
            out[layer] = one[(one < sk.EV).all(dim=1)].to(torch.int16)
    return out


def read_timers() -> list:
    """Every registered page, every chip: ``{kind, mesh, chips: [[32 words] a chip]}``, meshes numbered in order of
    first use (V41_SK_MOE_TIMERS=1)."""
    order, out = [], []
    for kind, mid, mesh, t in TIMERS:
        if mid not in order:
            order.append(mid)
        h = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
        rows = [[int(v) & 0xFFFFFFFF for v in r] for r in h.reshape(int(h.shape[0]), -1).tolist()]
        out.append({"kind": kind, "mesh": order.index(mid), "chips": rows})
    return out


class SkMoeTail:
    def __init__(self, mesh_device, tp: int, hidden: int, rows: int = _TILE):
        self.mesh, self.tp, self.T = mesh_device, tp, rows
        self.mrows, self.mcols = tuple(mesh_device.shape)
        assert self.mcols == tp == 4, (tuple(mesh_device.shape), tp)
        self.H = hidden
        self.NT = hidden // _TILE  # column tiles of the hidden width
        assert self.NT % tp == 0, (hidden, tp)
        self.NF = self.NT // tp  # this chip's output tiles
        grid = mesh_device.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        self.n_cores = self.gx * self.gy
        self.TPC = next(c for c in (1, 2, 4, 5, 8) if self.NF % c == 0 and self.NT // c <= self.n_cores - 1)
        self.NW = self.NT // self.TPC
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        self.hub = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        noc = lambda i: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(i % self.gx, i // self.gx))
        self.noc = [noc(i) for i in range(self.n_cores)]
        max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        part = self.NF * X_TILE
        self.PAYLOAD = max(p for p in (4 * X_TILE, 2 * X_TILE, X_TILE) if p <= max_payload and part % p == 0)
        key = id(mesh_device)
        if key not in _GSEMS:
            _GSEMS[key] = (
                ttnn.create_global_semaphore(mesh_device, self.hub, 0),
                ttnn.create_global_semaphore(mesh_device, self.hub, 0),
            )
        self.gsem_ready, self.gsem_rx = _GSEMS[key]
        # the tail's semaphores as global semaphores on its cores: GO,
        # PARTS, OWN, COEF, SPS, SPR, SPP (0 .. 6), the SPS and SPR data words (7, 8), the reader's and the writer's epoch (9, 10)
        self.gsem_tail = [ttnn.create_global_semaphore(mesh_device, self.cores, 0) for _ in range(11)]
        # V41_SK_MOE=ep (tt/v41/sk_ep.py): the SP hub, the first core past the workers
        self.ep = "ep" in SK_MOE
        self.SPI = self.NW + 1
        assert self.SPI < self.n_cores, (self.NW, self.n_cores)
        self.sp_logical = ttnn.CoreCoord(self.SPI % self.gx, self.SPI // self.gx)
        self.sp_core = ttnn.CoreRangeSet([ttnn.CoreRange(self.sp_logical, self.sp_logical)])
        c0 = ttnn.CoreCoord(0, 0)
        self.hub_sp = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0), ttnn.CoreRange(self.sp_logical, self.sp_logical)])
        if self.ep:
            if key not in _GSEMS_SP:
                _GSEMS_SP[key] = (
                    ttnn.create_global_semaphore(mesh_device, self.sp_core, 0),
                    ttnn.create_global_semaphore(mesh_device, self.sp_core, 0),
                )
            self.gsem_sp_ready, self.gsem_sp_rx = _GSEMS_SP[key]
        self.compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        self.timer = timer_page(mesh_device, "tail") if MOE_TIMERS else None

    def _node(self, r, c):
        n = self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        return n, int(n.chip_id), int(n.mesh_id)

    def _pieces(self, combine, scores, indices, table, shared, post=None, ep=None, cb_map=None, sem_base: int = 0, hub_role: bool = False, sparse_sems: bool = False):
        """The tail program's pieces (the phase framework;
        ``SkTopk._pieces`` is the pattern): the one role ``tail`` on the grid with its three (header, compile-time list,
        config), ``rt(r, col)`` the per-core runtime lists a chip, ``connections(r, col)`` (the hub's to its TP
        neighbours and, under ``ep``, the SP hub's to its partner, link 0, both read right after the core's last
        argument: the tail must be the last phase on those cores), the CBs through ``cb_map`` with their specs for the
        pool, the program semaphores (4, 7 with ``ep``) at the window ``sem_base`` (the kernels' literal ids are
        windowed by SEMO), the io tensors and the outputs. The arguments are :meth:`__call__`'s."""
        if ep is not None:  # V41_SK_MOE=ep: (the chip's partial tile row, the gathered index tiles, the sentinel)
            ycol, vg, esent = ep
            assert self.ep, "SkMoeTail(ep=...) needs V41_SK_MOE=...,ep"
            assert ycol.dtype == ttnn.bfloat16 and ycol.layout == ttnn.TILE_LAYOUT, (ycol.dtype, ycol.layout)
            assert int(ycol.padded_shape[-1]) == self.H and int(ycol.padded_shape[-2]) == _TILE, tuple(ycol.padded_shape)
            assert vg.dtype == ttnn.uint16 and vg.layout == ttnn.TILE_LAYOUT, (vg.dtype, vg.layout)
            assert (int(vg.padded_shape[-2]) // _TILE) % self.mrows == 0, (tuple(vg.padded_shape), self.mrows)
            combine, scores, indices, table = ycol, ycol, vg, ycol
            K, TT, H = 2, self.T, self.H
        else:
            cs = tuple(int(d) for d in combine.shape)
            TT, K, H = cs[-3], cs[-2], cs[-1]
            assert H == self.H and TT >= self.T and all(d == 1 for d in cs[:-3]), cs
            assert combine.dtype == ttnn.bfloat16 and combine.layout == ttnn.ROW_MAJOR_LAYOUT, (combine.dtype, combine.layout)
            assert tuple(scores.shape)[-1] == K and scores.dtype == ttnn.bfloat16 and scores.layout == ttnn.ROW_MAJOR_LAYOUT
            assert tuple(indices.shape)[-1] == K and indices.dtype == ttnn.uint16 and indices.layout == ttnn.ROW_MAJOR_LAYOUT
            assert table.dtype == ttnn.int32 and table.layout == ttnn.ROW_MAJOR_LAYOUT, (table.dtype, table.layout)
        assert shared.dtype == ttnn.bfloat16 and shared.layout == ttnn.TILE_LAYOUT, (shared.dtype, shared.layout)
        assert int(shared.padded_shape[-1]) == H, tuple(shared.padded_shape)
        for t in (combine, scores, indices, table, shared):  # V41_L1R_C: or L1-interleaved (the accessors say which)
            assert l1r.dram_or_l1(t), t.memory_config()
        m = (lambda i: i) if cb_map is None else (lambda i: cb_map[i])
        K1 = K + 1
        table_words = int(table.shape[-1]) if ep is None else 1
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.NF * _TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        cb_act, cb_score, cb_scratch, cb_sum, cb_send, cb_recv, cb_hdr, cb_info = (m(i) for i in range(8))
        cb_out, cb_t32, cb_y = m(16), m(17), m(18)
        cb_res, cb_coef, cb_csrc, cb_h, cb_new = m(8), m(9), m(10), m(19), m(20)  # post only
        streams = None
        if post is not None:
            res, pst, cmb = post
            for t in (res, pst, cmb):
                assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
                mc = t.memory_config()
                assert not mc.is_sharded() and mc.buffer_type == ttnn.BufferType.DRAM, mc
            assert tuple(int(d) for d in res.padded_shape)[-2:] == (_TILE, 4 * self.NF * _TILE), tuple(res.padded_shape)
            assert self.NF // self.TPC == 20, (self.NF, self.TPC)  # owner o builds coefficient tile o
            streams = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, _TILE, 4 * self.NF * _TILE]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            post_t = (res, pst, cmb)
            l1r.view(self.mesh, "SkMoeTail")  # V41_L1R_VIEW
        else:
            post_t = (shared, shared, shared)
        gready = ttnn.get_global_semaphore_address(self.gsem_ready)
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        ct_reader = [cb_act, cb_score, cb_scratch, cb_sum, cb_send, cb_recv, cb_hdr, cb_info]
        ct_reader += [self.T, K, self.TPC, table_words, self.tp, self.NF, self.PAYLOAD, self.n_cores, X_TILE]
        ct_reader += [int(shared.padded_shape[-1]) // _TILE]
        for t in (combine, scores, indices, table, shared):
            ct_reader += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_reader += [int(post is not None), cb_res, cb_coef, cb_csrc, F_TILE]
        for t in post_t:
            ct_reader += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        mode = os.environ.get("V41_SK_POST_MODE", "x")  # timing variants: x, self, nomix
        ct_reader += [int(mode == "self")]
        cb_sps, cb_spr = m(11), m(12)  # V41_SK_MOE=ep: the SP hub's send and receive areas
        spn = self.noc[self.SPI]
        gtl = int(indices.padded_shape[-2]) // _TILE // self.mrows if ep is not None else 1
        ct_reader += [int(ep is not None), spn.x, spn.y, cb_sps, cb_spr, ep[2] if ep is not None else 0, self.mrows, gtl]
        ct_reader += [self.NT, self.NW]
        GT = [ttnn.get_global_semaphore_address(g) for g in self.gsem_tail]
        ct_reader += GT[:10]  # GO .. SPP, the SPS / SPR data words, the reader's epoch
        ct_writer = [cb_out, cb_sum, cb_y, cb_info, self.TPC, self.NF, self.tp, X_TILE]
        ct_writer += list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
        ct_writer += [int(post is not None), cb_new, F_TILE]
        ct_writer += list(ttnn.TensorAccessorArgs(streams if streams is not None else y).get_compile_time_args())
        ct_writer += [GT[0], GT[2], GT[1], GT[10]]  # GO, OWN, PARTS, the writer's epoch
        ct_compute = [self.TPC, K1, cb_act, cb_score, cb_out, cb_sum, cb_t32, cb_y, self.tp]
        ct_compute += [int(post is not None), cb_res, cb_coef, cb_h, cb_new, int(mode == "nomix")]
        fmt_of = {}  # (index, cores) -> (format, page) for the pool

        def cb(index, fmt, pages, page, cores=None):
            fmt_of[(index, str(cores or self.cores))] = (fmt, page)
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores or self.cores, format_descriptors=[f])

        bf = ttnn.bfloat16
        scratch = 64 + 2 * _TILE * 64 + (table_words * 4 + 63) // 64 * 64 + self.T * K * self.TPC * 64
        if ep is not None:  # the index tiles, then the partner's rows of a worker's tiles
            scratch = max(scratch, 64 + int(indices.padded_shape[-2]) // _TILE * 2048 + self.TPC * 2 * 512)
        cbs = [
            cb(cb_act, bf, K1 * self.TPC, X_TILE),
            cb(cb_score, bf, K1, X_TILE),
            cb(cb_scratch, ttnn.uint32, 1, scratch),
            cb(cb_sum, bf, self.tp * self.TPC, X_TILE),
            cb(cb_info, ttnn.uint32, 1, 64),
            cb(cb_out, bf, 2, X_TILE),
            cb(cb_t32, ttnn.float32, 2, F_TILE),
            cb(cb_y, bf, 2, X_TILE),
            cb(cb_send, bf, (self.tp - 1) * self.NF, X_TILE, self.hub),
            cb(cb_recv, bf, (self.tp - 1) * self.NF, X_TILE, self.hub),
            cb(cb_hdr, ttnn.uint32, 3, 256, self.hub_sp if ep is not None else self.hub),
        ]
        if ep is not None:
            area = self.NT * 2 * 16 * 32  # at most 16 live rows a chip
            cbs += [cb(cb_sps, bf, 1, area, self.sp_core), cb(cb_spr, bf, 1, area, self.sp_core)]
        if post is not None:
            f32 = ttnn.float32
            cbs += [
                cb(cb_res, f32, 4 * self.TPC, F_TILE),
                cb(cb_coef, f32, 20, F_TILE),
                cb(cb_csrc, f32, 2, F_TILE),
                cb(cb_h, bf, self.TPC, X_TILE),
                cb(cb_new, f32, 4 * self.TPC, F_TILE),
            ]
        h = self.noc[0]
        c00, c11 = self.noc[0], self.noc[-1]
        wdl = [("SKM_TIMER", str(self.timer.buffer_address()))] if self.timer is not None else []
        triple = {"reader": ("sk_tail_reader", ct_reader, ttnn.ReaderConfigDescriptor()),
                  "writer": ("sk_tail_writer", ct_writer, ttnn.WriterConfigDescriptor()),
                  "compute": ("sk_tail_compute", ct_compute, self.compute if post is None else self._post_compute(cb_res, cb_coef))}
        roles = {"tail": dict(cores=self.cores, **triple)}
        hub_xy = (0, 0)
        if hub_role:  # the hub core as a role of its own, ``tailh``, so the composer's hub group is that core alone
            roles = {"tail": dict(cores=_cores_but(self.gx, self.gy, hub_xy), **triple), "tailh": dict(cores=self.hub, **triple)}
        nsem = 7 if ep is not None else 4
        sems = []  # no program semaphores (``self.gsem_tail``); the sparse sets below are kept for the record
        if False and sparse_sems:
            # each id only where a kernel waits on it or a remote write lands (the fabric connections need three
            # free ids on their cores): GO (0) everywhere (the hub's multicast), PARTS (1) on the hub, OWN (2) and COEF (3)
            # on the workers, SPS (4) and SPR (5) everywhere (the SP hub's multicasts), SPP (6) on the SP hub
            workers = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(i % self.gx, i // self.gx), ttnn.CoreCoord(i % self.gx, i // self.gx)) for i in range(1, self.NW + 1)])
            sems = [(sem_base + 0, self.cores), (sem_base + 1, self.hub), (sem_base + 2, workers), (sem_base + 3, workers)]
            if ep is not None:
                sems += [(sem_base + 4, self.cores), (sem_base + 5, self.cores), (sem_base + 6, self.sp_core)]
        this = self

        def rt(r, col):
            """every kernel's runtime arguments on chip (r, col): {role: {risc: {(x, y): [...]}}}"""
            pos = col
            peers = []
            for q in range(this.tp):
                if q == pos:
                    peers += [0, 0, 0]
                else:
                    _, chip, mesh = this._node(r, q)
                    peers += [chip, mesh, int(q > pos)]
            rd, wr, cm = {}, {}, {}
            owners = [i for i in range(1, this.NW + 1) if ((i - 1) * this.TPC) // this.NF == pos]
            owner_xy = [v for i in owners for v in (this.noc[i].x, this.noc[i].y)]

            def post_args(i, fin):  # the owners' epilogue arguments, after the peers
                if post is None or not fin:
                    return []
                addrs = [res.buffer_address(), pst.buffer_address(), cmb.buffer_address()]
                return addrs + [owners.index(i), len(owners)] + owner_xy

            if ep is not None:  # the SP hub's: its global semaphores, the partner's fabric node and direction
                q = 1 - r
                _, pchip, pmesh = this._node(q, col)
                sp_args = [ttnn.get_global_semaphore_address(this.gsem_sp_ready)]
                sp_args += [ttnn.get_global_semaphore_address(this.gsem_sp_rx), pchip, pmesh, int(q > r)]
            for i in range(this.n_cores):
                cx, cy = i % this.gx, i // this.gx
                worker = 1 <= i <= this.NW
                j0 = (i - 1) * this.TPC if worker else 0
                fin = worker and j0 // this.NF == pos
                mn = this.noc[i]
                rd[(cx, cy)] = (
                    [combine.buffer_address(), scores.buffer_address(), indices.buffer_address()]
                    + [table.buffer_address() if ep is None else r, shared.buffer_address(), int(i == 0), int(worker), j0, pos]
                    + [h.x, h.y, c00.x, c00.y, c11.x, c11.y, gready, grx, mn.x, mn.y]
                    + peers
                    + post_args(i, fin)
                    + (sp_args if ep is not None and i == this.SPI else [])
                )
                wrow = [y.buffer_address(), h.x, h.y, j0, pos, int(worker)] + [
                    streams.buffer_address() if streams is not None else 0
                ]
                if this.timer is not None:  # V41_SK_MOE_TIMERS: the first final owner stamps
                    wrow = wrow + [int(fin and i == owners[0])]
                wr[(cx, cy)] = wrow
                cm[(cx, cy)] = [int(worker), int(fin)]
            if hub_role:
                return {"tail": {"reader": {k: v for k, v in rd.items() if k != hub_xy}, "writer": {k: v for k, v in wr.items() if k != hub_xy},
                                 "compute": {k: v for k, v in cm.items() if k != hub_xy}},
                        "tailh": {"reader": {hub_xy: rd[hub_xy]}, "writer": {hub_xy: wr[hub_xy]}, "compute": {hub_xy: cm[hub_xy]}}}
            return {"tail": {"reader": rd, "writer": wr, "compute": cm}}

        def connections(r, col):
            """the fabric connections to set up on chip (r, col), in the order the standalone program sets them up: the
            hub's to its TP neighbours (link 0) and, under ep, the SP hub's to its partner (link 0), both read right after
            the kernel's last argument (index_word False): (role, risc, logical core, link, [(has, neighbour node)], False)"""
            pos = col
            dirs = []
            for nb_col, has in ((col + 1, pos + 1 < this.tp), (col - 1, pos > 0)):
                dirs.append((has, this._node(r, nb_col)[0] if has else None))
            out_c = [("tailh" if hub_role else "tail", "reader", ttnn.CoreCoord(0, 0), 0, dirs, False)]
            if ep is not None:  # the SP hub's fabric connection to its partner (forward if the partner's row is after)
                dirs = [(has, this._node(1 - r, col)[0] if has else None) for has in (1 - r > r, 1 - r < r)]
                out_c.append(("tail", "reader", this.sp_logical, 0, dirs, False))
            return out_c

        if ep is not None:
            io = [combine, indices, shared] + ([res, pst, cmb] if post is not None else []) + ([y, streams] if post is not None else [y])
        elif post is not None:
            io = [combine, scores, indices, table, shared, res, pst, cmb, y, streams]
        else:
            io = [combine, scores, indices, table, shared, y]
        from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import cb_specs_of

        pieces = TailPieces(self, roles, rt, connections, cbs, sems, io, (y, streams) if post is not None else (y,), sem_base)
        pieces.cb_specs = cb_specs_of(cbs, fmt_of)
        if l1r.DEADW and post is not None:  # y unread (the streams are the output)
            wdl = wdl + [("V41_L1R_DEADW_Y", "1")]
        pieces.defines = {("tail", "writer"): wdl}
        return pieces

    def __call__(self, combine, scores, indices, table, shared, post=None, ep=None):
        """``combine``: row-major bf16 ``[1, 1, TT, K, H]`` (TT >= 32, the first 32 token rows used); ``scores``
        row-major bf16 ``[.., TT, K]``; ``indices`` row-major uint16, the same; ``table`` this chip's dispatch
        table row, int32 row-major; ``shared`` the shared expert's chip partial, bf16 TILE ``[.., TT, H]`` DRAM.
        Returns bf16 TILE ``[1, 1, 32, H / TP]`` DRAM: the routed and shared outputs reduce-scattered.

        ``post``: ``(residual, post, comb)`` of the FFN site's ``hc_post`` (``V41_SK_MHC=...,post``):
        then returns ``(y, streams)``, ``streams`` = ``fused_hc_post(y, residual, post, comb, 4)``, fp32 TILE
        ``[1, 1, 32, 4 H / TP]``, built by the final owners as an epilogue. The standalone program from the pieces
        is a program a chip."""
        pieces = self._pieces(combine, scores, indices, table, shared, post=post, ep=ep)
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.mrows):
            for col in range(self.mcols):
                me, _, _ = self._node(r, col)
                rt = pieces.rt(r, col)
                kernels = []
                for risc in ("reader", "writer", "compute"):
                    name, ct, config = pieces.roles["tail"][risc]
                    ra = ttnn.RuntimeArgs()
                    for (x, yy), args in rt["tail"][risc].items():
                        ra[x][yy] = list(args)
                    from models.demos.deepseek_v3_d_p.tt.v41.sk_carry import skx_defines

                    dl = list(pieces.defines.get(("tail", risc), [])) + (skx_defines(self, exchange=True) if risc != "compute" else [])
                    kernels.append(ttnn.KernelDescriptor(kernel_source=f"{_KERNELS}/{name}.cpp", core_ranges=pieces.roles["tail"]["cores"],
                                                         compile_time_args=ct, runtime_args=ra, config=config, **({"defines": dl} if dl else {})))
                sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cores, initial_value=0) for s, cores in pieces.sems]
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=pieces.cbs)
                for role, risc, core, link, dirs, _index_word in pieces.connections(r, col):
                    ref = prog.kernels[0].runtime_args[core.x][core.y]
                    for has, nb in dirs:
                        ref.append(int(has))
                        if has:
                            ref.extend(ttnn.setup_fabric_connection(me, nb, link, prog, core))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op(pieces.io, mpd)
        return pieces.outputs if post is not None else pieces.outputs[0]

    def _post_compute(self, cb_res, cb_coef):
        """The compute config with the epilogue's fp32 operands unpacked straight to DST (as ``_stream_mix``)."""
        c = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[cb_res] = modes[cb_coef] = ttnn.UnpackToDestMode.UnpackToDestFp32
        c.unpack_to_dest_mode = modes
        return c


class TailPieces:
    """What :meth:`SkMoeTail._pieces` returns: ``roles["tail"]`` (and ``"tailh"``, the hub core, with
    ``hub_role``) = {"cores", "reader": (phase name, compile-time list, config), "writer": ..., "compute": ...};
    ``rt(r, col)``; ``connections(r, col)``; ``cbs`` (+ ``cb_specs``); ``sems`` [(id, cores)]; ``io``; ``outputs``;
    ``sem_base``; ``defines`` {(role, risc): [(name, value)]}."""

    def __init__(self, tail, roles, rt, connections, cbs, sems, io, outputs, sem_base):
        self.tail, self.roles, self.rt, self.connections, self.cbs, self.sems = tail, roles, rt, connections, cbs, sems
        self.io, self.outputs, self.sem_base = io, outputs, sem_base

    def order(self):
        return [r for r in ("tail", "tailh") if r in self.roles]

    def sem_descs(self):
        return list(self.sems)

    def finish(self):
        pass


def _cores_but(gx: int, gy: int, xy) -> ttnn.CoreRangeSet:
    """The gx x gy grid without the core ``xy``, as rectangles (the hub role split)."""
    x0, y0 = xy
    rects = []
    if y0 > 0:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, y0 - 1)))
    if x0 > 0:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, y0), ttnn.CoreCoord(x0 - 1, y0)))
    if x0 + 1 < gx:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(x0 + 1, y0), ttnn.CoreCoord(gx - 1, y0)))
    if y0 + 1 < gy:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, y0 + 1), ttnn.CoreCoord(gx - 1, gy - 1)))
    return ttnn.CoreRangeSet(rects)


class SkSharedPartial:
    """``TtSharedExpert`` without its TP reduce-scatter: the three matmuls and the activation as ``forward`` runs them
    (same program configs, sub-device and kernel config), the ``[.., T, H]`` chip partial left in ``tail.pending``;
    returns None, so ``TtMoe.forward`` skips its final add."""

    def __init__(self, shared, tail):
        self._shared, self._tail = shared, tail

    def __getattr__(self, name):
        return getattr(self._shared, name)

    def partial(self, x):
        from models.demos.deepseek_v3_d_p.tt.moe.tt_shared_expert import (
            ACTIVATION_CLAMPED_SILU_GLU,
            clamped_silu_glu,
            get_program_configs,
        )

        s = self._shared
        assert s.activation == ACTIVATION_CLAMPED_SILU_GLU, s.activation
        if x.dtype != s.activations_dtype:
            x = ttnn.typecast(x, s.activations_dtype)
        grid = (
            s.subdevice_cores.bounding_box().grid_size()
            if s.subdevice_cores is not None
            else s.mesh_device.compute_with_storage_grid_size()
        )
        t = lambda w, d: w.padded_shape[d] // ttnn.TILE_SIZE
        gate_cfg, up_cfg, down_cfg = get_program_configs(
            grid,
            x.padded_shape[-2] // ttnn.TILE_SIZE,
            t(s.gate_proj, -2),
            t(s.gate_proj, -1),
            t(s.down_proj, -2),
            t(s.down_proj, -1),
            fuse_silu=False,
        )
        mm = lambda a, w, cfg: ttnn.matmul(
            a, w, program_config=cfg, compute_kernel_config=s.compute_kernel_config, sub_device_id=s.subdevice_id
        )
        act = clamped_silu_glu(
            mm(x, s.gate_proj, gate_cfg), mm(x, s.up_proj, up_cfg), s.clamped_silu_glu_limit,
            sub_core_grids=s.subdevice_cores,
        )
        out = mm(act, s.down_proj, down_cfg)
        ttnn.deallocate(act)
        return out

    def __call__(self, x):
        assert self._tail.pending is None, "the previous shared partial was not consumed by the tail"
        self._tail.pending = self.partial(x)
        if self._tail.checking():
            self._tail.pending_ref = self._shared(x)
        return None

    forward = __call__


class SkSharedFromRouter:
    """the shared expert whose partial the router's program (``SkTopk`` with ``shared=``) already made:
    hands it to the tail and returns None, so ``TtMoe.forward`` skips its add."""

    def __init__(self, shared, tail, sk):
        self._shared, self._tail, self._sk = shared, tail, sk

    def __getattr__(self, name):
        return getattr(self._shared, name)

    def __call__(self, x):
        assert self._tail.pending is None, "the previous shared partial was not consumed by the tail"
        xg, sp = self._sk.out
        self._sk.out = None
        self._tail.pending = sp
        return None

    forward = __call__


class SkTailReduce:
    """``TtMoe``'s reduce module replaced by :class:`SkMoeTail` (the weighted sum, the shared partial and the TP
    reduce-scatter in one program); the wrapped module stays for every other attribute and for the check."""

    def __init__(self, reduce, mesh_device, hidden: int):
        self._reduce = reduce
        self.pending = None
        self.pending_ref = None
        self.calls = 0
        self.sk = SkMoeTail(mesh_device, int(mesh_device.shape[1]), hidden)
        self.ep = None  # V41_SK_MOE=ep: the SkEpRouted whose partial this tail sums (tt/v41/sk_ep.py link_sk_ep)
        self.ep_esent = 0

    def __getattr__(self, name):
        return getattr(self._reduce, name)

    def checking(self) -> bool:
        return self.calls < CHECK

    def __call__(self, combine_output, weights=None, indices=None, expert_dispatch_table=None):
        assert weights is not None and indices is not None and expert_dispatch_table is not None
        shared, self.pending = self.pending, None
        assert shared is not None, "V41_SK_MOE=tail needs its shared partial (SkSharedPartial)"
        if shared.memory_config() != ttnn.DRAM_MEMORY_CONFIG and not ("ffn" in l1r.C and shared.memory_config() == ttnn.L1_MEMORY_CONFIG):
            s2 = ttnn.to_memory_config(shared, ttnn.DRAM_MEMORY_CONFIG)  # V41_L1R_C=ffn: the router's L1 partial read in place
            ttnn.deallocate(shared)
            shared = s2
        ep = None
        if self.ep is not None:  # V41_SK_MOE=ep: the routed expert's partial and its gathered index tiles
            (ycol, vg), self.ep.pending = self.ep.pending, None
            ep = (ycol, vg, self.ep_esent)
            idx = indices
        else:
            idx = indices if indices.dtype == ttnn.uint16 else ttnn.typecast(indices, ttnn.uint16)
        offered = sk_post.claim()  # the FFN site's hc_post as the epilogue
        if offered is not None:
            y, streams = self.sk(combine_output, weights, idx, expert_dispatch_table, shared, post=offered, ep=ep)
            sk_post.deliver(streams)
            if self.checking():
                sk_post.check("tail", y, offered, streams)
        else:
            y = self.sk(combine_output, weights, idx, expert_dispatch_table, shared, ep=ep)
        if ep is not None:
            ttnn.deallocate(ep[1])
        if self.checking() and ep is None:
            self._check(y, combine_output, weights, indices, expert_dispatch_table)
        self.calls += 1
        ttnn.deallocate(shared)
        return y

    forward = __call__

    def _check(self, y, combine_output, weights, indices, table):
        import torch
        from loguru import logger

        ref = self._reduce(combine_output, weights=weights, indices=indices, expert_dispatch_table=table)
        sref, self.pending_ref = self.pending_ref, None
        tot = ttnn.add(ttnn.squeeze(ref, dim=0) if len(ref.shape) == 4 else ref, sref)
        rows = 16
        worst, pccs = 0.0, []
        for a, b in zip(ttnn.get_device_tensors(y), ttnn.get_device_tensors(tot)):
            ta = ttnn.to_torch(a).float().reshape(-1, a.shape[-1])[:rows]
            tb = ttnn.to_torch(b).float().reshape(-1, b.shape[-1])[:rows]
            worst = max(worst, float((ta - tb).abs().max()))
            pccs.append(float(torch.corrcoef(torch.stack([ta.flatten(), tb.flatten()]))[0, 1]))
        logger.info(
            f"SkMoeTail check {id(self)} call {self.calls}: max |diff| {worst:.4g} over {rows} rows, "
            f"PCC min {min(pccs):.6f} median {sorted(pccs)[len(pccs) // 2]:.6f}, ref |max| "
            f"{max(float(ttnn.to_torch(b).float().abs().max()) for b in ttnn.get_device_tensors(tot)):.4g}"
        )
        ttnn.deallocate(tot)


def install_sk_moe_tail(v41_moe) -> None:
    """``V41_SK_MOE=tail`` on a decode MoE: its reduce module and shared expert replaced (after every other decode
    switch has installed its own)."""
    from loguru import logger

    moe = v41_moe.moe
    if isinstance(moe.reduce_module, SkTailReduce):
        return
    hidden = int(moe.shared_expert.down_proj.padded_shape[-1])
    tail = SkTailReduce(moe.reduce_module, moe.mesh_device, hidden)
    moe.reduce_module = tail
    moe.shared_expert = SkSharedPartial(moe.shared_expert, tail)
    from models.demos.deepseek_v3_d_p.tt.v41.sk_carry import XTRIM

    xt = f", the exchange trimmed to rows 0-{int(XTRIM) - 1} (V41_L1I_XTRIM={XTRIM})" if XTRIM else ""
    logger.info(f"SkMoeTail installed: hidden {hidden}, {tail.sk.NW} workers x {tail.sk.TPC} tiles, PAYLOAD {tail.sk.PAYLOAD}{xt}")


class SkTopk:
    """``moe_grouped_topk`` for one expert group on the decode MoE's tile (``TtMoEGatePrefill._device_grouped_gate_fp32``
    replaced): 12 column cores turn their logits tile into sqrt(softplus(x)) and the biased keys (fp32), 32 row cores
    each take a row's top K over the 384 keys truncated to TF32 (ties to the lower index) and weight it, one out core
    writes the weights (bf16 row-major ``[ROWS, K]``) and the indices (uint16 TILE ``[ROWS, K]``, the sentinel E past
    the padding config's real rows). Rows 32 and on repeat rows 0 to 31 (the tile is the 32-row one concatenated)."""

    def __init__(self, gate, route=None, fold=False, shared=None):
        """``route``: the layer's ``ReplicaGate`` (fused) whose choice and routing setup the program takes over.
        ``fold``: the program takes ``x`` instead of the logits and does the gate's matvec and all-reduce."""
        import struct

        cfg = gate.config
        assert cfg.n_expert_groups == 1 or cfg.n_limited_groups == cfg.n_expert_groups, (
            cfg.n_expert_groups, cfg.n_limited_groups)
        assert cfg.score_func == "sqrtsoftplus", cfg.score_func
        self.gate, self.mesh = gate, gate.mesh_device
        self.E, self.K = int(cfg.n_routed_experts), int(cfg.n_activated_experts)
        self.scale = struct.unpack("<I", struct.pack("<f", float(cfg.route_scale)))[0]
        self.NC = self.E // _TILE
        assert self.NC * _TILE == self.E, self.E
        grid = self.mesh.compute_with_storage_grid_size()
        self.gx = grid.x
        self.fold = fold
        self.rmout = "rmout" in SK_MOE if route is not None else False
        # 1 the token's own SP rank's home (rank), 2 a home fixed per expert (fixed), 0 the step's choice;
        # 3 the step's choice and the one-move repair (repair)
        self.rankroute = (
            (1 if "rank" in SK_MOE else 2 if "fixed" in SK_MOE else 3 if "repair" in SK_MOE else 0)
            if route is not None
            else 0
        )
        self.wgx = self.rmout and "wgx" in SK_MOE  # the weights' gathered tiles out
        self.rm_out = None
        self.n = self.NC + 32 + 1
        if fold:
            assert route is not None, "the gate fold runs in the route's mesh program"
            w = gate.weight
            assert w.dtype == ttnn.bfloat16 and w.layout == ttnn.TILE_LAYOUT, (w.dtype, w.layout)
            mc = w.memory_config()
            assert not mc.is_sharded() and mc.buffer_type == ttnn.BufferType.DRAM, mc
            ws = tuple(int(d) for d in w.padded_shape)
            assert ws[-1] == self.E, ws
            self.KT = ws[-2] // _TILE
            self.KS = int(os.environ.get("V41_SK_GATE_KS", "2" if shared is not None else "4"))
            assert self.KS >= 2 and self.KT % self.KS == 0, (self.KT, self.KS)
            self.LQ = self.KT // self.KS
            self.TP = int(self.mesh.shape[1])
            self.n_help = self.NC * (self.KS - 1)
            self.n += self.n_help + 1  # the helpers, then the gate hub
            assert self.n <= grid.x * grid.y, (self.n, grid)
        self.cores = ttnn.num_cores_to_corerangeset(self.n, grid, row_wise=True)
        self.shared = shared
        if shared is not None:  # five grid rows after the router's cores
            assert fold, "the shared phase runs in the gate fold's program"
            self.Y0 = -(-self.n // self.gx)
            assert self.Y0 + 5 <= grid.y, (self.n, self.gx, grid.y)
            self.wg, self.wu, self.wd = shared
            for w in shared:
                assert w.dtype == ttnn.bfloat8_b and w.layout == ttnn.TILE_LAYOUT, (w.dtype, w.layout)
            self.NI = int(self.wg.padded_shape[-1]) // _TILE
            self.HT = int(self.wd.padded_shape[-1]) // _TILE  # the hidden's column tiles (160)
            assert int(self.wg.padded_shape[-2]) == self.HT * _TILE and int(self.wd.padded_shape[-2]) == self.NI * _TILE
            self.XQ = self.HT // self.TP
            assert self.XQ == self.KT, (self.XQ, self.KT)
            self.srect = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(0, self.Y0), ttnn.CoreCoord(self.gx - 1, self.Y0 + 4))]
            )
            hub = ttnn.CoreRangeSet([ttnn.CoreRange(self._xhub_logical(), self._xhub_logical())])
            key = ("xhub", id(self.mesh))
            if key not in _GSEMS:
                _GSEMS[key] = (
                    ttnn.create_global_semaphore(self.mesh, hub, 0),
                    ttnn.create_global_semaphore(self.mesh, hub, 0),
                )
            self.gsem_xready, self.gsem_xrx = _GSEMS[key]
            self.pending_xq = None
            self.out = None
            self.sh = DNW_SH  # V41_DNW=sh / sh.r; a probe may set it on an instance
            self.fakex = os.environ.get("V41_SK_SHARED_FAKEX", "0") == "1"  # a probe without the x exchange
            self.dbg = None
            if os.environ.get("V41_SK_SHARED_DBG", "0") == "1":  # bounded waits, a record a phase core
                import torch

                self.dbg = ttnn.from_torch(
                    torch.zeros(5 * self.gx, 64, dtype=torch.int32), device=self.mesh, dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
        noc = lambda i: self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(i % self.gx, i // self.gx))
        self.noc = [noc(i) for i in range(self.n)]
        self.calls = 0
        self.route = route
        if route is not None:
            assert route.fused and route._mask is not None, "the route needs the fused replica gate"
            p = route._plan
            self.EV, self.EPCV, self.CHIPS = p.EV, p.epcv, p.chips
            self.sp = int(self.mesh.shape[0])
            assert self.sp == 2, self.sp
            out_set = ttnn.CoreRangeSet([ttnn.CoreRange(self._out_logical(), self._out_logical())])
            key = ("route", id(self.mesh))
            if key not in _GSEMS:
                _GSEMS[key] = (
                    ttnn.create_global_semaphore(self.mesh, out_set, 0),
                    ttnn.create_global_semaphore(self.mesh, out_set, 0),
                )
            self.gsem_ready, self.gsem_rx = _GSEMS[key]
            max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
            self.PAYLOAD = max(p for p in (4096, 2048) if p <= max_payload)
            self.packed = ttnn.from_torch(
                self.packed_table(p), device=self.mesh, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        if fold:
            hub = ttnn.CoreRangeSet([ttnn.CoreRange(self._hub_logical(), self._hub_logical())])
            key = ("gate", id(self.mesh))
            if key not in _GSEMS:
                _GSEMS[key] = (
                    ttnn.create_global_semaphore(self.mesh, hub, 0),
                    ttnn.create_global_semaphore(self.mesh, hub, 0),
                )
            self.gsem_gready, self.gsem_grx = _GSEMS[key]
            max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
            self.GPAYLOAD = max(p for p in (4096, 2048) if p <= max_payload)
        self.timer = None
        self.stimer = None
        if MOE_TIMERS:  # V41_SK_MOE_TIMERS: the same stamps, registered
            self.timer = timer_page(self.mesh, "topk")
            if shared is not None:  # the shared phase cores' reader and
                # writer ends, a 64-byte slot each (5 rows x gx cores, readers then writers)
                self.stimer = timer_page(self.mesh, "shared", words=2 * 5 * self.gx * 16)
        elif os.environ.get("V41_SK_TOPK_TIMERS", "0") == "1":  # the out core's phase stamps (route), a page a chip
            import torch

            self.timer = ttnn.from_torch(
                torch.zeros(1, 1, 1, 32, dtype=torch.int32), device=self.mesh, dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )

    @staticmethod
    def packed_table(plan):
        """int32 ``[1, 2 E]``: word e = first virtual id | second (0x3FF: single-homed) << 10 | e's rank in the
        two-homed placement order << 20, then the order's slots (the replica plan's table, packed for one load).
        Under ``homes`` the order is re-arranged so that each two-homed expert's rank has the parity of
        its fitted home (odd: the second), which is what ``fixed`` (RANKROUTE 2) reads; the kernel is unchanged."""
        import torch

        assert plan.EV < 0x3FF and plan.E < 0x800, (plan.EV, plan.E)
        order = SkTopk.homes_order(plan) if "homes" in SK_MOE else list(plan.order)
        rank = [0] * plan.E
        for i, e in enumerate(order):
            rank[e] = i
        words = []
        for e in range(plan.E):
            sec = plan.second_v[e]
            sec = 0x3FF if sec >= 2**31 else sec
            words.append(plan.first_v[e] | (sec << 10) | (rank[e] << 20))
        return torch.tensor([words + order], dtype=torch.int32)

    @staticmethod
    def homes_order(plan) -> list:
        """The layer's order permutation re-arranged for V41_SKM_HOMES: the two-homed experts whose
        fitted home is the second take odd positions, the others even, the single-homed fill the rest, each group
        in ``plan.order``'s relative order. Logged once a layer."""
        import json

        from loguru import logger

        table = json.load(open(HOMES))[str(plan.layer)]
        two = {e for e in range(plan.E) if plan.second_v[e] < 2**31}
        assert set(table) == {str(e) for e in two}, (plan.layer, len(table), len(two))
        want = {e: int(table[str(e)]) for e in two}
        odd = [e for e in plan.order if e in two and want[e] == 1]
        even = [e for e in plan.order if e in two and want[e] == 0]
        singles = [e for e in plan.order if e not in two]
        order = [-1] * plan.E
        for pos in range(1, plan.E, 2):
            if odd:
                order[pos] = odd.pop(0)
        for pos in range(0, plan.E, 2):
            if even:
                order[pos] = even.pop(0)
        for pos in range(plan.E):
            if order[pos] < 0:
                order[pos] = singles.pop(0)
        assert not odd and not even and not singles and sorted(order) == list(range(plan.E)), plan.layer
        assert all((i & 1) == want[e] for i, e in enumerate(order) if e in two), plan.layer
        n2 = sum(want.values())
        logger.info(f"SkTopk fitted homes (homes): layer {plan.layer}, {n2} of {len(two)} two-homed experts on the second home")
        return order

    def _out_logical(self):
        i = self.NC + 32
        return ttnn.CoreCoord(i % self.gx, i // self.gx)

    def _compute(self, cb_gp, cb_grecv):
        """HiFi4, fp32 DST; with the gate fold its fp32 partials unpacked straight to DST (exact SFPU sums)."""
        c = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        if self.fold:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[cb_gp] = modes[cb_grecv] = ttnn.UnpackToDestMode.UnpackToDestFp32
            c.unpack_to_dest_mode = modes
        return c

    def _xhub_logical(self):
        return ttnn.CoreCoord(self.gx - 1, self.Y0 + 4)

    def _shared_pieces(self, xq, xg, sp, m, S0):
        """the shared phase's kernels, CBs and semaphores on the five grid rows after the router's cores, as
        pieces (the phase framework): the role entry, its per-chip runtime lists, its CBs (indices through
        ``m``) and its six semaphores at the window ``S0``; the x hub's fabric connections are :meth:`_pieces`'."""
        gx, NI, XQ, TP = self.gx, self.NI, self.XQ, self.TP
        if self.sh:  # the log line shows the word reached the program
            from loguru import logger

            logger.info(f"V41_DNW: SkTopk shared phase sh={self.sh} ({ {1: 'sh', 2: 'sh.r', 3: 'sh.r.d'}[self.sh] })")
        nc = 5 * gx
        dbg = self.dbg if self.dbg is not None else sp
        cb_sx, cb_sw, cb_sdw, cb_srecv, cb_sact, cb_xrecv, cb_shdr, cb_sp, cb_sacto, cb_sout, cb_sgu = (m(i) for i in range(16, 27))
        W_TILE = 1088
        noc = lambda x, y: self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        a0, a1 = noc(0, self.Y0), noc(gx - 1, self.Y0 + 4)
        hub = noc(gx - 1, self.Y0 + 4)
        oy = noc(0, self.Y0 + 4).y
        ox = [noc(x, self.Y0 + 4).x for x in range(gx)]
        rowy = [noc(0, self.Y0 + q).y for q in range(TP)]
        gu_of = lambda x: [cc for cc in range(2 * NI) if cc % gx == x]
        down_of = lambda i: [d for d in range(self.HT) if d % nc == i]
        pairs_of = lambda x: [j for j in range(NI) if j % gx == x]
        n_gu = max(len(gu_of(x)) for x in range(gx))
        n_dn = max(len(down_of(i)) for i in range(nc))
        n_pr = max(len(pairs_of(x)) for x in range(gx))
        assert n_gu <= 4 and n_dn <= 4 and n_pr <= 2, (n_gu, n_dn, n_pr)
        pad = lambda v, n: v + [0] * (n - len(v))
        addrs = [xq.buffer_address(), xg.buffer_address(), self.wg.buffer_address(), self.wu.buffer_address()]
        addrs += [self.wd.buffer_address()]
        this = self

        def rt(r, c):
            me = this.mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
            peers = []
            for nb_col, n_targets in ((c + 1, TP - 1 - c), (c - 1, c)):
                if n_targets == 0:
                    peers += [0] * 7
                    continue
                nb, nchip, nmesh = this._node(r, nb_col)
                hops = [0, 0, 0, 0]
                hops[ttnn.get_eth_forwarding_direction(me, nb)] = n_targets
                peers += [1, nchip, nmesh] + hops
            rd, wr, cm = {}, {}, {}
            for y in range(this.Y0, this.Y0 + 5):
                for x in range(gx):
                    seg = y - this.Y0
                    role = 0 if seg < 4 else 1
                    gu = gu_of(x) if role == 0 else []
                    dn = down_of(seg * gx + x)
                    pr = pairs_of(x) if role == 1 else []
                    is_hub = int(role == 1 and x == gx - 1)
                    me_n = noc(x, y)
                    row = [noc(xx, y).x for xx in range(gx)]
                    rd[(x, y)] = (
                        [role, seg if role == 0 else 0, x, c, len(gu)] + pad(gu, 4) + [len(dn)] + pad(dn, 4)
                        + [len(pr), is_hub] + addrs + [row[0], row[-1], me_n.y, a0.x, a0.y, a1.x, a1.y, hub.x, hub.y]
                        + [dbg.buffer_address(), seg * gx + x]
                        + row
                        + ([ttnn.get_global_semaphore_address(this.gsem_xready)]
                           + [ttnn.get_global_semaphore_address(this.gsem_xrx)] + rowy + peers if is_hub else [])
                    )
                    wr[(x, y)] = (
                        [role, seg if role == 0 else 0, len(gu)] + pad(gu, 4) + [len(dn)] + pad(dn, 4) + [len(pr)]
                        + pad(pr, 2) + [is_hub, sp.buffer_address(), oy] + ox + [hub.x, hub.y, a0.x, a0.y, a1.x, a1.y]
                        + [dbg.buffer_address(), seg * gx + x]
                        + ([this.wg.buffer_address(), this.wu.buffer_address(), this.wd.buffer_address()]
                           if this.sh == 1 else [])  # V41_DNW=sh: after dbg_idx
                    )
                    cm[(x, y)] = [role, len(gu), len(dn), len(pr)]
            return {"reader": rd, "writer": wr, "compute": cm}

        ct_rd = [cb_sx, cb_sw, cb_sdw, cb_srecv, cb_sact, cb_xrecv, cb_shdr, NI, XQ, gx, self.GPAYLOAD, TP, W_TILE]
        ct_rd += [self.HT]
        for t in (xq, xg, self.wg, self.wu, self.wd):
            ct_rd += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_rd += [int(self.fakex)]
        skip = int(os.environ.get("V41_SK_SHARED_SKIP", "0"))  # a probe's bisection (wrong results)
        ct_rd += list(ttnn.TensorAccessorArgs(dbg).get_compile_time_args()) + [int(self.dbg is not None), skip]
        ct_wr = [cb_sp, cb_sacto, cb_sact, cb_sout, cb_srecv, NI, gx, nc]
        ct_wr += list(ttnn.TensorAccessorArgs(sp).get_compile_time_args())
        ct_wr += list(ttnn.TensorAccessorArgs(dbg).get_compile_time_args()) + [int(self.dbg is not None), cb_shdr, skip]
        if self.sh == 1:  # V41_DNW=sh: after SKIP, [XQ, W_TILE, cb_sw, cb_sdw, wg, wu, wd's accessor args]
            ct_wr += [XQ, W_TILE, cb_sw, cb_sdw]
            for t in (self.wg, self.wu, self.wd):
                ct_wr += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_cm = [cb_sx, cb_sw, cb_sp, cb_srecv, cb_sgu, cb_sacto, cb_sact, cb_sdw, cb_sout, NI, XQ]
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[cb_srecv] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        role = {"cores": self.srect,
                "reader": ("sk_shared_reader", ct_rd, ttnn.ReaderConfigDescriptor()),
                "writer": ("sk_shared_writer", ct_wr, ttnn.WriterConfigDescriptor()),
                "compute": ("sk_shared_compute", ct_cm, cfg)}

        fmt_of = {}

        def cb(index, fmt, page, pages, cores):
            fmt_of[(index, str(cores))] = (fmt, page)
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[f])

        hubset = ttnn.CoreRangeSet([ttnn.CoreRange(self._xhub_logical(), self._xhub_logical())])
        bf, b8, f32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
        cbs = [
            cb(cb_sx, bf, X_TILE, XQ, self.srect),
            cb(cb_sw, b8, W_TILE, n_gu * XQ, self.srect),
            cb(cb_sdw, b8, W_TILE, n_dn * NI, self.srect),
            cb(cb_srecv, f32, F_TILE, 8 * n_pr, self.srect),
            cb(cb_sact, bf, X_TILE, NI, self.srect),
            cb(cb_shdr, ttnn.uint32, 256, 4, self.srect),
            cb(cb_sp, f32, F_TILE, 2, self.srect),
            cb(cb_sacto, bf, X_TILE, 2, self.srect),
            cb(cb_sout, bf, X_TILE, 2, self.srect),
            cb(cb_sgu, bf, X_TILE, 2, self.srect),
            cb(cb_xrecv, bf, X_TILE, TP * XQ, hubset),
        ]
        # the six semaphores at the window S0 on the shared rows (the kernels' ids are relative; they were 6 to 11)
        sems = [(S0 + i, self.srect) for i in range(6)]
        return role, rt, cbs, sems, fmt_of

    def _hub_logical(self):
        i = self.n - 1
        return ttnn.CoreCoord(i % self.gx, i // self.gx)

    def _node(self, r, c):
        n = self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        return n, int(n.chip_id), int(n.mesh_id)

    def _pieces(self, logits, padding_config=None, cb_map=None, sem_base: int = 0):
        """The route program's pieces (the phase framework; ``SkSplit._pieces`` is the pattern): per
        role (``router`` the column, row, out, helper and gate hub cores; ``shared`` the five rows after them) and RISC
        the phase header's name, its compile-time list and config; ``rt(r, c)`` the per-core runtime lists a chip;
        ``connections(r, c)`` the fabric connections to set up; the CBs (indices through ``cb_map``); the semaphores
        (the router's six and the shared phase's six, both at the window ``sem_base``, on their own cores); the io
        tensors and the outputs; ``finish()`` the call's bookkeeping. :meth:`__call__` builds the standalone program
        from them; ``sk_phase.run_phases`` one program from several programs' pieces."""
        g = self.gate
        R = self.route
        assert R is not None, "the pieces are the route program's"
        rows = int(logits.padded_shape[-2])
        width = self.KT * _TILE if self.fold else self.E  # fold: ``logits`` is the gate's x
        assert rows % _TILE == 0 and int(logits.padded_shape[-1]) == width, tuple(logits.padded_shape)
        assert not logits.memory_config().is_sharded(), logits.memory_config()
        assert logits.dtype == ttnn.bfloat16 and logits.layout == ttnn.TILE_LAYOUT, (logits.dtype, logits.layout)
        bias = g.bias
        assert bias.dtype == ttnn.bfloat16 and bias.layout == ttnn.TILE_LAYOUT, (bias.dtype, bias.layout)
        m = (lambda i: i) if cb_map is None else (lambda i: cb_map[i])
        S0 = sem_base
        weights = ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, self.K]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        indices = ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, self.K]), ttnn.uint16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        pad = padding_config if padding_config is not None else weights
        cb_l, cb_bias, cb_u, cb_b, cb_stage, cb_tiles, cb_route = (m(i) for i in range(7))
        ct_dm = [cb_l, cb_bias, cb_u, cb_b, cb_stage, cb_tiles, self.NC, self.K, self.E, self.scale, rows]
        for t in (logits, bias, weights, indices, pad):
            ct_dm += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        virtual = ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, self.K]), ttnn.uint16, ttnn.TILE_LAYOUT, self.mesh, l1r.mc("rt")  # V41_L1R_C=rt
        )
        pages = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, self.EV]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, l1r.mc("rt")
            )
            for _ in range(3)
        ]
        offsets, totals, region = pages
        rt_t = [virtual, offsets, totals, region, self.packed, R._mask]
        mask_bytes = int(R._mask.shape[-1]) * 4
        ct_dm += [1, cb_route, self.EV, self.EPCV, self.CHIPS, mask_bytes, self.PAYLOAD]
        for t in rt_t:
            ct_dm += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_dm += [self.timer.buffer_address() if self.timer is not None else 0]
        cb_gx, cb_gw, cb_gp, cb_grecv, cb_gc, cb_gsum, cb_gsend, cb_grecvh, cb_ghdr = (m(i) for i in range(7, 16))
        gcb = [cb_gx, cb_gw, cb_grecv, cb_gsum, cb_gsend, cb_grecvh, cb_ghdr]
        if self.fold:
            ct_dm += [1, self.KS, self.LQ, self.TP] + gcb + [self.GPAYLOAD]
            ct_dm += list(ttnn.TensorAccessorArgs(self.gate.weight).get_compile_time_args())
        else:
            ct_dm += [0, 2, 1, 4] + gcb + [4096] + list(ttnn.TensorAccessorArgs(weights).get_compile_time_args())
        cb_vrm = m(27)
        vrm = vg = None
        if self.rmout:
            vrm = ttnn.allocate_tensor_on_device(
                ttnn.Shape([rows, self.K]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, l1r.mc("rt")
            )
            vg = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.sp * rows, self.K]), ttnn.uint16, ttnn.TILE_LAYOUT, self.mesh,
                l1r.mc("rt"),
            )
            ct_dm += [1, cb_vrm] + list(ttnn.TensorAccessorArgs(vrm).get_compile_time_args())
            ct_dm += list(ttnn.TensorAccessorArgs(vg).get_compile_time_args())
        else:
            ct_dm += [0, cb_vrm] + list(ttnn.TensorAccessorArgs(weights).get_compile_time_args()) * 2
        ct_dm += [int(self.rankroute)]  # RANKROUTE, after the rmout arguments
        wgt = None
        if self.wgx:  # SkEpRouted.gather_weights's output, made by the out core
            wgt = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.sp * rows, self.K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                l1r.mc("rt"),
            )
            ct_dm += [1] + list(ttnn.TensorAccessorArgs(wgt).get_compile_time_args())
        else:
            ct_dm += [0] + list(ttnn.TensorAccessorArgs(weights).get_compile_time_args())
        G = int(self.fold)
        ct_sig = [cb_u, cb_b, G, cb_gp, cb_gc, cb_gsum, cb_grecv, cb_gsend]
        ct_cm = [cb_l, cb_bias, cb_u, cb_b, G, cb_gx, cb_gw, cb_gp, cb_grecv, cb_gc, cb_gsum]
        ct_cm += [self.LQ, self.KS, self.TP] if self.fold else [1, 2, 4]
        out = self.noc[self.NC + 32]
        cx = [self.noc[i].x for i in range(self.NC)]
        cy = [self.noc[i].y for i in range(self.NC)]
        rx = [self.noc[self.NC + r].x for r in range(32)]
        ry = [self.noc[self.NC + r].y for r in range(32)]
        addrs = [logits.buffer_address(), bias.buffer_address(), weights.buffer_address(), indices.buffer_address()]
        addrs += [padding_config.buffer_address() if padding_config is not None else 0, out.x, out.y]

        fmt_of = {}  # (index, cores) -> (format, page) for the pool

        def cb(index, fmt, page, pages=1):
            fmt_of[(index, str(self.cores))] = (fmt, page)
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=self.cores, format_descriptors=[f])

        # stage, tiles and route are scratch areas the dm kernel addresses by get_write_ptr alone (no push, pop
        # or wait), so their page is 64 B, which lets a pool share their region with any CB; the bytes are the same
        cbs = [
            cb(cb_l, ttnn.bfloat16, X_TILE),
            cb(cb_bias, ttnn.bfloat16, X_TILE),
            cb(cb_u, ttnn.float32, F_TILE),
            cb(cb_b, ttnn.float32, F_TILE),
            cb(cb_stage, ttnn.uint32, 64, 32),
            cb(cb_tiles, ttnn.uint32, 64, (2 * X_TILE + 64 + 512) // 64),
        ]
        if self.rmout:
            cbs.append(cb(cb_vrm, ttnn.uint16, 64 * rows))
        if self.fold:
            NC, TP = self.NC, self.TP
            cbs += [
                cb(cb_gx, ttnn.bfloat16, X_TILE, self.LQ),
                cb(cb_gw, ttnn.bfloat16, X_TILE, self.LQ),
                cb(cb_gp, ttnn.float32, F_TILE),
                cb(cb_grecv, ttnn.float32, F_TILE, self.KS - 1),
                cb(cb_gc, ttnn.bfloat16, X_TILE),
                cb(cb_gsum, ttnn.bfloat16, X_TILE, TP),
                cb(cb_gsend, ttnn.bfloat16, X_TILE, NC),
                cb(cb_grecvh, ttnn.bfloat16, X_TILE, TP * NC),
                cb(cb_ghdr, ttnn.uint32, 256, 3),
            ]
        p = R._plan
        route_bytes = 64 + 2 * (rows // _TILE) * X_TILE + (2 * p.E * 4 + 63) // 64 * 64
        route_bytes += (mask_bytes + 63) // 64 * 64 + p.E * 4 + (p.E + 63) // 64 * 64 + 3 * self.EV * 4
        if self.wgx:  # the weight tiles' area (aligned) after the route's
            route_bytes += 64 + 2 * (rows // _TILE) * X_TILE
        assert route_bytes % 64 == 0, route_bytes
        cbs.append(cb(cb_route, ttnn.uint32, 64, route_bytes // 64))
        roles = {"router": {"cores": self.cores,
                            "reader": ("sk_topk_dm", ct_dm, ttnn.ReaderConfigDescriptor()),
                            "writer": ("sk_topk_sig", ct_sig, ttnn.WriterConfigDescriptor()),
                            "compute": ("sk_topk_compute", ct_cm, self._compute(cb_gp, cb_grecv))}}
        sems = [(S0 + s, self.cores) for s in range(6 if self.fold else 2)]
        io = [logits, bias, weights, indices] + ([padding_config] if padding_config is not None else [])
        ol = self._out_logical()
        sio = []
        xq = xg = sp = None
        shared_rt = None
        if self.shared is not None:  # the qdq'd expert input in, the gathered x and the shared partial out
            xq, self.pending_xq = self.pending_xq, None
            assert xq is not None, "V41_SK_MOE=shared: the expert input was not handed to the router"
            assert xq.dtype == ttnn.bfloat16 and xq.layout == ttnn.TILE_LAYOUT, (xq.dtype, xq.layout)
            assert not xq.memory_config().is_sharded(), xq.memory_config()
            xs = tuple(int(d) for d in xq.padded_shape)
            assert xs[-1] == self.XQ * _TILE and xs[-2] == rows, xs
            xg = ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(xq.shape)[:-1] + [self.HT * _TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                l1r.mc("ffn") if "ffn" in l1r.C else xq.memory_config(),  # V41_L1R_C=ffn: L1 whatever xq's
            )
            sp = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, _TILE, self.HT * _TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                l1r.mc("ffn"),
            )
            sio = [xq, xg, sp, self.wg, self.wu, self.wd]
            srole, shared_rt, scbs, ssems, sfmt = self._shared_pieces(xq, xg, sp, m, S0)
            roles["shared"] = srole
            cbs = cbs + scbs
            fmt_of.update(sfmt)
            sems = sems + ssems
        gready = ttnn.get_global_semaphore_address(self.gsem_ready)
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        this = self

        def rt(r, c):
            """every kernel's runtime arguments on chip (r, c): {role: {risc: {(x, y): [...]}}}"""
            me, _, _ = this._node(r, c)
            q = 1 - r
            _, pchip, pmesh = this._node(q, c)
            extra = [t.buffer_address() for t in rt_t] + [r, pchip, pmesh, int(q > r), gready, grx, out.x, out.y]
            if this.rmout:  # before the out core's fabric connection arguments
                extra = extra + [vrm.buffer_address(), vg.buffer_address()]
            if this.wgx:  # RA + 16, before the fabric connection arguments
                extra = extra + [wgt.buffer_address()]
            d2, s2, c2 = {}, {}, {}
            if this.fold:
                hub = this.noc[this.n - 1]
                gargs = [this.gate.weight.buffer_address(), c, hub.x, hub.y]
                gtail = [ttnn.get_global_semaphore_address(this.gsem_gready)]
                gtail += [ttnn.get_global_semaphore_address(this.gsem_grx)]
                for nb_col, n_targets in ((c + 1, this.TP - 1 - c), (c - 1, c)):  # a line multicast a side
                    if n_targets == 0:
                        gtail += [0] * 7
                        continue
                    nb, nchip, nmesh = this._node(r, nb_col)
                    hops = [0, 0, 0, 0]
                    hops[ttnn.get_eth_forwarding_direction(me, nb)] = n_targets
                    gtail += [1, nchip, nmesh] + hops
            for i in range(this.n):
                x, y = i % this.gx, i // this.gx
                role, idx = (0, i) if i < this.NC else (1, i - this.NC) if i < this.NC + 32 else (2, 0)
                if this.fold and i > this.NC + 32:  # the gate's helpers, then its hub
                    h = i - this.NC - 33
                    role, idx = (4, h // (this.KS - 1)) if h < this.n_help else (5, 0)
                row = [role, idx] + addrs + cx + cy + (extra if role == 2 else [])
                if this.fold:
                    q_seg = h % (this.KS - 1) + 1 if role == 4 else 0
                    if role in (0, 4, 5):  # the gate's arguments (the out core's are unchanged)
                        row = row + gargs + [q_seg] + (gtail if role == 5 else [])
                d2[(x, y)] = row
                if this.fold:
                    grole = {0: 1, 4: 2}.get(role, 0)
                    dst = hub if role == 0 else this.noc[idx] if role == 4 else hub
                    me_noc = this.noc[i]
                    s2[(x, y)] = [int(role == 0), 32] + rx + ry + [grole, idx, q_seg, dst.x, dst.y, c, me_noc.x, me_noc.y]
                    c2[(x, y)] = [int(role == 0), grole]
                else:
                    s2[(x, y)] = [int(role == 0), 32] + rx + ry
                    c2[(x, y)] = [int(role == 0)]
            out_rt = {"router": {"reader": d2, "writer": s2, "compute": c2}}
            if shared_rt is not None:
                out_rt["shared"] = shared_rt(r, c)
            return out_rt

        def connections(r, c):
            """the fabric connections to set up on chip (r, c), in the order the standalone program sets them up:
            (role, risc, logical core, link, [(has, neighbour node) a direction], False); their words follow the
            kernel's runtime list, as the kernels read them (``arg_idx`` after their last argument, not an index word)"""
            me, _, _ = this._node(r, c)
            q = 1 - r
            out_c = []
            if this.shared is not None and not this.fakex:  # the x hub's connections, link 1 (the gate hub's: 0)
                dirs = []
                for nb_col, has in ((c + 1, c + 1 < this.TP), (c - 1, c > 0)):
                    dirs.append((has, this._node(r, nb_col)[0] if has else None))
                out_c.append(("shared", "reader", this._xhub_logical(), 1, dirs, False))
            if this.fold:  # the gate hub's connections to its TP neighbours (after all its arguments)
                dirs = []
                for nb_col, has in ((c + 1, c + 1 < this.TP), (c - 1, c > 0)):
                    dirs.append((has, this._node(r, nb_col)[0] if has else None))
                out_c.append(("router", "reader", this._hub_logical(), 0, dirs, False))
            dirs = [(has, this._node(q, c)[0] if has else None) for has in (q > r, q < r)]  # forward, then backward
            out_c.append(("router", "reader", ol, 0, dirs, False))
            return out_c

        gio = [self.gate.weight] if self.fold else []
        rio = ([vrm, vg] if self.rmout else []) + ([wgt] if self.wgx else [])
        io = io + [virtual, offsets, totals, region, self.packed, R._mask] + gio + sio + rio
        outputs = (weights, indices, virtual, (offsets, totals, region))

        def finish():
            if this.rmout:
                this.rm_out = (vrm, vg, wgt)
                if SEL:  # keep this call's indices (a capture's buffer stays its replays')
                    if not hasattr(this, "sel_kept"):
                        this.sel_kept = []
                        SEL_SKS.append((id(this.mesh), int(getattr(getattr(R, "_plan", None), "layer", -1)), this))
                    this.sel_kept.append(vrm)
            if this.shared is not None:
                this.out = (xg, sp)
            this.calls += 1

        from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import cb_specs_of

        pieces = TopkPieces(self, roles, rt, connections, cbs, sems, io, outputs, finish, (vrm, vg, wgt, xg, sp), S0)
        pieces.defines = {}  # read by the composer in segment tf only
        if self.stimer is not None and self.shared is not None:
            sd = [("SKM_STIMER", str(self.stimer.buffer_address()))]
            pieces.defines[("shared", "reader")] = sd
            pieces.defines[("shared", "writer")] = list(sd)
        if self.shared is not None and self.sh:  # V41_DNW=sh / sh.r: the shared reader's and writer's define
            for risc in ("reader", "writer"):
                sd = pieces.defines.get(("shared", risc), [])
                pieces.defines[("shared", risc)] = sd + [("V41_DNW_SH", str(self.sh))]
        if EARLY and getattr(self, "early", None) is not None:  # the out core's flag, the grid's rectangle
            pieces.defines[("router", "reader")] = list(self.early)
        pieces.fidelity_in_kernel = {"shared"}  # sk_shared_compute.hpp's matmuls are HiFi2 whatever the kernel's fidelity
        pieces.cb_specs = cb_specs_of(cbs, fmt_of)
        return pieces

    def __call__(self, logits, actual_isl=None, padding_side="right", padding_config=None, actual_start=0, standalone=False):
        g = self.gate
        if padding_config is None and actual_isl is not None:
            padding_config = g.build_padding_config(actual_isl, padding_side, actual_start)
        assert padding_side == "right", padding_side
        if self.route is None:
            return self._call_plain(logits, padding_config)
        if not standalone and sk_seg.SEG_B:  # segment B, the deferred FFN split then this program as one
            entry = sk_seg.take_split(logits)
            if entry is not None:
                return sk_seg.run_b(self, entry, logits, padding_config)
        pieces = self._pieces(logits, padding_config)
        if ONE and not standalone and self.shared is not None:  # deferred to the FFN's call
            assert not TF_PENDING, "V41_SK_MOE=one: the previous router call was not composed with its FFN"
            pieces.finish()  # bookkeeping only (rm_out, out, calls): the tensors are the program's outputs
            pieces.guard = _TfFreeGuard(pieces.io)  # no host-side free of its tensors before the composed call
            TF_PENDING.append((self, pieces))
            return pieces.outputs
        if SEG1 and not standalone and self.shared is not None:  # through the composer, p1a
            from loguru import logger

            from models.demos.deepseek_v3_d_p.tt.v41.sk_phase import run_phases

            run_phases([pieces], "p1a", self.mesh, self.sp, self.TP, self._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEG1_BAR)
            if not getattr(self, "_seg1_logged", False):
                self._seg1_logged = True
                logger.info(f"V41_SK_MOE seg: SkTopk through the composer (p1a), the arena {run_phases.last_pool.get('arena')} B")
            return pieces.outputs
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.sp):
            for c in range(int(self.mesh.shape[1])):
                me, _, _ = self._node(r, c)
                rt = pieces.rt(r, c)
                kernels, index = [], {}
                for role in pieces.order():
                    for risc in ("reader", "writer", "compute"):
                        name, ct, config = pieces.roles[role][risc]
                        ra = ttnn.RuntimeArgs()
                        for (x, y), args in rt[role][risc].items():
                            ra[x][y] = list(args)
                        index[(role, risc)] = len(kernels)
                        dl = {}  # the shared phase's end stamps, timers only
                        if role == "shared" and risc in ("reader", "writer") and self.stimer is not None:
                            dl = {"defines": [("SKM_STIMER", str(self.stimer.buffer_address()))]}
                        if role == "shared" and risc in ("reader", "writer") and self.sh:  # V41_DNW=sh / sh.r
                            dl = {"defines": dl.get("defines", []) + [("V41_DNW_SH", str(self.sh))]}
                        kernels.append(ttnn.KernelDescriptor(kernel_source=f"{_KERNELS}/{name}.cpp", core_ranges=pieces.roles[role]["cores"],
                                                             compile_time_args=ct, runtime_args=ra, config=config, **dl))
                sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cores, initial_value=0) for s, cores in pieces.sems]
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=pieces.cbs)
                for role, risc, core, link, dirs, _index_word in pieces.connections(r, c):
                    ref = prog.kernels[index[(role, risc)]].runtime_args[core.x][core.y]
                    for has, nb in dirs:
                        ref.append(int(has))
                        if has:
                            ref.extend(ttnn.setup_fabric_connection(me, nb, link, prog, core))
                coord = ttnn.MeshCoordinate(r, c)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op(pieces.io, mpd)
        pieces.finish()
        return pieces.outputs

    def _call_plain(self, logits, padding_config):
        """The program without the route (``V41_SK_MOE=topk`` alone), as it stood."""
        g = self.gate
        rows = int(logits.padded_shape[-2])
        width = self.KT * _TILE if self.fold else self.E  # fold: ``logits`` is the gate's x
        assert rows % _TILE == 0 and int(logits.padded_shape[-1]) == width, tuple(logits.padded_shape)
        assert not logits.memory_config().is_sharded(), logits.memory_config()
        assert logits.dtype == ttnn.bfloat16 and logits.layout == ttnn.TILE_LAYOUT, (logits.dtype, logits.layout)
        bias = g.bias
        assert bias.dtype == ttnn.bfloat16 and bias.layout == ttnn.TILE_LAYOUT, (bias.dtype, bias.layout)
        weights = ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, self.K]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        indices = ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, self.K]), ttnn.uint16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        pad = padding_config if padding_config is not None else weights
        cb_l, cb_bias, cb_u, cb_b, cb_stage, cb_tiles, cb_route = 0, 1, 2, 3, 4, 5, 6
        ct_dm = [cb_l, cb_bias, cb_u, cb_b, cb_stage, cb_tiles, self.NC, self.K, self.E, self.scale, rows]
        for t in (logits, bias, weights, indices, pad):
            ct_dm += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rt = [weights] * 6
        ct_dm += [0, cb_route, 1, 1, 1, 4, 4096]
        for t in rt:
            ct_dm += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_dm += [self.timer.buffer_address() if self.timer is not None else 0]
        cb_gx, cb_gw, cb_gp, cb_grecv, cb_gc, cb_gsum, cb_gsend, cb_grecvh, cb_ghdr = range(7, 16)
        gcb = [cb_gx, cb_gw, cb_grecv, cb_gsum, cb_gsend, cb_grecvh, cb_ghdr]
        ct_dm += [0, 2, 1, 4] + gcb + [4096] + list(ttnn.TensorAccessorArgs(weights).get_compile_time_args())
        cb_vrm = 27
        ct_dm += [0, cb_vrm] + list(ttnn.TensorAccessorArgs(weights).get_compile_time_args()) * 2
        ct_dm += [int(self.rankroute)]
        ct_dm += [0] + list(ttnn.TensorAccessorArgs(weights).get_compile_time_args())
        G = int(self.fold)
        ct_sig = [cb_u, cb_b, G, cb_gp, cb_gc, cb_gsum, cb_grecv, cb_gsend]
        ct_cm = [cb_l, cb_bias, cb_u, cb_b, G, cb_gx, cb_gw, cb_gp, cb_grecv, cb_gc, cb_gsum]
        ct_cm += [self.LQ, self.KS, self.TP] if self.fold else [1, 2, 4]
        out = self.noc[self.NC + 32]
        cx = [self.noc[i].x for i in range(self.NC)]
        cy = [self.noc[i].y for i in range(self.NC)]
        rx = [self.noc[self.NC + r].x for r in range(32)]
        ry = [self.noc[self.NC + r].y for r in range(32)]
        dm, sig, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        addrs = [logits.buffer_address(), bias.buffer_address(), weights.buffer_address(), indices.buffer_address()]
        addrs += [padding_config.buffer_address() if padding_config is not None else 0, out.x, out.y]
        for i in range(self.n):
            x, y = i % self.gx, i // self.gx
            role, idx = (0, i) if i < self.NC else (1, i - self.NC) if i < self.NC + 32 else (2, 0)
            dm[x][y] = [role, idx] + addrs + cx + cy
            sig[x][y] = [int(role == 0), 32] + rx + ry
            cm[x][y] = [int(role == 0)]

        def cb(index, fmt, page, pages=1):
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=self.cores, format_descriptors=[f])

        cbs = [
            cb(cb_l, ttnn.bfloat16, X_TILE),
            cb(cb_bias, ttnn.bfloat16, X_TILE),
            cb(cb_u, ttnn.float32, F_TILE),
            cb(cb_b, ttnn.float32, F_TILE),
            cb(cb_stage, ttnn.uint32, 32 * 64),
            cb(cb_tiles, ttnn.uint32, 2 * X_TILE + 64 + 512),
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_topk_dm.cpp",
                core_ranges=self.cores,
                compile_time_args=ct_dm,
                runtime_args=dm,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_topk_sig.cpp",
                core_ranges=self.cores,
                compile_time_args=ct_sig,
                runtime_args=sig,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_topk_compute.cpp",
                core_ranges=self.cores,
                compile_time_args=ct_cm,
                runtime_args=cm,
                config=self._compute(cb_gp, cb_grecv),
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=self.cores, initial_value=0) for s in range(6 if self.fold else 2)]
        io = [logits, bias, weights, indices] + ([padding_config] if padding_config is not None else [])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        if self.calls < CHECK:
            self._check(weights, indices, logits, padding_config)
        self.calls += 1
        return weights, indices

    def _check(self, weights, indices, logits, padding_config):
        from loguru import logger

        ref_w, ref_i = self.reference(logits, padding_config)
        res = compare_topk(weights, indices, ref_w, ref_i)
        logger.info(f"SkTopk check {id(self)} call {self.calls}: {res}")
        ttnn.deallocate(ref_w)
        ttnn.deallocate(ref_i)

    def reference(self, logits, padding_config):
        g, cfg = self.gate, self.gate.config
        return ttnn.experimental.deepseek_prefill.moe_grouped_topk(
            logits,
            g.bias,
            n_groups=cfg.n_expert_groups,
            summed_experts_per_group=cfg.n_expert_groups // cfg.n_limited_groups,
            topk_groups=cfg.n_limited_groups,
            n_activated_experts=cfg.n_activated_experts,
            route_scale=cfg.route_scale,
            stable_sort=True,
            epsilon=1e-20,
            score_func=cfg.score_func,
            padding_config=padding_config,
            weights_layout=ttnn.ROW_MAJOR_LAYOUT if cfg.n_activated_experts <= 32 else ttnn.TILE_LAYOUT,
        )



class TopkPieces:
    """What :meth:`SkTopk._pieces` returns: ``roles[role]`` = {"cores", "reader": (phase name, compile-time
    list, config), "writer": ..., "compute": ...}; ``rt(r, c)``; ``connections(r, c)``; ``cbs``; ``sems`` [(id,
    cores)]; ``io``; ``outputs``; ``finish()``; ``extra`` = (vrm, vg, wgt, xg, sp), the outputs the call keeps on the
    object (``rm_out``, ``out``); ``sem_base`` the semaphore window."""

    def sem_descs(self):
        return list(self.sems)

    def role_mask(self, role, rt_role, core) -> int:
        """the dm's role (its first runtime argument) as a bit; the shared rows' kernels take no mask"""
        if role != "router":
            return 0xFFFFFFFF
        return 1 << int(rt_role["reader"][core][0])

    def __init__(self, topk, roles, rt, connections, cbs, sems, io, outputs, finish, extra, sem_base):
        self.topk, self.roles, self.rt, self.connections, self.cbs, self.sems = topk, roles, rt, connections, cbs, sems
        self.io, self.outputs, self.finish, self.extra, self.sem_base = io, outputs, finish, extra, sem_base

    def order(self):
        return [r for r in ("router", "shared") if r in self.roles]


def compare_topk(w, i, rw, ri, real=None) -> dict:
    """Per chip: rows whose index set differs, max |weight diff| over rows with the same set, shapes."""
    import torch

    out = {"shape": [list(w.shape), list(rw.shape), list(i.shape), list(ri.shape)], "layouts": [str(i.layout), str(ri.layout)]}
    sets_differ, order_differ, wmax, chips = 0, 0, 0.0, 0
    for a, b, c, d in zip(*(ttnn.get_device_tensors(t) for t in (w, rw, i, ri))):
        ta, tb = ttnn.to_torch(a).float().reshape(-1, a.shape[-1]), ttnn.to_torch(b).float().reshape(-1, b.shape[-1])
        tc = ttnn.to_torch(c).to(torch.int64).reshape(-1, c.shape[-1])
        td = ttnn.to_torch(d).to(torch.int64).reshape(-1, d.shape[-1])
        n = tc.shape[0] if real is None else real
        for r in range(n):
            if not torch.equal(tc[r], td[r]):
                order_differ += 1
                if set(tc[r].tolist()) != set(td[r].tolist()):
                    sets_differ += 1
                    continue
            # weights compared expert by expert
            ma = dict(zip(tc[r].tolist(), ta[r].tolist()))
            mb = dict(zip(td[r].tolist(), tb[r].tolist()))
            wmax = max(wmax, max(abs(ma[e] - mb[e]) for e in ma))
        chips += 1
    out.update({"chips": chips, "rows_order_differ": order_differ, "rows_set_differ": sets_differ, "w_max_diff": wmax})
    return out


def install_sk_topk(v41_moe) -> None:
    """``V41_SK_MOE=topk``: the stock gate's ``_device_grouped_gate_fp32`` replaced by :class:`SkTopk` (the
    replica gate, when installed, wraps the stock gate and is unchanged)."""
    from loguru import logger

    gate = v41_moe.moe.gate
    stock = getattr(gate, "_gate", gate)
    if isinstance(stock.__dict__.get("_device_grouped_gate_fp32"), SkTopk):
        return
    sk = SkTopk(stock)
    stock._device_grouped_gate_fp32 = sk
    logger.info(f"SkTopk installed: E {sk.E}, K {sk.K}, {sk.n} cores")


def install_sk_route(v41_moe) -> None:
    """``V41_SK_MOE=route``: :class:`SkTopk` with the replica route on the layer's fused ``ReplicaGate``: the stock
    gate's top-k returns the virtual indices' companion pages to the replica gate, whose ``_choose`` then only hands
    them on (no SP all-gather, no ``replica_route`` program)."""
    from loguru import logger

    rg = v41_moe.moe.gate
    assert hasattr(rg, "_plan") and rg.fused, "V41_SK_MOE=route needs V41_EP_REPLICAS with V41_EP_ROUTE_OFFSETS=1"
    # the rank rule needs both homes in one column (the partner arm)
    assert "rank" not in SK_MOE or rg._plan.arm == "partner12", f"V41_SK_MOE=rank needs partner12, not {rg._plan.arm}"
    stock = rg._gate
    if stock.__dict__.get("_sk_route") is not None:
        return
    fold = "gate" in SK_MOE
    if fold:  # the gate's matvec and all-reduce in the program; the stock gate hands x through
        from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode

        assert stock.fallback_mode == GateComputeMode.DEVICE_FP32, stock.fallback_mode
    shared_w = None
    moe = v41_moe.moe
    if "shared" in SK_MOE:  # the shared expert's weights, column-sharded copies, for the router's program
        from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import _column_copy

        assert isinstance(moe.reduce_module, SkTailReduce), "V41_SK_MOE=shared after the tail"
        base = moe.shared_expert._shared if isinstance(moe.shared_expert, SkSharedPartial) else moe.shared_expert
        assert float(base.clamped_silu_glu_limit) == 10.0, base.clamped_silu_glu_limit  # the SFPU GLU's limit
        shared_w = tuple(_column_copy(w, moe.mesh_device) for w in (base.gate_proj, base.up_proj, base.down_proj))
    sk = SkTopk(stock, route=rg, fold=fold, shared=shared_w)
    if fold:
        stock.__dict__["_device_matmul"] = lambda x: x
    if shared_w is not None:
        moe.shared_expert = SkSharedFromRouter(base, moe.reduce_module, sk)
        moe.sk_expert_x = lambda xq: setattr(sk, "pending_xq", xq)
        moe.sk_gathered = lambda: sk.out[0]
    stash = {}

    def topk(logits, **kwargs):
        w, i, virtual, pages = sk(logits, **kwargs)
        stash["v"] = (virtual, pages)
        return w, i

    def choose(indices):
        virtual, pages = stash.pop("v")
        rg.drop_pending()
        if sk.rmout:  # the row-major virtual indices go on (TtMoe's to_layout is then a no-op)
            virtual = sk.rm_out[0]
        rg.pending = (virtual, pages)
        return virtual

    stock.__dict__["_device_grouped_gate_fp32"] = topk
    rg.__dict__["_choose"] = choose
    if sk.rmout:  # the stationary pipe's SP all-gather of the virtual index tiles is the program's
        from models.demos.deepseek_v3_d_p.tt.v41.moe_c1 import StashRoutingSetup

        assert isinstance(moe.routing_setup, StashRoutingSetup), type(moe.routing_setup)
        moe.routing_setup.__dict__["gather"] = lambda idx: sk.rm_out[1]
    if sk.wgx:  # the FFN's gathered weights are the out core's (no tilize, no all_gather)
        from models.demos.deepseek_v3_d_p.tt.v41.sk_ep import SkEpRouted

        assert isinstance(moe.routed_expert, SkEpRouted), "V41_SK_MOE=wgx: ep's routed expert"
        moe.routed_expert.wg_source = lambda: sk.rm_out[2]
    if ONE:  # the FFN that composes this router's deferred call
        from models.demos.deepseek_v3_d_p.tt.v41.sk_ep import SkEpRouted

        assert isinstance(moe.routed_expert, SkEpRouted), "V41_SK_MOE=one: ep's routed expert"
        sk.early = moe.routed_expert.ffn.early_defines if EARLY else None
    stock._sk_route = sk
    gate_note = ", row-major and gathered indices out" if sk.rmout else ""
    gate_note += ", the gathered weights out (wgx)" if sk.wgx else ""
    gate_note += ", timers" if sk.timer is not None and MOE_TIMERS else ""
    gate_note += f", the gate folded (KS {sk.KS}, LQ {sk.LQ}, {sk.n} cores)" if fold else ""
    if shared_w is not None:
        gate_note += f", the x exchange and the shared expert (NI {sk.NI}, rows {sk.Y0} to {sk.Y0 + 4})"
    logger.info(f"SkTopk with the replica route installed: E {sk.E}, EV {sk.EV}, K {sk.K}, PAYLOAD {sk.PAYLOAD}{gate_note}")
