# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: E501  (the record's long lines as written)
"""The phase descriptor emitter (the persistent stage kernels):
the words the generic kernels a RISC read
(kernels/phase/skp_desc.hpp) instead of compile-time arguments, built from the pieces the programs already build
(``SkSplit._pieces``: its ``cb_specs``, compute configs and ``rt(r, col)`` lists).

Two halves. The PURE half (no ``ttnn``: ``python3 -I sk_persist.py --selfcheck`` runs it on any host) encodes a phase
row from plain numbers: :func:`unpack_formats` / :func:`pack_formats` reproduce tt-metal's ``data_format.cpp``
(``get_unpack_dst_formats`` :187-225, ``get_pack_src_formats`` :237-375 at 86549a77711) for the formats these programs
use, so the four format bytes a CB are what the JIT's ``chlkc_descriptors.h`` would hold for the same CB and compute
config; :func:`layout` places a phase's extents in the arena; :func:`phase_row` packs the row. The TTNN half
(:func:`split_rows`, imported lazily) walks ``SkSplit._pieces`` and emits one row a core. The device never sees this
file: the words go into a ``generic_op``'s runtime arguments (``TAB = 0``, the probe's form) or a DRAM table.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

# --- tt_backend_api_types.hpp's DataFormat values (the JIT emits them as uint8 a CB)
F32, F16, BFP8, BFP4, TF32, BF16, BFP8_B, BFP4_B, U16, I32, U32, INVALID = 0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 24, 255
_TTNN_TO_DF = {"FLOAT32": F32, "BFLOAT16": BF16, "BFLOAT8_B": BFP8_B, "BFLOAT4_B": BFP4_B, "UINT32": U32, "UINT16": U16, "INT32": I32}
_EXP_B = {BF16, BFP8_B, BFP4_B}

# --- the row (skp_desc.hpp)
R_HDR, R_NSHP, CBW, CB_NONE = 23, 16, 5, 0xFF
K_SPLIT, K_OUT, K_ROUTER, K_SHARED, K_FFN, K_TAIL, K_QKV = range(7)
P_WORDS = 15  # the program prefix before the rectangles
# the split's logical slots (sk_mhc.py's numbering, skp_split_dm.hpp's Slot) and its SHP words / FLAGS
SPLIT_NSLOT = 37
SPLIT_SHP = ("KT", "BK", "S", "TP", "MIX_COL", "NCN", "N", "NU", "SCOL", "CT", "iters", "eps_bits", "inv_width_bits", "eps_entry_bits", "inv_w_bits", "norm_eps_bits")
F_NORM, F_SFPU, F_QDQ, F_QDQ_DIAG = 1, 2, 4, 8
ROLE_PROJ, ROLE_HUB, ROLE_CN = 0, 1, 2


def unpack_formats(fmt: int, to_dest: bool, fp32_dest_acc: bool = True) -> tuple[int, int]:
    """(unpack_src_format, unpack_dst_format) of a CB under a compute config: data_format.cpp get_unpack_dst_formats
    (:187-225): a Float32 source unpacks to Float32 when the index's UnpackToDestMode is set, else to the conditional
    format (Tf32 with fp32 DST, Float16_b without); an exp-b source (bf16, bfp8_b, bfp4_b) to Float16_b; an integer
    source to itself. The check vector in :func:`selfcheck` is a JIT-generated header of this family's programs."""
    if fmt == INVALID:
        return INVALID, INVALID
    if fmt == F32:
        if to_dest:
            return F32, F32
        return F32, TF32 if fp32_dest_acc else BF16
    if fmt == BF16:
        return BF16, BF16
    if fmt in (BFP8_B, BFP4_B):  # to itself (sk_out_compute's bfp8_b w: 6, 6; sk_ep_compute's bfp4_b: 7, 7), not bf16
        return fmt, fmt
    if fmt in (U32, U16, I32):
        return fmt, fmt
    raise ValueError(f"format {fmt} is not one these programs use")


def pack_formats(fmt: int, fp32_dest_acc: bool = True, bfp8_pack_precise: bool = False) -> tuple[int, int]:
    """(pack_src_format, pack_dst_format) of an output CB: data_format.cpp get_pack_src_formats (:237-375): with fp32
    DST a Float32 output packs from Float32, an exp-b output from Float16_b (bfp8 from Float32 only when
    bfp8_pack_precise), an integer output from itself. The exp-b rule for bfp outputs is unexercised here (no program of
    the inventory packs bfp8 or bfp4)."""
    if fmt == INVALID:
        return INVALID, INVALID
    if fmt == F32:
        return F32, F32
    if fmt == BF16:
        return BF16, BF16
    if fmt in (BFP8_B, BFP4_B):  # the JIT arrays of this family's programs: bfp8_b packs from bfp8_b, bfp4_b from bfp8_b
        return BFP8_B, fmt
    if fmt in (U32, U16, I32):
        return fmt, fmt
    raise ValueError(f"format {fmt} is not one these programs use")


@dataclass
class CB:
    """One logical slot of a phase on a core class: the physical index it takes, its extent and its four formats."""

    slot: int
    index: int
    page: int
    npages: int
    fmt: int
    to_dest: bool = False
    base: int = 0

    @property
    def size(self) -> int:
        return self.page * self.npages

    def words(self) -> list[int]:
        usrc, udst = unpack_formats(self.fmt, self.to_dest)
        psrc, pdst = pack_formats(self.fmt)
        assert self.index < 64 and self.npages < (1 << 24), (self.index, self.npages)
        return [self.index | (self.npages << 8), self.base, self.size, self.page, usrc | (udst << 8) | (psrc << 16) | (pdst << 24)]


def layout(cbs: list[CB], arena_base: int, arena_size: int, align: int = 64) -> int:
    """Place a phase's extents from ``arena_base`` upward (0: the bases are OFFSETS from the arena's base, which the
    kernels read back from the host's one CB, skp_desc.hpp arena_base), each aligned to ``align`` bytes (the CB
    allocator's alignment is 16; 64 keeps a DRAM read's L1 destination at the source's alignment modulo 64, the Blackhole
    rule), in slot order; two CBs that share an index (the split's cb_x / cb_xsq) share the extent (the first placed
    one's). Returns the bytes used; asserts the phase fits the arena."""
    by_index: dict[int, int] = {}
    top = arena_base
    for cb in cbs:
        if cb.index in by_index:
            cb.base = by_index[cb.index]
            continue
        top = -(-top // align) * align
        cb.base = top
        by_index[cb.index] = top
        top += cb.size
    assert top - arena_base <= arena_size, (top - arena_base, arena_size, "the phase's extents exceed the arena")
    return top - arena_base


def phase_row(kind: int, flags: int, shp: list[int], cbs: list[CB], roles: list[int], rt_r: list[int], rt_w: list[int], rt_c: list[int], nslot: int) -> list[int]:
    """The row's words (skp_desc.hpp): [KIND, FLAGS, NCB, NROLE, NRT_R, NRT_W, NRT_C, SHP x 16] + NCB entries of CBW
    words indexed by logical slot (an unused slot's index is CB_NONE) + the role words + the three runtime lists."""
    assert len(shp) <= R_NSHP, len(shp)
    shp = list(shp) + [0] * (R_NSHP - len(shp))
    entries: dict[int, list[int]] = {}
    for cb in cbs:
        assert cb.slot not in entries, ("one entry a slot", cb.slot)
        entries[cb.slot] = cb.words()
    row = [kind, flags, nslot, len(roles), len(rt_r), len(rt_w), len(rt_c)] + shp
    assert len(row) == R_HDR, len(row)
    for s in range(nslot):
        row += entries.get(s, [CB_NONE, 0, 0, 0, INVALID | (INVALID << 8) | (INVALID << 16) | (INVALID << 24)])
    row += list(roles) + list(rt_r) + list(rt_w) + list(rt_c)
    return [int(w) & 0xFFFFFFFF for w in row]


def program_args(nph: int, rows: list[list[int]], *, bar: int = 0, go: int = 0, epoch: int = 0, wdone: int = 0, hub_xy: tuple[int, int] = (0, 0), nbar: int = 0, flag_cb: int = 62, row_id: int = 0, rects: list[list[int]] | None = None, conns: list[list[int]] | None = None, arena_cb: int = 63, scr: int = 0, tab: int = 0, tab_page: int = 0) -> list[int]:
    """One core's runtime arguments: the prefix (skp_desc.hpp), the hub's rectangles, the connection words (the index
    word of each connection filled by the caller once the program exists, as sk_phase.run_phases does), then
    ``[off_k] x NPH`` and the rows inline (TAB == 0), or the offsets 0 when the rows are a DRAM table."""
    rects = rects or []
    conns = conns or []
    args = [nph, tab, tab_page, scr, arena_cb, bar, go, epoch, wdone, hub_xy[0], hub_xy[1], nbar, flag_cb, row_id, len(rects)]
    assert len(args) == P_WORDS
    for r in rects:
        assert len(r) == 5, r
        args += r
    args.append(len(conns))
    for c in conns:
        assert len(c) == 3, c
        args += c
    off0 = len(args)
    args += [0] * nph
    if tab == 0:
        for k, row in enumerate(rows):
            args[off0 + k] = len(args)
            args += row
    assert len(args) <= 4096, (len(args), "kernel.cpp's max_runtime_args_tensix")
    return args


def decode_row(row: list[int]) -> dict:
    """The inverse of :func:`phase_row`, for the self-check and for reading a row back off a dump."""
    kind, flags, ncb, nrole, nr, nw, nc = row[:7]
    shp = row[7:R_HDR]
    cbs = []
    for s in range(ncb):
        w = row[R_HDR + CBW * s : R_HDR + CBW * (s + 1)]
        if w[0] & 0xFF == CB_NONE:
            continue
        cbs.append({"slot": s, "index": w[0] & 0xFF, "npages": w[0] >> 8, "base": w[1], "size": w[2], "page": w[3],
                    "usrc": w[4] & 0xFF, "udst": (w[4] >> 8) & 0xFF, "psrc": (w[4] >> 16) & 0xFF, "pdst": w[4] >> 24})
    a = R_HDR + CBW * ncb
    return {"kind": kind, "flags": flags, "shp": shp, "cbs": cbs, "roles": row[a : a + nrole], "rt_r": row[a + nrole : a + nrole + nr],
            "rt_w": row[a + nrole + nr : a + nrole + nr + nw], "rt_c": row[a + nrole + nr + nw : a + nrole + nr + nw + nc]}


# --- the split (sk_mhc.py SkSplit._pieces), the pure part: the CB list of a role from the shapes
@dataclass
class SplitShape:
    KT: int = 160
    BK: int = 8
    S: int = 20
    TP: int = 4
    MIX_COL: int = 24
    NCN: int = 20
    N: int = 4
    NU: int = 2
    SCOL: int = 31
    CT: int = 40
    iters: int = 20
    eps_bits: int = 0
    inv_width_bits: int = 0
    eps_entry_bits: int = 0
    inv_w_bits: int = 0
    norm_eps_bits: int = 0
    norm: bool = True
    qdq: bool = True
    sfpu: bool = True
    proj_x_blocks: int = 6  # sk_mhc.py's _PROJ_X_BLOCKS (the x ring holds this many blocks of BK tiles; the dump's 196,608 B extent)

    def shp(self) -> list[int]:
        return [getattr(self, n) for n in SPLIT_SHP]

    def flags(self) -> int:
        return (F_NORM if self.norm else 0) | (F_SFPU if self.sfpu else 0) | (F_QDQ if self.qdq else 0)


def split_cbs(sh: SplitShape, role: int) -> list[CB]:
    """The split's CBs as ``SkSplit._pieces`` declares them (every CB on every core of the program, F_TILE pages but the
    header scratch and the norm's bf16 ones), with the role's UnpackToDestFp32 modes (proj: xsq, mix; hub: p, t, r2,
    coef; cn: x, w, p, lo, t); the physical index is the logical slot (the standalone's layout)."""
    F, B = 4096, 2048
    modes = {ROLE_PROJ: {1, 4}, ROLE_HUB: {8, 10, 12, 13}, ROLE_CN: {0, 2, 8, 6, 10}}[role]
    spec: list[tuple[int, int, int, int]] = [  # (slot, page, npages, fmt)
        (0, F, sh.proj_x_blocks * sh.BK, F32), (1, F, sh.proj_x_blocks * sh.BK, F32),  # x / xsq alias one extent
        (2, F, 2 * sh.BK, F32), (3, F, 1, F32), (4, F, 1, F32), (5, F, 1, F32), (6, F, 1, F32), (16, F, 2, F32),
        (8, F, sh.S, F32), (9, F, 1, F32), (10, F, sh.TP, F32), (11, F, 1, F32), (12, F, 1, F32), (13, F, 1, F32), (14, F, 1, F32),
        (15, F, 8, F32), (17, F, 1, F32), (18, F, 1, F32), (19, F, 1, F32), (20, F, 2, F32), (21, F, 2, F32), (22, F, 2, F32),
        (23, F, 2, F32), (24, F, 2, F32), (26, F, 1, F32), (27, F, 1, F32), (28, F, 1, F32), (25, 256, 3, U32),
    ]
    if sh.norm and sh.qdq:
        spec += [(i, B, 2, BF16) for i in range(32, 37)]
    if sh.norm:
        spec += [(29, B, sh.NU, BF16), (30, B, 1, BF16), (31, B, sh.NU, BF16)]
    cbs = [CB(slot=s, index=s, page=p, npages=n, fmt=f, to_dest=(s in modes)) for s, p, n, f in spec]
    # x and xsq share one extent: the same index on the device is one CB with two format descriptors today; here one
    # extent, two slots naming two physical indices (0 and 1) at one base: layout() keys the extent by index, so give
    # xsq x's index for the placement and its own index for the kernel's cb(XSQ)
    return cbs


def split_row(sh: SplitShape, role: int, rt_r: list[int], rt_w: list[int], rt_c: list[int], arena_base: int, arena_size: int, sem_n_addr: int = 0) -> tuple[list[int], int]:
    """One core's split row and the bytes its extents take (a role word, then the hub's sem_n address)."""
    cbs = split_cbs(sh, role)
    # the x / xsq alias: place slot 1 at slot 0's extent
    x = next(c for c in cbs if c.slot == 0)
    xsq = next(c for c in cbs if c.slot == 1)
    used = layout([c for c in cbs if c.slot != 1], arena_base, arena_size)
    xsq.base = x.base
    row = phase_row(K_SPLIT, sh.flags(), sh.shp(), cbs, [role, sem_n_addr], rt_r, rt_w, rt_c, SPLIT_NSLOT)
    return row, used


# --- the TTNN half: rows from SkSplit._pieces (imported lazily; never run on a host without the tree)
def split_rows(split, pieces, r: int, col: int, arena_base: int, arena_size: int) -> dict[tuple[int, int], list[int]]:
    """{(x, y): row} for every core of the split program on chip (r, col), from ``pieces.rt(r, col)`` verbatim (the
    reader's, writer's and compute's lists a core) and the split object's shapes; the format of every CB from the
    pieces' ``cb_specs`` and each role's compute config, checked against :func:`split_cbs`'s expectation."""
    import ttnn  # noqa: F401  (the pieces are ttnn objects)

    site = split.site
    # the float-bit words from the pieces' own compile-time lists (sk_mhc.py _pieces: proj_ct[10:12] = inv_width, eps_entry;
    # hub_ct[18:20] = iters, eps; cn_cp_ct[14:16] = inv_w, norm_eps), so the rows carry exactly what the standalone kernels
    # read. Left at 0 they made the projection's mean-square column 0, its rsqrt infinite
    # and every sigmoid saturate, the same wrong words under every knob.
    pc = pieces.roles["proj"]["compute"][1]
    hc = pieces.roles["hub"]["compute"][1]
    cc = pieces.roles["cn"]["compute"][1] if "cn" in pieces.roles else [0] * 16
    sh = SplitShape(KT=split.KT, BK=split.BK, S=split.S, TP=split.tp, MIX_COL=site.mix_hc, NCN=split.NCN, N=site.n, NU=split.NU, SCOL=31,
                    CT=split.C // 32, iters=int(hc[18]), eps_bits=int(hc[19]), inv_width_bits=int(pc[10]), eps_entry_bits=int(pc[11]),
                    inv_w_bits=int(cc[14]), norm_eps_bits=int(cc[15]), norm=split.norm is not None, qdq=bool(split.qdq), sfpu=bool(split.sfpu))
    assert int(hc[16]) == split.S and int(hc[17]) == split.tp and int(pc[8]) == split.KT and int(pc[9]) == split.BK, "the pieces' lists as expected"
    rt = pieces.rt(r, col)
    out: dict[tuple[int, int], list[int]] = {}
    sem_n = int(ttnn.get_global_semaphore_address(split.gsem_split[1]))
    for role_name, role in (("proj", ROLE_PROJ), ("hub", ROLE_HUB), ("cn", ROLE_CN)):
        if role_name not in rt:
            continue
        for core, rr in rt[role_name]["reader"].items():
            rw = rt[role_name]["writer"][core]
            rc = rt[role_name]["compute"][core]
            row, _ = split_row(sh, role, list(rr), list(rw), list(rc), arena_base, arena_size, sem_n_addr=sem_n if role == ROLE_HUB else 0)
            out[core] = row
    return out


ARENA_CB, FLAG_CB, ARENA_PAGE = 63, 62, 64
_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"


def build_split_program(split, pieces, arena_size: int, r: int, col: int, host_cbs: bool = False, use_api: bool = False):
    """One chip's ProgramDescriptor of the generic kernels for the split's kind, one phase (the probe's form):
    the three generic kernels on the split program's cores, the one CB (ARENA_CB over them, ``arena_size`` bytes, 64 B
    pages), no program semaphores (the split's are global), the rows inline in each core's runtime arguments,
    the hub's fabric connection to its TP neighbours on link 0 set up once the program exists (the index word in the
    prefix, as sk_phase.run_phases does). The compute config is the kinds' one: HiFi4, fp32 DST, full DST sync (the design's
    section 3); it carries no unpack_to_dest_mode: the formats are the rows' (skp_fmt.hpp)."""
    import ttnn

    assert arena_size % ARENA_PAGE == 0, arena_size
    rows = split_rows(split, pieces, r, col, 0, arena_size)
    me, _, _ = split._node(r, col)
    hub = (0, 0)
    cores = pieces.split.cores
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False)
    # one role a core. The three roles' bodies together are 77,696 B of text, over the 70,656 B kernel config
    # ring, so each role's cores get the kernels built with -DSKP_ROLE=<role> (that role's body alone): three kernels a
    # RISC, nine in all, the same sources; the hub's connection words are on the hub role's reader
    role_cores = {ROLE_PROJ: pieces.split.splits, ROLE_HUB: pieces.split.hub, ROLE_CN: pieces.split.cn}
    kernels = []
    ra = {(role, name): ttnn.RuntimeArgs() for role in role_cores for name in ("skp_reader", "skp_writer", "skp_compute")}
    conn_slot = {}
    for core, row in rows.items():
        conns = [[0, 0, 1 << 31]] if core == hub else []  # kind 0 (TP), link 0, kept open across the program
        args = program_args(1, [row], flag_cb=FLAG_CB, arena_cb=ARENA_CB, conns=conns)
        if core == hub:
            conn_slot[core] = P_WORDS + 1 + 1  # [NRECT = 0] then NCONN, then (kl, index, phases): the index word
        role = row[R_HDR + CBW * SPLIT_NSLOT]  # the row's first role word
        for name in ("skp_reader", "skp_writer", "skp_compute"):
            ra[(role, name)][core[0]][core[1]] = list(args)
    hub_reader_index = None
    for role, rcores in role_cores.items():
        if rcores is None:
            continue
        for name, config in (("skp_reader", ttnn.ReaderConfigDescriptor()), ("skp_writer", ttnn.WriterConfigDescriptor()), ("skp_compute", cfg)):
            if role == ROLE_HUB and name == "skp_reader":
                hub_reader_index = len(kernels)
            defines = [("SKP_ROLE", str(role))] + ([("SKP_HOST_CBS", "1")] if host_cbs else []) + ([("SKP_API", "1")] if use_api else [])
            if name == "skp_compute" and host_cbs:  # the role's own compute config: the JIT arrays then carry the standalone's modes
                config = pieces.roles[{ROLE_PROJ: "proj", ROLE_HUB: "hub", ROLE_CN: "cn"}[role]]["compute"][2]
            kernels.append(ttnn.KernelDescriptor(kernel_source=f"{_KERNELS}/{name}.cpp", core_ranges=rcores, compile_time_args=[0], runtime_args=ra[(role, name)], config=config, defines=defines))
    if host_cbs:  # bisection: the standalone's own CB descriptors (the firmware fills the interface; the kernels skip cb_apply)
        cbs = list(pieces.cbs)
    else:
        cbs = [ttnn.CBDescriptor(total_size=arena_size, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=ARENA_CB, data_format=ttnn.uint32, page_size=ARENA_PAGE)])]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ref = prog.kernels[hub_reader_index].runtime_args[hub[0]][hub[1]]
    ref[conn_slot[hub]] = len(ref)
    for nb_col, has in ((col + 1, col + 1 < split.tp), (col - 1, col > 0)):
        ref.append(int(has))
        if has:
            nb, _, _ = split._node(r, nb_col)
            ref.extend(ttnn.setup_fabric_connection(me, nb, 0, prog, ttnn.CoreCoord(hub[0], hub[1])))
    return prog


def run_persist(split, x, pre_prev, arena_size: int = 1_189_632 + 64 * 1024, host_cbs: bool = False, use_api: bool = False):
    """The split as ONE generic program (probe): the pieces as the standalone builds them, the rows from them,
    the three generic kernels; returns the outputs as the standalone call does."""
    import ttnn

    pieces = split._pieces(x, pre_prev)
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(split.rows):
        for col in range(split.tp):
            coord = ttnn.MeshCoordinate(r, col)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = build_split_program(split, pieces, arena_size, r, col, host_cbs=host_cbs, use_api=use_api)
    ttnn.generic_op(pieces.io, mpd)
    return pieces.outputs


# --- the self-check (pure): the formats against a JIT-generated chlkc_descriptors.h, the row's shape, the layout
# The check vector: the JIT cache's .../kernels/sk_cn_compute/.../chlkc_descriptors.h of the standalone
# split (the collapse cores' compute: UnpackToDestFp32 on indices 0, 2, 6, 8, 10), read; indices 0..36.
_JIT_UNPACK_SRC = [0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 5, 5, 5, 5, 5, 5, 5, 5]
_JIT_UNPACK_DST = [0, 4, 0, 4, 4, 4, 0, 255, 0, 4, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 24, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5]
_JIT_PACK_SRC = [0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 5, 5, 5, 5, 5, 5, 5, 5]
_JIT_PACK_DST = _JIT_PACK_SRC


def selfcheck() -> dict:
    sh = SplitShape()
    arena_base, arena_size = 0, 1_189_632 + 64 * 1024  # offsets from the arena's base
    report: dict = {}
    # 1. the formats of the collapse role against the JIT header, every index 0..36
    cbs = split_cbs(sh, ROLE_CN)
    by = {c.slot: c for c in cbs}
    bad = []
    for i in range(37):
        c = by.get(i)
        got = (unpack_formats(c.fmt, c.to_dest) + pack_formats(c.fmt)) if c else (INVALID, INVALID, INVALID, INVALID)
        want = (_JIT_UNPACK_SRC[i], _JIT_UNPACK_DST[i], _JIT_PACK_SRC[i], _JIT_PACK_DST[i])
        if got != want:
            bad.append((i, got, want))
    report["formats_vs_jit_cn"] = {"indices": 37, "differing": bad}
    assert not bad, bad
    # 2. the rows of the three roles with runtime lists shaped as sk_mhc.py's rt(r, col) builds them
    tp, ncn = sh.TP, sh.NCN
    rt = {
        ROLE_PROJ: ([0x1000, 0, 1, 0, 8], [0x2000, 0, 8, 3, 1, 1, 0x3F000], [1, 8]),
        ROLE_HUB: ([0x3000, 0x3F000, 1, 0x3F100, 0x3F200, 1, 1, 0] + [1, 1] * ncn + [0, 0, 1] * (tp - 1), [0x4000, 0x5000, 0x6000, 1, 0], []),
        ROLE_CN: ([0x1000, 0x7000, 0x8000, 4, 1, 0x3F000, 0x3F040, 0x9000, 2, 0x3F080] + [1, 1] * ncn, [0xA000, 4, 2, 1, 1, 1, 1, 1, 0x3F000, 0x3F040, 0xB000], [1]),
    }
    rows = {}
    for role, (rr, rw, rc) in rt.items():
        row, used = split_row(sh, role, rr, rw, rc, arena_base, arena_size, sem_n_addr=0x3F040 if role == ROLE_HUB else 0)
        d = decode_row(row)
        assert d["kind"] == K_SPLIT and d["flags"] == (F_NORM | F_SFPU | F_QDQ) and d["shp"][:10] == sh.shp()[:10], d
        assert d["rt_r"] == rr and d["rt_w"] == rw and d["rt_c"] == rc and d["roles"][0] == role, d
        idx = {c["slot"]: c for c in d["cbs"]}
        assert idx[0]["base"] == idx[1]["base"] and idx[0]["size"] == 6 * 8 * 4096 and idx[25]["page"] == 256 and idx[25]["npages"] == 3, idx[0]
        assert len(idx) == 36 and 7 not in idx, sorted(idx)
        rows[role] = {"words": len(row), "cbs": len(idx), "bytes": used}
    report["rows"] = rows
    # 3. the split's extents against the standalone's total (535,296 B on its 41 cores, the spec dump's sum)
    expect = 535_296
    assert all(v["bytes"] == expect for v in rows.values()), (rows, expect)
    # 4. a whole core's arguments, one phase, the hub with two rectangles and one connection
    args = program_args(1, [list(range(50))], bar=1, go=2, epoch=3, wdone=4, hub_xy=(1, 1), nbar=41, rects=[[1, 1, 12, 1, 11], [1, 2, 12, 5, 48]], conns=[[0, 0, 1 << 31]])
    assert args[0] == 1 and args[P_WORDS - 1] == 2 and args[P_WORDS + 10] == 1 and args[P_WORDS + 14] == len(args) - 50, args[:30]
    report["program_args_words_one_phase_hub"] = len(args)
    report["hub_row_words"] = rows[ROLE_HUB]["words"]
    return report


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        import json

        print(json.dumps(selfcheck(), indent=1))
    else:
        print(__doc__)
