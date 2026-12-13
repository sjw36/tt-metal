# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The phase framework:
several programs' kernels as the phases of ONE program a chip.

A phase is a kernel body as a header, ``kernels/phase/<name>.hpp``, ``template <uint32_t CTO[, uint32_t SEMO]> void
phase_<name>(uint32_t RT0)``: its compile-time arguments at offset CTO, its program semaphores at the window SEMO (the
kernels that use any), its runtime arguments at index RT0; the standalone kernel ``kernels/<name>.cpp`` calls it at
(0[, 0], 0). A segment kernel, ``kernels/seg_<segment>_<group>_<risc>.cpp`` (``gen_seg.py``), calls one group's phase
headers in order with the barrier of ``kernels/phase/seg_barrier.hpp`` between them; a group is the cores that run the
same header (or none) in every phase. Every segment kernel takes the compile-time prefix ``[NPH, SEM_BAR, SEM_GO, NBAR,
HUB_X, HUB_Y, FLAG_CB, EPOCH, WDONE] + [CTO_k, SEMO_k, NSEM_k, MASK_k] a phase`` (SEM_BAR, SEM_GO and EPOCH the barrier's global semaphores' addresses) and the runtime prefix ``[NPH] + [len_k] a phase`` (the reader's then ``[NCONN, (2 * kind + link, index, phases) x NCONN]``) (the hub group's reader:
then ``[NC, x, y, ...]``, the cores it releases), then the phases' blocks (a skipped phase: len 0, no block).

Fabric connections: a phase whose kernel reads its connection arguments right after its own last argument must be the
last phase on that core and RISC (the words are appended after the list); a phase that reads them through an index
word (the split's hub reader) has the word placed at the end of its block, pointing at the list's end, so
several such phases share one connection.

:func:`run_phases` takes the pieces of each phase's program (``SkSplit._pieces``, ``SkTopk._pieces``) and runs one
program; :func:`run_segment` is the two-split form (two ``SkSplit`` calls) on it."""

import os

import ttnn

from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import _KERNELS, SkSplit

SEMS_PER_PHASE = 3  # SkSplit's program semaphores (one; three with the norm), windowed a phase
RISCS = ("reader", "writer", "compute")
# segments whose kernels take the phases' pieces' defines ({(role, risc): [(name, value)]}), less
# the ones the generated kernels define themselves
PIECE_DEFINES = {"tf": ("SKM_XS", "SKM_PRE")}
SEG_PREFIX_RT = 1  # [NPH] then the lengths
# The arena (sk_seg.ARENA, V41_SK_CBS=arena): ONE host CB
# a program, the arena (ARENA_CB over the program's cores, the largest phase's extents), every other index a phase's own;
# the kernels write a phase's extents into their cb_interface at every boundary from a per-core table in the runtime
# arguments (kernels/phase/seg_table.hpp), the compute threads the four format bytes a CB too (skp_fmt.hpp's shims). The
# format bytes are what the JIT's chlkc_descriptors.h holds for a CB of that format under the compute config, read off
# every standalone program of this family in the cache: fp32 unpacks to Tf32 (4) unless the index's
# UnpackToDestMode is set (then 0), packs from and to fp32; bf16 (5), bfp8_b (6), uint16 (9), int32 (8), uint32 (24) are
# themselves in all four; bfp4_b (7) unpacks to itself and packs FROM bfp8_b.
ARENA_CB, ARENA_PAGE, ARENA_ALIGN = 63, 64, 64
_DF = {"FLOAT32": 0, "BFLOAT16": 5, "BFLOAT8_B": 6, "BFLOAT4_B": 7, "UINT16": 9, "INT32": 8, "UINT32": 24}


def _fmt_word(dtype, to_dest: bool) -> int:
    """usrc | udst << 8 | psrc << 16 | pdst << 24 of a CB of ``dtype`` (a ttnn.DataType) under the compute config."""
    f = _DF[str(dtype).split(".")[-1]]
    if f == 0:
        return (0 if to_dest else 4) << 8
    if f == 7:
        return 7 | (7 << 8) | (6 << 16) | (7 << 24)
    return f | (f << 8) | (f << 16) | (f << 24)


def arena_tables(pieces: list, core_roles: dict):
    """the arena's size and every core's table a phase (seg_table.hpp's words). A phase's extents are laid out
    chip-wide in ``cb_specs`` order from offset 0, each ARENA_ALIGN-aligned, a multi-index descriptor (the split's cb_x /
    cb_xsq) one extent, so a CB index has ONE base on every core it reaches (the raw multicasts into another core's CB use
    the sender's own pointer); a core's table lists the entries of the specs that reach it, the format bytes
    from the core's role's compute config. Returns (arena bytes, {phase: bytes}, {(core, k): {"dm": [...], "cm": [...]}})
    with each list ``[NCB] + the entries`` (two words an entry for the data-movement RISCs, three for the compute)."""
    arena, phase_bytes, tables = 0, {}, {}
    for k, p in enumerate(pieces):
        top, placed = 0, []
        for s in p.cb_specs:
            top = -(-top // ARENA_ALIGN) * ARENA_ALIGN
            placed.append((s, top, _cores_of(s["cores"])))
            top += int(s["total"])
        phase_bytes[k] = top
        arena = max(arena, top)
        for core, roles in core_roles.items():
            role = roles[k]
            if role is None:
                continue
            modes = list(p.roles[role]["compute"][2].unpack_to_dest_mode)
            dm, cm = [], []
            for s, base, cores in placed:
                if core not in cores:
                    continue
                for i, f, pg in zip(s["idx"], s["fmt"], s["page"]):
                    pg = int(pg)
                    npages = int(s["total"]) // pg
                    assert base % 16 == 0 and pg % 16 == 0 and (base >> 4) < (1 << 17) and (pg >> 4) < (1 << 15) and npages < (1 << 24) and i < 64, (i, base, pg, npages)
                    w0, w1 = i | (npages << 8), (base >> 4) | ((pg >> 4) << 17)
                    to_dest = i < len(modes) and modes[i] != ttnn.UnpackToDestMode.Default
                    dm += [w0, w1]
                    cm += [w0, w1, _fmt_word(f, to_dest)]
            tables[(core, k)] = {"dm": [len(dm) // 2] + dm, "cm": [len(cm) // 3] + cm}
    arena = -(-arena // ARENA_PAGE) * ARENA_PAGE
    return arena, phase_bytes, tables


class SplitSegment:
    """``segment([(x_0, pre_0), (x_1, pre_1)])`` runs :class:`SkSplit` on each input as the phases of one program and
    returns each phase's outputs, as the standalone call would."""

    def __init__(self, split: SkSplit):
        self.split = split

    def __call__(self, inputs: list) -> list:
        return run_segment([(self.split, x, p) for x, p in inputs])


def run_segment(calls: list) -> list:
    """``calls`` = [(split, x, pre_prev), ...], one a phase (one or two), every split on the same mesh with the same
    core sets: the two-split segment on :func:`run_phases`, the semaphore windows ``[3 k, 3 k + 3)``."""
    nph = len(calls)
    assert 1 <= nph <= 2, nph
    sk = calls[0][0]
    for other in (c[0] for c in calls[1:]):
        assert other.mesh is sk.mesh and other.split_coords == sk.split_coords and other.cn_coords == sk.cn_coords, "one core layout a segment"
    pieces = [c[0]._pieces(c[1], c[2], sem_base=SEMS_PER_PHASE * k) for k, c in enumerate(calls)]
    return run_phases(pieces, "p0" if nph == 2 else "p0a", sk.mesh, sk.rows, sk.tp, sk._node, hub=ttnn.CoreCoord(0, 0), sem_bar=SEMS_PER_PHASE * nph)


def _sem_descs(p):
    if hasattr(p, "sem_descs"):
        return p.sem_descs()
    return [(s, p.split.cores) for s in p.sems]  # SplitPieces: ids on the split program's cores


def _connections(p, r, col):
    if hasattr(p, "connections"):
        return list(p.connections(r, col))
    return []


def _rects(cores) -> list:
    """Logical cores -> rectangles [x0, y0, x1, y1]: runs of x a row, equal runs on consecutive rows merged."""
    runs = {}
    for cx, cy in cores:
        runs.setdefault(cy, []).append(cx)
    rects = []
    for cy in sorted(runs):
        xs = sorted(runs[cy])
        start = xs[0]
        for a, b in zip(xs, xs[1:] + [None]):
            if b != a + 1:
                if rects and rects[-1][3] == cy - 1 and rects[-1][0] == start and rects[-1][2] == a:
                    rects[-1][3] = cy
                else:
                    rects.append([start, cy, a, cy])
                start = b
    return rects


def _rect_set(cores) -> ttnn.CoreRangeSet:
    """a core set as few rectangles: a kernel or semaphore on single-core ranges is dispatched a range (the
    first router segments on 118 of them cost ~8 us over the two programs)."""
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, y0, x1, y1 in _rects(cores)])


def _cores_of(crs) -> frozenset:
    out = set()
    for r in crs.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                out.add((x, y))
    return frozenset(out)


def _lcm(a: int, b: int) -> int:
    from math import gcd

    return a * b // gcd(a, b)


def pool_rank(pieces: list, max_indices: int = 64):
    """The rank arena: a placement by RANK.
    Each phase's CBs are sorted by size; slot i holds every phase's i-th largest, as ONE region sized by the largest of
    them (rounded to the lcm of its members' pages) over the union of their cores; in a slot, one index a (format, page,
    arity, position) class, shared by the members of that class across the phases (never live together), so an index
    means one class on every core it reaches. A core's L1 is the sum of the slots that reach it (the arena bound
    measured). The indices (the solver in general form): an index
    serves several (slot, class) pairs when their slots' regions never meet on a core (a CB index is a core's: the same
    index is another class on cores a region does not reach), the lowest such index first; the count chip-wide is
    checked against ``max_indices``, the count a core is at most the pairs reaching it. Returns
    (cbs, regions, per_core, maps): ``maps[k]`` = {a phase's own index: the pool's}, which the pieces must be rebuilt
    with (``cb_map``) before the program is composed; the kernels see each CB with the region's capacity."""
    by_phase = {}
    for k, p in enumerate(pieces):
        by_phase[k] = sorted([(s, _cores_of(s["cores"])) for s in p.cb_specs], key=lambda t: -t[0]["total"])
    depth = max(len(v) for v in by_phase.values())
    regions, maps, per_core = [], {k: {} for k in by_phase}, {}
    idx_users = {}  # index -> the cores of the regions it serves

    def free_index(cores):
        for i in range(max_indices):
            if not (idx_users.get(i, frozenset()) & cores):
                idx_users[i] = idx_users.get(i, frozenset()) | cores
                return i
        raise AssertionError((len(idx_users), f"{max_indices} CB indices chip-wide (a (slot, class) pair an index on the cores its slot reaches)"))

    for i in range(depth):
        members_all = [(k, v[i][0], v[i][1]) for k, v in by_phase.items() if i < len(v)]
        # a slot's members whose core sets never meet need not share a region: the connected components of the
        # members under core-set overlap each become a region (a core still pays one region of the slot, the largest of
        # the members reaching it, so no core's L1 grows), and regions on disjoint cores share indices (the solver)
        comps = []
        for m in members_all:
            joined = [c for c in comps if any(m[2] & o[2] for o in c)]
            merged = [m]
            for c in joined:
                merged += c
                comps.remove(c)
            comps.append(merged)
        for members in comps:
            _rank_region(members, regions, maps, per_core, free_index)
    assert len(idx_users) <= max_indices, (len(idx_users), f"{max_indices} CB indices chip-wide")
    out = []
    for r in regions:
        fds = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=r["classes"][i][0], page_size=r["classes"][i][1]) for i in sorted(r["classes"])]
        out.append(ttnn.CBDescriptor(total_size=r["size"], core_ranges=_rect_set(sorted(r["cores"])), format_descriptors=fds))
    return out, regions, per_core, maps


def _rank_region(members, regions, maps, per_core, free_index):
    """one region of a slot (pool_rank): the members' largest total rounded to the lcm of their pages over the
    union of their cores, one index a (format, page, arity, position) class from ``free_index``."""
    if True:
        lcm = 1
        for _, s, _ in members:
            for pg in s["page"]:
                lcm = _lcm(lcm, pg)
        size = -(-max(s["total"] for _, s, _ in members) // lcm) * lcm
        cores = frozenset().union(*(cs for _, _, cs in members))
        classes, idx_cores, mem = {}, {}, {}
        for k, s, cs in members:
            new_idx = []
            for pos, (old, f, pg) in enumerate(zip(s["idx"], s["fmt"], s["page"])):
                # the class is (format, page, position); a one-index member shares its index with position 0 of a
                # pair of the same format and page (the pair keeps two distinct indices), since an index means one
                # (format, page) on a core either way; the arity was in the key before and cost indices
                key = (f, pg, pos)
                if key not in classes:
                    classes[key] = free_index(cores)
                maps[k][old] = classes[key]
                new_idx.append(classes[key])
                idx_cores[classes[key]] = idx_cores.get(classes[key], frozenset()) | cs
            mem.setdefault(k, []).append((cs, new_idx))
        r = {"size": size, "cores": cores, "members": mem, "classes": {idx: (f, pg) for (f, pg, _), idx in classes.items()},
             "idx_cores": idx_cores, "lcm": lcm}
        regions.append(r)
        for c in cores:
            per_core.setdefault(c, set()).update(r["classes"])


def pool_cbs(pieces: list, max_indices: int = 64):
    """One L1 region a set of CBs that are never live together, as ONE CBDescriptor with
    a format descriptor an index (the split's own cb_x/cb_xsq trick). The runtime stacks every CB whose cores meet
    another's in one address space (program.cpp: a CB marks every allocator whose range it intersects), so what L1 a
    segment takes is the SUM of its regions over the chip, and a region may as well span the union of its members'
    cores: a CB joins the region that grows least (a region's size is a multiple of every member's page, so a CB
    whose page divides nothing of the region's costs its own size and opens a region instead), with its cores added,
    provided no other CB uses any of the region's indices on the cores added or the CB's indices on the region's
    cores (a region declares an index on all its cores), and no CB of the same phase lives in the region on cores the
    newcomer touches. A CB whose index another CB already placed on cores in common joins that region (one class an
    index). Phases are placed largest first, their CBs largest first, the named before the free. The per-core index
    count is checked against ``max_indices``."""
    specs = []
    aliases = {}  # phase -> set of frozenset({i, j}): CBs of one phase that may share a region (never live together)
    for k, p in enumerate(pieces):
        for s in p.cb_specs:
            specs.append((k, s, _cores_of(s["cores"])))
        aliases[k] = {frozenset(pair) for pair in getattr(p, "aliases", [])}

    def same_phase_clash(k, idx, cores, r):
        """a CB of phase k lives in r on cores the newcomer touches, and is not its declared alias"""
        for mc, midx in r["members"].get(k, []):
            if (mc & cores) and not any(frozenset((i, j)) in aliases[k] for i in idx for j in midx):
                return True
        return False

    uses = {}  # index -> [(class, cores)]
    per_core = {}
    for k, s, cores in specs:
        for i, f, pg in zip(s["idx"], s["fmt"], s["page"]):
            for kl, cs in uses.get(i, []):
                assert kl == (f, pg) or not (cs & cores), (i, kl, (f, pg), "one class an index on the cores it shares")
            uses.setdefault(i, []).append(((f, pg), cores))
            for c in cores:
                per_core.setdefault(c, set()).add(i)
    worst = max(per_core.items(), key=lambda kv: len(kv[1])) if per_core else (None, set())
    assert len(worst[1]) <= max_indices, (worst[0], len(worst[1]), sorted(worst[1]), f"{max_indices} CB indices a core")

    def other_use(i, own_cores, on_cores):
        """another CB (not the one on own_cores) uses index i somewhere on on_cores"""
        return any((cs & on_cores) and cs != own_cores for _, cs in uses[i])

    regions = []  # {"size", "cores", "members": {phase: [cores]}, "classes": {index: class}, "idx_cores": {index: cores}, "lcm"}
    by_phase = {}
    for k, s, cores in specs:
        by_phase.setdefault(k, []).append((s, cores))
    order = sorted(by_phase, key=lambda k: -sum(s["total"] for s, _ in by_phase[k]))

    def homes(s, cores):
        # an index placed already is this CB's home where the cores meet (one CB there) and also where they do not
        # but the class is the same (the index means the same CB on every core of the region, so the region may
        # grow to the newcomer's cores at no cost; one probe: the router's gx named onto the hub's send stayed out)
        classes = dict(zip(s["idx"], zip(s["fmt"], s["page"])))
        return [r for r in regions if any(i in r["classes"] and ((r["idx_cores"][i] & cores) or r["classes"][i] == classes[i]) for i in s["idx"])]

    def rounded(size, lcm):
        return -(-size // lcm) * lcm

    for k in order:
        named = [t for t in by_phase[k] if homes(*t)]
        free_ = [t for t in by_phase[k] if not homes(*t)]
        for s, cores in sorted(named, key=lambda t: -t[0]["total"]) + sorted(free_, key=lambda t: -t[0]["total"]):
            idx = tuple(s["idx"])
            classes = {i: (f, pg) for i, f, pg in zip(s["idx"], s["fmt"], s["page"])}
            lcm_cb = 1
            for pg in s["page"]:
                lcm_cb = _lcm(lcm_cb, pg)
            home = homes(s, cores)
            if home:
                assert len(home) == 1, (idx, "an index in two regions")
                r = home[0]
                for i in idx:
                    assert i not in r["classes"] or r["classes"][i] == classes[i], (i, r["classes"].get(i), classes[i])
                assert not same_phase_clash(k, idx, cores, r), (idx, k, "two of one phase's CBs on one region's cores")
            else:
                best, best_cost = None, None
                for r in regions:
                    if same_phase_clash(k, idx, cores, r):
                        continue
                    added = cores - r["cores"]
                    if any(i in r["classes"] for i in idx):
                        continue
                    if any(other_use(i, cores, r["cores"] | cores) for i in idx):
                        continue
                    if added and any(other_use(j, r["idx_cores"][j], added) for j in r["classes"]):
                        continue
                    lcm_new = _lcm(r["lcm"], lcm_cb)
                    cost = rounded(max(r["size"], s["total"]), lcm_new) - r["size"]
                    if cost and os.environ.get("V41_SK_POOL_NOGROW", "0") == "1":  # a probe's knob: no region grows
                        continue
                    if cost < rounded(s["total"], lcm_cb) and (best is None or cost < best_cost):
                        best, best_cost = r, cost
                if best is not None:
                    r = best
                else:
                    r = {"size": 0, "cores": frozenset(), "members": {}, "classes": {}, "idx_cores": {}, "lcm": 1}
                    regions.append(r)
            r["cores"] = r["cores"] | cores
            r["members"].setdefault(k, []).append((cores, idx))
            for i in idx:
                r["classes"][i] = classes[i]
                r["idx_cores"][i] = r["idx_cores"].get(i, frozenset()) | cores
            r["lcm"] = _lcm(r["lcm"], lcm_cb)
            r["size"] = rounded(max(r["size"], s["total"]), r["lcm"])
    out = []
    for r in regions:
        fds = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=r["classes"][i][0], page_size=r["classes"][i][1]) for i in sorted(r["classes"])]
        out.append(ttnn.CBDescriptor(total_size=r["size"], core_ranges=_rect_set(sorted(r["cores"])), format_descriptors=fds))
    return out, regions, per_core


_BAR_GSEMS = {}


def _bar_gsems(mesh, cores, nph):
    """the segment barrier's three global semaphores on the program's cores (the counter the hub waits on and
    zeroes after the last barrier, the release flag the hub multicasts as epoch * 16 + k, the readers' epoch word), one
    set a (mesh, core set), as addresses."""
    key = (id(mesh), str(cores), nph)  # a segment kind's words (the counters count (nph - 1) a program, never zeroed)
    if key not in _BAR_GSEMS:
        _BAR_GSEMS[key] = [ttnn.create_global_semaphore(mesh, cores, 0) for _ in range(4)]  # + the writer-done word
    addrs = [ttnn.get_global_semaphore_address(g) for g in _BAR_GSEMS[key]]
    f = os.environ.get("V41_SK_GSEM_FILE")  # the hang hook reads the four words at these addresses (sk_phase_state.py)
    if f:
        with open(f, "a") as fh:
            fh.write(f"nph={nph} bar={addrs[0]:#x} go={addrs[1]:#x} epoch={addrs[2]:#x} wdone={addrs[3]:#x}\n")
    return addrs


def run_phases(pieces: list, name: str, mesh, rows: int, tp: int, node, hub, sem_bar: int, finish=True, pool=None, extra_connections=()) -> list:
    """One program a chip from the ``pieces`` of each phase's program, in phase order; returns each phase's outputs.
    ``name`` picks the generated kernels ``seg_<name>_<group>_<risc>.cpp``; ``hub`` is the logical core whose reader
    runs the barrier's release (a core of every phase's first-reader group or any group: it must be in the program);
    ``sem_bar`` and ``sem_bar + 1`` are the barrier's two semaphore ids (free on every core). The CBs are the union:
    an index shared by two phases' pieces must have the same size (the two splits), or the pieces' indices are
    disjoint (the router's through a cb_map); the semaphores the union of (id, cores); each group's compute config
    the union of its phases' (one fidelity, the fp32 unpack modes by index)."""
    nph = len(pieces)
    assert nph >= 1
    from models.demos.deepseek_v3_d_p.tt.v41 import sk_seg  # ARENA (sk_seg reads the environment; imported here, sk_mhc imports sk_seg)

    ARENA = sk_seg.ARENA
    CRTA = sk_seg.CRTA  # the tables as common runtime arguments
    # --- the cores a role and the groups: a core's group is the tuple of its role (or None) in every phase
    rt0 = [p.rt(0, 0) for p in pieces]  # the core layout (the same on every chip)
    core_roles = {}
    for k, (p, rt) in enumerate(zip(pieces, rt0)):
        for role in p.order():
            for risc in RISCS:
                for core in rt[role][risc].keys():
                    core_roles.setdefault(core, [None] * nph)
                    assert core_roles[core][k] in (None, role), (core, k, core_roles[core][k], role)
                    core_roles[core][k] = role
    groups = {}
    for core, roles in sorted(core_roles.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        groups.setdefault(tuple(roles), []).append(core)
    label = lambda roles: "_".join(r if r else "x" for r in roles)
    hub_xy = (hub.x, hub.y)
    assert hub_xy in core_roles, (hub_xy, "the hub must be a core of the program")
    all_cores = sorted(core_roles, key=lambda c: (c[1], c[0]))
    noc = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(c[0], c[1]))
    all_noc = [noc(c) for c in all_cores]
    hub_noc = noc(hub_xy)
    nbar = len(all_cores)  # every core's writer increments the hub's SEM_BAR once a phase
    # the release: a multicast a rectangle of the program's cores (runs of logical x a row, equal runs on consecutive
    # rows merged), NoC coordinates and the destination count (the hub not counted inside its own rectangle)
    rects = _rects(all_cores)  # [x0, y0, x1, y1] logical
    rect_words = []
    for x0, y0, x1, y1 in rects:
        n = (x1 - x0 + 1) * (y1 - y0 + 1) - (1 if x0 <= hub_xy[0] <= x1 and y0 <= hub_xy[1] <= y1 else 0)
        n0, n1 = noc((x0, y0)), noc((x1, y1))
        rect_words += [n0.x, n0.y, n1.x, n1.y, n]
    assert sum(w for w in rect_words[4::5]) == nbar - 1, (rects, nbar)
    sem_go = sem_bar + 1  # unused as an id; the barrier's words are global semaphores (``_bar_gsems``, below)
    # --- the CBs: pooled when every piece carries cb_specs and ``pool`` is not False, else the union, same
    # size where an index is shared across pieces (the two splits' rule)
    if pool is None:
        pool = all(hasattr(p, "cb_specs") for p in pieces)
    tables = None
    if ARENA:  # one host CB, the arena; the phases' CBs are written by the kernels from the tables
        from loguru import logger

        arena_bytes, phase_bytes, tables = arena_tables(pieces, core_roles)
        cbs = [ttnn.CBDescriptor(total_size=arena_bytes, core_ranges=_rect_set(all_cores),
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=ARENA_CB, data_format=ttnn.uint32, page_size=ARENA_PAGE)])]
        used_idx = {ARENA_CB}
        entries = {k: max(tables[(c, k)]["dm"][0] for c in all_cores if (c, k) in tables) for k in range(nph)}
        run_phases.last_pool = {"arena": arena_bytes, "phase_bytes": phase_bytes, "max_entries_a_phase": entries}
        logger.info(f"V41_SK_ARENA {name}: the arena {arena_bytes} B on every core (the phases {phase_bytes}), at most {entries} CB entries a core a phase")
    elif pool:
        cbs, regions, per_core = pool_cbs(pieces)
        run_phases.last_pool = {"regions": len(regions), "bytes_total": sum(r["size"] for r in regions),
                                "max_indices_a_core": max(len(v) for v in per_core.values()),
                                "bytes_a_core": {},
                                "region_list": [{"size": r["size"], "cores": len(r["cores"]), "idx": sorted(r["classes"]), "phases": sorted(r["members"])} for r in regions]}
        for c in sorted(per_core):
            run_phases.last_pool["bytes_a_core"][str(c)] = sum(r["size"] for r in regions if c in r["cores"])
        used_idx = set().union(*per_core.values()) if per_core else set()
        from loguru import logger

        lp = run_phases.last_pool
        worst = max(lp["bytes_a_core"].items(), key=lambda kv: kv[1])
        logger.info(f"V41_SK_POOL {name}: {lp['regions']} regions, {lp['bytes_total']} B in all, worst core {worst[0]} {worst[1]} B, "
                    f"max {lp['max_indices_a_core']} indices a core; regions {lp['region_list']}")
    else:
        cbs, seen = [], {}
        for k, p in enumerate(pieces):
            for d in p.cbs:
                key = tuple(f.buffer_index for f in d.format_descriptors)
                if key in seen and seen[key][0] != k:
                    assert seen[key][1] == d.total_size, (key, seen[key][1], d.total_size, "an index shared by two phases must have one size")
                    continue
                seen.setdefault(key, (k, d.total_size))
                cbs.append(d)
        used_idx = {i for key in seen for i in key}
    # the phase flag, an index no phase uses on any core, whose received register the readers set to the phase
    # number once they have zeroed every CB's counters at a barrier (seg_barrier.hpp); compile-time word 6 of every kernel
    free_idx = [i for i in range(64) if i not in used_idx]
    assert free_idx, "no CB index free for the phase flag"
    flag_cb = free_idx[-1]
    if pool:
        run_phases.last_pool["flag_cb"] = flag_cb
    # --- the semaphores: the union of (id, cores), the barrier pair on every core
    sem_pairs = []
    for p in pieces:
        for s, cores in _sem_descs(p):
            assert s < 16, (s, "a phase's semaphore id beyond the 16")
            if not any(s == s2 and str(cores) == str(c2) for s2, c2 in sem_pairs):
                sem_pairs.append((s, cores))
    assert sem_go < 16, sem_go
    # a phase's window [sem_base, sem_base + nsem): two phases may share one only two or more phases apart (the
    # readers zero phase k + 1's window once past the barrier into k: seg_barrier.hpp)
    nsem = [len({s for s, _ in _sem_descs(p)}) for p in pieces]
    bases = [getattr(p, "sem_base", 0) for p in pieces]
    for k in range(nph - 1):
        a, b = set(range(bases[k], bases[k] + nsem[k])), set(range(bases[k + 1], bases[k + 1] + nsem[k + 1]))
        assert not (a & b), (k, sorted(a & b), "adjacent phases share semaphore ids")
    program_cores = _rect_set(all_cores)
    bar_addr, go_addr, epoch_addr, wdone_addr = _bar_gsems(mesh, program_cores, nph)
    # --- the compute config a group: one fidelity, the fp32 unpack modes by index
    def merged_compute(roles, cores):
        cfgs = [pieces[k].roles[role]["compute"][2] for k, role in enumerate(roles) if role]
        # the indices each phase declares on these cores (the pool's view), for the mode check below
        used = {}
        gcores = frozenset(cores)
        for k, role in enumerate(roles):
            if role and hasattr(pieces[k], "cb_specs"):
                used[k] = {i for s in pieces[k].cb_specs if _cores_of(s["cores"]) & gcores for i in s["idx"]}
        # a phase whose header spells its matmul fidelity out (the shared expert's HiFi2 beside SkOut's HiFi4)
        # may differ in math_fidelity; the kernel's is the other phases'
        pinned = [role in getattr(pieces[k], "fidelity_in_kernel", ()) for k, role in enumerate(roles) if role]
        free_cfgs = [c for c, p in zip(cfgs, pinned) if not p] or cfgs
        c0 = free_cfgs[0]
        same = ("fp32_dest_acc_en", "math_approx_mode", "bfp8_pack_precise", "enable_trisc2_rvv")
        for c, p in zip(cfgs, pinned):
            assert all(getattr(c, f) == getattr(c0, f) for f in same), ("one compute config a group", [(f, getattr(c, f), getattr(c0, f)) for f in same])
            assert p or c.math_fidelity == c0.math_fidelity, ("one math fidelity a group unless the phase pins its own", c.math_fidelity, c0.math_fidelity)
        # dst_full_sync_en: the whole kernel's DST sync mode; a phase written for the half-sync mode is correct under the
        # full one (fewer DST tiles in use, the same arithmetic), so the group takes it if any phase needs it
        out = ttnn.ComputeConfigDescriptor(math_fidelity=c0.math_fidelity, fp32_dest_acc_en=c0.fp32_dest_acc_en, math_approx_mode=c0.math_approx_mode,
                                           dst_full_sync_en=any(c.dst_full_sync_en for c in cfgs))
        out.bfp8_pack_precise = c0.bfp8_pack_precise
        out.enable_trisc2_rvv = c0.enable_trisc2_rvv
        modes = [ttnn.UnpackToDestMode.Default] * 64
        any_mode = False
        phase_of = [k for k, role in enumerate(roles) if role]
        if ARENA:  # the compute threads read no JIT format array (the shims read the phase's table): no modes
            phase_of = []
        for k, c in zip(phase_of, cfgs):
            for i, m in enumerate(list(c.unpack_to_dest_mode)):
                if m != ttnn.UnpackToDestMode.Default:
                    assert modes[i] in (ttnn.UnpackToDestMode.Default, m), (i, modes[i], m)
                    # an unpack mode is the kernel's for every phase: no other phase may read this index plainly
                    for k2, idx2 in used.items():
                        if k2 != k and i in idx2:
                            c2 = pieces[k2].roles[roles[k2]]["compute"][2]
                            m2 = list(c2.unpack_to_dest_mode)
                            assert m2 and m2[i] == m, (i, k, k2, "an index with an unpack mode in one phase is a plain CB of another on these cores")
                    modes[i] = m
                    any_mode = True
        if any_mode:
            out.unpack_to_dest_mode = modes
        return out
    # --- the kernels a group
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(rows):
        for col in range(tp):
            me, _, _ = node(r, col)
            rts = [p.rt(r, col) for p in pieces]
            # connection-once: the chip's fabric connections, one a (core, link), the directions the union
            # of every phase's on that link (a phase that needs a direction another does not adds it; two phases that
            # name different neighbours for one direction of one link cannot share it, and the composer refuses)
            # Two kinds a link, kept apart (kernels/phase/seg_conn.hpp): kind 0 to the TP neighbours, kind 1 to the SP
            # partner (the route peer, the FFN's x hub, the tail's SP hub), since a core may hold both on one link
            # A fabric router's worker channel serves one worker at a time (kernels/phase/seg_conn.hpp
            # has the reading), so a connection is kept open across the segment only when no other core of the chip uses
            # any of its routers (kind, link, direction); otherwise the kernel opens it before each phase that uses it
            # and closes it after (the baseline per-phase form). The ids are paid once a core either way.
            conn_once, conn_slots, conn_phases, router_users = {}, {}, {}, {}
            sp_node = str(node(1 - r, col)[0]) if rows == 2 else None

            def conn_add(cxy, link, dirs, k):
                kinds = {int(str(nb) == sp_node) for has, nb in dirs if has}
                assert len(kinds) <= 1, (cxy, link, dirs, "one connection, a TP neighbour and the SP partner")
                kind = kinds.pop() if kinds else 0
                cur = conn_once.setdefault(cxy, {}).setdefault((kind, link), [(False, None), (False, None)])
                for d, (has, nb) in enumerate(dirs):
                    if has:
                        if cur[d][0]:
                            assert str(cur[d][1]) == str(nb), (cxy, kind, link, d, "two phases, two neighbours on one direction of one connection")
                        else:
                            cur[d] = (True, nb)
                        if k is not None:
                            users = router_users.setdefault((kind, link, d), {})
                            assert users.get(k, cxy) == cxy, ((kind, link, d), k, users[k], cxy, "two cores on one router in one phase")
                            users[k] = cxy
                if k is not None:
                    conn_phases.setdefault((cxy, kind, link), set()).add(k)

            for k, p in enumerate(pieces):
                for role, risc, core, link, dirs, _index_word in _connections(p, r, col):
                    assert risc == "reader", (role, risc, "a fabric connection on another RISC than the reader")
                    conn_add((core.x, core.y), link, dirs, k)
            for core, link in extra_connections:  # knob: TP-neighbour connections registered, never opened
                conn_add((core.x, core.y), link, [(col + 1 < tp, node(r, col + 1)[0] if col + 1 < tp else None), (col > 0, node(r, col - 1)[0] if col > 0 else None)], None)

            def phases_word(cxy, kind, link):
                ks = conn_phases.get((cxy, kind, link), set())
                if not ks:
                    return 0
                alone = all(set(router_users[(kind, link, d)].values()) == {cxy} for d, (has, _) in enumerate(conn_once[cxy][(kind, link)]) if has)
                return 0x80000000 if alone else sum(1 << k for k in ks)
            kernels, kindex = [], {}
            for roles, cores in groups.items():
                lab = label(roles)
                core_set = _rect_set(cores)
                is_hub_group = hub_xy in cores
                for risc in RISCS:
                    cts = [list(pieces[k].roles[role][risc][1]) if role else [] for k, role in enumerate(roles)]
                    offs, o = [], 9 + 4 * nph  # the eighth word is the epoch's address; the ninth the writer-done word's
                    for ct in cts:
                        offs.append(o)
                        o += len(ct)
                    ct_all = [nph, bar_addr, go_addr, nbar, hub_noc.x, hub_noc.y, flag_cb, epoch_addr, wdone_addr]  # addresses
                    for k in range(nph):
                        # the role mask: the OR over the group's cores of the piece's role bits (a kernel drops the
                        # paths of roles none of its cores take, the kernel config ring)
                        mask = 0xFFFFFFFF
                        if roles[k] and hasattr(pieces[k], "role_mask") and os.environ.get("V41_SK_SEG_NOMASK", "0") != "1":  # a probe's knob
                            mask = 0
                            for core in cores:
                                mask |= pieces[k].role_mask(roles[k], rts[k][roles[k]], core)
                        ct_all += [offs[k], getattr(pieces[k], "sem_base", 0), nsem[k], mask]
                    for ct in cts:
                        ct_all += ct
                    ra = ttnn.RuntimeArgs()
                    rta_max = 0
                    for core in cores:
                        blocks = [list(rts[k][role][risc][core]) if role else [] for k, role in enumerate(roles)]
                        if ARENA and not CRTA:  # a phase's block begins with its CB table (seg_table.hpp)
                            blocks = [(tables[(core, k)]["cm" if risc == "compute" else "dm"] + b) if roles[k] else b for k, b in enumerate(blocks)]
                        prefix = [nph] + [len(b) for b in blocks]
                        if is_hub_group and risc == "reader" and core == hub_xy and nph > 1:
                            prefix += [len(rects)] + rect_words
                        if risc == "reader":
                            # connection-once: the core's fabric connections, one a link, opened by the segment
                            # kernel at the program's start from these index words (filled in below, once the program
                            # exists) and kept open across the phases; no phase reads connection words of its own
                            keys = sorted(conn_once.get(core, {}))  # (kind, link)
                            conn_slots[core] = [(key, len(prefix) + 1 + 3 * i + 1) for i, key in enumerate(keys)]
                            prefix += [len(keys)]
                            for kind, link in keys:
                                prefix += [2 * kind + link, 0, phases_word(core, kind, link)]
                        args = list(prefix)
                        for b in blocks:
                            args += b
                        ra[core[0]][core[1]] = args
                        rta_max = max(rta_max, len(args))
                    config = merged_compute(roles, cores) if risc == "compute" else (
                        ttnn.ReaderConfigDescriptor() if risc == "reader" else ttnn.WriterConfigDescriptor())
                    for core in cores:
                        kindex[(core, risc)] = len(kernels)
                    kd = dict(kernel_source=f"{_KERNELS}/seg_{name}_{lab}_{risc}.cpp", core_ranges=core_set, compile_time_args=ct_all, runtime_args=ra, config=config)
                    from models.demos.deepseek_v3_d_p.tt.v41.sk_carry import XTRIM, XTRIM_FORMS

                    if XTRIM and risc != "compute":  # SkOut's phase reads SKX_; no other phase does
                        ch, nch, foff = XTRIM_FORMS[XTRIM]
                        kd["defines"] = [("SKX_CH", str(ch)), ("SKX_NCH", str(nch)), ("SKX_FOFF", str(foff))]
                    if name in PIECE_DEFINES:  # the phases' kernel defines (timers, tbl, early)
                        seen = {}
                        for k, role in enumerate(roles):
                            if not role:
                                continue
                            pd = getattr(pieces[k], "defines", None) or {}
                            for dn, dv in pd.get((role, risc), pd.get((role[:-1], risc), []) if role.endswith("h") else []):
                                if dn in PIECE_DEFINES[name]:
                                    continue  # the segment's kernels define it themselves (gen_seg.py's DEFINES)
                                assert seen.setdefault(dn, dv) == dv, ("one value a define a group", dn, seen[dn], dv)
                        if seen:
                            kd["defines"] = kd.get("defines", []) + sorted(seen.items())
                    if ARENA:
                        kd["defines"] = kd.get("defines", []) + [("SK_ARENA", "1")]  # the kernels' arena form (gen_seg.py's #ifdef SK_ARENA blocks)
                        if CRTA:  # the group's tables, a phase, as common runtime arguments: [off_k] x NPH then the tables
                            kd["defines"].append(("SK_ARENA_CRTA", "1"))
                            W = 3 if risc == "compute" else 2
                            common, offs = [], []
                            for k in range(nph):
                                if not roles[k]:
                                    offs.append(0)
                                    continue
                                ents = {}
                                for core in cores:
                                    tab = tables[(core, k)]["cm" if risc == "compute" else "dm"]
                                    for j in range(tab[0]):
                                        e = tuple(tab[1 + W * j : 1 + W * (j + 1)])
                                        assert ents.setdefault(e[0] & 0xFF, e) == e, ("one entry an index across the group's cores", k, e, ents[e[0] & 0xFF])
                                offs.append(nph + len(common))
                                common += [len(ents)] + [w for e in sorted(ents.values()) for w in e]
                            kd["common_runtime_args"] = offs + common
                            if r == 0 and col == 0:
                                run_phases.last_pool.setdefault("crta_words", {})[f"{lab}/{risc}"] = len(offs) + len(common)
                        if r == 0 and col == 0:
                            run_phases.last_pool.setdefault("rta_words", {})[f"{lab}/{risc}"] = rta_max  # the ring's RTA share, a group and RISC
                    kernels.append(ttnn.KernelDescriptor(**kd))
            # one descriptor an id over the union of the cores that use it (two phases sharing a window declare
            # the same id on cores in common, and the program rejects an id declared twice on a core)
            by_id = {}
            # the barrier declares no program semaphore (its counter, flag and epoch are global semaphores)
            for s, cores in sem_pairs:
                by_id[s] = by_id.get(s, frozenset()) | _cores_of(cores)
            sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=_rect_set(sorted(cs)), initial_value=0) for s, cs in sorted(by_id.items())]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            # --- the fabric connections, once a (core, kind, link): the words at the list's end, the index
            # word in the reader's prefix pointing at them; the directions the union over the phases' uses
            for core, conns in conn_once.items():
                ref = prog.kernels[kindex[(core, "reader")]].runtime_args[core[0]][core[1]]
                for (kind, link), slot in conn_slots[core]:
                    ref[slot] = len(ref)
                    for has, nb in conns[(kind, link)]:
                        ref.append(int(has))
                        if has:
                            ref.extend(ttnn.setup_fabric_connection(me, nb, link, prog, ttnn.CoreCoord(core[0], core[1])))
            coord = ttnn.MeshCoordinate(r, col)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    io = []
    for p in pieces:
        for t in p.io:
            if not any(t is u for u in io):
                io.append(t)
    ttnn.generic_op(io, mpd)
    if finish:
        for p in pieces:
            if hasattr(p, "finish"):
                p.finish()
    return [p.outputs for p in pieces]
