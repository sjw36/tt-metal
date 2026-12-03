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
HUB_X, HUB_Y] + [CTO_k, SEMO_k] a phase`` and the runtime prefix ``[NPH] + [len_k] a phase`` (the hub group's reader:
then ``[NC, x, y, ...]``, the cores it releases), then the phases' blocks (a skipped phase: len 0, no block).

Fabric connections: a phase whose kernel reads its connection arguments right after its own last argument must be the
last phase on that core and RISC (the words are appended after the list); a phase that reads them through an index
word (the split's hub reader) has the word placed at the end of its block, pointing at the list's end, so
several such phases share one connection.

:func:`run_phases` takes the pieces of each phase's program (``SkSplit._pieces``, ``SkTopk._pieces``) and runs one
program; :func:`run_segment` is the two-split form (two ``SkSplit`` calls) on it."""

import ttnn

from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import _KERNELS, SkSplit

SEMS_PER_PHASE = 3  # SkSplit's program semaphores (one; three with the norm), windowed a phase
RISCS = ("reader", "writer", "compute")
SEG_PREFIX_RT = 1  # [NPH] then the lengths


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


def pool_cbs(pieces: list, max_indices: int = 64) -> list:
    """One L1 region a set of CBs that are never live together, as ONE CBDescriptor with
    a format descriptor an index (the split's own cb_x/cb_xsq trick): a phase's CBs may not share a region with each
    other; a CB joins a region whose cores contain its cores and whose size holds it (the region's size is rounded
    up to a multiple of every member's page), the smallest such; an index used by two phases must be the same
    (format, page) and lands in one region; otherwise the CB opens a region of its own. Phases are placed largest
    first, their CBs largest first. The per-core index count is checked against ``max_indices``."""
    specs = []
    for k, p in enumerate(pieces):
        for s in p.cb_specs:
            specs.append((k, s, _cores_of(s["cores"])))
    # an index's class, consistent across the phases ON THE CORES THEY SHARE: the same index on disjoint cores (the
    # router's and the shared rows' in P1, the split's and the shared rows' in P2) is another CB in another L1
    uses = {}  # index -> [(class, cores)]
    per_core = {}
    for k, s, cores in specs:
        for i, f, pg in zip(s["idx"], s["fmt"], s["page"]):
            for kl, cs in uses.get(i, []):
                assert kl == (f, pg) or not (cs & cores), (i, kl, (f, pg), "one class an index on the cores it shares")
            uses.setdefault(i, []).append(((f, pg), cores))
            for c in cores:
                per_core.setdefault(c, set()).add(i)

    def klass_of(i, cores):
        for kl, cs in uses[i]:
            if cs & cores:
                return kl
        raise KeyError(i)
    worst = max(per_core.items(), key=lambda kv: len(kv[1])) if per_core else (None, set())
    assert len(worst[1]) <= max_indices, (worst[0], len(worst[1]), sorted(worst[1]), f"{max_indices} CB indices a core")
    # regions: {"size", "cores", "members": {phase: (idx tuple)}, "idx": set}
    regions = []
    by_phase = {}
    for k, s, cores in specs:
        by_phase.setdefault(k, []).append((s, cores))
    order = sorted(by_phase, key=lambda k: -sum(s["total"] for s, _ in by_phase[k]))
    for k in order:
        # the CBs whose index another phase placed already go first (they have no choice of region), then the rest
        # largest first, so a free CB never takes a region a named one of the same phase needs
        def has_home(t):
            return any(any(i in r["idx"] for i in t[0]["idx"]) and (r["cores"] & t[1]) for r in regions)

        named = [t for t in by_phase[k] if has_home(t)]
        free_ = [t for t in by_phase[k] if not has_home(t)]
        for s, cores in sorted(named, key=lambda t: -t[0]["total"]) + sorted(free_, key=lambda t: -t[0]["total"]):
            idx = tuple(s["idx"])
            pages = [klass_of(i, cores)[1] for i in idx]
            home = [r for r in regions if any(i in r["idx"] for i in idx) and (r["cores"] & cores)]
            if home:  # the index is placed already (another phase, on cores in common): the same region
                assert len(home) == 1, (idx, "an index in two regions")
                r = home[0]
                assert k not in r["members"], (idx, k, "two of one phase's CBs on one region")
                r["cores"] = r["cores"] | cores
            else:
                fits = [r for r in regions if k not in r["members"] and cores <= r["cores"] and r["size"] >= s["total"]]
                if fits:
                    r = min(fits, key=lambda r: r["size"])
                else:
                    r = {"size": 0, "cores": frozenset(cores), "members": {}, "idx": set(), "lcm": 1}
                    regions.append(r)
            r["members"][k] = idx
            r["idx"].update(idx)
            for pg in pages:
                r["lcm"] = _lcm(r["lcm"], pg)
            size = max(r["size"], s["total"])
            r["size"] = -(-size // r["lcm"]) * r["lcm"]
    out = []
    for r in regions:
        fds = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=klass_of(i, r["cores"])[0], page_size=klass_of(i, r["cores"])[1]) for i in sorted(r["idx"])]
        out.append(ttnn.CBDescriptor(total_size=r["size"], core_ranges=_rect_set(sorted(r["cores"])), format_descriptors=fds))
    return out, regions, per_core


def run_phases(pieces: list, name: str, mesh, rows: int, tp: int, node, hub, sem_bar: int, finish=True, pool=None) -> list:
    """One program a chip from the ``pieces`` of each phase's program, in phase order; returns each phase's outputs.
    ``name`` picks the generated kernels ``seg_<name>_<group>_<risc>.cpp``; ``hub`` is the logical core whose reader
    runs the barrier's release (a core of every phase's first-reader group or any group: it must be in the program);
    ``sem_bar`` and ``sem_bar + 1`` are the barrier's two semaphore ids (free on every core). The CBs are the union:
    an index shared by two phases' pieces must have the same size (the two splits), or the pieces' indices are
    disjoint (the router's through a cb_map); the semaphores the union of (id, cores); each group's compute config
    the union of its phases' (one fidelity, the fp32 unpack modes by index)."""
    nph = len(pieces)
    assert nph >= 1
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
    sem_go = sem_bar + 1
    # --- the CBs: pooled when every piece carries cb_specs and ``pool`` is not False, else the union, same
    # size where an index is shared across pieces (the two splits' rule)
    if pool is None:
        pool = all(hasattr(p, "cb_specs") for p in pieces)
    if pool:
        cbs, regions, per_core = pool_cbs(pieces)
        run_phases.last_pool = {"regions": len(regions), "bytes_total": sum(r["size"] for r in regions),
                                "max_indices_a_core": max(len(v) for v in per_core.values()),
                                "bytes_a_core": {},
                                "region_list": [{"size": r["size"], "cores": len(r["cores"]), "members": {str(k): list(v) for k, v in r["members"].items()}} for r in regions]}
        for c in sorted(per_core):
            run_phases.last_pool["bytes_a_core"][str(c)] = sum(r["size"] for r in regions if c in r["cores"])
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
    # --- the semaphores: the union of (id, cores), the barrier pair on every core
    sem_pairs = []
    for p in pieces:
        for s, cores in _sem_descs(p):
            assert s < sem_bar, (s, sem_bar, "a phase's semaphore inside the barrier's")
            if not any(s == s2 and str(cores) == str(c2) for s2, c2 in sem_pairs):
                sem_pairs.append((s, cores))
    assert sem_go < 16, sem_go
    program_cores = _rect_set(all_cores)
    # --- the compute config a group: one fidelity, the fp32 unpack modes by index
    def merged_compute(roles):
        cfgs = [pieces[k].roles[role]["compute"][2] for k, role in enumerate(roles) if role]
        c0 = cfgs[0]
        same = ("math_fidelity", "fp32_dest_acc_en", "math_approx_mode", "bfp8_pack_precise", "enable_trisc2_rvv")
        for c in cfgs:
            assert all(getattr(c, f) == getattr(c0, f) for f in same), ("one compute config a group", [(f, getattr(c, f), getattr(c0, f)) for f in same])
        # dst_full_sync_en: the whole kernel's DST sync mode; a phase written for the half-sync mode is correct under the
        # full one (fewer DST tiles in use, the same arithmetic), so the group takes it if any phase needs it
        out = ttnn.ComputeConfigDescriptor(math_fidelity=c0.math_fidelity, fp32_dest_acc_en=c0.fp32_dest_acc_en, math_approx_mode=c0.math_approx_mode,
                                           dst_full_sync_en=any(c.dst_full_sync_en for c in cfgs))
        out.bfp8_pack_precise = c0.bfp8_pack_precise
        out.enable_trisc2_rvv = c0.enable_trisc2_rvv
        modes = [ttnn.UnpackToDestMode.Default] * 64
        any_mode = False
        for c in cfgs:
            for i, m in enumerate(list(c.unpack_to_dest_mode)):
                if m != ttnn.UnpackToDestMode.Default:
                    assert modes[i] in (ttnn.UnpackToDestMode.Default, m), (i, modes[i], m)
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
            kernels, kindex = [], {}
            for roles, cores in groups.items():
                lab = label(roles)
                core_set = _rect_set(cores)
                is_hub_group = hub_xy in cores
                for risc in RISCS:
                    cts = [list(pieces[k].roles[role][risc][1]) if role else [] for k, role in enumerate(roles)]
                    offs, o = [], 6 + 2 * nph
                    for ct in cts:
                        offs.append(o)
                        o += len(ct)
                    ct_all = [nph, sem_bar, sem_go, nbar, hub_noc.x, hub_noc.y]
                    for k in range(nph):
                        ct_all += [offs[k], getattr(pieces[k], "sem_base", 0)]
                    for ct in cts:
                        ct_all += ct
                    ra = ttnn.RuntimeArgs()
                    for core in cores:
                        blocks = [list(rts[k][role][risc][core]) if role else [] for k, role in enumerate(roles)]
                        # the index words of connections read through one (the split's hub reader): at a block's end
                        idx_phases = [k for k, role in enumerate(roles) if role and any(
                            c[0] == role and c[1] == risc and (c[2].x, c[2].y) == core and c[5] for c in _connections(pieces[k], r, col))]
                        prefix = [nph] + [len(b) + (1 if k in idx_phases else 0) for k, b in enumerate(blocks)]
                        if is_hub_group and risc == "reader" and core == hub_xy and nph > 1:
                            prefix += [len(rects)] + rect_words
                        total = len(prefix) + sum(len(b) for b in blocks) + len(idx_phases)
                        args = list(prefix)
                        for k, b in enumerate(blocks):
                            args += b + ([total] if k in idx_phases else [])
                        ra[core[0]][core[1]] = args
                    config = merged_compute(roles) if risc == "compute" else (
                        ttnn.ReaderConfigDescriptor() if risc == "reader" else ttnn.WriterConfigDescriptor())
                    for core in cores:
                        kindex[(core, risc)] = len(kernels)
                    kernels.append(ttnn.KernelDescriptor(kernel_source=f"{_KERNELS}/seg_{name}_{lab}_{risc}.cpp", core_ranges=core_set,
                                                         compile_time_args=ct_all, runtime_args=ra, config=config))
            sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cores, initial_value=0) for s, cores in sem_pairs]
            sems += [ttnn.SemaphoreDescriptor(id=s, core_ranges=program_cores, initial_value=0) for s in (sem_bar, sem_go)]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            # --- the fabric connections: index-word ones once a (core, risc) (the same connection a phase), the
            # others after their phase's block, which must be the core's last
            done = set()
            for k, p in enumerate(pieces):
                for role, risc, core, link, dirs, index_word in _connections(p, r, col):
                    cxy = (core.x, core.y)
                    if index_word:
                        if (cxy, risc, link) in done:
                            continue
                        done.add((cxy, risc, link))
                    else:
                        assert all(not rr for rr in core_roles[cxy][k + 1:]), (cxy, k, "a phase reading its connection words after its block must be the core's last")
                    ref = prog.kernels[kindex[(cxy, risc)]].runtime_args[core.x][core.y]
                    for has, nb in dirs:
                        ref.append(int(has))
                        if has:
                            ref.extend(ttnn.setup_fabric_connection(me, nb, link, prog, core))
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
