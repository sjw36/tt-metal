# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The phase framework:
several programs' kernels as the phases of ONE program a chip.

A phase is a kernel body as a header, ``kernels/phase/<name>.hpp``, ``template <uint32_t CTO> void phase_<name>(uint32_t
RT0)``: its compile-time arguments at offset CTO, its runtime arguments at index RT0; the standalone kernel
``kernels/<name>.cpp`` calls it at (0, 0). A segment kernel, ``kernels/seg_<...>.cpp``, calls the phases in order with the
barrier of ``kernels/phase/seg_barrier.hpp`` between them. Every kernel of a segment takes the compile-time prefix
``[NPH, SEM_BAR, SEM_GO, NBAR, HUB_X, HUB_Y, CTO_0, CTO_1, ...]`` and the runtime prefix ``[NPH, len_0, len_1, ...]``
(the hub's reader: then ``[NC, x, y, ...]``, the cores it releases), then the phases' blocks. A phase that opens fabric
connections reads the index of its connection arguments from the word after its last argument, so phases share one
connection whose arguments sit once at the end of the list.

P0 (:class:`SplitSegment`): two calls of :class:`SkSplit` as one program, each core keeping its role (the K-split
cores, the hub, the collapse cores), so the segment's kernels are per role (``seg_split_<role>_<risc>.cpp``) and the
CB set is the program's own. The semaphore window of phase k is ``[3 k, 3 k + 3)``; the barrier pair follows."""

import ttnn

from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import _KERNELS, SkSplit

SEMS_PER_PHASE = 3  # SkSplit's program semaphores (one; three with the norm), windowed a phase


class SplitSegment:
    """``segment([(x_0, pre_0), (x_1, pre_1)])`` runs :class:`SkSplit` on each input as the phases of one program and
    returns each phase's outputs, as the standalone call would."""

    def __init__(self, split: SkSplit):
        self.split = split

    def __call__(self, inputs: list) -> list:
        sk = self.split
        nph = len(inputs)
        assert 1 <= nph <= 2, nph  # the segment kernels unroll two phases (static_assert)
        pieces = [sk._pieces(x, p, sem_base=SEMS_PER_PHASE * k) for k, (x, p) in enumerate(inputs)]
        p0 = pieces[0]
        for p in pieces[1:]:  # one CB set: every phase's CBs are the same (index, size)
            assert [(d.total_size, [f.buffer_index for f in d.format_descriptors]) for d in p.cbs] == [
                (d.total_size, [f.buffer_index for f in d.format_descriptors]) for d in p0.cbs
            ]
            assert p.order() == p0.order()
        sem_bar, sem_go = SEMS_PER_PHASE * nph, SEMS_PER_PHASE * nph + 1
        noc = lambda c: sk.mesh.worker_core_from_logical_core(c)
        all_cores = [noc(ttnn.CoreCoord(0, 0))] + [noc(c) for c in sk.split_coords] + [noc(c) for c in sk.cn_coords]
        nbar = len(all_cores)  # every core's writer increments the hub's SEM_BAR once a phase
        hub = sk.hub_noc
        xy = [v for c in all_cores for v in (c.x, c.y)]
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(sk.rows):
            for col in range(sk.tp):
                me, _, _ = sk._node(r, col)
                rts = [p.rt(r, col) for p in pieces]
                kernels = []
                hub_reader_index = None
                hub_reader_len = None
                for role in p0.order():
                    for risc in ("reader", "writer", "compute"):
                        cts = [p.roles[role][risc][1] for p in pieces]
                        offs, o = [], 8
                        for ct in cts:
                            offs.append(o)
                            o += len(ct)
                        ct_all = [nph, sem_bar, sem_go, nbar, hub.x, hub.y, offs[0], offs[1] if nph > 1 else 0]
                        for ct in cts:
                            ct_all += list(ct)
                        ra = ttnn.RuntimeArgs()
                        cores = rts[0][role][risc].keys()
                        for core in cores:
                            blocks = [list(rt[role][risc][core]) for rt in rts]
                            prefix = [nph] + [len(b) + (1 if role == "hub" and risc == "reader" else 0) for b in blocks]
                            if role == "hub" and risc == "reader":
                                prefix += [len(all_cores)] + xy
                                total = len(prefix) + sum(len(b) + 1 for b in blocks)
                                blocks = [b + [total] for b in blocks]  # each phase's index word: the shared connections
                                hub_reader_len = total
                            args = list(prefix)
                            for b in blocks:
                                args += b
                            ra[core[0]][core[1]] = args
                        if role == "hub" and risc == "reader":
                            hub_reader_index = len(kernels)
                        kernels.append(
                            ttnn.KernelDescriptor(
                                kernel_source=f"{_KERNELS}/seg_split_{role}_{risc}.cpp",
                                core_ranges=p0.roles[role]["cores"],
                                compile_time_args=ct_all,
                                runtime_args=ra,
                                config=p0.roles[role][risc][2],
                            )
                        )
                sem_ids = sorted({s for p in pieces for s in p.sems} | {sem_bar, sem_go})
                sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=sk.cores, initial_value=0) for s in sem_ids]
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=p0.cbs)
                ref = prog.kernels[hub_reader_index].runtime_args[0][0]
                assert len(ref) == hub_reader_len, (len(ref), hub_reader_len)
                for nb_col, has in ((col + 1, col + 1 < sk.tp), (col - 1, col > 0)):
                    ref.append(int(has))
                    if has:
                        nb, _, _ = sk._node(r, nb_col)
                        ref.extend(ttnn.setup_fabric_connection(me, nb, 0, prog, ttnn.CoreCoord(0, 0)))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        io = []
        for p in pieces:
            for t in p.io:
                if not any(t is u for u in io):
                    io.append(t)
        ttnn.generic_op(io, mpd)
        return [p.outputs for p in pieces]
