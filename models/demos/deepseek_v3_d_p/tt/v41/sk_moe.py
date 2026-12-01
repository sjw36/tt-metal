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

``V41_SK_MOE_CHECK=<n>``: the first ``n`` calls a layer also run the reference tail and log the difference over
the real rows (eager steps only: a host read)."""

import os

import ttnn

SK_MOE = frozenset(p for p in os.environ.get("V41_SK_MOE", "").split(",") if p)
assert SK_MOE <= {"tail"}, SK_MOE
CHECK = int(os.environ.get("V41_SK_MOE_CHECK", "0"))

_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_TILE = 32
X_TILE, F_TILE = 2048, 4096
_GSEMS = {}  # mesh id -> (gsem_ready, gsem_rx), made once before any capture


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
        self.compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )

    def _node(self, r, c):
        n = self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        return n, int(n.chip_id), int(n.mesh_id)

    def __call__(self, combine, scores, indices, table, shared):
        """``combine``: row-major bf16 ``[1, 1, TT, K, H]`` (TT >= 32, the first 32 token rows used); ``scores``
        row-major bf16 ``[.., TT, K]``; ``indices`` row-major uint16, the same; ``table`` this chip's dispatch
        table row, int32 row-major; ``shared`` the shared expert's chip partial, bf16 TILE ``[.., TT, H]`` DRAM.
        Returns bf16 TILE ``[1, 1, 32, H / TP]`` DRAM: the routed and shared outputs reduce-scattered."""
        cs = tuple(int(d) for d in combine.shape)
        TT, K, H = cs[-3], cs[-2], cs[-1]
        assert H == self.H and TT >= self.T and all(d == 1 for d in cs[:-3]), cs
        assert combine.dtype == ttnn.bfloat16 and combine.layout == ttnn.ROW_MAJOR_LAYOUT, (combine.dtype, combine.layout)
        assert tuple(scores.shape)[-1] == K and scores.dtype == ttnn.bfloat16 and scores.layout == ttnn.ROW_MAJOR_LAYOUT
        assert tuple(indices.shape)[-1] == K and indices.dtype == ttnn.uint16 and indices.layout == ttnn.ROW_MAJOR_LAYOUT
        assert table.dtype == ttnn.int32 and table.layout == ttnn.ROW_MAJOR_LAYOUT, (table.dtype, table.layout)
        assert shared.dtype == ttnn.bfloat16 and shared.layout == ttnn.TILE_LAYOUT, (shared.dtype, shared.layout)
        assert int(shared.padded_shape[-1]) == H, tuple(shared.padded_shape)
        for t in (combine, scores, indices, table, shared):
            mc = t.memory_config()
            assert not mc.is_sharded() and mc.buffer_type == ttnn.BufferType.DRAM, mc
        K1 = K + 1
        table_words = int(table.shape[-1])
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.NF * _TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        cb_act, cb_score, cb_scratch, cb_sum, cb_send, cb_recv, cb_hdr, cb_info = 0, 1, 2, 3, 4, 5, 6, 7
        cb_out, cb_t32, cb_y = 16, 17, 18
        gready = ttnn.get_global_semaphore_address(self.gsem_ready)
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        ct_reader = [cb_act, cb_score, cb_scratch, cb_sum, cb_send, cb_recv, cb_hdr, cb_info]
        ct_reader += [self.T, K, self.TPC, table_words, self.tp, self.NF, self.PAYLOAD, self.n_cores, X_TILE]
        ct_reader += [int(shared.padded_shape[-1]) // _TILE]
        for t in (combine, scores, indices, table, shared):
            ct_reader += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_writer = [cb_out, cb_sum, cb_y, cb_info, self.TPC, self.NF, self.tp, X_TILE]
        ct_writer += list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
        ct_compute = [self.TPC, K1, cb_act, cb_score, cb_out, cb_sum, cb_t32, cb_y, self.tp]

        def cb(index, fmt, pages, page, cores=None):
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores or self.cores, format_descriptors=[f])

        bf = ttnn.bfloat16
        scratch = 64 + 2 * _TILE * 64 + (table_words * 4 + 63) // 64 * 64 + self.T * K * self.TPC * 64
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
            cb(cb_hdr, ttnn.uint32, 3, 256, self.hub),
        ]
        h = self.noc[0]
        c00, c11 = self.noc[0], self.noc[-1]
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.mrows):
            for col in range(self.mcols):
                pos = col
                me, _, _ = self._node(r, col)
                peers = []
                for q in range(self.tp):
                    if q == pos:
                        peers += [0, 0, 0]
                    else:
                        _, chip, mesh = self._node(r, q)
                        peers += [chip, mesh, int(q > pos)]
                rd, wr, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for i in range(self.n_cores):
                    cx, cy = i % self.gx, i // self.gx
                    worker = 1 <= i <= self.NW
                    j0 = (i - 1) * self.TPC if worker else 0
                    fin = worker and j0 // self.NF == pos
                    mn = self.noc[i]
                    rd[cx][cy] = (
                        [combine.buffer_address(), scores.buffer_address(), indices.buffer_address()]
                        + [table.buffer_address(), shared.buffer_address(), int(i == 0), int(worker), j0, pos]
                        + [h.x, h.y, c00.x, c00.y, c11.x, c11.y, gready, grx, mn.x, mn.y]
                        + peers
                    )
                    wr[cx][cy] = [y.buffer_address(), h.x, h.y, j0, pos, int(worker)]
                    cm[cx][cy] = [int(worker), int(fin)]
                kernels = [
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/sk_tail_reader.cpp",
                        core_ranges=self.cores,
                        compile_time_args=ct_reader,
                        runtime_args=rd,
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/sk_tail_writer.cpp",
                        core_ranges=self.cores,
                        compile_time_args=ct_writer,
                        runtime_args=wr,
                        config=ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/sk_tail_compute.cpp",
                        core_ranges=self.cores,
                        compile_time_args=ct_compute,
                        runtime_args=cm,
                        config=self.compute,
                    ),
                ]
                sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=self.cores, initial_value=0) for s in range(3)]
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
                ref = prog.kernels[0].runtime_args[0][0]
                for nb_col, has in ((col + 1, pos + 1 < self.tp), (col - 1, pos > 0)):
                    ref.append(int(has))
                    if has:
                        nb, _, _ = self._node(r, nb_col)
                        ref.extend(ttnn.setup_fabric_connection(me, nb, 0, prog, ttnn.CoreCoord(0, 0)))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([combine, scores, indices, table, shared, y], mpd)
        return y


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


class SkTailReduce:
    """``TtMoe``'s reduce module replaced by :class:`SkMoeTail` (the weighted sum, the shared partial and the TP
    reduce-scatter in one program); the wrapped module stays for every other attribute and for the check."""

    def __init__(self, reduce, mesh_device, hidden: int):
        self._reduce = reduce
        self.pending = None
        self.pending_ref = None
        self.calls = 0
        self.sk = SkMoeTail(mesh_device, int(mesh_device.shape[1]), hidden)

    def __getattr__(self, name):
        return getattr(self._reduce, name)

    def checking(self) -> bool:
        return self.calls < CHECK

    def __call__(self, combine_output, weights=None, indices=None, expert_dispatch_table=None):
        assert weights is not None and indices is not None and expert_dispatch_table is not None
        shared, self.pending = self.pending, None
        assert shared is not None, "V41_SK_MOE=tail needs its shared partial (SkSharedPartial)"
        if shared.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            s2 = ttnn.to_memory_config(shared, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(shared)
            shared = s2
        idx = indices if indices.dtype == ttnn.uint16 else ttnn.typecast(indices, ttnn.uint16)
        y = self.sk(combine_output, weights, idx, expert_dispatch_table, shared)
        if self.checking():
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
    logger.info(f"SkMoeTail installed: hidden {hidden}, {tail.sk.NW} workers x {tail.sk.TPC} tiles, PAYLOAD {tail.sk.PAYLOAD}")
