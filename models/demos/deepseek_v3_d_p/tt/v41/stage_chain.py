# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""A persistent dense chain: ``x <- x @ W_l`` for l = 0 .. L - 1 as ONE JIT program a chip (the chain probe).

Each product is :class:`DecodeDense`'s one-row dense projection (``tt/v41/decode_dense.py``) with one K segment a
column: column j of every product on core j % n_cores, the dot product over the whole K in DST in the same order,
so the chain's output is bit-identical to L ``DecodeDense`` calls. What differs is the hand-off: the row stays in L1
(the owners write their output tiles into core 0's row buffer, core 0 multicasts the next row), and each product's
first weight blocks are read before its row is ready. The kernels are ``kernels/sk_chain_{reader,compute,writer}.cpp``.
A probe of the mechanism, not a model path: square bfp8 weights in DRAM (interleaved), one bf16 row block."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import is_column_sharded

_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_TILE = 32
X_TILE, W_TILE = 2048, 1088  # bf16, bfp8 tiles


class DenseChain:
    RING = 3

    def __init__(self, ws, device, fidelity=ttnn.MathFidelity.HiFi2):
        assert len(ws) >= 1
        shape = tuple(int(d) for d in ws[0].padded_shape)
        assert len(shape) == 4 and shape[:2] == (1, 1) and shape[2] == shape[3], shape
        for w in ws:
            assert w.dtype == ttnn.bfloat8_b and w.layout == ttnn.TILE_LAYOUT, (w.dtype, w.layout)
            assert tuple(int(d) for d in w.padded_shape) == shape, w.padded_shape
            assert w.memory_config().buffer_type == ttnn.BufferType.DRAM
        # the weights interleaved, or column-sharded (decode_dense.column_memory_config), all alike
        self.col_contig = is_column_sharded(ws[0])
        for w in ws:
            assert is_column_sharded(w) == self.col_contig and (self.col_contig or not w.memory_config().is_sharded())
        self.ws, self.device, self.L = ws, device, len(ws)
        self.D = shape[3]
        self.KT = self.NT = self.D // _TILE
        self.BLK = max(b for b in (32, 20, 16, 10, 8, 5, 4, 2, 1) if self.KT % b == 0)
        grid = device.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        self.n_cores = self.gx * self.gy
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        noc = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        self.noc = [noc(i % self.gx, i // self.gx) for i in range(self.n_cores)]
        c00, c11 = self.noc[0], self.noc[-1]
        self.rect = [c00.x, c00.y, c11.x, c11.y]
        self.X_SENDERS = min(self.gy, self.KT)
        self.units = [[j for j in range(self.NT) if j % self.n_cores == i] for i in range(self.n_cores)]
        stripe, extra = divmod(self.KT, self.X_SENDERS)
        self.x_parts, first = [], 0
        for i in range(self.n_cores):
            count = (stripe + (i < extra)) if i < self.X_SENDERS else 0
            self.x_parts.append((first, count))
            first += count
        assert first == self.KT
        assert all(self.units[i] for i in range(self.X_SENDERS)), "every row sender owns a column"
        self.compute = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)

    def __call__(self, x):
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT, (x.dtype, x.layout)
        assert tuple(int(d) for d in x.padded_shape) == (1, 1, _TILE, self.D), x.padded_shape
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
        )
        cb_x, cb_w, cb_out = 0, 1, 16
        sem_xgo, sem_xready, sem_cnt = 0, 1, 2
        rd, wr, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        c0 = self.noc[0]
        waddrs = [w.buffer_address() for w in self.ws]
        for i in range(self.n_cores):
            cx, cy = i % self.gx, i // self.gx
            units = self.units[i]
            x_first, x_count = self.x_parts[i]
            rd[cx][cy] = (
                [x.buffer_address(), int(i == 0), c0.x, c0.y]
                + self.rect
                + [sem_xgo, sem_xready, sem_cnt, int(x_count > 0), x_first, x_count, len(units)]
                + waddrs
                + units
            )
            wr[cx][cy] = [y.buffer_address(), c0.x, c0.y, sem_cnt, len(units)] + units
            cm[cx][cy] = [len(units)]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_chain_reader.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_w, self.KT, self.NT, self.BLK, self.RING, self.n_cores, self.X_SENDERS]
                + [X_TILE, W_TILE, self.L, int(self.col_contig)]
                + ttnn.TensorAccessorArgs(x).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.ws[0]).get_compile_time_args(),
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_chain_writer.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_out, X_TILE, self.KT, self.L]
                + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_chain_compute.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_w, cb_out, self.KT, self.BLK, self.L],
                runtime_args=cm,
                config=self.compute,
            ),
        ]

        def cb(index, fmt, pages, page):
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=self.cores, format_descriptors=[f])

        cbs = [
            cb(cb_x, ttnn.bfloat16, 2 * self.KT, X_TILE),  # two row blocks: layer l's row in slot l % 2
            cb(cb_w, ttnn.bfloat8_b, self.RING * self.BLK, W_TILE),
            cb(cb_out, ttnn.bfloat16, 2, X_TILE),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.cores, initial_value=0) for i in range(3)]
        ttnn.generic_op([x, *self.ws, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return y


def balanced_segments(kt: int, cols: int, n_cores: int) -> int:
    """DecodeDense's ``V41_DECODE_DENSE_SEGMENTS=auto`` choice: the S (dividing KT, 1 to 16) that minimizes the
    busiest core's tile matmuls plus the owner's S - 1 adds."""
    cost = lambda S: -(-cols * S // n_cores) * (kt // S) + 2 * (S - 1)
    return min((S for S in range(1, 17) if kt % S == 0), key=cost)


class DenseChain2:
    """:class:`DenseChain` with DecodeDense's K segments (``segments`` a column, unit u = j * S + s on
    core u % n_cores, the owner summing the others' fp32 partials in segment order), and the hand-off without
    core 0: each owner multicasts its output tile into every core's row buffer and increments every core's count
    (``kernels/sk_chain2_{reader,compute,writer}.cpp``). Bit-identical to the chain of ``DecodeDense(w,
    segments=S)`` calls; with S > 1 not to :class:`DenseChain` (the partial sums change the order)."""

    RING = 3
    PART_TILE = 4096

    def __init__(self, ws, device, segments=None, fidelity=ttnn.MathFidelity.HiFi2):
        shape = tuple(int(d) for d in ws[0].padded_shape)
        assert len(shape) == 4 and shape[:2] == (1, 1) and shape[2] == shape[3], shape
        for w in ws:
            assert w.dtype == ttnn.bfloat8_b and w.layout == ttnn.TILE_LAYOUT, (w.dtype, w.layout)
            assert tuple(int(d) for d in w.padded_shape) == shape, w.padded_shape
            assert w.memory_config().buffer_type == ttnn.BufferType.DRAM and not w.memory_config().is_sharded()
        self.ws, self.device, self.LAYERS = ws, device, len(ws)
        self.D = shape[3]
        self.KT = self.NT = self.D // _TILE
        grid = device.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        self.n_cores = self.gx * self.gy
        self.S = segments if segments is not None else balanced_segments(self.KT, self.NT, self.n_cores)
        assert self.KT % self.S == 0, (self.KT, self.S)
        self.L = self.KT // self.S
        self.BLK = max(b for b in (32, 20, 16, 10, 8, 5, 4, 2, 1) if self.L % b == 0)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        noc = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        self.noc = [noc(i % self.gx, i // self.gx) for i in range(self.n_cores)]
        c00, c11 = self.noc[0], self.noc[-1]
        self.rect = [c00.x, c00.y, c11.x, c11.y]
        self.X_SENDERS = min(self.gy, self.KT)
        S = self.S
        units = [[] for _ in range(self.n_cores)]
        owned_index = {}
        for j in range(self.NT):
            for s in range(S):
                core = (j * S + s) % self.n_cores
                if s == 0:
                    owned_index[j] = sum(1 for (_, ss) in units[core] if ss == 0)
                units[core].append((j, s))
        self.per_core = []
        stripe, extra = divmod(self.KT, self.X_SENDERS)
        first = 0
        for i in range(self.n_cores):
            entries = []
            for j, s in units[i]:
                oc = self.noc[(j * S) % self.n_cores]
                slot = owned_index[j] * (S - 1) + (s - 1) if s > 0 else 0
                entries.append({"j": j, "s": s, "owned": int(s == 0), "onx": oc.x, "ony": oc.y, "slot": slot})
            count = (stripe + (i < extra)) if i < self.X_SENDERS else 0
            self.per_core.append({"units": entries, "x_first": first, "x_count": count})
            first += count
        assert first == self.KT
        assert all(self.per_core[i]["units"] for i in range(self.X_SENDERS)), "every row sender has a unit"
        self.n_owned_max = max(sum(e["owned"] for e in c["units"]) for c in self.per_core)
        self.R = max(1, self.n_owned_max * (S - 1))
        self.busiest_tiles = max(len(c["units"]) for c in self.per_core) * self.L
        self.cores_with_units = sum(1 for c in self.per_core if c["units"])
        self.compute = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)

    def __call__(self, x):
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT, (x.dtype, x.layout)
        assert tuple(int(d) for d in x.padded_shape) == (1, 1, _TILE, self.D), x.padded_shape
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
        )
        cb_x, cb_w, cb_part, cb_own, cb_recv, cb_out = 0, 1, 2, 3, 4, 16
        sem_xgo, sem_xready, sem_x, sem_recv = 0, 1, 2, 3
        rd, wr, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        c0 = self.noc[0]
        waddrs = [w.buffer_address() for w in self.ws]
        for i, c in enumerate(self.per_core):
            cx, cy = i % self.gx, i // self.gx
            us = c["units"]
            owned = [e["j"] for e in us if e["owned"]]
            me = self.noc[i]
            rd[cx][cy] = (
                [x.buffer_address(), y.buffer_address(), int(i == 0), c0.x, c0.y]
                + self.rect
                + [sem_xgo, sem_xready, sem_x, sem_recv, int(c["x_count"] > 0), c["x_first"], c["x_count"]]
                + [len(us), len(owned), me.x, me.y]
                + waddrs
                + [v for e in us for v in (e["j"], e["s"])]
                + owned
            )
            wr[cx][cy] = [sem_recv, len(us)] + [v for e in us for v in (e["owned"], e["onx"], e["ony"], e["slot"])]
            cm[cx][cy] = [len(us), len(owned)] + [v for e in us for v in (e["s"], e["owned"])]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_chain2_reader.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_w, cb_recv, cb_out, self.KT, self.NT, self.L, self.BLK, self.RING]
                + [self.n_cores, self.X_SENDERS, X_TILE, W_TILE, self.S, self.R, self.LAYERS]
                + ttnn.TensorAccessorArgs(x).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.ws[0]).get_compile_time_args()
                + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_chain2_writer.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_part, cb_recv, self.PART_TILE, self.S, self.LAYERS],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_chain2_compute.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_w, cb_part, cb_own, cb_recv, cb_out, self.KT, self.L, self.BLK, self.S]
                + [self.R, self.LAYERS],
                runtime_args=cm,
                config=self.compute,
            ),
        ]

        def cb(index, fmt, pages, page):
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=self.cores, format_descriptors=[f])

        cbs = [
            cb(cb_x, ttnn.bfloat16, 2 * self.KT, X_TILE),
            cb(cb_w, ttnn.bfloat8_b, self.RING * self.BLK, W_TILE),
            cb(cb_part, ttnn.float32, 2, self.PART_TILE),
            cb(cb_own, ttnn.float32, max(1, self.n_owned_max), self.PART_TILE),
            cb(cb_recv, ttnn.float32, self.R, self.PART_TILE),
            # the reader takes a layer's outputs only after it has issued all its weight blocks (with S = 1 the
            # compute packs one between units), so the CB holds every owned output of a layer
            cb(cb_out, ttnn.bfloat16, max(2, self.n_owned_max), X_TILE),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.cores, initial_value=0) for i in range(4)]
        ttnn.generic_op([x, *self.ws, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return y


class DenseChainTP:
    """The inline TP exchange: ``x <- all_gather_TP(x @ W_l[:, this chip's columns])`` for the chain's
    layers as ONE program a chip, over TP groups of ``tp`` consecutive chips of each mesh row
    (``kernels/sk_tp_reader.cpp``, ``sk_chain_compute.cpp``, ``sk_tp_writer.cpp``). ``ws`` are mesh tensors whose
    per-chip shard is that chip's column slice ``[1, 1, D, D / tp]``, bfp8, in DRAM (interleaved or
    column-sharded); ``x`` is the full row ``[1, 1, 32, D]``, the same on the chips of a group; the output is each
    chip's last product ``[1, 1, 32, D / tp]``. Core 0 of each chip gathers its chip's part as :class:`DenseChain`
    does, sends it to the group's other chips over the fabric (2D unicast writes into their core 0's row buffer,
    then an atomic increment of a global semaphore), waits for theirs, and multicasts the row. Two global
    semaphores are made here, once, before any capture. ``exchange=False`` is a timing probe: no fabric, a wrong
    row."""

    RING = 3

    def __init__(
        self, ws, mesh_device, tp: int = 4, exchange: bool = True, mcast: bool = False, fidelity=ttnn.MathFidelity.HiFi2
    ):
        shape = tuple(int(d) for d in ws[0].padded_shape)
        assert len(shape) == 4 and shape[:2] == (1, 1) and shape[2] == shape[3] * tp, (shape, tp)
        self.col_contig = is_column_sharded(ws[0])
        for w in ws:
            assert w.dtype == ttnn.bfloat8_b and w.layout == ttnn.TILE_LAYOUT, (w.dtype, w.layout)
            assert tuple(int(d) for d in w.padded_shape) == shape and is_column_sharded(w) == self.col_contig
        self.ws, self.mesh, self.tp, self.exchange, self.LAYERS = ws, mesh_device, tp, exchange, len(ws)
        self.mcast = mcast  # the second form: one line multicast a direction (kernels/sk_tp2_reader.cpp)
        self.D = shape[2]
        self.KT = self.D // _TILE
        self.NTC = shape[3] // _TILE
        rows, cols = tuple(mesh_device.shape)
        assert cols % tp == 0, (cols, tp)
        self.rows, self.cols = rows, cols
        self.BLK = max(b for b in (32, 20, 16, 10, 8, 5, 4, 2, 1) if self.KT % b == 0)
        grid = mesh_device.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        self.n_cores = self.gx * self.gy
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        noc = lambda x, y: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        self.noc = [noc(i % self.gx, i // self.gx) for i in range(self.n_cores)]
        c00, c11 = self.noc[0], self.noc[-1]
        self.rect = [c00.x, c00.y, c11.x, c11.y]
        self.X_SENDERS = min(self.gy, self.KT, self.NTC)  # the row's readers are cores that own a column
        self.units = [[j for j in range(self.NTC) if j % self.n_cores == i] for i in range(self.n_cores)]
        assert all(self.units[i] for i in range(self.X_SENDERS)), "every row sender owns a column"
        stripe, extra = divmod(self.KT, self.X_SENDERS)
        self.x_parts, first = [], 0
        for i in range(self.n_cores):
            count = (stripe + (i < extra)) if i < self.X_SENDERS else 0
            self.x_parts.append((first, count))
            first += count
        max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        self.PAYLOAD = max(p for p in (4 * X_TILE, 2 * X_TILE, X_TILE) if p <= max_payload and (self.NTC * X_TILE) % p == 0)
        self.n_owned_max = max(len(u) for u in self.units)
        all_cores = ttnn.num_cores_to_corerangeset(self.n_cores, grid, row_wise=True)
        self.gsem_ready = ttnn.create_global_semaphore(mesh_device, all_cores, 0)
        self.gsem_rx = ttnn.create_global_semaphore(mesh_device, all_cores, 0)
        self.compute = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)

    def _node(self, r, c):
        n = self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        return n, int(n.chip_id), int(n.mesh_id)

    def __call__(self, x):
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT, (x.dtype, x.layout)
        assert tuple(int(d) for d in x.padded_shape) == (1, 1, _TILE, self.D), x.padded_shape
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.NTC * _TILE]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.mesh,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        cb_x, cb_w, cb_hdr, cb_out = 0, 1, 2, 16
        sem_xgo, sem_xready, sem_cnt = 0, 1, 2
        c0 = self.noc[0]
        waddrs = [w.buffer_address() for w in self.ws]
        gready = ttnn.get_global_semaphore_address(self.gsem_ready)
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for col in range(self.cols):
                g, pos = divmod(col, self.tp)
                me, _, _ = self._node(r, col)
                peers = []
                if self.mcast:
                    for nb_col, n_targets in ((col + 1, self.tp - 1 - pos), (col - 1, pos)):
                        if n_targets == 0:
                            peers += [0] * 7
                            continue
                        nb, chip, mesh = self._node(r, nb_col)
                        hops = [0, 0, 0, 0]
                        hops[ttnn.get_eth_forwarding_direction(me, nb)] = n_targets
                        peers += [1, chip, mesh] + hops
                else:
                    for q in range(self.tp):
                        if q != pos:
                            _, chip, mesh = self._node(r, g * self.tp + q)
                            peers += [chip, mesh, int(q > pos)]
                rd, wr, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for i in range(self.n_cores):
                    cx, cy = i % self.gx, i // self.gx
                    units = self.units[i]
                    x_first, x_count = self.x_parts[i]
                    mn = self.noc[i]
                    rd[cx][cy] = (
                        [x.buffer_address(), int(i == 0), c0.x, c0.y]
                        + self.rect
                        + [sem_xgo, sem_xready, sem_cnt, int(x_count > 0), x_first, x_count, len(units)]
                        + [pos, gready, grx, mn.x, mn.y]
                        + peers
                        + waddrs
                        + units
                    )
                    wr[cx][cy] = [y.buffer_address(), c0.x, c0.y, sem_cnt, len(units), pos * self.NTC] + units
                    cm[cx][cy] = [len(units)]
                kernels = [
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/{'sk_tp2_reader' if self.mcast else 'sk_tp_reader'}.cpp",
                        core_ranges=self.cores,
                        compile_time_args=[cb_x, cb_w, cb_hdr, self.KT, self.NTC, self.BLK, self.RING, self.n_cores]
                        + [self.X_SENDERS, X_TILE, W_TILE, self.LAYERS, int(self.col_contig), self.tp, self.NTC]
                        + [self.PAYLOAD, int(self.exchange)]
                        + ttnn.TensorAccessorArgs(x).get_compile_time_args()
                        + ttnn.TensorAccessorArgs(self.ws[0]).get_compile_time_args(),
                        runtime_args=rd,
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/sk_tp_writer.cpp",
                        core_ranges=self.cores,
                        compile_time_args=[cb_x, cb_out, X_TILE, self.KT, self.LAYERS]
                        + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
                        runtime_args=wr,
                        config=ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=f"{_KERNELS}/sk_chain_compute.cpp",
                        core_ranges=self.cores,
                        compile_time_args=[cb_x, cb_w, cb_out, self.KT, self.BLK, self.LAYERS],
                        runtime_args=cm,
                        config=self.compute,
                    ),
                ]

                def cb(index, fmt, pages, page):
                    f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
                    return ttnn.CBDescriptor(total_size=pages * page, core_ranges=self.cores, format_descriptors=[f])

                cbs = [
                    cb(cb_x, ttnn.bfloat16, 2 * self.KT, X_TILE),
                    cb(cb_w, ttnn.bfloat8_b, self.RING * self.BLK, W_TILE),
                    cb(cb_hdr, ttnn.uint32, 3, 256),  # three fabric packet headers (core 0)
                    cb(cb_out, ttnn.bfloat16, 2, X_TILE),
                ]
                sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.cores, initial_value=0) for i in range(3)]
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
                if self.exchange:
                    ref = prog.kernels[0].runtime_args[0][0]
                    for nb_col, has in ((col + 1, pos + 1 < self.tp), (col - 1, pos > 0)):
                        ref.append(int(has))
                        if has:
                            nb, _, _ = self._node(r, nb_col)
                            ref.extend(ttnn.setup_fabric_connection(me, nb, 0, prog, ttnn.CoreCoord(0, 0)))
                coord = ttnn.MeshCoordinate(r, col)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([x, *self.ws, y], mpd)
        return y


class OverlapChain(DenseChain):
    """The weight-overlap probe: :class:`DenseChain` on column-sharded weights with a phase that
    reads no weights before each layer's products (``phase_r`` tile matmuls of a scratch tile, never packed) and
    ``pre`` of each core's weight blocks of the layer read BEFORE the row is waited on, i.e. while the phase and the
    hand-off run (``kernels/sk_ovl_{reader,compute}.cpp``, the writer ``sk_chain_writer.cpp``). ``pre`` = 0 reads
    nothing ahead; ``pre`` = ``blocks_a_core`` reads a core's whole share of a product ahead. ``noread`` reads no
    weights at all (the phase's and the hand-offs' time alone; a wrong output). The phase writes nothing, so the
    output is the products' and bit-identical to :class:`DenseChain`'s whatever ``phase_r`` and ``pre``."""

    def __init__(self, ws, device, phase_r=0, pre=0, noread=False, fidelity=ttnn.MathFidelity.HiFi2):
        super().__init__(ws, device, fidelity=fidelity)
        assert self.col_contig, "the probe reads column-sharded weights (one request a block)"
        self.NB = self.KT // self.BLK
        self.blocks_a_core = max(len(u) for u in self.units) * self.NB
        assert 0 <= pre <= self.blocks_a_core, (pre, self.blocks_a_core)
        self.phase_r, self.pre, self.noread = phase_r, pre, noread
        self.RING_O = max(3, pre + 2)

    def __call__(self, x):
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT, (x.dtype, x.layout)
        assert tuple(int(d) for d in x.padded_shape) == (1, 1, _TILE, self.D), x.padded_shape
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, _TILE, self.D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
        )
        cb_x, cb_w, cb_s, cb_out = 0, 1, 2, 16
        sem_xgo, sem_xready, sem_cnt = 0, 1, 2
        rd, wr, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        c0 = self.noc[0]
        waddrs = [w.buffer_address() for w in self.ws]
        for i in range(self.n_cores):
            cx, cy = i % self.gx, i // self.gx
            units = self.units[i]
            x_first, x_count = self.x_parts[i]
            rd[cx][cy] = (
                [x.buffer_address(), int(i == 0), c0.x, c0.y]
                + self.rect
                + [sem_xgo, sem_xready, sem_cnt, int(x_count > 0), x_first, x_count, len(units)]
                + waddrs
                + units
            )
            wr[cx][cy] = [y.buffer_address(), c0.x, c0.y, sem_cnt, len(units)] + units
            cm[cx][cy] = [len(units)]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_ovl_reader.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_w, cb_s, self.KT, self.NT, self.BLK, self.RING_O, self.n_cores]
                + [self.X_SENDERS, X_TILE, W_TILE, self.L, int(self.noread), self.pre]
                + ttnn.TensorAccessorArgs(x).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.ws[0]).get_compile_time_args(),
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_chain_writer.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_out, X_TILE, self.KT, self.L]
                + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNELS}/sk_ovl_compute.cpp",
                core_ranges=self.cores,
                compile_time_args=[cb_x, cb_w, cb_out, self.KT, self.BLK, self.L, cb_s, self.phase_r],
                runtime_args=cm,
                config=self.compute,
            ),
        ]

        def cb(index, fmt, pages, page):
            f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=self.cores, format_descriptors=[f])

        cbs = [
            cb(cb_x, ttnn.bfloat16, 2 * self.KT, X_TILE),
            cb(cb_w, ttnn.bfloat8_b, self.RING_O * self.BLK, W_TILE),
            cb(cb_s, ttnn.bfloat16, 1, X_TILE),
            cb(cb_out, ttnn.bfloat16, 2, X_TILE),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.cores, initial_value=0) for i in range(3)]
        ttnn.generic_op([x, *self.ws, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return y
