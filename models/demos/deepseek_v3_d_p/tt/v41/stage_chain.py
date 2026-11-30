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
            assert w.memory_config().buffer_type == ttnn.BufferType.DRAM and not w.memory_config().is_sharded()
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
                + [X_TILE, W_TILE, self.L]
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
