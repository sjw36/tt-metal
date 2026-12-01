# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The cross-stage carry probe.

Whether a JIT kernel on one pipeline stage (a submesh of the (4, 8) parent) can write over the fabric into a DRAM
buffer of the next stage (another submesh) and signal it, so that a stage program's last phase could be the carry
and the host's socket pairs (``pp4_pipeline.carry_decode``, 3.2 ms of host dispatch a tick) would go.

``XStageCarry(parent, stages, b, nbytes)``: boundary ``b`` -> ``b + 1``. Each chip (r, c) of stage ``b`` sends
``src`` (its ``nbytes``, fp32 tiles) to chip (r, c) of stage ``b + 1``'s ``dst``: ``send()`` launches the sender
program on stage ``b`` (``kernels/sk_xstage_send.cpp``) and ``recv()`` the receiver on stage ``b + 1``
(``kernels/sk_xstage_recv.cpp``), each on its own stage's command queue, not awaited. Flow control is a credit pair
of global semaphores made here, before any capture: the sender waits for a credit on its own (made with one), the
receiver returns one after the sender's increment of its ``gsem_rx`` reaches it. Every wait is bounded
(``spin_limit`` polls); each program writes [status, polls] to its chip's ``status`` page (0 done, 1 timed out).
Routing: 2D unicast to the destination chip's fabric node, the connection to the first hop toward it (the parent's
neighbouring chip on the boundary's axis)."""

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import STAGE_OFFSETS, STAGE_SHAPE

_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_TILE = 32
PAGE = _TILE * _TILE * 4  # an fp32 tile


def _sign(v: int) -> int:
    return (v > 0) - (v < 0)


class XStageCarry:
    def __init__(self, parent, stages, b: int, nbytes: int, spin_limit: int = 200_000_000):
        assert 0 <= b < len(stages) - 1
        self.parent, self.b = parent, b
        self.src_mesh, self.dst_mesh = stages[b], stages[b + 1]
        self.rows, self.cols = STAGE_SHAPE
        self.spin_limit = spin_limit
        max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        assert PAGE <= max_payload, (PAGE, max_payload)
        self.ntiles = max(1, nbytes // PAGE)
        self.nbytes = self.ntiles * PAGE
        self.core = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        self.crs = crs
        self.gsem_rx = ttnn.create_global_semaphore(self.dst_mesh, crs, 0)
        self.gsem_credit = ttnn.create_global_semaphore(self.src_mesh, crs, 1)
        shape = ttnn.Shape([1, 1, _TILE, self.ntiles * _TILE])
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.src = ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, self.src_mesh, dram)
        self.dst = ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, self.dst_mesh, dram)
        st = ttnn.Shape([1, 1, 1, 32])
        self.status_s = ttnn.allocate_tensor_on_device(st, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.src_mesh, dram)
        self.status_r = ttnn.allocate_tensor_on_device(st, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.dst_mesh, dram)
        (r0, c0), (r1, c1) = STAGE_OFFSETS[b], STAGE_OFFSETS[b + 1]
        self.delta = (r1 - r0, c1 - c0)
        assert (self.delta[0] == 0) != (self.delta[1] == 0), f"boundary {b} is not along one axis: {self.delta}"
        self.o_src, self.o_dst = (r0, c0), (r1, c1)
        self.tx_noc = self.src_mesh.worker_core_from_logical_core(self.core)
        self.rx_noc = self.dst_mesh.worker_core_from_logical_core(self.core)
        self.hops = abs(self.delta[0]) + abs(self.delta[1])

    def _node(self, pr: int, pc: int):
        n = self.parent.get_fabric_node_id(ttnn.MeshCoordinate(pr, pc))
        return n, int(n.chip_id), int(n.mesh_id)

    def _toward(self, pr: int, pc: int, d: tuple) -> tuple:
        return pr + _sign(d[0]), pc + _sign(d[1])

    def _cb(self, index, fmt, pages, page):
        f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=self.crs, format_descriptors=[f])

    def send(self):
        cb_buf, cb_hdr = 0, 1
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        gcr = ttnn.get_global_semaphore_address(self.gsem_credit)
        ct = [cb_buf, cb_hdr, PAGE, self.ntiles]
        for t in (self.src, self.dst, self.status_s):
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for c in range(self.cols):
                ps, pd = (self.o_src[0] + r, self.o_src[1] + c), (self.o_dst[0] + r, self.o_dst[1] + c)
                me, _, _ = self._node(*ps)
                _, dchip, dmesh = self._node(*pd)
                hop, _, _ = self._node(*self._toward(*ps, self.delta))
                rt = ttnn.RuntimeArgs()
                rt[0][0] = [self.src.buffer_address(), self.dst.buffer_address(), dchip, dmesh] + [
                    self.rx_noc.x,
                    self.rx_noc.y,
                    grx,
                    gcr,
                    self.spin_limit,
                    self.status_s.buffer_address(),
                ]
                kern = ttnn.KernelDescriptor(
                    kernel_source=f"{_KERNELS}/sk_xstage_send.cpp",
                    core_ranges=self.crs,
                    compile_time_args=ct,
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
                cbs = [self._cb(cb_buf, ttnn.float32, 2, PAGE), self._cb(cb_hdr, ttnn.uint32, 2, 256)]
                prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
                ref = prog.kernels[0].runtime_args[0][0]
                ref.append(1)
                ref.extend(ttnn.setup_fabric_connection(me, hop, 0, prog, self.core))
                ref.append(0)
                coord = ttnn.MeshCoordinate(r, c)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([self.src, self.status_s], mpd)

    def recv(self):
        cb_buf, cb_hdr = 0, 1
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        gcr = ttnn.get_global_semaphore_address(self.gsem_credit)
        ct = [cb_buf, cb_hdr] + list(ttnn.TensorAccessorArgs(self.status_r).get_compile_time_args())
        back = (-self.delta[0], -self.delta[1])
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for c in range(self.cols):
                ps, pd = (self.o_src[0] + r, self.o_src[1] + c), (self.o_dst[0] + r, self.o_dst[1] + c)
                me, _, _ = self._node(*pd)
                _, schip, smesh = self._node(*ps)
                hop, _, _ = self._node(*self._toward(*pd, back))
                rt = ttnn.RuntimeArgs()
                rt[0][0] = [grx, schip, smesh, self.tx_noc.x, self.tx_noc.y, gcr, self.spin_limit] + [
                    self.status_r.buffer_address()
                ]
                kern = ttnn.KernelDescriptor(
                    kernel_source=f"{_KERNELS}/sk_xstage_recv.cpp",
                    core_ranges=self.crs,
                    compile_time_args=ct,
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
                cbs = [self._cb(cb_buf, ttnn.uint32, 1, 128), self._cb(cb_hdr, ttnn.uint32, 1, 256)]
                prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
                ref = prog.kernels[0].runtime_args[0][0]
                ref.append(1)
                ref.extend(ttnn.setup_fabric_connection(me, hop, 0, prog, self.core))
                ref.append(0)
                coord = ttnn.MeshCoordinate(r, c)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([self.dst, self.status_r], mpd)

    # --- host checks --------------------------------------------------------------------------------------------
    def fill(self, seed: int) -> torch.Tensor:
        """A fresh ``src`` on every chip of stage b (distinct a chip): [rows, cols, 32, W] on the host."""
        g = torch.Generator().manual_seed(seed)
        host = torch.randn(self.rows, self.cols, _TILE, self.ntiles * _TILE, generator=g)
        flat = torch.cat([host[:, c] for c in range(self.cols)], dim=-1).unsqueeze(1)  # [rows, 1, 32, cols * W]
        mapper = ttnn.ShardTensor2dMesh(self.src_mesh, (self.rows, self.cols), dims=(0, 3))
        h = ttnn.from_torch(flat, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
        ttnn.copy_host_to_device_tensor(h, self.src)
        return host

    @staticmethod
    def per_chip(t, rows, cols) -> list:
        d = ttnn.get_device_tensors(t)
        return [[ttnn.to_torch(d[r * cols + c]) for c in range(cols)] for r in range(rows)]
