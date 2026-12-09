# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode carry as a fabric write
(``V41_PP4_CARRY=fabric``; built from ``sk_xstage.py``).

``FabricCarry(parent, meshes, b, outb, inb)``: boundary ``b`` -> ``b + 1`` of one decode group. ``outb`` are the
group's out-buffers on stage ``b`` and ``inb`` its in-buffers on stage ``b + 1`` (``pp4_decode.StageDecoder``'s, the
same names, shapes and dtypes, every one DRAM interleaved). Three programs, each built once and run on its own stage's
command queue, so each can be captured in the stage's step:

* ``send()`` on stage ``b`` (``kernels/sk_carry_send.cpp``), the step's last program: ``NC`` cores a chip, core ``i``
  on fabric link ``i``. Each core waits for its credit (a global semaphore made with one), takes it back, then copies
  its share of every buffer's pages (units of at most the fabric's payload, dealt round robin over the cores) from
  chip (r, c)'s ``outb`` into the same pages of chip (r, c)'s ``inb`` on stage ``b + 1``, each unit one fused fabric
  packet: the write, then an atomic increment of the receiver's ``rx`` semaphore once the write is flushed;
* ``wait()`` on stage ``b + 1`` (``kernels/sk_carry_wait.cpp``), the step's first program: one core a chip waits for
  ``rx`` to count every unit of the call, then takes the count back. The step reads ``inb`` only after it;
* ``credit()`` on stage ``b + 1`` (``kernels/sk_carry_credit.cpp``), after the step's last read of ``inb``: one core
  a chip increments each sender core's credit over the fabric, so the next ``send`` of this group may overwrite
  ``inb``.

Every wait is bounded (``spin_limit`` polls). A wait that times out writes [1, polls] into its program's slot of a
status page (``status_send`` on stage ``b``, ``status_recv`` on ``b + 1``, made zero here) and goes on; nothing is
written otherwise, so a nonzero word is sticky and ``check()`` reads them all. Both semaphores are made here, before
any capture. Routing as the probe's: 2D unicast to the destination chip's fabric node, the connection to the first
hop toward it along the boundary's axis."""

import os

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import STAGE_OFFSETS, STAGE_SHAPE

_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_ELEM = {ttnn.float32: 4, ttnn.uint32: 4, ttnn.bfloat16: 2}
NSLOT = 8  # a sender core's L1 slots: a batch of reads issued together, then sent
STATUS_WORDS = 64  # a status page: 256 bytes, four 64-byte slots


# ``V41_L1I_XTRIM`` = 16 or 4 trims the TP reduce-scatter exchange of every
# SkOut and SkMoeTail to rows 0-15 (faces 0-1 of each bf16 tile) or rows 0-3; unset or empty: the code as it was.
XTRIM_FORMS = {"": None, "16": (1024, 1, 512), "4": (128, 2, 512)}
XTRIM = os.environ.get("V41_L1I_XTRIM", "")
assert XTRIM in XTRIM_FORMS, f"V41_L1I_XTRIM={XTRIM!r}: 16, 4 or unset"


def skx_defines(obj, exchange: bool = False, prefix: str = "SKX") -> list:
    """``obj.skx`` =
    (chunk, nchunk, foff), set by a probe (the L1 intermediates probes, not in this tree), as the kernels' <prefix>_CH / _NCH / _FOFF defines; for an exchange
    (SkOut, SkMoeTail) with no ``skx`` of its own, ``V41_L1I_XTRIM``'s form; else none (the code as it was)."""
    skx = obj.__dict__.get("skx")
    if skx is None and exchange:
        skx = XTRIM_FORMS[XTRIM]
    if not skx:
        return []
    ch, nch, foff = skx
    return [(f"{prefix}_CH", str(ch)), (f"{prefix}_NCH", str(nch)), (f"{prefix}_FOFF", str(foff))]


def _sign(v: int) -> int:
    return (v > 0) - (v < 0)


def _pages(t) -> tuple[int, int]:
    """(page bytes, pages) of a chip's DRAM-interleaved buffer: a tile a page, or a row a page (row-major)."""
    shape = [int(d) for d in t.shape]
    elem = _ELEM[t.dtype]
    lead = 1
    for d in shape[:-2]:
        lead *= d
    h, w = shape[-2], shape[-1]
    if t.layout == ttnn.TILE_LAYOUT:
        assert h % 32 == 0 and w % 32 == 0, shape
        return 32 * 32 * elem, lead * (h // 32) * (w // 32)
    return w * elem, lead * h


class FabricCarry:
    def __init__(self, parent, meshes, b: int, outb: dict, inb: dict, ncores: int = 2, spin_limit: int = 400_000_000):
        assert 0 <= b < len(meshes) - 1
        assert set(outb) == set(inb), (sorted(outb), sorted(inb))
        self.parent, self.b = parent, b
        self.src_mesh, self.dst_mesh = meshes[b], meshes[b + 1]
        self.rows, self.cols = STAGE_SHAPE
        self.nc, self.spin_limit = ncores, spin_limit
        self.payload = min(int(ttnn.get_tt_fabric_max_payload_size_bytes()), 4096)
        self.names = sorted(inb)
        self.bufs = []  # (name, src, dst, page bytes, pages)
        for name in self.names:
            s, d = outb[name], inb[name]
            assert (tuple(s.shape), s.dtype, s.layout) == (tuple(d.shape), d.dtype, d.layout), (name, s, d)
            page, n = _pages(s)
            assert page % 64 == 0, (name, page)  # DRAM alignment: a page's units start aligned
            self.bufs.append((name, s, d, page, n))
        self.units = sum(n * (-(-page // self.payload)) for _, _, _, page, n in self.bufs)
        self.bytes = sum(page * n for _, _, _, page, n in self.bufs)
        self.cores = [ttnn.CoreCoord(i, 0) for i in range(self.nc)]
        self.crs_tx = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[-1])])
        self.crs_rx = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[0])])
        self.gsem_rx = ttnn.create_global_semaphore(self.dst_mesh, self.crs_rx, 0)
        self.gsem_credit = ttnn.create_global_semaphore(self.src_mesh, self.crs_tx, 1)
        st = ttnn.Shape([1, 1, 1, STATUS_WORDS])
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.status_send = ttnn.allocate_tensor_on_device(st, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.src_mesh, dram)
        self.status_recv = ttnn.allocate_tensor_on_device(st, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.dst_mesh, dram)
        for t, mesh in ((self.status_send, self.src_mesh), (self.status_recv, self.dst_mesh)):
            zero = ttnn.from_torch(
                torch.zeros(1, 1, 1, STATUS_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
            ttnn.copy_host_to_device_tensor(zero, t)
        (r0, c0), (r1, c1) = STAGE_OFFSETS[b], STAGE_OFFSETS[b + 1]
        self.delta = (r1 - r0, c1 - c0)
        assert (self.delta[0] == 0) != (self.delta[1] == 0), f"boundary {b} is not along one axis: {self.delta}"
        self.o_src, self.o_dst = (r0, c0), (r1, c1)
        self.tx_noc = [self.src_mesh.worker_core_from_logical_core(c) for c in self.cores]
        self.rx_noc = self.dst_mesh.worker_core_from_logical_core(self.cores[0])
        for name, s, d, _, _ in self.bufs:  # the sender addresses them as DRAM interleaved (InterleavedAddrGen)
            for t in (s, d):
                mc = t.memory_config()
                assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, (name, mc)
        self.st_acc = list(ttnn.TensorAccessorArgs(self.status_send).get_compile_time_args())
        self.p_send, self.p_wait, self.p_credit = self._send(), self._wait(), self._credit()
        self.io_send = [self.bufs[0][1], self.status_send]
        self.io_recv = [self.bufs[0][2], self.status_recv]

    def describe(self) -> str:
        return (
            f"boundary {self.b}->{self.b + 1}: {len(self.bufs)} buffers {self.names}, {self.bytes} bytes a chip, "
            f"{self.units} units of <= {self.payload} bytes over {self.nc} cores / links"
        )

    def _node(self, pr: int, pc: int):
        n = self.parent.get_fabric_node_id(ttnn.MeshCoordinate(pr, pc))
        return n, int(n.chip_id), int(n.mesh_id)

    @staticmethod
    def _toward(pr: int, pc: int, d: tuple) -> tuple:
        return pr + _sign(d[0]), pc + _sign(d[1])

    @staticmethod
    def _cb(crs, index, fmt, pages, page):
        f = ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=crs, format_descriptors=[f])

    def _send(self):
        cb_buf, cb_hdr = 0, 1
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        gcr = ttnn.get_global_semaphore_address(self.gsem_credit)
        ct = [cb_buf, cb_hdr, self.payload, NSLOT] + self.st_acc
        tensors = []
        for _, s, d, page, n in self.bufs:
            tensors += [s.buffer_address(), d.buffer_address(), page, n]
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for c in range(self.cols):
                ps, pd = (self.o_src[0] + r, self.o_src[1] + c), (self.o_dst[0] + r, self.o_dst[1] + c)
                me, _, _ = self._node(*ps)
                _, dchip, dmesh = self._node(*pd)
                hop, _, _ = self._node(*self._toward(*ps, self.delta))
                rt = ttnn.RuntimeArgs()
                for i, core in enumerate(self.cores):
                    rt[core.x][core.y] = [
                        dchip,
                        dmesh,
                        self.rx_noc.x,
                        self.rx_noc.y,
                        grx,
                        gcr,
                        self.spin_limit,
                        self.status_send.buffer_address(),
                        i,
                        self.nc,
                        len(self.bufs),
                    ] + tensors
                kern = ttnn.KernelDescriptor(
                    kernel_source=f"{_KERNELS}/sk_carry_send.cpp",
                    core_ranges=self.crs_tx,
                    compile_time_args=ct,
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
                cbs = [
                    self._cb(self.crs_tx, cb_buf, ttnn.uint32, NSLOT, self.payload),
                    self._cb(self.crs_tx, cb_hdr, ttnn.uint32, 1, 256),
                ]
                prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
                for i, core in enumerate(self.cores):
                    ref = prog.kernels[0].runtime_args[core.x][core.y]
                    ref.append(1)
                    ref.extend(ttnn.setup_fabric_connection(me, hop, i, prog, core))
                    ref.append(0)
                coord = ttnn.MeshCoordinate(r, c)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return mpd

    def _wait(self):
        grx = ttnn.get_global_semaphore_address(self.gsem_rx)
        ct = list(self.st_acc)
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for c in range(self.cols):
                rt = ttnn.RuntimeArgs()
                rt[0][0] = [grx, self.units, self.spin_limit, self.status_recv.buffer_address()]
                kern = ttnn.KernelDescriptor(
                    kernel_source=f"{_KERNELS}/sk_carry_wait.cpp",
                    core_ranges=self.crs_rx,
                    compile_time_args=ct,
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
                cbs = [self._cb(self.crs_rx, 0, ttnn.uint32, 1, 64)]
                prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
                coord = ttnn.MeshCoordinate(r, c)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return mpd

    def _credit(self):
        cb_hdr = 0
        gcr = ttnn.get_global_semaphore_address(self.gsem_credit)
        back = (-self.delta[0], -self.delta[1])
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(self.rows):
            for c in range(self.cols):
                ps, pd = (self.o_src[0] + r, self.o_src[1] + c), (self.o_dst[0] + r, self.o_dst[1] + c)
                me, _, _ = self._node(*pd)
                _, schip, smesh = self._node(*ps)
                hop, _, _ = self._node(*self._toward(*pd, back))
                rt = ttnn.RuntimeArgs()
                rt[0][0] = [schip, smesh, gcr, self.nc] + [v for n in self.tx_noc for v in (n.x, n.y)]
                kern = ttnn.KernelDescriptor(
                    kernel_source=f"{_KERNELS}/sk_carry_credit.cpp",
                    core_ranges=self.crs_rx,
                    compile_time_args=[cb_hdr],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
                cbs = [self._cb(self.crs_rx, cb_hdr, ttnn.uint32, 1, 256)]
                prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
                ref = prog.kernels[0].runtime_args[0][0]
                ref.append(1)
                ref.extend(ttnn.setup_fabric_connection(me, hop, 0, prog, self.cores[0]))
                ref.append(0)
                coord = ttnn.MeshCoordinate(r, c)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return mpd

    # --- the three programs, each on its own stage's queue, not awaited ------------------------------------------
    def send(self):
        return ttnn.generic_op(self.io_send, self.p_send)

    def wait(self):
        return ttnn.generic_op(self.io_recv, self.p_wait)

    def credit(self):
        return ttnn.generic_op(self.io_recv, self.p_credit)

    # --- host check ---------------------------------------------------------------------------------------------
    def check(self) -> dict:
        """Every chip's status words, both stages: {"ok": bool, "send": [...], "recv": [...]} (a nonzero first word of
        a 64-byte slot is a timed-out wait: send slots 0..NC-1, recv slot 0)."""
        out = {}
        for key, t in (("send", self.status_send), ("recv", self.status_recv)):
            words = [ttnn.to_torch(d).reshape(-1).tolist() for d in ttnn.get_device_tensors(t)]
            out[key] = [[w[16 * k : 16 * k + 2] for k in range(4) if w[16 * k]] for w in words]
        out["ok"] = not any(any(v) for key in ("send", "recv") for v in out[key])
        return out
