# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The Engram chain's fused decode programs. Each is one
``ttnn.generic_op`` JIT program (kernels/egf_*.cpp) making, element by element, the calls the library chain of record
makes, so its output is the chain's bit for bit (the probe and the check sites measure it):

* ``egf_rows`` (``V41_ENGRAM_FUSE=r``): ``TtV41Engram.rows()`` at decode from the TP-gathered packed rows: 96 cores,
  the e4m3 x e8m0 decode as integer arithmetic on the data-movement RISCs, written straight into ``[1, 1, 32, 6144]``.
* ``egf_terms_sum`` and ``egf_gate_update`` (``V41_ENGRAM_FUSE=t``): ``forward``'s stream half at decode (B1+C's
  tail, ``_tail_b1c``) as two programs either side of the stats' library all-gather: the three terms and the stacked
  SFPU fp32 sum (a plane a core, 12 cores), then the gate and ``x + gate * value`` (80 cores, each its copy's gate).

The circular buffers are one generic role set shared by the three programs ("the circular
buffers should be generic and re-used"): ``in0``..``in3`` (0..3), ``acc`` (8), ``aux0`` (9: the reduce's scaler, the
gate), ``aux1`` (10: the broadcast gate), ``out`` (16), ``stage`` (24: the rows' scratch); each program binds the
roles it uses. ``V41_ENGRAM_FUSE_CHECK=<n>``: the first n eager calls of each fused site also run the code of record
and compare word for word on every chip (``egf_check``, said in the log as ``V41_EGF check``)."""

import os
import struct

import numpy as np
import torch

import ttnn

_KERNEL_DIR = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
F32_TILE = 32 * 32 * 4
BF16_TILE = 32 * 32 * 2
IN0, IN1, IN2, IN3, ACC, AUX0, AUX1, OUT, STAGE = 0, 1, 2, 3, 8, 9, 10, 16, 24

FUSE = frozenset(p for p in os.environ.get("V41_ENGRAM_FUSE", "").split(",") if p)
assert FUSE <= {"r", "t", "h"}, f"V41_ENGRAM_FUSE={sorted(FUSE)}: parts r, t, h"
FUSE_CHECK = int(os.environ.get("V41_ENGRAM_FUSE_CHECK", "0") or 0)
_checked: dict = {}


def checking(site) -> bool:
    """Whether the next call of ``site`` is checked (V41_ENGRAM_FUSE_CHECK)."""
    return _checked.get(site, 0) < FUSE_CHECK


def _raw(t):
    import torch

    a = ttnn.to_torch(t).contiguous().view(-1)
    if a.dtype.is_floating_point:
        a = a.view({2: torch.int16, 4: torch.int32}[a.element_size()])
    return a


def egf_check(site, new, ref) -> list:
    """``new`` against ``ref`` word for word on every chip, said as ``V41_EGF check <site> <n>: ... [...]``."""
    from loguru import logger

    n = _checked.get(site, 0) + 1
    _checked[site] = n
    words = []
    for da, db in zip(ttnn.get_device_tensors(new), ttnn.get_device_tensors(ref)):
        a, b = _raw(da), _raw(db)
        words.append(int((a != b).sum()) if a.shape == b.shape else -1)
    logger.info(
        f"V41_EGF check {site} {n}: {tuple(new.shape)} {new.dtype} against {tuple(ref.shape)} {ref.dtype}: "
        f"words differing per chip {words}"
    )
    return words


def f32_bits(v: float) -> int:
    """The fp32 bits of ``static_cast<float>(v)`` (binary_ng's fp32 scalar; round to nearest even)."""
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _cores(device, n: int):
    """The first ``n`` cores of the compute grid, row-major -> ([(x, y)], CoreRangeSet)."""
    grid = device.compute_with_storage_grid_size()
    assert n <= grid.x * grid.y, (n, grid)
    coords = [(i % grid.x, i // grid.x) for i in range(n)]
    ranges = [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in coords]
    return coords, ttnn.CoreRangeSet(ranges)


def _cb(index: int, total: int, cores, dtype, page: int) -> ttnn.CBDescriptor:
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
    return ttnn.CBDescriptor(total_size=total, core_ranges=cores, format_descriptors=[fmt])


def _acc(t) -> list:
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _interleaved(t, dtype, layout, what: str) -> None:
    """``t`` is ``dtype`` / ``layout`` and interleaved in DRAM."""
    memory = t.memory_config()
    assert t.dtype == dtype and t.layout == layout, f"{what}: {t.dtype} {t.layout}, not {dtype} {layout}"
    assert not memory.is_sharded() and memory.buffer_type == ttnn.BufferType.DRAM, f"{what}: {memory}"


# The e8m0 scale codes at which the code of record's decode (``_decode_packed``) is not the exact product that R
# computes: codes 1 to 8 (the record's scale is off by about
# 2^-127 there; R is exact) and 255 (e8m0 NaN: the record gives inf for every value). R is bitwise to the record on
# every other code; a row carrying one of these raises (check_scale_codes) rather than differ.
RECORD_INEXACT_SCALES = frozenset([*range(1, 9), 255])


# 256 entries, True at a guarded code: one indexed read of the step's scale bytes
_GUARDED = np.zeros(256, dtype=bool)
_GUARDED[sorted(RECORD_INEXACT_SCALES)] = True


def check_scale_codes(packed, layer) -> None:
    """V41_ENGRAM_FUSE=r: ``packed`` (a decode step's host rows, uint16 [N, 160], the rows R will read) holds no scale
    code at which R and the code of record differ; raises otherwise. One numpy view of the step's 8 scale bytes a row
    and one lookup (the torch form cost 0.09 to 0.18 ms a stage in fixed overhead)."""
    codes = packed.view(torch.int16).numpy()[:, 128:132].view(np.uint8)
    if _GUARDED[codes].any():
        bad = sorted({int(c) for c in codes[_GUARDED[codes]]})
        raise RuntimeError(
            f"V41_ENGRAM_FUSE=r: Engram layer {layer} looked up a row with e8m0 scale code(s) {bad}, where R is not "
            "the code of record's word; run without r"
        )


def stream_ok(x) -> bool:
    """Whether the fused tail takes this stream tensor: DRAM-interleaved only, the layout the gates exercised
    here; any other stream (L1, sharded) keeps the code of record, so no ungated fused path runs."""
    memory = x.memory_config()
    return not memory.is_sharded() and memory.buffer_type == ttnn.BufferType.DRAM


def _compute_config(fp32_roles) -> ttnn.ComputeConfigDescriptor:
    """ENGRAM_COMPUTE_CONFIG's (HiFi4, fp32 DST, approx off); the fp32 roles unpacked to DST in fp32, as the record's
    fp32 programs unpack every fp32 operand."""
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in fp32_roles:
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = modes
    return config


def egf_rows(gathered, cols: int, head_dim: int):
    """R: the TP-gathered packed rows (uint16 ROW_MAJOR ``[1, 1, 32 * cols, 160]``, token-major, DRAM) -> ``rows()``
    ``[1, 1, 32, cols * head_dim]`` bf16 TILE (DRAM), bit for bit ``_decode_packed`` + the gather + the reshape."""
    _interleaved(gathered, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, "the gathered packed rows")
    assert head_dim == 256 and gathered.shape[-1] == 160 and gathered.shape[2] == 32 * cols, tuple(gathered.shape)
    device = gathered.device()
    rows = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, cols * head_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(device, cols * 4)
    args = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(coords):
        args[cx][cy] = [gathered.buffer_address(), rows.buffer_address(), i // 4, i % 4, cols]
    ct = _acc(gathered) + _acc(rows)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/egf_rows.cpp",
            core_ranges=cores,
            compile_time_args=[byte] + ct,
            runtime_args=args,
            config=config,
        )
        for byte, config in ((0, ttnn.ReaderConfigDescriptor()), (1, ttnn.WriterConfigDescriptor()))
    ]
    half = 32 * 2 * 64 + BF16_TILE
    stage = 2 * half + 64
    cbs = [_cb(STAGE, stage, cores, ttnn.bfloat16, stage)]
    return ttnn.generic_op([gathered, rows], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def egf_terms_sum(x, kv, qk_rows, hc: int):
    """T, first program: x ``[1, 1, 32, hc * L]`` fp32, kv ``[1, 1, 32, (hc + 1) * L]`` bf16 (TILE, DRAM), qk_rows the
    qk weight broadcast to 32 rows (fp32, x's shape) -> the stacked stats ``[1, 3 * hc, 32, 1]`` fp32 TILE, bit for bit
    ``_tail_b1c``'s ``_sum(concat([_copy(t, c, L) for t in terms for c in range(hc)], dim=1))``."""
    _interleaved(x, ttnn.float32, ttnn.TILE_LAYOUT, "x")
    _interleaved(kv, ttnn.bfloat16, ttnn.TILE_LAYOUT, "kv")
    _interleaved(qk_rows, ttnn.float32, ttnn.TILE_LAYOUT, "qk rows")
    assert x.shape[2] == 32 and tuple(qk_rows.shape) == tuple(x.shape), (tuple(x.shape), tuple(qk_rows.shape))
    wt = x.shape[-1] // (32 * hc)
    assert kv.shape[-1] == (hc + 1) * wt * 32, (tuple(kv.shape), hc, wt)
    device = x.device()
    planes = 3 * hc
    stats = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, planes, 32, 1]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(device, planes)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for p, (cx, cy) in enumerate(coords):
        q, c = divmod(p, hc)
        rd[cx][cy] = [x.buffer_address(), kv.buffer_address(), qk_rows.buffer_address(), q, c, wt]
        cp[cx][cy] = [q]
        wr[cx][cy] = [stats.buffer_address(), p, 1]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/egf_terms_reader.cpp",
            core_ranges=cores,
            compile_time_args=_acc(x) + _acc(kv) + _acc(qk_rows),
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/egf_one_writer.cpp",
            core_ranges=cores,
            compile_time_args=[0] + _acc(stats),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/egf_terms_compute.cpp",
            core_ranges=cores,
            compile_time_args=[wt],
            runtime_args=cp,
            config=_compute_config((IN0, IN2, ACC)),
        ),
    ]
    cbs = [
        _cb(IN0, 2 * F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(IN1, 2 * BF16_TILE, cores, ttnn.bfloat16, BF16_TILE),
        _cb(IN2, 2 * F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(ACC, wt * F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(AUX0, F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(OUT, F32_TILE, cores, ttnn.float32, F32_TILE),
    ]
    return ttnn.generic_op([x, kv, qk_rows, stats], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def egf_gate_update(gathered, x, kv, hc: int, tp: int, inv_dim: float, eps: float, scale: float, cores_per_copy=20):
    """T, second program: the TP-gathered stats ``[1, tp * 3 * hc, 32, 1]`` fp32, x, kv -> ``x + update`` ``[1, 1, 32,
    hc * L]`` fp32 TILE, bit for bit ``_tail_b1c`` from its all-gather on (no token mask)."""
    _interleaved(gathered, ttnn.float32, ttnn.TILE_LAYOUT, "the gathered stats")
    assert gathered.shape[1] == tp * 3 * hc and gathered.shape[2] == 32, tuple(gathered.shape)
    wt = x.shape[-1] // (32 * hc)
    assert wt % cores_per_copy == 0, (wt, cores_per_copy)
    per = wt // cores_per_copy
    device = x.device()
    _interleaved(x, ttnn.float32, ttnn.TILE_LAYOUT, "x")
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(device, hc * cores_per_copy)
    bits = [f32_bits(inv_dim), f32_bits(eps), f32_bits(scale)]
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(coords):
        c, first = i // cores_per_copy, (i % cores_per_copy) * per
        rd[cx][cy] = [
            gathered.buffer_address(),
            x.buffer_address(),
            kv.buffer_address(),
            c,
            first,
            per,
            wt,
            hc,
            tp,
            *bits,
        ]
        cp[cx][cy] = [per]
        wr[cx][cy] = [out.buffer_address(), c * wt + first, per]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/egf_gate_reader.cpp",
            core_ranges=cores,
            compile_time_args=_acc(gathered) + _acc(x) + _acc(kv),
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/egf_one_writer.cpp",
            core_ranges=cores,
            compile_time_args=[1] + _acc(out),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/egf_gate_compute.cpp",
            core_ranges=cores,
            compile_time_args=[tp],
            runtime_args=cp,
            config=_compute_config((IN0, IN1, IN2, ACC, AUX1)),
        ),
    ]
    cbs = [
        _cb(IN0, 3 * tp * F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(IN1, 3 * F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(IN2, 2 * F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(IN3, 2 * BF16_TILE, cores, ttnn.bfloat16, BF16_TILE),
        _cb(ACC, 2 * F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(AUX0, F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(AUX1, F32_TILE, cores, ttnn.float32, F32_TILE),
        _cb(OUT, 2 * F32_TILE, cores, ttnn.float32, F32_TILE),
    ]
    return ttnn.generic_op([gathered, x, kv, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
