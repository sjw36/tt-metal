# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode step's ``sparse_sdpa`` index rows of a compressed layer as one data-movement program
(``V41_DECODE_INDEX_ROWS=fused``, the index-rows fusion).

``batch_decode._index_rows`` builds a compressed layer's rows from the layer's window ring rows and the source's
selected compressed rows with eight programs: ``to_layout`` (tilize), ``typecast`` to int32, ``eq(-1)``,
``add(user_offsets)``, ``where``, ``typecast`` to uint32, ``to_layout`` (untilize, one core) and ``concat``.
:func:`fused_index_rows` writes the same uint32 row-major rows in one program (``kernels/index_rows_fused.cpp``):
each row's window part copied, each selected row offset by its user's base in the pool, the sentinel kept. The
offsets are the pool's ``_user_offsets`` (``comp_row(source) + min(u, users - 1) * slots[source].rows``), passed as
three runtime integers instead of a tiled tensor. Integer data movement: bit-identical by construction (the int32
and uint32 sums have the same bits; ``where`` writes -1, the sentinel). Default ``composite`` (the eight programs).
"""

import os

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import _cores, _split

INDEX_ROWS = os.environ.get("V41_DECODE_INDEX_ROWS", "composite")
assert INDEX_ROWS in ("composite", "fused"), INDEX_ROWS
_KERNEL = "models/demos/deepseek_v3_d_p/tt/v41/kernels/index_rows_fused.cpp"


def _dram_rows(t, what: str) -> None:
    memory = t.memory_config()
    assert t.layout == ttnn.ROW_MAJOR_LAYOUT and t.dtype == ttnn.uint32, (what, t.layout, t.dtype)
    assert memory.buffer_type == ttnn.BufferType.DRAM and not memory.is_sharded(), f"index rows {what}: DRAM"


def fused_index_rows(window, compressed, base: int, stride: int, users: int, positional: bool = False):
    """``[1, 1, R, W]`` window rows and ``[1, 1, R, C]`` selected compressed rows (uint32 row-major, DRAM-interleaved,
    the sentinel 0xFFFFFFFF) -> ``[1, 1, R, W + C]``: the window part as it is, each selected row plus
    ``base + min(u, users - 1) * stride`` for row ``u``, the sentinel kept. ``positional`` (V41_POOL_SPLIT=...,pos,
    the positional layout): each selected row's position ``j`` in its row in place of its word, the same offset and
    sentinel (the staging region's rows: ``pool_split.stage_rows``' positions without their six tile programs)."""
    _dram_rows(window, "window")
    _dram_rows(compressed, "compressed")
    r, w, c = int(window.shape[2]), int(window.shape[3]), int(compressed.shape[3])
    assert int(compressed.shape[2]) == r and (w * 4) % 64 == 0 and 0 < users <= r, (
        tuple(window.shape),
        tuple(compressed.shape),
        users,
    )
    device = window.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, r, w + c]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(device, r)
    args = ttnn.RuntimeArgs()
    for (cx, cy), (first, count) in zip(coords, _split(r, len(coords))):
        args[cx][cy] = [
            window.buffer_address(),
            compressed.buffer_address(),
            out.buffer_address(),
            first,
            count,
            base,
            stride,
            users,
        ]
    kernel = ttnn.KernelDescriptor(
        kernel_source=_KERNEL,
        core_ranges=cores,
        compile_time_args=[0, w, c]
        + ttnn.TensorAccessorArgs(window).get_compile_time_args()
        + ttnn.TensorAccessorArgs(compressed).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        + [int(positional)],
        runtime_args=args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    scratch = 64 + (w + c) * 4
    page = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
    cbs = [ttnn.CBDescriptor(total_size=scratch, core_ranges=cores, format_descriptors=[page])]
    return ttnn.generic_op([window, compressed, out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))
