// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The decode step's sparse_sdpa index rows of a compressed layer in one data-movement program
// (tt/v41/index_rows.py fused_index_rows; V41_DECODE_INDEX_ROWS=fused): per row u of rows [row_start,
// row_start + row_count) of the [R, W + C] uint32 row-major output,
//   out[u, j]     = window[u, j]                                       for j < W
//   out[u, W + j] = comp[u, j] == SENTINEL ? SENTINEL : comp[u, j] + base + min(u, users - 1) * stride   for j < C
// or, with POSITIONAL (V41_POOL_SPLIT=...,pos), the selection's position in place of its word:
//   out[u, W + j] = comp[u, j] == SENTINEL ? SENTINEL : j + base + min(u, users - 1) * stride            for j < C
// (pool_split.stage_rows' positions: where(eq(sel, -1), -1, iota), offset to the staging region).
// which is batch_decode._index_rows' tilize, int32 typecast, eq / add / where, uint32 typecast, untilize and concat
// (the int32 add and the uint32 add have the same bits; the where writes -1, i.e. SENTINEL). All three tensors are
// DRAM-interleaved, one page per row. Data movement only.
//
// compile_time_args = [cb_scratch, W, C, TensorAccessorArgs(window)..., TensorAccessorArgs(comp)...,
//                      TensorAccessorArgs(out)..., POSITIONAL]
// runtime args      = [window_addr, comp_addr, out_addr, row_start, row_count, base, stride, users]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t window_addr = get_arg_val<uint32_t>(0);
    const uint32_t comp_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t row_start = get_arg_val<uint32_t>(3);
    const uint32_t row_count = get_arg_val<uint32_t>(4);
    const uint32_t base = get_arg_val<uint32_t>(5);
    const uint32_t stride = get_arg_val<uint32_t>(6);
    const uint32_t users = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr auto window_args = TensorAccessorArgs<3>();
    constexpr auto comp_args = TensorAccessorArgs<window_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<comp_args.next_compile_time_args_offset()>();
    constexpr uint32_t POSITIONAL = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
    static_assert((W * 4) % 64 == 0, "the compressed part starts 64-byte aligned in L1");

    if (row_count == 0) {
        return;
    }
    const auto window = TensorAccessor(window_args, window_addr);
    const auto comp = TensorAccessor(comp_args, comp_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t row_l1 = (scratch.get_write_ptr() + 63) & ~63u;  // one output row, (W + C) * 4 bytes
    volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1);

    for (uint32_t u = row_start; u < row_start + row_count; ++u) {
        noc_async_write_barrier();  // the previous row has left L1
        noc_async_read(window.get_noc_addr(u, 0), row_l1, W * 4);
        noc_async_read(comp.get_noc_addr(u, 0), row_l1 + W * 4, C * 4);
        noc_async_read_barrier();
        const uint32_t off = base + (u < users ? u : users - 1) * stride;
        for (uint32_t j = W; j < W + C; ++j) {
            const uint32_t v = row[j];
            row[j] = v == SENTINEL ? SENTINEL : (POSITIONAL ? j - W : v) + off;
        }
        noc_async_write(row_l1, out.get_noc_addr(u, 0), (W + C) * 4);
    }
    noc_async_write_barrier();
}
