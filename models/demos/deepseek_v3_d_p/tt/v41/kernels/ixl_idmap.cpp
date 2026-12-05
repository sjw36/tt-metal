// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The candidate selection's id map as one program (V41_IXL=idmap;
// tt/v41/indexer_kernels.py id_map). For a top-k's positions pos [R, N] (uint32
// row-major) into rows laid out as runs of 2^SHIFT elements in rank order, and the rank's id table [R, L]:
//   out[i, j] = pos >> 31 ? 0xFFFFFFFF : table[i, min(pos >> SHIFT, L - 1)] * 2^SHIFT + (pos & (2^SHIFT - 1))
// in uint32 arithmetic, which is indexer.py's tilize / bitwise_right_shift / minimum / untilize / gather / tilize /
// multiply / add / bitwise_and / _keep_sentinel / untilize chain (candidates' rank -> block id, _topk_in_rows' pick
// -> row id) on the same integers; rows R .. R_OUT - 1 of the output are FILL (the decode tile's pad rows).
// Data movement and integer arithmetic only.
//
// A RISC-V owns columns [c0, c1) of one output row (c0 a multiple of 16: 64-byte aligned reads and writes).
//
// compile_time_args = [cb_scratch, N, L, SHIFT, MAX_COLS, TensorAccessorArgs(pos)..., TensorAccessorArgs(table)...,
//                      TensorAccessorArgs(out)...]
// runtime args      = [pos_addr, table_addr, out_addr, row, c0, c1, live_rows, fill]   (c1 == c0: idle)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t pos_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t c0 = get_arg_val<uint32_t>(4);
    const uint32_t c1 = get_arg_val<uint32_t>(5);
    const uint32_t live_rows = get_arg_val<uint32_t>(6);
    const uint32_t fill = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr uint32_t L = get_compile_time_arg_val(2);
    constexpr uint32_t SHIFT = get_compile_time_arg_val(3);
    constexpr uint32_t MAX_COLS = get_compile_time_arg_val(4);
    constexpr auto pos_args = TensorAccessorArgs<5>();
    constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr uint32_t MASK = (1u << SHIFT) - 1;

    if (c1 <= c0) {
        return;
    }
    const uint32_t n = c1 - c0;
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    // scratch (64-byte aligned): table row (L * 4, rounded to 64) | positions (MAX_COLS * 4) | output (MAX_COLS * 4)
    const uint32_t table_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t pos_l1 = table_l1 + ((L * 4 + 63) & ~63u);
    const uint32_t out_l1 = pos_l1 + ((MAX_COLS * 4 + 63) & ~63u);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);

    if (row >= live_rows) {
        for (uint32_t j = 0; j < n; ++j) {
            dst[j] = fill;
        }
    } else {
        const auto pos = TensorAccessor(pos_args, pos_addr);
        const auto table = TensorAccessor(table_args, table_addr);
        noc_async_read(table.get_noc_addr(row, 0), table_l1, L * 4);
        noc_async_read(pos.get_noc_addr(row, c0 * 4), pos_l1, (n * 4 + 15) & ~15u);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos_l1);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t v = p[j];
            if (v >> 31) {
                dst[j] = 0xFFFFFFFFu;
            } else {
                uint32_t rank = v >> SHIFT;
                rank = rank < L - 1 ? rank : L - 1;
                dst[j] = (t[rank] << SHIFT) + (v & MASK);
            }
        }
    }
    noc_async_write(out_l1, out.get_noc_addr(row, c0 * 4), n * 4);
    noc_async_write_barrier();
}
