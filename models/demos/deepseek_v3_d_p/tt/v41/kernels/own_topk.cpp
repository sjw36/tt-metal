// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_POOL_SPLIT=...,gtk
// (tt/v41/pool_split.py own_topk): the columns' gathered selections in user order. ``in`` is the all-gathered
// [1, TP, RT * 32, K] uint32 tiles (column c's tile rows at pages (c * RT + rt) * KT + t, KT = K / 32); row u of the
// row-major [1, 1, ROWS, K] ``out`` (one page a row) is, for u < USERS, row j = u / TP of column c = u % TP, and the
// sentinel for u >= USERS. A uint32 tile is four 16 x 16 faces of 1 KB, element (r, x) at face (r / 16) * 2 + x / 16,
// byte (r % 16) * 64 + (x % 16) * 4: a row's 32 words of tile t are two 64-byte runs. Data movement only.
//
// compile_time_args = [cb_scratch, K, USERS, TP, RT, TensorAccessorArgs(in)..., TensorAccessorArgs(out)...]
// runtime args      = [in_addr, out_addr, first row, row count]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t USERS = get_compile_time_arg_val(2);
    constexpr uint32_t TP = get_compile_time_arg_val(3);
    constexpr uint32_t RT = get_compile_time_arg_val(4);
    constexpr auto in_args = TensorAccessorArgs<5>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t KT = K / 32;
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
    static_assert(K % 32 == 0, "whole tiles a row");

    const auto in = TensorAccessor(in_args, in_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t row_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    for (uint32_t u = first; u < first + count; ++u) {
        if (u < USERS) {
            const uint32_t c = u % TP, j = u / TP;
            const uint32_t page0 = (c * RT + (j >> 5)) * KT;
            const uint32_t r = j & 31;
            const uint32_t face_row = (((r >> 4) << 1) << 10) + ((r & 15) << 6);
            for (uint32_t t = 0; t < KT; ++t) {
                const uint64_t src = in.get_noc_addr(page0 + t, face_row);
                noc_async_read(src, row_l1 + t * 128, 64);
                noc_async_read(src + 1024, row_l1 + t * 128 + 64, 64);
            }
            noc_async_read_barrier();
        } else {
            volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1);
            for (uint32_t i = 0; i < K; ++i) {
                row[i] = SENTINEL;
            }
        }
        noc_async_write(row_l1, out.get_noc_addr(u, 0), K * 4);
        noc_async_write_barrier();
    }
}
