// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of V41_ENGRAM_FUSE=t's programs: ``count`` fp32 tiles of the
// out role, in order, to pages first .. first + count - 1 of ``out``. With FILL set (the second program) it first
// serves the compute kernel the gate tile broadcast along its rows: it waits for the gate role's tile, writes into the
// broadcast role's tile every row's column-0 value across the row (fill_tile_with_first_column's copy, 32-bit, as the
// record's column-broadcast reader does for ``multiply(gate, value)``), and hands it back.
//
// compile_time_args = [FILL, TensorAccessorArgs(out)]
// runtime args      = [out_addr, first, count]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t FILL = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto dst = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    constexpr uint32_t F32 = 32 * 32 * 4;
    if constexpr (FILL) {
        DataflowBuffer gate(9), bcast(10);
        gate.wait_front(1);
        bcast.reserve_back(1);
        auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gate.get_read_ptr());
        auto* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bcast.get_write_ptr());
        for (uint32_t pair = 0; pair < 2; ++pair) {
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t left = pair * 512 + r * 16;
                const uint32_t v = src[left];
                for (uint32_t col = 0; col < 16; ++col) {
                    b[left + col] = v;
                    b[left + 256 + col] = v;
                }
            }
        }
        bcast.push_back(1);
        gate.pop_front(1);
    }
    DataflowBuffer out(16);
    for (uint32_t i = 0; i < count; ++i) {
        out.wait_front(1);
        noc_async_write(out.get_read_ptr(), dst.get_noc_addr(first + i, 0), F32);
        noc_async_write_barrier();
        out.pop_front(1);
    }
}
