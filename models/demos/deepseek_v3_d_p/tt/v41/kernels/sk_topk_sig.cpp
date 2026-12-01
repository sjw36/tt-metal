// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the decode router's top-k (tt/v41/sk_moe.py SkTopk; kernels/sk_topk_dm.cpp has the roles): on a column
// core, once the compute kernel has packed the unbiased scores (cb_u) and the biased keys (cb_b), count SEM_COL up
// on every row core. Every other core does nothing.
//
// compile_time_args = [cb_u, cb_b]
// runtime args      = [is_col, rows, row noc x * rows, row noc y * rows]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t SEM_COL = 0;

void kernel_main() {
    const uint32_t is_col = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_u = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    if (!is_col) {
        return;
    }
    DataflowBuffer ub(cb_u), kb(cb_b);
    ub.wait_front(1);
    kb.wait_front(1);
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(2 + i), y = get_arg_val<uint32_t>(2 + rows + i);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SEM_COL)), 1);
    }
    noc_async_atomic_barrier();
}
