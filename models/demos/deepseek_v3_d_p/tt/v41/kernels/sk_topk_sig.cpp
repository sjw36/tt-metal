// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the decode router's top-k (tt/v41/sk_moe.py SkTopk; kernels/sk_topk_dm.cpp has the roles): on a column
// core, once the compute kernel has packed the unbiased scores (cb_u) and the biased keys (cb_b), count SEM_COL up
// on every row core. Every other core does nothing.
//
// With GATE (V41_SK_MOE=...,gate): a helper sends its fp32 K-segment partial into its column core's cb_grecv
// (slot q - 1) and counts SEM_GP there; a column core first sends its bf16 chip partial (cb_gc) into the gate hub's
// send area (slot n, counting SEM_GPARTS there) and into its own cb_gsum (slot my_pos, counting its SEM_GOWN).
//
// compile_time_args = [cb_u, cb_b, GATE, cb_gp, cb_gc, cb_gsum, cb_grecv, cb_gsend]
// runtime args      = [is_col, rows, row noc x * rows, row noc y * rows, grole (0, 1 column, 2 helper), n, q,
//                      dest noc x, dest noc y (the hub for a column core, the column core for a helper), my_pos,
//                      my noc x, my noc y]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t SEM_COL = 0, SEM_GP = 2, SEM_GOWN = 3, SEM_GPARTS = 5;

void kernel_main() {
    const uint32_t is_col = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_u = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t GATE = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gp = get_compile_time_arg_val(3);
    constexpr uint32_t cb_gc = get_compile_time_arg_val(4);
    constexpr uint32_t cb_gsum = get_compile_time_arg_val(5);
    constexpr uint32_t cb_grecv = get_compile_time_arg_val(6);
    constexpr uint32_t cb_gsend = get_compile_time_arg_val(7);
    constexpr uint32_t X_TILE = 2048, F_TILE = 4096;
    if constexpr (GATE) {
        const uint32_t g = 2 + 2 * rows;
        const uint32_t grole = get_arg_val<uint32_t>(g);
        const uint32_t n = get_arg_val<uint32_t>(g + 1), q = get_arg_val<uint32_t>(g + 2);
        const uint32_t dx = get_arg_val<uint32_t>(g + 3), dy = get_arg_val<uint32_t>(g + 4);
        const uint32_t my_pos = get_arg_val<uint32_t>(g + 5);
        const uint32_t mx = get_arg_val<uint32_t>(g + 6), my = get_arg_val<uint32_t>(g + 7);
        if (grole == 2) {
            DataflowBuffer gp(cb_gp);
            gp.wait_front(1);
            const uint32_t dst = DataflowBuffer(cb_grecv).get_write_ptr() + (q - 1) * F_TILE;  // the same on every core
            noc_async_write(gp.get_read_ptr(), get_noc_addr(dx, dy, dst), F_TILE);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(dx, dy, get_semaphore(SEM_GP)), 1);
            noc_async_atomic_barrier();
            gp.pop_front(1);
            return;
        }
        if (grole == 1) {
            DataflowBuffer gc(cb_gc);
            gc.wait_front(1);
            const uint32_t src = gc.get_read_ptr();
            noc_async_write(src, get_noc_addr(dx, dy, DataflowBuffer(cb_gsend).get_write_ptr() + n * X_TILE), X_TILE);
            noc_async_write(src, get_noc_addr(mx, my, DataflowBuffer(cb_gsum).get_write_ptr() + my_pos * X_TILE), X_TILE);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(dx, dy, get_semaphore(SEM_GPARTS)), 1);
            noc_semaphore_inc(get_noc_addr(mx, my, get_semaphore(SEM_GOWN)), 1);
            noc_async_atomic_barrier();
            gc.pop_front(1);
        }
    }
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
