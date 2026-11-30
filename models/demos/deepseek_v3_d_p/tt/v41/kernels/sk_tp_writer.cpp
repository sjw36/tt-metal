// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the persistent TP chain (tt/v41/stage_chain.py DenseChainTP; kernels/sk_tp_reader.cpp has the dataflow):
// kernels/sk_chain_writer.cpp with the chip's place in the row: layers 0 .. LAYERS - 2 write owned output tile j
// (a local column of this chip's weight slice) into core 0's x CB at slot (l + 1) % 2, page PBASE + j (PBASE = the
// chip's position in its TP group x NTC), and increment core 0's count; the last layer writes it to page j of this
// chip's ``y`` [1, 1, 32, D / TP]. NoC 1, unicast writes only.
//
// compile_time_args = [cb_x, cb_out, X_TILE, XT, LAYERS, TensorAccessorArgs(y)...]
// runtime args      = [y_addr, core0_nx, core0_ny, sem_cnt, n_units, pbase, j * n_units]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t core0_nx = get_arg_val<uint32_t>(1);
    const uint32_t core0_ny = get_arg_val<uint32_t>(2);
    const uint32_t sem_cnt_id = get_arg_val<uint32_t>(3);
    const uint32_t n_units = get_arg_val<uint32_t>(4);
    const uint32_t pbase = get_arg_val<uint32_t>(5);
    constexpr uint32_t UNITS = 6;

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(2);
    constexpr uint32_t XT = get_compile_time_arg_val(3);
    constexpr uint32_t LAYERS = get_compile_time_arg_val(4);
    constexpr auto y_args = TensorAccessorArgs<5>();

    if (n_units == 0) {
        return;
    }
    const auto y = TensorAccessor(y_args, y_addr, X_TILE);
    DataflowBuffer xb(cb_x), out(cb_out);
    const uint32_t x_base = xb.get_write_ptr();
    const uint64_t core0_cnt = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_cnt_id));
    for (uint32_t l = 0; l < LAYERS; ++l) {
        const uint32_t slot = x_base + ((l + 1) & 1) * XT * X_TILE;
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t j = get_arg_val<uint32_t>(UNITS + u);
            out.wait_front(1);
            if (l + 1 < LAYERS) {
                noc_async_write(
                    out.get_read_ptr(), get_noc_addr(core0_nx, core0_ny, slot + (pbase + j) * X_TILE), X_TILE);
                noc_async_write_barrier();
                noc_semaphore_inc(core0_cnt, 1);
            } else {
                noc_async_write(out.get_read_ptr(), y.get_noc_addr(j), X_TILE);
                noc_async_write_barrier();
            }
            out.pop_front(1);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
