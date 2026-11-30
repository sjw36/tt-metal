// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the balanced persistent dense chain (tt/v41/stage_chain.py DenseChain2; kernels/sk_chain2_reader.cpp
// has the dataflow): per layer, each unit this core does not own has its fp32 partial written into the owner's
// cb_recv at the unit's slot and the owner's sem_recv incremented (kernels/dense_row_writer.cpp's partial path).
// The owned output tiles are the reader's. NoC 1, unicast writes only.
//
// compile_time_args = [cb_part, cb_recv, PART_TILE, S, LAYERS]
// runtime args      = [sem_recv, n_units, (owned, owner_nx, owner_ny, slot) * n_units]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t sem_recv_id = get_arg_val<uint32_t>(0);
    const uint32_t n_units = get_arg_val<uint32_t>(1);
    constexpr uint32_t UNITS = 2;

    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(1);
    constexpr uint32_t PART_TILE = get_compile_time_arg_val(2);
    constexpr uint32_t S = get_compile_time_arg_val(3);
    constexpr uint32_t LAYERS = get_compile_time_arg_val(4);

    if (S == 1 || n_units == 0) {
        return;
    }
    DataflowBuffer part(cb_part), recv(cb_recv);
    const uint32_t recv_l1 = recv.get_write_ptr();  // the CB's base: the same on every core
    for (uint32_t l = 0; l < LAYERS; ++l) {
        for (uint32_t u = 0; u < n_units; ++u) {
            if (get_arg_val<uint32_t>(UNITS + 4 * u)) {
                continue;
            }
            const uint32_t onx = get_arg_val<uint32_t>(UNITS + 4 * u + 1), ony = get_arg_val<uint32_t>(UNITS + 4 * u + 2);
            const uint32_t slot = get_arg_val<uint32_t>(UNITS + 4 * u + 3);
            part.wait_front(1);
            noc_async_write(part.get_read_ptr(), get_noc_addr(onx, ony, recv_l1 + slot * PART_TILE), PART_TILE);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(onx, ony, get_semaphore(sem_recv_id)), 1);
            part.pop_front(1);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
