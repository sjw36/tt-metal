// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The segment barrier (the phase framework): between two phases of one
// program, every core's writer increments the hub's SEM_BAR once its phase's writes are done; the hub's reader waits
// for every core's increment (cumulative: k * NBAR before phase k) and increments every core's SEM_GO; every other
// reader waits for SEM_GO >= k before its phase k. The compute kernels need nothing: their phase k reads CBs the
// reader fills only after the barrier. Only the data-movement kernels include this header.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// a writer: this core's phase is written out
template <uint32_t SEM_BAR>
inline void seg_writer_done(uint32_t hub_x, uint32_t hub_y) {
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(SEM_BAR)), 1);
    noc_async_atomic_barrier();
}

// the hub's reader before phase k (k >= 1): every core's writer has finished phase k - 1; then release every core.
// The cores' NoC coordinates are runtime arguments [xy0, nb words a pair) ... ].
template <uint32_t SEM_BAR, uint32_t SEM_GO>
inline void seg_hub_release(uint32_t k, uint32_t nbar, uint32_t xy0, uint32_t ncores) {
    volatile tt_l1_ptr uint32_t* bar = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_BAR));
    noc_semaphore_wait_min(bar, k * nbar);
    for (uint32_t i = 0; i < ncores; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(xy0 + 2 * i), y = get_arg_val<uint32_t>(xy0 + 2 * i + 1);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SEM_GO)), 1);
    }
    noc_async_atomic_barrier();
}

// any other reader before phase k (k >= 1)
template <uint32_t SEM_GO>
inline void seg_reader_wait(uint32_t k) {
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GO));
    noc_semaphore_wait_min(go, k);
}
