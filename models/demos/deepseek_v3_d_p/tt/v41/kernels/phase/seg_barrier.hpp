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

// the hub's reader releases every core by multicast, one write a rectangle of the program's cores (the
// runtime arguments [r0, 5 words a rectangle): NoC x0, y0, x1, y1 and the destination count, the hub itself not
// counted where it lies inside), the pattern of sk_shared_reader's SEM_ACT release: the local semaphore set
// to k, then its value multicast. 118 unicasts cost ~8 us a barrier, a multicast a few hundred ns.
// BOTH data-movement RISCs of a core signal done (seg_writer_done, also from the reader after its phase):
// a hub core's writer may have nothing to write and finish at once while its reader is still in the phase (SkOut's
// chip hub in its reduce-scatter), and the next phase's hub then opened its fabric connection on the same link and
// killed the one still in use (tt-triage: the hubs at TP positions 2 and 3 blocked in the send, 0 and 1
// waiting for their acknowledgements). The hub waits for 2 * nbar a phase and signals for its own reader first.
template <uint32_t SEM_BAR, uint32_t SEM_GO>
inline void seg_hub_release_mcast(uint32_t k, uint32_t nbar, uint32_t r0, uint32_t nrect) {
    volatile tt_l1_ptr uint32_t* bar = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_BAR));
    noc_semaphore_wait_min(bar, k * 2 * nbar);
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GO));
    *go = k;
    for (uint32_t i = 0; i < nrect; ++i) {
        const uint32_t a = r0 + 5 * i;
        const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
        const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
        const uint32_t nd = get_arg_val<uint32_t>(a + 4);
        if (nd) {
            noc_semaphore_set_multicast(get_semaphore(SEM_GO), get_noc_multicast_addr(x0, y0, x1, y1, get_semaphore(SEM_GO)), nd);
        }
    }
    noc_async_write_barrier();
}

// a reader, once past the barrier into phase k, zeroes phase k + 1's semaphore window on its own core. A
// program's semaphores are set to their initial values at launch only, so a window two phases may share (SkOut's and
// the router's in segment B, with the split between them: 16 ids a core, the fabric connections need three each) is
// zeroed here: every core does it before it can finish phase k, so before the hub can release phase k + 1, and no
// traffic of the window's earlier user remains (its writers were done before the barrier into k). Adjacent phases
// may not share a window (the composer checks).
inline void seg_zero_window(uint32_t sem0, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem0 + i)) = 0;
    }
}

// any other reader before phase k (k >= 1)
template <uint32_t SEM_GO>
inline void seg_reader_wait(uint32_t k) {
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GO));
    noc_semaphore_wait_min(go, k);
}
