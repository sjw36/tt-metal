// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The compute threads' side of the phase boundary (phase/seg_barrier.hpp has the rule): each of UNPACK, MATH
// and PACK waits for the reader's flag (the received register of FLAG_CB holds the phase number once the reader has
// zeroed every CB's counters), then resets its own cb_interface copy (the pointers, the unpacker's acked and the
// packer's received counts) before its phase k. Included by the compute segment kernels after their phase headers,
// which bring the compute API (cb_interface, get_cb_tiles_received_ptr, reg_read).
#pragma once
#include <cstdint>
#include "seg_table.hpp"  // the arena-relative CB table and the format table

__attribute__((noinline)) void seg_compute_flag_wait(uint32_t flag_cb, uint32_t k) {
    const uint32_t p = reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(flag_cb));
    while ((reg_read(p) & 0xFFFFu) < k) {
    }
}

__attribute__((noinline)) void seg_compute_reset_cbs() {
    for (uint32_t i = 0; i < 64; ++i) {  // Blackhole: 64 CBs
        LocalCBInterface& c = get_local_cb_interface(i);
        const uint32_t base = c.fifo_limit - c.fifo_size;
        c.fifo_rd_ptr = base;
        c.fifo_wr_ptr = base;
        c.fifo_wr_tile_ptr = 0;
        c.tiles_acked_received_init = 0;
    }
}
