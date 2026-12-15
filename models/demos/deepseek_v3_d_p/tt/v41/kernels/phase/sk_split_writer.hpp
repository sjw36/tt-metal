// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_split_writer.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework); the standalone
// kernel is the wrapper kernels/sk_split_writer.cpp (CTO = 0, RT0 = 0). Converted mechanically: no other
// change to the body but the hub reader's connection index word and two end-of-phase CB pops.
#pragma once
// The mHC site's split as one program (tt/v41/sk_mhc.py SkSplit): the writer of a
// K-split core. mhc_proj_writer.cpp's weight stream unchanged (the column w in this core's K blocks, in the reader's
// block order), but the core's partial [32, 32] fp32 tile goes to the hub's receive buffer (cb_p, slot `split`,
// the same L1 address on every core of the program) and increments the hub's program semaphore, in place of a DRAM
// write the next op would sum. Decode tile only: one tile row.
//
// compile_time_args = [cb_w, cb_out, cb_p, KT, BK, TensorAccessorArgs(w)]
// runtime args      = [w_addr, nb_start, nb_count, split, hub_noc_x, hub_noc_y, sem_p_id]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "phase/skz.hpp"  // SKZ(name) a device-profiler zone under -DSKZ_ZONES, else nothing

template <uint32_t CTO>
inline void phase_sk_split_writer(const uint32_t RT0) {
    const uint32_t w_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t nb_start = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t nb_count = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t split = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t hub_x = get_arg_val<uint32_t>(RT0 + 4);
    const uint32_t hub_y = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t sem_p_id = get_arg_val<uint32_t>(RT0 + 6);

    constexpr uint32_t cb_w = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_p = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t KT = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t BK = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t NB = KT / BK;
    constexpr auto w_args = TensorAccessorArgs<CTO + 5>();

    const auto ws = TensorAccessor(w_args, w_addr);
    Noc noc;
    DataflowBuffer w(cb_w);
    DataflowBuffer dfb(cb_out);
    const uint32_t page = get_local_cb_interface(cb_out).fifo_page_size;
    // one tile row (r = 0): mhc_proj_writer.cpp's block order for row 0
    const uint32_t b0 = 0;
    for (uint32_t i = 0; i < nb_count; ++i) { SKZ("SKZ-PW-W");
        const uint32_t k0 = (nb_start + (b0 + i) % nb_count) * BK;
        w.reserve_back(BK);
        for (uint32_t b = 0; b < BK; ++b) {
            noc.async_read(ws, w, page, {.page_id = k0 + b}, {.offset_bytes = b * page});
        }
        noc.async_read_barrier();
        w.push_back(BK);
    }
    (void)NB;
    { SKZ("SKZ-PW-OWAIT"); dfb.wait_front(1); }
    const uint32_t src = get_read_ptr(cb_out);
    const uint64_t dst = get_noc_addr(hub_x, hub_y, get_write_ptr(cb_p) + split * page);
    { SKZ("SKZ-PW-SEND"); noc_async_write(src, dst, page);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, sem_p_id), 1);  // a global semaphore's address
    noc_async_atomic_barrier(); }
    dfb.pop_front(1);
}
