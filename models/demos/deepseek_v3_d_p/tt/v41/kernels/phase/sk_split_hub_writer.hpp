// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_split_hub_writer.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework); the standalone
// kernel is the wrapper kernels/sk_split_hub_writer.cpp (CTO = 0, RT0 = 0). Converted mechanically: no other
// change to the body but the hub reader's connection index word and two end-of-phase CB pops.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "phase/skz.hpp"  // SKZ(name) a device-profiler zone under -DSKZ_ZONES, else nothing

// Writes the three per-token-tile outputs (pre, post, comb) back to DRAM.
template <uint32_t CTO>
inline void phase_sk_split_hub_writer(const uint32_t RT0) {
    const uint32_t pre_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t post_addr = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t comb_addr = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t num_token_tiles = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t start_tile = get_arg_val<uint32_t>(RT0 + 4);  // this core's first output page

    constexpr uint32_t cb_pre = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_post = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_comb = get_compile_time_arg_val(CTO + 2);
    constexpr auto pre_args = TensorAccessorArgs<CTO + 3>();
    constexpr auto post_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();

    const uint32_t pre_page = get_local_cb_interface(cb_pre).fifo_page_size;
    const uint32_t post_page = get_local_cb_interface(cb_post).fifo_page_size;
    const uint32_t comb_page = get_local_cb_interface(cb_comb).fifo_page_size;

    const auto s_pre = TensorAccessor(pre_args, pre_addr);
    const auto s_post = TensorAccessor(post_args, post_addr);
    const auto s_comb = TensorAccessor(comb_args, comb_addr);

    Noc noc;
    CircularBuffer cbp(cb_pre), cbq(cb_post), cbc(cb_comb);

    // the three writes of a token-tile in flight together, one barrier (each output CB has two slots,
    // so the compute kernel is never held by a write)
    for (uint32_t t = 0; t < num_token_tiles; ++t) { SKZ("SKZ-HW-T");
        { SKZ("SKZ-HW-WAIT"); cbp.wait_front(1); }
        noc.async_write(cbp, s_pre, pre_page, {}, {.page_id = start_tile + t});
        cbq.wait_front(1);
        noc.async_write(cbq, s_post, post_page, {}, {.page_id = start_tile + t});
        cbc.wait_front(1);
        noc.async_write(cbc, s_comb, comb_page, {}, {.page_id = start_tile + t});
        noc.async_write_barrier();
        cbp.pop_front(1);
        cbq.pop_front(1);
        cbc.pop_front(1);
    }
}
