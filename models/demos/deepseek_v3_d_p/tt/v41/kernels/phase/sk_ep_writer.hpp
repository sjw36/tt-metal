// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_ep_writer.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_ep_writer.cpp (CTO = 0, RT0 = 0). Converted
// mechanically: no other change to the body.
#pragma once
// Writer of the routed expert FFN as the MoE's weighted partial (tt/v41/sk_ep.py SkEpFfn, ``V41_SK_MOE=...,ep``;
// the stage kernel): kernels/ep_dec_writer.cpp's up stream, and this core's output tiles once, after the last
// pass (bf16, the chip's partial of the column's 32 tokens: tile row 0 of the output, the owned columns); zero tiles
// when no local expert is selected. The rest of this header is ep_dec_writer.cpp's.
//
// ep_dec_writer.cpp (tt/v41/moe_c1.py EpFfnDecode; kernels/ep_dec_reader.cpp has the dataflow). kernels/ep_ffn_writer.cpp per pass (a local expert and one 32-row
// block of its count): the pass's whole up K streamed on NoC 1 in the reader's order, the next pass's as soon as
// the compute has consumed it; and this core's output tiles of the pass, bfp8, to the output buffer (bfp8 TILE,
// the dispatch buffer's rows) at tile row ``region[table[l]] / 32 + i`` and the owned columns: the expert's region,
// where the combine reads them.
//
// compile_time_args = ep_dec_reader.cpp's (cb_out and OUT_TILE at 36 and 37, the output's TensorAccessorArgs last)
// runtime args      = ep_dec_reader.cpp's (out_addr at 4)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t NONE = 0xFFFFFFFFu;

#ifdef SKM_TIMER
// V41_SK_MOE_TIMERS=1: this core's wall clock at the kernel's start and at its end (any
// return), two words into a DRAM page (bank 0, SKM_TIMER) a program; the L1 source is a free CB area at the end
struct SkmTimer {
    uint32_t l1, t0, extra = 0;  // extra: the FFN writer's passes
    bool on;
    SkmTimer(bool o, uint32_t area) : l1((area + 63) & ~63u), t0(get_timestamp_32b()), on(o) {}
    ~SkmTimer() {
        if (!on) {
            return;
        }
        const uint32_t t1 = get_timestamp_32b();
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        w[0] = t0;
        w[1] = t1;
        w[2] = extra;
        noc_async_write(l1, get_noc_addr_from_bank_id<true>(0, SKM_TIMER), 64);
        noc_async_write_barrier();
    }
};
#endif

template <uint32_t CTO>
inline void phase_sk_ep_writer(const uint32_t RT0) {
    const uint32_t out_addr = get_arg_val<uint32_t>(RT0 + 4);
    const uint32_t my_ngu = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t nd[2] = {get_arg_val<uint32_t>(RT0 + 6), get_arg_val<uint32_t>(RT0 + 7)};
    constexpr uint32_t WADDR = 27;

    constexpr uint32_t cb_up = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t EPC = get_compile_time_arg_val(CTO + 9);
    constexpr uint32_t E = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t KT = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t NT_GU = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t NGU_FULL = get_compile_time_arg_val(CTO + 13);
    constexpr uint32_t BLK_GU = get_compile_time_arg_val(CTO + 17);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(CTO + 21);
    constexpr uint32_t PROBE = get_compile_time_arg_val(CTO + 24);
    constexpr uint32_t TPC = get_compile_time_arg_val(CTO + 25);
    constexpr uint32_t SHARD_GU = get_compile_time_arg_val(CTO + 26);
    constexpr uint32_t NPASS_MAX = get_compile_time_arg_val(CTO + 35);
    constexpr uint32_t cb_out = get_compile_time_arg_val(CTO + 36);
    constexpr uint32_t OUT_TILE = get_compile_time_arg_val(CTO + 37);
    constexpr auto x_args = TensorAccessorArgs<CTO + 38>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto down_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto region_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<region_args.next_compile_time_args_offset()>();
    constexpr uint32_t NB_GU = KT / BLK_GU;
    constexpr uint32_t TRID_GU = 1;
    constexpr bool NOREAD = (PROBE & 1) != 0;
    static_assert((PROBE & 8) != 0, "ep_dec_writer.cpp runs with the reader's split-NoC bit set");

    const auto y = TensorAccessor(out_args, out_addr, OUT_TILE);
    DataflowBuffer scr(cb_scr), up(cb_up), out(cb_out);
#ifdef SKM_TIMER
    SkmTimer skm_timer(get_arg_val<uint32_t>(RT0 + 8) != 0, out.get_write_ptr());  // core 0
#endif
    const uint32_t nd_count = (nd[0] == NONE) ? 0 : ((nd[1] == NONE) ? 1 : 2);
    const uint32_t my_tiles = (my_ngu == NONE) ? 0 : ((my_ngu * TPC + TPC <= NT_GU) ? TPC : NT_GU - my_ngu * TPC);

    // the scratch page: counts [E], the chip's expert table [EPC], the region offsets [E], each at a 64-byte aligned
    // offset (a Blackhole DRAM read lands at an L1 address aligned like its source modulo 64: back to back, the region
    // page sat 48 bytes off at EPC = 60, a replicated layer, and the pipe ran on offsets that were not the routing's;
    // hence the alignment). At E = 384, EPC = 48 the offsets are unchanged.
    constexpr uint32_t SCR_TABLE = (E * 4 + 63) & ~63u;
    scr.wait_front(1);
    const uint32_t scr_l1 = (scr.get_read_ptr() + 63) & ~63u;
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + SCR_TABLE);
    uint8_t pl[NPASS_MAX];
    uint32_t n_pass = 0;
    for (uint32_t l = 0; l < EPC; ++l) {
        const uint32_t np = (cnt[table[l]] + 31) / 32;
        for (uint32_t i = 0; i < np && n_pass < NPASS_MAX; ++i) {
            pl[n_pass] = l;
            ++n_pass;
        }
    }
#ifdef SKM_TIMER
    skm_timer.extra = n_pass;
#endif
    if (n_pass == 0) {  // no local expert selected: this chip's partial is zero
        for (uint32_t j = 0; j < nd_count; ++j) {
            for (uint32_t off = 0; off < OUT_TILE; off += MEM_ZEROS_SIZE) {
                noc_async_write(MEM_ZEROS_BASE, y.get_noc_addr(nd[j], off), MEM_ZEROS_SIZE);
            }
        }
        noc_async_write_barrier();
        return;
    }
    if (my_ngu == NONE && nd_count == 0) {
        return;
    }
    static_assert(OUT_TILE % MEM_ZEROS_SIZE == 0, "zero tiles by MEM_ZEROS chunks");

    auto issue_up = [&](uint32_t l) {
        const uint32_t up_l1 = up.get_write_ptr();
        const auto up_w = TensorAccessor(up_args, get_arg_val<uint32_t>(RT0 + WADDR + EPC + l), W_TILE);
        const uint32_t n0 = my_ngu * TPC;
        for (uint32_t b = 0; b < NB_GU; ++b) {
            noc_async_read_set_trid(TRID_GU + b);
            for (uint32_t t = 0; t < BLK_GU && !NOREAD; ++t) {
                const uint32_t page = (b * BLK_GU + t) * NGU_FULL + n0;
                const uint32_t l1 = (b * BLK_GU + t) * TPC * W_TILE;
                uint32_t j = 0;
                while (j < my_tiles) {
                    uint32_t run = my_tiles - j;
                    if (SHARD_GU > 0) {
                        const uint32_t to_edge = SHARD_GU - ((n0 + j) % SHARD_GU);
                        run = (to_edge < run) ? to_edge : run;
                    } else {
                        run = 1;
                    }
                    noc_async_read(up_w.get_noc_addr(page + j), up_l1 + l1 + j * W_TILE, run * W_TILE);
                    j += run;
                }
            }
        }
    };

    if (my_ngu != NONE) {
        up.reserve_back(NB_GU * BLK_GU * TPC);
        issue_up(pl[0]);
    }
    for (uint32_t p = 0; p < n_pass; ++p) {
        if (my_ngu != NONE) {
            for (uint32_t b = 0; b < NB_GU; ++b) {
                noc_async_read_barrier_with_trid(TRID_GU + b);
                up.push_back(BLK_GU * TPC);
            }
            if (p + 1 < n_pass) {
                up.reserve_back(NB_GU * BLK_GU * TPC);  // the compute has consumed every up block of the pass
                issue_up(pl[p + 1]);
            }
        }
        if (nd_count > 0 && p + 1 == n_pass) {
            out.wait_front(nd_count);
            const uint32_t src = out.get_read_ptr();
            for (uint32_t j = 0; j < nd_count; ++j) {
                noc_async_write(src + j * OUT_TILE, y.get_noc_addr(nd[j]), OUT_TILE);
            }
            noc_async_write_barrier();
            out.pop_front(nd_count);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
}
