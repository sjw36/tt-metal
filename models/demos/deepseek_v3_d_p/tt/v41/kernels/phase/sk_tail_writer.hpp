// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_tail_writer.cpp's body with its compile-time arguments at
// offset CTO, its program semaphores at the window SEMO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_tail_writer.cpp (CTO = 0, SEMO = 0, RT0 = 0). Converted
// mechanically: no other change to the body.
#pragma once
// SKX_CH / SKX_NCH / SKX_FOFF, when
// defined, trim the reduce-scatter's exchange to part of each bf16 tile: SKX_NCH chunks of SKX_CH bytes at tile
// offsets c * SKX_FOFF (faces 0-1 rows 0-15: one chunk of 1,024; rows 0-3: two of 128 at 0 and 512), packed
// SKX_NCH * SKX_CH bytes a tile in the send and receive areas; the final owners zero the rest of a received slot
// while the exchange runs. Undefined: the code as it was.
// Writer of the decode MoE's tail as one program a chip (tt/v41/sk_moe.py SkMoeTail; kernels/sk_tail_reader.cpp has
// the dataflow). A worker's partial tiles: into its own cb_sum (slot jj * TP + my_pos) if they are this chip's
// columns, else into the hub's send area (cb_info's first word, once the hub's GO = 1). A final owner then writes
// its summed tiles to the output.
//
// compile_time_args = [cb_out, cb_sum, cb_y, cb_info, TPC, NF, TP, X_TILE, TensorAccessorArgs(y)...]
// runtime args      = [y address, hub_nx, hub_ny, j0, my_pos, is_worker]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "sk_gsem.hpp"

constexpr uint32_t TAIL_SEM_GO = 0, TAIL_SEM_PARTS = 1, SEM_OWN = 2;

#ifdef SKM_TIMER
// V41_SK_MOE_TIMERS=1: this core's wall clock at the kernel's start and at its end (any
// return), two words into a DRAM page (bank 0, SKM_TIMER) a program; the L1 source is a free CB area at the end
struct SkmTimer {
    uint32_t l1, t0;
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
        noc_async_write(l1, get_noc_addr_from_bank_id<true>(0, SKM_TIMER), 64);
        noc_async_write_barrier();
    }
};
#endif

template <uint32_t CTO, uint32_t SEMO>
inline void phase_sk_tail_writer(const uint32_t RT0) {
    const uint32_t y_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t hub_nx = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t hub_ny = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t j0 = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t my_pos = get_arg_val<uint32_t>(RT0 + 4);
    const uint32_t is_worker = get_arg_val<uint32_t>(RT0 + 5);
    constexpr uint32_t cb_out = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_y = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_info = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t TPC = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t NF = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t TP = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(CTO + 7);
    constexpr auto y_args = TensorAccessorArgs<CTO + 8>();
    constexpr uint32_t PW = y_args.next_compile_time_args_offset();  // hc_post's new streams
    constexpr uint32_t POST = get_compile_time_arg_val(PW);
    constexpr uint32_t cb_new = get_compile_time_arg_val(PW + 1);
    constexpr uint32_t F_TILE = get_compile_time_arg_val(PW + 2);
    constexpr auto new_args = TensorAccessorArgs<PW + 3>();
    // the global semaphores' addresses: GO (a flag of the hub's reader, epoch-stamped), OWN, PARTS (counters),
    // and this writer's epoch word
    constexpr uint32_t GW = new_args.next_compile_time_args_offset();
    constexpr uint32_t G_GO = get_compile_time_arg_val(GW), G_OWN = get_compile_time_arg_val(GW + 1), G_PARTS = get_compile_time_arg_val(GW + 2);
    const uint32_t gE = gsem_epoch(get_compile_time_arg_val(GW + 3));  // every writer bumps, before the workers' return
    if (!is_worker) {
        return;
    }
    const auto y = TensorAccessor(y_args, y_addr, X_TILE);
    DataflowBuffer out(cb_out), sum(cb_sum), yb(cb_y), info(cb_info);
#ifdef SKM_TIMER
    SkmTimer skm_timer(get_arg_val<uint32_t>(RT0 + 7) != 0, out.get_write_ptr());  // the first final owner
#endif
    const uint32_t c = j0 / NF;  // every column tile of this worker is chip c's
    const bool fin = c == my_pos;
    for (uint32_t jj = 0; jj < TPC; ++jj) {
        out.wait_front(1);
        if (fin) {
            noc_async_write(out.get_read_ptr(), get_noc_addr(sum.get_write_ptr() + (jj * TP + my_pos) * X_TILE), X_TILE);
        } else {
            gsem_wait_flag(gsem_ptr(G_GO), gsem_flag_value(gE, 1));
            const uint32_t send = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());
            const uint32_t idx = c < my_pos ? c : c - 1;
#ifdef SKX_CH
            for (uint32_t xc = 0; xc < SKX_NCH; ++xc) {
                noc_async_write(out.get_read_ptr() + xc * SKX_FOFF, get_noc_addr(hub_nx, hub_ny, send + (idx * NF + (j0 + jj) % NF) * (SKX_CH * SKX_NCH) + xc * SKX_CH), SKX_CH);
            }
#else
            noc_async_write(out.get_read_ptr(), get_noc_addr(hub_nx, hub_ny, send + (idx * NF + (j0 + jj) % NF) * X_TILE), X_TILE);
#endif
        }
        noc_async_write_barrier();
        out.pop_front(1);
    }
    if (fin) {
        noc_semaphore_inc(get_noc_addr(G_OWN), TPC);
        for (uint32_t jj = 0; jj < TPC; ++jj) {
            yb.wait_front(1);
#ifndef V41_L1R_DEADW_Y  // V41_L1R_DEADW with the post epilogue: y unread
            noc_async_write(yb.get_read_ptr(), y.get_noc_addr((j0 + jj) % NF), X_TILE);
            noc_async_write_barrier();
#else
            (void)y;
#endif
            yb.pop_front(1);
        }
        if constexpr (POST) {  // stream j's tile of column c at page j * NF + c, unit-major as computed
            const auto st = TensorAccessor(new_args, get_arg_val<uint32_t>(RT0 + 6), F_TILE);
            DataflowBuffer nw(cb_new);
            nw.wait_front(4 * TPC);
            for (uint32_t jj = 0; jj < TPC; ++jj) {
                for (uint32_t j = 0; j < 4; ++j) {
                    noc_async_write(nw.get_read_ptr() + (jj * 4 + j) * F_TILE, st.get_noc_addr(j * NF + (j0 + jj) % NF), F_TILE);
                }
            }
            noc_async_write_barrier();
            nw.pop_front(4 * TPC);
        }
    } else {
        noc_semaphore_inc(get_noc_addr(hub_nx, hub_ny, G_PARTS), TPC);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
