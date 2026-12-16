// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_shared_writer.cpp's body with its compile-time arguments at
// offset CTO, its program semaphores at the window SEMO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_shared_writer.cpp (CTO = 0, SEMO = 0, RT0 = 0). Converted
// mechanically: no other change to the body but the shared semaphore ids made relative to the window.
#pragma once
// Writer of the router program's shared-expert phase (kernels/sk_shared_reader.cpp has the layout):
// a segment core sends each fp32 gate / up partial into its pair's owner (cb_srecv slot (p * 2 + up) * 4 + s,
// counting SEM_SOWN there); an owner sends each activated tile j into the collector's cb_sact (slot j, counting
// SEM_ACTC there); the collector, once the NI tiles are in, multicasts the activated row to every phase core and
// sets SEM_ACT; every core writes its down columns' tiles (bf16) into the shared partial (tile row 0).
//
// compile_time_args = [cb_sp, cb_sacto, cb_sact, cb_sout, cb_srecv, NI, GXS, NCORES, TensorAccessorArgs(sp)...]
// runtime args      = [role, s, n_gu, gu cols * 4, n_down, down cols * 4, n_pairs, pairs * 2, is_collector,
//                      sp address, owner-row noc y, owner-row noc x * GXS, collector noc x, y, rect x0 y0 x1 y1]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t SEM_SOWN = 2, SEM_ACT = 3, SEM_ACTC = 4;  // relative to the window SEMO (were 8 to 10)

template <uint32_t CTO, uint32_t SEMO>
inline void phase_sk_shared_writer(const uint32_t RT0) {
    constexpr uint32_t cb_sp = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_sacto = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_sact = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_sout = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_srecv = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t NI = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t GXS = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t NCORES = get_compile_time_arg_val(CTO + 7);  // the phase's cores (5 GXS)
    constexpr auto sp_args = TensorAccessorArgs<CTO + 8>();
    constexpr auto dbg_args = TensorAccessorArgs<sp_args.next_compile_time_args_offset()>();
    constexpr uint32_t DBG = get_compile_time_arg_val(dbg_args.next_compile_time_args_offset());
    constexpr uint32_t cb_shdr = get_compile_time_arg_val(dbg_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t SKIP = get_compile_time_arg_val(dbg_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t X_TILE = 2048, F_TILE = 4096;

    const uint32_t role = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t s = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t n_gu = get_arg_val<uint32_t>(RT0 + 2);
    constexpr uint32_t GU = 3;
    const uint32_t n_down = get_arg_val<uint32_t>(RT0 + 7);
    constexpr uint32_t DN = 8;
    const uint32_t n_pairs = get_arg_val<uint32_t>(RT0 + 12);
    constexpr uint32_t PR = 13;
    const uint32_t is_coll = get_arg_val<uint32_t>(RT0 + 15);
    const auto sp = TensorAccessor(sp_args, get_arg_val<uint32_t>(RT0 + 16), X_TILE);
    const uint32_t oy = get_arg_val<uint32_t>(RT0 + 17);
    constexpr uint32_t OX = 18;
    const uint32_t cx = get_arg_val<uint32_t>(RT0 + OX + GXS), cy = get_arg_val<uint32_t>(RT0 + OX + GXS + 1);
    const uint32_t ax0 = get_arg_val<uint32_t>(RT0 + OX + GXS + 2), ay0 = get_arg_val<uint32_t>(RT0 + OX + GXS + 3);
    const uint32_t ax1 = get_arg_val<uint32_t>(RT0 + OX + GXS + 4), ay1 = get_arg_val<uint32_t>(RT0 + OX + GXS + 5);
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMO + id)); };
    const uint32_t dbg_addr = get_arg_val<uint32_t>(RT0 + OX + GXS + 6), dbg_idx = get_arg_val<uint32_t>(RT0 + OX + GXS + 7);
    uint32_t nerr = 0, stage = 0, seen = 0;

#ifdef V41_DNW_SH
    // V41_DNW=sh: on every core
    // but the x hub (the collector), this writer issues the core's gate / up and down weight reads (NoC 1) into the
    // slots the reader reserves (the same addresses: this RISC's view of cb_sw / cb_sdw, untouched before the
    // reader's one push), barriers, then sets SEM_ONE (id 5 of the window, unused off the x hub) for the reader.
    // Before any wait on the compute: the compute's first partial needs the slots pushed. Its words follow SKIP:
    // compile time [XQ, W_TILE, cb_sw, cb_sdw, TensorAccessorArgs(wg, wu, wd)], runtime [wg, wu, wd] after dbg_idx
    if constexpr (V41_DNW_SH == 1) {
        constexpr uint32_t SHC = dbg_args.next_compile_time_args_offset() + 3;
        constexpr uint32_t XQ = get_compile_time_arg_val(SHC + 0);
        constexpr uint32_t W_TILE = get_compile_time_arg_val(SHC + 1);
        constexpr uint32_t cb_sw = get_compile_time_arg_val(SHC + 2);
        constexpr uint32_t cb_sdw = get_compile_time_arg_val(SHC + 3);
        constexpr auto wg_args = TensorAccessorArgs<SHC + 4>();
        constexpr auto wu_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
        constexpr auto wd_args = TensorAccessorArgs<wu_args.next_compile_time_args_offset()>();
        if (!is_coll) {
            constexpr uint32_t SHR = OX + GXS + 8;
            const auto wg = TensorAccessor(wg_args, get_arg_val<uint32_t>(RT0 + SHR), W_TILE);
            const auto wu = TensorAccessor(wu_args, get_arg_val<uint32_t>(RT0 + SHR + 1), W_TILE);
            const auto wd = TensorAccessor(wd_args, get_arg_val<uint32_t>(RT0 + SHR + 2), W_TILE);
            if (role == 0) {
                const uint32_t swp = DataflowBuffer(cb_sw).get_write_ptr();
                for (uint32_t u = 0; u < n_gu; ++u) {
                    const uint32_t c = get_arg_val<uint32_t>(RT0 + GU + u);
                    const uint32_t n = c % NI;
                    const uint64_t src = c < NI ? wg.get_noc_addr(s * XQ * NI + n) : wu.get_noc_addr(s * XQ * NI + n);
                    noc_async_read(src, swp + u * XQ * W_TILE, XQ * W_TILE);
                }
            }
            const uint32_t sdwp = DataflowBuffer(cb_sdw).get_write_ptr();
            for (uint32_t u = 0; u < n_down; ++u) {
                const uint32_t d = get_arg_val<uint32_t>(RT0 + DN + u);
                noc_async_read(wd.get_noc_addr(d), sdwp + u * NI * W_TILE, NI * W_TILE);
            }
            noc_async_read_barrier();
            *sem(5) = 1;
        }
    }
#endif

    if (role == 0) {  // the segment partials to their owners
        DataflowBuffer spb(cb_sp);
        const uint32_t recv = DataflowBuffer(cb_srecv).get_write_ptr();  // the same on every phase core
        for (uint32_t u = 0; u < n_gu; ++u) {
            const uint32_t c = get_arg_val<uint32_t>(RT0 + GU + u);
            const uint32_t j = c % NI, up = c >= NI ? 1 : 0;
            const uint32_t ko = j % GXS, p = j / GXS;
            const uint32_t ox = get_arg_val<uint32_t>(RT0 + OX + ko);
            spb.wait_front(1);
            if (!(SKIP & 4)) {
                noc_async_write(spb.get_read_ptr(), get_noc_addr(ox, oy, recv + ((p * 2 + up) * 4 + s) * F_TILE), F_TILE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(ox, oy, get_semaphore(SEMO + SEM_SOWN)), 1);
            }
            spb.pop_front(1);
        }
        noc_async_atomic_barrier();
    }
    const uint32_t act = DataflowBuffer(cb_sact).get_write_ptr();  // the same on every phase core
    if (n_pairs > 0) {  // the activated tiles to the collector
        DataflowBuffer ao(cb_sacto);
        for (uint32_t p = 0; p < n_pairs; ++p) {
            const uint32_t j = get_arg_val<uint32_t>(RT0 + PR + p);
            ao.wait_front(1);
            if (!(SKIP & 8)) {
                noc_async_write(ao.get_read_ptr(), get_noc_addr(cx, cy, act + j * X_TILE), X_TILE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEMO + SEM_ACTC)), 1);
            }
            ao.pop_front(1);
        }
        noc_async_atomic_barrier();
    }
    // the collector's multicast is the reader's (a multicast over the five rows from this RISC hung)
    (void)is_coll;
    (void)sem;
    (void)seen;
    (void)ax0;
    (void)ay0;
    (void)ax1;
    (void)ay1;
    DataflowBuffer so(cb_sout);
    for (uint32_t u = 0; u < n_down; ++u) {  // the down columns into the shared partial, tile row 0
        const uint32_t d = get_arg_val<uint32_t>(RT0 + DN + u);
        so.wait_front(1);
        noc_async_write(so.get_read_ptr(), sp.get_noc_addr(d), X_TILE);
        noc_async_write_barrier();
        so.pop_front(1);
    }
    if constexpr (DBG) {
        const auto dbgt = TensorAccessor(dbg_args, dbg_addr, 256);
        DataflowBuffer hb(cb_shdr);
        volatile tt_l1_ptr uint32_t* l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hb.get_write_ptr() + 3 * 256 + 128);
        l[0] = 0xE0000000u | stage;
        l[1] = nerr;
        l[2] = seen;
        noc_async_write(hb.get_write_ptr() + 3 * 256 + 128, dbgt.get_noc_addr(dbg_idx) + 128, 64);
        noc_async_write_barrier();
    }
#ifdef SKM_STIMER
    {  // V41_SK_MOE_TIMERS=1: this core's writer end (its down columns
        // written), 64-byte slot NCORES + dbg_idx
        DataflowBuffer hb(cb_shdr);
        const uint32_t l1 = hb.get_write_ptr() + 3 * 256 + 128;
        volatile tt_l1_ptr uint32_t* l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        l[0] = get_timestamp_32b();
        l[1] = 0xB0000000u | dbg_idx;
        noc_async_write(l1, get_noc_addr_from_bank_id<true>(0, SKM_STIMER + 64 * (NCORES + dbg_idx)), 64);
        noc_async_write_barrier();
    }
#endif
}
