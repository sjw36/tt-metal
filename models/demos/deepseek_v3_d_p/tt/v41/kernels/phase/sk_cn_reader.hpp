// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_cn_reader.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework); the standalone
// kernel is the wrapper kernels/sk_cn_reader.cpp (CTO = 0, RT0 = 0). Converted mechanically: no other
// change to the body but the hub reader's connection index word and two end-of-phase CB pops.
#pragma once
// The mHC site's collapse and the sublayer's RMS norm in the split's program (its second
// part; tt/v41/sk_mhc.py SkSplit with norm): the collapse cores' reader. Collapse core j owns column tiles
// [col0, col0 + NU) of every stream.
//
// 1. the ones column E (E[c, 0] = 1, a DRAM constant): the row sum of a tile is its product with E;
// 2. the core's NU column tiles of each of the N streams (unit-major: tile b * N + i), the gamma tiles;
// 3. the N coefficient tiles of the collapse (tile i: every column = pre_prev[:, i], as mhc_mix_reader.cpp builds
//    them): collapse core i < N builds tile i from pre_prev's tile and writes it to every collapse core's slot i
//    (sem_k), so a core stores one tile's words, not N (5,000 scalar stores cost ~36 us);
// 4. the head core (j = 0): the NCORES partial row sums the collapse cores' writers put in its cb_np2 (sem_p);
// 5. the hub's TP-summed projection tile (written by the hub into cb_nr, then sem_c): its column SCOL (the norm's
//    sum of squares over the full width) broadcast along each row into cb_nc.
//
// compile_time_args = [cb_in, cb_coef, cb_e, cb_g, cb_np2, cb_nr, cb_nc, CT, N, NU, NCORES, SCOL,
//                      TensorAccessorArgs(x), TensorAccessorArgs(pre), TensorAccessorArgs(gamma), TensorAccessorArgs(E)]
// runtime args      = [x_addr, pre_addr, gamma_addr, col0, is_head, sem_p_id, sem_c_id, e_addr, my_index, sem_k_id,
//                      NCORES x (noc x, noc y)]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "seg_conn.hpp"  // the segment gate
#include "phase/skz.hpp"  // SKZ(name) a device-profiler zone under -DSKZ_ZONES, else nothing

template <uint32_t CTO>
inline void phase_sk_cn_reader(const uint32_t RT0, SegConns* sc = nullptr) {
    const uint32_t x_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t pre_addr = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t col0 = get_arg_val<uint32_t>(RT0 + 3);
    const bool is_head = get_arg_val<uint32_t>(RT0 + 4) != 0;
    const uint32_t sem_p_id = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t sem_c_id = get_arg_val<uint32_t>(RT0 + 6);
    const uint32_t e_addr = get_arg_val<uint32_t>(RT0 + 7);
    const uint32_t me = get_arg_val<uint32_t>(RT0 + 8);
    const uint32_t sem_k_id = get_arg_val<uint32_t>(RT0 + 9);

    constexpr uint32_t cb_in = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_e = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_g = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_np2 = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_nr = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_nc = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t CT = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t N = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t NU = get_compile_time_arg_val(CTO + 9);
    constexpr uint32_t NCORES = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t SCOL = get_compile_time_arg_val(CTO + 11);
    constexpr auto x_args = TensorAccessorArgs<CTO + 12>();
    constexpr auto pre_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto e_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    // V41_SK_MHC=...,qdq: the QDQ's reduce scaler (1.0 in each face's first row), sk_out_reader.cpp's
    constexpr uint32_t QDQ = get_compile_time_arg_val(e_args.next_compile_time_args_offset());
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(e_args.next_compile_time_args_offset() + 1);
    if constexpr (QDQ) {
        DataflowBuffer scal(cb_scaler);
        scal.reserve_back(1);
        volatile tt_l1_ptr uint32_t* sw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scal.get_write_ptr());
        for (uint32_t w = 0; w < 2048 / 4; ++w) {
            sw[w] = (w % 128) < 8 ? 0x3F803F80u : 0u;
        }
        scal.push_back(1);
    }
    constexpr uint32_t F_TILE = 4096;
    constexpr uint32_t ONE = 0x3F800000u;

    const auto s_x = TensorAccessor(x_args, x_addr, F_TILE);
    const auto s_pre = TensorAccessor(pre_args, pre_addr, F_TILE);
    const auto s_g = TensorAccessor(g_args, gamma_addr, F_TILE);
    const auto s_e = TensorAccessor(e_args, e_addr, F_TILE);

    // element (r, c) of an fp32 tile: four 16 x 16 faces, row-major within a face
    auto at = [](uint32_t r, uint32_t c) { return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + (c % 16); };

    if (sc != nullptr) {
        sc->gate();  // the previous phase's outputs are written and every core has reset (x, the streams)
    }
    // 2. the streams' tiles and gamma, issued first
    DataflowBuffer in(cb_in), gb(cb_g), cf(cb_coef);
    in.reserve_back(NU * N);
    const uint32_t in_base = in.get_write_ptr();
    for (uint32_t b = 0; b < NU; ++b) {
        for (uint32_t i = 0; i < N; ++i) {
            noc_async_read(s_x.get_noc_addr(i * CT + col0 + b), in_base + (b * N + i) * F_TILE, F_TILE);
        }
    }
    gb.reserve_back(NU);
    const uint32_t g_base = gb.get_write_ptr();
    for (uint32_t b = 0; b < NU; ++b) {
        noc_async_read(s_g.get_noc_addr(col0 + b), g_base + b * F_TILE, F_TILE);
    }
    // pre_prev's tile into the coefficient CB's slot N (scratch; the CB holds more than N + 1 tiles)
    cf.reserve_back(N);
    const uint32_t cf_base = cf.get_write_ptr();
    if (me < N) {
        noc_async_read(s_pre.get_noc_addr(0), cf_base + N * F_TILE, F_TILE);
    }

    // 1. E
    { SKZ("SKZ-CR-E");
        DataflowBuffer eb(cb_e);
        eb.reserve_back(1);
        noc_async_read(s_e.get_noc_addr(0), eb.get_write_ptr(), F_TILE);
        noc_async_read_barrier();
        eb.push_back(1);
    }

    { SKZ("SKZ-CR-RDW"); noc_async_read_barrier(); }
    in.push_back(NU * N);
    gb.push_back(NU);

    // 3. the coefficients: this core's tile (if any) to every collapse core, then all N awaited
    if (me < N) { SKZ("SKZ-CR-COEF");
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cf_base + N * F_TILE);
        volatile tt_l1_ptr uint32_t* k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cf_base + me * F_TILE);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t v = p[at(r, me)];
            volatile tt_l1_ptr uint32_t* row0 = k + ((r / 16) * 2) * 256 + (r % 16) * 16;
            volatile tt_l1_ptr uint32_t* row1 = row0 + 256;
            for (uint32_t c = 0; c < 16; ++c) {
                row0[c] = v;
                row1[c] = v;
            }
        }
        const uint32_t src = cf_base + me * F_TILE;
        for (uint32_t i = 0; i < NCORES; ++i) {
            const uint32_t nx = get_arg_val<uint32_t>(RT0 + 10 + 2 * i), ny = get_arg_val<uint32_t>(RT0 + 11 + 2 * i);
            noc_async_write(src, get_noc_addr(nx, ny, src), F_TILE);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < NCORES; ++i) {
            const uint32_t nx = get_arg_val<uint32_t>(RT0 + 10 + 2 * i), ny = get_arg_val<uint32_t>(RT0 + 11 + 2 * i);
            noc_semaphore_inc(get_noc_addr(nx, ny, sem_k_id), 1);  // a global semaphore's address
        }
    }
    { SKZ("SKZ-CR-KWAIT");
        volatile tt_l1_ptr uint32_t* sem_k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_k_id);
        noc_semaphore_wait_min(sem_k, N);
        *sem_k = 0;  // the counter's waiter resets it
        cf.push_back(N);
    }

    // 4. the head: every collapse core's partial row sums
    if (is_head) {
        DataflowBuffer pb(cb_np2); SKZ("SKZ-CR-PWAIT");
        pb.reserve_back(NCORES);
        volatile tt_l1_ptr uint32_t* sem_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p_id);
        noc_semaphore_wait_min(sem_p, NCORES);
        *sem_p = 0;
        pb.push_back(NCORES);
    }

#ifdef SKSZ_STAT2
    // form A: the head, the TP group's second-round tiles (written into its cb_consts slots by the hubs, sem_t counted)
    if (is_head) {
        SKZ("SKZ-CR-TWAIT");
        DataflowBuffer ts(SKSZ_CB_TS);
        ts.reserve_back(SKSZ_TP);
        volatile tt_l1_ptr uint32_t* sem_t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SKSZ_SEM_T);
        noc_semaphore_wait_min(sem_t, SKSZ_TP);
        *sem_t = 0;
        ts.push_back(SKSZ_TP);
    }
#endif
    // 5. the full width's sum of squares, from the hub
    {
        DataflowBuffer rb(cb_nr), cb(cb_nc); SKZ("SKZ-CR-NC");
        volatile tt_l1_ptr uint32_t* sem_c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_c_id);
        { SKZ("SKZ-CR-CWAIT"); noc_semaphore_wait_min(sem_c, 1); }
        *sem_c = 0;
        cb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb.get_write_ptr());
        volatile tt_l1_ptr uint32_t* k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
        for (uint32_t row = 0; row < 32; ++row) {
            const uint32_t v = r[at(row, SCOL)];
            for (uint32_t c = 0; c < 32; ++c) {
                k[at(row, c)] = v;
            }
        }
        cb.push_back(1);
    }
}
