// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the weight-overlap probe (tt/v41/stage_chain.py OverlapChain): kernels/
// sk_chain_reader.cpp (column-sharded weights, core 0's hand-off) with two changes that let a product's weights be
// read while the compute runs a phase that reads no weights:
//
//   * per layer, PRE of this core's weight blocks are issued and pushed BEFORE the row is waited on, so they are
//     read while the compute runs its phase and the previous hand-off (PRE = a product's blocks: all of it ahead;
//     PRE = 0: nothing ahead), the rest after;
//   * a scratch tile is pushed once at the start for the compute's phase (kernels/sk_ovl_compute.cpp), which
//     multiplies it PHASE_R times before each product: a stand-in for the step's phases that read no weights.
//
// NOREAD = 1 issues no weight reads (the blocks are pushed as they lie in L1): the phase's time alone.
// Deadlock-free for RING >= PRE + 2: the compute finishes layer l - 1 from blocks already pushed, so the reader's
// reserves before the row always clear.
//
// compile_time_args = [cb_x, cb_w, cb_s, KT, NT, BLK, RING, GRID_N, X_SENDERS, X_TILE, W_TILE, LAYERS, NOREAD, PRE,
//                      TensorAccessorArgs(x)..., TensorAccessorArgs(w_0)...]
// runtime args      = [x_addr, is_core0, core0_nx, core0_ny, gx0, gy0, gx1, gy1, sem_xgo, sem_xready, sem_cnt,
//                      x_sender, x_first, x_count, n_units, w_addr * LAYERS, j * n_units]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t is_core0 = get_arg_val<uint32_t>(1);
    const uint32_t core0_nx = get_arg_val<uint32_t>(2);
    const uint32_t core0_ny = get_arg_val<uint32_t>(3);
    const uint32_t gx0 = get_arg_val<uint32_t>(4);
    const uint32_t gy0 = get_arg_val<uint32_t>(5);
    const uint32_t gx1 = get_arg_val<uint32_t>(6);
    const uint32_t gy1 = get_arg_val<uint32_t>(7);
    const uint32_t sem_xgo_id = get_arg_val<uint32_t>(8);
    const uint32_t sem_xready_id = get_arg_val<uint32_t>(9);
    const uint32_t sem_cnt_id = get_arg_val<uint32_t>(10);
    const uint32_t x_sender = get_arg_val<uint32_t>(11);
    const uint32_t x_first = get_arg_val<uint32_t>(12);
    const uint32_t x_count = get_arg_val<uint32_t>(13);
    const uint32_t n_units = get_arg_val<uint32_t>(14);
    constexpr uint32_t WADDR = 15;

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_s = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t BLK = get_compile_time_arg_val(5);
    constexpr uint32_t RING = get_compile_time_arg_val(6);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(7);
    constexpr uint32_t X_SENDERS = get_compile_time_arg_val(8);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(9);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(10);
    constexpr uint32_t LAYERS = get_compile_time_arg_val(11);
    constexpr uint32_t NOREAD = get_compile_time_arg_val(12);
    constexpr uint32_t PRE = get_compile_time_arg_val(13);  // blocks issued before the row (RING >= PRE + 2)
    constexpr auto x_args = TensorAccessorArgs<14>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    static_assert(KT % BLK == 0, "the blocks must tile K");
    static_assert(RING >= 3 && RING >= PRE + 2, "the blocks read ahead of the row, and two in flight, fit the ring");
    constexpr uint32_t NB = KT / BLK;
    constexpr uint32_t XT = KT;
    constexpr uint32_t UNITS = WADDR + LAYERS;

    if (n_units == 0) {
        return;
    }
    const auto x = TensorAccessor(x_args, x_addr, X_TILE);
    DataflowBuffer xb(cb_x), wb(cb_w), sb(cb_s);
    volatile tt_l1_ptr uint32_t* sem_xgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xgo_id));
    volatile tt_l1_ptr uint32_t* sem_xready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xready_id));
    volatile tt_l1_ptr uint32_t* sem_cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_cnt_id));
    const uint64_t core0_xready = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_xready_id));
    const uint32_t w_l1 = wb.get_write_ptr();
    sb.reserve_back(1);
    sb.push_back(1);  // the phase's scratch tile: whatever lies in L1

    uint32_t gb = 0;  // blocks issued (over every layer and unit)
    for (uint32_t l = 0; l < LAYERS; ++l) {
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(WADDR + l), W_TILE);
        // the row's hand-off (sk_chain_reader.cpp's), run after PRE of this core's blocks of the layer have been issued
        auto hand_off = [&]() {
            xb.reserve_back(XT);
            const uint32_t x_l1 = xb.get_write_ptr();
            if (l == 0) {
                const uint64_t core0_x = get_noc_addr(core0_nx, core0_ny, x_l1);
                if (x_sender) {
                    for (uint32_t t = x_first; t < x_first + x_count; ++t) {
                        noc_async_read(x.get_noc_addr(t), x_l1 + t * X_TILE, X_TILE);
                    }
                    noc_async_read_barrier();
                    noc_async_write(x_l1 + x_first * X_TILE, core0_x + x_first * X_TILE, x_count * X_TILE);
                    noc_async_write_barrier();
                    noc_semaphore_inc(core0_xready, 1);
                }
                if (is_core0) {
                    noc_semaphore_wait_min(sem_xready, X_SENDERS);
                }
            } else if (is_core0) {
                noc_semaphore_wait_min(sem_cnt, NT * l);
            }
            if (is_core0) {
                noc_async_write_multicast(x_l1, get_noc_multicast_addr(gx0, gy0, gx1, gy1, x_l1), XT * X_TILE, GRID_N - 1);
                noc_async_write_barrier();
                *sem_xgo = l + 1;
                noc_semaphore_set_multicast(
                    get_semaphore(sem_xgo_id),
                    get_noc_multicast_addr(gx0, gy0, gx1, gy1, get_semaphore(sem_xgo_id)),
                    GRID_N - 1);
            }
            noc_semaphore_wait_min(sem_xgo, l + 1);
            xb.push_back(XT);
        };
        // this core's share of the layer's weights: PRE blocks before the row is waited on (they are read while
        // the compute runs its phase and the previous hand-off), the rest after; two blocks in flight by
        // transaction id, a block pushed once its read has landed
        bool pending = false, handed = false;
        uint32_t k = 0;
        auto flush = [&]() {
            if (pending) {
                noc_async_read_barrier_with_trid(1 + ((gb - 1) & 1));
                wb.push_back(BLK);
                pending = false;
            }
        };
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t n = get_arg_val<uint32_t>(UNITS + u);
            for (uint32_t b = 0; b < NB; ++b, ++k) {
                if (k == PRE) {
                    flush();
                    noc_async_read_set_trid(0);
                    hand_off();
                    handed = true;
                }
                wb.reserve_back(pending ? 2 * BLK : BLK);
                const uint32_t slot = gb % RING;
                noc_async_read_set_trid(1 + (gb & 1));
                if constexpr (!NOREAD) {
                    noc_async_read(w.get_noc_addr(b * BLK * NT + n), w_l1 + slot * BLK * W_TILE, BLK * W_TILE);
                }
                if (pending) {
                    noc_async_read_barrier_with_trid(1 + ((gb - 1) & 1));
                    wb.push_back(BLK);
                }
                pending = true;
                ++gb;
            }
        }
        flush();
        noc_async_read_set_trid(0);
        if (!handed) {
            hand_off();
        }
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
