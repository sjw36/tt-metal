// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the balanced persistent dense chain (tt/v41/stage_chain.py DenseChain2):
// ``x <- x @ W_l`` for l = 0 .. LAYERS - 1 in one program, with kernels/dense_row_*'s K segments (S a column, unit
// u = j * S + s on core u % GRID_N, segment 0's core owns the column and sums the others' fp32 partials) so every
// core of the grid shares the work, and the row handed from one product to the next WITHOUT core 0:
//
//   layer 0: the row is read from DRAM as kernels/dense_row_reader.cpp does (stripes into core 0, one multicast,
//            the go semaphore);
//   every layer: this core's first two weight blocks are issued before its row is waited on; the units' weights
//            stream as in dense_row_reader.cpp; an owner waits for its partials (cumulative count on sem_recv) and
//            pushes them, R = n_owned_max * (S - 1) pages a layer (the CB is R pages, so its pointer is back at
//            its base every layer and the senders write at fixed slots);
//   then, for each owned column j in order, the output tile from the compute: layers 0 .. LAYERS - 2 multicast it
//            (loopback: this core too) into every core's x CB at slot (l + 1) % 2, page j, and increment every
//            core's sem_x (multicast to the others, a local increment here); the last layer writes it to y.
//   layer l > 0: the row is complete when sem_x reaches NT * l.
//
// A core with no unit returns at once. Multicast on this RISC's NoC (NoC 0).
//
// compile_time_args = [cb_x, cb_w, cb_recv, cb_out, KT, NT, L, BLK, RING, GRID_N, X_SENDERS, X_TILE, W_TILE, S,
//                      R, LAYERS, TensorAccessorArgs(x)..., (w_0)..., (y)...]
// runtime args      = [x_addr, y_addr, is_core0, core0_nx, core0_ny, gx0, gy0, gx1, gy1, sem_xgo, sem_xready, sem_x,
//                      sem_recv, x_sender, x_first, x_count, n_units, n_owned, my_nx, my_ny,
//                      w_addr * LAYERS, (j, s) * n_units, j_owned * n_owned]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_arg_val<uint32_t>(1);
    const uint32_t is_core0 = get_arg_val<uint32_t>(2);
    const uint32_t core0_nx = get_arg_val<uint32_t>(3);
    const uint32_t core0_ny = get_arg_val<uint32_t>(4);
    const uint32_t gx0 = get_arg_val<uint32_t>(5);
    const uint32_t gy0 = get_arg_val<uint32_t>(6);
    const uint32_t gx1 = get_arg_val<uint32_t>(7);
    const uint32_t gy1 = get_arg_val<uint32_t>(8);
    const uint32_t sem_xgo_id = get_arg_val<uint32_t>(9);
    const uint32_t sem_xready_id = get_arg_val<uint32_t>(10);
    const uint32_t sem_x_id = get_arg_val<uint32_t>(11);
    const uint32_t sem_recv_id = get_arg_val<uint32_t>(12);
    const uint32_t x_sender = get_arg_val<uint32_t>(13);
    const uint32_t x_first = get_arg_val<uint32_t>(14);
    const uint32_t x_count = get_arg_val<uint32_t>(15);
    const uint32_t n_units = get_arg_val<uint32_t>(16);
    const uint32_t n_owned = get_arg_val<uint32_t>(17);
    const uint32_t my_nx = get_arg_val<uint32_t>(18);
    const uint32_t my_ny = get_arg_val<uint32_t>(19);
    constexpr uint32_t WADDR = 20;

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t KT = get_compile_time_arg_val(4);
    constexpr uint32_t NT = get_compile_time_arg_val(5);
    constexpr uint32_t L = get_compile_time_arg_val(6);
    constexpr uint32_t BLK = get_compile_time_arg_val(7);
    constexpr uint32_t RING = get_compile_time_arg_val(8);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(9);
    constexpr uint32_t X_SENDERS = get_compile_time_arg_val(10);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(11);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(12);
    constexpr uint32_t S = get_compile_time_arg_val(13);
    constexpr uint32_t R = get_compile_time_arg_val(14);
    constexpr uint32_t LAYERS = get_compile_time_arg_val(15);
    constexpr auto x_args = TensorAccessorArgs<16>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    static_assert(L % BLK == 0 && KT % L == 0, "the blocks must tile the segment, the segments K");
    static_assert(RING >= 3, "two blocks in flight beside the one the compute reads");
    constexpr uint32_t NB = L / BLK;
    constexpr uint32_t XT = KT;
    constexpr uint32_t UNITS = WADDR + LAYERS;

    if (n_units == 0) {
        return;
    }
    const uint32_t OWNED = UNITS + 2 * n_units;
    const auto x = TensorAccessor(x_args, x_addr, X_TILE);
    const auto y = TensorAccessor(y_args, y_addr, X_TILE);
    DataflowBuffer xb(cb_x), wb(cb_w), recv(cb_recv), out(cb_out);
    volatile tt_l1_ptr uint32_t* sem_xgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xgo_id));
    volatile tt_l1_ptr uint32_t* sem_xready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xready_id));
    volatile tt_l1_ptr uint32_t* sem_x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_x_id));
    volatile tt_l1_ptr uint32_t* sem_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_recv_id));
    const uint64_t core0_xready = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_xready_id));
    const uint64_t sem_x_mcast = get_noc_multicast_addr(gx0, gy0, gx1, gy1, get_semaphore(sem_x_id));
    const uint64_t sem_x_self = get_noc_addr(my_nx, my_ny, get_semaphore(sem_x_id));
    const uint32_t w_l1 = wb.get_write_ptr();
    const uint32_t x_base = xb.get_write_ptr();

    uint32_t gb = 0, gd = 0;  // blocks issued, blocks pushed (over every layer and unit)
    for (uint32_t l = 0; l < LAYERS; ++l) {
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(WADDR + l), W_TILE);
        auto issue = [&](uint32_t u, uint32_t b) {
            const uint32_t slot = gb % RING;
            noc_async_read_set_trid(1 + (gb & 1));
            const uint32_t j = get_arg_val<uint32_t>(UNITS + 2 * u), s = get_arg_val<uint32_t>(UNITS + 2 * u + 1);
            const uint32_t k0 = s * L + b * BLK;
            for (uint32_t t = 0; t < BLK; ++t) {
                noc_async_read(w.get_noc_addr((k0 + t) * NT + j), w_l1 + (slot * BLK + t) * W_TILE, W_TILE);
            }
            ++gb;
        };
        wb.reserve_back(2 * BLK);
        issue(0, 0);
        if (NB > 1) {
            issue(0, 1);
        }
        xb.reserve_back(XT);
        if (l == 0) {
            const uint32_t x_l1 = xb.get_write_ptr();
            const uint64_t core0_x = get_noc_addr(core0_nx, core0_ny, x_l1);
            if (x_sender) {
                noc_async_read_set_trid(3);
                for (uint32_t t = x_first; t < x_first + x_count; ++t) {
                    noc_async_read(x.get_noc_addr(t), x_l1 + t * X_TILE, X_TILE);
                }
                noc_async_read_barrier_with_trid(3);
                noc_async_write(x_l1 + x_first * X_TILE, core0_x + x_first * X_TILE, x_count * X_TILE);
                noc_async_write_barrier();
                noc_semaphore_inc(core0_xready, 1);
            }
            if (is_core0) {
                noc_semaphore_wait_min(sem_xready, X_SENDERS);
                noc_async_write_multicast(
                    x_l1, get_noc_multicast_addr(gx0, gy0, gx1, gy1, x_l1), XT * X_TILE, GRID_N - 1);
                noc_async_write_barrier();
                *sem_xgo = 1;
                noc_semaphore_set_multicast(
                    get_semaphore(sem_xgo_id),
                    get_noc_multicast_addr(gx0, gy0, gx1, gy1, get_semaphore(sem_xgo_id)),
                    GRID_N - 1);
            }
            noc_semaphore_wait_min(sem_xgo, 1);
        } else {
            noc_semaphore_wait_min(sem_x, NT * l);  // every tile of the previous product has landed here
        }
        xb.push_back(XT);
        for (uint32_t u = 0; u < n_units; ++u) {
            if (u > 0) {
                wb.reserve_back(2 * BLK);
                issue(u, 0);
                if (NB > 1) {
                    issue(u, 1);
                }
            }
            for (uint32_t b = 0; b < NB; ++b) {
                noc_async_read_barrier_with_trid(1 + (gd & 1));
                ++gd;
                wb.push_back(BLK);
                if (b + 2 < NB) {
                    wb.reserve_back(2 * BLK);
                    issue(u, b + 2);
                }
            }
        }
        if (S > 1 && n_owned > 0) {
            recv.reserve_back(R);
            noc_semaphore_wait_min(sem_recv, n_owned * (S - 1) * (l + 1));
            recv.push_back(R);
        }
        // the owned output tiles: the next row everywhere, or y
        const uint32_t slot = x_base + ((l + 1) & 1) * XT * X_TILE;
        for (uint32_t o = 0; o < n_owned; ++o) {
            const uint32_t j = get_arg_val<uint32_t>(OWNED + o);
            out.wait_front(1);
            if (l + 1 < LAYERS) {
                noc_async_write_multicast_loopback_src(
                    out.get_read_ptr(),
                    get_noc_multicast_addr(gx0, gy0, gx1, gy1, slot + j * X_TILE),
                    X_TILE,
                    GRID_N);
                noc_async_write_barrier();
                noc_semaphore_inc_multicast(sem_x_mcast, 1, GRID_N - 1);
                noc_semaphore_inc(sem_x_self, 1);
            } else {
                noc_async_write(out.get_read_ptr(), y.get_noc_addr(j), X_TILE);
                noc_async_write_barrier();
            }
            out.pop_front(1);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
