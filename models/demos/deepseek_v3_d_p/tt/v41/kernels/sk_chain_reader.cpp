// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the persistent dense chain (tt/v41/stage_chain.py DenseChain; the chain
// probe): ``x <- x @ W_l`` for l = 0 .. LAYERS - 1 in ONE program, the decode tile's row block kept in L1 from one
// product to the next. Each product is kernels/dense_row_*'s one-row dense projection with one K segment a column
// (S = 1, B = 1, a square bfp8 weight [D, D]): column j on core j % GRID_N.
//
//   layer 0: the row is read from DRAM exactly as kernels/dense_row_reader.cpp does (X_SENDERS stripes into core 0,
//            one multicast from core 0, the go semaphore set to 1 on every core);
//   layer l > 0: the row is the previous product's output. Every owner's writer (kernels/sk_chain_writer.cpp) has
//            written its output tile into core 0's row buffer for layer l and incremented core 0's count
//            semaphore; core 0's reader waits for NT * l of them, multicasts the row to the grid and sets the go
//            semaphore to l + 1. The row buffer is the x CB, two row blocks deep: layer l's row is in slot l % 2.
//   every layer: the first two weight blocks of the layer's first unit are read BEFORE the row is waited on, so
//            the DRAM is busy across the hand-off; then the units' weights stream as in dense_row_reader.cpp.
//
// A core that owns no column returns at once (core 0 always owns column 0). Multicast on this RISC's NoC (NoC 0).
//
// compile_time_args = [cb_x, cb_w, KT, NT, BLK, RING, GRID_N, X_SENDERS, X_TILE, W_TILE, LAYERS, COL_CONTIG,
//                      TensorAccessorArgs(x)..., TensorAccessorArgs(w_0)...]
// COL_CONTIG: the weights in decode_dense.column_memory_config, a column's K tiles one contiguous shard,
// so a block of BLK tiles is one read (kernels/dense_row_reader.cpp's COL_CONTIG); the arithmetic is unchanged.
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
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t BLK = get_compile_time_arg_val(4);
    constexpr uint32_t RING = get_compile_time_arg_val(5);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(6);
    constexpr uint32_t X_SENDERS = get_compile_time_arg_val(7);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(8);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(9);
    constexpr uint32_t LAYERS = get_compile_time_arg_val(10);
    constexpr uint32_t COL_CONTIG = get_compile_time_arg_val(11);  // 1: the weights column-sharded (DecodeDense's)
    constexpr auto x_args = TensorAccessorArgs<12>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    static_assert(KT % BLK == 0, "the blocks must tile K");
    static_assert(RING >= 3, "two blocks in flight beside the one the compute reads");
    constexpr uint32_t NB = KT / BLK;
    constexpr uint32_t XT = KT;
    constexpr uint32_t UNITS = WADDR + LAYERS;

    if (n_units == 0) {
        return;
    }
    const auto x = TensorAccessor(x_args, x_addr, X_TILE);
    DataflowBuffer xb(cb_x), wb(cb_w);
    volatile tt_l1_ptr uint32_t* sem_xgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xgo_id));
    volatile tt_l1_ptr uint32_t* sem_xready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xready_id));
    volatile tt_l1_ptr uint32_t* sem_cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_cnt_id));
    const uint64_t core0_xready = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_xready_id));
    const uint32_t w_l1 = wb.get_write_ptr();

    uint32_t gb = 0, gd = 0;  // blocks issued, blocks pushed (over every layer and unit)
    for (uint32_t l = 0; l < LAYERS; ++l) {
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(WADDR + l), W_TILE);
        auto issue = [&](uint32_t u, uint32_t b) {
            const uint32_t slot = gb % RING;
            noc_async_read_set_trid(1 + (gb & 1));
            const uint32_t n = get_arg_val<uint32_t>(UNITS + u), k0 = b * BLK;
            if constexpr (COL_CONTIG) {
                // a column's K tiles are one contiguous shard in one bank: a block is one request
                noc_async_read(w.get_noc_addr(k0 * NT + n), w_l1 + slot * BLK * W_TILE, BLK * W_TILE);
            } else {
                for (uint32_t t = 0; t < BLK; ++t) {
                    noc_async_read(w.get_noc_addr((k0 + t) * NT + n), w_l1 + (slot * BLK + t) * W_TILE, W_TILE);
                }
            }
            ++gb;
        };
        // the layer's first weight blocks before its row: the DRAM is busy across the hand-off
        wb.reserve_back(2 * BLK);
        issue(0, 0);
        if (NB > 1) {
            issue(0, 1);
        }
        // the row of layer l into slot l % 2 of every core's x CB
        xb.reserve_back(XT);
        const uint32_t x_l1 = xb.get_write_ptr();
        if (l == 0) {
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
            }
        } else if (is_core0) {
            noc_semaphore_wait_min(sem_cnt, NT * l);  // every owner's tile of the previous product is here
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
        // the units' weights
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
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
