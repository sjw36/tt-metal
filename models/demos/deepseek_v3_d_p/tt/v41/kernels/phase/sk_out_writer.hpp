// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_out_writer.cpp's body with its compile-time arguments at
// offset CTO, its program semaphores at the window SEMO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_out_writer.cpp (CTO = 0, SEMO = 0, RT0 = 0). Converted
// mechanically: no other change to the body.
#pragma once
// SKX_CH / SKX_NCH / SKX_FOFF, when
// defined, trim the reduce-scatter's exchange to part of each bf16 tile: SKX_NCH chunks of SKX_CH bytes at tile
// offsets c * SKX_FOFF (faces 0-1 rows 0-15: one chunk of 1,024; rows 0-3: two of 128 at 0 and 512), packed
// SKX_NCH * SKX_CH bytes a tile in the send and receive areas; the final owners zero the rest of a received slot
// while the exchange runs. Undefined: the code as it was.
// Writer of the attention's output chain (tt/v41/sk_attn.py SkOut; kernels/sk_out_reader.cpp has the dataflow).
// wo_a owner (g, n): its QDQ'd tile into the chip hub's cb_xb page g * NA + n, then QR + 1 on the hub. Every core: each
// wo_b column j's partial (bf16) to its destination chip c = j / NF: c = my_pos into this core's own cb_sum page
// my_pos (then its own PARTS + 1), otherwise into the hub's send area at slice (c < my_pos ? c : c - 1), page
// j % NF (the address from cb_info, multicast at GO = 2), then PARTS + 1 on the hub. A final owner: its sum to the
// output's page fin.
//
// compile_time_args = [cb_a8, cb_bo, cb_y, cb_xb, cb_sum, cb_info, X_TILE, NA, NF, TP, TensorAccessorArgs(y)...]
// V41_L1R_DEADW_Y defined (V41_L1R_DEADW with the post epilogue): a final
// owner pops its sum without writing it to y (the streams are the output read); the streams' write is unchanged.
// runtime args      = [y_addr, hub_nx, hub_ny, g, a_col (0xFFFF: none), my_pos, fin (0xFFFF: none), n_b, j * n_b]
// V41_DNW_WOB defined (V41_DNW=out):
// this writer reads its core's wo_b blocks into the reader's cb_w ring slots (after wo_a's NBA blocks on an owner),
// exactly sk_out_reader.hpp's issue_wob on this RISC's NoC, issued at its start and waited on trid 7 once the owner's
// wo_a hand-off is done; then it sets the flag word (gsem_rx's on this core) the reader waits for. compile_time_args at
// V41_DNW_CTO (the standalone program's CTO is 0): [cb_w, NBA, NBB, BLK, NB, W_TILE, COL_B, TensorAccessorArgs(wo_b)...];
// runtime args [wo_b address, flag address] after the units and the post word.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "sk_gsem.hpp"

constexpr uint32_t SEM_QR = 3, SEM_PARTS = 4;
constexpr uint32_t SK_NO_COL = 0xFFFF;

template <uint32_t CTO, uint32_t SEMO>
inline void phase_sk_out_writer(const uint32_t RT0) {
    const uint32_t y_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t hub_nx = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t hub_ny = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t g = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t a_col = get_arg_val<uint32_t>(RT0 + 4);
    const uint32_t my_pos = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t fin = get_arg_val<uint32_t>(RT0 + 6);
    const uint32_t n_b = get_arg_val<uint32_t>(RT0 + 7);
    constexpr uint32_t UNITS = 8;

    constexpr uint32_t cb_a8 = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_bo = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_y = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_xb = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_info = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t NA = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t NF = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t TP = get_compile_time_arg_val(CTO + 9);
    constexpr auto y_args = TensorAccessorArgs<CTO + 10>();
    // the QR and PARTS counters' addresses (global semaphores), the last two compile-time words
    constexpr uint32_t PWE = y_args.next_compile_time_args_offset();
    constexpr auto post_new_args = TensorAccessorArgs<PWE + 3>();
    constexpr uint32_t G_QR = get_compile_time_arg_val(post_new_args.next_compile_time_args_offset());
    constexpr uint32_t G_PARTS = get_compile_time_arg_val(post_new_args.next_compile_time_args_offset() + 1);

    const auto y = TensorAccessor(y_args, y_addr, X_TILE);
    DataflowBuffer a8(cb_a8), bo(cb_bo), yb(cb_y), xbb(cb_xb), sum(cb_sum), info(cb_info);
#ifdef V41_DNW_WOB
    static_assert(CTO == 0, "V41_DNW_WOB: the standalone program");
    constexpr uint32_t DNW_TRID = 7;
    const bool dnw_mine = n_b > 0;
    uint32_t dnw_flag = 0;
    if (dnw_mine) {  // sk_out_reader.hpp's issue_wob, on this RISC
        constexpr uint32_t D = V41_DNW_CTO;
        constexpr uint32_t cb_w = get_compile_time_arg_val(D + 0);
        constexpr uint32_t NBA = get_compile_time_arg_val(D + 1);
        constexpr uint32_t NBB = get_compile_time_arg_val(D + 2);
        constexpr uint32_t BLK = get_compile_time_arg_val(D + 3);
        constexpr uint32_t NB = get_compile_time_arg_val(D + 4);
        constexpr uint32_t W_TILE = get_compile_time_arg_val(D + 5);
        constexpr uint32_t COL_B = get_compile_time_arg_val(D + 6);
        constexpr auto wb_args = TensorAccessorArgs<D + 7>();
        constexpr uint32_t POST_W = get_compile_time_arg_val(y_args.next_compile_time_args_offset()) != 0 ? 1 : 0;
        const uint32_t ra = RT0 + UNITS + n_b + POST_W;
        const auto wb = TensorAccessor(wb_args, get_arg_val<uint32_t>(ra), W_TILE);
        dnw_flag = get_arg_val<uint32_t>(ra + 1);
        const uint32_t w_l1 = DataflowBuffer(cb_w).get_write_ptr();  // the ring's base: no push or pop before this
        uint32_t slot = a_col != SK_NO_COL ? NBA : 0;
        noc_async_read_set_trid(DNW_TRID);
        for (uint32_t u = 0; u < n_b; ++u) {
            const uint32_t j = get_arg_val<uint32_t>(RT0 + UNITS + u);
            for (uint32_t b = 0; b < NBB; ++b, ++slot) {
                if constexpr (COL_B) {
                    noc_async_read(wb.get_noc_addr(b * BLK * NB + j), w_l1 + slot * BLK * W_TILE, BLK * W_TILE);
                } else {
                    for (uint32_t t = 0; t < BLK; ++t) {
                        noc_async_read(wb.get_noc_addr((b * BLK + t) * NB + j), w_l1 + (slot * BLK + t) * W_TILE, W_TILE);
                    }
                }
            }
        }
        noc_async_read_set_trid(0);
    }
    auto dnw_done = [&]() {
        if (dnw_mine) {
            noc_async_read_barrier_with_trid(DNW_TRID);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dnw_flag) = 1;
        }
    };
#else
    auto dnw_done = []() {};
#endif

    if (a_col != SK_NO_COL) {
        a8.wait_front(1);
        noc_async_write(a8.get_read_ptr(), get_noc_addr(hub_nx, hub_ny, xbb.get_write_ptr() + (g * NA + a_col) * X_TILE), X_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_nx, hub_ny, G_QR), 1);
        a8.pop_front(1);
    }
    dnw_done();
    for (uint32_t u = 0; u < n_b; ++u) {
        const uint32_t j = get_arg_val<uint32_t>(RT0 + UNITS + u);
        const uint32_t c = j / NF;
        bo.wait_front(1);  // after GO = 2: cb_info holds the hub's send area
        if (c == my_pos) {
            noc_async_write(bo.get_read_ptr(), get_noc_addr(sum.get_write_ptr() + my_pos * X_TILE), X_TILE);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(G_PARTS), 1);
        } else {
            const uint32_t send = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());
            const uint32_t idx = c < my_pos ? c : c - 1;
#ifdef SKX_CH
            for (uint32_t xc = 0; xc < SKX_NCH; ++xc) {
                noc_async_write(bo.get_read_ptr() + xc * SKX_FOFF, get_noc_addr(hub_nx, hub_ny, send + (idx * NF + j % NF) * (SKX_CH * SKX_NCH) + xc * SKX_CH), SKX_CH);
            }
#else
            noc_async_write(bo.get_read_ptr(), get_noc_addr(hub_nx, hub_ny, send + (idx * NF + j % NF) * X_TILE), X_TILE);
#endif
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hub_nx, hub_ny, G_PARTS), 1);
        }
        bo.pop_front(1);
    }
    if (fin != SK_NO_COL) {
        yb.wait_front(1);
#ifndef V41_L1R_DEADW_Y
        noc_async_write(yb.get_read_ptr(), y.get_noc_addr(fin), X_TILE);
        noc_async_write_barrier();
#else
        (void)y;
#endif
        yb.pop_front(1);
        // hc_post's new streams, stream j's tile of column fin at page j * NF + fin
        constexpr uint32_t PW = y_args.next_compile_time_args_offset();
        if constexpr (get_compile_time_arg_val(PW) != 0) {
            constexpr uint32_t cb_new = get_compile_time_arg_val(PW + 1);
            constexpr uint32_t F_TILE = get_compile_time_arg_val(PW + 2);
            constexpr auto new_args = TensorAccessorArgs<PW + 3>();
            const auto st = TensorAccessor(new_args, get_arg_val<uint32_t>(RT0 + 8 + n_b), F_TILE);
            DataflowBuffer nw(cb_new);
            nw.wait_front(4);
            for (uint32_t j = 0; j < 4; ++j) {
                noc_async_write(nw.get_read_ptr() + j * F_TILE, st.get_noc_addr(j * NF + fin), F_TILE);
            }
            noc_async_write_barrier();
            nw.pop_front(4);
        }
    }
    (void)TP;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
