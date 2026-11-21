// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the pipelined decode expert FFN with the weight stream split over both NoCs (tt/v41/moe_c1.py
// EpFfnPipe with ``V41_EP_FFN_NOC=split``). The reader
// (kernels/ep_ffn_reader.cpp with PROBE bit 3) streams gate and down on NoC 0 and leaves the up weights to this
// kernel, which streams them on NoC 1 with the reader's order: an expert's whole up K, then, as soon as the
// compute has consumed it (the ring's reserve_back returns once the compute has packed the expert's activated
// tile), the next selected expert's whole up K, before this core's output tiles of the expert are written. The
// output writes are c1_ffn_writer.cpp's (tile row l of ``y`` at the owned columns). PROBE bit 0 skips the reads.
//
// compile_time_args = ep_ffn_reader.cpp's, then [cb_out, OUT_TILE, TensorAccessorArgs(y)...]
// runtime args      = ep_ffn_reader.cpp's, then [y_addr]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t NONE = 0xFFFFFFFFu;

void kernel_main() {
    const uint32_t my_ngu = get_arg_val<uint32_t>(3);
    const uint32_t nd[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};
    constexpr uint32_t WADDR = 20;

    constexpr uint32_t cb_up = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(6);
    constexpr uint32_t EPC = get_compile_time_arg_val(9);
    constexpr uint32_t E = get_compile_time_arg_val(10);
    constexpr uint32_t KT = get_compile_time_arg_val(11);
    constexpr uint32_t NT_GU = get_compile_time_arg_val(12);
    constexpr uint32_t NGU_FULL = get_compile_time_arg_val(13);
    constexpr uint32_t NT_D = get_compile_time_arg_val(15);
    constexpr uint32_t BLK_GU = get_compile_time_arg_val(17);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(21);
    constexpr uint32_t PROBE = get_compile_time_arg_val(24);
    constexpr uint32_t TPC = get_compile_time_arg_val(25);
    constexpr uint32_t SHARD_GU = get_compile_time_arg_val(26);
    constexpr auto x_args = TensorAccessorArgs<32>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto down_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr uint32_t OWN = idx_args.next_compile_time_args_offset();
    constexpr uint32_t cb_out = get_compile_time_arg_val(OWN);
    constexpr uint32_t OUT_TILE = get_compile_time_arg_val(OWN + 1);
    constexpr auto y_args = TensorAccessorArgs<OWN + 2>();
    constexpr uint32_t NB_GU = KT / BLK_GU;
    constexpr uint32_t TRID_GU = 1;
    constexpr bool NOREAD = (PROBE & 1) != 0;
    static_assert((PROBE & 8) != 0, "ep_ffn_writer.cpp runs with the reader's split-NoC bit set");

    const uint32_t y_addr = get_arg_val<uint32_t>(WADDR + 3 * EPC);
    const auto y = TensorAccessor(y_args, y_addr, OUT_TILE);
    DataflowBuffer scr(cb_scr), up(cb_up), out(cb_out);
    const uint32_t nd_count = (nd[0] == NONE) ? 0 : ((nd[1] == NONE) ? 1 : 2);
    const uint32_t my_tiles = (my_ngu == NONE) ? 0 : ((my_ngu * TPC + TPC <= NT_GU) ? TPC : NT_GU - my_ngu * TPC);

    scr.wait_front(1);
    const uint32_t scr_l1 = (scr.get_read_ptr() + 63) & ~63u;
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + E * 4);
    uint8_t sel[EPC];
    uint32_t n_sel = 0;
    for (uint32_t l = 0; l < EPC; ++l) {
        if (cnt[table[l]] != 0) {
            sel[n_sel++] = l;
        }
    }
    if (n_sel == 0 || (my_ngu == NONE && nd_count == 0)) {
        return;
    }

    auto issue_up = [&](uint32_t l) {
        const uint32_t up_l1 = up.get_write_ptr();
        const auto up_w = TensorAccessor(up_args, get_arg_val<uint32_t>(WADDR + EPC + l), W_TILE);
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
        issue_up(sel[0]);
    }
    for (uint32_t eidx = 0; eidx < n_sel; ++eidx) {
        const uint32_t l = sel[eidx];
        if (my_ngu != NONE) {
            for (uint32_t b = 0; b < NB_GU; ++b) {
                noc_async_read_barrier_with_trid(TRID_GU + b);
                up.push_back(BLK_GU * TPC);
            }
            if (eidx + 1 < n_sel) {
                up.reserve_back(NB_GU * BLK_GU * TPC);  // the compute has consumed every up block of e
                issue_up(sel[eidx + 1]);
            }
        }
        if (nd_count > 0) {
            out.wait_front(nd_count);
            const uint32_t src = out.get_read_ptr();
            for (uint32_t j = 0; j < nd_count; ++j) {
                noc_async_write(src + j * OUT_TILE, y.get_noc_addr(l * NT_D + nd[j]), OUT_TILE);
            }
            noc_async_write_barrier();
            out.pop_front(nd_count);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
}
