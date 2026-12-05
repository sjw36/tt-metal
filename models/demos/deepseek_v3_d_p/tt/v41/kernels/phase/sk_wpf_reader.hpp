// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: the wo_a overlap's producer. A reader phase with no writer or
// compute header, the last phase of segment C's form cw (the FFN, the tail, this): on a core past its tail (the
// boundary waited its writer, so its reader, writer and compute are done with every tail CB), it issues the reads the
// NEXT program's SkOut reader would issue on this core (sk_out_reader.hpp's issue_wa / issue_wob: the owner's wo_a
// column into ring slots 0 .. NBA - 1, then its wo_b units, NBB blocks each), into the arena at OFF, the offset of
// SkOut's cb_w in that program's arena (both programs declare one host CB, the arena, over the same cores, so the two
// arenas begin at one L1 address), waits for them, and writes the destination into the tag word (G_TAG, a global
// semaphore). SkOut under WRES skips its weight reads when the tag equals its cb_w write pointer. It never gates: it
// depends on no other core, so the reads run under the tail's long pole on the others (tt/v41/sk_wpf.py has the host
// side and the cores left out).
//
// compile_time_args = [KA, NA, KB, NB, BLK, W_TILE, COL_A, COL_B, OFF, G_TAG, TensorAccessorArgs(wo_a, wo_b)...]
// runtime args      = [wo_a address, wo_b address, g, a_col (0xFFFF: none), n_b, j * n_b]
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "seg_conn.hpp"
#include "sk_gsem.hpp"
#include "seg_table.hpp"  // seg_arena_base

template <uint32_t CTO>
inline void phase_sk_wpf_reader(const uint32_t RT0, SegConns* sc = nullptr) {
    (void)sc;  // no gate: nothing of another core is read
    constexpr uint32_t KA = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t NA = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t KB = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t NB = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t BLK = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t COL_A = get_compile_time_arg_val(CTO + 6), COL_B = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t OFF = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t G_TAG = get_compile_time_arg_val(CTO + 9);
    constexpr auto wa_args = TensorAccessorArgs<CTO + 10>();
    constexpr auto wb_args = TensorAccessorArgs<wa_args.next_compile_time_args_offset()>();
    constexpr uint32_t NBA = KA / BLK, NBB = KB / BLK;
    constexpr uint32_t WPF_NO_COL = 0xFFFF;
    static_assert(KA % BLK == 0 && KB % BLK == 0, "the blocks must tile K");
    const uint32_t wa_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t wb_addr = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t g = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t a_col = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t n_b = get_arg_val<uint32_t>(RT0 + 4);
    const auto wa = TensorAccessor(wa_args, wa_addr, W_TILE);
    const auto wb = TensorAccessor(wb_args, wb_addr, W_TILE);
    const uint32_t w_l1 = seg_arena_base() + OFF;  // the next program's cb_w (bytes on a data-movement RISC)
    noc_async_read_set_trid(0);
    if (a_col != WPF_NO_COL) {  // sk_out_reader.hpp's issue_wa
        for (uint32_t b = 0; b < NBA; ++b) {
            if constexpr (COL_A) {
                noc_async_read(wa.get_noc_addr((g * KA + b * BLK) * NA + a_col), w_l1 + b * BLK * W_TILE, BLK * W_TILE);
            } else {
                for (uint32_t t = 0; t < BLK; ++t) {
                    noc_async_read(wa.get_noc_addr((g * KA + b * BLK + t) * NA + a_col), w_l1 + (b * BLK + t) * W_TILE, W_TILE);
                }
            }
        }
    }
    uint32_t slot = a_col != WPF_NO_COL ? NBA : 0;  // sk_out_reader.hpp's issue_wob
    for (uint32_t u = 0; u < n_b; ++u) {
        const uint32_t j = get_arg_val<uint32_t>(RT0 + 5 + u);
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
    noc_async_read_barrier();
    *gsem_ptr(G_TAG) = w_l1;  // the bytes are in: the next SkOut may skip its reads
}
