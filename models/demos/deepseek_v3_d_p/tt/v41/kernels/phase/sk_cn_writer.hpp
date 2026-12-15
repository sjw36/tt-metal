// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_cn_writer.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework); the standalone
// kernel is the wrapper kernels/sk_cn_writer.cpp (CTO = 0, RT0 = 0). Converted mechanically: no other
// change to the body but the hub reader's connection index word and two end-of-phase CB pops.
#pragma once
// The mHC site's collapse and the sublayer's RMS norm in the split's program (its second
// part): the collapse cores' writer.
//
// 1. the core's partial row sums (cb_np) into slot j of the head core's cb_np2, then the head's sem_p incremented;
// 2. the head: the chip's bf16 statistic (cb_nsb) into the hub's cb_nsb, then the hub's sem_n incremented;
// 3. the normed bf16 tiles (cb_o) to the output's columns [col0, col0 + NU).
//
// compile_time_args = [cb_np, cb_np2, cb_nsb, cb_o, NU, TensorAccessorArgs(out)]
// runtime args      = [out_addr, col0, slot, head_x, head_y, hub_x, hub_y, is_head, sem_p_id, sem_n_id]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "phase/skz.hpp"  // SKZ(name) a device-profiler zone under -DSKZ_ZONES, else nothing

template <uint32_t CTO>
inline void phase_sk_cn_writer(const uint32_t RT0) {
    const uint32_t out_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t col0 = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t slot = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t head_x = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t head_y = get_arg_val<uint32_t>(RT0 + 4);
    const uint32_t hub_x = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t hub_y = get_arg_val<uint32_t>(RT0 + 6);
    const bool is_head = get_arg_val<uint32_t>(RT0 + 7) != 0;
    const uint32_t sem_p_id = get_arg_val<uint32_t>(RT0 + 8);
    const uint32_t sem_n_id = get_arg_val<uint32_t>(RT0 + 9);

    constexpr uint32_t cb_np = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_np2 = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_nsb = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_o = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t NU = get_compile_time_arg_val(CTO + 4);
    constexpr auto out_args = TensorAccessorArgs<CTO + 5>();
    // V41_SK_MHC=...,qdq: the FP8 QDQ'd tiles (cb_q) to the second output, same columns; runtime arg 10
    constexpr uint32_t QDQ = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
    constexpr uint32_t cb_q = get_compile_time_arg_val(out_args.next_compile_time_args_offset() + 1);
    constexpr auto q_args = TensorAccessorArgs<out_args.next_compile_time_args_offset() + 2>();
    // Diagnostic: [QDQ_DIAG, NT] after the q accessor: the scale tile precedes each q tile in cb_q and is written
    // to tile row 1 (page NT + col), which the output leaves unwritten otherwise
    constexpr uint32_t QDQ_DIAG = get_compile_time_arg_val(q_args.next_compile_time_args_offset());
    constexpr uint32_t NT_ROW = get_compile_time_arg_val(q_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t F_TILE = 4096, B_TILE = 2048;

    // 1. the partial, to the head (cb_np2's slots sit at the same L1 address on every core of the program)
    {
        DataflowBuffer np(cb_np); SKZ("SKZ-CW-NP");
        { SKZ("SKZ-CW-NPWAIT"); np.wait_front(1); }
        const uint32_t dst = get_write_ptr(cb_np2) + slot * F_TILE;
        noc_async_write(np.get_read_ptr(), get_noc_addr(head_x, head_y, dst), F_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(head_x, head_y, sem_p_id), 1);  // a global semaphore's address
        np.pop_front(1);
    }

    // 2. the head: the chip's statistic, to the hub
    if (is_head) {
        DataflowBuffer ns(cb_nsb); SKZ("SKZ-CW-NS");
        ns.wait_front(1);
        noc_async_write(ns.get_read_ptr(), get_noc_addr(hub_x, hub_y, get_write_ptr(cb_nsb)), B_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, sem_n_id), 1);
        ns.pop_front(1);
    }

#ifdef SKSZ_STAT2
    // form A: the head, the TP-summed second-round tile to every collapse core's cb_nr, then their sem_c (the hub's
    // broadcast in the baseline, moved here); the collapse cores' noc x, y from runtime arg SKSZ_XY0 on
    if (is_head) {
        SKZ("SKZ-CW-BC2");
        DataflowBuffer tr(SKSZ_CB_TR);
        tr.wait_front(1);
        const uint32_t src = tr.get_read_ptr(), dst = get_write_ptr(SKSZ_CB_NR);
        for (uint32_t i = 0; i < SKSZ_NCN; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(RT0 + SKSZ_XY0 + 2 * i), y = get_arg_val<uint32_t>(RT0 + SKSZ_XY0 + 2 * i + 1);
            noc_async_write(src, get_noc_addr(x, y, dst), F_TILE);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < SKSZ_NCN; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(RT0 + SKSZ_XY0 + 2 * i), y = get_arg_val<uint32_t>(RT0 + SKSZ_XY0 + 2 * i + 1);
            noc_semaphore_inc(get_noc_addr(x, y, sem_n_id), 1);  // sem_c on a collapse core: the same global semaphore
        }
        tr.pop_front(1);
    }
#endif
    // 3. the normed tiles
    {
        const auto s_out = TensorAccessor(out_args, out_addr, B_TILE); SKZ("SKZ-CW-OUT");
        DataflowBuffer ob(cb_o);
        { SKZ("SKZ-CW-OWAIT"); ob.wait_front(NU); }
        const uint32_t src = ob.get_read_ptr();
        for (uint32_t b = 0; b < NU; ++b) {
            noc_async_write(src + b * B_TILE, s_out.get_noc_addr(col0 + b), B_TILE);
        }
        noc_async_write_barrier();
        if constexpr (QDQ) { SKZ("SKZ-CW-Q");  // cb_o stays until the compute has read it for the QDQ
            const auto s_q = TensorAccessor(q_args, get_arg_val<uint32_t>(RT0 + 10), B_TILE);
            DataflowBuffer qb(cb_q);
            for (uint32_t b = 0; b < NU; ++b) {
                if constexpr (QDQ_DIAG) {
                    qb.wait_front(1);
                    noc_async_write(qb.get_read_ptr(), s_q.get_noc_addr(NT_ROW + col0 + b), B_TILE);
                    noc_async_write_barrier();
                    qb.pop_front(1);
                }
                qb.wait_front(1);
                noc_async_write(qb.get_read_ptr(), s_q.get_noc_addr(col0 + b), B_TILE);
                noc_async_write_barrier();
                qb.pop_front(1);
            }
        }
        ob.pop_front(NU);
    }
    noc_async_atomic_barrier();
}
