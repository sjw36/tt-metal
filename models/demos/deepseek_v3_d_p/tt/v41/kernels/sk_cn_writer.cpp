// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The mHC site's collapse and the sublayer's RMS norm in the split's program (the split's second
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

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t col0 = get_arg_val<uint32_t>(1);
    const uint32_t slot = get_arg_val<uint32_t>(2);
    const uint32_t head_x = get_arg_val<uint32_t>(3);
    const uint32_t head_y = get_arg_val<uint32_t>(4);
    const uint32_t hub_x = get_arg_val<uint32_t>(5);
    const uint32_t hub_y = get_arg_val<uint32_t>(6);
    const bool is_head = get_arg_val<uint32_t>(7) != 0;
    const uint32_t sem_p_id = get_arg_val<uint32_t>(8);
    const uint32_t sem_n_id = get_arg_val<uint32_t>(9);

    constexpr uint32_t cb_np = get_compile_time_arg_val(0);
    constexpr uint32_t cb_np2 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_nsb = get_compile_time_arg_val(2);
    constexpr uint32_t cb_o = get_compile_time_arg_val(3);
    constexpr uint32_t NU = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();
    // V41_SK_MHC=...,qdq: the FP8 QDQ'd tiles (cb_q) to the second output, same columns; runtime arg 10
    constexpr uint32_t QDQ = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
    constexpr uint32_t cb_q = get_compile_time_arg_val(out_args.next_compile_time_args_offset() + 1);
    constexpr auto q_args = TensorAccessorArgs<out_args.next_compile_time_args_offset() + 2>();
    constexpr uint32_t F_TILE = 4096, B_TILE = 2048;

    // 1. the partial, to the head (cb_np2's slots sit at the same L1 address on every core of the program)
    {
        DataflowBuffer np(cb_np);
        np.wait_front(1);
        const uint32_t dst = get_write_ptr(cb_np2) + slot * F_TILE;
        noc_async_write(np.get_read_ptr(), get_noc_addr(head_x, head_y, dst), F_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(head_x, head_y, get_semaphore(sem_p_id)), 1);
        np.pop_front(1);
    }

    // 2. the head: the chip's statistic, to the hub
    if (is_head) {
        DataflowBuffer ns(cb_nsb);
        ns.wait_front(1);
        noc_async_write(ns.get_read_ptr(), get_noc_addr(hub_x, hub_y, get_write_ptr(cb_nsb)), B_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(sem_n_id)), 1);
        ns.pop_front(1);
    }

    // 3. the normed tiles
    {
        const auto s_out = TensorAccessor(out_args, out_addr, B_TILE);
        DataflowBuffer ob(cb_o);
        ob.wait_front(NU);
        const uint32_t src = ob.get_read_ptr();
        for (uint32_t b = 0; b < NU; ++b) {
            noc_async_write(src + b * B_TILE, s_out.get_noc_addr(col0 + b), B_TILE);
        }
        noc_async_write_barrier();
        if constexpr (QDQ) {  // cb_o stays until the compute has read it for the QDQ
            const auto s_q = TensorAccessor(q_args, get_arg_val<uint32_t>(10), B_TILE);
            DataflowBuffer qb(cb_q);
            for (uint32_t b = 0; b < NU; ++b) {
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
