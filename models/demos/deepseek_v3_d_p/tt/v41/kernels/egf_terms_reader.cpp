// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of V41_ENGRAM_FUSE=t's first program (egf_terms_compute.cpp):
// plane p = q * hc + c of the baseline's stacked sum (engram.py _tail_b1c: q 0 = x * x, 1 = key * key, 2 = (x * qk) *
// key; c the stream copy). Per tile w of the copy's Wt: q 0 pushes x's tile to in0; q 1 kv's key tile (bf16) to in1;
// q 2 x to in0, the row-broadcast qk_weight copy to in2 and key to in1. The scaler role gets one fp32 tile of 1.0 first
// (the reduce helper waits on it; its SFPU fp32 path does not read it).
//
// compile_time_args = [TensorAccessorArgs(x), (kv), (qk rows)]
// runtime args      = [x_addr, kv_addr, qk_addr, q, c, Wt]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto kv_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto qk_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0));
    const auto kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(1));
    const auto qk = TensorAccessor(qk_args, get_arg_val<uint32_t>(2));
    const uint32_t q = get_arg_val<uint32_t>(3);
    const uint32_t c = get_arg_val<uint32_t>(4);
    const uint32_t wt = get_arg_val<uint32_t>(5);
    constexpr uint32_t F32 = 32 * 32 * 4, B16 = 32 * 32 * 2;
    DataflowBuffer in0(0), in1(1), in2(2), scaler(9);
    scaler.reserve_back(1);
    auto* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scaler.get_write_ptr());
    for (uint32_t i = 0; i < 1024; ++i) {
        one[i] = 0x3F800000u;
    }
    scaler.push_back(1);
    for (uint32_t w = 0; w < wt; ++w) {
        const uint32_t tile = c * wt + w;
        if (q != 1) {
            in0.reserve_back(1);
            noc_async_read(x.get_noc_addr(tile, 0), in0.get_write_ptr(), F32);
        }
        if (q == 2) {
            in2.reserve_back(1);
            noc_async_read(qk.get_noc_addr(tile, 0), in2.get_write_ptr(), F32);
        }
        if (q != 0) {
            in1.reserve_back(1);
            noc_async_read(kv.get_noc_addr(tile, 0), in1.get_write_ptr(), B16);
        }
        noc_async_read_barrier();
        if (q != 1) {
            in0.push_back(1);
        }
        if (q == 2) {
            in2.push_back(1);
        }
        if (q != 0) {
            in1.push_back(1);
        }
    }
}
