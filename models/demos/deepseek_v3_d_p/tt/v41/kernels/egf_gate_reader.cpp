// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of V41_ENGRAM_FUSE=t's second program (egf_gate_compute.cpp):
// in1 gets three fp32 tiles filled with the scalars 1/dim, eps and dim^-0.5 (their fp32 bits, static_cast<float> of the
// Python doubles as binary_ng packs an fp32 scalar); in0 the 4 x 3 stat tiles of copy c from the TP-gathered stats
// [1, tp * 3 * hc, S, 1] (chip-major, as engram.py _tail_b1c's all-gather on dim 1), q-major then chip: page
// t * 3 * hc + q * hc + c; then per output tile j: x's tile c * Wt + j (fp32) to in2 and value's tile (kv's tile
// hc * Wt + j, bf16) to in3.
//
// compile_time_args = [TensorAccessorArgs(stats), (x), (kv)]
// runtime args      = [stats_addr, x_addr, kv_addr, c, first_j, count, Wt, hc, tp, inv_bits, eps_bits, scale_bits]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr auto st_args = TensorAccessorArgs<0>();
    constexpr auto x_args = TensorAccessorArgs<st_args.next_compile_time_args_offset()>();
    constexpr auto kv_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto stats = TensorAccessor(st_args, get_arg_val<uint32_t>(0));
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(1));
    const auto kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(2));
    const uint32_t c = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    const uint32_t wt = get_arg_val<uint32_t>(6);
    const uint32_t hc = get_arg_val<uint32_t>(7);
    const uint32_t tp = get_arg_val<uint32_t>(8);
    constexpr uint32_t F32 = 32 * 32 * 4, B16 = 32 * 32 * 2;
    DataflowBuffer in0(0), in1(1), in2(2), in3(3);
    in1.reserve_back(3);
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in1.get_write_ptr());
    for (uint32_t n = 0; n < 3; ++n) {
        const uint32_t bits = get_arg_val<uint32_t>(9 + n);
        for (uint32_t i = 0; i < 1024; ++i) {
            s[n * 1024 + i] = bits;
        }
    }
    in1.push_back(3);
    in0.reserve_back(3 * tp);
    uint32_t l1 = in0.get_write_ptr();
    for (uint32_t q = 0; q < 3; ++q) {
        for (uint32_t t = 0; t < tp; ++t) {
            noc_async_read(stats.get_noc_addr(t * 3 * hc + q * hc + c, 0), l1, F32);
            l1 += F32;
        }
    }
    noc_async_read_barrier();
    in0.push_back(3 * tp);
    for (uint32_t j = first; j < first + count; ++j) {
        in2.reserve_back(1);
        in3.reserve_back(1);
        noc_async_read(x.get_noc_addr(c * wt + j, 0), in2.get_write_ptr(), F32);
        noc_async_read(kv.get_noc_addr(hc * wt + j, 0), in3.get_write_ptr(), B16);
        noc_async_read_barrier();
        in2.push_back(1);
        in3.push_back(1);
    }
}
