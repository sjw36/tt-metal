// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of V41_IXL=kp (ixf_kp_compute.cpp): tiles [first, first +
// count) of the carry's s0 and k0 and of this step's score and kv (fp32 tiles), one of each a step.
//
// compile_time_args = [TensorAccessorArgs(s0), (score), (k0), (kv)]
// runtime args      = [s0_addr, score_addr, k0_addr, kv_addr, first, count]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t a0 = get_arg_val<uint32_t>(0);
    const uint32_t a1 = get_arg_val<uint32_t>(1);
    const uint32_t a2 = get_arg_val<uint32_t>(2);
    const uint32_t a3 = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    constexpr auto s0_args = TensorAccessorArgs<0>();
    constexpr auto sc_args = TensorAccessorArgs<s0_args.next_compile_time_args_offset()>();
    constexpr auto k0_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto kv_args = TensorAccessorArgs<k0_args.next_compile_time_args_offset()>();
    const auto s0 = TensorAccessor(s0_args, a0);
    const auto sc = TensorAccessor(sc_args, a1);
    const auto k0 = TensorAccessor(k0_args, a2);
    const auto kv = TensorAccessor(kv_args, a3);
    DataflowBuffer b0(0), b1(1), b2(2), b3(3);
    constexpr uint32_t page = 32 * 32 * 4;  // an fp32 tile
    for (uint32_t t = first; t < first + count; ++t) {
        b0.reserve_back(1);
        b1.reserve_back(1);
        b2.reserve_back(1);
        b3.reserve_back(1);
        noc_async_read(s0.get_noc_addr(t, 0), b0.get_write_ptr(), page);
        noc_async_read(sc.get_noc_addr(t, 0), b1.get_write_ptr(), page);
        noc_async_read(k0.get_noc_addr(t, 0), b2.get_write_ptr(), page);
        noc_async_read(kv.get_noc_addr(t, 0), b3.get_write_ptr(), page);
        noc_async_read_barrier();
        b0.push_back(1);
        b1.push_back(1);
        b2.push_back(1);
        b3.push_back(1);
    }
}
