// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of V41_IXL=kp (ixf_kp_compute.cpp): each pooled fp32 tile
// to ``pooled``, then the carry update the composite makes with two ttnn.copy calls: tile t of this step's kv and score
// copied into the carry's k0 and s0 (through this core's L1). Tile t of the carry is written only after its pooled tile
// is out of the compute kernel, i.e. after the reader's read of it, and no other core touches tile t.
//
// compile_time_args = [TensorAccessorArgs(pooled), (kv), (score), (k0), (s0)]
// runtime args      = [pooled_addr, kv_addr, score_addr, k0_addr, s0_addr, first, count]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t ap = get_arg_val<uint32_t>(0);
    const uint32_t akv = get_arg_val<uint32_t>(1);
    const uint32_t asc = get_arg_val<uint32_t>(2);
    const uint32_t ak0 = get_arg_val<uint32_t>(3);
    const uint32_t as0 = get_arg_val<uint32_t>(4);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);
    constexpr auto p_args = TensorAccessorArgs<0>();
    constexpr auto kv_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto k0_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto s0_args = TensorAccessorArgs<k0_args.next_compile_time_args_offset()>();
    const auto pooled = TensorAccessor(p_args, ap);
    const auto kv = TensorAccessor(kv_args, akv);
    const auto sc = TensorAccessor(sc_args, asc);
    const auto k0 = TensorAccessor(k0_args, ak0);
    const auto s0 = TensorAccessor(s0_args, as0);
    DataflowBuffer out(16);
    DataflowBuffer bounce(17);
    constexpr uint32_t page = 32 * 32 * 4;  // an fp32 tile
    const uint32_t l1 = bounce.get_write_ptr();
    for (uint32_t t = first; t < first + count; ++t) {
        out.wait_front(1);
        noc_async_write(out.get_read_ptr(), pooled.get_noc_addr(t, 0), page);
        noc_async_read(kv.get_noc_addr(t, 0), l1, page);
        noc_async_read(sc.get_noc_addr(t, 0), l1 + page, page);
        noc_async_read_barrier();
        noc_async_write(l1, k0.get_noc_addr(t, 0), page);
        noc_async_write(l1 + page, s0.get_noc_addr(t, 0), page);
        noc_async_write_barrier();
        out.pop_front(1);
    }
}
