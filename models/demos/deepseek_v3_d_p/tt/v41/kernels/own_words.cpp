// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The pool split's per-chip index words (V41_POOL_SPLIT; tt/v41/pool_split.py own_words): word j of ``dst`` is
// SENTINEL if SEL[j] is SENTINEL or src[SEL[j]] is SENTINEL, else src[SEL[j]] + ADD[j] (uint32, wrapping). ``src``
// and ``dst`` are one uint32 row-major page of N words each; SEL and ADD are this chip's runtime arguments (each chip
// of the mesh its own program), so one call turns the replicated pins and write indices of a mesh row into the
// column's own (its users' pins, its users' local rows). Data movement only, one core.
//
// compile_time_args = [cb_scratch, N, TensorAccessorArgs(src)..., TensorAccessorArgs(dst)...]
// runtime args      = [src_addr, dst_addr, SEL[0], ADD[0], ..., SEL[N - 1], ADD[N - 1]]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
    constexpr uint32_t BYTES = N * 4;
    constexpr uint32_t LINE = (BYTES + 63) & ~63u;

    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t in_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t out_l1 = in_l1 + LINE;
    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in_l1);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);

    noc_async_read(src.get_noc_addr(0), in_l1, BYTES);
    noc_async_read_barrier();
    for (uint32_t j = 0; j < N; ++j) {
        const uint32_t sel = get_arg_val<uint32_t>(2 + 2 * j);
        const uint32_t add = get_arg_val<uint32_t>(3 + 2 * j);
        const uint32_t v = sel == SENTINEL ? SENTINEL : in[sel];
        out[j] = v == SENTINEL ? SENTINEL : v + add;
    }
    noc_async_write(out_l1, dst.get_noc_addr(0), BYTES);
    noc_async_write_barrier();
}
