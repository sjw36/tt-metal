// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_IXL=kl (tt/v41/
// indexer_kernels.py kl_split): the ratio-2 compressor's wkv and wgate projections are one linear whose output columns
// interleave the two by TP slice, [kv_0 | s_0 | kv_1 | s_1 | ...] (B tiles each), so that each column keeps its
// reduce-scatter owner; after the all-reduce this program takes kv and score back out, tile pages copied whole:
//   out tile t (t < TP * B) = in tile (t / B) * 2B + SIDE * B + t % B   (SIDE 0: kv, the reader RISC; 1: score, the
//   writer RISC). Data movement only.
//
// compile_time_args = [cb_scratch, PAGE_BYTES, B, TILES (TP * B), SIDE, TensorAccessorArgs(in)..., (out)...]
// runtime args      = [in_addr, out_addr]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t PAGE = get_compile_time_arg_val(1);
    constexpr uint32_t B = get_compile_time_arg_val(2);
    constexpr uint32_t TILES = get_compile_time_arg_val(3);
    constexpr uint32_t SIDE = get_compile_time_arg_val(4);
    constexpr auto in_args = TensorAccessorArgs<5>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(in_args, in_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t l1 = (scratch.get_write_ptr() + 63) & ~63u;
    for (uint32_t t = 0; t < TILES; ++t) {
        noc_async_read(in.get_noc_addr((t / B) * 2 * B + SIDE * B + t % B, 0), l1 + t * PAGE, PAGE);
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < TILES; ++t) {
        noc_async_write(l1 + t * PAGE, out.get_noc_addr(t, 0), PAGE);
    }
    noc_async_write_barrier();
}
