// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The head weights' all-reduce layouts as one data-movement program each (V41_IXL=wred;
// tt/v41/indexer_kernels.py w_all_reduce). The index
// query's head weights are a [32, 32] bf16 tile of TP partial sums; ttnn's reduce_scatter_minimal_async takes its
// composite path for them (an 8-column scatter is not tile-aligned): split into four [32, 8] blocks, each padded with
// zeros to a tile, concatenated, reduced by the native reduce_scatter, the [32, 8] slice kept, and the four slices
// all-gathered. This kernel builds the two layouts around the native collectives:
//   MODE 0 (pad):  in [32, 32] -> out [32, 32 * P]: tile k of out holds in's columns 8k .. 8k + 7 at its columns
//                  0 .. 7, zeros elsewhere (P = 4 tiles: the composite's split / pad / concat);
//   MODE 1 (pick): in [32, 32 * P] (the native all-gather of the reduce-scatter's padded tiles) -> out [32, 32]:
//                  columns 8k .. 8k + 7 are tile k's columns 0 .. 7 (the composite's slice and its all-gather).
// bf16 tiles of four 16 x 16 faces; element (r, c) of a tile at face (r / 16) * 2 + c / 16, row r % 16, column c % 16.
// Data movement only: every word is the composite's.
//
// compile_time_args = [cb_scratch, MODE, P, TensorAccessorArgs(in)..., TensorAccessorArgs(out)...]
// runtime args      = [in_addr, out_addr]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr auto in_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE_BYTES = 32 * 32 * 2;
    constexpr uint32_t W = 32 / P;  // columns a block (8)

    const auto in = TensorAccessor(in_args, in_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t in_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t out_l1 = in_l1 + P * TILE_BYTES;
    constexpr uint32_t IN_TILES = MODE == 0 ? 1 : P;
    constexpr uint32_t OUT_TILES = MODE == 0 ? P : 1;
    for (uint32_t t = 0; t < IN_TILES; ++t) {
        noc_async_read(in.get_noc_addr(t, 0), in_l1 + t * TILE_BYTES, TILE_BYTES);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(in_l1);
    volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);
    auto at = [](uint32_t tile, uint32_t r, uint32_t c) -> uint32_t {
        return tile * 1024 + ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16;
    };
    for (uint32_t i = 0; i < OUT_TILES * 1024; ++i) {
        dst[i] = 0;
    }
    for (uint32_t k = 0; k < P; ++k) {
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t j = 0; j < W; ++j) {
                if constexpr (MODE == 0) {
                    dst[at(k, r, j)] = src[at(0, r, k * W + j)];
                } else {
                    dst[at(0, r, k * W + j)] = src[at(k, r, j)];
                }
            }
        }
    }
    for (uint32_t t = 0; t < OUT_TILES; ++t) {
        noc_async_write(out_l1 + t * TILE_BYTES, out.get_noc_addr(t, 0), TILE_BYTES);
    }
    noc_async_write_barrier();
}
