// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_IXL=w0
// (tt/v41/indexer_kernels.py w_tiles_w0): ixl_wtiles.cpp's two layouts around the head weights' native collectives,
// moved word-wide. ixl_wtiles.cpp moves the [32, 32] bf16 tile 16 bits at a time through volatile loads and stores
// with the face index computed per element (26 and 20 us on one core); a W-column block of a face row is W / 2
// aligned 32-bit words (W = 8: 16 bytes at a 16-byte offset), so here every copy is W / 2 words and the zeros are
// 32-bit stores. The same words land in the same places:
//   MODE 0 (pad):  in [32, 32] -> out [32, 32 * P]: tile k of out holds in's columns W k .. W k + W - 1 at its
//                  columns 0 .. W - 1, zeros elsewhere;
//   MODE 1 (pick): in [32, 32 * P] -> out [32, 32] TILE: columns W k .. W k + W - 1 are tile k's columns 0 .. W - 1;
//   MODE 2 (pick, row-major): as MODE 1 into a row-major [32, 32] bf16 out (one 64-byte page a row), which is
//                  ttnn.to_layout(MODE 1's out, ROW_MAJOR_LAYOUT) (the untilize the sq and cand paths ran next).
// bf16 tiles of four 16 x 16 faces; element (r, c) at face (r / 16) * 2 + c / 16, row r % 16, column c % 16.
// Data movement only.
//
// OWN > 0 (V41_POOL_SPLIT=...,ownq, MODE 1 only): the picked tile's rows put in the column's order (own_rows) before
// its write, the column the runtime argument col.
//
// compile_time_args = [cb_scratch, MODE, P, TensorAccessorArgs(in)..., TensorAccessorArgs(out)..., OWN, TPO]
// runtime args      = [in_addr, out_addr(, col if OWN)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

// V41_POOL_SPLIT=...,ownq: the
// bf16 tile at l1, in place: row j takes row j * TPO + col for j < OWN, the rows from OWN on are zero (the one-hot
// matmul's rows of pool_split.own_query). A row is two 32-byte face rows; row j's source is at row j or later, and the
// zeros come after every copy, so no source is overwritten before it is read.
template <uint32_t OWN, uint32_t TPO>
inline void own_rows(uint32_t l1, uint32_t col) {
    static_assert(OWN * TPO <= 32, "the column's users within one tile row");
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t r = j * TPO + col;
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t d = ((((j >> 4) << 1) + h) << 7) + ((j & 15) << 3);
            const uint32_t s = ((((r >> 4) << 1) + h) << 7) + ((r & 15) << 3);
            for (uint32_t k = 0; k < 8; ++k) {
                w[d + k] = j < OWN ? w[s + k] : 0u;
            }
        }
    }
}

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr auto in_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t OWN = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
    constexpr uint32_t TPO = get_compile_time_arg_val(out_args.next_compile_time_args_offset() + 1);
    static_assert(OWN == 0 || MODE == 1, "ownq: the tiled pick only");
    constexpr uint32_t TILE_BYTES = 32 * 32 * 2;
    constexpr uint32_t TILE_WORDS = TILE_BYTES / 4;
    constexpr uint32_t W = 32 / P;   // columns a block
    constexpr uint32_t BW = W / 2;   // 32-bit words a block row
    static_assert(W <= 16 && 16 % W == 0, "a block within one face row");

    const auto in = TensorAccessor(in_args, in_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t in_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t out_l1 = in_l1 + P * TILE_BYTES;
    constexpr uint32_t IN_TILES = MODE == 0 ? 1 : P;
    for (uint32_t t = 0; t < IN_TILES; ++t) {
        noc_async_read(in.get_noc_addr(t, 0), in_l1 + t * TILE_BYTES, TILE_BYTES);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in_l1);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
    // the 32-bit word of element (r, c) (c even) of tile `tile`
    auto word = [](uint32_t tile, uint32_t r, uint32_t c) -> uint32_t {
        return tile * TILE_WORDS + ((((r >> 4) << 1) + (c >> 4)) << 7) + ((r & 15) << 3) + ((c & 15) >> 1);
    };
    if constexpr (MODE == 0) {
        for (uint32_t i = 0; i < P * TILE_WORDS; ++i) {
            dst[i] = 0;
        }
        for (uint32_t k = 0; k < P; ++k) {
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t s = word(0, r, k * W), d = word(k, r, 0);
                for (uint32_t j = 0; j < BW; ++j) {
                    dst[d + j] = src[s + j];
                }
            }
        }
        for (uint32_t t = 0; t < P; ++t) {
            noc_async_write(out_l1 + t * TILE_BYTES, out.get_noc_addr(t, 0), TILE_BYTES);
        }
    } else if constexpr (MODE == 1) {
        for (uint32_t k = 0; k < P; ++k) {
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t s = word(k, r, 0), d = word(0, r, k * W);
                for (uint32_t j = 0; j < BW; ++j) {
                    dst[d + j] = src[s + j];
                }
            }
        }
        if constexpr (OWN > 0) {
            own_rows<OWN, TPO>(out_l1, get_arg_val<uint32_t>(2));
        }
        noc_async_write(out_l1, out.get_noc_addr(0, 0), TILE_BYTES);
    } else {
        // row-major: row r is 16 words, columns W k .. at word r * 16 + W k / 2
        for (uint32_t k = 0; k < P; ++k) {
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t s = word(k, r, 0), d = r * 16 + k * BW;
                for (uint32_t j = 0; j < BW; ++j) {
                    dst[d + j] = src[s + j];
                }
            }
        }
        for (uint32_t r = 0; r < 32; ++r) {
            noc_async_write(out_l1 + r * 64, out.get_noc_addr(r, 0), 64);
        }
    }
    noc_async_write_barrier();
}
