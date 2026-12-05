// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The live users' query rows out of the indexer query's tiles (V41_IXL=cand;
// tt/v41/indexer_kernels.py q_rows): q bf16 TILE [1, H, 32, D] ->
// out bf16 row-major [1, 1, U, H * D], out[u, h * D + d] = q[h, u, d] for u < U, which is rows 0 .. U - 1 of
// ttnn.to_layout(ttnn.experimental.nlp_concat_heads(q), ROW_MAJOR) (indexer.decode_query). A RISC-V owns heads
// [h0, h1): it reads each head's D / 32 tiles, takes each user's row out of the faces (row u < 16: faces 0 and 1 at
// row u; else faces 2 and 3 at row u - 16) and writes each user's D elements of the head. Data movement only.
//
// compile_time_args = [cb_scratch, U, DT (D / 32), TensorAccessorArgs(q)..., TensorAccessorArgs(out)...]
// runtime args      = [q_addr, out_addr, h0, h1]   (h1 == h0: idle)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t h0 = get_arg_val<uint32_t>(2);
    const uint32_t h1 = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t U = get_compile_time_arg_val(1);
    constexpr uint32_t DT = get_compile_time_arg_val(2);
    constexpr auto q_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE_BYTES = 32 * 32 * 2;
    constexpr uint32_t FACE_BYTES = 16 * 16 * 2;
    constexpr uint32_t SEG_BYTES = DT * 32 * 2;  // one head's D elements of one row

    if (h1 <= h0) {
        return;
    }
    const auto q = TensorAccessor(q_args, q_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    // scratch (64-byte aligned): one head's DT tiles | U rows of one head (SEG_BYTES each)
    const uint32_t tiles_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t rows_l1 = tiles_l1 + DT * TILE_BYTES;

    for (uint32_t h = h0; h < h1; ++h) {
        noc_async_write_barrier();  // the previous head's rows have left L1
        for (uint32_t c = 0; c < DT; ++c) {
            noc_async_read(q.get_noc_addr(h * DT + c, 0), tiles_l1 + c * TILE_BYTES, TILE_BYTES);
        }
        noc_async_read_barrier();
        for (uint32_t u = 0; u < U; ++u) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1 + u * SEG_BYTES);
            const uint32_t fbase = u < 16 ? 0 : 2 * FACE_BYTES;
            const uint32_t r = u % 16;
            for (uint32_t c = 0; c < DT; ++c) {
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        tiles_l1 + c * TILE_BYTES + fbase + f * FACE_BYTES + r * 32);
                    for (uint32_t w = 0; w < 8; ++w) {
                        dst[c * 16 + f * 8 + w] = src[w];
                    }
                }
            }
            noc_async_write(rows_l1 + u * SEG_BYTES, out.get_noc_addr(u, h * SEG_BYTES), SEG_BYTES);
        }
    }
    noc_async_write_barrier();
}
