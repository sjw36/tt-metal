// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_IXL=lg (tt/v41/
// indexer_kernels.py segment_max with ``gather``): segmax_reader.cpp's reader with its input row made on the fly as
// gather_runs_grid.cpp makes it, so the candidate source's superblock gather and the block maxima are one program.
// Chunk c of row i is the gathered row's elements [c * BLOCK * 1024, (c + 1) * BLOCK * 1024), i.e. runs [c * BLOCK *
// 32, ...) of 32 elements: run j is src[i, ids[i, j] * 32 : ids[i, j] * 32 + 32] (one aligned 64-byte NoC read),
// -inf if ids[i, j] >= NRUNS (the sentinel included), with gather_runs_grid's bound (BOUND_MODE 1 the per-chip
// query_first page with pin_base, 2 the per-row pin page): the elements past the row's newest one -inf; the chunk past
// the K runs -inf (segmax_reader's pad). Every L1 word handed to the compute kernel is the one segmax_reader would
// read from gather_runs' output, and the compute and writer kernels are segment_max's: bit-identical by construction.
// The scaler and mask tiles as segmax_reader.cpp.
//
// compile_time_args = [cb_rm, cb_scaler, cb_mask, SEG, BLOCK, cb_scratch, K, BOUND_MODE, TensorAccessorArgs(src)...,
//                      TensorAccessorArgs(ids)..., TensorAccessorArgs(gpin)...]
// runtime args      = [src_addr, row_start, row_count, ids_addr, chunk_first, chunk_count, nruns, gpin_addr,
//                      gpin_base]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t row_count = get_arg_val<uint32_t>(2);
    const uint32_t ids_addr = get_arg_val<uint32_t>(3);
    const uint32_t chunk_first = get_arg_val<uint32_t>(4);
    const uint32_t chunk_count = get_arg_val<uint32_t>(5);
    const uint32_t nruns = get_arg_val<uint32_t>(6);
    const uint32_t gpin_addr = get_arg_val<uint32_t>(7);
    const uint32_t gpin_base = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_rm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(1);
    constexpr uint32_t cb_mask = get_compile_time_arg_val(2);
    constexpr uint32_t SEG = get_compile_time_arg_val(3);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(4);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(5);
    constexpr uint32_t K = get_compile_time_arg_val(6);
    constexpr uint32_t BOUND_MODE = get_compile_time_arg_val(7);
    constexpr auto src_args = TensorAccessorArgs<8>();
    constexpr auto ids_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto gpin_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();

    constexpr uint32_t FACE_U32 = 16 * 16 / 2;
    constexpr uint32_t ROW_U32 = 16 / 2;
    constexpr uint32_t ONE_PAIR = 0x3F803F80u;
    constexpr uint32_t NEGINF_PAIR = 0xFF80FF80u;
    constexpr uint32_t NEGINF_HIGH = 0xFF800000u;
    constexpr uint32_t RUN_BYTES = 64;  // 32 bf16
    constexpr uint32_t RUN_U32 = 16;
    constexpr uint32_t RUN_ELEMS = 32;
    constexpr uint32_t CHUNK_RUNS = BLOCK * 32;

    DataflowBuffer scaler(cb_scaler);
    scaler.reserve_back(1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scaler.get_write_ptr());
    for (uint32_t w = 0; w < 4 * FACE_U32; ++w) {
        sc[w] = (w % FACE_U32) < ROW_U32 ? ONE_PAIR : 0u;
    }
    scaler.push_back(1);

    if constexpr (SEG == 8) {
        DataflowBuffer mask(cb_mask);
        mask.reserve_back(4);
        volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask.get_write_ptr());
        for (uint32_t b = 0; b < 4; ++b) {
            for (uint32_t face = 0; face < 4; ++face) {
                for (uint32_t w = 0; w < FACE_U32; ++w) {
                    const uint32_t col = (face % 2) * 16 + 2 * (w % ROW_U32);
                    m[(b * 4 + face) * FACE_U32 + w] = col / 8 == b ? 0u : NEGINF_PAIR;
                }
            }
        }
        mask.push_back(4);
    }

    const auto src = TensorAccessor(src_args, src_addr);
    const auto ids = TensorAccessor(ids_args, ids_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t pin_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t ids_l1 = pin_l1 + 128;
    volatile tt_l1_ptr uint32_t* id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    if constexpr (BOUND_MODE != 0) {
        const auto gpin = TensorAccessor(gpin_args, gpin_addr);
        noc_async_read(gpin.get_noc_addr(0, 0), pin_l1, BOUND_MODE == 2 ? 128 : 32);
        noc_async_read_barrier();
    }
    DataflowBuffer rm(cb_rm);
    for (uint32_t row = row_start; row < row_start + row_count; ++row) {
        uint32_t newest = 0xFFFFFFFFu;
        if constexpr (BOUND_MODE == 2) {
            newest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pin_l1)[row];
        } else if constexpr (BOUND_MODE == 1) {
            newest = gpin_base + reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pin_l1)[0] + row;
        }
        const uint64_t row_noc = src.get_noc_addr(row, 0);
        for (uint32_t c = chunk_first; c < chunk_first + chunk_count; ++c) {
            const uint32_t r0 = c * CHUNK_RUNS;
            const uint32_t n = K - r0 < CHUNK_RUNS ? K - r0 : CHUNK_RUNS;
            noc_async_read(ids.get_noc_addr(row, r0 * 4), ids_l1, (n * 4 + 15) & ~15u);
            rm.reserve_back(BLOCK);
            const uint32_t l1 = rm.get_write_ptr();
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
            noc_async_read_barrier();
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t s = id[j];
                if (s < nruns) {
                    noc_async_read(row_noc + s * RUN_BYTES, l1 + j * RUN_BYTES, RUN_BYTES);
                } else {
                    for (uint32_t w = 0; w < RUN_U32; ++w) {
                        dst[j * RUN_U32 + w] = NEGINF_PAIR;
                    }
                }
            }
            for (uint32_t w = n * RUN_U32; w < CHUNK_RUNS * RUN_U32; ++w) {
                dst[w] = NEGINF_PAIR;  // segmax_reader's pad past the row's K runs
            }
            noc_async_read_barrier();
            if constexpr (BOUND_MODE != 0) {
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t s = id[j];
                    const uint32_t col0 = s * RUN_ELEMS;
                    if (s >= nruns || col0 + RUN_ELEMS - 1 <= newest) {
                        continue;
                    }
                    for (uint32_t w = 0; w < RUN_U32; ++w) {
                        const uint32_t col = col0 + 2 * w;
                        const uint32_t v = dst[j * RUN_U32 + w];
                        dst[j * RUN_U32 + w] = col > newest       ? NEGINF_PAIR
                                               : col + 1 > newest ? ((v & 0xFFFFu) | NEGINF_HIGH)
                                                                  : v;
                    }
                }
            }
            rm.push_back(BLOCK);
        }
    }
}
