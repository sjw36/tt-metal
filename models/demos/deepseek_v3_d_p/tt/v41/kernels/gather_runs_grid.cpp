// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gather_runs.cpp's output, written by many cores (V41_IXL=gather;
// tt/v41/indexer_kernels.py gather_runs_grid):
//   out[i, r * RUN : (r + 1) * RUN] = src[i, ids[i, r] * RUN : (ids[i, r] + 1) * RUN]   (-inf if ids[i, r] >= nruns)
// with gather_runs.cpp's bound rules (BOUND 0 none, 1 the per-chip query_first page, 2 the decode tile's per-row pin
// page): the elements of a gathered run past the row's newest element are -inf.
//
// gather_runs.cpp gives a row to one RISC-V, which streams the whole source row through L1 and copies every run word
// by word: one row of K = 2048 superblock runs costs ~400 us at the decode's 4 rows a stage.
// Here a RISC-V owns a range of runs [r0, r1) of one row (r0 a multiple of 16, so the ids and the output range are
// 64-byte aligned): it reads its ids, reads each named run straight from DRAM into its output slot (a 64-byte run is
// one aligned NoC read; a 16-byte run is read as its aligned 64-byte line into a staging slot and its four words
// copied), writes -inf for an id past the row, applies the bound to the runs that pass the row's newest element, and
// writes its output range once. Every output word is the one gather_runs.cpp writes: bit-identical by construction.
//
// compile_time_args = [cb_scratch, RUN_BYTES, K, BOUND, MAX_RUNS, TensorAccessorArgs(src)...,
//                      TensorAccessorArgs(ids)..., TensorAccessorArgs(out)..., TensorAccessorArgs(pin)...]
// runtime args      = [src_addr, ids_addr, out_addr, row, r0, r1, nruns, pin_addr, pin_base]   (r1 == r0: idle)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t ids_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t r0 = get_arg_val<uint32_t>(4);
    const uint32_t r1 = get_arg_val<uint32_t>(5);
    const uint32_t nruns = get_arg_val<uint32_t>(6);
    const uint32_t pin_addr = get_arg_val<uint32_t>(7);
    const uint32_t pin_base = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t RUN_BYTES = get_compile_time_arg_val(1);  // 16 or 64
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr uint32_t BOUND_MODE = get_compile_time_arg_val(3);  // 0 none, 1 query_first page, 2 per-row page
    constexpr uint32_t MAX_RUNS = get_compile_time_arg_val(4);    // the largest r1 - r0 of the program
    constexpr bool BOUND = BOUND_MODE != 0;
    constexpr uint32_t PIN_BYTES = 128;
    constexpr auto src_args = TensorAccessorArgs<5>();
    constexpr auto ids_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto pin_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t RUN_U32 = RUN_BYTES / 4;
    constexpr uint32_t RUN_ELEMS = RUN_BYTES / 2;
    constexpr uint32_t LINE = 64;  // a DRAM read line
    constexpr uint32_t NEGINF_PAIR = 0xFF80FF80u;
    constexpr uint32_t NEGINF_HIGH = 0xFF800000u;
    static_assert(RUN_BYTES == 16 || RUN_BYTES == 64, "runs of 8 or 32 bf16");

    if (r1 <= r0) {
        return;
    }
    const uint32_t n = r1 - r0;
    const auto src = TensorAccessor(src_args, src_addr);
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto out = TensorAccessor(out_args, out_addr);

    // scratch (64-byte aligned): pin page (PIN_BYTES) | ids (MAX_RUNS * 4, rounded to 64) | output (MAX_RUNS *
    // RUN_BYTES, rounded to 64) | staging lines (16-byte runs: MAX_RUNS * 64)
    DataflowBuffer scratch(cb_scratch);
    const uint32_t pin_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t ids_l1 = pin_l1 + PIN_BYTES;
    const uint32_t out_l1 = ids_l1 + ((MAX_RUNS * 4 + 63) & ~63u);
    const uint32_t stage_l1 = out_l1 + ((MAX_RUNS * RUN_BYTES + 63) & ~63u);
    volatile tt_l1_ptr uint32_t* id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);

    uint32_t newest = 0xFFFFFFFFu;
    if constexpr (BOUND) {
        const auto pin = TensorAccessor(pin_args, pin_addr);
        noc_async_read(pin.get_noc_addr(0, 0), pin_l1, BOUND_MODE == 2 ? 128 : 32);
    }
    noc_async_read(ids.get_noc_addr(row, r0 * 4), ids_l1, ((n * 4 + 15) & ~15u));
    noc_async_read_barrier();
    if constexpr (BOUND_MODE == 2) {
        newest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pin_l1)[row];
    } else if constexpr (BOUND_MODE == 1) {
        newest = pin_base + reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pin_l1)[0] + row;
    }

    const uint64_t row_noc = src.get_noc_addr(row, 0);
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t c = id[j];
        if (c < nruns) {
            if constexpr (RUN_BYTES == LINE) {
                noc_async_read(row_noc + c * RUN_BYTES, out_l1 + j * RUN_BYTES, RUN_BYTES);
            } else {
                noc_async_read(row_noc + ((c * RUN_BYTES) & ~(LINE - 1)), stage_l1 + j * LINE, LINE);
            }
        } else {
            for (uint32_t w = 0; w < RUN_U32; ++w) {
                dst[j * RUN_U32 + w] = NEGINF_PAIR;
            }
        }
    }
    noc_async_read_barrier();

    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t c = id[j];
        if (c >= nruns) {
            continue;
        }
        if constexpr (RUN_BYTES != LINE) {
            volatile tt_l1_ptr uint32_t* line = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_l1 + j * LINE);
            const uint32_t from = ((c * RUN_BYTES) & (LINE - 1)) / 4;
            for (uint32_t w = 0; w < RUN_U32; ++w) {
                dst[j * RUN_U32 + w] = line[from + w];
            }
        }
        if constexpr (BOUND) {
            const uint32_t col0 = c * RUN_ELEMS;
            if (col0 + RUN_ELEMS - 1 > newest) {
                // the run straddles or passes the row's newest element: its later elements are not visible
                for (uint32_t w = 0; w < RUN_U32; ++w) {
                    const uint32_t col = col0 + 2 * w;  // the word's low half; its high half is col + 1
                    const uint32_t v = dst[j * RUN_U32 + w];
                    dst[j * RUN_U32 + w] = col > newest       ? NEGINF_PAIR
                                           : col + 1 > newest ? ((v & 0xFFFFu) | NEGINF_HIGH)
                                                              : v;
                }
            }
        }
    }
    noc_async_write(out_l1, out.get_noc_addr(row, r0 * RUN_BYTES), n * RUN_BYTES);
    noc_async_write_barrier();
}
