// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Page copy of the DeepSeek-V4.1 decode pool's bfp8 index-key join (tt/v41/pool.py copy_pages,
// join_bfp8_keys): for the groups [first, first + count) of this core, copy pages g * PPG .. g * PPG + PPG - 1 of
// ``src`` to pages dst_page + the same of ``dst`` unless idx[row0 + g * RPG] is SENTINEL (the join's comp index: the
// slot's rank gets its rows, every other rank the sentinel). ``src`` and ``dst`` DRAM-interleaved tensors of
// PAGE_BYTES pages (bfloat8_b tiles); ``idx`` one uint32 row-major page. Data movement only.
//
// LPC > 0 (V41_POOL_SPLIT=...,agpg):
// ``src`` is uint32 tiles of 4 KB holding the bfp8 pages packed end to end, LPC pages a column in
// T tiles a column: page j is read from byte (j / LPC) * T * 4096 + (j % LPC) * PAGE_BYTES of the tiles' stream, in
// up to two pieces where it crosses a tile (every piece 64-byte aligned: PAGE_BYTES is 17 lines). LPC 0: as before.
//
// compile_time_args = [cb_scratch, PAGE_BYTES, PPG, RPG, TensorAccessorArgs(src)..., TensorAccessorArgs(dst)...,
//                      TensorAccessorArgs(idx)..., LPC, T]
// runtime args      = [src_addr, dst_addr, idx_addr, dst_page, row0, first, count]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t idx_addr = get_arg_val<uint32_t>(2);
    const uint32_t dst_page = get_arg_val<uint32_t>(3);
    const uint32_t row0 = get_arg_val<uint32_t>(4);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t PAGE_BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t PPG = get_compile_time_arg_val(2);  // pages a group (4: a tile row of [rows, 128]; 1: a page)
    constexpr uint32_t RPG = get_compile_time_arg_val(3);  // rows a group (32 or 8)
    constexpr auto src_args = TensorAccessorArgs<4>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    constexpr uint32_t LPC = get_compile_time_arg_val(idx_args.next_compile_time_args_offset());
    constexpr uint32_t T = get_compile_time_arg_val(idx_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t PACK = 4096;
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
    constexpr uint32_t BATCH = 8 / PPG;  // groups in flight: eight pages of L1
    static_assert(PPG == 1 || PPG == 4);

    if (count == 0) {
        return;
    }
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t line_l1 = (scratch.get_write_ptr() + 63) & ~63u;  // one 64-byte line of the index
    const uint32_t pages_l1 = line_l1 + 64;
    volatile tt_l1_ptr uint32_t* line = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line_l1);

    uint32_t cur_line = 0xFFFFFFFFu;
    for (uint32_t g0 = first; g0 < first + count; g0 += BATCH) {
        const uint32_t g1 = g0 + BATCH < first + count ? g0 + BATCH : first + count;
        uint32_t live[BATCH];
        uint32_t n_live = 0;
        for (uint32_t g = g0; g < g1; ++g) {
            const uint32_t e = row0 + g * RPG;  // the group's first row: its comp entry
            if (e / 16 != cur_line) {           // a DRAM read starts 64-byte aligned: the entry's line
                noc_async_read(idx.get_noc_addr(0, (e / 16) * 64), line_l1, 64);
                noc_async_read_barrier();
                cur_line = e / 16;
            }
            if (line[e % 16] == SENTINEL) {
                continue;
            }
            for (uint32_t p = 0; p < PPG; ++p) {
                const uint32_t l1 = pages_l1 + (n_live * PPG + p) * PAGE_BYTES;
                if constexpr (LPC > 0) {
                    const uint32_t j = g * PPG + p;
                    const uint32_t b = (j / LPC) * T * PACK + (j % LPC) * PAGE_BYTES;
                    const uint32_t o = b % PACK;
                    const uint32_t n0 = PACK - o < PAGE_BYTES ? PACK - o : PAGE_BYTES;
                    noc_async_read(src.get_noc_addr(b / PACK, o), l1, n0);
                    if (n0 < PAGE_BYTES) {
                        noc_async_read(src.get_noc_addr(b / PACK + 1, 0), l1 + n0, PAGE_BYTES - n0);
                    }
                } else {
                    noc_async_read(src.get_noc_addr(g * PPG + p, 0), l1, PAGE_BYTES);
                }
            }
            live[n_live++] = g;
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n_live; ++k) {
            for (uint32_t p = 0; p < PPG; ++p) {
                noc_async_write(
                    pages_l1 + (k * PPG + p) * PAGE_BYTES,
                    dst.get_noc_addr(dst_page + live[k] * PPG + p, 0),
                    PAGE_BYTES);
            }
        }
        noc_async_write_barrier();
    }
}
