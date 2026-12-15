// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The pool split's owner gather (V41_POOL_SPLIT=index,kv; tt/v41/pool_split.py stage_rows): for the selections i in
// [first, first + count) of user USER (row USER of ``sel``, [1, 1, ROWS, K] uint32 row-major, one page a row), copy
// the bfp8 half-tile row base + sel[i] of ``kv`` (sparse_sdpa's BFP8_ROWS cache: row r is the 32 exponent bytes at
// 32 * (r % 2) and the 512 mantissa bytes at 64 + 512 * (r % 2) of tile r / 2) to row i of ``out`` (the same form),
// skipping the sentinel. Each chip of the mesh runs its own program (its user, its base). The reads and writes are
// scatter_rows.cpp's mode 3 (a DRAM read starts 64-byte aligned: the tile's exponent line and the row's mantissas;
// writes 16-byte aligned). Data movement only.
//
// PACK > 0 (V41_POOL_SPLIT=...,agpg): ``out`` is uint32 tiles of PACK
// bytes holding the bfp8 pages packed end to end (page q at byte q * 1088 of the tiles' stream): each write goes to its
// stream position, in two pieces where it crosses a tile (every piece 64-byte aligned, 1,088 being 17 lines).
//
// compile_time_args = [cb_scratch, K, TensorAccessorArgs(kv)..., TensorAccessorArgs(sel)..., TensorAccessorArgs(out)...,
//                      PACK]
// runtime args      = [kv_addr, sel_addr, out_addr, user, base, first, count]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t kv_addr = get_arg_val<uint32_t>(0);
    const uint32_t sel_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t user = get_arg_val<uint32_t>(3);
    const uint32_t base = get_arg_val<uint32_t>(4);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr auto kv_args = TensorAccessorArgs<2>();
    constexpr auto sel_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();
    constexpr uint32_t PACK = get_compile_time_arg_val(out_args.next_compile_time_args_offset());
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
    constexpr uint32_t SEL_BYTES = (K * 4 + 63) & ~63u;

    if (count == 0) {
        return;
    }
    const auto kv = TensorAccessor(kv_args, kv_addr);
    const auto sel = TensorAccessor(sel_args, sel_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t sel_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t row_l1[2] = {sel_l1 + SEL_BYTES, sel_l1 + SEL_BYTES + 576 + 64};
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sel_l1);

    noc_async_read(sel.get_noc_addr(user, 0), sel_l1, K * 4);
    noc_async_read_barrier();
    uint32_t b = 0;
    for (uint32_t i = first; i < first + count; ++i) {
        const uint32_t s = ids[i];
        if (s == SENTINEL) {
            continue;
        }
        const uint32_t r = base + s;
        const uint32_t l1 = row_l1[b];
        noc_async_writes_flushed();  // this buffer's last writes have left L1
        noc_async_read(kv.get_noc_addr(r / 2, 0), l1, 64);
        noc_async_read(kv.get_noc_addr(r / 2, 64 + (r % 2) * 512), l1 + 64, 512);
        noc_async_read_barrier();
        if constexpr (PACK > 0) {
            // the stream bytes of page i / 2: the exponent line never crosses a tile, the mantissas may
            const uint32_t b = (i / 2) * 1088;
            const uint32_t e = b + (i % 2) * 32;
            noc_async_write(l1 + (r % 2) * 32, out.get_noc_addr(e / PACK, e % PACK), 32);
            const uint32_t m = b + 64 + (i % 2) * 512;
            const uint32_t o = m % PACK;
            const uint32_t n0 = PACK - o < 512 ? PACK - o : 512;
            noc_async_write(l1 + 64, out.get_noc_addr(m / PACK, o), n0);
            if (n0 < 512) {
                noc_async_write(l1 + 64 + n0, out.get_noc_addr(m / PACK + 1, 0), 512 - n0);
            }
        } else {
            noc_async_write(l1 + (r % 2) * 32, out.get_noc_addr(i / 2, (i % 2) * 32), 32);
            noc_async_write(l1 + 64, out.get_noc_addr(i / 2, 64 + (i % 2) * 512), 512);
        }
        b ^= 1;
    }
    noc_async_write_barrier();
}
