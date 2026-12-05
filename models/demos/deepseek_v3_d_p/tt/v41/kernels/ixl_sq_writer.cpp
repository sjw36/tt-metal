// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the one-row dense index score (V41_IXL=sq;
// ixl_sq_reader.cpp): for the part's key tiles (the reader's round-robin under the same bound), row 0 of each O tile
// (faces 0 and 1, row 0: 32 bf16) to row u of the score [U, T * 32] (bf16 row-major) at column 32 t. Columns of tiles
// past the bound are not written (score_rr leaves them as well).
//
// compile_time_args = [cb_out, cb_scratch, TT, PIN_ROWS, TensorAccessorArgs(out)..., TensorAccessorArgs(pin)...]
// runtime args      = [out_addr, pin_addr, user, part, parts]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t pin_addr = get_arg_val<uint32_t>(1);
    const uint32_t user = get_arg_val<uint32_t>(2);
    const uint32_t part = get_arg_val<uint32_t>(3);
    const uint32_t parts = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(1);
    constexpr uint32_t TT = get_compile_time_arg_val(2);
    constexpr uint32_t PIN_ROWS = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto pin_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t FACE1_U32 = 16 * 16 / 2;
    constexpr uint32_t SLOTS = 8;

    const auto out = TensorAccessor(out_args, out_addr);
    const auto pin = TensorAccessor(pin_args, pin_addr);
    DataflowBuffer res(cb_out);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t base_l1 = (scratch.get_write_ptr() + 63) & ~63u;  // pin page (128) | SLOTS rows of 64 bytes
    noc_async_read(pin.get_noc_addr(0, 0), base_l1, PIN_ROWS * 4);
    noc_async_read_barrier();
    const uint32_t newest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1)[user];
    constexpr uint32_t K_LEN = TT * 32;
    uint32_t tiles = TT;
    if (newest <= K_LEN - 1) {
        const uint32_t t = (newest + 1 + 31) / 32;
        tiles = t < TT ? t : TT;
    }
    const uint32_t count = tiles > part ? (tiles - 1 - part) / parts + 1 : 0;
    const uint32_t rows_l1 = base_l1 + 128;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t t = part + i * parts;
        const uint32_t slot = i % SLOTS;
        if (slot == 0) {
            noc_async_write_barrier();  // the previous round of rows has left L1
        }
        res.wait_front(1);
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res.get_read_ptr());
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1 + slot * 64);
        for (uint32_t x = 0; x < 8; ++x) {
            dst[x] = src[x];
            dst[8 + x] = src[FACE1_U32 + x];
        }
        res.pop_front(1);
        noc_async_write(rows_l1 + slot * 64, out.get_noc_addr(user, t * 64), 64);
    }
    noc_async_write_barrier();
}
