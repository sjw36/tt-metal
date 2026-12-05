// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the one-row dense score in the split layout of the two-stage top-k (V41_IXL=topk;
// tt/v41/indexer_kernels.py sq_topk):
// ixl_sq_writer.cpp's rows, each user's row cut into P sub-rows of WPT key tiles: key tile t of user u goes to row
// u * P + t / WPT, column 32 (t % WPT), as row 0 of its O tile; the elements past the user's newest key and every
// tile from the bound to the end of the last sub-row are written -inf, so an unbounded top-k of a sub-row selects
// exactly among the keys the bounded top-k of the row scans. The part's tiles are the reader's round-robin (part,
// part + parts, ...) over the P * WPT tiles of the split row: those below the bound come from compute in order, the
// rest are -inf.
//
// compile_time_args = [cb_out, cb_scratch, TT, PIN_ROWS, P, WPT, TensorAccessorArgs(out)..., TensorAccessorArgs(pin)...]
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
    constexpr uint32_t P = get_compile_time_arg_val(4);
    constexpr uint32_t WPT = get_compile_time_arg_val(5);
    constexpr auto out_args = TensorAccessorArgs<6>();
    constexpr auto pin_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t FACE1_U32 = 16 * 16 / 2;
    constexpr uint32_t SLOTS = 8;
    constexpr uint32_t NEGINF_PAIR = 0xFF80FF80u;
    constexpr uint16_t NEG_INF = 0xFF80;

    const auto out = TensorAccessor(out_args, out_addr);
    const auto pin = TensorAccessor(pin_args, pin_addr);
    DataflowBuffer res(cb_out);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t base_l1 = (scratch.get_write_ptr() + 63) & ~63u;  // pin page (128) | SLOTS rows of 64 bytes
    noc_async_read(pin.get_noc_addr(0, 0), base_l1, PIN_ROWS * 4);
    noc_async_read_barrier();
    const uint32_t newest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1)[user];
    constexpr uint32_t K_LEN = TT * 32;
    const bool bounded = newest <= K_LEN - 1;
    uint32_t tiles = TT;
    if (bounded) {
        const uint32_t t = (newest + 1 + 31) / 32;
        tiles = t < TT ? t : TT;
    }
    const uint32_t rows_l1 = base_l1 + 128;
    uint32_t i = 0;
    for (uint32_t t = part; t < P * WPT; t += parts, ++i) {
        const uint32_t slot = i % SLOTS;
        if (slot == 0) {
            noc_async_write_barrier();  // the previous round of rows has left L1
        }
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1 + slot * 64);
        if (t < tiles) {
            res.wait_front(1);
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res.get_read_ptr());
            for (uint32_t x = 0; x < 8; ++x) {
                dst[x] = src[x];
                dst[8 + x] = src[FACE1_U32 + x];
            }
            res.pop_front(1);
            if (bounded && t * 32 + 31 > newest) {
                volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rows_l1 + slot * 64);
                for (uint32_t c = 0; c < 32; ++c) {
                    if (t * 32 + c > newest) {
                        d16[c] = NEG_INF;
                    }
                }
            }
        } else {
            for (uint32_t x = 0; x < 16; ++x) {
                dst[x] = NEGINF_PAIR;
            }
        }
        noc_async_write(rows_l1 + slot * 64, out.get_noc_addr(user * P + t / WPT, (t % WPT) * 64), 64);
    }
    noc_async_write_barrier();
}
