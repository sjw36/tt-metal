// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_IXL=lm (tt/v41/
// indexer_kernels.py sq_scores with ``maxima``): ixl_sq_writer.cpp for the blocked dealing of ixf_sqm_reader.cpp
// (block b of 32 key tiles to part b % P), writing besides the score the superblock maxima the candidate source's
// first selection level reads, as segment_max(score, 32, pin, 0, 0xFFFFFFFF, bound=True) writes them: output t of row
// u is the max of score row u's 32 columns of tile t, +inf at the pinned tile (newest[u] / 32, when the pin is not the
// sentinel and falls in the slot), -inf after it (the bound) and past the TT tiles (round_up(TT, 32) outputs). The
// part writes the 32 maxima of each of its blocks as one 64-byte row piece, every block it owns whether or not the
// bound left any of its tiles scored. The max is taken over the bf16 bit patterns in float order (the RISC-V's: a
// value v ranks by ~v if negative, v | 0x8000 if not; so -0 < +0).
//
// compile_time_args = [cb_out, cb_scratch, TT, PIN_ROWS, TensorAccessorArgs(out)..., TensorAccessorArgs(pin)...,
//                      TensorAccessorArgs(maxima)...]
// runtime args      = [out_addr, pin_addr, user, part, parts, maxima_addr]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

static inline uint32_t rank16(uint32_t v) { return (v & 0x8000u) ? (~v & 0xFFFFu) : (v | 0x8000u); }

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t pin_addr = get_arg_val<uint32_t>(1);
    const uint32_t user = get_arg_val<uint32_t>(2);
    const uint32_t part = get_arg_val<uint32_t>(3);
    const uint32_t parts = get_arg_val<uint32_t>(4);
    const uint32_t max_addr = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(1);
    constexpr uint32_t TT = get_compile_time_arg_val(2);
    constexpr uint32_t PIN_ROWS = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto pin_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto max_args = TensorAccessorArgs<pin_args.next_compile_time_args_offset()>();
    constexpr uint32_t FACE1_U32 = 16 * 16 / 2;
    constexpr uint32_t SLOTS = 8;
    constexpr uint32_t NB = (TT + 31) / 32;
    constexpr uint16_t POS_INF = 0x7F80;
    constexpr uint16_t NEG_INF = 0xFF80;
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;

    const auto out = TensorAccessor(out_args, out_addr);
    const auto pin = TensorAccessor(pin_args, pin_addr);
    const auto mx = TensorAccessor(max_args, max_addr);
    DataflowBuffer res(cb_out);
    DataflowBuffer scratch(cb_scratch);
    // pin page (128) | SLOTS score rows of 64 bytes | two maxima pieces of 64 bytes
    const uint32_t base_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    noc_async_read(pin.get_noc_addr(0, 0), base_l1, PIN_ROWS * 4);
    noc_async_read_barrier();
    const uint32_t newest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1)[user];
    constexpr uint32_t K_LEN = TT * 32;
    uint32_t tiles = TT;
    if (newest <= K_LEN - 1) {
        const uint32_t t = (newest + 1 + 31) / 32;
        tiles = t < TT ? t : TT;
    }
    // segment_max's pin: e = newest (pin_base 0, mask all ones); none for the sentinel or e / 32 >= TT
    const uint32_t pin_t = newest != SENTINEL && newest / 32 < TT ? newest / 32 : SENTINEL;
    const uint32_t rows_l1 = base_l1 + 128;
    const uint32_t max_l1 = rows_l1 + SLOTS * 64;
    uint32_t i = 0;
    uint32_t piece = 0;
    for (uint32_t b = part; b < NB; b += parts) {
        volatile tt_l1_ptr uint16_t* m = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(max_l1 + (piece % 2) * 64);
        if (piece % 2 == 0 && piece > 0) {
            noc_async_write_barrier();  // both pieces (and the score rows) have left L1
        }
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t t = 32 * b + c;
            uint16_t v = NEG_INF;
            if (t < tiles) {
                const uint32_t slot = i % SLOTS;
                if (slot == 0) {
                    noc_async_writes_flushed();
                }
                res.wait_front(1);
                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res.get_read_ptr());
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1 + slot * 64);
                uint32_t best = 0;  // 0: the rank of 0xFFFF (a NaN) alone, below every value
                uint32_t best_v = NEG_INF;
                for (uint32_t x = 0; x < 8; ++x) {
                    const uint32_t a = src[x];
                    const uint32_t z = src[FACE1_U32 + x];
                    dst[x] = a;
                    dst[8 + x] = z;
                    const uint32_t vals[4] = {a & 0xFFFFu, a >> 16, z & 0xFFFFu, z >> 16};
                    for (uint32_t e = 0; e < 4; ++e) {
                        const uint32_t r = rank16(vals[e]);
                        if (r > best) {
                            best = r;
                            best_v = vals[e];
                        }
                    }
                }
                res.pop_front(1);
                noc_async_write(rows_l1 + slot * 64, out.get_noc_addr(user, t * 64), 64);
                ++i;
                v = static_cast<uint16_t>(best_v);
                if (t == pin_t) {
                    v = POS_INF;
                }
            } else if (t == pin_t) {
                v = POS_INF;  // not reached: the pinned tile is scored
            }
            m[c] = v;
        }
        noc_async_write(max_l1 + (piece % 2) * 64, mx.get_noc_addr(user, b * 64), 64);
        ++piece;
    }
    noc_async_write_barrier();
}
