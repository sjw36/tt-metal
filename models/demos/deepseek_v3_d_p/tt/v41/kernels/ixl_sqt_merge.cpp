// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The two-stage top-k's data movement (V41_IXL=topk;
// tt/v41/indexer_kernels.py sq_topk).
//   MODE 0 (gather): a RISC-V owns sub-row r = u * P + p: vals[u, p * K + j] = split[r, idx1[r, j]] for j < K (the
//                    first stage's picks' scores, laid out as the second stage's row of P * K candidates);
//   MODE 1 (map):    a RISC-V owns columns [c0, c1) of output row u: c = pos2[u, j], p = c / K,
//                    g = p * WP + idx1[u * P + p, c % K]; out = SENTINEL if the user's pin is the sentinel or g is past
//                    its newest key, else g; rows u >= U are SENTINEL (the decode tile's pad rows).
// Data movement and integer arithmetic only.
//
// compile_time_args = [cb_scratch, MODE, P, K, WP, TensorAccessorArgs(a)..., TensorAccessorArgs(b)...,
//                      TensorAccessorArgs(out)..., TensorAccessorArgs(pin)...]
// runtime args      = [a_addr, b_addr, out_addr, pin_addr, row, c0, c1, users]
//   MODE 0: a = split [U * P, WP] bf16, b = idx1 [U * P, K] uint32, out = vals [U, P * K] bf16, row = r
//   MODE 1: a = pos2 [U, K] uint32, b = idx1, out [ROWS, K] uint32, row = u

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t pin_addr = get_arg_val<uint32_t>(3);
    const uint32_t row = get_arg_val<uint32_t>(4);
    const uint32_t c0 = get_arg_val<uint32_t>(5);
    const uint32_t c1 = get_arg_val<uint32_t>(6);
    const uint32_t users = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t WP = get_compile_time_arg_val(4);
    constexpr auto a_args = TensorAccessorArgs<5>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto pin_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;

    if (c1 <= c0) {
        return;
    }
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t s0 = (scratch.get_write_ptr() + 63) & ~63u;

    if constexpr (MODE == 0) {
        // s0: the sub-row (WP bf16) | the picks (K uint32) | the values (K bf16)
        const uint32_t idx_l1 = s0 + ((WP * 2 + 63) & ~63u);
        const uint32_t val_l1 = idx_l1 + K * 4;
        noc_async_read(a.get_noc_addr(row, 0), s0, WP * 2);
        noc_async_read(b.get_noc_addr(row, 0), idx_l1, K * 4);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* sub = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s0);
        volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
        volatile tt_l1_ptr uint16_t* val = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(val_l1);
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t x = idx[j];
            val[j] = x < WP ? sub[x] : 0xFF80;
        }
        const uint32_t u = row / P, p = row % P;
        noc_async_write(val_l1, out.get_noc_addr(u, p * K * 2), K * 2);
    } else {
        // s0: pin page (128) | pos2 range (K uint32) | idx1 rows of the user (P * K uint32) | out range (K uint32)
        const uint32_t pos_l1 = s0 + 128;
        const uint32_t idx_l1 = pos_l1 + K * 4;
        const uint32_t out_l1 = idx_l1 + P * K * 4;
        const uint32_t n = c1 - c0;
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
        if (row >= users) {
            for (uint32_t j = 0; j < n; ++j) {
                o[j] = SENTINEL;
            }
        } else {
            const auto pin = TensorAccessor(pin_args, pin_addr);
            noc_async_read(pin.get_noc_addr(0, 0), s0, 128);
            noc_async_read(a.get_noc_addr(row, c0 * 4), pos_l1, (n * 4 + 15) & ~15u);
            for (uint32_t p = 0; p < P; ++p) {
                noc_async_read(b.get_noc_addr(row * P + p, 0), idx_l1 + p * K * 4, K * 4);
            }
            noc_async_read_barrier();
            const uint32_t newest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s0)[row];
            volatile tt_l1_ptr uint32_t* pos = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos_l1);
            volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t c = pos[j];
                uint32_t g = SENTINEL;
                if (c < P * K) {
                    const uint32_t p = c / K;
                    const uint32_t x = idx[p * K + c % K];
                    if (x < WP) {
                        g = p * WP + x;
                    }
                }
                o[j] = (newest == SENTINEL || g == SENTINEL || g > newest) ? SENTINEL : g;
            }
        }
        noc_async_write(out_l1, out.get_noc_addr(row, c0 * 4), n * 4);
    }
    noc_async_write_barrier();
}
