// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the decode router's top-k (tt/v41/sk_moe.py SkTopk), replacing
// moe_grouped_topk (one expert group) on the 64-row MoE tile whose rows 32 to 63 repeat 0 to 31. Three roles:
//
// * column core n (NC of them): reads logits tile (0, n) and bias tile (0, n) for the compute kernel, which leaves
//   the unbiased scores in cb_u and the biased keys in cb_b (fp32); its writer (sk_topk_sig.cpp) then counts
//   SEM_COL up on every row core.
// * row core r (32): once all NC column tiles are in, reads row r of every column core's cb_u and cb_b (two 64-byte
//   face rows a tile), takes the top K of the keys truncated to TF32 (moe_grouped_topk's sort keys, unpacked
//   through SrcA), ties to the lower expert index (its stable engine), weights the unbiased scores
//   w = s / (sum + 1e-20) * ROUTE_SCALE in fp32, rounds them to bf16 and writes the row (K bf16 weights, K uint16
//   indices) into the out core's staging areas, then counts SEM_ROW up there.
// * the out core: once the 32 rows are in, writes the weights row-major (row p from staging row p % 32) and the
//   two uint16 index tiles, a row past the padding config's real count (right padding) given the sentinel E.
//
// compile_time_args = [cb_l, cb_bias, cb_u, cb_b, cb_stage, cb_tiles, NC, K, E, ROUTE_SCALE bits, ROWS,
//                      TensorAccessorArgs(logits, bias, weights, indices, padding)...]
// runtime args      = [role (0 col, 1 row, 2 out, 3 idle), n or r, logits, bias, weights, indices, padding (0:
//                      none), out_nx, out_ny, col noc x * NC, col noc y * NC]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t SEM_COL = 0, SEM_ROW = 1;

static inline uint32_t key_of(uint32_t bits) {
    const uint32_t t = bits & 0xFFFFE000u;  // TF32
    return (t & 0x80000000u) ? ~t : (t | 0x80000000u);
}

static inline float as_float(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = u;
    return v.f;
}

static inline uint32_t as_bits(float f) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    return v.u;
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t idx = get_arg_val<uint32_t>(1);
    const uint32_t logits_addr = get_arg_val<uint32_t>(2);
    const uint32_t bias_addr = get_arg_val<uint32_t>(3);
    const uint32_t weights_addr = get_arg_val<uint32_t>(4);
    const uint32_t indices_addr = get_arg_val<uint32_t>(5);
    const uint32_t padding_addr = get_arg_val<uint32_t>(6);
    const uint32_t out_nx = get_arg_val<uint32_t>(7);
    const uint32_t out_ny = get_arg_val<uint32_t>(8);
    constexpr uint32_t COLS = 9;

    constexpr uint32_t cb_l = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(1);
    constexpr uint32_t cb_u = get_compile_time_arg_val(2);
    constexpr uint32_t cb_b = get_compile_time_arg_val(3);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(4);
    constexpr uint32_t cb_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t NC = get_compile_time_arg_val(6);
    constexpr uint32_t K = get_compile_time_arg_val(7);
    constexpr uint32_t E = get_compile_time_arg_val(8);
    constexpr uint32_t ROUTE_SCALE = get_compile_time_arg_val(9);
    constexpr uint32_t ROWS = get_compile_time_arg_val(10);  // the MoE tile's rows (64): rows 32.. repeat 0..
    constexpr auto logits_args = TensorAccessorArgs<11>();
    constexpr auto bias_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto weights_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    constexpr auto indices_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
    constexpr auto padding_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    constexpr uint32_t F_TILE = 4096, X_TILE = 2048, U16_TILE = 2048;
    static_assert(K <= 16, "a staging row is 32 bytes of weights and 32 of indices");
    static_assert(NC * 32 == E, "the column tiles cover the experts");

    if (role == 0) {  // a column core
        const auto logits = TensorAccessor(logits_args, logits_addr, X_TILE);
        const auto bias = TensorAccessor(bias_args, bias_addr, X_TILE);
        DataflowBuffer lb(cb_l), bb(cb_bias);
        lb.reserve_back(1);
        bb.reserve_back(1);
        noc_async_read(logits.get_noc_addr(idx), lb.get_write_ptr(), X_TILE);
        noc_async_read(bias.get_noc_addr(idx), bb.get_write_ptr(), X_TILE);
        noc_async_read_barrier();
        lb.push_back(1);
        bb.push_back(1);
        return;
    }
    DataflowBuffer stage(cb_stage);
    // staging on the out core, a 64-byte row each of the 32: weights at byte 0, indices at byte 32
    const uint32_t stage_l1 = stage.get_write_ptr();
    uint32_t num_real = 0xFFFFFFFFu;
    auto read_padding = [&]() {
        if (padding_addr != 0) {
            const auto padding = TensorAccessor(padding_args, padding_addr);
            DataflowBuffer tl(cb_tiles);
            const uint32_t scratch = tl.get_write_ptr() + 2 * U16_TILE;
            noc_async_read(padding.get_noc_addr(0), scratch, 8);
            noc_async_read_barrier();
            num_real = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[0];
        }
    };

    if (role == 1) {  // row core r
        const uint32_t r = idx;
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_COL)), NC);
        DataflowBuffer ub(cb_u), kb(cb_b), tl(cb_tiles);
        const uint32_t u_l1 = ub.get_write_ptr(), b_l1 = kb.get_write_ptr();  // the same on every core
        const uint32_t row_u = tl.get_write_ptr(), row_b = row_u + E * 4;
        const uint32_t f0 = (r >> 4) * 2, off = (r & 15) * 64;
        for (uint32_t n = 0; n < NC; ++n) {
            const uint32_t cx = get_arg_val<uint32_t>(COLS + n), cy = get_arg_val<uint32_t>(COLS + NC + n);
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t src = (f0 + h) * 1024 + off;
                noc_async_read(get_noc_addr(cx, cy, u_l1 + src), row_u + (n * 32 + h * 16) * 4, 64);
                noc_async_read(get_noc_addr(cx, cy, b_l1 + src), row_b + (n * 32 + h * 16) * 4, 64);
            }
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* su = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_u);
        volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_b);
        uint32_t best_k[K], best_i[K];
        for (uint32_t j = 0; j < K; ++j) {
            best_k[j] = 0;
            best_i[j] = E;
        }
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t k = key_of(sb[e]);
            if (best_i[K - 1] != E && k <= best_k[K - 1]) {
                continue;
            }
            uint32_t j = K - 1;
            while (j > 0 && (best_i[j - 1] == E || k > best_k[j - 1])) {
                best_k[j] = best_k[j - 1];
                best_i[j] = best_i[j - 1];
                --j;
            }
            best_k[j] = k;
            best_i[j] = e;
        }
        float s[K];
        float sum = 0.0f;
        for (uint32_t j = 0; j < K; ++j) {
            s[j] = as_float(su[best_i[j]]);
            sum += s[j];
        }
        const float scale = as_float(ROUTE_SCALE);
        const float denom = sum + 1e-20f;
        volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_u);  // reused
        for (uint32_t j = 0; j < 32; ++j) {
            row[j] = 0;
        }
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t w = as_bits((s[j] / denom) * scale);
            row[j] = (uint16_t)((w + 0x7FFFu + ((w >> 16) & 1u)) >> 16);  // round to nearest even
            row[16 + j] = (uint16_t)best_i[j];
        }
        const uint64_t dst = get_noc_addr(out_nx, out_ny, stage_l1 + r * 64);
        noc_async_write(row_u, dst, 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(out_nx, out_ny, get_semaphore(SEM_ROW)), 1);
        noc_async_atomic_barrier();
        return;
    }
    if (role != 2) {
        return;
    }
    // the out core
    read_padding();
    DataflowBuffer tl(cb_tiles);
    const uint32_t tiles = tl.get_write_ptr();
    const uint64_t zeros = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < 2 * U16_TILE; o += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, tiles + o, MEM_ZEROS_SIZE < 2 * U16_TILE - o ? MEM_ZEROS_SIZE : 2 * U16_TILE - o);
    }
    noc_async_read_barrier();
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW)), 32);
    const auto weights = TensorAccessor(weights_args, weights_addr);
    const auto indices = TensorAccessor(indices_args, indices_addr, U16_TILE);
    volatile tt_l1_ptr uint16_t* st = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage_l1);
    volatile tt_l1_ptr uint16_t* ti = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles);
    for (uint32_t p = 0; p < ROWS; ++p) {
        const uint32_t r = p & 31;
        noc_async_write(stage_l1 + r * 64, weights.get_noc_addr(p), K * 2);
        const bool real = p < num_real;
        volatile tt_l1_ptr uint16_t* d = ti + (p >> 5) * (U16_TILE / 2) + ((r >> 4) * 2) * 256 + (r & 15) * 16;
        for (uint32_t j = 0; j < K; ++j) {
            d[j] = real ? st[r * 32 + 16 + j] : (uint16_t)E;
        }
    }
    for (uint32_t t = 0; t < ROWS / 32; ++t) {
        noc_async_write(tiles + t * U16_TILE, indices.get_noc_addr(t), U16_TILE);
    }
    noc_async_write_barrier();
}
