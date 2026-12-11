// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_IXL=lm: ixl_sq_reader.cpp
// with the key tiles dealt to the parts in blocks of 32 (block b = tiles 32 b .. 32 b + 31 to part b % P, in order),
// so that each part's writer (ixf_sqm_writer.cpp) owns whole superblocks of the score and writes their maxima. Each
// tile's arithmetic is the same (the compute kernel does not know the dealing). The rest of this header is
// ixl_sq_reader.cpp's.
//
// Reader of the one-row dense index score (V41_IXL=sq;
// tt/v41/indexer_kernels.py sq_scores). The decode scores a dense index source
// once a user: score_rr computes all 32 tile rows (32 queries) against user u's keys and keeps row u. Here only
// user u's query is scored, its 32 heads as the rows of the Q tiles (candscore_compute.cpp's arithmetic: per head
// relu(q . k) rounded to bf16, the heads summed by W @ S in fp32), so 1/32 of the matmul work.
//
// A core owns part j of P of one user u: the user's key tiles j, j + P, j + 2P, ... below its bound (dealt
// round-robin, as score_rr deals its k units, so the bound shortens every part). The bound is the score's
// (ska_score_rr_reader.cpp's kv_len rule): newest = pin[u], visible keys newest + 1 rounded up to tiles and capped at
// the slot, or the whole slot when newest + 1 is not a valid length (the sentinel). It pushes: the part's tile count
// (a mailbox page, word 0), the user's query (q_rm row u: [32 heads, 128] row-major, 4 tile-sized pages), its head
// weights (w_rm row u as row 0 of a zero page), then 4 K tiles a key tile (index_k tiled [U, 1, T, 128]: no tilize).
//
// K_PAGE (V41_IXL=sq8): a key tile's bytes, 2,048 (bf16) or 1,088 (the bfp8
// store's bfloat8_b tiles, the same tile index); the compute's unpacker expands bfp8 itself.
//
// compile_time_args = [cb_qrm, cb_wrm, cb_k, cb_md, TT (key tiles a slot), PIN_ROWS, K_PAGE, TensorAccessorArgs(q)...,
//                      TensorAccessorArgs(w)..., TensorAccessorArgs(k)..., TensorAccessorArgs(pin)...]
// runtime args      = [q_addr, w_addr, k_addr, pin_addr, user, part, parts]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t k_addr = get_arg_val<uint32_t>(2);
    const uint32_t pin_addr = get_arg_val<uint32_t>(3);
    const uint32_t user = get_arg_val<uint32_t>(4);
    const uint32_t part = get_arg_val<uint32_t>(5);
    const uint32_t parts = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_qrm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wrm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_k = get_compile_time_arg_val(2);
    constexpr uint32_t cb_md = get_compile_time_arg_val(3);
    constexpr uint32_t TT = get_compile_time_arg_val(4);
    constexpr uint32_t PIN_ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t K_PAGE = get_compile_time_arg_val(6);
    constexpr auto q_args = TensorAccessorArgs<7>();
    constexpr auto w_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto pin_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE_BYTES = 32 * 32 * 2;
    constexpr uint32_t DIM_TILES = 4;

    const auto q = TensorAccessor(q_args, q_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    const auto k = TensorAccessor(k_args, k_addr);
    const auto pin = TensorAccessor(pin_args, pin_addr);
    DataflowBuffer md(cb_md);
    DataflowBuffer qrm(cb_qrm);
    DataflowBuffer wrm(cb_wrm);
    DataflowBuffer kt(cb_k);

    // the pin page through the mailbox's page, then the count into its word 0
    md.reserve_back(1);
    const uint32_t md_l1 = md.get_write_ptr();
    noc_async_read(pin.get_noc_addr(0, 0), md_l1, PIN_ROWS * 4);
    noc_async_read_barrier();
    const uint32_t newest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(md_l1)[user];
    constexpr uint32_t K_LEN = TT * 32;
    uint32_t tiles = TT;
    if (newest <= K_LEN - 1) {
        const uint32_t t = (newest + 1 + 31) / 32;
        tiles = t < TT ? t : TT;
    }
    uint32_t count = 0;
    for (uint32_t b = part; b * 32 < tiles; b += parts) {
        count += tiles - b * 32 < 32 ? tiles - b * 32 : 32;
    }
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(md_l1)[0] = count;
    md.push_back(1);

    // the head weights' page: zero rows 1 .. 31 (both pages), row 0 the user's weights
    {
        volatile tt_l1_ptr uint32_t* wz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrm.get_write_ptr());
        for (uint32_t i = 0; i < 2 * TILE_BYTES / 4; ++i) {
            wz[i] = 0;
        }
    }
    qrm.reserve_back(DIM_TILES);
    noc_async_read(q.get_noc_addr(user, 0), qrm.get_write_ptr(), DIM_TILES * TILE_BYTES);
    wrm.reserve_back(1);
    noc_async_read(w.get_noc_addr(user, 0), wrm.get_write_ptr(), 64);
    noc_async_read_barrier();
    qrm.push_back(DIM_TILES);
    wrm.push_back(1);

    for (uint32_t t = 32 * part; t < tiles; t = (t % 32 == 31) ? t + 1 + 32 * (parts - 1) : t + 1) {
        kt.reserve_back(DIM_TILES);
        uint32_t l1 = kt.get_write_ptr();
        for (uint32_t d = 0; d < DIM_TILES; ++d) {
            noc_async_read(k.get_noc_addr((user * TT + t) * DIM_TILES + d, 0), l1, K_PAGE);
            l1 += K_PAGE;
        }
        noc_async_read_barrier();
        kt.push_back(DIM_TILES);
    }
}
