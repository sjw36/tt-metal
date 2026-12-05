// candscore_users_reader.cpp (V41_IXL=cand):
// candscore_reader.cpp with each query row's inputs addressed in place of the batched call's
// copies (indexer.py select_users_in_blocks): row r of the program is part r % NPER of user u = r / NPER; it reads
// the user's query row u of q [U, 32 * 128], head weights row u of w, and its K ids from row u of the published ids
// [>= U, NPER * K] at column (r % NPER) * K, each id that is not the sentinel moved by the user's slot (u * SLOTB
// block pages), which is what the batched call's 32-fold concats, reshape, tilize, add and keep-sentinel built.
// Otherwise identical (runtime args 9 and 10: NPER, SLOTB); its text follows.
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the V4.1 candidate scoring (candscore_compute.cpp, tt/v41/indexer_kernels.py candidate_scores).
//
// Per query row i of this core: its K candidate block ids (uint32, row-major [R, K]), its 32 heads' query
// (bf16 row-major [R, 32 * 128]: one [32 heads, 128] row-major block, pushed as 4 tile-sized pages for a tilize),
// its 32 head weights (bf16 row-major [R, 32], pushed as row 0 of a 32 x 32 row-major page whose other rows are
// zero) and then, per tile-row of 32 candidate rows (4 blocks of 8 in rank order), the 32 index-K rows as a
// [32, 128] row-major block: one 2 KB read per block from the blocked index-K (bf16 row-major [T / 8, 8 * 128], one
// page per block of 8 rows: whole-block reads, as random 256-byte row reads are DRAM-request bound at ~4x the
// bandwidth time). Block id c is page block_base + c: the pages of one user's slot in a pool of block pages (the
// decode pool, tt/v41/pool.py index_k_blocks) or 0 for a cache of one sequence. A sentinel id (>= nblocks) reads
// the slot's block 0 instead (finite values; the writer masks it to -inf). With DYN (the one-live-row capture,
// a trace) block_base is word 1 of a per-step uint32 page (the live user's slot; a capture must not bake
// in the slot) read from base_addr instead of the runtime argument.
//
// BFP8 (the decode pool's bfloat8_b block pages, one 1,088-byte tile a block of 8 keys, key kk's
// dims 32 j .. 32 j + 31 at tile row 8 j + kk; tt/v41/pool.py to_bfp8_key_pages): a block is still one page read,
// into a staging buffer (cb_krm's space, never pushed), and then its runs are copied into the K tiles in cb_k, which
// this reader produces instead of compute's tilize: for dims tile j and face half h, the block's 8 exponent bytes
// (face (j / 2) * 2 + h, rows 8 (j % 2) ..) and 128 mantissa bytes go to K tile j of its tile row at face
// (b / 2) * 2 + h, rows 8 (b % 2) .., b the block's rank within the tile row. Bytes only: the values are the page's.
//
// compile_time_args = [cb_qrm, cb_wrm, cb_krm, cb_ids, K, ROWS_PER_READ, DYN, BFP8, cb_k, TensorAccessorArgs(q)...,
//                      TensorAccessorArgs(w)..., TensorAccessorArgs(ids)..., TensorAccessorArgs(k_blocks)...,
//                      TensorAccessorArgs(base)... (DYN only)]
// runtime args      = [q_addr, w_addr, ids_addr, k_addr, row_start, row_count, nblocks, block_base, base_addr (DYN)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t ids_addr = get_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_arg_val<uint32_t>(3);
    const uint32_t row_start = get_arg_val<uint32_t>(4);
    const uint32_t row_count = get_arg_val<uint32_t>(5);
    const uint32_t nblocks = get_arg_val<uint32_t>(6);
    const uint32_t block_base_arg = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_qrm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wrm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_krm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_ids = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);              // candidate blocks per query
    constexpr uint32_t ROWS_PER_READ = get_compile_time_arg_val(5);  // tile-rows of K gathered per read barrier
    constexpr uint32_t DYN = get_compile_time_arg_val(6);            // 1: block_base is word 1 of the base page
    constexpr uint32_t BFP8 = get_compile_time_arg_val(7);           // 1: bfloat8_b block pages (see above)
    constexpr uint32_t cb_k = get_compile_time_arg_val(8);           // the K tiles (BFP8: this reader's output)
    constexpr auto q_args = TensorAccessorArgs<9>();
    constexpr auto w_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto base_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    constexpr uint32_t BLOCK = 8;                      // rows per candidate block
    constexpr uint32_t BLOCK_BYTES = BLOCK * 128 * 2;  // one candidate block's index-K rows (one page)
    constexpr uint32_t TILE_ROWS = K * BLOCK / 32;     // tile-rows of candidates per query
    constexpr uint32_t PAGES = 4;                      // tile-sized pages of one [32, 128] block
    constexpr uint32_t Q_BYTES = 32 * 128 * 2;         // 32 heads x 128
    constexpr uint32_t W_BYTES = 32 * 2;               // 32 head weights
    constexpr uint32_t TILE_BYTES = 32 * 32 * 2;
    static_assert(TILE_ROWS % ROWS_PER_READ == 0);

    const auto q = TensorAccessor(q_args, q_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto k = TensorAccessor(k_args, k_addr);

    DataflowBuffer qrm(cb_qrm);
    DataflowBuffer wrm(cb_wrm);
    DataflowBuffer krm(cb_krm);
    DataflowBuffer idsb(cb_ids);
    const uint32_t ids_l1 = idsb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);

    uint32_t block_base = block_base_arg;
    if constexpr (DYN) {
        // the base page (uint32 [1, 1, 1, 32]: word 1 the live user's block 0) through the ids buffer, before any row
        const auto base = TensorAccessor(base_args, get_arg_val<uint32_t>(8));
        const uint32_t scratch = (ids_l1 + 63) & ~63u;
        noc_async_read(base.get_noc_addr(0, 0), scratch, 128);
        noc_async_read_barrier();
        block_base = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[1];
    }

    // both pages of cb_wrm: zero rows 1..31 once (row 0 is overwritten per query)
    {
        volatile tt_l1_ptr uint32_t* wz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrm.get_write_ptr());
        for (uint32_t i = 0; i < 2 * TILE_BYTES / 4; ++i) {
            wz[i] = 0;
        }
    }

    const uint32_t nper = get_arg_val<uint32_t>(9);
    const uint32_t slot_blocks = get_arg_val<uint32_t>(10);
    for (uint32_t row = row_start; row < row_start + row_count; ++row) {
        const uint32_t user = row / nper, part = row % nper;
        noc_async_read(ids.get_noc_addr(user, part * K * 4), ids_l1, K * 4);
        qrm.reserve_back(PAGES);
        noc_async_read(q.get_noc_addr(user, 0), qrm.get_write_ptr(), Q_BYTES);
        wrm.reserve_back(1);
        noc_async_read(w.get_noc_addr(user, 0), wrm.get_write_ptr(), W_BYTES);
        noc_async_read_barrier();
        for (uint32_t b = 0; b < K; ++b) {
            const uint32_t c = id[b];
            id[b] = (c >> 31) ? 0xFFFFFFFFu : c + user * slot_blocks;
        }
        qrm.push_back(PAGES);
        wrm.push_back(1);

        if constexpr (BFP8) {
            constexpr uint32_t BT = 1088;  // a bfloat8_b tile: 64 exponent bytes, four 256-byte mantissa faces
            DataflowBuffer kt(cb_k);
            const uint32_t stage = krm.get_write_ptr();  // never pushed: a scratch of 4 * ROWS_PER_READ pages
            for (uint32_t c0 = 0; c0 < TILE_ROWS; c0 += ROWS_PER_READ) {
                uint32_t l1 = stage;
                for (uint32_t b = c0 * 4; b < (c0 + ROWS_PER_READ) * 4; ++b) {
                    uint32_t c = id[b];
                    c = block_base + (c < nblocks ? c : 0);
                    noc_async_read(k.get_noc_addr(c, 0), l1, BT);
                    l1 += BT;
                }
                noc_async_read_barrier();
                kt.reserve_back(PAGES * ROWS_PER_READ);
                const uint32_t tiles = kt.get_write_ptr();
                for (uint32_t tr = 0; tr < ROWS_PER_READ; ++tr) {
                    for (uint32_t b = 0; b < 4; ++b) {
                        const uint32_t page = stage + (tr * 4 + b) * BT;
                        for (uint32_t j = 0; j < PAGES; ++j) {
                            const uint32_t tile = tiles + (tr * PAGES + j) * BT;
                            for (uint32_t h = 0; h < 2; ++h) {
                                const uint32_t sf = (j / 2) * 2 + h, srow = 8 * (j % 2);
                                const uint32_t df = (b / 2) * 2 + h, drow = 8 * (b % 2);
                                volatile tt_l1_ptr uint32_t* de =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + df * 16 + drow);
                                volatile tt_l1_ptr uint32_t* se =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page + sf * 16 + srow);
                                de[0] = se[0];
                                de[1] = se[1];
                                volatile tt_l1_ptr uint32_t* dm =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + 64 + df * 256 + drow * 16);
                                volatile tt_l1_ptr uint32_t* sm =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page + 64 + sf * 256 + srow * 16);
                                for (uint32_t wd = 0; wd < 32; ++wd) {
                                    dm[wd] = sm[wd];
                                }
                            }
                        }
                    }
                }
                kt.push_back(PAGES * ROWS_PER_READ);
            }
            continue;
        }
        for (uint32_t c0 = 0; c0 < TILE_ROWS; c0 += ROWS_PER_READ) {
            krm.reserve_back(PAGES * ROWS_PER_READ);
            uint32_t l1 = krm.get_write_ptr();
            for (uint32_t b = c0 * 4; b < (c0 + ROWS_PER_READ) * 4; ++b) {
                uint32_t c = id[b];
                c = block_base + (c < nblocks ? c : 0);
                noc_async_read(k.get_noc_addr(c, 0), l1, BLOCK_BYTES);
                l1 += BLOCK_BYTES;
            }
            noc_async_read_barrier();
            krm.push_back(PAGES * ROWS_PER_READ);
        }
    }
}
