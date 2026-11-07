// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared helpers for the dual-NoC K gather. The reader and writer each gather one half of every K chunk on
// their own (factory-assigned) NoC into the same shared cb_k_rm L1. Include after dataflow_api.h and
// experimental_device_api.hpp (the reader/writer already do).
#pragma once

#include <stdint.h>
#include <tt-metalium/constants.hpp>
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"

#include "block_cyclic_remap.hpp"  // tt::block_cyclic::logical_to_physical_page (invP remap, rows)

namespace sparse_sdpa {

// Per-NoC trid-ring depths for each gather half. Raw tiled rows favor a shallow ring; packed scaled rows
// benefit from more outstanding reads because each transfer is smaller and has reconstruction work to overlap.
constexpr uint32_t K_TRID_RING = 4;
constexpr uint32_t SCALED_K_TRID_RING = 8;

// Offset, in tile elements, of column zero for a logical row in the four-face tile layout.
FORCE_INLINE uint32_t tile_col0_offset(uint32_t row) {
    const uint32_t face_row = row % tt::constants::FACE_HEIGHT;
    const uint32_t face_row_group = row / tt::constants::FACE_HEIGHT;
    constexpr uint32_t face_columns = tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH;
    return face_row_group * face_columns * tt::constants::FACE_HW + face_row * tt::constants::FACE_WIDTH;
}

template <uint32_t ScaleBlocks>
FORCE_INLINE void scatter_packed_scales(
    uint32_t packed_l1,
    uint32_t scale_tiles_l1,
    uint32_t row_begin,
    uint32_t row_end,
    uint32_t packed_row_bytes,
    uint32_t latent_row_bytes) {
    volatile tt_l1_ptr uint32_t* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packed_l1);
    volatile tt_l1_ptr uint32_t* scale_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale_tiles_l1);
    const uint32_t packed_row_words = packed_row_bytes / sizeof(uint32_t);
    const uint32_t latent_row_words = latent_row_bytes / sizeof(uint32_t);
    for (uint32_t row = row_begin; row < row_end; ++row) {
        const uint32_t tile_row_offset = tile_col0_offset(row);
        volatile tt_l1_ptr uint32_t* row_scales = packed + row * packed_row_words + latent_row_words;
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = row_scales[block];
        }
    }
}

template <uint32_t ScaleBlocks>
FORCE_INLINE void clear_scale_rows(uint32_t scale_tiles_l1, uint32_t row_begin, uint32_t row_end) {
    volatile tt_l1_ptr uint32_t* scale_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale_tiles_l1);
    for (uint32_t row = row_begin; row < row_end; ++row) {
        const uint32_t tile_row_offset = tile_col0_offset(row);
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = 0;
        }
    }
}

template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t RingDepth,
    typename Accessor>
FORCE_INLINE void trid_ring_gather(
    Noc& noc,
    const Accessor& kv,
    uint32_t dst_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t k_row_bytes,
    uint32_t page_offset) {
    constexpr uint32_t D = RingDepth;
    const UnicastEndpoint local_l1;
    const uint32_t cnt = hi - lo;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t p = lo + i;
        const uint32_t trid = (i % D) + 1;
        if (i >= D) {
            experimental::async_read_barrier_with_trid(noc, trid);  // free this trid slot before reuse
        }
        experimental::set_read_trid(noc, trid);
        const uint32_t page =
            tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(
                idx_ptr[base + p]);
        noc.async_read(kv, local_l1, k_row_bytes, {.page_id = page_offset + page}, {.addr = dst_l1 + p * k_row_bytes});
    }
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        experimental::async_read_barrier_with_trid(noc, ((cnt - to_drain + d) % D) + 1);
    }
    experimental::set_read_trid(noc, 0);  // restore untagged
}

// BFP8_ROWS gather (see sparse_sdpa_common.hpp for the cache layout): the chunk's keys [lo, hi) are read from their
// half-tiles into the row staging (key p at stage_l1 + p * BFP8_STAGE_ROW_BYTES: the tile's 64-byte exponent line,
// then the row's 512 mantissa bytes), then copied byte for byte into the chunk's [Skt, DHt] bfp8 K tiles at
// tiles_l1: key p is K-tile row p % 32 of tile row p / 32, and its dims 32 j .. 32 j + 31 (staged face pair row j)
// land in K tile (p / 32, j), faces (p % 32 / 16) * 2 and + 1, face row p % 16. The two RISCs gather disjoint keys,
// so they write disjoint exponent bytes and mantissa runs of the same tiles.
template <uint32_t DHt, typename Accessor>
FORCE_INLINE void bfp8_rows_gather(
    const Accessor& kv,
    uint32_t stage_l1,
    uint32_t tiles_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi) {
    // DHt * TILE_WIDTH == BFP8_ROWS_K_DIM is validated on the host (an assert here would fire in the discarded
    // branch of every other format's program, since kernel_main is not a template)
    for (uint32_t p = lo; p < hi; ++p) {
        const uint32_t r = idx_ptr[base + p];
        const uint32_t page = r / BFP8_ROWS_PER_TILE;
        const uint32_t half = r % BFP8_ROWS_PER_TILE;
        const uint32_t row_l1 = stage_l1 + p * BFP8_STAGE_ROW_BYTES;
        noc_async_read(kv.get_noc_addr(page, 0), row_l1, BFP8_EXP_BYTES);
        noc_async_read(
            kv.get_noc_addr(page, BFP8_EXP_BYTES + half * BFP8_ROW_MANT_BYTES),
            row_l1 + BFP8_EXP_BYTES,
            BFP8_ROW_MANT_BYTES);
    }
    noc_async_read_barrier();
    for (uint32_t p = lo; p < hi; ++p) {
        const uint32_t half = idx_ptr[base + p] % BFP8_ROWS_PER_TILE;
        const uint32_t row_l1 = stage_l1 + p * BFP8_STAGE_ROW_BYTES;
        volatile tt_l1_ptr uint8_t* exps =
            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(row_l1 + half * BFP8_ROW_EXP_BYTES);
        volatile tt_l1_ptr uint32_t* mant = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1 + BFP8_EXP_BYTES);
        const uint32_t key_tile_row = p / tt::constants::TILE_HEIGHT;
        const uint32_t in_tile = p % tt::constants::TILE_HEIGHT;
        const uint32_t face0 = (in_tile / tt::constants::FACE_HEIGHT) * 2;
        const uint32_t face_row = in_tile % tt::constants::FACE_HEIGHT;
        for (uint32_t j = 0; j < DHt; ++j) {
            const uint32_t tile_l1 = tiles_l1 + (key_tile_row * DHt + j) * BFP8_TILE_BYTES;
            volatile tt_l1_ptr uint8_t* tile_exps = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile_l1);
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t face = face0 + f;
                tile_exps[face * tt::constants::FACE_HEIGHT + face_row] = exps[f * tt::constants::FACE_HEIGHT + j];
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    tile_l1 + BFP8_EXP_BYTES + face * BFP8_FACE_BYTES + face_row * tt::constants::FACE_WIDTH);
                volatile tt_l1_ptr uint32_t* src = mant + (f * BFP8_FACE_BYTES + j * tt::constants::FACE_WIDTH) / 4;
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            }
        }
    }
}

}  // namespace sparse_sdpa
