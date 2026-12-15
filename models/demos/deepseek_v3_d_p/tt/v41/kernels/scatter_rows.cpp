// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Row scatter of the DeepSeek-V4.1 decode pool (tt/v41/pool.py scatter_rows): for i in [row_start, row_start +
// row_count), copy row src_base + i of ``src`` to row dst_base + i * stride + idx[i] of ``dst`` unless idx[i] is
// SENTINEL. ``src`` is row-major, DRAM-interleaved, one page per row; ``idx`` is one uint32 row-major page. The
// destination row comes from a device tensor, so a captured trace writes wherever the step's inputs say (the ring
// slot, a user's compressed row), while the per-tensor bases are the capture's constants. Data movement only.
//
// The destination row index is always a logical row of ``dst``; DST_MODE says how that row is stored:
//   0  row-major, one page per row of ROW_BYTES (as ``src``): one write of ROW_BYTES.
//   1  tiled bf16 (32 x 32 tiles of four 16 x 16 faces, 2 KB pages in row-major tile order): logical row r is
//      in-tile row ri = r % 32 of the tiles of tile row r / 32, TILES_PER_ROW = ROW_BYTES / 64 tiles across;
//      in tile column c the row's 32 columns are the 16 of face (ri / 16) * 2 (bytes [c * 64, c * 64 + 32) of
//      the source row) and the 16 of the face after it; each face is 512 B, row-major, 32 B per row
//      (tt_metal tilize_utils: face (fy, fx) at element fy * 512 + fx * 256 of the tile). Eight 32-byte writes;
//      Blackhole DRAM writes need 16-byte alignment (NOC_DRAM_WRITE_ALIGNMENT_BYTES), reads 64.
//   2  block pages: ROWS_PER_PAGE consecutive logical rows per page (page r / ROWS_PER_PAGE, byte offset
//      (r % ROWS_PER_PAGE) * ROW_BYTES), the layout ``candidate_scores`` reads a block from: one write.
//   3  bfp8 half-tile rows (sparse_sdpa's BFP8_ROWS cache): a bfloat8_b TILE tensor of 1,088-byte
//      tiles, two 512-wide logical rows a tile; row r is the 32 exponent bytes at 32 * (r % 2) and the 512 mantissa
//      bytes at 64 + 512 * (r % 2) of tile r / 2. Two writes. Only with SRC_MODE 3.
//   4  bfp8 index keys as standard bfloat8_b tiles: the row's four tiles read, patched and
//      written back. Only with SRC_MODE 4.
//   5  bfp8 index keys as block pages, one bfloat8_b tile a page of ROWS_PER_PAGE keys (key kk's dims 32 j ..
//      32 j + 31 at tile row 8 j + kk): the page read, patched and written back. Only with SRC_MODE 4.
//
// RGP_SHUFFLE (a define, DST_MODE 3 only; absent: the baseline binary): the staged row's 32
// exponent bytes and 32 mantissa slots of 16 bytes are reordered in L1 on their way through. A row's 16-dim group
// g = 2 i + f (i < 16, f < 2) sits at slot 16 f + i in the baseline's order (block row i = dims 32 i .. 32 i + 31) and
// at slot g in the regrouped order (block row i = dims 16 i .., then 256 + 16 i ..; tt/v41/cache.py
// V41_KV_REGROUP): exponent byte = slot, mantissas at 16 * slot. 1: baseline order in, regrouped out (prefill's
// writes); 2: regrouped in, baseline order out (the crossing's gather). The same bytes, moved; the addresses written
// are the plain program's.
//
// SRC_MODE 4: ``src`` holds keys as standard bfloat8_b tiles [n, 128], ROW_BYTES the 1,088-byte tile (pool.py
// scatter_bfp8_keys, one core: see the SRC_MODE 4 branch below).
//
// SRC_MODE says how ``src`` stores its rows: 3 bfp8 half-tile rows (as DST_MODE 3: the tile's 64-byte exponent line
// and the row's 512 mantissa bytes are read, ROW_BYTES = 576 staged bytes); 0 one page per row (as before); 2 block
// pages of ROWS_PER_PAGE rows
// (the restore of a parked prefix: the FP8 rows travel over the SP axis in 64-byte-aligned
// pages of eight rows, and come out of them here). A block-page source is read a whole page at a time (a DRAM
// read must start 64-byte aligned, and a row inside a page is not), and the rows are written from that L1 page.
//
// OWN_TP > 0 (V41_POOL_SPLIT=...,ownw):
// row i is written only on the chip of mesh column i % OWN_TP (the runtime argument col), to
// row dst_base + (i / OWN_TP) * stride + idx[i] (the column's local slot i / OWN_TP): pool_split.own_writes' words in
// place of the index (SRC_MODE 0, 2, 3 only). OWN_TP 0 is the baseline program.
//
// compile_time_args = [cb_scratch, ROW_BYTES, DST_MODE, ROWS_PER_PAGE, SRC_MODE, TensorAccessorArgs(src)...,
//                      TensorAccessorArgs(dst)..., TensorAccessorArgs(idx)..., OWN_TP]
// runtime args      = [src_addr, dst_addr, idx_addr, src_base, dst_base, stride, row_start, row_count, rows(, col)]
// (``rows``: the length of idx. Each core reads its own window of the indices, from the 64-byte line holding
// row_start, so an index of any length fits: a DRAM read must start at an aligned address)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t idx_addr = get_arg_val<uint32_t>(2);
    const uint32_t src_base = get_arg_val<uint32_t>(3);
    const uint32_t dst_base = get_arg_val<uint32_t>(4);
    const uint32_t stride = get_arg_val<uint32_t>(5);
    const uint32_t row_start = get_arg_val<uint32_t>(6);
    const uint32_t row_count = get_arg_val<uint32_t>(7);
    const uint32_t rows = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t ROW_BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t DST_MODE = get_compile_time_arg_val(2);
    constexpr uint32_t ROWS_PER_PAGE = get_compile_time_arg_val(3);
    constexpr uint32_t SRC_MODE = get_compile_time_arg_val(4);
    constexpr auto src_args = TensorAccessorArgs<5>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    constexpr uint32_t OWN_TP = get_compile_time_arg_val(idx_args.next_compile_time_args_offset());
    static_assert(OWN_TP == 0 || SRC_MODE != 4, "ownw: the row sources only");
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
    constexpr uint32_t ROW_L1 = (ROW_BYTES + 63) & ~63u;
    constexpr uint32_t TILES_PER_ROW = ROW_BYTES / 64;  // bf16: 32 columns of 2 bytes per tile
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t FACE_ROW_BYTES = 32;
    constexpr uint32_t PAGE_BYTES = ROWS_PER_PAGE * ROW_BYTES;  // SRC_MODE 2: the block page (64-byte aligned)
    constexpr uint32_t PAGE_L1 = (PAGE_BYTES + 63) & ~63u;

    if (row_count == 0) {
        return;
    }
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t base_l1 = (scratch.get_write_ptr() + 63) & ~63u;
    // this core's window of the indices (from a 64-byte aligned entry, whole 64-byte lines), then two row buffers
    const uint32_t idx_first = row_start & ~15u;
    const uint32_t idx_read = (row_start + row_count - idx_first) * 4;  // never past the page's end
    const uint32_t idx_bytes = (idx_read + 63) & ~63u;
    const uint32_t idx_l1 = base_l1;
    const uint32_t row_l1[2] = {base_l1 + idx_bytes, base_l1 + idx_bytes + ROW_L1};
    const uint32_t page_l1 = base_l1 + idx_bytes;  // SRC_MODE 2: one page buffer in place of the two row buffers
#ifdef RGP_SHUFFLE
    const uint32_t shuf_l1[2] = {base_l1 + idx_bytes + 2 * ROW_L1, base_l1 + idx_bytes + 3 * ROW_L1};
#endif
    volatile tt_l1_ptr uint32_t* indices = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
    (void)rows;
    (void)PAGE_L1;

    noc_async_read(idx.get_noc_addr(0, idx_first * 4), idx_l1, idx_read);
    noc_async_read_barrier();
    if constexpr (SRC_MODE == 4) {
        // bfp8 index keys (pool.py scatter_bfp8_keys, one core): ``src`` holds the keys as
        // standard bfloat8_b tiles [n, 128] (4 tiles a tile row of 32 keys; ROW_BYTES is the 1,088-byte tile), and
        // key s's dims 16 g .. 16 g + 15 (g = 2 c + h) are face row s % 16 of face (s % 32 / 16) * 2 + h of tile
        // column c: one exponent byte at face * 16 + row, 16 mantissa bytes at 64 + face * 256 + row * 16. DST_MODE
        // 4: ``dst`` the same tiles ([U, 1, T, 128], logical row r = u * T + t in tile row r / 32), the four tiles
        // of the row read, patched and written back whole; DST_MODE 5: block pages ([1, P, 32, 32], one tile a page
        // of 8 keys, key kk's dims 32 j .. at tile row 8 j + kk), the page read, patched and written back. A DRAM
        // write must be 16-byte aligned and a key's exponents are bytes, hence the read-modify-write; one row at a
        // time with a write barrier, so rows sharing a tile are exact.
        constexpr uint32_t TILE = ROW_BYTES;
        const uint32_t src_l1 = base_l1 + idx_bytes;  // the source's current tile row: 4 tiles
        const uint32_t dst_l1 = src_l1 + 4 * TILE;    // the destination's 4 tiles (DST_MODE 4) or page (5)
        uint32_t cur_src = 0xFFFFFFFFu;
        for (uint32_t n = 0; n < row_count; ++n) {
            const uint32_t target = indices[row_start + n - idx_first];
            if (target == SENTINEL) {
                continue;
            }
            const uint32_t i = row_start + n;
            const uint32_t s = src_base + i;
            const uint32_t r = dst_base + i * stride + target;
            if (s / 32 != cur_src) {
                for (uint32_t c = 0; c < 4; ++c) {
                    noc_async_read(src.get_noc_addr((s / 32) * 4 + c, 0), src_l1 + c * TILE, TILE);
                }
                cur_src = s / 32;
            }
            const uint32_t n_dst = DST_MODE == 4 ? 4 : 1;
            const uint32_t page0 = DST_MODE == 4 ? (r / 32) * 4 : r / ROWS_PER_PAGE;
            for (uint32_t c = 0; c < n_dst; ++c) {
                noc_async_read(dst.get_noc_addr(page0 + c, 0), dst_l1 + c * TILE, TILE);
            }
            noc_async_read_barrier();
            const uint32_t sri = s % 32, sf0 = (sri / 16) * 2, srow = sri % 16;
            for (uint32_t c = 0; c < 4; ++c) {
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t s_tile = src_l1 + c * TILE;
                    uint32_t d_tile, df, drow;
                    if constexpr (DST_MODE == 4) {
                        const uint32_t dri = r % 32;
                        d_tile = dst_l1 + c * TILE;
                        df = (dri / 16) * 2 + h;
                        drow = dri % 16;
                    } else {
                        const uint32_t row = 8 * c + r % ROWS_PER_PAGE;  // tile row 8 j + kk, j = c
                        d_tile = dst_l1;
                        df = (row / 16) * 2 + h;
                        drow = row % 16;
                    }
                    const uint32_t sf = sf0 + h;
                    reinterpret_cast<volatile tt_l1_ptr uint8_t*>(d_tile)[df * 16 + drow] =
                        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(s_tile)[sf * 16 + srow];
                    volatile tt_l1_ptr uint32_t* dm =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_tile + 64 + df * 256 + drow * 16);
                    volatile tt_l1_ptr uint32_t* sm =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_tile + 64 + sf * 256 + srow * 16);
                    dm[0] = sm[0];
                    dm[1] = sm[1];
                    dm[2] = sm[2];
                    dm[3] = sm[3];
                }
            }
            for (uint32_t c = 0; c < n_dst; ++c) {
                noc_async_write(dst_l1 + c * TILE, dst.get_noc_addr(page0 + c, 0), TILE);
            }
            noc_async_write_barrier();
        }
        return;
    }
    uint32_t buf = 0;
    uint32_t cur_page = 0xFFFFFFFFu;
    for (uint32_t n = 0; n < row_count; ++n) {
        const uint32_t target = indices[row_start + n - idx_first];
        if (target == SENTINEL) {
            continue;
        }
        const uint32_t i = row_start + n;
        uint32_t r = dst_base + i * stride + target;
        if constexpr (OWN_TP > 0) {
            if (i % OWN_TP != get_arg_val<uint32_t>(9)) {
                continue;  // another column's user
            }
            r = dst_base + (i / OWN_TP) * stride + target;
        }
        uint32_t src_l1 = row_l1[buf];
        if constexpr (SRC_MODE == 2) {
            const uint32_t s = src_base + i;
            const uint32_t page = s / ROWS_PER_PAGE;
            if (page != cur_page) {
                noc_async_write_barrier();  // the previous page's rows have left L1 before it is replaced
                noc_async_read(src.get_noc_addr(page, 0), page_l1, PAGE_BYTES);
                noc_async_read_barrier();
                cur_page = page;
            }
            src_l1 = page_l1 + (s % ROWS_PER_PAGE) * ROW_BYTES;
        } else if constexpr (SRC_MODE == 3) {
            const uint32_t s = src_base + i;
            noc_async_read(src.get_noc_addr(s / 2, 0), src_l1, 64);
            noc_async_read(src.get_noc_addr(s / 2, 64 + (s % 2) * 512), src_l1 + 64, 512);
            noc_async_read_barrier();
            src_l1 += (s % 2) * 32;  // this row's exponents in the staged line; its mantissas at src_l1 + 64 - that
        } else {
            noc_async_read(src.get_noc_addr(src_base + i, 0), src_l1, ROW_BYTES);
            noc_async_read_barrier();
        }
        if constexpr (DST_MODE == 3) {
            // SRC_MODE is 3 here (pool.py asserts it: kernel_main is not a template, so no static_assert)
            const uint32_t s_odd = (src_base + i) % 2;
            const uint32_t line = src_l1 - s_odd * 32;
#ifdef RGP_SHUFFLE
            // the row's exponents at src_l1, its mantissas at line + 64 -> shuf_l1[buf]: exponents, then mantissas
            // at + 64; slot a = 16 f + k (baseline) and b = 2 k + f (regrouped) of the same group. Plain (not volatile)
            // L1 pointers between two compiler barriers: the read barrier is behind us and the writes are after
            // (the volatile form cost ~1.2 us a row)
            const uint32_t out = shuf_l1[buf];
            asm volatile("" ::: "memory");
            const uint8_t* se = reinterpret_cast<const uint8_t*>(src_l1);
            uint8_t* de = reinterpret_cast<uint8_t*>(out);
            const uint32_t* sm = reinterpret_cast<const uint32_t*>(line + 64);
            uint32_t* dm = reinterpret_cast<uint32_t*>(out + 64);
#pragma GCC unroll 16
            for (uint32_t k = 0; k < 16; ++k) {
#if RGP_SHUFFLE == 1
                // regrouped slot 2 k <- baseline slot k, 2 k + 1 <- 16 + k
                de[2 * k] = se[k];
                de[2 * k + 1] = se[16 + k];
                const uint32_t m0 = sm[4 * k], m1 = sm[4 * k + 1], m2 = sm[4 * k + 2], m3 = sm[4 * k + 3];
                const uint32_t n0 = sm[64 + 4 * k], n1 = sm[65 + 4 * k], n2 = sm[66 + 4 * k], n3 = sm[67 + 4 * k];
                dm[8 * k] = m0;
                dm[8 * k + 1] = m1;
                dm[8 * k + 2] = m2;
                dm[8 * k + 3] = m3;
                dm[8 * k + 4] = n0;
                dm[8 * k + 5] = n1;
                dm[8 * k + 6] = n2;
                dm[8 * k + 7] = n3;
#else
                // baseline slot k <- regrouped slot 2 k, 16 + k <- 2 k + 1
                de[k] = se[2 * k];
                de[16 + k] = se[2 * k + 1];
                const uint32_t m0 = sm[8 * k], m1 = sm[8 * k + 1], m2 = sm[8 * k + 2], m3 = sm[8 * k + 3];
                const uint32_t n0 = sm[8 * k + 4], n1 = sm[8 * k + 5], n2 = sm[8 * k + 6], n3 = sm[8 * k + 7];
                dm[4 * k] = m0;
                dm[4 * k + 1] = m1;
                dm[4 * k + 2] = m2;
                dm[4 * k + 3] = m3;
                dm[64 + 4 * k] = n0;
                dm[65 + 4 * k] = n1;
                dm[66 + 4 * k] = n2;
                dm[67 + 4 * k] = n3;
#endif
            }
            asm volatile("" ::: "memory");
            noc_async_write(out, dst.get_noc_addr(r / 2, (r % 2) * 32), 32);
            noc_async_write(out + 64, dst.get_noc_addr(r / 2, 64 + (r % 2) * 512), 512);
#else
            noc_async_write(src_l1, dst.get_noc_addr(r / 2, (r % 2) * 32), 32);
            noc_async_write(line + 64, dst.get_noc_addr(r / 2, 64 + (r % 2) * 512), 512);
#endif
        } else if constexpr (DST_MODE == 1) {
            const uint32_t ri = r & 31u;
            const uint32_t face_off = (ri >> 4) * 2 * FACE_BYTES + (ri & 15u) * FACE_ROW_BYTES;
            const uint32_t page0 = (r >> 5) * TILES_PER_ROW;
            for (uint32_t c = 0; c < TILES_PER_ROW; ++c) {
                noc_async_write(src_l1 + c * 64, dst.get_noc_addr(page0 + c, face_off), FACE_ROW_BYTES);
                noc_async_write(
                    src_l1 + c * 64 + 32, dst.get_noc_addr(page0 + c, face_off + FACE_BYTES), FACE_ROW_BYTES);
            }
        } else if constexpr (DST_MODE == 2) {
            noc_async_write(src_l1, dst.get_noc_addr(r / ROWS_PER_PAGE, (r % ROWS_PER_PAGE) * ROW_BYTES), ROW_BYTES);
        } else {
            noc_async_write(src_l1, dst.get_noc_addr(r, 0), ROW_BYTES);
        }
        if constexpr (SRC_MODE != 2) {
            buf ^= 1;
            if (buf == 0) {
                noc_async_write_barrier();  // both buffers' writes have left L1 before they are reused
            }
        }
    }
    noc_async_write_barrier();
}
