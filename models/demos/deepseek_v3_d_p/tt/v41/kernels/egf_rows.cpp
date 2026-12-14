// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_ENGRAM_FUSE=r (tt/v41/
// engram_kernels.py egf_rows): the Engram's rows() at decode as one program, after the packed rows' TP all-gather.
// One output tile is one lookup c x one scale group g x the 32 tokens: tile c * 8 + g of [32, 24 * 256] bf16, its
// packed rows t * 24 + c (engram.py pack_rows: container i < 128 holds value bytes i (low) and i + 128 (high), container
// 128 + h the scale bytes h (low) and h + 4 (high)). Core (c, k) runs this kernel on both data-movement RISCs: BYTE 0
// decodes the low bytes (group k), BYTE 1 the high bytes (group k + 4), each into its own half of the scratch role.
// The decode is integer arithmetic, fp32(e4m3) * 2^(e8m0 - 127) cast to bf16 as engram.py _decode_packed computes it
// (exact: the product has at most 4 significant bits): e4m3 0x7F / 0xFF read as 480 (no NaN), a zero magnitude +0, a
// zero scale 0; where the result is not a normal bf16 (field outside 1..254) it is 0 or the signed infinity
// (the probe lists those codes against the baseline).
//
// compile_time_args = [BYTE, TensorAccessorArgs(packed), TensorAccessorArgs(rows)]
// runtime args      = [packed_addr, rows_addr, c, k, cols (24)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

namespace {
constexpr uint32_t TOKENS = 32;
constexpr uint32_t CHUNK = 64;                         // bytes read a token a part: 32 containers
constexpr uint32_t IN_BYTES = TOKENS * 2 * CHUNK;      // the values' and the scales' 64 B a token
constexpr uint32_t TILE_BYTES = 32 * 32 * 2;           // a bf16 tile
constexpr uint32_t HALF = IN_BYTES + TILE_BYTES;       // one RISC's part of the scratch role
constexpr uint32_t SCALE_OFFSET = 256;                 // container 128's byte offset in a packed row

inline uint16_t decode(uint32_t v, uint32_t s) {
    const uint32_t mag = v & 0x7F;
    if (mag == 0 || s == 0) {
        return 0;
    }
    const uint32_t sign = (v & 0x80) << 8;
    const uint32_t e = mag >> 3, m = mag & 7;
    int32_t field;
    uint32_t mant;
    if (e != 0) {
        field = static_cast<int32_t>(e + s) - 7;
        mant = m << 4;
    } else {
        const uint32_t p = m >= 4 ? 2 : (m >= 2 ? 1 : 0);
        field = static_cast<int32_t>(p + s) - 9;
        mant = (m - (1u << p)) << (7 - p);
    }
    if (field <= 0) {
        return 0;
    }
    if (field >= 255) {
        return static_cast<uint16_t>(sign | 0x7F80);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(field) << 7) | mant);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t BYTE = get_compile_time_arg_val(0);
    constexpr auto in_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const uint32_t a_in = get_arg_val<uint32_t>(0);
    const uint32_t a_out = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t k = get_arg_val<uint32_t>(3);
    const uint32_t cols = get_arg_val<uint32_t>(4);
    const auto packed = TensorAccessor(in_args, a_in);
    const auto rows = TensorAccessor(out_args, a_out);
    DataflowBuffer stage(24);
    const uint32_t base = ((stage.get_write_ptr() + 63) & ~63u) + BYTE * HALF;
    for (uint32_t t = 0; t < TOKENS; ++t) {
        const uint32_t row = t * cols + c;
        noc_async_read(packed.get_noc_addr(row, k * CHUNK), base + t * 2 * CHUNK, CHUNK);
        noc_async_read(packed.get_noc_addr(row, SCALE_OFFSET), base + t * 2 * CHUNK + CHUNK, CHUNK);
    }
    noc_async_read_barrier();
    auto* in = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base);
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + IN_BYTES);
    for (uint32_t t = 0; t < TOKENS; ++t) {
        volatile tt_l1_ptr uint8_t* values = in + t * 2 * CHUNK;
        const uint32_t s = values[CHUNK + 2 * k + BYTE];
        const uint32_t face_row = (t >> 4) * 512 + (t & 15) * 16;
        for (uint32_t i = 0; i < 32; ++i) {
            out[face_row + (i >> 4) * 256 + (i & 15)] = decode(values[2 * i + BYTE], s);
        }
    }
    noc_async_write(base + IN_BYTES, rows.get_noc_addr(c * 8 + k + 4 * BYTE, 0), TILE_BYTES);
    noc_async_write_barrier();
}
