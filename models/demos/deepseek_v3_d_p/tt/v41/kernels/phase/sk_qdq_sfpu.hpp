// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The FP8 QDQ SFPU helpers (kernels/qdq_compute.cpp's e4m3 / ue8m0 path) that sk_out_compute.cpp and sk_cn_compute.cpp
// each carried (identical text); one header now, because a segment's compute kernel
// includes both phase headers. The text is the kernels' own, unchanged.
#pragma once
#include <cstdint>
#include "api/compute/common.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// kernels/qdq_compute.cpp's FP8 e4m3 / ue8m0 path (FORMAT 0), unchanged
constexpr int QDQ_EXP_MASK = 0x7F800000;
constexpr int QDQ_MANT_MASK = 0x007FFFFF;
constexpr float QDQ_E4M3_MIN_NORMAL = 0.015625f;

template <int DROP, float MIN_NORMAL>
sfpi_inline sfpi::vFloat qdq_round_exact(sfpi::vFloat v) {
    sfpi::vFloat off = 0.0f;
    v_if(v < MIN_NORMAL) { off = MIN_NORMAL; }
    v_endif;
    sfpi::vInt w = sfpi::as<sfpi::vInt>(v + off);
    w = w + (((1 << (DROP - 1)) - 1)) + ((w >> DROP) & 1);
    w = w & static_cast<int>(~((1u << DROP) - 1));
    return sfpi::as<sfpi::vFloat>(w) - off;
}

template <int BIAS, int THRESHOLD, int FLOOR_BITS>
sfpi_inline sfpi::vFloat qdq_pow2_scale(sfpi::vFloat amax) {
    sfpi::vInt bits = sfpi::as<sfpi::vInt>(amax);
    sfpi::vInt s = (bits & QDQ_EXP_MASK) - (BIAS << 23);
    v_if((bits & QDQ_MANT_MASK) > THRESHOLD) { s = s + (1 << 23); }
    v_endif;
    v_if(s < FLOOR_BITS) { s = FLOOR_BITS; }
    v_endif;
    return sfpi::as<sfpi::vFloat>(s);
}

sfpi_inline sfpi::vFloat qdq_encode_scale(sfpi::vFloat s) {
    return sfpi::as<sfpi::vFloat>((sfpi::as<sfpi::vInt>(s) >> 1) + (64 << 23));
}

sfpi_inline sfpi::vFloat qdq_decode_scale(sfpi::vFloat u) {
    return sfpi::as<sfpi::vFloat>((sfpi::as<sfpi::vInt>(u) - (64 << 23)) << 1);
}

template <int ITERATIONS = 8>
inline void sk_qdq_scale() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat amax = sfpi::dst_reg[0];
        sfpi::vFloat s = qdq_pow2_scale<8, 0x600000, (-22 + 127) << 23>(amax);
        sfpi::dst_reg[0] = qdq_encode_scale(s);
        sfpi::dst_reg++;
    }
}

template <int ITERATIONS = 8>
inline void sk_qdq(const uint x_idx, const uint s_idx, const uint out_idx) {
    constexpr uint dst_tile_size = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[x_idx * dst_tile_size];
        sfpi::vFloat s = qdq_decode_scale(sfpi::dst_reg[s_idx * dst_tile_size]);
        sfpi::vFloat m = sfpi::abs(x);
        sfpi::vInt inv_bits = sfpi::vInt(254 << 23) - sfpi::as<sfpi::vInt>(s);
        sfpi::vFloat v = m * sfpi::as<sfpi::vFloat>(inv_bits);
        sfpi::vFloat r = qdq_round_exact<20, QDQ_E4M3_MIN_NORMAL>(v) * s;
        sfpi::dst_reg[out_idx * dst_tile_size] = sfpi::copysgn(r, x);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
