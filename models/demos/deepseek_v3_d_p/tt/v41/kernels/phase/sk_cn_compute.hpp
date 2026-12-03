// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_cn_compute.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework); the standalone
// kernel is the wrapper kernels/sk_cn_compute.cpp (CTO = 0, RT0 = 0). Converted mechanically: no other
// change to the body but the hub reader's connection index word and two end-of-phase CB pops.
#pragma once
// The mHC site's collapse and the sublayer's RMS norm in the split's program (its second
// part): the collapse cores' compute.
//
// A. the collapse of the core's NU column tiles: h = sum_i pre_prev[:, i] * x_i, fp32 on the SFPU in order i = 0, 1,
//    ..., rounded to bf16 as ttnn.typecast does: mhc_mix_compute.cpp's sequence (J = 1, no extra term, OUT_BF16), so
//    bit for bit the baseline's fused_collapse;
// B. the partial sum of squares of the bf16 h over the core's columns: h * h (SFPU, fp32), then the row sums as the
//    product with the ones column E (FPU, fp32 accumulation), into column 0 of one tile;
// C. the head core: the NCORES partials summed in core order (SFPU fp32), rounded to bf16 (the baseline's norm keeps
//    its per-chip statistics in bf16), packed bf16 for the hub (which puts them in the projection's spare column and
//    sums them over the TP group with the projection);
// D. y = h * rsqrt(s * INV_W + EPS_BITS) * gamma, s the full width's sum (the reader's broadcast of the hub's tile), fp32
//    on the SFPU, rounded to bf16.
//
// E. (QDQ, V41_SK_MHC=...,qdq) the FP8 QDQ of each normed bf16 tile (kernels/qdq_compute.cpp's FORMAT 0,
//    group 32 = a tile row, as sk_qkv_compute.cpp / sk_out_compute.cpp run it): |h|, its row max against the scaler
//    tile, the power-of-two scale, its column broadcast, the quantize-dequantize -> cb_q (bf16), the input of the
//    record's fp8_qdq(h) bit for bit.
//
// compile_time_args = [cb_in, cb_coef, cb_h, cb_sq, cb_e, cb_np, cb_np2, cb_nsb, cb_nc, cb_g, cb_o, N, NU, NCORES,
//                      INV_W bits, EPS_BITS bits, QDQ, cb_scaler, cb_abs, cb_scale, cb_sbc, cb_q]
// runtime args      = [is_head]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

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

template <uint32_t CTO>
inline void phase_sk_cn_compute(const uint32_t RT0) {
    const bool is_head = get_arg_val<uint32_t>(RT0 + 0) != 0;

    constexpr uint32_t cb_in = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_h = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_e = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_np = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_np2 = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t cb_nsb = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t cb_nc = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t cb_g = get_compile_time_arg_val(CTO + 9);
    constexpr uint32_t cb_o = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t N = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t NU = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t NCORES = get_compile_time_arg_val(CTO + 13);
    constexpr uint32_t INV_W = get_compile_time_arg_val(CTO + 14);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(CTO + 15);
    constexpr uint32_t QDQ = get_compile_time_arg_val(CTO + 16);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(CTO + 17);
    constexpr uint32_t cb_abs = get_compile_time_arg_val(CTO + 18);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(CTO + 19);
    constexpr uint32_t cb_sbc = get_compile_time_arg_val(CTO + 20);
    constexpr uint32_t cb_q = get_compile_time_arg_val(CTO + 21);
    constexpr uint32_t QDQ_FIX = get_compile_time_arg_val(CTO + 22);
    constexpr auto FP32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
    constexpr uint32_t ONE = 0x3F800000u;
    constexpr uint32_t IN = NU, COEF = NU + 1;
    static_assert(2 * NU + 1 <= 8, "2 NU + 1 fp32 DST tiles (dst_full_sync_en)");

    DataflowBuffer in(cb_in), coef(cb_coef), hb(cb_h), sq(cb_sq), eb(cb_e), np(cb_np), gb(cb_g), ob(cb_o), nc(cb_nc);
    compute_kernel_hw_startup(cb_in, cb_h);
    copy_init(cb_in);

    // A. the collapse (mhc_mix_compute.cpp, J = 1, K = N)
    coef.wait_front(N);
    in.wait_front(NU * N);
    hb.reserve_back(NU);
    tile_regs_acquire();
    copy_tile(cb_coef, 0, COEF);
    mul_binary_tile_init();
    for (uint32_t b = 0; b < NU; ++b) {
        copy_tile(cb_in, b * N, IN);
        mul_binary_tile(IN, COEF, b);
    }
    addcmul_tile_init();
    for (uint32_t k = 1; k < N; ++k) {
        copy_tile(cb_coef, k, COEF);
        for (uint32_t b = 0; b < NU; ++b) {
            copy_tile(cb_in, b * N + k, IN);
            addcmul_tile<DataFormat::Float32>(b, IN, COEF, b, ONE);
        }
    }
    typecast_tile_init<FP32, BF16>();
    for (uint32_t b = 0; b < NU; ++b) {
        typecast_tile<FP32, BF16>(b);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < NU; ++b) {
        pack_tile<true>(b, cb_h, b);
    }
    tile_regs_release();
    hb.push_back(NU);
    in.pop_front(NU * N);
    coef.pop_front(N);

    // B. h * h (fp32), then its row sums
    hb.wait_front(NU);
    reconfig_data_format_srca(cb_in, cb_h);
    copy_init(cb_h);
    pack_reconfig_data_format(cb_sq);
    sq.reserve_back(NU);
    tile_regs_acquire();
    mul_binary_tile_init();
    for (uint32_t b = 0; b < NU; ++b) {
        copy_tile(cb_h, b, 2 * b);
        copy_tile(cb_h, b, 2 * b + 1);
    }
    for (uint32_t b = 0; b < NU; ++b) {
        mul_binary_tile(2 * b, 2 * b + 1, 2 * b);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < NU; ++b) {
        pack_tile<true>(2 * b, cb_sq, b);
    }
    tile_regs_release();
    sq.push_back(NU);

    sq.wait_front(NU);
    eb.wait_front(1);
    reconfig_data_format(cb_sq, cb_e);
    matmul_init(cb_sq, cb_e);
    pack_reconfig_data_format(cb_np);
    np.reserve_back(1);
    tile_regs_acquire();
    for (uint32_t b = 0; b < NU; ++b) {
        matmul_tiles(cb_sq, cb_e, b, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_np);
    tile_regs_release();
    np.push_back(1);
    sq.pop_front(NU);
    eb.pop_front(1);  // E popped, so a next phase can reserve it

    // C. the head: the chip's statistic, in bf16
    if (is_head) {
        DataflowBuffer pp(cb_np2), ns(cb_nsb);
        pp.wait_front(NCORES);
        reconfig_data_format_srca(cb_np2);
        copy_init(cb_np2);
        pack_reconfig_data_format(cb_nsb);
        ns.reserve_back(1);
        tile_regs_acquire();
        copy_tile(cb_np2, 0, 0);
        add_binary_tile_init();
        for (uint32_t i = 1; i < NCORES; ++i) {
            copy_tile(cb_np2, i, 1);
            add_binary_tile(0, 1, 0);
        }
        typecast_tile_init<FP32, BF16>();
        typecast_tile<FP32, BF16>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_nsb);
        tile_regs_release();
        ns.push_back(1);
        pp.pop_front(NCORES);
    }

    // D. the norm
    nc.wait_front(1);
    gb.wait_front(NU);
    pack_reconfig_data_format(cb_o);
    ob.reserve_back(NU);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_nc);
    copy_init(cb_nc);
    copy_tile(cb_nc, 0, 2 * NU);
    binop_with_scalar_tile_init();
    mul_unary_tile(2 * NU, INV_W);
    add_unary_tile(2 * NU, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(2 * NU);
    for (uint32_t b = 0; b < NU; ++b) {
        reconfig_data_format_srca(cb_h);
        copy_init(cb_h);
        copy_tile(cb_h, b, 2 * b);
        reconfig_data_format_srca(cb_g);
        copy_init(cb_g);
        copy_tile(cb_g, b, 2 * b + 1);
    }
    mul_binary_tile_init();
    for (uint32_t b = 0; b < NU; ++b) {
        mul_binary_tile(2 * b, 2 * NU, 2 * b);
        mul_binary_tile(2 * b, 2 * b + 1, 2 * b);
    }
    typecast_tile_init<FP32, BF16>();
    for (uint32_t b = 0; b < NU; ++b) {
        typecast_tile<FP32, BF16>(2 * b);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < NU; ++b) {
        pack_tile<true>(2 * b, cb_o, b);
    }
    tile_regs_release();
    ob.push_back(NU);
    nc.pop_front(1);
    gb.pop_front(NU);
    hb.pop_front(NU);

    if constexpr (QDQ) {  // E. the FP8 QDQ of each normed tile (the writer pops cb_o only after cb_q)
        DataflowBuffer scal(cb_scaler), absb(cb_abs), scale(cb_scale), sbc(cb_sbc), qb(cb_q);
        auto pack_one = [&](uint32_t cb_out) {
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            DataflowBuffer o(cb_out);
            o.reserve_back(1);
            pack_tile(0, cb_out);
            o.push_back(1);
            tile_regs_release();
        };
        if constexpr (QDQ_FIX & 1) {
            compute_kernel_hw_startup(cb_o, cb_scaler, cb_abs);  // variant 1
        }
        ob.wait_front(NU);
        scal.wait_front(1);
        for (uint32_t b = 0; b < NU; ++b) {
            reconfig_data_format_srca(cb_o);
            copy_init(cb_o);
            abs_tile_init();
            tile_regs_acquire();
            copy_tile(cb_o, b, 0);
            abs_tile(0);
            pack_one(cb_abs);
            absb.wait_front(1);
            reconfig_data_format(cb_abs, cb_scaler);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs, cb_scaler, cb_scale);
            tile_regs_acquire();
            if constexpr (QDQ_FIX & 2) {  // variant 2: DST tile 0 = the packed |x|, not the abs leftovers
                reconfig_data_format_srca(cb_abs);
                copy_init(cb_abs);
                copy_tile(cb_abs, 0, 0);
                reconfig_data_format(cb_abs, cb_scaler);
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs, cb_scaler, cb_scale);
            }
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs, cb_scaler, 0, 0, 0);
            reduce_uninit();
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sk_qdq_scale, (8), 0, VectorMode::C)));
            pack_one(cb_scale);
            absb.pop_front(1);
            scale.wait_front(1);
            if constexpr (QDQ_FIX & 8) {  // diagnostic: the scale tile also to cb_q, before the q tile (the writer puts it in tile row 1)
                reconfig_data_format_srca(cb_scale);
                copy_init(cb_scale);
                tile_regs_acquire();
                copy_tile(cb_scale, 0, 0);
                pack_one(cb_q);
            }
            reconfig_data_format_srca(cb_scale);
            unary_bcast_init<BroadcastType::COL>(cb_scale);
            tile_regs_acquire();
            unary_bcast<BroadcastType::COL>(cb_scale, 0, 0);
            pack_one(cb_sbc);
            unary_bcast_uninit<BroadcastType::COL>(cb_scale);
            scale.pop_front(1);
            sbc.wait_front(1);
            reconfig_data_format_srca(cb_o);
            copy_init(cb_o);
            MATH((SFPU_BINARY_INIT(unused)));
            tile_regs_acquire();
            copy_tile(cb_o, b, 0);
            reconfig_data_format_srca(cb_sbc);
            copy_init(cb_sbc);
            copy_tile(cb_sbc, 0, 1);
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sk_qdq, (8), 0, 1, 0, VectorMode::RC)));
            pack_one(cb_q);
            sbc.pop_front(1);
        }
        scal.pop_front(1);
    }
}
