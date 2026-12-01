// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the attention's output chain (tt/v41/sk_attn.py SkOut; kernels/sk_out_reader.cpp has the dataflow).
// fp32 DST. A wo_a owner: its column over the group's KA tiles (DecodeDense's order) packed bf16, then the FP8 QDQ
// of that tile (kernels/sk_qkv_compute.cpp's) -> cb_a8. Every core but the hub: its wo_b columns over KB tiles ->
// cb_bo (bf16). A final owner: (s0 + s1) + (s2 + s3) of its four partials in fp32 -> cb_y (bf16).
//
// compile_time_args = [cb_x, cb_w, cb_xb, cb_sum, cb_scaler, cb_abs, cb_scale, cb_sbc, cb_nn, cb_t32, cb_a8, cb_bo,
//                      cb_y, KA, KB, BLK, TP]
// runtime args      = [a_col (0xFFFF: none), n_b, is_fin]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/addcmul.h"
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

constexpr uint32_t SK_NO_COL = 0xFFFF;

void kernel_main() {
    const uint32_t a_col = get_arg_val<uint32_t>(0);
    const uint32_t n_b = get_arg_val<uint32_t>(1);
    const uint32_t is_fin = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_xb = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(4);
    constexpr uint32_t cb_abs = get_compile_time_arg_val(5);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(6);
    constexpr uint32_t cb_sbc = get_compile_time_arg_val(7);
    constexpr uint32_t cb_nn = get_compile_time_arg_val(8);
    constexpr uint32_t cb_t32 = get_compile_time_arg_val(9);
    constexpr uint32_t cb_a8 = get_compile_time_arg_val(10);
    constexpr uint32_t cb_bo = get_compile_time_arg_val(11);
    constexpr uint32_t cb_y = get_compile_time_arg_val(12);
    constexpr uint32_t POST = get_compile_time_arg_val(17);  // hc_post as the owners' epilogue
    constexpr uint32_t cb_res = get_compile_time_arg_val(18);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(19);
    constexpr uint32_t cb_h = get_compile_time_arg_val(20);
    constexpr uint32_t cb_new = get_compile_time_arg_val(21);
    constexpr uint32_t KA = get_compile_time_arg_val(13);
    constexpr uint32_t KB = get_compile_time_arg_val(14);
    constexpr uint32_t BLK = get_compile_time_arg_val(15);
    constexpr uint32_t TP = get_compile_time_arg_val(16);
    static_assert(TP == 4, "the sum is (p0 + p1) + (p2 + p3)");

    DataflowBuffer xb(cb_x), wb(cb_w), xbb(cb_xb), sum(cb_sum), scal(cb_scaler), absb(cb_abs), scale(cb_scale);
    DataflowBuffer sbc(cb_sbc), nn(cb_nn), t32(cb_t32);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_bo);

    auto product = [&](uint32_t cb_row, uint32_t kt, uint32_t cb_out) {
        reconfig_data_format(cb_w, cb_row);
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_row, cb_w);
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < kt; kb += BLK) {
            wb.wait_front(BLK);
            for (uint32_t t = 0; t < BLK; ++t) {
                matmul_tiles(cb_row, cb_w, kb + t, t, 0);
            }
            wb.pop_front(BLK);
        }
        tile_regs_commit();
        tile_regs_wait();
        DataflowBuffer o(cb_out);
        o.reserve_back(1);
        pack_tile(0, cb_out);
        o.push_back(1);
        tile_regs_release();
    };
    auto pack_one = [&](uint32_t dst, uint32_t cb_out) {
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        DataflowBuffer o(cb_out);
        o.reserve_back(1);
        pack_tile(dst, cb_out);
        o.push_back(1);
        tile_regs_release();
    };

    if (a_col != SK_NO_COL) {
        xb.wait_front(KA);
        product(cb_x, KA, cb_nn);  // wo_a's column, bf16 as the reference's
        xb.pop_front(KA);
        // its FP8 QDQ (kernels/sk_qkv_compute.cpp's, group 32 = a tile row)
        nn.wait_front(1);
        reconfig_data_format_srca(cb_nn);
        copy_init(cb_nn);
        abs_tile_init();
        tile_regs_acquire();
        copy_tile(cb_nn, 0, 0);
        abs_tile(0);
        pack_one(0, cb_abs);
        absb.wait_front(1);
        scal.wait_front(1);
        reconfig_data_format(cb_abs, cb_scaler);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs, cb_scaler, cb_scale);
        tile_regs_acquire();
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs, cb_scaler, 0, 0, 0);
        reduce_uninit();
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sk_qdq_scale, (8), 0, VectorMode::C)));
        pack_one(0, cb_scale);
        absb.pop_front(1);
        scale.wait_front(1);
        reconfig_data_format_srca(cb_scale);
        unary_bcast_init<BroadcastType::COL>(cb_scale);
        tile_regs_acquire();
        unary_bcast<BroadcastType::COL>(cb_scale, 0, 0);
        pack_one(0, cb_sbc);
        unary_bcast_uninit<BroadcastType::COL>(cb_scale);
        scale.pop_front(1);
        sbc.wait_front(1);
        reconfig_data_format_srca(cb_nn);
        copy_init(cb_nn);
        MATH((SFPU_BINARY_INIT(unused)));
        tile_regs_acquire();
        copy_tile(cb_nn, 0, 0);
        reconfig_data_format_srca(cb_sbc);
        copy_init(cb_sbc);
        copy_tile(cb_sbc, 0, 1);
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sk_qdq, (8), 0, 1, 0, VectorMode::RC)));
        pack_one(0, cb_a8);
        sbc.pop_front(1);
        nn.pop_front(1);
    }

    if (n_b) {
        xbb.wait_front(KB);
        for (uint32_t u = 0; u < n_b; ++u) {
            product(cb_xb, KB, cb_bo);  // a wo_b partial, bf16 as the reference's
        }
        xbb.pop_front(KB);
    }

    if (is_fin) {  // the reduce-scatter's sum, (s0 + s1) + (s2 + s3), fp32, packed bf16
        sum.wait_front(4);
        reconfig_data_format(cb_sum, cb_sum);
        add_init(cb_sum, cb_sum);
        tile_regs_acquire();
        add_tiles(cb_sum, cb_sum, 0, 1, 0);
        add_tiles(cb_sum, cb_sum, 2, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_t32);
        t32.reserve_back(2);
        pack_tile(0, cb_t32);
        pack_tile(1, cb_t32);
        t32.push_back(2);
        tile_regs_release();
        sum.pop_front(4);
        t32.wait_front(2);
        reconfig_data_format(cb_t32, cb_t32);
        add_init(cb_t32, cb_t32);
        tile_regs_acquire();
        add_tiles(cb_t32, cb_t32, 0, 1, 0);
        if constexpr (POST) {  // h to the output and again for the mix (the writer pops cb_y)
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_y);
            DataflowBuffer yo(cb_y), ho(cb_h);
            yo.reserve_back(1);
            ho.reserve_back(1);
            pack_tile(0, cb_y);
            pack_tile(0, cb_h);
            yo.push_back(1);
            ho.push_back(1);
            tile_regs_release();
        } else {
            pack_one(0, cb_y);
        }
        t32.pop_front(2);
        if constexpr (POST) {
            // new_j = post_j * h + sum_i comb[i][j] * res_i as mhc_mix_compute.cpp at BLOCK 1 (bf16 h through
            // SrcA, fp32 operands unpacked to DST, a multiply then addcmuls in term order)
            constexpr uint32_t NJ = 4, NK = 5, IN = 1, COEF = 2, ONE = 0x3F800000u;
            DataflowBuffer res(cb_res), cf(cb_coef), hb(cb_h), nw(cb_new);
            hb.wait_front(1);
            res.wait_front(4);
            cf.wait_front(NJ * NK);
            reconfig_data_format_srca(cb_res);
            copy_init(cb_res);
            pack_reconfig_data_format(cb_new);
            nw.reserve_back(NJ);
            for (uint32_t j = 0; j < NJ; ++j) {
                tile_regs_acquire();
                copy_tile(cb_coef, j * NK, COEF);
                reconfig_data_format_srca(cb_coef, cb_h);
                copy_init(cb_h);
                mul_binary_tile_init();
                copy_tile(cb_h, 0, IN);
                mul_binary_tile(IN, COEF, 0);
                reconfig_data_format_srca(cb_h, cb_res);
                copy_init(cb_res);
                addcmul_tile_init();
                for (uint32_t k = 1; k < NK; ++k) {
                    copy_tile(cb_coef, j * NK + k, COEF);
                    copy_tile(cb_res, k - 1, IN);
                    addcmul_tile<DataFormat::Float32>(0, IN, COEF, 0, ONE);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_new, j);
                tile_regs_release();
            }
            nw.push_back(NJ);
            hb.pop_front(1);
            res.pop_front(4);
            cf.pop_front(NJ * NK);
        }
    }
}
