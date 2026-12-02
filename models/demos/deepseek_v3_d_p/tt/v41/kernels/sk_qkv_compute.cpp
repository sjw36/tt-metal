// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the q / kv projection chain (tt/v41/sk_attn.py SkQKV; kernels/sk_qkv_reader.cpp has the dataflow).
// fp32 DST throughout (HiFi2 for the products, as DecodeDense).
//
//   owner p:  part = x @ W[:, p] over KT tiles (DecodeDense's order) -> cb_part (bf16);
//             y = (s0 + s1) + (s2 + s3) of the TP partials (cb_sum) -> cb_y (bf16);
//             stat = (y * y) @ ones -> cb_stat (fp32: every column the row's sum of squares);
//             n = (y * r[g]) * gamma (row broadcast) -> cb_n (bf16, to DRAM) and cb_nn;
//             p < NA: the FP8 QDQ of n (kernels/qdq_compute.cpp's code, group 32 = a tile row) -> cb_q8;
//   hub:      r_q = rsqrt((A0 @ ones + A1 @ ones) * (1 / Wq) + eps), r_kv = rsqrt(A2 @ ones * (1 / Wkv) + eps)
//             -> cb_rout (fp32, two tiles);
//   every core: its wq_b columns, xb @ wq_b[:, j] over KB tiles -> cb_qo (bf16).
//
// compile_time_args = [cb_x, cb_w, cb_xb, cb_sum, cb_ones, cb_r, cb_g, cb_scaler, cb_a, cb_t32, cb_z, cb_abs,
//                      cb_scale, cb_sbc, cb_nn, cb_part, cb_y, cb_stat, cb_n, cb_q8, cb_rout, cb_qo, KT, KB, BLK, NA,
//                      eps_bits, inv_wq_bits, inv_wkv_bits, KVW, NK, cb_cos, cb_sin, cb_trans, cb_rot, cb_sini,
//                      cb_cosi, cb_nr, cb_k8, RND_MUL, RND_ADD]
// KVW (V41_SK_ATTN=...,kvw), kv owner p: n -> cb_nn as well; the last
// two columns (the RoPE dims) RoPE'd by rotary_embedding_llama's op sequence (kernels/ska_round.hpp, bf16
// intermediates, each product rounded RND_MUL and the sum RND_ADD in DST as the op's bf16 DST does)
// -> cb_nr; the FP8 QDQ of that tile as above, packed bfloat8_b -> cb_k8 for the writer (the packer's
// bfloat8_b from fp32 DST rounds half away from zero, as the reference tilize does: exact). Element- and row-local.
// runtime args      = [is_hub, p (0xFFFF: none), n_q]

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
#include "api/dataflow/dataflow_buffer.h"
#include "ska_round.hpp"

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
    const uint32_t is_hub = get_arg_val<uint32_t>(0);
    const uint32_t p = get_arg_val<uint32_t>(1);
    const uint32_t n_q = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_xb = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(3);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(4);
    constexpr uint32_t cb_r = get_compile_time_arg_val(5);
    constexpr uint32_t cb_g = get_compile_time_arg_val(6);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(7);
    constexpr uint32_t cb_a = get_compile_time_arg_val(8);
    constexpr uint32_t cb_t32 = get_compile_time_arg_val(9);
    constexpr uint32_t cb_z = get_compile_time_arg_val(10);
    constexpr uint32_t cb_abs = get_compile_time_arg_val(11);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(12);
    constexpr uint32_t cb_sbc = get_compile_time_arg_val(13);
    constexpr uint32_t cb_nn = get_compile_time_arg_val(14);
    constexpr uint32_t cb_part = get_compile_time_arg_val(15);
    constexpr uint32_t cb_y = get_compile_time_arg_val(16);
    constexpr uint32_t cb_stat = get_compile_time_arg_val(17);
    constexpr uint32_t cb_n = get_compile_time_arg_val(18);
    constexpr uint32_t cb_q8 = get_compile_time_arg_val(19);
    constexpr uint32_t cb_rout = get_compile_time_arg_val(20);
    constexpr uint32_t cb_qo = get_compile_time_arg_val(21);
    constexpr uint32_t KT = get_compile_time_arg_val(22);
    constexpr uint32_t KB = get_compile_time_arg_val(23);
    constexpr uint32_t BLK = get_compile_time_arg_val(24);
    constexpr uint32_t NA = get_compile_time_arg_val(25);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(26);
    constexpr uint32_t INV_WQ = get_compile_time_arg_val(27);
    constexpr uint32_t INV_WKV = get_compile_time_arg_val(28);
    constexpr uint32_t KVW = get_compile_time_arg_val(29);
    constexpr uint32_t NK = get_compile_time_arg_val(30);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(31);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(32);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(33);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(34);
    constexpr uint32_t cb_sini = get_compile_time_arg_val(35);
    constexpr uint32_t cb_cosi = get_compile_time_arg_val(36);
    constexpr uint32_t cb_nr = get_compile_time_arg_val(37);
    constexpr uint32_t cb_k8 = get_compile_time_arg_val(38);
    constexpr uint32_t RND_MUL = get_compile_time_arg_val(39);
    constexpr uint32_t RND_ADD = get_compile_time_arg_val(40);

    DataflowBuffer xb(cb_x), wb(cb_w), xbb(cb_xb), sum(cb_sum), ones(cb_ones), rb(cb_r), gb(cb_g), scal(cb_scaler);
    DataflowBuffer ab(cb_a), t32(cb_t32), zb(cb_z), absb(cb_abs), scale(cb_scale), sbc(cb_sbc), nn(cb_nn);
    DataflowBuffer part(cb_part), yb(cb_y), stat(cb_stat), nb(cb_n), q8(cb_q8), rout(cb_rout), qo(cb_qo);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_part);

    // one column: DST[0] = sum over K of row[k] @ W[k, j], the weight blocks in order from cb_w (DecodeDense's order)
    auto product = [&](uint32_t cb_row, uint32_t kt, uint32_t cb_out) {
        reconfig_data_format(cb_w, cb_row);  // matmul: in1 -> srcA, in0 -> srcB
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

    const bool qdq = p != SK_NO_COL && (p < NA || KVW);  // a q owner, or a kv owner under KVW
    if (p != SK_NO_COL) {
        // the partial
        xb.wait_front(KT);
        product(cb_x, KT, cb_part);
        xb.pop_front(KT);

        // the all-reduce's sum, (s0 + s1) + (s2 + s3), in fp32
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
        pack_one(0, cb_y);
        t32.pop_front(2);

        // the row's sum of squares: (y * y) @ ones
        yb.wait_front(1);
        reconfig_data_format(cb_y, cb_y);
        mul_init(cb_y, cb_y);
        tile_regs_acquire();
        mul_tiles(cb_y, cb_y, 0, 0, 0);
        pack_one(0, cb_z);
        zb.wait_front(1);
        ones.wait_front(1);
        reconfig_data_format(cb_ones, cb_z);
        matmul_init(cb_z, cb_ones);
        tile_regs_acquire();
        matmul_tiles(cb_z, cb_ones, 0, 0, 0);
        pack_one(0, cb_stat);
        zb.pop_front(1);

        // normalize: (y * r) * gamma
        rb.wait_front(2);
        gb.wait_front(1);
        reconfig_data_format(cb_y, cb_r);
        mul_init(cb_y, cb_r);
        tile_regs_acquire();
        mul_tiles(cb_y, cb_r, 0, p < NA ? 0 : 1, 0);
        pack_one(0, cb_t32);
        yb.pop_front(1);
        t32.wait_front(1);
        reconfig_data_format(cb_t32, cb_g);
        mul_bcast_rows_init(cb_t32, cb_g);
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_t32, cb_g, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_n);
        nb.reserve_back(1);
        pack_tile(0, cb_n);
        nb.push_back(1);
        if (qdq) {
            nn.reserve_back(1);
            pack_tile(0, cb_nn);
            nn.push_back(1);
        }
        tile_regs_release();
        t32.pop_front(1);

        uint32_t cb_src = cb_nn;  // the QDQ's input
        if constexpr (KVW) {
            if (p >= NA && p - NA >= NK - 2) {  // a RoPE column: rotary_embedding_llama's sequence, bf16 interms
                DataflowBuffer cs(cb_cos), sn(cb_sin), tr(cb_trans);
                cs.wait_front(1);
                sn.wait_front(1);
                tr.wait_front(1);
                reconfig_data_format(cb_trans, cb_nn);  // matmul: in1 -> srcA, in0 -> srcB
                pack_reconfig_data_format(cb_rot);
                rope_tail_rnd<RND_MUL, RND_ADD, cb_nn, cb_cos, cb_sin, cb_trans, cb_rot, cb_sini, cb_cosi, cb_nr>();
                cs.pop_front(1);
                sn.pop_front(1);
                tr.pop_front(1);
                cb_src = cb_nr;
            }
        }
        if (qdq) {
            // FP8 QDQ of n (kernels/qdq_compute.cpp, one tile, group 32)
            DataflowBuffer src(cb_src);
            src.wait_front(1);
            reconfig_data_format_srca(cb_src);
            copy_init(cb_src);
            abs_tile_init();
            tile_regs_acquire();
            copy_tile(cb_src, 0, 0);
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
            reconfig_data_format_srca(cb_src);
            copy_init(cb_src);
            MATH((SFPU_BINARY_INIT(unused)));
            tile_regs_acquire();
            copy_tile(cb_src, 0, 0);
            reconfig_data_format_srca(cb_sbc);
            copy_init(cb_sbc);
            copy_tile(cb_sbc, 0, 1);
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sk_qdq, (8), 0, 1, 0, VectorMode::RC)));
            pack_one(0, p < NA ? cb_q8 : cb_k8);  // kv: bfloat8_b, the pool's rows' exponent groups
            sbc.pop_front(1);
            src.pop_front(1);
        }
    }

    if (is_hub) {
        ab.wait_front(3);
        ones.wait_front(1);
        reconfig_data_format(cb_ones, cb_a);
        matmul_init(cb_a, cb_ones);
        tile_regs_acquire();
        matmul_tiles(cb_a, cb_ones, 0, 0, 0);
        matmul_tiles(cb_a, cb_ones, 1, 0, 0);
        matmul_tiles(cb_a, cb_ones, 2, 0, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_WQ);
        add_unary_tile(0, EPS_BITS);
        mul_unary_tile(1, INV_WKV);
        add_unary_tile(1, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        rsqrt_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_rout);
        rout.reserve_back(2);
        pack_tile(0, cb_rout);
        pack_tile(1, cb_rout);
        rout.push_back(2);
        tile_regs_release();
        ab.pop_front(3);
    }

    if (n_q) {
        xbb.wait_front(KB);
        for (uint32_t u = 0; u < n_q; ++u) {
            product(cb_xb, KB, cb_qo);
        }
        xbb.pop_front(KB);
    }
}
