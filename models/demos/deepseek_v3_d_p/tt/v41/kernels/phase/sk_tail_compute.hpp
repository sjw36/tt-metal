// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_tail_compute.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_tail_compute.cpp (CTO = 0, RT0 = 0). Converted
// mechanically: no other change to the body.
#pragma once
// Compute of the decode MoE's tail as one program a chip (tt/v41/sk_moe.py SkMoeTail; kernels/sk_tail_reader.cpp has
// the dataflow). A worker: for each of its TPC column tiles, the K + 1 products (the top-k slots' rows times their
// weights, then the shared partial times 1.0) accumulated in fp32 DST (moe_tail_compute.cpp's column-broadcast MAC),
// packed bf16 -> cb_out. A final owner then: (s0 + s1) + (s2 + s3) of each tile's four chip partials in fp32
// (SkOut's order), packed bf16 -> cb_y.
//
// compile_time_args = [TPC, K1, cb_act, cb_score, cb_out, cb_sum, cb_t32, cb_y, TP]
// runtime args      = [is_worker, is_fin]

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/dataflow/dataflow_buffer.h"

#include "phase/skp_fmt.hpp"  // the skp:: shims of the format-reading compute API calls; the API itself unless SKP_SHIMS

template <uint32_t CTO>
inline void phase_sk_tail_compute(const uint32_t RT0) {
    const uint32_t is_worker = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t is_fin = get_arg_val<uint32_t>(RT0 + 1);
    constexpr uint32_t TPC = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t K1 = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_act = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_score = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_t32 = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t cb_y = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t TP = get_compile_time_arg_val(CTO + 8);
    static_assert(TP == 4, "the sum is (p0 + p1) + (p2 + p3)");
    constexpr uint32_t POST = get_compile_time_arg_val(CTO + 9);  // hc_post as the owners' epilogue
    constexpr uint32_t cb_res = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t cb_h = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t cb_new = get_compile_time_arg_val(CTO + 13);
    constexpr uint32_t POST_NOMIX = get_compile_time_arg_val(CTO + 14);  // timing only
    if (!is_worker) {
        return;
    }
    DataflowBuffer act(cb_act), score(cb_score), out(cb_out), sum(cb_sum), t32(cb_t32), yb(cb_y);
    skp::startup(cb_act, cb_score, cb_out);
    bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_act, cb_score);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MATH_FIDELITY>(
        cb_act, cb_score, 1)));
    skp::reconf_ab(cb_act, cb_score);
    score.wait_front(K1);
    act.wait_front(K1 * TPC);
    for (uint32_t jj = 0; jj < TPC; ++jj) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < K1; ++k) {
            mul_tiles_bcast_cols(cb_act, cb_score, jj * K1 + k, k, 0);
        }
        tile_regs_commit();
        out.reserve_back(1);
        skp::pack_reconf(cb_out);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
    }
    act.pop_front(K1 * TPC);
    score.pop_front(K1);
    if (!is_fin) {
        return;
    }
    sum.wait_front(TP * TPC);
    for (uint32_t jj = 0; jj < TPC; ++jj) {
        const uint32_t s = jj * TP;
        skp::reconf_ab(cb_sum, cb_sum);
        add_init(cb_sum, cb_sum);
        tile_regs_acquire();
        add_tiles(cb_sum, cb_sum, s + 0, s + 1, 0);
        add_tiles(cb_sum, cb_sum, s + 2, s + 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        skp::pack_reconf(cb_t32);
        t32.reserve_back(2);
        pack_tile(0, cb_t32);
        pack_tile(1, cb_t32);
        t32.push_back(2);
        tile_regs_release();
        t32.wait_front(2);
        skp::reconf_ab(cb_t32, cb_t32);
        add_init(cb_t32, cb_t32);
        tile_regs_acquire();
        add_tiles(cb_t32, cb_t32, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        skp::pack_reconf(cb_y);
        yb.reserve_back(1);
        pack_tile(0, cb_y);
        yb.push_back(1);
        if constexpr (POST) {  // h again, for the mix (the writer pops cb_y)
            DataflowBuffer hb(cb_h);
            hb.reserve_back(1);
            pack_tile(0, cb_h);
            hb.push_back(1);
        }
        tile_regs_release();
        t32.pop_front(2);
    }
    sum.pop_front(TP * TPC);
    if constexpr (POST) {
        // new_j = post_j * h + sum_i comb[i][j] * res_i, as mhc_mix_compute.cpp does it at BLOCK 1 (the
        // bf16 h through SrcA, the fp32 operands unpacked to DST, one multiply then addcmuls in term order)
        constexpr uint32_t NS = 4, NJ = 4, NK = NS + 1;
        constexpr uint32_t ONE = 0x3F800000u;
        constexpr uint32_t IN = TPC, COEF = TPC + 1;  // accumulators 0 .. TPC - 1, as the mix kernel's BLOCK
        static_assert(TPC + 2 <= 4, "the accumulators, the input and the coefficient in half of DST");
        DataflowBuffer res(cb_res), cf(cb_coef), hb(cb_h), nw(cb_new);
        hb.wait_front(TPC);
        res.wait_front(NS * TPC);
        cf.wait_front(NJ * NK);
        skp::reconf_a(cb_res);
        skp::copy_init(cb_res);
        skp::pack_reconf(cb_new);
        nw.reserve_back(TPC * NJ);  // unit-major: tile jj * NJ + j
        for (uint32_t j = 0; j < NJ && !POST_NOMIX; ++j) {
            tile_regs_acquire();
            skp::copy_tile(cb_coef, j * NK, COEF);
            skp::reconf_a(cb_h);
            skp::copy_init(cb_h);
            mul_binary_tile_init();
            for (uint32_t jj = 0; jj < TPC; ++jj) {
                skp::copy_tile(cb_h, jj, IN);
                mul_binary_tile(IN, COEF, jj);
            }
            skp::reconf_a(cb_res);
            skp::copy_init(cb_res);
            addcmul_tile_init();
            for (uint32_t k = 1; k < NK; ++k) {
                skp::copy_tile(cb_coef, j * NK + k, COEF);
                for (uint32_t jj = 0; jj < TPC; ++jj) {
                    skp::copy_tile(cb_res, jj * NS + k - 1, IN);
                    addcmul_tile<DataFormat::Float32>(jj, IN, COEF, jj, ONE);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t jj = 0; jj < TPC; ++jj) {
                pack_tile<true>(jj, cb_new, jj * NJ + j);
            }
            tile_regs_release();
        }
        nw.push_back(TPC * NJ);
        hb.pop_front(TPC);
        res.pop_front(NS * TPC);
        cf.pop_front(NJ * NK);
    }
}
