// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the decode router's top-k (tt/v41/sk_moe.py SkTopk; kernels/sk_topk_dm.cpp has the dataflow). A column
// core: its logits tile (bf16) -> sqrt(softplus(x)) in fp32 (beta 1, threshold 20, moe_gate_common_compute.hpp's
// apply_score_func) -> cb_u (fp32, the unbiased scores the weights are gathered from); then cb_u + the bias tile
// with the FPU in fp32 DST (its add_bias: the score unpacked through SrcA as TF32) -> cb_b (fp32, the sort keys).
//
// With GATE (V41_SK_MOE=...,gate) a column core first computes the logits tile itself: its K segment's
// matvec (HiFi4, fp32 DST, as the record's gate matmul), plus the helpers' fp32 partials in order (SFPU, exact), packed
// bf16 (the chip partial, as the record's matmul output) -> cb_gc; then the four chip partials (s0 + s1) + (s2 + s3)
// in fp32 (SFPU, exact; the same order on every chip), packed bf16 -> cb_l. A helper: its segment's partial -> cb_gp.
//
// compile_time_args = [cb_l, cb_bias, cb_u, cb_b, GATE, cb_gx, cb_gw, cb_gp, cb_grecv, cb_gc, cb_gsum, LQ, KS, TP]
// runtime args      = [is_col, grole (0, 1 column, 2 helper)]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t is_col = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_l = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(1);
    constexpr uint32_t cb_u = get_compile_time_arg_val(2);
    constexpr uint32_t cb_b = get_compile_time_arg_val(3);
    constexpr uint32_t GATE = get_compile_time_arg_val(4);
    constexpr uint32_t cb_gx = get_compile_time_arg_val(5);
    constexpr uint32_t cb_gw = get_compile_time_arg_val(6);
    constexpr uint32_t cb_gp = get_compile_time_arg_val(7);
    constexpr uint32_t cb_grecv = get_compile_time_arg_val(8);
    constexpr uint32_t cb_gc = get_compile_time_arg_val(9);
    constexpr uint32_t cb_gsum = get_compile_time_arg_val(10);
    constexpr uint32_t LQ = get_compile_time_arg_val(11);
    constexpr uint32_t KS = get_compile_time_arg_val(12);
    constexpr uint32_t TP = get_compile_time_arg_val(13);
    DataflowBuffer lb(cb_l), bb(cb_bias), ub(cb_u), kb(cb_b);
    (void)is_col;
    if constexpr (GATE) {
        static_assert(TP == 4, "the sum is (s0 + s1) + (s2 + s3)");
        const uint32_t grole = get_arg_val<uint32_t>(1);
        if (grole == 0) {
            return;
        }
        DataflowBuffer gx(cb_gx), gw(cb_gw), gp(cb_gp), gr(cb_grecv), gc(cb_gc), gs(cb_gsum);
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_gx, cb_gw, cb_gp);
        // this core's K segment: DST[0] = sum_t x[0, k] @ W[k, n] in fp32
        gx.wait_front(LQ);
        gw.wait_front(LQ);
        reconfig_data_format(cb_gw, cb_gx);
        pack_reconfig_data_format(cb_gp);
        matmul_init(cb_gx, cb_gw);
        tile_regs_acquire();
        for (uint32_t t = 0; t < LQ; ++t) {
            matmul_tiles(cb_gx, cb_gw, t, t, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        gp.reserve_back(1);
        pack_tile(0, cb_gp);
        gp.push_back(1);
        tile_regs_release();
        gx.pop_front(LQ);
        gw.pop_front(LQ);
        if (grole == 2) {
            return;  // the writer sends it
        }
        // the chip partial: ((p0 + p1) + p2) + .. in fp32 (unpacked to DST as fp32), packed bf16
        gp.wait_front(1);
        gr.wait_front(KS - 1);
        reconfig_data_format_srca(cb_gp);
        copy_init(cb_gp);
        tile_regs_acquire();
        copy_tile(cb_gp, 0, 0);
        reconfig_data_format_srca(cb_grecv);
        copy_init(cb_grecv);
        add_binary_tile_init();
        for (uint32_t q = 0; q + 1 < KS; ++q) {
            copy_tile(cb_grecv, q, 1);
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_gc);
        gc.reserve_back(1);
        pack_tile(0, cb_gc);
        gc.push_back(1);
        tile_regs_release();
        gp.pop_front(1);
        gr.pop_front(KS - 1);
        // the logits tile: (s0 + s1) + (s2 + s3) of the four chip partials, fp32, packed bf16
        gs.wait_front(TP);
        reconfig_data_format_srca(cb_gsum);
        copy_init(cb_gsum);
        tile_regs_acquire();
        for (uint32_t q = 0; q < TP; ++q) {
            copy_tile(cb_gsum, q, q);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_l);
        lb.reserve_back(1);
        pack_tile(0, cb_l);
        lb.push_back(1);
        tile_regs_release();
        gs.pop_front(TP);
    } else {
        if (!is_col) {
            return;
        }
        compute_kernel_hw_startup(cb_l, cb_bias, cb_u);
    }
    lb.wait_front(1);
    reconfig_data_format_srca(cb_l);
    copy_init(cb_l);
    tile_regs_acquire();
    copy_tile(cb_l, 0, 0);
    softplus_tile_init();
    softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);
    sqrt_tile_init();
    sqrt_tile(0);
    tile_regs_commit();
    ub.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_u);
    pack_tile(0, cb_u);
    tile_regs_release();
    ub.push_back(1);
    lb.pop_front(1);

    ub.wait_front(1);
    bb.wait_front(1);
    reconfig_data_format(cb_u, cb_bias);
    add_init(cb_u, cb_bias);
    tile_regs_acquire();
    add_tiles(cb_u, cb_bias, 0, 0, 0);
    tile_regs_commit();
    kb.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_b);
    pack_tile(0, cb_b);
    tile_regs_release();
    kb.push_back(1);
    bb.pop_front(1);
}
