// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_split_hub_compute.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework); the standalone
// kernel is the wrapper kernels/sk_split_hub_compute.cpp (CTO = 0, RT0 = 0). Converted mechanically: no other
// change to the body but the hub reader's connection index word and two end-of-phase CB pops.
#pragma once
// The mHC site's split as one program (tt/v41/sk_mhc.py SkSplit): the hub's compute.
//
// 1. the S K-split partials summed in split order (fp32 in DST, SFPU adds of exact fp32 copies): the chip's
//    partial mixes and share of mean(x^2) + eps, what fused_project's ttnn.sum gives;
// 2. the TP group's four sums added in chip order (as the all-gather + ttnn.sum of V41_MHC_TP_SUM=gather): R, packed
//    twice (cb_r for the reader's coefficient, cb_r2 kept here);
// 3. the mix: R times rsqrt(R[:, mix_col]) per row (mhc_mix_compute.cpp with COEF_RSQRT, J = N = 1): the mixes;
// 4. mhc_split_sinkhorn_compute.cpp's matmul form, its helpers copied unchanged: comb, pre, post.
//
// compile_time_args = [cb_p, cb_s, cb_t, cb_r, cb_r2, cb_coef, cb_mixes, cb_consts, cb_pre, cb_post, cb_comb,
//                      cb_ma, cb_mb, cb_rs, cb_recip, cb_tmp, S, TP, iters, eps_bits]

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/mhc_split_sinkhorn/device/kernels/compute/mhc_sinkhorn_sfpu.h"

#include "phase/skp_fmt.hpp"  // the skp:: shims of the format-reading compute API calls; the API itself unless SKP_SHIMS
#include "phase/skz.hpp"  // SKZ(name) a device-profiler zone under -DSKZ_ZONES, else nothing

template <uint32_t CTO>
struct SplitHubCompute {
static constexpr uint32_t CB_P = get_compile_time_arg_val(CTO + 0);
static constexpr uint32_t CB_S = get_compile_time_arg_val(CTO + 1);
static constexpr uint32_t CB_T = get_compile_time_arg_val(CTO + 2);
static constexpr uint32_t CB_R = get_compile_time_arg_val(CTO + 3);
static constexpr uint32_t CB_R2 = get_compile_time_arg_val(CTO + 4);
static constexpr uint32_t CB_COEF = get_compile_time_arg_val(CTO + 5);
static constexpr uint32_t CB_MIXES = get_compile_time_arg_val(CTO + 6);
static constexpr uint32_t CB_CONSTS = get_compile_time_arg_val(CTO + 7);
static constexpr uint32_t CB_PRE = get_compile_time_arg_val(CTO + 8);
static constexpr uint32_t CB_POST = get_compile_time_arg_val(CTO + 9);
static constexpr uint32_t CB_COMB = get_compile_time_arg_val(CTO + 10);
static constexpr uint32_t CB_MA = get_compile_time_arg_val(CTO + 11);
static constexpr uint32_t CB_MB = get_compile_time_arg_val(CTO + 12);
static constexpr uint32_t CB_RS = get_compile_time_arg_val(CTO + 13);
static constexpr uint32_t CB_RECIP = get_compile_time_arg_val(CTO + 14);
static constexpr uint32_t CB_TMP = get_compile_time_arg_val(CTO + 15);
static constexpr uint32_t S = get_compile_time_arg_val(CTO + 16);
static constexpr uint32_t TP = get_compile_time_arg_val(CTO + 17);
static constexpr bool SFPU_SINKHORN = get_compile_time_arg_val(CTO + 20) != 0;
static constexpr uint32_t CB_LOG = get_compile_time_arg_val(CTO + 21);
static constexpr uint32_t CB_SKIN = get_compile_time_arg_val(CTO + 22);
static constexpr uint32_t CB_SKOUT = get_compile_time_arg_val(CTO + 23);

// mhc_split_sinkhorn_compute.cpp's constant tiles
static constexpr uint32_t SEL_PRE = 0, SEL_POST = 1, SEL_COMB = 2;
static constexpr uint32_t BASE_PRE = 3, BASE_POST = 4, BASE_COMB = 5;
static constexpr uint32_t RB = 6, CB_COL = 7;
static constexpr uint32_t TWO_BITS = 0x40000000u;  // 2.0f

// --- mhc_split_sinkhorn_compute.cpp's helpers; noinline, one copy a kernel instead of one a call site: the hub
// core's three-phase program was 48 B over the 70,656 B kernel config ring with them inlined ---
static __attribute__((noinline)) void mm(  // one copy (the kernel config ring)
uint32_t a, uint32_t b_tile, uint32_t out) {
    CircularBuffer cb_a(a), cb_out(out);
    cb_a.wait_front(1);
    skp::reconf_ab(a, CB_CONSTS);
    matmul_init(a, CB_CONSTS);
    tile_regs_acquire();
    matmul_tiles(a, CB_CONSTS, 0, b_tile, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_out.reserve_back(1);
    pack_tile(0, out);
    cb_out.push_back(1);
    tile_regs_release();
}

static __attribute__((noinline)) void add_bias(  // one copy (the kernel config ring)
uint32_t a, uint32_t b_tile, uint32_t out) {
    CircularBuffer cb_a(a), cb_out(out);
    cb_a.wait_front(1);
    skp::reconf_ab(a, CB_CONSTS);
    add_tiles_init(a, CB_CONSTS);
    tile_regs_acquire();
    add_tiles(a, CB_CONSTS, 0, b_tile, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_out.reserve_back(1);
    pack_tile(0, out);
    cb_out.push_back(1);
    tile_regs_release();
    cb_a.pop_front(1);
}

static __attribute__((noinline)) void mul(  // one copy (the kernel config ring)
uint32_t a, uint32_t b, uint32_t out) {
    CircularBuffer cb_a(a), cb_b(b), cb_out(out);
    cb_a.wait_front(1);
    cb_b.wait_front(1);
    skp::reconf_ab(a, b);
    mul_tiles_init(a, b);
    tile_regs_acquire();
    mul_tiles(a, b, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_out.reserve_back(1);
    pack_tile(0, out);
    cb_out.push_back(1);
    tile_regs_release();
    cb_a.pop_front(1);
    cb_b.pop_front(1);
}

static constexpr uint32_t OP_EXP = 0, OP_SIGMOID = 1, OP_RECIP = 2, OP_ADD_EPS = 3, OP_MUL2 = 4, OP_RECIP_EPS = 5, OP_COPY = 6;

static __attribute__((noinline)) void unary(  // one copy (the kernel config ring)
uint32_t a, uint32_t op, uint32_t scalar_bits, uint32_t out) {
    CircularBuffer cb_a(a), cb_out(out);
    cb_a.wait_front(1);
    skp::reconf_a(a);
    skp::copy_init(a);
    tile_regs_acquire();
    skp::copy_tile(a, 0, 0);
    if (op == OP_EXP) {
        unary_min_tile_init();
        unary_min_tile(0, 0x42a00000u);  // min(x, 80.0f)
        exp_tile_init();
        exp_tile(0);
    } else if (op == OP_SIGMOID) {
        sigmoid_tile_init();
        sigmoid_tile(0);
    } else if (op == OP_RECIP) {
        recip_tile_init();
        recip_tile(0);
    } else if (op == OP_RECIP_EPS) {
        binop_with_scalar_tile_init();
        add_unary_tile(0, scalar_bits);
        recip_tile_init();
        recip_tile(0);
    } else if (op == OP_ADD_EPS) {
        binop_with_scalar_tile_init();
        add_unary_tile(0, scalar_bits);
    } else if (op == OP_MUL2) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scalar_bits);
    }  // OP_COPY: copy_tile only, no SFPU
    tile_regs_commit();
    tile_regs_wait();
    cb_out.reserve_back(1);
    pack_tile(0, out);
    cb_out.push_back(1);
    tile_regs_release();
    cb_a.pop_front(1);
}

static FORCE_INLINE void normalize(uint32_t m_in, uint32_t k_tile, bool use_eps, uint32_t eps_bits, uint32_t m_out) {
    mm(m_in, k_tile, CB_RS);                                              // RS = m_in @ K
    unary(CB_RS, use_eps ? OP_RECIP_EPS : OP_RECIP, eps_bits, CB_RECIP);  // RECIP = 1/(RS[+eps])
    mul(m_in, CB_RECIP, m_out);                                           // m_out = m_in * RECIP
}

// sum `n` tiles of `cb` (exact fp32 copies, SFPU adds in order) into one tile packed to `out` (and `out2` if set)
static __attribute__((noinline)) void sum_tiles(  // one copy (the kernel config ring)
uint32_t cb, uint32_t n, uint32_t out, uint32_t out2) {
    CircularBuffer in(cb), o(out);
    in.wait_front(n);
    skp::reconf_a(cb);
    skp::copy_init(cb);
    tile_regs_acquire();
    skp::copy_tile(cb, 0, 0);
    add_binary_tile_init();
    for (uint32_t i = 1; i < n; ++i) {
        skp::copy_tile(cb, i, 1);
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    o.reserve_back(1);
    pack_tile(0, out);
    o.push_back(1);
    if (out2 != out) {
        CircularBuffer o2(out2);
        o2.reserve_back(1);
        pack_tile(0, out2);
        o2.push_back(1);
    }
    tile_regs_release();
    in.pop_front(n);
}
    static void run(const uint32_t RT0) {
    constexpr uint32_t iters = get_compile_time_arg_val(CTO + 18);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(CTO + 19);
    skp::startup(CB_P, CB_CONSTS, CB_S);  // must precede any other compute work

    // 1. the chip's sum of the K splits; 2. the TP sum
    SKZ_ONLY({ SKZ("SKZ-HC-PWAIT"); CircularBuffer(CB_P).wait_front(S); }) { SKZ("SKZ-HC-PSUM"); sum_tiles(CB_P, S, CB_S, CB_S); }
    SKZ_ONLY({ SKZ("SKZ-HC-TWAIT"); CircularBuffer(CB_T).wait_front(TP); }) { SKZ("SKZ-HC-TSUM"); sum_tiles(CB_T, TP, CB_R, CB_R2); }

    // 3. the mix: mixes = R * rsqrt(coefficient), the coefficient the reader's column broadcast of R[:, mix_col]
    {
        CircularBuffer r2(CB_R2), coef(CB_COEF), mx(CB_MIXES); SKZ("SKZ-HC-MIX");
        r2.wait_front(1);
        coef.wait_front(1);
        skp::reconf_a(CB_COEF);
        skp::copy_init(CB_COEF);
        tile_regs_acquire();
        skp::copy_tile(CB_COEF, 0, 1);
        rsqrt_tile_init();
        rsqrt_tile(1);
        skp::copy_tile(CB_R2, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        mx.reserve_back(1);
        pack_tile(0, CB_MIXES);
        mx.push_back(1);
        tile_regs_release();
        r2.pop_front(1);
        coef.pop_front(1);
    }

    // 4. mhc_split_sinkhorn_compute.cpp's token tile, the matmul form
    CircularBuffer cb_consts(CB_CONSTS), cb_mixes(CB_MIXES);
    cb_consts.wait_front(8);
    cb_mixes.wait_front(1);
    { SKZ("SKZ-HC-PP");
    if constexpr (SFPU_SINKHORN) {
        mm(CB_MIXES, SEL_COMB, CB_TMP);
        add_bias(CB_TMP, BASE_COMB, CB_LOG);
    } else {
        mm(CB_MIXES, SEL_COMB, CB_TMP);
        add_bias(CB_TMP, BASE_COMB, CB_MA);
        unary(CB_MA, OP_EXP, 0, CB_MB);                   // m = exp(logits)  -> MB
        normalize(CB_MB, RB, false, 0, CB_MA);            // row softmax (no eps) -> MA
        unary(CB_MA, OP_ADD_EPS, eps_bits, CB_MB);        // m = softmax + eps -> MB
        normalize(CB_MB, CB_COL, true, eps_bits, CB_MA);  // first column norm -> MA
        for (uint32_t i = 1; i < iters; ++i) {
            normalize(CB_MA, RB, true, eps_bits, CB_MB);      // row -> MB
            normalize(CB_MB, CB_COL, true, eps_bits, CB_MA);  // col -> MA
        }
        unary(CB_MA, OP_COPY, 0, CB_COMB);  // comb out = m
    }
    mm(CB_MIXES, SEL_PRE, CB_TMP);
    add_bias(CB_TMP, BASE_PRE, CB_MA);
    unary(CB_MA, OP_SIGMOID, 0, CB_MB);
    unary(CB_MB, OP_ADD_EPS, eps_bits, CB_PRE);
    mm(CB_MIXES, SEL_POST, CB_TMP);
    add_bias(CB_TMP, BASE_POST, CB_MA);
    unary(CB_MA, OP_SIGMOID, 0, CB_MB);
    unary(CB_MB, OP_MUL2, TWO_BITS, CB_POST);
    }
    cb_mixes.pop_front(1);
    if constexpr (SFPU_SINKHORN) {
        // mhc_split_sinkhorn_compute.cpp's SFPU branch, unchanged: the reader has permuted the logits into CB_SKIN
        CircularBuffer cb_skin(CB_SKIN), cb_skout(CB_SKOUT); SKZ("SKZ-HC-SINK");
        { SKZ("SKZ-HC-SKWAIT"); cb_skin.wait_front(1); }
        skp::reconf_a(CB_SKIN);
        skp::copy_init(CB_SKIN);
        tile_regs_acquire();
        skp::copy_tile(CB_SKIN, 0, 0);
        unary_min_tile_init();
        unary_min_tile(0, 0x42a00000u);  // min(x, 80.0f), as the matmul form
        exp_tile_init();
        exp_tile(0);
        recip_tile_init();  // vConstFloatPrgm0 = 2.0 for sfpu_reciprocal_iter
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::mhc_sinkhorn_sfpu, 0, VectorMode::None, iters, eps_bits)));
        tile_regs_commit();
        tile_regs_wait();
        cb_skout.reserve_back(1);
        pack_tile(0, CB_SKOUT);
        cb_skout.push_back(1);
        tile_regs_release();
        cb_skin.pop_front(1);
    }
    cb_consts.pop_front(8);
    }
};

template <uint32_t CTO>
inline void phase_sk_split_hub_compute(const uint32_t RT0) {
    SplitHubCompute<CTO>::run(RT0);
}
