// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The split's kind on the compute threads: the three compute phase
// headers mhc_proj_compute.hpp, sk_split_hub_compute.hpp, sk_cn_compute.hpp (the clone at e4bb428b235) as one generic
// body a role, parametrised by the phase descriptor (phase/skp_desc.hpp) and on the raw LLK format path
// (phase/skp_fmt.hpp): a CB id from the row's logical slot, a shape from its SHP words, a switch from its FLAGS, the
// runtime list verbatim; every format-reading compute API call (compute_kernel_hw_startup, reconfig_data_format*,
// pack_reconfig_data_format, copy_init / copy_tile_to_dst_init_short, copy_tile, unary_bcast_init / unary_bcast) is its
// skp:: shim with the same arguments; the matmul, binary, reduce, pack and SFPU calls are the API's, unchanged. The
// arithmetic is the headers' word for word: the same LLK calls in the same order on the same DST slots
// section 10). The kernel is compiled at one math fidelity (HiFi4, every role's) and DST_SYNC_MODE Full (the collapse's
// need; a phase written for half sync is correct under full).
#pragma once
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/bitwise.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/mhc_split_sinkhorn/device/kernels/compute/mhc_sinkhorn_sfpu.h"

#include "skp_desc.hpp"
#include "skp_fmt.hpp"
#include "sk_qdq_sfpu.hpp"  // the QDQ SFPU helpers

namespace skp_split {

enum Slot : uint32_t {
    X = 0, XSQ = 1, W = 2, CONST = 3, MIX = 4, HI = 5, LO = 6, P = 8, S_ = 9, T = 10, R = 11, R2 = 12, COEF = 13,
    MIXES = 14, CONSTS = 15, OUT = 16, PRE = 17, POST = 18, COMB = 19, MA = 20, MB = 21, RS = 22, RECIP = 23, TMP = 24,
    HDR = 25, LOG = 26, SKIN = 27, SKOUT = 28, H = 29, NSB = 30, O = 31, SCALER = 32, ABS = 33, SCALE = 34, SBC = 35,
    Q = 36
};
enum Shp : uint32_t { KT = 0, BK = 1, S = 2, TP = 3, MIX_COL = 4, NCN = 5, N = 6, NU = 7, SCOL = 8, CT = 9, ITERS = 10, EPS_BITS = 11, INV_WIDTH = 12, EPS_ENTRY = 13, INV_W = 14, NORM_EPS = 15 };
constexpr uint32_t F_NORM = 1, F_SFPU = 2, F_QDQ = 4, F_QDQ_DIAG = 8;
constexpr uint32_t ROLE_PROJ = 0, ROLE_HUB = 1, ROLE_CN = 2;

// ---------------------------------------------------------------------------------------------------------------------
// mhc_proj_compute.hpp. rt_c = [row_count, nb_count]
__attribute__((noinline)) void proj_compute(const skp::Phase& ph) {
    volatile tt_l1_ptr uint32_t* rt = ph.rt_c();
    const uint32_t row_count = rt[0], nb_count = rt[1];
    const uint32_t bk = ph.shp(BK), INV_WIDTH_ = ph.shp(INV_WIDTH), EPS_ENTRY_ = ph.shp(EPS_ENTRY);
    const uint32_t cb_x = ph.cb(X), cb_xsq = ph.cb(XSQ), cb_w = ph.cb(W), cb_const = ph.cb(CONST), cb_mix = ph.cb(MIX);
    const uint32_t cb_hi = ph.cb(HI), cb_lo = ph.cb(LO), cb_out = ph.cb(OUT);
    constexpr uint32_t E_TILE = 0, ONE = 0x3F800000u, TF32_MASK = 0xFFFFE000u;
    constexpr uint32_t MIX_ = 0, SQ = 1, IN = 2;  // DST slots
    if (row_count == 0) {
        return;
    }
    DataflowBuffer x(cb_x), xsq(cb_xsq), w(cb_w), consts(cb_const), mix(cb_mix), hi(cb_hi), lo(cb_lo), out(cb_out);
    skp::startup(cb_w, cb_x, cb_out);  // compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out)
    consts.wait_front(1);
    for (uint32_t r = 0; r < row_count; ++r) {
        tile_regs_acquire();
        for (uint32_t b = 0; b < nb_count; ++b) {
            x.wait_front(bk);
            w.wait_front(bk);
            matmul_init(cb_x, cb_w, 0);
            for (uint32_t i = 0; i < bk; ++i) {
                matmul_tiles(cb_x, cb_w, i, i, MIX_);
            }
            xsq.wait_front(bk);
            skp::copy_init(cb_xsq);
            if (b == 0) {
                skp::copy_tile(cb_xsq, 0, IN);
                mul_binary_tile_init();
                mul_binary_tile(IN, IN, SQ);
            }
            addcmul_tile_init();
            for (uint32_t i = (b == 0); i < bk; ++i) {
                skp::copy_tile(cb_xsq, i, IN);
                addcmul_tile<DataFormat::Float32>(SQ, IN, IN, SQ, ONE);
            }
            x.pop_front(bk);
            xsq.pop_front(bk);
            w.pop_front(bk);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(SQ, INV_WIDTH_);
        add_unary_tile(SQ, EPS_ENTRY_);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(SQ, IN);
        bitwise_and_tile_init();
        bitwise_and_tile<DataFormat::Int32>(IN, TF32_MASK);
        sub_binary_tile_init();
        sub_binary_tile(SQ, IN, SQ);
        tile_regs_commit();
        tile_regs_wait();
        mix.reserve_back(1);
        hi.reserve_back(1);
        lo.reserve_back(1);
        pack_tile(MIX_, cb_mix);
        pack_tile(IN, cb_hi);
        pack_tile(SQ, cb_lo);
        mix.push_back(1);
        hi.push_back(1);
        lo.push_back(1);
        tile_regs_release();

        mix.wait_front(1);
        hi.wait_front(1);
        lo.wait_front(1);
        tile_regs_acquire();
        skp::copy_init(cb_mix);
        skp::copy_tile(cb_mix, 0, MIX_);
        matmul_init(cb_hi, cb_const, 0);
        matmul_tiles(cb_hi, cb_const, 0, E_TILE, MIX_);
        matmul_init(cb_lo, cb_const, 0);
        matmul_tiles(cb_lo, cb_const, 0, E_TILE, MIX_);
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(1);
        pack_tile(MIX_, cb_out);
        out.push_back(1);
        tile_regs_release();
        mix.pop_front(1);
        hi.pop_front(1);
        lo.pop_front(1);
    }
    consts.pop_front(1);
}

// ---------------------------------------------------------------------------------------------------------------------
// sk_split_hub_compute.hpp (SplitHubCompute<CTO>'s helpers with the CB ids as values; noclone, the compiler made five
// constant-propagated clones of mm for its five call sites, 4.8 KB on the unpack thread for one 960 B routine)
struct Hub {
    uint32_t CB_P, CB_S, CB_T, CB_R, CB_R2, CB_COEF, CB_MIXES, CB_CONSTS, CB_PRE, CB_POST, CB_COMB, CB_MA, CB_MB, CB_RS, CB_RECIP, CB_TMP, CB_LOG, CB_SKIN, CB_SKOUT;
    static constexpr uint32_t SEL_PRE = 0, SEL_POST = 1, SEL_COMB = 2, BASE_PRE = 3, BASE_POST = 4, BASE_COMB = 5, RB = 6, CB_COL = 7;
    static constexpr uint32_t TWO_BITS = 0x40000000u;
    static constexpr uint32_t OP_EXP = 0, OP_SIGMOID = 1, OP_RECIP = 2, OP_ADD_EPS = 3, OP_MUL2 = 4, OP_RECIP_EPS = 5, OP_COPY = 6;

    __attribute__((noinline, noclone)) void mm(uint32_t a, uint32_t b_tile, uint32_t out) {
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
    __attribute__((noinline, noclone)) void add_bias(uint32_t a, uint32_t b_tile, uint32_t out) {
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
    __attribute__((noinline, noclone)) void mul(uint32_t a, uint32_t b, uint32_t out) {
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
    __attribute__((noinline, noclone)) void unary(uint32_t a, uint32_t op, uint32_t scalar_bits, uint32_t out) {
        CircularBuffer cb_a(a), cb_out(out);
        cb_a.wait_front(1);
        skp::reconf_a(a);
        skp::copy_init(a);
        tile_regs_acquire();
        skp::copy_tile(a, 0, 0);
        if (op == OP_EXP) {
            unary_min_tile_init();
            unary_min_tile(0, 0x42a00000u);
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
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_out.reserve_back(1);
        pack_tile(0, out);
        cb_out.push_back(1);
        tile_regs_release();
        cb_a.pop_front(1);
    }
    void normalize(uint32_t m_in, uint32_t k_tile, bool use_eps, uint32_t eps_bits, uint32_t m_out) {
        mm(m_in, k_tile, CB_RS);
        unary(CB_RS, use_eps ? OP_RECIP_EPS : OP_RECIP, eps_bits, CB_RECIP);
        mul(m_in, CB_RECIP, m_out);
    }
    __attribute__((noinline, noclone)) void sum_tiles(uint32_t cb, uint32_t n, uint32_t out, uint32_t out2) {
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
};

__attribute__((noinline)) void hub_compute(const skp::Phase& ph) {
    Hub h{ph.cb(P), ph.cb(S_), ph.cb(T), ph.cb(R), ph.cb(R2), ph.cb(COEF), ph.cb(MIXES), ph.cb(CONSTS), ph.cb(PRE), ph.cb(POST),
          ph.cb(COMB), ph.cb(MA), ph.cb(MB), ph.cb(RS), ph.cb(RECIP), ph.cb(TMP), ph.cb(LOG), ph.cb(SKIN), ph.cb(SKOUT)};
    const uint32_t S_n = ph.shp(S), tp = ph.shp(TP), iters = ph.shp(ITERS), eps_bits = ph.shp(EPS_BITS);
    const bool SFPU_SINKHORN = ph.flags() & F_SFPU;
    skp::startup(h.CB_P, h.CB_CONSTS, h.CB_S);
    h.sum_tiles(h.CB_P, S_n, h.CB_S, h.CB_S);
    h.sum_tiles(h.CB_T, tp, h.CB_R, h.CB_R2);
    {
        CircularBuffer r2(h.CB_R2), coef(h.CB_COEF), mx(h.CB_MIXES);
        r2.wait_front(1);
        coef.wait_front(1);
        skp::reconf_a(h.CB_COEF);
        skp::copy_init(h.CB_COEF);
        tile_regs_acquire();
        skp::copy_tile(h.CB_COEF, 0, 1);
        rsqrt_tile_init();
        rsqrt_tile(1);
        skp::copy_tile(h.CB_R2, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        mx.reserve_back(1);
        pack_tile(0, h.CB_MIXES);
        mx.push_back(1);
        tile_regs_release();
        r2.pop_front(1);
        coef.pop_front(1);
    }
    CircularBuffer cb_consts(h.CB_CONSTS), cb_mixes(h.CB_MIXES);
    cb_consts.wait_front(8);
    cb_mixes.wait_front(1);
    if (SFPU_SINKHORN) {
        h.mm(h.CB_MIXES, Hub::SEL_COMB, h.CB_TMP);
        h.add_bias(h.CB_TMP, Hub::BASE_COMB, h.CB_LOG);
    } else {
        h.mm(h.CB_MIXES, Hub::SEL_COMB, h.CB_TMP);
        h.add_bias(h.CB_TMP, Hub::BASE_COMB, h.CB_MA);
        h.unary(h.CB_MA, Hub::OP_EXP, 0, h.CB_MB);
        h.normalize(h.CB_MB, Hub::RB, false, 0, h.CB_MA);
        h.unary(h.CB_MA, Hub::OP_ADD_EPS, eps_bits, h.CB_MB);
        h.normalize(h.CB_MB, Hub::CB_COL, true, eps_bits, h.CB_MA);
        for (uint32_t i = 1; i < iters; ++i) {
            h.normalize(h.CB_MA, Hub::RB, true, eps_bits, h.CB_MB);
            h.normalize(h.CB_MB, Hub::CB_COL, true, eps_bits, h.CB_MA);
        }
        h.unary(h.CB_MA, Hub::OP_COPY, 0, h.CB_COMB);
    }
    h.mm(h.CB_MIXES, Hub::SEL_PRE, h.CB_TMP);
    h.add_bias(h.CB_TMP, Hub::BASE_PRE, h.CB_MA);
    h.unary(h.CB_MA, Hub::OP_SIGMOID, 0, h.CB_MB);
    h.unary(h.CB_MB, Hub::OP_ADD_EPS, eps_bits, h.CB_PRE);
    h.mm(h.CB_MIXES, Hub::SEL_POST, h.CB_TMP);
    h.add_bias(h.CB_TMP, Hub::BASE_POST, h.CB_MA);
    h.unary(h.CB_MA, Hub::OP_SIGMOID, 0, h.CB_MB);
    h.unary(h.CB_MB, Hub::OP_MUL2, Hub::TWO_BITS, h.CB_POST);
    cb_mixes.pop_front(1);
    if (SFPU_SINKHORN) {
        CircularBuffer cb_skin(h.CB_SKIN), cb_skout(h.CB_SKOUT);
        cb_skin.wait_front(1);
        skp::reconf_a(h.CB_SKIN);
        skp::copy_init(h.CB_SKIN);
        tile_regs_acquire();
        skp::copy_tile(h.CB_SKIN, 0, 0);
        unary_min_tile_init();
        unary_min_tile(0, 0x42a00000u);
        exp_tile_init();
        exp_tile(0);
        recip_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::mhc_sinkhorn_sfpu, 0, VectorMode::None, iters, eps_bits)));
        tile_regs_commit();
        tile_regs_wait();
        cb_skout.reserve_back(1);
        pack_tile(0, h.CB_SKOUT);
        cb_skout.push_back(1);
        tile_regs_release();
        cb_skin.pop_front(1);
    }
    cb_consts.pop_front(8);
}

// ---------------------------------------------------------------------------------------------------------------------
// sk_cn_compute.hpp. rt_c = [is_head]; the collapse's CBs are the projection's slots re-used (sk_mhc.py's cn_cp_ct:
// [cb_x, cb_w, cb_h, cb_out, cb_const, cb_mix, cb_p, cb_nsb, cb_lo, cb_t, cb_o, ...])
__attribute__((noinline)) void cn_compute(const skp::Phase& ph) {
    const bool is_head = ph.rt_c()[0] != 0;
    const uint32_t cb_in = ph.cb(X), cb_coef = ph.cb(W), cb_h = ph.cb(H), cb_sq = ph.cb(OUT), cb_e = ph.cb(CONST), cb_np = ph.cb(MIX);
    const uint32_t cb_np2 = ph.cb(P), cb_nsb = ph.cb(NSB), cb_nc = ph.cb(LO), cb_g = ph.cb(T), cb_o = ph.cb(O);
    const uint32_t cb_scaler = ph.cb(SCALER), cb_abs = ph.cb(ABS), cb_scale = ph.cb(SCALE), cb_sbc = ph.cb(SBC), cb_q = ph.cb(Q);
    const uint32_t n = ph.shp(N), nu = ph.shp(NU), ncores = ph.shp(NCN), INV_W_ = ph.shp(INV_W), EPS_BITS_ = ph.shp(NORM_EPS);
    const uint32_t flags = ph.flags();
    const bool QDQ = flags & F_QDQ, QDQ_DIAG = flags & F_QDQ_DIAG;
    constexpr auto FP32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
    constexpr uint32_t ONE = 0x3F800000u;
    const uint32_t IN = nu, COEF_ = nu + 1;

    DataflowBuffer in(cb_in), coef(cb_coef), hb(cb_h), sq(cb_sq), eb(cb_e), np(cb_np), gb(cb_g), ob(cb_o), nc(cb_nc);
    uint16_t o_base = 0;
    UNPACK(o_base = (uint16_t)reg_read((uint32_t)get_cb_tiles_received_ptr(cb_o)));
    skp::startup(cb_in, cb_in, cb_h);  // compute_kernel_hw_startup(cb_in, cb_h): the two-argument form is (icb0, icb0, ocb), compute_kernel_hw_startup.h:106-109 (cb_h as SrcB was a difference)
    skp::copy_init(cb_in);

    // A. the collapse
    coef.wait_front(n);
    in.wait_front(nu * n);
    hb.reserve_back(nu);
    tile_regs_acquire();
    skp::copy_tile(cb_coef, 0, COEF_);
    mul_binary_tile_init();
    for (uint32_t b = 0; b < nu; ++b) {
        skp::copy_tile(cb_in, b * n, IN);
        mul_binary_tile(IN, COEF_, b);
    }
    addcmul_tile_init();
    for (uint32_t k = 1; k < n; ++k) {
        skp::copy_tile(cb_coef, k, COEF_);
        for (uint32_t b = 0; b < nu; ++b) {
            skp::copy_tile(cb_in, b * n + k, IN);
            addcmul_tile<DataFormat::Float32>(b, IN, COEF_, b, ONE);
        }
    }
    typecast_tile_init<FP32, BF16>();
    for (uint32_t b = 0; b < nu; ++b) {
        typecast_tile<FP32, BF16>(b);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < nu; ++b) {
        pack_tile<true>(b, cb_h, b);
    }
    tile_regs_release();
    hb.push_back(nu);
    in.pop_front(nu * n);
    coef.pop_front(n);

    // B. h * h, then its row sums
    hb.wait_front(nu);
    skp::reconf_a(cb_h);
    skp::copy_init(cb_h);
    skp::pack_reconf(cb_sq);
    sq.reserve_back(nu);
    tile_regs_acquire();
    mul_binary_tile_init();
    for (uint32_t b = 0; b < nu; ++b) {
        skp::copy_tile(cb_h, b, 2 * b);
        skp::copy_tile(cb_h, b, 2 * b + 1);
    }
    for (uint32_t b = 0; b < nu; ++b) {
        mul_binary_tile(2 * b, 2 * b + 1, 2 * b);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < nu; ++b) {
        pack_tile<true>(2 * b, cb_sq, b);
    }
    tile_regs_release();
    sq.push_back(nu);

    sq.wait_front(nu);
    eb.wait_front(1);
    skp::reconf_ab(cb_sq, cb_e);
    matmul_init(cb_sq, cb_e);
    skp::pack_reconf(cb_np);
    np.reserve_back(1);
    tile_regs_acquire();
    for (uint32_t b = 0; b < nu; ++b) {
        matmul_tiles(cb_sq, cb_e, b, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_np);
    tile_regs_release();
    np.push_back(1);
    sq.pop_front(nu);
    eb.pop_front(1);

    // C. the head: the chip's statistic, in bf16
    if (is_head) {
        DataflowBuffer pp(cb_np2), ns(cb_nsb);
        pp.wait_front(ncores);
        skp::reconf_a(cb_np2);
        skp::copy_init(cb_np2);
        skp::pack_reconf(cb_nsb);
        ns.reserve_back(1);
        tile_regs_acquire();
        skp::copy_tile(cb_np2, 0, 0);
        add_binary_tile_init();
        for (uint32_t i = 1; i < ncores; ++i) {
            skp::copy_tile(cb_np2, i, 1);
            add_binary_tile(0, 1, 0);
        }
        typecast_tile_init<FP32, BF16>();
        typecast_tile<FP32, BF16>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_nsb);
        tile_regs_release();
        ns.push_back(1);
        pp.pop_front(ncores);
    }

    // D. the norm
    nc.wait_front(1);
    gb.wait_front(nu);
    skp::pack_reconf(cb_o);
    ob.reserve_back(nu);
    tile_regs_acquire();
    skp::reconf_a(cb_nc);
    skp::copy_init(cb_nc);
    skp::copy_tile(cb_nc, 0, 2 * nu);
    binop_with_scalar_tile_init();
    mul_unary_tile(2 * nu, INV_W_);
    add_unary_tile(2 * nu, EPS_BITS_);
    rsqrt_tile_init();
    rsqrt_tile(2 * nu);
    for (uint32_t b = 0; b < nu; ++b) {
        skp::reconf_a(cb_h);
        skp::copy_init(cb_h);
        skp::copy_tile(cb_h, b, 2 * b);
        skp::reconf_a(cb_g);
        skp::copy_init(cb_g);
        skp::copy_tile(cb_g, b, 2 * b + 1);
    }
    mul_binary_tile_init();
    for (uint32_t b = 0; b < nu; ++b) {
        mul_binary_tile(2 * b, 2 * nu, 2 * b);
        mul_binary_tile(2 * b, 2 * b + 1, 2 * b);
    }
    typecast_tile_init<FP32, BF16>();
    for (uint32_t b = 0; b < nu; ++b) {
        typecast_tile<FP32, BF16>(2 * b);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < nu; ++b) {
        pack_tile<true>(2 * b, cb_o, b);
    }
    tile_regs_release();
    ob.push_back(nu);
    nc.pop_front(1);
    gb.pop_front(nu);
    hb.pop_front(nu);

    if (QDQ) {  // E. the FP8 QDQ of each normed tile
        DataflowBuffer scal(cb_scaler), absb(cb_abs), scale(cb_scale), sbc(cb_sbc), qb(cb_q);
        auto pack_one = [&](uint32_t cb_out) {
            tile_regs_commit();
            tile_regs_wait();
            skp::pack_reconf(cb_out);
            DataflowBuffer o(cb_out);
            o.reserve_back(1);
            pack_tile(0, cb_out);
            o.push_back(1);
            tile_regs_release();
        };
        UNPACK(while ((uint16_t)((uint16_t)reg_read((uint32_t)get_cb_tiles_received_ptr(cb_o)) - o_base) < (uint16_t)nu) {});
        scal.wait_front(1);
        for (uint32_t b = 0; b < nu; ++b) {
            skp::reconf_a(cb_o);
            skp::copy_init(cb_o);
            abs_tile_init();
            tile_regs_acquire();
            skp::copy_tile(cb_o, b, 0);
            abs_tile(0);
            pack_one(cb_abs);
            absb.wait_front(1);
            skp::reconf_ab(cb_abs, cb_scaler);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs, cb_scaler, cb_scale);
            tile_regs_acquire();
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_abs, cb_scaler, 0, 0, 0);
            reduce_uninit();
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sk_qdq_scale, (8), 0, VectorMode::C)));
            pack_one(cb_scale);
            absb.pop_front(1);
            scale.wait_front(1);
            if (QDQ_DIAG) {
                skp::reconf_a(cb_scale);
                skp::copy_init(cb_scale);
                tile_regs_acquire();
                skp::copy_tile(cb_scale, 0, 0);
                pack_one(cb_q);
            }
            skp::reconf_a(cb_scale);
            skp::bcast_col_init(cb_scale);
            tile_regs_acquire();
            skp::bcast_col(cb_scale, 0, 0);
            pack_one(cb_sbc);
            unary_bcast_uninit<BroadcastType::COL>(cb_scale);
            scale.pop_front(1);
            sbc.wait_front(1);
            skp::reconf_a(cb_o);
            skp::copy_init(cb_o);
            MATH((SFPU_BINARY_INIT(unused)));
            tile_regs_acquire();
            skp::copy_tile(cb_o, b, 0);
            skp::reconf_a(cb_sbc);
            skp::copy_init(cb_sbc);
            skp::copy_tile(cb_sbc, 0, 1);
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sk_qdq, (8), 0, 1, 0, VectorMode::RC)));
            pack_one(cb_q);
            sbc.pop_front(1);
        }
        scal.pop_front(1);
    }
}

#ifndef SKP_ROLE
#define SKP_HAS(r) 1
#else
#define SKP_HAS(r) (SKP_ROLE == (r))
#endif

// the kind's dispatch over the core's role; with SKP_ROLE defined, that role's body alone (the ring)
inline void compute(const skp::Phase& ph) {
    const uint32_t role = ph.roles()[0];
    if (SKP_HAS(ROLE_PROJ) && role == ROLE_PROJ) {
        proj_compute(ph);
    } else if (SKP_HAS(ROLE_HUB) && role == ROLE_HUB) {
        hub_compute(ph);
    } else if (SKP_HAS(ROLE_CN) && role == ROLE_CN) {
        cn_compute(ph);
    }
}

}  // namespace skp_split
