// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The mHC site's collapse and the sublayer's RMS norm in the split's program (the split's second
// part): the collapse cores' compute.
//
// A. the collapse of the core's NU column tiles: h = sum_i pre_prev[:, i] * x_i, fp32 on the SFPU in order i = 0, 1,
//    ..., rounded to bf16 as ttnn.typecast does: mhc_mix_compute.cpp's sequence (J = 1, no extra term, OUT_BF16), so
//    bit for bit the record's fused_collapse;
// B. the partial sum of squares of the bf16 h over the core's columns: h * h (SFPU, fp32), then the row sums as the
//    product with the ones column E (FPU, fp32 accumulation), into column 0 of one tile;
// C. the head core: the NCORES partials summed in core order (SFPU fp32), rounded to bf16 (the record's norm keeps
//    its per-chip statistics in bf16), packed bf16 for the hub (which puts them in the projection's spare column and
//    sums them over the TP group with the projection);
// D. y = h * rsqrt(s * INV_W + EPS_BITS) * gamma, s the full width's sum (the reader's broadcast of the hub's tile), fp32
//    on the SFPU, rounded to bf16.
//
// compile_time_args = [cb_in, cb_coef, cb_h, cb_sq, cb_e, cb_np, cb_np2, cb_nsb, cb_nc, cb_g, cb_o, N, NU, NCORES,
//                      INV_W bits, EPS_BITS bits]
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
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const bool is_head = get_arg_val<uint32_t>(0) != 0;

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(1);
    constexpr uint32_t cb_h = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(3);
    constexpr uint32_t cb_e = get_compile_time_arg_val(4);
    constexpr uint32_t cb_np = get_compile_time_arg_val(5);
    constexpr uint32_t cb_np2 = get_compile_time_arg_val(6);
    constexpr uint32_t cb_nsb = get_compile_time_arg_val(7);
    constexpr uint32_t cb_nc = get_compile_time_arg_val(8);
    constexpr uint32_t cb_g = get_compile_time_arg_val(9);
    constexpr uint32_t cb_o = get_compile_time_arg_val(10);
    constexpr uint32_t N = get_compile_time_arg_val(11);
    constexpr uint32_t NU = get_compile_time_arg_val(12);
    constexpr uint32_t NCORES = get_compile_time_arg_val(13);
    constexpr uint32_t INV_W = get_compile_time_arg_val(14);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(15);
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
}
