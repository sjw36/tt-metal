// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the decode router's top-k (tt/v41/sk_moe.py SkTopk; kernels/sk_topk_dm.cpp has the dataflow). A column
// core: its logits tile (bf16) -> sqrt(softplus(x)) in fp32 (beta 1, threshold 20, moe_gate_common_compute.hpp's
// apply_score_func) -> cb_u (fp32, the unbiased scores the weights are gathered from); then cb_u + the bias tile
// with the FPU in fp32 DST (its add_bias: the score unpacked through SrcA as TF32) -> cb_b (fp32, the sort keys).
//
// compile_time_args = [cb_l, cb_bias, cb_u, cb_b]
// runtime args      = [is_col]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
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
    if (!is_col) {
        return;
    }
    DataflowBuffer lb(cb_l), bb(cb_bias), ub(cb_u), kb(cb_b);
    compute_kernel_hw_startup(cb_l, cb_bias, cb_u);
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
