// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_IXL=kp (tt/v41/
// indexer_kernels.py kp_pool): the ratio-2 compressor's decode pool (batch_decode._compress) as one program,
//   m = maximum(s0, score); e0 = exp(s0 - m); e1 = exp(score - m); pooled = (k0 * e0 + kv * e1) / (e0 + e1),
// each step the SFPU call ttnn's fp32 op makes (binary_ng's SFPU path for fp32 operands: binary_max_tile,
// sub_binary_tile, mul_binary_tile, add_binary_tile, div_binary_tile with their inits; the unary's exp_tile<false>),
// in the same operand order, fp32 DST, every operand unpacked to DST in fp32. The intermediates stay in DST instead of
// being packed to fp32 tiles and read back, which is lossless; so pooled is the composite's bit for bit if each call is
// the composite's (the probe checks it). One tile a step.
//
// compile_time_args = []
// runtime args      = [tile_count]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_s0 = 0, cb_score = 1, cb_k0 = 2, cb_kv = 3, cb_out = 16;
    constexpr auto RNE = ckernel::DstRoundingMode::NearestEven;
    if (count == 0) {
        return;
    }
    CircularBuffer s0(cb_s0);
    CircularBuffer score(cb_score);
    CircularBuffer k0(cb_k0);
    CircularBuffer kv(cb_kv);
    CircularBuffer out(cb_out);
    compute_kernel_hw_startup(cb_s0, cb_out);
    for (uint32_t t = 0; t < count; ++t) {
        s0.wait_front(1);
        score.wait_front(1);
        k0.wait_front(1);
        kv.wait_front(1);
        out.reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_s0);
        copy_tile(cb_s0, 0, 0);
        copy_init(cb_score);
        copy_tile(cb_score, 0, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 2);  // m
        sub_binary_tile_init();
        sub_binary_tile<RNE>(0, 2, 0);  // s0 - m
        sub_binary_tile<RNE>(1, 2, 1);  // score - m
        exp_tile_init<false>();
        exp_tile<false>(0);  // e0
        exp_tile<false>(1);  // e1
        copy_init(cb_k0);
        copy_tile(cb_k0, 0, 2);
        copy_init(cb_kv);
        copy_tile(cb_kv, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(2, 0, 2);  // k0 * e0
        mul_binary_tile(3, 1, 3);  // kv * e1
        add_binary_tile_init();
        add_binary_tile<RNE>(2, 3, 2);  // k0 e0 + kv e1
        add_binary_tile<RNE>(0, 1, 0);  // e0 + e1
        div_binary_tile_init();
        div_binary_tile(2, 0, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(2, cb_out);
        tile_regs_release();
        out.push_back(1);
        s0.pop_front(1);
        score.pop_front(1);
        k0.pop_front(1);
        kv.pop_front(1);
    }
}
