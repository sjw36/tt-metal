// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_ENGRAM_FUSE=t, second program
// (tt/v41/engram_kernels.py egf_gate_update): engram.py _tail_b1c from the gathered stats on, for
// copy c and ``count`` of its output tiles a core. Each core computes its copy's gate itself, in the baseline's order:
// total = ((P0 + P1) + P2) + P3 for h^2, k^2 and dot; rstd = rsqrt(h^2 * inv + eps) * rsqrt(k^2 * inv + eps);
// d = (dot * rstd) * scale; root = sqrt(max(abs(d), 1e-6)); gate = sigmoid(where(ltz(d), neg(root), root)); then per
// output tile out = x + gate * value. Each step is the SFPU call of the baseline's fp32 program (
// add_binary_tile<RNE>, mul_binary_tile, rsqrt_tile<RsqrtMode::Default>, abs_tile, unary_max_tile(.,
// 0x358637bd), sqrt_tile<0>, ltz_tile, negative_tile, where_tile<Float32>(cond, true, false, out), sigmoid_tile<RC,
// 0>), operands in the baseline's order, every fp32 operand in DST in fp32 (the baseline's programs unpack fp32 to DST in
// fp32 and pack fp32, so keeping a value in DST or round-tripping it through the acc role is the same bits). The gate
// goes to the writer, which broadcasts its column 0 along the rows (the baseline's column-broadcast copy) and hands it
// back on the bcast role.
//
// compile_time_args = [tp]
// runtime args      = [count]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_unary/where.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_stats = 0, cb_scal = 1, cb_x = 2, cb_value = 3, cb_acc = 8, cb_gate = 9, cb_bcast = 10,
                   cb_out = 16;
constexpr auto RNE = ckernel::DstRoundingMode::NearestEven;

// the chip-order sum of quantity q's tp partials into DST d (d + 1 used as scratch)
template <uint32_t TP>
inline void total(uint32_t q, uint32_t d) {
    copy_init(cb_stats);
    copy_tile(cb_stats, q * TP, d);
    for (uint32_t t = 1; t < TP; ++t) {
        copy_init(cb_stats);
        copy_tile(cb_stats, q * TP + t, d + 1);
        add_binary_tile_init();
        add_binary_tile<RNE>(d, d + 1, d);
    }
}

// rsqrt(d * inv + eps) in DST d (d + 1 scratch)
inline void rnorm(uint32_t d) {
    copy_init(cb_scal);
    copy_tile(cb_scal, 0, d + 1);
    mul_binary_tile_init();
    mul_binary_tile(d, d + 1, d);
    copy_init(cb_scal);
    copy_tile(cb_scal, 1, d + 1);
    add_binary_tile_init();
    add_binary_tile<RNE>(d, d + 1, d);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default>(d);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t TP = get_compile_time_arg_val(0);
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer stats(cb_stats), scal(cb_scal), x(cb_x), value(cb_value), acc(cb_acc), gate(cb_gate),
        bcast(cb_bcast), out(cb_out);
    compute_kernel_hw_startup(cb_stats, cb_acc);
    scal.wait_front(3);
    stats.wait_front(3 * TP);

    // d = (dot * rstd) * scale -> acc[0]
    acc.reserve_back(1);
    tile_regs_acquire();
    total<TP>(0, 0);
    rnorm(0);  // rsqrt(h^2 * inv + eps)
    total<TP>(1, 1);
    rnorm(1);  // rsqrt(k^2 * inv + eps)
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);  // rstd
    total<TP>(2, 1);           // dot
    mul_binary_tile_init();
    mul_binary_tile(1, 0, 1);  // dot * rstd
    copy_init(cb_scal);
    copy_tile(cb_scal, 2, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);  // * dim^-0.5
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, cb_acc);
    tile_regs_release();
    acc.push_back(1);
    stats.pop_front(3 * TP);

    // root = sqrt(max(abs(d), 1e-6)) -> acc[1]
    acc.wait_front(1);
    acc.reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_acc);
    copy_tile(cb_acc, 0, 0);
    abs_tile_init();
    abs_tile(0);
    unary_max_tile_init();
    unary_max_tile(0, 0x358637bdu);
    sqrt_tile_init();
    sqrt_tile<false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_acc);
    tile_regs_release();
    acc.push_back(1);

    // gate = sigmoid(where(ltz(d), neg(root), root)) -> the writer
    acc.wait_front(2);
    gate.reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_acc);
    copy_tile(cb_acc, 0, 0);
    ltz_tile_init();
    ltz_tile(0);
    copy_init(cb_acc);
    copy_tile(cb_acc, 1, 1);
    negative_tile_init();
    negative_tile(1);
    copy_init(cb_acc);
    copy_tile(cb_acc, 1, 2);
    where_tile_init();
    where_tile<DataFormat::Float32>(0, 1, 2, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_gate);
    tile_regs_release();
    gate.push_back(1);
    acc.pop_front(2);

    // out = x + gate * value, a tile at a time
    bcast.wait_front(1);
    for (uint32_t i = 0; i < count; ++i) {
        x.wait_front(1);
        value.wait_front(1);
        out.reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_bcast);
        copy_tile(cb_bcast, 0, 0);
        reconfig_data_format_srca(cb_bcast, cb_value);
        copy_init(cb_value);
        copy_tile(cb_value, 0, 1);
        reconfig_data_format_srca(cb_value, cb_x);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);  // gate * value
        copy_init(cb_x);
        copy_tile(cb_x, 0, 1);
        add_binary_tile_init();
        add_binary_tile<RNE>(1, 0, 0);  // x + update
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        x.pop_front(1);
        value.pop_front(1);
    }
    bcast.pop_front(1);
    scal.pop_front(3);
}
