// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_ENGRAM_FUSE=t, first program
// (tt/v41/engram_kernels.py egf_terms_sum): one plane of the Engram's stacked stats a core, i.e.
// engram.py _tail_b1c's ``_sum(concat([_copy(t, c, local) ...], dim=1))`` for plane q * hc + c with its term computed
// here: q 0 multiply(x, x), q 1 multiply(key, key), q 2 multiply(multiply(x, qk_weight), key), each the SFPU call
// ttnn's fp32 multiply makes (mul_binary_tile, operands in that order; every fp32 operand unpacked to DST in fp32, the
// bf16 key copied to DST exactly, as the baseline's typecast to fp32 is exact). The Wt term tiles are packed fp32 to the
// acc role, then reduced by compute_kernel_lib::reduce<SUM, REDUCE_ROW, ..., ReduceFp32Mode::Accurate>, the helper and
// the mode of the baseline's reduce programs (Wt 40, Ht 1, enable_fp32_sfpu 1).
//
// compile_time_args = [Wt]
// runtime args      = [q]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    const uint32_t q = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = 0, cb_key = 1, cb_qk = 2, cb_acc = 8, cb_scaler = 9, cb_out = 16;
    CircularBuffer x(cb_x), key(cb_key), qk(cb_qk), acc(cb_acc);
    compute_kernel_hw_startup(cb_x, cb_acc);
    for (uint32_t w = 0; w < Wt; ++w) {
        acc.reserve_back(1);
        tile_regs_acquire();
        if (q == 0) {
            x.wait_front(1);
            copy_init(cb_x);
            copy_tile(cb_x, 0, 0);
            copy_tile(cb_x, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // x * x
        } else if (q == 1) {
            key.wait_front(1);
            reconfig_data_format_srca(cb_x, cb_key);
            copy_init(cb_key);
            copy_tile(cb_key, 0, 0);
            copy_tile(cb_key, 0, 1);
            reconfig_data_format_srca(cb_key, cb_x);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // key * key
        } else {
            x.wait_front(1);
            qk.wait_front(1);
            key.wait_front(1);
            copy_init(cb_x);
            copy_tile(cb_x, 0, 0);
            copy_init(cb_qk);
            copy_tile(cb_qk, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // x * qk_weight
            reconfig_data_format_srca(cb_qk, cb_key);
            copy_init(cb_key);
            copy_tile(cb_key, 0, 1);
            reconfig_data_format_srca(cb_key, cb_x);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // (x * qk_weight) * key
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_acc);
        tile_regs_release();
        acc.push_back(1);
        if (q != 1) {
            x.pop_front(1);
        }
        if (q == 2) {
            qk.pop_front(1);
        }
        if (q != 0) {
            key.pop_front(1);
        }
    }
    compute_kernel_lib::reduce<
        ckernel::PoolType::SUM,
        ckernel::ReduceDim::REDUCE_ROW,
        cb_acc,
        cb_scaler,
        cb_out,
        compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT,
        ReduceFp32Mode::Accurate>(compute_kernel_lib::ReduceInputBlockShape::of(1, Wt, 1));
    DataflowBuffer(cb_scaler).pop_front(1);
}
