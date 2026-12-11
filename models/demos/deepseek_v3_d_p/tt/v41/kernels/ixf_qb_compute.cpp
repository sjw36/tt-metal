// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// V41_IXL=bq (tt/v41/
// indexer_kernels.py q_b): the index query after wq_b as one program. The composite path is nlp_create_qkv_heads
// (a relayout), the RoPE of each head's tail (two slices, rotary_embedding_llama, a concat), the FP4 QDQ
// (qdq_compute.cpp, format 1) and, on the sq and cand paths, q_rows (the live users' rows, row-major). Per unit
// (tile row r, head h): RoPE on the head's RT tail tiles (heads_rope.hpp, rotary_embedding_llama's op sequence and
// bf16 intermediates), the FP4 QDQ of the NT no-rope tiles and of the rotated tail (ixf_qdq.hpp, qdq_compute.cpp's
// block), then (RM = 1) both untilized for the writer's rows, or (RM = 0) the tiles handed to the writer as they are.
// Each QDQ group is one tile row of one tile, which the relayout keeps whole, so every tile is quantized as the
// composite quantizes it.
//
// compile_time_args = [NT, RT, H, RM]
// runtime args      = [unit_start, unit_count]  (unit u = (r = u / H, h = u % H))

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "heads_rope.hpp"
#include "ixf_qdq.hpp"

namespace ucfg = compute_kernel_lib::untilize_config;

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t RT = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t RM = get_compile_time_arg_val(3);
    constexpr uint32_t cb_nope = 0, cb_tail = 1, cb_cos = 2, cb_sin = 3, cb_trans = 4, cb_rot = 5, cb_sini = 6,
                       cb_cosi = 7, cb_roped = 8, cb_scaler = 9, cb_abs = 10, cb_scale = 11, cb_bcast = 12,
                       cb_qn = 13, cb_qr = 14, cb_rm_nope = 16, cb_rm_tail = 17;
    constexpr uint32_t FP4_E2M1_UE8M0 = 1;
    if (unit_count == 0) {
        return;
    }

    DataflowBuffer cos(cb_cos);
    DataflowBuffer sin(cb_sin);
    DataflowBuffer trans(cb_trans);
    DataflowBuffer scaler(cb_scaler);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_tail, cb_trans, cb_rot);
    trans.wait_front(1);
    scaler.wait_front(1);
    uint32_t row = 0xFFFFFFFFu;
    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        const uint32_t r = u / H;
        if (r != row) {
            if (row != 0xFFFFFFFFu) {
                cos.pop_front(RT);
                sin.pop_front(RT);
            }
            row = r;
            cos.wait_front(RT);
            sin.wait_front(RT);
        }
        rope_tail<RT, cb_tail, cb_cos, cb_sin, cb_trans, cb_rot, cb_sini, cb_cosi, cb_roped>();
        qdq_tiles<FP4_E2M1_UE8M0, NT, cb_nope, cb_scaler, cb_abs, cb_scale, cb_bcast, cb_qn>();
        qdq_tiles<FP4_E2M1_UE8M0, RT, cb_roped, cb_scaler, cb_abs, cb_scale, cb_bcast, cb_qr>();
        if constexpr (RM) {
            compute_kernel_lib::untilize<
                NT,
                cb_qn,
                cb_rm_nope,
                ucfg::InitUninitMode::InitAndUninit,
                ucfg::WaitMode::WaitBlock,
                ucfg::ReconfigureRegisterDatatypeMode::NoReconfigure>(1);
            compute_kernel_lib::untilize<
                RT,
                cb_qr,
                cb_rm_tail,
                ucfg::InitUninitMode::InitAndUninit,
                ucfg::WaitMode::WaitBlock,
                ucfg::ReconfigureRegisterDatatypeMode::NoReconfigure>(1);
        }
    }
    cos.pop_front(RT);
    sin.pop_front(RT);
    trans.pop_front(1);
    scaler.pop_front(1);
}
