// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The matmul calls with the math fidelity spelled out (the pattern of the
// HiFi2 pin in kernels/phase/sk_shared_compute.hpp): api/compute/matmul.h's matmul_init, matmul_tiles,
// matmul_block_init and matmul_block (Blackhole, the dynamic-throttle form) with the kernel's MATH_FIDELITY replaced
// by the template parameter FID, and nothing else changed. A compute kernel has one MATH_FIDELITY (its config's);
// a phase that calls these runs its matmuls at FID whatever that is, so the FFN phase (LoFi, the baseline's
// V41_DECODE_C1_FFN_FIDELITY) can share a compute kernel with the tail's (HiFi4): kernels/phase/sk_ep_compute.hpp.
// The standalone FFN kernel passes FID = MATH_FIDELITY, which instantiates exactly matmul.h's templates.
#pragma once

#include <cstdint>

#include "api/compute/matmul.h"

namespace ckernel {

template <MathFidelity FID>
ALWI void sk_mm_init(std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, const std::uint32_t transpose = 0, std::uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose)));
}

template <MathFidelity FID>
ALWI void sk_mm_tiles(std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, std::uint32_t in0_tile_index, std::uint32_t in1_tile_index, std::uint32_t idst) {
    LLK_SAN_FUNCTION();
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(idst)));
}

template <MathFidelity FID>
ALWI void sk_mm_block_init(std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, const std::uint32_t transpose = 0, std::uint32_t ct_dim = 1, std::uint32_t rt_dim = 1, std::uint32_t kt_dim = 1, std::uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
    // Dynamic throttling is only available on Blackhole architecture
    MATH((throttled_mop_status = 0));
}

// matmul.h's matmul_block_math_dynamic_throttle with FID: the firmware's throttle flag selects the MOP's throttle
// level, re-programming the MOP when the level changes; throttled_mop_status is matmul.h's (one state a kernel)
template <MathFidelity FID>
ALWI void sk_mm_block_math_dynamic_throttle(std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, std::uint32_t idst, const std::uint32_t transpose, std::uint32_t ct_dim, std::uint32_t rt_dim) {
    LLK_SAN_FUNCTION();
    volatile std::uint32_t mm_throttle_en = *(throttle_ptr) % 2;
    if (mm_throttle_en) {
        if (throttled_mop_status != 1) {
            MATH((llk_math_matmul_init<FID, MM_THROTTLE_MAX>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
            throttled_mop_status = 1;
        }
        MATH((llk_math_matmul<FID, MM_THROTTLE_MAX>(idst, ct_dim, rt_dim)));
    } else {
        if (throttled_mop_status != 0) {
            MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
            throttled_mop_status = 0;
        }
        MATH((llk_math_matmul<FID, MM_THROTTLE>(idst, ct_dim, rt_dim)));
    }
}

template <MathFidelity FID>
ALWI void sk_mm_block(std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, std::uint32_t in0_tile_index, std::uint32_t in1_tile_index, std::uint32_t idst, const std::uint32_t transpose, std::uint32_t ct_dim, std::uint32_t rt_dim, std::uint32_t kt_dim, std::uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
    MATH((sk_mm_block_math_dynamic_throttle<FID>(in0_cb_id, in1_cb_id, idst, transpose, ct_dim, rt_dim)));
}

}  // namespace ckernel
