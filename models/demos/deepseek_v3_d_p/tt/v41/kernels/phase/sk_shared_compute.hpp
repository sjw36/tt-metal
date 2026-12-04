// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_shared_compute.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_shared_compute.cpp (CTO = 0, RT0 = 0). Converted
// mechanically: no other change to the body.
#pragma once
// Compute of the router program's shared-expert phase (kernels/sk_shared_reader.cpp has the layout):
// a segment core's gate / up columns over its quarter of x (XQ tile matmuls each, fp32 DST) -> fp32 partials (cb_sp);
// an owner's pairs: gate = ((p0 + p1) + p2) + p3 and up the same (fp32, SFPU, the partials unpacked to DST as fp32),
// each rounded to bf16 as the baseline's matmul outputs, then clamped_silu_glu_tile -> the activated tile (bf16,
// cb_sacto); every core: its down columns, the activated row (NI tiles) times the column (fp32 DST) -> bf16 (cb_sout).
//
// compile_time_args = [cb_sx, cb_sw, cb_sp, cb_srecv, cb_sgu, cb_sacto, cb_sact, cb_sdw, cb_sout, NI, XQ]
// runtime args      = [role, n_gu, n_down, n_pairs]

#include <cstdint>

#include "api/compute/clamped_silu_glu.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

// the phase's matmuls at HiFi2 whatever the kernel's MATH_FIDELITY (matmul.h's matmul_init and
// matmul_tiles with the fidelity spelled out), so it can share a compute kernel with a HiFi4 phase
ALWI void sk_matmul_init_hifi2(std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, const std::uint32_t transpose = 0, std::uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
    MATH((llk_math_matmul_init<ckernel::MathFidelity::HiFi2, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose)));
}

ALWI void sk_matmul_tiles_hifi2(std::uint32_t in0_cb_id, std::uint32_t in1_cb_id, std::uint32_t in0_tile_index, std::uint32_t in1_tile_index, std::uint32_t idst) {
    LLK_SAN_FUNCTION();
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index)));
    MATH((llk_math_matmul<ckernel::MathFidelity::HiFi2, MM_THROTTLE>(idst)));
}

#include "phase/skp_fmt.hpp"  // the skp:: shims of the format-reading compute API calls; the API itself unless SKP_SHIMS

template <uint32_t CTO>
inline void phase_sk_shared_compute(const uint32_t RT0) {
    constexpr uint32_t cb_sx = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_sw = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_sp = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_srecv = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_sgu = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_sacto = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_sact = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t cb_sdw = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t cb_sout = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t NI = get_compile_time_arg_val(CTO + 9);
    constexpr uint32_t XQ = get_compile_time_arg_val(CTO + 10);
    const uint32_t role = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t n_gu = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t n_down = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t n_pairs = get_arg_val<uint32_t>(RT0 + 3);

    DataflowBuffer sx(cb_sx), sw(cb_sw), sp(cb_sp), srecv(cb_srecv), sgu(cb_sgu), sacto(cb_sacto), sact(cb_sact);
    DataflowBuffer sdw(cb_sdw), so(cb_sout);
    skp::startup(cb_sw, cb_sx, cb_sp);

    if (role == 0 && n_gu > 0) {  // the segment's gate / up columns
        sx.wait_front(XQ);
        sw.wait_front(n_gu * XQ);
        skp::reconf_ab(cb_sw, cb_sx);
        skp::pack_reconf(cb_sp);
        sk_matmul_init_hifi2(cb_sx, cb_sw);
        for (uint32_t u = 0; u < n_gu; ++u) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < XQ; ++t) {
                sk_matmul_tiles_hifi2(cb_sx, cb_sw, t, u * XQ + t, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            sp.reserve_back(1);
            pack_tile(0, cb_sp);
            sp.push_back(1);
            tile_regs_release();
        }
        sx.pop_front(XQ);
        sw.pop_front(n_gu * XQ);
    }

    if (n_pairs > 0) {  // an owner: gate and up summed over the four segments, rounded bf16, then the GLU
        srecv.wait_front(8 * n_pairs);
        for (uint32_t p = 0; p < n_pairs; ++p) {
            skp::reconf_a(cb_srecv);
            skp::copy_init(cb_srecv);
            tile_regs_acquire();
            for (uint32_t up = 0; up < 2; ++up) {
                const uint32_t base = (p * 2 + up) * 4;
                skp::copy_tile(cb_srecv, base, up);
                skp::copy_tile(cb_srecv, base + 1, 2);
                add_binary_tile_init();
                add_binary_tile(up, 2, up);
                skp::copy_tile(cb_srecv, base + 2, 2);
                add_binary_tile(up, 2, up);
                skp::copy_tile(cb_srecv, base + 3, 2);
                add_binary_tile(up, 2, up);
            }
            tile_regs_commit();
            tile_regs_wait();
            skp::pack_reconf(cb_sgu);
            sgu.reserve_back(2);
            pack_tile(0, cb_sgu);
            pack_tile(1, cb_sgu);
            sgu.push_back(2);
            tile_regs_release();
            sgu.wait_front(2);
            skp::reconf_a(cb_sgu);
            skp::copy_init(cb_sgu);
            tile_regs_acquire();
            skp::copy_tile(cb_sgu, 0, 0);
            skp::copy_tile(cb_sgu, 1, 1);
            clamped_silu_glu_tile_init();
            clamped_silu_glu_tile(0, 1, 0);  // silu(min(gate, 10)) * clamp(up, -10, 10)
            tile_regs_commit();
            tile_regs_wait();
            skp::pack_reconf(cb_sacto);
            sacto.reserve_back(1);
            pack_tile(0, cb_sacto);
            sacto.push_back(1);
            tile_regs_release();
            sgu.pop_front(2);
        }
        srecv.pop_front(8 * n_pairs);
    }

    if (n_down > 0) {  // the down columns over the activated row
        sact.wait_front(NI);
        sdw.wait_front(n_down * NI);
        skp::reconf_ab(cb_sdw, cb_sact);
        skp::pack_reconf(cb_sout);
        sk_matmul_init_hifi2(cb_sact, cb_sdw);
        for (uint32_t u = 0; u < n_down; ++u) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < NI; ++t) {
                sk_matmul_tiles_hifi2(cb_sact, cb_sdw, t, u * NI + t, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            so.reserve_back(1);
            pack_tile(0, cb_sout);
            so.push_back(1);
            tile_regs_release();
        }
        sact.pop_front(NI);
        sdw.pop_front(n_down * NI);
    }
}
