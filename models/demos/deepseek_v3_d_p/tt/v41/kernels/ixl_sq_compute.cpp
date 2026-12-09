// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the one-row dense index score (V41_IXL=sq;
// ixl_sq_reader.cpp): candscore_compute.cpp's arithmetic for one query, the key tiles counted at run time. The part's
// tile count arrives in word 0 of a mailbox page; then Q = the user's [32 heads, 128] query (tilized, 4 tiles), W = its
// head weights in row 0 of a tile (tilized), and per key tile (4 K tiles [keys, dims] from the reader, no tilize):
//   S = relu(Q @ K^T)   [heads, keys]: fp32 accumulation over the 128 dims, relu + bf16 rounding in the packer
//   O = W @ S           row 0 = sum_h w[h] * S[h, :] (fp32 accumulation over the heads, HiFi4), packed bf16
// The writer takes row 0 of every O tile.
//
// BFP8 (V41_IXL=sq8): cb_k holds the bfp8 store's bfloat8_b K tiles as read;
// srcA is reconfigured between the bf16 tilizes, the bfp8 K of Q K^T and the bf16 S of W S (srcB stays bf16), as
// candscore_compute.cpp's BFP8 does. HiFi4 on the same values: the same products as bf16 K tiles holding them.
//
// compile_time_args = [BFP8]; runtime args = [].

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

namespace tcfg = compute_kernel_lib::tilize_config;

template <uint32_t WIDTH, uint32_t IN, uint32_t OUT>
ALWI void tilize_blocks(uint32_t blocks) {
    compute_kernel_lib::tilize<
        WIDTH,
        IN,
        OUT,
        tcfg::InitUninitMode::InitAndUninit,
        tcfg::WaitMode::WaitBlock,
        tcfg::ReconfigureRegisterDatatypeMode::NoReconfigure,
        tcfg::Fp32Mode::Fast,
        tcfg::RemapMode::AssumeConfigured>(blocks);
}

void kernel_main() {
    constexpr uint32_t cb_qrm = tt::CBIndex::c_0;
    constexpr uint32_t cb_wrm = tt::CBIndex::c_1;
    constexpr uint32_t cb_md = tt::CBIndex::c_3;
    constexpr uint32_t cb_q = tt::CBIndex::c_4;
    constexpr uint32_t cb_w = tt::CBIndex::c_5;
    constexpr uint32_t cb_k = tt::CBIndex::c_6;
    constexpr uint32_t cb_s = tt::CBIndex::c_7;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t DIM_TILES = 4;
    constexpr bool BFP8 = get_compile_time_arg_val(0) != 0;

    DataflowBuffer md(cb_md);
    DataflowBuffer q(cb_q);
    DataflowBuffer w(cb_w);
    DataflowBuffer kt(cb_k);
    DataflowBuffer s(cb_s);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_s);
    matmul_init(cb_q, cb_k, 1);
    MATH((llk_math_reconfig_remap(true)));

    md.wait_front(1);
    const uint32_t count = read_tile_value(cb_md, 0, 0);
    md.pop_front(1);

    if constexpr (BFP8) {
        reconfig_data_format_srca(cb_qrm);  // the tilizes read bf16 rows through srcA
    }
    tilize_blocks<DIM_TILES, cb_qrm, cb_q>(1);
    tilize_blocks<1, cb_wrm, cb_w>(1);
    q.wait_front(DIM_TILES);
    w.wait_front(1);
    for (uint32_t i = 0; i < count; ++i) {
        matmul_init(cb_q, cb_k, 1);
        if constexpr (BFP8) {
            reconfig_data_format_srca(cb_k);
        }
        pack_relu_config(ReluConfig::zero());
        kt.wait_front(DIM_TILES);
        s.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t d = 0; d < DIM_TILES; ++d) {
            matmul_tiles(cb_q, cb_k, d, d, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_s, 0);
        tile_regs_release();
        s.push_back(1);
        kt.pop_front(DIM_TILES);
        pack_relu_config(ReluConfig::none());

        matmul_init(cb_w, cb_s, 0);
        if constexpr (BFP8) {
            reconfig_data_format_srca(cb_s);
        }
        s.wait_front(1);
        out.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(cb_w, cb_s, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_out, 0);
        tile_regs_release();
        out.push_back(1);
        s.pop_front(1);
    }
    q.pop_front(DIM_TILES);
    w.pop_front(1);
}
