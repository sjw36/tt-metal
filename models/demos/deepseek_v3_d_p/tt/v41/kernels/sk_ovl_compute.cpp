// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the weight-overlap probe (tt/v41/stage_chain.py OverlapChain; kernels/sk_ovl_reader.cpp has the
// dataflow): kernels/sk_chain_compute.cpp with a phase that reads no weights after each row arrives and before the
// layer's products: PHASE_R tile matmuls of the scratch tile into DST, never packed (a stand-in for the step's
// index, attention and norm phases). The products are unchanged, so the chain's output does not depend on the
// phase. The rest of this header is sk_chain_compute.cpp's:
//
// | Compute of the persistent dense chain (tt/v41/stage_chain.py DenseChain; kernels/sk_chain_reader.cpp has the
// | dataflow). Per layer: wait for the layer's row block (KT bf16 tiles), then per owned column one dot product over
// K into DST 0 with fp32 accumulation, packed as a bf16 tile, in exactly kernels/dense_row_compute.cpp's order for
// S = 1 (so a product is bit-identical to DecodeDense's); then release the row.
//
// compile_time_args = [cb_x, cb_w, cb_out, KT, BLK, LAYERS, cb_s, PHASE_R]
// runtime args      = [n_units]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t n_units = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr uint32_t BLK = get_compile_time_arg_val(4);
    constexpr uint32_t LAYERS = get_compile_time_arg_val(5);
    constexpr uint32_t cb_s = get_compile_time_arg_val(6);
    constexpr uint32_t PHASE_R = get_compile_time_arg_val(7);

    DataflowBuffer xb(cb_x), wb(cb_w), out(cb_out), sb(cb_s);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    if (n_units == 0) {
        return;
    }
    sb.wait_front(1);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        xb.wait_front(KT);
        if constexpr (PHASE_R > 0) {
            matmul_init(cb_s, cb_s);
            tile_regs_acquire();
            for (uint32_t r = 0; r < PHASE_R; ++r) {
                matmul_tiles(cb_s, cb_s, 0, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }
        for (uint32_t u = 0; u < n_units; ++u) {
            tile_regs_acquire();
            matmul_init(cb_x, cb_w);
            for (uint32_t kb = 0; kb < KT; kb += BLK) {
                wb.wait_front(BLK);
                for (uint32_t t = 0; t < BLK; ++t) {
                    matmul_tiles(cb_x, cb_w, kb + t, t, 0);  // DST[0] += x[k] @ W_l[k, n]
                }
                wb.pop_front(BLK);
            }
            tile_regs_commit();
            tile_regs_wait();
            out.reserve_back(1);
            pack_tile(0, cb_out);
            out.push_back(1);
            tile_regs_release();
        }
        xb.pop_front(KT);
    }
}
