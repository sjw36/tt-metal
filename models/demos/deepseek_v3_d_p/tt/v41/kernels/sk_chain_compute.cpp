// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the persistent dense chain (tt/v41/stage_chain.py DenseChain; kernels/sk_chain_reader.cpp has the
// dataflow). Per layer: wait for the layer's row block (KT bf16 tiles), then per owned column one dot product over
// K into DST 0 with fp32 accumulation, packed as a bf16 tile, in exactly kernels/dense_row_compute.cpp's order for
// S = 1 (so a product is bit-identical to DecodeDense's); then release the row.
//
// compile_time_args = [cb_x, cb_w, cb_out, KT, BLK, LAYERS]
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

    DataflowBuffer xb(cb_x), wb(cb_w), out(cb_out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    if (n_units == 0) {
        return;
    }
    for (uint32_t l = 0; l < LAYERS; ++l) {
        xb.wait_front(KT);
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
