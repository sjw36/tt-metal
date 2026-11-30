// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the balanced persistent dense chain (tt/v41/stage_chain.py DenseChain2; kernels/sk_chain2_reader.cpp
// has the dataflow). Per layer, kernels/dense_row_compute.cpp's body for B = 1: per unit (j, s) the dot product over
// the segment's L tiles of the row into DST 0 (fp32 accumulation); S = 1 packs the output tile, S > 1 packs an
// owned unit's partial into cb_own and another's into cb_part; then per owned unit the own tile plus its S - 1
// received partials (fp32 adds, in segment order) packed as the output tile. The same order as DecodeDense with
// the same S, so a product is bit-identical to it. The received CB is R pages a layer (the owners' maximum).
//
// compile_time_args = [cb_x, cb_w, cb_part, cb_own, cb_recv, cb_out, KT, L, BLK, S, R, LAYERS]
// runtime args      = [n_units, n_owned, (s, owned) * n_units]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    const uint32_t n_owned = get_arg_val<uint32_t>(1);
    constexpr uint32_t UNITS = 2;

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_part = get_compile_time_arg_val(2);
    constexpr uint32_t cb_own = get_compile_time_arg_val(3);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(4);
    constexpr uint32_t cb_out = get_compile_time_arg_val(5);
    constexpr uint32_t KT = get_compile_time_arg_val(6);
    constexpr uint32_t L = get_compile_time_arg_val(7);
    constexpr uint32_t BLK = get_compile_time_arg_val(8);
    constexpr uint32_t S = get_compile_time_arg_val(9);
    constexpr uint32_t R = get_compile_time_arg_val(10);
    constexpr uint32_t LAYERS = get_compile_time_arg_val(11);

    DataflowBuffer xb(cb_x), wb(cb_w), part(cb_part), own(cb_own), recv(cb_recv), out(cb_out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    if (n_units == 0) {
        return;
    }
    for (uint32_t l = 0; l < LAYERS; ++l) {
        xb.wait_front(KT);
        if (S > 1) {
            if (l > 0 && n_owned > 0) {
                reconfig_data_format(cb_w, cb_x);  // back from the fp32 adds to the matmul's operands
            }
            pack_reconfig_data_format(cb_part);  // the partials are fp32 tiles (cb_own the same format)
        }
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t sg = get_arg_val<uint32_t>(UNITS + 2 * u);
            const uint32_t owned = get_arg_val<uint32_t>(UNITS + 2 * u + 1);
            const uint32_t x0 = sg * L;
            tile_regs_acquire();
            matmul_init(cb_x, cb_w);
            for (uint32_t kb = 0; kb < L; kb += BLK) {
                wb.wait_front(BLK);
                for (uint32_t t = 0; t < BLK; ++t) {
                    matmul_tiles(cb_x, cb_w, x0 + kb + t, t, 0);
                }
                wb.pop_front(BLK);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (S == 1) {
                out.reserve_back(1);
                pack_tile(0, cb_out);
                out.push_back(1);
            } else if (owned) {
                own.reserve_back(1);
                pack_tile(0, cb_own);
                own.push_back(1);
            } else {
                part.reserve_back(1);
                pack_tile(0, cb_part);
                part.push_back(1);
            }
            tile_regs_release();
        }
        if (S > 1 && n_owned > 0) {
            own.wait_front(n_owned);
            recv.wait_front(R);
            reconfig_data_format(cb_own, cb_recv);
            pack_reconfig_data_format(cb_out);
            for (uint32_t o = 0; o < n_owned; ++o) {
                tile_regs_acquire();
                add_init(cb_own, cb_recv);
                add_tiles(cb_own, cb_recv, o, o * (S - 1), 0);
                if (S > 2) {
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_recv);
                    for (uint32_t t = 1; t < S - 1; ++t) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_recv, o * (S - 1) + t, 0);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                out.reserve_back(1);
                pack_tile(0, cb_out);
                out.push_back(1);
                tile_regs_release();
            }
            own.pop_front(n_owned);
            recv.pop_front(R);
        }
        xb.pop_front(KT);
    }
}
