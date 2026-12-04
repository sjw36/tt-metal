// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_ep_compute.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_ep_compute.cpp (CTO = 0, FID = MATH_FIDELITY, RT0 = 0). Converted
// mechanically: no other change to the body but the matmuls' fidelity as the template parameter FID (LoFi unless the wrapper passes the kernel's).
#pragma once
// Compute of the routed expert FFN as the MoE's weighted partial (tt/v41/sk_ep.py SkEpFfn, ``V41_SK_MOE=...,ep``;
// kernels/sk_ep_reader.cpp has the dataflow). kernels/ep_sta_compute.cpp up to each pass's down
// products, then, instead of the selection matmul and the bfp8 pack: the products (fp32 in DST) times the pass's
// weight tile W (SFPU, fp32), plus the call's partial from the earlier passes (an fp32 CB, read back through SrcA), packed
// fp32 to that CB, or on the last pass bf16 to the writer: one tile row a chip, sum over this chip's experts of
// weight x output, in pass order. The rest of this header is ep_sta_compute.cpp's.
//
// ep_sta_compute.cpp (tt/v41/moe_c1.py EpFfnDecode in its ``stationary`` mode). kernels/
// c1_ffn_compute.cpp's arithmetic per pass (a local expert and one 32-row block of its count) on the one x row of
// the call (the column's live tokens, waited for once): if this core owns gate / up column c, the two dot products
// over the K tiles of the row (fp32 accumulation over the whole K) and the clamped SiLU-GLU in DST, packed bf16 as
// the column's activated tile; then, over the gathered activated row, one dot product per owned down column. Those
// output tiles are in token order; the reader's selection tile P (bf16 0 / 1, one row a region row) puts them into
// the expert's region order with one tile matmul each (P @ Y: an exact copy of bf16 values, Y packed bf16 first),
// and they are packed bfp8 to the writer. The X_SENDERS cores tilize their strip of the row once, in the prologue.
// One mailbox word (the pass count) goes from UNPACK, which reads the scratch page, to MATH and PACK.
//
// compile_time_args = [cb_x, cb_gate, cb_up, cb_down, cb_act, cb_actf, cb_scr, cb_done, cb_out, EPC, E, KT, NT_GU,
//                      KD, BLK_GU, BLK_D, PROBE, TPC, cb_xrm, cb_xt, X_PER_SENDER, NPASS_MAX, cb_P, cb_yx]
// runtime args      = [my_ngu, nd_count, x_sender]

#include <cstdint>

#include "api/compute/clamped_silu_glu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "phase/sk_mm_fid.hpp"  // the matmuls with the fidelity spelled out
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

constexpr uint32_t NONE = 0xFFFFFFFFu;

#include "phase/skp_fmt.hpp"  // the skp:: shims of the format-reading compute API calls; the API itself unless SKP_SHIMS

template <uint32_t CTO, ckernel::MathFidelity FID = ckernel::MathFidelity::LoFi>
inline void phase_sk_ep_compute(const uint32_t RT0) {
    const uint32_t my_ngu = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t nd_count = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t x_sender = get_arg_val<uint32_t>(RT0 + 2);

    constexpr uint32_t cb_x = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_gate = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_up = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_down = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_act = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_actf = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t cb_done = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t cb_out = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t EPC = get_compile_time_arg_val(CTO + 9);
    constexpr uint32_t E = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t KT = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t NT_GU = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t KD = get_compile_time_arg_val(CTO + 13);
    constexpr uint32_t BLK_GU = get_compile_time_arg_val(CTO + 14);
    constexpr uint32_t BLK_D = get_compile_time_arg_val(CTO + 15);
    constexpr uint32_t PROBE = get_compile_time_arg_val(CTO + 16);  // 2 / 3: no matmuls (a timing probe, wrong output)
    constexpr uint32_t TPC = get_compile_time_arg_val(CTO + 17);    // gate/up column tiles a core
    constexpr uint32_t cb_xrm = get_compile_time_arg_val(CTO + 18);
    constexpr uint32_t cb_xt = get_compile_time_arg_val(CTO + 19);
    constexpr uint32_t X_PER_SENDER = get_compile_time_arg_val(CTO + 20);
    constexpr uint32_t NPASS_MAX = get_compile_time_arg_val(CTO + 21);
    constexpr uint32_t cb_P = get_compile_time_arg_val(CTO + 22);
    constexpr uint32_t cb_yx = get_compile_time_arg_val(CTO + 23);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(CTO + 24);  // the call's fp32 partial (read back through SrcA)
    static_assert(TPC >= 1 && TPC <= 2, "gate and up of TPC columns must fit four fp32 DST tiles");
    static_assert(EPC <= 64, "the expert mask is two words");
    (void)NPASS_MAX;

    DataflowBuffer xb(cb_x), gate(cb_gate), up(cb_up), down(cb_down), act(cb_act), actf(cb_actf), scr(cb_scr);
    DataflowBuffer done(cb_done), out(cb_out), cbP(cb_P), yx(cb_yx), acc(cb_acc);
    (void)yx;
    skp::startup(cb_gate, cb_x, cb_act);

    // the scratch page: counts [E], the chip's expert table [EPC], the region offsets [E], each at a 64-byte aligned
    // offset (a Blackhole DRAM read lands at an L1 address aligned like its source modulo 64: back to back, the region
    // page sat 48 bytes off at EPC = 60, a replicated layer, and the pipe ran on offsets that were not the routing's;
    // hence the alignment). At E = 384, EPC = 48 the offsets are unchanged.
    constexpr uint32_t SCR_TABLE = (E * 4 + 63) & ~63u;
    (void)SCR_TABLE;  // UNPACK's only
    // the pass count, read by UNPACK (the only thread a CB wait synchronizes) from the scratch page (counts, then
    // the chip's expert table, then the region offsets) and handed to MATH and PACK through the mailbox: the three
    // threads' control flow must agree (c1_ffn_compute.cpp's rule)
    uint32_t n_pass = 0;
    UNPACK(({
        scr.wait_front(1);
        // a TRISC's CB pointers are in 16-byte words, the reader's in bytes
        const uint32_t scr_l1 = ((scr.get_read_ptr() << 4) + 63) & ~63u;
        volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
        volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + SCR_TABLE);
        for (uint32_t l = 0; l < EPC; ++l) {
            n_pass += (cnt[table[l]] + 31) / 32;
        }
        if (n_pass > NPASS_MAX) {
            n_pass = NPASS_MAX;
        }
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, n_pass);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, n_pass);
    }));
    MATH(n_pass = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(n_pass = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    if (n_pass == 0) {
        return;
    }
    // the first pass's strip of this sender's stripe (the later passes' are tilized between a pass's gate / up and
    // its down; the reader's prologue waits for this one)
    auto tilize_strip = [&]() {
        compute_kernel_lib::tilize<
            X_PER_SENDER,
            cb_xrm,
            cb_xt,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure>(1);
    };
    if (x_sender) {
        tilize_strip();
    }
    if (my_ngu != NONE) {
        xb.wait_front(KT);  // the call's one row, never popped
    }

    for (uint32_t p = 0; p < n_pass; ++p) {
        if (my_ngu != NONE) {
            tile_regs_acquire();
            // the unpacker's A operand is bfp4 weights again (a tilize leaves it at the row-major x's bf16)
            skp::reconf_a(cb_gate);
            sk_mm_init<FID>(cb_x, cb_gate);
            for (uint32_t kb = 0; kb < KT; kb += BLK_GU) {
                gate.wait_front(BLK_GU * TPC);
                up.wait_front(BLK_GU * TPC);
                for (uint32_t t = 0; t < BLK_GU && (PROBE & 2) == 0; ++t) {
                    for (uint32_t j = 0; j < TPC; ++j) {
                        sk_mm_tiles<FID>(cb_x, cb_gate, kb + t, t * TPC + j, j);      // DST[j] += x[k] @ gate[k, c_j]
                        sk_mm_tiles<FID>(cb_x, cb_up, kb + t, t * TPC + j, TPC + j);  // DST[TPC + j] += x[k] @ up[k, c_j]
                    }
                }
                gate.pop_front(BLK_GU * TPC);
                up.pop_front(BLK_GU * TPC);
            }
            clamped_silu_glu_tile_init();
            for (uint32_t j = 0; j < TPC; ++j) {
                clamped_silu_glu_tile(j, TPC + j, j);  // DST[j] = silu(min(gate, L)) * clamp(up, -L, L)
            }
            tile_regs_commit();
            tile_regs_wait();
            skp::pack_reconf(cb_act);
            act.reserve_back(TPC);
            for (uint32_t j = 0; j < TPC; ++j) {
                pack_tile(j, cb_act);
            }
            act.push_back(TPC);
            tile_regs_release();
        }
        actf.wait_front(NT_GU);
        if (nd_count > 0) {
            tile_regs_acquire();
            skp::reconf_a(cb_down);
            sk_mm_block_init<FID>(cb_actf, cb_down, 0, nd_count, 1, 1);
            for (uint32_t kb = 0; kb < KD; kb += BLK_D) {
                down.wait_front(BLK_D * nd_count);
                for (uint32_t t = 0; t < BLK_D && (PROBE & 2) == 0; ++t) {
                    sk_mm_block<FID>(
                        cb_actf, cb_down, kb + t, t * nd_count, 0, 0, nd_count, 1, 1);  // DST[j] += a[k] @ down[k, n_j]
                }
                down.pop_front(BLK_D * nd_count);
            }
            // the weighting: DST[j] = DST[j] * W, then + the partial of the earlier passes (fp32 throughout)
            constexpr uint32_t WD = 2, AD = 3;  // nd_count <= 2: four fp32 DST tiles
            cbP.wait_front(1);
            skp::reconf_a(cb_P);
            skp::copy_init(cb_P);
            skp::copy_tile(cb_P, 0, WD);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < nd_count; ++j) {
                mul_binary_tile(j, WD, j);
            }
            if (p > 0) {
                acc.wait_front(nd_count);
                skp::reconf_a(cb_acc);
                skp::copy_init(cb_acc);
                add_binary_tile_init();
                for (uint32_t j = 0; j < nd_count; ++j) {
                    skp::copy_tile(cb_acc, j, AD);
                    add_binary_tile(j, AD, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if (p + 1 == n_pass) {
                skp::pack_reconf(cb_out);  // bf16, the chip's partial tile row
                out.reserve_back(nd_count);
                for (uint32_t j = 0; j < nd_count; ++j) {
                    pack_tile(j, cb_out);
                }
                out.push_back(nd_count);
            } else {
                skp::pack_reconf(cb_acc);
                acc.reserve_back(nd_count);
                for (uint32_t j = 0; j < nd_count; ++j) {
                    pack_tile(j, cb_acc);
                }
                acc.push_back(nd_count);
            }
            tile_regs_release();
            if (p > 0) {
                acc.pop_front(nd_count);
            }
            cbP.pop_front(1);
        }
        actf.pop_front(NT_GU);
        done.reserve_back(1);
        done.push_back(1);
    }
}
