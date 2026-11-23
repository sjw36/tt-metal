// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the pipelined routed expert FFN on the decode MoE's dispatch buffer (tt/v41/moe_c1.py EpFfnDecode;
// kernels/ep_dec_reader.cpp has the dataflow). kernels/c1_ffn_compute.cpp's arithmetic per pass (a local expert
// and one 32-row block of its count): if this core owns gate / up column c, the two dot products over the K tiles
// of the x tile row (fp32 accumulation over the whole K) and the clamped SiLU-GLU in DST, packed bf16 as the
// column's activated tile; then, over the gathered activated row, one dot product per owned down column, packed
// **bfp8** to the writer (the combine reads bfp8 tiles at the expert regions). Two things are new: the x row is
// popped after every pass's gate / up (the reader loads the next pass's row behind it), and on the X_SENDERS cores
// the next pass's 32-row strip of this sender's stripe is tilized (``cb_xrm``, row-major bf16, 32 rows of
// X_PER_SENDER tiles -> ``cb_xt``) between the pass's gate / up and its down. The arithmetic of every output
// element is c1_ffn_compute.cpp's; the tilize moves bf16 values. One mailbox word (the pass count) goes from
// UNPACK, which reads the scratch page, to MATH and PACK.
//
// compile_time_args = [cb_x, cb_gate, cb_up, cb_down, cb_act, cb_actf, cb_scr, cb_done, cb_out, EPC, E, KT, NT_GU,
//                      KD, BLK_GU, BLK_D, PROBE, TPC, cb_xrm, cb_xt, X_PER_SENDER, NPASS_MAX]
// runtime args      = [my_ngu, nd_count, x_sender]

#include <cstdint>

#include "api/compute/clamped_silu_glu.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

constexpr uint32_t NONE = 0xFFFFFFFFu;

void kernel_main() {
    const uint32_t my_ngu = get_arg_val<uint32_t>(0);
    const uint32_t nd_count = get_arg_val<uint32_t>(1);
    const uint32_t x_sender = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gate = get_compile_time_arg_val(1);
    constexpr uint32_t cb_up = get_compile_time_arg_val(2);
    constexpr uint32_t cb_down = get_compile_time_arg_val(3);
    constexpr uint32_t cb_act = get_compile_time_arg_val(4);
    constexpr uint32_t cb_actf = get_compile_time_arg_val(5);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(6);
    constexpr uint32_t cb_done = get_compile_time_arg_val(7);
    constexpr uint32_t cb_out = get_compile_time_arg_val(8);
    constexpr uint32_t EPC = get_compile_time_arg_val(9);
    constexpr uint32_t E = get_compile_time_arg_val(10);
    constexpr uint32_t KT = get_compile_time_arg_val(11);
    constexpr uint32_t NT_GU = get_compile_time_arg_val(12);
    constexpr uint32_t KD = get_compile_time_arg_val(13);
    constexpr uint32_t BLK_GU = get_compile_time_arg_val(14);
    constexpr uint32_t BLK_D = get_compile_time_arg_val(15);
    constexpr uint32_t PROBE = get_compile_time_arg_val(16);  // 2 / 3: no matmuls (a timing probe, wrong output)
    constexpr uint32_t TPC = get_compile_time_arg_val(17);    // gate/up column tiles a core
    constexpr uint32_t cb_xrm = get_compile_time_arg_val(18);
    constexpr uint32_t cb_xt = get_compile_time_arg_val(19);
    constexpr uint32_t X_PER_SENDER = get_compile_time_arg_val(20);
    constexpr uint32_t NPASS_MAX = get_compile_time_arg_val(21);
    constexpr bool XONCE = (PROBE & 16) != 0;  // bit 4: the first pass's row for every pass (a timing probe)
    static_assert(TPC >= 1 && TPC <= 2, "gate and up of TPC columns must fit four fp32 DST tiles");
    static_assert(EPC <= 64, "the expert mask is two words");
    (void)NPASS_MAX;

    DataflowBuffer xb(cb_x), gate(cb_gate), up(cb_up), down(cb_down), act(cb_act), actf(cb_actf), scr(cb_scr);
    DataflowBuffer done(cb_done), out(cb_out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_gate, cb_act);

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

    for (uint32_t p = 0; p < n_pass; ++p) {
        if (my_ngu != NONE && (p == 0 || !XONCE)) {
            xb.wait_front(KT);
        }
        if (my_ngu != NONE) {
            tile_regs_acquire();
            // the unpacker's A operand is bfp4 weights again (a tilize leaves it at the row-major x's bf16)
            reconfig_data_format_srca(cb_gate);
            matmul_init(cb_x, cb_gate);
            for (uint32_t kb = 0; kb < KT; kb += BLK_GU) {
                gate.wait_front(BLK_GU * TPC);
                up.wait_front(BLK_GU * TPC);
                for (uint32_t t = 0; t < BLK_GU && (PROBE & 2) == 0; ++t) {
                    for (uint32_t j = 0; j < TPC; ++j) {
                        matmul_tiles(cb_x, cb_gate, kb + t, t * TPC + j, j);      // DST[j] += x[k] @ gate[k, c_j]
                        matmul_tiles(cb_x, cb_up, kb + t, t * TPC + j, TPC + j);  // DST[TPC + j] += x[k] @ up[k, c_j]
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
            pack_reconfig_data_format(cb_act);
            act.reserve_back(TPC);
            for (uint32_t j = 0; j < TPC; ++j) {
                pack_tile(j, cb_act);
            }
            act.push_back(TPC);
            tile_regs_release();
        }
        // the x row is consumed: the reader loads the next pass's behind this pass's down matmul
        if (my_ngu != NONE && !XONCE) {
            xb.pop_front(KT);
        }
        if (x_sender && p + 1 < n_pass && !XONCE) {
            // the next pass's 32-row strip of this sender's stripe, row-major bf16 -> tiles (a data movement)
            tilize_strip();
        }
        actf.wait_front(NT_GU);
        if (nd_count > 0) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_down);
            matmul_block_init(cb_actf, cb_down, 0, nd_count, 1, 1);
            for (uint32_t kb = 0; kb < KD; kb += BLK_D) {
                down.wait_front(BLK_D * nd_count);
                for (uint32_t t = 0; t < BLK_D && (PROBE & 2) == 0; ++t) {
                    matmul_block(
                        cb_actf, cb_down, kb + t, t * nd_count, 0, 0, nd_count, 1, 1);  // DST[j] += a[k] @ down[k, n_j]
                }
                down.pop_front(BLK_D * nd_count);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);  // bfp8 tiles, the combine's input
            out.reserve_back(nd_count);
            for (uint32_t j = 0; j < nd_count; ++j) {
                pack_tile(j, cb_out);
            }
            out.push_back(nd_count);
            tile_regs_release();
        }
        actf.pop_front(NT_GU);
        done.reserve_back(1);
        done.push_back(1);
    }
}
