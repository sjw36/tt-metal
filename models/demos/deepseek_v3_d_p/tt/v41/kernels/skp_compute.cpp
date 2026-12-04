// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The generic compute kernel: one
// kernel for the three TRISCs of every core of a stage program, driven by the phase descriptor (phase/skp_desc.hpp).
// For each phase: the boundary (packer drain before the next phase's configuration, the reader's flag, this
// thread's cb_interface and format table written from the row: phase/skp_fmt.hpp), then the kind's body selected by the
// row's KIND word, on the raw LLK format path. The compile-time list is empty; the kernel's MATH_FIDELITY (HiFi4) and
// DST_SYNC_MODE (Full) are the compute config's, one for every kind of the program.
#define SKP_SHIMS 1  // the shim form of phase/skp_fmt.hpp (the default became the API, for the phase headers' standalone kernels)
#include <cstdint>
#include "phase/skp_split_compute.hpp"

void kernel_main() {
    const uint32_t nph = get_arg_val<uint32_t>(skp::P_NPH);
    const uint32_t tab = get_arg_val<uint32_t>(skp::P_TAB), tab_page = get_arg_val<uint32_t>(skp::P_TAB_PAGE);
    const uint32_t scr = get_arg_val<uint32_t>(skp::P_SCR);
    const uint32_t flag_cb = get_arg_val<uint32_t>(skp::P_FLAG_CB);
    const uint32_t nrect = get_arg_val<uint32_t>(skp::P_NRECT);
    uint32_t a = skp::P_WORDS + 5 * nrect;
    const uint32_t nconn = get_arg_val<uint32_t>(a);
    a += 1 + 3 * nconn;
    const uint32_t off0 = a;
    uint32_t arena = 0;
#ifndef SKP_HOST_CBS  // bisection knob: the host declared the CBs, the firmware's interface stands
    UNPACK(arena = skp::arena_base(get_arg_val<uint32_t>(skp::P_ARENA_CB)));
    PACK(arena = skp::arena_base(get_arg_val<uint32_t>(skp::P_ARENA_CB)));
#endif
    auto row = [&](uint32_t k) -> volatile tt_l1_ptr uint32_t* {
        if (tab != 0) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + k * tab_page);
        }
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_addr(get_arg_val<uint32_t>(off0 + k)));
    };
    for (uint32_t k = 0; k < nph; ++k) {
        if (k > 0) {
            PACK((ckernel::tensix_sync()));  // the previous phase's packs retired
            PACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK)));  // the next configuration waits for the packer
        }
        // the reader has zeroed every CB's counters and the rows are in place (flag k + 1)
        {
            const uint32_t p = reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(flag_cb));
            while ((reg_read(p) & 0xFFFFu) < k + 1) {
            }
        }
        skp::Phase ph{row(k)};
#ifndef SKP_HOST_CBS
        UNPACK((skp::cb_apply(ph, arena)));  // the unpacker's and the packer's interface copies (the math thread has none)
        PACK((skp::cb_apply(ph, arena)));
#endif
        (void)arena;
        skp::fmt_apply(ph);  // every thread's format table
        switch (ph.kind()) {
            case skp::K_SPLIT: skp_split::compute(ph); break;
            default: break;
        }
    }
}
