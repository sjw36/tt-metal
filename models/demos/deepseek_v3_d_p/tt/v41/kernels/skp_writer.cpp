// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The generic writer kernel: one
// BRISC kernel for every core of a stage program, driven by the phase descriptor (phase/skp_desc.hpp). For each phase:
// wait for the reader's flag (the reader has zeroed the counters and the rows are in place), write the phase's CB
// extents into this RISC's interface, run the kind's writer body, mark this core's phase done (the writer-done word,
// cumulative; the segment kernels' form). The compile-time list is empty.
#define SK_IN_SEGMENT 1
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "phase/seg_conn.hpp"
#include "phase/seg_barrier.hpp"
#include "phase/skp_desc.hpp"
#include "phase/skp_split_dm.hpp"
#ifdef SKP_HOST_CBS
#define SKP_CB_APPLY(ph, arena) (void)(arena)
#else
#define SKP_CB_APPLY(ph, arena) skp::cb_apply(ph, arena)
#endif

void kernel_main() {
    const uint32_t nph = get_arg_val<uint32_t>(skp::P_NPH);
    const uint32_t tab = get_arg_val<uint32_t>(skp::P_TAB), tab_page = get_arg_val<uint32_t>(skp::P_TAB_PAGE);
    const uint32_t scr = get_arg_val<uint32_t>(skp::P_SCR);
    const uint32_t wdone = get_arg_val<uint32_t>(skp::P_WDONE), flag_cb = get_arg_val<uint32_t>(skp::P_FLAG_CB);
    const uint32_t nrect = get_arg_val<uint32_t>(skp::P_NRECT);
    uint32_t a = skp::P_WORDS + 5 * nrect;
    const uint32_t nconn = get_arg_val<uint32_t>(a);
    a += 1 + 3 * nconn;
    const uint32_t off0 = a;
#ifndef SKP_HOST_CBS  // bisection knob: the host declared the CBs, the firmware's interface stands
    const uint32_t arena = skp::arena_base(get_arg_val<uint32_t>(skp::P_ARENA_CB));
#else
    const uint32_t arena = 0;
#endif
    auto row = [&](uint32_t k) -> volatile tt_l1_ptr uint32_t* {
        if (tab != 0) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + k * tab_page);
        }
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_addr(get_arg_val<uint32_t>(off0 + k)));
    };
    for (uint32_t k = 0; k < nph; ++k) {
        seg_flag_wait(flag_cb, k + 1);  // the reader has zeroed every CB's counters and the rows are in place
        skp::Phase ph{row(k)};
        SKP_CB_APPLY(ph, arena);
        switch (ph.kind()) {
            case skp::K_SPLIT: skp_split::writer(ph); break;
            default: break;
        }
        if (nph > 1) {
            noc_semaphore_inc(get_noc_addr(wdone), 1);  // this core's phase k written out
            noc_async_atomic_barrier();
        }
    }
}
