// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The generic reader kernel: one
// NCRISC kernel for every core of a stage program, driven by the phase descriptor (phase/skp_desc.hpp has the words).
// For each phase in order: the boundary (the segment kernels' form: wait for this core's writer, zero the CB
// counters, write the phase's CB extents into the interface, raise the flag, tell the hub; the hub releases every
// core by multicast; a body passes the gate before its first dependent action), then the kind's body selected by the
// row's KIND word. Nothing of a phase's shape, CB ids, formats or switches is a compile-time argument; the compile-time
// list is empty. Kinds built: the split (phase/skp_split_dm.hpp). A kind this kernel does not know stops the program
// (the status word of the scratch; bounded waits).
#define SK_IN_SEGMENT 1  // the headers' standalone connection path folds away (phase/seg_conn.hpp)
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

namespace {

// the barrier's words are runtime addresses here (the main line's seg_barrier.hpp has them as template parameters)
__attribute__((noinline)) void entered(uint32_t hub_x, uint32_t hub_y, uint32_t bar) {
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, bar), 1);
    noc_async_atomic_barrier();
}

__attribute__((noinline)) void hub_release_mcast(uint32_t k, uint32_t nbar, uint32_t r0, uint32_t nrect, uint32_t epoch, uint32_t bar, uint32_t go_addr) {
    volatile tt_l1_ptr uint32_t* bar_p = gsem_ptr(bar);
    noc_semaphore_wait_min(bar_p, k * nbar);  // the readers' entered count
    volatile tt_l1_ptr uint32_t* go = gsem_ptr(go_addr);
    *go = gsem_flag_value(epoch, k);
    for (uint32_t i = 0; i < nrect; ++i) {
        const uint32_t a = r0 + 5 * i;
        const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
        const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
        const uint32_t nd = get_arg_val<uint32_t>(a + 4);
        if (nd) {
            noc_semaphore_set_multicast(go_addr, get_noc_multicast_addr(x0, y0, x1, y1, go_addr), nd);
        }
    }
    noc_async_write_barrier();
}

}  // namespace

void kernel_main() {
    const uint32_t nph = get_arg_val<uint32_t>(skp::P_NPH);
    const uint32_t tab = get_arg_val<uint32_t>(skp::P_TAB), tab_page = get_arg_val<uint32_t>(skp::P_TAB_PAGE);
    const uint32_t scr = get_arg_val<uint32_t>(skp::P_SCR);
    const uint32_t bar = get_arg_val<uint32_t>(skp::P_BAR), go = get_arg_val<uint32_t>(skp::P_GO);
    const uint32_t epoch_addr = get_arg_val<uint32_t>(skp::P_EPOCH), wdone = get_arg_val<uint32_t>(skp::P_WDONE);
    const uint32_t hub_x = get_arg_val<uint32_t>(skp::P_HUB_X), hub_y = get_arg_val<uint32_t>(skp::P_HUB_Y);
    const uint32_t nbar = get_arg_val<uint32_t>(skp::P_NBAR), flag_cb = get_arg_val<uint32_t>(skp::P_FLAG_CB);
    const uint32_t row_id = get_arg_val<uint32_t>(skp::P_ROW), nrect = get_arg_val<uint32_t>(skp::P_NRECT);
    const uint32_t r0 = skp::P_WORDS;
    uint32_t a = r0 + 5 * nrect;
    const uint32_t nconn = get_arg_val<uint32_t>(a), c0 = a + 1;  // the core's fabric connections
    a += 1 + 3 * nconn;
    const uint32_t off0 = a;  // [off_k] x NPH
#ifndef SKP_HOST_CBS  // bisection knob: the host declared the CBs, the firmware's interface stands
    const uint32_t arena = skp::arena_base(get_arg_val<uint32_t>(skp::P_ARENA_CB));
#else
    const uint32_t arena = 0;
#endif
    const bool is_hub = nrect != 0;
    const uint32_t epoch = epoch_addr ? gsem_epoch(epoch_addr) : 0;  // bumped once a program, before any barrier

    SegConns sc;
    sc.c0 = c0;
    sc.n = nconn;

    // the rows: inline in the arguments (TAB == 0), or read from the DRAM table into the scratch (the loop's form)
    if (tab != 0) {
        const InterleavedAddrGen<true> t{tab, tab_page};
        for (uint32_t k = 0; k < nph; ++k) {
            noc_async_read(t.get_noc_addr(row_id * nph + k), scr + k * tab_page, tab_page);
        }
        noc_async_read_barrier();
    }
    auto row = [&](uint32_t k) -> volatile tt_l1_ptr uint32_t* {
        if (tab != 0) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + k * tab_page);
        }
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_addr(get_arg_val<uint32_t>(off0 + k)));
    };

    for (uint32_t k = 0; k < nph; ++k) {
        skp::Phase ph{row(k)};
        if (k == 0) {
            SKP_CB_APPLY(ph, arena);  // the phase's extents into this RISC's interface (the firmware set only the arena's CB)
            seg_flag_set(flag_cb, 1);  // the writer and the compute threads read the rows once this reader has applied its own
            sc.gate_open = true;
            sc.open_for(0, nph);
        } else {
            noc_semaphore_wait_min(gsem_ptr(wdone), k);  // this core's writer is done with phase k - 1
            seg_zero_cb_counters(flag_cb);
            SKP_CB_APPLY(ph, arena);
            seg_flag_set(flag_cb, k + 1);
            entered(hub_x, hub_y, bar);
            if (is_hub) {
                hub_release_mcast(k, nbar, r0, nrect, epoch, bar, go);
                sc.gate_open = true;
                sc.open_for(k, nph);
            } else {
                sc.gate_addr = go;
                sc.gate_value = gsem_flag_value(epoch, k);
                sc.gate_k = k;
                sc.gate_nph = nph;
                sc.gate_open = false;  // the body passes the gate before its first dependent action
            }
        }
        switch (ph.kind()) {
            case skp::K_SPLIT: skp_split::reader(ph, &sc); break;
            default:
                // an unknown kind: record it in the scratch's status word and stop this phase (the probe reads it)
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr) = 0xDEAD0000u | ph.kind();
                break;
        }
        if (!sc.gate_open) {
            sc.gate();  // a body with no dependent action still waits for the release before the next boundary
        }
        sc.close_for(k, nph);
    }
    if (nph > 1) {
        noc_semaphore_wait_min(gsem_ptr(wdone), nph);  // every writer-done counted before the zeroing
        *gsem_ptr(wdone) = 0;
        if (is_hub) {
            *gsem_ptr(bar) = 0;
        }
    }
}
