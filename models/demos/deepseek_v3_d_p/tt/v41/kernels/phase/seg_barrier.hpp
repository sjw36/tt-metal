// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The segment barrier (the phase framework): between two phases of one
// program, every core's writer increments the hub's SEM_BAR once its phase's writes are done; the hub's reader waits
// for every core's increment (cumulative: k * NBAR before phase k) and increments every core's SEM_GO; every other
// reader waits for SEM_GO >= k before its phase k. The compute kernels need nothing: their phase k reads CBs the
// reader fills only after the barrier. Only the data-movement kernels include this header.
// SEM_BAR, SEM_GO and SEM_EPOCH are the ADDRESSES of three global semaphores (kernels/phase/sk_gsem.hpp), not
// program semaphore ids: the barrier counter (the hub's, zeroed by the hub after the last barrier), the release flag (the
// hub sets its own word to epoch * 16 + k and multicasts it; every reader waits for that value against its own epoch)
// and the readers' epoch word (bumped once a program at the reader's start). The program's 16 ids are the fabric's.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "sk_gsem.hpp"
#include "seg_table.hpp"  // the arena-relative CB table
// the helpers a segment kernel calls once a phase are noinline, one copy a kernel (70,720 B against the
// 70,656 B kernel config ring with them inlined at every barrier)

// a writer: this core's phase is written out
template <uint32_t SEM_BAR>
__attribute__((noinline)) void seg_writer_done(uint32_t hub_x, uint32_t hub_y) {
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, SEM_BAR), 1);
    noc_async_atomic_barrier();
}

// the hub's reader after the last phase: every done of this program has been counted
template <uint32_t SEM_BAR>
inline void seg_hub_end() {
    *gsem_ptr(SEM_BAR) = 0;
}

// Per-core hand-offs: the boundary in two parts. A core's writer marks
// its own phase done in the core's own word (SEM_WDONE, a global semaphore, cumulative: k after phase k - 1); the core's
// reader waits for it, resets the CBs, raises the flag and tells the hub it has ENTERED phase k (SEM_BAR counts readers
// only); the hub, once every reader has entered, multicasts the release (SEM_GO = epoch * 256 + k), which the phase's
// header waits for at its first dependent action (SegConns::gate), after its independent prefetch. A core finished with
// phase k - 1 receives nothing more of it (every remote write into a core is consumed by that core within its phase), so
// its CBs may be reset before the others are done; a phase's remote writes come only after the gate, when every target
// has reset. The reader zeroes its SEM_WDONE after the last phase (every increment counted).
template <uint32_t SEM_WDONE>
__attribute__((noinline)) void seg_writer_done_local() {
    noc_semaphore_inc(get_noc_addr(SEM_WDONE), 1);
    noc_async_atomic_barrier();
}

template <uint32_t SEM_WDONE>
__attribute__((noinline)) void seg_writer_wait(uint32_t k) {
    noc_semaphore_wait_min(gsem_ptr(SEM_WDONE), k);
}

template <uint32_t SEM_BAR>
__attribute__((noinline)) void seg_entered(uint32_t hub_x, uint32_t hub_y) {
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, SEM_BAR), 1);
    noc_async_atomic_barrier();
}

template <uint32_t SEM_WDONE>
inline void seg_reader_end() {
    *gsem_ptr(SEM_WDONE) = 0;
}


// the hub's reader before phase k (k >= 1): every core's writer has finished phase k - 1; then release every core.
// The cores' NoC coordinates are runtime arguments [xy0, nb words a pair) ... ].
template <uint32_t SEM_BAR, uint32_t SEM_GO>
inline void seg_hub_release(uint32_t k, uint32_t nbar, uint32_t xy0, uint32_t ncores, uint32_t epoch) {
    volatile tt_l1_ptr uint32_t* bar = gsem_ptr(SEM_BAR);
    noc_semaphore_wait_min(bar, k * nbar);
    *gsem_ptr(SEM_GO) = gsem_flag_value(epoch, k);
    for (uint32_t i = 0; i < ncores; ++i) {
        const uint32_t x = get_arg_val<uint32_t>(xy0 + 2 * i), y = get_arg_val<uint32_t>(xy0 + 2 * i + 1);
        noc_semaphore_set(gsem_ptr(SEM_GO), gsem_flag_value(epoch, k));
        noc_async_write(SEM_GO, get_noc_addr(x, y, SEM_GO), 4);
    }
    noc_async_write_barrier();
}

// the hub's reader releases every core by multicast, one write a rectangle of the program's cores (the
// runtime arguments [r0, 5 words a rectangle): NoC x0, y0, x1, y1 and the destination count, the hub itself not
// counted where it lies inside), the pattern of sk_shared_reader's SEM_ACT release: the local semaphore set
// to k, then its value multicast. 118 unicasts cost ~8 us a barrier, a multicast a few hundred ns.
// BOTH data-movement RISCs of a core signal done (seg_writer_done, also from the reader after its phase):
// a hub core's writer may have nothing to write and finish at once while its reader is still in the phase (SkOut's
// chip hub in its reduce-scatter), and the next phase's hub then opened its fabric connection on the same link and
// killed the one still in use (tt-triage: the hubs at TP positions 2 and 3 blocked in the send, 0 and 1
// waiting for their acknowledgements). The hub waits for 2 * nbar a phase and signals for its own reader first.
template <uint32_t SEM_BAR, uint32_t SEM_GO>
__attribute__((noinline)) void seg_hub_release_mcast(uint32_t k, uint32_t nbar, uint32_t r0, uint32_t nrect, uint32_t epoch, uint32_t nph) {
    volatile tt_l1_ptr uint32_t* bar = gsem_ptr(SEM_BAR);
    // the readers' entered count, never zeroed: (nph - 1) * nbar a program, so this program's phase k is reached
    // at (epoch - 1) * (nph - 1) * nbar + k * nbar (every reader bumps its epoch once a program; the words are a segment
    // kind's, one NPH); a zeroing at the hub's end raced the next program's early cores
    gsem_wait_flag(bar, (epoch - 1) * (nph - 1) * nbar + k * nbar);
    volatile tt_l1_ptr uint32_t* go = gsem_ptr(SEM_GO);
    *go = gsem_flag_value(epoch, k);  // the flag's value carries the epoch
    for (uint32_t i = 0; i < nrect; ++i) {
        const uint32_t a = r0 + 5 * i;
        const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
        const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
        const uint32_t nd = get_arg_val<uint32_t>(a + 4);
        if (nd) {
            noc_semaphore_set_multicast(SEM_GO, get_noc_multicast_addr(x0, y0, x1, y1, SEM_GO), nd);
        }
    }
    noc_async_write_barrier();
}

// a reader, once past the barrier into phase k, zeroes phase k + 1's semaphore window on its own core. A
// program's semaphores are set to their initial values at launch only, so a window two phases may share (SkOut's and
// the router's in segment B, with the split between them: 16 ids a core, the fabric connections need three each) is
// zeroed here: every core does it before it can finish phase k, so before the hub can release phase k + 1, and no
// traffic of the window's earlier user remains (its writers were done before the barrier into k). Adjacent phases
// may not share a window (the composer checks).
inline void seg_zero_window(uint32_t sem0, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem0 + i)) = 0;
    }
}

// any other reader before phase k (k >= 1)
template <uint32_t SEM_GO>
__attribute__((noinline)) void seg_reader_wait(uint32_t k, uint32_t epoch) {
    gsem_wait_flag(gsem_ptr(SEM_GO), gsem_flag_value(epoch, k));
}

// A core's CB state belongs to a program, not to a phase. Every
// RISC's cb_interface (the read and write pointers, the packer's tile pointer, the compute threads' local page counts)
// and the stream registers' received and acked counters persist from one phase into the next, and a phase's kernels,
// written as a program's, assume them fresh: a raw multicast into another core's CB is addressed with the sender's own
// write pointer, a reserve_back of a CB's whole capacity needs every page free (the shared rows' sx on SkOut's xb).
// So at the barrier into phase k the reader zeroes every CB's counters (nothing of phase k - 1 is in flight), resets
// its own pointers and raises the flag: the received register of FLAG_CB, an index no phase uses on this core (the
// composer picks it, compile-time word 6), set to k. The writer and the three compute threads wait for the flag, then
// reset their own pointers, before their phase k (phase/seg_compute.hpp has the compute side). The flag is a stream
// register: uncached, readable from every RISC, zero at launch like every counter.
constexpr uint32_t SEG_NUM_CBS = 64;  // Blackhole

__attribute__((noinline)) void seg_reset_cb_pointers() {
    for (uint32_t i = 0; i < SEG_NUM_CBS; ++i) {
        LocalCBInterface& c = get_local_cb_interface(i);
        const uint32_t base = c.fifo_limit - c.fifo_size;
        c.fifo_rd_ptr = base;
        c.fifo_wr_ptr = base;
        c.fifo_wr_tile_ptr = 0;
        c.tiles_acked_received_init = 0;
    }
}

__attribute__((noinline)) void seg_zero_cb_counters(uint32_t flag_cb) {
    for (uint32_t i = 0; i < SEG_NUM_CBS; ++i) {
        if (i == flag_cb) {
            continue;
        }
        get_cb_tiles_received_ptr(i)[0] = 0;
        get_cb_tiles_acked_ptr(i)[0] = 0;
    }
}

inline void seg_flag_set(uint32_t flag_cb, uint32_t k) { get_cb_tiles_received_ptr(flag_cb)[0] = k; }

__attribute__((noinline)) void seg_flag_wait(uint32_t flag_cb, uint32_t k) {
    volatile tt_reg_ptr uint32_t* p = get_cb_tiles_received_ptr(flag_cb);
    while ((p[0] & 0xFFFFu) < k) {
    }
}

// the reader's whole boundary into phase k as one call (one copy a kernel: the kernel config ring is 70,656 B
// and P2's three phases filled it): the writer's done awaited, the CBs reset when a phase follows (flag_cb < 64), the
// next phase's window zeroed (n == 0: none), the hub told this core has entered phase k.
// SK_ARENA: the CBs are not reset but WRITTEN for phase k from the phase's table at runtime argument
// tab0 (seg_table.hpp; SEG_NOTAB: no kernel of phase k on this core, nothing to write), and the flag carries flag_value
// (k + 1: phase 0 has a flag too). Without SK_ARENA the pool's form of the hand-off (tab0 unused, flag_value = k).
template <uint32_t SEM_WDONE, uint32_t SEM_BAR>
__attribute__((noinline)) void seg_reader_boundary(uint32_t k, uint32_t flag_cb, uint32_t flag_value, uint32_t win0, uint32_t nwin, uint32_t hub_x, uint32_t hub_y, uint32_t wdone_target, uint32_t tab0, uint32_t arena) {
    gsem_wait_flag(gsem_ptr(SEM_WDONE), wdone_target);  // (epoch - 1) * (nph - 1) + k, never zeroed
    (void)tab0;
    (void)arena;
    if (flag_cb < SEG_NUM_CBS) {
        seg_zero_cb_counters(flag_cb);
#ifdef SK_ARENA
        if (tab0 != SEG_NOTAB) {
            seg_cb_apply<2>(tab0, arena);
        }
#else
        seg_reset_cb_pointers();
#endif
        seg_flag_set(flag_cb, flag_value);
    }
    seg_zero_window(win0, nwin);
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, SEM_BAR), 1);
    noc_async_atomic_barrier();
}
