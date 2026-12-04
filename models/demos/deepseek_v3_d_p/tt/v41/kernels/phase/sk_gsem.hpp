// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The pieces'
// semaphores as GLOBAL semaphores, L1 words at one address on every core (ttnn.create_global_semaphore), outside the
// program's 16 semaphore ids, which the fabric connections need (three a direction a core). Two kinds:
//  - a COUNTER: remote noc_semaphore_inc's, one waiting RISC, waited once (or cumulatively) a program; the waiter zeroes
//    it right after its last wait (every increment of this program has arrived, the next program's come after this
//    program ends), as the pieces' gready / grx have always done;
//  - a FLAG: one RISC sets its own word to a value and multicasts it; the value is EPOCH * 256 + k (k < 256 the step), where
//    EPOCH is a per-RISC word every participating RISC bumps once at its kernel's start (gsem_epoch), so a flag is never
//    reset and a stale value from an earlier program can never satisfy a wait (the comparison is wrap-safe). A flag that
//    also carries data (an address) has the data in a second word, written before the flag.
// Nothing here is a program semaphore: no get_semaphore, no SemaphoreDescriptor.
#pragma once
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

inline volatile tt_l1_ptr uint32_t* gsem_ptr(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); }

// a counter's wait, then its reset (the waiter's own word)
__attribute__((noinline)) void gsem_wait_reset(volatile tt_l1_ptr uint32_t* p, uint32_t n) {
    noc_semaphore_wait_min(p, n);
    *p = 0;
}

// a counter's wait, then an atomic decrement by what was waited for (the word may still receive this core's own later
// increments, e.g. SkOut's PARTS on a hub that is also a final owner)
__attribute__((noinline)) void gsem_wait_dec(uint32_t addr, uint32_t n) {
    noc_semaphore_wait_min(gsem_ptr(addr), n);
    noc_semaphore_inc(get_noc_addr(addr), (uint32_t)(0u - n));
    noc_async_atomic_barrier();
}

// this RISC's epoch for a piece's flags: bumped once a program, at the kernel's start, before any flag is set or waited
inline uint32_t gsem_epoch(uint32_t addr) {
    volatile tt_l1_ptr uint32_t* p = gsem_ptr(addr);
    const uint32_t e = *p + 1;
    *p = e;
    return e;
}

inline uint32_t gsem_flag_value(uint32_t epoch, uint32_t k) { return epoch * 256u + k; }  // k < 256 (the FFN's actgo carries the pass)

// a flag's wait: the word has reached the value (wrap-safe)
__attribute__((noinline)) void gsem_wait_flag(volatile tt_l1_ptr uint32_t* p, uint32_t value) {
    do {
        invalidate_l1_cache();
    } while (static_cast<int32_t>(*p - value) < 0);
}
