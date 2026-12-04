// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The arena-relative CB
// table of a phase, in the segment kernels' runtime-argument form. The host declares ONE CB a program (SEG_ARENA_CB,
// index 63, over the program's cores, the arena: the largest phase's extents), and every other CB index is a phase's:
// at every boundary each RISC writes the coming phase's extents into its own cb_interface (skp_desc.hpp
// cb_apply) and the compute threads their format table (skp_fmt.hpp's g_fmt, read by
// the skp:: shims where the compute API read the per-program JIT arrays). A phase's block of runtime arguments begins
// with its table, [NCB, (w0, w1[, w2]) x NCB], then the phase's own list:
//   w0 = index | npages << 8
//   w1 = (base >> 4) | (page >> 4) << 17     base: an OFFSET in bytes from the arena's base; page: bytes; both multiples of 16
//   w2 = usrc | udst << 8 | psrc << 16 | pdst << 24   (the compute kernels only: W = 3; the data-movement kernels' W = 2)
// Three words an entry instead of skp_desc.hpp's five: the runtime arguments live in the kernel config ring (70,656 B).
// The arena's base is read back from CB 63's interface (every core gets the same address for a CB over a core range,
// which the raw multicasts into another core's CB need); the host never computes an L1 address. The units:
// bytes on the data-movement RISCs, 16-byte words on the TRISCs (cb_addr_shift).
#pragma once
#include <cstdint>

constexpr uint32_t SEG_ARENA_CB = 63;
constexpr uint32_t SEG_NOTAB = 0xFFFFFFFFu;  // no table: a phase with no kernel on this group

inline uint32_t seg_arena_base() {
    const LocalCBInterface& c = get_local_cb_interface(SEG_ARENA_CB);
    return c.fifo_limit - c.fifo_size;
}

// Under SK_ARENA_CRTA the tables are COMMON runtime arguments (one copy a kernel group in
// the ring, not one a core), read through get_common_arg_val; a0 is then the table's index in the common arguments
#ifdef SK_ARENA_CRTA
#define SEG_TAB_ARG(i) get_common_arg_val<uint32_t>(i)
#else
#define SEG_TAB_ARG(i) get_arg_val<uint32_t>(i)
#endif

// the phase's extents into THIS RISC's cb_interface (one copy a kernel: the ring)
template <uint32_t W>
__attribute__((noinline)) void seg_cb_apply(uint32_t a0, uint32_t arena) {
    const uint32_t n = SEG_TAB_ARG(a0);
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t w0 = SEG_TAB_ARG(a0 + 1 + W * j), w1 = SEG_TAB_ARG(a0 + 2 + W * j);
        const uint32_t idx = w0 & 0xFFu, npages = w0 >> 8;
        const uint32_t base = (w1 & 0x1FFFFu) << 4, page = (w1 >> 17) << 4;
        LocalCBInterface& c = get_local_cb_interface(idx);
        const uint32_t b = arena + (base >> cb_addr_shift), size = (page * npages) >> cb_addr_shift;
        c.fifo_size = size;
        c.fifo_limit = b + size;
        c.fifo_page_size = page >> cb_addr_shift;
        c.fifo_num_pages = npages;
        c.fifo_rd_ptr = b;
        c.fifo_wr_ptr = b;
        c.tiles_acked_received_init = 0;
        c.fifo_wr_tile_ptr = 0;
    }
}

#if defined(SK_ARENA) && (defined(UCK_CHLKC_UNPACK) || defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_PACK))
// the phase's four format bytes a CB into this thread's table (skp_fmt.hpp, included by the phase headers before this)
__attribute__((noinline)) void seg_fmt_apply(uint32_t a0) {
    const uint32_t n = SEG_TAB_ARG(a0);
    for (uint32_t j = 0; j < n; ++j) {
        skp::g_fmt[SEG_TAB_ARG(a0 + 1 + 3 * j) & 0xFFu] = SEG_TAB_ARG(a0 + 3 + 3 * j);
    }
}
#endif
