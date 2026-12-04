// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The phase descriptor: the words a generic kernel a RISC reads instead of compile-time arguments. Included
// after the RISC's own API header (dataflow_api.h on the data-movement RISCs, the compute API on the TRISCs), which
// brings LocalCBInterface and get_local_cb_interface.
//
// The program prefix (runtime arguments, every RISC the same words):
//   [NPH, TAB, TAB_PAGE, SCR, ARENA_CB, BAR, GO, EPOCH, WDONE, HUB_X, HUB_Y, NBAR, FLAG_CB, ROW, NRECT]
//   then (x0, y0, x1, y1, ndests) x NRECT (the barrier hub's release rectangles; the others pass 0),
//   then [NCONN, (2 * kind + link, index, phases) x NCONN] (the core's fabric connections; data-movement
//   RISCs), then [off_k] x NPH: the word offset (from argument 0) of phase k's row when TAB == 0 (the rows inline in the
//   arguments: the probe's form), else 0 (the rows are read from the DRAM table at TAB + (ROW * NPH + k) * TAB_PAGE into
//   SCR + k * TAB_PAGE by the reader at the program's start; one row a layer a core
//   is this with the layer folded into the row index).
// A phase row: [KIND, FLAGS, NCB, NROLE, NRT_R, NRT_W, NRT_C, SHP x 16] (23 words), then NCB CB entries of 5 words
// [index | npages << 8, base (bytes, an OFFSET from the arena's base), size (bytes), page (bytes), usrc | udst << 8 |
// psrc << 16 | pdst << 24] indexed
// by the KIND's logical slot (an unused slot has index 0xFF), then the role words, then the reader's, the writer's and
// the compute's runtime lists verbatim (the pieces' rt(r, col) lists; a body reads rt[i] where the phase header read
// get_arg_val<uint32_t>(RT0 + i)).
#pragma once
#include <cstdint>

namespace skp {

constexpr uint32_t P_NPH = 0, P_TAB = 1, P_TAB_PAGE = 2, P_SCR = 3, P_ARENA_CB = 4, P_BAR = 5, P_GO = 6, P_EPOCH = 7,
                   P_WDONE = 8, P_HUB_X = 9, P_HUB_Y = 10, P_NBAR = 11, P_FLAG_CB = 12, P_ROW = 13, P_NRECT = 14;
constexpr uint32_t P_WORDS = 15;  // then the rectangles

constexpr uint32_t R_KIND = 0, R_FLAGS = 1, R_NCB = 2, R_NROLE = 3, R_NRT_R = 4, R_NRT_W = 5, R_NRT_C = 6, R_SHP = 7;
constexpr uint32_t R_NSHP = 16, R_HDR = R_SHP + R_NSHP;  // 23 words
constexpr uint32_t CBW = 5;  // words a CB entry
constexpr uint32_t CB_NONE = 0xFFu;

enum Kind : uint32_t { K_SPLIT = 0, K_OUT = 1, K_ROUTER = 2, K_SHARED = 3, K_FFN = 4, K_TAIL = 5, K_QKV = 6 };

struct Phase {
    volatile tt_l1_ptr uint32_t* r;  // the row, in L1 (the runtime arguments or the scratch)
    uint32_t kind() const { return r[R_KIND]; }
    uint32_t flags() const { return r[R_FLAGS]; }
    uint32_t ncb() const { return r[R_NCB]; }
    uint32_t nrole() const { return r[R_NROLE]; }
    uint32_t shp(uint32_t i) const { return r[R_SHP + i]; }
    volatile tt_l1_ptr uint32_t* cbe(uint32_t slot) const { return r + R_HDR + CBW * slot; }
    uint32_t cb(uint32_t slot) const { return cbe(slot)[0] & 0xFFu; }  // the physical CB index of a logical slot
    uint32_t cb_page(uint32_t slot) const { return cbe(slot)[3]; }
    volatile tt_l1_ptr uint32_t* roles() const { return r + R_HDR + CBW * ncb(); }
    volatile tt_l1_ptr uint32_t* rt_r() const { return roles() + nrole(); }
    volatile tt_l1_ptr uint32_t* rt_w() const { return rt_r() + r[R_NRT_R]; }
    volatile tt_l1_ptr uint32_t* rt_c() const { return rt_w() + r[R_NRT_W]; }
    uint32_t words() const { return R_HDR + CBW * ncb() + nrole() + r[R_NRT_R] + r[R_NRT_W] + r[R_NRT_C]; }
};

// The arena's base: the one CB the host declares (ARENA_CB, index 63, over the program's cores), whose interface the
// firmware fills at launch; the rows' bases are offsets from it (the host cannot know the allocator's address before
// the program exists, and every core gets the same one for a CB over a core range, which the raw multicasts into
// another core's CB need). Read on the RISCs that have an interface (not the math thread).
inline uint32_t arena_base(uint32_t arena_cb) {
    const LocalCBInterface& c = get_local_cb_interface(arena_cb);
    return c.fifo_limit - c.fifo_size;
}

// The CB extents of a phase written into THIS RISC's cb_interface (the page half of the CB interface; the
// firmware's launch-time fill, circular_buffer_init.h:19-120, done here a phase): every field, in THIS RISC's units:
// the row's bytes shifted right by cb_addr_shift (0 on the data-movement RISCs, whose pointers are bytes, dataflow_api.h's
// get_write_ptr; 4 on the TRISCs, whose interface holds 16-byte units, circular_buffer_interface.h: the firmware shifts
// the byte config by it, and the LLK addresses a tile as fifo_rd_ptr - 1 + page * i, llk_unpack_A_api.h:92). The
// first job hung on bytes written into the TRISCs' interface (the hub's unpacker never saw its pages). The base is the
// arena's (already in the RISC's units, arena_base) plus the row's offset shifted. The stream registers' counters are
// the reader's to zero (seg_zero_cb_counters). noinline: one copy a kernel (the ring).
__attribute__((noinline)) void cb_apply(const Phase& ph, uint32_t arena) {
    const uint32_t n = ph.ncb();
    for (uint32_t j = 0; j < n; ++j) {
        volatile tt_l1_ptr uint32_t* e = ph.cbe(j);
        const uint32_t w0 = e[0];
        const uint32_t idx = w0 & 0xFFu;
        if (idx == CB_NONE) {
            continue;
        }
        LocalCBInterface& c = get_local_cb_interface(idx);
        const uint32_t base = arena + (e[1] >> cb_addr_shift), size = e[2] >> cb_addr_shift;
        c.fifo_size = size;
        c.fifo_limit = base + size;
        c.fifo_page_size = e[3] >> cb_addr_shift;
        c.fifo_num_pages = w0 >> 8;
        c.fifo_rd_ptr = base;
        c.fifo_wr_ptr = base;
        c.tiles_acked_received_init = 0;
        c.fifo_wr_tile_ptr = 0;
    }
}

}  // namespace skp
