// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The split's kind: the mHC site's split program (tt/v41/sk_mhc.py
// SkSplit: the K-split cores' projection, the hub's Sinkhorn with the TP exchange, the collapse cores' norm and QDQ) as
// ONE generic body a data-movement RISC, parametrised by the phase descriptor (phase/skp_desc.hpp) instead of
// compile-time arguments: the roles proj / hub / cn are the role word, the CB indices are the row's logical slots, the
// shapes are the row's SHP words, the switches (NORM, SFPU, QDQ, QDQ_DIAG) the FLAGS bits, the runtime lists the rows'
// verbatim (rt[i] where the headers read get_arg_val<uint32_t>(RT0 + i)). The bodies are the six phase headers
// mhc_proj_reader.hpp, sk_split_writer.hpp, sk_split_hub_reader.hpp, sk_split_hub_writer.hpp, sk_cn_reader.hpp,
// sk_cn_writer.hpp (the clone at e4bb428b235) with no other change: the same NoC reads and writes in the same order to
// the same addresses, the same semaphore words, the same fabric packets. A DRAM tensor is
// addressed by InterleavedAddrGen<true>{addr, page} (rule) in place of the compile-time TensorAccessorArgs.
//
// Logical CB slots: sk_mhc.py's numbering, 0..36 (7 unused): 0 x, 1 xsq, 2 w, 3 const, 4 mix, 5 hi, 6 lo, 8 p, 9 s,
// 10 t, 11 r, 12 r2, 13 coef, 14 mixes, 15 consts, 16 out, 17 pre, 18 post, 19 comb, 20 ma, 21 mb, 22 rs, 23 recip,
// 24 tmp, 25 hdr, 26 log, 27 skin, 28 skout, 29 h, 30 nsb, 31 o, 32 scaler, 33 abs, 34 scale, 35 sbc, 36 q.
// SHP words: 0 KT, 1 BK, 2 S, 3 TP, 4 MIX_COL, 5 NCN, 6 N (streams), 7 NU, 8 SCOL, 9 CT (C / 32), 10 iters,
// 11 eps_bits, 12 inv_width_bits, 13 eps_entry_bits, 14 inv_w_bits, 15 norm_eps_bits. FLAGS: 1 NORM, 2 SFPU, 4 QDQ,
// 8 QDQ_DIAG. Role word 0: 0 proj, 1 hub, 2 cn.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "seg_conn.hpp"
#include "skp_desc.hpp"

namespace skp_split {

enum Slot : uint32_t {
    X = 0, XSQ = 1, W = 2, CONST = 3, MIX = 4, HI = 5, LO = 6, P = 8, S_ = 9, T = 10, R = 11, R2 = 12, COEF = 13,
    MIXES = 14, CONSTS = 15, OUT = 16, PRE = 17, POST = 18, COMB = 19, MA = 20, MB = 21, RS = 22, RECIP = 23, TMP = 24,
    HDR = 25, LOG = 26, SKIN = 27, SKOUT = 28, H = 29, NSB = 30, O = 31, SCALER = 32, ABS = 33, SCALE = 34, SBC = 35,
    Q = 36, NSLOT = 37
};
enum Shp : uint32_t { KT = 0, BK = 1, S = 2, TP = 3, MIX_COL = 4, NCN = 5, N = 6, NU = 7, SCOL = 8, CT = 9 };
constexpr uint32_t F_NORM = 1, F_SFPU = 2, F_QDQ = 4, F_QDQ_DIAG = 8;
constexpr uint32_t ROLE_PROJ = 0, ROLE_HUB = 1, ROLE_CN = 2;
constexpr uint32_t F_TILE = 4096, B_TILE = 2048;

// element (r, c) of an fp32 tile: four 16 x 16 faces, row-major within a face (sk_cn_reader.hpp's `at`)
inline uint32_t at(uint32_t r, uint32_t c) { return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + (c % 16); }

// ---------------------------------------------------------------------------------------------------------------------
// the K-split core's reader: mhc_proj_reader.hpp. rt = [x_addr, row_start, row_count, nb_start, nb_count]
__attribute__((noinline)) void proj_reader(const skp::Phase& ph) {
    volatile tt_l1_ptr uint32_t* rt = ph.rt_r();
    const uint32_t x_addr = rt[0], row_start = rt[1], row_count = rt[2], nb_start = rt[3], nb_count = rt[4];
    const uint32_t kt = ph.shp(KT), bk = ph.shp(BK), mix_col = ph.shp(MIX_COL);
    const uint32_t NB = kt / bk;
    if (row_count == 0) {
        return;
    }
    const uint32_t cb_x = ph.cb(X), cb_xsq = ph.cb(XSQ), cb_const = ph.cb(CONST);
    const uint32_t page = ph.cb_page(X);  // fp32 tile
    const InterleavedAddrGen<true> xs{x_addr, page};
    DataflowBuffer x(cb_x), xsq(cb_xsq), consts(cb_const);
    constexpr uint32_t TILE_U32 = 32 * 32, FACE_U32 = 16 * 16, ONE = 0x3F800000u;

    consts.reserve_back(1);
    tt_l1_ptr uint32_t* c = reinterpret_cast<tt_l1_ptr uint32_t*>(consts.get_write_ptr());
    for (uint32_t i = 0; i < TILE_U32; ++i) {
        c[i] = 0;
    }
    for (uint32_t r = 0; r < 32; ++r) {
        c[(r >> 4) * 2 * FACE_U32 + (r & 15u) * 16 + (mix_col >> 4) * FACE_U32 + (mix_col & 15u)] = ONE;  // E[r, MIX_COL]
    }
    asm volatile("" ::: "memory");
    consts.push_back(1);

    for (uint32_t r = row_start; r < row_start + row_count; ++r) {
        const uint32_t b0 = nb_count == NB ? r % NB : 0;
        for (uint32_t i = 0; i < nb_count; ++i) {
            const uint32_t k0 = (nb_start + (b0 + i) % nb_count) * bk;
            x.reserve_back(bk);
            xsq.reserve_back(bk);
            const uint32_t dst = x.get_write_ptr();
            for (uint32_t b = 0; b < bk; ++b) {
                noc_async_read(xs.get_noc_addr(r * kt + k0 + b), dst + b * page, page);
            }
            noc_async_read_barrier();
            x.push_back(bk);
            xsq.push_back(bk);
        }
    }
}

// the K-split core's writer: sk_split_writer.hpp. rt = [w_addr, nb_start, nb_count, split, hub_x, hub_y, sem_p_addr]
__attribute__((noinline)) void proj_writer(const skp::Phase& ph) {
    volatile tt_l1_ptr uint32_t* rt = ph.rt_w();
    const uint32_t w_addr = rt[0], nb_start = rt[1], nb_count = rt[2], split = rt[3], hub_x = rt[4], hub_y = rt[5];
    const uint32_t sem_p = rt[6];
    const uint32_t bk = ph.shp(BK);
    const uint32_t cb_w = ph.cb(W), cb_out = ph.cb(OUT), cb_p = ph.cb(P);
    const uint32_t page = ph.cb_page(OUT);
    const InterleavedAddrGen<true> ws{w_addr, ph.cb_page(W)};
    DataflowBuffer w(cb_w), dfb(cb_out);
    const uint32_t b0 = 0;
    for (uint32_t i = 0; i < nb_count; ++i) {
        const uint32_t k0 = (nb_start + (b0 + i) % nb_count) * bk;
        w.reserve_back(bk);
        const uint32_t dst = w.get_write_ptr();
        for (uint32_t b = 0; b < bk; ++b) {
            noc_async_read(ws.get_noc_addr(k0 + b), dst + b * page, page);
        }
        noc_async_read_barrier();
        w.push_back(bk);
    }
    dfb.wait_front(1);
    const uint32_t src = get_read_ptr(cb_out);
    const uint64_t dst = get_noc_addr(hub_x, hub_y, get_write_ptr(cb_p) + split * page);
    noc_async_write(src, dst, page);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, sem_p), 1);  // a global semaphore's address
    noc_async_atomic_barrier();
    dfb.pop_front(1);
}

// ---------------------------------------------------------------------------------------------------------------------
// the hub's reader: sk_split_hub_reader.hpp. rt = [consts_addr, sem_p_addr, my_pos, gready_addr, grx_addr, my_nx, my_ny,
// timer_addr, (noc x, y) x NCN, (chip, mesh, fwd) x (TP - 1)]; the fabric connection is the program's (sc->m[0]).
__attribute__((noinline)) void hub_reader(const skp::Phase& ph, SegConns* sc) {
    volatile tt_l1_ptr uint32_t* rt = ph.rt_r();
    const uint32_t consts_addr = rt[0], sem_p_addr = rt[1], my_pos = rt[2], gsem_ready_addr = rt[3], gsem_rx_addr = rt[4];
    const uint32_t my_nx = rt[5], my_ny = rt[6], timer_addr = rt[7];
    // a local named S_ here shadowed the slot enum S_ (cb_s, 9), so ph.cb(S_) named slot
    // 20 and the reader waited for ever on a CB nobody fills while cb_s sat at received 1; the shape is S_n
    const uint32_t S_n = ph.shp(S), tp = ph.shp(TP), mix_col = ph.shp(MIX_COL), ncn = ph.shp(NCN), scol = ph.shp(SCOL);
    const uint32_t flags = ph.flags();
    const bool NORM = flags & F_NORM, SFPU_SINKHORN = flags & F_SFPU;
    const uint32_t PEERS = 8 + 2 * ncn;
    const uint32_t cb_p = ph.cb(P), cb_s = ph.cb(S_), cb_t = ph.cb(T), cb_r = ph.cb(R), cb_coef = ph.cb(COEF);
    const uint32_t cb_consts = ph.cb(CONSTS), cb_hdr = ph.cb(HDR), cb_comb = ph.cb(COMB), cb_log = ph.cb(LOG);
    const uint32_t cb_skin = ph.cb(SKIN), cb_skout = ph.cb(SKOUT), cb_nsb = ph.cb(NSB), cb_nr = ph.cb(HI);
    const uint32_t sem_n_addr = NORM ? ph.roles()[1] : 0;  // role word 1: the hub's sem_n address (the header's compile-time word)
    constexpr uint32_t NCONST = 8;

    uint64_t t0 = 0;
    uint32_t stamps[6] = {0, 0, 0, 0, 0, 0};
    auto stamp = [&](uint32_t i) {
        if (timer_addr != 0) {
            stamps[i] = (uint32_t)(get_timestamp() - t0);
        }
    };
    if (timer_addr != 0) {
        t0 = get_timestamp();
    }

    FabricConnectionManager* fp = &sc->m[0];  // the program's once-opened connection
    volatile PACKET_HEADER_TYPE* hdr[2] = {nullptr, nullptr};
    volatile PACKET_HEADER_TYPE* hdr_sem = nullptr;
    volatile tt_l1_ptr uint32_t* gsem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_ready_addr);
    volatile tt_l1_ptr uint32_t* gsem_rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
    auto send = [&](uint32_t p, uint32_t src, uint64_t dst_noc, uint32_t size, bool sem) {
        const uint32_t chip = rt[PEERS + 3 * p], mesh = rt[PEERS + 3 * p + 1];
        const bool fwd = rt[PEERS + 3 * p + 2] != 0;
        auto& conn = fwd ? fp->get_forward_connection() : fp->get_backward_connection();
        volatile PACKET_HEADER_TYPE* h = sem ? hdr_sem : hdr[fwd ? 0 : 1];
        fabric_set_unicast_route(h, chip, mesh);
        if (sem) {
            h->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{dst_noc, 1});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        } else {
            // the payload and the peer's rx increment in ONE packet (torn-tile lesson)
            h->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    dst_noc, safe_get_noc_addr(my_nx, my_ny, gsem_rx_addr, 0), 1, true},
                size);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src, size);
            conn.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        }
    };
    if (tp > 1) {
        sc->gate();  // the previous phase's outputs are written and every core has reset
        DataflowBuffer hb(cb_hdr);
        hb.reserve_back(3);
        const uint32_t h0 = hb.get_write_ptr();
        hb.push_back(3);
        constexpr uint32_t HSZ = (sizeof(PACKET_HEADER_TYPE) + 63) & ~63u;
        hdr[0] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0);
        hdr[1] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + HSZ);
        hdr_sem = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + 2 * HSZ);
        // ready: this hub's cb_t may now be written by the peers
        const uint64_t peer_ready = safe_get_noc_addr(my_nx, my_ny, gsem_ready_addr, 0);
        for (uint32_t p = 0; p < tp - 1; ++p) {
            send(p, 0, peer_ready, 0, true);
        }
    }

    // 1. the Sinkhorn's constants
    {
        const InterleavedAddrGen<true> s_consts{consts_addr, F_TILE};
        DataflowBuffer cc(cb_consts);
        cc.reserve_back(NCONST);
        const uint32_t base = cc.get_write_ptr();
        for (uint32_t i = 0; i < NCONST; ++i) {
            noc_async_read(s_consts.get_noc_addr(i), base + i * F_TILE, F_TILE);
        }
        noc_async_read_barrier();
        cc.push_back(NCONST);
    }

    // 2. the K splits' partials
    {
        DataflowBuffer pb(cb_p);
        pb.reserve_back(S_n);
        volatile tt_l1_ptr uint32_t* sem_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p_addr);
        noc_semaphore_wait_min(sem_p, S_n);
        *sem_p = 0;  // the counter's waiter resets it
        pb.push_back(S_n);
    }
    stamp(0);

    // 3. the TP sum's inputs
    DataflowBuffer tb(cb_t);
    tb.reserve_back(tp);
    const uint32_t t_base = tb.get_write_ptr();
    {
        DataflowBuffer sb(cb_s);
        sb.wait_front(1);
        const uint32_t src = sb.get_read_ptr();
        const uint32_t mine = t_base + my_pos * F_TILE;
        noc_async_write(src, get_noc_addr(my_nx, my_ny, mine), F_TILE);
        noc_async_write_barrier();
        sb.pop_front(1);
        if (NORM) {
            volatile tt_l1_ptr uint32_t* sem_n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_n_addr);
            noc_semaphore_wait_min(sem_n, 1);
            *sem_n = 0;
            volatile tt_l1_ptr uint16_t* st = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_nsb));
            volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mine);
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t fr = row / 16, rr = row % 16;
                m[(fr * 2 + scol / 16) * 256 + rr * 16 + scol % 16] = ((uint32_t)st[fr * 2 * 256 + rr * 16]) << 16;
            }
        }
        stamp(1);
        if (tp > 1) {
            noc_semaphore_wait_min(gsem_ready, tp - 1);
            noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_ready_addr), (uint32_t)(0u - (tp - 1)));
            for (uint32_t p = 0; p < tp - 1; ++p) {
                send(p, mine, safe_get_noc_addr(my_nx, my_ny, mine, 0), F_TILE, false);
            }
            noc_semaphore_wait_min(gsem_rx, tp - 1);
            noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_rx_addr), (uint32_t)(0u - (tp - 1)));
        }
    }
    tb.push_back(tp);
    stamp(2);

    // 4. the coefficient: row r of every column = R[r, MIX_COL]
    {
        DataflowBuffer rb(cb_r), kb(cb_coef);
        rb.wait_front(1);
        kb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb.get_read_ptr());
        volatile tt_l1_ptr uint32_t* k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kb.get_write_ptr());
        const uint32_t cf = mix_col / 16, cc = mix_col % 16;
        for (uint32_t row = 0; row < 32; ++row) {
            const uint32_t fr = row / 16, rr = row % 16;
            const uint32_t v = r[(fr * 2 + cf) * 256 + rr * 16 + cc];
            for (uint32_t fc = 0; fc < 2; ++fc) {
                volatile tt_l1_ptr uint32_t* dst = k + (fr * 2 + fc) * 256 + rr * 16;
                for (uint32_t c = 0; c < 16; ++c) {
                    dst[c] = v;
                }
            }
        }
        kb.push_back(1);
        if (NORM) {
            const uint32_t src = rb.get_read_ptr(), dst = get_write_ptr(cb_nr);
            for (uint32_t i = 0; i < ncn; ++i) {
                const uint32_t x = rt[8 + 2 * i], y = rt[9 + 2 * i];
                noc_async_write(src, get_noc_addr(x, y, dst), F_TILE);
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < ncn; ++i) {
                const uint32_t x = rt[8 + 2 * i], y = rt[9 + 2 * i];
                noc_semaphore_inc(get_noc_addr(x, y, sem_n_addr), 1);
            }
        }
        rb.pop_front(1);
    }
    stamp(3);

    // 5. the SFPU Sinkhorn's two permutes (mhc_sinkhorn_permute.h), unchanged but for the CB ids
    if (SFPU_SINKHORN) {
        constexpr uint32_t N_ELEM = 16, T_ = 32;
        auto row_base = [](uint32_t e, uint32_t tb_) { return e + ((tb_ >> 1) << 9) + ((tb_ & 1) << 7); };
        auto sk_base = [](uint32_t e, uint32_t tb_) { return ((e >> 3) << 8) + (((e & 7) >> 1) << 6) + (e & 1) + (tb_ << 4); };
        {
            DataflowBuffer lb(cb_log), ib(cb_skin);
            ib.reserve_back(1);
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ib.get_write_ptr());
            for (uint32_t i = 0; i < F_TILE / 4; ++i) {
                z[i] = 0;
            }
            lb.wait_front(1);
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb.get_read_ptr());
            for (uint32_t e = 0; e < N_ELEM; ++e) {
                for (uint32_t tb_ = 0; tb_ < T_ / 8; ++tb_) {
                    volatile tt_l1_ptr uint32_t* s = src + row_base(e, tb_);
                    volatile tt_l1_ptr uint32_t* d = z + sk_base(e, tb_);
                    for (uint32_t k = 0; k < 8; ++k) {
                        d[2 * k] = s[16 * k];
                    }
                }
            }
            lb.pop_front(1);
            ib.push_back(1);
        }
        {
            DataflowBuffer ob(cb_skout), cbb(cb_comb);
            cbb.reserve_back(1);
            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbb.get_write_ptr());
            for (uint32_t i = 0; i < F_TILE / 4; ++i) {
                d0[i] = 0;
            }
            ob.wait_front(1);
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob.get_read_ptr());
            for (uint32_t e = 0; e < N_ELEM; ++e) {
                for (uint32_t tb_ = 0; tb_ < T_ / 8; ++tb_) {
                    volatile tt_l1_ptr uint32_t* s = src + sk_base(e, tb_);
                    volatile tt_l1_ptr uint32_t* d = d0 + row_base(e, tb_);
                    for (uint32_t k = 0; k < 8; ++k) {
                        d[16 * k] = s[2 * k];
                    }
                }
            }
            ob.pop_front(1);
            cbb.push_back(1);
        }
    }

    stamp(4);
    if (timer_addr != 0) {
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hdr) + 640);
        for (uint32_t i = 0; i < 5; ++i) {
            out[i] = stamps[i];
        }
        noc_async_write(get_write_ptr(cb_hdr) + 640, get_noc_addr_from_bank_id<true>(0, timer_addr), 20);
        noc_async_write_barrier();
    }
    if (tp > 1) {  // the header pages popped, so a next phase can reserve them
        DataflowBuffer(cb_hdr).pop_front(3);
    }
    noc_async_atomic_barrier();
}

// the hub's writer: sk_split_hub_writer.hpp. rt = [pre_addr, post_addr, comb_addr, num_token_tiles, start_tile]
__attribute__((noinline)) void hub_writer(const skp::Phase& ph) {
    volatile tt_l1_ptr uint32_t* rt = ph.rt_w();
    const uint32_t pre_addr = rt[0], post_addr = rt[1], comb_addr = rt[2], num_token_tiles = rt[3], start_tile = rt[4];
    const uint32_t cb_pre = ph.cb(PRE), cb_post = ph.cb(POST), cb_comb = ph.cb(COMB);
    const uint32_t pre_page = ph.cb_page(PRE), post_page = ph.cb_page(POST), comb_page = ph.cb_page(COMB);
    const InterleavedAddrGen<true> s_pre{pre_addr, pre_page}, s_post{post_addr, post_page}, s_comb{comb_addr, comb_page};
    DataflowBuffer cbp(cb_pre), cbq(cb_post), cbc(cb_comb);
    for (uint32_t t = 0; t < num_token_tiles; ++t) {
        cbp.wait_front(1);
        noc_async_write(cbp.get_read_ptr(), s_pre.get_noc_addr(start_tile + t), pre_page);
        cbq.wait_front(1);
        noc_async_write(cbq.get_read_ptr(), s_post.get_noc_addr(start_tile + t), post_page);
        cbc.wait_front(1);
        noc_async_write(cbc.get_read_ptr(), s_comb.get_noc_addr(start_tile + t), comb_page);
        noc_async_write_barrier();
        cbp.pop_front(1);
        cbq.pop_front(1);
        cbc.pop_front(1);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the collapse cores' reader: sk_cn_reader.hpp. rt = [x_addr, pre_addr, gamma_addr, col0, is_head, sem_p_addr,
// sem_c_addr, e_addr, my_index, sem_k_addr, (noc x, y) x NCORES]
__attribute__((noinline)) void cn_reader(const skp::Phase& ph, SegConns* sc) {
    volatile tt_l1_ptr uint32_t* rt = ph.rt_r();
    const uint32_t x_addr = rt[0], pre_addr = rt[1], gamma_addr = rt[2], col0 = rt[3];
    const bool is_head = rt[4] != 0;
    const uint32_t sem_p_id = rt[5], sem_c_id = rt[6], e_addr = rt[7], me = rt[8], sem_k_id = rt[9];
    const uint32_t ct = ph.shp(CT), n = ph.shp(N), nu = ph.shp(NU), ncores = ph.shp(NCN), scol = ph.shp(SCOL);
    const bool QDQ = ph.flags() & F_QDQ;
    // the collapse's CBs are the projection's slots re-used (sk_mhc.py: cn_rd_ct = [cb_x, cb_w, cb_const, cb_t, cb_p,
    // cb_hi, cb_lo, ...]): in, coef, e, g, np2, nr, nc
    const uint32_t cb_in = ph.cb(X), cb_coef = ph.cb(W), cb_e = ph.cb(CONST), cb_g = ph.cb(T), cb_np2 = ph.cb(P);
    const uint32_t cb_nr = ph.cb(HI), cb_nc = ph.cb(LO), cb_scaler = ph.cb(SCALER);
    const uint32_t ONE = 0x3F800000u;
    if (QDQ) {
        DataflowBuffer scal(cb_scaler);
        scal.reserve_back(1);
        volatile tt_l1_ptr uint32_t* sw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scal.get_write_ptr());
        for (uint32_t w = 0; w < 2048 / 4; ++w) {
            sw[w] = (w % 128) < 8 ? 0x3F803F80u : 0u;
        }
        scal.push_back(1);
    }
    const InterleavedAddrGen<true> s_x{x_addr, F_TILE}, s_pre{pre_addr, F_TILE}, s_g{gamma_addr, F_TILE}, s_e{e_addr, F_TILE};

    sc->gate();  // x (the previous phase's output) is written and every core has reset
    // 2. the streams' tiles and gamma, issued first
    DataflowBuffer in(cb_in), gb(cb_g), cf(cb_coef);
    in.reserve_back(nu * n);
    const uint32_t in_base = in.get_write_ptr();
    for (uint32_t b = 0; b < nu; ++b) {
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(s_x.get_noc_addr(i * ct + col0 + b), in_base + (b * n + i) * F_TILE, F_TILE);
        }
    }
    gb.reserve_back(nu);
    const uint32_t g_base = gb.get_write_ptr();
    for (uint32_t b = 0; b < nu; ++b) {
        noc_async_read(s_g.get_noc_addr(col0 + b), g_base + b * F_TILE, F_TILE);
    }
    cf.reserve_back(n);
    const uint32_t cf_base = cf.get_write_ptr();
    if (me < n) {
        noc_async_read(s_pre.get_noc_addr(0), cf_base + n * F_TILE, F_TILE);
    }
    // 1. E
    {
        DataflowBuffer eb(cb_e);
        eb.reserve_back(1);
        noc_async_read(s_e.get_noc_addr(0), eb.get_write_ptr(), F_TILE);
        noc_async_read_barrier();
        eb.push_back(1);
    }
    noc_async_read_barrier();
    in.push_back(nu * n);
    gb.push_back(nu);

    // 3. the coefficients
    if (me < n) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cf_base + n * F_TILE);
        volatile tt_l1_ptr uint32_t* k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cf_base + me * F_TILE);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t v = p[at(r, me)];
            volatile tt_l1_ptr uint32_t* row0 = k + ((r / 16) * 2) * 256 + (r % 16) * 16;
            volatile tt_l1_ptr uint32_t* row1 = row0 + 256;
            for (uint32_t c = 0; c < 16; ++c) {
                row0[c] = v;
                row1[c] = v;
            }
        }
        const uint32_t src = cf_base + me * F_TILE;
        for (uint32_t i = 0; i < ncores; ++i) {
            const uint32_t nx = rt[10 + 2 * i], ny = rt[11 + 2 * i];
            noc_async_write(src, get_noc_addr(nx, ny, src), F_TILE);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < ncores; ++i) {
            const uint32_t nx = rt[10 + 2 * i], ny = rt[11 + 2 * i];
            noc_semaphore_inc(get_noc_addr(nx, ny, sem_k_id), 1);
        }
    }
    {
        volatile tt_l1_ptr uint32_t* sem_k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_k_id);
        noc_semaphore_wait_min(sem_k, n);
        *sem_k = 0;
        cf.push_back(n);
    }
    // 4. the head: every collapse core's partial row sums
    if (is_head) {
        DataflowBuffer pb(cb_np2);
        pb.reserve_back(ncores);
        volatile tt_l1_ptr uint32_t* sem_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p_id);
        noc_semaphore_wait_min(sem_p, ncores);
        *sem_p = 0;
        pb.push_back(ncores);
    }
    // 5. the full width's sum of squares, from the hub
    {
        DataflowBuffer rb(cb_nr), cb(cb_nc);
        volatile tt_l1_ptr uint32_t* sem_c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_c_id);
        noc_semaphore_wait_min(sem_c, 1);
        *sem_c = 0;
        cb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb.get_write_ptr());
        volatile tt_l1_ptr uint32_t* k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
        for (uint32_t row = 0; row < 32; ++row) {
            const uint32_t v = r[at(row, scol)];
            for (uint32_t c = 0; c < 32; ++c) {
                k[at(row, c)] = v;
            }
        }
        cb.push_back(1);
    }
}

// the collapse cores' writer: sk_cn_writer.hpp. rt = [out_addr, col0, slot, head_x, head_y, hub_x, hub_y, is_head,
// sem_p_addr, sem_n_addr, (q_addr)]; the collapse's cb_np is the projection's MIX slot, cb_np2 P, cb_nsb NSB, cb_o O
__attribute__((noinline)) void cn_writer(const skp::Phase& ph) {
    volatile tt_l1_ptr uint32_t* rt = ph.rt_w();
    const uint32_t out_addr = rt[0], col0 = rt[1], slot = rt[2], head_x = rt[3], head_y = rt[4], hub_x = rt[5], hub_y = rt[6];
    const bool is_head = rt[7] != 0;
    const uint32_t sem_p_id = rt[8], sem_n_id = rt[9];
    const uint32_t nu = ph.shp(NU), nt_row = ph.shp(CT);
    const uint32_t flags = ph.flags();
    const bool QDQ = flags & F_QDQ, QDQ_DIAG = flags & F_QDQ_DIAG;
    const uint32_t cb_np = ph.cb(MIX), cb_np2 = ph.cb(P), cb_nsb = ph.cb(NSB), cb_o = ph.cb(O), cb_q = ph.cb(Q);
    {
        DataflowBuffer np(cb_np);
        np.wait_front(1);
        const uint32_t dst = get_write_ptr(cb_np2) + slot * F_TILE;
        noc_async_write(np.get_read_ptr(), get_noc_addr(head_x, head_y, dst), F_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(head_x, head_y, sem_p_id), 1);
        np.pop_front(1);
    }
    if (is_head) {
        DataflowBuffer ns(cb_nsb);
        ns.wait_front(1);
        noc_async_write(ns.get_read_ptr(), get_noc_addr(hub_x, hub_y, get_write_ptr(cb_nsb)), B_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, sem_n_id), 1);
        ns.pop_front(1);
    }
    {
        const InterleavedAddrGen<true> s_out{out_addr, B_TILE};
        DataflowBuffer ob(cb_o);
        ob.wait_front(nu);
        const uint32_t src = ob.get_read_ptr();
        for (uint32_t b = 0; b < nu; ++b) {
            noc_async_write(src + b * B_TILE, s_out.get_noc_addr(col0 + b), B_TILE);
        }
        noc_async_write_barrier();
        if (QDQ) {
            const InterleavedAddrGen<true> s_q{rt[10], B_TILE};
            DataflowBuffer qb(cb_q);
            for (uint32_t b = 0; b < nu; ++b) {
                if (QDQ_DIAG) {
                    qb.wait_front(1);
                    noc_async_write(qb.get_read_ptr(), s_q.get_noc_addr(nt_row + col0 + b), B_TILE);
                    noc_async_write_barrier();
                    qb.pop_front(1);
                }
                qb.wait_front(1);
                noc_async_write(qb.get_read_ptr(), s_q.get_noc_addr(col0 + b), B_TILE);
                noc_async_write_barrier();
                qb.pop_front(1);
            }
        }
        ob.pop_front(nu);
    }
    noc_async_atomic_barrier();
}

// the kind's dispatch over the core's role
// the kind's dispatch over the core's role. With SKP_ROLE defined (one role a core, since the three roles'
// bodies together are over the kernel config ring on this tree) only that role's body is in the binary; the emitter
// builds one kernel a role over the role's cores. A core whose row names another role runs nothing (the status word).
#ifndef SKP_ROLE
#define SKP_HAS(r) 1
#else
#define SKP_HAS(r) (SKP_ROLE == (r))
#endif

inline void reader(const skp::Phase& ph, SegConns* sc) {
    const uint32_t role = ph.roles()[0];
    if (SKP_HAS(ROLE_PROJ) && role == ROLE_PROJ) {
        proj_reader(ph);
    } else if (SKP_HAS(ROLE_HUB) && role == ROLE_HUB) {
        hub_reader(ph, sc);
    } else if (SKP_HAS(ROLE_CN) && role == ROLE_CN) {
        cn_reader(ph, sc);
    }
}

inline void writer(const skp::Phase& ph) {
    const uint32_t role = ph.roles()[0];
    if (SKP_HAS(ROLE_PROJ) && role == ROLE_PROJ) {
        proj_writer(ph);
    } else if (SKP_HAS(ROLE_HUB) && role == ROLE_HUB) {
        hub_writer(ph);
    } else if (SKP_HAS(ROLE_CN) && role == ROLE_CN) {
        cn_writer(ph);
    }
}

}  // namespace skp_split
