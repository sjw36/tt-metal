// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_split_hub_reader.cpp's body with its compile-time arguments at
// offset CTO and its runtime arguments at index RT0 (the phase framework); the standalone
// kernel is the wrapper kernels/sk_split_hub_reader.cpp (CTO = 0, RT0 = 0). Converted mechanically: no other
// change to the body but the hub reader's connection index word and two end-of-phase CB pops.
#pragma once
// The mHC site's split as one program (tt/v41/sk_mhc.py SkSplit): the hub's reader.
//
// 1. the Sinkhorn's 8 constant tiles from DRAM (reader_mhc_split_sinkhorn.cpp's read);
// 2. the K-split cores' S partial tiles: they write them into cb_p (slot = split) and increment sem_p; pushed whole;
// 3. the chip's sum (the compute's, cb_s) put in cb_t at slot my_pos and sent over the fabric to the same slot of
//    the TP group's other hubs (a unicast write a peer, then an atomic increment of its rx counter); every peer's
//    tile waited for (gsem_rx), cb_t pushed (the compute sums it in chip order);
// 4. the coefficient tile: the TP sum's column mix_col broadcast along each row (fp32 words in L1; the tile's four
//    16 x 16 faces), as mhc_mix_reader.cpp builds a coefficient for the rsqrt mix.
// The global counters (ready, rx) are given back at the end, so every launch starts them at 0.
//
// compile_time_args = [cb_p, cb_s, cb_t, cb_r, cb_coef, cb_consts, cb_hdr, S, TP, MIX_COL, SFPU, cb_comb, cb_log,
//                      cb_skin, cb_skout, TensorAccessorArgs(consts)]
// runtime args      = [consts_addr, sem_p_id (a global semaphore's address), my_pos, gsem_ready_addr, gsem_rx_addr, my_noc_x, my_noc_y, timer_addr,
//                      (chip, mesh, fwd) for each of the TP - 1 peers, then the fabric connections]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "seg_conn.hpp"  // the segment's once-opened connections
#include "phase/skz.hpp"  // SKZ(name) a device-profiler zone under -DSKZ_ZONES, else nothing

template <uint32_t CTO>
inline void phase_sk_split_hub_reader(const uint32_t RT0, SegConns* sc = nullptr) {
    const uint32_t consts_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t sem_p_id = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t my_pos = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t gsem_ready_addr = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(RT0 + 4);
    if (sc != nullptr) {
        sc->gate();  // the previous phase's outputs are written and every core has reset (the hub: the releasing core, open at once)
    }
    const uint32_t my_nx = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t my_ny = get_arg_val<uint32_t>(RT0 + 6);
    const uint32_t timer_addr = get_arg_val<uint32_t>(RT0 + 7);

    constexpr uint32_t cb_p = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_s = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_t = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_r = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_consts = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t S = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t TP = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t MIX_COL = get_compile_time_arg_val(CTO + 9);
    constexpr bool SFPU_SINKHORN = get_compile_time_arg_val(CTO + 10) != 0;
    constexpr uint32_t cb_comb = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t cb_log = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t cb_skin = get_compile_time_arg_val(CTO + 13);
    constexpr uint32_t cb_skout = get_compile_time_arg_val(CTO + 14);
    constexpr auto consts_args = TensorAccessorArgs<CTO + 15>();
    // the split's second part (the collapse cores' norm, sk_cn_*.cpp): [NORM, cb_nsb, cb_nr, SCOL, sem_n_id, NCN,
    // ] after the accessor
    constexpr uint32_t NA = consts_args.next_compile_time_args_offset();
    constexpr bool NORM = get_compile_time_arg_val(NA) != 0;
    constexpr uint32_t cb_nsb = get_compile_time_arg_val(NA + 1);
    constexpr uint32_t cb_nr = get_compile_time_arg_val(NA + 2);
    constexpr uint32_t SCOL = get_compile_time_arg_val(NA + 3);
    constexpr uint32_t sem_n_id = get_compile_time_arg_val(NA + 4);
    constexpr uint32_t NCN = get_compile_time_arg_val(NA + 5);
    constexpr uint32_t PEERS = 8 + 2 * NCN;  // runtime args 8 .. 8 + 2 NCN - 1: the collapse cores' noc x, y
    constexpr uint32_t F_TILE = 4096;
    constexpr uint32_t NCONST = 8;
    constexpr uint32_t ARGS_END = PEERS + 3 * (TP - 1);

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

    FabricConnectionManager fabric;
    FabricConnectionManager* fp = &fabric;  // the segment's once-opened connection, or this one
    bool own_c = SK_SEG_OWN_CONN;
    volatile PACKET_HEADER_TYPE* hdr[2] = {nullptr, nullptr};
    volatile PACKET_HEADER_TYPE* hdr_sem = nullptr;
    volatile tt_l1_ptr uint32_t* gsem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_ready_addr);
    volatile tt_l1_ptr uint32_t* gsem_rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
    auto send = [&](uint32_t p, uint32_t src, uint64_t dst_noc, uint32_t size, bool sem) {
        const uint32_t chip = get_arg_val<uint32_t>(RT0 + PEERS + 3 * p), mesh = get_arg_val<uint32_t>(RT0 + PEERS + 3 * p + 1);
        const bool fwd = get_arg_val<uint32_t>(RT0 + PEERS + 3 * p + 2) != 0;
        auto& conn = fwd ? fp->get_forward_connection() : fp->get_backward_connection();
        volatile PACKET_HEADER_TYPE* h = sem ? hdr_sem : hdr[fwd ? 0 : 1];
        fabric_set_unicast_route(h, chip, mesh);
        if (sem) {
            h->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{dst_noc, 1});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        } else {
            // the payload and the peer's rx increment in ONE packet, the increment after the write has landed
            // (flush): a separate atomic-increment packet can overtake the write at the receiver, which then sums
            // a torn tile (a few users' rows off at random steps in the model, never in the probe)
            h->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    dst_noc, safe_get_noc_addr(my_nx, my_ny, gsem_rx_addr, 0), 1, true},
                size);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src, size);
            conn.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        }
    };
#ifdef SKSZ_STAT2
    // form A: the second round, the tile with the statistic to a peer's head collapse core (slot my_pos
    // of its cb_consts, the same L1 address on every core of the program), with the increment of that core's sem_t
    auto send2 = [&](uint32_t p, uint32_t src, uint64_t dst_noc, uint64_t sem_noc) {
        const uint32_t chip = get_arg_val<uint32_t>(RT0 + PEERS + 3 * p), mesh = get_arg_val<uint32_t>(RT0 + PEERS + 3 * p + 1);
        const bool fwd = get_arg_val<uint32_t>(RT0 + PEERS + 3 * p + 2) != 0;
        auto& conn = fwd ? fp->get_forward_connection() : fp->get_backward_connection();
        volatile PACKET_HEADER_TYPE* h = hdr[fwd ? 0 : 1];
        fabric_set_unicast_route(h, chip, mesh);
        h->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, sem_noc, 1, true}, F_TILE);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(src, F_TILE);
        conn.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
    };
    uint32_t ts_base = 0, s2 = 0;  // the head's receive slots (cb_consts' base), the round-2 tile (cb_s's page)
    // form A's second round: the statistic into column SCOL of the chip sum (as the baseline puts it into its tile), that
    // tile to this chip's head collapse core and to each peer's, slot my_pos. Sent at the first point the statistic is
    // in: polled after the TP exchange, after the coefficient and while the reader waits for the Sinkhorn.
    volatile tt_l1_ptr uint32_t* sem_n2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_n_id);
    bool sent2 = false;
    auto round2 = [&]() {
        { SKZ("SKZ-HR-NWAIT2"); noc_semaphore_wait_min(sem_n2, 1); }
        *sem_n2 = 0;
        SKZ("SKZ-HR-SEND2");
        volatile tt_l1_ptr uint16_t* st = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_nsb));
        volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s2);
        for (uint32_t row = 0; row < 32; ++row) {
            const uint32_t fr = row / 16, rr = row % 16;
            m[(fr * 2 + SCOL / 16) * 256 + rr * 16 + SCOL % 16] = ((uint32_t)st[fr * 2 * 256 + rr * 16]) << 16;
        }
        const uint32_t hx = get_arg_val<uint32_t>(RT0 + 8), hy = get_arg_val<uint32_t>(RT0 + 9);
        const uint32_t slot = ts_base + my_pos * F_TILE;
        noc_async_write(s2, get_noc_addr(hx, hy, slot), F_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, SKSZ_SEM_T), 1);
        if constexpr (TP > 1) {
            for (uint32_t p = 0; p < TP - 1; ++p) {
                send2(p, s2, safe_get_noc_addr(hx, hy, slot, 0), safe_get_noc_addr(hx, hy, SKSZ_SEM_T, 0));
            }
        }
        sent2 = true;
    };
    // the statistic polled densely (every coefficient row, every 128 words of a zero fill, every element of a
    // permute, before each wait), so a chip sends round two within about half a us of the statistic's arrival
#define SKSZ_POLL2() do { if (!sent2 && *sem_n2 >= 1) { round2(); } } while (0)
#else
#define SKSZ_POLL2() do { } while (0)
#endif
    if constexpr (TP > 1) { SKZ("SKZ-HR-OPEN");
        if (sc != nullptr && sc->open[0]) {
            fp = &sc->m[0];
            own_c = false;
        } else if (SK_SEG_OWN_CONN) {
            size_t arg_idx = get_arg_val<uint32_t>(RT0 + ARGS_END);  // the index word
            fabric = FabricConnectionManager::build_from_args<
                FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
        }
        DataflowBuffer hb(cb_hdr);
        hb.reserve_back(3);
        const uint32_t h0 = hb.get_write_ptr();
        hb.push_back(3);
        constexpr uint32_t HSZ = (sizeof(PACKET_HEADER_TYPE) + 63) & ~63u;
        hdr[0] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0);
        hdr[1] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + HSZ);
        hdr_sem = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + 2 * HSZ);
        if (own_c) {
            fabric.open_finish();
        }
        // ready: this hub's cb_t may now be written by the peers
        const uint64_t peer_ready = safe_get_noc_addr(my_nx, my_ny, gsem_ready_addr, 0);
        for (uint32_t p = 0; p < TP - 1; ++p) {
            send(p, 0, peer_ready, 0, true);
        }
    }

    // 1. the Sinkhorn's constants
    { SKZ("SKZ-HR-CONST");
        const auto s_consts = TensorAccessor(consts_args, consts_addr, F_TILE);
        DataflowBuffer cc(cb_consts);
        cc.reserve_back(NCONST);
        const uint32_t base = cc.get_write_ptr();
#ifdef SKSZ_STAT2
        ts_base = base;
#endif
        for (uint32_t i = 0; i < NCONST; ++i) {
            noc_async_read(s_consts.get_noc_addr(i), base + i * F_TILE, F_TILE);
        }
        noc_async_read_barrier();
        cc.push_back(NCONST);
    }

    // 2. the K splits' partials
    { SKZ("SKZ-HR-PWAIT");
        DataflowBuffer pb(cb_p);
        pb.reserve_back(S);
        volatile tt_l1_ptr uint32_t* sem_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p_id);  // a global semaphore's address
        noc_semaphore_wait_min(sem_p, S);
        *sem_p = 0;  // the counter's waiter resets it
        pb.push_back(S);
    }
    stamp(0);

    // 3. the TP sum's inputs: this chip's sum in slot my_pos, the peers' in theirs
    DataflowBuffer tb(cb_t);
    tb.reserve_back(TP);
    const uint32_t t_base = tb.get_write_ptr();
    {
        DataflowBuffer sb(cb_s);
        { SKZ("SKZ-HR-SWAIT"); sb.wait_front(1); }
        const uint32_t src = sb.get_read_ptr();
        const uint32_t mine = t_base + my_pos * F_TILE;
        noc_async_write(src, get_noc_addr(my_nx, my_ny, mine), F_TILE);
        noc_async_write_barrier();
        sb.pop_front(1);
#ifdef SKSZ_STAT2
        s2 = src;  // the chip sum stays in cb_s's page (nothing writes cb_s again this call): round 2's tile
        if constexpr (false) {
#else
        if constexpr (NORM) {
#endif
            // the chip's norm statistic (bf16, column 0 of the head collapse core's tile) into the projection's
            // spare column SCOL, so the TP exchange and sum carry it; the projection's columns are untouched
            volatile tt_l1_ptr uint32_t* sem_n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_n_id);
            { SKZ("SKZ-HR-NWAIT"); noc_semaphore_wait_min(sem_n, 1); }
            *sem_n = 0;
            volatile tt_l1_ptr uint16_t* st = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_nsb));
            volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mine);
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t fr = row / 16, rr = row % 16;
                m[(fr * 2 + SCOL / 16) * 256 + rr * 16 + SCOL % 16] = ((uint32_t)st[fr * 2 * 256 + rr * 16]) << 16;
            }
        }
        stamp(1);
        if constexpr (TP > 1) {
            { SKZ("SKZ-HR-RDY"); noc_semaphore_wait_min(gsem_ready, TP - 1); }
            noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_ready_addr), (uint32_t)(0u - (TP - 1)));
            { SKZ("SKZ-HR-SEND"); for (uint32_t p = 0; p < TP - 1; ++p) {
                send(p, mine, safe_get_noc_addr(my_nx, my_ny, mine, 0), F_TILE, false);  // with the rx increment
            } }
            { SKZ("SKZ-HR-RX"); noc_semaphore_wait_min(gsem_rx, TP - 1); }
            noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_rx_addr), (uint32_t)(0u - (TP - 1)));
        }
    }
    tb.push_back(TP);
    stamp(2);
#ifdef SKSZ_STAT2
    if (!sent2 && *sem_n2 >= 1) {
        round2();
    }
#endif

    // 4. the coefficient: row r of every column = R[r, MIX_COL]
    {
        DataflowBuffer rb(cb_r), kb(cb_coef);
        { SKZ("SKZ-HR-RWAIT");
#ifdef SKSZ_STAT2
            while (!rb.pages_available_at_front(1)) {  // polled while the TP sum is computed
                SKSZ_POLL2();
            }
#endif
            rb.wait_front(1); }
        kb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb.get_read_ptr());
        volatile tt_l1_ptr uint32_t* k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kb.get_write_ptr());
        constexpr uint32_t cf = MIX_COL / 16, cc = MIX_COL % 16;
        for (uint32_t row = 0; row < 32; ++row) {
            SKSZ_POLL2();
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
#ifdef SKSZ_STAT2
        if constexpr (false) {  // form A: the head collapse core broadcasts its own TP sum of the second round
#else
        if constexpr (NORM) { SKZ("SKZ-HR-BCAST");
#endif
            // the TP-summed tile (its column SCOL the full width's sum of squares) to every collapse core
            const uint32_t src = rb.get_read_ptr(), dst = get_write_ptr(cb_nr);
            for (uint32_t i = 0; i < NCN; ++i) {
                const uint32_t x = get_arg_val<uint32_t>(RT0 + 8 + 2 * i), y = get_arg_val<uint32_t>(RT0 + 9 + 2 * i);
                noc_async_write(src, get_noc_addr(x, y, dst), F_TILE);
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < NCN; ++i) {
                const uint32_t x = get_arg_val<uint32_t>(RT0 + 8 + 2 * i), y = get_arg_val<uint32_t>(RT0 + 9 + 2 * i);
                noc_semaphore_inc(get_noc_addr(x, y, sem_n_id), 1);
            }
        }
        rb.pop_front(1);
    }
#ifdef SKSZ_STAT2
    if (!sent2 && *sem_n2 >= 1) {
        round2();
    }
#endif
    stamp(3);

    // 5. with the SFPU Sinkhorn: mhc_sinkhorn_permute.h's two permutes (token rows <-> the SFPU layout), unchanged but
    //    for the CB ids
    if constexpr (SFPU_SINKHORN) {
        constexpr uint32_t N_ELEM = 16, T = 32;
        auto row_base = [](uint32_t e, uint32_t tb) { return e + ((tb >> 1) << 9) + ((tb & 1) << 7); };
        auto sk_base = [](uint32_t e, uint32_t tb) { return ((e >> 3) << 8) + (((e & 7) >> 1) << 6) + (e & 1) + (tb << 4); };
        {
            DataflowBuffer lb(cb_log), ib(cb_skin);
            ib.reserve_back(1);
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ib.get_write_ptr());
            for (uint32_t i = 0; i < F_TILE / 4; ++i) {
                if ((i & 127u) == 0) {
                    SKSZ_POLL2();
                }
                z[i] = 0;
            }
            { SKZ("SKZ-HR-LWAIT");
#ifdef SKSZ_STAT2
                SKSZ_POLL2();
                while (!sent2 && !lb.pages_available_at_front(1)) {
                    if (*sem_n2 >= 1) {
                        round2();
                    }
                }
#endif
                lb.wait_front(1); }
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb.get_read_ptr());
            for (uint32_t e = 0; e < N_ELEM; ++e) {
                SKSZ_POLL2();
                for (uint32_t tb = 0; tb < T / 8; ++tb) {
                    volatile tt_l1_ptr uint32_t* s = src + row_base(e, tb);
                    volatile tt_l1_ptr uint32_t* d = z + sk_base(e, tb);
                    for (uint32_t k = 0; k < 8; ++k) {
                        d[2 * k] = s[16 * k];
                    }
                }
            }
            lb.pop_front(1);
            ib.push_back(1);
        }
#ifdef SKSZ_STAT2
        if (!sent2 && *sem_n2 >= 1) {
            round2();
        }
#endif
        {
            DataflowBuffer ob(cb_skout), cbb(cb_comb);
            cbb.reserve_back(1);
            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbb.get_write_ptr());
            for (uint32_t i = 0; i < F_TILE / 4; ++i) {
                if ((i & 127u) == 0) {
                    SKSZ_POLL2();
                }
                d0[i] = 0;
            }
            { SKZ("SKZ-HR-KWAIT");
#ifdef SKSZ_STAT2
                SKSZ_POLL2();
                while (!sent2 && !ob.pages_available_at_front(1)) {
                    if (*sem_n2 >= 1) {
                        round2();
                    }
                }
#endif
                ob.wait_front(1); }
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob.get_read_ptr());
            for (uint32_t e = 0; e < N_ELEM; ++e) {
                SKSZ_POLL2();
                for (uint32_t tb = 0; tb < T / 8; ++tb) {
                    volatile tt_l1_ptr uint32_t* s = src + sk_base(e, tb);
                    volatile tt_l1_ptr uint32_t* d = d0 + row_base(e, tb);
                    for (uint32_t k = 0; k < 8; ++k) {
                        d[16 * k] = s[2 * k];
                    }
                }
            }
            ob.pop_front(1);
            cbb.push_back(1);
        }
    }

#ifdef SKSZ_STAT2
    if (!sent2) {
        round2();
    }
#endif
    if constexpr (TP > 1) {
        if (own_c) {
            fabric.close();
        }
    }
    stamp(4);
    if (timer_addr != 0) {
        // the stamps, cycles from this kernel's start: partials in, own sum out, exchange done, coefficient done,
        // the reader's end
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hdr) + 640);
        for (uint32_t i = 0; i < 5; ++i) {
            out[i] = stamps[i];
        }
        noc_async_write(get_write_ptr(cb_hdr) + 640, get_noc_addr_from_bank_id<true>(0, timer_addr), 20);
        noc_async_write_barrier();
    }
    if constexpr (TP > 1) {  // the header pages popped, so a next phase can reserve them
        DataflowBuffer(cb_hdr).pop_front(3);
    }
    noc_async_atomic_barrier();
}
