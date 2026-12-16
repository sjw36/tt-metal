// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_shared_reader.cpp's body with its compile-time arguments at
// offset CTO, its program semaphores at the window SEMO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_shared_reader.cpp (CTO = 0, SEMO = 0, RT0 = 0). Converted
// mechanically: no other change to the body but the shared semaphore ids made relative to the window.
#pragma once
// Reader of the router program's shared-expert phase (tt/v41/sk_moe.py SkTopk with shared=, V41_SK_MOE=...,shared;
// the stage kernel). Five grid rows beside the router's cores, GXS cores a row:
//
// * segment rows s = 0..3 (row Y0 + s): row s holds x's quarter s (the chip at TP position s's shard of the qdq'd
//   expert input, rows 0 to 31) and computes K segment s of the shared expert's gate and up columns (core k: the
//   columns c with c % GXS == k of the 2 NI, c < NI gate column c, else up column c - NI). Row my_pos reads its quarter
//   from DRAM (core k the tiles t with t % GXS == k), multicasts its tiles to the row and writes them into the x hub's
//   cb_sx; the other rows get theirs from the x hub, which exchanges quarters with the TP peers over the fabric (one
//   line multicast a direction, link 1) and multicasts quarter s to row s. Each row core then writes its tiles of the
//   quarter into the gathered x (both tile rows: rows 32 to 63 repeat 0 to 31), the all-gather the dispatch reads.
// * the owner row (Y0 + 4): core k owns the pairs j with j % GXS == k (gate and up column j), receives their 8 fp32
//   segment partials, and the compute makes the activation tile j; the last core is the x hub and the collector of
//   the activation row (NI tiles), which it multicasts to every phase core.
// * every core: down columns d with d % (5 GXS) == its index, the activated row times down column d (K = NI).
//
// compile_time_args = [cb_sx, cb_sw, cb_sdw, cb_srecv, cb_sact, cb_xrecv, cb_shdr, NI, XQ, GXS, PAYLOAD, TP, W_TILE,
//                      NT_DOWN, TensorAccessorArgs(xq, xg, wg, wu, wd)...]
// runtime args      = [role (0 segment, 1 owner row), s, k, my_pos, n_gu, gu cols * 4, n_down, down cols * 4, n_pairs,
//                      is_xhub, xq, xg, wg, wu, wd addresses, row noc x0, row noc x1, row noc y, rect x0 y0 x1 y1,
//                      xhub noc x, y, the row's noc x * GXS, (x hub:) gready, grx, row noc y of each segment row * 4,
//                      (has, chip, mesh, hops E W N S) forward then backward, fabric connection args]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "sk_mcast.hpp"  // multicasts as linked chains
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "seg_conn.hpp"  // the segment's once-opened connections

// the shared phase's six semaphores relative to its window SEMO (the standalone program gives
// them the window 0, the router's own six are on other cores; they were the ids 6 to 11)
constexpr uint32_t SEM_SX = 0, SEM_SXH = 1, SEM_SOWN = 2, SEM_ACT = 3, SEM_ACTC = 4, SEM_ONE = 5;

template <uint32_t CTO, uint32_t SEMO>
inline void phase_sk_shared_reader(const uint32_t RT0, SegConns* sc = nullptr) {
    constexpr uint32_t cb_sx = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_sw = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_sdw = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_srecv = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_sact = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_xrecv = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_shdr = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t NI = get_compile_time_arg_val(CTO + 7);    // the shared expert's intermediate tiles a chip (18)
    constexpr uint32_t XQ = get_compile_time_arg_val(CTO + 8);    // x tiles a quarter (40)
    constexpr uint32_t GXS = get_compile_time_arg_val(CTO + 9);   // cores a row
    constexpr uint32_t PAYLOAD = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t TP = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t NT_DOWN = get_compile_time_arg_val(CTO + 13);  // down's output column tiles (the hidden, 160)
    constexpr auto xq_args = TensorAccessorArgs<CTO + 14>();
    constexpr auto xg_args = TensorAccessorArgs<xq_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<xg_args.next_compile_time_args_offset()>();
    constexpr auto wu_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto wd_args = TensorAccessorArgs<wu_args.next_compile_time_args_offset()>();
    // 1: no fabric (a probe of the rest: the x hub multicasts its receive area as it is), V41_SK_SHARED_FAKEX
    constexpr uint32_t FAKEX = get_compile_time_arg_val(wd_args.next_compile_time_args_offset());
    // V41_SK_SHARED_DBG: every semaphore wait bounded; a timeout recorded (code, value seen) and passed, the record
    // written to the debug page of this core (row-major uint32 [cores, 64], words 0..31 the reader's) at the end
    constexpr auto dbg_args = TensorAccessorArgs<wd_args.next_compile_time_args_offset() + 1>();
    constexpr uint32_t DBG = get_compile_time_arg_val(dbg_args.next_compile_time_args_offset());
    // V41_SK_SHARED_SKIP (a probe's bisection, wrong results): 2 no x distribution, 4 no partial sends, 8 no act row,
    // 16 no weight reads (the slots reserved and pushed as they lie; a split probe)
    constexpr uint32_t SKIP = get_compile_time_arg_val(dbg_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t X_TILE = 2048;
    // V41_DNW=sh (1) / sh.r (2):
    // 1: on every core but the x hub the writer (NoC 1) issues this core's gate / up and down reads into the same
    // slots and sets SEM_ONE (unused off the x hub) once they are in; this reader reserves as before, issues none of
    // them, and waits for the word (then resets it) where it pushes the slots. 2: the role-0 cores issue their reads
    // after their x quarter is in (the SEM_SX wait), not at the start. 3 (sh.r.d): as 2 for the gate / up
    // reads only, the down reads at the start. Undefined: 0, the baseline program
#ifdef V41_DNW_SH
    constexpr uint32_t SH = V41_DNW_SH;
#else
    constexpr uint32_t SH = 0;
#endif
    static_assert(SH <= 3, "V41_DNW_SH: 1 (sh), 2 (sh.r) or 3 (sh.r.d)");
    static_assert(TP == 4, "four quarters");
    (void)NT_DOWN;

    const uint32_t role = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t s = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t k = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t my_pos = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t n_gu = get_arg_val<uint32_t>(RT0 + 4);
    constexpr uint32_t GU = 5, ND = 9;
    const uint32_t n_down = get_arg_val<uint32_t>(RT0 + ND);
    constexpr uint32_t DN = 10;
    const uint32_t n_pairs = get_arg_val<uint32_t>(RT0 + 14);
    const uint32_t is_xhub = get_arg_val<uint32_t>(RT0 + 15);
    constexpr uint32_t A = 16;
    const auto xq = TensorAccessor(xq_args, get_arg_val<uint32_t>(RT0 + A), X_TILE);
    const auto xg = TensorAccessor(xg_args, get_arg_val<uint32_t>(RT0 + A + 1), X_TILE);
    const auto wg = TensorAccessor(wg_args, get_arg_val<uint32_t>(RT0 + A + 2), W_TILE);
    const auto wu = TensorAccessor(wu_args, get_arg_val<uint32_t>(RT0 + A + 3), W_TILE);
    const auto wd = TensorAccessor(wd_args, get_arg_val<uint32_t>(RT0 + A + 4), W_TILE);
    const uint32_t rx0 = get_arg_val<uint32_t>(RT0 + A + 5), rx1 = get_arg_val<uint32_t>(RT0 + A + 6), ry = get_arg_val<uint32_t>(RT0 + A + 7);
    const uint32_t ax0 = get_arg_val<uint32_t>(RT0 + A + 8), ay0 = get_arg_val<uint32_t>(RT0 + A + 9);
    const uint32_t ax1 = get_arg_val<uint32_t>(RT0 + A + 10), ay1 = get_arg_val<uint32_t>(RT0 + A + 11);
    const uint32_t hx = get_arg_val<uint32_t>(RT0 + A + 12), hy = get_arg_val<uint32_t>(RT0 + A + 13);
    constexpr uint32_t RX = A + 16;    // the row's NoC x coordinates
    constexpr uint32_t H = RX + GXS;  // the x hub's arguments
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMO + id)); };
    const uint32_t dbg_addr = get_arg_val<uint32_t>(RT0 + A + 14), dbg_idx = get_arg_val<uint32_t>(RT0 + A + 15);
    uint32_t dbgw[32];
    uint32_t nerr = 0, stage = 0;
    for (uint32_t i = 0; i < 32; ++i) {
        dbgw[i] = 0;
    }
    auto swait = [&](volatile tt_l1_ptr uint32_t* p, uint32_t v, uint32_t code) {
        if constexpr (!DBG) {
            noc_semaphore_wait_min(p, v);
            return;
        }
        uint32_t n = 0;
        do {
            invalidate_l1_cache();
            if (++n > 20000000u) {
                if (nerr < 14) {
                    dbgw[2 + 2 * nerr] = code;
                    dbgw[3 + 2 * nerr] = *p;
                }
                ++nerr;
                return;
            }
        } while (*p < v);
    };

    DataflowBuffer sx(cb_sx), sw(cb_sw), sdw(cb_sdw), srecv(cb_srecv), sact(cb_sact);
    const uint32_t sx_l1 = sx.get_write_ptr();
    // the weights: every block one request (column-sharded copies), the DRAM busy while x is exchanged; on the row
    // holding this chip's quarter, after its x reads (a read barrier waits for every read issued before it)
    const bool rd_issue = !(SH == 1 && !is_xhub);  // V41_DNW=sh: the writer issues them
    auto issue_weights = [&](bool gu, bool dn) {
        if (role == 0 && gu) {
            sw.reserve_back(n_gu * XQ);
            for (uint32_t u = 0; u < (((SKIP & 16) || !rd_issue) ? 0 : n_gu); ++u) {
                const uint32_t c = get_arg_val<uint32_t>(RT0 + GU + u);
                const uint32_t n = c % NI;
                const uint64_t src = c < NI ? wg.get_noc_addr(s * XQ * NI + n) : wu.get_noc_addr(s * XQ * NI + n);
                noc_async_read(src, sw.get_write_ptr() + u * XQ * W_TILE, XQ * W_TILE);
            }
        }
        if (!dn) {
            return;
        }
        sdw.reserve_back(n_down * NI);
        for (uint32_t u = 0; u < (((SKIP & 16) || !rd_issue) ? 0 : n_down); ++u) {
            const uint32_t d = get_arg_val<uint32_t>(RT0 + DN + u);
            noc_async_read(wd.get_noc_addr(d), sdw.get_write_ptr() + u * NI * W_TILE, NI * W_TILE);
        }
    };
    // V41_DNW=sh.r / sh.r.d: which of a role-0 core's reads wait for its SEM_SX (the rest are issued where they were)
    const bool late_gu = (SH == 2 || SH == 3) && role == 0;
    const bool late_dn = SH == 2 && role == 0;
    const bool late = late_gu || late_dn;
    // the reader's knowledge that this core's weights are in: after the read barrier before the first push of a
    // weight slot, or under V41_DNW=sh the writer's word (V41_SK_MOE_TIMERS: the stamp "W landed", word 2 of the slot)
    bool w_in = false;
    uint32_t w_ts = 0;
    auto weights_in = [&]() {
        if (w_in) {
            return;
        }
        if (!rd_issue) {
            noc_semaphore_wait_min(sem(SEM_ONE), 1);
            *sem(SEM_ONE) = 0;
        }
#ifdef SKM_STIMER
        w_ts = get_timestamp_32b();
#endif
        w_in = true;
    };
    (void)w_ts;
    if (!(role == 0 && s == my_pos) && !(late_gu && late_dn)) {
        // the shared expert's weights before the gate (independent of the previous phase)
        issue_weights(!late_gu, !late_dn);
    }
    if (sc != nullptr) {
        sc->gate();  // the previous phase's outputs are written and every core has reset (xq, the split's q); after the weights
    }

    if (role == 0) {
        sx.reserve_back(XQ);
        if (s == my_pos && (SKIP & 2) && !(late_gu && late_dn)) {
            issue_weights(!late_gu, !late_dn);
        }
        if (s == my_pos && !(SKIP & 2)) {  // this chip's quarter: a share of it from DRAM, to the row and to the x hub
            for (uint32_t t = k; t < XQ; t += GXS) {
                noc_async_read(xq.get_noc_addr(t), sx_l1 + t * X_TILE, X_TILE);
            }
            noc_async_read_barrier();
            for (uint32_t t = k; t < XQ; t += GXS) {  // the row's share as one linked chain, the last tile closes it
                const uint32_t a = sx_l1 + t * X_TILE;
                noc_async_write_multicast(a, get_noc_multicast_addr(rx0, ry, rx1, ry, a), X_TILE, GXS - 1, t + GXS < XQ);
            }
            for (uint32_t t = k; t < XQ; t += GXS) {  // then the hub's copy, unicast, after the chain is closed
                const uint32_t a = sx_l1 + t * X_TILE;
                noc_async_write(a, get_noc_addr(hx, hy, a), X_TILE);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(SEMO + SEM_SXH)), 1);
            // every core of the row (this one included) counts each sender once
            for (uint32_t i = 0; i < GXS; ++i) {
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(RT0 + RX + i), ry, get_semaphore(SEMO + SEM_SX)), 1);
            }
            noc_async_atomic_barrier();
            if (!(late_gu && late_dn)) {
                issue_weights(!late_gu, !late_dn);
            }
        }
    }

    if (is_xhub && FAKEX && !(SKIP & 2)) {
        const uint32_t recv_l1 = DataflowBuffer(cb_xrecv).get_write_ptr();
        swait(sem(SEM_SXH), GXS, 1);
        stage = 1;
        *sem(SEM_ONE) = 1;
        for (uint32_t q = 0; q < TP; ++q) {
            if (q == my_pos) {
                continue;
            }
            const uint32_t y = get_arg_val<uint32_t>(RT0 + H + 2 + q);
            sk_mcast_last(recv_l1 + q * XQ * X_TILE, get_noc_multicast_addr(rx0, y, rx1, y, sx_l1), XQ * X_TILE, GXS);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(get_semaphore(SEMO + SEM_ONE), get_noc_multicast_addr(rx0, y, rx1, y, get_semaphore(SEMO + SEM_SX)), GXS);
            noc_async_write_barrier();  // the next row is another rectangle
        }
        noc_async_write_barrier();
    }
    if (is_xhub && !FAKEX) {  // the quarters to and from the TP peers, then quarter q multicast to row q
        const uint32_t gready_addr = get_arg_val<uint32_t>(RT0 + H), grx_addr = get_arg_val<uint32_t>(RT0 + H + 1);
        constexpr uint32_t ROWY = H + 2;
        constexpr uint32_t PEERS = H + 2 + TP;
        volatile tt_l1_ptr uint32_t* gready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gready_addr);
        volatile tt_l1_ptr uint32_t* grx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(grx_addr);
        size_t arg_idx = RT0 + PEERS + 14;
        FabricConnectionManager fabric_own;  // the segment's once-opened connection (link 1), or this one
        const bool own_c = SK_SEG_OWN_CONN && !(sc != nullptr && sc->open[1]);
        if (own_c) {
            fabric_own = FabricConnectionManager::build_from_args<
                FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
        }
        FabricConnectionManager& fabric = own_c ? fabric_own : sc->m[1];
        DataflowBuffer hb(cb_shdr);
        const uint32_t h0 = hb.get_write_ptr();
        constexpr uint32_t HSZ = (sizeof(PACKET_HEADER_TYPE) + 63) & ~63u;
        static_assert(HSZ <= 256, "a header a cb_shdr page");
        volatile PACKET_HEADER_TYPE* hdr[2] = {
            reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0), reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + HSZ)};
        volatile PACKET_HEADER_TYPE* hdr_sem = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + 2 * HSZ);
        if (own_c) {
            fabric.open_finish();
        }
        auto has_dir = [&](uint32_t d) { return get_arg_val<uint32_t>(RT0 + PEERS + 7 * d) != 0; };
        auto send = [&](uint32_t d, uint32_t src, uint64_t dst_noc, uint32_t size, bool is_sem) {
            const uint32_t a = PEERS + 7 * d;
            auto& conn = d == 0 ? fabric.get_forward_connection() : fabric.get_backward_connection();
            volatile PACKET_HEADER_TYPE* h = is_sem ? hdr_sem : hdr[d];
            fabric_set_mcast_route(
                h,
                get_arg_val<uint32_t>(RT0 + a + 1),
                get_arg_val<uint32_t>(RT0 + a + 2),
                get_arg_val<uint32_t>(RT0 + a + 3),
                get_arg_val<uint32_t>(RT0 + a + 4),
                get_arg_val<uint32_t>(RT0 + a + 5),
                get_arg_val<uint32_t>(RT0 + a + 6));
            if (is_sem) {
                h->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{dst_noc, 1});
                conn.wait_for_empty_write_slot();
                conn.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
            } else {
                h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, size);
                conn.wait_for_empty_write_slot();
                conn.send_payload_without_header_non_blocking_from_address(src, size);
                conn.send_payload_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
            }
        };
        for (uint32_t d = 0; d < 2; ++d) {  // ready: this hub's receive area is free
            if (has_dir(d)) {
                send(d, 0, safe_get_noc_addr(hx, hy, gready_addr, 0), 0, true);
            }
        }
        const uint32_t recv_l1 = DataflowBuffer(cb_xrecv).get_write_ptr();
        constexpr uint32_t BYTES = XQ * X_TILE;
        noc_semaphore_wait_min(sem(SEM_SXH), GXS);  // this chip's quarter assembled in this core's cb_sx
        noc_semaphore_wait_min(gready, TP - 1);
        noc_semaphore_inc(get_noc_addr(hx, hy, gready_addr), (uint32_t)(0u - (TP - 1)));
        const uint32_t dst = recv_l1 + my_pos * BYTES;  // slot my_pos on every peer
        for (uint32_t off = 0; off < BYTES; off += PAYLOAD) {
            const uint32_t n = BYTES - off < PAYLOAD ? BYTES - off : PAYLOAD;
            for (uint32_t d = 0; d < 2; ++d) {
                if (has_dir(d)) {
                    send(d, sx_l1 + off, safe_get_noc_addr(hx, hy, dst + off, 0), n, false);
                }
            }
        }
        for (uint32_t d = 0; d < 2; ++d) {  // after the data on the same route: arrives after it
            if (has_dir(d)) {
                send(d, 0, safe_get_noc_addr(hx, hy, grx_addr, 0), 0, true);
            }
        }
        noc_semaphore_wait_min(grx, TP - 1);
        noc_semaphore_inc(get_noc_addr(hx, hy, grx_addr), (uint32_t)(0u - (TP - 1)));
        if (own_c) {
            fabric.close();
        }
        *sem(SEM_ONE) = 1;
        for (uint32_t q = 0; q < TP; ++q) {
            if (q == my_pos) {
                continue;
            }
            const uint32_t y = get_arg_val<uint32_t>(RT0 + ROWY + q);
            sk_mcast_last(recv_l1 + q * BYTES, get_noc_multicast_addr(rx0, y, rx1, y, sx_l1), BYTES, GXS);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(get_semaphore(SEMO + SEM_ONE), get_noc_multicast_addr(rx0, y, rx1, y, get_semaphore(SEMO + SEM_SX)), GXS);
            noc_async_write_barrier();  // the next row is another rectangle
        }
        noc_async_write_barrier();
    }

    if (role == 0) {  // the quarter is in: to the compute, and this core's share of it into the gathered x
        if (!(SKIP & 2)) {
            swait(sem(SEM_SX), s == my_pos ? GXS : 1, 2);
        }
        if (late) {
            issue_weights(late_gu, late_dn);
        }
        stage = 2;
        sx.push_back(XQ);
        for (uint32_t t = k; t < XQ; t += GXS) {
            const uint32_t col = s * XQ + t;
            noc_async_write(sx_l1 + t * X_TILE, xg.get_noc_addr(col), X_TILE);
            noc_async_write(sx_l1 + t * X_TILE, xg.get_noc_addr(TP * XQ + col), X_TILE);
        }
        noc_async_read_barrier();
        weights_in();
        sw.push_back(n_gu * XQ);
    }
    if (n_pairs > 0) {  // an owner: its pairs' 8 segment partials each
        srecv.reserve_back(8 * n_pairs);
        if (!(SKIP & 4)) {
            swait(sem(SEM_SOWN), 8 * n_pairs, 3);
        }
        stage = 3;
        srecv.push_back(8 * n_pairs);
    }
    // the activated row (the collector's multicast), then the down columns
    sact.reserve_back(NI);
    if (is_xhub && !(SKIP & 8)) {  // the collector: the activated row to every phase core, then SEM_ACT = 1
        const uint32_t act = sact.get_write_ptr();
        swait(sem(SEM_ACTC), NI, 5);
        noc_async_write_barrier();  // no multicast of this core in flight when the path is reserved
        sk_mcast_last(act, get_noc_multicast_addr(ax0, ay0, ax1, ay1, act), NI * X_TILE, 5 * GXS - 1);
        noc_async_write_barrier();
        *sem(SEM_ACT) = 1;
        noc_semaphore_set_multicast(get_semaphore(SEMO + SEM_ACT), get_noc_multicast_addr(ax0, ay0, ax1, ay1, get_semaphore(SEMO + SEM_ACT)), 5 * GXS - 1);
        noc_async_write_barrier();
        stage = 5;
    }
    if (!(SKIP & 8)) {
        swait(sem(SEM_ACT), 1, 4);
    }
    stage = 4;
    sact.push_back(NI);
    noc_async_read_barrier();
    weights_in();
    sdw.push_back(n_down * NI);
    noc_async_write_barrier();
    if constexpr (DBG) {
        const auto dbgt = TensorAccessor(dbg_args, dbg_addr, 256);
        DataflowBuffer hb(cb_shdr);
        volatile tt_l1_ptr uint32_t* l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hb.get_write_ptr() + 3 * 256);
        dbgw[0] = 0xD0000000u | stage;
        dbgw[1] = nerr;
        for (uint32_t i = 0; i < 32; ++i) {
            l[i] = dbgw[i];
        }
        noc_async_write(hb.get_write_ptr() + 3 * 256, dbgt.get_noc_addr(dbg_idx), 128);
        noc_async_write_barrier();
    }
#ifdef SKM_STIMER
    {  // V41_SK_MOE_TIMERS=1: this core's reader end, 64-byte slot dbg_idx
        DataflowBuffer hb(cb_shdr);
        const uint32_t l1 = hb.get_write_ptr() + 3 * 256;
        volatile tt_l1_ptr uint32_t* l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        l[0] = get_timestamp_32b();
        l[1] = 0xA0000000u | dbg_idx;
        l[2] = w_ts;  // "W landed"
        noc_async_write(l1, get_noc_addr_from_bank_id<true>(0, SKM_STIMER + 64 * dbg_idx), 64);
        noc_async_write_barrier();
    }
#endif
}
