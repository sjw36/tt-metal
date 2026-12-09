// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_tail_reader.cpp's body with its compile-time arguments at
// offset CTO, its program semaphores at the window SEMO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_tail_reader.cpp (CTO = 0, SEMO = 0, RT0 = 0). Converted
// mechanically: no other change to the body but the two fabric connection indices made relative to RT0.
#pragma once
// SKX_CH / SKX_NCH / SKX_FOFF, when
// defined, trim the reduce-scatter's exchange to part of each bf16 tile: SKX_NCH chunks of SKX_CH bytes at tile
// offsets c * SKX_FOFF (faces 0-1 rows 0-15: one chunk of 1,024; rows 0-3: two of 128 at 0 and 512), packed
// SKX_NCH * SKX_CH bytes a tile in the send and receive areas; the final owners zero the rest of a received slot
// while the exchange runs. Undefined: the code as it was.
// Reader of the decode MoE's tail as one program a chip (tt/v41/sk_moe.py SkMoeTail).
// Logical core 0 is the hub; cores 1 .. NW are the workers, worker w owning column tiles j0 .. j0 + TPC - 1 of the
// hidden width (all of one chip's quarter, so a worker is either a final owner or a sender).
//
// A worker builds, per column tile, the K activation tiles of moe_tail_reader.cpp (the combine rows whose expert is
// in this chip's dispatch group, zero elsewhere) plus a (K + 1)-th: the shared expert's partial tile, read as it is,
// with a score tile of 1.0 in column 0, so the compute kernel's MAC adds it in fp32. The partial (bf16) goes to its
// final owner on this chip (cb_sum, slot my_pos) or into the hub's send area; the hub sends each peer its NF tiles
// over the fabric (SkOut's exchange, kernels/sk_out_reader.cpp) and the final owners pull the three received
// partials into cb_sum. Semaphores (program): GO on every core (hub: 1 = cb_info holds the send / receive areas,
// 2 = the exchange done), PARTS on the hub (partials for the peers in its send area), OWN on a final owner (its own
// partials in cb_sum).
//
// compile_time_args = [cb_act, cb_score, cb_scratch, cb_sum, cb_send, cb_recv, cb_hdr, cb_info, T, K, TPC,
//                      TABLE_WORDS, TP, NF, PAYLOAD, GRID_N, X_TILE, SHARED_ROW_TILES,
//                      TensorAccessorArgs(combine, scores, indices, table, shared)...]
// ``V41_SK_MOE=...,ep`` (EP = 1; tt/v41/sk_ep.py): the routed part is no longer the combine rows and their weights but
// the column's weighted partials (kernels/sk_ep_*.cpp): ``combine`` is this chip's partial tile row (bf16 TILE, the
// column's 32 tokens, token (h, t) at row 16 h + t), ``indices`` the gathered virtual index tiles, ``table`` this
// chip's SP rank h, K = 2. Slot 0 is this chip's own tokens' half of its partial (rows 0 .. 15), slot 1 the SP
// partner's partial of the same tokens, received over the fabric, slot 2 the shared partial, all of weight 1.0. The
// exchange: each worker writes the partner's tokens' live rows of its column tiles (rows 0 .. L - 1 of faces
// 2 h' and 2 h' + 1, L the live rows of the column from the index tiles) into the SP hub's send area and counts them
// there (SEM_SPP); the SP hub (a core past the workers, compile-time SP_NX / SP_NY) sends the area to its SP partner's
// receive area over the fabric (a ready handshake, then fused write + increment packets on gsem_sp_rx), then
// multicasts the receive area's address as SEM_SPR, which the workers wait for and read their rows from. SEM_SPS
// carries the send area's address to the workers the same way.
//
// runtime args      = [combine, scores, indices, table, shared addresses, is_hub, is_worker, j0, my_pos, hub_nx,
//                      hub_ny, x0 y0 x1 y1 (the grid), gsem_ready, gsem_rx, my_nx, my_ny, (chip, mesh, fwd) * TP,
//                      fabric connection args (hub only)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "seg_conn.hpp"  // the segment's once-opened connections
#include "sk_gsem.hpp"

constexpr uint32_t TAIL_SEM_GO = 0, TAIL_SEM_PARTS = 1, SEM_OWN = 2, SEM_COEF = 3;
constexpr uint32_t SEM_SPS = 4, SEM_SPR = 5, SEM_SPP = 6;  // EP: the SP hub's send area, receive area, deposits

template <uint32_t CTO, uint32_t SEMO>
inline void phase_sk_tail_reader(const uint32_t RT0, SegConns* sc = nullptr) {
    const uint32_t combine_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t scores_addr = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t indices_addr = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t table_addr = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t shared_addr = get_arg_val<uint32_t>(RT0 + 4);
    const uint32_t is_hub = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t is_worker = get_arg_val<uint32_t>(RT0 + 6);
    const uint32_t j0 = get_arg_val<uint32_t>(RT0 + 7);
    const uint32_t my_pos = get_arg_val<uint32_t>(RT0 + 8);
    const uint32_t hub_nx = get_arg_val<uint32_t>(RT0 + 9);
    const uint32_t hub_ny = get_arg_val<uint32_t>(RT0 + 10);
    const uint32_t gx0 = get_arg_val<uint32_t>(RT0 + 11), gy0 = get_arg_val<uint32_t>(RT0 + 12);
    const uint32_t gx1 = get_arg_val<uint32_t>(RT0 + 13), gy1 = get_arg_val<uint32_t>(RT0 + 14);
    const uint32_t gsem_ready_addr = get_arg_val<uint32_t>(RT0 + 15);
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(RT0 + 16);
    if (sc != nullptr) {
        sc->gate();  // the previous phase's outputs are written and every core has reset (the FFN's out)
    }
    const uint32_t my_nx = get_arg_val<uint32_t>(RT0 + 17);
    const uint32_t my_ny = get_arg_val<uint32_t>(RT0 + 18);
    constexpr uint32_t PEERS = 19;

    constexpr uint32_t cb_act = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_score = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_send = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t cb_info = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t T = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t K = get_compile_time_arg_val(CTO + 9);
    constexpr uint32_t TPC = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t TABLE_WORDS = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t TP = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t NF = get_compile_time_arg_val(CTO + 13);
    constexpr uint32_t PAYLOAD = get_compile_time_arg_val(CTO + 14);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(CTO + 15);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(CTO + 16);
    constexpr uint32_t SHARED_ROW_TILES = get_compile_time_arg_val(CTO + 17);  // tiles in a tile row of the shared partial
    constexpr auto combine_args = TensorAccessorArgs<CTO + 18>();
    constexpr auto scores_args = TensorAccessorArgs<combine_args.next_compile_time_args_offset()>();
    constexpr auto indices_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    constexpr auto shared_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    // V41_SK_MHC=...,post: hc_post as the owners' epilogue
    constexpr uint32_t PO = shared_args.next_compile_time_args_offset();
    constexpr uint32_t POST = get_compile_time_arg_val(PO);
    constexpr uint32_t cb_res = get_compile_time_arg_val(PO + 1);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(PO + 2);
    constexpr uint32_t cb_csrc = get_compile_time_arg_val(PO + 3);
    constexpr uint32_t F_TILE = get_compile_time_arg_val(PO + 4);
    constexpr auto res_args = TensorAccessorArgs<PO + 5>();
    constexpr auto post_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr uint32_t POST_SELF = get_compile_time_arg_val(comb_args.next_compile_time_args_offset());
    constexpr uint32_t EPO = comb_args.next_compile_time_args_offset() + 1;
    constexpr uint32_t EP = get_compile_time_arg_val(EPO);
    constexpr uint32_t SP_NX = get_compile_time_arg_val(EPO + 1), SP_NY = get_compile_time_arg_val(EPO + 2);
    constexpr uint32_t cb_sps = get_compile_time_arg_val(EPO + 3), cb_spr = get_compile_time_arg_val(EPO + 4);
    constexpr uint32_t ESENT = get_compile_time_arg_val(EPO + 5);  // a virtual index at or above it: no expert
    constexpr uint32_t GH = get_compile_time_arg_val(EPO + 6), GTPC = get_compile_time_arg_val(EPO + 7);
    constexpr uint32_t NT = get_compile_time_arg_val(EPO + 8);  // column tiles of the hidden width
    constexpr uint32_t NW = get_compile_time_arg_val(EPO + 9);  // workers (deposits the SP hub waits for)
    // the tail's semaphores are global semaphores (sk_gsem.hpp): GADDR[id] the address of GO, PARTS, OWN, COEF,
    // SPS, SPR, SPP; then the SPS and SPR data words (the SP hub's send and receive area addresses, written before the
    // flags) and this reader's epoch word. GO, SPS and SPR are flags (epoch-stamped), the rest counters their waiters reset.
    constexpr uint32_t GSA = EPO + 10;
    constexpr uint32_t GADDR[7] = {get_compile_time_arg_val(GSA + 0), get_compile_time_arg_val(GSA + 1), get_compile_time_arg_val(GSA + 2),
                                   get_compile_time_arg_val(GSA + 3), get_compile_time_arg_val(GSA + 4), get_compile_time_arg_val(GSA + 5),
                                   get_compile_time_arg_val(GSA + 6)};
    constexpr uint32_t G_SPS_DATA = get_compile_time_arg_val(GSA + 7), G_SPR_DATA = get_compile_time_arg_val(GSA + 8);
    constexpr uint32_t G_EPOCH = get_compile_time_arg_val(GSA + 9);
    const uint32_t gE = gsem_epoch(G_EPOCH);
    static_assert(!EP || (K == 2 && GH == 2), "EP: slots own, peer; two SP ranks");
    constexpr uint32_t NS = 4, NJ = 4, NK = NS + 1, NCOEF = NJ * NK;  // hc_post: 4 streams, h first
    constexpr uint32_t K1 = K + 1;
#ifndef SKX_CH
    static_assert((NF * X_TILE) % PAYLOAD == 0, "a peer's slice must be whole packets");
#endif
    static_assert(T <= 32, "one tile of tokens");
    (void)SHARED_ROW_TILES;

    volatile tt_l1_ptr uint32_t* go = gsem_ptr(GADDR[TAIL_SEM_GO]);
    auto sem_ptr = [&](uint32_t id) { return gsem_ptr(GADDR[id]); };
    DataflowBuffer info(cb_info);
    volatile tt_l1_ptr uint32_t* inf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());

    if (is_hub) {
        FabricConnectionManager fabric;
        FabricConnectionManager* fp = &fabric;  // the segment's once-opened connection (link 0), or this one
        bool own_c = SK_SEG_OWN_CONN;
        volatile PACKET_HEADER_TYPE* hdr[2] = {nullptr, nullptr};  // [fwd ? 0 : 1]
        volatile PACKET_HEADER_TYPE* hdr_sem = nullptr;
        volatile tt_l1_ptr uint32_t* gsem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_ready_addr);
        volatile tt_l1_ptr uint32_t* gsem_rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
        auto send = [&](uint32_t q, uint32_t src, uint64_t dst_noc, uint32_t size, bool sem) {
            const uint32_t chip = get_arg_val<uint32_t>(RT0 + PEERS + 3 * q), mesh = get_arg_val<uint32_t>(RT0 + PEERS + 3 * q + 1);
            const bool fwd = get_arg_val<uint32_t>(RT0 + PEERS + 3 * q + 2) != 0;
            auto& conn = fwd ? fp->get_forward_connection() : fp->get_backward_connection();
            volatile PACKET_HEADER_TYPE* h = sem ? hdr_sem : hdr[fwd ? 0 : 1];
            fabric_set_unicast_route(h, chip, mesh);
            if (sem) {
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
        DataflowBuffer sb(cb_send), rb(cb_recv);
        const uint32_t send_l1 = sb.get_write_ptr();
        const uint32_t recv_l1 = rb.get_write_ptr();
        // the send and receive areas' addresses to every core, then GO = 1 (the workers' writers wait on it)
        inf[0] = send_l1;
        inf[1] = recv_l1;
        noc_async_write_multicast(info.get_write_ptr(), get_noc_multicast_addr(gx0, gy0, gx1, gy1, info.get_write_ptr()), 64, GRID_N - 1);
        noc_async_write_barrier();
        *go = gsem_flag_value(gE, 1);
        noc_semaphore_set_multicast(GADDR[TAIL_SEM_GO], get_noc_multicast_addr(gx0, gy0, gx1, gy1, GADDR[TAIL_SEM_GO]), GRID_N - 1);

        if (sc != nullptr && sc->open[0]) {
            fp = &sc->m[0];
            own_c = false;
        } else if (SK_SEG_OWN_CONN) {
            size_t arg_idx = RT0 + PEERS + 3 * TP;
            fabric = FabricConnectionManager::build_from_args<
                FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
        }
        DataflowBuffer hb(cb_hdr);
        hb.reserve_back(3);
        const uint32_t h0 = hb.get_write_ptr();
        hb.push_back(3);
        constexpr uint32_t HSZ = (sizeof(PACKET_HEADER_TYPE) + 63) & ~63u;
        static_assert(HSZ <= 256, "a header a cb_hdr page");
        hdr[0] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0);
        hdr[1] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + HSZ);
        hdr_sem = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + 2 * HSZ);
        if (own_c) {
            fabric.open_finish();
        }
        const uint64_t peer_ready = safe_get_noc_addr(hub_nx, hub_ny, gsem_ready_addr, 0);
        for (uint32_t q = 0; q < TP; ++q) {
            if (q != my_pos) {
                send(q, 0, peer_ready, 0, true);
            }
        }
        gsem_wait_reset(sem_ptr(TAIL_SEM_PARTS), (TP - 1) * NF);
        noc_semaphore_wait_min(gsem_ready, TP - 1);
        noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_ready_addr), (uint32_t)(0u - (TP - 1)));
        for (uint32_t q = 0; q < TP; ++q) {
            if (q == my_pos) {
                continue;
            }
#ifdef SKX_CH
            constexpr uint32_t XSL = NF * SKX_CH * SKX_NCH;  // a peer's trimmed slice
#else
            constexpr uint32_t XSL = NF * X_TILE;
#endif
            const uint32_t src = send_l1 + (q < my_pos ? q : q - 1) * XSL;
            const uint32_t dst = recv_l1 + (my_pos < q ? my_pos : my_pos - 1) * XSL;  // on chip q
            for (uint32_t off = 0; off < XSL; off += PAYLOAD) {
                send(q, src + off, safe_get_noc_addr(hub_nx, hub_ny, dst + off, 0), XSL - off < PAYLOAD ? XSL - off : PAYLOAD, false);
            }
            send(q, 0, safe_get_noc_addr(hub_nx, hub_ny, gsem_rx_addr, 0), 0, true);
        }
        noc_semaphore_wait_min(gsem_rx, TP - 1);
        *go = gsem_flag_value(gE, 2);
        noc_semaphore_set_multicast(GADDR[TAIL_SEM_GO], get_noc_multicast_addr(gx0, gy0, gx1, gy1, GADDR[TAIL_SEM_GO]), GRID_N - 1);
        noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_rx_addr), (uint32_t)(0u - (TP - 1)));
        if (own_c) {
            fabric.close();
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }
    // EP: the live rows of the column (rows 0 .. L - 1 of each chip's half; the padding rows carry the sentinel)
    auto live_rows = [&](uint32_t l1) -> uint32_t {
        const auto vg = TensorAccessor(indices_args, indices_addr, 2048);
        for (uint32_t p = 0; p < GH * GTPC; ++p) {
            noc_async_read(vg.get_noc_addr(p), l1 + p * 2048, 2048);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* g = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1);
        uint32_t L = 1;
        for (uint32_t h = 0; h < GH; ++h) {
            for (uint32_t t = 0; t < 16; ++t) {
                if (g[h * GTPC * 1024 + ((t & 15) << 4)] < ESENT && t + 1 > L) {
                    L = t + 1;
                }
            }
        }
        return L;
    };
    (void)live_rows;
    if constexpr (EP) {
        if (!is_worker && my_nx == SP_NX && my_ny == SP_NY) {  // the SP hub
            constexpr uint32_t SPA = PEERS + 3 * TP;
            const uint32_t gsp_ready_addr = get_arg_val<uint32_t>(RT0 + SPA);
            const uint32_t gsp_rx_addr = get_arg_val<uint32_t>(RT0 + SPA + 1);
            const uint32_t pchip = get_arg_val<uint32_t>(RT0 + SPA + 2), pmesh = get_arg_val<uint32_t>(RT0 + SPA + 3);
            const bool pfwd = get_arg_val<uint32_t>(RT0 + SPA + 4) != 0;
            DataflowBuffer sps(cb_sps), spr(cb_spr), scratch(cb_scratch), hb(cb_hdr);
            const uint32_t sps_l1 = sps.get_write_ptr(), spr_l1 = spr.get_write_ptr();
            // the send area's address to the workers
            *gsem_ptr(G_SPS_DATA) = sps_l1;  // the data word first, acknowledged, then the flag
            noc_semaphore_set_multicast(G_SPS_DATA, get_noc_multicast_addr(gx0, gy0, gx1, gy1, G_SPS_DATA), GRID_N - 1);
            noc_async_write_barrier();
            volatile tt_l1_ptr uint32_t* s_sps = sem_ptr(SEM_SPS);
            *s_sps = gsem_flag_value(gE, 1);
            noc_semaphore_set_multicast(GADDR[SEM_SPS], get_noc_multicast_addr(gx0, gy0, gx1, gy1, GADDR[SEM_SPS]), GRID_N - 1);
            const uint32_t L = live_rows((scratch.get_write_ptr() + 63) & ~63u);
            const uint32_t total = NT * 2 * L * 32;
            size_t arg_idx = RT0 + SPA + 5;
            FabricConnectionManager fabric_own;  // the segment's once-opened connection to the SP partner (link 0), or this one
            const bool own_c = SK_SEG_OWN_CONN && !(sc != nullptr && sc->sp_open[0]);
            if (own_c) {
                fabric_own = FabricConnectionManager::build_from_args<
                    FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
            }
            FabricConnectionManager& fabric = own_c ? fabric_own : sc->sp[0];
            hb.reserve_back(2);
            volatile PACKET_HEADER_TYPE* hd = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hb.get_write_ptr());
            volatile PACKET_HEADER_TYPE* hs =
                reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hb.get_write_ptr() + ((sizeof(PACKET_HEADER_TYPE) + 63) & ~63u));
            if (own_c) {
                fabric.open_finish();
            }
            auto& conn = pfwd ? fabric.get_forward_connection() : fabric.get_backward_connection();
            fabric_set_unicast_route(hs, pchip, pmesh);
            fabric_set_unicast_route(hd, pchip, pmesh);
            // ready: this chip's receive area is free (its tail is running)
            hs->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(SP_NX, SP_NY, gsp_ready_addr, 0), 1});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address((uint32_t)hs, sizeof(PACKET_HEADER_TYPE));
            volatile tt_l1_ptr uint32_t* gsp_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsp_ready_addr);
            volatile tt_l1_ptr uint32_t* gsp_rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsp_rx_addr);
            gsem_wait_reset(sem_ptr(SEM_SPP), NW);
            noc_semaphore_wait_min(gsp_ready, 1);
            noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsp_ready_addr), (uint32_t)(0u - 1u));
            uint32_t nchunk = 0;
            for (uint32_t off = 0; off < total; off += PAYLOAD) {
                const uint32_t n = (total - off < PAYLOAD) ? total - off : PAYLOAD;
                // the payload and the peer's count in one packet, the count after the write has landed
                hd->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(SP_NX, SP_NY, spr_l1 + off, 0), safe_get_noc_addr(SP_NX, SP_NY, gsp_rx_addr, 0), 1, true},
                    n);
                conn.wait_for_empty_write_slot();
                conn.send_payload_without_header_non_blocking_from_address(sps_l1 + off, n);
                conn.send_payload_flush_blocking_from_address((uint32_t)hd, sizeof(PACKET_HEADER_TYPE));
                ++nchunk;
            }
            noc_semaphore_wait_min(gsp_rx, nchunk);
            noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsp_rx_addr), (uint32_t)(0u - nchunk));
            *gsem_ptr(G_SPR_DATA) = spr_l1;
            noc_semaphore_set_multicast(G_SPR_DATA, get_noc_multicast_addr(gx0, gy0, gx1, gy1, G_SPR_DATA), GRID_N - 1);
            noc_async_write_barrier();
            volatile tt_l1_ptr uint32_t* s_spr = sem_ptr(SEM_SPR);
            *s_spr = gsem_flag_value(gE, 1);
            noc_semaphore_set_multicast(GADDR[SEM_SPR], get_noc_multicast_addr(gx0, gy0, gx1, gy1, GADDR[SEM_SPR]), GRID_N - 1);
            if (own_c) {
                fabric.close();
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            return;
        }
    }
    if (!is_worker) {
        return;
    }

    // a final owner's residual tiles (stream i, column c: page i * NF + c) and the post / comb tiles
    const bool fin_owner = j0 / NF == my_pos;
    constexpr uint32_t PA = PEERS + 3 * TP;  // the post arguments (a worker's; the hub's fabric args here)
    if constexpr (POST) {
        if (fin_owner) {
            const auto resA = TensorAccessor(res_args, get_arg_val<uint32_t>(RT0 + PA), F_TILE);
            const auto postA = TensorAccessor(post_args, get_arg_val<uint32_t>(RT0 + PA + 1), F_TILE);
            const auto combA = TensorAccessor(comb_args, get_arg_val<uint32_t>(RT0 + PA + 2), F_TILE);
            DataflowBuffer res(cb_res), csrc(cb_csrc);
            res.reserve_back(NS * TPC);
            for (uint32_t jj = 0; jj < TPC; ++jj) {
                for (uint32_t i = 0; i < NS; ++i) {
                    noc_async_read(resA.get_noc_addr(i * NF + (j0 + jj) % NF), res.get_write_ptr() + (jj * NS + i) * F_TILE, F_TILE);
                }
            }
            csrc.reserve_back(2);
            noc_async_read(postA.get_noc_addr(0), csrc.get_write_ptr(), F_TILE);
            noc_async_read(combA.get_noc_addr(0), csrc.get_write_ptr() + F_TILE, F_TILE);
        }
    }

    if constexpr (EP) {
        // slot 0: this chip's tokens' half of its partial; slot 1: the SP partner's partial of them; slot 2: shared
        const auto ycol = TensorAccessor(combine_args, combine_addr, X_TILE);
        const auto shared = TensorAccessor(shared_args, shared_addr, X_TILE);
        const uint32_t h = table_addr, hp = 1 - table_addr;  // this chip's SP rank, the partner's
        DataflowBuffer act(cb_act), score(cb_score), scratch(cb_scratch);
        const uint32_t base = (scratch.get_write_ptr() + 63) & ~63u;
        const uint32_t L = live_rows(base);
        const uint32_t seg = L * 32;  // a face's live rows
        const uint32_t tmp = base + GH * GTPC * 2048;  // the partner's rows of this core's tiles, on their way out
        act.reserve_back(3 * TPC);
        score.reserve_back(3);
        const uint64_t zeros = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
        for (uint32_t off = 0; off < 3 * TPC * X_TILE; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, act.get_write_ptr() + off, MEM_ZEROS_SIZE);
        }
        for (uint32_t off = 0; off < 3 * X_TILE; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, score.get_write_ptr() + off, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        for (uint32_t jj = 0; jj < TPC; ++jj) {
            const uint32_t c = j0 + jj;
            noc_async_read(ycol.get_noc_addr(c, h * 1024), act.get_write_ptr() + (jj * 3) * X_TILE, 1024);
            noc_async_read(shared.get_noc_addr(c), act.get_write_ptr() + (jj * 3 + 2) * X_TILE, X_TILE);
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(ycol.get_noc_addr(c, (2 * hp + f) * 512), tmp + (jj * 2 + f) * 512, seg);
            }
        }
        volatile tt_l1_ptr uint16_t* sp16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(score.get_write_ptr());
        for (uint32_t k = 0; k < 3; ++k) {
            for (uint32_t t = 0; t < 32; ++t) {  // 1.0 in column 0 of every row
                sp16[k * 1024 + ((t >> 4) << 9) + ((t & 15) << 4)] = 0x3F80;
            }
        }
        noc_async_read_barrier();
        // the partner's rows to the SP hub's send area, then the count there
        gsem_wait_flag(sem_ptr(SEM_SPS), gsem_flag_value(gE, 1));
        const uint32_t sps = *gsem_ptr(G_SPS_DATA);
        for (uint32_t jj = 0; jj < TPC; ++jj) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_write(tmp + (jj * 2 + f) * 512, get_noc_addr(SP_NX, SP_NY, sps + ((j0 + jj) * 2 + f) * seg), seg);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(SP_NX, SP_NY, GADDR[SEM_SPP]), 1);
        // the partner's partial of this chip's tokens, from the SP hub's receive area
        gsem_wait_flag(sem_ptr(SEM_SPR), gsem_flag_value(gE, 1));
        const uint32_t spr = *gsem_ptr(G_SPR_DATA);
        for (uint32_t jj = 0; jj < TPC; ++jj) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(get_noc_addr(SP_NX, SP_NY, spr + ((j0 + jj) * 2 + f) * seg), act.get_write_ptr() + (jj * 3 + 1) * X_TILE + f * 512, seg);
            }
        }
        noc_async_read_barrier();
        act.push_back(3 * TPC);
        score.push_back(3);
    } else {
    // a worker: the weighted sum's operands (moe_tail_reader.cpp's, with the shared partial as slot K)
    const auto combine = TensorAccessor(combine_args, combine_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    const auto indices = TensorAccessor(indices_args, indices_addr);
    const auto table = TensorAccessor(table_args, table_addr);
    const auto shared = TensorAccessor(shared_args, shared_addr, X_TILE);
    DataflowBuffer act(cb_act), score(cb_score), scratch(cb_scratch);
    constexpr uint32_t STRIDE = 64;
    constexpr uint32_t SEG = TPC * 64;
    constexpr uint32_t TILE_WORDS = 512;
    constexpr uint32_t OFF_SC = 0;
    constexpr uint32_t OFF_IDX = OFF_SC + 32 * STRIDE;
    constexpr uint32_t OFF_TABLE = OFF_IDX + 32 * STRIDE;
    constexpr uint32_t OFF_ROWS = OFF_TABLE + ((TABLE_WORDS * 4 + 63) & ~63u);
    const uint32_t base = (scratch.get_write_ptr() + 63) & ~63u;
    for (uint32_t t = 0; t < T; ++t) {
        noc_async_read(scores.get_noc_addr(t, 0), base + OFF_SC + t * STRIDE, K * 2);
        noc_async_read(indices.get_noc_addr(t, 0), base + OFF_IDX + t * STRIDE, K * 2);
    }
    noc_async_read(table.get_noc_addr(0, 0), base + OFF_TABLE, TABLE_WORDS * 4);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* sc = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + OFF_SC);
    volatile tt_l1_ptr uint16_t* ix = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + OFF_IDX);
    volatile tt_l1_ptr int32_t* in_group = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base + OFF_TABLE);
    uint32_t on[K];
    for (uint32_t k = 0; k < K; ++k) {
        on[k] = 0;
    }
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t e = ix[t * (STRIDE / 2) + k];
            if (e < TABLE_WORDS && in_group[e] >= 0) {
                on[k] |= 1u << t;
                noc_async_read(combine.get_noc_addr(t * K + k, j0 * 64), base + OFF_ROWS + (t * K + k) * SEG, SEG);
            }
        }
    }
    act.reserve_back(K1 * TPC);
    score.reserve_back(K1);
    const uint64_t zeros = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < K1 * TPC * TILE_WORDS * 4; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, act.get_write_ptr() + off, MEM_ZEROS_SIZE);
    }
    for (uint32_t off = 0; off < K1 * TILE_WORDS * 4; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, score.get_write_ptr() + off, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    // the shared partial's tiles (tile row 0, columns j0 ..) over the zeros, as slot K of each column tile
    for (uint32_t jj = 0; jj < TPC; ++jj) {
        noc_async_read(shared.get_noc_addr(j0 + jj), act.get_write_ptr() + (jj * K1 + K) * X_TILE, X_TILE);
    }
    volatile tt_l1_ptr uint16_t* sp16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(score.get_write_ptr());
    volatile tt_l1_ptr uint32_t* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OFF_ROWS);
    volatile tt_l1_ptr uint32_t* ap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(act.get_write_ptr());
    for (uint32_t t = 0; t < 32; ++t) {  // score tile K: 1.0 in column 0 of every row
        sp16[K * 1024 + ((t >> 4) << 9) + ((t & 15) << 4)] = 0x3F80;
    }
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t t = 0; t < T; ++t) {
            if (!(on[k] & (1u << t))) {
                continue;
            }
            sp16[k * 1024 + ((t >> 4) << 9) + ((t & 15) << 4)] = sc[t * (STRIDE / 2) + k];
            volatile tt_l1_ptr uint32_t* s = rows + ((t * K + k) * SEG) / 4;
            for (uint32_t jj = 0; jj < TPC; ++jj) {
                volatile tt_l1_ptr uint32_t* d = ap + (jj * K1 + k) * TILE_WORDS + ((t >> 4) << 8) + ((t & 15) << 3);
                for (uint32_t w = 0; w < 8; ++w) {
                    d[w] = s[jj * 16 + w];
                    d[128 + w] = s[jj * 16 + 8 + w];
                }
            }
        }
    }
    noc_async_read_barrier();
    act.push_back(K1 * TPC);
    score.push_back(K1);
    }  // EP
    DataflowBuffer sum(cb_sum);

    // the coefficient tiles, once a chip. Owner o builds tiles o, o + n_own, .. as mhc_mix_reader.cpp
    // does (tile j * NK + k: term k of output j in every column of its row; faces 0 and 2 by stores, 1 and 3 by
    // local NOC copies), writes them into every owner's cb_coef at the same offset and counts them there
    if constexpr (POST) {
        if (fin_owner) {
            DataflowBuffer res(cb_res), csrc(cb_csrc), cf(cb_coef);
            res.push_back(NS * TPC);  // the reads above are complete (the barrier before the act tiles)
            const uint32_t o = POST_SELF ? 0 : get_arg_val<uint32_t>(RT0 + PA + 3);
            const uint32_t n_own = POST_SELF ? 1 : get_arg_val<uint32_t>(RT0 + PA + 4);
            constexpr uint32_t TILE_U32 = 32 * 32, FACE_U32 = 16 * 16;
            cf.reserve_back(NCOEF);
            const uint32_t cbase = cf.get_write_ptr();
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(csrc.get_write_ptr());
            uint32_t built = 0;
            for (uint32_t t = o; t < NCOEF; t += n_own) {
                const uint32_t j = t / NK, k = t % NK;
                const uint32_t which = k == 0 ? 0 : 1, col = k == 0 ? j : (k - 1) * NJ + j;
                volatile tt_l1_ptr uint32_t* s = src + which * TILE_U32 + (col >> 4) * FACE_U32 + (col & 15u);
                tt_l1_ptr uint32_t* d = reinterpret_cast<tt_l1_ptr uint32_t*>(cbase) + t * TILE_U32;
                for (uint32_t tr = 0; tr < 32; ++tr) {
                    const uint32_t face = (tr >> 4) * 2;
                    const uint32_t off = (tr & 15u) * 16;
                    const uint32_t v = s[face * FACE_U32 + off];
                    tt_l1_ptr uint32_t* d0 = d + face * FACE_U32 + off;
#pragma GCC unroll 16
                    for (uint32_t kk = 0; kk < 16; ++kk) {
                        d0[kk] = v;
                    }
                }
                ++built;
            }
            asm volatile("" ::: "memory");  // the stores complete before the NOC copies read them
            for (uint32_t t = o; t < NCOEF; t += n_own) {
                const uint32_t tile = cbase + t * F_TILE;
                noc_async_write(tile, get_noc_addr(tile + FACE_U32 * 4), FACE_U32 * 4);
                noc_async_write(tile + 2 * FACE_U32 * 4, get_noc_addr(tile + 3 * FACE_U32 * 4), FACE_U32 * 4);
            }
            noc_async_write_barrier();
            for (uint32_t q = 0; q < n_own && !POST_SELF; ++q) {
                if (q == o) {
                    continue;
                }
                const uint32_t qx = get_arg_val<uint32_t>(RT0 + PA + 5 + 2 * q), qy = get_arg_val<uint32_t>(RT0 + PA + 6 + 2 * q);
                for (uint32_t t = o; t < NCOEF; t += n_own) {
                    noc_async_write(cbase + t * F_TILE, get_noc_addr(qx, qy, cbase + t * F_TILE), F_TILE);
                }
            }
            noc_async_write_barrier();
            for (uint32_t q = 0; q < n_own && !POST_SELF; ++q) {
                const uint32_t qx = get_arg_val<uint32_t>(RT0 + PA + 5 + 2 * q), qy = get_arg_val<uint32_t>(RT0 + PA + 6 + 2 * q);
                noc_semaphore_inc(get_noc_addr(qx, qy, GADDR[SEM_COEF]), built);
            }
            if (!POST_SELF) {
                gsem_wait_reset(sem_ptr(SEM_COEF), NCOEF);
            }
            cf.push_back(NCOEF);
        }
    }

    // a final owner: the peers' partials from the hub's receive area once the exchange is done
    if (fin_owner) {
        sum.reserve_back(TP * TPC);  // slots jj * TP + my_pos are written by this core's writer
#ifdef SKX_CH
        for (uint32_t zs = 0; zs < TP * TPC; ++zs) {  // the peers' slots zeroed while the exchange runs (rows not received)
            if (zs % TP != my_pos) {
                volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sum.get_write_ptr() + zs * X_TILE);
                for (uint32_t i = 0; i < X_TILE / 4; ++i) {
                    z[i] = 0;
                }
            }
        }
        asm volatile("" ::: "memory");
#endif
        gsem_wait_flag(go, gsem_flag_value(gE, 2));
        const uint32_t recv = inf[1];
        for (uint32_t jj = 0; jj < TPC; ++jj) {
            const uint32_t fin = (j0 + jj) % NF;
            for (uint32_t q = 0; q < TP; ++q) {
                if (q != my_pos) {
                    const uint32_t idx = q < my_pos ? q : q - 1;
#ifdef SKX_CH
                    for (uint32_t xc = 0; xc < SKX_NCH; ++xc) {
                        noc_async_read(get_noc_addr(hub_nx, hub_ny, recv + (idx * NF + fin) * (SKX_CH * SKX_NCH) + xc * SKX_CH), sum.get_write_ptr() + (jj * TP + q) * X_TILE + xc * SKX_FOFF, SKX_CH);
                    }
#else
                    noc_async_read(get_noc_addr(hub_nx, hub_ny, recv + (idx * NF + fin) * X_TILE), sum.get_write_ptr() + (jj * TP + q) * X_TILE, X_TILE);
#endif
                }
            }
        }
        noc_async_read_barrier();
        gsem_wait_reset(sem_ptr(SEM_OWN), TPC);
        sum.push_back(TP * TPC);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
