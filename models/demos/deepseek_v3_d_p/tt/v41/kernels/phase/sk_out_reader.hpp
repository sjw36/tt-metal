// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_out_reader.cpp's body with its compile-time arguments at
// offset CTO, its program semaphores at the window SEMO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_out_reader.cpp (CTO = 0, SEMO = 0, RT0 = 0). Converted
// mechanically: no other change to the body but the fabric connection index read through an index word.
#pragma once
// SKX_CH / SKX_NCH / SKX_FOFF, when
// defined, trim the reduce-scatter's exchange to part of each bf16 tile: SKX_NCH chunks of SKX_CH bytes at tile
// offsets c * SKX_FOFF (faces 0-1 rows 0-15: one chunk of 1,024; rows 0-3: two of 128 at 0 and 512), packed
// SKX_NCH * SKX_CH bytes a tile in the send and receive areas; the final owners zero the rest of a received slot
// while the exchange runs. Undefined: the code as it was.
// V41_DNW_WOB defined (V41_DNW=out):
// wo_b's blocks of every core with units are read by its writer (NoC 1) into the same ring slots; issue_wob issues none
// and, where the reader waited for trid 2, it waits for the writer's flag (gsem_rx's word on this core; the hub, core
// 0, has no unit), resets it and pushes the blocks. wo_a stays here. The standalone program only (sk_attn.py).
// Reader of the attention's output chain (tt/v41/sk_attn.py SkOut). The class
// docstring has the phases. Semaphores (program, on every core): GO (set by the chip hub, core 0: 2 = wo_b's row
// multicast, 3 = the reduce-scatter's exchange done), XREADY (on a group hub: its row's senders), GGO (set by a
// group hub: 1 = its group's row multicast), QR (on the chip hub: the QDQ'd wo_a tiles in), PARTS (on the chip
// hub: the partials for other chips in its send area). The hub's send and receive areas hold TP - 1 slices of NF
// tiles, a peer's slice at index q < pos ? q : q - 1 (q the peer's position; on the receiver, pos is its own).
//
// compile_time_args = [cb_x, cb_w, cb_xb, cb_sum, cb_scaler, cb_send, cb_recv, cb_hdr, G, KA, NA, KB, NB, NF, BLK,
//                      RING, GRID_N, X_SENDERS, X_TILE, W_TILE, TP, PAYLOAD, WOB_LATE, cb_info, TIMER_ADDR,
//                      PROBE_NX, PROBE_NY, WA_LATE, COL_A, COL_B, LINKS, NB_SEND,
//                      TensorAccessorArgs(o, wo_a, wo_b)...]
// runtime args      = [o, wo_a, wo_b addresses, is_hub, is_ghub, hub_nx, hub_ny, ghub_nx, ghub_ny, gr x0 y0 x1 y1
//                      (the group's rows), x0 y0 x1 y1 (the grid), g, a_col (0xFFFF: none), x_sender, x_first,
//                      x_count, my_pos, gsem_ready, gsem_rx, my_nx, my_ny, fin (0xFFFF: none), (chip, mesh, fwd) * TP,
//                      n_b, j * n_b, fabric connection args (hub only)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "seg_conn.hpp"  // the segment's once-opened connections
#include "sk_gsem.hpp"
#include "sk_mcast.hpp"  // multicasts as linked chains

constexpr uint32_t SEM_GO = 0, SEM_XREADY = 1, SEM_GGO = 2, SEM_QR = 3, SEM_PARTS = 4;
constexpr uint32_t SK_NO_COL = 0xFFFF;

#define SK_HUB (MASK & 1u)       // the roles this kernel's cores take: 0 the chip hub, 1 a wo_a owner,
#define SK_OWNER (MASK & 2u)     // 2 an x sender, 3 a final owner, 4 a core with wo_b units, 5 a group hub; the
#define SK_XS (MASK & 4u)        // paths of the others are compiled out (the core's kernel config ring is 70,656 B
#define SK_FIN (MASK & 8u)       // for every RISC's text and the arguments); the standalone kernel has every bit
#define SK_UNITS (MASK & 16u)
#define SK_GHUB (MASK & 32u)
template <uint32_t CTO, uint32_t SEMO, uint32_t MASK>
inline void phase_sk_out_reader(const uint32_t RT0, SegConns* sc = nullptr) {
    const uint32_t o_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t wa_addr = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t wb_addr = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t is_hub = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t is_ghub = get_arg_val<uint32_t>(RT0 + 4);
    const uint32_t hub_nx = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t hub_ny = get_arg_val<uint32_t>(RT0 + 6);
    const uint32_t ghub_nx = get_arg_val<uint32_t>(RT0 + 7);
    const uint32_t ghub_ny = get_arg_val<uint32_t>(RT0 + 8);
    const uint32_t rx0 = get_arg_val<uint32_t>(RT0 + 9), ry0 = get_arg_val<uint32_t>(RT0 + 10);
    const uint32_t rx1 = get_arg_val<uint32_t>(RT0 + 11), ry1 = get_arg_val<uint32_t>(RT0 + 12);
    const uint32_t gx0 = get_arg_val<uint32_t>(RT0 + 13), gy0 = get_arg_val<uint32_t>(RT0 + 14);
    const uint32_t gx1 = get_arg_val<uint32_t>(RT0 + 15), gy1 = get_arg_val<uint32_t>(RT0 + 16);
    const uint32_t g = get_arg_val<uint32_t>(RT0 + 17);
    const uint32_t a_col = get_arg_val<uint32_t>(RT0 + 18);
    const uint32_t x_sender = get_arg_val<uint32_t>(RT0 + 19);
    const uint32_t x_first = get_arg_val<uint32_t>(RT0 + 20);
    const uint32_t x_count = get_arg_val<uint32_t>(RT0 + 21);
    const uint32_t my_pos = get_arg_val<uint32_t>(RT0 + 22);
    const uint32_t gsem_ready_addr = get_arg_val<uint32_t>(RT0 + 23);
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(RT0 + 24);
    const uint32_t my_nx = get_arg_val<uint32_t>(RT0 + 25);
    const uint32_t my_ny = get_arg_val<uint32_t>(RT0 + 26);
    const uint32_t fin = get_arg_val<uint32_t>(RT0 + 27);
    constexpr uint32_t PEERS = 28;

    constexpr uint32_t cb_x = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_xb = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_send = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t G = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t KA = get_compile_time_arg_val(CTO + 9);
    constexpr uint32_t NA = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t KB = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t NB = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t NF = get_compile_time_arg_val(CTO + 13);
    constexpr uint32_t BLK = get_compile_time_arg_val(CTO + 14);
    constexpr uint32_t RING = get_compile_time_arg_val(CTO + 15);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(CTO + 16);
    constexpr uint32_t X_SENDERS = get_compile_time_arg_val(CTO + 17);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(CTO + 18);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(CTO + 19);
    constexpr uint32_t TP = get_compile_time_arg_val(CTO + 20);
    constexpr uint32_t PAYLOAD = get_compile_time_arg_val(CTO + 21);
    constexpr uint32_t WOB_LATE = get_compile_time_arg_val(CTO + 22);
    constexpr uint32_t cb_info = get_compile_time_arg_val(CTO + 23);
    // 0: none; else a DRAM page (bank 0): the hub's timestamps at bytes 16.., the probe core's at 80..
    constexpr uint32_t TIMER_ADDR = get_compile_time_arg_val(CTO + 24);
    constexpr uint32_t PROBE_NX = get_compile_time_arg_val(CTO + 25), PROBE_NY = get_compile_time_arg_val(CTO + 26);
    // 1: wo_a's reads issued once the group's row is in (the row's reads not queued behind 8.9 MB of weights)
    constexpr uint32_t WA_LATE = get_compile_time_arg_val(CTO + 27);
    // 1: the weight is column-sharded (decode_dense.column_memory_config): a block of a column's K tiles is one
    // contiguous request
    constexpr uint32_t COL_A = get_compile_time_arg_val(CTO + 28), COL_B = get_compile_time_arg_val(CTO + 29);
    // fabric links the exchange uses (1 or 2): with 2 the hub holds a second connection a direction and sends
    // every other packet of a slice over it, each link's packets followed by its own counter increment
    constexpr uint32_t LINKS = get_compile_time_arg_val(CTO + 30);
    // 1: the exchange's data packets sent non-blocking, each from its own header buffer (no NoC write barrier a
    // packet); the counter increment after a peer's packets stays blocking, so it follows them
    constexpr uint32_t NB_SEND = get_compile_time_arg_val(CTO + 31);
    constexpr uint32_t PKTS = NF * X_TILE / PAYLOAD;  // data packets a peer
    constexpr auto o_args = TensorAccessorArgs<CTO + 32>();
    constexpr auto wa_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto wb_args = TensorAccessorArgs<wa_args.next_compile_time_args_offset()>();
    // V41_SK_MHC=...,post: hc_post as the final owners' epilogue
    constexpr uint32_t PO = wb_args.next_compile_time_args_offset();
    constexpr uint32_t POST = get_compile_time_arg_val(PO);
    constexpr uint32_t cb_res = get_compile_time_arg_val(PO + 1);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(PO + 2);
    constexpr uint32_t cb_csrc = get_compile_time_arg_val(PO + 3);
    constexpr uint32_t F_TILE = get_compile_time_arg_val(PO + 4);
    constexpr auto res_args = TensorAccessorArgs<PO + 5>();
    constexpr auto post_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    // the hub's receive area in DRAM (RECV_DRAM): a per-chip buffer of TP - 1 pages, one a peer's slice of NF
    // tiles, at the same address on every chip (a mesh tensor), written by the peers' hubs through the fabric and read by
    // the final owners; cb_recv is then no CB of this program. The completion increment stays ordered after the data:
    // the receiving router flushes its writes before the increment (NocUnicastAtomicIncCommandHeader's flush, true by
    // default; tt_metal/fabric/hw/inc/edm_fabric/fabric_edm_packet_transmission.hpp, the NOC_UNICAST_ATOMIC_INC case).
    constexpr uint32_t RD = comb_args.next_compile_time_args_offset();
    constexpr uint32_t RECV_DRAM = get_compile_time_arg_val(RD);
    constexpr uint32_t RECV_ADDR = get_compile_time_arg_val(RD + 1);
    constexpr auto recv_args = TensorAccessorArgs<RD + 2>();
    // the five semaphores are global semaphores (sk_gsem.hpp), GADDR[id] their addresses, then this reader's
    // epoch word; GO and GGO flags (epoch-stamped), XREADY and QR counters their waiter resets, PARTS a counter its
    // waiters decrement by what they waited for (a hub may be a final owner too)
    constexpr uint32_t GSO = recv_args.next_compile_time_args_offset();
    constexpr uint32_t GADDR[5] = {get_compile_time_arg_val(GSO + 0), get_compile_time_arg_val(GSO + 1), get_compile_time_arg_val(GSO + 2),
                                   get_compile_time_arg_val(GSO + 3), get_compile_time_arg_val(GSO + 4)};
    constexpr uint32_t G_EPOCH = get_compile_time_arg_val(GSO + 5);
    const uint32_t gE = gsem_epoch(G_EPOCH);
    // the weights resident (WRES): the previous program's wpf phase (kernels/phase/sk_wpf_reader.hpp) read this
    // core's weight blocks into this cb_w's place and wrote that address into the tag (a global semaphore, G_TAG); when
    // the tag equals this call's cb_w write pointer no weight read is issued, else the reads as before; zeroed either way
    constexpr uint32_t WRES = get_compile_time_arg_val(GSO + 6), G_TAG = get_compile_time_arg_val(GSO + 7);
    constexpr uint32_t NBA = KA / BLK, NBB = KB / BLK;
    constexpr uint32_t GROUP_N = GRID_N / G;
    static_assert(KA % BLK == 0 && KB % BLK == 0, "the blocks must tile K");
    static_assert((NF * X_TILE) % PAYLOAD == 0, "a peer's slice must be whole packets");
    constexpr uint32_t NB_ARG = PEERS + 3 * TP;
    const uint32_t n_b = get_arg_val<uint32_t>(RT0 + NB_ARG);

    const auto o = TensorAccessor(o_args, o_addr, X_TILE);
    const auto wa = TensorAccessor(wa_args, wa_addr, W_TILE);
    const auto wb = TensorAccessor(wb_args, wb_addr, W_TILE);
    const auto recvA = TensorAccessor(recv_args, RECV_ADDR, NF * X_TILE);  // a page a peer's slice
    DataflowBuffer xbuf(cb_x), wbuf(cb_w), xbb(cb_xb), sum(cb_sum), scal(cb_scaler);
    volatile tt_l1_ptr uint32_t* go = gsem_ptr(GADDR[SEM_GO]);
    volatile tt_l1_ptr uint32_t* ggo = gsem_ptr(GADDR[SEM_GGO]);
    auto sem_ptr = [&](uint32_t id) { return gsem_ptr(GADDR[id]); };
    const bool probe = my_nx == PROBE_NX && my_ny == PROBE_NY;
    const bool timed = TIMER_ADDR != 0 && (is_hub || probe);
    uint32_t ts[12] = {0};
    uint32_t nts = 0;
    auto stamp = [&]() {
        if constexpr (TIMER_ADDR != 0) {
            if (timed && nts < 12) {
                ts[nts++] = get_timestamp_32b();
            }
        }
    };
    stamp();  // start

    // the row's stripe first
    xbuf.reserve_back(KA);
    const uint32_t x_l1 = xbuf.get_write_ptr();
    if (SK_XS && x_sender) {
        noc_async_read_set_trid(4);
        for (uint32_t t = x_first; t < x_first + x_count; ++t) {
            noc_async_read(o.get_noc_addr(g * KA + t), x_l1 + t * X_TILE, X_TILE);
        }
    }
    // the weights. wo_a's column (owners): at once, or after the group's row (WA_LATE). wo_b's columns: at once
    // (WOB_LATE = 0), after the group's row (1), or balanced (2: the cores with no wo_a column at once, the owners
    // once their column is in). Ring slots are fixed: wo_a's blocks first, then wo_b's, whatever the issue order.
    wbuf.reserve_back(RING * BLK);
    const uint32_t w_l1 = wbuf.get_write_ptr();
    bool w_res = false;
    if constexpr (WRES != 0) {
        volatile tt_l1_ptr uint32_t* tag = gsem_ptr(G_TAG);
        invalidate_l1_cache();
        w_res = *tag == w_l1;
        *tag = 0;
    }
    auto issue_wa = [&]() {
        if (w_res) {
            return;  // resident
        }
        noc_async_read_set_trid(1);
        for (uint32_t b = 0; b < NBA; ++b) {
            if constexpr (COL_A) {
                noc_async_read(wa.get_noc_addr((g * KA + b * BLK) * NA + a_col), w_l1 + b * BLK * W_TILE, BLK * W_TILE);
            } else {
                for (uint32_t t = 0; t < BLK; ++t) {
                    noc_async_read(wa.get_noc_addr((g * KA + b * BLK + t) * NA + a_col), w_l1 + (b * BLK + t) * W_TILE, W_TILE);
                }
            }
        }
    };
#ifdef V41_DNW_WOB
    const bool dnw_mine = n_b > 0;  // the writer reads this core's wo_b
#else
    constexpr bool dnw_mine = false;
#endif
    auto issue_wob = [&]() {
        if (w_res || dnw_mine) {
            return;  // resident; the writer's
        }
        noc_async_read_set_trid(2);
        uint32_t slot = a_col != SK_NO_COL ? NBA : 0;
        for (uint32_t u = 0; u < n_b; ++u) {
            const uint32_t j = get_arg_val<uint32_t>(RT0 + NB_ARG + 1 + u);
            for (uint32_t b = 0; b < NBB; ++b, ++slot) {
                if constexpr (COL_B) {
                    noc_async_read(wb.get_noc_addr(b * BLK * NB + j), w_l1 + slot * BLK * W_TILE, BLK * W_TILE);
                } else {
                    for (uint32_t t = 0; t < BLK; ++t) {
                        noc_async_read(wb.get_noc_addr((b * BLK + t) * NB + j), w_l1 + (slot * BLK + t) * W_TILE, W_TILE);
                    }
                }
            }
        }
    };
    if constexpr (WA_LATE == 0) {
        if (a_col != SK_NO_COL) {
            issue_wa();
        }
    }
    if constexpr (WOB_LATE == 0) {
        issue_wob();
    }
    if constexpr (WOB_LATE == 2) {
        if (a_col == SK_NO_COL) {
            issue_wob();
        }
    }
    {  // the QDQ reduce scaler (1.0 in each face's first row)
        scal.reserve_back(1);
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scal.get_write_ptr());
        for (uint32_t w = 0; w < X_TILE / 4; ++w) {
            s[w] = (w % 128) < 8 ? 0x3F803F80u : 0u;
        }
        if (SK_OWNER && a_col != SK_NO_COL) {  // pushed where the compute pops it
            scal.push_back(1);
        }
    }

    // phase 1: the group's row, gathered by the group hub and multicast in the group's rows
    if (SK_XS && x_sender) {
        noc_async_read_barrier_with_trid(4);
        noc_async_write(x_l1 + x_first * X_TILE, get_noc_addr(ghub_nx, ghub_ny, x_l1 + x_first * X_TILE), x_count * X_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(ghub_nx, ghub_ny, GADDR[SEM_XREADY]), 1);
    }
    if (SK_GHUB && is_ghub) {
        gsem_wait_reset(sem_ptr(SEM_XREADY), X_SENDERS);
        sk_mcast_last(x_l1, get_noc_multicast_addr(rx0, ry0, rx1, ry1, x_l1), KA * X_TILE, GROUP_N - 1);
        noc_async_write_barrier();
        *ggo = gsem_flag_value(gE, 1);
        noc_semaphore_set_multicast(GADDR[SEM_GGO], get_noc_multicast_addr(rx0, ry0, rx1, ry1, GADDR[SEM_GGO]), GROUP_N - 1);
    }
    gsem_wait_flag(ggo, gsem_flag_value(gE, 1));
    stamp();  // the group's row in
    if (SK_OWNER && a_col != SK_NO_COL) {  // pushed where the compute pops it
        xbuf.push_back(KA);
    }
    if constexpr (WA_LATE == 1) {
        if (a_col != SK_NO_COL) {
            issue_wa();
        }
    }
    if constexpr (WOB_LATE == 1) {
        issue_wob();
    }
    if constexpr (WOB_LATE == 3) {
        if (a_col == SK_NO_COL) {
            issue_wob();
        }
    }
    if (SK_OWNER && a_col != SK_NO_COL) {
        noc_async_read_barrier_with_trid(1);
        wbuf.push_back(NBA * BLK);
        if constexpr (WOB_LATE == 2 || WOB_LATE == 3) {
            issue_wob();
        }
    }
    stamp();  // wo_a's column in (owners)

    // the hub: fabric opened, "ready" sent
    FabricConnectionManager fabric, fabric2;
    FabricConnectionManager* fp[2] = {&fabric, &fabric2};  // the segment's once-opened connections, or these
    bool own_c = SK_SEG_OWN_CONN;
    volatile PACKET_HEADER_TYPE* hdr[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};  // [link][fwd ? 0 : 1]
    volatile PACKET_HEADER_TYPE* hdr_sem[2] = {nullptr, nullptr};
    volatile tt_l1_ptr uint32_t* gsem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_ready_addr);
    volatile tt_l1_ptr uint32_t* gsem_rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
    uint32_t h_data = 0;  // the hub's data header buffers (NB_SEND), one a packet
    auto send = [&](uint32_t q, uint32_t src, uint64_t dst_noc, uint32_t size, bool sem, uint32_t link = 0,
                    volatile PACKET_HEADER_TYPE* hslot = nullptr) {
        const uint32_t chip = get_arg_val<uint32_t>(RT0 + PEERS + 3 * q), mesh = get_arg_val<uint32_t>(RT0 + PEERS + 3 * q + 1);
        const bool fwd = get_arg_val<uint32_t>(RT0 + PEERS + 3 * q + 2) != 0;
        auto& mgr = *fp[link];
        auto& conn = fwd ? mgr.get_forward_connection() : mgr.get_backward_connection();
        volatile PACKET_HEADER_TYPE* h = sem ? hdr_sem[link] : hdr[link][fwd ? 0 : 1];
        fabric_set_unicast_route(h, chip, mesh);
        if (sem) {
            h->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{dst_noc, 1});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        } else if (NB_SEND && hslot != nullptr) {
            fabric_set_unicast_route(hslot, chip, mesh);
            hslot->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, size);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src, size);
            conn.send_payload_flush_non_blocking_from_address((uint32_t)hslot, sizeof(PACKET_HEADER_TYPE));
        } else {
            h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, size);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src, size);
            conn.send_payload_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        }
    };
    uint32_t send_l1 = 0, recv_l1 = 0;
    if (SK_HUB && is_hub) {
        DataflowBuffer sb(cb_send);
        send_l1 = sb.get_write_ptr();
        if constexpr (RECV_DRAM) {
            recv_l1 = RECV_ADDR;  // the DRAM buffer's address (carried in cb_info; the owners read through recvA)
        } else {
            DataflowBuffer rb(cb_recv);
            recv_l1 = rb.get_write_ptr();
        }
        if (sc != nullptr && sc->open[0]) {  // the segment opened this core's connections at the program's start
            fp[0] = &sc->m[0];
            if constexpr (LINKS == 2) {
                fp[1] = &sc->m[1];
            }
            own_c = false;
        } else if (SK_SEG_OWN_CONN) {
            size_t arg_idx = get_arg_val<uint32_t>(RT0 + NB_ARG + 1 + n_b);  // the index word (the words may sit at the list's end)
            fabric = FabricConnectionManager::build_from_args<
                FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
            if constexpr (LINKS == 2) {
                fabric2 = FabricConnectionManager::build_from_args<
                    FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
            }
        }
        DataflowBuffer hb(cb_hdr);
        hb.reserve_back(6 + (TP - 1) * PKTS);
        const uint32_t h0 = hb.get_write_ptr();
        // the headers are scratch (reserved, written, never waited for): not pushed, so the phase leaves cb_hdr empty
        constexpr uint32_t HSZ = (sizeof(PACKET_HEADER_TYPE) + 63) & ~63u;
        static_assert(HSZ <= 256, "a header a cb_hdr page");
        h_data = h0 + 6 * 256;
        for (uint32_t l = 0; l < 2; ++l) {
            hdr[l][0] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + (3 * l) * HSZ);
            hdr[l][1] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + (3 * l + 1) * HSZ);
            hdr_sem[l] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + (3 * l + 2) * HSZ);
        }
        if (own_c) {
            fabric.open_finish();
            if constexpr (LINKS == 2) {
                fabric2.open_finish();
            }
        }
        const uint64_t peer_ready = safe_get_noc_addr(hub_nx, hub_ny, gsem_ready_addr, 0);
        for (uint32_t q = 0; q < TP; ++q) {
            if (q != my_pos) {
                send(q, 0, peer_ready, 0, true);
            }
        }
    }
    stamp();  // the hub's fabric open and ready sent

    // phase 2: wo_b's row (the QDQ'd wo_a tiles, written into the hub's cb_xb by the owners)
    xbb.reserve_back(KB);
    DataflowBuffer info(cb_info);
    volatile tt_l1_ptr uint32_t* inf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());
    if (SK_HUB && is_hub) {
        inf[0] = send_l1;  // the hub's send and receive areas, multicast with the row
        inf[1] = recv_l1;
        gsem_wait_reset(sem_ptr(SEM_QR), G * NA);
        stamp();  // hub: the QDQ'd wo_a tiles in
        sk_mcast_linked(info.get_write_ptr(), get_noc_multicast_addr(gx0, gy0, gx1, gy1, info.get_write_ptr()), 64, GRID_N - 1);
        sk_mcast_last(xbb.get_write_ptr(), get_noc_multicast_addr(gx0, gy0, gx1, gy1, xbb.get_write_ptr()), KB * X_TILE, GRID_N - 1);
        noc_async_write_barrier();
        *go = gsem_flag_value(gE, 2);
        noc_semaphore_set_multicast(GADDR[SEM_GO], get_noc_multicast_addr(gx0, gy0, gx1, gy1, GADDR[SEM_GO]), GRID_N - 1);
    }
    gsem_wait_flag(go, gsem_flag_value(gE, 2));
    stamp();  // wo_b's row in
    if (SK_UNITS && n_b) {  // pushed where the compute pops it
        xbb.push_back(KB);
    }
    if (dnw_mine) {  // the writer's flag, then this core's own word again
        volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
        noc_semaphore_wait_min(flag, 1);
        *flag = 0;
    } else {
        noc_async_read_barrier_with_trid(2);
    }
    stamp();  // wo_b's blocks in
    if (SK_UNITS && n_b) {
        wbuf.push_back(n_b * NBB * BLK);
    }

    // phase 3: the reduce-scatter's exchange (the hub), then the final owners pull the peers' partials
    if (SK_HUB && is_hub) {
        gsem_wait_dec(GADDR[SEM_PARTS], (TP - 1) * NF);
        stamp();  // hub: the partials for the peers in
        noc_semaphore_wait_min(gsem_ready, TP - 1);
        stamp();  // hub: the peers ready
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
            const uint32_t slot = my_pos < q ? my_pos : my_pos - 1;  // this chip's slice in chip q's receive area
            const uint32_t dst = recv_l1 + slot * XSL;  // on chip q (its hub's L1, or unused: RECV_DRAM)
            const uint32_t qi = q < my_pos ? q : q - 1;
            for (uint32_t off = 0, k = 0; off < XSL; off += PAYLOAD, ++k) {
                volatile PACKET_HEADER_TYPE* hs = nullptr;
                if constexpr (NB_SEND) {
                    hs = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h_data + (qi * PKTS + k) * 256);
                }
                // the DRAM buffer's bank mapping is the same on every chip (one mesh tensor), so the local
                // accessor's address for (slot, off) is chip q's
                const uint64_t dst_noc = RECV_DRAM ? recvA.get_noc_addr(slot, off) : safe_get_noc_addr(hub_nx, hub_ny, dst + off, 0);
                send(q, src + off, dst_noc, XSL - off < PAYLOAD ? XSL - off : PAYLOAD, false, LINKS == 2 ? (k & 1) : 0, hs);
            }
            for (uint32_t l = 0; l < LINKS; ++l) {
                send(q, 0, safe_get_noc_addr(hub_nx, hub_ny, gsem_rx_addr, 0), 0, true, l);
            }
        }
        noc_semaphore_wait_min(gsem_rx, LINKS * (TP - 1));
        stamp();  // hub: the exchange done
        *go = gsem_flag_value(gE, 3);
        noc_semaphore_set_multicast(GADDR[SEM_GO], get_noc_multicast_addr(gx0, gy0, gx1, gy1, GADDR[SEM_GO]), GRID_N - 1);
    }
    if (SK_FIN && fin != SK_NO_COL) {
        if constexpr (POST) {
            // the residual's four tiles of column fin, post and comb; the 20 coefficient tiles built
            // here as mhc_mix_reader.cpp builds them (tile j * 5 + k: term k of output j, h first), while the
            // hub's exchange runs
            const uint32_t PA = NB_ARG + 1 + n_b;
            const auto resA = TensorAccessor(res_args, get_arg_val<uint32_t>(RT0 + PA), F_TILE);
            const auto postA = TensorAccessor(post_args, get_arg_val<uint32_t>(RT0 + PA + 1), F_TILE);
            const auto combA = TensorAccessor(comb_args, get_arg_val<uint32_t>(RT0 + PA + 2), F_TILE);
            DataflowBuffer res(cb_res), csrc(cb_csrc), cf(cb_coef);
            res.reserve_back(4);
            for (uint32_t i = 0; i < 4; ++i) {
                noc_async_read(resA.get_noc_addr(i * NF + fin), res.get_write_ptr() + i * F_TILE, F_TILE);
            }
            csrc.reserve_back(2);
            noc_async_read(postA.get_noc_addr(0), csrc.get_write_ptr(), F_TILE);
            noc_async_read(combA.get_noc_addr(0), csrc.get_write_ptr() + F_TILE, F_TILE);
            noc_async_read_barrier();
            res.push_back(4);
            constexpr uint32_t TILE_U32 = 32 * 32, FACE_U32 = 16 * 16, NJ = 4, NK = 5;
            cf.reserve_back(NJ * NK);
            const uint32_t cbase = cf.get_write_ptr();
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(csrc.get_write_ptr());
            for (uint32_t t = 0; t < NJ * NK; ++t) {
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
            }
            asm volatile("" ::: "memory");
            for (uint32_t t = 0; t < NJ * NK; ++t) {
                const uint32_t tile = cbase + t * F_TILE;
                noc_async_write(tile, get_noc_addr(tile + FACE_U32 * 4), FACE_U32 * 4);
                noc_async_write(tile + 2 * FACE_U32 * 4, get_noc_addr(tile + 3 * FACE_U32 * 4), FACE_U32 * 4);
            }
            noc_async_write_barrier();
            cf.push_back(NJ * NK);
        }
        sum.reserve_back(TP);  // slot my_pos is written by this core's writer (its own partial)
#ifdef SKX_CH
        for (uint32_t q = 0; q < TP; ++q) {  // the peers' slots zeroed while the exchange runs (rows not received)
            if (q != my_pos) {
                volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sum.get_write_ptr() + q * X_TILE);
                for (uint32_t i = 0; i < X_TILE / 4; ++i) {
                    z[i] = 0;
                }
            }
        }
        asm volatile("" ::: "memory");
#endif
        gsem_wait_flag(go, gsem_flag_value(gE, 3));
        const uint32_t recv = inf[1];  // the chip hub's receive area (cb_info, multicast at GO = 2)
        noc_async_read_set_trid(5);
        for (uint32_t q = 0; q < TP; ++q) {
            if (q != my_pos) {
                const uint32_t idx = q < my_pos ? q : q - 1;
#ifdef SKX_CH
                constexpr uint32_t XTB = SKX_CH * SKX_NCH;
                for (uint32_t xc = 0; xc < SKX_NCH; ++xc) {
                    const uint64_t src_noc = RECV_DRAM ? recvA.get_noc_addr(idx, fin * XTB + xc * SKX_CH) : get_noc_addr(hub_nx, hub_ny, recv + (idx * NF + fin) * XTB + xc * SKX_CH);
                    noc_async_read(src_noc, sum.get_write_ptr() + q * X_TILE + xc * SKX_FOFF, SKX_CH);
                }
#else
                const uint64_t src_noc = RECV_DRAM ? recvA.get_noc_addr(idx, fin * X_TILE) : get_noc_addr(hub_nx, hub_ny, recv + (idx * NF + fin) * X_TILE);
                noc_async_read(src_noc, sum.get_write_ptr() + q * X_TILE, X_TILE);
#endif
            }
        }
        noc_async_read_barrier_with_trid(5);
        gsem_wait_dec(GADDR[SEM_PARTS], 1);  // this core's own partial is in slot my_pos (its writer's)
        sum.push_back(TP);
    }
    stamp();  // the final owner's partials in
    if constexpr (TIMER_ADDR != 0) {
        if (timed) {
            DataflowBuffer tinfo(cb_info);
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tinfo.get_write_ptr());
            for (uint32_t i = 0; i < 12; ++i) {
                t[4 + i] = ts[i];
            }
            noc_async_write(tinfo.get_write_ptr(), get_noc_addr_from_bank_id<true>(0, TIMER_ADDR + (is_hub ? 0 : 64)), 64);
            noc_async_write_barrier();
        }
    }

    if (SK_HUB && is_hub) {
        noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_rx_addr), (uint32_t)(0u - LINKS * (TP - 1)));
        if (own_c) {
            fabric.close();
            if constexpr (LINKS == 2) {
                fabric2.close();
            }
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
