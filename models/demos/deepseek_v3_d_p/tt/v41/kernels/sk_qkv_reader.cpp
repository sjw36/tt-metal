// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the q / kv projection chain (tt/v41/sk_attn.py SkQKV). The module
// docstring has the phases. This kernel moves data and runs the hub (logical core 0):
//
//   every core: issues ALL its weight blocks at the start (the projection column's on trid 1, wq_b's on trid 2, into
//               a ring as large as the blocks), fills the ones tile and the QDQ scaler tile;
//   x senders:  read a stripe of the row into the hub's x buffer, increment the hub's XREADY;
//   hub:        zeroes the statistics tiles, writes its receive buffer's address into cb_info, opens the fabric and
//               sends "ready"; at XREADY = X_SENDERS multicasts the row and cb_info, GO = 1; at PARTS = NP (this
//               chip's partials in recv[pos]) GO = 2, sends recv[pos] to the TP group's other hubs (line multicast a
//               direction, then a semaphore increment the same way), waits for theirs, GO = 3; at STATS = NP hands
//               the statistics to its compute; multicasts the compute's two r tiles into every core's cb_r, GO = 4;
//               at QR = NA multicasts wq_b's row (cb_xb, written by the owners), GO = 5; with TIMER_ADDR, writes
//               its phase timestamps (get_timestamp_32b at the start and after each step) to that DRAM page;
//   WQB_LATE:   when every core issues its wq_b reads: 0 at the start, 1 at GO >= 2 (after the chip's projection
//               products), 2 at GO >= 3 (after the exchange, which is NoC-bound under the reads);
//   owner p:    after GO >= 1 pushes the row, its weight blocks and its gamma tile; after GO >= 3 pulls recv[q][p]
//               for q = 0 .. TP - 1 into cb_sum; after GO >= 4 pushes cb_r; then, like every core, after GO >= 5
//               pushes cb_xb and its wq_b blocks.
//
// compile_time_args = [cb_x, cb_w, cb_xb, cb_sum, cb_ones, cb_r, cb_g, cb_scaler, cb_a, cb_info, cb_recv, cb_hdr,
//                      cb_rout, KT, KB, NA, NK, NQ, BLK, RING, GRID_N, X_SENDERS, X_TILE, W_TILE, TP, NP, PAYLOAD,
//                      WQB_LATE, TIMER_ADDR, TensorAccessorArgs(x, wa, wk, wb, gq, gk)..., KVW, cb_cos, cb_sin,
//                      cb_trans, TensorAccessorArgs(cos, sin, trans)...]
// V41_DNW_WQB defined (V41_DNW=qkv: 1, qkv.n: 2):
// this core's wq_b blocks are read by its writer (NoC 1) into the same ring slots (every core with
// units, or under 2 those with no projection column); the reader issues none of them and, at GO >= 5, waits for the
// writer's flag (gsem_rx's word on this core, never the hub's) in place of its trid 2, resets it and pushes the blocks.
// KVW (V41_SK_ATTN=...,kvw): the kv owners of the last two columns (the
// RoPE dims) read their cos / sin tile and the rotation tile; their addresses follow the units.
// runtime args      = [x, wa, wk, wb, gq, gk addresses, is_hub, hub_nx, hub_ny, gx0, gy0, gx1, gy1, x_sender, x_first,
//                      x_count, p (0xFFFF: none), my_pos, gsem_ready, gsem_rx, my_nx, my_ny, (has, chip, mesh, e, w,
//                      n, s) forward and backward, n_q, j * n_q, fabric connection args (hub only)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "phase/sk_mcast.hpp"  // multicasts as linked chains
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t SEM_GO = 0, SEM_XREADY = 1, SEM_PARTS = 2, SEM_STATS = 3, SEM_QR = 4;
constexpr uint32_t SK_NO_COL = 0xFFFF;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t wa_addr = get_arg_val<uint32_t>(1);
    const uint32_t wk_addr = get_arg_val<uint32_t>(2);
    const uint32_t wb_addr = get_arg_val<uint32_t>(3);
    const uint32_t gq_addr = get_arg_val<uint32_t>(4);
    const uint32_t gk_addr = get_arg_val<uint32_t>(5);
    const uint32_t is_hub = get_arg_val<uint32_t>(6);
    const uint32_t hub_nx = get_arg_val<uint32_t>(7);
    const uint32_t hub_ny = get_arg_val<uint32_t>(8);
    const uint32_t gx0 = get_arg_val<uint32_t>(9);
    const uint32_t gy0 = get_arg_val<uint32_t>(10);
    const uint32_t gx1 = get_arg_val<uint32_t>(11);
    const uint32_t gy1 = get_arg_val<uint32_t>(12);
    const uint32_t x_sender = get_arg_val<uint32_t>(13);
    const uint32_t x_first = get_arg_val<uint32_t>(14);
    const uint32_t x_count = get_arg_val<uint32_t>(15);
    const uint32_t p = get_arg_val<uint32_t>(16);
    const uint32_t my_pos = get_arg_val<uint32_t>(17);
    const uint32_t gsem_ready_addr = get_arg_val<uint32_t>(18);
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(19);
    const uint32_t my_nx = get_arg_val<uint32_t>(20);
    const uint32_t my_ny = get_arg_val<uint32_t>(21);
    constexpr uint32_t PEERS = 22;
    constexpr uint32_t NQ_ARG = PEERS + 14;
    const uint32_t n_q = get_arg_val<uint32_t>(NQ_ARG);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_xb = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(3);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(4);
    constexpr uint32_t cb_r = get_compile_time_arg_val(5);
    constexpr uint32_t cb_g = get_compile_time_arg_val(6);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(7);
    constexpr uint32_t cb_a = get_compile_time_arg_val(8);
    constexpr uint32_t cb_info = get_compile_time_arg_val(9);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(10);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(11);
    constexpr uint32_t cb_rout = get_compile_time_arg_val(12);
    constexpr uint32_t KT = get_compile_time_arg_val(13);
    constexpr uint32_t KB = get_compile_time_arg_val(14);
    constexpr uint32_t NA = get_compile_time_arg_val(15);
    constexpr uint32_t NK = get_compile_time_arg_val(16);
    constexpr uint32_t NQ = get_compile_time_arg_val(17);
    constexpr uint32_t BLK = get_compile_time_arg_val(18);
    constexpr uint32_t RING = get_compile_time_arg_val(19);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(20);
    constexpr uint32_t X_SENDERS = get_compile_time_arg_val(21);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(22);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(23);
    constexpr uint32_t TP = get_compile_time_arg_val(24);
    constexpr uint32_t NP = get_compile_time_arg_val(25);
    constexpr uint32_t PAYLOAD = get_compile_time_arg_val(26);
    constexpr uint32_t WQB_LATE = get_compile_time_arg_val(27);  // wq_b's reads issued at: 0 the start, 1 GO >= 2, 2 GO >= 3
    constexpr uint32_t TIMER_ADDR = get_compile_time_arg_val(28);  // 0: none; else a DRAM page (bank 0) for the hub's timestamps
    constexpr auto x_args = TensorAccessorArgs<29>();
    constexpr auto wa_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wk_args = TensorAccessorArgs<wa_args.next_compile_time_args_offset()>();
    constexpr auto wb_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<wb_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();
    constexpr uint32_t KVW = get_compile_time_arg_val(gk_args.next_compile_time_args_offset());
    constexpr uint32_t cb_cos = get_compile_time_arg_val(gk_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(gk_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(gk_args.next_compile_time_args_offset() + 3);
    constexpr auto cos_args = TensorAccessorArgs<gk_args.next_compile_time_args_offset() + 4>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tr_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr uint32_t NBK = KT / BLK, NBB = KB / BLK;
    constexpr uint32_t F_TILE = 4096;
    static_assert(KT % BLK == 0 && KB % BLK == 0, "the blocks must tile K");
    static_assert((NP * X_TILE) % PAYLOAD == 0, "the chip's partials must be whole packets");
    static_assert(NA + NK == NP, "the projection columns");

    const bool owner = p != SK_NO_COL;
#ifdef V41_DNW_WQB
    const bool dnw_mine = n_q > 0 && (V41_DNW_WQB == 1 || !owner);  // the writer reads this core's wq_b
#else
    constexpr bool dnw_mine = false;
#endif
    uint32_t ts[12] = {0};
    uint32_t nts = 0;
    auto stamp = [&]() {
        if constexpr (TIMER_ADDR != 0) {
            if (is_hub && nts < 12) {
                ts[nts++] = get_timestamp_32b();
            }
        }
    };
    stamp();  // 0: start
    const auto x = TensorAccessor(x_args, x_addr, X_TILE);
    const auto wa = TensorAccessor(wa_args, wa_addr, W_TILE);
    const auto wk = TensorAccessor(wk_args, wk_addr, W_TILE);
    const auto wb = TensorAccessor(wb_args, wb_addr, W_TILE);
    const auto gq = TensorAccessor(gq_args, gq_addr, X_TILE);
    const auto gk = TensorAccessor(gk_args, gk_addr, X_TILE);
    DataflowBuffer xbuf(cb_x), wbuf(cb_w), xbb(cb_xb), sum(cb_sum), ones(cb_ones), rbuf(cb_r), gbuf(cb_g);
    DataflowBuffer scal(cb_scaler), abuf(cb_a), info(cb_info);
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GO));
    const uint64_t hub_xready = get_noc_addr(hub_nx, hub_ny, get_semaphore(SEM_XREADY));
    const uint64_t mc_go = get_noc_multicast_addr(gx0, gy0, gx1, gy1, get_semaphore(SEM_GO));
    auto set_go = [&](uint32_t v) {  // the hub only; no multicast of this core in flight when the path is reserved
        noc_async_write_barrier();
        *go = v;
        noc_semaphore_set_multicast(get_semaphore(SEM_GO), mc_go, GRID_N - 1);
    };
    auto mcast = [&](uint32_t l1, uint32_t bytes, bool last) {  // one linked chain over the grid (sk_mcast.hpp)
        const uint64_t dst = get_noc_multicast_addr(gx0, gy0, gx1, gy1, l1);
        if (last) {
            sk_mcast_last(l1, dst, bytes, GRID_N - 1);
        } else {
            sk_mcast_linked(l1, dst, bytes, GRID_N - 1);
        }
    };

    // the row's stripe first: its reads queue ahead of the weights' (they share the DRAM banks)
    xbuf.reserve_back(KT);
    const uint32_t x_l1 = xbuf.get_write_ptr();
    if (x_sender) {
        noc_async_read_set_trid(4);
        for (uint32_t t = x_first; t < x_first + x_count; ++t) {
            noc_async_read(x.get_noc_addr(t), x_l1 + t * X_TILE, X_TILE);
        }
    }

    // every weight block this core reads, issued now: the ring holds them all
    wbuf.reserve_back(RING * BLK);
    const uint32_t w_l1 = wbuf.get_write_ptr();
    uint32_t slot = 0;
    if (owner) {
        noc_async_read_set_trid(1);
        const bool is_q = p < NA;
        const uint32_t n = is_q ? p : p - NA, ntw = is_q ? NA : NK;
        for (uint32_t b = 0; b < NBK; ++b, ++slot) {
            for (uint32_t t = 0; t < BLK; ++t) {
                const uint64_t src = is_q ? wa.get_noc_addr((b * BLK + t) * ntw + n) : wk.get_noc_addr((b * BLK + t) * ntw + n);
                noc_async_read(src, w_l1 + (slot * BLK + t) * W_TILE, W_TILE);
            }
        }
    }
    auto issue_wqb = [&]() {
        if (dnw_mine) {
            return;  // the writer's
        }
        noc_async_read_set_trid(2);
        for (uint32_t u = 0; u < n_q; ++u) {
            const uint32_t j = get_arg_val<uint32_t>(NQ_ARG + 1 + u);
            for (uint32_t b = 0; b < NBB; ++b, ++slot) {
                for (uint32_t t = 0; t < BLK; ++t) {
                    noc_async_read(wb.get_noc_addr((b * BLK + t) * NQ + j), w_l1 + (slot * BLK + t) * W_TILE, W_TILE);
                }
            }
        }
    };
    if constexpr (WQB_LATE == 0) {
        issue_wqb();
    }
    if (owner) {  // gamma: the norm weight's tile of this column (row 0 holds it)
        noc_async_read_set_trid(3);
        gbuf.reserve_back(1);
        const uint64_t src = p < NA ? gq.get_noc_addr(p) : gk.get_noc_addr(p - NA);
        noc_async_read(src, gbuf.get_write_ptr(), X_TILE);
    }
    const bool roped = KVW && owner && p >= NA && p - NA >= NK - 2;  // a kv owner of a RoPE column
    if constexpr (KVW) {
        if (roped) {  // its cos / sin tile (column p - NA - (NK - 2) of the rows) and the rotation, on trid 3
            const uint32_t a = NQ_ARG + 1 + n_q;
            const auto cs = TensorAccessor(cos_args, get_arg_val<uint32_t>(a), X_TILE);
            const auto sn = TensorAccessor(sin_args, get_arg_val<uint32_t>(a + 1), X_TILE);
            const auto tr = TensorAccessor(tr_args, get_arg_val<uint32_t>(a + 2), X_TILE);
            DataflowBuffer cbuf(cb_cos), sbuf(cb_sin), tbuf(cb_trans);
            cbuf.reserve_back(1);
            sbuf.reserve_back(1);
            tbuf.reserve_back(1);
            noc_async_read(cs.get_noc_addr(p - NA - (NK - 2)), cbuf.get_write_ptr(), X_TILE);
            noc_async_read(sn.get_noc_addr(p - NA - (NK - 2)), sbuf.get_write_ptr(), X_TILE);
            noc_async_read(tr.get_noc_addr(0), tbuf.get_write_ptr(), X_TILE);
        }
    }

    {  // the ones tile (bf16 1.0 everywhere) and the QDQ reduce scaler (1.0 in each face's first row)
        ones.reserve_back(1);
        scal.reserve_back(1);
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones.get_write_ptr());
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scal.get_write_ptr());
        for (uint32_t w = 0; w < X_TILE / 4; ++w) {
            o[w] = 0x3F803F80u;
            s[w] = (w % 128) < 8 ? 0x3F803F80u : 0u;
        }
        ones.push_back(1);
        scal.push_back(1);
    }

    // the hub: statistics zeroed, the receive buffer's address published, the fabric opened, "ready" sent
    FabricConnectionManager fabric;
    volatile PACKET_HEADER_TYPE* hdr[2] = {nullptr, nullptr};
    volatile PACKET_HEADER_TYPE* hdr_sem = nullptr;
    volatile tt_l1_ptr uint32_t* gsem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_ready_addr);
    volatile tt_l1_ptr uint32_t* gsem_rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
    auto has_dir = [&](uint32_t d) { return get_arg_val<uint32_t>(PEERS + 7 * d) != 0; };
    auto send_dir = [&](uint32_t d, uint32_t src, uint64_t dst_noc, uint32_t size, bool sem) {
        const uint32_t a = PEERS + 7 * d;
        auto& conn = d == 0 ? fabric.get_forward_connection() : fabric.get_backward_connection();
        volatile PACKET_HEADER_TYPE* h = sem ? hdr_sem : hdr[d];
        fabric_set_mcast_route(
            h,
            get_arg_val<uint32_t>(a + 1),
            get_arg_val<uint32_t>(a + 2),
            get_arg_val<uint32_t>(a + 3),
            get_arg_val<uint32_t>(a + 4),
            get_arg_val<uint32_t>(a + 5),
            get_arg_val<uint32_t>(a + 6));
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
    uint32_t recv_l1 = 0;
    if (is_hub) {  // the receive buffer's address, multicast with the row
        DataflowBuffer recv(cb_recv);
        recv_l1 = recv.get_write_ptr();
        info.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr()) = recv_l1;
    }
    // the hub's setup (statistics zeroed, fabric opened, "ready" sent), after the row's multicast: nothing needs it
    // before GO = 2, and the row is on the critical path
    auto hub_setup = [&]() {
        abuf.reserve_back(3);
        volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(abuf.get_write_ptr());
        for (uint32_t w = 0; w < 3 * F_TILE / 4; ++w) {
            a[w] = 0;
        }
        size_t arg_idx = NQ_ARG + 1 + n_q;
        fabric = FabricConnectionManager::build_from_args<
            FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
        DataflowBuffer hb(cb_hdr);
        hb.reserve_back(3);
        const uint32_t h0 = hb.get_write_ptr();
        hb.push_back(3);
        constexpr uint32_t HSZ = (sizeof(PACKET_HEADER_TYPE) + 63) & ~63u;
        hdr[0] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0);
        hdr[1] = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + HSZ);
        hdr_sem = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + 2 * HSZ);
        fabric.open_finish();
        const uint64_t peer_ready = safe_get_noc_addr(hub_nx, hub_ny, gsem_ready_addr, 0);
        for (uint32_t d = 0; d < 2; ++d) {
            if (has_dir(d)) {
                send_dir(d, 0, peer_ready, 0, true);
            }
        }
    };

    // phase 1: the row
    if (x_sender) {
        noc_async_read_barrier_with_trid(4);
        noc_async_write(x_l1 + x_first * X_TILE, get_noc_addr(hub_nx, hub_ny, x_l1 + x_first * X_TILE), x_count * X_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(hub_xready, 1);
    }
    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_XREADY)), X_SENDERS);
        mcast(x_l1, KT * X_TILE, false);
        mcast(info.get_write_ptr(), 64, true);
        set_go(1);
        stamp();  // 1: the row multicast
        hub_setup();
    }
    noc_semaphore_wait_min(go, 1);
    xbuf.push_back(KT);
    if (owner) {
        noc_async_read_barrier_with_trid(1);
        wbuf.push_back(NBK * BLK);
        noc_async_read_barrier_with_trid(3);
        gbuf.push_back(1);
        if constexpr (KVW) {
            if (roped) {
                DataflowBuffer(cb_cos).push_back(1);
                DataflowBuffer(cb_sin).push_back(1);
                DataflowBuffer(cb_trans).push_back(1);
            }
        }
    }

    // phase 2: the all-reduce
    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PARTS)), NP);
        set_go(2);  // this chip's projection products are done: wq_b's reads may start
        stamp();    // 2: the partials in
    }
    if constexpr (WQB_LATE == 1) {
        noc_semaphore_wait_min(go, 2);
        issue_wqb();
    }
    if (is_hub) {
        noc_semaphore_wait_min(gsem_ready, TP - 1);
        noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_ready_addr), (uint32_t)(0u - (TP - 1)));
        const uint32_t part = recv_l1 + my_pos * NP * X_TILE;
        for (uint32_t off = 0; off < NP * X_TILE; off += PAYLOAD) {
            const uint64_t dst = safe_get_noc_addr(hub_nx, hub_ny, part + off, 0);
            for (uint32_t d = 0; d < 2; ++d) {
                if (has_dir(d)) {
                    send_dir(d, part + off, dst, PAYLOAD, false);
                }
            }
        }
        for (uint32_t d = 0; d < 2; ++d) {
            if (has_dir(d)) {
                send_dir(d, 0, safe_get_noc_addr(hub_nx, hub_ny, gsem_rx_addr, 0), 0, true);
            }
        }
        noc_semaphore_wait_min(gsem_rx, TP - 1);
        set_go(3);
        stamp();  // 3: the exchange done
    }
    if constexpr (WQB_LATE == 2) {  // after the exchange (it is NoC-bound under the reads)
        noc_semaphore_wait_min(go, 3);
        if (!owner) {
            issue_wqb();
        }
    }
    if (owner) {
        sum.reserve_back(TP);
        noc_semaphore_wait_min(go, 3);
        const uint32_t recv = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());
        const uint32_t dst = sum.get_write_ptr();
        noc_async_read_set_trid(5);
        for (uint32_t q = 0; q < TP; ++q) {
            noc_async_read(get_noc_addr(hub_nx, hub_ny, recv + (q * NP + p) * X_TILE), dst + q * X_TILE, X_TILE);
        }
        noc_async_read_barrier_with_trid(5);
        sum.push_back(TP);
        if constexpr (WQB_LATE == 2) {  // an owner's after its partials' pull, so the pull is not queued behind them
            issue_wqb();
        }
    }

    // phase 3: the norm's statistics (hub), r back to the owners
    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_STATS)), NP);
        stamp();  // 4: the statistics in
        abuf.push_back(3);
        DataflowBuffer rout(cb_rout);
        rout.wait_front(2);
        sk_mcast_last(
            rout.get_read_ptr(), get_noc_multicast_addr(gx0, gy0, gx1, gy1, rbuf.get_write_ptr()), 2 * F_TILE, GRID_N - 1);
        set_go(4);
        stamp();  // 5: r multicast
        rout.pop_front(2);
    }
    if (owner) {
        rbuf.reserve_back(2);
        noc_semaphore_wait_min(go, 4);
        rbuf.push_back(2);
    }

    // phase 4: wq_b's row
    xbb.reserve_back(KB);
    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_QR)), NA);
        stamp();  // 6: the QDQ'd qr in
        mcast(xbb.get_write_ptr(), KB * X_TILE, true);
        set_go(5);
        stamp();  // 7: wq_b's row multicast
    }
    noc_semaphore_wait_min(go, 5);
    xbb.push_back(KB);
    if (dnw_mine) {  // the writer's flag, then this core's own word again
        volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
        noc_semaphore_wait_min(flag, 1);
        *flag = 0;
    } else {
        noc_async_read_barrier_with_trid(2);
    }
    if (n_q) {
        wbuf.push_back(n_q * NBB * BLK);
    }
    stamp();  // 8: the hub's wq_b blocks in
    if constexpr (TIMER_ADDR != 0) {
        if (is_hub) {
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());
            for (uint32_t i = 0; i < 12; ++i) {
                t[4 + i] = ts[i];
            }
            noc_async_write(info.get_write_ptr(), get_noc_addr_from_bank_id<true>(0, TIMER_ADDR), 64);
            noc_async_write_barrier();
        }
    }

    if (is_hub) {
        noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_rx_addr), (uint32_t)(0u - (TP - 1)));
        fabric.close();
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
