// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the persistent TP chain, second form (tt/v41/stage_chain.py DenseChainTP with mcast=True):
// kernels/sk_tp_reader.cpp with the exchange sent ONCE a direction as a 2D line multicast to
// every peer on that side (forward and backward in turn, packet by packet, no flush a packet), and the semaphore
// increments multicast the same way. The rest of this header is sk_tp_reader.cpp's; its peer arguments are replaced
// by (has, first chip id, mesh id, e_hops, w_hops, n_hops, s_hops) for the forward and the backward side.
//
// | Reader of the persistent TP chain (tt/v41/stage_chain.py DenseChainTP; the inline TP
// | exchange): ``x <- all_gather_TP(x @ W_l[:, cols of this chip])`` for l = 0 .. LAYERS - 1 in ONE program a chip,
// over a TP group of TP chips in one mesh row. Each chip computes its NTC = NT / TP output columns as
// kernels/sk_chain_reader.cpp does (one K segment a column, core 0's gather, the row in L1); the all-gather between
// products is inside the program, by core 0 only:
//
//   at the program's start, core 0 sends every peer a "ready" (a fabric atomic increment on the peer's global
//            semaphore gsem_ready) and, before its first fabric write, waits for TP - 1 of them and takes them back
//            (an atomic add of -(TP - 1)): a peer's row buffer is not written before the peer's program has started;
//   layer l > 0: core 0 waits for this chip's NTC tiles of the previous product (sem_cnt), writes them over the
//            fabric into every peer's core 0 row buffer at the same pages (packets of PAYLOAD bytes), then a fabric
//            atomic increment of the peer's gsem_rx; waits for gsem_rx to reach (TP - 1) * l; multicasts the whole
//            row to its grid and sets the go semaphore;
//   at the end, core 0 takes back its gsem_rx count ((TP - 1) * (LAYERS - 1)), so the next call starts at 0.
//
// With EXCHANGE = 0 (a timing probe) core 0 sends and waits for nothing over the fabric: the row is wrong, the time
// is the chain without the exchange. Fabric connections: forward to the next chip of the row (the peers after this
// one), backward to the previous (the peers before), as FabricConnectionManager::build_from_args reads them.
//
// compile_time_args = [cb_x, cb_w, cb_hdr, KT, NTW, BLK, RING, GRID_N, X_SENDERS, X_TILE, W_TILE, LAYERS, COL_CONTIG,
//                      TP, NTC, PAYLOAD, EXCHANGE, TensorAccessorArgs(x)..., TensorAccessorArgs(w_0)...]
// runtime args      = [x_addr, is_core0, core0_nx, core0_ny, gx0, gy0, gx1, gy1, sem_xgo, sem_xready, sem_cnt,
//                      x_sender, x_first, x_count, n_units, my_pos, gsem_ready, gsem_rx, my_nx, my_ny,
//                      (peer chip id, peer mesh id, is_forward) * (TP - 1), w_addr * LAYERS, j * n_units,
//                      fabric connection args (core 0 only)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t is_core0 = get_arg_val<uint32_t>(1);
    const uint32_t core0_nx = get_arg_val<uint32_t>(2);
    const uint32_t core0_ny = get_arg_val<uint32_t>(3);
    const uint32_t gx0 = get_arg_val<uint32_t>(4);
    const uint32_t gy0 = get_arg_val<uint32_t>(5);
    const uint32_t gx1 = get_arg_val<uint32_t>(6);
    const uint32_t gy1 = get_arg_val<uint32_t>(7);
    const uint32_t sem_xgo_id = get_arg_val<uint32_t>(8);
    const uint32_t sem_xready_id = get_arg_val<uint32_t>(9);
    const uint32_t sem_cnt_id = get_arg_val<uint32_t>(10);
    const uint32_t x_sender = get_arg_val<uint32_t>(11);
    const uint32_t x_first = get_arg_val<uint32_t>(12);
    const uint32_t x_count = get_arg_val<uint32_t>(13);
    const uint32_t n_units = get_arg_val<uint32_t>(14);
    const uint32_t my_pos = get_arg_val<uint32_t>(15);
    const uint32_t gsem_ready_addr = get_arg_val<uint32_t>(16);
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(17);
    const uint32_t my_nx = get_arg_val<uint32_t>(18);
    const uint32_t my_ny = get_arg_val<uint32_t>(19);
    constexpr uint32_t PEERS = 20;

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr uint32_t NTW = get_compile_time_arg_val(4);  // the weight's column tiles on this chip (= NTC)
    constexpr uint32_t BLK = get_compile_time_arg_val(5);
    constexpr uint32_t RING = get_compile_time_arg_val(6);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(7);
    constexpr uint32_t X_SENDERS = get_compile_time_arg_val(8);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(9);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(10);
    constexpr uint32_t LAYERS = get_compile_time_arg_val(11);
    constexpr uint32_t COL_CONTIG = get_compile_time_arg_val(12);
    constexpr uint32_t TP = get_compile_time_arg_val(13);
    constexpr uint32_t NTC = get_compile_time_arg_val(14);
    constexpr uint32_t PAYLOAD = get_compile_time_arg_val(15);
    constexpr uint32_t EXCHANGE = get_compile_time_arg_val(16);
    constexpr auto x_args = TensorAccessorArgs<17>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    static_assert(KT % BLK == 0, "the blocks must tile K");
    static_assert(RING >= 3, "two blocks in flight beside the one the compute reads");
    static_assert((NTC * X_TILE) % PAYLOAD == 0, "the chip's row part must be whole packets");
    constexpr uint32_t NB = KT / BLK;
    constexpr uint32_t XT = KT;
    constexpr uint32_t WADDR = PEERS + 14;
    constexpr uint32_t UNITS = WADDR + LAYERS;

    if (n_units == 0) {
        return;
    }
    const auto x = TensorAccessor(x_args, x_addr, X_TILE);
    DataflowBuffer xb(cb_x), wb(cb_w);
    volatile tt_l1_ptr uint32_t* sem_xgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xgo_id));
    volatile tt_l1_ptr uint32_t* sem_xready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xready_id));
    volatile tt_l1_ptr uint32_t* sem_cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_cnt_id));
    const uint64_t core0_xready = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_xready_id));
    const uint32_t w_l1 = wb.get_write_ptr();
    const uint32_t x_base = xb.get_write_ptr();

    // core 0: the fabric connections and the packet headers (data and semaphore, one each a direction)
    FabricConnectionManager fabric;
    volatile PACKET_HEADER_TYPE* hdr[2] = {nullptr, nullptr};
    volatile PACKET_HEADER_TYPE* hdr_sem = nullptr;
    volatile tt_l1_ptr uint32_t* gsem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_ready_addr);
    volatile tt_l1_ptr uint32_t* gsem_rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
    // one line multicast a direction: d = 0 forward (the peers after this chip), 1 backward; the route is set from
    // the first chip on that side and the hops a direction (E, W, N, S), as ccl_common's 2D line multicast does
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
            conn.send_payload_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));  // no flush a packet
        }
    };
    if (is_core0 && EXCHANGE) {
        size_t arg_idx = UNITS + n_units;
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
        // ready: this chip's row buffer and gsem_rx are free for this call
        const uint64_t peer_ready = safe_get_noc_addr(core0_nx, core0_ny, gsem_ready_addr, 0);
        for (uint32_t d = 0; d < 2; ++d) {
            if (has_dir(d)) {
                send_dir(d, 0, peer_ready, 0, true);
            }
        }
    }

    uint32_t gb = 0, gd = 0;  // blocks issued, blocks pushed (over every layer and unit)
    for (uint32_t l = 0; l < LAYERS; ++l) {
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(WADDR + l), W_TILE);
        auto issue = [&](uint32_t u, uint32_t b) {
            const uint32_t slot = gb % RING;
            noc_async_read_set_trid(1 + (gb & 1));
            const uint32_t n = get_arg_val<uint32_t>(UNITS + u), k0 = b * BLK;
            if constexpr (COL_CONTIG) {
                noc_async_read(w.get_noc_addr(k0 * NTW + n), w_l1 + slot * BLK * W_TILE, BLK * W_TILE);
            } else {
                for (uint32_t t = 0; t < BLK; ++t) {
                    noc_async_read(w.get_noc_addr((k0 + t) * NTW + n), w_l1 + (slot * BLK + t) * W_TILE, W_TILE);
                }
            }
            ++gb;
        };
        wb.reserve_back(2 * BLK);
        issue(0, 0);
        if (NB > 1) {
            issue(0, 1);
        }
        xb.reserve_back(XT);
        const uint32_t x_l1 = xb.get_write_ptr();
        if (l == 0) {
            const uint64_t core0_x = get_noc_addr(core0_nx, core0_ny, x_l1);
            if (x_sender) {
                noc_async_read_set_trid(3);
                for (uint32_t t = x_first; t < x_first + x_count; ++t) {
                    noc_async_read(x.get_noc_addr(t), x_l1 + t * X_TILE, X_TILE);
                }
                noc_async_read_barrier_with_trid(3);
                noc_async_write(x_l1 + x_first * X_TILE, core0_x + x_first * X_TILE, x_count * X_TILE);
                noc_async_write_barrier();
                noc_semaphore_inc(core0_xready, 1);
            }
            if (is_core0) {
                noc_semaphore_wait_min(sem_xready, X_SENDERS);
            }
        } else if (is_core0) {
            noc_semaphore_wait_min(sem_cnt, NTC * l);  // this chip's part of the previous product is here
            if constexpr (EXCHANGE) {
                if (l == 1) {
                    noc_semaphore_wait_min(gsem_ready, TP - 1);
                    noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_ready_addr), (uint32_t)(0u - (TP - 1)));
                }
                const uint32_t part = x_l1 + my_pos * NTC * X_TILE;
                for (uint32_t off = 0; off < NTC * X_TILE; off += PAYLOAD) {  // both directions in turn
                    const uint64_t dst = safe_get_noc_addr(core0_nx, core0_ny, part + off, 0);
                    for (uint32_t d = 0; d < 2; ++d) {
                        if (has_dir(d)) {
                            send_dir(d, part + off, dst, PAYLOAD, false);
                        }
                    }
                }
                for (uint32_t d = 0; d < 2; ++d) {  // after the data on the same route: arrives after it
                    if (has_dir(d)) {
                        send_dir(d, 0, safe_get_noc_addr(core0_nx, core0_ny, gsem_rx_addr, 0), 0, true);
                    }
                }
                noc_semaphore_wait_min(gsem_rx, (TP - 1) * l);  // every peer's part is here
            }
        }
        if (is_core0) {
            noc_async_write_multicast(x_l1, get_noc_multicast_addr(gx0, gy0, gx1, gy1, x_l1), XT * X_TILE, GRID_N - 1);
            noc_async_write_barrier();
            *sem_xgo = l + 1;
            noc_semaphore_set_multicast(
                get_semaphore(sem_xgo_id),
                get_noc_multicast_addr(gx0, gy0, gx1, gy1, get_semaphore(sem_xgo_id)),
                GRID_N - 1);
        }
        noc_semaphore_wait_min(sem_xgo, l + 1);
        xb.push_back(XT);
        for (uint32_t u = 0; u < n_units; ++u) {
            if (u > 0) {
                wb.reserve_back(2 * BLK);
                issue(u, 0);
                if (NB > 1) {
                    issue(u, 1);
                }
            }
            for (uint32_t b = 0; b < NB; ++b) {
                noc_async_read_barrier_with_trid(1 + (gd & 1));
                ++gd;
                wb.push_back(BLK);
                if (b + 2 < NB) {
                    wb.reserve_back(2 * BLK);
                    issue(u, b + 2);
                }
            }
        }
    }
    if (is_core0 && EXCHANGE) {
        // the count of this call back to 0 (every increment of it has arrived: the last wait saw them all)
        noc_semaphore_inc(get_noc_addr(my_nx, my_ny, gsem_rx_addr), (uint32_t)(0u - (TP - 1) * (LAYERS - 1)));
        fabric.close();
    }
    (void)x_base;
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
