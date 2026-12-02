// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The decode carry's sender (V41_PP4_CARRY=fabric; tt/v41/sk_carry.py): NC cores a chip of the
// sending stage, core i on fabric link i. It waits (bounded) for its credit on its own global semaphore (made with one;
// the receiving stage returns one after its step has read the in-buffers), takes it back, then copies its units (every
// buffer's pages cut into pieces of at most PAYLOAD bytes, unit u to core u % NC) from this chip's out-buffers into
// the same pages of the in-buffers on chip (r, c) of the next stage: NSLOT reads issued together, then each unit one
// fused fabric packet (the write, then an atomic increment of the receiver's ``rx`` once the write is flushed). On a
// timed-out credit nothing is sent and [1, polls] goes into slot i of ``status`` (64 bytes a slot); else nothing is
// written there.
//
// compile_time_args = [cb_buf, cb_hdr, PAYLOAD, NSLOT, TensorAccessorArgs(status)...] (every carried buffer is DRAM
//                      interleaved: InterleavedAddrGen<true> with its page size)
// runtime args      = [dst_chip, dst_mesh, rx_nx, rx_ny, gsem_rx_addr, gsem_credit_addr, spin_limit, status_addr,
//                      core_index, ncores, nbuf, nbuf x (src_addr, dst_addr, page_bytes, pages),
//                      fabric connection args (forward: the first hop toward the receiver)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    const uint32_t dst_chip = get_arg_val<uint32_t>(0);
    const uint32_t dst_mesh = get_arg_val<uint32_t>(1);
    const uint32_t rx_nx = get_arg_val<uint32_t>(2);
    const uint32_t rx_ny = get_arg_val<uint32_t>(3);
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(4);
    const uint32_t gsem_credit_addr = get_arg_val<uint32_t>(5);
    const uint32_t spin_limit = get_arg_val<uint32_t>(6);
    const uint32_t status_addr = get_arg_val<uint32_t>(7);
    const uint32_t me = get_arg_val<uint32_t>(8);
    const uint32_t ncores = get_arg_val<uint32_t>(9);
    const uint32_t nbuf = get_arg_val<uint32_t>(10);
    size_t arg_idx = 11 + 4 * nbuf;

    constexpr uint32_t cb_buf = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(1);
    constexpr uint32_t PAYLOAD = get_compile_time_arg_val(2);
    constexpr uint32_t NSLOT = get_compile_time_arg_val(3);
    constexpr auto st_args = TensorAccessorArgs<4>();
    constexpr uint32_t ST_PAGE = 256;

    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    DataflowBuffer hb(cb_hdr), db(cb_buf);
    hb.reserve_back(1);
    volatile PACKET_HEADER_TYPE* hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hb.get_write_ptr());
    hb.push_back(1);
    fabric_set_unicast_route(hdr, dst_chip, dst_mesh);
    fabric.open_finish();
    auto& conn = fabric.get_forward_connection();
    db.reserve_back(NSLOT);
    const uint32_t l1 = db.get_write_ptr();
    const uint64_t rx = safe_get_noc_addr(rx_nx, rx_ny, gsem_rx_addr, 0);

    // the credit: the receiving stage's step has read the last call's in-buffers
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_credit_addr);
    uint32_t spins = 0;
    bool ok = true;
    while (*credit < 1) {
        if (++spins > spin_limit) {
            ok = false;
            break;
        }
    }
    if (ok) {
        *credit = 0;
        uint64_t dst_noc[NSLOT];
        uint32_t len[NSLOT];
        uint32_t k = 0;  // units read into the slots, not yet sent
        uint32_t u = 0;  // the unit counter over every buffer, every core
        for (uint32_t t = 0; t < nbuf; ++t) {
            const uint32_t src_addr = get_arg_val<uint32_t>(11 + 4 * t);
            const uint32_t dst_addr = get_arg_val<uint32_t>(12 + 4 * t);
            const uint32_t page = get_arg_val<uint32_t>(13 + 4 * t);
            const uint32_t pages = get_arg_val<uint32_t>(14 + 4 * t);
            const InterleavedAddrGen<true> src = {.bank_base_address = src_addr, .page_size = page};
            const InterleavedAddrGen<true> dst = {.bank_base_address = dst_addr, .page_size = page};
            for (uint32_t p = 0; p < pages; ++p) {
                for (uint32_t off = 0; off < page; off += PAYLOAD, ++u) {
                    if (u % ncores != me) {
                        continue;
                    }
                    const uint32_t n = (page - off < PAYLOAD) ? page - off : PAYLOAD;
                    noc_async_read(src.get_noc_addr(p) + off, l1 + k * PAYLOAD, n);
                    dst_noc[k] = dst.get_noc_addr(p) + off;
                    len[k] = n;
                    if (++k == NSLOT) {
                        noc_async_read_barrier();
                        for (uint32_t j = 0; j < k; ++j) {
                            hdr->to_noc_fused_unicast_write_atomic_inc(
                                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc[j], rx, 1, true}, len[j]);
                            conn.wait_for_empty_write_slot();
                            conn.send_payload_without_header_non_blocking_from_address(l1 + j * PAYLOAD, len[j]);
                            conn.send_payload_flush_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
                        }
                        noc_async_writes_flushed();
                        k = 0;
                    }
                }
            }
        }
        if (k) {
            noc_async_read_barrier();
            for (uint32_t j = 0; j < k; ++j) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc[j], rx, 1, true}, len[j]);
                conn.wait_for_empty_write_slot();
                conn.send_payload_without_header_non_blocking_from_address(l1 + j * PAYLOAD, len[j]);
                conn.send_payload_flush_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
            }
        }
    }
    fabric.close();
    if (!ok) {
        volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        for (uint32_t i = 0; i < 16; ++i) {
            word[i] = 0;
        }
        word[0] = 1;
        word[1] = spins;
        const auto st = TensorAccessor(st_args, status_addr, ST_PAGE);
        noc_async_write(l1, st.get_noc_addr(0) + 64 * me, 64);
        noc_async_write_barrier();
    }
}
