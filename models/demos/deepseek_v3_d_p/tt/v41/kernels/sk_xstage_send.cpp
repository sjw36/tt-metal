// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The cross-stage carry probe's sender (tt/v41/sk_xstage.py): one core a
// chip of the sending stage. It waits for the receiver's credit on its own global semaphore (bounded; the semaphore is
// made with one credit, and the receiver returns one a call), takes it back, reads its pages of ``src`` (DRAM) into L1
// and writes each over the fabric into the same page of ``dst`` on the chip of the next stage (another submesh of the
// parent mesh; 2D unicast, the route set to that chip), then a fabric atomic increment of the receiver's ``gsem_rx``.
// The status word (page 0 of ``status``, this chip): 0 done, 1 the credit never came (nothing sent).
//
// compile_time_args = [cb_buf, cb_hdr, PAGE, NPAGES, TensorAccessorArgs(src, dst, status)...]
// runtime args      = [src_addr, dst_addr, dst_chip, dst_mesh, rx_nx, rx_ny, gsem_rx_addr, gsem_credit_addr,
//                      spin_limit, status_addr, fabric connection args (forward: the first hop toward dst)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t dst_chip = get_arg_val<uint32_t>(2);
    const uint32_t dst_mesh = get_arg_val<uint32_t>(3);
    const uint32_t rx_nx = get_arg_val<uint32_t>(4);
    const uint32_t rx_ny = get_arg_val<uint32_t>(5);
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(6);
    const uint32_t gsem_credit_addr = get_arg_val<uint32_t>(7);
    const uint32_t spin_limit = get_arg_val<uint32_t>(8);
    const uint32_t status_addr = get_arg_val<uint32_t>(9);
    size_t arg_idx = 10;

    constexpr uint32_t cb_buf = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(1);
    constexpr uint32_t PAGE = get_compile_time_arg_val(2);
    constexpr uint32_t NPAGES = get_compile_time_arg_val(3);
    constexpr auto src_args = TensorAccessorArgs<4>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto st_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    constexpr uint32_t ST_PAGE = 128;
    const auto src = TensorAccessor(src_args, src_addr, PAGE);
    const auto dst = TensorAccessor(dst_args, dst_addr, PAGE);

    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    DataflowBuffer hb(cb_hdr), buf(cb_buf);
    hb.reserve_back(2);
    const uint32_t h0 = hb.get_write_ptr();
    hb.push_back(2);
    constexpr uint32_t HSZ = (sizeof(PACKET_HEADER_TYPE) + 63) & ~63u;
    volatile PACKET_HEADER_TYPE* hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0);
    volatile PACKET_HEADER_TYPE* hdr_sem = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + HSZ);
    fabric_set_unicast_route(hdr, dst_chip, dst_mesh);
    fabric_set_unicast_route(hdr_sem, dst_chip, dst_mesh);
    fabric.open_finish();
    auto& conn = fabric.get_forward_connection();

    buf.reserve_back(2);
    const uint32_t l1 = buf.get_write_ptr();  // two pages: one read while the other is sent
    uint32_t status = 0;

    // the credit: the receiver has consumed the last call's dst
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_credit_addr);
    uint32_t spins = 0;
    while (*credit < 1) {
        if (++spins > spin_limit) {
            status = 1;
            break;
        }
    }
    if (status == 0) {
        *credit = 0;  // taken back: the receiver returns the next one only after this call's increment
        for (uint32_t p = 0; p < NPAGES; ++p) {
            const uint32_t slot = l1 + (p & 1) * PAGE;
            noc_async_read(src.get_noc_addr(p), slot, PAGE);
            noc_async_read_barrier();
            hdr->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst.get_noc_addr(p)}, PAGE);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(slot, PAGE);
            conn.send_payload_flush_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
        }
        const uint64_t rx = safe_get_noc_addr(rx_nx, rx_ny, gsem_rx_addr, 0);
        hdr_sem->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{rx, 1});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)hdr_sem, sizeof(PACKET_HEADER_TYPE));
    }
    fabric.close();
    // the status page: [status, spins], 64 bytes from L1
    volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t i = 0; i < 16; ++i) {
        word[i] = 0;
    }
    word[0] = status;
    word[1] = spins;
    const auto st = TensorAccessor(st_args, status_addr, ST_PAGE);
    noc_async_write(l1, st.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
