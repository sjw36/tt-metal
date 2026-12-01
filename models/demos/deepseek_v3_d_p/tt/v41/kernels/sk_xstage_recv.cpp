// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The cross-stage carry probe's receiver (tt/v41/sk_xstage.py): one core a
// chip of the receiving stage. It waits (bounded) for the sender's increment of its global semaphore ``gsem_rx``
// (every page of ``dst`` has landed before it: the same fabric route, written first), takes it back, then returns
// one credit to the sender's ``gsem_credit`` over the fabric (2D unicast atomic increment, route to the sending chip).
// The status word (page 0 of ``status``, this chip): 0 received, 1 nothing came (no credit returned).
//
// compile_time_args = [cb_buf, cb_hdr, TensorAccessorArgs(status)...]
// runtime args      = [gsem_rx_addr, src_chip, src_mesh, tx_nx, tx_ny, gsem_credit_addr, spin_limit, status_addr,
//                      fabric connection args (forward: the first hop toward the sender)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(0);
    const uint32_t src_chip = get_arg_val<uint32_t>(1);
    const uint32_t src_mesh = get_arg_val<uint32_t>(2);
    const uint32_t tx_nx = get_arg_val<uint32_t>(3);
    const uint32_t tx_ny = get_arg_val<uint32_t>(4);
    const uint32_t gsem_credit_addr = get_arg_val<uint32_t>(5);
    const uint32_t spin_limit = get_arg_val<uint32_t>(6);
    const uint32_t status_addr = get_arg_val<uint32_t>(7);
    size_t arg_idx = 8;

    constexpr uint32_t cb_buf = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(1);
    constexpr auto st_args = TensorAccessorArgs<2>();
    constexpr uint32_t ST_PAGE = 128;

    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    DataflowBuffer hb(cb_hdr), buf(cb_buf);
    hb.reserve_back(1);
    volatile PACKET_HEADER_TYPE* hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hb.get_write_ptr());
    hb.push_back(1);
    fabric_set_unicast_route(hdr, src_chip, src_mesh);
    fabric.open_finish();
    auto& conn = fabric.get_forward_connection();

    uint32_t status = 0, spins = 0;
    volatile tt_l1_ptr uint32_t* rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
    while (*rx < 1) {
        if (++spins > spin_limit) {
            status = 1;
            break;
        }
    }
    if (status == 0) {
        *rx = 0;  // taken back: the sender's next increment comes only after this credit
        const uint64_t tx = safe_get_noc_addr(tx_nx, tx_ny, gsem_credit_addr, 0);
        hdr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{tx, 1});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
    }
    fabric.close();
    buf.reserve_back(1);
    const uint32_t l1 = buf.get_write_ptr();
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
