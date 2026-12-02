// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The decode carry's credit (V41_PP4_CARRY=fabric; tt/v41/sk_carry.py): one core a chip of the
// receiving stage, after its step's last read of the in-buffers. It increments the credit semaphore of each of the
// sending chip's NC carry cores over the fabric (2D unicast atomic increments, the route to the sending chip), so the
// next send of this group may overwrite the in-buffers.
//
// compile_time_args = [cb_hdr]
// runtime args      = [src_chip, src_mesh, gsem_credit_addr, ncores, ncores x (tx_nx, tx_ny),
//                      fabric connection args (forward: the first hop toward the sender)]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    const uint32_t src_chip = get_arg_val<uint32_t>(0);
    const uint32_t src_mesh = get_arg_val<uint32_t>(1);
    const uint32_t gsem_credit_addr = get_arg_val<uint32_t>(2);
    const uint32_t ncores = get_arg_val<uint32_t>(3);
    size_t arg_idx = 4 + 2 * ncores;
    constexpr uint32_t cb_hdr = get_compile_time_arg_val(0);

    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    DataflowBuffer hb(cb_hdr);
    hb.reserve_back(1);
    volatile PACKET_HEADER_TYPE* hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hb.get_write_ptr());
    hb.push_back(1);
    fabric_set_unicast_route(hdr, src_chip, src_mesh);
    fabric.open_finish();
    auto& conn = fabric.get_forward_connection();
    for (uint32_t i = 0; i < ncores; ++i) {
        const uint32_t nx = get_arg_val<uint32_t>(4 + 2 * i);
        const uint32_t ny = get_arg_val<uint32_t>(5 + 2 * i);
        hdr->to_noc_unicast_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(nx, ny, gsem_credit_addr, 0), 1});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
    }
    fabric.close();
}
