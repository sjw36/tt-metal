// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///

#pragma once

#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"

namespace tt::point_to_point::common {

// Set one packet header's unicast route, on either fabric.
//
// The two fabrics encode a destination differently: a 1D LowLatencyPacketHeader
// carries a hop count along a line, and a 2D HybridMeshPacketHeader carries a
// mesh route keyed by the destination's (chip, mesh) id. Setting the 1D route on
// a 2D header -- which this op did unconditionally, through a cast -- leaves the
// packet with no route the routers will act on: it is enqueued, nothing
// arrives, the receiver's semaphore is never incremented and the op never
// completes. Every upstream test of this op runs FABRIC_1D, so the 2D case was
// unexercised; it is what a Blackhole Galaxy running FABRIC_2D hits.
//
// ``route_info`` comes from the compile-time args the program factories append
// after the tensor accessor's: {dst_mesh_id, dst_chip_id} under a 2D fabric and
// {0, hops} under a 1D one. ``num_hops`` is kept for the 1D path so that path is
// byte-identical to what it was before the 2D branch existed.
template <typename HeaderT>
FORCE_INLINE void set_unicast_route(
    volatile tt_l1_ptr HeaderT* header,
    const ccl_routing_utils::line_unicast_route_info_t& route_info,
    const uint8_t num_hops) {
    if constexpr (std::is_same_v<HeaderT, tt::tt_fabric::HybridMeshPacketHeader>) {
        ccl_routing_utils::fabric_set_line_unicast_route<HeaderT>(header, route_info);
    } else {
        fabric_set_unicast_route<false>((volatile tt_l1_ptr tt::tt_fabric::LowLatencyPacketHeader*)header, num_hops);
    }
}

inline auto& connection_direction_collection(const bool dst_is_forward, FabricConnectionManager& fabric_connection) {
    if (dst_is_forward) {
        return fabric_connection.get_forward_connection();
    } else {
        return fabric_connection.get_backward_connection();
    }
}
}  // namespace tt::point_to_point::common
