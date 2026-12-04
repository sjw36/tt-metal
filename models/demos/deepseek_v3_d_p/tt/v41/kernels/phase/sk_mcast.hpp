// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Multicasts as linked chains.
// The composition's hubs multicast their row to the chip's grid as one noc_async_write_multicast of many
// 16 KB packets, each unlinked and each with NOC_CMD_PATH_RESERVE, the next issued while the previous is still in
// flight, and then another multicast before any barrier. tt-metal names that as a hang: cq_dispatch.cpp, "Workaround
// mcast path reservation hangs by always waiting for a write barrier before doing an mcast that isn't linked to a
// previous mcast" (commit 4bfb1359870, #15018: "a hang ... when doing the path reserve for an mcast and a previous
// mcast is still active"); its matmul in0 sender multicasts the block with linked = true and lets the semaphore
// multicast that follows close the chain. Five served hangs of this composition are a hub inside that packet loop
// with command buffer 0 held. The rules, followed at every multicast site of the served composition:
//   - a multicast sequence to ONE rectangle is one linked chain: every packet linked but the last (sk_mcast_linked
//     when another multicast to the same rectangle, same NoC and VC, follows and closes the chain; sk_mcast_last
//     when this one closes it);
//   - before a multicast that is not linked to the one before it (a different rectangle, or a semaphore multicast
//     after other traffic), a write barrier, so no multicast of this core is in flight when the path is reserved;
//   - a linked chain is never left open: every sk_mcast_linked is followed, on every path, by an unlinked multicast
//     to the same rectangle before the kernel does anything else on that NoC.
// The data written and its order are unchanged, so the harness reads 0 words differing.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// Every packet linked: the path stays reserved for the next multicast to the same rectangle, which must follow.
inline void sk_mcast_linked(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t ndests) {
    noc_async_write_multicast(src, dst, bytes, ndests, true);
}

// Every packet but the last linked, the last unlinked: one path reservation for the whole transfer, released at its end.
inline void sk_mcast_last(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t ndests) {
    if (bytes > NOC_MAX_BURST_SIZE) {
        const uint32_t head = ((bytes - 1) / NOC_MAX_BURST_SIZE) * NOC_MAX_BURST_SIZE;  // whole packets before the last
        noc_async_write_multicast(src, dst, head, ndests, true);
        src += head;
        dst += head;
        bytes -= head;
    }
    noc_async_write_multicast(src, dst, bytes, ndests, false);
}

// The loopback form (the source among the destinations, as the FFN's activation slot is), the same way.
inline void sk_mcast_last_loopback(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t ndests) {
    if (bytes > NOC_MAX_BURST_SIZE) {
        const uint32_t head = ((bytes - 1) / NOC_MAX_BURST_SIZE) * NOC_MAX_BURST_SIZE;
        noc_async_write_multicast_loopback_src(src, dst, head, ndests, true);
        src += head;
        dst += head;
        bytes -= head;
    }
    noc_async_write_multicast_loopback_src(src, dst, bytes, ndests, false);
}
