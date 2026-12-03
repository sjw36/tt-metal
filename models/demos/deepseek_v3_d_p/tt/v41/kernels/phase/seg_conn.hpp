// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// "connection-once": a segment kernel opens its
// core's fabric connections ONCE at the program's start, read through index words in its reader's runtime prefix
// ([NCONN, (2 * kind + link, index) x NCONN]), keeps them open across every phase and closes them after the last; a phase
// header that uses the fabric takes them as ``SegConns*`` and builds none of its own (the standalone wrapper passes
// nothing: the header then builds, opens and closes as before). Two kinds a link: ``m`` to the TP neighbours (forward
// col + 1, backward col - 1; the phases' uses of one link merge, they name the same neighbours) and ``sp`` to the SP
// partner (one direction; the router's route peer, the FFN's x hub and the tail's SP hub), apart because a core may
// hold both on one link and a manager has one slot a direction. The three program semaphore ids a connection direction
// costs (fabric.cpp setup_fabric_connection) are so paid once a core, not once a phase.
#pragma once
#include <cstdint>

#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"

struct SegConns {
    FabricConnectionManager m[2];  // to the TP neighbours, a link
    FabricConnectionManager sp[2];  // to the SP partner, a link
    bool open[2] = {false, false};
    bool sp_open[2] = {false, false};
};
