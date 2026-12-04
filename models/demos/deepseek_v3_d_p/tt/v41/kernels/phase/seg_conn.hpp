// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A segment reader kernel
// builds its core's fabric connections from index words in its runtime prefix ([NCONN, (2 * kind + link, index, phases)
// x NCONN]) and hands them to the phase headers as ``SegConns*``; a header that uses the fabric then builds none of its
// own (the standalone wrapper passes nothing: the header builds, opens and closes as before). Two kinds a link: ``m`` to
// the TP neighbours (forward col + 1, backward col - 1; the phases' uses of one link merge, they name the same
// neighbours) and ``sp`` to the SP partner (one direction; the router's route peer, the FFN's x hub, the tail's SP hub),
// apart because a core may hold both on one link and a manager has one slot a direction.
//
// When a connection is open: a fabric router's worker channel serves ONE worker at a
// time (edm_fabric_worker_adapters.hpp open_start / open_finish: the worker adopts "the previous producer's cursor" and
// writes open_connection_value to the channel's one handshake address; the host picks the channel by direction and link
// alone, fabric.cpp append_fabric_connection_rt_args), so two cores of one chip must not hold connections to one router
// at once. The ``phases`` word says when: bit 31 set, the connection is opened before phase 0 and closed after the last
// (no other core of the chip uses its routers in the segment); else bit k set means opened before phase k and closed
// after it (the baseline's per-phase form). The three program semaphore ids a connection direction costs
// (fabric.cpp setup_fabric_connection) are paid once a core either way.
#pragma once
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "sk_gsem.hpp"  // the gate

// a segment kernel (gen_seg.py defines SK_IN_SEGMENT before the headers) never builds a connection of its own, so
// the headers' standalone path (build_from_args, open_finish, close) folds away: four copies of it in P2's hub group
// reader were 1.4 KB over the 70,656 B kernel config ring
#ifdef SK_IN_SEGMENT
constexpr bool SK_SEG_OWN_CONN = false;
#else
constexpr bool SK_SEG_OWN_CONN = true;
#endif

// Per-core hand-offs: the gate a phase header passes before its first DEPENDENT action (a read of the previous
// phase's output, a write into another core's L1): the segment's release flag (SEM_GO, a global semaphore the barrier
// hub multicasts as epoch * 256 + k once every core's reader has entered phase k, which is when every writer has finished
// phase k - 1 and every CB is reset). Everything before the gate, weight prefetch above all, overlaps the other cores'
// phase k - 1. The standalone wrapper passes no SegConns, so the gate is open.
struct SegConns {
    FabricConnectionManager m[2];  // to the TP neighbours, a link
    FabricConnectionManager sp[2];  // to the SP partner, a link
    bool open[2] = {false, false};
    bool sp_open[2] = {false, false};
    uint32_t c0 = 0, n = 0;  // the runtime words [2 * kind + link, index, phases] x n at argument c0
    static constexpr uint32_t PERSISTENT = 0x80000000u;

    FabricConnectionManager& at(uint32_t kl) { return kl < 2 ? m[kl] : sp[kl - 2]; }
    bool& flag(uint32_t kl) { return kl < 2 ? open[kl] : sp_open[kl - 2]; }
    bool wanted(uint32_t i, uint32_t k, bool closing, uint32_t nph) const {
        const uint32_t ph = get_arg_val<uint32_t>(c0 + 3 * i + 2);
        if (ph & PERSISTENT) {
            return closing ? k + 1 == nph : k == 0;
        }
        return ((ph >> k) & 1u) != 0;
    }
    // before phase k: build and open every connection phase k wants (the handshakes started together, then finished)
    __attribute__((noinline)) void open_for(uint32_t k, uint32_t nph) {  // called a phase; one copy (the kernel config ring is 70,656 B)
        for (uint32_t i = 0; i < n; ++i) {
            if (!wanted(i, k, false, nph)) {
                continue;
            }
            const uint32_t kl = get_arg_val<uint32_t>(c0 + 3 * i);
            size_t ai = get_arg_val<uint32_t>(c0 + 3 * i + 1);
            at(kl) = FabricConnectionManager::build_from_args<
                FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(ai);
            flag(kl) = true;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (wanted(i, k, false, nph)) {
                at(get_arg_val<uint32_t>(c0 + 3 * i)).open_finish();
            }
        }
    }
    // the gate (see above). A phase's per-phase fabric connections open INSIDE the gate, after the release:
    // another core may still hold the router through phase k - 1 (one worker a router channel), and the
    // release says every core has finished it.
    uint32_t gate_addr = 0, gate_value = 0, gate_k = 0, gate_nph = 1;
    bool gate_open = true;
    __attribute__((noinline)) void set_gate(uint32_t addr, uint32_t epoch, uint32_t k, uint32_t nph) {
        gate_addr = addr;
        gate_value = gsem_flag_value(epoch, k);
        gate_k = k;
        gate_nph = nph;
        gate_open = false;
    }
    __attribute__((noinline)) void gate() {
        if (!gate_open) {
            gsem_wait_flag(gsem_ptr(gate_addr), gate_value);
            gate_open = true;
            open_for(gate_k, gate_nph);
        }
    }

    // after phase k (before the barrier's done, so the next phase's user of the router finds it free)
    __attribute__((noinline)) void close_for(uint32_t k, uint32_t nph) {
        for (uint32_t i = 0; i < n; ++i) {
            if (!wanted(i, k, true, nph)) {
                continue;
            }
            const uint32_t kl = get_arg_val<uint32_t>(c0 + 3 * i);
            at(kl).close();
            flag(kl) = false;
        }
    }
};
