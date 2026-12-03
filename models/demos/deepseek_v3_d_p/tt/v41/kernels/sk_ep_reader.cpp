// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The standalone kernel: the phase kernels/phase/sk_ep_reader.hpp at CTO = 0, SEMO = 0, RT0 = 0,
// which is this kernel as it stood before its phase header (its arguments unchanged; the x hub's reader now reads the index of its connection words at the word after its arguments, which the Python appends).

#include "phase/sk_ep_reader.hpp"

void kernel_main() { phase_sk_ep_reader<0, 0>(0); }
