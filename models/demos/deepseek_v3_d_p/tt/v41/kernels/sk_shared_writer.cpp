// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The standalone kernel: the phase kernels/phase/sk_shared_writer.hpp at CTO = 0, SEMO = 0, RT0 = 0,
// which is this kernel as it stood before its phase header (its arguments unchanged; the shared semaphore ids 0 to 5 on its own cores).

#include "phase/sk_shared_writer.hpp"

void kernel_main() { phase_sk_shared_writer<0, 0>(0); }
