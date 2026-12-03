// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The standalone kernel: the phase kernels/phase/sk_tail_reader.hpp at CTO = 0, SEMO = 0, RT0 = 0,
// which is this kernel as it stood before its phase header (its arguments unchanged).

#include "phase/sk_tail_reader.hpp"

void kernel_main() { phase_sk_tail_reader<0, 0>(0); }
