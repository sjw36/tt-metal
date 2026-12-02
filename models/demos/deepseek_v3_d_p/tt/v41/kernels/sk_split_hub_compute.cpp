// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The standalone kernel: the phase kernels/phase/sk_split_hub_compute.hpp at CTO = 0, RT0 = 0,
// which is this kernel as it stood before its phase header (its arguments unchanged).

#include "phase/sk_split_hub_compute.hpp"

void kernel_main() { phase_sk_split_hub_compute<0>(0); }
