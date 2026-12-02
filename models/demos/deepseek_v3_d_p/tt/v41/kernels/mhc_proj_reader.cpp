// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The standalone kernel: the phase kernels/phase/mhc_proj_reader.hpp at CTO = 0, RT0 = 0,
// which is this kernel as it stood before the phase conversion (its arguments unchanged).

#include "phase/mhc_proj_reader.hpp"

void kernel_main() { phase_mhc_proj_reader<0>(0); }
