// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The standalone kernel: the phase kernels/phase/sk_topk_dm.hpp at CTO = 0, SEMO = 0, RT0 = 0,
// which is this kernel as it stood before its phase header (its arguments unchanged).

#include "phase/sk_topk_dm.hpp"

void kernel_main() { phase_sk_topk_dm<0, 0, 0xFFFFFFFFu>(0); }
