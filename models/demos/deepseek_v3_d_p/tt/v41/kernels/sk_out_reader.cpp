// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The standalone kernel: the phase kernels/phase/sk_out_reader.hpp at CTO = 0, SEMO = 0, RT0 = 0,
// which is this kernel as it stood before its phase header (its arguments unchanged; the hub reader now reads the index of its connection words after its units).

#include "phase/sk_out_reader.hpp"

void kernel_main() { phase_sk_out_reader<0, 0, 0xFFFFFFFFu>(0); }
