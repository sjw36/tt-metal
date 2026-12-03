// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The standalone kernel: the phase kernels/phase/sk_ep_compute.hpp at CTO = 0, RT0 = 0,
// which is this kernel as it stood before its phase header (its arguments unchanged; the matmuls at the kernel's MATH_FIDELITY through FID, as before).

#include "phase/sk_ep_compute.hpp"

// MATH_FIDELITY (the kernel's, chlkc_descriptors.h) is declared on the math and pack threads only; FID selects the math
// thread's LLK templates (kernels/phase/sk_mm_fid.hpp), so the unpack thread takes the default, the same code there.
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_PACK)
void kernel_main() { phase_sk_ep_compute<0, MATH_FIDELITY>(0); }
#else
void kernel_main() { phase_sk_ep_compute<0>(0); }
#endif
