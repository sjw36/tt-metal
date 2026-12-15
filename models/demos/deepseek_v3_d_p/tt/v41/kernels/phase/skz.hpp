// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Device-profiler zones in SkSplit's kernels (tt/v41/sk_mhc.py, V41_SKZ). SKZ(name) is a
// DeviceZoneScopedN zone to the end of the enclosing block, and SKZ_ONLY(...) code that exists only for a zone (a CB
// wait taken out of a helper so that it can be timed alone), both under -DSKZ_ZONES; without it (the baseline) both
// are nothing, so the kernels compile to the baseline's code.
#pragma once
#if defined(SKZ_ZONES)
#include "tools/profiler/kernel_profiler.hpp"
#define SKZ(name) DeviceZoneScopedN(name)
#define SKZ_ONLY(...) __VA_ARGS__
#else
#define SKZ(name)
#define SKZ_ONLY(...)
#endif
