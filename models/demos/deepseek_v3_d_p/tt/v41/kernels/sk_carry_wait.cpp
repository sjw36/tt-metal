// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The decode carry's receiver wait (V41_PP4_CARRY=fabric; tt/v41/sk_carry.py): one core a chip
// of the receiving stage, the step's first program. It waits (bounded) until the sender's fused packets have counted
// every unit of the call on its global semaphore ``rx`` (each increment follows its unit's write, flushed), then takes
// the count back (no further increment can come before this stage returns the credit, after its step). On a timeout
// [1, polls] goes into slot 0 of ``status`` and the count is left as it is; else nothing is written there.
//
// compile_time_args = [TensorAccessorArgs(status)...]
// runtime args      = [gsem_rx_addr, units, spin_limit, status_addr]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t gsem_rx_addr = get_arg_val<uint32_t>(0);
    const uint32_t units = get_arg_val<uint32_t>(1);
    const uint32_t spin_limit = get_arg_val<uint32_t>(2);
    const uint32_t status_addr = get_arg_val<uint32_t>(3);
    constexpr auto st_args = TensorAccessorArgs<0>();
    constexpr uint32_t ST_PAGE = 256;

    volatile tt_l1_ptr uint32_t* rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_rx_addr);
    uint32_t spins = 0;
    bool ok = true;
    while (*rx < units) {
        if (++spins > spin_limit) {
            ok = false;
            break;
        }
    }
    if (ok) {
        *rx = 0;
        return;
    }
    DataflowBuffer sb(0);
    sb.reserve_back(1);
    const uint32_t l1 = sb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t i = 0; i < 16; ++i) {
        word[i] = 0;
    }
    word[0] = 1;
    word[1] = spins;
    word[2] = *rx;
    const auto st = TensorAccessor(st_args, status_addr, ST_PAGE);
    noc_async_write(l1, st.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
