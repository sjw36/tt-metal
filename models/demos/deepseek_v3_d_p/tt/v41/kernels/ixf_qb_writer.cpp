// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of V41_IXL=bq (ixf_qb_compute.cpp).
//   RM = 1: the row-major [1, 1, U, H * D] query rows q_rows writes (row u, head h at bytes h * D * 2 of the row), from
//           each unit's untilized no-rope block (NT * 64 bytes a row) and tail block (RT * 64 bytes), rows u < U only;
//   RM = 0: the tiled [1, H, S, D] query nlp_create_qkv_heads lays out (head h, tile row r, tile t at page
//           (h * R + r) * DT + t), from the QDQ's tiles.
//
// compile_time_args = [NT, RT, H, R (tile rows), U, RM, TensorAccessorArgs(out)]
// runtime args      = [out_addr, unit_start, unit_count]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t unit_count = get_arg_val<uint32_t>(2);
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t RT = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t R = get_compile_time_arg_val(3);
    constexpr uint32_t U = get_compile_time_arg_val(4);
    constexpr uint32_t RM = get_compile_time_arg_val(5);
    constexpr auto out_args = TensorAccessorArgs<6>();
    constexpr uint32_t DT = NT + RT;
    constexpr uint32_t cb_qn = 13, cb_qr = 14, cb_rm_nope = 16, cb_rm_tail = 17;
    constexpr uint32_t NOPE_ROW = NT * 32 * 2, TAIL_ROW = RT * 32 * 2;  // bf16 bytes
    constexpr uint32_t HEAD_BYTES = NOPE_ROW + TAIL_ROW;

    const auto out = TensorAccessor(out_args, out_addr);
    Noc noc;
    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        const uint32_t r = u / H;
        const uint32_t h = u - r * H;
        if constexpr (RM) {
            DataflowBuffer nope(cb_rm_nope);
            DataflowBuffer tail(cb_rm_tail);
            nope.wait_front(NT);
            tail.wait_front(RT);
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t user = r * 32 + i;
                if (user >= U) {
                    break;
                }
                noc.async_write(
                    nope, out, NOPE_ROW, {.offset_bytes = i * NOPE_ROW}, {.page_id = user, .offset_bytes = h * HEAD_BYTES});
                noc.async_write(
                    tail,
                    out,
                    TAIL_ROW,
                    {.offset_bytes = i * TAIL_ROW},
                    {.page_id = user, .offset_bytes = h * HEAD_BYTES + NOPE_ROW});
            }
            noc.async_writes_flushed();
            nope.pop_front(NT);
            tail.pop_front(RT);
        } else {
            DataflowBuffer qn(cb_qn);
            DataflowBuffer qr(cb_qr);
            const uint32_t page = get_local_cb_interface(cb_qn).fifo_page_size;
            const uint32_t first = (h * R + r) * DT;
            qn.wait_front(NT);
            qr.wait_front(RT);
            for (uint32_t t = 0; t < NT; ++t) {
                noc.async_write(qn, out, page, {.offset_bytes = t * page}, {.page_id = first + t});
            }
            for (uint32_t t = 0; t < RT; ++t) {
                noc.async_write(qr, out, page, {.offset_bytes = t * page}, {.page_id = first + NT + t});
            }
            noc.async_writes_flushed();
            qn.pop_front(NT);
            qr.pop_front(RT);
        }
    }
    noc.async_write_barrier();
}
