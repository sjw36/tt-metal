// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the q / kv projection chain (tt/v41/sk_attn.py SkQKV; kernels/sk_qkv_reader.cpp has the dataflow).
// Owner p: its partial into the hub's recv[my_pos][p] (the address from cb_info) and PARTS + 1; its row sums of
// squares (every column of cb_stat holds them) as column c of the hub's statistics tile g (q: tiles 0 and 1, columns
// p and p - 32; kv: tile 2, column p - NA), 32 inline writes, then STATS + 1; its normalized tile to qr[p] or
// kv[p - NA]; for p < NA its QDQ'd tile into the hub's cb_xb[p] and QR + 1. Every core: its wq_b columns to q[j].
//
// compile_time_args = [cb_part, cb_stat, cb_n, cb_q8, cb_qo, cb_a, cb_xb, cb_info, X_TILE, NA, NP, TP,
//                      TensorAccessorArgs(qr, kv, q)...]
// runtime args      = [qr, kv, q addresses, hub_nx, hub_ny, p (0xFFFF: none), my_pos, n_q, j * n_q]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t SEM_PARTS = 2, SEM_STATS = 3, SEM_QR = 4;
constexpr uint32_t SK_NO_COL = 0xFFFF;

void kernel_main() {
    const uint32_t qr_addr = get_arg_val<uint32_t>(0);
    const uint32_t kv_addr = get_arg_val<uint32_t>(1);
    const uint32_t q_addr = get_arg_val<uint32_t>(2);
    const uint32_t hub_nx = get_arg_val<uint32_t>(3);
    const uint32_t hub_ny = get_arg_val<uint32_t>(4);
    const uint32_t p = get_arg_val<uint32_t>(5);
    const uint32_t my_pos = get_arg_val<uint32_t>(6);
    const uint32_t n_q = get_arg_val<uint32_t>(7);
    constexpr uint32_t UNITS = 8;

    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_stat = get_compile_time_arg_val(1);
    constexpr uint32_t cb_n = get_compile_time_arg_val(2);
    constexpr uint32_t cb_q8 = get_compile_time_arg_val(3);
    constexpr uint32_t cb_qo = get_compile_time_arg_val(4);
    constexpr uint32_t cb_a = get_compile_time_arg_val(5);
    constexpr uint32_t cb_xb = get_compile_time_arg_val(6);
    constexpr uint32_t cb_info = get_compile_time_arg_val(7);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(8);
    constexpr uint32_t NA = get_compile_time_arg_val(9);
    constexpr uint32_t NP = get_compile_time_arg_val(10);
    constexpr uint32_t TP = get_compile_time_arg_val(11);
    constexpr auto qr_args = TensorAccessorArgs<12>();
    constexpr auto kv_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr uint32_t F_TILE = 4096;

    const auto qr = TensorAccessor(qr_args, qr_addr, X_TILE);
    const auto kv = TensorAccessor(kv_args, kv_addr, X_TILE);
    const auto q = TensorAccessor(q_args, q_addr, X_TILE);
    DataflowBuffer part(cb_part), stat(cb_stat), nb(cb_n), q8(cb_q8), qo(cb_qo), abuf(cb_a), xbb(cb_xb), info(cb_info);

    if (p != SK_NO_COL) {
        part.wait_front(1);  // after the row (GO >= 1), so cb_info holds the hub's receive buffer
        const uint32_t recv = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info.get_write_ptr());
        noc_async_write(
            part.get_read_ptr(), get_noc_addr(hub_nx, hub_ny, recv + (my_pos * NP + p) * X_TILE), X_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_nx, hub_ny, get_semaphore(SEM_PARTS)), 1);
        part.pop_front(1);

        stat.wait_front(1);
        const uint32_t g = p < 32 ? 0 : (p < NA ? 1 : 2);
        const uint32_t c = p < 32 ? p : (p < NA ? p - 32 : p - NA);
        const uint32_t src = stat.get_read_ptr();
        const uint32_t dst = abuf.get_write_ptr() + g * F_TILE;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t off = (((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + (c % 16)) * 4;
            noc_inline_dw_write(
                get_noc_addr(hub_nx, hub_ny, dst + off), *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + off));
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_nx, hub_ny, get_semaphore(SEM_STATS)), 1);
        stat.pop_front(1);

        nb.wait_front(1);
        noc_async_write(nb.get_read_ptr(), p < NA ? qr.get_noc_addr(p) : kv.get_noc_addr(p - NA), X_TILE);
        noc_async_write_barrier();
        nb.pop_front(1);

        if (p < NA) {
            q8.wait_front(1);
            noc_async_write(q8.get_read_ptr(), get_noc_addr(hub_nx, hub_ny, xbb.get_write_ptr() + p * X_TILE), X_TILE);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hub_nx, hub_ny, get_semaphore(SEM_QR)), 1);
            q8.pop_front(1);
        }
    }
    for (uint32_t u = 0; u < n_q; ++u) {
        const uint32_t j = get_arg_val<uint32_t>(UNITS + u);
        qo.wait_front(1);
        noc_async_write(qo.get_read_ptr(), q.get_noc_addr(j), X_TILE);
        noc_async_write_barrier();
        qo.pop_front(1);
    }
    (void)TP;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
