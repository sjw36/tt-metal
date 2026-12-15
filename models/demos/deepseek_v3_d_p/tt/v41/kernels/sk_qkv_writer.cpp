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
//                      TensorAccessorArgs(qr, kv, q)..., KVW, cb_k8, cb_ring, cb_exp, cb_line, NK, K8_TILE,
//                      TensorAccessorArgs(pool, ring)...]
// runtime args      = [qr, kv, q addresses, hub_nx, hub_ny, p (0xFFFF: none), my_pos, n_q, j * n_q,
//                      (KVW) pool, ring addresses, dst_base, stride, users, gatherer nx, ny, ring bytes]
//
// KVW (V41_SK_ATTN=...,kvw): kv owner c = p - NA holds dims 32 c ..
// 32 c + 31 of every user as one bfloat8_b tile (cb_k8). For user u < users whose ring index is not the sentinel,
// pool row r = dst_base + u * stride + ring[u] (BFP8_ROWS: tile r / 2, half h = r % 2; scatter_rows.cpp mode 3) takes
// the owner's two 16-byte mantissa rows (face (u / 16) * 2 + f, row u % 16) at 64 + 512 h + 256 f + 16 c: two DRAM
// writes. The exponent bytes are single bytes of the row's 32-byte line at 32 h + 16 f + c, so each owner sends its
// tile's 64 exponent bytes to the gatherer (the kv owner of column 0), which builds each user's line and writes it.
// Every byte written for user u comes from row u of the owners' tiles: no other row is read.
//
// V41_KV_REGROUP defined (tt/v41/cache.py KV_REGROUP): the half-tile is regrouped, row i
// = dims 16 i .. 16 i + 15, then 256 + 16 i .. 256 + 16 i + 15, so owner c's face-f piece (dims 32 c + 16 f .., the
// 16-dim group 2 c + f) is face c / 8, row 2 (c % 8) + f of the half: its mantissas at 64 + 512 h + 32 c + 16 f and its
// exponent byte at 32 h + 2 c + f. The same bytes as pool.to_bfp8_rows(regroup=True) writes.
//
// V41_SAC_KVW16 defined (V41_SK_ATTN=...,kvw16): the pool is BF16_RM (L0
// and L1), one row a page of NK * 64 bytes (K8_TILE), and cb_k8 holds the owner's QDQ'd tile packed bf16. For user u <
// users whose ring index is not the sentinel, pool row r = dst_base + u * stride + ring[u] takes the owner's two 32-byte
// face rows (face (u / 16) * 2 + f, row u % 16) at 64 c + 32 f: two DRAM writes, no exponent bytes and no gatherer.
// Never with V41_KV_REGROUP (bf16 rows have no exponent groups). The same bytes as the baseline's _rope, fp8_qdq,
// to_layout and scatter_rows write (the QDQ'd values are exact in bf16).
//
// V41_SAC_XROWS defined (V41_SK_ATTN=...,xrows): compile_time_args go on
// with [cb_xr, W, C, TensorAccessorArgs(window, compressed, out)..., XP] and the runtime args with [has_row, u, window,
// compressed, out addresses, base, stride, users] after the kvw ones. A core with a row (one with no projection column)
// writes, at the start, row u of the layer's sparse_sdpa index rows exactly as kernels/index_rows_fused.cpp does:
//   out[u, j] = window[u, j] (j < W); out[u, W + j] = comp[u, j] == SENTINEL ? SENTINEL : comp[u, j] + base +
//   min(u, users - 1) * stride (j < C).
// XP (V41_POOL_SPLIT=...,xrows): j in place of comp[u, j], as
// index_rows_fused.cpp's POSITIONAL (the staged rows' positions).
//
// V41_DNW_WQB defined (V41_DNW=qkv: 1, qkv.n: 2):
// this writer reads its core's wq_b blocks (every core with units, or under 2 those with no
// projection column) into the reader's cb_w ring slots (after the projection column's NBK blocks on an owner), exactly
// sk_qkv_reader.cpp's issue_wqb on this RISC's NoC, issued after the xrows row (its plain barrier) and waited on trid 7
// once the core's hand-offs to the hub are done; then it sets the flag word (gsem_rx's on this core) the reader waits
// for. compile_time_args at V41_DNW_CTO: [cb_w, NBK, NBB, BLK, NQ, W_TILE, TensorAccessorArgs(wq_b)...]; runtime args
// [wq_b address, flag address] at UNITS + n_q + V41_DNW_RTX.
// V41_L1R_DEADW_QR / V41_L1R_DEADW_KV defined (V41_L1R_DEADW): an owner's
// normalized tile is popped without its write to qr (p < NA) or kv (p >= NA): the layer has no reader of that output.
// The hub hand-off (q8, QR + 1) and the KVW epilogue are unchanged.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t SEM_PARTS = 2, SEM_STATS = 3, SEM_QR = 4, SEM_KEXP = 5;
constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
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
    constexpr uint32_t KOFF = q_args.next_compile_time_args_offset();
    constexpr uint32_t KVW = get_compile_time_arg_val(KOFF);
    constexpr uint32_t cb_k8 = get_compile_time_arg_val(KOFF + 1);
    constexpr uint32_t cb_ring = get_compile_time_arg_val(KOFF + 2);
    constexpr uint32_t cb_exp = get_compile_time_arg_val(KOFF + 3);
    constexpr uint32_t cb_line = get_compile_time_arg_val(KOFF + 4);
    constexpr uint32_t NK = get_compile_time_arg_val(KOFF + 5);
    constexpr uint32_t K8_TILE = get_compile_time_arg_val(KOFF + 6);
    constexpr auto pool_args = TensorAccessorArgs<KOFF + 7>();
    constexpr auto ring_args = TensorAccessorArgs<pool_args.next_compile_time_args_offset()>();

#ifdef V41_SAC_XROWS
    {
        constexpr uint32_t XOFF = ring_args.next_compile_time_args_offset();
        constexpr uint32_t cb_xr = get_compile_time_arg_val(XOFF);
        constexpr uint32_t XW = get_compile_time_arg_val(XOFF + 1);
        constexpr uint32_t XC = get_compile_time_arg_val(XOFF + 2);
        constexpr auto win_args = TensorAccessorArgs<XOFF + 3>();
        constexpr auto cmp_args = TensorAccessorArgs<win_args.next_compile_time_args_offset()>();
        constexpr auto xro_args = TensorAccessorArgs<cmp_args.next_compile_time_args_offset()>();
        // V41_POOL_SPLIT=...,xrows: index_rows_fused.cpp's POSITIONAL
        constexpr uint32_t XP = get_compile_time_arg_val(xro_args.next_compile_time_args_offset());
        static_assert((XW * 4) % 64 == 0, "the compressed part starts 64-byte aligned in L1");
        const uint32_t xa = UNITS + n_q + (KVW ? 8 : 0);
        if (get_arg_val<uint32_t>(xa) != 0) {
            const uint32_t u = get_arg_val<uint32_t>(xa + 1);
            const auto win = TensorAccessor(win_args, get_arg_val<uint32_t>(xa + 2));
            const auto cmp = TensorAccessor(cmp_args, get_arg_val<uint32_t>(xa + 3));
            const auto xro = TensorAccessor(xro_args, get_arg_val<uint32_t>(xa + 4));
            const uint32_t base = get_arg_val<uint32_t>(xa + 5);
            const uint32_t stride = get_arg_val<uint32_t>(xa + 6);
            const uint32_t users = get_arg_val<uint32_t>(xa + 7);
            DataflowBuffer xs(cb_xr);
            const uint32_t row_l1 = (xs.get_write_ptr() + 63) & ~63u;  // one output row, (W + C) * 4 bytes
            volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1);
            noc_async_read(win.get_noc_addr(u, 0), row_l1, XW * 4);
            noc_async_read(cmp.get_noc_addr(u, 0), row_l1 + XW * 4, XC * 4);
            noc_async_read_barrier();
            const uint32_t off = base + (u < users ? u : users - 1) * stride;
            for (uint32_t j = XW; j < XW + XC; ++j) {
                const uint32_t v = row[j];
                row[j] = v == SENTINEL ? SENTINEL : (XP ? j - XW : v) + off;
            }
            noc_async_write(row_l1, xro.get_noc_addr(u, 0), (XW + XC) * 4);
            noc_async_write_barrier();
        }
    }
#endif

#ifdef V41_DNW_WQB
    constexpr uint32_t DNW_TRID = 7;
    const bool dnw_mine = n_q > 0 && (V41_DNW_WQB == 1 || p == SK_NO_COL);
    uint32_t dnw_flag = 0;
    if (dnw_mine) {  // sk_qkv_reader.cpp's issue_wqb, on this RISC
        constexpr uint32_t D = V41_DNW_CTO;
        constexpr uint32_t cb_w = get_compile_time_arg_val(D + 0);
        constexpr uint32_t NBK = get_compile_time_arg_val(D + 1);
        constexpr uint32_t NBB = get_compile_time_arg_val(D + 2);
        constexpr uint32_t BLK = get_compile_time_arg_val(D + 3);
        constexpr uint32_t NQ = get_compile_time_arg_val(D + 4);
        constexpr uint32_t W_TILE = get_compile_time_arg_val(D + 5);
        constexpr auto wb_args = TensorAccessorArgs<D + 6>();
        const uint32_t ra = UNITS + n_q + V41_DNW_RTX;
        const auto wb = TensorAccessor(wb_args, get_arg_val<uint32_t>(ra), W_TILE);
        dnw_flag = get_arg_val<uint32_t>(ra + 1);
        const uint32_t w_l1 = DataflowBuffer(cb_w).get_write_ptr();  // the ring's base: no push or pop before this
        uint32_t slot = p != SK_NO_COL ? NBK : 0;
        noc_async_read_set_trid(DNW_TRID);
        for (uint32_t u = 0; u < n_q; ++u) {
            const uint32_t j = get_arg_val<uint32_t>(UNITS + u);
            for (uint32_t b = 0; b < NBB; ++b, ++slot) {
                for (uint32_t t = 0; t < BLK; ++t) {
                    noc_async_read(wb.get_noc_addr((b * BLK + t) * NQ + j), w_l1 + (slot * BLK + t) * W_TILE, W_TILE);
                }
            }
        }
        noc_async_read_set_trid(0);
    }
    auto dnw_done = [&]() {
        if (dnw_mine) {
            noc_async_read_barrier_with_trid(DNW_TRID);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dnw_flag) = 1;
        }
    };
#else
    auto dnw_done = []() {};
#endif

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
#if defined(V41_L1R_DEADW_QR) || defined(V41_L1R_DEADW_KV)
#ifdef V41_L1R_DEADW_QR
        constexpr bool drop_qr = true;
#else
        constexpr bool drop_qr = false;
#endif
#ifdef V41_L1R_DEADW_KV
        constexpr bool drop_kv = true;
#else
        constexpr bool drop_kv = false;
#endif
        if (!(p < NA ? drop_qr : drop_kv)) {
            noc_async_write(nb.get_read_ptr(), p < NA ? qr.get_noc_addr(p) : kv.get_noc_addr(p - NA), X_TILE);
            noc_async_write_barrier();
        }
#else
        noc_async_write(nb.get_read_ptr(), p < NA ? qr.get_noc_addr(p) : kv.get_noc_addr(p - NA), X_TILE);
        noc_async_write_barrier();
#endif
        nb.pop_front(1);

        if (p < NA) {
            q8.wait_front(1);
            noc_async_write(q8.get_read_ptr(), get_noc_addr(hub_nx, hub_ny, xbb.get_write_ptr() + p * X_TILE), X_TILE);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hub_nx, hub_ny, get_semaphore(SEM_QR)), 1);
            q8.pop_front(1);
        }
    }
    dnw_done();  // before the kvw epilogue's plain read barrier
    if constexpr (KVW) {
        if (p != SK_NO_COL && p >= NA) {
            static_assert(NK == 16, "a 512-wide kv row: 16 owners, one exponent byte each a face row");
            const uint32_t c = p - NA;
            const uint32_t a = UNITS + n_q;
            const auto pool = TensorAccessor(pool_args, get_arg_val<uint32_t>(a), K8_TILE);
            const uint32_t ring_addr = get_arg_val<uint32_t>(a + 1);
            const uint32_t dst_base = get_arg_val<uint32_t>(a + 2);
            const uint32_t stride = get_arg_val<uint32_t>(a + 3);
            const uint32_t users = get_arg_val<uint32_t>(a + 4);
            const uint32_t g_nx = get_arg_val<uint32_t>(a + 5);
            const uint32_t g_ny = get_arg_val<uint32_t>(a + 6);
            const uint32_t ring_bytes = get_arg_val<uint32_t>(a + 7);
            const auto ring = TensorAccessor(ring_args, ring_addr, ring_bytes);
            DataflowBuffer rb(cb_ring), k8(cb_k8), ex(cb_exp), ln(cb_line);
            rb.reserve_back(1);
            noc_async_read(ring.get_noc_addr(0), rb.get_write_ptr(), ring_bytes);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb.get_write_ptr());
#ifdef V41_SAC_KVW16
#ifdef V41_KV_REGROUP
#error "V41_SAC_KVW16 writes bf16 rows: no regroup"
#endif
            static_assert(K8_TILE == NK * 64, "kvw16: the pool's page is one bf16 row");
            (void)g_nx;
            (void)g_ny;
            (void)ex;
            (void)ln;
            k8.wait_front(1);
            const uint32_t t16 = k8.get_read_ptr();
            for (uint32_t u = 0; u < users; ++u) {
                const uint32_t target = idx[u];
                if (target == SENTINEL) {
                    continue;
                }
                const uint32_t r = dst_base + u * stride + target;
                const uint32_t src = t16 + ((u >> 4) * 2) * 512 + (u & 15u) * 32;
                noc_async_write(src, pool.get_noc_addr(r, c * 64), 32);
                noc_async_write(src + 512, pool.get_noc_addr(r, c * 64 + 32), 32);
            }
            noc_async_write_barrier();
            k8.pop_front(1);
#else
            k8.wait_front(1);
            const uint32_t t = k8.get_read_ptr();
            noc_async_write(t, get_noc_addr(g_nx, g_ny, ex.get_write_ptr() + c * 64), 64);
            for (uint32_t u = 0; u < users; ++u) {
                const uint32_t target = idx[u];
                if (target == SENTINEL) {
                    continue;
                }
                const uint32_t r = dst_base + u * stride + target;
                const uint32_t src = t + 64 + ((u >> 4) * 2) * 256 + (u & 15u) * 16;
#ifdef V41_KV_REGROUP
                const uint32_t off = 64 + (r & 1u) * 512 + c * 32;
                noc_async_write(src, pool.get_noc_addr(r >> 1, off), 16);
                noc_async_write(src + 256, pool.get_noc_addr(r >> 1, off + 16), 16);
#else
                const uint32_t off = 64 + (r & 1u) * 512 + c * 16;
                noc_async_write(src, pool.get_noc_addr(r >> 1, off), 16);
                noc_async_write(src + 256, pool.get_noc_addr(r >> 1, off + 256), 16);
#endif
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(g_nx, g_ny, get_semaphore(SEM_KEXP)), 1);
            k8.pop_front(1);
            if (c == 0) {  // the gatherer: each user's 32-byte exponent line
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_KEXP)), NK);
                ln.reserve_back(1);
                volatile tt_l1_ptr uint8_t* e = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(ex.get_write_ptr());
                volatile tt_l1_ptr uint8_t* l = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(ln.get_write_ptr());
                for (uint32_t u = 0; u < users; ++u) {
                    const uint32_t target = idx[u];
                    if (target == SENTINEL) {
                        continue;
                    }
                    const uint32_t r = dst_base + u * stride + target;
                    const uint32_t face = (u >> 4) * 2, row = u & 15u;
                    for (uint32_t f = 0; f < 2; ++f) {
                        for (uint32_t k = 0; k < NK; ++k) {
#ifdef V41_KV_REGROUP
                            l[u * 32 + 2 * k + f] = e[k * 64 + (face + f) * 16 + row];
#else
                            l[u * 32 + f * 16 + k] = e[k * 64 + (face + f) * 16 + row];
#endif
                        }
                    }
                    noc_async_write(ln.get_write_ptr() + u * 32, pool.get_noc_addr(r >> 1, (r & 1u) * 32), 32);
                }
                noc_async_write_barrier();
            }
#endif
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
