// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the decode router's top-k (tt/v41/sk_moe.py SkTopk), replacing
// moe_grouped_topk (one expert group) on the 64-row MoE tile whose rows 32 to 63 repeat 0 to 31. Three roles:
//
// * column core n (NC of them): reads logits tile (0, n) and bias tile (0, n) for the compute kernel, which leaves
//   the unbiased scores in cb_u and the biased keys in cb_b (fp32); its writer (sk_topk_sig.cpp) then counts
//   SEM_COL up on every row core.
// * row core r (32): once all NC column tiles are in, reads row r of every column core's cb_u and cb_b (two 64-byte
//   face rows a tile), takes the top K of the keys truncated to TF32 (moe_grouped_topk's sort keys, unpacked
//   through SrcA), ties to the lower expert index (its stable engine), weights the unbiased scores
//   w = s / (sum + 1e-20) * ROUTE_SCALE in fp32, rounds them to bf16 and writes the row (K bf16 weights, K uint16
//   indices) into the out core's staging areas, then counts SEM_ROW up there.
// * the out core: once the 32 rows are in, writes the weights row-major (row p from staging row p % 32) and the
//   two uint16 index tiles, a row past the padding config's real count (right padding) given the sentinel E.
//
// With ROUTE (SkRoute, V41_SK_MOE=route) the out core also does replica_route.cpp's work (tt/v41/expert_replica.py,
// the EP MoE): it sends its slot-id tiles to the out core of the column's other SP chip over the fabric (a ready
// handshake on gsem_ready, the data, then gsem_rx), and on the two chips' tiles computes the replica choice, the
// virtual index tiles and the totals / region / offsets pages, exactly as that kernel does.
//
// compile_time_args = [cb_l, cb_bias, cb_u, cb_b, cb_stage, cb_tiles, NC, K, E, ROUTE_SCALE bits, ROWS,
//                      TensorAccessorArgs(logits, bias, weights, indices, padding)...]
// runtime args      = [role (0 col, 1 row, 2 out, 3 idle), n or r, logits, bias, weights, indices, padding (0:
//                      none), out_nx, out_ny, col noc x * NC, col noc y * NC]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t SEM_COL = 0, SEM_ROW = 1;

static inline uint32_t key_of(uint32_t bits) {
    const uint32_t t = bits & 0xFFFFE000u;  // TF32
    return (t & 0x80000000u) ? ~t : (t | 0x80000000u);
}

static inline float as_float(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = u;
    return v.f;
}

static inline uint32_t as_bits(float f) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    return v.u;
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t idx = get_arg_val<uint32_t>(1);
    const uint32_t logits_addr = get_arg_val<uint32_t>(2);
    const uint32_t bias_addr = get_arg_val<uint32_t>(3);
    const uint32_t weights_addr = get_arg_val<uint32_t>(4);
    const uint32_t indices_addr = get_arg_val<uint32_t>(5);
    const uint32_t padding_addr = get_arg_val<uint32_t>(6);
    const uint32_t out_nx = get_arg_val<uint32_t>(7);
    const uint32_t out_ny = get_arg_val<uint32_t>(8);
    constexpr uint32_t COLS = 9;

    constexpr uint32_t cb_l = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(1);
    constexpr uint32_t cb_u = get_compile_time_arg_val(2);
    constexpr uint32_t cb_b = get_compile_time_arg_val(3);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(4);
    constexpr uint32_t cb_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t NC = get_compile_time_arg_val(6);
    constexpr uint32_t K = get_compile_time_arg_val(7);
    constexpr uint32_t E = get_compile_time_arg_val(8);
    constexpr uint32_t ROUTE_SCALE = get_compile_time_arg_val(9);
    constexpr uint32_t ROWS = get_compile_time_arg_val(10);  // the MoE tile's rows (64): rows 32.. repeat 0..
    constexpr auto logits_args = TensorAccessorArgs<11>();
    constexpr auto bias_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto weights_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    constexpr auto indices_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
    constexpr auto padding_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    constexpr uint32_t RC = padding_args.next_compile_time_args_offset();
    constexpr uint32_t ROUTE = get_compile_time_arg_val(RC);
    constexpr uint32_t cb_route = get_compile_time_arg_val(RC + 1);
    constexpr uint32_t EV = get_compile_time_arg_val(RC + 2);
    constexpr uint32_t EPCV = get_compile_time_arg_val(RC + 3);
    constexpr uint32_t CHIPS = get_compile_time_arg_val(RC + 4);
    constexpr uint32_t MASK_BYTES = get_compile_time_arg_val(RC + 5);
    constexpr uint32_t PAYLOAD = get_compile_time_arg_val(RC + 6);
    constexpr auto vout_args = TensorAccessorArgs<RC + 7>();
    constexpr auto offsets_args = TensorAccessorArgs<vout_args.next_compile_time_args_offset()>();
    constexpr auto totals_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto region_args = TensorAccessorArgs<totals_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<region_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr uint32_t H = 2, TPC = ROWS / 32;
    // 0: none; else a DRAM page (bank 0) for the out core's phase timestamps (V41_SK_TOPK_TIMERS=1)
    constexpr uint32_t TIMER_ADDR = get_compile_time_arg_val(mask_args.next_compile_time_args_offset());
    uint32_t ts[12] = {0};
    uint32_t nts = 0;
    auto stamp = [&]() {
        if constexpr (TIMER_ADDR != 0) {
            if (nts < 12) {
                ts[nts++] = get_timestamp_32b();
            }
        }
    };
    constexpr uint32_t F_TILE = 4096, X_TILE = 2048, U16_TILE = 2048;
    static_assert(K <= 16, "a staging row is 32 bytes of weights and 32 of indices");
    static_assert(NC * 32 == E, "the column tiles cover the experts");

    if (role == 0) {  // a column core
        const auto logits = TensorAccessor(logits_args, logits_addr, X_TILE);
        const auto bias = TensorAccessor(bias_args, bias_addr, X_TILE);
        DataflowBuffer lb(cb_l), bb(cb_bias);
        lb.reserve_back(1);
        bb.reserve_back(1);
        noc_async_read(logits.get_noc_addr(idx), lb.get_write_ptr(), X_TILE);
        noc_async_read(bias.get_noc_addr(idx), bb.get_write_ptr(), X_TILE);
        noc_async_read_barrier();
        lb.push_back(1);
        bb.push_back(1);
        return;
    }
    DataflowBuffer stage(cb_stage);
    // staging on the out core, a 64-byte row each of the 32: weights at byte 0, indices at byte 32
    const uint32_t stage_l1 = stage.get_write_ptr();
    uint32_t num_real = 0xFFFFFFFFu;
    auto read_padding = [&]() {
        if (padding_addr != 0) {
            const auto padding = TensorAccessor(padding_args, padding_addr);
            DataflowBuffer tl(cb_tiles);
            const uint32_t scratch = tl.get_write_ptr() + 2 * U16_TILE;
            noc_async_read(padding.get_noc_addr(0), scratch, 8);
            noc_async_read_barrier();
            num_real = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[0];
        }
    };

    if (role == 1) {  // row core r
        const uint32_t r = idx;
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_COL)), NC);
        DataflowBuffer ub(cb_u), kb(cb_b), tl(cb_tiles);
        const uint32_t u_l1 = ub.get_write_ptr(), b_l1 = kb.get_write_ptr();  // the same on every core
        const uint32_t row_u = tl.get_write_ptr(), row_b = row_u + E * 4;
        const uint32_t f0 = (r >> 4) * 2, off = (r & 15) * 64;
        for (uint32_t n = 0; n < NC; ++n) {
            const uint32_t cx = get_arg_val<uint32_t>(COLS + n), cy = get_arg_val<uint32_t>(COLS + NC + n);
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t src = (f0 + h) * 1024 + off;
                noc_async_read(get_noc_addr(cx, cy, u_l1 + src), row_u + (n * 32 + h * 16) * 4, 64);
                noc_async_read(get_noc_addr(cx, cy, b_l1 + src), row_b + (n * 32 + h * 16) * 4, 64);
            }
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* su = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_u);
        volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_b);
        uint32_t best_k[K], best_i[K];
        for (uint32_t j = 0; j < K; ++j) {
            best_k[j] = 0;
            best_i[j] = E;
        }
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t k = key_of(sb[e]);
            if (best_i[K - 1] != E && k <= best_k[K - 1]) {
                continue;
            }
            uint32_t j = K - 1;
            while (j > 0 && (best_i[j - 1] == E || k > best_k[j - 1])) {
                best_k[j] = best_k[j - 1];
                best_i[j] = best_i[j - 1];
                --j;
            }
            best_k[j] = k;
            best_i[j] = e;
        }
        float s[K];
        float sum = 0.0f;
        for (uint32_t j = 0; j < K; ++j) {
            s[j] = as_float(su[best_i[j]]);
            sum += s[j];
        }
        const float scale = as_float(ROUTE_SCALE);
        const float denom = sum + 1e-20f;
        volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_u);  // reused
        for (uint32_t j = 0; j < 32; ++j) {
            row[j] = 0;
        }
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t w = as_bits((s[j] / denom) * scale);
            row[j] = (uint16_t)((w + 0x7FFFu + ((w >> 16) & 1u)) >> 16);  // round to nearest even
            row[16 + j] = (uint16_t)best_i[j];
        }
        const uint64_t dst = get_noc_addr(out_nx, out_ny, stage_l1 + r * 64);
        noc_async_write(row_u, dst, 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(out_nx, out_ny, get_semaphore(SEM_ROW)), 1);
        noc_async_atomic_barrier();
        return;
    }
    if (role != 2) {
        return;
    }
    // the out core
    stamp();  // 0 start
    read_padding();
    DataflowBuffer tl(cb_tiles), rt(cb_route);
    constexpr uint32_t RA = COLS + 2 * NC;  // the route arguments
    const uint32_t my_rank = ROUTE ? get_arg_val<uint32_t>(RA + 6) : 0;
    const uint32_t route_l1 = (rt.get_write_ptr() + 63) & ~63u;
    const uint32_t tiles = ROUTE ? route_l1 + my_rank * TPC * U16_TILE : tl.get_write_ptr();
    // the fabric to the SP peer, opened early (route only)
    FabricConnectionManager fabric;
    volatile PACKET_HEADER_TYPE* hdr = nullptr;
    volatile PACKET_HEADER_TYPE* hdr_sem = nullptr;
    uint32_t peer_chip = 0, peer_mesh = 0, peer_fwd = 0, gready = 0, grx = 0, me_x = 0, me_y = 0;
    if constexpr (ROUTE) {
        peer_chip = get_arg_val<uint32_t>(RA + 7);
        peer_mesh = get_arg_val<uint32_t>(RA + 8);
        peer_fwd = get_arg_val<uint32_t>(RA + 9);
        gready = get_arg_val<uint32_t>(RA + 10);
        grx = get_arg_val<uint32_t>(RA + 11);
        me_x = get_arg_val<uint32_t>(RA + 12);
        me_y = get_arg_val<uint32_t>(RA + 13);
        size_t arg_idx = RA + 14;
        fabric = FabricConnectionManager::build_from_args<
            FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
        const uint32_t h0 = tl.get_write_ptr() + 2 * U16_TILE + 64;  // two header slots past the scratch
        constexpr uint32_t HSZ = (sizeof(PACKET_HEADER_TYPE) + 63) & ~63u;
        hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0);
        hdr_sem = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(h0 + HSZ);
        fabric.open_finish();
    }
    auto send = [&](uint32_t src, uint64_t dst_noc, uint32_t size, bool sem) {
        auto& conn = peer_fwd ? fabric.get_forward_connection() : fabric.get_backward_connection();
        volatile PACKET_HEADER_TYPE* h = sem ? hdr_sem : hdr;
        fabric_set_unicast_route(h, peer_chip, peer_mesh);
        if (sem) {
            h->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{dst_noc, 1});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        } else {
            h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, size);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src, size);
            conn.send_payload_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        }
    };
    if constexpr (ROUTE) {
        send(0, safe_get_noc_addr(me_x, me_y, gready, 0), 0, true);  // ready (the peer's out core is this core)
    }
    const uint64_t zeros = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < 2 * U16_TILE; o += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, tiles + o, MEM_ZEROS_SIZE < 2 * U16_TILE - o ? MEM_ZEROS_SIZE : 2 * U16_TILE - o);
    }
    noc_async_read_barrier();
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW)), 32);
    stamp();  // 1 the rows in
    const auto weights = TensorAccessor(weights_args, weights_addr);
    const auto indices = TensorAccessor(indices_args, indices_addr, U16_TILE);
    volatile tt_l1_ptr uint16_t* st = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage_l1);
    volatile tt_l1_ptr uint16_t* ti = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles);
    for (uint32_t p = 0; p < ROWS; ++p) {
        const uint32_t r = p & 31;
        noc_async_write(stage_l1 + r * 64, weights.get_noc_addr(p), K * 2);
        const bool real = p < num_real;
        volatile tt_l1_ptr uint16_t* d = ti + (p >> 5) * (U16_TILE / 2) + ((r >> 4) * 2) * 256 + (r & 15) * 16;
        for (uint32_t j = 0; j < K; ++j) {
            d[j] = real ? st[r * 32 + 16 + j] : (uint16_t)E;
        }
    }
    for (uint32_t t = 0; t < ROWS / 32; ++t) {
        noc_async_write(tiles + t * U16_TILE, indices.get_noc_addr(t), U16_TILE);
    }
    noc_async_write_barrier();
    if constexpr (!ROUTE) {
        return;
    } else {
        // the exchange: this chip's slot tiles into the peer's area at slot my_rank, then the peer's in
        volatile tt_l1_ptr uint32_t* gr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gready);
        volatile tt_l1_ptr uint32_t* gx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(grx);
        stamp();  // 2 the slot tiles written
        noc_semaphore_wait_min(gr, 1);
        stamp();  // 3 the peer ready
        noc_semaphore_inc(get_noc_addr(me_x, me_y, gready), (uint32_t)(0u - 1u));
        for (uint32_t off = 0; off < TPC * U16_TILE; off += PAYLOAD) {
            const uint32_t n = TPC * U16_TILE - off < PAYLOAD ? TPC * U16_TILE - off : PAYLOAD;
            send(tiles + off, safe_get_noc_addr(me_x, me_y, tiles + off, 0), n, false);
        }
        send(0, safe_get_noc_addr(me_x, me_y, grx, 0), 0, true);
        stamp();  // 4 sent
        // the tables while the peer's tiles travel
        const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(RA + 4));
        const auto mask = TensorAccessor(mask_args, get_arg_val<uint32_t>(RA + 5));
        constexpr uint32_t WORDS = EV * 4;
        constexpr uint32_t TABLE_L1 = (2 * E * 4 + 63) & ~63u;
        constexpr uint32_t MASK_L1 = (MASK_BYTES + 63) & ~63u;
        const uint32_t table_l1 = route_l1 + H * TPC * U16_TILE;
        const uint32_t mask_l1 = table_l1 + TABLE_L1;
        const uint32_t choice_l1 = mask_l1 + MASK_L1;
        const uint32_t sel_l1 = choice_l1 + E * 4;
        const uint32_t total_l1 = sel_l1 + ((E + 63) & ~63u);
        const uint32_t local_l1 = total_l1 + WORDS;
        const uint32_t out_l1 = local_l1 + WORDS;
        noc_async_read(table.get_noc_addr(0, 0), table_l1, 2 * E * 4);
        noc_async_read(mask.get_noc_addr(0, 0), mask_l1, MASK_BYTES);
        {
            const uint64_t z = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
            for (uint32_t off = 0; off < 2 * WORDS; off += MEM_ZEROS_SIZE) {
                const uint32_t n = 2 * WORDS - off < MEM_ZEROS_SIZE ? 2 * WORDS - off : MEM_ZEROS_SIZE;
                noc_async_read(z, total_l1 + off, n);
            }
        }
        noc_async_read_barrier();
        noc_semaphore_wait_min(gx, 1);
        stamp();  // 5 the peer's tiles in
        noc_semaphore_inc(get_noc_addr(me_x, me_y, grx), (uint32_t)(0u - 1u));
        fabric.close();
        constexpr uint32_t NONE = 0xFFFFFFFFu;
        asm volatile("" ::: "memory");  // no plain load below moves above the waits
        // plain (not volatile) pointers: every NoC transfer into these areas is complete (barriers above), and the
        // compiler may then keep values in registers (replica_route.cpp's volatile loop took ~55 us)
        uint16_t* rtiles = reinterpret_cast<uint16_t*>(route_l1);
        // the packed table (SkTopk.packed_table): word e = first virtual id | second (0x3FF: none) << 10 | e's rank
        // in the two-homed placement order << 20; then that order's slots
        const uint32_t* packed = reinterpret_cast<const uint32_t*>(table_l1);
        const uint32_t* order = packed + E;
        const int32_t* in_group = reinterpret_cast<const int32_t*>(mask_l1);
        uint32_t* choice = reinterpret_cast<uint32_t*>(choice_l1);
        uint8_t* sel = reinterpret_cast<uint8_t*>(sel_l1);
        (void)choice;
        (void)sel;
        uint32_t* total = reinterpret_cast<uint32_t*>(total_l1);
        uint32_t* local = reinterpret_cast<uint32_t*>(local_l1);
        uint32_t* outw = reinterpret_cast<uint32_t*>(out_l1);
        // right padding: a chip's rows past its first sentinel row are all pad; the peer's are only counted, so
        // its scan stops there; this chip's own rows are all remapped (a pad row's ids go to EV)
        uint32_t live[H];
        for (uint32_t h = 0; h < H; ++h) {
            live[h] = TPC * 32;
            {
                for (uint32_t t = 0; t < TPC * 32; ++t) {
                    if (rtiles[h * TPC * (U16_TILE / 2) + ((t >> 5) << 10) + (((t >> 4) & 1) << 9) + ((t & 15) << 4)] >= E) {
                        live[h] = t;
                        break;
                    }
                }
            }
        }
        auto row_of = [&](uint32_t h, uint32_t t) -> uint16_t* {
            return rtiles + h * TPC * (U16_TILE / 2) + ((t >> 5) << 10) + (((t >> 4) & 1) << 9) + ((t & 15) << 4);
        };
        // the distinct selected slots (a bitset and a list), then the choice (replica_route.cpp's, kept as a bitset
        // of the slots sent to their second home)
        constexpr uint32_t EW = (E + 31) / 32;
        uint32_t selb[EW], twob[EW];
        for (uint32_t w = 0; w < EW; ++w) {
            selb[w] = 0;
            twob[w] = 0;
        }
        uint16_t* list = reinterpret_cast<uint16_t*>(choice_l1);  // the distinct slots, at most E
        uint32_t nsel = 0;
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t t = 0; t < live[h]; ++t) {
                uint16_t* row = row_of(h, t);
                for (uint32_t j = 0; j < K; ++j) {
                    const uint32_t e = row[j];
                    if (e < E && !(selb[e >> 5] & (1u << (e & 31)))) {
                        selb[e >> 5] |= 1u << (e & 31);
                        list[nsel++] = e;
                    }
                }
            }
        }
        uint32_t load[CHIPS];
        for (uint32_t c = 0; c < CHIPS; ++c) {
            load[c] = 0;
        }
        uint32_t rankb[(E + 31) / 32];
        for (uint32_t w = 0; w < EW; ++w) {
            rankb[w] = 0;
        }
        for (uint32_t i = 0; i < nsel; ++i) {
            const uint32_t w = packed[list[i]];
            if (((w >> 10) & 0x3FFu) == 0x3FFu) {
                load[(w & 0x3FFu) / EPCV] += 1;
            } else {
                const uint32_t r = w >> 20;
                rankb[r >> 5] |= 1u << (r & 31);
            }
        }
        for (uint32_t wi = 0; wi < EW; ++wi) {
            uint32_t bits = rankb[wi];
            while (bits) {
                const uint32_t bpos = __builtin_ctz(bits);
                bits &= bits - 1;
                const uint32_t e = order[wi * 32 + bpos];
                const uint32_t w = packed[e];
                const uint32_t ca = (w & 0x3FFu) / EPCV, cb = ((w >> 10) & 0x3FFu) / EPCV;
                if (load[cb] < load[ca]) {
                    load[cb] += 1;
                    twob[e >> 5] |= 1u << (e & 31);
                } else {
                    load[ca] += 1;
                }
            }
        }
        stamp();  // 6 the choice
        // total / local were zeroed by the NoC (above); the remap and the counts
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t t = 0; t < live[h]; ++t) {
                uint16_t* row = row_of(h, t);
                for (uint32_t j = 0; j < K; ++j) {
                    const uint32_t e = row[j];
                    const uint32_t w = e < E ? packed[e] : 0;
                    const uint32_t v = (e < E) ? ((twob[e >> 5] & (1u << (e & 31))) ? (w >> 10) & 0x3FFu : w & 0x3FFu) : EV;
                    row[j] = static_cast<uint16_t>(v);
                    if (v < EV && in_group[v] >= 0) {
                        total[v] += 1;
                        if (h < my_rank) {
                            local[v] += 1;
                        }
                    }
                }
            }
        }
        for (uint32_t t = live[my_rank]; t < TPC * 32; ++t) {  // this chip's pad rows: EV
            uint16_t* row = row_of(my_rank, t);
            for (uint32_t j = 0; j < K; ++j) {
                row[j] = static_cast<uint16_t>(EV);
            }
        }
        const auto vout = TensorAccessor(vout_args, get_arg_val<uint32_t>(RA + 0), U16_TILE);
        const auto offsets = TensorAccessor(offsets_args, get_arg_val<uint32_t>(RA + 1));
        const auto totals = TensorAccessor(totals_args, get_arg_val<uint32_t>(RA + 2));
        const auto region = TensorAccessor(region_args, get_arg_val<uint32_t>(RA + 3));
        for (uint32_t p = 0; p < TPC; ++p) {
            noc_async_write(route_l1 + (my_rank * TPC + p) * U16_TILE, vout.get_noc_addr(p, 0), U16_TILE);
        }
        noc_async_write(total_l1, totals.get_noc_addr(0, 0), WORDS);
        for (uint32_t g = 0; g < EV / EPCV; ++g) {
            uint32_t prefix = 0;
            for (uint32_t i = 0; i < EPCV; ++i) {
                const uint32_t v = g * EPCV + i;
                outw[v] = prefix;
                local[v] += prefix;  // the offsets, in place
                prefix += (total[v] + 31) / 32 * 32;
            }
        }
        noc_async_write(out_l1, region.get_noc_addr(0, 0), WORDS);
        noc_async_write(local_l1, offsets.get_noc_addr(0, 0), WORDS);
        stamp();  // 7 the pages issued
        noc_async_write_barrier();
        stamp();  // 8 written
        if constexpr (TIMER_ADDR != 0) {
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
            for (uint32_t i = 0; i < 12; ++i) {
                t[i] = ts[i];
            }
            noc_async_write(out_l1, get_noc_addr_from_bank_id<true>(0, TIMER_ADDR + 64 * my_rank), 64);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
