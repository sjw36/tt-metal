// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase header: kernels/sk_ep_reader.cpp's body with its compile-time arguments at
// offset CTO, its program semaphores at the window SEMO and its runtime arguments at index RT0 (the phase framework);
// the standalone kernel is the wrapper kernels/sk_ep_reader.cpp (CTO = 0, SEMO = 0, RT0 = 0). Converted
// mechanically: no other change to the body but the x hub's fabric connection index read through an index word.
#pragma once
// Reader of the routed expert FFN as the MoE's weighted partial (tt/v41/sk_ep.py SkEpFfn, ``V41_SK_MOE=...,ep``;
// the stage kernel). kernels/ep_sta_reader.cpp (the stationary pipe of
// the expert-parallel MoE) with one change: the selection tile P of a pass is replaced by the weight tile W (bf16 32 x 32, row j
// = token j's routing weight of the pass's expert in every column, 0 for a token that did not select it), which the
// compute multiplies into the pass's output and adds to the call's fp32 partial (kernels/sk_ep_compute.cpp). The
// output is then one tile row a chip, the column's 32 tokens in x row order (j = 16 h + t), summed over this chip's
// experts: the combine and the tail's top-k weighting are not needed. The rest of this header is ep_sta_reader.cpp's.
//
// ep_sta_reader.cpp (the stationary pipe of the expert-parallel MoE). kernels/ep_dec_reader.cpp read every pass's rows
// from its expert's region and delivered a new x row to the gate / up cores every pass; the NoC's delivery of that row
// cost 17 us a pass whoever multicast it. At decode the column's live tokens fit one tile (at
// most 16 a chip, 32 a column), so here the row moves ONCE a call, as kernels/ep_ffn_reader.cpp's does:
//
//   ``gidx`` is the SP all-gather of the column's index tiles (GH chips' GROWS rows of K ids each; the pad rows
//   the sentinel E). Token (h, t) (t < GROWS; rows 32 .. 32 + 15 of a chip repeat rows 0 .. 15: the same tokens
//   dispatched twice) has x row j = 16 h + t % 32. The dispatch placed token (h, t)'s copy for expert e at row
//   region[e] + (the tokens before it, chips in order, tokens in order, routed to e): its baton runs the batches in
//   global order and the tokens in order (ttnn's reader_worker_dispatch.cpp). One pass over gidx in that order gives
//   every present token's row in one of this chip's regions (``src_row``), and the x senders read their stripe of
//   those 32 rows from the dispatch buffer, zero for a token no local expert has (its row is never selected, and a
//   zero row cannot poison the selection), tilize them and hand them to core 0, which multicasts the row to the
//   gate / up cores once (two rectangles). Then, for each pass (local expert l, 32-row block i of its count), this
//   core builds the selection tile P (bf16 32 x 32: P[r][j] = 1 when region row 32 i + r of the expert is token j's)
//   from the same order and pushes it to the compute, which puts its two output tiles into region order with one
//   tile matmul each (an exact copy of bf16 values) before the bfp8 pack; the writer writes them at the regions.
//   The weights stream as kernels/ep_ffn_reader.cpp's (the whole-expert rings, the split up stream, the staged
//   activation gather), one pass streaming the expert once.
//
// compile_time_args = ep_dec_reader.cpp's 38, TensorAccessorArgs(x)..., (gate)..., (up)..., (down)..., (counts)...,
//                      (idx)..., (region)..., (out)..., then [GH, GROWS, cb_P, cb_yx, K, TensorAccessorArgs(gidx)...]
// runtime args      = ep_dec_reader.cpp's (mc1_y1, mc2_x1, mc2_y, mc2_n at 23 .. 26, the weights from 27), then
//                      gidx_addr after the weights

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "seg_conn.hpp"
#include "sk_gsem.hpp"
#include "sk_mcast.hpp"  // multicasts as linked chains  // the segment's once-opened connections

constexpr uint32_t NO_IDX = 0xFFFFFFFFu;
#if defined(SKM_XS)
// V41_SK_MOE=...,xs: the x senders build core 0's x row (program semaphore 6:
// the x hub's release, multicast to the grid after the SP swap)
constexpr bool SKM_XS_ON = true;
#else
constexpr bool SKM_XS_ON = false;
#endif

#ifdef SKM_TIMER
// V41_SK_MOE_TIMERS=1: core 0's reader phase stamps, words 16 .. 24 of the FFN's
// timer page (0 start, 1 the tables in, 2 the placement done, 3 the first gate / up reads issued, 4 the x row
// in, 5 the first pass's gate / up landed, 6 its activated row gathered, 7 the end; 8 the passes)
#define SKM_RSTAMP(i)                             \
    do {                                          \
        if (is_core0) {                           \
            skm_rts[i] = get_timestamp_32b();     \
        }                                         \
    } while (0)
#else
#define SKM_RSTAMP(i) \
    do {              \
    } while (0)
#endif
#if defined(SKM_TIMER) && defined(SKM_TIMER_X)
// V41_SK_MOE_TIMERS=1: core 0's extra stamps, words 32 .. 63 of
// the FFN's timer page (64 words then): 0 the early flag seen, 1 the early counts in, 2 the early gate / up issued,
// 3 the segment's gate passed, 4 the tables multicast and flagged (tbl), 8 + p pass p's gate / up landed, 16 + p pass
// p's activated rows gathered (actgo seen), 24 + p pass p's down landed (p < 8)
#define SKM_ESTAMP(i)                             \
    do {                                          \
        if (is_core0) {                           \
            skm_ets[i] = get_timestamp_32b();     \
        }                                         \
    } while (0)
#else
#define SKM_ESTAMP(i) \
    do {              \
    } while (0)
#endif

template <uint32_t CTO, uint32_t SEMO>
inline void phase_sk_ep_reader(const uint32_t RT0, SegConns* sc = nullptr) {
    const uint32_t x_addr = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t counts_addr = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t idx_addr = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t region_addr = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t my_ngu = get_arg_val<uint32_t>(RT0 + 5);
    const uint32_t nd[2] = {get_arg_val<uint32_t>(RT0 + 6), get_arg_val<uint32_t>(RT0 + 7)};
    const uint32_t is_core0 = get_arg_val<uint32_t>(RT0 + 8);
#ifdef SKM_TIMER
    uint32_t skm_rts[11] = {0};  // 9, 10: core 0's x ready and its multicast done
#endif
#if defined(SKM_TIMER) && defined(SKM_TIMER_X)
    uint32_t skm_ets[32] = {0};
#endif
    SKM_RSTAMP(0);
    const uint32_t core0_nx = get_arg_val<uint32_t>(RT0 + 9);
    const uint32_t core0_ny = get_arg_val<uint32_t>(RT0 + 10);
    const uint32_t gx0 = get_arg_val<uint32_t>(RT0 + 11);
    const uint32_t gy0 = get_arg_val<uint32_t>(RT0 + 12);
    const uint32_t gx1 = get_arg_val<uint32_t>(RT0 + 13);
    const uint32_t gy1 = get_arg_val<uint32_t>(RT0 + 14);
    const uint32_t sem_xgo_id = get_arg_val<uint32_t>(RT0 + 15);
    const uint32_t sem_act_id = get_arg_val<uint32_t>(RT0 + 16);
    const uint32_t sem_actgo_id = get_arg_val<uint32_t>(RT0 + 17);
    const uint32_t sem_done_id = get_arg_val<uint32_t>(RT0 + 18);
    const uint32_t sem_xready_id = get_arg_val<uint32_t>(RT0 + 19);
    const uint32_t sem_xfree_id = get_arg_val<uint32_t>(RT0 + 20);
    const uint32_t x_sender = get_arg_val<uint32_t>(RT0 + 21);
    const uint32_t x_first = get_arg_val<uint32_t>(RT0 + 22);
    const uint32_t mc1_y1 = get_arg_val<uint32_t>(RT0 + 23);
    const uint32_t mc2_x1 = get_arg_val<uint32_t>(RT0 + 24);
    const uint32_t mc2_y = get_arg_val<uint32_t>(RT0 + 25);
    const uint32_t mc2_n = get_arg_val<uint32_t>(RT0 + 26);
    constexpr uint32_t WADDR = 27;

    constexpr uint32_t cb_x = get_compile_time_arg_val(CTO + 0);
    constexpr uint32_t cb_gate = get_compile_time_arg_val(CTO + 1);
    constexpr uint32_t cb_up = get_compile_time_arg_val(CTO + 2);
    constexpr uint32_t cb_down = get_compile_time_arg_val(CTO + 3);
    constexpr uint32_t cb_act = get_compile_time_arg_val(CTO + 4);
    constexpr uint32_t cb_actf = get_compile_time_arg_val(CTO + 5);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(CTO + 6);
    constexpr uint32_t cb_done = get_compile_time_arg_val(CTO + 7);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(CTO + 8);
    constexpr uint32_t EPC = get_compile_time_arg_val(CTO + 9);
    constexpr uint32_t E = get_compile_time_arg_val(CTO + 10);
    constexpr uint32_t KT = get_compile_time_arg_val(CTO + 11);
    constexpr uint32_t NT_GU = get_compile_time_arg_val(CTO + 12);
    constexpr uint32_t NGU_FULL = get_compile_time_arg_val(CTO + 13);
    constexpr uint32_t KD = get_compile_time_arg_val(CTO + 14);
    constexpr uint32_t NT_D = get_compile_time_arg_val(CTO + 15);
    constexpr uint32_t ND_FULL = get_compile_time_arg_val(CTO + 16);
    constexpr uint32_t BLK_GU = get_compile_time_arg_val(CTO + 17);
    constexpr uint32_t BLK_D = get_compile_time_arg_val(CTO + 18);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(CTO + 19);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(CTO + 20);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(CTO + 21);
    constexpr uint32_t ACT_TILE = get_compile_time_arg_val(CTO + 22);
    constexpr uint32_t ACT_SLOTS = get_compile_time_arg_val(CTO + 23);
    constexpr uint32_t PROBE = get_compile_time_arg_val(CTO + 24);
    constexpr uint32_t TPC = get_compile_time_arg_val(CTO + 25);
    constexpr uint32_t SHARD_GU = get_compile_time_arg_val(CTO + 26);
    constexpr uint32_t SHARD_D = get_compile_time_arg_val(CTO + 27);
    constexpr uint32_t RING_GU = get_compile_time_arg_val(CTO + 28);
    constexpr uint32_t RING_D = get_compile_time_arg_val(CTO + 29);
    constexpr uint32_t X_SENDERS = get_compile_time_arg_val(CTO + 30);
    constexpr uint32_t X_PER_SENDER = get_compile_time_arg_val(CTO + 31);
    constexpr uint32_t cb_xrm = get_compile_time_arg_val(CTO + 32);
    constexpr uint32_t cb_xt = get_compile_time_arg_val(CTO + 33);
    constexpr uint32_t X_ROW_BYTES = get_compile_time_arg_val(CTO + 34);
    constexpr uint32_t NPASS_MAX = get_compile_time_arg_val(CTO + 35);
    constexpr auto x_args = TensorAccessorArgs<CTO + 38>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto down_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto region_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<region_args.next_compile_time_args_offset()>();
    constexpr uint32_t STA = out_args.next_compile_time_args_offset();
    constexpr uint32_t GH = get_compile_time_arg_val(STA);         // chips in the gather (the column's SP ranks)
    constexpr uint32_t GROWS = get_compile_time_arg_val(STA + 1);  // rows a chip (the decode MoE's tile)
    constexpr uint32_t cb_P = get_compile_time_arg_val(STA + 2);
    constexpr uint32_t K = get_compile_time_arg_val(STA + 4);  // ids a token (the gathered tiles' columns)
    constexpr auto gidx_args = TensorAccessorArgs<STA + 5>();
    constexpr auto wts_args = TensorAccessorArgs<gidx_args.next_compile_time_args_offset()>();  // the gathered weights
    // V41_SK_MOE=...,epx: the x row from the router's gathered x and the SP partner's, not the dispatch
    constexpr uint32_t EPX = get_compile_time_arg_val(wts_args.next_compile_time_args_offset());
    constexpr auto xg_args = TensorAccessorArgs<wts_args.next_compile_time_args_offset() + 1>();
    constexpr uint32_t XPAYLOAD = get_compile_time_arg_val(xg_args.next_compile_time_args_offset());
    // the six runtime "ids" (RT0 + 15 .. 20) are the ADDRESSES of global semaphores now (sk_gsem.hpp), xgo, actgo
    // and the xs release flags stamped with this reader's epoch, act, done and xready counters core 0 (and the x row hub)
    // reset after their last wait; GS6 the xs release flag's address, GS_EPOCH the epoch word's
    constexpr uint32_t GS6 = get_compile_time_arg_val(xg_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t GS_EPOCH = get_compile_time_arg_val(xg_args.next_compile_time_args_offset() + 2);
    const uint32_t gE = gsem_epoch(GS_EPOCH);
#if !defined(SKM_EARLY)
    if (sc != nullptr) {
        sc->gate();  // in a segment every input of this phase is the previous phase's output (the router's counts, indices, region, gathered weights, x), so the release of phase k - 1 first; the connections of phase k open inside the gate. Phase 0 (segment C): the gate is open already
        SKM_ESTAMP(3);
    }
#endif
    constexpr uint32_t GTPC = GROWS / 32;  // index tiles a chip
    static_assert(GROWS % 32 == 0 && GH * 16 <= 32, "the column's live tokens fit one 32-row tile: 16 a chip");
    const uint32_t gidx_addr = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC);
    const uint32_t wts_addr = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 1);
    const uint32_t is_xhub = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 2);  // epx: the x exchange's core
    const uint32_t my_h = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 3);     // this chip's SP rank
    const uint32_t xg_addr = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 4);  // the router's gathered x (TILE)
    static_assert(KT % BLK_GU == 0 && KD % BLK_D == 0, "the K blocks must tile K");
    constexpr uint32_t NB_GU = KT / BLK_GU;
    constexpr uint32_t NB_D = KD / BLK_D;
    static_assert(RING_GU == NB_GU, "the gate / up ring holds one expert's whole K");
    static_assert(RING_D == NB_D, "the down ring holds one expert's whole K (blocks of two columns)");
    constexpr uint32_t TRID_GU = 1, TRID_D = 1 + NB_GU, TRID_X = 1 + NB_GU + NB_D;
    static_assert(TRID_X <= 15, "one transaction id a block");
    constexpr uint32_t TRID_W = TRID_X + 1;  // the weight tile's zeros
    static_assert(TRID_W <= 15, "one transaction id a block");
    static_assert(X_SENDERS * X_PER_SENDER == KT, "the senders' stripes tile the row");
    constexpr bool NOREAD = (PROBE & 1) != 0;
    constexpr bool NOGATHER = (PROBE & 4) != 0;
    constexpr bool UP_HERE = (PROBE & 8) == 0;  // bit 3: the writer streams the up weights on NoC 1
    constexpr uint32_t NGU_CORES = (NT_GU + TPC - 1) / TPC;
    constexpr uint32_t X_STRIPE_BYTES = X_PER_SENDER * 64;  // a row's bytes of this sender's stripe (32 bf16 a tile)
    (void)NT_D;
    (void)X_ROW_BYTES;

    const auto x = TensorAccessor(x_args, x_addr, X_ROW_BYTES);
    const auto counts = TensorAccessor(counts_args, counts_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
    const auto region = TensorAccessor(region_args, region_addr);
    DataflowBuffer xb(cb_x), gate(cb_gate), up(cb_up), down(cb_down), act(cb_act), actf(cb_actf), scr(cb_scr);
    DataflowBuffer done(cb_done), stage(cb_stage), xrm(cb_xrm), xt(cb_xt), cbP(cb_P);
    const auto gidx = TensorAccessor(gidx_args, gidx_addr);
    const auto wts = TensorAccessor(wts_args, wts_addr);
    volatile tt_l1_ptr uint32_t* sem_xgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_xgo_id);
    volatile tt_l1_ptr uint32_t* sem_act = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_act_id);
    volatile tt_l1_ptr uint32_t* sem_actgo =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_actgo_id);
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_id);
    volatile tt_l1_ptr uint32_t* sem_xready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_xready_id);
    volatile tt_l1_ptr uint32_t* sem_xfree =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_xfree_id);
    const uint64_t core0_act = get_noc_addr(core0_nx, core0_ny, sem_act_id);
    const uint64_t core0_done = get_noc_addr(core0_nx, core0_ny, sem_done_id);
    const uint64_t core0_xready = get_noc_addr(core0_nx, core0_ny, sem_xready_id);
    const uint64_t core0_xfree = get_noc_addr(core0_nx, core0_ny, sem_xfree_id);
    const uint64_t grid_actgo = get_noc_multicast_addr(gx0, gy0, gx1, gy1, sem_actgo_id);
    const uint32_t nd_count = (nd[0] == NO_IDX) ? 0 : ((nd[1] == NO_IDX) ? 1 : 2);
    const bool nd_pair = (nd_count == 2) && (nd[1] == nd[0] + 1) && (SHARD_D == 0 || (nd[0] % SHARD_D) + 1 < SHARD_D);
    const uint32_t d_blk_tiles = BLK_D * nd_count;
    const bool is_ngu = my_ngu != NO_IDX;  // the cores that read x
    (void)sem_xfree;
    (void)core0_xfree;
    const uint32_t mc1_n = NGU_CORES - mc2_n;  // cores of the first rectangle (core 0 among them)

    // the scratch page: counts [E], the chip's expert table [EPC], the region offsets [E], each at a 64-byte aligned
    // offset (a Blackhole DRAM read lands at an L1 address aligned like its source modulo 64: back to back, the region
    // page sat 48 bytes off at EPC = 60, a replicated layer, and the pipe ran on offsets that were not the routing's;
    // hence the alignment). At E = 384, EPC = 48 the offsets are unchanged.
    constexpr uint32_t SCR_TABLE = (E * 4 + 63) & ~63u;
    constexpr uint32_t SCR_REGION = SCR_TABLE + ((EPC * 4 + 63) & ~63u);
    constexpr uint32_t SCR_END = SCR_REGION + ((E * 4 + 63) & ~63u);
    // the counts, the chip's expert table, the region offsets and the gathered index tiles, for every RISC of this
    // core (the scratch page), then this RISC's own tables after them
    scr.reserve_back(1);
    const uint32_t scr_l1 = (scr.get_write_ptr() + 63) & ~63u;
#if defined(SKM_EARLY)
    // V41_SK_MOE=...,one,early (in segment tf, this phase after the router's): before the
    // gate, which waits for every core of the program to finish the router's phase, the chip's expert table (static)
    // and, once the router's out core has written them and set this core's early flag, the counts; the pass list from
    // them and the first pass's gate / up reads issued. Everything else (the region, the gathered tiles, x, every
    // remote write) waits for the gate as before. The weights are never written, so these reads are the same bytes.
    bool early_issued = false;
    {
#if defined(SKM_EARLYC)
        // V41_SK_MOE=...,earlyc: the out core raised the flag at the counts with the first pass's expert,
        // l0 + 1 (EPC + 1: none); nothing is read here. Core 0 (the segment's hub and tbl's table reader) issues its
        // first pass after the tables, in the prologue, so the table hand-out waits for no weight stream
        volatile tt_l1_ptr uint32_t* ef = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SKM_EARLY);
        do {
            invalidate_l1_cache();
        } while (*ef == 0);
        SKM_ESTAMP(0);
        const uint32_t l0 = *ef - 1;
        *ef = 0;  // this core's own word; the next program's out core sets it again
        SKM_ESTAMP(1);
        if (l0 < EPC && my_ngu != NO_IDX && !is_core0) {  // the pass list's first entry below (pl[0] = l0)
#else
        noc_async_read(idx.get_noc_addr(0, 0), scr_l1 + SCR_TABLE, EPC * 4);
        volatile tt_l1_ptr uint32_t* ef = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SKM_EARLY);
        do {
            invalidate_l1_cache();
        } while (*ef == 0);
        SKM_ESTAMP(0);
        *ef = 0;  // this core's own word; the next program's out core sets it again
        noc_async_read(counts.get_noc_addr(0, 0), scr_l1, E * 4);
        noc_async_read_barrier();
        SKM_ESTAMP(1);
        volatile tt_l1_ptr uint32_t* ecnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
        volatile tt_l1_ptr uint32_t* etab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + SCR_TABLE);
        uint32_t l0 = EPC;
        for (uint32_t l = 0; l < EPC; ++l) {
            if (ecnt[etab[l]] > 0) {
                l0 = l;
                break;
            }
        }
        if (l0 < EPC && my_ngu != NO_IDX) {  // the first pass's expert: the pass list's first entry below
#endif
            const uint32_t et = (my_ngu * TPC + TPC <= NT_GU) ? TPC : NT_GU - my_ngu * TPC;
            gate.reserve_back(NB_GU * BLK_GU * TPC);
            if (UP_HERE) {
                up.reserve_back(NB_GU * BLK_GU * TPC);
            }
            const uint32_t gate_l1 = gate.get_write_ptr(), up_l1 = up.get_write_ptr();
            const auto gate_w = TensorAccessor(gate_args, get_arg_val<uint32_t>(RT0 + WADDR + l0), W_TILE);
            const auto up_w = TensorAccessor(up_args, get_arg_val<uint32_t>(RT0 + WADDR + EPC + l0), W_TILE);
            const uint32_t n0 = my_ngu * TPC;
            for (uint32_t b = 0; b < NB_GU; ++b) {  // issue_gu's reads, the same order and transaction ids
                noc_async_read_set_trid(TRID_GU + b);
                for (uint32_t t = 0; t < BLK_GU && !NOREAD; ++t) {
                    const uint32_t page = (b * BLK_GU + t) * NGU_FULL + n0;
                    const uint32_t l1 = (b * BLK_GU + t) * TPC * W_TILE;
                    uint32_t j = 0;
                    while (j < et) {
                        uint32_t run = et - j;
                        if (SHARD_GU > 0) {
                            const uint32_t to_edge = SHARD_GU - ((n0 + j) % SHARD_GU);
                            run = (to_edge < run) ? to_edge : run;
                        } else {
                            run = 1;
                        }
                        noc_async_read(gate_w.get_noc_addr(page + j), gate_l1 + l1 + j * W_TILE, run * W_TILE);
                        if (UP_HERE) {
                            noc_async_read(up_w.get_noc_addr(page + j), up_l1 + l1 + j * W_TILE, run * W_TILE);
                        }
                        j += run;
                    }
                }
            }
            noc_async_read_set_trid(0);
            early_issued = true;
            SKM_ESTAMP(2);
        }
    }
    if (sc != nullptr) {
        sc->gate();  // the router's phase done on every core: its region, gathered tiles and x are written
        SKM_ESTAMP(3);
    }
#endif
    const uint32_t gidx_l1 = scr_l1 + SCR_END;
    const uint32_t wts_l1 = gidx_l1 + GH * GTPC * 2048;        // the gathered weight tiles (bf16, as the index tiles)
    const uint32_t local_l1 = wts_l1 + GH * GTPC * 2048;       // local_of[E]: the local index of an expert, 0xFF
    const uint32_t sofar_l1 = local_l1 + ((E + 63) & ~63u);    // cnt_so_far[E], uint16
    const uint32_t src_l1 = sofar_l1 + ((2 * E + 63) & ~63u);  // src_row[32], uint32; 0xFFFFFFFF absent
#if defined(SKM_TBL)
    // V41_SK_MOE=...,tbl: core 0 alone reads the
    // tables (counts, the chip's table, region, the gathered index and weight tiles: the same pages every core read) and
    // multicasts them to the same place on every other core (the scratch CB has one base chip-wide), then sets the
    // unused xfree flag there; the others wait for it instead of reading. 120 cores reading the same seven pages at the
    // FFN's start took ~28 us; the bytes every core holds after are the same.
    if (is_core0) {
#endif
#if defined(SKM_EARLY)
    // the table reads on their own transaction id, TRID_W (free until the weight
    // tile's zeros below), and the barrier on it. Id 0 is the tag of every untagged request on this core's NoC
    // interface, not only of these reads: a barrier on it waited for ever on core 0 of every chip
    noc_async_read_set_trid(TRID_W);
#endif
    noc_async_read(counts.get_noc_addr(0, 0), scr_l1, E * 4);
    noc_async_read(idx.get_noc_addr(0, 0), scr_l1 + SCR_TABLE, EPC * 4);
    noc_async_read(region.get_noc_addr(0, 0), scr_l1 + SCR_REGION, E * 4);
    for (uint32_t p = 0; p < GH * GTPC; ++p) {
        noc_async_read(gidx.get_noc_addr(p, 0), gidx_l1 + p * 2048, 2048);
        noc_async_read(wts.get_noc_addr(p, 0), wts_l1 + p * 2048, 2048);
    }
#if defined(SKM_EARLY)
    noc_async_read_barrier_with_trid(TRID_W);  // the table reads, not the early gate / up reads still landing
    noc_async_read_set_trid(0);
#else
    noc_async_read_barrier();
#endif
#if defined(SKM_TBL)
        noc_async_write_barrier();  // no multicast of this core in flight when the path is reserved (sk_mcast.hpp)
        sk_mcast_last(scr_l1, get_noc_multicast_addr(gx0, gy0, gx1, gy1, scr_l1), local_l1 - scr_l1, GRID_N - 1);
        noc_async_write_barrier();
        volatile tt_l1_ptr uint32_t* tflag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_xfree_id);
        *tflag = gsem_flag_value(gE, 1);
        noc_semaphore_set_multicast(sem_xfree_id, get_noc_multicast_addr(gx0, gy0, gx1, gy1, sem_xfree_id), GRID_N - 1);
        noc_async_write_barrier();
        SKM_ESTAMP(4);
    } else {
        gsem_wait_flag(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_xfree_id), gsem_flag_value(gE, 1));
    }
#endif
    scr.push_back(1);
    SKM_RSTAMP(1);
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + SCR_TABLE);
    volatile tt_l1_ptr uint32_t* reg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + SCR_REGION);
    volatile tt_l1_ptr uint16_t* gtiles = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gidx_l1);
    volatile tt_l1_ptr uint16_t* wtiles = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(wts_l1);
    volatile tt_l1_ptr uint8_t* local_of = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(local_l1);
    volatile tt_l1_ptr uint16_t* sofar = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sofar_l1);
    volatile tt_l1_ptr uint32_t* src_row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_l1);
    // id k of token (h, t): uint16 tile (h * GTPC + t / 32), four 16 x 16 faces, column k < 16 in face column 0
    auto gid = [&](uint32_t h, uint32_t t, uint32_t k) -> uint32_t {
        return gtiles[h * GTPC * 1024 + ((t >> 5) << 10) + (((t >> 4) & 1) << 9) + ((t & 15) << 4) + k];
    };
    // its weight (the bf16 word): the gathered weight tiles have the index tiles' layout
    auto gwt = [&](uint32_t h, uint32_t t, uint32_t k) -> uint32_t {
        return wtiles[h * GTPC * 1024 + ((t >> 5) << 10) + (((t >> 4) & 1) << 9) + ((t & 15) << 4) + k];
    };
    // the passes: (local expert, 32-row block of its count), in expert order
    uint8_t pl[NPASS_MAX];
    uint16_t pi[NPASS_MAX];  // a prefill-shaped MoE's expert may have more than 255 blocks
    uint32_t n_pass = 0;
    // epx: the x exchange core (not an x consumer, no down columns) reads this chip's live token rows of the
    // router's gathered x (rows 0 .. L - 1 of faces 0 and 1 of each tile, L the column's live rows from the index
    // tiles), swaps them with its SP partner over the fabric (a ready handshake, fused write + increment packets),
    // writes core 0's x row (zeros, then token (h, t) at row 16 h + t) and counts it there as the x senders would.
    // Its own cb_x (320 KB, unused on this core) holds the send and the receive areas. It runs whether or not this
    // chip has a selected expert: the partner waits for it.
    if constexpr (EPX) {
        if (is_xhub) {
#ifdef SKM_TIMER
            uint32_t skm_xts[8] = {0};  // the x hub's phases
#endif
#ifdef SKM_TIMER
            skm_xts[0] = get_timestamp_32b();
#endif
            uint32_t L = 1;
            for (uint32_t h = 0; h < GH; ++h) {
                for (uint32_t t = 0; t < 16; ++t) {
                    if (gid(h, t, 0) < E && t + 1 > L) {
                        L = t + 1;
                    }
                }
            }
            // a face segment of an even number of rows (a 64-byte multiple). A DRAM read lands at an L1
            // address aligned like its source modulo 64, so a 32-byte stride (L odd, as at one user a rank) put every
            // other face's rows 32 bytes off; the extra row (L odd) is a pad token's x row, which no expert weights
            const uint32_t seg = ((L + 1) & ~1u) * 32, total = KT * 2 * seg;
            const uint32_t send_l1 = xb.get_write_ptr(), recv_l1 = send_l1 + KT * 2 * 16 * 32;
            const auto xgA = TensorAccessor(xg_args, xg_addr, X_TILE);
            for (uint32_t c = 0; c < KT; ++c) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(xgA.get_noc_addr(c, f * 512), send_l1 + (c * 2 + f) * seg, seg);
                }
            }
            noc_async_read_barrier();
#ifdef SKM_TIMER
            skm_xts[1] = get_timestamp_32b();
#endif
            const uint32_t gready_addr = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 5);
            const uint32_t grx_addr = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 6);
            const uint32_t pchip = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 7);
            const uint32_t pmesh = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 8);
            const bool pfwd = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 9) != 0;
            size_t arg_idx = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 10);  // the index word (the words may sit at the list's end)
            FabricConnectionManager fabric_own;  // the segment's once-opened connection to the SP partner (link 0), or this one
            const bool own_c = SK_SEG_OWN_CONN && !(sc != nullptr && sc->sp_open[0]);
            if (own_c) {
                fabric_own = FabricConnectionManager::build_from_args<
                    FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
            }
            FabricConnectionManager& fabric = own_c ? fabric_own : sc->sp[0];
            const uint32_t hdr_l1 = cbP.get_write_ptr();  // no down columns here: the weight tile's CB is free
            volatile PACKET_HEADER_TYPE* hs = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_l1);
            volatile PACKET_HEADER_TYPE* hd = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_l1 + 256);
            if (own_c) {
                fabric.open_finish();
            }
            auto& conn = pfwd ? fabric.get_forward_connection() : fabric.get_backward_connection();
            fabric_set_unicast_route(hs, pchip, pmesh);
            fabric_set_unicast_route(hd, pchip, pmesh);
            const uint32_t me_nx = my_x[noc_index], me_ny = my_y[noc_index];
            hs->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(me_nx, me_ny, gready_addr, 0), 1});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address((uint32_t)hs, sizeof(PACKET_HEADER_TYPE));
            volatile tt_l1_ptr uint32_t* gready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gready_addr);
            volatile tt_l1_ptr uint32_t* grx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(grx_addr);
            noc_semaphore_wait_min(gready, 1);
#ifdef SKM_TIMER
            skm_xts[2] = get_timestamp_32b();
#endif
            noc_semaphore_inc(get_noc_addr(gready_addr), (uint32_t)(0u - 1u));
            uint32_t nchunk = 0;
            for (uint32_t off = 0; off < total; off += XPAYLOAD) {
                const uint32_t n = (total - off < XPAYLOAD) ? total - off : XPAYLOAD;
                hd->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(me_nx, me_ny, recv_l1 + off, 0), safe_get_noc_addr(me_nx, me_ny, grx_addr, 0), 1, true},
                    n);
                conn.wait_for_empty_write_slot();
                conn.send_payload_without_header_non_blocking_from_address(send_l1 + off, n);
                conn.send_payload_flush_blocking_from_address((uint32_t)hd, sizeof(PACKET_HEADER_TYPE));
                ++nchunk;
            }
            noc_semaphore_wait_min(grx, nchunk);
#ifdef SKM_TIMER
            skm_xts[3] = get_timestamp_32b();
#endif
            noc_semaphore_inc(get_noc_addr(grx_addr), (uint32_t)(0u - nchunk));
            if (own_c) {
                fabric.close();
            }
#if defined(SKM_XS)
            {  // xs: release the x senders; they read the receive area below and the gathered x themselves
                volatile tt_l1_ptr uint32_t* s6 = gsem_ptr(GS6);
                *s6 = gsem_flag_value(gE, 1);
                noc_semaphore_set_multicast(
                    GS6, get_noc_multicast_addr(gx0, gy0, gx1, gy1, GS6), GRID_N - 1);
                noc_async_write_barrier();
            }
#else
            // core 0's x row: zeros, then both ranks' live rows
            const uint64_t c0x = get_noc_addr(core0_nx, core0_ny, xb.get_write_ptr());
#if defined(SKM_PRE)
            // V41_SK_MOE=...,pre: zero only rows L .. 15 of each face, the rows the data below does not
            // write (none when L = 16); the row core 0 holds after the writes is the same
            if (L < 16) {
                for (uint32_t c = 0; c < KT; ++c) {
                    for (uint32_t f = 0; f < 4; ++f) {
                        noc_async_write(MEM_ZEROS_BASE, c0x + c * X_TILE + f * 512 + L * 32, (16 - L) * 32);
                    }
                }
            }
#else
            for (uint32_t off = 0; off < KT * X_TILE; off += MEM_ZEROS_SIZE) {
                noc_async_write(MEM_ZEROS_BASE, c0x + off, MEM_ZEROS_SIZE);
            }
            noc_async_write_barrier();
#endif
            for (uint32_t c = 0; c < KT; ++c) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(send_l1 + (c * 2 + f) * seg, c0x + c * X_TILE + my_h * 1024 + f * 512, seg);
                    noc_async_write(recv_l1 + (c * 2 + f) * seg, c0x + c * X_TILE + (1 - my_h) * 1024 + f * 512, seg);
                }
            }
            noc_async_write_barrier();
#endif
#ifdef SKM_TIMER
            skm_xts[4] = get_timestamp_32b();
#endif
#ifdef SKM_TIMER
            {  // to core 0's scratch page past src_row, before the count that releases core 0
                volatile tt_l1_ptr uint32_t* xw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_l1 + 128);
                for (uint32_t i = 0; i < 5; ++i) {
                    xw[i] = skm_xts[i];
                }
                noc_async_write(src_l1 + 128, get_noc_addr(core0_nx, core0_ny, src_l1 + 128), 32);
                noc_async_write_barrier();
            }
#endif
            if constexpr (!SKM_XS_ON) {
                noc_semaphore_inc(core0_xready, X_SENDERS);
            }
            noc_async_atomic_barrier();
        }
    }

    for (uint32_t l = 0; l < EPC; ++l) {
        const uint32_t np = (cnt[table[l]] + 31) / 32;
        for (uint32_t i = 0; i < np && n_pass < NPASS_MAX; ++i) {
            pl[n_pass] = l;
            pi[n_pass] = i;
            ++n_pass;
        }
    }
    if (n_pass == 0) {
        return;
    }
#if defined(SKM_PRE)
    // V41_SK_MOE=...,pre: under epx no core is an x sender, so the dispatch's
    // placement (src_row, ~768 volatile loads a core) is not used; skipping it issues the first gate / up reads
    // that much earlier. The reads, their buffers and every value computed are unchanged.
    constexpr bool SKM_SKIP_PLACEMENT = EPX != 0;
#else
    constexpr bool SKM_SKIP_PLACEMENT = false;
#endif
    if constexpr (!SKM_SKIP_PLACEMENT) {
        // the dispatch's placement: in order over (chip, token, slot), a token routed to one of this chip's experts
        // takes the expert's next region row; the first such row of each x row j = 16 h + t % 32 is where its x is
        for (uint32_t e = 0; e < E; ++e) {
            local_of[e] = 0xFF;
            sofar[e] = 0;
        }
        for (uint32_t l = 0; l < EPC; ++l) {
            local_of[table[l]] = l;
        }
        for (uint32_t j = 0; j < 32; ++j) {
            src_row[j] = NO_IDX;
        }
        for (uint32_t h = 0; h < GH; ++h) {
            for (uint32_t t = 0; t < GROWS; ++t) {
                const uint32_t j = 16 * h + (t & 31);
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t e = gid(h, t, k);
                    if (e < E && local_of[e] != 0xFF) {
                        const uint32_t row = reg[e] + sofar[e];
                        sofar[e] += 1;
                        if ((t & 31) < 16 && src_row[j] == NO_IDX) {
                            src_row[j] = row;
                        }
                    }
                }
            }
        }
    }

    SKM_RSTAMP(2);
    if (is_ngu) {
        xb.reserve_back(KT);
    }
    const uint32_t x_l1 = xb.get_write_ptr();  // the x CB holds exactly one row: every reserve returns here
    const uint64_t core0_x = get_noc_addr(core0_nx, core0_ny, x_l1);
#if defined(SKM_XS)
    // xs: the x row hub, an idle core outside the gate / up rectangles, gathers the senders' stripes and
    // multicasts the row; its coordinates and its flag follow the x hub's on every other core
    const bool is_xrh = EPX && !is_xhub && get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 9) != 0;
    const uint32_t xrh_nx = (EPX && !is_xhub) ? get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 7) : core0_nx;
    const uint32_t xrh_ny = (EPX && !is_xhub) ? get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 8) : core0_ny;
    const uint64_t xrh_x = get_noc_addr(xrh_nx, xrh_ny, x_l1);
    const uint64_t xrh_xready = get_noc_addr(xrh_nx, xrh_ny, sem_xready_id);
#endif
    stage.reserve_back(NT_GU);
    const uint32_t stage_l1 = stage.get_write_ptr();
    actf.reserve_back(NT_GU);
    const uint32_t actf_l1 = actf.get_write_ptr();
    const uint64_t core0_stage =
        get_noc_addr(core0_nx, core0_ny, stage_l1 + (my_ngu == NO_IDX ? 0 : my_ngu * TPC) * ACT_TILE);
    const uint32_t my_tiles = (my_ngu == NO_IDX) ? 0 : ((my_ngu * TPC + TPC <= NT_GU) ? TPC : NT_GU - my_ngu * TPC);

    // all of local expert l's gate / up blocks into the whole ring (ep_ffn_reader.cpp's)
    auto issue_gu = [&](uint32_t l) {
        const uint32_t gate_l1 = gate.get_write_ptr(), up_l1 = up.get_write_ptr();
        const auto gate_w = TensorAccessor(gate_args, get_arg_val<uint32_t>(RT0 + WADDR + l), W_TILE);
        const auto up_w = TensorAccessor(up_args, get_arg_val<uint32_t>(RT0 + WADDR + EPC + l), W_TILE);
        const uint32_t n0 = my_ngu * TPC;
        for (uint32_t b = 0; b < NB_GU; ++b) {
            noc_async_read_set_trid(TRID_GU + b);
            for (uint32_t t = 0; t < BLK_GU && !NOREAD; ++t) {
                const uint32_t page = (b * BLK_GU + t) * NGU_FULL + n0;
                const uint32_t l1 = (b * BLK_GU + t) * TPC * W_TILE;
                uint32_t j = 0;
                while (j < my_tiles) {
                    uint32_t run = my_tiles - j;
                    if (SHARD_GU > 0) {
                        const uint32_t to_edge = SHARD_GU - ((n0 + j) % SHARD_GU);
                        run = (to_edge < run) ? to_edge : run;
                    } else {
                        run = 1;
                    }
                    noc_async_read(gate_w.get_noc_addr(page + j), gate_l1 + l1 + j * W_TILE, run * W_TILE);
                    if (UP_HERE) {
                        noc_async_read(up_w.get_noc_addr(page + j), up_l1 + l1 + j * W_TILE, run * W_TILE);
                    }
                    j += run;
                }
            }
        }
    };
    // all of local expert l's down blocks into the whole ring
    auto issue_d = [&](uint32_t l) {
        const uint32_t down_l1 = down.get_write_ptr();
        const auto down_w = TensorAccessor(down_args, get_arg_val<uint32_t>(RT0 + WADDR + 2 * EPC + l), W_TILE);
        for (uint32_t b = 0; b < NB_D; ++b) {
            noc_async_read_set_trid(TRID_D + b);
            for (uint32_t t = 0; t < BLK_D && !NOREAD; ++t) {
                const uint32_t l1 = down_l1 + (b * d_blk_tiles + t * nd_count) * W_TILE;
                if (nd_pair) {
                    noc_async_read(down_w.get_noc_addr((b * BLK_D + t) * ND_FULL + nd[0]), l1, 2 * W_TILE);
                } else {
                    for (uint32_t j = 0; j < nd_count; ++j) {
                        noc_async_read(down_w.get_noc_addr((b * BLK_D + t) * ND_FULL + nd[j]), l1 + j * W_TILE, W_TILE);
                    }
                }
            }
        }
    };
    // the x row, once: the senders read their stripe of the 32 token rows from this chip's regions (zero for a token
    // no local expert has), the compute tilizes the strip, core 0 gathers the stripes and multicasts the row to the
    // gate / up cores (kernels/c1_ffn_reader.cpp's prologue)
    auto x_fetch = [&]() {
#if defined(SKM_XS)
        if constexpr (EPX) {
            if (x_sender) {  // xs: this sender's KT / X_SENDERS tiles of core 0's row, one write
                uint32_t L = 1;  // the x hub's L: the column's live rows a chip
                for (uint32_t h = 0; h < GH; ++h) {
                    for (uint32_t t = 0; t < 16; ++t) {
                        if (gid(h, t, 0) < E && t + 1 > L) {
                            L = t + 1;
                        }
                    }
                }
                // seg: the live rows' bytes; stride: the x hub's face segment (an even number
                // of rows, as the hub's DRAM reads land), which indexes its receive area
                const uint32_t seg = L * 32, stride = ((L + 1) & ~1u) * 32;
                const uint32_t xrecv = xb.get_write_ptr() + KT * 2 * 16 * 32;  // the x hub's receive area
                const uint32_t a_l1 = xt.get_write_ptr();
                const auto xgA = TensorAccessor(xg_args, xg_addr, X_TILE);
                const uint32_t xhx = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 5);
                const uint32_t xhy = get_arg_val<uint32_t>(RT0 + WADDR + 3 * EPC + 6);
                const uint64_t zs = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
                noc_async_read_set_trid(TRID_X);
                if (L < 16) {
                    for (uint32_t i = 0; i < X_PER_SENDER; ++i) {
                        for (uint32_t f = 0; f < 4; ++f) {
                            noc_async_read(zs, a_l1 + i * X_TILE + f * 512 + L * 32, (16 - L) * 32);
                        }
                    }
                }
                for (uint32_t i = 0; i < X_PER_SENDER; ++i) {  // this chip's rows: the router's gathered x
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_read(
                            xgA.get_noc_addr(x_first + i, f * 512), a_l1 + i * X_TILE + my_h * 1024 + f * 512, seg);
                    }
                }
                gsem_wait_flag(gsem_ptr(GS6), gsem_flag_value(gE, 1));
                for (uint32_t i = 0; i < X_PER_SENDER; ++i) {  // the partner's: the x hub's receive area
                    const uint32_t c = x_first + i;
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_read(
                            get_noc_addr(xhx, xhy, xrecv + (c * 2 + f) * stride),
                            a_l1 + i * X_TILE + (1 - my_h) * 1024 + f * 512,
                            seg);
                    }
                }
                noc_async_read_barrier_with_trid(TRID_X);
                noc_async_write(a_l1, xrh_x + x_first * X_TILE, X_PER_SENDER * X_TILE);
                noc_async_write_barrier();
                noc_semaphore_inc(xrh_xready, 1);
                noc_async_atomic_barrier();
            }
            return;
        }
#endif
        if (x_sender) {
            xrm.reserve_back(X_PER_SENDER);
            const uint32_t rm_l1 = xrm.get_write_ptr();
            noc_async_read_set_trid(TRID_X);
            for (uint32_t j = 0; j < 32; ++j) {
                if (src_row[j] != NO_IDX) {
                    noc_async_read(
                        x.get_noc_addr(src_row[j], x_first * 64), rm_l1 + j * X_STRIPE_BYTES, X_STRIPE_BYTES);
                } else {
                    volatile tt_l1_ptr uint32_t* z =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm_l1 + j * X_STRIPE_BYTES);
                    for (uint32_t w = 0; w < X_STRIPE_BYTES / 4; ++w) {
                        z[w] = 0;
                    }
                }
            }
            noc_async_read_barrier_with_trid(TRID_X);
            xrm.push_back(X_PER_SENDER);
        }
    };
    auto x_load = [&]() {
        if (x_sender && !(SKM_XS_ON && EPX)) {
            xt.wait_front(X_PER_SENDER);
            noc_async_write(xt.get_read_ptr(), core0_x + x_first * X_TILE, X_PER_SENDER * X_TILE);
            noc_async_write_barrier();
            xt.pop_front(X_PER_SENDER);
            noc_semaphore_inc(core0_xready, 1);
        }
#if defined(SKM_XS)
        if constexpr (EPX) {
            if (is_xrh) {  // the row to every gate / up core (core 0 among them; this core is outside)
                gsem_wait_reset(sem_xready, X_SENDERS);
                sk_mcast_last(x_l1, get_noc_multicast_addr(gx0, gy0, gx1, mc1_y1, x_l1), KT * X_TILE, mc1_n);
                if (mc2_n > 0) {  // another rectangle: no multicast in flight when its path is reserved
                    noc_async_write_barrier();
                    sk_mcast_last(x_l1, get_noc_multicast_addr(gx0, mc2_y, mc2_x1, mc2_y, x_l1), KT * X_TILE, mc2_n);
                }
                noc_async_write_barrier();
                *sem_xgo = gsem_flag_value(gE, 1);
                noc_semaphore_set_multicast(
                    sem_xgo_id, get_noc_multicast_addr(gx0, gy0, gx1, mc1_y1, sem_xgo_id), mc1_n);
                if (mc2_n > 0) {
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(
                        sem_xgo_id,
                        get_noc_multicast_addr(gx0, mc2_y, mc2_x1, mc2_y, sem_xgo_id),
                        mc2_n);
                }
                noc_async_write_barrier();
            }
        }
        if (is_core0 && !(SKM_XS_ON && EPX)) {
#else
        if (is_core0) {
#endif
            gsem_wait_reset(sem_xready, X_SENDERS);
            SKM_RSTAMP(9);
            sk_mcast_last(x_l1, get_noc_multicast_addr(gx0, gy0, gx1, mc1_y1, x_l1), KT * X_TILE, mc1_n - 1);
            if (mc2_n > 0) {  // another rectangle: no multicast in flight when its path is reserved
                noc_async_write_barrier();
                sk_mcast_last(x_l1, get_noc_multicast_addr(gx0, mc2_y, mc2_x1, mc2_y, x_l1), KT * X_TILE, mc2_n);
            }
            noc_async_write_barrier();
            SKM_RSTAMP(10);
            *sem_xgo = gsem_flag_value(gE, 1);
            noc_semaphore_set_multicast(
                sem_xgo_id,
                get_noc_multicast_addr(gx0, gy0, gx1, mc1_y1, sem_xgo_id),
                mc1_n - 1);
            if (mc2_n > 0) {
                noc_async_write_barrier();
                noc_semaphore_set_multicast(
                    sem_xgo_id,
                    get_noc_multicast_addr(gx0, mc2_y, mc2_x1, mc2_y, sem_xgo_id),
                    mc2_n);
            }
        }
        if (is_ngu) {
            gsem_wait_flag(sem_xgo, gsem_flag_value(gE, 1));
            xb.push_back(KT);
        }
    };
    // the weight tile of pass p: row j = 16 h + t (t < 16, a chip's live tokens; rows 16 .. 31 of a chip's tile and
    // the 64-row tile's repeats are never a token here) holds token (h, t)'s weight of the pass's expert in all 32
    // columns, every other row 0; the compute multiplies the pass's output tiles by it element by element
    const uint64_t zeros = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
    auto build_W = [&](uint32_t p) {
        cbP.reserve_back(1);
        const uint32_t w_l1 = cbP.get_write_ptr();
        noc_async_read_set_trid(TRID_W);  // its own id: a plain barrier would wait for the pass's weight reads too
        for (uint32_t off = 0; off < 2048; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, w_l1 + off, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier_with_trid(TRID_W);
        volatile tt_l1_ptr uint32_t* W = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1);
        const uint32_t e = table[pl[p]];
        for (uint32_t h = 0; h < GH; ++h) {
            for (uint32_t t = 0; t < 16 && t < GROWS; ++t) {
                for (uint32_t k = 0; k < K; ++k) {
                    if (gid(h, t, k) == e) {
                        const uint32_t j = 16 * h + t, w = gwt(h, t, k);
                        const uint32_t v = (w << 16) | w;
                        // bf16 tile: row j in faces (j / 16, 0) and (j / 16, 1), 16 elements (8 words) each
                        for (uint32_t f = 0; f < 2; ++f) {
                            const uint32_t base = (((j >> 4) * 2 + f) << 7) + ((j & 15) << 3);
                            for (uint32_t q = 0; q < 8; ++q) {
                                W[base + q] = v;
                            }
                        }
                    }
                }
            }
        }
        cbP.push_back(1);
    };

    // prologue: the first pass's gate / up, then its x under them
#if defined(SKM_EARLY)
    if (my_ngu != NO_IDX && !early_issued) {
#else
    if (my_ngu != NO_IDX) {
#endif
        gate.reserve_back(NB_GU * BLK_GU * TPC);
        if (UP_HERE) {
            up.reserve_back(NB_GU * BLK_GU * TPC);
        }
        issue_gu(pl[0]);
    }
    SKM_RSTAMP(3);
    x_fetch();
    x_load();
    SKM_RSTAMP(4);

    for (uint32_t p = 0; p < n_pass; ++p) {
        const uint32_t l = pl[p];
        // 1. the pass's gate / up land: to the compute block by block
        if (my_ngu != NO_IDX) {
            for (uint32_t b = 0; b < NB_GU; ++b) {
                noc_async_read_barrier_with_trid(TRID_GU + b);
                gate.push_back(BLK_GU * TPC);
                if (UP_HERE) {
                    up.push_back(BLK_GU * TPC);
                }
            }
        }
        if (p == 0) {
            SKM_RSTAMP(5);
        }
        if (p < 8) {
            SKM_ESTAMP(8 + p);
        }
        // 2. all of the pass's down reads (the compute released the previous pass's down blocks before this gate / up)
        if (nd_count > 0) {
            down.reserve_back(NB_D * d_blk_tiles);
            issue_d(l);
        }
        // 2'. the pass's weight tile, for the compute's weighting of this pass's output tiles
        if (nd_count > 0) {
            build_W(p);
        }
        // 3. / 4. this core's activated tile to core 0, then the next pass's gate / up before the gather
        if (my_ngu != NO_IDX) {
            act.wait_front(TPC);
            if (!NOGATHER) {
                noc_async_write(act.get_read_ptr(), core0_stage, my_tiles * ACT_TILE);
                noc_async_write_barrier();
            }
            act.pop_front(TPC);
            if (!NOGATHER) {
                noc_semaphore_inc(core0_act, 1);
            }
            if (p + 1 < n_pass) {
                gate.reserve_back(NB_GU * BLK_GU * TPC);
                if (UP_HERE) {
                    up.reserve_back(NB_GU * BLK_GU * TPC);
                }
                issue_gu(pl[p + 1]);
            }
        }
        // 5. the gather
        if (p > 0) {
            done.wait_front(1);
            done.pop_front(1);
            if (!NOGATHER && p >= ACT_SLOTS - 1) {
                noc_semaphore_inc(core0_done, 1);
            }
        }
        if (!NOGATHER) {
            if (is_core0) {
                noc_semaphore_wait_min(sem_act, NGU_CORES * (p + 1));
                if (p >= ACT_SLOTS) {
                    noc_semaphore_wait_min(sem_done, GRID_N * (p - ACT_SLOTS + 1));
                }
                const uint32_t slot = actf_l1 + (p % ACT_SLOTS) * NT_GU * ACT_TILE;
                noc_async_write_barrier();  // the previous pass's semaphore multicast may still be in flight
                sk_mcast_last_loopback(
                    stage_l1, get_noc_multicast_addr(gx0, gy0, gx1, gy1, slot), NT_GU * ACT_TILE, GRID_N);
                noc_async_write_barrier();
                *sem_actgo = gsem_flag_value(gE, p + 1);
                noc_semaphore_set_multicast(sem_actgo_id, grid_actgo, GRID_N - 1);
            }
            gsem_wait_flag(sem_actgo, gsem_flag_value(gE, p + 1));
        }
        if (p == 0) {
            SKM_RSTAMP(6);
        }
        if (p < 8) {
            SKM_ESTAMP(16 + p);
        }
        if (p > 0) {
            actf.reserve_back(NT_GU);
        }
        actf.push_back(NT_GU);
        // 6. the pass's down blocks land: to the compute block by block
        if (nd_count > 0) {
            for (uint32_t b = 0; b < NB_D; ++b) {
                noc_async_read_barrier_with_trid(TRID_D + b);
                down.push_back(d_blk_tiles);
            }
        }
        if (p < 8) {
            SKM_ESTAMP(24 + p);
        }
    }
    if (!NOGATHER && is_core0) {  // the counters zeroed once every increment of this program has arrived
        if (n_pass + 1 > ACT_SLOTS) {  // the last pass's done batch is sent after the last wait
            noc_semaphore_wait_min(sem_done, GRID_N * (n_pass - ACT_SLOTS + 1));
        }
        *sem_act = 0;
        *sem_done = 0;
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#ifdef SKM_TIMER
    if (is_core0) {  // the gather's staging area is free after the last pass's multicast
        SKM_RSTAMP(7);
        const uint32_t tl1 = (stage_l1 + 63) & ~63u;
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tl1);
        for (uint32_t i = 0; i < 8; ++i) {
            w[i] = skm_rts[i];
        }
        w[8] = n_pass;
        w[9] = skm_rts[9];
        w[10] = skm_rts[10];
        for (uint32_t i = 0; i < 5; ++i) {  // the x hub's
            w[11 + i] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_l1 + 128)[i];
        }
        noc_async_write(tl1, get_noc_addr_from_bank_id<true>(0, SKM_TIMER + 64), 64);
        noc_async_write_barrier();
#if defined(SKM_TIMER_X)
        for (uint32_t i = 0; i < 32; ++i) {
            w[i] = skm_ets[i];
        }
        noc_async_write(tl1, get_noc_addr_from_bank_id<true>(0, SKM_TIMER + 128), 128);
        noc_async_write_barrier();
#endif
    }
#endif
}
