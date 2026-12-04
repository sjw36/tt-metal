// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pipelined reader of the decode-shaped routed expert FFN (tt/v41/moe_c1.py EpFfnPipe, ``V41_EP_FFN_READER=pipe``;
// the expert-parallel MoE). The dataflow,
// the compute kernel (c1_ffn_compute.cpp), the writer (c1_ffn_writer.cpp), the CBs, the semaphores and the
// arguments are C1FfnMatvec's (kernels/c1_ffn_reader.cpp has them); only the order of this reader's work changes.
//
// c1_ffn_reader.cpp issues an expert's gate / up reads only after the previous expert's down reads have landed,
// and its down reads (two of three blocks) just before the activation gather, so between two experts' weight
// streams sit the gather (every gate / up core's activated tile to core 0, core 0's multicast of the row, the go)
// and the ring refills: 16.7 us an expert of serial work at 48 local experts (measured with a
// ``noread`` probe). Both rings already hold an expert's whole K (RING_GU = KT / BLK_GU, RING_D
// blocks of two columns = KD / BLK_D), so this reader issues whole experts:
//
//   per selected expert e, in order:
//     1. gate / up of e land (issued at step 4 of the previous expert, or in the prologue): push them block by
//        block to the compute;
//     2. reserve the whole down ring (the compute has released expert e - 1's down blocks: its down matmul runs
//        before its gate / up of e) and issue all of e's down reads;
//     3. wait for this core's activated tile of e (the compute has consumed all of e's gate / up blocks);
//     4. write the tile to core 0's staging row, then reserve the whole gate / up ring and issue all of the next
//        selected expert's gate / up reads -- before e's gather, so the DRAM streams e's down and e + 1's gate / up
//        while the grid gathers and multicasts e's activated row;
//     5. the gather: the done tokens, core 0's wait for the producers, the multicast, the go (as c1_ffn_reader.cpp);
//     6. e's down blocks land: push them block by block.
//
// Every block carries its own transaction id (gate / up block b: 1 + b, down block b: 1 + NB_GU + b, the row:
// 1 + NB_GU + NB_D), so a barrier waits for that block only. Each output element's arithmetic is the compute
// kernel's, unchanged: the outputs equal C1FfnMatvec's bit for bit (the probe's ``pipe-check`` compares them).
//
// Timing probes (PROBE, wrong outputs): bit 0 no weight reads, bit 1 no matmuls (the compute's), bit 2 no gather
// (step 3's tile popped and dropped, no staging write, no core-0 multicast, no go; the activated slot pushed
// unfilled; the done tokens popped locally). 6 (``readsonly``) is the weight stream alone. Bit 3 (not a probe:
// ``V41_EP_FFN_NOC=split``) leaves the up weights to the writer, kernels/ep_ffn_writer.cpp, which streams them on
// NoC 1 in the same order; this reader then streams gate and down only.
//
// compile_time_args, runtime args: c1_ffn_reader.cpp's.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "phase/sk_mcast.hpp"  // multicasts as linked chains

constexpr uint32_t NONE = 0xFFFFFFFFu;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t counts_addr = get_arg_val<uint32_t>(1);
    const uint32_t idx_addr = get_arg_val<uint32_t>(2);
    const uint32_t my_ngu = get_arg_val<uint32_t>(3);
    const uint32_t nd[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};
    const uint32_t is_core0 = get_arg_val<uint32_t>(6);
    const uint32_t core0_nx = get_arg_val<uint32_t>(7);
    const uint32_t core0_ny = get_arg_val<uint32_t>(8);
    const uint32_t gx0 = get_arg_val<uint32_t>(9);
    const uint32_t gy0 = get_arg_val<uint32_t>(10);
    const uint32_t gx1 = get_arg_val<uint32_t>(11);
    const uint32_t gy1 = get_arg_val<uint32_t>(12);
    const uint32_t sem_xgo_id = get_arg_val<uint32_t>(13);
    const uint32_t sem_act_id = get_arg_val<uint32_t>(14);
    const uint32_t sem_actgo_id = get_arg_val<uint32_t>(15);
    const uint32_t sem_done_id = get_arg_val<uint32_t>(16);
    const uint32_t sem_xready_id = get_arg_val<uint32_t>(17);
    const uint32_t x_sender = get_arg_val<uint32_t>(18);
    const uint32_t x_first = get_arg_val<uint32_t>(19);
    constexpr uint32_t WADDR = 20;

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gate = get_compile_time_arg_val(1);
    constexpr uint32_t cb_up = get_compile_time_arg_val(2);
    constexpr uint32_t cb_down = get_compile_time_arg_val(3);
    constexpr uint32_t cb_act = get_compile_time_arg_val(4);
    constexpr uint32_t cb_actf = get_compile_time_arg_val(5);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(6);
    constexpr uint32_t cb_done = get_compile_time_arg_val(7);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(8);
    constexpr uint32_t EPC = get_compile_time_arg_val(9);
    constexpr uint32_t E = get_compile_time_arg_val(10);
    constexpr uint32_t KT = get_compile_time_arg_val(11);
    constexpr uint32_t NT_GU = get_compile_time_arg_val(12);
    constexpr uint32_t NGU_FULL = get_compile_time_arg_val(13);
    constexpr uint32_t KD = get_compile_time_arg_val(14);
    constexpr uint32_t NT_D = get_compile_time_arg_val(15);
    constexpr uint32_t ND_FULL = get_compile_time_arg_val(16);
    constexpr uint32_t BLK_GU = get_compile_time_arg_val(17);
    constexpr uint32_t BLK_D = get_compile_time_arg_val(18);
    constexpr uint32_t GRID_N = get_compile_time_arg_val(19);
    constexpr uint32_t X_TILE = get_compile_time_arg_val(20);
    constexpr uint32_t W_TILE = get_compile_time_arg_val(21);
    constexpr uint32_t ACT_TILE = get_compile_time_arg_val(22);
    constexpr uint32_t ACT_SLOTS = get_compile_time_arg_val(23);
    constexpr uint32_t PROBE = get_compile_time_arg_val(24);
    constexpr uint32_t TPC = get_compile_time_arg_val(25);
    constexpr uint32_t SHARD_GU = get_compile_time_arg_val(26);
    constexpr uint32_t SHARD_D = get_compile_time_arg_val(27);
    constexpr uint32_t RING_GU = get_compile_time_arg_val(28);
    constexpr uint32_t RING_D = get_compile_time_arg_val(29);
    constexpr uint32_t X_SENDERS = get_compile_time_arg_val(30);
    constexpr uint32_t X_PER_SENDER = get_compile_time_arg_val(31);
    constexpr auto x_args = TensorAccessorArgs<32>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto down_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    static_assert(KT % BLK_GU == 0 && KD % BLK_D == 0, "the K blocks must tile K");
    constexpr uint32_t NB_GU = KT / BLK_GU;
    constexpr uint32_t NB_D = KD / BLK_D;
    static_assert(RING_GU == NB_GU, "the gate / up ring holds one expert's whole K");
    static_assert(RING_D == NB_D, "the down ring holds one expert's whole K (blocks of two columns)");
    constexpr uint32_t TRID_GU = 1, TRID_D = 1 + NB_GU, TRID_X = 1 + NB_GU + NB_D;
    static_assert(TRID_X <= 15, "one transaction id a block");
    constexpr bool NOREAD = (PROBE & 1) != 0;
    constexpr bool NOGATHER = (PROBE & 4) != 0;
    constexpr bool UP_HERE = (PROBE & 8) == 0;  // bit 3: the writer streams the up weights on NoC 1
    constexpr uint32_t NGU_CORES = (NT_GU + TPC - 1) / TPC;
    (void)NT_D;

    const auto x = TensorAccessor(x_args, x_addr, X_TILE);
    const auto counts = TensorAccessor(counts_args, counts_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
    DataflowBuffer xb(cb_x), gate(cb_gate), up(cb_up), down(cb_down), act(cb_act), actf(cb_actf), scr(cb_scr);
    DataflowBuffer done(cb_done), stage(cb_stage);
    volatile tt_l1_ptr uint32_t* sem_xgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xgo_id));
    volatile tt_l1_ptr uint32_t* sem_act = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_act_id));
    volatile tt_l1_ptr uint32_t* sem_actgo =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_actgo_id));
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
    const uint64_t core0_act = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_act_id));
    const uint64_t core0_done = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_done_id));
    const uint64_t core0_xready = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_xready_id));
    volatile tt_l1_ptr uint32_t* sem_xready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xready_id));
    const uint64_t grid_actgo = get_noc_multicast_addr(gx0, gy0, gx1, gy1, get_semaphore(sem_actgo_id));
    const uint32_t nd_count = (nd[0] == NONE) ? 0 : ((nd[1] == NONE) ? 1 : 2);
    const bool nd_pair = (nd_count == 2) && (nd[1] == nd[0] + 1) && (SHARD_D == 0 || (nd[0] % SHARD_D) + 1 < SHARD_D);
    const uint32_t d_blk_tiles = BLK_D * nd_count;

    scr.reserve_back(1);
    const uint32_t scr_l1 = (scr.get_write_ptr() + 63) & ~63u;
    noc_async_read(counts.get_noc_addr(0, 0), scr_l1, E * 4);
    noc_async_read(idx.get_noc_addr(0, 0), scr_l1 + E * 4, EPC * 4);
    noc_async_read_barrier();
    scr.push_back(1);
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + E * 4);
    // the selected local experts in order: a list, so step 4 knows the next one
    uint8_t sel[EPC];
    uint32_t n_sel = 0;
    for (uint32_t l = 0; l < EPC; ++l) {
        if (cnt[table[l]] != 0) {
            sel[n_sel++] = l;
        }
    }
    if (n_sel == 0) {
        return;
    }

    xb.reserve_back(KT);
    const uint32_t x_l1 = xb.get_write_ptr();
    const uint64_t core0_x = get_noc_addr(core0_nx, core0_ny, x_l1);
    stage.reserve_back(NT_GU);
    const uint32_t stage_l1 = stage.get_write_ptr();
    actf.reserve_back(NT_GU);
    const uint32_t actf_l1 = actf.get_write_ptr();
    const uint64_t core0_stage =
        get_noc_addr(core0_nx, core0_ny, stage_l1 + (my_ngu == NONE ? 0 : my_ngu * TPC) * ACT_TILE);
    const uint32_t my_tiles = (my_ngu == NONE) ? 0 : ((my_ngu * TPC + TPC <= NT_GU) ? TPC : NT_GU - my_ngu * TPC);

    // all of local expert l's gate / up blocks into the whole ring (block b in slot b, transaction id 1 + b)
    // (called right after the whole ring's reserve_back: the write pointers are the ring's free space)
    auto issue_gu = [&](uint32_t l) {
        const uint32_t gate_l1 = gate.get_write_ptr(), up_l1 = up.get_write_ptr();
        const auto gate_w = TensorAccessor(gate_args, get_arg_val<uint32_t>(WADDR + l), W_TILE);
        const auto up_w = TensorAccessor(up_args, get_arg_val<uint32_t>(WADDR + EPC + l), W_TILE);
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
    // all of local expert l's down blocks into the whole ring (block b at b * d_blk_tiles, id 1 + NB_GU + b)
    auto issue_d = [&](uint32_t l) {
        const uint32_t down_l1 = down.get_write_ptr();
        const auto down_w = TensorAccessor(down_args, get_arg_val<uint32_t>(WADDR + 2 * EPC + l), W_TILE);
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

    // prologue: the first expert's gate / up, then the row to every core under them (c1_ffn_reader.cpp's)
    if (my_ngu != NONE) {
        gate.reserve_back(NB_GU * BLK_GU * TPC);
        if (UP_HERE) {
            up.reserve_back(NB_GU * BLK_GU * TPC);
        }
        issue_gu(sel[0]);
    }
    if (x_sender) {
        noc_async_read_set_trid(TRID_X);
        for (uint32_t t = x_first; t < x_first + X_PER_SENDER; ++t) {
            noc_async_read(x.get_noc_addr(t), x_l1 + t * X_TILE, X_TILE);
        }
        noc_async_read_barrier_with_trid(TRID_X);
        noc_async_write(x_l1 + x_first * X_TILE, core0_x + x_first * X_TILE, X_PER_SENDER * X_TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(core0_xready, 1);
    }
    if (is_core0) {
        noc_semaphore_wait_min(sem_xready, X_SENDERS);
        sk_mcast_last(x_l1, get_noc_multicast_addr(gx0, gy0, gx1, gy1, x_l1), KT * X_TILE, GRID_N - 1);
        noc_async_write_barrier();
        *sem_xgo = 1;
        noc_semaphore_set_multicast(
            get_semaphore(sem_xgo_id),
            get_noc_multicast_addr(gx0, gy0, gx1, gy1, get_semaphore(sem_xgo_id)),
            GRID_N - 1);
    }
    noc_semaphore_wait_min(sem_xgo, 1);
    xb.push_back(KT);

    for (uint32_t eidx = 0; eidx < n_sel; ++eidx) {
        const uint32_t l = sel[eidx];
        // 1. e's gate / up land: to the compute block by block
        if (my_ngu != NONE) {
            for (uint32_t b = 0; b < NB_GU; ++b) {
                noc_async_read_barrier_with_trid(TRID_GU + b);
                gate.push_back(BLK_GU * TPC);
                if (UP_HERE) {
                    up.push_back(BLK_GU * TPC);
                }
            }
        }
        // 2. all of e's down reads (the compute released e - 1's down blocks before its gate / up of e)
        if (nd_count > 0) {
            down.reserve_back(NB_D * d_blk_tiles);
            issue_d(l);
        }
        // 3. / 4. this core's activated tile of e to core 0, then the next expert's gate / up before the gather
        if (my_ngu != NONE) {
            act.wait_front(TPC);
            if (!NOGATHER) {
                noc_async_write(act.get_read_ptr(), core0_stage, my_tiles * ACT_TILE);
                noc_async_write_barrier();
            }
            act.pop_front(TPC);
            if (!NOGATHER) {
                noc_semaphore_inc(core0_act, 1);
            }
            if (eidx + 1 < n_sel) {
                // the compute has consumed every gate / up block of e (it packed e's activated tile after them)
                gate.reserve_back(NB_GU * BLK_GU * TPC);
                if (UP_HERE) {
                    up.reserve_back(NB_GU * BLK_GU * TPC);
                }
                issue_gu(sel[eidx + 1]);
            }
        }
        // 5. the gather
        if (eidx > 0) {
            done.wait_front(1);
            done.pop_front(1);
            if (!NOGATHER && eidx >= ACT_SLOTS - 1) {
                noc_semaphore_inc(core0_done, 1);
            }
        }
        if (!NOGATHER) {
            if (is_core0) {
                noc_semaphore_wait_min(sem_act, NGU_CORES * (eidx + 1));
                if (eidx >= ACT_SLOTS) {
                    noc_semaphore_wait_min(sem_done, GRID_N * (eidx - ACT_SLOTS + 1));
                }
                const uint32_t slot = actf_l1 + (eidx % ACT_SLOTS) * NT_GU * ACT_TILE;
                noc_async_write_barrier();  // the previous pass's semaphore multicast may still be in flight
                sk_mcast_last_loopback(
                    stage_l1, get_noc_multicast_addr(gx0, gy0, gx1, gy1, slot), NT_GU * ACT_TILE, GRID_N);
                noc_async_write_barrier();
                *sem_actgo = eidx + 1;
                noc_semaphore_set_multicast(get_semaphore(sem_actgo_id), grid_actgo, GRID_N - 1);
            }
            noc_semaphore_wait_min(sem_actgo, eidx + 1);
        }
        if (eidx > 0) {
            actf.reserve_back(NT_GU);
        }
        actf.push_back(NT_GU);
        // 6. e's down blocks land: to the compute block by block
        if (nd_count > 0) {
            for (uint32_t b = 0; b < NB_D; ++b) {
                noc_async_read_barrier_with_trid(TRID_D + b);
                down.push_back(d_blk_tiles);
            }
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
