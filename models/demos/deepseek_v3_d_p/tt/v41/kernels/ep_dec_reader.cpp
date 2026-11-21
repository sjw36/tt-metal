// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the pipelined routed expert FFN on the decode MoE's dispatch buffer (tt/v41/moe_c1.py EpFfnDecode,
// ``V41_EP_FFN_READER=pipe``).
// kernels/ep_ffn_reader.cpp's dataflow (the whole-expert weight stream, the staged
// activation gather, the split up stream on the writer's NoC) on the stock MoE's contract instead of one tile row:
//
//   ``x`` is the ROW_MAJOR bf16 dispatch buffer (one page a row of X_ROW_BYTES), local expert l's ``cnt[table[l]]``
//   rows at rows ``region[table[l]] ..`` (tile aligned; the region holds ceil(count / 32) * 32 rows). The work is a
//   list of PASSES (l, i): expert l's rows [32 i, 32 i + 32) of its region, one pass a 32-row block of its count.
//   A pass streams the expert's weights once (a count over 32 rows streams the expert again: never at eight users,
//   where a count is at most 16). Pass q's x tile row reaches every core as the prologue of c1_ffn_reader.cpp
//   brings the one row: the X_SENDERS cores (one a grid row) each read the block's 32 rows of their 16-tile stripe
//   (32 reads of X_PER_SENDER * 64 bytes) into ``cb_xrm``; their compute tilizes the strip into ``cb_xt``; the
//   sender writes the 16 tiles to core 0's x row; core 0, once every sender's stripe is in and every core has
//   released the previous x (``sem_xfree``: a core's reserve of the x CB returns when its compute popped the last
//   pass's x), multicasts the row and the go. Pass q + 1's rows are fetched at step 2' of pass q and its tile row
//   is loaded at step 7, after pass q's down blocks are handed to the compute, so the gather and the down matmul
//   never wait for it; it is waited for at the top of pass q + 1 (the compute pops x right after a pass's gate / up
//   matmuls).
//   The output is bfp8 TILE rows at the same regions (the writer: tile row region / 32 + i), the combine's input.
//   The x row goes only to the NGU_CORES gate / up cores (two rectangles: the full grid rows and the partial one),
//   and each sender multicasts its own tilized 16-tile stripe there itself (a loopback multicast: its own row too)
//   and raises its flag on every one of them; the receivers wait for the X_SENDERS flags. Core 0 only collects the
//   gate / up cores' releases of the previous row and tells the senders. The first runs had core 0 multicast the
//   whole 320 KB row every pass: a gate / up worker whose NoC port the row then held for 17 us a pass, so its own
//   reads, compute and activation tile lagged and the gather waited for it (70.7 us an expert against the probe
//   pipe's 53.1; with PROBE bit 4, ``xonce``, the row loaded for the first pass only, wrong outputs, 53.0: the x
//   path was the whole gap). A bfp8 row came out garbage from the senders' tilize under the fp32 destination; bf16.
//
// compile_time_args = ep_ffn_reader.cpp's 32, then [cb_xrm, cb_xt, X_ROW_BYTES, NPASS_MAX, cb_out, OUT_TILE,
//                      TensorAccessorArgs(x)..., (gate)..., (up)..., (down)..., (counts)..., (idx)..., (region)...,
//                      (out)...]
// runtime args      = [x_addr, counts_addr, idx_addr, region_addr, out_addr, my_ngu, nd0, nd1, is_core0, core0_nx,
//                      core0_ny, grid_x0, grid_y0, grid_x1, grid_y1, sem_xgo (unused), sem_act, sem_actgo, sem_done,
//                      sem_xfreego, sem_xfree, x_sender, x_first, mc1_y1, mc2_x1, mc2_y, mc2_n (the x multicast's two
//                      rectangles: grid rows grid_y0 .. mc1_y1 whole, then row mc2_y up to mc2_x1, mc2_n cores (0:
//                      none)), sem_stripe0 (the X_SENDERS stripe flags' first id), snd_x1 (the senders' rectangle:
//                      row grid_y0 up to it), gate_addr[EPC], up_addr[EPC], down_addr[EPC]]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t NONE = 0xFFFFFFFFu;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t counts_addr = get_arg_val<uint32_t>(1);
    const uint32_t idx_addr = get_arg_val<uint32_t>(2);
    const uint32_t region_addr = get_arg_val<uint32_t>(3);
    const uint32_t my_ngu = get_arg_val<uint32_t>(5);
    const uint32_t nd[2] = {get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7)};
    const uint32_t is_core0 = get_arg_val<uint32_t>(8);
    const uint32_t core0_nx = get_arg_val<uint32_t>(9);
    const uint32_t core0_ny = get_arg_val<uint32_t>(10);
    const uint32_t gx0 = get_arg_val<uint32_t>(11);
    const uint32_t gy0 = get_arg_val<uint32_t>(12);
    const uint32_t gx1 = get_arg_val<uint32_t>(13);
    const uint32_t gy1 = get_arg_val<uint32_t>(14);
    const uint32_t sem_xgo_id = get_arg_val<uint32_t>(15);
    const uint32_t sem_act_id = get_arg_val<uint32_t>(16);
    const uint32_t sem_actgo_id = get_arg_val<uint32_t>(17);
    const uint32_t sem_done_id = get_arg_val<uint32_t>(18);
    const uint32_t sem_xfreego_id = get_arg_val<uint32_t>(19);
    const uint32_t sem_xfree_id = get_arg_val<uint32_t>(20);
    const uint32_t x_sender = get_arg_val<uint32_t>(21);
    const uint32_t x_first = get_arg_val<uint32_t>(22);
    const uint32_t mc1_y1 = get_arg_val<uint32_t>(23);
    const uint32_t mc2_x1 = get_arg_val<uint32_t>(24);
    const uint32_t mc2_y = get_arg_val<uint32_t>(25);
    const uint32_t mc2_n = get_arg_val<uint32_t>(26);
    const uint32_t sem_stripe0_id = get_arg_val<uint32_t>(27);
    const uint32_t snd_x1 = get_arg_val<uint32_t>(28);
    constexpr uint32_t WADDR = 29;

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
    constexpr uint32_t cb_xrm = get_compile_time_arg_val(32);
    constexpr uint32_t cb_xt = get_compile_time_arg_val(33);
    constexpr uint32_t X_ROW_BYTES = get_compile_time_arg_val(34);
    constexpr uint32_t NPASS_MAX = get_compile_time_arg_val(35);
    constexpr auto x_args = TensorAccessorArgs<38>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto down_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto region_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    static_assert(KT % BLK_GU == 0 && KD % BLK_D == 0, "the K blocks must tile K");
    constexpr uint32_t NB_GU = KT / BLK_GU;
    constexpr uint32_t NB_D = KD / BLK_D;
    static_assert(RING_GU == NB_GU, "the gate / up ring holds one expert's whole K");
    static_assert(RING_D == NB_D, "the down ring holds one expert's whole K (blocks of two columns)");
    constexpr uint32_t TRID_GU = 1, TRID_D = 1 + NB_GU, TRID_X = 1 + NB_GU + NB_D;
    static_assert(TRID_X <= 15, "one transaction id a block");
    static_assert(X_SENDERS * X_PER_SENDER == KT, "the senders' stripes tile the row");
    constexpr bool NOREAD = (PROBE & 1) != 0;
    constexpr bool NOGATHER = (PROBE & 4) != 0;
    constexpr bool UP_HERE = (PROBE & 8) == 0;  // bit 3: the writer streams the up weights on NoC 1
    constexpr bool XONCE = (PROBE & 16) != 0;   // bit 4: the first pass's row for every pass (a timing probe)
    constexpr uint32_t NGU_CORES = (NT_GU + TPC - 1) / TPC;
    constexpr uint32_t X_STRIPE_BYTES = X_PER_SENDER * 64;  // a row's bytes of this sender's stripe (32 bf16 a tile)
    (void)NT_D;
    (void)X_ROW_BYTES;

    const auto x = TensorAccessor(x_args, x_addr, X_ROW_BYTES);
    const auto counts = TensorAccessor(counts_args, counts_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
    const auto region = TensorAccessor(region_args, region_addr);
    DataflowBuffer xb(cb_x), gate(cb_gate), up(cb_up), down(cb_down), act(cb_act), actf(cb_actf), scr(cb_scr);
    DataflowBuffer done(cb_done), stage(cb_stage), xrm(cb_xrm), xt(cb_xt);
    (void)sem_xgo_id;
    volatile tt_l1_ptr uint32_t* sem_act = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_act_id));
    volatile tt_l1_ptr uint32_t* sem_actgo =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_actgo_id));
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
    volatile tt_l1_ptr uint32_t* sem_xfreego =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xfreego_id));
    volatile tt_l1_ptr uint32_t* sem_xfree =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xfree_id));
    const uint64_t core0_act = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_act_id));
    const uint64_t core0_done = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_done_id));
    const uint64_t core0_xfree = get_noc_addr(core0_nx, core0_ny, get_semaphore(sem_xfree_id));
    const uint32_t my_stripe_id = sem_stripe0_id + x_first / X_PER_SENDER;  // this sender's flag (senders only)
    const uint64_t grid_actgo = get_noc_multicast_addr(gx0, gy0, gx1, gy1, get_semaphore(sem_actgo_id));
    const uint32_t nd_count = (nd[0] == NONE) ? 0 : ((nd[1] == NONE) ? 1 : 2);
    const bool nd_pair = (nd_count == 2) && (nd[1] == nd[0] + 1) && (SHARD_D == 0 || (nd[0] % SHARD_D) + 1 < SHARD_D);
    const uint32_t d_blk_tiles = BLK_D * nd_count;
    const bool is_ngu = my_ngu != NONE;        // the cores that read x
    const uint32_t mc1_n = NGU_CORES - mc2_n;  // cores of the first rectangle (core 0 among them)

    // the counts, the chip's expert table and the region offsets, for every RISC of this core (the scratch page)
    scr.reserve_back(1);
    const uint32_t scr_l1 = (scr.get_write_ptr() + 63) & ~63u;
    noc_async_read(counts.get_noc_addr(0, 0), scr_l1, E * 4);
    noc_async_read(idx.get_noc_addr(0, 0), scr_l1 + E * 4, EPC * 4);
    noc_async_read(region.get_noc_addr(0, 0), scr_l1 + E * 4 + EPC * 4, E * 4);
    noc_async_read_barrier();
    scr.push_back(1);
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1);
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + E * 4);
    volatile tt_l1_ptr uint32_t* reg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_l1 + E * 4 + EPC * 4);
    // the passes: (local expert, 32-row block of its count), in expert order
    uint8_t pl[NPASS_MAX];
    uint16_t pi[NPASS_MAX];  // a prefill-shaped MoE's expert may have more than 255 blocks
    uint32_t n_pass = 0;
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

    if (is_ngu) {
        xb.reserve_back(KT);
    }
    const uint32_t x_l1 = xb.get_write_ptr();  // the x CB holds exactly one row: every reserve returns here
    const uint64_t core0_x = get_noc_addr(core0_nx, core0_ny, x_l1);
    stage.reserve_back(NT_GU);
    const uint32_t stage_l1 = stage.get_write_ptr();
    actf.reserve_back(NT_GU);
    const uint32_t actf_l1 = actf.get_write_ptr();
    const uint64_t core0_stage =
        get_noc_addr(core0_nx, core0_ny, stage_l1 + (my_ngu == NONE ? 0 : my_ngu * TPC) * ACT_TILE);
    const uint32_t my_tiles = (my_ngu == NONE) ? 0 : ((my_ngu * TPC + TPC <= NT_GU) ? TPC : NT_GU - my_ngu * TPC);

    // all of local expert l's gate / up blocks into the whole ring (ep_ffn_reader.cpp's)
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
    // all of local expert l's down blocks into the whole ring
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
    // pass q's x tile row to every core, in two parts. x_fetch: the senders read the block's 32 rows of their stripe
    // into the row-major CB (issued early, at step 2 of the pass before: the compute tilizes them after that pass's
    // gate / up). x_load (after step 6, so the gather and the down stream do not wait for it): the x CB's reserve
    // (the compute popped the previous row after its gate / up), the senders hand over their tilized stripe, and
    // core 0 multicasts once every stripe is in and every core has released the previous row.
    auto x_fetch = [&](uint32_t q) {
        if (x_sender) {
            xrm.reserve_back(X_PER_SENDER);
            const uint32_t rm_l1 = xrm.get_write_ptr();
            const uint32_t r0 = reg[table[pl[q]]] + 32 * pi[q];
            noc_async_read_set_trid(TRID_X);
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_read(x.get_noc_addr(r0 + r, x_first * 64), rm_l1 + r * X_STRIPE_BYTES, X_STRIPE_BYTES);
            }
            noc_async_read_barrier_with_trid(TRID_X);
            xrm.push_back(X_PER_SENDER);
        }
    };
    auto x_load = [&](uint32_t q) {
        // the gate / up cores release the previous row (the compute popped it after its gate / up); core 0, once
        // every one has, tells the senders
        if (is_ngu) {
            if (q > 0) {
                xb.reserve_back(KT);
            }
            noc_semaphore_inc(core0_xfree, 1);
        }
        if (is_core0) {
            noc_semaphore_wait_min(sem_xfree, NGU_CORES * (q + 1));
            *sem_xfreego = q + 1;
            noc_semaphore_set_multicast(
                get_semaphore(sem_xfreego_id),
                get_noc_multicast_addr(gx0, gy0, snd_x1, gy0, get_semaphore(sem_xfreego_id)),
                X_SENDERS - 1);
        }
        // each sender: its tilized stripe to the gate / up cores (its own row included), then its flag there
        if (x_sender) {
            noc_semaphore_wait_min(sem_xfreego, q + 1);
            xt.wait_front(X_PER_SENDER);
            const uint32_t src = xt.get_read_ptr();
            const uint32_t dst = x_l1 + x_first * X_TILE;
            noc_async_write_multicast_loopback_src(
                src, get_noc_multicast_addr(gx0, gy0, gx1, mc1_y1, dst), X_PER_SENDER * X_TILE, mc1_n);
            if (mc2_n > 0) {
                noc_async_write_multicast(
                    src, get_noc_multicast_addr(gx0, mc2_y, mc2_x1, mc2_y, dst), X_PER_SENDER * X_TILE, mc2_n);
            }
            noc_async_write_barrier();
            xt.pop_front(X_PER_SENDER);
            volatile tt_l1_ptr uint32_t* my_stripe =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(my_stripe_id));
            *my_stripe = q + 1;
            noc_semaphore_set_multicast(
                get_semaphore(my_stripe_id),
                get_noc_multicast_addr(gx0, gy0, gx1, mc1_y1, get_semaphore(my_stripe_id)),
                mc1_n - 1);
            if (mc2_n > 0) {
                noc_semaphore_set_multicast(
                    get_semaphore(my_stripe_id),
                    get_noc_multicast_addr(gx0, mc2_y, mc2_x1, mc2_y, get_semaphore(my_stripe_id)),
                    mc2_n);
            }
        }
    };
    auto x_wait = [&](uint32_t q) {
        if (is_ngu) {
            for (uint32_t s = 0; s < X_SENDERS; ++s) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_stripe0_id + s)), q + 1);
            }
            xb.push_back(KT);
        }
    };

    // prologue: the first pass's gate / up, then its x under them
    if (my_ngu != NONE) {
        gate.reserve_back(NB_GU * BLK_GU * TPC);
        if (UP_HERE) {
            up.reserve_back(NB_GU * BLK_GU * TPC);
        }
        issue_gu(pl[0]);
    }
    x_fetch(0);
    x_load(0);

    for (uint32_t p = 0; p < n_pass; ++p) {
        const uint32_t l = pl[p];
        // 1. the pass's gate / up land: to the compute block by block (before the row: the compute waits for it)
        if (my_ngu != NONE) {
            for (uint32_t b = 0; b < NB_GU; ++b) {
                noc_async_read_barrier_with_trid(TRID_GU + b);
                gate.push_back(BLK_GU * TPC);
                if (UP_HERE) {
                    up.push_back(BLK_GU * TPC);
                }
            }
        }
        // 2. all of the pass's down reads (the compute released the previous pass's down blocks before this gate / up)
        if (nd_count > 0) {
            down.reserve_back(NB_D * d_blk_tiles);
            issue_d(l);
        }
        // 2'. the next pass's rows of this sender's stripe (the compute tilizes them after this pass's gate / up)
        if (p + 1 < n_pass && !XONCE) {
            x_fetch(p + 1);
        }
        // 2''. the pass's row (loaded at step 7 of the pass before, or in the prologue)
        if (p == 0 || !XONCE) {
            x_wait(p);
        }
        // 3. / 4. this core's activated tile to core 0, then the next pass's gate / up before the gather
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
            if (p + 1 < n_pass) {
                gate.reserve_back(NB_GU * BLK_GU * TPC);
                if (UP_HERE) {
                    up.reserve_back(NB_GU * BLK_GU * TPC);
                }
                issue_gu(pl[p + 1]);
            }
        }
        // 4'. the next pass's row: the gate / up cores release this pass's (their compute popped it), core 0 tells
        // the senders, the senders multicast their stripes (under this pass's down stream and the next gate / up's)
        if (p + 1 < n_pass && !XONCE) {
            x_load(p + 1);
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
                noc_async_write_multicast_loopback_src(
                    stage_l1, get_noc_multicast_addr(gx0, gy0, gx1, gy1, slot), NT_GU * ACT_TILE, GRID_N);
                noc_async_write_barrier();
                *sem_actgo = p + 1;
                noc_semaphore_set_multicast(get_semaphore(sem_actgo_id), grid_actgo, GRID_N - 1);
            }
            noc_semaphore_wait_min(sem_actgo, p + 1);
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
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
