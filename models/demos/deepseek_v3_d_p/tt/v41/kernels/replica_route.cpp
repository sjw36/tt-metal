// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fused routing setup of the DeepSeek-V4.1 decode MoE with replicated experts (tt/v41/expert_replica.py
// replica_route, ``V41_EP_REPLICAS`` with ``V41_EP_ROUTE_OFFSETS=1``). One program on one core does what
// replica_choice.cpp, ``masked_bincount`` and ``offset_cumsum`` (with its histogram all-gather) do in sequence:
//
//   ``idx`` is the SP all-gather of the column's index tiles (H chips' TPC uint16 tiles each, chip h's at pages
//   h * TPC ..): columns [0, K) the gate's slot ids, the pad rows the sentinel E. Every chip of the stage reads the
//   same selections, so every chip computes the same choice (replica_choice.cpp's):
//
//     selected  = the distinct slot ids < E over every row of every chip
//     load[c]   = 0; each single-homed selected slot s: load[first[s] / EPCV] += 1
//     each two-homed selected slot, in the table's order: to the home of the smaller load (a tie to the first)
//
//   then EVERY chip's tiles are remapped in L1 to virtual ids (v = choice[e], or EV for an id >= E), and over them,
//   as route_offsets.cpp computes offset_cumsum's figures from masked_bincount's histograms:
//
//     total[v]  = count of (h, t, j) with v < EV and mask[v] >= 0           (masked_bincount summed over the column)
//     local[v]  = the same over h < pin                                       (the chips before this one)
//     region[v] = exclusive prefix over each run of EPCV experts of (total rounded up to 32 rows)
//     offset[v] = region[v] + local[v]
//
// Outputs: this chip's own remapped tiles (``vout``, TPC uint16 tiles: the virtual MoE's index tiles, as
// replica_choice.cpp writes them) and three uint32 row-major pages of EV words (``offsets``, ``totals``,
// ``region``). Every row of every tile is counted: the pad rows carry the sentinel, which the remap sends to EV.
// ``table`` (int32, 3 E words): first[s], second[s] (0xFFFFFFFF single-homed), order[0 .. E). ``mask`` is the
// chip's row of the virtual expert dispatch table (int32, >= 0 for the experts of this group; it may carry a
// trailing sentinel column).
//
// compile_time_args = [cb_scratch, E, EV, K, H, TPC, EPCV, CHIPS, MASK_BYTES, TensorAccessorArgs(idx)..., (table)...,
//                      (mask)..., (pin)..., (vout)..., (offsets)..., (totals)..., (region)...]
// runtime args      = [idx_addr, table_addr, mask_addr, pin_addr, vout_addr, offsets_addr, totals_addr, region_addr]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t idx_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t mask_addr = get_arg_val<uint32_t>(2);
    const uint32_t pin_addr = get_arg_val<uint32_t>(3);
    const uint32_t vout_addr = get_arg_val<uint32_t>(4);
    const uint32_t offsets_addr = get_arg_val<uint32_t>(5);
    const uint32_t totals_addr = get_arg_val<uint32_t>(6);
    const uint32_t region_addr = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t E = get_compile_time_arg_val(1);
    constexpr uint32_t EV = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t H = get_compile_time_arg_val(4);
    constexpr uint32_t TPC = get_compile_time_arg_val(5);
    constexpr uint32_t EPCV = get_compile_time_arg_val(6);
    constexpr uint32_t CHIPS = get_compile_time_arg_val(7);
    constexpr uint32_t MASK_BYTES = get_compile_time_arg_val(8);
    constexpr auto idx_args = TensorAccessorArgs<9>();
    constexpr auto table_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto pin_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto vout_args = TensorAccessorArgs<pin_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<vout_args.next_compile_time_args_offset()>();
    constexpr auto totals_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto region_args = TensorAccessorArgs<totals_args.next_compile_time_args_offset()>();
    constexpr uint32_t U16_TILE = 2048;
    constexpr uint32_t NONE = 0xFFFFFFFFu;
    constexpr uint32_t WORDS = EV * 4;
    constexpr uint32_t TABLE_L1 = (3 * E * 4 + 63) & ~63u;
    constexpr uint32_t MASK_L1 = (MASK_BYTES + 63) & ~63u;
    static_assert(K <= 16, "the slot ids sit in each tile's left faces");
    static_assert(CHIPS <= 16, "the loads");
    static_assert(EV % EPCV == 0, "the region runs tile the virtual experts");

    const auto idx = TensorAccessor(idx_args, idx_addr);
    const auto table = TensorAccessor(table_args, table_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);
    const auto pin = TensorAccessor(pin_args, pin_addr);
    const auto vout = TensorAccessor(vout_args, vout_addr);
    const auto offsets = TensorAccessor(offsets_args, offsets_addr);
    const auto totals = TensorAccessor(totals_args, totals_addr);
    const auto region = TensorAccessor(region_args, region_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t base = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t tiles_l1 = base;
    const uint32_t table_l1 = tiles_l1 + H * TPC * U16_TILE;
    const uint32_t mask_l1 = table_l1 + TABLE_L1;
    const uint32_t pin_l1 = mask_l1 + MASK_L1;
    const uint32_t choice_l1 = pin_l1 + 64;
    const uint32_t sel_l1 = choice_l1 + E * 4;
    const uint32_t total_l1 = sel_l1 + ((E + 63) & ~63u);
    const uint32_t local_l1 = total_l1 + WORDS;
    const uint32_t out_l1 = local_l1 + WORDS;

    for (uint32_t p = 0; p < H * TPC; ++p) {
        noc_async_read(idx.get_noc_addr(p, 0), tiles_l1 + p * U16_TILE, U16_TILE);
    }
    noc_async_read(table.get_noc_addr(0, 0), table_l1, 3 * E * 4);
    noc_async_read(mask.get_noc_addr(0, 0), mask_l1, MASK_BYTES);
    noc_async_read(pin.get_noc_addr(0, 0), pin_l1, 32);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles_l1);
    volatile tt_l1_ptr uint32_t* first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1);
    volatile tt_l1_ptr uint32_t* second = first + E;
    volatile tt_l1_ptr uint32_t* order = first + 2 * E;
    volatile tt_l1_ptr int32_t* in_group = reinterpret_cast<volatile tt_l1_ptr int32_t*>(mask_l1);
    const uint32_t my_rank = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pin_l1);
    volatile tt_l1_ptr uint32_t* choice = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(choice_l1);
    volatile tt_l1_ptr uint8_t* sel = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(sel_l1);
    volatile tt_l1_ptr uint32_t* total = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(total_l1);
    volatile tt_l1_ptr uint32_t* local = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_l1);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);

    // uint16 tile: four 16 x 16 faces, (fy, fx) at element fy * 512 + fx * 256; column j < 16 is face column 0;
    // row t of a chip's TPC tiles is tile t / 32
    auto row_of = [&](uint32_t h, uint32_t t) {
        return tiles + h * TPC * (U16_TILE / 2) + ((t >> 5) << 10) + (((t >> 4) & 1) << 9) + ((t & 15) << 4);
    };

    // 1. the step's distinct slots (replica_choice.cpp)
    for (uint32_t e = 0; e < E; ++e) {
        sel[e] = 0;
    }
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t t = 0; t < TPC * 32; ++t) {
            volatile tt_l1_ptr uint16_t* row = row_of(h, t);
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t e = row[j];
                if (e < E) {
                    sel[e] = 1;
                }
            }
        }
    }
    // 2. the choice: single-homed first, then the two-homed in the table's order to the less loaded home
    uint32_t load[CHIPS];
    for (uint32_t c = 0; c < CHIPS; ++c) {
        load[c] = 0;
    }
    for (uint32_t e = 0; e < E; ++e) {
        choice[e] = first[e];
        if (sel[e] && second[e] == NONE) {
            load[first[e] / EPCV] += 1;
        }
    }
    for (uint32_t i = 0; i < E; ++i) {
        const uint32_t e = order[i];
        if (e < E && sel[e] && second[e] != NONE) {
            const uint32_t a = first[e] / EPCV, b = second[e] / EPCV;
            if (load[b] < load[a]) {
                load[b] += 1;
                choice[e] = second[e];
            } else {
                load[a] += 1;
            }
        }
    }
    // 3. every chip's tiles to virtual ids, in place, and the histograms over them (masked_bincount's count over
    // every row, offset_cumsum's sum over the column and prefix over the chips before this one)
    for (uint32_t v = 0; v < EV; ++v) {
        total[v] = 0;
        local[v] = 0;
    }
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t t = 0; t < TPC * 32; ++t) {
            volatile tt_l1_ptr uint16_t* row = row_of(h, t);
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t e = row[j];
                const uint32_t v = (e < E) ? choice[e] : EV;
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
    // 4. this chip's own tiles out
    for (uint32_t p = 0; p < TPC; ++p) {
        noc_async_write(tiles_l1 + (my_rank * TPC + p) * U16_TILE, vout.get_noc_addr(p, 0), U16_TILE);
    }
    // 5. totals, region offsets, dispatch offsets (route_offsets.cpp's arithmetic)
    for (uint32_t v = 0; v < EV; ++v) {
        out[v] = total[v];
    }
    noc_async_write(out_l1, totals.get_noc_addr(0, 0), WORDS);
    noc_async_write_barrier();
    for (uint32_t g = 0; g < EV / EPCV; ++g) {
        uint32_t prefix = 0;
        for (uint32_t i = 0; i < EPCV; ++i) {
            const uint32_t v = g * EPCV + i;
            out[v] = prefix;
            prefix += (total[v] + 31) / 32 * 32;
        }
    }
    noc_async_write(out_l1, region.get_noc_addr(0, 0), WORDS);
    noc_async_write_barrier();
    for (uint32_t v = 0; v < EV; ++v) {
        out[v] += local[v];
    }
    noc_async_write(out_l1, offsets.get_noc_addr(0, 0), WORDS);
    noc_async_write_barrier();
}
