// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The per-step choice of home of the DeepSeek-V4.1 decode MoE's replicated experts (tt/v41/expert_replica.py
// replica_choice, ``V41_EP_REPLICAS``).
// ``idx`` is the SP all-gather of the column's index tiles: H chips' TPC uint16 tiles each (chip h's at pages
// h * TPC ..), columns [0, K) the gate's slot ids, the pad rows the sentinel E. Every chip of the stage reads the
// same selections (the TP columns hold the same rows), so every chip computes the same choice:
//
//   selected  = the distinct slot ids < E over every row of every chip
//   load[c]   = 0 for the CHIPS stage chips; each single-homed selected slot s: load[first[s] / EPCV] += 1
//   then each two-homed selected slot, in the table's order: to the home of the smaller load (a tie to the first),
//             that load += 1
//
// and writes this chip's own tiles (pin element 0 = its SP position) with every slot id replaced by its chosen
// virtual id and every id >= E by EV (the virtual MoE's sentinel). ``table`` (int32, 3 E words): first[s], second[s]
// (0xFFFFFFFF single-homed), order[0 .. E). One core, one pass over at most H * TPC * 32 * K ids.
//
// compile_time_args = [cb_scratch, E, EV, K, H, TPC, EPCV, CHIPS, TensorAccessorArgs(idx)..., (table)..., (pin)...,
//                      (out)...]
// runtime args      = [idx_addr, table_addr, pin_addr, out_addr]

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t idx_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t pin_addr = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t E = get_compile_time_arg_val(1);
    constexpr uint32_t EV = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t H = get_compile_time_arg_val(4);
    constexpr uint32_t TPC = get_compile_time_arg_val(5);
    constexpr uint32_t EPCV = get_compile_time_arg_val(6);
    constexpr uint32_t CHIPS = get_compile_time_arg_val(7);
    constexpr auto idx_args = TensorAccessorArgs<8>();
    constexpr auto table_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto pin_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pin_args.next_compile_time_args_offset()>();
    constexpr uint32_t U16_TILE = 2048;
    constexpr uint32_t NONE = 0xFFFFFFFFu;
    static_assert(K <= 16, "the slot ids sit in each tile's left faces");
    static_assert(CHIPS <= 16, "the loads");

    const auto idx = TensorAccessor(idx_args, idx_addr);
    const auto table = TensorAccessor(table_args, table_addr);
    const auto pin = TensorAccessor(pin_args, pin_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t base = (scratch.get_write_ptr() + 63) & ~63u;
    const uint32_t tiles_l1 = base;
    const uint32_t table_l1 = tiles_l1 + H * TPC * U16_TILE;
    const uint32_t pin_l1 = table_l1 + ((3 * E * 4 + 63) & ~63u);
    const uint32_t choice_l1 = pin_l1 + 64;
    const uint32_t sel_l1 = choice_l1 + E * 4;

    for (uint32_t p = 0; p < H * TPC; ++p) {
        noc_async_read(idx.get_noc_addr(p, 0), tiles_l1 + p * U16_TILE, U16_TILE);
    }
    noc_async_read(table.get_noc_addr(0, 0), table_l1, 3 * E * 4);
    noc_async_read(pin.get_noc_addr(0, 0), pin_l1, 32);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles_l1);
    volatile tt_l1_ptr uint32_t* first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1);
    volatile tt_l1_ptr uint32_t* second = first + E;
    volatile tt_l1_ptr uint32_t* order = first + 2 * E;
    const uint32_t my_rank = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pin_l1);
    volatile tt_l1_ptr uint32_t* choice = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(choice_l1);
    volatile tt_l1_ptr uint8_t* sel = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(sel_l1);

    for (uint32_t e = 0; e < E; ++e) {
        sel[e] = 0;
    }
    // uint16 tile: four 16 x 16 faces, (fy, fx) at element fy * 512 + fx * 256; column j < 16 is face column 0;
    // row t of a chip's TPC tiles is tile t / 32
    auto row_of = [&](uint32_t h, uint32_t t) {
        return tiles + h * TPC * (U16_TILE / 2) + ((t >> 5) << 10) + (((t >> 4) & 1) << 9) + ((t & 15) << 4);
    };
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
    // this chip's own tiles, remapped in place, then written out (the other columns of the tiles copied as read)
    for (uint32_t t = 0; t < TPC * 32; ++t) {
        volatile tt_l1_ptr uint16_t* row = row_of(my_rank, t);
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t e = row[j];
            row[j] = static_cast<uint16_t>(e < E ? choice[e] : EV);
        }
    }
    for (uint32_t p = 0; p < TPC; ++p) {
        noc_async_write(tiles_l1 + (my_rank * TPC + p) * U16_TILE, out.get_noc_addr(p, 0), U16_TILE);
    }
    noc_async_write_barrier();
}
