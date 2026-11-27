// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_combine_input_id = tt::CBIndex::c_0;

constexpr uint32_t num_experts = get_compile_time_arg_val(0);
// Number of tile-sized CB pages needed to hold one row of emb_dim elements
// (ceil(emb_dim / 1024) when emb_dim is a multiple of 32 but not 1024).
constexpr uint32_t emb_dim_cb_tiles = get_compile_time_arg_val(1);
// Raw byte count of one emb_dim row (or of this core's part of it under emb_split) — used for the NoC read so we
// transfer exactly those bytes and tolerate non-1024-aligned embedding dims.
constexpr uint32_t emb_dim_bytes = get_compile_time_arg_val(2);
constexpr auto combine_accessor_args = TensorAccessorArgs<3>();
// post_combine_reduce's read_batch: a token's num_experts rows issued together and waited on once
constexpr bool read_batch = get_compile_time_arg_val(combine_accessor_args.next_compile_time_args_offset()) != 0;

constexpr uint32_t TOKENS_PER_CHUNK = 32;

void kernel_main() {
    uint32_t combine_addr = get_arg_val<uint32_t>(0);
    uint32_t token_start_idx = get_arg_val<uint32_t>(1);
    uint32_t num_chunks = get_arg_val<uint32_t>(2);
    // byte offset of this core's part of each token row (post_combine_reduce's emb_split; 0 when unsplit)
    const uint32_t part_byte_offset = get_arg_val<uint32_t>(3);

    Noc noc;
    CircularBuffer cb_combine_input(cb_combine_input_id);

    const auto combine_addrg = TensorAccessor(combine_accessor_args, combine_addr);

    for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
        for (uint32_t token_idx = 0; token_idx < TOKENS_PER_CHUNK; ++token_idx) {
            uint32_t global_token_idx = token_start_idx + token_idx;

            if constexpr (read_batch) {
                cb_combine_input.reserve_back(num_experts * emb_dim_cb_tiles);
                const uint32_t base = cb_combine_input.get_write_ptr();
                const uint32_t stride = emb_dim_cb_tiles * get_tile_size(cb_combine_input_id);
                for (uint32_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
                    uint32_t expert_page_idx = global_token_idx * num_experts + expert_idx;
                    noc_async_read(
                        combine_addrg.get_noc_addr(expert_page_idx, part_byte_offset),
                        base + expert_idx * stride,
                        emb_dim_bytes);
                }
                noc_async_read_barrier();
                cb_combine_input.push_back(num_experts * emb_dim_cb_tiles);
                continue;
            }
            for (uint32_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
                cb_combine_input.reserve_back(emb_dim_cb_tiles);

                uint32_t expert_page_idx = global_token_idx * num_experts + expert_idx;
                noc_async_read(
                    combine_addrg.get_noc_addr(expert_page_idx, part_byte_offset),
                    cb_combine_input.get_write_ptr(),
                    emb_dim_bytes);
                noc_async_read_barrier();
                cb_combine_input.push_back(emb_dim_cb_tiles);
            }
        }
        token_start_idx += TOKENS_PER_CHUNK;
    }
}
