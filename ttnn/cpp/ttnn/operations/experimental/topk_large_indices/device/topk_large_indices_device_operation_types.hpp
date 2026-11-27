// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <optional>

#include <tt-metalium/sub_device_types.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::topk_large_indices {

inline uint32_t flattened_rows_excluding_last_dim(const ttnn::Shape& shape) {
    uint64_t rows = 1;
    for (uint32_t i = 0; i + 1 < shape.rank(); ++i) {
        const auto dim = shape[i];
        TT_FATAL(
            dim == 0 || rows <= std::numeric_limits<uint32_t>::max() / dim,
            "topk_large_indices flattened leading dimensions must fit in uint32_t rows; got shape {}",
            shape);
        rows *= dim;
    }
    return static_cast<uint32_t>(rows);
}

struct operation_attributes_t {
    uint32_t k{};
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id;
    std::optional<CoreRangeSet> sub_core_grid;
    tt::tt_metal::SubDeviceManagerId subdevice_manager_id;
    CoreRangeSet resolved_worker_core_grid;
    // Restrict the search to the first `valid_length` columns of each row instead of the full last
    // dimension. Lets top-k run over the real prefix of an over-allocated row (whose tail may be stale)
    // without physically slicing the input. nullopt = search the full width. Runtime-only (hash-excluded,
    // validated on cache hit) so a serving loop growing valid_length reuses one program.
    std::optional<uint32_t> valid_length;
    // Constant added to valid_length_tensor[0] on-device. Included in the program hash.
    uint32_t valid_length_offset{0};
    // Full-width order for a valid_length_tensor bound (0 = off, today's bounded scan). The Classic body merges
    // unstamped, so a full-width row's trailing all -inf chunks permute equal survivors at every merge; a bounded
    // scan that skips them returns the same set in another order. 1 ("replay"): the reader writes -inf chunks to
    // L1 for every chunk past the bound and compute processes them exactly as the full width does, so the output
    // is the full-width call's bit for bit; only the DRAM reads of those chunks are saved. 2 ("merge"): those
    // chunks skip the copy's sort and index stamp and run only the merge and rebuild, which is what moves the
    // finite survivors; their -inf lanes come back as the sentinel either way. 3 to 66: as 2, with the number of
    // those chunks taken modulo P = tail_order - 2 (a probe of a period P of the merge of an all -inf chunk,
    // exact only if the period holds). Hashed (a compile arg).
    uint32_t tail_order{0};
};

struct tensor_args_t {
    Tensor input_tensor;
    // Optional 1-element UINT32 row-major DRAM tensor used for trace-safe valid lengths.
    std::optional<Tensor> valid_length_tensor{std::nullopt};
    bool has_valid_length_metadata() const { return valid_length_tensor.has_value(); }
    // Optional 1-element UINT32 row-major DRAM tensor holding the REAL token end. Without it the derived
    // search length is valid_length_tensor[0] + valid_length_offset, i.e. the end of the PADDED window, so
    // a partial chunk ranks columns the request never wrote. Supply it and the search length is capped at
    // ceil32(valid_end), matching the score op's own cap -- pass BOTH ops the same bound or they drift: a
    // looser score with a tighter top-k drops real keys, the reverse ranks a stale tail.
    std::optional<Tensor> valid_end_tensor{std::nullopt};
    bool has_valid_end_metadata() const { return valid_end_tensor.has_value(); }
};

using tensor_return_value_t = Tensor;
using spec_return_value_t = tt::tt_metal::TensorSpec;

}  // namespace ttnn::operations::experimental::topk_large_indices
