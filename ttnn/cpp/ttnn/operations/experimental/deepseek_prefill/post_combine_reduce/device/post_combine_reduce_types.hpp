// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/host_api.hpp>

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

struct PostCombineReduceParams {
    uint32_t expert_dim;
    tt::tt_metal::MemoryConfig output_memory_config;
    // Cores a 32-token chunk is split over along the embedding: 1 (one core a chunk, the original program) or a
    // divisor of emb_dim / 1024, each core taking emb_dim / emb_split columns (whole 1,024-element groups) of every
    // token of its chunk. The per-element arithmetic and its order are the same for every split.
    uint32_t emb_split = 1;
    // 0 (the original program): the reader fetches one (token, expert) row and the writer one weight at a time, each
    // read waited on before the next. 1: both issue a token's num_experts reads at once and wait once, into CBs of
    // two tokens' pages (the same bytes into the same pages in the same order; the compute kernel is unchanged).
    uint32_t read_batch = 0;
};

struct PostCombineReduceInputs {
    ttnn::Tensor combine_output;
    ttnn::Tensor weights;
    // Optional tensors driving the dispatch-table-based expert skip (DeepSeek).
    // When omitted, the kernel falls back to skipping experts whose routing
    // weight is exactly zero (GPT-OSS). Both must be supplied together.
    std::optional<ttnn::Tensor> indices;
    std::optional<ttnn::Tensor> expert_dispatch_table;
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce
