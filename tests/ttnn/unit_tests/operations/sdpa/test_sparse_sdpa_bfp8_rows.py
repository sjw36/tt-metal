# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_sdpa over a BFP8_ROWS cache.

The cache is a bfloat8_b TILE tensor [1, 1, 16 * T, 32]: T rows of 512, row r the 16 x 32 block of face pair r % 2 of
tile r // 2 (so a host [T, 512] tensor viewed as [16 * T, 32] is exactly that layout). The BFP8_ROWS gather moves
bytes and changes no value, so the op over a BFP8_ROWS cache must equal, bit for bit, the op over a bf16 cache
holding the same (bfp8-exact) values: the K tiles carry identical values either way. That is the bar; the golden
PCC is reported beside it.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import golden, pcc, to_dev
from ttnn.operations.transformer_golden import MASKED_INDEX

K_DIM = 512


def _bfp8_cache(device, kv):
    """kv [T, 512] -> (the BFP8_ROWS device cache, the bf16 device cache of its exact values, those values)."""
    T = kv.shape[0]
    cache = ttnn.from_torch(
        kv.reshape(1, 1, 16 * T, 32),
        device=device,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    exact = ttnn.to_torch(cache).float().reshape(T, K_DIM)
    return cache, to_dev(exact.to(torch.bfloat16).view(1, 1, T, K_DIM), device, ttnn.bfloat16), exact


def _indices(S, topk, T, n_valid, gen):
    indices = torch.full((1, 1, S, topk), MASKED_INDEX, dtype=torch.int64)
    for s in range(S):
        nv = max(1, min(topk, n_valid(s)))
        indices[0, 0, s, :nv] = torch.randperm(T, generator=gen)[:nv]
    return indices


def _sdpa(q, kv, idx, fmt, k_chunk):
    return ttnn.transformer.sparse_sdpa(q, kv, idx, K_DIM, kv_format=fmt, scale=K_DIM**-0.5, k_chunk_size=k_chunk)


@pytest.mark.parametrize(
    "H, S, T, topk, k_chunk, valid",
    [
        (32, 32, 2048, 640, 128, "full"),  # the decode step's shape: window 128 + top-k 512, every key valid
        (32, 32, 2048, 640, 128, "ragged"),  # sentinel tails of every length, mid-tile boundaries
        (32, 8, 1024, 256, 64, "ragged"),
        (64, 4, 4096, 512, 128, "ragged"),  # two query tile-rows
    ],
)
def test_sparse_sdpa_bfp8_rows_equals_bf16_of_the_same_values(device, H, S, T, topk, k_chunk, valid):
    gen = torch.Generator().manual_seed(7)
    q = torch.randn(1, H, S, K_DIM, generator=gen)
    kv = torch.randn(T, K_DIM, generator=gen) * torch.logspace(-3, 1, K_DIM).view(1, -1)  # spread exponents
    n_valid = (lambda s: topk) if valid == "full" else (lambda s: 1 + (s * 37) % topk)
    indices = _indices(S, topk, T, n_valid, gen)
    cache, exact_dev, exact = _bfp8_cache(device, kv)
    tt_q = to_dev(q.to(torch.bfloat16), device, ttnn.bfloat16)
    tt_idx = to_dev(indices.to(torch.int32), device, ttnn.uint32)

    out_bfp8 = ttnn.to_torch(_sdpa(tt_q, cache, tt_idx, ttnn.transformer.SparseKVFormat.BFP8_ROWS, k_chunk))
    out_bf16 = ttnn.to_torch(_sdpa(tt_q, exact_dev, tt_idx, ttnn.transformer.SparseKVFormat.BF16, k_chunk))
    ref = golden(q.to(torch.bfloat16).float(), exact.view(1, 1, T, K_DIM), indices, K_DIM**-0.5, K_DIM)
    diff = (out_bfp8.float() - out_bf16.float()).abs().max().item()
    print(
        f"BFP8_ROWS vs BF16 of the same values: max |diff| {diff}, equal {torch.equal(out_bfp8, out_bf16)}; "
        f"PCC to golden bfp8 {pcc(out_bfp8, ref):.6f}, bf16 {pcc(out_bf16, ref):.6f}"
    )
    assert torch.equal(out_bfp8, out_bf16)
    assert pcc(out_bfp8, ref) > 0.99
