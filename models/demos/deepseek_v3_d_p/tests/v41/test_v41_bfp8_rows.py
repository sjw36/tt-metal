# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode pool's BFP8_ROWS rows (tt/v41/pool.py): the encoding, its round trip, and the row
scatter's bfp8 half-tile mode (kernels/scatter_rows.cpp mode 3). Judged exactly: the scatter moves bytes, so every
scattered row reads back bit for bit and every other row stays zero; bfp8-exact values re-encode to themselves (the
PP4 crossings carry a BFP8_ROWS pool's rows as bf16 and encode them again)."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.pool import SENTINEL, from_bfp8_rows, scatter_rows, to_bfp8_rows

K_DIM = 512


def _bf16_rows(device, rows):
    return ttnn.from_torch(
        rows.to(torch.bfloat16).view(1, 1, *rows.shape),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def test_bfp8_rows_round_trip_is_exact(device):
    """to_bfp8_rows of bfp8-exact values reproduces the same values (the crossing re-encodes carried rows)."""
    gen = torch.Generator().manual_seed(3)
    kv = torch.randn(64, K_DIM, generator=gen) * torch.logspace(-4, 2, K_DIM).view(1, -1)
    cache = to_bfp8_rows(_bf16_rows(device, kv))
    exact_dev = from_bfp8_rows(cache)
    exact = ttnn.to_torch(exact_dev).float()[0, 0]
    again = ttnn.to_torch(from_bfp8_rows(to_bfp8_rows(exact_dev))).float()[0, 0]
    assert torch.equal(again, exact)
    # and the half-tile layout: row r is face pair r % 2 of tile r // 2, so the cache reads back as the rows
    as_tiles = ttnn.to_torch(cache).float()[0, 0]  # [16 * 64, 32]: the logical [64, 512] rows in 16 x 32 blocks
    assert torch.equal(as_tiles.reshape(64, K_DIM), exact)
    err = ((exact - kv).abs() / kv.abs().clamp_min(1e-30)).median().item()
    print(f"bfp8 rows: median relative error {err:.4f} against the fp32 values")


@pytest.mark.parametrize("dst_rows, n, stride, dst_base", [(96, 32, 0, 0), (2 * 1152, 16, 1152, 130)])
def test_scatter_rows_bfp8_half_tiles(device, dst_rows, n, stride, dst_base):
    gen = torch.Generator().manual_seed(11)
    src_vals = torch.randn(32, K_DIM, generator=gen)
    src = to_bfp8_rows(_bf16_rows(device, src_vals))
    exact = ttnn.to_torch(from_bfp8_rows(src)).float()[0, 0]
    span = dst_rows - dst_base - (n - 1) * stride
    targets = torch.randperm(span, generator=gen)[:n].to(torch.int64)
    targets[3] = SENTINEL  # skipped
    idx_host = targets.clone()
    idx_host[idx_host == SENTINEL] = -1
    idx = ttnn.from_torch(
        idx_host.to(torch.int32).view(1, 1, 1, n), device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    dst = to_bfp8_rows(_bf16_rows(device, torch.zeros(dst_rows, K_DIM)))
    scatter_rows(src, dst, idx, dst_base=dst_base, stride=stride, rows=n)
    got = ttnn.to_torch(from_bfp8_rows(dst)).float()[0, 0]
    want = torch.zeros(dst_rows, K_DIM)
    for i in range(n):
        if int(targets[i]) != SENTINEL:
            want[dst_base + i * stride + int(targets[i])] = exact[i]
    assert torch.equal(got, want)
