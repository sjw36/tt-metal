# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode pool's BFP8_ROWS rows (tt/v41/pool.py): the encoding, its round trip, and the row
scatter's bfp8 half-tile mode (kernels/scatter_rows.cpp mode 3). Judged exactly: the scatter moves bytes, so every
scattered row reads back bit for bit and every other row stays zero; bfp8-exact values re-encode to themselves (the
PP4 crossings carry a BFP8_ROWS pool's rows as bf16 and encode them again)."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.cache import KV_REGROUP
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
    if KV_REGROUP:  # V41_KV_REGROUP=1 (cache.py): block row i = dims 16 i .., then 256 + 16 i ..
        as_tiles = as_tiles.reshape(64, 16, 2, 16).permute(0, 2, 1, 3)
    assert torch.equal(as_tiles.reshape(64, K_DIM), exact)
    err = ((exact - kv).abs() / kv.abs().clamp_min(1e-30)).median().item()
    print(f"bfp8 rows: median relative error {err:.4f} against the fp32 values")


@pytest.mark.parametrize("dst_rows, n, stride, dst_base", [(96, 32, 0, 0), (2 * 1152, 16, 128, 130)])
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


@pytest.mark.parametrize("rows", [64, 65536 * 2 + 1024])
def test_replicated_zeros_bfp8_rows(device, rows):
    """cache.replicated_zeros keeps bfloat8_b only up to one block: past it, its slice_write leaves the tensor
    labelled bf16 (the pool allocates BFP8_ROWS with ttnn.zeros instead). Recorded as
    an expected failure past one block, so the behaviour stays visible."""
    from models.demos.deepseek_v3_d_p.tt.v41.cache import replicated_zeros

    t = replicated_zeros(device, rows, 32, ttnn.bfloat8_b, ttnn.TILE_LAYOUT)
    print(f"replicated_zeros({rows}, 32, bfloat8_b, TILE) -> {t.dtype} {t.layout} {tuple(t.shape)}")
    if rows > 65536 and t.dtype != ttnn.bfloat8_b:
        pytest.xfail("replicated_zeros past one block: labelled bf16")
    assert t.dtype == ttnn.bfloat8_b and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)


def test_bfp8_allocation_routes(device):
    """Which device-side allocation keeps bfloat8_b (diagnostic for replicated_zeros)."""
    shape = [1, 1, 132096, 32]
    a = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    print(f"allocate_tensor_on_device -> {a.dtype}")
    block = ttnn.from_torch(torch.zeros(1, 1, 65536, 32), device=device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    piece = ttnn.slice(block, [0, 0, 0, 0], [1, 1, 1024, 32])
    print(f"from_torch -> {block.dtype}; slice -> {piece.dtype}")
    ttnn.experimental.slice_write(block, a, [0, 0, 0, 0], [1, 1, 65536, 32], [1, 1, 1, 1])
    print(f"after slice_write -> {a.dtype}")
    z = ttnn.zeros(
        shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    print(f"ttnn.zeros -> {z.dtype}; all zero {bool((ttnn.to_torch(z) == 0).all())}")


def _rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def _peak_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def test_bfp8_allocation_host_memory(device):
    """Host memory of the bfp8 pool's allocation routes for a 2.2 GB bfloat8_b tensor: the pool
    must not stage its whole size on the host."""
    import gc

    shape = [1, 1, 2048 * 1024, 32]  # 2,228 MB of bfp8 tiles
    for name, make in (
        (
            "ttnn.zeros",
            lambda: ttnn.zeros(
                shape,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
        ),
        (
            "ttnn.full",
            lambda: ttnn.full(
                shape,
                0.0,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
        ),
        (
            "allocate+zeros_like",
            lambda: ttnn.zeros_like(
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape(shape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
                )
            ),
        ),
    ):
        gc.collect()
        before = _rss_gb()
        try:
            t = make()
            ttnn.synchronize_device(device)
            after = _rss_gb()
            print(
                f"{name}: dtype {t.dtype}, host RSS {before:.2f} -> {after:.2f} GB, process peak so far {_peak_gb():.2f} GB"
            )
            ttnn.deallocate(t)
            del t
        except Exception as e:
            print(f"{name}: failed {type(e).__name__}: {str(e)[:200]}")
