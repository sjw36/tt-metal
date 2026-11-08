# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The ops a bfp8 decode pool changes in the PP4 decode step, alone, at the step's per-chip shapes, bf16 against
bfp8.

A 32-resident PP4 decode step runs, per chip and per compressed layer, one ``sparse_sdpa`` over the layer's KV source
pool, one encode and one ``scatter_rows`` of the 32-row window tile, and, at a KV source, one more encode and scatter
of the compressed row (``tt/v41/batch_decode.py`` ``_attention``); a stage that exports or imports a source's row
across a boundary converts it once a step (``tests/v41/pp4_decode.py``). The cases, one op and one format each:

* ``sdpa_<fmt>``: ``sparse_sdpa`` with q ``[1, 32, 32, 512]`` (32 heads, the 32-row tile), the pool of literal stage
  2's source 20 at ``V41_PP4_MAX_SEQ`` 5,120 and 16 slots a mesh row (slot rows 10 rings x 128 + 5,120 compressed
  rows: T = 102,400 logical rows), 640 index entries a row (the window ring's 128, then 512 selected compressed
  rows), k_chunk 128, the attention sink; rows 0-15 (the slots) have all 640 keys valid, rows 16-31 (the tile's
  padding) only user 0's window, as the step's ``pad_topk`` makes them. BF16 over a bf16 cache, BFP8_ROWS over a
  bfp8 cache of the same bfp8-exact values (``test_sparse_sdpa_bfp8_rows.py``'s construction).
* ``encode_<fmt>``: the step's ``_encode`` of a ``[1, 1, 32, 512]`` bf16 tile: ``to_layout`` row-major (bf16) or
  ``pool.to_bfp8_rows`` (row-major, reshape to ``[1, 1, 512, 32]``, tilize to bfloat8_b).
* ``scatter_<fmt>``: ``pool.scatter_rows`` of the encoded tile's 16 slot rows into that pool at ring slot ``t``,
  stride the slot rows (``mode`` 0 against the half-tile mode 3).
* ``cross_<fmt>``: a crossing row's export and import a step: bf16 ``ttnn.copy`` into the envelope; bfp8
  ``from_bfp8_rows``, the copy, and ``to_bfp8_rows`` on the receiving side.

``V41_STEP_ITERS`` (50) timed calls after ``V41_STEP_WARM`` (3) warm ones, each followed by a device synchronize;
the device profiler (when on) is read after the warm calls and after the timed ones, and the test logs
``V41_STEP_OP_RESULT`` with the per-call wall median (host-visible, dispatch included; the profiler's kernel
durations are the figure). Run one case a process under the profiler (the optimize skill's rule).
"""

import json
import os
import statistics
import time

import pytest
import torch
from loguru import logger
from ttnn.operations.transformer_golden import MASKED_INDEX

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.pool import from_bfp8_rows, scatter_rows, to_bfp8_rows
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import to_dev

K_DIM = 512
ROWS = 32  # the decode tile
USERS = 16  # slots a mesh row at 32 residents
RING = 128
LAYERS = 10  # source 20's consumer layers on literal stage 2
CAP = 5120  # compressed rows a slot at max_seq 5,120, ratio code 1
SLOT_ROWS = RING * LAYERS + CAP
T = USERS * SLOT_ROWS
TOPK = 512
VALID_COMP = 1056  # compressed rows written after a 1,023-token prompt and a few steps (the selection's range)
ITERS = int(os.environ.get("V41_STEP_ITERS", 50))
WARM = int(os.environ.get("V41_STEP_WARM", 3))
PROFILED = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"


def _read_profiler(device):
    if PROFILED:
        ttnn.ReadDeviceProfiler(device)


def _pool_values(gen):
    kv = torch.randn(T, K_DIM, generator=gen) * torch.logspace(-3, 1, K_DIM).view(1, -1)
    return kv


def _bfp8_pool(device, kv):
    """kv [T, 512] -> the BFP8_ROWS cache and the bfp8-exact values (test construction)."""
    cache = ttnn.from_torch(
        kv.reshape(1, 1, 16 * T, 32),
        device=device,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return cache, ttnn.to_torch(cache).reshape(T, K_DIM)


def _indices(gen):
    """[1, 1, 32, 640]: window ring of user u (rows u < 16; pad rows user 0) then 512 of its compressed rows."""
    idx = torch.full((1, 1, ROWS, RING + TOPK), MASKED_INDEX, dtype=torch.int64)
    for r in range(ROWS):
        u = min(r, USERS - 1) if r < USERS else 0
        base = u * SLOT_ROWS
        ring_base = base + RING * 0  # layer 20's ring, the first of the source's consumers
        idx[0, 0, r, :RING] = torch.arange(RING) + ring_base
        if r < USERS:
            idx[0, 0, r, RING:] = base + RING * LAYERS + torch.randperm(VALID_COMP, generator=gen)[:TOPK]
    return idx


def _time(device, fn):
    for _ in range(WARM):
        fn()
    ttnn.synchronize_device(device)
    _read_profiler(device)
    walls = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        fn()
        ttnn.synchronize_device(device)
        walls.append(time.perf_counter() - t0)
    _read_profiler(device)
    return walls


def _report(case, walls, **extra):
    rec = {
        "case": case,
        "iters": len(walls),
        "warm": WARM,
        "wall_median_us": round(statistics.median(walls) * 1e6, 1),
        "wall_min_us": round(min(walls) * 1e6, 1),
        "profiled": PROFILED,
        **extra,
    }
    logger.info("V41_STEP_OP_RESULT " + json.dumps(rec))


@pytest.mark.parametrize("fmt", ["bf16", "bfp8"])
def test_sdpa(device, fmt):
    gen = torch.Generator().manual_seed(7)
    q = torch.randn(1, 32, ROWS, K_DIM, generator=gen).to(torch.bfloat16)
    kv = _pool_values(gen)
    idx = _indices(gen)
    sink = torch.randn(32, generator=gen)
    if fmt == "bfp8":
        cache, _ = _bfp8_pool(device, kv)
        kv_format = ttnn.transformer.SparseKVFormat.BFP8_ROWS
    else:
        # the same bfp8-exact values in a bf16 cache (bfp8 rounding done on device, as in test)
        tmp, exact = _bfp8_pool(device, kv)
        ttnn.deallocate(tmp)
        cache = to_dev(exact.to(torch.bfloat16).view(1, 1, T, K_DIM), device, ttnn.bfloat16)
        kv_format = ttnn.transformer.SparseKVFormat.BF16
    tt_q = to_dev(q, device, ttnn.bfloat16)
    tt_idx = to_dev(idx.to(torch.int32), device, ttnn.uint32)
    tt_sink = to_dev(sink.reshape(1, 1, 1, 32).to(torch.bfloat16), device, ttnn.bfloat16)  # row-major, as the step
    out = []

    def call():
        if out:
            ttnn.deallocate(out.pop())
        out.append(
            ttnn.transformer.sparse_sdpa(
                tt_q,
                cache,
                tt_idx,
                K_DIM,
                kv_format=kv_format,
                scale=K_DIM**-0.5,
                k_chunk_size=128,
                attention_sink=tt_sink,
            )
        )

    walls = _time(device, call)
    _report(f"sdpa_{fmt}", walls, T=T, topk=RING + TOPK, valid_rows=USERS, kv_dtype=str(cache.dtype))


def _tile_rows(device, gen):
    rows = torch.randn(1, 1, ROWS, K_DIM, generator=gen).to(torch.bfloat16)
    return ttnn.from_torch(
        rows, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _encode(rows, fmt):
    return to_bfp8_rows(rows) if fmt == "bfp8" else ttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT)


@pytest.mark.parametrize("fmt", ["bf16", "bfp8"])
def test_encode(device, fmt):
    gen = torch.Generator().manual_seed(11)
    rows = _tile_rows(device, gen)

    def call():
        ttnn.deallocate(_encode(rows, fmt))

    walls = _time(device, call)
    _report(f"encode_{fmt}", walls)


@pytest.mark.parametrize("fmt", ["bf16", "bfp8"])
def test_scatter(device, fmt):
    gen = torch.Generator().manual_seed(13)
    rows = _encode(_tile_rows(device, gen), fmt)
    if fmt == "bfp8":
        pool = ttnn.zeros(
            (1, 1, 16 * T, 32),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        assert pool.dtype == ttnn.bfloat8_b
    else:
        pool = ttnn.zeros(
            (1, 1, T, K_DIM),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    ring = ttnn.from_torch(
        torch.full((1, 1, 1, ROWS), 5, dtype=torch.int32),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def call():
        scatter_rows(rows, pool, ring, dst_base=0, stride=SLOT_ROWS, rows=USERS)

    walls = _time(device, call)
    _report(f"scatter_{fmt}", walls, T=T, rows=USERS)


@pytest.mark.parametrize("fmt", ["bf16", "bfp8"])
def test_cross(device, fmt):
    gen = torch.Generator().manual_seed(17)
    rows = _encode(_tile_rows(device, gen), fmt)
    envelope = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, ROWS, K_DIM]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )

    def call():
        if fmt == "bfp8":
            logical = from_bfp8_rows(rows)
            ttnn.copy(logical, envelope)
            ttnn.deallocate(logical)
            ttnn.deallocate(to_bfp8_rows(envelope))
        else:
            ttnn.copy(rows, envelope)

    walls = _time(device, call)
    _report(f"cross_{fmt}", walls)
