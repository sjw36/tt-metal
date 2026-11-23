# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""``V41_DECODE_INDEX_ROWS=fused`` (tt/v41/index_rows.py) against the composite ``batch_decode._index_rows`` on device,
bit for bit.

The composite path is run here exactly as ``_index_rows`` runs it (tilize, int32 typecast, eq / add / where with
the pool's tiled ``user_offsets``, uint32 typecast, untilize, concat); the fused program takes the same inputs and
the offsets as three integers. Rows: 32 a tile, 8 or 32 users (a microbatch's pool and the serial 32), a 128-row
window, 512 selected rows, sentinels at random and as whole tails, selected values up to the pool's row count."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.index_rows import fused_index_rows

ROWS, W, C = 32, 128, 512
SENTINEL = 0xFFFFFFFF


def _rm(device, t: torch.Tensor, dtype):
    return ttnn.from_torch(
        t, device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _composite(window, comp, offsets):
    c = ttnn.typecast(ttnn.to_layout(comp, ttnn.TILE_LAYOUT), ttnn.int32)
    c = ttnn.where(ttnn.eq(c, -1), -1, ttnn.add(c, offsets))
    c = ttnn.to_layout(ttnn.typecast(c, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.concat([window, c], dim=-1)


@pytest.mark.parametrize("users", [8, 32])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fused_index_rows_bit_identical(device, users, seed):
    g = torch.Generator().manual_seed(seed)
    slot_rows, comp_row = 2176 + 64 * seed, 4096 * (1 + seed)  # the pool's slot stride and compressed base
    window = torch.randint(0, 1 << 20, (1, 1, ROWS, W), generator=g, dtype=torch.int64)
    window[torch.rand(window.shape, generator=g) < 0.1] = SENTINEL
    comp = torch.randint(0, slot_rows, (1, 1, ROWS, C), generator=g, dtype=torch.int64)
    comp[torch.rand(comp.shape, generator=g) < 0.2] = SENTINEL
    for u in range(ROWS):
        tail = int(torch.randint(0, C + 1, (1,), generator=g))
        comp[0, 0, u, tail:] = SENTINEL
    as_u32 = lambda t: t.to(torch.int64).where(t < (1 << 31), t - (1 << 32)).to(torch.int32)  # the bits, as int32
    offsets = (torch.arange(ROWS, dtype=torch.int32).clamp(max=users - 1) * slot_rows + comp_row).view(1, 1, ROWS, 1)
    offsets = offsets.expand(1, 1, ROWS, C).contiguous()
    tw, tc = _rm(device, as_u32(window), ttnn.uint32), _rm(device, as_u32(comp), ttnn.uint32)
    to = ttnn.from_torch(offsets, device=device, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT)
    want = ttnn.to_torch(_composite(tw, tc, to)).to(torch.int64) & 0xFFFFFFFF
    got = ttnn.to_torch(fused_index_rows(tw, tc, comp_row, slot_rows, users)).to(torch.int64) & 0xFFFFFFFF
    ref = torch.cat([window, torch.where(comp == SENTINEL, comp, comp + offsets.to(torch.int64))], dim=-1)
    assert torch.equal(want, ref), "the composite path against the host reference"
    assert torch.equal(got, want), f"fused differs at {int((got != want).sum())} entries"
