# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Diagnostic of ``score_rr`` ``row``: which rows of a zero-filled shared
score the row program writes, and which row of the full call each matches, for each user. Log only."""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.v41.ska_index import score_rr


def _put(sub, t, dtype, layout):
    return ttnn.from_torch(t, device=sub, dtype=dtype, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(sub))


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_ixl_rowdiag(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    g = torch.Generator().manual_seed(4101)
    users, width, bound = 4, 8192 + 32, 4099
    k = _put(sub, torch.randn(users, 1, width, 128, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    q = _put(sub, torch.randn(1, 32, 32, 128, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    w = _put(sub, torch.randn(1, 1, 32, 32, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    page = _put(sub, torch.full((1, 1, 1, 32), bound - 1, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    cols = -(-bound // 32) * 32
    for u in range(users):
        length = ttnn.slice(page, [0, 0, 0, u], [1, 1, 1, u + 1])
        full = ttnn.to_torch(ttnn.get_device_tensors(score_rr(q, k, w, width - 32, u, length, 1, 256))[0])[0, 0, :, :cols]
        shared = _put(sub, torch.zeros(1, 1, users, width).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        score_rr(q, k, w, width - 32, u, length, 1, 256, out=shared, row=u)
        sh = ttnn.to_torch(ttnn.get_device_tensors(shared)[0])[0, 0, :, :cols]
        written = [int((sh[r] != 0).sum()) for r in range(users)]
        match = [int((full[r] == sh[u]).sum()) for r in range(32)]
        best = max(range(32), key=lambda r: match[r])
        logger.info(f"V41_IXL rowdiag u {u}: nonzero words a shared row {written}; best matching full row {best} ({match[best]} of {cols}); full row u matches {match[u]}")
