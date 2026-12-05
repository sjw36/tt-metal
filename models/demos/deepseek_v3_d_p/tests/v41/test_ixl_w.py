# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of ``V41_IXL=wred``:
``TtV41Indexer.w_all_reduce`` against ``V41Collectives.tp_all_reduce`` on the decode's head-weight partials (a
[1, 1, 32, 32] bf16 tile a chip, different on each TP chip of a stage's (2, 4) submesh), word for word on every chip,
three random draws plus partials whose sums round (half-way and cancelling values), and both timed traced. The
result settles W's class: 0 words is bit-identical, else regrouped sums. Results in ``$V41_IXL_OUT`` and the log."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.ccl import V41Collectives
from models.demos.deepseek_v3_d_p.tt.v41.indexer import TtV41Indexer


class _Ix(TtV41Indexer):
    def __init__(self, sub):
        self.ccl = V41Collectives(sub)


def _words(a, b):
    out = []
    for da, db in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
        ta = ttnn.to_torch(da).contiguous().view(-1).view(torch.int16)
        tb = ttnn.to_torch(db).contiguous().view(-1).view(torch.int16)
        out.append(int((ta != tb).sum()))
    return out


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixl_w(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    ix = _Ix(sub)
    g = torch.Generator().manual_seed(411)
    res, ok = {}, True
    draws = [torch.randn(1, 1, 32, 128, generator=g) * s for s in (0.01, 1.0, 30.0)]
    tricky = torch.randn(1, 1, 32, 128, generator=g)
    tricky[..., 32:64] = -tricky[..., 0:32] + 2.0**-8  # sums that cancel to a few ulps
    tricky[..., 96:128] = 1.0 + 2.0**-8  # half-way values
    draws.append(tricky)
    for i, d in enumerate(draws):
        part = ttnn.from_torch(
            d.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (2, 4), dims=(None, 3)),
        )
        ref = ix.ccl.tp_all_reduce(part)
        new = ix.w_all_reduce(part)
        res[f"draw{i}_words"] = _words(new, ref)
        ok &= sum(res[f"draw{i}_words"]) == 0
        if i == 1:
            res["composite_us"] = _trace_us(sub, lambda p=part: ix.ccl.tp_all_reduce(p), 8, 10)
            res["wred_us"] = _trace_us(sub, lambda p=part: ix.w_all_reduce(p), 8, 10)
        logger.info(f"V41_IXL probe W draw {i}: words differing per chip {res[f'draw{i}_words']}")
    logger.info("V41_IXL_PROBE " + json.dumps(res))
    path = os.environ.get("V41_IXL_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
    assert ok, res
