# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of ``V41_IXL=gather``:
``gather_runs_grid`` against ``gather_runs`` (the row-a-RISC-V kernel) word for word on every chip of a stage's (2, 4)
submesh, at the two calls the candidate source (layer 20) makes a decode step on the served 266,240 pool with the
imask / irows path (4 live rows, the per-row pin page): 2,048 superblock runs of 32 and 516 block runs of 8 from a
``[1, 1, 4, 266,272]`` bf16 row-major score. The pins put each row's newest element mid-run (64K-like, a short row,
a row at the slot's end and the sentinel), the ids hold repeats, the sentinel and ids past the row. Each case also
times both programs traced (``_trace_us``). Results in ``$V41_IXL_OUT`` (JSON) and the log."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import SENTINEL, _gather_runs_rows, gather_runs_grid

ROWS, WIDTH = 4, 266272


def _rm(sub, t, dtype):
    return ttnn.from_torch(
        t, device=sub, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(sub),
    )


def _words(a, b):
    out = []
    for da, db in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
        ta = ttnn.to_torch(da).contiguous().view(-1)
        tb = ttnn.to_torch(db).contiguous().view(-1)
        if ta.dtype == torch.bfloat16:
            ta, tb = ta.view(torch.int16), tb.view(torch.int16)
        out.append(int((ta != tb).sum()))
    return out


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixl_gather(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    g = torch.Generator().manual_seed(409)
    score = torch.randn(1, 1, ROWS, WIDTH, generator=g).to(torch.bfloat16)
    score[0, 0, :, -64:] = float("-inf")
    x = _rm(sub, score, ttnn.bfloat16)
    newest = [65538, 1027, WIDTH - 33, SENTINEL]  # 64K-like, short, the slot's end, idle (the sentinel)
    pin = _rm(sub, torch.tensor(newest + [SENTINEL] * (32 - ROWS), dtype=torch.int64).view(1, 1, 1, 32).to(torch.int32), ttnn.uint32)
    result = {"newest": newest}
    ok = True
    for name, run, k in (("superblocks", 32, 2048), ("blocks", 8, 516)):
        nruns = WIDTH // run
        ids = torch.randint(0, nruns, (ROWS, k), generator=g)
        ids[:, 0] = (65538 // run)  # the 64K row's straddling run
        ids[:, 1] = ids[:, 5]  # a repeat
        ids[:, 2] = nruns  # first id past the row
        ids[:, 3] = nruns - 1  # the row's last run
        ids[::2, -1] = SENTINEL
        ids[1, 7:40] = SENTINEL
        dev_ids = _rm(sub, (ids & 0xFFFFFFFF).to(torch.int64).view(1, 1, ROWS, k).to(torch.int32), ttnn.uint32)
        for label, p in (("pin", pin), ("nopin", None)):
            args = (x, dev_ids, run) + ((p, 0) if p is not None else ())
            ref = _gather_runs_rows(*args)
            out = gather_runs_grid(*args)
            again = gather_runs_grid(*args)
            words = _words(out, ref)
            rerun = _words(out, again)
            result[f"{name}_{label}_words"] = words
            result[f"{name}_{label}_rerun_words"] = rerun
            ok &= sum(words) == 0 and sum(rerun) == 0
            result[f"{name}_{label}_rows_us"] = _trace_us(sub, lambda a=args: _gather_runs_rows(*a), 8, 10)
            result[f"{name}_{label}_grid_us"] = _trace_us(sub, lambda a=args: gather_runs_grid(*a), 8, 10)
            logger.info(
                f"V41_IXL probe {name} {label} (rows {ROWS}, width {WIDTH}, k {k}, run {run}): words differing per chip "
                f"{words}, grid re-run {rerun}; traced us rows {result[f'{name}_{label}_rows_us']} grid "
                f"{result[f'{name}_{label}_grid_us']}"
            )
            for t in (ref, out, again):
                ttnn.deallocate(t)
    logger.info("V41_IXL_PROBE " + json.dumps(result))
    path = os.environ.get("V41_IXL_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
    assert ok, result
