# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode carry as a fabric write, outside the model
(``V41_PP4_CARRY=fabric``; ``tt/v41/sk_carry.py``). On the (4, 8) parent carved into the four (2, 4)
stages, for each boundary and ``V41_SK_CARRY_GROUPS`` groups: out-buffers and in-buffers of a decode boundary's shapes
(``x``, ``pre``, a source's rows and keys, the top-k and the candidate list, as ``pp4_decode.StageDecoder`` allocates
them), ``V41_SK_CARRY_CALLS`` eager rounds with fresh data a chip (the receiver's wait, the send, then the credit),
every chip's in-buffers compared bit for bit with its sender chip's out-buffers; then the same three programs captured
(the wait and the credit on stage b + 1, the send on stage b), replayed ``V41_SK_REPLAYS`` times: the time a carry and
the status words. Results: ``V41_SK_RESULT`` in the log, ``V41_SK_OUT``."""

import json
import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import STAGE_SHAPE, carve_stages, release_stages
from models.demos.deepseek_v3_d_p.tt.v41.sk_carry import FabricCarry

ROWS, COLS = STAGE_SHAPE
_SPECS = {  # name -> (width, dtype, layout): pp4_decode.StageDecoder.buffers at the literal cut
    "x": (5120, ttnn.float32, ttnn.TILE_LAYOUT),
    "pre": (32, ttnn.float32, ttnn.TILE_LAYOUT),
    "rows8": (512, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    "keys8": (128, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    "topk": (512, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    "cand": (2048, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
}


def _alloc(mesh, w, dtype, layout):
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, w]), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)


def _fill(t, mesh, w, dtype, layout, g) -> torch.Tensor:
    if dtype == ttnn.uint32:
        host = torch.randint(0, 2**31 - 1, (ROWS, COLS, 32, w), generator=g, dtype=torch.int32)
    else:
        host = torch.randn(ROWS, COLS, 32, w, generator=g).to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)
    flat = torch.cat([host[:, c] for c in range(COLS)], dim=-1).unsqueeze(1)
    mapper = ttnn.ShardTensor2dMesh(mesh, (ROWS, COLS), dims=(0, 3))
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(flat, dtype=dtype, layout=layout, mesh_mapper=mapper), t)
    return host


def _bits(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.float32:
        return x.view(torch.int32).to(torch.int64)
    if x.dtype == torch.bfloat16:
        return x.view(torch.int16).to(torch.int64)
    return x.to(torch.int64) & 0xFFFFFFFF


def _equal(t, host) -> int:
    d = ttnn.get_device_tensors(t)
    n = 0
    for r in range(ROWS):
        for c in range(COLS):
            n += int(torch.equal(_bits(ttnn.to_torch(d[r * COLS + c])[0, 0]), _bits(host[r, c])))
    return n


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_carry(mesh_device, device_params):
    calls = int(os.environ.get("V41_SK_CARRY_CALLS", 3))
    replays = int(os.environ.get("V41_SK_REPLAYS", 10))
    groups = int(os.environ.get("V41_SK_CARRY_GROUPS", 2))
    ncores = int(os.environ.get("V41_PP4_CARRY_CORES", 2))
    bounds = [int(b) for b in os.environ.get("V41_SK_CARRY_BOUNDS", "0,1,2").split(",")]
    meshes = carve_stages(mesh_device)
    result = {"calls": calls, "replays": replays, "groups": groups, "ncores": ncores, "bounds": {}}
    failures = []
    try:
        for b in bounds:
            carries, bufs = [], []
            for m in range(groups):
                outb = {n: _alloc(meshes[b], *s) for n, s in _SPECS.items()}
                inb = {n: _alloc(meshes[b + 1], *s) for n, s in _SPECS.items()}
                carries.append(FabricCarry(mesh_device, meshes, b, outb, inb, ncores=ncores))
                bufs.append((outb, inb))
            key = f"{b}->{b + 1}"
            entry = {"describe": carries[0].describe(), "eager": []}
            logger.info(f"sk carry {key}: {entry['describe']}")
            g = torch.Generator().manual_seed(1000 + b)
            for i in range(calls):
                for m, fc in enumerate(carries):
                    outb, inb = bufs[m]
                    hosts = {n: _fill(outb[n], meshes[b], *s, g) for n, s in _SPECS.items()}
                    t0 = time.perf_counter()
                    fc.wait()
                    fc.send()
                    ttnn.synchronize_device(meshes[b])
                    ttnn.synchronize_device(meshes[b + 1])
                    wall = round((time.perf_counter() - t0) * 1e3, 2)
                    eq = {n: _equal(inb[n], hosts[n]) for n in _SPECS}
                    fc.credit()
                    ttnn.synchronize_device(meshes[b + 1])
                    ttnn.synchronize_device(meshes[b])
                    st = fc.check()
                    rec = {"call": i, "group": m, "equal_chips": eq, "wall_ms": wall, "status_ok": st["ok"]}
                    entry["eager"].append(rec)
                    logger.info(f"sk carry {key}: {rec}")
                    if any(v != ROWS * COLS for v in eq.values()) or not st["ok"]:
                        failures.append(f"{key} call {i} group {m}: {eq} {st}")
            if not any(f.startswith(key) for f in failures):
                hosts = []
                for m in range(groups):
                    hosts.append({n: _fill(bufs[m][0][n], meshes[b], *s, g) for n, s in _SPECS.items()})
                ttnn.synchronize_device(meshes[b])
                t_r = ttnn.begin_trace_capture(meshes[b + 1], cq_id=0)
                for fc in carries:
                    fc.wait()
                    fc.credit()
                ttnn.end_trace_capture(meshes[b + 1], t_r, cq_id=0)
                t_s = ttnn.begin_trace_capture(meshes[b], cq_id=0)
                for fc in carries:
                    fc.send()
                ttnn.end_trace_capture(meshes[b], t_s, cq_id=0)
                times = []
                for _ in range(replays):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(meshes[b + 1], t_r, cq_id=0, blocking=False)
                    ttnn.execute_trace(meshes[b], t_s, cq_id=0, blocking=False)
                    ttnn.synchronize_device(meshes[b])
                    ttnn.synchronize_device(meshes[b + 1])
                    times.append((time.perf_counter() - t0) / groups * 1e6)
                ttnn.release_trace(meshes[b + 1], t_r)
                ttnn.release_trace(meshes[b], t_s)
                eq = [{n: _equal(bufs[m][1][n], hosts[m][n]) for n in _SPECS} for m in range(groups)]
                st = [fc.check() for fc in carries]
                entry["traced"] = {
                    "us_a_carry": {"best": round(min(times), 1), "median": round(statistics.median(times), 1)},
                    "gbps_a_chip": round(carries[0].bytes / statistics.median(times) / 1e3, 2),
                    "equal_chips": eq,
                    "status_ok": all(s["ok"] for s in st),
                }
                logger.info(f"sk carry {key} traced: {entry['traced']}")
                if not entry["traced"]["status_ok"] or any(v != ROWS * COLS for e in eq for v in e.values()):
                    failures.append(f"{key} traced: {eq} {st}")
            result["bounds"][key] = entry
    finally:
        logger.info(f"V41_SK_RESULT {json.dumps(result)}")
        out = os.environ.get("V41_SK_OUT")
        if out:
            json.dump(result, open(out, "w"), indent=1)
        release_stages(mesh_device, meshes)
    assert not failures, failures
