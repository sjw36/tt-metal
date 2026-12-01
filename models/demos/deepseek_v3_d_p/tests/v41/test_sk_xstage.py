# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The cross-stage carry probe (``tt/v41/sk_xstage.py``):
can a JIT kernel on one pipeline stage write over the fabric into the
next stage's DRAM and signal it? On the (4, 8) parent carved into the four (2, 4) stages, for each boundary and each
size (``V41_SK_XS_KB``, KB a chip): ``V41_SK_XS_CALLS`` eager calls, each with fresh data, every chip's ``dst``
compared bit for bit with what its sender chip held and both sides' status words read (0: done; 1: a bounded wait
timed out); then the same programs captured in one trace a stage (sender on stage b, receiver on b + 1, ``calls``
each) and replayed ``V41_SK_REPLAYS`` times: the time a carry. Results: ``V41_SK_RESULT`` in the log,
``V41_SK_OUT``."""

import json
import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import carve_stages, release_stages
from models.demos.deepseek_v3_d_p.tt.v41.sk_xstage import XStageCarry


def _sync(*meshes):
    for m in meshes:
        ttnn.synchronize_device(m)


def _status(xs, t):
    return [[int(v[0, 0, 0, 0]), int(v[0, 0, 0, 1])] for row in xs.per_chip(t, xs.rows, xs.cols) for v in row]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_xstage(mesh_device, device_params):
    calls = int(os.environ.get("V41_SK_XS_CALLS", 4))
    replays = int(os.environ.get("V41_SK_REPLAYS", 10))
    sizes = [int(k) for k in os.environ.get("V41_SK_XS_KB", "64,640").split(",")]
    bounds = [int(b) for b in os.environ.get("V41_SK_XS_BOUNDS", "0,1,2").split(",")]
    spin = int(os.environ.get("V41_SK_XS_SPIN", 200_000_000))
    stages = carve_stages(mesh_device)
    result = {"sizes_kb": sizes, "calls": calls, "replays": replays, "bounds": {}}
    failures = []
    try:
        for b in bounds:
            for kb in sizes:
                xs = XStageCarry(mesh_device, stages, b, kb * 1024, spin_limit=spin)
                key = f"{b}->{b + 1} {kb}KB"
                entry = {"hops": xs.hops, "delta": list(xs.delta), "bytes_a_chip": xs.nbytes, "eager": []}
                logger.info(f"sk xstage {key}: {xs.ntiles} tiles a chip, {xs.hops} hops")
                for i in range(calls):
                    host = xs.fill(1000 * b + 10 * kb + i)
                    t0 = time.perf_counter()
                    xs.recv()
                    xs.send()
                    _sync(xs.src_mesh, xs.dst_mesh)
                    wall = round((time.perf_counter() - t0) * 1e3, 2)
                    got = xs.per_chip(xs.dst, xs.rows, xs.cols)
                    eq = [torch.equal(got[r][c][0, 0], host[r, c]) for r in range(xs.rows) for c in range(xs.cols)]
                    st_s, st_r = _status(xs, xs.status_s), _status(xs, xs.status_r)
                    entry["eager"].append(
                        {"equal_chips": f"{sum(eq)}/{len(eq)}", "wall_ms": wall, "send": st_s, "recv": st_r}
                    )
                    logger.info(f"sk xstage {key} call {i}: {entry['eager'][-1]}")
                    if not all(eq) or any(s[0] for s in st_s + st_r):
                        failures.append(f"{key} call {i}: {sum(eq)}/{len(eq)} chips equal, status {st_s} {st_r}")
                if not any(f.startswith(key) for f in failures):
                    _sync(xs.src_mesh, xs.dst_mesh)
                    t_r = ttnn.begin_trace_capture(xs.dst_mesh, cq_id=0)
                    for _ in range(calls):
                        xs.recv()
                    ttnn.end_trace_capture(xs.dst_mesh, t_r, cq_id=0)
                    t_s = ttnn.begin_trace_capture(xs.src_mesh, cq_id=0)
                    for _ in range(calls):
                        xs.send()
                    ttnn.end_trace_capture(xs.src_mesh, t_s, cq_id=0)
                    times = []
                    for _ in range(replays):
                        t0 = time.perf_counter()
                        ttnn.execute_trace(xs.dst_mesh, t_r, cq_id=0, blocking=False)
                        ttnn.execute_trace(xs.src_mesh, t_s, cq_id=0, blocking=False)
                        _sync(xs.src_mesh, xs.dst_mesh)
                        times.append((time.perf_counter() - t0) / calls * 1e6)
                    ttnn.release_trace(xs.dst_mesh, t_r)
                    ttnn.release_trace(xs.src_mesh, t_s)
                    st_s, st_r = _status(xs, xs.status_s), _status(xs, xs.status_r)
                    med = statistics.median(times)
                    entry["traced_us_a_carry"] = {
                        "best": round(min(times), 1),
                        "median": round(med, 1),
                        "max": round(max(times), 1),
                    }
                    entry["traced_gbps_a_chip"] = round(xs.nbytes / med / 1e3, 2)
                    entry["traced_status_ok"] = not any(s[0] for s in st_s + st_r)
                    if not entry["traced_status_ok"]:
                        failures.append(f"{key} traced: status {st_s} {st_r}")
                logger.info(f"sk xstage {key}: {entry}")
                result["bounds"][key] = entry
    finally:
        logger.info(f"V41_SK_RESULT {json.dumps(result)}")
        out = os.environ.get("V41_SK_OUT")
        if out:
            json.dump(result, open(out, "w"), indent=1)
        release_stages(mesh_device, stages)
    assert not failures, failures
