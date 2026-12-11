# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""D4-a, ``V41_KV_REGROUP`` (tt/v41/cache.py):
the op-level gate on one Blackhole chip (a 1x1 mesh).

The draws are an earlier probe's (the same generator, seed and order), so the served op's outputs that
probe saved from the served tree (``SCS_D4A_REF``) are the reference. Checked, word
for word on the 16 live heads:

* ``to_bfp8_rows(regroup=True)`` holds the probe's regrouped store (its host permute) value for value, and
  ``from_bfp8_rows(regroup=True)`` gives the values back;
* the op on the served store at the served scale (this tree's kernel, off) against the reference: the switch off is
  the served op;
* the op on the regrouped store at the marked scale (``sdpa_scale``'s, on) against the reference: D4-a;
* the same two at a prefill-like shape (128 query rows, each its own 640 keys) against each other;
* the marked scale on the served store gives another answer, so the equality is not trivial.

Then the traced time of ``prod`` off and on. Writes ``SCS_RESULT`` (JSON); fails on any word that differs."""

import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.cache import KV_REGROUP_SCALE
from models.demos.deepseek_v3_d_p.tt.v41.pool import from_bfp8_rows, to_bfp8_rows

SENTINEL = 0xFFFFFFFF
H, D, RING, TOPK = 32, 512, 128, 512
WIDTH = RING + TOPK
USERS, SLOT = 4, 16640
T = USERS * SLOT
SCALE = D**-0.5


def _trace_us(dev, fn, calls: int, replays: int) -> float:
    for _ in range(2):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    outs = [fn() for _ in range(calls)]
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    best = None
    for _ in range(replays):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) / calls
        best = dt if best is None else min(best, dt)
    ttnn.release_trace(dev, tid)
    for o in outs:
        ttnn.deallocate(o)
    return round(best * 1e6, 2)


def _words(a: torch.Tensor, b: torch.Tensor) -> dict:
    return {
        "differing_words": int((a.view(torch.int16) != b.view(torch.int16)).sum()),
        "words": int(a.numel()),
        "max_abs": float((a.float() - b.float()).abs().max()),
    }


@pytest.mark.timeout(1500)
@pytest.mark.parametrize(
    "device_params", [{"trace_region_size": 16 * 1024 * 1024, "worker_l1_size": 1384448}], indirect=True
)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_scs_d4a(mesh_device, device_params):
    dev = mesh_device
    calls = int(os.environ.get("SCS_CALLS", 16))
    replays = int(os.environ.get("SCS_REPLAYS", 10))
    ref = torch.load(os.environ["SCS_D4A_REF"])
    gen = torch.Generator().manual_seed(524)

    def rm(t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            t, device=dev, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def host(t):
        return ttnn.to_torch(t).to(torch.bfloat16)

    # draws, in its order
    raw = rm(torch.randn(1, 1, T, D, generator=gen).to(torch.bfloat16))
    pool_served = to_bfp8_rows(raw, regroup=False)
    ttnn.deallocate(raw)
    exact_host = host(from_bfp8_rows(pool_served, regroup=False)).reshape(1, 1, T, D)
    pool_d4 = to_bfp8_rows(rm(exact_host), regroup=True)
    probe_order = exact_host.reshape(T, 2, 16, 16).permute(0, 2, 1, 3).reshape(1, 1, T, D).contiguous()
    pool_probe = to_bfp8_rows(rm(probe_order), regroup=False)
    sink = rm((torch.randn(1, 1, 1, H, generator=gen) * 2.0 * 512**0.5).to(torch.bfloat16))
    keys = []
    for u in range(USERS):
        ring = torch.arange(RING) + u * SLOT
        comp = torch.randperm(SLOT - RING, generator=gen)[:TOPK] + RING + u * SLOT
        keys.append(torch.cat([ring, comp]))

    def rows_of(lists):
        out = torch.full((1, 1, len(lists), WIDTH), SENTINEL, dtype=torch.int64)
        for r, k in enumerate(lists):
            out[0, 0, r, : len(k)] = k
        return rm(out.to(torch.int32), ttnn.uint32)

    shapes = {
        "prod": [keys[u] for u in range(4)] + [keys[3][:RING]] * 28,
        "live4_nv128": [keys[u][:128] for u in range(4)],
        "live4_nv640": [keys[u] for u in range(4)],
    }
    ops = {}
    for name, lists in shapes.items():
        q = torch.zeros(1, H, len(lists), D)
        q[:, :16] = torch.randn(1, 16, len(lists), D, generator=gen) * 2.0
        ops[name] = (rm(q.to(torch.bfloat16)), rows_of(lists))
    # beyond draws: a prefill-like shape, 128 query rows each with its own 640 keys of one user's slot
    pre_lists = []
    for r in range(128):
        u = r % USERS
        ring = torch.arange(RING) + u * SLOT
        comp = torch.randperm(SLOT - RING, generator=gen)[:TOPK] + RING + u * SLOT
        pre_lists.append(torch.cat([ring, comp]))
    qp = torch.zeros(1, H, 128, D)
    qp[:, :16] = torch.randn(1, 16, 128, D, generator=gen) * 2.0
    ops["prefill128"] = (rm(qp.to(torch.bfloat16)), rows_of(pre_lists))

    fmt = ttnn.transformer.SparseKVFormat.BFP8_ROWS
    result = {"calls": calls, "replays": replays, "scale": SCALE, "marked_scale": SCALE * KV_REGROUP_SCALE}

    def call(name, kv, scale):
        q, idx = ops[name]
        return ttnn.transformer.sparse_sdpa(
            q, kv, idx, D, kv_format=fmt, scale=scale, k_chunk_size=128, attention_sink=sink
        )

    def live(t):
        return ttnn.to_torch(t).to(torch.bfloat16)[0, :16]

    # the stores
    result["regrouped_store_equals_probe_store"] = bool(torch.equal(host(pool_d4), host(pool_probe)))
    result["regrouped_round_trip_exact"] = bool(
        torch.equal(host(from_bfp8_rows(pool_d4, regroup=True)).reshape(1, 1, T, D), exact_host)
    )
    result["regrouped_store_differs_from_served"] = not bool(torch.equal(host(pool_d4), host(pool_served)))

    # the op: off (served store, served scale) and on (regrouped store, marked scale) against reference
    marked = SCALE * KV_REGROUP_SCALE
    out = {}
    for name in ("prod", "live4_nv640", "prefill128"):
        out[name, "off"] = live(call(name, pool_served, SCALE))
        out[name, "on"] = live(call(name, pool_d4, marked))
    for name in ("prod", "live4_nv640"):
        result[f"{name}_off_vs_524_served"] = _words(out[name, "off"], ref[name])
        result[f"{name}_on_vs_524_served"] = _words(out[name, "on"], ref[name])
    result["prefill128_on_vs_off"] = _words(out["prefill128", "on"], out["prefill128", "off"])
    result["marked_scale_on_served_store_differs"] = not bool(
        torch.equal(live(call("live4_nv640", pool_served, marked)), ref["live4_nv640"])
    )
    for k, v in result.items():
        logger.info(f"scs d4a {k}: {v}")

    result["us"] = {
        "prod_off": _trace_us(dev, lambda: call("prod", pool_served, SCALE), calls, replays),
        "prod_on": _trace_us(dev, lambda: call("prod", pool_d4, marked), calls, replays),
        "live4_nv640_off": _trace_us(dev, lambda: call("live4_nv640", pool_served, SCALE), calls, replays),
        "live4_nv640_on": _trace_us(dev, lambda: call("live4_nv640", pool_d4, marked), calls, replays),
        "prefill128_off": _trace_us(dev, lambda: call("prefill128", pool_served, SCALE), calls, replays),
        "prefill128_on": _trace_us(dev, lambda: call("prefill128", pool_d4, marked), calls, replays),
    }
    logger.info(f"scs d4a us: {result['us']}")
    path = os.environ.get("SCS_RESULT")
    if path:
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
    logger.info(f"scs d4a result: {json.dumps(result)}")
    bad = [k for k, v in result.items() if isinstance(v, dict) and v.get("differing_words", 0)]
    flags = (
        "regrouped_store_equals_probe_store",
        "regrouped_round_trip_exact",
        "regrouped_store_differs_from_served",
        "marked_scale_on_served_store_differs",
    )
    bad += [k for k in flags if not result[k]]
    assert not bad, bad
