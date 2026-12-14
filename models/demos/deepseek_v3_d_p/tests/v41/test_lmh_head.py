# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The op gate of ``V41_LMH=8``:
``TtV41Head.decode_logits`` against the 4-way head ``TtV41Head(h, 0)`` on one stage-shaped (2, 4) submesh, random
bf16 weights at the model's dims and a random bf16 hidden tile a rank.

- every chip's fp32 tile, every row, bit for bit (eager, then each traced, then the check path's own compare);
- the device sampler (``DeviceSampler``, seeded as ``V41_SAMPLE_SEED`` seeds it) on both tiles: greedy rows and
  sampled rows (top-k 32, top-p 0.9, temperature 0.8), the ids equal;
- both heads' traced device time (the norm, gathers, projection and, for the 8-way, the all-to-all).

Run with ``V41_LMH=8 V41_LMH_CHECK=1`` (``head.LMH`` is read at import). Writes ``LMH_RESULT`` (JSON) if set.
"""

import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.v41 import head as head_mod
from models.demos.deepseek_v3_d_p.tt.v41.batch_decode import ROWS, DeviceSampler
from models.demos.deepseek_v3_d_p.tt.v41.ccl import V41Collectives
from models.demos.deepseek_v3_d_p.tt.v41.head import TtV41Head

SP, TP = 2, 4


def _bits(a: ttnn.Tensor, b: ttnn.Tensor) -> tuple[int, int]:
    differ, words = 0, 0
    for x, y in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
        tx, ty = ttnn.to_torch(x).contiguous(), ttnn.to_torch(y).contiguous()
        assert tx.shape == ty.shape, (tx.shape, ty.shape)
        differ += int((tx.view(torch.int32) != ty.view(torch.int32)).sum())
        words += tx.numel()
    return differ, words


def _time_us(dev, fn, calls: int = 8, replays: int = 10) -> dict:
    out = fn()  # compile
    ttnn.deallocate(out)
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    outs = [fn() for _ in range(calls)]
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    times = []
    for _ in range(replays):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        times.append((time.perf_counter() - t0) * 1e6 / calls)
    ttnn.release_trace(dev, tid)
    for o in outs:
        ttnn.deallocate(o)
    times.sort()
    return {"best": round(times[0], 1), "median": round(times[len(times) // 2], 1), "max": round(times[-1], 1)}


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 << 20), indirect=True)
def test_lmh_head(mesh_device, device_params):
    assert head_mod.LMH == "8", "run with V41_LMH=8"
    sub = mesh_device.create_submesh(ttnn.MeshShape(SP, TP), ttnn.MeshCoordinate(0, 0))
    res = {"checks": {}, "us": {}, "info": {}}
    chk, us = res["checks"], res["us"]
    g = torch.Generator().manual_seed(583)
    t0 = time.time()
    norm_w = (1.0 + 0.1 * torch.randn(C.EMB_SIZE, generator=g)).to(torch.bfloat16)
    head_w = (torch.randn(C.VOCAB_SIZE, C.EMB_SIZE, generator=g) * 0.02).to(torch.bfloat16)
    head = TtV41Head(sub, C, norm_w, head_w)
    res["info"]["build_s"] = round(time.time() - t0, 1)
    res["info"]["w8_shape"] = list(head.w8.shape)
    hh = torch.randn(SP, 1, ROWS, C.EMB_SIZE, generator=g).to(torch.bfloat16)
    h = ttnn.from_torch(
        hh,
        device=sub,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(sub, (SP, TP), dims=(0, 3)),
    )

    # --- eager: the tiles, bit for bit; the check path (its own compare, asserts 0)
    l4, _ = head(h, 0)
    l8 = head.decode_logits(h)
    differ, words = _bits(l8, l4)
    chk["eager"] = {"differing_words": differ, "words": words, "shape": list(l8.shape)}
    logger.info(f"lmh head eager: {chk['eager']}")
    l8c = head.decode_logits(h, check=True)
    chk["check_path"] = {"checks": getattr(head, "checks", 0), "differing_words_vs_4way": _bits(l8c, l4)[0]}
    ttnn.deallocate(l8c)

    # --- traced: each head captured alone, its output against the eager 4-way tile
    for name, fn in (("4way", lambda: head(h, 0)[0]), ("8way", lambda: head.decode_logits(h))):
        o = fn()
        ttnn.deallocate(o)
        ttnn.synchronize_device(sub)
        tid = ttnn.begin_trace_capture(sub, cq_id=0)
        o = fn()
        ttnn.end_trace_capture(sub, tid, cq_id=0)
        for _ in range(3):
            ttnn.execute_trace(sub, tid, cq_id=0, blocking=True)
        chk[f"traced_{name}_vs_eager_4way"] = _bits(o, l4)[0]
        ttnn.release_trace(sub, tid)
        ttnn.deallocate(o)

    # --- the device sampler on both tiles: greedy and sampled rows, one seed
    ccl = V41Collectives(sub)
    k = torch.tensor([1, 32, 32, 1] * (SP * ROWS // 4), dtype=torch.int32)  # rank-major SP * ROWS rows
    p = torch.tensor([1.0, 0.9, 0.9, 1.0] * (SP * ROWS // 4), dtype=torch.float32)
    temp = torch.tensor([1.0, 1 / 0.8, 1 / 0.8, 1.0] * (SP * ROWS // 4), dtype=torch.float32)

    def sampled(tile):
        smp = DeviceSampler(sub, C, ccl, gather_sp=None, seed=1234, mode="kernel")
        bufs = {n: ttnn.to_device(t, sub) for n, t in smp.host_inputs(k, p, temp).items()}
        ids = smp.sample(tile, bufs)
        out = [ttnn.to_torch(t).reshape(-1).to(torch.int64) for t in ttnn.get_device_tensors(ids)]
        ttnn.deallocate(ids)
        return torch.stack(out)  # [chips, ROWS]

    def sampled_greedy(tile):  # the same rows all greedy: how many of the sampled rows drew another id than the top
        nonlocal k
        keep, k = k, torch.ones_like(k)
        try:
            return sampled(tile)
        finally:
            k = keep

    s4 = sampled(ttnn.clone(l4))
    s8 = sampled(ttnn.clone(l8))
    chk["sampler"] = {
        "rows": int(s4.numel()),
        "ids_differ": int((s4 != s8).sum()),
        "sampled_rows_unlike_a_greedy_pass": int((s4 != sampled_greedy(ttnn.clone(l4))).sum()),
    }
    logger.info(f"lmh head sampler: {chk['sampler']}")

    # --- time
    us["head_4way"] = _time_us(sub, lambda: head(h, 0)[0])
    us["head_8way"] = _time_us(sub, lambda: head.decode_logits(h))
    res["verdict"] = {
        "bitwise": chk["eager"]["differing_words"] == 0
        and chk["check_path"]["differing_words_vs_4way"] == 0
        and chk["traced_4way_vs_eager_4way"] == 0
        and chk["traced_8way_vs_eager_4way"] == 0,
        "sampler_ids_equal": chk["sampler"]["ids_differ"] == 0,
        "net_us": round(us["head_8way"]["best"] - us["head_4way"]["best"], 1),
    }
    logger.info(f"LMH_HEAD_RESULT {json.dumps(res)}")
    if os.environ.get("LMH_RESULT"):
        with open(os.environ["LMH_RESULT"], "w") as f:
            json.dump(res, f, indent=1)
    assert res["verdict"]["bitwise"], res["checks"]
    assert res["verdict"]["sampler_ids_equal"], res["checks"]["sampler"]
