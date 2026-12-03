# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SkOut with its hub's receive area in DRAM against the L1 form:
the same weights and inputs through SkOut(recv_dram=False),
the 1,301 KB form, and SkOut(recv_dram=True); y and streams word for word between the two and against fused_hc_post, three
trials; the DRAM form traced against eager; the traced time of both forms; the hub's phase stamps (cycles from
the hub's start; exchange_done the one that moves) and core 1's (end: after the owners' pull) side by side."""
import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_out_post import GROUPS, HIDDEN, IN_PER_GROUP, RANK
from models.demos.deepseek_v3_d_p.tt.v41.mhc import fused_hc_post
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkOut, _column_copy

HUB_NAMES = ["group_row", "wa_in", "fabric_open", "qr_in", "wob_row", "wob_in", "parts_in", "ready", "exchange_done", "end"]
PROBE_NAMES = ["group_row", "wa_in", "after_fabric", "wob_row", "wob_in", "end"]


def _stamps(m):
    """the hub's and core 1's cycles from each one's start, every chip (test_sk_out's reading)"""
    hub, prb = [], []
    for d in ttnn.get_device_tensors(m.timer):
        v = (ttnn.to_torch(d).flatten().to(torch.int64) & 0xFFFFFFFF).tolist()
        hub.append([(v[5 + i] - v[4]) & 0xFFFFFFFF for i in range(len(HUB_NAMES))])
        prb.append([(v[21 + i] - v[20]) & 0xFFFFFFFF for i in range(len(PROBE_NAMES))])
    return {n: [c[i] for c in hub] for i, n in enumerate(HUB_NAMES)}, {n: [c[i] for c in prb] for i, n in enumerate(PROBE_NAMES)}


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_out_recv(mesh_device, device_params):
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rows, tp = tuple(sub.shape)
    torch.manual_seed(309)
    W = 4 * HIDDEN // tp
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))  # noqa: E731
    wo_a = ttnn.from_torch(torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1))
    wo_b = ttnn.from_torch(torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2))
    wa, wb = _column_copy(wo_a, sub), _column_copy(wo_b, sub)
    sk = SkOut(wa, wb, sub, tp=tp, timers=True)
    skd = SkOut(wa, wb, sub, tp=tp, timers=True, recv_dram=True)
    assert skd.recv_buf is not None and int(skd.recv_buf.padded_shape[0]) == tp - 1
    result = {"submesh": [rows, tp], "recv_buf_bytes_a_chip": (tp - 1) * skd.NF * 2048, "recv_cb_bytes_saved": (tp - 1) * skd.NF * 2048,
              "cbs_l1_form": len(sk._cbs(True)), "cbs_dram_form": len(skd._cbs(True))}

    def put(t):
        return ttnn.from_torch(t, device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(0, 1)))

    def inputs(seed):
        g = torch.Generator().manual_seed(seed)
        o = ttnn.from_torch(torch.randn(1, GROUPS, 32, IN_PER_GROUP, generator=g).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        post = (put(torch.randn(rows, tp, 32, W, generator=g)), put(torch.rand(rows, tp, 32, 4, generator=g) * 2), put(torch.rand(rows, tp, 32, 16, generator=g)))
        return o, post

    chips = lambda t: [ttnn.to_torch(d).float().reshape(32, -1) for d in ttnn.get_device_tensors(t)]  # noqa: E731
    differ = lambda a, b: sum(int((x != y).sum()) for x, y in zip(chips(a), chips(b)))  # noqa: E731
    result["trials"] = []
    for trial in range(3):
        o, post = inputs(trial)
        y, st = sk(o, post=post)
        yd, std = skd(o, post=post)
        yd2, std2 = skd(o, post=post)
        ref = fused_hc_post(y, *post, 4)
        entry = {"trial": trial, "y_words_dram_vs_l1": differ(yd, y), "streams_words_dram_vs_l1": differ(std, st),
                 "streams_words_l1_vs_ref": differ(st, ref), "streams_words_dram_vs_ref": differ(std, ref),
                 "dram_twice_words": differ(yd, yd2) + differ(std, std2)}
        result["trials"].append(entry)
        logger.info(f"V41_SK_RECV trial {json.dumps(entry)}")
        for t in (y, st, yd, std, yd2, std2, ref, o) + post:
            ttnn.deallocate(t)
    # traced against eager, the DRAM form
    sets = [inputs(100 + i) for i in range(calls)]
    eager = [chips(skd(o, post=p)[1]) for o, p in sets]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    outs = [skd(o, post=p)[1] for o, p in sets]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = 0
    for rep in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for i, t in enumerate(outs):
            bad += sum(int((a != b).sum()) for a, b in zip(chips(t), eager[i]))
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager_words_differ_dram"] = bad
    logger.info(f"V41_SK_RECV traced vs eager (DRAM form): {bad}")
    # the times, both forms, twice; then the stamps of the last traced call of each
    o, p = sets[0]
    for rep in range(2):
        result[f"out_post_l1_us_{rep}"] = _trace_us(sub, lambda: sk(o, post=p)[1], calls, replays)
        result[f"out_post_dram_us_{rep}"] = _trace_us(sub, lambda: skd(o, post=p)[1], calls, replays)
    for label, m in (("l1", sk), ("dram", skd)):
        _trace_us(sub, lambda: m(o, post=p)[1], 2, 2)
        hub, prb = _stamps(m)
        result[f"hub_cycles_{label}"] = hub
        result[f"core1_cycles_{label}"] = prb
        logger.info(f"V41_SK_RECV stamps {label}: hub exchange_done {hub['exchange_done']} end {hub['end']}; core1 wob_in {prb['wob_in']} end {prb['end']}")
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    for entry in result["trials"]:
        assert entry["y_words_dram_vs_l1"] == 0 and entry["streams_words_dram_vs_l1"] == 0 and entry["streams_words_dram_vs_ref"] == 0 and entry["dram_twice_words"] == 0, entry
    assert bad == 0, bad
