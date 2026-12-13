# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""``q`` (SkQKV -> q_heads) and ``o`` (o_heads -> SkOut) as
L1-interleaved tensors in place of DRAM-interleaved, on a stage's (2, 4) submesh with the model's shapes and random
weights (test_sac_qrope.py's SkQKV with ``kvw`` on a bfp8 pool, 32 users; test_sac_ohead.py's SkOut, column-sharded,
the DRAM receive area).

* words: q_heads' rows from an L1 ``q`` against a DRAM ``q``; SkOut's ``y`` from an L1 ``o`` against a DRAM ``o``;
  every word of every chip;
* traced times (``_trace_us``, 4 calls, ``$V41_SAC_QT_REPLAYS`` replays), DRAM against L1: SkQKV then q_heads,
  SkQKV alone, q_heads alone on a fixed q; o_heads then SkOut, o_heads alone, SkOut alone on a fixed o;
* SkOut's phase stamps (``timers=True``): the hub's and core 1's cycles from their start to "the group's
  row in" (the o read) and to the end, the last traced call, DRAM against L1.

Results in ``$V41_SAC_QT_OUT`` (JSON) and the log (prefix ``V41_SAC_QT``); the test fails only on a host error."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat
from models.demos.deepseek_v3_d_p.tt.v41.qdq import fp8_qdq
from models.demos.deepseek_v3_d_p.tt.v41.rope import cos_sin

GROUPS, IN_PER_GROUP, RANK, HIDDEN, HEAD_DIM, ROPE = 8, 4096, 1024, 5120, 512, 64
HUB_NAMES = ["group_row", "wa_in", "fabric_open", "qr_in", "wob_row", "wob_in", "parts_in", "ready", "exchange_done", "end"]
PROBE_NAMES = ["group_row", "wa_in", "after_fabric", "wob_row", "wob_in", "end"]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sac_l1(mesh_device, device_params):
    from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
    from models.demos.deepseek_v3_d_p.tt.v41.decode_dense import column_memory_config
    from models.demos.deepseek_v3_d_p.tt.v41.head_layout import o_heads, q_heads
    from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import SkOut, SkQKV

    heads_all, q_lora, eps = 64, 1280, 1e-6
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rows, tp = tuple(sub.shape)
    local, out_heads = heads_all // tp, max(heads_all // tp, 32)
    g_local, o_heads_n = GROUPS // tp, GROUPS * IN_PER_GROUP // HEAD_DIM // tp
    torch.manual_seed(573)
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))
    rep = ttnn.ReplicateTensorToMesh(sub)
    dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    bf = dict(device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

    def weight(k, n, dim):
        w = torch.randn(1, 1, k, n) / k**0.5
        return ttnn.from_torch(w, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(dim))

    gamma = lambda n: ttnn.from_torch((1 + 0.1 * torch.randn(1, 1, 1, n)).to(torch.bfloat16), **bf)
    sq = SkQKV(
        weight(HIDDEN, q_lora, 2), weight(HIDDEN, HEAD_DIM, 2), weight(q_lora, heads_all * HEAD_DIM, 3),
        gamma(q_lora), gamma(HEAD_DIM), eps, sub, tp=tp,
    )
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, HIDDEN).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        mesh_mapper=shard(3),
    )
    xq = fp8_qdq(x)
    trans = ttnn.from_torch(get_rot_transformation_mat(), **bf)
    cos, sin = (
        ttnn.from_torch(t.to(torch.bfloat16), **bf)
        for t in cos_sin(DeepSeekV41FlashConfig, True, torch.randint(0, 266240, (32,)))
    )
    nsin = ttnn.neg(sin)
    pool_rows, stride, dst_base = 2304, 64, 130
    pool = ttnn.from_torch(
        torch.randn(1, 1, 16 * pool_rows, 32), device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
        memory_config=dram, mesh_mapper=rep,
    )
    ring = ttnn.from_torch(
        torch.randperm(stride)[:32].to(torch.int32).view(1, 1, 1, 32), device=sub, dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram, mesh_mapper=rep,
    )
    kvw = dict(cos=cos, sin=sin, trans=trans, pool=pool, ring=ring, dst_base=dst_base, stride=stride, users=32)

    wo_a = ttnn.from_torch(
        torch.randn(1, GROUPS, IN_PER_GROUP, RANK) / IN_PER_GROUP**0.5,
        device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(1),
    )
    wo_b = ttnn.from_torch(
        torch.randn(1, 1, GROUPS * RANK, HIDDEN) / (GROUPS * RANK) ** 0.5,
        device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(2),
    )
    wa = ttnn.to_device(ttnn.from_device(wo_a), sub, memory_config=column_memory_config(sub, IN_PER_GROUP))
    wb = ttnn.to_device(ttnn.from_device(wo_b), sub, memory_config=column_memory_config(sub, GROUPS * RANK // tp))
    so = SkOut(wa, wb, sub, tp=tp, recv_dram=True, timers=True)
    attn = ttnn.from_torch(
        torch.randn(1, 32, 32, HEAD_DIM).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram, mesh_mapper=rep,
    )

    replays = int(os.environ.get("V41_SAC_QT_REPLAYS", "20"))
    result = {"replays": replays, "skqkv_cores": sq.n_cores, "skout_x_senders": so.X_SENDERS}
    words = lambda t: [ttnn.to_torch(d).contiguous().view(-1).view(torch.int16) for d in ttnn.get_device_tensors(t)]
    differ = lambda a, b: [int((x != y).sum()) for x, y in zip(a, b)]

    def q_side(on_l1):
        _, _, q = sq(xq, kvw=kvw, q_l1=on_l1)
        qh = q_heads(q, cos, sin, trans, local, ROPE, out_heads=out_heads)
        return qh

    def y_of(on_l1):
        o = o_heads(attn, cos, nsin, trans, g_local, ROPE, heads=o_heads_n, memory_config=l1 if on_l1 else None)
        return so(o)  # y (no post epilogue)

    q_d, q_l = sq(xq, kvw=kvw, q_l1=False)[2], sq(xq, kvw=kvw, q_l1=True)[2]
    result["q_buffer_types"] = [str(q_d.memory_config().buffer_type), str(q_l.memory_config().buffer_type)]
    result["q_words_differ_per_chip"] = differ(words(q_d), words(q_l))
    result["qh_words_differ_per_chip"] = differ(words(q_side(False)), words(q_side(True)))
    result["y_words_differ_per_chip"] = differ(words(y_of(False)), words(y_of(True)))
    logger.info(
        f"V41_SAC_QT words differing per chip: q {result['q_words_differ_per_chip']}, q_heads' rows "
        f"{result['qh_words_differ_per_chip']}, SkOut's y {result['y_words_differ_per_chip']} ({result['q_buffer_types']})"
    )
    o_fixed = {
        False: o_heads(attn, cos, nsin, trans, g_local, ROPE, heads=o_heads_n),
        True: o_heads(attn, cos, nsin, trans, g_local, ROPE, heads=o_heads_n, memory_config=l1),
    }
    times, stamps = {}, {}
    for on_l1, tag in ((False, "dram"), (True, "l1")):
        qf = q_d if not on_l1 else q_l
        arms = {
            f"q_record_{tag}": lambda: q_side(on_l1),
            f"skqkv_{tag}": lambda: sq(xq, kvw=kvw, q_l1=on_l1)[2],
            f"q_heads_{tag}": lambda: q_heads(qf, cos, sin, trans, local, ROPE, out_heads=out_heads),
            f"o_record_{tag}": lambda: y_of(on_l1),
            f"o_heads_{tag}": lambda: o_heads(
                attn, cos, nsin, trans, g_local, ROPE, heads=o_heads_n, memory_config=l1 if on_l1 else None
            ),
            f"skout_{tag}": lambda: so(o_fixed[on_l1]),
        }
        for name, fn in arms.items():
            times[name] = _trace_us(sub, fn, 4, replays)
            logger.info(f"V41_SAC_QT {name}: {times[name]}")
            if name.startswith("skout_"):
                hub, prb = [], []
                for d in ttnn.get_device_tensors(so.timer):
                    v = (ttnn.to_torch(d).flatten().to(torch.int64) & 0xFFFFFFFF).tolist()
                    hub.append([(v[5 + i] - v[4]) & 0xFFFFFFFF for i in range(len(HUB_NAMES))])
                    prb.append([(v[21 + i] - v[20]) & 0xFFFFFFFF for i in range(len(PROBE_NAMES))])
                stamps[f"hub_{tag}"] = {n: [c[i] for c in hub] for i, n in enumerate(HUB_NAMES)}
                stamps[f"core1_{tag}"] = {n: [c[i] for c in prb] for i, n in enumerate(PROBE_NAMES)}
                logger.info(f"V41_SAC_QT SkOut stamps {tag}: hub {stamps[f'hub_{tag}']}, core 1 {stamps[f'core1_{tag}']}")
    result["us"], result["skout_cycles"] = times, stamps
    try:
        view = ttnn.get_memory_view(sub, ttnn.BufferType.L1)
        result["l1_view"] = {k: getattr(view, k) for k in dir(view) if not k.startswith("_") and not callable(getattr(view, k))}
    except Exception as e:  # the view is a convenience; its absence is not a fault
        result["l1_view"] = f"unavailable: {type(e).__name__}: {e}"
    logger.info("V41_SAC_QT " + json.dumps(result, default=str))
    out = os.environ.get("V41_SAC_QT_OUT")
    if out:
        with open(out, "w") as fh:
            json.dump(result, fh, indent=1, default=str)
