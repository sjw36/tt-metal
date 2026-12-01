# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of ``SkMoeTail`` (tt/v41/sk_moe.py): the decode MoE's tail as one program a
chip on a stage's (2, 4) submesh, outside the model, against a host fp32 reference of the same arithmetic (each
chip's K masked weighted rows plus its shared partial summed in fp32 in slot order, rounded to bf16, the four chip
partials of a column summed (p0 + p1) + (p2 + p3) in fp32 and rounded to bf16); traced replays against eager; the
traced time a call."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41.sk_moe import SkMoeTail


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_moe_tail(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    TT, K, H, EV, real = 64, 6, 5120, 480, 16
    sk = SkMoeTail(sub, tp, H)
    result = {"mesh": [sp, tp], "workers": sk.NW, "tpc": sk.TPC, "payload": sk.PAYLOAD}

    def put(t, dtype, layout):
        return ttnn.from_torch(
            t,
            device=sub,
            dtype=dtype,
            layout=layout,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(0, 1)),
        )

    def inputs(seed):
        g = torch.Generator().manual_seed(seed)
        comb = torch.randn(sp, tp, TT, K, H, generator=g).bfloat16()
        sc = torch.rand(sp, tp * TT, K, generator=g).bfloat16()
        ix = torch.randint(0, EV, (sp, tp * TT, K), generator=g)
        ix.view(sp, tp, TT, K)[:, :, real:] = EV  # the pad rows' sentinel
        tab = torch.where(torch.rand(sp, tp, EV + 1, generator=g) < 0.25, torch.randint(0, 96, (sp, tp, EV + 1), generator=g), -1)
        tab[..., EV] = -1
        sh = torch.randn(sp, tp * TT, H, generator=g).bfloat16()
        host = (comb, sc, ix, tab, sh)
        dev = (
            put(comb, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            put(sc, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            put(ix.to(torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT),
            put(tab.view(sp, tp, EV + 1).to(torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            put(sh, ttnn.bfloat16, ttnn.TILE_LAYOUT),
        )
        return host, dev

    def reference(host):
        comb, sc, ix, tab, sh = host
        T = 32
        part = torch.zeros(sp, tp, T, H)
        for r in range(sp):
            for c in range(tp):
                s = sc.view(sp, tp, TT, K)[r, c, :T].float()
                e = ix.view(sp, tp, TT, K)[r, c, :T]
                on = (tab[r, c][e.clamp(max=EV)] >= 0) & (e < EV + 1)
                acc = torch.zeros(T, H)
                for k in range(K):
                    acc = acc + torch.where(on[:, k : k + 1], s[:, k : k + 1] * comb[r, c, :T, k].float(), 0.0)
                acc = acc + sh.view(sp, tp, TT, H)[r, c, :T].float()
                part[r, c] = acc.bfloat16().float()
        out = torch.zeros(sp, tp, T, H // tp)
        w = H // tp
        for r in range(sp):
            for c in range(tp):
                p = [part[r, q, :, c * w : (c + 1) * w] for q in range(tp)]
                out[r, c] = ((p[0] + p[1]) + (p[2] + p[3])).bfloat16().float()
        return out

    def chips(t):
        return [ttnn.to_torch(d).float().reshape(32, -1) for d in ttnn.get_device_tensors(t)]

    result["trials"] = []
    for trial in range(2):
        host, dev = inputs(trial)
        y = sk(*dev)
        got = chips(y)
        ref = reference(host)
        refs = [ref[i // tp, i % tp] for i in range(sp * tp)]
        entry = {
            "trial": trial,
            "words_differ": sum(int((a != b).sum()) for a, b in zip(got, refs)),
            "words_differ_real_rows": sum(int((a[:real] != b[:real]).sum()) for a, b in zip(got, refs)),
            "max_abs": max(float((a - b).abs().max()) for a, b in zip(got, refs)),
            "max_ref": max(float(b.abs().max()) for b in refs),
        }
        result["trials"].append(entry)
        logger.info(f"V41_SK_TRIAL {json.dumps(entry)}")
        ttnn.deallocate(y)
        for t in dev:
            ttnn.deallocate(t)

    calls = int(os.environ.get("V41_SK_CALLS", 10))
    sets = [inputs(100 + i)[1] for i in range(calls)]
    eager = [chips(y) for y in (sk(*d) for d in sets)]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    outs = [sk(*d) for d in sets]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = 0
    for rep in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for i, o in enumerate(outs):
            bad += sum(int((a != b).sum()) for a, b in zip(chips(o), eager[i]))
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager_words_differ"] = bad
    logger.info(f"V41_SK_TRACED {bad}")
    for o in outs:
        ttnn.deallocate(o)
    d = sets[0]
    for rep in range(2):
        result[f"sk_tail_us_{rep}"] = _trace_us(sub, lambda: sk(*d), calls, int(os.environ.get("V41_SK_REPLAYS", 20)))
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    for entry in result["trials"]:
        assert entry["max_abs"] < 2e-2 * max(1.0, entry["max_ref"]), entry
    assert bad == 0, bad
