# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The mHC site's split as one program (``tt/v41/sk_mhc.py`` SkSplit) against the
reference ``_V41Site.split`` on the decode tile, on a stage's (2, 4) submesh, outside the model.

No weights: a ``_V41Site`` with a random projection (as ``test_v41_mhc_tp_sum.py`` builds it), ``V41_SK_TRIALS``
random fp32 streams ``[1, 1, 32, 4 * 1280]`` a chip. Exactness: ``pre``, ``post``, ``comb`` against the reference's on
every chip (words that differ, max abs difference) and the TP group's chips equal to each other. Time: each path under
trace (``V41_SK_REPLAYS`` replays of ``V41_SK_CALLS`` calls). Run with the baseline's mHC switches
(``V41_MHC_TP_SUM=gather``). Results: ``V41_SK_RESULT`` in the log, ``V41_SK_OUT``."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import TtMHCWrap
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.v41.mhc import _V41Site, mhc_config
from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import SkSplit


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_split(mesh_device, device_params):
    trials = int(os.environ.get("V41_SK_TRIALS", 3))
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 20))
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))  # a stage's (2, 4)
    sp, tp = tuple(sub.shape)
    cfg = mhc_config(C)
    torch.manual_seed(5)
    mix = (2 + cfg.n) * cfg.n
    fn = torch.randn(mix, cfg.n * cfg.dim) * (cfg.n * cfg.dim) ** -0.5
    base, scale = torch.randn(mix) * 0.1, torch.tensor([1.0, 1.0, 1.0])
    site = _V41Site(sub, cfg, fn, base, scale, tp_axis=1, topology=per_axis_topology()[1])
    reference = lambda x: TtMHCWrap.split(site, x)  # the baseline's path (fused_rms_project, then the library op)
    sk = SkSplit(site, sfpu=False)
    sk_sfpu = SkSplit(site, sfpu=True)
    width = cfg.n * cfg.dim // tp
    result = {"mesh": [sp, tp], "K": sk.K, "splits": sk.S, "trials": []}

    def streams(seed: int):
        gen = torch.Generator().manual_seed(seed)
        t = torch.randn(sp * 32, tp * width, generator=gen)  # every chip its own [32, width]
        return ttnn.from_torch(
            t.view(1, 1, sp * 32, tp * width),
            device=sub,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, 3)),
        )

    def chips(t):
        return [ttnn.to_torch(d).reshape(32, -1).float() for d in ttnn.get_device_tensors(t)]

    for trial in range(trials):
        x = streams(trial)
        ref = reference(x)
        out = sk(x)
        out_sfpu = sk_sfpu(x)
        entry = {"trial": trial}
        for name, a, b, c in zip(("pre", "post", "comb"), ref, out, out_sfpu):
            ra, rb = chips(a), chips(b)
            w = rb[0].shape[1]
            ra = [t[:, :w] for t in ra]
            entry[name] = {
                "words_differ": sum(int((p != q).sum()) for p, q in zip(ra, rb)),
                "max_abs": max(float((p - q).abs().max()) for p, q in zip(ra, rb)),
                "max_ref": max(float(p.abs().max()) for p in ra),
                "tp_same": all(torch.equal(rb[r * tp], rb[r * tp + c]) for r in range(sp) for c in range(tp)),
            }
            rc = chips(c)
            entry[name + "_sfpu"] = {
                "words_differ": sum(int((p != q).sum()) for p, q in zip(ra, rc)),
                "max_abs": max(float((p - q).abs().max()) for p, q in zip(ra, rc)),
                "tp_same": all(torch.equal(rc[r * tp], rc[r * tp + j]) for r in range(sp) for j in range(tp)),
            }
            for t in (a, b, c):
                ttnn.deallocate(t)
        ttnn.deallocate(x)
        result["trials"].append(entry)
        logger.info(f"V41_SK_TRIAL {json.dumps(entry)}")

    x = streams(99)

    def run(fn):
        def f():
            outs = fn(x)
            for t in outs[1:]:
                ttnn.deallocate(t)
            return outs[0]

        return f

    # traced against eager (eager calls in the model are bit-identical, the traced decode is not): each path
    # captured for `calls` calls, each on its own input (a stale operand from the previous call then shows), replayed,
    # every call's outputs against the path's eager outputs on the same input
    xs = [streams(200 + i) for i in range(calls)]

    def traced_vs_eager(fn, name):
        eager = [[chips(t) for t in fn(xi)] for xi in xs]
        ttnn.synchronize_device(sub)
        tid = ttnn.begin_trace_capture(sub, cq_id=0)
        outs = [fn(xi) for xi in xs]
        ttnn.end_trace_capture(sub, tid, cq_id=0)
        bad = []
        for rep in range(3):
            ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(sub)
            for i, o in enumerate(outs):
                for k, t in enumerate(o):
                    got = chips(t)
                    w = sum(int((p != q).sum()) for p, q in zip(got, eager[i][k]))
                    if w:
                        bad.append([rep, i, k, w, max(float((p - q).abs().max()) for p, q in zip(got, eager[i][k]))])
        ttnn.release_trace(sub, tid)
        for o in outs:
            for t in o:
                ttnn.deallocate(t)
        result[f"traced_vs_eager_{name}"] = {"calls": calls, "replays": 3, "differing": len(bad), "first": bad[:8]}
        logger.info(f"V41_SK_TRACED {name} {json.dumps(result[f'traced_vs_eager_{name}'])}")

    traced_vs_eager(reference, "reference")
    traced_vs_eager(sk, "sk_split")
    traced_vs_eager(sk_sfpu, "sk_split_sfpu")

    for rep in range(2):
        result[f"reference_{rep}"] = _trace_us(sub, run(reference), calls, replays)
        result[f"sk_split_{rep}"] = _trace_us(sub, run(sk), calls, replays)
        result[f"sk_split_sfpu_{rep}"] = _trace_us(sub, run(sk_sfpu), calls, replays)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    for entry in result["trials"]:
        for name in ("pre", "post", "comb"):
            assert entry[name]["tp_same"], (entry["trial"], name)
            assert entry[name]["max_abs"] < 1e-2 * max(1.0, entry[name]["max_ref"]), (entry["trial"], name, entry[name])
