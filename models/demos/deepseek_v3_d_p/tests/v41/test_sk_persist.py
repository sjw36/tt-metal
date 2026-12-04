# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The first probe of the generic kernels:
the split's kind as ONE generic program (tt/v41/sk_persist.run_persist: the
generic reader, writer and compute kernels, the rows inline, the one arena CB) against the standalone SkSplit program,
word for word on every output and every chip, three trials, each form twice (its own determinism), eager against
traced, and the traced time of each (the P0 method of tests/v41/test_sk_phase.py). Two forms: the norm probe's
(no SFPU Sinkhorn, no QDQ) and the composition's (sfpu, norm, qdq, 64 rows). NOT RUN: written on the desk; its job line
is not yet submitted."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.v41.mhc import _V41Site, mhc_config
from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import SkSplit
from models.demos.deepseek_v3_d_p.tt.v41.sk_persist import run_persist


def note(result: dict, key: str, value) -> None:
    """logged the moment it is read: a hang later in the run must not lose it (lesson)"""
    result[key] = value
    logger.info(f"V41_SK_PERSIST {key}: {json.dumps(value)}")


@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_persist(mesh_device, device_params):
    trials = int(os.environ.get("V41_SK_TRIALS", 3))
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 10))
    forms = os.environ.get("V41_SK_PERSIST_FORMS", "norm,composition").split(",")
    # bisection knobs: the standalone's CBs declared on the host (the kernels skip cb_apply), the shims as the API's calls
    knobs = {"host_cbs": os.environ.get("V41_SK_PERSIST_HOST_CBS", "0") == "1", "use_api": os.environ.get("V41_SK_PERSIST_API", "0") == "1"}
    logger.info(f"V41_SK_PERSIST knobs {knobs}")
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    cfg = mhc_config(C)
    torch.manual_seed(5)
    mix = (2 + cfg.n) * cfg.n
    fn = torch.randn(mix, cfg.n * cfg.dim) * (cfg.n * cfg.dim) ** -0.5
    base, scale = torch.randn(mix) * 0.1, torch.tensor([1.0, 1.0, 1.0])
    site = _V41Site(sub, cfg, fn, base, scale, tp_axis=1, topology=per_axis_topology()[1])
    width = cfg.n * cfg.dim // tp
    C_ = width // cfg.n
    gamma = (1.0 + 0.1 * torch.randn(C_ * tp)).bfloat16().float()
    eps = 1e-6
    result: dict = {"mesh": [sp, tp], "forms": {}, "knobs": knobs}

    def streams(seed: int):
        gen = torch.Generator().manual_seed(seed)
        t = torch.randn(sp * 32, tp * width, generator=gen)
        return ttnn.from_torch(t.view(1, 1, sp * 32, tp * width), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, 3)))

    def pres(seed: int):
        gen = torch.Generator().manual_seed(seed)
        t = torch.rand(sp * 32, cfg.n, generator=gen) + 0.05
        return ttnn.from_torch(t.view(1, 1, sp * 32, cfg.n), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, None)))

    def chips(t):
        rows = int(t.padded_shape[-2])  # a 64-row output has its tile row 0 written: compare that row
        return [ttnn.to_torch(d).reshape(rows, -1)[: min(rows, 32)].reshape(-1).float() for d in ttnn.get_device_tensors(t)]

    def differ(a, b):
        return sum(int((p != q).sum()) for p, q in zip(chips(a), chips(b)))

    all_forms = {"norm": {"sfpu": False, "norm": (gamma, eps)}, "composition": {"sfpu": True, "norm": (gamma, eps), "qdq": True, "out_rows": 64}}
    for form in forms:
        kw = all_forms[form]
        skn = SkSplit(site, **kw)
        entry: dict = {"trials": []}
        for trial in range(trials):
            x, p = streams(10 * trial), pres(100 + 10 * trial)
            ref = skn(x, p)  # the standalone program
            ref2 = skn(x, p)  # again: its own determinism
            out = run_persist(skn, x, p, **knobs)  # the generic program
            out2 = run_persist(skn, x, p, **knobs)
            words = [differ(a, b) for a, b in zip(ref, out)]
            det_ref = [differ(a, b) for a, b in zip(ref, ref2)]
            det_gen = [differ(a, b) for a, b in zip(out, out2)]
            total = [sum(c.numel() for c in chips(t)) for t in ref]
            where = []  # (output, chip, index, standalone, generic)
            for j, (a, b) in enumerate(zip(ref, out)):
                for ci, (pa, pb) in enumerate(zip(chips(a), chips(b))):
                    for idx in (pa != pb).nonzero().flatten().tolist()[:4]:
                        where.append([j, ci, idx, float(pa[idx]), float(pb[idx])])
            note(entry, f"trial{trial}", {"words_differ": words, "words": total, "det_standalone": det_ref, "det_generic": det_gen, "where": where[:16]})
            entry["trials"].append(entry.pop(f"trial{trial}"))
            for t in [t for o in (ref, ref2, out, out2) for t in o] + [x, p]:
                if isinstance(t, ttnn.Tensor):  # a None output (no q at the norm form) is not a tensor
                    ttnn.deallocate(t)
        # eager against traced: the generic program captured once a call and replayed
        ins = [(streams(500 + 10 * c), pres(600 + 10 * c)) for c in range(calls)]
        eager = [[chips(t) for t in run_persist(skn, x, p, **knobs)] for x, p in ins]
        ttnn.synchronize_device(sub)
        tid = ttnn.begin_trace_capture(sub, cq_id=0)
        traced = [run_persist(skn, x, p, **knobs) for x, p in ins]
        ttnn.end_trace_capture(sub, tid, cq_id=0)
        bad = []
        for rep in range(3):
            ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(sub)
            for c, outs in enumerate(traced):
                for j, t in enumerate(outs):
                    w = sum(int((p != q).sum()) for p, q in zip(chips(t), eager[c][j]))
                    if w:
                        bad.append([rep, c, j, w])
        ttnn.release_trace(sub, tid)
        note(entry, "traced_vs_eager", {"calls": calls, "replays": 3, "differing": len(bad), "first": bad[:8]})
        for outs in traced:
            for t in outs:
                if isinstance(t, ttnn.Tensor):
                    ttnn.deallocate(t)
        x0, p0 = ins[0]

        def first_of(fn):  # _trace_us deallocates the callable's one return (test_sk_phase's form): the rest freed here
            def call():
                o = fn()
                for t in o[1:]:
                    if isinstance(t, ttnn.Tensor):
                        ttnn.deallocate(t)
                return o[0]

            return call

        note(entry, "us_standalone", _trace_us(sub, first_of(lambda: skn(x0, p0)), calls, replays))
        note(entry, "us_generic", _trace_us(sub, first_of(lambda: run_persist(skn, x0, p0, **knobs)), calls, replays))
        result["forms"][form] = entry
    out_path = os.environ.get("V41_SK_OUT")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(result, f, indent=1)
    for form, entry in result["forms"].items():
        for t in entry["trials"]:
            assert all(w == 0 for j, w in enumerate(t["words_differ"]) if not (form == "composition" and j == 4)), (form, t)  # q's unwritten row
            assert all(w == 0 for w in t["det_standalone"]) and all(w == 0 for w in t["det_generic"]), (form, t)
        assert entry["traced_vs_eager"]["differing"] == 0, (form, entry["traced_vs_eager"])
