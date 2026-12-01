# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""SkSplit with the collapse and the sublayer's RMS
norm, on a stage's (2, 4) submesh, outside the model.

Against the reference: the split's three outputs bit for bit against SkSplit without the norm and the baseline's split;
the normed h against a host fp32 norm of the baseline's bf16 collapse (``fused_collapse``), and against the same norm
with the per-chip statistic rounded to bf16 (the baseline's ``DecodeRmsNorm`` keeps it in bf16). Then eager against
traced, and the traced time of each path."""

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
from models.demos.deepseek_v3_d_p.tt.v41.mhc import _V41Site, fused_collapse, mhc_config
from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import SkSplit


@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_split_norm(mesh_device, device_params):
    trials = int(os.environ.get("V41_SK_TRIALS", 3))
    replays = int(os.environ.get("V41_SK_REPLAYS", 20))
    calls = int(os.environ.get("V41_SK_CALLS", 20))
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
    sk = SkSplit(site, sfpu=False)
    skn = SkSplit(site, sfpu=False, norm=(gamma, eps))
    result = {"mesh": [sp, tp], "K": sk.K, "C": C_, "collapse_cores": skn.NCN, "trials": []}

    def streams(seed: int):
        gen = torch.Generator().manual_seed(seed)
        t = torch.randn(sp * 32, tp * width, generator=gen)
        return ttnn.from_torch(
            t.view(1, 1, sp * 32, tp * width),
            device=sub,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, 3)),
        )

    def pres(seed: int):  # the previous site's pre: per mesh row, the same on the TP chips
        gen = torch.Generator().manual_seed(seed)
        t = torch.rand(sp * 32, cfg.n, generator=gen) + 0.05
        return ttnn.from_torch(
            t.view(1, 1, sp * 32, cfg.n),
            device=sub,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, None)),
        )

    def chips(t):
        return [ttnn.to_torch(d).reshape(32, -1).float() for d in ttnn.get_device_tensors(t)]

    def host_norm(hc, bf16_stat: bool):
        """hc: chips of the bf16 collapse [32, C] -> the normed bf16 rows a chip, fp32 arithmetic."""
        out = []
        for r in range(sp):
            row = hc[r * tp : (r + 1) * tp]
            ss = [(h * h).sum(-1, keepdim=True) for h in row]
            if bf16_stat:
                ss = [s.bfloat16().float() for s in ss]
            tot = sum(ss)
            rs = torch.rsqrt(tot / (C_ * tp) + eps)
            for c, h in enumerate(row):
                out.append((h * rs * gamma[c * C_ : (c + 1) * C_]).bfloat16().float())
        return out

    def pcc(a, b):
        a, b = a.flatten().double(), b.flatten().double()
        return float(torch.corrcoef(torch.stack([a, b]))[0, 1])

    for trial in range(trials):
        x, p = streams(trial), pres(100 + trial)
        ref = TtMHCWrap.split(site, x)
        plain = sk(x)
        out = skn(x, p)
        hc = chips(fused_collapse(x, p, cfg.n, ttnn.bfloat16))
        entry = {"trial": trial}
        for name, a, b, c in zip(("pre", "post", "comb"), ref, plain, out[:3]):
            ra, rb, rc = chips(a), chips(b), chips(c)
            w = rb[0].shape[1]
            entry[name] = {
                "words_differ_vs_ref": sum(int((q[:, :w] != s).sum()) for q, s in zip(ra, rc)),
                "words_differ_vs_plain": sum(int((q != s).sum()) for q, s in zip(rb, rc)),
            }
        got = chips(out[3])
        for tag, bf in (("fp32_stat", False), ("bf16_stat", True)):
            want = host_norm(hc, bf)
            entry["h_" + tag] = {
                "words_differ": sum(int((g != v).sum()) for g, v in zip(got, want)),
                "words": sum(g.numel() for g in got),
                "max_abs": max(float((g - v).abs().max()) for g, v in zip(got, want)),
                "max_ref": max(float(v.abs().max()) for v in want),
                "pcc": min(pcc(g, v) for g, v in zip(got, want)),
            }
        result["trials"].append(entry)
        logger.info(f"V41_SK_TRIAL {json.dumps(entry)}")

    # eager against traced, each call on its own input
    xs = [(streams(200 + i), pres(300 + i)) for i in range(calls)]
    eager = [[chips(t) for t in skn(xi, pi)] for xi, pi in xs]
    ttnn.synchronize_device(sub)
    tid = ttnn.begin_trace_capture(sub, cq_id=0)
    outs = [skn(xi, pi) for xi, pi in xs]
    ttnn.end_trace_capture(sub, tid, cq_id=0)
    bad = []
    for rep in range(3):
        ttnn.execute_trace(sub, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(sub)
        for i, o in enumerate(outs):
            for k, t in enumerate(o):
                w = sum(int((q != s).sum()) for q, s in zip(chips(t), eager[i][k]))
                if w:
                    bad.append([rep, i, k, w])
    ttnn.release_trace(sub, tid)
    result["traced_vs_eager"] = {"calls": calls, "replays": 3, "differing": len(bad), "first": bad[:8]}
    logger.info(f"V41_SK_TRACED {json.dumps(result['traced_vs_eager'])}")

    x, p = xs[0]

    def run(fn, *a):
        def f():
            o = fn(*a)
            for t in o[1:]:
                ttnn.deallocate(t)
            return o[0]

        return f

    # the hub's stamps (cycles: partials in, own sum out, exchange done, coefficient done, reader end), median of 5
    for name, kw in (("split", {}), ("split_norm", {"norm": (gamma, eps)})):
        skt = SkSplit(site, sfpu=False, timers=True, **kw)
        rows = []
        for _ in range(5):
            o = skt(x, p) if kw else skt(x)
            ttnn.synchronize_device(sub)
            rows.append([ttnn.to_torch(d).reshape(-1)[:5].tolist() for d in ttnn.get_device_tensors(skt.timer)])
        result[f"stamps_{name}"] = rows[-1]
        logger.info(f"V41_SK_STAMPS {name} {rows[-1]}")

    for rep in range(2):
        result[f"sk_split_{rep}"] = _trace_us(sub, run(sk, x), calls, replays)
        result[f"sk_split_norm_{rep}"] = _trace_us(sub, run(skn, x, p), calls, replays)
        result[f"collapse_{rep}"] = _trace_us(sub, lambda: fused_collapse(x, p, cfg.n, ttnn.bfloat16), calls, replays)
    logger.info(f"V41_SK_RESULT {json.dumps(result)}")
    out = os.environ.get("V41_SK_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    for entry in result["trials"]:
        for name in ("pre", "post", "comb"):
            assert entry[name]["words_differ_vs_plain"] == 0, (entry["trial"], name, entry[name])
        assert entry["h_bf16_stat"]["pcc"] > 0.999, entry
    assert not bad, bad


@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_split_replay(mesh_device, device_params):
    """saved model calls (``V41_SK_MHC_CHECK_DIR``: a site's input, weights and both outputs where the
    record's split and SkSplit differed) replayed outside the model; then ``V41_SK_RATE_CALLS`` random calls, the rows
    where the two differ counted."""
    import glob

    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sp, tp = tuple(sub.shape)
    cfg = mhc_config(C)
    mix = (2 + cfg.n) * cfg.n
    result = {"replays": [], "rate": None}

    def chips(t):
        return [ttnn.to_torch(d).reshape(32, -1).float() for d in ttnn.get_device_tensors(t)]

    def diff(a_list, b_list):
        return [sum(int((p[:, : q.shape[1]] != q).sum()) for p, q in zip(chips(a), chips(b))) for a, b in zip(a_list, b_list)]

    for path in sorted(glob.glob(os.environ.get("V41_SK_REPLAY_GLOB", "/nonexistent/*.pt"))):
        d = torch.load(path)
        site = _V41Site(sub, cfg, torch.zeros(mix, cfg.n * cfg.dim), torch.zeros(mix), torch.ones(3), tp_axis=1,
                        topology=per_axis_topology()[1])
        fn_full = torch.cat([d["fn_T"][c].reshape(1, 1, -1, 32) for c in range(tp)], dim=2)
        site.fn_T = ttnn.from_torch(fn_full.float(), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                    mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(None, 2)))
        cons = d["consts"][0]
        site.consts = ttnn.from_torch(cons.float(), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(sub))
        xs = torch.cat([torch.cat([d["x"][r * tp + c].reshape(32, -1) for c in range(tp)], dim=1) for r in range(sp)])
        x = ttnn.from_torch(xs.view(1, 1, sp * 32, -1).float(), device=sub, dtype=ttnn.float32,
                            layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, 3)))
        ref = TtMHCWrap.split(site, x)
        out = SkSplit(site, sfpu=False)(x)
        saved_ref_vs_ref = [sum(int((a.reshape(32, -1).float()[:, : b.shape[1]] != b).sum()) for a, b in zip(d["ref"][k], chips(ref[k]))) for k in range(3)]
        saved_sk_vs_sk = [sum(int((a.reshape(32, -1).float()[:, : b.shape[1]] != b).sum()) for a, b in zip(d["sk"][k], chips(out[k]))) for k in range(3)]
        entry = {"file": os.path.basename(path), "call": d["call"], "ref_vs_sk": diff(ref, out),
                 "saved_ref_vs_ref": saved_ref_vs_ref, "saved_sk_vs_sk": saved_sk_vs_sk}
        result["replays"].append(entry)
        logger.info(f"V41_SK_REPLAY {json.dumps(entry)}")

    calls = int(os.environ.get("V41_SK_RATE_CALLS", 0))
    if calls:
        torch.manual_seed(5)
        fn = torch.randn(mix, cfg.n * cfg.dim) * (cfg.n * cfg.dim) ** -0.5
        site = _V41Site(sub, cfg, fn, torch.randn(mix) * 0.1, torch.tensor([1.0, 1.0, 1.0]), tp_axis=1,
                        topology=per_axis_topology()[1])
        sk = SkSplit(site, sfpu=False)
        width = cfg.n * cfg.dim // tp
        rows = 0
        for i in range(calls):
            gen = torch.Generator().manual_seed(1000 + i)
            t = torch.randn(sp * 32, tp * width, generator=gen)
            x = ttnn.from_torch(t.view(1, 1, sp * 32, tp * width), device=sub, dtype=ttnn.float32,
                                layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ShardTensor2dMesh(sub, (sp, tp), dims=(2, 3)))
            ref, out = TtMHCWrap.split(site, x), sk(x)
            bad = set()
            for a, b in zip(ref, out):
                for k, (p, q) in enumerate(zip(chips(a), chips(b))):
                    for r in (p[:, : q.shape[1]] != q).any(dim=1).nonzero().flatten().tolist():
                        bad.add((k // tp, r))
            rows += len(bad)
            for tt_ in (x, *ref, *out):
                ttnn.deallocate(tt_)
        result["rate"] = {"calls": calls, "row_sites": calls * sp * 32, "rows_differing": rows}
        logger.info(f"V41_SK_RATE {json.dumps(result['rate'])}")
    out_path = os.environ.get("V41_SK_OUT")
    if out_path:
        json.dump(result, open(out_path, "w"), indent=1)
