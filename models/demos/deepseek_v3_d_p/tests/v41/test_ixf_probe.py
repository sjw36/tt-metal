# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probes of the index layers' fusions,
each against the code of record word for word on every chip of a stage's (2, 4)
submesh, and both timed traced. ``-k w0``: ``V41_IXL=w0`` (``w_all_reduce`` with the word-wide pad and pick, tiled
and row-major) against ``w_all_reduce`` without it (``test_ixl_w``'s draws: three scales, cancelling and half-way
sums). ``-k bq``: ``q_b`` (heads, RoPE, FP4 QDQ, and the rows) against ``nlp_create_qkv_heads`` + ``_Rope`` +
``fp4_ue8m0_qdq`` (+ ``q_rows``), on draws of the wq_b projection's shape at several scales, one with exact FP4
half-way values and one with tiny groups (amax >= FP4_UE8M0_MIN_AMAX), under both compute configs (bf16 and fp32
DST). 0 words is bit-identical. Results in ``$V41_IXL_OUT`` (one JSON a test, the test's name appended) and the
log."""

import json
import math
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41 import indexer_kernels as _ik
from models.demos.deepseek_v3_d_p.tt.v41.ccl import V41Collectives
from models.demos.deepseek_v3_d_p.tt.v41.indexer import TtV41Indexer, _Rope
from models.demos.deepseek_v3_d_p.tt.v41.qdq import fp4_ue8m0_qdq


class _Ix(TtV41Indexer):
    def __init__(self, sub):
        self.ccl = V41Collectives(sub)


def _words(a, b):
    out = []
    for da, db in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
        ta, tb = _ik._raw(da), _ik._raw(db)
        out.append(int((ta != tb).sum()) if ta.shape == tb.shape else -1)
    return out


def _save(name, res):
    path = os.environ.get("V41_IXL_OUT")
    if path:
        with open(f"{path}.{name}.json", "w") as f:
            json.dump(res, f, indent=1)
    logger.info(f"V41_IXF_PROBE {name} " + json.dumps(res))


def _one(r):
    """A timed call's tuple of outputs -> its first, the rest deallocated (``_trace_us`` deallocates one tensor)."""
    for t in r[1:]:
        ttnn.deallocate(t)
    return r[0]


def _sub(mesh_device):
    return mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixf_w0(mesh_device, device_params):
    sub = _sub(mesh_device)
    ix = _Ix(sub)
    g = torch.Generator().manual_seed(521)
    res, ok = {}, True
    draws = [torch.randn(1, 1, 32, 128, generator=g) * s for s in (0.01, 1.0, 30.0)]
    tricky = torch.randn(1, 1, 32, 128, generator=g)
    tricky[..., 32:64] = -tricky[..., 0:32] + 2.0**-8
    tricky[..., 96:128] = 1.0 + 2.0**-8
    draws.append(tricky)
    off, on = frozenset({"wred"}), frozenset({"wred", "w0"})
    saved = _ik.IXL
    try:
        for i, d in enumerate(draws):
            part = ttnn.from_torch(
                d.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensor2dMesh(sub, (2, 4), dims=(None, 3)),
            )
            _ik.IXL = off
            ref = ix.w_all_reduce(part)
            ref_rm = ttnn.to_layout(ref, ttnn.ROW_MAJOR_LAYOUT)
            _ik.IXL = on
            new = ix.w_all_reduce(part)
            new_rm = ix.w_all_reduce(part, rm=True)
            res[f"draw{i}_tile_words"] = _words(new, ref)
            res[f"draw{i}_rm_words"] = _words(new_rm, ref_rm)
            res[f"draw{i}_pad_words"] = _words(_ik.w_tiles_w0(part, 0, 4), _ik.w_tiles(part, 0, 4))
            ok &= sum(res[f"draw{i}_tile_words"]) == 0 and sum(res[f"draw{i}_rm_words"]) == 0
            ok &= sum(res[f"draw{i}_pad_words"]) == 0
            if i == 1:
                _ik.IXL = off
                res["wred_us"] = _trace_us(sub, lambda p=part: ix.w_all_reduce(p), 8, 10)
                res["wred_rm_us"] = _trace_us(
                    sub, lambda p=part: ttnn.to_layout(ix.w_all_reduce(p), ttnn.ROW_MAJOR_LAYOUT), 8, 10
                )
                res["pad_us"] = _trace_us(sub, lambda p=part: _ik.w_tiles(p, 0, 4), 8, 10)
                _ik.IXL = on
                res["w0_us"] = _trace_us(sub, lambda p=part: ix.w_all_reduce(p), 8, 10)
                res["w0_rm_us"] = _trace_us(sub, lambda p=part: ix.w_all_reduce(p, rm=True), 8, 10)
                res["pad_w0_us"] = _trace_us(sub, lambda p=part: _ik.w_tiles_w0(p, 0, 4), 8, 10)
            logger.info(f"V41_IXF probe w0 draw {i}: {[(k, v) for k, v in res.items() if k.startswith(f'draw{i}')]}")
    finally:
        _ik.IXL = saved
    res["bit_identical"] = bool(ok)
    _save("w0", res)
    assert ok, res


def _rope_tables(positions, dim=C.QK_ROPE_HEAD_DIM, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    ang = positions.float()[:, None] * inv[None, :]  # [rows, dim / 2]
    cos = torch.repeat_interleave(torch.cos(ang), 2, dim=-1)
    sin = torch.repeat_interleave(torch.sin(ang), 2, dim=-1)
    return cos[None, None], sin[None, None]


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixf_bq(mesh_device, device_params):
    sub = _sub(mesh_device)
    rope = _Rope(sub, C)
    heads, d = C.INDEX_N_HEADS, C.INDEX_HEAD_DIM
    g = torch.Generator().manual_seed(5210)
    rep = ttnn.ReplicateTensorToMesh(sub)

    def dev(t):
        return ttnn.from_torch(
            t.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )

    draws = {f"scale{s}": torch.randn(1, 1, 32, heads * d, generator=g) * s for s in (0.05, 1.0, 20.0)}
    half = torch.randn(1, 1, 32, heads * d, generator=g)
    # FP4 E2M1 half-way values at a power-of-two scale: group amax 6 (scale 1), members on the 0.25 / 0.75 / 1.25 /
    # 1.75 / 2.5 / 3.5 / 5 boundaries
    grid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -2.5, 6.0])
    half.view(-1)[:] = grid[torch.randint(0, len(grid), (half.numel(),), generator=g)]
    draws["fp4_halfway"] = half
    tiny = torch.randn(1, 1, 32, heads * d, generator=g) * 2.0**-100
    draws["tiny_groups"] = tiny
    positions = torch.randint(0, 65536, (32,), generator=g)
    cos_t, sin_t = _rope_tables(positions)
    cos, sin = dev(cos_t), dev(sin_t)
    users = 16
    res, ok = {}, {}

    def ref_chain(ql):
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(ql, num_heads=heads, num_kv_heads=0, transpose_k_heads=False)
        return fp4_ue8m0_qdq(rope(q, cos, sin))

    for fp32 in (False, True):
        tag = "fp32" if fp32 else "bf16"
        ok[tag] = True
        for name, t in draws.items():
            ql = dev(t)
            ref = ref_chain(ql)
            ref_rows = _ik.q_rows(ref, users)
            new = _ik.q_b(ql, cos, sin, rope.trans_mat, heads, rope.rope_dim, fp32=fp32)
            new_rows = _ik.q_b(ql, cos, sin, rope.trans_mat, heads, rope.rope_dim, users=users, fp32=fp32)
            res[f"{tag}_{name}_tiles_words"] = _words(new, ref)
            res[f"{tag}_{name}_rows_words"] = _words(new_rows, ref_rows)
            ok[tag] &= sum(res[f"{tag}_{name}_tiles_words"]) == 0 and sum(res[f"{tag}_{name}_rows_words"]) == 0
            logger.info(f"V41_IXF probe bq {tag} {name}: tiles {res[f'{tag}_{name}_tiles_words']} rows {res[f'{tag}_{name}_rows_words']}")
            if fp32 and name == "scale1.0":
                rt = ttnn.to_torch(ttnn.get_device_tensors(ref)[0]).float()
                nt = ttnn.to_torch(ttnn.get_device_tensors(new)[0]).float()
                diff = (rt != nt)
                res["fp32_scale1_where"] = {
                    "max_abs": float((rt - nt).abs().max()),
                    "cols_differing": sorted(set((diff.nonzero()[:, 3] // 32).tolist()))[:8],
                }
        ql = dev(draws["scale1.0"])
        res[f"{tag}_q_b_rows_us"] = _trace_us(
            sub, lambda: _ik.q_b(ql, cos, sin, rope.trans_mat, heads, rope.rope_dim, users=users, fp32=fp32), 8, 10
        )
        res[f"{tag}_q_b_tiles_us"] = _trace_us(
            sub, lambda: _ik.q_b(ql, cos, sin, rope.trans_mat, heads, rope.rope_dim, fp32=fp32), 8, 10
        )
    ql = dev(draws["scale1.0"])
    res["chain_tiles_us"] = _trace_us(sub, lambda: ref_chain(ql), 8, 10)
    res["chain_rows_us"] = _trace_us(sub, lambda: _ik.q_rows(ref_chain(ql), users), 8, 10)
    res["bit_identical"] = ok
    _save("bq", res)
    assert ok["bf16"] or ok["fp32"], res
    assert math.isfinite(res["chain_tiles_us"]["median"])


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixf_kl(mesh_device, device_params):
    """``V41_IXL=kl``: ``kl_weight`` + one ``_project`` + ``kl_split`` against the two ``_project`` calls, on a ratio-2
    compressor of random weights (three scales of x)."""
    from models.demos.deepseek_v3_d_p.tt.v41.compressor import TtV41Compressor

    sub = _sub(mesh_device)
    layer = C.COMPRESS_RATIOS.index(2)
    g = torch.Generator().manual_seed(5211)
    hidden, d = C.EMB_SIZE, C.HEAD_DIM
    weights = {
        "wkv": torch.randn(d, hidden, generator=g) * 0.02,
        "wgate": torch.randn(d, hidden, generator=g) * 0.02,
        "norm": torch.ones(d),
    }
    comp = TtV41Compressor(sub, C, layer, weights)
    tp = comp.ccl.tp
    wkg = _ik.kl_weight(comp.wkv, comp.wgate, tp)
    res, ok = {"tp": tp, "weight_shape": list(wkg.shape)}, True
    for s in (0.1, 1.0, 10.0):
        x = ttnn.from_torch(
            (torch.randn(1, 1, 32, hidden, generator=g) * s).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(sub, (2, 4), dims=(None, 3)),
        )
        xf = ttnn.typecast(x, ttnn.float32)
        kv_ref = comp._project(xf, comp.wkv, ttnn.float32)
        sc_ref = comp._project(xf, comp.wgate, ttnn.float32)
        kv, sc = _ik.kl_split(comp._project(xf, wkg, ttnn.float32), tp)
        res[f"x{s}_kv_words"] = _words(kv, kv_ref)
        res[f"x{s}_score_words"] = _words(sc, sc_ref)
        ok &= sum(res[f"x{s}_kv_words"]) == 0 and sum(res[f"x{s}_score_words"]) == 0
        logger.info(f"V41_IXF probe kl x{s}: kv {res[f'x{s}_kv_words']} score {res[f'x{s}_score_words']}")
        if s == 1.0:
            res["two_us"] = _trace_us(
                sub, lambda: _one((comp._project(xf, comp.wkv, ttnn.float32), comp._project(xf, comp.wgate, ttnn.float32))),
                8, 10,
            )
            res["kl_us"] = _trace_us(sub, lambda: _one(_ik.kl_split(comp._project(xf, wkg, ttnn.float32), tp)), 8, 10)
            res["kl_linear_reduce_us"] = _trace_us(sub, lambda: comp._project(xf, wkg, ttnn.float32), 8, 10)
    res["bit_identical"] = bool(ok)
    _save("kl", res)
    assert math.isfinite(res["kl_us"]["median"])


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixf_kp(mesh_device, device_params):
    """``V41_IXL=kp``: ``kp_pool`` against the composite pool (maximum, subtract, exp, multiply, add, divide) and the
    carry's two copies, on fp32 draws: three scales, equal scores, scores far apart (exp underflow), and a mix."""
    sub = _sub(mesh_device)
    d = C.HEAD_DIM
    g = torch.Generator().manual_seed(5212)
    rep = ttnn.ReplicateTensorToMesh(sub)

    def dev(t):
        return ttnn.from_torch(
            t.float(), device=sub, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )

    def rnd(s):
        return torch.randn(1, 1, 32, d, generator=g) * s

    draws = {f"scale{s}": [rnd(s) for _ in range(4)] for s in (0.01, 1.0, 30.0)}
    a = rnd(3.0)
    draws["equal_scores"] = [rnd(1.0), a, rnd(1.0), a.clone()]
    draws["far_apart"] = [rnd(1.0), rnd(1.0) - 200.0, rnd(1.0), rnd(1.0) + 200.0]
    mix = [rnd(1.0) for _ in range(4)]
    mix[1][..., ::3] += 90.0
    mix[3][..., 1::5] -= 90.0
    draws["mix"] = mix

    def composite(k0, s0, kv, score):
        m = ttnn.maximum(s0, score)
        e0, e1 = ttnn.exp(ttnn.subtract(s0, m)), ttnn.exp(ttnn.subtract(score, m))
        out = ttnn.divide(ttnn.add(ttnn.multiply(k0, e0), ttnn.multiply(kv, e1)), ttnn.add(e0, e1))
        ttnn.copy(kv, k0)
        ttnn.copy(score, s0)
        return out

    res, ok = {}, True
    for name, (k0t, s0t, kvt, sct) in draws.items():
        ref = composite(dev(k0t), dev(s0t), dev(kvt), dev(sct))
        k0, s0, kv, sc = dev(k0t), dev(s0t), dev(kvt), dev(sct)
        new = _ik.kp_pool(k0, s0, kv, sc)
        res[f"{name}_words"] = _words(new, ref)
        res[f"{name}_carry_words"] = [a + b for a, b in zip(_words(k0, kv), _words(s0, sc))]
        ok &= sum(res[f"{name}_words"]) == 0 and sum(res[f"{name}_carry_words"]) == 0
        if sum(res[f"{name}_words"]) and "where" not in res:
            rt = ttnn.to_torch(ttnn.get_device_tensors(ref)[0]).float()
            nt = ttnn.to_torch(ttnn.get_device_tensors(new)[0]).float()
            rel = ((rt - nt).abs() / rt.abs().clamp_min(1e-30)).max()
            res["where"] = {"draw": name, "max_abs": float((rt - nt).abs().max()), "max_rel": float(rel)}
        logger.info(f"V41_IXF probe kp {name}: {res[f'{name}_words']} carry {res[f'{name}_carry_words']}")
    k0t, s0t, kvt, sct = draws["scale1.0"]
    k0, s0, kv, sc = dev(k0t), dev(s0t), dev(kvt), dev(sct)
    res["composite_us"] = _trace_us(sub, lambda: composite(k0, s0, kv, sc), 8, 10)
    res["kp_us"] = _trace_us(sub, lambda: _ik.kp_pool(k0, s0, kv, sc), 8, 10)
    res["bit_identical"] = bool(ok)
    _save("kp", res)
    assert math.isfinite(res["kp_us"]["median"])


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixf_lg_ls(mesh_device, device_params):
    """``V41_IXL=lg``: ``segment_max(score, 8, ..., gather=(sb, pin, 0))`` against ``segment_max(gather_runs(score, sb,
    32, pin), 8, ...)``; ``V41_IXL=ls``: ``gather_runs(score, ids, 8, pin, cols=516)`` and ``id_map(..., length=516,
    rows_out=32)`` against the slice of ids, the gather, the id map and the pad rows' concat. The candidate source's
    shapes at 64K (8 users, W = 65,568, 2,048 superblocks of 2,049, 516 best blocks), per-row pins (two idle rows),
    sentinel ids. Both segment_max calls split a row's chunks over the grid, as the model's ``V41_SK_ATTN=...,isplit``
    does (a first run timed them unsplit: 8 cores)."""
    from models.demos.deepseek_v3_d_p.tt.v41.indexer import _topk

    sub = _sub(mesh_device)
    g = torch.Generator().manual_seed(5213)
    users, width, k, best = 8, 65568, C.CANDIDATE_TOPK_BLOCKS, 516
    nruns = width // 32
    rep = ttnn.ReplicateTensorToMesh(sub)

    def dev(t, dtype):
        return ttnn.from_torch(
            t, device=sub, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )

    score_t = torch.randn(1, 1, users, width, generator=g).to(torch.bfloat16)
    score_t[0, 0, 3, ::7] = 0.0  # ties
    score_t[0, 0, 5, 100:2000] = -0.0
    newest = torch.full((1, 1, 1, 32), -1, dtype=torch.int64)
    newest[0, 0, 0, :users] = torch.tensor([65535, 40000, 31, 1000, 65567, 12345, 64, 65000])
    newest[0, 0, 0, 6] = -1  # an idle row
    sb_t = torch.stack([torch.randperm(nruns, generator=g)[:k] for _ in range(users)])[None, None].to(torch.int64)
    sb_t[0, 0, 2, 1500:] = -1  # sentinels
    sb_t[0, 0, 6, 10:] = -1
    score = dev(score_t, ttnn.bfloat16)
    pin = dev(newest.to(torch.int32), ttnn.uint32)
    sb = dev(sb_t.to(torch.int32), ttnn.uint32)
    res, ok = {}, True
    saved = _ik.IXL
    try:
        _ik.IXL = saved | {"gather", "idmap"}
        rows = _ik.gather_runs(score, sb, 32, pin, 0)
        ref = _ik.segment_max(rows, 8, pin, 0, 31, split=True)
        new = _ik.segment_max(score, 8, pin, 0, 31, split=True, gather=(sb, pin, 0))
        res["lg_words"] = _words(new, ref)
        ref_u = _ik.segment_max(_ik.gather_runs(score, sb, 32), 8, pin, 0, 31, split=True)
        new_u = _ik.segment_max(score, 8, pin, 0, 31, split=True, gather=(sb, None, 0))
        res["lg_unbounded_words"] = _words(new_u, ref_u)
        ok &= sum(res["lg_words"]) == 0 and sum(res["lg_unbounded_words"]) == 0
        res["lg_ref_us"] = _trace_us(
            sub, lambda: _ik.segment_max(_ik.gather_runs(score, sb, 32, pin, 0), 8, pin, 0, 31, split=True), 8, 10
        )
        res["lg_us"] = _trace_us(
            sub, lambda: _ik.segment_max(score, 8, pin, 0, 31, split=True, gather=(sb, pin, 0)), 8, 10
        )
        # LS: ids of 2,048 blocks a row, the best 516 read in place
        ids_t = torch.stack([torch.randperm(width // 8, generator=g)[:k] for _ in range(users)])[None, None]
        ids_t[0, 0, 4, 300:] = -1
        ids = dev(ids_t.to(torch.int32), ttnn.uint32)
        ids_s = ttnn.slice(ids, [0, 0, 0, 0], [1, 1, users, best])
        g_ref = _ik.gather_runs(score, ids_s, 8, pin, 0)
        g_new = _ik.gather_runs(score, ids, 8, pin, 0, cols=best)
        res["ls_gather_words"] = _words(g_new, g_ref)
        pos = _topk(g_ref, C.INDEX_TOPK)
        pad = dev(torch.full((1, 1, 32 - users, C.INDEX_TOPK), -1, dtype=torch.int32), ttnn.uint32)
        m_ref = ttnn.concat([_ik.id_map(pos, ids_s, 3), pad], dim=2)
        m_new = _ik.id_map(pos, ids, 3, rows_out=32, length=best)
        res["ls_idmap_words"] = _words(m_new, m_ref)
        ok &= sum(res["ls_gather_words"]) == 0 and sum(res["ls_idmap_words"]) == 0
        res["ls_ref_us"] = _trace_us(
            sub,
            lambda: ttnn.concat(
                [_ik.id_map(_topk(_ik.gather_runs(score, ttnn.slice(ids, [0, 0, 0, 0], [1, 1, users, best]), 8, pin, 0),
                                  C.INDEX_TOPK), ttnn.slice(ids, [0, 0, 0, 0], [1, 1, users, best]), 3), pad], dim=2,
            ),
            8, 10,
        )
        res["ls_us"] = _trace_us(
            sub,
            lambda: _ik.id_map(_topk(_ik.gather_runs(score, ids, 8, pin, 0, cols=best), C.INDEX_TOPK), ids, 3,
                               rows_out=32, length=best),
            8, 10,
        )
    finally:
        _ik.IXL = saved
    res["bit_identical"] = bool(ok)
    _save("lg_ls", res)
    assert ok, res


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixf_lm(mesh_device, device_params):
    """``V41_IXL=lm``: ``sq_scores(..., maxima=True)`` against ``sq_scores`` (the score, word for word: only the
    dealing differs) and ``segment_max(score, 32, newest, 0, 0xFFFFFFFF, bound=True)`` (the maxima), at the candidate
    source's 64K slot (8 users, T = 65,568): pins mid-tile, at a tile's end, at the slot's end, one idle (sentinel); one
    user's query zero under negative head weights (every score +-0: the max's tie of -0 and +0)."""
    sub = _sub(mesh_device)
    g = torch.Generator().manual_seed(5214)
    users, t_len = 8, 65568
    rep = ttnn.ReplicateTensorToMesh(sub)

    def dev(t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(
            t, device=sub, dtype=dtype, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )

    q_t = torch.randn(1, 1, users, 32 * 128, generator=g) * 0.3
    w_t = torch.randn(1, 1, users, 32, generator=g)
    q_t[0, 0, 5] = 0.0
    w_t[0, 0, 5] = -w_t[0, 0, 5].abs()
    k_t = torch.randn(users, 1, t_len, 128, generator=g)
    newest = torch.full((1, 1, 1, 32), -1, dtype=torch.int64)
    newest[0, 0, 0, :users] = torch.tensor([65535, 40000, 31, 1000, 65567, 12345, 63, 65000])
    newest[0, 0, 0, 7] = -1
    q_rm = dev(q_t.to(torch.bfloat16), ttnn.bfloat16)
    w_rm = dev(w_t.to(torch.bfloat16), ttnn.bfloat16)
    k = dev(k_t.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    pin = dev(newest.to(torch.int32), ttnn.uint32)
    res = {}
    ref = _ik.sq_scores(q_rm, w_rm, k, pin, users)
    new, mx = _ik.sq_scores(q_rm, w_rm, k, pin, users, maxima=True)
    # the score's columns past each row's bound are unwritten in both: compare the written tiles alone
    rt = ttnn.to_torch(ttnn.get_device_tensors(ref)[0]).view(torch.int16)
    nt = ttnn.to_torch(ttnn.get_device_tensors(new)[0]).view(torch.int16)
    diff = 0
    for u in range(users):
        n = int(newest[0, 0, 0, u])
        end = t_len if n < 0 or n >= t_len else min(t_len, ((n + 1 + 31) // 32) * 32)
        diff += int((rt[0, 0, u, :end] != nt[0, 0, u, :end]).sum())
    res["score_words_written"] = diff
    seg = _ik.segment_max(ref, 32, pin, 0, 0xFFFFFFFF, bound=True)
    res["maxima_words"] = _words(mx, seg)
    if sum(res["maxima_words"]):
        a = ttnn.to_torch(ttnn.get_device_tensors(mx)[0]).view(torch.int16)
        b = ttnn.to_torch(ttnn.get_device_tensors(seg)[0]).view(torch.int16)
        where = (a != b).nonzero()[:8].tolist()
        res["maxima_where"] = [[w, int(a[tuple(w)]) & 0xFFFF, int(b[tuple(w)]) & 0xFFFF] for w in where]
    res["ref_us"] = _trace_us(
        sub, lambda: _ik.segment_max(_ik.sq_scores(q_rm, w_rm, k, pin, users), 32, pin, 0, 0xFFFFFFFF, bound=True), 8, 10
    )
    res["lm_us"] = _trace_us(sub, lambda: _one(_ik.sq_scores(q_rm, w_rm, k, pin, users, maxima=True)), 8, 10)
    res["sq_us"] = _trace_us(sub, lambda: _ik.sq_scores(q_rm, w_rm, k, pin, users), 8, 10)
    res["bit_identical"] = res["score_words_written"] == 0 and sum(res["maxima_words"]) == 0
    _save("lm", res)
    assert res["bit_identical"], res


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ixf_kr(mesh_device, device_params):
    """``V41_IXL=kr``: ``q_b(k, cos, sin, trans, 1, 64, users=8)`` of the normed index-key projection against
    ``to_layout(fp4_ue8m0_qdq(_Rope(k)), ROW_MAJOR)`` rows 0 .. 7 (``TtV41IndexKeys.forward``'s chain), on draws of
    the [32, 128] key at three scales and FP4 half-way values, positions to 64K."""
    sub = _sub(mesh_device)
    rope = _Rope(sub, C)
    g = torch.Generator().manual_seed(5215)
    rep = ttnn.ReplicateTensorToMesh(sub)

    def dev(t):
        return ttnn.from_torch(
            t.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )

    d, users = C.INDEX_HEAD_DIM, 8
    draws = {f"scale{s}": torch.randn(1, 1, 32, d, generator=g) * s for s in (0.05, 1.0, 20.0)}
    grid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -2.5, 6.0])
    half = torch.empty(1, 1, 32, d)
    half.view(-1)[:] = grid[torch.randint(0, len(grid), (half.numel(),), generator=g)]
    draws["fp4_halfway"] = half
    cos_t, sin_t = _rope_tables(torch.randint(0, 65536, (32,), generator=g))
    cos, sin = dev(cos_t), dev(sin_t)
    res, ok = {}, True
    for name, t in draws.items():
        kn = dev(t)
        ref = ttnn.to_layout(fp4_ue8m0_qdq(rope(kn, cos, sin)), ttnn.ROW_MAJOR_LAYOUT)
        ref = ttnn.slice(ref, [0, 0, 0, 0], [1, 1, users, d])
        new = _ik.q_b(kn, cos, sin, rope.trans_mat, 1, rope.rope_dim, users=users)
        res[f"{name}_words"] = _words(new, ref)
        ok &= sum(res[f"{name}_words"]) == 0
    kn = dev(draws["scale1.0"])
    res["chain_us"] = _trace_us(
        sub, lambda: ttnn.to_layout(fp4_ue8m0_qdq(rope(kn, cos, sin)), ttnn.ROW_MAJOR_LAYOUT), 8, 10
    )
    res["kr_us"] = _trace_us(sub, lambda: _ik.q_b(kn, cos, sin, rope.trans_mat, 1, rope.rope_dim, users=users), 8, 10)
    res["bit_identical"] = bool(ok)
    _save("kr", res)
    assert ok, res
