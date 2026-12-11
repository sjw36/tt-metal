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
