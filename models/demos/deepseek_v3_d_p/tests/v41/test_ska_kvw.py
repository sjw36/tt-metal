# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe for the KV write as ``SkQKV``'s epilogue (``V41_SK_ATTN=...,kvw``),
before any kernel: whether the epilogue can reproduce the decode's
separate programs word for word.

``batch_decode._attention`` writes a step's KV row as ``attn._rope`` (``rotary_embedding_llama`` on the last 64 dims,
its default compute config: HiFi4, bf16 DST, bf16 intermediates), ``fp8_qdq``, ``to_bfp8_rows`` (row-major, each
512-row a 16 x 32 block, tilized to bfloat8_b) and ``scatter_rows``. ``SkQKV``'s compute kernel runs with fp32 DST
(one config for the whole kernel). Two questions, on random normed-like kv tiles and the model's RoPE rows:

1. the RoPE tail with fp32 DST (HiFi4 and HiFi2) and with bf16 DST at HiFi2, against the default, word for word;
2. the bfloat8_b packing of the QDQ'd kv tiles as they stand (standard tiles: each 16-element exponent group 16
   consecutive dims of one user, as in the pool's rows) against ``to_bfp8_rows``' values, value for value; and the
   whole chain with the fp32-DST RoPE against the default chain.

Results in ``$V41_SKA_OUT`` (JSON) and the log; the test fails only on a host error."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat
from models.demos.deepseek_v3_d_p.tt.v41.pool import from_bfp8_rows, to_bfp8_rows
from models.demos.deepseek_v3_d_p.tt.v41.qdq import fp8_qdq
from models.demos.deepseek_v3_d_p.tt.v41.rope import cos_sin

ROPE, WIDTH = 64, 512


def _words(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.bfloat16).view(torch.int16)


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_ska_kvw_rope(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, 0))
    rep = ttnn.ReplicateTensorToMesh(sub)
    put = lambda t, dtype=ttnn.bfloat16: ttnn.from_torch(
        t, device=sub, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
    )
    trans = put(get_rot_transformation_mat())
    hifi = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2}
    arms = {
        f"{f}_{'fp32' if acc else 'bf16'}": ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=hifi[f], fp32_dest_acc_en=acc, packer_l1_acc=False, math_approx_mode=not acc
        )
        for f in ("hifi4", "hifi2")
        for acc in (False, True)
    }
    g = torch.Generator().manual_seed(17)
    result = {"cases": []}
    for case in range(8):
        compressed = case % 2 == 1
        positions = torch.randint(0, 266240, (32,), generator=g)
        cos, sin = (put(t.to(torch.bfloat16)) for t in cos_sin(DeepSeekV41FlashConfig, compressed, positions))
        scale = torch.logspace(-2, 1, WIDTH)[torch.randperm(WIDTH, generator=g)]
        kv = put((torch.randn(1, 1, 32, WIDTH, generator=g) * scale).to(torch.bfloat16))
        nope = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, 32, WIDTH - ROPE])
        tail = ttnn.slice(kv, [0, 0, 0, WIDTH - ROPE], [1, 1, 32, WIDTH])
        ref = ttnn.experimental.rotary_embedding_llama(tail, cos, sin, trans, is_decode_mode=False)
        ref_w = _words(ref)
        row = {"case": case, "compressed": compressed}
        full = {}
        for name, cfg in arms.items():
            got = ttnn.experimental.rotary_embedding_llama(
                tail, cos, sin, trans, is_decode_mode=False, compute_kernel_config=cfg
            )
            w = _words(got)
            diff = ref_w != w
            row[f"rope_{name}_words_differ"] = int(diff.sum())
            if diff.any():
                a = ttnn.to_torch(ttnn.get_device_tensors(ref)[0]).float()
                b = ttnn.to_torch(ttnn.get_device_tensors(got)[0]).float()
                row[f"rope_{name}_max_abs"] = float((a - b).abs().max())
            full[name] = ttnn.concat([nope, got], dim=-1)
        ref_full = ttnn.concat([nope, ref], dim=-1)
        q8 = fp8_qdq(ref_full)
        rows = to_bfp8_rows(q8)
        rows_v = ttnn.to_torch(ttnn.get_device_tensors(from_bfp8_rows(rows))[0]).float()
        packed = ttnn.typecast(q8, ttnn.bfloat8_b)  # standard bfloat8_b tiles of the QDQ'd kv, as the epilogue packs
        packed_v = ttnn.to_torch(ttnn.get_device_tensors(ttnn.typecast(packed, ttnn.bfloat16))[0]).float()
        row["tile_pack_values_differ"] = int((rows_v.view(-1) != packed_v.view(-1)).sum())
        for name in ("hifi4_fp32", "hifi2_fp32"):
            alt = ttnn.to_torch(ttnn.get_device_tensors(from_bfp8_rows(to_bfp8_rows(fp8_qdq(full[name]))))[0]).float()
            row[f"chain_{name}_values_differ"] = int((rows_v.view(-1) != alt.view(-1)).sum())
        logger.info(f"V41_SKA_KVW {json.dumps(row)}")
        result["cases"].append(row)
    keys = [k for k in result["cases"][0] if k.endswith("differ")]
    result["total"] = {k: sum(c[k] for c in result["cases"]) for k in keys}
    logger.info("V41_SKA_KVW_TOTAL " + json.dumps(result["total"]))
    out = os.environ.get("V41_SKA_OUT")
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_ska_kvw_round(mesh_device, device_params):
    """The reference chain's inputs and outputs for a host fit of its roundings: per case the
    kv tile (bf16, [32, 512]), the RoPE rows, ``rotary_embedding_llama``'s tail (default config), the FP8 QDQ of the
    roped kv (bf16) and ``to_bfp8_rows``' values of it, saved with ``torch.save`` to ``$V41_SKA_DUMP``."""
    sub = mesh_device.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, 0))
    rep = ttnn.ReplicateTensorToMesh(sub)
    put = lambda t: ttnn.from_torch(
        t, device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])
    trans = put(get_rot_transformation_mat())
    g = torch.Generator().manual_seed(329)
    cases = []
    for case in range(16):
        positions = torch.randint(0, 266240, (32,), generator=g)
        cos_h, sin_h = (t.to(torch.bfloat16) for t in cos_sin(DeepSeekV41FlashConfig, case % 2 == 1, positions))
        scale = torch.logspace(-2, 1, WIDTH)[torch.randperm(WIDTH, generator=g)]
        kv_h = (torch.randn(1, 1, 32, WIDTH, generator=g) * scale).to(torch.bfloat16)
        kv = put(kv_h)
        nope = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, 32, WIDTH - ROPE])
        tail = ttnn.slice(kv, [0, 0, 0, WIDTH - ROPE], [1, 1, 32, WIDTH])
        ref = ttnn.experimental.rotary_embedding_llama(tail, put(cos_h), put(sin_h), trans, is_decode_mode=False)
        q8 = fp8_qdq(ttnn.concat([nope, ref], dim=-1))
        rows = from_bfp8_rows(to_bfp8_rows(q8))
        cases.append(
            dict(kv=kv_h, cos=cos_h, sin=sin_h, rope=host(ref).to(torch.bfloat16), q8=host(q8).to(torch.bfloat16),
                 rows=host(rows).float())
        )
    out = os.environ.get("V41_SKA_DUMP")
    if out:
        torch.save(dict(cases=cases, trans=get_rot_transformation_mat()), out)
    logger.info(f"V41_SKA_KVW_ROUND {len(cases)} cases -> {out}")


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_ska_kvw_rope_parts(mesh_device, device_params):
    """``rotary_embedding_llama``'s roundings taken apart: on random rope tails and the model's
    RoPE rows, the op (default config, bf16 DST) with sin = 0 (out = x * cos), cos = 0 (out = rotated * sin),
    cos = sin = 1 (out = x + rotated) and both rows; the same four with fp32 DST; and ``ttnn.multiply`` /
    ``ttnn.add`` of the same operands. Saved to ``$V41_SKA_DUMP`` for a host fit."""
    sub = mesh_device.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, 0))
    rep = ttnn.ReplicateTensorToMesh(sub)
    put = lambda t: ttnn.from_torch(
        t.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
    )
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.bfloat16)
    trans = put(get_rot_transformation_mat())
    f32 = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False, math_approx_mode=False
    )
    g = torch.Generator().manual_seed(330)
    cases = []
    for case in range(16):
        positions = torch.randint(0, 266240, (32,), generator=g)
        cos_h, sin_h = (t.to(torch.bfloat16) for t in cos_sin(DeepSeekV41FlashConfig, case % 2 == 1, positions))
        scale = torch.logspace(-2, 1, ROPE)[torch.randperm(ROPE, generator=g)]
        x_h = (torch.randn(1, 1, 32, ROPE, generator=g) * scale).to(torch.bfloat16)
        x, cos, sin = put(x_h), put(cos_h), put(sin_h)
        zero, one = put(torch.zeros_like(cos_h)), put(torch.ones_like(cos_h))
        rot = ttnn.concat(
            [ttnn.matmul(ttnn.slice(x, [0, 0, 0, 32 * j], [1, 1, 32, 32 * j + 32]), trans) for j in range(2)], dim=-1
        )  # the rotation is one 32 x 32 tile, applied to each of the tail's two tiles
        c = dict(x=x_h, cos=cos_h, sin=sin_h, rot=host(rot))
        for name, (cc, ss) in dict(xcos=(cos, zero), rotsin=(zero, sin), add=(one, one), full=(cos, sin)).items():
            c[name] = host(ttnn.experimental.rotary_embedding_llama(x, cc, ss, trans, is_decode_mode=False))
            c[name + "_f32"] = host(
                ttnn.experimental.rotary_embedding_llama(
                    x, cc, ss, trans, is_decode_mode=False, compute_kernel_config=f32
                )
            )
        c["mul_xcos"] = host(ttnn.multiply(x, cos))
        c["add_xrot"] = host(ttnn.add(x, rot))
        cases.append(c)
    out = os.environ.get("V41_SKA_DUMP")
    if out:
        torch.save(dict(cases=cases, trans=get_rot_transformation_mat()), out)
    logger.info(f"V41_SKA_KVW_ROPE_PARTS {len(cases)} cases -> {out}")


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ska_kvw_write(mesh_device, device_params):
    """``SkQKV(xq, kvw=...)`` against ``SkQKV(xq)``'s kv through ``batch_decode._attention``'s four programs
    (``_rope``, ``fp8_qdq``, ``to_bfp8_rows``, ``scatter_rows``) on a (2, 4) submesh, random weights: both write into
    copies of one randomly filled BFP8_ROWS pool, compared value for value over the whole pool on every chip (an
    unwritten or misplaced byte shows), at 32 users and at 4 (one sentinel). Then the traced time of both.
    For each RoPE rounding in ``$V41_SKA_RNDS`` (``"m,a;m,a;..."``, ``sk_attn.KVW_RND``'s form; default
    the env's ``KVW_RND`` alone), the differing values split into the no-RoPE dims and the RoPE dims; times for
    ``KVW_RND``."""
    from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
    from models.demos.deepseek_v3_d_p.tt.v41.pool import scatter_rows
    from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import KVW_RND, SkQKV

    hidden, q_lora, head_dim, heads, eps = 5120, 1280, 512, 64, 1e-6
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rows, tp = tuple(sub.shape)
    torch.manual_seed(327)
    shard = lambda dim: ttnn.ShardTensor2dMesh(sub, (rows, tp), dims=(None, dim))
    rep = ttnn.ReplicateTensorToMesh(sub)
    dram = ttnn.DRAM_MEMORY_CONFIG

    def weight(k, n, dim):
        w = torch.randn(1, 1, k, n) / k**0.5
        return ttnn.from_torch(w, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard(dim))

    gamma = lambda n: ttnn.from_torch(
        (1 + 0.1 * torch.randn(1, 1, 1, n)).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT, mesh_mapper=rep,
    )
    sk = SkQKV(
        weight(hidden, q_lora, 2), weight(hidden, head_dim, 2), weight(q_lora, heads * head_dim, 3), gamma(q_lora),
        gamma(head_dim), eps, sub, tp=tp,
    )
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, hidden).to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        mesh_mapper=shard(3),
    )
    xq = fp8_qdq(x)
    trans = ttnn.from_torch(
        get_rot_transformation_mat(), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep
    )
    pool_rows, stride, dst_base = 2304, 64, 130
    pool_host = torch.randn(1, 1, 16 * pool_rows, 32)
    result = {"kvw_rnd": list(KVW_RND)}
    rnds = [tuple(int(v) for v in r.split(",")) for r in os.environ.get("V41_SKA_RNDS", "").split(";") if r]
    rnds = rnds or [KVW_RND]
    for users, sentinel in ((32, None), (4, 2)):
        positions = torch.randint(0, 266240, (32,))
        cos, sin = (
            ttnn.from_torch(
                t.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep
            )
            for t in cos_sin(DeepSeekV41FlashConfig, True, positions)
        )
        targets = torch.randperm(stride)[:32].to(torch.int32)
        if sentinel is not None:
            targets[sentinel] = -1  # 0xFFFFFFFF as uint32: the sentinel
        ring = ttnn.from_torch(
            targets.view(1, 1, 1, 32),
            device=sub, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=dram, mesh_mapper=rep,
        )
        pools = [
            ttnn.from_torch(pool_host, device=sub, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=dram,
                            mesh_mapper=rep)
            for _ in range(2 + len(rnds))
        ]
        kvw = dict(cos=cos, sin=sin, trans=trans, pool=pools[1], ring=ring, dst_base=dst_base, stride=stride,
                   users=users)

        def reference():
            _, kv, _ = sk(xq)
            nope = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, 32, WIDTH - ROPE])
            tail = ttnn.slice(kv, [0, 0, 0, WIDTH - ROPE], [1, 1, 32, WIDTH])
            roped = ttnn.concat(
                [nope, ttnn.experimental.rotary_embedding_llama(tail, cos, sin, trans, is_decode_mode=False)], dim=-1
            )
            r = to_bfp8_rows(fp8_qdq(roped))
            scatter_rows(r, pools[0], ring, dst_base=dst_base, stride=stride, rows=users)
            return kv

        kv_ref = reference()
        case = f"u{users}"
        for i, rnd in enumerate(rnds):
            _, kv_r, _ = sk(xq, kvw=dict(kvw, pool=pools[2 + i], rnd=rnd))
            key = f"{case}_rnd{''.join(map(str, rnd))}"
            nope = rope = 0
            for a, b in zip(ttnn.get_device_tensors(pools[0]), ttnn.get_device_tensors(pools[2 + i])):
                d = ttnn.to_torch(a).float().view(pool_rows, WIDTH) != ttnn.to_torch(b).float().view(pool_rows, WIDTH)
                nope += int(d[:, : WIDTH - ROPE].sum())
                rope += int(d[:, WIDTH - ROPE :].sum())
            result[f"{key}_nope_values_differ"] = nope
            result[f"{key}_rope_values_differ"] = rope
            logger.info(f"V41_SKA_KVW_RND {key} nope {nope} rope {rope}")
        _, kv_got, _ = sk(xq, kvw=kvw)
        result[f"{case}_kv_words_differ"] = sum(
            int((ttnn.to_torch(a).view(torch.int16) != ttnn.to_torch(b).view(torch.int16)).sum())
            for a, b in zip(ttnn.get_device_tensors(kv_ref), ttnn.get_device_tensors(kv_got))
        )
        differ, chips = 0, []
        for a, b in zip(ttnn.get_device_tensors(pools[0]), ttnn.get_device_tensors(pools[1])):
            a, b = ttnn.to_torch(a).float().view(pool_rows, WIDTH), ttnn.to_torch(b).float().view(pool_rows, WIDTH)
            bad = (a != b).any(dim=1).nonzero().flatten().tolist()
            differ += int((a != b).sum())
            chips.append(bad[:8])
        result[f"{case}_pool_values_differ"] = differ
        result[f"{case}_pool_rows_differ_first"] = chips
        written = [dst_base + u * stride + int(targets[u]) for u in range(users) if u != sentinel]
        a = ttnn.to_torch(ttnn.get_device_tensors(pools[0])[0]).float().view(pool_rows, WIDTH)
        result[f"{case}_rows_changed_by_reference"] = int(
            (a != ttnn.to_torch(ttnn.from_torch(pool_host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()
             .view(pool_rows, WIDTH)).any(dim=1).sum()
        )
        result[f"{case}_rows_expected"] = len(written)
        result[f"{case}_reference_us"] = _trace_us(sub, reference, 4, 10)
        result[f"{case}_kvw_us"] = _trace_us(sub, lambda: sk(xq, kvw=kvw)[1], 4, 10)
        result[f"{case}_qkv_alone_us"] = _trace_us(sub, lambda: sk(xq)[1], 4, 10)
        logger.info(f"V41_SKA_KVW_WRITE {case} " + json.dumps({k: v for k, v in result.items() if k.startswith(case)}))
    out = os.environ.get("V41_SKA_OUT")
    if out:
        with open(out.replace(".json", "-write.json"), "w") as f:
            json.dump(result, f, indent=1)
