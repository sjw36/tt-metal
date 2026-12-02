# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Probe of the decode's dense index path (part
4): the traced time of one ``indexer_score_dsa`` call and one ``topk_large_indices`` call as ``_index`` makes them on
a stage's (2, 4) submesh (4 users a chip), at the served pool's slot widths and a range of bounds, to locate what a
call's time is set by before a phase is designed:

* the score: q ``[1, 32, 32, 128]`` bf16 against one user's bfloat8_b keys ``[4, 1, W, 128]``, bounded by a length
  page read on device (``kv_len_tensor``, offset 1), W the ratio-2 slot (133,152) and the ratio-1 slot (266,272);
* the top-k: a ``[1, 1, R, 133,152]`` bf16 row-major score, 512 of it, bounded with the exact order
  (``tail_order`` 2, the arm's ``merge``) and without it (0), at R 32 and 4, and unbounded.

Random data; no reference: timing only. Results in ``$V41_SKA_OUT`` (JSON) and the log."""

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us

USERS = 4


def _page(sub, values):
    """A ``[1, 1, 1, 32]`` uint32 row-major DRAM page (the step's newest page), replicated."""
    v = list(values) + [0] * (32 - len(values))
    return ttnn.from_torch(
        torch.tensor(v, dtype=torch.int64).view(1, 1, 1, 32).to(torch.int32),
        device=sub,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(sub),
    )


def _length(page, u: int):
    return ttnn.slice(page, [0, 0, 0, u], [1, 1, 1, u + 1])


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ska_index_times(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rep = ttnn.ReplicateTensorToMesh(sub)
    result = {}
    g = torch.Generator().manual_seed(11)
    calls, replays = 8, 10

    q = ttnn.from_torch(
        torch.randn(1, 32, 32, 128, generator=g), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
    )
    w = ttnn.from_torch(
        torch.randn(1, 1, 32, 32, generator=g), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
    )
    for width, bounds in ((133152, (256, 3328, 6656, 13312, 26624, 32770, 66560, 133120)), (266272, (65539, 133120))):
        cap = width - 32
        block = ttnn.from_torch(
            torch.randn(1, 1, 8192, 128, generator=g), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )
        k = ttnn.repeat(block, ttnn.Shape([USERS, 1, width // 8192 + 1, 1]))
        k = ttnn.typecast(ttnn.slice(k, [0, 0, 0, 0], [USERS, 1, width, 128]), ttnn.bfloat8_b)
        ttnn.deallocate(block)
        assert k.dtype == ttnn.bfloat8_b, k.dtype
        config = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=min(256, width), head_group_size=0)

        def score(length, u=1):
            extra = {"kv_len_tensor": length, "kv_len_offset": 1} if length is not None else {}
            return ttnn.experimental.indexer_score_dsa(
                q, k, w, chunk_start_idx=cap, seq_shard_axes=[], program_config=config, cache_batch_idx=u, **extra
            )

        result[f"score_w{width}_full_us"] = _trace_us(sub, lambda: score(None), calls, replays)
        for b in bounds:
            page = _page(sub, [b - 1] * USERS)
            length = _length(page, 1)
            result[f"score_w{width}_L{b}_us"] = _trace_us(sub, lambda: score(length), calls, replays)
            logger.info(f"score W {width} L {b}: {result[f'score_w{width}_L{b}_us']}")
        ttnn.deallocate(k)

    width = 133152
    for rows in (32, 4):
        s = ttnn.from_torch(
            torch.randn(1, 1, rows, width, generator=g), device=sub, dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )
        result[f"topk_r{rows}_full_us"] = _trace_us(
            sub, lambda: ttnn.experimental.topk_large_indices(s, k=512), calls, replays
        )
        for b in (513, 4097, 32770, 66560, 133120):
            page = _page(sub, [b - 1] * USERS)
            length = _length(page, 1)
            for order in (2, 0):
                result[f"topk_r{rows}_L{b}_o{order}_us"] = _trace_us(
                    sub,
                    lambda: ttnn.experimental.topk_large_indices(
                        s, k=512, valid_length_tensor=length, valid_length_offset=1, tail_order=order
                    ),
                    calls,
                    replays,
                )
                logger.info(f"topk R {rows} L {b} order {order}: {result[f'topk_r{rows}_L{b}_o{order}_us']}")
        ttnn.deallocate(s)

    logger.info("V41_SKA_INDEX " + json.dumps(result))
    out = os.environ.get("V41_SKA_OUT")
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ska_topk_rows(mesh_device, device_params):
    """``V41_SK_ATTN=...,itopk`` (tt/v41/ska_index.py ``topk_rows``): row u of user u's score under user u's bound in
    one program against the per-user ``topk_large_indices`` call's row u (the decode's ``_topk`` with the exact order),
    word for word, at the 266,240 pool's ratio-2 width (Classic body, ``tail_order`` 2 and 0) and the 5,120 pool's
    (2,592, the fused body); scores quantized to a few levels (ties), the columns past each user's bound filled with
    larger values (the bounded score leaves them unwritten). Then the traced time of both, at 64K-like bounds."""
    from models.demos.deepseek_v3_d_p.tt.v41.ska_index import topk_rows

    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rep = ttnn.ReplicateTensorToMesh(sub)
    result = {}
    g = torch.Generator().manual_seed(5)
    for width, visible in ((133152, (32770, 513, 4097, 133120)), (2592, (2560, 1, 600, 1500))):
        scores, host = [], []
        for u in range(USERS):
            s = (torch.randint(0, 64, (1, 1, 32, width), generator=g).float() / 64 - 0.5)
            s[..., visible[u] :] += 100.0  # unwritten columns past the bound: must never be read
            host.append(s)
            scores.append(
                ttnn.from_torch(
                    s.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
                )
            )
        page = _page(sub, [v - 1 for v in visible])
        lengths = [_length(page, u) for u in range(USERS)]
        for order in (2, 0):
            got = ttnn.to_torch(ttnn.get_device_tensors(topk_rows(scores, lengths, 512, order))[0]).to(torch.int64)
            bad = []
            for u in range(USERS):
                ref = ttnn.experimental.topk_large_indices(
                    scores[u], k=512, valid_length_tensor=lengths[u], valid_length_offset=1, tail_order=order
                )
                r = ttnn.to_torch(ttnn.get_device_tensors(ref)[0]).to(torch.int64)[0, 0, u]
                if not torch.equal(got[0, 0, u], r):
                    bad.append((u, int((got[0, 0, u] != r).sum())))
            result[f"rows_w{width}_o{order}_differ"] = bad
            logger.info(f"topk_rows W {width} order {order}: rows differing {bad}")

        def per_user():
            outs = []
            for u in range(USERS):
                t = ttnn.experimental.topk_large_indices(
                    scores[u], k=512, valid_length_tensor=lengths[u], valid_length_offset=1, tail_order=2
                )
                outs.append(ttnn.slice(t, [0, 0, u, 0], [1, 1, u + 1, 512]))
            return ttnn.concat(outs, dim=2)

        page64 = _page(sub, [32769, 32768, 32770, 32767])
        lengths64 = [_length(page64, u) for u in range(USERS)]
        lengths = lengths64
        result[f"per_user_w{width}_us"] = _trace_us(sub, per_user, 4, 10)
        result[f"topk_rows_w{width}_us"] = _trace_us(sub, lambda: topk_rows(scores, lengths, 512, 2), 4, 10)
        logger.info(f"W {width}: per-user {result[f'per_user_w{width}_us']}, rows {result[f'topk_rows_w{width}_us']}")
        for s in scores:
            ttnn.deallocate(s)

    logger.info("V41_SKA_TOPK_ROWS " + json.dumps(result))
    out = os.environ.get("V41_SKA_OUT")
    if out:
        with open(out.replace(".json", "-rows.json"), "w") as f:
            json.dump(result, f, indent=1)
    assert all(not v for key, v in result.items() if key.endswith("_differ")), result


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ska_score_rr(mesh_device, device_params):
    """``V41_SK_ATTN=...,iscore`` (tt/v41/ska_index.py ``score_rr``): the bounded index score with its k units dealt
    round-robin, against ``indexer_score_dsa`` as ``_index`` calls it, word for word over every row's bounded columns
    (each user's slot, bounds from 1 to the slot), at the 266,240 pool's ratio-2 (133,152) and ratio-1 (266,272)
    widths; then the traced time of both at the 64K point's bounds (32,770 and 65,539)."""
    from models.demos.deepseek_v3_d_p.tt.v41.ska_index import score_rr

    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rep = ttnn.ReplicateTensorToMesh(sub)
    result = {}
    g = torch.Generator().manual_seed(3)
    q = ttnn.from_torch(
        torch.randn(1, 32, 32, 128, generator=g), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
    )
    w = ttnn.from_torch(
        torch.randn(1, 1, 32, 32, generator=g), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
    )
    cases = ((133152, (32770, 513, 4097, 133120), 32770), (266272, (65539, 1, 7777, 266240), 65539))
    for kdt, (width, visible, live) in [(d, c) for d in (ttnn.bfloat16, ttnn.bfloat8_b) for c in cases]:
        cap = width - 32
        k = ttnn.from_torch(
            torch.randn(USERS, 1, width, 128, generator=g), device=sub, dtype=kdt,
            layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )
        kc = min(256, width)
        config = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=kc, head_group_size=0)
        page = _page(sub, [v - 1 for v in visible])
        bad = []
        for u in range(USERS):
            length = _length(page, u)
            ref = ttnn.experimental.indexer_score_dsa(
                q, k, w, chunk_start_idx=cap, seq_shard_axes=[], program_config=config, cache_batch_idx=u,
                kv_len_tensor=length, kv_len_offset=1,
            )
            got = score_rr(q, k, w, cap, u, length, 1, kc)
            for dev, (a, b) in enumerate(zip(ttnn.get_device_tensors(ref), ttnn.get_device_tensors(got))):
                a = ttnn.to_torch(a)[..., : visible[u]].view(torch.int16)
                b = ttnn.to_torch(b)[..., : visible[u]].view(torch.int16)
                n = int((a != b).sum())
                if n:
                    bad.append((u, dev, n))
        width = f"{width}_{str(kdt).split('.')[-1]}"  # the keys' dtype in the result keys
        result[f"score_rr_w{width}_differ"] = bad
        logger.info(f"score_rr W {width}: (user, device, words differing) {bad}")
        page64 = _page(sub, [live - 1] * USERS)
        length64 = _length(page64, 1)
        result[f"score_w{width}_L{live}_us"] = _trace_us(
            sub,
            lambda: ttnn.experimental.indexer_score_dsa(
                q, k, w, chunk_start_idx=cap, seq_shard_axes=[], program_config=config, cache_batch_idx=1,
                kv_len_tensor=length64, kv_len_offset=1,
            ),
            8,
            10,
        )
        result[f"score_rr_w{width}_L{live}_us"] = _trace_us(sub, lambda: score_rr(q, k, w, cap, 1, length64, 1, kc), 8, 10)
        logger.info(f"W {width} L {live}: op {result[f'score_w{width}_L{live}_us']}, rr {result[f'score_rr_w{width}_L{live}_us']}")
        ttnn.deallocate(k)

    logger.info("V41_SKA_SCORE_RR " + json.dumps(result))
    out = os.environ.get("V41_SKA_OUT")
    if out:
        with open(out.replace(".json", "-score-rr.json"), "w") as f:
            json.dump(result, f, indent=1)
    assert all(not v for key, v in result.items() if key.endswith("_differ")), result


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ska_imask(mesh_device, device_params):
    """``V41_SK_ATTN=...,imask``: the candidate source's batched selection (``select_source_users``, L20 at the 266,240
    pool: 266,272 columns, superblocks) on its bounded scores without the additive mask, the kernels bounding each row
    at its pin, against the masked selection, word for word on every active row (the top-k and the published block
    ids); user scores random with ties, the columns past each user's bound filled with large values (the bounded
    score leaves them unwritten), rows past the users idle (sentinel pins, as the decode tile's)."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig
    from models.demos.deepseek_v3_d_p.tt.v41.batch_decode import select_source_users
    from models.demos.deepseek_v3_d_p.tt.v41.indexer import DecodePins, TtV41Indexer

    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rep = ttnn.ReplicateTensorToMesh(sub)
    result = {}
    width, rows = 266272, 32
    stub = TtV41Indexer.__new__(TtV41Indexer)
    stub.config, stub.is_candidate_source, stub.uses_candidates = DeepSeekV41FlashConfig, True, False
    stub.mesh_device, stub._split_consts = sub, {}
    g = torch.Generator().manual_seed(9)
    for case, visible in (("64k", (65539, 65000, 66000, 65539)), ("mixed", (65539, 1023, 9000, 266240))):
        scores = []
        for u in range(USERS):
            s = torch.randint(0, 256, (1, 1, rows, width), generator=g).float() / 64 - 2.0
            s[..., visible[u] :] = 50.0  # unwritten past the bound
            scores.append(
                ttnn.from_torch(
                    s.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
                )
            )
        vis = list(visible) + [0] * (rows - USERS)
        cols = torch.arange(width).view(1, 1, 1, -1)
        m = torch.where(cols >= torch.tensor(vis).view(1, 1, rows, 1), float("-inf"), 0.0)
        mask = ttnn.from_torch(
            m.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )
        newest = [v - 1 for v in visible] + [0xFFFFFFFF] * (rows - USERS)
        page = ttnn.from_torch(
            torch.tensor(newest, dtype=torch.int64).view(1, 1, 1, rows).to(torch.int32), device=sub,
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )
        pins = DecodePins(page)
        outs = {}
        for bounded in (False, True):
            copies = [ttnn.clone(s) for s in scores]
            topk, blocks = select_source_users(stub, copies, None if bounded else mask, pins, 512, True, bounded)
            outs[bounded] = (
                ttnn.to_torch(ttnn.get_device_tensors(topk)[0]).to(torch.int64)[0, 0, :USERS],
                ttnn.to_torch(ttnn.get_device_tensors(blocks.ids)[0]).to(torch.int64)[0, 0, :USERS],
            )
        result[f"imask_{case}_topk_rows_differ"] = [
            u for u in range(USERS) if not torch.equal(outs[False][0][u], outs[True][0][u])
        ]
        result[f"imask_{case}_ids_rows_differ"] = [
            u for u in range(USERS) if not torch.equal(outs[False][1][u], outs[True][1][u])
        ]
        logger.info(f"imask {case}: {result}")
        for s in scores:
            ttnn.deallocate(s)
    logger.info("V41_SKA_IMASK " + json.dumps(result))
    assert all(not v for v in result.values()), result


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_ska_irows(mesh_device, device_params):
    """``V41_SK_ATTN=...,irows``: L20's batched, unmasked selection (``select_source_users`` with
    ``bounded``, 266,272 columns, superblocks) on the live users' rows alone against the 32-row form, word for word
    on every live row (the top-k and the published block ids), at 4 users (64K, mixed) and 1 user (4 a rank); and the
    traced time of the selection's parts on each form at 64K: the row build (slices and concat), the superblock
    ``segment_max``, the whole ``select``; each with ``isplit`` (``segment_max``'s chunks of a row dealt over cores) as
    well, its maxima and selection against the unsplit ones word for word."""
    from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig
    from models.demos.deepseek_v3_d_p.tt.v41.batch_decode import select_source_users
    from models.demos.deepseek_v3_d_p.tt.v41.indexer import SUPERBLOCK, DecodePins, TtV41Indexer
    from models.demos.deepseek_v3_d_p.tt.v41 import indexer_kernels as ik
    from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import segment_max

    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    rep = ttnn.ReplicateTensorToMesh(sub)
    result = {}
    width, rows = 266272, 32
    stub = TtV41Indexer.__new__(TtV41Indexer)
    stub.config, stub.is_candidate_source, stub.uses_candidates = DeepSeekV41FlashConfig, True, False
    stub.mesh_device, stub._split_consts = sub, {}
    g = torch.Generator().manual_seed(331)
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.int64)
    for case, visible in (("64k", (65539, 65000, 66000, 65539)), ("mixed", (65539, 1023, 9000, 266240)), ("one", (65539,))):
        users = len(visible)
        scores = []
        for u in range(users):
            s = torch.randint(0, 256, (1, 1, rows, width), generator=g).float() / 64 - 2.0
            s[..., visible[u] :] = 50.0  # unwritten past the bound
            scores.append(
                ttnn.from_torch(
                    s.to(torch.bfloat16), device=sub, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
                )
            )
        newest = [v - 1 for v in visible] + [0xFFFFFFFF] * (rows - users)
        page = ttnn.from_torch(
            torch.tensor(newest, dtype=torch.int64).view(1, 1, 1, rows).to(torch.int32), device=sub,
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep,
        )
        pins = DecodePins(page)
        outs = {}
        for live in (False, True):
            copies = [ttnn.clone(s) for s in scores]
            topk, blocks = select_source_users(stub, copies, None, pins, 512, True, True, live_only=live)
            outs[live] = (host(topk)[0, 0, :users], host(blocks.ids)[0, 0, :users])
            result[f"irows_{case}_live{int(live)}_shapes"] = [list(topk.shape), list(blocks.ids.shape)]
        result[f"irows_{case}_topk_rows_differ"] = [
            u for u in range(users) if not torch.equal(outs[False][0][u], outs[True][0][u])
        ]
        result[f"irows_{case}_ids_rows_differ"] = [
            u for u in range(users) if not torch.equal(outs[False][1][u], outs[True][1][u])
        ]
        logger.info(f"irows {case}: {result}")
        if case == "64k":
            calls, replays = 4, 10

            def build(n):
                parts = [ttnn.slice(s, [0, 0, u, 0], [1, 1, u + 1, width]) for u, s in enumerate(scores)]
                if n > users:
                    parts.append(ttnn.slice(scores[-1], [0, 0, users, 0], [1, 1, n, width]))
                out = ttnn.concat(parts, dim=2)
                for p in parts:
                    ttnn.deallocate(p)
                return out

            def select(score):
                topk, blocks = stub.select(score, pins, 0, 512, None, bounded=True, seg_bound=True)
                ttnn.deallocate(blocks.ids)
                return topk

            for n in (rows, users):
                score = build(n)
                pin, base = pins.pin(0)
                result[f"time_{n}rows_build_us"] = _trace_us(sub, lambda: build(n), calls, replays)
                for split in (False, True):
                    tag = f"{n}rows{'_split' if split else ''}"
                    seg = lambda: segment_max(score, SUPERBLOCK, pin, base, 0xFFFFFFFF, bound=True, split=split)
                    result[f"time_{tag}_segmax_sb_us"] = _trace_us(sub, seg, calls, replays)
                    ik.SEGMAX_SPLIT = split
                    result[f"time_{tag}_select_us"] = _trace_us(sub, lambda: select(score), calls, replays)
                    topk, blocks = stub.select(score, pins, 0, 512, None, bounded=True, seg_bound=True)
                    got = (host(topk)[0, 0, :users], host(blocks.ids)[0, 0, :users])
                    m = host(segment_max(score, SUPERBLOCK, pin, base, 0xFFFFFFFF, bound=True, split=split))
                    ik.SEGMAX_SPLIT = False
                    if not split:
                        ref, ref_m = got, m
                    else:
                        result[f"isplit_{n}rows_segmax_rows_differ"] = [
                            r for r in range(n) if not torch.equal(m[0, 0, r], ref_m[0, 0, r])
                        ]
                        result[f"isplit_{n}rows_topk_rows_differ"] = [
                            u for u in range(users) if not torch.equal(got[0][u], ref[0][u])
                        ]
                        result[f"isplit_{n}rows_ids_rows_differ"] = [
                            u for u in range(users) if not torch.equal(got[1][u], ref[1][u])
                        ]
                logger.info(f"irows times {n} rows: {result}")
                ttnn.deallocate(score)
        for s in scores:
            ttnn.deallocate(s)
    logger.info("V41_SKA_IROWS " + json.dumps(result))
    out = os.environ.get("V41_SKA_OUT")
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)
    assert all(not v for k, v in result.items() if k.endswith("_differ")), result
