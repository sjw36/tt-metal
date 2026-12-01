# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A pipeline stage's DRAM a chip, term by term, and what is left for the KV pool and the trace region.

Builds up to four
stages, one on each (2,4) child of the (4,8) parent opened with the trace region the traced tests use, and reads
the per-chip DRAM a stage occupies at each step: before anything, after its embedding / head / Engram modules,
after each layer's block, then the prefill state of one request and the decode pool of the stage's residents at a
list of contexts, each allocated and freed in turn. A pool that does not fit is a result, not a failure: the
allocation's error is recorded and the next one is tried.

* ``V41_PP4_CAP_STAGES``  ``cut:stage`` entries, comma separated, one a child mesh in order (at most four):
                          ``source-aligned:1,source-aligned:2,literal:2,literal:3``
* ``V41_PP4_CHUNK``       the prefill chunk the blocks are built for (5120, the declared chunk)
* ``V41_PP4_CAP_STATES``  contexts of the one-request prefill state (``PP4StageState``), comma separated
* ``V41_PP4_CAP_POOLS``   ``users_per_rank:context`` decode pools (``V41DecodePool``); 16 users a mesh row is the
                          declared 32 residents a stage at SP=2
* ``V41_PP4_OUT``         JSON destination

The routed-expert bytes a chip are read from the shared weight cache's own files (one ``tensorbin`` holds the
stage's eight shards of one local expert matrix, so a chip's share is the file over eight), with no device; the
rest of a layer's DRAM is the block's measured delta less that.
"""

import gc
import json
import os
import time

import pytest
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41 import oracle as orc
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41 import mapping_pp4_support as sup
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    STAGES,
    PP4Stage,
    PP4StageState,
    carve_stages,
    cut_layers,
    dram_bytes,
    release_stages,
    save_json,
)
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_trace import TRACE_REGION
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.v41.pool import V41DecodePool
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, MlaKvCacheGeometry

SPEC = os.environ.get("V41_PP4_CAP_STAGES", "source-aligned:1,source-aligned:2,literal:2,literal:3")
CHUNK = int(os.environ.get("V41_PP4_CHUNK", 5120))
STATES = [int(x) for x in os.environ.get("V41_PP4_CAP_STATES", "10240,1054720").split(",") if x.strip()]
POOLS = [
    tuple(int(v) for v in x.split(":"))
    for x in os.environ.get(
        "V41_PP4_CAP_POOLS", "16:10240,16:131072,16:262144,16:393216,16:524288,16:1054720,8:1054720,4:1054720,1:1054720"
    ).split(",")
    if x.strip()
]
OUT = os.environ.get("V41_PP4_OUT")
SHARDS = 8  # chips of a (2,4) stage: one routed-expert tensorbin holds one shard a chip


def view_of(mesh) -> dict:
    """Every numeric field of the per-chip DRAM memory view (the API moves; record what it has)."""
    try:
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    except Exception as e:
        return {"error": str(e)}
    out = {}
    for k in dir(view):
        if k.startswith("_"):
            continue
        v = getattr(view, k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = int(v)
    return out


def routed_bytes_a_chip(root, layer: int) -> int:
    return sum(p.stat().st_size for p in root.glob(f"layer_{layer}.routed_expert.*.tensorbin")) // SHARDS


def pool_bytes(layers, users: int, ctx: int, fmt) -> dict:
    """V41DecodePool's per-chip bytes by its own construction rules (tt/v41/pool.py), with no device."""
    geo = MlaKvCacheGeometry(latent_dim=C.HEAD_DIM, rope_dim=0)
    width, elem = fmt.storage_width(geo), 2  # bf16 storage
    if fmt == MlaKvCacheFormat.BFP8_ROWS:  # 16 rows of 32 bfp8 elements a row: 1,088-byte tiles of two rows
        width, elem = 512, 544 / 512
    sources = sorted({C.kv_source(l) for l in layers if C.compress_ratio(l)})
    out = {}
    for src in sources:
        ratio = C.compress_ratio(src)
        consumers = [l for l in layers if C.compress_ratio(l) and C.kv_source(l) == src]
        cap = ctx // ratio
        kv = int(users * (128 * len(consumers) + cap) * width * elem)
        # TT_V41_POOL_INDEX_FORMAT=bfp8: 1,088-byte bfloat8_b tiles, 136 B a 128-dim key
        key_bytes = C.INDEX_HEAD_DIM * (136 / 128 if os.environ.get("TT_V41_POOL_INDEX_FORMAT") == "bfp8" else 2)
        keys = int(users * (cap + 32) * key_bytes)
        blocks = keys if src == C.CANDIDATE_SOURCE_LAYER else 0
        out[f"source{src}"] = {"kv": kv, "index_k": keys, "index_k_blocks": blocks, "consumers": len(consumers)}
    swa = [l for l in layers if C.compress_ratio(l) == 0]
    if swa:
        out["swa"] = {"kv": users * 128 * len(swa) * C.HEAD_DIM * 2}
    out["total"] = sum(sum(v for k, v in d.items() if k != "consumers") for d in out.values())
    return out


def free(obj) -> None:
    """Deallocate every device tensor an object holds (dicts, lists and tuples followed one level down)."""

    def tensors(v):
        if isinstance(v, ttnn.Tensor):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from tensors(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                yield from tensors(x)

    for v in list(vars(obj).values()):
        for t in tensors(v):
            try:
                ttnn.deallocate(t)
            except Exception:
                pass


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 3 * 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_REGION), indirect=True)
def test_v41_pp4_capacity(mesh_device, device_params):
    entries = [(e.split(":")[0], int(e.split(":")[1])) for e in SPEC.split(",") if e.strip()]
    assert 1 <= len(entries) <= STAGES, entries
    ckpt = resolve_checkpoint()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT)
    top = ckpt.read(["embed.weight", "norm.weight", "head.weight"])
    meshes = carve_stages(mesh_device)
    root = weight_cache_dir(orc.real_spec(tuple(range(C.NUM_LAYERS)), 10240, checkpoint=ckpt.root), meshes[0].shape)
    fmt = MlaKvCacheFormat(os.environ.get("TT_V41_KV_FORMAT", "bf16_rm"))
    # TT_V41_POOL_KV_FORMAT: the decode pools' row format, if not the states'
    pool_fmt = MlaKvCacheFormat(os.environ.get("TT_V41_POOL_KV_FORMAT") or fmt.value)
    result = {
        "label": "PP4_STAGE_CAPACITY",
        "trace_region_size": TRACE_REGION,
        "pool_index_format": os.environ.get("TT_V41_POOL_INDEX_FORMAT", "") or "bf16",
        "chunk": CHUNK,
        "weight_cache": str(root),
        "kv_format": str(fmt),
        "pool_kv_format": str(pool_fmt),
        "stages": [],
    }
    built = []
    original_block = sup.TtV41Block
    try:
        for i, (cut, stage) in enumerate(entries):
            mesh = meshes[i]
            layers = cut_layers(cut, stage)
            rec = {"cut": cut, "stage": stage, "layers": layers, "mesh": i, "view_empty": view_of(mesh)}
            rec["dram_empty"] = dram_bytes(mesh)
            blocks = []

            def recording_block(m, config, layer, *a, _mesh=mesh, _blocks=blocks, **k):
                ttnn.synchronize_device(_mesh)
                before = dram_bytes(_mesh)
                block = original_block(m, config, layer, *a, **k)
                ttnn.synchronize_device(_mesh)
                after = dram_bytes(_mesh)
                routed = routed_bytes_a_chip(root, layer)
                _blocks.append(
                    {"layer": layer, "before": before, "after": after, "delta": after - before, "routed": routed}
                )
                logger.info(f"capacity {cut}:{stage} L{layer}: block {after - before} B a chip, routed {routed}")
                return block

            sup.TtV41Block = recording_block
            t0 = time.time()
            st = PP4Stage(
                mesh,
                layers,
                ckpt,
                top,
                root,
                tokenizer,
                max_seq=max(STATES + [CHUNK]),
                chunk=CHUNK,
                embedding=stage == 0,
                head=stage == STAGES - 1,
            )
            sup.TtV41Block = original_block
            ttnn.synchronize_device(mesh)
            rec["build_s"] = round(time.time() - t0, 1)
            rec["blocks"] = blocks
            rec["dram_before_blocks"] = blocks[0]["before"] if blocks else None  # embedding, head, Engram, pre-mix
            rec["dram_after_build"] = dram_bytes(mesh)
            rec["view_after_build"] = view_of(mesh)
            rec["routed_total"] = sum(b["routed"] for b in blocks)
            rec["blocks_total"] = sum(b["delta"] for b in blocks)
            rec["non_routed_blocks_total"] = rec["blocks_total"] - rec["routed_total"]
            rec["after_blocks_to_end"] = rec["dram_after_build"] - blocks[-1]["after"]  # the stage's pre-mix
            states = []
            for ctx in STATES:
                base = dram_bytes(mesh)
                entry = {"context": ctx}
                try:
                    s = PP4StageState(mesh, C, ctx, CHUNK, layers, kv_format=fmt)
                    ttnn.synchronize_device(mesh)
                    entry["bytes"] = dram_bytes(mesh) - base
                    free(s)
                    del s
                except Exception as e:
                    entry["error"] = f"{type(e).__name__}: {str(e)[:400]}"
                gc.collect()
                ttnn.synchronize_device(mesh)
                entry["dram_after_free"] = dram_bytes(mesh)
                states.append(entry)
                logger.info(f"capacity {cut}:{stage} prefill state {entry}")
            rec["prefill_states"] = states
            pools = []
            for users, ctx in POOLS:
                base = dram_bytes(mesh)
                entry = {"users_per_rank": users, "residents": users * 2, "context": ctx}
                entry["analytic"] = pool_bytes(layers, users, ctx, pool_fmt)
                try:
                    p = V41DecodePool(mesh, C, ctx, layers, users, pool_fmt)
                    ttnn.synchronize_device(mesh)
                    entry["bytes"] = dram_bytes(mesh) - base
                    entry["fits"] = True
                    free(p)
                    del p
                except Exception as e:
                    entry["fits"] = False
                    entry["error"] = f"{type(e).__name__}: {str(e)[:400]}"
                gc.collect()
                ttnn.synchronize_device(mesh)
                entry["dram_after_free"] = dram_bytes(mesh)
                pools.append(entry)
                logger.info(
                    f"capacity {cut}:{stage} pool {users}x{ctx}: fits={entry['fits']} "
                    f"bytes={entry.get('bytes')} analytic={entry['analytic']['total']}"
                )
            rec["pools"] = pools
            rec["view_end"] = view_of(mesh)
            result["stages"].append(rec)
            built.append(st)
            if OUT:
                save_json(OUT, result)
        logger.info("V41_PP4_CAPACITY_RESULT " + json.dumps(result))
        if OUT:
            save_json(OUT, result)
    finally:
        sup.TtV41Block = original_block
        if OUT:
            save_json(OUT, result)
        release_stages(mesh_device, meshes)
