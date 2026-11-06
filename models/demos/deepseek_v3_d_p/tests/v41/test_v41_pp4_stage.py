# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One PP=4 stage's prefill chunk, timed and sized on its own (2,4) child mesh.

The measurement the layer cut is decided on. The mapping's rule ("How the
two cuts are compared") weighs the cut on the slowest stage's chunk time and on
whether a stage fits in 32 GB; this test produces both, for one stage of one
cut per invocation, so the same harness measures both arms with everything but
the stage's layer range held fixed.

Selected by environment, because the mesh id and the pytest parameters belong
to the mesh and not to the cut:

* ``V41_PP4_CUT``    ``literal`` (10/10/10/10, declared) or ``source-aligned``
                     (8/12/12/8); see mapping_pp4_support.CUTS
* ``V41_PP4_STAGE``  0 to 3
* ``V41_PP4_SEQ``    tokens of real text to prefill (default 10,240, one chunk)
* ``V41_PP4_CHUNK``  prefill chunk (default 10,240, the inherited geometry; must
                     be a multiple of 32*sp*tp = 256 on a (2,4) stage)
* ``V41_PP4_REPEATS`` chunk repeats after the first (default 3; the first pays
                     the kernel JIT compile and is reported separately)
* ``V41_PP4_OUT``    JSON destination

Read the module docstring of mapping_pp4_support before using a number from
here: it is a timing and capacity harness, the stage is fed content the
preceding stage did not produce, expert routing is the one timing term that
content can move, and nothing here establishes correctness.

Cost warning. The routed-expert conversion is keyed by mesh shape, so a (2,4)
stage converts its own copy of every layer it holds: 1 to 2 minutes and ~14.4 GB
a layer cold, which is 10 to 20 minutes and ~145 GB for a
ten-layer stage, written under TT_V41_WEIGHT_CACHE. The two cuts share the
cache, since both are (2,4) and the layers are the same 40; the union converts
once. A mesh1x8 cache written for the earlier (1,8) stage is not reusable here
and nothing reads it. Preserve a progressing run.
"""

import json
import os
import time

import pytest
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41 import oracle as orc
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    STAGE_SHAPE,
    PP4Stage,
    carve_stages,
    cut_layers,
    dram_bytes,
    external_sources,
    head_probe,
    release_stages,
    run_stage_chunk,
    save_json,
    stage_chunks,
)
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

CUT = os.environ.get("V41_PP4_CUT", "literal")
# A diagnostic override of the stage's layer list, for shaking the harness out
# before it commits to a real stage. A ten-layer stage converts its routed
# experts for a new (2,4) cache key first, 1 to 2 minutes and ~14.4 GB a layer
# cold, so the first run of a new harness uses one or two layers and a short
# chunk. A run that sets this is diagnostic and is NOT a cut measurement: say so
# in the action, and never compare the cuts on an overridden layer list.
LAYERS_OVERRIDE = os.environ.get("V41_PP4_LAYERS", "")
STAGE = int(os.environ.get("V41_PP4_STAGE", 0))
# Build the head on this stage and project a row through it. Off by default: in
# the served mapping only the last stage has a head, and the stage timing must
# not carry one. On, it answers whether the inherited ttnn.narrow failure --
# which is a tp=8 property -- exists at
# this mapping's tp=4, which no inherited test can ask because every
# fabric2d-mesh-4x8 id runs the parent at tp=8.
HEAD = os.environ.get("V41_PP4_HEAD", "") not in ("", "0", "no")
# Which rows to project. The alignment depends on the tile index k =
# (row % rows_per_chip) // 32, and tp=8 fails only for ODD k, so a probe that
# projects only even-k rows proves nothing. Default: the chunk's last valid row.
HEAD_ROWS = [int(r) for r in os.environ.get("V41_PP4_HEAD_ROWS", "").split(",") if r.strip()]
SEQ = int(os.environ.get("V41_PP4_SEQ", 10240))
CHUNK = int(os.environ.get("V41_PP4_CHUNK", 10240))
REPEATS = int(os.environ.get("V41_PP4_REPEATS", 3))
OUT = os.environ.get("V41_PP4_OUT")


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 6 * 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_pp4_stage(mesh_device, device_params):
    """Build one stage of one cut on its child mesh and time a chunk through its layers."""
    layers = cut_layers(CUT, STAGE)
    if LAYERS_OVERRIDE:
        layers = sorted(
            {
                int(x)
                for part in LAYERS_OVERRIDE.split(",")
                if part.strip()
                for x in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])
            }
        )
        assert layers and all(0 <= n < C.NUM_LAYERS for n in layers), layers
        logger.warning(
            f"V41_PP4_LAYERS overrides cut {CUT} stage {STAGE}: running layers {layers}. "
            "This is a DIAGNOSTIC run and not a measurement of the cut."
        )
    ckpt = resolve_checkpoint()
    if ckpt is None:
        pytest.skip("V4.1 checkpoint shards not downloaded")
    from transformers import AutoTokenizer

    assert ttnn.get_fabric_config() == ttnn.FabricConfig.FABRIC_2D
    assert per_axis_topology() == (ttnn.Topology.Linear, ttnn.Topology.Linear), (
        f"this mapping requires Linear on both axes; the active fabric reports {per_axis_topology()}. "
        "PREFILL_TORUS_XY_CERTIFIED or the TorusXY descriptor is still in the environment."
    )

    result = {
        "label": "PP4_ONE_STAGE_untraced_isolated_timing_and_capacity_not_numerics",
        "layers_overridden": bool(LAYERS_OVERRIDE),
        "cut": CUT,
        "stage": STAGE,
        "layers": layers,
        "n_layers": len(layers),
        "seq": SEQ,
        "chunk": CHUNK,
        "parent_shape": list(mesh_device.shape),
        "fabric": str(device_params.get("fabric_config")),
        "per_axis_topology": [str(t) for t in per_axis_topology()],
        "embedding_built_on_every_stage": True,
        "engram_layer_ids_in_this_stage": sorted(set(layers) & set(C.ENGRAM_LAYER_IDS)),
        # Read from the implementation, not from the architecture table: which KV and
        # index source each of this stage's layers needs, and whether it is in the stage.
        # kv_source/index_source raise for a layer that does not attend over
        # compressed KV (L0-1 are SWA), so both are guarded by compress_ratio, as
        # the PP2 prototype's check_schedule guards them.
        "sources": {
            str(layer): {
                "compress_ratio": C.compress_ratio(layer),
                "kv_source": C.kv_source(layer) if C.compress_ratio(layer) else None,
                "kv_source_in_stage": (C.kv_source(layer) in layers) if C.compress_ratio(layer) else None,
                "index_source": C.index_source(layer) if C.compress_ratio(layer) else None,
                "index_source_in_stage": (C.index_source(layer) in layers) if C.compress_ratio(layer) else None,
                "needs_candidate_source": layer > C.CANDIDATE_SOURCE_LAYER,
                "candidate_source_in_stage": C.CANDIDATE_SOURCE_LAYER in layers,
            }
            for layer in layers
        },
    }

    stages = carve_stages(mesh_device)
    mesh = stages[STAGE]
    result["head_built"] = HEAD
    result["stage_device_ids"] = list(mesh.get_device_ids())
    result["stage_shape"] = list(mesh.shape)
    # A stage is SP=2 / TP=4: the point of measuring here rather than on the parent,
    # where the same layers would run at SP=4 / TP=8
    # (the parent's layout).
    assert tuple(mesh.shape) == STAGE_SHAPE, f"stage is {tuple(mesh.shape)}, declared {STAGE_SHAPE}"
    sp, tp = STAGE_SHAPE
    result["stage_sp_tp"] = [sp, tp]
    assert CHUNK % (32 * sp * tp) == 0, f"chunk {CHUNK} is not a multiple of 32*sp*tp = {32 * sp * tp} on a stage"

    try:
        spec = orc.real_spec(tuple(layers), SEQ, checkpoint=ckpt.root)  # weight-cache identity only
        root = weight_cache_dir(spec, mesh.shape)
        result["weight_cache"] = str(root)
        tokens = orc.text_tokens(SEQ)[0]
        tokenizer = AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT)
        top = ckpt.read(["embed.weight", "norm.weight", "head.weight"])

        result["dram_before_build_bytes"] = dram_bytes(mesh)
        t0 = time.time()
        stage = PP4Stage(
            mesh,
            layers,
            ckpt,
            top,
            root,
            tokenizer,
            max_seq=-(-SEQ // CHUNK) * CHUNK,
            chunk=CHUNK,
            embedding=True,  # on every stage, for a correctly laid out input
            head=HEAD,  # off for a timing run: only the last stage has one in the served
            # mapping, and a stage's cadence must not carry it. On, this is the
            # head probe and the chunk
            # times from the same run are not a cut measurement.
        )
        result["build_s"] = round(time.time() - t0, 1)
        result["dram_after_build_bytes"] = dram_bytes(mesh)
        result["engram_layers_built"] = sorted(stage.engram)
        # the cut's crossings as this harness stands them in (mapping_pp4_support.PP4StageState): the external
        # sources' tensors allocated (zeros) and counted in the DRAM figures, the carried top-k synthetic
        result["crossings"] = {
            "external_kv_sources": external_sources(layers),
            "external_topk_from": stage.external_topk,
            "content": "synthetic (zeros / rows 0..k-1): timing and capacity only",
        }
        logger.info(
            f"pp4 stage {STAGE} of cut {CUT}: built layers {layers} in {result['build_s']} s; "
            f"DRAM a chip {result['dram_after_build_bytes']}"
        )

        chunk_times: list[float] = []
        staging_times: list[float] = []
        for host, ids, engram, staging_s in stage_chunks(stage, tokens):
            state = stage.new_state()
            first = None
            for rep in range(REPEATS + 1):
                last_rep = rep == REPEATS
                elapsed, final = run_stage_chunk(stage, host, ids, engram, state, keep_output=HEAD and last_rep)
                if final is not None:
                    rows = HEAD_ROWS or [host.length - 1]
                    stream, pre = final
                    result.setdefault("head", []).extend(head_probe(stage, stream, pre, rows))
                    result["head_rows_requested"] = rows
                if rep == 0:
                    first = elapsed  # pays the kernel JIT compile for new shapes
                else:
                    chunk_times.append(elapsed)
                logger.info(
                    f"pp4 stage {STAGE} cut {CUT}: chunk at {host.start} "
                    f"({host.length} valid rows) rep {rep}: {elapsed:.4f} s"
                    + (" (first: includes JIT compile)" if rep == 0 else "")
                )
                state = stage.new_state()  # a fresh state per repeat: no carried pool growth
            staging_times.append(staging_s)
            result.setdefault("chunks", []).append(
                {"start": host.start, "valid_tokens": host.length, "first_s": round(first, 4)}
            )
            del state

        result["dram_after_prefill_bytes"] = dram_bytes(mesh)
        result["host_staging_s"] = [round(s, 4) for s in staging_times]
        result["chunk_s"] = [round(t, 4) for t in chunk_times]
        if chunk_times:
            ordered = sorted(chunk_times)
            result["chunk_min_s"] = round(ordered[0], 4)
            result["chunk_median_s"] = round(ordered[len(ordered) // 2], 4)
            result["per_layer_median_s"] = round(ordered[len(ordered) // 2] / len(layers), 5)
        logger.info("V41_PP4_STAGE_RESULT " + json.dumps(result))
    finally:
        release_stages(mesh_device, stages)

    if OUT:
        save_json(OUT, result)
