# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The PP=4 prefill pipeline traced: each stage's chunk time replayed, and the four stages overlapped.

The driver is
tests/v41/pp4_traced.TracedPipeline over tests/v41/pp4_pipeline.PP4Pipeline. In one process, on one pipeline of
one cut: two eager prefills (the compile, then the reference), one capture of every stage's every chunk, serial
replays timed per stage and per boundary, and a stream of requests overlapped across the stages. Every traced
prefill's logits must equal the eager reference bit for bit.

* ``V41_PP4_CUT``        ``literal`` or ``source-aligned``
* ``V41_PP4_SEQ`` / ``V41_PP4_CHUNK``  tokens of real text (one traced length), prefill chunk
* ``V41_PP4_SCORED``     positions scored (the last ones; 1 is a request's first token)
* ``V41_PP4_REPEATS``    serial traced replays, timed
* ``V41_PP4_REQUESTS``   requests in the overlapped stream (each a prompt of the traced length)
* ``V41_PP4_OUT``        JSON destination

Run it with ``TT_V41_PREFILL_PREFETCH=0`` (no host-input thread beside the captures).
"""

import json
import os
import time

import pytest
import torch
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.deepseek_v41 import oracle as orc
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    STAGES,
    PP4Stage,
    carve_stages,
    cut_layers,
    dram_bytes,
    release_stages,
    save_json,
)
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import PP4Pipeline, stage_plan
from models.demos.deepseek_v3_d_p.tests.v41.pp4_traced import TracedPipeline
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_trace import TRACE_REGION
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

CUT = os.environ.get("V41_PP4_CUT", "source-aligned")
SEQ = int(os.environ.get("V41_PP4_SEQ", 10240))
CHUNK = int(os.environ.get("V41_PP4_CHUNK", 5120))
SCORED = int(os.environ.get("V41_PP4_SCORED", 1))
REPEATS = int(os.environ.get("V41_PP4_REPEATS", 3))
REQUESTS = int(os.environ.get("V41_PP4_REQUESTS", 6))
OUT = os.environ.get("V41_PP4_OUT")


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 3 * 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_REGION), indirect=True)
def test_v41_pp4_traced(mesh_device, device_params):
    per_stage = [cut_layers(CUT, s) for s in range(STAGES)]
    ckpt = resolve_checkpoint()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT)
    tokens = orc.text_tokens(SEQ)[0]
    top = ckpt.read(["embed.weight", "norm.weight", "head.weight"])
    max_seq = -(-SEQ // CHUNK) * CHUNK
    meshes = carve_stages(mesh_device)
    root = weight_cache_dir(orc.real_spec(tuple(range(40)), SEQ, checkpoint=ckpt.root), meshes[0].shape)
    result = {
        "label": "PP4_PIPELINE_prefill_traced",
        "cut": CUT,
        "stages": per_stage,
        "seq": SEQ,
        "chunk": CHUNK,
        "scored": SCORED,
        "trace_region_size": TRACE_REGION,
        "plan": stage_plan(per_stage),
        "transport": "ttnn.D2DStreamService child to child, leased",
    }

    def build(mesh, layers, embedding, head):
        return PP4Stage(
            mesh, layers, ckpt, top, root, tokenizer, max_seq=max_seq, chunk=CHUNK, embedding=embedding, head=head
        )

    pipe, traced = None, None
    try:
        t0 = time.time()
        pipe = PP4Pipeline(meshes, per_stage, build)
        traced = TracedPipeline(pipe, tokens, SCORED)
        result["build_s"] = round(time.time() - t0, 1)
        result["dram_after_build_bytes"] = [dram_bytes(m) for m in meshes]
        # eager: the compile, then the reference (timed, serial)
        t0 = time.time()
        first = traced.run("eager")
        result["eager_compile_s"] = round(time.time() - t0, 2)
        traced.stage_s = [[] for _ in per_stage]
        traced.boundary_s = [[] for _ in per_stage[1:]]
        t0 = time.time()
        ref = traced.run("eager", timed=True)
        result["eager"] = {
            "wall_s": round(time.time() - t0, 4),
            "stage_s": [[round(x, 4) for x in v] for v in traced.stage_s],
            "boundary_s": [[round(x, 4) for x in v] for v in traced.boundary_s],
            "repeat_bit_identical": bool(torch.equal(first, ref)),
        }
        result["argmax_last"] = int(ref[-1].argmax())
        logger.info(f"traced pipeline: eager {result['eager']}")
        t0 = time.time()
        traced.capture()
        result["capture_s"] = round(time.time() - t0, 2)
        result["segments"] = [[c.num_segments for c in per] for per in traced.controllers]
        result["dram_after_capture_bytes"] = [dram_bytes(m) for m in meshes]
        # serial replays: the traced stage time and the boundaries
        reps = []
        for rep in range(REPEATS):
            traced.stage_s = [[] for _ in per_stage]
            traced.boundary_s = [[] for _ in per_stage[1:]]
            t0 = time.time()
            logits = traced.run("replay", timed=True)
            rec = {
                "rep": rep,
                "wall_s": round(time.time() - t0, 4),
                "stage_s": [[round(x, 4) for x in v] for v in traced.stage_s],
                "boundary_s": [[round(x, 4) for x in v] for v in traced.boundary_s],
                "bit_identical_to_eager": bool(torch.equal(logits, ref)),
            }
            reps.append(rec)
            logger.info(f"traced pipeline: serial replay {rec}")
        result["serial_replays"] = reps
        steady = reps[1:] if len(reps) > 1 else reps
        result["traced_stage_median_s"] = [med([t for r in steady for t in r["stage_s"][s]]) for s in range(STAGES)]
        result["traced_boundary_median_s"] = [
            med([t for r in steady for t in r["boundary_s"][b]]) for b in range(STAGES - 1)
        ]
        # overlapped: a stream of requests, every stage busy in steady state
        ov = traced.overlapped(REQUESTS)
        chunks = traced.chunks
        full = [w for w in range(ov["waves"]) if STAGES - 1 <= w <= ov["items"] - 1]
        result["overlapped"] = {
            "requests": REQUESTS,
            "chunks_a_request": chunks,
            "waves": ov["waves"],
            "wave_s": [round(x, 4) for x in ov["wave_s"]],
            "full_waves": full,
            "steady_wave_median_s": round(med([ov["wave_s"][w] for w in full]), 4) if full else None,
            "total_s": round(ov["total_s"], 4),
            "tokens_per_s": round(REQUESTS * SEQ / ov["total_s"], 1),
            "bit_identical_to_eager": [bool(torch.equal(l, ref)) for l in ov["logits"]],
        }
        logger.info(f"traced pipeline: overlapped {result['overlapped']}")
        logger.info("V41_PP4_TRACED_RESULT " + json.dumps(result))
        if OUT:
            save_json(OUT, result)
        assert all(r["bit_identical_to_eager"] for r in reps), [r["bit_identical_to_eager"] for r in reps]
        assert all(result["overlapped"]["bit_identical_to_eager"]), result["overlapped"]["bit_identical_to_eager"]
    except BaseException:
        logger.exception("test_v41_pp4_traced failed")  # said now: a teardown behind a failed op can hang
        raise
    finally:
        if traced is not None:
            traced.release()
        if pipe is not None:
            pipe.close()
        if OUT and "serial_replays" not in result:
            save_json(OUT, result)
        release_stages(mesh_device, meshes)
