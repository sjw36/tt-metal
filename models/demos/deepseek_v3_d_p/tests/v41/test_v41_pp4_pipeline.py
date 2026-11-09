# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The PP=4 prefill pipeline, judged: bit for bit against the same schedule unsplit, and by next-token accuracy.

The
pipeline is tests/v41/pp4_pipeline.py: stages on their (2,4) child meshes, the boundary and the cut's crossings
carried by ttnn.D2DStreamService child to child.

* ``V41_PP4_PIPE_STAGES``  per-stage layer lists, ``|`` between stages and ranges allowed
                           (``8,9|10,11|20,21|28,30``); empty: the cut's four stages (``V41_PP4_CUT``)
* ``V41_PP4_CUT``          ``literal`` or ``source-aligned`` when no explicit stages are given
* ``V41_PP4_REFERENCE``    1: first run the same layers unsplit on stage 0's mesh, keep its logits and final
                           stream on the host, free it, then compare the pipeline to it bit for bit (a schedule
                           whose weights fit one stage's 8 chips: a rung of the ladder, not the full model)
* ``V41_PP4_SEQ`` / ``V41_PP4_CHUNK``  tokens of real text, prefill chunk (multiple of 256)
* ``V41_PP4_SCORED``       positions scored (logits to the host); >1 reports next-token accuracy on the text
* ``V41_PP4_TIMED``        1: synchronize per stage and per boundary and report their seconds (serial)
* ``V41_PP4_REPEATS``      pipeline prefills after the first (the first pays the JIT compile)
* ``V41_PP4_OUT``          JSON destination
* ``V41_PP4_DUMP``         ``torch.save`` destination for the scored logits and the final stream and pre-mix (fp32,
                           on the host), so two runs -- two cuts in two processes -- can be compared bit for bit
* ``V41_PP4_TEXT_REPEAT``  1: a sequence longer than the text (A Tale of Two Cities, ~180K tokens) is the text's
                           first 150,000 tokens repeated (a long-context run; the scored positions are then a
                           copy of earlier text, and the accuracy a copy-task share, not the memorized text's)
* ``V41_PP4_CHECK_CROSSING``  1: every carried selection (top-k and candidate list) read back on both stages and
                           compared chip by chip, bit for bit (pp4_pipeline); and after every carry of a crossing
                           source, the consuming stage's replica against the sender's state, every compressed row
                           written so far, chip by chip; the records are in the result
* ``V41_PP4_CROSSING``     ``delta`` (default) or ``whole``: the crossing form (pp4_pipeline's docstring)
* ``V41_PP4_SCHEDULE``     ``serial`` (default) or ``microbatch``: chunk ``k - s`` on stage ``s`` at tick ``k``, the
                           four stages computing at once (pp4_pipeline's docstring, "The schedule"); every tick's
                           record (each stage's issue, staging and synchronize times, the carries) is in the run's
                           ``ticks``

Expert routing and everything else run on the real stream here: unlike the stage harness, every stage after the
first is fed what the stage before it produced.
"""

import gc
import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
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
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import SCHEDULE, PP4Pipeline, stage_plan, stream_to_host
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

CUT = os.environ.get("V41_PP4_CUT", "literal")
SPEC = os.environ.get("V41_PP4_PIPE_STAGES", "").strip()
REFERENCE = os.environ.get("V41_PP4_REFERENCE", "0") == "1"
SEQ = int(os.environ.get("V41_PP4_SEQ", 2048))
CHUNK = int(os.environ.get("V41_PP4_CHUNK", 2048))
SCORED = int(os.environ.get("V41_PP4_SCORED", 1))
TIMED = os.environ.get("V41_PP4_TIMED", "0") == "1"
REPEATS = int(os.environ.get("V41_PP4_REPEATS", 1))
OUT = os.environ.get("V41_PP4_OUT")
DUMP = os.environ.get("V41_PP4_DUMP")
TEXT_REPEAT = os.environ.get("V41_PP4_TEXT_REPEAT", "0") == "1"
TEXT_BASE = 150000  # tokens of the text taken as the repeated unit (it has ~180K)


def parse_stages(spec: str) -> list[list[int]]:
    stages = []
    for part in spec.split("|"):
        layers: list[int] = []
        for item in part.split(","):
            item = item.strip()
            if "-" in item:
                a, b = item.split("-")
                layers += list(range(int(a), int(b) + 1))
            elif item:
                layers.append(int(item))
        stages.append(sorted(set(layers)))
    return stages


def accuracy(logits: torch.Tensor, tokens: torch.Tensor, scored: int) -> dict:
    seq = int(tokens.numel())
    logp = torch.log_softmax(logits.float(), dim=-1)[:-1]
    targets = tokens[seq - scored + 1 :]
    top5 = logp.topk(5, dim=-1).indices
    return {
        "top1_acc": round((top5[:, 0] == targets).float().mean().item(), 4),
        "top5_acc": round((top5 == targets[:, None]).any(-1).float().mean().item(), 4),
        "mean_logprob": round(logp.gather(1, targets[:, None]).mean().item(), 4),
    }


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 6 * 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_pp4_pipeline(mesh_device, device_params):
    per_stage = parse_stages(SPEC) if SPEC else [cut_layers(CUT, s) for s in range(STAGES)]
    assert 1 <= len(per_stage) <= STAGES and all(per_stage), per_stage
    flat = [l for st in per_stage for l in st]
    assert flat == sorted(set(flat)), f"stages must be in execution order without overlap: {per_stage}"
    ckpt = resolve_checkpoint()
    assert ckpt is not None, "V4.1 checkpoint shards not available"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT)
    if TEXT_REPEAT and SEQ > TEXT_BASE:
        base = orc.text_tokens(TEXT_BASE)[0]
        tokens = base.repeat(-(-SEQ // TEXT_BASE))[:SEQ]
    else:
        tokens = orc.text_tokens(SEQ)[0]
    top = ckpt.read(["embed.weight", "norm.weight", "head.weight"])
    max_seq = -(-SEQ // CHUNK) * CHUNK
    result = {
        "label": "PP4_PIPELINE_prefill_untraced",
        "schedule": SCHEDULE,
        "stages": per_stage,
        "cut": None if SPEC else CUT,
        "seq": SEQ,
        "chunk": CHUNK,
        "scored": SCORED,
        "timed": TIMED,
        "plan": stage_plan(per_stage),
        "transport": "ttnn.D2DStreamService child to child",
        "text_repeat": TEXT_REPEAT,
        "check_crossing": os.environ.get("V41_PP4_CHECK_CROSSING", "0") == "1",
    }
    meshes = carve_stages(mesh_device)
    root = weight_cache_dir(orc.real_spec(tuple(flat), SEQ, checkpoint=ckpt.root), meshes[0].shape)
    result["weight_cache"] = str(root)

    def build(mesh, layers, embedding, head):
        return PP4Stage(
            mesh, layers, ckpt, top, root, tokenizer, max_seq=max_seq, chunk=CHUNK, embedding=embedding, head=head
        )

    pipe = None
    try:
        reference = None
        if REFERENCE:
            t0 = time.time()
            unsplit = PP4Pipeline([meshes[0]], [flat], build)
            logger.info(f"reference: {flat} unsplit on stage 0's mesh, built in {time.time() - t0:.1f} s")
            logits, final = unsplit.prefill(tokens, SCORED)
            reference = {
                "logits": logits,
                "x": stream_to_host(final["x"], meshes[0]),
                "pre": stream_to_host(final["pre"], meshes[0]),
            }
            unsplit.close()
            del unsplit, final
            gc.collect()
            ttnn.synchronize_device(meshes[0])
            result["reference_dram_after_free"] = dram_bytes(meshes[0])
        t0 = time.time()
        pipe = PP4Pipeline(meshes[: len(per_stage)], per_stage, build)
        result["crossing"] = pipe.crossing
        result["build_s"] = round(time.time() - t0, 1)
        result["dram_after_build_bytes"] = [dram_bytes(m) for m in meshes[: len(per_stage)]]
        runs = []
        for rep in range(REPEATS + 1):
            pipe.stage_s = [[] for _ in per_stage]
            pipe.boundary_s = [[] for _ in per_stage[1:]]
            pipe.tick_records = []
            t0 = time.time()
            logits, final = pipe.prefill(tokens, SCORED, timed=TIMED)
            wall = time.time() - t0
            rec = {"rep": rep, "wall_s": round(wall, 4)}
            if TIMED:
                rec["stage_s"] = [[round(t, 4) for t in ts] for ts in pipe.stage_s]
                rec["boundary_s"] = [[round(t, 4) for t in ts] for ts in pipe.boundary_s]
            if SCHEDULE == "microbatch":
                rec["ticks"] = pipe.tick_records
            runs.append(rec)
            logger.info(f"pipeline rep {rep}: {({k: v for k, v in rec.items() if k != 'ticks'})}")
        result["runs"] = runs
        result["boundary_pairs"] = [dict(b.bytes) for b in pipe.boundaries]
        result["selection_columns"] = [{k: list(v) for k, v in c.items()} for c in pipe.sel_cols]
        if pipe.crossing_checks:
            result["crossing_checks"] = pipe.crossing_checks
            result["crossing_checks_all_equal"] = all(
                v["equal"] for rec in pipe.crossing_checks for v in rec.values() if isinstance(v, dict)
            )
            result["crossing_checks_with_list"] = sum("cand" in rec for rec in pipe.crossing_checks)
            result["crossing_checks_replica"] = sum(rec["phase"] == "prefill-replica" for rec in pipe.crossing_checks)
        result["dram_after_prefill_bytes"] = [dram_bytes(m) for m in meshes[: len(per_stage)]]
        last = meshes[len(per_stage) - 1]
        x, pre = stream_to_host(final["x"], last), stream_to_host(final["pre"], last)
        result["finite"] = bool(torch.isfinite(logits).all())
        if SCORED > 1:
            result.update(accuracy(logits, tokens, SCORED))
        result["argmax_last"] = int(logits[-1].argmax())
        if DUMP:
            os.makedirs(os.path.dirname(DUMP) or ".", exist_ok=True)
            torch.save({"logits": logits, "x": x, "pre": pre, "stages": per_stage, "seq": SEQ, "chunk": CHUNK}, DUMP)
            result["dump"] = DUMP
        if reference is not None:
            result["vs_unsplit"] = {
                "logits_bit_identical": bool(torch.equal(logits, reference["logits"])),
                "x_bit_identical": bool(torch.equal(x, reference["x"])),
                "pre_bit_identical": bool(torch.equal(pre, reference["pre"])),
                "logits_max_abs_diff": float((logits - reference["logits"]).abs().max()),
                "x_max_abs_diff": float((x - reference["x"]).abs().max()),
                "reference_argmax_last": int(reference["logits"][-1].argmax()),
            }
            if SCORED > 1:
                result["vs_unsplit"]["reference_accuracy"] = accuracy(reference["logits"], tokens, SCORED)
        logger.info("V41_PP4_PIPELINE_RESULT " + json.dumps(result))
        if OUT:
            save_json(OUT, result)
        if reference is not None:
            assert result["vs_unsplit"]["x_bit_identical"], result["vs_unsplit"]
            assert result["vs_unsplit"]["logits_bit_identical"], result["vs_unsplit"]
    finally:
        if pipe is not None:
            pipe.close()
        if OUT and "runs" not in result:
            save_json(OUT, result)
        release_stages(mesh_device, meshes)
