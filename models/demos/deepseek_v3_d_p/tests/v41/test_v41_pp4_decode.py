# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The PP=4 decode step: a prompt prefilled through the pipeline, joined into every slot of every stage's pool, then
decoded token by token, teacher-forced on the text, through the four stages and three boundaries.

tests/v41/pp4_decode.py. Reports, per token: each stage's step
(the stage synchronized after it: serial and isolated), each boundary's handoff, and the interval a user sees
(the sum: 4 steps + 3 handoffs, serial); and ``book_top1``, the share of steps whose argmax is the text's next
token, the validate skill's full-depth decode check.

* ``V41_PP4_CUT`` (literal), ``V41_PP4_CHUNK`` (5120), ``V41_PP4_PROMPT`` (prompt tokens, odd, >= 128; 1023)
* ``V41_PP4_USERS_PER_RANK``  slots a mesh row of a stage: 4 is eight users a stage, 16 is 32 resident
* ``V41_PP4_STEPS``  decode steps (32); ``V41_PP4_DEC_TRACE`` 1: each stage's step captured after two eager steps
  and replayed (the in-buffers are refreshed between replays)
* ``V41_PP4_OUT``  JSON destination
* ``V41_PP4_TEXT_REPEAT``  1: a prompt longer than the text (A Tale of Two Cities, ~180K tokens) is the text
  repeated; the steps are still teacher-forced on its next tokens (a long-context timing and capacity run; its
  ``book_top1`` is then a copy-task share, not the memorized text's)
* ``V41_PP4_MAX_SEQ``  the context the stages' prefill states and decode pools are sized for (default: the prompt
  and the steps, rounded up to the chunk); a larger value allocates every slot's pool at that context while the
  prompt stays short (the capacity of a long-context pool, live; the step's timing is the short prompt's)
* ``V41_PP4_DEC_DUMP``  ``torch.save`` destination for every step's logits of one slot a mesh row (slots 0 and
  ``USERS``, fp32 on the host) and every slot's argmax, so two runs in two processes (a bf16 and a bfp8 pool) can
  be compared on the logits themselves
* ``V41_PP4_PROFILE_STAGE``  under the device profiler (``TT_METAL_DEVICE_PROFILER=1``): after the ``STEPS`` steps
  (which must include the capture, so at least three), ``V41_PP4_PROFILE_REPLAYS`` (3) more steps of that stage
  alone, its captured step replayed on the in-buffers the last step left (kernel durations do not depend on their
  values), each between Tracy signposts ``B pp4 profile stage <s> replay <r>`` / ``E ...``; the device profiler is
  read on every stage's mesh after the prefill, after the joins and after every stage step and handoff, so the
  device buffer never holds more than one of them (the optimize skill's "Profiling" rules)
* ``V41_PP4_CROSSING``  ``delta`` (default) or ``whole``: the pipeline's crossing form (tests/v41/pp4_pipeline)
* ``V41_PP4_CHECK_CROSSING``  1: every decode crossing (rows, keys, top-k, list) read back on both stages each step
  and compared chip by chip, bit for bit, as is every prefill carry; and after the last step, every crossing
  source's pool on the receiving stage against the sending stage's: each slot's compressed rows (and the index keys
  and, for the candidate source, its block pages), every chip, bit for bit (``pool_replica_check``)
"""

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
from models.demos.deepseek_v3_d_p.tests.v41.pp4_decode import StageDecoder
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import PP4Pipeline
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_trace import TRACE_REGION
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

CUT = os.environ.get("V41_PP4_CUT", "literal")
CHUNK = int(os.environ.get("V41_PP4_CHUNK", 5120))
PROMPT = int(os.environ.get("V41_PP4_PROMPT", 1023))
USERS = int(os.environ.get("V41_PP4_USERS_PER_RANK", 4))
STEPS = int(os.environ.get("V41_PP4_STEPS", 32))
TRACE = os.environ.get("V41_PP4_DEC_TRACE", "0") == "1"
OUT = os.environ.get("V41_PP4_OUT")
DUMP = os.environ.get("V41_PP4_DEC_DUMP")
TEXT_REPEAT = os.environ.get("V41_PP4_TEXT_REPEAT", "0") == "1"
TEXT_BASE = 150000  # tokens of the text taken as the repeated unit (it has ~180K)
PROFILE_STAGE = os.environ.get("V41_PP4_PROFILE_STAGE")
PROFILE_STAGE = int(PROFILE_STAGE) if PROFILE_STAGE not in (None, "") else None
PROFILE_REPLAYS = int(os.environ.get("V41_PP4_PROFILE_REPLAYS", 3))
PROFILED = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"
CHECK = os.environ.get("V41_PP4_CHECK_CROSSING", "0") == "1"


def _host_bits(t) -> list:
    """Every chip's local tensor of a device tensor on the host, as its bit pattern (pp4_pipeline._bits)."""
    from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import _bits

    return [_bits(ttnn.to_torch(d)) for d in ttnn.get_device_tensors(t)]


def pool_replica_check(decs, plan) -> list:
    """V41_PP4_CHECK_CROSSING, decode: for every boundary and every source it carries, the receiving stage's pool
    against the sending stage's, chip by chip and bit for bit: each slot's compressed rows ``[0, cap)`` (a
    BFP8_ROWS pool's 16 tensor rows a logical row, compared as decoded values), the index keys and, for the
    candidate source, the block pages. The two pools' slot geometries differ (each slot's rings are its stage's own
    consumers'), so the rows are addressed per slot. The sender's pool holds what its source wrote (the join of its
    state and every step's rows); the receiver's what the crossings carried (the join of its replica and every
    step's carried rows)."""
    from models.demos.deepseek_v3_d_p.tt.v41.pool import is_bfp8_rows

    out = []
    for b, p in enumerate(plan):
        snd, rcv = decs[b].pool, decs[b + 1].pool
        for src in p["kv"]:
            cap = snd.slots[src].cap
            assert cap == rcv.slots[src].cap, (src, cap, rcv.slots[src].cap)
            per = 16 if is_bfp8_rows(snd.kv[src]) else 1
            rec = {"boundary": b, "source": src, "cap": cap, "users": snd.users, "bfp8_rows": per > 1}
            equal, chips, nonzero = True, 0, 0
            for ds, dr in zip(ttnn.get_device_tensors(snd.kv[src]), ttnn.get_device_tensors(rcv.kv[src]), strict=True):
                hs, hr = ttnn.to_torch(ds).float(), ttnn.to_torch(dr).float()
                for u in range(snd.users):
                    a = (u * snd.slots[src].rows + snd.comp_row(src)) * per
                    z = (u * rcv.slots[src].rows + rcv.comp_row(src)) * per
                    xs, xr = hs[0, 0, a : a + cap * per], hr[0, 0, z : z + cap * per]
                    equal &= bool(torch.equal(xs.view(torch.int32), xr.view(torch.int32)))
                    if chips == 0:
                        nonzero += int(xs.reshape(cap, -1).ne(0).any(-1).sum())
                chips += 1
                del hs, hr
            rec["kv"] = {"equal": equal, "chips": chips, "rows_nonzero_chip0": nonzero}
            if src in p["index_k"]:
                for name, ts, tr in (("index_k", snd.index_k[src], rcv.index_k[src]),) + (
                    (("index_k_blocks", snd.index_k_blocks[src], rcv.index_k_blocks[src]),)
                    if src in snd.index_k_blocks and src in rcv.index_k_blocks
                    else ()
                ):
                    if tuple(ts.shape) != tuple(tr.shape):
                        rec[name] = {"shapes": [list(ts.shape), list(tr.shape)], "equal": None}
                        continue
                    hs, hr = _host_bits(ts), _host_bits(tr)
                    rec[name] = {
                        "shape": list(ts.shape),
                        "equal": all(torch.equal(x, y) for x, y in zip(hs, hr, strict=True)),
                        "chips": len(hs),
                        "nonzero_chip0": int(hs[0].ne(0).sum()),
                    }
                    del hs, hr
            logger.info(f"pool replica check: {rec}")
            out.append(rec)
    return out


def _drain(meshes):
    """Read the device profiler of every stage's mesh (mid-run dump), so no phase accumulates in its buffer."""
    if PROFILED:
        for m in meshes:
            ttnn.ReadDeviceProfiler(m)


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 3 * 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_REGION), indirect=True)
def test_v41_pp4_decode(mesh_device, device_params):
    per_stage = [cut_layers(CUT, s) for s in range(STAGES)]
    ckpt = resolve_checkpoint()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT)
    need = PROMPT + STEPS + 1
    if TEXT_REPEAT and need > TEXT_BASE:
        base = orc.text_tokens(TEXT_BASE)[0]
        text = base.repeat(-(-need // TEXT_BASE))[:need]
    else:
        text = orc.text_tokens(need)[0]
    prompt = text[:PROMPT]
    top = ckpt.read(["embed.weight", "norm.weight", "head.weight"])
    max_seq = -(-(PROMPT + STEPS + 32) // CHUNK) * CHUNK
    max_seq = max(max_seq, -(-int(os.environ.get("V41_PP4_MAX_SEQ", 0)) // CHUNK) * CHUNK)
    meshes = carve_stages(mesh_device)
    root = weight_cache_dir(orc.real_spec(tuple(range(40)), max_seq, checkpoint=ckpt.root), meshes[0].shape)
    result = {
        "label": "PP4_DECODE_teacher_forced_serial" + ("_traced" if TRACE else "_eager"),
        "cut": CUT,
        "chunk": CHUNK,
        "prompt": PROMPT,
        "users_per_rank": USERS,
        "slots_per_stage": 2 * USERS,
        "steps": STEPS,
        "trace": TRACE,
        "max_seq": max_seq,
        "text_repeat": TEXT_REPEAT,
        "pool_kv_format": os.environ.get("TT_V41_POOL_KV_FORMAT", "") or "the states'",
    }

    def build(mesh, layers, embedding, head):
        return PP4Stage(
            mesh, layers, ckpt, top, root, tokenizer, max_seq=max_seq, chunk=CHUNK, embedding=embedding, head=head
        )

    pipe, decs = None, []
    try:
        pipe = PP4Pipeline(meshes, per_stage, build)
        result["crossing"] = pipe.crossing
        result["dram_after_pipeline_bytes"] = [dram_bytes(m) for m in meshes]
        plogits, _ = pipe.prefill(prompt, 1)
        _drain(meshes)
        states = pipe.last_states
        result["prefill_next_token"] = int(plogits[-1].argmax())
        decs = [
            StageDecoder(
                st,
                root,
                USERS,
                plan_in=pipe.plan[s - 1] if s else None,
                plan_out=pipe.plan[s] if s < STAGES - 1 else None,
                trace=TRACE,
            )
            for s, st in enumerate(pipe.stages)
        ]
        slots = list(range(decs[0].num_slots))
        t0 = time.time()
        for slot in slots:
            for dec, state in zip(decs, states, strict=True):
                dec.join(slot, prompt, state)
        for m in meshes:
            ttnn.synchronize_device(m)
        result["join_s"] = round(time.time() - t0, 2)
        _drain(meshes)
        result["dram_after_join_bytes"] = [dram_bytes(m) for m in meshes]
        steps, hits = [], 0
        dump_slots = sorted({0, USERS})
        dump = {"slots": dump_slots, "logits": [], "argmax": [], "targets": []}
        for t in range(STEPS):
            tokens = {slot: int(text[PROMPT + t]) for slot in slots}
            stage_s, hand_s, modes, recv = [], [], [], None
            for s, dec in enumerate(decs):
                if s:
                    for name, buf in dec.inb.items():
                        ttnn.copy(recv[name], buf)
                    dec.candidates_in = decs[s - 1].candidates_out
                ttnn.synchronize_device(meshes[s])
                t0 = time.perf_counter()
                out = dec.decode(tokens)
                ttnn.synchronize_device(meshes[s])
                stage_s.append(time.perf_counter() - t0)
                modes.append(dec.last["mode"])
                _drain([meshes[s]])
                if s < STAGES - 1:
                    t0 = time.perf_counter()
                    recv = pipe.carry_decode(s, dec.outb)
                    ttnn.synchronize_device(meshes[s + 1])
                    hand_s.append(time.perf_counter() - t0)
                    _drain([meshes[s], meshes[s + 1]])
            target = int(text[PROMPT + t + 1])
            argmax = {slot: int(out[slot].argmax()) for slot in slots}
            hit = sum(a == target for a in argmax.values()) / len(slots)
            hits += hit
            if DUMP:
                dump["logits"].append(torch.stack([out[s].float().reshape(-1) for s in dump_slots]))
                dump["argmax"].append([argmax[s] for s in slots])
                dump["targets"].append(target)
            rec = {
                "t": t,
                "modes": modes,
                "stage_s": [round(x, 4) for x in stage_s],
                "handoff_s": [round(x, 4) for x in hand_s],
                "interval_s": round(sum(stage_s) + sum(hand_s), 4),
                "top1_share": hit,
                "same_argmax_all_slots": len(set(argmax.values())) == 1,
            }
            steps.append(rec)
            logger.info(f"pp4 decode step {t}: {rec}")
        result["steps_record"] = steps
        if CHECK:
            t0 = time.time()
            result["pool_replica_checks"] = pool_replica_check(decs, pipe.plan)
            result["pool_replica_all_equal"] = all(
                v["equal"] is not False
                for rec in result["pool_replica_checks"]
                for v in rec.values()
                if isinstance(v, dict) and "equal" in v
            )
            result["pool_replica_check_s"] = round(time.time() - t0, 1)
        if PROFILE_STAGE is not None:
            from tracy import signpost

            s, dec = PROFILE_STAGE, decs[PROFILE_STAGE]
            assert (
                dec.captures.get("full") is not None
            ), "the profiled replays need the step's capture: V41_PP4_STEPS >= 3"
            tokens = {slot: int(text[PROMPT + STEPS - 1]) for slot in slots}
            prof = []
            for r in range(PROFILE_REPLAYS):
                ttnn.synchronize_device(meshes[s])
                signpost(f"B pp4 profile stage {s} replay {r}")
                t0 = time.perf_counter()
                dec.decode(tokens)
                ttnn.synchronize_device(meshes[s])
                prof.append({"replay": r, "mode": dec.last["mode"], "stage_s": round(time.perf_counter() - t0, 4)})
                signpost(f"E pp4 profile stage {s} replay {r}")
                _drain([meshes[s]])
            result["profile"] = {"stage": s, "replays": prof}
            logger.info(f"pp4 decode profile: {result['profile']}")
        if DUMP:
            os.makedirs(os.path.dirname(DUMP) or ".", exist_ok=True)
            torch.save(
                {
                    **dump,
                    "logits": torch.stack(dump["logits"]),
                    "prefill_logits": plogits,
                    "crossing": pipe.crossing,
                    "pool_kv_format": os.environ.get("TT_V41_POOL_KV_FORMAT", ""),
                },
                DUMP,
            )
            result["dump"] = DUMP
        result["book_top1"] = round(hits / STEPS, 4)
        steady = steps[4:] if len(steps) > 4 else steps
        med = lambda v: sorted(v)[len(v) // 2]
        result["median_stage_s"] = [med([r["stage_s"][s] for r in steady]) for s in range(STAGES)]
        result["median_handoff_s"] = [med([r["handoff_s"][b] for r in steady]) for b in range(STAGES - 1)]
        result["median_interval_s"] = med([r["interval_s"] for r in steady])
        result["pairs"] = [dict(b.bytes) for b in pipe.boundaries]
        result["candidate_list_live"] = [dec.cand_live for dec in decs]
        result["candidate_buffers"] = [sorted(n for n in ("cand",) if n in dec.inb or n in dec.outb) for dec in decs]
        if pipe.crossing_checks:
            result["crossing_checks_all_equal"] = all(
                v["equal"] for rec in pipe.crossing_checks for v in rec.values() if isinstance(v, dict)
            )
            result["crossing_checks"] = len(pipe.crossing_checks)
            result["crossing_checks_with_list"] = sum("cand" in rec for rec in pipe.crossing_checks)
            result["crossing_check_last"] = pipe.crossing_checks[-1]
        logger.info("V41_PP4_DECODE_RESULT " + json.dumps({k: v for k, v in result.items() if k != "steps_record"}))
        if OUT:
            save_json(OUT, result)
        assert result["book_top1"] >= 0.9, result["book_top1"]
        if CHECK:
            assert result["pool_replica_all_equal"], result["pool_replica_checks"]
    except BaseException:
        # said now: pytest prints the traceback only after the teardown, and a teardown behind a failed device op
        # can wait forever
        logger.exception("test_v41_pp4_decode failed")
        raise
    finally:
        for dec in decs:
            dec.release()
        if pipe is not None:
            pipe.close()
        if OUT and "steps_record" not in result:
            save_json(OUT, result)
        release_stages(mesh_device, meshes)
