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
* ``V41_PP4_SEL_DUMP``  ``torch.save`` destination for every step's selections, read from the stages' exported
  buffers (``pp4_decode.StageDecoder.selections``): per index source the top-k rows of every
  slot, and the candidate source's published blocks, so two runs (a bf16 and a bfp8 index pool) can be compared on
  which rows and blocks were selected, layer by layer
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
* ``V41_PP4_SCHEDULE``  ``serial`` (default: the loop above, unchanged) or ``microbatch``
  (overlapped): the ``2 x USERS`` residents as ``V41_PP4_MICROBATCHES`` (4) microbatches,
  each a StageDecoder of ``USERS / MICROBATCHES`` slots a mesh row on every stage (the stage's decode MoEs shared).
  Steps 0 to 2 of every microbatch run serially, one microbatch after another (eager, eager, capture); from step 3
  the pipeline is filled: at tick ``k`` stage ``s`` runs microbatch ``(k - s) mod M`` at its step ``3 + (k - s) div M``;
  a tick issues every busy stage's replay without waiting (and stages the next tick's inputs of stages 1 to 3 while the
  devices run), synchronizes them all, reads stage 3's logits, stages stage 0's next inputs, and carries 2->3, 1->2,
  0->1 (each carry drains both of its stages: the D2D lease). Needs ``V41_PP4_DEC_TRACE=1``.
  User ``r * USERS + m * (USERS / M) + u`` (rank r, row u of microbatch m) is the serial driver's slot of that number,
  so the two schedules' dumps compare user by user.
* Both schedules record each stage's host and device split of every step (``inputs_s``, ``stage_s`` / ``issue_s``,
  ``read_s``: the decoder's own ``last``) and the step's or tick's wall time; ``V41_PP4_DEC_DUMP`` adds, for every
  user and step, a SHA-1 of its fp32 logits (``sha``), so bit-identity is judged for every user, not only the dumped
  ones
* ``V41_PP4_TRACE_REGION_MB``  the trace region a device (512, the default the test always had)
* ``V41_PP4_CARRY``  ``turn`` (default) or ``paired``: the microbatch tick's carries one after another (2->3, 1->2,
  0->1), or 2->3 and 0->1 (disjoint stages) started and finished together, then 1->2
  (pp4_pipeline.PP4Pipeline.carry_decode_together); ``fabric``: no host carry at all, each
  stage's step writes its crossings into the next stage's in-buffers over the fabric (pp4_decode.link_fabric,
  tt/v41/sk_carry.py); the result's ``fabric_carry`` holds every carry's status words, and the run fails on a
  timed-out wait
* ``V41_PP4_READ``  ``logits`` (default) or ``argmax``: what the last stage's step reads to the host
  (pp4_decode.StageDecoder._logits_to_host); either way the result holds every user's argmax at every step
  (``argmax``), so an argmax-read run is judged against a logits one; the dump needs ``logits``
* ``V41_PP4_PROMPTS``  ``same`` (default: the test as it always ran, one prompt prefilled once and joined into every
  slot, every slot fed the same token, so the residents are one user that many times and the decode MoE sees
  identical rows) or ``distinct``: user ``u`` (the serial driver's slot of that number, either schedule) gets the
  ``PROMPT`` tokens of the text from ``(u mod V41_PP4_DISTINCT) x V41_PP4_STRIDE`` (1,024), each distinct prompt
  prefilled serially into the same states and joined into its users' slots on every stage, and every user its own
  teacher-forced tokens and targets (``book_top1`` per user). ``V41_PP4_DISTINCT``: how many distinct prompts (default
  every resident; fewer repeats them over the slots, for the expert-selection-cardinality curve). The loader is
  ``test_v41_pp4_spec.py``'s (``V41_PP4_PROMPTS``), which found the identical users understate the
  distinct-user step
* ``V41_PP4_READ_AT``  ``finish`` (default) or ``launch``: when the microbatch tick issues stage 3's read
  (pp4_decode.READ_AT): after the stage is synchronized, as
  before, or with the step's launch (device argmax, non-blocking read, an event), awaited in ``finish``
* ``V41_PP4_PREP0``  ``after_read`` (default) or ``early``: when the microbatch tick stages stage 0's next inputs. Its
  next microbatch is the one stage 3 just finished, so served, its token is that step's sample and its inputs (the
  token and the Engram rows at L1, hashed on the host from it) follow the read, as before. The harness feeds every
  user its text's next token (teacher forcing), known a tick early, so ``early`` stages them with stages 1 to 3's
  while the devices run: the tick a device-side token and Engram lookup would give, not a servable order
* ``V41_PP4_TICK``  ``barrier`` (default) or ``queued``: how the microbatch tick carries. ``barrier``: every stage
  synchronized, then the carries in turn, each draining its receiver from the host, as before. ``queued``: the tick's
  carries are enqueued right behind its launches with no host drain (pp4_pipeline.Boundary.carry_start ``drain=False``:
  the D2D lease's grants and fences are command-queue kernels), no stage is synchronized, and the host waits only for
  stage 3's read; each stage's next step then waits, on its own queue, for its own carries only. The same ops on the
  same data; only when the host issues them changes (a stage's next inputs are staged after its carries instead of
  before; they are other buffers)
"""

import hashlib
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
from models.demos.deepseek_v3_d_p.tests.v41.pp4_decode import (
    FABRIC,
    LAUNCH,
    READ,
    READ_AT,
    StageDecoder,
    fabric_status,
    link_fabric,
)
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import PP4Pipeline
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_trace import TRACE_REGION
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

CUT = os.environ.get("V41_PP4_CUT", "literal")
CHUNK = int(os.environ.get("V41_PP4_CHUNK", 5120))
PROMPT = int(os.environ.get("V41_PP4_PROMPT", 1023))
# distinct prompt k is its text's last PROMPT - k * PROMPT_STEP tokens
# (the continuation, targets and book unchanged), so the rows sit at distinct positions; 0 (default): as before
PROMPT_STEP = int(os.environ.get("V41_PP4_PROMPT_STEP", 0))
assert PROMPT_STEP % 2 == 0 and PROMPT - 64 * PROMPT_STEP >= 128, f"V41_PP4_PROMPT_STEP={PROMPT_STEP}"
USERS = int(os.environ.get("V41_PP4_USERS_PER_RANK", 4))
STEPS = int(os.environ.get("V41_PP4_STEPS", 32))
TRACE = os.environ.get("V41_PP4_DEC_TRACE", "0") == "1"
OUT = os.environ.get("V41_PP4_OUT")
DUMP = os.environ.get("V41_PP4_DEC_DUMP")
SEL_DUMP = os.environ.get("V41_PP4_SEL_DUMP")
# The selection dump was not ported onto this test's restructured step
# loop: refused rather than silently ignored
assert not SEL_DUMP, "V41_PP4_SEL_DUMP is not ported onto this tree's PP4 decode test"
TEXT_REPEAT = os.environ.get("V41_PP4_TEXT_REPEAT", "0") == "1"
TEXT_BASE = 150000  # tokens of the text taken as the repeated unit (it has ~180K)
PROMPTS = os.environ.get("V41_PP4_PROMPTS", "same")
# 1 = free-running greedy decode (the microbatch schedule only): from step 1 every user is
# fed its own previous argmax instead of its text's next token, so two runs show where a stream diverges after a
# differing argmax; book_top1 is then the share of steps whose argmax is the text's token
FREE = os.environ.get("V41_PP4_FREE", "0") == "1"
assert PROMPTS in ("same", "distinct"), f"V41_PP4_PROMPTS must be same or distinct, not {PROMPTS!r}"
# V41_PP4_LIVE=<users> (comma-separated, the serial driver's numbering; the
# microbatch schedule only): only those users are fed a token at every step; every other slot is joined but idle (no
# token, as the served generator's idle slots: zero token and position, inactive), so a live row's logits can be
# compared with the same user's in a full batch. Unset: every user live, as before
LIVE = os.environ.get("V41_PP4_LIVE", "")
LIVE = sorted({int(x) for x in LIVE.split(",") if x.strip()}) if LIVE.strip() else None
STRIDE = int(os.environ.get("V41_PP4_STRIDE", 1024))
NDIST = (int(os.environ.get("V41_PP4_DISTINCT", 0)) or 2 * USERS) if PROMPTS == "distinct" else 1
assert 1 <= NDIST <= 2 * USERS, (NDIST, USERS)
PROFILE_STAGE = os.environ.get("V41_PP4_PROFILE_STAGE")
PROFILE_STAGE = int(PROFILE_STAGE) if PROFILE_STAGE not in (None, "") else None
PROFILE_REPLAYS = int(os.environ.get("V41_PP4_PROFILE_REPLAYS", 3))
PROFILED = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"
CHECK = os.environ.get("V41_PP4_CHECK_CROSSING", "0") == "1"
SCHEDULE = os.environ.get("V41_PP4_SCHEDULE", "serial")
assert SCHEDULE in ("serial", "microbatch"), f"V41_PP4_SCHEDULE must be serial or microbatch, not {SCHEDULE!r}"
MICRO = int(os.environ.get("V41_PP4_MICROBATCHES", 4))
WARM = 3  # a microbatch's steps before the overlap: two eager and the capture, one microbatch at a time
CARRY = os.environ.get("V41_PP4_CARRY", "turn")
assert CARRY in ("turn", "paired", "fabric"), f"V41_PP4_CARRY must be turn, paired or fabric, not {CARRY!r}"
PREP0 = os.environ.get("V41_PP4_PREP0", "after_read")
assert PREP0 in ("after_read", "early"), f"V41_PP4_PREP0 must be after_read or early, not {PREP0!r}"
TICK = os.environ.get("V41_PP4_TICK", "barrier")
# V41_SKA_STAGE_TIME=<n>: after the measured ticks, each stage's last
# prepared capture (microbatch 0's decoder) replayed alone <n> times, each replay synchronized: the stage's own device
# step without the pipeline or the host loop (result["stage_device_s"]: min and median a stage). Off when unset.
SKA_STAGE_TIME = int(os.environ.get("V41_SKA_STAGE_TIME", "0"))
# V41_SKM_SEL=<path> (the microbatch schedule, V41_SK_MOE with rmout):
# each stage step's MoE selections (every layer's row-major virtual indices, every chip), read after the eager steps
# and after every tick (every busy stage synchronized first, so the tick's timing is not a reading), torch.save'd
SKM_SEL = os.environ.get("V41_SKM_SEL", "")
assert TICK in ("barrier", "queued"), f"V41_PP4_TICK must be barrier or queued, not {TICK!r}"
assert not (TICK == "queued" and CARRY == "paired"), "V41_PP4_TICK=queued carries in turn on the devices"
TRACE_REGION_MB = int(os.environ.get("V41_PP4_TRACE_REGION_MB", TRACE_REGION // (1024 * 1024)))
_LAST_KEYS = ("mode", "inputs_s", "stage_s", "sync_s", "issue_s", "device_s", "read_s", "read_issue_s", "items")


def _off(u: int) -> int:
    """The text offset of user ``u``'s prompt (V41_PP4_PROMPTS); 0 for every user under ``same``."""
    return (u % NDIST) * STRIDE


def _sha(logits: torch.Tensor) -> str:
    """A user's fp32 logits as a short digest of their bytes: equal iff bit-identical (to a 64-bit collision)."""
    return hashlib.sha1(logits.float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _top(out) -> int:
    """A slot's next-token argmax: its logits' argmax, or the id itself under V41_PP4_READ=argmax."""
    return out if isinstance(out, int) else int(out.argmax())


def _last(dec) -> dict:
    return {k: dec.last[k] for k in _LAST_KEYS if k in dec.last}


def _med(v: list) -> float:
    return sorted(v)[len(v) // 2]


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
            # V41_POOL_DEAD=drop: a dropped tiled store is not compared
            if src in p["index_k"] and src in snd.index_k and src in rcv.index_k:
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
@pytest.mark.parametrize(
    "mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_REGION_MB * 1024 * 1024), indirect=True
)
def test_v41_pp4_decode(mesh_device, device_params):
    per_stage = [cut_layers(CUT, s) for s in range(STAGES)]
    ckpt = resolve_checkpoint()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT)
    need = PROMPT + STEPS + 1 + (NDIST - 1) * STRIDE
    if TEXT_REPEAT and need > TEXT_BASE:
        base = orc.text_tokens(TEXT_BASE)[0]
        text = base.repeat(-(-need // TEXT_BASE))[:need]
    else:
        text = orc.text_tokens(need)[0]
    prompt = text[:PROMPT]  # user 0's under V41_PP4_PROMPTS=distinct
    top = ckpt.read(["embed.weight", "norm.weight", "head.weight"])
    max_seq = -(-(PROMPT + STEPS + 32) // CHUNK) * CHUNK
    max_seq = max(max_seq, -(-int(os.environ.get("V41_PP4_MAX_SEQ", 0)) // CHUNK) * CHUNK)
    meshes = carve_stages(mesh_device)
    root = weight_cache_dir(orc.real_spec(tuple(range(40)), max_seq, checkpoint=ckpt.root), meshes[0].shape)
    result = {
        "label": f"PP4_DECODE_teacher_forced_{SCHEDULE}" + ("_traced" if TRACE else "_eager"),
        "schedule": SCHEDULE,
        "microbatches": MICRO if SCHEDULE == "microbatch" else 1,
        "trace_region_mb": TRACE_REGION_MB,
        "cut": CUT,
        "chunk": CHUNK,
        "prompt": PROMPT,
        "prompt_step": PROMPT_STEP,
        "users_per_rank": USERS,
        "slots_per_stage": 2 * USERS,
        "steps": STEPS,
        "trace": TRACE,
        "max_seq": max_seq,
        "text_repeat": TEXT_REPEAT,
        "pool_kv_format": os.environ.get("TT_V41_POOL_KV_FORMAT", "") or "the states'",
        "prompts": PROMPTS,
        "distinct_prompts": NDIST,
        "stride": STRIDE if NDIST > 1 else None,
        "pool_index_format": os.environ.get("TT_V41_POOL_INDEX_FORMAT", "") or "bf16",
    }

    def build(mesh, layers, embedding, head):
        return PP4Stage(
            mesh, layers, ckpt, top, root, tokenizer, max_seq=max_seq, chunk=CHUNK, embedding=embedding, head=head
        )

    def stage_decoders(users: int, moes: list | None) -> list:
        """One StageDecoder a stage, ``users`` slots a mesh row; ``moes`` one dict a stage to share decode MoEs."""
        return [
            StageDecoder(
                st,
                root,
                users,
                plan_in=pipe.plan[s - 1] if s else None,
                plan_out=pipe.plan[s] if s < STAGES - 1 else None,
                trace=TRACE,
                moes=None if moes is None else moes[s],
            )
            for s, st in enumerate(pipe.stages)
        ]

    pipe, decs, groups = None, [], []
    try:
        pipe = PP4Pipeline(meshes, per_stage, build)
        result["crossing"] = pipe.crossing
        result["dram_after_pipeline_bytes"] = [dram_bytes(m) for m in meshes]
        # the prompt's prefill is the serial one under either decode schedule, so both decode from the same states
        plogits, _ = pipe.prefill(prompt, 1, schedule="serial")
        _drain(meshes)
        states = pipe.last_states
        result["prefill_next_token"] = int(plogits[-1].argmax())
        if SCHEDULE == "microbatch":
            assert TRACE, "V41_PP4_SCHEDULE=microbatch replays every stage's capture: set V41_PP4_DEC_TRACE=1"
            assert USERS % MICRO == 0 and STEPS > WARM + 1, (USERS, MICRO, STEPS)
            assert PROFILE_STAGE is None, "the profiled replays are the serial schedule's"
            shared = [{} for _ in range(STAGES)]
            groups = [stage_decoders(USERS // MICRO, shared) for _ in range(MICRO)]  # groups[m][s]
            result["shared_moes_a_stage"] = [len(d) for d in shared]
        else:
            groups = [stage_decoders(USERS, None)]
        decs = [d for g in groups for d in g]
        # V41_PP4_CARRY=fabric: every group's carries as fabric writes, linked before any step
        carries = link_fabric(mesh_device, meshes, groups) if FABRIC else []
        result["carry"] = CARRY
        um = groups[0][0].users  # slots a mesh row of one microbatch (USERS when serial)

        def user(m: int, slot: int) -> int:
            """The serial driver's slot of microbatch m's ``slot``: rank r, row ``m * um + u`` of the rank."""
            r, u = divmod(slot, um)
            return r * USERS + m * um + u

        t0 = time.time()
        if NDIST > 1:
            # each distinct prompt prefilled into the same states (reset by the prefill) and joined into its users
            for k in range(NDIST):
                p_k = text[_off(k) + k * PROMPT_STEP : _off(k) + PROMPT]
                if k:
                    pipe.prefill(p_k, 1, states=states, schedule="serial")
                    _drain(meshes)
                for u in range(k, 2 * USERS, NDIST):
                    r, rem = divmod(u, USERS)
                    m, uu = divmod(rem, um)
                    for dec, state in zip(groups[m], states, strict=True):
                        dec.join(r * um + uu, p_k, state)
                for mesh in meshes:
                    ttnn.synchronize_device(mesh)
        else:
            for g in groups:
                for slot in range(g[0].num_slots):
                    for dec, state in zip(g, states, strict=True):
                        dec.join(slot, prompt, state)
        for m in meshes:
            ttnn.synchronize_device(m)
        result["join_s"] = round(time.time() - t0, 2)
        _drain(meshes)
        result["dram_after_join_bytes"] = [dram_bytes(m) for m in meshes]
        outs = {}  # (step, user) -> fp32 logits on the host; judged after the loop, off the timed path
        # V41_PP4_DEC_DUMP_SLOTS=all: every user's logits (the arms against
        # the book's tokens at every position)
        dump_slots = list(range(2 * USERS)) if os.environ.get("V41_PP4_DEC_DUMP_SLOTS") == "all" else sorted({0, USERS})
        if LIVE is not None:  # only the live users have logits
            assert SCHEDULE == "microbatch" and all(0 <= u < 2 * USERS for u in LIVE), (SCHEDULE, LIVE)
            dump_slots = [u for u in dump_slots if u in LIVE] or LIVE[:1]
            result["live"] = LIVE

        def serial_step(g: list, tokens: dict) -> tuple[dict, dict]:
            """One token for ``tokens`` through the stages of ``g``, serially, each stage and boundary synchronized:
            the loop this test always ran -> (the last stage's output, the step's record)."""
            stage_s, hand_s, modes, last, recv = [], [], [], [], None
            w0 = time.perf_counter()
            for s, dec in enumerate(g):
                if s:
                    for name, buf in dec.inb.items() if recv is not None else ():
                        ttnn.copy(recv[name], buf)
                    dec.candidates_in = g[s - 1].candidates_out
                ttnn.synchronize_device(meshes[s])
                t0 = time.perf_counter()
                out = dec.decode(tokens)
                ttnn.synchronize_device(meshes[s])
                stage_s.append(time.perf_counter() - t0)
                modes.append(dec.last["mode"])
                last.append(_last(dec))
                _drain([meshes[s]])
                if s < STAGES - 1:
                    t0 = time.perf_counter()
                    recv = None if FABRIC else pipe.carry_decode(s, dec.outb)
                    ttnn.synchronize_device(meshes[s + 1])
                    hand_s.append(time.perf_counter() - t0)
                    _drain([meshes[s], meshes[s + 1]])
            rec = {
                "modes": modes,
                "stage_s": [round(x, 4) for x in stage_s],
                "handoff_s": [round(x, 4) for x in hand_s],
                "interval_s": round(sum(stage_s) + sum(hand_s), 4),
                "wall_s": round(time.perf_counter() - w0, 4),
                "stage_last": last,
            }
            return out, rec

        steps, hits = [], 0
        if SCHEDULE == "serial":
            slots = list(range(groups[0][0].num_slots))
            for t in range(STEPS):
                tokens = {slot: int(text[_off(slot) + PROMPT + t]) for slot in slots}
                out, rec = serial_step(groups[0], tokens)
                argmax = {slot: _top(out[slot]) for slot in slots}
                hit = sum(argmax[slot] == int(text[_off(slot) + PROMPT + t + 1]) for slot in slots) / len(slots)
                hits += hit
                for slot in slots:
                    outs[(t, slot)] = out[slot]
                rec = {"t": t, **rec, "top1_share": hit, "same_argmax_all_slots": len(set(argmax.values())) == 1}
                steps.append(rec)
                logger.info(f"pp4 decode step {t}: {rec}")
            result["steps_record"] = steps
            steady = steps[4:] if len(steps) > 4 else steps
            result["median_stage_s"] = [_med([r["stage_s"][s] for r in steady]) for s in range(STAGES)]
            result["median_handoff_s"] = [_med([r["handoff_s"][b] for r in steady]) for b in range(STAGES - 1)]
            result["median_interval_s"] = _med([r["interval_s"] for r in steady])
            result["median_wall_s"] = _med([r["wall_s"] for r in steady])
            result["book_top1"] = round(hits / STEPS, 4)
        else:
            run_microbatches(groups, pipe, meshes, text, user, outs, result)
            if os.environ.get("V41_SK_TRACECHECK", "0") == "1":
                from models.demos.deepseek_v3_d_p.tt.v41 import sk_check

                result["sk_tracecheck"] = sk_check.report()

        sl = groups[0]
        if CHECK:
            t0 = time.time()
            result["pool_replica_checks"] = [rec for g in groups for rec in pool_replica_check(g, pipe.plan)]
            result["pool_replica_all_equal"] = all(
                v["equal"] is not False
                for rec in result["pool_replica_checks"]
                for v in rec.values()
                if isinstance(v, dict) and "equal" in v
            )
            result["pool_replica_check_s"] = round(time.time() - t0, 1)
        if PROFILE_STAGE is not None:
            from tracy import signpost

            s, dec = PROFILE_STAGE, sl[PROFILE_STAGE]
            assert (
                dec.captures.get("full") is not None
            ), "the profiled replays need the step's capture: V41_PP4_STEPS >= 3"
            tokens = {slot: int(text[_off(slot) + PROMPT + STEPS - 1]) for slot in range(dec.num_slots)}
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
        # every user's argmax at every step, under either read (so an argmax-read run compares to a logits one)
        result["read"] = READ
        result["read_at"] = READ_AT
        result["argmax"] = [
            [_top(outs[(t, u)]) if (t, u) in outs else -1 for u in range(2 * USERS)] for t in range(STEPS)
        ]  # -1: an idle user (V41_PP4_LIVE)
        if TRACE:
            result["trace_bytes"] = [
                [dec.captures["full"].controller.trace_bytes() if dec.captures.get("full") else None for dec in g]
                for g in groups
            ]
        if DUMP:
            assert READ == "logits", "V41_PP4_DEC_DUMP holds logits: V41_PP4_READ=logits"
            users = sorted({u for (_, u) in outs})
            assert users == (LIVE if LIVE is not None else list(range(2 * USERS))), users
            os.makedirs(os.path.dirname(DUMP) or ".", exist_ok=True)
            torch.save(
                {
                    "slots": dump_slots,
                    "logits": torch.stack(
                        [torch.stack([outs[(t, u)].float().reshape(-1) for u in dump_slots]) for t in range(STEPS)]
                    ),
                    "argmax": [[_top(outs[(t, u)]) for u in users] for t in range(STEPS)],
                    "targets": [int(text[PROMPT + t + 1]) for t in range(STEPS)],
                    "book": [[int(text[_off(u) + PROMPT + t + 1]) for u in users] for t in range(STEPS)],
                    "sha": [[_sha(outs[(t, u)]) for u in users] for t in range(STEPS)],
                    # every slot's two largest logits at every step (so a flipped argmax's margin can be read without
                    # every slot's full logits)
                    "top2": [
                        [outs[(t, u)].float().reshape(-1).topk(2).values.tolist() for u in users] for t in range(STEPS)
                    ],
                    "prefill_logits": plogits,
                    "crossing": pipe.crossing,
                    "schedule": SCHEDULE,
                    "pool_kv_format": os.environ.get("TT_V41_POOL_KV_FORMAT", ""),
                    "users": users,  # the users argmax / book / sha / top2 are listed for (the live ones)
                },
                DUMP,
            )
            result["dump"] = DUMP
        result["pairs"] = [dict(b.bytes) for b in pipe.boundaries]
        result["candidate_list_live"] = [dec.cand_live for dec in sl]
        result["candidate_buffers"] = [sorted(n for n in ("cand",) if n in dec.inb or n in dec.outb) for dec in sl]
        if pipe.crossing_checks:
            result["crossing_checks_all_equal"] = all(
                v["equal"] for rec in pipe.crossing_checks for v in rec.values() if isinstance(v, dict)
            )
            result["crossing_checks"] = len(pipe.crossing_checks)
            result["crossing_checks_with_list"] = sum("cand" in rec for rec in pipe.crossing_checks)
            result["crossing_check_last"] = pipe.crossing_checks[-1]
        if carries:
            result["fabric_carry"] = fabric_status(carries)
            logger.info(f"V41_PP4_CARRY=fabric status: {result['fabric_carry']}")
        logger.info(
            "V41_PP4_DECODE_RESULT "
            + json.dumps(
                {k: v for k, v in result.items() if k not in ("steps_record", "ticks_record", "warmup_record")}
            )
        )
        if OUT:
            save_json(OUT, result)
        assert FREE or result["book_top1"] >= 0.9, result["book_top1"]  # free-running streams leave the text
        assert not carries or result["fabric_carry"]["ok"], result["fabric_carry"]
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
        if OUT and "book_top1" not in result:
            save_json(OUT, result)
        release_stages(mesh_device, meshes)


def run_microbatches(groups: list, pipe, meshes: list, text, user, outs: dict, result: dict) -> None:
    """The four-microbatch schedule (the module docstring): ``groups[m][s]`` microbatch m's decoder on stage s.
    Fills ``outs`` and the result's records and medians."""
    um = groups[0][0].users

    # V41_PP4_LIVE: a group's live slots; every group keeps at least one
    live = {m: [s for s in range(2 * um) if LIVE is None or user(m, s) in LIVE] for m in range(len(groups))}
    assert all(live.values()), f"V41_PP4_LIVE {LIVE}: every microbatch needs a live user ({live})"

    def tokens_at(m: int, t: int) -> dict:
        if FREE and t > 0:  # free-running greedy: each user its own previous argmax (needs prep0=after_read)
            return {slot: _top(outs[(t - 1, user(m, slot))]) for slot in live[m]}
        return {slot: int(text[_off(user(m, slot)) + PROMPT + t]) for slot in live[m]}

    # steps 0 .. WARM-1 serially, one microbatch after another (eager, eager, the capture)
    warm = []
    sel_rec, sel_cap = [], {}  # V41_SKM_SEL
    for t in range(WARM):
        for m, g in enumerate(groups):
            stage_s, hand_s, modes, last, recv = [], [], [], [], None
            w0 = time.perf_counter()
            for s, dec in enumerate(g):
                if s:
                    for name, buf in dec.inb.items() if recv is not None else ():
                        ttnn.copy(recv[name], buf)
                    dec.candidates_in = g[s - 1].candidates_out
                ttnn.synchronize_device(meshes[s])
                t0 = time.perf_counter()
                out = dec.decode(tokens_at(m, t))
                ttnn.synchronize_device(meshes[s])
                if SKM_SEL:  # an eager step's selections now; the capture's buffer for its replays
                    from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe

                    if t < WARM - 1:
                        sel_rec.append({"k": None, "stage": s, "m": m, "t": t, "idx": sk_moe.sel_read(meshes[s], -1)})
                    else:
                        sel_cap[(s, m)] = sk_moe.sel_count(meshes[s]) - 1
                stage_s.append(time.perf_counter() - t0)
                modes.append(dec.last["mode"])
                last.append(_last(dec))
                if s < STAGES - 1:
                    t0 = time.perf_counter()
                    recv = None if FABRIC else pipe.carry_decode(s, dec.outb)
                    ttnn.synchronize_device(meshes[s + 1])
                    hand_s.append(time.perf_counter() - t0)
            for slot, lg in out.items():
                outs[(t, user(m, slot))] = lg
            rec = {
                "t": t,
                "microbatch": m,
                "modes": modes,
                "stage_s": [round(x, 4) for x in stage_s],
                "handoff_s": [round(x, 4) for x in hand_s],
                "interval_s": round(sum(stage_s) + sum(hand_s), 4),
                "wall_s": round(time.perf_counter() - w0, 4),
                "stage_last": last,
            }
            warm.append(rec)
            logger.info(f"pp4 decode warm-up step {t} microbatch {m}: {rec}")
    result["warmup_record"] = warm

    # the filled pipeline, from step WARM
    width = MICRO * (STEPS - WARM)
    n_ticks = width + STAGES - 1

    def work(k: int, s: int):
        i = k - s
        return (i % MICRO, WARM + i // MICRO) if 0 <= i < width else None

    for m in meshes:
        ttnn.synchronize_device(m)
    m, t = work(0, 0)
    groups[m][0].prepare(tokens_at(m, t))
    ticks, emerged = [], {}
    ahead = set()  # V41_PP4_LAUNCH=ahead: the stages whose step of this tick the last tick launched
    if LAUNCH == "ahead":
        assert TICK == "queued", "V41_PP4_LAUNCH=ahead needs V41_PP4_TICK=queued"
    assert not FABRIC or TICK == "queued", "V41_PP4_CARRY=fabric needs V41_PP4_TICK=queued (no host carry rounds)"
    start = time.perf_counter()
    for k in range(n_ticks):
        k0 = time.perf_counter()
        busy = {s: work(k, s) for s in range(STAGES) if work(k, s) is not None}
        late = []
        for s, (m, t) in busy.items():
            if groups[m][s].prepared is None:  # every stage's inputs are staged a tick ahead; this is the fallback
                groups[m][s].prepare(tokens_at(m, t))
                late.append(s)
        launch = [None] * STAGES
        for s, (m, t) in busy.items():
            if s in ahead:
                continue
            groups[m][s].launch()
            launch[s] = round(time.perf_counter() - k0, 4)
        ahead_now, ahead = sorted(ahead), set()
        carry, carries0, carries_s = [None] * (STAGES - 1), time.perf_counter(), None
        carry_parts = [None] * (STAGES - 1)  # V41_DECODE_INPUT_TIMING=1: each boundary's pairs and copies, ms

        def land(b: int, recv: dict | None) -> None:
            m, _ = busy[b]
            nxt_dec = groups[m][b + 1]
            for name, buf in nxt_dec.inb.items() if recv is not None else ():
                ttnn.copy(recv[name], buf)
            nxt_dec.candidates_in = groups[m][b].candidates_out

        if TICK == "queued":
            # the tick's carries enqueued now, behind the replays on both stages' command queues, 2->3 first: no host
            # drain and nothing awaited (each stage's queue orders its own grant, inbound op and fence), so a stage's
            # next step waits on the device for its own two carries only
            for b in reversed(range(STAGES - 1)):
                if b in busy:
                    c0 = time.perf_counter()
                    got = None if FABRIC else pipe.carry_decode(b, groups[busy[b][0]][b].outb, drain=False)
                    c1 = time.perf_counter()
                    land(b, got)
                    carry[b] = round(time.perf_counter() - c0, 4)
                    if os.environ.get("V41_DECODE_INPUT_TIMING", "0") == "1":
                        carry_parts[b] = dict({} if FABRIC else pipe.carry_parts, land=round(1e3 * (time.perf_counter() - c1), 3))
            carries_s = round(time.perf_counter() - carries0, 4)
        # the next tick's inputs of stages 1..: their microbatches entered stage 0 a tick or more ago, their tokens
        # are known; staged behind this tick's replays while the devices run (V41_PP4_PREP0=early: stage 0's too, its
        # teacher-forced token being known)
        prep = [None] * STAGES
        for s in range(0 if PREP0 == "early" else 1, STAGES):
            nxt = work(k + 1, s)
            if nxt is not None:
                m, t = nxt
                groups[m][s].prepare(tokens_at(m, t))
                prep[s] = round(time.perf_counter() - k0, 4)
        done = [None] * STAGES
        if TICK == "barrier":
            for s in busy:
                ttnn.synchronize_device(meshes[s])
                done[s] = round(time.perf_counter() - k0, 4)
        # (queued: no stage is synchronized; stage 3's ``finish`` waits for its read, the other stages' are host
        # bookkeeping)
        last = [None] * STAGES
        for s, (m, t) in busy.items():
            out = groups[m][s].finish()
            last[s] = _last(groups[m][s])
            if s == STAGES - 1:
                for slot, lg in out.items():
                    outs[(t, user(m, slot))] = lg
                emerged[(m, t)] = time.perf_counter() - start
        read = round(time.perf_counter() - k0, 4)
        if SKM_SEL:  # each busy stage's selections, its replay finished (before any launch ahead)
            from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe

            for s, (m, t) in busy.items():
                ttnn.synchronize_device(meshes[s])
                sel_rec.append({"k": k, "stage": s, "m": m, "t": t, "idx": sk_moe.sel_read(meshes[s], sel_cap[(s, m)])})
        # V41_PP4_LAUNCH=ahead: the next tick's steps of stages 1 to 3, staged above, launched now
        if LAUNCH == "ahead":
            for s in range(1, STAGES):
                nxt = work(k + 1, s)
                if nxt is not None and groups[nxt[0]][s].prepared is not None:
                    groups[nxt[0]][s].launch()
                    ahead.add(s)
        # stage 0's next microbatch is the one stage 3 just finished: its token is known only now (served, it is
        # the logits' sample), so its inputs are staged after the read
        nxt = work(k + 1, 0)
        if nxt is not None and PREP0 == "after_read":
            m, t = nxt
            groups[m][0].prepare(tokens_at(m, t))
        prep0 = round(time.perf_counter() - k0, 4)

        # V41_PP4_CARRY=paired: the boundaries over disjoint stages (2->3 and 0->1) carried together, then 1->2;
        # ``turn`` (default): 2->3, 1->2, 0->1, one after another (V41_PP4_TICK=queued: enqueued above)
        rounds = [[2, 0], [1]] if CARRY == "paired" else [[b] for b in reversed(range(STAGES - 1))]
        carries0 = time.perf_counter()
        for group in rounds if TICK == "barrier" else []:
            group = [b for b in group if b in busy]
            if not group:
                continue
            c0 = time.perf_counter()
            if len(group) == 1:
                land(group[0], pipe.carry_decode(group[0], groups[busy[group[0]][0]][group[0]].outb))
            else:
                got = pipe.carry_decode_together([(b, groups[busy[b][0]][b].outb) for b in group])
                for b, recv in zip(group, got, strict=True):
                    land(b, recv)
            for b in group:
                carry[b] = round(time.perf_counter() - c0, 4)  # a paired round's time, on both boundaries
        if TICK == "barrier":
            carries_s = round(time.perf_counter() - carries0, 4)
        rec = {
            "k": k,
            "busy": [list(busy[s]) if s in busy else None for s in range(STAGES)],
            "launch_s": launch,
            "launched_ahead": ahead_now,
            "prepare_next_s": prep,
            "done_s": done,
            "read_s": read,
            "prepare0_s": prep0,
            "carry_s": carry,
            "carries_s": carries_s,
            "carry_parts": carry_parts,
            "tick_s": round(time.perf_counter() - k0, 4),
            "late": late,
            "stage_last": last,
        }
        ticks.append(rec)
        logger.info(f"pp4 decode tick {k}: {rec}")
    for mesh in meshes:
        ttnn.synchronize_device(mesh)
    result["overlap_s"] = round(time.perf_counter() - start, 4)
    if SKA_STAGE_TIME and SCHEDULE == "microbatch":
        stage_dev = []
        if FABRIC:
            # V41_PP4_CARRY=fabric: a stage's step waits for its in-buffers and its send for the next stage's credit,
            # so the four replays run in pipeline order, each alone and synchronized (each with its carry's programs)
            ftimes = [[] for _ in groups[0]]
            for mesh in meshes:
                ttnn.synchronize_device(mesh)
            for _ in range(SKA_STAGE_TIME):
                for s_i, dec in enumerate(groups[0]):
                    t0 = time.perf_counter()
                    dec.captures[dec.prepared_variant].controller.replay(blocking=False)
                    ttnn.synchronize_device(dec.mesh_device)
                    ftimes[s_i].append(time.perf_counter() - t0)
        for s_i, dec in enumerate(groups[0]):
            cap = dec.captures[dec.prepared_variant]
            ttnn.synchronize_device(dec.mesh_device)
            times = ftimes[s_i] if FABRIC else []
            for _ in range(0 if FABRIC else SKA_STAGE_TIME):
                t0 = time.perf_counter()
                cap.controller.replay(blocking=False)
                ttnn.synchronize_device(dec.mesh_device)
                times.append(time.perf_counter() - t0)
            stage_dev.append(
                {
                    "stage": s_i,
                    "variant": dec.prepared_variant,
                    "min_s": round(min(times), 5),
                    "median_s": round(sorted(times)[len(times) // 2], 5),
                }
            )
            logger.info(f"V41_SKA_STAGE_TIME stage {s_i}: {stage_dev[-1]}")
        result["stage_device_s"] = stage_dev
    result["ticks_record"] = ticks
    if os.environ.get("V41_SK_MOE_TIMERS", "0") == "1":  # the MoE programs' stamps
        from models.demos.deepseek_v3_d_p.tt.v41 import sk_moe

        result["moe_timers"] = sk_moe.read_timers()
        logger.info(f"V41_SK_MOE_TIMERS: {len(result['moe_timers'])} pages read")
    if SKM_SEL:
        um = groups[0][0].users
        torch.save(
            {"records": sel_rec, "users_per_microbatch_rank": um, "mesh_shape": [int(meshes[0].shape[0]), int(meshes[0].shape[1])],
             "users": {m: [user(m, s) for s in range(2 * um)] for m in range(len(groups))}},
            SKM_SEL,
        )
        result["skm_sel"] = SKM_SEL
        logger.info(f"V41_SKM_SEL: {len(sel_rec)} stage steps to {SKM_SEL}")
    result["emerged_s"] = {f"{m},{t}": round(v, 4) for (m, t), v in sorted(emerged.items())}

    # medians: the full ticks (every stage busy), a user's interval over steps 4.., the aggregate
    full = [r for r in ticks if all(b is not None for b in r["busy"])]
    pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))]
    tick = [r["tick_s"] for r in full]
    barrier = TICK == "barrier"
    carries = [r["carries_s"] for r in full]  # the carry phase's wall time (a paired round counted once)
    result["carry"] = CARRY
    result["prep0"] = PREP0
    result["tick"] = TICK
    intervals = [emerged[(m, t)] - emerged[(m, t - 1)] for (m, t) in emerged if t >= max(4, WARM + 1)]
    result["full_ticks"] = len(full)
    result["median_tick_s"] = _med(tick)
    result["tick_p10_p90_s"] = [pct(tick, 0.1), pct(tick, 0.9)]
    # queued: no stage is synchronized, so there is no compute / read split; the carries' time is the host's to
    # enqueue them, and ``read_s`` is when stage 3's read returned after the tick started
    result["median_compute_s"] = _med([max(r["done_s"]) for r in full]) if barrier else None
    result["median_carries_s"] = _med(carries)
    result["median_carry_s"] = [_med([r["carry_s"][b] for r in full]) for b in range(STAGES - 1)]
    result["median_read_s"] = _med([r["read_s"] - max(r["done_s"]) for r in full]) if barrier else None
    result["median_read_return_s"] = _med([r["read_s"] for r in full])
    result["median_prepare0_s"] = _med([r["prepare0_s"] - r["read_s"] for r in full])
    result["median_launch_all_s"] = _med([max(x for x in r["launch_s"] if x is not None) for r in full])
    result["median_prepare_next_s"] = _med([max(x for x in r["prepare_next_s"] if x is not None) for r in full])
    result["median_done_s"] = [_med([r["done_s"][s] for r in full]) for s in range(STAGES)] if barrier else None
    result["late_prepares"] = sum(len(r["late"]) for r in ticks)
    result["median_interval_s"] = _med(intervals)
    result["interval_p10_p90_s"] = [pct(intervals, 0.1), pct(intervals, 0.9)]
    result["intervals"] = len(intervals)
    first, last = (MICRO - 1, max(4, WARM + 1) - 1), max(emerged, key=lambda mt: emerged[mt])
    span = emerged[last] - emerged[first]
    tokens = sum(len(live[mt[0]]) for mt in emerged if emerged[mt] > emerged[first])
    result["aggregate_tokens_s"] = round(tokens / span, 2)
    hits = [_top(outs[(t, u)]) == int(text[_off(u) + PROMPT + t + 1]) for (t, u) in outs]
    result["book_top1"] = round(sum(hits) / len(hits), 4)
