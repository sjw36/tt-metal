# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark speculative round on the PP=4 pipeline, serial schedule, greedy, against the plain PP4 decode of the
same users on the same tree and flags (tests/v41/pp4_spec.py).

The residents are ``2 x USERS`` slots a stage (``V41_PP4_USERS_PER_RANK``, 16: 32 residents). Their prompts:
``V41_PP4_PROMPTS=distinct`` (default) gives user ``n`` the ``PROMPT`` tokens of the text from ``n x V41_PP4_STRIDE``,
each prefilled through the pipeline and joined into its slot on every stage (and, with the round on, its DSpark rings
seeded on stage 3 and loaded into its ring); ``same`` prefills one prompt (``V41_PP4_TEXT_REPEAT`` as the decode test)
and joins every slot from it. ``V41_PP4_PROMPT_FILE``: a text file whose tokens replace the book's (an unseen
document; ``distinct`` then strides through it).

* ``V41_PP4_SPEC=0`` (the plain arm): one ``StageDecoder`` a stage with the device sampler on the last (every slot's
  argmax, the verify rows' rule), every slot decoding greedily from its own last token for ``V41_PP4_STEPS`` steps,
  each stage synchronized and timed as test_v41_pp4_decode's serial loop. ``V41_PP4_TEACHER=1``: teacher-forced on
  the text instead (its ``book_top1``).
* ``V41_PP4_SPEC=K`` (the round): ``V41_PP4_PASSES`` groups of residents (1, or 2 when ``16 x (1 + K)`` rows exceed a
  rank's 32-row tile), each a ``StageVerifyDecoder`` a stage of ``USERS / PASSES`` slots a rank and ``1 + K`` rows a
  slot (the groups share a stage's decode MoEs). A round: for each group, its blocks (``[last token] + drafts``,
  padded to ``1 + K``) through stages 0 to 3 and the three boundaries, the accept on the host (capped at the real
  drafts), the commit on every stage, then the draft calls on stage 3 (the committed rows' taps written to the rings,
  at most six blocks a rank a call). ``V41_PP4_ROUNDS`` rounds.

Five switches, each defaulting to the test as it was:

* ``V41_PP4_RESIDENTS``: the live residents (default ``2 x USERS``, every slot), users ``0 .. R - 1`` in the slots
  ``where`` gives them (rank ``n // USERS``): ``1`` is the c1 case, one user on rank 0 with rank 1 idle (its draft call
  entries padded, ``pp4_spec.pad_entries``);
* ``V41_PP4_SESSIONS``: sessions run one after another through the same slots (default 1), session ``i``'s user ``n``
  being global user ``i x R + n`` with its own prompt (the text from ``(i x R + n) x V41_PP4_STRIDE``), its slots left
  and joined again, as served requests follow one another; medians over steps or rounds 4 to ``V41_PP4_STEADY_END -
  1`` (default 32) of every session;
* ``V41_PP4_PASS``: ``sync`` (default: each stage synchronized and timed, each carry drained, as before) or
  ``queued``: once every stage has captured the step's variant, the stages' inputs staged and their captured steps
  launched in turn with each carry enqueued behind them with no host drain (as ``V41_PP4_TICK=queued``
  for the serial pass), the host waiting only for the last stage's read; the pass is then timed whole;
* ``V41_PP4_SPEC_TAIL=1`` (the round, one resident): the MoE tile's 32 rows real and the block's drafts in the rows
  past the slots' (``pp4_spec.TAIL``), so one user of the served 16 slots a rank verifies up to three drafts in one
  pass. Not exact: a ratio-2 row pools with the tile's previous row, an idle slot's for the first draft row;
* ``V41_PP4_SPEC_NEXT=1`` (the round, one resident): the block on the slot's row and the next K slots' (idle) rows,
  consecutive as the pooling needs, the MoE tile's real rows the slots' (16), so one user of the served 16 slots a
  rank verifies up to three drafts in one pass.

Both arms record every committed token of every user (``committed``), so ``compare_streams.py`` judges the round's
stream against the plain one user by user; per step or round each stage's step, each handoff and the wall; the round
adds the accept, the draft calls and the accepted counts. Medians over rounds (steps) 4 to 31. The DSpark drafter's
weights are read from (converted into, the first time) ``V41_PP4_DSPARK_CACHE``.
"""

import json
import os
import time
from collections import Counter

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41 import oracle as orc
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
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
from models.demos.deepseek_v3_d_p.tests.v41.pp4_spec import (
    NEXT,
    TAIL,
    StageVerifyDecoder,
    draft_calls,
    pad_entries,
    ring_dummy,
    uniform_blocks,
)
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_pp4_dspark import dspark_cache_root
from models.demos.deepseek_v3_d_p.tests.v41.test_v41_trace import TRACE_REGION
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import EXPERT_DTYPES, routed_expert_dtype, weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.v41.decode import ROWS
from models.demos.deepseek_v3_d_p.tt.v41.dspark import TtV41DSpark
from models.demos.deepseek_v3_d_p.tt.v41.dspark_drafter import TtDSparkDrafter
from models.demos.deepseek_v3_d_p.tt.v41.dspark_weights import seeding_weights
from models.demos.deepseek_v3_d_p.tt.v41.head import TtV41Embedding
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

CUT = os.environ.get("V41_PP4_CUT", "literal")
CHUNK = int(os.environ.get("V41_PP4_CHUNK", 5120))
PROMPT = int(os.environ.get("V41_PP4_PROMPT", 1023))
USERS = int(os.environ.get("V41_PP4_USERS_PER_RANK", 16))
STEPS = int(os.environ.get("V41_PP4_STEPS", 64))
ROUNDS = int(os.environ.get("V41_PP4_ROUNDS", 32))
SPEC = int(os.environ.get("V41_PP4_SPEC", 0))
PASSES = int(os.environ.get("V41_PP4_PASSES", 1))
TEACHER = os.environ.get("V41_PP4_TEACHER", "0") == "1"
# V41_PP4_SPEC_NODRAFT=1: the round's graph with every block's drafts left out (pads, none real): each round commits
# row 0's argmax alone, so the stream is the verify graph's own plain greedy decode (the exactness diagnostic)
NODRAFT = os.environ.get("V41_PP4_SPEC_NODRAFT", "0") == "1"
PROMPTS = os.environ.get("V41_PP4_PROMPTS", "distinct")
STRIDE = int(os.environ.get("V41_PP4_STRIDE", 1024))
PROMPT_FILE = os.environ.get("V41_PP4_PROMPT_FILE")
TEXT_REPEAT = os.environ.get("V41_PP4_TEXT_REPEAT", "0") == "1"
TEXT_BASE = 150000
TRACE = os.environ.get("V41_PP4_DEC_TRACE", "1") == "1"
OUT = os.environ.get("V41_PP4_OUT")
RESIDENTS = int(os.environ.get("V41_PP4_RESIDENTS", 0))  # 0: every slot (2 x USERS)
SESSIONS = int(os.environ.get("V41_PP4_SESSIONS", 1))
STEADY_END = int(os.environ.get("V41_PP4_STEADY_END", 32))
PASS = os.environ.get("V41_PP4_PASS", "sync")
# V41_PP4_SAMPLE="k,p,T": every live row sampled
# with those parameters instead of the argmax (the sync pass only: the queued pass stages argmax inputs); with
# V41_SAMPLER=exact or audit and V41_SAMPLER_RECORD=1 the committed tokens are tallied against the exact law
SAMPLE = tuple(float(x) for x in os.environ["V41_PP4_SAMPLE"].split(",")) if os.environ.get("V41_PP4_SAMPLE") else None
assert SAMPLE is None or PASS == "sync", "V41_PP4_SAMPLE needs V41_PP4_PASS=sync"
assert PASS in ("sync", "queued"), f"V41_PP4_PASS must be sync or queued, not {PASS!r}"
assert SESSIONS >= 1 and STEADY_END > 4, (SESSIONS, STEADY_END)
TRACE_REGION_MB = int(os.environ.get("V41_PP4_TRACE_REGION_MB", TRACE_REGION // (1024 * 1024)))
# V41_PP4_DRAFTER_DTYPE: the drafter's own routed experts' dtype (bfp8 or bfp4), apart from the target's
# (TT_V41_EXPERT_DTYPE): the target can run at bfp4 beside a drafter converted and cached at bfp8
DRAFTER_DTYPE = os.environ.get("V41_PP4_DRAFTER_DTYPE", "bfp8")
assert PROMPTS in ("distinct", "same"), PROMPTS
assert DRAFTER_DTYPE in EXPERT_DTYPES, DRAFTER_DTYPE
assert SPEC >= 0 and PASSES >= 1 and USERS % PASSES == 0, (SPEC, PASSES, USERS)
assert not (SPEC and TEACHER), "the round decodes greedily"
_LAST = ("mode", "inputs_s", "stage_s", "sync_s", "issue_s", "device_s", "read_s", "variant")


def _med(v: list):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def _spread(v: list) -> list:
    v = sorted(v)
    return [v[int(0.1 * (len(v) - 1))], v[int(0.9 * (len(v) - 1))]] if v else []


def _text(need: int) -> torch.Tensor:
    if PROMPT_FILE:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT)
        ids = tok.encode(open(PROMPT_FILE).read())
        if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
            ids = [tok.bos_token_id] + ids  # the document as the model saw text in training: BOS first
        ids = torch.tensor(ids, dtype=torch.int64)
        assert ids.numel() >= need, f"{PROMPT_FILE}: {ids.numel()} tokens, {need} needed"
        return ids[:need]
    if TEXT_REPEAT and need > TEXT_BASE:
        base = orc.text_tokens(TEXT_BASE)[0]
        return base.repeat(-(-need // TEXT_BASE))[:need]
    return orc.text_tokens(need)[0]


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 3 * 3600)))
@pytest.mark.parametrize(
    "mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_REGION_MB * 1024 * 1024), indirect=True
)
def test_v41_pp4_spec(mesh_device, device_params):
    per_stage = [cut_layers(CUT, s) for s in range(STAGES)]
    ckpt = resolve_checkpoint()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT)
    residents = RESIDENTS or 2 * USERS
    assert 1 <= residents <= 2 * USERS, (residents, USERS)
    assert PROMPTS == "distinct" or SESSIONS == 1, "sessions take distinct prompts"
    tokens_max = (SPEC + 1) * ROUNDS if SPEC else STEPS
    extra = residents * SESSIONS * STRIDE if PROMPTS == "distinct" else 0
    text = _text(PROMPT + extra + tokens_max + 2)
    top = ckpt.read(["embed.weight", "norm.weight", "head.weight"])
    max_seq = -(-(PROMPT + tokens_max + 64) // CHUNK) * CHUNK
    max_seq = max(max_seq, -(-int(os.environ.get("V41_PP4_MAX_SEQ", 0)) // CHUNK) * CHUNK)
    meshes = carve_stages(mesh_device)
    root = weight_cache_dir(orc.real_spec(tuple(range(40)), max_seq, checkpoint=ckpt.root), meshes[0].shape)
    per_group = USERS // PASSES
    # the MoE tile's real rows a rank: every slot's block in its own rows, or (V41_PP4_SPEC_TAIL=1, one live slot)
    # the whole tile, the draft rows past the slots'
    # (V41_PP4_SPEC_NEXT=1, one live slot: the slots' rows, the block on the slot's row and the next K idle slots')
    real_rows = ROWS if TAIL else USERS if NEXT else per_group * (1 + SPEC)
    result = {
        "label": f"PP4_SPEC_K{SPEC}_passes{PASSES}" + ("_nodraft" if NODRAFT else "")
        if SPEC
        else ("PP4_PLAIN_teacher" if TEACHER else "PP4_PLAIN_greedy"),
        "spec_k": SPEC,
        "passes": PASSES,
        "rows_a_rank": real_rows,
        "tail": TAIL,
        "next": NEXT,
        "users_per_rank": USERS,
        "residents": residents,
        "sessions": SESSIONS,
        "pass": PASS,
        "steady_end": STEADY_END,
        "prompt": PROMPT,
        "prompts": PROMPTS,
        "stride": STRIDE,
        "prompt_file": PROMPT_FILE,
        "steps": STEPS,
        "rounds": ROUNDS,
        "nodraft": NODRAFT,
        "max_seq": max_seq,
        "trace": TRACE,
        "trace_region_mb": TRACE_REGION_MB,
        "expert_dtype": routed_expert_dtype().name,
        "drafter_dtype": EXPERT_DTYPES[DRAFTER_DTYPE].name if SPEC else None,
        "flags": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("V41_", "TT_V41_"))},
    }
    assert real_rows <= ROWS, f"{per_group} slots x {1 + SPEC} rows a rank exceed the tile's {ROWS}"
    assert not TAIL or (SPEC and residents == 1 and PASSES == 1 and USERS + SPEC <= ROWS), "the tail rows: one slot"
    assert not NEXT or (SPEC and residents == 1 and PASSES == 1 and SPEC < USERS), "the next rows: one slot"

    def build(mesh, layers, embedding, head):
        st = PP4Stage(
            mesh, layers, ckpt, top, root, tokenizer, max_seq=max_seq, chunk=CHUNK, embedding=embedding, head=head
        )
        if head and SPEC:
            st.dspark = TtV41DSpark(mesh, C, seeding_weights(ckpt, C))  # the prefill seeds the drafter's rings here
        return st

    pipe, groups, drafter = None, [], None
    try:
        pipe = PP4Pipeline(meshes, per_stage, build)
        result["dram_after_pipeline_bytes"] = [dram_bytes(m) for m in meshes]
        shared = [{} for _ in range(STAGES)]
        cls = StageVerifyDecoder if SPEC else StageDecoder
        for _ in range(PASSES):
            kw = {"real_rows": real_rows} if SPEC else {"sample_on_device": True}
            groups.append(
                [
                    cls(
                        st,
                        root,
                        per_group,
                        plan_in=pipe.plan[s - 1] if s else None,
                        plan_out=pipe.plan[s] if s < STAGES - 1 else None,
                        trace=TRACE,
                        moes=shared[s],
                        **kw,
                    )
                    for s, st in enumerate(pipe.stages)
                ]
            )
        result["dram_after_decoders_bytes"] = [dram_bytes(m) for m in meshes]
        sp = groups[0][0].sp
        if SPEC:
            for g in groups:
                for dec in g:  # the merged selection's pin pages of the uniform layout, before any capture
                    if TAIL or NEXT:  # the one live slot's block (user 0 of rank 0)
                        dec.prepare_merge([dec.block_rows(0, SPEC, one_slot=True)])
                    else:
                        dec.prepare_merge(
                            [tuple(r for u in range(per_group) for r in dec.block_rows(u, SPEC, one_slot=False))]
                        )
            st3, dec3 = pipe.stages[-1], groups[0][-1]
            t0 = time.time()
            embedding3 = TtV41Embedding(meshes[-1], C, top["embed.weight"])  # the draft blocks' tied embedding
            drafter = TtDSparkDrafter(
                meshes[-1],
                C,
                ckpt,
                embedding3,
                None,
                dspark_cache_root(),
                EXPERT_DTYPES[DRAFTER_DTYPE],
                shared_head=st3.head,
                trace=TRACE,
                ring_slots=dec3.ring_slots,
                users=USERS,
            )
            drafter.gather_sp = dec3.pool.gather_sp
            drafter.stage(drafter.host_inputs_blocks([ring_dummy(USERS)] * sp))  # its buffers before any capture
            result["drafter_build_s"] = round(time.time() - t0, 1)
            result["drafter_build_detail_s"] = drafter.build_s
            result["drafter_cache_dir"] = str(drafter.cache_dir)
            result["dram_after_drafter_bytes"] = [dram_bytes(m) for m in meshes]

        def where(n: int) -> tuple[int, int, int]:
            """Global user n (rank r = n // USERS, row n % USERS of the rank) -> (group, group slot, ring user)."""
            r, u = divmod(n, USERS)
            g, ug = divmod(u, per_group)
            return g, r * per_group + ug, u

        # --- the sessions: prompts, prefills, joins, then the steps or rounds ---
        # V41_PP4_SESSIONS: the residents' slots are reused session after session, each
        # session's users with prompts of their own (global user ``i x residents + n``), as served requests follow
        # one another through one slot; a session's slots are left, then joined again
        def serial_pass(g: list, step_tokens: dict) -> tuple[dict, dict]:
            if PASS == "queued" and all(dec.trace and dec.variant(step_tokens) in dec.captures for dec in g):
                return queued_pass(g, step_tokens)
            sampling = None
            if SAMPLE is not None:
                sampling = {slot: (int(SAMPLE[0]), SAMPLE[1], SAMPLE[2]) for slot in step_tokens}
            stage_s, hand_s, last, recv = [], [], [], None
            w0 = time.perf_counter()
            for s, dec in enumerate(g):
                if s:
                    for name, buf in dec.inb.items():
                        ttnn.copy(recv[name], buf)
                    dec.candidates_in = g[s - 1].candidates_out
                ttnn.synchronize_device(meshes[s])
                t0 = time.perf_counter()
                out = dec.decode(step_tokens, sampling)
                ttnn.synchronize_device(meshes[s])
                stage_s.append(time.perf_counter() - t0)
                last.append({k: dec.last[k] for k in _LAST if k in dec.last})
                if s < STAGES - 1:
                    t0 = time.perf_counter()
                    recv = pipe.carry_decode(s, dec.outb)
                    ttnn.synchronize_device(meshes[s + 1])
                    hand_s.append(time.perf_counter() - t0)
            draws = getattr(g[-1].sampler, "draws", None) if getattr(g[-1], "sampler", None) is not None else None
            rec = {
                "pass": "sync",
                "host_draw_s": round(draws.last_s, 5) if draws is not None else None,
                "stage_s": [round(x, 4) for x in stage_s],
                "handoff_s": [round(x, 4) for x in hand_s],
                "pass_s": round(time.perf_counter() - w0, 4),
                "stage_last": last,
            }
            return out, rec

        def queued_pass(g: list, step_tokens: dict) -> tuple[dict, dict]:
            """V41_PP4_PASS=queued (V41_PP4_TICK=queued for the serial
            pass): every stage's host inputs staged first (the pass's tokens are known at its start), then each
            stage's captured step launched in turn with its boundary's carry enqueued behind it with no host drain
            (``carry_decode(drain=False)``); no stage is synchronized and the host waits only for the last stage's
            read. The same ops on the same data in the same order on every stage's queue (the inputs, then the
            carry in, then the step), the staging ahead of the carries so that no host write waits behind one."""
            prep, issue, carry_s, last, recv = [], [], [], [], None
            w0 = time.perf_counter()
            for dec in g:
                t0 = time.perf_counter()
                dec.prepare(step_tokens)
                prep.append(time.perf_counter() - t0)
            for s, dec in enumerate(g):
                t0 = time.perf_counter()
                if s:
                    for name, buf in dec.inb.items():
                        ttnn.copy(recv[name], buf)
                    dec.candidates_in = g[s - 1].candidates_out
                dec.launch()
                issue.append(time.perf_counter() - t0)
                if s < STAGES - 1:
                    t0 = time.perf_counter()
                    recv = pipe.carry_decode(s, dec.outb, drain=False)
                    carry_s.append(time.perf_counter() - t0)
            r0 = time.perf_counter()
            out = g[-1].finish()  # the read: the host's one wait
            read_s = time.perf_counter() - r0
            for dec in g[:-1]:
                dec.finish()  # bookkeeping only (no read)
            for dec in g:
                last.append({k: dec.last[k] for k in _LAST if k in dec.last})
            rec = {
                "pass": "queued",
                "stage_s": None,
                "handoff_s": None,
                "prepare_s": [round(x, 4) for x in prep],
                "issue_s": [round(x, 4) for x in issue],
                "carry_issue_s": [round(x, 4) for x in carry_s],
                "read_wait_s": round(read_s, 4),
                "pass_s": round(time.perf_counter() - w0, 4),
                "stage_last": last,
            }
            return out, rec

        from models.demos.deepseek_v3_d_p.tt.v41.exact_sampler import new_tally, tally_chi2, tally_committed

        law_tally = new_tally()

        def tally(d3, keys) -> None:
            draws = getattr(d3.sampler, "draws", None) if getattr(d3, "sampler", None) is not None else None
            if SAMPLE is not None and draws is not None and draws.record:
                tally_committed(law_tally, draws.last, keys)

        t_join, records = 0.0, []
        # the prefill states are made by the first prefill (before any capture) and reused by every later one, as the
        # generator's prefill sets are: a state made after a capture could be placed in its freed intermediates
        committed, prompts, states = {}, {}, None
        for session in range(SESSIONS):
            t0 = time.time()
            nxt = {}
            gusers = [session * residents + n for n in range(residents)]  # this session's global users
            offsets = gusers if PROMPTS == "distinct" else [None]
            if session:
                for n in range(residents):
                    g, slot, _ = where(n)
                    for dec in groups[g]:
                        dec.leave(slot)
            for gu in offsets:
                start = gu * STRIDE if PROMPTS == "distinct" else 0
                prompt = text[start : start + PROMPT]
                plogits, _ = pipe.prefill(prompt, 1, states=states, schedule="serial")
                states = pipe.last_states
                first = int(plogits[-1].argmax())
                users = [gu - session * residents] if PROMPTS == "distinct" else list(range(residents))
                for n in users:
                    g, slot, ring_user = where(n)
                    for dec, state in zip(groups[g], states, strict=True):
                        dec.join(slot, prompt, state)
                    if drafter is not None:
                        drafter.load_rings_from_device(
                            states[-1].dspark_rings, start=PROMPT, user=ring_user, rank=n // USERS
                        )
                    nxt[n] = first
                    prompts[session * residents + n] = start
                for m in meshes:
                    ttnn.synchronize_device(m)
            t_join += time.time() - t0
            if session == 0:
                result["dram_after_join_bytes"] = [dram_bytes(m) for m in meshes]
            # the prefill's next token, then every committed one, by global user
            for n in range(residents):
                committed[session * residents + n] = [nxt[n]]

            def cm(n: int) -> list:
                return committed[session * residents + n]

            if not SPEC:
                for t in range(STEPS):
                    g = groups[0]
                    w0 = time.perf_counter()
                    step_tokens = {}
                    for n in range(residents):
                        _, slot, _ = where(n)
                        gu = session * residents + n
                        step_tokens[slot] = int(text[prompts[gu] + PROMPT + t]) if TEACHER else cm(n)[-1]
                    out, rec = serial_pass(g, step_tokens)
                    tally(g[-1], [divmod(where(n)[1], g[-1].users) for n in range(residents)])
                    for n in range(residents):
                        cm(n).append(int(out[where(n)[1]]))
                    rec = {"session": session, "t": t, **rec, "wall_s": round(time.perf_counter() - w0, 4)}
                    records.append(rec)
                    logger.info(f"pp4 plain step {t}: {rec}")
            else:
                drafts: dict[int, list[int]] = {}
                for k in range(ROUNDS):
                    # the drafter is captured only after every verify decoder (two eager steps, then the capture):
                    # a capture made after the drafter's would allocate its outputs (the step's taps and ids) in the
                    # drafter's freed intermediates, which every draft replay rewrites (the validate skill's trace
                    # rules; the generator warms the decoder up first for the same reason)
                    drafter.trace = TRACE and (session > 0 or k > groups[0][0].warmup)
                    r0 = time.perf_counter()
                    rec = {
                        "session": session,
                        "k": k,
                        "groups": [],
                        "drafts": [list(drafts.get(n, [])) for n in range(residents)],
                    }
                    accepted_round = {}
                    for gi, g in enumerate(groups):
                        members = [n for n in range(residents) if where(n)[0] == gi]
                        if not members:
                            continue
                        slot_of = {n: where(n)[1] for n in members}
                        blocks, real = uniform_blocks(
                            SPEC,
                            [slot_of[n] for n in members],
                            {slot_of[n]: [] if NODRAFT else drafts.get(n, []) for n in members},
                            {slot_of[n]: cm(n)[-1] for n in members},
                        )
                        out, grec = serial_pass(g, blocks)
                        a0 = time.perf_counter()
                        entries = [[] for _ in range(sp)]
                        d3 = g[-1]
                        for n in members:
                            slot = slot_of[n]
                            m = real[slot]
                            a, emitted = d3.accept(blocks[slot][: 1 + m], out[slot][: 1 + m])
                            tally(d3, [(slot // d3.users, row) for row in d3.rows[slot][: a + 1]])
                            p = d3.position(slot)
                            for dec in g:
                                dec.commit(slot, a)
                            cm(n).extend(int(x) for x in emitted)
                            accepted_round[n] = (a, m)
                            r, ring_user = n // USERS, where(n)[2]
                            taps = [(d3.rows[slot][j], p + j) for j in range(a + 1)]
                            entries[r].append(
                                {"user": ring_user, "token": int(emitted[-1]), "position": p + a, "taps": taps}
                            )
                        grec["accept_s"] = round(time.perf_counter() - a0, 4)
                        d0 = time.perf_counter()
                        got = draft_calls(drafter, d3, pad_entries(entries, USERS), grec)
                        for n in members:
                            drafts[n] = got[(n // USERS, where(n)[2])][:SPEC]
                        grec["draft_s"] = round(time.perf_counter() - d0, 4)
                        rec["groups"].append(grec)
                    rec["round_s"] = round(time.perf_counter() - r0, 4)
                    rec["accepted"] = [accepted_round[n][0] for n in range(residents)]
                    rec["real_drafts"] = [accepted_round[n][1] for n in range(residents)]
                    records.append(rec)
                    logger.info(f"pp4 spec round {k} (session {session}): {rec}")
            for m in meshes:
                ttnn.synchronize_device(m)
        result["prefill_join_s"] = round(t_join, 1)
        if SAMPLE is not None:
            result["sample"] = list(SAMPLE)
            result["law_tally"] = {**law_tally, **tally_chi2(law_tally)} if law_tally["n"] else None

        # --- the readout ---
        # steps or rounds 4 to STEADY_END - 1 of every session (one session: records[4:32], as before)
        per_session = len(records) // SESSIONS
        steady = [r for r in records if 4 <= r.get("k", r.get("t")) < STEADY_END] if per_session > 8 else records
        result["steady_records"] = len(steady)
        result["records"] = records
        result["committed"] = {str(n): committed[n] for n in sorted(committed)}
        hits = [
            committed[n][i + 1] == int(text[prompts[n] + PROMPT + i + 1])
            for n in sorted(committed)
            for i in range(len(committed[n]) - 1)
        ]
        result["text_agreement"] = round(sum(hits) / len(hits), 4)  # teacher-forced: book_top1
        if TEACHER:
            result["book_top1"] = result["text_agreement"]
        if not SPEC:
            walls = [r["wall_s"] for r in steady]
            sync = [r for r in steady if r["pass"] == "sync"]
            result["median_stage_s"] = [_med([r["stage_s"][s] for r in sync]) for s in range(STAGES)]
            result["median_handoff_s"] = [_med([r["handoff_s"][b] for r in sync]) for b in range(STAGES - 1)]
            result["passes_queued"] = sum(1 for r in steady if r["pass"] == "queued")
            result["median_wall_s"] = _med(walls)
            result["wall_p10_p90_s"] = _spread(walls)
            result["tokens_s_user"] = round(1 / _med(walls), 3)
            result["aggregate_tokens_s"] = round(residents / _med(walls), 2)
        else:
            rounds = [r["round_s"] for r in steady]
            hist = Counter(a for r in records if r["k"] > 0 for a, m in zip(r["accepted"], r["real_drafts"]) if m)
            result["accepted_histogram"] = {str(a): hist[a] for a in range(SPEC + 1)}
            total = sum(hist.values())
            mean_a = sum(a * c for a, c in hist.items()) / total if total else None
            result["accepted_per_round"] = round(mean_a, 4) if mean_a is not None else None
            result["tokens_per_round"] = round(1 + mean_a, 4) if mean_a is not None else None
            result["p_accept_at_least"] = {
                str(j): round(sum(c for a, c in hist.items() if a >= j) / total, 4) if total else None
                for j in range(1, SPEC + 1)
            }
            tok_steady = sum(1 + a for r in steady for a in r["accepted"]) / residents
            result["median_round_s"] = _med(rounds)
            result["round_p10_p90_s"] = _spread(rounds)
            result["steady_tokens_a_user"] = tok_steady
            result["steady_s"] = round(sum(rounds), 4)
            result["tokens_s_user"] = round(tok_steady / sum(rounds), 3)
            result["aggregate_tokens_s"] = round(residents * tok_steady / sum(rounds), 2)
            result["ms_per_token_user"] = round(1e3 * sum(rounds) / tok_steady, 2)
            gs = [g for r in steady for g in r["groups"]]
            sync = [g for g in gs if g["pass"] == "sync"]
            result["median_stage_s"] = [_med([g["stage_s"][s] for g in sync]) for s in range(STAGES)]
            result["median_handoff_s"] = [_med([g["handoff_s"][b] for g in sync]) for b in range(STAGES - 1)]
            result["passes_queued"] = sum(1 for g in gs if g["pass"] == "queued")
            result["median_pass_s"] = _med([g["pass_s"] for g in gs])
            result["median_accept_s"] = _med([g["accept_s"] for g in gs])
            result["median_draft_s"] = _med([g["draft_s"] for g in gs])
            calls = [c for g in gs for c in g["draft_calls"]]
            result["median_draft_call_wall_s"] = _med([c["wall_s"] for c in calls])
            result["median_draft_call_device_s"] = _med([c["device_s"] for c in calls])
            result["draft_modes"] = sorted({c["mode"] for c in calls})
        result["trace_bytes"] = [
            [
                {v: c.controller.trace_bytes() for v, c in dec.captures.items()} if hasattr(dec, "captures") else None
                for dec in g
            ]
            for g in groups
        ]
        logger.info(
            "V41_PP4_SPEC_RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("records", "committed")})
        )
        if OUT:
            save_json(OUT, result)
            result["saved"] = True
        if TEACHER:
            assert result["book_top1"] >= 0.9, result["book_top1"]
    except BaseException:
        logger.exception("test_v41_pp4_spec failed")
        raise
    finally:
        if drafter is not None:
            drafter.release()
        for g in groups:
            for dec in g:
                dec.release()
        if pipe is not None:
            pipe.close()
        if OUT and "saved" not in result:  # a failure's record: whatever was measured, the streams included
            save_json(OUT, result)
        release_stages(mesh_device, meshes)
