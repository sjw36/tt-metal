# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/v41/generator_vllm_pp4.DeepseekV41PP4ForCausalLM driven through the plugin's contract, without vLLM.

``initialize_vllm_model`` on the (4,8) parent (carves the four stages, builds, warms up), then three requests the
way the plugin issues them: ``prefill_forward`` of two prompts in one call (rows keyed by their first block), a
``decode_forward`` round of both, ``release_request`` of one, a third request reusing its slot, and decode steps
teacher-forced on the text. Judged by ``book_top1`` over the decoded steps (>= 0.9).

``V41_PP4_GEN_SPEC`` (the speculative round, below), ``V41_PP4_GEN_STEPS`` (16), ``V41_PP4_GEN_SLOTS`` (max_batch_size, 32), ``V41_PP4_GEN_MAX_SEQ`` (the
max_seq_len handed to initialize_vllm_model, 10240: the served catalog's max_context), ``V41_PP4_OUT``.
"""

import json
import os
import time
from collections import deque

import pytest
import torch
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.deepseek_v41 import oracle as orc
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import release_stages, save_json
from models.demos.deepseek_v3_d_p.tt.v41.generator_vllm_pp4 import DeepseekV41PP4ForCausalLM

STEPS = int(os.environ.get("V41_PP4_GEN_STEPS", 16))
SLOTS = int(os.environ.get("V41_PP4_GEN_SLOTS", 32))
MAX_SEQ = int(os.environ.get("V41_PP4_GEN_MAX_SEQ", 10240))
# V41_PP4_GEN_SERIAL=N: the served pattern instead:
# three requests one after another, each prefilled alone (the generator's prefill state sets alternate), decoded
# N steps teacher-forced and released; 0 (the default) keeps the contract's pattern
SERIAL = int(os.environ.get("V41_PP4_GEN_SERIAL", 0))
# V41_PP4_GEN_SERIAL_LEN=n: every serial request n tokens long (default 300, 301, 302), e.g. 220, the served gate's prompt
SERIAL_LEN = int(os.environ.get("V41_PP4_GEN_SERIAL_LEN", 0))
OUT = os.environ.get("V41_PP4_OUT")
# V41_PP4_GEN_SPEC=N: the generator built with
# TT_V41_PP4_SPEC_K (the speculative round) driven as the plugin's model-owned round contract drives it, greedy on
# the device: three requests one after another (prompts of V41_PP4_GEN_SPEC_LEN tokens, 1,023 by default, from the
# book at 0, 1,024 and 2,048), each decoded until N tokens are committed, the drafts ``take_drafts`` returned fed back
# as the scheduler would (V41_PP4_GEN_SPEC_NODRAFT=1: never, every round then commits one token: the same graph
# without drafts, the exactness reference), then two requests at once (the uniform plain step). Every committed token
# is recorded; two runs are compared token by token.
SPEC = int(os.environ.get("V41_PP4_GEN_SPEC", 0))
SPEC_LEN = int(os.environ.get("V41_PP4_GEN_SPEC_LEN", 1023))
SPEC_NODRAFT = os.environ.get("V41_PP4_GEN_SPEC_NODRAFT", "0") == "1"
# V41_PP4_GEN_DIAG=1: around each serial request's
# prefill, log each stage's program-cache entries and read every MoE gate's memoized padding config back from every
# chip against the rows it was built from. A config allocated after the decode capture can sit in the capture's freed
# intermediates and be rewritten by its replays. Reads only.
DIAG = os.environ.get("V41_PP4_GEN_DIAG", "0") == "1"
# V41_PP4_GEN_SPEC_ORDER=1 (with V41_PP4_GEN_SPEC=N):
# the order that found the served round's defect: prompt A alone until N
# tokens are committed, two requests at once (the uniform step, 8 steps), A's prompt alone again, then a different
# prompt B alone. A again must commit exactly A's tokens (greedy on the device; the same graph and inputs): the
# regression test of a round that reads state a uniform step's replay rewrote. Run it at the served pool
# (V41_PP4_GEN_MAX_SEQ=266240): the split selection's constants exist only past a 65,536-wide score.
SPEC_ORDER = os.environ.get("V41_PP4_GEN_SPEC_ORDER", "0") == "1"
# V41_PP4_GEN_DIAG_CONSTS=1: every index source's split-selection constants
# (TtV41Indexer._split_consts) and every verify decoder's merged-selection pages (_stack_idx) read back from every chip
# against the values they were built from, after the warm-up and after each request of the order test; and every new
# split constant logged with the number of decode captures made before it. Reads only.
DIAG_CONSTS = os.environ.get("V41_PP4_GEN_DIAG_CONSTS", "0") == "1"
# V41_PP4_GEN_SAMPLE="k,p,T[;k,p,T ...]" (with V41_PP4_GEN_SPEC=N):
# the three lone requests run once greedy and then once at each setting,
# sampled with those parameters (the plugin's device sampling_params); with V41_SAMPLER=exact or audit and
# V41_SAMPLER_RECORD=1 every committed token of a setting is tallied against the exact law of its row
# (tt/v41/exact_sampler.tally_*: the committed stream's law, the match rule's claim)
GEN_SAMPLE = [
    tuple(float(x) for x in part.split(",")) for part in os.environ.get("V41_PP4_GEN_SAMPLE", "").split(";") if part
]
# V41_PP4_GEN_WAVE=1:
# the generator built with TT_V41_PP4_PREFILL_WAVE=1 (and TT_V41_PP4_PREFILL_LENGTHS; the round under
# TT_V41_PP4_SPEC_K) driven through the same requests twice, serially (``gen.wave_on = False``, the generator's
# default path) and as a wave, in one process: (a) one call of V41_PP4_GEN_WAVE_LENS prompts (distinct texts; a length
# not captured exercises the serial fallback inside a wave call), then V41_PP4_GEN_WAVE_STEPS uniform greedy steps of
# all of them; (b) one prompt alone (V41_PP4_GEN_WAVE_LONE tokens), its round run until V41_PP4_GEN_WAVE_ROUND tokens are
# committed (the drafter's rings loaded at the wave's stage-3 join). Every prompt's prefill logits must be
# bit-identical between the two, and every stream token for token. With V41_PP4_CHECK_CROSSING=1 every replica of
# both is checked as well.
WAVE = os.environ.get("V41_PP4_GEN_WAVE", "0") == "1"
WAVE_LENS = [int(v) for v in os.environ.get("V41_PP4_GEN_WAVE_LENS", "1031,1031,2055,8199,1500,1031").split(",")]
WAVE_STEPS = int(os.environ.get("V41_PP4_GEN_WAVE_STEPS", 8))
WAVE_LONE = int(os.environ.get("V41_PP4_GEN_WAVE_LONE", 8199))
WAVE_ROUND = int(os.environ.get("V41_PP4_GEN_WAVE_ROUND", 32))
# V41_PP4_GEN_TRACE_MB: the device's trace region a chip, MiB (512: the served catalog's)
TRACE_MB = int(os.environ.get("V41_PP4_GEN_TRACE_MB", 512))
_CAPTURES = {"n": 0}
# V41_PP4_GEN_GROUPS=1:
# the contract driver of the served overlap. The same script in a
# process with the generator's TT_V41_PP4_DECODE_GROUPS off (the serial ``_step`` of 32 slots) and in one with it on
# (the plugin's batch queue emulated: a decode call a group in turn, ``read_from_device=False``, the readback popped
# four deep, oldest first, and before a group is called again; a drain before each prefill call): V41_PP4_GEN_GROUPS_N
# (16) distinct prompts of V41_PP4_GEN_GROUPS_LEN (1028) tokens from the book (V41_PP4_GEN_GROUPS_LONG=n: the first
# one n tokens) in one prefill call, each decoded teacher-forced; the last four finish after V41_PP4_GEN_GROUPS_EARLY
# (6) tokens and are released (in reverse, so the serial path's last-freed slots are the groups' own), four new prompts
# arrive at that round's boundary in one prefill call, and everyone decodes to V41_PP4_GEN_GROUPS_STEPS (12) rounds.
# A SHA-1 of every request's fp32 logits at every decode step, and its argmax, go to V41_PP4_OUT; compare two runs
# with compare_groups.py. The groups arm's assignment is the plugin's: the least loaded at
# admission (ties to the lowest), given to the prefill call as ``decode_groups``.
GROUPS_RUN = os.environ.get("V41_PP4_GEN_GROUPS", "0") == "1"
GROUPS_N = int(os.environ.get("V41_PP4_GEN_GROUPS_N", 16))
GROUPS_LEN = int(os.environ.get("V41_PP4_GEN_GROUPS_LEN", 1028))
GROUPS_LONG = int(os.environ.get("V41_PP4_GEN_GROUPS_LONG", 0))
GROUPS_EARLY = int(os.environ.get("V41_PP4_GEN_GROUPS_EARLY", 6))
GROUPS_STEPS = int(os.environ.get("V41_PP4_GEN_GROUPS_STEPS", 12))
# V41_PP4_GEN_GROUPS_STRIDE=n (unset or 0: the prompts lie end
# to end as before): the i-th prompt starts at i x n tokens into the book, so 36 prompts of 65,539 tokens fit the
# book's 189,261 by overlapping (n under 3,533); every prompt is still distinct (its offset), and so are its
# continuation and its decode rows
GROUPS_STRIDE = int(os.environ.get("V41_PP4_GEN_GROUPS_STRIDE", 0))
GROUPS_DEPTH = 4
# With
# the generator's TT_V41_PP4_SAMPLE_ON_DEVICE=1 the driver's decode calls carry the plugin's device sampling_params
# (greedy, or V41_PP4_GEN_GROUPS_SAMPLE="k,p,T" for every request), the groups' readback is is_tokens=True, and the
# record keeps every request's token at every step (no logits SHA). With V41_SAMPLER_RECORD=1 each sampled row's exact
# law (ids, probabilities, support, uniform, token) is kept a step. On the host-logits arm (the sampler off)
# V41_PP4_GEN_GROUPS_TOP=n keeps every row's top-n fp32 logits (values, ids) for the deterministic bar, and
# V41_PP4_GEN_GROUPS_TAIL=1 every row's softmax mass outside its top-32 at temperature 1.
GROUPS_SAMPLE = (
    tuple(float(x) for x in os.environ["V41_PP4_GEN_GROUPS_SAMPLE"].split(","))
    if os.environ.get("V41_PP4_GEN_GROUPS_SAMPLE")
    else None
)
GROUPS_TOP = int(os.environ.get("V41_PP4_GEN_GROUPS_TOP", 0))
GROUPS_TAIL = os.environ.get("V41_PP4_GEN_GROUPS_TAIL", "0") == "1"


def _install_const_diag() -> None:
    """V41_PP4_GEN_DIAG_CONSTS: log every new split constant with the decode captures made before it, and keep its
    host value for the read-back."""
    from models.demos.deepseek_v3_d_p.tt.v41.indexer import TtV41Indexer
    from models.demos.deepseek_v3_d_p.tt.v41.spec_verify import TtV41VerifyDecoder

    if getattr(TtV41Indexer, "_diag_installed", False):
        return
    const, capture = TtV41Indexer._split_const, TtV41VerifyDecoder._capture_step

    def split_const(self, name, shape, fill):
        key = (name,) + tuple(shape)
        new = key not in self._split_consts
        out = const(self, name, shape, fill)
        if new:
            if not hasattr(self, "_diag_fills"):
                self._diag_fills = {}
            self._diag_fills[key] = fill()
            logger.info(
                f"pp4 generator diag consts: new split const layer {self.layer} {key} after "
                f"{_CAPTURES['n']} decode captures"
            )
        return out

    def capture_step(self, *a, **k):
        out = capture(self, *a, **k)
        _CAPTURES["n"] += 1
        logger.info(f"pp4 generator diag consts: decode capture {_CAPTURES['n']} ({self.last_variant})")
        return out

    TtV41Indexer._split_const = split_const
    TtV41VerifyDecoder._capture_step = capture_step
    TtV41Indexer._diag_installed = True


def _diag_consts(gen, when: str) -> dict:
    """V41_PP4_GEN_DIAG_CONSTS: the read-back -> {stage: (constants, mismatched)}."""
    import ttnn

    out = {}
    try:
        for s, stage in enumerate(gen.pipe.stages):
            n, bad = 0, []
            for block in stage.blocks:
                ix = getattr(getattr(block, "attn", None), "indexer", None)
                if ix is None:
                    continue
                fills = getattr(ix, "_diag_fills", {})
                for key, t in ix._split_consts.items():
                    want = fills.get(key)
                    for d, dt in enumerate(ttnn.get_device_tensors(t)):
                        n += 1
                        got = ttnn.to_torch(dt).to(torch.int64).flatten()
                        if want is None or not torch.equal(got, want.to(torch.int64).flatten()):
                            bad.append({"layer": ix.layer, "key": list(key), "chip": d, "got": got[:8].tolist()})
            dec = gen.decoders[s]
            for (rows, n_rows), t in getattr(dec, "_stack_idx", {}).items():
                want = torch.tensor([r for r in rows for _ in range(n_rows)], dtype=torch.int64)
                for d, dt in enumerate(ttnn.get_device_tensors(t)):
                    n += 1
                    got = ttnn.to_torch(dt).to(torch.int64).flatten()
                    if not torch.equal(got, want):
                        bad.append({"stack": [list(rows), n_rows], "chip": d, "got": got[:8].tolist()})
            out[s] = (n, len(bad))
            logger.info(
                f"pp4 generator diag consts {when}: stage {s} constants read {n}, mismatched {len(bad)}"
                + (f" first {bad[:6]}" if bad else "")
            )
    except Exception as e:  # a diagnosis never fails the run
        logger.warning(f"pp4 generator diag consts {when}: failed: {e!r}")
    return out


def _diag(gen, when: str) -> None:
    try:
        _diag_read(gen, when)
    except Exception as e:  # a diagnosis never fails the run
        logger.warning(f"pp4 generator diag {when}: failed: {e!r}")


def _diag_read(gen, when: str) -> None:
    import ttnn

    for s, stage in enumerate(gen.pipe.stages):
        mesh = stage.mesh_device
        cols = tuple(mesh.shape)[1]
        gates = [b.ffn.moe.gate for b in stage.blocks if hasattr(getattr(b, "ffn", None), "moe")]
        configs, bad = 0, []
        for g, gate in enumerate(gates):
            seq = gate.config.sp_dim
            for (n, side, start), t in gate._padding_config_cache.items():
                configs += 1
                for d, dt in enumerate(ttnn.get_device_tensors(t)):
                    got = [int(v) for v in ttnn.to_torch(dt).reshape(-1).tolist()]
                    r = d // cols
                    want = [min(seq, max(0, n - r * seq)), 0] if (side, start) == ("right", 0) else None
                    if want is not None and got != want:
                        bad.append({"gate": g, "isl": n, "chip": d, "want": want, "got": got[:8]})
        logger.info(
            f"pp4 generator diag {when}: stage {s} program_cache_entries {mesh.num_program_cache_entries()} "
            f"padding_configs {configs} over {len(gates)} gates, mismatched {len(bad)}"
            + (f" first {bad[:6]}" if bad else "")
        )


@pytest.mark.timeout(3 * 3600)
@pytest.mark.parametrize(
    "mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_MB * 1024 * 1024), indirect=True
)
def test_v41_pp4_generator(mesh_device, device_params):
    t0 = time.time()
    if DIAG_CONSTS:
        _install_const_diag()
    gen = DeepseekV41PP4ForCausalLM.initialize_vllm_model(None, mesh_device, SLOTS, MAX_SEQ)
    result = {
        "label": "PP4_GENERATOR_contract",
        "build_and_warmup_s": round(time.time() - t0, 1),
        "slots": SLOTS,
        "max_seq": MAX_SEQ,
    }
    if GROUPS_RUN:
        need = (GROUPS_N + 4) * (GROUPS_LEN + GROUPS_STEPS + 2) + GROUPS_LONG + 64
        if GROUPS_STRIDE:
            need = (GROUPS_N + 3) * GROUPS_STRIDE + max(GROUPS_LEN, GROUPS_LONG) + GROUPS_STEPS + 2 + 64
        _groups_contract(gen, orc.text_tokens(need)[0], result, mesh_device)
        return
    if WAVE:
        _wave(gen, orc.text_tokens(sum(WAVE_LENS) + WAVE_LONE + 64)[0], result, mesh_device)
        return
    text = orc.text_tokens(4096)[0]
    if SPEC and SPEC_ORDER:
        _spec_order(gen, text, result, mesh_device)
        return
    if SPEC:
        _spec(gen, text, result, mesh_device)
        return
    if SERIAL:
        _serial(gen, text, result, mesh_device)
        return
    lengths = {11: 1024, 12: 2049}  # request key (first block) -> prompt tokens
    try:
        width = max(lengths.values())
        tokens = torch.zeros(2, width, dtype=torch.int64)
        for b, n in enumerate(lengths.values()):
            tokens[b, :n] = text[:n]
        page_table = torch.tensor([[k, 0] for k in lengths], dtype=torch.int32)
        t0 = time.time()
        out = gen.prefill_forward(
            tokens, page_table, None, False, torch.tensor(list(lengths.values())), torch.zeros(2, dtype=torch.int64)
        )
        result["prefill_s"] = round(time.time() - t0, 2)
        nxt = {k: int(out[b, 0].argmax()) for b, k in enumerate(lengths)}
        result["prefill_next"] = nxt
        hits, steps = 0, []
        pos = dict(lengths)
        for t in range(STEPS):
            if t == STEPS // 2:  # request 11 finishes; request 13 takes its slot
                gen.release_request(11)
                del pos[11]
                n13 = 1025
                tk = torch.zeros(1, n13, dtype=torch.int64)
                tk[0] = text[:n13]
                gen.prefill_forward(tk, torch.tensor([[13, 0]]), None, False, torch.tensor([n13]), torch.zeros(1))
                pos[13] = n13
            keys = list(pos)
            toks = torch.tensor([[int(text[pos[k]])] for k in keys])
            pt = torch.tensor([[k, 0] for k in keys], dtype=torch.int32)
            t0 = time.time()
            logits = gen.decode_forward(toks, pt, None, torch.tensor([pos[k] for k in keys]))
            dt = time.time() - t0
            hit = sum(int(logits[b, 0].argmax()) == int(text[pos[k] + 1]) for b, k in enumerate(keys)) / len(keys)
            hits += hit
            steps.append({"t": t, "keys": keys, "s": round(dt, 4), "top1_share": hit})
            for k in keys:
                pos[k] += 1
            logger.info(f"pp4 generator step {t}: {steps[-1]}")
        result["steps"] = steps
        result["book_top1"] = round(hits / STEPS, 4)
        logger.info("V41_PP4_GENERATOR_RESULT " + json.dumps(result))
        if OUT:
            save_json(OUT, result)
        assert result["book_top1"] >= 0.9, result["book_top1"]
    except BaseException:
        logger.exception("test_v41_pp4_generator failed")
        raise
    finally:
        release_stages(mesh_device, gen.meshes)


def _serial(gen, text, result, mesh_device):
    """V41_PP4_GEN_SERIAL: request k (k = 0, 1, 2) of 300 + k tokens prefilled alone, decoded SERIAL steps, released."""
    try:
        hits, n_steps, reqs = 0, 0, []
        for k, key in enumerate((21, 22, 23)):
            n = SERIAL_LEN or 300 + k
            tk = torch.zeros(1, n, dtype=torch.int64)
            tk[0] = text[:n]
            if DIAG:
                _diag(gen, f"before request {key} prefill")
            t0 = time.time()
            logger.info(f"pp4 generator serial: request {key} prefill, set {gen.next_set}")
            gen.prefill_forward(tk, torch.tensor([[key, 0]]), None, False, torch.tensor([n]), torch.zeros(1))
            rec = {
                "key": key,
                "set": (gen.next_set - 1) % len(gen.prefill_sets),
                "prefill_s": round(time.time() - t0, 2),
            }
            logger.info(f"pp4 generator serial: request {key} prefilled in {rec['prefill_s']} s")
            if DIAG:
                _diag(gen, f"after request {key} prefill")
            pos, h, t0 = n, 0, time.time()
            for _ in range(SERIAL):
                toks = torch.tensor([[int(text[pos])]])
                logits = gen.decode_forward(
                    toks, torch.tensor([[key, 0]], dtype=torch.int32), None, torch.tensor([pos])
                )
                h += int(logits[0, 0].argmax()) == int(text[pos + 1])
                pos += 1
            rec.update({"decode_steps": SERIAL, "decode_s": round(time.time() - t0, 2), "top1": round(h / SERIAL, 4)})
            hits, n_steps = hits + h, n_steps + SERIAL
            gen.release_request(key)
            reqs.append(rec)
            logger.info(f"pp4 generator serial: {rec}")
        result.update({"serial": SERIAL, "requests": reqs, "book_top1": round(hits / n_steps, 4)})
        logger.info("V41_PP4_GENERATOR_RESULT " + json.dumps(result))
        if OUT:
            save_json(OUT, result)
        assert result["book_top1"] >= 0.9, result["book_top1"]
    except BaseException:
        logger.exception("test_v41_pp4_generator serial failed")
        raise
    finally:
        release_stages(mesh_device, gen.meshes)


class _Greedy:
    """The plugin's device ``sampling_params`` for ``rows`` greedy rows."""

    def __init__(self, rows: int):
        self.temperature, self.top_k, self.top_p = [0.0] * rows, [1] * rows, [0.0] * rows
        self.repetition_penalty = [1.0] * rows


class _Sampled(_Greedy):
    """The plugin's device ``sampling_params`` for ``rows`` rows sampled at (top_k, top_p, temperature)."""

    def __init__(self, rows: int, k: int, p: float, temperature: float):
        super().__init__(rows)
        self.temperature, self.top_k, self.top_p = [temperature] * rows, [k] * rows, [p] * rows


def _lone_tally(gen, tally) -> None:
    """V41_PP4_GEN_SAMPLE: the last decode_forward's committed rows of slot 0 (a round's rows 0 .. a, a plain step's
    row) into ``tally`` from stage 3's recorded draws."""
    from models.demos.deepseek_v3_d_p.tt.v41.exact_sampler import tally_committed

    d3 = gen.decoders[-1]
    draws = getattr(d3.sampler, "draws", None)
    if draws is None or not draws.record:
        return
    a = gen.last.get("accepted", 0) if gen.last.get("round") else 0
    tally_committed(tally, draws.last, [(0, row) for row in d3.rows[0][: a + 1]])


def _spec(gen, text, result, mesh_device):
    """V41_PP4_GEN_SPEC: the round through the plugin's contract (the module's switch)."""
    from models.demos.deepseek_v3_d_p.tt.v41.generator_vllm_pp4 import SPEC_K

    assert SPEC_K and gen.drafter is not None, "V41_PP4_GEN_SPEC needs TT_V41_PP4_SPEC_K"
    K = SPEC_K
    from models.demos.deepseek_v3_d_p.tt.v41.exact_sampler import new_tally, tally_chi2

    try:
        reqs, committed = [], {}
        runs = [(None, k, key) for k, key in enumerate((31, 32, 33))]
        for si, setting in enumerate(GEN_SAMPLE):
            runs += [(setting, k, 100 + 10 * si + k) for k in range(3)]
        tallies = {setting: new_tally() for setting in GEN_SAMPLE}
        for setting, k, key in runs:
            params = _Greedy(1) if setting is None else _Sampled(1, int(setting[0]), setting[1], setting[2])
            start, n = k * 1024, SPEC_LEN
            tk = torch.zeros(1, n, dtype=torch.int64)
            tk[0] = text[start : start + n]
            t0 = time.time()
            out = gen.prefill_forward(tk, torch.tensor([[key, 0]]), None, False, torch.tensor([n]), torch.zeros(1))
            stream, pos, drafts, steps = [int(out[0, 0].argmax())], n, [], []
            while len(stream) < SPEC + 1:
                toks = torch.full((1, 1 + K), -1, dtype=torch.int32)
                toks[0, 0] = stream[-1]
                for j, d in enumerate([] if SPEC_NODRAFT else drafts[:K]):
                    toks[0, 1 + j] = d
                t1 = time.time()
                got = gen.decode_forward(
                    toks,
                    torch.tensor([[key, 0]], dtype=torch.int32),
                    None,
                    torch.tensor([pos]),
                    sampling_params=params,
                )
                if setting is not None:
                    _lone_tally(gen, tallies[setting])
                emitted = [int(t) for t in got[0].tolist() if int(t) >= 0]
                assert 1 <= len(emitted) <= 1 + K, emitted
                drafts = gen.take_drafts().get(0, [])
                assert len(drafts) == K, drafts
                stream += emitted
                pos += len(emitted)
                steps.append({"s": round(time.time() - t1, 4), "emitted": len(emitted), **gen.last})
            gen.release_request(key)
            committed[str(key)] = stream
            dts = sorted(x["s"] for x in steps[4:]) or [0.0]
            reqs.append(
                {
                    "key": key,
                    "sample": list(setting) if setting is not None else None,
                    "prefill_s": round(t1 - t0, 2) if steps else None,
                    "steps": len(steps),
                    "tokens": len(stream) - 1,
                    "median_step_s": dts[len(dts) // 2],
                    "tokens_a_step": round((len(stream) - 1) / len(steps), 4),
                    "rounds": sum(1 for x in steps if x.get("round")),
                }
            )
            logger.info(f"pp4 generator spec: {reqs[-1]}")
        # two requests at once: the uniform plain step (no round, no drafts)
        lengths = {41: SPEC_LEN, 42: SPEC_LEN + 1}
        tk = torch.zeros(2, max(lengths.values()), dtype=torch.int64)
        for b, n in enumerate(lengths.values()):
            tk[b, :n] = text[3072 : 3072 + n]
        out = gen.prefill_forward(
            tk,
            torch.tensor([[k, 0] for k in lengths], dtype=torch.int32),
            None,
            False,
            torch.tensor(list(lengths.values())),
            torch.zeros(2, dtype=torch.int64),
        )
        streams = {k: [int(out[b, 0].argmax())] for b, k in enumerate(lengths)}
        pos = dict(lengths)
        for _ in range(8):
            keys = list(pos)
            toks = torch.full((2, 1 + K), -1, dtype=torch.int32)
            for b, k in enumerate(keys):
                toks[b, 0] = streams[k][-1]
            got = gen.decode_forward(
                toks,
                torch.tensor([[k, 0] for k in keys], dtype=torch.int32),
                None,
                torch.tensor([pos[k] for k in keys]),
                sampling_params=_Greedy(2),
            )
            assert gen.last["round"] is False and gen.take_drafts() == {0: [], 1: []}
            for b, k in enumerate(keys):
                emitted = [int(t) for t in got[b].tolist() if int(t) >= 0]
                assert len(emitted) == 1, emitted
                streams[k] += emitted
                pos[k] += 1
        for k in lengths:
            gen.release_request(k)
            committed[str(k)] = streams[k]
        result.update(
            {
                "label": "PP4_GENERATOR_spec",
                "spec_k": K,
                "nodraft": SPEC_NODRAFT,
                "requests": reqs,
                "committed": committed,
                "spec_stats": gen.spec_stats,
                "laws": {
                    ",".join(str(x) for x in setting): ({**t, **tally_chi2(t)} if t["n"] else None)
                    for setting, t in tallies.items()
                },
            }
        )
        logger.info("V41_PP4_GENERATOR_RESULT " + json.dumps({k: v for k, v in result.items() if k != "committed"}))
        if OUT:
            save_json(OUT, result)
    except BaseException:
        logger.exception("test_v41_pp4_generator spec failed")
        raise
    finally:
        release_stages(mesh_device, gen.meshes)


def _wave_call(gen, prompts: list, keys: list, steps: int) -> tuple[torch.Tensor, dict, dict]:
    """One prefill call of ``prompts`` (rows keyed ``keys``), then ``steps`` greedy decode steps of all of them
    through the plugin's contract (under the round a uniform step: one row each, no drafts), then released ->
    (the call's fp32 logits [rows, vocab], each key's stream: the prefill's token then one a step, a record)."""
    from models.demos.deepseek_v3_d_p.tt.v41.generator_vllm_pp4 import SAMPLE_ON_DEVICE, SPEC_K

    lens = [int(p.numel()) for p in prompts]
    tk = torch.zeros(len(prompts), max(lens), dtype=torch.int64)
    for b, p in enumerate(prompts):
        tk[b, : lens[b]] = p
    t0 = time.time()
    out = gen.prefill_forward(
        tk,
        torch.tensor([[k, 0] for k in keys], dtype=torch.int32),
        None,
        False,
        torch.tensor(lens),
        torch.zeros(len(prompts), dtype=torch.int64),
    )
    rec = {"prefill_s": round(time.time() - t0, 3), "prefill": dict(gen.last)}
    logits = out[:, 0].clone()
    streams = {k: [int(logits[b].argmax())] for b, k in enumerate(keys)}
    pos = dict(zip(keys, lens))
    for _ in range(steps):
        width = 1 + SPEC_K if SPEC_K else 1
        toks = torch.full((len(keys), width), -1, dtype=torch.int64 if not SPEC_K else torch.int32)
        for b, k in enumerate(keys):
            toks[b, 0] = streams[k][-1]
        kw = {"sampling_params": _Greedy(len(keys))} if SAMPLE_ON_DEVICE else {}
        got = gen.decode_forward(
            toks,
            torch.tensor([[k, 0] for k in keys], dtype=torch.int32),
            None,
            torch.tensor([pos[k] for k in keys]),
            **kw,
        )
        if SPEC_K:
            gen.take_drafts()
        for b, k in enumerate(keys):
            if not SAMPLE_ON_DEVICE:
                t = int(got[b, 0].argmax())
            elif got.dim() == 2:
                emitted = [int(t) for t in got[b].tolist() if int(t) >= 0]
                assert len(emitted) == 1, emitted
                t = emitted[0]
            else:
                t = int(got[b])
            streams[k].append(t)
            pos[k] += 1
    for k in keys:
        gen.release_request(k)
    return logits, streams, rec


def _wave(gen, text, result, mesh_device):
    """V41_PP4_GEN_WAVE: the serial path and the wave on the same requests (the module's switch)."""
    from models.demos.deepseek_v3_d_p.tt.v41.generator_vllm_pp4 import SPEC_K, WAVE_LENGTHS

    assert gen.wave is not None, "V41_PP4_GEN_WAVE needs TT_V41_PP4_PREFILL_WAVE=1"
    try:
        starts, a = [], 0
        for n in WAVE_LENS:
            starts.append(a)
            a += n
        prompts = [text[st : st + n].clone() for st, n in zip(starts, WAVE_LENS)]
        lone = text[a : a + WAVE_LONE].clone()
        keys = [51 + b for b in range(len(prompts))]
        covered = [gen.wave.covers(n) for n in WAVE_LENS]
        result.update(
            {
                "label": "PP4_GENERATOR_wave",
                "wave_lengths": WAVE_LENGTHS,
                "lens": WAVE_LENS,
                "covered": covered,
                "spec_k": SPEC_K,
                "geometries": sorted({g for (_, g) in gen.wave.controllers}),
                "trace_bytes": gen.wave.trace_bytes(),
            }
        )
        arms = {}
        for arm, on in (("serial", False), ("wave", True)):
            gen.wave_on = on
            logits, streams, rec = _wave_call(gen, prompts, keys, WAVE_STEPS)
            lone_stream, lone_rec = (None, None)
            if SPEC_K:
                lone_stream, lone_rec = _spec_lone(gen, 70, lone, WAVE_ROUND)
            arms[arm] = (logits, streams, lone_stream)
            result[arm] = {"call": rec, "lone": lone_rec}
            logger.info(f"pp4 generator wave: {arm}: {rec} lone {lone_rec}")
        (ls, ss, os_), (lw, sw, ow) = arms["serial"], arms["wave"]
        result["logits_bit_identical"] = [bool(torch.equal(ls[b], lw[b])) for b in range(len(prompts))]
        result["streams_identical"] = [ss[k] == sw[k] for k in keys]
        result["lone_identical"] = os_ == ow
        result["streams"] = {"serial": ss, "wave": sw, "lone_serial": os_, "lone_wave": ow}
        logger.info(
            "V41_PP4_GENERATOR_RESULT " + json.dumps({k: v for k, v in result.items() if k not in ("streams",)})
        )
        if OUT:
            save_json(OUT, result)
        assert all(result["logits_bit_identical"]), result["logits_bit_identical"]
        assert all(result["streams_identical"]), result["streams_identical"]
        assert result["lone_identical"], (os_, ow)
    except BaseException:
        logger.exception("test_v41_pp4_generator wave failed")
        raise
    finally:
        release_stages(mesh_device, gen.meshes)


def _spec_lone(gen, key: int, prompt: torch.Tensor, tokens: int) -> tuple[list[int], dict]:
    """One request alone through the plugin's round contract, greedy on the device, the drafts fed back, until
    ``tokens`` are committed -> (the committed stream, its first token the prefill's; a record)."""
    from models.demos.deepseek_v3_d_p.tt.v41.generator_vllm_pp4 import SPEC_K as K

    n = int(prompt.numel())
    t0 = time.time()
    out = gen.prefill_forward(
        prompt.view(1, n), torch.tensor([[key, 0]]), None, False, torch.tensor([n]), torch.zeros(1)
    )
    stream, pos, drafts, steps = [int(out[0, 0].argmax())], n, [], []
    while len(stream) < tokens + 1:
        toks = torch.full((1, 1 + K), -1, dtype=torch.int32)
        toks[0, 0] = stream[-1]
        for j, d in enumerate(drafts[:K]):
            toks[0, 1 + j] = d
        got = gen.decode_forward(
            toks, torch.tensor([[key, 0]], dtype=torch.int32), None, torch.tensor([pos]), sampling_params=_Greedy(1)
        )
        emitted = [int(t) for t in got[0].tolist() if int(t) >= 0]
        assert 1 <= len(emitted) <= 1 + K, emitted
        drafts = gen.take_drafts().get(0, [])
        assert len(drafts) == K, drafts
        stream += emitted
        pos += len(emitted)
        steps.append({"emitted": len(emitted), "round": bool(gen.last.get("round"))})
    gen.release_request(key)
    stream = stream[: tokens + 1]
    rec = {
        "key": key,
        "steps": len(steps),
        "rounds": sum(1 for x in steps if x["round"]),
        "tokens_a_step": round(sum(x["emitted"] for x in steps) / len(steps), 4),
        "s": round(time.time() - t0, 2),
    }
    logger.info(f"pp4 generator spec order: request {key} alone: {rec}")
    return stream, rec


def _spec_order(gen, text, result, mesh_device):
    """V41_PP4_GEN_SPEC_ORDER: A alone, two at once, A alone again, B alone; A again must commit A's tokens."""
    from models.demos.deepseek_v3_d_p.tt.v41.generator_vllm_pp4 import SPEC_K as K

    assert K and gen.drafter is not None, "V41_PP4_GEN_SPEC_ORDER needs TT_V41_PP4_SPEC_K"
    try:
        n = SPEC_LEN
        prompt_a = torch.as_tensor(text[0:n], dtype=torch.int64).clone()
        prompt_b = torch.as_tensor(text[1024 : 1024 + n], dtype=torch.int64).clone()
        diag = {}
        if DIAG_CONSTS:
            diag["after the warm-up"] = _diag_consts(gen, "after the warm-up")
        reqs, committed = [], {}
        a, rec = _spec_lone(gen, 51, prompt_a, SPEC)
        committed["A"], rec["as"] = a, "A"
        reqs.append(rec)
        if DIAG_CONSTS:
            diag["after A"] = _diag_consts(gen, "after A")
        # two requests at once: the uniform plain step
        lengths = {52: n, 53: n + 1}
        tk = torch.zeros(2, n + 1, dtype=torch.int64)
        for b, m in enumerate(lengths.values()):
            tk[b, :m] = text[3072 : 3072 + m]
        out = gen.prefill_forward(
            tk,
            torch.tensor([[k, 0] for k in lengths], dtype=torch.int32),
            None,
            False,
            torch.tensor(list(lengths.values())),
            torch.zeros(2, dtype=torch.int64),
        )
        streams = {k: [int(out[b, 0].argmax())] for b, k in enumerate(lengths)}
        pos = dict(lengths)
        for _ in range(8):
            keys = list(pos)
            toks = torch.full((2, 1 + K), -1, dtype=torch.int32)
            for b, k in enumerate(keys):
                toks[b, 0] = streams[k][-1]
            got = gen.decode_forward(
                toks,
                torch.tensor([[k, 0] for k in keys], dtype=torch.int32),
                None,
                torch.tensor([pos[k] for k in keys]),
                sampling_params=_Greedy(2),
            )
            assert gen.last["round"] is False
            gen.take_drafts()
            for b, k in enumerate(keys):
                streams[k] += [int(t) for t in got[b].tolist() if int(t) >= 0][:1]
                pos[k] += 1
        for k in lengths:
            gen.release_request(k)
            committed[f"multi{k}"] = streams[k]
        if DIAG_CONSTS:
            diag["after the multi-live step"] = _diag_consts(gen, "after the multi-live step")
        a2, rec = _spec_lone(gen, 54, prompt_a, SPEC)
        committed["A again"], rec["as"] = a2, "A again"
        reqs.append(rec)
        if DIAG_CONSTS:
            diag["after A again"] = _diag_consts(gen, "after A again")
        b_, rec = _spec_lone(gen, 55, prompt_b, SPEC)
        committed["B"], rec["as"] = b_, "B"
        reqs.append(rec)
        first_diff = next((i for i, (x, y) in enumerate(zip(a, a2)) if x != y), None)
        result.update(
            {
                "label": "PP4_GENERATOR_spec_order",
                "spec_k": K,
                "tokens": SPEC,
                "requests": reqs,
                "committed": committed,
                "a_again_equal": a == a2,
                "a_again_first_difference": first_diff,
                "diag_consts": {w: {str(s): v for s, v in d.items()} for w, d in diag.items()},
                "spec_stats": gen.spec_stats,
            }
        )
        logger.info("V41_PP4_GENERATOR_RESULT " + json.dumps({k: v for k, v in result.items() if k != "committed"}))
        if OUT:
            save_json(OUT, result)
        assert a == a2, f"A alone after a multi-live step differs from A alone first at committed token {first_diff}"
    except BaseException:
        logger.exception("test_v41_pp4_generator spec order failed")
        raise
    finally:
        release_stages(mesh_device, gen.meshes)


def _sha(t: torch.Tensor) -> str:
    import hashlib

    return hashlib.sha1(t.detach().to(torch.float32).contiguous().numpy().tobytes()).hexdigest()


def _groups_contract(gen, text, result, mesh_device):
    """V41_PP4_GEN_GROUPS: the served overlap's contract driver (the module's switch)."""
    from models.demos.deepseek_v3_d_p.tt.v41.generator_vllm_pp4 import SAMPLE_ON_DEVICE as SOD

    on = gen.dg is not None
    assert GROUPS_SAMPLE is None or SOD, "V41_PP4_GEN_GROUPS_SAMPLE needs TT_V41_PP4_SAMPLE_ON_DEVICE=1"
    assert not (SOD and (GROUPS_TOP or GROUPS_TAIL)), "TOP / TAIL read the logits: the host-logits arm only"
    try:
        n0 = GROUPS_N
        lens = [GROUPS_LONG if (GROUPS_LONG and i == 0) else GROUPS_LEN for i in range(n0)] + [GROUPS_LEN] * 4
        starts, a = [], 0
        for n in lens:
            starts.append(a)
            a += GROUPS_STRIDE if GROUPS_STRIDE else n + GROUPS_STEPS + 2
        prompts = {101 + i: text[st : st + n].clone() for i, (st, n) in enumerate(zip(starts, lens))}
        cont = {
            101 + i: text[st + n : st + n + GROUPS_STEPS + 2].clone() for i, (st, n) in enumerate(zip(starts, lens))
        }
        first = [101 + i for i in range(n0)]
        early = first[-4:]
        late = [101 + n0 + j for j in range(4)]
        steps_of = {k: GROUPS_STEPS for k in first}
        steps_of.update({k: GROUPS_EARLY for k in early})
        steps_of.update({k: GROUPS_STEPS - GROUPS_EARLY for k in late})
        load = [0] * GROUPS_DEPTH
        group = {}
        sha: dict = {k: [] for k in prompts}
        top: dict = {k: [] for k in prompts}
        done: dict = {k: 0 for k in prompts}  # decode steps read back
        sent: dict = {k: 0 for k in prompts}  # decode steps submitted
        rec = {"arm": "groups" if on else "serial", "lens": lens, "calls": 0, "pops": 0, "flush_note": None}
        rec["sampler"] = {
            "sample_on_device": SOD,
            "mode": os.environ.get("V41_SAMPLER", "kernel") if SOD else "host logits",
            "sample": GROUPS_SAMPLE,
            "seed": os.environ.get("V41_SAMPLE_SEED"),
        }
        draws: dict = {k: [] for k in prompts}  # V41_SAMPLER_RECORD: key -> each step's exact law of its row
        tops: dict = {k: [] for k in prompts}  # V41_PP4_GEN_GROUPS_TOP: key -> each step's top-n (values, ids)
        tails: list = []  # V41_PP4_GEN_GROUPS_TAIL: every row's mass outside its top-32 at temperature 1

        def params_for(n):
            if not SOD:
                return {}
            if GROUPS_SAMPLE is None:
                return {"sampling_params": _Greedy(n)}
            k_, p_, t_ = GROUPS_SAMPLE
            return {"sampling_params": _Sampled(n, int(k_), p_, t_)}

        def stage3_of(k):
            if on:
                m, slot = gen.gk[k]
                return gen.dg.groups[m][-1], slot
            return gen.decoders[-1], gen.slots[k]

        def keep_draws(keys):
            for k in keys:
                d3, slot = stage3_of(k)
                ex = getattr(getattr(d3, "sampler", None), "draws", None)
                if ex is None or not ex.record:
                    continue
                row = tuple(divmod(slot, d3.users))
                got = [x for x in ex.last if tuple(x["row"]) == row]
                draws[k].append(
                    {kk: got[0][kk] for kk in ("ids", "probs", "support", "u", "token", "exact_token")} if got else None
                )

        def prefill(keys):
            for k in keys:
                g = min(range(GROUPS_DEPTH), key=lambda m: (load[m], m))
                group[k], load[g] = g, load[g] + 1
            ns = [int(prompts[k].numel()) for k in keys]
            tk = torch.zeros(len(keys), max(ns), dtype=torch.int64)
            for b, k in enumerate(keys):
                tk[b, : ns[b]] = prompts[k]
            kw = {"decode_groups": [group[k] for k in keys]} if on else {}
            gen.prefill_forward(
                tk,
                torch.tensor([[k, 0] for k in keys], dtype=torch.int32),
                None,
                False,
                torch.tensor(ns),
                torch.zeros(len(keys), dtype=torch.int64),
                **kw,
            )

        def feed(keys):
            toks = torch.tensor([[int(cont[k][sent[k]])] for k in keys])
            pos = torch.tensor([int(prompts[k].numel()) + sent[k] for k in keys])
            return toks, torch.tensor([[k, 0] for k in keys], dtype=torch.int32), pos

        def record(keys, logits):
            if SOD:  # ids [B]: the device sampler's tokens
                keep_draws(keys)
                for b, k in enumerate(keys):
                    sha[k].append(None)
                    top[k].append(int(logits[b]))
                    done[k] += 1
                return
            for b, k in enumerate(keys):
                row = logits[b, 0]
                sha[k].append(_sha(row))
                top[k].append(int(row.argmax()))
                if GROUPS_TOP:
                    v64 = row.to(torch.float64)
                    order = torch.argsort(-v64, stable=True)[:GROUPS_TOP]  # (-value, id): ties to the lowest id
                    tops[k].append([[float(row[i]) for i in order.tolist()], order.tolist()])
                if GROUPS_TAIL:
                    q = torch.softmax(row.to(torch.float64), dim=-1)
                    tails.append(float(1.0 - torch.topk(q, 32).values.sum()))
                done[k] += 1

        def release_finished(order):
            for k in order:
                if k in group and done[k] == steps_of[k]:
                    gen.release_request(k)
                    load[group.pop(k)] -= 1

        queue: deque = deque()  # (ticket, keys) oldest first

        def pop():
            ticket, keys = queue.popleft()
            record(keys, gen.process_decode_output_host(ticket, is_tokens=SOD))
            rec["pops"] += 1

        def call_group(m):
            keys = [k for k in group if group[k] == m and sent[k] < steps_of[k]]
            if not keys:
                return
            while any(k in kk for _, kk in queue for k in keys):  # the group's last call not read back: the engine pops
                pop()
            toks, pt, pos = feed(keys)
            ticket = gen.decode_forward(toks, pt, None, pos, read_from_device=False, **params_for(len(keys)))
            out, events = gen.read_decode_output(ticket, async_read=True)
            assert events is None
            for k in keys:
                sent[k] += 1
            queue.append((out, keys))
            rec["calls"] += 1
            while len(queue) >= GROUPS_DEPTH:
                pop()

        def drain():
            while queue:
                pop()

        def round_():
            if on:
                for m in range(GROUPS_DEPTH):
                    call_group(m)
            else:
                keys = [k for k in group if sent[k] < steps_of[k]]
                toks, pt, pos = feed(keys)
                record(keys, gen.decode_forward(toks, pt, None, pos, **params_for(len(keys))))
                for k in keys:
                    sent[k] += 1
                rec["calls"] += 1

        t0 = time.time()
        prefill(first)
        for r in range(GROUPS_STEPS):
            if r == GROUPS_EARLY:  # the early four finished: released in reverse, then the four arrivals, one call
                drain()
                release_finished(list(reversed(early)))
                prefill(late)
            round_()
        drain()
        release_finished(list(prompts))
        rec["s"] = round(time.time() - t0, 2)
        hits = sum(top[k][t] == int(cont[k][t + 1]) for k in prompts for t in range(len(top[k])))
        total = sum(len(top[k]) for k in prompts)
        assert all(len(sha[k]) == steps_of[k] for k in prompts), {k: len(v) for k, v in sha.items()}
        result.update(
            {
                "groups": rec,
                "group_of": None,
                "sha": {str(k): v for k, v in sha.items()},
                "argmax": {str(k): v for k, v in top.items()},
                "book_top1": round(hits / total, 4),
                "decode_groups_counts": dict(gen.dg.counts) if on else None,
            }
        )
        if any(draws.values()):
            result["draws"] = {str(k): v for k, v in draws.items()}
        if GROUPS_TOP:
            result["top"] = {str(k): v for k, v in tops.items()}
        if tails:
            st = sorted(tails)
            result["tail"] = {
                "rows": len(st),
                "median": st[len(st) // 2],
                "p99": st[min(len(st) - 1, int(0.99 * len(st)))],
                "max": st[-1],
                "frac_over_1e-3": sum(t > 1e-3 for t in st) / len(st),
                "frac_over_1e-2": sum(t > 1e-2 for t in st) / len(st),
                "all": st,
            }
        if SOD:
            sd = gen.dg.groups[0][-1].sampler if on else gen.decoders[-1].sampler
            ex = [g[-1].sampler.draws for g in gen.dg.groups] if on else [sd.draws]
            if all(e is not None for e in ex):
                result["greedy_stats"] = {
                    "rows": sum(e.greedy_stats["rows"] for e in ex),
                    "kernel_differs": sum(e.greedy_stats["kernel_differs"] for e in ex),
                }
        if on:
            gen.dg.summary()
        logger.info(
            "V41_PP4_GENERATOR_RESULT "
            + json.dumps(
                {
                    k: ({kk: vv for kk, vv in v.items() if kk != "all"} if k == "tail" else v)
                    for k, v in result.items()
                    if k not in ("sha", "argmax", "draws", "top")
                }
            )
        )
        if OUT:
            save_json(OUT, result)
        assert GROUPS_SAMPLE is not None or result["book_top1"] >= 0.8, result["book_top1"]  # a sampled run: no bar
    except BaseException:
        logger.exception("test_v41_pp4_generator groups failed")
        raise
    finally:
        release_stages(mesh_device, gen.meshes)
