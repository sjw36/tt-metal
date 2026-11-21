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
    "mesh_device, device_params", galaxy_meshes(trace_region_size=512 * 1024 * 1024), indirect=True
)
def test_v41_pp4_generator(mesh_device, device_params):
    t0 = time.time()
    gen = DeepseekV41PP4ForCausalLM.initialize_vllm_model(None, mesh_device, SLOTS, MAX_SEQ)
    result = {
        "label": "PP4_GENERATOR_contract",
        "build_and_warmup_s": round(time.time() - t0, 1),
        "slots": SLOTS,
        "max_seq": MAX_SEQ,
    }
    text = orc.text_tokens(4096)[0]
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


def _spec(gen, text, result, mesh_device):
    """V41_PP4_GEN_SPEC: the round through the plugin's contract (the module's switch)."""
    from models.demos.deepseek_v3_d_p.tt.v41.generator_vllm_pp4 import SPEC_K

    assert SPEC_K and gen.drafter is not None, "V41_PP4_GEN_SPEC needs TT_V41_PP4_SPEC_K"
    K = SPEC_K
    try:
        reqs, committed = [], {}
        for k, key in enumerate((31, 32, 33)):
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
                    sampling_params=_Greedy(1),
                )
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
