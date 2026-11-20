# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/v41/generator_vllm_pp4.DeepseekV41PP4ForCausalLM driven through the plugin's contract, without vLLM.

``initialize_vllm_model`` on the (4,8) parent (carves the four stages, builds, warms up), then three requests the
way the plugin issues them: ``prefill_forward`` of two prompts in one call (rows keyed by their first block), a
``decode_forward`` round of both, ``release_request`` of one, a third request reusing its slot, and decode steps
teacher-forced on the text. Judged by ``book_top1`` over the decoded steps (>= 0.9).

``V41_PP4_GEN_STEPS`` (16), ``V41_PP4_GEN_SLOTS`` (max_batch_size, 32), ``V41_PP4_GEN_MAX_SEQ`` (the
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
