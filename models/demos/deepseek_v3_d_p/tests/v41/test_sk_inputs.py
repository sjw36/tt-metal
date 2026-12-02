# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The exactness probe of ``V41_SK_INPUTS`` (tt/v41/sk_inputs.py).

On one stage's (2, 4) submesh, for steps whose 2 x ``users`` slots sit at chosen positions (distinct per row: the
harness's prompts all have one length, so its rows never differ in position), some slots idle:

* the reference: ``TtV41BatchDecoder._host_inputs`` itself with the switch off (on a stub carrying the attributes
  it reads), each host tensor copied to the device as ``_stage`` does;
* the on arm: the same method with ``rope,page``, its page copied the same way, then ``sk_inputs.Inputs`` (what the
  traced step reads: the gathered RoPE rows, the page's rows, a ratio's ``visible`` derived on first read);
* ``V41_DECODE_HOST_INPUTS=one`` and ``packed`` (``StepPacker``), unpacked as their ``_forward`` does: the known
  problem (``one`` moves greedy tokens on the served groups, never in the harness).

Every derived tensor is compared with the reference's word for word on every chip (shape, layout and dtype too).
Then the on arm's device cost: the ``Inputs`` construction traced and replayed.
"""

import json
import os
import random
import types
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as cfg
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.test_sk_chain import _trace_us
from models.demos.deepseek_v3_d_p.tt.v41 import sk_inputs
from models.demos.deepseek_v3_d_p.tt.v41.batch_decode import StepPacker, TtV41BatchDecoder
from models.demos.deepseek_v3_d_p.tt.v41.decode import TtV41Decoder
from models.demos.deepseek_v3_d_p.tt.v41.pool import RING, V41DecodePool
from models.demos.deepseek_v3_d_p.tt.v41.rope import RopeTables

MAX_SEQ = int(os.environ.get("V41_SKI_MAX_SEQ", "66560"))
USERS = int(os.environ.get("V41_SKI_USERS", "16"))
ROWS = sk_inputs.ROWS


def _stub(sub, sk: frozenset, mode: str = ""):
    sp, tp = tuple(sub.shape)
    pool = SimpleNamespace(mesh_device=sub, sp=sp, tp=tp, step=0, max_seq_len=MAX_SEQ)
    pool.per_rank = types.MethodType(V41DecodePool.per_rank, pool)
    dec = SimpleNamespace(
        config=cfg, sp=sp, users=USERS, pool=pool, slots={}, c1=False, c1_index=False, sample_on_device=False,
        iota={1: None, 2: None}, single_query=False, model=SimpleNamespace(engram={}), sk_inputs=sk,
        input_timing=False, mesh_device=sub, packer=StepPacker(pool, sp, mode) if mode else None,
        rope_tables=RopeTables(cfg, MAX_SEQ) if mode else None,
    )  # fmt: skip
    dec._tick = lambda prefix: (lambda name: None)
    dec._replicated = types.MethodType(TtV41Decoder._replicated, dec)
    return dec


def _to_device(inputs: dict, sub) -> dict:
    return {
        k: tuple(ttnn.to_device(t, sub) for t in v) if isinstance(v, tuple) else ttnn.to_device(v, sub)
        for k, v in inputs.items()
    }


def _words(t) -> list[torch.Tensor]:
    """Each chip's tensor as raw words (bf16 as int16, fp32 and the 32-bit ints as int32)."""
    out = []
    for d in ttnn.get_device_tensors(t):
        h = ttnn.to_torch(d)
        out.append(h.contiguous().view(torch.int16 if h.dtype == torch.bfloat16 else torch.int32))
    return out


def _compare(ref, got) -> dict:
    form = lambda t: (tuple(t.shape), str(t.layout), str(t.dtype))
    if form(ref) != form(got):
        return {"form": [form(ref), form(got)], "bad": 1}
    bad_chips, bad_words = 0, 0
    for a, b in zip(_words(ref), _words(got)):
        n = int((a != b).sum())
        bad_chips += n > 0
        bad_words += n
    return {"bad": bad_chips, "words": bad_words}


def _steps(seed=11):
    """(step, slot -> position, live slots) for each probe step: every position class, distinct per row."""
    n, top = 2 * USERS, MAX_SEQ - 1
    classes = {
        "low": list(range(0, n)),
        "ratio2": [1, 2, 3, 4, 5, 6, 7, 8, 1023, 1024, 1025, 1026, 4095, 4096, 4097, 4098],
        "chunk": [5118, 5119, 5120, 5121, 10238, 10239, 10240, 10241, 20479, 20480, 40959, 40960],
        "ring": [126, 127, 128, 129, 255, 256, 257, 383, 384, 511, 512, 513],
        "64k": [65534, 65535, 65536, 65537, 65538, 65539, 65540, 65541],
        "max": [top - 5, top - 4, top - 3, top - 2, top - 1, top],
    }
    rnd = random.Random(seed)
    out = []
    steps = [0, 1, RING - 1, RING, RING + 1, 2 * RING - 1, 65539, 1_000_003]
    for i, step in enumerate(steps):
        name = list(classes)[i % len(classes)]
        pool = [p for p in classes[name] if p <= top] + [rnd.randrange(0, top + 1) for _ in range(n)]
        pos = rnd.sample(pool, n)
        live = set(range(n)) if i % 2 == 0 else set(rnd.sample(range(n), n - 5))
        out.append((f"{name}@{step}", step, dict(enumerate(pos)), live))
    # the largest position the pool allows on every row, and every row at a ratio boundary at once
    out.append(("all-max", 7, {s: top for s in range(n)}, set(range(n))))
    out.append(("all-odd", 9, {s: 2 * s + 1 for s in range(n)}, set(range(n))))
    return out


@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
def test_sk_inputs(mesh_device, device_params):
    sub = mesh_device.create_submesh(ttnn.MeshShape(2, 4), ttnn.MeshCoordinate(0, 0))
    sk = sk_inputs.switch("rope,page")
    ref_dec, on_dec = _stub(sub, frozenset()), _stub(sub, sk)
    arms = {"one": _stub(sub, frozenset(), "one"), "packed": _stub(sub, frozenset(), "packed")}
    tables = sk_inputs.device_tables(sub, cfg, MAX_SEQ)
    keys = ["rope0", "ropec", "ropeg", "token", "ring"] + [f"{k}{r}" for r in (1, 2) for k in ("newest", "comp")]
    result = {"max_seq": MAX_SEQ, "users": USERS, "steps": [], "bad": {}}
    for name, step, positions, live in _steps():
        tokens = {s: 1000 + 7 * s for s in sorted(live)}
        for d in [ref_dec, on_dec] + list(arms.values()):
            d.pool.step = step
            d.slots = {s: SimpleNamespace(position=p) for s, p in positions.items()}
        ref = _to_device(TtV41BatchDecoder._host_inputs(ref_dec, tokens), sub)
        on = _to_device(TtV41BatchDecoder._host_inputs(on_dec, tokens), sub)
        assert set(on) == {sk_inputs.PAGE}, sorted(on)
        got = sk_inputs.Inputs(on, on[sk_inputs.PAGE], sk, on_dec.iota, tables)
        entry = {"case": name, "step": step, "live": len(live)}
        for arm, d in [("sk", None)] + list(arms.items()):
            view = got if d is None else d.packer.unpack(_to_device(TtV41BatchDecoder._host_inputs(d, tokens), sub))
            for k in keys + (["visible1", "visible2"] if d is None else []):
                if arm != "sk" and k == "token":
                    view[k] = ttnn.reshape(view[k], (1, 1, ROWS))  # as _forward reshapes the packed token
                a, b = (ref[k], view[k]) if not isinstance(ref[k], tuple) else (ref[k], view[k])
                pairs = list(zip(a, b)) if isinstance(a, tuple) else [(a, b)]
                for j, (x, y) in enumerate(pairs):
                    c = _compare(x, y)
                    tag = f"{arm}.{k}" + (f".{'cos' if j == 0 else 'sin'}" if len(pairs) > 1 else "")
                    entry[tag] = c
                    if c["bad"]:
                        result["bad"].setdefault(tag, []).append(name)
        result["steps"].append(entry)
        logger.info(f"V41_SKI_STEP {json.dumps(entry)}")

    def run_on():
        g = sk_inputs.Inputs(on, on[sk_inputs.PAGE], sk, on_dec.iota, tables)
        keep = g["rope0"][0]
        for k, v in list(g.items()):
            for t in v if isinstance(v, tuple) else (v,):
                if k in on or t is keep:
                    continue
                ttnn.deallocate(t)
        return keep

    result["inputs_us"] = _trace_us(sub, run_on, 10, 20)
    logger.info(f"V41_SKI_RESULT {json.dumps({k: v for k, v in result.items() if k != 'steps'})}")
    out = os.environ.get("V41_SKI_OUT")
    if out:
        json.dump(result, open(out, "w"), indent=1)
    assert not [k for k in result["bad"] if k.startswith("sk.")], result["bad"]
