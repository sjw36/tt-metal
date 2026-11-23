# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The exact sampler's host half: every sampled row drawn from ``spec_sample.served_probs``' law over the
row's fp32 candidates, vectorized in float64.

``ttnn.sampling`` (the device kernel ``DeviceSampler`` ends in) draws from a law a few percent off that softmax: the
candidates are typecast to bf16, ``p`` and ``1 / T`` arrive as bf16, the exp is Schraudolph's approximation with a
stochastically rounded 16-bit exponent, the probabilities are bf16, and the uniform is bf16 times 0.998
(``kernel_law.py``). Under ``V41_SAMPLER=exact`` the step keeps the kernel (an argmax row's id
is the kernel's, bit for bit) and adds each TP chip's fp32 top-32 of its logits (``ttnn.topk`` on fp32 keeps the
values' bits), gathered into each row's 128 candidates; the read brings them to the host with the kernel's ids, and a
row with sampling parameters (temperature > 0) takes the draw below instead of the kernel's:

* the row's top-32 of the 128 by (-value, id): the global top-32 of the row, ties to the lowest id;
* the top-k (k in 1..32, none -> 32), ``value / T``, the softmax over the kept candidates;
* the nucleus: the shortest prefix whose cumulative probability **exceeds** ``p`` (all ``k`` if none does),
  renormalised;
* one uniform ``u`` in [0, 1) a row (float64, a torch generator seeded by ``V41_SAMPLE_SEED`` or at random), the token
  the first whose cumulative probability exceeds ``u`` (the last of the nucleus if rounding leaves ``u`` above).

These are ``served_probs`` and ``draw`` of ``tests/v41/spec_sample.py`` step
for step, so the round's match rule commits this law. ``V41_SAMPLER=audit`` (tests)
runs the same graph and read but returns the kernel's ids on every row, and records the exact law beside the kernel's
draw: the control's law on the model's own logits.

A later design adds two
rules for the served decode groups, both under ``exact`` only (``audit`` keeps the kernel's ids everywhere):

* a row without sampling parameters (greedy, temperature 0) takes the **fp32 top-1 of its 128 candidates, the lowest
  id among equal values**: each chip's candidates are its shard's fp32 top-32 with ties lowest index first, so this
  is ``torch.argmax`` of the row's fp32 logits, the host sampler's greedy token (the kernel's id is its bf16 argmax,
  which differs where two logits share a bf16 value). ``V41_SAMPLER_GREEDY=kernel`` keeps the kernel's id instead;
* a sampled row may carry its own ``torch.Generator`` (``set_rows(rows, gens)``: the generator's per-request
  generator), from which its uniform is drawn, one a step; rows without one draw from the sampler's generator in
  (rank, row) order as before. A per-request generator makes the draws independent of the slot, the group and the
  pool layout, so the serial path and the decode groups draw the same stream."""

from __future__ import annotations

import os
import time

import torch

MODE = os.environ.get("V41_SAMPLER", "kernel")
assert MODE in ("kernel", "exact", "audit"), f"V41_SAMPLER={MODE}: kernel, exact or audit"
CANDIDATES = 32  # the served law's top-32 of the gathered top-128
TOPK_MAX = 32  # the generator clamps the request's top_k to it; 0 / none -> 32
GATHERED = 128  # four TP chips' top-32
PACKED = 2 * GATHERED + 32  # the read's tile row: 128 values, 128 ids, the kernel's 32 ids (fp32, exact under 2^24)
GREEDY = os.environ.get("V41_SAMPLER_GREEDY", "fp32")  # a greedy row's id under exact: fp32 (the top-1) or kernel
assert GREEDY in ("fp32", "kernel"), f"V41_SAMPLER_GREEDY={GREEDY}: fp32 or kernel"


def fp32_top1(values: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """``values`` / ``ids`` ``[..., W]`` (a row's candidates, any order) -> ``[...]`` int64: the id of the largest
    value, the lowest id among equal values (``torch.argmax`` of the full row when the candidates hold its top-1)."""
    top = values.max(dim=-1, keepdim=True).values
    big = torch.full_like(ids, torch.iinfo(torch.int64).max)
    return torch.where(values == top, ids, big).min(dim=-1).values


def exact_probs(values: torch.Tensor, ids: torch.Tensor, k: torch.Tensor, p: torch.Tensor, temperature: torch.Tensor):
    """``values`` / ``ids`` ``[n, W]`` (W >= 32: a row's candidates, any order), ``k`` ``[n]`` (0 or less: none),
    ``p`` and ``temperature`` ``[n]`` (temperature > 0) -> (probs ``[n, 32]`` float64 over the row's top-32 in the
    law's order, zero past the nucleus; their ids ``[n, 32]`` int64; the nucleus size ``[n]``)."""
    v = values.to(torch.float64)
    i = ids.to(torch.int64)
    by_id = torch.argsort(i, dim=-1, stable=True)
    v, i = torch.gather(v, 1, by_id), torch.gather(i, 1, by_id)
    by_value = torch.argsort(-v, dim=-1, stable=True)[:, :CANDIDATES]  # (-value, id)
    v, i = torch.gather(v, 1, by_value), torch.gather(i, 1, by_value)
    n = v.shape[0]
    k = k.to(torch.int64)
    k = torch.where(k <= 0, torch.full_like(k, TOPK_MAX), k.clamp(1, TOPK_MAX))
    col = torch.arange(CANDIDATES).view(1, -1)
    in_k = col < k.view(-1, 1)
    scaled = v / temperature.to(torch.float64).view(-1, 1)
    w = torch.where(in_k, torch.exp(scaled - scaled[:, :1]), torch.zeros_like(scaled))  # the max is the first
    probs = w / w.sum(dim=-1, keepdim=True)
    cum = torch.cumsum(probs, dim=-1)
    over = (cum > p.to(torch.float64).view(-1, 1)) & in_k
    first = torch.argmax(over.to(torch.int64), dim=-1)
    nucleus = torch.where(over.any(dim=-1), first + 1, k)
    kept = col < nucleus.view(-1, 1)
    probs = torch.where(kept, probs, torch.zeros_like(probs))
    probs = probs / probs.sum(dim=-1, keepdim=True)
    assert probs.shape == (n, CANDIDATES)
    return probs, i, nucleus


def exact_draw_np(values, ids, k, p, temperature, u):
    """``exact_probs`` and ``exact_draw`` in numpy (the host draw of the step: no torch thread pool on tensors of a
    few rows; 0.065 ms for 4 rows against 0.18, equal to the torch form to 2e-16 and token for token):
    arrays ``[n, W]`` / ``[n]`` -> (tokens ``[n]``, probs ``[n, 32]``, ids ``[n, 32]``, nucleus ``[n]``)."""
    import numpy as np

    v = np.asarray(values, dtype=np.float64)
    i = np.asarray(ids, dtype=np.int64)
    by_id = np.argsort(i, axis=-1, kind="stable")
    v, i = np.take_along_axis(v, by_id, 1), np.take_along_axis(i, by_id, 1)
    by_value = np.argsort(-v, axis=-1, kind="stable")[:, :CANDIDATES]
    v, i = np.take_along_axis(v, by_value, 1), np.take_along_axis(i, by_value, 1)
    k = np.asarray(k, dtype=np.int64)
    k = np.where(k <= 0, TOPK_MAX, np.clip(k, 1, TOPK_MAX))
    col = np.arange(CANDIDATES)[None, :]
    in_k = col < k[:, None]
    scaled = v / np.asarray(temperature, dtype=np.float64)[:, None]
    w = np.where(in_k, np.exp(scaled - scaled[:, :1]), 0.0)
    probs = w / w.sum(-1, keepdims=True)
    over = (np.cumsum(probs, -1) > np.asarray(p, dtype=np.float64)[:, None]) & in_k
    nucleus = np.where(over.any(-1), over.argmax(-1) + 1, k)
    probs = np.where(col < nucleus[:, None], probs, 0.0)
    probs = probs / probs.sum(-1, keepdims=True)
    hit = np.cumsum(probs, -1) > np.asarray(u, dtype=np.float64)[:, None]
    c = np.where(hit.any(-1), hit.argmax(-1), nucleus - 1)
    return i[np.arange(len(c)), c], probs, i, nucleus


def exact_draw(probs: torch.Tensor, nucleus: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """``exact_probs``' probabilities and nucleus, ``u`` ``[n]`` in [0, 1) -> the drawn column ``[n]``: the first
    whose cumulative probability exceeds ``u``, the nucleus' last if none does (``spec_sample.draw``)."""
    cum = torch.cumsum(probs, dim=-1)
    over = cum > u.to(torch.float64).view(-1, 1)
    first = torch.argmax(over.to(torch.int64), dim=-1)
    return torch.where(over.any(dim=-1), first, nucleus - 1)


# V41_SAMPLER_TALLY=<path> (the served law audit): every sampled row a process draws (the plain
# decode commits every one) is tallied against its exact law, over all the process's samplers, and the tally with its
# chi-square written to <path> every TALLY_EVERY draws and at exit (it implies V41_SAMPLER_RECORD=1)
TALLY_PATH = os.environ.get("V41_SAMPLER_TALLY")
TALLY_EVERY = 256
_TALLY: dict = {"tally": None, "calls": 0}


def _tally_dump() -> None:
    import json

    t = _TALLY["tally"]
    if TALLY_PATH and t is not None and t["n"]:
        with open(TALLY_PATH, "w") as f:
            json.dump({"mode": MODE, **t, **tally_chi2(t)}, f)


if TALLY_PATH:
    import atexit

    atexit.register(_tally_dump)


class ExactDraws:
    """The host half of a ``DeviceSampler`` under ``V41_SAMPLER=exact`` (or ``audit``): the step's sampled rows
    (``set_rows`` before the read), one uniform a row from its own generator, the draw on the read candidates."""

    def __init__(self, seed: int = 0, audit: bool = False):
        self.gen = torch.Generator()
        self.gen.manual_seed(int(seed) if seed else int(torch.randint(1, 2**62, (1,)).item()))
        self.audit = audit
        self.rows: dict[tuple[int, int], tuple[int, float, float]] = {}
        self.gens: dict = (
            {}
        )  # (rank, tile row) -> a torch.Generator of the row's request (set_rows), else the sampler's
        self.greedy_rows: set = set()  # (rank, tile row) of the step's greedy rows (set_rows' ``greedy``)
        self.greedy_stats = {"rows": 0, "kernel_differs": 0}  # greedy rows read, and how often the kernel's id differs
        self.record = os.environ.get("V41_SAMPLER_RECORD", "0") == "1" or bool(TALLY_PATH)  # keep every draw's law
        self.last: list[dict] = []
        self.last_s = 0.0

    def set_rows(self, rows: dict, gens: dict | None = None, greedy=None) -> None:
        """``rows``: (rank, tile row) -> (k, p, temperature) of the step's sampled rows (temperature > 0); ``gens``:
        (rank, tile row) -> the torch.Generator a sampled row draws its uniform from (others: the sampler's);
        ``greedy``: the (rank, tile row) of the step's greedy rows (counted in ``greedy_stats``). Every row not
        sampled takes the fp32 top-1 of its candidates (``V41_SAMPLER_GREEDY=kernel``: the kernel's id)."""
        self.rows = dict(rows)
        self.gens = dict(gens or {})
        self.greedy_rows = set(greedy or ())

    def draw(self, values: torch.Tensor, ids: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        """``values`` / ``ids`` ``[sp, ROWS, 128]`` (the read candidates), ``kernel`` ``[sp, ROWS]`` (the kernel's ids)
        -> ``[sp, ROWS]`` int64: the kernel's ids with every sampled row's exact draw in its place (``audit``: the
        kernel's ids everywhere, the law recorded beside them)."""
        t0 = time.perf_counter()
        out = kernel.clone()
        if not self.audit and GREEDY == "fp32":
            top1 = fp32_top1(values, ids)
            out = torch.where(
                top1 == torch.iinfo(torch.int64).max, kernel, top1
            )  # a row with no finite value: the kernel's
        if self.greedy_rows:
            r_, u_ = zip(*sorted(self.greedy_rows), strict=True)
            r_, u_ = torch.tensor(r_), torch.tensor(u_)
            self.greedy_stats["rows"] += len(r_)
            self.greedy_stats["kernel_differs"] += int((fp32_top1(values[r_, u_], ids[r_, u_]) != kernel[r_, u_]).sum())
        self.last = []
        if self.rows:
            keys = sorted(self.rows)
            r = torch.tensor([a for a, _ in keys])
            u_ = torch.tensor([b for _, b in keys])
            k = torch.tensor([self.rows[key][0] for key in keys], dtype=torch.int64)
            p = torch.tensor([self.rows[key][1] for key in keys], dtype=torch.float64)
            t = torch.tensor([self.rows[key][2] for key in keys], dtype=torch.float64)
            own = [key for key in keys if key in self.gens]
            shared = iter(torch.rand(len(keys) - len(own), generator=self.gen, dtype=torch.float64).tolist())
            u = torch.tensor(
                [
                    float(torch.rand(1, generator=self.gens[key], dtype=torch.float64))
                    if key in self.gens
                    else next(shared)
                    for key in keys
                ],
                dtype=torch.float64,
            )
            tok, probs, cand, nucleus = exact_draw_np(
                values[r, u_].numpy(), ids[r, u_].numpy(), k.numpy(), p.numpy(), t.numpy(), u.numpy()
            )
            token = torch.from_numpy(tok)
            probs, cand, nucleus = torch.from_numpy(probs), torch.from_numpy(cand), torch.from_numpy(nucleus)
            if not self.audit:
                out[r, u_] = token
            if self.record:
                for j, key in enumerate(keys):
                    got = int(out[key[0], key[1]])
                    where = (cand[j] == got).nonzero().flatten().tolist()
                    self.last.append(
                        {
                            "row": key,
                            "params": self.rows[key],
                            "ids": cand[j].tolist(),
                            "probs": probs[j].tolist(),
                            "support": int(nucleus[j]),
                            "u": float(u[j]),
                            "exact_token": int(token[j]),
                            "token": got,
                            "rank": where[0] if where else -1,
                        }
                    )
        if TALLY_PATH and self.last:
            if _TALLY["tally"] is None:
                _TALLY["tally"] = new_tally()
            tally_committed(_TALLY["tally"], self.last, [x["row"] for x in self.last])
            _TALLY["calls"] += 1
            if _TALLY["calls"] % TALLY_EVERY == 0:
                _tally_dump()
        self.last_s = time.perf_counter() - t0
        return out


def new_tally() -> dict:
    """A law tally over committed tokens: ``obs[j]`` the tokens committed at rank ``j`` of their row's exact law
    (``obs[32]``: outside its top-32), ``exp[j]`` the sum of the rows' exact probabilities at rank ``j``."""
    return {"n": 0, "obs": [0] * (CANDIDATES + 1), "exp": [0.0] * CANDIDATES}


def tally_committed(tally: dict, last: list, keys) -> None:
    """Add the recorded draws (``ExactDraws.last``) of the rows in ``keys`` ((rank, tile row): the committed ones)."""
    keys = {tuple(k) for k in keys}
    for rec in last:
        if tuple(rec["row"]) not in keys:
            continue
        tally["n"] += 1
        tally["obs"][rec["rank"] if rec["rank"] >= 0 else CANDIDATES] += 1
        for j, q in enumerate(rec["probs"]):
            tally["exp"][j] += q


def tally_chi2(tally: dict) -> dict:
    """Pearson's statistic of the tally's ranks against their expected counts (cells under 5 pooled; a token outside
    the exact support is an infinite statistic), the degrees of freedom and the Wilson-Hilferty p-value. The rows'
    laws differ, so the counts are sums of unequal multinomials: their variance is under the Pearson form's and the
    p-value is conservative."""
    import math

    stat, df, pe, po = 0.0, 0, 0.0, 0
    for j, e in enumerate(tally["exp"]):
        o = tally["obs"][j]
        if e < 5:
            pe, po = pe + e, po + o
            continue
        stat += (o - e) ** 2 / e
        df += 1
    if pe > 0:
        stat += (po - pe) ** 2 / pe
        df += 1
    outside = tally["obs"][CANDIDATES] + sum(o for j, o in enumerate(tally["obs"][:CANDIDATES]) if tally["exp"][j] == 0)
    df -= 1
    if outside or df < 1:
        return {"chi2": math.inf if outside else stat, "df": df, "p": 0.0 if outside else None, "outside": outside}
    z = ((stat / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return {"chi2": round(stat, 2), "df": df, "p": 0.5 * math.erfc(z / math.sqrt(2)), "outside": 0}
