# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Routed-expert weight streaming, whole against a 1/8 tensor-parallel slice, on one PP4 stage.

Today a stage's 384 routed
experts a layer live as 48 whole experts a chip (EP=8) and a decode step streams the weights of the experts its eight
users select on the chips that own them. Tensor-parallel experts would put a 1/8 slice of every expert on every chip
(gate / up sliced along their output, 2304 / 8 = 288 = 9 tiles; down along its input) and stream the slices of every
selected expert on every chip. This measures whether a slice still streams at the whole expert's rate, with no model
and no real weights (the weights are allocated uninitialized: a Tensix matmul's time does not depend on the values; a
small torch-checked case shows the op computes a slice correctly), on stage 0 of the declared (4,8) parent, all eight
chips running the same work:

* ``whole``: ``TtRoutedExpert`` as the decode MoE builds it (``tt/v41/decode.py`` ``_decode_moe``: 48 local experts of
  5120 x 2304, DRAM ND-sharded, the 2272-row ROW_MAJOR bf16 dispatch buffer of a 64-row MoE tile, 128 tokens an
  expert at most, LoFi), its one ``unified_routed_expert_moe`` call, with ``n`` experts active of ``t`` tokens each;
* ``slice``: the same module and op over ``local`` (384: every expert's slice) local experts of 5120 x 288, ``n``
  active, each in its own 32-row region of a 1536-row buffer, 32 tokens an expert at most;
* ``plain``: the same slice work as plain ``ttnn.matmul`` launches, ungrouped, six ops a slice (gate, up, silu, mul,
  down, add into the accumulator), weights DRAM-interleaved, ``x`` one bfp8 tile; and the whole expert the same way;
* ``matvec``: ``tt/v41/moe_c1.py``'s ``C1FfnMatvec`` (every core reading its own weight columns; bfp4 only) on
  ``V41_TE_MATVEC_LOCAL`` whole experts (32 by default; 48, a PP4 chip's, on a tree whose compute
  kernel takes two mask words) with ``V41_TE_MATVEC_ROWS`` live rows, as is and with its ``V41_DECODE_C1_FFN_PROBE=cols9`` timing probe: the 1/8 slice's
  reads (9 gate / up column tiles on 9 cores, 9 down K tiles) on the whole-expert tensors, wrong outputs (the
  expert-parallel mapping's probe ran it at ``cols18``, a quarter);
* ``glue``: the two local ops a TP expert layer would add around the FFN: the token gather into the slices' regions
  (``ttnn.embedding`` of 1536 row ids over the 64 gathered rows) and the weighted combine as one matmul
  (``[64, 1536] @ [1536, 5120]``).

Timing: ``V41_TE_ITERS`` calls captured in one trace, one warm replay, then ``V41_TE_REPLAYS`` timed replays with a
synchronize around each; us a call is the median replay over the calls (inter-op gaps included, host dispatch not).
GB/s is the weight bytes the active experts hold (bfp4 576 B, bfp8 1088 B a 1024-element tile, unpadded) over that
time. Every case also records the stage's DRAM in use a chip with its weights allocated (``dram_bytes``), so the
slices' padding is measured, not computed. One ``V41_TE_FFN {json}`` line a case; ``V41_TE_OUT`` the JSON.
"""

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    PARENT_SHAPE,
    carve_stages,
    dram_bytes,
    release_stages,
    save_json,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import (
    COMPUTE_KERNEL_CONFIG_LOFI,
    ROUTED_EXPERT_ACTIVATION_BY_NAME,
    TtRoutedExpert,
    routed_expert_weight_memory_config,
)

EMB, HID = C.EMB_SIZE, C.MOE_INTERMEDIATE_SIZE  # 5120, 2304
TP_SLICES = 8
SLICE = HID // TP_SLICES  # 288 = 9 tiles
ACT = ROUTED_EXPERT_ACTIVATION_BY_NAME[C.ROUTED_EXPERT_ACTIVATION]
DTYPES = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b}
TILE_BYTES = {"bfp4": 576, "bfp8": 1088}
ITERS = int(os.environ.get("V41_TE_ITERS", "10"))
REPLAYS = int(os.environ.get("V41_TE_REPLAYS", "5"))
OUT = os.environ.get("V41_TE_OUT", "")
STAGE = int(os.environ.get("V41_TE_STAGE", "0"))


def _ints(name: str, default: str) -> list[int]:
    return [int(v) for v in os.environ.get(name, default).split(",") if v.strip()]


DTYPE_LIST = [d for d in os.environ.get("V41_TE_DTYPES", "bfp4,bfp8").split(",") if d]
WHOLE_N = _ints("V41_TE_WHOLE_N", "1,2,4,6,8,12")
SLICE_N = _ints("V41_TE_SLICE_N", "1,8,16,32,40,48")
SLICE_LOCAL = _ints("V41_TE_SLICE_LOCAL", "384,48")
PLAIN_SLICE_N = _ints("V41_TE_PLAIN_SLICE_N", "1,8,48")
PLAIN_WHOLE_N = _ints("V41_TE_PLAIN_WHOLE_N", "1,6")
MATVEC_LOCAL = int(os.environ.get("V41_TE_MATVEC_LOCAL", "32"))
# the live rows of the matvec's x tile (its compute is one-tile
# matmuls over the whole 32-row tile, so the rows cost nothing by construction; measured, not assumed), its timing
# probes (V41_DECODE_C1_FFN_PROBE values; "" the kernel as is), the grouped op's tokens an expert, and a check of the
# matvec's outputs against torch at the local experts named (those past 31 are the second mask word's)
MATVEC_ROWS = _ints("V41_TE_MATVEC_ROWS", "1")
MATVEC_PROBES = os.environ.get("V41_TE_MATVEC_PROBES", ",cols9").split(",")
WHOLE_TOKENS = _ints("V41_TE_WHOLE_TOKENS", "1,8")
MATVEC_CHECK = _ints("V41_TE_MATVEC_CHECK", "")
# the readers the matvec cases run (``matvec`` C1FfnMatvec's c1_ffn_reader.cpp,
# ``pipe`` EpFfnPipe's pipelined ep_ffn_reader.cpp); ``pipe-check`` runs both on the same weights and rows and
# compares their outputs bit for bit (and each against TorchExpert)
MATVEC_READERS = [r for r in os.environ.get("V41_TE_MATVEC_READERS", "matvec").split(",") if r]
CASES = [c for c in os.environ.get("V41_TE_CASES", "check,whole,slice,plain,matvec,glue").split(",") if c]
TRACE_REGION = 512 * 1024 * 1024
WHOLE_MAX_TOKENS, WHOLE_ROWS = 128, 2272  # the decode MoE's (64-row tile, dispatch group of two, capacity 6)
# the decode-vs-grouped and stationary-vs-grouped cases at a replicated layer's shape
# (tt/v41/expert_replica.py install_replication): V41_TE_DECODE_LOCAL local experts (60: 48 own slots and 12 replicas),
# a V41_TE_DECODE_BUF-row dispatch buffer (2656), and the module's table holding virtual ids V41_TE_DECODE_BASE + l of
# V41_TE_DECODE_E experts (chip 7 of 480: 420 ..), so the counts and region pages are E long and the pad sentinel is E.
# The defaults are the 48-expert cases as they were (E = 48, the identity table, 2272 rows).
DECODE_LOCAL = int(os.environ.get("V41_TE_DECODE_LOCAL", "48"))
DECODE_BUF = int(os.environ.get("V41_TE_DECODE_BUF", str(WHOLE_ROWS)))
DECODE_E = int(os.environ.get("V41_TE_DECODE_E", str(DECODE_LOCAL)))
DECODE_BASE = int(os.environ.get("V41_TE_DECODE_BASE", "0"))
assert 0 <= DECODE_BASE and DECODE_BASE + DECODE_LOCAL <= DECODE_E, (DECODE_BASE, DECODE_LOCAL, DECODE_E)


def virtual_pages(stage: Any, cnt: list[int], off: list[int]) -> tuple[Any, Any]:
    """The counts and region pages of ``DECODE_E`` experts with the local experts' entries at ``DECODE_BASE + l``."""
    c, o = [0] * DECODE_E, [0] * DECODE_E
    for l, (n, r) in enumerate(zip(cnt, off, strict=True)):
        c[DECODE_BASE + l], o[DECODE_BASE + l] = n, r
    return u32(stage, c), u32(stage, o)


SLICE_MAX_TOKENS = 32  # every user of the eight in one tile


def weight_bytes(k: int, n: int, dt: str) -> int:
    return (k // 32) * (n // 32) * TILE_BYTES[dt]


def expert_bytes(hidden: int, dt: str) -> int:
    return 2 * weight_bytes(EMB, hidden, dt) + weight_bytes(hidden, EMB, dt)


def u32(stage: Any, values: list[int]) -> Any:
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=stage,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )


def alloc_expert_weights(stage: Any, local: int, hidden: int, dt: str, nd_sharded: bool = True) -> tuple:
    """``local`` experts' gate, up, down on device, uninitialized, placed as ``TtRoutedExpert`` places them."""
    gates, ups, downs = [], [], []
    for _ in range(local):
        for lst, (k, n) in ((gates, (EMB, hidden)), (ups, (EMB, hidden)), (downs, (hidden, EMB))):
            mc = routed_expert_weight_memory_config(stage, n, dram_nd_sharded=nd_sharded)
            lst.append(ttnn.allocate_tensor_on_device(ttnn.Shape([k, n]), DTYPES[dt], ttnn.TILE_LAYOUT, stage, mc))
    return gates, ups, downs


def routed_expert(
    stage: Any, weights: tuple, local: int, hidden: int, dt: str, max_tokens: int, base: int = 0
) -> TtRoutedExpert:
    """The tree's module on given device weights, injected as ``tt/v41/decode.py`` injects the prefill block's; its
    table holds the ids ``base + l``."""
    with mock.patch.object(TtRoutedExpert, "_convert_and_cache_expert_weights", staticmethod(lambda *a, **k: weights)):
        return TtRoutedExpert(
            mesh_device=stage,
            experts_per_chip=local,
            global_expert_idx_table=u32(stage, [base + l for l in range(local)]),
            emb_dim=EMB,
            hidden_dim=hidden,
            max_tokens=max_tokens,
            activations_dtype=ttnn.bfloat8_b,
            weights_dtype=DTYPES[dt],
            compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI,
            weight_cache_path=Path("/nonexistent-v41-te"),  # cache-only branch: the injected weights, nothing read
            cache_name_prefix="v41-te",
            activation=ACT,
        )


def free(*tensors: Any) -> None:
    for t in tensors:
        if isinstance(t, (list, tuple)):
            free(*t)
        elif t is not None:
            ttnn.deallocate(t)


def timed(stage: Any, fn, owns: bool = True) -> dict[str, Any]:
    """``fn`` once (compile), then ``ITERS`` calls in one trace: us a call over ``REPLAYS`` replays. ``owns``: the
    outputs are ``fn``'s fresh tensors (freed); False for an op that writes a persistent buffer."""
    out = fn()
    if owns:
        free(out)
    ttnn.synchronize_device(stage)
    t0 = time.perf_counter()
    outs = [fn() for _ in range(ITERS)]
    ttnn.synchronize_device(stage)
    eager = (time.perf_counter() - t0) / ITERS
    if owns:
        free(outs)
    tid = ttnn.begin_trace_capture(stage, cq_id=0)
    outs = [fn() for _ in range(ITERS)]
    ttnn.end_trace_capture(stage, tid, cq_id=0)
    ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(stage)
    reps = []
    for _ in range(REPLAYS):
        t0 = time.perf_counter()
        ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(stage)
        reps.append(time.perf_counter() - t0)
    ttnn.release_trace(stage, tid)
    if owns:
        free(outs)
    per = [1e6 * r / ITERS for r in reps]
    return {
        "traced_us": round(statistics.median(per), 2),
        "traced_us_min": round(min(per), 2),
        "traced_us_max": round(max(per), 2),
        "eager_burst_us": round(1e6 * eager, 2),
    }


def regions(n: int, tokens: int, local: int, region_rows: int) -> tuple[list[int], list[int]]:
    """counts and region offsets (one entry a local expert): the first ``n`` active, each in its own region."""
    counts = [tokens if e < n else 0 for e in range(local)]
    offsets = [region_rows * e if e < n else 0 for e in range(local)]
    return counts, offsets


def row_major_x(stage: Any, rows: int) -> Any:
    g = torch.Generator().manual_seed(rows)
    return ttnn.from_torch(
        torch.randn(rows, EMB, generator=g).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=stage,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )


def case_grouped(stage, kind, dt, local, hidden, max_tokens, rows, n_list, tokens_list, region_rows) -> list[dict]:
    """``kind`` whole or slice: one module of ``local`` experts, timed at every (n, tokens)."""
    before = dram_bytes(stage)
    weights = alloc_expert_weights(stage, local, hidden, dt)
    ttnn.synchronize_device(stage)
    after = dram_bytes(stage)
    module = routed_expert(stage, weights, local, hidden, dt, max_tokens)
    x = row_major_x(stage, rows)
    recs = []
    per_expert = expert_bytes(hidden, dt)
    for tokens in tokens_list:
        for n in n_list:
            if n > local:
                continue
            counts, offsets = regions(n, tokens, local, region_rows)
            c, o = u32(stage, counts), u32(stage, offsets)
            rec: dict[str, Any] = {
                "case": kind,
                "dtype": dt,
                "local": local,
                "hidden": hidden,
                "active": n,
                "tokens": tokens,
                "max_tokens": max_tokens,
                "buffer_rows": rows,
                "weight_bytes_active": n * per_expert,
                "dram_weights_bytes_per_chip": None if before is None or after is None else after - before,
                "dram_weights_bytes_unpadded": local * per_expert,
            }
            try:
                rec.update(timed(stage, lambda: module(x, c, o)))
                rec["gbps"] = round(rec["weight_bytes_active"] / (rec["traced_us"] * 1e3), 1)
                eq = n if kind == "whole" else n / TP_SLICES  # whole-expert equivalents
                rec["expert_equivalents"] = eq
                rec["us_per_expert_equivalent"] = round(rec["traced_us"] / eq, 2)
            except Exception as e:  # a shape the op refuses is a result, not a crash
                rec["error"] = f"{type(e).__name__}: {e}"[:2000]
            logger.info("V41_TE_FFN " + json.dumps(rec))
            recs.append(rec)
            free(c, o)
    free(x, weights)
    module.global_expert_idx_table.deallocate()
    return recs


def plain_ffn(x: Any, w: tuple, acc: Any) -> Any:
    """One expert (or slice) as plain launches: gate, up, silu(gate) * up, down, accumulate."""
    g = ttnn.matmul(x, w[0], compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI, dtype=ttnn.bfloat16)
    u = ttnn.matmul(x, w[1], compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI, dtype=ttnn.bfloat16)
    a = ttnn.mul(ttnn.silu(g), u, dtype=ttnn.bfloat8_b)
    y = ttnn.matmul(a, w[2], compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI, dtype=ttnn.bfloat16)
    out = ttnn.add(acc, y)
    free(g, u, a, y)
    return out


def case_plain(stage, dt, hidden, n_list) -> list[dict]:
    kind = "plain-whole" if hidden == HID else "plain-slice"
    n_max = max(n_list)
    before = dram_bytes(stage)
    g, u, d = alloc_expert_weights(stage, n_max, hidden, dt, nd_sharded=False)
    ttnn.synchronize_device(stage)
    after = dram_bytes(stage)
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, EMB).to(torch.bfloat16),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )
    acc0 = ttnn.from_torch(
        torch.zeros(1, 1, 32, EMB).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )
    recs = []
    for n in n_list:

        def run(n=n):
            acc = ttnn.add(acc0, 0.0)
            for i in range(n):
                nxt = plain_ffn(x, (g[i], u[i], d[i]), acc)
                ttnn.deallocate(acc)
                acc = nxt
            return acc

        rec: dict[str, Any] = {
            "case": kind,
            "dtype": dt,
            "hidden": hidden,
            "active": n,
            "ops_per_expert": 6,
            "weight_bytes_active": n * expert_bytes(hidden, dt),
            "dram_weights_bytes_per_chip": None if before is None else (after - before) * n // n_max,
        }
        try:
            rec.update(timed(stage, run))
            rec["gbps"] = round(rec["weight_bytes_active"] / (rec["traced_us"] * 1e3), 1)
            eq = n if hidden == HID else n / TP_SLICES
            rec["expert_equivalents"] = eq
            rec["us_per_expert_equivalent"] = round(rec["traced_us"] / eq, 2)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        logger.info("V41_TE_FFN " + json.dumps(rec))
        recs.append(rec)
    free(x, acc0, g, u, d)
    return recs


def matvec_x(stage: Any, rows: int) -> Any:
    """The matvec's bf16 TILE row block ``[1, 1, 32, EMB]``: rows ``0 .. rows - 1`` random, the others zero."""
    xt = torch.zeros(1, 1, 32, EMB)
    xt[..., :rows, :] = torch.randn(1, 1, rows, EMB, generator=torch.Generator().manual_seed(rows))
    return ttnn.from_torch(
        xt.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )


def case_matvec(stage, n_list) -> list[dict]:
    """``C1FfnMatvec`` over ``MATVEC_LOCAL`` whole bfp4 experts, ``n`` active, with ``MATVEC_ROWS`` live rows of
    its x tile, under each of ``MATVEC_PROBES`` (as is; ``cols9`` the slice's columns; ``noread`` / ``nocompute``
    the decomposition)."""
    from models.demos.deepseek_v3_d_p.tt.v41 import moe_c1  # noqa: PLC0415

    dt, local = "bfp4", MATVEC_LOCAL  # c1_ffn_compute.cpp: EPC <= 64 (two mask words)
    weights = alloc_expert_weights(stage, local, HID, dt)
    module = routed_expert(stage, weights, local, HID, dt, WHOLE_MAX_TOKENS)
    recs = []
    classes = {"matvec": moe_c1.C1FfnMatvec, "pipe": moe_c1.EpFfnPipe}
    for reader, probe in [(r, p) for r in MATVEC_READERS for p in MATVEC_PROBES]:
        if reader == "matvec" and probe in ("nogather", "readsonly"):
            continue  # bit 2 is the pipelined reader's
        if reader == "pipe" and probe.startswith("cols"):
            continue
        os.environ["V41_DECODE_C1_FFN_PROBE"] = probe
        try:
            mv = classes[reader](module, stage, EMB, local, local)
        except Exception as e:
            recs.append(
                {"case": "matvec", "reader": reader, "probe": probe, "error": f"{type(e).__name__}: {e}"[:2000]}
            )
            logger.info("V41_TE_FFN " + json.dumps(recs[-1]))
            continue
        finally:
            os.environ.pop("V41_DECODE_C1_FFN_PROBE", None)
        for rows in MATVEC_ROWS:
            x = matvec_x(stage, rows)
            for n in n_list:
                if n > local:
                    continue
                counts = ttnn.from_torch(
                    torch.tensor([[1 if e < n else 0 for e in range(local)]], dtype=torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=stage,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
                )
                sliced = probe.startswith("cols")
                hidden = SLICE if sliced else HID
                rec: dict[str, Any] = {
                    "case": "matvec-slice" if sliced else "matvec-whole",
                    "reader": reader,
                    "probe": probe or "none",
                    "dtype": dt,
                    "local": local,
                    "hidden_read": hidden,
                    "active": n,
                    "rows": rows,
                    "tokens": rows,
                    "weight_bytes_active": n * expert_bytes(hidden, dt),
                }
                try:
                    rec.update(timed(stage, lambda: mv(x, counts), owns=False))  # the output is the shared buffer
                    rec["gbps"] = round(rec["weight_bytes_active"] / (rec["traced_us"] * 1e3), 1)
                    eq = n / TP_SLICES if sliced else n
                    rec["expert_equivalents"] = eq
                    rec["us_per_expert_equivalent"] = round(rec["traced_us"] / eq, 2)
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"[:2000]
                logger.info("V41_TE_FFN " + json.dumps(rec))
                recs.append(rec)
                free(counts)
            free(x)
    free(weights)
    return recs


def case_matvec_check(stage) -> list[dict]:
    """``C1FfnMatvec`` over ``MATVEC_LOCAL`` bfp4 experts, real random weights at the local experts
    ``MATVEC_CHECK`` (the others uninitialized and unselected), ``max(MATVEC_ROWS)`` live rows: each selected
    expert's region of the output against ``TorchExpert`` (PCC over rows 0 .. rows - 1, every chip); the second
    mask word (local experts 32 .. 63) is what the two-word kernel added."""
    from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import TorchExpert  # noqa: PLC0415
    from models.demos.deepseek_v3_d_p.tt.v41 import moe_c1  # noqa: PLC0415

    dt, local, rows = "bfp4", MATVEC_LOCAL, max(MATVEC_ROWS)
    mapper = ttnn.ReplicateTensorToMesh(stage)
    gates, ups, downs = alloc_expert_weights(stage, local, HID, dt)
    ref_w = {}
    for e in MATVEC_CHECK:
        g = torch.Generator().manual_seed(1000 + e)
        w = {
            "gate_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "up_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "down_proj": torch.randn(EMB, HID, generator=g) * 0.02,
        }
        ref_w[e] = w

        def dev(t: torch.Tensor, n: int) -> Any:
            host = ttnn.from_torch(t.T.contiguous(), dtype=DTYPES[dt], layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
            mc = routed_expert_weight_memory_config(stage, n, dram_nd_sharded=True)
            return ttnn.to_device(host, stage, memory_config=mc)

        for lst, key, n in ((gates, "gate_proj", HID), (ups, "up_proj", HID), (downs, "down_proj", EMB)):
            ttnn.deallocate(lst[e])
            lst[e] = dev(w[key], n)
    module = routed_expert(stage, (gates, ups, downs), local, HID, dt, WHOLE_MAX_TOKENS)
    mv = moe_c1.C1FfnMatvec(module, stage, EMB, local, local)
    x = matvec_x(stage, rows)
    xt = torch.zeros(32, EMB)
    xt[:rows] = torch.randn(1, 1, rows, EMB, generator=torch.Generator().manual_seed(rows)).reshape(rows, EMB)
    xt = xt.to(torch.bfloat16).float()
    counts = ttnn.from_torch(
        torch.tensor([[1 if e in ref_w else 0 for e in range(local)]], dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=stage,
        mesh_mapper=mapper,
    )
    rec: dict[str, Any] = {"case": "matvec-check", "dtype": dt, "local": local, "rows": rows, "experts": {}}
    try:
        y = mv(x, counts)
        ttnn.synchronize_device(stage)
        per_chip = [ttnn.to_torch(t).float().reshape(local, 32, EMB) for t in ttnn.get_device_tensors(y)]
        for e, w in ref_w.items():
            with torch.no_grad():
                ref = TorchExpert(EMB, HID, w, activation=C.ROUTED_EXPERT_ACTIVATION)(xt[:rows]).float()
            pccs = []
            for got in per_chip:
                a = got[e, :rows].flatten().double()
                b = ref.flatten().double()
                a, b = a - a.mean(), b - b.mean()
                pccs.append(round(float((a @ b) / (a.norm() * b.norm())), 5))
            rec["experts"][str(e)] = {"pcc_min": min(pccs), "pcc_max": max(pccs)}
        rec["pcc_min"] = min(v["pcc_min"] for v in rec["experts"].values())
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
    logger.info("V41_TE_FFN " + json.dumps(rec))
    free(x, counts, (gates, ups, downs))
    return [rec]


def case_pipe_check(stage) -> list[dict]:
    """``C1FfnMatvec`` and ``EpFfnPipe`` on the same ``MATVEC_LOCAL`` bfp4 experts (real random weights at the local
    experts ``MATVEC_CHECK``, the others uninitialized and unselected) and the same ``max(MATVEC_ROWS)`` live rows:
    every selected expert's output region equal bit for bit between the two readers on every chip, and each against
    ``TorchExpert`` by PCC; then every local expert selected (the unchecked ones on uninitialized weights: a
    comparison of the two readers only, bit for bit over all the regions)."""
    from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import TorchExpert  # noqa: PLC0415
    from models.demos.deepseek_v3_d_p.tt.v41 import moe_c1  # noqa: PLC0415

    dt, local, rows = "bfp4", MATVEC_LOCAL, max(MATVEC_ROWS)
    mapper = ttnn.ReplicateTensorToMesh(stage)
    gates, ups, downs = alloc_expert_weights(stage, local, HID, dt)
    ref_w = {}
    for e in MATVEC_CHECK:
        g = torch.Generator().manual_seed(1000 + e)
        w = {
            "gate_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "up_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "down_proj": torch.randn(EMB, HID, generator=g) * 0.02,
        }
        ref_w[e] = w

        def dev(t: torch.Tensor, n: int) -> Any:
            host = ttnn.from_torch(t.T.contiguous(), dtype=DTYPES[dt], layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
            mc = routed_expert_weight_memory_config(stage, n, dram_nd_sharded=True)
            return ttnn.to_device(host, stage, memory_config=mc)

        for lst, key, n in ((gates, "gate_proj", HID), (ups, "up_proj", HID), (downs, "down_proj", EMB)):
            ttnn.deallocate(lst[e])
            lst[e] = dev(w[key], n)
    module = routed_expert(stage, (gates, ups, downs), local, HID, dt, WHOLE_MAX_TOKENS)
    readers = {"matvec": moe_c1.C1FfnMatvec(module, stage, EMB, local, local)}
    readers["pipe"] = moe_c1.EpFfnPipe(module, stage, EMB, local, local)
    x = matvec_x(stage, rows)
    xt = torch.zeros(32, EMB)
    xt[:rows] = torch.randn(1, 1, rows, EMB, generator=torch.Generator().manual_seed(rows)).reshape(rows, EMB)
    xt = xt.to(torch.bfloat16).float()
    zeros = ttnn.from_torch(
        torch.zeros(1, 1, local * 32, EMB).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        mesh_mapper=mapper,
    )
    recs = []
    for label, selected in (("checked", sorted(ref_w)), ("all", list(range(local)))):
        counts = ttnn.from_torch(
            torch.tensor([[1 if e in selected else 0 for e in range(local)]], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=stage,
            mesh_mapper=mapper,
        )
        rec: dict[str, Any] = {"case": "pipe-check", "selected": label, "dtype": dt, "local": local, "rows": rows}
        try:
            outs = {}
            for name, mv in readers.items():
                # the shared output buffer zeroed first: a region a reader did not write cannot pass as written
                ttnn.copy(zeros, mv.y)
                y = mv(x, counts)
                ttnn.synchronize_device(stage)
                outs[name] = [ttnn.to_torch(t).reshape(local, 32, EMB) for t in ttnn.get_device_tensors(y)]
            worst = 0
            for a, b in zip(outs["matvec"], outs["pipe"]):
                av, bv = a[selected].contiguous().view(torch.int16), b[selected].contiguous().view(torch.int16)
                worst = max(worst, int((av != bv).sum()))
            rec["bit_identical"] = worst == 0
            rec["differing_elements_worst_chip"] = worst
            rec["written_regions"] = {
                n: int((o[0][selected].float().abs().sum(dim=(1, 2)) != 0).sum()) for n, o in outs.items()
            }
            rec["selected_regions"] = len(selected)
            if label == "checked":
                rec["experts"] = {}
                for e, w in ref_w.items():
                    with torch.no_grad():
                        ref = TorchExpert(EMB, HID, w, activation=C.ROUTED_EXPERT_ACTIVATION)(xt[:rows]).float()
                    pccs = {}
                    for name, per_chip in outs.items():
                        vals = []
                        for got in per_chip:
                            a = got[e, :rows].float().flatten().double()
                            b = ref.flatten().double()
                            a, b = a - a.mean(), b - b.mean()
                            vals.append(round(float((a @ b) / (a.norm() * b.norm())), 5))
                        pccs[name] = min(vals)
                    rec["experts"][str(e)] = pccs
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        logger.info("V41_TE_FFN " + json.dumps(rec))
        recs.append(rec)
        free(counts)
    free(x, zeros, (gates, ups, downs))
    return recs


def case_pipe_vs_grouped(stage) -> list[dict]:
    """The exactness question at the FFN, before any decode integration: the grouped op
    (``unified_routed_expert_moe``, the control's FFN: bf16 ROW_MAJOR rows tilized and bfp8-packed inside, LoFi,
    16-bit DST, packer L1 accumulation, bfp8 output) and ``EpFfnPipe`` (the matvec compute: bf16 row tile, LoFi,
    fp32 DST over the whole K, bf16 output) on the same ``MATVEC_CHECK`` real-weight experts and the same
    ``max(MATVEC_ROWS)`` rows. The rows are made bfp8-exact on the host first, so both ops see the same input
    values. Per expert: the grouped op's output rows against the pipe's (as bf16, and as the pipe's bf16 packed to
    bfp8 on the host), element by element; and each against ``TorchExpert``."""
    from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import TorchExpert  # noqa: PLC0415
    from models.demos.deepseek_v3_d_p.tt.v41 import moe_c1  # noqa: PLC0415

    dt, local, rows = "bfp4", 48, max(MATVEC_ROWS)
    mapper = ttnn.ReplicateTensorToMesh(stage)
    gates, ups, downs = alloc_expert_weights(stage, local, HID, dt)
    ref_w = {}
    for e in MATVEC_CHECK:
        g = torch.Generator().manual_seed(1000 + e)
        w = {
            "gate_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "up_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "down_proj": torch.randn(EMB, HID, generator=g) * 0.02,
        }
        ref_w[e] = w

        def dev(t: torch.Tensor, n: int) -> Any:
            host = ttnn.from_torch(t.T.contiguous(), dtype=DTYPES[dt], layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
            mc = routed_expert_weight_memory_config(stage, n, dram_nd_sharded=True)
            return ttnn.to_device(host, stage, memory_config=mc)

        for lst, key, n in ((gates, "gate_proj", HID), (ups, "up_proj", HID), (downs, "down_proj", EMB)):
            ttnn.deallocate(lst[e])
            lst[e] = dev(w[key], n)
    module = routed_expert(stage, (gates, ups, downs), local, HID, dt, WHOLE_MAX_TOKENS)
    pipe = moe_c1.EpFfnPipe(module, stage, EMB, local, local)
    # the rows, bfp8-exact: through a bfp8 tile on the host and back
    xr = torch.randn(rows, EMB, generator=torch.Generator().manual_seed(rows)).to(torch.bfloat16)
    xt = torch.zeros(32, EMB, dtype=torch.bfloat16)
    xt[:rows] = xr
    xt = ttnn.to_torch(ttnn.from_torch(xt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).to(torch.bfloat16)
    rec: dict[str, Any] = {"case": "pipe-vs-grouped", "dtype": dt, "local": local, "rows": rows, "experts": {}}
    try:
        # the grouped op: expert e's rows at region 32 e of a ROW_MAJOR dispatch buffer, count ``rows``
        buf = torch.zeros(WHOLE_ROWS, EMB, dtype=torch.bfloat16)
        for e in ref_w:
            buf[32 * e : 32 * e + rows] = xt[:rows]
        xb = ttnn.from_torch(
            buf,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=stage,
            mesh_mapper=mapper,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        cnt = [rows if e in ref_w else 0 for e in range(local)]
        off = [32 * e if e in ref_w else 0 for e in range(local)]
        c, o = u32(stage, cnt), u32(stage, off)
        g_out = module(xb, c, o)
        ttnn.synchronize_device(stage)
        g_chips = [ttnn.to_torch(t).float().reshape(-1, EMB) for t in ttnn.get_device_tensors(g_out)]
        # the pipe: one bf16 row tile, all the experts selected at once
        xp = ttnn.from_torch(
            xt.view(1, 1, 32, EMB), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=stage, mesh_mapper=mapper
        )
        counts = ttnn.from_torch(
            torch.tensor([[1 if e in ref_w else 0 for e in range(local)]], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=stage,
            mesh_mapper=mapper,
        )
        y = pipe(xp, counts)
        ttnn.synchronize_device(stage)
        p_chips = [ttnn.to_torch(t).reshape(local, 32, EMB) for t in ttnn.get_device_tensors(y)]
        for e, w in ref_w.items():
            with torch.no_grad():
                ref = TorchExpert(EMB, HID, w, activation=C.ROUTED_EXPERT_ACTIVATION)(xt[:rows].float()).float()
            worst: dict[str, Any] = {"equal_bf16": rows * EMB, "equal_bfp8": rows * EMB, "max_abs": 0.0}
            for gc, pc in zip(g_chips, p_chips):
                gv = gc[32 * e : 32 * e + rows]
                pv = pc[e, :rows]
                tile = torch.zeros(32, EMB, dtype=torch.bfloat16)
                tile[:rows] = pv
                pv8 = ttnn.to_torch(ttnn.from_torch(tile, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()[:rows]
                worst["equal_bf16"] = min(worst["equal_bf16"], int((gv == pv.float()).sum()))
                worst["equal_bfp8"] = min(worst["equal_bfp8"], int((gv == pv8).sum()))
                worst["max_abs"] = max(worst["max_abs"], float((gv - pv.float()).abs().max()))
            gv, pv = g_chips[0][32 * e : 32 * e + rows], p_chips[0][e, :rows].float()

            def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
                a, b = a.flatten().double(), b.flatten().double()
                a, b = a - a.mean(), b - b.mean()
                return round(float((a @ b) / (a.norm() * b.norm())), 6)

            worst.update(
                elements=rows * EMB,
                rms_grouped=round(float(gv.pow(2).mean().sqrt()), 6),
                pcc_grouped_vs_pipe=pcc(gv, pv),
                pcc_grouped_vs_torch=pcc(gv, ref),
                pcc_pipe_vs_torch=pcc(pv, ref),
            )
            rec["experts"][str(e)] = worst
        rec["bit_identical"] = all(v["equal_bfp8"] == v["elements"] for v in rec["experts"].values())
        free(xb, c, o, g_out, xp, counts)
    except Exception as ex:
        rec["error"] = f"{type(ex).__name__}: {ex}"[:2000]
    logger.info("V41_TE_FFN " + json.dumps(rec))
    free((gates, ups, downs))
    return [rec]


DECODE_COUNTS = _ints(
    "V41_TE_DECODE_COUNTS", "8,33,1,64"
)  # rows of MATVEC_CHECK's experts, in order (passes 1, 2, 1, 2)
DECODE_PROBES = [
    p for p in os.environ.get("V41_TE_DECODE_PROBES", "xonce").split(",") if p
]  # timed too (wrong outputs)


def case_decode_vs_grouped(stage) -> list[dict]:
    """``EpFfnDecode`` (the pipelined reader on the stock MoE's routed-expert
    contract: the dispatch buffer's regions in, bfp8 tiles at the regions out) against the grouped op on the same
    ROW_MAJOR dispatch buffer, the ``MATVEC_CHECK`` real-weight experts with ``DECODE_COUNTS`` rows each at regions
    packed as ``route_offsets`` packs them (ceil(count / 32) * 32 rows an expert), the rows bfp8-exact. Per expert,
    worst chip: equal elements (both outputs are bfp8), PCC grouped against pipe and each against ``TorchExpert``;
    a row past the count is never read by the combine and is not compared. Then the pipe's time a call with every
    local expert at 8 rows (one pass each) beside the grouped op's on the same buffer, and at MATVEC_ROWS rows."""
    from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import TorchExpert  # noqa: PLC0415
    from models.demos.deepseek_v3_d_p.tt.v41 import moe_c1  # noqa: PLC0415

    dt, local, rows_buf = "bfp4", DECODE_LOCAL, DECODE_BUF
    mapper = ttnn.ReplicateTensorToMesh(stage)
    gates, ups, downs = alloc_expert_weights(stage, local, HID, dt)
    ref_w = {}
    for e in MATVEC_CHECK:
        g = torch.Generator().manual_seed(1000 + e)
        w = {
            "gate_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "up_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "down_proj": torch.randn(EMB, HID, generator=g) * 0.02,
        }
        ref_w[e] = w

        def dev(t: torch.Tensor, n: int) -> Any:
            host = ttnn.from_torch(t.T.contiguous(), dtype=DTYPES[dt], layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
            mc = routed_expert_weight_memory_config(stage, n, dram_nd_sharded=True)
            return ttnn.to_device(host, stage, memory_config=mc)

        for lst, key, n in ((gates, "gate_proj", HID), (ups, "up_proj", HID), (downs, "down_proj", EMB)):
            ttnn.deallocate(lst[e])
            lst[e] = dev(w[key], n)
    module = routed_expert(stage, (gates, ups, downs), local, HID, dt, WHOLE_MAX_TOKENS, base=DECODE_BASE)
    pipe = moe_c1.EpFfnDecode(module, stage, EMB, local, DECODE_E, rows_buf)
    counts = dict(zip(MATVEC_CHECK, DECODE_COUNTS, strict=True))
    cnt = [counts.get(e, 0) for e in range(local)]
    off, prefix = [], 0
    for e in range(local):
        off.append(prefix)
        prefix += -(-cnt[e] // 32) * 32
    assert prefix <= rows_buf, (prefix, rows_buf)
    rec: dict[str, Any] = {
        "case": "decode-vs-grouped",
        "dtype": dt,
        "local": local,
        "E": DECODE_E,
        "base": DECODE_BASE,
        "buffer_rows": rows_buf,
        "counts": {str(e): counts[e] for e in MATVEC_CHECK},
        "regions": {str(e): off[e] for e in MATVEC_CHECK},
        "experts": {},
    }
    try:
        # the rows, bfp8-exact (through a bfp8 tile on the host and back), at the experts' regions
        buf = torch.zeros(rows_buf, EMB, dtype=torch.bfloat16)
        rows_of: dict[int, torch.Tensor] = {}
        for e in ref_w:
            n = counts[e]
            xt = torch.zeros(-(-n // 32) * 32, EMB, dtype=torch.bfloat16)
            xt[:n] = torch.randn(n, EMB, generator=torch.Generator().manual_seed(7000 + e)).to(torch.bfloat16)
            xt = ttnn.to_torch(ttnn.from_torch(xt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).to(torch.bfloat16)
            rows_of[e] = xt[:n]
            buf[off[e] : off[e] + n] = xt[:n]
        xb = ttnn.from_torch(
            buf,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=stage,
            mesh_mapper=mapper,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        c, o = virtual_pages(stage, cnt, off)
        g_out = module(xb, c, o)
        ttnn.synchronize_device(stage)
        g_chips = [ttnn.to_torch(t).float().reshape(-1, EMB) for t in ttnn.get_device_tensors(g_out)]
        p_out = pipe(xb, c, o)
        ttnn.synchronize_device(stage)
        p_chips = [ttnn.to_torch(t).float().reshape(-1, EMB) for t in ttnn.get_device_tensors(p_out)]
        rec["output_dtype"] = str(p_out.dtype)

        def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
            a, b = a.flatten().double(), b.flatten().double()
            a, b = a - a.mean(), b - b.mean()
            return round(float((a @ b) / (a.norm() * b.norm())), 6)

        for e, w in ref_w.items():
            n = counts[e]
            with torch.no_grad():
                ref = TorchExpert(EMB, HID, w, activation=C.ROUTED_EXPERT_ACTIVATION)(rows_of[e].float()).float()
            worst: dict[str, Any] = {"rows": n, "passes": -(-n // 32), "elements": n * EMB, "equal": n * EMB}
            worst["max_abs"], worst["pcc_grouped_vs_pipe"] = 0.0, 1.0
            for gc, pc in zip(g_chips, p_chips, strict=True):
                gv, pv = gc[off[e] : off[e] + n], pc[off[e] : off[e] + n]
                worst["equal"] = min(worst["equal"], int((gv == pv).sum()))
                worst["max_abs"] = max(worst["max_abs"], float((gv - pv).abs().max()))
                worst["pcc_grouped_vs_pipe"] = min(worst["pcc_grouped_vs_pipe"], pcc(gv, pv))
            gv, pv = g_chips[0][off[e] : off[e] + n], p_chips[0][off[e] : off[e] + n]
            worst.update(
                rms_grouped=round(float(gv.pow(2).mean().sqrt()), 6),
                pcc_grouped_vs_torch=pcc(gv, ref),
                pcc_pipe_vs_torch=pcc(pv, ref),
                finite=bool(torch.isfinite(pv).all()),
            )
            rec["experts"][str(e)] = worst
        rec["bit_identical"] = all(v["equal"] == v["elements"] for v in rec["experts"].values())
        free(c, o, g_out, p_out)
        # the time: every local expert at ``rows`` rows (one pass each at 8), the pipe beside the grouped op
        rec["timing"] = {}
        probes = {}
        for name in DECODE_PROBES:
            with mock.patch.dict(os.environ, {"V41_DECODE_C1_FFN_PROBE": name}):
                probes[name] = moe_c1.EpFfnDecode(module, stage, EMB, local, DECODE_E, rows_buf)
        for rows in sorted(set(MATVEC_ROWS) | {8}):
            c8, o8 = virtual_pages(stage, [rows] * local, [32 * e for e in range(local)])
            rec["timing"][str(rows)] = {
                "pipe": timed(stage, lambda: pipe(xb, c8, o8)),
                "grouped": timed(stage, lambda: module(xb, c8, o8)),
            }
            for name, pr in probes.items():
                rec["timing"][str(rows)]["pipe-" + name] = timed(stage, lambda: pr(xb, c8, o8))
            free(c8, o8)
        free(xb)
    except Exception as ex:
        rec["error"] = f"{type(ex).__name__}: {ex}"[:2000]
    logger.info("V41_TE_FFN " + json.dumps(rec))
    free((gates, ups, downs))
    return [rec]


STA_USERS = int(os.environ.get("V41_TE_STA_USERS", "16"))  # live rows a chip of the synthetic routing (16: the dump's)


def case_stationary_vs_grouped(stage) -> list[dict]:
    """The stationary row: ``EpFfnDecode`` in its stationary mode against the
    grouped op on one dispatch buffer built as the dispatch builds it. A synthetic routing of two chips' 64-row tiles
    (``STA_USERS`` live rows a chip, rows 32 .. repeating them as the decode tile does, the pad rows the sentinel) over
    the 48 local experts: every (chip, token, slot) in order takes its expert's next region row, the regions packed as
    ``route_offsets`` packs them, the rows bfp8-exact. The grouped op and the pipe (fed the gathered index tiles) on
    that buffer: per expert (the four real-weight experts of ``MATVEC_CHECK``), equal elements, PCC between and each
    against ``TorchExpert`` on the expert's rows. Then both timed on a routing where every expert has 8 rows (16 live
    rows a chip, their duplicates, 6 experts a token cyclically)."""
    from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import TorchExpert  # noqa: PLC0415
    from models.demos.deepseek_v3_d_p.tt.v41 import moe_c1  # noqa: PLC0415

    dt, local, GH, GROWS, K, rows_buf = "bfp4", DECODE_LOCAL, 2, 64, 6, DECODE_BUF
    mapper = ttnn.ReplicateTensorToMesh(stage)
    gates, ups, downs = alloc_expert_weights(stage, local, HID, dt)
    ref_w = {}
    for e in range(local):  # every expert real (seed 1000 + e), so every row compares
        g = torch.Generator().manual_seed(1000 + e)
        w = {
            "gate_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "up_proj": torch.randn(HID, EMB, generator=g) * 0.02,
            "down_proj": torch.randn(EMB, HID, generator=g) * 0.02,
        }
        if e in MATVEC_CHECK:
            ref_w[e] = w

        def dev(t: torch.Tensor, n: int) -> Any:
            host = ttnn.from_torch(t.T.contiguous(), dtype=DTYPES[dt], layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
            mc = routed_expert_weight_memory_config(stage, n, dram_nd_sharded=True)
            return ttnn.to_device(host, stage, memory_config=mc)

        for lst, key, n in ((gates, "gate_proj", HID), (ups, "up_proj", HID), (downs, "down_proj", EMB)):
            ttnn.deallocate(lst[e])
            lst[e] = dev(w[key], n)
    module = routed_expert(stage, (gates, ups, downs), local, HID, dt, WHOLE_MAX_TOKENS, base=DECODE_BASE)
    pipe = moe_c1.EpFfnDecode(module, stage, EMB, local, DECODE_E, rows_buf, stationary=(GH, GROWS))

    def routing(users: int, seed: int, cyclic: bool) -> torch.Tensor:
        """``[GH, GROWS, K]`` int32 slot ids: rows < users and 32 .. 32 + users live (the same picks), else E."""
        g = torch.Generator().manual_seed(seed)
        ids = torch.full((GH, GROWS, K), local, dtype=torch.int32)
        for h in range(GH):
            for t in range(users):
                if cyclic:
                    pick = torch.tensor([((h * users + t) * K + k) % local for k in range(K)], dtype=torch.int32)
                else:
                    pick = torch.randperm(local, generator=g)[:K].to(torch.int32)
                ids[h, t] = pick
                ids[h, 32 + t] = pick
        return ids

    def dispatch(ids: torch.Tensor, x: torch.Tensor):
        """The dispatch's placement: ``(buffer, counts, region, rows_of)`` with ``rows_of[e]`` the (chip, token) of
        each region row in order."""
        rows_of: dict[int, list[tuple[int, int]]] = {e: [] for e in range(local)}
        for h in range(GH):
            for t in range(GROWS):
                for k in range(K):
                    e = int(ids[h, t, k])
                    if e < local:
                        rows_of[e].append((h, t))
        cnt = [len(rows_of[e]) for e in range(local)]
        off, prefix = [], 0
        for e in range(local):
            off.append(prefix)
            prefix += -(-cnt[e] // 32) * 32
        assert prefix <= rows_buf, (prefix, rows_buf)
        buf = torch.zeros(rows_buf, EMB, dtype=torch.bfloat16)
        for e in range(local):
            for r, (h, t) in enumerate(rows_of[e]):
                buf[off[e] + r] = x[h, t % 32]
        return buf, cnt, off, rows_of

    def to_dev(buf, cnt, off, ids):
        xb = ttnn.from_torch(
            buf,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=stage,
            mesh_mapper=mapper,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # the module's ids: local expert l is DECODE_BASE + l, the pad sentinel DECODE_E
        vids = torch.where(ids < local, ids + DECODE_BASE, torch.full_like(ids, DECODE_E))
        gidx = ttnn.from_torch(
            vids.reshape(1, 1, GH * GROWS, K),
            dtype=ttnn.uint16,
            layout=ttnn.TILE_LAYOUT,
            device=stage,
            mesh_mapper=mapper,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return (xb, *virtual_pages(stage, cnt, off), gidx)

    rec: dict[str, Any] = {
        "case": "stationary-vs-grouped",
        "dtype": dt,
        "local": local,
        "E": DECODE_E,
        "base": DECODE_BASE,
        "buffer_rows": rows_buf,
        "users": STA_USERS,
        "experts": {},
    }
    try:
        # the rows, bfp8-exact: x[h, t] for the live tokens
        x = torch.zeros(GH, 32, EMB, dtype=torch.bfloat16)
        for h in range(GH):
            xt = torch.randn(32, EMB, generator=torch.Generator().manual_seed(7100 + h)).to(torch.bfloat16)
            x[h] = ttnn.to_torch(ttnn.from_torch(xt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).to(torch.bfloat16)
        ids = routing(STA_USERS, 11, cyclic=False)
        buf, cnt, off, rows_of = dispatch(ids, x)
        xb, c, o, gidx = to_dev(buf, cnt, off, ids)
        rec["counts"] = {str(e): cnt[e] for e in MATVEC_CHECK}
        g_out = module(xb, c, o)
        ttnn.synchronize_device(stage)
        g_chips = [ttnn.to_torch(t).float().reshape(-1, EMB) for t in ttnn.get_device_tensors(g_out)]
        p_out = pipe(xb, c, o, gidx)
        ttnn.synchronize_device(stage)
        p_chips = [ttnn.to_torch(t).float().reshape(-1, EMB) for t in ttnn.get_device_tensors(p_out)]

        def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
            a, b = a.flatten().double(), b.flatten().double()
            a, b = a - a.mean(), b - b.mean()
            return round(float((a @ b) / (a.norm() * b.norm())), 6)

        for e, w in ref_w.items():
            n = cnt[e]
            if n == 0:
                rec["experts"][str(e)] = {"rows": 0}
                continue
            xin = torch.stack([x[h, t % 32] for h, t in rows_of[e]]).float()
            with torch.no_grad():
                ref = TorchExpert(EMB, HID, w, activation=C.ROUTED_EXPERT_ACTIVATION)(xin).float()
            worst: dict[str, Any] = {"rows": n, "passes": -(-n // 32), "elements": n * EMB, "equal": n * EMB}
            worst["max_abs"], worst["pcc_grouped_vs_pipe"] = 0.0, 1.0
            for gc, pc in zip(g_chips, p_chips, strict=True):
                gv, pv = gc[off[e] : off[e] + n], pc[off[e] : off[e] + n]
                worst["equal"] = min(worst["equal"], int((gv == pv).sum()))
                worst["max_abs"] = max(worst["max_abs"], float((gv - pv).abs().max()))
                worst["pcc_grouped_vs_pipe"] = min(worst["pcc_grouped_vs_pipe"], pcc(gv, pv))
            gv, pv = g_chips[0][off[e] : off[e] + n], p_chips[0][off[e] : off[e] + n]
            worst.update(
                rms_grouped=round(float(gv.pow(2).mean().sqrt()), 6),
                pcc_grouped_vs_torch=pcc(gv, ref),
                pcc_pipe_vs_torch=pcc(pv, ref),
                finite=bool(torch.isfinite(pv).all()),
            )
            rec["experts"][str(e)] = worst
        # every row of every expert, pipe against grouped: the rows in region order are the test of the selection
        tot = eq = 0
        for e in range(local):
            n = cnt[e]
            for gc, pc in zip(g_chips, p_chips, strict=True):
                gv, pv = gc[off[e] : off[e] + n], pc[off[e] : off[e] + n]
                tot += n * EMB
                eq += int((gv == pv).sum())
        pccs = [
            pcc(gc[off[e] : off[e] + cnt[e]], pc[off[e] : off[e] + cnt[e]])
            for e in range(local)
            if cnt[e] > 0
            for gc, pc in zip(g_chips, p_chips, strict=True)
        ]
        pccs = [v for v in pccs if v == v]  # a constant row has no PCC
        rec["all_experts"] = {
            "experts_with_rows": sum(1 for e in range(local) if cnt[e] > 0),
            "rows": sum(cnt),
            "elements": tot,
            "equal": eq,
            "pcc_min": min(pccs) if pccs else None,
        }
        free(xb, c, o, g_out, p_out, gidx)
        # the time: 16 live rows a chip, their duplicates, the experts cyclic: every expert 8 rows, one pass
        ids8 = routing(16, 0, cyclic=True)
        buf8, cnt8, off8, _ = dispatch(ids8, x)
        # at 48 local experts every expert has 8 rows; at 60 the cyclic picks give 6 or 8
        assert local != 48 or set(cnt8) == {8}, cnt8
        rec["timing_counts"] = sorted(set(cnt8))
        xb8, c8, o8, gidx8 = to_dev(buf8, cnt8, off8, ids8)
        rec["timing"] = {
            "8"
            if local == 48
            else "cyclic": {
                "pipe": timed(stage, lambda: pipe(xb8, c8, o8, gidx8)),
                "grouped": timed(stage, lambda: module(xb8, c8, o8)),
            }
        }
        free(xb8, c8, o8, gidx8)
    except Exception as ex:
        rec["error"] = f"{type(ex).__name__}: {ex}"[:2000]
    logger.info("V41_TE_FFN " + json.dumps(rec))
    free((gates, ups, downs))
    return [rec]


def case_glue(stage) -> list[dict]:
    """The local gather into 48 slice regions and the weighted combine as one matmul."""
    recs = []
    table = row_major_x(stage, 64)  # the 64 SP-gathered rows (8 users live), the embedding's weight
    ids = ttnn.from_torch(
        (torch.arange(48 * 32) % 64).reshape(1, -1).to(torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=stage,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )
    rec: dict[str, Any] = {"case": "glue-gather", "rows_out": 48 * 32, "op": "ttnn.embedding"}
    try:
        rec.update(timed(stage, lambda: ttnn.embedding(ids, table, layout=ttnn.ROW_MAJOR_LAYOUT)))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
    logger.info("V41_TE_FFN " + json.dumps(rec))
    recs.append(rec)
    p = ttnn.from_torch(
        torch.randn(1, 1, 64, 48 * 32).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )
    y = ttnn.from_torch(
        torch.randn(1, 1, 48 * 32, EMB).to(torch.bfloat16),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )
    rec = {"case": "glue-combine", "op": "ttnn.matmul [64,1536]@[1536,5120] bf16 x bfp8"}
    try:
        rec.update(
            timed(
                stage, lambda: ttnn.matmul(p, y, compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI, dtype=ttnn.bfloat16)
            )
        )
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
    logger.info("V41_TE_FFN " + json.dumps(rec))
    recs.append(rec)
    free(table, ids, p, y)
    return recs


def case_check(stage, dt: str) -> list[dict]:
    """One expert at ``hidden`` 2304 and at 288, real random weights, three tokens, against torch: the op computes a
    slice (gate / up columns, down rows) as it computes a whole expert."""
    recs = []
    from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import TorchExpert  # noqa: PLC0415

    for hidden in (HID, SLICE):
        g = torch.Generator().manual_seed(hidden)
        w = {
            "gate_proj": torch.randn(hidden, EMB, generator=g) * 0.02,
            "up_proj": torch.randn(hidden, EMB, generator=g) * 0.02,
            "down_proj": torch.randn(EMB, hidden, generator=g) * 0.02,
        }
        rec: dict[str, Any] = {"case": "check", "dtype": dt, "hidden": hidden}
        try:
            mapper = ttnn.ReplicateTensorToMesh(stage)

            def dev(t: torch.Tensor, n: int) -> Any:  # host first, then placed, as _convert_and_cache_expert_weights
                host = ttnn.from_torch(t.T.contiguous(), dtype=DTYPES[dt], layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                mc = routed_expert_weight_memory_config(stage, n, dram_nd_sharded=True)
                return ttnn.to_device(host, stage, memory_config=mc)

            weights = ([dev(w["gate_proj"], hidden)], [dev(w["up_proj"], hidden)], [dev(w["down_proj"], EMB)])
            module = routed_expert(stage, weights, 1, hidden, dt, SLICE_MAX_TOKENS)
            xt = torch.zeros(32, EMB)
            xt[:3] = torch.randn(3, EMB, generator=g)
            x = ttnn.from_torch(
                xt.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=stage,
                mesh_mapper=mapper,
            )
            c, o = u32(stage, [3]), u32(stage, [0])
            y = module(x, c, o)
            got = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float().reshape(-1, EMB)[:3]
            with torch.no_grad():
                ref = TorchExpert(EMB, hidden, w, activation=C.ROUTED_EXPERT_ACTIVATION)(xt[:3]).float()
            a, b = got.flatten().double() - got.mean(), ref.flatten().double() - ref.mean()
            rec["pcc"] = round(float((a @ b) / (a.norm() * b.norm())), 5)
            free(x, c, o, y, weights)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        logger.info("V41_TE_FFN " + json.dumps(rec))
        recs.append(rec)
    return recs


@pytest.mark.timeout(5400)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=TRACE_REGION), indirect=True)
def test_v41_tp_experts_ffn(mesh_device: Any, device_params: Any) -> None:
    assert tuple(mesh_device.shape) == PARENT_SHAPE, tuple(mesh_device.shape)
    result: dict[str, Any] = {
        "label": "TP_EXPERTS_FFN",
        "stage": STAGE,
        "emb": EMB,
        "hidden": HID,
        "slice": SLICE,
        "activation": str(ACT),
        "iters": ITERS,
        "replays": REPLAYS,
        "grid": [ttnn.UNIFIED_ROUTED_EXPERT_CORE_GRID.x, ttnn.UNIFIED_ROUTED_EXPERT_CORE_GRID.y],
        "records": [],
    }
    stages = carve_stages(mesh_device)
    stage = stages[STAGE]
    result["devices"] = list(stage.get_device_ids())
    result["dram_bytes_at_start"] = dram_bytes(stage)

    def keep(recs: list[dict]) -> None:
        result["records"].extend(recs)
        if OUT:
            save_json(OUT, result)

    try:
        for dt in DTYPE_LIST:
            if "check" in CASES:
                keep(case_check(stage, dt))
            if "whole" in CASES:
                keep(case_grouped(stage, "whole", dt, 48, HID, WHOLE_MAX_TOKENS, WHOLE_ROWS, WHOLE_N, WHOLE_TOKENS, 32))
            if "slice" in CASES:
                for local in SLICE_LOCAL:
                    keep(case_grouped(stage, "slice", dt, local, SLICE, SLICE_MAX_TOKENS, 48 * 32, SLICE_N, [1, 8], 32))
            if "plain" in CASES:
                keep(case_plain(stage, dt, SLICE, PLAIN_SLICE_N))
                keep(case_plain(stage, dt, HID, PLAIN_WHOLE_N))
        if "matvec" in CASES:
            keep(case_matvec(stage, WHOLE_N))
        if "matvec-check" in CASES:
            keep(case_matvec_check(stage))
        if "pipe-check" in CASES:
            keep(case_pipe_check(stage))
        if "pipe-vs-grouped" in CASES:
            keep(case_pipe_vs_grouped(stage))
        if "decode-vs-grouped" in CASES:
            keep(case_decode_vs_grouped(stage))
        if "stationary-vs-grouped" in CASES:
            keep(case_stationary_vs_grouped(stage))
        if "glue" in CASES:
            keep(case_glue(stage))
        logger.info("V41_TE_FFN_RESULT " + json.dumps(result))
    finally:
        if OUT:
            save_json(OUT, result)
        release_stages(mesh_device, stages)
