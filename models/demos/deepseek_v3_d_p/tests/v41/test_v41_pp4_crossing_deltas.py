# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The delta form of the PP4 crossings, on the pipeline's own carry code, every boundary's pairs open at once. No
weights.

tests/v41/pp4_pipeline
carries a crossing source's new rows only (``V41_PP4_CROSSING=delta``): a prefill chunk's window of its compressed
rows in the ``delta`` pair, a decode step's 32-row tile in ``ddelta``, each pair packing a boundary's sources (KV
rows, then index keys) in fixed columns. This test builds a pipeline object with the literal cut's plan and real
prefill states (``PP4StageState``, zeros, no weights) on the four child meshes, opens every boundary's pairs as the
pipeline does (``_open_pairs``: the service-core budget, 7 a chip, is what it exercises), and drives the pipeline's
own methods on synthetic values:

* **prefill** (``PP4Pipeline._carry``): ``V41_PP4_CHUNKS`` chunks; before each, every crossing source's rows of the
  chunk's window (and its whole window region, which is not carried) are filled on the sending stage's state with
  random bf16, with a top-k where the boundary carries one and ``CandidateBlocks(None)`` at 2 -> 3; after each carry
  the consuming stage's replica is compared with the sender's state (``V41_PP4_CHECK_CROSSING``'s replica check,
  forced on) and with the host values it was made from, every compressed row so far, every chip, bit for bit; and
  the stream with what was sent;
* **decode** (``PP4Pipeline.carry_decode``): the stage decoder's out-buffers with distinct values on every chip
  (``rows<src>``, ``keys<src>``, the top-k, at 2 -> 3 a candidate list, the 32-row stream and pre-mix), carried
  ``V41_PP4_REPS`` times per boundary, every received tensor compared with the sent one and with the host values.

The result also records each pair's bytes a chip and the pairs each stage's chips claim. ``V41_PP4_CROSSING=whole``
runs the same cases on the whole form (its decode envelopes are the prefill states' size).
"""

import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41 import pp4_pipeline as pp
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import (
    STAGES,
    PP4StageState,
    carve_stages,
    cut_layers,
    release_stages,
    save_json,
)
from models.demos.deepseek_v3_d_p.tt.v41.indexer import CandidateBlocks

CHUNK = int(os.environ.get("V41_PP4_CHUNK", 5120))
CHUNKS = int(os.environ.get("V41_PP4_CHUNKS", 4))
REPS = int(os.environ.get("V41_PP4_REPS", 5))
OUT = os.environ.get("V41_PP4_OUT")
SENTINEL = 0xFFFFFFFF
ROWS = ttnn.TILE_SIZE


class _Stage:
    """What the pipeline's pair opening and carries touch of a stage: its mesh, its chunk and a fresh state."""

    def __init__(self, mesh, layers, max_seq):
        self.mesh_device, self.layers, self.chunk, self.max_seq = mesh, layers, CHUNK, max_seq

    def new_state(self):
        return PP4StageState(self.mesh_device, C, self.max_seq, self.chunk, self.layers)


def _sharded(t: torch.Tensor, mesh, dtype, layout) -> ttnn.Tensor:
    """A global [1, 1, sp * r, tp * w] host tensor -> chip (a, b) holds rows a, columns b ([1, 1, r, w])."""
    sp, tp = tuple(mesh.shape)
    return ttnn.from_torch(
        t, device=mesh, dtype=dtype, layout=layout, mesh_mapper=ttnn.ShardTensor2dMesh(mesh, (sp, tp), dims=(2, 3))
    )


def _chips(t: torch.Tensor, mesh) -> torch.Tensor:
    """The per-chip blocks of a global [1, 1, sp * r, tp * w] host tensor, in the mesh's device order: [chips, r, w]."""
    sp, tp = tuple(mesh.shape)
    _, _, R, W = t.shape
    return t.reshape(sp, R // sp, tp, W // tp).permute(0, 2, 1, 3).reshape(sp * tp, R // sp, W // tp)


def _u32(t: torch.Tensor) -> torch.Tensor:
    """int64 values below 2^32 -> the int32 bit pattern ttnn's uint32 upload takes."""
    return t.where(t < (1 << 31), t - (1 << 32)).to(torch.int32)


def _device_chips(t: ttnn.Tensor) -> torch.Tensor:
    return pp._bits(pp.chip_tensors(t)).reshape(-1, int(t.shape[-2]), int(t.shape[-1]))


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 2400)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_pp4_crossing_deltas(mesh_device, device_params):
    meshes = carve_stages(mesh_device)
    sp, tp = tuple(meshes[0].shape)
    chips = sp * tp
    per_stage = [cut_layers("literal", s) for s in range(STAGES)]
    max_seq = CHUNKS * CHUNK
    plan = pp.stage_plan(per_stage)
    result = {
        "label": "PP4_CROSSING_DELTAS",
        "crossing": pp.CROSSING,
        "plan": plan,
        "chunk": CHUNK,
        "chunks": CHUNKS,
        "max_seq": max_seq,
        "reps": REPS,
        "prefill": [],
        "decode": [],
    }
    pp.CHECK_CROSSING = True
    pipe = object.__new__(pp.PP4Pipeline)
    pipe.layers_per_stage, pipe.plan = per_stage, plan
    pipe.stages = [_Stage(m, l, max_seq) for m, l in zip(meshes, per_stage)]
    pipe.boundaries = [pp.Boundary(meshes[b], meshes[b + 1], b) for b in range(STAGES - 1)]
    pipe._topk_wide, pipe._sel_wide = {}, {}
    pipe.sel_cols = [pp.selection_columns(p) for p in plan]
    pipe.crossing_checks, pipe.decode_envelopes = [], {}
    pipe.crossing, pipe.delta_cols, pipe._delta_env = pp.CROSSING, [{} for _ in plan], {}
    g = torch.Generator().manual_seed(0)
    try:
        t0 = time.time()
        pipe._open_pairs()
        result["open_pairs_s"] = round(time.time() - t0, 2)
        names = [sorted(bd.pairs) for bd in pipe.boundaries]
        result["pairs"] = {f"{b}->{b + 1}": dict(bd.bytes) for b, bd in enumerate(pipe.boundaries)}
        result["claims_a_chip"] = [
            (len(names[s - 1]) if s else 0) + (len(names[s]) if s < STAGES - 1 else 0) for s in range(STAGES)
        ]
        result["delta_columns"] = [{k: list(v) for k, v in c.items()} for c in pipe.delta_cols]
        logger.info(f"pairs {names}; claims a chip {result['claims_a_chip']}")
        assert max(result["claims_a_chip"]) <= 7, result["claims_a_chip"]

        # ------------------------------------------------------------------ prefill
        states = [st.new_state() for st in pipe.stages]
        truth = {}  # (boundary, name) -> host rows written so far on the sender (bf16), [rows, w]
        x_host = torch.randn(1, 1, CHUNK, C.HC_MULT * C.EMB_SIZE, generator=g)
        pre_host = torch.randn(1, 1, CHUNK, C.HC_MULT * tp, generator=g)  # each TP column the same pre-mix
        pre_host = pre_host[..., : C.HC_MULT].repeat(1, 1, 1, tp)
        for c in range(CHUNKS):
            for b, p in enumerate(plan):
                st, state, nxt = pipe.stages[b], states[b], states[b + 1]
                mesh = st.mesh_device
                rep = ttnn.ReplicateTensorToMesh(mesh)
                for source in p["kv"]:
                    first, n = pp.PP4Pipeline._delta_rows(state, source)
                    targets = [("kv", state.kv[source], state.geometry.kv_row_of_compressed(first))]
                    if source in p["index_k"]:
                        targets.append(("index_k", state.index_k[source], first))
                    for kind, dst, off in targets:
                        w = int(dst.shape[-1])
                        rows = torch.randn(1, 1, n, w, generator=g).to(torch.bfloat16)
                        rows[0, 0, -1] = 0.0  # a zero row: the replica must hold it too, not something stale
                        t = ttnn.from_torch(
                            rows, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
                        )
                        ttnn.experimental.slice_write(t, dst, [0, 0, off, 0], [1, 1, off + n, w], [1, 1, 1, 1])
                        key = (b, f"{kind}{source}")
                        truth[key] = torch.cat([truth.get(key, torch.zeros(0, w, dtype=torch.bfloat16)), rows[0, 0]])
                    # the source's window region on the sender: written, never carried (each consumer layer's own)
                    w = int(state.kv[source].shape[-1])
                    win = torch.randn(1, 1, state.geometry.window_rows, w, generator=g).to(torch.bfloat16)
                    t = ttnn.from_torch(
                        win, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
                    )
                    ttnn.experimental.slice_write(
                        t, state.kv[source], [0, 0, 0, 0], [1, 1, win.shape[2], w], [1, 1, 1, 1]
                    )
                if p["topk"] is not None:
                    topk = torch.randint(0, 1 << 30, (1, 1, CHUNK // tp, C.INDEX_TOPK * tp), generator=g)
                    state.selection["topk"] = _sharded(_u32(topk), mesh, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                if p["candidates"]:
                    state.selection["candidates"] = CandidateBlocks(None)
                x = _sharded(x_host, mesh, ttnn.float32, ttnn.TILE_LAYOUT)
                pre = _sharded(pre_host, mesh, ttnn.float32, ttnn.TILE_LAYOUT)
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                x_next, pre_next = pipe._carry(b, x, pre, state, nxt)  # with the replica check (forced on)
                ttnn.synchronize_device(meshes[b + 1])
                wall = time.perf_counter() - t0
                rec = {"chunk": c, "boundary": b, "carry_and_check_s": round(wall, 4)}
                for source in p["kv"]:
                    items = [("kv", nxt.kv[source], nxt.geometry.kv_row_of_compressed(0))]
                    if source in p["index_k"]:
                        items.append(("index_k", nxt.index_k[source], 0))
                    for kind, dst, off in items:
                        want = truth[(b, f"{kind}{source}")]
                        got = ttnn.slice(dst, [0, 0, off, 0], [1, 1, off + want.shape[0], int(dst.shape[-1])])
                        hosts = [pp._bits(ttnn.to_torch(d)[0, 0]) for d in ttnn.get_device_tensors(got)]
                        rec[f"{kind}{source}_vs_host"] = all(torch.equal(h, pp._bits(want)) for h in hosts)
                rec["x_exact"] = bool(torch.equal(_device_chips(x_next), pp._bits(_chips(x_host, mesh))))
                rec["pre_exact"] = bool(torch.equal(_device_chips(pre_next), pp._bits(_chips(pre_host, mesh))))
                rec["device_check"] = (
                    next(
                        r
                        for r in reversed(pipe.crossing_checks)
                        if r["phase"] == "prefill-replica" and r["boundary"] == b
                    )
                    if p["kv"]
                    else None
                )
                result["prefill"].append(rec)
                logger.info(f"prefill carry {rec}")
                ttnn.deallocate(x)
                ttnn.deallocate(pre)
            for state in states:
                state.advance(CHUNK)

        # ------------------------------------------------------------------ decode
        xw = C.HC_MULT * C.EMB_SIZE // tp
        for b, p in enumerate(plan):
            mesh = pipe.stages[b].mesh_device
            for r in range(REPS):
                host = {
                    "x": torch.randn(1, 1, ROWS * sp, xw * tp, generator=g),
                    "pre": torch.randn(1, 1, ROWS * sp, ttnn.TILE_SIZE * tp, generator=g),
                }
                outb = {
                    "x": _sharded(host["x"], mesh, ttnn.float32, ttnn.TILE_LAYOUT),
                    "pre": _sharded(host["pre"], mesh, ttnn.float32, ttnn.TILE_LAYOUT),
                }
                for source in p["kv"]:
                    w = int(states[b].kv[source].shape[-1])
                    host[f"rows{source}"] = torch.randn(1, 1, ROWS * sp, w * tp, generator=g).to(torch.bfloat16)
                    if source in p["index_k"]:
                        host[f"keys{source}"] = torch.randn(1, 1, ROWS * sp, C.INDEX_HEAD_DIM * tp, generator=g).to(
                            torch.bfloat16
                        )
                for name in [n for n in host if n.startswith(("rows", "keys"))]:
                    host[name][0, 0, ROWS - 1] = 0.0  # a sentinel slot's row: no group completed
                    outb[name] = _sharded(host[name], mesh, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                if p["topk"] is not None:
                    host["topk"] = torch.randint(0, 1 << 30, (1, 1, ROWS * sp, C.INDEX_TOPK * tp), generator=g)
                    outb["topk"] = _sharded(_u32(host["topk"]), mesh, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                if p["candidates"]:
                    k = C.CANDIDATE_TOPK_BLOCKS
                    host["cand"] = torch.randint(0, 1 << 30, (1, 1, ROWS * sp, k * tp), generator=g)
                    host["cand"][..., -k // 4 :] = SENTINEL
                    outb["cand"] = _sharded(_u32(host["cand"]), mesh, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                out = pipe.carry_decode(b, outb)
                ttnn.synchronize_device(meshes[b + 1])
                wall = time.perf_counter() - t0
                rec = {"boundary": b, "rep": r, "carry_and_check_s": round(wall, 4)}
                for name, h in host.items():
                    want = _chips(h, mesh)
                    want = pp._bits(want if want.is_floating_point() else _u32(want).to(torch.int64) & 0xFFFFFFFF)
                    got = _device_chips(out[name])
                    rec[f"{name}_vs_host"] = bool(torch.equal(got, want))
                rec["device_check"] = pipe.crossing_checks[-1]
                result["decode"].append(rec)
                logger.info(f"decode carry {rec}")
        ok = all(
            v
            for rec in result["prefill"] + result["decode"]
            for key, v in rec.items()
            if key.endswith(("_vs_host", "_exact"))
        )
        ok &= all(v["equal"] for rec in pipe.crossing_checks for v in rec.values() if isinstance(v, dict))
        result["all_exact"] = ok
        result["checks"] = len(pipe.crossing_checks)
        result["decode_carry_s_median"] = {
            f"{b}->{b + 1}": sorted(r["carry_and_check_s"] for r in result["decode"] if r["boundary"] == b)[REPS // 2]
            for b in range(STAGES - 1)
        }
        logger.info("V41_PP4_CROSSING_DELTAS_RESULT " + json.dumps(result))
        if OUT:
            save_json(OUT, result)
        assert ok, result
    except BaseException:
        logger.exception("test_v41_pp4_crossing_deltas failed")
        if OUT:
            save_json(OUT, result)
        raise
    finally:
        pipe.close()
        release_stages(mesh_device, meshes)
