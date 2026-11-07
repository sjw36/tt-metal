# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The candidate list across a PP4 boundary, on the pipeline's own carry code, bit for bit. No weights.

Past
CANDIDATE_TOPK_BLOCKS x CANDIDATE_BLOCK_SIZE = 16,384 rows the candidate source publishes ``CandidateBlocks.ids``,
and the literal cut's boundary 2 -> 3 must carry it to L32 and L36. tests/v41/pp4_pipeline carries it in the
boundary's uint32 selection pair (``sel``) beside the top-k of index source 28. This test opens boundary 2 -> 3's
selection pair and decode-stream pair as the pipeline opens them, with nothing else, and drives the pipeline's own
methods on synthetic lists:

* **prefill** (``PP4Pipeline._carry_selection``): a chunk's ids [1, 1, 640, 2048] a chip (distinct on every chip,
  each row a descending-score list with a sentinel tail of its own length) beside a full-width top-k [1, 1, 640,
  512], then beside a narrow one (511 wide: a short prompt's), then a chunk that publishes ``CandidateBlocks(None)``
  (which must cross as that object, holding no tensor);
* **decode** (``PP4Pipeline.carry_decode`` and ``StageDecoder``'s packing): the out-buffer ``cand`` [1, 1, 32, 2048]
  with every user's row, the step's top-k [1, 1, 32, 512] and the 32-row stream and pre-mix.

Each carry is judged three ways: what arrived on every chip of stage 3 against what left the same chip of stage 2
(``V41_PP4_CHECK_CROSSING``'s check, forced on), against the host tensor it was made from, and, for the decode, the
stream as well. Repeated ``V41_PP4_REPS`` times (each case's wall, host staging and checks included, is recorded;
it is not a carry's price, which the pipeline runs measure).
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
    carve_stages,
    cut_layers,
    release_stages,
    save_json,
)
from models.demos.deepseek_v3_d_p.tt.v41.decode import ROWS
from models.demos.deepseek_v3_d_p.tt.v41.indexer import CandidateBlocks

CHUNK = int(os.environ.get("V41_PP4_CHUNK", 5120))
REPS = int(os.environ.get("V41_PP4_REPS", 5))
USERS = int(os.environ.get("V41_PP4_USERS_PER_RANK", 16))
OUT = os.environ.get("V41_PP4_OUT")
B = 2  # boundary 2 -> 3: source 20's list, under the literal cut
SENTINEL = 0xFFFFFFFF


class _State:
    def __init__(self):
        self.selection = {}


class _Stage:
    def __init__(self, mesh):
        self.mesh_device = mesh


def _lists(rows: int, width: int, chips: int, seed: int) -> torch.Tensor:
    """[chips, rows, width] int64: per row a list of distinct block ids below 2^31 with a sentinel tail."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 1 << 30, (chips, rows, width), generator=g, dtype=torch.int64)
    tail = torch.randint(0, width // 4, (chips, rows, 1), generator=g)
    col = torch.arange(width).view(1, 1, width)
    return torch.where(col >= width - tail, torch.full_like(ids, SENTINEL), ids)


def _to_mesh(t: torch.Tensor, mesh) -> ttnn.Tensor:
    """[chips, r, w] host lists -> a uint32 row-major tensor whose chip i (device order) holds t[i] as [1, 1, r, w]."""
    sp, tp = tuple(mesh.shape)
    chips, r, w = t.shape
    glob = t.view(sp, tp, r, w).permute(0, 2, 1, 3).reshape(1, 1, sp * r, tp * w)  # rows over SP, columns over TP
    as_i32 = glob.to(torch.int64).where(glob < (1 << 31), glob - (1 << 32)).to(torch.int32)
    return ttnn.from_torch(
        as_i32,
        device=mesh,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, (sp, tp), dims=(2, 3)),
    )


def _host(t: ttnn.Tensor) -> torch.Tensor:
    """Per-chip [chips, r, w] int64 (uint32 values) of a device tensor."""
    return pp.chip_tensors(t).to(torch.int64).reshape(-1, int(t.shape[-2]), int(t.shape[-1])) & 0xFFFFFFFF


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 1800)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_pp4_candidate_crossing(mesh_device, device_params):
    meshes = carve_stages(mesh_device)
    sender, receiver = meshes[B], meshes[B + 1]
    sp, tp = tuple(sender.shape)
    chips, rows = sp * tp, CHUNK // (sp * tp)
    plan = pp.stage_plan([cut_layers("literal", s) for s in range(STAGES)])
    cols = pp.selection_columns(plan[B])
    result = {
        "label": "PP4_CANDIDATE_CROSSING",
        "boundary": f"{B}->{B + 1}",
        "plan": plan,
        "selection_columns": {k: list(v) for k, v in cols.items()},
        "reps": REPS,
        "cases": [],
    }
    assert plan[B]["candidates"] and plan[B]["topk"] == 28, plan[B]
    assert not any(p["candidates"] for i, p in enumerate(plan) if i != B), plan
    # a pipeline object with only what the carries touch: the boundary, its plan, the fixed sender buffers
    pipe = object.__new__(pp.PP4Pipeline)
    pipe.plan, pipe.sel_cols = plan, [pp.selection_columns(p) for p in plan]
    pipe.stages = [_Stage(m) for m in meshes]
    pipe.crossing_checks = []
    bd = pp.Boundary(sender, receiver, B)
    pipe.boundaries = {B: bd}
    width_sel = max(e for _, e in cols.values())
    xw = C.HC_MULT * C.EMB_SIZE // tp + ttnn.TILE_SIZE
    pp.CHECK_CROSSING = True
    try:
        bd.open("sel", (1, 1, rows, width_sel), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "sharded")
        bd.open("dxp", (1, 1, ttnn.TILE_SIZE, xw), ttnn.float32, ttnn.TILE_LAYOUT, "sharded")
        wide = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, rows, width_sel]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, sender, ttnn.DRAM_MEMORY_CONFIG
        )
        pipe._sel_wide = {B: wide}
        pipe.decode_envelopes = {B: {"sel": wide}}
        k = C.CANDIDATE_TOPK_BLOCKS

        def case(name, fn):
            times = []
            for rep in range(REPS):
                ttnn.synchronize_device(sender)
                ttnn.synchronize_device(receiver)
                t0 = time.perf_counter()
                rec = fn(rep)
                ttnn.synchronize_device(receiver)
                times.append(time.perf_counter() - t0)
            rec.update({"name": name, "case_s": [round(t, 5) for t in times]})  # host staging and checks included
            result["cases"].append(rec)
            logger.info(f"candidate crossing {rec}")

        # --- prefill: the list beside the top-k (full width, then a short prompt's narrow one), then no list
        def prefill(topk_width, with_list):
            def fn(rep):
                state, nxt = _State(), _State()
                host_topk = _lists(rows, topk_width, chips, 100 + rep)
                state.selection["topk"] = _to_mesh(host_topk, sender)
                host_ids = None
                if with_list:
                    host_ids = _lists(rows, k, chips, 200 + rep)
                    state.selection["candidates"] = CandidateBlocks(_to_mesh(host_ids, sender))
                else:
                    state.selection["candidates"] = CandidateBlocks(None)
                pipe._carry_selection(B, state, nxt)
                got_topk = _host(nxt.selection["topk"])
                rec = {"topk_vs_host": bool(torch.equal(got_topk, host_topk)), "topk_shape": list(got_topk.shape)}
                cand = nxt.selection["candidates"]
                if with_list:
                    got = _host(cand.ids)
                    rec.update(
                        {
                            "ids_vs_host": bool(torch.equal(got, host_ids)),
                            "ids_shape": list(got.shape),
                            "ids_sentinels": int(got.eq(SENTINEL).sum()),
                            "chips_distinct": len({hash(c.numpy().tobytes()) for c in got}) == chips,
                        }
                    )
                else:
                    rec["none_crosses_as_object"] = cand is state.selection["candidates"] and cand.ids is None
                rec["device_check"] = pipe.crossing_checks[-1]
                return rec

            return fn

        case("prefill list + top-k 512", prefill(C.INDEX_TOPK, True))
        case("prefill list + top-k 511", prefill(C.INDEX_TOPK - 1, True))
        case("prefill no list (CandidateBlocks(None)) + top-k 512", prefill(C.INDEX_TOPK, False))

        # --- decode: every user's row of the out-buffer, beside the step's top-k and the 32-row stream
        def decode(rep):
            host_ids = _lists(ROWS, k, chips, 300 + rep)
            host_ids[:, USERS:, :] = SENTINEL  # rows past the rank's users are never written by the step
            host_topk = _lists(ROWS, C.INDEX_TOPK, chips, 400 + rep)
            x = torch.randn(1, 1, ROWS * sp, (xw - ttnn.TILE_SIZE) * tp, generator=torch.Generator().manual_seed(rep))
            pre = torch.randn(1, 1, ROWS * sp, ttnn.TILE_SIZE * tp, generator=torch.Generator().manual_seed(9 + rep))
            mapper = ttnn.ShardTensor2dMesh(sender, (sp, tp), dims=(2, 3))
            outb = {
                "x": ttnn.from_torch(x, device=sender, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper),
                "pre": ttnn.from_torch(
                    pre, device=sender, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
                ),
                "topk": _to_mesh(host_topk, sender),
                "cand": ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, ROWS, k]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, sender, ttnn.DRAM_MEMORY_CONFIG
                ),
            }
            # the stage decoder's packing (pp4_decode.StageDecoder._forward): user u's [1, 1, 1, k] list into row u
            ttnn.copy(_to_mesh(torch.full((chips, ROWS, k), SENTINEL, dtype=torch.int64), sender), outb["cand"])
            source = _to_mesh(host_ids, sender)
            for u in range(USERS):
                row = ttnn.slice(source, [0, 0, u, 0], [1, 1, u + 1, k])
                ttnn.experimental.slice_write(row, outb["cand"], [0, 0, u, 0], [1, 1, u + 1, k], [1, 1, 1, 1])
            out = pipe.carry_decode(B, outb)
            got = _host(out["cand"])
            # the receiving stage's unpacking: user u's list is row u
            per_user = all(
                torch.equal(_host(ttnn.slice(out["cand"], [0, 0, u, 0], [1, 1, u + 1, k]))[:, 0], host_ids[:, u])
                for u in range(USERS)
            )
            x_back = pp.chip_tensors(out["x"])
            x_sent = pp.chip_tensors(outb["x"])
            return {
                "ids_vs_host": bool(torch.equal(got, host_ids)),
                "per_user_rows_vs_host": per_user,
                "topk_vs_host": bool(torch.equal(_host(out["topk"]), host_topk)),
                "x_exact": bool(torch.equal(x_back, x_sent)),
                "device_check": pipe.crossing_checks[-1],
            }

        case("decode list + top-k + stream", decode)
        result["bytes_a_chip"] = dict(bd.bytes)
        ok = all(
            all(v for key, v in c.items() if key.endswith(("_vs_host", "_exact", "_as_object")) or key == "chips_distinct")
            for c in result["cases"]
        )
        result["all_exact"] = ok
        logger.info("V41_PP4_CANDIDATE_CROSSING_RESULT " + json.dumps(result))
        if OUT:
            save_json(OUT, result)
        assert ok, result["cases"]
    except BaseException:
        logger.exception("test_v41_pp4_candidate_crossing failed")
        if OUT:
            save_json(OUT, result)
        raise
    finally:
        bd.close()
        release_stages(mesh_device, meshes)
