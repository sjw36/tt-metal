# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replicated routed experts in the decode MoE (``tt/v41/expert_replica.py``): the unit test.

On stage 0 of the declared (4,8) parent, one layer's decode-shaped ``TtV41Moe`` (``V41_EP_TEST_LAYER``, its gate,
48 local experts and shared expert from the bfp4 cache ``V41_EP_TEST_CACHE``, read only; 64 rows a chip, the
decode tile repeated, ``users_per_rank`` = ``V41_EP_TEST_USERS`` real rows a rank under the batched decode's padding
config) runs ``V41_EP_TEST_TRIALS`` random decode tiles, then the same MoE with replication installed under each arm
of ``V41_EP_TEST_ARMS`` (``any``, ``partner12``) runs the same tiles. Recorded per arm:

* the output against the plain MoE's, bit for bit on every chip;
* the device's choice against :meth:`ReplicaPlan.choose` on the host: every virtual index equal;
* the busiest chip of each call (distinct experts a chip) without and with the replicas;
* the replica weights: replica 0 and 11 of every chip, gate / up / down, against the source chip's shard of the
  slot, value for value;
* the DRAM in use a chip before and after the install (``dram_bytes``).

With ``V41_EP_TEST_PIPE=1`` the routed expert FFN is
the pipelined reader (``moe_c1.install_pipe_ffn`` under the job's ``V41_EP_FFN_*`` switches) on a copy of the plain
MoE and on every arm's replicated MoE, installed after the replication as ``tt/v41/decode.py`` does and before any
call (the pipe's programs are built on an empty L1): each arm's output is then compared with the plain MoE's on the
pipe, bit for bit, and the plain pipe's with the plain grouped op's (equal or not, and the PCC).

One ``V41_EP_REPLICAS {json}`` line an arm; ``V41_EP_TEST_OUT`` the JSON. The test fails on a choice mismatch or a
replica weight mismatch; output differences are recorded, not failed (the ``any`` arm regroups sums by design).
"""

import copy
import json
import os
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
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.tt.v41 import expert_replica as R
from models.demos.deepseek_v3_d_p.tt.v41 import moe_c1
from models.demos.deepseek_v3_d_p.tt.v41.moe import TtV41Moe

LAYER = int(os.environ.get("V41_EP_TEST_LAYER", "1"))
CACHE = Path(os.environ.get("V41_EP_TEST_CACHE", "/data2/v41-ttnn-cache/real-20e41385b3a0e51f5872-mesh2x4"))
TRIALS = int(os.environ.get("V41_EP_TEST_TRIALS", "16"))
USERS = int(os.environ.get("V41_EP_TEST_USERS", "4"))
ARMS = [a for a in os.environ.get("V41_EP_TEST_ARMS", "partner12,any").split(",") if a]
OUT = os.environ.get("V41_EP_TEST_OUT", "")
PIPE = os.environ.get("V41_EP_TEST_PIPE", "0") == "1"
ROWS, MOE_ROWS = 32, 64


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def build(stage: Any) -> TtV41Moe:
    """The decode MoE as ``tt/v41/decode.py`` builds it (shared expert and dispatch in sequence), from the cache."""
    build_moe = TtPrefillBlock._build_moe

    def sequential(*args, **kwargs):
        return build_moe(*args, **{**kwargs, "overlap_shared_expert_with_dispatch": False})

    sp = tuple(stage.shape)[0]
    with mock.patch.object(TtPrefillBlock, "_build_moe", staticmethod(sequential)):
        moe = TtV41Moe(
            stage, C, LAYER, {}, MOE_ROWS * sp, routed_expert_weights_dtype=ttnn.bfloat4_b, weight_cache_path=CACHE
        )
    moe.moe.shared_expert.topology = ttnn.Topology.Linear
    return moe


def tiles(stage: Any, seed: int) -> Any:
    """A decode tile a rank: rows 0 .. USERS - 1 random, the other rows zero, repeated to MOE_ROWS rows."""
    sp, tp = tuple(stage.shape)
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(sp, ROWS, C.EMB_SIZE)
    x[:, :USERS] = torch.randn(sp, USERS, C.EMB_SIZE, generator=g)
    x = torch.cat([x] * (MOE_ROWS // ROWS), dim=1).reshape(1, 1, sp * MOE_ROWS, C.EMB_SIZE)
    return ttnn.from_torch(
        x.to(torch.bfloat16),
        device=stage,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(stage, (sp, tp), dims=(2, 3)),
    )


def run(moe: TtV41Moe, stage: Any, pc: Any, seed: int) -> list[torch.Tensor]:
    x = tiles(stage, seed)
    out = moe(x, actual_isl=USERS, padding_config=pc)
    ttnn.synchronize_device(stage)
    host = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]
    ttnn.deallocate(out)
    return host


def chips_of(t: Any) -> list[torch.Tensor]:
    return [
        ttnn.to_torch(c, dtype=torch.int32).reshape(-1, C.NUM_EXPERTS_PER_TOKEN) for c in ttnn.get_device_tensors(t)
    ]


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(), indirect=True)
def test_v41_ep_replicas(mesh_device: Any, device_params: Any) -> None:
    assert tuple(mesh_device.shape) == PARENT_SHAPE, tuple(mesh_device.shape)
    stages = carve_stages(mesh_device)
    stage = stages[0]
    sp, tp = tuple(stage.shape)
    result: dict[str, Any] = {
        "label": "EP_REPLICAS",
        "layer": LAYER,
        "trials": TRIALS,
        "users_per_rank": USERS,
        "cache": str(CACHE),
        "pipe": PIPE,
        "arms": {},
    }
    failures: list[str] = []
    try:
        moe = build(stage)
        pc = ttnn.from_torch(
            torch.tensor([[USERS, 0]] * sp, dtype=torch.int32),
            device=stage,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(stage, dims=(0, None), mesh_shape=stage.shape),
        )

        def install(arm: str):
            rep = copy.copy(moe)
            before = dram_bytes(stage)
            plan = R.install_replication(rep, LAYER, CACHE, arm)
            if PIPE:
                moe_c1.install_pipe_ffn(rep)
            ttnn.synchronize_device(stage)
            return rep, plan, before, dram_bytes(stage)

        if PIPE:
            piped = copy.copy(moe)
            piped.moe = copy.copy(moe.moe)
            moe_c1.install_pipe_ffn(piped)
            installed = {arm: install(arm) for arm in ARMS}
        plain = [run(moe, stage, pc, s) for s in range(TRIALS)]
        repeat = run(moe, stage, pc, 0)
        result["plain_repeat_bit_identical"] = all(torch.equal(a, b) for a, b in zip(plain[0], repeat))
        ref = plain
        if PIPE:
            ref = [run(piped, stage, pc, s) for s in range(TRIALS)]
            again = run(piped, stage, pc, 0)
            result["pipe_repeat_bit_identical"] = all(torch.equal(a, b) for a, b in zip(ref[0], again))
            result["pipe_vs_grouped_bit_identical"] = sum(
                all(torch.equal(a, b) for a, b in zip(p, q)) for p, q in zip(plain, ref)
            )
            result["pipe_vs_grouped_pcc_min"] = round(
                min(pcc(a, b) for p, q in zip(plain, ref) for a, b in zip(p, q)), 6
            )
            logger.info(
                "V41_EP_REPLICAS pipe: "
                + json.dumps({k: v for k, v in result.items() if k.startswith("pipe") or k.startswith("plain")})
            )
        for arm in ARMS:
            rep, plan, before, after = installed[arm] if PIPE else install(arm)
            gate = rep.moe.gate
            gate.keep = True
            rec: dict[str, Any] = {
                "arm": arm,
                "virtual_experts": plan.EV,
                "dram_bytes_before": before,
                "dram_bytes_after": after,
                "dram_bytes_added": None if before is None or after is None else after - before,
                "calls": [],
            }
            # the replica weights against their sources, replicas 0 and 11 of every chip
            src, r = moe.moe.routed_expert, rep.moe.routed_expert
            bad = 0
            for i in (0, R.REPLICAS_PER_CHIP - 1):
                for w in ("gate_projs", "up_projs", "down_projs"):
                    got = ttnn.get_device_tensors(getattr(r, w)[plan.epc + i])
                    for d in range(plan.chips):
                        s = plan.on_chip[d][i]
                        mi = lambda c: (c % sp) * tp + c // sp  # noqa: E731  stage chip -> row-major mesh index
                        want = ttnn.get_device_tensors(getattr(src, w)[s % plan.epc])[mi(s // plan.epc)]
                        bad += int(not torch.equal(ttnn.to_torch(got[mi(d)]), ttnn.to_torch(want)))
            rec["replica_shards_checked"] = 2 * 3 * plan.chips
            rec["replica_shards_differing"] = bad
            if bad:
                failures.append(f"{arm}: {bad} replica shards differ from their sources")
            same_out, choice_bad = 0, 0
            for s in range(TRIALS):
                out = run(rep, stage, pc, s)
                ident = all(torch.equal(a, b) for a, b in zip(ref[s], out))
                same_out += int(ident)
                gi, vi = gate.last
                g_chips, v_chips = chips_of(gi), chips_of(vi)
                ttnn.deallocate(gi)
                ttnn.deallocate(vi)
                # stage chips: mesh row r is SP rank r; every TP column holds its rank's rows
                ranks = [g_chips[r * tp] for r in range(sp)]
                selected = sorted({int(e) for t in ranks for e in t.flatten() if int(e) < plan.E})
                choice = plan.choose(selected)
                for m in range(sp * tp):
                    want = g_chips[m].clone()
                    for idx, e in enumerate(want.flatten().tolist()):
                        want.view(-1)[idx] = choice[e] if e < plan.E else plan.EV
                    choice_bad += int(not torch.equal(want, v_chips[m]))
                today = [0] * plan.chips
                for e in selected:
                    today[e // plan.epc] += 1
                after_n = [0] * plan.chips
                for e in selected:
                    after_n[choice[e] // plan.epcv] += 1
                diff = max(float((a.float() - b.float()).abs().max()) for a, b in zip(ref[s], out))
                rec["calls"].append(
                    {
                        "seed": s,
                        "D": len(selected),
                        "busiest_today": max(today),
                        "busiest_replicated": max(after_n),
                        "bit_identical": ident,
                        "max_abs_diff": diff,
                    }
                )
            rec["outputs_bit_identical"] = f"{same_out} of {TRIALS}"
            rec["choice_mismatching_chip_calls"] = choice_bad
            if choice_bad:
                failures.append(f"{arm}: the device choice differs from the host's on {choice_bad} chip-calls")
            calls = rec["calls"]
            rec["mean_busiest_today"] = round(sum(c["busiest_today"] for c in calls) / len(calls), 3)
            rec["mean_busiest_replicated"] = round(sum(c["busiest_replicated"] for c in calls) / len(calls), 3)
            rec["mean_D"] = round(sum(c["D"] for c in calls) / len(calls), 3)
            gate.keep = False
            logger.info("V41_EP_REPLICAS " + json.dumps({k: v for k, v in rec.items() if k != "calls"}))
            result["arms"][arm] = rec
            if OUT:
                save_json(OUT, result)
    finally:
        if OUT:
            save_json(OUT, result)
        release_stages(mesh_device, stages)
    assert not failures, failures
