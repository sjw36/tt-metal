# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""``post_combine_reduce``'s ``emb_split`` (``V41_DECODE_PCR_SPLIT``, tt/v41/moe_reduce.py) against the unsplit op, bit for
bit, on the decode MoE's tile.

``test_v41_moe_tail.py``'s inputs at the decode MoE's 64 rows (two 32-token chunks): a random combine buffer whose
off rows (the slot's expert outside the chip's dispatch group) hold NaN, random bf16 scores, random indices with the
first ``REAL`` rows real and the rest the sentinel, the production dispatch table. Bar: every chip's output equal to
the unsplit op's (``torch.equal`` on the bf16 values; the split changes only which core computes an element), for
splits 5 (1,024 columns a core) and 1 against itself on a second call (determinism). Both splits are timed eagerly
and, since an eager call on the 32-chip mesh is host-dispatch bound (~170 us whatever the split),
traced: ``ITERS`` calls captured once and replayed, wall over
calls, the device's time a call.

Run: pytest models/demos/deepseek_v3_d_p/tests/v41/test_v41_pcr_split.py -k fabric2d-mesh-4x8
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping
from models.demos.deepseek_v3_d_p.tt.moe.tt_dispatch import TtDispatchModule

E, K, H = 384, 6, 5120
ITERS = 20


def _replicated(mesh_device, host, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(
        host,
        device=mesh_device,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=64 * 1024 * 1024), indirect=True)
@pytest.mark.parametrize("T, REAL", [(64, 4), (64, 8), (64, 64), (32, 8)])
def test_v41_pcr_split_bit_identical(mesh_device, device_params, T, REAL):
    sp, tp = tuple(mesh_device.shape)
    torch.manual_seed(13 + T + REAL)
    table = ExpertMapping.create_dispatch_table(E, sp, tp)
    tt_table = TtDispatchModule.shard_expert_dispatch_table(mesh_device, table, dispatch_axis=0)
    indices = torch.full((T, K), E, dtype=torch.int64)
    indices[:REAL] = torch.stack([torch.randperm(E)[:K] for _ in range(REAL)])
    scores = (torch.rand(T, K) * 0.5).bfloat16()
    scores[REAL:] = 0
    combine = (torch.randn(T, K, H) * torch.exp2(torch.randint(-8, 8, (T, K, 1)).float())).bfloat16()
    tt_indices = _replicated(mesh_device, indices.to(torch.int32), ttnn.uint16)
    tt_scores = _replicated(mesh_device, scores, ttnn.bfloat16)
    per_group = []
    for g in range(tp):
        on = table[g][indices] >= 0
        poisoned = combine.clone()
        poisoned[~on] = float("nan")
        per_group.append(poisoned)
    host = torch.stack([c for _ in range(sp) for c in per_group])
    tt_combine = ttnn.from_torch(
        host.reshape(sp, tp, T, K, H),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(0, 1)),
    )
    tt_combine = ttnn.reshape(tt_combine, (1, 1, T, K, H))

    def pcr(split, batch=0):
        return ttnn.experimental.deepseek_prefill.post_combine_reduce(
            tt_combine,
            ttnn.reshape(tt_scores, (1, 1, T, K, 1)),
            ttnn.reshape(tt_indices, (1, T, K)),
            tt_table,
            expert_dim=3,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            emb_split=split,
            read_batch=batch,
        )

    def host_of(t):
        return [ttnn.to_torch(d).reshape(T, H) for d in ttnn.get_device_tensors(t)]

    base = host_of(pcr(1))
    again = host_of(pcr(1))
    split = host_of(pcr(5))
    batched = {cfg: host_of(pcr(*cfg)) for cfg in ((1, 1), (5, 1))}
    for cfg, outs in batched.items():
        for chip, (b, o) in enumerate(zip(base, outs)):
            assert torch.equal(
                o, b
            ), f"chip {chip}: split {cfg[0]} read_batch 1 differs at {int((o != b).sum())} elements"
    for chip, (b, a, s) in enumerate(zip(base, again, split)):
        assert not torch.isnan(b).any(), f"chip {chip}: NaN in the unsplit sum"
        assert torch.equal(a, b), f"chip {chip}: the unsplit op is not deterministic"
        assert torch.equal(s, b), f"chip {chip}: emb_split 5 differs at {int((s != b).sum())} of {s.numel()} elements"
    cfgs = ((1, 0), (5, 0), (1, 1), (5, 1))
    timings = {}
    for n in cfgs:
        pcr(*n)
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            pcr(*n)
        ttnn.synchronize_device(mesh_device)
        timings[n] = (time.perf_counter() - t0) / ITERS * 1e6
    traced = {}
    for n in cfgs:
        outs = []
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        for _ in range(ITERS):
            outs.append(pcr(*n))
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        walls = []
        for _ in range(5):
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            walls.append(time.perf_counter() - t0)
        traced[n] = sorted(walls)[len(walls) // 2] / ITERS * 1e6
        ttnn.release_trace(mesh_device, tid)
        for t in outs:
            ttnn.deallocate(t)
    logger.info(
        f"post_combine_reduce T={T} REAL={REAL} (split, read_batch): eager us a call "
        + ", ".join(f"{k} {v:.1f}" for k, v in timings.items())
        + "; traced us a call "
        + ", ".join(f"{k} {v:.1f}" for k, v in traced.items())
    )
