# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The inherited V4.1 correctness gates, run on one carved (2,4) stage of the (4,8) parent.

Every inherited gate id of this layout (``fabric2d-mesh-4x8``) opens the parent and runs the model at SP=4 / TP=8,
which the tree cannot build attention for, and a standalone 8-chip
mesh is refused on a 32-chip Galaxy by the conftest. A stage of this mapping is a (2,4) child, SP=2 / TP=4 -- the
LoudBox shape the gates were written on (``fabric2d-mesh-2x4``) -- so the gates' own test bodies are called here
with the carved stage as their mesh: the same cases, the same CPU-oracle caches (mesh-independent), the same bars
and the same log lines, so the gate checks judge them unchanged.

* ``V41_PP4_GATE``        ``production`` (test_transformer_v41.test_v41_transformer_production: bit-identical
                          repeated prefill, per-layer free-running drift against the oracle, and for the long
                          cases the teacher-forced block and carry acceptance at the last chunk) or ``trace``
                          (test_v41_trace.test_v41_prefill_trace: traced replay == untraced, bit for bit, logits
                          and every state tensor, and no host transfer in the chunk forward) or ``moe``
                          (test_moe_v41.test_v41_moe on the real layer-2 weights: the G1 bars on gate logits,
                          selected scores, top-6 recall, the routed and shared outputs and the final output, and
                          bit-identical repeats; its cases are the routed experts' dtypes, ``bfp8`` and ``bfp4``.
                          The MoE converts its experts in process and writes no weight cache. Run one dtype a
                          process: a routed-expert FFN program compiled after the first reduce-scatter is
                          rejected at compile)
* ``V41_PP4_GATE_CASES``  comma-separated cases of that gate (default: all of them)
* ``V41_PP4_STAGE``       which of the four children (default 0)
"""

import os

import pytest

from models.demos.deepseek_v3_d_p.tests.v41 import test_moe_v41 as tm
from models.demos.deepseek_v3_d_p.tests.v41 import test_transformer_v41 as tt
from models.demos.deepseek_v3_d_p.tests.v41 import test_v41_trace as tr
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import STAGE_SHAPE, carve_stages, release_stages

GATE = os.environ.get("V41_PP4_GATE", "production")
STAGE = int(os.environ.get("V41_PP4_STAGE", 0))
_DEFAULT = {
    "production": list(tt.PRODUCTION_CASES),
    "trace": [c for c, v in tr.PREFILL_CASES.items() if v[0] == "real"],
    "moe": ["bfp4"],
}
CASES = [c for c in os.environ.get("V41_PP4_GATE_CASES", ",".join(_DEFAULT[GATE])).split(",") if c.strip()]


def _differences(name, expected, actual):
    """test_v41_trace._differences, whose row-range report raises on a 2-D tensor (the scored logits) instead of
    naming it: the same verdict, every unequal tensor named with its count and worst difference."""
    import torch

    out = []
    for k, want in expected.items():
        got = actual[k]
        if torch.equal(want, got):
            continue
        diff = (want.float() - got.float()).abs()
        out.append(f"{name}: {k} ({int((want != got).sum())} values of {want.numel()}, max |diff| {float(diff.max())})")
    return out


class _StackGuard(tr.HostWriteGuard):
    def count(self, forward):
        import traceback

        from loguru import logger

        import ttnn

        real = ttnn.from_torch

        def logged(*a, **k):
            if self.active:
                logger.warning("host transfer in the chunk forward:\n" + "".join(traceback.format_stack(limit=14)))
            return real(*a, **k)

        ttnn.from_torch = logged
        try:
            return super().count(forward)
        finally:
            ttnn.from_torch = real


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 6 * 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=tr.TRACE_REGION), indirect=True)
def test_v41_pp4_gates(mesh_device, device_params, monkeypatch):
    stages = carve_stages(mesh_device)
    stage = stages[STAGE]
    assert tuple(stage.shape) == STAGE_SHAPE
    try:
        for case in CASES:
            if GATE == "production":
                assert case in tt.PRODUCTION_CASES, case
                tt.test_v41_transformer_production(stage, device_params, "real", case)
            elif GATE == "trace":
                assert case in tr.PREFILL_CASES, case
                # test_v41_trace._replay_phases (the phase timing report, not a judged check) calls
                # ``trace._zeros``, which V41PrefillTrace does not have: only the model does (transformer.py). The
                # replay's own reset uses the model's; this gives the report the same one.
                from models.demos.deepseek_v3_d_p.tt.v41.transformer import V41PrefillTrace

                monkeypatch.setattr(V41PrefillTrace, "_zeros", lambda self, t: self.model._zeros(t), raising=False)
                # say where a host transfer inside the chunk forward comes from (the gate records only its name)
                monkeypatch.setattr(tr, "HostWriteGuard", _StackGuard)
                monkeypatch.setattr(tr, "_differences", _differences)
                tr.test_v41_prefill_trace(stage, device_params, case, monkeypatch)
            elif GATE == "moe":
                assert case in tm.EXPERT_DTYPES, case
                assert len(CASES) == 1, f"one routed-expert dtype a process, not {CASES}"
                tm.test_v41_moe(stage, device_params, "real", case)
            else:
                raise AssertionError(f"V41_PP4_GATE={GATE!r}: production, trace or moe")
    finally:
        release_stages(mesh_device, stages)
