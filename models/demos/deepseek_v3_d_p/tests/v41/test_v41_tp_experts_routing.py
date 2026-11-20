# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The routing a PP4 decode step really selects, recorded.

Tensor-parallel experts stream
one slice of every *distinct* expert a layer's eight users select, on every chip; expert parallelism streams the whole
experts each chip owns, and the step waits for the chip that owns the most. Both costs are functions of the routing,
so this records it: ``test_v41_pp4_decode.test_v41_pp4_decode`` run unchanged (the caller sets its ``V41_PP4_*``
knobs; it must run eagerly, ``V41_PP4_DEC_TRACE=0``, since a readback cannot sit inside a trace capture) with
``TtMoe._dump_routing`` replaced for the run by a hook that keeps every untraced MoE call's top-k slot ids on the host
(the gate's output, composed over the SP rows as the tree's own dump composes it; device slots, so slot ``s`` lives on
the stage's linear chip ``s // 48``). ``V41_TE_ROUTING_OUT`` (a ``.pt``) gets the list: one entry a MoE call, its
layer, its rows and the ids (the pad rows carry the sentinel 384). Not a timing: every MoE call adds a device sync.
"""

import os
from typing import Any
from unittest import mock

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.v41 import test_v41_pp4_decode as dec
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe import TtMoe

OUT = os.environ.get("V41_TE_ROUTING_OUT", "")
RECORDS: list[dict[str, Any]] = []


def _keep_routing(self, indices, scores, actual_start, cache_user_id, traced) -> None:
    if traced:
        return
    composer = ttnn.create_mesh_composer(
        self.mesh_device,
        config=ttnn.MeshComposerConfig(dims=(0, -1), mesh_shape_override=ttnn.MeshShape(self.mesh_device.shape[0], 1)),
    )
    ids = ttnn.to_torch(indices, mesh_composer=composer).reshape(-1, self.num_experts_per_tok).to(torch.int32)
    RECORDS.append(
        {
            "call": len(RECORDS),
            "layer": int(self.layer_idx),
            "rows": int(ids.shape[0]),
            "sp": int(self.mesh_device.shape[0]),
            "experts_per_chip": int(self.experts_per_chip),
            "ids": ids,
        }
    )


@pytest.mark.timeout(int(os.environ.get("V41_PP4_TIMEOUT", 3 * 3600)))
@pytest.mark.parametrize(
    "mesh_device, device_params", galaxy_meshes(trace_region_size=dec.TRACE_REGION_MB * 1024 * 1024), indirect=True
)
def test_v41_tp_experts_routing(mesh_device, device_params):
    assert OUT, "set V41_TE_ROUTING_OUT"
    assert not dec.TRACE, "the routing hook reads back every MoE call: run with V41_PP4_DEC_TRACE=0"
    try:
        with mock.patch.object(TtMoe, "_dump_routing", _keep_routing):
            dec.test_v41_pp4_decode(mesh_device, device_params)
    finally:
        torch.save(RECORDS, OUT)
        logger.info(f"V41_TE_ROUTING {len(RECORDS)} MoE calls recorded to {OUT}")
