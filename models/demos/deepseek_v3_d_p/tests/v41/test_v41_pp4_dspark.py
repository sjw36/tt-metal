# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter on PP4's stage 3 (a (2,4) child mesh) against the vendored reference: test_dspark_drafter's
gate, unchanged, on the stage the drafter lives on under the literal cut (its taps are L37-39, stage 3's).

The parent mesh is carved as every PP4 test carves it
(mapping_pp4_support.carve_stages) and ``test_dspark_drafter``'s body runs on ``V41_PP4_DSPARK_STAGE`` (3) alone:
the reference prefill and ring seeding on the host, the device drafter built from the checkpoint (its routed experts
converted on the first run into ``dspark_cache_dir`` under ``V41_PP4_DSPARK_CACHE``, this branch's own root: the
shared ``TT_V41_WEIGHT_CACHE`` is never written), the drafts of ``V41_DSD_STEPS`` positions compared id by id and by
PCC, the DRAM a chip before and after. ``V41_DSD_*`` are that test's knobs.
"""

import os
from pathlib import Path

import pytest

from models.demos.deepseek_v3_d_p.tests.v41 import test_dspark_drafter as sd3
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import carve_stages, release_stages

STAGE = int(os.environ.get("V41_PP4_DSPARK_STAGE", 3))


def dspark_cache_root() -> Path:
    """The drafter's device-weight cache root under PP4: ``V41_PP4_DSPARK_CACHE`` (required: the shared root holds
    only mesh8x4 drafter caches, and a branch converts into its own)."""
    root = os.environ.get("V41_PP4_DSPARK_CACHE")
    assert root, "set V41_PP4_DSPARK_CACHE to this branch's own drafter cache root"
    return Path(root)


@pytest.mark.timeout(int(os.environ.get("V41_DSD_TIMEOUT", 3600)))
@pytest.mark.parametrize("mesh_device, device_params", galaxy_meshes(trace_region_size=sd3.TRACE_REGION), indirect=True)
def test_v41_pp4_dspark(mesh_device, device_params):
    meshes = carve_stages(mesh_device)
    try:
        sd3.WEIGHT_CACHE = dspark_cache_root()  # the module-level name the drafter's build reads
        sd3.test_dspark_drafter(meshes[STAGE], device_params)
    finally:
        release_stages(mesh_device, meshes)
