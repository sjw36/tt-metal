# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Write a replica set's cache without a device (``tt/v41/expert_replica.py`` ``build_cache``).

usage: V41_EP_REPLICAS=partner12 V41_SKM_REPLICAS=<set.json> python3 replica_cache_build.py [src_root] [layers a-b]

The arm is ``expert_replica.ARM`` (the set file's name under ``V41_SKM_REPLICAS``), the cache ``_cache_dir``. Files
already present are read, not rewritten. Then, as a check, replicas 0 and 11 of layers 0, 20 and 39, gate / up /
down, are compared value for value on every chip with the source cache's shard of their slot (the unit test's check,
``test_v41_ep_replicas.py``). ``ttnn.load_tensor`` opens the cluster: run it through the queue."""

import sys
import time
from pathlib import Path

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41 import expert_replica as R

ROWS, COLS = 2, 4


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "/data2/v41-ttnn-cache/real-20e41385b3a0e51f5872-mesh2x4")
    a, _, b = (sys.argv[2] if len(sys.argv) > 2 else "0-39").partition("-")
    layers = range(int(a), int(b or a) + 1)
    assert R.ARM != "0", "set V41_EP_REPLICAS (and V41_SKM_REPLICAS for a set file)"
    dst = R._cache_dir(src, R.ARM)
    print(f"arm {R.ARM}, set {R.SET_FILE or 'the profile'}, source {src}, cache {dst}, layers {layers.start}-{layers.stop - 1}")
    t0 = time.time()
    n = R.build_cache(R.ARM, src, layers, ROWS, COLS)
    files = sorted(dst.glob("layer_*.tensorbin"))
    print(f"built: {n} files visited in {time.time() - t0:.1f} s; the cache holds {len(files)} files, "
          f"{sum(f.stat().st_size for f in files)} bytes")

    def mesh_index(d: int) -> int:
        return (d % ROWS) * COLS + d // ROWS

    bad = checked = 0
    for layer in (0, 20, 39):
        if layer not in layers:
            continue
        plan = R.ReplicaPlan(layer, R.ARM, chips=ROWS * COLS)
        for i in (0, 11):
            for w in ("gate", "up", "down"):
                rep = ttnn.get_device_tensors(
                    ttnn.load_tensor(str(dst / f"layer_{layer}.replica_{plan.epc + i}_{w}_dtype_BFLOAT4_B_layout_TILE.tensorbin"))
                )
                for d in range(plan.chips):
                    s = plan.on_chip[d][i]
                    srcs = ttnn.get_device_tensors(
                        ttnn.load_tensor(str(src / f"layer_{layer}.routed_expert.local_{s % plan.epc}_{w}_dtype_BFLOAT4_B_layout_TILE.tensorbin"))
                    )
                    x = ttnn.to_torch(rep[mesh_index(d)])
                    y = ttnn.to_torch(srcs[mesh_index(s // plan.epc)])
                    checked += 1
                    bad += int(not torch.equal(x, y))
    print(f"check: {checked} replica shards against their source shards, {bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
