# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Test-side PP4 stage assembly for the in-tree V4.1 model, not a serving runtime.

Copy beside test_v41_pp4_stage.py in tests/v41. Ported from an earlier
PP2 prototype (its
mapping_pp2_support.py), which this follows closely and deliberately: production
construction and conversion functions are used verbatim, keeping their mesh,
dtype and source cache identity, and nothing here adds a parameter to
TtV41Moe.__init__ or to weight_cache.py's CONVERSION_CODE (that would rekey
every layer's conversion).

What is ported, and what is not. This module exists to answer one question —
**what does one stage's chunk cost, and what does it occupy** — because the
layer cut is chosen on the slowest stage's chunk time and on whether a stage
fits in 32 GB, and no
inherited test measures a stage at all: tt/v41/layout.py derives the split from
the mesh shape, so every inherited fabric2d-mesh-4x8 id runs the parent at
SP=4 / TP=8, which is not this mapping:
a stage is a (2,4) child at SP=2 / TP=4.
Ported: the Stage facade, generalized from two stages to four. Not ported, and
each belongs to a later piece of work: the
boundary transport (the handover and the point_to_point carry), the
stage decoder, the numerics corrections and the diagnostics.

**This is a timing and capacity harness, not a numerics one.** A stage measured
here is fed a structurally valid chunk whose *content* is not what the preceding
stage would have produced: every stage builds the embedding and is fed real
tokens through it, and every stage starts from the one-hot pre-mix rather than a
carried delayed pre-mix. Shapes, dtypes, layouts, memory configs and the work
done per layer are therefore the mapping's; the values flowing through are not.
Two consequences are stated wherever a figure from here is used:

* **Expert routing is content-dependent.** The gate's logits decide the expert
  distribution, so dispatch and combine on a synthetic residual stream may not
  cost what they cost mid-model. This is the one timing term that content can
  move, and it is why the cut's verdict is confirmed on the pipeline ladder
  before it is declared.
* **Correctness is established nowhere in this file.** No PCC, no bit-identity,
  no oracle. The numerics ladder owns that, and a figure from here
  is never evidence that a stage computes the right thing.

The embedding is built on every stage so each gets a correctly laid out input
without this module hand-rolling a sharded fp32 stream. In the served mapping
only stage 0 has one, so the reported DRAM carries it on every stage; it is
~1.3 GB over a stage's 8 chips, a sixth of a gigabyte a chip against 32, and
the result records it as included rather than silently.
"""

import json
import os
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from loguru import logger

import ttnn  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import (
    DeepSeekV41FlashConfig as C,  # type: ignore[import-not-found]
)
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import routed_expert_dtype  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.tt.v41.block import TtV41Block  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.tt.v41.engram_checkpoint import build_engram_modules  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.tt.v41.head import TtV41Embedding, TtV41Head  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.tt.v41.mhc import initial_pre_mix  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.tt.v41.transformer import TtV41Transformer  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.tt.v41.weights import (  # type: ignore[import-not-found]
    begin_layer,
    complete_layer,
    load_layer,
    load_layer_dense,
)
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker  # type: ignore[import-not-found]
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat  # type: ignore[import-not-found]

STAGES = 4
PARENT_SHAPE = (4, 8)
# A stage is a (2,4) child of the (4,8) parent: sp=2, tp=4. Not the (1,8) row
# the mapping first declared -- tt/v41/attention.py:212 asserts
# local_heads <= sdpa_heads <= 2 * local_heads, and 64 heads over tp=8 gives 8
# local heads against a 32-head SDPA minimum, which fails
# to build. tp=4 sits exactly on that bound,
# where the expert-parallel production mesh also sat.
STAGE_SHAPE = (2, 4)  # (sp, tp)
SP, TP = STAGE_SHAPE
# Four (2,4) blocks tile the (4,8) parent in four ways; this is the one that
# makes every consecutive boundary a single-axis translation, in the fewest
# hops (2, 4, 2 rather than 4, 2, 4). Stage order, not storage order: stage 1
# sits below stage 0, stage 2 beside stage 1, stage 3 above stage 2.
STAGE_OFFSETS = ((0, 0), (2, 0), (2, 4), (0, 4))
# The parent axis each boundary translates along, derived from the offsets: the
# collective stopgap all-gathers along exactly this axis.
BOUNDARY_AXES = tuple(0 if STAGE_OFFSETS[i][0] != STAGE_OFFSETS[i + 1][0] else 1 for i in range(STAGES - 1))

# The two candidate cuts. Inclusive
# layer ranges, one a stage.
# This module only runs what it is told to and reports the layers it
# ran.
CUTS: dict[str, tuple[tuple[int, int], ...]] = {
    "literal": ((0, 9), (10, 19), (20, 29), (30, 39)),
    "source-aligned": ((0, 7), (8, 19), (20, 31), (32, 39)),
}


def cut_layers(cut: str, stage: int) -> list[int]:
    """The layers of one stage of one cut, checked against the model's depth."""
    assert cut in CUTS, f"unknown cut {cut!r}; known: {sorted(CUTS)}"
    assert 0 <= stage < STAGES, f"stage {stage} outside 0..{STAGES - 1}"
    ranges = CUTS[cut]
    covered = [layer for a, b in ranges for layer in range(a, b + 1)]
    assert covered == list(
        range(C.NUM_LAYERS)
    ), f"cut {cut!r} covers {len(covered)} layers, not the model's {C.NUM_LAYERS}, or overlaps"
    a, b = ranges[stage]
    return list(range(a, b + 1))


def carve_stages(
    parent: Any,
    shape: tuple[int, int] = STAGE_SHAPE,
    offsets: Sequence[tuple[int, int]] = STAGE_OFFSETS,
) -> list[Any]:
    """The parent's four children, one a pipeline stage, checked.

    The shape and the offsets are parameters and not constants because the
    mapping's stage shape moved once already: a (1,8) row cannot build
    at all, and a caller measuring one
    shape against another must not have to edit this module to do it. The
    defaults are the declared mapping (this module does not own the
    declaration; this module runs what it is told to and reports it).

    create_submesh is a method on the parent, not a free function
    of ttnn.
    The caller owns the children's teardown; quiesce the parent before it closes.
    """
    sp, tp = shape
    per_stage = sp * tp
    assert tuple(parent.shape) == PARENT_SHAPE, f"parent is {tuple(parent.shape)}, expected {PARENT_SHAPE}"
    assert len(offsets) == STAGES, f"{len(offsets)} offsets for {STAGES} stages"
    assert (
        per_stage * STAGES == PARENT_SHAPE[0] * PARENT_SHAPE[1]
    ), f"{STAGES} stages of {shape} do not tile {PARENT_SHAPE}"
    stages = [parent.create_submesh(ttnn.MeshShape(sp, tp), ttnn.MeshCoordinate(r, c)) for r, c in offsets]
    ids = [list(s.get_device_ids()) for s in stages]
    for r, (stage, sid) in enumerate(zip(stages, ids, strict=True)):
        assert tuple(stage.shape) == shape, f"stage {r} is {tuple(stage.shape)}, expected {shape}"
        assert len(set(sid)) == per_stage, f"stage {r} repeats a device id: {sid}"
        logger.info(f"stage {r} at {offsets[r]}: {shape} devices {sid}")
    flat = [d for sid in ids for d in sid]
    assert len(set(flat)) == STAGES * per_stage, "the four stages are not disjoint"
    assert set(flat) == set(parent.get_device_ids()), "the stages' union is not the parent"
    return stages


def release_stages(parent: Any, stages: Sequence[Any]) -> None:
    """Release the children, synchronizing the parent and not each child.

    Parent and children share command queues, so the parent's synchronize
    covers the children's work. A child's own synchronize is what the PP2
    prototype did and it hangs here once any work has been issued on the
    parent, which a pipeline measurement does by construction
    (observed directly). A stage
    harness run that touches only its own child mesh never met it.
    """
    ttnn.synchronize_device(parent)
    for stage in stages:
        stage.clear_loaded_sub_device_manager()
    if hasattr(parent, "quiesce_devices"):
        parent.quiesce_devices()


def dram_bytes(mesh: Any) -> int | None:
    """Per-chip DRAM in use, as test_v41_depth._dram_bytes reads it (a report, not a gate)."""
    try:
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        return int(view.total_bytes_allocated_per_bank * view.num_banks)
    except Exception as e:  # the API moves; never fail a measurement on it
        logger.warning(f"DRAM statistics unavailable: {e}")
        return None


class PP4Stage(TtV41Transformer):  # type: ignore[misc]
    """One pipeline stage on its own (2,4) child mesh: a transformer-compatible facade.

    The PP2 prototype's Stage, generalized from a two-stage cut (where "not
    first" implied "last") to four, where a middle stage has neither the
    embedding nor the head. The inherited input and state helpers (_request,
    _host_chunks, _stage, new_state) are unchanged and are what drive it; the
    inherited prefill() is never used, because a stage is not a model.
    """

    def __init__(
        self,
        mesh: Any,
        layers: Sequence[int],
        ckpt: Any,
        top: dict[str, torch.Tensor],
        root: Path,
        tokenizer: Any,
        max_seq: int,
        chunk: int,
        *,
        embedding: bool,
        head: bool,
    ) -> None:
        self.mesh_device, self.config = mesh, C
        self.layers, self.chunk, self.max_seq_len = list(layers), chunk, max_seq
        self.routed_expert_weights_dtype = routed_expert_dtype()
        self.kv_format = MlaKvCacheFormat(os.environ.get("TT_V41_KV_FORMAT", "bf16_rm"))
        self._zero_hosts: dict[tuple[Any, ...], Any] = {}
        self.dspark: Any = None
        self.image_delimiters: Any = None
        self.engram, self.engram_hash = build_engram_modules(mesh, C, ckpt, layers, tokenizer)
        self.embedding = TtV41Embedding(mesh, C, top["embed.weight"]) if embedding else None
        self.head = TtV41Head(mesh, C, top["norm.weight"], top["head.weight"]) if head else None
        root.mkdir(parents=True, exist_ok=True)
        init_checker(root)
        self.blocks: list[Any] = []
        for layer in layers:
            cached = begin_layer(root, layer)
            weights = (load_layer_dense if cached else load_layer)(ckpt, layer)
            self.blocks.append(
                TtV41Block(
                    mesh,
                    C,
                    layer,
                    weights,
                    chunk,
                    routed_expert_weights_dtype=self.routed_expert_weights_dtype,
                    weight_cache_path=root,
                )
            )
            complete_layer(root, layer)
        # A stage past the first would receive the carried delayed pre-mix here; this
        # harness installs the one-hot on every stage, which is a content difference
        # and not a shape one. See the module docstring: timing and capacity only.
        self.pre_mix = initial_pre_mix(mesh, C, chunk)


def stage_chunks(stage: PP4Stage, tokens: torch.Tensor, scored: int = 1) -> Iterator[tuple[Any, Any, Any, float]]:
    """Yield (host chunk, token ids, engram inputs, host staging seconds) per chunk.

    The staging is the inherited host path (_stage): token ids, RoPE, rings,
    compressed writes, visibility and the Engram row gather. Its cost is
    returned separately because it is host work in front of a stage's device
    work.
    """
    request = stage._request(tokens, scored)
    buffers: dict[str, Any] = {}
    for host in stage._host_chunks(request):
        t0 = time.perf_counter()
        ids, engram = stage._stage(host, buffers)
        ttnn.synchronize_device(stage.mesh_device)
        yield host, ids, engram, time.perf_counter() - t0


def run_stage_chunk(stage: PP4Stage, host: Any, ids: Any, engram: Any, state: Any) -> float:
    """One chunk through one stage's layers; seconds of issue plus device, synchronized.

    Untraced, so this carries the host issue cost as well as the device time. It
    is the quantity to compare between the two cuts because both arms pay it
    identically; it is **not** the cadence a traced pipeline would have, and the
    traced figure belongs to the pipeline ladder.
    """
    x = mhc_expand(ttnn.typecast(stage.embedding(ids), ttnn.float32), C.HC_MULT)
    pre = stage.pre_mix
    ttnn.synchronize_device(stage.mesh_device)
    t0 = time.perf_counter()
    for layer, block in zip(stage.layers, stage.blocks, strict=True):
        if layer in stage.engram:
            x = stage.engram[layer](x, engram[layer])
        x, pre = block(x, pre, state, host.length)
    ttnn.synchronize_device(stage.mesh_device)
    return time.perf_counter() - t0


def save_json(path: Path | str, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
