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
from models.demos.deepseek_v3_d_p.tt.v41.cache import V41PrefillState  # type: ignore[import-not-found]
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
# Which tiling of the 32 chips by four (2,4) stages the harness carves: V41_PP4_LAYOUT.
# "ring" is the declared mapping
# and the default: the (4,8) parent, which the runtime transposes onto the native 8x4
# RELAXED mesh, Linear collectives, test ids fabric2d-mesh-4x8; its stages ring the parent as a 2x2 of blocks.
# "rowpair" is not declared: the native (8,4) parent on the TorusXY fabric,
# test ids torus-xy-8x4, stage k = native rows 2k and 2k+1, so TP=4 is
# the whole 4-long axis (a ring of 4) and every boundary is 2 hops along axis 0. The environment script selects the mesh
# descriptor by the same variable.
LAYOUTS: dict[str, tuple[tuple[int, int], tuple[tuple[int, int], ...]]] = {
    "ring": ((4, 8), ((0, 0), (2, 0), (2, 4), (0, 4))),
    "rowpair": ((8, 4), ((0, 0), (2, 0), (4, 0), (6, 0))),
}
LAYOUT_IDS = {"ring": "fabric2d-mesh-4x8", "rowpair": "torus-xy-8x4"}
LAYOUT = os.environ.get("V41_PP4_LAYOUT", "ring")
assert LAYOUT in LAYOUTS, f"V41_PP4_LAYOUT={LAYOUT!r}: one of {sorted(LAYOUTS)}"
PARENT_SHAPE = LAYOUTS[LAYOUT][0]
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
# sits below stage 0, stage 2 beside stage 1, stage 3 above stage 2. Under V41_PP4_LAYOUT=rowpair the stages are
# stacked down the native (8,4) parent's long axis instead, every boundary 2 hops on axis 0.
STAGE_OFFSETS = LAYOUTS[LAYOUT][1]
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


def external_sources(layers: Sequence[int]) -> list[int]:
    """KV sources the stage's compressed layers read that live in another stage: its crossings.

    Read from the implementation (kv_source / compress_ratio), as test_v41_pp4_stage reports them. Literal cut:
    stage 1 reads source 8 (L10-13), stage 3 reads source 20 (L30-39); source-aligned: stage 3 reads 20.
    """
    stage = set(layers)
    needed = {C.kv_source(layer) for layer in layers if C.compress_ratio(layer)}
    return sorted(needed - stage)


def external_topk_source(layers: Sequence[int]) -> int | None:
    """The index source in another stage whose chunk top-k the stage's leading consumer layers reuse, or None.

    A consumer reuses the selection its index source published *this chunk* (attention.py: ``state.selection
    ["topk"]``), so a stage whose first compressed layers precede its first own index source needs that top-k
    carried in: literal stage 1 (L10-13 from index source 8), literal stage 3 (L30-31 from 28). None for every
    stage of the source-aligned cut, which starts each consumer stage on an index source.
    """
    for layer in layers:
        if not C.compress_ratio(layer):
            continue
        if layer in C.INDEX_SOURCE_LAYERS:
            return None
        source = C.index_source(layer)
        return None if source in layers else source
    return None


class PP4StageState(V41PrefillState):  # type: ignore[misc]
    """A stage's prefill state, with its cut's crossings allocated.

    V41PrefillState allocates the KV / index-K tensors of the sources *in* its layer list, so a stage whose layers
    read a source in an earlier stage cannot run at all (KeyError on ``state.kv[source]``). This adds the external
    sources' tensors, replicated over the stage exactly as an in-stage source's are, which is the "replicate into
    the consuming stage" half of the crossing: it costs the
    consuming stage the memory, and the dram figures of a run include it. What fills them -- carrying the source's
    rows across the boundary each chunk -- is the pipeline's, not this harness's: here they hold zeros.
    """

    def __init__(self, mesh_device: Any, config: Any, max_seq_len: int, chunk: int, layers: Sequence[int], **kw: Any):
        super().__init__(mesh_device, config, max_seq_len, chunk, list(layers), **kw)
        g = self.geometry
        self.external_sources = external_sources(layers)
        for source in self.external_sources:
            ratio = config.compress_ratio(source)
            # in the state's formats (a bfp8 state's replicas are bfp8 too)
            self.kv[source] = self.kv_zeros_like(source)
            self.index_k[source] = self.index_zeros(g.compressed_rows(ratio))
            if self.index_format == "bfp8" and source == config.CANDIDATE_SOURCE_LAYER:
                self.index_k_blocks[source] = self.page_zeros(g.compressed_rows(ratio))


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
    fabric_report(offsets)
    return stages


def native_axis_wraps() -> dict[str, Any]:
    """Whether the fabric that came up wraps each axis of the native mesh, read from its routes.

    tests/fabric_profiles.py's tp_axis_is_wrapped, for both native axes: on a ring the route to the far end of an axis
    leaves in the direction the route from the second member back to the first does (one hop through the wrap); on a
    line it leaves the other way. The fabric config alone is not evidence: auto-discovery has been seen to fall back
    while the config still reports what was requested (the validate skill). Chip ids are the native mesh's, row-major.
    """
    out: dict[str, Any] = {}
    shapes = ttnn.get_physical_mesh_shapes()
    key = next(iter(shapes))
    try:
        rows, cols = (int(x) for x in tuple(shapes[key]))
    except Exception:  # the API's shape type moves; a Galaxy's native mesh is 8x4
        rows, cols = 8, 4
    out["native_shape"] = [rows, cols]
    mesh_id = ttnn.MeshId(key)

    def direction(src: int, dst: int) -> Any:
        value = ttnn.get_eth_forwarding_direction(ttnn.FabricNodeId(mesh_id, src), ttnn.FabricNodeId(mesh_id, dst))
        assert value is not None, f"no route from chip {src} to chip {dst}"
        return value

    # axis 1 (cols): chip 0 -> chip cols-1 against chip 1 -> chip 0; axis 0 (rows): chip 0 -> chip (rows-1)*cols
    # against chip cols -> chip 0
    out["axis1_wraps"] = bool(direction(0, cols - 1) == direction(1, 0))
    out["axis0_wraps"] = bool(direction(0, (rows - 1) * cols) == direction(cols, 0))
    return out


def fabric_report(offsets: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Log the fabric and the topology the stages' collectives will issue; refuse a row-pair carve without the wrap.

    The collectives take their topology from the fabric config (tt_ccl.per_axis_topology), not from the child mesh,
    so this is what every stage issues. Under V41_PP4_LAYOUT=rowpair a fabric
    that is not FABRIC_2D_TORUS_XY, or whose native 4-long axis (TP) does not wrap, fails the job: its figures would
    be Linear under a Ring label.
    """
    from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology  # type: ignore[import-not-found]

    report: dict[str, Any] = {
        "layout": LAYOUT,
        "parent_shape": list(PARENT_SHAPE),
        "offsets": [list(o) for o in offsets],
        "fabric_config": str(ttnn.get_fabric_config()),
        "per_axis_topology": [str(t) for t in per_axis_topology()],
        "TT_MESH_GRAPH_DESC_PATH": os.path.basename(os.environ.get("TT_MESH_GRAPH_DESC_PATH", "")),
        "PREFILL_TORUS_XY_CERTIFIED": os.environ.get("PREFILL_TORUS_XY_CERTIFIED", "unset"),
    }
    try:
        report.update(native_axis_wraps())
    except Exception as e:  # reported, and fatal only where the wrap is the point
        report["wrap_check_error"] = repr(e)
    logger.info("V41_PP4_FABRIC " + json.dumps(report))
    if LAYOUT == "rowpair":
        assert ttnn.get_fabric_config() == ttnn.FabricConfig.FABRIC_2D_TORUS_XY, f"rowpair without TorusXY: {report}"
        assert report.get("axis1_wraps") is True, f"rowpair: the TP axis (native axis 1) does not wrap: {report}"
    return report


def release_stages(parent: Any, stages: Sequence[Any], parent_work: bool = False) -> None:
    """Release the children, synchronizing the parent and not each child.

    Parent and children share command queues, so the parent's synchronize
    covers the children's work. A child's own synchronize is what the PP2
    prototype did and it hangs here once any work has been issued on the
    parent, which a pipeline measurement does by construction
    (observed directly). A stage
    harness run that touches only its own child mesh never met it.
    """
    # Synchronize where the work was issued: work on the parent and on its children cannot be interleaved on the
    # same chips, so after child-only work (every pipeline, gate
    # and decode run) a parent synchronize is the interleaving that hangs (after the decode step), and
    # after parent work a child's is. ``parent_work``: the run issued work on the parent.
    if parent_work:
        ttnn.synchronize_device(parent)
    else:
        for stage in stages:
            ttnn.synchronize_device(stage)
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
        # V41_PP4_WEIGHT_CACHE_READ_ONLY=1: the cache is another branch's (or shared) and is only read: a layer it does
        # not hold complete stops the build before anything is converted into it (begin_layer would also remove an
        # incomplete layer's files), and a cached layer's marker is not touched again (complete_layer)
        read_only = os.environ.get("V41_PP4_WEIGHT_CACHE_READ_ONLY", "0") == "1"
        if read_only:
            missing = [l for l in layers if not (root / f"layer_{l}.complete").exists()]
            assert not missing, f"weight cache {root} is read only here and lacks layers {missing}"
        else:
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
            if not read_only:
                complete_layer(root, layer)
        # A stage past the first would receive the carried delayed pre-mix here; this
        # harness installs the one-hot on every stage, which is a content difference
        # and not a shape one. See the module docstring: timing and capacity only.
        self.pre_mix = initial_pre_mix(mesh, C, chunk)
        # The cut's crossings (PP4StageState, external_topk_source). The top-k a stage's leading consumers reuse
        # is a chunk-transient published by an index source in the previous stage; here it is a synthetic one of
        # the real shape -- [1, 1, chunk/(sp*tp), k] uint32 row-major, k = INDEX_TOPK once the source has that
        # many visible rows, which it has at the 10,240-row chunk -- holding rows 0..k-1, so sparse_sdpa gathers
        # k distinct rows as it would. Timing only: the rows are not the ones the indexer would pick.
        self.external_topk = external_topk_source(layers)
        self.topk_seed = None
        if self.external_topk is not None:
            sp, tp = tuple(mesh.shape)
            rows = chunk // (sp * tp)
            k = C.INDEX_TOPK
            self.topk_seed = ttnn.from_torch(
                torch.arange(k, dtype=torch.int32).repeat(rows, 1).view(1, 1, rows, k),
                device=mesh,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

    def _new_state(self, generic: bool = False) -> PP4StageState:
        assert not generic, "the stage harness runs the untraced, position-specific graph"
        return PP4StageState(
            self.mesh_device, self.config, self.max_seq_len, self.chunk, self.layers, kv_format=self.kv_format
        )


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


def run_stage_chunk(
    stage: PP4Stage, host: Any, ids: Any, engram: Any, state: Any, *, keep_output: bool = False
) -> tuple[float, Any]:
    """One chunk through one stage's layers; seconds of issue plus device, synchronized.

    Untraced, so this carries the host issue cost as well as the device time. It
    is the quantity to compare between the two cuts because both arms pay it
    identically; it is **not** the cadence a traced pipeline would have, and the
    traced figure belongs to the pipeline ladder.

    Returns (seconds, (stream, pre) or None). The pair is returned only when
    asked for, because it is live device memory and the timing path has no use
    for it; head_probe is what asks, and it needs both because the head's input
    is the *collapsed* stream and collapsing needs the last block's pre.
    """
    x = mhc_expand(ttnn.typecast(stage.embedding(ids), ttnn.float32), C.HC_MULT)
    pre = stage.pre_mix
    if stage.topk_seed is not None:  # the carried-in selection of an index source in the previous stage
        state.selection["topk"] = stage.topk_seed
    ttnn.synchronize_device(stage.mesh_device)
    t0 = time.perf_counter()
    for layer, block in zip(stage.layers, stage.blocks, strict=True):
        if layer in stage.engram:
            x = stage.engram[layer](x, engram[layer])
        x, pre = block(x, pre, state, host.length)
    ttnn.synchronize_device(stage.mesh_device)
    elapsed = time.perf_counter() - t0
    return elapsed, ((x, pre) if keep_output else None)


def head_probe(stage: PP4Stage, x: Any, pre: Any, rows: Sequence[int]) -> list[dict[str, Any]]:
    """Project one row per entry of ``rows`` through the stage's head, and report it.

    This exists to answer one question that the inherited head gate cannot ask:
    does the head's ``ttnn.narrow`` work at this mapping's tp? That gate runs on
    the (4,8) parent, which is tp=8, and the narrow's start page is a multiple
    of the bank count only for an even tile index there
    (bank arithmetic). A stage of this
    mapping is tp=4, where the arithmetic says every tile index is aligned, and
    nothing in the tree builds a head on a carved stage.

    So the rows matter: ``tile_start`` is ``local // 32 * 32`` and the tile
    index ``k`` is what the alignment depends on, so a probe that only ever
    projects an even-``k`` row would pass at tp=8 as well and prove nothing.
    Each row's ``k`` and its parity are reported with it.

    The head's input is prepared exactly as TtV41Transformer.prefill prepares
    it -- ``typecast(blocks[-1].residual.final_collapse(x, pre), bfloat16)`` --
    and not by handing it the raw stream. Both halves of that matter and the
    first attempt did neither: the stream is mHC-expanded, HC_MULT times wider
    than the head's input, so narrowing it is not the narrow the head performs;
    and it is fp32, which the head's own RMS norm rejects outright
    (``rms_norm_pre_all_gather with Float32 input requires fp32_dest_acc_en``,
    and TtV41Head builds that norm without the compute config it would need).
    A probe that skips the production preparation tests neither op's real case.

    Not a numerics check. The logits are the head's output on a residual stream
    this harness fed itself (see the module docstring), so they are reported as
    finite-or-not and by argmax, never as correct.
    """
    assert stage.head is not None, "the stage was built with head=False"
    collapsed = stage.blocks[-1].residual.final_collapse(x, pre)
    final = ttnn.typecast(collapsed, ttnn.bfloat16)
    ttnn.deallocate(collapsed)
    logger.info(
        f"head input: stream {tuple(x.shape)} {x.dtype} -> collapsed and cast to "
        f"{tuple(final.shape)} {final.dtype}, as TtV41Transformer.prefill does"
    )
    rows_per_chip = int(final.shape[-2])
    out: list[dict[str, Any]] = []
    for row in rows:
        local = row % rows_per_chip
        k = local // 32
        logger.info(
            f"head row {row}: rows_per_chip={rows_per_chip} local={local} tile_start={k * 32} "
            f"(k={k}, {'even' if k % 2 == 0 else 'ODD -- the case tp=8 fails on'}); calling the head..."
        )
        ttnn.synchronize_device(stage.mesh_device)
        t0 = time.perf_counter()
        logits, position = stage.head(final, row)
        ttnn.synchronize_device(stage.mesh_device)
        elapsed = time.perf_counter() - t0
        host_logits = stage.head.logits_to_host(logits, position)
        ttnn.deallocate(logits)
        rec = {
            "row": row,
            "head_input_shape": list(final.shape),
            "head_input_dtype": str(final.dtype),
            "rows_per_chip": rows_per_chip,
            "local": local,
            "tile_start": k * 32,
            "tile_index_k": k,
            "k_parity": "even" if k % 2 == 0 else "odd",
            "sp_row": int(position[0]),
            "offset": int(position[1]),
            "offset_matches_local": int(position[1]) == local - k * 32,
            "head_s": round(elapsed, 4),
            "logits_shape": list(host_logits.shape),
            "finite": bool(torch.isfinite(host_logits).all()),
            "argmax": int(host_logits.argmax()),
            "logit_max": float(host_logits.max()),
            "logit_min": float(host_logits.min()),
        }
        logger.info(
            f"head row {row}: OK in {elapsed * 1000:.1f} ms, logits {rec['logits_shape']} "
            f"finite={rec['finite']} argmax={rec['argmax']} range [{rec['logit_min']:.3f}, {rec['logit_max']:.3f}]"
        )
        out.append(rec)
    ttnn.deallocate(final)
    return out


def save_json(path: Path | str, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
