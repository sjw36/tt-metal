# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Replicated routed experts for the DeepSeek-V4.1 decode MoE (``V41_EP_REPLICAS``).

A PP4 stage holds 384 routed experts a layer as 48 whole experts on each of its 8 chips (device slot ``s`` on stage
chip ``s // 48``, chip = column * 2 + SP row as ``ExpertMapping`` linearizes it), and a decode step waits for the chip
that holds the most of the step's distinct experts (7.3 against a mean of 4.3; the
excess is the variance of ~34 picks over 8 chips, not the placement). Replication gives 96 slots of each layer a
fixed second home and lets every step choose the less loaded one.

**Virtual experts.** Chip ``d`` holds 60 virtual experts: ``60 d + j`` (j < 48) is its own slot ``48 d + j`` and
``60 d + 48 + i`` (i < 12) its i-th replica (the slots whose second home is ``d``, ascending). The decode MoE is
rebuilt downstream of the gate on 480 virtual experts, 60 a chip (:func:`install_replication`): the routing setup,
the dispatch table and the dispatch, the routed experts (the prefill block's 48 tensors and 12 replica tensors) and
the combine take the virtual ids, and :class:`ReplicaGate` turns the gate's slot ids into virtual ones every step.
Nothing else changes: ``masked_bincount``, ``offset_cumsum``, dispatch, ``unified_routed_expert_moe``, combine,
``PostCombineReduce`` and the routed reduce-scatter are the stock ops at E = 480, EPC = 60.

**The per-step choice** (``kernels/replica_choice.cpp``, one core): the SP all-gather of the column's index tiles
gives every chip the step's selections of both SP ranks (the TP columns hold the same rows), so every chip computes
the same choice. The single-homed distinct experts load their chip first; the two-homed then go, in a fixed
per-layer permutation, to the less loaded of their two homes (a tie to the first).
Modelled on recorded routing: a busiest chip of 5.28 with ``any`` homes against 7.29 today.

**The arms** (``V41_EP_REPLICAS``; the profile ``expert_replica_profile.json``, from ``replica_plan.py``):
``partner12``: each chip's 12 most-selected slots on the other chip of its column. A column's combine,
``PostCombineReduce`` and partial then hold the same slots as today, so the output is the control's bit for bit by
construction (modelled at 6.04: a column's load cannot leave the column). ``any``: a quarter, the
96 most-selected slots of the layer, each on a balanced random chip other than its first (12 a chip): 5.28 modelled,
but a slot that changes column moves its term between the column partials the reduce-scatter adds, so the sum is
regrouped. Which is admissible is the serial dump's to say.

**The replica weights** are the shared bfp4 cache's own shards, reassembled on the host (``ttnn.load_tensor`` of a
slot's ``local_<j>_<w>`` file, its shard of the source chip, ``ttnn.from_host_shards``): no conversion, the bytes
copied. They are kept in a cache of their own (``V41_EP_REPLICA_CACHE``, default ``CACHE_ROOT``),
never in the shared one. 12 experts a chip a layer: 252 MB a chip a layer
(21.0 MB a padded bfp4 expert), 2.52 GB a chip for a stage's ten layers.
"""

import copy
import json
import os
import random
from functools import lru_cache
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping, compute_constants, get_ep_mesh_mapper
from models.demos.deepseek_v3_d_p.tt.moe.tt_dispatch import TtDispatchModule
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import routed_expert_weight_memory_config
from models.demos.deepseek_v3_d_p.tt.v41.ccl import fabric_num_links
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import _cores
from models.demos.deepseek_v3_d_p.tt.v41.layout import SP_AXIS

_KERNELS = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_TILE = 32
PROFILE_PATH = Path(__file__).with_name("expert_replica_profile.json")
ARM = os.environ.get("V41_EP_REPLICAS", "0")
assert ARM in ("0", "any", "partner12"), f"V41_EP_REPLICAS={ARM!r}: 0, any or partner12"
CACHE_ROOT = Path(os.environ.get("V41_EP_REPLICA_CACHE", "/data2/v41-ttnn-cache-pp4-em"))
# V41_SKM_REPLICAS=<json>: a replica set from a file in
# place of the catalog's partner12 (the arm keeps naming partner12; changing the arm is outside models). The file:
# {"arm": <name>, "cache_root": <dir>, "experts_per_chip": 48, "layers": {layer: {"replicated": [slots], "homes":
# [second-home chips]}}}, 12 replicas a chip a layer. The arm is then the file's name, the cache root the file's unless
# V41_EP_REPLICA_CACHE is set. Default off: without it nothing here changes.
SET_FILE = os.environ.get("V41_SKM_REPLICAS", "")
SET_ARM = None
if SET_FILE:
    _doc = json.loads(Path(SET_FILE).read_text())
    assert ARM == "partner12", f"V41_SKM_REPLICAS replaces the arm's partner12, not V41_EP_REPLICAS={ARM!r}"
    SET_ARM = str(_doc["arm"])
    assert SET_ARM not in ("0", "any", "partner12"), SET_ARM
    ARM = SET_ARM
    CACHE_ROOT = Path(os.environ.get("V41_EP_REPLICA_CACHE", _doc["cache_root"]))
ORDER_SEED = 20261121 + 1000  # replica_plan.py: the permutation of a layer
NONE = 0xFFFFFFFF
REPLICAS_PER_CHIP = 12
REPAIR_CAP = 64  # the one-move repair's bound on moves (kernels/phase/sk_topk_dm.hpp's REPAIR_CAP)
# ``V41_EP_ROUTE_OFFSETS=1`` fuses the routing setup. With replication,
# :func:`replica_route` (kernels/replica_route.cpp) does the choice, ``masked_bincount`` and ``offset_cumsum`` in one
# program on the one all-gather of the index tiles, and the MoE's routing setup hands its pages on
# (:class:`FusedRoutingSetup`); without, tt/v41/decode.py installs ``routing.DecodeRoutingSetup`` on the gate's tiles.
ROUTE_OFFSETS = os.environ.get("V41_EP_ROUTE_OFFSETS", "0") == "1"


def replica_layers() -> set[int] | None:
    """``V41_EP_REPLICA_LAYERS``: ``a-b`` or ``a,b,..`` (None: every layer)."""
    spec = os.environ.get("V41_EP_REPLICA_LAYERS", "")
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


@lru_cache(maxsize=None)
def _profile() -> dict:
    return json.loads(PROFILE_PATH.read_text())


@lru_cache(maxsize=None)
def _set_file() -> tuple[dict, str]:
    """V41_SKM_REPLICAS: the set file and its sha256."""
    import hashlib

    raw = Path(SET_FILE).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


class ReplicaPlan:
    """One layer's replicas under an arm: the second home of each replicated slot, the virtual ids and the choice
    program's table. ``chips``, ``epc``: the stage's chips and slots a chip (8, 48)."""

    def __init__(self, layer: int, arm: str, chips: int = 8, epc: int = 48):
        if SET_ARM is not None and arm == SET_ARM:  # V41_SKM_REPLICAS
            doc = _set_file()[0]
            assert doc["experts_per_chip"] == epc, (doc["experts_per_chip"], epc)
            entry = doc["layers"][str(layer)]
            slots, homes = entry["replicated"], entry["homes"]
        else:
            prof = _profile()
            assert prof["experts_per_chip"] == epc, (prof["experts_per_chip"], epc)
            entry = prof["layers"][str(layer)]
            slots, homes = {
                "any": (entry["replicated"], entry["any"]),
                "partner12": (entry["replicated12"], entry["partner12"]),
            }[arm]
        self.layer, self.arm, self.chips, self.epc = layer, arm, chips, epc
        self.E = chips * epc
        self.epcv = epc + REPLICAS_PER_CHIP
        self.EV = chips * self.epcv
        self.second = dict(zip(slots, homes, strict=True))
        assert all(self.second[s] != s // epc for s in slots), "a second home is never the first"
        # the replicas of chip d, ascending: virtual 60 d + 48 + i
        self.on_chip = [sorted(s for s in slots if self.second[s] == d) for d in range(chips)]
        assert all(len(r) == REPLICAS_PER_CHIP for r in self.on_chip), [len(r) for r in self.on_chip]
        self.first_v = [self.epcv * (s // epc) + s % epc for s in range(self.E)]
        self.second_v = [NONE] * self.E
        for d, reps in enumerate(self.on_chip):
            for i, s in enumerate(reps):
                self.second_v[s] = self.epcv * d + epc + i
        perm = list(range(self.E))
        random.Random(ORDER_SEED + layer).shuffle(perm)
        self.order = perm  # the two-homed experts are placed in this order

    def table(self) -> torch.Tensor:
        """int32 ``[1, 3 E]``: first virtual id, second virtual id (NONE: single-homed), then the order's slots."""
        words = self.first_v + self.second_v + self.order
        return torch.tensor([[w if w < 2**31 else w - 2**32 for w in words]], dtype=torch.int32)

    def choose(self, selected: list[int], repair: bool = False) -> dict[int, int]:
        """The device program's choice on the host: slot -> virtual id for the distinct ``selected`` slots.

        ``repair`` (V41_SK_MOE=...,repair, RANKROUTE 3): then the one-move
        repair, as kernels/phase/sk_topk_dm.hpp does it: up to REPAIR_CAP times, m = the largest load over the chips;
        the first two-homed pick in the order whose chip has load m and whose other home has at most m - 2 moves
        there; stop when none does. ``self.moves`` is the number of moves made."""
        load = [0] * self.chips
        out = {}
        sel = set(selected)
        for s in range(self.E):
            if s in sel and self.second_v[s] == NONE:
                load[s // self.epc] += 1
                out[s] = self.first_v[s]
        two = []
        for s in self.order:
            if s in sel and self.second_v[s] != NONE:
                a, b = self.first_v[s] // self.epcv, self.second_v[s] // self.epcv
                if load[b] < load[a]:
                    load[b] += 1
                    out[s] = self.second_v[s]
                else:
                    load[a] += 1
                    out[s] = self.first_v[s]
                two.append(s)
        self.moves = 0
        if repair:
            for _ in range(REPAIR_CAP):
                m = max(load)
                for s in two:
                    a, b = self.first_v[s] // self.epcv, self.second_v[s] // self.epcv
                    on_b = out[s] == self.second_v[s]
                    cur, oth = (b, a) if on_b else (a, b)
                    if load[cur] == m and load[oth] + 2 <= m:
                        load[cur] -= 1
                        load[oth] += 1
                        out[s] = self.first_v[s] if on_b else self.second_v[s]
                        self.moves += 1
                        break
                else:
                    break
        return out

    def route_host(
        self, ranks: list[list[list[int]]], my_rank: int, mask: list[int], repair: bool = False
    ) -> tuple[list[list[int]], list[int], list[int], list[int]]:
        """SkTopk's route on the host (the router's out core, kernels/phase/sk_topk_dm.hpp): ``ranks[h]``
        the slot rows of SP rank h (each ``k`` ids; a rank's live rows end at its first row whose first id is a pad,
        ``>= E``), ``mask`` this chip's row of the dispatch table (``EV`` ints, ``< 0``: not in the group). Returns
        the virtual rows of ``my_rank`` (its rows past the live ones all ``EV``) and the offsets, totals and region
        pages, as the kernel writes them."""
        E, EV, epcv = self.E, self.EV, self.epcv
        live = []
        for rows in ranks:
            n = len(rows)
            for t, row in enumerate(rows):
                if row[0] >= E:
                    n = t
                    break
            live.append(n)
        sel, seen = [], set()
        for h, rows in enumerate(ranks):
            for row in rows[: live[h]]:
                for e in row:
                    if e < E and e not in seen:
                        seen.add(e)
                        sel.append(e)
        vid = self.choose(sel, repair=repair)
        total, local = [0] * EV, [0] * EV
        mine: list[list[int]] = []
        for h, rows in enumerate(ranks):
            for t, row in enumerate(rows):
                if t >= live[h]:
                    if h == my_rank:
                        mine.append([EV] * len(row))
                    continue
                vr = [vid[e] if e < E else EV for e in row]
                for v in vr:
                    if v < EV and mask[v] >= 0:
                        total[v] += 1
                        if h < my_rank:
                            local[v] += 1
                if h == my_rank:
                    mine.append(vr)
        offsets, region = [0] * EV, [0] * EV
        for g in range(EV // epcv):
            prefix = 0
            for i in range(epcv):
                v = g * epcv + i
                region[v] = prefix
                offsets[v] = local[v] + prefix
                prefix += (total[v] + 31) // 32 * 32
        return mine, offsets, total, region


def _accessors(*tensors) -> list:
    args = []
    for t in tensors:
        args += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    return args


def replica_choice(gathered, table, pin, E: int, EV: int, epcv: int, chips: int, k: int, rows: int):
    """``gathered``: uint16 TILE ``[1, 1, H * rows, k]`` DRAM, the SP all-gather of the column's index tiles (chip
    h's tiles first-to-last at pages ``h * rows / 32 ..``); ``table``: int32 row-major ``[1, 3 E]``
    (:meth:`ReplicaPlan.table`); ``pin``: uint32 row-major ``[1, 1, 1, 8]`` a chip, element 0 its SP position.
    Returns the chip's own index tiles with every slot id replaced by its chosen virtual id and every id at or past
    ``E`` (the gate's pad sentinel) by ``EV``: uint16 TILE ``[rows, k]`` DRAM."""
    assert gathered.dtype == ttnn.uint16 and gathered.layout == ttnn.TILE_LAYOUT, (gathered.dtype, gathered.layout)
    assert rows % _TILE == 0 and int(gathered.shape[-1]) == k and k <= 16, (rows, tuple(gathered.shape), k)
    tpc = rows // _TILE
    H = int(gathered.shape[2]) // rows
    assert H * rows == int(gathered.shape[2]), (H, rows, tuple(gathered.shape))
    device = gathered.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, k]), ttnn.uint16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(device, 1)
    cx, cy = coords[0]
    args = ttnn.RuntimeArgs()
    args[cx][cy] = [gathered.buffer_address(), table.buffer_address(), pin.buffer_address(), out.buffer_address()]
    kernel = ttnn.KernelDescriptor(
        kernel_source=f"{_KERNELS}/replica_choice.cpp",
        core_ranges=cores,
        compile_time_args=[0, E, EV, k, H, tpc, epcv, chips] + _accessors(gathered, table, pin, out),
        runtime_args=args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    scratch = 256 + H * tpc * 2048 + 3 * E * 4 + 64 + E * 4 + E
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
    cbs = [ttnn.CBDescriptor(total_size=scratch, core_ranges=cores, format_descriptors=[fmt])]
    ttnn.generic_op([gathered, table, pin, out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))
    return out


def replica_route(gathered, table, mask, pin, E: int, EV: int, epcv: int, chips: int, k: int, rows: int):
    """:func:`replica_choice` and the virtual MoE's routing setup in one program (kernels/replica_route.cpp): the
    arguments of :func:`replica_choice` plus ``mask``, this group's row of the virtual expert dispatch table (int32
    row-major ``[1, EV]`` or ``[1, EV + 1]``). Returns ``(virtual, offsets, totals, region)``: the chip's own index
    tiles in virtual ids (uint16 TILE ``[rows, k]``) and the three uint32 row-major ``[1, EV]`` pages
    ``masked_bincount`` + ``offset_cumsum`` would produce from them, every row counted (the pad rows carry the
    sentinel). Bit for bit the separate ops' (tests/v41/test_v41_ep_route.py)."""
    assert gathered.dtype == ttnn.uint16 and gathered.layout == ttnn.TILE_LAYOUT, (gathered.dtype, gathered.layout)
    assert rows % _TILE == 0 and int(gathered.shape[-1]) == k and k <= 16, (rows, tuple(gathered.shape), k)
    assert mask.dtype == ttnn.int32 and mask.layout == ttnn.ROW_MAJOR_LAYOUT and int(mask.shape[-1]) >= EV, mask
    tpc = rows // _TILE
    H = int(gathered.shape[2]) // rows
    assert H * rows == int(gathered.shape[2]), (H, rows, tuple(gathered.shape))
    device = gathered.device()
    virtual = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, k]), ttnn.uint16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    pages = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, EV]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(3)
    ]
    offsets, totals, region = pages
    coords, cores = _cores(device, 1)
    cx, cy = coords[0]
    tensors = [gathered, table, mask, pin, virtual, offsets, totals, region]
    args = ttnn.RuntimeArgs()
    args[cx][cy] = [t.buffer_address() for t in tensors]
    mask_bytes = int(mask.shape[-1]) * 4
    kernel = ttnn.KernelDescriptor(
        kernel_source=f"{_KERNELS}/replica_route.cpp",
        core_ranges=cores,
        compile_time_args=[0, E, EV, k, H, tpc, epcv, chips, mask_bytes] + _accessors(*tensors),
        runtime_args=args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    scratch = 256 + H * tpc * 2048 + (3 * E * 4 + 63) // 64 * 64 + (mask_bytes + 63) // 64 * 64 + 64
    scratch += E * 4 + (E + 63) // 64 * 64 + 3 * EV * 4
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
    cbs = [ttnn.CBDescriptor(total_size=scratch, core_ranges=cores, format_descriptors=[fmt])]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))
    return virtual, offsets, totals, region


class ReplicaGate:
    """The MoE's gate, then the step's choice of home: the gate's ``(scores, indices, logits)`` with the indices
    turned into virtual ids (:func:`replica_choice`). Everything else is the wrapped gate's. With ``fused`` (package
    7a, ``mask`` the virtual dispatch table's row), the choice program is :func:`replica_route`, and the routing
    setup's three pages of the call wait in ``pending`` for :class:`FusedRoutingSetup`."""

    def __init__(self, gate, mesh_device, plan: ReplicaPlan, tokens: int, k: int, mask=None, fused: bool = False):
        self._gate = gate
        self._plan = plan
        self._k = k
        self.fused = fused
        self._mask = mask
        assert not fused or mask is not None, "the fused routing setup needs the virtual dispatch table's row"
        self.pending = None  # fused: (virtual indices, (offsets, totals, region)) of the last call
        self.last = None  # tests: (gate indices, virtual indices) of the last call when ``keep`` is set
        self.keep = False
        sp = tuple(mesh_device.shape)[SP_AXIS]
        pins = torch.zeros(sp, 1, 1, 8, dtype=torch.int32)
        pins[:, 0, 0, 0] = torch.arange(sp)
        self._pin = ttnn.from_torch(
            pins,
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(0, None)),
        )
        self._table = ttnn.from_torch(
            plan.table(),
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self._num_links = fabric_num_links()
        # the all-gather's program-cache entry places its semaphores in main L1 when first built: build it here, on
        # an empty L1, with a tile of the step's shape (tt/v41/routing.py DecodeRoutingSetup's rule)
        warm = ttnn.from_torch(
            torch.full((1, 1, tokens, k), plan.E, dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.uint16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        ttnn.deallocate(self._choose(warm))
        self.drop_pending()
        ttnn.deallocate(warm)

    def __getattr__(self, name):
        return getattr(self._gate, name)

    @property
    def bias(self):
        return self._gate.bias

    @bias.setter
    def bias(self, value):
        self._gate.bias = value

    def drop_pending(self) -> None:
        if self.pending is not None:
            for t in self.pending[1]:
                ttnn.deallocate(t)
            self.pending = None

    def _choose(self, indices):
        T, K = int(indices.shape[-2]), int(indices.shape[-1])
        gathered = ttnn.all_gather(
            ttnn.reshape(indices, (1, 1, T, K)),
            dim=2,
            cluster_axis=SP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            num_links=self._num_links,
        )
        p = self._plan
        if self.fused:
            self.drop_pending()
            out, *pages = replica_route(gathered, self._table, self._mask, self._pin, p.E, p.EV, p.epcv, p.chips, K, T)
            self.pending = (out, tuple(pages))
        else:
            out = replica_choice(gathered, self._table, self._pin, p.E, p.EV, p.epcv, p.chips, K, T)
        ttnn.deallocate(gathered)
        return out

    def __call__(self, x, **kwargs):
        scores, indices, logits = self._gate(x, **kwargs)
        assert indices.dtype == ttnn.uint16 and indices.layout == ttnn.TILE_LAYOUT, (indices.dtype, indices.layout)
        virtual = self._choose(indices)
        if self.keep:
            self.last = (indices, virtual)
        else:
            ttnn.deallocate(indices)
        return scores, virtual, logits

    forward = __call__


class FusedRoutingSetup:
    """The virtual MoE's routing setup under ``V41_EP_ROUTE_OFFSETS=1``: the three pages :class:`ReplicaGate` computed
    with the choice, for the indices it returned (``TtMoe.forward`` hands the gate's indices straight to the routing
    setup). The fourth return (the chip's own histogram) is None: ``TtMoe.forward`` discards it. Everything else is
    the wrapped stock setup's."""

    def __init__(self, gate: ReplicaGate, setup):
        self._gate = gate
        self._setup = setup

    def __getattr__(self, name):
        return getattr(self._setup, name)

    def __call__(self, ttnn_top_k_experts_indices, num_routed_experts: int, num_experts_per_tok: int):
        pending = self._gate.pending
        assert (
            pending is not None and pending[0] is ttnn_top_k_experts_indices
        ), "FusedRoutingSetup: the indices are not the gate's last virtual indices"
        assert num_routed_experts == self._gate._plan.EV, (num_routed_experts, self._gate._plan.EV)
        offsets, totals, region = pending[1]
        self._gate.pending = None
        return offsets, totals, region, None

    forward = __call__


def _cache_dir(src_root: Path, arm: str) -> Path:
    return CACHE_ROOT / f"{Path(src_root).name}-replica-{arm}"


def replica_weights(mesh_device, plan: ReplicaPlan, src_root: Path, dtype=ttnn.bfloat4_b) -> tuple[list, list, list]:
    """The 12 replica tensors a chip of ``plan``'s layer, gate / up / down, on device as ``TtRoutedExpert`` places
    its weights: replica i's shard on chip d is the source cache's shard of slot ``plan.on_chip[d][i]``, copied (no
    conversion). Kept in, and read back from, :func:`_cache_dir`."""
    rows, cols = tuple(mesh_device.shape)
    out: tuple[list, list, list] = ([], [], [])
    for _, w, host in replica_host_tensors(plan, src_root, rows, cols, dtype):
        host = ttnn.squeeze(ttnn.squeeze(host, dim=0), dim=0)
        mc = routed_expert_weight_memory_config(mesh_device, int(host.shape[-1]), dram_nd_sharded=True)
        out[("gate", "up", "down").index(w)].append(ttnn.to_device(host, mesh_device, memory_config=mc))
    return out


def replica_host_tensors(plan: ReplicaPlan, src_root: Path, rows: int, cols: int, dtype=ttnn.bfloat4_b):
    """Yield ``(i, weight, host tensor)`` for replica i = 0..11 of ``plan``'s layer, gate / up / down in that order:
    read from :func:`_cache_dir`, or built from the source cache's shards (copied, no conversion) and written there
    first. Host only, but ``ttnn.load_tensor`` opens the cluster, so it runs through the queue. The code that was
    inline in :func:`replica_weights`, unchanged (shared with :func:`build_cache`)."""
    assert rows * cols == plan.chips, (rows, cols, plan.chips)
    dname = {ttnn.bfloat4_b: "BFLOAT4_B", ttnn.bfloat8_b: "BFLOAT8_B"}[dtype]
    dst = _cache_dir(src_root, plan.arm)
    dst.mkdir(parents=True, exist_ok=True)

    def mesh_index(d: int) -> int:  # the row-major shard index of stage chip d = column * rows + SP row
        return (d % rows) * cols + d // rows

    loaded: dict[tuple[int, str], list] = {}
    for i in range(REPLICAS_PER_CHIP):
        for w in ("gate", "up", "down"):
            name = dst / f"layer_{plan.layer}.replica_{plan.epc + i}_{w}_dtype_{dname}_layout_TILE.tensorbin"
            if name.exists():
                host = ttnn.load_tensor(str(name))
            else:
                parts = [None] * plan.chips
                for d in range(plan.chips):
                    s = plan.on_chip[d][i]
                    key = (s % plan.epc, w)
                    if key not in loaded:
                        src = (
                            Path(src_root)
                            / f"layer_{plan.layer}.routed_expert.local_{key[0]}_{w}_dtype_{dname}_layout_TILE.tensorbin"
                        )
                        loaded[key] = ttnn.get_device_tensors(ttnn.load_tensor(str(src)))
                    parts[mesh_index(d)] = loaded[key][mesh_index(s // plan.epc)]
                host = ttnn.from_host_shards(parts, ttnn.MeshShape(rows, cols))
                ttnn.dump_tensor(str(name), host)
            yield i, w, host


def build_cache(arm: str, src_root: Path, layers, rows: int = 2, cols: int = 4, dtype=ttnn.bfloat4_b) -> int:
    """Write ``arm``'s replica files for ``layers`` to :func:`_cache_dir` without a device:
    the files :func:`replica_weights` would write on first use, the same bytes. Returns the files present."""
    n = 0
    for layer in layers:
        plan = ReplicaPlan(layer, arm, chips=rows * cols)
        for _ in replica_host_tensors(plan, src_root, rows, cols, dtype):
            n += 1
        logger.info(f"build_cache {arm}: layer {layer} done, {n} files")
    return n


def install_replication(
    v41_moe, layer: int, src_root: Path, arm: str | None = None, fused: bool | None = None
) -> ReplicaPlan:
    """Rebuild ``v41_moe.moe`` (a decode-shaped ``TtMoe``) downstream of its gate on the layer's virtual experts.
    ``fused``: the fused routing setup (default ``ROUTE_OFFSETS``, the environment's)."""
    arm = arm or ARM
    moe = v41_moe.moe
    mesh = moe.mesh_device
    dgs, ndg = moe.dispatch_group_size, moe.num_dispatch_groups
    plan = ReplicaPlan(layer, arm, chips=dgs * ndg, epc=moe.experts_per_chip)
    assert moe.num_routed_experts == plan.E, (moe.num_routed_experts, plan.E)
    EV, epcv, k = plan.EV, plan.epcv, moe.num_experts_per_tok
    seq = moe.seq_len_per_chip
    disp = moe.dispatch_module
    # the decode MoE's dispatch capacity factor is the top-k (tt/v41/moe.py TtV41Moe); checked against its buffer
    n = mesh.get_num_devices()
    assert (
        compute_constants(seq, plan.E, k, n, dgs, k, plan.epc)[2] == disp.max_dispatch_buffer_token_size
    ), disp.max_dispatch_buffer_token_size
    buf_v = compute_constants(seq, EV, k, n, dgs, k, epcv)[2]
    table = ExpertMapping.create_dispatch_table(EV, dgs, ndg)
    new = copy.copy(moe)
    rs = copy.copy(moe.routing_setup)
    rs.experts_per_chip = epcv
    rs.experts_in_dispatch_group = ttnn.from_torch(
        table,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=mesh.shape, dims=(None, 0)),
    )
    new.routing_setup = rs
    new.tt_expert_dispatch_table = TtDispatchModule.shard_expert_dispatch_table(mesh, table, dispatch_axis=0)
    d = copy.copy(disp)
    d.experts_per_chip, d.num_routed_experts, d.max_dispatch_buffer_token_size = epcv, EV, buf_v
    new.dispatch_module = d
    c = copy.copy(moe.combine_module)
    c.experts_per_chip = epcv
    new.combine_module = c
    src = moe.routed_expert
    rg, ru, rd = replica_weights(mesh, plan, src_root, src.weights_dtype)
    idx = ttnn.from_torch(
        ExpertMapping.create_global_expert_idx_table(epcv, dgs, ndg),
        mesh_mapper=get_ep_mesh_mapper(mesh),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        dtype=ttnn.uint32,
    )
    idx = ttnn.squeeze(ttnn.squeeze(idx, 0), 0)
    r = copy.copy(src)
    r.experts_per_chip = epcv
    r.global_expert_idx_table = idx
    r.gate_projs, r.up_projs, r.down_projs = src.gate_projs + rg, src.up_projs + ru, src.down_projs + rd
    new.routed_expert = r
    new.num_routed_experts, new.experts_per_chip = EV, epcv
    fused = ROUTE_OFFSETS if fused is None else fused
    new.gate = ReplicaGate(moe.gate, mesh, plan, seq, k, mask=rs.experts_in_dispatch_group, fused=fused)
    if fused:
        new.routing_setup = FusedRoutingSetup(new.gate, rs)
    else:
        # offset_cumsum's histogram all-gather at E = 480 is a program of its own (the decode MoE at 384 reuses the
        # prefill's): build it here, on an empty L1, as the decode step will call it (a DRAM index tile, every row
        # pad)
        warm = ttnn.from_torch(
            torch.full((seq, k), EV, dtype=torch.int32),
            device=mesh,
            dtype=ttnn.uint16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        for t in rs(ttnn_top_k_experts_indices=warm, num_routed_experts=EV, num_experts_per_tok=k):
            if t is not None:
                ttnn.deallocate(t)
        ttnn.deallocate(warm)
    v41_moe.moe = new
    if SET_ARM is not None and arm == SET_ARM:
        logger.info(f"V41_SKM_REPLICAS: layer {layer}, set {SET_FILE} (sha256 {_set_file()[1]}), arm {arm}")
    logger.info(
        f"V41_EP_REPLICAS={arm}: layer {layer}, {plan.E} slots -> {EV} virtual experts ({epcv} a chip), dispatch "
        f"buffer {disp.max_dispatch_buffer_token_size} -> {buf_v} rows, cache {_cache_dir(src_root, arm)}, "
        f"routing setup {'fused (replica_route)' if fused else 'stock (replica_choice, masked_bincount, offset_cumsum)'}"
    )
    return plan
