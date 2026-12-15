# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode pool split across a mesh row's TP columns (``V41_POOL_SPLIT``).

Unset (the default), every store of ``V41DecodePool`` is replicated over the TP columns and nothing here runs.
``V41_POOL_SPLIT=index``: the index keys (``index_k`` and the candidate source's block pages) are split by user:
column ``c`` holds the slots ``u`` with ``u % tp == c`` (``SplitOwners.owner``) at local slot ``u // tp``, so a
column's stores are ``users / tp`` slots wide. Each column selects for its own users only: the step's index query,
head weights and pins are taken to the column's users' rows (``own_query``, ``own_pins``; a one-hot matmul and
``own_words``, both exact), the unchanged selection programs run on ``users / tp`` rows against the local keys, and
the selections are gathered over the columns into the tile every column's attention reads (``gather_topk``). The
candidate source's published blocks stay with their column (only its own users' consumers read them). Every row of
the gathered selection is the replicated selection's row bit for bit: the programs work row by row and read the same
words.

``V41_POOL_SPLIT=index,kv`` (first form): the compressed KV rows are split too. A source's
KV tensor holds every user's window rings (replicated, as before), then its column's users' compressed rows, then a
staging region of ``users x INDEX_TOPK`` rows. Before a layer attends with a selection it has not staged, every
column copies its users' selected rows into a staging tensor (``kernels/kv_gather.cpp``, per chip), the staging
tensors are gathered over the columns (one ``all_gather_async``) and copied into the KV tensor's staging region, and
the layer's index rows point there: selection i of user u at ``staging + u * INDEX_TOPK + i`` (``stage_rows``). The
copies move bytes, so ``sparse_sdpa`` reads the replicated pool's row values in the same order. One user a column
only (``users == tp``): the gather's column order is then the user order.

``V41_POOL_SPLIT=index,kv,pos`` (ported without the fabric form):
``stage_rows`` stages as above but returns no positions; the layer's index rows are
``fused_index_rows(..., positional=True)`` over the selection itself, which writes selection i of user u as
``staging + u * INDEX_TOPK + i`` (the sentinel kept) in the one program it already is, in place of the positions' six
tile programs (to_layout, typecast, eq, where, typecast, to_layout). The same integers, so bit-identical by
construction.

Recoveries of the split's cost, each its own word, off
by default:

``ownq`` (needs ``index`` and ``V41_IXL=bq,wred,w0``): the index query's one program (``indexer_kernels.q_b``) and the
head weights' pick (``w_tiles_w0`` mode 1) write the column's own rows themselves (row j user ``j * tp + c``'s, the rows
past its users zero; a per-chip column argument), in place of ``own_query``'s concat, two one-hot matmuls and heads.
The same bytes moved: the one-hot matmul moves every value exactly (its rows past the users +0.0).

``gtk`` (needs ``index``): ``gather_topk``'s rows of the gathered tiles put in user order, the pad rows the sentinel,
by one program (``kernels/own_topk.cpp``) in place of the slice, the two layout moves, the permute, the reshape and the
concat; the all-gather is the same tile all-gather (of every tile row, not the column's users' rows alone).

``xrows`` (needs ``pos`` and ``V41_SK_ATTN=...,xrows``): a plain layer's index rows written by SkQKV's idle writers as
``fused_index_rows(..., positional=True)`` writes them (``batch_decode``), the staging still run before the attention.

``V41_POOL_SPLIT_CHECK=<n>``: the first n eager calls of ``ownq`` and ``gtk`` a site each compared with the adapter
path they replace, word for word on every chip (``V41_POOL_SPLIT check ...``); ``xrows`` is ``V41_SAC_CHECK``'s."""

import os

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41 import indexer_kernels as _ik
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import _cores

POOL_SPLIT = frozenset(p for p in os.environ.get("V41_POOL_SPLIT", "").split(",") if p)
assert POOL_SPLIT <= {"index", "kv", "pos", "ownq", "gtk", "xrows", "ownw", "agpg", "agwk"}, (
    f"V41_POOL_SPLIT={sorted(POOL_SPLIT)}: index, kv, pos, ownq, gtk, xrows, ownw, agpg, agwk"
)
assert "kv" not in POOL_SPLIT or "index" in POOL_SPLIT, "V41_POOL_SPLIT=kv needs index (the owner selects)"
assert "pos" not in POOL_SPLIT or "kv" in POOL_SPLIT, "V41_POOL_SPLIT=pos needs kv (it indexes the staged rows)"
assert not ({"ownq", "gtk"} & POOL_SPLIT) or "index" in POOL_SPLIT, "V41_POOL_SPLIT=ownq / gtk need index"
assert "xrows" not in POOL_SPLIT or "pos" in POOL_SPLIT, "V41_POOL_SPLIT=xrows needs pos (SkQKV writes positions)"
OWNQ = "ownq" in POOL_SPLIT
GTK = "gtk" in POOL_SPLIT
XROWS = "xrows" in POOL_SPLIT
# further recoveries, each needing kv:
# ownw: the compressed rows' writes filtered to their owner column by scatter_rows itself (pool.scatter_rows own_tp),
#   in place of own_writes' own_words program;
# agpg: the staged rows gathered as uint32 tiles of 4 KB (the 1,088-byte bfp8 pages packed end to end per column, the
#   same bytes in about a quarter of the pages): kv_gather writes the packed stream, copy_pages reads it;
# agwk: the staging all-gather with num_workers_per_link = V41_POOL_SPLIT_AG_WORKERS (default 4).
# The TP axis' ring topology and a third link are not offered: per_axis_topology gives Ring only on an axis the fabric
# wraps (the stage's 2x4 mesh rows do not), and fabric_num_links() is already the Blackhole fabric's 2.
OWNW = "ownw" in POOL_SPLIT
AGPG = "agpg" in POOL_SPLIT
AGWK = "agwk" in POOL_SPLIT
AG_WORKERS = int(os.environ.get("V41_POOL_SPLIT_AG_WORKERS", "4") or 4)
assert not (OWNW or AGPG or AGWK) or "kv" in POOL_SPLIT, "V41_POOL_SPLIT=ownw / agpg / agwk need kv"
PS_CHECK = int(os.environ.get("V41_POOL_SPLIT_CHECK", "0") or 0)
# V41_POOL_SPLIT_X2=<words> (timing only): each named program of the kv staging
# and write path issued twice, the first result discarded, to measure its own cost in the stage step by difference
# (gather: kv_gather; ag: the staging all-gather; copy: copy_pages into the staging region; own: own_writes). Every
# duplicate writes what the single call writes (a discarded tensor, or the same bytes again), so the step's results
# are unchanged.
X2 = frozenset(p for p in os.environ.get("V41_POOL_SPLIT_X2", "").split(",") if p)
assert X2 <= {"gather", "ag", "copy", "own"}, f"V41_POOL_SPLIT_X2={sorted(X2)}: gather, ag, copy, own"
assert not X2 or "kv" in POOL_SPLIT, "V41_POOL_SPLIT_X2 times the kv staging: needs kv"
_ps_checked: dict = {}
POSITIONAL = "pos" in POOL_SPLIT  # stage_rows returns no positions
assert not OWNQ or {"bq", "wred", "w0"} <= _ik.IXL, "V41_POOL_SPLIT=ownq needs V41_IXL=bq,wred,w0 (their writers)"
SENTINEL = 0xFFFFFFFF
_KERNEL = "models/demos/deepseek_v3_d_p/tt/v41/kernels/own_words.cpp"
_HIFI4 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False, math_approx_mode=False
)
_SEEN: set = set()  # said once a what


def say_once(what: str, text: str) -> None:
    if what not in _SEEN:
        _SEEN.add(what)
        print(f"V41_POOL_SPLIT {text}")


def ps_checking(word: str, site) -> bool:
    """Whether the next call of ``word`` at ``site`` is checked (V41_POOL_SPLIT_CHECK)."""
    return _ps_checked.get((word, site), 0) < PS_CHECK


def ps_check(word: str, site, new, ref):
    """V41_POOL_SPLIT_CHECK: ``new`` (the recovery's output) against ``ref`` (the adapter path's) word for word on
    every chip, said as ``V41_POOL_SPLIT check <word> <site> <n>: ... words differing per chip [...]`` (and, for bf16,
    how many of them are +0.0 against -0.0)."""
    from loguru import logger

    n = _ps_checked.get((word, site), 0) + 1
    _ps_checked[(word, site)] = n
    words, zeros = [], []
    for da, db in zip(ttnn.get_device_tensors(new), ttnn.get_device_tensors(ref)):
        a, b = _ik._raw(da), _ik._raw(db)
        if a.shape != b.shape:
            words.append(-1)
            zeros.append(-1)
            continue
        diff = a != b
        words.append(int(diff.sum()))
        zeros.append(int((diff & ((a & 0x7FFF) == 0) & ((b & 0x7FFF) == 0)).sum()) if a.element_size() == 2 else 0)
    logger.info(
        f"V41_POOL_SPLIT check {word} {site} {n}: {tuple(new.shape)} {new.dtype} {new.layout} against "
        f"{tuple(ref.shape)} {ref.dtype} {ref.layout}: words differing per chip {words} (signed zeros {zeros})"
    )
    return words


def own_words(src, tables: dict):
    """``src`` ``[1, 1, 1, N]`` uint32 row-major (one page, the same words on every chip of a mesh row) -> a new
    tensor of the same shape whose word ``j`` on chip ``(r, c)`` is ``src[sel] + add`` for ``(sel, add) =
    tables[c][j]`` (the sentinel where ``sel`` or the word is the sentinel; ``kernels/own_words.cpp``)."""
    assert src.dtype == ttnn.uint32 and src.layout == ttnn.ROW_MAJOR_LAYOUT, (src.dtype, src.layout)
    shape = tuple(src.shape)
    assert shape[:3] == (1, 1, 1), shape
    n = int(shape[3])
    mesh = src.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, n]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    coords, cores = _cores(mesh, 1)
    cx, cy = coords[0]
    accessors = ttnn.TensorAccessorArgs(src).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    line = (n * 4 + 63) // 64 * 64
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64 + 2 * line)
    cbs = [ttnn.CBDescriptor(total_size=64 + 2 * line, core_ranges=cores, format_descriptors=[fmt])]
    mpd = ttnn.MeshProgramDescriptor()
    rows, cols = tuple(mesh.shape)
    for r in range(rows):
        for c in range(cols):
            table = tables[c]
            assert len(table) == n, (len(table), n)
            args = ttnn.RuntimeArgs()
            args[cx][cy] = [src.buffer_address(), out.buffer_address()] + [int(v) & SENTINEL for pair in table for v in pair]
            kernel = ttnn.KernelDescriptor(
                kernel_source=_KERNEL,
                core_ranges=cores,
                compile_time_args=[0, n] + list(accessors),
                runtime_args=args,
                config=ttnn.ReaderConfigDescriptor(),
            )
            coord = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)
    return ttnn.generic_op([src, out], mpd)


class SplitOwners:
    """Who holds what under ``V41_POOL_SPLIT=index``: user ``u`` of a mesh row on column ``u % tp`` at local slot
    ``u // tp``; the per-chip tensors and tables that take a mesh row's replicated step to a column's own."""

    def __init__(self, mesh_device, users: int, rows: int):
        self.mesh_device = mesh_device
        self.sp, self.tp = tuple(mesh_device.shape)
        self.users, self.rows = users, rows
        assert self.tp > 1, "V41_POOL_SPLIT on one column: nothing to split"
        assert users % self.tp == 0, f"V41_POOL_SPLIT: {users} users a pool do not divide over {self.tp} columns"
        self.local_users = users // self.tp
        # the query's one-hot: row j of column c's is user j * tp + c's (rows past the column's users zero)
        host = torch.zeros(1, self.tp, rows, rows, dtype=torch.float32)
        for c in range(self.tp):
            for j in range(self.local_users):
                host[0, c, j, self.user(c, j)] = 1.0
        self.onehot = ttnn.from_torch(
            host,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, (self.sp, self.tp), dims=(None, 1)),
        )
        self._write_tables: dict = {}
        sent = (SENTINEL, 0)
        self.pin_tables = {
            c: [(self.user(c, j), 0) if j < self.local_users else sent for j in range(rows)] for c in range(self.tp)
        }

    def owner(self, u: int) -> int:
        return u % self.tp

    def local(self, u: int) -> int:
        return u // self.tp

    def user(self, c: int, j: int) -> int:
        return j * self.tp + c

    def own_query(self, q, w):
        """The index query ``q`` ``[1, H, ROWS, D]`` and head weights ``w`` ``[1, 1, ROWS, H]`` (bf16 tiles, row u
        user u's on every column) -> the column's: row j user ``j * tp + c``'s, the rows past its users zero. A
        one-hot matmul, one 1.0 a row in fp32 accumulation: every value moves exactly."""
        heads = int(q.shape[1])
        qc = ttnn.experimental.nlp_concat_heads(q)
        qo = ttnn.matmul(self.onehot, qc, dtype=ttnn.bfloat16, compute_kernel_config=_HIFI4)
        ttnn.deallocate(qc)
        q_own, _, _ = ttnn.experimental.nlp_create_qkv_heads(qo, num_heads=heads, num_kv_heads=0, transpose_k_heads=False)
        ttnn.deallocate(qo)
        w_own = ttnn.matmul(self.onehot, w, dtype=ttnn.bfloat16, compute_kernel_config=_HIFI4)
        return q_own, w_own

    def own_pins(self, newest):
        """The tile's pin page ``[1, 1, 1, ROWS]`` (word u user u's newest row) -> the column's (word j user ``j * tp
        + c``'s; the sentinel past its users)."""
        return own_words(newest, self.pin_tables)

    def own_writes(self, idx, stride: int):
        """A step's write index ``[1, 1, 1, ROWS]`` (word i user i's row within its slot, ``scatter_rows`` at
        ``dst_base + i * stride + idx[i]``) -> the column's for ``stride`` 0: user i's word plus its local slot's
        first row (``(i // tp) * stride``) on its owner's column, the sentinel on the others."""
        n = int(idx.shape[3])
        key = (n, stride)
        if "own" in X2 and not getattr(self, "_x2_own", False):  # V41_POOL_SPLIT_X2=own: issued twice
            self._x2_own = True
            try:
                ttnn.deallocate(self.own_writes(idx, stride))
            finally:
                self._x2_own = False
        if key not in self._write_tables:
            self._write_tables[key] = {
                c: [(i, self.local(i) * stride) if self.owner(i) == c else (SENTINEL, 0) for i in range(n)]
                for c in range(self.tp)
            }
        return own_words(idx, self._write_tables[key])

    def gather_topk(self, topk, ccl, pad, site=None):
        """``gather_topk``; under ``V41_POOL_SPLIT=...,gtk`` its rows put in order by one program (``own_topk``)."""
        if not GTK:
            return self.gather_topk_adapters(topk, ccl, pad)
        say_once("gtk", f"gtk: the gathered selections in user order by one program ({self.users} users)")
        ref = self.gather_topk_adapters(topk, ccl, pad) if ps_checking("gtk", site) else None
        tiles = ttnn.to_layout(topk, ttnn.TILE_LAYOUT)
        gathered = ccl.tp_all_gather(tiles, dim=1)  # [1, tp, ROWS, K]: column c's tile rows
        ttnn.deallocate(tiles)
        rows = self.users if pad is None else self.users + int(pad.shape[2])
        out = own_topk(gathered, self.users, self.tp, rows)
        ttnn.deallocate(gathered)
        if ref is not None:
            ps_check("gtk", site, out, ref)
            ttnn.deallocate(ref)
        return out

    def gather_topk_adapters(self, topk, ccl, pad):
        """The column's selections ``[1, 1, ROWS, K]`` uint32 row-major (row j user ``j * tp + c``'s, ``j <
        local_users``) -> the tile's ``[1, 1, ROWS, K]`` on every column (row u user u's, then ``pad``, the sentinel
        rows past the users): one all-gather over the columns."""
        k = int(topk.shape[3])
        mine = ttnn.slice(topk, [0, 0, 0, 0], [1, 1, self.local_users, k])
        # gathered as tiles (a row-major uint32 row gathered by all_gather_async has arrived as stale memory:
        # batch_decode DeviceSampler.gather); the layout moves are exact
        tiles = ttnn.to_layout(mine, ttnn.TILE_LAYOUT)
        ttnn.deallocate(mine)
        gathered = ccl.tp_all_gather(tiles, dim=1)  # [1, tp, local_users, K]: column-major
        ttnn.deallocate(tiles)
        both = ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(gathered)
        if self.local_users > 1:
            both = ttnn.permute(both, (0, 2, 1, 3))  # [1, local_users, tp, K]: row j * tp + c
        rows = ttnn.reshape(both, [1, 1, self.users, k])
        return ttnn.concat([rows, pad], dim=2) if pad is not None else rows

    def join_index(self, rank: int, u: int, n: int, values: torch.Tensor, sp: int):
        """The join's key index of slot (``rank``, ``u``): ``values`` on the slot's chip ``(rank, owner(u))``, the
        sentinel on every other chip (a per-chip host tensor ``[1, 1, 1, n]`` a chip)."""
        host = torch.full((sp, self.tp, 1, n), -1, dtype=torch.int32)
        host[rank, self.owner(u), 0, : values.numel()] = values.to(torch.int32)
        return ttnn.from_torch(
            host,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, (sp, self.tp), dims=(0, 1)),
        )


_OWN_TOPK = "models/demos/deepseek_v3_d_p/tt/v41/kernels/own_topk.cpp"


def own_topk(gathered, users: int, tp: int, rows: int):
    """``V41_POOL_SPLIT=...,gtk``: the gathered tiles ``[1, tp, R, K]`` uint32 (column c's selections, its row j user
    ``j * tp + c``'s) -> ``[1, 1, rows, K]`` uint32 row-major: row u (u < users) column ``u % tp``'s row ``u // tp``,
    the rows past the users the sentinel (``kernels/own_topk.cpp``, one row a core). The same words as the slice,
    layout moves, permute, reshape and concat of ``gather_topk_adapters``."""
    assert gathered.layout == ttnn.TILE_LAYOUT and gathered.dtype == ttnn.uint32, (gathered.layout, gathered.dtype)
    shape = tuple(gathered.shape)
    k = int(shape[3])
    assert shape[:2] == (1, tp) and k % 32 == 0 and users % tp == 0 and users // tp <= int(shape[2]) and users <= rows
    mesh = gathered.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, k]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(mesh, rows)
    parts = [(i * rows // len(coords), (i + 1) * rows // len(coords) - i * rows // len(coords)) for i in range(len(coords))]
    args = ttnn.RuntimeArgs()
    for (cx, cy), (first, count) in zip(coords, parts):
        args[cx][cy] = [gathered.buffer_address(), out.buffer_address(), first, count]
    kernel = ttnn.KernelDescriptor(
        kernel_source=_OWN_TOPK,
        core_ranges=cores,
        compile_time_args=[0, k, users, tp, int(shape[2]) // 32]
        + ttnn.TensorAccessorArgs(gathered).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        runtime_args=args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    size = 64 + k * 4
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=size)
    cbs = [ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[fmt])]
    return ttnn.generic_op([gathered, out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))


class NoMasks:
    """``masks`` under the split: the additive masks are the tile's rows in user order, which the column's own rows
    are not; the selections the split takes are the unmasked ones (V41_DECODE_INDEX_MASK=drop, V41_SK_ATTN=...,imask)."""

    def __getitem__(self, ratio):
        raise AssertionError("V41_POOL_SPLIT=index: a masked selection is not split (needs imask and INDEX_MASK=drop)")

    def get(self, ratio, default=None):
        return self[ratio]


_GATHER = "models/demos/deepseek_v3_d_p/tt/v41/kernels/kv_gather.cpp"


_PACK = 4096  # agpg: a uint32 tile's bytes
_BFP8_PAGE = 1088  # a bfloat8_b tile's bytes (two half-tile rows)


def packed_tiles(k: int) -> int:
    """agpg: the 4 KB uint32 tiles a column's ``k / 2`` packed bfp8 pages fill."""
    return -(-(k // 2) * _BFP8_PAGE // _PACK)


def kv_gather(kv, sel, base_of, k: int, packed: bool = False):
    """``kernels/kv_gather.cpp`` on every chip: column ``c``'s user ``c``'s selected rows (row ``c`` of ``sel``) from
    ``kv`` (its compressed rows from row ``base_of[c]``) -> a new bfp8 half-tile row tensor ``[1, 1, 16 * k, 32]``,
    row i selection i's row (rows of sentinel selections unwritten). ``packed`` (``agpg``): the same pages packed end
    to end in a uint32 tile tensor ``[1, 1, 32, 32 * packed_tiles(k)]`` (bfp8 page q at byte ``q * 1088`` of the
    tiles' stream)."""
    mesh = kv.device()
    assert k % 2 == 0, k
    if packed:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, 32 * packed_tiles(k)]), ttnn.uint32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
    else:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 16 * k, 32]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
    coords, cores = _cores(mesh, 32)
    parts = [(i * k // len(coords), (i + 1) * k // len(coords) - i * k // len(coords)) for i in range(len(coords))]
    accessors = (
        ttnn.TensorAccessorArgs(kv).get_compile_time_args()
        + ttnn.TensorAccessorArgs(sel).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    )
    size = 64 + (k * 4 + 63) // 64 * 64 + 2 * (576 + 64)
    fmt = ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=size)
    cbs = [ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[fmt])]
    mpd = ttnn.MeshProgramDescriptor()
    rows, cols = tuple(mesh.shape)
    for r in range(rows):
        for c in range(cols):
            args = ttnn.RuntimeArgs()
            for (cx, cy), (first, count) in zip(coords, parts):
                args[cx][cy] = [kv.buffer_address(), sel.buffer_address(), out.buffer_address(), c, base_of[c], first, count]
            kernel = ttnn.KernelDescriptor(
                kernel_source=_GATHER,
                core_ranges=cores,
                compile_time_args=[0, k] + list(accessors) + [_PACK if packed else 0],
                runtime_args=args,
                config=ttnn.ReaderConfigDescriptor(),
            )
            coord = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)
    return ttnn.generic_op([kv, sel, out], mpd)


def _stage(pool, src: int, sel, ccl, copy_pages, kv, packed: bool, workers):
    """``stage_rows``' three programs into ``kv`` (the source's KV tensor, or under the check its copy)."""
    split = pool.split
    k = int(sel.shape[3])
    base_of = [pool.comp_row(src) + split.local(split.user(c, 0)) * pool.slots[src].cap for c in range(split.tp)]
    extra = {} if workers is None else {"num_workers_per_link": workers}
    if X2:
        say_once("x2", f"X2 {sorted(X2)}: issued twice (timing only)")
    if "gather" in X2:
        ttnn.deallocate(kv_gather(kv, sel, base_of, k, packed=packed))
    mine = kv_gather(kv, sel, base_of, k, packed=packed)
    if "ag" in X2:
        ttnn.deallocate(ccl.tp_all_gather(mine, dim=2, **extra))
    # [1, 1, 16 * tp * K, 32]: column c's user c's rows, c in order (agpg: [1, 1, 32 * tp, 32 * T], the same per column)
    gathered = ccl.tp_all_gather(mine, dim=2, **extra)
    ttnn.deallocate(mine)
    staging = pool.staging_row(src)
    assert staging % 2 == 0, staging
    stream = (k // 2, packed_tiles(k)) if packed else None
    for _ in range(2 if "copy" in X2 else 1):
        copy_pages(
            gathered, kv, pool.zero_page(), dst_page=staging // 2, row0=0, pages_per_group=4, rows_per_group=0,
            src_stream=stream, n_pages=(split.tp * k // 2) if packed else None,
        )
    ttnn.deallocate(gathered)


def stage_rows(pool, src: int, sel, ccl, copy_pages):
    """``V41_POOL_SPLIT=index,kv``: stage the rows of the tile's selection ``sel`` (``[1, 1, ROWS, K]`` uint32
    row-major, row u user u's, the gathered selection every column holds) of source ``src`` into the KV tensor's
    staging region on every column -> the selection's positions ``[1, 1, ROWS, K]`` uint32 row-major (i where
    selection i is a row, the sentinel where it is not), which ``fused_index_rows`` offsets by ``staging + u * K``."""
    kv = pool.kv[src]
    k = int(sel.shape[3])
    if ps_checking("stage", src) and (AGPG or AGWK):
        # V41_POOL_SPLIT_CHECK: the baseline staging into a copy of the KV tensor, then the switched one
        # into the tensor, the two compared whole
        ref = ttnn.clone(kv)
        _stage(pool, src, sel, ccl, copy_pages, ref, packed=False, workers=None)
        _stage(pool, src, sel, ccl, copy_pages, kv, packed=AGPG, workers=AG_WORKERS if AGWK else None)
        ps_check("stage", src, kv, ref)
        ttnn.deallocate(ref)
    else:
        if AGPG or AGWK:
            say_once("ag", f"staging all-gather: {'packed 4 KB pages' if AGPG else 'bfp8 pages'}, workers {AG_WORKERS if AGWK else 'default'}")
        _stage(pool, src, sel, ccl, copy_pages, kv, packed=AGPG, workers=AG_WORKERS if AGWK else None)
    if POSITIONAL:  # V41_POOL_SPLIT=...,pos: the positions are fused_index_rows' (positional=True)
        return None
    comp = ttnn.typecast(ttnn.to_layout(sel, ttnn.TILE_LAYOUT), ttnn.int32)
    pos = ttnn.where(ttnn.eq(comp, -1), -1, pool.topk_iota(k))
    ttnn.deallocate(comp)
    return ttnn.to_layout(ttnn.typecast(pos, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
