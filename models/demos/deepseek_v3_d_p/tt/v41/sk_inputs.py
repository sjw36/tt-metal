# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode step's per-tick host inputs computed on the device (``V41_SK_INPUTS``, default off).

Off (unset), nothing here runs and the decoder stages every input as before.
The values, comma separated:

* ``rope``: the three RoPE row pairs a step reads (``rope0``, ``ropec``, ``ropeg``) are gathered inside the traced
  step from tables resident in DRAM (``[max_seq_len, rope_dim]`` bf16 row-major, cos and sin of the ratio-0 and the
  compressed frequencies, replicated over the stage's mesh, one set per mesh and length) by one uint32 page a rank
  (``PAGE``: the rows' positions, then ``positions // 2 * 2``). The tables are ``cos_sin``'s values, computed in the
  per-step call's own shape (``BLOCK`` positions a call) and converted to bf16 by the same ``ttnn.from_torch`` as
  the per-step rows, so a gathered row is the staged row word for word (``ttnn.embedding`` copies rows).
* ``page`` (with ``rope``): the token ids, the window ring's slot and each ratio's ``newest``, ``comp`` and
  ``visible`` rows ride in the same page, computed on the host by the expressions ``_host_inputs`` uses and sliced
  inside the step: one staged tensor instead of nine to eleven. ``visible`` (the masks' only input, a float column)
  is derived on the device only if a mask reads it.
* ``engram`` (with ``rope``): the Engram layers' host row gather (``V41EngramTable.packed``, 768 rows a step on
  stages 0 and 1) split over ``V41_SK_ENGRAM_THREADS`` threads (default 16), the live chips' rows in one dispatch,
  and a mapped table (``TT_V41_ENGRAM_MMAP=1``) advised ``MADV_RANDOM``, so a row whose page is not in the page
  cache brings in its own page and not a readahead window. Host only; the same bytes (measured:
  the gather's cost is page faults, 5.8 -> 1.5 ms a tick with 13 % of the rows' pages not cached, 1.4 -> 1.1 with
  all of them cached). The advice is per mapping, so the prefill's gathers from the same table see it too.

The page's words (uint32, one row a rank, ``ROWS`` words a field): ``pos``, ``posg``, then under ``page``
``token``, ``ring`` and per ratio (ascending) ``newest``, ``comp``, ``visible``. Every derived tensor has the shape,
dtype and layout of the staged one it replaces.

The end state: the persistent stage program's first phase reads this page and does the same gathers and
slices; the positions can then advance on the device (``pos += 1`` a step for the live rows), the host writing the
page only when a slot joins, leaves or is restored.
"""

import ctypes
import os

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.engram import V41EngramTable
from models.demos.deepseek_v3_d_p.tt.v41.rope import cos_sin

ROWS = 32
BLOCK = 64  # positions per cos_sin call building the tables: the [sp, ROWS] = [2, 32] step's own call
PAGE = "skpage"
KNOWN = ("rope", "page", "engram")
PAGE_SIZE = 4096
MADV_RANDOM = 1  # <sys/mman.h>


def switch(value: str | None = None) -> frozenset:
    """``V41_SK_INPUTS`` -> its set of values (refused unless known; ``page`` needs ``rope``)."""
    value = os.environ.get("V41_SK_INPUTS", "") if value is None else value
    out = frozenset(v for v in value.split(",") if v)
    assert out <= set(KNOWN), f"V41_SK_INPUTS={value!r}: known values are {KNOWN}"
    assert "page" not in out or "rope" in out, f"V41_SK_INPUTS={value!r}: page needs rope"
    assert "engram" not in out or "rope" in out, f"V41_SK_INPUTS={value!r}: engram needs rope"
    return out


def engram_gather(engram: dict) -> str:
    """``engram``: each Engram layer's host table (``V41EngramTable``) gathers its rows ``V41_SK_ENGRAM_THREADS``
    ways (default 16; ``gather_threads``), and a mapped table (``TT_V41_ENGRAM_MMAP=1``) is advised ``MADV_RANDOM``
    over its whole mapping. A device-resident table is left alone. Idempotent (the stage's decoders share the
    tables). Returns one line for the log."""
    threads = int(os.environ.get("V41_SK_ENGRAM_THREADS", "16"))
    mapped = os.environ.get("TT_V41_ENGRAM_MMAP", "0") == "1"
    done = []
    for layer, e in sorted(engram.items()):
        table = e.table
        if not isinstance(table, V41EngramTable):
            done.append(f"layer {layer}: device table, untouched")
            continue
        table.gather_threads = threads
        if mapped:
            base, nbytes = table.rows.data_ptr(), table.rows.numel() * table.rows.element_size()
            start = base & ~(PAGE_SIZE - 1)
            libc = ctypes.CDLL(None, use_errno=True)
            libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            rc = libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(nbytes + base - start), MADV_RANDOM)
            assert rc == 0, f"madvise(MADV_RANDOM) on layer {layer}'s table: errno {ctypes.get_errno()}"
        done.append(f"layer {layer}: {threads} threads" + (", MADV_RANDOM" if mapped else ", not mapped"))
    return "; ".join(done)


SK_INPUTS = switch()

_TABLES: dict = {}  # (id(mesh), length) -> {"cos0", "sin0", "cosc", "sinc"}: the resident tables


def table_rows(config, compressed: bool, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 cos, sin ``[length, rope_dim]`` at positions ``0 .. length - 1``, ``BLOCK`` positions a ``cos_sin`` call."""
    parts: list[list[torch.Tensor]] = [[], []]
    for start in range(0, length, BLOCK):
        pos = torch.arange(start, min(start + BLOCK, length))
        for part, t in zip(parts, cos_sin(config, compressed, pos)):
            part.append(t.view(len(pos), -1))
    return tuple(torch.cat(p) for p in parts)


def device_tables(mesh, config, length: int) -> dict:
    """The resident tables of ``mesh`` for positions below ``length`` (built once; shared by the stage's decoders)."""
    key = (id(mesh), length)
    if key not in _TABLES:
        out = {}
        for suffix, compressed in (("0", False), ("c", True)):
            for name, t in zip(("cos", "sin"), table_rows(config, compressed, length)):
                out[name + suffix] = ttnn.from_torch(
                    t,
                    device=mesh,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                )
        _TABLES[key] = out
    return _TABLES[key]


def fields(sk: frozenset, ratios) -> list[str]:
    """The page's fields in order."""
    out = ["pos", "posg"]
    if "page" in sk:
        out += ["token", "ring"]
        for r in sorted(ratios):
            out += [f"newest{r}", f"comp{r}", f"visible{r}"]
    return out


def host_page(sk: frozenset, ratios, ids, positions, active, ring_slot: int, pool) -> ttnn.Tensor:
    """The step's page, a host tensor per rank: ``ids`` int32 ``[sp, 1, ROWS]``, ``positions`` int64 and ``active``
    bool ``[sp, ROWS]`` as ``_host_inputs`` builds them, ``ring_slot`` its ``step % RING``. The per-ratio rows are
    ``_host_inputs``' own expressions."""
    sp = positions.shape[0]
    rows = {"pos": positions, "posg": positions // 2 * 2}
    if "page" in sk:
        rows["token"] = ids.view(sp, ROWS)
        rows["ring"] = torch.full((sp, ROWS), ring_slot, dtype=torch.int64)
        for ratio in sorted(ratios):
            visible = torch.where(active, (positions + 1) // ratio, torch.zeros_like(positions))
            rows[f"newest{ratio}"] = torch.where(visible > 0, visible - 1, torch.full_like(visible, -1))
            writes = active & (positions % ratio == ratio - 1)
            rows[f"comp{ratio}"] = torch.where(writes, positions // ratio, torch.full_like(positions, -1))
            rows[f"visible{ratio}"] = visible
    page = torch.cat([rows[f].to(torch.int64) for f in fields(sk, ratios)], dim=1)
    # int32 as the staged rows are (their -1 sentinel converted by the same from_torch)
    return pool.per_rank(page.to(torch.int32).view(sp, 1, 1, -1), ttnn.uint32, device=False)


class Inputs(dict):
    """The step's inputs as the graph reads them: the staged buffers, the page's fields, and under ``page`` a ratio's
    ``visible`` column derived the first time a mask reads it."""

    def __init__(self, buffers: dict, page, sk: frozenset, ratios, tables: dict):
        super().__init__(buffers)
        self.page, self.sk, self.ratios = page, sk, sorted(ratios)
        self.at = {f: i for i, f in enumerate(fields(sk, ratios))}
        pos, posg = (ttnn.reshape(self.row(f), (1, ROWS)) for f in ("pos", "posg"))
        for key, ids, suffix in (("rope0", pos, "0"), ("ropec", pos, "c"), ("ropeg", posg, "c")):
            self[key] = tuple(
                ttnn.reshape(
                    ttnn.embedding(ids, tables[name + suffix], layout=ttnn.TILE_LAYOUT), (1, 1, ROWS, -1)
                )
                for name in ("cos", "sin")
            )
        if "page" in sk:
            self["token"] = ttnn.reshape(self.row("token"), (1, 1, ROWS))
            self["ring"] = self.row("ring")
            for r in self.ratios:
                self[f"newest{r}"], self[f"comp{r}"] = self.row(f"newest{r}"), self.row(f"comp{r}")

    def row(self, field: str):
        """A field of the page: uint32 ``[1, 1, 1, ROWS]`` row-major (the staged int rows' form)."""
        i = self.at[field]
        return ttnn.slice(self.page, [0, 0, 0, i * ROWS], [1, 1, 1, (i + 1) * ROWS])

    def __missing__(self, key: str):
        if "page" in self.sk and key.startswith("visible") and key[len("visible") :].isdigit():
            # fp32 [1, 1, ROWS, 1] tiled: the counts (< 2^24, exact in fp32) as a column
            t = ttnn.typecast(ttnn.to_layout(self.row(key), ttnn.TILE_LAYOUT), ttnn.float32)
            self[key] = ttnn.transpose(t, 2, 3)
            return self[key]
        raise KeyError(key)
