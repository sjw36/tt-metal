# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The exactness check of ``V41_SK_INPUTS=engram`` (tt/v41/sk_inputs.py).
Host only, no device: it maps one Engram layer's packed table as the
harness does (``TT_V41_ENGRAM_MMAP=1``), applies ``sk_inputs.engram_gather`` to it, and for ``ticks`` decode steps of
the live path's shape (8 chips x 8 rows x 12 hash columns = 768 rows, uniform random) compares every word
``V41EngramTable.packed_many`` and ``packed`` deliver against a plain ``torch.index_select`` of the same rows. Each
tick also times the first-touch gather, the split one and the plain one alternating ticks (the second touch of a row
finds its page mapped), with the rows' pages not in the page cache counted before the tick (mincore).

Usage: python sk_engram_check.py [ticks=20] [layer=1] [seed=0]
"""

import ctypes
import json
import os
import statistics
import sys
import time
from types import SimpleNamespace

import torch

from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as cfg
from models.demos.deepseek_v3_d_p.tt.v41 import sk_inputs
from models.demos.deepseek_v3_d_p.tt.v41.engram import PACKED_WIDTH, V41EngramTable
from models.demos.deepseek_v3_d_p.tt.v41.engram_checkpoint import load_packed_table, packed_table_path

ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 20
layer = int(sys.argv[2]) if len(sys.argv) > 2 else 1
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
CHIPS, ROWS_PER_CHIP, COLS = 8, 8, 12  # a stage's (2, 4) mesh, 64 rows a step, n_hash_cols = (4 - 1) * 4
PAGE, ROW = 4096, 2 * PACKED_WIDTH

assert os.environ.get("TT_V41_ENGRAM_MMAP") == "1", "run with TT_V41_ENGRAM_MMAP=1 (the harness's and the arm's)"
path = packed_table_path(layer)
rows = dict(zip(cfg.ENGRAM_LAYER_IDS, cfg.ENGRAM_NUM_EMBEDDINGS))[layer]
table = V41EngramTable.from_packed(load_packed_table(path, rows), cfg.ENGRAM_HEAD_DIM)
assert table.gather_threads == 0, "the switch-off default"
line = sk_inputs.engram_gather({layer: SimpleNamespace(table=table)})
print(f"{path}: {rows} rows; engram_gather: {line}; torch threads {torch.get_num_threads()}")
assert table.gather_threads == int(os.environ.get("V41_SK_ENGRAM_THREADS", "16")), table.gather_threads

base = table.rows.data_ptr()
libc = ctypes.CDLL(None, use_errno=True)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
vec = ctypes.create_string_buffer(2)


def not_cached(ids: torch.Tensor) -> int:
    n = 0
    for r in ids.tolist():
        a, b = base + r * ROW, base + r * ROW + ROW - 1
        p0 = a & ~(PAGE - 1)
        length = (b & ~(PAGE - 1)) - p0 + PAGE
        assert libc.mincore(ctypes.c_void_p(p0), ctypes.c_size_t(length), vec) == 0
        n += not all(vec.raw[i] & 1 for i in range(length // PAGE))
    return n


gen = torch.Generator().manual_seed(seed)
first = {"split": [], "plain": []}
second = {"split": [], "plain": []}
cold, bad_many, bad_one = [], 0, 0
for t in range(ticks):
    ids = torch.randint(0, rows, (CHIPS * ROWS_PER_CHIP, COLS), generator=gen, dtype=torch.int64)
    cold.append(not_cached(ids.flatten()))
    out = torch.zeros(CHIPS * ROWS_PER_CHIP * COLS, PACKED_WIDTH, dtype=torch.uint16)
    pairs = [
        (ids[c * ROWS_PER_CHIP : (c + 1) * ROWS_PER_CHIP].flatten(), out[c * 96 : (c + 1) * 96]) for c in range(CHIPS)
    ]
    ref = torch.empty_like(out)
    order = ("split", "plain") if t % 2 == 0 else ("plain", "split")
    for k, which in enumerate(order):
        t0 = time.perf_counter()
        if which == "split":
            table.packed_many(pairs)
        else:
            torch.index_select(table.rows, 0, ids.flatten(), out=ref)
        (first if k == 0 else second)[which].append(1e3 * (time.perf_counter() - t0))
    bad_many += int(not torch.equal(out, ref))
    one = torch.empty_like(out)
    table.packed(ids.flatten(), one)  # the single-call form (the prefill's), split too
    bad_one += int(not torch.equal(one, ref))
    out.zero_()
    table.gather_threads = 0  # the switch-off call on the same table object
    table.packed_many(pairs) if False else [table.packed(i, o) for i, o in pairs]
    table.gather_threads = int(os.environ.get("V41_SK_ENGRAM_THREADS", "16"))
    bad_many += int(not torch.equal(out, ref))

med = lambda xs: round(statistics.median(xs), 3) if xs else None  # noqa: E731
result = {
    "ticks": ticks,
    "rows_a_tick": CHIPS * ROWS_PER_CHIP * COLS,
    "not_cached_median": med(cold),
    "words_differ_packed_many": bad_many,
    "words_differ_packed": bad_one,
    "first_touch_ms": {k: med(v) for k, v in first.items()},
    "second_touch_ms": {k: med(v) for k, v in second.items()},
}
print("V41_SKI_ENGRAM_CHECK " + json.dumps(result))
assert bad_many == 0 and bad_one == 0, result
