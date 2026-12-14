# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Row-major selection kernels of the DeepSeek-V4.1 indexer (bead F10; ``tt/v41/kernels``, launched through
``ttnn.generic_op``). Both work row by row on a DRAM-interleaved row-major bf16 tensor (one page per row), such as
the indexer's score, so every chip's rows stay local (no collectives; replicated or sharded mesh tensors work).

* :func:`segment_max`: maxima of consecutive runs of 8 or 32 elements of every row in one read of the row, with each
  row's newest element's run pinned to +inf (the candidate source's pin).
* :func:`gather_runs`: per row, the runs of 8 or 32 elements named by a row of run ids, in id order (-inf for an id
  past the row, e.g. the 0xFFFFFFFF sentinel).
* :func:`candidate_scores`: a candidate index source's score of each query's candidate rows only (the rows of its
  candidate blocks, in rank order), from the query, head weights and the row-major index-K cache: the same row
  layout ``gather_runs`` makes of a full score.
"""

import os

import ttnn

_KERNEL_DIR = "models/demos/deepseek_v3_d_p/tt/v41/kernels"
_TILE_BYTES = 32 * 32 * 2  # bf16 tile
_BFP8_TILE_BYTES = 1088  # bfloat8_b tile: 64 exponent bytes, 1,024 mantissa bytes
SEGMAX_BLOCK = 4  # tiles per segment-max chunk: 4096 consecutive row elements
PIN_PAGE = 8  # entries of the per-chip ``query_first`` pin page (V41ChunkTables.query_first)
SENTINEL = 0xFFFFFFFF
GATHER_SEGMENT_BYTES = 64 << 10  # gather_runs streams each source row through L1 in segments of this size
GATHER_MAX_SEGMENTS = 64  # gather_runs.cpp MAX_SEGS
# V41_SK_ATTN=...,isplit: a segment_max of fewer rows than half the
# grid splits each row's chunks over several cores (each output from its own chunk, as before: bit for bit)
SEGMAX_SPLIT = "isplit" in os.environ.get("V41_SK_ATTN", "").split(",")
_SEGMAX_SPLIT_SEEN: set = set()  # said once a shape
# V41_IXL: the index
# layers' levers, default off. ``gather``: a decode gather_runs (at most 32 rows) writes its output from many cores
# (gather_runs_grid), bit for bit gather_runs' output. ``V41_IXL_CHECK=<n>``: the first n
# such calls (eager steps, before any capture) also run gather_runs and compare the two outputs word for word.
# ``idmap``: the candidate selection's rank -> id maps of at most 32 rows as one program (id_map).
# ``cand``: the candidate index sources' batched scoring addresses each user's rows in place (q_rows,
# candidate_scores_users; indexer.py select_users_rows). ``row``: the decode's bounded scores write row u
# only, into row u of one score (ska_index.score_rr ``row``). Read through this module (``indexer_kernels.IXL``) at
# call time: V41_IXL_CHECK runs each switched _index once with it emptied as the reference.
IXL = frozenset(p for p in os.environ.get("V41_IXL", "").split(",") if p)
# ``wred``: the index query's head weights' all-reduce (a 32 x 32 tile, which reduce_scatter_minimal_async
# takes through its 20-program composite) as the composite's own native collectives around two layout programs
# (w_tiles; indexer.py w_all_reduce).
# ``sq`` (the regrouped-sums class): the dense sources' bounded score of user
# u computed for user u's query alone, its 32 heads as the Q tile's rows (sq_scores), in place of score_rr's 32 rows.
# ``topk`` (with ``sq``; the reordered class): the dense sources' bounded top-512 in two stages over the grid
# (sq_topk) in place of itopk's one top-k program, a row a core.
# ``sq8`` (with ``sq``): ``sq`` also on bfloat8_b index keys
# (TT_V41_POOL_INDEX_FORMAT=bfp8): the reader takes the store's 1,088-byte tiles and the unpacker expands them, srcA
# reconfigured as candscore_compute.cpp's BFP8 does; the keys' values are bfp8-exact (pool.py), so the scores are bf16
# keys' sq scores bit for bit. Without it, bfp8 keys fall back to itopk.
# The index layers' fusions (V41_IXL below), each default off and bit-identical off (the code
# without the word is the baseline code):
# ``w0`` (with ``wred``): the head weights' pad and pick (w_tiles) moved word-wide (w_tiles_w0); on the sq and cand
# paths the pick writes the row-major weights those paths untilized next.
# ``bq``: the index query after wq_b (heads, RoPE, FP4 QDQ and, on the sq and cand paths, q_rows) as one program (q_b).
# ``kl``: the ratio-2 compressor's wkv and wgate projections as one linear and one all-reduce (kl_weight, kl_split;
# batch_decode._compress).
# ``kp``: the ratio-2 compressor's decode pool (max, two sub, two exp, the products, sums and divide, and the carry's
# two copies) as one program (kp_pool), each step the SFPU call ttnn's fp32 op makes.
# ``lg``: the candidate source's superblock gather read by the block maxima's reader (segment_max ``gather``).
# ``ls``: the candidate source's best-blocks slice read in place by the gather and the id map, and the decode tile's
# pad rows written by the id map (indexer.select, batch_decode._index_body).
# ``lm`` (with ``sq20``): the candidate source's superblock maxima written by sq_scores' writer (``maxima``).
# ``kr``: the index keys' RoPE, QDQ and row-major conversion as q_b's one program (one head; batch_decode).
# ``sq20`` (with ``row``; the regrouped-sums class, as ``sq``): the candidate source's (L20) batched score by sq_scores,
# each user's own query alone, in place of score_rr's 32 rows a user (batch_decode._index_body).
# ``V41_IXF_CHECK=<n>``: the first n calls of each switched site (eager steps, before any capture) also run the code of
# record and compare the two outputs word for word on every chip (said in the log, ixf_check).
IXF_WORDS = {"w0", "bq", "sq20", "kl", "kp", "lg", "ls", "lm", "kr"}
assert IXL <= {"gather", "idmap", "cand", "row", "wred", "sq", "topk", "sq8"} | IXF_WORDS, IXL
assert "w0" not in IXL or "wred" in IXL, "V41_IXL=w0 needs wred (it moves wred's layouts)"
assert "topk" not in IXL or "sq" in IXL, "V41_IXL=topk needs sq (it splits sq's score)"
assert "sq8" not in IXL or "sq" in IXL, "V41_IXL=sq8 needs sq (it widens sq to bfp8 keys)"
IXL_CHECK = int(os.environ.get("V41_IXL_CHECK", "0") or 0)
_IXL_SEEN: set = set()  # said once a shape
IXF_CHECK = int(os.environ.get("V41_IXF_CHECK", "0") or 0)
_ixf_checked: dict = {}  # (lever, site) -> checks done


def ixf_checking(lever: str, site) -> bool:
    """Whether the next call of ``lever`` at ``site`` is checked (V41_IXF_CHECK)."""
    return _ixf_checked.get((lever, site), 0) < IXF_CHECK


def _raw(t):
    import torch

    a = ttnn.to_torch(t).contiguous().view(-1)
    if a.dtype.is_floating_point:
        a = a.view({2: torch.int16, 4: torch.int32}[a.element_size()])
    return a


def ixf_check(lever: str, site, new, ref):
    """V41_IXF_CHECK: ``new`` (the lever's output) against ``ref`` (the code of record's) word for word on every chip,
    said in the log as ``V41_IXF check <lever> <site> <n>: ... words differing per chip [...]``."""
    from loguru import logger

    n = _ixf_checked.get((lever, site), 0) + 1
    _ixf_checked[(lever, site)] = n
    words = []
    for da, db in zip(ttnn.get_device_tensors(new), ttnn.get_device_tensors(ref)):
        a, b = _raw(da), _raw(db)
        words.append(int((a != b).sum()) if a.shape == b.shape else -1)
    logger.info(
        f"V41_IXF check {lever} {site} {n}: {tuple(new.shape)} {new.dtype} {new.layout} against "
        f"{tuple(ref.shape)} {ref.dtype} {ref.layout}: words differing per chip {words}"
    )
    return words
_ixl_checked = [0]


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _cores(device, n: int):
    """The first ``n`` cores of the compute grid, row-major -> ([(x, y)], CoreRangeSet)."""
    grid = device.compute_with_storage_grid_size()
    n = min(n, grid.x * grid.y)
    last = ttnn.CoreCoord((n - 1) % grid.x, (n - 1) // grid.x)
    ranges = []
    if last.y > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, last.y - 1)))
    ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, last.y), last))
    return [(i % grid.x, i // grid.x) for i in range(n)], ttnn.CoreRangeSet(ranges)


def _split(total: int, parts: int) -> list[tuple[int, int]]:
    """``total`` items in ``parts`` contiguous (start, count) ranges, the first ``total % parts`` one longer."""
    base, extra = divmod(total, parts)
    out, start = [], 0
    for i in range(parts):
        count = base + (i < extra)
        out.append((start, count))
        start += count
    return out


def _cb(index: int, total: int, cores, dtype=ttnn.bfloat16, page: int = _TILE_BYTES) -> ttnn.CBDescriptor:
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
    return ttnn.CBDescriptor(total_size=total, core_ranges=cores, format_descriptors=[fmt])


def _check_row_major(t, dtype, what: str):
    memory = t.memory_config()
    assert t.layout == ttnn.ROW_MAJOR_LAYOUT and t.dtype == dtype, f"{what} must be row-major {dtype}"
    assert memory.buffer_type == ttnn.BufferType.DRAM and not memory.is_sharded(), f"{what} must be DRAM-interleaved"


def _pin_rows(pin, rows: int) -> int:
    """The pin contract of a writer kernel: 0 for the per-chip ``query_first`` page ([1, 1, 1, 8]: ``q_i = query_first
    + i``), else the entries of a per-row page ([1, 1, 1, P] with P >= rows: ``q_i = pin[i]``, the sentinel pins
    nothing; the decode tile's ``newest`` rows)."""
    _check_row_major(pin, ttnn.uint32, "pin")
    assert pin.shape[2] == 1, tuple(pin.shape)
    if pin.shape[3] == PIN_PAGE:
        return 0
    assert pin.shape[3] >= rows, (tuple(pin.shape), rows)
    return pin.shape[3]


def segment_max(
    x, seg: int, pin, pin_base: int, pin_mask: int, bound: bool = False, split: bool | None = None, gather=None
):
    """Row-major bf16 ``x`` [1, 1, R, W] (DRAM-interleaved, W a multiple of 32) -> row-major bf16
    [1, 1, R, round_up(W / seg, 32)]: output j of row i is ``max(x[i, seg * j : seg * (j + 1)])`` (-inf past W / seg),
    except the row's pinned output: +inf at ``e // seg`` with ``e = (pin_base + q_i) & pin_mask`` when ``e < W``,
    ``q_i`` the chunk query index of the chip's row i (``pin``: ``V41ChunkTables.query_first()``), or, with a per-row
    ``pin`` (``_pin_rows``), ``q_i = pin[i]`` (none when it is the sentinel). ``bound``: the outputs after the pinned
    one are -inf (the segments past the row's newest element: rows the query may not see; for an unmasked score,
    ``TT_V41_PREFILL_INDEX_BOUND``). ``seg`` 8 or 32. One fused op (kernels/segmax_*): per 4096-element chunk a
    tilize and a MAX row reduce (for 8, after adding four column masks). ``split`` (default ``SEGMAX_SPLIT``): with
    fewer rows than half the compute grid, each row's chunks are dealt in contiguous ranges over ``grid // rows``
    cores; every output is still its own chunk's, so the result is the same bit for bit and a row's outputs never
    depend on another row's.

    ``gather`` (``V41_IXL=lg``): ``(ids, gpin, gpin_base)``, and
    the input is ``gather_runs(x, ids, 32, gpin, gpin_base)`` (``gpin`` None: unbounded), made by the reader as it
    streams (kernels/ixf_segmax_gather_reader.cpp) instead of read from DRAM: the same words to the same compute and
    writer, bit-identical by construction."""
    assert seg in (8, 32)
    _check_row_major(x, ttnn.bfloat16, "segment_max input")
    rows, width = x.shape[2], x.shape[3]
    if gather is not None:
        g_ids, g_pin, g_pin_base = gather
        _check_row_major(g_ids, ttnn.uint32, "segment_max gather ids")
        assert g_ids.shape[2] == rows, (tuple(g_ids.shape), rows)
        g_k, g_nruns = int(g_ids.shape[3]), width // 32
        g_mode = 0 if g_pin is None else (2 if _pin_rows(g_pin, rows) != 0 else 1)
        assert g_mode != 2 or (g_pin_base == 0 and g_pin.shape[3] <= 32), (tuple(g_pin.shape), g_pin_base)
        width = g_k * 32  # the gathered row's
    assert width % 32 == 0, f"row width {width} is not a multiple of 32"
    pin_rows = _pin_rows(pin, rows)
    pin_slot = _round_up(max(32, pin_rows * 4), 64)
    out_width = _round_up(width // seg, 32)
    device = x.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, out_width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    block = SEGMAX_BLOCK
    per_tile = 4 if seg == 8 else 1
    results, out_per_chunk = block * per_tile, block * 32 * per_tile
    chunks = -(-width // (block * 1024))
    grid = device.compute_with_storage_grid_size()
    n_grid = grid.x * grid.y
    if (SEGMAX_SPLIT if split is None else split) and 2 * rows <= n_grid and chunks > 1:
        per_row = min(n_grid // rows, chunks)
        units = [(r, 1, c0, cc) for r in range(rows) for c0, cc in _split(chunks, per_row)]
        if (rows, width) not in _SEGMAX_SPLIT_SEEN:
            _SEGMAX_SPLIT_SEEN.add((rows, width))
            print(f"V41_SK_ATTN isplit segment_max {rows} x {width}: {per_row} cores a row")
    else:
        units = [(first, count, 0, chunks) for first, count in _split(rows, min(rows, n_grid))]
    coords, cores = _cores(device, len(units))
    reader_args, writer_args, compute_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), (first, count, c0, cc) in zip(coords, units):
        if gather is None:
            reader_args[cx][cy] = [x.buffer_address(), first, count, width * 2, c0, cc]
        else:
            reader_args[cx][cy] = [
                x.buffer_address(), first, count, g_ids.buffer_address(), c0, cc, g_nruns,
                0 if g_pin is None else g_pin.buffer_address(), g_pin_base,
            ]
        writer_args[cx][cy] = [
            out.buffer_address(),
            first,
            count,
            cc,
            pin.buffer_address(),
            pin_base,
            pin_mask,
            int(bound),
            c0,
        ]
        compute_args[cx][cy] = [count * cc]
    if gather is None:
        reader = ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/segmax_reader.cpp",
            core_ranges=cores,
            compile_time_args=[0, 1, 2, seg, block] + ttnn.TensorAccessorArgs(x).get_compile_time_args(),
            runtime_args=reader_args,
            config=ttnn.ReaderConfigDescriptor(),
        )
    else:
        reader = ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/ixf_segmax_gather_reader.cpp",
            core_ranges=cores,
            compile_time_args=[0, 1, 2, seg, block, 6, g_k, g_mode]
            + ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(g_ids).get_compile_time_args()
            + ttnn.TensorAccessorArgs(g_ids if g_pin is None else g_pin).get_compile_time_args(),
            runtime_args=reader_args,
            config=ttnn.ReaderConfigDescriptor(),
        )
    kernels = [
        reader,
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/segmax_writer.cpp",
            core_ranges=cores,
            compile_time_args=[16, 5, seg, block, out_width, width // seg, pin_rows]
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(pin).get_compile_time_args(),
            runtime_args=writer_args,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/segmax_compute.cpp",
            core_ranges=cores,
            compile_time_args=[seg, block],
            runtime_args=compute_args,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
            ),
        ),
    ]
    scratch = 64 + pin_slot + 2 * out_per_chunk * 2  # 64: the writer aligns the pin page
    cbs = [
        _cb(0, 2 * block * _TILE_BYTES, cores),
        _cb(1, _TILE_BYTES, cores),
        _cb(3, 2 * block * _TILE_BYTES, cores),
        _cb(16, 2 * results * _TILE_BYTES, cores),
        _cb(5, scratch, cores, page=scratch),
        _cb(2, 4 * _TILE_BYTES, cores),  # column masks (8 only; the compute kernel binds every CB)
        _cb(4, 4 * block * _TILE_BYTES, cores),
    ]
    if gather is not None:
        g_scratch = 64 + 128 + _round_up(block * 32 * 4, 64)  # the pin page | a chunk's ids
        cbs.append(_cb(6, g_scratch, cores, page=g_scratch))
        io = [x, g_ids] + ([] if g_pin is None else [g_pin]) + [pin, out]
        return ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return ttnn.generic_op([x, pin, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def gather_runs(x, ids, run: int, pin=None, pin_base: int = 0, cols: int | None = None):
    """Row-major bf16 ``x`` [1, 1, R, W] and uint32 ``ids`` [1, 1, R, K] (both DRAM-interleaved) -> row-major bf16
    [1, 1, R, K * run]: run r of row i is ``x[i, run * c : run * (c + 1)]`` for ``c = ids[i, r]``, -inf where
    ``c >= W / run`` (the sentinel included). ``run`` 8 or 32 (16- or 64-byte runs). With ``pin`` (the per-chip
    ``V41ChunkTables.query_first()`` page), the elements past the row's newest one, ``pin_base + pin[0] + i``, are
    -inf as well (the rows the query may not see; for an unmasked score, ``TT_V41_PREFILL_INDEX_BOUND``). One
    data-movement op (kernels/gather_runs.cpp) on both RISC-Vs of every core: each source row is read once,
    sequentially.

    ``cols`` (``V41_IXL=ls``; the grid gather only): the first
    ``cols`` ids of each row, as ``ttnn.slice(ids, ..., cols)`` would give them (the ids read in place)."""
    assert run in (8, 32)
    _check_row_major(x, ttnn.bfloat16, "gather_runs input")
    _check_row_major(ids, ttnn.uint32, "gather_runs ids")
    rows, width, k = x.shape[2], x.shape[3], ids.shape[3]
    if cols is not None:
        # the grid gather reads a RISC-V's ids as whole 16-byte lines of the row: past ``cols`` it reads ids of the
        # same row (never written out), so any ``cols`` <= K reads in place
        assert "gather" in IXL and rows <= 32 and cols <= k, (cols, k, rows)
    if "gather" in IXL and rows <= 32:
        out = gather_runs_grid(x, ids, run, pin, pin_base, cols=cols)
        if _ixl_checked[0] < IXL_CHECK:
            _ixl_checked[0] += 1
            ref_ids = ids if cols is None else ttnn.slice(ids, [0, 0, 0, 0], [1, 1, rows, cols])
            _ixl_check(out, _gather_runs_rows(x, ref_ids, run, pin, pin_base), (rows, width, k, run))
        return out
    return _gather_runs_rows(x, ids, run, pin, pin_base)


def _ixl_check(out, ref, what) -> None:
    """V41_IXL_CHECK: ``out`` against ``ref`` word for word on every chip (eager), said in the log."""
    import torch
    from loguru import logger

    differ, chips = 0, []
    for a, b in zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(ref)):
        ta = ttnn.to_torch(a).contiguous().view(-1).view(torch.int16)
        tb = ttnn.to_torch(b).contiguous().view(-1).view(torch.int16)
        n = int((ta != tb).sum())
        differ += n
        chips.append(n)
    ttnn.deallocate(ref)
    logger.info(
        f"V41_IXL gather check {_ixl_checked[0]} (rows, width, k, run) {what}: words differing from gather_runs "
        f"{differ} (per chip {chips})"
    )


def gather_runs_grid(x, ids, run: int, pin=None, pin_base: int = 0, cols: int | None = None):
    """``gather_runs``' output from many cores (``V41_IXL=gather``): a
    RISC-V owns a range of one row's runs, reads each named run straight from DRAM into its output slot and writes the
    range once (``kernels/gather_runs_grid.cpp``), with gather_runs' -inf and bound rules; every output word is
    gather_runs' (data movement only: bit-identical by construction). gather_runs gives a whole row to one RISC-V,
    ~400 us a row at the candidate source's K = 2048 superblock runs."""
    rows, width, k = x.shape[2], x.shape[3], ids.shape[3] if cols is None else cols
    assert ids.shape[2] == rows and width % 32 == 0
    per_row = pin is not None and _pin_rows(pin, rows) != 0
    assert not per_row or (pin_base == 0 and pin.shape[3] <= 32), (tuple(pin.shape), pin_base)
    mode = 0 if pin is None else (2 if per_row else 1)
    run_bytes = run * 2
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    risc_units = 2 * grid.x * grid.y
    # ranges of 16 runs' multiples (64-byte aligned ids and output), as many as the RISC-Vs allow
    chunk = 16
    while rows * -(-k // chunk) > risc_units:
        chunk += 16
    units = [(r, a, min(a + chunk, k)) for r in range(rows) for a in range(0, k, chunk)]
    coords, cores = _cores(device, -(-len(units) // 2))
    units += [(0, 0, 0)] * (2 * len(coords) - len(units))  # idle RISC-Vs
    if (rows, width, k, run) not in _IXL_SEEN:
        _IXL_SEEN.add((rows, width, k, run))
        print(f"V41_IXL gather {rows} x {k} runs of {run} from {rows} x {width}: {len(coords)} cores, {chunk} runs a RISC-V")
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, k * run]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    accessors = (
        ttnn.TensorAccessorArgs(x).get_compile_time_args()
        + ttnn.TensorAccessorArgs(ids).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        + ttnn.TensorAccessorArgs(ids if pin is None else pin).get_compile_time_args()  # unbounded: a placeholder
    )
    r64 = lambda b: _round_up(b, 64)  # noqa: E731
    scratch = 64 + 128 + r64(chunk * 4) + r64(chunk * run_bytes) + (chunk * 64 if run_bytes < 64 else 0)
    kernels = []
    for risc, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        args = ttnn.RuntimeArgs()
        for c, (cx, cy) in enumerate(coords):
            row, a, b = units[2 * c + risc]
            args[cx][cy] = [
                x.buffer_address(),
                ids.buffer_address(),
                out.buffer_address(),
                row,
                a,
                b,
                width // run,
                0 if pin is None else pin.buffer_address(),
                pin_base,
            ]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNEL_DIR}/gather_runs_grid.cpp",
                core_ranges=cores,
                compile_time_args=[risc, run_bytes, k, mode, chunk] + accessors,
                runtime_args=args,
                config=config,
            )
        )
    cbs = [_cb(risc, scratch, cores, page=scratch) for risc in (0, 1)]
    inputs = [x, ids, out] if pin is None else [x, ids, pin, out]  # the output last
    return ttnn.generic_op(inputs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def id_map(pos, table, shift: int, rows_out: int | None = None, fill: int = SENTINEL, length: int | None = None):
    """``V41_IXL=idmap``: uint32 row-major ``pos`` [1, 1, R, N] (a top-k's
    positions into rank-ordered runs of 2^shift) and ``table`` [1, 1, >= R, L] (each rank's id) -> uint32 row-major
    [1, 1, rows_out (default R), N]: row i < R is ``pos >> 31 ? SENTINEL : table[i, min(pos >> shift, L - 1)] <<
    shift | (pos & (2^shift - 1))`` (uint32), rows past R ``fill`` (kernels/ixl_idmap.cpp). The integers of
    indexer.py's chain (tilize, shift, minimum, untilize, gather, tilize, multiply, add, and, keep-sentinel,
    untilize): bit-identical by construction where that chain's uint32 arithmetic is exact (the probe checks it).
    ``length`` (``V41_IXL=ls``): the table's first ``length`` columns, as ``ttnn.slice`` would give them (L = length)."""
    _check_row_major(pos, ttnn.uint32, "id_map positions")
    _check_row_major(table, ttnn.uint32, "id_map table")
    rows, n = pos.shape[2], pos.shape[3]
    length = table.shape[3] if length is None else length
    assert length <= table.shape[3], (length, tuple(table.shape))
    rows_out = rows if rows_out is None else rows_out
    assert table.shape[2] >= rows and rows_out >= rows and rows_out <= 32, (tuple(pos.shape), tuple(table.shape))
    device = pos.device()
    grid = device.compute_with_storage_grid_size()
    chunk = 16
    while rows_out * -(-n // chunk) > 2 * grid.x * grid.y or chunk < n // 8:
        chunk += 16
    units = [(r, a, min(a + chunk, n)) for r in range(rows_out) for a in range(0, n, chunk)]
    coords, cores = _cores(device, -(-len(units) // 2))
    units += [(0, 0, 0)] * (2 * len(coords) - len(units))
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows_out, n]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    accessors = (
        ttnn.TensorAccessorArgs(pos).get_compile_time_args()
        + ttnn.TensorAccessorArgs(table).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    )
    scratch = 64 + _round_up(length * 4, 64) + 2 * _round_up(chunk * 4, 64)
    kernels = []
    for risc, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        args = ttnn.RuntimeArgs()
        for c, (cx, cy) in enumerate(coords):
            row, a, b = units[2 * c + risc]
            args[cx][cy] = [pos.buffer_address(), table.buffer_address(), out.buffer_address(), row, a, b, rows, fill]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNEL_DIR}/ixl_idmap.cpp",
                core_ranges=cores,
                compile_time_args=[risc, n, length, shift, chunk] + accessors,
                runtime_args=args,
                config=config,
            )
        )
    cbs = [_cb(risc, scratch, cores, page=scratch) for risc in (0, 1)]
    return ttnn.generic_op([pos, table, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def w_tiles(t, mode: int, parts: int = 4):
    """``V41_IXL=wred``: bf16 TILE, DRAM. ``mode`` 0: [1, 1, 32, 32] ->
    [1, 1, 32, 32 * parts], tile k holding columns 8k .. 8k + 7 at its columns 0 .. 7, zeros elsewhere (the reduce-
    scatter composite's split, pad and concat); ``mode`` 1: [1, 1, 32, 32 * parts] -> [1, 1, 32, 32], columns 8k ..
    8k + 7 from tile k's columns 0 .. 7 (its slice and all-gather). One core (kernels/ixl_wtiles.cpp)."""
    assert t.layout == ttnn.TILE_LAYOUT and t.dtype == ttnn.bfloat16 and not t.memory_config().is_sharded(), t
    width = 32 * parts if mode == 0 else 32
    assert tuple(t.shape)[2:] == (32, 32 if mode == 0 else 32 * parts), tuple(t.shape)
    device = t.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(device, 1)
    args = ttnn.RuntimeArgs()
    args[coords[0][0]][coords[0][1]] = [t.buffer_address(), out.buffer_address()]
    kernel = ttnn.KernelDescriptor(
        kernel_source=f"{_KERNEL_DIR}/ixl_wtiles.cpp",
        core_ranges=cores,
        compile_time_args=[0, mode, parts]
        + ttnn.TensorAccessorArgs(t).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        runtime_args=args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    scratch = 64 + 2 * parts * _TILE_BYTES
    return ttnn.generic_op(
        [t, out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[_cb(0, scratch, cores, page=scratch)])
    )


def w_tiles_w0(t, mode: int, parts: int = 4, own=None):
    """``V41_IXL=w0``: ``w_tiles`` word-wide
    (kernels/ixf_wtiles.cpp). ``mode`` 0 and 1 are ``w_tiles``' (the same words in the same places); ``mode`` 2 is
    mode 1 into a row-major [1, 1, 32, 32] bf16 DRAM tensor, which is ``ttnn.to_layout(w_tiles(t, 1), ROW_MAJOR)``.
    ``own`` (``V41_POOL_SPLIT=...,ownq``, mode 1 only): ``(local_users, tp)``: on mesh column c the picked tile's row
    j is row ``j * tp + c``'s, its rows past ``local_users`` zero (``own_query``'s weights)."""
    assert t.layout == ttnn.TILE_LAYOUT and t.dtype == ttnn.bfloat16 and not t.memory_config().is_sharded(), t
    assert mode in (0, 1, 2) and parts in (2, 4), (mode, parts)
    width = 32 * parts if mode == 0 else 32
    assert tuple(t.shape)[2:] == (32, 32 if mode == 0 else 32 * parts), tuple(t.shape)
    device = t.device()
    layout = ttnn.ROW_MAJOR_LAYOUT if mode == 2 else ttnn.TILE_LAYOUT
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, width]), ttnn.bfloat16, layout, device, ttnn.DRAM_MEMORY_CONFIG
    )
    assert own is None or mode == 1, "ownq: the tiled pick only"
    coords, cores = _cores(device, 1)
    scratch = 64 + 2 * parts * _TILE_BYTES

    def program(col):
        args = ttnn.RuntimeArgs()
        args[coords[0][0]][coords[0][1]] = [t.buffer_address(), out.buffer_address()] + ([col] if own else [])
        kernel = ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/ixf_wtiles.cpp",
            core_ranges=cores,
            compile_time_args=[0, mode, parts]
            + ttnn.TensorAccessorArgs(t).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            + (list(own) if own is not None else [0, 1]),
            runtime_args=args,
            config=ttnn.ReaderConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[_cb(0, scratch, cores, page=scratch)])

    if own is None:
        return ttnn.generic_op([t, out], program(0))
    mpd = ttnn.MeshProgramDescriptor()
    rows, cols = tuple(device.shape)
    for r in range(rows):
        for c in range(cols):
            coord = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = program(c)
    return ttnn.generic_op([t, out], mpd)


# V41_IXL=bq's compute config: rotary_embedding_llama's (HiFi4, approx, bf16 DST), which heads_rope.hpp reproduces
# bit for bit; the QDQ's SFPU math reads and writes only values exact in bf16 (qdq.py), so it runs under it unchanged.
# V41_IXF_BQ_FP32=1: fp32 DST instead (the probe's other arm).
BQ_FP32 = os.environ.get("V41_IXF_BQ_FP32", "0") == "1"


def q_b_ok(q, cos, sin, heads: int, rope_dim: int) -> bool:
    """Whether ``q_b`` takes these tensors (else the caller keeps the composite path)."""
    ok = q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT and not q.memory_config().is_sharded()
    ok = ok and len(q.shape) == 4 and q.shape[0] == 1 and q.shape[1] == 1 and q.shape[-1] % heads == 0
    for t in (cos, sin):
        ok = ok and t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()
        ok = ok and tuple(t.shape)[-2:] == (q.shape[-2], rope_dim)
    return bool(ok)


def _mesh_program(device, units, kernels, cbs, tensors, per_chip):
    """``head_layout._program`` with per-chip runtime arguments: ``per_chip(c)`` (``c`` the chip's mesh column) is
    appended to the writer's (the second kernel's) arguments of every core (V41_POOL_SPLIT=...,ownq)."""
    from models.demos.deepseek_v3_d_p.tt.v41 import head_layout as hl

    cores, spans = hl._cores(device, units)
    mpd = ttnn.MeshProgramDescriptor()
    rows, cols = tuple(device.shape)
    for r in range(rows):
        for c in range(cols):
            descriptors = []
            for i, (source, ct_args, rt_args, config) in enumerate(kernels):
                args = ttnn.RuntimeArgs()
                for cx, cy, start, count in spans:
                    args[cx][cy] = rt_args(start, count) + (per_chip(c) if i == 1 else [])
                descriptors.append(
                    ttnn.KernelDescriptor(
                        kernel_source=f"{hl._KERNEL_DIR}/{source}",
                        core_ranges=cores,
                        compile_time_args=ct_args,
                        runtime_args=args,
                        config=config,
                    )
                )
            coord = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=descriptors, semaphores=[], cbs=hl._cbs(cores, cbs)
            )
    return ttnn.generic_op(tensors, mpd)


def q_b(
    q, cos, sin, trans, heads: int, rope_dim: int, users: int | None = None, fp32: bool | None = None, own=None
):
    """``V41_IXL=bq``: the tiled bf16 ``wq_b`` projection ``q``
    [1, 1, S, heads * D] -> ``fp4_ue8m0_qdq(rope(nlp_create_qkv_heads(q)))`` as one program
    (kernels/ixf_qb_*.cpp): with ``users`` None the tiled [1, heads, S, D] query, else its rows 0 .. users - 1
    row-major [1, 1, users, heads * D] (``q_rows`` of it). RoPE on each head's last ``rope_dim`` channels with
    ``cos`` / ``sin`` [1, 1, S, rope_dim] tiled and ``trans`` the 32 x 32 rotation, as ``indexer._Rope`` (slices,
    ``rotary_embedding_llama``, concat). Bit-identical by construction if heads_rope.hpp and the QDQ block are; the
    probe checks it. ``own`` (``V41_POOL_SPLIT=...,ownq``): ``(local_users,
    tp)`` with ``users`` None: on the chip of mesh column c the tiled query's row j is row ``j * tp + c``'s and its rows
    past ``local_users`` zero (``pool_split.SplitOwners.own_query``'s rows), each tile's rows moved in place by the
    writer before its write."""
    from models.demos.deepseek_v3_d_p.tt.v41 import head_layout as hl

    assert q_b_ok(q, cos, sin, heads, rope_dim), (tuple(q.shape), tuple(cos.shape))
    assert own is None or (users is None and q.shape[-2] == 32), "ownq: the tiled 32-row decode query only"
    tokens, width = q.shape[-2], q.shape[-1]
    head_dim = width // heads
    nt, rt = hl._geometry(head_dim, rope_dim, tokens)
    assert nt + rt <= 4, "one QDQ block a side"
    device = q.device()
    rows = tokens // 32
    if users is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, heads, tokens, head_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
    else:
        assert 0 < users <= tokens, (users, tokens)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, users, width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
    rm = int(users is not None)
    units = rows * heads
    addrs = [q.buffer_address(), cos.buffer_address(), sin.buffer_address(), trans.buffer_address()]
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=BQ_FP32 if fp32 is None else fp32,
        math_approx_mode=True,
    )
    acc = hl._accessor
    kernels = [
        (
            "ixf_qb_reader.cpp",
            [nt, rt, heads] + acc(q) + acc(cos) + acc(sin) + acc(trans),
            lambda s, c: addrs + [s, c],
            ttnn.ReaderConfigDescriptor(),
        ),
        (
            "ixf_qb_writer.cpp",
            [nt, rt, heads, rows, users or tokens, rm] + acc(out) + (list(own) if own is not None else [0, 1]),
            lambda s, c: [out.buffer_address(), s, c],
            ttnn.WriterConfigDescriptor(),
        ),
        ("ixf_qb_compute.cpp", [nt, rt, heads, rm], lambda s, c: [s, c], compute),
    ]
    blk = max(nt, rt)
    cbs = {0: 2 * nt, 1: 2 * rt, 2: 2 * rt, 3: 2 * rt, 4: 1, 5: rt, 6: rt, 7: rt, 8: 2 * rt, 9: 1, 10: blk, 11: blk}
    cbs.update({12: blk, 13: 2 * nt, 14: 2 * rt})
    if rm:
        cbs.update({16: 2 * nt, 17: 2 * rt})
    if own is not None:
        return _mesh_program(device, units, kernels, cbs, [q, cos, sin, trans, out], lambda c: [c])
    return hl._program(device, units, kernels, cbs, [q, cos, sin, trans, out])


def kl_weight(wkv, wgate, tp: int):
    """``V41_IXL=kl``: the ratio-2 compressor's two row-parallel
    fp32 weights [1, 1, hidden / tp, D] side by side, interleaved by TP slice of the output ([kv_0 | s_0 | kv_1 | s_1
    | ...], D / tp columns each), so each output column keeps the reduce-scatter owner it has in its own projection.
    Made once a layer (eager, before any capture)."""
    d = wkv.shape[3]
    assert wgate.shape == wkv.shape and d % (32 * tp) == 0, (tuple(wkv.shape), tp)
    c = d // tp
    parts = []
    for i in range(tp):
        for w in (wkv, wgate):
            parts.append(ttnn.slice(w, [0, 0, 0, i * c], [1, 1, w.shape[2], (i + 1) * c]))
    out = ttnn.concat(parts, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for p in parts:
        ttnn.deallocate(p)
    return out


def kl_split(t, tp: int):
    """``V41_IXL=kl``: the all-reduced [1, 1, 32, 2 D] projection in ``kl_weight``'s column order -> (kv, score), each
    [1, 1, 32, D] in its own column order (kernels/ixf_kl_split.cpp, one core: kv on the reader RISC, score on the
    writer RISC). Tile pages copied whole."""
    assert t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded() and t.shape[2] == 32, t
    w2 = t.shape[3]
    assert w2 % (64 * tp) == 0, (w2, tp)
    d = w2 // 2
    b = d // (32 * tp)
    page = {ttnn.float32: 4096, ttnn.bfloat16: 2048}[t.dtype]
    device = t.device()
    outs = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, d]), t.dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(2)
    ]
    coords, cores = _cores(device, 1)
    kernels = []
    for side, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        args = ttnn.RuntimeArgs()
        args[coords[0][0]][coords[0][1]] = [t.buffer_address(), outs[side].buffer_address()]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNEL_DIR}/ixf_kl_split.cpp",
                core_ranges=cores,
                compile_time_args=[side, page, b, tp * b, side]
                + ttnn.TensorAccessorArgs(t).get_compile_time_args()
                + ttnn.TensorAccessorArgs(outs[side]).get_compile_time_args(),
                runtime_args=args,
                config=config,
            )
        )
    scratch = 64 + tp * b * page
    cbs = [_cb(side, scratch, cores, dtype=t.dtype, page=scratch) for side in (0, 1)]
    ttnn.generic_op([t, outs[0], outs[1]], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return outs[0], outs[1]


def kp_pool(k0, s0, kv, score):
    """``V41_IXL=kp``: the ratio-2 compressor's decode pool as one
    program (kernels/ixf_kp_*.cpp) -> pooled fp32 = ``divide(add(multiply(k0, e0), multiply(kv, e1)), add(e0, e1))``
    with ``m = maximum(s0, score)``, ``e0 = exp(s0 - m)``, ``e1 = exp(score - m)``, each the SFPU call of ttnn's fp32
    op; and the carry updated as ``ttnn.copy(kv, k0)``, ``ttnn.copy(score, s0)`` (in place). All fp32 TILE [1, 1, R,
    D], interleaved. A tile a core."""
    for t in (k0, s0, kv, score):
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), t
        assert tuple(t.shape) == tuple(kv.shape), (tuple(t.shape), tuple(kv.shape))
    device = kv.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(kv.shape)), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    tiles = kv.buffer_num_pages()
    coords, cores = _cores(device, tiles)
    spans = _split(tiles, len(coords))
    page = 32 * 32 * 4
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), (first, count) in zip(coords, spans):
        rd[cx][cy] = [s0.buffer_address(), score.buffer_address(), k0.buffer_address(), kv.buffer_address(), first, count]
        wr[cx][cy] = [
            out.buffer_address(), kv.buffer_address(), score.buffer_address(), k0.buffer_address(),
            s0.buffer_address(), first, count,
        ]
        cp[cx][cy] = [count]
    acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in range(4):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/ixf_kp_reader.cpp", core_ranges=cores,
            compile_time_args=acc(s0) + acc(score) + acc(k0) + acc(kv), runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/ixf_kp_writer.cpp", core_ranges=cores,
            compile_time_args=acc(out) + acc(kv) + acc(score) + acc(k0) + acc(s0), runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/ixf_kp_compute.cpp", core_ranges=cores, compile_time_args=[],
            runtime_args=cp, config=compute,
        ),
    ]
    cbs = [_cb(i, 2 * page, cores, dtype=ttnn.float32, page=page) for i in (0, 1, 2, 3, 16, 17)]
    return ttnn.generic_op(
        [k0, s0, kv, score, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    )


def sq_scores(
    q_rm, w_rm, k, newest, users: int, parts: int | None = None, split: tuple | None = None, maxima: bool = False
):
    """``V41_IXL=sq``: each user's bounded dense index score of its own
    query -> bf16 row-major [1, 1, users, T]: row u is ``score_rr(q, k, w, ..., cache_batch_idx=u, kv_len = newest[u]
    + 1)``'s row u in candscore_compute.cpp's arithmetic (per head relu(q . k) rounded to bf16, the heads summed by
    W @ S in fp32), the columns of key tiles past the bound not written (kernels/ixl_sq_*.cpp). ``q_rm`` [>= users,
    32 * 128] and ``w_rm`` [>= users, 32] bf16 row-major (``q_rows``, the untilized head weights), ``k`` the source's
    index keys bf16 TILE [users, 1, T, 128] or (``V41_IXL=sq8``) the bfp8 store's bfloat8_b
    tiles of that shape, read as 1,088-byte pages, ``newest`` the tile's pin page [1, 1, 1, <= 32]. Each user's key tiles
    are dealt round-robin over ``parts`` cores (default: the grid split evenly over the users). Not bit-identical to
    score_rr (another accumulation order): the regrouped-sums class.

    ``maxima`` (``V41_IXL=lm``): the key tiles dealt in blocks of
    32 (kernels/ixf_sqm_*.cpp; each tile's arithmetic unchanged) and -> (score, the superblock maxima ``segment_max(
    score, 32, newest, 0, 0xFFFFFFFF, bound=True)`` would make of it, [1, 1, users, round_up(T / 32, 32)] bf16
    row-major, written by the score's writer)."""
    assert not maxima or split is None
    _check_row_major(q_rm, ttnn.bfloat16, "sq query")
    _check_row_major(w_rm, ttnn.bfloat16, "sq weights")
    pin_rows = _pin_rows(newest, users)
    assert pin_rows and newest.shape[3] <= 32, tuple(newest.shape)
    assert k.layout == ttnn.TILE_LAYOUT and k.dtype in (ttnn.bfloat16, ttnn.bfloat8_b), (k.layout, k.dtype)
    assert k.shape[0] >= users and k.shape[3] == 128, tuple(k.shape)
    bfp8 = k.dtype == ttnn.bfloat8_b
    k_page = _BFP8_TILE_BYTES if bfp8 else _TILE_BYTES
    assert q_rm.shape[3] == 32 * 128 and w_rm.shape[3] == 32 and q_rm.shape[2] >= users and w_rm.shape[2] >= users
    t_len = int(k.shape[2])
    assert t_len % 32 == 0
    device = q_rm.device()
    grid = device.compute_with_storage_grid_size()
    parts = parts or (grid.x * grid.y) // users
    units = [(u, j) for u in range(users) for j in range(parts)]
    coords, cores = _cores(device, len(units))
    if split is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, users, t_len]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
    else:  # V41_IXL=topk: (sub-rows a user, key tiles a sub-row): the split layout, -inf past the bound
        sp, wpt = split
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, users * sp, wpt * 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
    tt_ = t_len // 32
    mx = None
    if maxima:
        mx = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, users, _round_up(tt_, 32)]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
    r_args, w_args, c_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), (u, j) in zip(coords, units):
        r_args[cx][cy] = [q_rm.buffer_address(), w_rm.buffer_address(), k.buffer_address(), newest.buffer_address(),
                          u, j, parts]
        w_args[cx][cy] = [out.buffer_address(), newest.buffer_address(), u, j, parts] + (
            [mx.buffer_address()] if maxima else []
        )
        c_args[cx][cy] = []
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/{'ixf_sqm_reader.cpp' if maxima else 'ixl_sq_reader.cpp'}",
            core_ranges=cores,
            compile_time_args=[0, 1, 6, 3, tt_, pin_rows, k_page]
            + ttnn.TensorAccessorArgs(q_rm).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w_rm).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k).get_compile_time_args()
            + ttnn.TensorAccessorArgs(newest).get_compile_time_args(),
            runtime_args=r_args,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/"
            + ("ixf_sqm_writer.cpp" if maxima else "ixl_sq_writer.cpp" if split is None else "ixl_sqt_writer.cpp"),
            core_ranges=cores,
            compile_time_args=[16, 8, tt_, pin_rows]
            + ([] if split is None else list(split))
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(newest).get_compile_time_args()
            + ([] if mx is None else ttnn.TensorAccessorArgs(mx).get_compile_time_args()),
            runtime_args=w_args,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/ixl_sq_compute.cpp",
            core_ranges=cores,
            compile_time_args=[int(bfp8)],
            runtime_args=c_args,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            ),
        ),
    ]
    writer_scratch = 64 + 128 + 8 * 64 + (128 if maxima else 0)
    cbs = [
        _cb(0, 4 * _TILE_BYTES, cores),  # the user's query rows
        _cb(1, 2 * _TILE_BYTES, cores),  # head-weight row page (row 0; rows 1-31 zero)
        _cb(3, 128, cores, dtype=ttnn.uint32, page=128),  # the count mailbox (and the reader's pin page)
        _cb(4, 4 * _TILE_BYTES, cores),  # Q tiles [heads, dims]
        _cb(5, _TILE_BYTES, cores),  # W tile
        _cb(6, 2 * 4 * k_page, cores, ttnn.bfloat8_b if bfp8 else ttnn.bfloat16, k_page),  # K tiles, double-buffered
        _cb(7, 2 * _TILE_BYTES, cores),  # S = relu(Q K^T)
        _cb(16, 2 * _TILE_BYTES, cores),  # O = W S (row 0)
        _cb(8, writer_scratch, cores, page=writer_scratch),
    ]
    if maxima:
        ttnn.generic_op([q_rm, w_rm, k, newest, mx, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out, mx
    return ttnn.generic_op(
        [q_rm, w_rm, k, newest, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    )


def _sqt_merge(mode: int, a, b, out, newest, rows: int, users: int, sp: int, k: int, wp: int):
    device = a.device()
    grid = device.compute_with_storage_grid_size()
    risc_units = 2 * grid.x * grid.y
    if mode == 0:
        units = [(r, 0, k) for r in range(rows)]
    else:
        chunk = 64
        while rows * -(-k // chunk) > risc_units:  # every unit a RISC-V (two a core): none may be left out
            chunk += 64
        units = [(r, c, min(c + chunk, k)) for r in range(rows) for c in range(0, k, chunk)]
    assert len(units) <= risc_units, (len(units), risc_units)
    coords, cores = _cores(device, -(-len(units) // 2))
    units += [(0, 0, 0)] * (2 * len(coords) - len(units))
    accessors = (
        ttnn.TensorAccessorArgs(a).get_compile_time_args()
        + ttnn.TensorAccessorArgs(b).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        + ttnn.TensorAccessorArgs(newest).get_compile_time_args()
    )
    scratch = 64 + (_round_up(wp * 2, 64) + k * 4 + k * 2 if mode == 0 else 128 + k * 4 + sp * k * 4 + k * 4)
    kernels = []
    for risc, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        args = ttnn.RuntimeArgs()
        for c, (cx, cy) in enumerate(coords):
            row, c0, c1 = units[2 * c + risc]
            args[cx][cy] = [a.buffer_address(), b.buffer_address(), out.buffer_address(), newest.buffer_address(),
                            row, c0, c1, users]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNEL_DIR}/ixl_sqt_merge.cpp",
                core_ranges=cores,
                compile_time_args=[risc, mode, sp, k, wp] + accessors,
                runtime_args=args,
                config=config,
            )
        )
    cbs = [_cb(risc, scratch, cores, page=scratch) for risc in (0, 1)]
    return ttnn.generic_op([a, b, newest, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def sq_topk(q_rm, w_rm, k, newest, users: int, k_top: int, rows_out: int, sub_rows: int = 30):
    """``V41_IXL=topk`` (with ``sq``): each user's bounded top-``k_top`` of
    its one-row score (``sq_scores``) in two stages over the grid, in place of itopk's ``topk_rows`` (a row a core,
    ~265 us at 64K): the score is written as ``sub_rows`` sub-rows a user with -inf past the bound
    (kernels/ixl_sqt_writer.cpp); each sub-row's unbounded top-``k_top`` (one top-k program, a sub-row a core); the
    picks' scores gathered into one row of ``sub_rows * k_top`` candidates a user (kernels/ixl_sqt_merge.cpp, mode 0);
    their top-``k_top``; and the picks mapped back to the user's key ids, past-the-bound picks the sentinel, the rows
    past the users the sentinel (mode 1) -> uint32 row-major [1, 1, rows_out, k_top]. The same set as the bounded
    top-k but for ties at its last place; another order (the second stage's): the reordered class."""
    tt_ = int(k.shape[2]) // 32
    wpt = -(-tt_ // sub_rows)
    wp = wpt * 32
    assert wp >= k_top, (wp, k_top)
    split = sq_scores(q_rm, w_rm, k, newest, users, split=(sub_rows, wpt))
    idx1 = ttnn.experimental.topk_large_indices(split, k=k_top)
    device = split.device()
    vals = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, users, sub_rows * k_top]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    _sqt_merge(0, split, idx1, vals, newest, users * sub_rows, users, sub_rows, k_top, wp)
    ttnn.deallocate(split)
    pos2 = ttnn.experimental.topk_large_indices(vals, k=k_top)
    ttnn.deallocate(vals)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows_out, k_top]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    _sqt_merge(1, pos2, idx1, out, newest, rows_out, users, sub_rows, k_top, wp)
    ttnn.deallocate(pos2)
    ttnn.deallocate(idx1)
    return out


def q_rows(q, users: int):
    """``V41_IXL=cand``: the indexer query's tiles bf16 [1, H, 32, D] ->
    bf16 row-major [1, 1, users, H * D], rows 0 .. users - 1 of ``to_layout(nlp_concat_heads(q), ROW_MAJOR)``
    (kernels/ixl_qrows.cpp: a head a RISC-V, each user's row taken out of the faces). Data movement only."""
    assert q.layout == ttnn.TILE_LAYOUT and q.dtype == ttnn.bfloat16 and not q.memory_config().is_sharded()
    heads, rows, d = q.shape[1], q.shape[2], q.shape[3]
    assert q.shape[0] == 1 and rows == 32 and d % 32 == 0 and 0 < users <= rows, tuple(q.shape)
    device = q.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, users, heads * d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    units = _split(heads, min(heads, 2 * 16))  # 16 cores, a head a RISC-V at 32 heads
    coords, cores = _cores(device, -(-len(units) // 2))
    units += [(0, 0)] * (2 * len(coords) - len(units))
    accessors = ttnn.TensorAccessorArgs(q).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    scratch = 64 + (d // 32) * _TILE_BYTES + users * d * 2
    kernels = []
    for risc, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        args = ttnn.RuntimeArgs()
        for c, (cx, cy) in enumerate(coords):
            first, count = units[2 * c + risc]
            args[cx][cy] = [q.buffer_address(), out.buffer_address(), first, first + count]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNEL_DIR}/ixl_qrows.cpp",
                core_ranges=cores,
                compile_time_args=[risc, users, d // 32] + accessors,
                runtime_args=args,
                config=config,
            )
        )
    cbs = [_cb(risc, scratch, cores, page=scratch) for risc in (0, 1)]
    return ttnn.generic_op([q, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def _gather_runs_rows(x, ids, run: int, pin=None, pin_base: int = 0):
    """``gather_runs`` as it was before ``V41_IXL``: a row a RISC-V (kernels/gather_runs.cpp)."""
    rows, width, k = x.shape[2], x.shape[3], ids.shape[3]
    assert ids.shape[2] == rows and width % 32 == 0
    # V41_SK_ATTN=...,imask: a per-row pin page (the decode tile's
    # newest rows, at most 32 entries, pin_base 0) bounds row i at pin[i] (bound mode 2)
    per_row = pin is not None and _pin_rows(pin, rows) != 0
    assert not per_row or (pin_base == 0 and pin.shape[3] <= 32), (tuple(pin.shape), pin_base)
    mode = 0 if pin is None else (2 if per_row else 1)
    run_bytes = run * 2
    assert -(-width * 2 // GATHER_SEGMENT_BYTES) <= GATHER_MAX_SEGMENTS, f"row width {width} is too wide"
    device = x.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, k * run]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(device, -(-rows // 2))
    units = _split(rows, 2 * len(coords))  # unit 2c on core c's reader RISC-V, 2c + 1 on its writer
    accessors = (
        ttnn.TensorAccessorArgs(x).get_compile_time_args()
        + ttnn.TensorAccessorArgs(ids).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        + ttnn.TensorAccessorArgs(ids if pin is None else pin).get_compile_time_args()  # unbounded: a placeholder
    )
    scratch = 64 + (128 if mode == 2 else 64) + GATHER_SEGMENT_BYTES + k * run_bytes + 2 * k * 4  # the pin page first
    kernels = []
    for risc, config in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())):
        args = ttnn.RuntimeArgs()
        for c, (cx, cy) in enumerate(coords):
            first, count = units[2 * c + risc]
            args[cx][cy] = [
                x.buffer_address(),
                ids.buffer_address(),
                out.buffer_address(),
                first,
                count,
                width // run,
                width * 2,
                0 if pin is None else pin.buffer_address(),
                pin_base,
            ]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=f"{_KERNEL_DIR}/gather_runs.cpp",
                core_ranges=cores,
                compile_time_args=[risc, run_bytes, k, GATHER_SEGMENT_BYTES, mode] + accessors,
                runtime_args=args,
                config=config,
            )
        )
    cbs = [_cb(risc, scratch, cores, page=scratch) for risc in (0, 1)]
    inputs = [x, ids, out] if pin is None else [x, ids, pin, out]  # the output last
    return ttnn.generic_op(inputs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


CANDSCORE_BLOCK = 8  # rows per candidate block (CANDIDATE_BLOCK_SIZE)


def _largest_divisor(n: int, options=(8, 4, 2, 1)) -> int:
    return next(b for b in options if n % b == 0)


def candidate_scores(q, w, k, ids, pin, start: int, rows_visible: int, block_base: int = 0, base_page=None):
    """A ratio-1 candidate index source's score over each query's candidate rows only.

    ``q`` [1, 1, R, 32 * 128] bf16 row-major (the query's 32 heads, head-major, after RoPE and QDQ), ``w`` [1, 1, R, 32]
    bf16 row-major (scaled head weights), ``k`` the index-K cache: [1, 1, T, 128] bf16 row-major (T a multiple of
    8) or already as block pages [1, 1, P, 8 * 128] (the decode pool's ``index_k_blocks``: ``block_base`` the page of
    the slot's block 0, no copy), ``ids`` [1, 1, R, K] uint32 row-major (candidate block ids, sentinel tail), all
    DRAM-interleaved; ``pin`` the per-chip ``V41ChunkTables.query_first()`` or a per-row page (``_pin_rows``:
    ``p_i = start + pin[i]``, every row visible to a sentinel entry); ``start`` the chunk start; ``rows_visible``
    the index-K rows any query of the chunk can see (a multiple of 8, at most the rows from the slot's block 0).
    -> bf16 row-major [1, 1, R, K * 8]: element 8 r + j of row i is ``sum_h w[i, h] * relu(q[i, h] . k[t])`` for
    ``t = 8 ids[i, r] + j``, -inf where ``ids[i, r]`` is the sentinel or ``t > p_i`` (the query's position,
    ``start + query_first + i``), i.e. ``gather_runs(score, ids, 8)`` of the full masked score. A row-major cache
    is first copied into blocks of 8 rows per page ([rows_visible / 8, 8 * 128]: a whole block is one 2 KB DRAM
    read; random 256-byte row reads are bound by the DRAM request rate, measured 20 ms vs ~5 ms of bandwidth for
    640 x 16,384 rows); then one op (kernels/candscore_*): per query its candidate blocks are gathered and tilized,
    ``relu(Q @ K^T)`` rounded to bf16 per head, and the heads summed by ``W @ S`` in fp32 (HiFi4). ``base_page``
    (uint32 row-major [1, 1, 1, P], P >= 32): the page of the slot's block 0 is read from its word 1 on device
    instead of ``block_base`` (the one-live-row capture, the live user is a per-step input, not
    a constant of the capture); ``ids``, ``pin`` and ``rows_visible`` stay the slot's own, as with ``block_base``.

    ``k`` may also be bfloat8_b block pages ``[1, P, 32, 32]`` TILE (the decode pool under
    ``TT_V41_POOL_INDEX_FORMAT=bfp8``, ``pool.to_bfp8_key_pages``: one 1,088-byte tile a block of 8 keys, key ``kk``'s
    dims ``32 j ..`` at tile row ``8 j + kk``). The reader then reads a block as one page and copies its 8-byte exponent
    and 128-byte mantissa runs into the bfp8 K tiles itself (bytes only), and compute takes them without a tilize: the
    same arithmetic on the same values as bf16 pages holding them."""
    bfp8_pages = k.dtype == ttnn.bfloat8_b
    if bfp8_pages:
        memory = k.memory_config()
        assert k.layout == ttnn.TILE_LAYOUT and tuple(k.shape)[2:] == (32, 32) and k.shape[0] == 1, tuple(k.shape)
        assert (
            memory.buffer_type == ttnn.BufferType.DRAM and not memory.is_sharded()
        ), "index-K must be DRAM-interleaved"
    for t, dtype, what in ((q, ttnn.bfloat16, "query"), (w, ttnn.bfloat16, "weights")) + (
        () if bfp8_pages else ((k, ttnn.bfloat16, "index-K"),)
    ):
        _check_row_major(t, dtype, f"candidate_scores {what}")
    _check_row_major(ids, ttnn.uint32, "candidate_scores ids")
    dyn = base_page is not None
    if dyn:
        _check_row_major(base_page, ttnn.uint32, "candidate_scores base page")
        assert base_page.shape[2] == 1 and base_page.shape[3] >= 32 and block_base == 0, (
            tuple(base_page.shape),
            block_base,
        )
    rows, nk = q.shape[2], ids.shape[3]
    pin_rows = _pin_rows(pin, rows)
    pin_slot = _round_up(max(32, pin_rows * 4), 64)
    assert q.shape[3] == 32 * 128 and (w.shape[2], w.shape[3]) == (rows, 32) and ids.shape[2] == rows
    assert rows_visible % CANDSCORE_BLOCK == 0, rows_visible
    tile_rows = nk * CANDSCORE_BLOCK // 32
    assert tile_rows * 32 == nk * CANDSCORE_BLOCK, f"{nk} candidate blocks do not fill whole tiles"
    batch = _largest_divisor(tile_rows)
    per_read = _largest_divisor(tile_rows, (8, 4, 2, 1))
    nblocks = rows_visible // CANDSCORE_BLOCK
    if bfp8_pages:  # bfp8 block pages (persistent): a page a block, no copy
        assert (nblocks if dyn else block_base + nblocks) <= k.shape[1], (block_base, nblocks, tuple(k.shape))
    elif k.shape[3] == CANDSCORE_BLOCK * 128:  # block pages already (persistent): no copy
        assert (nblocks if dyn else block_base + nblocks) <= k.shape[2], (block_base, nblocks, tuple(k.shape))
    else:
        assert k.shape[3] == 128 and block_base == 0 and rows_visible <= k.shape[2], (tuple(k.shape), rows_visible)
        if rows_visible < k.shape[2]:
            k = ttnn.slice(k, [0, 0, 0, 0], [1, 1, rows_visible, 128])
        k = ttnn.reshape(k, [1, 1, nblocks, CANDSCORE_BLOCK * 128])
    device = q.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, nk * CANDSCORE_BLOCK]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    coords, cores = _cores(device, rows)
    reader_args, writer_args, compute_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), (first, count) in zip(coords, _split(rows, len(coords))):
        reader_args[cx][cy] = [
            q.buffer_address(),
            w.buffer_address(),
            ids.buffer_address(),
            k.buffer_address(),
            first,
            count,
            nblocks,
            block_base,
            base_page.buffer_address() if dyn else 0,
        ]
        writer_args[cx][cy] = [
            ids.buffer_address(),
            out.buffer_address(),
            pin.buffer_address(),
            first,
            count,
            start,
            nblocks,
        ]
        compute_args[cx][cy] = [count]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/candscore_reader.cpp",
            core_ranges=cores,
            compile_time_args=[0, 1, 2, 3, nk, per_read, int(dyn), int(bfp8_pages), 6]
            + ttnn.TensorAccessorArgs(q).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w).get_compile_time_args()
            + ttnn.TensorAccessorArgs(ids).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k).get_compile_time_args()
            + ttnn.TensorAccessorArgs(base_page if dyn else ids).get_compile_time_args(),
            runtime_args=reader_args,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/candscore_writer.cpp",
            core_ranges=cores,
            compile_time_args=[16, 8, nk, pin_rows]
            + ttnn.TensorAccessorArgs(ids).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(pin).get_compile_time_args(),
            runtime_args=writer_args,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/candscore_compute.cpp",
            core_ranges=cores,
            compile_time_args=[nk, batch, int(bfp8_pages)],
            runtime_args=compute_args,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            ),
        ),
    ]
    writer_scratch = 64 + pin_slot + nk * 4 + 2 * nk * CANDSCORE_BLOCK * 2  # 64: the writer aligns the pin page
    cbs = [
        _cb(0, 2 * 4 * _TILE_BYTES, cores),  # query rows (two queries)
        _cb(1, 2 * _TILE_BYTES, cores),  # head-weight row pages (row 0; rows 1-31 zero)
        # gathered index-K rows; bfp8 pages: the reader's page staging (4 * per_read pages, never pushed)
        _cb(2, 4 * per_read * _BFP8_TILE_BYTES, cores, ttnn.bfloat8_b, _BFP8_TILE_BYTES)
        if bfp8_pages
        else _cb(2, 2 * 4 * per_read * _TILE_BYTES, cores),
        _cb(3, nk * 4, cores, dtype=ttnn.uint32, page=nk * 4),  # reader: the query's ids
        _cb(4, 4 * _TILE_BYTES, cores),  # Q tiles [heads, dims]
        _cb(5, _TILE_BYTES, cores),  # W tile
        # K tiles [rows, dims]; bfp8 pages: bfp8 tiles the reader assembles, double-buffered
        _cb(6, 2 * 4 * batch * _BFP8_TILE_BYTES, cores, ttnn.bfloat8_b, _BFP8_TILE_BYTES)
        if bfp8_pages
        else _cb(6, 4 * batch * _TILE_BYTES, cores),
        _cb(7, batch * _TILE_BYTES, cores),  # S = relu(Q K^T) [heads, rows]
        _cb(16, 2 * batch * _TILE_BYTES, cores),  # O = W S (row 0)
        _cb(8, writer_scratch, cores, page=writer_scratch),  # writer: pin | ids | two output rows
    ]
    inputs = [q, w, k, ids, pin] + ([base_page] if dyn else []) + [out]
    return ttnn.generic_op(inputs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def candidate_scores_users(q, w, k, ids, newest, users: int, nper: int, slot: int):
    """``V41_IXL=cand``: indexer.py ``select_users_in_blocks``' one
    ``candidate_scores`` call with its inputs addressed in place. ``q`` [1, 1, >= users, 32 * 128] and ``w`` [1, 1, >=
    users, 32] bf16 row-major (row u user u's), ``k`` the pool's block pages (bf16 [1, 1, P, 8 * 128] or bfp8 tiles),
    ``ids`` [1, 1, >= users, nper * K] uint32 row-major (row u the candidate blocks the source published for user u),
    ``newest`` the tile's pin page [1, 1, 1, P <= 32], ``slot`` the rows of a user's slot -> bf16 row-major [1, 1,
    users, nper * K * 8]: row u is the batched call's rows u * nper .. (u + 1) * nper - 1 laid end to end (its
    reshape), each of them program row r = u * nper + j scoring user u's query against part j of its ids moved by u *
    slot / 8, pinned at its newest row moved by u * slot (the sentinel kept), as the batched call's concats, tilize,
    adds and keep-sentinel built them (kernels/candscore_users_*.cpp; compute is candscore_compute.cpp): the same
    values reach the same arithmetic, bit-identical by construction."""
    bfp8_pages = k.dtype == ttnn.bfloat8_b
    if not bfp8_pages:
        _check_row_major(k, ttnn.bfloat16, "candidate_scores_users index-K")
        assert k.shape[3] == CANDSCORE_BLOCK * 128, tuple(k.shape)
    for t, dtype, what in ((q, ttnn.bfloat16, "query"), (w, ttnn.bfloat16, "weights")):
        _check_row_major(t, dtype, f"candidate_scores_users {what}")
    _check_row_major(ids, ttnn.uint32, "candidate_scores_users ids")
    pin_rows = _pin_rows(newest, users)
    assert pin_rows and newest.shape[3] <= 32, tuple(newest.shape)
    pin_slot = _round_up(max(32, pin_rows * 4), 64)
    nk = ids.shape[3] // nper
    rows = users * nper
    assert nk * nper == ids.shape[3] and ids.shape[2] >= users and q.shape[2] >= users and w.shape[2] >= users
    assert q.shape[3] == 32 * 128 and w.shape[3] == 32 and slot % CANDSCORE_BLOCK == 0
    tile_rows = nk * CANDSCORE_BLOCK // 32
    assert tile_rows * 32 == nk * CANDSCORE_BLOCK, f"{nk} candidate blocks do not fill whole tiles"
    batch = _largest_divisor(tile_rows)
    per_read = _largest_divisor(tile_rows, (8, 4, 2, 1))
    nblocks = users * slot // CANDSCORE_BLOCK
    device = q.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, users, nper * nk * CANDSCORE_BLOCK]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    coords, cores = _cores(device, rows)
    reader_args, writer_args, compute_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), (first, count) in zip(coords, _split(rows, len(coords))):
        reader_args[cx][cy] = [
            q.buffer_address(), w.buffer_address(), ids.buffer_address(), k.buffer_address(), first, count, nblocks,
            0, 0, nper, slot // CANDSCORE_BLOCK,
        ]
        writer_args[cx][cy] = [ids.buffer_address(), out.buffer_address(), newest.buffer_address(), first, count, 0,
                               nblocks, nper, slot]
        compute_args[cx][cy] = [count]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/candscore_users_reader.cpp",
            core_ranges=cores,
            compile_time_args=[0, 1, 2, 3, nk, per_read, 0, int(bfp8_pages), 6]
            + ttnn.TensorAccessorArgs(q).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w).get_compile_time_args()
            + ttnn.TensorAccessorArgs(ids).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k).get_compile_time_args()
            + ttnn.TensorAccessorArgs(ids).get_compile_time_args(),
            runtime_args=reader_args,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/candscore_users_writer.cpp",
            core_ranges=cores,
            compile_time_args=[16, 8, nk, pin_rows]
            + ttnn.TensorAccessorArgs(ids).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(newest).get_compile_time_args(),
            runtime_args=writer_args,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/candscore_compute.cpp",
            core_ranges=cores,
            compile_time_args=[nk, batch, int(bfp8_pages)],
            runtime_args=compute_args,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            ),
        ),
    ]
    writer_scratch = 64 + pin_slot + nk * 4 + 2 * nk * CANDSCORE_BLOCK * 2
    cbs = [
        _cb(0, 2 * 4 * _TILE_BYTES, cores),
        _cb(1, 2 * _TILE_BYTES, cores),
        _cb(2, 4 * per_read * _BFP8_TILE_BYTES, cores, ttnn.bfloat8_b, _BFP8_TILE_BYTES)
        if bfp8_pages
        else _cb(2, 2 * 4 * per_read * _TILE_BYTES, cores),
        _cb(3, nk * 4, cores, dtype=ttnn.uint32, page=nk * 4),
        _cb(4, 4 * _TILE_BYTES, cores),
        _cb(5, _TILE_BYTES, cores),
        _cb(6, 2 * 4 * batch * _BFP8_TILE_BYTES, cores, ttnn.bfloat8_b, _BFP8_TILE_BYTES)
        if bfp8_pages
        else _cb(6, 4 * batch * _TILE_BYTES, cores),
        _cb(7, batch * _TILE_BYTES, cores),
        _cb(16, 2 * batch * _TILE_BYTES, cores),
        _cb(8, writer_scratch, cores, page=writer_scratch),
    ]
    inputs = [q, w, k, ids, newest, out]
    return ttnn.generic_op(inputs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


RANGE_CHUNK = 8  # key tile rows (of 32 keys) per range_scores chunk: 64 KB of keys read, 512 B of score written
RANGE_ROWS = int(os.environ.get("V41_RANGE_ROWS", "32"))  # rows (cores) a range_scores launch splits the keys over
SPLIT_MIN_WIDTH = 512  # a split row must hold a top-k of INDEX_TOPK (topk_large_indices: n >= k)
# up to this width the score is one row: the one-core selection over it (~4.5 us per 1K columns for a top-k, as much
# again for the block maxima) costs less than the split selection's merge (~25 small ops, ~3 ms a 40-layer step at
# 16K)
SPLIT_ONE_ROW_MAX_WIDTH = 1 << 16


def split_geometry(width: int, rows: int | None = None) -> tuple[int, int, int, int]:
    """The split layout of a ``width``-wide score over ``rows`` rows -> (rows, chunks, chunks per row, row width):
    the key tile rows in chunks of RANGE_CHUNK, chunk ``c`` at row ``c % rows``, slot ``c // rows``; the rows are a
    power of two, at most RANGE_ROWS, and wide enough for a top-k of SPLIT_MIN_WIDTH. Element ``(r, j)`` of the
    layout is key ``((j // CW) * rows + r) * CW + j % CW`` with ``CW = RANGE_CHUNK * 32``; slots past the last
    chunk are -inf."""
    assert width % 32 == 0, width
    chunk_cols = RANGE_CHUNK * 32
    nchunks = -(-width // chunk_cols)
    if rows is None:
        rows = 1 if width <= SPLIT_ONE_ROW_MAX_WIDTH else RANGE_ROWS
    rows = min(rows, max(1, nchunks * chunk_cols // SPLIT_MIN_WIDTH))
    rows = 1 << (rows.bit_length() - 1)  # a power of two: the selection's id arithmetic is shifts and masks
    per_row = -(-nchunks // rows)
    return rows, nchunks, per_row, per_row * chunk_cols


def range_scores(
    q, w, k, pin, user: int, width: int, rows: int | None = None, dyn: bool = False, row: int | None = None
):
    """One user's query of the decode tile against the visible prefix of its own index keys, in the pool's tiled
    form (the single-query scorer of the densely scored sources).

    ``q`` [1, 1, R, 32 * 128] bf16 row-major and ``w`` [1, 1, R, 32] bf16 row-major (``TtV41Indexer.decode_query``;
    row ``row`` is read, default ``user``: a verify row of speculative decode is a tile row of its user's keys
    other than the user's own, with its own pin entry), ``k`` [U, 1, width, 128] bf16 TILE_LAYOUT DRAM-interleaved (the pool's ``index_k[src]``:
    user ``u``'s key tile row ``g`` is the tile pages ``(u * width / 32 + g) * 4 + d``), ``pin`` [1, 1, 1, P] uint32
    row-major with ``P > user`` (the step's ``newest`` page: entry ``user`` the user's newest visible row, the
    sentinel for none). -> bf16 row-major [1, 1, rows, row width] in the split layout of ``split_geometry(width,
    rows)``: key ``t``'s element is ``sum_h w[user, h] * relu(q[user, h] . k[user, t])`` (``candidate_scores``'s
    arithmetic) for ``t <= newest``, -inf past it (and everywhere for the sentinel). Chunk ``c`` of key tile rows is
    scored by core ``c % rows`` into slot ``c // rows`` of its row; the bound is read on device, so only the visible
    chunks are read and computed and the op is trace-safe. One op (kernels/rangescore_*). ``dyn``: the user and its
    newest row are words 0 and 2 of ``pin`` (a per-step host page; ``user`` is ignored): the one-live-row capture's
    selection of the live user alone, whichever slot it is.

    ``k`` may also be bfloat8_b tiles of the same shape (the decode pool's ``index_k`` under
    ``TT_V41_POOL_INDEX_FORMAT=bfp8``, ``pool.to_bfp8_key_tiles``): the reader then reads 1,088-byte tile pages into a
    bfp8 K buffer and compute reconfigures srcA for Q K^T, the same arithmetic on the same values as bf16 tiles
    holding them."""
    for t, what in ((q, "query"), (w, "weights")):
        _check_row_major(t, ttnn.bfloat16, f"range_scores {what}")
    _check_row_major(pin, ttnn.uint32, "range_scores pin")
    memory = k.memory_config()
    assert k.layout == ttnn.TILE_LAYOUT and k.dtype in (
        ttnn.bfloat16,
        ttnn.bfloat8_b,
    ), "range_scores index-K must be tiled bf16 or bfloat8_b"
    bfp8 = k.dtype == ttnn.bfloat8_b
    k_tile = _BFP8_TILE_BYTES if bfp8 else _TILE_BYTES
    assert memory.buffer_type == ttnn.BufferType.DRAM and not memory.is_sharded(), "index-K must be DRAM-interleaved"
    assert width % 32 == 0 and (k.shape[2], k.shape[3]) == (width, 128), (width, tuple(k.shape))
    row = user if row is None else row
    assert 0 <= user < k.shape[0] and q.shape[2] > row and w.shape[2] > row, (user, row, tuple(k.shape))
    assert q.shape[3] == 32 * 128 and w.shape[3] == 32, (tuple(q.shape), tuple(w.shape))
    assert pin.shape[2] == 1 and pin.shape[3] > row, (tuple(pin.shape), row)
    pin_rows = pin.shape[3]
    pin_slot = _round_up(pin_rows * 4, 64)
    tile_rows = width // 32
    chunk = RANGE_CHUNK
    nrows, _, per_row, row_width = split_geometry(width, rows)
    device = q.device()
    coords, core_set = _cores(device, nrows)
    assert len(coords) == nrows, (len(coords), nrows)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, nrows, row_width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    reader_args, writer_args, compute_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(coords):
        reader_args[cx][cy] = [
            q.buffer_address(),
            w.buffer_address(),
            k.buffer_address(),
            pin.buffer_address(),
            user,
            i,
            row,
        ]
        writer_args[cx][cy] = [out.buffer_address(), pin.buffer_address(), user, i, row]
        compute_args[cx][cy] = [i]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/rangescore_reader.cpp",
            core_ranges=core_set,
            compile_time_args=[0, 1, 2, 3, chunk, tile_rows, nrows, pin_rows, int(dyn), k_tile]
            + ttnn.TensorAccessorArgs(q).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w).get_compile_time_args()
            + ttnn.TensorAccessorArgs(k).get_compile_time_args()
            + ttnn.TensorAccessorArgs(pin).get_compile_time_args(),
            runtime_args=reader_args,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/rangescore_writer.cpp",
            core_ranges=core_set,
            compile_time_args=[16, 8, chunk, tile_rows, nrows, pin_rows, per_row, int(dyn)]
            + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            + ttnn.TensorAccessorArgs(pin).get_compile_time_args(),
            runtime_args=writer_args,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{_KERNEL_DIR}/rangescore_compute.cpp",
            core_ranges=core_set,
            compile_time_args=[chunk, tile_rows, nrows, int(bfp8)],
            runtime_args=compute_args,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            ),
        ),
    ]
    meta = 64 + pin_slot  # the reader aligns the pin page inside it; word 0 is the visible tile-row count
    writer_scratch = 64 + pin_slot + 2 * chunk * 64  # 64: the writer aligns the pin page; two chunk buffers
    cbs = [
        _cb(0, 4 * _TILE_BYTES, core_set),  # the query's row-major [32 heads, 128] block (4 tile-sized pages)
        _cb(1, 2 * _TILE_BYTES, core_set),  # head-weight row page (row 0; rows 1-31 zero)
        # K tiles [rows, dims] of two chunks (bf16, or the pool's bfloat8_b tiles)
        _cb(2, 2 * 4 * chunk * k_tile, core_set, ttnn.bfloat8_b, k_tile)
        if bfp8
        else _cb(2, 2 * 4 * chunk * k_tile, core_set),
        _cb(3, meta, core_set, dtype=ttnn.uint32, page=meta),  # reader -> compute: the visible tile rows
        _cb(4, 4 * _TILE_BYTES, core_set),  # Q tiles [heads, dims]
        _cb(5, _TILE_BYTES, core_set),  # W tile
        _cb(7, chunk * _TILE_BYTES, core_set),  # S = relu(Q K^T) [heads, rows]
        _cb(16, 2 * chunk * _TILE_BYTES, core_set),  # O = W S (row 0)
        _cb(8, writer_scratch, core_set, page=writer_scratch),  # writer: pin | two chunk buffers
    ]
    return ttnn.generic_op([q, w, k, pin, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
