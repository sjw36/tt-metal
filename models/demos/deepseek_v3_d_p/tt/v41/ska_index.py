# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode's dense index selection, one top-k program a layer (``V41_SK_ATTN=...,itopk``).

``batch_decode._index`` scores a dense index source (layers 2, 8, 14) once a user: all 32 tile rows of the query
against user u's keys, bounded to user u's visible prefix (``kv_len_tensor``), then ranks the whole 32-row score with
``topk_large_indices`` under the same bound and the exact order (``tail_order`` 2) and keeps row u. The top-k gives
each row its own core, so every call costs one row's chain (~267 us at 64K) and the user loop four of them a layer.

:func:`topk_rows` ranks row u of user u's score under user u's bound for every user in ONE program: core u runs
``topk_large_indices``' own reader (``kernels/ska_topk_rows_reader.cpp``: the input and bound addresses per core),
compute and writer kernels, with the library factory's compile-time arguments and circular buffers, on row u of
``scores[u]`` with ``lengths[u]``. A core of the per-user call does exactly this for its row, so row u is the per-user
call's row u bit for bit by construction; it also takes the per-user path's ``slice`` of row u."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import _cores

_READER = "models/demos/deepseek_v3_d_p/tt/v41/kernels/ska_topk_rows_reader.cpp"
_LIB = "ttnn/cpp/ttnn/operations/experimental/topk_large_indices/device/kernels/"
_TILE_HW = 1024


def _llk_k(k: int) -> int:
    return 512 if k <= 512 else 1024 if k <= 1024 else 2048


def _body_mode(k: int, width: int) -> int:
    """``compute_body_mode`` of the factory: 0 Classic, 1 FusedEndToEnd, 2 FusedSegmented."""
    llk = _llk_k(k)
    if llk >= 1024:
        return 2
    return 1 if -(-width // llk) <= 32 else 0


def topk_rows(scores: list, lengths: list, k: int, order: int):
    """``scores[u]``: ``[1, 1, R, W]`` bf16 row-major DRAM (user u's score, row u its own); ``lengths[u]``: the
    ``[1, 1, 1, 1]`` uint32 newest-column page of user u (the bound is it plus one) -> ``[1, 1, U, k]`` uint32
    row-major, row u ``topk_large_indices(scores[u], k, valid_length_tensor=lengths[u], valid_length_offset=1,
    tail_order=order)``'s row u."""
    users = len(scores)
    assert users == len(lengths) and users > 0, (users, len(lengths))
    s0 = scores[0]
    width = int(s0.shape[3])
    for s in scores:
        assert tuple(s.shape) == tuple(s0.shape) and s.dtype == ttnn.bfloat16 and s.layout == ttnn.ROW_MAJOR_LAYOUT
        assert s.memory_config().buffer_type == ttnn.BufferType.DRAM and not s.memory_config().is_sharded()
    assert users <= int(s0.shape[2]), (users, tuple(s0.shape))
    assert k % 32 == 0 and k == _llk_k(k) == 512, k  # the decode's k (INDEX_TOPK 512); other k need the scratch CB
    llk = _llk_k(k)
    tiles_per_sequence = -(-llk // _TILE_HW)
    body = _body_mode(k, width)
    tail = order if body == 0 else 0  # the fused bodies' order is total (the factory's rule)
    device = s0.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, users, k]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = _cores(device, users)
    assert len(coords) == users, (len(coords), users)

    tile_bytes = _TILE_HW * 2
    cb_in, cb_idx, cb_meta = 0, 1, 3
    reader_ct = (
        [cb_in, llk * 2, tile_bytes, tiles_per_sequence]
        + ttnn.TensorAccessorArgs(s0).get_compile_time_args()
        + [1, cb_meta, 1]
        + ttnn.TensorAccessorArgs(lengths[0]).get_compile_time_args()
        + ttnn.TensorAccessorArgs(s0).get_compile_time_args()  # the real-token end's placeholder (none here)
        + [tail]
    )
    compute_ct = [cb_in, cb_idx, llk, body, 1, cb_meta, tail]
    writer_ct = [cb_idx, 2, k * 4, llk // 16, k // 16, 16 * 4] + ttnn.TensorAccessorArgs(out).get_compile_time_args()

    r_args, c_args, w_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for u, (cx, cy) in enumerate(coords):
        r_args[cx][cy] = [u, 1, scores[u].buffer_address(), lengths[u].buffer_address()]
        c_args[cx][cy] = [1]
        w_args[cx][cy] = [u, 1]
    reader = ttnn.KernelDescriptor(
        kernel_source=_READER,
        core_ranges=cores,
        compile_time_args=reader_ct,
        runtime_args=r_args,
        common_runtime_args=[0, 0, width, width * 2, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    compute_cfg.dst_full_sync_en = True
    compute = ttnn.KernelDescriptor(
        kernel_source=_LIB + "compute.cpp",
        core_ranges=cores,
        compile_time_args=compute_ct,
        runtime_args=c_args,
        common_runtime_args=[width],
        config=compute_cfg,
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=_LIB + "writer.cpp",
        core_ranges=cores,
        compile_time_args=writer_ct,
        runtime_args=w_args,
        common_runtime_args=[out.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )
    in_fmt = ttnn.CBFormatDescriptor(buffer_index=cb_in, data_format=ttnn.bfloat16, page_size=tile_bytes)
    idx_fmt = ttnn.CBFormatDescriptor(buffer_index=cb_idx, data_format=ttnn.float32, page_size=llk * 4)
    if llk == 512:
        idx_fmt.face_geometry = ttnn.FaceGeometry(16, 2)
    meta_fmt = ttnn.CBFormatDescriptor(buffer_index=cb_meta, data_format=ttnn.uint32, page_size=64)
    cbs = [
        ttnn.CBDescriptor(total_size=2 * tiles_per_sequence * tile_bytes, core_ranges=cores, format_descriptors=[in_fmt]),
        ttnn.CBDescriptor(total_size=2 * llk * 4, core_ranges=cores, format_descriptors=[idx_fmt]),
        ttnn.CBDescriptor(total_size=64, core_ranges=cores, format_descriptors=[meta_fmt]),
    ]
    program = ttnn.ProgramDescriptor(kernels=[reader, compute, writer], semaphores=[], cbs=cbs)
    return ttnn.generic_op([*scores, *lengths, out], program)


_RR = "models/demos/deepseek_v3_d_p/tt/v41/kernels/ska_score_rr_"
_Q_RDR_COUNT = 14  # indexer_common::reader::Count


def score_rr(
    q, k, w, chunk_start_idx: int, cache_batch_idx: int, kv_len_tensor, kv_len_offset: int, k_chunk_size: int,
    out=None, row=None,
):
    """``ttnn.experimental.indexer_score_dsa(q, k, w, chunk_start_idx=..., seq_shard_axes=[], program_config=
    IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=..., head_group_size=0), cache_batch_idx=...,
    kv_len_tensor=..., kv_len_offset=...)`` as the decode calls it (``V41_SK_ATTN=...,iscore``),
    with the k units dealt round-robin over the cores (``kernels/ska_score_rr_*.cpp``, the library's kernels with that
    one change) instead of in contiguous bands: the bound then shortens every core's list. The program is the
    library factory's (``indexer_score_program_factory.cpp`` ``create_at``) for this case, argument for argument:
    q bf16 ``[1, H, 32, D]``, k bf16 or bfloat8_b ``[B, 1, T, D]``, w bf16 tiled, one group, all heads in one head
    block, ReLU, no pooling; HiFi2, bf16 accumulation (the op's defaults for a bf16 q). Every written score is the op's
    bit for bit; the columns past the bound are not written, as the op leaves them.

    ``row`` (``V41_IXL=row``): only row ``row`` of the 32 is written, to row
    ``row`` of ``out`` ([1, 1, U, T] bf16 row-major, allocated by the caller and shared by the users' calls;
    ``kernels/ska_score_rr_writer_row.cpp``): the same words where written, the other rows never."""
    row_sel = row  # the grid loop below reuses the name ``row``
    hi, sq, d = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    t = int(k.shape[2])
    assert q.dtype == ttnn.bfloat16 and w.dtype == ttnn.bfloat16, (q.dtype, w.dtype)
    assert k.dtype in (ttnn.bfloat16, ttnn.bfloat8_b), k.dtype  # the baseline's index keys are bf16
    assert int(k.shape[3]) == d and sq == 32 and t % 32 == 0 and d % 32 == 0 and k_chunk_size % 32 == 0
    sqt, tt_, dt, qc, kc, hb, g = sq // 32, t // 32, d // 32, 1, k_chunk_size // 32, hi, 1
    mesh = q.device()
    grid = mesh.compute_with_storage_grid_size()
    groups = sqt // qc
    bands = -(-tt_ // kc)

    def largest_divisor_leq(n, cap):
        return max(x for x in range(1, min(n, cap) + 1) if n % x == 0)

    group_rows = largest_divisor_leq(groups, grid.y)
    cols = min(bands, grid.x)
    blocks = max(1, min(grid.y // group_rows, bands // cols))
    rows = group_rows * blocks
    assert group_rows == 1 and groups == 1, (group_rows, groups)
    max_bands = -(-(-(-bands // blocks)) // cols)
    q_mcast = 1 if cols > 1 else 0
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, rows - 1))])
    phys = [[mesh.worker_core_from_logical_core(ttnn.CoreCoord(c, r)) for c in range(cols)] for r in range(rows)]
    axes = [int(p.x) for p in phys[0]] + [int(row[0].y) for row in phys]
    # semaphores: k multicast off (one group row), q multicast send / recv / valid (valid starts at 1)
    q_send, q_recv, q_valid = (0, 1, 2) if q_mcast else (0, 0, 0)
    sems = (
        [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=v) for i, v in ((0, 0), (1, 0), (2, 1))]
        if q_mcast
        else []
    )
    bf16_tile, bfp8_tile = 2048, 1088
    # CB indices in creation order: q, k, w, mask, qk, out_strip, acc_strip; then the two kv_len mailboxes
    cb_q, cb_k, cb_w, cb_mask, cb_qk, cb_out, cb_acc, cb_md, cb_mw = range(9)
    qk_batch_heads, qk_col_batch = hb, (kc if kc >= 2 else 1)

    def cb(idx, ntiles, fmt, tile):
        f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=tile)
        return ttnn.CBDescriptor(total_size=ntiles * tile, core_ranges=cores, format_descriptors=[f])

    cbs = [
        cb(cb_q, hb * qc * dt, ttnn.bfloat16, bf16_tile),
        cb(cb_k, 2 * kc * dt, k.dtype, bfp8_tile if k.dtype == ttnn.bfloat8_b else bf16_tile),
        cb(cb_w, hi * qc, ttnn.bfloat16, bf16_tile),
        cb(cb_mask, 2, ttnn.bfloat16, bf16_tile),
        cb(cb_qk, qk_col_batch * qk_batch_heads, ttnn.bfloat16, bf16_tile),
        cb(cb_out, 2 * kc, ttnn.bfloat16, bf16_tile),
        cb(cb_acc, max(2 * kc, qc * kc), ttnn.bfloat16, bf16_tile),
        cb(cb_md, 1, ttnn.uint32, 64),
        cb(cb_mw, 1, ttnn.uint32, 64),
    ]
    # CbArg slot order: q, k, w, mask, qk, acc_strip, out_strip, scaler (unused 0), pool scratch (unused 0)
    common = [hi, sqt, tt_, dt, qc, kc, hb, g, 0] + [cb_q, cb_k, cb_w, cb_mask, cb_qk, cb_acc, cb_out, 0, 0]
    ta = lambda x: list(ttnn.TensorAccessorArgs(x).get_compile_time_args())  # noqa: E731
    kv_meta_rt_base = _Q_RDR_COUNT + cols + rows
    reader_ct = (
        common
        + [0]
        + ta(q) + ta(k) + ta(w) + ta(k)
        + [0, q_mcast, 0, 0, 0, q_send, q_recv, q_valid]
        + [0, 0, 0, 0x3F803F80]  # fuse_single, fused_stream_k, synthesize_gate, the 1.0 gate pair (unused)
        + [0, 1, 1, 0, 0]  # block-cyclic off
        + [0, 0, 0, 0] + [0] + [1]
        + [1, kv_meta_rt_base, cb_md, cb_mw] + [0, 0, 0]
        + ta(kv_len_tensor)
        + [0, 0, 0, 0] + ta(q)
        + [0] + ta(q)
    )
    if row is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, g, sq, t]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, q.memory_config()
        )
    else:
        assert out is not None and tuple(out.shape)[3] == t and 0 <= row < int(out.shape[2]) and row < sq, (row, tuple(out.shape))
        assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.ROW_MAJOR_LAYOUT
    writer_ct = common + [0, t * 2, 0, 1, 1, 1] + ta(out) + [1, cb_mw]
    compute_ct = common + [8, qk_batch_heads, qk_col_batch, 1, 0, 0, 0, 0, 1, 1, 1, 1, cb_md]
    named = [
        ("schedule_blocks", blocks), ("schedule_group_rows", group_rows), ("schedule_groups", groups // group_rows),
        ("schedule_max_bands", max_bands), ("schedule_ring_size", 1), ("schedule_units", bands), ("schedule_cols", cols),
        ("schedule_rotate", 0),
    ]
    k_page_offset = cache_batch_idx * tt_ * dt
    mpd = ttnn.MeshProgramDescriptor()
    shape = tuple(mesh.shape)
    for r in range(shape[0]):
        for c in range(shape[1]):
            chunk_t = (chunk_start_idx + (r * shape[1] + c) * sq) // 32
            ident = ttnn.RuntimeArgs()
            for row in range(rows):
                for col in range(cols):
                    ident[col][row] = [row * cols + col]
            reader_common = [q.buffer_address(), k.buffer_address(), w.buffer_address(), 0, k_page_offset, tt_]
            reader_common += [0] * (_Q_RDR_COUNT - len(reader_common)) + axes
            reader_common += [kv_len_tensor.buffer_address(), kv_len_offset, chunk_t, 0, 0]
            compute_cfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, math_approx_mode=False
            )
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=_RR + "reader.cpp", core_ranges=cores, compile_time_args=reader_ct,
                    named_compile_time_args=named, runtime_args=ident, common_runtime_args=reader_common,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_RR + ("writer.cpp" if row_sel is None else "writer_row.cpp"), core_ranges=cores,
                    compile_time_args=writer_ct, named_compile_time_args=named, runtime_args=ident,
                    common_runtime_args=[out.buffer_address(), tt_, chunk_t, 0, 0] + ([] if row_sel is None else [row_sel, row_sel]),
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_RR + "compute.cpp", core_ranges=cores, compile_time_args=compute_ct,
                    named_compile_time_args=named, runtime_args=ident, common_runtime_args=[tt_, chunk_t, 0, 0],
                    config=compute_cfg,
                ),
            ]
            coord = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=kernels, semaphores=sems, cbs=cbs
            )
    return ttnn.generic_op([q, k, w, kv_len_tensor, out], mpd)
