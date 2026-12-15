# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 batched decode: one step for every user of the mesh (bringup harness; eager, or traced once).

``TtV41BatchDecoder`` runs ``TtV41Decoder``'s step on a tile whose rows are different users: row ``u`` of the chips
of mesh row ``r`` is slot ``r * users_per_rank + u`` of the :class:`V41DecodePool`, so the SP ranks decode different
users (TP splits hidden and heads as before) and the per-step host inputs are per rank: the slots' tokens, RoPE rows
at their positions, the indexer masks' visible counts, the ring slot and the compressed rows the step writes.

Per step and layer the graph is the single-token one with the position-dependent pieces made per row:

* the window row of every user goes to its layer ring at slot ``step % 128`` (``scatter_rows``; the window index
  rows are a constant per layer, the ring being the window);
* a ratio-2 source pools every row with the pool's carry buffers and writes the carry back unconditionally (the odd
  rows' pooled result is their group's row, the even rows' is junk the scatter skips: the step's write indices are
  the sentinel for rows that complete no group), a ratio-1 source writes every active row; both go straight to the
  user's row ``position // ratio`` (no scratch row, no copy after the step);
* an index source scores the query tile against each slot's index keys (``cache_batch_idx``), takes row ``u`` of
  slot ``u``'s selection, and the attention reads the pool with per-row offsets;
* the MoE sees ``users_per_rank`` real rows per chip (``padding_config``), so only they are dispatched.

Users join from a prefill state (``join``: the pool copies the state's caches into the slot) and leave by being
forgotten; a free slot's rows still run (its inputs are zeros, its writes go nowhere). The step's graph is the same
for every position, so a single capture replays every step (``trace=True``); with ``V41_DECODE_C1_MOE=1`` a second
capture serves the steps with exactly one live row (the MoEs on that row broadcast to every chip,
``tt/v41/moe_c1.py``). Limits as ``TtV41Decoder``: text only, positions from ``SLIDING_WINDOW - 1`` to below
``max_seq_len``, compressed rows within the candidate budget.
"""

import os
import time
from dataclasses import dataclass

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand
from models.demos.deepseek_v3_d_p.tt.v41 import attention as attention_module
from models.demos.deepseek_v3_d_p.tt.v41.attention import TOPK_ALIGN, TtV41Attention
from models.demos.deepseek_v3_d_p.tt.v41.cache import V41PrefillState, sdpa_scale
from models.demos.deepseek_v3_d_p.tt.v41.decode import MOE_ROWS, ROWS, TtV41Decoder
from models.demos.deepseek_v3_d_p.tt.v41.decode_norm import DECODE_NORM, DecodeRmsNorm
from models.demos.deepseek_v3_d_p.tt.v41.exact_sampler import GATHERED
from models.demos.deepseek_v3_d_p.tt.v41.exact_sampler import MODE as SAMPLER_MODE
from models.demos.deepseek_v3_d_p.tt.v41.exact_sampler import PACKED, ExactDraws
from models.demos.deepseek_v3_d_p.tt.v41.flash_sdpa import FlashSdpa
from models.demos.deepseek_v3_d_p.tt.v41.head_layout import o_heads, q_heads
from models.demos.deepseek_v3_d_p.tt.v41.index_rows import INDEX_ROWS, fused_index_rows
from models.demos.deepseek_v3_d_p.tt.v41.indexer import (
    CANDIDATE_BATCH,
    SUBSET_TOPK_MIN_WIDTH,
    CandidateBlocks,
    DecodePins,
    TtV41Indexer,
)
from models.demos.deepseek_v3_d_p.tt.v41 import indexer_kernels as _ik  # V41_IXL
from models.demos.deepseek_v3_d_p.tt.v41.indexer_kernels import range_scores
from models.demos.deepseek_v3_d_p.tt.v41.layout import TP_AXIS
from models.demos.deepseek_v3_d_p.tt.v41.moe import TtV41Moe
from models.demos.deepseek_v3_d_p.tt.v41.moe_c1 import _SENTINEL as C1_ONEHOT_SENTINEL
from models.demos.deepseek_v3_d_p.tt.v41.moe_c1 import C1Moe
from models.demos.deepseek_v3_d_p.tt.v41.pool import RING, V41DecodePool, pool_index_format, scatter_rows, to_bfp8_rows
from models.demos.deepseek_v3_d_p.tt.v41.pool_split import (  # V41_POOL_SPLIT
    OWNQ,
    OWNW as PS_OWNW,
    XROWS as PS_XROWS,
    NoMasks,
    ps_check,
    ps_checking,
    say_once,
    stage_rows,
)

_PS_OWNQ_SEEN: set = set()  # V41_POOL_SPLIT=...,ownq, said once a source
from models.demos.deepseek_v3_d_p.tt.v41.pool import copy_pages  # V41_POOL_SPLIT=kv's staging copy
from models.demos.deepseek_v3_d_p.tt.v41 import l1r  # V41_L1R_DEADW
from models.demos.deepseek_v3_d_p.tt.v41 import sk_post
from models.demos.deepseek_v3_d_p.tt.v41 import sk_check
from models.demos.deepseek_v3_d_p.tt.v41.sk_mhc import SK_MHC, take_prenormed, take_qdq
from models.demos.deepseek_v3_d_p.tt.v41.sk_attn import (
    KVW_RND,
    L1O,
    L1Q,
    SK_ATTN,
    interleaved_dram_or_l1,
    sac_check,
    sac_checking,
    sk_out_for,
    sk_qkv_for,
)
from models.demos.deepseek_v3_d_p.tt.v41.ska_index import score_rr, topk_rows
from models.demos.deepseek_v3_d_p.tt.v41.indexer import INDEX_ORDER as _SKA_INDEX_ORDER
from models.demos.deepseek_v3_d_p.tt.v41.qdq import fp4_e4m3_qdq, fp4_ue8m0_qdq, fp8_qdq
from models.demos.deepseek_v3_d_p.tt.v41.rope import RopeTables, cos_sin
from models.demos.deepseek_v3_d_p.tt.v41 import sk_inputs
from models.demos.deepseek_v3_d_p.tt.v41.transformer import TtV41Transformer
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController

NEG_INF = float("-inf")
JOIN_MIN_WIDTH = 8192  # the narrowest join index (tokens); doubles up to the pool's max_seq_len

# the c1 index path's one-hot matmuls: exact row picks (HiFi4, fp32 accumulation)
_C1_HIFI4 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False, math_approx_mode=False
)


def c1_place(topk, put_row):
    """The live user's selection ``topk`` [1, 1, 1, K] uint32 row-major into its row of the tile, the other rows the
    sentinel -> [1, 1, ROWS, K] uint32 row-major. ``put_row`` is the step's ``c1put`` page ([1, 1, 1, ROWS] uint32
    row-major: word u is 0 on the live rank's row u, the one-hot sentinel elsewhere; ``C1Moe.host_rows``). The row
    is repeated over the tile and masked by the live row's column in fp32 (ids below 2^24 and the 0 / 1 mask are
    exact there; a matmul is not: the FPU keeps ~10 bits of an fp32 input), 1 added first so the masked rows and
    the sentinel tail read -1 after it is taken back."""
    rows = topk.shape[2]
    col = ttnn.to_layout(ttnn.reshape(put_row, (1, 1, put_row.shape[3], 1)), ttnn.TILE_LAYOUT)  # [ROWS, 1]
    live = ttnn.typecast(ttnn.eq(col, 0), ttnn.float32)  # 1.0 at the live row
    tile = ttnn.to_layout(ttnn.concat([topk] * (put_row.shape[3] // rows), dim=2), ttnn.TILE_LAYOUT)
    ids = ttnn.typecast(ttnn.typecast(tile, ttnn.int32), ttnn.float32)
    placed = ttnn.subtract(ttnn.multiply(ttnn.add(ids, 1.0), live), 1.0)
    return ttnn.to_layout(ttnn.typecast(ttnn.typecast(placed, ttnn.int32), ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)


NEG_SIN = os.environ.get("V41_DECODE_NEG_SIN", "layer")
assert NEG_SIN in ("layer", "once"), NEG_SIN
# V41_DECODE_SOURCE_BATCH: ``users`` runs the
# candidate source's superblock selection once for the tile's users (``_index``), each user's row of its own score
# gathered into one score; ``user`` (the default) once a user, as before
_SOURCE_BATCH = os.environ.get("V41_DECODE_SOURCE_BATCH", "user")
assert _SOURCE_BATCH in ("user", "users"), _SOURCE_BATCH
SOURCE_BATCH = _SOURCE_BATCH == "users"


def select_source_users(
    indexer: TtV41Indexer,
    scores: list,
    mask,
    pins: DecodePins,
    k: int,
    seg_bound: bool,
    bounded: bool = False,
    live_only: bool = False,
    rows_out: int | None = None,
    sb_max=None,
):
    """V41_DECODE_SOURCE_BATCH=users: the candidate source's selection for users 0 .. len(scores) - 1 in one chain.
    ``scores[u]``: user u's score ``[1, 1, ROWS, W]`` bf16 row-major (all tile rows against user u's keys, row u its
    own; deallocated here); ``mask`` the step's additive ``[1, 1, ROWS, W]`` mask of the source's ratio; ``pins`` the
    tile's per-row pins. Row u of every score is gathered into row u of one ``[1, 1, ROWS, W]`` score (the rows past
    the users are the last user's score's own rows there, never read), masked and selected exactly as a per-user call
    masks and selects its score (``_index``: the same programs on the same shapes, each working row by row) -> (the
    top-k ``[1, 1, ROWS, k]``, row u user u's; the published ``CandidateBlocks``, row u user u's), each row the
    per-user call's row u bit for bit. (The rows past the users are not a ``ttnn.pad``: its row-major factory holds a
    whole row in L1 and refuses the 450,560 pool's 901,184-byte rows.)

    ``live_only`` (V41_SK_ATTN=...,irows; with ``bounded`` only): the
    score is the users' rows alone, ``[1, 1, users, W]``, and so are the top-k and the published ids; every program of
    the selection works row by row (segment_max, gather_runs and the top-k a row or two a core, the tile ops
    element-wise or per row), so a live row's result is the 32-row call's row bit for bit and cannot depend on the
    idle rows or on the batch size; the callers read row u only (``_index`` pads the top-k, ``pp4_decode`` slices
    row u of the ids, a one-row ids page is user 0's own)."""
    users = len(scores)
    width = scores[0].shape[3]
    assert not live_only or bounded, "irows: the unmasked (imask) selection only; the mask is 32 rows"
    if all(s is scores[0] for s in scores) and int(scores[0].shape[2]) == users and live_only:
        # V41_IXL=row: score_rr wrote row u of one [users, W] score for
        # every user, which is the score the slices and the concat below build
        score = scores[0]
    else:
        rows = [ttnn.slice(score, [0, 0, u, 0], [1, 1, u + 1, width]) for u, score in enumerate(scores)]
        if users < ROWS and not live_only:
            rows.append(ttnn.slice(scores[-1], [0, 0, users, 0], [1, 1, ROWS, width]))
        for score in scores:
            ttnn.deallocate(score)
        score = ttnn.concat(rows, dim=2) if len(rows) > 1 else rows[0]
        if len(rows) > 1:
            for r in rows:
                ttnn.deallocate(r)
    if bounded:
        # V41_SK_ATTN=...,imask: no additive mask; the selection's
        # kernels bound each row at its pin instead (segment_max's bound, gather_runs' per-row pins), the masked
        # score's -inf past each row's newest element written by them: every active row's selection bit for bit
        return indexer.select(
            score, pins, 0, k, None, bounded=True, seg_bound=seg_bound, rows_out=rows_out, sb_max=sb_max
        )
    assert sb_max is None, "lm: the bounded selection only"
    score = ttnn.to_layout(ttnn.add(ttnn.to_layout(score, ttnn.TILE_LAYOUT), mask), ttnn.ROW_MAJOR_LAYOUT)
    return indexer.select(score, pins, 0, k, None, seg_bound=seg_bound)


def _dram_rows(t) -> bool:
    """A uint32 row-major DRAM-interleaved tensor (what ``fused_index_rows`` reads)."""
    m = t.memory_config()
    return (
        t.layout == ttnn.ROW_MAJOR_LAYOUT
        and t.dtype == ttnn.uint32
        and m.buffer_type == ttnn.BufferType.DRAM
        and not m.is_sharded()
    )


_INDEX_ROWS_SEEN: set = set()
_SKA_ITOPK_SEEN: set = set()  # V41_SK_ATTN=...,itopk: said once a source
_SKA_ISCORE_SEEN: set = set()  # V41_SK_ATTN=...,iscore: said once a source
_SKA_IMASK_SEEN: set = set()  # V41_SK_ATTN=...,imask: said once a source
_SKA_IROWS_SEEN: set = set()  # V41_SK_ATTN=...,irows: said once a source
_SKA_KVW_SEEN: set = set()  # V41_SK_ATTN=...,kvw: said once a layer
_SAC_KVW16_SEEN: set = set()  # V41_SK_ATTN=...,kvw16: said once a layer
_SAC_XROWS_SEEN: set = set()  # V41_SK_ATTN=...,xrows: said once a layer
_L1R_DEADW_SEEN: set = set()  # V41_L1R_DEADW: said once a layer
_IXL_CAND_SEEN: set = set()  # V41_IXL=cand: said once a source
_IXL_SQ_SEEN: set = set()  # V41_IXL=sq: said once a source
_IXF_BQ_SEEN: set = set()  # V41_IXL=bq said once a source
_IXF_SQ20_SEEN: set = set()  # V41_IXL=sq20 said once a source
_IXF_KL_W: dict = {}  # V41_IXL=kl: a layer's interleaved wkv | wgate
_IXF_KR_SEEN: set = set()  # V41_IXL=kr said once a layer
_ixl_index_checked = [0]  # V41_IXL_CHECK: _index calls checked


def _ska_rr_ok(q, k, bounded_score: dict) -> bool:
    """Whether ``_ska_score`` takes ``score_rr`` (``iscore`` with a bound on bf16 / bfp8 keys)."""
    return "iscore" in SK_ATTN and bool(bounded_score) and q.dtype == ttnn.bfloat16 and k.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)


def _ska_score(q, k, w, cap: int, u: int, config, bounded_score: dict, source: int, out=None, row=None):
    """``indexer_score_dsa`` as ``_index`` calls it; with ``V41_SK_ATTN=...,iscore`` and a bound
    the same program with its k units dealt round-robin over the cores
    (``ska_index.score_rr``), every written score bit-identical."""
    if "iscore" in SK_ATTN and bounded_score and q.dtype == ttnn.bfloat16 and k.dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
        if source not in _SKA_ISCORE_SEEN:
            _SKA_ISCORE_SEEN.add(source)
            print(f"V41_SK_ATTN iscore source {source}: the bounded score dealt round-robin")
        kc = min(256, cap + 32)
        return score_rr(
            q, k, w, cap, u, bounded_score["kv_len_tensor"], bounded_score["kv_len_offset"], kc, out=out, row=row
        )
    assert row is None, "V41_IXL=row needs score_rr"
    return ttnn.experimental.indexer_score_dsa(
        q, k, w, chunk_start_idx=cap, seq_shard_axes=[], program_config=config, cache_batch_idx=u, **bounded_score
    )


def _fusable(layer: int, window, compressed) -> bool:
    """``V41_DECODE_INDEX_ROWS=fused`` on this layer's tensors: whether the fused program takes them, said once a
    layer (a layer whose tensors are not uint32 row-major DRAM keeps the composite path)."""
    ok = _dram_rows(window) and _dram_rows(compressed)
    if layer not in _INDEX_ROWS_SEEN:
        _INDEX_ROWS_SEEN.add(layer)
        print(
            f"V41_DECODE_INDEX_ROWS=fused layer {layer}: {'fused' if ok else 'composite (tensors not uint32 row-major DRAM)'}"
        )
    return ok



def _sk_n(n, h):
    """``n(h)``, unless ``h`` is already the normed output of SkSplit's program (``V41_SK_MHC=split,norm``)."""
    return h if take_prenormed(h) else n(h)


def _o_proj(attn, out):
    """``attn._o_proj(out)``; with ``V41_SK_ATTN=...,o`` on the decode tile, one program a chip
    (``tt/v41/sk_attn.py`` SkOut)."""
    mc = out.memory_config()
    # l1o: o_heads' o may be L1-interleaved
    if "o" in SK_ATTN and int(out.shape[-2]) == 32 and interleaved_dram_or_l1(out):
        offered = sk_post.claim()  # the attention site's hc_post as SkOut's epilogue
        if offered is not None:
            y, streams = sk_out_for(attn)(out, post=offered)
            sk_post.deliver(streams)
            sk_post.maybe_check("o", y, offered, streams)
            return y
        return sk_check.run(attn, "o", sk_out_for(attn), [out])
    return attn._o_proj(out)


@dataclass
class _User:
    position: int  # the position the next token goes to
    engram_history: torch.Tensor | None = None


class _LazyMasks:
    """``V41_DECODE_STAGE_MASKS=read``: a step's per-ratio masks built the first time an index source reads one
    (``build(ratio)``, ``DecodeStep._mask``), so a ratio no dense source of the stage reads costs nothing; the
    same tensors as the eager dict, in the order of first use."""

    def __init__(self, build, ratios):
        self.build, self.ratios, self.made = build, tuple(ratios), {}

    def __getitem__(self, ratio: int):
        assert ratio in self.ratios, (ratio, self.ratios)
        if ratio not in self.made:
            self.made[ratio] = self.build(ratio)
        return self.made[ratio]


class StepPacker:
    """The step's small per-rank inputs packed into few host tensors (``V41_DECODE_HOST_INPUTS=packed``,
    the remedy): every ``from_torch`` with a mesh mapper and every ``copy_host_to_device_tensor`` cost
    0.2 to 0.4 ms for 32 chips whatever the size, and the step had 19 of each (11 + 6 ms a step at two rows).
    ``pack`` builds one uint32 row-major tensor of the integer rows (``[sp, 1, R, ROWS]``: token, ring, the
    per-ratio newest and comp pages, the sampler's k), one bf16 row-major tensor of the sampler's p and
    temperature, one bf16 tiled tensor of the six RoPE rows side by side (``[sp, 1, ROWS, 6 * rope_dim]``) and,
    when the step masks, one fp32 tiled tensor of the per-ratio visible counts as columns; ``unpack`` slices the
    device buffers back into the tensors the graph reads, keyed as before (a dozen tiny ops inside the capture).
    The row and column orders are fixed at the first ``pack``."""

    INTS = "ints"
    FLOATS = "floats"
    ROPE = "rope"
    VISIBLE = "visible"
    ONE = "one"

    def __init__(self, pool, sp: int, mode: str = "packed"):
        """``mode`` ``packed``: the three host tensors above (four when the step masks); ``one``
        (``V41_DECODE_HOST_INPUTS=one``): the integer rows, the sampler's rows and the RoPE
        rows in one uint32 row-major tensor of one row per rank (``[sp, 1, 1, (ints + floats) * ROWS + ROWS * 6 *
        rope_dim]``, one page; a bf16 value travels as its fp32 bit pattern, ``bits << 16``) built from per-chip
        host shards (``ttnn.from_host_shards``) and uploaded once: a ``from_torch`` with a mesh mapper costs 0.4 to
        0.5 ms a call for 32 chips whatever the size, and a ``copy_host_to_device_tensor`` pays per page (the
        14-row integer tensor 1.66 ms against 0.2 for the one-row ones). ``unpack`` then
        bitcasts the bf16 rows (``ttnn.bitcast`` to fp32, ``typecast`` to bf16: exact, the low half is zero) and
        reshapes and tilizes the RoPE block on device, a dozen tiny ops inside the capture as before plus ten. The
        visible counts (the masks' input, not served) stay a tensor of their own."""
        assert mode in ("packed", "one"), mode
        self.pool, self.sp, self.mode = pool, sp, mode
        self.int_rows: list[str] = []
        self.float_rows: list[str] = []
        self.rope_cols: list[str] = []
        self.visible_cols: list[str] = []
        self.wide_cols: list[str] = []
        self.wide_widths: list[int] = []
        self.rope_width = 0
        self.one_host: torch.Tensor | None = None  # the "one" mode's host rows, reused every step

    @staticmethod
    def _order(have: list[str], keys) -> list[str]:
        keys = list(keys)
        if not have:
            have.extend(keys)
        assert have == keys, (have, keys)
        return have

    def pack(self, ints: dict, floats: dict, rope: dict, visible: dict, wide: dict | None = None) -> dict:
        """``ints`` name -> int32 ``[sp, ROWS]``; ``floats`` name -> fp32 ``[sp, ROWS]``; ``rope`` name -> (cos, sin)
        bf16 ``[sp * ROWS, rope_dim]``; ``visible`` name -> fp32 ``[sp, ROWS]``; ``wide`` name -> fp32
        ``[sp * ROWS, w]`` (``w`` a multiple of 32; tiled columns after the visible ones in the same tensor) -> the
        host tensors (per rank)."""
        sp, pool = self.sp, self.pool
        out = {}
        if wide:
            cols = self._order(self.wide_cols, wide)
            self.wide_widths = [wide[k].shape[1] for k in cols]
            assert all(w % 32 == 0 for w in self.wide_widths), self.wide_widths
            extra = torch.cat([wide[k].float().view(sp, 1, ROWS, -1) for k in cols], dim=3)
        else:
            extra = None
        if self.mode == "one":
            out[self.ONE] = self._pack_one(ints, floats, rope)
            if visible or extra is not None:
                cols = self._order(self.visible_cols, visible)
                packed = torch.zeros(sp, 1, ROWS, 32, dtype=torch.float32)
                for j, k in enumerate(cols):
                    packed[:, 0, :, j] = visible[k].float()
                if extra is not None:
                    packed = torch.cat([packed, extra], dim=3)
                out[self.VISIBLE] = pool.per_rank(packed.contiguous(), ttnn.float32, ttnn.TILE_LAYOUT, device=False)
            return out
        rows = self._order(self.int_rows, ints)
        packed = torch.stack([ints[k].to(torch.int32) for k in rows], dim=1).view(sp, 1, len(rows), ROWS)
        out[self.INTS] = pool.per_rank(packed.contiguous(), ttnn.uint32, device=False)
        if floats:
            rows = self._order(self.float_rows, floats)
            packed = torch.stack([floats[k].float() for k in rows], dim=1).view(sp, 1, len(rows), ROWS)
            out[self.FLOATS] = pool.per_rank(packed.contiguous(), ttnn.bfloat16, device=False)
        cols = self._order(self.rope_cols, rope)
        packed = torch.cat([t for k in cols for t in rope[k]], dim=1).view(sp, 1, ROWS, -1)
        out[self.ROPE] = pool.per_rank(packed.contiguous(), ttnn.bfloat16, ttnn.TILE_LAYOUT, device=False)
        if visible or extra is not None:
            cols = self._order(self.visible_cols, visible)
            packed = torch.zeros(sp, 1, ROWS, 32, dtype=torch.float32)
            for j, k in enumerate(cols):
                packed[:, 0, :, j] = visible[k].float()
            if extra is not None:
                packed = torch.cat([packed, extra], dim=3)
            out[self.VISIBLE] = pool.per_rank(packed.contiguous(), ttnn.float32, ttnn.TILE_LAYOUT, device=False)
        return out

    @staticmethod
    def _bf16_bits(t: torch.Tensor) -> torch.Tensor:
        """bf16 values -> their fp32 bit patterns as int32 (the bf16 bits in the high half)."""
        return t.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32) << 16

    def _pack_one(self, ints: dict, floats: dict, rope: dict) -> ttnn.Tensor:
        """The "one" mode's host tensor, one row (one page) per rank: int row i at columns ``[i * ROWS, (i + 1) *
        ROWS)``, then the float rows (bf16 bits << 16), then the RoPE block (``[ROWS, 2 * len(rope) * rope_dim]``
        bf16 flattened row-major, bits << 16)."""
        sp, tp = self.sp, self.pool.tp
        rows_i = self._order(self.int_rows, ints)
        rows_f = self._order(self.float_rows, floats)
        cols = self._order(self.rope_cols, rope)
        cat = torch.cat([t for k in cols for t in rope[k]], dim=1)  # [sp * ROWS, 2 * len(cols) * rope_dim] bf16
        width = cat.shape[1]
        if self.rope_width == 0:
            self.rope_width = width
        assert width == self.rope_width, (width, self.rope_width)
        ni, nf = len(rows_i), len(rows_f)
        base = (ni + nf) * ROWS
        if self.one_host is None:
            self.one_host = torch.zeros(sp, 1, 1, base + ROWS * width, dtype=torch.int32)
        host = self.one_host
        assert host.shape[3] == base + ROWS * width, (host.shape, ni, nf, width)
        host[:, 0, 0, : ni * ROWS] = torch.stack([ints[k].to(torch.int32) for k in rows_i], dim=1).view(sp, -1)
        for j, k in enumerate(rows_f):
            host[:, 0, 0, (ni + j) * ROWS : (ni + j + 1) * ROWS] = self._bf16_bits(floats[k]).view(sp, ROWS)
        host[:, 0, 0, base:] = self._bf16_bits(cat).view(sp, ROWS * width)
        parts = []
        for r in range(sp):
            shard = ttnn.Tensor(host[r : r + 1], ttnn.uint32)  # [1, 1, 1, L]: this rank's, on every TP chip
            parts.extend([shard] * tp)
        return ttnn.from_host_shards(parts, ttnn.MeshShape(sp, tp))

    def _unpack_one(self, buffers: dict) -> dict:
        """The "one" mode's device buffer -> the graph's tensors (as ``unpack`` keys them): the int rows sliced,
        the float rows sliced, bitcast to fp32 and typecast to bf16 (exact: the low half is zero), the RoPE block
        sliced, reshaped, bitcast, typecast and tilized, then its pairs sliced."""
        out = {}
        one = buffers[self.ONE]
        ni, nf, width = len(self.int_rows), len(self.float_rows), self.rope_width
        for i, k in enumerate(self.int_rows):
            t = ttnn.slice(one, [0, 0, 0, i * ROWS], [1, 1, 1, (i + 1) * ROWS])
            out[k] = ttnn.reshape(t, (ROWS,)) if k == "k" else t
        for j, k in enumerate(self.float_rows):
            t = ttnn.slice(one, [0, 0, 0, (ni + j) * ROWS], [1, 1, 1, (ni + j + 1) * ROWS])
            out[k] = ttnn.reshape(ttnn.typecast(ttnn.bitcast(t, ttnn.float32), ttnn.bfloat16), (ROWS,))
        base = (ni + nf) * ROWS
        rope = ttnn.reshape(ttnn.slice(one, [0, 0, 0, base], [1, 1, 1, base + ROWS * width]), (1, 1, ROWS, width))
        rope = ttnn.tilize(ttnn.typecast(ttnn.bitcast(rope, ttnn.float32), ttnn.bfloat16))
        pair = width // (2 * len(self.rope_cols))
        for i, k in enumerate(self.rope_cols):
            out[k] = tuple(
                ttnn.slice(rope, [0, 0, 0, (2 * i + j) * pair], [1, 1, ROWS, (2 * i + j + 1) * pair]) for j in range(2)
            )
        self._unpack_visible(buffers, out)
        return out

    def _unpack_visible(self, buffers: dict, out: dict) -> None:
        if self.visible_cols or self.wide_cols:
            visible = buffers[self.VISIBLE]
            for j, k in enumerate(self.visible_cols):
                out[k] = ttnn.slice(visible, [0, 0, 0, j], [1, 1, ROWS, j + 1])
            start = 32
            for k, w in zip(self.wide_cols, self.wide_widths):
                out[k] = ttnn.slice(visible, [0, 0, 0, start], [1, 1, ROWS, start + w])
                start += w

    def unpack(self, buffers: dict) -> dict:
        """The device buffers of ``pack`` -> the graph's tensors by name: the int and float rows as ``[1, 1, 1,
        ROWS]`` (the sampler's as ``[ROWS]``), the RoPE pairs as tiled ``[1, 1, ROWS, rope_dim]``, the visible
        counts as tiled ``[1, 1, ROWS, 1]``."""
        if self.mode == "one":
            return self._unpack_one(buffers)
        out = {}
        ints = buffers[self.INTS]
        for i, k in enumerate(self.int_rows):
            t = ttnn.slice(ints, [0, 0, i, 0], [1, 1, i + 1, ROWS])
            out[k] = ttnn.reshape(t, (ROWS,)) if k == "k" else t
        if self.float_rows:
            floats = buffers[self.FLOATS]
            for i, k in enumerate(self.float_rows):
                out[k] = ttnn.reshape(ttnn.slice(floats, [0, 0, i, 0], [1, 1, i + 1, ROWS]), (ROWS,))
        rope = buffers[self.ROPE]
        width = rope.shape[3] // (2 * len(self.rope_cols))
        for i, k in enumerate(self.rope_cols):
            out[k] = tuple(
                ttnn.slice(rope, [0, 0, 0, (2 * i + j) * width], [1, 1, ROWS, (2 * i + j + 1) * width])
                for j in range(2)
            )
        self._unpack_visible(buffers, out)
        return out


class DeviceSampler:
    """The step's sampling on device: each TP chip's top-32 of its vocabulary shard, gathered over TP into every
    row's top-128 candidates, ``ttnn.sampling`` with per-row top-k (1..32), top-p and temperature, the sampled ids
    gathered over SP. The cores' random generators are seeded once (``ttnn.manual_seed``; random seeds, or the
    per-row seeds derived from ``seed`` / ``V41_SAMPLE_SEED`` so that two processes draw the same stream,
    as a comparison needs); the captured sampling (seed None) leaves them running, so replays draw fresh numbers.
    The seeds are replicated over the mesh: the same row index on every rank draws the same uniform.

    ``V41_SAMPLER=exact`` (``mode``):
    the step also takes each TP chip's fp32 top-32 of its logits (no typecast), gathered into
    every row's 128 fp32 candidates, and returns them with the kernel's ids in one fp32 tile a rank; ``read_rows``
    draws every sampled row on the host from ``spec_sample.served_probs``' law (``tt/v41/exact_sampler.py``) and keeps
    the kernel's id on every other row (the argmax rows bit for bit). ``audit``: the same graph and read, the kernel's
    ids on every row, the exact law recorded beside them. ``kernel`` (the default): the step as it was."""

    SEED = "V41_SAMPLE_SEED"  # an integer: reproducible draws (unset or 0: random seeds)

    def __init__(self, mesh_device, config, ccl, gather_sp, seed: int | None = None, mode: str | None = None):
        self.mesh_device, self.ccl, self.gather_sp = mesh_device, ccl, gather_sp
        self.seed = int(os.environ.get(self.SEED, "0")) if seed is None else seed
        self.mode = SAMPLER_MODE if mode is None else mode
        assert self.mode in ("kernel", "exact", "audit"), self.mode
        self.exact = self.mode != "kernel"
        self.draws = ExactDraws(self.seed, audit=self.mode == "audit") if self.exact else None
        self.topk_stable = True  # the fp32 top-k's tie order: the lowest index first (served_probs' order)
        self.sp, self.tp = tuple(mesh_device.shape)
        per_chip = config.VOCAB_SIZE // self.tp
        offsets = torch.arange(self.tp, dtype=torch.int32).view(self.tp, 1, 1, 1).expand(self.tp, 1, ROWS, 32)
        self.vocab_offsets = ttnn.from_torch(
            (offsets * per_chip).contiguous(),
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, (self.sp, self.tp), dims=(None, 0)),
        )
        # V41_SAMPLER=exact: each chip's fp32 top-32 in two stages over SEGMENTS segments of a row (exact_candidates):
        # a segment's ids are its local index plus its offset in the vocabulary, chip and segment
        self.segments = int(os.environ.get("V41_SAMPLER_SEGMENTS", "10"))
        self.seg_width = per_chip // self.segments
        assert per_chip % self.segments == 0 and self.seg_width % 32 == 0, (per_chip, self.segments)
        if self.exact:
            seg = (torch.arange(ROWS * self.segments) % self.segments * self.seg_width).view(1, 1, -1, 1)
            seg_offsets = (offsets[:, :, :1, :1] * per_chip + seg).expand(self.tp, 1, ROWS * self.segments, 32)
            self.seg_offsets = ttnn.from_torch(
                seg_offsets.to(torch.int32).contiguous(),
                device=mesh_device,
                dtype=ttnn.int32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, (self.sp, self.tp), dims=(None, 0)),
            )
        self.seeded = False
        self.debug = None  # a dict: the last call keeps clones of its logits, candidates and ids (tests)

    def host_inputs(self, k: torch.Tensor, p: torch.Tensor, temp: torch.Tensor) -> dict:
        """Per-row (rank-major, ``sp * ROWS``) top-k (1..32), top-p and inverse temperature -> the host tensors
        of ``__call__``'s buffers (``k``, ``p``, ``temp``: one ``[ROWS]`` row-major tensor per rank)."""
        shard = ttnn.ShardTensor2dMesh(self.mesh_device, (self.sp, self.tp), dims=(0, None))
        return {
            name: ttnn.from_torch(host, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=shard)
            for name, host, dtype in (("k", k, ttnn.uint32), ("p", p, ttnn.bfloat16), ("temp", temp, ttnn.bfloat16))
        }

    def candidates(self, logits):
        """``logits`` ``[1, 1, ROWS, vocab/tp]`` fp32 tiled per chip (consumed) -> (values ``[1, 1, ROWS, 128]``
        bf16 tiled, indices ``[1, 1, ROWS, 128]`` int32 row-major): every row's top-128 candidates, the same on the
        TP chips of a rank."""
        values, indices = ttnn.topk(ttnn.typecast(logits, ttnn.bfloat16), 32, dim=-1, largest=True, sorted=True)
        ttnn.deallocate(logits)
        indices = ttnn.add(ttnn.typecast(indices, ttnn.int32), self.vocab_offsets)
        values = self.ccl.tp_all_gather(values, dim=3)
        indices = ttnn.to_layout(self.ccl.tp_all_gather(indices, dim=3), ttnn.ROW_MAJOR_LAYOUT)
        return values, indices

    def exact_candidates(self, logits):
        """``logits`` ``[1, 1, ROWS, vocab/tp]`` fp32 tiled per chip (not consumed) -> (values, ids), each
        ``[1, 1, ROWS, 128]`` fp32 tiled: every row's top-128 candidates in fp32 (each TP chip's top-32 of its shard)
        and their global ids as fp32 (exact: the vocabulary is under 2^24), the same on the TP chips of a rank.

        A chip's fp32 top-32 is taken in two stages: the row cut into ``segments`` segments
        (``[ROWS, vocab/tp]`` reshaped to ``[ROWS x segments, vocab/tp / segments]``), each segment's top-32, then the
        top-32 of their union, its global ids gathered at its positions. The top-32 of the union of the segments' top-32 is the
        row's, so the values are the row's top-32 bit for bit (the fp32 top-k keeps the bits), and both stages are
        stable, so an exact tie keeps the lowest id. One stage over the 32,320-wide shard cost 9.0 ms traced (stable),
        ten segments 0.75 to 1.1. ``V41_SAMPLER_SEGMENTS=1`` is the single stage."""
        if self.segments == 1:
            values, indices = ttnn.topk(logits, 32, dim=-1, largest=True, sorted=True, stable=self.topk_stable)
            ids = ttnn.add(ttnn.typecast(indices, ttnn.int32), self.vocab_offsets)
            ttnn.deallocate(indices)
        else:
            rows = ttnn.reshape(logits, (1, 1, ROWS * self.segments, self.seg_width))
            v, i = ttnn.topk(rows, 32, dim=-1, largest=True, sorted=True, stable=True)
            seg_ids = ttnn.typecast(ttnn.add(ttnn.typecast(i, ttnn.int32), self.seg_offsets), ttnn.float32)
            ttnn.deallocate(i)
            v = ttnn.reshape(v, (1, 1, ROWS, 32 * self.segments))
            seg_ids = ttnn.reshape(seg_ids, (1, 1, ROWS, 32 * self.segments))
            # the second stage stable and positional: the union is in id order on equal values (the segments in
            # order, each sorted with its ties lowest first), so an exact tie keeps the lowest id, as served_probs;
            # the ids gathered at the positions (a top-k labelled with custom ids cannot be stable)
            values, pos = ttnn.topk(v, 32, dim=-1, largest=True, sorted=True, stable=True)
            ids = ttnn.gather(seg_ids, -1, ttnn.typecast(pos, ttnn.uint32))
            for x in (v, seg_ids, pos):
                ttnn.deallocate(x)
            return self.ccl.tp_all_gather(values, dim=3), self.ccl.tp_all_gather(ids, dim=3)
        ids = ttnn.typecast(ids, ttnn.float32)
        values = self.ccl.tp_all_gather(values, dim=3)
        ids = self.ccl.tp_all_gather(ids, dim=3)
        return values, ids

    def __call__(self, logits, buffers: dict):
        """``logits`` ``[1, 1, ROWS, vocab/tp]`` fp32 tiled per chip (consumed) -> the sampled ids of every rank's
        rows on every chip (``to_host`` reads them)."""
        return self.gather(self.sample(logits, buffers))

    def sample(self, logits, buffers: dict):
        """``logits`` (consumed) -> this rank's sampled ids ``[1, 1, 1, ROWS]`` uint32 row-major (the same on the
        rank's TP chips)."""
        if self.debug is not None:
            self.debug["logits"] = ttnn.clone(logits)
        exact = self.exact_candidates(logits) if self.exact else None  # before ``candidates`` consumes the logits
        values, indices = self.candidates(logits)
        if self.debug is not None:
            self.debug["values"], self.debug["indices"] = values, indices
        if not self.seeded:
            if self.seed:
                seeds = torch.randint(
                    1, 2**31 - 1, (ROWS,), dtype=torch.int32, generator=torch.Generator().manual_seed(self.seed)
                )
            else:
                seeds = torch.randint(1, 2**31 - 1, (ROWS,), dtype=torch.int32)
            mapper = ttnn.ReplicateTensorToMesh(self.mesh_device)
            ttnn.manual_seed(
                seeds=ttnn.from_torch(seeds, device=self.mesh_device, dtype=ttnn.uint32, mesh_mapper=mapper),
                user_ids=ttnn.from_torch(
                    torch.arange(ROWS, dtype=torch.int32),
                    device=self.mesh_device,
                    dtype=ttnn.uint32,
                    mesh_mapper=mapper,
                ),
            )
            self.seeded = True
        ids = ttnn.sampling(values, indices, buffers["k"], buffers["p"], buffers["temp"])
        if self.debug is not None:
            self.debug["ids"] = ids
        if exact is None:
            return ids
        # exact / audit: one fp32 tile a rank, row u: its 128 candidate values, their 128 ids, the kernel's 32 ids
        # (every row the rank's row of ids, as ``gather`` lays them out)
        kernel = ttnn.typecast(ttnn.to_layout(ttnn.concat([ids] * ROWS, dim=2), ttnn.TILE_LAYOUT), ttnn.float32)
        packed = ttnn.concat([exact[0], exact[1], kernel], dim=3)
        for t in (*exact, kernel):
            ttnn.deallocate(t)
        return packed

    def gather(self, row):
        """A rank's row ``[1, 1, 1, W]`` uint32 row-major (``W`` a multiple of 32) -> one tile per rank gathered over
        SP: ``[1, 1, sp * 32, W]`` uint32 tiled, rows ``[r * 32, (r + 1) * 32)`` rank r's row, every row the same
        (the 128-byte row of ids gathered by all_gather_async arrived on the other ranks' chips as stale memory).
        Under ``V41_SAMPLER=exact`` / ``audit`` ``sample`` returns the rank's packed fp32 tile ``[1, 1, ROWS, PACKED]``,
        gathered as it is."""
        if self.exact and int(row.shape[2]) == ROWS and int(row.shape[3]) == PACKED:
            return self.gather_sp(row, dim=2)
        tile = ttnn.to_layout(ttnn.concat([row] * ROWS, dim=2), ttnn.TILE_LAYOUT)
        return self.gather_sp(tile, dim=2)

    def read_rows(self, gathered) -> torch.Tensor:
        """``gather``'s result -> ``[sp, W]`` int64, rank r's row (``rows_to_host``); under ``V41_SAMPLER=exact`` the
        packed tile's kernel ids with every sampled row (``draws.set_rows``) drawn on the host from the read fp32
        candidates in the kernel's place. A tile that is not the packed one (a stage before the last) reads as
        ``rows_to_host``."""
        if not self.exact or int(gathered.shape[-1]) != PACKED:
            return DeviceSampler.rows_to_host(gathered)
        return self.read_host(ttnn.to_torch(ttnn.get_device_tensors(gathered)[0]))

    def read_host(self, host: torch.Tensor) -> torch.Tensor:
        """``read_rows`` on chip 0's copy already read to the host (``[1, 1, sp * 32, W]``;
        the decode groups' read issued with the launch) -> ``[sp, 32]`` int64: the kernel's ids, or under exact /
        audit the packed tile's ids with the host draw."""
        if not self.exact or int(host.shape[-1]) != PACKED:
            t = host[0, 0].to(torch.int64)
            return t.view(-1, ROWS, t.shape[1])[:, 0, :]
        t = host[0, 0].to(torch.float64).view(-1, ROWS, PACKED)  # [sp, ROWS, PACKED]
        values, ids = t[:, :, :GATHERED], t[:, :, GATHERED : 2 * GATHERED].round().to(torch.int64)
        kernel = t[:, 0, 2 * GATHERED :].round().to(torch.int64)  # [sp, ROWS]
        return self.draws.draw(values, ids, kernel)

    def set_rows(self, rows: dict, gens: dict | None = None, greedy=None) -> None:
        """The step's sampled rows (rank, tile row) -> (k, p, temperature) for ``read_rows`` (exact / audit), their
        generators and the greedy rows (``ExactDraws.set_rows``)."""
        if self.exact:
            self.draws.set_rows(rows, gens, greedy)

    @staticmethod
    def to_host(gathered) -> torch.Tensor:
        """``__call__``'s result -> ``[sp * ROWS]`` int64 ids, ``r * ROWS + u`` rank r's row u."""
        return DeviceSampler.rows_to_host(gathered).reshape(-1)

    @staticmethod
    def rows_to_host(gathered) -> torch.Tensor:
        """``gather``'s result -> ``[sp, W]`` int64: rank r's row."""
        t = ttnn.to_torch(ttnn.get_device_tensors(gathered)[0])[0, 0].to(torch.int64)  # [sp * 32, W]
        return t.view(-1, ROWS, t.shape[1])[:, 0, :]


class TtV41BatchDecoder(TtV41Decoder):
    POOL_RING_SLOTS = RING  # the pool's ring slots per layer (a subclass with verify rows takes more)
    C1_ROWS = 1  # the most live rows a c1 MoE call takes (the verify rows' subclass: 1 + K)

    def __init__(
        self,
        model: TtV41Transformer,
        weight_cache_path,
        users_per_rank: int = 4,
        routed_expert_weights_dtype=None,
        trace: bool = False,
        warmup: int = 2,
        max_seq_len: int | None = None,
        sample_on_device: bool = False,
        parking: bool = False,
    ):
        """``users_per_rank`` slots per mesh row (``sp * users_per_rank`` users); ``max_seq_len`` of the pool
        (default the model's). ``trace``: capture the step once after ``warmup`` eager steps and replay it.
        ``sample_on_device``: the step ends in ``ttnn.sampling`` over each row's top-128 logits (the four TP chips'
        top-32 each) with per-row top-k, top-p and temperature, and ``decode`` returns token ids instead of logits
        (``sampling`` keyword: ``{slot: (k, p, temperature)}``; a temperature of 0 is argmax: k 1)."""
        self.users = users_per_rank  # before the decoder builds the MoEs: their decode routing takes the real rows
        super().__init__(model, weight_cache_path, routed_expert_weights_dtype, trace=trace, warmup=warmup)
        real_rows = self.moe_real_rows()
        # TT_V41_POOL_KV_FORMAT: the pool's compressed-KV row format, if not the states' own;
        # ``bfp8_rows`` keeps the states bf16 and the pool's rows bfp8 half-tiles. Unset: the states' format.
        pool_format = os.environ.get("TT_V41_POOL_KV_FORMAT")
        pool_format = MlaKvCacheFormat(pool_format) if pool_format else model.kv_format
        # a BFP8_ROWS pool joins bf16 states (encoded at the join) or BFP8_ROWS states (copied)
        assert pool_format != MlaKvCacheFormat.BFP8_ROWS or model.kv_format in (
            MlaKvCacheFormat.BF16_RM,
            MlaKvCacheFormat.BFP8_ROWS,
        ), model.kv_format
        assert model.kv_format != MlaKvCacheFormat.BFP8_ROWS or pool_format == MlaKvCacheFormat.BFP8_ROWS, pool_format
        self.pool = V41DecodePool(
            self.mesh_device,
            self.config,
            max_seq_len or model.max_seq_len,
            model.layers,
            users_per_rank,
            pool_format,
            ring_slots=self.POOL_RING_SLOTS,
            parking=parking,
            index_format=pool_index_format(),
        )
        self.slots: dict[int, _User] = {}
        self.last_restore: dict = {}
        # the MoE's per-rank [real rows, right padding]: the slots' rows of every rank (``moe_real_rows``: a
        # subclass with verify rows takes more)
        self.padding_config = (
            None
            if os.environ.get("V41_BATCH_MOE_PAD", "1") == "0"
            else ttnn.from_torch(
                torch.tensor([[real_rows, 0]] * self.sp, dtype=torch.int32),
                device=self.mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=(0, None), mesh_shape=self.mesh_device.shape),
            )
        )
        # per ratio: fp32 column indices [1, 1, ROWS, cap + 32] of an index source's score (the mask compares them
        # with the step's per-row visible counts); the sentinel tail of the pad rows' selection
        self.iota = {}
        for src, slot in self.pool.slots.items():
            if src < 0:
                continue
            ratio = self.config.compress_ratio(src)
            if ratio not in self.iota:
                cols = torch.arange(slot.cap + 32, dtype=torch.float32).view(1, 1, 1, -1).expand(1, 1, ROWS, -1)
                self.iota[ratio] = self._replicated(cols.contiguous(), ttnn.float32)
        self.pad_topk = self._replicated(
            torch.full((1, 1, ROWS - self.users, self.config.INDEX_TOPK), -1, dtype=torch.int32),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
        )
        self.sample_on_device = sample_on_device
        # the single-query scorer: every densely scored source scores one user's query against
        # the visible prefix of its tiled pool (range_scores, the bound read on device, the keys split over the cores
        # as rows of a split layout) and selects by merging the rows' top-k (select_split); no 32-row dense score,
        # no mask round-trip, no per-step mask build
        self.single_query = os.environ.get("V41_DECODE_SINGLE_QUERY", "0") == "1"
        # V41_DECODE_INDEX_BOUND:
        # ``topk`` bounds each densely scored user's top-k to its own
        # visible prefix, the length read on device from the step's newest page (``valid_length_tensor``, offset 1),
        # so one capture serves every length; the mask stays, so the scanned prefix and its -inf tail are the full
        # width's and the unscanned lanes come back as the sentinel the -inf ones already do. ``off`` (the default):
        # the full width, as before. An idle row's sentinel fails the kernel's bound check and scans the full width.
        # ``score`` (A2): the dense score bounded the same way (``indexer_score_dsa``'s ``kv_len_tensor``) beside the
        # top-k, the sources that select densely only.
        # ``all`` (A3): ``score``, and the candidate source's score bounded too, its superblock maxima past each row's
        # pin forced to -inf by segment_max (``bound``), so no stale column past the bound is ever selected or read.
        self.index_bound = os.environ.get("V41_DECODE_INDEX_BOUND", "off")
        assert self.index_bound in ("off", "topk", "score", "all"), self.index_bound
        # V41_DECODE_INDEX_MASK (A3): ``drop`` skips the additive mask and its Tilize / Untilize for a source whose
        # score and dense top-k are both bounded (V41_DECODE_INDEX_BOUND=score or all): the top-k scans exactly the
        # visible columns, so no masked column is ever read. ``keep`` (the default): as before.
        self.index_mask = os.environ.get("V41_DECODE_INDEX_MASK", "keep")
        assert self.index_mask in ("keep", "drop"), self.index_mask
        # V41_DECODE_STAGE_MASKS (the same plan, C1): ``read`` builds a ratio's mask the first time a dense index
        # source of the step reads it, not for every ratio of the stage's pool; a stage whose sources of a ratio all
        # select in published candidate blocks builds none of that ratio. ``all`` (the default): as before.
        self.stage_masks = os.environ.get("V41_DECODE_STAGE_MASKS", "all")
        assert self.stage_masks in ("all", "read"), self.stage_masks
        # TT_V41_POOL_INDEX_FORMAT=bfp8: the pool's index
        # keys in bfloat8_b, read by indexer_score_dsa (a bfp8 K), candidate_scores (bfp8 block pages) and, with
        # V41_DECODE_SINGLE_QUERY=1, range_scores (bfp8 K tiles); the c1 selection
        # (V41_DECODE_C1_INDEX, which PP4 does not run) is refused below
        # V41_DECODE_SDPA=local: the SDPA of both captures on the chip's own heads;
        # ``flash``: those heads through the flash-decode program (its constants allocated
        # here, before any capture; one merge slot a core: the c1 capture's live rows are 1 + K <= 8)
        self.sdpa_local = attention_module._SDPA in ("local", "flash")
        self.flash = None
        assert not (
            attention_module._SDPA == "flash" and os.environ.get("TT_V41_POOL_KV_FORMAT") == "bfp8_rows"
        ), "the flash decode program reads bf16 or fp8 rows only; BFP8_ROWS is read by sparse_sdpa"
        if attention_module._SDPA == "flash":
            attn0 = model.blocks[0].attn
            self.flash = FlashSdpa(
                self.mesh_device,
                heads=attn0.sdpa_heads,
                rows=ROWS,
                width=RING + self.config.INDEX_TOPK,
                v_dim=attn0.head_dim,
                real_heads=attn0.local_heads,
                max_live=8,
            )
        self.sampler = (
            DeviceSampler(self.mesh_device, self.config, model.blocks[0].attn.ccl, self.pool.gather_sp)
            if sample_on_device
            else None
        )
        # the step's captures by variant: "full" (the 32-row tile), and with V41_DECODE_C1_MOE=1 "c1" (one live
        # row: the MoEs on that row broadcast to every chip); each variant runs ``warmup``
        # eager steps before its capture (a capture cannot load binaries)
        self.captures: dict[str, object] = {}
        self.eager_counts: dict[str, int] = {}
        self.last_variant = "full"
        self.c1 = os.environ.get("V41_DECODE_C1_MOE", "0") == "1"
        if self.c1:
            assert MOE_ROWS == ROWS, "V41_DECODE_C1_MOE=1 needs V41_DECODE_ROUTING=1 (the 32-row MoE tile)"
            ccl = model.blocks[0].attn.ccl
            self.c1_moes = [C1Moe(moe, ccl, self.pool, rows=self.C1_ROWS) for moe in self.moes]
            self.c1_table = C1Moe.identity_table(self.mesh_device)
        # V41_DECODE_C1_INDEX=1: in the c1 capture the index sources select for the live
        # user alone (``_index_c1``): its user index, newest row and block page are per-step host rows (``c1usr``,
        # ``c1pin`` per ratio, ``c1all``), read on device by the scorers, so the capture carries no slot; the
        # selection is placed into the tile's row by the ``c1put`` page (``c1_place``), the other rows sentinels
        self.c1_index = os.environ.get("V41_DECODE_C1_INDEX", "0") == "1"
        assert not (self.pool.index_format == "bfp8" and self.c1_index), "bfp8 index keys: no V41_DECODE_C1_INDEX"
        if self.c1_index:
            assert (
                self.c1 and self.single_query
            ), "V41_DECODE_C1_INDEX=1 needs V41_DECODE_C1_MOE=1 and V41_DECODE_SINGLE_QUERY=1"
            self.c1_caps: dict[int, int] = {}
            for src, slot in self.pool.slots.items():
                if src < 0:
                    continue
                ratio = self.config.compress_ratio(src)
                assert self.c1_caps.setdefault(ratio, slot.cap) == slot.cap, (ratio, slot.cap, self.c1_caps)
        # V41_DECODE_NORM=sharded: the sublayer norms of the decode tile on a core grid
        # instead of the interleaved ops' one core (DecodeRmsNorm; the prefill keeps the block's norms)
        self.decode_norms: dict[int, tuple] = {}
        if DECODE_NORM in ("sharded", "post"):  # "post": the normalisation alone on the grid
            ccl = model.blocks[0].attn.ccl
            width = self.config.EMB_SIZE // self.tp
            for layer, block in zip(model.layers, model.blocks, strict=False):
                self.decode_norms[layer] = (
                    DecodeRmsNorm(block.attn_norm, width, ccl.tp_all_gather),
                    DecodeRmsNorm(block.ffn_norm, width, ccl.tp_all_gather),
                )
        # V41_DECODE_HOST_INPUTS=packed: the RoPE rows from host tables by position, the
        # Engram rows gathered for the chips that hold a live row only, the small inputs packed into four
        # uploads (StepPacker) and sliced apart in the graph; the default builds and uploads every input apart
        self.host_inputs_mode = os.environ.get("V41_DECODE_HOST_INPUTS", "")
        assert self.host_inputs_mode in ("", "packed", "one"), self.host_inputs_mode
        self.packer = StepPacker(self.pool, self.sp, self.host_inputs_mode) if self.host_inputs_mode else None
        # V41_DECODE_REPLAY_SYNC=0: no device sync between the staging and the replay (the
        # same command queue orders them; the sync was a round trip for the timing split's sake)
        self.replay_sync = os.environ.get("V41_DECODE_REPLAY_SYNC", "1") == "1"
        self.next_histories: dict[int, torch.Tensor] = {}  # slot -> its Engram history after this step's token
        self.rope_tables = RopeTables(self.config, self.pool.max_seq_len) if self.packer else None
        # V41_SK_INPUTS (tt/v41/sk_inputs.py): unset, nothing changes
        self.sk_inputs = sk_inputs.SK_INPUTS
        if self.sk_inputs:
            assert self.packer is None and not self.c1, "V41_SK_INPUTS: not with V41_DECODE_HOST_INPUTS or c1"
            self.sk_tables = sk_inputs.device_tables(self.mesh_device, self.config, self.pool.max_seq_len)
            from loguru import logger

            logger.info(f"V41_SK_INPUTS={sorted(self.sk_inputs)}: page {sk_inputs.fields(self.sk_inputs, self.iota)}")
            if "engram" in self.sk_inputs and self.model.engram:
                logger.info(f"V41_SK_INPUTS engram: {sk_inputs.engram_gather(self.model.engram)}")
        self.inputs = self.buffers  # what the graph reads: the buffers, or their unpacked slices (``_forward``)
        # a join's compressed index is as wide as the prompt's bucket, not the pool: at a 1M pool the full-width
        # index was ~200 MB of host sharding and copies per join, 65 ms on the path between two prefills at c32
        # as measured; captures are per (state, slot, width)
        self.join_widths = []
        w = JOIN_MIN_WIDTH
        while w < self.pool.max_seq_len:
            self.join_widths.append(w)
            w *= 2
        self.join_widths.append(self.pool.max_seq_len)
        self.join_traces: dict[tuple[int, int, int], SubDeviceTraceController] = {}
        self.join_buffers: dict[int, dict] = {}  # width -> the index buffers
        self.last_join: dict = {}
        # TT_V41_RESTORE_TRACE=1: a restore replays a capture per (state, slot, width bucket)
        # as the join does, the whole bucket restored (its rows past the prefix are stale and unread), so no
        # eager collective runs between the captured steps' replays (it can hang); 0: every restore eager
        self.restore_traced = os.environ.get("TT_V41_RESTORE_TRACE", "0") == "1"
        # TT_V41_RESTORE_TRACE_MAX_WIDTH (tokens, default every width): the widest bucket captured; the wider ones
        # restore eagerly. A capture's trace bytes grow with its pieces (192 MB for 8 slots x 9 widths,
        # the 256K to 1M buckets 45 of the 51 pieces a slot), and the served region holds ~0.9 GB beside the
        # decode, join and prefill captures
        self.restore_trace_max_width = int(os.environ.get("TT_V41_RESTORE_TRACE_MAX_WIDTH", "0")) or None
        self.restore_traces: dict[tuple[int, int, int], SubDeviceTraceController] = {}

    @property
    def capture(self):
        """The 32-row step's capture (None until captured)."""
        return self.captures.get("full")

    @property
    def eager_count(self) -> int:
        return self.eager_counts.get("full", 0)

    @eager_count.setter
    def eager_count(self, value: int) -> None:
        self.eager_counts["full"] = value

    def variant(self, tokens: dict) -> str:
        """The step variant for ``tokens``: "c1" with the c1 MoE on and exactly one slot stepping, else "full"."""
        return "c1" if self.c1 and len(tokens) == 1 else "full"

    # --- users -------------------------------------------------------------------------------------------------
    @property
    def num_slots(self) -> int:
        return self.sp * self.users

    def join(self, slot: int, tokens: torch.Tensor, state: V41PrefillState) -> None:
        """Slot ``slot`` takes over ``state`` after ``prefill(tokens)`` filled it: its caches move into the pool
        (``V41DecodePool.join_ops``; replayed when ``capture_join`` captured this state and slot, else eager), its
        Engram history is seeded from the last compressed ids."""
        assert 0 <= slot < self.num_slots, slot
        assert state.start >= self.config.SLIDING_WINDOW - 1, f"a prompt of {state.start}: decode needs a full window"
        user = _User(state.start)
        if self.model.engram:
            hash_ = self.model.engram_hash
            n = hash_.layout.max_ngram_size - 1
            user.engram_history = hash_.token_map[tokens[-n:].to(torch.int64)].clone()
        t0 = time.time()
        width = self.join_width(state.start)
        inputs = self.pool.join_inputs(slot, state, width)
        trace = self.join_traces.get((id(state), slot, width))
        if trace is None:
            idx = {k: ttnn.to_device(v, self.mesh_device) for k, v in inputs.items()}
            self.pool.join_ops(slot, state, idx)
            for t in idx.values():
                ttnn.deallocate(t)
            mode = "eager"
        else:
            self._stage_join(inputs, width)
            trace.replay(blocking=False)
            mode = "replay"
        self.last_join = {"mode": mode, "s": round(time.time() - t0, 4), "width": width}
        self.slots[slot] = user

    def join_width(self, start: int) -> int:
        """The join index width (tokens) of a prompt of ``start`` tokens: the smallest of ``join_widths`` at or
        above it."""
        for w in self.join_widths:
            if start <= w:
                return w
        raise AssertionError(f"a prompt of {start} tokens beyond the pool's {self.pool.max_seq_len}")

    def _stage_join(self, inputs: dict, width: int) -> None:
        buffers = self.join_buffers.get(width)
        if buffers is None:
            self.join_buffers[width] = {k: ttnn.to_device(v, self.mesh_device) for k, v in inputs.items()}
            return
        for k, v in inputs.items():
            ttnn.copy_host_to_device_tensor(v, buffers[k])

    def capture_join(self, state: V41PrefillState, slot: int, width: int | None = None) -> None:
        """Capture the join of ``state`` into ``slot`` at index ``width`` (default: every width of
        ``join_widths``; their tensors are persistent, the index buffers are uploaded per join), so later joins
        of the triple replay it: a join is ~60 small ops, 20 to 80 ms issued eagerly."""
        if width is None:
            for w in self.join_widths:
                self.capture_join(state, slot, w)
            return
        key = (id(state), slot, width)
        if key in self.join_traces:
            return
        self._stage_join(self.pool.join_inputs(slot, state, width), width)
        # each width's scatter is its own program (the row count is a runtime argument of a generic op): compile
        # it with one eager join before the capture, which cannot load binaries
        self.pool.join_ops(slot, state, self.join_buffers[width])
        controller = SubDeviceTraceController(self.mesh_device)
        ttnn.synchronize_device(self.mesh_device)
        controller.begin_capture()
        try:
            self.pool.join_ops(slot, state, self.join_buffers[width])
        finally:
            controller.end_capture()
        self.join_traces[key] = controller

    def park(self, slot: int, state: V41PrefillState) -> None:
        """After ``join(slot, ...)`` of a request's bulk chunks (TT_V41_DEFER_FINAL): keep the
        state's window carries in the slot's parking buffers, so ``restore`` can put the prefix back into a state
        after decode steps have written the slot's rings."""
        self.pool.park_carries(slot, state)

    def restore(self, slot: int, state: V41PrefillState, length: int, piece: int = 65536, probe=None) -> None:
        """The parked prefix of ``length`` tokens in ``slot`` back into ``state`` (``V41DecodePool.restore_ops``
        of the width bucket ``join_width(length)``): the capture of ``(state, slot, width)`` replayed when
        ``capture_restore`` made it, else eager; ``last_restore`` records the host issue time and the op counts
        (the device time is the caller's to measure with a synchronize)."""
        assert slot in self.slots and self.slots[slot].position == length, (slot, self.slots.get(slot), length)
        t0 = time.time()
        width = self.join_width(length)
        trace = self.restore_traces.get((id(state), slot, width))
        if trace is None:
            # the bucket, eagerly: its shapes are the ones the warm-up ran before any capture (the generator's
            # _prewarm_restore), so no collective workload is created here
            counts = self.pool.restore_ops(slot, state, width, piece=piece, probe=probe)
            mode = "eager"
        else:
            trace.replay(blocking=False)
            counts, mode = {}, "replay"
        self.pool.restore_host(state, length)
        self.last_restore = dict(
            counts, mode=mode, width=width, issue_s=round(time.time() - t0, 4), length=length, slot=slot
        )

    def capture_restore(self, state: V41PrefillState, slot: int, width: int | None = None) -> None:
        """Capture the restore of ``slot``'s first ``width`` tokens into ``state`` (default: every width of
        ``join_widths``), so later restores of the triple replay it (``restore``). As ``capture_join``: one eager
        run compiles the width's programs (a capture cannot load binaries), then the capture; the eager run and
        the capture write ``state``'s caches, so this runs on a free state at warm-up, before the prefill
        captures. Nothing is uploaded per restore: the ops read the slot and the parking buffers only."""
        if width is None:
            for w in self.join_widths:
                if self.restore_trace_max_width is None or w <= self.restore_trace_max_width:
                    self.capture_restore(state, slot, w)
            return
        key = (id(state), slot, width)
        if key in self.restore_traces:
            return
        self.pool.restore_ops(slot, state, width)
        controller = SubDeviceTraceController(self.mesh_device)
        ttnn.synchronize_device(self.mesh_device)
        controller.begin_capture()
        try:
            self.pool.restore_ops(slot, state, width)
        finally:
            controller.end_capture()
        self.restore_traces[key] = controller

    def leave(self, slot: int) -> None:
        self.slots.pop(slot, None)

    def position(self, slot: int) -> int:
        return self.slots[slot].position

    # --- host inputs ---------------------------------------------------------------------------------------------
    def _host_inputs(self, tokens: dict[int, int], sampling: dict | None = None) -> dict:
        """The step's host tensors (per rank, device layouts), keyed as the device buffers: ``tokens`` slot ->
        token of the slots that step (the others get zeros and write nothing); ``sampling`` slot -> (k, p,
        temperature) when sampling on device (other slots: argmax). Under ``V41_DECODE_HOST_INPUTS=packed`` the
        keys are the ``StepPacker``'s (plus ``engram``) and ``_forward`` unpacks them."""
        cfg, sp, users = self.config, self.sp, self.users
        tick = self._tick("in")
        packed = self.packer is not None
        step = self.pool.step
        ids = torch.zeros(sp, 1, ROWS, dtype=torch.int32)
        positions = torch.zeros(sp, ROWS, dtype=torch.int64)
        active = torch.zeros(sp, ROWS, dtype=torch.bool)
        for slot, token in tokens.items():
            r, u = divmod(slot, users)
            ids[r, 0, u] = token
            positions[r, u] = self.slots[slot].position
            active[r, u] = True
        tick("rows")
        ints, floats, rope, visible_cols = {"token": ids.view(sp, ROWS)}, {}, {}, {}
        ski = self.sk_inputs  # V41_SK_INPUTS: the page below carries what it names (sk_inputs.fields)
        inputs = {} if packed or "page" in ski else {"token": self.pool.per_rank(ids, ttnn.uint32, device=False)}
        tick("token")
        if self.c1:
            live = divmod(next(iter(tokens)), users) if len(tokens) == 1 else None
            for k, v in C1Moe.host_rows(sp, ROWS, live).items():
                if packed:
                    ints[k] = v
                else:
                    inputs[k] = self.pool.per_rank(v.view(sp, 1, 1, ROWS), ttnn.uint32, device=False)
            if self.c1_index:
                # every word the live user's index on the live rank (the one-hot of every row: the live query
                # repeated over the tile), the identity table's zero row elsewhere
                all_ = torch.full((sp, ROWS), C1_ONEHOT_SENTINEL, dtype=torch.int32)
                if live is not None:
                    all_[live[0], :] = live[1]
                if packed:
                    ints["c1all"] = all_
                else:
                    inputs["c1all"] = self.pool.per_rank(all_.view(sp, 1, 1, ROWS), ttnn.uint32, device=False)
            tick("c1")
        if self.sample_on_device:
            k = torch.ones(sp * ROWS, dtype=torch.int32)
            p = torch.zeros(sp * ROWS, dtype=torch.float32)
            temp = torch.ones(sp * ROWS, dtype=torch.float32)
            exact_rows = {}  # V41_SAMPLER=exact: the sampled rows drawn on the host (DeviceSampler.read_rows)
            gens, greedy = {}, []  # a sampled row's own generator (a 4th item), the greedy rows
            for slot, spec in (sampling or {}).items():
                sk, sp_, st = spec[:3]
                r, u = divmod(slot, users)
                i = r * ROWS + u
                if st <= 0:
                    greedy.append((r, u))
                    continue  # argmax
                k[i], p[i], temp[i] = max(1, min(int(sk), 32)) if sk > 0 else 32, float(sp_), 1.0 / float(st)
                exact_rows[(r, u)] = (int(k[i]), float(sp_), float(st))
                if len(spec) > 3 and spec[3] is not None:
                    gens[(r, u)] = spec[3]
            self.sampler.set_rows(exact_rows, gens, greedy)
            if packed:
                ints["k"], floats["p"], floats["temp"] = k.view(sp, ROWS), p.view(sp, ROWS), temp.view(sp, ROWS)
            else:
                inputs.update(self.sampler.host_inputs(k, p, temp))
            tick("sampling")

        def rope_rows(compressed: bool, pos: torch.Tensor):
            if packed:
                out = self.rope_tables.rows(compressed, pos)
                tick("rope_cos_sin")
                return out
            out = []
            tables = cos_sin(cfg, compressed, pos.flatten())
            tick("rope_cos_sin")
            for t in tables:
                out.append(self.pool.per_rank(t.view(sp, 1, ROWS, -1), ttnn.bfloat16, ttnn.TILE_LAYOUT, device=False))
            tick("rope_tensors")
            return tuple(out)

        if not ski:
            rope["rope0"], rope["ropec"] = rope_rows(False, positions), rope_rows(True, positions)
            rope["ropeg"] = rope_rows(True, positions // 2 * 2)
        else:
            page = sk_inputs.host_page(ski, self.iota, ids, positions, active, step % RING, self.pool)
            inputs[sk_inputs.PAGE] = page
            tick("skpage")
        if not packed:
            inputs.update(rope)
        ring = torch.full((sp, ROWS), step % RING, dtype=torch.int32)
        if packed:
            ints["ring"] = ring
        elif "page" not in ski:
            inputs["ring"] = self._replicated(
                ring[:1].view(1, 1, 1, ROWS), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device=False
            )
        tick("ring")
        for ratio in sorted(self.iota) if "page" not in ski else ():
            visible = torch.where(active, (positions + 1) // ratio, torch.zeros_like(positions)).float()
            # the selection's per-row pins: each row's newest compressed row, the sentinel for an idle or empty row
            newest = torch.where(visible > 0, visible - 1, torch.full_like(visible, -1)).to(torch.int32)
            writes = active & (positions % ratio == ratio - 1)
            comp = torch.where(writes, positions // ratio, torch.full_like(positions, -1)).to(
                torch.int32
            )  # -1: sentinel
            if self.c1_index:
                # the c1 capture's index pages: ``c1usr`` word 0 the live user (0 when none: row 0 is read, nothing
                # is visible), word 1 the page of its block 0, word 2 its newest row (the sentinel for none);
                # ``c1pin`` its newest in every word (the candidate scorer's per-row page)
                usr = torch.full((sp, ROWS), -1, dtype=torch.int32)
                usr[:, :2] = 0
                pin = torch.full((sp, ROWS), -1, dtype=torch.int32)
                if live is not None:
                    r, u = live
                    rows_u = self.c1_caps[ratio] + 32
                    usr[r, 0], usr[r, 1], usr[r, 2] = u, u * rows_u // cfg.CANDIDATE_BLOCK_SIZE, int(newest[r, u])
                    pin[r, :] = int(newest[r, u])
                if packed:
                    ints[f"c1usr{ratio}"], ints[f"c1pin{ratio}"] = usr, pin
                else:
                    inputs[f"c1usr{ratio}"] = self.pool.per_rank(usr.view(sp, 1, 1, ROWS), ttnn.uint32, device=False)
                    inputs[f"c1pin{ratio}"] = self.pool.per_rank(pin.view(sp, 1, 1, ROWS), ttnn.uint32, device=False)
            if packed:
                ints[f"newest{ratio}"], ints[f"comp{ratio}"] = newest, comp
                if not self.single_query:  # the masks are the only reader
                    visible_cols[f"visible{ratio}"] = visible
            else:
                inputs[f"visible{ratio}"] = self.pool.per_rank(
                    visible.view(sp, 1, ROWS, 1), ttnn.float32, ttnn.TILE_LAYOUT, device=False
                )
                inputs[f"newest{ratio}"] = self.pool.per_rank(newest.view(sp, 1, 1, ROWS), ttnn.uint32, device=False)
                inputs[f"comp{ratio}"] = self.pool.per_rank(comp.view(sp, 1, 1, ROWS), ttnn.uint32, device=False)
            tick(f"ratio{ratio}")
        if packed:
            inputs.update(self.packer.pack(ints, floats, rope, visible_cols))
            tick("pack")
        if self.model.engram:
            hash_ = self.model.engram_hash
            order = list(tokens)
            if order:
                ids_batch, histories = hash_.step(
                    torch.tensor([tokens[s] for s in order]),
                    torch.stack([self.slots[s].engram_history for s in order]),
                )  # [U, n_layers, cols]; the histories after these tokens (``decode`` keeps them once the step ran)
                self.next_histories = {slot: histories[k] for k, slot in enumerate(order)}
            tick("engram_hash")
            inputs["engram"] = {}
            # packed: the rows of the chips that hold a live row only; the others read the all-zero shard (their
            # rows are idle: nothing reads what they compute)
            live = active.flatten().nonzero().flatten() if packed else None
            for l, e in self.model.engram.items():
                ids = torch.zeros(sp * ROWS, hash_.n_hash_cols, dtype=torch.int64)
                for k, slot in enumerate(order):
                    r, u = divmod(slot, users)
                    ids[r * ROWS + u] = ids_batch[k, hash_.layer_index(l)]
                tick(f"engram{l}_ids")
                inputs["engram"][l] = e.prepare_host(ids, sp * ROWS, live_rows=live)
                tick(f"engram{l}_rows")
        return inputs

    # --- one step ----------------------------------------------------------------------------------------------
    def decode(self, tokens: dict[int, int], sampling: dict | None = None) -> dict:
        """Append ``tokens`` (slot -> token) at the slots' positions -> slot -> fp32 logits ``[vocab]`` of the next
        position (or, sampling on device, slot -> the sampled token id); the slots advance by one, the pool's step
        too."""
        for slot in tokens:
            user = self.slots[slot]
            assert user.position < self.pool.max_seq_len, f"slot {slot} at {user.position}: the pool is full"
        self.items = {}
        t0 = time.time()
        inputs = self._host_inputs(tokens, sampling)
        t1 = time.time()
        self._stage(inputs)
        t2 = time.time()
        variant = self.variant(tokens)
        self.last_variant = variant
        c1 = variant == "c1"
        if not self.trace:
            mode = "eager"
        elif variant in self.captures:
            mode = "replay"
        elif self.eager_counts.get(variant, 0) >= self.warmup:
            mode = "capture"
        else:
            mode = "eager"
        self.last = {"mode": mode, "inputs_s": round(t1 - t0, 4), "stage_s": round(t2 - t1, 4), "variant": variant}
        if self.input_timing:
            self.last["items"] = dict(self.items)
        if mode == "eager":
            self.eager_counts[variant] = self.eager_counts.get(variant, 0) + 1
            logits = self._forward(self.on_block, c1=c1)
        else:
            if mode == "capture":
                self.captures[variant] = self._capture_step(c1=c1)
            capture = self.captures[variant]
            if self.replay_sync:
                ttnn.synchronize_device(self.mesh_device)
            t3 = time.time()
            capture.controller.replay(blocking=False)
            if self.stage_probe == "pre":  # the probe copy queued behind the replay
                self.probe_copy()
            t4 = time.time()
            ttnn.synchronize_device(self.mesh_device)
            t5 = time.time()
            logits = capture.logits
            self.last.update(sync_s=round(t3 - t2, 4), device_s=round(t5 - t3, 4), issue_s=round(t4 - t3, 4))
            if self.on_block is not None:
                for layer, x in capture.blocks:
                    self.on_block(layer, x)
        t6 = time.time()
        out = self._tokens_to_host(logits, tokens) if self.sample_on_device else self._logits_to_host(logits, tokens)
        if mode == "eager":
            ttnn.deallocate(logits)
        self.last["read_s"] = round(time.time() - t6, 4)
        if self.model.engram and tokens:
            # the histories ``_host_inputs`` computed with the step's ids (one hash a step, not two)
            assert set(self.next_histories) == set(tokens), (set(self.next_histories), set(tokens))
            for slot, history in self.next_histories.items():
                self.slots[slot].engram_history = history
            self.next_histories = {}
        for slot in tokens:
            self.slots[slot].position += 1
        self.pool.step += 1
        return out

    def _tokens_to_host(self, ids, tokens: dict[int, int]) -> dict[int, int]:
        """The gathered sampled ids -> slot -> token id."""
        row = self.sampler.read_rows(ids).reshape(-1)
        return {slot: int(row[(slot // self.users) * ROWS + slot % self.users]) for slot in tokens}

    def _logits_to_host(self, logits, tokens: dict[int, int]) -> dict[int, torch.Tensor]:
        """The gathered ``[1, 1, slots, vocab]`` fp32 logits (the same on every chip) -> slot -> ``[vocab]``."""
        rows = ttnn.to_torch(ttnn.get_device_tensors(logits)[0])[0, 0].float()
        return {slot: rows[slot] for slot in tokens}

    def replay_device_time(self, repeats: int = 3) -> dict:
        """Device time of one replay of the last stepped variant's capture without host work -> {"step": min
        seconds}."""
        capture = self.captures.get(self.last_variant)
        if capture is None:
            return {}
        ttnn.synchronize_device(self.mesh_device)
        best = None
        for _ in range(repeats):
            t0 = time.time()
            capture.controller.replay(blocking=False)
            ttnn.synchronize_device(self.mesh_device)
            dt = time.time() - t0
            best = dt if best is None else min(best, dt)
        return {"step": round(best, 4)}

    def _capture_step(self, c1: bool = False):
        from models.demos.deepseek_v3_d_p.tt.v41.decode import _Trace

        controller = SubDeviceTraceController(self.mesh_device)
        for moe in self.moes:
            moe.set_trace_controller(controller)
        blocks = []
        ttnn.synchronize_device(self.mesh_device)
        controller.begin_capture()
        try:
            logits = self._forward(lambda layer, x: blocks.append((layer, x)), c1=c1)
        finally:
            controller.end_capture()
            for moe in self.moes:
                moe.set_trace_controller(None)
        return _Trace(controller, logits, 0, blocks)

    def release(self) -> None:
        for capture in self.captures.values():
            capture.controller.release()
        self.captures = {}
        for controller in self.join_traces.values():
            controller.release()
        self.join_traces = {}
        for controller in self.restore_traces.values():
            controller.release()
        self.restore_traces = {}

    @property
    def trace_segments(self) -> int:
        capture = self.captures.get(self.last_variant)
        return capture.controller.num_segments if capture is not None else 0

    def _forward(self, on_block, c1: bool = False):
        """The step's device graph on the staged buffers -> the logits tile ``[1, 1, ROWS, vocab/tp]`` per chip
        (row u: slot u of the chip's rank); the pool is updated in place. ``c1``: the MoEs on the one live row
        (``C1Moe``; the idle rows' MoE output zero)."""
        model = self.model
        if self.packer is not None:
            self.inputs = dict(self.packer.unpack(self.buffers), engram=self.buffers.get("engram", {}))
            self.inputs["token"] = ttnn.reshape(self.inputs["token"], (1, 1, ROWS))
        else:
            self.inputs = self.buffers
        self._neg_sin = {}  # rope key -> -sin, computed once a step (V41_DECODE_NEG_SIN=once)
        self._kv_staged = {}  # V41_POOL_SPLIT=kv: the staged selections of this step (_index_rows)
        if self.single_query:
            masks = {ratio: None for ratio in self.iota}
        elif self.stage_masks == "read":
            masks = _LazyMasks(self._mask, self.iota)
        else:
            masks = {ratio: self._mask(ratio) for ratio in self.iota}
        selection = {}
        h = model.embedding(self.inputs["token"])
        x = mhc_expand(ttnn.typecast(h, ttnn.float32), self.config.HC_MULT)
        pre = self.pre_mix
        if c1:
            sel, put = C1Moe.onehots(self.inputs["c1sel"], self.inputs["c1put"], self.c1_table)
            moes = self.c1_moes
            if self.c1_index:
                sel_all, _ = C1Moe.onehots(self.inputs["c1all"], self.inputs["c1all"], self.c1_table)
                selection["c1"] = sel_all
            if self.flash is not None:
                # the flash SDPA's live page: ``c1put`` (word u 0 on the live rank's live row, the one-hot sentinel
                # elsewhere); the 32-row capture keeps sparse_sdpa
                selection["flash_live"] = self.inputs["c1put"]
        else:
            moes = self.moes
        for layer, block, moe in zip(model.layers, model.blocks, moes):
            if layer in model.engram:
                x = model.engram[layer](x, self.inputs["engram"][layer])
            attn_norm, ffn_norm = self.decode_norms.get(layer, (block.attn_norm, block.ffn_norm))
            # the baseline's arm keeps the block's TtDistributedRmsNorm
            if "norm" in SK_MHC and (hasattr(attn_norm, "epsilon") or isinstance(attn_norm, DecodeRmsNorm)):
                block.residual._sk_norms = (attn_norm, ffn_norm)
            x, pre = block.residual(
                x,
                pre,
                attention=lambda h, a=block.attn, n=attn_norm: self._attention(a, _sk_n(n, h), masks, selection),
                ffn=(
                    (lambda h, m=moe, n=ffn_norm: m(_sk_n(n, h), sel, put))
                    if c1
                    else (lambda h, m=moe, n=ffn_norm: self._ffn(m, _sk_n(n, h)))
                ),
            )
            if on_block is not None:
                on_block(layer, x)
        final = ttnn.typecast(model.blocks[-1].residual.final_collapse(x, pre), ttnn.bfloat16)
        # [1, 1, ROWS, vocab/tp] fp32 per chip, row u slot u of the chip's rank (V41_LMH: TtV41Head.decode_logits)
        logits = model.head.decode_logits(final, check=getattr(self, "last", {}).get("mode") == "eager")
        ccl = model.blocks[0].attn.ccl
        if self.sample_on_device:
            return self.sampler(logits, self.inputs)  # the slots' sampled ids (DeviceSampler.to_host)
        # the slots' rows, gathered over TP (the vocabulary) and SP (the ranks): one [1, 1, slots, vocab] read
        rows = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        if self.users < ROWS:
            part = ttnn.slice(rows, [0, 0, 0, 0], [1, 1, self.users, rows.shape[3]])
            ttnn.deallocate(rows)
            rows = part
        # the ranks first (pages of vocab/tp fp32; a full-vocabulary row is beyond L1 as an input page)
        rows = self.pool.gather_sp(rows, dim=2)
        return ccl.tp_all_gather(rows, dim=3)

    def _mask(self, ratio: int):
        """Additive ``[1, 1, ROWS, cap + 32]`` bf16: row u -inf at the columns at or past its visible count."""
        beyond = ttnn.ge(self.iota[ratio], self.inputs[f"visible{ratio}"])
        return ttnn.typecast(ttnn.where(beyond, NEG_INF, 0.0), ttnn.bfloat16)

    def moe_real_rows(self) -> int:
        """The slots' rows of the MoE tile: the first ``users_per_rank`` of every chip (``padding_config``)."""
        return self.users

    def _ffn(self, moe: TtV41Moe, h):
        """The decode MoE on the tile repeated to MOE_ROWS rows, the slots' rows real -> ROWS rows."""
        # the FFN site's split already wrote the 64-row tile (rows 32 on never read)
        x = h if MOE_ROWS == ROWS or int(h.shape[-2]) == MOE_ROWS else ttnn.concat([h] * (MOE_ROWS // ROWS), dim=2)
        if self.padding_config is None:
            out = moe(x)
        else:
            out = moe(x, actual_isl=self.moe_real_rows(), padding_config=self.padding_config)
        if MOE_ROWS == ROWS or int(out.shape[-2]) == ROWS:  # V41_SK_MOE=tail returns the 32-row tile
            return out
        return ttnn.slice(out, [0, 0, 0, 0], [1, 1, ROWS, out.shape[3]])

    # --- attention ------------------------------------------------------------------------------------------------
    def _attention(self, attn: TtV41Attention, x, masks: dict, selection: dict):
        """``TtV41Attention.forward`` for the tile of users (``x`` [1, 1, ROWS, hidden/tp] bf16)."""
        layer, pool, cfg = attn.layer, self.pool, self.config
        rope_key = "ropec" if attn.ratio else "rope0"
        cos, sin = self.inputs[rope_key]
        xq = take_qdq(x)  # the split's norm cores wrote it (V41_SK_MHC=...,qdq)
        xq = fp8_qdq(x) if xq is None else xq
        kv_format = pool.kv_format if attn.ratio else MlaKvCacheFormat.BF16_RM
        kvw = None
        if "kvw" in SK_ATTN and "qkv" in SK_ATTN and kv_format == MlaKvCacheFormat.BFP8_ROWS:
            # V41_SK_ATTN=...,kvw: SkQKV writes the step's KV rows
            # (RoPE, FP8 QDQ, bfp8, the ring slot) as its epilogue, in place of the four programs below
            kvw = dict(
                cos=cos, sin=sin, trans=attn.trans_mat, pool=pool.kv_tensor(layer), ring=self.inputs["ring"],
                dst_base=pool.ring_row(layer), stride=pool.slot_rows(layer), users=self.users,
            )
            if layer not in _SKA_KVW_SEEN:
                _SKA_KVW_SEEN.add(layer)
                print(
                    f"V41_SK_ATTN kvw layer {layer}: SkQKV writes the KV rows ({self.users} users, rounding {KVW_RND})"
                )
        kv16_scratch = None
        if "kvw16" in SK_ATTN and "qkv" in SK_ATTN and kv_format == MlaKvCacheFormat.BF16_RM:
            # V41_SK_ATTN=...,kvw16: L0 and L1's BF16_RM rows written by
            # SkQKV's kv owners as bf16 (tt/v41/sk_attn.py, kernels/sk_qkv_writer.cpp), in place of the seven-program
            # write below. Checked (V41_SAC_CHECK): SkQKV writes into a copy of every user's ring region, the baseline
            # writes the pool, and the two regions are compared whole (every ring row of every user, every chip)
            kvw = dict(
                cos=cos, sin=sin, trans=attn.trans_mat, pool=pool.kv_tensor(layer), ring=self.inputs["ring"],
                dst_base=pool.ring_row(layer), stride=pool.slot_rows(layer), users=self.users,
            )
            if sac_checking("kvw16", layer):
                kv16_scratch = self._kv16_region(layer)
                kvw.update(pool=kv16_scratch, dst_base=0, stride=pool.ring_slots)
            if layer not in _SAC_KVW16_SEEN:
                _SAC_KVW16_SEEN.add(layer)
                print(f"V41_SK_ATTN kvw16 layer {layer}: SkQKV writes the bf16 KV rows ({self.users} users)")
        xrows, xr_rows = None, None
        if (
            "xrows" in SK_ATTN
            and "qkv" in SK_ATTN
            and attn.ratio
            and not attn.is_index_source
            and INDEX_ROWS == "fused"
            and selection.get("topk") is not None
            # V41_POOL_SPLIT=kv: the rows point at the staging region _index_rows fills, not at the
            # pool's unsplit compressed rows, so the plain layer's rows are _index_rows' (no xrows), unless
            # V41_POOL_SPLIT=...,xrows: SkQKV writes the staged positions as _index_rows' pos
            # form does (fused_index_rows(..., positional=True)), and the staging still runs before the attention
            and (not pool.kv_split or PS_XROWS)
        ):
            # V41_SK_ATTN=...,xrows: a plain layer's selection is an earlier
            # layer's, ready before SkQKV starts, so SkQKV's idle writers write the index rows in place of
            # fused_index_rows' program (the same moves; tt/v41/sk_attn.py, kernels/sk_qkv_writer.cpp)
            window, src_x = pool.window_rows(layer), cfg.kv_source(layer)
            if pool.kv_split and _fusable(layer, window, selection["topk"]):
                assert INDEX_ROWS == "fused", "V41_POOL_SPLIT=xrows: fused index rows"
                xrows = dict(
                    window=window, compressed=selection["topk"], base=pool.staging_row(src_x),
                    stride=pool.topk, users=pool.users, positional=True,
                )
                say_once(f"xrows{layer}", f"xrows layer {layer}: SkQKV writes the staged positions (source {src_x})")
            elif _fusable(layer, window, selection["topk"]):
                xrows = dict(
                    window=window, compressed=selection["topk"], base=pool.comp_row(src_x),
                    stride=pool.slots[src_x].rows, users=pool.users,
                )
                if layer not in _SAC_XROWS_SEEN:
                    _SAC_XROWS_SEEN.add(layer)
                    print(f"V41_SK_ATTN xrows layer {layer}: SkQKV writes the index rows ({pool.users} users)")
        if "qkv" in SK_ATTN:
            # the three lines below as one program a chip (tt/v41/sk_attn.py)
            sk = sk_qkv_for(attn)
            dead = (False, False)
            if l1r.DEADW:
                # V41_L1R_DEADW: qr's one reader is the indexer of an index
                # source (below); kv's is the chain below, which runs only without kvw / kvw16 or when kvw16 is
                # checked (kv16_scratch)
                dead = (not (attn.ratio and attn.is_index_source), kvw is not None and kv16_scratch is None)
                if layer not in _L1R_DEADW_SEEN:
                    _L1R_DEADW_SEEN.add(layer)
                    print(f"V41_L1R_DEADW layer {layer}: SkQKV's qr write {'dropped' if dead[0] else 'kept'}, kv write "
                          f"{'dropped' if dead[1] else 'kept'}")
            if kvw is None and xrows is None and not any(dead):
                fn = sk
            else:
                fn = lambda t: sk(t, kvw=kvw, xrows=xrows, dead=dead)
            outs = sk_check.run(attn, "qkv", fn, [xq])
            qr, kv, q = outs[:3]
            if L1Q and sac_checking("l1q", layer):
                # l1q: q in L1 against SkQKV's plain q in DRAM (no kvw, rows or qrope: no other write)
                plain = sk(xq, q_l1=False)
                sac_check("l1q", layer, q, plain[2])
                for t in plain:
                    ttnn.deallocate(t)
            if xrows is not None:
                xr_rows = outs[3]
                if sac_checking("xrows", layer):
                    if pool.kv_split:
                        # V41_POOL_SPLIT=...,xrows: the reference is _index_rows' own (which also stages, as the
                        # step does below; the staging is cached for the selection)
                        ref = self._index_rows(layer, xrows["compressed"], attn.ccl)
                    else:
                        ref = fused_index_rows(
                            xrows["window"], xrows["compressed"], xrows["base"], xrows["stride"], xrows["users"]
                        )
                    sac_check("xrows", layer, xr_rows, ref)
                    ttnn.deallocate(ref)
        else:
            qr = ttnn.rms_norm(attn.ccl.tp_all_reduce(attn._dense(xq, "wq_a")), weight=attn.q_norm, epsilon=attn.eps)
            q = attn._dense(fp8_qdq(qr), "wq_b")  # [1, 1, ROWS, H/tp * head_dim]
            kv = ttnn.rms_norm(attn.ccl.tp_all_reduce(attn._dense(xq, "wkv")), weight=attn.kv_norm, epsilon=attn.eps)
        # the reference's QDQ values in bf16 rows, and the same values encoded in bfp8 rows (BFP8_ROWS)
        reference_values = kv_format in (MlaKvCacheFormat.BF16_RM, MlaKvCacheFormat.BFP8_ROWS)
        kv_tensor = pool.kv_tensor(layer)
        if kvw is None or kv16_scratch is not None:  # kvw16 checked: the baseline writes the pool
            kv = attn._rope(kv, cos, sin)
            rows = self._encode(fp8_qdq(kv) if reference_values else kv, kv_format)
            scatter_rows(
                rows,
                kv_tensor,
                self.inputs["ring"],
                dst_base=pool.ring_row(layer),
                stride=pool.slot_rows(layer),
                rows=self.users,
            )
            ttnn.deallocate(rows)
            if kv16_scratch is not None:
                ref = self._kv16_region(layer)
                sac_check("kvw16", layer, kv16_scratch, ref)
                ttnn.deallocate(ref)
                ttnn.deallocate(kv16_scratch)

        compressed = None
        if attn.ratio:
            ratio, src = attn.ratio, cfg.kv_source(layer)
            if attn.is_kv_source:
                latent = self._compress(attn.compressor, x, layer)
                c_rope = self.inputs["ropeg" if ratio == 2 else "ropec"]  # the group's first position
                ik = attn.index_keys
                keys_rm = None
                if "kr" in _ik.IXL and ik.qdq is fp4_ue8m0_qdq:
                    # V41_IXL=kr (the index-key chain): the keys'
                    # RoPE, FP4 QDQ and row-major rows as q_b's one program (one head of INDEX_HEAD_DIM)
                    kn = ttnn.rms_norm(
                        ttnn.linear(latent, ik.wk, compute_kernel_config=ik.compute_kernel_config),
                        weight=ik.k_norm, epsilon=ik.config.RMS_NORM_EPS,
                    )
                    if _ik.q_b_ok(kn, *c_rope, 1, ik.rope.rope_dim):
                        if layer not in _IXF_KR_SEEN:
                            _IXF_KR_SEEN.add(layer)
                            print(f"V41_IXL kr layer {layer}: the index keys' RoPE, QDQ and rows as one program")
                        # every tile row, as to_layout gives them: pp4_decode's key export copies the whole
                        # [1, 1, 32, 128] rows to the next stage (write_exporting), not the users' alone
                        keys_rm = _ik.q_b(
                            kn, *c_rope, ik.rope.trans_mat, 1, ik.rope.rope_dim, users=int(kn.shape[2])
                        )
                        if _ik.ixf_checking("kr", layer):
                            ref = ttnn.to_layout(ik.qdq(ik.rope(kn, *c_rope)), ttnn.ROW_MAJOR_LAYOUT)
                            _ik.ixf_check("kr", layer, keys_rm, ref)
                        keys = None
                    else:
                        keys = ik.qdq(ik.rope(kn, *c_rope))
                else:
                    keys = ik(latent, c_rope)
                comp_kv = attn._rope(latent, *c_rope)
                rows = self._encode(fp4_e4m3_qdq(comp_kv) if reference_values else comp_kv, kv_format)
                idx, n = self.inputs[f"comp{ratio}"], self.users
                if pool.kv_split:
                    # V41_POOL_SPLIT=kv: user i's row on its owner column's local slot (export_idx: the pp4 harness
                    # exports the step's rows on the step's own index)
                    cap = pool.slots[src].cap
                    if PS_OWNW:
                        # V41_POOL_SPLIT=...,ownw: scatter_rows keeps the owner's rows itself (own_tp)
                        say_once("ownw", "ownw: the compressed rows' writes filtered to their owner by scatter_rows")
                        ref = None
                        if ps_checking("ownw", src):
                            ref = ttnn.clone(pool.kv[src])
                            own = pool.split.own_writes(idx, cap)
                            scatter_rows(rows, ref, own, dst_base=pool.comp_row(src), stride=0, rows=n, export_idx=idx)
                            ttnn.deallocate(own)
                        scatter_rows(
                            rows, pool.kv[src], idx, dst_base=pool.comp_row(src), stride=cap, rows=n, export_idx=idx,
                            own_tp=pool.split.tp,
                        )
                        if ref is not None:
                            ps_check("ownw", src, pool.kv[src], ref)
                            ttnn.deallocate(ref)
                    else:
                        own = pool.split.own_writes(idx, cap)
                        scatter_rows(rows, pool.kv[src], own, dst_base=pool.comp_row(src), stride=0, rows=n, export_idx=idx)
                        ttnn.deallocate(own)
                else:
                    scatter_rows(
                        rows, pool.kv[src], idx, dst_base=pool.comp_row(src), stride=pool.slot_rows(layer), rows=n
                    )
                ttnn.deallocate(rows)
                keys = ttnn.to_layout(keys, ttnn.ROW_MAJOR_LAYOUT) if keys_rm is None else keys_rm
                pool.write_index_keys(src, keys, idx, stride=pool.slots[src].cap + 32, rows=n)
                ttnn.deallocate(keys)
            if attn.is_index_source and "c1" in selection:
                compressed, candidates = self._index_c1(
                    attn.indexer, x, qr, src, selection.get("candidates"), selection["c1"]
                )
                selection["topk"] = compressed
                if candidates is not None:
                    selection["candidates"] = candidates
            elif attn.is_index_source:
                compressed, candidates = self._index(attn.indexer, x, qr, src, masks, selection.get("candidates"))
                selection["topk"] = compressed
                if candidates is not None:
                    selection["candidates"] = candidates
            else:
                compressed = selection["topk"]
        if xr_rows is not None:
            assert compressed is selection["topk"], layer  # a plain layer: the selection SkQKV's rows were made from
            rows = xr_rows
            if pool.kv_split:  # V41_POOL_SPLIT=...,xrows: the rows the positions point at, staged before the attention
                self._kv_stage(self.config.kv_source(layer), compressed, attn.ccl)
        else:
            rows = self._index_rows(layer, compressed, attn.ccl)

        k_chunk = next(c for c in (128, 64, 32) if rows.shape[-1] % c == 0)
        if self.sdpa_local and self.tp > 1:
            # this chip's heads alone (padded with zero heads to sparse_sdpa's 32; their output rows are never read):
            # no all-gather of the queries, half the SDPA, no partition of the output; with
            # ``flash`` the live rows' keys split over the grid
            qh = q_heads(q, cos, sin, attn.trans_mat, attn.local_heads, attn.rope_dim, out_heads=attn.sdpa_heads)
            if q.memory_config().buffer_type == ttnn.BufferType.L1:
                ttnn.deallocate(q)  # l1q: q_heads was its last reader (in order on the queue); free the banks now
            if self.flash is not None and "flash_live" in selection:
                out = self.flash(
                    qh,
                    kv_tensor,
                    rows,
                    kv_format == MlaKvCacheFormat.SCALED_FP8,
                    attn.scale,
                    attn.sink_local,
                    live=selection["flash_live"],
                )
            else:
                out = ttnn.transformer.sparse_sdpa(
                    qh,
                    kv_tensor,
                    rows,
                    attn.head_dim,
                    kv_format=kv_format.sparse_sdpa_format,
                    scale=sdpa_scale(attn.scale, kv_format),
                    k_chunk_size=k_chunk,
                    attention_sink=attn.sink_local,
                )
            o_args = (cos, self._neg(rope_key, sin), attn.trans_mat, attn.o_groups // self.tp, attn.rope_dim)
            o = o_heads(
                out, *o_args, heads=attn.local_heads, memory_config=ttnn.L1_MEMORY_CONFIG if L1O else None
            )
            if L1O and sac_checking("l1o", layer):
                # l1o: o in L1 against o_heads' o in DRAM on the same rows
                ref = o_heads(out, *o_args, heads=attn.local_heads)
                sac_check("l1o", layer, o, ref)
                ttnn.deallocate(ref)
            y = _o_proj(attn, o)
            if L1O:
                ttnn.deallocate(o)  # SkOut was its last reader (in order on the queue)
            return y
        q = attn.ccl.tp_all_gather(q, dim=3)
        out = ttnn.transformer.sparse_sdpa(
            q_heads(q, cos, sin, attn.trans_mat, attn.heads, attn.rope_dim),
            kv_tensor,
            rows,
            attn.head_dim,
            kv_format=kv_format.sparse_sdpa_format,
            scale=sdpa_scale(attn.scale, kv_format),
            k_chunk_size=k_chunk,
            attention_sink=attn.sink,
        )
        out = o_heads(out, cos, self._neg(rope_key, sin), attn.trans_mat, attn.o_groups, attn.rope_dim)
        if self.tp > 1:
            out = ttnn.mesh_partition(out, dim=1, cluster_axis=TP_AXIS)
        return _o_proj(attn, out)

    def _neg(self, key: str, sin):
        """``-sin`` for ``o_heads``' inverse RoPE: one ``ttnn.neg`` a step per RoPE table under
        ``V41_DECODE_NEG_SIN=once`` (the same ``sin`` serves every layer of the step; 40 one-tile ops a step
        otherwise), one a layer otherwise."""
        if NEG_SIN != "once":
            return ttnn.neg(sin)
        out = self._neg_sin.get(key)
        if out is None:
            out = self._neg_sin[key] = ttnn.neg(sin)
        return out

    def _kv16_region(self, layer: int):
        """V41_SK_ATTN=...,kvw16's check: a copy of every user's ring region of ``layer``'s BF16_RM pool, user u's
        ``ring_slots`` rows from ``ring_row + u * slot_rows``, as ``[1, 1, users * ring_slots, 512]`` row-major DRAM."""
        pool = self.pool
        t, base, stride, n = pool.kv_tensor(layer), pool.ring_row(layer), pool.slot_rows(layer), pool.ring_slots
        w = int(t.shape[3])
        dram = ttnn.DRAM_MEMORY_CONFIG
        parts = [
            ttnn.slice(t, [0, 0, base + u * stride, 0], [1, 1, base + u * stride + n, w], memory_config=dram)
            for u in range(self.users)
        ]
        out = ttnn.concat(parts, dim=2, memory_config=dram)
        for x in parts:
            ttnn.deallocate(x)
        return out

    def _encode(self, rows, fmt: MlaKvCacheFormat):
        """Logical ``[1, 1, ROWS, 512]`` rows -> the row-major rows of ``fmt`` (as ``V41PrefillState._encode``)."""
        if fmt == MlaKvCacheFormat.BFP8_ROWS:
            return to_bfp8_rows(rows)
        rows = ttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT)
        if fmt == MlaKvCacheFormat.BF16_RM:
            return rows
        latent, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
            rows, round_scale_to_power_of_two=True
        )
        packed = ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(latent, scales)
        ttnn.deallocate(latent)
        ttnn.deallocate(scales)
        return packed

    def _compress(self, compressor, x, layer: int):
        """The reference ``Compressor`` for every row: ratio 1 the row's latent; ratio 2 the pool of the pool's
        carry (the previous step's projections) and this step's, the carry then replaced by this step's."""
        if compressor.ratio == 1:
            kv = compressor._project(x, compressor.wkv, ttnn.bfloat16)
            return ttnn.rms_norm(kv, weight=compressor.norm, epsilon=compressor.eps)
        xf = ttnn.typecast(x, ttnn.float32)
        if "kl" in _ik.IXL and compressor.ccl.tp > 1:
            # V41_IXL=kl: the two projections as one linear and one
            # all-reduce, the weights interleaved by TP slice so each column keeps its reduce-scatter owner
            wkg = _IXF_KL_W.get(layer)
            if wkg is None:
                wkg = _IXF_KL_W[layer] = _ik.kl_weight(compressor.wkv, compressor.wgate, compressor.ccl.tp)
                print(f"V41_IXL kl layer {layer}: wkv and wgate as one linear {tuple(wkg.shape)}")
            both = compressor._project(xf, wkg, ttnn.float32)
            kv, score = _ik.kl_split(both, compressor.ccl.tp)
            ttnn.deallocate(both)
            if _ik.ixf_checking("kl", f"{layer}-kv"):
                _ik.ixf_check("kl", f"{layer}-kv", kv, compressor._project(xf, compressor.wkv, ttnn.float32))
                _ik.ixf_check("kl", f"{layer}-score", score, compressor._project(xf, compressor.wgate, ttnn.float32))
        else:
            kv = compressor._project(xf, compressor.wkv, ttnn.float32)
            score = compressor._project(xf, compressor.wgate, ttnn.float32)
        k0, s0 = self.pool.carry[layer]
        if "kp" in _ik.IXL:
            # V41_IXL=kp: the pool and the carry's update as one
            # program
            ref = None
            if _ik.ixf_checking("kp", layer):
                m = ttnn.maximum(s0, score)
                e0, e1 = ttnn.exp(ttnn.subtract(s0, m)), ttnn.exp(ttnn.subtract(score, m))
                ref = ttnn.divide(ttnn.add(ttnn.multiply(k0, e0), ttnn.multiply(kv, e1)), ttnn.add(e0, e1))
            pooled = _ik.kp_pool(k0, s0, kv, score)
            if ref is not None:
                _ik.ixf_check("kp", layer, pooled, ref)
                _ik.ixf_check("kp", f"{layer}-k0", k0, kv)
                _ik.ixf_check("kp", f"{layer}-s0", s0, score)
            return ttnn.rms_norm(ttnn.typecast(pooled, ttnn.bfloat16), weight=compressor.norm, epsilon=compressor.eps)
        m = ttnn.maximum(s0, score)
        e0, e1 = ttnn.exp(ttnn.subtract(s0, m)), ttnn.exp(ttnn.subtract(score, m))
        pooled = ttnn.divide(ttnn.add(ttnn.multiply(k0, e0), ttnn.multiply(kv, e1)), ttnn.add(e0, e1))
        ttnn.copy(kv, k0)
        ttnn.copy(score, s0)
        return ttnn.rms_norm(ttnn.typecast(pooled, ttnn.bfloat16), weight=compressor.norm, epsilon=compressor.eps)

    def _index(self, indexer: TtV41Indexer, x, qr, source: int, masks, candidates: dict | None):
        """``_index_body``; with ``V41_IXL`` words beyond ``gather`` and ``V41_IXL_CHECK=<n>``, the first n calls
        (eager steps, before any capture) also run it with ``V41_IXL`` emptied and compare the two selections and
        published ids word for word."""
        out = self._index_body(indexer, x, qr, source, masks, candidates)
        if _ixl_index_checked[0] >= _ik.IXL_CHECK or not (_ik.IXL - {"gather"}):
            return out
        _ixl_index_checked[0] += 1
        from loguru import logger

        words = lambda a, b: [  # noqa: E731
            int((ttnn.to_torch(da).contiguous().view(-1) != ttnn.to_torch(db).contiguous().view(-1)).sum())
            for da, db in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b))
        ]
        saved = _ik.IXL
        _ik.IXL = frozenset()
        try:
            ref = self._index_body(indexer, x, qr, source, masks, candidates)
        finally:
            _ik.IXL = saved
        topk_w = words(out[0], ref[0])
        pub_w = []
        if out[1] is not None and ref[1] is not None:
            seen = set()
            for u in sorted(out[1]):
                a, b = out[1][u].ids, ref[1][u].ids
                if a is None or b is None or id(a) in seen:
                    continue
                seen.add(id(a))
                pub_w.append(words(a, b))
        logger.info(
            f"V41_IXL index check {_ixl_index_checked[0]} source {source} (V41_IXL {sorted(saved)}): top-k "
            f"{tuple(out[0].shape)} words differing per chip {topk_w}; published ids words differing {pub_w}"
        )
        return out

    def _index_body(self, indexer: TtV41Indexer, x, qr, source: int, masks, candidates: dict | None):
        """``_index_local``; under ``V41_POOL_SPLIT=index`` its column's selections gathered
        over the columns into the tile's (row u user u's on every column), the published blocks the column's own."""
        topk, published = self._index_local(indexer, x, qr, source, masks, candidates)
        split = self.pool.split
        if split is None:
            return topk, published
        out = split.gather_topk(topk, indexer.ccl, self.pad_topk, site=source)
        ttnn.deallocate(topk)
        return out, published

    def _split_pad(self, split):
        """The sentinel rows past a column's users (``V41_POOL_SPLIT=index``), allocated once."""
        if getattr(self, "_split_pad_rows", None) is None:
            self._split_pad_rows = self._replicated(
                torch.full((1, 1, ROWS - split.local_users, self.config.INDEX_TOPK), -1, dtype=torch.int32),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
            )
        return self._split_pad_rows

    def _index_local(self, indexer: TtV41Indexer, x, qr, source: int, masks, candidates: dict | None):
        """The indexer of every slot's user over its index keys -> (top-k rows ``[1, 1, ROWS, INDEX_TOPK]`` uint32
        row-major, row u slot u's selection (the pad rows all sentinels); the candidate source's published
        ``CandidateBlocks`` per user, else None). The selection is the prefill's (``TtV41Indexer.select``) with the
        tile's per-row pins (``DecodePins``): the candidate source publishes each user's candidate blocks (none
        below CANDIDATE_TOPK_BLOCKS blocks of capacity: every block is a candidate), and a candidate index source
        selects inside its user's published blocks (``candidates[u]``)."""
        cfg, pool = self.config, self.pool
        cap = pool.slots[source].cap
        assert (cap + 32) % 32 == 0, cap  # the score's width, a segment_max input
        pins = DecodePins(self.inputs[f"newest{cfg.compress_ratio(source)}"])
        cos, sin = self.inputs["ropec"]
        users, pad_rows = self.users, self.pad_topk
        split = pool.split
        if split is not None:
            # V41_POOL_SPLIT=index:
            # this column's users alone, against its own keys (local slot j = user j * tp + c)
            assert not self.single_query, "V41_POOL_SPLIT=index: the single-query scorer is not split"
            users, pad_rows = split.local_users, self._split_pad(split)
        # [users, 1, cap + 32, idim], tiled by every write: no conversion of the history; None if V41_POOL_DEAD=drop
        # dropped it (no dense scorer here: the candidate path below reads the block pages)
        k = pool.index_k.get(source)
        blocks_of = pool.index_k_blocks.get(source)
        in_blocks = (
            blocks_of is not None and candidates is not None and any(c.ids is not None for c in candidates.values())
        )
        single = self.single_query
        # V41_IXL=bq / w0 make the sq and cand paths' row-major query and
        # head weights directly, so which path this call takes is decided before the query is made. The two
        # predicates are the paths' own conditions below without the query's (the composite's query is always a tiled
        # bf16 interleaved tensor); with neither word they are not read and the code is the code of record.
        rows_cand = rows_sq = False
        # V41_POOL_SPLIT=index: the predicates are not read under the split (the column holds its own
        # users' candidates alone, and the split takes the tiled query: see below)
        if split is None and ("bq" in _ik.IXL or "w0" in _ik.IXL):
            rows_cand = (
                "cand" in _ik.IXL
                and CANDIDATE_BATCH
                and in_blocks
                and not single
                and all(candidates[u] is candidates[0] and candidates[u].ids is not None for u in range(self.users))
                and int(candidates[0].ids.shape[2]) >= self.users
            )
            rows_sq = (
                "sq" in _ik.IXL
                and "itopk" in SK_ATTN
                and self.index_bound == "all"
                and self.index_mask == "drop"
                and not single
                and not in_blocks
                and not indexer.is_candidate_source
                and not indexer.uses_candidates
                and k is not None  # V41_POOL_DEAD=drop: a dropped store takes no dense path
                and k.layout == ttnn.TILE_LAYOUT
                and (k.dtype == ttnn.bfloat16 or ("sq8" in _ik.IXL and k.dtype == ttnn.bfloat8_b))
            )
        # V41_IXL=sq20 (the regrouped class): the candidate source's batched score is sq_scores' one-row
        # score of each user's own query (as the dense sources' sq) in place of score_rr's 32 rows a user; the
        # conditions are the source-batch path's and its row score's below
        rows_sq20 = (
            "sq20" in _ik.IXL
            and "row" in _ik.IXL
            and SOURCE_BATCH
            and indexer.is_candidate_source
            and (cap + 32) // cfg.CANDIDATE_BLOCK_SIZE > cfg.CANDIDATE_TOPK_BLOCKS
            and cap + 32 > SUBSET_TOPK_MIN_WIDTH
            and not single
            and not in_blocks
            and self.index_bound == "all"
            and "imask" in SK_ATTN
            and "irows" in SK_ATTN
            and "iscore" in SK_ATTN
            and k is not None  # V41_POOL_DEAD=drop: a dropped store takes no dense path
            and k.layout == ttnn.TILE_LAYOUT
            and (k.dtype == ttnn.bfloat16 or ("sq8" in _ik.IXL and k.dtype == ttnn.bfloat8_b))
        )
        if split is not None:
            # V41_POOL_SPLIT=index on the fused query: bq / w0's row-major forms are made for
            # the tile's users; the split takes their tiled forms and the column's rows of them (own_query, exact),
            # so the paths below run on their own conditions with the tiled query
            rows_cand = rows_sq = rows_sq20 = False
        rows = rows_cand or rows_sq or rows_sq20
        q_rm_b = w_rm_b = None
        # V41_POOL_SPLIT=...,ownq: bq's writer and w0's pick write the column's
        # own rows, in place of own_query below (both or neither: V41_IXL_CHECK's emptied reference takes neither)
        own = (split.local_users, split.tp) if split is not None and OWNQ else None
        q_owned = w_owned = False
        q = ttnn.linear(fp8_qdq(qr), indexer.wq_b, compute_kernel_config=indexer.compute_kernel_config)
        if "bq" in _ik.IXL and _ik.q_b_ok(q, cos, sin, indexer.heads, indexer.rope.rope_dim):
            # V41_IXL=bq: heads, RoPE, FP4 QDQ (and q_rows on the sq and cand paths) as one program
            if source not in _IXF_BQ_SEEN:
                _IXF_BQ_SEEN.add(source)
                print(f"V41_IXL bq source {source}: the index query as one program ({'rows' if rows else 'tiles'})")
            ql = q
            if rows:
                q_rm_b, q = indexer.q_b(ql, cos, sin, users=self.users), None
            elif own is not None:
                q, q_owned = indexer.q_b(ql, cos, sin, own=own), True
                ql_own = ql
            else:
                q = indexer.q_b(ql, cos, sin)
            site = f"{source}-{'rows' if rows else 'tiles'}"
            if not q_owned and _ik.ixf_checking("bq", site):
                ref, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                    ql, num_heads=indexer.heads, num_kv_heads=0, transpose_k_heads=False
                )
                ref = indexer.qdq(indexer.rope(ref, cos, sin))
                _ik.ixf_check("bq", site, q_rm_b if rows else q, _ik.q_rows(ref, self.users) if rows else ref)
        else:
            q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                q, num_heads=indexer.heads, num_kv_heads=0, transpose_k_heads=False
            )
            q = indexer.qdq(indexer.rope(q, cos, sin))
        if "wred" in _ik.IXL:
            if "w0" in _ik.IXL and rows:
                # V41_IXL=w0: the pick writes the row-major weights the sq and cand paths read
                w_rm_b, w = indexer.w_all_reduce(ttnn.linear(x, indexer.weights_proj), rm=True), None
            elif own is not None and "w0" in _ik.IXL:
                w, w_owned = indexer.w_all_reduce(ttnn.linear(x, indexer.weights_proj), own=own), True
            else:
                w = indexer.w_all_reduce(ttnn.linear(x, indexer.weights_proj))
        else:
            w = indexer.ccl.tp_all_reduce(ttnn.linear(x, indexer.weights_proj))
        if q is None and not rows:  # pragma: no cover
            raise AssertionError("bq rows without a rows path")
        if split is not None:
            # every program below on the column's users' rows (row j user j * tp + c), its own keys and pins;
            # _index_body gathers the selections over the columns
            say_once(f"index{source}", f"index source {source}: {split.local_users} of {self.users} users a column")
            assert q_owned == w_owned, "V41_POOL_SPLIT=ownq: the query and the weights both owned or neither"
            if q_owned:
                if source not in _PS_OWNQ_SEEN:
                    _PS_OWNQ_SEEN.add(source)
                    print(f"V41_POOL_SPLIT ownq source {source}: bq and w0 write the column's own rows")
                if ps_checking("ownq", f"{source}-q"):  # the key ps_check counts (not source)
                    # the adapter path: the unowned query and weights, then own_query
                    q_ref, w_ref = split.own_query(
                        indexer.q_b(ql_own, cos, sin),
                        indexer.w_all_reduce(ttnn.linear(x, indexer.weights_proj)),
                    )
                    ps_check("ownq", f"{source}-q", q, q_ref)
                    ps_check("ownq", f"{source}-w", w, w_ref)
                    ttnn.deallocate(q_ref)
                    ttnn.deallocate(w_ref)
            else:
                q, w = split.own_query(q, w)
            pins = DecodePins(split.own_pins(pins.newest))
            masks = NoMasks()
        config = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=min(256, cap + 32), head_group_size=0)
        parts, published = [], {} if indexer.is_candidate_source else None
        if rows_cand or (
            "cand" in _ik.IXL
            and CANDIDATE_BATCH
            and in_blocks
            and not single
            and all(candidates[u] is candidates[0] and candidates[u].ids is not None for u in range(users))
            and int(candidates[0].ids.shape[2]) >= users
            and q.layout == ttnn.TILE_LAYOUT
            and q.dtype == ttnn.bfloat16
            and not q.memory_config().is_sharded()
        ):
            # V41_IXL=cand: the batched candidate selection below with each
            # user's rows addressed in place (no per-user copies), the tile's pad rows written by the id map
            if source not in _IXL_CAND_SEEN:
                _IXL_CAND_SEEN.add(source)
                print(f"V41_IXL cand source {source}: {users} users' candidate rows in place")
            topk = indexer.select_users_rows(
                q, w, blocks_of, pins.newest, candidates[0].ids, users, cap + 32, cfg.INDEX_TOPK, ROWS,
                q_rm=q_rm_b, w_rm=w_rm_b,
            )
            return topk, published
        q_rm, w_rm = indexer.decode_query(q, w) if in_blocks or single else (None, None)
        batched = None
        if (
            CANDIDATE_BATCH
            and in_blocks
            and not single
            and all(candidates[u].ids is not None for u in range(users))
        ):
            # V41_DECODE_CANDIDATE_BATCH=users: every user's candidate rows in one scorer call and one top-k (package
            # C4), each user's selection the per-user call's bit for bit
            batched = indexer.select_users_in_blocks(
                q_rm,
                w_rm,
                blocks_of,
                pins.newest,
                [candidates[u].ids for u in range(users)],
                users,
                cap,
                cap + 32,
                cfg.INDEX_TOPK,
            )
        bound = self.index_bound in ("topk", "score", "all")
        score_bound = self.index_bound == "all" or (self.index_bound == "score" and not indexer.is_candidate_source)
        in_superblocks = (
            indexer.is_candidate_source and (cap + 32) // cfg.CANDIDATE_BLOCK_SIZE > cfg.CANDIDATE_TOPK_BLOCKS
        )
        # past SUBSET_TOPK_MIN_WIDTH the candidate source's top-k runs in its published blocks, unbounded; below it the
        # dense top-k takes the user's own bound (``length``), which one call for every user cannot carry
        if SOURCE_BATCH and in_superblocks and cap + 32 > SUBSET_TOPK_MIN_WIDTH and not single and not in_blocks:
            # V41_DECODE_SOURCE_BATCH=users:
            # the candidate source's selection once for the tile's users instead of once a user. Each user's score is
            # the per-user call's (all 32 tile rows against user u's keys); its row u is gathered into row u of one
            # 32-row score (rows past the users zero), which is masked and selected by the same programs on the same
            # shapes as a per-user call, every one of them row by row: row u of the selection and of the published
            # ids is the per-user call's row u, bit for bit
            scores = []
            # V41_IXL=row: every user's row into one [users, W] score
            shared = sb_max = None
            if rows_sq20:
                # V41_IXL=sq20 (the regrouped-sums class): the
                # [users, W] score score_rr's rows write, as sq_scores writes it for the dense sources (each user's
                # own query, its key tiles past the pin unwritten), read by the same selection
                if source not in _IXF_SQ20_SEEN:
                    _IXF_SQ20_SEEN.add(source)
                    print(f"V41_IXL sq20 source {source}: {users} users' one-row scores (sq_scores)")
                q_rm = _ik.q_rows(q, users) if q_rm_b is None else q_rm_b
                w_rm = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT) if w_rm_b is None else w_rm_b
                if "lm" in _ik.IXL:
                    # V41_IXL=lm: the superblock maxima by the same program
                    shared, sb_max = _ik.sq_scores(q_rm, w_rm, k, pins.newest, users, maxima=True)
                else:
                    shared = _ik.sq_scores(q_rm, w_rm, k, pins.newest, users)
                ttnn.deallocate(q_rm)
                ttnn.deallocate(w_rm)
                scores = [shared] * users
            elif (
                "row" in _ik.IXL and bound and score_bound and "imask" in SK_ATTN and "irows" in SK_ATTN
                and _ska_rr_ok(q, k, {"b": 1})
            ):
                shared = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, users, cap + 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, q.device(),
                    q.memory_config(),
                )
            for u in range(0 if rows_sq20 else users):
                length = ttnn.slice(pins.newest, [0, 0, 0, u], [1, 1, 1, u + 1]) if bound else None
                bounded_score = {"kv_len_tensor": length, "kv_len_offset": 1} if score_bound else {}
                sc = _ska_score(q, k, w, cap, u, config, bounded_score, source, out=shared, row=None if shared is None else u)
                scores.append(sc if shared is None else shared)
            imask = "imask" in SK_ATTN and score_bound
            if imask and source not in _SKA_IMASK_SEEN:
                _SKA_IMASK_SEEN.add(source)
                print(f"V41_SK_ATTN imask source {source}: the batched selection without the additive mask")
            mask = None if imask else masks[cfg.compress_ratio(source)]
            # V41_SK_ATTN=...,irows: the selection on the live users'
            # rows alone, not 32 rows of which 32 - users are idle copies (each program row-local: bit for bit)
            irows = "irows" in SK_ATTN and imask
            if irows and source not in _SKA_IROWS_SEEN:
                _SKA_IROWS_SEEN.add(source)
                print(f"V41_SK_ATTN irows source {source}: the selection on {users} live rows")
            # V41_IXL=ls: the pad rows by the id map
            ls = "ls" in _ik.IXL and irows and users < ROWS
            topk, blocks = select_source_users(
                indexer, scores, mask, pins, cfg.INDEX_TOPK, score_bound, imask, live_only=irows,
                rows_out=ROWS if ls else None, sb_max=sb_max,
            )
            for u in range(users):
                published[u] = blocks
            if ls and topk.shape[2] == ROWS:
                return topk, published
            if users < ROWS:
                mine = ttnn.slice(topk, [0, 0, 0, 0], [1, 1, users, topk.shape[3]])
                return ttnn.concat([mine, pad_rows], dim=2), published
            return topk, published
        # V41_SK_ATTN=...,itopk: a dense source's bounded, unmasked
        # selections in ONE top-k program (tt/v41/ska_index.py topk_rows): row u of user u's score under user u's
        # bound, each row the per-user call's row u bit for bit by construction
        row_scores, row_lengths = [], []
        if rows_sq or (
            "sq" in _ik.IXL
            and "itopk" in SK_ATTN
            and self.index_bound == "all"
            and self.index_mask == "drop"
            and not single
            and not in_blocks
            and batched is None
            and not indexer.is_candidate_source
            and not indexer.uses_candidates
            and q.layout == ttnn.TILE_LAYOUT
            and q.dtype == ttnn.bfloat16
            and k is not None  # V41_POOL_DEAD=drop: a dropped store takes no dense path
            and k.layout == ttnn.TILE_LAYOUT
            and (k.dtype == ttnn.bfloat16 or ("sq8" in _ik.IXL and k.dtype == ttnn.bfloat8_b))
        ):
            # V41_IXL=sq (the regrouped-sums class):
            # each user's bounded score of its own query alone (sq_scores), then itopk's one top-k program
            if source not in _IXL_SQ_SEEN:
                _IXL_SQ_SEEN.add(source)
                keys = " from bfp8 keys (sq8)" if k.dtype == ttnn.bfloat8_b else ""
                print(f"V41_IXL sq source {source}: {users} users' one-row scores{keys}")
            q_rm = _ik.q_rows(q, users) if q_rm_b is None else q_rm_b
            w_rm = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT) if w_rm_b is None else w_rm_b
            if "topk" in _ik.IXL:
                # V41_IXL=topk (the reordered class): the bounded top-512 in
                # two stages over the grid, the tile's pad rows written as the sentinel
                topk = _ik.sq_topk(q_rm, w_rm, k, pins.newest, users, cfg.INDEX_TOPK, ROWS)
                ttnn.deallocate(q_rm)
                ttnn.deallocate(w_rm)
                return topk, published
            sc = _ik.sq_scores(q_rm, w_rm, k, pins.newest, users)
            ttnn.deallocate(q_rm)
            ttnn.deallocate(w_rm)
            lengths = [ttnn.slice(pins.newest, [0, 0, 0, u], [1, 1, 1, u + 1]) for u in range(users)]
            parts.append(topk_rows([sc] * users, lengths, cfg.INDEX_TOPK, _SKA_INDEX_ORDER))
            ttnn.deallocate(sc)
            if users < ROWS:
                parts.append(pad_rows)
            return ttnn.concat(parts, dim=2), published
        # V41_IXL=row: a dense source's itopk scores write row u of one
        # [users, W] score (score_rr ``row``), which topk_rows reads at row u as it reads row u of user u's own score
        row_shared = None
        if (
            "row" in _ik.IXL
            and "itopk" in SK_ATTN
            and self.index_bound == "all"
            and self.index_mask == "drop"
            and not single
            and not in_blocks
            and batched is None
            and not indexer.is_candidate_source
            and not indexer.uses_candidates
            and _ska_rr_ok(q, k, {"b": 1})
        ):
            row_shared = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, users, cap + 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, q.device(),
                q.memory_config(),
            )
        for u in range(users):
            if batched is not None:
                parts.append(batched[u])
                continue
            # Row u is the user's; the other rows' selections (and pins) are other users' queries against this
            # user's keys, discarded
            mine = candidates[u] if candidates is not None else None
            if single:
                # the user's own pin page [1, 1, 1, 1]: the split selection pins by it, the candidate scorer bounds
                pin_u = ttnn.slice(pins.newest, [0, 0, 0, u], [1, 1, 1, u + 1])
            if in_blocks and mine.ids is not None:
                # a candidate index source over published blocks: score the user's candidate rows only, from the
                # pool's block pages (the kernel masks the rows past the user's pin)
                base = u * (cap + 32) // cfg.CANDIDATE_BLOCK_SIZE
                topk = indexer.select_user_in_blocks(
                    q_rm, w_rm, blocks_of, pin_u if single else pins.newest, mine.ids, u, cap, base, cfg.INDEX_TOPK
                )
                parts.append(topk)
                continue
            if single:
                # the single-query scorer: the user's query row against the visible prefix of its tiled keys, the
                # bound read from the newest page on device, -inf past it (the mask's value), the keys split over
                # the rows of the split layout (one core each); the selection merges the rows' top-k
                score = range_scores(q_rm, w_rm, k, pins.newest, u, cap + 32)
                topk, blocks = indexer.select_split(score, pin_u, cap + 32, cfg.INDEX_TOPK, mine)
                if published is not None:
                    published[u] = blocks
                parts.append(topk)
                continue
            # V41_DECODE_INDEX_BOUND: the user's visible prefix (newest + 1 columns), read on device: ``topk`` bounds
            # the top-k to it, ``score`` also the score (``kv_len_tensor``: the bands past it are not scored and their
            # columns not written, which only the bounded top-k may then follow; so not the candidate source, whose
            # block selection reads the whole row)
            bound = self.index_bound in ("topk", "score", "all")
            length = ttnn.slice(pins.newest, [0, 0, 0, u], [1, 1, 1, u + 1]) if bound else None
            # the candidate source selects through its published blocks (two-level superblocks) past
            # CANDIDATE_TOPK_BLOCKS blocks of slot; below that it selects densely like any source
            in_superblocks = (
                indexer.is_candidate_source and (cap + 32) // cfg.CANDIDATE_BLOCK_SIZE > cfg.CANDIDATE_TOPK_BLOCKS
            )
            score_bound = self.index_bound == "all" or (self.index_bound == "score" and not indexer.is_candidate_source)
            bounded_score = {"kv_len_tensor": length, "kv_len_offset": 1} if score_bound else {}
            seg_bound = score_bound and in_superblocks
            unmasked = score_bound and not in_superblocks and self.index_mask == "drop"
            # every row sees every key (the causal window starts past the slot's rows); the mask then hides the
            # rows past each user's visible count, and the pad tile
            if row_shared is not None:
                assert unmasked and length is not None, (unmasked, length)
                _ska_score(q, k, w, cap, u, config, bounded_score, source, out=row_shared, row=u)
                score = row_shared
            else:
                score = _ska_score(q, k, w, cap, u, config, bounded_score, source)
            if not unmasked:
                mask = masks[cfg.compress_ratio(source)]
                score = ttnn.to_layout(ttnn.add(ttnn.to_layout(score, ttnn.TILE_LAYOUT), mask), ttnn.ROW_MAJOR_LAYOUT)
            if (
                "itopk" in SK_ATTN
                and unmasked
                and length is not None
                and not indexer.is_candidate_source
                and not indexer.uses_candidates
            ):
                row_scores.append(score)
                row_lengths.append(length)
                continue
            topk, blocks = indexer.select(score, pins, 0, cfg.INDEX_TOPK, mine, length=length, seg_bound=seg_bound)
            if published is not None:
                published[u] = blocks
            parts.append(ttnn.slice(topk, [0, 0, u, 0], [1, 1, u + 1, topk.shape[3]]))
        if row_scores:
            assert not parts and len(row_scores) == users, (len(parts), len(row_scores))
            if source not in _SKA_ITOPK_SEEN:
                _SKA_ITOPK_SEEN.add(source)
                print(f"V41_SK_ATTN itopk source {source}: {users} users in one top-k program")
            parts.append(topk_rows(row_scores, row_lengths, cfg.INDEX_TOPK, _SKA_INDEX_ORDER))
            for i, s in enumerate(row_scores):
                if all(s is not t for t in row_scores[:i]):
                    ttnn.deallocate(s)
        if users < ROWS:
            parts.append(pad_rows)
        return ttnn.concat(parts, dim=2), published

    def _index_c1(self, indexer: TtV41Indexer, x, qr, source: int, candidates: CandidateBlocks | None, sel_all):
        """``_index`` for the c1 capture (``V41_DECODE_C1_INDEX=1``): the live user's selection alone, the user read
        on device from the step's ``c1usr`` page (``range_scores(dyn=True)``, ``select_live_in_blocks``), placed into
        its row of the tile by the ``c1put`` page (``c1_place``; the other rows sentinels) -> (the top-k tile
        ``[1, 1, ROWS, INDEX_TOPK]`` uint32 row-major, the candidate source's published ``CandidateBlocks`` of the
        live user or None). ``sel_all``: the one-hot that repeats the live row over the tile (``c1all``)."""
        cfg, pool = self.config, self.pool
        assert pool.split is None, "V41_POOL_SPLIT=index: the c1 capture is not split"
        cap = pool.slots[source].cap
        ratio = cfg.compress_ratio(source)
        usr, pin_n = self.inputs[f"c1usr{ratio}"], self.inputs[f"c1pin{ratio}"]
        cos, sin = self.inputs["ropec"]
        q = ttnn.linear(fp8_qdq(qr), indexer.wq_b, compute_kernel_config=indexer.compute_kernel_config)
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            q, num_heads=indexer.heads, num_kv_heads=0, transpose_k_heads=False
        )
        q = indexer.qdq(indexer.rope(q, cos, sin))
        w = indexer.ccl.tp_all_reduce(ttnn.linear(x, indexer.weights_proj))
        blocks_of = pool.index_k_blocks.get(source)
        if blocks_of is not None and candidates is not None and candidates.ids is not None:
            # a candidate index source over the live user's published blocks: its query and head weights in every
            # row of the tile by the one-hot matmul (exact: one 1.0 a row), the scorer's per-row pin page the
            # ``c1pin`` row, its block 0 read by the scorer from ``c1usr``
            q_n = ttnn.to_layout(
                ttnn.matmul(sel_all, ttnn.experimental.nlp_concat_heads(q), compute_kernel_config=_C1_HIFI4),
                ttnn.ROW_MAJOR_LAYOUT,
            )
            w_n = ttnn.to_layout(ttnn.matmul(sel_all, w, compute_kernel_config=_C1_HIFI4), ttnn.ROW_MAJOR_LAYOUT)
            topk = indexer.select_live_in_blocks(
                q_n, w_n, blocks_of, pin_n, candidates.ids, usr, cap + 32, cfg.INDEX_TOPK
            )
            published = None
        else:
            q_rm, w_rm = indexer.decode_query(q, w)
            score = range_scores(q_rm, w_rm, pool.index_k[source], usr, 0, cap + 32, dyn=True)
            pin_u = ttnn.slice(usr, [0, 0, 0, 2], [1, 1, 1, 3])
            topk, published = indexer.select_split(score, pin_u, cap + 32, cfg.INDEX_TOPK, candidates)
        return c1_place(topk, self.inputs["c1put"]), published

    def _kv_stage(self, src: int, compressed, ccl):
        """``V41_POOL_SPLIT=index,kv``: the selection ``compressed``'s rows of source ``src`` staged, once a selection
        (the last staged selection a source kept with its positions; a new selection object stages again) ->
        ``(compressed, positions or None)``."""
        staged = getattr(self, "_kv_staged", None)
        if staged is None:
            staged = self._kv_staged = {}
        hit = staged.get(src)
        if hit is None or hit[0] is not compressed:
            say_once(f"kv{src}", f"kv source {src}: the selection's rows staged from the owner columns")
            hit = staged[src] = (compressed, stage_rows(self.pool, src, compressed, ccl, copy_pages))
        return hit

    def _index_rows(self, layer: int, compressed, ccl=None):
        """``sparse_sdpa`` index rows ``[1, 1, ROWS, K]`` uint32 row-major: the layer's window ring, then the selected
        compressed rows of each row's user (offset to its slot) with their sentinel tail."""
        pool = self.pool
        window = pool.window_rows(layer)
        if compressed is None:
            return window
        src = self.config.kv_source(layer)
        if pool.kv_split:
            # V41_POOL_SPLIT=index,kv: the selection's rows staged once a step and source
            # (pool_split.stage_rows), the index rows pointing into the staging region
            assert INDEX_ROWS == "fused" and _fusable(layer, window, compressed), "V41_POOL_SPLIT=kv: fused index rows"
            hit = self._kv_stage(src, compressed, ccl)
            if hit[1] is None:  # V41_POOL_SPLIT=...,pos: the positions in the one program
                return fused_index_rows(window, compressed, pool.staging_row(src), pool.topk, pool.users, positional=True)
            return fused_index_rows(window, hit[1], pool.staging_row(src), pool.topk, pool.users)
        if INDEX_ROWS == "fused" and _fusable(layer, window, compressed):
            # one data-movement program for the eight below (tt/v41/index_rows.py; bit-identical integer moves)
            return fused_index_rows(window, compressed, pool.comp_row(src), pool.slots[src].rows, pool.users)
        comp = ttnn.typecast(ttnn.to_layout(compressed, ttnn.TILE_LAYOUT), ttnn.int32)
        comp = ttnn.where(ttnn.eq(comp, -1), -1, ttnn.add(comp, pool.user_offsets(src)))
        comp = ttnn.to_layout(ttnn.typecast(comp, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
        rows = ttnn.concat([window, comp], dim=-1)
        assert rows.shape[3] % TOPK_ALIGN == 0, tuple(rows.shape)
        return rows
