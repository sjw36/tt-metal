# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 token embedding and output head (bead F1).

Reference (``inference/model.py``): ``ParallelEmbedding`` (plain row lookup; the reference shards the
vocabulary over ranks, which does not change the values), and after the last block
``head(norm(hc_pre(h, pre_mix)))``: ``RMSNorm(dim, norm_eps)`` then ``ParallelHead``, whose weight is the
bf16 checkpoint tensor held in fp32 and which returns fp32 logits of the **last position only**.

Device mapping:

* :class:`TtV41Embedding` -- the in-tree ``TtParallelEmbedding`` (bf16 table, hidden dim sharded over TP,
  replicated over SP): its output is already the block layout ``[1, 1, S/sp, hidden/tp]``, so no
  collective is needed; the lookup is exact.
* :class:`TtV41Head` -- takes the collapsed final hidden ``[1, 1, S/sp, hidden/tp]`` (F8 owns the collapse),
  narrows it to the tile holding the requested row, applies the distributed RMSNorm (eps from the config)
  and the in-tree ``TtLMHead`` column-parallel over the vocabulary (the reference's split): bf16 weights
  (exact), fp32 activations, HiFi4 with fp32 accumulation, fp32 logits.

``V41_LMH=8``:
the decode step's projection (:meth:`TtV41Head.decode_logits`) split 8 ways over the stage
instead of 4. Both SP rows of a stage hold the same 32,320-column shard today and each projects its own rank's tile;
with the word, chip (r, c) holds vocabulary block ``2c + r`` (16,160 columns, half the bytes), the ranks' x tiles
are gathered over SP (64 rows, rank order), each chip projects both ranks' rows on its block, and one all-to-all
over SP (rows split to the ranks, columns joined in rank order) hands every chip today's ``[1, 1, 32, 32,320]``
fp32 tile, bit for bit (each column's dot product is the same program's; the probe compared every word). The
4-way weight stays for :meth:`forward` (prefill, ``rows_to_host``); the 8-way one is a second weight (+165.5 MB a
chip). Unset or ``4``: the code as it was, no second weight. ``V41_LMH_CHECK=1``: on every eager decode step the
4-way head is also run and both tiles read and compared on every chip (``V41_LMH check`` lines).
"""

import os

import torch

from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.mla.utils import global_to_local_token_id
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_lm_head import TtLMHead
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.demos.deepseek_v3_d_p.tt.v41.ccl import fabric_num_links

TP_AXIS, SP_AXIS = 1, 0

LMH = os.environ.get("V41_LMH", "4") or "4"
assert LMH in ("4", "8"), f"V41_LMH={LMH}: 4 (the baseline) or 8 (the decode projection split over the stage)"
LMH_CHECK = os.environ.get("V41_LMH_CHECK", "0") == "1"
assert not (LMH_CHECK and LMH != "8"), "V41_LMH_CHECK=1 needs V41_LMH=8"
assert LMH != "8" or int(os.environ.get("TT_V41_PP4_SPEC_K", "0") or 0) == 0, "V41_LMH=8: not on the speculative round"

HEAD_COMPUTE_CONFIG = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)


class TtV41Embedding(LightweightModule):
    def __init__(self, mesh_device, config, weight: torch.Tensor):
        """``weight``: the bf16 ``embed.weight`` ``[vocab, hidden]``."""
        self.embedding = TtParallelEmbedding(
            mesh_device,
            vocab_size=config.VOCAB_SIZE,
            emb_dim=config.EMB_SIZE,
            torch_weight=weight,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            dtype=ttnn.bfloat16,
        )

    def forward(self, token_ids: ttnn.Tensor) -> ttnn.Tensor:
        """token_ids ``[1, 1, S/sp]`` uint32 (SP-sharded, replicated over TP) -> ``[1, 1, S/sp, hidden/tp]`` bf16."""
        out = self.embedding(token_ids)  # [1, S/sp, hidden/tp]
        return ttnn.reshape(out, (1, 1, out.shape[-2], out.shape[-1]))


class TtV41Head(LightweightModule):
    def __init__(
        self,
        mesh_device,
        config,
        norm_weight: torch.Tensor,
        head_weight: torch.Tensor,
    ):
        """``norm_weight``: ``norm.weight`` ``[hidden]``; ``head_weight``: bf16 ``head.weight`` ``[vocab, hidden]``."""
        self.mesh_device = mesh_device
        self.sp = mesh_device.shape[SP_AXIS]
        self.tp = mesh_device.shape[TP_AXIS]
        topology = per_axis_topology()[TP_AXIS]  # both collectives run on the TP axis
        self.norm = TtDistributedRmsNorm(
            mesh_device=mesh_device,
            emb_dim=config.EMB_SIZE,
            torch_weight=norm_weight,
            epsilon=config.RMS_NORM_EPS,
            cluster_axis=TP_AXIS,
            num_links=fabric_num_links(),
            topology=topology,
        )
        self.head = TtLMHead(
            mesh_device,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            emb_dim=config.EMB_SIZE,
            vocab_size=config.VOCAB_SIZE,
            torch_weight=head_weight,
            num_links=fabric_num_links(),
            topology=topology,
            weights_dtype=ttnn.bfloat16,
            compute_kernel_config=HEAD_COMPUTE_CONFIG,
            is_balanced=False,
            is_column_parallel=True,
        )
        self.w8 = None
        if LMH == "8":
            self.w8 = self._split_weight(head_weight, config)

    def _split_weight(self, head_weight: torch.Tensor, config) -> ttnn.Tensor:
        """The 8-way weight: chip (r, c) holds the ``[hidden, vocab / (sp * tp)]`` block ``c * sp + r`` of the
        ``[hidden, vocab]`` weight, so column c's two blocks side by side are its 4-way shard."""
        sp, tp, d, vocab = self.sp, self.tp, config.EMB_SIZE, config.VOCAB_SIZE
        assert head_weight.shape == (vocab, d), (tuple(head_weight.shape), vocab, d)
        assert vocab % (sp * tp * ttnn.TILE_SIZE) == 0, (vocab, sp, tp)
        width = vocab // (sp * tp)
        host = head_weight.T.contiguous().view(d, tp, sp, width).permute(2, 0, 1, 3).reshape(sp, 1, d, tp * width)
        w8 = ttnn.from_torch(
            host.contiguous(),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, (sp, tp), dims=(0, 3)),
        )
        assert tuple(w8.shape) == (1, 1, d, width), (tuple(w8.shape), d, width)
        logger.info(f"V41_LMH 8: the decode head's 8-way weight {list(w8.shape)} a chip (block c * {sp} + r)")
        return w8

    def decode_logits(self, h: ttnn.Tensor, check: bool = False) -> ttnn.Tensor:
        """The decode step's logits: ``self(h, 0)``'s tile (``h`` one 32-row tile a chip, row u user u of the chip's
        rank) -> ``[1, 1, 32, vocab/tp]`` fp32 per chip. ``V41_LMH=8``: the projection split over the stage, the
        same tile bit for bit; ``check`` (an eager step, with ``V41_LMH_CHECK=1``): the 4-way tile also made and
        both compared on the host."""
        if self.w8 is None:
            return self(h, 0)[0]
        assert h.shape[-2] == ttnn.TILE_SIZE, f"decode_logits: one tile a chip, not {h.shape}"
        x = ttnn.typecast(self.norm(h), ttnn.float32)
        x = ttnn.all_gather(  # the TP gather, as TtLMHead.forward's
            x, dim=-1, cluster_axis=TP_AXIS, num_links=self.head.num_links, topology=self.head.topology
        )
        xs = ttnn.all_gather(  # both ranks' rows, in rank order
            x, dim=2, cluster_axis=SP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG, num_links=fabric_num_links()
        )
        ttnn.deallocate(x)
        part = ttnn.matmul(xs, self.w8, compute_kernel_config=HEAD_COMPUTE_CONFIG)  # [1, 1, 64, vocab / 8]
        ttnn.deallocate(xs)
        logits = ttnn.experimental.all_to_all_async_generic(  # rank r's rows; columns joined in rank order
            part,
            in_dim=3,
            out_dim=2,
            num_links=fabric_num_links(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=per_axis_topology()[SP_AXIS],
            cluster_axis=SP_AXIS,
        )
        ttnn.deallocate(part)
        if check and LMH_CHECK:
            self._check(h, logits)
        return logits

    def _check(self, h: ttnn.Tensor, logits: ttnn.Tensor) -> None:
        """``V41_LMH_CHECK=1``: the 4-way tile of ``h`` against ``logits``, every chip, every row, bit for bit."""
        want, _ = self(h, 0)
        ttnn.synchronize_device(self.mesh_device)
        differ, words = 0, 0
        for a, b in zip(ttnn.get_device_tensors(logits), ttnn.get_device_tensors(want)):
            ta, tb = ttnn.to_torch(a).contiguous(), ttnn.to_torch(b).contiguous()
            assert ta.shape == tb.shape, (ta.shape, tb.shape)
            differ += int((ta.view(torch.int32) != tb.view(torch.int32)).sum())
            words += ta.numel()
        ttnn.deallocate(want)
        self.checks = getattr(self, "checks", 0) + 1
        logger.info(f"V41_LMH check {self.checks}: {differ} of {words} words differ (8-way tile vs 4-way, every chip)")
        assert differ == 0, f"V41_LMH check: {differ} of {words} words differ"

    def forward(self, h: ttnn.Tensor, row: int) -> tuple[ttnn.Tensor, tuple[int, int]]:
        """h ``[1, 1, S/sp, hidden/tp]`` (sequence contiguous over SP), ``row``: the row to project (the last
        real token) -> (logits ``[1, 1, 32, vocab/tp]`` fp32 per chip, (sp_row, offset)): the requested
        row's logits sit at ``offset`` of the tile on mesh row ``sp_row``; see :meth:`logits_to_host`."""
        rows_per_chip = h.shape[-2]
        sp_row, local = global_to_local_token_id(row, self.sp, rows_per_chip * self.sp, is_balanced=False)
        tile_start = local // ttnn.TILE_SIZE * ttnn.TILE_SIZE
        x = ttnn.narrow(h, dim=-2, start=tile_start, length=ttnn.TILE_SIZE)
        x = ttnn.typecast(self.norm(x), ttnn.float32)
        # x now holds one tile per chip; address the row inside it (sequential SP layout of 32-row shards)
        logits, _ = self.head(x, sp_row * ttnn.TILE_SIZE + local - tile_start)
        return logits, (sp_row, local - tile_start)

    def logits_to_host(self, logits: ttnn.Tensor, position: tuple[int, int]) -> torch.Tensor:
        """The requested row's fp32 logits ``[vocab]``: vocab shards of mesh row ``sp_row`` concatenated."""
        sp_row, offset = position
        return self._tile_to_host(logits, sp_row)[offset]

    def rows_to_host(self, h: ttnn.Tensor, rows: list[int]) -> torch.Tensor:
        """fp32 logits ``[len(rows), vocab]`` of rows ``rows`` of ``h`` (as :meth:`forward`), one projection per
        distinct 32-row tile."""
        found = {}
        for row in rows:
            if row in found:
                continue
            logits, (sp_row, offset) = self(h, row)
            tile, first = self._tile_to_host(logits, sp_row), row - offset  # a tile never spans chips
            found |= {r: tile[r - first] for r in rows if first <= r < first + ttnn.TILE_SIZE}
        return torch.stack([found[r] for r in rows])

    def scored_rows(self, logits: ttnn.Tensor, first: int, count: int) -> ttnn.Tensor:
        """Rows ``first .. first + count`` of :meth:`forward`'s logits tile, the tile itself when all 32 are scored,
        else row major ``[1, 1, count, vocab/tp]`` (consumes ``logits``). The device untilize is exact; the host
        then reads ``count`` rows instead of 32 (generation scores one row: the 16.5 MB tile readback took 5-42 ms of
        host time per request, one row about 0.5 ms)."""
        if count == ttnn.TILE_SIZE:
            return logits
        rows = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        out = ttnn.slice(rows, [0, 0, first, 0], [1, 1, first + count, rows.shape[-1]])
        ttnn.deallocate(rows)
        return out

    def _tile_to_host(self, logits: ttnn.Tensor, sp_row: int) -> torch.Tensor:
        """The fp32 logits ``[rows, vocab]`` of mesh row ``sp_row``'s logits (a tile, or :meth:`scored_rows`): its
        vocab shards concatenated."""
        shards = ttnn.get_device_tensors(logits)
        pieces = [ttnn.to_torch(shards[sp_row * self.tp + j]) for j in range(self.tp)]
        return torch.cat(pieces, dim=-1).reshape(-1, pieces[0].shape[-1] * self.tp).float()
