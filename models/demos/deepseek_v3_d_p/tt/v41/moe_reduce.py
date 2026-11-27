# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The decode MoE's reduce (the combine output's weighted top-k sum, then the TP reduce-scatter) with two switches
on the decode step:

* ``V41_DECODE_PCR_SPLIT=<n>`` (default 1): ``post_combine_reduce`` with ``emb_split=n``. The stock op takes the
  decode MoE's 64-row tile as two 32-token chunks on two cores (~158 us a call, the stage profile
  at bfp4); with ``n`` = 5 each chunk's 5,120 columns go to five cores, 1,024 each, ten cores in all. Every element
  is the same multiply and L1 accumulation in the same expert order on whichever core takes it, so the sum is
  bit-identical by construction (tt-metal's program factory, ``emb_split``).
* ``V41_DECODE_MOE_RS=minimal`` (default ``legacy``): the TP reduce-scatter on ``V41Collectives.tp_reduce_scatter``
  (``reduce_scatter_minimal_async`` on the model's resident semaphores, the step's other TP reduce-scatters, ~34 us
  on this shape) instead of the legacy ``ttnn.reduce_scatter`` (~218 us): the reduce-scatter half of
  ``V41_DECODE_TAIL``'s ``V41_DECODE_TAIL_RS=minimal``, without its tail kernel, so it composes with the expert
  replication. Whether the two programs add the four TP partials in the same order -- whether the step's logits
  are bit-identical -- is the harness's dump comparison; the switch is kept only if they are.

With both at their defaults :func:`install_decode_moe_reduce` installs nothing and the stock module runs."""

import os

import ttnn

PCR_SPLIT = int(os.environ.get("V41_DECODE_PCR_SPLIT", "1"))
assert PCR_SPLIT >= 1, PCR_SPLIT
# post_combine_reduce's read_batch, a token's
# top-k rows and weights read as one batch and waited on once (the op was read-latency bound: ~0.7 us a serial read)
PCR_BATCH = int(os.environ.get("V41_DECODE_PCR_BATCH", "0"))
assert PCR_BATCH in (0, 1), PCR_BATCH
MOE_RS = os.environ.get("V41_DECODE_MOE_RS", "legacy")
assert MOE_RS in ("legacy", "minimal"), MOE_RS


class DecodeMoeReduce:
    """``TtReduceModule.forward`` with ``post_combine_reduce``'s ``emb_split`` and the reduce-scatter's program as
    switched; every other attribute delegated to the stock module."""

    def __init__(self, reduce, ccl):
        self._reduce = reduce
        self._ccl = ccl
        assert MOE_RS == "legacy" or ccl is not None, "V41_DECODE_MOE_RS=minimal needs the collectives"

    def __getattr__(self, name):
        return getattr(self._reduce, name)

    def __call__(self, combine_output, weights=None, indices=None, expert_dispatch_table=None):
        from models.demos.deepseek_v3_d_p.tt.moe.tt_reduce import _weights_have_output_channel_dim

        r = self._reduce
        assert weights is not None, "the decode MoE always weights its combine output"
        if not _weights_have_output_channel_dim(tuple(weights.shape), tuple(combine_output.shape)):
            weights = ttnn.unsqueeze(weights, dim=-1)
        while len(weights.shape) < len(combine_output.shape):
            weights = ttnn.unsqueeze(weights, dim=0)
        summed = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            combine_output,
            weights,
            indices,
            expert_dispatch_table,
            expert_dim=r.topk_dim,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            emb_split=PCR_SPLIT,
            read_batch=PCR_BATCH,
        )
        if r.mesh_device.shape[r.cluster_axis] <= 1:
            return summed
        if MOE_RS == "minimal":
            out = self._ccl.tp_reduce_scatter(summed, dim=len(summed.shape) - 1)
            ttnn.deallocate(summed)
            return out
        return ttnn.reduce_scatter(
            summed, dim=-1, cluster_axis=r.cluster_axis, num_links=r.num_links, topology=r.topology
        )

    forward = __call__


def install_decode_moe_reduce(v41_moe, ccl) -> None:
    """Swap ``v41_moe.moe``'s reduce module for :class:`DecodeMoeReduce` when either switch is set."""
    if PCR_SPLIT == 1 and PCR_BATCH == 0 and MOE_RS == "legacy":
        return
    moe = v41_moe.moe
    if not isinstance(moe.reduce_module, DecodeMoeReduce):
        moe.reduce_module = DecodeMoeReduce(moe.reduce_module, ccl)
