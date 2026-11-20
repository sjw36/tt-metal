# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""PP=4 speculative round: the verify decoder (tt/v41/spec_verify.py) cut into the four stages.

Each stage
holds a ``StageVerifyDecoder``: ``TtV41VerifyDecoder`` over its PP4Stage with ``StageDecoder``'s two ends. A stage
past the first starts from its in-buffers (the stream and pre-mix the previous stage produced, the crossing sources'
rows and index keys of the step, the top-k, the candidate list) instead of the embedding; a stage before the last ends
by copying them out instead of the head. What differs from the plain stage:

* the rows of a verify step: ``1 + K`` tile rows a slot (the committed token and its drafts) at consecutive
  positions, every write addressed per row from the stage's own pool (``comp<src>``, ``key<src>``, ``ring<layer>``),
  so the receiving stage scatters a crossing source's rows of the step by its own per-row indices of the same
  positions; a rejected row's writes sit past every committed frontier, on every stage, and are rewritten when the
  position is really processed (spec_verify's argument, per stage);
* the candidate list crosses per tile row (the verify selection publishes one a live row);
* the last stage keeps the device sampler (every row's argmax) and the DSpark taps of L37-39 (``model.dspark``);
* ``commit(slot, accepted)`` runs on every stage: each advances its own positions, Engram histories and ratio-2
  carry (``pending_carry``).

The draft call itself is the drafter's (tt/v41/dspark_drafter.py) on stage 3, after the accept: ``draft_calls``
writes every slot's committed rows' taps into its ring and proposes for every slot of a rank, at most six blocks a
call (a block is five tile rows).
"""

from __future__ import annotations

import os
import time

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.pp4_decode import StageDecoder, _empty
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand
from models.demos.deepseek_v3_d_p.tt.v41.batch_decode import DeviceSampler
from models.demos.deepseek_v3_d_p.tt.v41.decode import ROWS
from models.demos.deepseek_v3_d_p.tt.v41.dspark_weights import DSPARK_BLOCK_SIZE
from models.demos.deepseek_v3_d_p.tt.v41.indexer import CandidateBlocks
from models.demos.deepseek_v3_d_p.tt.v41.pool import RING, scatter_rows, to_bfp8_rows
from models.demos.deepseek_v3_d_p.tt.v41.spec_verify import TtV41VerifyDecoder

BLOCKS_A_CALL = ROWS // DSPARK_BLOCK_SIZE  # 6: a draft call's blocks a rank
# V41_PP4_SPEC_TAIL=1: a step of one live slot puts its block's draft rows in the tile rows
# past the slots' (``users .. users + K - 1``), as the c1 MoE geometry does, so that one user of a stage with the
# served 16 slots a rank verifies K <= 3 drafts in the 32-row MoE tile (``real_rows`` 32); off, a block takes its
# slot's own rows ``u s .. u s + K`` (the multi-slot geometry)
TAIL = os.environ.get("V41_PP4_SPEC_TAIL", "0") == "1"
# The tail rows are NOT exact: a ratio-2 compressor row pools with the
# tile's previous row (``TtV41VerifyDecoder._compress``: the rows shifted by one), which for the tail layout's first
# draft row is an idle slot's row, not the block's first. V41_PP4_SPEC_NEXT=1 instead keeps the block on consecutive
# rows, the live slot's own row and the next K slots' rows (idle with one live slot): ``real_rows`` is then the slots'
# (16, the plain step's MoE tile), the block's rows ``u .. u + K`` as the base class gives them at stride 1.
NEXT = os.environ.get("V41_PP4_SPEC_NEXT", "0") == "1"
assert not (TAIL and NEXT), "V41_PP4_SPEC_TAIL and V41_PP4_SPEC_NEXT are two layouts of one block"
PAD = 0  # the pad draft (a pad row is never committed: the accept is capped at the real drafts)


class StageVerifyDecoder(StageDecoder, TtV41VerifyDecoder):
    """``StageDecoder``'s ends on ``TtV41VerifyDecoder``'s step. Built with ``real_rows = users x (1 + K)`` (at most
    the tile's 32 rows a rank) and ``sample_on_device=True`` (every stage; only the last calls the sampler)."""

    variant = TtV41VerifyDecoder.variant  # the verify step's capture keys, not the plain stage's one "full"

    def __init__(self, model, root, users_per_rank: int, plan_in, plan_out, **kw):
        kw["sample_on_device"] = True
        super().__init__(model, root, users_per_rank, plan_in, plan_out, **kw)

    @staticmethod
    def _export_key(src: int) -> str:
        return f"comp{src}"  # the verify step indexes a source's compressed write by the source

    def block_rows(self, u: int, k: int, one_slot: bool) -> tuple:
        """``TtV41VerifyDecoder.block_rows``, but with ``V41_PP4_SPEC_TAIL=1`` a one-slot block's draft rows are the
        tile's rows past the slots' (the c1 geometry without the c1 MoE: the 32-row MoE dispatches its real rows,
        which must then be the whole tile)."""
        if TAIL and k and one_slot:
            rows = (u,) + tuple(range(self.users, self.users + k))
            assert rows[-1] < self.moe_real_rows() and k < self.C1_ROWS, (rows, k, self.moe_real_rows())
            return rows
        return super().block_rows(u, k, one_slot)

    # --- a replayed verify step, split (V41_PP4_PASS=queued) --------------------------------
    def prepare(self, tokens: dict) -> None:
        """``decode()``'s host half for a replayed verify step (``tokens``: slot -> its block): the host inputs,
        staged into the fixed buffers on this stage's command queue. No synchronization."""
        assert self.prepared is None, "prepare: the last prepared step has not been finished"
        variant = self.variant(tokens)
        assert self.trace and variant in self.captures, f"prepare: only a captured step is split ({variant})"
        for slot, block in tokens.items():
            assert self.slots[slot].position + len(block) <= self.pool.max_seq_len, f"slot {slot}: full"
        self.items = {}
        t0 = time.perf_counter()
        inputs = self._host_inputs(tokens, None)
        t1 = time.perf_counter()
        self._stage(inputs)
        t2 = time.perf_counter()
        self.prepared = (dict(tokens), variant)
        self.last_variant = variant
        self.last = {"mode": "replay", "variant": variant, "inputs_s": round(t1 - t0, 4), "stage_s": round(t2 - t1, 4)}

    def launch(self) -> None:
        """The captured verify step on the staged buffers, not awaited."""
        assert self.prepared is not None, "launch: nothing prepared"
        _, variant = self.prepared
        t0 = time.perf_counter()
        self.taps = self.capture_taps.get(variant)
        self.captures[variant].controller.replay(blocking=False)
        self.last["issue_s"] = round(time.perf_counter() - t0, 4)

    def finish(self) -> dict:
        """``decode()``'s closing half: on the last stage the rows' argmaxes read (this waits for the stage), elsewhere
        nothing read -> slot -> its rows' tokens (``{}`` before the last stage). The slots do not advance (``commit``
        does); the pool's step does."""
        assert self.prepared is not None, "finish: nothing launched"
        (tokens, variant), self.prepared = self.prepared, None
        t0 = time.perf_counter()
        out = {}
        if self.is_last:
            read = DeviceSampler.rows_to_host(self.captures[variant].logits).tolist()
            out = {slot: [read[slot // self.users][r] for r in rows] for slot, rows in self.rows.items()}
        self.drafts = {}
        self.last["read_s"] = round(time.perf_counter() - t0, 4)
        self.pool.step += 1
        return out

    def _forward(self, on_block, c1: bool = False):
        assert not (self.c1 and len(self.rows) == 1), "the c1 MoE is not split per stage"
        model, pool = self.model, self.pool
        self.inputs = dict(self.packer.unpack(self.buffers), engram=self.buffers.get("engram", {}))
        self.inputs["token"] = ttnn.reshape(self.inputs["token"], (1, 1, ROWS))
        self.inputs["wslots"] = self.buffers["wslots"]
        if "dcos" in self.inputs:
            self.inputs["dmain"] = (self.inputs["dcos"], self.inputs["dsin"])
        self._windows, self._uoff = {}, {}
        self._commit_carries()
        selection = {}
        if self.is_first:
            h = model.embedding(self.inputs["token"])
            x = mhc_expand(ttnn.typecast(h, ttnn.float32), self.config.HC_MULT)
            pre = self.pre_mix
        else:
            x = ttnn.clone(self.inb["x"])
            pre = ttnn.slice(self.inb["pre"], [0, 0, 0, 0], [1, 1, ROWS, C.HC_MULT])
            # the external sources' rows of this step, at this stage's own per-row addresses of the same positions
            for src in self.plan_in["kv"]:
                # a BFP8_ROWS pool's rows cross as bf16 logical rows and are encoded again here, as StageDecoder does
                kv_rows = to_bfp8_rows(self.inb[f"rows{src}"]) if self.bfp8_rows else self.inb[f"rows{src}"]
                scatter_rows(kv_rows, pool.kv[src], self.inputs[f"comp{src}"], rows=ROWS)
                if src in self.plan_in["index_k"]:
                    pool.write_index_keys(src, self.inb[f"keys{src}"], self.inputs[f"key{src}"], rows=ROWS)
            if self.plan_in["topk"] is not None:
                selection["topk"] = self.inb["topk"]
            if "cand" in self.inb:
                k, ids = C.CANDIDATE_TOPK_BLOCKS, self.inb["cand"]
                selection["candidates"] = {
                    r: CandidateBlocks(ttnn.slice(ids, [0, 0, r, 0], [1, 1, r + 1, k])) for r in range(ROWS)
                }
            elif self.candidates_in is not None:
                selection["candidates"] = self.candidates_in
        taps = []
        self.stepping = True
        try:
            for layer, block, moe in zip(model.layers, model.blocks, self.moes):
                if layer in model.engram:
                    x = model.engram[layer](x, self.inputs["engram"][layer])
                if model.dspark is not None and layer in self.config.DSPARK_TARGET_LAYER_IDS:
                    taps.append(model.dspark.tap(x))
                attn_norm, ffn_norm = self.decode_norms.get(layer, (block.attn_norm, block.ffn_norm))
                x, pre = block.residual(
                    x,
                    pre,
                    attention=lambda h, a=block.attn, n=attn_norm: self._attention(a, n(h), {}, selection),
                    ffn=lambda h, m=moe, n=ffn_norm: self._ffn(m, n(h)),
                )
                if on_block is not None:
                    on_block(layer, x)
        finally:
            self.stepping = False
        if taps:
            self.taps = ttnn.concat(taps, dim=3)
        if not self.is_last:
            ttnn.copy(x, self.outb["x"])
            ttnn.copy(ttnn.pad(pre, [(0, 0), (0, 0), (0, 0), (0, ttnn.TILE_SIZE - C.HC_MULT)], 0.0), self.outb["pre"])
            if self.plan_out["topk"] is not None:
                ttnn.copy(selection["topk"], self.outb["topk"])
            candidates = selection.get("candidates")
            if self.plan_out["candidates"]:
                live = not _empty(candidates)
                assert live == ("cand" in self.outb), "candidate list against the pool's buffers"
                if live:
                    k, out = C.CANDIDATE_TOPK_BLOCKS, self.outb["cand"]
                    for row, _ in self.live:  # the live rows' lists, row r of the out-buffer
                        ids = candidates[row].ids
                        one = ids if int(ids.shape[2]) == 1 else ttnn.slice(ids, [0, 0, row, 0], [1, 1, row + 1, k])
                        ttnn.experimental.slice_write(one, out, [0, 0, row, 0], [1, 1, row + 1, k], [1, 1, 1, 1])
            self.candidates_out = candidates
            return ttnn.clone(self.dummy)
        final = ttnn.typecast(model.blocks[-1].residual.final_collapse(x, pre), ttnn.bfloat16)
        logits, _ = model.head(final, 0)
        ids = self.sampler.sample(logits, self.inputs)  # [1, 1, 1, ROWS]: every row's argmax
        return self.sampler.gather(ids)


def uniform_blocks(K: int, slots, drafts: dict, tokens: dict) -> tuple[dict, dict]:
    """Every slot's block ``[token] + drafts`` padded to ``1 + K`` rows (one layout, one capture) -> (blocks, the
    real draft count a slot: the accept is capped there, so a pad row is rejected by construction)."""
    blocks, real = {}, {}
    for slot in slots:
        d = list(drafts.get(slot, []))[:K]
        real[slot] = len(d)
        blocks[slot] = [int(tokens[slot])] + d + [PAD] * (K - len(d))
    return blocks, real


def pad_entries(entries_by_rank: list[list[dict]], users: int) -> list[list[dict]]:
    """Every rank's entries padded to the most any rank has (``draft_calls`` gives every rank the same block count)
    with dummy entries of the rank's idle ring users (no tap write; their drafts unread): a round with fewer live
    residents than ranks (the c1 round: one user on rank 0, rank 1 idle)."""
    n = max(len(e) for e in entries_by_rank)
    out = []
    for entries in entries_by_rank:
        idle = [u for u in range(users) if u not in {e["user"] for e in entries}]
        assert len(idle) >= n - len(entries), (len(entries), n, users)
        out.append(
            entries + [{"user": u, "token": PAD, "position": RING - 1, "taps": []} for u in idle[: n - len(entries)]]
        )
    return out


def draft_calls(drafter, dec3, entries_by_rank: list[list[dict]], record: dict) -> dict:
    """The stage-3 draft calls of one round: every rank's entries (``dspark_blocks``: user, token, position, taps)
    in calls of at most ``BLOCKS_A_CALL`` blocks a rank (every rank the same count), each staged with the verify
    step's tap tile -> (rank, user) -> the user's five drafts. ``record`` gets each call's mode and times."""
    n = len(entries_by_rank[0])
    assert all(len(e) == n for e in entries_by_rank), [len(e) for e in entries_by_rank]
    out, calls = {}, []
    for a in range(0, n, BLOCKS_A_CALL):
        part = [e[a : a + BLOCKS_A_CALL] for e in entries_by_rank]
        t0 = time.perf_counter()
        drafter.stage(drafter.host_inputs_blocks(part), tap32=dec3.taps)
        t1 = time.perf_counter()
        drafter.run_blocks([e["token"] for e in part[0]], read=False)
        by_rank = drafter.read_ranks(drafter.out)
        t2 = time.perf_counter()
        for r, es in enumerate(part):
            for b, e in enumerate(es):
                out[(r, e["user"])] = by_rank[r][b]
        calls.append(
            {"blocks": len(part[0]), "stage_s": round(t1 - t0, 4), "wall_s": round(t2 - t0, 4), **drafter.last}
        )
    record["draft_calls"] = calls
    return out


def ring_dummy(users: int) -> list[dict]:
    """A rank's dummy entries (no tap write; their drafts unread): the drafter's buffers staged before any capture."""
    return [{"user": u, "token": PAD, "position": RING - 1, "taps": []} for u in range(min(users, BLOCKS_A_CALL))]
