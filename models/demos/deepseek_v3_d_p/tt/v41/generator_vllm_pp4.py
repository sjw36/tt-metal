# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash for vllm-tt-plugin on the PP=4 mapping (bringup harness): four (2,4) pipeline stages.

The plugin opens the (4,8) mesh and hands it here; this carves four (2,4) children (tests/v41/mapping_pp4_support:
the literal cut, L0-9 / L10-19 / L20-29 / L30-39), builds one PP4Stage per child, the prefill pipeline
(tests/v41/pp4_pipeline: the boundary and the cut's crossings on D2DStreamService, child to child) and one
StageDecoder per stage (tests/v41/pp4_decode), and from then on issues nothing on the parent mesh: work on the
parent and on its children cannot be interleaved.

The plugin's contract, the minimal subset: text only, a whole
prompt in one prefill call (``max_num_batched_tokens`` at least the longest prompt), host sampling (the logits of
the full vocabulary come to the host), eager steps, every stage stepped serially. A request is keyed by the first
block of its block table, as in generator_vllm.DeepseekV41ForCausalLM; its prefill leaves one state per stage,
joined into a decode slot of every stage at its first decode step.

Environment: ``TT_V41_CHECKPOINT``, ``TT_V41_WEIGHT_CACHE``, ``TT_V41_ENGRAM_MMAP``, ``TT_V41_CHUNK`` (5120: the
declared chunk; 10,240 does not compile on a stage), ``TT_V41_PP4_WARMUP`` (1: a prefill and decode warm-up at
build, so the first served request pays no kernel compile), ``TT_V41_PP4_DECODE_TRACE`` (1: each stage's decode step
captured during the warm-up and replayed; needs the plugin's ``trace_region_size``), ``TT_V41_PREFILL_SLOTS`` (2:
prefill state sets, allocated before the capture).
"""

import os
import time
from collections import OrderedDict

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41 import oracle as orc
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as C
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import STAGES, PP4Stage, carve_stages, cut_layers
from models.demos.deepseek_v3_d_p.tests.v41.pp4_decode import StageDecoder
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import PP4Pipeline
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

# V41_PP4_GEN_CALL_LOG=1 (diagnosis): every entry point
# the plugin calls is logged with its arguments, the slots, the pending prefills and the prefill set
CALL_LOG = os.environ.get("V41_PP4_GEN_CALL_LOG", "0") == "1"


def _call(what: str, **kw) -> None:
    if CALL_LOG:
        logger.info(f"PP4 generator call: {what} " + " ".join(f"{k}={v}" for k, v in kw.items()))


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


class DeepseekV41PP4ForCausalLM:
    model_capabilities = {
        "supports_prefix_caching": False,
        "supports_sample_on_device": False,
        "supports_async_decode": False,
    }

    def __init__(self, meshes, pipe, decoders, max_batch_size: int, vllm_config=None):
        self.meshes, self.pipe, self.decoders = meshes, pipe, decoders
        self.max_batch_size = max_batch_size
        self.slots: OrderedDict[int, int] = OrderedDict()  # request key -> decode slot
        self.free = list(range(decoders[0].num_slots))
        self.pending: dict[int, tuple[list, torch.Tensor]] = {}  # key -> (per-stage prefill states, prompt)
        self.last: dict = {}
        # the prefill states, one set (a state a stage) per pending request, round-robin, allocated here: before the
        # decode step's capture, which a state allocated after it could overlap (the validate skill's trace rules)
        n = int(os.environ.get("TT_V41_PREFILL_SLOTS", 2))
        self.prefill_sets = [[st.new_state() for st in pipe.stages] for _ in range(n)]
        self.next_set = 0
        # the MoE gates' memoized padding configs (TtMoEGatePrefill.build_padding_config: one device tensor per chunk
        # valid length) that live for the run: built here, before the decode capture. Any other length's config is
        # built for its request and freed once that request's prefill is done, before the next decode replay
        # because, built lazily and kept, a config takes the
        # addresses of the capture's freed intermediates, the decode replays rewrite it, and the next prefill of that
        # length dispatches from it and hangs in the MoE combine (elsewhere
        # the same aliasing dispatched pad rows)
        self.pinned_padding: list[set] = [set() for _ in pipe.stages]

    def embed_input_ids(self, input_ids):
        raise NotImplementedError("the TT plugin runs prefill_forward / decode_forward")

    def forward(self, input_ids, positions):
        raise NotImplementedError("the TT plugin runs prefill_forward / decode_forward")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("the TT plugin runs prefill_forward / decode_forward")

    # --- construction -------------------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None
    ):
        assert tt_data_parallel == 1, tt_data_parallel
        t0 = time.time()
        ckpt = resolve_checkpoint()
        assert ckpt is not None, "the V4.1 checkpoint is not available (TT_V41_CHECKPOINT)"
        chunk = int(os.environ.get("TT_V41_CHUNK", 5120))
        max_seq = _round_up(max_seq_len, chunk)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(ckpt.root)
        top = ckpt.read(["embed.weight", "norm.weight", "head.weight"])
        meshes = carve_stages(mesh_device)
        sp = tuple(meshes[0].shape)[0]
        assert max_batch_size % sp == 0, (max_batch_size, sp)
        root = weight_cache_dir(
            orc.real_spec(tuple(range(C.NUM_LAYERS)), max_seq, checkpoint=ckpt.root), meshes[0].shape
        )

        def build(mesh, layers, embedding, head):
            return PP4Stage(
                mesh, layers, ckpt, top, root, tokenizer, max_seq=max_seq, chunk=chunk, embedding=embedding, head=head
            )

        pipe = PP4Pipeline(meshes, [cut_layers("literal", s) for s in range(STAGES)], build)
        decoders = [
            StageDecoder(
                st,
                root,
                max_batch_size // sp,
                plan_in=pipe.plan[s - 1] if s else None,
                plan_out=pipe.plan[s] if s < STAGES - 1 else None,
                trace=os.environ.get("TT_V41_PP4_DECODE_TRACE", "0") == "1",
            )
            for s, st in enumerate(pipe.stages)
        ]
        gen = cls(meshes, pipe, decoders, max_batch_size)
        logger.info(
            f"DeepSeek-V4.1-Flash PP4: four (2,4) stages built in {time.time() - t0:.0f} s; max_seq_len {max_seq}, "
            f"chunk {chunk}, {decoders[0].num_slots} decode slots a stage"
        )
        if os.environ.get("TT_V41_PP4_WARMUP", "1") == "1":
            # synthetic ids: a warm-up compiles and captures, its content does not matter, and the served
            # environment has no TT_V41_HF_SNAPSHOT for the oracle's text (the engine died on it)
            gen._warmup(torch.randint(1, C.VOCAB_SIZE, (1023,), generator=torch.Generator().manual_seed(0)))
        return gen

    @staticmethod
    def _gates(stage) -> list:
        return [block.ffn.moe.gate for block in stage.blocks if hasattr(getattr(block, "ffn", None), "moe")]

    def _chunk_lengths(self, n: int) -> list[int]:
        """The chunk valid lengths a prompt of ``n`` tokens hands every MoE: full chunks, then the final one."""
        chunk = self.pipe.stages[0].chunk
        return sorted({chunk, n - (n - 1) // chunk * chunk} if n > chunk else {n})

    def _padding_configs(self, lengths, pin: bool = False) -> None:
        """Every MoE gate's padding config for ``lengths``, one device tensor per (stage, length) shared by the
        stage's gates (the config depends only on the length and the stage's mesh); ``pin``: kept for the run."""
        for s, stage in enumerate(self.pipe.stages):
            gates = self._gates(stage)
            for n in lengths:
                key = (n, "right", 0)
                if not gates or key in gates[0]._padding_config_cache:
                    continue
                t = gates[0].build_padding_config(n, "right", 0)
                for gate in gates[1:]:
                    gate._padding_config_cache.setdefault(key, t)
                if pin:
                    self.pinned_padding[s].add(key)

    def _free_padding_configs(self) -> None:
        """Free every padding config not pinned before the capture (a finished prefill's), so none survives into a
        decode replay."""
        for s, stage in enumerate(self.pipe.stages):
            freed = {}
            for gate in self._gates(stage):
                for key in [k for k in gate._padding_config_cache if k not in self.pinned_padding[s]]:
                    t = gate._padding_config_cache.pop(key)
                    freed[id(t)] = t
            for t in freed.values():
                ttnn.deallocate(t)

    def _warmup(self, prompt: torch.Tensor, steps: int = 3) -> None:
        """A prefill and a few decode steps on slot 0, so the first served request compiles nothing."""
        t0 = time.time()
        # before the capture: the full chunk's and the warm-up prompt's configs, kept for the run
        self._padding_configs(sorted({self.pipe.stages[0].chunk, *self._chunk_lengths(int(prompt.numel()))}), pin=True)
        states = self.prefill_sets[0]
        self.pipe.prefill(prompt, 1, states=states)
        for dec, state in zip(self.decoders, states, strict=True):
            dec.join(0, prompt, state)
        token = int(prompt[-1])
        for _ in range(steps):
            token = int(self._step({0: token})[0].argmax())
        for dec in self.decoders:
            dec.leave(0)
        logger.info(f"DeepSeek-V4.1-Flash PP4: warm-up in {time.time() - t0:.0f} s")

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name="", num_devices=1, tt_data_parallel=1, max_model_len=None, max_num_seqs=None, **kwargs
    ):
        assert max_model_len is not None and max_num_seqs is not None
        return int(max_model_len) * int(max_num_seqs)

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        _call("allocate_kv_cache", shape=kv_cache_shape, dtype=dtype, num_layers=num_layers)
        return [torch.zeros(1) for _ in range(num_layers)]

    def warmup_model_prefill(self, *args, **kwargs) -> None:
        return None  # warmed at build (TT_V41_PP4_WARMUP)

    def warmup_model_decode(self, *args, **kwargs) -> None:
        return None

    # --- requests ----------------------------------------------------------------------------------------------
    @staticmethod
    def _key(page_table, row: int) -> int:
        return int(page_table[row, 0])

    def release_request(self, key: int) -> None:
        _call(
            "release_request",
            key=key,
            slot=self.slots.get(key),
            pending=key in self.pending,
            slots=dict(self.slots),
            free=len(self.free),
        )
        slot = self.slots.pop(key, None)
        if slot is not None:
            self.free.append(slot)
        self.pending.pop(key, None)

    def prefill_forward(
        self, tokens, page_table, kv_cache=None, enable_trace=False, prompt_lens=None, start_pos=None, **kwargs
    ):
        """Whole prompts only: every row starts at 0 and ends at its prompt length. -> fp32 [B, 1, vocab]."""
        assert kwargs.get("sampling_params") is None, "PP4: host sampling only"
        rows = tokens.shape[0]
        _call(
            "prefill_forward",
            rows=rows,
            width=int(tokens.shape[1]),
            keys=[self._key(page_table, b) for b in range(rows)],
            prompt_lens=None if prompt_lens is None else [int(v) for v in prompt_lens],
            start_pos=None if start_pos is None else [int(v) for v in start_pos],
            enable_trace=enable_trace,
            next_set=self.next_set,
            slots=dict(self.slots),
            pending=list(self.pending),
            kwargs=sorted(kwargs),
        )
        out = torch.zeros(rows, 1, C.VOCAB_SIZE, dtype=torch.float32)
        for b in range(rows):
            key = self._key(page_table, b)
            if key == 0:
                continue
            n = int(prompt_lens[b]) if prompt_lens is not None else int(tokens.shape[1])
            s = int(start_pos[b]) if start_pos is not None else 0
            assert s == 0, f"PP4 prefills a whole prompt in one call (start_pos {s}): raise max_num_batched_tokens"
            assert n >= C.SLIDING_WINDOW, f"a prompt of {n}: decode needs a full window"
            prompt = tokens[b, :n].to(torch.int64)
            t0 = time.time()
            states = self.prefill_sets[self.next_set]
            self.next_set = (self.next_set + 1) % len(self.prefill_sets)
            # a set still pending for another request is joined first, so its caches are in a slot before reuse
            for other, (pending, _) in list(self.pending.items()):
                if pending is states:
                    self._join(other)
            self._padding_configs(self._chunk_lengths(n))
            try:
                logits, _ = self.pipe.prefill(prompt, 1, states=states)
            finally:  # the prefill synchronized its last stage: every MoE of the request has read its config
                self._free_padding_configs()
            self.pending[key] = (states, prompt)
            out[b, 0] = logits[-1]
            self.last = {"prefill_tokens": n, "prefill_s": round(time.time() - t0, 3)}
        return out

    def _join(self, key: int) -> int:
        if key in self.slots:
            return self.slots[key]
        states, prompt = self.pending.pop(key)
        slot = self.free.pop() if self.free else self.slots.popitem(last=False)[1]
        for dec, state in zip(self.decoders, states, strict=True):
            dec.join(slot, prompt, state)
        self.slots[key] = slot
        return slot

    def _step(self, tokens: dict[int, int]) -> dict[int, torch.Tensor]:
        """One token for ``tokens`` (slot -> token) through the four stages, serially; slot -> fp32 logits."""
        recv, out = None, None
        for s, dec in enumerate(self.decoders):
            if s:
                for name, buf in dec.inb.items():
                    ttnn.copy(recv[name], buf)
                dec.candidates_in = self.decoders[s - 1].candidates_out
            out = dec.decode(tokens)
            if s < STAGES - 1:
                recv = self.pipe.carry_decode(s, dec.outb)
        return out

    def decode_forward(
        self, tokens, page_table, kv_cache=None, start_pos=None, enable_trace=False, read_from_device=True, **kwargs
    ):
        """-> fp32 [B, 1, vocab] on the host; idle rows (key 0) are zeros."""
        assert kwargs.get("sampling_params") is None, "PP4: host sampling only"
        rows = tokens.shape[0]
        keys = [self._key(page_table, b) for b in range(rows)]
        _call(
            "decode_forward",
            rows=rows,
            keys=[k for k in keys if k],
            idle_rows=sum(1 for k in keys if not k),
            start_pos=None if start_pos is None else [int(start_pos[b]) for b in range(rows) if keys[b]],
            enable_trace=enable_trace,
            read_from_device=read_from_device,
            slots=dict(self.slots),
            pending=list(self.pending),
            trace=[getattr(d, "trace", None) for d in self.decoders],
            kwargs=sorted(kwargs),
        )
        step, where = {}, {}
        for b in range(rows):
            key = self._key(page_table, b)
            if key == 0:
                continue
            slot = self._join(key)
            self.slots.move_to_end(key)
            user = self.decoders[0].slots[slot]
            assert start_pos is None or int(start_pos[b]) == user.position, (int(start_pos[b]), user.position)
            step[slot] = int(tokens[b, 0])
            where[b] = slot
        out = torch.zeros(rows, 1, C.VOCAB_SIZE, dtype=torch.float32)
        if step:
            t0 = time.time()
            logits = self._step(step)
            for b, slot in where.items():
                out[b, 0] = logits[slot]
            self.last = {"decode_rows": len(step), "decode_s": round(time.time() - t0, 4)}
        return out

    def read_decode_output(self, tt_out, async_read=False):
        return tt_out, []
