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

**The speculative round** (``TT_V41_PP4_SPEC_K=K``, default 0: the generator exactly as without it;
speculative decoding is out of scope, so it is a measured option, not the served configuration). Each stage's decoder is
then a ``StageVerifyDecoder`` (tests/v41/pp4_spec: the verify step cut into the stage) with the slots' 16 real MoE
rows a rank, the DSpark seeder on stage 3's PP4Stage (the prefill seeds each prefill state's drafter rings) and the
DSpark drafter (``TtDSparkDrafter``, a ring per slot) on stage 3. The decode step samples on the device (the plugin's
``sample_on_device_mode: decode_only``; the plugin's model-owned round contract, ``config.MODEL_OWNED_SPEC``):

* one live request, on slot 0 (a request takes the lowest free slot; the round's one capture is slot 0's): a round. Its block (the last
  token and the drafts the scheduler hands back, padded to ``1 + K``) on the slot's row and the next ``K`` (idle)
  slots' rows, consecutive (the ratio-2 pooling needs them so), through the four stages; the
  accept on the host (the longest prefix whose draws equal the drafts: the match rule, exact for greedy, and the
  sampled round's law with the device sampler); the commit on every stage; one draft call on stage 3, whose drafts
  ``take_drafts`` hands the scheduler;
* more live requests: one plain row each, every slot of the pool in the step (the slots without a request at their
  last joined position, never committed: one capture whatever the live set), no drafts.

The warm-up joins every slot from the warm-up prompt, runs the uniform step's and the one-slot round's eager steps
before either capture (a memo the round's eager path builds after the uniform capture is rewritten by its replays),
then captures the uniform step, the round and only then the draft call (a capture after the drafter's would place its
outputs in the drafter's freed intermediates). The
prefill sets' drafter rings are made with the sets, before any capture (the hang fix's rule).
``TT_V41_PP4_SAMPLE_ON_DEVICE=1`` alone (K 0) samples the plain step on the device the same way (the round's sampling
without the round, its control). The round needs ``V41_DECODE_SINGLE_QUERY=1`` and ``V41_DECODE_HOST_INPUTS=packed``
(the verify decoder asserts them).

**The prefill wave** (``TT_V41_PP4_PREFILL_WAVE=1``, default 0: the generator exactly as without it).
A prefill call's prompts and their chunks are streamed through the four
stages as waves (tests/v41/pp4_wave.PrefillWave): prompt ``r``'s chunk ``c`` on stage ``s`` at wave ``r x chunks + c
+ s``, every stage's chunk a replay of a capture of its geometry (chunk start, valid length), through one prefill
state a stage (set 0), and each prompt is joined into its decode slot stage by stage as its last chunk leaves the
stage, so nothing is left pending. ``TT_V41_PP4_PREFILL_LENGTHS`` (comma-separated prompt lengths, tokens): the
lengths whose chunk geometries are captured. The warm-up pins every chunk length of them and makes the wave's fixed
buffers before the decode capture, and captures the geometries after every other capture (the drafter's last). A
prompt with a geometry not captured runs the serial eager prefill on set 1 after the call's wave has synchronized,
and is joined at once. The decode is untouched. Several prompts reach one call only when the plugin's scheduler admits
them (its ``TT_SCHED_PREFILL_WAVE``); one prompt a call (every c1 point) waves its own chunks.

**The served four-microbatch overlap** (``TT_V41_PP4_DECODE_GROUPS=1``, default 0: the generator exactly as without
it;
needs the plugin's ``TT_SCHED_DECODE_GROUPS=4`` and refuses the round
and device sampling). Four decode groups of ``max_batch_size / 4`` slots, each one ``StageDecoder`` a stage (the
stage's decode MoEs shared), stepped through tests/v41/pp4_groups.DecodeGroups: a ``decode_forward`` call carries one
group's rows (the plugin's scheduler never mixes groups and never schedules a group in flight), runs one tick of the
filled pipeline and, with ``read_from_device=False``, returns a ticket; ``process_decode_output_host`` returns the
ticket's logits once its group has left stage 3 (flush ticks if it has not). The group of a request is the plugin's
(``decode_groups``, per row of the prefill call: the least-loaded at admission); its slot in the group the last freed
(7 down to 0), so a cohort's ranks are the serial path's. A prefill call drains the pipeline first and joins every
prompt into its group's slot in the call (the wave's stage-by-stage joins included), so a decode call is one tick and
nothing else; a group empty at a join first takes the largest step count of the groups' pools (the window ring is
indexed by the pool's step: a user's ring rotation is then the serial path's).

**The device sampler on the groups** (``TT_V41_PP4_SAMPLE_ON_DEVICE=1`` with ``TT_V41_PP4_DECODE_GROUPS=1``):
each group's stage-3 decoder ends in ``DeviceSampler`` (``V41_SAMPLER``:
``exact``, the fp32 candidates read with the step and drawn on the host by ``spec_sample.served_probs``' law, a
greedy row their fp32 top-1; ``kernel``, ttnn.sampling's ids) and keeps a logits variant beside it. A decode call
with the plugin's ``sampling_params`` (``sample_on_device_mode``) is a sampled ticket and its readback
(``process_decode_output_host(is_tokens=True)``) is ``[B]`` ids; a call without (the plugin's host fallback: logprobs,
structured outputs, penalties) is a logits ticket, as without the sampler. A sampled row draws its uniform from its
request's generator: the request's vLLM ``seed`` when given, else (``V41_SAMPLE_SEED`` set) a seed hashed from it and
the SHA-1 of the request's prompt ids, else a random one; made at the request's first sampled step, dropped at its
release. The serial path (groups off) with ``TT_V41_PP4_SAMPLE_ON_DEVICE=1`` uses the same generators.

**Prompts shorter than the window** (on the groups,
its). The decode step reads a user's whole window ring, 128 rows, so a slot is joined only from
a prefill of at least ``SLIDING_WINDOW`` tokens (``TtV41BatchDecoder.join``). A prompt of fewer tokens is prefilled
as any other (its leading queries see the rows the prefill's window index marks absent, as every prompt's first
rows do) and keeps its group slot unjoined; each of its decode steps then appends the call's token and prefills the
whole sequence again on the serial set, the pipeline drained first, and takes the next token from that prefill's
last row. The step whose sequence reaches ``SLIDING_WINDOW`` tokens joins the slot from that prefill, and the
request decodes as any other from then on. A sampled call's short rows are drawn on the host by the served
sampler's law (``tests/v41/spec_sample.served_probs`` and ``draw``, one uniform from the request's generator),
the other rows on the device as before. A prompt of ``SLIDING_WINDOW`` tokens or more never reaches this path.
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
from models.demos.deepseek_v3_d_p.tests.v41 import pp4_decode
from models.demos.deepseek_v3_d_p.tests.v41.pp4_decode import StageDecoder
from models.demos.deepseek_v3_d_p.tests.v41.pp4_pipeline import PP4Pipeline
from models.demos.deepseek_v3_d_p.tests.v41 import spec_sample
from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import weight_cache_dir
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

# V41_PP4_GEN_CALL_LOG=1 (diagnosis): every entry point
# the plugin calls is logged with its arguments, the slots, the pending prefills and the prefill set
CALL_LOG = os.environ.get("V41_PP4_GEN_CALL_LOG", "0") == "1"
# the speculative round (the module docstring): K drafts a round, 0 off; device sampling of the decode step
SPEC_K = int(os.environ.get("TT_V41_PP4_SPEC_K", "0"))
SAMPLE_ON_DEVICE = SPEC_K > 0 or os.environ.get("TT_V41_PP4_SAMPLE_ON_DEVICE", "0") == "1"
SPEC_PAD = 0  # a pad draft and an idle slot's token: never committed
# the prefill wave (the module docstring): on, and the prompt lengths whose chunk geometries are captured
WAVE = os.environ.get("TT_V41_PP4_PREFILL_WAVE", "0") == "1"
WAVE_LENGTHS = sorted(
    {int(v) for v in os.environ.get("TT_V41_PP4_PREFILL_LENGTHS", "").replace(" ", "").split(",") if v}
)
# the served four-microbatch overlap (the module docstring): on, and the groups (the plugin's TT_SCHED_DECODE_GROUPS)
GROUPS = os.environ.get("TT_V41_PP4_DECODE_GROUPS", "0") == "1"
N_GROUPS = 4
if GROUPS:
    assert SPEC_K == 0, "TT_V41_PP4_DECODE_GROUPS: the plain decode (no round)"
    assert os.environ.get("TT_SCHED_DECODE_GROUPS") == str(
        N_GROUPS
    ), f"TT_V41_PP4_DECODE_GROUPS=1 needs the plugin's TT_SCHED_DECODE_GROUPS={N_GROUPS}"


def _call(what: str, **kw) -> None:
    if CALL_LOG:
        logger.info(f"PP4 generator call: {what} " + " ".join(f"{k}={v}" for k, v in kw.items()))


def _sha1_ids(ids: torch.Tensor) -> str:
    import hashlib

    return hashlib.sha1(ids.detach().to(torch.int64).contiguous().numpy().tobytes()).hexdigest()


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


class _Short:
    """A request whose sequence is shorter than the window (the module docstring): its ids so far (the next
    prefill's input) and its group slot, held unjoined."""

    def __init__(self, ids: list, group: int, slot: int):
        self.ids, self.group, self.slot = ids, group, slot


class _HostRows:
    """A decode call's ticket with rows answered on the host (short prompts): ``inner`` the device ticket of the
    call's other rows (or the call's row count when it has none), ``rows`` batch row -> a token id (``sampled``) or
    fp32 ``[vocab]`` logits."""

    def __init__(self, inner, rows: dict, num_rows: int, sampled: bool):
        self.inner, self.rows, self.num_rows, self.sampled = inner, rows, num_rows, sampled


class DeepseekV41PP4ForCausalLM:
    model_capabilities = {
        "supports_prefix_caching": False,
        "supports_sample_on_device": SAMPLE_ON_DEVICE,
        "supports_async_decode": GROUPS,  # the overlap's deferred readback (TT_V41_PP4_DECODE_GROUPS)
    }

    def __init__(self, meshes, pipe, decoders, max_batch_size: int, vllm_config=None, drafter=None):
        self.meshes, self.pipe, self.decoders = meshes, pipe, decoders
        self.drafter = drafter  # the speculative round's (TT_V41_PP4_SPEC_K), else None
        self.last_drafts: dict[int, list[int]] = {}  # decode_forward's row -> its next drafts (take_drafts)
        self.last_draft: dict = {}
        self.spec_stats = {"rounds": 0, "accepted": 0, "emitted": 0, "plain_steps": 0}
        self.max_batch_size = max_batch_size
        self.slots: OrderedDict[int, int] = OrderedDict()  # request key -> decode slot
        self.free = list(range(decoders[0].num_slots))
        self.pending: dict[int, tuple[list, torch.Tensor]] = {}  # key -> (per-stage prefill states, prompt)
        self.last: dict = {}
        # the prefill states, one set (a state a stage) per pending request, round-robin, allocated here: before the
        # decode step's capture, which a state allocated after it could overlap (the validate skill's trace rules)
        n = int(os.environ.get("TT_V41_PREFILL_SLOTS", 2))
        self.prefill_sets = [[st.new_state() for st in pipe.stages] for _ in range(n)]
        if drafter is not None:  # the drafter rings each prefill state seeds, made with the set, before any capture
            for states in self.prefill_sets:
                states[-1].dspark_rings = pipe.stages[-1].dspark.new_rings()
            # a request takes the lowest free slot (``_join``): a lone request is on slot 0, whose round is captured
        self.next_set = 0
        # the MoE gates' memoized padding configs (TtMoEGatePrefill.build_padding_config: one device tensor per chunk
        # valid length) that live for the run: built here, before the decode capture. Any other length's config is
        # built for its request and freed once that request's prefill is done, before the next decode replay
        # because, built lazily and kept, a config takes the
        # addresses of the capture's freed intermediates, the decode replays rewrite it, and the next prefill of that
        # length dispatches from it and hangs in the MoE combine (elsewhere
        # the same aliasing dispatched pad rows)
        self.pinned_padding: list[set] = [set() for _ in pipe.stages]
        # the prefill wave (TT_V41_PP4_PREFILL_WAVE): set 0 is its one state a stage, set 1 the serial fallback's;
        # ``wave_on`` lets a test drive the serial path of the same generator
        self.wave, self.wave_on = None, WAVE
        if WAVE:
            from models.demos.deepseek_v3_d_p.tests.v41.pp4_wave import PrefillWave

            assert len(self.prefill_sets) >= 2, "TT_V41_PP4_PREFILL_WAVE needs TT_V41_PREFILL_SLOTS >= 2"
            self.wave = PrefillWave(pipe, self.prefill_sets[0])
        # the served overlap (TT_V41_PP4_DECODE_GROUPS): set by initialize_vllm_model
        self.dg = None
        self.gk: dict[int, tuple[int, int]] = {}  # request key -> (group, slot in the group)
        self.gfree: list[list[int]] = []
        self.short: dict[int, _Short] = {}  # request key -> its short-prompt state, until its slot is joined
        # the device sampler (the module docstring): request key -> its generator; key -> the SHA-1 of its prompt ids
        self.req_gens: dict[int, torch.Generator] = {}
        self.prompt_sha: dict[int, str] = {}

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
            st = PP4Stage(
                mesh, layers, ckpt, top, root, tokenizer, max_seq=max_seq, chunk=chunk, embedding=embedding, head=head
            )
            if head and SPEC_K:
                from models.demos.deepseek_v3_d_p.tt.v41.dspark import TtV41DSpark
                from models.demos.deepseek_v3_d_p.tt.v41.dspark_weights import seeding_weights

                st.dspark = TtV41DSpark(mesh, C, seeding_weights(ckpt, C))  # the prefill seeds the drafter's rings
            return st

        pipe = PP4Pipeline(meshes, [cut_layers("literal", s) for s in range(STAGES)], build)
        users = max_batch_size // sp
        trace = os.environ.get("TT_V41_PP4_DECODE_TRACE", "0") == "1"
        if SPEC_K:
            from models.demos.deepseek_v3_d_p.tests.v41.pp4_spec import StageVerifyDecoder

            assert 1 <= SPEC_K <= 3 and SPEC_K < users, f"TT_V41_PP4_SPEC_K {SPEC_K}: 1 to 3 drafts"
            decoders = [
                StageVerifyDecoder(
                    st,
                    root,
                    users,
                    plan_in=pipe.plan[s - 1] if s else None,
                    plan_out=pipe.plan[s] if s < STAGES - 1 else None,
                    trace=trace,
                    real_rows=users,  # the slots' rows: a one-slot block on consecutive rows
                )
                for s, st in enumerate(pipe.stages)
            ]
            drafter = cls._build_drafter(meshes[-1], ckpt, top, pipe.stages[-1], decoders, users, trace)
        elif GROUPS:
            from models.demos.deepseek_v3_d_p.tests.v41.pp4_groups import DecodeGroups

            assert users % N_GROUPS == 0, (users, N_GROUPS)
            shared = [{} for _ in range(STAGES)]  # a stage's decode MoEs, shared by its groups' decoders
            groups = [
                [
                    StageDecoder(
                        st,
                        root,
                        users // N_GROUPS,
                        plan_in=pipe.plan[s - 1] if s else None,
                        plan_out=pipe.plan[s] if s < STAGES - 1 else None,
                        trace=trace,
                        moes=shared[s],
                        sample_on_device=SAMPLE_ON_DEVICE and s == STAGES - 1,
                    )
                    for s, st in enumerate(pipe.stages)
                ]
                for _ in range(N_GROUPS)
            ]
            decoders = groups[0]
            drafter = None
        else:
            decoders = [
                StageDecoder(
                    st,
                    root,
                    users,
                    plan_in=pipe.plan[s - 1] if s else None,
                    plan_out=pipe.plan[s] if s < STAGES - 1 else None,
                    trace=trace,
                    sample_on_device=SAMPLE_ON_DEVICE,
                )
                for s, st in enumerate(pipe.stages)
            ]
            drafter = None
        if pp4_decode.FABRIC:  # every group's carries as fabric writes, before any step
            assert not SPEC_K, "V41_PP4_CARRY=fabric: not with the speculative round"
            gen_fabric = pp4_decode.link_fabric(mesh_device, meshes, groups if GROUPS else [decoders])
        gen = cls(meshes, pipe, decoders, max_batch_size, drafter=drafter)
        if pp4_decode.FABRIC:
            gen.fabric = gen_fabric
        if GROUPS:
            gen.dg = DecodeGroups(pipe, groups)
            gen.gfree = [list(range(groups[m][0].num_slots)) for m in range(N_GROUPS)]
            logger.info(
                f"DeepSeek-V4.1-Flash PP4: decode groups on: {N_GROUPS} groups of {groups[0][0].num_slots} slots a "
                f"stage, decode MoEs shared ({[len(d) for d in shared]} a stage)"
            )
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
    def _build_drafter(mesh, ckpt, top, st3, decoders, users: int, trace: bool):
        """The DSpark drafter on stage 3 (TT_V41_PP4_SPEC_K): a ring per slot at the verify pool's ring slots, bfp8
        routed experts (``V41_PP4_DRAFTER_DTYPE``) from ``V41_PP4_DSPARK_CACHE``, a tied embedding of its own, the
        stage's head shared; its buffers staged and every verify decoder's merged-selection pages for the one-slot
        block built, before any capture."""
        from pathlib import Path

        from models.demos.deepseek_v3_d_p.tests.v41.pp4_spec import ring_dummy
        from models.demos.deepseek_v3_d_p.tests.v41.weight_cache import EXPERT_DTYPES
        from models.demos.deepseek_v3_d_p.tt.v41.dspark_drafter import TtDSparkDrafter
        from models.demos.deepseek_v3_d_p.tt.v41.head import TtV41Embedding

        for dec in decoders:
            dec.prepare_merge([dec.block_rows(0, SPEC_K, one_slot=True)])
        root = os.environ.get("V41_PP4_DSPARK_CACHE")
        assert root, "TT_V41_PP4_SPEC_K needs V41_PP4_DSPARK_CACHE (the drafter's device-weight cache root)"
        dtype = EXPERT_DTYPES[os.environ.get("V41_PP4_DRAFTER_DTYPE", "bfp8")]
        dec3 = decoders[-1]
        embedding = TtV41Embedding(mesh, C, top["embed.weight"])
        drafter = TtDSparkDrafter(
            mesh,
            C,
            ckpt,
            embedding,
            None,
            Path(root),
            dtype,
            shared_head=st3.head,
            trace=trace,
            ring_slots=dec3.ring_slots,
            users=users,
        )
        drafter.gather_sp = dec3.pool.gather_sp
        drafter.stage(drafter.host_inputs_blocks([ring_dummy(users)] * dec3.sp))
        return drafter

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
        # before the capture: the full chunk's and the warm-up prompt's configs, kept for the run (and, under the
        # prefill wave, every chunk length of its captured prompt lengths)
        lengths = {self.pipe.stages[0].chunk, *self._chunk_lengths(int(prompt.numel()))}
        if self.wave is not None:
            for n in WAVE_LENGTHS:
                lengths.update(self._chunk_lengths(n))
        self._padding_configs(sorted(lengths), pin=True)
        if self.wave is not None:  # the wave's fixed buffers, before the decode capture (tests/v41/pp4_wave)
            self.wave.prepare(WAVE_LENGTHS)
        states = self.prefill_sets[0]
        self.pipe.prefill(prompt, 1, states=states)
        if self.drafter is not None:
            self._warmup_spec(prompt, states)
            logger.info(f"DeepSeek-V4.1-Flash PP4: speculative warm-up (K {SPEC_K}) in {time.time() - t0:.0f} s")
        elif self.dg is not None:
            # every group's decoders joined on slot 0 from the warm-up prompt and stepped serially: two eager steps
            # and the capture, one group after another (test_v41_pp4_decode.run_microbatches' warm-up)
            for g in self.dg.groups:
                for dec, state in zip(g, states, strict=True):
                    dec.join(0, prompt, state)
            for m in range(N_GROUPS):
                token = int(prompt[-1])
                if SAMPLE_ON_DEVICE:
                    # stage 3's two variants: both variants' eager steps before either capture (the logits variant's
                    # capture then the sampled one's; stages 0 to 2 capture with the first and replay after). Six
                    # steps, where the plain warm-up takes ``steps``: the pools' step count is then set back to what
                    # the plain warm-up leaves, because the window ring is indexed by it (a user's ring rotation is the
                    # pool's step at its join, and the attention sums in that order), so the served
                    # history is the host path's
                    base = [dec.pool.step for dec in self.dg.groups[m]]
                    greedy = {0: (1, 0.0, 0.0)}
                    for sampled in (False, False, True, True, False, True):
                        out = self.dg.serial_step(m, {0: token}, greedy if sampled else None)[0]
                        token = int(out) if sampled else int(out.argmax())
                    for dec, b in zip(self.dg.groups[m], base, strict=True):
                        dec.pool.step = b + steps
                    continue
                for _ in range(steps):
                    token = int(self.dg.serial_step(m, {0: token})[0].argmax())
            for g in self.dg.groups:
                for dec in g:
                    dec.leave(0)
            logger.info(
                f"DeepSeek-V4.1-Flash PP4: decode groups' warm-up in {time.time() - t0:.0f} s; pool steps "
                f"{[[dec.pool.step for dec in g] for g in self.dg.groups]}"
            )
        else:
            for dec, state in zip(self.decoders, states, strict=True):
                dec.join(0, prompt, state)
            token = int(prompt[-1])
            for _ in range(steps):
                out = self._step({0: token}, {0: (1, 0.0, 0.0)} if SAMPLE_ON_DEVICE else None)[0]
                token = int(out) if SAMPLE_ON_DEVICE else int(out.argmax())
            for dec in self.decoders:
                dec.leave(0)
            logger.info(f"DeepSeek-V4.1-Flash PP4: warm-up in {time.time() - t0:.0f} s")
        if self.wave is not None:  # the prefill captures, after every other capture
            t1 = time.time()
            self.wave.capture(WAVE_LENGTHS)
            from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import dram_bytes

            logger.info(
                f"DeepSeek-V4.1-Flash PP4: prefill wave for lengths {WAVE_LENGTHS} captured in {time.time() - t1:.0f} s; "
                f"DRAM a chip by stage {[dram_bytes(st.mesh_device) for st in self.pipe.stages]}"
            )

    def _warmup_spec(self, prompt: torch.Tensor, states: list) -> None:
        """The round's warm-up (TT_V41_PP4_SPEC_K): every slot joined from the warm-up prompt (the idle slots of
        every uniform step), then the uniform plain step of every slot and the one-slot round on slot 0, each run
        eagerly (``warmup`` steps each, both before either capture), then each captured and replayed once, and only
        then the draft call. Nothing is committed: every slot stays at the prompt's end, the warm-up's writes past
        it."""
        n = self.decoders[0].num_slots
        for slot in range(n):
            for dec, state in zip(self.decoders, states, strict=True):
                dec.join(slot, prompt, state)
        users = self.decoders[0].users
        self.drafter.load_rings_from_device(states[-1].dspark_rings, start=int(prompt.numel()), user=0, rank=0)
        token = int(prompt[-1])
        greedy = (1, 0.0, 0.0)
        uniform = {slot: [token] for slot in range(n)}
        block = {0: [token] + [SPEC_PAD] * SPEC_K}
        # every layout's eager steps before the first capture, then each layout's capture and a replay: a memo the
        # round's eager path builds (the index sources' split-selection constants of its merged selection,
        # TtV41Indexer._split_const) must exist before the uniform step's capture, or it takes that capture's freed
        # intermediates and every uniform replay rewrites it
        # (every lone round after a multi-live step decoded garbage)
        for _ in range(self.decoders[0].warmup):
            self._step(uniform, {slot: greedy for slot in uniform})
        for _ in range(self.decoders[0].warmup):
            self._step(block, {0: greedy})
        for _ in range(2):
            self._step(uniform, {slot: greedy for slot in uniform})
        for _ in range(2):
            self._step(block, {0: greedy})
        d3 = self.decoders[-1]
        p = d3.position(0)
        self.drafter.trace = True
        for _ in range(self.drafter.warmup + 2):
            self._draft({0: (0, token, p, [(d3.rows[0][0], p)])}, users)
        for dec in self.decoders:
            for slot in range(n):
                dec.pending_carry.pop(slot, None)

    def _draft(self, entries: dict, users: int) -> dict:
        """One stage-3 draft call: ``entries`` slot -> (user, token, position, taps), the idle ranks padded ->
        slot -> its K next drafts."""
        from models.demos.deepseek_v3_d_p.tests.v41.pp4_spec import draft_calls, pad_entries

        d3 = self.decoders[-1]
        by_rank: list = [[] for _ in range(d3.sp)]
        for slot, (u, token, position, taps) in entries.items():
            by_rank[slot // users].append({"user": u, "token": token, "position": position, "taps": taps})
        rec: dict = {}
        got = draft_calls(self.drafter, d3, pad_entries(by_rank, users), rec)
        self.last_draft = rec
        return {slot: got[(slot // users, e[0])][:SPEC_K] for slot, e in entries.items()}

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
        self.req_gens.pop(key, None)
        self.prompt_sha.pop(key, None)
        if self.dg is not None:
            self.short.pop(key, None)
            # the slot is free in the books at once; a group in flight still steps its row, whose token the plugin
            # drops, and no join happens before the next drain
            got = self.gk.pop(key, None)
            if got is not None:
                self.gfree[got[0]].append(got[1])
            return
        slot = self.slots.pop(key, None)
        if slot is not None:
            self.free.append(slot)
        self.pending.pop(key, None)

    def prefill_forward(
        self, tokens, page_table, kv_cache=None, enable_trace=False, prompt_lens=None, start_pos=None, **kwargs
    ):
        """Whole prompts only: every row starts at 0 and ends at its prompt length. -> fp32 [B, 1, vocab]."""
        assert kwargs.get("sampling_params") is None, "PP4: host sampling only"
        if SAMPLE_ON_DEVICE:  # the seed rule's prompt hash (the module docstring)
            for b in range(tokens.shape[0]):
                key = self._key(page_table, b)
                if key:
                    n = int(prompt_lens[b]) if prompt_lens is not None else int(tokens.shape[1])
                    self.prompt_sha[key] = _sha1_ids(tokens[b, :n])
                    self.req_gens.pop(key, None)
        if self.dg is not None:
            return self._prefill_forward_groups(tokens, page_table, prompt_lens, start_pos, kwargs.get("decode_groups"))
        if self.wave is not None and self.wave_on:
            return self._prefill_forward_wave(tokens, page_table, prompt_lens, start_pos)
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

    def _prefill_forward_wave(self, tokens, page_table, prompt_lens, start_pos):
        """``prefill_forward`` under TT_V41_PP4_PREFILL_WAVE (the module docstring): the call's covered prompts as
        one wave (every prompt joined stage by stage inside it), then any other prompt serially on set 1, joined at
        once. -> fp32 [B, 1, vocab]."""
        rows = tokens.shape[0]
        out = torch.zeros(rows, 1, C.VOCAB_SIZE, dtype=torch.float32)
        reqs = []
        for b in range(rows):
            key = self._key(page_table, b)
            if key == 0:
                continue
            n = int(prompt_lens[b]) if prompt_lens is not None else int(tokens.shape[1])
            s = int(start_pos[b]) if start_pos is not None else 0
            assert s == 0, f"PP4 prefills a whole prompt in one call (start_pos {s}): raise max_num_batched_tokens"
            assert n >= C.SLIDING_WINDOW, f"a prompt of {n}: decode needs a full window"
            reqs.append((b, key, n, tokens[b, :n].to(torch.int64)))
        t0 = time.time()
        resident = len(self.slots)
        for other in list(self.pending):  # neither set may hold a request still pending
            self._join(other)
        # every request's slot in row order, as the serial path's joins take them
        slot_of = {q[1]: self._take_slot() for q in reqs}
        waved = [q for q in reqs if self.wave.covers(q[2])]
        rest = [q for q in reqs if not self.wave.covers(q[2])]
        wave_rec = None
        if waved:
            states = self.prefill_sets[0]

            def joined(r: int, s: int) -> None:  # prompt r's last chunk has left stage s: its join there
                _, key, _, prompt = waved[r]
                self._join_stage(s, slot_of[key], prompt, states[s])

            logits = self.wave.run([q[3] for q in waved], joined)
            for r, (b, key, _, _) in enumerate(waved):
                out[b, 0] = logits[r][-1]
                self.slots[key] = slot_of[key]
            wave_rec = dict(self.wave.last)
        for b, key, n, prompt in rest:  # the serial eager prefill of today, on set 1, joined at once
            states = self.prefill_sets[1]
            self._padding_configs(self._chunk_lengths(n))
            try:
                logits, _ = self.pipe.prefill(prompt, 1, states=states)
            finally:  # the prefill synchronized its last stage: every MoE of the request has read its config
                self._free_padding_configs()
            for s, state in enumerate(states):
                self._join_stage(s, slot_of[key], prompt, state)
            self.slots[key] = slot_of[key]
            out[b, 0] = logits[-1]
        dt = time.time() - t0
        self.last = {"prefill_tokens": sum(q[2] for q in reqs), "prefill_s": round(dt, 3), "wave": wave_rec}
        logger.info(
            f"PP4 prefill call: {len(reqs)} prompts {[q[2] for q in reqs]}, {len(waved)} waved, {len(rest)} serial "
            f"(lengths {sorted({q[2] for q in rest})}), {resident} resident; {dt:.3f} s; wave {wave_rec}"
        )
        return out

    # --- the served overlap (TT_V41_PP4_DECODE_GROUPS) ----------------------------------------------------------
    def _group_of(self, given, b: int) -> int:
        """Row ``b``'s group: the plugin's (``decode_groups``), else the least-loaded (ties to the lowest index)."""
        if given is not None:
            m = int(given[b])
            assert 0 <= m < N_GROUPS, m
            return m
        load = [sum(1 for g, _ in self.gk.values() if g == m) for m in range(N_GROUPS)]
        return min(range(N_GROUPS), key=lambda m: (load[m], m))

    def _take_group_slot(self, key: int, m: int) -> int:
        """Group ``m``'s slot for ``key``: the last freed (7 down to 0 at first, as the serial path's ``_take_slot``
        takes 31 down to 0); an empty group first takes the largest step count of the groups' pools, every stage."""
        assert self.gfree[m], f"group {m} has no free slot"
        if not any(g == m for g, _ in self.gk.values()):
            for s in range(STAGES):
                step = max(self.dg.groups[g][s].pool.step for g in range(N_GROUPS))
                self.dg.groups[m][s].pool.step = step
        slot = self.gfree[m].pop()
        self.gk[key] = (m, slot)
        return slot

    def _prefill_forward_groups(self, tokens, page_table, prompt_lens, start_pos, given):
        """``prefill_forward`` under TT_V41_PP4_DECODE_GROUPS: the pipeline drained, then the call's prompts as a wave
        (TT_V41_PP4_PREFILL_WAVE; any prompt it does not cover serially on set 1) or one after another serially, each
        joined into its group's slot in this call. -> fp32 [B, 1, vocab]."""
        t0 = time.time()
        self.dg.drain()
        drained = time.time() - t0
        rows = tokens.shape[0]
        out = torch.zeros(rows, 1, C.VOCAB_SIZE, dtype=torch.float32)
        reqs = []
        for b in range(rows):
            key = self._key(page_table, b)
            if key == 0:
                continue
            n = int(prompt_lens[b]) if prompt_lens is not None else int(tokens.shape[1])
            s = int(start_pos[b]) if start_pos is not None else 0
            assert s == 0, f"PP4 prefills a whole prompt in one call (start_pos {s}): raise max_num_batched_tokens"
            assert key not in self.gk, f"request {key} prefilled twice"
            m = self._group_of(given, b)
            reqs.append((b, key, n, tokens[b, :n].to(torch.int64), m, self._take_group_slot(key, m)))
        waved = [
            q
            for q in reqs
            if self.wave is not None and self.wave_on and q[2] >= C.SLIDING_WINDOW and self.wave.covers(q[2])
        ]
        rest = [q for q in reqs if q not in waved]
        wave_rec = None
        if waved:
            states = self.prefill_sets[0]

            def joined(r: int, s: int) -> None:  # prompt r's last chunk has left stage s: its join there
                _, _, _, prompt, m, slot = waved[r]
                self.dg.groups[m][s].join(slot, prompt, states[s])

            logits = self.wave.run([q[3] for q in waved], joined)
            for r, q in enumerate(waved):
                out[q[0], 0] = logits[r][-1]
            wave_rec = dict(self.wave.last)
        for b, key, n, prompt, m, slot in rest:  # the serial eager prefill, joined at once
            states = self.prefill_sets[1 if self.wave is not None else 0]
            self._padding_configs(self._chunk_lengths(n))
            try:
                logits, _ = self.pipe.prefill(prompt, 1, states=states)
            finally:  # the prefill synchronized its last stage: every MoE of the request has read its config
                self._free_padding_configs()
            if n < C.SLIDING_WINDOW:  # a short prompt: its slot unjoined, its steps prefills (the module docstring)
                self.short[key] = _Short([int(t) for t in prompt.tolist()], m, slot)
            else:
                for s, state in enumerate(states):
                    self.dg.groups[m][s].join(slot, prompt, state)
            out[b, 0] = logits[-1]
        dt = time.time() - t0
        self.last = {"prefill_tokens": sum(q[2] for q in reqs), "prefill_s": round(dt, 3), "wave": wave_rec}
        logger.info(
            f"PP4 prefill call: {len(reqs)} prompts {[q[2] for q in reqs]}, {len(waved)} waved, {len(rest)} serial "
            f"(lengths {sorted({q[2] for q in rest})}); groups {[q[4] for q in reqs]} slots {[q[5] for q in reqs]}; "
            f"drain {drained:.3f} s; {dt:.3f} s; resident {len(self.gk)}; wave {wave_rec}"
        )
        return out

    def _short_steps(self, tokens, page_table, start_pos, params) -> dict:
        """The call's rows of short requests (``self.short``; the module docstring), each one step by a prefill of
        its whole sequence on the serial set, the pipeline drained first; a sequence that reaches the window joins
        its slot from that prefill. -> batch row -> its next token (``params``: drawn by the served law) or fp32
        logits."""
        rows = {b: self._key(page_table, b) for b in range(tokens.shape[0])}
        rows = {b: key for b, key in rows.items() if key in self.short}
        if not rows:
            return {}
        t0 = time.time()
        self.dg.drain()
        drained = time.time() - t0
        host = {}
        for b, key in rows.items():
            req = self.short[key]
            assert start_pos is None or int(start_pos[b]) == len(req.ids), (int(start_pos[b]), len(req.ids))
            req.ids.append(int(tokens[b, 0]))
            n = len(req.ids)
            prompt = torch.tensor(req.ids, dtype=torch.int64)
            t1 = time.time()
            states = self.prefill_sets[1 if self.wave is not None else 0]
            self._padding_configs(self._chunk_lengths(n))
            try:
                logits, _ = self.pipe.prefill(prompt, 1, states=states)
            finally:  # the prefill synchronized its last stage: every MoE of the request has read its config
                self._free_padding_configs()
            joined = n >= C.SLIDING_WINDOW
            if joined:
                m, slot = req.group, req.slot
                if not any(g == m and k not in self.short for k, (g, _) in self.gk.items()):
                    # the group has no joined request: as _take_group_slot, it first takes the groups' largest step
                    for s in range(STAGES):
                        self.dg.groups[m][s].pool.step = max(self.dg.groups[g][s].pool.step for g in range(N_GROUPS))
                for s, state in enumerate(states):
                    self.dg.groups[m][s].join(slot, prompt, state)
                del self.short[key]
            row = logits[-1]
            if params is not None:
                k, p, temperature = self._sampling(params, b)
                gen = self._gen_for(key, params, b)
                u = float(torch.rand(1, generator=gen, dtype=torch.float64)) if gen is not None else 0.0
                host[b] = spec_sample.draw(spec_sample.served_probs(row.tolist(), k, p, temperature), u)
            else:
                host[b] = row
            where = f"joined group {req.group} slot {req.slot}" if joined else "not joined"
            drew = f"; drew {host[b]}" if params is not None else ""
            logger.info(
                f"PP4 short prompt: request {key} at {n} tokens, prefilled in {time.time() - t1:.3f} s (drain "
                f"{drained:.3f} s); {where}{drew}"
            )
        return host

    def _decode_forward_groups(self, tokens, page_table, start_pos, read_from_device: bool, params=None):
        """``decode_forward`` under TT_V41_PP4_DECODE_GROUPS: one group's rows, one tick -> a ticket
        (``read_from_device=False``) or, read now, fp32 [B, 1, vocab] (``params``, the plugin's device sampling
        parameters: a sampled ticket, ``[B]`` int32 ids)."""
        rows = tokens.shape[0]
        host = self._short_steps(tokens, page_table, start_pos, params) if self.short else {}
        step, where, m = {}, {}, None
        keys = {}
        for b in range(rows):
            key = self._key(page_table, b)
            if key == 0 or b in host:
                continue
            g, slot = self.gk[key]
            assert m is None or g == m, f"a decode call of two groups ({m}, {g})"
            m = g
            step[slot] = int(tokens[b, 0])
            where[b] = slot
            keys[b] = key
        sampling = None
        if params is not None:
            sampling = {
                slot: (*self._sampling(params, b), self._gen_for(keys[b], params, b)) for b, slot in where.items()
            }
        if m is None:
            ticket = None
        else:
            if m in self.dg.inflight:  # the plugin never does this; resolved here (the output is kept) to stay exact
                logger.warning(f"PP4 decode groups: group {m} called while in flight; flushing it first")
                self.dg.resolve(self.dg.inflight[m])
            for b, slot in where.items():
                user = self.dg.groups[m][0].slots[slot]
                assert start_pos is None or int(start_pos[b]) == user.position, (int(start_pos[b]), user.position)
            ticket = self.dg.tick(m, step, sampling)
            ticket.rows, ticket.num_rows = where, rows
        if host:  # the call's short rows, answered on the host (the module docstring)
            ticket = _HostRows(ticket if ticket is not None else rows, host, rows, params is not None)
        if read_from_device:
            return self.process_decode_output_host(ticket if ticket is not None else rows, is_tokens=params is not None)
        return ticket if ticket is not None else rows

    def process_decode_output_host(self, tt_out, is_tokens=False):
        """The deferred readback of a ``decode_forward(read_from_device=False)`` under TT_V41_PP4_DECODE_GROUPS: the
        ticket's logits once its group has left stage 3 -> fp32 [B, 1, vocab] in the call's row order (idle rows
        zero); a sampled ticket (``is_tokens``, the plugin's ``perform_device_sampling``) -> its ids ``[B]`` int32;
        an int (a call with no live row) -> that many zero rows."""
        if isinstance(tt_out, _HostRows):
            assert is_tokens == tt_out.sampled, f"PP4 short rows: sampled={tt_out.sampled}, read is_tokens={is_tokens}"
            out = self.process_decode_output_host(tt_out.inner, is_tokens=is_tokens)
            for b, v in tt_out.rows.items():
                if is_tokens:
                    out[b] = int(v)
                else:
                    out[b, 0] = v
            return out
        if isinstance(tt_out, int):
            if is_tokens:
                return torch.zeros(tt_out, dtype=torch.int32)
            return torch.zeros(tt_out, 1, C.VOCAB_SIZE, dtype=torch.float32)
        assert is_tokens == (tt_out.sampling is not None), (
            f"PP4 decode groups: a {'sampled' if tt_out.sampling is not None else 'logits'} ticket read with "
            f"is_tokens={is_tokens}"
        )
        got = self.dg.resolve(tt_out)
        if is_tokens:
            ids = torch.zeros(tt_out.num_rows, dtype=torch.int32)
            for b, slot in tt_out.rows.items():
                ids[b] = int(got[slot])
            return ids
        out = torch.zeros(tt_out.num_rows, 1, C.VOCAB_SIZE, dtype=torch.float32)
        for b, slot in tt_out.rows.items():
            out[b, 0] = got[slot]
        return out

    def _join_stage(self, s: int, slot: int, prompt: torch.Tensor, state) -> None:
        """Stage ``s``'s part of a join (``_join``): the state into the slot's pool, and on the last stage under the
        round the drafter's rings."""
        self.decoders[s].join(slot, prompt, state)
        if s == STAGES - 1 and self.drafter is not None:
            users = self.decoders[0].users
            self.drafter.load_rings_from_device(
                state.dspark_rings, start=int(prompt.numel()), user=slot % users, rank=slot // users
            )

    def _take_slot(self) -> int:
        """The decode slot a joining request takes: under the round the lowest free one (slot 0 is the captured
        round's), else the last freed, else the least recently used request's."""
        if self.drafter is not None and self.free:
            slot = min(self.free)
            self.free.remove(slot)
            return slot
        return self.free.pop() if self.free else self.slots.popitem(last=False)[1]

    def _join(self, key: int) -> int:
        if key in self.slots:
            return self.slots[key]
        states, prompt = self.pending.pop(key)
        slot = self._take_slot()
        for dec, state in zip(self.decoders, states, strict=True):
            dec.join(slot, prompt, state)
        if self.drafter is not None:
            users = self.decoders[0].users
            self.drafter.load_rings_from_device(
                states[-1].dspark_rings, start=int(prompt.numel()), user=slot % users, rank=slot // users
            )
        self.slots[key] = slot
        return slot

    def _step(self, tokens: dict, sampling: dict | None = None) -> dict:
        """One token for ``tokens`` (slot -> token, or a verify block) through the four stages, serially; slot -> fp32
        logits, or (sampling on the device: ``sampling`` slot -> (top_k, top_p, temperature)) the sampled ids."""
        recv, out = None, None
        for s, dec in enumerate(self.decoders):
            if s:
                for name, buf in dec.inb.items() if recv is not None else ():
                    ttnn.copy(recv[name], buf)
                dec.candidates_in = self.decoders[s - 1].candidates_out
            out = dec.decode(tokens, sampling) if SAMPLE_ON_DEVICE else dec.decode(tokens)
            if s < STAGES - 1:
                # V41_PP4_CARRY=fabric: the steps carry their own crossings
                recv = None if pp4_decode.FABRIC else self.pipe.carry_decode(s, dec.outb)
        return out

    def decode_forward(
        self, tokens, page_table, kv_cache=None, start_pos=None, enable_trace=False, read_from_device=True, **kwargs
    ):
        """-> fp32 [B, 1, vocab] on the host; idle rows (key 0) are zeros. Sampling on the device (``sampling_params``
        given): the sampled ids [B] int32, or under the round ``[B, 1 + K]`` int32, each row's emitted tokens and -1
        past them."""
        params = kwargs.get("sampling_params")
        if self.dg is not None:  # the groups take either: a sampled call or the plugin's host fallback
            assert params is None or SAMPLE_ON_DEVICE, "PP4 decode groups: sampling_params without the device sampler"
            return self._decode_forward_groups(tokens, page_table, start_pos, read_from_device, params)
        assert (params is not None) == SAMPLE_ON_DEVICE, (
            f"PP4: the decode step samples {'on the device' if SAMPLE_ON_DEVICE else 'on the host'}; sampling_params "
            f"{'given' if params is not None else 'missing'}"
        )
        if self.drafter is not None:
            return self._decode_forward_spec(tokens, page_table, start_pos, params)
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
        sampling = None
        if SAMPLE_ON_DEVICE:
            sampling = {
                slot: (*self._sampling(params, b), self._gen_for(self._key(page_table, b), params, b))
                for b, slot in where.items()
            }
        if SAMPLE_ON_DEVICE:
            out = torch.zeros(rows, dtype=torch.int32)
        else:
            out = torch.zeros(rows, 1, C.VOCAB_SIZE, dtype=torch.float32)
        if step:
            t0 = time.time()
            logits = self._step(step, sampling)
            for b, slot in where.items():
                if SAMPLE_ON_DEVICE:
                    out[b] = int(logits[slot])
                else:
                    out[b, 0] = logits[slot]
            self.last = {"decode_rows": len(step), "decode_s": round(time.time() - t0, 4)}
        return out

    @staticmethod
    def _sampling(params, b: int) -> tuple:
        """Row ``b``'s (top_k, top_p, temperature) of the plugin's device ``sampling_params``."""

        def at(v):
            if isinstance(v, (list, tuple)):
                return v[b]
            return v[b].item() if hasattr(v, "shape") and len(v.shape) else v

        penalty = getattr(params, "repetition_penalty", 1.0)
        assert float(at(penalty) if penalty is not None else 1.0) == 1.0, "PP4 device sampling: no repetition penalty"
        return int(at(params.top_k)), float(at(params.top_p)), float(at(params.temperature))

    def _gen_for(self, key: int, params, b: int):
        """Row ``b``'s request generator (the module docstring's seed rule), made at its first sampled step; None
        for a greedy row (it draws nothing)."""
        if float(self._sampling(params, b)[2]) <= 0:
            return None
        g = self.req_gens.get(key)
        if g is None:
            seeds = getattr(params, "seed", None)
            seed = seeds[b] if isinstance(seeds, (list, tuple)) else None
            if seed is None and os.environ.get("V41_SAMPLE_SEED"):
                import hashlib

                text = f"{os.environ['V41_SAMPLE_SEED']}:{self.prompt_sha.get(key, key)}"
                seed = int(hashlib.sha1(text.encode()).hexdigest()[:15], 16)
            g = torch.Generator()
            g.manual_seed(int(seed) if seed is not None else int(torch.randint(1, 2**62, (1,)).item()))
            self.req_gens[key] = g
        return g

    def _decode_forward_spec(self, tokens, page_table, start_pos, params) -> torch.Tensor:
        """``decode_forward`` under TT_V41_PP4_SPEC_K (the module docstring): one live request on a slot whose block
        fits its rank runs a round; otherwise every slot of the pool steps one plain row (the live ones committed)."""
        K, users = SPEC_K, self.decoders[0].users
        rows = tokens.shape[0]
        ragged = tokens.shape[1] > 1
        assert not ragged or tokens.shape[1] == 1 + K, (tuple(tokens.shape), K)
        out = torch.full((rows, 1 + K), -1, dtype=torch.int32) if ragged else torch.zeros(rows, dtype=torch.int32)
        self.last_drafts = {}
        live, given = {}, {}
        for b in range(rows):
            key = self._key(page_table, b)
            if key == 0:
                continue
            slot = self._join(key)
            self.slots.move_to_end(key)
            pos = self.decoders[0].position(slot)
            assert start_pos is None or int(start_pos[b]) == pos, (int(start_pos[b]), pos)
            live[slot] = b
            given[slot] = [int(t) for t in tokens[b, 1:].tolist() if int(t) >= 0] if ragged else []
        if not live:
            return out
        t0 = time.time()
        d3 = self.decoders[-1]
        if ragged and len(live) == 1 and next(iter(live)) == 0:  # the round's one capture is slot 0's block
            ((slot, b),) = live.items()
            drafts = given[slot][:K]
            block = [int(tokens[b, 0])] + drafts + [SPEC_PAD] * (K - len(drafts))
            res = self._step({slot: block}, {slot: self._sampling(params, b)})[slot]
            a, emitted = d3.accept(block[: 1 + len(drafts)], res[: 1 + len(drafts)])
            p = d3.position(slot)
            for dec in self.decoders:
                dec.commit(slot, a)
            taps = [(d3.rows[slot][j], p + j) for j in range(a + 1)]
            nxt = self._draft({slot: (slot % users, int(emitted[-1]), p + a, taps)}, users)[slot]
            out[b, : len(emitted)] = torch.tensor(emitted, dtype=torch.int32)
            self.last_drafts[b] = list(nxt)
            self.spec_stats["rounds"] += 1
            self.spec_stats["accepted"] += a
            self.spec_stats["emitted"] += len(emitted)
            self.last = {"decode_rows": 1, "round": True, "accepted": a, "decode_s": round(time.time() - t0, 4)}
            return out
        # every slot one plain row: the live ones' tokens, the idle slots at their last position, uncommitted
        step = {slot: [SPEC_PAD] for slot in range(self.decoders[0].num_slots)}
        sampling = {slot: (1, 0.0, 0.0) for slot in step}
        for slot, b in live.items():
            step[slot] = [int(tokens[b, 0])]
            sampling[slot] = self._sampling(params, b)
        res = self._step(step, sampling)
        for slot, b in live.items():
            for dec in self.decoders:
                dec.commit(slot, 0)
            if ragged:
                out[b, 0] = int(res[slot][0])
            else:
                out[b] = int(res[slot][0])
            self.last_drafts[b] = []
        for dec in self.decoders:  # the idle slots' uncommitted rows leave no carry to place
            for slot in step:
                if slot not in live:
                    dec.pending_carry.pop(slot, None)
        self.spec_stats["plain_steps"] += 1
        self.last = {"decode_rows": len(live), "round": False, "decode_s": round(time.time() - t0, 4)}
        return out

    def take_drafts(self) -> dict[int, list[int]]:
        """The model-owned round's drafts after a ``decode_forward``: row -> the drafts of its next step, once."""
        drafts, self.last_drafts = self.last_drafts, {}
        return drafts

    def read_decode_output(self, tt_out, async_read=False):
        if self.dg is not None:  # a ticket: its readback is process_decode_output_host's, no events to wait on
            return tt_out, None
        return tt_out, []
