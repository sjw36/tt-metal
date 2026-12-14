# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The Engram chain's fused programs against the chain of record, on stage 0's 8 chips.
A probe: nothing here is on the served path.

* (a) R on every (e4m3, e8m0) code pair: the chunk's first 256 lookups have all 8 scales equal to their row number and
  the values 0..255; the rest random bytes. ``rows()`` fused against ``_rows_record`` word for word; every differing
  element named by its codes and classed by whether its scale code is in R's domain (all but egf.RECORD_INEXACT_SCALES).
* (b) R on real rows: ``STEPS`` decode steps a layer of random tokens through the real hash, ``USERS`` live users a
  rank, layers 1 and 14 (their real tables, mapped). Bar: 0 words.
* (c) T: ``_tail_fused`` against ``_tail_record`` word for word: real kv (from (b)) and random x; random kv; x and kv
  scaled by 1e-3 and 1e3; a zero copy and a tiny copy of x (the 1e-6 clamp, the sign); x aligned with key (sigmoid
  near saturation).
* timing: each of the record's rows chain, R, the record's tail and T traced on one step's inputs and replayed
  ``BATCHES`` x ``REPLAYS`` times, timed on the host per batch (no device profile).

The JSON at ``EGF_OUT`` holds everything. Runs with V41_ENGRAM_FUSE=r,t and V41_ENGRAM_B1C=32 (the declared value)."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41 import oracle as orc
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_flash_config import DeepSeekV41FlashConfig as cfg
from models.demos.deepseek_v3_d_p.tests.v41.galaxy_meshes import galaxy_meshes
from models.demos.deepseek_v3_d_p.tests.v41.mapping_pp4_support import carve_stages, release_stages, save_json
from models.demos.deepseek_v3_d_p.tt.v41 import engram_kernels as egf
from models.demos.deepseek_v3_d_p.tt.v41.engram import PACKED_WIDTH, EngramChunkInputs, TtV41Engram, V41EngramHash
from models.demos.deepseek_v3_d_p.tt.v41.engram_checkpoint import engram_table, load_engram_weights
from models.demos.deepseek_v3_d_p.tt.v41.weights import resolve_checkpoint

ROWS = 32
LAYERS = [int(v) for v in os.environ.get("EGF_LAYERS", "1,14").split(",")]
USERS = int(os.environ.get("EGF_USERS_PER_RANK", 4))
STEPS = int(os.environ.get("EGF_STEPS", 32))
BATCHES = int(os.environ.get("EGF_BATCHES", 3))
REPLAYS = int(os.environ.get("EGF_REPLAYS", 10))
OUT = os.environ.get("EGF_OUT")


def per_chip(t) -> list[torch.Tensor]:
    """A device tensor's shards, chip (s, t) at index s * tp + t, as raw words."""
    out = []
    for d in ttnn.get_device_tensors(t):
        a = ttnn.to_torch(d).contiguous()
        out.append(a.view({2: torch.int16, 4: torch.int32}[a.element_size()]))
    return out


def words(new, ref) -> list[int]:
    return [int((a != b).sum()) for a, b in zip(per_chip(new), per_chip(ref))]


def pairs_chunk(lookups: int, gen) -> torch.Tensor:
    """(a)'s packed rows [lookups, PACKED_WIDTH] uint16: rows 0..255 all scales r and values 0..255, then random."""
    data = torch.randint(0, 256, (lookups, 256), generator=gen, dtype=torch.int64)
    scales = torch.randint(0, 256, (lookups, 8), generator=gen, dtype=torch.int64)
    data[:256] = torch.arange(256)
    scales[:256] = torch.arange(256)[:, None]
    packed = torch.zeros(lookups, PACKED_WIDTH, dtype=torch.int64)
    packed[:, :128] = data[:, :128] | (data[:, 128:] << 8)
    packed[:, 128:132] = scales[:, :4] | (scales[:, 4:] << 8)
    return (packed - (packed >= 32768).to(torch.int64) * 65536).to(torch.int16).view(torch.uint16)


def codes(packed: torch.Tensor, cols: int, sp: int, tp: int):
    """Per chip (s, t), the [32, cols * 256] e4m3 and e8m0 codes of rows()' elements (rows replicated over TP)."""
    p = packed.view(torch.int16).to(torch.int64) & 0xFFFF
    value = torch.cat([p[:, :128] & 0xFF, p[:, :128] >> 8], dim=1)  # [lookups, 256]
    scale8 = torch.cat([p[:, 128:132] & 0xFF, p[:, 128:132] >> 8], dim=1)  # [lookups, 8]
    scale = scale8.repeat_interleave(32, dim=1)
    out = []
    for s in range(sp):
        lo = s * ROWS * cols
        v = value[lo : lo + ROWS * cols].reshape(ROWS, cols * 256)
        e = scale[lo : lo + ROWS * cols].reshape(ROWS, cols * 256)
        out += [(v, e)] * tp
    return out


def in_domain(v: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The codes R is bound to reproduce the record on: every scale code but ``egf.RECORD_INEXACT_SCALES`` (there
    the record's decode is not the exact product, and R raises on such a row)."""
    bad = torch.zeros_like(s, dtype=torch.bool)
    for code in egf.RECORD_INEXACT_SCALES:
        bad |= s == code
    return ~bad


def host_inputs(m: TtV41Engram, packed: torch.Tensor, mesh) -> EngramChunkInputs:
    per = packed.shape[0] // m.chips
    parts = [
        ttnn.Tensor(packed[c * per : (c + 1) * per].view(1, 1, per, PACKED_WIDTH), ttnn.uint16) for c in range(m.chips)
    ]
    return EngramChunkInputs(ttnn.from_host_shards(parts, ttnn.MeshShape(m.sp, m.tp)), None).to_device(mesh)


def timed(mesh, fn) -> dict:
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    per = []
    for _ in range(BATCHES):
        ttnn.synchronize_device(mesh)
        began = time.perf_counter()
        for _ in range(REPLAYS):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        per.append(1e6 * (time.perf_counter() - began) / REPLAYS)
    ttnn.release_trace(mesh, tid)
    return {"us_per_replay": per, "median": statistics.median(per)}


@pytest.mark.timeout(int(os.environ.get("EGF_TIMEOUT", 3600)))
@pytest.mark.parametrize(
    "mesh_device, device_params", galaxy_meshes(trace_region_size=256 * 1024 * 1024), indirect=True
)
def test_egf_probe(mesh_device, device_params):
    assert {"r", "t"} <= egf.FUSE, f"run with V41_ENGRAM_FUSE=r,t, not {sorted(egf.FUSE)}"
    result = {"layers": LAYERS, "users_per_rank": USERS, "steps": STEPS, "fuse": sorted(egf.FUSE)}
    meshes = carve_stages(mesh_device)
    try:
        _run(meshes[0], result)
    finally:
        if OUT:
            save_json(OUT, result)
        release_stages(mesh_device, meshes)
    bad = [k for k, v in result.get("verdict", {}).items() if not v]
    assert not bad and result.get("verdict"), f"not exact: {bad}"


def _run(mesh, result: dict) -> None:
    from transformers import AutoTokenizer

    assert os.environ.get("TT_V41_ENGRAM_MMAP") == "1", "map the table (TT_V41_ENGRAM_MMAP=1)"
    ckpt = resolve_checkpoint()
    hasher = V41EngramHash.from_tokenizer(cfg, AutoTokenizer.from_pretrained(orc.HF_SNAPSHOT))
    gen = torch.Generator().manual_seed(582)
    verdict = result["verdict"] = {}
    for layer in LAYERS:
        t0 = time.time()
        m = TtV41Engram(mesh, cfg, layer, load_engram_weights(ckpt, layer), engram_table(ckpt, layer, cfg))
        assert m.b1c_rows >= ROWS, "run with V41_ENGRAM_B1C=32 (the declared value)"
        res = result[f"L{layer}"] = {"build_s": round(time.time() - t0, 1)}
        sp, tp, cols = m.sp, m.tp, m.n_hash_cols
        lookups = sp * ROWS * cols

        # (a) every code pair
        packed = pairs_chunk(lookups, gen)
        inp = host_inputs(m, packed, mesh)
        assert m._rows_fusable(inp)
        new, ref = m.rows(inp), m._rows_record(inp)
        diffs, normal_diffs, listed = [], 0, {}
        for (v, s), a, b in zip(codes(packed, cols, sp, tp), per_chip(new), per_chip(ref)):
            d = a.view(ROWS, -1) != b.view(ROWS, -1)
            diffs.append(int(d.sum()))
            normal_diffs += int((d & in_domain(v, s)).sum())
            aw, bw = a.view(ROWS, -1).to(torch.int64) & 0xFFFF, b.view(ROWS, -1).to(torch.int64) & 0xFFFF
            for vv, ss, nn, aa, bb in zip(
                v[d].tolist(), s[d].tolist(), in_domain(v, s)[d].tolist(), aw[d].tolist(), bw[d].tolist()
            ):
                listed.setdefault((vv, ss), [aa, bb, nn])
        res["a"] = {
            "words_per_chip": diffs,
            "in_domain_words": normal_diffs,
            "differing_pairs": len(listed),
            "differing_scales": sorted({s for _, s in listed}),
            "differing_values": sorted({v for v, _ in listed}),
            "sample": [[v, s] for v, s in sorted(listed)[:64]],
            # every differing pair, [value code, scale code, fused word, record word, normal?]
            "pairs": [[v, s, *listed[(v, s)]] for v, s in sorted(listed)],
        }
        # the scale codes the layer's table holds (what R can meet in service)
        held = getattr(m.table, "table", m.table).rows[:, 128:132].view(torch.int16).to(torch.int64) & 0xFFFF
        held = torch.bincount(torch.cat([(held & 0xFF).flatten(), (held >> 8).flatten()]), minlength=256)
        res["table_scale_codes"] = {int(k): int(held[k]) for k in torch.nonzero(held).flatten().tolist()}
        verdict[f"L{layer} table"] = not set(res["table_scale_codes"]) & egf.RECORD_INEXACT_SCALES
        logger.info(f"EGF L{layer} table scale codes {res['table_scale_codes']}")
        verdict[f"L{layer} a in domain"] = normal_diffs == 0
        logger.info(
            f"EGF L{layer} (a): {res['a']['words_per_chip']} words; in domain {normal_diffs}; "
            f"{len(listed)} pairs, scales {res['a']['differing_scales'][:40]}"
        )

        # (b) real rows
        live = torch.tensor([r * ROWS + u for r in range(sp) for u in range(USERS)])
        col = hasher.layer_index(layer)
        vocab = int(hasher.token_map.numel())
        steps, seen = [], torch.zeros(256, dtype=torch.int64)
        b_words = []
        for k in range(STEPS):
            tokens = torch.randint(0, vocab, (live.numel(),), generator=gen)
            hist = hasher.token_map[
                torch.randint(0, vocab, (live.numel(), cfg.ENGRAM_MAX_NGRAM_SIZE - 1), generator=gen)
            ]
            ids_batch, _ = hasher.step(tokens, hist)
            ids = torch.zeros(sp * ROWS, cols, dtype=torch.int64)
            ids[live] = ids_batch[:, col]
            host = m.prepare_host(ids, sp * ROWS, None, live_rows=live)
            kept = host.keep.view(torch.int16).to(torch.int64) & 0xFFFF
            sc = torch.cat([kept[:, 128:132] & 0xFF, kept[:, 128:132] >> 8], dim=1)
            seen += torch.bincount(sc.flatten(), minlength=256)[:256]
            dev = host.to_device(mesh)
            w = words(m.rows(dev), m._rows_record(dev))
            b_words.append(w)
            if k < 8:
                steps.append(dev)
        nz = seen.nonzero().flatten().tolist()
        res["b"] = {
            "words_per_step": b_words,
            "scale_codes_seen": [min(nz), max(nz)] if nz else None,
            "scale_zero_seen": int(seen[0]),
            "scale_255_seen": int(seen[255]),
        }
        verdict[f"L{layer} b"] = all(sum(w) == 0 for w in b_words)
        logger.info(
            f"EGF L{layer} (b): {sum(sum(w) for w in b_words)} words over {STEPS} steps; scale codes "
            f"{res['b']['scale_codes_seen']}"
        )

        # (c) the stream half
        def stream(scale=1.0):
            x = torch.randn(1, 1, sp * ROWS, tp * m.hc * m.local, generator=gen) * scale
            return x

        def up_x(x):
            return ttnn.from_torch(
                x,
                device=mesh,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, (sp, tp), dims=(2, 3)),
            )

        def up_kv(kv):
            return ttnn.from_torch(
                kv,
                device=mesh,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, (sp, tp), dims=(2, 3)),
            )

        width_kv = tp * (m.hc + 1) * m.local
        cases = []
        real_kv = [m.kv(s) for s in steps]
        for i, kv in enumerate(real_kv):
            cases.append((f"real{i}", up_x(stream()), kv))
        rand_kv = torch.randn(1, 1, sp * ROWS, width_kv, generator=gen)
        cases += [
            ("rand", up_x(stream()), up_kv(rand_kv)),
            ("x1e-3", up_x(stream(1e-3)), up_kv(rand_kv)),
            ("x1e3", up_x(stream(1e3)), up_kv(rand_kv)),
            ("kv1e-3", up_x(stream()), up_kv(rand_kv * 1e-3)),
            ("kv1e3", up_x(stream()), up_kv(rand_kv * 1e3)),
        ]
        # per chip the columns are [copy 0 .. hc - 1] x local; chip t's slice of the global x is t * hc * local ...
        xz = stream()
        kvt = rand_kv.clone()
        for t in range(tp):
            base = t * m.hc * m.local
            xz[..., base : base + m.local] = 0.0  # copy 0: dot 0 (the clamp)
            xz[..., base + m.local : base + 2 * m.local] *= 1e-20  # copy 1: tiny
            kbase = t * (m.hc + 1) * m.local
            key2 = kvt[..., kbase + 2 * m.local : kbase + 3 * m.local]
            xz[..., base + 2 * m.local : base + 3 * m.local] = key2 * 3.0  # copy 2: aligned with its key
            xz[..., base + 3 * m.local : base + 4 * m.local] = -kvt[..., kbase + 3 * m.local : kbase + 4 * m.local]
        cases.append(("edges", up_x(xz), up_kv(kvt)))
        c_words = {}
        for name, x, kv in cases:
            c_words[name] = words(m._tail_fused(x, kv), m._tail_record(x, kv, None))
        res["c"] = c_words
        verdict[f"L{layer} c"] = all(sum(w) == 0 for w in c_words.values())
        logger.info(f"EGF L{layer} (c): {c_words}")

        # timing
        inp0, x0, kv0 = steps[0], cases[0][1], cases[0][2]
        res["time"] = {
            "rows_record": timed(mesh, lambda: m._rows_record(inp0)),
            "rows_fused": timed(mesh, lambda: m.rows(inp0)),
            "tail_record": timed(mesh, lambda: m._tail_record(x0, kv0, None)),
            "tail_fused": timed(mesh, lambda: m._tail_fused(x0, kv0)),
        }
        tm = {k: round(v["median"], 1) for k, v in res["time"].items()}
        res["saved_us"] = {
            "r": round(tm["rows_record"] - tm["rows_fused"], 1),
            "t": round(tm["tail_record"] - tm["tail_fused"], 1),
        }
        logger.info(f"EGF L{layer} time (us a replay, median): {tm}; saved {res['saved_us']}")
