// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bf16 rounding of an fp32 DST tile, so that a compute kernel running with fp32 DST reproduces an op that runs with
// a bf16 DST. MODE: 0 none (the packer's own conversion), 1 round to
// nearest even, 2 truncate (toward zero), 3 round half away from zero; applied to the magnitude, the sign copied
// back. Element-local: no other element, row or tile is read.
//
// rope_tail_rnd: kernels/heads_rope.hpp's sequence (rotary_embedding_llama's ops: rotated = x @ trans,
// sin_interm = rotated * sin, cos_interm = x * cos, out = cos_interm + sin_interm) for RT = 1, with each product
// rounded by RM and the sum by RA in DST before the bf16 pack, as the op's bf16 DST rounds them.
//
// RM 4: each product is the op's own HiFi4 bf16-DST arithmetic, fitted on the host word for
// word (rope_model.py, 0 of 65,536 words): srcA's 8-bit significand cut 5 + 3 bits, srcB's 7 + 1; the
// high x high phase rounded to bf16 half away; each further phase (lo x hi, hi x lo, lo x lo) added to DST with both
// addends aligned to 3 bits past the larger one's bf16 lsb, ties toward +inf, and the sum rounded to bf16 half away.
// Computed in the SFPU from the two operands copied into fp32 DST (every step exact in fp32), so a kernel with fp32
// DST reproduces it; the FPU add that follows already matches the op's (its alignment is the same in either DST
// width, and the fp32 DST's pack rounds half away). Element-local: no other element, row or tile is read.
//
// The computation is a sequence of small SFPU passes over DST slots: one function holding both operands,
// their four parts and the phase accumulator exceeded the SFPU's registers ("too few lregs to hold live values";
// the SFPI compiler does not spill). Four slots only: with fp32 DST in half-sync the math's half of DST
// holds four tiles, not eight, and slots past 3 are the packer's half (a write there came out as garbage). Slots: 0 a,
// 1 b (whole; a part, high or low bits, is cut on the fly), 2 the accumulator, 3 a phase's exact product. The pair's
// larger exponent is recomputed in each align pass rather than stored: the four partial products carry the sign of
// a * b, so the accumulator's magnitude only grows, and a partial product is at most 2^-4 of it, so aligning the
// product cannot raise its exponent past the accumulator's and the larger exponent is the same before and after.

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int MODE, int ITERATIONS = 8>
inline void ska_round_bf16() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vInt w = sfpi::as<sfpi::vInt>(sfpi::abs(v));
        if constexpr (MODE == 1) {
            w = w + 0x7FFF + ((w >> 16) & 1);
        } else if constexpr (MODE == 3) {
            w = w + 0x8000;
        }
        w = w & static_cast<int>(0xFFFF0000u);
        sfpi::dst_reg[0] = sfpi::copysgn(sfpi::as<sfpi::vFloat>(w), v);
        sfpi::dst_reg++;
    }
}

// bf16 half away from zero, on the magnitude's bits
sfpi_inline sfpi::vFloat ska_bf16_rha(sfpi::vFloat v) {
    sfpi::vInt w = sfpi::as<sfpi::vInt>(sfpi::abs(v));
    w = (w + 0x8000) & static_cast<int>(0xFFFF0000u);
    return sfpi::copysgn(sfpi::as<sfpi::vFloat>(w), v);
}

constexpr int SKA_T = 32;  // a tile's stride in dst_reg (the library's dst_tile_size_sfpi)

// v rounded to a multiple of q = 2^(em - 10) (em an unbiased exponent: 3 bits past a bf16 lsb at em), ties toward
// +inf. j = em - exexp(v) + 13 is the number of low significand bits dropped (at least 13, as em >= exexp(v)); at
// 24 |v| is in [q / 2, q), past it below q / 2. v = 0 gives 0 (the caller sets j past 24).
sfpi_inline sfpi::vFloat ska_align3(sfpi::vFloat v, sfpi::vInt j) {
    sfpi::vFloat out = 0.0f;
    v_if(j < 24) {
        sfpi::vInt half = sfpi::as<sfpi::vInt>(sfpi::shft(sfpi::vUInt(1), j - 1));
        sfpi::vInt r = sfpi::as<sfpi::vInt>(sfpi::abs(v)) + half;
        v_if(v < 0.0f) { r = r - 1; }
        v_endif;
        r = r & (sfpi::vInt(0) - (half + half));
        out = sfpi::copysgn(sfpi::as<sfpi::vFloat>(r), v);
    }
    v_elseif(j == 24) {
        sfpi::vInt r = (sfpi::as<sfpi::vInt>(sfpi::abs(v)) & 0x7F800000) + 0x800000;
        out = sfpi::copysgn(sfpi::as<sfpi::vFloat>(r), v);
        v_if(v < 0.0f) {
            v_if((sfpi::as<sfpi::vInt>(sfpi::abs(v)) & 0x7FFFFF) == 0) { out = 0.0f; }
            v_endif;
        }
        v_endif;
    }
    v_endif;
    return out;
}

// the high part of a bf16 value held in fp32 (MASK keeps the significand's top bits), or the rest (exact)
template <int MASK, bool LO>
sfpi_inline sfpi::vFloat ska_part(sfpi::vFloat v) {
    sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(v) & MASK);
    if constexpr (LO) {
        return v - hi;
    } else {
        return hi;
    }
}

// dst[OUT] <- part(dst[0]) * part(dst[1]), exact in fp32 (the parts have at most 7 and 5 significant bits): a's
// part is its top 5 bits (ALO = false) or the 3 below (true), b's its top 7 (BLO = false) or the 1 below (true);
// RHA rounds the product to bf16 half away (the hi x hi phase)
template <bool ALO, bool BLO, int OUT, bool RHA, int ITERATIONS = 8>
inline void ska_pass_mul() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = ska_part<static_cast<int>(0xFFF80000u), ALO>(sfpi::dst_reg[0]);
        sfpi::vFloat y = ska_part<static_cast<int>(0xFFFE0000u), BLO>(sfpi::dst_reg[1 * SKA_T]);
        sfpi::vFloat p = x * y;
        if constexpr (RHA) {
            p = ska_bf16_rha(p);
        }
        sfpi::dst_reg[OUT * SKA_T] = p;
        sfpi::dst_reg++;
    }
}

// dst[S] <- dst[S] aligned to 3 bits past the bf16 lsb at the larger of its exponent and dst[O]'s, ties toward +inf
template <int S, int O, int ITERATIONS = 8>
inline void ska_pass_align3() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[S * SKA_T];
        sfpi::vFloat o = sfpi::dst_reg[O * SKA_T];
        sfpi::vInt j = sfpi::exexp(o);
        sfpi::vInt ev = sfpi::exexp(v);
        v_if(ev > j) { j = ev; }
        v_endif;
        j = j - ev + 13;
        v_if(v == 0.0f) { j = 99; }
        v_endif;
        sfpi::dst_reg[S * SKA_T] = ska_align3(v, j);
        sfpi::dst_reg++;
    }
}

// dst[ACC] <- dst[ACC] + dst[P] (exact: both multiples of the same q, under 2^(em + 2)), rounded to bf16 half away
template <int ACC, int P, int ITERATIONS = 8>
inline void ska_pass_add_rha() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat a = sfpi::dst_reg[ACC * SKA_T];
        sfpi::vFloat p = sfpi::dst_reg[P * SKA_T];
        sfpi::dst_reg[ACC * SKA_T] = ska_bf16_rha(a + p);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

// cb_out <- cb_a * cb_b as the FPU computes it at HiFi4 into a bf16 DST (a srcA, b srcB; one tile; RM 4): both
// operands copied into slots 0 and 1, the hi x hi phase rounded into slot 2, then for each further phase its exact
// product into slot 3, the product and the accumulator each aligned to the pair's larger exponent, added and
// rounded (ten passes, four DST slots)
#define SKA_PASS(FN, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, (__VA_ARGS__), 0, VectorMode::RC)))
#define SKA_PHASE(ALO, BLO)                     \
    SKA_PASS(ska_pass_mul, ALO, BLO, 3, false); \
    SKA_PASS(ska_pass_align3, 3, 2);            \
    SKA_PASS(ska_pass_align3, 2, 3);            \
    SKA_PASS(ska_pass_add_rha, 2, 3)
template <uint32_t cb_a, uint32_t cb_b, uint32_t cb_out>
ALWI void ska_phase_mul_tile() {
    reconfig_data_format_srca(cb_a);
    copy_init(cb_a);
    MATH((SFPU_UNARY_INIT(unused)));
    tile_regs_acquire();
    copy_tile(cb_a, 0, 0);
    reconfig_data_format_srca(cb_b);
    copy_init(cb_b);
    copy_tile(cb_b, 0, 1);
    SKA_PASS(ska_pass_mul, false, false, 2, true);  // hi x hi, rounded to bf16
    SKA_PHASE(true, false);                         // lo x hi
    SKA_PHASE(false, true);                         // hi x lo
    SKA_PHASE(true, true);                          // lo x lo
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(2, cb_out, 0);
    tile_regs_release();
}
#undef SKA_PHASE
#undef SKA_PASS

template <uint32_t MODE>
ALWI void ska_round(uint32_t dst) {
    if constexpr (MODE != 0 && MODE != 4) {
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ska_round_bf16, (MODE, 8), dst, VectorMode::RC)));
    }
}

template <
    uint32_t RM,
    uint32_t RA,
    uint32_t cb_x,
    uint32_t cb_cos,
    uint32_t cb_sin,
    uint32_t cb_trans,
    uint32_t cb_rot,
    uint32_t cb_sini,
    uint32_t cb_cosi,
    uint32_t cb_out>
ALWI void rope_tail_rnd() {
    DataflowBuffer x(cb_x);
    DataflowBuffer rot(cb_rot);
    DataflowBuffer sini(cb_sini);
    DataflowBuffer cosi(cb_cosi);
    DataflowBuffer out(cb_out);
    constexpr uint32_t d0 = 0;

    x.wait_front(1);
    // rotated = x @ trans (a signed permutation: exact)
    rot.reserve_back(1);
    matmul_init(cb_x, cb_trans);
    tile_regs_acquire();
    matmul_tiles(cb_x, cb_trans, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rot, 0);
    tile_regs_release();
    rot.push_back(1);

    // sin_interm = rotated * sin
    rot.wait_front(1);
    sini.reserve_back(1);
    if constexpr (RM == 4) {
        ska_phase_mul_tile<cb_rot, cb_sin, cb_sini>();
    } else {
        mul_init(cb_rot, cb_sin, false);
        tile_regs_acquire();
        mul_tiles(cb_rot, cb_sin, 0, 0, 0);
        ska_round<RM>(d0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sini, 0);
        tile_regs_release();
    }
    sini.push_back(1);
    rot.pop_front(1);

    // cos_interm = x * cos
    cosi.reserve_back(1);
    if constexpr (RM == 4) {
        ska_phase_mul_tile<cb_x, cb_cos, cb_cosi>();
    } else {
        mul_init(cb_x, cb_cos, false);
        tile_regs_acquire();
        mul_tiles(cb_x, cb_cos, 0, 0, 0);
        ska_round<RM>(d0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_cosi, 0);
        tile_regs_release();
    }
    cosi.push_back(1);
    x.pop_front(1);

    // out = cos_interm + sin_interm
    sini.wait_front(1);
    cosi.wait_front(1);
    out.reserve_back(1);
    if constexpr (RM == 4) {
        reconfig_data_format(cb_cosi, cb_sini);
    }
    add_init(cb_cosi, cb_sini);
    tile_regs_acquire();
    add_tiles(cb_cosi, cb_sini, 0, 0, 0);
    ska_round<RA>(d0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out, 0);
    tile_regs_release();
    out.push_back(1);
    sini.pop_front(1);
    cosi.pop_front(1);
}
