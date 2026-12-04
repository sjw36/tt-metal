// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The raw LLK format path: the
// compute threads' per-phase format table and the shims that replace the format-reading compute API calls. The compute
// API's init / reconfig entries read the data format of an operand from per-program JIT arrays indexed by CB id
// (unpack_src_format[], unpack_dst_format[], pack_src_format[], pack_dst_format[]; chlkc_descriptors.h, genfiles.cpp:
// 868-948), so one index carries one format a program. Here every CB's four formats come from the phase
// row (skp_desc.hpp's CB entries; the stage-kernel composer writes them, tt/v41/sk_phase.py arena_tables, with data_format.cpp's rules) into a 64-entry table
// in the TRISC's own memory at every boundary (skp_fmt_apply), and each shim calls the raw tt_llk / resolved-scalar
// entry with the table's values where the API read the arrays:
//   startup(a, b, o)   compute_kernel_hw_startup(a, b, o): _llk_unpack_hw_configure_, _llk_math_hw_configure_,
//                      _llk_pack_hw_configure_, llk_pack_init_impl, llk_pack_dest_init, llk_math_pack_sync_init
//   reconf_a/b/ab      reconfig_data_format*: _llk_unpack_reconfig_data_format_srca/srcb_impl_, _llk_math_reconfig_data_format_srca/srcb_
//   pack_reconf(o)     pack_reconfig_data_format(o): _llk_pack_reconfig_data_format_
//   copy_init(cb)      copy_init(cb): llk_unpack_A_init_impl, llk_math_eltwise_unary_datacopy_init_impl, _configure_copy_zero_flag_state_
//   copy_tile(cb,i,d)  copy_tile(cb, i, d): llk_unpack_A_impl, llk_math_eltwise_unary_datacopy_impl
//   bcast_init/bcast   unary_bcast_init<COL> / unary_bcast<COL>: the same two paths with the broadcast
// The tile geometry is the constant full tile (4 faces of 16 rows, 32 x 32: every CB of these programs) and
// the page size is the CB interface's (fifo_page_size, which skp::cb_apply writes a phase). The matmul, binary, reduce
// (llk_unpack_AB_reduce_init: "format-free at the op level") and SFPU calls read no format array and stay the API's.
// The dest path of a copy is decided by the format values, as the API's own UnpackToDestEn form does on Blackhole
// (bcast.h:40-46: Float32 / UInt32 / Int32 dst -> unpack to dest), so the table's udst byte selects it.
// The eight compute phase headers call these shims at every format-reading
// site. The shim form needs SKP_SHIMS (a segment kernel under SK_ARENA defines it, kernels/skp_compute.cpp
// too); without it, and under SKP_API, every shim is the compute API's own call on the JIT arrays, so a standalone
// program's kernels and the pool's segment kernels are what they were.
#pragma once
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "tensor_shape.h"  // ckernel::TensorShape on every thread (reduce.h brought it to the headers that reduce; sk_ep / sk_tail do not)
#include "skp_desc.hpp"

namespace skp {

#if defined(SKP_API) || !defined(SKP_SHIMS)
// The bisection form: the shims are the compute API's own calls, the formats from the JIT arrays (the host declared
// the CBs: SKP_HOST_CBS); the table is unused. The same names, so the bodies do not change. Also the form of
// every kernel that does not define SKP_SHIMS.
inline void fmt_apply(const Phase&) {}
inline void startup(uint32_t a, uint32_t b, uint32_t o) { ckernel::compute_kernel_hw_startup<SrcOrder::Regular>(a, b, o); }
inline void reconf_a(uint32_t cb) { ckernel::reconfig_data_format_srca(cb); }
inline void reconf_b(uint32_t cb) { ckernel::reconfig_data_format_srcb(cb); }
inline void reconf_ab(uint32_t a, uint32_t b) { ckernel::reconfig_data_format(a, b); }
inline void pack_reconf(uint32_t o) { ckernel::pack_reconfig_data_format(o); }
inline void copy_init(uint32_t cb) { ckernel::copy_init(cb); }
inline void copy_tile(uint32_t cb, uint32_t i, uint32_t d) { ckernel::copy_tile(cb, i, d); }
inline void bcast_col_init(uint32_t cb) { ckernel::unary_bcast_init<BroadcastType::COL>(cb); }
inline void bcast_col(uint32_t cb, uint32_t i, uint32_t d) { ckernel::unary_bcast<BroadcastType::COL>(cb, i, d); }
inline void bcast_col_uninit(uint32_t cb) { ckernel::unary_bcast_uninit<BroadcastType::COL>(cb); }
#else

// the four format bytes a CB index, this thread's copy (TRISC local memory: 256 B)
inline uint32_t g_fmt[64];

inline uint32_t fmt_usrc(uint32_t cb) { return g_fmt[cb] & 0xFFu; }
inline uint32_t fmt_udst(uint32_t cb) { return (g_fmt[cb] >> 8) & 0xFFu; }
inline uint32_t fmt_psrc(uint32_t cb) { return (g_fmt[cb] >> 16) & 0xFFu; }
inline uint32_t fmt_pdst(uint32_t cb) { return (g_fmt[cb] >> 24) & 0xFFu; }
inline uint32_t fmt_page(uint32_t cb) { return get_local_cb_interface(cb).fifo_page_size; }
inline bool fmt_to_dest(uint32_t cb) {
    const uint32_t d = fmt_udst(cb);
    return d == (uint32_t)DataFormat::Float32 || d == (uint32_t)DataFormat::UInt32 || d == (uint32_t)DataFormat::Int32;
}

__attribute__((noinline)) void fmt_apply(const Phase& ph) {
    const uint32_t n = ph.ncb();
    for (uint32_t j = 0; j < n; ++j) {
        volatile tt_l1_ptr uint32_t* e = ph.cbe(j);
        const uint32_t idx = e[0] & 0xFFu;
        if (idx != CB_NONE) {
            g_fmt[idx] = e[4];
        }
    }
}

constexpr uint32_t FACE_R = 16, TILE_C = 32, NFACES = 4;
inline ckernel::TensorShape tile_shape() { return ckernel::TensorShape{FACE_R, ckernel::MAX_FACE_C_DIM, 2, 2}; }

// compute_kernel_hw_startup(a, b, o) (compute_kernel_hw_startup.h:60-79) with the table's formats; SrcOrder::Regular
// (a to SrcA, b to SrcB); the reverse order is the caller's swap of a and b
__attribute__((noinline)) void startup(uint32_t a, uint32_t b, uint32_t o) {
    UNPACK((_llk_unpack_hw_configure_<DST_ACCUM_MODE>(fmt_usrc(a), fmt_usrc(b), fmt_udst(a), fmt_udst(b), FACE_R, FACE_R, NFACES, NFACES, fmt_page(a), fmt_page(b))));
    MATH((llk_math_pack_sync_init<DST_ACCUM_MODE>()));
    MATH((_llk_math_hw_configure_<DST_ACCUM_MODE>(fmt_udst(a), fmt_udst(b))));
    PACK((_llk_pack_hw_configure_<DST_ACCUM_MODE, PackMode::Default>(fmt_psrc(o), fmt_pdst(o), fmt_page(o), FACE_R, TILE_C, NFACES, false, 0)));
    PACK((llk_pack_init_impl<PackMode::Default>(fmt_psrc(o), FACE_R, TILE_C, NFACES, 1, false)));
    PACK((llk_pack_dest_init<DST_ACCUM_MODE, PackMode::Default>(o)));
}

// reconfig_data_format_srca(cb) / _srcb(cb) / (a, b) (reconfig_data_format.h:158-220): the unconditional forms, which pass
// dim_stride_of(false) = IGNORE (the strides are not re-programmed; FACE_ROW_MAJOR here was a difference from the API)
__attribute__((noinline)) void reconf_a(uint32_t cb) {
    UNPACK((_llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE>(fmt_usrc(cb), fmt_udst(cb), fmt_page(cb), FACE_R, NFACES)));
    MATH((_llk_math_reconfig_data_format_srca_<DST_ACCUM_MODE>(fmt_udst(cb))));
}
__attribute__((noinline)) void reconf_b(uint32_t cb) {
    UNPACK((_llk_unpack_reconfig_data_format_srcb_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE>(fmt_usrc(cb), fmt_udst(cb), fmt_page(cb), FACE_R, NFACES)));
    MATH((_llk_math_reconfig_data_format_srcb_<DST_ACCUM_MODE>(fmt_udst(cb))));
}
inline void reconf_ab(uint32_t a, uint32_t b) {
    reconf_a(a);
    reconf_b(b);
}

// pack_reconfig_data_format(o)
__attribute__((noinline)) void pack_reconf(uint32_t o) {
    PACK((_llk_pack_reconfig_data_format_<DST_ACCUM_MODE>(fmt_psrc(o), fmt_pdst(o), fmt_page(o), TILE_C, NFACES, false)));
}

// copy_init(cb) (tile_move_copy.h:47-78): the dest-capable unpack form, the format deciding the path
__attribute__((noinline)) void copy_init(uint32_t cb) {
    UNPACK((llk_unpack_A_init_impl<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>(0, 0, tile_shape(), fmt_usrc(cb), fmt_udst(cb))));
    MATH((llk_math_eltwise_unary_datacopy_init_impl<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE>(NFACES, fmt_udst(cb))));
    MATH((ckernel::math::_configure_copy_zero_flag_state_(fmt_udst(cb))));
}

// copy_tile(cb, i, d) (tile_move_copy.h:126-134). noinline: inlined at every site, the format-conditional
// unpack and math paths the standalone's constant formats folded away are repeated a site (the collapse body's twenty
// sites cost 3.7 KB on the unpack thread); one copy a kernel, a call a tile
__attribute__((noinline)) void copy_tile(uint32_t cb, uint32_t i, uint32_t d) {
    UNPACK((llk_unpack_A_impl<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>(
        get_local_cb_interface(cb).fifo_rd_ptr - 1 + fmt_page(cb) * i, fmt_usrc(cb), fmt_udst(cb))));
    MATH((llk_math_eltwise_unary_datacopy_impl<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, true>(d, fmt_usrc(cb), fmt_udst(cb))));
}

// unary_bcast_init<COL>(cb) / unary_bcast<COL>(cb, i, d) (bcast.h:38-66, 95-120): the two paths by the dst format
__attribute__((noinline)) void bcast_col_init(uint32_t cb) {
    if (fmt_to_dest(cb)) {
        UNPACK((llk_unpack_A_init_impl<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, true>(0, 0, tile_shape(), fmt_usrc(cb), fmt_udst(cb))));
        MATH((llk_math_eltwise_unary_datacopy_init_impl<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::COL>(NFACES, fmt_udst(cb))));
    } else {
        UNPACK((llk_unpack_A_init_impl<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, false>(0, 0, tile_shape(), fmt_usrc(cb), fmt_udst(cb))));
        MATH((llk_math_eltwise_unary_datacopy_init_impl<unary_bcast_data_copy_type<BroadcastType::COL>, DST_ACCUM_MODE, BroadcastType::COL>(NFACES, fmt_udst(cb))));
    }
}
__attribute__((noinline)) void bcast_col(uint32_t cb, uint32_t i, uint32_t d) {
    const uint32_t addr = get_local_cb_interface(cb).fifo_rd_ptr - 1 + fmt_page(cb) * i;
    if (fmt_to_dest(cb)) {
        UNPACK((llk_unpack_A_impl<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, true>(addr, fmt_usrc(cb), fmt_udst(cb))));
        MATH((llk_math_eltwise_unary_datacopy_impl<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::COL, true>(d, fmt_usrc(cb), fmt_udst(cb))));
    } else {
        UNPACK((llk_unpack_A_impl<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, false>(addr, fmt_usrc(cb), fmt_udst(cb))));
        MATH((llk_math_eltwise_unary_datacopy_impl<unary_bcast_data_copy_type<BroadcastType::COL>, DST_ACCUM_MODE, BroadcastType::COL, false>(d, fmt_usrc(cb), fmt_udst(cb))));
    }
}

// unary_bcast_uninit<COL>(cb) (bcast.h:134-150): the math uninit by the dst format, as the init
__attribute__((noinline)) void bcast_col_uninit(uint32_t cb) {
    UNPACK((llk_unpack_A_uninit<BroadcastType::COL>()));
    if (fmt_to_dest(cb)) {
        MATH((llk_math_eltwise_unary_datacopy_uninit<BroadcastType::COL, true>()));
    } else {
        MATH((llk_math_eltwise_unary_datacopy_uninit<BroadcastType::COL, false>()));
    }
}

#endif  // SKP_API || !SKP_SHIMS

}  // namespace skp
