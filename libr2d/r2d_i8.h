/* r2d_i8.h -- the int8 code paths libr2d's quantised GEMMs share.
 *
 * `i8_xor_sum` is the lane tree the grouped sums are closed with, and `ld16_i8` is one 16-code unit
 * of a row as four dwords. Both are order-free -- an int8 product sum is an exact integer whatever
 * tree sums it -- which is why the GEMM's decode arm may split a group over eight lanes and still
 * land on libref's bytes.
 *
 * One definition for the two units that read int8 codes: gemm_nt_q (r2d_gemm_i8a8h.hip) and the
 * routed experts' grouped GEMM (r2d_moe_i8.hip).
 */
#ifndef R2D_I8_H
#define R2D_I8_H

#include "r2d_args.h"
#include "r2d_common.h"

namespace r2d_i8 {

/* Sum of `v` over the N lanes of a group, exact for the integers an int8 group sum can take. */
template <int N>
__device__ __forceinline__ int32_t i8_xor_sum(int32_t v) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0, "lane group");
    if constexpr (N >= 2) v += (int32_t)r2d_xor_lane_u32<1>((uint32_t)v);
    if constexpr (N >= 4) v += (int32_t)r2d_xor_lane_u32<2>((uint32_t)v);
    if constexpr (N >= 8) v += (int32_t)r2d_xor_lane_u32<4>((uint32_t)v);
    if constexpr (N >= 16) v += (int32_t)r2d_xor_lane_u32<8>((uint32_t)v);
    if constexpr (N >= 32) v += (int32_t)r2d_xor_lane_u32<16>((uint32_t)v);
    return v;
}

/* 16 codes as 4 dwords. The codes are bytes, sign and all, so a plain 16-byte load is the whole
 * conversion; the byte-wise path builds the same dwords for an operand whose rows are not 16-byte
 * aligned. */
template <bool ALIGN16>
__device__ __forceinline__ void ld16_i8(const int8_t* __restrict__ p, uint32_t* d) {
    if constexpr (ALIGN16) {
        const r2d_u32x4 v = *(const __attribute__((address_space(1))) r2d_u32x4*)p;
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    } else {
        const uint8_t* __restrict__ q = (const uint8_t*)p;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* r = q + 4 * i;
            const uint32_t b0 = *(const __attribute__((address_space(1))) uint8_t*)(r + 0);
            const uint32_t b1 = *(const __attribute__((address_space(1))) uint8_t*)(r + 1);
            const uint32_t b2 = *(const __attribute__((address_space(1))) uint8_t*)(r + 2);
            const uint32_t b3 = *(const __attribute__((address_space(1))) uint8_t*)(r + 3);
            d[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
}

/* The same unit where a row ends inside it: `avail` codes from `p`, zeros after them. A code that
 * is not there contributes nothing, which is the product libref forms over a K that stops mid
 * group. */
__device__ __forceinline__ void ld16_i8_tail(const int8_t* __restrict__ p, uint32_t* d,
                                             int avail) {
    if (avail >= 16) {
        ld16_i8<false>(p, d);
        return;
    }
    const uint8_t* __restrict__ q = (const uint8_t*)p;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * i + j;
            if (c < avail)
                w |= (uint32_t)(*(const __attribute__((address_space(1))) uint8_t*)(q + c)) << (8 * j);
        }
        d[i] = w;
    }
}

}  /* namespace r2d_i8 */

/* The row pitch of a scale stream: one scale a (row, group), so `group` a row and the rows as
 * declared. A weight's stored plane is dense at that width and the loader may hand it over with
 * its codes' declared extents, which is why a dense plane is accepted at either spelling; -1 is a
 * stream this library does not read. */
static inline long long r2d_scale_pitch(const RadTensor* s, long long group) {
    if (!s || group <= 0) return -1;
    const int last = (int)s->rank - 1;
    if (s->rank == 1) return r2d_dim(s, 0) >= group && s->stride[0] == 1 ? 0 : -1;
    if (s->rank < 2) return -1;
    if (r2d_dim(s, last) == group) {
        if (s->stride[last] != 1) return -1;
        const long long pitch = s->stride[last - 1];
        return pitch >= group ? pitch : -1;
    }
    /* Declared over the codes' width: the stored plane is dense at the group's width. */
    return rad_tensor_is_contiguous(s) ? group : -1;
}

#endif /* R2D_I8_H */
