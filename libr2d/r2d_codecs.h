/* r2d_codecs.h -- numeric codecs and hardware dot products for RDNA2 (gfx103x).
 *
 * Matches libref / rad_plugin.h bit-for-bit on bf16 and f16 (f32 accumulation, round-to-nearest-
 * ties-to-even, no FMA contraction, subnormals preserved), which is what lets rad-kbench compare a
 * libr2d row against the oracle instead of against a tolerance.
 *
 * Instructions this header uses:
 *   - v_dot2_f32_f16 via __builtin_amdgcn_fdot2     (two f16 MACs into f32)
 *   - v_dot4_i32_i8  via __builtin_amdgcn_sdot4     (four signed i8 MACs into i32, exact)
 * Both are VOP3P on gfx103x: a lane issues one a cycle, as it does one fp32 MAC, so the packed
 * forms are the 2x / 4x multiply-accumulate throughput this family has in place of matrix cores.
 * The bf16 narrowings below are exact software (no bf16 arithmetic exists on gfx103x).
 */
#ifndef R2D_CODECS_H
#define R2D_CODECS_H

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define R2D_HD __device__ __host__ __forceinline__
#else
#define R2D_HD inline
#endif

R2D_HD uint32_t r2d_bits_of(float f) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
#endif
}

R2D_HD float r2d_float_of(uint32_t u) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(float, u);
#else
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
#endif
}

/* ================================================================== bf16 */

/* Widening a bf16 is exact: the low half of the f32 mantissa is zero. */
R2D_HD float bf16_to_f32(uint16_t h) { return r2d_float_of((uint32_t)h << 16); }

/* Narrowing is one f32 rounding: add the round bit and the sticky, then cut the low 16 bits. A NaN
 * stays a NaN (quieted), as libref's narrowing does. */
R2D_HD uint16_t f32_to_bf16(float f) {
    const uint32_t u = r2d_bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

R2D_HD float bf16w_lo(uint32_t w) { return r2d_float_of(w << 16); }
R2D_HD float bf16w_hi(uint32_t w) { return r2d_float_of(w & 0xffff0000u); }

/* ================================================================== e4m3 */

/* OCP fp8 e4m3 ("e4m3fn"): 1-4-3, bias 7, no infinity, S1111111 the only NaN, max 448. Widening is
 * exact -- 4 mantissa bits into 23 -- which is what lets a kernel decode a weight row with it and
 * match libref, whose rad_fp8e4m3_to_f32 this is (abi/rad_plugin.h), one element a table entry. */
R2D_HD float e4m3_to_f32(uint8_t b) {
    const uint32_t s = (uint32_t)(b >> 7) << 31;
    uint32_t e = (uint32_t)(b >> 3) & 0xfu;
    uint32_t m = (uint32_t)b & 0x7u;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | ((uint32_t)(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return r2d_float_of(u);
}

/* The narrowing, saturating at 448 rather than overflowing (every fp8 cast in this project clamps)
 * and rounding to nearest even: abi/rad_plugin.h's rad_f32_to_fp8e4m3, element for element. */
R2D_HD uint8_t f32_to_e4m3(float f) {
    const uint32_t u = r2d_bits_of(f);
    const uint8_t s = (uint8_t)((u >> 24) & 0x80u);
    uint32_t a = u & 0x7fffffffu;
    uint32_t m;
    int e;
    if (a > 0x7f800000u) return (uint8_t)(s | 0x7fu);          /* nan */
    if (a >= 0x43e00000u) return (uint8_t)(s | 0x7eu);         /* >= 448: the largest finite */
    e = (int)(a >> 23) - 127;
    m = a & 0x7fffffu;
    if (e < -10) return s;                                     /* below half the smallest */
    if (e < -6) {                                              /* subnormal fp8 */
        const int sh = -6 - e + 20;
        const uint32_t lo = (m | 0x800000u) & ((1u << sh) - 1u);
        uint32_t q = (m | 0x800000u) >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint8_t)(s | q);
    }
    {
        uint32_t q = m >> 20;
        const uint32_t lo = m & 0xfffffu;
        int ee;
        if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
        ee = e + 7;
        if (q == 0x8u) { q = 0; ++ee; }
        if (ee > 15 || (ee == 15 && q >= 7u)) return (uint8_t)(s | 0x7eu);
        return (uint8_t)(s | ((uint32_t)ee << 3) | q);
    }
}

/* ================================================================== f16 */

R2D_HD float f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (float)__builtin_bit_cast(__fp16, h);
#else
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return r2d_float_of(u);
#endif
}

/* bf16 -> f16 in one dword pair. Exact where the value is representable in f16; a kernel that
 * needs the whole bf16 range keeps f32 MACs instead. */
R2D_HD uint32_t f16x2_pack(float lo, float hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(lo, hi));
#else
    const uint16_t l = f32_to_bf16(lo), h = f32_to_bf16(hi);
    return (uint32_t)l | ((uint32_t)h << 16);
#endif
}

/* ================================================================== dot products */

/* v_dot2_f32_f16: a.x * b.x + a.y * b.y + acc in one instruction. The two products are exact and
 * the sum with acc rounds once, which differs from two separate f32 adds in the last bit; a row
 * that uses it says so in its `computes` text. */
R2D_HD float dot2_f16x2(uint32_t a, uint32_t b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef __fp16 v2h __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, a), __builtin_bit_cast(v2h, b), acc,
                                  false);
#else
    return acc + f16_to_f32((uint16_t)a) * f16_to_f32((uint16_t)b) +
           f16_to_f32((uint16_t)(a >> 16)) * f16_to_f32((uint16_t)(b >> 16));
#endif
}

/* v_dot4_i32_i8: four signed i8 products summed into i32, exact in every order. */
R2D_HD int32_t sdot4_i8x4(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4((int)a, (int)b, acc, false);
#else
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int32_t ai = (int8_t)((a >> (i * 8)) & 0xffu);
        const int32_t bi = (int8_t)((b >> (i * 8)) & 0xffu);
        s += ai * bi;
    }
    return s;
#endif
}

#endif /* R2D_CODECS_H */
