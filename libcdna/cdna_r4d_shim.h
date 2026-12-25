/* cdna_r4d_shim.h -- the few libr4d host and device helpers that libr4d's portable kernels use,
 * mapped onto libcdna's (cdna_args.h, cdna_common.h), so a kernel without RDNA4-only code (no WMMA,
 * no wave32 assumption) is carried over with its arithmetic unchanged. Only what the ported units
 * use is here. Chained launches are a libr4d mechanism; libcdna runs every such kernel unchained. */
#pragma once
#include <hip/hip_runtime.h>

#include "cdna_args.h"

#include <cstdint>

#define R4D_NO(code) CDNA_NO(code)

static inline const RadTensor* r4d_opt(const RadArgs* a, int i) { return cdna_opt(a, i); }
static inline long long r4d_geti_or(const RadArgs* a, const char* k, long long d) { return cdna_geti_or(a, k, d); }
static inline double r4d_getf(const RadArgs* a, const char* k, double d) { return cdna_getf_or(a, k, d); }
static inline long long r4d_numel(const RadTensor* t) { return cdna_numel(t); }
static inline long long r4d_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    return cdna_rows_pitch(t, n, rows);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}
/* f32 to bf16 in the high half, nearest even, a NaN kept NaN (rad_f32_to_bf16). */
__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u), q = u | 0x400000u;
    return f != f ? q : r;
}

/* libr4d's chain policy tags: libcdna has the unchained form only. */
struct R4dUnchained { static constexpr bool on = false; };
__device__ __forceinline__ void r4d_chain_wait() {}
__device__ __forceinline__ void r4d_chain_done() {}
