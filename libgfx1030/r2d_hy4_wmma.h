/* r2d_hy4_wmma.h -- Full-rate DPP8 gfx12-layout wave32 16x16x16 WMMA emulator for gfx1030 (RDNA2).
 *
 * Emulates __builtin_amdgcn_wmma_f32_16x16x16_{bf16,f16}_w32_gfx12 with exact gfx12 fragment layout:
 *   A/B: idx = lane & 15, k = 8*(e>>2) + 4*(lane>>4) + (e&3)
 *   C/D: col = lane & 15, row = 8*(lane>>4) + e   (e = 0..7)
 *
 * Uses permlane16/permlanex16 (1-cycle, zero LDS) + full-rate dpp8 v_fmac_f32_dpp (BF16) and
 * v_dot2c_f32_f16_dpp (F16) — matching PR #57 full-rate DPP8 throughput on RDNA2.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef __fp16 v8hf_emu __attribute__((ext_vector_type(8)));
typedef short  v8s_emu  __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float _hy4_bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

static __device__ __forceinline__ float _hy4_f16_to_f32(uint16_t h) {
    __fp16 x = __builtin_bit_cast(__fp16, h);
    return (float)x;
}

#define _HY4_DPP8(e) " dpp8:[" #e "," #e "," #e "," #e "," #e "," #e "," #e "," #e "]"
#define _HY4_DOTS8(OP, acc, xk, bk)                                                             \
    do {                                                                                        \
        asm(OP " %0, %1, %2" _HY4_DPP8(0) : "+v"(acc[0]) : "v"(xk), "v"(bk));                   \
        asm(OP " %0, %1, %2" _HY4_DPP8(1) : "+v"(acc[1]) : "v"(xk), "v"(bk));                   \
        asm(OP " %0, %1, %2" _HY4_DPP8(2) : "+v"(acc[2]) : "v"(xk), "v"(bk));                   \
        asm(OP " %0, %1, %2" _HY4_DPP8(3) : "+v"(acc[3]) : "v"(xk), "v"(bk));                   \
        asm(OP " %0, %1, %2" _HY4_DPP8(4) : "+v"(acc[4]) : "v"(xk), "v"(bk));                   \
        asm(OP " %0, %1, %2" _HY4_DPP8(5) : "+v"(acc[5]) : "v"(xk), "v"(bk));                   \
        asm(OP " %0, %1, %2" _HY4_DPP8(6) : "+v"(acc[6]) : "v"(xk), "v"(bk));                   \
        asm(OP " %0, %1, %2" _HY4_DPP8(7) : "+v"(acc[7]) : "v"(xk), "v"(bk));                   \
    } while (0)

/* Place a gfx12 A dword for full-rate dpp8 broadcast:
 *   x_lo: lanes 0..7 & 8..15 hold v[0..7]; lanes 16..23 & 24..31 hold v[8..15]
 *   x_hi: lanes 0..7 & 8..15 hold v[16..23]; lanes 16..23 & 24..31 hold v[24..31] */
static __device__ __forceinline__ void _hy4_place_a(uint32_t v, int half,
                                                    uint32_t& x_lo, uint32_t& x_hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t p0 = __builtin_amdgcn_permlane16(v, v, 0x76543210u, 0x76543210u, false, false);
    const uint32_t p1 = __builtin_amdgcn_permlanex16(v, v, 0xFEDCBA98u, 0xFEDCBA98u, false, false);
    const uint32_t q0 = __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0x76543210u, false, false);
    const uint32_t q1 = __builtin_amdgcn_permlane16(v, v, 0xFEDCBA98u, 0xFEDCBA98u, false, false);
    x_lo = half ? p1 : p0;
    x_hi = half ? q1 : q0;
#else
    (void)half; x_lo = v; x_hi = v;
#endif
}

template <typename FragT>
static __device__ __forceinline__ v8f r2d_wmma_bf16_f32_gfx12_emu(
    FragT a_in, const float blo[8], const float bhi[8], v8f c) {
    const int half = __lane_id() >> 4;
    union { FragT f; uint32_t u[4]; } au;
    au.f = a_in;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = c[e];

#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t xlo, xhi;
        _hy4_place_a(au.u[j], half, xlo, xhi);
        const float a_lo0 = __builtin_bit_cast(float, (xlo & 0xffffu) << 16);
        const float a_lo1 = __builtin_bit_cast(float, xlo & 0xffff0000u);
        const float a_hi0 = __builtin_bit_cast(float, (xhi & 0xffffu) << 16);
        const float a_hi1 = __builtin_bit_cast(float, xhi & 0xffff0000u);
        _HY4_DOTS8("v_fmac_f32_dpp", acc, a_lo0, blo[2 * j]);
        _HY4_DOTS8("v_fmac_f32_dpp", acc, a_lo1, blo[2 * j + 1]);
        _HY4_DOTS8("v_fmac_f32_dpp", acc, a_hi0, bhi[2 * j]);
        _HY4_DOTS8("v_fmac_f32_dpp", acc, a_hi1, bhi[2 * j + 1]);
    }
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) c[e] = acc[e];
    return c;
}

template <typename FragT>
static __device__ __forceinline__ v8f r2d_wmma_bf16_gfx12_emu(FragT a_in, FragT b_in, v8f c) {
    const int half = __lane_id() >> 4;
    union { FragT f; uint32_t u[4]; } bu;
    bu.f = b_in;

    uint32_t blo_u[4], bhi_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t peer = __builtin_amdgcn_permlanex16(bu.u[j], bu.u[j], 0x76543210u, 0xFEDCBA98u, false, false);
#else
        const uint32_t peer = bu.u[j];
#endif
        blo_u[j] = half ? peer : bu.u[j];
        bhi_u[j] = half ? bu.u[j] : peer;
    }
    float blo[8], bhi[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        blo[2 * j]     = __builtin_bit_cast(float, (blo_u[j] & 0xffffu) << 16);
        blo[2 * j + 1] = __builtin_bit_cast(float, blo_u[j] & 0xffff0000u);
        bhi[2 * j]     = __builtin_bit_cast(float, (bhi_u[j] & 0xffffu) << 16);
        bhi[2 * j + 1] = __builtin_bit_cast(float, bhi_u[j] & 0xffff0000u);
    }
    return r2d_wmma_bf16_f32_gfx12_emu(a_in, blo, bhi, c);
}

template <typename FragT>
static __device__ __forceinline__ v8f r2d_wmma_f16_gfx12_emu(FragT a_in, FragT b_in, v8f c) {
    const int half = __lane_id() >> 4;
    union { FragT f; uint32_t u[4]; } au, bu;
    au.f = a_in;
    bu.f = b_in;

    uint32_t blo_u[4], bhi_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t peer = __builtin_amdgcn_permlanex16(bu.u[j], bu.u[j], 0x76543210u, 0xFEDCBA98u, false, false);
#else
        const uint32_t peer = bu.u[j];
#endif
        blo_u[j] = half ? peer : bu.u[j];
        bhi_u[j] = half ? bu.u[j] : peer;
    }

    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = c[e];

#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t xlo, xhi;
        _hy4_place_a(au.u[j], half, xlo, xhi);
        _HY4_DOTS8("v_dot2c_f32_f16_dpp", acc, xlo, blo_u[j]);
        _HY4_DOTS8("v_dot2c_f32_f16_dpp", acc, xhi, bhi_u[j]);
    }
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) c[e] = acc[e];
    return c;
}

// Software f32 -> bf16 (gfx1201 has no convert).
__device__ __forceinline__ unsigned short f2bf(float f) {
  return (unsigned short)((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16);
}
__device__ __forceinline__ unsigned f2bf2(float a, float b) {
  unsigned ua = __builtin_bit_cast(unsigned, a) + 0x8000u;
  unsigned ub = __builtin_bit_cast(unsigned, b) + 0x8000u;
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}
__device__ __forceinline__ uint2 f2bf4(float a, float b, float c, float d) {
  return make_uint2(f2bf2(a, b), f2bf2(c, d));
}
__device__ __forceinline__ float bf2f(unsigned short h) {
  return __builtin_bit_cast(float, (unsigned)h << 16);
}

__device__ __forceinline__ v8bf fragP(const unsigned short* p) {
  const uint2* pw = (const uint2*)p;
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0]; u.w[1] = pw[2];
  return u.f;
}
__device__ __forceinline__ const unsigned short* rowP(const unsigned short* src,
                                                      int pitch, int base, int lane) {
  return src + (base + (lane & 15)) * pitch + 4 * (lane >> 4);
}
__device__ __forceinline__ unsigned rowGo(unsigned rowstride, int row0, int lim,
                                          int lane) {
  int r = row0 + (lane & 15); r = r < lim ? r : lim;
  return (unsigned)r * rowstride + 4u * (unsigned)(lane >> 4);
}
__device__ __forceinline__ v8bf fragGo(const unsigned short* base, unsigned off) {
  const uint2* pw = (const uint2*)(base + off);
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0]; u.w[1] = pw[2];
  return u.f;
}
__device__ __forceinline__ v8bf fragO(const char* sb, unsigned off) {
  const uint2* pw = (const uint2*)(sb + off);
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0]; u.w[1] = pw[2];
  return u.f;
}
#define LDSOPAQUE(x) asm("" : "+v"(x))

__device__ __forceinline__ v8bf frag(const unsigned short* src, int pitch,
                                     int base, int kbase, int lane) {
  return fragP(rowP(src, pitch, base, lane) + kbase);
}
__device__ __forceinline__ v8bf fragT(const unsigned short* src, int pitch,
                                      int base, int kbase, int lane) {
  int idx = base + (lane & 15);
  int k0 = kbase + 4 * (lane >> 4);
  union { unsigned short h[8]; v8bf f; } u;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    u.h[e]     = src[(size_t)(k0 + e) * pitch + idx];
    u.h[4 + e] = src[(size_t)(k0 + 8 + e) * pitch + idx];
  }
  return u.f;
}

__device__ __forceinline__ v8f mma(v8bf a, v8bf b, v8f c) {
  return r2d_wmma_bf16_gfx12_emu(a, b, c);
}

template <int KSTEP>
__device__ __forceinline__ v8f gemm(const unsigned short* A, int Ap, int mt,
                                    const unsigned short* B, int Bp, int nt,
                                    int lane, v8f acc) {
#pragma unroll
  for (int s = 0; s < KSTEP; ++s)
    acc = mma(frag(A, Ap, mt * 16, s * 16, lane), frag(B, Bp, nt * 16, s * 16, lane), acc);
  return acc;
}
