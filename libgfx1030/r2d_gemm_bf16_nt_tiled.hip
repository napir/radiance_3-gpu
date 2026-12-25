/* Derived from libr4d/r4d_gemm_bf16_nt_tiled.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gemm_bf16_nt_tiled.hip - r2d_gemm_bf16_nt_tiled: the bf16 GEMM at prefill row counts, gfx1151.
//
// C[M,N] = A[M,K] @ W[N,K]^T, bf16 in and out, fp32 accumulate: gemm_bf16_nt_m64's arithmetic in a
// block shape that reuses what it loads.
//
// The skinny kernel reads every fragment from global memory and re-reads the whole activation per
// N tile: right at decode, where the weight is the cost, but at a 2048-row prefill chunk the
// activation is read N/16 times and no configuration reaches 50 TF/s.
//
// Here a block of eight waves stages a BM x 64 activation tile and a BN x 64 weight tile through
// LDS, and each wave computes a (BM/2) x (BN/4) patch, so each staged fragment feeds TM or TN WMMA.
// The next K tile is loaded into registers while the current one is computed.
//
// Contract: byte-identical to gemm_bf16_nt_m64. Both accumulate each of SK slices from zero with
// one WMMA per 16 K in ascending order, using the same fragment layout, and sum the slices in
// ascending order from 0.f. SK comes from the same rule (cfg_for), so an op moving between the two
// rows changes no output bit.
//
// Fragment rows are clamped as in the skinny kernel: rows past M or N re-read the last valid row
// and their results are never stored.
#include "r2d.h"
#include "r2d_gemm_args.h"
#include "r2d_common.h"
#include "r2d_gdn_wmma.h"
#include "r2d_bf16_gemm_rows.h"
#include <hip/hip_bf16.h>
#include <climits>
#include <cstdint>

#define BT_BK 32                // K per staged tile: two 16-K units (matches K % 64)
#define BT_BK_MIN 64            // public ABI/shape minimum & alignment (matches K % 64)

typedef unsigned int bf_v4u __attribute__((ext_vector_type(4)));
typedef unsigned int bf_v2u __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) const r2d_u32x4* bf_g4u;
typedef __attribute__((address_space(1))) bf_v2u*        bf_g2uw;
typedef _Float16 bf_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ unsigned int bf2_to_f16x2(unsigned int w) {
  return __builtin_bit_cast(unsigned int,
      (bf_f16x2)__builtin_amdgcn_cvt_pkrtz(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)));
}
__device__ __forceinline__ float bf_fdot2(unsigned int a, unsigned int b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(bf_f16x2, a),
                                __builtin_bit_cast(bf_f16x2, b), c, false);
}

// 64x128x32 non-DPP full-rate v_fmac_f32 prefill kernel (2x4 waves, 4x8 thread tile, 8 waves/SIMD).
// Stages packed bf16 pairs along K in double-buffered 24 KB LDS: 1 barrier/32K, ds_read_b128 covers 2 K-steps.
template <bool SPLIT>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_64x128_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int LDA, int LDC) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][64];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][128];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave >> 2, wn = wave & 3;
  const int lm = lane >> 2, ln = lane & 3;

  constexpr unsigned kGroupM = 16;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * 64, n0 = (int)(r / gm) * 128;

  const int ar = tid >> 2, ak = tid & 3;
  const int agr = m0 + ar < M ? m0 + ar : M - 1;
  const unsigned short* ap = A + (size_t)agr * LDA + ak * 8;
  const int acol = ar ^ (ak << 3);

  const int wr0 = tid >> 2, wr1 = wr0 + 64, wk = tid & 3;
  const int wgr0 = n0 + wr0 < N ? n0 + wr0 : N - 1;
  const int wgr1 = n0 + wr1 < N ? n0 + wr1 : N - 1;
  const unsigned short* wp0 = W + (size_t)wgr0 * K + wk * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * K + wk * 8;
  const int wcol0 = wr0 ^ (wk << 3), wcol1 = wr1 ^ (wk << 3);

  const int a_col0 = wm * 32 + lm * 4;
  const int w_col0 = wn * 32 + ln * 4;
  const int w_col1 = w_col0 + 16;

  float acc[4][8], tot[SPLIT ? 4 : 1][SPLIT ? 8 : 1];
#pragma unroll
  for (int im = 0; im < 4; ++im) {
#pragma unroll
    for (int in = 0; in < 8; ++in) {
      acc[im][in] = 0.f;
      if constexpr (SPLIT) tot[im][in] = 0.f;
    }
  }

  auto store_lds = [&](int buf, const r2d_u32x4& ta, const r2d_u32x4& tw0, const r2d_u32x4& tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sA[buf][ak * 4 + d][acol]  = bf2_to_f16x2(ta[d]);
      sW[buf][wk * 4 + d][wcol0] = bf2_to_f16x2(tw0[d]);
      sW[buf][wk * 4 + d][wcol1] = bf2_to_f16x2(tw1[d]);
    }
  };

  r2d_u32x4 ra{}, rw0{}, rw1{};
  {
    const r2d_u32x4 ta  = *(bf_g4u)ap;
    const r2d_u32x4 tw0 = *(bf_g4u)wp0;
    const r2d_u32x4 tw1 = *(bf_g4u)wp1;
    store_lds(0, ta, tw0, tw1);
  }
  lds_barrier();

  const int nk = K / BT_BK;
  if (1 < nk) {
    ap += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
    ra  = *(bf_g4u)ap;
    rw0 = *(bf_g4u)wp0;
    rw1 = *(bf_g4u)wp1;
  }

  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa  = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw0 = &sW[buf][kg * 4][w_col0 ^ sw];
      const unsigned int* pw1 = &sW[buf][kg * 4][w_col1 ^ sw];
      bf_v4u av_c  = *(const bf_v4u*)pa;
      bf_v4u wv0_c = *(const bf_v4u*)pw0;
      bf_v4u wv1_c = *(const bf_v4u*)pw1;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[8] = {
          wv0_c[0], wv0_c[1], wv0_c[2], wv0_c[3],
          wv1_c[0], wv1_c[1], wv1_c[2], wv1_c[3]
        };
        if (kh + 1 < 4) {
          av_c  = *(const bf_v4u*)(pa  + (kh + 1) * 64);
          wv0_c = *(const bf_v4u*)(pw0 + (kh + 1) * 128);
          wv1_c = *(const bf_v4u*)(pw1 + (kh + 1) * 128);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 8; ++in)
            acc[im][in] = bf_fdot2(au[im], wu[in], acc[im][in]);
      }
      if constexpr (SPLIT) {
        if ((kg & 1) && --left == 0) {
          left = spk;
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in) {
              tot[im][in] += acc[im][in];
              acc[im][in] = 0.f;
            }
        }
      }
    }

    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra, rw0, rw1);
      lds_barrier();
      if (kt + 2 < nk) {
        ap += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
        ra  = *(bf_g4u)ap;
        rw0 = *(bf_g4u)wp0;
        rw1 = *(bf_g4u)wp1;
      }
    }
  }

  const int mbase = m0 + wm * 32 + lm * 4;
  const int ncol0 = n0 + w_col0;
  const int ncol1 = n0 + w_col1;
  if (m0 + wm * 32 + 32 <= M && n0 + 128 <= N && (((uintptr_t)C & 7u) == 0u) && ((LDC & 3) == 0)) {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      __hip_bfloat16* rp = C + (size_t)(mbase + im) * LDC;
      float v[8];
#pragma unroll
      for (int in = 0; in < 8; ++in) {
        float x = 0.f;
        if constexpr (SPLIT) x = tot[im][in];
        else x += acc[im][in];
        v[in] = x;
      }
      *(bf_g2uw)(rp + ncol0) = bf_v2u{ bf16x2_rne_nan(v[0], v[1]), bf16x2_rne_nan(v[2], v[3]) };
      *(bf_g2uw)(rp + ncol1) = bf_v2u{ bf16x2_rne_nan(v[4], v[5]), bf16x2_rne_nan(v[6], v[7]) };
    }
  } else {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int m = mbase + im;
      if (m < M) {
        __hip_bfloat16* rp = C + (size_t)m * LDC;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          float v0 = 0.f, v1 = 0.f;
          if constexpr (SPLIT) { v0 = tot[im][in]; v1 = tot[im][in + 4]; }
          else                 { v0 += acc[im][in]; v1 += acc[im][in + 4]; }
          if (ncol0 + in < N) rp[ncol0 + in] = (__hip_bfloat16)v0;
          if (ncol1 + in < N) rp[ncol1 + in] = (__hip_bfloat16)v1;
        }
      }
    }
  }
}

// 64x64x32 non-DPP full-rate v_fmac_f32 prefill kernel (128 threads, 2x2 waves, 4x8 thread tile, 8 waves/SIMD).
// Stages packed bf16 pairs along K in double-buffered 16 KB LDS: 1 barrier/32K.
template <bool SPLIT>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_64x64_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int LDA, int LDC) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][64];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][64];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave >> 1, wn = wave & 1;
  const int lm = lane >> 2, ln = lane & 3;

  constexpr unsigned kGroupM = 16;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * 64, n0 = (int)(r / gm) * 64;

  const int r0 = tid >> 2, r1 = r0 + 32, kg_ld = tid & 3;
  const int agr0 = m0 + r0 < M ? m0 + r0 : M - 1;
  const int agr1 = m0 + r1 < M ? m0 + r1 : M - 1;
  const int wgr0 = n0 + r0 < N ? n0 + r0 : N - 1;
  const int wgr1 = n0 + r1 < N ? n0 + r1 : N - 1;
  const unsigned short* ap0 = A + (size_t)agr0 * LDA + kg_ld * 8;
  const unsigned short* ap1 = A + (size_t)agr1 * LDA + kg_ld * 8;
  const unsigned short* wp0 = W + (size_t)wgr0 * K + kg_ld * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * K + kg_ld * 8;
  const int col0 = r0 ^ (kg_ld << 3), col1 = r1 ^ (kg_ld << 3);

  const int a_col0 = wm * 32 + lm * 4;
  const int w_col0 = wn * 32 + ln * 4;
  const int w_col1 = w_col0 + 16;

  float acc[4][8], tot[SPLIT ? 4 : 1][SPLIT ? 8 : 1];
#pragma unroll
  for (int im = 0; im < 4; ++im) {
#pragma unroll
    for (int in = 0; in < 8; ++in) {
      acc[im][in] = 0.f;
      if constexpr (SPLIT) tot[im][in] = 0.f;
    }
  }

  auto store_lds = [&](int buf, const r2d_u32x4& ta0, const r2d_u32x4& ta1,
                       const r2d_u32x4& tw0, const r2d_u32x4& tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sA[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(ta0[d]);
      sA[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(ta1[d]);
      sW[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(tw0[d]);
      sW[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(tw1[d]);
    }
  };

  r2d_u32x4 ra0{}, ra1{}, rw0{}, rw1{};
  {
    const r2d_u32x4 ta0 = *(bf_g4u)ap0;
    const r2d_u32x4 ta1 = *(bf_g4u)ap1;
    const r2d_u32x4 tw0 = *(bf_g4u)wp0;
    const r2d_u32x4 tw1 = *(bf_g4u)wp1;
    store_lds(0, ta0, ta1, tw0, tw1);
  }
  lds_barrier();

  const int nk = K / BT_BK;
  if (1 < nk) {
    ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
    ra0 = *(bf_g4u)ap0;
    ra1 = *(bf_g4u)ap1;
    rw0 = *(bf_g4u)wp0;
    rw1 = *(bf_g4u)wp1;
  }

  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa  = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw0 = &sW[buf][kg * 4][w_col0 ^ sw];
      const unsigned int* pw1 = &sW[buf][kg * 4][w_col1 ^ sw];
      bf_v4u av_c  = *(const bf_v4u*)pa;
      bf_v4u wv0_c = *(const bf_v4u*)pw0;
      bf_v4u wv1_c = *(const bf_v4u*)pw1;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[8] = {
          wv0_c[0], wv0_c[1], wv0_c[2], wv0_c[3],
          wv1_c[0], wv1_c[1], wv1_c[2], wv1_c[3]
        };
        if (kh + 1 < 4) {
          av_c  = *(const bf_v4u*)(pa  + (kh + 1) * 64);
          wv0_c = *(const bf_v4u*)(pw0 + (kh + 1) * 64);
          wv1_c = *(const bf_v4u*)(pw1 + (kh + 1) * 64);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 8; ++in)
            acc[im][in] = bf_fdot2(au[im], wu[in], acc[im][in]);
      }
      if constexpr (SPLIT) {
        if ((kg & 1) && --left == 0) {
          left = spk;
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in) {
              tot[im][in] += acc[im][in];
              acc[im][in] = 0.f;
            }
        }
      }
    }

    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra0, ra1, rw0, rw1);
      lds_barrier();
      if (kt + 2 < nk) {
        ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
        ra0 = *(bf_g4u)ap0;
        ra1 = *(bf_g4u)ap1;
        rw0 = *(bf_g4u)wp0;
        rw1 = *(bf_g4u)wp1;
      }
    }
  }

  const int mbase = m0 + a_col0;
  const int ncol0 = n0 + w_col0;
  const int ncol1 = n0 + w_col1;
  if (m0 + wm * 32 + 32 <= M && n0 + 64 <= N && (((uintptr_t)C & 7u) == 0u) && ((LDC & 3) == 0)) {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      __hip_bfloat16* rp = C + (size_t)(mbase + im) * LDC;
      float v[8];
#pragma unroll
      for (int in = 0; in < 8; ++in) {
        float x = 0.f;
        if constexpr (SPLIT) x = tot[im][in];
        else x += acc[im][in];
        v[in] = x;
      }
      *(bf_g2uw)(rp + ncol0) = bf_v2u{ bf16x2_rne_nan(v[0], v[1]), bf16x2_rne_nan(v[2], v[3]) };
      *(bf_g2uw)(rp + ncol1) = bf_v2u{ bf16x2_rne_nan(v[4], v[5]), bf16x2_rne_nan(v[6], v[7]) };
    }
  } else {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int m = mbase + im;
      if (m < M) {
        __hip_bfloat16* rp = C + (size_t)m * LDC;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          float v0 = 0.f, v1 = 0.f;
          if constexpr (SPLIT) { v0 = tot[im][in]; v1 = tot[im][in + 4]; }
          else                 { v0 += acc[im][in]; v1 += acc[im][in + 4]; }
          if (ncol0 + in < N) rp[ncol0 + in] = (__hip_bfloat16)v0;
          if (ncol1 + in < N) rp[ncol1 + in] = (__hip_bfloat16)v1;
        }
      }
    }
  }
}

// 32x32x32 non-DPP full-rate v_fmac_f32 prefill kernel (64 threads, 2 waves, 4x4 thread tile, 8 waves/SIMD).
// Stages packed bf16 pairs along K in double-buffered 8 KB LDS: 1 barrier/32K.
template <bool SPLIT>
__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_32x32_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int LDA, int LDC) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][32];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][32];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave;
  const int lm = lane >> 3, ln = lane & 7;

  constexpr unsigned kGroupM = 16;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * 32, n0 = (int)(r / gm) * 32;

  const int r0 = tid >> 2, r1 = r0 + 16, kg_ld = tid & 3;
  const int agr0 = m0 + r0 < M ? m0 + r0 : M - 1;
  const int agr1 = m0 + r1 < M ? m0 + r1 : M - 1;
  const int wgr0 = n0 + r0 < N ? n0 + r0 : N - 1;
  const int wgr1 = n0 + r1 < N ? n0 + r1 : N - 1;
  const unsigned short* ap0 = A + (size_t)agr0 * LDA + kg_ld * 8;
  const unsigned short* ap1 = A + (size_t)agr1 * LDA + kg_ld * 8;
  const unsigned short* wp0 = W + (size_t)wgr0 * K + kg_ld * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * K + kg_ld * 8;
  const int col0 = r0 ^ (kg_ld << 3), col1 = r1 ^ (kg_ld << 3);

  const int a_col0 = wm * 16 + lm * 4;
  const int w_col0 = ln * 4;

  float acc[4][4], tot[SPLIT ? 4 : 1][SPLIT ? 4 : 1];
#pragma unroll
  for (int im = 0; im < 4; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = 0.f;
      if constexpr (SPLIT) tot[im][in] = 0.f;
    }
  }

  auto store_lds = [&](int buf, const r2d_u32x4& ta0, const r2d_u32x4& ta1,
                       const r2d_u32x4& tw0, const r2d_u32x4& tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sA[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(ta0[d]);
      sA[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(ta1[d]);
      sW[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(tw0[d]);
      sW[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(tw1[d]);
    }
  };

  r2d_u32x4 ra0{}, ra1{}, rw0{}, rw1{};
  {
    const r2d_u32x4 ta0 = *(bf_g4u)ap0;
    const r2d_u32x4 ta1 = *(bf_g4u)ap1;
    const r2d_u32x4 tw0 = *(bf_g4u)wp0;
    const r2d_u32x4 tw1 = *(bf_g4u)wp1;
    store_lds(0, ta0, ta1, tw0, tw1);
  }
  lds_barrier();

  const int nk = K / BT_BK;
  if (1 < nk) {
    ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
    ra0 = *(bf_g4u)ap0;
    ra1 = *(bf_g4u)ap1;
    rw0 = *(bf_g4u)wp0;
    rw1 = *(bf_g4u)wp1;
  }

  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw = &sW[buf][kg * 4][w_col0 ^ sw];
      bf_v4u av_c = *(const bf_v4u*)pa;
      bf_v4u wv_c = *(const bf_v4u*)pw;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[4] = { wv_c[0], wv_c[1], wv_c[2], wv_c[3] };
        if (kh + 1 < 4) {
          av_c = *(const bf_v4u*)(pa + (kh + 1) * 32);
          wv_c = *(const bf_v4u*)(pw + (kh + 1) * 32);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 4; ++in)
            acc[im][in] = bf_fdot2(au[im], wu[in], acc[im][in]);
      }
      if constexpr (SPLIT) {
        if ((kg & 1) && --left == 0) {
          left = spk;
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in) {
              tot[im][in] += acc[im][in];
              acc[im][in] = 0.f;
            }
        }
      }
    }

    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra0, ra1, rw0, rw1);
      lds_barrier();
      if (kt + 2 < nk) {
        ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
        ra0 = *(bf_g4u)ap0;
        ra1 = *(bf_g4u)ap1;
        rw0 = *(bf_g4u)wp0;
        rw1 = *(bf_g4u)wp1;
      }
    }
  }

  const int mbase = m0 + a_col0;
  const int ncol0 = n0 + w_col0;
  if (m0 + wm * 16 + 16 <= M && n0 + 32 <= N && (((uintptr_t)C & 7u) == 0u) && ((LDC & 3) == 0)) {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      __hip_bfloat16* rp = C + (size_t)(mbase + im) * LDC;
      float v[4];
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        float x = 0.f;
        if constexpr (SPLIT) x = tot[im][in];
        else x += acc[im][in];
        v[in] = x;
      }
      *(bf_g2uw)(rp + ncol0) = bf_v2u{ bf16x2_rne_nan(v[0], v[1]), bf16x2_rne_nan(v[2], v[3]) };
    }
  } else {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int m = mbase + im;
      if (m < M) {
        __hip_bfloat16* rp = C + (size_t)m * LDC;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          float v = 0.f;
          if constexpr (SPLIT) v = tot[im][in];
          else                 v += acc[im][in];
          if (ncol0 + in < N) rp[ncol0 + in] = (__hip_bfloat16)v;
        }
      }
    }
  }
}

// 16x32x32 non-DPP full-rate v_fmac_f32 prefill kernel (128 threads, 4 waves, 2x2 thread tile, 8 waves/SIMD).
// Maximizes grid occupancy for narrow N (e.g. N=96) with double-buffered 6.4 KB LDS.
typedef __attribute__((address_space(1))) const bf_v2u* bf_g2u;
template <bool SPLIT>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_16x32_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int LDA, int LDC) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][18];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][32];

  const int tid = threadIdx.x;
  const int m0 = (int)blockIdx.y * 16;
  const int n0 = (int)blockIdx.x * 32;

  const int ar = tid >> 3, ak = tid & 7;
  const int agr = m0 + ar < M ? m0 + ar : M - 1;
  const unsigned short* ap = A + (size_t)agr * LDA + ak * 4;

  const int wr = tid >> 2, wk = tid & 3;
  const int wgr = n0 + wr < N ? n0 + wr : N - 1;
  const unsigned short* wp = W + (size_t)wgr * K + wk * 8;
  const int wcol = wr ^ (wk << 3);

  const int m_loc = (tid >> 4) * 2;
  const int n_loc = (tid & 15) * 2;

  float acc[2][2], tot[SPLIT ? 2 : 1][SPLIT ? 2 : 1];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 2; ++in) {
      acc[im][in] = 0.f;
      if constexpr (SPLIT) tot[im][in] = 0.f;
    }
  }

  auto store_lds = [&](int buf, const bf_v2u& ta, const r2d_u32x4& tw) {
#pragma unroll
    for (int d = 0; d < 2; ++d)
      sA[buf][ak * 2 + d][ar] = bf2_to_f16x2(ta[d]);
#pragma unroll
    for (int d = 0; d < 4; ++d)
      sW[buf][wk * 4 + d][wcol] = bf2_to_f16x2(tw[d]);
  };

  {
    const bf_v2u ta = *(bf_g2u)ap;
    const r2d_u32x4 tw = *(bf_g4u)wp;
    store_lds(0, ta, tw);
  }
  lds_barrier();

  bf_v2u ra{};
  r2d_u32x4 rw{};
  const int nk = K / BT_BK;
  if (1 < nk) {
    ap += BT_BK; wp += BT_BK;
    ra = *(bf_g2u)ap;
    rw = *(bf_g4u)wp;
  }

  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int wsw = kg << 3;
      const unsigned int* pa = &sA[buf][kg * 4][m_loc];
      const unsigned int* pw = &sW[buf][kg * 4][n_loc ^ wsw];
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const bf_v2u a2 = *(const bf_v2u*)(pa + kh * 18);
        const bf_v2u w2 = *(const bf_v2u*)(pw + kh * 32);
        acc[0][0] = bf_fdot2(a2[0], w2[0], acc[0][0]);
        acc[0][1] = bf_fdot2(a2[0], w2[1], acc[0][1]);
        acc[1][0] = bf_fdot2(a2[1], w2[0], acc[1][0]);
        acc[1][1] = bf_fdot2(a2[1], w2[1], acc[1][1]);
      }
      if constexpr (SPLIT) {
        if ((kg & 1) && --left == 0) {
          left = spk;
#pragma unroll
          for (int im = 0; im < 2; ++im)
#pragma unroll
            for (int in = 0; in < 2; ++in) {
              tot[im][in] += acc[im][in];
              acc[im][in] = 0.f;
            }
        }
      }
    }

    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra, rw);
      lds_barrier();
      if (kt + 2 < nk) {
        ap += BT_BK; wp += BT_BK;
        ra = *(bf_g2u)ap;
        rw = *(bf_g4u)wp;
      }
    }
  }

  const int mbase = m0 + m_loc;
  const int nbase = n0 + n_loc;
#pragma unroll
  for (int im = 0; im < 2; ++im) {
    const int m = mbase + im;
    if (m < M) {
#pragma unroll
      for (int in = 0; in < 2; ++in) {
        const int n = nbase + in;
        if (n < N) {
          float v = 0.f;
          if constexpr (SPLIT) v = tot[im][in];
          else v += acc[im][in];
          C[(size_t)m * LDC + n] = (__hip_bfloat16)v;
        }
      }
    }
  }
}

enum { kBtLargeGrid = 192 };

int r2d_gemm_bf16_nt_tiled_arm(int M, int N) {
  if (N <= 128) {
    const long long g32 = (long long)((N + 31) / 32) * ((M + 31) / 32);
    return g32 < 96 ? 4 : 3;
  }
  if ((N & 127) != 0) return 2;
  const long long g = (long long)((N + 127) / 128) * ((M + 63) / 64);
  return g >= kBtLargeGrid ? 1 : 2;
}

// `tile`: 1 = 64 x 128, 2 = 64 x 64, 3 = 32 x 32, 4 = 16 x 32 (M x N).
static int gemm_bf16_tiled_launch(long a, long w, long c, int M, int K, int N, int SK, int tile,
                                  long stream, int lda, int ldc) {
  if (M < 1 || N < 1 || K < BT_BK_MIN || K % BT_BK_MIN) return -1;
  if (SK < 1 || K % (SK * 16)) return -1;
  if (tile < 1 || tile > 4) return -1;
  if (!lda) lda = K;
  if (!ldc) ldc = N;
  // 32-bit element offsets: W whole, and A from each launch's base (a chunk of rows).
  if ((long long)N * K >= (1ll << 32)) return -1;
  const int spk = K / SK / 16;
  const int bm = tile == 4 ? 16 : (tile == 3 ? 32 : 64);
  const int bn = tile == 1 ? 128 : (tile == 2 ? 64 : 32);
  const int chunk = r2d_bf16_gemm_chunk_rows_lda(M, N, K, lda, bm, bn);
  if (!chunk) return -1;
  dim3 block(tile == 1 ? 256 : (tile == 3 ? 64 : 128));
  auto Wp = (const unsigned short*)w;
  hipStream_t st = (hipStream_t)stream;
  const bool split = SK > 1;
  for (int64_t m0 = 0; m0 < M; m0 += chunk) {
    const int mm = (int)std::min<int64_t>(chunk, M - m0);
    dim3 grid((N + bn - 1) / bn, (mm + bm - 1) / bm);
    auto Ap = (const unsigned short*)a + m0 * (int64_t)lda;
    auto Cp = (__hip_bfloat16*)c + m0 * (int64_t)ldc;
    if (tile == 1) {
      if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_64x128_kernel<true>),  grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
      else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_64x128_kernel<false>), grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
    } else if (tile == 2) {
      if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_64x64_kernel<true>),   grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
      else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_64x64_kernel<false>),  grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
    } else if (tile == 3) {
      if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_32x32_kernel<true>),   grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
      else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_32x32_kernel<false>),  grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
    } else {
      if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_16x32_kernel<true>),   grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
      else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_16x32_kernel<false>),  grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) return (int)e;
  }
  return 0;
}

int r2d_gemm_bf16_nt_tiled(long a, long w, long c, int M, int K, int N, int SK, int tile,
                           long stream) {
  return gemm_bf16_tiled_launch(a, w, c, M, K, N, SK, tile, stream, 0, 0);
}

// ============================================================== the plugin ABI entry point
extern "C" int r2d_rad_gemm_bf16_tiled(const RadArgs* a, RadStream s) {
  GemmOps g;
  int rc = gemm_ops(a, &g, 0, 0, /*pitched=*/1);
  if (rc != RAD_OK) return rc;
  if (g.lda % 8 || g.lda > INT_MAX || g.ldc > INT_MAX) return R2D_NO(RAD_E_STRIDE);
  if (!r2d_bf16_gemm_chunk_rows_lda(g.M, g.N, g.K, g.lda, 64, 64)) return R2D_NO(RAD_E_SHAPE);
  // The skinny row's split rule with the same arguments keeps the two rows' outputs identical.
  Cfg c;
  rc = cfg_for(a, g.K, g.M, 16, BR_FLAT, &c, (g.N + 15) / 16);
  if (rc != RAD_OK) return rc;
  int tile = (int)r2d_geti_or(a, "tile", 0);
  if (tile == 0) tile = r2d_gemm_bf16_nt_tiled_arm((int)g.M, (int)g.N);
  const int e = gemm_bf16_tiled_launch(r2d_addr(g.a), r2d_addr(g.b), r2d_addr(g.y), (int)g.M,
                                       (int)g.K, (int)g.N, c.sk, tile, (long)(uintptr_t)s,
                                       (int)g.lda, (int)g.ldc);
  return e == 0 ? RAD_OK : R2D_NO(e < 0 ? RAD_E_SHAPE : RAD_E_DEVICE);
}
