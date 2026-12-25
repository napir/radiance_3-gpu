/* Derived from libr4d/r4d_gemm_w2a8_nt_m64.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gemm_w2a8_nt.hip - r2d_gemm_w2a8_nt: 2-bit-weight, 8-bit-activation skinny GEMM, the
// DFlash2 draft head. C[M,N] = A[M,K] @ dequant(Wq)[N,K]^T, A quantised per row, W an unsigned
// 2-bit code with an f16 scale and an integer zero per (row, 128 K).
//
// The weight keeps libr4d's fragment order byte for byte (r2d_layout.cpp's w2_slot): within a
// (16-row tile, 128 K block), lane r = n % 16 holds eight dwords -- (lh, d) in {0,1} x {0..3} --
// whose 2-bit fields are the row's 128 codes. For one 16-wide k step u a lane needs exactly
// the two dwords (lh = 0, 1) at d = u/2: field 4*(e%4) + (e/4) + 2*(u%2) of dword lh=(j%8)/4
// is code j, with e = (j/8)*4 + (j%4). Sixteen shifts unpack the step; the integer zero is
// folded into the byte (code - zero in [-15, 3] is an exact int8), so the iu8 WMMA accumulates
// the corrected product directly and no activation group sums are needed -- the same integer
// libr4d's asum correction forms, in the same order.
//
// The activation is quant_act_i8's pre-shuffled plane, read as r2d_gemm_w8a8_nt_m64 reads it:
// one cross-half exchange reassembles the gfx11 fragment's consecutive sixteen K.
#include "r2d.h"
#include "r2d_gemm_args.h"
#include "r2d_common.h"
#include "r2d_chain.h"
#include "r2d_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <stdexcept>

// Not structural (grid.y tiles M, rows are clamped); a sanity bound only.
#define R2D_GEMM_W2A8_MAX_M 32768
#define WAVE32 32

typedef int      v8i    __attribute__((ext_vector_type(8)));
typedef float    v8f    __attribute__((ext_vector_type(8)));
typedef int      v4i    __attribute__((ext_vector_type(4)));
typedef unsigned uint2v __attribute__((ext_vector_type(2)));

typedef __attribute__((address_space(1))) const uint2v* r2d_ga2;
typedef unsigned r2d_u4v __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(4))) const r2d_u4v* r2d_c4;

/* The activation fragment, as r2d_gemm_w8a8_nt_m64 reads it. */
__device__ __forceinline__ v4i frag_step(unsigned d0, unsigned d1, int lane) {
  const unsigned p0 = r2d_xor_lane_u32<16>(d0);
  const unsigned p1 = r2d_xor_lane_u32<16>(d1);
  const bool hi = lane >> 4;
  v4i r;
  r[0] = (int)(hi ? p0 : d0);
  r[1] = (int)(hi ? d0 : p0);
  r[2] = (int)(hi ? p1 : d1);
  r[3] = (int)(hi ? d1 : p1);
  return r;
}

__device__ __forceinline__ v4i fragA8w(r2d_ga2 p, int u, int lane) {
  const uint2v w = p[2 * u];
  return frag_step(w[0], w[1], lane);
}

__device__ __forceinline__ v8i mmai8(v4i a, v4i b, v8i c) {
  return r2d_wmma_iu8<true, true>(a, b, c);
}

/* The lane's eight dwords of (tile t, group kb): (lh = 0, d = 0..3) and (lh = 1, d = 0..3), each
 * run contiguous, so two 16-byte loads. */
__device__ __forceinline__ void loadW2(const unsigned* __restrict__ Wq, int t, int kb, int lane,
                                       int kpb, uint4& lo, uint4& hi) {
  const size_t base = ((size_t)(t * kpb + kb) * WAVE32 + (lane & 15)) * 4;
  lo = *(const uint4*)(Wq + base);
  hi = *(const uint4*)(Wq + base + 64);
}

/* One k step's weight fragment: the lane's two dwords at d = u/2, sixteen 2-bit fields
 * unpacked and zero-corrected into the fragment's bytes. Fragment dword d takes fields
 * 4q + h (+1 for d >= 2) of w0 (d even) or w1 (d odd) into byte q, h = 2 (u & 1): the four codes
 * of a dword sit at one shift, so it is a shift and a mask. The zero comes off every byte at once
 * through a bias: `zb` is 0x80 - zero in each byte (zero is 0..15), so 0x80 + code - zero neither
 * carries nor borrows, and the xor leaves code - zero as the int8 the byte loop wrote. */
__device__ __forceinline__ v4i fragW2(const uint4& lo, const uint4& hi, int u, unsigned zb) {
  const int dsel = u >> 1;
  const unsigned w0 = dsel == 0 ? lo.x : dsel == 1 ? lo.y : dsel == 2 ? lo.z : lo.w;
  const unsigned w1 = dsel == 0 ? hi.x : dsel == 1 ? hi.y : dsel == 2 ? hi.z : hi.w;
  const int s = (u & 1) * 4;
  constexpr unsigned M = 0x03030303u, B = 0x80808080u;
  v4i r4;
  r4[0] = (int)((((w0 >> s) & M) + zb) ^ B);
  r4[1] = (int)((((w1 >> s) & M) + zb) ^ B);
  r4[2] = (int)((((w0 >> (s + 2)) & M) + zb) ^ B);
  r4[3] = (int)((((w1 >> (s + 2)) & M) + zb) ^ B);
  return r4;
}

/* Unpack raw unsigned 2-bit codes (0..3) without zero bias subtraction; caller corrects
 * g_acc -= zero * a_sum once per 128-K group (integer-exact, cuts unpack VALU from 128 to 56). */
__device__ __forceinline__ v4i fragW2_raw(const uint4& lo, const uint4& hi, int u) {
  const int dsel = u >> 1;
  const unsigned w0 = dsel == 0 ? lo.x : dsel == 1 ? lo.y : dsel == 2 ? lo.z : lo.w;
  const unsigned w1 = dsel == 0 ? hi.x : dsel == 1 ? hi.y : dsel == 2 ? hi.z : hi.w;
  constexpr unsigned M = 0x03030303u;
  v4i r4;
  if ((u & 1) == 0) {
    r4[0] = (int)(w0 & M);
    r4[1] = (int)(w1 & M);
    r4[2] = (int)((w0 >> 2) & M);
    r4[3] = (int)((w1 >> 2) & M);
  } else {
    r4[0] = (int)((w0 >> 4) & M);
    r4[1] = (int)((w1 >> 4) & M);
    r4[2] = (int)((w0 >> 6) & M);
    r4[3] = (int)((w1 >> 6) & M);
  }
  return r4;
}

#define R2D_W2A8_BOUNDS(MT, NPW) ((MT) * (NPW) >= 8 ? 256 : ((MT) * (NPW) >= 4 ? 512 : 1024))

template <int MT, int NPW>
__device__ __forceinline__ void r2d_gemm_w2a8_kernel_body(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK) {
  extern __shared__ float red[];
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int n0 = nt0 * 16;
  const int mt0 = blockIdx.y * MT;
  const int Ks = K / SK;
  const int groups = Ks / R2D_GEMM_W2A8_GROUP;
  const int kbase = ksplit * Ks;
  const int kpb = K / R2D_GEMM_W2A8_GROUP;      /* 128-blocks a weight row */
  const int nsz = kpb;

  v8f acc[NPW][MT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[j][i] = (v8f)(0.f);

  if (n0 < N) {
    r2d_ga2 pa[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      int r = (mt0 + i) * 16 + (lane & 15);
      r = r < M - 1 ? r : M - 1;
      const size_t off = (size_t)r * K + kbase + 8 * (lane >> 4);
      pa[i] = (r2d_ga2)(const uint2v*)(A + off);
    }
    const int ntlast = N / 16 - 1;
    int tt[NPW];
#pragma unroll
    for (int j = 0; j < NPW; j++) tt[j] = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;

    for (int g = 0; g < groups; g++) {
      const int kb = kbase / R2D_GEMM_W2A8_GROUP + g;
      float sc[NPW];
      unsigned zb[NPW];
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        const unsigned d = Ws[((size_t)(tt[j] * nsz + kb)) * 16 + (lane & 15)];
        sc[j] = __half2float(__ushort_as_half((unsigned short)(d & 0xffffu)));
        const int zero = (int)(-__half2float(__ushort_as_half((unsigned short)(d >> 16))) - 1024.0f);
        zb[j] = 0x80808080u - (unsigned)zero * 0x01010101u;
      }
      uint4 wlo[NPW], whi[NPW];
#pragma unroll
      for (int j = 0; j < NPW; j++) loadW2(Wq, tt[j], kb, lane, kpb, wlo[j], whi[j]);
      v8i g_acc[NPW][MT];
#pragma unroll
      for (int u = 0; u < 8; u++) {
        v4i afrag[MT];
#pragma unroll
        for (int i = 0; i < MT; i++) afrag[i] = fragA8w(pa[i], u, lane);
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const v4i bfrag = fragW2(wlo[j], whi[j], u, zb[j]);
#pragma unroll
          for (int i = 0; i < MT; i++)
            g_acc[j][i] = (u == 0) ? mmai8(afrag[i], bfrag, (v8i)(0))
                                   : mmai8(afrag[i], bfrag, g_acc[j][i]);
        }
      }
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int e = 0; e < 8; e++)
            acc[j][i][e] = fmaf((float)g_acc[j][i][e], sc[j], acc[j][i][e]);
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] += R2D_GEMM_W2A8_GROUP / 8;
    }
  }

  const int ncols = WV * NPW;
  const int nthreads = WV * SK * WAVE32;
  if (SK == 1) {
    if (n0 >= N) return;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int n = (nt0 + j) * 16 + (lane & 15);
      if (n >= N) continue;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int mb = (mt0 + i) * 16;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int m = mb + accRow(lane, e);
          if (m < M) C[(size_t)m * N + n] = (__hip_bfloat16)(acc[j][i][e] * Ascale[m]);
        }
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < MT; i++) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int slot = ((col_local * NPW + j) * SK + ksplit) * 256;
#pragma unroll
      for (int e = 0; e < 8; e++) red[slot + e * WAVE32 + lane] = acc[j][i][e];
    }
    __syncthreads();
    for (int idx = tid; idx < ncols * 256; idx += nthreads) {
      const int col = idx >> 8, off = idx & 255;
      float v = 0.f;
      for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
      const int l = off & 31;
      const int n = (blockIdx.x * ncols + col) * 16 + (l & 15);
      const int m = (mt0 + i) * 16 + accRow(l, off >> 5);
      if (n < N && m < M) C[(size_t)m * N + n] = (__hip_bfloat16)(v * Ascale[m]);
    }
  }
}

/* r2d_gemm_w2a8_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int MT, int NPW, class CH = R2dUnchained>
__global__ __launch_bounds__(R2D_W2A8_BOUNDS(MT, NPW))
void r2d_gemm_w2a8_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK) {
    if (CH::on) r2d_chain_wait();
    r2d_gemm_w2a8_kernel_body<MT, NPW>(A, Ascale, Wq, Ws, C, M, K, N, WV, SK);
    if (CH::on) r2d_chain_done();
}

/* Native v_dot4c_i32_i8 GEMV for M <= 8: one thread per output column n, walking 128-K
 * blocks and dotting 4x4 bytes per u-step directly from global A[m, K] (in L2). */
template <int MT, class CH = R2dUnchained>
__global__ __launch_bounds__(128)
void r2d_gemm_w2a8_gemv_kernel(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    __hip_bfloat16* __restrict__ C, int M, int K, int N) {
  if (CH::on) r2d_chain_wait();
  constexpr bool USE_LDS = (MT >= 8);
  __shared__ uint4 s_A[USE_LDS ? MT : 1][8];
  const int tid = (int)threadIdx.x;
  const int n = (int)blockIdx.x * 128 + tid;
  const bool live = n < N;
  const int t = n >> 4;
  const int r = n & 15;
  const int kpb = K / R2D_GEMM_W2A8_GROUP;
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

  uint4 cur_wlo{}, cur_whi{};
  unsigned cur_d = 0;
  if (live && kpb > 0) {
    cur_d = Ws[((size_t)(t * kpb)) * 16 + r];
    loadW2(Wq, t, 0, r, kpb, cur_wlo, cur_whi);
  }

  for (int kb = 0; kb < kpb; ++kb) {
    if constexpr (USE_LDS) {
      if (tid < MT * 8) {
        const int m = tid >> 3;
        const int u = tid & 7;
        if (m < M)
          s_A[m][u] = *(const uint4*)(A + (size_t)m * K + kb * R2D_GEMM_W2A8_GROUP + u * 16);
      }
      __syncthreads();
    }

    uint4 a_smem[MT == 1 ? 8 : 1];
    if constexpr (MT == 1) {
      const r2d_c4 ap = (r2d_c4)(uintptr_t)(A + (size_t)kb * R2D_GEMM_W2A8_GROUP);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const r2d_u4v v = ap[u];
        a_smem[u] = make_uint4(v[0], v[1], v[2], v[3]);
      }
    }

    uint4 nxt_wlo{}, nxt_whi{};
    unsigned nxt_d = 0;
    if (live && kb + 1 < kpb) {
      nxt_d = Ws[((size_t)(t * kpb + kb + 1)) * 16 + r];
      loadW2(Wq, t, kb + 1, r, kpb, nxt_wlo, nxt_whi);
    }

    if (live) {
      const float sc = __half2float(__ushort_as_half((unsigned short)(cur_d & 0xffffu)));
      const int zero = (int)(-__half2float(__ushort_as_half((unsigned short)(cur_d >> 16))) - 1024.0f);

      int g_acc[MT];
      int a_sum[MT];
#pragma unroll
      for (int m = 0; m < MT; ++m) { g_acc[m] = 0; a_sum[m] = 0; }

#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const v4i bfrag = fragW2_raw(cur_wlo, cur_whi, u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (m < M) {
            const uint4 av = USE_LDS
                ? s_A[m][u]
                : (MT == 1
                    ? a_smem[u]
                    : *(const uint4*)(A + (size_t)m * K + kb * R2D_GEMM_W2A8_GROUP + u * 16));
            g_acc[m] = __builtin_amdgcn_sdot4((int)av.x, bfrag[0], g_acc[m], false);
            g_acc[m] = __builtin_amdgcn_sdot4((int)av.z, bfrag[1], g_acc[m], false);
            g_acc[m] = __builtin_amdgcn_sdot4((int)av.y, bfrag[2], g_acc[m], false);
            g_acc[m] = __builtin_amdgcn_sdot4((int)av.w, bfrag[3], g_acc[m], false);
            a_sum[m] = __builtin_amdgcn_sdot4((int)av.x, 0x01010101, a_sum[m], false);
            a_sum[m] = __builtin_amdgcn_sdot4((int)av.y, 0x01010101, a_sum[m], false);
            a_sum[m] = __builtin_amdgcn_sdot4((int)av.z, 0x01010101, a_sum[m], false);
            a_sum[m] = __builtin_amdgcn_sdot4((int)av.w, 0x01010101, a_sum[m], false);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < MT; ++m)
        if (m < M) acc[m] = fmaf((float)(g_acc[m] - zero * a_sum[m]), sc, acc[m]);
    }
    if constexpr (USE_LDS) __syncthreads();
    cur_wlo = nxt_wlo;
    cur_whi = nxt_whi;
    cur_d = nxt_d;
  }
  if (live) {
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m < M) C[(size_t)m * N + n] = (__hip_bfloat16)(acc[m] * Ascale[m]);
  }
  if (CH::on) r2d_chain_done();
}

static void gemm_w2a8_impl(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                           int WV, int SK, int MB, int NPW, long stream) {
  if (M < 1 || M > R2D_GEMM_W2A8_MAX_M)
    throw std::runtime_error("r4d gemm_w2a8_nt: M out of range");
  if (N % 16) throw std::runtime_error("r4d gemm_w2a8_nt: N must be a multiple of 16");
  if (K % (SK * R2D_GEMM_W2A8_GROUP))
    throw std::runtime_error("r4d gemm_w2a8_nt: K must be divisible by SK*group");
  if (WV * SK * WAVE32 > R2D_W2A8_BOUNDS(MB, NPW))
    throw std::runtime_error("r4d gemm_w2a8_nt: WV*SK*32 exceeds this tile's launch bound");
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_w2a8_nt: MB must be 1..4");
  if (NPW != 1 && NPW != 2 && NPW != 4 && NPW != 8)
    throw std::runtime_error("r4d gemm_w2a8_nt: NPW must be 1, 2, 4 or 8");
  const int ntiles = N / 16, mtiles = (M + 15) / 16;
  const int ncols = WV * NPW;
  dim3 grid((ntiles + ncols - 1) / ncols, (mtiles + MB - 1) / MB), block(WV * SK * WAVE32);
  size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) throw std::runtime_error("r4d gemm_w2a8_nt: WV*NPW*SK too large");
  auto Ap = (const signed char*)a;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned*)wq;
  auto Zp = (const unsigned*)ws;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
  if (M <= 8 && (K % R2D_GEMM_W2A8_GROUP) == 0) {
    const dim3 ggrid((unsigned)((N + 127) / 128)), gblk(128u);
#define LAUNCH_GV(MT) \
    hipLaunchKernelGGL((r2d_chain_flag() ? r2d_gemm_w2a8_gemv_kernel<MT, r4dchain> \
                                         : r2d_gemm_w2a8_gemv_kernel<MT, R2dUnchained>), \
                       ggrid, gblk, 0, st, Ap, Sp, Wp, Zp, Cp, M, K, N)
    if (M == 1) LAUNCH_GV(1);
    else if (M == 2) LAUNCH_GV(2);
    else if (M <= 4) LAUNCH_GV(4);
    else LAUNCH_GV(8);
#undef LAUNCH_GV
    return;
  }
#define LAUNCH2(MT, NP) hipLaunchKernelGGL((r2d_chain_flag() ? r2d_gemm_w2a8_kernel<MT, NP, r4dchain> : r2d_gemm_w2a8_kernel<MT, NP, R2dUnchained>), \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Cp, M, K, N, WV, SK)
#define LAUNCH2_MB4(NP) switch (MB) { \
    case 1: LAUNCH2(1, NP); break; \
    case 2: LAUNCH2(2, NP); break; \
    case 3: LAUNCH2(3, NP); break; \
    case 4: LAUNCH2(4, NP); break; \
    default: throw std::runtime_error("r4d gemm_w2a8_nt: MB unsupported"); }
#define LAUNCH2_MB2(NP) switch (MB) { \
    case 1: LAUNCH2(1, NP); break; \
    case 2: LAUNCH2(2, NP); break; \
    default: throw std::runtime_error("r4d gemm_w2a8_nt: MB*NPW > 8 would spill"); }
#define LAUNCH2_MB1(NP) switch (MB) { \
    case 1: LAUNCH2(1, NP); break; \
    default: throw std::runtime_error("r4d gemm_w2a8_nt: MB*NPW > 8 would spill"); }
#define LAUNCH2_NPW switch (NPW) { \
    case 1: LAUNCH2_MB4(1); break; \
    case 2: LAUNCH2_MB4(2); break; \
    case 4: LAUNCH2_MB2(4); break; \
    case 8: LAUNCH2_MB1(8); break; \
    default: throw std::runtime_error("r4d gemm_w2a8_nt: NPW must be 1, 2, 4 or 8"); }
  LAUNCH2_NPW;
#undef LAUNCH2_NPW
#undef LAUNCH2_MB1
#undef LAUNCH2_MB2
#undef LAUNCH2_MB4
#undef LAUNCH2
}

/* libr4d's raw signature (halo.h, C linkage). The zero point is folded into the int8 fragment
 * bytes here, so `asum` is not read, and the load hint `NT` has no gfx1151 form. */
extern "C" void r2d_gemm_w2a8_nt(long a, long ascale, long wq, long ws, long asum, long c,
                                  int M, int K, int N, int WV, int SK, int MB, int NPW, int NT,
                                  long stream) {
  (void)asum; (void)NT;
  gemm_w2a8_impl(a, ascale, wq, ws, c, M, K, N, WV, SK, MB, NPW, stream);
}
static int r2d_gemm_w2a8_nt_max_m(void) { return R2D_GEMM_W2A8_MAX_M; }

// ============================================================== the plugin ABI entry points
extern "C" int r2d_rad_gemm_w2a8(const RadArgs* a, RadStream s) {
    R2dChainScope r2d_chs_(r2d_chain_small(a, 64));   /* r2d_chain.h */
    GemmOps g;
    int rc = gemm_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.N % 16) return R2D_NO(RAD_E_SHAPE);
    if (g.M > r2d_gemm_w2a8_nt_max_m()) return R2D_NO(RAD_E_SHAPE);
    if (!g.ascale) return R2D_NO(RAD_E_INVAL);
    Cfg c;
    /* With the tile count, an untuned split is the smallest that fills the part: at the draft
     * head's N (a vocabulary, ~15500 tiles) that is no split, 1.9x faster on gfx1151 than the
     * largest legal one (20 at K = 2560), which leaves a wave one scale group. */
    rc = cfg_for(a, g.K, g.M, R2D_GEMM_W2A8_GROUP, BR_W2A8, &c, g.N / 16);
    if (rc != RAD_OK) return rc;
    R2D_TRY("gemm_w2a8_nt",
        gemm_w2a8_impl(r2d_addr(g.a), r2d_addr(g.ascale), r2d_addr(g.b),
                       r2d_addr(g.bscale), r2d_addr(g.y),
                       (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb, c.npw,
                       (long)(uintptr_t)s));
    return RAD_OK;
}

/* The raw-pointer query libr4d exports beside the row (halo.h). */
extern "C" int r2d_gemm_w2a8_nt_group(void) { return R2D_GEMM_W2A8_GROUP; }
