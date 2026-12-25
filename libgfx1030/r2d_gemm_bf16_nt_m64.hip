/* Derived from libr4d/r4d_gemm_bf16_nt_m64.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gemm_bf16_nt_m64.hip - r2d_gemm_bf16_nt_m64: skinny bf16 GEMM at any M, gfx1151.
//
// C[M,N] = A[M,K] @ W[N,K]^T, bf16 in and out, fp32 accumulate.
//
// General in M up to R2D_GEMM64_MAX_M: MT row tiles per block, grid.y covers the rest. The 64 is
// the registry band, not a kernel limit; the M <= 16 row forwards here too.
//
// A scalar kernel (one wave per output column, M accumulators) costs one weight load and M
// activation loads per 16 K, and cannot run above M=16. One wmma_f32_16x16x16 produces a whole
// 16x16 tile, so a 16-K step costs ceil(M/16) activation fragments and one weight fragment, with
// 8 VGPRs per lane of accumulator per tile.
//
// A block is WV column tiles x SK k-splits waves; each wave owns one 16-wide N tile over one
// contiguous K slice. Splits are reduced through LDS in wave order, so the result does not depend
// on scheduling. SK fills the machine when N is small (N=48 is three tiles).
//
// Fragment rows are clamped, not masked: rows past M or N re-read the last valid row and their
// results are never stored.
#include "r2d.h"
#include "r2d_launch.h"   // R2D_DYN_LDS: tests/r2d_emu runs this unit on the host
#include "r2d_gemm_args.h"
#include "r2d_gdn_wmma.h"
#include "r2d_chain.h"
#include "r2d_bf16_gemm_rows.h"
#include <hip/hip_bf16.h>
#include <climits>
#include <cstdint>
#include <stdexcept>

#define R2D_GEMM64_MAX_M INT_MAX
#define WAVE32 32

// A fragment from a base pointer plus a compile-time k step. With fragGo's 32-bit element offset,
// LLVM re-derives a 64-bit address per fragment per step (a b64 shift and a carry-in add pair); a
// constant step instead folds into the 13-bit immediate of global_load_b64 (32 bytes per k step,
// so eight fit).
//
// The pointer is explicitly global: a plain pointer held in an array across iterations becomes
// generic, so loads become flat_load_b64, which on RDNA also increments dscnt and makes later LDS
// waits wait on global memory. The element is a scalar because HIP's vector structs cannot be
// assigned from an address-space-qualified source.
//
// gfx11 form: the fragment is the row's whole 16-wide k run, 32 contiguous bytes (r2d_wmma.h),
// where libr4d's gfx12 form is two 8-byte halves sixteen bytes apart. The pointer arithmetic is
// unchanged -- a k step is 32 bytes either way -- only what one step loads differs.
typedef unsigned r2d_u4v __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const r2d_u4v* r2d_gu4;

__device__ __forceinline__ v16bf fragU(r2d_gu4 p, int u) {
  union { r2d_u4v w[2]; v16bf f; } x;
  x.w[0] = p[2 * u];
  x.w[1] = p[2 * u + 1];
  return x.f;
}

// MT = row tiles per block, held as MT v8f accumulators (8 VGPRs each); grid.y covers the rest.
// More amortises each weight fragment, fewer puts more blocks on the machine, so MT is tunable.
// CHAIN brackets the body with the chained launch's wait and add (r2d_chain.h); no block returns
// early. r2d_gemm_bf16_nt_m64_kernel and r2d_r4dchain_gemm_bf16_nt_m64 below wrap it.
typedef _Float16 bf_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ unsigned int bf2_to_f16x2(unsigned int w) {
  return __builtin_bit_cast(unsigned int,
      (bf_f16x2)__builtin_amdgcn_cvt_pkrtz(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)));
}
__device__ __forceinline__ v16hf bf_frag_to_f16(v16bf f) {
  unsigned int u[8];
  __builtin_memcpy(u, &f, 32);
#pragma unroll
  for (int k = 0; k < 8; ++k) u[k] = bf2_to_f16x2(u[k]);
  v16hf out;
  __builtin_memcpy(&out, u, 32);
  return out;
}
__device__ __forceinline__ v8f bf_mma_f16(v16bf a, v16bf b, v8f c) {
  return r2d_wmma_f16(bf_frag_to_f16(a), bf_frag_to_f16(b), c);
}

template <int MT, bool CHAIN>
__device__ __forceinline__ void r2d_gemm_bf16_nt_m64_body(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int LDA, int LDC) {
  if (CHAIN) r2d_chain_wait();
  R2D_DYN_LDS(float, red);              // WV*SK*256 floats: one 16x16 tile per (column, split)
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt = blockIdx.x * WV + col_local;
  const int n0 = nt * 16;
  const int mt0 = blockIdx.y * MT;
  const int Ks = K / SK, ksteps = Ks / 16, kbase = ksplit * Ks;

  v8f acc[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i] = (v8f)(0.f);

  // Row offsets as 32-bit element offsets, turned into pointers once below; as pointers, LLVM
  // would not keep the 64-bit stride math and the row clamp out of the loop.
  unsigned woff = rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
  unsigned aoff[MT];
#pragma unroll
  for (int i = 0; i < MT; i++)
    aoff[i] = rowGo((unsigned)LDA, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;

  // The k walk is a ring of D steps' fragments in registers: step s + D's loads issue as soon as
  // step s's WMMAs have consumed its slot, so D steps of loads are in flight under the WMMAs. With
  // only the next step in flight (the plain KU-unrolled loop) every step waited out a memory round
  // trip -- 270 us at N 2048, K 4096, M 17 against a 75 us weight stream. Each accumulator still
  // takes its WMMAs in ascending k, so the bits are the plain loop's. A k step is a load immediate
  // (the 13-bit field of global_load_b64) and the base pointers advance once per D steps; rolled,
  // LLVM rebuilds a 64-bit address every step.
  // D at the VGPR bound: a fragment is 8 VGPRs, (MT + 1) of them a step. MT 1 spills from D 6 on
  // (the compiler double-buffers that ring), so it stays at 4.
  constexpr int D = MT == 1 ? 4 : (MT == 2 ? 3 : 2);
  if (n0 < N) {
    r2d_gu4 pw = (r2d_gu4)(const r2d_u4v*)(W + woff);
    r2d_gu4 pa[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) pa[i] = (r2d_gu4)(const r2d_u4v*)(A + aoff[i]);
    if (ksteps < D) {
      for (int s = 0; s < ksteps; s++) {
        const v16bf b = fragU(pw, 0);
        pw += 2;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          acc[i] = bf_mma_f16(fragU(pa[i], 0), b, acc[i]);
          pa[i] += 2;
        }
      }
    } else {
      v16bf rb[D], ra[D][MT];
#pragma unroll
      for (int d = 0; d < D; d++) {
        rb[d] = fragU(pw, d);
#pragma unroll
        for (int i = 0; i < MT; i++) ra[d][i] = fragU(pa[i], d);
      }
      int s = 0;
      for (; s + 2 * D <= ksteps; s += D) {
#pragma unroll
        for (int d = 0; d < D; d++) {
#pragma unroll
          for (int i = 0; i < MT; i++) acc[i] = bf_mma_f16(ra[d][i], rb[d], acc[i]);
          rb[d] = fragU(pw, D + d);
#pragma unroll
          for (int i = 0; i < MT; i++) ra[d][i] = fragU(pa[i], D + d);
        }
        pw += D * 2;
#pragma unroll
        for (int i = 0; i < MT; i++) pa[i] += D * 2;
      }
      // The ring holds steps s .. s+D-1; r = ksteps - s - D more (0 <= r < D) refill its first r
      // slots and run last, so the order stays ascending.
      const int r = ksteps - s - D;
#pragma unroll
      for (int d = 0; d < D; d++) {
#pragma unroll
        for (int i = 0; i < MT; i++) acc[i] = bf_mma_f16(ra[d][i], rb[d], acc[i]);
        if (d < r) {
          rb[d] = fragU(pw, D + d);
#pragma unroll
          for (int i = 0; i < MT; i++) ra[d][i] = fragU(pa[i], D + d);
        }
      }
#pragma unroll
      for (int d = 0; d < D - 1; d++) {
        if (d >= r) break;
#pragma unroll
        for (int i = 0; i < MT; i++) acc[i] = bf_mma_f16(ra[d][i], rb[d], acc[i]);
      }
    }
  }

  // Reduce one row tile at a time, so LDS is WV*SK KiB regardless of MT. Every thread in the block
  // shares the sum (one element per thread at SK=8); the order over splits is fixed.
  const int slot = (col_local * SK + ksplit) * 256;
  const int nthreads = WV * SK * WAVE32;
#pragma unroll
  for (int i = 0; i < MT; i++) {
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; e++) red[slot + e * WAVE32 + lane] = acc[i][e];   // conflict-free
    __syncthreads();
    for (int idx = tid; idx < WV * 256; idx += nthreads) {
      const int col = idx >> 8, off = idx & 255;
      float v = 0.f;
      for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
      const int l = off & 31;
      const int n = (blockIdx.x * WV + col) * 16 + (l & 15);
      const int m = (mt0 + i) * 16 + accRow(l, off >> 5);   // gfx11 D mapping (r2d_gdn_wmma.h)
      // The language's float-to-bf16 conversion on purpose; the header's f2bf rounds half away
      // from zero.
      if (n < N && m < M) C[(size_t)m * LDC + n] = (__hip_bfloat16)v;
    }
  }
  if (CHAIN) r2d_chain_done();
}

template <int MT, int NT>
__global__ __launch_bounds__(NT) void r2d_gemm_bf16_nt_m64_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int LDA, int LDC) {
  r2d_gemm_bf16_nt_m64_body<MT, false>(A, W, C, M, K, N, WV, SK, LDA, LDC);
}
template <int MT, int NT>
__global__ __launch_bounds__(NT) void r2d_r4dchain_gemm_bf16_nt_m64(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK, int LDA, int LDC) {
  r2d_gemm_bf16_nt_m64_body<MT, true>(A, W, C, M, K, N, WV, SK, LDA, LDC);
}

// grid = ceil(ceil(N/16)/WV) x ceil(ceil(M/16)/MB) blocks; block = WV*SK waves. MT = MB is
// compile-time so the accumulators are sized exactly.
static void gemm_bf16_m64_launch(long a, long w, long c, int M, int K, int N, int WV, int SK,
                                 int MB, long stream, bool chain, int lda = 0, int ldc = 0);
void r2d_gemm_bf16_nt_m64(long a, long w, long c, int M, int K, int N, int WV, int SK, int MB,
                          long stream) {
  gemm_bf16_m64_launch(a, w, c, M, K, N, WV, SK, MB, stream, false);
}
/* `chain`: the chained form (r2d_rad_gemm_bf16_m64 passes the row's parameter; M <= 64 always). */
static void gemm_bf16_m64_launch(long a, long w, long c, int M, int K, int N, int WV, int SK,
                                 int MB, long stream, bool chain, int lda, int ldc) {
  if (M < 1 || M > R2D_GEMM64_MAX_M) throw std::runtime_error("r4d gemm_bf16_nt_m64: M out of range");
  if (K % (SK * 16)) throw std::runtime_error("r4d gemm_bf16_nt_m64: K must be divisible by SK*16");
  if (WV * SK * WAVE32 > 1024) throw std::runtime_error("r4d gemm_bf16_nt_m64: threads/block > 1024");
  if (!lda) lda = K;
  if (!ldc) ldc = N;
  const int ntiles = (N + 15) / 16;
  if (MB < 1 || MB > 4) throw std::runtime_error("r4d gemm_bf16_nt_m64: MB must be 1..4");
  const int chunk = r2d_bf16_gemm_chunk_rows_lda(M, N, K, lda, MB * 16, WV * 16);
  if (!chunk) throw std::runtime_error("r4d gemm_bf16_nt_m64: geometry exceeds 32-bit offsets");
  dim3 block(WV * SK * WAVE32);
  size_t smem = (size_t)WV * SK * 256 * sizeof(float);
  hipStream_t st = (hipStream_t)stream;
  const int nthreads = WV * SK * WAVE32;
#define LAUNCH_NT(MT, NT) hipLaunchKernelGGL((chain ? r2d_r4dchain_gemm_bf16_nt_m64<MT, NT> \
                                                    : r2d_gemm_bf16_nt_m64_kernel<MT, NT>),  \
                                             grid, block, smem, st, Ap, Wp, Cp, mm, K, N, WV, SK, lda, ldc)
#define LAUNCH(MT) do { \
  if (nthreads <= 256) LAUNCH_NT(MT, 256); \
  else if (nthreads <= 512) LAUNCH_NT(MT, 512); \
  else LAUNCH_NT(MT, 1024); \
} while (0)
  auto Wp = (const unsigned short*)w;
  for (int64_t m0 = 0; m0 < M; m0 += chunk) {
    const int mm = (int)std::min<int64_t>(chunk, M - m0);
    const int mtiles = (mm + 15) / 16;
    dim3 grid((ntiles + WV - 1) / WV, (mtiles + MB - 1) / MB);
    auto Ap = (const unsigned short*)a + m0 * (int64_t)lda;
    auto Cp = (__hip_bfloat16*)c + m0 * (int64_t)ldc;
    switch (MB) {
      case 1: LAUNCH(1); break;
      case 2: LAUNCH(2); break;
      case 3: LAUNCH(3); break;
      case 4: LAUNCH(4); break;
      default: throw std::runtime_error("r4d gemm_bf16_nt_m64: MB unsupported");
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("r4d gemm_bf16_nt_m64: kernel launch failed");
  }
#undef LAUNCH
#undef LAUNCH_NT
}

int r2d_gemm_bf16_nt_m64_max_m(void) { return R2D_GEMM64_MAX_M; }

// ============================================================== the plugin ABI entry points
//
// The operand reader and the split law are in r2d_gemm_args.h; see libr2d/r2d_args.h.
// Skinny-N non-DPP prefill fast path for M > 64, N <= 32, !chain (e.g., N=1 ffn_gate_shexp, N=24 ssm_ab).
// Unpacks bf16 -> f32 once per tile; bit-identical to gemm_bf16_nt_m64.
typedef float        bf_sk_v2f __attribute__((ext_vector_type(2)));
typedef unsigned int bf_sk_v2u __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) const r2d_u32x4* bf_sk_g4u;
typedef __attribute__((address_space(1))) const bf_sk_v2u* bf_sk_g2u;
__device__ __forceinline__ float bf_sk_fdot2(unsigned int a, unsigned int b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(bf_f16x2, a),
                                __builtin_bit_cast(bf_f16x2, b), c, false);
}

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 10)))
void r2d_gemm_bf16_pf_n1_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K) {
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int m0 = (int)blockIdx.y * 16 + wave * 4;
  if (m0 >= M) return;

  const unsigned short* ap[4] = {
    A + (size_t)m0 * K + lane * 8,
    A + (size_t)min(m0 + 1, M - 1) * K + lane * 8,
    A + (size_t)min(m0 + 2, M - 1) * K + lane * 8,
    A + (size_t)min(m0 + 3, M - 1) * K + lane * 8
  };
  const unsigned short* wp = W + lane * 8;
  float acc[4] = { 0.f, 0.f, 0.f, 0.f };
  int k = lane * 8;
  if (k < K) {
    r2d_u32x4 ra[4] = {
      *(bf_sk_g4u)ap[0], *(bf_sk_g4u)ap[1], *(bf_sk_g4u)ap[2], *(bf_sk_g4u)ap[3]
    };
    r2d_u32x4 rw = *(bf_sk_g4u)wp;
    for (;;) {
      const int kn = k + 256;
      r2d_u32x4 ra_n[4]{}, rw_n{};
      if (kn < K) {
#pragma unroll
        for (int i = 0; i < 4; ++i) ra_n[i] = *(bf_sk_g4u)(ap[i] + 256);
        rw_n = *(bf_sk_g4u)(wp + 256);
      }
      const unsigned int w0 = bf2_to_f16x2(rw[0]);
      const unsigned int w1 = bf2_to_f16x2(rw[1]);
      const unsigned int w2 = bf2_to_f16x2(rw[2]);
      const unsigned int w3 = bf2_to_f16x2(rw[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[i] = bf_sk_fdot2(bf2_to_f16x2(ra[i][0]), w0, acc[i]);
        acc[i] = bf_sk_fdot2(bf2_to_f16x2(ra[i][1]), w1, acc[i]);
        acc[i] = bf_sk_fdot2(bf2_to_f16x2(ra[i][2]), w2, acc[i]);
        acc[i] = bf_sk_fdot2(bf2_to_f16x2(ra[i][3]), w3, acc[i]);
      }
      if (kn >= K) break;
      k = kn;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ap[i] += 256;
        ra[i] = ra_n[i];
      }
      wp += 256;
      rw = rw_n;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float s = r2d_wave_sum(acc[i]);
    if (lane == 0 && m0 + i < M) C[m0 + i] = (__hip_bfloat16)s;
  }
}

template <int BM_S, int BN_S, bool SPLIT>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_skinny_n_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk) {
  static_assert(BM_S * BN_S == 256, "one output element per thread");
  __shared__ float sA[BM_S][65];
  __shared__ float sW[BN_S][65];

  const int tid = threadIdx.x;
  const int m0 = (int)blockIdx.y * BM_S;
  const int ar = tid >> 3, ac = (tid & 7) * 8;
  const int wr = tid >> 3, wc = (tid & 7) * 8;
  const bool do_a = (BM_S == 32) ? true : (tid < BM_S * 8);
  const bool do_w = (BN_S == 32) ? true : (tid < BN_S * 8);

  const int agr = ar < BM_S ? (m0 + ar < M ? m0 + ar : M - 1) : 0;
  const int wgr = wr < BN_S ? (wr < N ? wr : N - 1) : 0;
  const unsigned short* ap = do_a ? (A + (size_t)agr * K + ac) : nullptr;
  const unsigned short* wp = do_w ? (W + (size_t)wgr * K + wc) : nullptr;

  float acc = 0.f, tot = 0.f;
  const int nk = K / 64;
  int left = spk;

  r2d_u32x4 ra = do_a ? *(bf_sk_g4u)ap : r2d_u32x4{ 0u, 0u, 0u, 0u };
  r2d_u32x4 rw = do_w ? *(bf_sk_g4u)wp : r2d_u32x4{ 0u, 0u, 0u, 0u };

  const int m_loc = tid / BN_S, n_loc = tid % BN_S;

  for (int kt = 0; kt < nk; ++kt) {
    __syncthreads();
    if (do_a) {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        sA[ar][ac + 2 * d + 0] = bf16w_lo(ra[d]);
        sA[ar][ac + 2 * d + 1] = bf16w_hi(ra[d]);
      }
    }
    if (do_w) {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        sW[wr][wc + 2 * d + 0] = bf16w_lo(rw[d]);
        sW[wr][wc + 2 * d + 1] = bf16w_hi(rw[d]);
      }
    }
    __syncthreads();
    if (kt + 1 < nk) {
      if (do_a) { ap += 64; ra = *(bf_sk_g4u)ap; }
      if (do_w) { wp += 64; rw = *(bf_sk_g4u)wp; }
    }
#pragma unroll
    for (int b16 = 0; b16 < 4; ++b16) {
      const float* pa = &sA[m_loc][b16 * 16];
      const float* pw = &sW[n_loc][b16 * 16];
#pragma unroll
      for (int k = 0; k < 16; ++k) acc = __builtin_fmaf(pa[k], pw[k], acc);
      if constexpr (SPLIT) {
        if (--left == 0) {
          left = spk;
          tot += acc;
          acc = 0.f;
        }
      }
    }
  }

  const int m = m0 + m_loc;
  if (m < M && n_loc < N) {
    float v = 0.f;
    if constexpr (SPLIT) v = tot;
    else v += acc;
    C[(size_t)m * N + n_loc] = (__hip_bfloat16)v;
  }
}

template <bool SPLIT>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_16x32_fdot2_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][18];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][32];

  const int tid = threadIdx.x;
  const int m0 = (int)blockIdx.y * 16;

  const int ar = tid >> 3, ak = tid & 7;
  const int agr = m0 + ar < M ? m0 + ar : M - 1;
  const unsigned short* ap = A + (size_t)agr * K + ak * 4;

  const int wr = tid >> 2, wk = tid & 3;
  const int wgr = wr < N ? wr : N - 1;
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

  auto store_lds = [&](int buf, const bf_sk_v2u& ta, const r2d_u32x4& tw) {
#pragma unroll
    for (int d = 0; d < 2; ++d)
      sA[buf][ak * 2 + d][ar] = bf2_to_f16x2(ta[d]);
#pragma unroll
    for (int d = 0; d < 4; ++d)
      sW[buf][wk * 4 + d][wcol] = bf2_to_f16x2(tw[d]);
  };

  {
    const bf_sk_v2u ta = *(bf_sk_g2u)ap;
    const r2d_u32x4 tw = *(bf_sk_g4u)wp;
    store_lds(0, ta, tw);
  }
  lds_barrier();

  bf_sk_v2u ra{};
  r2d_u32x4 rw{};
  const int nk = K / 32;
  if (1 < nk) {
    ap += 32; wp += 32;
    ra = *(bf_sk_g2u)ap;
    rw = *(bf_sk_g4u)wp;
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
        const bf_sk_v2u a2 = *(const bf_sk_v2u*)(pa + kh * 18);
        const bf_sk_v2u w2 = *(const bf_sk_v2u*)(pw + kh * 32);
        acc[0][0] = bf_sk_fdot2(a2[0], w2[0], acc[0][0]);
        acc[0][1] = bf_sk_fdot2(a2[0], w2[1], acc[0][1]);
        acc[1][0] = bf_sk_fdot2(a2[1], w2[0], acc[1][0]);
        acc[1][1] = bf_sk_fdot2(a2[1], w2[1], acc[1][1]);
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
        ap += 32; wp += 32;
        ra = *(bf_sk_g2u)ap;
        rw = *(bf_sk_g4u)wp;
      }
    }
  }

  const int mbase = m0 + m_loc;
#pragma unroll
  for (int im = 0; im < 2; ++im) {
    const int m = mbase + im;
    if (m < M) {
#pragma unroll
      for (int in = 0; in < 2; ++in) {
        const int n = n_loc + in;
        if (n < N) {
          float v = 0.f;
          if constexpr (SPLIT) v = tot[im][in];
          else v += acc[im][in];
          C[(size_t)m * N + n] = (__hip_bfloat16)v;
        }
      }
    }
  }
}

extern "C" int r2d_rad_gemm_bf16_tiled(const RadArgs* a, RadStream s);

extern "C" int r2d_rad_gemm_bf16_m64(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 0, 0, /*pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.lda % 8 || g.lda > INT_MAX || g.ldc > INT_MAX) return R2D_NO(RAD_E_STRIDE);
    if (g.M > r2d_gemm_bf16_nt_m64_max_m()) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_bf16_gemm_chunk_rows_lda(g.M, g.N, g.K, g.lda, 16, 16)) return R2D_NO(RAD_E_SHAPE);
    Cfg c;
    rc = cfg_for(a, g.K, g.M, 16, BR_FLAT, &c, (g.N + 15) / 16);  /* "K divisible by SK*16" */
    if (rc != RAD_OK) return rc;
    const bool chain = r2d_geti_or(a, "chain", 0) != 0;
    if (chain && r2d_bf16_gemm_chunk_rows_lda(g.M, g.N, g.K, g.lda, c.mb * 16, c.wv * 16) < g.M)
      return R2D_NO(RAD_E_SHAPE);
    if (g.M >= 17 && g.M <= 64 && !chain && g.N >= 64 && (g.K % 64) == 0 &&
        r2d_geti_or(a, "mb", 0) <= 0 && r2d_geti_or(a, "sk", 0) <= 0 &&
        r2d_geti_or(a, "wv", 0) <= 0 && r2d_geti_or(a, "npw", 0) <= 0 &&
        r2d_geti_or(a, "nt", 0) <= 0) {
      return r2d_rad_gemm_bf16_tiled(a, s);
    }
    if (g.lda == g.K && g.ldc == g.N &&
        g.M > 64 && g.N <= 32 && !chain && g.K >= 64 && (g.K % 64) == 0 &&
        (g.K % (c.sk * 16)) == 0 &&
        (long long)g.N * g.K < (1ll << 32) && r2d_aligned(g.a->data, 16) &&
        r2d_aligned(g.b->data, 16)) {
      const int spk = (int)g.K / c.sk / 16;
      const bool split = c.sk > 1;
      auto baseA = (const unsigned short*)r2d_addr(g.a);
      auto Wp = (const unsigned short*)r2d_addr(g.b);
      auto baseC = (__hip_bfloat16*)r2d_addr(g.y);
      hipStream_t st = (hipStream_t)s;
      const int rt = (g.N == 1) ? 16 : (g.N > 8 ? 16 : 32);
      const int ct = (g.N == 1) ? 1 : (g.N > 8 ? 32 : 8);
      const int chunk = r2d_bf16_gemm_chunk_rows(g.M, g.N, g.K, rt, ct);
      if (!chunk) return R2D_NO(RAD_E_SHAPE);
      for (int64_t m0 = 0; m0 < g.M; m0 += chunk) {
        const int mm = (int)std::min<int64_t>(chunk, g.M - m0);
        auto Ap = baseA + m0 * g.K;
        auto Cp = baseC + m0 * g.N;
        if (g.N == 1) {
          dim3 grid(1, (unsigned)((mm + 15) / 16));
          hipLaunchKernelGGL(r2d_gemm_bf16_pf_n1_kernel, grid, 128, 0, st, Ap, Wp, Cp, mm, (int)g.K);
        } else if (g.N > 8) {
          dim3 grid(1, (unsigned)((mm + 15) / 16));
          if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_16x32_fdot2_kernel<true>),  grid, 128, 0, st, Ap, Wp, Cp, mm, (int)g.K, (int)g.N, spk);
          else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_16x32_fdot2_kernel<false>), grid, 128, 0, st, Ap, Wp, Cp, mm, (int)g.K, (int)g.N, spk);
        } else {
          dim3 grid(1, (unsigned)((mm + 31) / 32));
          if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_skinny_n_kernel<32, 8, true>),  grid, 256, 0, st, Ap, Wp, Cp, mm, (int)g.K, (int)g.N, spk);
          else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_skinny_n_kernel<32, 8, false>), grid, 256, 0, st, Ap, Wp, Cp, mm, (int)g.K, (int)g.N, spk);
        }
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
      }
      return RAD_OK;
    }
    /* cfg_for's decode band gives MB = 1 (one row tile a block). With the k ring that stays
     * right for a narrow weight, but from 64 column tiles on every row-tile block re-streams the
     * weight, and one block over all of them reads it once: on gfx1151 at N 2048, K 4096, M 64,
     * 350 -> 194 us; 4608 x 4608 455 -> 285; at N <= 256 MB = 1 stays 20-90% faster. BR_FLAT
     * keeps the split, so the bits do not move; a tuned mb is kept. */
    if (r2d_geti_or(a, "mb", 0) <= 0 && g.M <= 64 && (g.N + 15) / 16 >= 64)
        c.mb = (int)((g.M + 15) / 16);
    R2D_TRY("gemm_bf16_nt_m64",
        gemm_bf16_m64_launch(r2d_addr(g.a), r2d_addr(g.b), r2d_addr(g.y),
                             (int)g.M, (int)g.K, (int)g.N, c.wv, c.sk, c.mb,
                             (long)(uintptr_t)s, chain, (int)g.lda, (int)g.ldc));
    return RAD_OK;
}

