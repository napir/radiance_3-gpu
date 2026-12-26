#ifndef R2D_GEMM_W4A8_NT_M64_IMPL_H
#define R2D_GEMM_W4A8_NT_M64_IMPL_H

#include "r2d.h"
#include "r2d_gemm_args.h"
#include "r2d_common.h"
#include "r2d_gdn_wmma.h"
#include "r2d_chain.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <stdexcept>

// M is not structural (grid.y tiles it, rows are clamped); this is a sanity bound wide enough for a
// prefill chunk and the decode band (e.g. 8 sequences x 9 verify rows = 72), not a tuning band.
#define R2D_GEMM_W4A8_MAX_M 8192
// R2D_GEMM_W4A8_GROUP comes from r2d_common.h; see the note there.
#define R2D_GEMM_W4A8_KPB   64       // K per packed block: 4 k steps, 16 bytes per lane
#define WAVE32 32

typedef int      v8i   __attribute__((ext_vector_type(8)));
typedef float    v4f   __attribute__((ext_vector_type(4)));
typedef int      v2i   __attribute__((ext_vector_type(2)));
typedef int      v4i   __attribute__((ext_vector_type(4)));
typedef unsigned uint4v __attribute__((ext_vector_type(4)));

typedef __attribute__((address_space(1))) const uint4v*   r2d_gw4;
typedef __attribute__((address_space(1))) const unsigned* r2d_gh1;
typedef unsigned uint2v __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) const uint2v*   r2d_ga2;

/* Both operands keep libr4d's gfx12 fragment order byte for byte: the weight by its relayout
 * (shared with r2d_gemm_w4a16_nt_m64), the activation by the quantiser that wrote it. For one
 * k step a lane's bytes hold K quarters (0,2) in the low half-wave and (1,3) in the high
 * half-wave for the same row, so one cross-half exchange per dword reassembles the gfx11
 * fragment's consecutive sixteen K. */
__device__ __forceinline__ v4i frag_step(unsigned d0, unsigned d1, int lane) {
  const unsigned p0 = (unsigned)__shfl_xor((int)d0, 16);
  const unsigned p1 = (unsigned)__shfl_xor((int)d1, 16);
  const bool hi = lane >> 4;
  v4i r;
  r[0] = (int)(hi ? p0 : d0);
  r[1] = (int)(hi ? d0 : p0);
  r[2] = (int)(hi ? p1 : d1);
  r[3] = (int)(hi ? d1 : p1);
  return r;
}

// A fragments from the pre-permuted plane: eight contiguous bytes per k step.
__device__ __forceinline__ v4i fragA8(r2d_ga2 p, int u, int lane) {
  const uint2v w = p[2 * u];
  return frag_step(w[0], w[1], lane);
}

// The whole dequant of one dword: two ands and a shift. The result's dwords hold the dword's
// eight codes as [first K quarter][third K quarter] of its step.
__device__ __forceinline__ v2i dequant8(unsigned w) {
  v2i r;
  r[0] = (int)((w << 4) & 0xF0F0F0F0u);
  r[1] = (int)(w & 0xF0F0F0F0u);
  return r;
}

/* One step's B fragment: exchange the packed dword across halves, unpack both, interleave the
 * quarter dwords into consecutive K. */
__device__ __forceinline__ v4i dequant_step(unsigned w, int lane) {
  const unsigned pw = (unsigned)__shfl_xor((int)w, 16);
  const bool hi = lane >> 4;
  const v2i lo = dequant8(hi ? pw : w);
  const v2i hd = dequant8(hi ? w : pw);
  v4i r;
  r[0] = lo[0]; r[1] = hd[0]; r[2] = lo[1]; r[3] = hd[1];
  return r;
}

// BSIGNED=false reads the unpacked byte as 16*nibble (0..240) instead of 16*twos(nibble)
// (-128..112), which makes an asymmetric grid expressible: 16*nibble is affine in the nibble, so
// sum_k a_k (nibble_k - z) = sum_k a_k nibble_k - z sum_k a_k.
template <bool BSIGNED>
__device__ __forceinline__ v8i mmai(v4i a, v4i b, v8i c) {
  return r2d_wmma_iu8<true, BSIGNED>(a, b, c);
}

// __launch_bounds__ depends on NPW. The split-K buffer (WV*NPW*SK KiB) must fit 64 KiB of LDS, so
// threads = 32*WV*SK <= 32*64/NPW. A flat 1024 would budget 32 waves per workgroup and make NPW=4
// and NPW=8 spill, though they can never run more than 16 or 8 waves. The bound is a hard launch
// limit, so the host checks WV*SK against the same expression.
#define R2D_W4A8_BOUNDS(MT, NPW) ((NPW) >= 8 ? 256 : (((NPW) >= 4 || (MT) * (NPW) >= 8) ? 512 : 1024))

// CHAIN brackets the body with the chained launch's wait and add (r2d_chain.h); every block runs
// to the end. The two kernels below are the plain form and the chained one (r2d_r4dchain*).
template <int MT, int NPW, bool NT, bool ASYM, bool CHAIN>
__device__ __forceinline__ void r2d_gemm_w4a8_nt_m64_body(
    const signed char* __restrict__ A, const float* __restrict__ Ascale,
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C,
    int M, int K, int N, int WV, int SK) {
  if (CHAIN) r2d_chain_wait();
  extern __shared__ float red[];
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int n0 = nt0 * 16;
  const int mt0 = blockIdx.y * MT;
  const int Ks = K / SK;
  const int groups = Ks / R2D_GEMM_W4A8_GROUP;
  const int kbase = ksplit * Ks;

  v8f acc[NPW][MT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[j][i] = (v8f)(0.f);

  // The asymmetric activation sums are loaded at the top of each group, hidden behind the WMMA
  // block. Loading them later (shorter live range) or staging them in LDS were both slower.

  if (n0 < N) {
    // Rows clamped into 0..M-1, never masked; the store discards rows past M. A is int8, so the
    // row stride is K bytes.
    r2d_ga2 pa[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      int r = (mt0 + i) * 16 + (lane & 15);
      r = r < M - 1 ? r : M - 1;
      const size_t off = (size_t)r * K + kbase + 8 * (lane >> 4);
      pa[i] = (r2d_ga2)(const uint2v*)(A + off);
    }

    const int kpb = K / R2D_GEMM_W4A8_KPB;
    const int nsz = K / R2D_GEMM_W4A8_GROUP;
    r2d_gw4 pw[NPW];
    r2d_gh1 ps[NPW];
    const int ntlast = N / 16 - 1;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int t = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;
      pw[j] = (r2d_gw4)(const uint4v*)(Wq) +
              (size_t)(t * kpb + kbase / R2D_GEMM_W4A8_KPB) * WAVE32 + lane;
      ps[j] = (r2d_gh1)(const unsigned*)(Ws) +
              (size_t)(t * nsz + kbase / R2D_GEMM_W4A8_GROUP) * 16 + (lane & 15);
    }

    const int bpg = R2D_GEMM_W4A8_GROUP / R2D_GEMM_W4A8_KPB;

    for (int g = 0; g < groups; g++) {
      float sc[NPW];
#pragma unroll
      for (int j = 0; j < NPW; j++)
        sc[j] = __half2float(__ushort_as_half(
            (unsigned short)(ps[j][(size_t)g * 16] & 0xFFFFu)));

      // The zero point is the dword's high half, the f16 of -(1024 + zero) (exact: f16 has unit
      // steps between 1024 and 2048). The symmetric grid always stores 8 there.
      float z16[NPW];
      float asum[MT][8];
      if (ASYM) {
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const float nz = __half2float(__ushort_as_half(
              (unsigned short)(ps[j][(size_t)g * 16] >> 16)));
          z16[j] = 16.f * (-nz - 1024.f);
        }
        // Element e of tile i at this lane is output row (mt0+i)*16 + accRow(lane, e) on this
        // part: the lane's eight rows stride by two through the tile, where libr4d's are
        // contiguous. Asum is [G][Mpad]; four v4f loads cover the tile's sixteen rows and the
        // lane picks its strided eight from registers. The 64-byte aligned base is Mpad (a
        // multiple of 16). These loads are most of the asymmetric grid's extra cost.
        const int Mpad = ((M + 15) / 16) * 16;
        const size_t gi = (size_t)(kbase / R2D_GEMM_W4A8_GROUP + g) * Mpad;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          // Clamped: MB may exceed the number of M tiles (MB=4 with M=9 is legal), and an
          // unclamped Asum read could fault.
          int rb = (mt0 + i) * 16;
          rb = rb < Mpad - 16 ? rb : Mpad - 16;
          const v4f* pv = (const v4f*)(Asum + gi + rb);
          float av[16];
#pragma unroll
          for (int t = 0; t < 4; t++) {
            const v4f v = pv[t];
#pragma unroll
            for (int e = 0; e < 4; e++) av[4 * t + e] = v[e];
          }
#pragma unroll
          for (int e = 0; e < 8; e++) asum[i][e] = av[2 * e + (lane >> 4)];
        }
      }

      v8i g_acc[NPW][MT];
#pragma unroll
      for (int b = 0; b < bpg; b++) {
        uint4v wv[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const size_t o = (size_t)(g * bpg + b) * WAVE32;
          wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
        }
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const int u = b * 4 + s;
          v4i afrag[MT];
#pragma unroll
          for (int i = 0; i < MT; i++) afrag[i] = fragA8(pa[i], u, lane);
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const v4i bfrag = dequant_step(wv[j][s], lane);
#pragma unroll
            for (int i = 0; i < MT; i++)
              g_acc[j][i] = (u == 0) ? mmai<!ASYM>(afrag[i], bfrag, (v8i)(0))
                                     : mmai<!ASYM>(afrag[i], bfrag, g_acc[j][i]);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int e = 0; e < 8; e++) {
            float t = (float)g_acc[j][i][e];
            if (ASYM) t -= z16[j] * asum[i][e];
            acc[j][i][e] = fmaf(t, sc[j], acc[j][i][e]);
          }
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] += R2D_GEMM_W4A8_GROUP / 8;
    }
  }

  // Split-K reduction and store, one row tile at a time, applying the per-row activation scale.
  const int ncols = WV * NPW;
  const int nthreads = WV * SK * WAVE32;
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
      // 0.0625 undoes the 16 from placing the nibble in the byte's high half.
      if (n < N && m < M) C[(size_t)m * N + n] = (__hip_bfloat16)(v * Ascale[m] * 0.0625f);
    }
  }
  if (CHAIN) r2d_chain_done();
}

#define R2D_W4A8_PARAMS const signed char* __restrict__ A, const float* __restrict__ Ascale, \
    const unsigned* __restrict__ Wq, const unsigned* __restrict__ Ws,                        \
    const float* __restrict__ Asum, __hip_bfloat16* __restrict__ C, int M, int K, int N, int WV, int SK
template <int MT, int NPW, bool NT, bool ASYM>
__global__ __launch_bounds__(R2D_W4A8_BOUNDS(MT, NPW)) void r2d_gemm_w4a8_nt_m64_kernel(R2D_W4A8_PARAMS) {
  r2d_gemm_w4a8_nt_m64_body<MT, NPW, NT, ASYM, false>(A, Ascale, Wq, Ws, Asum, C, M, K, N, WV, SK);
}
template <int MT, int NPW, bool NT, bool ASYM>
__global__ __launch_bounds__(R2D_W4A8_BOUNDS(MT, NPW)) void r2d_r4dchain_gemm_w4a8_nt_m64(R2D_W4A8_PARAMS) {
  r2d_gemm_w4a8_nt_m64_body<MT, NPW, NT, ASYM, true>(A, Ascale, Wq, Ws, Asum, C, M, K, N, WV, SK);
}
#undef R2D_W4A8_PARAMS


namespace r2d_w4a8_detail {
__attribute__((visibility("hidden"))) void launch_asym(
    dim3 grid, dim3 block, size_t smem, hipStream_t st,
    const signed char* Ap, const float* Sp, const unsigned* Wp, const unsigned* Zp,
    const float* Up, __hip_bfloat16* Cp, int M, int K, int N, int WV, int SK, int MB, int NPW,
    int NT, bool chain);
}  // namespace r2d_w4a8_detail

#define R2D_W4A8_LAUNCH(MT, NP, TT, AS) do { if (chain)                                            \
    hipLaunchKernelGGL((r2d_r4dchain_gemm_w4a8_nt_m64<MT, NP, TT, AS>),                            \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Up, Cp, M, K, N, WV, SK); else                          \
    hipLaunchKernelGGL((r2d_gemm_w4a8_nt_m64_kernel<MT, NP, TT, AS>),                              \
    grid, block, smem, st, Ap, Sp, Wp, Zp, Up, Cp, M, K, N, WV, SK); } while (0)
#define R2D_W4A8_LAUNCH_MB(NP, TT, AS) switch (MB) {                                               \
    case 1: R2D_W4A8_LAUNCH(1, NP, TT, AS); break;                                                 \
    case 2: R2D_W4A8_LAUNCH(2, NP, TT, AS); break;                                                 \
    case 3: R2D_W4A8_LAUNCH(3, NP, TT, AS); break;                                                 \
    case 4: R2D_W4A8_LAUNCH(4, NP, TT, AS); break;                                                 \
    default: throw std::runtime_error("r4d gemm_w4a8_nt_m64: MB unsupported"); }
#define R2D_W4A8_LAUNCH_NPW(TT, AS) switch (NPW) {                                                 \
    case 1: R2D_W4A8_LAUNCH_MB(1, TT, AS); break;                                                  \
    case 2: R2D_W4A8_LAUNCH_MB(2, TT, AS); break;                                                  \
    case 4: R2D_W4A8_LAUNCH_MB(4, TT, AS); break;                                                  \
    case 8: R2D_W4A8_LAUNCH_MB(8, TT, AS); break;                                                  \
    default: throw std::runtime_error("r4d gemm_w4a8_nt_m64: NPW must be 1, 2, 4 or 8"); }
#define R2D_W4A8_DISPATCH(AS_BOOL) do {                                                            \
    if (NT) { R2D_W4A8_LAUNCH_NPW(true, AS_BOOL); }                                                \
    else    { R2D_W4A8_LAUNCH_NPW(false, AS_BOOL); }                                               \
  } while (0)

#endif  /* R2D_GEMM_W4A8_NT_M64_IMPL_H */
