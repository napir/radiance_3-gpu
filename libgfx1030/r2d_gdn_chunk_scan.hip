/* Derived from libr4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gdn: the gated-delta-net chunked scan, gfx1201 WMMA. Entry point
// r2d_gdn_chunk_scan_k128_v128_c64_bf16 -- head_k 128, head_v 128, chunk 64, bf16 in.
// Used by prefill and chunked prefill; decode uses the recurrent update kernel. Replaces FLA's
// recompute_w_u_fwd + chunk_gated_delta_rule_fwd_h + chunk_fwd_o: the recurrent state stays in
// WMMA accumulators across the chunk loop, so h / w / u / v_new never touch HBM.
//
// Invariant: every decay factor formed is <= 1. The intra-chunk gate span reaches 558 nats on
// real Qwen3.8 prefill activations, so splitting the exponent about a per-chunk reference c
// (e^{g_i-c} * e^{c-g_j}) overflows fp32 on one side and underflows on the other for any c.
// e^{g_i-g_j} (j <= i) and e^{g_last-g_j} stay in (0, 1].
//
//   ge[j]=e^{g_j}   gg[j]=g_j   gs[j]=e^{g_last-g_j}
//   U  = K@S            W  = beta*(V - ge*U)      V' = A@W          (undecayed)
//   P  = Q@K^T          sA = scale*e^{g_i-g_j}*tril(P)
//   O  = scale*ge*(Q@S) + sA@V'
//   S  = e^{g_last}*S + V'^T@(gs*K)
// A is FLA's solve_tril output (decay folded in), so no decay enters W or V'. The (i,j) weight
// is applied per element in the score step (eight __expf per tile), and the state's
// e^{g_last-g_j} is applied to K, which is otherwise dead by then. V' stays undecayed because its
// consumers need different references (e^{g_i-g_j} for the output, e^{g_last-g_j} for the state),
// and serving both from one scaling would need the unsafe split.
#include <hip/hip_runtime.h>
#include <algorithm>
#include "r2d.h"
#include "r2d_common.h"
#include "r2d_gdn_args.h"

__device__ __forceinline__ uint32_t cs_pk_bf16(float a, float b) {
  return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
}
__device__ __forceinline__ uint32_t cs_pk_f16x2(float a, float b) {
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  return __builtin_bit_cast(uint32_t, (f16x2)__builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ __forceinline__ uint32_t cs_bf2_to_f16x2(uint32_t w) {
  return cs_pk_f16x2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
__device__ __forceinline__ float cs_fdot2(float acc, uint32_t a, uint32_t b) {
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, a),
                                __builtin_bit_cast(f16x2, b), acc, false);
}

#define BT   64
#define KD  128
#define VD  128
#define BV   64
#define NW    8
#define NTHR (NW * 32)

struct Smem {
  uint32_t slot[3][64][36];
  float ge[BT], gv[BT], gg[BT], bt[BT];
};

template <int SDT> struct cs_state { using T = float; };
template <> struct cs_state<1>     { using T = _Float16; };

template <int SDT, bool H0 = true, bool HT = true>
__global__ __launch_bounds__(NTHR) void r2d_gdn_chunk_scan_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, const unsigned short* __restrict__ Amat,
    const float* __restrict__ gcs, const float* __restrict__ beta,
    const typename cs_state<SDT>::T* __restrict__ h0, unsigned short* __restrict__ o,
    typename cs_state<SDT>::T* __restrict__ ht, const int* __restrict__ cu,
    const int* __restrict__ sidx, long sidx_stride, long st_slot, long st_head,
    int H, int Hg, float scale)
{
  __shared__ Smem s;
  const int bv = blockIdx.x, hv = blockIdx.y, nq = blockIdx.z;
  const int tid = threadIdx.x;
  const int ty = tid >> 4, tx = tid & 15;
  const int hq = hv / (H / Hg), v0 = bv * BV;
  const int tb = cu[nq], te = cu[nq + 1];
  const long si = sidx ? (long)sidx[(size_t)nq * sidx_stride] : (long)nq;
  if (si < 0) return;
  const size_t st_base = (size_t)si * st_slot + (size_t)hv * st_head;
  const int nchunk = (te - tb + BT - 1) / BT;

  float St[4][8];
  if constexpr (!H0) {
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int c = 0; c < 8; ++c) St[r][c] = 0.0f;
  } else {
    const typename cs_state<SDT>::T* hp = h0 + st_base + (size_t)(v0 + ty * 4) * KD + tx * 8;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if constexpr (SDT == 0) {
        const float4 a = *(const float4*)(hp + (size_t)r * KD);
        const float4 b = *(const float4*)(hp + (size_t)r * KD + 4);
        St[r][0] = a.x; St[r][1] = a.y; St[r][2] = a.z; St[r][3] = a.w;
        St[r][4] = b.x; St[r][5] = b.y; St[r][6] = b.z; St[r][7] = b.w;
      } else {
        union { uint4 w; _Float16 h[8]; } x;
        x.w = *(const uint4*)(hp + (size_t)r * KD);
#pragma unroll
        for (int c = 0; c < 8; ++c) St[r][c] = (float)x.h[c];
      }
    }
  }

  const float lgs = __logf(scale);
  const int r_ld = tid >> 3, c_ld = (tid & 7) * 8;
  const int t_pair = tid & 31, k_grp = tid >> 5;

  for (int ci = 0; ci < nchunk; ++ci) {
    const int c0 = tb + ci * BT, nval = min(BT, te - c0);
    const int lim = nval - 1;
    const float gl = gcs[(size_t)(c0 + lim) * H + hv];
    if (tid < BT) {
      const bool ok = tid < nval;
      const float ggr = ok ? gcs[(size_t)(c0 + tid) * H + hv] : 0.f;
      const float btr = ok ? beta[(size_t)(c0 + tid) * H + hv] : 0.f;
      s.bt[tid] = btr;
      s.ge[tid] = __expf(ggr);
      s.gg[tid] = ok ? ggr : gl;
      s.gv[tid] = ok ? __expf(gl - ggr) : 0.f;
    }

    float U[4][4], O[4][4], P[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) { U[r][c] = 0.f; O[r][c] = 0.f; P[r][c] = 0.f; }

    for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int rr = r_ld + u * 32;
        uint4 kv = {0u, 0u, 0u, 0u}, qv = {0u, 0u, 0u, 0u};
        if (rr < nval) {
          const uint4 kr = *(const uint4*)(k + ((size_t)(c0 + rr) * Hg + hq) * KD + kh * 64 + c_ld);
          const uint4 qr = *(const uint4*)(q + ((size_t)(c0 + rr) * Hg + hq) * KD + kh * 64 + c_ld);
          kv = make_uint4(cs_bf2_to_f16x2(kr.x), cs_bf2_to_f16x2(kr.y),
                          cs_bf2_to_f16x2(kr.z), cs_bf2_to_f16x2(kr.w));
          qv = make_uint4(cs_bf2_to_f16x2(qr.x), cs_bf2_to_f16x2(qr.y),
                          cs_bf2_to_f16x2(qr.z), cs_bf2_to_f16x2(qr.w));
        }
        *(uint4*)&s.slot[0][rr][c_ld / 2] = kv;
        *(uint4*)&s.slot[1][rr][c_ld / 2] = qv;
      }
      if ((tx >> 3) == kh) {
        const int c_off = (tx & 7) * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          *(uint4*)&s.slot[2][ty * 4 + r][c_off] = make_uint4(
              cs_pk_f16x2(St[r][0], St[r][1]), cs_pk_f16x2(St[r][2], St[r][3]),
              cs_pk_f16x2(St[r][4], St[r][5]), cs_pk_f16x2(St[r][6], St[r][7]));
        }
      }
      lds_barrier();

#pragma unroll 1
      for (int k1 = 0; k1 < 32; ++k1) {
        uint32_t sf[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) sf[c] = s.slot[2][tx * 4 + c][k1];
        {
          uint32_t kf[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) kf[r] = s.slot[0][ty * 4 + r][k1];
#pragma unroll
          for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
              U[r][c] = cs_fdot2(U[r][c], kf[r], sf[c]);
        }
        {
          uint32_t qf[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) qf[r] = s.slot[1][ty * 4 + r][k1];
#pragma unroll
          for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
              O[r][c] = cs_fdot2(O[r][c], qf[r], sf[c]);
          if (ty >= tx) {
            uint32_t kt_f[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) kt_f[c] = s.slot[0][tx * 4 + c][k1];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
              for (int c = 0; c < 4; ++c)
                P[r][c] = cs_fdot2(P[r][c], qf[r], kt_f[c]);
          }
        }
      }
      lds_barrier();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int rr = ty * 4 + r;
      const float ge_r = s.ge[rr];
      const float bt_r = s.bt[rr];
      const float sc_g = scale * ge_r;
      uint2 vv = {0u, 0u};
      if (rr < nval)
        vv = *(const uint2*)(v + ((size_t)(c0 + rr) * H + hv) * VD + v0 + tx * 4);
      const float vf[4] = { __uint_as_float(vv.x << 16), __uint_as_float(vv.x & 0xffff0000u),
                            __uint_as_float(vv.y << 16), __uint_as_float(vv.y & 0xffff0000u) };
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        O[r][c] *= sc_g;
        U[r][c] = bt_r * (vf[c] - ge_r * U[r][c]);
      }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      *(uint2*)&s.slot[1][tx * 4 + c][ty * 2] = make_uint2(
          cs_pk_f16x2(U[0][c], U[1][c]),
          cs_pk_f16x2(U[2][c], U[3][c]));
    }
    if (ty < tx) {
#pragma unroll
      for (int r = 0; r < 4; ++r)
        *(uint2*)&s.slot[0][ty * 4 + r][tx * 2] = make_uint2(0u, 0u);
    } else {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int ii = ty * 4 + r;
        const float gis = s.gg[ii] + lgs;
        float av[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int jj = tx * 4 + c;
          av[c] = (jj <= ii) ? (P[r][c] * __expf(gis - s.gg[jj])) : 0.f;
        }
        *(uint2*)&s.slot[0][ii][tx * 2] = make_uint2(
            cs_pk_f16x2(av[0], av[1]), cs_pk_f16x2(av[2], av[3]));
      }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int rr = r_ld + u * 32;
      uint4 av = {0u, 0u, 0u, 0u};
      if (rr < nval) {
        const uint4 ar = *(const uint4*)(Amat + ((size_t)(c0 + rr) * H + hv) * BT + c_ld);
        av = make_uint4(cs_bf2_to_f16x2(ar.x), cs_bf2_to_f16x2(ar.y),
                        cs_bf2_to_f16x2(ar.z), cs_bf2_to_f16x2(ar.w));
      }
      *(uint4*)&s.slot[2][rr][c_ld / 2] = av;
    }
    lds_barrier();

    float d[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int c = 0; c < 4; ++c) d[r][c] = 0.f;
    for (int kb = 0; kb <= ty; ++kb) {
      uint2 af[4], wf[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) af[r] = *(const uint2*)&s.slot[2][ty * 4 + r][kb * 2];
#pragma unroll
      for (int c = 0; c < 4; ++c) wf[c] = *(const uint2*)&s.slot[1][tx * 4 + c][kb * 2];
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          d[r][c] = cs_fdot2(cs_fdot2(d[r][c], af[r].x, wf[c].x), af[r].y, wf[c].y);
    }
    lds_barrier();

#pragma unroll
    for (int c = 0; c < 4; ++c) {
      *(uint2*)&s.slot[1][tx * 4 + c][ty * 2] = make_uint2(
          cs_pk_f16x2(d[0][c], d[1][c]), cs_pk_f16x2(d[2][c], d[3][c]));
    }
    lds_barrier();

    for (int kb = 0; kb <= ty; ++kb) {
      uint2 saf[4], df[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) saf[r] = *(const uint2*)&s.slot[0][ty * 4 + r][kb * 2];
#pragma unroll
      for (int c = 0; c < 4; ++c) df[c] = *(const uint2*)&s.slot[1][tx * 4 + c][kb * 2];
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          O[r][c] = cs_fdot2(cs_fdot2(O[r][c], saf[r].x, df[c].x), saf[r].y, df[c].y);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int rr = ty * 4 + r;
      if (rr < nval) {
        unsigned short* op = o + ((size_t)(c0 + rr) * H + hv) * VD + v0 + tx * 4;
        *(uint2*)op = make_uint2(cs_pk_bf16(O[r][0], O[r][1]),
                                 cs_pk_bf16(O[r][2], O[r][3]));
      }
    }
    lds_barrier();

    {
      const int t0 = 2 * t_pair, t1 = t0 + 1;
      const float f0 = s.gv[t0], f1 = s.gv[t1];
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int kb = it * 64 + k_grp * 8;
        uint4 a0 = {0u, 0u, 0u, 0u}, a1 = {0u, 0u, 0u, 0u};
        if (t0 < nval) a0 = *(const uint4*)(k + ((size_t)(c0 + t0) * Hg + hq) * KD + kb);
        if (t1 < nval) a1 = *(const uint4*)(k + ((size_t)(c0 + t1) * Hg + hq) * KD + kb);
        const uint32_t av[4] = { a0.x, a0.y, a0.z, a0.w };
        const uint32_t bw[4] = { a1.x, a1.y, a1.z, a1.w };
        uint32_t (*kt_dst)[36] = (it == 0) ? s.slot[0] : s.slot[2];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          kt_dst[k_grp * 8 + 2 * h    ][t_pair] = cs_pk_f16x2(__uint_as_float(av[h] << 16) * f0,
                                                              __uint_as_float(bw[h] << 16) * f1);
          kt_dst[k_grp * 8 + 2 * h + 1][t_pair] = cs_pk_f16x2(__uint_as_float(av[h] & 0xffff0000u) * f0,
                                                              __uint_as_float(bw[h] & 0xffff0000u) * f1);
        }
      }
    }
    lds_barrier();

    {
      const float ec = __expf(gl);
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) St[r][c] *= ec;
      uint32_t (*kt_slot)[36] = (tx < 8) ? s.slot[0] : s.slot[2];
      const int k_loc = (tx & 7) * 8;
#pragma unroll 1
      for (int t1 = 0; t1 < 32; ++t1) {
        uint32_t df[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) df[r] = s.slot[1][ty * 4 + r][t1];
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
          uint32_t ktf[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) ktf[c] = kt_slot[k_loc + ch * 4 + c][t1];
#pragma unroll
          for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
              St[r][ch * 4 + c] = cs_fdot2(St[r][ch * 4 + c], df[r], ktf[c]);
        }
      }
    }
    lds_barrier();
  }

  if constexpr (!HT) return;
  typename cs_state<SDT>::T* hp = ht + st_base + (size_t)(v0 + ty * 4) * KD + tx * 8;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if constexpr (SDT == 0) {
      *(float4*)(hp + (size_t)r * KD)     = make_float4(St[r][0], St[r][1], St[r][2], St[r][3]);
      *(float4*)(hp + (size_t)r * KD + 4) = make_float4(St[r][4], St[r][5], St[r][6], St[r][7]);
    } else {
      union { uint4 w; _Float16 h[8]; } x;
#pragma unroll
      for (int c = 0; c < 8; ++c) x.h[c] = (_Float16)St[r][c];
      *(uint4*)(hp + (size_t)r * KD) = x.w;
    }
  }
}

// Slot-indexed form (the one radiance calls). `sidx` names each batch row's state slot; without
// it the cache is indexed by row. `st_slot` and `st_head` are the cache strides in elements, which
// may exceed H*V*K when a caller pads its slots (vLLM pads to the attention page size). Pass
// sidx = null and strides 0 for the packed [N, H, V, K] layout.
extern "C" int r2d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(
    const void* q, const void* k, const void* v, const void* A, const void* g,
    const void* beta, const void* h0, void* o, void* ht, const void* cu,
    const void* ssm_state_indices, long indices_stride, long state_slot_stride,
    long state_head_stride,
    int N, int H, int Hg, int K, int V, int bt, float scale, int state_fp16, void* stream)
{
  if (K != KD || V != VD || bt != BT) return -1;
  // hq = hv / (H / Hg) truncates: H not a multiple of Hg would silently map v heads to the wrong
  // k heads. Refused with -2, as in the kkt_solve and recurrent_update siblings.
  if (Hg <= 0 || H % Hg) return -2;
  const long st_head = state_head_stride > 0 ? state_head_stride : (long)VD * KD;
  const long st_slot = state_slot_stride > 0 ? state_slot_stride : (long)H * VD * KD;
  dim3 grid(V / BV, H, N), blk(NTHR);
#define CS_LAUNCH(SDTC, H0C, HTC)                                                          \
  hipLaunchKernelGGL((r2d_gdn_chunk_scan_kernel<SDTC, H0C, HTC>), grid, blk, 0,            \
      (hipStream_t)stream,                                                                 \
      (const unsigned short*)q, (const unsigned short*)k, (const unsigned short*)v,        \
      (const unsigned short*)A, (const float*)g, (const float*)beta,                       \
      (const cs_state<SDTC>::T*)h0, (unsigned short*)o, (cs_state<SDTC>::T*)ht,            \
      (const int*)cu, (const int*)ssm_state_indices, (indices_stride > 0 ? indices_stride : 1),  \
      st_slot, st_head, H, Hg, scale)
#define CS_PICK(SDTC)                                                                      \
  do { if (h0 && ht) CS_LAUNCH(SDTC, true, true);                                          \
       else if (h0)  CS_LAUNCH(SDTC, true, false);                                         \
       else if (ht)  CS_LAUNCH(SDTC, false, true);                                         \
       else          CS_LAUNCH(SDTC, false, false); } while (0)
  if (state_fp16) CS_PICK(1); else CS_PICK(0);
#undef CS_PICK
#undef CS_LAUNCH
  return (int)hipGetLastError();
}

// Packed-layout entry point for the out-of-tree vLLM caller: one state per batch row,
// [N, H, V, K].
extern "C" int r2d_gdn_chunk_scan_k128_v128_c64_bf16(
    const void* q, const void* k, const void* v, const void* A, const void* g,
    const void* beta, const void* h0, void* o, void* ht, const void* cu,
    int N, int H, int Hg, int K, int V, int bt, float scale, int state_fp16, void* stream)
{
  return r2d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(q, k, v, A, g, beta, h0, o, ht, cu,
                                                    nullptr, 0, 0, 0, N, H, Hg, K, V, bt, scale,
                                                    state_fp16, stream);
}

// The compiled geometry, so callers can check a model's GDN shape against it.
extern "C" void r2d_gdn_dims(int* head_k, int* head_v, int* chunk) {
  if (head_k) *head_k = KD;
  if (head_v) *head_v = VD;
  if (chunk)  *chunk  = BT;
}

// ============================================================== 2-stage non-DPP GDN prefill
// Stage 1 (gdn_chunk_h_kernel): 192+ blocks at TP=4 (VD/8 x H x N, 64 threads), holds state
// in FP32 registers and runs pure v_fmac_f32 (full BF16 exponent range, zero DPP emulation).
// Writes per-chunk BF16 state snapshots S_all[chunk_id, hv, V, K] and V'_all[T, H, V].
// Stage 2 (gdn_chunk_o_kernel): 768+ blocks at TP=4 (VD/64 x nchunks_ub x H, 128 threads),
// computes Q@K^T, Q@S, and sA@V' in 64x64 non-DPP v_fmac_f32 tiles fully parallel over chunks.

__device__ __forceinline__ float gdn_bf2f_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}
__device__ __forceinline__ float gdn_bf2f_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}
typedef _Float16 gdn_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t gdn_f16x2_pk(float a, float b) {
  return __builtin_bit_cast(uint32_t, (gdn_f16x2)__builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ __forceinline__ uint32_t gdn_bf2_to_f16x2(uint32_t bf2) {
  return gdn_f16x2_pk(__uint_as_float(bf2 << 16), __uint_as_float(bf2 & 0xffff0000u));
}
__device__ __forceinline__ float gdn_fdot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(gdn_f16x2, a),
                                __builtin_bit_cast(gdn_f16x2, b), c, false);
}

template <int SDT, bool H0 = true, bool HT = true>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void gdn_chunk_h_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ Amat, const float* __restrict__ gcs,
    const float* __restrict__ beta,
    const typename cs_state<SDT>::T* __restrict__ h0,
    typename cs_state<SDT>::T* __restrict__ ht,
    uint16_t* __restrict__ S_all, uint16_t* __restrict__ Vp_all,
    const int* __restrict__ cu, const int* __restrict__ sidx, long sidx_stride,
    long st_slot, long st_head, int N, int H, int Hg)
{
  const int bv = (int)blockIdx.x, hv = (int)blockIdx.y, nq = (int)blockIdx.z;
  const int hq = hv / (H / Hg), v0 = bv * 16;
  const long si = sidx ? (long)sidx[(size_t)nq * sidx_stride] : (long)nq;
  if (si < 0) return;

  const int tb = cu[nq], te = cu[nq + 1];
  const int nchunk = (te - tb + BT - 1) / BT;
  int chunk_base = 0;
  for (int i = 0; i < nq; ++i) chunk_base += (cu[i + 1] - cu[i] + BT - 1) / BT;

  const size_t st_base = (size_t)si * st_slot + (size_t)hv * st_head;
  const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int sv_base = wave * 4;
  const int sk_base = lane * 4;

  float st[4][4];
  if constexpr (!H0) {
#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
      st[vi][0] = 0.0f; st[vi][1] = 0.0f; st[vi][2] = 0.0f; st[vi][3] = 0.0f;
    }
  } else {
    const typename cs_state<SDT>::T* hp = h0 + st_base + (size_t)(v0 + sv_base) * KD + sk_base;
    if constexpr (SDT == 0) {
#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        const float4 a = *(const float4*)(hp + (size_t)vi * KD);
        st[vi][0] = a.x; st[vi][1] = a.y; st[vi][2] = a.z; st[vi][3] = a.w;
      }
    } else {
#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        const uint2 w2 = *(const uint2*)(hp + (size_t)vi * KD);
        union { uint32_t w; _Float16 h[2]; } x0, x1;
        x0.w = w2.x; x1.w = w2.y;
        st[vi][0] = (float)x0.h[0]; st[vi][1] = (float)x0.h[1];
        st[vi][2] = (float)x1.h[0]; st[vi][3] = (float)x1.h[1];
      }
    }
  }

  __shared__ __attribute__((aligned(16))) uint32_t sK[BT][64];
  __shared__ __attribute__((aligned(16))) union {
    uint32_t sS[64][16];
    uint16_t sGvp_h[16][BT];
  } su;
  __shared__ __attribute__((aligned(16))) uint16_t sW[16][BT];
  __shared__ float s_ge[BT], s_gv[BT], s_bt[BT];

  const int k_st_k4 = tid & 15;
  const int k_st_r0 = tid >> 4;
  const int k_st_kc = k_st_k4 * 8;
  const size_t krs = (size_t)Hg * KD, vrs = (size_t)H * VD, ars = (size_t)H * BT;

  const int kp0 = lane * 2;
  const int s_vsw = (wave ^ (lane & 3)) * 4;
  const int t0 = tid >> 2;
  const int t1_s3 = t0 + 32;
  const int t1_s4 = 63 - t0;
  const int vg = tid & 3;
  const int st_k4 = lane >> 1;
  const int st_dw2 = (lane & 1) * 2;

  for (int ci = 0; ci < nchunk; ++ci) {
    const int c0 = tb + ci * BT;
    const int nval = min(BT, te - c0);
    const int lim = nval - 1;
    const float gl = gcs[(size_t)(c0 + lim) * H + hv];

    if (tid < BT) {
      const bool ok = tid < nval;
      const float ggr = ok ? gcs[(size_t)(c0 + tid) * H + hv] : 0.0f;
      const float btr = ok ? beta[(size_t)(c0 + tid) * H + hv] : 0.0f;
      s_bt[tid] = btr;
      s_ge[tid] = ok ? __expf(ggr) : 0.0f;
      s_gv[tid] = ok ? __expf(gl - ggr) : 0.0f;
    }

    // ---- Step 1/2: save S_all (bf16) + stage su.sS[64][16] (swizzled f16x2) ----
    {
      uint16_t* sd = S_all + ((size_t)(chunk_base + ci) * H + hv) * ((size_t)VD * KD) +
                     (size_t)(v0 + sv_base) * KD + sk_base;
#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        const uint2 pk = make_uint2(cs_pk_bf16(st[vi][0], st[vi][1]),
                                    cs_pk_bf16(st[vi][2], st[vi][3]));
        *(uint2*)(sd + (size_t)vi * KD) = pk;
        su.sS[kp0][s_vsw + vi]     = gdn_f16x2_pk(st[vi][0], st[vi][1]);
        su.sS[kp0 + 1][s_vsw + vi] = gdn_f16x2_pk(st[vi][2], st[vi][3]);
      }
    }

    // ---- Stage K into sK[BT][64] (XOR swizzled on row & 7, converted to f16x2) ----
    {
      const uint16_t* kg = k + (size_t)c0 * krs + (size_t)hq * KD + k_st_kc;
#pragma unroll 2
      for (int u = 0; u < 8; ++u) {
        const int row = k_st_r0 + u * 8;
        const uint4 kv = (row < nval) ? *(const uint4*)(kg + (size_t)row * krs) : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sK[row][(k_st_k4 ^ (row & 7)) * 4] = make_uint4(
            gdn_bf2_to_f16x2(kv.x), gdn_bf2_to_f16x2(kv.y),
            gdn_bf2_to_f16x2(kv.z), gdn_bf2_to_f16x2(kv.w));
      }
    }
    lds_barrier();

    // ---- Step 3: U = K @ S (2x4 tile, su.sS packed f16x2) + W -> sW (fp32) ----
    {
      float u0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      float u1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

#pragma unroll 1
      for (int k4 = 0; k4 < 16; ++k4) {
        const uint4 kv0 = *(const uint4*)&sK[t0][(k4 ^ (t0 & 7)) * 4];
        const uint4 kv1 = *(const uint4*)&sK[t1_s3][(k4 ^ (t1_s3 & 7)) * 4];
        const uint32_t k0d[4] = { kv0.x, kv0.y, kv0.z, kv0.w };
        const uint32_t k1d[4] = { kv1.x, kv1.y, kv1.z, kv1.w };
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const int kp = k4 * 4 + d;
          const int sw_v = ((k4 & 1) << 1) | (d >> 1);
          const uint4 sv = *(const uint4*)&su.sS[kp][(vg ^ sw_v) * 4];
          u0[0] = gdn_fdot2(k0d[d], sv.x, u0[0]);
          u0[1] = gdn_fdot2(k0d[d], sv.y, u0[1]);
          u0[2] = gdn_fdot2(k0d[d], sv.z, u0[2]);
          u0[3] = gdn_fdot2(k0d[d], sv.w, u0[3]);
          u1[0] = gdn_fdot2(k1d[d], sv.x, u1[0]);
          u1[1] = gdn_fdot2(k1d[d], sv.y, u1[1]);
          u1[2] = gdn_fdot2(k1d[d], sv.z, u1[2]);
          u1[3] = gdn_fdot2(k1d[d], sv.w, u1[3]);
        }
      }

      auto write_w = [&](int tok, const float (&u)[4]) {
        if (tok < nval) {
          const uint2 vv = *(const uint2*)(v + (size_t)(c0 + tok) * vrs + (size_t)hv * VD + v0 + vg * 4);
          const float bt = s_bt[tok], ge = s_ge[tok];
          const float w0 = bt * (gdn_bf2f_lo(vv.x) - ge * u[0]);
          const float w1 = bt * (gdn_bf2f_hi(vv.x) - ge * u[1]);
          const float w2 = bt * (gdn_bf2f_lo(vv.y) - ge * u[2]);
          const float w3 = bt * (gdn_bf2f_hi(vv.y) - ge * u[3]);
          sW[vg * 4 + 0][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)w0);
          sW[vg * 4 + 1][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)w1);
          sW[vg * 4 + 2][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)w2);
          sW[vg * 4 + 3][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)w3);
        } else {
          sW[vg * 4 + 0][tok] = 0;
          sW[vg * 4 + 1][tok] = 0;
          sW[vg * 4 + 2][tok] = 0;
          sW[vg * 4 + 3][tok] = 0;
        }
      };
      write_w(t0, u0);
      write_w(t1_s3, u1);
    }
    lds_barrier();

    // ---- Step 4: V' = A @ W (load-balanced (t0, 63 - t0) 2x4 tile, f16 sW + gdn_fdot2) ----
    {
      float vp0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      float vp1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      uint4 a0_next = (t0 < nval && 0 <= t0)
          ? *(const uint4*)(Amat + (size_t)(c0 + t0) * ars + (size_t)hv * BT + 0)
          : make_uint4(0u, 0u, 0u, 0u);
      uint4 a1_next = (t1_s4 < nval && 0 <= t1_s4)
          ? *(const uint4*)(Amat + (size_t)(c0 + t1_s4) * ars + (size_t)hv * BT + 0)
          : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
      for (int jb = 0; jb < 8; ++jb) {
        const int j_base = jb * 8;
        if (j_base >= nval || j_base > t1_s4) break;
        const uint4 a0 = a0_next;
        const uint4 a1 = a1_next;
        const int j_next = j_base + 8;
        if (jb + 1 < 8 && j_next < nval && j_next <= t1_s4) {
          a0_next = (t0 < nval && j_next <= t0)
              ? *(const uint4*)(Amat + (size_t)(c0 + t0) * ars + (size_t)hv * BT + j_next)
              : make_uint4(0u, 0u, 0u, 0u);
          a1_next = (t1_s4 < nval && j_next <= t1_s4)
              ? *(const uint4*)(Amat + (size_t)(c0 + t1_s4) * ars + (size_t)hv * BT + j_next)
              : make_uint4(0u, 0u, 0u, 0u);
        }
        uint32_t a0p[4] = { gdn_bf2_to_f16x2(a0.x), gdn_bf2_to_f16x2(a0.y),
                            gdn_bf2_to_f16x2(a0.z), gdn_bf2_to_f16x2(a0.w) };
        uint32_t a1p[4] = { gdn_bf2_to_f16x2(a1.x), gdn_bf2_to_f16x2(a1.y),
                            gdn_bf2_to_f16x2(a1.z), gdn_bf2_to_f16x2(a1.w) };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int j0 = j_base + 2 * p;
          if (j0 > t0) a0p[p] = 0u;
          else if (j0 + 1 > t0) a0p[p] &= 0xFFFFu;
          if (j0 > t1_s4) a1p[p] = 0u;
          else if (j0 + 1 > t1_s4) a1p[p] &= 0xFFFFu;
        }
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const uint4 wv = *(const uint4*)&sW[vg * 4 + d][j_base];
          vp0[d] = gdn_fdot2(a0p[0], wv.x, vp0[d]);
          vp0[d] = gdn_fdot2(a0p[1], wv.y, vp0[d]);
          vp0[d] = gdn_fdot2(a0p[2], wv.z, vp0[d]);
          vp0[d] = gdn_fdot2(a0p[3], wv.w, vp0[d]);
          vp1[d] = gdn_fdot2(a1p[0], wv.x, vp1[d]);
          vp1[d] = gdn_fdot2(a1p[1], wv.y, vp1[d]);
          vp1[d] = gdn_fdot2(a1p[2], wv.z, vp1[d]);
          vp1[d] = gdn_fdot2(a1p[3], wv.w, vp1[d]);
        }
      }

      auto write_vp = [&](int tok, const float (&vp)[4]) {
        if (tok < nval) {
          const uint2 vpk = make_uint2(cs_pk_bf16(vp[0], vp[1]), cs_pk_bf16(vp[2], vp[3]));
          *(uint2*)(Vp_all + (size_t)(c0 + tok) * vrs + (size_t)hv * VD + v0 + vg * 4) = vpk;
          const float gv_t = s_gv[tok];
          su.sGvp_h[vg * 4 + 0][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)(gv_t * vp[0]));
          su.sGvp_h[vg * 4 + 1][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)(gv_t * vp[1]));
          su.sGvp_h[vg * 4 + 2][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)(gv_t * vp[2]));
          su.sGvp_h[vg * 4 + 3][tok] = (uint16_t)__builtin_bit_cast(uint16_t, (_Float16)(gv_t * vp[3]));
        } else {
          su.sGvp_h[vg * 4 + 0][tok] = 0;
          su.sGvp_h[vg * 4 + 1][tok] = 0;
          su.sGvp_h[vg * 4 + 2][tok] = 0;
          su.sGvp_h[vg * 4 + 3][tok] = 0;
        }
      };
      write_vp(t0, vp0);
      write_vp(t1_s4, vp1);
    }
    lds_barrier();

    // ---- Step 5: S = exp(gl) * S + (gv * V')^T @ K (4x4 tile per thread, fdot2) ----
    {
      const float ec = __expf(gl);
#pragma unroll
      for (int vi = 0; vi < 4; ++vi) {
        st[vi][0] *= ec; st[vi][1] *= ec; st[vi][2] *= ec; st[vi][3] *= ec;
      }

      for (int tr8 = 0; tr8 < nval; tr8 += 8) {
        const uint4 gvp0_v = *(const uint4*)&su.sGvp_h[sv_base + 0][tr8];
        const uint4 gvp1_v = *(const uint4*)&su.sGvp_h[sv_base + 1][tr8];
        const uint4 gvp2_v = *(const uint4*)&su.sGvp_h[sv_base + 2][tr8];
        const uint4 gvp3_v = *(const uint4*)&su.sGvp_h[sv_base + 3][tr8];
        const uint32_t gvp0_a[4] = { gvp0_v.x, gvp0_v.y, gvp0_v.z, gvp0_v.w };
        const uint32_t gvp1_a[4] = { gvp1_v.x, gvp1_v.y, gvp1_v.z, gvp1_v.w };
        const uint32_t gvp2_a[4] = { gvp2_v.x, gvp2_v.y, gvp2_v.z, gvp2_v.w };
        const uint32_t gvp3_a[4] = { gvp3_v.x, gvp3_v.y, gvp3_v.z, gvp3_v.w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int tr0 = tr8 + 2 * s;
          const int tr1 = tr0 + 1;
          const uint32_t gvp0 = gvp0_a[s];
          const uint32_t gvp1 = gvp1_a[s];
          const uint32_t gvp2 = gvp2_a[s];
          const uint32_t gvp3 = gvp3_a[s];
          const uint2 kv0 = *(const uint2*)&sK[tr0][(st_k4 ^ (tr0 & 7)) * 4 + st_dw2];
          const uint2 kv1 = *(const uint2*)&sK[tr1][(st_k4 ^ (tr1 & 7)) * 4 + st_dw2];
          const uint32_t kp0 = __builtin_amdgcn_perm(kv1.x, kv0.x, 0x05040100u);
          const uint32_t kp1 = __builtin_amdgcn_perm(kv1.x, kv0.x, 0x07060302u);
          const uint32_t kp2 = __builtin_amdgcn_perm(kv1.y, kv0.y, 0x05040100u);
          const uint32_t kp3 = __builtin_amdgcn_perm(kv1.y, kv0.y, 0x07060302u);

          st[0][0] = gdn_fdot2(gvp0, kp0, st[0][0]); st[0][1] = gdn_fdot2(gvp0, kp1, st[0][1]);
          st[0][2] = gdn_fdot2(gvp0, kp2, st[0][2]); st[0][3] = gdn_fdot2(gvp0, kp3, st[0][3]);

          st[1][0] = gdn_fdot2(gvp1, kp0, st[1][0]); st[1][1] = gdn_fdot2(gvp1, kp1, st[1][1]);
          st[1][2] = gdn_fdot2(gvp1, kp2, st[1][2]); st[1][3] = gdn_fdot2(gvp1, kp3, st[1][3]);

          st[2][0] = gdn_fdot2(gvp2, kp0, st[2][0]); st[2][1] = gdn_fdot2(gvp2, kp1, st[2][1]);
          st[2][2] = gdn_fdot2(gvp2, kp2, st[2][2]); st[2][3] = gdn_fdot2(gvp2, kp3, st[2][3]);

          st[3][0] = gdn_fdot2(gvp3, kp0, st[3][0]); st[3][1] = gdn_fdot2(gvp3, kp1, st[3][1]);
          st[3][2] = gdn_fdot2(gvp3, kp2, st[3][2]); st[3][3] = gdn_fdot2(gvp3, kp3, st[3][3]);
        }
      }
    }
    if (ci + 1 < nchunk) lds_barrier();
  }

  if constexpr (!HT) return;
  typename cs_state<SDT>::T* hp = ht + st_base + (size_t)(v0 + sv_base) * KD + sk_base;
  if constexpr (SDT == 0) {
#pragma unroll
    for (int vi = 0; vi < 4; ++vi)
      *(float4*)(hp + (size_t)vi * KD) = make_float4(st[vi][0], st[vi][1], st[vi][2], st[vi][3]);
  } else {
#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
      union { uint32_t w; _Float16 h[2]; } x0, x1;
      x0.h[0] = (_Float16)st[vi][0]; x0.h[1] = (_Float16)st[vi][1];
      x1.h[0] = (_Float16)st[vi][2]; x1.h[1] = (_Float16)st[vi][3];
      *(uint2*)(hp + (size_t)vi * KD) = make_uint2(x0.w, x1.w);
    }
  }
}

__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void gdn_chunk_o_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const float* __restrict__ gcs, const uint16_t* __restrict__ S_all,
    const uint16_t* __restrict__ Vp_all, uint16_t* __restrict__ o,
    const int* __restrict__ cu, const int* __restrict__ sidx, long sidx_stride,
    int N, int H, int Hg, float scale)
{
  int nq = -1, tb = 0, te = 0, ci = 0;
  {
    int acc = 0;
    const int want = (int)blockIdx.y;
    for (int i = 0; i < N; ++i) {
      const int b = cu[i], e = cu[i + 1];
      const int nc = (e - b + BT - 1) / BT;
      if (want < acc + nc) { nq = i; tb = b; te = e; ci = want - acc; break; }
      acc += nc;
    }
    if (nq < 0) return;
  }
  const long si = sidx ? (long)sidx[(size_t)nq * sidx_stride] : (long)nq;
  if (si < 0) return;

  const int c0 = tb + ci * BT;
  const int nval = min(BT, te - c0);
  if (nval <= 0) return;
  const int lim = nval - 1;
  const int chunk_id = (int)blockIdx.y, hv = (int)blockIdx.z, hq = hv / (H / Hg);

  __shared__ __attribute__((aligned(16))) uint32_t sQ[64][64];
  __shared__ __attribute__((aligned(16))) union {
    uint32_t sB[16][64];
    uint32_t sVp[16][64];
  } sm;
  __shared__ __attribute__((aligned(16))) uint32_t sA[32][64];
  __shared__ float s_gg[BT], s_ge[BT];

  const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave >> 1, wn = wave & 1;
  const int lm = lane >> 2, ln = lane & 3;
  const int a_col = wm * 32 + lm * 4;
  const int b_col0 = wn * 32 + ln * 4;
  const int b_col1 = b_col0 + 16;

  if (tid < BT) {
    const float gl = gcs[(size_t)(c0 + lim) * H + hv];
    const bool ok = tid < nval;
    const float ggr = ok ? gcs[(size_t)(c0 + tid) * H + hv] : 0.0f;
    s_gg[tid] = ok ? ggr : gl;
    s_ge[tid] = ok ? __expf(ggr) : 0.0f;
  }

  const size_t qrs = (size_t)Hg * KD, vrs = (size_t)H * VD;
  const int ld_r0 = tid >> 2, ld_r1 = ld_r0 + 32, ld_kg = tid & 3;
  const int sw_ld = ld_kg << 3;
  const uint16_t* qp0 = q + (size_t)(c0 + min(ld_r0, lim)) * qrs + (size_t)hq * KD + ld_kg * 8;
  const uint16_t* qp1 = q + (size_t)(c0 + min(ld_r1, lim)) * qrs + (size_t)hq * KD + ld_kg * 8;
  const uint16_t* kp0 = k + (size_t)(c0 + min(ld_r0, lim)) * qrs + (size_t)hq * KD + ld_kg * 8;
  const uint16_t* kp1 = k + (size_t)(c0 + min(ld_r1, lim)) * qrs + (size_t)hq * KD + ld_kg * 8;
  const bool ld_ok0 = ld_r0 < nval, ld_ok1 = ld_r1 < nval;

  // Stage full Q[128][64] once into sQ[64][64] (eliminates 2/3 of Q HBM loads & conversions)
  for (int kt = 0; kt < 4; ++kt) {
    const int k0 = kt * 32;
    const uint4 qv0 = ld_ok0 ? *(const uint4*)(qp0 + k0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 qv1 = ld_ok1 ? *(const uint4*)(qp1 + k0) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t qd0[4] = { qv0.x, qv0.y, qv0.z, qv0.w };
    const uint32_t qd1[4] = { qv1.x, qv1.y, qv1.z, qv1.w };
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sQ[kt * 16 + ld_kg * 4 + d][ld_r0 ^ sw_ld] = gdn_bf2_to_f16x2(qd0[d]);
      sQ[kt * 16 + ld_kg * 4 + d][ld_r1 ^ sw_ld] = gdn_bf2_to_f16x2(qd1[d]);
    }
  }

  // ---- Phase A1: P = Q @ K^T -> sA (scaled causal weight matrix) ----
  {
    float acc[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im)
#pragma unroll
      for (int in = 0; in < 8; ++in) acc[im][in] = 0.0f;

    const bool tri_active = !(wm == 0 && wn == 1);
    uint4 kv0 = ld_ok0 ? *(const uint4*)(kp0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 kv1 = ld_ok1 ? *(const uint4*)(kp1) : make_uint4(0u, 0u, 0u, 0u);
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t kd0[4] = { kv0.x, kv0.y, kv0.z, kv0.w };
      const uint32_t kd1[4] = { kv1.x, kv1.y, kv1.z, kv1.w };
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        sm.sB[ld_kg * 4 + d][ld_r0 ^ sw_ld] = gdn_bf2_to_f16x2(kd0[d]);
        sm.sB[ld_kg * 4 + d][ld_r1 ^ sw_ld] = gdn_bf2_to_f16x2(kd1[d]);
      }
      lds_barrier();
      if (kt + 1 < 4) {
        const int knext = (kt + 1) * 32;
        kv0 = ld_ok0 ? *(const uint4*)(kp0 + knext) : make_uint4(0u, 0u, 0u, 0u);
        kv1 = ld_ok1 ? *(const uint4*)(kp1 + knext) : make_uint4(0u, 0u, 0u, 0u);
      }

      if (tri_active) {
#pragma unroll 1
        for (int kg = 0; kg < 4; ++kg) {
          const int sw = kg << 3;
          const uint32_t* pa = &sQ[kt * 16 + kg * 4][a_col ^ sw];
          const uint32_t* pb0 = &sm.sB[kg * 4][b_col0 ^ sw];
          const uint32_t* pb1 = &sm.sB[kg * 4][b_col1 ^ sw];
#pragma unroll 2
          for (int d = 0; d < 4; ++d) {
            const uint4 av = *(const uint4*)(pa + d * 64);
            const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
            const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
            const uint32_t au[4] = { av.x, av.y, av.z, av.w };
            const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
              for (int in = 0; in < 8; ++in)
                acc[im][in] = gdn_fdot2(au[im], bu[in], acc[im][in]);
          }
        }
      }
      if (kt < 3) lds_barrier();
    }

    const int jp0 = b_col0 >> 1, jp1 = b_col1 >> 1;
    const int sw0 = (jp0 >> 2) << 3, sw1 = (jp1 >> 2) << 3;
    if (!tri_active) {
      *(uint4*)&sA[jp0 + 0][a_col ^ sw0] = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)&sA[jp0 + 1][a_col ^ sw0] = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)&sA[jp1 + 0][a_col ^ sw1] = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)&sA[jp1 + 1][a_col ^ sw1] = make_uint4(0u, 0u, 0u, 0u);
    } else {
      float gi[4], gj[8];
#pragma unroll
      for (int im = 0; im < 4; ++im) gi[im] = s_gg[a_col + im];
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        gj[in]     = s_gg[b_col0 + in];
        gj[in + 4] = s_gg[b_col1 + in];
      }
      uint32_t pk[4][4];
#pragma unroll
      for (int im = 0; im < 4; ++im) {
        const int ii = a_col + im;
        float vals[8];
#pragma unroll
        for (int in = 0; in < 8; ++in) {
          float x = acc[im][in] * (scale * __expf(gi[im] - gj[in]));
          asm volatile("" : "+v"(x));
          const int jj = (in < 4) ? (b_col0 + in) : (b_col1 + in - 4);
          vals[in] = (ii < nval && jj < nval && jj <= ii) ? x : 0.0f;
        }
        pk[0][im] = gdn_f16x2_pk(vals[0], vals[1]);
        pk[1][im] = gdn_f16x2_pk(vals[2], vals[3]);
        pk[2][im] = gdn_f16x2_pk(vals[4], vals[5]);
        pk[3][im] = gdn_f16x2_pk(vals[6], vals[7]);
      }
      *(uint4*)&sA[jp0 + 0][a_col ^ sw0] = make_uint4(pk[0][0], pk[0][1], pk[0][2], pk[0][3]);
      *(uint4*)&sA[jp0 + 1][a_col ^ sw0] = make_uint4(pk[1][0], pk[1][1], pk[1][2], pk[1][3]);
      *(uint4*)&sA[jp1 + 0][a_col ^ sw1] = make_uint4(pk[2][0], pk[2][1], pk[2][2], pk[2][3]);
      *(uint4*)&sA[jp1 + 1][a_col ^ sw1] = make_uint4(pk[3][0], pk[3][1], pk[3][2], pk[3][3]);
    }
    lds_barrier();
  }

  // ---- Phases A2 + B across vh = 0..1 (v0 = vh * 64) reusing sA & sQ ----
#pragma unroll 1
  for (int vh = 0; vh < 2; ++vh) {
    const int v0 = vh * 64;

    // ---- Phase A2: O = (scale * ge) * (Q @ S_all^T) ----
    float acc[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im)
#pragma unroll
      for (int in = 0; in < 8; ++in) acc[im][in] = 0.0f;

    const uint16_t* sp_base = S_all + ((size_t)chunk_id * H + hv) * ((size_t)VD * KD) +
                              (size_t)v0 * KD + ld_kg * 8;
    const uint16_t* sp0 = sp_base + (size_t)ld_r0 * KD;
    const uint16_t* sp1 = sp_base + (size_t)ld_r1 * KD;

    uint4 sv0 = *(const uint4*)(sp0);
    uint4 sv1 = *(const uint4*)(sp1);
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t sd0[4] = { sv0.x, sv0.y, sv0.z, sv0.w };
      const uint32_t sd1[4] = { sv1.x, sv1.y, sv1.z, sv1.w };
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        sm.sB[ld_kg * 4 + d][ld_r0 ^ sw_ld] = gdn_bf2_to_f16x2(sd0[d]);
        sm.sB[ld_kg * 4 + d][ld_r1 ^ sw_ld] = gdn_bf2_to_f16x2(sd1[d]);
      }
      lds_barrier();
      if (kt + 1 < 4) {
        const int knext = (kt + 1) * 32;
        sv0 = *(const uint4*)(sp0 + knext);
        sv1 = *(const uint4*)(sp1 + knext);
      }

#pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const int sw = kg << 3;
        const uint32_t* pa = &sQ[kt * 16 + kg * 4][a_col ^ sw];
        const uint32_t* pb0 = &sm.sB[kg * 4][b_col0 ^ sw];
        const uint32_t* pb1 = &sm.sB[kg * 4][b_col1 ^ sw];
#pragma unroll 2
        for (int d = 0; d < 4; ++d) {
          const uint4 av = *(const uint4*)(pa + d * 64);
          const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
          const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
          const uint32_t au[4] = { av.x, av.y, av.z, av.w };
          const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in)
              acc[im][in] = gdn_fdot2(au[im], bu[in], acc[im][in]);
        }
      }
      lds_barrier();
    }

    {
#pragma unroll
      for (int im = 0; im < 4; ++im) {
        const float f = scale * s_ge[a_col + im];
#pragma unroll
        for (int in = 0; in < 8; ++in) acc[im][in] *= f;
      }
    }

    // ---- Phase B: stage Vp_all into sm.sVp[16][64] (2 passes of 32 tokens) & O += sA @ Vp ----
    {
      const int vp_v4 = (tid & 15) * 4;
      const int vp_j0_base = (tid >> 4) * 2;
      const uint16_t* vpp = Vp_all + (size_t)hv * VD + v0 + vp_v4;
      uint2 r0[2], r1[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int j0 = u * 16 + vp_j0_base;
        r0[u] = (j0 < nval) ? *(const uint2*)(vpp + (size_t)(c0 + j0) * vrs) : make_uint2(0u, 0u);
        r1[u] = (j0 + 1 < nval) ? *(const uint2*)(vpp + (size_t)(c0 + j0 + 1) * vrs) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int jp = u * 8 + (tid >> 4);
        const uint32_t pk0 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].x, r0[u].x, 0x05040100u));
        const uint32_t pk1 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].x, r0[u].x, 0x07060302u));
        const uint32_t pk2 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].y, r0[u].y, 0x05040100u));
        const uint32_t pk3 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].y, r0[u].y, 0x07060302u));
        *(uint4*)&sm.sVp[jp][vp_v4 ^ ((jp >> 2) << 3)] = make_uint4(pk0, pk1, pk2, pk3);
      }
      lds_barrier();
      if (nval > 32) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int j0 = 32 + u * 16 + vp_j0_base;
          r0[u] = (j0 < nval) ? *(const uint2*)(vpp + (size_t)(c0 + j0) * vrs) : make_uint2(0u, 0u);
          r1[u] = (j0 + 1 < nval) ? *(const uint2*)(vpp + (size_t)(c0 + j0 + 1) * vrs) : make_uint2(0u, 0u);
        }
      }
#pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const int sw = kg << 3;
        const uint32_t* pa = &sA[kg * 4][a_col ^ sw];
        const uint32_t* pb0 = &sm.sVp[kg * 4][b_col0 ^ sw];
        const uint32_t* pb1 = &sm.sVp[kg * 4][b_col1 ^ sw];
#pragma unroll 2
        for (int d = 0; d < 4; ++d) {
          const uint4 av = *(const uint4*)(pa + d * 64);
          const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
          const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
          const uint32_t au[4] = { av.x, av.y, av.z, av.w };
          const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in)
              acc[im][in] = gdn_fdot2(au[im], bu[in], acc[im][in]);
        }
      }
      if (nval > 32) {
        lds_barrier();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int jp = u * 8 + (tid >> 4);
          const uint32_t pk0 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].x, r0[u].x, 0x05040100u));
          const uint32_t pk1 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].x, r0[u].x, 0x07060302u));
          const uint32_t pk2 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].y, r0[u].y, 0x05040100u));
          const uint32_t pk3 = gdn_bf2_to_f16x2(__builtin_amdgcn_perm(r1[u].y, r0[u].y, 0x07060302u));
          *(uint4*)&sm.sVp[jp][vp_v4 ^ ((jp >> 2) << 3)] = make_uint4(pk0, pk1, pk2, pk3);
        }
        lds_barrier();
        if (wm == 1) {
#pragma unroll 1
          for (int kg = 0; kg < 4; ++kg) {
            const int sw_a = (4 + kg) << 3, sw_b = kg << 3;
            const uint32_t* pa = &sA[(4 + kg) * 4][a_col ^ sw_a];
            const uint32_t* pb0 = &sm.sVp[kg * 4][b_col0 ^ sw_b];
            const uint32_t* pb1 = &sm.sVp[kg * 4][b_col1 ^ sw_b];
#pragma unroll 2
            for (int d = 0; d < 4; ++d) {
              const uint4 av = *(const uint4*)(pa + d * 64);
              const uint4 bv0 = *(const uint4*)(pb0 + d * 64);
              const uint4 bv1 = *(const uint4*)(pb1 + d * 64);
              const uint32_t au[4] = { av.x, av.y, av.z, av.w };
              const uint32_t bu[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
#pragma unroll
              for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 8; ++in)
                  acc[im][in] = gdn_fdot2(au[im], bu[in], acc[im][in]);
            }
          }
        }
      }
    }

    // ---- Global store O[c0 + a_col + im, hv, v0 + b_col] ----
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int tok = a_col + im;
      if (tok < nval) {
        uint16_t* op = o + (size_t)(c0 + tok) * vrs + (size_t)hv * VD + v0;
        *(uint2*)(op + b_col0) = make_uint2(cs_pk_bf16(acc[im][0], acc[im][1]),
                                            cs_pk_bf16(acc[im][2], acc[im][3]));
        *(uint2*)(op + b_col1) = make_uint2(cs_pk_bf16(acc[im][4], acc[im][5]),
                                            cs_pk_bf16(acc[im][6], acc[im][7]));
      }
    }
    if (vh == 0) lds_barrier();
  }
}

static size_t gdn_pf_s_bytes(int nchunks_ub, long long H) {
  return (((size_t)nchunks_ub * (size_t)H * VD * KD * 2u) + 255u) & ~(size_t)255u;
}
static size_t gdn_pf_vp_bytes(long long T, long long H) {
  return (((size_t)T * (size_t)H * VD * 2u) + 255u) & ~(size_t)255u;
}

extern "C" int64_t r2d_rad_gdn_chunk_scan_scratch(const RadArgs* a) {
  if (!a) return 0;
  const long long M = r2d_geti_or(a, "M", 0);
  if (M <= 0) return 0;
  const long long ws = a->world_size > 0 ? a->world_size : 1;
  const long long H_est = std::max(16LL, (64LL + ws - 1) / ws);
  const long long n_est = std::max(8LL, std::min(M, 64LL));
  const int nchunks_est = (int)((M + BT - 1) / BT + n_est);
  return (int64_t)(gdn_pf_s_bytes(nchunks_est, H_est) + gdn_pf_vp_bytes(M, H_est));
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r2d_gdn_args.h.
/* ------------------------------------------------------------------ chunk scan */

enum { CS_Q = 0, CS_K, CS_V, CS_A, CS_G, CS_BETA, CS_H0, CS_CU, CS_O, CS_HT, CS_SIDX };

extern "C" int r2d_rad_gdn_chunk_scan(const RadArgs* a, RadStream s) {
    if (gdn_dims_ok() != RAD_OK) return R2D_NO(RAD_E_SHAPE);
    const RadTensor* q  = r2d_opt(a, CS_Q);
    const RadTensor* k  = r2d_opt(a, CS_K);
    const RadTensor* v  = r2d_opt(a, CS_V);
    const RadTensor* A  = r2d_opt(a, CS_A);
    const RadTensor* g  = r2d_opt(a, CS_G);
    const RadTensor* bt = r2d_opt(a, CS_BETA);
    const RadTensor* h0 = r2d_opt(a, CS_H0);
    const RadTensor* cu = r2d_opt(a, CS_CU);
    const RadTensor* o  = r2d_opt(a, CS_O);
    const RadTensor* ht = r2d_opt(a, CS_HT);
    const RadTensor* sidx = r2d_opt(a, CS_SIDX);
    if (!q || !k || !v || !A || !g || !bt || !cu || !o) return R2D_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return R2D_NO(RAD_E_SHAPE);
    if (A->rank != 3 || g->rank != 2 || bt->rank != 2) return R2D_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;

    /* The entry point takes no pitches: everything must be dense. */
    if (!r2d_contig(q) || !r2d_contig(k) || !r2d_contig(v) || !r2d_contig(A) ||
        !r2d_contig(g) || !r2d_contig(bt) || !r2d_contig(o)) return R2D_NO(RAD_E_STRIDE);

    /* bf16 q/k/v/A/out, fp32 gate/beta. */
    R2D_DT(q, RAD_BF16); R2D_DT(k, RAD_BF16); R2D_DT(v, RAD_BF16); R2D_DT(A, RAD_BF16);
    R2D_DT(o, RAD_BF16); R2D_DT(g, RAD_F32);  R2D_DT(bt, RAD_F32);
    /* The state cache is f32 or f16, taken from the operand's dtype (a property of the
     * allocation), so this kernel and the recurrent update, which share the cache, agree on it. */
    const uint32_t st_dt = h0 ? h0->dtype : (ht ? ht->dtype : (uint32_t)RAD_F32);
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return R2D_NO(RAD_E_DTYPE);
    if (h0) R2D_DT(h0, st_dt);
    if (ht) R2D_DT(ht, st_dt);
    /* Slot strides come from the tensor, not from H, V and K, so a cache with padded slots is
     * served too; the engine's own state cache is dense ([n_states, H, V, K] per layer). h0 and
     * ht must share strides, since the kernel uses one base offset for both. */
    long long st_slot = 0, st_head = 0;
    if (h0) {
        if (h0->rank < 2) return R2D_NO(RAD_E_SHAPE);
        st_slot = h0->stride[0];
        st_head = h0->stride[1];
    }
    if (ht) {
        if (ht->rank < 2) return R2D_NO(RAD_E_SHAPE);
        if (h0 && (ht->stride[0] != st_slot || ht->stride[1] != st_head))
            return R2D_NO(RAD_E_STRIDE);
        st_slot = ht->stride[0];
        st_head = ht->stride[1];
    }
    if (sidx) {
        R2D_DT(sidx, RAD_I32);
        if (sidx->rank < 1 || sidx->shape[0] != N) return R2D_NO(RAD_E_SHAPE);
        if (sidx->stride[sidx->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
    }

    const long long T  = q->shape[0];
    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    const long long bt_chunk = A->shape[2];
    if (k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K) return R2D_NO(RAD_E_SHAPE);
    if (v->shape[0] != T || o->shape[0] != T || o->shape[1] != H || o->shape[2] != V)
        return R2D_NO(RAD_E_SHAPE);
    if (A->shape[0] != T || A->shape[1] != H) return R2D_NO(RAD_E_SHAPE);
    if (g->shape[0] != T || g->shape[1] != H) return R2D_NO(RAD_E_SHAPE);
    if (bt->shape[0] != T || bt->shape[1] != H) return R2D_NO(RAD_E_SHAPE);
    if (H == 0 || Hg == 0 || H % Hg) return R2D_NO(RAD_E_SHAPE);

    const float scale = (float)r2d_getf(a, "scale", 1.0);
    const int state_fp16 = st_dt == RAD_F16;

    const int nchunks_ub = (int)((T + BT - 1) / BT + N);
    const size_t s_bytes = gdn_pf_s_bytes(nchunks_ub, H);
    const size_t vp_bytes = gdn_pf_vp_bytes(T, H);
    const size_t need = s_bytes + vp_bytes;
    if (a->scratch && (size_t)a->scratch_bytes >= need) {
        const long use_st_head = st_head > 0 ? (long)st_head : (long)VD * KD;
        const long use_st_slot = st_slot > 0 ? (long)st_slot : (long)H * VD * KD;
        const long si_stride = sidx && sidx->rank >= 2 ? (long)sidx->stride[0] : 1;
        uint16_t* S_all = (uint16_t*)a->scratch;
        uint16_t* Vp_all = (uint16_t*)((uint8_t*)a->scratch + s_bytes);
        hipStream_t hs = (hipStream_t)s;
        dim3 hgrid((unsigned)(VD / 16), (unsigned)H, (unsigned)N);
#define H_LAUNCH(SDTC, H0C, HTC)                                                                \
        hipLaunchKernelGGL((gdn_chunk_h_kernel<SDTC, H0C, HTC>), hgrid, dim3(128), 0, hs,       \
            (const uint16_t*)k->data, (const uint16_t*)v->data, (const uint16_t*)A->data,      \
            (const float*)g->data, (const float*)bt->data,                                      \
            (const cs_state<SDTC>::T*)(h0 ? h0->data : nullptr),                                \
            (cs_state<SDTC>::T*)(ht ? ht->data : nullptr),                                      \
            S_all, Vp_all, (const int*)cu->data,                                                \
            (const int*)(sidx ? sidx->data : nullptr), si_stride, use_st_slot, use_st_head,     \
            N, (int)H, (int)Hg)
#define H_PICK(SDTC)                                                                            \
        do { if (h0 && ht) H_LAUNCH(SDTC, true, true);                                          \
             else if (h0)  H_LAUNCH(SDTC, true, false);                                         \
             else if (ht)  H_LAUNCH(SDTC, false, true);                                         \
             else          H_LAUNCH(SDTC, false, false); } while (0)
        if (state_fp16) H_PICK(1); else H_PICK(0);
#undef H_PICK
#undef H_LAUNCH
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

        dim3 ogrid(1u, (unsigned)nchunks_ub, (unsigned)H);
        hipLaunchKernelGGL(gdn_chunk_o_kernel, ogrid, dim3(128), 0, hs,
            (const uint16_t*)q->data, (const uint16_t*)k->data, (const float*)g->data,
            S_all, Vp_all, (uint16_t*)o->data, (const int*)cu->data,
            (const int*)(sidx ? sidx->data : nullptr), si_stride,
            N, (int)H, (int)Hg, scale);
        return R2D_RAW((int)hipGetLastError());
    }

    return R2D_RAW(r2d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(
        q->data, k->data, v->data, A->data, g->data, bt->data,
        h0 ? h0->data : nullptr, o->data, ht ? ht->data : nullptr, cu->data,
        sidx ? sidx->data : nullptr, sidx && sidx->rank >= 2 ? (long)sidx->stride[0] : 1,
        (long)st_slot, (long)st_head,
        N, (int)H, (int)Hg, (int)K, (int)V, (int)bt_chunk, scale, state_fp16, s));
}

