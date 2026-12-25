/* cdna_gemm_f32.hip -- gemm_nt_f32 at decode and verify heights: y[M,N] (f32) = x[M,K] (bf16)
 * . w[N,K]^T, w f32 or bf16, the f32 router projections (GlmRouter, NemoChonk's sigmoid router).
 *
 * The weight is read once and M <= 16, so this is a stream of w with several of each lane's
 * 16-byte loads in flight. f32 accumulation, reduced across lanes and then waves at the end
 * (libgeneric's tile kernel sums in another order: f32 ulps).
 */
#include <hip/hip_runtime.h>

#include "cdna_args.h"
#include "cdna_common.h"
#include "cdna_plugin.h"
#include "cdna_launch.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr int kThreads = 256;
constexpr int kLpc = 16;                 /* lanes a column */
constexpr int kCols = kWave / kLpc;      /* columns a block */
constexpr int kBatch = 6;                /* steps whose loads go out together */

__device__ __forceinline__ float bfv(uint32_t h) { return __uint_as_float(h << 16); }

/* A block of four waves takes kCols columns; wave w the K quarter-steps w, w + 4, ... A wave is
 * kCols groups of kLpc lanes, group c on column c, each lane KPL consecutive k (16 bytes of w)
 * a step: x is read once a block (a quarter a wave) and broadcast within the wave. KPL = 4 for
 * f32 weights, 8 for bf16. */
template <int MT, int WBF16>
__global__ void __launch_bounds__(kThreads)
gemm_f32_stream_kernel(const uint16_t* __restrict__ x, const void* __restrict__ w_raw,
                       float* __restrict__ y, long long xp, long long wp, long long yp,
                       int M, int N, int K)
{
    constexpr int KPL = WBF16 ? 8 : 4;
    constexpr int STEP = KPL * kLpc;   /* k a wave covers a step */
    __shared__ float part[4][kCols][MT];
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid = (int)threadIdx.x / kWave;
    const int c = lane / kLpc, kl = lane % kLpc;
    const int n = (int)blockIdx.x * kCols + c;
    const bool live = n < N;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    const char* wrow = (const char*)w_raw + (long long)(live ? n : 0) * wp * (WBF16 ? 2 : 4);
    constexpr int NB = MT >= 8 ? 2 : (MT >= 4 ? 3 : kBatch);
    constexpr int XW = KPL / 2;   /* dwords of x a lane a row */
    for (int k0 = wid * STEP; k0 < K; k0 += 4 * STEP * NB) {
        uint4 wv[NB];
        uint32_t xu[NB][MT][XW];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int k = k0 + b * 4 * STEP + kl * KPL;
            const bool kin = k < K;
            wv[b] = (live && kin) ? *(const uint4*)(wrow + (long long)k * (WBF16 ? 2 : 4))
                                  : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint16_t* xr = x + (long long)m * xp + k;
                if constexpr (XW == 4) {
                    const uint4 t = (kin && m < M) ? *(const uint4*)xr : make_uint4(0, 0, 0, 0);
                    xu[b][m][0] = t.x; xu[b][m][1] = t.y; xu[b][m][2] = t.z; xu[b][m][3] = t.w;
                } else {
                    const uint2 t = (kin && m < M) ? *(const uint2*)xr : make_uint2(0, 0);
                    xu[b][m][0] = t.x; xu[b][m][1] = t.y;
                }
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float wf[KPL];
            if constexpr (WBF16) {
                const uint32_t u[4] = { wv[b].x, wv[b].y, wv[b].z, wv[b].w };
#pragma unroll
                for (int j = 0; j < 4; ++j) { wf[2 * j] = bfv(u[j] & 0xffffu); wf[2 * j + 1] = bfv(u[j] >> 16); }
            } else {
                wf[0] = __uint_as_float(wv[b].x); wf[1] = __uint_as_float(wv[b].y);
                wf[2] = __uint_as_float(wv[b].z); wf[3] = __uint_as_float(wv[b].w);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int j = 0; j < XW; ++j) {
                    acc[m] = fmaf(bfv(xu[b][m][j] & 0xffffu), wf[2 * j], acc[m]);
                    acc[m] = fmaf(bfv(xu[b][m][j] >> 16), wf[2 * j + 1], acc[m]);
                }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = cdna_xor_sum<kLpc>(acc[m]);
        if (kl == 0) part[wid][c][m] = v;
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < kCols * MT; i += kThreads) {
        const int cc = i / MT, m = i % MT, nn = (int)blockIdx.x * kCols + cc;
        if (m < M && nn < N)
            y[(long long)m * yp + nn] = (part[0][cc][m] + part[1][cc][m]) + (part[2][cc][m] + part[3][cc][m]);
    }
}

}  // namespace

extern "C" int cdna_rad_gemm_nt_f32(const RadArgs* a, RadStream stream)
{
    if (!a || a->n_t < 3) return CDNA_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &w = a->t[1], &y = a->t[2];
    const long long N = cdna_geti_or(a, "N", 0), K = cdna_geti_or(a, "K", 0);
    const char* wd = cdna_gets(a, "w_dtype");
    int wbf = 0;
    if (wd && strcmp(wd, "f32") != 0) {
        if (strcmp(wd, "bf16") == 0) wbf = 1;
        else return CDNA_NO(RAD_E_DTYPE);
    }
    if (x.dtype != RAD_BF16 || w.dtype != (wbf ? RAD_BF16 : RAD_F32) || y.dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (!x.data || !w.data || !y.data) return CDNA_NO(RAD_E_INVAL);
    if (N < 1 || K < 1 || x.rank != 2 || w.rank != 2 || y.rank != 2 || x.shape[0] < 1 ||
        x.shape[0] > 16 || x.shape[1] != K || w.shape[0] != N || w.shape[1] != K ||
        y.shape[0] != x.shape[0] || y.shape[1] != N || x.stride[1] != 1 || w.stride[1] != 1 ||
        y.stride[1] != 1 || x.stride[0] < K || w.stride[0] < K || y.stride[0] < N)
        return CDNA_NO(RAD_E_SHAPE);
    const int kpl = wbf ? 8 : 4;
    if (K % kpl || x.stride[0] % kpl || w.stride[0] % kpl || !cdna_aligned(x.data, 16) ||
        !cdna_aligned(w.data, 16))
        return CDNA_NO(RAD_E_ALIGN);
    const int M = (int)x.shape[0];
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)((N + kCols - 1) / kCols)), block(kThreads);
#define LF(MTV, WB) CDNA_KLAUNCH(CDNA_KNAME((gemm_f32_stream_kernel<MTV, WB>)), grid, block, s,         \
                                 (const uint16_t*)x.data, (const void*)w.data, (float*)y.data,            \
                                 x.stride[0], w.stride[0], y.stride[0], M, (int)N, (int)K)
#define LM(WB) do { if (M == 1) LF(1, WB); else if (M <= 2) LF(2, WB); else if (M <= 4) LF(4, WB);        \
                    else if (M <= 8) LF(8, WB); else LF(16, WB); } while (0)
    if (wbf) LM(1); else LM(0);
#undef LM
#undef LF
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
