// r2d_gemm_nt_f32.hip - gemm_nt_f32_bf16: the F32 routing and index gate projection.
// C[M, N] f32 = X[M, K] bf16 @ W[N, K]^T, pitched rows on both sides.
// Weights are f32 by default. BF16 compressor weights widen exactly to f32 on load.
//
// The accumulation order is part of the row's contract (the selftest compares byte for byte
// with the host arithmetic): lane l folds k = l, l + 32, ... with fmaf, then an xor butterfly
// over 16, 8, 4, 2, 1 closes the wave. Any tiling must keep that order, so the kernel is one
// wave per output element; the shapes (N <= 512, K <= 16384, small M) make that the right
// size anyway.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"

#include <cstdint>

namespace {

template <bool W_BF16>
__device__ __forceinline__ float load_w_f32(const void* wr, int idx) {
    if constexpr (W_BF16)
        return bf16_to_f32(((const uint16_t*)wr)[idx]);
    else
        return ((const float*)wr)[idx];
}

template <bool W_BF16>
__global__ void __launch_bounds__(32) gemm_nt_f32_kernel(const uint16_t* __restrict__ x,
                                                         const void* __restrict__ w,
                                                         float* __restrict__ y,
                                                         int K, long ldx, long ldw, long ldy) {
    const int m = (int)blockIdx.y;
    const int n = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const uint16_t* xr = x + (long)m * ldx;
    const void* wr = W_BF16 ? (const void*)((const uint16_t*)w + (long)n * ldw)
                            : (const void*)((const float*)w + (long)n * ldw);
    /* The same folds in the same order (k = lane, lane + 32, ...), with each run of kU loads
     * issued before its fmas: one load in flight a lane made the row's 72 steps (K 2304)
     * 72 memory latencies, 21.7 us for a router read of 1.2 MiB on the V620. */
    constexpr int kU = 8;
    float acc = 0.0f;
    int k = lane;
    for (; k + 32 * (kU - 1) < K; k += 32 * kU) {
        float xv[kU], wv[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            xv[u] = bf16_to_f32(xr[k + 32 * u]);
            wv[u] = load_w_f32<W_BF16>(wr, k + 32 * u);
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) acc = fmaf(xv[u], wv[u], acc);
    }
    for (; k < K; k += 32)
        acc = fmaf(bf16_to_f32(xr[k]), load_w_f32<W_BF16>(wr, k), acc);
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) acc += __shfl_xor(acc, mask);
    if (lane == 0) y[(long)m * ldy + n] = acc;
}

/* Tiled M>=8, N>=8 kernel: 16x16 output tile across 8 waves (256 threads), BK=64.
 * Each wave owns 4x8 outputs and steps k = lane, lane+32, ... via LDS, matching the exact
 * per-lane fmaf order and xor butterfly of gemm_nt_f32_kernel so results are byte-identical. */
template <bool W_BF16>
__global__ void __launch_bounds__(256) gemm_nt_f32_tiled_kernel(const uint16_t* __restrict__ x,
                                                                const void* __restrict__ w,
                                                                float* __restrict__ y,
                                                                int M, int N, int K,
                                                                long ldx, long ldw, long ldy) {
    __shared__ float sx[16][64];
    __shared__ float sw[16][64];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0   = (int)blockIdx.y * 16;
    const int n0   = (int)blockIdx.x * 16;
    const int wm   = (wave >> 1) * 4;
    const int wn   = (wave & 1) * 8;
    const int lr   = tid >> 4;
    const int lc   = (tid & 15) << 2;
    const bool x_in = m0 + lr < M;
    const bool w_in = n0 + lr < N;
    const uint16_t* xr = x + (long)(m0 + lr) * ldx;
    const void*     wr = W_BF16 ? (const void*)((const uint16_t*)w + (long)(n0 + lr) * ldw)
                                : (const void*)((const float*)w + (long)(n0 + lr) * ldw);

    float acc[4][8] = {};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (k0 + 64 <= K) {
            if (x_in) {
                const uint16_t* xp = xr + k0 + lc;
                #pragma unroll
                for (int u = 0; u < 4; ++u) sx[lr][lc + u] = bf16_to_f32(xp[u]);
            }
            if (w_in) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) sw[lr][lc + u] = load_w_f32<W_BF16>(wr, k0 + lc + u);
            }
            __syncthreads();
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int koff = step * 32 + lane;
                float xv[4], wv[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) xv[i] = sx[wm + i][koff];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wv[j] = sw[wn + j][koff];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
            }
        } else {
            if (x_in) {
                const uint16_t* xp = xr + k0 + lc;
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (k0 + lc + u < K) sx[lr][lc + u] = bf16_to_f32(xp[u]);
            }
            if (w_in) {
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (k0 + lc + u < K) sw[lr][lc + u] = load_w_f32<W_BF16>(wr, k0 + lc + u);
            }
            __syncthreads();
            for (int step = 0; step < 2; ++step) {
                const int koff = step * 32 + lane;
                if (k0 + koff < K) {
                    float xv[4], wv[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) xv[i] = sx[wm + i][koff];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv[j] = sw[wn + j][koff];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + wm + i;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = n0 + wn + j;
            float v = acc[i][j];
            #pragma unroll
            for (int mask = 16; mask; mask >>= 1) v += __shfl_xor(v, mask);
            if (lane == 0 && r < M && c < N) y[(long)r * ldy + c] = v;
        }
    }
}

}  /* namespace */

extern "C" int r2d_rad_gemm_nt_f32(const RadArgs* a, RadStream stream) {
    const RadTensor* X = r2d_opt(a, 0);
    const RadTensor* W = r2d_opt(a, 1);
    const RadTensor* Y = r2d_opt(a, 2);
    if (!X || !W || !Y) return R2D_NO(RAD_E_INVAL);
    bool w_bf16 = false;
    if (const char* wd = r2d_gets(a, "w_dtype")) {
        if (std::strcmp(wd, "bf16") == 0) w_bf16 = true;
        else if (std::strcmp(wd, "f32") != 0) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    const uint32_t expected_wdt = w_bf16 ? RAD_BF16 : RAD_F32;
    if (X->dtype != RAD_BF16 || W->dtype != expected_wdt || Y->dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    const char* dt = r2d_gets(a, "dtype");
    if (dt && *dt && std::strcmp(dt, "bf16")) return R2D_NO(RAD_E_DTYPE);

    const long long K = r2d_geti_or(a, "K", r2d_dim(W, (int)W->rank - 1));
    const long long N = r2d_geti_or(a, "N", K > 0 ? r2d_numel(W) / K : 0);
    if (K <= 0 || N <= 0 || r2d_numel(W) < N * K) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long ldy = r2d_rows_pitch(Y, N, &M);
    const long long ldx = r2d_rows_pitch(X, K, &Mx);
    long long Mw = 0;
    const long long ldw = r2d_rows_pitch(W, K, &Mw);
    if (ldy < 0 || ldx < 0 || ldw < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mx < M || Mw < N) return R2D_NO(RAD_E_SHAPE);
    if (M > 65535 || N > 0x7fffffffll) return R2D_NO(RAD_E_SHAPE);

    if (M >= 8 && N >= 8 && K <= 0x7fffffffll) {
        dim3 grid((unsigned)((N + 15) / 16), (unsigned)((M + 15) / 16));
        if (w_bf16)
            hipLaunchKernelGGL((gemm_nt_f32_tiled_kernel<true>), grid, 256, 0, (hipStream_t)stream,
                (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y),
                (int)M, (int)N, (int)K, ldx, ldw, ldy);
        else
            hipLaunchKernelGGL((gemm_nt_f32_tiled_kernel<false>), grid, 256, 0, (hipStream_t)stream,
                (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y),
                (int)M, (int)N, (int)K, ldx, ldw, ldy);
    } else {
        dim3 grid((unsigned)N, (unsigned)M);
        if (w_bf16)
            hipLaunchKernelGGL((gemm_nt_f32_kernel<true>), grid, 32, 0, (hipStream_t)stream,
                (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y),
                (int)K, ldx, ldw, ldy);
        else
            hipLaunchKernelGGL((gemm_nt_f32_kernel<false>), grid, 32, 0, (hipStream_t)stream,
                (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y),
                (int)K, ldx, ldw, ldy);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
