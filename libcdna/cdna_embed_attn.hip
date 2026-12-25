/* cdna_embed_attn.hip -- embed_attn (whole noncausal segments, libref/ref_pixtral.cpp's eager
 * expression) at head_dim 128, bf16: the Pixtral tower of NemoChonk-Nano (mistrallarge5).
 *
 * libref's arithmetic, in its rounding points: score = round(round(q.k) * scale) in the activation
 * dtype, p = exp(score - max) / sum (f32), rounded to the activation dtype, out = sum_j p_j v_j in
 * f32, rounded once. The sum of exponentials and the dot products are added in a different order
 * than libref's serial loops (a few f32 ulps; every value passes a bf16 rounding afterwards).
 *
 * One workgroup (256 threads) a (query row, head). The keys are walked in chunks of kChunk three
 * times: the maximum, the sum, then the probabilities -- held for the chunk in LDS -- times V, a
 * thread a (dimension, key parity). The tower runs once an image, so this favours simplicity over
 * speed: no MFMA, no scratch.
 */
#include <hip/hip_runtime.h>

#include "cdna_args.h"
#include "cdna_plugin.h"

#include <cmath>
#include <cstdint>

namespace {

constexpr int kD = 128;
constexpr int kThreads = 256;
constexpr int kChunk = 1024;

__device__ __forceinline__ float bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if (f != f) return (uint16_t)((u | 0x400000u) >> 16);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float rnd(float f) { return bf(rne(f)); }

struct EmbedArgs {
    const uint16_t* q; const uint16_t* k; const uint16_t* v; const int32_t* cu; uint16_t* out;
    long qld, kld, vld, old;
    int H, G, S, pad;
    float scale, pad2;
};
static_assert(sizeof(EmbedArgs) == 5 * 8 + 4 * 8 + 4 * 4 + 2 * 4, "EmbedArgs has no padding");

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 32; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor(v, o));
    const int w = threadIdx.x / 64;
    __syncthreads();
    if ((threadIdx.x & 63) == 0) red[w] = v;
    __syncthreads();
    return fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}
__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 32; o >= 1; o >>= 1) v += __shfl_xor(v, o);
    const int w = threadIdx.x / 64;
    __syncthreads();
    if ((threadIdx.x & 63) == 0) red[w] = v;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}

__device__ __forceinline__ float score_at(const EmbedArgs& A, const float* qs, long j, int kh) {
    const uint4* kr = (const uint4*)(A.k + j * A.kld + (long)kh * kD);
    float dot = 0.0f;
#pragma unroll 4
    for (int c = 0; c < kD / 8; ++c) {
        const uint4 w = kr[c];
        const uint32_t p[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            dot += qs[c * 8 + 2 * e] * bf((uint16_t)p[e]);
            dot += qs[c * 8 + 2 * e + 1] * bf((uint16_t)(p[e] >> 16));
        }
    }
    return rnd(rnd(dot) * A.scale);
}

__global__ __launch_bounds__(kThreads) void embed_attn_h128_kernel(EmbedArgs A, long M) {
    __shared__ float qs[kD];
    __shared__ float pr[kChunk];
    __shared__ float red[4];
    __shared__ float acc2[kD];
    const long i = blockIdx.x;
    const int h = blockIdx.y, kh = h / A.G, t = threadIdx.x;
    if (i >= M) return;
    /* The segment holding row i: cu is short (one entry an image), a linear walk. */
    int s = 0;
    while (s + 1 < A.S && A.cu[s + 1] <= i) ++s;
    const long begin = A.cu[s], end = A.cu[s + 1];
    if (t < kD) qs[t] = bf(A.q[i * A.qld + (long)h * kD + t]);
    __syncthreads();

    float mx = -INFINITY;
    for (long j = begin + t; j < end; j += kThreads) mx = fmaxf(mx, score_at(A, qs, j, kh));
    mx = block_max(mx, red);
    float sm = 0.0f;
    for (long j = begin + t; j < end; j += kThreads) sm += expf(score_at(A, qs, j, kh) - mx);
    sm = block_sum(sm, red);

    const int d = t % kD, par = t / kD;   /* two key parities a dimension */
    float acc = 0.0f;
    for (long c0 = begin; c0 < end; c0 += kChunk) {
        const long n = end - c0 < kChunk ? end - c0 : kChunk;
        __syncthreads();
        for (long jj = t; jj < n; jj += kThreads)
            pr[jj] = rnd(expf(score_at(A, qs, c0 + jj, kh) - mx) / sm);
        __syncthreads();
        for (long jj = par; jj < n; jj += 2)
            acc += pr[jj] * bf(A.v[(c0 + jj) * A.vld + (long)kh * kD + d]);
    }
    if (par == 1) acc2[d] = acc;
    __syncthreads();
    if (par == 0) A.out[i * A.old + (long)h * kD + d] = rne(acc + acc2[d]);
}

long long pitch2(const RadTensor* t) {
    if (!t || t->rank != 2 || t->stride[1] != 1) return -1;
    return t->stride[0];
}

}  /* namespace */

extern "C" int cdna_rad_embed_attn(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *cu = &a->t[3], *out = &a->t[4];
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        out->dtype != RAD_BF16 || cu->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    if (cdna_geti_or(a, "head_dim", 0) != kD || cdna_geti_or(a, "causal", 0) != 0)
        return CDNA_NO(RAD_E_UNSUPPORTED);
    const long long G = cdna_geti_or(a, "gqa", 1);
    if (q->rank != 2 || q->shape[1] % kD || G <= 0) return CDNA_NO(RAD_E_SHAPE);
    const long long M = q->shape[0], H = q->shape[1] / kD;
    if (M <= 0 || H % G || k->rank != 2 || v->rank != 2 || out->rank != 2 || cu->rank != 1 ||
        k->shape[0] != M || v->shape[0] != M || out->shape[0] != M || k->shape[1] != H / G * kD ||
        v->shape[1] != H / G * kD || out->shape[1] != H * kD || cu->shape[0] < 2 ||
        cu->stride[0] != 1)
        return CDNA_NO(RAD_E_SHAPE);
    EmbedArgs A{};
    A.q = (const uint16_t*)q->data; A.k = (const uint16_t*)k->data; A.v = (const uint16_t*)v->data;
    A.cu = (const int32_t*)cu->data; A.out = (uint16_t*)out->data;
    A.qld = (long)pitch2(q); A.kld = (long)pitch2(k); A.vld = (long)pitch2(v); A.old = (long)pitch2(out);
    if (A.qld < 0 || A.kld < 0 || A.vld < 0 || A.old < 0 || A.kld % 8 ||
        ((uintptr_t)A.k & 15u))
        return CDNA_NO(RAD_E_STRIDE);
    A.H = (int)H; A.G = (int)G; A.S = (int)(cu->shape[0] - 1);
    A.scale = (float)cdna_getf_or(a, "scale", 1.0 / std::sqrt((double)kD));
    if (!std::isfinite(A.scale) || !(A.scale > 0)) return CDNA_NO(RAD_E_INVAL);
    if (M > 2147483647LL || H > 65535) return CDNA_NO(RAD_E_SHAPE);
    hipLaunchKernelGGL(embed_attn_h128_kernel, dim3((unsigned)M, (unsigned)H), dim3(kThreads), 0,
                       (hipStream_t)stream, A, (long)M);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
