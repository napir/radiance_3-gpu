/* cdna_sdsa.hip -- NemoChonk's sparse attention (`*` layers, arch/mistrallarge5/rad_block_sdsa.h)
 * on AMD CDNA1 (gfx908, Instinct MI100, Wave64): the ops of the block that are not the indexer's
 * scoring and selection (cdna_dsa_index.hip).
 *
 *   dsa_quant_pow2_e4m3          dsa_quant: rows of n bf16 to E4M3 + one power-of-two f32 scale
 *   kv_store_fp8ds               kv_store_fp8ds: one K/V head into the 528-byte FP8 row
 *   dsa_index_store_fp8          dsa_index_store: indexer keys and scales into the paged U8 cache
 *   mqa_attn_sparse_h256_{bf16,fp8ds}   mqa_attn_sparse at head_dim 256 over a bf16 [K | V] cache
 *                                or kv_store_fp8ds's rows
 *
 * The quantisers are libref's bytes (libref/ref_sdsa.cpp): scale = ceil_pow2(max(amax, floor) / 448)
 * from the f32 bits ((u + 0x7FFFFF) & 0x7F800000), the quotient correctly rounded, x * (1 / scale)
 * exact for the power-of-two scale, then clamp to +-448 and the software E4M3 nearest-even encode
 * (gfx908 has no FP8 conversion). A slot past the cache stores nothing (libref refuses the launch,
 * which a kernel cannot do after reading device memory).
 *
 * mqa_attn_sparse: one workgroup (four waves) takes a query row, a group of 16 heads and a chunk of
 * its slot list; each wave takes 16-key tiles of the chunk in turn with its own online softmax.
 * S^T = K Q^T and O^T = V^T P^T are CDNA1 bf16 MFMA 16x16x8 chains: K's rows come from global
 * straight into the A fragments (a lane holds 64 contiguous dims of one key; the K dimension of the
 * product is permuted the same way in Q, so the dot is unchanged), Q sits in B fragments for the
 * whole launch, and the S^T accumulator (a lane: one head, keys 4g .. 4g + 3) is P^T's B fragment
 * as is, keys permuted the same way in V^T, which is staged in LDS as bf16 pairs of keys. The FP8
 * row is decoded exactly into bf16 (code * power-of-two scale) as it is loaded.
 *
 * Numerics as libref: f32 logits q.K * scale (bf16 products exact in the f32 MFMA sum), max-
 * subtracted, P rounded to bf16 before PV while the denominator sums the f32 P. libref
 * rounds P against the row's global maximum; here against the running maximum of the tiles the
 * workgroup has seen (the row's maximum while a chunk holds at most 64 live keys), the accumulator
 * rescaled in f32 as in the reference Triton kernel. The waves of a
 * workgroup and the chunks of a row (decode and short verify launches, the partials merged by a
 * second kernel) combine in a fixed order.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include <algorithm>
#include <climits>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

constexpr float kE4m3Max = 448.0f;
constexpr int   kGroup   = 128;

inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE); }

__device__ __forceinline__ float ceil_pow2_bits(float x)
{
    const uint32_t u = (__float_as_uint(x) + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(u);
}

/* scale and inverse for a group's amax (libref group_scale) */
__device__ __forceinline__ float pow2_scale(float amax, float floor_amax, float* inv)
{
    const float s = ceil_pow2_bits(__fdiv_rn(fmaxf(amax, floor_amax), kE4m3Max));
    *inv = s == 0.0f ? 0.0f : __fdiv_rn(1.0f, s);
    return s;
}

__device__ __forceinline__ uint8_t code1(float x, float inv)
{
    return f32_to_e4m3(fminf(fmaxf(x * inv, -kE4m3Max), kE4m3Max));
}

/* libref's RowsOf: logical row i of a [rows, k * n] tensor read as k rows of n each */
struct Rows {
    long long per, rs, piece;
    __host__ __device__ long long off(long long i) const { return (i / per) * rs + (i % per) * piece; }
};

long long rows_of_n(const RadTensor* t, long long n, Rows* r)
{
    if (!t || t->rank != 2 || t->shape[0] < 1 || t->shape[1] < n || t->shape[1] % n ||
        t->stride[1] != 1 || t->stride[0] < t->shape[1])
        return 0;
    r->per = t->shape[1] / n;
    r->rs = t->stride[0];
    r->piece = n;
    return t->shape[0] * r->per;
}

/* ====================================================================== dsa_quant */

/* One wave a row, two values a lane a step (PAIR: n even and every row's x and q at even
 * offsets), else one. */
template <bool PAIR>
__global__ __launch_bounds__(256) void dsa_quant_kernel(const uint16_t* __restrict__ x,
                                                        uint8_t* __restrict__ q,
                                                        float* __restrict__ s, Rows xr, Rows qr,
                                                        Rows sr, int M, int n, float floor_amax)
{
    const int lane = (int)threadIdx.x & 63;
    const int row  = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (row >= M) return;
    const uint16_t* xp = x + xr.off(row);
    uint8_t* qp = q + qr.off(row);
    float amax = 0.0f;
    if constexpr (PAIR) {
        for (int d = lane * 2; d < n; d += 128) {
            const uint32_t w = *(const uint32_t*)(xp + d);
            amax = fmaxf(amax, fmaxf(fabsf(__uint_as_float(w << 16)),
                                     fabsf(__uint_as_float(w & 0xffff0000u))));
        }
    } else {
        for (int d = lane; d < n; d += 64) amax = fmaxf(amax, fabsf(bf16_to_f32(xp[d])));
    }
    amax = wave_max(amax);
    float inv = 0.0f;
    const float sc = pow2_scale(amax, floor_amax, &inv);
    if (lane == 0) s[sr.off(row)] = sc;
    if constexpr (PAIR) {
        for (int d = lane * 2; d < n; d += 128) {
            const uint32_t w = *(const uint32_t*)(xp + d);
            const uint32_t c0 = code1(__uint_as_float(w << 16), inv);
            const uint32_t c1 = code1(__uint_as_float(w & 0xffff0000u), inv);
            *(uint16_t*)(qp + d) = (uint16_t)(c0 | (c1 << 8));
        }
    } else {
        for (int d = lane; d < n; d += 64) qp[d] = code1(bf16_to_f32(xp[d]), inv);
    }
}

/* ====================================================================== kv_store_fp8ds */

template <class T> __device__ __forceinline__ float ld_val(const T* p, long long i);
template <> __device__ __forceinline__ float ld_val<uint16_t>(const uint16_t* p, long long i)
{
    return bf16_to_f32(p[i]);
}
template <> __device__ __forceinline__ float ld_val<_Float16>(const _Float16* p, long long i)
{
    return (float)p[i];
}
template <> __device__ __forceinline__ float ld_val<float>(const float* p, long long i) { return p[i]; }

/* One workgroup a token, a wave a 128-wide group (K's groups, then V's), two values a lane. */
template <class T>
__global__ __launch_bounds__(256) void kv_store_fp8ds_kernel(
    const T* __restrict__ k, const T* __restrict__ v, const void* __restrict__ sm, int sm64,
    uint8_t* __restrict__ kv, Rows kr, Rows vr, long long sm_s, int D, int bs, long long slots,
    long long kv_p, long long kv_t)
{
    const int lane = (int)threadIdx.x & 63, wave = (int)threadIdx.x >> 6;
    const long long t = blockIdx.x;
    const long long sl = sm64 ? ((const int64_t*)sm)[t * sm_s]
                              : (long long)((const int32_t*)sm)[t * sm_s];
    if (sl < 0 || sl >= slots) return;
    uint8_t* dst = kv + (sl / bs) * kv_p + (sl % bs) * kv_t;
    const int groups = 2 * D / kGroup, half = groups / 2;
    for (int g = wave; g < groups; g += 4) {
        const bool is_v = g >= half;
        const T* src = (is_v ? v + vr.off(t) : k + kr.off(t)) + (long long)(g % half) * kGroup + lane * 2;
        const float a = ld_val(src, 0), b = ld_val(src, 1);
        const float amax = wave_max(fmaxf(fabsf(a), fabsf(b)));
        float inv = 0.0f;
        const float sc = pow2_scale(amax, 0.0f, &inv);
        uint8_t* cp = dst + g * kGroup + lane * 2;
        cp[0] = code1(a, inv);
        cp[1] = code1(b, inv);
        if (lane == 0) {
            uint8_t* sp = dst + 2 * D + 4 * g;
            const uint32_t sb = __float_as_uint(sc);
            sp[0] = (uint8_t)sb; sp[1] = (uint8_t)(sb >> 8); sp[2] = (uint8_t)(sb >> 16);
            sp[3] = (uint8_t)(sb >> 24);
        }
    }
}

/* ====================================================================== dsa_index_store */

/* A wave a token: 128 code bytes, two a lane, then the f32 scale at byte 128. */
__global__ __launch_bounds__(256) void dsa_index_store_kernel(
    const uint8_t* __restrict__ k, const float* __restrict__ ks, const int32_t* __restrict__ sm,
    uint8_t* __restrict__ cache, int M, int bs, long long pages, long long kp, long long ksp,
    long long smp, long long cp, long long ct)
{
    const int lane = (int)threadIdx.x & 63;
    const int m = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (m >= M) return;
    const int32_t slot = sm[(long long)m * smp];
    if (slot < 0 || (long long)slot >= pages * bs) return;
    uint8_t* dst = cache + (long long)(slot / bs) * cp + (long long)(slot % bs) * ct;
    const uint8_t* src = k + (long long)m * kp;
    dst[lane] = src[lane];
    dst[lane + 64] = src[lane + 64];
    if (lane == 0) *(float*)(dst + 128) = ks[(long long)m * ksp];
}

/* The fused bf16 form (2.11): LayerNorm of the n = 128 bf16 key (w, optional b, eps), rounded to
 * bf16, then the power-of-two E4M3 quantiser over the row and the scatter, as libref's
 * ref_dsa_index_store; with `gate_in`, the row's gate columns cast to f32 into `gate_out` first.
 * One wave a row, two columns a lane. */
__device__ __forceinline__ float wsum64(float v)
{
    for (int m = 32; m >= 1; m >>= 1) v += __shfl_xor(v, m, 64);
    return v;
}
__device__ __forceinline__ float wmax64(float v)
{
    for (int m = 32; m >= 1; m >>= 1) v = fmaxf(v, __shfl_xor(v, m, 64));
    return v;
}
__global__ __launch_bounds__(256) void dsa_index_store_ln_kernel(
    const uint16_t* __restrict__ k, const float* __restrict__ nw, const float* __restrict__ nb,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache, const uint16_t* __restrict__ gin,
    float* __restrict__ gout, int M, int bs, long long pages, long long kp, long long smp,
    long long cp, long long ct, int gcols, long long gip, long long gop, float eps)
{
    const int lane = (int)threadIdx.x & 63;
    const int m = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (m >= M) return;
    if (gin)
        for (int j = lane; j < gcols; j += 64)
            gout[(long long)m * gop + j] = bf16_to_f32(gin[(long long)m * gip + j]);
    const int32_t slot = sm[(long long)m * smp];
    if (slot < 0 || (long long)slot >= pages * bs) return;
    const uint32_t xx = *(const uint32_t*)(k + (long long)m * kp + 2 * lane);
    const float x0 = bf16_to_f32((uint16_t)xx), x1 = bf16_to_f32((uint16_t)(xx >> 16));
    const float mean = wsum64(x0 + x1) / 128.0f;
    const float d0 = x0 - mean, d1 = x1 - mean;
    const float inv_std = 1.0f / sqrtf(wsum64(d0 * d0 + d1 * d1) / 128.0f + eps);
    const int c = 2 * lane;
    float v0 = d0 * inv_std * nw[c], v1 = d1 * inv_std * nw[c + 1];
    if (nb) { v0 += nb[c]; v1 += nb[c + 1]; }
    const float y0 = bf16_to_f32(f32_to_bf16_nb(v0)), y1 = bf16_to_f32(f32_to_bf16_nb(v1));
    float inv;
    const float sc = pow2_scale(wmax64(fmaxf(fabsf(y0), fabsf(y1))), 0.0f, &inv);
    uint8_t* dst = cache + (long long)(slot / bs) * cp + (long long)(slot % bs) * ct;
    *(uint16_t*)(dst + c) = (uint16_t)code1(y0, inv) | ((uint16_t)code1(y1, inv) << 8);
    if (lane == 0) *(float*)(dst + 128) = sc;
}

/* ====================================================================== mqa_attn_sparse */

constexpr int kD       = 256;
constexpr int kVP      = kD + 4;          /* dwords a key-pair row of the V^T tile (bank spread) */
constexpr int kPart    = kD + 4;          /* floats a partial: O[256], m, l, pad */
constexpr int kSplitRows     = 16;        /* rows a launch may have and split finely */
constexpr int kSplitRowsWide = 64;        /* ... and split at all */
constexpr int kWideFactor    = 4;
constexpr int kMaxSplits     = 32;
static_assert(kMaxSplits <= 64, "the merge reads the chunks' maxima with one wave");
constexpr int kMinChunk      = 64;

struct MqaMeta {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  slots;
    const int32_t*  len;
    uint16_t*       out;
    float*          part;
    long long q_r, q_h, o_r, o_h, kv_p, kv_t, sl_r, sl_c, ln_s;   /* kv strides in bytes */
    int rows, heads, bs, max_sel, max_slots, splits, chunk;
    float sscale;                                                  /* scale */
};
static_assert(sizeof(MqaMeta) == 6 * 8 + 9 * 8 + 8 * 4, "MqaMeta must have no padding");

__device__ __forceinline__ v2short as_v2s(uint32_t u) { return __builtin_bit_cast(v2short, u); }

/* bf16 bits of an E4M3 code times a power-of-two scale, exactly: the code's bits as f16 are its
 * value times 2^-8 (normals and subnormals alike), widened to f32 exactly, scaled by 2^8 * scale,
 * and the f32's top half is the bf16 (at most 4 significant bits: no rounding). */
__device__ __forceinline__ uint32_t e4m3_bf16(uint32_t c, float s256)
{
    const uint32_t h = ((c & 0x7fu) << 7) | ((c & 0x80u) << 8);
    const float f = (float)__builtin_bit_cast(_Float16, (uint16_t)h) * s256;
    return __float_as_uint(f) >> 16;
}
/* four codes (a dword) to two dwords of bf16 pairs */
__device__ __forceinline__ void e4m3x4_bf16(uint32_t w, float s256, uint32_t* o)
{
    o[0] = e4m3_bf16(w & 0xffu, s256) | (e4m3_bf16((w >> 8) & 0xffu, s256) << 16);
    o[1] = e4m3_bf16((w >> 16) & 0xffu, s256) | (e4m3_bf16(w >> 24, s256) << 16);
}

__device__ __forceinline__ void wave_lds_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

/* e^x for x = l - m in logit units (l = q.k * scale, exact for a power-of-two scale), so the
 * difference is as libref's and only the product by log2(e) rounds */
__device__ __forceinline__ float exp_or0(float x) { return x == -INFINITY ? 0.0f : exp2f(x * 1.44269504f); }

/* Grid: x the row, y the chunk of its slot list, z the group of 16 heads. */
template <bool FP8>
__global__ __launch_bounds__(256) void mqa_sparse_kernel(MqaMeta m)
{
    __shared__ __align__(16) uint32_t sV[4][8 * kVP];       /* per wave: 8 key pairs x 256 dims */
    __shared__ float sm_m[4][16], sm_l[4][16];
    __shared__ float sm_x[2][4][16];                        /* the tiles' maxima, double-buffered */

    const int lane = (int)threadIdx.x & 63, wave = (int)threadIdx.x >> 6;
    const int r = (int)blockIdx.x, sp = (int)blockIdx.y, hg = (int)blockIdx.z;
    const int hr = lane & 15, g = lane >> 4;
    const int head = hg * 16 + hr;

    const int live = min(max(m.len[(long long)r * m.ln_s], 0), m.max_sel);
    const int c0 = sp * m.chunk;
    const int c1 = min(live, c0 + m.chunk);
    const int ntiles = c1 > c0 ? (c1 - c0 + 15) / 16 : 0;

    /* Q as the B operand: head hr, dims 64 g + 2 ks + {0, 1} at step ks. */
    uint32_t qf[32];
    if (head < m.heads) {
        const uint16_t* qp = m.q + (long long)r * m.q_r + (long long)head * m.q_h + 64 * g;
        if ((((uintptr_t)qp) & 15u) == 0u) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 w = ((const uint4*)qp)[i];
                qf[4 * i] = w.x; qf[4 * i + 1] = w.y; qf[4 * i + 2] = w.z; qf[4 * i + 3] = w.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) qf[i] = (uint32_t)qp[2 * i] | ((uint32_t)qp[2 * i + 1] << 16);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) qf[i] = 0u;
    }

    float m_run = -INFINITY, l_run = 0.0f;
    v4float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = v4float{ 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t* vw = sV[wave];

    /* The four waves take a tile each a step and share its maximum, so that P is rounded against
     * the block's running maximum (the row's own at up to 64 live keys, as libref). A wave past the
     * last tile runs the step on dead keys. */
    for (int t0 = 0, par = 0; t0 < ntiles; t0 += 4, par ^= 1) {
        const int t = t0 + wave;
        const int kbase = c0 + t * 16;
        /* this lane's key for K: kbase + hr */
        const int kk = kbase + hr;
        int slot = kk < c1 ? m.slots[(long long)r * m.sl_r + (long long)kk * m.sl_c] : -1;
        const bool valid = slot >= 0 && slot < m.max_slots;
        const uint8_t* rowp = m.kv + (long long)(valid ? slot / m.bs : 0) * m.kv_p +
                              (long long)(valid ? slot % m.bs : 0) * m.kv_t;
        uint32_t kf[32];
        if (valid) {
            if constexpr (!FP8) {
                const uint4* kp4 = (const uint4*)(rowp + 128 * g);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint4 w = kp4[i];
                    kf[4 * i] = w.x; kf[4 * i + 1] = w.y; kf[4 * i + 2] = w.z; kf[4 * i + 3] = w.w;
                }
            } else {
                const float s256 = *(const float*)(rowp + 2 * kD + 4 * (g >> 1)) * 256.0f;
                const uint4* kp4 = (const uint4*)(rowp + 64 * g);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 w = kp4[i];
                    e4m3x4_bf16(w.x, s256, &kf[8 * i]);
                    e4m3x4_bf16(w.y, s256, &kf[8 * i + 2]);
                    e4m3x4_bf16(w.z, s256, &kf[8 * i + 4]);
                    e4m3x4_bf16(w.w, s256, &kf[8 * i + 6]);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) kf[i] = 0u;
        }
        const uint32_t vmask = (uint32_t)__ballot(valid) & 0xffffu;

        /* V^T tile into LDS: lane -> key pair j = lane / 8 (keys 2j, 2j + 1), 32 dims at 32 c */
        {
            const int j = lane >> 3, c = lane & 7;
            uint32_t va[16], vb[16];
#pragma unroll
            for (int kx = 0; kx < 2; ++kx) {
                const int key = kbase + 2 * j + kx;
                const int s2 = key < c1 ? m.slots[(long long)r * m.sl_r + (long long)key * m.sl_c] : -1;
                uint32_t* vv = kx ? vb : va;
                if (s2 >= 0 && s2 < m.max_slots) {
                    const uint8_t* rp = m.kv + (long long)(s2 / m.bs) * m.kv_p +
                                        (long long)(s2 % m.bs) * m.kv_t;
                    if constexpr (!FP8) {
                        const uint4* p4 = (const uint4*)(rp + 2 * kD + 64 * c);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint4 w = p4[i];
                            vv[4 * i] = w.x; vv[4 * i + 1] = w.y; vv[4 * i + 2] = w.z; vv[4 * i + 3] = w.w;
                        }
                    } else {
                        const float s256 = *(const float*)(rp + 2 * kD + 4 * (2 + (c >> 2))) * 256.0f;
                        const uint4* p4 = (const uint4*)(rp + kD + 32 * c);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const uint4 w = p4[i];
                            e4m3x4_bf16(w.x, s256, &vv[8 * i]);
                            e4m3x4_bf16(w.y, s256, &vv[8 * i + 2]);
                            e4m3x4_bf16(w.z, s256, &vv[8 * i + 4]);
                            e4m3x4_bf16(w.w, s256, &vv[8 * i + 6]);
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) vv[i] = 0u;
                }
            }
            uint32_t* dst = vw + j * kVP + 32 * c;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                /* dims 32c + 2i and 32c + 2i + 1: (key 2j, key 2j + 1) pairs */
                const uint32_t lo = (va[i] & 0xffffu) | (vb[i] << 16);
                const uint32_t hi = (va[i] >> 16) | (vb[i] & 0xffff0000u);
                *(uint2*)(dst + 2 * i) = make_uint2(lo, hi);
            }
        }

        /* S^T = K Q^T: lane holds head hr, keys 4 g + e */
        v4float s = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int ks = 0; ks < 32; ++ks) s = mfma_bf16(as_v2s(kf[ks]), as_v2s(qf[ks]), s);

        float sv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            sv[e] = ((vmask >> (4 * g + e)) & 1u) ? s[e] * m.sscale : -INFINITY;
        float mx = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
        mx = fmaxf(mx, cdna_xor_lane<16>(mx));
        mx = fmaxf(mx, cdna_xor_lane<32>(mx));
        if (g == 0) sm_x[par][wave][hr] = mx;
        __syncthreads();
        mx = fmaxf(fmaxf(sm_x[par][0][hr], sm_x[par][1][hr]), fmaxf(sm_x[par][2][hr], sm_x[par][3][hr]));
        const float m_new = fmaxf(m_run, mx);
        if (m_new == -INFINITY) continue;          /* no live key yet (block-uniform) */
        const float alpha = exp_or0(m_run - m_new);
        float p[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) p[e] = exp_or0(sv[e] - m_new);
        float ps = (p[0] + p[1]) + (p[2] + p[3]);
        ps += cdna_xor_lane<16>(ps);
        ps += cdna_xor_lane<32>(ps);
        l_run = l_run * alpha + ps;
        m_run = m_new;
        const uint32_t pb0 = (uint32_t)f32_to_bf16_nb(p[0]) | ((uint32_t)f32_to_bf16_nb(p[1]) << 16);
        const uint32_t pb1 = (uint32_t)f32_to_bf16_nb(p[2]) | ((uint32_t)f32_to_bf16_nb(p[3]) << 16);

        /* O^T += V^T P^T: step ks covers keys 4 g + 2 ks + {0, 1} = pair 2 g + ks */
        const uint32_t* v0 = vw + (2 * g) * kVP + hr;
        const uint32_t* v1 = vw + (2 * g + 1) * kVP + hr;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            v4float acc = o[dt] * alpha;
            acc = mfma_bf16(as_v2s(v0[16 * dt]), as_v2s(pb0), acc);
            acc = mfma_bf16(as_v2s(v1[16 * dt]), as_v2s(pb1), acc);
            o[dt] = acc;
        }
        wave_lds_sync();
    }

    /* the four waves' (m, l, O) into one, in wave order */
    if (g == 0) { sm_m[wave][hr] = m_run; sm_l[wave][hr] = l_run; }
    __syncthreads();
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, sm_m[w][hr]);
    float L = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) L += sm_l[w][hr] * exp_or0(M == -INFINITY ? -INFINITY : sm_m[w][hr] - M);
    const float f = (M == -INFINITY) ? 0.0f : exp_or0(m_run - M);
    float* buf = (float*)&sV[0][0];                         /* [16 heads][256 dims] */
    for (int w = 0; w < 4; ++w) {
        if (wave == w) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float4* bp = (float4*)(buf + hr * kD + 16 * dt + 4 * g);
                const v4float val = o[dt] * f;
                if (w == 0) *bp = make_float4(val[0], val[1], val[2], val[3]);
                else {
                    float4 b = *bp;
                    b.x += val[0]; b.y += val[1]; b.z += val[2]; b.w += val[3];
                    *bp = b;
                }
            }
        }
        __syncthreads();
    }
    if (g == 0) { sm_m[0][hr] = M; sm_l[0][hr] = L; }   /* every wave has read sm_* above */
    __syncthreads();
    const int tid = (int)threadIdx.x;
    const int nh = min(16, m.heads - hg * 16);
    if (m.splits == 1) {
        for (int h = 0; h < nh; ++h) {
            const float l = sm_l[0][h];
            const float v = l > 0.0f ? buf[h * kD + tid] / l : 0.0f;
            m.out[(long long)r * m.o_r + (long long)(hg * 16 + h) * m.o_h + tid] = f32_to_bf16_nb(v);
        }
    } else {
        for (int h = 0; h < nh; ++h) {
            float* dst = m.part + (((long long)r * m.heads + hg * 16 + h) * m.splits + sp) * kPart;
            dst[tid] = buf[h * kD + tid];
            if (tid == 0) { dst[kD] = sm_m[0][h]; dst[kD + 1] = sm_l[0][h]; }
        }
    }
}

/* Grid: x the row, y the head; a thread a dim. The chunks in order. */
__global__ __launch_bounds__(256) void mqa_sparse_merge_kernel(MqaMeta m)
{
    __shared__ float sf[kMaxSplits], sl[kMaxSplits];
    const int r = (int)blockIdx.x, h = (int)blockIdx.y, d = (int)threadIdx.x;
    const float* pp = m.part + ((long long)r * m.heads + h) * m.splits * kPart;
    const int ns = m.splits;
    /* the first wave: the chunks' maxima and their weights f = e^(m - M) */
    if (d < 64) {
        const float ms = d < ns ? pp[(long long)d * kPart + kD] : -INFINITY;
        float M = ms;
        for (int o = 32; o >= 1; o >>= 1) M = fmaxf(M, __shfl_xor(M, o, 64));
        if (d < ns) {
            const float f = M == -INFINITY ? 0.0f : exp_or0(ms - M);
            sf[d] = f;
            sl[d] = pp[(long long)d * kPart + kD + 1] * f;
        }
    }
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
    for (int s = 0; s < ns; ++s) {
        L += sl[s];
        acc += pp[(long long)s * kPart + d] * sf[s];
    }
    m.out[(long long)r * m.o_r + (long long)h * m.o_h + d] = f32_to_bf16_nb(L > 0.0f ? acc / L : 0.0f);
}

bool parse_head_mat(const RadTensor* t, long long M, long long heads, long long dim,
                    long long* rs, long long* hs)
{
    if (!t || t->shape[0] < M) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = t->stride[0];
        *hs = t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

/* chunk length for a slot list of max_sel: at most kMaxSplits chunks of a multiple of 16 */
int split_chunk(long long max_sel)
{
    long long c = (max_sel + kMaxSplits - 1) / kMaxSplits;
    c = (c + 15) / 16 * 16;
    return (int)std::max<long long>(kMinChunk, c);
}

}  // namespace

/* ---------------------------------------------------------------------------- entry points */

extern "C" int cdna_rad_dsa_quant_pow2(const RadArgs* a, RadStream stream)
{
    const RadTensor* x  = cdna_opt(a, 0);
    const RadTensor* q  = cdna_opt(a, 1);
    const RadTensor* sc = cdna_opt(a, 2);
    if (!x || !q || !sc || !x->data || !q->data || !sc->data) return CDNA_NO(RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", 0);
    const double fl = cdna_getf_or(a, "floor", 0.0);
    if (n < 1 || n > 4096 || !std::isfinite(fl) || fl < 0.0) return CDNA_NO(RAD_E_SHAPE);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    Rows xr{}, qr{}, sr{};
    const long long xn = rows_of_n(x, n, &xr), qn = rows_of_n(q, n, &qr), sn = rows_of_n(sc, 1, &sr);
    if (xn < 1 || qn < xn || sn < xn) return CDNA_NO(RAD_E_SHAPE);
    const long long M = std::min<long long>(xn, cdna_geti_or(a, "M", xn));
    if (M < 1 || M > (long long)INT_MAX - 3) return CDNA_NO(RAD_E_SHAPE);
    const bool pair = n % 2 == 0 && ((uintptr_t)x->data & 3) == 0 && xr.rs % 2 == 0 &&
                      xr.piece % 2 == 0 && ((uintptr_t)q->data & 1) == 0 && qr.rs % 2 == 0 &&
                      qr.piece % 2 == 0;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)((M + 3) / 4));
    if (pair)
        CDNA_KLAUNCH(dsa_quant_kernel<true>, grid, dim3(256), s, (const uint16_t*)x->data,
                     (uint8_t*)q->data, (float*)sc->data, xr, qr, sr, (int)M, (int)n, (float)fl);
    else
        CDNA_KLAUNCH(dsa_quant_kernel<false>, grid, dim3(256), s, (const uint16_t*)x->data,
                     (uint8_t*)q->data, (float*)sc->data, xr, qr, sr, (int)M, (int)n, (float)fl);
    return st_of(hipGetLastError());
}

extern "C" int cdna_rad_kv_store_fp8ds(const RadArgs* a, RadStream stream)
{
    const RadTensor* k  = cdna_opt(a, 0);
    const RadTensor* v  = cdna_opt(a, 1);
    const RadTensor* sm = cdna_opt(a, 2);
    const RadTensor* kv = cdna_opt(a, 3);
    if (!k || !v || !sm || !kv) return CDNA_NO(RAD_E_INVAL);
    const long long D = cdna_geti_or(a, "head_dim", 0), bs = cdna_geti_or(a, "block_size", 0);
    if (D < kGroup || D % kGroup || D > 32 * kGroup || bs < 1) return CDNA_NO(RAD_E_SHAPE);
    if ((k->dtype != RAD_BF16 && k->dtype != RAD_F16 && k->dtype != RAD_F32) || v->dtype != k->dtype)
        return CDNA_NO(RAD_E_DTYPE);
    if (kv->dtype != RAD_U8 || (sm->dtype != RAD_I32 && sm->dtype != RAD_I64))
        return CDNA_NO(RAD_E_DTYPE);
    const long long groups = 2 * D / kGroup, row = 2 * D + 4 * groups;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2])
        return CDNA_NO(RAD_E_SHAPE);
    if (sm->rank < 1) return CDNA_NO(RAD_E_SHAPE);
    /* the slot map read as a vector: rank 1, or a contiguous trailing axis (libref's offlin) */
    long long M_t = 1;
    for (uint32_t i = 0; i < sm->rank; ++i) M_t *= sm->shape[i];
    if (sm->rank != 1 && sm->stride[sm->rank - 1] != 1) return CDNA_NO(RAD_E_SHAPE);
    for (int i = (int)sm->rank - 2; i >= 0; --i)
        if (sm->stride[i] != sm->stride[i + 1] * sm->shape[i + 1]) return CDNA_NO(RAD_E_SHAPE);
    const long long M = std::min<long long>(M_t, cdna_geti_or(a, "M", M_t));
    if (M < 1 || M > INT_MAX) return CDNA_NO(RAD_E_SHAPE);
    Rows kr{}, vr{};
    if (rows_of_n(k, D, &kr) < M || rows_of_n(v, D, &vr) < M) return CDNA_NO(RAD_E_SHAPE);
    const long long sm_s = sm->stride[sm->rank - 1];
    const long long slots = kv->shape[0] * bs;
    const int sm64 = sm->dtype == RAD_I64;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
#define KV_FP8DS(T)                                                                               \
    CDNA_KLAUNCH(kv_store_fp8ds_kernel<T>, dim3((unsigned)M), dim3(256), s, (const T*)k->data,   \
                 (const T*)v->data, (const void*)sm->data, sm64, (uint8_t*)kv->data, kr, vr, sm_s, \
                 (int)D, (int)bs, slots, (long long)kv->stride[0], (long long)kv->stride[2])
    if (k->dtype == RAD_BF16) KV_FP8DS(uint16_t);
    else if (k->dtype == RAD_F16) KV_FP8DS(_Float16);
    else KV_FP8DS(float);
#undef KV_FP8DS
    return st_of(hipGetLastError());
}

extern "C" int cdna_rad_dsa_index_store(const RadArgs* a, RadStream stream)
{
    const RadTensor* k     = cdna_opt(a, 0);
    const RadTensor* ks    = cdna_opt(a, 1);
    const RadTensor* sm    = cdna_opt(a, 2);
    const RadTensor* cache = cdna_opt(a, 3);
    if (k && k->dtype == RAD_BF16) {
        const RadTensor *nw = cdna_opt(a, 4), *nb = cdna_opt(a, 5), *gin = cdna_opt(a, 6),
                        *gout = cdna_opt(a, 7);
        if (ks || !nw || !sm || !cache || !gin != !gout) return CDNA_NO(RAD_E_INVAL);
        if (nw->dtype != RAD_F32 || (nb && nb->dtype != RAD_F32) || sm->dtype != RAD_I32 ||
            cache->dtype != RAD_U8 || (gin && (gin->dtype != RAD_BF16 || gout->dtype != RAD_F32)))
            return CDNA_NO(RAD_E_DTYPE);
        const long long M_t = sm->rank >= 1 ? sm->shape[0] : 0;
        const long long M = std::min(M_t, (long long)cdna_geti_or(a, "M", M_t));
        const long long n = cdna_geti_or(a, "n", 0), bs = cdna_geti_or(a, "block_size", 0);
        const float eps = (float)cdna_getf_or(a, "eps", 1e-6);
        if (M < 1 || M > INT_MAX - 3 || n != 128 || bs < 1 || !(eps >= 0.0f)) return CDNA_NO(RAD_E_SHAPE);
        if (k->rank != 2 || k->shape[0] < M || k->shape[1] < n || k->stride[1] != 1 ||
            (k->stride[0] & 1) || ((uintptr_t)k->data & 3) || sm->rank != 1 || sm->shape[0] < M ||
            nw->rank != 1 || nw->shape[0] < n || nw->stride[0] != 1 ||
            (nb && (nb->rank != 1 || nb->shape[0] < n || nb->stride[0] != 1)))
            return CDNA_NO(RAD_E_SHAPE);
        if (cache->rank != 4 || cache->shape[1] != 1 || cache->shape[2] != bs || cache->shape[3] < 132 ||
            cache->stride[3] != 1 || (cache->stride[2] % 4) != 0 || (cache->stride[0] % 4) != 0 ||
            ((uintptr_t)cache->data & 3) != 0)
            return CDNA_NO(RAD_E_SHAPE);
        long long gcols = 0;
        if (gin) {
            if (gin->rank != 2 || gout->rank != 2 || gin->shape[0] < M || gout->shape[0] < M ||
                gout->shape[1] != gin->shape[1] || gin->stride[1] != 1 || gout->stride[1] != 1)
                return CDNA_NO(RAD_E_SHAPE);
            gcols = gin->shape[1];
        }
        CDNA_KLAUNCH(dsa_index_store_ln_kernel, dim3((unsigned)((M + 3) / 4)), dim3(256),
                     (hipStream_t)(uintptr_t)stream, (const uint16_t*)k->data, (const float*)nw->data,
                     nb ? (const float*)nb->data : nullptr, (const int32_t*)sm->data,
                     (uint8_t*)cache->data, gin ? (const uint16_t*)gin->data : nullptr,
                     gout ? (float*)gout->data : nullptr, (int)M, (int)bs, (long long)cache->shape[0],
                     (long long)k->stride[0], (long long)sm->stride[0], (long long)cache->stride[0],
                     (long long)cache->stride[2], (int)gcols, gin ? (long long)gin->stride[0] : 0LL,
                     gout ? (long long)gout->stride[0] : 0LL, eps);
        return st_of(hipGetLastError());
    }
    if (!k || !ks || !sm || !cache) return CDNA_NO(RAD_E_INVAL);
    if (k->dtype != RAD_F8E4M3 || ks->dtype != RAD_F32 || sm->dtype != RAD_I32 ||
        cache->dtype != RAD_U8)
        return CDNA_NO(RAD_E_DTYPE);
    const long long M_t = sm->rank >= 1 ? sm->shape[0] : 0;
    const long long M_p = cdna_geti_or(a, "M", M_t);
    const long long M   = std::min(M_t, M_p);
    const long long n   = cdna_geti_or(a, "n", 0);
    const long long bs  = cdna_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > INT_MAX - 3 || n != 128 || bs < 1)
        return CDNA_NO(RAD_E_SHAPE);
    if (k->rank != 2 || k->shape[0] < M || k->shape[1] != n || k->stride[1] != 1 || k->stride[0] < n)
        return CDNA_NO(RAD_E_SHAPE);
    if (ks->rank == 1) {
        if (ks->shape[0] < M || ks->stride[0] < 1) return CDNA_NO(RAD_E_SHAPE);
    } else if (ks->rank == 2) {
        if (ks->shape[0] < M || ks->shape[1] != 1 || ks->stride[0] < 1) return CDNA_NO(RAD_E_SHAPE);
    } else {
        return CDNA_NO(RAD_E_SHAPE);
    }
    if (sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1) return CDNA_NO(RAD_E_SHAPE);
    if (cache->rank != 4 || cache->shape[0] < 1 || cache->shape[1] != 1 || cache->shape[2] != bs ||
        cache->shape[3] < 132 || (cache->shape[3] % 4) != 0 || cache->stride[3] != 1 ||
        cache->stride[2] < cache->shape[3] || (cache->stride[2] % 4) != 0 ||
        cache->stride[0] < bs * cache->stride[2] || (cache->stride[0] % 4) != 0 ||
        ((uintptr_t)cache->data & 3) != 0)
        return CDNA_NO(RAD_E_SHAPE);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    CDNA_KLAUNCH(dsa_index_store_kernel, dim3((unsigned)((M + 3) / 4)), dim3(256), s,
                 (const uint8_t*)k->data, (const float*)ks->data, (const int32_t*)sm->data,
                 (uint8_t*)cache->data, (int)M, (int)bs, (long long)cache->shape[0],
                 (long long)k->stride[0], (long long)ks->stride[0], (long long)sm->stride[0],
                 (long long)cache->stride[0], (long long)cache->stride[2]);
    return st_of(hipGetLastError());
}

extern "C" int64_t cdna_rad_mqa_attn_sparse_scratch(const RadArgs* a)
{
    const long long rows = cdna_geti_or(a, "M", 0), heads = cdna_geti_or(a, "heads", 0);
    if (rows < 1 || heads < 1) return 0;
    const long long parts =
        std::max<long long>(std::min<long long>(rows, kSplitRows) * kMaxSplits,
                            std::min<long long>(rows, kSplitRowsWide) * (kMaxSplits / kWideFactor));
    return (int64_t)parts * heads * kPart * 4;
}

extern "C" int cdna_rad_mqa_attn_sparse(const RadArgs* a, RadStream stream)
{
    if (!a || !a->t || a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* q     = cdna_opt(a, 0);
    const RadTensor* kv    = cdna_opt(a, 1);
    const RadTensor* slots = cdna_opt(a, 2);
    const RadTensor* len   = cdna_opt(a, 3);
    const RadTensor* out   = cdna_opt(a, 4);
    if (!q || !kv || !slots || !len || !out) return CDNA_NO(RAD_E_INVAL);
    const long long M_t   = q->rank >= 2 ? q->shape[0] : 0;
    const long long M     = std::min<long long>(M_t, cdna_geti_or(a, "M", M_t));
    const long long heads = cdna_geti_or(a, "heads", 0);
    const long long D     = cdna_geti_or(a, "head_dim", 0);
    const long long bs    = cdna_geti_or(a, "block_size", 0);
    const double scale    = cdna_getf_or(a, "scale", 0.0);
    const char* kvd       = cdna_gets(a, "kv_dtype");
    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (slots->dtype != RAD_I32 || len->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);
    bool fp8 = false;
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_ds")) {
            if (kv->dtype != RAD_U8) return CDNA_NO(RAD_E_DTYPE);
            fp8 = true;
        } else if (!std::strcmp(kvd, "bf16")) {
            if (kv->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
        } else {
            return CDNA_NO(RAD_E_DTYPE);
        }
    } else if (kv->dtype != RAD_BF16) {
        return CDNA_NO(RAD_E_DTYPE);
    }
    if (M < 1 || M > 65535 || heads < 1 || heads > 64 || D != kD || bs < 1) return CDNA_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0) return CDNA_NO(RAD_E_INVAL);
    long long q_r = 0, q_h = 0, o_r = 0, o_h = 0;
    if (!parse_head_mat(q, M, heads, D, &q_r, &q_h)) return CDNA_NO(RAD_E_SHAPE);
    if (!parse_head_mat(out, M, heads, D, &o_r, &o_h)) return CDNA_NO(RAD_E_SHAPE);
    const long long esz = fp8 ? 1 : 2;
    const long long row = fp8 ? 2 * D + 4 * (2 * D / kGroup) : 2 * D;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2])
        return CDNA_NO(RAD_E_SHAPE);
    /* the rows are read with 16-byte loads */
    if (((uintptr_t)kv->data & 15) != 0 || (kv->stride[2] * esz) % 16 != 0 ||
        (kv->stride[0] * esz) % 16 != 0)
        return CDNA_NO(RAD_E_STRIDE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return CDNA_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return CDNA_NO(RAD_E_SHAPE);
    if (kv->shape[0] * bs > INT_MAX || slots->shape[1] > INT_MAX / 2) return CDNA_NO(RAD_E_SHAPE);

    MqaMeta m{};
    m.q = (const uint16_t*)q->data;
    m.kv = (const uint8_t*)kv->data;
    m.slots = (const int32_t*)slots->data;
    m.len = (const int32_t*)len->data;
    m.out = (uint16_t*)out->data;
    m.part = nullptr;
    m.q_r = q_r; m.q_h = q_h; m.o_r = o_r; m.o_h = o_h;
    m.kv_p = kv->stride[0] * esz; m.kv_t = kv->stride[2] * esz;
    m.sl_r = slots->stride[0]; m.sl_c = slots->stride[1]; m.ln_s = len->stride[0];
    m.rows = (int)M; m.heads = (int)heads; m.bs = (int)bs; m.max_sel = (int)slots->shape[1];
    m.max_slots = (int)(kv->shape[0] * bs);
    m.sscale = (float)scale;
    m.splits = 1;
    m.chunk = m.max_sel;
    if (M <= kSplitRowsWide) {
        const int chunk = split_chunk(m.max_sel) * (M > kSplitRows ? kWideFactor : 1);
        const int splits = (m.max_sel + chunk - 1) / chunk;
        const int64_t need = (int64_t)M * heads * splits * kPart * 4;
        if (splits > 1 && a->scratch && a->scratch_bytes >= need) {
            m.splits = splits;
            m.chunk = chunk;
            m.part = (float*)a->scratch;
        }
    }
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M, (unsigned)m.splits, (unsigned)((heads + 15) / 16));
    if (fp8) CDNA_KLAUNCH(mqa_sparse_kernel<true>, grid, dim3(256), s, m);
    else CDNA_KLAUNCH(mqa_sparse_kernel<false>, grid, dim3(256), s, m);
    if (m.splits > 1)
        CDNA_KLAUNCH(mqa_sparse_merge_kernel, dim3((unsigned)M, (unsigned)heads), dim3(kD), s, m);
    /* Optional o_q / o_scale (2.11): had_quant_act_i8g of the rounded output, its 128-wide rotated
     * int8 codes and a scale per qgroup columns, as the separate quantiser would write them. */
    const RadTensor* oq = a->n_t > 5 ? cdna_opt(a, 5) : nullptr;
    const RadTensor* os = a->n_t > 6 ? cdna_opt(a, 6) : nullptr;
    if (oq || os) {
        if (!oq || !os || os->rank < 2) return CDNA_NO(RAD_E_INVAL);
        if (hipGetLastError() != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
        const long long width = heads * D, sc = os->shape[os->rank - 1];
        if (sc < 1 || width % sc) return CDNA_NO(RAD_E_SHAPE);
        auto rows2 = [&](const RadTensor* t, long long cols) {
            RadTensor v{};
            v.data = t->data; v.dtype = t->dtype; v.rank = 2;
            v.shape[0] = M; v.shape[1] = cols; v.stride[0] = t->stride[0]; v.stride[1] = 1;
            return v;
        };
        if (o_h != D) return CDNA_NO(RAD_E_STRIDE);   /* the quantiser reads dense rows */
        RadTensor ops[3] = { rows2(out, width), rows2(oq, width), rows2(os, sc) };
        ops[0].stride[0] = o_r;
        RadParam ps[2]{};
        ps[0].key = "n"; ps[0].kind = RAD_P_INT; ps[0].ival = width;
        ps[1].key = "group"; ps[1].kind = RAD_P_INT; ps[1].ival = width / sc;
        RadArgs qa{};
        qa.t = ops; qa.n_t = 3; qa.p = ps; qa.n_p = 2;
        return cdna_rad_had_quant_act_i8g(&qa, stream);
    }
    return st_of(hipGetLastError());
}
