/* Derived from libr4d/r4d_model_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// The small bf16 ops the engine issues between the GEMMs: embedding gathers, norms, elementwise
// ops, rope, KV stores. Every op in a step needs a device launch, because the engine's buffers
// live in VRAM and `rad_issue` refuses an op with no launch for its operands' domain.
//
// The arithmetic is libref's (the oracle, spec §17); each kernel names the ref function it must
// equal, rounding in the same places:
//
//   * every reduction accumulates in f32 and only the store narrows to bf16;
//   * `f32_to_bf16` is round-to-nearest-even (r2d_common.h), as in ref;
//   * a negative index (token id, gather row, KV slot) is padding and writes a zero row or skips
//     the store. It is not clamped to zero, which would duplicate token 0 across padding.
//
// One divergence from ref: ref checks index arrays on the host and refuses out-of-range values. A
// kernel cannot without a copy and sync on the step path, so the bound is an argument and an
// out-of-range index is treated like a negative one (zero row or no store) instead of faulting.
//
// `expf`, `powf` and `sincosf` are the accurate forms, not the `__` approximations: rope positions
// reach 262144, beyond __sincosf's argument reduction, and libref uses libm. None is on a hot path.
//
// No fusion: fused forms such as `rmsnorm_add` are separate entry points the architecture plugin
// selects (spec §2.3).
//
// Entry points return a negative code rather than throwing, as in r2d_gemm_fp8a8.hip.

#include "r2d.h"
#include "r2d_args.h"
#include "r2d_emit.h"
#include "r2d_common.h"
#include "r2d_q8.h"
#include "rad_yarn.h"
#include "r2d_softmax2.h"
#include "r2d_fp8_wmma.h"
#include "r2d_chain.h"
#include "r2d_kv_i4r.h"
#include "rad_kv_i4r.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>


namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;

// Sum across the block, broadcast to every thread: one LDS round trip after the wave reduction.
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r2d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

// ---------------------------------------------------------------------------- embed_lookup
// ref_embed_lookup. One block per token; a negative id, or one at or above n_vocab, writes a zero
// row.
//
// `vocab_off` is the first global row of this rank's table, making the embedding vocab-parallel:
// ids stay global, a rank subtracts the offset, and another rank's token takes the zero-row path.
// Summing the ranks reconstructs x. `mult` scales every entry with one rounding (Gemma's
// sqrt(hidden)); 1 is a plain copy.
//
// The body; embed_lookup_kernel and its chained form wrap it (its blocks return early).
__device__ __forceinline__ void embed_lookup_body(
    const int32_t* __restrict__ tok, const uint16_t* __restrict__ wte, uint16_t* __restrict__ x,
    uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, float mult) {
    const uint32_t m = blockIdx.x;
    const int32_t id = tok[m] - vocab_off;
    uint16_t* __restrict__ dst = x + (size_t)m * x_ld;
    if (id < 0 || id >= n_vocab) {
        for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads) dst[i] = 0;
        return;
    }
    const uint16_t* __restrict__ src = wte + (size_t)id * n_embd;
    if (mult == 1.0f) {
        for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads) dst[i] = src[i];
        return;
    }
    for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads) dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * mult);
}

#define R2D_EL_PARAMS const int32_t* __restrict__ tok, const uint16_t* __restrict__ wte,         \
    uint16_t* __restrict__ x, uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, \
    float mult
__global__ __launch_bounds__(kThreads) void embed_lookup_kernel(R2D_EL_PARAMS) {
    embed_lookup_body(tok, wte, x, n_embd, n_vocab, vocab_off, x_ld, mult);
}
__global__ __launch_bounds__(kThreads) void r2d_r4dchain_embed_lookup(R2D_EL_PARAMS) {
    r2d_chain_wait();
    embed_lookup_body(tok, wte, x, n_embd, n_vocab, vocab_off, x_ld, mult);
    r2d_chain_done();
}
#undef R2D_EL_PARAMS

// ---------------------------------------------------------------------------- embed_lookup_q
// ref_embed_lookup_q. x[m] = bf16(wte[id] * scale), from a table of E4M3 codes with one scale (Q)
// or plain bf16; an absent scale is one. This is the n-gram table's gather
// (arch/common/rad_block_ple.h) when --ngram-placement lets a card read the table, in VRAM or in
// pinned host memory over the link.
//
// One thread per quad of entries: an n-gram row is only 160 entries, so a block per row would
// leave most threads idle. Consecutive threads take consecutive quads. V = 1 walks one entry at a
// time, for widths or pitches the quad's 4- and 8-byte accesses would misalign.
//
// Bit-identical to libavx's lookup table: a code decodes to f32 exactly (v_cvt_pk_f32_fp8 or the
// software form in r2d_fp8_wmma.h), the scale product rounds once in f32, and f32_to_bf16 rounds
// to nearest even. An id outside [0, n_vocab) after the offset writes a zero row.
template <uint32_t V, bool Q>
__global__ __launch_bounds__(kThreads) void embed_lookup_q_kernel(
    const int32_t* __restrict__ tok, const void* __restrict__ wte, const void* __restrict__ sc,
    uint32_t sc_f32, uint32_t sc_row, uint16_t* __restrict__ x, uint32_t M, uint32_t n_embd,
    int32_t n_vocab, int32_t vocab_off, uint32_t x_ld) {
    const uint32_t per_row = n_embd / V;
    const uint64_t g = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
    if (g >= (uint64_t)M * per_row) return;
    const uint32_t m = (uint32_t)(g / per_row), j = (uint32_t)(g % per_row) * V;
    const int32_t id = tok[m] - vocab_off;
    uint16_t* __restrict__ dst = x + (size_t)m * x_ld + j;
    if (id < 0 || id >= n_vocab) {
        if constexpr (V == 4) *(uint2*)dst = make_uint2(0u, 0u);
        else                  dst[0] = 0;
        return;
    }
    const uint32_t si = sc_row ? (uint32_t)id : 0u;
    const float s = !sc ? 1.0f : sc_f32 ? ((const float*)sc)[si] : bf16_to_f32(((const uint16_t*)sc)[si]);
    const size_t at = (size_t)id * n_embd + j;
    float v[V];
    if constexpr (Q && V == 4) {
        const uint32_t q = *(const uint32_t*)((const uint8_t*)wte + at);
        const v2f lo = r2d_fp8::e4m3_pk<false>(q), hi = r2d_fp8::e4m3_pk<true>(q);
        v[0] = lo.x; v[1] = lo.y; v[2] = hi.x; v[3] = hi.y;
    } else if constexpr (Q) {
        v[0] = r2d_fp8::e4m3(((const uint8_t*)wte)[at]);
    } else if constexpr (V == 4) {
        const uint2 b = *(const uint2*)((const uint16_t*)wte + at);
        v[0] = bf16_to_f32((uint16_t)b.x); v[1] = bf16_to_f32((uint16_t)(b.x >> 16));
        v[2] = bf16_to_f32((uint16_t)b.y); v[3] = bf16_to_f32((uint16_t)(b.y >> 16));
    } else {
        v[0] = bf16_to_f32(((const uint16_t*)wte)[at]);
    }
    if constexpr (V == 4) {
        *(uint2*)dst = make_uint2(
            (uint32_t)f32_to_bf16(v[0] * s) | ((uint32_t)f32_to_bf16(v[1] * s) << 16),
            (uint32_t)f32_to_bf16(v[2] * s) | ((uint32_t)f32_to_bf16(v[3] * s) << 16));
    } else {
        dst[0] = f32_to_bf16(v[0] * s);
    }
}

// ---------------------------------------------------------------------------- gather_rows
// ref_gather_rows. Like the embedding gather, with the same negative-index rule, but the source
// row pitch is the caller's: it gathers from padded activation buffers (one logits row per
// sequence out of a prefill chunk).
//
// The body; gather_rows_kernel and its chained form wrap it (its blocks return early).
__device__ __forceinline__ void gather_rows_body(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ idx, uint16_t* __restrict__ y,
    uint32_t n, int32_t src_rows, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    uint16_t* __restrict__ dst = y + (size_t)m * y_ld;
    if (r < 0 || r >= src_rows) {
        for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = 0;
        return;
    }
    const uint16_t* __restrict__ src = x + (size_t)r * x_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = src[i];
}
#define R2D_GR_PARAMS const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,           \
    uint16_t* __restrict__ y, uint32_t n, int32_t src_rows, uint32_t x_ld, uint32_t y_ld
__global__ __launch_bounds__(kThreads) void gather_rows_kernel(R2D_GR_PARAMS) {
    gather_rows_body(x, idx, y, n, src_rows, x_ld, y_ld);
}
__global__ __launch_bounds__(kThreads) void r2d_r4dchain_gather_rows(R2D_GR_PARAMS) {
    r2d_chain_wait();
    gather_rows_body(x, idx, y, n, src_rows, x_ld, y_ld);
    r2d_chain_done();
}
#undef R2D_GR_PARAMS

// ---------------------------------------------------------------- byte row gather / scatter
//
// ref_gather_rows and ref_scatter_rows at dtype u8. Separate from the bf16 pair because these move
// opaque bytes: the KV pool's tier traffic, where a row is one layer's fragment of one block.
// libref's bf16 path loads through float, which need not preserve a NaN payload; at u8 every value
// is exact in float, so oracle and kernel agree on any payload.
//
// One uchar4 per thread step. The registry constrains `n` to a multiple of 16, so there is no
// ragged path.
__global__ __launch_bounds__(kThreads) void gather_rows_u8_kernel(
    const uchar4* __restrict__ x, const int32_t* __restrict__ idx, uchar4* __restrict__ y,
    uint32_t n4, int32_t src_rows, uint32_t x_ld4, uint32_t y_ld4) {
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    uchar4* __restrict__ dst = y + (size_t)m * y_ld4;
    if (r < 0 || r >= src_rows) {
        const uchar4 z = make_uchar4(0, 0, 0, 0);
        for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = z;
        return;
    }
    const uchar4* __restrict__ src = x + (size_t)r * x_ld4;
    for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = src[i];
}

// The mirror. A negative index writes nothing: the destination is a live pool, so the gather's
// zero-fill would be data loss here.
__global__ __launch_bounds__(kThreads) void scatter_rows_u8_kernel(
    const uchar4* __restrict__ v, const int32_t* __restrict__ idx, uchar4* __restrict__ x,
    uint32_t n4, int32_t dst_rows, uint32_t v_ld4, uint32_t x_ld4) {
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    if (r < 0 || r >= dst_rows) return;
    const uchar4* __restrict__ src = v + (size_t)m * v_ld4;
    uchar4* __restrict__ dst = x + (size_t)r * x_ld4;
    for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = src[i];
}

// ---------------------------------------------------------------------------- rmsnorm
// ref_rmsnorm: y = x * rsqrt(mean(x^2) + eps) * (w + wadd).
//
// `wadd` is added to the gain in f32 after the load: it is GemmaRMSNorm's `1 +` (Qwen3.5,
// Qwen3-Next and Gemma store a zero-centred gamma), and forming `1 + w` in bf16 loses 0.3% per
// channel. r2d_rmsnorm_had_quant_i8 takes the same argument.
//
// The gain is f32 or bf16 (WF32), read off the operand by the shim. Architecture plugins declare
// norm gains RAD_F32, since they are small and a rounded gain shows in the norm.
//
// Two passes over the row: n is 256 (a QK-norm head) or 5120 (the hidden state), so the row is in
// L1 for the second pass, and one-pass Welford would only change the rounding.
//
// `TX` is the row's element: bf16, or f32 for a residual stream kept in f32 (a video decoder's),
// read as it is; the output is bf16 either way.
__device__ __forceinline__ float act_f32(uint16_t v) { return bf16_to_f32(v); }
__device__ __forceinline__ float act_f32(float v) { return v; }

// The body; rmsnorm_kernel and its chained form wrap it below (the cliff rows return early).
template <bool WF32, uint32_t THR, typename TX = uint16_t>
__device__ __forceinline__ void rmsnorm_body(
    const TX* __restrict__ x, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;   // a row the launch added past the full-card cliff (r2d_cliff_rows)
    const TX* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += THR) { const float v = act_f32(xr[i]); ss += v * v; }
    ss = block_sum<THR / kWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(act_f32(xr[i]) * s * (g + wadd) * mult);
    }
}

#define R2D_RN_PARAMS const TX* __restrict__ x, const void* __restrict__ w,                       \
    uint16_t* __restrict__ y, uint32_t n, float eps, float wadd, float mult, uint32_t x_ld,      \
    uint32_t y_ld, uint32_t M
template <bool WF32, uint32_t THR, typename TX = uint16_t>
__global__ __launch_bounds__(THR) void rmsnorm_kernel(R2D_RN_PARAMS) {
    rmsnorm_body<WF32, THR, TX>(x, w, y, n, eps, wadd, mult, x_ld, y_ld, M);
}
template <bool WF32, uint32_t THR, typename TX = uint16_t>
__global__ __launch_bounds__(THR) void r2d_r4dchain_rmsnorm(R2D_RN_PARAMS) {
    r2d_chain_wait();
    rmsnorm_body<WF32, THR, TX>(x, w, y, n, eps, wadd, mult, x_ld, y_ld, M);
    r2d_chain_done();
}
#undef R2D_RN_PARAMS

// ---------------------------------------------------------------------------- add_rmsnorm
// x = x + a, rounded as `add` rounds it, then y = rmsnorm(x) over the x just written, computed as
// rmsnorm_kernel computes it: the same width (r2d_act_threads), the same columns a thread, the same
// block_sum. A thread re-reads only the x it wrote itself, so no barrier separates the passes.
// Byte-identical to `add` followed by `rmsnorm`, on x and on y.
template <bool WF32, uint32_t THR>
__device__ __forceinline__ void add_rmsnorm_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ a, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint32_t n, float eps, float wadd, float mult, uint32_t x_ld,
    uint32_t a_ld, uint32_t y_ld, uint32_t M) {
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;   // a row the launch added past the full-card cliff (r2d_cliff_rows)
    uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    const uint16_t* __restrict__ ar = a + (size_t)m * a_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const uint16_t h = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(ar[i]));
        xr[i] = h;
        const float v = bf16_to_f32(h);
        ss += v * v;
    }
    ss = block_sum<THR / kWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * s * (g + wadd) * mult);
    }
}

#define R2D_ARN_PARAMS uint16_t* __restrict__ x, const uint16_t* __restrict__ a,                  \
    const void* __restrict__ w, uint16_t* __restrict__ y, uint32_t n, float eps, float wadd,     \
    float mult, uint32_t x_ld, uint32_t a_ld, uint32_t y_ld, uint32_t M
template <bool WF32, uint32_t THR>
__global__ __launch_bounds__(THR) void add_rmsnorm_kernel(R2D_ARN_PARAMS) {
    add_rmsnorm_body<WF32, THR>(x, a, w, y, n, eps, wadd, mult, x_ld, a_ld, y_ld, M);
}
template <bool WF32, uint32_t THR>
__global__ __launch_bounds__(THR) void r2d_r4dchain_add_rmsnorm(R2D_ARN_PARAMS) {
    r2d_chain_wait();
    add_rmsnorm_body<WF32, THR>(x, a, w, y, n, eps, wadd, mult, x_ld, a_ld, y_ld, M);
    r2d_chain_done();
}
#undef R2D_ARN_PARAMS

// ---------------------------------------------------------------------------- rmsnorm_p
// ref_rmsnorm_p: y = x * rsqrt(mean(x^2) + eps), rmsnorm with no gain. Gemma's attention applies
// it to V (llama.cpp's ggml_rms_norm(V, eps)), which has no checkpoint gain. Accumulates exactly as
// rmsnorm does, so the two agree bit for bit where rmsnorm's gain is one.
__global__ __launch_bounds__(kThreads) void rmsnorm_p_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float eps, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    __shared__ float lds[kThreads / kWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;   // a row the launch added past the full-card cliff (r2d_cliff_rows)
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) { const float v = bf16_to_f32(xr[i]); ss += v * v; }
    ss = block_sum<kThreads / kWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * s);
}

// ---------------------------------------------------------------------------- add / mul
// ref_add / ref_mul with one broadcast rule: an operand of exactly n elements against an output of
// rows*n broadcasts along rows; nothing else broadcasts, so shape bugs are not hidden.
// `b_step` 0 reads one element per row; with b_ld 0 too, a scalar for the whole op. `div` (add
// only) divides the sum after its rounding and rounds again, the last step of a mean summed
// pairwise; 1 is the plain sum.
__device__ __forceinline__ void binary_kernel_body(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, uint32_t b_step,
    float div) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ ar = a + (size_t)m * a_ld;
    const uint16_t* __restrict__ br = b + (size_t)m * b_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float u = bf16_to_f32(ar[i]), v = bf16_to_f32(br[i * b_step]);
        float r = mul ? u * v : u + v;
        if (div != 1.0f) r = bf16_to_f32(f32_to_bf16(r)) / div;
        yr[i] = f32_to_bf16(r);
    }
}

/* binary_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = R2dUnchained>
__global__ __launch_bounds__(kThreads)
void binary_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, uint32_t b_step,
    float div) {
    if (CH::on) r2d_chain_wait();
    binary_kernel_body(a, b, y, n, a_ld, b_ld, y_ld, mul, b_step, div);
    if (CH::on) r2d_chain_done();
}

// The f32 form (a video decoder's residual stream, a vocoder's branch mean), with the same
// broadcast rule and `div`. Flat over the M x n extent: a vocoder's last stages are a few channels
// over a million rows, which a workgroup a row would leave mostly idle. `y` may be `a` (an
// in-place residual): each element is read before it is written, by the same thread. `b` may be
// bf16 (a bf16 projection added into an f32 stream), widened exactly on load as libref reads it.
template <typename TB = float>
__global__ __launch_bounds__(kThreads) void binary_f32_kernel(
    const float* __restrict__ a, const TB* __restrict__ b, float* y, uint32_t n,
    uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, uint32_t b_step, float div,
    uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        const float u = a[m * a_ld + i], v = act_f32(b[m * b_ld + (size_t)i * b_step]);
        float r = mul ? u * v : u + v;
        if (div != 1.0f) r = r / div;
        y[m * y_ld + i] = r;
    }
}

// ref_mul_weight over an f32 weight (a layer scale kept f32): y = x * w, one row of n elements
// broadcast down the rows, or with `w_step` 0 one element for the whole op.
__global__ __launch_bounds__(kThreads) void mul_wf32_kernel(
    const uint16_t* __restrict__ x, const float* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, uint32_t x_ld, uint32_t y_ld, uint32_t w_step) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * w[i * w_step]);
}

// ref_mul_weight into an f32 output (a layer scale on a branch about to join an f32 residual):
// x bf16 or f32, the weight bf16 or f32, the product rounded once to f32. Flat, as the f32 binary.
template <typename TX, typename TW>
__global__ __launch_bounds__(kThreads) void mul_weight_f32_kernel(
    const TX* __restrict__ x, const TW* __restrict__ w, float* __restrict__ y, uint32_t n,
    uint32_t x_ld, uint32_t y_ld, uint32_t w_step, uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        y[m * y_ld + i] = act_f32(x[m * x_ld + i]) * act_f32(w[(size_t)i * w_step]);
    }
}

// ---------------------------------------------------------------------------- sigmoid
// ref_sigmoid, its own op so the selector can name a gated attention's sigmoid(gate).
//
// Row-wise with a pitch because the operand is a column slice: the gate is the second half of each
// head of an interleaved [tokens, heads, 2*head_dim] projection, `n` wide inside a stride of 2n.
__device__ __forceinline__ void sigmoid_kernel_body(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(1.0f / (1.0f + expf(-bf16_to_f32(xr[i]))));
}

/* sigmoid_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = R2dUnchained>
__global__ __launch_bounds__(kThreads)
void sigmoid_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    if (CH::on) r2d_chain_wait();
    sigmoid_kernel_body(x, y, n, x_ld, y_ld);
    if (CH::on) r2d_chain_done();
}

// ---------------------------------------------------------------------------- logit_softcap
// ref_logit_softcap: y = cap * tanh(x / cap), the final-logit softcap. Row-wise with a pitch like
// sigmoid; on a contiguous buffer x_ld == n.
//
// A row is spread over gridDim.y blocks: it is a vocabulary shard (65536 wide at Gemma 4's tp 4)
// and decode has few rows, so one block per row leaves most CUs idle (~85 us at one row on an
// R9700). Elementwise, so the split changes no bits.
__global__ __launch_bounds__(kThreads) void logit_softcap_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = f32_to_bf16(cap * tanhf(bf16_to_f32(xr[i]) / cap));
}

/* The f32 leg, for logits the gemm writes as f32. Same shape as the bf16 leg, with no rounding. */
__global__ __launch_bounds__(kThreads) void logit_softcap_kernel_f32(
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const float* __restrict__ xr = x + (size_t)m * x_ld;
    float* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = cap * tanhf(xr[i] / cap);
}

/* The chained forms of both legs (RadKernelChainFn): the same loop between the wait and the add. */
__global__ __launch_bounds__(kThreads) void r2d_r4dchain_logit_softcap(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    r2d_chain_wait();
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = f32_to_bf16(cap * tanhf(bf16_to_f32(xr[i]) / cap));
    r2d_chain_done();
}
__global__ __launch_bounds__(kThreads) void r2d_r4dchain_logit_softcap_f32(
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    r2d_chain_wait();
    const uint32_t m = blockIdx.x;
    const float* __restrict__ xr = x + (size_t)m * x_ld;
    float* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = cap * tanhf(xr[i] / cap);
    r2d_chain_done();
}

/* Blocks per softcap row: eight elements a thread, at most 64 blocks. */
static uint32_t softcap_blocks_per_row(int n) {
    uint32_t b = (uint32_t)((n + kThreads * 8 - 1) / (kThreads * 8));
    return b < 1 ? 1 : (b > 64 ? 64 : b);
}

// ---------------------------------------------------------------------------- scale
// ref_scale: y = x * s, s a [1] weight broadcast over every element (Gemma's per-layer scalar on
// the residual stream). Row-wise with a pitch like sigmoid. The scalar is loaded once per block;
// it is f32 or bf16 (the checkpoint's layer_scalar is bf16), selected by `s_dt`.
__global__ __launch_bounds__(kThreads) void scale_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ s, uint32_t s_dt,
    uint16_t* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const float sv = (s_dt == RAD_F32) ? ((const float*)s)[0] : bf16_to_f32(((const uint16_t*)s)[0]);
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * sv);
}

// ---------------------------------------------------------------------------- silu_mul
// ref_silu_mul: y[.., i] = silu(gu[.., i]) * gu[.., n + i]. The gate is the first half, the order in
// which rad-convert fuses gate_proj and up_proj.
//
// A row is split over grid.y, kSiluPer elements per thread, so decode's few rows use more than a
// few workgroups. A thread's loads are unconditional (a column past the row reads the last element
// and its store is dropped), so all are in flight at once.
constexpr uint32_t kSiluPer = 4;
template <class CH = R2dUnchained>
__global__ __launch_bounds__(kThreads) void silu_mul_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint32_t n, uint32_t gu_ld, uint32_t y_ld) {
    if (CH::on) r2d_chain_wait();
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    const uint32_t i0 = blockIdx.y * (kSiluPer * kThreads) + threadIdx.x;
    uint16_t gv[kSiluPer], uv[kSiluPer];
#pragma unroll
    for (uint32_t u = 0; u < kSiluPer; ++u) {
        const uint32_t i = i0 + u * kThreads, ic = i < n ? i : n - 1u;
        gv[u] = gr[ic];
        uv[u] = gr[n + ic];
    }
#pragma unroll
    for (uint32_t u = 0; u < kSiluPer; ++u) {
        const uint32_t i = i0 + u * kThreads;
        const float g = bf16_to_f32(gv[u]);
        if (i < n) yr[i] = f32_to_bf16((g / (1.0f + expf(-g))) * bf16_to_f32(uv[u]));
    }
    if (CH::on) r2d_chain_done();
}

// ---------------------------------------------------------------------------- gelu_mul
// ref_gelu_mul: y[.., i] = gelu_tanh(gu[.., i]) * gu[.., n + i], gate first as in silu_mul. The tanh
// GELU (gemma's gelu_pytorch_tanh), not erf, with the same constants as the gemm_nt_bias
// "gelu_tanh" epilogue so the two agree bit for bit.
__global__ __launch_bounds__(kThreads) void gelu_mul_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint32_t n, uint32_t gu_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float g = bf16_to_f32(gr[i]);
        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
        const float gelu = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
        yr[i] = f32_to_bf16(gelu * bf16_to_f32(gr[n + i]));
    }
}

// ---------------------------------------------------------------------------- rope
// ref_rope, in place over a fused [n_head + 2*n_head_kv] head row; the trailing V heads are left
// alone, which is why the op takes the fused projection.
//
// NeoX pairs element i with i + rot/2; GPT-J pairs 2i with 2i+1. The checkpoint decides, and the
// wrong choice yields fluent text with broken positions. With one position component per token,
// mrope is bit-identical to neox (rad_block_attn_gated.h), so the shim maps it.
//
// Partial rotary: `rot` may be less than head_dim (64 of 256 here) and the tail is untouched. The
// base ladder's exponent divides by `den`: `rot` for `rotary` (default), `head_dim` for `head`
// (the proportional variant).
//
// One thread per pair: two loads and two stores, no reduction, no LDS.
//
// Multi-component modes (ref_rope's rope_freqs): `mode` 2 mrope, 3 imrope, 4 axial, up to three
// sections, with component c of token m at pos[c * plane + m]. `plane` 0 is the one-component
// form, where every mode is neox.
__device__ __forceinline__ int rope_comp(int mode, uint32_t i, const int* sec, int n_sec,
                                         uint32_t* j) {
    *j = i;
    if (mode == 3) {
        if (i % 3 == 1 && (int)i < 3 * sec[1]) return 1;
        if (i % 3 == 2 && (int)i < 3 * sec[2]) return 2;
        return 0;
    }
    int c = 0, start = 0;
    while (c + 1 < n_sec && (int)i >= start + sec[c]) { start += sec[c]; ++c; }
    *j = i - (uint32_t)start;
    return c;
}

__global__ __launch_bounds__(kThreads) void rope_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos,
    uint32_t head_dim, uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj,
    float theta, float rscale, uint32_t row_pitch,
    int mode, int s0, int s1, int s2, int n_sec, uint32_t plane, RadYarn yarn, RadLlama3 l3) {
    const uint32_t m = blockIdx.x;
    const uint32_t half = rot / 2;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    for (uint32_t t = threadIdx.x + blockIdx.y * kThreads; t < n_rope_heads * half;
         t += kThreads * gridDim.y) {
        const uint32_t h = t / half, i = t % half;
        uint16_t* __restrict__ hd = qkv + (size_t)m * row_pitch + (size_t)h * head_dim;
        float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
        float p = p0;
        if (plane) {
            uint32_t j = i;
            const int c = rope_comp(mode, i, sec, n_sec, &j);
            p = (float)pos[(size_t)c * plane + m] / div;
            if (mode == 4)
                inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
        /* The proportional ladder rotates the whole head with every frequency past nfreq zero
         * (HF's _compute_proportional_rope_parameters): pair i is (i, i + head_dim/2), and pairs
         * past nfreq turn by 0 (cos 1, sin 0), returning the value exactly. */
        if (i >= nfreq) inv = 0.0f;
        const float ang = p * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        const uint32_t i0 = gptj ? 2 * i : i;
        const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}

// ---------------------------------------------------------------------------- kv_store
// ref_kv_store. The paged layout every kernel in this project shares:
//
//     kv_cache[num_blocks, kv_heads, block_size, 2 * head_dim]
//
// K then V inside a slot: key element d at [..., d], value element d at [..., head_dim + d]. A flat
// slot index (`slot_mapping`) splits into block = slot / block_size, offset = slot % block_size. A
// negative slot is padding and stores nothing.
__global__ __launch_bounds__(kThreads) void kv_store_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint16_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * 2 * head_dim;
    const size_t head_step = (size_t)block_size * 2 * head_dim;

    for (uint32_t j = threadIdx.x; j < kv_heads * head_dim; j += kThreads) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint16_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        c[d]            = k[(size_t)t * k_ld + j];
        c[head_dim + d] = v[(size_t)t * v_ld + j];
    }
}

// The same scatter into an E4M3 cache: the write side of the fp8kv attention family and its
// `k_descale` / `v_descale` operands.
//
// The scale is a caller constant: the reader's descale is indexed `[seq * kv_heads + kv_head]`
// (halo.h), one number per sequence, so it cannot depend on the token written. vLLM has the same
// contract and defaults both scales to 1.0, where the store is a plain E4M3 round of the bf16.
//
// Four columns per thread: two v_cvt_pk_fp8_f32 fill one dword, stored at once. The entry point
// requires head_dim % 4 == 0, so a group never straddles two heads.
__global__ __launch_bounds__(kThreads) void kv_store_fp8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, float k_inv, float v_inv) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * 2 * head_dim;
    const size_t head_step = (size_t)block_size * 2 * head_dim;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        float kf[4], vf[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[e] = bf16_to_f32(k[(size_t)t * k_ld + j + (uint32_t)e]) * k_inv;
            vf[e] = bf16_to_f32(v[(size_t)t * v_ld + j + (uint32_t)e]) * v_inv;
        }
        // Clamped because v_cvt_pk_fp8_f32 returns NaN for out-of-range input instead of
        // saturating (as in quant_act_fp8).
        int pk = 0, pv = 0;
        pk = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                             fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
        pk = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                             fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
        pv = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(vf[0], -448.0f), 448.0f),
                                             fminf(fmaxf(vf[1], -448.0f), 448.0f), pv, false);
        pv = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(vf[2], -448.0f), 448.0f),
                                             fminf(fmaxf(vf[3], -448.0f), 448.0f), pv, true);
        *(uint32_t*)(c + d)            = (uint32_t)pk;
        *(uint32_t*)(c + head_dim + d) = (uint32_t)pv;
    }
}

// The store of a streamed KV group (docs/OPS.md "kv_store_streamed"): kv_store into the group's
// two copies. A token's k and v go to its block's row of the host mirror always, and to the ring at
// `res[block]` only when that block is resident; both planes have the same row pitch, so one offset
// serves both. libref refuses a slot past the id space or a map entry outside [-1, slots); a kernel
// cannot return a status, so here such a token stores nothing and such an entry reads as absent
// (the mirror is still written and the resolve refuses the step). A legal call is bit-identical to
// the reference.
template <int BF16>
__global__ __launch_bounds__(kThreads) void kv_store_streamed_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld, float k_inv, float v_inv) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    /* Both planes are byte planes of the same paged layout; a bf16 element is two bytes, so every
     * offset and pitch doubles while the row arithmetic stays one expression. */
    const size_t EB = BF16 ? 2 : 1;
    const size_t row = (size_t)kv_heads * block_size * 2 * head_dim * EB;
    const size_t so  = (size_t)off * 2 * head_dim * EB;
    uint8_t* const m = host + (size_t)blk * row + so;
    __shared__ int32_t s_sl;
    if (threadIdx.x == 0) {
        s_sl = r2d_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                   r2d_kv_stream_first(slot, t, s, off));
    }
    __syncthreads();
    const int32_t sl = s_sl;
    /* A map entry outside [-1, slots) is not an address: treat it as absent. */
    uint8_t* const c = (sl >= 0 && (uint32_t)sl < slots) ? kv + (size_t)sl * row + so : nullptr;
    const size_t head_step = (size_t)block_size * 2 * head_dim * EB;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* const mrow = m + (size_t)h * head_step;
        uint8_t* const crow = c ? c + (size_t)h * head_step : nullptr;
        float kf[4], vf[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[e] = bf16_to_f32(k[(size_t)t * k_ld + j + (uint32_t)e]) * k_inv;
            vf[e] = bf16_to_f32(v[(size_t)t * v_ld + j + (uint32_t)e]) * v_inv;
        }
        if constexpr (BF16) {
            /* kv_store_bf16's bytes: the value itself, no descales (k_inv/v_inv are 1). */
            uint16_t* const mk = (uint16_t*)mrow;
            uint16_t* const mv = (uint16_t*)(mrow + (size_t)head_dim * 2);
            uint16_t* const ck = crow ? (uint16_t*)crow : nullptr;
            uint16_t* const cv = crow ? (uint16_t*)(crow + (size_t)head_dim * 2) : nullptr;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t kb = f32_to_bf16(kf[e]), vb = f32_to_bf16(vf[e]);
                mk[d + e] = kb;
                mv[d + e] = vb;
                if (ck) { ck[d + e] = kb; cv[d + e] = vb; }
            }
        } else {
            int pk = 0, pv = 0;
            pk = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
            pk = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
            pv = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(vf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(vf[1], -448.0f), 448.0f), pv, false);
            pv = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(vf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(vf[3], -448.0f), 448.0f), pv, true);
            *(uint32_t*)(mrow + d)        = (uint32_t)pk;
            *(uint32_t*)(mrow + head_dim + d) = (uint32_t)pv;
            if (crow) {
                *(uint32_t*)(crow + d)        = (uint32_t)pk;
                *(uint32_t*)(crow + head_dim + d) = (uint32_t)pv;
            }
        }
    }
}

// The fp8_v4 store: K as kv_store_fp8 writes it, V as int4 in groups of 32 with an f16 scale
// (absmax / 7). Four columns a thread as above, so a group of 32 is 8 lanes; head_dim is a multiple
// of 32, so a group never straddles two heads. A token's row is `row` bytes. K6 is the k6_v4 store:
// K as int6 in groups of 32 (absmax / 31) in the row layout of abi/rad_builder.h's RAD_KVQ_K6V4, V
// as above after it.
template <int K6>
__global__ __launch_bounds__(kThreads) void kv_store_fp8v4_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, float k_inv, float v_inv, uint32_t row) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * row;
    const size_t head_step = (size_t)block_size * row;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        float kf[4], vf[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[e] = bf16_to_f32(k[(size_t)t * k_ld + j + (uint32_t)e]) * k_inv;
            vf[e] = bf16_to_f32(v[(size_t)t * v_ld + j + (uint32_t)e]) * v_inv;
        }
        const uint32_t voff = K6 ? head_dim * 3 / 4 : head_dim;
        const uint32_t vsoff = K6 ? head_dim * 21 / 16 : head_dim * 3 / 2;
        if constexpr (K6) {
            // A group of 32 is 8 lanes; its scale absmax / 31 in f16, codes 6-bit two's complement.
            float kmax = fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3])));
            for (int m = 4; m >= 1; m >>= 1) kmax = fmaxf(kmax, __shfl_xor(kmax, m, 32));
            // Clamped so 31 times it stays an f16 (65504): a group gone inf
            // or NaN decodes finite, as the E4M3 form's clamp to 448 does.
            const __fp16 k16 = (__fp16)fminf(kmax / 31.0f, 2112.0f);
            const float ksc = (float)k16;
            uint32_t q[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float r = ksc > 0.0f ? rintf(kf[e] / ksc) : 0.0f;
                q[e] = (uint32_t)((int)fminf(fmaxf(r, -31.0f), 31.0f)) & 0x3Fu;
            }
            *(uint16_t*)(c + d / 2) = (uint16_t)((q[0] & 15u) | ((q[1] & 15u) << 4) |
                                                 ((q[2] & 15u) << 8) | ((q[3] & 15u) << 12));
            // The high bits of dims x..x+3 of a 16-dim chunk (x = d % 16 in 0, 4, 8, 12): bits
            // 0-3 of bytes x/2 and x/2+1 for x < 8, bits 4-7 of bytes (x-8)/2 and (x-8)/2+1 for
            // x >= 8. The lane two over holds the dims eight on, so the lower lane writes both.
            const uint32_t hb = ((q[0] >> 4) | ((q[1] >> 4) << 2)) | ((((q[2] >> 4) | ((q[3] >> 4) << 2))) << 8);
            const uint32_t up = (uint32_t)__shfl_xor((int)hb, 2, 32);
            if ((d & 15u) < 8u)
                *(uint16_t*)(c + head_dim / 2 + (d / 16) * 4 + (d & 7u) / 2) = (uint16_t)(hb | (up << 4));
            if ((d & 31u) == 0)
                *(uint16_t*)(c + head_dim * 5 / 4 + (d / 32) * 2) = __builtin_bit_cast(uint16_t, k16);
        } else {
            int pk = 0;
            pk = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
            pk = r2d_fp8::cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
            *(uint32_t*)(c + d) = (uint32_t)pk;
        }

        float amax = fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3])));
        for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor(amax, m, 32));
        // Clamped so 7 times it stays an f16: see the K scale above.
        const __fp16 s16 = (__fp16)fminf(amax / 7.0f, 8188.0f);
        const float sc = (float)s16;
        uint32_t q[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float r = sc > 0.0f ? rintf(vf[e] / sc) : 0.0f;
            q[e] = (uint32_t)((int)fminf(fmaxf(r, -7.0f), 7.0f)) & 0xFu;
        }
        *(uint16_t*)(c + voff + d / 2) = (uint16_t)(q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
        if ((d & 31u) == 0)
            *(uint16_t*)(c + vsoff + (d / 32) * 2) = __builtin_bit_cast(uint16_t, s16);
    }
}

// The int8 store (abi/rad_builder.h): a head's K and its V each as int8 codes against one f16
// scale, the head's absmax / 127, written after the codes. One workgroup a (token, head) and one
// dim a lane, so the absmax is a block reduction through LDS. The scale is rounded to f16 first
// and the codes are taken against the rounded value, which is what a reader multiplies by; it is
// clamped so 127 times it stays an f16. An all-zero head stores scale 0 and codes 0.
//
// kv_i8_quant is a lane's part of that: its K and V codes and the head's two scales. It holds the
// block's barrier, so every lane of the block calls it, a padding row's included.
struct KvI8 { uint8_t k, v; uint16_t ks, vs; };
__device__ __forceinline__ KvI8 kv_i8_quant(const uint16_t* __restrict__ k,
                                            const uint16_t* __restrict__ v, uint32_t head_dim,
                                            uint32_t k_ld, uint32_t v_ld, float (*s_m)[32]) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const bool in = d < head_dim;
    const float kf = in ? bf16_to_f32(k[(size_t)t * k_ld + (size_t)h * head_dim + d]) : 0.0f;
    const float vf = in ? bf16_to_f32(v[(size_t)t * v_ld + (size_t)h * head_dim + d]) : 0.0f;
    float km = r2d_wave_max(fabsf(kf)), vm = r2d_wave_max(fabsf(vf));
    if ((d & 31u) == 0u) { s_m[0][d >> 5] = km; s_m[1][d >> 5] = vm; }
    __syncthreads();
    km = 0.0f; vm = 0.0f;
    for (uint32_t w = 0; w < blockDim.x / 32u; ++w) {
        km = fmaxf(km, s_m[0][w]);
        vm = fmaxf(vm, s_m[1][w]);
    }
    const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
    const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
    const float ksc = (float)k16, vsc = (float)v16;
    const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
    const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
    KvI8 q;
    q.k  = (uint8_t)(int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
    q.v  = (uint8_t)(int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
    q.ks = __builtin_bit_cast(uint16_t, k16);
    q.vs = __builtin_bit_cast(uint16_t, v16);
    return q;
}
// A lane's bytes into a token's row of a head.
__device__ __forceinline__ void kv_i8_put(uint8_t* __restrict__ c, uint32_t head_dim, KvI8 q) {
    const uint32_t d = threadIdx.x;
    c[d]            = q.k;
    c[head_dim + d] = q.v;
    if (d == 0u) {
        *(uint16_t*)(c + 2 * head_dim)     = q.ks;
        *(uint16_t*)(c + 2 * head_dim + 2) = q.vs;
    }
}

// The body takes the block's reduction table from the kernel that calls it; it is a function
// because a padding row's block returns early and the chained form (r2d_r4dchain_kv_store_i8,
// r2d_chain.h, taken at decode heights) must still add to its queue's counter.
#define R2D_KVI_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t head_dim,               \
    uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks, uint32_t k_ld, uint32_t v_ld
#define R2D_KVI_ARGS k, v, slot, kv, head_dim, kv_heads, block_size, n_blocks, k_ld, v_ld
__device__ __forceinline__ void kv_store_i8_body(R2D_KVI_PARAMS, float (*s_m)[32]) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KvI8 q = kv_i8_quant(k, v, head_dim, k_ld, v_ld, s_m);
    const int32_t s = slot[t];
    if (d >= head_dim || s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t row = 2 * (size_t)head_dim + 4;
    kv_i8_put(kv + (((size_t)blk * kv_heads + h) * block_size + off) * row, head_dim, q);
}
__global__ __launch_bounds__(1024) void kv_store_i8_kernel(R2D_KVI_PARAMS) {
    __shared__ float s_m[2][32];
    kv_store_i8_body(R2D_KVI_ARGS, s_m);
}
__global__ __launch_bounds__(1024) void r2d_r4dchain_kv_store_i8(R2D_KVI_PARAMS) {
    __shared__ float s_m[2][32];
    r2d_chain_wait();
    kv_store_i8_body(R2D_KVI_ARGS, s_m);
    r2d_chain_done();
}
#undef R2D_KVI_ARGS
#undef R2D_KVI_PARAMS

// The int8 store of a streamed group: kv_store_i8's bytes to the token's row of its block in the
// host mirror always, and to the ring at `res[block]` when that block is resident. A slot past the
// id space stores nothing and a map entry outside [-1, slots) reads as absent, as in
// kv_store_streamed_kernel.
__global__ __launch_bounds__(1024) void kv_store_streamed_i8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld) {
    __shared__ float s_m[2][32];
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KvI8 q = kv_i8_quant(k, v, head_dim, k_ld, v_ld, s_m);
    const int32_t s = slot[t];
    if (d >= head_dim || s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    const size_t row = 2 * (size_t)head_dim + 4;
    const size_t brow = (size_t)kv_heads * block_size * row;      // one block of every head
    const size_t o = ((size_t)h * block_size + off) * row;
    kv_i8_put(host + (size_t)blk * brow + o, head_dim, q);
    __shared__ int32_t s_sl;
    if (threadIdx.x == 0) {
        s_sl = r2d_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                   r2d_kv_stream_first(slot, t, s, off));
    }
    __syncthreads();
    const int32_t sl = s_sl;
    if (sl >= 0 && (uint32_t)sl < slots) kv_i8_put(kv + (size_t)sl * brow + o, head_dim, q);
}

// ---- Rotated int8 latent row (X-07): [L int8 codes][L/128 f32 scales][R bf16 rope].
struct KvRowI8 {
    uint32_t L, R;
    uint32_t half;
    uint32_t row_bytes;
    uint32_t k_ld, v_ld;
};
constexpr uint32_t kv_row_i8_threads() { return 128u; }
constexpr uint32_t kKvRowI8Block = 128u;
constexpr float    kKvRowI8RotScale = 0.08838834764831844f; /* 1 / sqrt(128) */

__device__ __forceinline__ uint16_t kv_row_i8_col(const uint16_t* __restrict__ k,
                                                  const uint16_t* __restrict__ v, size_t t,
                                                  const KvRowI8& g, uint32_t c) {
    return c < g.half ? k[t * g.k_ld + c] : v[t * g.v_ld + c - g.half];
}

__device__ __forceinline__ void kv_row_i8_store(const uint16_t* __restrict__ k,
                                                const uint16_t* __restrict__ v, size_t t,
                                                const KvRowI8& g, uint8_t* __restrict__ d) {
    constexpr uint32_t THR = kv_row_i8_threads();
    const uint32_t lane = threadIdx.x & 31u;
    uint8_t* __restrict__ codes = d;
    float* __restrict__ scales  = (float*)(d + g.L);
    uint8_t* __restrict__ rope  = d + g.L + 4u * (g.L / kKvRowI8Block);
    for (uint32_t b = threadIdx.x >> 5; b < g.L / kKvRowI8Block; b += THR / 32u) {
        const uint32_t c0 = b * kKvRowI8Block + lane * 4u;
        float x[4] = { bf16_to_f32(kv_row_i8_col(k, v, t, g, c0)),
                       bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 1u)),
                       bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 2u)),
                       bf16_to_f32(kv_row_i8_col(k, v, t, g, c0 + 3u)) };
        r2d_fwht_wave<128>(x, (int)lane);
        float m = fabsf(x[0]);
        m = fmaxf(m, fabsf(x[1]));
        m = fmaxf(m, fabsf(x[2]));
        m = fmaxf(m, fabsf(x[3]));
        m = r2d_wave_max(m);
        const bool live = m > 0.0f && m < 3.402823466e38f;
        const float qsc = m * (1.0f / 127.0f);
        if (lane == 0) scales[b] = live ? qsc * kKvRowI8RotScale : 1.0f;
        *(uint32_t*)(codes + b * kKvRowI8Block + lane * 4u) =
            live ? q8_pack4<true>(x[0], x[1], x[2], x[3], 1.0f / qsc) : 0u;
    }
    for (uint32_t i = threadIdx.x; i < g.R; i += THR)
        *(uint16_t*)(rope + 2u * i) = kv_row_i8_col(k, v, t, g, g.L + i);
}

__global__ __launch_bounds__(kv_row_i8_threads()) void kv_store_i8_row_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t block_size,
    uint32_t n_blocks, KvRowI8 g) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const size_t row = ((size_t)((uint32_t)s / block_size) * block_size +
                        (uint32_t)s % block_size) * g.row_bytes;
    kv_row_i8_store(k, v, t, g, kv + row);
}

__global__ __launch_bounds__(kv_row_i8_threads()) void kv_store_streamed_i8_row_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t block_size, uint32_t blocks, uint32_t slots, KvRowI8 g) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    const size_t brow = (size_t)block_size * g.row_bytes;
    const size_t o = (size_t)off * g.row_bytes;
    kv_row_i8_store(k, v, t, g, host + (size_t)blk * brow + o);
    __shared__ int32_t s_sl;
    if (threadIdx.x == 0) {
        s_sl = r2d_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                   r2d_kv_stream_first(slot, t, s, off));
    }
    __syncthreads();
    const int32_t sl = s_sl;
    if (sl >= 0 && (uint32_t)sl < slots)
        kv_row_i8_store(k, v, t, g, kv + (size_t)sl * brow + o);
}

// The rotated int4 / int6 store (abi/rad_kv_i4r.h, r2d_kv_i4r.h; BITS 4 or 6): a workgroup of two
// waves a (token, head), wave 0 rotating and quantising the head's K, wave 1 its V, each into its
// half of the token's row (rad_kvr_row_bytes: the nibbles of K and V, at 6 bits their high pairs,
// K's f16 scale, V's). No LDS and no barrier: a wave holds its whole head, HD / 32 values a lane.
template <int HD, int BITS, int STREAMED>
__device__ __forceinline__ void kv_store_i4r_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld, float nrm, int rot) {
    constexpr int VPL = HD / 32;
    const uint32_t t = blockIdx.x, h = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u), half = (int)(threadIdx.x >> 5);
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const uint16_t* src = half ? v + (size_t)t * v_ld : k + (size_t)t * k_ld;
    src += (size_t)h * HD + (size_t)lane * VPL;
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = bf16_to_f32(src[j]);
    constexpr size_t row = (size_t)HD * BITS / 4 + 4;
    const int rot_h = (rot >> half) & 1;
    if constexpr (STREAMED) {
        const size_t brow = (size_t)kv_heads * block_size * row;
        const size_t o = ((size_t)h * block_size + off) * row;
        __shared__ int32_t s_sl;
        if (threadIdx.x == 0) {
            s_sl = r2d_kv_stream_claim(res, slot_block, blk, slots, res[blk],
                                       r2d_kv_stream_first(slot, t, s, off));
        }
        __syncthreads();
        const int32_t sl = s_sl;
        r2d_i4r::store_head<HD, BITS>(x, lane, half, nrm, rot_h, host + (size_t)blk * brow + o,
                                      (sl >= 0 && (uint32_t)sl < slots) ? kv + (size_t)sl * brow + o
                                                                        : nullptr);
    } else {
        r2d_i4r::store_head<HD, BITS>(x, lane, half, nrm, rot_h,
                                      kv + (((size_t)blk * kv_heads + h) * block_size + off) * row,
                                      nullptr);
    }
}
#define R2D_KVR_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,                                  \
    int32_t* __restrict__ res, uint8_t* __restrict__ host, int32_t* __restrict__ slot_block,     \
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,                     \
    uint32_t k_ld, uint32_t v_ld, float nrm, int rot
#define R2D_KVR_ARGS                                                                             \
    k, v, slot, kv, res, host, slot_block, kv_heads, block_size, blocks, slots, k_ld, v_ld, nrm, \
        rot
template <int HD, int BITS, int STREAMED>
__global__ __launch_bounds__(64) void kv_store_i4r_kernel(R2D_KVR_PARAMS) {
    kv_store_i4r_body<HD, BITS, STREAMED>(R2D_KVR_ARGS);
}
template <int HD, int BITS, int STREAMED>
__global__ __launch_bounds__(64) void r2d_r4dchain_kv_store_i4r(R2D_KVR_PARAMS) {
    r2d_chain_wait();
    kv_store_i4r_body<HD, BITS, STREAMED>(R2D_KVR_ARGS);
    r2d_chain_done();
}
#undef R2D_KVR_ARGS
#undef R2D_KVR_PARAMS

}  // namespace

// ================================================================================ entry points
//
// Pitches are in elements; 0 means tight. Pointers are bf16 except the index arrays, which are i32
// (the core's derived buffers are all i32, core/sched/batch.cpp).

/* The plugin entry and halo.h's long-stream entry share this body. */
static int embed_lookup_bf16_emit(long tok, long wte, long x, int M, int n_embd, int n_vocab,
                                  int vocab_off, int x_ld, float mult, RadStream stream,
                                  bool chain = false) {
    if (!tok || !wte || !x) return -1;
    if (M <= 0 || n_embd <= 0 || n_vocab <= 0 || vocab_off < 0) return -2;
    if (!x_ld) x_ld = n_embd;
    return R2D_EMIT(stream, (chain ? r2d_r4dchain_embed_lookup : embed_lookup_kernel),
                    dim3((uint32_t)M), dim3(kThreads), 0,
                    (const int32_t*)tok, (const uint16_t*)wte,
                    (uint16_t*)x, (uint32_t)n_embd, (int32_t)n_vocab, (int32_t)vocab_off,
                    (uint32_t)x_ld, mult) == RAD_OK ? 0 : -4;
}

extern "C" int r2d_embed_lookup_bf16(long tok, long wte, long x, int M, int n_embd, int n_vocab,
                                     int vocab_off, int x_ld, long stream) {
    return embed_lookup_bf16_emit(tok, wte, x, M, n_embd, n_vocab, vocab_off, x_ld, 1.0f,
                                  (RadStream)(uintptr_t)stream);
}

/* The quad walk when width, pitch and both bases allow its 4- and 8-byte accesses (a bf16 quad is
 * 8 bytes); otherwise one entry per thread. */
static int embed_lookup_q_emit(const int32_t* tok, const void* wte, bool q, const void* sc,
                               bool sc_f32, bool sc_row, uint16_t* x, long long M, int n_embd,
                               int n_vocab, int vocab_off, long long x_ld, RadStream stream) {
    const bool quad = n_embd % 4 == 0 && x_ld % 4 == 0 && r2d_aligned(x, 8) &&
                      r2d_aligned(wte, q ? 4 : 8);
    const uint64_t threads = (uint64_t)M * (uint64_t)(quad ? n_embd / 4 : n_embd);
    const dim3 grid((uint32_t)((threads + kThreads - 1) / kThreads));
#define R2D_ELQ(V, Q)                                                                             \
    R2D_EMIT(stream, (embed_lookup_q_kernel<V, Q>), grid, dim3(kThreads), 0, tok, wte, sc,      \
             (uint32_t)(sc_f32 ? 1u : 0u), (uint32_t)(sc_row ? 1u : 0u), x, (uint32_t)M,          \
             (uint32_t)n_embd, (int32_t)n_vocab, (int32_t)vocab_off, (uint32_t)x_ld)
    const int rc = quad ? (q ? R2D_ELQ(4, true) : R2D_ELQ(4, false))
                        : (q ? R2D_ELQ(1, true) : R2D_ELQ(1, false));
#undef R2D_ELQ
    return rc == RAD_OK ? 0 : -4;
}

extern "C" int r2d_embed_lookup_bf16_scaled(long tok, long wte, long x, int M, int n_embd,
                                           int n_vocab, int vocab_off, int x_ld, float scale,
                                           long stream) {
    return embed_lookup_bf16_emit(tok, wte, x, M, n_embd, n_vocab, vocab_off, x_ld, scale,
                                  (RadStream)(uintptr_t)stream);
}

static int gather_rows_bf16_emit(long x, long idx, long y, int M, int n, int src_rows,
                                 int x_ld, int y_ld, RadStream stream, bool chain = false) {
    if (!x || !idx || !y) return -1;
    if (M <= 0 || n <= 0 || src_rows <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    return R2D_EMIT(stream, (chain ? r2d_r4dchain_gather_rows : gather_rows_kernel),
                    dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uint16_t*)x, (const int32_t*)idx,
                    (uint16_t*)y, (uint32_t)n, (int32_t)src_rows,
                    (uint32_t)x_ld, (uint32_t)y_ld) == RAD_OK ? 0 : -4;
}

extern "C" int r2d_gather_rows_bf16(long x, long idx, long y, int M, int n, int src_rows,
                                    int x_ld, int y_ld, long stream) {
    return gather_rows_bf16_emit(x, idx, y, M, n, src_rows, x_ld, y_ld,
                                 (RadStream)(uintptr_t)stream);
}

/* Byte rows. `n`, `x_ld` and `y_ld` are in bytes here and divided down to uchar4 inside. */
static int gather_rows_u8_emit(long x, long idx, long y, int M, int n, int src_rows,
                               int x_ld, int y_ld, RadStream stream) {
    if (!x || !idx || !y) return -1;
    if (M <= 0 || n <= 0 || src_rows <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    if ((n | x_ld | y_ld) & 3) return -2;        /* the registry constrains n; pitches too */
    return R2D_EMIT(stream, gather_rows_u8_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uchar4*)x, (const int32_t*)idx, (uchar4*)y,
                    (uint32_t)(n / 4), (int32_t)src_rows,
                    (uint32_t)(x_ld / 4), (uint32_t)(y_ld / 4)) == RAD_OK ? 0 : -4;
}

extern "C" int r2d_gather_rows_u8(long x, long idx, long y, int M, int n, int src_rows,
                                  int x_ld, int y_ld, long stream) {
    return gather_rows_u8_emit(x, idx, y, M, n, src_rows, x_ld, y_ld,
                               (RadStream)(uintptr_t)stream);
}

static int scatter_rows_u8_emit(long v, long idx, long x, int M, int n, int dst_rows,
                                int v_ld, int x_ld, RadStream stream) {
    if (!v || !idx || !x) return -1;
    if (M <= 0 || n <= 0 || dst_rows <= 0) return -2;
    if (!v_ld) v_ld = n;
    if (!x_ld) x_ld = n;
    if ((n | v_ld | x_ld) & 3) return -2;
    return R2D_EMIT(stream, scatter_rows_u8_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uchar4*)v, (const int32_t*)idx, (uchar4*)x,
                    (uint32_t)(n / 4), (int32_t)dst_rows,
                    (uint32_t)(v_ld / 4), (uint32_t)(x_ld / 4)) == RAD_OK ? 0 : -4;
}

extern "C" int r2d_scatter_rows_u8(long v, long idx, long x, int M, int n, int dst_rows,
                                   int v_ld, int x_ld, long stream) {
    return scatter_rows_u8_emit(v, idx, x, M, n, dst_rows, v_ld, x_ld,
                                (RadStream)(uintptr_t)stream);
}

// `w_f32` selects an f32 or bf16 gain; a null `w` is a gain of one. `mult` scales the row before
// its single rounding.
/* `chain`: the chained form, at decode heights (r2d_rad_rmsnorm passes the row's resolved
 * parameter; every other caller none). */
static int rmsnorm_mult_launch(long x, long w, long y, int M, int n, float eps, float wadd,
                               float mult, int w_f32, int x_ld, int y_ld, long stream,
                               bool chain);
extern "C" int r2d_rmsnorm_mult_bf16(long x, long w, long y, int M, int n, float eps, float wadd,
                                     float mult, int w_f32, int x_ld, int y_ld, long stream) {
    return rmsnorm_mult_launch(x, w, y, M, n, eps, wadd, mult, w_f32, x_ld, y_ld, stream, false);
}
static int rmsnorm_mult_launch(long x, long w, long y, int M, int n, float eps, float wadd,
                               float mult, int w_f32, int x_ld, int y_ld, long stream,
                               bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    // One workgroup per row, so decode rows are latency-bound. r2d_act_threads is the measured
    // width table; r2d_rmsnorm_quant_fp8 must use the same one, because the width decides which
    // columns a thread folds into the sum of squares and the fused kernel must be byte-identical
    // to this one followed by the quantiser.
    const int thr = r2d_act_threads(M, n);
    // A drafter's 256-row head norm at 256 threads is exactly a full card; step past the cliff.
    const bool ch = chain && M <= 64;
#define R2D_RN_T(wf, T)                                                                         \
    hipLaunchKernelGGL((ch ? r2d_r4dchain_rmsnorm<wf, T> : rmsnorm_kernel<wf, T>),                  \
                       dim3(r2d_cliff_rows((uint32_t)M, 1, T / kWave)),                         \
                       dim3(T), 0,                                                              \
                       (hipStream_t)stream, (const uint16_t*)x, (const void*)w, (uint16_t*)y,   \
                       (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M)
#define R2D_RN(wf)                                                                              \
    do { if (thr == 1024)     R2D_RN_T(wf, 1024);                                               \
         else if (thr == 512) R2D_RN_T(wf, 512);                                                \
         else                 R2D_RN_T(wf, 256); } while (0)
    if (w_f32) R2D_RN(true);
    else       R2D_RN(false);
#undef R2D_RN
#undef R2D_RN_T
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

/* The unscaled form (mult = 1 is exact). */
extern "C" int r2d_rmsnorm_bf16(long x, long w, long y, int M, int n, float eps, float wadd,
                                int w_f32, int x_ld, int y_ld, long stream) {
    return r2d_rmsnorm_mult_bf16(x, w, y, M, n, eps, wadd, 1.0f, w_f32, x_ld, y_ld, stream);
}

// The weightless norm. Unlike rmsnorm it is not templated on width: rmsnorm's width is pinned to
// match the fused rmsnorm_quant_fp8, and rmsnorm_p has no fused counterpart, so it uses kThreads.
extern "C" int r2d_rmsnorm_p_bf16(long x, long y, int M, int n, float eps,
                                  int x_ld, int y_ld, long stream) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL(rmsnorm_p_kernel, dim3(r2d_cliff_rows((uint32_t)M, 1, kThreads / kWave)),
                       dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)x, (uint16_t*)y, (uint32_t)n, eps,
                       (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// `op` is 0 for a sum, 1 for a product. `b_ld` 0 broadcasts one row of n down the rows; -1 is a
// one-element b, broadcast as a scalar.
extern "C" int r2d_binary_bf16(long a, long b, long y, int M, int n, int op,
                               int a_ld, int b_ld, int y_ld, long stream) {
    if (!a || !b || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!a_ld) a_ld = n;
    if (!y_ld) y_ld = n;
    const uint32_t b_step = b_ld < 0 ? 0u : 1u;
    if (b_ld < 0) b_ld = 0;
    hipLaunchKernelGGL((r2d_chain_flag() ? binary_kernel<r4dchain> : binary_kernel<R2dUnchained>), dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)a, (const uint16_t*)b, (uint16_t*)y, (uint32_t)n,
                       (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, op, b_step, 1.0f);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r2d_sigmoid_bf16(long x, long y, int M, int n, int x_ld, int y_ld, long stream) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL((r2d_chain_flag() ? sigmoid_kernel<r4dchain> : sigmoid_kernel<R2dUnchained>), dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)x, (uint16_t*)y, (uint32_t)n,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// ---------------------------------------------------------------------------- fill
// y[m, i] = v over an [M, n] extent with a row pitch, for a rank with nothing to compute whose
// downstream reader (an all-reduce, a residual) still needs a defined buffer. A memset cannot
// handle the pitch or a two-byte value.
// T is the element's bits: uint16_t for bf16, uint32_t for f32.
template<typename T>
__global__ __launch_bounds__(kThreads) void fill_kernel(T* __restrict__ y, uint32_t n,
                                                        uint32_t y_ld, T v) {
    T* __restrict__ yr = y + (size_t)blockIdx.x * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) yr[i] = v;
}

// Host form of r2d_common.h's f32_to_bf16 (which is __device__), round-to-nearest-even.
static inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

extern "C" int r2d_fill_bf16(long y, int M, int n, int y_ld, float value, long stream) {
    if (!y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL(fill_kernel<uint16_t>, dim3((uint32_t)M), dim3(kThreads), 0,
                       (hipStream_t)stream, (uint16_t*)y, (uint32_t)n, (uint32_t)y_ld,
                       f32_to_bf16_host(value));
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r2d_fill_f32(long y, int M, int n, int y_ld, float value, long stream) {
    if (!y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!y_ld) y_ld = n;
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    hipLaunchKernelGGL(fill_kernel<uint32_t>, dim3((uint32_t)M), dim3(kThreads), 0,
                       (hipStream_t)stream, (uint32_t*)y, (uint32_t)n, (uint32_t)y_ld, bits);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

/* `chain`: the chained form (the plugin entry, where the row resolved with `chain`). */
static int logit_softcap_bf16_emit(long x, long y, int M, int n, float cap,
                                   int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!(cap > 0.0f)) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL((chain ? r2d_r4dchain_logit_softcap : logit_softcap_kernel),
                       dim3((uint32_t)M, softcap_blocks_per_row(n)),
                       dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)x, (uint16_t*)y, (uint32_t)n, cap,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r2d_logit_softcap_bf16(long x, long y, int M, int n, float cap,
                                      int x_ld, int y_ld, long stream) {
    return logit_softcap_bf16_emit(x, y, M, n, cap, x_ld, y_ld, stream, false);
}

static int logit_softcap_f32_emit(long x, long y, int M, int n, float cap,
                                  int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!(cap > 0.0f)) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL((chain ? r2d_r4dchain_logit_softcap_f32 : logit_softcap_kernel_f32),
                       dim3((uint32_t)M, softcap_blocks_per_row(n)),
                       dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const float*)x, (float*)y, (uint32_t)n, cap,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r2d_logit_softcap_f32(long x, long y, int M, int n, float cap,
                                     int x_ld, int y_ld, long stream) {
    return logit_softcap_f32_emit(x, y, M, n, cap, x_ld, y_ld, stream, false);
}

extern "C" int r2d_scale_bf16(long x, long s, uint32_t s_dt, long y, int M, int n,
                              int x_ld, int y_ld, long stream) {
    if (!x || !s || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (s_dt != RAD_F32 && s_dt != RAD_BF16) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL(scale_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)x, (const void*)s, s_dt, (uint16_t*)y, (uint32_t)n,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

static int silu_mul_bf16_impl(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream,
                              bool chain) {
    if (!gu || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    const uint32_t chunks = ((uint32_t)n + kSiluPer * kThreads - 1u) / (kSiluPer * kThreads);
    if (chain)
        hipLaunchKernelGGL((silu_mul_kernel<r4dchain>), dim3((uint32_t)M, chunks), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)gu, (uint16_t*)y, (uint32_t)n,
                           (uint32_t)gu_ld, (uint32_t)y_ld);
    else
        hipLaunchKernelGGL((silu_mul_kernel<R2dUnchained>), dim3((uint32_t)M, chunks), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)gu, (uint16_t*)y, (uint32_t)n,
                           (uint32_t)gu_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r2d_silu_mul_bf16(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream) {
    return silu_mul_bf16_impl(gu, y, M, n, gu_ld, y_ld, stream, false);
}

// GELU-gated product, the gemma FFN activation. Same shape and gate order as silu_mul; tanh GELU to
// match ref_gelu_mul's act_gelu_tanh.
extern "C" int r2d_gelu_mul_bf16(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream) {
    if (!gu || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL(gelu_mul_kernel, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)gu, (uint16_t*)y, (uint32_t)n,
                       (uint32_t)gu_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// `n_rope_heads` is n_head + n_head_kv: the Q heads and the K heads of a fused projection, or just
// the one buffer's heads when q and k are separate tensors (which is what the gated block does).
extern "C" int r2d_rope_bf16(long qkv, long pos, int M, int head_dim, int n_rope_heads,
                             int rot, int gptj, float theta, float rscale, int row_pitch,
                             long stream) {
    return r2d_rope_mc_bf16(qkv, pos, M, head_dim, n_rope_heads, rot, rot, gptj, theta, rscale,
                            row_pitch, 0, nullptr, 0, 0, stream);
}

// The single launch of rope_kernel. `yarn` with factor 0 is the plain rotary (the YaRN blend
// returns the frequency unchanged and no magnitude is applied), and so is `l3` with factor 0 (Llama
// 3's scaling, after YaRN's, which no caller combines with it). `den` is the ladder width (`rot`
// for `rotary`, `head_dim` for `head`); the plain entry passes `rot`.
static int rope_launch(long qkv, long pos, int M, int head_dim, int n_rope_heads, int rot, int den,
                       int gptj, float theta, float rscale, int row_pitch, int mode,
                       const int* sec, int n_sec, int plane, RadYarn yarn, long stream,
                       int nfreq = -1, RadLlama3 l3 = RadLlama3{}) {
    if (!qkv || !pos) return -1;
    if (M <= 0 || head_dim <= 0 || n_rope_heads <= 0) return -2;
    if (rot <= 0 || rot > head_dim || (rot & 1)) return -3;
    if (n_sec < 0 || n_sec > 3 || (n_sec && !sec)) return -3;
    if (!row_pitch) row_pitch = n_rope_heads * head_dim;
    const uint32_t pairs = (uint32_t)n_rope_heads * (uint32_t)(rot / 2);
    const uint32_t gy = (pairs + kThreads - 1) / kThreads;
    const int s0 = n_sec > 0 ? sec[0] : 0, s1 = n_sec > 1 ? sec[1] : 0, s2 = n_sec > 2 ? sec[2] : 0;
    if (nfreq < 0) nfreq = rot / 2;
    hipLaunchKernelGGL(rope_kernel, dim3((uint32_t)M, gy), dim3(kThreads), 0, (hipStream_t)stream,
                       (uint16_t*)qkv, (const int32_t*)pos, (uint32_t)head_dim,
                       (uint32_t)n_rope_heads, (uint32_t)rot, (uint32_t)nfreq, (int)den, gptj, theta,
                       rscale,
                       (uint32_t)row_pitch, mode, s0, s1, s2, n_sec, (uint32_t)plane, yarn, l3);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The multi-component form: `mode` 2 mrope, 3 imrope, 4 axial, `sec[0..n_sec)` the sections and
// `plane` the component pitch of `pos`; plane 0 is the one-component rotary above.
extern "C" int r2d_rope_mc_bf16(long qkv, long pos, int M, int head_dim, int n_rope_heads,
                                int rot, int den, int gptj, float theta, float rscale,
                                int row_pitch, int mode, const int* sec, int n_sec, int plane,
                                long stream) {
    return rope_launch(qkv, pos, M, head_dim, n_rope_heads, rot, den, gptj, theta, rscale,
                       row_pitch, mode, sec, n_sec, plane, RadYarn{}, stream);
}

extern "C" int r2d_kv_store_bf16(long k, long v, long slot, long kv, int M, int head_dim,
                                 int kv_heads, int block_size, int n_blocks,
                                 int k_ld, int v_ld, long stream) {
    if (!k || !v || !slot || !kv) return -1;
    if (M <= 0 || head_dim <= 0 || kv_heads <= 0 || block_size <= 0 || n_blocks <= 0) return -2;
    if (!k_ld) k_ld = kv_heads * head_dim;
    if (!v_ld) v_ld = kv_heads * head_dim;
    /* The fp8 cache is a separate entry point (r2d_kv_store_fp8), selected by --kv-cache-dtype. */
    hipLaunchKernelGGL(kv_store_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)k, (const uint16_t*)v, (const int32_t*)slot,
                       (uint16_t*)kv, (uint32_t)head_dim, (uint32_t)kv_heads,
                       (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// bf16 k and v in, E4M3 cache out. `k_scale` and `v_scale` are the reader's descales, so this
// divides by them; 1.0 is the vLLM default and what the attention kernels assume when their
// descale pointers are null.
static int kv_store_fp8_emit(long k, long v, long slot, long kv, int M, int head_dim,
                             int kv_heads, int block_size, int n_blocks,
                             int k_ld, int v_ld, float k_scale, float v_scale,
                             RadStream stream) {
    if (!k || !v || !slot || !kv) return -1;
    if (M <= 0 || head_dim <= 0 || kv_heads <= 0 || block_size <= 0 || n_blocks <= 0) return -2;
    // Four columns per thread, so a head must be whole groups or a group would straddle two heads.
    if (head_dim % 4) return -3;
    if (!(k_scale > 0.0f) || !(v_scale > 0.0f)) return -5;
    if (!k_ld) k_ld = kv_heads * head_dim;
    if (!v_ld) v_ld = kv_heads * head_dim;
    return R2D_EMIT(stream, kv_store_fp8_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uint16_t*)k, (const uint16_t*)v, (const int32_t*)slot,
                    (uint8_t*)kv, (uint32_t)head_dim, (uint32_t)kv_heads,
                    (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld,
                    1.0f / k_scale, 1.0f / v_scale) == RAD_OK ? 0 : -4;
}

extern "C" int r2d_kv_store_fp8(long k, long v, long slot, long kv, int M, int head_dim,
                                int kv_heads, int block_size, int n_blocks,
                                int k_ld, int v_ld, float k_scale, float v_scale, long stream) {
    return kv_store_fp8_emit(k, v, slot, kv, M, head_dim, kv_heads, block_size, n_blocks,
                             k_ld, v_ld, k_scale, v_scale, (RadStream)(uintptr_t)stream);
}

// ================================================================================ logits_gemm
//
// The output is f32, which is why this kernel exists: `logits_gemm` is r2d_gemm_bf16_nt_m16's
// arithmetic, but that kernel writes bf16 and the engine's logits buffer is f32 (eight mantissa
// bits are too few for nucleus cuts between neighbouring probabilities).
//
// One workgroup per vocabulary column, 256 threads striding K. At n_vocab 248320 and K 5120 the
// 2.5 GiB weight read per step is the cost. Untuned: one correct variant.
//
// Rows are processed in chunks of kLgRows so accumulators stay in registers. M is one row per
// sampled position (`gather_rows` runs first), so one chunk usually covers it.

namespace {

constexpr uint32_t kLgRows = 8;    // rows held in registers at once
constexpr uint32_t kLgVec  = 8;    // bf16 per 128-bit load

__global__ __launch_bounds__(kThreads) void logits_gemm_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    __shared__ float lds[kWaves][kLgRows];
    const uint32_t j = blockIdx.x;
    if (j >= N) return;
    const uint16_t* __restrict__ wj = w + (size_t)j * K;

    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float acc[kLgRows];
#pragma unroll
        for (uint32_t i = 0; i < kLgRows; ++i) acc[i] = 0.0f;

        for (uint32_t k = threadIdx.x * kLgVec; k < K; k += kThreads * kLgVec) {
            uint16_t wv[kLgVec];
#pragma unroll
            for (uint32_t p = 0; p < kLgVec; ++p) wv[p] = wj[k + p];
            for (uint32_t i = 0; i < nr; ++i) {
                const uint16_t* __restrict__ ar = a + (size_t)(r0 + i) * a_ld + k;
                float s = 0.0f;
#pragma unroll
                for (uint32_t p = 0; p < kLgVec; ++p) s += bf16_to_f32(ar[p]) * bf16_to_f32(wv[p]);
                acc[i] += s;
            }
        }

        for (uint32_t i = 0; i < nr; ++i) {
            float v = acc[i];
            v = r2d_wave_sum(v);
            const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
            if (lane == 0) lds[wave][i] = v;
        }
        __syncthreads();
        if (threadIdx.x < nr) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t q = 0; q < kWaves; ++q) v += lds[q][threadIdx.x];
            c[(size_t)(r0 + threadIdx.x) * c_ld + j] = v;
        }
        __syncthreads();
    }
}


// The same projection with each wave taking four whole vocabulary columns, for a head where the
// 256-thread block per column is the cost: at n_embd 4096 a thread of that kernel makes two 16-byte
// weight loads before the block-wide sum, and each row widens both operands for its own product.
//
// BYTE-IDENTICAL to logits_gemm_kernel: lane l of a wave runs, in turn, threads 32q + l of that
// kernel's block for q = 0..7 -- the same 8-wide k chunks, each summed from 0 and added to the
// thread's accumulator in k order -- reduces each q with the same lane butterfly, and adds the
// eight wave sums in q order from 0. Only where the threads run changes, and bf16 widens to f32
// exactly, so each weight is widened once for every row and each activation once for every
// column. A q's loads (four columns and up to kLgRows rows, two chunks each) are issued before its
// arithmetic.
constexpr uint32_t kLgCols = 4, kLgKi = 2;   // columns a wave; 2048-wide chunks of n_embd 4096
__global__ __launch_bounds__(kThreads) void logits_gemm_cols_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    constexpr uint32_t C = kLgCols, KI = kLgKi, K = KI * kThreads * kLgVec, V = KI * kLgVec;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t j0 = (blockIdx.x * kWaves + wave) * C;
    if (j0 >= N) return;
    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float v[C][kLgRows];
#pragma unroll
        for (uint32_t x = 0; x < C; ++x)
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) v[x][i] = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < kWaves; ++q) {
            const uint32_t k0 = (q * kWave + lane) * kLgVec;
            uint4 wv[C][KI], av[kLgRows][KI];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x) {
                const uint16_t* wr = w + (size_t)(j0 + x < N ? j0 + x : N - 1) * K + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t)
                    wv[x][t] = *(const uint4*)(wr + t * kThreads * kLgVec);
            }
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) {
                if (i >= nr) break;
                const uint16_t* ar = a + (size_t)(r0 + i) * a_ld + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t)
                    av[i][t] = *(const uint4*)(ar + t * kThreads * kLgVec);
            }
            float wf[C][V];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x)
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t ww[4] = { wv[x][t].x, wv[x][t].y, wv[x][t].z, wv[x][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        wf[x][t * kLgVec + p] = bf16_to_f32((uint16_t)(ww[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) {
                if (i >= nr) break;
                float af[V];
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t aw[4] = { av[i][t].x, av[i][t].y, av[i][t].z, av[i][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        af[t * kLgVec + p] = bf16_to_f32((uint16_t)(aw[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
                for (uint32_t x = 0; x < C; ++x) {
                    float acc = 0.0f;
#pragma unroll
                    for (uint32_t t = 0; t < KI; ++t) {
                        float s = 0.0f;
#pragma unroll
                        for (uint32_t p = 0; p < kLgVec; ++p)
                            s += af[t * kLgVec + p] * wf[x][t * kLgVec + p];
                        acc += s;
                    }
                    v[x][i] += r2d_wave_sum(acc);
                }
            }
        }
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            float out = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i)
                if (i == lane) out = v[x][i];
            if (lane < nr && j0 + x < N) c[(size_t)(r0 + lane) * c_ld + j0 + x] = out;
        }
    }
}

}  // namespace

//   a  [M][K]       bf16, `a_ld` elements a row (0 = K)
//   w  [N][K]       bf16, tight
//   c  [M][N]       f32,  `c_ld` elements a row (0 = N)
extern "C" int r2d_logits_gemm_bf16(long a, long w, long c, int M, int K, int N,
                                    int a_ld, int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -2;
    if (K % (int)kLgVec) return -3;      // a thread owns eight columns; see the kernel
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    hipLaunchKernelGGL(logits_gemm_kernel, dim3((uint32_t)N), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                       (uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The column form; n_embd must be 4096 and an activation row whole 16 bytes.
extern "C" int r2d_logits_gemm_bf16_cols(long a, long w, long c, int M, int K, int N, int a_ld,
                                         int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || N <= 0) return -2;
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    if (K != (int)(kLgKi * kThreads * kLgVec) || a_ld % (int)kLgVec) return -3;
    const uint32_t per = kWaves * kLgCols;
    hipLaunchKernelGGL(logits_gemm_cols_kernel, dim3(((uint32_t)N + per - 1) / per), dim3(kThreads),
                       0, (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                       (uint32_t)M, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// ============================================================== the plugin ABI entry points
//
// Unpacking RadArgs and deriving row pitches belongs to the kernel library (libr2d/r2d_args.h).
// The kernels take raw pointers and one pitch, so anything unpitched must be tight (spec 2.1).
// Before each launch an op checks:
//
//   * the dtype, from the operand itself: a row's `dtype` constraint is a necessary condition on
//     the geometry, not a promise about the tensors, and an f32 operand read as bf16 is garbage.
//   * the row pitch: r2d_rows_pitch() returns elements, or -1 (RAD_E_STRIDE) for a strided inner
//     axis.
//   * the row count, from the operand, never the `M` parameter: M is ranged, so the args hold the
//     band's upper bound (libref/ref_ops.h).
/* bf16 is the only activation width these kernels read. */
static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}

/* Opaque bytes: KV tier traffic, whose contents are whatever the attention kernel wrote. */
static inline int dt_u8(const RadTensor* t) {
    return (t && (t->dtype == RAD_U8 || t->dtype == RAD_I8)) ? RAD_OK : RAD_E_DTYPE;
}

#define R2D_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R2D_NO(_s); } while (0)

/* ------------------------------------------------------------------ embed_lookup */

enum { EL_TOK = 0, EL_WTE, EL_X };

extern "C" int r2d_rad_embed_lookup(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = r2d_opt(a, EL_TOK);
    const RadTensor* wte = r2d_opt(a, EL_WTE);
    const RadTensor* x   = r2d_opt(a, EL_X);
    if (!tok || !wte || !x) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_i32(tok));
    R2D_NEED(dt_bf16(wte));
    R2D_NEED(dt_bf16(x));
    if (!r2d_contig(tok) || !r2d_contig(wte)) return R2D_NO(RAD_E_STRIDE);

    const long long n_embd = r2d_geti_or(a, "n_embd", r2d_dim(wte, (int)wte->rank - 1));
    const long long n_vocab = r2d_geti_or(a, "n_vocab", r2d_dim(wte, (int)wte->rank - 2));
    const long long voff = r2d_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || voff < 0) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(wte) < n_vocab * n_embd) return R2D_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long x_ld = r2d_rows_pitch(x, n_embd, &M);
    if (x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || r2d_numel(tok) < M) return R2D_NO(RAD_E_SHAPE);

    const float mult = (float)r2d_getf(a, "mult", 1.0);
    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    return embed_lookup_bf16_emit(r2d_addr(tok), r2d_addr(wte), r2d_addr(x),
                                  (int)M, (int)n_embd, (int)n_vocab, (int)voff, (int)x_ld,
                                  mult, stream, ch) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ embed_lookup_q */

/* Operand 4, `ahead`, is not read: it carries upcoming prompt ids for a host reader that
 * prefetches table rows from a file, and a card reads its table in place. */
enum { ELQ_TOK = 0, ELQ_WTE, ELQ_SCALE, ELQ_X };

extern "C" int r2d_rad_embed_lookup_q(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = r2d_opt(a, ELQ_TOK);
    const RadTensor* wte = r2d_opt(a, ELQ_WTE);
    const RadTensor* sc  = r2d_opt(a, ELQ_SCALE);
    const RadTensor* x   = r2d_opt(a, ELQ_X);
    if (!tok || !wte || !x) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_i32(tok));
    R2D_NEED(dt_bf16(x));
    const bool q = wte->dtype == RAD_F8E4M3;
    if (!q && wte->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (sc && sc->dtype != RAD_BF16 && sc->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (sc && r2d_numel(sc) < 1) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_contig(tok) || !r2d_contig(wte) || (sc && !r2d_contig(sc)))
        return R2D_NO(RAD_E_STRIDE);

    const long long n_embd = r2d_geti_or(a, "n_embd", r2d_dim(wte, (int)wte->rank - 1));
    const long long n_vocab = r2d_geti_or(a, "n_vocab", r2d_dim(wte, (int)wte->rank - 2));
    const long long voff = r2d_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || voff < 0) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(wte) < n_vocab * n_embd) return R2D_NO(RAD_E_SHAPE);
    const bool sc_row = sc && r2d_numel(sc) >= n_vocab && n_vocab > 1;
    if (sc && !sc_row && r2d_numel(sc) != 1) return R2D_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long x_ld = r2d_rows_pitch(x, n_embd, &M);
    if (x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || r2d_numel(tok) < M) return R2D_NO(RAD_E_SHAPE);

    return embed_lookup_q_emit((const int32_t*)r2d_addr(tok), (const void*)r2d_addr(wte), q,
                               sc ? (const void*)r2d_addr(sc) : nullptr,
                               sc && sc->dtype == RAD_F32, sc_row, (uint16_t*)r2d_addr(x), M,
                               (int)n_embd, (int)n_vocab, (int)voff, x_ld, stream) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ gather_rows */

enum { GR_X = 0, GR_IDX, GR_Y };

extern "C" int r2d_rad_gather_rows(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r2d_opt(a, GR_X);
    const RadTensor* idx = r2d_opt(a, GR_IDX);
    const RadTensor* y   = r2d_opt(a, GR_Y);
    if (!x || !idx || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(x));
    R2D_NEED(dt_i32(idx));
    R2D_NEED(dt_bf16(y));
    if (!r2d_contig(idx)) return R2D_NO(RAD_E_STRIDE);

    const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, src = 0;
    const long long y_ld = r2d_rows_pitch(y, n, &M);
    const long long x_ld = r2d_rows_pitch(x, n, &src);
    if (y_ld < 0 || x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || src <= 0 || r2d_numel(idx) < M) return R2D_NO(RAD_E_SHAPE);

    const bool ch = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    return gather_rows_bf16_emit(r2d_addr(x), r2d_addr(idx), r2d_addr(y),
                                 (int)M, (int)n, (int)src, (int)x_ld, (int)y_ld,
                                 stream, ch) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ byte rows */
/* The u8 forms. `n` is a byte count, so r2d_rows_pitch's pitches are byte pitches. */
extern "C" int r2d_rad_gather_rows_u8(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r2d_opt(a, GR_X);
    const RadTensor* idx = r2d_opt(a, GR_IDX);
    const RadTensor* y   = r2d_opt(a, GR_Y);
    if (!x || !idx || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_u8(x));
    R2D_NEED(dt_i32(idx));
    R2D_NEED(dt_u8(y));
    if (!r2d_contig(idx)) return R2D_NO(RAD_E_STRIDE);

    const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, src = 0;
    const long long y_ld = r2d_rows_pitch(y, n, &M);
    const long long x_ld = r2d_rows_pitch(x, n, &src);
    if (y_ld < 0 || x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || src <= 0 || r2d_numel(idx) < M) return R2D_NO(RAD_E_SHAPE);

    return gather_rows_u8_emit(r2d_addr(x), r2d_addr(idx), r2d_addr(y),
                               (int)M, (int)n, (int)src, (int)x_ld, (int)y_ld,
                               stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* Operands (v, idx, x), x inout: rows the call does not name are left unchanged. */
enum { SR_V = 0, SR_IDX, SR_X };

extern "C" int r2d_rad_scatter_rows_u8(const RadArgs* a, RadStream stream) {
    const RadTensor* v   = r2d_opt(a, SR_V);
    const RadTensor* idx = r2d_opt(a, SR_IDX);
    const RadTensor* x   = r2d_opt(a, SR_X);
    if (!v || !idx || !x) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_u8(v));
    R2D_NEED(dt_i32(idx));
    R2D_NEED(dt_u8(x));
    if (!r2d_contig(idx)) return R2D_NO(RAD_E_STRIDE);

    const long long n = r2d_geti_or(a, "n", r2d_dim(v, (int)v->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, dst = 0;
    const long long v_ld = r2d_rows_pitch(v, n, &M);
    const long long x_ld = r2d_rows_pitch(x, n, &dst);
    if (v_ld < 0 || x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || dst <= 0 || r2d_numel(idx) < M) return R2D_NO(RAD_E_SHAPE);

    return scatter_rows_u8_emit(r2d_addr(v), r2d_addr(idx), r2d_addr(x),
                                (int)M, (int)n, (int)dst, (int)v_ld, (int)x_ld,
                                stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* The same copy for rows declared bf16 (e.g. an encoder's rows over a language model's
 * embeddings): a bf16 row of n is 2n bytes. */
extern "C" int r2d_rad_scatter_rows_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor* v   = r2d_opt(a, SR_V);
    const RadTensor* idx = r2d_opt(a, SR_IDX);
    const RadTensor* x   = r2d_opt(a, SR_X);
    if (!v || !idx || !x) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(v));
    R2D_NEED(dt_i32(idx));
    R2D_NEED(dt_bf16(x));
    if (!r2d_contig(idx)) return R2D_NO(RAD_E_STRIDE);

    const long long n = r2d_geti_or(a, "n", r2d_dim(v, (int)v->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, dst = 0;
    const long long v_ld = r2d_rows_pitch(v, n, &M);
    const long long x_ld = r2d_rows_pitch(x, n, &dst);
    if (v_ld < 0 || x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || dst <= 0 || r2d_numel(idx) < M) return R2D_NO(RAD_E_SHAPE);

    return scatter_rows_u8_emit(r2d_addr(v), r2d_addr(idx), r2d_addr(x),
                                (int)M, (int)(2 * n), (int)dst, (int)(2 * v_ld), (int)(2 * x_ld),
                                stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r2d_rad_softmax2(const RadArgs* a, RadStream stream) {
    return launch_softmax2_f32(a, stream);
}

/* ------------------------------------------------------------------ cast (bf16 -> bf16) */
/* A strided row copy, which is what `cast` reduces to when both ends are the same dtype. A
 * drafter conditioned on the trunk's intermediate hidden states must copy rows out of the residual
 * stream before the next layer overwrites them, and ref's host implementation is refused in a
 * serve. libr2d's 2D copy takes byte pitches, so taps can land side by side as column slices of
 * one [T, 5 * n_embd] row. */
enum { CS_X = 0, CS_Y };

extern "C" int r2d_rad_cast(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, CS_X);
    const RadTensor* y = r2d_opt(a, CS_Y);
    if (!x || !y) return R2D_NO(RAD_E_INVAL);
    /* A copy at the dtype both sides share: bf16, or f32 (a latent kept aside and put back). */
    if (x->dtype != y->dtype || (x->dtype != RAD_BF16 && x->dtype != RAD_F32))
        return R2D_NO(RAD_E_DTYPE);
    const long long es = x->dtype == RAD_F32 ? 4 : 2;

    long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    long long y_ld = r2d_rows_pitch(y, n, &M);
    long long x_ld = r2d_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) {
        const RadTensor* t = y_ld < 0 ? y : x;
        const long long w = (t->rank >= 1 && t->rank <= RAD_MAX_RANK) ? t->shape[t->rank - 1] : 0;
        if (w <= 0 || n % w) return R2D_NO(RAD_E_STRIDE);
        auto inner = [&](const RadTensor* u, long long* rows) -> long long {
            if (!u || u->rank < 1 || u->rank > RAD_MAX_RANK) return -1;
            const long long nel = rad_tensor_numel(u);
            if (nel <= 0 || nel % w) return -1;
            *rows = nel / w;
            if (rad_tensor_is_contiguous(u)) return w;
            if (u->rank < 2 || u->shape[u->rank - 1] != w || u->stride[u->rank - 1] != 1) return -1;
            const long long pitch = u->stride[u->rank - 2];
            if (pitch < w) return -1;
            long long acc = pitch;
            for (int i = (int)u->rank - 3; i >= 0; --i) {
                if (u->shape[i + 1] <= 0) return -1;
                acc *= u->shape[i + 1];
                if (u->stride[i] < 0) return -1;
                if (u->shape[i] != 1 && u->stride[i] != acc) return -1;
            }
            return pitch;
        };
        y_ld = inner(y, &M);
        x_ld = inner(x, &Mx);
        if (y_ld < 0 || x_ld < 0) return R2D_NO(RAD_E_STRIDE);
        n = w;
    }
    /* The row count is the destination's: a tap's destination is sized for the step's ceiling
     * while the source holds the live rows, so the source need only have at least as many. */
    if (M <= 0 || Mx < M) return R2D_NO(RAD_E_SHAPE);

    return r2d_p2p_copy2d(r2d_addr(y), r2d_addr(x), y_ld * es, x_ld * es, n * es, M,
                          (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ rmsnorm */

enum { RN_X = 0, RN_W, RN_Y };

/* The norm over f32 rows into bf16 (a video decoder's f32 residual stream), at the bf16 form's
 * width so the two fold a row's sum of squares alike. */
static int rmsnorm_x_f32(const float* x, const void* w, uint16_t* y, int M, int n, float eps,
                         float wadd, float mult, int w_f32, int x_ld, int y_ld, RadStream stream) {
    const int thr = r2d_act_threads(M, n);
#define R2D_RNF_T(wf, T)                                                                        \
    hipLaunchKernelGGL((rmsnorm_kernel<wf, T, float>), dim3((uint32_t)M), dim3(T), 0,          \
                       (hipStream_t)stream, x, w, y, (uint32_t)n, eps, wadd, mult,              \
                       (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M)
#define R2D_RNF(wf)                                                                             \
    do { if (thr == 1024)     R2D_RNF_T(wf, 1024);                                              \
         else if (thr == 512) R2D_RNF_T(wf, 512);                                               \
         else                 R2D_RNF_T(wf, 256); } while (0)
    if (w_f32) R2D_RNF(true);
    else       R2D_RNF(false);
#undef R2D_RNF
#undef R2D_RNF_T
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r2d_rad_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, RN_X);
    const RadTensor* w = r2d_opt(a, RN_W);
    const RadTensor* y = r2d_opt(a, RN_Y);
    if (!x || !y) return R2D_NO(RAD_E_INVAL);
    /* The row bf16, or f32 (read as it is); the output bf16. */
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    R2D_NEED(dt_bf16(y));
    const bool x_f32 = x->dtype == RAD_F32;
    /* An absent gain is one (Gemma 4's value norm, its multimodal embedder's pre-projection norm).
     * `wadd` without a gain is refused. */
    if (!w) {
        if (x_f32) return R2D_NO(RAD_E_DTYPE);
        const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
        if (n <= 0) return R2D_NO(RAD_E_SHAPE);
        if (r2d_getf(a, "wadd", 0.0) != 0.0) return R2D_NO(RAD_E_INVAL);
        long long M = 0, My = 0;
        const long long x_ld = r2d_rows_pitch(x, n, &M);
        const long long y_ld = r2d_rows_pitch(y, n, &My);
        if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
        if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);
        return rmsnorm_mult_launch(r2d_addr(x), 0, r2d_addr(y), (int)M, (int)n,
                                (float)r2d_getf(a, "eps", 1e-6), 0.0f,
                                (float)r2d_getf(a, "mult", 1.0), 0, (int)x_ld, (int)y_ld,
                                (long)(uintptr_t)s, r2d_geti_or(a, "chain", 0) != 0) == 0
                   ? RAD_OK : RAD_E_DEVICE;
    }
    if (!r2d_contig(w)) return R2D_NO(RAD_E_STRIDE);
    /* The gain may be f32 (as plugins declare norm gains) or bf16; its width is read off the
     * operand rather than assumed. */
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    const int w_f32 = w->dtype == RAD_F32;

    const long long n = r2d_geti_or(a, "n", r2d_dim(w, (int)w->rank - 1));
    if (n <= 0 || r2d_numel(w) < n) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    const long long y_ld = r2d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);

    const float eps  = (float)r2d_getf(a, "eps", 1e-6);
    const float wadd = (float)r2d_getf(a, "wadd", 0.0);
    if (x_f32)
        return rmsnorm_x_f32((const float*)x->data, w->data, (uint16_t*)y->data, (int)M, (int)n,
                             eps, wadd, (float)r2d_getf(a, "mult", 1.0), w_f32, (int)x_ld,
                             (int)y_ld, s);
    return rmsnorm_mult_launch(r2d_addr(x), r2d_addr(w), r2d_addr(y), (int)M, (int)n, eps, wadd,
                            (float)r2d_getf(a, "mult", 1.0),
                            w_f32, (int)x_ld, (int)y_ld, (long)(uintptr_t)s,
                            r2d_geti_or(a, "chain", 0) != 0) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ add_rmsnorm */

enum { AN_X = 0, AN_A, AN_W, AN_Y };

extern "C" int r2d_rad_add_rmsnorm(const RadArgs* a, RadStream s) {
    int emit_rc = RAD_OK;
    const RadTensor* x  = r2d_opt(a, AN_X);
    const RadTensor* ad = r2d_opt(a, AN_A);
    const RadTensor* w  = r2d_opt(a, AN_W);
    const RadTensor* y  = r2d_opt(a, AN_Y);
    if (!x || !ad || !w || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(x));
    R2D_NEED(dt_bf16(ad));
    R2D_NEED(dt_bf16(y));
    if (!r2d_contig(w)) return R2D_NO(RAD_E_STRIDE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    const bool w_f32 = w->dtype == RAD_F32;
    const long long n = r2d_geti_or(a, "n", r2d_dim(w, (int)w->rank - 1));
    if (n <= 0 || r2d_numel(w) < n) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    const long long a_ld = r2d_rows_pitch(ad, n, &Ma);
    const long long y_ld = r2d_rows_pitch(y, n, &My);
    if (x_ld < 0 || a_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || My < M) return R2D_NO(RAD_E_SHAPE);
    const float eps  = (float)r2d_getf(a, "eps", 1e-6);
    const float wadd = (float)r2d_getf(a, "wadd", 0.0);
    const float mult = (float)r2d_getf(a, "mult", 1.0);
    /* rmsnorm's width, from the same table (see r2d_rmsnorm_mult_bf16) */
    const int thr = r2d_act_threads((int)M, (int)n);
    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
#define R2D_AN_T(wf, T)                                                                         \
    emit_rc = ch                                                                                \
        ? R2D_EMIT(s, (r2d_r4dchain_add_rmsnorm<wf, T>),                                            \
                   dim3(r2d_cliff_rows((uint32_t)M, 1, T / kWave)), dim3(T), 0,                  \
                   (uint16_t*)r2d_wp(x), (const uint16_t*)r2d_p(ad), r2d_p(w),                  \
                   (uint16_t*)r2d_wp(y), (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld,           \
                   (uint32_t)a_ld, (uint32_t)y_ld, (uint32_t)M)                                 \
        : R2D_EMIT(s, (add_rmsnorm_kernel<wf, T>),                                              \
                   dim3(r2d_cliff_rows((uint32_t)M, 1, T / kWave)), dim3(T), 0,                  \
                   (uint16_t*)r2d_wp(x), (const uint16_t*)r2d_p(ad), r2d_p(w),                  \
                   (uint16_t*)r2d_wp(y), (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld,           \
                   (uint32_t)a_ld, (uint32_t)y_ld, (uint32_t)M)
#define R2D_AN(wf)                                                                              \
    do { if (thr == 1024)     R2D_AN_T(wf, 1024);                                               \
         else if (thr == 512) R2D_AN_T(wf, 512);                                                \
         else                 R2D_AN_T(wf, 256); } while (0)
    if (w_f32) R2D_AN(true);
    else       R2D_AN(false);
#undef R2D_AN
#undef R2D_AN_T
    return emit_rc;
}

/* ------------------------------------------------------------------ rmsnorm_p */

extern "C" int r2d_rad_rmsnorm_p(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, 0);
    const RadTensor* y = r2d_opt(a, 1);
    if (!x || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(x));
    R2D_NEED(dt_bf16(y));

    const long long n = r2d_geti_or(a, "n", r2d_dim(x, (int)x->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    const long long y_ld = r2d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);

    const float eps = (float)r2d_getf(a, "eps", 1e-6);
    const int rc = r2d_rmsnorm_p_bf16(r2d_addr(x), r2d_addr(y), (int)M, (int)n, eps,
                                      (int)x_ld, (int)y_ld, (long)(uintptr_t)s);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ add / mul */

enum { BI_A = 0, BI_B, BI_Y };

/* Both rows of each op share this: every operand bf16, or (add_f32) every operand f32. */
static int binary(const RadArgs* a, int mul, RadStream s) {
    R2dChainScope r2d_chs_(r2d_chain_small(a, 64));   /* r2d_chain.h */
    const RadTensor* A = r2d_opt(a, BI_A);
    const RadTensor* B = r2d_opt(a, BI_B);
    const RadTensor* Y = r2d_opt(a, BI_Y);
    if (!A || !B || !Y) return R2D_NO(RAD_E_INVAL);
    const bool f32 = Y->dtype == RAD_F32;
    const uint32_t dt = f32 ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16;
    const bool b16 = !mul && f32 && B->dtype == RAD_BF16;
    if (A->dtype != dt || (B->dtype != dt && !b16) || Y->dtype != dt) return R2D_NO(RAD_E_DTYPE);
    /* `div` is add's alone (mul's schema has none); 0 and non-finite values are refused, as libref
     * refuses them. */
    const double div = mul ? 1.0 : r2d_getf(a, "div", 1.0);
    if (!(div != 0.0) || !std::isfinite(div)) return R2D_NO(RAD_E_INVAL);

    const long long n = r2d_geti_or(a, "n", r2d_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0;
    const long long y_ld = r2d_rows_pitch(Y, n, &M);
    const long long a_ld = r2d_rows_pitch(A, n, &Ma);
    if (y_ld < 0 || a_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M) return R2D_NO(RAD_E_SHAPE);

    /* The one broadcast rule: exactly n elements against M rows broadcasts along rows (pitch 0).
     * Anything between n and M*n is a shape bug and is refused. */
    long long b_ld = 0;
    if (r2d_numel(B) == n && M > 1) {
        if (!r2d_contig(B)) return R2D_NO(RAD_E_STRIDE);
    } else {
        long long Mb = 0;
        b_ld = r2d_rows_pitch(B, n, &Mb);
        if (b_ld < 0) return R2D_NO(RAD_E_STRIDE);
        if (Mb < M) return R2D_NO(RAD_E_SHAPE);
        if (b_ld == 0) return R2D_NO(RAD_E_STRIDE);   /* 0 means broadcast; a real pitch cannot be 0 */
    }

    if (f32) {
        const uint64_t total = (uint64_t)M * (uint64_t)n;
        const uint64_t blocks = std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u);
        if (b16)
            hipLaunchKernelGGL((binary_f32_kernel<uint16_t>), dim3((uint32_t)blocks),
                               dim3(kThreads), 0, (hipStream_t)s, (const float*)A->data,
                               (const uint16_t*)B->data, (float*)Y->data, (uint32_t)n,
                               (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, mul, 1u,
                               (float)div, total);
        else
            hipLaunchKernelGGL((binary_f32_kernel<float>), dim3((uint32_t)blocks),
                               dim3(kThreads), 0, (hipStream_t)s, (const float*)A->data,
                               (const float*)B->data, (float*)Y->data, (uint32_t)n,
                               (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, mul, 1u,
                               (float)div, total);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (div != 1.0) {
        hipLaunchKernelGGL((r2d_chain_flag() ? binary_kernel<r4dchain> : binary_kernel<R2dUnchained>), dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)s,
                           (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                           (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, mul, 1u,
                           (float)div);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    return r2d_binary_bf16(r2d_addr(A), r2d_addr(B), r2d_addr(Y), (int)M, (int)n, mul,
                           (int)a_ld, (int)b_ld, (int)y_ld,
                           (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r2d_rad_add(const RadArgs* a, RadStream s) { return binary(a, 0, s); }
extern "C" int r2d_rad_mul(const RadArgs* a, RadStream s) { return binary(a, 1, s); }

/* mul_weight: y = x * w, `w` a bf16 weight of one element (pitch -1, a scalar) or one row (pitch
 * 0, broadcast down the rows). The f32 row (mul_weight_f32) writes an f32 `y` from a bf16 or f32
 * `x`; the bf16 row a bf16 `y` from a bf16 `x`. */
extern "C" int r2d_rad_mul_weight(const RadArgs* a, RadStream s) {
    const RadTensor* X = r2d_opt(a, 0);
    const RadTensor* W = r2d_opt(a, 1);
    const RadTensor* Y = r2d_opt(a, 2);
    if (!X || !W || !Y) return R2D_NO(RAD_E_INVAL);
    const bool y_f32 = Y->dtype == RAD_F32;
    if (y_f32 ? (X->dtype != RAD_BF16 && X->dtype != RAD_F32) : X->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    /* The weight bf16 or f32 (a layer scale a model keeps f32; libref reads either). */
    if (W->dtype != RAD_BF16 && W->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (!y_f32 && Y->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    const long long n = r2d_geti_or(a, "n", r2d_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = r2d_rows_pitch(Y, n, &M);
    const long long x_ld = r2d_rows_pitch(X, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mx < M) return R2D_NO(RAD_E_SHAPE);
    long long w_ld;
    if (r2d_numel(W) == 1) w_ld = -1;
    else if (r2d_numel(W) == n && r2d_contig(W)) w_ld = 0;
    else return R2D_NO(RAD_E_SHAPE);
    if (y_f32) {
        const uint64_t total = (uint64_t)M * (uint64_t)n;
        const dim3 grid((uint32_t)std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u));
        const uint32_t ws = w_ld < 0 ? 0u : 1u;
        const bool xf = X->dtype == RAD_F32, wf = W->dtype == RAD_F32;
#define R2D_MWF(TX, TW)                                                                          \
        hipLaunchKernelGGL((mul_weight_f32_kernel<TX, TW>), grid, dim3(kThreads), 0,             \
                           (hipStream_t)s, (const TX*)X->data, (const TW*)W->data,               \
                           (float*)Y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, ws,     \
                           total)
        if (xf && wf)      R2D_MWF(float, float);
        else if (xf)       R2D_MWF(float, uint16_t);
        else if (wf)       R2D_MWF(uint16_t, float);
        else               R2D_MWF(uint16_t, uint16_t);
#undef R2D_MWF
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (W->dtype == RAD_F32) {
        hipLaunchKernelGGL(mul_wf32_kernel, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)s,
                           (const uint16_t*)X->data, (const float*)W->data, (uint16_t*)Y->data,
                           (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, w_ld < 0 ? 0u : 1u);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    return r2d_binary_bf16(r2d_addr(X), r2d_addr(W), r2d_addr(Y), (int)M, (int)n, 1,
                           (int)x_ld, (int)w_ld, (int)y_ld,
                           (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ sigmoid */

extern "C" int r2d_rad_sigmoid(const RadArgs* a, RadStream s) {
    R2dChainScope r2d_chs_(r2d_chain_small(a, 64));   /* r2d_chain.h */
    const RadTensor* x = r2d_opt(a, 0);
    const RadTensor* y = r2d_opt(a, 1);
    if (!x || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(x));
    R2D_NEED(dt_bf16(y));

    /* Row-wise with a pitch: the input is usually a column slice (the gate half of an interleaved
     * [tokens, heads, 2*head_dim] projection, `n` wide inside a stride of 2n). */
    const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    const long long y_ld = r2d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);

    return r2d_sigmoid_bf16(r2d_addr(x), r2d_addr(y), (int)M, (int)n, (int)x_ld, (int)y_ld,
                            (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ fill */

extern "C" int r2d_rad_fill(const RadArgs* a, RadStream s) {
    const RadTensor* y = r2d_opt(a, 0);
    if (!y) return R2D_NO(RAD_E_INVAL);
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long y_ld = r2d_rows_pitch(y, n, &M);
    if (y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0) return R2D_NO(RAD_E_SHAPE);
    const double v = r2d_getf(a, "value", 0.0);
    const int e = (y->dtype == RAD_F32 ? r2d_fill_f32 : r2d_fill_bf16)(
        r2d_addr(y), (int)M, (int)n, (int)y_ld, (float)v, (long)(uintptr_t)s);
    return e == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ logit_softcap */

extern "C" int r2d_rad_logit_softcap(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, 0);
    const RadTensor* y = r2d_opt(a, 1);
    if (!x || !y) return R2D_NO(RAD_E_INVAL);
    /* Two legs: bf16 logits, or f32 logits as the gemm hands the sampler. */
    const bool leg_bf16 = (x->dtype == RAD_BF16) && (y->dtype == RAD_BF16);
    const bool leg_f32  = (x->dtype == RAD_F32)  && (y->dtype == RAD_F32);
    if (!leg_bf16 && !leg_f32) return R2D_NO(RAD_E_DTYPE);

    /* Gemma 4 issues cap 30.0; the default serves direct calls. A zero cap would divide by zero
     * in every lane. */
    const float cap = (float)r2d_getf(a, "cap", 30.0);
    if (!(cap > 0.0f)) return R2D_NO(RAD_E_INVAL);

    /* Row-wise with a pitch, as sigmoid. */
    const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    const long long y_ld = r2d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);

    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const int rc = leg_bf16
        ? logit_softcap_bf16_emit(r2d_addr(x), r2d_addr(y), (int)M, (int)n, cap,
                                  (int)x_ld, (int)y_ld, (long)(uintptr_t)s, ch)
        : logit_softcap_f32_emit(r2d_addr(x), r2d_addr(y), (int)M, (int)n, cap,
                                 (int)x_ld, (int)y_ld, (long)(uintptr_t)s, ch);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ scale */

extern "C" int r2d_rad_scale(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, 0);
    const RadTensor* sc = r2d_opt(a, 1);
    const RadTensor* y = r2d_opt(a, 2);
    if (!x || !sc || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(x));
    R2D_NEED(dt_bf16(y));

    /* `s` is a [1] weight, f32 or bf16. An empty scalar is a shape error, not a zero. It is read
     * on the device, once per block, to avoid a device-to-host sync on the step path. */
    if (sc->dtype != RAD_F32 && sc->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (r2d_numel(sc) < 1) return R2D_NO(RAD_E_SHAPE);

    /* Row-wise with a pitch, as sigmoid. */
    const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &M);
    const long long y_ld = r2d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);

    return r2d_scale_bf16(r2d_addr(x), r2d_addr(sc), sc->dtype, r2d_addr(y), (int)M, (int)n,
                          (int)x_ld, (int)y_ld,
                          (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ silu_mul */

extern "C" int r2d_rad_silu_mul(const RadArgs* a, RadStream s) {
    const RadTensor* gu = r2d_opt(a, 0);
    const RadTensor* y  = r2d_opt(a, 1);
    if (!gu || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(gu));
    R2D_NEED(dt_bf16(y));

    const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0;
    const long long y_ld  = r2d_rows_pitch(y, n, &M);
    const long long gu_ld = r2d_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mg < M) return R2D_NO(RAD_E_SHAPE);

    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    return silu_mul_bf16_impl(r2d_addr(gu), r2d_addr(y), (int)M, (int)n, (int)gu_ld, (int)y_ld,
                              (long)(uintptr_t)s, chain) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ gelu_mul */

extern "C" int r2d_rad_gelu_mul(const RadArgs* a, RadStream s) {
    const RadTensor* gu = r2d_opt(a, 0);
    const RadTensor* y  = r2d_opt(a, 1);
    if (!gu || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(gu));
    R2D_NEED(dt_bf16(y));

    const long long n = r2d_geti_or(a, "n", r2d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0;
    const long long y_ld  = r2d_rows_pitch(y, n, &M);
    const long long gu_ld = r2d_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mg < M) return R2D_NO(RAD_E_SHAPE);

    const int rc = r2d_gelu_mul_bf16(r2d_addr(gu), r2d_addr(y), (int)M, (int)n, (int)gu_ld, (int)y_ld,
                                     (long)(uintptr_t)s);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ rope */

__global__ __launch_bounds__(256) void encoder_rope_f32_kernel(
    float* x, const int* positions, int heads, int pitch, float theta, float scale) {
    const int r = blockIdx.x;
    for (int k = threadIdx.x; k < heads * 32; k += 256) {
        const int h = k / 32, j = k % 32;
        float* row = x + (size_t)r * pitch + h * 64;
        const float angle = positions[r] / scale / powf(theta, (2.0f * j) / 64.0f);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float a = row[j], b = row[j + 32];
        row[j] = a * cs - b * sn; row[j + 32] = a * sn + b * cs;
    }
}

static int encoder_rope_f32(const RadArgs* a, RadStream s) {
    const auto *x = r2d_opt(a, 0), *p = r2d_opt(a, 1);
    if (!x || !p || x->dtype != RAD_F32 || p->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    const long long nh = r2d_geti_or(a, "n_head", 0), nk = r2d_geti_or(a, "n_head_kv", 0);
    const char* mode = r2d_gets(a, "mode");
    if (r2d_geti_or(a, "head_dim", 0) != 64 || r2d_geti_or(a, "rotary_dim", 64) != 64 ||
        nh < 1 || nh > 64 || nk != nh || !mode || std::strcmp(mode, "neox") || p->rank != 1 ||
        r2d_gets(a, "sections") || r2d_getf(a, "yarn_factor", 0) != 0 ||
        r2d_getf(a, "llama3_factor", 0) != 0) return R2D_NO(RAD_E_UNSUPPORTED);
    long long rx = 0;
    const auto xp = r2d_rows_pitch(x, 3 * nh * 64, &rx), rows = r2d_numel(p);
    if (xp < 0 || !r2d_contig(p)) return R2D_NO(RAD_E_STRIDE);
    const float theta = r2d_getf(a, "theta", 10000), scale = r2d_getf(a, "scale", 1);
    if (rows < 1 || rows > 65535 || rx < rows || xp > 0x7fffffffll || !(theta > 0) || !(scale > 0))
        return R2D_NO(RAD_E_SHAPE);
    hipLaunchKernelGGL(encoder_rope_f32_kernel, dim3((unsigned)rows), dim3(256), 0, (hipStream_t)s,
        (float*)x->data, (const int*)p->data, (int)(nh + nk), (int)xp, theta, scale);
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

enum { RP_QKV = 0, RP_POS };

extern "C" int r2d_rad_rope(const RadArgs* a, RadStream s) {
    const RadTensor* qkv = r2d_opt(a, RP_QKV);
    const RadTensor* pos = r2d_opt(a, RP_POS);
    if (!qkv || !pos) return R2D_NO(RAD_E_INVAL);
    // ERNIE-5.5's rotated tail (rotary_offset) and inverse rotation: only 0 and 0 are here.
    if (r2d_geti_or(a, "rotary_offset", 0) != 0 || r2d_geti_or(a, "inverse", 0) != 0)
        return R2D_NO(RAD_E_UNSUPPORTED);
    if (qkv->dtype == RAD_F32) return encoder_rope_f32(a, s);
    R2D_NEED(dt_bf16(qkv));
    R2D_NEED(dt_i32(pos));
    /* A component list is read at its own pitch: a [C, M] view of a [C, P] buffer (a tower's
     * per-pass rope positions) is row-contiguous with a leading stride wider than M. */
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1)
        return R2D_NO(RAD_E_STRIDE);

    const long long head_dim  = r2d_geti_or(a, "head_dim", 0);
    const long long n_head    = r2d_geti_or(a, "n_head", 0);
    const long long n_head_kv = r2d_geti_or(a, "n_head_kv", 0);
    const long long rot       = r2d_geti_or(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0) return R2D_NO(RAD_E_SHAPE);
    if (rot <= 0 || rot > head_dim || (rot & 1)) return R2D_NO(RAD_E_SHAPE);

    /* `ladder`: `rotary` (default) measures the base ladder in `rot`; `head` in `head_dim` (the
     * proportional variant). */
    const char* lad = r2d_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = head_dim;
        else if (std::strcmp(lad, "rotary")) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    /* `head` is HF's proportional RoPE: the rotation spans the whole head (pair i is
     * (i, i + head_dim/2)) and only the first rotary_dim/2 frequencies are non-zero. Pairing
     * (i, i + rot/2) instead turns the wrong channels (Gemma 4's global layers, 128 of 512) and
     * degrades long-range attention. */

    /* The mode sets how many components a position has. With [M] positions, mrope and imrope are
     * neox. With [C, M] positions and `sections`, each frequency reads its section's component
     * (docs/OPS.md, `rope`). */
    const char* mode = r2d_gets(a, "mode");
    int gptj = 0, mc = 0;
    if (mode) {
        if (!std::strcmp(mode, "gptj")) gptj = 1;
        else if (!std::strcmp(mode, "mrope")) mc = 2;
        else if (!std::strcmp(mode, "imrope")) mc = 3;
        else if (!std::strcmp(mode, "imrope_gptj")) { mc = 3; gptj = 1; }
        else if (!std::strcmp(mode, "axial")) mc = 4;
        else if (std::strcmp(mode, "neox")) return R2D_NO(RAD_E_SCHEMA);
    }
    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = r2d_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const long x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return R2D_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }

    const long long row = (n_head + 2 * n_head_kv) * head_dim;
    long long M = 0;
    const long long pitch = r2d_rows_pitch(qkv, row, &M);
    if (pitch < 0) return R2D_NO(RAD_E_STRIDE);
    const bool multi = pos->rank >= 2;
    const long long Mp = multi ? pos->shape[1] : r2d_numel(pos);
    if (Mp <= 0 || M < Mp) return R2D_NO(RAD_E_SHAPE);
    int plane = 0;
    if (multi) {
        if (!mc || n_sec == 0) return R2D_NO(RAD_E_SHAPE);
        if (pos->shape[0] < (mc == 3 ? 3 : n_sec)) return R2D_NO(RAD_E_SHAPE);
        if (mc == 3 && n_sec != 3) return R2D_NO(RAD_E_SHAPE);
        if (mc != 3 && [&] { int t = 0; for (int c = 0; c < n_sec; ++c) t += sec[c];
                             return t != (int)(rot / 2); }())
            return R2D_NO(RAD_E_SHAPE);
        plane = (int)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }

    const float theta  = (float)r2d_getf(a, "theta", 10000.0);
    const float rscale = (float)r2d_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R2D_NO(RAD_E_INVAL);
    /* No model uses YaRN with the axial vision rotary or a linear position divide. */
    if (yarn.factor != 0.0f && (mc == 4 || rscale != 1.0f)) return R2D_NO(RAD_E_UNSUPPORTED);
    /* Llama 3's scaling: one-component positions only, and never beside YaRN (libref refuses
     * both alike). */
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f))
        return R2D_NO(RAD_E_INVAL);
    if (l3.factor != 0.0f && (mc == 4 || multi)) return R2D_NO(RAD_E_UNSUPPORTED);
    /* The Q and K heads rotate; the trailing V heads do not. */
    long long rot_l = rot, nfreq = rot / 2;
    if (den == head_dim && rot < head_dim && !multi && !gptj && mc == 0) rot_l = head_dim;
    return rope_launch(r2d_addr(qkv), r2d_addr(pos), (int)Mp, (int)head_dim,
                       (int)(n_head + n_head_kv), (int)rot_l, (int)den, gptj, theta, rscale,
                       (int)pitch, mc, sec, n_sec, plane, yarn, (long)(uintptr_t)s,
                       (int)nfreq, l3) == 0
        ? RAD_OK
        : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ kv_store */

enum { KS_K = 0, KS_V, KS_SLOT, KS_CACHE };

/* Geometry shared by both stores, which differ only in the cache dtype, so the paged-layout check
 * exists once. */
struct KvStoreGeom {
    const RadTensor *k, *v, *sm, *kv;
    long long head_dim, block_size, kv_heads, n_blocks, k_ld, v_ld, T;
};

/* A token's row in a (block, head) page is head_dim * row_per_hd16 / 16 + row_extra elements
 * (row_extra 4: the int8 cache's two f16 scales). */
static int kv_store_geom(const RadArgs* a, KvStoreGeom* g, long long row_per_hd16 = 32,
                         long long row_extra = 0) {
    g->k  = r2d_opt(a, KS_K);
    g->v  = r2d_opt(a, KS_V);
    g->sm = r2d_opt(a, KS_SLOT);
    g->kv = r2d_opt(a, KS_CACHE);
    if (!g->k || !g->v || !g->sm || !g->kv) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(g->k));
    R2D_NEED(dt_bf16(g->v));
    R2D_NEED(dt_i32(g->sm));
    if (!r2d_contig(g->sm) || !r2d_contig(g->kv)) return R2D_NO(RAD_E_STRIDE);

    g->head_dim   = r2d_geti_or(a, "head_dim", r2d_dim(g->k, (int)g->k->rank - 1));
    g->block_size = r2d_geti_or(a, "block_size", 0);
    g->kv_heads   = r2d_geti_or(a, "n_head_kv", g->kv->rank == 4 ? g->kv->shape[1] : 0);
    if (g->head_dim <= 0 || g->block_size <= 0 || g->kv_heads <= 0) return R2D_NO(RAD_E_SHAPE);
    /* The shared paged layout is [n_blocks, kv_heads, block_size, 2*head_dim]; refuse a cache that
     * disagrees. */
    if (g->kv->rank != 4) return R2D_NO(RAD_E_SHAPE);
    if (g->kv->shape[1] != g->kv_heads || g->kv->shape[2] != g->block_size ||
        (row_per_hd16 >= 0 && g->kv->shape[3] != g->head_dim * row_per_hd16 / 16 + row_extra))
        return R2D_NO(RAD_E_SHAPE);
    g->n_blocks = g->kv->shape[0];

    const long long lane = g->kv_heads * g->head_dim;
    long long M = 0, Mv = 0;
    g->k_ld = r2d_rows_pitch(g->k, lane, &M);
    g->v_ld = r2d_rows_pitch(g->v, lane, &Mv);
    if (g->k_ld < 0 || g->v_ld < 0) return R2D_NO(RAD_E_STRIDE);
    g->T = r2d_numel(g->sm);
    if (g->T <= 0 || M < g->T || Mv < g->T) return R2D_NO(RAD_E_SHAPE);
    return RAD_OK;
}

extern "C" int r2d_rad_kv_store(const RadArgs* a, RadStream s) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    R2D_NEED(dt_bf16(g.kv));

    return r2d_kv_store_bf16(r2d_addr(g.k), r2d_addr(g.v), r2d_addr(g.sm), r2d_addr(g.kv),
                             (int)g.T, (int)g.head_dim, (int)g.kv_heads, (int)g.block_size,
                             (int)g.n_blocks, (int)g.k_ld, (int)g.v_ld,
                             (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* The E4M3 store. `k_scale` and `v_scale` are the attention side's descales (one per sequence and
 * head there, a constant here); 1.0 is vLLM's default and the fp8kv kernels' assumption when the
 * descale operands are absent. */
extern "C" int r2d_rad_kv_store_fp8(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3) return R2D_NO(RAD_E_DTYPE);
    /* Four columns per thread, so a head must be whole groups. */
    if (g.head_dim % 4) return R2D_NO(RAD_E_SHAPE);

    const double ks = r2d_getf(a, "k_scale", 1.0);
    const double vs = r2d_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return R2D_NO(RAD_E_INVAL);

    return kv_store_fp8_emit(r2d_addr(g.k), r2d_addr(g.v), r2d_addr(g.sm), r2d_addr(g.kv),
                             (int)g.T, (int)g.head_dim, (int)g.kv_heads, (int)g.block_size,
                             (int)g.n_blocks, (int)g.k_ld, (int)g.v_ld,
                             (float)ks, (float)vs, stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* The fp8_v4 and k6_v4 stores: the cache's last extent is a token's row, 25 or 22 * head_dim / 16
 * bytes. */
static int kv_store_q4(const RadArgs* a, RadStream stream, int k6) {
    const long long r16 = k6 ? 22 : 25;
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, r16);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3) return R2D_NO(RAD_E_DTYPE);
    if (g.head_dim % 32) return R2D_NO(RAD_E_SHAPE);
    const double ks = r2d_getf(a, "k_scale", 1.0);
    const double vs = r2d_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return R2D_NO(RAD_E_INVAL);
    long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    if (k6)
        return R2D_EMIT(stream, kv_store_fp8v4_kernel<1>, dim3((uint32_t)g.T), dim3(kThreads), 0,
                        (const uint16_t*)r2d_addr(g.k), (const uint16_t*)r2d_addr(g.v),
                        (const int32_t*)r2d_addr(g.sm), (uint8_t*)r2d_addr(g.kv),
                        (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                        (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld, (float)(1.0 / ks),
                        (float)(1.0 / vs), (uint32_t)(g.head_dim * r16 / 16)) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
    return R2D_EMIT(stream, kv_store_fp8v4_kernel<0>, dim3((uint32_t)g.T), dim3(kThreads), 0,
                    (const uint16_t*)r2d_addr(g.k), (const uint16_t*)r2d_addr(g.v),
                    (const int32_t*)r2d_addr(g.sm), (uint8_t*)r2d_addr(g.kv),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld, (float)(1.0 / ks),
                    (float)(1.0 / vs), (uint32_t)(g.head_dim * r16 / 16)) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r2d_rad_kv_store_fp8v4(const RadArgs* a, RadStream stream) { return kv_store_q4(a, stream, 0); }
extern "C" int r2d_rad_kv_store_k6v4(const RadArgs* a, RadStream stream) { return kv_store_q4(a, stream, 1); }

static int kv_row_i8_geom(const RadArgs* a, const KvStoreGeom& g, KvRowI8* o) {
    const long long R = r2d_geti_or(a, "rope_dim", 0), L = 2 * g.head_dim - R;
    if (R <= 0 || (R & 1) || L <= 0 || L % (long long)kKvRowI8Block)
        return R2D_NO(RAD_E_SHAPE);
    if (g.kv_heads != 1) return R2D_NO(RAD_E_UNSUPPORTED);
    o->L = (uint32_t)L; o->R = (uint32_t)R; o->half = (uint32_t)g.head_dim;
    o->row_bytes = (uint32_t)(L + 4 * (L / kKvRowI8Block) + 2 * R);
    if (g.kv->shape[3] != o->row_bytes) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_aligned(g.kv->data, 16)) return R2D_NO(RAD_E_ALIGN);
    o->k_ld = (uint32_t)(g.k_ld ? g.k_ld : g.head_dim);
    o->v_ld = (uint32_t)(g.v_ld ? g.v_ld : g.head_dim);
    return RAD_OK;
}

static int kv_store_i8_row_emit(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, -1);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    KvRowI8 o{};
    const int grc = kv_row_i8_geom(a, g, &o);
    if (grc != RAD_OK) return grc;
    return R2D_EMIT(stream, kv_store_i8_row_kernel, dim3((uint32_t)g.T),
                    dim3(kv_row_i8_threads()), 0, (const uint16_t*)r2d_addr(g.k),
                    (const uint16_t*)r2d_addr(g.v), (const int32_t*)r2d_addr(g.sm),
                    (uint8_t*)r2d_addr(g.kv), (uint32_t)g.block_size, (uint32_t)g.n_blocks,
                    o) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}

/* The int8 store: the cache's last extent is a token's row, 2 * head_dim + 4 bytes, or -- X-07 --
 * the rotated int8 latent row when `rope_dim` is given. A workgroup is a head's dims rounded up to
 * whole waves. */
extern "C" int r2d_rad_kv_store_i8(const RadArgs* a, RadStream stream) {
    const long long rope_dim = r2d_geti_or(a, "rope_dim", 0);
    if (rope_dim < 0) return R2D_NO(RAD_E_SHAPE);
    if (rope_dim > 0) return kv_store_i8_row_emit(a, stream);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 32, 4);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    if (g.head_dim % 4 || g.head_dim > 1024) return R2D_NO(RAD_E_SHAPE);
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    const uint32_t thr = (uint32_t)((g.head_dim + 31) / 32 * 32);
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && g.T <= 64;
    return R2D_EMIT(stream, (chain ? r2d_r4dchain_kv_store_i8 : kv_store_i8_kernel),
                    dim3((uint32_t)g.T, (uint32_t)g.kv_heads), dim3(thr),
                    0, (const uint16_t*)r2d_addr(g.k), (const uint16_t*)r2d_addr(g.v),
                    (const int32_t*)r2d_addr(g.sm), (uint8_t*)r2d_addr(g.kv),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld) == RAD_OK ? RAD_OK
                                                                                    : RAD_E_DEVICE;
}


/* The store of a streamed group: kv_store's geometry and conversion (E4M3, or bf16 with no
 * descales), plus the residency map `res` (read, never written: residency is the resolve's) and the
 * host mirror `host`. Both are one block a row of the same byte pitch. State faults are guarded,
 * not refused (see kv_store_streamed_kernel). */
static int kv_store_streamed_i8(const RadArgs* a, RadStream stream);
static int kv_store_i4r_launch(const RadArgs* a, RadStream stream, bool streamed);
extern "C" int r2d_rad_kv_store_streamed(const RadArgs* a, RadStream stream) {
    const RadTensor* kvt = r2d_opt(a, 3);
    if (kvt && kvt->dtype == RAD_I8) return kv_store_streamed_i8(a, stream);
    if (kvt && (kvt->dtype == RAD_I4R || kvt->dtype == RAD_I6R))
        return kv_store_i4r_launch(a, stream, true);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3 && g.kv->dtype != RAD_BF16)
        return R2D_NO(RAD_E_UNSUPPORTED);
    /* Four columns per thread, so a head must be whole groups. */
    if (g.head_dim % 4) return R2D_NO(RAD_E_SHAPE);

    const RadTensor* res  = r2d_opt(a, 4);
    const RadTensor* host = r2d_opt(a, 5);
    const RadTensor* sb   = r2d_opt(a, 6);
    if (!res || !host) return R2D_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !r2d_contig(res)) return R2D_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !r2d_contig(host) || host->rank != 2)
        return R2D_NO(RAD_E_STRIDE);
    if (sb && sb->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (sb && !r2d_contig(sb)) return R2D_NO(RAD_E_STRIDE);

    const long long row    = g.kv_heads * g.block_size * 2 * g.head_dim *
                             (g.kv->dtype == RAD_BF16 ? 2 : 1);
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return R2D_NO(RAD_E_SHAPE);
    /* Both planes are dense rows of one block, so the same offset addresses the same element. */
    if (host->shape[1] != row || host->stride[0] != row) return R2D_NO(RAD_E_STRIDE);
    if (r2d_numel(res) < blocks) return R2D_NO(RAD_E_SHAPE);
    if (sb && r2d_numel(sb) < slots) return R2D_NO(RAD_E_SHAPE);

    const double ks = r2d_getf(a, "k_scale", 1.0);
    const double vs = r2d_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return R2D_NO(RAD_E_INVAL);

    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    const bool bf16 = g.kv->dtype == RAD_BF16;
    /* kv_store_bf16 stores the value itself, so a bf16 group uses no descales. */
    const float k_inv = bf16 ? 1.0f : (float)(1.0 / ks);
    const float v_inv = bf16 ? 1.0f : (float)(1.0 / vs);
    int32_t* const sbp = (int32_t*)(sb ? r2d_addr(sb) : 0);
    if (bf16)
        return R2D_EMIT(stream, kv_store_streamed_kernel<1>, dim3((uint32_t)g.T), dim3(kThreads),
                        0, (const uint16_t*)r2d_addr(g.k), (const uint16_t*)r2d_addr(g.v),
                        (const int32_t*)r2d_addr(g.sm), (uint8_t*)r2d_addr(g.kv),
                        (int32_t*)r2d_addr(res), (uint8_t*)r2d_addr(host), sbp,
                        (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                        (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld, (uint32_t)v_ld,
                        k_inv, v_inv) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
    return R2D_EMIT(stream, kv_store_streamed_kernel<0>, dim3((uint32_t)g.T), dim3(kThreads), 0,
                    (const uint16_t*)r2d_addr(g.k), (const uint16_t*)r2d_addr(g.v),
                    (const int32_t*)r2d_addr(g.sm), (uint8_t*)r2d_addr(g.kv),
                    (int32_t*)r2d_addr(res), (uint8_t*)r2d_addr(host), sbp,
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld, (uint32_t)v_ld,
                    k_inv, v_inv) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}

/* The same into the int8 cache: kv_store_i8's workgroup, a head's dims one a lane, and a row of
 * 2 * head_dim + 4 bytes in both planes. */
static int kv_store_streamed_i8(const RadArgs* a, RadStream stream) {
    const long long rope_dim = r2d_geti_or(a, "rope_dim", 0);
    if (rope_dim < 0) return R2D_NO(RAD_E_SHAPE);
    if (rope_dim > 0) {
        KvStoreGeom g{};
        const int rc = kv_store_geom(a, &g, -1);
        if (rc != RAD_OK) return rc;
        KvRowI8 o{};
        const int grc = kv_row_i8_geom(a, g, &o);
        if (grc != RAD_OK) return grc;
        const RadTensor* res  = r2d_opt(a, 4);
        const RadTensor* host = r2d_opt(a, 5);
        const RadTensor* sb   = r2d_opt(a, 6);
        if (!res || !host) return R2D_NO(RAD_E_INVAL);
        if (res->dtype != RAD_I32 || !r2d_contig(res)) return R2D_NO(RAD_E_STRIDE);
        if (host->dtype != RAD_U8 || !r2d_contig(host) || host->rank != 2)
            return R2D_NO(RAD_E_STRIDE);
        if (!r2d_aligned(host->data, 16)) return R2D_NO(RAD_E_ALIGN);
        if (sb && sb->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
        if (sb && !r2d_contig(sb)) return R2D_NO(RAD_E_STRIDE);
        const long long row    = g.block_size * o.row_bytes;
        const long long blocks = host->shape[0], slots = g.kv->shape[0];
        if (blocks <= 0 || slots <= 0 || row <= 0) return R2D_NO(RAD_E_SHAPE);
        if (host->shape[1] != row || host->stride[0] != row) return R2D_NO(RAD_E_STRIDE);
        if (r2d_numel(res) < blocks) return R2D_NO(RAD_E_SHAPE);
        if (sb && r2d_numel(sb) < slots) return R2D_NO(RAD_E_SHAPE);
        return R2D_EMIT(stream, kv_store_streamed_i8_row_kernel, dim3((uint32_t)g.T),
                        dim3(kv_row_i8_threads()), 0, (const uint16_t*)r2d_addr(g.k),
                        (const uint16_t*)r2d_addr(g.v), (const int32_t*)r2d_addr(g.sm),
                        (uint8_t*)r2d_addr(g.kv), (int32_t*)r2d_addr(res),
                        (uint8_t*)r2d_addr(host), (int32_t*)(sb ? r2d_addr(sb) : 0),
                        (uint32_t)g.block_size, (uint32_t)blocks,
                        (uint32_t)slots, o) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
    }
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 32, 4);
    if (rc != RAD_OK) return rc;
    if (g.head_dim % 4 || g.head_dim > 1024) return R2D_NO(RAD_E_SHAPE);
    const RadTensor* res  = r2d_opt(a, 4);
    const RadTensor* host = r2d_opt(a, 5);
    const RadTensor* sb   = r2d_opt(a, 6);
    if (!res || !host) return R2D_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !r2d_contig(res)) return R2D_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !r2d_contig(host) || host->rank != 2)
        return R2D_NO(RAD_E_STRIDE);
    if (sb && sb->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (sb && !r2d_contig(sb)) return R2D_NO(RAD_E_STRIDE);
    const long long row    = g.kv_heads * g.block_size * (2 * g.head_dim + 4);
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return R2D_NO(RAD_E_SHAPE);
    if (host->shape[1] != row || host->stride[0] != row) return R2D_NO(RAD_E_STRIDE);
    if (r2d_numel(res) < blocks) return R2D_NO(RAD_E_SHAPE);
    if (sb && r2d_numel(sb) < slots) return R2D_NO(RAD_E_SHAPE);
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    return R2D_EMIT(stream, kv_store_streamed_i8_kernel, dim3((uint32_t)g.T, (uint32_t)g.kv_heads),
                    dim3((uint32_t)((g.head_dim + 31) / 32 * 32)), 0,
                    (const uint16_t*)r2d_addr(g.k), (const uint16_t*)r2d_addr(g.v),
                    (const int32_t*)r2d_addr(g.sm), (uint8_t*)r2d_addr(g.kv),
                    (int32_t*)r2d_addr(res), (uint8_t*)r2d_addr(host),
                    (int32_t*)(sb ? r2d_addr(sb) : 0),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld,
                    (uint32_t)v_ld) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}

/* The rotated int4 / int6 store, plain and streamed (abi/rad_kv_i4r.h): the cache's last extent is
 * rad_kvr_row_bytes (head_dim + 4, 1.5 * head_dim + 4); head_dim 64, 128 or 256. Two waves per
 * (token, head). */
static int kv_store_i4r_launch(const RadArgs* a, RadStream stream, bool streamed) {
    const RadTensor* kvt = r2d_opt(a, KS_CACHE);
    const int bits = kvt ? rad_kvr_bits(kvt->dtype) : 0;
    if (!bits) return R2D_NO(RAD_E_DTYPE);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 4 * bits, 4);   /* head_dim * bits / 4 + 4 */
    if (rc != RAD_OK) return rc;
    if (g.head_dim != 64 && g.head_dim != 128 && g.head_dim != 256) return R2D_NO(RAD_E_SHAPE);
    const RadTensor* res  = streamed ? r2d_opt(a, 4) : nullptr;
    const RadTensor* host = streamed ? r2d_opt(a, 5) : nullptr;
    const RadTensor* sb   = streamed ? r2d_opt(a, 6) : nullptr;
    long long blocks = g.n_blocks;
    const long long slots = g.kv->shape[0];
    if (streamed) {
        if (!res || !host) return R2D_NO(RAD_E_INVAL);
        if (res->dtype != RAD_I32 || !r2d_contig(res)) return R2D_NO(RAD_E_STRIDE);
        if (host->dtype != RAD_U8 || !r2d_contig(host) || host->rank != 2)
            return R2D_NO(RAD_E_STRIDE);
        if (sb && sb->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
        if (sb && !r2d_contig(sb)) return R2D_NO(RAD_E_STRIDE);
        const long long row = g.kv_heads * g.block_size * rad_kvr_row_bytes(g.head_dim, bits);
        blocks = host->shape[0];
        if (blocks <= 0 || slots <= 0 || row <= 0) return R2D_NO(RAD_E_SHAPE);
        if (host->shape[1] != row || host->stride[0] != row) return R2D_NO(RAD_E_STRIDE);
        if (r2d_numel(res) < blocks) return R2D_NO(RAD_E_SHAPE);
        if (sb && r2d_numel(sb) < slots) return R2D_NO(RAD_E_SHAPE);
    }
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    const float nrm = 1.0f / sqrtf((float)g.head_dim);
    const bool chain = !streamed && r2d_geti_or(a, "chain", 0) != 0 && g.T <= 64;
#define R2D_KVR_E(KER, HD, ST)                                                                   \
    (bits == 6 ? R2D_KVR_E2(KER, HD, 6, ST) : R2D_KVR_E2(KER, HD, 4, ST))
#define R2D_KVR_E2(KER, HD, B, ST)                                                               \
    R2D_EMIT(stream, (KER<HD, B, ST>), dim3((uint32_t)g.T, (uint32_t)g.kv_heads), dim3(64), 0,   \
             (const uint16_t*)r2d_addr(g.k), (const uint16_t*)r2d_addr(g.v),                     \
             (const int32_t*)r2d_addr(g.sm), (uint8_t*)r2d_addr(g.kv),                           \
             (int32_t*)(res ? r2d_addr(res) : 0), (uint8_t*)(host ? r2d_addr(host) : 0),         \
             (int32_t*)(sb ? r2d_addr(sb) : 0),                                                  \
             (uint32_t)g.kv_heads, (uint32_t)g.block_size, (uint32_t)blocks, (uint32_t)slots,    \
             (uint32_t)k_ld, (uint32_t)v_ld, nrm, rad_kv_i4r_rot_mask())
#define R2D_KVR_HD(HD)                                                                           \
    (streamed ? R2D_KVR_E(kv_store_i4r_kernel, HD, 1)                                            \
              : chain ? R2D_KVR_E(r2d_r4dchain_kv_store_i4r, HD, 0) : R2D_KVR_E(kv_store_i4r_kernel, HD, 0))
    const int erc = g.head_dim == 64 ? R2D_KVR_HD(64) : g.head_dim == 128 ? R2D_KVR_HD(128)
                                                                         : R2D_KVR_HD(256);
#undef R2D_KVR_HD
#undef R2D_KVR_E2
#undef R2D_KVR_E
    return erc == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r2d_rad_kv_store_i4r(const RadArgs* a, RadStream stream) {
    return kv_store_i4r_launch(a, stream, false);
}

/* ------------------------------------------------------------------ logits_gemm
 *
 * gemm_nt's arithmetic with `n_vocab`/`n_embd` for N/K, but writing f32 (see the kernel above).
 * M is one row per sampled position: `gather_rows` runs first, since ungathered logits at
 * max_tok 8192 and a 248K vocabulary would be 8 GiB. */

enum { LG_X = 0, LG_W, LG_Y };

extern "C" int r2d_rad_logits_gemm(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, LG_X);
    const RadTensor* w = r2d_opt(a, LG_W);
    const RadTensor* y = r2d_opt(a, LG_Y);
    if (!x || !w || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(x));
    R2D_NEED(dt_bf16(w));
    /* f32 output, checked. */
    if (y->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(w)) return R2D_NO(RAD_E_STRIDE);

    const long long n_vocab = r2d_geti_or(a, "n_vocab", r2d_dim(w, 0));
    const long long n_embd  = r2d_geti_or(a, "n_embd", r2d_dim(w, 1));
    if (n_vocab <= 0 || n_embd <= 0) return R2D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R2D_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n_embd, &M);
    const long long y_ld = r2d_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_aligned(x->data, 16) || !r2d_aligned(w->data, 16)) return R2D_NO(RAD_E_ALIGN);

    return r2d_logits_gemm_bf16(r2d_addr(x), r2d_addr(w), r2d_addr(y), (int)M, (int)n_embd,
                                (int)n_vocab, (int)x_ld, (int)y_ld,
                                (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* logits_gemm_bf16_cols: the operands and checks above, then the column form at the n_embd of its
 * row's constraint, with the activation's rows whole 16 bytes. */
extern "C" int r2d_rad_logits_gemm_cols(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, LG_X);
    const RadTensor* w = r2d_opt(a, LG_W);
    const RadTensor* y = r2d_opt(a, LG_Y);
    if (!x || !w || !y) return R2D_NO(RAD_E_INVAL);
    R2D_NEED(dt_bf16(x));
    R2D_NEED(dt_bf16(w));
    if (y->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(w)) return R2D_NO(RAD_E_STRIDE);
    const long long n_vocab = r2d_geti_or(a, "n_vocab", r2d_dim(w, 0));
    const long long n_embd  = r2d_geti_or(a, "n_embd", r2d_dim(w, 1));
    if (n_vocab <= 0 || n_embd != 4096) return R2D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R2D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r2d_rows_pitch(x, n_embd, &M);
    const long long y_ld = r2d_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_aligned(x->data, 16) || !r2d_aligned(w->data, 16) || x_ld % 8)
        return R2D_NO(RAD_E_ALIGN);
    return r2d_logits_gemm_bf16_cols(r2d_addr(x), r2d_addr(w), r2d_addr(y), (int)M, (int)n_embd,
                                     (int)n_vocab, (int)x_ld, (int)y_ld,
                                     (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* `rmsnorm_rows` and `rope_rows`: libr4d's op names for the norm and the rotation whose launches
 * may take a short-row form (a wave a row at n <= 256 and 1024 rows or more; one angle a (token,
 * pair) turning every head at prefill row counts), each defined as the same bytes as the plain op.
 * libr2d runs the plain launch for both: those forms are libr4d's measurements on gfx1201, not
 * re-made here, and the schema promises only the plain op's bytes. */
extern "C" int r2d_rad_rmsnorm_rows(const RadArgs* a, RadStream s) { return r2d_rad_rmsnorm(a, s); }
extern "C" int r2d_rad_rope_rows(const RadArgs* a, RadStream s) { return r2d_rad_rope(a, s); }
