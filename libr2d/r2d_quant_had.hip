/* r2d_quant_had.hip -- the int8 activations a rotated w8a8 trunk consumes: the producer, the
 * width-128 Walsh-Hadamard rotation and the per-group int8 quantiser, in one pass.
 *
 *   rmsnorm_had_quant_i8g   residual add (if bound), RMS norm, rotation, codes
 *   had_quant_act_i8g       rotation and codes over an existing bf16 row
 *   gated_had_quant_i8g     silu(a)*b or sigmoid(a)*b over [M, 2n], rotation, codes
 *   gate_had_quant_i8g      sigmoid(gate)*x with the gate on its own stride, rotation, codes
 *
 * A step of Qwen3.5-9B issues 32 + 32 + 8 + 24 of them (one norm and one down-projection product a
 * layer, the gated attention's output on the 8 full-attention layers, the delta net's output on the
 * 24 linear ones). As separate kernels that is 96 launches and a second pass over each row; fused,
 * the rotation and the quantiser ride a pass that already has the values in registers, and the
 * bf16 plane the trunk no longer needs is not written at all. Each op is under 1% of a step's
 * traffic, so the launch count is the whole argument.
 *
 * ============================== What `group` is here ==============================
 *
 * IQ8R's 256: two whole 128-wide rotations under one f32 scale. The rotation never crosses a 128
 * boundary -- libref's had_quant_act_i8g rotates at 128 whatever `group` says -- and the weight side
 * (dtype i8a8h) is rotated the same way, its scale carrying the factor of 128 a rotation costs. The
 * activation's scale does not: a positive constant cannot move rint(v / scale), so folding it in
 * here or not changes no code.
 *
 * ============================== Numerics ==============================
 *
 * The rotation is libref's fwht to the butterfly: unnormalised, strides ascending 1, 2, ... 64,
 * pairing i with i + h where (i & h) == 0, both results written from one pair. Which lane holds
 * which index cannot change a result, so a 128-block held as four consecutive columns a lane is the
 * same arithmetic: strides 1 and 2 inside a lane's four registers, strides 4 .. 64 as one lane
 * exchange each (r2d_xor_lane_u32: DPP quad_perm, ds_swizzle and one shuffle), no LDS and no
 * barrier.
 *
 * The scale and the codes are quant_act_i8g's rule over the ROTATED values, which is the whole of
 * had_quant_act_i8g: scale = amax * (1/127) (1 for an all-zero group), codes
 * rint(clamp(v * (1/scale), +-127)) -- round to nearest even, libref's st_dt on an i8, with the
 * clamp before the rounding where libref has it. `1/127` is that f32 constant and not a division,
 * and `1/scale` is a division so both sides round it the same way; one ulp either way moves every
 * code of the group.
 *
 * The producers narrow through bf16 exactly where the unfused pair does, since that is the value the
 * codes are taken over: the norm's output and each gated product are rounded once, and the rotation
 * reads the rounded value back. `gate_had_quant_i8g` also narrows the ACTIVATION before multiplying
 * it, because its unfused chain is `sigmoid` into a bf16 buffer then `mul`, while packed
 * `gated_had_quant_i8g` replaces `silu_mul`, which keeps the activation in f32 and rounds only the
 * product (libref's act_mul against gated_packed_mul).
 *
 * One reduction here has no single-thread form: the norm's sum of squares. libref sums a row in
 * ascending column in one lane; this sums four columns a lane, the lanes by a butterfly and the
 * workgroup's waves in wave order, so `inv_rms` can differ in its last bits and an element sitting on
 * a bf16 boundary can land one ulp away -- inside the 4e-3 a norm is checked at, and far inside what
 * one code step is worth.
 * Everything downstream of `inv_rms` is libref's expression in libref's order: `1 / sqrt(ss / n +
 * eps)` and `(x * inv_rms) * (w + wadd)`, one narrowing on the product. This is also why the norm
 * cannot be byte-compared against a chain that runs libref's own rmsnorm.
 *
 * `wadd` is added to every gain in f32: Qwen3.5's norm is GemmaRMSNorm, a zero-centred gamma the
 * model forms as `1 + w`, and rounding `1 + w` to bf16 first loses most of w (a bf16 ulp near 1 is
 * 2^-7). The gain is read at the operand's dtype -- bf16 from the checkpoint, f32 from a converted
 * container.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

/* The rotation's width, and how many of them share one scale: 2 is IQ8R's 256 group. */
constexpr int kHad   = 128;
constexpr int kSub   = 2;
constexpr int kGroup = kHad * kSub;
/* Four waves a block, one scale group a wave: the three ops that cross nothing use this. */
constexpr int kThr   = 128;
constexpr int kNW    = kThr / kWave;
/* The norm's block, which owns a row: 16 waves, so at n = 4096 each one takes a single 256-column
 * group and a decode step's row is spread over the block instead of serialised through one wave. */
constexpr int kNormThr = 512;

/* ================================================================== the rotation */
/* One butterfly at lane distance MASK: the lane holding the low index keeps (v + partner), the one
 * holding the high index (partner - v), which is libref's `v[i] = a + b; v[i + h] = a - b`. The sign
 * is one XOR against a stage-uniform mask instead of a select, and negation is exact, so this adds
 * the same two values as the plain form. */
template <int MASK>
__device__ __forceinline__ void fwht_xstage(float v[4]) {
    const uint32_t sm = ((threadIdx.x & (kWave - 1)) & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float o = r2d_xor_lane_f<MASK>(v[j]);
        v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
    }
}

/* The unnormalised 128-wide transform of the four values a lane holds, lane l owning indices
 * 4l .. 4l + 3, which are four consecutive columns of the row. */
__device__ __forceinline__ void fwht128(float v[4]) {
#pragma unroll
    for (int h = 1; h < 4; h <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    fwht_xstage<1>(v);
    fwht_xstage<2>(v);
    fwht_xstage<4>(v);
    fwht_xstage<8>(v);
    fwht_xstage<16>(v);
}

/* ================================================================== loads and stores */
/* Four consecutive bf16 as four floats. c0 is a multiple of four and the row pitches are even, so
 * the eight bytes are two 4-byte-aligned dwords; the launch checks both, and the base alignment. */
__device__ __forceinline__ void ld_bf4(const uint16_t* p, float v[4]) {
    const uint32_t w0 = ldg_u32((const uint32_t*)p);
    const uint32_t w1 = ldg_u32((const uint32_t*)(p + 2));
    v[0] = bf16w_lo(w0);
    v[1] = bf16w_hi(w0);
    v[2] = bf16w_lo(w1);
    v[3] = bf16w_hi(w1);
}

/* The same four from a weight plane, which promises no alignment: a gain is n values read once a
 * row, and four halfword loads of an L1-hot row cost nothing next to refusing an odd offset. */
__device__ __forceinline__ void ld_bf4w(const uint16_t* p, float v[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32((uint16_t)ldg_u16(p + j));
}

/* Four bf16 stored at once, each already narrowed. */
__device__ __forceinline__ void st_bf4(uint16_t* p, const uint16_t h[4]) {
    *(uint32_t*)p       = (uint32_t)h[0] | ((uint32_t)h[1] << 16);
    *(uint32_t*)(p + 2) = (uint32_t)h[2] | ((uint32_t)h[3] << 16);
}

/* ================================================================== the group quantiser */
/* One scale group of SUB whole 128-wide blocks, the lane's four rotated values per block. The amax
 * is over the group, the scale is amax * (1/127) with 1 for an all-zero group, and the codes are
 * rint(v * (1/scale)) clamped to +-127: quant_act_i8g's rule taken over the ROTATED values. Every
 * lane's four columns exist -- a group is whole 128s by the launch's own check -- so the codes are
 * one dword each. */
template <int SUB>
__device__ __forceinline__ void quant_group(const float v[SUB][4], signed char* __restrict__ q,
                                            float* __restrict__ s, const long long c0[SUB]) {
    float m = 0.0f;
#pragma unroll
    for (int b = 0; b < SUB; ++b)
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[b][j]));
    m = r2d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    const float inv = 1.0f / sc;
    if ((threadIdx.x & (kWave - 1)) == 0) *s = sc;
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        uint32_t pk = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = (int)rintf(fminf(fmaxf(v[b][j] * inv, -127.0f), 127.0f));
            pk |= (uint32_t)(c & 0xff) << (8 * j);
        }
        *(uint32_t*)(q + c0[b]) = pk;
    }
}

/* ================================================================== the norm */
/* One workgroup a row, THREADS threads a workgroup, each wave a strided share of the row's
 * 256-column groups: pass one sums the squares (adding the residual in first, and storing it, when the op
 * carries one), pass two normalises, rotates and quantises. A group never crosses a wave, so the
 * amax and the codes of a group need no reduction wider than a wave; only the row's sum of squares
 * is block-wide, through one LDS slot a wave and one barrier.
 *
 * A row per wave was the first shape and was wrong for the height this op is issued at: at M = 1 --
 * a decode step -- one wave walks 4096 columns in 32 dependent loads and takes 32 us, against 5 us
 * for one that spreads them over 16 waves. The row is still read twice (L1-hot), as the unfused
 * norm reads the bf16 plane it wrote.
 *
 * WF32 reads an f32 gain, RES adds a residual, WOUT writes the unrotated norm output. That output
 * may be the residual's own buffer, as a fused add_norm's caller has it: each lane reads its four
 * columns before narrowing them, and writes them back in the same iteration.
 *
 * The sum's partition is the wave's, which is not libref's single-thread ascending order; see the
 * header. Everything after it is libref's expression in libref's order. */
template <bool WF32, bool RES, bool WOUT, int THREADS>
__global__ __launch_bounds__(THREADS) void rmsnorm_had_quant_kernel(
    const uint16_t* x, uint16_t* res, const void* w, uint16_t* ob, signed char* __restrict__ q,
    float* __restrict__ s, int n, int nkb, float eps, float wadd, int xp, int rp, int yp, int qp,
    int sp) {
    constexpr int kNWaves = THREADS / kWave;
    __shared__ float red[kNWaves];
    const int lane = (int)(threadIdx.x & (kWave - 1));
    const int wave = (int)(threadIdx.x / kWave);
    const int row  = (int)blockIdx.x;

    const uint16_t* xr = x + (long long)row * xp;
    uint16_t* rr       = RES ? res + (long long)row * rp : nullptr;
    const uint16_t* nr = RES ? rr : xr;

    float ss = 0.0f;
    for (int g = wave; g < nkb; g += kNWaves) {
#pragma unroll
        for (int b = 0; b < kSub; ++b) {
            const int c0 = (g * kSub + b) * kHad + lane * 4;
            float v[4];
            ld_bf4(xr + c0, v);
            if constexpr (RES) {
                float r[4];
                uint16_t h[4];
                ld_bf4(rr + c0, r);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    h[j] = f32_to_bf16(v[j] + r[j]);
                    v[j] = bf16_to_f32(h[j]);
                }
                st_bf4(rr + c0, h);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) ss += v[j] * v[j];
        }
    }
    /* The row's sum: a wave butterfly, then one slot a wave. Every thread folds the slots in wave
     * order, so the result does not depend on which thread asks. */
    ss = r2d_wave_sum(ss);
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kNWaves; ++w) tot += red[w];
    const float inv_rms = 1.0f / sqrtf(tot / (float)n + eps);

    signed char* qr = q + (long long)row * qp;
    float* sr       = s + (long long)row * sp;
    uint16_t* obr   = WOUT ? ob + (long long)row * yp : nullptr;
    for (int g = wave; g < nkb; g += kNWaves) {
        float v[kSub][4];
        long long c0[kSub];
#pragma unroll
        for (int b = 0; b < kSub; ++b) {
            const int c = (g * kSub + b) * kHad + lane * 4;
            c0[b] = c;
            float u[4], gain[4];
            ld_bf4(nr + c, u);
            if constexpr (WF32) {
                const float* wf = (const float*)w + c;
                gain[0] = wf[0];
                gain[1] = wf[1];
                gain[2] = wf[2];
                gain[3] = wf[3];
            } else {
                ld_bf4w((const uint16_t*)w + c, gain);
            }
            uint16_t h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = f32_to_bf16(u[j] * inv_rms * (gain[j] + wadd));
                v[b][j] = bf16_to_f32(h[j]);
            }
            if constexpr (WOUT) st_bf4(obr + c, h);
            fwht128(v[b]);
        }
        quant_group<kSub>(v, qr, sr + g, c0);
    }
}

/* ================================================================== one existing row */
/* A wave a scale group of one row -- 256 columns, or 128 where the group IS the rotation: nothing
 * crosses the row, so there is no first pass and no barrier. */
template <int SUB>
__global__ __launch_bounds__(kThr) void had_quant_act_kernel(
    const uint16_t* x, signed char* __restrict__ q, float* __restrict__ s, int nkb, int xp, int qp,
    int sp, long long work) {
    const int lane = (int)(threadIdx.x & (kWave - 1));
    const long long widx = (long long)blockIdx.x * kNW + (long long)(threadIdx.x / kWave);
    if (widx >= work) return;
    const long long row = widx / nkb;
    const int g = (int)(widx - row * nkb);

    const uint16_t* xr = x + row * xp;
    float v[SUB][4];
    long long c0[SUB];
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        c0[b] = (long long)(g * SUB + b) * kHad + lane * 4;
        ld_bf4(xr + c0[b], v[b]);
        fwht128(v[b]);
    }
    quant_group<SUB>(v, q + row * qp, s + row * sp + g, c0);
}

/* ================================================================== the gated product */
/* silu(a)*b or sigmoid(a)*b over a packed [M, 2n] plane, then the same rotation and quantiser. The
 * activation stays in f32 and the product is narrowed once: the unfused pair here is `silu_mul`,
 * one kernel (libref's gated_packed_mul). ACT 0 is silu, 1 sigmoid. */
template <int ACT, bool WOUT, int SUB>
__global__ __launch_bounds__(kThr) void gated_had_quant_kernel(
    const uint16_t* gu, uint16_t* ob, signed char* __restrict__ q, float* __restrict__ s, int n,
    int nkb, int gp, int yp, int qp, int sp, long long work) {
    const int lane = (int)(threadIdx.x & (kWave - 1));
    const long long widx = (long long)blockIdx.x * kNW + (long long)(threadIdx.x / kWave);
    if (widx >= work) return;
    const long long row = widx / nkb;
    const int g = (int)(widx - row * nkb);

    const uint16_t* gr = gu + row * gp;
    uint16_t* obr      = WOUT ? ob + row * yp : nullptr;
    float v[SUB][4];
    long long c0[SUB];
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        const int c = (g * SUB + b) * kHad + lane * 4;
        c0[b] = c;
        float ga[4], up[4];
        uint16_t h[4];
        ld_bf4(gr + c, ga);
        ld_bf4(gr + n + c, up);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            /* act_sigmoid's own expression, then silu as libref's `x * sigmoid(x)` forms it: two
             * roundings only where the reference has two. */
            const float sg = 1.0f / (1.0f + expf(-ga[j]));
            float a;
            if constexpr (ACT == 0) a = ga[j] * sg;
            else                    a = sg;
            h[j] = f32_to_bf16(a * up[j]);
            v[b][j] = bf16_to_f32(h[j]);
        }
        if constexpr (WOUT) st_bf4(obr + c, h);
        fwht128(v[b]);
    }
    quant_group<SUB>(v, q + row * qp, s + row * sp + g, c0);
}

/* ================================================================== gate . x */
/* The same epilogue with the gate in its own operand at its own pitch: a gated attention's gate is
 * the second half of a [q|gate] projection, one (token, head) row per row here, so `gate` is a
 * column view and `x` the attention output beside it. The ACTIVATION is narrowed to bf16 before the
 * multiply, unlike gated_had_quant_i8g: this op's unfused chain is `sigmoid` into a bf16 buffer then
 * `mul` over it, so the pair rounds twice (libref's act_mul against gated_packed_mul). */
template <int ACT, bool WOUT, int SUB>
__global__ __launch_bounds__(kThr) void gate_had_quant_kernel(
    const uint16_t* g, const uint16_t* x, uint16_t* ob, signed char* __restrict__ q,
    float* __restrict__ s, int nkb, int gp, int xp, int yp, int qp, int sp, long long work) {
    const int lane = (int)(threadIdx.x & (kWave - 1));
    const long long widx = (long long)blockIdx.x * kNW + (long long)(threadIdx.x / kWave);
    if (widx >= work) return;
    const long long row = widx / nkb;
    const int gi = (int)(widx - row * nkb);

    const uint16_t* gr = g + row * gp;
    const uint16_t* xr = x + row * xp;
    uint16_t* obr      = WOUT ? ob + row * yp : nullptr;
    float v[SUB][4];
    long long c0[SUB];
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
        const int c = (gi * SUB + b) * kHad + lane * 4;
        c0[b] = c;
        float ga[4], xb[4];
        uint16_t h[4];
        ld_bf4(gr + c, ga);
        ld_bf4(xr + c, xb);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sg = 1.0f / (1.0f + expf(-ga[j]));
            float a;
            if constexpr (ACT == 0) a = ga[j] * sg;
            else                    a = sg;
            /* The activation is narrowed to bf16 first: the buffer the unfused pair passes. */
            const uint16_t ab = f32_to_bf16(a);
            h[j] = f32_to_bf16(xb[j] * bf16_to_f32(ab));
            v[b][j] = bf16_to_f32(h[j]);
        }
        if constexpr (WOUT) st_bf4(obr + c, h);
        fwht128(v[b]);
    }
    quant_group<SUB>(v, q + row * qp, s + row * sp + gi, c0);
}

/* ================================================================== host: the shared checks */
/* One bf16 plane the kernels read four columns at a time: even pitch (so every lane's dword pair
 * stays 4-byte aligned down the rows), a 4-byte-aligned base, rows of whole groups. */
static int q_bf16_plane(const RadTensor* t, long long n, long long rows, long long* pitch) {
    if (!t || t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (rows <= 0 || r2d_numel(t) < rows * n) return RAD_E_SHAPE;
    const long long p = r2d_pitch_rows(t, n);
    if (p < n) return RAD_E_STRIDE;
    if (p % 2 || p > 0x7fffffffLL) return RAD_E_STRIDE;
    if (!r2d_aligned(t->data, 4)) return RAD_E_STRIDE;
    *pitch = p;
    return RAD_OK;
}

/* What all four launches share: the group, the row's whole 256s, and the codes' and scales' planes.
 * `rows` comes from the operand that defines the work, `n` from the op's own parameter. */
struct QPlan {
    long long n = 0, nkb = 0, qp = 0, sp = 0;
    int sub = 0;                    /* 128-wide rotations under one scale: 1, or IQ8R's 2 */
};

static int q_plan(const RadArgs* a, long long n, long long rows, const RadTensor* q,
                  const RadTensor* s, QPlan* out) {
    const long long grp = r2d_geti_or(a, "group", 0);
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    /* One 128-wide rotation per scale, or two under one -- IQ8R's 256. Either way the rotation
     * never crosses a 128 boundary, so `n` is whole 128s. */
    const int sub = grp == kHad ? 1 : (grp == kGroup ? kSub : 0);
    if (!sub) return RAD_E_UNSUPPORTED;
    /* A rotation block may not straddle the end of a row: half a butterfly over padding mixes real
     * values with nothing and matches no rotated weight block. The row's constraint states this
     * too; here it is the same refusal for a caller that came past the selector. */
    const long long ngrp = n / (kHad * sub);
    if (n % (kHad * sub)) return RAD_E_SHAPE;
    if (n > 0x7fffffffLL) return RAD_E_SHAPE;
    if (!q || !s) return RAD_E_INVAL;
    if (q->dtype != RAD_I8 || s->dtype != RAD_F32) return RAD_E_DTYPE;
    if (r2d_numel(q) < rows * n || r2d_numel(s) < rows * ngrp) return RAD_E_SHAPE;
    if (!r2d_aligned(q->data, 4)) return RAD_E_STRIDE;
    const long long qp = r2d_pitch_rows(q, n);
    const long long sp = r2d_pitch_rows(s, ngrp);
    if (qp < n || sp < ngrp) return RAD_E_STRIDE;
    /* The codes go out four at a time, so every row has to start on a dword. */
    if (qp % 4) return RAD_E_STRIDE;
    if (qp > 0x7fffffffLL || sp > 0x7fffffffLL) return RAD_E_STRIDE;
    out->n   = n;
    out->nkb = ngrp;
    out->qp  = qp;
    out->sp  = sp;
    out->sub = sub;
    return RAD_OK;
}

/* Work items to waves: one wave a scale group of one row, four waves a block. */
static void q_grid(const QPlan& pl, long long rows, unsigned* grid, long long* work) {
    *work = rows * pl.nkb;
    *grid = (unsigned)((*work + kNW - 1) / kNW);
}

/* The `act` of the two gated ops: 0 silu, 1 sigmoid. Anything else is left to a library that serves
 * it -- `situ` computes a different function, so running one of these in its place would be wrong --
 * and so is an op that states no activation (docs/OPS.md: silu when absent, sigmoid for the gate
 * form, whose chain has no silu at all). */
static int q_act(const RadArgs* a, int dflt) {
    const char* v = r2d_gets(a, "act");
    if (!v) return dflt;
    if (std::strcmp(v, "silu") == 0) return 0;
    if (std::strcmp(v, "sigmoid") == 0) return 1;
    return -1;
}

static int q_dtype_ok(const RadArgs* a) {
    const char* dts = r2d_gets(a, "dtype");
    return (!dts || std::strcmp(dts, "bf16") == 0) ? 1 : 0;
}

}  /* namespace */

/* ================================================================== entry points */

/* rmsnorm_had_quant_i8g: `x`, `residual`:inout?, `w`w -> `q`, `scale`, `out_bf16`?. */
extern "C" int r2d_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* X  = r2d_opt(a, 0);
    const RadTensor* R  = r2d_opt(a, 1);
    const RadTensor* W  = r2d_opt(a, 2);
    const RadTensor* Q  = r2d_opt(a, 3);
    const RadTensor* S  = r2d_opt(a, 4);
    const RadTensor* OB = r2d_opt(a, 5);
    if (!X || !W) return R2D_NO(RAD_E_INVAL);
    if (!q_dtype_ok(a)) return R2D_NO(RAD_E_DTYPE);

    /* n is the row width; a gain is n values. Rows come from x, as in the reference. */
    const long long n = r2d_geti_or(a, "n", W->rank ? r2d_dim(W, (int)W->rank - 1) : 0);
    if (n <= 0 || r2d_numel(X) % n) return R2D_NO(RAD_E_SHAPE);
    const long long rows = r2d_numel(X) / n;

    QPlan pl;
    int rc = q_plan(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return R2D_NO(rc);
    /* One scale per 256 columns: this arm rotates the two 128s under it, which is what the row
     * claims; a 128 group is had_quant_act_i8g's alone. */
    if (pl.sub != kSub) return R2D_NO(RAD_E_UNSUPPORTED);
    long long xp = 0;
    if ((rc = q_bf16_plane(X, n, rows, &xp)) != RAD_OK) return R2D_NO(rc);
    long long rp = 0, yp = 0;
    if (R  && (rc = q_bf16_plane(R, n, rows, &rp)) != RAD_OK) return R2D_NO(rc);
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return R2D_NO(rc);

    /* The gain: bf16 from the checkpoint or f32 from a converted container, one row, contiguous. */
    const int wf32 = W->dtype == RAD_F32 ? 1 : (W->dtype == RAD_BF16 ? 0 : -1);
    if (wf32 < 0) return R2D_NO(RAD_E_DTYPE);
    if (r2d_numel(W) < n || W->rank < 1 || W->stride[W->rank - 1] != 1)
        return R2D_NO(RAD_E_STRIDE);

    const float eps  = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float wadd = (float)rad_args_getf_or(a, "wadd", 0.0);
    const unsigned grid = (unsigned)rows;
    const hipStream_t hs = (hipStream_t)stream;

#define R2D_NORM(WF, RS, WO)                                                                        \
    rmsnorm_had_quant_kernel<WF, RS, WO, kNormThr><<<grid, kNormThr, 0, hs>>>(                      \
        (const uint16_t*)X->data, R ? (uint16_t*)R->data : nullptr, W->data,                        \
        OB ? (uint16_t*)OB->data : nullptr, (signed char*)Q->data, (float*)S->data, (int)n,         \
        (int)pl.nkb, eps, wadd, (int)xp, (int)rp, (int)yp, (int)pl.qp, (int)pl.sp)
    if (wf32) {
        if (R && OB) R2D_NORM(true, true, true);
        else if (R)  R2D_NORM(true, true, false);
        else if (OB) R2D_NORM(true, false, true);
        else         R2D_NORM(true, false, false);
    } else {
        if (R && OB) R2D_NORM(false, true, true);
        else if (R)  R2D_NORM(false, true, false);
        else if (OB) R2D_NORM(false, false, true);
        else         R2D_NORM(false, false, false);
    }
#undef R2D_NORM
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

/* had_quant_act_i8g: `x` -> `q`, `scale`. */
extern "C" int r2d_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* X = r2d_opt(a, 0);
    const RadTensor* Q = r2d_opt(a, 1);
    const RadTensor* S = r2d_opt(a, 2);
    if (!X) return R2D_NO(RAD_E_INVAL);
    if (!q_dtype_ok(a)) return R2D_NO(RAD_E_DTYPE);
    const long long n = r2d_geti_or(a, "n", 0);
    if (n <= 0 || r2d_numel(X) % n) return R2D_NO(RAD_E_SHAPE);
    const long long rows = r2d_numel(X) / n;

    QPlan pl;
    int rc = q_plan(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return R2D_NO(rc);
    long long xp = 0;
    if ((rc = q_bf16_plane(X, n, rows, &xp)) != RAD_OK) return R2D_NO(rc);

    unsigned grid = 0;
    long long work = 0;
    q_grid(pl, rows, &grid, &work);
    const hipStream_t hs = (hipStream_t)stream;
#define R2D_HQA(SUB)                                                                                \
    had_quant_act_kernel<SUB><<<grid, kThr, 0, hs>>>(                                               \
        (const uint16_t*)X->data, (signed char*)Q->data, (float*)S->data, (int)pl.nkb, (int)xp,       \
        (int)pl.qp, (int)pl.sp, work)
    if (pl.sub == 1) R2D_HQA(1);
    else             R2D_HQA(2);
#undef R2D_HQA
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

/* gated_had_quant_i8g: `gate_up` -> `q`, `scale`, `out_bf16`?. */
extern "C" int r2d_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* GU = r2d_opt(a, 0);
    const RadTensor* Q  = r2d_opt(a, 1);
    const RadTensor* S  = r2d_opt(a, 2);
    const RadTensor* OB = r2d_opt(a, 3);
    if (!GU || !q_dtype_ok(a)) return R2D_NO(RAD_E_INVAL);
    const int act = q_act(a, 0);                    /* the packed form's product is silu_mul */
    if (act < 0) return R2D_NO(RAD_E_UNSUPPORTED);

    const long long n = r2d_geti_or(a, "n", 0);
    if (n <= 0 || r2d_numel(GU) % (2 * n)) return R2D_NO(RAD_E_SHAPE);
    const long long rows = r2d_numel(GU) / (2 * n);

    QPlan pl;
    int rc = q_plan(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return R2D_NO(rc);
    long long gp = 0, yp = 0;
    /* The packed plane is [M, 2n] at one pitch; the codes are [M, n]. */
    if ((rc = q_bf16_plane(GU, 2 * n, rows, &gp)) != RAD_OK) return R2D_NO(rc);
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return R2D_NO(rc);

    unsigned grid = 0;
    long long work = 0;
    q_grid(pl, rows, &grid, &work);
    const hipStream_t hs = (hipStream_t)stream;
#define R2D_GATED(A, WO, SUB)                                                                       \
    gated_had_quant_kernel<A, WO, SUB><<<grid, kThr, 0, hs>>>(                                      \
        (const uint16_t*)GU->data, OB ? (uint16_t*)OB->data : nullptr, (signed char*)Q->data,        \
        (float*)S->data, (int)n, (int)pl.nkb, (int)gp, (int)yp, (int)pl.qp, (int)pl.sp, work)
    if (pl.sub == 1) {
        if (act == 0) { if (OB) R2D_GATED(0, true, 1); else R2D_GATED(0, false, 1); }
        else          { if (OB) R2D_GATED(1, true, 1); else R2D_GATED(1, false, 1); }
    } else {
        if (act == 0) { if (OB) R2D_GATED(0, true, kSub); else R2D_GATED(0, false, kSub); }
        else          { if (OB) R2D_GATED(1, true, kSub); else R2D_GATED(1, false, kSub); }
    }
#undef R2D_GATED
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

/* gate_had_quant_i8g: `gate`, `x` -> `q`, `scale`, `out_bf16`?. A row is a (token, head) pair and
 * the gate is a column view of the [q|gate] projection, so the two pitches differ. */
extern "C" int r2d_rad_gate_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* G  = r2d_opt(a, 0);
    const RadTensor* X  = r2d_opt(a, 1);
    const RadTensor* Q  = r2d_opt(a, 2);
    const RadTensor* S  = r2d_opt(a, 3);
    const RadTensor* OB = r2d_opt(a, 4);
    if (!G || !X || !q_dtype_ok(a)) return R2D_NO(RAD_E_INVAL);
    const int act = q_act(a, 1);                    /* sigmoid: a gated attention's gate */
    if (act < 0) return R2D_NO(RAD_E_UNSUPPORTED);
    /* `x_groups` > 1 is a grouped input layout (rows of a fused plane, see libr4d's reading), which
     * this writer does not serve. A constraint cannot say "absent or 1", so the refusal is here
     * rather than in the row -- and the row still refuses every geometry the 9B does not issue. */
    if (r2d_geti_or(a, "x_groups", 1) != 1) return R2D_NO(RAD_E_UNSUPPORTED);

    const long long n = r2d_geti_or(a, "n", 0);
    if (n <= 0 || r2d_numel(X) % n) return R2D_NO(RAD_E_SHAPE);
    const long long rows = r2d_numel(X) / n;

    QPlan pl;
    int rc = q_plan(a, n, rows, Q, S, &pl);
    if (rc != RAD_OK) return R2D_NO(rc);
    long long gp = 0, xp = 0, yp = 0;
    if ((rc = q_bf16_plane(G, n, rows, &gp)) != RAD_OK) return R2D_NO(rc);
    if ((rc = q_bf16_plane(X, n, rows, &xp)) != RAD_OK) return R2D_NO(rc);
    if (OB && (rc = q_bf16_plane(OB, n, rows, &yp)) != RAD_OK) return R2D_NO(rc);

    unsigned grid = 0;
    long long work = 0;
    q_grid(pl, rows, &grid, &work);
    const hipStream_t hs = (hipStream_t)stream;
#define R2D_GATE(A, WO, SUB)                                                                        \
    gate_had_quant_kernel<A, WO, SUB><<<grid, kThr, 0, hs>>>(                                       \
        (const uint16_t*)G->data, (const uint16_t*)X->data,                                          \
        OB ? (uint16_t*)OB->data : nullptr, (signed char*)Q->data, (float*)S->data, (int)pl.nkb,      \
        (int)gp, (int)xp, (int)yp, (int)pl.qp, (int)pl.sp, work)
    if (pl.sub == 1) {
        if (act == 0) { if (OB) R2D_GATE(0, true, 1); else R2D_GATE(0, false, 1); }
        else          { if (OB) R2D_GATE(1, true, 1); else R2D_GATE(1, false, 1); }
    } else {
        if (act == 0) { if (OB) R2D_GATE(0, true, kSub); else R2D_GATE(0, false, kSub); }
        else          { if (OB) R2D_GATE(1, true, kSub); else R2D_GATE(1, false, kSub); }
    }
#undef R2D_GATE
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
