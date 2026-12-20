/* Derived from libr4d/r4d_moe_mxfp4.hip, then ported to gfx1151; see libr2d/README.md. */
// r2d_moe_mxfp4.hip - moe_gemm_mxfp4a8: the grouped MXFP4 expert GEMM at every routed height,
// gfx1151.
//
// The stored weight is the canonical one: an e2m1 code per nibble along K (element 2i in the low
// nibble of byte i), one E8M0 exponent byte per 32 values, both in their source layout -- stacked,
// or as a table of per-expert pointers (stride[0] == 0, experts live in VRAM and, at `pooled`, in
// host-mapped memory). The activation is E4M3 with an f32 scale per (row, 128 of K), the output
// bf16, and `sorted`/`offset` are moe_scatter's routing.
//
// libr4d decodes each code into an exact E4M3 byte and runs the fp8 WMMA, whose product is exact
// and whose 32-group sums it folds `sa * e8m0` into. gfx1151 has no fp8 matrix instruction (see
// r2d_fp8_wmma.h), so both operands dequantise to bf16 here and take r2d::mma, whose products
// are equally exact: an e2m1 value has one mantissa bit, an e4m3 value three, and both are exact
// in bf16, so each product is exact in f32 and the fold order of the numbers is libr4d's.
//
// The 2^-120 that r2d::deq16_e4m3 leaves in an e4m3 value (r2d_wmma.h) is not folded into a
// scale: the code table here is decoded by arithmetic with `ediff = +120`, so the weight fragment
// carries 2^120 and multiplies back to the exact product. Nothing is exponent-folded -- the E8M0
// byte is applied per 32 values as `(sub * sa) * sb`, exactly libref's quant_dot order -- which is
// what lets an E8M0 code of 255 produce the reference's NaN and a code of 0 its 2^-127.
//
// One thing does NOT carry over from gfx1201: the fp8 WMMA's product sum is exact (03 mantissa
// bits times 1 is 4, and f32 holds the sum), while gfx1151's bf16 WMMA rounds at about one ulp of
// its own result. Against a real block scale (the checkpoint spread r2d_gemm_mxfp4a8_nt_m64
// measured is E8M0 114..129) that is far inside any tolerance, but the format's ends are 2^-127
// and 2^128: a group there multiplies the last-bit residue by up to 2^128, and the selftest
// exercises exactly that (codes 0 and 255 beside 252..254). So the two 16-wide k steps accumulate
// separately and are added in F32 -- a pair that cancels cancels in the reference's terms -- and a
// group whose scale times this lane's activation scale exceeds 1 (the exact fold's gate, see
// mx_exact8) is summed in F32 software instead, which reproduces the reference's exact zero.
//
// One launch serves the whole band: a block is four waves over sixteen sorted rows and 64 output
// columns, a wave one 16x16 WMMA tile of them. A block's rows may belong to several experts (a
// run boundary, or a dropped slot inside one), so the block walks the expert runs its row range
// covers and recomputes per run; each row belongs to exactly one run, so it is written exactly
// once, zero when it is a dropped slot or a column past its class's width in this part.
//
// An expert is entry e/2 of the table for its parity (`w` for even experts, `w_odd` for odd), N/K
// differ by parity through N_odd/K_odd, and with `parts` > 1 output column n is column
// (n % (N/parts)) of part (n / (N/parts)), i.e. weight row part * (n_e/parts) + within.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_wmma.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>

namespace {

/* The geometry libr4d's MxMeta carries, unchanged: two weight classes by expert parity, the
 * scale grids and the routing. */
struct MxMeta {
    long wstep[2], sstep[2];
    int wrow[2], srow[2], n[2], k[2];
    long ar, asr, yr;
    int T, Arows, N, K, experts, topk, sorted_a, parts;
};

/* An expert's weight or exponent plane: a table entry (stride[0] == 0, the shipped form) or its
 * slab of one stacked plane. */
__device__ __forceinline__ const uint8_t* mx_entry(const void* base, long step, int e) {
    return step ? (const uint8_t*)base + (long)e * step : ((const uint8_t* const*)base)[e];
}

/* One e2m1 code and its block's exponent shift as an exact bf16 bit pattern: value (2+m) * 2^(E-2)
 * with E = mag>>1 and m = mag&1, times 2^ediff. Zero keeps its sign and stays zero. */
__device__ __forceinline__ unsigned mx_e2m1_bf16(unsigned code, int ediff) {
    const unsigned mag = code & 7u;
    if (!mag) return (code & 8u) << 12;
    unsigned e = mag >> 1, mm = mag & 1u;
    if (mag == 1) mm = 0;   /* 0.5 is (1 + 0) * 2^-1, not (1 + 1/2) * 2^-1 */
    const unsigned ef = e + (unsigned)(ediff + 126);
    return ((code & 8u) << 12) | (ef << 7) | (mm << 6);
}

/* 2^120, the factor that cancels r2d::deq16_e4m3's 2^-120 on the activation side. The largest
 * weight is 6 * 2^120, far inside bf16's range. */
#define MX_WSCALE 120

/* Sixteen consecutive k of this lane's column: the two packed dwords holding them, low nibble
 * first, to sixteen bf16. */
__device__ __forceinline__ v16bf mx_wfrag(unsigned dw0, unsigned dw1) {
    union { uint32_t u[8]; v16bf f; } q;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned dw = j < 8 ? dw0 : dw1;
        const unsigned code = (dw >> (4 * (j & 7))) & 15u;
        const unsigned w = mx_e2m1_bf16(code, MX_WSCALE);
        if ((j & 1) == 0)
            q.u[j >> 1] = w;
        else
            q.u[j >> 1] |= w << 16;
    }
    return q.f;
}

/* An E8M0 byte: 2^(e - 127), code 0 is 2^-127 (a subnormal f32), 255 is NaN -- libref's
 * e8m0_to_f32, and libr4d's bit pattern for both ends. */
__device__ __forceinline__ float mx_e8m0(unsigned e) {
    return __uint_as_float(e == 255u ? 0x7fc00000u : e ? (e << 23) : 0x00400000u);
}

/* The bits of a bf16 half as f32: bf16 is an f32's top half, so the widening is a shift. */
__device__ __forceinline__ float mx_bf(uint32_t bits) {
    return __uint_as_float((bits & 0xFFFFu) << 16);
}

__device__ __forceinline__ void mx_exact8(const uint32_t fa[2][8], const uint32_t fw[2][8], int h,
                                          float* sub) {
    float wf[32];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int j = 0; j < 16; ++j) wf[16 * c + j] = mx_bf(fw[c][j >> 1] >> (16 * (j & 1)));
#pragma unroll
    for (int ee = 0; ee < 8; ++ee) {
        const int r = 2 * ee + h;
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const uint32_t dw = __shfl_sync(0xFFFFFFFFFFFFFFFFull, fa[c][d], r);
                s = __fmaf_rn(mx_bf(dw), wf[16 * c + 2 * d], s);
                s = __fmaf_rn(mx_bf(dw >> 16), wf[16 * c + 2 * d + 1], s);
            }
        sub[ee] = s;
    }
}

/* Native gfx1030 F32 decodes for the wave32 decode and medium-batch kernels (bit-identical to
 * rad_fp8e4m3_to_f32 and OCP E2M1 without going through emulated BF16 WMMA). */
__device__ __forceinline__ float mx_e4m3_f32(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t a = b & 0x7Fu;
    if ((b & 0x78u) == 0u) {
        const uint32_t m = b & 7u;
        return m ? __uint_as_float(__float_as_uint((float)(int)m * (1.0f / 512.0f)) | s)
                 : __uint_as_float(s);
    }
    if (a == 0x7Fu) return __uint_as_float(s | 0x7fc00000u);
    return __uint_as_float(s | ((a << 20) + 0x3C000000u));
}

__device__ __forceinline__ float mx_e2m1_f32(uint32_t code) {
    const uint32_t s = (code & 8u) << 28;
    const uint32_t mag = code & 7u;
    if (mag == 0u) return __uint_as_float(s);
    if (mag == 1u) return __uint_as_float(s | 0x3f000000u);
    return __uint_as_float(s | (((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
}

typedef _Float16 mx_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float mx_fdot2(float acc, uint32_t a, uint32_t b) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_f16x2, a),
                                  __builtin_bit_cast(mx_f16x2, b), acc, false);
}

__device__ __forceinline__ uint32_t mx_pk_f16(float a, float b) {
    return __builtin_bit_cast(uint32_t, (mx_f16x2)__builtin_amdgcn_cvt_pkrtz(a, b));
}

constexpr int MX_AS_GROUP  = 128;            /* K per activation f32 scale      */
constexpr int MX_BN        = 64;             /* output columns a prefill block owns */
constexpr int MX_RM        = 16;             /* sorted rows for legacy mma fallback */
constexpr int MX_RM_FDOT2  = 32;             /* sorted rows a prefill fdot2 block owns */
constexpr int MX_WAVES     = MX_BN / 16;     /* one 16x16 tile a wave               */
constexpr int MX_RM_F32    = 8;              /* sorted rows a med-batch block owns  */
constexpr int MX_COLS_W    = 4;              /* output columns per wave (med-batch) */
constexpr int MX_WAVES_F32 = 4;              /* 4 waves (128 threads) per block     */
constexpr int MX_BN_F32    = MX_WAVES_F32 * MX_COLS_W; /* 16 output columns/block   */
constexpr int MX_LDS_ROW   = 20;             /* prefill LDS row: 16 K-pairs + pad, 16-B aligned */

/* Native gfx1030 32x64 LDS-tiled v_dot2_f32_f16 prefill/batched MXFP4 MoE kernel:
 * Every finite E4M3 activation and every E2M1 weight is 100% bit-exact in FP16, and v_dot2_f32_f16
 * accumulates pairs in exact FP32 at 2x FP32 FMA throughput.
 * Steps kb += 128 (exact MX_AS_GROUP) so 4 consecutive lanes load uint4 (64B = 1 full cache line)
 * per weight row with 100% coalescing on both HBM2 and zero-copy PCIe, halving weight re-reads
 * via 32-row tiling (4x4 outputs/thread, 8.4 KiB LDS) while preserving exact (sub * act) * sb
 * accumulation order per 32-K E8M0 scale group. */
/* v2b: ask for 8 waves/SIMD (<= 128 VGPRs) so latency is hidden by occupancy (J175: 4 waves). */
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8)))
void mx_moe_prefill_fdot2_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ uint32_t sh_e2m1_h2[256];
    /* Rows padded to 20 words (80 B): 16-B aligned so the inner loop reads 4 K-pairs with one
     * ds_read_b128. Columns are owned interleaved (tx, tx+16, tx+32, tx+48), so the 8 lanes of
     * an LDS pass start their b128 reads on banks 20*tx mod 32 = {0,20,8,28,16,4,24,12}: no
     * conflicts. */
    __shared__ __attribute__((aligned(16))) uint32_t sh_a[MX_RM_FDOT2][MX_LDS_ROW];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[MX_BN][MX_LDS_ROW];
    __shared__ int      sh_ar[MX_RM_FDOT2];
    __shared__ float    sh_act[MX_RM_FDOT2];
    __shared__ float    sh_sb[MX_BN];
    __shared__ uint8_t  sh_cok[MX_BN];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int tx   = tid & 15;   /* 0..15 -> cols tx, tx+16, tx+32, tx+48 = 64 cols */
    const int ty   = tid >> 4;   /* 0..7  -> 4 rows each = 32 rows */

    const int r0   = (int)blockIdx.x * MX_RM_FDOT2;
    const int rend = min(r0 + MX_RM_FDOT2, m.T);
    const int n0   = (int)blockIdx.y * MX_BN;

    const int live  = max(0, min(off[m.experts], m.T));
    const int lrend = min(rend, live);
    if (rend > lrend) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = r0 + ty * 4 + ri;
            if (r >= lrend && r < rend) {
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const int n = n0 + tx * 4 + ci;
                    if (n < m.N) y[(long)r * m.yr + n] = (uint16_t)0;
                }
            }
        }
    }
    const int first_live = max(0, min(off[0], live));
    if (lrend <= first_live) return;

    /* Populate bit-exact E4M3->f16 and packed 2xE2M1->f16x2 LUTs (1.5 KiB LDS). */
    sh_e4m3_h[tid]       = (uint16_t)(mx_pk_f16(mx_e4m3_f32((uint32_t)tid), 0.f) & 0xFFFFu);
    sh_e4m3_h[tid + 128] = (uint16_t)(mx_pk_f16(mx_e4m3_f32((uint32_t)(tid + 128)), 0.f) & 0xFFFFu);
    {
        const uint32_t b0 = (uint32_t)tid;
        const uint32_t b1 = (uint32_t)(tid + 128);
        sh_e2m1_h2[b0] = mx_pk_f16(mx_e2m1_f32(b0 & 15u), mx_e2m1_f32(b0 >> 4));
        sh_e2m1_h2[b1] = mx_pk_f16(mx_e2m1_f32(b1 & 15u), mx_e2m1_f32(b1 >> 4));
    }
    __syncthreads();

    const int fy = m.N / m.parts;
    /* Coalesced 64B cache-line W loader: 4 consecutive lanes (sub=0..3) read uint4 (16B each)
     * across 32 rows (row_w0 = 0..31) and 32 rows (row_w1 = 32..63). */
    const int row_w0 = tid >> 2;      /* 0..31 */
    const int row_w1 = row_w0 + 32;   /* 32..63 */
    const int sub    = tid & 3;       /* 0..3 */

    const int n_w0    = n0 + row_w0;
    const bool cin_w0 = n_w0 < m.N;
    const int part_w0 = cin_w0 ? (n_w0 / fy) : 0;
    const int wth_w0  = cin_w0 ? (n_w0 % fy) : 0;

    const int n_w1    = n0 + row_w1;
    const bool cin_w1 = n_w1 < m.N;
    const int part_w1 = cin_w1 ? (n_w1 / fy) : 0;
    const int wth_w1  = cin_w1 ? (n_w1 % fy) : 0;

    /* Per-class row index and column-valid flag, as named scalars: indexing a private array
     * with the runtime class put it in scratch (rocprofv3, J175: 84 B scratch per lane). */
    const int fc_c0 = m.n[0] / m.parts, fc_c1 = m.n[1] / m.parts;
    const int  wn_w0_c0 = part_w0 * fc_c0 + wth_w0, wn_w0_c1 = part_w0 * fc_c1 + wth_w0;
    const int  wn_w1_c0 = part_w1 * fc_c0 + wth_w1, wn_w1_c1 = part_w1 * fc_c1 + wth_w1;
    const bool cok_w0_c0 = cin_w0 && (wth_w0 < fc_c0), cok_w0_c1 = cin_w0 && (wth_w0 < fc_c1);
    const bool cok_w1_c0 = cin_w1 && (wth_w1 < fc_c0), cok_w1_c1 = cin_w1 && (wth_w1 < fc_c1);

    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r0) lo = mid; else hi = mid;
    }

    for (int e = lo; e < m.experts; ++e) {
        const int s   = off[e];
        const int end = min(off[e + 1], live);
        if (s >= lrend) break;
        if (end <= r0) continue;
        const int rs = max(s, r0), re = min(end, lrend);
        if (re <= rs) continue;

        const int cls = e & 1;
        const int kc  = m.k[cls];
        const bool cok0 = cls ? cok_w0_c1 : cok_w0_c0;
        const bool cok1 = cls ? cok_w1_c1 : cok_w1_c0;
        const int  wn0  = cls ? wn_w0_c1 : wn_w0_c0;
        const int  wn1  = cls ? wn_w1_c1 : wn_w1_c0;
        const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
        const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

        if (tid < MX_RM_FDOT2) {
            const int r = r0 + tid;
            int t = -1;
            if (r >= rs && r < re) {
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int tt = m.sorted_a ? r : (sv / m.topk);
                    if (tt < m.Arows) t = tt;
                }
            }
            sh_ar[tid] = t;
        }
        if (sub == 0) {
            sh_cok[row_w0] = cok0 ? (uint8_t)1 : (uint8_t)0;
            sh_cok[row_w1] = cok1 ? (uint8_t)1 : (uint8_t)0;
        }
        __syncthreads();

        const uint8_t* wrow0 = wbase + (long)(cok0 ? wn0 : 0) * m.wrow[cls];
        const uint8_t* srow0 = sbase + (long)(cok0 ? wn0 : 0) * m.srow[cls];
        const uint8_t* wrow1 = wbase + (long)(cok1 ? wn1 : 0) * m.wrow[cls];
        const uint8_t* srow1 = sbase + (long)(cok1 ? wn1 : 0) * m.srow[cls];
        const int ar_a = sh_ar[row_w0];
        const uint8_t* ap_a = (ar_a >= 0) ? (aq + (long)ar_a * m.ar) : nullptr;

        float total[4][4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri)
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) total[ri][ci] = 0.f;

        const int r_base = ty * 4;
        const int c_base = tx;       /* interleaved: cols c_base + 16 * ci */
        const int lbase  = lane & ~3;
        const int woff   = 4 * sub;

        for (int kb = 0; kb < kc; kb += 128) {
            /* 100% coalesced 64B cache-line loads for W[64][128] + 4B E8M0 scales. */
            uint4 w0_16 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_16 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_4 = 0x7f7f7f7fu;
            uint32_t s1_4 = 0x7f7f7f7fu;
            if (cok0) {
                __builtin_memcpy(&w0_16, wrow0 + (kb >> 1) + 16 * sub, 16);
                if (sub == 0) __builtin_memcpy(&s0_4, srow0 + (kb >> 5), 4);
            }
            if (cok1) {
                __builtin_memcpy(&w1_16, wrow1 + (kb >> 1) + 16 * sub, 16);
                if (sub == 0) __builtin_memcpy(&s1_4, srow1 + (kb >> 5), 4);
            }
            if (tid < MX_RM_FDOT2)
                sh_act[tid] = (sh_ar[tid] >= 0) ? as[(long)sh_ar[tid] * m.asr + (kb >> 7)] : 0.f;

/* Rolled: unrolling the 4 scale groups let the compiler software-pipeline them and use all
                 * 256 VGPRs (4 waves/SIMD, 25 % occupancy, 65 % of wave cycles waiting -- J175). */
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                /* Coalesced 32B sector loads for A[32][32] -> sh_a[32][16] (f16x2). */
                uint2 a8 = make_uint2(0u, 0u);
                if (ap_a) __builtin_memcpy(&a8, ap_a + kb + 32 * g + 8 * sub, 8);
                sh_a[row_w0][woff + 0] = (uint32_t)sh_e4m3_h[a8.x & 255u] |
                                         ((uint32_t)sh_e4m3_h[(a8.x >> 8) & 255u] << 16);
                sh_a[row_w0][woff + 1] = (uint32_t)sh_e4m3_h[(a8.x >> 16) & 255u] |
                                         ((uint32_t)sh_e4m3_h[a8.x >> 24] << 16);
                sh_a[row_w0][woff + 2] = (uint32_t)sh_e4m3_h[a8.y & 255u] |
                                         ((uint32_t)sh_e4m3_h[(a8.y >> 8) & 255u] << 16);
                sh_a[row_w0][woff + 3] = (uint32_t)sh_e4m3_h[(a8.y >> 16) & 255u] |
                                         ((uint32_t)sh_e4m3_h[a8.y >> 24] << 16);

                /* Unpack group g (16B per row) from register-held uint4 into sh_w[64][16]. */
                const int src = lbase + g;
                const uint32_t x0 = (uint32_t)__shfl((int)w0_16.x, src, 32);
                const uint32_t y0 = (uint32_t)__shfl((int)w0_16.y, src, 32);
                const uint32_t z0 = (uint32_t)__shfl((int)w0_16.z, src, 32);
                const uint32_t w0v = (uint32_t)__shfl((int)w0_16.w, src, 32);
                const uint32_t b0 = (sub == 0) ? x0 : (sub == 1) ? y0 : (sub == 2) ? z0 : w0v;
                sh_w[row_w0][woff + 0] = sh_e2m1_h2[b0 & 255u];
                sh_w[row_w0][woff + 1] = sh_e2m1_h2[(b0 >> 8) & 255u];
                sh_w[row_w0][woff + 2] = sh_e2m1_h2[(b0 >> 16) & 255u];
                sh_w[row_w0][woff + 3] = sh_e2m1_h2[b0 >> 24];

                const uint32_t x1 = (uint32_t)__shfl((int)w1_16.x, src, 32);
                const uint32_t y1 = (uint32_t)__shfl((int)w1_16.y, src, 32);
                const uint32_t z1 = (uint32_t)__shfl((int)w1_16.z, src, 32);
                const uint32_t w1v = (uint32_t)__shfl((int)w1_16.w, src, 32);
                const uint32_t b1 = (sub == 0) ? x1 : (sub == 1) ? y1 : (sub == 2) ? z1 : w1v;
                sh_w[row_w1][woff + 0] = sh_e2m1_h2[b1 & 255u];
                sh_w[row_w1][woff + 1] = sh_e2m1_h2[(b1 >> 8) & 255u];
                sh_w[row_w1][woff + 2] = sh_e2m1_h2[(b1 >> 16) & 255u];
                sh_w[row_w1][woff + 3] = sh_e2m1_h2[b1 >> 24];

                if (sub == 0) {
                    sh_sb[row_w0] = cok0 ? mx_e8m0((s0_4 >> (8 * g)) & 0xFFu) : 0.f;
                    sh_sb[row_w1] = cok1 ? mx_e8m0((s1_4 >> (8 * g)) & 0xFFu) : 0.f;
                }
                __syncthreads();

                float sub_acc[4][4];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) sub_acc[ri][ci] = 0.f;

                /* Same accumulation order as one K-pair at a time (k2 = 0..15 ascending per
                 * output): each uint4 holds K-pairs 4*k4 .. 4*k4+3, consumed x, y, z, w. */
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    uint4 av[4], wv[4];
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri)
                        av[ri] = *reinterpret_cast<const uint4*>(&sh_a[r_base + ri][4 * k4]);
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci)
                        wv[ci] = *reinterpret_cast<const uint4*>(&sh_w[c_base + 16 * ci][4 * k4]);
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            float acc = sub_acc[ri][ci];
                            acc = mx_fdot2(acc, av[ri].x, wv[ci].x);
                            acc = mx_fdot2(acc, av[ri].y, wv[ci].y);
                            acc = mx_fdot2(acc, av[ri].z, wv[ci].z);
                            acc = mx_fdot2(acc, av[ri].w, wv[ci].w);
                            sub_acc[ri][ci] = acc;
                        }
                }

                const float act0 = sh_act[r_base + 0];
                const float act1 = sh_act[r_base + 1];
                const float act2 = sh_act[r_base + 2];
                const float act3 = sh_act[r_base + 3];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const float sb = sh_sb[c_base + 16 * ci];
                    total[0][ci] += (sub_acc[0][ci] * act0) * sb;
                    total[1][ci] += (sub_acc[1][ci] * act1) * sb;
                    total[2][ci] += (sub_acc[2][ci] * act2) * sb;
                    total[3][ci] += (sub_acc[3][ci] * act3) * sb;
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = r0 + ty * 4 + ri;
            if (r < rs || r >= re) continue;
            const bool a_ok = sh_ar[ty * 4 + ri] >= 0;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int n = n0 + tx + 16 * ci;
                if (n < m.N)
                    y[(long)r * m.yr + n] = (sh_cok[tx + 16 * ci] && a_ok)
                        ? r2d::f32_to_bf16(total[ri][ci])
                        : (uint16_t)0;
            }
        }
        __syncthreads();
    }
}

/* Large-batch / prefill 16x64 r2d::mma kernel (kept for reference / fallback). */
[[maybe_unused]] __global__ __launch_bounds__(32 * MX_WAVES) void mx_moe_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int h = lane >> 4, c = lane & 15;
    const int r0 = blockIdx.x * MX_RM, rend = min(r0 + MX_RM, m.T);
    const int n = blockIdx.y * MX_BN + 16 * wave + c;
    const bool col_in = n < m.N;
    const int fy = m.N / m.parts;
    const int part = col_in ? n / fy : 0, within = col_in ? n % fy : 0;
    int fc[2], wn[2];
    bool cok[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        fc[q] = m.n[q] / m.parts;
        wn[q] = part * fc[q] + within;
        cok[q] = col_in && within < fc[q];
    }
    const int live = max(0, min(off[m.experts], m.T));
    const int lrend = min(rend, live);
    if (col_in && rend > lrend) {
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) {
            const int r = r0 + 2 * ee + h;
            if (r >= lrend && r < rend) y[(long)r * m.yr + n] = (uint16_t)0;
        }
    }
    const int first_live = max(0, min(off[0], live));
    if (lrend <= first_live) return;
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r0) lo = mid; else hi = mid;
    }
    for (int e = lo; e < m.experts; ++e) {
        const int s = off[e];
        const int end = min(off[e + 1], live);
        if (s >= lrend) break;
        if (end <= r0) continue;
        const int rs = max(s, r0), re = min(end, lrend);
        if (re <= rs) continue;
        const int cls = e & 1, kc = m.k[cls];
        const int ra = r0 + c;
        int ar = -1;
        if (ra >= rs && ra < re) {
            const int sv = sorted[ra];
            if (sv >= 0) {
                const int t = m.sorted_a ? ra : sv / m.topk;
                if (t < m.Arows) ar = t;
            }
        }
        const uint8_t* ap = ar >= 0 ? aq + (long)ar * m.ar : nullptr;
        int asrow[8];
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) {
            const int r = r0 + 2 * ee + h;
            int t = -1;
            if (r >= rs && r < re) {
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int tt = m.sorted_a ? r : sv / m.topk;
                    if (tt < m.Arows) t = tt;
                }
            }
            asrow[ee] = t;
        }
        const uint8_t* wrow = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1) +
                              (long)(cok[cls] ? wn[cls] : 0) * m.wrow[cls];
        const uint8_t* srow = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1) +
                              (long)(cok[cls] ? wn[cls] : 0) * m.srow[cls];
        float total[8];
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) total[ee] = 0.f;
        for (int kb = 0; kb < kc; kb += 128) {
            float act[8];
#pragma unroll
            for (int ee = 0; ee < 8; ++ee)
                act[ee] = asrow[ee] >= 0 ? as[(long)asrow[ee] * m.asr + kb / 128] : 1.f;
            unsigned exps = 0x7f7f7f7fu;
            __builtin_memcpy(&exps, srow + kb / 32, 4);
            float amax = 0.f;
#pragma unroll
            for (int ee = 0; ee < 8; ++ee) amax = max(amax, act[ee]);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t fa[2][8], fw[2][8];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int k = kb + 32 * g + 16 * t;
                    uint4 av = make_uint4(0, 0, 0, 0);
                    if (ap) __builtin_memcpy(&av, ap + k, 16);
                    const uint32_t a4[4] = { av.x, av.y, av.z, av.w };
                    unsigned dw0, dw1;
                    __builtin_memcpy(&dw0, wrow + (k >> 1), 4);
                    __builtin_memcpy(&dw1, wrow + (k >> 1) + 4, 4);
                    union { v16bf f; uint32_t u[8]; } qa, qw;
                    qa.f = r2d::deq16_e4m3(a4);
                    qw.f = mx_wfrag(dw0, dw1);
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        fa[t][d] = qa.u[d];
                        fw[t][d] = qw.u[d];
                    }
                }
                const float sb = mx_e8m0((exps >> (8 * g)) & 0xFFu);
                v8f sub;
                if (__any(sb * amax > 1.f)) {
                    union { float f[8]; v8f v; } q;
                    mx_exact8(fa, fw, h, q.f);
                    sub = q.v;
                } else {
                    union { float f[8]; v8f v; } q;
                    q.v = (v8f)(0.f);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        union { uint32_t u[8]; v16bf f; } ua, uw;
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            ua.u[d] = fa[t][d];
                            uw.u[d] = fw[t][d];
                        }
                        q.v += r2d::mma(ua.f, uw.f, (v8f)(0.f));
                    }
                    sub = q.v;
                }
#pragma unroll
                for (int ee = 0; ee < 8; ++ee) total[ee] += (sub[ee] * act[ee]) * sb;
            }
        }
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) {
            const int r = r0 + 2 * ee + h;
            if (r < rs || r >= re || !col_in) continue;
            y[(long)r * m.yr + n] = (cok[cls] && asrow[ee] >= 0) ? r2d::f32_to_bf16(total[ee])
                                                                 : (uint16_t)0;
        }
    }
}

/* Native gfx1030 F32 tiled prefill/batched MXFP4 MoE kernel (replaces emulated BF16 WMMA):
 * 4 waves x 32 lanes = 128 threads own MX_RM_F32 (8) sorted rows by MX_BN_F32 (16) output cols.
 * Each 32-K E8M0 scale group cooperatively loads the 8 activation rows once into LDS (sh_a[8][32])
 * via a 256-entry E4M3 LUT, then each wave multiplies against 4 weight columns decoded via a
 * 16-entry E2M1 LUT in native F32 with exact (sub * act) * sb order. */
[[maybe_unused]] __global__ __launch_bounds__(128) void mx_moe_tiled_f32_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    __shared__ float sh_e4m3[256];
    __shared__ float sh_e2m1[16];
    __shared__ float sh_a[MX_RM_F32][32];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    sh_e4m3[tid]       = mx_e4m3_f32((uint32_t)tid);
    sh_e4m3[tid + 128] = mx_e4m3_f32((uint32_t)(tid + 128));
    if (tid < 16) sh_e2m1[tid] = mx_e2m1_f32((uint32_t)tid);
    __syncthreads();

    const int r0 = (int)blockIdx.x * MX_RM_F32;
    const int rend = min(r0 + MX_RM_F32, m.T);
    const int n_base = (int)blockIdx.y * MX_BN_F32 + wave * MX_COLS_W;

    const int live = max(0, min(off[m.experts], m.T));
    const int lrend = min(rend, live);
    if (rend > lrend && lane == 0) {
        for (int r = lrend; r < rend; ++r) {
#pragma unroll
            for (int nc = 0; nc < MX_COLS_W; ++nc) {
                const int n = n_base + nc;
                if (n < m.N) y[(long)r * m.yr + n] = (uint16_t)0;
            }
        }
    }
    const int first_live = max(0, min(off[0], live));
    if (lrend <= first_live) return;

    const int fy = m.N / m.parts;
    int fc[2];
    fc[0] = m.n[0] / m.parts;
    fc[1] = m.n[1] / m.parts;

    int wn[2][MX_COLS_W];
    bool cok[2][MX_COLS_W];
#pragma unroll
    for (int nc = 0; nc < MX_COLS_W; ++nc) {
        const int n = n_base + nc;
        const bool cin = n < m.N;
        const int part = cin ? (n / fy) : 0;
        const int within = cin ? (n % fy) : 0;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            wn[q][nc] = part * fc[q] + within;
            cok[q][nc] = cin && within < fc[q];
        }
    }

    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r0) lo = mid; else hi = mid;
    }

    for (int e = lo; e < m.experts; ++e) {
        const int s = off[e];
        const int end = min(off[e + 1], live);
        if (s >= lrend) break;
        if (end <= r0) continue;
        const int rs = max(s, r0), re = min(end, lrend);
        if (re <= rs) continue;

        const int cls = e & 1;
        const int kc = m.k[cls];
        const int ee0 = rs - r0;
        const int ee1 = re - r0;

        int asrow[MX_RM_F32];
        const uint8_t* ap[MX_RM_F32];
#pragma unroll
        for (int ee = 0; ee < MX_RM_F32; ++ee) {
            int t = -1;
            if (ee >= ee0 && ee < ee1) {
                const int r = r0 + ee;
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int tt = m.sorted_a ? r : (sv / m.topk);
                    if (tt < m.Arows) t = tt;
                }
            }
            asrow[ee] = t;
            ap[ee] = t >= 0 ? (aq + (long)t * m.ar) : nullptr;
        }

        const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
        const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);
        const uint8_t* wrow[MX_COLS_W];
        const uint8_t* srow[MX_COLS_W];
#pragma unroll
        for (int nc = 0; nc < MX_COLS_W; ++nc) {
            const int wi = cok[cls][nc] ? wn[cls][nc] : 0;
            wrow[nc] = wbase + (long)wi * m.wrow[cls];
            srow[nc] = sbase + (long)wi * m.srow[cls];
        }

        float total[MX_RM_F32][MX_COLS_W];
#pragma unroll
        for (int ee = 0; ee < MX_RM_F32; ++ee)
#pragma unroll
            for (int nc = 0; nc < MX_COLS_W; ++nc) total[ee][nc] = 0.0f;

        for (int kb = 0; kb < kc; kb += 128) {
            float act[MX_RM_F32];
#pragma unroll
            for (int ee = 0; ee < MX_RM_F32; ++ee)
                act[ee] = asrow[ee] >= 0 ? as[(long)asrow[ee] * m.asr + (kb >> 7)] : 0.0f;

            unsigned exps[MX_COLS_W];
            uint32_t wword[MX_COLS_W];
#pragma unroll
            for (int nc = 0; nc < MX_COLS_W; ++nc) {
                exps[nc] = 0x7f7f7f7fu;
                wword[nc] = 0u;
                if (cok[cls][nc]) {
                    __builtin_memcpy(&exps[nc], srow[nc] + (kb >> 5), 4);
                    if (lane < 16) __builtin_memcpy(&wword[nc], wrow[nc] + (kb >> 1) + 4 * lane, 4);
                }
            }

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                /* 4 waves cooperatively load 8 activation rows x 32 K-elements into LDS. */
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int ee = wave * 2 + u;
                    sh_a[ee][lane] = ap[ee] ? sh_e4m3[ap[ee][kb + 32 * g + lane]] : 0.0f;
                }
                __syncthreads();

                float af_row[MX_RM_F32];
#pragma unroll
                for (int ee = 0; ee < MX_RM_F32; ++ee)
                    af_row[ee] = (ee >= ee0 && ee < ee1) ? sh_a[ee][lane] : 0.0f;

#pragma unroll
                for (int nc = 0; nc < MX_COLS_W; ++nc) {
                    if (!cok[cls][nc]) continue;
                    const uint32_t wg = (uint32_t)__shfl((int)wword[nc], 4 * g + (lane >> 3), 32);
                    const float wf = sh_e2m1[(wg >> (4u * (lane & 7))) & 15u];
                    const float sb = mx_e8m0((exps[nc] >> (8 * g)) & 0xFFu);
                    for (int ee = ee0; ee < ee1; ++ee) {
                        if (asrow[ee] >= 0) {
                            const float sub = r2d_wave_sum(wf * af_row[ee]);
                            total[ee][nc] += (sub * act[ee]) * sb;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (lane == 0) {
            for (int ee = ee0; ee < ee1; ++ee) {
                const int r = r0 + ee;
#pragma unroll
                for (int nc = 0; nc < MX_COLS_W; ++nc) {
                    const int n = n_base + nc;
                    if (n < m.N)
                        y[(long)r * m.yr + n] = (cok[cls][nc] && asrow[ee] >= 0)
                            ? r2d::f32_to_bf16(total[ee][nc])
                            : (uint16_t)0;
                }
            }
        }
    }
}

/* Native gfx1030 wave32 4-lane sub-grouped v_dot2_f32_f16 decode kernel for small/decode batches
 * ((long)m.T <= 4L * m.experts && m.experts <= 256):
 * 4 waves x 32 lanes = 128 threads; each wave computes COLS_W output columns (COLS_W=2 for N<2048,
 * COLS_W=4 for N>=2048 to halve empty-expert blocks and activation loads).
 * Within each wave32, 8 groups of 4 consecutive lanes process 8 E8M0 blocks (256 K-elements) in
 * parallel: each lane loads 1 coalesced uint32_t of W (128B/wave, ZERO weight shuffles) and 1
 * coalesced uint2 of A (256B/wave), runs 4x bit-exact FP16 v_dot2_f32_f16, reduces its 32-K group
 * with just 2 xor-shuffles (<2>, <1>), and folds (sub * act) * sb once per group with only a single
 * 3-shuffle reduction (<16>, <8>, <4>) at the end of K. Double-buffers 256-K W+scales across steps. */
template <int COLS_W>
__global__ __launch_bounds__(128) void mx_moe_decode_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ uint32_t sh_e2m1_h2[256];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int n0 = (int)blockIdx.y * (4 * COLS_W) + wave * COLS_W;
    const int live = max(0, min(off[m.experts], m.T));
    if ((int)blockIdx.x == m.experts) {
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            const int n = n0 + nc;
            if (n < m.N) {
                for (int r = live + lane; r < m.T; r += 32) y[(long)r * m.yr + n] = (uint16_t)0;
            }
        }
        return;
    }
    const int e = (int)blockIdx.x;
    const int s = max(0, off[e]);
    const int end = min(off[e + 1], live);
    if (end <= s) return;

    sh_e4m3_h[tid]       = (uint16_t)(mx_pk_f16(mx_e4m3_f32((uint32_t)tid), 0.f) & 0xFFFFu);
    sh_e4m3_h[tid + 128] = (uint16_t)(mx_pk_f16(mx_e4m3_f32((uint32_t)(tid + 128)), 0.f) & 0xFFFFu);
    {
        const uint32_t b0 = (uint32_t)tid;
        const uint32_t b1 = (uint32_t)(tid + 128);
        sh_e2m1_h2[b0] = mx_pk_f16(mx_e2m1_f32(b0 & 15u), mx_e2m1_f32(b0 >> 4));
        sh_e2m1_h2[b1] = mx_pk_f16(mx_e2m1_f32(b1 & 15u), mx_e2m1_f32(b1 >> 4));
    }
    __syncthreads();

    if (n0 >= m.N) return;

    const int cls = e & 1, kc = m.k[cls];
    const int fy = m.N / m.parts;
    const int fc = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    bool cok[COLS_W];
    const uint8_t* wrow[COLS_W];
    const uint8_t* srow[COLS_W];
    bool any_col = false;
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        const int n = n0 + nc;
        const bool cin = n < m.N;
        const int part = cin ? (n / fy) : 0;
        const int within = cin ? (n % fy) : 0;
        cok[nc] = cin && (within < fc);
        if (cin && !cok[nc]) {
            for (int r = s + lane; r < end; r += 32) y[(long)r * m.yr + n] = (uint16_t)0;
        }
        any_col = any_col || cok[nc];
        const int wn = cok[nc] ? (part * fc + within) : 0;
        wrow[nc] = wbase + (long)wn * m.wrow[cls];
        srow[nc] = sbase + (long)wn * m.srow[cls];
    }
    if (!any_col) return;

    const int grp    = lane >> 2;   /* 0..7 -> 32-K E8M0 scale group */
    const int blk128 = lane >> 4;   /* 0..1 -> 128-K activation scale group */
    const bool grp_lead = (lane & 3) == 0;

    for (int rb = s; rb < end; rb += 4) {
        const int nr = min(4, end - rb);
        int ar[4];
        const uint8_t* ap[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = -1;
            if (i < nr) {
                const int sv = sorted[rb + i];
                if (sv >= 0) {
                    const int tt = m.sorted_a ? (rb + i) : (sv / m.topk);
                    if (tt < m.Arows) t = tt;
                }
            }
            ar[i] = t;
            ap[i] = t >= 0 ? aq + (long)t * m.ar : nullptr;
        }
        float total[COLS_W][4];
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc)
#pragma unroll
            for (int i = 0; i < 4; ++i) total[nc][i] = 0.f;

        const int kc256 = kc & ~255;
        if (kc256 > 0) {
            uint2 exps_cur[COLS_W];
            uint32_t w_cur[COLS_W];
#pragma unroll
            for (int nc = 0; nc < COLS_W; ++nc) {
                exps_cur[nc] = make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
                w_cur[nc] = 0u;
                if (cok[nc]) {
                    __builtin_memcpy(&exps_cur[nc], srow[nc], 8);
                    __builtin_memcpy(&w_cur[nc], wrow[nc] + 4 * lane, 4);
                }
            }
            for (int kb = 0; kb < kc256; kb += 256) {
                uint2 exps_nxt[COLS_W];
                uint32_t w_nxt[COLS_W];
                if (kb + 256 < kc256) {
                    const int kbn = kb + 256;
#pragma unroll
                    for (int nc = 0; nc < COLS_W; ++nc) {
                        exps_nxt[nc] = make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
                        w_nxt[nc] = 0u;
                        if (cok[nc]) {
                            __builtin_memcpy(&exps_nxt[nc], srow[nc] + (kbn >> 5), 8);
                            __builtin_memcpy(&w_nxt[nc], wrow[nc] + (kbn >> 1) + 4 * lane, 4);
                        }
                    }
                }
                for (int i = 0; i < nr; ++i) {
                    if (!ap[i]) continue;
                    uint2 a8;
                    __builtin_memcpy(&a8, ap[i] + kb + 8 * lane, 8);
                    const uint32_t ah0 = (uint32_t)sh_e4m3_h[a8.x & 255u] |
                                         ((uint32_t)sh_e4m3_h[(a8.x >> 8) & 255u] << 16);
                    const uint32_t ah1 = (uint32_t)sh_e4m3_h[(a8.x >> 16) & 255u] |
                                         ((uint32_t)sh_e4m3_h[a8.x >> 24] << 16);
                    const uint32_t ah2 = (uint32_t)sh_e4m3_h[a8.y & 255u] |
                                         ((uint32_t)sh_e4m3_h[(a8.y >> 8) & 255u] << 16);
                    const uint32_t ah3 = (uint32_t)sh_e4m3_h[(a8.y >> 16) & 255u] |
                                         ((uint32_t)sh_e4m3_h[a8.y >> 24] << 16);
                    const float ai = as[(long)ar[i] * m.asr + (kb >> 7) + blk128];
#pragma unroll
                    for (int nc = 0; nc < COLS_W; ++nc) {
                        if (!cok[nc]) continue;
                        const uint32_t wv = w_cur[nc];
                        float sub = mx_fdot2(0.f, ah0, sh_e2m1_h2[wv & 255u]);
                        sub = mx_fdot2(sub, ah1, sh_e2m1_h2[(wv >> 8) & 255u]);
                        sub = mx_fdot2(sub, ah2, sh_e2m1_h2[(wv >> 16) & 255u]);
                        sub = mx_fdot2(sub, ah3, sh_e2m1_h2[wv >> 24]);
                        sub += r2d_xor_lane<2>(sub);
                        sub += r2d_xor_lane<1>(sub);
                        if (grp_lead) {
                            const unsigned ew = (grp < 4) ? exps_cur[nc].x : exps_cur[nc].y;
                            const float sb = mx_e8m0((ew >> (8 * (grp & 3))) & 0xFFu);
                            total[nc][i] += (sub * ai) * sb;
                        }
                    }
                }
                if (kb + 256 < kc256) {
#pragma unroll
                    for (int nc = 0; nc < COLS_W; ++nc) {
                        exps_cur[nc] = exps_nxt[nc];
                        w_cur[nc] = w_nxt[nc];
                    }
                }
            }
        }
        /* Tail 128 K-elements (when kc % 256 == 128): lanes 0..15 cover all 4 E8M0 groups. */
        if (kc256 < kc) {
            const int kb = kc256;
            unsigned exps_t[COLS_W];
            uint32_t w_t[COLS_W];
#pragma unroll
            for (int nc = 0; nc < COLS_W; ++nc) {
                exps_t[nc] = 0x7f7f7f7fu;
                w_t[nc] = 0u;
                if (cok[nc]) {
                    __builtin_memcpy(&exps_t[nc], srow[nc] + (kb >> 5), 4);
                    if (lane < 16) __builtin_memcpy(&w_t[nc], wrow[nc] + (kb >> 1) + 4 * lane, 4);
                }
            }
            for (int i = 0; i < nr; ++i) {
                if (!ap[i]) continue;
                uint2 a8 = make_uint2(0u, 0u);
                if (lane < 16) __builtin_memcpy(&a8, ap[i] + kb + 8 * lane, 8);
                const uint32_t ah0 = (uint32_t)sh_e4m3_h[a8.x & 255u] |
                                     ((uint32_t)sh_e4m3_h[(a8.x >> 8) & 255u] << 16);
                const uint32_t ah1 = (uint32_t)sh_e4m3_h[(a8.x >> 16) & 255u] |
                                     ((uint32_t)sh_e4m3_h[a8.x >> 24] << 16);
                const uint32_t ah2 = (uint32_t)sh_e4m3_h[a8.y & 255u] |
                                     ((uint32_t)sh_e4m3_h[(a8.y >> 8) & 255u] << 16);
                const uint32_t ah3 = (uint32_t)sh_e4m3_h[(a8.y >> 16) & 255u] |
                                     ((uint32_t)sh_e4m3_h[a8.y >> 24] << 16);
                const float ai = as[(long)ar[i] * m.asr + (kb >> 7)];
#pragma unroll
                for (int nc = 0; nc < COLS_W; ++nc) {
                    if (!cok[nc]) continue;
                    const uint32_t wv = w_t[nc];
                    float sub = mx_fdot2(0.f, ah0, sh_e2m1_h2[wv & 255u]);
                    sub = mx_fdot2(sub, ah1, sh_e2m1_h2[(wv >> 8) & 255u]);
                    sub = mx_fdot2(sub, ah2, sh_e2m1_h2[(wv >> 16) & 255u]);
                    sub = mx_fdot2(sub, ah3, sh_e2m1_h2[wv >> 24]);
                    sub += r2d_xor_lane<2>(sub);
                    sub += r2d_xor_lane<1>(sub);
                    if (lane < 16 && grp_lead) {
                        const float sb = mx_e8m0((exps_t[nc] >> (8 * grp)) & 0xFFu);
                        total[nc][i] += (sub * ai) * sb;
                    }
                }
            }
        }
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            if (!cok[nc]) continue;
            const int n = n0 + nc;
            for (int i = 0; i < nr; ++i) {
                float sum = total[nc][i];
                sum += r2d_xor_lane<16>(sum);
                sum += r2d_xor_lane<8>(sum);
                sum += r2d_xor_lane<4>(sum);
                if (lane == 0)
                    y[(long)(rb + i) * m.yr + n] = (ar[i] >= 0)
                        ? r2d::f32_to_bf16(sum)
                        : (uint16_t)0;
            }
        }
    }
}

/* The expert-parity table a weight or exponent plane is stored in: [e][n][k] with the parity's
 * own n and k, `bits` wide, and either a pointer table or one plane per (ne + 1 - q) / 2 experts. */
int mx_table(const RadTensor* t, uint32_t dtype, int bits, long experts, long n, long k,
             long* step, int* row) {
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != n || t->shape[2] != k || t->stride[2] != 1 || t->stride[1] < k ||
        (t->stride[1] * bits) % 8 || t->stride[1] * bits / 8 > INT_MAX)
        return R2D_NO(RAD_E_SHAPE);
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return R2D_NO(RAD_E_STRIDE);
    *step = t->stride[0] * bits / 8;
    *row = (int)(t->stride[1] * bits / 8);
    return RAD_OK;
}

int mx_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R2D_NO(RAD_E_INVAL);
    const RadTensor* aq = rad_arg_in(a, 0);
    const RadTensor* as = rad_arg_in(a, 1);
    const RadTensor* sorted = rad_arg_in(a, 4);
    const RadTensor* off = rad_arg_in(a, 5);
    const RadTensor* y = rad_arg_in(a, 8);
    if (!aq || !as || !sorted || !off || !y) return R2D_NO(RAD_E_INVAL);
    MxMeta m{};
    const long n0 = r2d_geti_or(a, "N", 0), k0 = r2d_geti_or(a, "K", 0);
    const long nn[2] = { n0, r2d_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, r2d_geti_or(a, "K_odd", k0) };
    const long ne = r2d_geti_or(a, "n_expert", 0), top = r2d_geti_or(a, "top_k", 0),
               parts = r2d_geti_or(a, "parts", 1);
    /* `group` is the activation scale's block along K (one f32 per 128 values), not the MX
     * format's 32-value exponent group, which is fixed and not a parameter. */
    if (ne < 2 || ne > 512 || top < 1 || top > ne || parts < 1 || parts > INT_MAX ||
        r2d_geti_or(a, "group", 0) != MX_AS_GROUP)
        return R2D_NO(RAD_E_SHAPE);
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > INT_MAX - 16 || kk[q] < 128 || kk[q] > INT_MAX || kk[q] % 128 ||
            nn[q] % parts)
            return R2D_NO(RAD_E_SHAPE);
        m.n[q] = (int)nn[q];
        m.k[q] = (int)kk[q];
        int rc = mx_table(w[q], RAD_FP4E2M1, 4, (ne + 1 - q) / 2, nn[q], kk[q], &m.wstep[q],
                          &m.wrow[q]);
        if (rc < 0) return rc;
        const uint32_t dt = s[q] ? s[q]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return R2D_NO(RAD_E_DTYPE);
        rc = mx_table(s[q], dt, 8, (ne + 1 - q) / 2, nn[q], kk[q] / 32, &m.sstep[q], &m.srow[q]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] != m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] != m.K / 128 || as->stride[1] != 1 || as->stride[0] < m.K / 128 ||
        y->rank != 2 || y->shape[0] < 1 || y->shape[0] > INT_MAX || y->shape[1] != m.N ||
        y->stride[1] != 1 || y->stride[0] < m.N || sorted->rank != 1 || sorted->stride[0] != 1 ||
        sorted->shape[0] < y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1)
        return R2D_NO(RAD_E_SHAPE);
    const char* ord = r2d_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return R2D_NO(RAD_E_INVAL);
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)y->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return R2D_NO(RAD_E_SHAPE);
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = (int)parts;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = y->stride[0];
    hipStream_t st = (hipStream_t)stream;
    const bool dec_narrow = m.N < 2048;
    const long gy_dec = dec_narrow ? (((long)m.N + 7) / 8) : (((long)m.N + 15) / 16);
    if ((long)m.T <= 4L * (long)m.experts && m.experts <= 256 && gy_dec >= 1 && gy_dec <= 65535L) {
        if (dec_narrow) {
            hipLaunchKernelGGL((mx_moe_decode_kernel<2>),
                               dim3((unsigned)(m.experts + 1), (unsigned)gy_dec), dim3(128), 0, st,
                               (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                               s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                               (const int*)off->data, (uint16_t*)y->data, m);
        } else {
            hipLaunchKernelGGL((mx_moe_decode_kernel<4>),
                               dim3((unsigned)(m.experts + 1), (unsigned)gy_dec), dim3(128), 0, st,
                               (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                               s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                               (const int*)off->data, (uint16_t*)y->data, m);
        }
    } else {
        const long gx = ((long)m.T + MX_RM_FDOT2 - 1) / MX_RM_FDOT2;
        const long gy = ((long)m.N + MX_BN - 1) / MX_BN;
        if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return R2D_NO(RAD_E_SHAPE);
        hipLaunchKernelGGL(mx_moe_prefill_fdot2_kernel, dim3((unsigned)gx, (unsigned)gy), dim3(128),
                           0, st, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                           s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                           (const int*)off->data, (uint16_t*)y->data, m);
    }
    if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
    return RAD_OK;
}

}  // namespace

extern "C" int r2d_rad_moe_mxfp4(const RadArgs* a, RadStream stream) { return mx_body(a, stream); }
