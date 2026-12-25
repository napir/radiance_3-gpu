/* cdna_gemm_q.hip -- quantised GEMMs (`gemm_nt_q`) for AMD CDNA1 (gfx908, Instinct MI100, Wave64):
 *
 *   1. `i8a8` and `i8a8h` (group 128 or 256):
 *      Uses CDNA1's native `__builtin_amdgcn_mfma_i32_16x16x16i8`.
 *      Hardware Wave64 layout (r = lane & 15, g = lane >> 4 in 0..3):
 *        - A fragment (int32_t): 4 int8 at row m = r, cols k = 4*g + 0..3
 *        - B fragment (int32_t): 4 int8 at col n = r, cols k = 4*g + 0..3
 *        - C/D accum  (v4int)  : 4 int32 at col n = r, rows m = 4*g + 0..3
 *      Reads weights in standard row-major stored order with zero permutation.
 *
 *   2. `w4a16_asym` (group 128, M >= 1):
 *      Uses CDNA1's native `__builtin_amdgcn_mfma_f32_16x16x16f16`.
 *      Each lane loads 2 bytes (4 unsigned nibbles) of canonical row-major `u4` weight at
 *      `k + 4*g`, subtracts the group's integer zero point, converts to `v4half`, and runs
 *      `mfma_f16` against the `f16` activation fragment.
 *
 *   3. `w4a8i8_asym` (group 128, M >= 1):
 *      Uses CDNA1's native `__builtin_amdgcn_mfma_i32_16x16x16i8`.
 *      Each lane loads 2 bytes (4 unsigned nibbles) of canonical row-major `u4` weight at
 *      `k + 4*g`, subtracts the group's integer zero point in int8, packs 4 int8 into an `int32_t`
 *      B fragment, and runs `mfma_i8` against `quant_act_i8g`'s row-major `int8` activation.
 *      Both `w4a16_asym` and `w4a8i8_asym` share `cdna_layout_gemm_nt_q_w4` (`rad_planes_layout`
 *      on operand 3 for the joined `(scale, zero)` view and canonical `[N, K/2]` `u4` codes on
 *      operand 2), so Gemma 4's decode and prefill GEMMs share the exact same weight handles.
 *
 *   4. `fp8a16` (M <= 8) and `fp8a8` (m16 and tiled, group 128):
 *      Uses `mfma_f32_16x16x16f16` (and Wave64 dot2 for M=1..8 matvec) reading canonical E4M3
 *      codes and {128, 128} bf16 block scales.
 */

#include <hip/hip_runtime.h>
#include <cstring>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_fp8_dequant.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_planes.h"

namespace {

enum : int {
    kBlock = 256,
    kWaves = kBlock / kWave   /* 4 waves of 64 per block */
};

/* ---- scale + zero reader for joined `rad.planes` or plain scale tensor ---------------------- */
struct WScaleZero {
    const uint8_t* joined_base;
    const uint8_t* scale;
    const uint8_t* scale2;
    const uint8_t* zero;
    long long s_row_bytes;
    long long s2_row_bytes;
    long long z_row_bytes;
    int sdt;          /* -1 u8, 0 bf16, 1 f16, 2 f32 */
    int s2dt;         /* 0 bf16, 1 f16, 2 f32 */
    int zdt;          /* -4 u4, -3 u2, -2 i8, -1 u8, 0 bf16, 1 f16, 2 f32 */
    int s_row_shift;  /* 0 for per-row (block[0]==1), 7 for 128-row blocks */
    int s_col_shift;  /* 7 for group 128, 8 for group 256 */
    /* The w4 "szj" form (cdna_layout_gemm_nt_q_w4): one u32 a (group, row), group-major
     * [ng][szj_ld], f16 scale low and the f16 of -(1024 + zero) high, in place of the scale and
     * zero planes. */
    const uint32_t* szj;
    long long szj_ld;
};

/* Role names this reader needs, as the little-endian u64 of their first 8 bytes and the mask of
 * the bytes up to and including the NUL ("scale\0", "scale.1\0", "zero\0"). */
__device__ __forceinline__ bool dev_role_is(uint64_t w, uint64_t name, int len_with_nul)
{
    const uint64_t mask = (len_with_nul >= 8) ? ~0ull : ((1ull << (8 * len_with_nul)) - 1ull);
    return (w & mask) == name;
}

/* Fills the scale/zero view from a joined rad.planes blob. Every thread runs it, so it is kept to
 * two dependent load rounds (header, then every entry's role word, dtype and geometry at once)
 * instead of a byte-by-byte string compare per entry. */
static_assert(sizeof(RadPlanesHeader) % 8 == 0 && sizeof(RadPlanesEntry) % 8 == 0,
              "ws_resolve_dev reads each role as one aligned u64");
/* False when the scale plane cannot be found (bad magic or no `scale` role): the caller exits
 * instead of dereferencing a null scale. Uniform across the launch, so an early return is safe. */
__device__ __forceinline__ bool ws_resolve_dev(WScaleZero& ws)
{
    if (!ws.joined_base) return ws.scale != nullptr;
    const uint8_t* base = ws.joined_base;
    const RadPlanesHeader* ph = (const RadPlanesHeader*)base;
    const uint32_t magic = ph->magic;
    const int n_planes = ph->n_planes;
    if (magic != RAD_PLANES_MAGIC || n_planes < 1 || n_planes > RAD_ENC_MAX_PLANES) return false;
    const RadPlanesEntry* entries = (const RadPlanesEntry*)(base + sizeof(RadPlanesHeader));
    constexpr uint64_t kScale  = 0x0000656c616373ull;          /* "scale\0" */
    constexpr uint64_t kScale1 = 0x00312e656c616373ull;        /* "scale.1\0" */
    constexpr uint64_t kZero   = 0x000000006f72657aull;        /* "zero\0" */
    constexpr uint64_t kSzj    = 0x00000000006a7a73ull;        /* "szj\0" */
#pragma unroll
    for (int i = 0; i < RAD_ENC_MAX_PLANES; ++i) {
        if (i >= n_planes) break;
        const RadPlanesEntry& e = entries[i];
        const uint64_t w = *(const uint64_t*)e.role;
        const uint32_t dt = e.dtype;
        const uint8_t* ptr = base + e.offset;
        if (dev_role_is(w, kSzj, 4)) {
            ws.szj    = (const uint32_t*)ptr;
            ws.szj_ld = e.cols;
            ws.scale  = ptr;                                /* found: callers test scale */
            ws.sdt    = 3;                                  /* no plain-plane fast path */
        } else if (dev_role_is(w, kScale, 6)) {
            ws.scale       = ptr;
            ws.s_row_bytes = e.row_bytes;
            ws.s_row_shift = (e.block[0] == 128) ? 7 : 0;
            if      (dt == RAD_U8)   ws.sdt = -1;
            else if (dt == RAD_BF16) ws.sdt = 0;
            else if (dt == RAD_F16)  ws.sdt = 1;
            else                     ws.sdt = 2;
        } else if (dev_role_is(w, kScale1, 8)) {
            ws.scale2       = ptr;
            ws.s2_row_bytes = e.row_bytes;
            if      (dt == RAD_BF16) ws.s2dt = 0;
            else if (dt == RAD_F16)  ws.s2dt = 1;
            else                     ws.s2dt = 2;
        } else if (dev_role_is(w, kZero, 5)) {
            ws.zero        = ptr;
            ws.z_row_bytes = e.row_bytes;
            if      (dt == RAD_U8)   ws.zdt = -1;
            else if (dt == RAD_I8)   ws.zdt = -2;
            else if (dt == RAD_U2)   ws.zdt = -3;
            else if (dt == RAD_U4)   ws.zdt = -4;
            else if (dt == RAD_BF16) ws.zdt = 0;
            else if (dt == RAD_F16)  ws.zdt = 1;
            else                     ws.zdt = 2;
        }
    }
    return ws.scale != nullptr;
}

__device__ __forceinline__ float ws_scale_at(const WScaleZero& ws, int n, int g)
{
    if (ws.szj) return f16_to_f32((uint16_t)(ws.szj[(long long)g * ws.szj_ld + n] & 0xffffu));
    if (ws.sdt == -1) {
        const float s1 = (float)ws.scale[(long long)(n >> ws.s_row_shift) * ws.s_row_bytes + g];
        if (!ws.scale2) return s1;
        const uint8_t* p2 = ws.scale2 + (long long)n * ws.s2_row_bytes;
        float s2;
        if (ws.s2dt == 2) { __builtin_memcpy(&s2, p2, 4); }
        else {
            const uint16_t u2 = *(const uint16_t*)p2;
            s2 = (ws.s2dt == 1) ? f16_to_f32(u2) : bf16_to_f32(u2);
        }
        return s1 * s2;
    }
    const uint8_t* p = ws.scale + (long long)(n >> ws.s_row_shift) * ws.s_row_bytes
                     + (long long)g * (ws.sdt == 2 ? 4 : 2);
    if (ws.sdt == 2) { float f; __builtin_memcpy(&f, p, 4); return f; }
    const uint16_t u = *(const uint16_t*)p;
    return ws.sdt == 1 ? f16_to_f32(u) : bf16_to_f32(u);
}

__device__ __forceinline__ int ws_zero_at(const WScaleZero& ws, int n, int g)
{
    if (ws.szj) return (int)((ws.szj[(long long)g * ws.szj_ld + n] >> 16) - 0xE400u);
    if (!ws.zero) return 0;
    const uint8_t* row = ws.zero + (long long)(n >> ws.s_row_shift) * ws.z_row_bytes;
    if (ws.zdt == -3) return (int)((row[g >> 2] >> ((g & 3) * 2)) & 0x03u);
    if (ws.zdt == -4) return (int)((row[g >> 1] >> ((g & 1) * 4)) & 0x0fu);
    const int elem_b = (ws.zdt == 2) ? 4 : (ws.zdt >= 0 ? 2 : 1);
    const uint8_t* p = row + (long long)g * elem_b;
    if (ws.zdt == -1) return (int)(*p);
    if (ws.zdt == -2) return (int)(int8_t)(*p);
    if (ws.zdt == 2)  { float f; __builtin_memcpy(&f, p, 4); return (int)__builtin_rint(f); }
    const uint16_t u = *(const uint16_t*)p;
    const float f = (ws.zdt == 1) ? f16_to_f32(u) : bf16_to_f32(u);
    return (int)__builtin_rint(f);
}

/* ===================================================================== 1. i8a8 / i8a8h MFMA & sdot4 GEMM */
template <int GROUP, int MT>
__global__ void __launch_bounds__(kBlock)
gemm_i8a8_gemv_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                      const int8_t* __restrict__ B, WScaleZero ws,
                      uint16_t* __restrict__ Y, int M, int N, int K,
                      long long lda, long long ldas, long long ldb, long long ldy)
{
    /* 16 lanes in each DPP row (klane = 0..15) collaborate on ONE output column `n`:
     *   - For GROUP=128: each lane reads 8 int8 bytes (uint2) at `grp*128 + klane*8`, so 16 lanes
     *     read the 128-byte group of B in one coalesced transaction.
     *   - For GROUP=256: each lane reads two 8-byte chunks (`klane*8` and `128 + klane*8`), so 16
     *     lanes read the 256-byte group of B in two coalesced 128-byte transactions.
     *   - `sdot4_i8` (`v_dot4_i32_i8`) computes the exact integer group sum for all `MT` rows from
     *     that single B load, scales it by `a_sc * b_sc` and reduces once by `cdna_xor_sum<16>`. */
    const int lane   = (int)threadIdx.x & (kWave - 1);
    const int wid    = (int)threadIdx.x / kWave;
    const int subrow = lane >> 4;          /* 0..3 within wave */
    const int klane  = lane & 15;          /* 0..15 within 128-K chunk */
    const int n      = (int)blockIdx.x * 16 + wid * 4 + subrow;
    if (n >= N) return;
    if (!ws_resolve_dev(ws)) return;

    const int8_t* brow = B + (long long)n * ldb;
    const int ng = K / GROUP;
    constexpr int PASSES = GROUP / 128;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        const float b_sc = ws_scale_at(ws, n, grp);
        int32_t g_acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) g_acc[m] = 0;

#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int k = k_base + p * 128 + klane * 8;
            const uint2 bv = *(const uint2*)(brow + k);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint2 av = *(const uint2*)(A + (long long)m * lda + k);
                    int32_t s = sdot4_i8(av.x, bv.x, g_acc[m]);
                    g_acc[m]  = sdot4_i8(av.y, bv.y, s);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const float a_sc = Ascale[(long long)m * ldas + grp];
                acc[m] += (float)g_acc[m] * (a_sc * b_sc);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            const float v = cdna_xor_sum<16>(acc[m]);
            if (klane == 0)
                Y[(long long)m * ldy + n] = f32_to_bf16(v);
        }
    }
}

/* The GEMV for small N (out_proj, the shared expert, attention's k/v): the block's 16 sixteen-lane
 * groups are COLS columns times KS = 16 / COLS slices of K, so the grid is N / COLS blocks instead
 * of N / 16 and every SIMD has waves in flight. A lane group runs gemm_i8a8_gemv_kernel's loop on its
 * slice (ng / KS groups, all loaded before any is used), reduces by cdna_xor_sum<16>, and the
 * slices' partials are summed in ascending order. KS = 1 is gemm_i8a8_gemv_kernel's arithmetic. */
template <int GROUP, int MT, int COLS, bool ROT = true>
__global__ void __launch_bounds__(kBlock)
gemm_i8a8_gemv_sk_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                         const int8_t* __restrict__ B, WScaleZero ws,
                         uint16_t* __restrict__ Y, int M, int N, int K,
                         long long lda, long long ldas, long long ldb, long long ldy)
{
    constexpr int KS = 16 / COLS;
    constexpr int PASSES = GROUP / 128;
    /* groups in flight: ~80-100 VGPRs */
    constexpr int CH = MT == 1 ? 8 : MT == 2 ? 4 : MT <= 8 ? 2 : 1;
    __shared__ float part[KS][COLS][MT];
    /* grid.y takes the rows MT at a time (M up to 64 at MT 16), each chunk reading the weights
     * again: still far cheaper than the MFMA tile at these M, whose grid is a few blocks. */
    {
        const int r0 = (int)blockIdx.y * MT;
        A += (long long)r0 * lda;
        Ascale += (long long)r0 * ldas;
        Y += (long long)r0 * ldy;
        M -= r0;
    }
    const int tid = (int)threadIdx.x;
    const int lg = tid >> 4, klane = tid & 15;
    const int cl = lg % COLS, sl = lg / COLS;
    const int n = (int)blockIdx.x * COLS + cl;
    const bool live = n < N;
    if (!ws_resolve_dev(ws)) return;
    const int ng = K / GROUP, per = ng / KS, g_lo = sl * per;
    const int8_t* brow = B + (long long)(live ? n : 0) * ldb;
    const int rot = ROT ? (int)(blockIdx.x % (unsigned)per) : 0;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int g0 = 0; g0 < per; g0 += CH) {
        uint2 bvs[CH][PASSES], avs[CH][PASSES][MT];
        float bsc[CH], asc[CH][MT];
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            /* Blocks start at different groups of their rows: the rows are a power of two
             * apart, and starting together they all hit the same channels first. */
            int gi = g0 + c + rot;
            if (gi >= per) gi -= per;
            const int grp = g_lo + gi;
            if (g0 + c < per) {
#pragma unroll
                for (int p = 0; p < PASSES; ++p)
                    bvs[c][p] = *(const uint2*)(brow + grp * GROUP + p * 128 + klane * 8);
                bsc[c] = ws_scale_at(ws, live ? n : 0, grp);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
#pragma unroll
                        for (int p = 0; p < PASSES; ++p)
                            avs[c][p][m] = *(const uint2*)(A + (long long)m * lda + grp * GROUP + p * 128 + klane * 8);
                        asc[c][m] = Ascale[(long long)m * ldas + grp];
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            if (g0 + c >= per) break;
            int32_t g_acc[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) g_acc[m] = 0;
#pragma unroll
            for (int p = 0; p < PASSES; ++p) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        int32_t t = sdot4_i8(avs[c][p][m].x, bvs[c][p].x, g_acc[m]);
                        g_acc[m]  = sdot4_i8(avs[c][p][m].y, bvs[c][p].y, t);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m)
                if (m < M) acc[m] += (float)g_acc[m] * (asc[c][m] * bsc[c]);
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = cdna_xor_sum<16>(acc[m]);
        if (klane == 0) part[sl][cl][m] = v;
    }
    __syncthreads();
    if (tid < COLS * MT) {
        const int c = tid / MT, m = tid % MT;
        const int nn = (int)blockIdx.x * COLS + c;
        if (m < M && nn < N) {
            float v = part[0][c][m];
#pragma unroll
            for (int t = 1; t < KS; ++t) v += part[t][c][m];
            Y[(long long)m * ldy + nn] = f32_to_bf16(v);
        }
    }
}

template <int GROUP>
__global__ void __launch_bounds__(kBlock)
gemm_i8a8_skinny_mfma_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                             const int8_t* __restrict__ B, WScaleZero ws,
                             uint16_t* __restrict__ Y, int M, int N, int K,
                             long long lda, long long ldas, long long ldb, long long ldy)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 16;
    const int n0 = (int)blockIdx.x * 64 + wid * 16;
    const int m_a = m0 + r;
    const int n_b = n0 + r;
    if (!ws_resolve_dev(ws)) return;

    v4float acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ng = K / GROUP;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        v4int g_acc = {0, 0, 0, 0};

#pragma unroll
        for (int ks = 0; ks < GROUP; ks += 16) {
            const int k = k_base + ks + 4 * g;
            int a_frag = 0;
            if (m_a < M)
                __builtin_memcpy(&a_frag, A + (long long)m_a * lda + k, 4);
            int b_frag = 0;
            if (n_b < N)
                __builtin_memcpy(&b_frag, B + (long long)n_b * ldb + k, 4);
            g_acc = mfma_i8(a_frag, b_frag, g_acc);
        }

        const float b_sc = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + grp] : 0.0f;
            acc[e] = acc[e] + (float)g_acc[e] * (a_sc * b_sc);
        }
    }

    if (n_b < N) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            if (m_out < M)
                Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[e]);
        }
    }
}

/* M <= 16 rows against a wide weight, bound by the weight stream: a block of four waves takes 16 * CT
 * columns and every wave a quarter of the K groups (groups w, w + 4, ...). Each lane loads 16
 * contiguous bytes of A and of each B tile per 64 of K and issues four MFMAs on them: lane (r, g)
 * feeds k [16 g, 16 g + 16) of the chunk, the same permutation for A and B, so each MFMA sums a
 * disjoint quarter of the chunk and the four together the whole 64. The waves' partial sums meet
 * in LDS. Requires K % GROUP == 0, A rows and B rows 16-byte aligned. */
template <int GROUP, int CT>
__global__ void __launch_bounds__(kBlock)
gemm_i8a8_skinny2_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                         const int8_t* __restrict__ B, WScaleZero ws,
                         uint16_t* __restrict__ Y, int M, int N, int K,
                         long long lda, long long ldas, long long ldb, long long ldy)
{
    __shared__ float part[4][CT * 16][16];
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */
    const int n0   = (int)blockIdx.x * (CT * 16);
    /* grid.y: 16-row chunks of M, each rereading the weights. */
    const int m0   = (int)blockIdx.y * 16;
    A += (long long)m0 * lda;
    Ascale += (long long)m0 * ldas;
    Y += (long long)m0 * ldy;
    M -= m0;
    if (!ws_resolve_dev(ws)) return;

    v4float acc[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ng = K / GROUP;
    const bool a_live = r < M;
    const int8_t* arow = A + (long long)r * lda;
    for (int grp = wid; grp < ng; grp += 4) {
        const int k_base = grp * GROUP;
        v4int g_acc[CT];
#pragma unroll
        for (int t = 0; t < CT; ++t) g_acc[t] = {0, 0, 0, 0};
        /* The group's loads first, so the wave waits on memory once a group. */
        int4 bq[CT][GROUP / 64];
        int4 aq[GROUP / 64];
#pragma unroll
        for (int c = 0; c < GROUP / 64; ++c) {
            const int k = k_base + c * 64 + 16 * g;
            aq[c] = a_live ? *(const int4*)(arow + k) : int4{0, 0, 0, 0};
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int n = n0 + t * 16 + r;
                bq[t][c] = n < N ? *(const int4*)(B + (long long)n * ldb + k) : int4{0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int c = 0; c < GROUP / 64; ++c) {
            const int av[4] = { aq[c].x, aq[c].y, aq[c].z, aq[c].w };
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int bv[4] = { bq[t][c].x, bq[t][c].y, bq[t][c].z, bq[t][c].w };
#pragma unroll
                for (int j = 0; j < 4; ++j) g_acc[t] = mfma_i8(av[j], bv[j], g_acc[t]);
            }
        }
        float a_sc[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m = 4 * g + e;
            a_sc[e] = m < M ? Ascale[(long long)m * ldas + grp] : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < CT; ++t) {
            const int n = n0 + t * 16 + r;
            const float b_sc = n < N ? ws_scale_at(ws, n, grp) : 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[t][e] += (float)g_acc[t][e] * (a_sc[e] * b_sc);
        }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) part[wid][t * 16 + r][4 * g + e] = acc[t][e];
    __syncthreads();
    for (int i = (int)threadIdx.x; i < CT * 16 * 16; i += kBlock) {
        const int c = i / 16, m = i % 16, n = n0 + c;
        if (m < M && n < N) {
            const float v = (part[0][c][m] + part[1][c][m]) + (part[2][c][m] + part[3][c][m]);
            Y[(long long)m * ldy + n] = f32_to_bf16(v);
        }
    }
}

template <int GROUP>
__global__ void __launch_bounds__(kBlock)
gemm_i8a8_tiled_mfma_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                            const int8_t* __restrict__ B, WScaleZero ws,
                            uint16_t* __restrict__ Y, int M, int N, int K,
                            long long lda, long long ldas, long long ldb, long long ldy)
{
    /* 4 waves arranged 2x2: each wave computes 2 M-tiles (32 rows) x 2 N-tiles (32 cols),
     * so the block computes 64 M-rows x 64 N-cols. */
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int wm   = wid >> 1;    /* 0..1 */
    const int wn   = wid & 1;     /* 0..1 */
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64 + wm * 32;
    const int n0 = (int)blockIdx.x * 64 + wn * 32;
    if (!ws_resolve_dev(ws)) return;

    v4float acc[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
            acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ng = K / GROUP;
    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        v4int g_acc[2][2];
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
                g_acc[tm][tn] = {0, 0, 0, 0};

#pragma unroll
        for (int ks = 0; ks < GROUP; ks += 16) {
            const int k = k_base + ks + 4 * g;
            int a_frag[2], b_frag[2];
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int m_a = m0 + tm * 16 + r;
                a_frag[tm] = 0;
                if (m_a < M) __builtin_memcpy(&a_frag[tm], A + (long long)m_a * lda + k, 4);
            }
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int n_b = n0 + tn * 16 + r;
                b_frag[tn] = 0;
                if (n_b < N) __builtin_memcpy(&b_frag[tn], B + (long long)n_b * ldb + k, 4);
            }
#pragma unroll
            for (int tm = 0; tm < 2; ++tm)
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    g_acc[tm][tn] = mfma_i8(a_frag[tm], b_frag[tn], g_acc[tm][tn]);
        }

        float b_sc[2];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            b_sc[tn] = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
        }
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m_out = m0 + tm * 16 + 4 * g + e;
                const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + grp] : 0.0f;
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    acc[tm][tn][e] = acc[tm][tn][e] + (float)g_acc[tm][tn][e] * (a_sc * b_sc[tn]);
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            if (n_b < N) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int m_out = m0 + tm * 16 + 4 * g + e;
                    if (m_out < M)
                        Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[tm][tn][e]);
                }
            }
        }
    }
}

/* ===================================================================== 2. w4a16_asym MFMA GEMM
 *
 * Each lane loads 2 bytes (4 unsigned nibbles) of u4 weight at row `n_b` and column `k + 4*g`:
 *   byte 0 has nibbles for k + 4*g + 0 (low) and k + 4*g + 1 (high)
 *   byte 1 has nibbles for k + 4*g + 2 (low) and k + 4*g + 3 (high)
 * Subtracts integer zero point `z`, converts to `v4half`, and runs `mfma_f16` against the 4 f16
 * activations at row `m_a` and columns `k + 4*g + 0..3`.
 */
__device__ __forceinline__ v4half unpack_u4x4_f16(uint16_t packed4, int z)
{
    v4half r;
    r[0] = (_Float16)((int)( packed4        & 0x0fu) - z);
    r[1] = (_Float16)((int)((packed4 >>  4) & 0x0fu) - z);
    r[2] = (_Float16)((int)((packed4 >>  8) & 0x0fu) - z);
    r[3] = (_Float16)((int)((packed4 >> 12) & 0x0fu) - z);
    return r;
}

template <int GROUP, bool A_IS_BF16>
__global__ void __launch_bounds__(kBlock)
gemm_w4a16_mfma_kernel(const uint16_t* __restrict__ A, const uint8_t* __restrict__ B_u4,
                       WScaleZero ws, uint16_t* __restrict__ Y,
                       int M, int N, int K, long long lda, long long ldb_bytes, long long ldy)
{
    /* 4 waves arranged 2x2: each wave computes 2 M-tiles (32 rows) x 2 N-tiles (32 cols),
     * so the block computes 64 M-rows x 64 N-cols with 2x2 A/B register reuse. */
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int wm   = wid >> 1;    /* 0..1 */
    const int wn   = wid & 1;     /* 0..1 */
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64 + wm * 32;
    const int n0 = (int)blockIdx.x * 64 + wn * 32;
    if (!ws_resolve_dev(ws)) return;

    v4float acc[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
            acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ng = K / GROUP;
    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        int z[2];
        float b_sc[2];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            z[tn]    = (n_b < N) ? ws_zero_at(ws, n_b, grp) : 0;
            b_sc[tn] = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
        }

        v4float g_acc[2][2];
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
                g_acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int ks = 0; ks < GROUP; ks += 16) {
            const int k = k_base + ks + 4 * g;
            v4half a_frag[2], b_frag[2];
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int m_a = m0 + tm * 16 + r;
                a_frag[tm] = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                if (m_a < M) {
                    if constexpr (A_IS_BF16) {
                        const uint16_t* ap = A + (long long)m_a * lda + k;
#pragma unroll
                        for (int e = 0; e < 4; ++e) a_frag[tm][e] = (_Float16)bf16_to_f32(ap[e]);
                    } else {
                        __builtin_memcpy(&a_frag[tm], A + (long long)m_a * lda + k, 8);
                    }
                }
            }
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int n_b = n0 + tn * 16 + r;
                b_frag[tn] = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                if (n_b < N) {
                    uint16_t raw = 0;
                    __builtin_memcpy(&raw, B_u4 + (long long)n_b * ldb_bytes + (k >> 1), 2);
                    b_frag[tn] = unpack_u4x4_f16(raw, z[tn]);
                }
            }
#pragma unroll
            for (int tm = 0; tm < 2; ++tm)
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    g_acc[tm][tn] = mfma_f16(a_frag[tm], b_frag[tn], g_acc[tm][tn]);
        }

#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[tm][tn][e] = acc[tm][tn][e] + g_acc[tm][tn][e] * b_sc[tn];
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            if (n_b < N) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int m_out = m0 + tm * 16 + 4 * g + e;
                    if (m_out < M)
                        Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[tm][tn][e]);
                }
            }
        }
    }
}

/* ---- M=1..16 decode / verify GEMV for w4a16_asym --------------------------------------------
 * Bandwidth-bound: the job is to stream B_u4 at HBM speed and nothing else.
 *   - Each Wave64 owns R consecutive N-rows; a 256-thread block owns 4*R rows.
 *   - Each lane takes KV contiguous K-values per step (KV/2 bytes of one row, one 16/8/4-byte
 *     load), so a wave step covers 64*KV contiguous K and every weight load is fully coalesced.
 *   - The lane's activation slice (MT rows x KV values) is loaded, converted to f16 and repacked
 *     ONCE per step and reused for all R rows, which cuts the L2 traffic for A by R.
 *   - Nibbles become f16 with the exponent trick: (0x6400 | n) is the f16 value 1024 + n, so one
 *     and/or plus one packed f16 add of -(1024 + z) gives the exact (n - z) for two codes. The
 *     mask 0x000F000F pulls nibbles j and j+4 of a 32-bit word, so activations are repacked to
 *     the matching (a_j, a_{j+4}) pairs.
 *   - No LDS and no barriers; one wave_sum per (m, row) at the end.
 */
template <int KW> struct W4Vec;
template <> struct W4Vec<1> { using T = uint32_t; };
template <> struct W4Vec<2> { using T = uint2; };
template <> struct W4Vec<4> { using T = uint4; };

__device__ __forceinline__ uint32_t w4_magic_pair(uint32_t q, int j, uint32_t zz)
{
    const uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
    v2half hv, hz;
    __builtin_memcpy(&hv, &v, 4);
    __builtin_memcpy(&hz, &zz, 4);
    hv = hv + hz;
    uint32_t r;
    __builtin_memcpy(&r, &hv, 4);
    return r;
}

/* f16x2 pair holding -(1024 + z) twice. */
__device__ __forceinline__ uint32_t w4_neg_zero_pair(int z)
{
    const uint32_t h = (uint32_t)f32_to_f16(-(1024.0f + (float)z));
    return h | (h << 16);
}

/* Scale and zero point of (row n, group grp) for the w4a16 small-M kernels: f16 scales with u4
 * or u8 zero points per row (what Gemma 4 a4 containers carry) inline, anything else through
 * the general readers. `fast` is uniform, so the branch costs nothing. */
__device__ __forceinline__ void w4_scale_zero(const WScaleZero& ws, bool fast, int n, int grp,
                                              float* sc, int* z)
{
    if (ws.szj) {
        const uint32_t d = ws.szj[(long long)grp * ws.szj_ld + n];
        *sc = f16_to_f32((uint16_t)(d & 0xffffu));
        *z  = (int)((d >> 16) - 0xE400u);
    } else if (fast) {
        *sc = f16_to_f32(*(const uint16_t*)(ws.scale + (long long)n * ws.s_row_bytes + grp * 2));
        const uint8_t* zr = ws.zero + (long long)n * ws.z_row_bytes;
        *z = (ws.zdt == -1) ? (int)zr[grp] : (int)((zr[grp >> 1] >> ((grp & 1) * 4)) & 0x0fu);
    } else {
        *sc = ws_scale_at(ws, n, grp);
        *z  = ws_zero_at(ws, n, grp);
    }
}

__device__ __forceinline__ bool w4_sz_fast(const WScaleZero& ws)
{
    return ws.sdt == 1 && (ws.zdt == -4 || ws.zdt == -1) && ws.s_row_shift == 0 && ws.zero != nullptr;
}

/* The GEMV body for one (scale, zero) form. SZJ is the form every w4 weight libcdna lays out
 * itself carries; the general readers stay in their own copy so they don't bloat the hot loop
 * (3.5K instructions and 63 VGPRs with them inlined, ~600 and 43 without: +5-9% GB/s). */
/* A_I8: `w4a8` (gemm_w4a8_gemv_kernel): A is quant_act_i8's int8 codes in the step order with one
 * f32 scale a row (As, ldas), B signed i4 codes read as u4 with zero 8 (an XOR of each nibble's top
 * bit; the szj zero is 8). The codes go to f16 exactly; a row's scale multiplies its sum at the
 * end. `lda` is in bytes then. */
template <int MT, int R, int KV, bool A_IS_BF16, bool SZJ, bool A_I8 = false>
__device__ __forceinline__ void
w4a16_gemv_body(const uint16_t* __restrict__ A, const uint8_t* __restrict__ B_u4,
                const WScaleZero& ws, uint16_t* __restrict__ Y,
                int M, int N, int K, long long lda, long long ldb_bytes, long long ldy, int n0,
                const float* __restrict__ As = nullptr, long long ldas = 0)
{
    static_assert(KV == 8 || KV == 16 || KV == 32, "KV is 8, 16 or 32 codes a lane");
    static_assert(!A_I8 || KV >= 16, "the step order permutes within 16 codes");
    constexpr int KW = KV / 8;                 /* u32 words of codes a lane a row a step */
    using WT = typename W4Vec<KW>::T;

    const int lane = (int)threadIdx.x & (kWave - 1);
    const bool fast = !SZJ && w4_sz_fast(ws);
    const bool szj_vec4 = SZJ && (ws.szj_ld & 3) == 0;

    float acc[MT][R];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[m][r] = 0.0f;

    for (int kb = 0; kb < K; kb += kWave * KV) {
        const int k = kb + lane * KV;
        if (k >= K) break;                      /* K % 128 == 0, so only the tail step diverges */
        const int grp = k >> 7;

        /* The R rows' codes first, ahead of the branches below: issued after them, the loads
         * landed in their own block and the scheduler ran them one row at a time, each behind a
         * vmcnt(0) (+5-8% at M=1 with all four in flight). Rows past N re-read row N-1 and are
         * never stored. */
        WT wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int n = n0 + r < N ? n0 + r : N - 1;
            wv[r] = *(const WT*)(B_u4 + (long long)n * ldb_bytes + (k >> 1));
        }

        /* Activation slice: a[m][w][j] = f16 pair (a_{8w+j}, a_{8w+j+4}). */
        uint32_t a[MT][KW][4];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if constexpr (A_I8) {
                /* 16 codes a chunk, stored dwords (d0 d1 d2 d3) holding columns (0-3, 8-11, 4-7,
                 * 12-15): 8-code word 2c is (d0, d2), word 2c+1 is (d1, d3). */
#pragma unroll
                for (int c = 0; c < KW / 2; ++c) {
                    uint4 v = {0u, 0u, 0u, 0u};
                    if (MT == 1 || m < M)
                        v = *(const uint4*)((const int8_t*)A + (long long)m * lda + k + 16 * c);
                    const uint32_t lo[2] = { v.x, v.y }, hi[2] = { v.z, v.w };
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float f0 = (float)(int8_t)(lo[h] >> (8 * j));
                            const float f1 = (float)(int8_t)(hi[h] >> (8 * j));
                            const auto pk = __builtin_amdgcn_cvt_pkrtz(f0, f1);
                            __builtin_memcpy(&a[m][2 * c + h][j], &pk, 4);
                        }
                }
                continue;
            }
#pragma unroll
            for (int w = 0; w < KW; ++w) {
                uint4 v = {0u, 0u, 0u, 0u};
                if (MT == 1 || m < M) {                 /* M >= 1 always */
                    v = *(const uint4*)(A + (long long)m * lda + k + 8 * w);
                    if constexpr (A_IS_BF16) {
                        v.x = bf16x2_to_f16x2(v.x);
                        v.y = bf16x2_to_f16x2(v.y);
                        v.z = bf16x2_to_f16x2(v.z);
                        v.w = bf16x2_to_f16x2(v.w);
                    }
                }
                a[m][w][0] = (v.x & 0xffffu) | (v.z << 16);
                a[m][w][1] = (v.x >> 16)     | (v.z & 0xffff0000u);
                a[m][w][2] = (v.y & 0xffffu) | (v.w << 16);
                a[m][w][3] = (v.y >> 16)     | (v.w & 0xffff0000u);
            }
        }

        /* The szj form: the R rows' (scale, zero) dwords of this group are adjacent, one 16-byte
         * load for R = 4 (two scattered loads a row a step before: 594 -> 792 GB/s on Gemma 4's
         * ffn_down at M = 1). */
        uint32_t szd[R];
        constexpr bool szv = SZJ;
        if constexpr (szv) {
            const uint32_t* sp = ws.szj + (long long)grp * ws.szj_ld + n0;
            if (R == 4 && szj_vec4 && n0 + 3 < N) {
                const uint4 v = *(const uint4*)sp;
                szd[0] = v.x; szd[R > 1 ? 1 : 0] = v.y; szd[R > 2 ? 2 : 0] = v.z; szd[R > 3 ? 3 : 0] = v.w;
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) szd[r] = (n0 + r < N) ? sp[r] : 0u;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int n = n0 + r < N ? n0 + r : N - 1;
            {
                uint32_t q[KW];
                __builtin_memcpy(q, &wv[r], sizeof(q));
                if constexpr (A_I8) {
#pragma unroll
                    for (int w = 0; w < KW; ++w) q[w] ^= 0x88888888u;
                }
                float sc;
                int z;
                if constexpr (szv) {
                    sc = f16_to_f32((uint16_t)(szd[r] & 0xffffu));
                    z  = (int)((szd[r] >> 16) - 0xE400u);
                } else {
                    w4_scale_zero(ws, fast, n, grp, &sc, &z);
                }
                const uint32_t zz = w4_neg_zero_pair(z);
                float p[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) p[m] = 0.0f;
#pragma unroll
                for (int w = 0; w < KW; ++w) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t bw = w4_magic_pair(q[w], j, zz);
#pragma unroll
                        for (int m = 0; m < MT; ++m) p[m] = dot2_f16x2(a[m][w][j], bw, p[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[m][r] += p[m] * sc;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = wave_sum(acc[m][r]);
            if constexpr (A_I8) v *= (m < M) ? As[(long long)m * ldas] : 0.0f;
            if (lane == 0 && m < M && n0 + r < N)
                Y[(long long)m * ldy + n0 + r] = f32_to_bf16(v);
        }
    }
}

template <int MT, int R, int KV, bool A_IS_BF16, int WPE = 4>
__global__ void __launch_bounds__(kBlock) __attribute__((amdgpu_waves_per_eu(WPE)))
gemm_w4a16_gemv_kernel(const uint16_t* __restrict__ A, const uint8_t* __restrict__ B_u4,
                       WScaleZero ws, uint16_t* __restrict__ Y,
                       int M, int N, int K, long long lda, long long ldb_bytes, long long ldy)
{
    const int wid = (int)threadIdx.x / kWave;
    const int n0  = ((int)blockIdx.x * kWaves + wid) * R;
    if (n0 >= N) return;
    if (!ws_resolve_dev(ws)) return;
    if (ws.szj)
        w4a16_gemv_body<MT, R, KV, A_IS_BF16, true>(A, B_u4, ws, Y, M, N, K, lda, ldb_bytes, ldy, n0);
    else
        w4a16_gemv_body<MT, R, KV, A_IS_BF16, false>(A, B_u4, ws, Y, M, N, K, lda, ldb_bytes, ldy, n0);
}

/* w4a8 at M = 1..2: the w4a16 GEMV over int8 codes (w4a16_gemv_body's A_I8). Needs the szj form,
 * whose zero is 8. */
template <int MT, int R, int KV, int WPE = 4>
__global__ void __launch_bounds__(kBlock) __attribute__((amdgpu_waves_per_eu(WPE)))
gemm_w4a8_gemv_kernel(const int8_t* __restrict__ A, const float* __restrict__ As,
                      const uint8_t* __restrict__ B_u4, WScaleZero ws, uint16_t* __restrict__ Y,
                      int M, int N, int K, long long lda, long long ldas, long long ldb_bytes,
                      long long ldy)
{
    const int wid = (int)threadIdx.x / kWave;
    const int n0  = ((int)blockIdx.x * kWaves + wid) * R;
    if (n0 >= N) return;
    if (!ws_resolve_dev(ws) || !ws.szj) return;
    w4a16_gemv_body<MT, R, KV, false, true, true>((const uint16_t*)A, B_u4, ws, Y, M, N, K, lda,
                                                  ldb_bytes, ldy, n0, As, ldas);
}

/* ---- M=1..16 decode / verify GEMM for w4a16_asym on the matrix cores -----------------------
 * The dot2 GEMV above pays one VALU dot per activation row, so M=4 verify steps cost ~2x M=1
 * and run compute-bound. Here one `mfma_f32_16x16x16f16` covers every M <= 16 at once, so the
 * only VALU work is the nibble dequant, the same for any M:
 *   - A block owns one 16-row N-tile; its 4 waves split K into contiguous quarters, issue the
 *     loads of U adjacent groups (U*64 contiguous bytes a row) before the math, and add their partial tiles
 *     through LDS at the end.
 *   - Per 128-K group, lane (r = lane&15, g = lane>>4) loads 16 bytes = 32 codes of row
 *     n = tile*16 + r at k0 + 32g, and the matching 32 activations of row m = r (zeros for r >= M).
 *   - Each u32 word of codes gives f16 pairs (e_j, e_{j+4}) by the 0x6400 trick (see above);
 *     activations are repacked to the same order, so B frag {p0,p1} meets A frag {a0,a1} etc.
 *     The order of K inside one MFMA does not matter as long as A and B agree.
 *   - The group's MFMAs start from zero and are scaled into the tile accumulator, whose column
 *     n = r is the row this lane loaded, so the lane already holds the right scale.
 */
/* One 128-K group of one 16-row tile: dequantise the lane's 32 codes and run the 8 MFMAs against
 * the lane's 32 activations (already f16). */
__device__ __forceinline__ v4float w4_mfma_group(uint4 qv, const uint4 av[4], int z)
{
    const uint32_t zz = w4_neg_zero_pair(z);
    const uint32_t q[4] = { qv.x, qv.y, qv.z, qv.w };
    v4float ga = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint4 v = av[w];
        /* Activation pairs (a_j, a_{j+4}) to match the codes' (e_j, e_{j+4}). */
        const uint32_t ap0[2] = { (v.x & 0xffffu) | (v.z << 16), (v.x >> 16) | (v.z & 0xffff0000u) };
        const uint32_t ap1[2] = { (v.y & 0xffffu) | (v.w << 16), (v.y >> 16) | (v.w & 0xffff0000u) };
        const uint32_t bp0[2] = { w4_magic_pair(q[w], 0, zz), w4_magic_pair(q[w], 1, zz) };
        const uint32_t bp1[2] = { w4_magic_pair(q[w], 2, zz), w4_magic_pair(q[w], 3, zz) };
        v4half af0, af1, bf0, bf1;
        __builtin_memcpy(&af0, ap0, 8);
        __builtin_memcpy(&af1, ap1, 8);
        __builtin_memcpy(&bf0, bp0, 8);
        __builtin_memcpy(&bf1, bp1, 8);
        ga = mfma_f16(af0, bf0, ga);
        ga = mfma_f16(af1, bf1, ga);
    }
    return ga;
}

template <bool A_IS_BF16>
__device__ __forceinline__ void w4_load_act(const uint16_t* p, bool ok, uint4 av[4])
{
    /* Lanes past M load nothing (an exec-masked load, no wait), so A traffic scales with M. */
#pragma unroll
    for (int w = 0; w < 4; ++w) av[w] = uint4{0u, 0u, 0u, 0u};
    if (ok) {
#pragma unroll
        for (int w = 0; w < 4; ++w) av[w] = *(const uint4*)(p + 8 * w);
    }
    if constexpr (A_IS_BF16) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            av[w].x = bf16x2_to_f16x2(av[w].x);
            av[w].y = bf16x2_to_f16x2(av[w].y);
            av[w].z = bf16x2_to_f16x2(av[w].z);
            av[w].w = bf16x2_to_f16x2(av[w].w);
        }
    }
}

template <int U, int KS, bool A_IS_BF16>
__global__ void __launch_bounds__(kBlock)
gemm_w4a16_mfma_small_kernel(const uint16_t* __restrict__ A, const uint8_t* __restrict__ B_u4,
                             WScaleZero ws, uint16_t* __restrict__ Y,
                             int M, int N, int K, long long lda, long long ldb_bytes, long long ldy)
{
    static_assert(KS == 1 || KS == 2 || KS == 4, "KS waves split K, the rest take tiles");
    constexpr int TW = kWaves / KS;                      /* 16-row tiles a block */
    __shared__ v4float s_part[KS > 1 ? kWaves : 1][kWave];

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wv   = (int)threadIdx.x / kWave;
    const int wid  = wv % KS;                            /* K slice */
    const int tw   = wv / KS;                            /* tile within the block */
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int n    = ((int)blockIdx.x * TW + tw) * 16 + r;
    const bool n_ok = n < N;
    const int  nc   = n_ok ? n : 0;                      /* loads stay unconditional */
    if (!ws_resolve_dev(ws)) return;

    const bool a_ok = r < M;
    const uint16_t* arow = A + (long long)(a_ok ? r : 0) * lda + 32 * g;
    const uint8_t*  brow = B_u4 + (long long)nc * ldb_bytes + 16 * g;

    const int ng   = K >> 7;
    const int per  = (ng + KS - 1) / KS;                 /* contiguous K slice a wave */
    const int g_lo = wid * per;
    const int g_hi = (g_lo + per < ng) ? (g_lo + per) : ng;

    v4float acc = {0.0f, 0.0f, 0.0f, 0.0f};
    if (ws.szj) {
        /* The hot path below with the szj form: a lane's (scale, zero) dword, 16 rows of a group
         * adjacent. */
        for (int grp0 = g_lo; grp0 < g_hi; grp0 += U) {
            uint4 qv[U], av[U][4];
            uint32_t d_raw[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int grp = (grp0 + u < g_hi) ? (grp0 + u) : grp0;
                qv[u]    = *(const uint4*)(brow + (grp << 6));
                d_raw[u] = ws.szj[(long long)grp * ws.szj_ld + nc];
                w4_load_act<A_IS_BF16>(arow + (grp << 7), a_ok, av[u]);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int grp = grp0 + u;
                const int z = (int)((d_raw[u] >> 16) - 0xE400u);
                const float sc = (grp < g_hi && n_ok) ? f16_to_f32((uint16_t)(d_raw[u] & 0xffffu)) : 0.0f;
                acc += w4_mfma_group(qv[u], av[u], z) * sc;
            }
        }
    } else if (w4_sz_fast(ws)) {
        /* Hot path: every load of U groups is issued, unpredicated, before any of them is used,
         * so one wave keeps U*(16 + 64) bytes a lane in flight with no waits in between. */
        const uint16_t* srow = (const uint16_t*)(ws.scale + (long long)nc * ws.s_row_bytes);
        const uint8_t*  zrow = ws.zero + (long long)nc * ws.z_row_bytes;
        const int zsh = (ws.zdt == -1) ? 0 : 1;          /* u8 or u4 zero points */
        for (int grp0 = g_lo; grp0 < g_hi; grp0 += U) {
            uint4 qv[U], av[U][4];
            uint16_t s_raw[U];
            uint8_t  z_raw[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int grp = (grp0 + u < g_hi) ? (grp0 + u) : grp0;
                qv[u]    = *(const uint4*)(brow + (grp << 6));
                s_raw[u] = srow[grp];
                z_raw[u] = zrow[grp >> zsh];
                w4_load_act<A_IS_BF16>(arow + (grp << 7), a_ok, av[u]);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int grp = grp0 + u;
                const int z = zsh ? (int)((z_raw[u] >> ((grp & 1) * 4)) & 0x0fu) : (int)z_raw[u];
                const float sc = (grp < g_hi && n_ok) ? f16_to_f32(s_raw[u]) : 0.0f;
                acc += w4_mfma_group(qv[u], av[u], z) * sc;
            }
        }
    } else {
        for (int grp = g_lo; grp < g_hi; ++grp) {
            uint4 av[4];
            const uint4 qv = *(const uint4*)(brow + (grp << 6));
            w4_load_act<A_IS_BF16>(arow + (grp << 7), a_ok, av);
            const float sc = n_ok ? ws_scale_at(ws, nc, grp) : 0.0f;
            acc += w4_mfma_group(qv, av, ws_zero_at(ws, nc, grp)) * sc;
        }
    }

    if constexpr (KS > 1) {
        if (wid > 0) s_part[wv][lane] = acc;
        __syncthreads();
        if (wid != 0) return;
#pragma unroll
        for (int w = 1; w < KS; ++w) acc += s_part[wv + w][lane];
    }
    if (n_ok) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m = 4 * g + e;
            if (m < M) Y[(long long)m * ldy + n] = f32_to_bf16(acc[e]);
        }
    }
}

/* ---- M = 3..64 for `w4a8`: gemm_w4a16_mfma_small_kernel's streaming shape on i8 MFMAs --------
 *
 * Each wave owns 16 weight rows (lane r a row, lane group g a 32-code quarter of each 128-code
 * group): one 16-byte load a lane a group, fully coalesced, against the matching 32 bytes of each
 * of MT 16-row activation tiles. KS waves split K, the rest of the block takes tiles.
 *   - Weights: the signed nibbles of a word q are exact as int8 times 16 in (q << 4) & 0xF0F0F0F0
 *     (even nibbles) and q & 0xF0F0F0F0 (odd); two v_perms put them back in K order, so a weight
 *     word is decoded once and shared by every activation tile. The 16 comes off the scale.
 *   - Activations: quant_act_i8's step order swaps codes 4..7 and 8..11 of each 16, which on a
 *     lane's words is a swap of words 1 and 2 (and 5 and 6): free.
 *   - A row's f32 scale multiplies its sums at the end; the weight scale (the szj dword's f16)
 *     each group's int sum. */
template <int U, int KS, int MT>
__global__ void __launch_bounds__(kBlock)
gemm_w4a8_mfma_small_kernel(const int8_t* __restrict__ A, const float* __restrict__ As,
                            const uint8_t* __restrict__ B_u4, WScaleZero ws,
                            uint16_t* __restrict__ Y, int M, int N, int K,
                            long long lda, long long ldas, long long ldb_bytes, long long ldy)
{
    static_assert(KS == 1 || KS == 2 || KS == 4, "KS waves split K, the rest take tiles");
    static_assert(MT >= 1 && MT <= 4, "up to four 16-row activation tiles a wave");
    constexpr int TW = kWaves / KS;
    __shared__ v4float s_part[KS > 1 ? kWaves : 1][MT][kWave];

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wv   = (int)threadIdx.x / kWave;
    const int wid  = wv % KS;
    const int tw   = wv / KS;
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int n    = ((int)blockIdx.x * TW + tw) * 16 + r;
    const bool n_ok = n < N;
    const int  nc   = n_ok ? n : 0;
    if (!ws_resolve_dev(ws)) return;
    {   /* blockIdx.y: a 16*MT-row slice of M (B is read again for each; past ~4 slices the
         * 128x128 tile takes over) */
        const int mb = (int)blockIdx.y * 16 * MT;
        A += (long long)mb * lda; As += (long long)mb * ldas; Y += (long long)mb * ldy; M -= mb;
    }

    bool a_ok[MT];
    const int8_t* arow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = 16 * t + r;
        a_ok[t] = m < M;
        arow[t] = A + (long long)(a_ok[t] ? m : 0) * lda + 32 * g;
    }
    const uint8_t* brow = B_u4 + (long long)nc * ldb_bytes + 16 * g;

    const int ng   = K >> 7;
    const int per  = (ng + KS - 1) / KS;
    const int g_lo = wid * per;
    const int g_hi = (g_lo + per < ng) ? (g_lo + per) : ng;

    v4float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int grp0 = g_lo; grp0 < g_hi; grp0 += U) {
        uint4 qv[U], av[U][MT][2];
        uint32_t d_raw[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int grp = (grp0 + u < g_hi) ? (grp0 + u) : grp0;
            qv[u]    = *(const uint4*)(brow + (grp << 6));
            d_raw[u] = ws.szj[(long long)grp * ws.szj_ld + nc];
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                av[u][t][0] = uint4{0u, 0u, 0u, 0u};
                av[u][t][1] = uint4{0u, 0u, 0u, 0u};
                if (a_ok[t]) {
                    av[u][t][0] = *(const uint4*)(arow[t] + (grp << 7));
                    av[u][t][1] = *(const uint4*)(arow[t] + (grp << 7) + 16);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t q[4] = { qv[u].x, qv[u].y, qv[u].z, qv[u].w };
            int bw[8];                                   /* 16 x codes k = 4i .. 4i+3 of the lane */
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t e = (q[w] << 4) & 0xF0F0F0F0u, o = q[w] & 0xF0F0F0F0u;
                bw[2 * w]     = (int)__builtin_amdgcn_perm(o, e, 0x05010400u);
                bw[2 * w + 1] = (int)__builtin_amdgcn_perm(o, e, 0x07030602u);
            }
            const float sc = (grp0 + u < g_hi && n_ok)
                           ? f16_to_f32((uint16_t)(d_raw[u] & 0xffffu)) * 0.0625f : 0.0f;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint4 a0 = av[u][t][0], a1 = av[u][t][1];
                /* Stored words in step order to K order: 1 <-> 2, 5 <-> 6. */
                const int aw[8] = { (int)a0.x, (int)a0.z, (int)a0.y, (int)a0.w,
                                    (int)a1.x, (int)a1.z, (int)a1.y, (int)a1.w };
                v4int gi = {0, 0, 0, 0};
#pragma unroll
                for (int i = 0; i < 8; ++i) gi = mfma_i8(aw[i], bw[i], gi);
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[t][e] += (float)gi[e] * sc;
            }
        }
    }

    if constexpr (KS > 1) {
        if (wid > 0) {
#pragma unroll
            for (int t = 0; t < MT; ++t) s_part[wv][t][lane] = acc[t];
        }
        __syncthreads();
        if (wid != 0) return;
#pragma unroll
        for (int w = 1; w < KS; ++w)
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[t] += s_part[wv + w][t][lane];
    }
    if (n_ok) {
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m = 16 * t + 4 * g + e;
                if (m < M) Y[(long long)m * ldy + n] = f32_to_bf16(acc[t][e] * As[(long long)m * ldas]);
            }
    }
}

/* ===================================================================== 3. w4a8i8_asym MFMA GEMM
 *
 * Unpacks 4 unsigned nibbles (2 bytes) of u4 weight at `k + 4*g`, subtracts `z` in int8, packs
 * 4 int8 bytes into an `int32_t` B fragment, and runs `mfma_i8` against `quant_act_i8g`'s
 * row-major `int8` activation.
 */
__device__ __forceinline__ int unpack_u4x4_i8(uint16_t packed4, int z)
{
    const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)((int)( packed4        & 0x0fu) - z);
    const uint32_t b1 = (uint32_t)(uint8_t)(int8_t)((int)((packed4 >>  4) & 0x0fu) - z);
    const uint32_t b2 = (uint32_t)(uint8_t)(int8_t)((int)((packed4 >>  8) & 0x0fu) - z);
    const uint32_t b3 = (uint32_t)(uint8_t)(int8_t)((int)((packed4 >> 12) & 0x0fu) - z);
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

/* SYM: `w4a8` (docs/OPS.md): signed i4 codes, read as u4 with zero 8 after an XOR of each nibble's
 * top bit, against quant_act_i8's codes (one f32 scale a row, columns in the step order of
 * i8_step_pos: within each 16, 4..7 and 8..11 trade places). Lane group g's four A bytes at
 * 4g of a step hold columns 4*step_g, step_g = g with 1 and 2 exchanged, so B is read there. */
template <int GROUP, bool SYM = false>
__global__ void __launch_bounds__(kBlock)
gemm_w4a8i8_tiled_mfma_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                              const uint8_t* __restrict__ B_u4, WScaleZero ws,
                              uint16_t* __restrict__ Y, int M, int N, int K,
                              long long lda, long long ldas, long long ldb_bytes, long long ldy)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int wm   = wid >> 1;    /* 0..1 */
    const int wn   = wid & 1;     /* 0..1 */
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64 + wm * 32;
    const int n0 = (int)blockIdx.x * 64 + wn * 32;
    if (!ws_resolve_dev(ws)) return;

    v4float acc[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
            acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ng = K / GROUP;
    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        int z[2];
        float b_sc[2];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            z[tn]    = SYM ? 8 : (n_b < N) ? ws_zero_at(ws, n_b, grp) : 0;
            b_sc[tn] = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
        }

        v4int g_acc[2][2];
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
                g_acc[tm][tn] = {0, 0, 0, 0};

#pragma unroll
        for (int ks = 0; ks < GROUP; ks += 16) {
            const int k = k_base + ks + 4 * g;
            int a_frag[2], b_frag[2];
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int m_a = m0 + tm * 16 + r;
                a_frag[tm] = 0;
                if (m_a < M) __builtin_memcpy(&a_frag[tm], A + (long long)m_a * lda + k, 4);
            }
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int n_b = n0 + tn * 16 + r;
                b_frag[tn] = 0;
                if (n_b < N) {
                    uint16_t raw = 0;
                    const int kb_ = SYM ? k_base + ks + 4 * (g == 1 ? 2 : g == 2 ? 1 : g) : k;
                    __builtin_memcpy(&raw, B_u4 + (long long)n_b * ldb_bytes + (kb_ >> 1), 2);
                    if (SYM) raw ^= 0x8888u;
                    b_frag[tn] = unpack_u4x4_i8(raw, z[tn]);
                }
            }
#pragma unroll
            for (int tm = 0; tm < 2; ++tm)
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    g_acc[tm][tn] = mfma_i8(a_frag[tm], b_frag[tn], g_acc[tm][tn]);
        }

#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m_out = m0 + tm * 16 + 4 * g + e;
                const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + (SYM ? 0 : grp)] : 0.0f;
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    acc[tm][tn][e] = acc[tm][tn][e] + (float)g_acc[tm][tn][e] * (a_sc * b_sc[tn]);
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            if (n_b < N) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int m_out = m0 + tm * 16 + 4 * g + e;
                    if (m_out < M)
                        Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[tm][tn][e]);
                }
            }
        }
    }
}

/* ---- 3a. w4a8i8_asym prefill tile: 128x128 a block, LDS-staged -----------------------------
 *
 * Four waves, each a 64x64 sub-tile of 4x4 16x16x16 i8 MFMAs. K is staged through LDS 64 at a
 * time (half a group): A as is, B decoded once a block from u4 to `code - zero` int8, so the two
 * waves sharing a column half do not each unpack it. The next stage's global loads are issued
 * into registers before the current stage's MFMAs. Each lane reads its A and B operands for four
 * MFMAs as one 16-byte LDS load (bytes 16g .. 16g+15 of the stage), feeding bytes 4s..4s+3 to step
 * s: a permutation of K within the stage, the same for A and B, so the dot products are unchanged.
 * Rows of LDS are padded to 80 bytes, which keeps eight lanes' 16-byte reads on distinct banks.
 * The group epilogue is the m64 kernel's arithmetic, acc + float(int_acc) * (a_scale * b_scale),
 * so the two agree bit for bit. Needs 16-byte aligned A and B rows. */
namespace w4t {
constexpr int BM = 128, BN = 128;
}

/* BK: 64 (half a group a stage) or 128 (a whole group). NT: 256 (four waves of 64x64) or 512
 * (eight waves of 64x32, two a SIMD, so one wave's epilogue and barriers overlap the other's
 * MFMAs). */
template <int BK, int NT, bool SYM = false>   /* SYM: w4a8, as gemm_w4a8i8_tiled_mfma_kernel's */
__global__ void __launch_bounds__(NT)
gemm_w4a8i8_t128_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                        const uint8_t* __restrict__ B_u4, WScaleZero ws,
                        uint16_t* __restrict__ Y, int M, int N, int K,
                        long long lda, long long ldas, long long ldb_bytes, long long ldy)
{
    using namespace w4t;
    /* Unpadded BK-byte rows, 16-byte chunks XOR-swizzled by row & (CPR - 1): a BK + 16 pitch
     * (144 bytes) left the ds_read_b128 fragment reads 2-way bank conflicted on gfx908. */
    constexpr int LDSW = BK;
    constexpr int SPG  = 128 / BK;                   /* stages a group */
    constexpr int NA   = BM * BK / 16 / NT;          /* A 16-byte chunks a thread */
    constexpr int CPR  = BK / 16;                    /* A chunks a row */
    constexpr int NB   = BN * BK / 32 / NT;          /* B 16-byte (32-code) chunks a thread */
    constexpr int WNW  = NT / 128;                   /* waves across N: 2 or 4 */
    constexpr int TN   = 4 / (WNW / 2);              /* 16-wide tiles a wave across N: 4 or 2 */
    constexpr int WTN  = TN * 16;                    /* a wave's N width */
    constexpr int BPR  = BK / 32;                    /* B chunks a column */
    __shared__ __align__(16) int8_t sA[BM * LDSW];
    __shared__ __align__(16) int8_t sB[BN * LDSW];
    __shared__ float sAs[BM], sBs[BN];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const int wm   = wid / WNW, wn = wid % WNW;
    const int r    = lane & 15, g = lane >> 4;
    const int bm0  = (int)blockIdx.x * BM;   /* M fastest: blocks sharing a B tile run together */
    const int bn0  = (int)blockIdx.y * BN;
    if (!ws_resolve_dev(ws)) return;

    /* Global -> register assignment. A: two 16-byte chunks a thread (128 rows x 4 chunks).
     * B: one 16-byte chunk (32 codes) a thread (128 columns x 2 chunks). */
    uint4 ra[NA], rb[NB];
    int   zb[NB];
    float s_pref = 0.0f;

    auto gload = [&](int st) {
        const int kb = st * BK;
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int idx = i * NT + tid, row = idx / CPR, c = idx % CPR;
            const int m = bm0 + row;
            ra[i] = (m < M) ? *(const uint4*)(A + (long long)m * lda + kb + c * 16) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int idx = i * NT + tid, n = bn0 + idx / BPR, c = idx % BPR;
            rb[i] = (n < N) ? *(const uint4*)(B_u4 + (long long)n * ldb_bytes + (kb >> 1) + c * 16)
                            : make_uint4(0u, 0u, 0u, 0u);
        }
        if ((st % SPG) == 0) {                       /* a new group: its scales and zeros */
            const int grp = kb >> 7;
            if (tid < BM) {
                const int m = bm0 + tid;
                s_pref = (m < M) ? Ascale[(long long)m * ldas + (SYM ? 0 : grp)] : 0.0f;
            } else if (tid < BM + BN) {
                const int n = bn0 + tid - BM;
                s_pref = (n < N) ? ws_scale_at(ws, n, grp) : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                const int n = bn0 + (i * NT + tid) / BPR;
                zb[i] = SYM ? 8 : (n < N) ? ws_zero_at(ws, n, grp) : 0;
            }
        }
    };

    auto sstore = [&](int st) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int idx = i * NT + tid, row = idx / CPR, c = idx % CPR;
            *(uint4*)(sA + row * LDSW + ((c ^ (row & (CPR - 1))) * 16)) = ra[i];
        }
        /* 32 codes, byte i holding k = 2i (low nibble) and 2i + 1, to 32 int8 in k order. */
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int idx = i * NT + tid, col = idx / BPR, c = idx % BPR;
            const uint32_t zz = (uint32_t)(zb[i] & 0xff) * 0x01010101u;
            const uint32_t sx = SYM ? 0x88888888u : 0u;     /* signed i4 to u4 with zero 8 */
            const uint32_t w[4] = { rb[i].x ^ sx, rb[i].y ^ sx, rb[i].z ^ sx, rb[i].w ^ sx };
            uint32_t o[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t lo = w[j] & 0x0f0f0f0fu, hi = (w[j] >> 4) & 0x0f0f0f0fu;
                const uint32_t x0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
                const uint32_t x1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
                o[2 * j]     = ((x0 | 0x80808080u) - zz) ^ 0x80808080u;   /* bytewise code - zero */
                o[2 * j + 1] = ((x1 | 0x80808080u) - zz) ^ 0x80808080u;
            }
            if (SYM) {   /* the activation's step order: columns 4..7 and 8..11 of each 16 swap */
                uint32_t t = o[1]; o[1] = o[2]; o[2] = t;
                t = o[5]; o[5] = o[6]; o[6] = t;
            }
            const int sw = col & (CPR - 1);
            *(uint4*)(sB + col * LDSW + (((2 * c) ^ sw) * 16))     = make_uint4(o[0], o[1], o[2], o[3]);
            *(uint4*)(sB + col * LDSW + (((2 * c + 1) ^ sw) * 16)) = make_uint4(o[4], o[5], o[6], o[7]);
        }
        if ((st % SPG) == 0) {
            if (tid < BM)           sAs[tid] = s_pref;
            else if (tid < BM + BN) sBs[tid - BM] = s_pref;
        }
    };

    v4float acc[4][TN];
    v4int   gacc[4][TN];
#pragma unroll
    for (int tm = 0; tm < 4; ++tm)
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int nst = K / BK;
    gload(0);
    for (int st = 0; st < nst; ++st) {
        __syncthreads();
        sstore(st);
        __syncthreads();
        if (st + 1 < nst) gload(st + 1);
        if ((st % SPG) == 0) {
#pragma unroll
            for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) gacc[tm][tn] = {0, 0, 0, 0};
        }
#pragma unroll
        for (int kh = 0; kh < BK / 64; ++kh) {
            int4 af[4], bf[TN];
#pragma unroll
            for (int t = 0; t < 4; ++t)
                af[t] = *(const int4*)(sA + (wm * 64 + t * 16 + r) * LDSW + (((4 * kh + g) ^ (r & (CPR - 1))) * 16));
#pragma unroll
            for (int t = 0; t < TN; ++t)
                bf[t] = *(const int4*)(sB + (wn * WTN + t * 16 + r) * LDSW + (((4 * kh + g) ^ (r & (CPR - 1))) * 16));
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4) {
#pragma unroll
                for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn)
                        gacc[tm][tn] = mfma_i8(af[tm][s4], bf[tn][s4], gacc[tm][tn]);
            }
        }
        if ((st % SPG) == SPG - 1) {                                /* group end: scale into f32 */
            float bs[TN];
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) bs[tn] = sBs[wn * WTN + tn * 16 + r];
#pragma unroll
            for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float as = sAs[wm * 64 + tm * 16 + 4 * g + e];
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn)
                        acc[tm][tn][e] = acc[tm][tn][e] + (float)gacc[tm][tn][e] * (as * bs[tn]);
                }
        }
    }

    const int mr = bm0 + wm * 64 + 4 * g;              /* row pointers once, uniform offsets */
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int n = bn0 + wn * WTN + tn * 16 + r;
        if (n >= N) continue;
        uint16_t* yp = Y + (long long)mr * ldy + n;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int mo = tm * 16 + e;
                if (mr + mo < M) yp[(long long)mo * ldy] = f32_to_bf16_nb(acc[tm][tn][e]);
            }
    }
}

/* ---- 3a'. i8a8 / i8a8h (IQ8R) prefill tile: gemm_w4a8i8_t128_kernel's, int8 weights -------
 *
 * The same 128x128 block, LDS staging, next-stage prefetch and 16-byte operand permutation as the
 * w4a8i8 tile, with B's int8 codes copied to LDS as they are (no zero point), and GROUP 128 or 256
 * of K under one (a_scale, b_scale) pair: plain or two-level (IQ8R's u8 a 256 under a bf16 a row,
 * ws_scale_at). The group epilogue is gemm_i8a8_tiled_mfma_kernel's arithmetic, acc +
 * float(int_acc) * (a_scale * b_scale), groups ascending, so the two agree bit for bit. Needs
 * 16-byte aligned A and B rows. Krea 2's DiT (M ~ 4300, N up to 32768, K 6144 / 16384) ran at
 * ~17 TOPS on the 64x64 tile. */
template <int GROUP, int BK, int NT>
__global__ void __launch_bounds__(NT)
gemm_i8a8_t128_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                      const int8_t* __restrict__ B, WScaleZero ws,
                      uint16_t* __restrict__ Y, int M, int N, int K,
                      long long lda, long long ldas, long long ldb, long long ldy)
{
    using namespace w4t;
    constexpr int LDSW = BK;                         /* swizzled rows, as gemm_w4a8i8_t128_kernel */
    constexpr int SPG  = GROUP / BK;                 /* stages a group */
    constexpr int NA   = BM * BK / 16 / NT;          /* A 16-byte chunks a thread */
    constexpr int CPR  = BK / 16;                    /* 16-byte chunks a row (A and B) */
    constexpr int NB   = BN * BK / 16 / NT;          /* B 16-byte chunks a thread */
    constexpr int WNW  = NT / 128;                   /* waves across N: 2 or 4 */
    constexpr int TN   = 4 / (WNW / 2);              /* 16-wide tiles a wave across N: 4 or 2 */
    constexpr int WTN  = TN * 16;
    static_assert(GROUP % BK == 0, "a stage never straddles a group");
    __shared__ __align__(16) int8_t sA[BM * LDSW];
    __shared__ __align__(16) int8_t sB[BN * LDSW];
    __shared__ float sAs[BM], sBs[BN];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const int wm   = wid / WNW, wn = wid % WNW;
    const int r    = lane & 15, g = lane >> 4;
    const int bm0  = (int)blockIdx.x * BM;   /* M fastest: blocks sharing a B tile run together */
    const int bn0  = (int)blockIdx.y * BN;
    if (!ws_resolve_dev(ws)) return;

    uint4 ra[NA], rb[NB];
    float s_pref = 0.0f;

    auto gload = [&](int st) {
        const int kb = st * BK;
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int idx = i * NT + tid, row = idx / CPR, c = idx % CPR;
            const int m = bm0 + row;
            ra[i] = (m < M) ? *(const uint4*)(A + (long long)m * lda + kb + c * 16) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int idx = i * NT + tid, n = bn0 + idx / CPR, c = idx % CPR;
            rb[i] = (n < N) ? *(const uint4*)(B + (long long)n * ldb + kb + c * 16) : make_uint4(0u, 0u, 0u, 0u);
        }
        if ((st % SPG) == 0) {                       /* a new group: its scales */
            const int grp = kb / GROUP;
            if (tid < BM) {
                const int m = bm0 + tid;
                s_pref = (m < M) ? Ascale[(long long)m * ldas + grp] : 0.0f;
            } else if (tid < BM + BN) {
                const int n = bn0 + tid - BM;
                s_pref = (n < N) ? ws_scale_at(ws, n, grp) : 0.0f;
            }
        }
    };

    auto sstore = [&](int st) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int idx = i * NT + tid, row = idx / CPR, c = idx % CPR;
            *(uint4*)(sA + row * LDSW + ((c ^ (row & (CPR - 1))) * 16)) = ra[i];
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int idx = i * NT + tid, col = idx / CPR, c = idx % CPR;
            *(uint4*)(sB + col * LDSW + ((c ^ (col & (CPR - 1))) * 16)) = rb[i];
        }
        if ((st % SPG) == 0) {
            if (tid < BM)           sAs[tid] = s_pref;
            else if (tid < BM + BN) sBs[tid - BM] = s_pref;
        }
    };

    v4float acc[4][TN];
    v4int   gacc[4][TN];
#pragma unroll
    for (int tm = 0; tm < 4; ++tm)
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int nst = K / BK;
    gload(0);
    for (int st = 0; st < nst; ++st) {
        __syncthreads();
        sstore(st);
        __syncthreads();
        if (st + 1 < nst) gload(st + 1);
        if ((st % SPG) == 0) {
#pragma unroll
            for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) gacc[tm][tn] = {0, 0, 0, 0};
        }
#pragma unroll
        for (int kh = 0; kh < BK / 64; ++kh) {
            int4 af[4], bf[TN];
#pragma unroll
            for (int t = 0; t < 4; ++t)
                af[t] = *(const int4*)(sA + (wm * 64 + t * 16 + r) * LDSW + (((4 * kh + g) ^ (r & (CPR - 1))) * 16));
#pragma unroll
            for (int t = 0; t < TN; ++t)
                bf[t] = *(const int4*)(sB + (wn * WTN + t * 16 + r) * LDSW + (((4 * kh + g) ^ (r & (CPR - 1))) * 16));
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4) {
#pragma unroll
                for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn)
                        gacc[tm][tn] = mfma_i8(af[tm][s4], bf[tn][s4], gacc[tm][tn]);
            }
        }
        if ((st % SPG) == SPG - 1) {                                /* group end: scale into f32 */
            float bs[TN];
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) bs[tn] = sBs[wn * WTN + tn * 16 + r];
#pragma unroll
            for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float as = sAs[wm * 64 + tm * 16 + 4 * g + e];
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn)
                        acc[tm][tn][e] = acc[tm][tn][e] + (float)gacc[tm][tn][e] * (as * bs[tn]);
                }
        }
    }

    const int mr = bm0 + wm * 64 + 4 * g;              /* row pointers once, uniform offsets */
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int n = bn0 + wn * WTN + tn * 16 + r;
        if (n >= N) continue;
        uint16_t* yp = Y + (long long)mr * ldy + n;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int mo = tm * 16 + e;
                if (mr + mo < M) yp[(long long)mo * ldy] = f32_to_bf16_nb(acc[tm][tn][e]);
            }
    }
}

/* ---- 3a''. i8a8h group 256 (IQ8R) prefill tile: gemm_i8a8_t128_kernel's block, waves and MFMA
 * order with a double-buffered LDS (BK = 64, one barrier a stage), the stage loop unrolled over a
 * group so its body is one basic block (the last prefetch is clamped, not branched around), the
 * next group's scales fetched a group ahead and each group's int -> f32 epilogue issued under the
 * next group's first MFMAs. Same arithmetic in the same order, so the bytes match the BK = 128
 * tile; group 128 keeps the BK = 128 tile. */
template <int GROUP>
__global__ void __launch_bounds__(512)
gemm_i8a8_t128db_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                        const int8_t* __restrict__ B, WScaleZero ws,
                        uint16_t* __restrict__ Y, int M, int N, int K,
                        long long lda, long long ldas, long long ldb, long long ldy)
{
    using namespace w4t;
    constexpr int NT   = 512;
    constexpr int BK   = 64;
    /* LDS rows are BK = 64 bytes unpadded, the row's four 16-byte chunks XOR-swizzled by
     * row & 3. The old 80-byte pitch left the fragment reads (16 rows x 4 chunks a wave,
     * ds_read_b128) 2-way bank conflicted on gfx908: 64 B/clk a CU against 128 (measured;
     * pitches 96 + 64k and this swizzle reach 128). */
    constexpr int LDSW = BK;
    constexpr int SPG  = GROUP / BK;
    constexpr int NA   = BM * BK / 16 / NT;
    constexpr int CPR  = BK / 16;
    constexpr int NB   = BN * BK / 16 / NT;
    constexpr int WNW  = NT / 128;
    constexpr int TN   = 4 / (WNW / 2);
    constexpr int WTN  = TN * 16;
    static_assert(SPG % 2 == 0, "buffer parity is the stage's parity within a group");
    __shared__ __align__(16) int8_t sA[2][BM * LDSW];
    __shared__ __align__(16) int8_t sB[2][BN * LDSW];
    __shared__ float sAs[2][BM], sBs[2][BN];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const int wm   = wid / WNW, wn = wid % WNW;
    const int r    = lane & 15, g = lane >> 4;
    const int bm0  = (int)blockIdx.x * BM;
    const int bn0  = (int)blockIdx.y * BN;
    if (!ws_resolve_dev(ws)) return;
    const int nst = K / BK, ngr = K / GROUP;

    /* This thread's global rows and LDS slots, fixed for the whole K loop. */
    const int8_t* pa[NA]; const int8_t* pb[NB];
    int oa[NA], ob[NB];
    bool va[NA], vb[NB];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int idx = i * NT + tid, row = idx / CPR, c = idx % CPR;
        va[i] = bm0 + row < M;
        pa[i] = A + (long long)(va[i] ? bm0 + row : 0) * lda + c * 16;
        oa[i] = row * LDSW + ((c ^ (row & 3)) * 16);
    }
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int idx = i * NT + tid, col = idx / CPR, c = idx % CPR;
        vb[i] = bn0 + col < N;
        pb[i] = B + (long long)(vb[i] ? bn0 + col : 0) * ldb + c * 16;
        ob[i] = col * LDSW + ((c ^ (col & 3)) * 16);
    }

    uint4 ra[NA], rb[NB];
    auto gload = [&](int st) {
        const int kb = (st < nst ? st : nst - 1) * BK;      /* past the end: reload, unused */
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            ra[i] = *(const uint4*)(pa[i] + kb);
            if (!va[i]) ra[i] = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            rb[i] = *(const uint4*)(pb[i] + kb);
            if (!vb[i]) rb[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int i = 0; i < NA; ++i) *(uint4*)(&sA[buf][oa[i]]) = ra[i];
#pragma unroll
        for (int i = 0; i < NB; ++i) *(uint4*)(&sB[buf][ob[i]]) = rb[i];
    };
    /* Group grp's scale for this thread's row (threads 0..127: A rows; 128..255: B columns). */
    auto sfetch = [&](int grp) -> float {
        if (grp >= ngr) grp = ngr - 1;
        float s = 0.0f;
        if (tid < BM) {
            const int m = bm0 + tid;
            if (m < M) s = Ascale[(long long)m * ldas + grp];
        } else if (tid < BM + BN) {
            const int n = bn0 + tid - BM;
            if (n < N) s = ws_scale_at(ws, n, grp);
        }
        return s;
    };
    auto sput = [&](int p, float s) {
        if (tid < BM)           sAs[p][tid] = s;
        else if (tid < BM + BN) sBs[p][tid - BM] = s;
    };

    v4float acc[4][TN];
    v4int   gacc[4][TN], pend[4][TN];
    float   pas[4][4], pbs[TN];
#pragma unroll
    for (int tm = 0; tm < 4; ++tm)
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) { acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f}; pend[tm][tn] = {0, 0, 0, 0}; }
#pragma unroll
    for (int tm = 0; tm < 4; ++tm)
#pragma unroll
        for (int e = 0; e < 4; ++e) pas[tm][e] = 0.0f;
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) pbs[tn] = 0.0f;

    auto epilogue = [&]() {
#pragma unroll
        for (int tm = 0; tm < 4; ++tm)
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int tn = 0; tn < TN; ++tn)
                    acc[tm][tn][e] = acc[tm][tn][e] + (float)pend[tm][tn][e] * (pas[tm][e] * pbs[tn]);
    };
    /* B's fragments first, then A's row tiles, and the MFMAs row tile by row tile: the first
     * MFMAs wait only for B and A's first tile instead of every fragment (int32 sums: any order
     * gives the same bits). */
    auto compute = [&](int buf) {
        int4 af[4], bf[TN];
#pragma unroll
        for (int t = 0; t < TN; ++t)
            bf[t] = *(const int4*)(&sB[buf][(wn * WTN + t * 16 + r) * LDSW + 16 * (g ^ (r & 3))]);
#pragma unroll
        for (int t = 0; t < 4; ++t)
            af[t] = *(const int4*)(&sA[buf][(wm * 64 + t * 16 + r) * LDSW + 16 * (g ^ (r & 3))]);
#pragma unroll
        for (int tm = 0; tm < 4; ++tm)
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
                for (int tn = 0; tn < TN; ++tn)
                    gacc[tm][tn] = mfma_i8(af[tm][s4], bf[tn][s4], gacc[tm][tn]);
    };

    /* Prologue: stage 0 in buffer 0, group 0's scales in parity 0. */
    gload(0);
    sput(0, sfetch(0));
    sstore(0);
    __syncthreads();
    for (int gr = 0; gr < ngr; ++gr) {
        const float s_next = sfetch(gr + 1);                 /* in flight for the whole group */
#pragma unroll
        for (int j = 0; j < SPG; ++j) {
            const int st = gr * SPG + j;
            gload(st + 1);
            if (j == 0) {
#pragma unroll
                for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) gacc[tm][tn] = {0, 0, 0, 0};
            }
            /* Scheduling fences between the phases (loads, MFMAs, epilogue, LDS store, barrier):
             * without them the compiler spreads the epilogue's VALU through the MFMA stream and
             * past the barrier. */
            __builtin_amdgcn_sched_barrier(0);
            compute(j & 1);
            __builtin_amdgcn_sched_barrier(0);
            if (j == 0) epilogue();                          /* the previous group's (zero at gr 0) */
            if (j == SPG - 1) {
                const int p = gr & 1;
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) pbs[tn] = sBs[p][wn * WTN + tn * 16 + r];
#pragma unroll
                for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                    for (int e = 0; e < 4; ++e) pas[tm][e] = sAs[p][wm * 64 + tm * 16 + 4 * g + e];
#pragma unroll
                for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                    for (int tn = 0; tn < TN; ++tn) pend[tm][tn] = gacc[tm][tn];
                sput(p ^ 1, s_next);
            }
            __builtin_amdgcn_sched_barrier(0);
            sstore((j + 1) & 1);
            __builtin_amdgcn_sched_barrier(0);
            __syncthreads();
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    epilogue();

    const int mr = bm0 + wm * 64 + 4 * g;              /* row pointers once, uniform offsets */
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int n = bn0 + wn * WTN + tn * 16 + r;
        if (n >= N) continue;
        uint16_t* yp = Y + (long long)mr * ldy + n;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int mo = tm * 16 + e;
                if (mr + mo < M) yp[(long long)mo * ldy] = f32_to_bf16_nb(acc[tm][tn][e]);
            }
    }
}

/* ===================================================================== 3b. w2a8 MFMA GEMM
 *
 * 2-bit unsigned weight codes (4 per byte) with f16 scale and u8/u2 zero point per 128 of K,
 * against quant_act_i8's step-ordered int8 activation, per-row f32 a_scale [M], and group-major
 * a_sum [K/128, Mpad] where Mpad = ceil(M/16)*16:
 *   sub = sum_{k=0}^{127} a_logical[m, k] * code[n, k] - zero[n, g] * a_sum[g * Mpad + m]
 *   acc += (sub * a_scale[m]) * scale[n, g]
 */
__device__ __forceinline__ int unpack_u2x4_i8(uint8_t raw)
{
    const uint32_t b0 =  raw        & 0x03u;
    const uint32_t b1 = (raw >> 2)  & 0x03u;
    const uint32_t b2 = (raw >> 4)  & 0x03u;
    const uint32_t b3 = (raw >> 6)  & 0x03u;
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__global__ void __launch_bounds__(kBlock)
gemm_w2a8_mfma_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                      const uint8_t* __restrict__ B_u2, WScaleZero ws,
                      const float* __restrict__ Asum, uint16_t* __restrict__ Y,
                      int M, int N, int K, int mpad,
                      long long lda, long long ldas, long long ldb_bytes, long long ldy)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0  = (int)blockIdx.y * 16;
    const int n0  = (int)blockIdx.x * 64 + wid * 16;
    const int m_a = m0 + r;
    const int n_b = n0 + r;
    if (!ws_resolve_dev(ws)) return;

    /* K permuted the same way for both operands: in each 64 columns, lane group g step s takes
     * columns 16g + 4s .. + 3. The weight's are byte s of the dword at column 16g; quant_act_i8's
     * step order (bits 2 and 3 of the column swapped) puts the activation's at dword swap(s) of the
     * 16 bytes at stored column 16g. */
    v4float acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ng = K / 128;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * 128;
        const int z      = (n_b < N) ? ws_zero_at(ws, n_b, grp) : 0;
        const float b_sc = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
        v4int g_acc = {0, 0, 0, 0};

#pragma unroll
        for (int kh = 0; kh < 128; kh += 64) {
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (m_a < M) av = *(const uint4*)(A + (long long)m_a * lda + k_base + kh + 16 * g);
            uint32_t bw = 0;
            if (n_b < N) __builtin_memcpy(&bw, B_u2 + (long long)n_b * ldb_bytes + ((k_base + kh) >> 2) + 4 * g, 4);
            const uint32_t ad[4] = { av.x, av.z, av.y, av.w };   /* dword swap(s) */
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4)
                g_acc = mfma_i8((int)ad[s4], unpack_u2x4_i8((uint8_t)(bw >> (8 * s4))), g_acc);
        }

#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            const float a_sc   = (m_out < M) ? Ascale[(long long)m_out * ldas] : 0.0f;
            const float asum_v = (m_out < M) ? Asum[(long long)grp * mpad + m_out] : 0.0f;
            const float sub    = (float)g_acc[e] - (float)z * asum_v;
            acc[e] = acc[e] + (sub * a_sc) * b_sc;
        }
    }

    if (n_b < N) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            if (m_out < M)
                Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[e]);
        }
    }
}

/* ===================================================================== 4. fp8a16 and fp8a8 GEMMs */

__device__ __forceinline__ v4half unpack_e4m3x4_f16(uint32_t raw4)
{
    uint32_t p0 = cdna_e4m3x2_alu( raw4        & 0xffu, (raw4 >>  8) & 0xffu);
    uint32_t p1 = cdna_e4m3x2_alu((raw4 >> 16) & 0xffu, (raw4 >> 24) & 0xffu);
    uint32_t p[2] = { p0, p1 };
    v4half r;
    __builtin_memcpy(&r, p, 8);
    return r;
}

template <int MT, bool A_IS_F16>
__global__ void __launch_bounds__(kBlock)
gemm_fp8a16_m1_kernel(const uint16_t* __restrict__ A, const uint8_t* __restrict__ B_fp8,
                      WScaleZero ws, uint16_t* __restrict__ Y,
                      int M, int N, int K, long long lda, long long ldb, long long ldy)
{
    /* 16 lanes collaborate on one N-row (16 * 8 = 128 K elements = 1 group per step). */
    const int lane   = (int)threadIdx.x & (kWave - 1);
    const int wid    = (int)threadIdx.x / kWave;
    const int subrow = lane >> 4;
    const int klane  = lane & 15;
    const int n      = (int)blockIdx.x * 16 + wid * 4 + subrow;
    if (n >= N) return;
    if (!ws_resolve_dev(ws)) return;

    const uint8_t* brow = B_fp8 + (long long)n * ldb;
    const int ng = K / 128;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int grp = 0; grp < ng; ++grp) {
        const int k = grp * 128 + klane * 8;
        const float b_sc = ws_scale_at(ws, n, grp);
        const uint2 c = *(const uint2*)(brow + k);
        uint32_t w[4];
        cdna_e4m3x8_decode<1>(nullptr, c, w);

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 av = *(const uint4*)(A + (long long)m * lda + k);
                const uint32_t a0 = A_IS_F16 ? av.x : bf16x2_to_f16x2(av.x);
                const uint32_t a1 = A_IS_F16 ? av.y : bf16x2_to_f16x2(av.y);
                const uint32_t a2 = A_IS_F16 ? av.z : bf16x2_to_f16x2(av.z);
                const uint32_t a3 = A_IS_F16 ? av.w : bf16x2_to_f16x2(av.w);
                float p = 0.0f;
                p = dot2_f16x2(a0, w[0], p);
                p = dot2_f16x2(a1, w[1], p);
                p = dot2_f16x2(a2, w[2], p);
                p = dot2_f16x2(a3, w[3], p);
                acc[m] = acc[m] + p * b_sc;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            float v = cdna_xor_sum<16>(acc[m]);
            if (klane == 0)
                Y[(long long)m * ldy + n] = f32_to_bf16(v);
        }
    }
}

__global__ void __launch_bounds__(kBlock)
gemm_fp8a8_mfma_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
                       const uint8_t* __restrict__ B, WScaleZero ws,
                       uint16_t* __restrict__ Y, int M, int N, int K,
                       long long lda, long long ldas, long long ldb, long long ldy)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0  = (int)blockIdx.y * 16;
    const int n0  = (int)blockIdx.x * 64 + wid * 16;
    const int m_a = m0 + r;
    const int n_b = n0 + r;
    if (!ws_resolve_dev(ws)) return;

    v4float acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ng = K / 128;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * 128;
        v4float g_acc = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const int k = k_base + ks + 4 * g;
            v4half a_frag = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (m_a < M) {
                uint32_t raw = 0;
                __builtin_memcpy(&raw, A + (long long)m_a * lda + k, 4);
                a_frag = unpack_e4m3x4_f16(raw);
            }
            v4half b_frag = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (n_b < N) {
                uint32_t raw = 0;
                __builtin_memcpy(&raw, B + (long long)n_b * ldb + k, 4);
                b_frag = unpack_e4m3x4_f16(raw);
            }
            g_acc = mfma_f16(a_frag, b_frag, g_acc);
        }

        const float b_sc = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + grp] : 0.0f;
            acc[e] = acc[e] + g_acc[e] * (a_sc * b_sc);
        }
    }

    if (n_b < N) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            if (m_out < M)
                Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[e]);
        }
    }
}

/* ===================================================================== 5. mxfp4a8 (a DFlash drafter's linears)
 *
 * quant_act_fp8's E4M3 activation with an f32 scale per (row, 128 of K) against OCP-MXFP4: e2m1
 * codes (two a byte, the first in the low nibble) with an E8M0 exponent per (row, 32 of K). Both
 * decode exactly to f16; each 32-K group is two 16x16x16 f16 MFMAs folded in f32 at its scales. */
__device__ __forceinline__ v4half unpack_e2m1x4_f16(uint32_t raw16)
{
    /* e2m1 -> f16 bits: 0, .5, 1, 1.5, 2, 3, 4, 6, then the negatives */
    const uint16_t lut[8] = { 0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600 };
    v4half r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = (raw16 >> (4 * i)) & 15u;
        const uint16_t h = (uint16_t)(lut[c & 7u] | ((c & 8u) << 12));
        r[i] = __builtin_bit_cast(_Float16, h);
    }
    return r;
}
__device__ __forceinline__ float e8m0_f32(uint8_t e)
{
    if (e == 0) return __uint_as_float(0x00400000u);
    if (e == 255) return __int_as_float(0x7fc00000);
    return __uint_as_float((uint32_t)e << 23);
}

__global__ void __launch_bounds__(kBlock)
gemm_mxfp4a8_mfma_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
                         const uint8_t* __restrict__ B, const uint8_t* __restrict__ Bs,
                         uint16_t* __restrict__ Y, int M, int N, int K,
                         long long lda, long long ldas, long long ldb, long long ldbs, long long ldy)
{
    /* A block's four waves share one 16-column tile and split K by 32-K groups; LDS adds them. */
    __shared__ float red[kWaves][64][4];
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int m0  = (int)blockIdx.y * 16;
    const int n0  = (int)blockIdx.x * 16;
    const int m_a = m0 + r;
    const int n_b = n0 + r;

    v4float acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ng = K / 32;
    for (int grp = wid; grp < ng; grp += kWaves) {
        v4float g_acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int k = grp * 32 + ks + 4 * g;
            v4half a_frag = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (m_a < M) {
                uint32_t raw = 0;
                __builtin_memcpy(&raw, A + (long long)m_a * lda + k, 4);
                a_frag = unpack_e4m3x4_f16(raw);
            }
            v4half b_frag = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (n_b < N) {
                uint16_t raw = 0;
                __builtin_memcpy(&raw, B + (long long)n_b * ldb + (k >> 1), 2);
                b_frag = unpack_e2m1x4_f16(raw);
            }
            g_acc = mfma_f16(a_frag, b_frag, g_acc);
        }
        const float b_sc = (n_b < N) ? e8m0_f32(Bs[(long long)n_b * ldbs + grp]) : 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + (grp >> 2)] : 0.0f;
            acc[e] = acc[e] + g_acc[e] * (a_sc * b_sc);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) red[wid][lane][e] = acc[e];
    __syncthreads();
    if (wid == 0 && n_b < N) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float v = red[0][lane][e] + red[1][lane][e] + red[2][lane][e] + red[3][lane][e];
            const int m_out = m0 + 4 * g + e;
            if (m_out < M) Y[(long long)m_out * ldy + n_b] = f32_to_bf16(v);
        }
    }
}

/* ---- helper to parse bscale (either plain tensor or joined rad.planes scale+zero/scale.1) --- */
int parse_bscale(const RadTensor* bscale, long long N, long long K, long long group,
                 bool expect_zero, WScaleZero* out)
{
    std::memset(out, 0, sizeof(*out));
    out->s_col_shift = (group == 256) ? 8 : 7;
    const long long ng = K / group;

    if (expect_zero || bscale->rank == 1 || bscale->dtype == RAD_U8 || cdna_dim(bscale, 1) == K) {
        out->joined_base = (const uint8_t*)cdna_p(bscale);
        return RAD_OK;
    }

    if (expect_zero) return CDNA_NO(RAD_E_DTYPE);
    int sdt = -1;
    if      (bscale->dtype == RAD_BF16) sdt = 0;
    else if (bscale->dtype == RAD_F16)  sdt = 1;
    else if (bscale->dtype == RAD_F32)  sdt = 2;
    else return CDNA_NO(RAD_E_DTYPE);

    const long long s_rows = cdna_dim(bscale, 0);
    const long long s_cols = cdna_dim(bscale, 1);
    if (s_cols < ng) return CDNA_NO(RAD_E_SHAPE);
    const long long sb128 = (N + 127) / 128;
    if (s_rows == N)          out->s_row_shift = 0;
    else if (s_rows == sb128) out->s_row_shift = 7;
    else return CDNA_NO(RAD_E_SHAPE);

    out->scale       = (const uint8_t*)cdna_p(bscale);
    out->s_row_bytes = s_cols * (sdt == 2 ? 4 : 2);
    out->sdt         = sdt;
    return RAD_OK;
}

}  // namespace

/* ============================================================================ RadLaunchFn shims */

extern "C" int64_t cdna_rad_gemm_nt_q_fp8a8_m16_scratch(const RadArgs* a)
{
    (void)a;
    return 0;
}

/* The 128x128 LDS tile (gemm_i8a8_t128_kernel, t128db at group 256): prefill's, and the M 17..64
 * entry's once the split GEMV would read the weights more often than it is worth. Partial row and
 * column tiles are masked, so any M runs. */
static bool i8a8_t128_fits(const GemmOps& g)
{
    return (g.lda % 16) == 0 && (g.K % 16) == 0 && cdna_aligned(cdna_p(g.a), 16) &&
           cdna_aligned(cdna_p(g.b), 16);
}

static int i8a8_t128_launch(const GemmOps& g, const WScaleZero& ws, long long ldas, hipStream_t s)
{
    const dim3 grid((unsigned)((g.M + w4t::BM - 1) / w4t::BM), (unsigned)((g.N + w4t::BN - 1) / w4t::BN));
    if (g.group == 128)
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_t128_kernel<128, 128, 512>)), grid, dim3(512), s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    else
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_t128db_kernel<256>)), grid, dim3(512), s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_i8a8_m16(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_I8) return CDNA_NO(RAD_E_DTYPE);
    if ((g.group != 128 && g.group != 256) || (g.K % g.group) != 0)
        return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, false, &ws);
    if (rc != RAD_OK) return rc;

    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, g.K / g.group, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    /* Small N at few rows: split K inside the block until the grid has ~4 blocks a CU. From 5
     * rows up the plain GEMV and the skinny MFMA tile give a grid of N / 16 or N / 64 blocks
     * that run the whole K each (124 us at N 2048, K 4096, M 8, against 29 us at M 4), so
     * every N takes the split there, 16 rows a grid.y chunk up to M 64. */
    /* Past 16 rows each chunk rereads the weights, and the 128x128 tile wins once there are more
     * chunks than N affords (MI100, cold weights: 16-row chunk 28 us against the tile's 87 at N
     * 1024 K 2048; 72 against 175 at N 2048 K 4096; 122 against 91 at N 8192, where the tile already
     * wins at 8 rows: 114 against 87 at N 12288). */
    const int chunks = (int)((g.M + 15) / 16);
    const int max_chunks = g.N <= 1024 ? 3 : g.N < 4096 ? 2 : 1;
    /* CDNA_I8_PATH (t128 | sk | gemv | skinny) forces one path, CDNA_I8_COLS the split-K width:
     * for measuring the bands below. */
    static const char* force = getenv("CDNA_I8_PATH");
    static const int force_cols = getenv("CDNA_I8_COLS") ? atoi(getenv("CDNA_I8_COLS")) : 0;
    const bool f_t128 = force && !strcmp(force, "t128"), f_sk = force && !strcmp(force, "sk"),
               f_gemv = force && !strcmp(force, "gemv"), f_skinny = force && !strcmp(force, "skinny");
    static const int s2_ct = getenv("CDNA_I8_CT") ? atoi(getenv("CDNA_I8_CT")) : 1;
    /* The weight-streaming MFMA kernel (gemm_i8a8_skinny2_kernel), nearly flat in M: on the MI100
     * at N 18432 K 3072 it takes 76 / 76 / 78 / 81 / 90 us at M 1 / 2 / 4 / 8 / 16 against the
     * paths below' 74 / 99 / 134 / 245 / 242, and 57 / 64 / 73 at N 3072 K 12288, M 1 / 8 / 16 (67 /
     * 205 / 489). Below N 2048 at four rows or fewer the split-K GEMV is faster (8 us against 13
     * at N 768). Past 16 rows each chunk of 16 rereads the weights, so it stops at 64 rows. */
    const bool s2_default = g.M <= 64 && (g.M >= 5 || g.N >= 2048);
    if (((force && !strcmp(force, "skinny2")) || (!force && s2_default)) && g.M <= 64 && (g.lda % 16) == 0 &&
        cdna_aligned(cdna_p(g.a), 16) && cdna_aligned(cdna_p(g.b), 16) && (g.K % 16) == 0 &&
        cdna_aligned(cdna_p(g.ascale), 4)) {
        const int ct = s2_ct;
        const dim3 grid((unsigned)((g.N + 16 * ct - 1) / (16 * ct)), (unsigned)((g.M + 15) / 16)), block(kBlock);
#define LAUNCH_S2(GRPV, CTV)                                                                      \
    CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_skinny2_kernel<GRPV, CTV>)), grid, block, s,               \
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),                      \
                 (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),                          \
                 (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc)
        if (g.group == 128) { if (ct == 1) LAUNCH_S2(128, 1); else if (ct == 4) LAUNCH_S2(128, 4); else LAUNCH_S2(128, 2); }
        else                { if (ct == 1) LAUNCH_S2(256, 1); else if (ct == 4) LAUNCH_S2(256, 4); else LAUNCH_S2(256, 2); }
#undef LAUNCH_S2
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    if ((f_t128 || (!force && ((g.M > 16 && chunks > max_chunks) || (g.M >= 8 && g.N >= 8192)))) &&
        i8a8_t128_fits(g))
        return i8a8_t128_launch(g, ws, ldas, s);
    if ((f_sk || (!force && ((g.M <= 4 && g.N < 16 * 480) || (g.M > 4 && g.M <= 64)))) && g.M <= 64 &&
        (g.lda % 8) == 0 && cdna_aligned(cdna_p(g.a), 8) && cdna_aligned(cdna_p(g.b), 8)) {
        const long long ng = g.K / g.group;
        /* Measured on the MI100 (cold weights): 4 columns a block (4 K slices) for N 512..2048 at
         * K >= 2048, 8 at N 4096 or at short K; above ~7.7k columns the plain kernel is as fast. */
        int cols = force_cols ? force_cols : (g.N >= 4096 || ng < 8) ? 8 : 4;
        while (cols < 16 && ng % (16 / cols) != 0) cols *= 2;
        if (cols < 16) {
            const int mt = g.M <= 1 ? 1 : g.M <= 2 ? 2 : g.M <= 4 ? 4 : g.M <= 8 ? 8 : 16;
            const dim3 grid((unsigned)((g.N + cols - 1) / cols), (unsigned)((g.M + mt - 1) / mt)),
                block(kBlock);
#define LAUNCH_SK(GRPV, MTV, CV)                                                                  \
    CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_gemv_sk_kernel<GRPV, MTV, CV>)), grid, block, s,           \
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),                      \
                 (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),                          \
                 (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc)
#define LAUNCH_SK_C(GRPV, MTV)                                                                    \
    do {                                                                                          \
        switch (cols) {                                                                           \
            case 8: LAUNCH_SK(GRPV, MTV, 8); break;                                               \
            case 4: LAUNCH_SK(GRPV, MTV, 4); break;                                               \
            case 2: LAUNCH_SK(GRPV, MTV, 2); break;                                               \
            default: LAUNCH_SK(GRPV, MTV, 1); break;                                              \
        }                                                                                         \
    } while (0)
#define LAUNCH_SK_M(GRPV)                                                                         \
    do {                                                                                          \
        if (mt == 1) LAUNCH_SK_C(GRPV, 1);                                                        \
        else if (mt == 2) LAUNCH_SK_C(GRPV, 2);                                                   \
        else if (mt == 4) LAUNCH_SK_C(GRPV, 4);                                                   \
        else if (mt == 8) LAUNCH_SK_C(GRPV, 8);                                                   \
        else LAUNCH_SK_C(GRPV, 16);                                                               \
    } while (0)
            if (g.group == 128) LAUNCH_SK_M(128);
            else                LAUNCH_SK_M(256);
#undef LAUNCH_SK_M
#undef LAUNCH_SK_C
#undef LAUNCH_SK
            return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
        }
    }
    if (!f_skinny && g.M <= 16 && (g.lda % 8) == 0 && cdna_aligned(cdna_p(g.a), 8) && cdna_aligned(cdna_p(g.b), 8)) {
        const dim3 grid((unsigned)((g.N + 15) / 16)), block(kBlock);
#define LAUNCH_I8_GEMV(GRPV, MTV)                                                                 \
    CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_gemv_kernel<GRPV, MTV>)), grid, block, s,                  \
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),                      \
                 (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),                          \
                 (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc)
#define LAUNCH_I8_GEMV_G(GRPV)                                                                    \
    do {                                                                                          \
        if      (g.M == 1) LAUNCH_I8_GEMV(GRPV, 1);                                               \
        else if (g.M == 2) LAUNCH_I8_GEMV(GRPV, 2);                                               \
        else if (g.M <= 4) LAUNCH_I8_GEMV(GRPV, 4);                                               \
        else if (g.M <= 8) LAUNCH_I8_GEMV(GRPV, 8);                                               \
        else               LAUNCH_I8_GEMV(GRPV, 16);                                              \
    } while (0)
        if (g.group == 128) LAUNCH_I8_GEMV_G(128);
        else                LAUNCH_I8_GEMV_G(256);
#undef LAUNCH_I8_GEMV_G
#undef LAUNCH_I8_GEMV
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }

    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 15) / 16)), block(kBlock);
    if (g.group == 128)
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_skinny_mfma_kernel<128>)), grid, block, s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    else
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_skinny_mfma_kernel<256>)), grid, block, s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_i8a8_tiled(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_I8) return CDNA_NO(RAD_E_DTYPE);
    if ((g.group != 128 && g.group != 256) || (g.K % g.group) != 0)
        return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, false, &ws);
    if (rc != RAD_OK) return rc;

    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, g.K / g.group, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    /* The 128x128 LDS tile for prefill-sized M (the 64x64 one below for the rest and for rows that
     * are not 16-byte aligned); both compute the same bytes. */
    if (g.M > 64 && i8a8_t128_fits(g)) return i8a8_t128_launch(g, ws, ldas, s);
    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 63) / 64)), block(kBlock);
    if (g.group == 128)
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_tiled_mfma_kernel<128>)), grid, block, s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    else
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_tiled_mfma_kernel<256>)), grid, block, s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_w4a16_m64(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/0, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_U4) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, /*expect_zero=*/true, &ws);
    if (rc != RAD_OK) return rc;

    const bool a_bf16 = (g.a->dtype == RAD_BF16);
    const long long ldb_bytes = g.K / 2;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (g.M <= 16 && (g.lda % 8) == 0 && cdna_aligned(cdna_p(g.a), 16) &&
        cdna_aligned(cdna_p(g.b), 16)) {
        /* M=1..2: dot2 GEMV (VALU cost grows with M, but it streams best at tiny M).
         * M=3..16: matrix-core kernel, whose VALU work does not depend on M. Picked on an MI100
         * with Gemma 4 31B's shapes (build/bench/w4bench.hip). */
#define LAUNCH_W4_GEMV(MTV, RV, KVV)                                                              \
    do {                                                                                          \
        const dim3 grid((unsigned)((g.N + kWaves * (RV) - 1) / (kWaves * (RV)))), block(kBlock);  \
        if (a_bf16)                                                                               \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_gemv_kernel<MTV, RV, KVV, true>)), grid, block, s, \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,           \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc); \
        else                                                                                      \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_gemv_kernel<MTV, RV, KVV, false>)), grid, block, s, \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,           \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc); \
    } while (0)
#define LAUNCH_W4_MFMA_SMALL(UV, KSV)                                                             \
    do {                                                                                          \
        constexpr int kTiles = kWaves / (KSV);                                                    \
        const dim3 grid((unsigned)((g.N + 16 * kTiles - 1) / (16 * kTiles))), block(kBlock);      \
        if (a_bf16)                                                                               \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_mfma_small_kernel<UV, KSV, true>)), grid, block, s, \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,           \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc); \
        else                                                                                      \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_mfma_small_kernel<UV, KSV, false>)), grid, block, s, \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,           \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc); \
    } while (0)
        if      (g.M == 1) LAUNCH_W4_GEMV(1, 4, 32);
        else if (g.M == 2) LAUNCH_W4_GEMV(2, 4, 16);
        else if (g.M <= 4 && g.N >= 16384) LAUNCH_W4_MFMA_SMALL(1, 4);
        else if (g.M <= 8) LAUNCH_W4_MFMA_SMALL(2, 4);
        else               LAUNCH_W4_MFMA_SMALL(2, 2);
#undef LAUNCH_W4_MFMA_SMALL
#undef LAUNCH_W4_GEMV
    } else {
        const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 63) / 64)), block(kBlock);
        if (a_bf16)
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_mfma_kernel<128, true>)), grid, block, s,
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc);
        else
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_mfma_kernel<128, false>)), grid, block, s,
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_w4a8i8(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_U4) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, /*expect_zero=*/true, &ws);
    if (rc != RAD_OK) return rc;

    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, g.K / g.group, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);

    const long long ldb_bytes = g.K / 2;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    if (g.M > 64 && (g.lda % 16) == 0 && (ldb_bytes % 16) == 0 &&
        cdna_aligned(cdna_p(g.a), 16) && cdna_aligned(cdna_p(g.b), 16)) {
        const dim3 grid((unsigned)((g.M + w4t::BM - 1) / w4t::BM), (unsigned)((g.N + w4t::BN - 1) / w4t::BN));
        CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a8i8_t128_kernel<128, 512>)), grid, dim3(512), s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const uint8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, ldb_bytes, g.ldc);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 63) / 64)), block(kBlock);
    CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a8i8_tiled_mfma_kernel<128>)), grid, block, s,
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                 (const uint8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                 (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, ldb_bytes, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* Where gemm_w4a8_mfma_small_kernel (64-row slices of M, B read once a slice) beats the
 * 128x128 tile: to M 64 always, and to M 256 while N is narrow enough that the tile's grid
 * leaves the card's 120 CUs short (N 4096..8192 and Gemma 4's 5376 on an MI100: 1.3-2.5x). */
static bool w4a8_small_m(long long M, long long N) { return M <= 64 || (M <= 256 && N < 16384); }

/* `w4a8`: signed i4 weights [N, K/2] with an f16 scale per (row, 128 of K), laid out as the szj
 * form with zero 8 (cdna_layout_gemm_nt_q_w4s, which declines any other scale), against
 * quant_act_i8's codes in the step order and one f32 scale a row. M = 1: the w4a8i8 GEMV with
 * SYM; up to w4a8_small_m: gemm_w4a8_mfma_small_kernel; past it the w4a8i8 128x128 tile with
 * SYM; the 64x64 tile for rows not 16-byte aligned. The laid-out operand arrives with the
 * plane's logical shape, so its form is not read from the tensor. */

extern "C" int cdna_rad_gemm_nt_q_w4a8(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_I4) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, /*expect_zero=*/true, &ws);   /* the szj blob */
    if (rc != RAD_OK) return rc;

    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, 1, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);

    const long long ldb_bytes = g.K / 2;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const bool al16 = (g.lda % 16) == 0 && (ldb_bytes % 16) == 0 &&
                      cdna_aligned(cdna_p(g.a), 16) && cdna_aligned(cdna_p(g.b), 16);
    if (al16 && g.M == 1) {
#define LAUNCH_W4A8_GEMV(MTV, RV, KVV)                                                            \
    do {                                                                                          \
        const dim3 grid((unsigned)((g.N + kWaves * (RV) - 1) / (kWaves * (RV)))), block(kBlock);  \
        CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a8_gemv_kernel<MTV, RV, KVV>)), grid, block, s,           \
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),                  \
                     (const uint8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, \
                     (int)g.K, g.lda, ldas, ldb_bytes, g.ldc);                                    \
    } while (0)
        LAUNCH_W4A8_GEMV(1, 4, 32);
#undef LAUNCH_W4A8_GEMV
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    if (al16 && w4a8_small_m(g.M, g.N)) {
#define LAUNCH_W4A8_SMALL(UV, KSV, MTV)                                                           \
    do {                                                                                          \
        constexpr int kTiles = kWaves / (KSV);                                                    \
        const dim3 grid((unsigned)((g.N + 16 * kTiles - 1) / (16 * kTiles)),                      \
                        (unsigned)((g.M + 16 * (MTV) - 1) / (16 * (MTV)))), block(kBlock);        \
        CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a8_mfma_small_kernel<UV, KSV, MTV>)), grid, block, s,      \
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),                  \
                     (const uint8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, \
                     (int)g.K, g.lda, ldas, ldb_bytes, g.ldc);                                    \
    } while (0)
        /* Four waves split K on every shape measured (one 16-row weight tile a block). */
        if      (g.M <= 16) LAUNCH_W4A8_SMALL(2, 4, 1);
        else if (g.M <= 32) LAUNCH_W4A8_SMALL(2, 4, 2);
        else if (g.M <= 48) LAUNCH_W4A8_SMALL(1, 4, 3);
        else                LAUNCH_W4A8_SMALL(1, 4, 4);
#undef LAUNCH_W4A8_SMALL
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    if (al16 && g.M > 64) {
        const dim3 grid((unsigned)((g.M + w4t::BM - 1) / w4t::BM), (unsigned)((g.N + w4t::BN - 1) / w4t::BN));
        CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a8i8_t128_kernel<128, 512, true>)), grid, dim3(512), s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const uint8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, ldb_bytes, g.ldc);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 63) / 64)), block(kBlock);
    CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a8i8_tiled_mfma_kernel<128, true>)), grid, block, s,
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                 (const uint8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                 (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, ldb_bytes, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_w2a8(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_U2 || !g.asum || g.asum->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, /*expect_zero=*/true, &ws);
    if (rc != RAD_OK) return rc;

    const long long ldas = g.ascale->rank ? g.ascale->stride[0] : 1;
    const long long mpad = ((g.M + 15) / 16) * 16;
    if (ldas <= 0 || cdna_numel(g.asum) < (g.K / 128) * mpad)
        return CDNA_NO(RAD_E_SHAPE);

    const long long ldb_bytes = g.K / 4;
    if (g.lda % 16 || !cdna_aligned(cdna_p(g.a), 16) || !cdna_aligned(cdna_p(g.b), 4))
        return CDNA_NO(RAD_E_ALIGN);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 15) / 16)), block(kBlock);
    CDNA_KLAUNCH(gemm_w2a8_mfma_kernel, grid, block, s,
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                 (const uint8_t*)cdna_p(g.b), ws, (const float*)cdna_p(g.asum),
                 (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, (int)mpad,
                 g.lda, ldas, ldb_bytes, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_fp8a16_m1(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/0, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_F8E4M3) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0 || g.M > 8) return CDNA_NO(RAD_E_SHAPE);
    if ((g.lda % 8) != 0 || !cdna_aligned(cdna_p(g.a), 16) || !cdna_aligned(cdna_p(g.b), 8))
        return CDNA_NO(RAD_E_ALIGN);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, false, &ws);
    if (rc != RAD_OK) return rc;

    const bool a_f16 = (g.a->dtype == RAD_F16);
    const dim3 grid((unsigned)((g.N + 15) / 16)), block(kBlock);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

#define LAUNCH_FP8_M1(MTV)                                                                       \
    do {                                                                                         \
        if (a_f16)                                                                               \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_fp8a16_m1_kernel<MTV, true>)), grid, block, s,         \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,          \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, g.K, g.ldc); \
        else                                                                                     \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_fp8a16_m1_kernel<MTV, false>)), grid, block, s,        \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,          \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, g.K, g.ldc); \
    } while (0)
    if      (g.M == 1) LAUNCH_FP8_M1(1);
    else if (g.M == 2) LAUNCH_FP8_M1(2);
    else if (g.M <= 4) LAUNCH_FP8_M1(4);
    else               LAUNCH_FP8_M1(8);
#undef LAUNCH_FP8_M1
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static int launch_fp8a8(const RadArgs* a, RadStream stream)
{
    if (a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* A  = cdna_opt(a, Q_A);
    const RadTensor* AS = cdna_opt(a, Q_ASCALE);
    const RadTensor* B  = cdna_opt(a, Q_B);
    const RadTensor* BS = cdna_opt(a, Q_BSCALE);
    const RadTensor* Y  = cdna_opt(a, Q_Y);
    if (!A || !AS || !B || !BS || !Y) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != RAD_F8E4M3 || AS->dtype != RAD_F32 || B->dtype != RAD_F8E4M3 || Y->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);

    const long long N     = cdna_geti_or(a, "N", cdna_dim(B, 0));
    const long long K     = cdna_geti_or(a, "K", cdna_dim(B, 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || group != 128 || (K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, my = 0, mas = 0;
    const long long lda  = cdna_rows_pitch(A, K, &M);
    const long long ldy  = cdna_rows_pitch(Y, N, &my);
    const long long ldas = cdna_rows_pitch(AS, K / 128, &mas);
    if (lda < 0 || ldy < 0 || ldas < 0 || M <= 0 || my != M || mas < M)
        return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    int rc = parse_bscale(BS, N, K, group, false, &ws);
    if (rc != RAD_OK) return rc;

    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 15) / 16)), block(kBlock);
    CDNA_KLAUNCH(gemm_fp8a8_mfma_kernel, grid, block, (hipStream_t)(uintptr_t)stream,
                 (const uint8_t*)cdna_p(A), (const float*)cdna_p(AS),
                 (const uint8_t*)cdna_p(B), ws, (uint16_t*)cdna_p(Y),
                 (int)M, (int)N, (int)K, lda, ldas, K, ldy);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_fp8a8_m16  (const RadArgs* a, RadStream s) { return launch_fp8a8(a, s); }
extern "C" int cdna_rad_gemm_nt_q_fp8a8_tiled(const RadArgs* a, RadStream s) { return launch_fp8a8(a, s); }

/* ============================================================================== layout hooks */

extern "C" int cdna_layout_gemm_nt_q_fp8_rowmajor(const RadParam* p, int n_p, int operand,
                                                  const RadEncoding* enc, const int* sel,
                                                  const RadTensor* planes, int n, RadLayout* out)
{
    (void)p; (void)n_p; (void)out;
    if (!enc || !sel || !planes || n != 1) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "affine") || enc->transform[0] || enc->n_planes != 2) return RAD_E_DTYPE;
    const int idx = sel[0];
    if (idx < 0 || idx >= enc->n_planes) return RAD_E_INVAL;
    const RadEncPlane& ep = enc->plane[idx];
    if (operand == Q_B) {
        if (std::strcmp(ep.role, "codes") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != 1 || ep.dtype != RAD_F8E4M3)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    if (operand == Q_BSCALE) {
        if (std::strcmp(ep.role, "scale") != 0 || ep.kind != RAD_PLANE_TILED ||
            (ep.block[0] != 128 && ep.block[0] != 1) || ep.block[1] != 128 ||
            (ep.dtype != RAD_BF16 && ep.dtype != RAD_F16 && ep.dtype != RAD_F32))
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_layout_gemm_nt_q_i8_rowmajor(const RadParam* p, int n_p, int operand,
                                                 const RadEncoding* enc, const int* sel,
                                                 const RadTensor* planes, int n, RadLayout* out)
{
    const char* dt = rad_param_gets(p, n_p, "dtype", nullptr);
    const long long grp = rad_param_getdim(p, n_p, "group", 128);
    if (!enc || !sel || !planes) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "affine")) return RAD_E_DTYPE;

    const bool rotated = dt && std::strcmp(dt, "i8a8h") == 0;
    if (rotated) {
        if (std::strcmp(enc->transform, "fwht128") != 0 && std::strcmp(enc->transform, "fwht") != 0)
            return RAD_E_DTYPE;
    } else {
        if (enc->transform[0]) return RAD_E_DTYPE;
    }

    /* IQ8R two-level scale: u8 "scale" [1, grp] + bf16/f16/f32 "scale.1" [1, 0] joined in Q_BSCALE. */
    if (operand == Q_BSCALE && n == 2 && enc->n_planes == 3) {
        if (!out) return RAD_E_UNSUPPORTED;
        if (sel[0] < 0 || sel[0] >= enc->n_planes || sel[1] < 0 || sel[1] >= enc->n_planes)
            return RAD_E_INVAL;
        const RadEncPlane& c  = enc->plane[0];
        const RadEncPlane& s1 = enc->plane[sel[0]];
        const RadEncPlane& s2 = enc->plane[sel[1]];
        if (std::strncmp(c.role, "codes", RAD_ENC_STR) != 0 || c.dtype != RAD_I8 ||
            c.block[0] != 1 || c.block[1] != 1)
            return RAD_E_DTYPE;
        if (std::strncmp(s1.role, "scale", RAD_ENC_STR) != 0 ||
            std::strncmp(s2.role, "scale.1", RAD_ENC_STR) != 0)
            return RAD_E_DTYPE;
        if (s1.kind != RAD_PLANE_TILED || s1.dtype != RAD_U8 || s1.block[0] != 1 || s1.block[1] != grp)
            return RAD_E_DTYPE;
        if (s2.kind != RAD_PLANE_TILED ||
            (s2.dtype != RAD_BF16 && s2.dtype != RAD_F16 && s2.dtype != RAD_F32) ||
            s2.block[0] != 1 || s2.block[1] != 0)
            return RAD_E_DTYPE;
        return rad_planes_layout(enc, sel, planes, n, out);
    }

    if (n != 1 || (enc->n_planes != 2 && enc->n_planes != 3)) return RAD_E_UNSUPPORTED;
    const int idx = sel[0];
    if (idx < 0 || idx >= enc->n_planes) return RAD_E_INVAL;
    const RadEncPlane& ep = enc->plane[idx];
    if (operand == Q_B) {
        if (std::strcmp(ep.role, "codes") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != 1 || ep.dtype != RAD_I8)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    if (operand == Q_BSCALE) {
        if (enc->n_planes != 2 || std::strcmp(ep.role, "scale") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != grp ||
            (ep.dtype != RAD_BF16 && ep.dtype != RAD_F16 && ep.dtype != RAD_F32))
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_relayout_gemm_nt_q_i8_rowmajor(const RadParam* p, int n_p, int operand,
                                                   const RadEncoding* enc, const int* sel,
                                                   const RadTensor* planes, int n_planes,
                                                   void* dst, int64_t dst_bytes)
{
    RadLayout lay{};
    const int st = cdna_layout_gemm_nt_q_i8_rowmajor(p, n_p, operand, enc, sel, planes, n_planes, &lay);
    if (st != RAD_OK) return st;
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}


/* ---- the w4 "szj" stored form of the (scale, zero) operand ------------------------------------
 *
 * For an f16 scale and an integer zero point (u2, u4 or u8) at group 128 a row: one u32 a (group,
 * row), group-major [ng][N], the scale's f16 bits low and the f16 of -(1024 + zero) high (0xE400 |
 * zero, exact). The w4 kernels read both from one dword, the decode GEMV a wave's four rows in one
 * 16-byte load; two scattered loads a row a step (a 2-byte scale, a byte or nibble of zero) cost
 * the GEMV more than its arithmetic (594 -> 792 GB/s, Gemma 4's ffn_down at M = 1). Lossless and
 * derived only from the planes: the inverse below recovers them bit for bit. It takes 4 bytes a
 * group where the planes took 2.5 (u4 zeros), ~2% of a w4 weight. Behind the same header and entry
 * form as rad.planes, under its own tag since the bytes are not the planes'. */
#define CDNA_W4_SZJ_TAG "cdna.w4.szj"

static bool w4_szj_eligible(const RadEncoding* enc, const int* sel, const RadTensor* planes)
{
    const RadEncPlane& sc = enc->plane[sel[0]];
    const RadEncPlane& zr = enc->plane[sel[1]];
    if (sc.dtype != RAD_F16 || sc.block[0] != 1 || sc.block[1] != 128) return false;
    if (zr.block[0] != 1 || zr.block[1] != 128) return false;
    if (zr.dtype != RAD_U4 && zr.dtype != RAD_U8 && zr.dtype != RAD_U2) return false;
    if (planes[0].rank != 2 || planes[1].rank != 2) return false;
    return planes[0].shape[0] == planes[1].shape[0] && planes[0].shape[1] == planes[1].shape[1] &&
           planes[0].dtype == RAD_F16 && planes[1].dtype == zr.dtype;
}

static int64_t w4_szj_data_off() { return rad_planes_round((int64_t)sizeof(RadPlanesHeader) + (int64_t)sizeof(RadPlanesEntry)); }

static int64_t w4_szj_bytes(const RadTensor* planes)
{
    const int64_t N = planes[0].shape[0], ng = planes[0].shape[1];
    return rad_planes_round(w4_szj_data_off() + N * ng * 4);
}

static int w4_szj_layout(const RadTensor* planes, RadLayout* out)
{
    if (!out) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof *out);
    out->tag = CDNA_W4_SZJ_TAG;
    out->dtype = planes[0].dtype;
    out->rank = 1;
    out->shape[0] = w4_szj_bytes(planes);
    out->align = RAD_PLANES_ALIGN;
    out->bytes = out->shape[0];
    return RAD_OK;
}

static uint32_t w4_zero_get(const RadTensor& zp, int64_t n, int64_t g)
{
    const int64_t ng = zp.shape[1];
    const uint8_t* row = (const uint8_t*)zp.data + n * rad_dtype_bytes(zp.dtype, ng);
    if (zp.dtype == RAD_U8) return row[g];
    if (zp.dtype == RAD_U4) return (row[g >> 1] >> ((g & 1) * 4)) & 0x0fu;
    return (row[g >> 2] >> ((g & 3) * 2)) & 0x03u;                       /* RAD_U2 */
}

/* zero_plane false: `w4a8`'s scale alone, its zero 8 (signed i4 read as u4, the kernels' XOR). */
static int w4_szj_relayout(const RadEncoding* enc, const RadTensor* planes, void* dst, int64_t dst_bytes,
                           bool zero_plane = true)
{
    const int64_t N = planes[0].shape[0], ng = planes[0].shape[1];
    const int64_t bytes = w4_szj_bytes(planes), off = w4_szj_data_off();
    if (!dst || dst_bytes < bytes || !planes[0].data || (zero_plane && !planes[1].data)) return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    std::memset(d, 0, (size_t)off);
    RadPlanesHeader h{};
    h.magic = RAD_PLANES_MAGIC;
    h.n_planes = 1;
    std::memcpy(h.transform, enc->transform, RAD_ENC_STR);
    h.bytes = bytes;
    RadPlanesEntry e{};
    std::strncpy(e.role, "szj", RAD_ENC_STR);
    e.dtype = RAD_U32;
    e.kind = RAD_PLANE_TILED;
    e.block[0] = 1; e.block[1] = 128;
    e.rows = ng; e.cols = N;
    e.row_bytes = N * 4;
    e.offset = off;
    std::memcpy(d, &h, sizeof h);
    std::memcpy(d + sizeof h, &e, sizeof e);
    const uint16_t* sc = (const uint16_t*)planes[0].data;
    uint32_t* t = (uint32_t*)(d + off);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t g = 0; g < ng; ++g)
            t[g * N + n] = (uint32_t)sc[n * ng + g] |
                           ((0xE400u | (zero_plane ? w4_zero_get(planes[1], n, g) : 8u)) << 16);
    if (bytes > off + N * ng * 4) std::memset(d + off + N * ng * 4, 0, (size_t)(bytes - off - N * ng * 4));
    return RAD_OK;
}

static int w4_szj_unrelayout(const RadTensor* planes, const void* src, int64_t src_bytes)
{
    const int64_t N = planes[0].shape[0], ng = planes[0].shape[1];
    if (!src || src_bytes < w4_szj_bytes(planes) || !planes[0].data || !planes[1].data) return RAD_E_SHAPE;
    const uint32_t* t = (const uint32_t*)((const uint8_t*)src + w4_szj_data_off());
    uint16_t* sc = (uint16_t*)planes[0].data;
    const RadTensor& zp = planes[1];
    const int64_t zrb = rad_dtype_bytes(zp.dtype, ng);
    std::memset(zp.data, 0, (size_t)(N * zrb));
    for (int64_t n = 0; n < N; ++n) {
        uint8_t* row = (uint8_t*)zp.data + n * zrb;
        for (int64_t g = 0; g < ng; ++g) {
            const uint32_t v = t[g * N + n];
            sc[n * ng + g] = (uint16_t)(v & 0xffffu);
            const uint32_t z = (v >> 16) - 0xE400u;
            if (zp.dtype == RAD_U8)      row[g] = (uint8_t)z;
            else if (zp.dtype == RAD_U4) row[g >> 1] |= (uint8_t)((z & 0x0fu) << ((g & 1) * 4));
            else                         row[g >> 2] |= (uint8_t)((z & 0x03u) << ((g & 3) * 2));
        }
    }
    return RAD_OK;
}

/* ---- w4a8: signed i4 codes as stored, the f16 scale to the szj form with zero 8 ---------------- */
static bool w4s_szj_eligible(const RadEncoding* enc, const int* sel, const RadTensor* planes)
{
    const RadEncPlane& sc = enc->plane[sel[0]];
    return sc.dtype == RAD_F16 && sc.block[0] == 1 && sc.block[1] == 128 && planes[0].rank == 2 &&
           planes[0].dtype == RAD_F16;
}

extern "C" int cdna_layout_gemm_nt_q_w4s(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n, RadLayout* out)
{
    (void)p; (void)n_p;
    if (!enc || !sel || !planes || !out || n != 1) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "affine") || enc->transform[0]) return RAD_E_DTYPE;
    if (sel[0] < 0 || sel[0] >= enc->n_planes) return RAD_E_INVAL;
    const RadEncPlane& ep = enc->plane[sel[0]];
    if (operand == Q_B) {
        if (std::strcmp(ep.role, "codes") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != 1 || ep.dtype != RAD_I4)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;                                   /* as stored */
    }
    if (operand == Q_BSCALE) {
        if (std::strcmp(ep.role, "scale") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != 128 ||
            !w4s_szj_eligible(enc, sel, planes))
            return RAD_E_DTYPE;                                     /* the szj form or nothing */
        return w4_szj_layout(planes, out);
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_relayout_gemm_nt_q_w4s(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n_planes, void* dst,
                                           int64_t dst_bytes)
{
    (void)p; (void)n_p;
    if (operand != Q_BSCALE || n_planes != 1 || !w4s_szj_eligible(enc, sel, planes))
        return CDNA_NO(RAD_E_UNSUPPORTED);
    return w4_szj_relayout(enc, planes, dst, dst_bytes, /*zero_plane=*/false);
}

extern "C" int cdna_unrelayout_gemm_nt_q_w4s(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* planes, int n_planes)
{
    (void)p; (void)n_p;
    if (operand != Q_BSCALE || n_planes != 1 || !w4s_szj_eligible(enc, sel, planes))
        return CDNA_NO(RAD_E_UNSUPPORTED);
    const int64_t N = planes[0].shape[0], ng = planes[0].shape[1];
    if (!src || src_bytes < w4_szj_bytes(planes) || !planes[0].data) return RAD_E_SHAPE;
    const uint32_t* t = (const uint32_t*)((const uint8_t*)src + w4_szj_data_off());
    uint16_t* sc = (uint16_t*)planes[0].data;
    for (int64_t n = 0; n < N; ++n)
        for (int64_t g = 0; g < ng; ++g) sc[n * ng + g] = (uint16_t)(t[g * N + n] & 0xffffu);
    return RAD_OK;
}

extern "C" int cdna_layout_gemm_nt_q_w4(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* planes, int n, RadLayout* out)
{
    if (!enc || !sel || !planes || !out) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "affine") || enc->transform[0]) return RAD_E_DTYPE;
    const char* dt = rad_param_gets(p, n_p, "dtype", nullptr);
    const uint32_t want_code = (dt && std::strcmp(dt, "w2a8") == 0) ? (uint32_t)RAD_U2 : (uint32_t)RAD_U4;

    if (operand == Q_B) {
        if (n != 1) return RAD_E_UNSUPPORTED;
        const int idx = sel[0];
        if (idx < 0 || idx >= enc->n_planes) return RAD_E_INVAL;
        const RadEncPlane& ep = enc->plane[idx];
        if (std::strcmp(ep.role, "codes") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != 1 || ep.dtype != want_code)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    if (operand == Q_BSCALE) {
        if (n != 2) return RAD_E_UNSUPPORTED;
        const char* want[2] = { "scale", "zero" };
        for (int i = 0; i < 2; ++i) {
            if (sel[i] < 0 || sel[i] >= enc->n_planes) return RAD_E_INVAL;
            if (std::strncmp(enc->plane[sel[i]].role, want[i], RAD_ENC_STR) != 0)
                return RAD_E_DTYPE;
        }
        const RadEncPlane& sc = enc->plane[sel[0]];
        const RadEncPlane& zr = enc->plane[sel[1]];
        if (sc.kind != RAD_PLANE_TILED || zr.kind != RAD_PLANE_TILED ||
            sc.block[0] != 1 || sc.block[1] != 128 || zr.block[0] != 1 || zr.block[1] != 128)
            return RAD_E_SHAPE;
        if (sc.dtype != RAD_F16 && sc.dtype != RAD_BF16 && sc.dtype != RAD_F32)
            return RAD_E_DTYPE;
        if (zr.dtype != RAD_U8 && zr.dtype != RAD_I8 && zr.dtype != RAD_U2 && zr.dtype != RAD_U4 &&
            zr.dtype != RAD_F16 && zr.dtype != RAD_BF16)
            return RAD_E_DTYPE;
        if (w4_szj_eligible(enc, sel, planes)) return w4_szj_layout(planes, out);
        return rad_planes_layout(enc, sel, planes, n, out);
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_relayout_gemm_nt_q_w4(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* planes, int n_planes, void* dst,
                                          int64_t dst_bytes)
{
    (void)p; (void)n_p;
    if (operand != Q_BSCALE) return CDNA_NO(RAD_E_UNSUPPORTED);
    if (n_planes == 2 && w4_szj_eligible(enc, sel, planes))
        return w4_szj_relayout(enc, planes, dst, dst_bytes);
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int cdna_unrelayout_gemm_nt_q_w4(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* planes, int n_planes)
{
    (void)p; (void)n_p;
    if (operand != Q_BSCALE) return CDNA_NO(RAD_E_UNSUPPORTED);
    if (n_planes == 2 && w4_szj_eligible(enc, sel, planes))
        return w4_szj_unrelayout(planes, src, src_bytes);
    return rad_planes_unrelayout(enc, sel, src, src_bytes, planes, n_planes);
}

/* ---- mxfp4a8 ---- */
extern "C" int cdna_layout_gemm_nt_q_mxfp4(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n, RadLayout* out)
{
    (void)p; (void)n_p; (void)planes; (void)out;
    if (!enc || !sel || n != 1) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "affine") || enc->transform[0]) return RAD_E_DTYPE;
    if (sel[0] < 0 || sel[0] >= enc->n_planes) return RAD_E_INVAL;
    const RadEncPlane& ep = enc->plane[sel[0]];
    if (operand == Q_B) {
        if (std::strcmp(ep.role, "codes") || ep.dtype != RAD_FP4E2M1 || ep.block[0] != 1 || ep.block[1] != 1)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    if (operand == Q_BSCALE || operand == Q_BREF) {
        if (std::strcmp(ep.role, "scale") || ep.dtype != RAD_E8M0 || ep.block[0] != 1 || ep.block[1] != 32)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_rad_gemm_nt_q_mxfp4a8(const RadArgs* a, RadStream stream)
{
    GemmOps g{};
    if (a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    g.a = cdna_opt(a, Q_A); g.ascale = cdna_opt(a, Q_ASCALE); g.b = cdna_opt(a, Q_B);
    g.bscale = cdna_opt(a, Q_BSCALE); g.y = cdna_opt(a, Q_Y);
    if (!g.a || !g.b || !g.bscale || !g.y) return CDNA_NO(RAD_E_INVAL);
    g.N = cdna_geti_or(a, "N", 0); g.K = cdna_geti_or(a, "K", 0); g.group = cdna_geti_or(a, "group", 32);
    if (g.N <= 0 || g.K <= 0) return CDNA_NO(RAD_E_SHAPE);
    g.lda = cdna_rows_pitch(g.a, g.K, &g.M);
    { long long my = 0; g.ldc = cdna_rows_pitch(g.y, g.N, &my);
      if (g.lda < 0 || g.ldc < 0) return CDNA_NO(RAD_E_STRIDE);
      if (g.M <= 0 || my < g.M) return CDNA_NO(RAD_E_SHAPE); }
    if (!cdna_contig(g.b) || !cdna_contig(g.bscale) || g.y->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (g.a->dtype != RAD_F8E4M3 || !g.ascale || g.ascale->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    if (g.b->dtype != RAD_FP4E2M1 || g.bscale->dtype != RAD_E8M0) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 32 || g.K % 128) return CDNA_NO(RAD_E_SHAPE);
    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, g.K / 128, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);
    if (g.lda % 4) return CDNA_NO(RAD_E_STRIDE);
    const dim3 grid((unsigned)((g.N + 15) / 16), (unsigned)((g.M + 15) / 16)), block(kBlock);
    CDNA_KLAUNCH(gemm_mxfp4a8_mfma_kernel, grid, block, (hipStream_t)(uintptr_t)stream,
                 (const uint8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                 (const uint8_t*)cdna_p(g.b), (const uint8_t*)cdna_p(g.bscale),
                 (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K,
                 g.lda, ldas, g.K / 2, g.K / 32, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
