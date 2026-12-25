/* cdna_dsa_index.hip -- the DSA lightning indexer's token scoring and selection on AMD CDNA1
 * (gfx908, Instinct MI100, Wave64): `dsa_token_score` and `dsa_token_select`, libref's
 * ref_ernie_dsa.cpp semantics (ERNIE-5.5's ops, which NemoChonk's sparse layers run at heads 4,
 * window 0, top 2048).
 *
 * dsa_token_score_fp8. Every (query row, head) is a row of an MFMA A operand and every key a column
 * of B: f16 MFMA 16x16x16 over the 128 E4M3 dims. gfx908 has no FP8, so the codes are widened as
 * they are loaded: an E4M3 byte's bits shifted into an f16 ((c & 0x7f) << 7 | sign << 15) are its
 * value times 2^-8 exactly, subnormals included, so each dot is exact products summed in f32, scaled
 * by 2^-16, which the final factor takes back (a power of two, exact). A lane holds 32 contiguous
 * code bytes of its key (the K dimension permuted, the same way in the queries), loaded straight
 * from the paged cache. The dots meet in LDS and each (row, key) score sums its heads in head order
 * from 0.0f, relu(dot) * (q_scale * gate), then * k_scale * norm -- the same arithmetic for a row
 * whatever the launch's height, so a prefill row is bit-identical to its own one-row launch.
 * Decode (fewer than 64 rows) puts one row in a workgroup's operand rows; prefill packs 64 / heads'
 * rows into four operand tiles. A workgroup's rows may lie in several sequences: each takes its own
 * pass over the key range with its own block table.
 *
 * dsa_token_select_i32. The key of a score is its f32 bits made order-preserving (0 for an absent
 * slot or a non-finite score, -0.0 as +0.0); the top-topk keys are found by an exact radix select
 * (thresholds T and the number `need` of keys equal to T to take), then written in token order:
 * keys above T, then the first `need` keys equal to T, then the window's slots, -1 padding --
 * libref's order. Two forms:
 *   - one workgroup a row, an 8-bit digit a pass over a per-thread-group-spread LDS histogram, the
 *     row's keys cached in LDS when they fit (prefill, short rows);
 *   - for a launch of at most 16 rows over a long score row (decode, verify), a split pipeline over
 *     the device: 12-, 12- and 8-bit digit passes, each a grid of chunks adding its LDS histogram
 *     into the row's global one, the last chunk to finish (an atomic ticket) choosing the digit
 *     (the last pass also each chunk's counts above and at T, from its low-8 histogram); then an
 *     ordered write from the chunks' prefix. Five launches; needs the scratch hook's bytes.
 * Every decision is on exact integers: both forms write the same slots.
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

inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE); }

__device__ __forceinline__ void wave_lds_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

/* ====================================================================== dsa_token_score */

struct ScoreMeta {
    const uint8_t* q;
    const float*   qs;
    const float*   gate;
    const uint8_t* cache;
    const int32_t* bt;
    const int32_t* pos;
    const int32_t* cu;
    float*         out;
    int32_t*       cu_part;
    long long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op, cps;
    int rows, cols, seqs, pages, bs, window, row0, h, hp, rb, kiter, ncu;
    float norm;
    int pad0;
};
static_assert(sizeof(ScoreMeta) == 9 * 8 + 14 * 8 + 14 * 4, "ScoreMeta must have no padding");

/* four E4M3 codes (a dword) to four f16 at 2^-8 times their value: two dwords */
__device__ __forceinline__ uint2 e4m3x4_f16s(uint32_t w)
{
    const uint32_t lo = (w & 0xffu) | ((w & 0xff00u) << 8);
    const uint32_t hi = ((w >> 16) & 0xffu) | ((w >> 8) & 0xff0000u);
    return make_uint2(((lo & 0x007f007fu) << 7) | ((lo & 0x00800080u) << 8),
                      ((hi & 0x007f007fu) << 7) | ((hi & 0x00800080u) << 8));
}

__device__ __forceinline__ v4half as_v4h(uint2 u) { return __builtin_bit_cast(v4half, u); }

__device__ __forceinline__ uint32_t ld_u32_bytes(const uint8_t* p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Grid: x the key blocks (kiter x 64 keys), y the row groups (rb rows). NA operand tiles of 16
 * (row, head) slots: slot i is row i / hp, head i % hp. Each wave takes 16 keys an iteration. */
template <int NA>
__global__ __launch_bounds__(256) void dsa_token_score_kernel(ScoreMeta m)
{
    constexpr int kSlots = NA * 16;
    __shared__ float sD[4][kSlots][17];
    __shared__ float sCoef[kSlots];
    __shared__ int   sSeq[16], sRem[16];
    __shared__ int   sPage[4][16];
    __shared__ float sScale[4][16];
    __shared__ int   sh_lo, sh_hi;

    const int tid = (int)threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int hr = lane & 15, g = lane >> 4;
    const int r0 = (int)blockIdx.y * m.rb;
    const int kb0 = (int)blockIdx.x * m.kiter * 64;
    const int kend = min(m.cols, kb0 + m.kiter * 64);

    if (m.cu_part && blockIdx.x == 0 && blockIdx.y == 0)
        for (int i = tid; i < m.ncu; i += 256)
            m.cu_part[(long long)i * m.cps] = m.cu[(long long)i * m.cur] - m.row0;
    if (kb0 >= m.cols) return;

    /* -2: no row (past the launch); -1: a row in no sequence or with nothing to score (-inf) */
    if (tid < m.rb) {
        const int r = r0 + tid;
        int sq = -2, rem = 0;
        if (r < m.rows) {
            sq = -1;
            const int sr = m.row0 + r;
            for (int i = 0; i < m.seqs; ++i)
                if (sr >= m.cu[(long long)i * m.cur] && sr < m.cu[(long long)(i + 1) * m.cur]) {
                    sq = i;
                    break;
                }
            const int p = sq >= 0 ? m.pos[(long long)sr * m.pos_s] : -1;
            rem = (sq >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
            if (rem == 0) sq = -1;
        }
        sSeq[tid] = sq;
        sRem[tid] = rem;
    }
    for (int i = tid; i < kSlots; i += 256) {
        const int rr = i / m.hp, hh = i % m.hp, r = r0 + rr;
        sCoef[i] = (rr < m.rb && r < m.rows && hh < m.h)
                       ? m.qs[(long long)r * m.qsr + (long long)hh * m.qsc] *
                             m.gate[(long long)r * m.gr + (long long)hh * m.gc]
                       : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int lo = INT_MAX, hi = -1;
        for (int t = 0; t < m.rb; ++t)
            if (sSeq[t] >= 0) { lo = min(lo, sSeq[t]); hi = max(hi, sSeq[t]); }
        sh_lo = lo;
        sh_hi = hi;
    }
    {
        const int w = kend - kb0;
        for (int i = tid; i < m.rb * w; i += 256) {
            const int t = i / w, col = kb0 + i % w;
            if (sSeq[t] == -1) m.out[(long long)(r0 + t) * m.op + col] = -INFINITY;
        }
    }
    __syncthreads();
    const int s_lo = sh_lo, s_hi = sh_hi;
    if (s_hi < 0) return;

    /* the operand rows: slot 16 a + hr, code bytes 32 g + 4 ks .. + 3 at step ks */
    v4half af[NA][8];
#pragma unroll
    for (int a = 0; a < NA; ++a) {
        const int i = 16 * a + hr, rr = i / m.hp, hh = i % m.hp, r = r0 + rr;
        const bool ok = rr < m.rb && r < m.rows && hh < m.h;
        const uint8_t* src = m.q + (long long)(ok ? r : 0) * m.qr + (long long)(ok ? hh : 0) * m.qh + 32 * g;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            af[a][ks] = as_v4h(e4m3x4_f16s(ok ? ld_u32_bytes(src + 4 * ks) : 0u));
    }

    for (int sq = s_lo; sq <= s_hi; ++sq) {
        int remmax = 0;
        for (int t = 0; t < m.rb; ++t)
            if (sSeq[t] == sq) remmax = max(remmax, sRem[t]);
        if (remmax == 0) continue;

        for (int it = 0; it < m.kiter; ++it) {
            const int t0 = kb0 + it * 64 + wave * 16;
            if (t0 >= kend) break;
            const bool any = t0 < remmax;
            if (any) {
                const int tok = t0 + hr;
                int pg = (tok < remmax && tok < kend)
                             ? m.bt[(long long)sq * m.btr + (long long)(tok / m.bs) * m.btc] : -1;
                if (pg >= m.pages) pg = -1;
                const uint8_t* kptr = m.cache + (long long)(pg >= 0 ? pg : 0) * m.kp +
                                      (long long)(tok % m.bs) * m.kt;
                uint32_t kw[8];
                if (pg >= 0) {
                    const uint32_t* k4 = (const uint32_t*)(kptr + 32 * g);
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) kw[ks] = k4[ks];
                } else {
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) kw[ks] = 0u;
                }
                if (g == 0) {
                    sPage[wave][hr] = pg;
                    sScale[wave][hr] = pg >= 0 ? *(const float*)(kptr + 128) : 0.0f;
                }
                v4float acc[NA];
#pragma unroll
                for (int a = 0; a < NA; ++a) acc[a] = v4float{ 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const v4half b = as_v4h(e4m3x4_f16s(kw[ks]));
#pragma unroll
                    for (int a = 0; a < NA; ++a) acc[a] = mfma_f16(af[a][ks], b, acc[a]);
                }
#pragma unroll
                for (int a = 0; a < NA; ++a)
#pragma unroll
                    for (int e = 0; e < 4; ++e) sD[wave][16 * a + 4 * g + e][hr] = acc[a][e];
                wave_lds_sync();
            }
            for (int idx = lane; idx < m.rb * 16; idx += 64) {
                const int rr = idx >> 4, kk = idx & 15, col = t0 + kk, r = r0 + rr;
                if (r >= m.rows || sSeq[rr] != sq || col >= kend) continue;
                float v = -INFINITY;
                if (any && col < sRem[rr] && sPage[wave][kk] >= 0) {
                    const float* dp = &sD[wave][rr * m.hp][kk];
                    const float* cp = &sCoef[rr * m.hp];
                    float sum = 0.0f;
                    for (int hh = 0; hh < m.h; ++hh) sum += fmaxf(dp[hh * 17], 0.0f) * cp[hh];
                    v = sum * sScale[wave][kk] * m.norm;
                }
                m.out[(long long)r * m.op + col] = v;
            }
            wave_lds_sync();
        }
    }
}

/* ====================================================================== dsa_token_select */

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot)
{
    if (slot < 0 || !__builtin_isfinite(v)) return 0u;
    const uint32_t bits = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

struct SelRow {
    const float* sc;          /* the row's scores or null */
    const int32_t* tb;        /* the sequence's block table row */
    long long bt_cs;
    int bs;
    __device__ int32_t slot_at(int tok) const
    {
        const int32_t pg = tb[(long long)(tok / bs) * bt_cs];
        return pg >= 0 ? (int32_t)(pg * bs + (tok % bs)) : -1;
    }
    __device__ uint32_t key_at(int tok) const { return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok)); }
};

struct SelMeta {
    const float*   scores;
    const int32_t* bt;
    const int32_t* pos;
    const int32_t* cu;
    int32_t*       slots;
    int32_t*       length;
    uint32_t*      ws;        /* split pipeline scratch */
    long long s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s;
    int nb, bs, topk, win, nseq, s_cols, cap, rows, nch, chunk;
};
static_assert(sizeof(SelMeta) == 7 * 8 + 7 * 8 + 10 * 4, "SelMeta must have no padding");

/* the row's sequence (the first containing m), its position; seq -1 when none */
__device__ __forceinline__ int sel_seq_of(const SelMeta& m, int row)
{
    int s = -1;
    for (int i = 0; i < m.nseq; ++i)
        if (row >= m.cu[(long long)i * m.cu_s] && row < m.cu[(long long)(i + 1) * m.cu_s]) {
            s = i;
            break;
        }
    return s;
}

constexpr int kSelT     = 512;
constexpr int kSelWaves = kSelT / 64;
constexpr int kSelCap   = 8192;      /* keys a row cached in LDS */
constexpr int kCopies   = 8;         /* histogram copies, by lane & 7, against same-bin contention */

/* suffix sums of 256 bins (hist summed over its copies) into suf[0..256]; threads < 256 */
__device__ __forceinline__ void sel_suffix256(const uint32_t* hist, uint32_t* suf, uint32_t* wtot)
{
    const int t = (int)threadIdx.x, lane = t & 63, wave = t >> 6;
    uint32_t x = 0;
    if (t < 256) {
#pragma unroll
        for (int c = 0; c < kCopies; ++c) x += hist[t * kCopies + c];
        /* inclusive suffix within the wave: lane L sums lanes >= L */
#pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const uint32_t y = (uint32_t)__shfl_down((int)x, d, 64);
            if (lane + d < 64) x += y;
        }
        if (lane == 0) wtot[wave] = x;
    }
    __syncthreads();
    if (t < 256) {
        uint32_t above = 0;
        for (int w = wave + 1; w < 4; ++w) above += wtot[w];
        suf[t] = x + above;
    }
    if (t == 0) suf[256] = 0;
    __syncthreads();
}

/* One workgroup a row. */
__global__ __launch_bounds__(kSelT) void dsa_token_select_kernel(SelMeta m)
{
    __shared__ uint32_t hist[256 * kCopies];
    __shared__ uint32_t suf[257];
    __shared__ uint32_t wtot[4];
    __shared__ uint32_t wh[2][kSelWaves], we[2][kSelWaves];
    __shared__ uint32_t sh_T, sh_need;
    __shared__ int sh_seq;
    __shared__ uint32_t sh_key[kSelCap];

    const int row = (int)blockIdx.x, t = (int)threadIdx.x, lane = t & 63, wave = t >> 6;
    if (t == 0) sh_seq = sel_seq_of(m, row);
    __syncthreads();
    const int seq = sh_seq;
    const int p = seq >= 0 ? m.pos[(long long)row * m.pos_s] : -1;
    int32_t* ou = m.slots + (long long)row * m.o_ld;
    const int topk = m.topk, win = m.win;
    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelT) ou[i] = -1;
        if (t == 0) m.length[(long long)row * m.len_s] = 0;
        return;
    }
    const int max_tok = m.nb * m.bs;
    const int win_lo = max(0, p - win + 1), win_hi = min(p + 1, max_tok);
    const int sc_lim = m.scores ? min(m.s_cols, max_tok) : max_tok;
    const int rem_end = min(win_lo, sc_lim);
    SelRow R{ m.scores ? m.scores + (long long)row * m.s_ld : nullptr,
              m.bt + (long long)seq * m.bt_rs, m.bt_cs, m.bs };

    const bool cached = rem_end <= m.cap;
    if (cached) {
        for (int b = t; b < rem_end; b += kSelT) sh_key[b] = R.key_at(b);
        __syncthreads();
    }
    auto key = [&](int b) -> uint32_t { return cached ? sh_key[b] : R.key_at(b); };

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        uint32_t fixed = 0, want = (uint32_t)topk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < 256 * kCopies; i += kSelT) hist[i] = 0;
            __syncthreads();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b = t; b < rem_end; b += kSelT) {
                const uint32_t k = key(b);
                if (k != 0u && (k & mask) == (fixed & mask))
                    atomicAdd(&hist[((k >> shift) & 255u) * kCopies + (lane & (kCopies - 1))], 1u);
            }
            __syncthreads();
            sel_suffix256(hist, suf, wtot);
            if (shift == 24 && suf[0] <= want) { fixed = 0; break; }   /* every live key */
            if (t < 256 && suf[t] >= want && suf[t + 1] < want) {
                sh_T = fixed | ((uint32_t)t << shift);
                sh_need = want - suf[t + 1];
            }
            __syncthreads();
            fixed = sh_T;
            want = sh_need;
        }
        T = fixed;
        need = want;
    }

    /* keys above T in token order, then the first `need` keys equal to T (T 0: every live key) */
    uint32_t out_n = 0, eq_n = 0;
    const uint32_t ebase = (uint32_t)topk - need;
    int it = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelT, ++it) {
        const int b = b0 + t, par = it & 1;
        const uint32_t k = b < rem_end ? key(b) : 0u;
        const bool hi = k != 0u && k > T;
        const bool eq = k != 0u && T != 0u && k == T;
        const uint64_t mh = __ballot(hi), me = __ballot(eq);
        const uint64_t below = (1ull << lane) - 1ull;
        if (lane == 0) { wh[par][wave] = (uint32_t)__popcll(mh); we[par][wave] = (uint32_t)__popcll(me); }
        __syncthreads();
        uint32_t bh = 0, th = 0, be = 0, te = 0;
#pragma unroll
        for (int w = 0; w < kSelWaves; ++w) {
            const uint32_t x = wh[par][w], y = we[par][w];
            if (w < wave) { bh += x; be += y; }
            th += x;
            te += y;
        }
        if (hi) ou[out_n + bh + (uint32_t)__popcll(mh & below)] = R.slot_at(b);
        if (eq) {
            const uint32_t rk = eq_n + be + (uint32_t)__popcll(me & below);
            if (rk < need) ou[ebase + rk] = R.slot_at(b);
        }
        out_n += th;
        eq_n += te;
    }
    if (T != 0u) out_n = (uint32_t)topk;

    for (int b0 = win_lo; b0 < win_hi; b0 += kSelT, ++it) {
        const int b = b0 + t, par = it & 1;
        const int32_t sl = b < win_hi ? R.slot_at(b) : -1;
        const bool ok = sl >= 0;
        const uint64_t mv = __ballot(ok);
        if (lane == 0) wh[par][wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t bv = 0, tv = 0;
#pragma unroll
        for (int w = 0; w < kSelWaves; ++w) {
            const uint32_t x = wh[par][w];
            if (w < wave) bv += x;
            tv += x;
        }
        if (ok) ou[out_n + bv + (uint32_t)__popcll(mv & ((1ull << lane) - 1ull))] = sl;
        out_n += tv;
    }
    for (int i = t + (int)out_n; i < topk + win; i += kSelT) ou[i] = -1;
    if (t == 0) m.length[(long long)row * m.len_s] = (int32_t)out_n;
}

/* ---------------------------------------------------------------- the split pipeline */

constexpr int kSpT      = 256;
constexpr int kSpRows   = 16;          /* rows a split launch serves */
constexpr int kSpMaxCh  = 128;         /* chunks a row */
constexpr int kSpMin    = 8192;        /* scored keys a row from which the split pays */
enum : int {                            /* per-row scratch, u32 words */
    kSt = 0, kH1 = 16, kH2 = kH1 + 4096, kH3 = kH2 + 4096, kZero = kH3 + 256,  /* zeroed */
    kLive = kZero, kHi = kLive + kSpMaxCh, kLh = kHi + kSpMaxCh,                /* written */
    kCg = kLh + kSpMaxCh * 256, kCe = kCg + kSpMaxCh, kRowWords = kCe + kSpMaxCh
};
/* state words */
enum : int { sTick = 0, sFixed = 3, sWant = 4, sT = 5, sNeed = 6, sDone = 7, sLive = 8,
             sValid = 9, sSeq = 10, sWinLo = 11, sWinHi = 12, sRem = 13 };

/* zero the row's state and histograms, resolve its sequence and ranges */
__global__ __launch_bounds__(kSpT) void dsa_sel_init_kernel(SelMeta m)
{
    const int row = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* ws = m.ws + (long long)row * kRowWords;
    for (int i = t; i < kZero; i += kSpT) ws[i] = 0u;
    __syncthreads();
    if (t == 0) {
        const int seq = sel_seq_of(m, row);
        const int p = seq >= 0 ? m.pos[(long long)row * m.pos_s] : -1;
        const int max_tok = m.nb * m.bs;
        ws[sValid] = (seq >= 0 && p >= 0) ? 1u : 0u;
        ws[sSeq] = (uint32_t)seq;
        if (seq >= 0 && p >= 0) {
            const int win_lo = max(0, p - m.win + 1), win_hi = min(p + 1, max_tok);
            ws[sWinLo] = (uint32_t)win_lo;
            ws[sWinHi] = (uint32_t)win_hi;
            ws[sRem] = (uint32_t)max(0, min(win_lo, min(m.s_cols, max_tok)));
        }
        ws[sWant] = (uint32_t)m.topk;
    }
}

/* suffix sums of NB bins of a global histogram into suf[0..NB] (kSpT threads, NB / kSpT bins a
 * thread). The caller has fenced: plain loads (an atomic load a bin would be a round trip each). */
template <int NB>
__device__ __forceinline__ void sp_suffix(const uint32_t* gh, uint32_t* suf, uint32_t* part)
{
    constexpr int per = NB / kSpT;
    const int t = (int)threadIdx.x, lane = t & 63, wave = t >> 6;
    uint32_t loc[per];
#pragma unroll
    for (int i = 0; i < per; ++i) loc[i] = gh[t * per + i];
    uint32_t s = 0;
#pragma unroll
    for (int i = 0; i < per; ++i) s += loc[i];
    /* inclusive suffix of the threads' sums: within the wave, then the waves above */
    uint32_t x = s;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const uint32_t y = (uint32_t)__shfl_down((int)x, d, 64);
        if (lane + d < 64) x += y;
    }
    if (lane == 0) part[wave] = x;
    __syncthreads();
    uint32_t above = x - s;
    for (int w = wave + 1; w < kSpT / 64; ++w) above += part[w];
#pragma unroll
    for (int i = per - 1; i >= 0; --i) { above += loc[i]; suf[t * per + i] = above; }
    if (t == 0) suf[NB] = 0;
    __syncthreads();
}

/* A digit pass: PASS 0 the top 12 bits, 1 the next 12 among keys matching the first, 2 the low 8
 * among keys matching both. Each chunk adds its LDS histogram into the row's; the last chunk to
 * finish chooses the digit. Pass 0 also keeps each chunk's live count (the take-all case); pass 2
 * each chunk's low-8 histogram and its count of keys above the 24-bit prefix, from which its last
 * chunk derives every chunk's counts of keys above T and equal to T. */
template <int PASS>
__global__ __launch_bounds__(kSpT) void dsa_sel_hist_kernel(SelMeta m)
{
    constexpr int NB = PASS == 2 ? 256 : 4096;
    constexpr int SH = PASS == 0 ? 20 : (PASS == 1 ? 8 : 0);
    __shared__ uint32_t lh[4097];
    __shared__ uint32_t part[kSpT];
    __shared__ uint32_t wc[kSpT / 64];
    __shared__ int sh_last;

    const int row = (int)blockIdx.y, c = (int)blockIdx.x, t = (int)threadIdx.x;
    const int lane = t & 63, wave = t >> 6;
    uint32_t* ws = m.ws + (long long)row * kRowWords;
    if (ws[sValid] == 0u || ws[sDone] != 0u) return;
    const uint32_t fixed = ws[sFixed];
    const int rem = (int)ws[sRem];
    const uint32_t mask = PASS == 0 ? 0u : (PASS == 1 ? 0xFFF00000u : 0xFFFFFF00u);

    for (int i = t; i < NB; i += kSpT) lh[i] = 0u;
    __syncthreads();
    SelRow R{ m.scores + (long long)row * m.s_ld, m.bt + (long long)(int)ws[sSeq] * m.bt_rs,
              m.bt_cs, m.bs };
    const int b1 = min(rem, (c + 1) * m.chunk);
    uint32_t extra = 0;            /* pass 0: live keys; pass 2: keys above the 24-bit prefix */
    for (int b = c * m.chunk + t; b < b1; b += kSpT) {
        const uint32_t k = R.key_at(b);
        if (k == 0u) continue;
        if (PASS == 0) ++extra;
        if (PASS == 2 && (k >> 8) > (fixed >> 8)) ++extra;
        if ((k & mask) == fixed) atomicAdd(&lh[(k >> SH) & (NB - 1)], 1u);
    }
    if (PASS != 1) {
        for (int d = 32; d >= 1; d >>= 1) extra += (uint32_t)__shfl_xor((int)extra, d, 64);
        if (lane == 0) wc[wave] = extra;
    }
    __syncthreads();
    uint32_t* gh = ws + (PASS == 0 ? kH1 : (PASS == 1 ? kH2 : kH3));
    for (int i = t; i < NB; i += kSpT)
        if (lh[i]) atomicAdd(gh + i, lh[i]);
    if (PASS == 2)
        for (int i = t; i < 256; i += kSpT) ws[kLh + c * 256 + i] = lh[i];
    if (PASS != 1 && t == 0) {
        uint32_t s = 0;
        for (int w = 0; w < kSpT / 64; ++w) s += wc[w];
        ws[(PASS == 0 ? kLive : kHi) + c] = s;
    }
    __threadfence();
    __syncthreads();
    if (t == 0) sh_last = atomicAdd(ws + sTick + PASS, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    /* the last chunk: choose the digit */
    const uint32_t want = ws[sWant];
    uint32_t* suf = lh;
    sp_suffix<NB>(gh, suf, part);
    if (PASS == 0 && suf[0] <= want) {                 /* every live key: take them all */
        for (int u = t; u < (int)gridDim.x; u += kSpT) { ws[kCg + u] = ws[kLive + u]; ws[kCe + u] = 0u; }
        if (t == 0) { ws[sT] = 0u; ws[sNeed] = 0u; ws[sLive] = suf[0]; ws[sDone] = 1u; }
        return;
    }
    __shared__ uint32_t sh_dig, sh_w;
    for (int b = t; b < NB; b += kSpT) {
        if (suf[b] >= want && suf[b + 1] < want) {
            sh_dig = (uint32_t)b;
            sh_w = want - suf[b + 1];
        }
    }
    __syncthreads();
    const uint32_t f = fixed | (sh_dig << SH);
    if (PASS < 2) {
        if (t == 0) { ws[sFixed] = f; ws[sWant] = sh_w; }
        return;
    }
    /* T and the chunks' counts above it and at it */
    const uint32_t d8 = sh_dig;
    for (int u = wave; u < (int)gridDim.x; u += kSpT / 64) {     /* a wave a chunk */
        const uint4 l4 = *(const uint4*)(ws + kLh + u * 256 + 4 * lane);
        const uint32_t lv[4] = { l4.x, l4.y, l4.z, l4.w };
        uint32_t above = 0, at = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b = 4u * lane + i;
            above += b > d8 ? lv[i] : 0u;
            at += b == d8 ? lv[i] : 0u;
        }
        for (int d = 32; d >= 1; d >>= 1) {
            above += (uint32_t)__shfl_xor((int)above, d, 64);
            at += (uint32_t)__shfl_xor((int)at, d, 64);
        }
        if (lane == 0) { ws[kCg + u] = above + ws[kHi + u]; ws[kCe + u] = at; }
    }
    if (t == 0) { ws[sT] = f; ws[sNeed] = sh_w; ws[sDone] = 1u; }
}

/* per chunk: its keys into their places in token order; chunk 0 also the window, the padding and
 * the length */
__global__ __launch_bounds__(kSpT) void dsa_sel_write_kernel(SelMeta m)
{
    __shared__ uint32_t wh[2][kSpT / 64], we[2][kSpT / 64];
    __shared__ uint32_t sb[2];
    const int row = (int)blockIdx.y, c = (int)blockIdx.x, t = (int)threadIdx.x;
    const int lane = t & 63, wave = t >> 6;
    uint32_t* ws = m.ws + (long long)row * kRowWords;
    int32_t* ou = m.slots + (long long)row * m.o_ld;
    const int topk = m.topk, win = m.win;
    if (ws[sValid] == 0u) {
        if (c == 0) {
            for (int i = t; i < topk + win; i += kSpT) ou[i] = -1;
            if (t == 0) m.length[(long long)row * m.len_s] = 0;
        }
        return;
    }
    const uint32_t T = ws[sT], need = ws[sNeed];
    const int rem = (int)ws[sRem];
    SelRow R{ m.scores + (long long)row * m.s_ld, m.bt + (long long)(int)ws[sSeq] * m.bt_rs,
              m.bt_cs, m.bs };
    if (t < 64) {
        uint32_t a = 0, e = 0;
        for (int u = t; u < c; u += 64) { a += ws[kCg + u]; e += ws[kCe + u]; }
        for (int d = 32; d >= 1; d >>= 1) {
            a += (uint32_t)__shfl_xor((int)a, d, 64);
            e += (uint32_t)__shfl_xor((int)e, d, 64);
        }
        if (t == 0) { sb[0] = a; sb[1] = e; }
    }
    __syncthreads();
    uint32_t out_n = sb[0], eq_n = sb[1];
    const uint32_t ebase = (uint32_t)topk - need;
    const int b1 = min(rem, (c + 1) * m.chunk);
    int it = 0;
    for (int b0 = c * m.chunk; b0 < b1; b0 += kSpT, ++it) {
        const int b = b0 + t, par = it & 1;
        const uint32_t k = b < b1 ? R.key_at(b) : 0u;
        const bool hi = k != 0u && k > T;
        const bool eq = k != 0u && T != 0u && k == T;
        const uint64_t mh = __ballot(hi), me = __ballot(eq);
        const uint64_t below = (1ull << lane) - 1ull;
        if (lane == 0) { wh[par][wave] = (uint32_t)__popcll(mh); we[par][wave] = (uint32_t)__popcll(me); }
        __syncthreads();
        uint32_t bh = 0, th = 0, be = 0, te = 0;
#pragma unroll
        for (int w = 0; w < kSpT / 64; ++w) {
            const uint32_t x = wh[par][w], y = we[par][w];
            if (w < wave) { bh += x; be += y; }
            th += x;
            te += y;
        }
        if (hi) ou[out_n + bh + (uint32_t)__popcll(mh & below)] = R.slot_at(b);
        if (eq) {
            const uint32_t rk = eq_n + be + (uint32_t)__popcll(me & below);
            if (rk < need) ou[ebase + rk] = R.slot_at(b);
        }
        out_n += th;
        eq_n += te;
    }
    if (c != 0) return;

    uint32_t n = T != 0u ? (uint32_t)topk : ws[sLive];
    const int win_lo = (int)ws[sWinLo], win_hi = (int)ws[sWinHi];
    for (int b0 = win_lo; b0 < win_hi; b0 += kSpT, ++it) {
        const int b = b0 + t, par = it & 1;
        const int32_t sl = b < win_hi ? R.slot_at(b) : -1;
        const bool ok = sl >= 0;
        const uint64_t mv = __ballot(ok);
        if (lane == 0) wh[par][wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t bv = 0, tv = 0;
#pragma unroll
        for (int w = 0; w < kSpT / 64; ++w) {
            const uint32_t x = wh[par][w];
            if (w < wave) bv += x;
            tv += x;
        }
        if (ok) ou[n + bv + (uint32_t)__popcll(mv & ((1ull << lane) - 1ull))] = sl;
        n += tv;
    }
    for (int i = t + (int)n; i < topk + win; i += kSpT) ou[i] = -1;
    if (t == 0) m.length[(long long)row * m.len_s] = (int32_t)n;
}

}  // namespace

/* ---------------------------------------------------------------------------- entry points */

extern "C" int cdna_rad_dsa_token_score(const RadArgs* a, RadStream stream)
{
    if (!a || !a->t || a->n_t < 8) return CDNA_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1], gate = a->t[2], out = a->t[7];
    const RadTensor &cache = a->t[3], &bt = a->t[4], &pos = a->t[5], &cu = a->t[6];
    const RadTensor* cu_part = cdna_opt(a, 8);
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return CDNA_NO(RAD_E_INVAL);
    /* 2.11's flat out: [rows * (bt columns * block_size)], rows from `gate`, packed (libref's form);
     * seen as the [rows, cols] view the kernel writes. */
    if (out.rank == 1 && gate.rank >= 1 && bt.rank == 2) {
        const long long cols = bt.shape[1] * cdna_geti_or(a, "block_size", 0);
        if (cols < 1 || out.stride[0] != 1 || out.shape[0] < gate.shape[0] * cols)
            return CDNA_NO(RAD_E_SHAPE);
        out.rank = 2;
        out.shape[0] = gate.shape[0]; out.shape[1] = cols;
        out.stride[0] = cols; out.stride[1] = 1;
    }

    const long long n      = cdna_geti_or(a, "n", 0);
    const long long h      = cdna_geti_or(a, "heads", 0);
    const long long win    = cdna_geti_or(a, "window", -1);
    const long long bs     = cdna_geti_or(a, "block_size", 0);
    const long long seqs_p = cdna_geti_or(a, "seqs", 0);
    const long long part   = cdna_geti_or(a, "row_part", -1);
    const long long M_t    = out.rank >= 2 ? out.shape[0] : 0;
    const long long M_b    = cdna_geti_or(a, "M", M_t);
    const long long M_p    = std::min(M_t, M_b);

    /* flat [rows * heads, n] queries with [rows * heads, 1] scales */
    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (M_t < 1 || M_b < 1 || M_p < 1 || M_p > 65535 || n != 128 || h < 1 || h > 64 || win < 0 ||
        bs < 1 || seqs_p < 1)
        return CDNA_NO(RAD_E_SHAPE);
    if (q.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 || gate.dtype != RAD_F32 ||
        cache.dtype != RAD_U8 || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || out.dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (cu_part && part < 0) return CDNA_NO(RAD_E_INVAL);
    if (cu_part && cu_part->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);

    const long long rows = M_p;
    if (part > 0 && part > INT_MAX / rows) return CDNA_NO(RAD_E_SHAPE);
    const long long row0 = part > 0 ? part * rows : 0;
    if (out.rank != 2 || out.shape[0] < rows || out.shape[1] < 1 || out.shape[1] > INT_MAX - 4096 ||
        out.stride[1] != 1 || out.stride[0] < out.shape[1])
        return CDNA_NO(RAD_E_SHAPE);
    if (q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return CDNA_NO(RAD_E_SHAPE);
    if (qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return CDNA_NO(RAD_E_SHAPE);
    if (gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return CDNA_NO(RAD_E_SHAPE);
    if (pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1) return CDNA_NO(RAD_E_SHAPE);
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[0] > INT_MAX || cache.shape[1] != 1 ||
        cache.shape[2] != bs || cache.shape[3] < 132 || (cache.shape[3] % 4) != 0 ||
        cache.stride[3] != 1 || cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        ((uintptr_t)cache.data & 3) != 0)
        return CDNA_NO(RAD_E_SHAPE);
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.shape[1] < 1 ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1])
        return CDNA_NO(RAD_E_SHAPE);
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1) return CDNA_NO(RAD_E_SHAPE);
    if (out.shape[1] > bt.shape[1] * bs) return CDNA_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return CDNA_NO(RAD_E_SHAPE);

    if (part > 0) {
        q.data    = (uint8_t*)q.data + row0 * q.stride[0];
        qs.data   = (float*)qs.data + row0 * qs.stride[0];
        gate.data = (float*)gate.data + row0 * gate.stride[0];
    }

    ScoreMeta m{};
    m.q = (const uint8_t*)q.data; m.qs = (const float*)qs.data; m.gate = (const float*)gate.data;
    m.cache = (const uint8_t*)cache.data; m.bt = (const int32_t*)bt.data;
    m.pos = (const int32_t*)pos.data; m.cu = (const int32_t*)cu.data; m.out = (float*)out.data;
    m.cu_part = cu_part ? (int32_t*)cu_part->data : nullptr;
    m.qr = q.stride[0]; m.qh = q.stride[1]; m.qsr = qs.stride[0]; m.qsc = qs.stride[1];
    m.gr = gate.stride[0]; m.gc = gate.stride[1]; m.kp = cache.stride[0]; m.kt = cache.stride[2];
    m.btr = bt.stride[0]; m.btc = bt.stride[1]; m.cur = cu.stride[0]; m.pos_s = pos.stride[0];
    m.op = out.stride[0]; m.cps = cu_part ? cu_part->stride[0] : 0;
    m.rows = (int)rows; m.cols = (int)out.shape[1]; m.seqs = (int)bt.shape[0];
    m.pages = (int)cache.shape[0]; m.bs = (int)bs; m.window = (int)win; m.row0 = (int)row0;
    m.h = (int)h; m.ncu = (int)cu.shape[0];
    /* 2^16 takes back the two 2^-8 of the f16 widening */
    m.norm = 65536.0f * (1.0f / std::sqrt((float)(h * n)));
    int hp = 1;
    while (hp < h) hp <<= 1;
    m.hp = hp;
    int na;
    if (rows < 64) {
        m.rb = 1;
        na = std::max(1, hp / 16);
        m.kiter = 1;
    } else {
        na = 4;
        m.rb = 64 / hp;
        m.kiter = 8;
    }
    const dim3 grid((unsigned)((m.cols + 64 * m.kiter - 1) / (64 * m.kiter)),
                    (unsigned)((rows + m.rb - 1) / m.rb));
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    if (na == 1) CDNA_KLAUNCH(dsa_token_score_kernel<1>, grid, dim3(256), s, m);
    else if (na == 2) CDNA_KLAUNCH(dsa_token_score_kernel<2>, grid, dim3(256), s, m);
    else CDNA_KLAUNCH(dsa_token_score_kernel<4>, grid, dim3(256), s, m);
    return st_of(hipGetLastError());
}

extern "C" int64_t cdna_rad_dsa_token_select_scratch(const RadArgs* a)
{
    const long long M = cdna_geti_or(a, "M", 0);
    if (M < 1) return 0;
    return (int64_t)std::min<long long>(M, kSpRows) * kRowWords * 4;
}

extern "C" int cdna_rad_dsa_token_select(const RadArgs* a, RadStream stream)
{
    if (!a || !a->t || a->n_t < 6) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* scores = cdna_opt(a, 0);
    const RadTensor* bt     = cdna_opt(a, 1);
    const RadTensor* pos    = cdna_opt(a, 2);
    const RadTensor* cu     = cdna_opt(a, 3);
    const RadTensor* slots  = cdna_opt(a, 4);
    const RadTensor* length = cdna_opt(a, 5);
    if (!bt || !pos || !cu || !slots || !length) return CDNA_NO(RAD_E_INVAL);
    if ((scores && scores->dtype != RAD_F32) || bt->dtype != RAD_I32 || pos->dtype != RAD_I32 ||
        cu->dtype != RAD_I32 || slots->dtype != RAD_I32 || length->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);

    const long long M_t    = pos->rank >= 1 ? pos->shape[0] : 0;
    const long long M_p    = cdna_geti_or(a, "M", M_t);
    const long long M      = std::min(M_t, M_p);
    const long long topk   = cdna_geti_or(a, "topk", 0);
    const long long win    = cdna_geti_or(a, "window", -1);
    const long long bs     = cdna_geti_or(a, "block_size", 0);
    const long long seqs_p = cdna_geti_or(a, "seqs", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || topk < 1 || topk > INT_MAX / 4 || win < 0 ||
        win > INT_MAX / 4 || bs < 1 || seqs_p < 1)
        return CDNA_NO(RAD_E_SHAPE);
    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[0] > INT_MAX || bt->shape[1] < 1 ||
        bt->stride[1] < 1 || bt->stride[0] < bt->shape[1] * bt->stride[1])
        return CDNA_NO(RAD_E_SHAPE);
    if (bt->shape[1] * bs > INT_MAX / 2) return CDNA_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1)
        return CDNA_NO(RAD_E_SHAPE);
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return CDNA_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk + win ||
        slots->stride[1] != 1 || slots->stride[0] < topk + win)
        return CDNA_NO(RAD_E_SHAPE);
    if (length->rank != 1 || length->shape[0] < M || length->stride[0] < 1)
        return CDNA_NO(RAD_E_SHAPE);
    /* 2.11's flat scores: [M * (bt columns * block_size)], packed; seen as the [M, cols] view. */
    RadTensor sflat{};
    if (scores && scores->rank == 1) {
        const long long cols = bt->shape[1] * bs;
        if (cols < 1 || scores->stride[0] != 1 || scores->shape[0] < M * cols)
            return CDNA_NO(RAD_E_SHAPE);
        sflat = *scores;
        sflat.rank = 2;
        sflat.shape[0] = M; sflat.shape[1] = cols;
        sflat.stride[0] = cols; sflat.stride[1] = 1;
        scores = &sflat;
    }
    if (scores && (scores->rank != 2 || scores->shape[0] < M || scores->shape[1] < 1 ||
                   scores->shape[1] > INT_MAX || scores->stride[1] != 1 ||
                   scores->stride[0] < scores->shape[1]))
        return CDNA_NO(RAD_E_SHAPE);

    SelMeta m{};
    m.scores = scores ? (const float*)scores->data : nullptr;
    m.bt = (const int32_t*)bt->data; m.pos = (const int32_t*)pos->data;
    m.cu = (const int32_t*)cu->data; m.slots = (int32_t*)slots->data;
    m.length = (int32_t*)length->data; m.ws = nullptr;
    m.s_ld = scores ? scores->stride[0] : 0; m.bt_rs = bt->stride[0]; m.bt_cs = bt->stride[1];
    m.o_ld = slots->stride[0]; m.pos_s = pos->stride[0]; m.cu_s = cu->stride[0];
    m.len_s = length->stride[0];
    m.nb = (int)bt->shape[1]; m.bs = (int)bs; m.topk = (int)topk; m.win = (int)win;
    m.nseq = (int)bt->shape[0]; m.s_cols = scores ? (int)scores->shape[1] : 0;
    m.cap = kSelCap; m.rows = (int)M;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    const long long max_tok = bt->shape[1] * bs;
    const long long sc_lim = scores ? std::min<long long>(scores->shape[1], max_tok) : max_tok;
    const char* force = getenv("CDNA_DSA_SELECT_SPLIT");    /* 1 always, 0 never (tests) */
    bool split = scores && M <= kSpRows && sc_lim >= kSpMin;
    if (force && scores && M <= kSpRows) split = force[0] == '1';
    if (split && a->scratch && a->scratch_bytes >= (int64_t)M * kRowWords * 4) {
        int nch = (int)std::min<long long>(kSpMaxCh, (sc_lim + 2047) / 2048);
        if (nch < 1) nch = 1;
        long long ch = (sc_lim + nch - 1) / nch;
        ch = (ch + kSpT - 1) / kSpT * kSpT;
        nch = (int)((sc_lim + ch - 1) / ch);
        if (nch < 1) nch = 1;
        m.nch = nch;
        m.chunk = (int)ch;
        m.ws = (uint32_t*)a->scratch;
        const dim3 g2((unsigned)nch, (unsigned)M);
        CDNA_KLAUNCH(dsa_sel_init_kernel, dim3((unsigned)M), dim3(kSpT), s, m);
        CDNA_KLAUNCH(dsa_sel_hist_kernel<0>, g2, dim3(kSpT), s, m);
        CDNA_KLAUNCH(dsa_sel_hist_kernel<1>, g2, dim3(kSpT), s, m);
        CDNA_KLAUNCH(dsa_sel_hist_kernel<2>, g2, dim3(kSpT), s, m);
        CDNA_KLAUNCH(dsa_sel_write_kernel, g2, dim3(kSpT), s, m);
        return st_of(hipGetLastError());
    }
    CDNA_KLAUNCH(dsa_token_select_kernel, dim3((unsigned)M), dim3(kSelT), s, m);
    return st_of(hipGetLastError());
}
