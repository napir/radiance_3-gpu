/* cdna_attn_paged.hip -- paged attention (`attn_paged`, `attn_paged_qrow`, `attn_paged_ahead`,
 * `attn_paged_qrow_ahead`) for AMD CDNA1 (gfx908, Instinct MI100, Wave64).
 *
 * Serves:
 *   - head_dim = 128, 256, 512
 *   - gqa      = 1, 2, 4, 8, 16, and 6, 12 at head_dim 128 and 256 (Qwen 3.x)
 *   - block_size = 16, or 4 (Qwen4's QSA block: pages read in tiles of 16 keys)
 *   - causal   = 0 or 1, window = 0 or > 0 (including ahead mode)
 *   - q_dtype  = bf16, kv_dtype = bf16, fp8_e4m3
 *   - varlen via cu_seqlens, pitched Q (for attn_paged_qrow), and split-KV decode with a
 *     64-lane merge kernel.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

enum : int {
    kBlockSize  = 16,
    kSubWaves   = 8,             /* 8 thirty-two-lane subwaves = 256 threads (4 Wave64s) per block */
    kNThreads   = kSubWaves * 32,
    kMaxSplits  = 64
};

__device__ __forceinline__ float subwave_sum32(float v)
{
    return cdna_xor_sum<32>(v);
}

/* Physical pages of PB keys (16, or the 4-key QSA block of Qwen4), read in logical tiles of
 * kBlockSize keys: tile `bi` covers keys [16 bi, 16 bi + 16). `tile_keys` cuts a tile's key count
 * at its first absent page (a negative id), `key_off` is key `t` of tile `bi`'s element offset. At
 * PB = 16 a tile is a page and both reduce to the page walk the kernels had. */
template <int PB>
__device__ __forceinline__ int tile_keys(const int32_t* bt_row, int bi, int n_keys)
{
    if constexpr (PB == kBlockSize) {
        return bt_row[bi] < 0 ? 0 : n_keys;
    } else {
#pragma unroll
        for (int j = 0; j < kBlockSize / PB; ++j)
            if (j * PB < n_keys && bt_row[bi * (kBlockSize / PB) + j] < 0) return j * PB;
        return n_keys;
    }
}

template <int PB>
__device__ __forceinline__ long long key_off(const int32_t* bt_row, int bi, int t,
                                             long long nb0, long long nb2)
{
    if constexpr (PB == kBlockSize) {
        return (long long)bt_row[bi] * nb0 + (long long)t * nb2;
    } else {
        const int k = bi * kBlockSize + t;
        return (long long)bt_row[k / PB] * nb0 + (long long)(k % PB) * nb2;
    }
}

/* attn_paged_rel's extra operands (libref ref_attn_paged_rel): key j of query row i (position pos)
 * gets the unscaled bias r[i, h] . rel_proj[:, pos - j] for 0 <= pos - j < extent, and a sink logit
 * per (row, head) joins the softmax's maximum and denominator with no value. All bf16. */
constexpr int kRelMaxD = 32;
struct RelArgs {
    const void* r = nullptr;          /* [rows, q_heads, d_rel] at r_rs / r_hs */
    const void* rp = nullptr;         /* [d_rel, extent] at rp_c / rp_d */
    const void* sink = nullptr;       /* [rows, q_heads] at s_rs / s_hs */
    long long r_rs = 0, r_hs = 0, rp_c = 0, rp_d = 0, s_rs = 0, s_hs = 0;
    int d_rel = 0, extent = 0;
    int r_f32 = 0, rp_f32 = 0, s_f32 = 0;   /* each bf16 or f32 */
};

__device__ __forceinline__ float rel_ld(const void* p, int f32, long long i)
{
    return f32 ? ((const float*)p)[i] : bf16_to_f32(((const uint16_t*)p)[i]);
}

/* The sink's share: out = o / l * 1 / (1 + exp(sink - lse)); no visible key stays a zero row. */
__device__ __forceinline__ float rel_sink_factor(const RelArgs& rel, int q_tok, int h_q, float lse)
{
    const float sv = rel_ld(rel.sink, rel.s_f32, (long long)q_tok * rel.s_rs + (long long)h_q * rel.s_hs);
    return 1.0f / (1.0f + expf(sv - lse));
}

/* ---- main paged attention kernel (handles both unsplit and split-KV) ------------------------
 *
 * Grid: blockIdx.x is the KV head `h_kv`, blockIdx.y the query tile. Without `cu_seqlens`,
 * total_q = num_seqs * q_len and the tiles cut total_q into `kRowsPerBlock` rows
 * (`kSubWaves / GQA_PER_SW`).
 *
 * Each 32-lane subwave owns one (query token, query head) row: 32 lanes x 4 dims a lane cover 128
 * dims a chunk (NC = HD / 128). The block's eight subwaves read the same KV head of the same
 * sequence, so each 16-key page of K and V is staged into LDS once and scored by every subwave
 * against its own query in registers. A page takes 16 x HD x 2 bytes for K and as much for V:
 * 8 KiB at HD 128, 16 KiB at 256 and 32 KiB at 512, which still leaves room for two blocks a CU
 * in the MI100's 64 KiB.
 *
 * The eight rows of a block are (token, gqa index) pairs of one sequence and KV head, so the page
 * loads are shared: at decode with GQA 8 (Gemma 4 31B's global layers) all eight query heads of a
 * KV head share one read; at GQA 16 two blocks share it 8-way; at GQA 2 (the sliding layers) up to
 * four tokens of two heads; and at prefill eight rows of the same sequence.
 */
template <int HD, int GQA, int KV_KIND, int PB = kBlockSize, bool REL = false> /* KV_KIND: 0 bf16, 1 fp8_e4m3, 2 i8 */
__global__ void __launch_bounds__(kNThreads)
attn_paged_kernel(const uint16_t* __restrict__ q,
                  const void* __restrict__ kv_cache,
                  const int32_t* __restrict__ block_table,
                  const int32_t* __restrict__ seqused,
                  const float* __restrict__ k_descale,
                  const float* __restrict__ v_descale,
                  const int32_t* __restrict__ cu_seqlens,
                  uint16_t* __restrict__ out,
                  float* __restrict__ partial_o,
                  float* __restrict__ partial_lse,
                  int num_seqs, int q_len_param, int n_head_kv, int max_blocks_per_seq,
                  long long q_row_stride, long long o_row_stride,
                  long long kv_nb0, long long kv_nb1, long long kv_nb2,
                  float sm_scale, int causal, int window, int ahead, int num_splits, int des_per,
                  RelArgs rel)
{
    constexpr int NC = HD / 128;   /* 128 dims per 32-lane subwave (4 dims/lane) */

    /* Shared memory for 1 page (16 tokens) of K and V for this block's (seq, h_kv), converted to f16x2. */
    __shared__ __align__(16) uint32_t sK[kBlockSize][HD / 2];
    __shared__ __align__(16) uint32_t sV[kBlockSize][HD / 2];

    const int tid   = (int)threadIdx.x;
    const int sw    = tid >> 5;       /* subwave 0..7 */
    const int hlane = tid & 31;       /* lane 0..31 within subwave */

    const int h_kv     = (int)blockIdx.y % n_head_kv;
    const int split_id = (int)blockIdx.y / n_head_kv;
    const int seq_id   = (int)blockIdx.z;
    if (seq_id >= num_seqs) return;

    int q_start = seq_id * q_len_param;
    int q_seq_len = q_len_param;
    if (cu_seqlens) {
        q_start   = cu_seqlens[seq_id];
        q_seq_len = cu_seqlens[seq_id + 1] - q_start;
    }
    if (q_seq_len <= 0) return;

    const int total_qg = q_seq_len * GQA;
    const int qg_base  = (int)blockIdx.x * kSubWaves;
    if (qg_base >= total_qg) return;

    const int kv_len = seqused[seq_id];
    const int qg_idx = qg_base + sw;
    const bool sw_active = (qg_idx < total_qg);
    const int qi     = sw_active ? (qg_idx / GQA) : 0;      /* query index within sequence: 0..q_seq_len-1 */
    const int g_off  = sw_active ? (qg_idx % GQA) : 0;      /* GQA head offset: 0..GQA-1 */
    const int h_q    = h_kv * GQA + g_off;
    const int q_tok  = q_start + qi;

    /* Query position in the KV cache: the q_seq_len queries occupy the last q_seq_len positions of kv_len. */
    const int q_pos  = (kv_len - q_seq_len) + qi;

    /* Determine the active page range `[win_lo, win_hi)` across the queries in this workgroup,
     * and then partition `[win_lo, win_hi)` across `num_splits`. */
    /* Keys past the block table's width are never read (libref's jcap clamp). */
    const int kv_cap = kv_len < max_blocks_per_seq * PB ? kv_len : max_blocks_per_seq * PB;
    const int total_blocks = (kv_cap + kBlockSize - 1) / kBlockSize;
    int win_lo = 0, win_hi = total_blocks;
    {
        const int qi_min = qg_base / GQA;
        const int qi_max = ((qg_base + kSubWaves - 1 < total_qg) ? (qg_base + kSubWaves - 1) : (total_qg - 1)) / GQA;
        const int q_pos_min = (kv_len - q_seq_len) + qi_min;
        const int q_pos_max = (kv_len - q_seq_len) + qi_max;
        if (window > 0) {
            const int min_k = q_pos_min - window + 1;
            if (min_k > 0) {
                const int w_lo = min_k / kBlockSize;
                if (w_lo > win_lo) win_lo = w_lo;
            }
        }
        if (causal) {
            const int c_hi = (q_pos_max / kBlockSize) + 1;
            if (c_hi < win_hi) win_hi = c_hi;
        } else if (window > 0 && !ahead) {
            const int max_k = q_pos_max + window - 1;
            const int w_hi  = (max_k / kBlockSize) + 1;
            if (w_hi < win_hi) win_hi = w_hi;
        }
    }
    int blk_lo = win_lo, blk_hi = win_hi;
    if (num_splits > 1) {
        const int win_blocks  = (win_hi > win_lo) ? (win_hi - win_lo) : 0;
        const int b_per_split = (win_blocks + num_splits - 1) / num_splits;
        blk_lo = win_lo + split_id * b_per_split;
        blk_hi = blk_lo + b_per_split;
        if (blk_hi > win_hi) blk_hi = win_hi;
        if (blk_lo >= blk_hi) {
            if (sw_active && hlane == 0) {
                const int n_head_q = n_head_kv * GQA;
                const long long row_idx = ((long long)q_tok * n_head_q + h_q) * num_splits + split_id;
                partial_lse[row_idx] = -INFINITY;
            }
            return;
        }
    }

    /* Load this subwave's query vector into registers, pre-scaled by sm_scale and packed as f16x2
     * (`qp_f16[NC][2]`) so the inner loop can use `dot2_f16x2` (`v_dot2_f32_f16`). */
    uint32_t qp_f16[NC][2];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d0 = c * 128 + hlane * 4;
        if (sw_active && kv_len > 0) {
            const uint16_t* qp = q + (long long)q_tok * q_row_stride + (long long)h_q * HD + d0;
            const float q0 = bf16_to_f32(qp[0]) * sm_scale;
            const float q1 = bf16_to_f32(qp[1]) * sm_scale;
            const float q2 = bf16_to_f32(qp[2]) * sm_scale;
            const float q3 = bf16_to_f32(qp[3]) * sm_scale;
            qp_f16[c][0] = f16x2_pack(q0, q1);
            qp_f16[c][1] = f16x2_pack(q2, q3);
        } else {
            qp_f16[c][0] = qp_f16[c][1] = 0u;
        }
    }

    /* attn_paged_rel: lane l scores the bias of key (l & 15) of each page over the c = l >> 4, +2,
     * ... half of r's d_rel columns, then the xor-16 pair sums; r is held for those columns. */
    float rv[kRelMaxD / 2];
    if constexpr (REL) {
#pragma unroll
        for (int i = 0; i < kRelMaxD / 2; ++i) {
            const int c = (hlane >> 4) + 2 * i;
            rv[i] = (sw_active && c < rel.d_rel)
                        ? rel_ld(rel.r, rel.r_f32, (long long)q_tok * rel.r_rs + (long long)h_q * rel.r_hs + c)
                        : 0.0f;
        }
    }

    /* fp8 descales are per (sequence, kv head) [num_seqs, n_head_kv]; a single-element tensor broadcasts. */
    const int des_i  = des_per ? seq_id * n_head_kv + h_kv : 0;
    const float k_sc = (KV_KIND == 1 && k_descale) ? k_descale[des_i] : 1.0f;
    const float v_sc = (KV_KIND == 1 && v_descale) ? v_descale[des_i] : 1.0f;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[c][e] = 0.0f;

    const int32_t* bt_row = block_table + (long long)seq_id * max_blocks_per_seq;

    /* The page's softmax and V step, on the K and V staged in sK / sV. */
    auto compute_page = [&](int k_base, int n_keys) {
        if (sw_active) {
            /* A page at a time: the 16 keys' dots first (their cross-lane sums independent, so
             * they overlap), then one online-softmax step for the page. Key by key, each key's
             * five-step reduction, two expf and the V update were one dependent chain: ~1000
             * cycles a key, 15 us a page a block at Qwen 3.8's decode. */
            float sc[kBlockSize];
#pragma unroll
            for (int t = 0; t < kBlockSize; ++t) {
                float dot = 0.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int pair0 = c * 64 + hlane * 2;
                    dot = dot2_f16x2(qp_f16[c][0], sK[t][pair0],     dot);
                    dot = dot2_f16x2(qp_f16[c][1], sK[t][pair0 + 1], dot);
                }
                sc[t] = dot;
            }
#pragma unroll
            for (int t = 0; t < kBlockSize; ++t) sc[t] = subwave_sum32(sc[t]);
            if constexpr (REL) {
                const int dist = q_pos - (k_base + (hlane & 15));
                float b = 0.0f;
                if (dist >= 0 && dist < rel.extent) {
#pragma unroll
                    for (int i = 0; i < kRelMaxD / 2; ++i) {
                        const int c = (hlane >> 4) + 2 * i;
                        if (c < rel.d_rel)
                            b += rv[i] * rel_ld(rel.rp, rel.rp_f32, (long long)c * rel.rp_c + (long long)dist * rel.rp_d);
                    }
                }
                b += cdna_xor_lane<16>(b);
#pragma unroll
                for (int t = 0; t < kBlockSize; ++t) sc[t] += __shfl(b, t, 32);
            }
            float m_pg = -INFINITY;
#pragma unroll
            for (int t = 0; t < kBlockSize; ++t) {
                const int k_pos = k_base + t;
                /* Mask checks:
                 *   - causal: k_pos <= q_pos
                 *   - window > 0 (behind): q_pos - k_pos < window
                 *   - window > 0 && !causal && !ahead (two-sided window): |q_pos - k_pos| < window
                 */
                bool ok = t < n_keys;
                if (causal && k_pos > q_pos) ok = false;
                if (window > 0) {
                    if (q_pos - k_pos >= window) ok = false;
                    if (!causal && !ahead && (k_pos - q_pos >= window)) ok = false;
                }
                sc[t] = ok ? sc[t] : -INFINITY;
                m_pg = fmaxf(m_pg, sc[t]);
            }
            if (m_pg > -INFINITY) {
                const float m_new = fmaxf(m_i, m_pg);
                const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                float psum = 0.0f;
#pragma unroll
                for (int t = 0; t < kBlockSize; ++t) {
                    sc[t] = (sc[t] == -INFINITY) ? 0.0f : expf(sc[t] - m_new);
                    psum += sc[t];
                }
                l_i = l_i * alpha + psum;
                m_i = m_new;
#pragma unroll
                for (int c = 0; c < NC; ++c)
#pragma unroll
                    for (int e = 0; e < 4; ++e) o_acc[c][e] *= alpha;
#pragma unroll
                for (int t = 0; t < kBlockSize; ++t) {
                    const float pt = sc[t];
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int pair0 = c * 64 + hlane * 2;
                        const uint32_t vp0 = sV[t][pair0];
                        const uint32_t vp1 = sV[t][pair0 + 1];
                        o_acc[c][0] += pt * f16_to_f32((uint16_t)(vp0 & 0xffffu));
                        o_acc[c][1] += pt * f16_to_f32((uint16_t)(vp0 >> 16));
                        o_acc[c][2] += pt * f16_to_f32((uint16_t)(vp1 & 0xffffu));
                        o_acc[c][3] += pt * f16_to_f32((uint16_t)(vp1 >> 16));
                    }
                }
            }
        }
    };

    if constexpr (KV_KIND == 2) {
        /* int8 pages pipelined one ahead: the next page's raw words and per-token scale pair (one
         * u32 after the codes) load into registers while this page is scored, so the dependent
         * block-table read and the page loads no longer sit between every page's math. */
        constexpr int WPR = HD / 4;                         /* u32 words a K (or V) row */
        constexpr int NW  = kBlockSize * WPR / kNThreads;
        static_assert(kBlockSize * WPR % kNThreads == 0, "page words a thread");
        uint32_t kw[NW], vw[NW], sw2[NW];
        auto page_keys = [&](int bi) {
            const int k_base = bi * kBlockSize;
            return tile_keys<PB>(bt_row, bi,
                                 (kv_cap - k_base < kBlockSize) ? (kv_cap - k_base) : kBlockSize);
        };
        auto fetch = [&](int bi) {
            const int nk = page_keys(bi);
#pragma unroll
            for (int i = 0; i < NW; ++i) {
                const int idx = tid + i * kNThreads, t_in_blk = idx / WPR, w = idx % WPR;
                kw[i] = vw[i] = sw2[i] = 0u;
                if (t_in_blk < nk) {
                    const int8_t* ptr = (const int8_t*)kv_cache +
                                        key_off<PB>(bt_row, bi, t_in_blk, kv_nb0, kv_nb2) +
                                        (long long)h_kv * kv_nb1;
                    kw[i]  = *(const uint32_t*)(ptr + 4 * w);
                    vw[i]  = *(const uint32_t*)(ptr + HD + 4 * w);
                    sw2[i] = *(const uint32_t*)(ptr + 2 * HD);
                }
            }
        };
        if (blk_lo < blk_hi) fetch(blk_lo);
        for (int bi = blk_lo; bi < blk_hi; ++bi) {
            const int n_keys = page_keys(bi);
#pragma unroll
            for (int i = 0; i < NW; ++i) {
                const int idx = tid + i * kNThreads, t_in_blk = idx / WPR, w = idx % WPR;
                const float ks = f16_to_f32((uint16_t)(sw2[i] & 0xffffu));
                const float vs = f16_to_f32((uint16_t)(sw2[i] >> 16));
                auto bt = [](uint32_t x, int j) { return (float)(int8_t)(uint8_t)(x >> (8 * j)); };
                sK[t_in_blk][2 * w]     = f16x2_pack(bt(kw[i], 0) * ks, bt(kw[i], 1) * ks);
                sK[t_in_blk][2 * w + 1] = f16x2_pack(bt(kw[i], 2) * ks, bt(kw[i], 3) * ks);
                const uint32_t v01 = f16x2_pack(bt(vw[i], 0) * vs, bt(vw[i], 1) * vs);
                const uint32_t v23 = f16x2_pack(bt(vw[i], 2) * vs, bt(vw[i], 3) * vs);
                sV[t_in_blk][2 * w]     = v01;
                sV[t_in_blk][2 * w + 1] = v23;
            }
            __syncthreads();
            if (bi + 1 < blk_hi) fetch(bi + 1);
            if (n_keys > 0) compute_page(bi * kBlockSize, n_keys);
            __syncthreads();
        }
    } else {
    for (int bi = blk_lo; bi < blk_hi; ++bi) {
        const int k_base = bi * kBlockSize;
        const int n_keys = tile_keys<PB>(bt_row, bi,
                                         (kv_cap - k_base < kBlockSize) ? (kv_cap - k_base) : kBlockSize);
        if (n_keys <= 0) continue;

        /* Cooperatively load K and V for the `n_keys` tokens of `phys_blk` into LDS as f16x2. int8
         * rows go four bytes a load (a key row starts 4-byte aligned: 2 HD + 4 bytes a token). */
        for (int idx = tid; idx < kBlockSize * (HD / 2); idx += kNThreads) {
            const int t_in_blk = idx / (HD / 2);
            const int pair_idx = idx % (HD / 2);
            const int d0       = pair_idx * 2;
            uint32_t kp = 0, vp = 0;
            if (t_in_blk < n_keys) {
                const long long base = key_off<PB>(bt_row, bi, t_in_blk, kv_nb0, kv_nb2) +
                                       (long long)h_kv * kv_nb1;
                if constexpr (KV_KIND == 0) {
                    const uint16_t* ptr = (const uint16_t*)kv_cache + base;
                    const uint32_t kb = *(const uint32_t*)(ptr + d0);
                    const uint32_t vb = *(const uint32_t*)(ptr + HD + d0);
                    kp = bf16x2_to_f16x2(kb);
                    vp = bf16x2_to_f16x2(vb);
                } else if constexpr (KV_KIND == 1) {
                    const uint8_t* ptr = (const uint8_t*)kv_cache + base;
                    const uint16_t kb = *(const uint16_t*)(ptr + d0);
                    const uint16_t vb = *(const uint16_t*)(ptr + HD + d0);
                    const float k0 = e4m3_to_f32((uint8_t)(kb & 0xffu)) * k_sc;
                    const float k1 = e4m3_to_f32((uint8_t)(kb >> 8))    * k_sc;
                    const float v0 = e4m3_to_f32((uint8_t)(vb & 0xffu)) * v_sc;
                    const float v1 = e4m3_to_f32((uint8_t)(vb >> 8))    * v_sc;
                    kp = f16x2_pack(k0, k1);
                    vp = f16x2_pack(v0, v1);
                }                                           /* int8: the pipelined path above */
            }
            sK[t_in_blk][pair_idx] = kp;
            sV[t_in_blk][pair_idx] = vp;
        }
        __syncthreads();

        compute_page(k_base, n_keys);
        __syncthreads();
    }
    }

    if (!sw_active) return;

    const int n_head_q = n_head_kv * GQA;
    if (num_splits > 1) {
        const long long row_idx = ((long long)q_tok * n_head_q + h_q) * num_splits + split_id;
        if (l_i <= 0.0f) {
            if (hlane == 0) partial_lse[row_idx] = -INFINITY;
            return;
        }
        const float inv_l = 1.0f / l_i;
        const float lse   = m_i + logf(l_i);
        if (hlane == 0) partial_lse[row_idx] = lse;
        float* po = partial_o + row_idx * HD;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int d0 = c * 128 + hlane * 4;
            po[d0 + 0] = o_acc[c][0] * inv_l;
            po[d0 + 1] = o_acc[c][1] * inv_l;
            po[d0 + 2] = o_acc[c][2] * inv_l;
            po[d0 + 3] = o_acc[c][3] * inv_l;
        }
    } else {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        if constexpr (REL)
            if (l_i > 0.0f) inv_l *= rel_sink_factor(rel, q_tok, h_q, m_i + logf(l_i));
        uint16_t* dst = out + (long long)q_tok * o_row_stride + (long long)h_q * HD;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int d0 = c * 128 + hlane * 4;
            dst[d0 + 0] = f32_to_bf16(o_acc[c][0] * inv_l);
            dst[d0 + 1] = f32_to_bf16(o_acc[c][1] * inv_l);
            dst[d0 + 2] = f32_to_bf16(o_acc[c][2] * inv_l);
            dst[d0 + 3] = f32_to_bf16(o_acc[c][3] * inv_l);
        }
    }
}

/* ---- prefill: MFMA flash attention -----------------------------------------------------------
 *
 * One block a (sequence, kv head, 64 query rows); a row is (query token, head of the kv head's GQA
 * group), rows ordered token-major as in attn_paged_kernel. Four waves of 16 rows each. Pages of
 * 16 keys are staged into LDS as f16, K as [key][dim] and V transposed as [dim][key].
 *
 * The products are taken transposed so that every per-row quantity stays in its lane:
 *   S^T = K Q^T     (mfma A = K fragment, B = Q fragment): lane (r, g) holds row r's scores for
 *                   keys 4g .. 4g+3 of the page;
 *   O^T += V^T P^T  (A = V^T fragment, B = P fragment): lane (r, g) holds row r's output for dims
 *                   16c + 4g .. 16c + 4g + 3.
 * The S^T tile is already P's B-operand layout, so no shuffle sits between the two MFMAs; a row's
 * max and sum need only the xor-16 / xor-32 exchange across its four lanes. Q (scaled by
 * sm_scale * log2 e, so the softmax runs on exp2) stays in registers. Within each 32-dim block a
 * lane reads dims 8g .. 8g+7 (one 16-byte load) for two MFMA steps: a permutation of the dot
 * product's terms, the same for Q and K. P is rounded to f16 for the PV product. */
template <int HD, int GQA, int KV_KIND, int PB = kBlockSize>
__global__ void __launch_bounds__(256)
attn_prefill_mfma_kernel(const uint16_t* __restrict__ q,
                         const void* __restrict__ kv_cache,
                         const int32_t* __restrict__ block_table,
                         const int32_t* __restrict__ seqused,
                         const float* __restrict__ k_descale,
                         const float* __restrict__ v_descale,
                         const int32_t* __restrict__ cu_seqlens,
                         uint16_t* __restrict__ out,
                         int num_seqs, int q_len_param, int n_head_kv, int max_blocks_per_seq,
                         long long q_row_stride, long long o_row_stride,
                         long long kv_nb0, long long kv_nb1, long long kv_nb2,
                         float sm_scale, int causal, int window, int ahead, int des_per)
{
    constexpr int KT   = kBlockSize;                 /* keys a step: one page */
    constexpr int KP   = HD + 8;                     /* sK row pitch in halves (16-byte pad) */
    constexpr int VP   = KT + 4;                     /* sVt row pitch in halves */
    constexpr int NJ   = HD / 32;                    /* 32-dim blocks: two S MFMA steps each */
    constexpr int NCH  = HD / 16;                    /* 16-dim output chunks */
    constexpr int ROWS = 64;
    __shared__ __align__(16) _Float16 sK[KT * KP];
    __shared__ __align__(16) _Float16 sVt[HD * VP];
    __shared__ float s_ks[KT], s_vs[KT];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const int r    = lane & 15, g = lane >> 4;

    const int h_kv   = (int)blockIdx.y;
    const int seq_id = (int)blockIdx.z;
    if (seq_id >= num_seqs) return;
    int q_start = seq_id * q_len_param, q_seq_len = q_len_param;
    if (cu_seqlens) {
        q_start   = cu_seqlens[seq_id];
        q_seq_len = cu_seqlens[seq_id + 1] - q_start;
    }
    if (q_seq_len <= 0) return;
    const int total_qg = q_seq_len * GQA;
    const int qg_base  = (int)blockIdx.x * ROWS;
    if (qg_base >= total_qg) return;
    const int kv_len = seqused[seq_id];

    /* This lane's row. */
    const int  qg_idx = qg_base + wid * 16 + r;
    const bool row_ok = qg_idx < total_qg;
    const int  qi     = row_ok ? qg_idx / GQA : 0;
    const int  h_q    = h_kv * GQA + (row_ok ? qg_idx % GQA : 0);
    const int  q_tok  = q_start + qi;
    const int  q_pos  = (kv_len - q_seq_len) + qi;

    /* The block's page range, as attn_paged_kernel computes it. */
    const int kv_cap = kv_len < max_blocks_per_seq * PB ? kv_len : max_blocks_per_seq * PB;
    const int total_blocks = (kv_cap + kBlockSize - 1) / kBlockSize;
    int blk_lo = 0, blk_hi = total_blocks;
    {
        const int last = (qg_base + ROWS - 1 < total_qg) ? (qg_base + ROWS - 1) : (total_qg - 1);
        const int q_pos_min = (kv_len - q_seq_len) + qg_base / GQA;
        const int q_pos_max = (kv_len - q_seq_len) + last / GQA;
        if (window > 0) {
            const int min_k = q_pos_min - window + 1;
            if (min_k > 0 && min_k / kBlockSize > blk_lo) blk_lo = min_k / kBlockSize;
        }
        if (causal) {
            const int c_hi = q_pos_max / kBlockSize + 1;
            if (c_hi < blk_hi) blk_hi = c_hi;
        } else if (window > 0 && !ahead) {
            const int w_hi = (q_pos_max + window - 1) / kBlockSize + 1;
            if (w_hi < blk_hi) blk_hi = w_hi;
        }
    }

    /* Q fragments: dims 32j + 8g .. +7, bf16 -> f16 scaled by sm_scale * log2 e. */
    const float qscale = sm_scale * 1.44269504088896340736f;
    v4half qf[NJ][2];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (row_ok && kv_len > 0)
            raw = *(const uint4*)(q + (long long)q_tok * q_row_stride + (long long)h_q * HD + 32 * j + 8 * g);
        const uint32_t w4[4] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            qf[j][h][0] = (_Float16)(bf16_to_f32((uint16_t)(w4[2 * h] & 0xffffu)) * qscale);
            qf[j][h][1] = (_Float16)(bf16_to_f32((uint16_t)(w4[2 * h] >> 16)) * qscale);
            qf[j][h][2] = (_Float16)(bf16_to_f32((uint16_t)(w4[2 * h + 1] & 0xffffu)) * qscale);
            qf[j][h][3] = (_Float16)(bf16_to_f32((uint16_t)(w4[2 * h + 1] >> 16)) * qscale);
        }
    }

    const int   des_i = des_per ? seq_id * n_head_kv + h_kv : 0;
    const float k_sc  = (KV_KIND == 1 && k_descale) ? k_descale[des_i] : 1.0f;
    const float v_sc  = (KV_KIND == 1 && v_descale) ? v_descale[des_i] : 1.0f;

    float m_i = -INFINITY, l_part = 0.0f;
    v4float o[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) o[c] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t* bt_row = block_table + (long long)seq_id * max_blocks_per_seq;
    for (int bi = blk_lo; bi < blk_hi; ++bi) {
        const int k_base = bi * kBlockSize;
        const int n_keys = tile_keys<PB>(bt_row, bi, (kv_cap - k_base < KT) ? (kv_cap - k_base) : KT);
        if (n_keys <= 0) continue;                   /* block-uniform */

        __syncthreads();                             /* the previous page's readers are done */
        if constexpr (KV_KIND == 2) {
            if (tid < KT) {
                float ks = 0.0f, vs = 0.0f;
                if (tid < n_keys) {
                    const int8_t* ptr = (const int8_t*)kv_cache +
                                        key_off<PB>(bt_row, bi, tid, kv_nb0, kv_nb2) +
                                        (long long)h_kv * kv_nb1;
                    uint16_t kh, vh;
                    __builtin_memcpy(&kh, ptr + 2 * HD, 2);
                    __builtin_memcpy(&vh, ptr + 2 * HD + 2, 2);
                    ks = f16_to_f32(kh);
                    vs = f16_to_f32(vh);
                }
                s_ks[tid] = ks;
                s_vs[tid] = vs;
            }
            __syncthreads();
        }
        /* Stage 8 dims of one key a step: K row-major, V transposed. */
        for (int idx = tid; idx < KT * (HD / 8); idx += 256) {
            const int t  = idx / (HD / 8);
            const int d0 = (idx % (HD / 8)) * 8;
            float kv8[8], vv8[8];
            if (t < n_keys) {
                const long long base = key_off<PB>(bt_row, bi, t, kv_nb0, kv_nb2) +
                                       (long long)h_kv * kv_nb1;
                if constexpr (KV_KIND == 0) {
                    const uint16_t* ptr = (const uint16_t*)kv_cache + base;
                    const uint4 kr = *(const uint4*)(ptr + d0), vr = *(const uint4*)(ptr + HD + d0);
                    const uint32_t kw[4] = { kr.x, kr.y, kr.z, kr.w }, vw[4] = { vr.x, vr.y, vr.z, vr.w };
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kv8[2 * e] = bf16_to_f32((uint16_t)(kw[e] & 0xffffu)); kv8[2 * e + 1] = bf16_to_f32((uint16_t)(kw[e] >> 16));
                        vv8[2 * e] = bf16_to_f32((uint16_t)(vw[e] & 0xffffu)); vv8[2 * e + 1] = bf16_to_f32((uint16_t)(vw[e] >> 16));
                    }
                } else {
                    const uint8_t* ptr = (const uint8_t*)kv_cache + base;
                    const uint32_t* kp4 = (const uint32_t*)(ptr + d0);
                    const uint32_t* vp4 = (const uint32_t*)(ptr + HD + d0);
                    const uint32_t kw[2] = { kp4[0], kp4[1] }, vw[2] = { vp4[0], vp4[1] };
                    const float ks = (KV_KIND == 2) ? s_ks[t] : k_sc;
                    const float vs = (KV_KIND == 2) ? s_vs[t] : v_sc;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const uint8_t kb = (uint8_t)(kw[e >> 2] >> (8 * (e & 3)));
                        const uint8_t vb = (uint8_t)(vw[e >> 2] >> (8 * (e & 3)));
                        if constexpr (KV_KIND == 1) { kv8[e] = e4m3_to_f32(kb) * ks; vv8[e] = e4m3_to_f32(vb) * vs; }
                        else                        { kv8[e] = (float)(int8_t)kb * ks; vv8[e] = (float)(int8_t)vb * vs; }
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) { kv8[e] = 0.0f; vv8[e] = 0.0f; }
            }
            v4half k0, k1;
#pragma unroll
            for (int e = 0; e < 4; ++e) { k0[e] = (_Float16)kv8[e]; k1[e] = (_Float16)kv8[4 + e]; }
            *(v4half*)(sK + t * KP + d0)     = k0;
            *(v4half*)(sK + t * KP + d0 + 4) = k1;
#pragma unroll
            for (int e = 0; e < 8; ++e) sVt[(d0 + e) * VP + t] = (_Float16)vv8[e];
        }
        __syncthreads();

        /* S^T for this page. */
        v4float sc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const _Float16* kp = sK + r * KP + 32 * j + 8 * g;
            const v4half ka = *(const v4half*)kp, kb = *(const v4half*)(kp + 4);
            sc = mfma_f16(ka, qf[j][0], sc);
            sc = mfma_f16(kb, qf[j][1], sc);
        }
        /* Mask: keys past the page's end, causal, window (attn_paged_kernel's rules). */
        float tmax = -INFINITY;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int kt = 4 * g + e, k_pos = k_base + kt;
            bool ok = row_ok && kt < n_keys;
            if (causal && k_pos > q_pos) ok = false;
            if (window > 0) {
                if (q_pos - k_pos >= window) ok = false;
                if (!causal && !ahead && (k_pos - q_pos >= window)) ok = false;
            }
            sc[e] = ok ? sc[e] : -INFINITY;
            tmax = fmaxf(tmax, sc[e]);
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, kWave));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 32, kWave));
        const float m_new = fmaxf(m_i, tmax);
        const float alpha = (m_new == -INFINITY) ? 1.0f : __builtin_amdgcn_exp2f(m_i - m_new);
        v4half pf;
        float psum = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            /* v_exp_f32 alone: exp2f's denormal rescale bought nothing (a denormal p is 0 in f16 and lost
             * beside the row sum), see cdna_attn_cross.hip's xexp2 */
            const float p = (m_new == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(sc[e] - m_new);
            psum += p;
            pf[e] = (_Float16)p;
        }
        l_part = l_part * alpha + psum;
        m_i    = m_new;
        if (__ballot(alpha != 1.0f)) {
#pragma unroll
            for (int c = 0; c < NCH; ++c) o[c] *= alpha;
        }
        /* O^T += V^T P^T. */
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            const v4half va = *(const v4half*)(sVt + (16 * c + r) * VP + 4 * g);
            o[c] = mfma_f16(va, pf, o[c]);
        }
    }

    if (!row_ok) return;
    float l = l_part;
    l += __shfl_xor(l, 16, kWave);
    l += __shfl_xor(l, 32, kWave);
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint16_t* dst = out + (long long)q_tok * o_row_stride + (long long)h_q * HD;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        const int d = 16 * c + 4 * g;
        const uint32_t w0 = (uint32_t)f32_to_bf16(o[c][0] * inv_l) | ((uint32_t)f32_to_bf16(o[c][1] * inv_l) << 16);
        const uint32_t w1 = (uint32_t)f32_to_bf16(o[c][2] * inv_l) | ((uint32_t)f32_to_bf16(o[c][3] * inv_l) << 16);
        *(uint2*)(dst + d) = make_uint2(w0, w1);
    }
}

/* ---- split-KV merge kernel (Wave64) --------------------------------------------------------- */
/* One block a (token, head) row, a thread an output dimension: each split's partial row is one
 * coalesced load across the block, the split loop unrolled so its loads overlap. (A 64-lane wave a
 * row walked splits x HD/64 dependent loads: 24 waves on the card at Qwen 3.8's decode, 78 us at
 * 60 splits, more than the attention.) The weights and the order of the sum per dimension are the
 * old kernel's. */
template <int HD>
__global__ void __launch_bounds__(HD)
attn_merge_kernel(const float* __restrict__ partial_o,
                  const float* __restrict__ partial_lse,
                  const int32_t* __restrict__ cu_seqlens,
                  uint16_t* __restrict__ out,
                  int total_q_rows, int num_seqs, int n_head_q, int num_splits, long long o_row_stride,
                  RelArgs rel)
{
    const int row_qh = (int)blockIdx.x;
    if (row_qh >= total_q_rows * n_head_q) return;
    const int q_tok = row_qh / n_head_q;
    if (cu_seqlens && (q_tok < cu_seqlens[0] || q_tok >= cu_seqlens[num_seqs])) return;
    const int h_q   = row_qh % n_head_q;
    const int tid   = (int)threadIdx.x;

    const float* lse_row = partial_lse + (long long)row_qh * num_splits;
    const float* po_base = partial_o   + (long long)row_qh * num_splits * HD;

    __shared__ float s_w[kMaxSplits];
    if (tid < kWave) {
        const int lane = tid;
        const float my_lse = (lane < num_splits) ? lse_row[lane] : -INFINITY;
        const float max_lse = wave_max(my_lse);
        const float my_w = (lane < num_splits && max_lse > -INFINITY && my_lse > -INFINITY)
                           ? expf(my_lse - max_lse) : 0.0f;
        const float sum_w = wave_sum(my_w);
        float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        if (rel.sink && sum_w > 0.0f) inv_w *= rel_sink_factor(rel, q_tok, h_q, max_lse + logf(sum_w));
        s_w[lane] = my_w * inv_w;
    }
    __syncthreads();

    uint16_t* dst = out + (long long)q_tok * o_row_stride + (long long)h_q * HD;
    const int d = tid;
    float acc = 0.0f;
    int sp = 0;
    for (; sp + 4 <= num_splits; sp += 4) {
        float v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = po_base[(long long)(sp + u) * HD + d];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float w = s_w[sp + u];
            if (w > 0.0f) acc += w * v[u];
        }
    }
    for (; sp < num_splits; ++sp) {
        const float w = s_w[sp];
        if (w > 0.0f) acc += w * po_base[(long long)sp * HD + d];
    }
    dst[d] = f32_to_bf16(acc);
}

int choose_splits(int num_seqs, int q_len, int n_head_kv, int max_ctx, int window, int cfg_splits)
{
    if (cfg_splits > 1) return cfg_splits <= kMaxSplits ? cfg_splits : kMaxSplits;
    if (q_len > 8) return 1;
    const int eff_ctx = (window > 0 && window < max_ctx) ? window : max_ctx;
    const int blocks  = (eff_ctx + kBlockSize - 1) / kBlockSize;
    if (blocks <= 4) return 1;
    /* Two blocks a CU: at one sequence with four KV heads (Qwen 3.8) the old target of one,
     * rounded down to a power of two, left 64 blocks on the 120 CUs (16 splits) and decode
     * attention at ~55 GB/s of KV. Any split count works: each takes a contiguous page range and
     * attn_merge_kernel weights them by their lse. */
    const int base_waves = num_seqs * n_head_kv;
    if (base_waves >= 240) return 1;
    int s = (240 + base_waves - 1) / base_waves;
    if (s > blocks) s = blocks;
    if (s > kMaxSplits) s = kMaxSplits;
    return s;
}

template <int HD, int GQA>
int64_t attn_scratch_bytes(const RadArgs* a)
{
    const RadParam* p = a ? a->p : nullptr;
    const int n_p     = a ? a->n_p : 0;
    const long long q_len    = rad_param_getdim(p, n_p, "q_len", 1);
    const long long max_seqs = rad_param_getdim(p, n_p, "max_seqs", 64);
    const long long n_head   = rad_param_getdim(p, n_p, "n_head", GQA * 8);
    const long long splits   = kMaxSplits;
    const long long rows     = (max_seqs > 0 ? max_seqs : 64) * (q_len > 0 ? q_len : 1) *
                               (n_head > 0 ? n_head : GQA * 8) * splits;
    const int64_t want       = rows * (HD + 1) * (int64_t)sizeof(float);
    const int64_t cap        = 16LL << 20;
    return want < cap ? want : cap;
}

template <int HD, int GQA>
int launch_attn_paged(const RadArgs* a, RadStream stream, bool allow_pitched_q, bool ahead,
                      bool rel = false)
{
    const RadTensor* Q   = cdna_opt(a, 0);
    const RadTensor* KV  = cdna_opt(a, 1);
    const RadTensor* BT  = cdna_opt(a, 2);
    const RadTensor* Seq = cdna_opt(a, 3);
    const RadTensor* KD  = cdna_opt(a, 4);
    const RadTensor* VD  = cdna_opt(a, 5);
    const RadTensor* CU  = cdna_opt(a, 6);
    const RadTensor* Out = cdna_opt(a, rel ? 10 : 7);
    if (!Q || !KV || !BT || !Seq || !Out) return CDNA_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (BT->dtype != RAD_I32 || Seq->dtype != RAD_I32 || !cdna_contig(BT) || !cdna_contig(Seq))
        return CDNA_NO(RAD_E_DTYPE);
    if (CU && (CU->dtype != RAD_I32 || !cdna_contig(CU))) return CDNA_NO(RAD_E_DTYPE);

    int kv_kind = -1;
    if      (KV->dtype == RAD_BF16)   kv_kind = 0;
    else if (KV->dtype == RAD_F8E4M3) kv_kind = 1;
    else if (KV->dtype == RAD_I8)     kv_kind = 2;
    else return CDNA_NO(RAD_E_DTYPE);

    const long long want_d3 = (kv_kind == 2) ? (2LL * HD + 4) : (2LL * HD);
    if (KV->rank != 4 || (KV->shape[2] != kBlockSize && KV->shape[2] != 4) ||
        KV->shape[3] != want_d3 || KV->stride[3] != 1)
        return CDNA_NO(RAD_E_SHAPE);
    const bool pb4 = KV->shape[2] == 4;
    const int n_head_kv = (int)KV->shape[1];
    const int n_head_q  = n_head_kv * GQA;
    const long long q_cols = (long long)n_head_q * HD;

    long long total_q = 0, mo = 0;
    long long q_ld = -1;
    if (Q->rank == 3) {
        if (Q->shape[1] != n_head_q || Q->shape[2] != HD || Q->stride[2] != 1 || Q->stride[1] != HD)
            return CDNA_NO(RAD_E_STRIDE);
        total_q = Q->shape[0];
        q_ld    = Q->stride[0];
    } else {
        q_ld = cdna_rows_pitch(Q, q_cols, &total_q);
    }
    long long o_ld = -1;
    if (Out->rank == 3) {
        if (Out->shape[1] != n_head_q || Out->shape[2] != HD || Out->stride[2] != 1 || Out->stride[1] != HD)
            return CDNA_NO(RAD_E_STRIDE);
        mo   = Out->shape[0];
        o_ld = Out->stride[0];
    } else {
        o_ld = cdna_rows_pitch(Out, q_cols, &mo);
    }
    if (q_ld < q_cols || o_ld < q_cols || total_q <= 0 || mo != total_q)
        return CDNA_NO(RAD_E_STRIDE);
    if (!allow_pitched_q && q_ld != q_cols)
        return CDNA_NO(RAD_E_STRIDE);

    RelArgs relv{};
    if (rel) {
        const RadTensor *R = cdna_opt(a, 7), *RP = cdna_opt(a, 8), *SK = cdna_opt(a, 9);
        if (!R || !RP || !SK) return CDNA_NO(RAD_E_INVAL);
        for (const RadTensor* T : {R, RP, SK})
            if (T->dtype != RAD_BF16 && T->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
        const long long d_rel = cdna_geti_or(a, "d_rel", 0), extent = cdna_geti_or(a, "extent", 0);
        if (d_rel < 1 || d_rel > kRelMaxD || extent < 1 || RP->rank != 2 || RP->shape[0] != d_rel ||
            RP->shape[1] != extent)
            return CDNA_NO(RAD_E_SHAPE);
        long long mr = 0, ms = 0;
        const long long r_ld = cdna_rows_pitch(R, (long long)n_head_q * d_rel, &mr);
        const long long s_ld = cdna_rows_pitch(SK, n_head_q, &ms);
        if (r_ld < 0 || s_ld < 0 || mr < total_q || ms < total_q) return CDNA_NO(RAD_E_SHAPE);
        relv.r = cdna_p(R);   relv.r_rs = r_ld;  relv.r_hs = d_rel;
        relv.rp = cdna_p(RP); relv.rp_c = RP->stride[0]; relv.rp_d = RP->stride[1];
        relv.sink = cdna_p(SK); relv.s_rs = s_ld; relv.s_hs = 1;
        relv.r_f32 = R->dtype == RAD_F32; relv.rp_f32 = RP->dtype == RAD_F32;
        relv.s_f32 = SK->dtype == RAD_F32;
        relv.d_rel = (int)d_rel; relv.extent = (int)extent;
    }

    const int num_seqs = CU ? (int)(cdna_numel(CU) - 1) : (int)cdna_dim(BT, 0);
    const int max_blocks_per_seq = (int)cdna_dim(BT, 1);
    if (num_seqs <= 0 || max_blocks_per_seq <= 0 || cdna_numel(Seq) < num_seqs)
        return CDNA_NO(RAD_E_SHAPE);
    const int q_len_param = (int)((total_q + num_seqs - 1) / num_seqs);
    if (!CU && (long long)num_seqs * q_len_param != total_q)
        return CDNA_NO(RAD_E_SHAPE);

    int des_per = 0;
    if (kv_kind == 1) {
        const long long want_des = (long long)num_seqs * n_head_kv;
        for (const RadTensor* D : {KD, VD}) {
            if (!D) continue;
            if (D->dtype != RAD_F32 || !cdna_contig(D)) return CDNA_NO(RAD_E_DTYPE);
            const long long n = cdna_numel(D);
            if (n >= want_des && want_des > 1) des_per = 1;
            else if (n != 1) return CDNA_NO(RAD_E_SHAPE);
        }
        if (KD && VD && (cdna_numel(KD) == 1) != (cdna_numel(VD) == 1) && want_des > 1)
            return CDNA_NO(RAD_E_SHAPE);
    }

    const float sm_scale = (float)cdna_getf_or(a, "scale", 1.0 / sqrt((double)HD));
    const int   causal   = ahead ? 0 : (int)cdna_geti_or(a, "causal", 1);
    const int   window   = (int)cdna_geti_or(a, "window", 0);
    const int   max_ctx  = (int)cdna_geti_or(a, "max_ctx", max_blocks_per_seq * (int)KV->shape[2]);

    /* Prefill: MFMA flash attention, unsplit, when some sequence has 16 or more query rows (the
     * batch's q_len bound). Its K/V loads are 16 bytes (bf16), 8 (fp8) or 4 (int8, whose rows of
     * 2 * HD + 4 bytes are 4-byte aligned). */
    long long pf_max_q = q_len_param;
    if (CU) {
        pf_max_q = cdna_geti_or(a, "q_len", total_q);
        if (pf_max_q <= 0 || pf_max_q > total_q) pf_max_q = total_q;
    }
    const int kv_al = (kv_kind == 0) ? 16 : (kv_kind == 1) ? 8 : 4;          /* bytes */
    const int kv_es = (kv_kind == 0) ? 2 : 1;
    const bool kv_ok = ((KV->stride[2] * kv_es) % kv_al) == 0 && ((KV->stride[1] * kv_es) % kv_al) == 0 &&
                       ((KV->stride[0] * kv_es) % kv_al) == 0 && cdna_aligned(cdna_p(KV), kv_al);
    CdnaSplitCfg pf_cfg;
    cdna_cfg_split(a, &pf_cfg);                      /* a stated split count keeps the split kernel */
    if (!rel && pf_max_q >= 16 && pf_cfg.splits <= 1 && kv_ok && (q_ld % 8) == 0 && (o_ld % 4) == 0 &&
        cdna_aligned(cdna_p(Q), 16) && cdna_aligned(cdna_p(Out), 8)) {
        const long long max_q_per_seq = pf_max_q;
        const dim3 pgrid((unsigned)((max_q_per_seq * GQA + 63) / 64), (unsigned)n_head_kv, (unsigned)num_seqs);
        hipStream_t ps = (hipStream_t)(uintptr_t)stream;
#define LAUNCH_PF2(KK, PB) \
        CDNA_KLAUNCH(CDNA_KNAME((attn_prefill_mfma_kernel<HD, GQA, KK, PB>)), pgrid, dim3(256), ps, \
                     (const uint16_t*)cdna_p(Q), cdna_p(KV), (const int32_t*)cdna_p(BT), \
                     (const int32_t*)cdna_p(Seq), \
                     (KK == 1 && KD) ? (const float*)cdna_p(KD) : nullptr, \
                     (KK == 1 && VD) ? (const float*)cdna_p(VD) : nullptr, \
                     CU ? (const int32_t*)cdna_p(CU) : nullptr, (uint16_t*)cdna_p(Out), \
                     num_seqs, q_len_param, n_head_kv, max_blocks_per_seq, \
                     q_ld, o_ld, KV->stride[0], KV->stride[1], KV->stride[2], \
                     sm_scale, causal, window, ahead ? 1 : 0, des_per)
#define LAUNCH_PF(KK) do { if (pb4) LAUNCH_PF2(KK, 4); else LAUNCH_PF2(KK, kBlockSize); } while (0)
        if (kv_kind == 0) LAUNCH_PF(0); else if (kv_kind == 1) LAUNCH_PF(1); else LAUNCH_PF(2);
#undef LAUNCH_PF
#undef LAUNCH_PF2
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }


    CdnaSplitCfg scfg;
    cdna_cfg_split(a, &scfg);
    int num_splits = choose_splits(num_seqs, q_len_param, n_head_kv, max_ctx, window, scfg.splits);

    float* partial_o   = nullptr;
    float* partial_lse = nullptr;
    while (num_splits > 1) {
        const long long need_rows = total_q * n_head_q * num_splits;
        const int64_t need_bytes  = need_rows * (HD + 1) * (int64_t)sizeof(float);
        if (a->scratch && a->scratch_bytes >= need_bytes) {
            partial_o   = (float*)a->scratch;
            partial_lse = partial_o + need_rows * HD;
            break;
        }
        num_splits /= 2;
    }

    /* Ragged: `q_len` is the batch maximum (docs/OPS.md), which bounds every sequence's rows. */
    long long max_q_per_seq = q_len_param;
    if (CU) {
        max_q_per_seq = cdna_geti_or(a, "q_len", total_q);
        if (max_q_per_seq <= 0 || max_q_per_seq > total_q) max_q_per_seq = total_q;
    }
    const int qg_tiles = (max_q_per_seq * GQA + kSubWaves - 1) / kSubWaves;
    const dim3 grid((unsigned)qg_tiles, (unsigned)(n_head_kv * num_splits), (unsigned)num_seqs);
    const dim3 block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    auto launch_dec = [&](auto pbc, auto rvc) {
        constexpr int PBV = decltype(pbc)::value;
        constexpr bool RV = decltype(rvc)::value;
        if (kv_kind == 0)
            CDNA_KLAUNCH(CDNA_KNAME((attn_paged_kernel<HD, GQA, 0, PBV, RV>)), grid, block, s,
                         (const uint16_t*)cdna_p(Q), cdna_p(KV), (const int32_t*)cdna_p(BT),
                         (const int32_t*)cdna_p(Seq), nullptr, nullptr,
                         CU ? (const int32_t*)cdna_p(CU) : nullptr, (uint16_t*)cdna_p(Out),
                         partial_o, partial_lse, num_seqs, q_len_param, n_head_kv, max_blocks_per_seq,
                         q_ld, o_ld, KV->stride[0], KV->stride[1], KV->stride[2],
                         sm_scale, causal, window, ahead ? 1 : 0, num_splits, des_per, relv);
        else if (kv_kind == 1)
            CDNA_KLAUNCH(CDNA_KNAME((attn_paged_kernel<HD, GQA, 1, PBV, RV>)), grid, block, s,
                         (const uint16_t*)cdna_p(Q), cdna_p(KV), (const int32_t*)cdna_p(BT),
                         (const int32_t*)cdna_p(Seq),
                         KD ? (const float*)cdna_p(KD) : nullptr,
                         VD ? (const float*)cdna_p(VD) : nullptr,
                         CU ? (const int32_t*)cdna_p(CU) : nullptr, (uint16_t*)cdna_p(Out),
                         partial_o, partial_lse, num_seqs, q_len_param, n_head_kv, max_blocks_per_seq,
                         q_ld, o_ld, KV->stride[0], KV->stride[1], KV->stride[2],
                         sm_scale, causal, window, ahead ? 1 : 0, num_splits, des_per, relv);
        else
            CDNA_KLAUNCH(CDNA_KNAME((attn_paged_kernel<HD, GQA, 2, PBV, RV>)), grid, block, s,
                         (const uint16_t*)cdna_p(Q), cdna_p(KV), (const int32_t*)cdna_p(BT),
                         (const int32_t*)cdna_p(Seq), nullptr, nullptr,
                         CU ? (const int32_t*)cdna_p(CU) : nullptr, (uint16_t*)cdna_p(Out),
                         partial_o, partial_lse, num_seqs, q_len_param, n_head_kv, max_blocks_per_seq,
                         q_ld, o_ld, KV->stride[0], KV->stride[1], KV->stride[2],
                         sm_scale, causal, window, ahead ? 1 : 0, num_splits, des_per, relv);
    };
    if (rel) {
        if (pb4) return CDNA_NO(RAD_E_SHAPE);
        launch_dec(std::integral_constant<int, kBlockSize>{}, std::true_type{});
    } else if (pb4) launch_dec(std::integral_constant<int, 4>{}, std::false_type{});
    else            launch_dec(std::integral_constant<int, kBlockSize>{}, std::false_type{});

    if (num_splits > 1) {
        const dim3 mgrid((unsigned)(total_q * n_head_q)), mblock(HD);
        CDNA_KLAUNCH(CDNA_KNAME((attn_merge_kernel<HD>)), mgrid, mblock, s,
                     partial_o, partial_lse, CU ? (const int32_t*)cdna_p(CU) : nullptr,
                     (uint16_t*)cdna_p(Out), (int)total_q, num_seqs, n_head_q, num_splits, o_ld, relv);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* ---- attn_dense: unpaged varlen attention over cu_seqlens segments (vision & encoder towers) -- */
/* Keys a tile: 16 up to head_dim 512; 8 above, so K and V of 1152-wide heads (a VAE's one-head
 * mid-block attention) fit LDS (2 * 8 * 1152 * 2 = 36 KiB). */
constexpr int kDenseMaxHDP = 1152;

template <int HDP, int kDenseTile = (HDP <= 512 ? 16 : 8)>
__global__ void __launch_bounds__(kNThreads)
attn_dense_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                  const uint16_t* __restrict__ v, const int32_t* __restrict__ cu,
                  uint16_t* __restrict__ out, int head_dim, int n_head, int n_head_kv, int gqa,
                  long long q_ld, long long k_ld, long long v_ld, long long o_ld,
                  float scale, int causal, int window, int wright, int block_sz, int cdiv)
{
    constexpr int NC = HDP / 128;   /* chunks of 4 elements per 32-lane subwave */
    __shared__ uint16_t sK[kDenseTile][HDP];
    __shared__ uint16_t sV[kDenseTile][HDP];

    const int tid    = (int)threadIdx.x;
    const int sw_id  = tid >> 5;     /* 0..7 (8 subwaves of 32 lanes) */
    const int hlane  = tid & 31;     /* 0..31 */
    const int h_kv   = (int)blockIdx.y;
    const int seq    = (int)blockIdx.z;

    const int s0   = cu[seq] / cdiv;
    const int slen = cu[seq + 1] / cdiv - s0;
    if (slen <= 0) return;

    const int qg_idx = (int)blockIdx.x * kSubWaves + sw_id;
    const int q_pos  = qg_idx / gqa;
    const int g_off  = qg_idx % gqa;
    const int h_q    = h_kv * gqa + g_off;
    const bool live  = (q_pos < slen && h_q < n_head);

    float qf[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d0 = c * 128 + hlane * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = d0 + e;
            if (live && d < head_dim) {
                const uint16_t qb = q[(long long)(s0 + q_pos) * q_ld + (long long)h_q * head_dim + d];
                qf[c][e] = bf16_to_f32(qb) * scale;
            } else {
                qf[c][e] = 0.0f;
            }
        }
    }

    /* Key range visible to any query in this workgroup. */
    const int q_pos_min = ((int)blockIdx.x * kSubWaves) / gqa;
    if (q_pos_min >= slen) return;
    int q_pos_max = (((int)blockIdx.x + 1) * kSubWaves - 1) / gqa;
    if (q_pos_max >= slen) q_pos_max = slen - 1;

    int kb = 0, ke = slen;
    const int wr = (wright > 0) ? wright : window;
    if (window > 0) {
        const int wlo = q_pos_min - window + 1;
        if (wlo > kb) kb = wlo;
        if (!causal) {
            const int whi = q_pos_max + wr;
            if (whi < ke) ke = whi;
        }
    }
    if (causal) {
        const int chi = q_pos_max + 1;
        if (chi < ke) ke = chi;
    }
    if (block_sz > 0) {
        const int blo = (q_pos_min / block_sz) * block_sz;
        const int bhi = (q_pos_max / block_sz + 1) * block_sz;
        if (blo > kb) kb = blo;
        if (bhi < ke) ke = bhi;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[c][e] = 0.0f;

    for (int k_base = kb; k_base < ke; k_base += kDenseTile) {
        const int n_keys = (ke - k_base < kDenseTile) ? (ke - k_base) : kDenseTile;
        const int total_elems = kDenseTile * HDP;
        for (int idx = tid; idx < total_elems; idx += kNThreads) {
            const int t_in = idx / HDP;
            const int d    = idx % HDP;
            uint16_t kv_k = 0, kv_v = 0;
            if (t_in < n_keys && d < head_dim) {
                const int kt = s0 + k_base + t_in;
                kv_k = k[(long long)kt * k_ld + (long long)h_kv * head_dim + d];
                kv_v = v[(long long)kt * v_ld + (long long)h_kv * head_dim + d];
            }
            sK[t_in][d] = kv_k;
            sV[t_in][d] = kv_v;
        }
        __syncthreads();

        if (live) {
            for (int t = 0; t < n_keys; ++t) {
                const int k_pos = k_base + t;
                const int diff  = q_pos - k_pos;
                if (causal && diff < 0) continue;
                if (window > 0) {
                    if (diff >= window) continue;
                    if (!causal && (-diff >= wr)) continue;
                }
                if (block_sz > 0 && (k_pos / block_sz != q_pos / block_sz)) continue;

                float dot = 0.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int d0 = c * 128 + hlane * 4;
                    dot += qf[c][0] * bf16_to_f32(sK[t][d0 + 0]);
                    dot += qf[c][1] * bf16_to_f32(sK[t][d0 + 1]);
                    dot += qf[c][2] * bf16_to_f32(sK[t][d0 + 2]);
                    dot += qf[c][3] * bf16_to_f32(sK[t][d0 + 3]);
                }
                const float score = subwave_sum32(dot);
                const float m_new = fmaxf(m_i, score);
                const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                const float p     = expf(score - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int d0 = c * 128 + hlane * 4;
                    o_acc[c][0] = o_acc[c][0] * alpha + p * bf16_to_f32(sV[t][d0 + 0]);
                    o_acc[c][1] = o_acc[c][1] * alpha + p * bf16_to_f32(sV[t][d0 + 1]);
                    o_acc[c][2] = o_acc[c][2] * alpha + p * bf16_to_f32(sV[t][d0 + 2]);
                    o_acc[c][3] = o_acc[c][3] * alpha + p * bf16_to_f32(sV[t][d0 + 3]);
                }
            }
        }
        __syncthreads();
    }

    if (!live) return;
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint16_t* dst = out + (long long)(s0 + q_pos) * o_ld + (long long)h_q * head_dim;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d0 = c * 128 + hlane * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (d0 + e < head_dim)
                dst[d0 + e] = f32_to_bf16(o_acc[c][e] * inv_l);
        }
    }
}

}  // namespace

extern "C" int cdna_rad_attn_dense(const RadArgs* a, RadStream stream)
{
    const RadTensor* Q  = cdna_opt(a, 0);
    const RadTensor* K  = cdna_opt(a, 1);
    const RadTensor* V  = cdna_opt(a, 2);
    const RadTensor* CU = cdna_opt(a, 3);
    const RadTensor* O  = cdna_opt(a, 4);
    if (!Q || !K || !V || !CU || !O) return CDNA_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 || O->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    if (CU->dtype != RAD_I32 || !cdna_contig(CU) || CU->rank != 1 || CU->shape[0] < 2)
        return CDNA_NO(RAD_E_SHAPE);

    const long long causal   = cdna_geti_or(a, "causal", 0);
    const long long head_dim = cdna_geti_or(a, "head_dim", 0);
    const long long gqa      = cdna_geti_or(a, "gqa", 1);
    if (causal < 0 || causal > 1 || head_dim <= 0 || head_dim > kDenseMaxHDP || gqa <= 0)
        return CDNA_NO(RAD_E_SHAPE);

    long long total = 0, nh = 0, q_ld = 0;
    long long tk = 0, hk = 0, k_ld = 0, tv = 0, hv = 0, v_ld = 0, to = 0, ho = 0, o_ld = 0;
    if (!cdna_head_rows(Q, head_dim, &total, &nh, &q_ld) ||
        !cdna_head_rows(K, head_dim, &tk, &hk, &k_ld) ||
        !cdna_head_rows(V, head_dim, &tv, &hv, &v_ld) ||
        !cdna_head_rows(O, head_dim, &to, &ho, &o_ld))
        return CDNA_NO(RAD_E_STRIDE);
    if (hk != hv || ho != nh || hk * gqa != nh) return CDNA_NO(RAD_E_SHAPE);
    if (tk < total || tv < total || to < total || total <= 0) return CDNA_NO(RAD_E_SHAPE);

    const int num_seqs = (int)(CU->shape[0] - 1);
    long long msl = cdna_geti_or(a, "max_seqlen", 0);
    if (msl <= 0 || msl > total) msl = total;
    const float scale       = (float)cdna_getf_or(a, "scale", 1.0 / sqrt((double)head_dim));
    const long long window  = cdna_geti_or(a, "window", 0);
    const long long wright  = cdna_geti_or(a, "window_right", 0);
    const long long block_s = cdna_geti_or(a, "block", 0);
    const long long cdiv    = cdna_geti_or(a, "cu_div", 1);
    if (window < 0 || wright < 0 || block_s < 0 || cdiv <= 0 ||
        (wright > 0 && (window == 0 || causal)))
        return CDNA_NO(RAD_E_SHAPE);

    const int qg_tiles = (int)((msl * gqa + kSubWaves - 1) / kSubWaves);
    const dim3 grid((unsigned)qg_tiles, (unsigned)hk, (unsigned)num_seqs), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

#define LAUNCH_DENSE(HDPV)                                                                        \
    CDNA_KLAUNCH(CDNA_KNAME((attn_dense_kernel<HDPV>)), grid, block, s,                           \
                 (const uint16_t*)cdna_p(Q), (const uint16_t*)cdna_p(K),                          \
                 (const uint16_t*)cdna_p(V), (const int32_t*)cdna_p(CU),                          \
                 (uint16_t*)cdna_p(O), (int)head_dim, (int)nh, (int)hk, (int)gqa,                 \
                 q_ld, k_ld, v_ld, o_ld, scale, (int)causal, (int)window,                         \
                 (int)wright, (int)block_s, (int)cdiv)
    if      (head_dim <= 128) LAUNCH_DENSE(128);
    else if (head_dim <= 256) LAUNCH_DENSE(256);
    else if (head_dim <= 512) LAUNCH_DENSE(512);
    else if (head_dim <= 768) LAUNCH_DENSE(768);
    else                      LAUNCH_DENSE(1152);
#undef LAUNCH_DENSE
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

#define CDNA_WIN_DEF(hd, gqa)                                                                  \
    extern "C" int cdna_rad_attn_win_h##hd##_gqa##gqa(const RadArgs* a, RadStream s)           \
    { return launch_attn_paged<hd, gqa>(a, s, false, false); }                                 \
    extern "C" int cdna_rad_attn_qrow_h##hd##_gqa##gqa(const RadArgs* a, RadStream s)          \
    { return launch_attn_paged<hd, gqa>(a, s, true, false); }                                  \
    extern "C" int cdna_rad_attn_ahead_h##hd##_gqa##gqa(const RadArgs* a, RadStream s)         \
    { return launch_attn_paged<hd, gqa>(a, s, false, true); }                                  \
    extern "C" int cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa(const RadArgs* a, RadStream s)    \
    { return launch_attn_paged<hd, gqa>(a, s, true, true); }                                   \
    extern "C" int64_t cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch(const RadArgs* a)          \
    { return attn_scratch_bytes<hd, gqa>(a); }

CDNA_WIN_DEF(128, 1)
CDNA_WIN_DEF(128, 2)
CDNA_WIN_DEF(128, 4)
CDNA_WIN_DEF(128, 8)
CDNA_WIN_DEF(128, 6)
CDNA_WIN_DEF(128, 12)
CDNA_WIN_DEF(128, 16)
CDNA_WIN_DEF(256, 1)
CDNA_WIN_DEF(256, 2)
CDNA_WIN_DEF(256, 4)
CDNA_WIN_DEF(256, 8)
CDNA_WIN_DEF(256, 6)
CDNA_WIN_DEF(256, 12)
CDNA_WIN_DEF(256, 16)
CDNA_WIN_DEF(512, 1)
CDNA_WIN_DEF(512, 2)
CDNA_WIN_DEF(512, 4)
CDNA_WIN_DEF(512, 8)
CDNA_WIN_DEF(512, 16)

#undef CDNA_WIN_DEF

/* attn_paged_rel (Inkling 2): q kv_cache block_table seqused [k_descale] [v_descale] [cu_seqlens]
 * r rel_proj sink out, through attn_paged_kernel's REL form at every height. */
extern "C" int cdna_rad_attn_paged_rel_h128_gqa3(const RadArgs* a, RadStream s)
{ return launch_attn_paged<128, 3>(a, s, true, false, true); }
extern "C" int64_t cdna_rad_attn_paged_rel_h128_gqa3_scratch(const RadArgs* a)
{ return attn_scratch_bytes<128, 3>(a); }
