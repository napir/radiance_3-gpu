#ifndef R2D_GEMM_IQR_IMPL_H
#define R2D_GEMM_IQR_IMPL_H

#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_fp8_wmma.h"
#include "r2d_fwht.h"
#include "r2d_iqr.h"
#include "r2d_iqr_dec.h"
#include "r2d_plugin.h"   /* r2d_rad_gated_had_quant_i8g, the gated form's second launch */
#include "r2d_q8.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>


namespace r2d_iqr_impl {

using namespace r2d_fp8;
using namespace r2d_iqr;
using namespace r2d_iqr_dev;

constexpr uint32_t kWave = 32, kBlock = 128, kFK = 256;
constexpr int kIqrNoMatch = 1;

constexpr uint32_t kIqrMultiMax = 5;
struct IqrMultiSlices {
    Ctx           c[kIqrMultiMax];
    const int8_t* x[kIqrMultiMax];
    const float*  xs[kIqrMultiMax];
    uint16_t*     y[kIqrMultiMax];
    uint32_t      N[kIqrMultiMax], x_ld[kIqrMultiMax], xs_ld[kIqrMultiMax], end[kIqrMultiMax];
    int8_t*       w[kIqrMultiMax];
    uint32_t*     wflag[kIqrMultiMax];
    uint32_t      end_tiles[kIqrMultiMax];
    uint32_t      n;
};

static inline uint32_t iqr_pf_sk(uint32_t M, uint32_t ns, uint32_t nkb) {
    const uint32_t base_blocks = (ns / 128u) * ((M + 63u) / 64u);
    if (base_blocks >= 48u || nkb < 4u) return 1u;
    uint32_t sk = (64u + base_blocks - 1u) / base_blocks;
    if (sk > 8u) sk = 8u;
    if (sk > nkb / 2u) sk = nkb / 2u;
    return sk < 2u ? 1u : sk;
}

struct Operands {
    const RadTensor *a, *as, *b, *bs, *y;
    void* scratch;
    long long scratch_bytes;
    void* instance;
    long long M, N, K, nkb, a_ld, sa_ld;
    long long w_rows, w_row;
    uint32_t word;
    bool chain;   /* the chained forms (r2d_chain.h): the engine resolved the row with chain = 1 */
};

struct IqrWCacheKey {
    const void* w;
    const void* s;
    uint32_t N, K, word, wN, wrow;
    bool operator==(const IqrWCacheKey& o) const {
        return w == o.w && s == o.s && N == o.N && K == o.K && word == o.word &&
               wN == o.wN && wrow == o.wrow;
    }
};

struct IqrWCacheHash {
    size_t operator()(const IqrWCacheKey& k) const {
        size_t h = std::hash<const void*>{}(k.w);
        h ^= std::hash<const void*>{}(k.s) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.N * 1315423911ULL ^ ((size_t)k.K << 16) ^ k.word;
        h ^= (size_t)k.wN * 2654435761ULL ^ ((size_t)k.wrow << 7);
        return h;
    }
};

/* Static-weight lifetime invariant: IqrWCacheKey keys only on raw {w, s, N, K, word, wN, wrow} pointers
 * without a content/generation token. Entries live until r2d_fini_iqr_wcache, so weight buffers
 * must remain immutable and un-reallocated for the op instance lifetime (or set RADIANCE_IQR_W_CACHE=0). */
struct IqrWCacheEntry {
    int dev;
    int8_t* ptr;
    uint32_t* done_flag;
    size_t bytes;
    void* first_stream;
    bool host_synced;
};

struct IqrWCacheInst {
    std::mutex mu;
    int rank = -1;
    std::unordered_map<IqrWCacheKey, IqrWCacheEntry, IqrWCacheHash> map;
};

inline bool iqr_wcache_enabled() {
    const char* e = std::getenv("RADIANCE_IQR_W_CACHE");
    return !(e && e[0] == '0');
}

struct IqrWSlot {
    int8_t* ptr = nullptr;
    uint32_t* flag = nullptr;
    IqrWCacheInst* inst = nullptr;
    IqrWCacheKey key{};
    IqrWCacheEntry pending{};
    bool cache_miss = false;
    std::unique_lock<std::mutex> lk;
};

/* Find or allocate this weight's decoded int8 plane in the cross-step cache.
 * On a cache miss, holds `out.lk` until the caller commits or frees `out.pending` after emit. */
inline IqrWSlot iqr_wcache_get_locked(IqrWCacheInst* inst, std::unique_lock<std::mutex>* held_lk,
                                       const Ctx& c, RadStream stream, uint32_t N, long long K,
                                       uint32_t word) {
    IqrWSlot out{};
    if (!inst || !iqr_wcache_enabled()) return out;
    const IqrWCacheKey key{ c.W, c.S, N, (uint32_t)K, word, c.N, c.w_row };
    auto it = inst->map.find(key);
    if (it != inst->map.end()) {
        bool sync_ok = true;
        if (!it->second.host_synced && it->second.first_stream != (void*)stream) {
            if (hipDeviceSynchronize() == hipSuccess)
                it->second.host_synced = true;
            else
                sync_ok = false;
        }
        if (sync_ok) {
            out.ptr = it->second.ptr;
            out.flag = it->second.done_flag;
        }
        return out;
    }
    const size_t w_bytes_aligned = align256((size_t)N * (size_t)K);
    const size_t alloc_bytes = w_bytes_aligned + 256;
    int prev_dev = 0;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    const int target_dev = (inst->rank >= 0) ? inst->rank : prev_dev;
    if (target_dev != prev_dev && hipSetDevice(target_dev) != hipSuccess) return out;
    size_t free_b = 0, tot_b = 0;
    if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess &&
        free_b >= alloc_bytes + (1536ull << 20)) {
        int8_t* ptr = nullptr;
        if (hipMalloc((void**)&ptr, alloc_bytes) == hipSuccess && ptr) {
            uint32_t* dflag = (uint32_t*)(ptr + w_bytes_aligned);
            /* Init on the null stream + sync so it is ordered before `stream`
             * without inserting a one-time memset into `stream`'s AQL tape. */
            if (hipMemset(dflag, 0, 8) == hipSuccess &&
                hipDeviceSynchronize() == hipSuccess) {
                out.ptr = ptr;
                out.flag = dflag;
                out.inst = inst;
                out.key = key;
                out.pending = IqrWCacheEntry{
                    target_dev, ptr, dflag, alloc_bytes, (void*)stream, false };
                out.cache_miss = true;
                if (held_lk) out.lk = std::move(*held_lk);
            } else {
                (void)hipFree(ptr);
            }
        }
    }
    if (have_prev && target_dev != prev_dev) (void)hipSetDevice(prev_dev);
    return out;
}

inline IqrWSlot iqr_wcache_get(void* instance, const Ctx& c, RadStream stream,
                               uint32_t N, long long K, uint32_t word) {
    if (!instance || !iqr_wcache_enabled()) return IqrWSlot{};
    auto* inst = static_cast<IqrWCacheInst*>(instance);
    std::unique_lock<std::mutex> lk(inst->mu);
    return iqr_wcache_get_locked(inst, &lk, c, stream, N, K, word);
}

inline void iqr_wcache_finish_locked(IqrWSlot& slot, int rc) {
    if (!slot.cache_miss) return;
    if (rc == RAD_OK) {
        slot.inst->map.emplace(slot.key, slot.pending);
    } else {
        int prev_dev = 0;
        const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
        if (slot.pending.dev != prev_dev) (void)hipSetDevice(slot.pending.dev);
        (void)hipFree(slot.pending.ptr);
        if (have_prev && slot.pending.dev != prev_dev) (void)hipSetDevice(prev_dev);
    }
    slot.cache_miss = false;
}

inline void iqr_wcache_finish(IqrWSlot& slot, int rc) {
    if (!slot.cache_miss) return;
    iqr_wcache_finish_locked(slot, rc);
    slot.lk.unlock();
}
inline int operands(const RadArgs* a, Operands* g) {
    g->a = r2d_opt(a, 0);
    g->as = r2d_opt(a, 1);
    g->b = r2d_opt(a, 2);
    g->bs = r2d_opt(a, 3);
    g->y = r2d_opt(a, 4);
    g->scratch = a->scratch;
    g->scratch_bytes = a->scratch_bytes;
    g->instance = a->instance;
    g->chain = r2d_geti_or(a, "chain", 0) != 0;   /* used at decode heights (launch_form) */
    if (!g->a || !g->as || !g->b || !g->bs || !g->y) return R2D_NO(RAD_E_INVAL);
    if (!is_weight_dtype(g->b->dtype) || !is_scale_dtype(g->bs->dtype)) return R2D_NO(RAD_E_DTYPE);
    g->word = g->b->dtype & kWordMask;
    if ((g->bs->dtype & kWordMask) != g->word) return R2D_NO(RAD_E_DTYPE);
    if (g->a->dtype != RAD_I8 || g->as->dtype != RAD_F32 || g->y->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    if (g->b->rank != 2 || g->y->rank < 2 || g->a->rank < 2 || g->as->rank != 2)
        return R2D_NO(RAD_E_SHAPE);
    g->M = g->y->shape[0];
    if (g->M < 1 || r2d_numel(g->y) % g->M) return R2D_NO(RAD_E_SHAPE);
    g->N = r2d_numel(g->y) / g->M;
    g->K = g->b->shape[1];
    g->w_row = r2d_geti_or(a, "w_row", 0);
    g->w_rows = r2d_geti_or(a, "w_rows", 0);
    if (g->w_rows <= 0) g->w_rows = g->N;
    if (g->w_rows < g->N || g->w_row < 0 || g->w_row + g->N > g->w_rows)
        return R2D_NO(RAD_E_SHAPE);
    if (g->b->shape[0] != g->w_rows || g->N % 16 || g->K % kFK) return R2D_NO(RAD_E_SHAPE);
    g->nkb = g->K / kBlock;
    if (g->a->shape[0] != g->M || r2d_numel(g->a) != g->M * g->K) return R2D_NO(RAD_E_SHAPE);
    if (g->as->shape[0] != g->M || g->as->shape[1] != g->nkb) return R2D_NO(RAD_E_SHAPE);
    g->a_ld = r2d_row_pitch(g->a);
    g->sa_ld = r2d_row_pitch(g->as);
    if (g->a_ld < 0 || g->sa_ld < 0 || r2d_row_pitch(g->y) != g->N) return R2D_NO(RAD_E_STRIDE);
    if (!r2d_aligned(g->a->data, 16) || !r2d_aligned(g->b->data, 256)) return R2D_NO(RAD_E_ALIGN);
    if (g->a_ld % 16) return R2D_NO(RAD_E_ALIGN);   /* the B fragment's 16-byte reads */
    const Form f = form(g->word);
    if ((g->w_rows != g->N || g->w_row != 0) && !is_trellis(f.kind))
        return R2D_NO(RAD_E_SHAPE);
    if (is_trellis(f.kind) && (g->w_rows % ((long long)1 << f.lrun) || g->w_row % 16))
        return R2D_NO(RAD_E_SHAPE);
    return RAD_OK;
}

inline Ctx ctx_of(const Operands& g) {
    Ctx c{};
    c.W = (const uint8_t*)g.b->data;
    c.S = (const uint8_t*)g.bs->data;
    c.N = (uint32_t)g.w_rows;
    c.nkb = (uint32_t)g.nkb;
    c.w_row = (uint32_t)g.w_row;
    const Form f = form(g.word);
    c.run_tiles = is_trellis(f.kind) ? (1u << f.lrun) / 16u : 1u;
    return c;
}


struct GatedOut {
    uint8_t* q = nullptr;
    float* sc = nullptr;
    uint16_t* yb = nullptr;
    uint32_t yb_ld = 0, q_ld = 0, s_ld = 0;
};

#define R2D_IQR_FORMS_V1(X) R2D_IQR_V1_TABLE_FORMS(X)
#define R2D_IQR_FORMS_ROWF32_B23(X)                                                                \
    X(kTrellisMad, 2, 0, 16, 0, kRowF32) X(kTrellisMad, 3, 0, 16, 0, kRowF32)                     \
    X(kTrellisMad, 2, 0, 15, 0, kRowF32)
#define R2D_IQR_FORMS_ROWF32_B45(X)                                                                \
    X(kTrellisMad, 4, 0, 16, 0, kRowF32) X(kTrellisMad, 5, 0, 16, 0, kRowF32)
#define R2D_IQR_FORMS_ROWF32_B67(X)                                                                \
    X(kTrellisMad, 6, 0, 16, 0, kRowF32) X(kTrellisMad, 7, 0, 16, 0, kRowF32)
#define R2D_IQR_FORMS_BF16_B45(X)                                                                  \
    X(kTrellisMad, 4, 0, 16, 0, kBf16) X(kTrellisMad, 5, 0, 16, 0, kBf16)
#define R2D_IQR_FORMS_BF16_B67(X)                                                                  \
    X(kTrellisMad, 6, 0, 16, 0, kBf16) X(kTrellisMad, 7, 0, 16, 0, kBf16)

#define R2D_IQR_COUNT_FORM(...) + 1
static_assert(
    (0 R2D_IQR_FORMS_V1(R2D_IQR_COUNT_FORM)
       R2D_IQR_FORMS_ROWF32_B23(R2D_IQR_COUNT_FORM)
       R2D_IQR_FORMS_ROWF32_B45(R2D_IQR_COUNT_FORM)
       R2D_IQR_FORMS_ROWF32_B67(R2D_IQR_COUNT_FORM)
       R2D_IQR_FORMS_BF16_B45(R2D_IQR_COUNT_FORM)
       R2D_IQR_FORMS_BF16_B67(R2D_IQR_COUNT_FORM)) == (0 R2D_IQR_FORMS(R2D_IQR_COUNT_FORM)),
    "split IQR form groups must partition R2D_IQR_FORMS");
#undef R2D_IQR_COUNT_FORM

__attribute__((visibility("hidden"))) int launch_v1(uint32_t kw, const Operands& g, RadStream stream, const GatedOut* gout, bool* fused_done);
__attribute__((visibility("hidden"))) int launch_multi_v1(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M, bool chain, RadStream stream);
__attribute__((visibility("hidden"))) int launch_rowf32_b23(uint32_t kw, const Operands& g, RadStream stream, const GatedOut* gout, bool* fused_done);
__attribute__((visibility("hidden"))) int launch_multi_rowf32_b23(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M, bool chain, RadStream stream);
__attribute__((visibility("hidden"))) int launch_rowf32_b45(uint32_t kw, const Operands& g, RadStream stream, const GatedOut* gout, bool* fused_done);
__attribute__((visibility("hidden"))) int launch_multi_rowf32_b45(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M, bool chain, RadStream stream);
__attribute__((visibility("hidden"))) int launch_rowf32_b67(uint32_t kw, const Operands& g, RadStream stream, const GatedOut* gout, bool* fused_done);
__attribute__((visibility("hidden"))) int launch_multi_rowf32_b67(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M, bool chain, RadStream stream);
__attribute__((visibility("hidden"))) int launch_bf16_b45(uint32_t kw, const Operands& g, RadStream stream, const GatedOut* gout, bool* fused_done);
__attribute__((visibility("hidden"))) int launch_multi_bf16_b45(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M, bool chain, RadStream stream);
__attribute__((visibility("hidden"))) int launch_bf16_b67(uint32_t kw, const Operands& g, RadStream stream, const GatedOut* gout, bool* fused_done);
__attribute__((visibility("hidden"))) int launch_multi_bf16_b67(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M, bool chain, RadStream stream);

}  // namespace r2d_iqr_impl

#ifndef R2D_IQR_HOST_ONLY

namespace {

using namespace r2d_iqr_impl;

typedef int v4i_t __attribute__((ext_vector_type(4)));
typedef int v8i_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));

/* The biased fold under one scale a row (libr4d's r4d_gemm_8a8_prefill.h): a unit's int32 sums
 * start at 0x4B400000, so a slot read as an f32 is 12582912 plus its sum and one fma folds it;
 * 12582912 times the folded factors leaves every kRbFlush units and at the store. */
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;
constexpr uint32_t kRbFlush = 8;

__device__ __forceinline__ float pick(bool c, float x, float y) { return c ? x : y; }
__device__ __forceinline__ int iqr_sdot4_init(int a, int b, int add) {
    int d;
    asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "s"(add));
    return d;
}
/* Sixteen values a lane, each summed over the wave (libr4d's red16): lane l ends with the wave's
 * sum of value red16_row(l). */
__device__ __forceinline__ float red16(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 1u, l2 = lane & 2u, l4 = lane & 4u, l8 = lane & 8u;
    float b[8], c[4], d[2];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = r2d_dpp_xor_add<0x161>(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r2d_dpp_xor_add<0x162>(pick(l1, a[8 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r2d_dpp_xor_add<0x164>(pick(l2, b[4 + j], b[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r2d_dpp_xor_add<0x168>(pick(l4, c[2 + j], c[j]));
    const float v = pick(l8, d[1], d[0]);
    return v + r2d_xor_lane<16>(v);
}
__device__ __forceinline__ uint32_t red16_row(uint32_t lane) {
    return (lane & 1u) << 3 | (lane & 2u) << 1 | (lane & 4u) >> 1 | (lane & 8u) >> 3;
}

/* ---- the GEMV: one token, or two at 2 and 3 bits (libr4d's iqr_gemv_kernel, its computed
 * trellis under one f32 scale a row: each value's masked hash dotted with its column's activation
 * byte in every byte lane sums the value's bytes and multiplies in one instruction). */
template <class F, uint32_t MT, uint32_t KW>
__device__ __forceinline__
void iqr_gemv_body(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                   uint16_t* __restrict__ Y, uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                   uint32_t rt) {
    using D = Dec<F, true>;
    static_assert((D::MAD || F::KIND == kTable) && F::LRB == 0 &&
                      (F::SC == kRowF32 || F::SC == kBf16),
                  "computed trellis or IQR-V1 table under a row scale or bf16 per-(row,128) scale");
    constexpr bool ROWF = F::SC == kRowF32;
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    __shared__ float s_red[KW][16 * MT];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    Ctx c = c0;
    if constexpr (!D::MAD) {
        c.tab = s_tab;
        D::stage(s_tab, c, tid, KW * kWave);
        __syncthreads();
    }
    const uint32_t wrt = rt + (c.w_row >> 4);

    float acc[16][MT];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = 0.0f;
    float fsum[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) fsum[m] = 0.0f;
    uint32_t nflush = 0;

    uint32_t A_c = 0u, Bc = 0u, m3f = 0u;
    const float R2D_IQR_GADDR* cf_ptr = nullptr;
    if constexpr (D::MAD) {
        constexpr Form ff{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
        const uint32_t R2D_IQR_GADDR* ab = r2d_gptr<uint32_t>(c.W + aux_off(ff, c.N, (int64_t)c.nkb * 128));
        A_c = (uint32_t)__builtin_amdgcn_readfirstlane(ab[0]);
        Bc  = (uint32_t)__builtin_amdgcn_readfirstlane(ab[1]);
        m3f = r2d_mask_3f();
        if constexpr (ROWF)
            cf_ptr = r2d_gptr<float>(c.S + cf_off(ff, c.N, (int64_t)c.nkb * 128));
    }

    const uint32_t rp = D::TR ? D::prev_tile(c, wrt) : 0u;
    typename D::Raw cur = D::fetch_rp(c, wrt, rp, wave, lane, wave < c.nkb), nxt;
    uint32_t xc[MT], xn[MT];
    float as_cur[MT], as_nxt[MT];
    float fs_cur = 0.0f, fs_nxt = 0.0f;
    if (wave < c.nkb) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            xc[m] = *r2d_gptr<uint32_t>(X + (size_t)m * x_ld + wave * kBlock + 4u * lane);
            as_cur[m] = r2d_gptr<float>(XS)[(size_t)m * xs_ld + wave];
        }
        if constexpr (D::MAD && ROWF) fs_cur = cf_ptr[wave];
    }
    for (uint32_t kb = wave; kb < c.nkb; kb += KW) {
        if (kb + KW < c.nkb) {
            nxt = D::fetch_rp(c, wrt, rp, kb + KW, lane, true);
            const uint32_t kb_n = (uint32_t)__builtin_amdgcn_readfirstlane(kb + KW);
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                xn[m] = *r2d_gptr<uint32_t>(X + (size_t)m * x_ld + kb_n * kBlock + 4u * lane);
                as_nxt[m] = r2d_gptr<float>(XS)[(size_t)m * xs_ld + kb_n];
            }
            if constexpr (D::MAD && ROWF) fs_nxt = cf_ptr[kb_n];
        }
        if constexpr (!D::MAD) {
            uint32_t w[16];
            D::rows(cur, c, 1.0f, w);
            const uint16_t* sp = (const uint16_t*)c.S + ((size_t)wrt * c.nkb + kb) * 16u;
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                const float asm_ = as_cur[m];
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) {
                    const int d = __builtin_amdgcn_sdot4((int)w[q], (int)xc[m], 0, false);
                    acc[q][m] = fmaf((float)d, bscale(sp[q]) * asm_, acc[q][m]);
                }
            }
        } else {
        uint32_t cw[4][D::NW], mw[4][D::NW];
        D::columns(cur, cw);
        D::mids(cw, mw);
        if constexpr (!ROWF) {
            /* A bf16 scale a (row, 128) (libr4d's UNS form): each row's sum folded with its own
             * scale, the activation's bias sum taken off in the dot. */
            const uint16_t* sp = (const uint16_t*)c.S + ((size_t)wrt * c.nkb + kb) * 16u;
            uint32_t xs[MT][4];
            int xsum[MT];
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e) xs[m][e] = __builtin_amdgcn_perm(0u, xc[m], e * 0x01010101u);
                xsum[m] = r2d_sudot4<true, false>((int)xc[m], 0x7E7E7E7E, 0);
            }
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) {
                const uint32_t row = 15u - q;
                const float wsq = bscale(sp[row]);
                uint32_t h[4];
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e)
                    h[e] = r2d_mad_u24_ss(D::state(cw, mw, q, e), A_c, Bc) & m3f;
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
                    int d = r2d_sdot4_3op((int)h[0], (int)xs[m][0], -xsum[m]);
#pragma unroll
                    for (uint32_t e = 1; e < 4; ++e)
                        d = r2d_sdot4_u7((int)h[e], (int)xs[m][e], d);
                    acc[row][m] = fmaf((float)d, wsq * as_cur[m], acc[row][m]);
                }
            }
        } else {
        uint32_t xs[MT][4];
        float s[MT];
        int b0[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) xs[m][e] = __builtin_amdgcn_perm(0u, xc[m], e * 0x01010101u);
            s[m] = fs_cur * as_cur[m];
            fsum[m] += s[m];
            b0[m] = kRbBias - r2d_sudot4<true, false>((int)xc[m], 0x7E7E7E7E, 0);
        }
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) {
            const uint32_t row = 15u - q;
            uint32_t h[4];
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e)
                h[e] = r2d_mad_u24_ss(D::state(cw, mw, q, e), A_c, Bc) & m3f;
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                int d = r2d_sdot4_3op((int)h[0], (int)xs[m][0], b0[m]);
#pragma unroll
                for (uint32_t e = 1; e < 4; ++e)
                    d = r2d_sdot4_u7((int)h[e], (int)xs[m][e], d);
                acc[row][m] = fmaf(__int_as_float(d), s[m], acc[row][m]);
            }
        }
        if (++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) acc[q][m] = fmaf(-kRbBiasF, fsum[m], acc[q][m]);
                fsum[m] = 0.0f;
            }
            nflush = 0;
        }
        }
        }
        cur = nxt;
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            xc[m] = xn[m];
            as_cur[m] = as_nxt[m];
        }
        if constexpr (D::MAD && ROWF) fs_cur = fs_nxt;
    }
    float rv[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float a16[16];
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) a16[q] = fmaf(-kRbBiasF, fsum[m], acc[q][m]);
        rv[m] = red16(a16, lane);
    }
    if (lane < 16u) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) s_red[wave][lane * MT + m] = rv[m];
    }
    __syncthreads();
    if (tid < 16u * MT) {
        const uint32_t q = red16_row(tid / MT), m = tid % MT;
        float v = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < KW; ++w) v += s_red[w][tid];
        v *= row_scale<F>(c, rt * 16u + q);
        Y[(size_t)m * N + rt * 16u + q] = f32_to_bf16(v);
    }
}

template <class F, uint32_t MT, uint32_t KW, class CH>
__global__ __launch_bounds__(KW * kWave)
void iqr_gemv_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                     uint16_t* __restrict__ Y, uint32_t N, uint32_t x_ld, uint32_t xs_ld) {
    if (CH::on) r2d_chain_wait();
    iqr_gemv_body<F, MT, KW>(c0, X, XS, Y, N, x_ld, xs_ld, blockIdx.x);
    if (CH::on) r2d_chain_done();
}

template <class F, uint32_t MT, uint32_t KW, class CH>
__global__ __launch_bounds__(KW * kWave)
void iqr_gemv_multi_kernel(IqrMultiSlices S) {
    if (CH::on) r2d_chain_wait();
    const uint32_t b = blockIdx.x;
    uint32_t s = 0, beg = 0;
    while (s + 1u < S.n && b >= S.end[s]) beg = S.end[s++];
    iqr_gemv_body<F, MT, KW>(S.c[s], S.x[s], S.xs[s], S.y[s], S.N[s], S.x_ld[s], S.xs_ld[s],
                             b - beg);
    if (CH::on) r2d_chain_done();
}

/* ---- the token tiles: a block a 16-row weight tile and up to four 16-token tiles (grid.y the
 * groups of 64 tokens), its KW waves across K. */
template <class F, uint32_t KW, uint32_t NT, class CH>
__global__ __launch_bounds__(KW * kWave)
void iqr_tile_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                     uint16_t* __restrict__ Y, uint32_t N, uint32_t M, uint32_t x_ld,
                     uint32_t xs_ld) {
    if (CH::on) r2d_chain_wait();
    using D = Dec<F>;
    static_assert((D::MAD || F::KIND == kTable) && F::LRB == 0 &&
                      (F::SC == kRowF32 || F::SC == kBf16),
                  "computed trellis or IQR-V1 table under a row scale or bf16 per-(row,128) scale");
    /* Under one f32 scale a row a unit's sums start biased and one fma folds them (BIAS); a bf16
     * scale a (row, 128) folds each converted sum with its row's scale. */
    constexpr bool BIAS = F::SC == kRowF32;
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    __shared__ union {
        __attribute__((aligned(16))) uint8_t tr[KW * kTrBytes];
        __attribute__((aligned(16))) float   red[KW][NT][8u * kWave];
    } s_u;
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    Ctx c = c0;
    if constexpr (!D::MAD) {
        c.tab = s_tab;
        D::stage(s_tab, c, tid, KW * kWave);
        __syncthreads();
    }
    uint8_t* const tr = s_u.tr + wave * kTrBytes;
    const uint32_t rt = blockIdx.x, row0 = rt * 16u;
    const uint32_t wrt = rt + (c.w_row >> 4);
    const uint32_t m0 = blockIdx.y * 16u * NT;
    const uint32_t mg = M - m0 < 16u * NT ? M - m0 : 16u * NT;
    /* Token tile j is the group's tokens 16 j .. 16 j + 15; native non-DPP sdot4 over 8x4
     * (2 weight rows lr, lr + 8 x 4 tokens lc*4 + q per lane). */
    const uint32_t lr = lane & 7u, lc = lane >> 3;
    uint32_t tok[NT][4];
    const int8_t* xrow[NT][4];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const uint32_t tj = j * 16u + lc * 4u + q;
            tok[j][q] = m0 + (tj < mg ? tj : mg - 1u);
            xrow[j][q] = X + (size_t)tok[j][q] * x_ld;
        }
    }
    float out[NT][2][4];
    float corr[NT][4];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            out[j][0][q] = 0.0f;
            out[j][1][q] = 0.0f;
            corr[j][q] = 0.0f;
        }
    }
    uint32_t A_c = 0u, Bc = 0u;
    if constexpr (D::TR && D::MAD) {
        constexpr Form ff{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
        const uint32_t R2D_IQR_GADDR* ab = r2d_gptr<uint32_t>(c.W + aux_off(ff, c.N, (int64_t)c.nkb * 128));
        A_c = (uint32_t)__builtin_amdgcn_readfirstlane(ab[0]);
        Bc  = (uint32_t)__builtin_amdgcn_readfirstlane(ab[1]);
    }
    const uint32_t rp = D::TR ? D::prev_tile(c, wrt) : 0u;
    uint32_t nflush = 0;
    typename D::Raw cur = D::fetch_rp(c, wrt, rp, wave, lane, wave < c.nkb), nxt;
    for (uint32_t kb = wave; kb < c.nkb; kb += KW) {
        if constexpr (NT > 1) {
            if (kb + KW < c.nkb) nxt = D::fetch_rp(c, wrt, rp, kb + KW, lane, true);
        }
        uint32_t w[16];
        D::rows_ab(cur, c, A_c, Bc, 1.0f, w);
        /* the unit through the wave's LDS tile: row q's four bytes of each lane, then each lane's
         * rows lr and lr + 8u sixteen bytes per k step */
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) *(uint32_t*)(tr + q * kTrPitch + 4u * lane) = w[q];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        const uint8_t* const wr0 = tr + lr * kTrPitch;
        const uint8_t* const wr1 = tr + (lr + 8u) * kTrPitch;
        const float sbw = BIAS ? fold_f32<F>(c, row0, kb) : 0.0f;
        float wsr0 = 0.0f, wsr1 = 0.0f; /* !BIAS: the lane's two rows' (row, block) scales */
        if constexpr (!BIAS) {
            wsr0 = fold_f32<F>(c, row0 + lr, kb);
            wsr1 = fold_f32<F>(c, row0 + lr + 8u, kb);
        }
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            if (j * 16u < mg) {
                int raw[2][4];
                if constexpr (NT > 1) {
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        raw[0][q] = BIAS ? kRbBias : 0;
                        raw[1][q] = BIAS ? kRbBias : 0;
                    }
                }
#pragma unroll
                for (uint32_t ks = 0; ks < 8u; ++ks) {
                    const uint4 w0 = *(const uint4*)(wr0 + ks * 16u);
                    const uint4 w1 = *(const uint4*)(wr1 + ks * 16u);
                    const uint32_t koff = kb * kBlock + ks * 16u;
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        const uint4 xv = *(const uint4*)(xrow[j][q] + koff);
                        if constexpr (NT == 1) {
                            if (ks == 0u) {
                                raw[0][q] = r2d_sdot4_3op((int)w0.x, (int)xv.x, BIAS ? kRbBias : 0);
                                raw[1][q] = r2d_sdot4_3op((int)w1.x, (int)xv.x, BIAS ? kRbBias : 0);
                            } else {
                                raw[0][q] = __builtin_amdgcn_sdot4((int)w0.x, (int)xv.x, raw[0][q], false);
                                raw[1][q] = __builtin_amdgcn_sdot4((int)w1.x, (int)xv.x, raw[1][q], false);
                            }
                        } else {
                            raw[0][q] = __builtin_amdgcn_sdot4((int)w0.x, (int)xv.x, raw[0][q], false);
                            raw[1][q] = __builtin_amdgcn_sdot4((int)w1.x, (int)xv.x, raw[1][q], false);
                        }
                        raw[0][q] = __builtin_amdgcn_sdot4((int)w0.y, (int)xv.y, raw[0][q], false);
                        raw[0][q] = __builtin_amdgcn_sdot4((int)w0.z, (int)xv.z, raw[0][q], false);
                        raw[0][q] = __builtin_amdgcn_sdot4((int)w0.w, (int)xv.w, raw[0][q], false);
                        raw[1][q] = __builtin_amdgcn_sdot4((int)w1.y, (int)xv.y, raw[1][q], false);
                        raw[1][q] = __builtin_amdgcn_sdot4((int)w1.z, (int)xv.z, raw[1][q], false);
                        raw[1][q] = __builtin_amdgcn_sdot4((int)w1.w, (int)xv.w, raw[1][q], false);
                    }
                }
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    const float as = XS[(size_t)tok[j][q] * xs_ld + kb];
                    if constexpr (BIAS) {
                        const float sb = sbw * as;
                        corr[j][q] += sb;
                        out[j][0][q] = __builtin_fmaf(__int_as_float(raw[0][q]), sb, out[j][0][q]);
                        out[j][1][q] = __builtin_fmaf(__int_as_float(raw[1][q]), sb, out[j][1][q]);
                    } else {
                        out[j][0][q] = __builtin_fmaf((float)raw[0][q], wsr0 * as, out[j][0][q]);
                        out[j][1][q] = __builtin_fmaf((float)raw[1][q], wsr1 * as, out[j][1][q]);
                    }
                }
            }
        }
        if constexpr (NT == 1) {
            if (kb + KW < c.nkb) nxt = D::fetch_rp(c, wrt, rp, kb + KW, lane, true);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        if (BIAS && ++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    out[j][0][q] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][0][q]);
                    out[j][1][q] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][1][q]);
                    corr[j][q] = 0.0f;
                }
            }
            nflush = 0;
        }
        cur = nxt;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            s_u.red[wave][j][q * kWave + lane] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][0][q]);
            s_u.red[wave][j][(4u + q) * kWave + lane] =
                __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][1][q]);
        }
    }
    __syncthreads();
    if (wave == 0) {
        const float rs0 = row_scale<F>(c, row0 + lr);
        const float rs1 = row_scale<F>(c, row0 + lr + 8u);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint32_t tj = j * 16u + lc * 4u + q;
                if (tj >= mg) continue;
                uint16_t* yr = Y + (size_t)(m0 + tj) * N + row0;
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < KW; ++w) {
                    a0 += s_u.red[w][j][q * kWave + lane];
                    a1 += s_u.red[w][j][(4u + q) * kWave + lane];
                }
                yr[lr] = f32_to_bf16(a0 * rs0);
                yr[lr + 8u] = f32_to_bf16(a1 * rs1);
            }
        }
    }
    if (CH::on) r2d_chain_done();
}

/* ---- Pass 1: decode all IQR weight units once into row-major int8 scratch [N, K] ------------- */
template <class F, class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void iqr_decode_to_i8_kernel(Ctx c, int8_t* __restrict__ W_out, uint32_t K, uint32_t nunits,
                             uint32_t rt0, uint32_t* __restrict__ done_flag = nullptr) {
    if constexpr (CH::on) r2d_chain_wait();
    if (done_flag) {
        __shared__ uint32_t s_done;
        if (threadIdx.x == 0u)
            s_done = __hip_atomic_load(done_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (s_done != 0u) {
            if constexpr (CH::on) r2d_chain_done();
            return;
        }
    }
    using D = Dec<F>;
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    __shared__ __attribute__((aligned(16))) uint32_t sP[8][32][4];
    if constexpr (!D::MAD) {
        c.tab = s_tab;
        D::stage(s_tab, c, threadIdx.x, 256u);
        __syncthreads();
    }
    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & (kWave - 1u);
    const bool sp_ok = D::MAD && (c.run_tiles == 8u) && ((rt0 & 7u) == 0u) &&
                       ((nunits / c.nkb) % 8u == 0u);
    if (sp_ok) {
        const uint32_t kb = blockIdx.x % c.nkb;
        const uint32_t rg = blockIdx.x / c.nkb;
        const uint32_t rt_local = rg * 8u + wave;
        const uint32_t rt = rt0 + rt_local;
        typename D::Raw raw{};
        D::fetch_d(c, rt, kb, lane, true, raw.d);
        *(r2d_u32x4*)&sP[wave][lane][0] = r2d_u32x4{ raw.d[D::pdw(0)], raw.d[D::pdw(1)],
                                                      raw.d[D::pdw(2)], raw.d[D::pdw(3)] };
        lds_barrier();
        const r2d_u32x4 pv = *(const r2d_u32x4*)&sP[(wave + 7u) & 7u][lane][0];
        raw.p[0] = pv[0]; raw.p[1] = pv[1]; raw.p[2] = pv[2]; raw.p[3] = pv[3];
        uint32_t w[16];
        D::rows(raw, c, 1.0f, w);
            const uint32_t kt = kb * 2u + (lane >> 4);
            const uint32_t col4 = lane & 15u;
            int8_t* dst = W_out + ((size_t)rt_local * (K >> 6) + kt) * 1024u + col4 * 4u;
#pragma unroll
            for (uint32_t q = 0; q < 16u; ++q) *(uint32_t*)(dst + (size_t)q * 64u) = w[q];
    } else {
        const uint32_t uid = blockIdx.x * 8u + wave;
        if (uid < nunits) {
            const uint32_t rt_local = uid / c.nkb, rt = rt0 + rt_local, kb = uid % c.nkb;
            const typename D::Raw raw = D::fetch(c, rt, kb, lane, true);
            uint32_t w[16];
            D::rows(raw, c, 1.0f, w);
            const uint32_t kt = kb * 2u + (lane >> 4);
            const uint32_t col4 = lane & 15u;
            int8_t* dst = W_out + ((size_t)rt_local * (K >> 6) + kt) * 1024u + col4 * 4u;
#pragma unroll
            for (uint32_t q = 0; q < 16u; ++q) *(uint32_t*)(dst + (size_t)q * 64u) = w[q];
        }
    }
    if (done_flag) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            if (__hip_atomic_fetch_add(done_flag + 1u, 1u, __ATOMIC_ACQ_REL,
                                       __HIP_MEMORY_SCOPE_AGENT) + 1u == gridDim.x) {
                __hip_atomic_store(done_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    if constexpr (CH::on) r2d_chain_done();
}

/* ---- Pass 2: full-rate non-DPP v_dot4c_i32_i8 prefill GEMM (64x128x64, 8 waves/SIMD) --------- */
typedef unsigned int iqr_v2u __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) const r2d_u32x4* iqr_g4u;
typedef __attribute__((address_space(1))) const iqr_v2u*  iqr_g2u;
typedef __attribute__((address_space(1))) iqr_v2u*        iqr_g2uw;


template <class F, bool SPLIT = false, class CH = R2dUnchained>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void iqr_pf_dot4_kernel(Ctx c, const int8_t* __restrict__ X, const float* __restrict__ XS,
                        const int8_t* __restrict__ W_i8, uint16_t* __restrict__ Y,
                        uint32_t M, uint32_t K, uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                        uint32_t n_off, float* __restrict__ partial = nullptr, uint32_t sk = 1u,
                        uint32_t ns = 0u) {
    if constexpr (CH::on) r2d_chain_wait();
    constexpr bool ROWF = F::SC == kRowF32;
    __shared__ __attribute__((aligned(16))) uint32_t sA[2][16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sW[2][16][128];
    __shared__ float sS[2][64];

    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t wm = wave >> 2, wn = wave & 3u;
    const uint32_t lm = lane >> 2, ln = lane & 3u;

    constexpr uint32_t kGroupM = 8u;
    const uint32_t per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * kGroupM, rr = lin % per;
    const uint32_t gm = min((uint32_t)gridDim.y - first, kGroupM);
    const uint32_t m0 = (first + (rr % gm)) * 64u;
    const uint32_t n0 = (rr / gm) * 128u;

    const uint32_t ks = SPLIT ? blockIdx.z : 0u;
    const uint32_t g0 = SPLIT ? ((ks * c.nkb) / sk) : 0u;
    const uint32_t g1 = SPLIT ? (((ks + 1u) * c.nkb) / sk) : c.nkb;
    const uint32_t kt0 = g0 * 2u, kt1 = g1 * 2u;

    const uint32_t ar = tid >> 2, ag = tid & 3u;
    const uint32_t agr = m0 + ar < M ? m0 + ar : M - 1u;
    const int8_t* ap = X + (size_t)agr * x_ld + ag * 16u + (size_t)g0 * 128u;
    const uint32_t asw_col = ar ^ (ag << 3);

    const uint32_t wc0 = tid, wr0 = wc0 >> 2, wg0 = wc0 & 3u;
    const uint32_t wc1 = tid + 256u, wr1 = wc1 >> 2, wg1 = wc1 & 3u;
    const uint32_t nkt = K >> 6;
    const uint32_t wt0 = wc0 >> 6, wo0 = (wc0 & 63u) * 16u;
    const uint32_t wt1 = wc1 >> 6, wo1 = (wc1 & 63u) * 16u;
    const int8_t* wp0 = W_i8 + ((size_t)((n0 >> 4) + wt0) * nkt + kt0) * 1024u + wo0;
    const int8_t* wp1 = W_i8 + ((size_t)((n0 >> 4) + wt1) * nkt + kt0) * 1024u + wo1;
    const uint32_t wsw_col0 = wr0 ^ (wg0 << 3), wsw_row0 = wg0 * 4u;
    const uint32_t wsw_col1 = wr1 ^ (wg1 << 3), wsw_row1 = wg1 * 4u;

    const float* sp = XS + (size_t)(tid < 64u ? (m0 + tid < M ? m0 + tid : M - 1u) : 0u) * xs_ld;
    const uint32_t ncol0 = n_off + n0 + wn * 32u + ln * 4u;
    const uint32_t ncol1 = ncol0 + 16u;
    const uint32_t wcol0 = c.w_row + ncol0;
    const uint32_t wcol1 = wcol0 + 16u;
    const uint16_t* wsp0 = ROWF ? nullptr
                                : ((const uint16_t*)c.S + ((size_t)(wcol0 >> 4) * c.nkb * 16u + ln * 4u));
    const uint16_t* wsp1 = ROWF ? nullptr : (wsp0 + (size_t)c.nkb * 16u);

    float acc[4][8];
    int tmp[4][8];
    float corr[4];
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        corr[im] = 0.0f;
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in] = 0.0f;
            tmp[im][in] = ROWF ? kRbBias : 0;
        }
    }

    r2d_u32x4 ra  = *(iqr_g4u)ap;
    r2d_u32x4 rw0 = *(iqr_g4u)wp0;
    r2d_u32x4 rw1 = *(iqr_g4u)wp1;
    float rs = (tid < 64u) ? sp[g0] : 0.0f;

    const uint32_t a_col0 = wm * 32u + lm * 4u;
    const uint32_t w_col0 = wn * 32u + ln * 4u;
    const uint32_t w_col1 = w_col0 + 16u;

    if (kt0 < kt1) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sA[0][ag * 4u + (uint32_t)t][asw_col] = ra[t];
            sW[0][wsw_row0 + (uint32_t)t][wsw_col0] = rw0[t];
            sW[0][wsw_row1 + (uint32_t)t][wsw_col1] = rw1[t];
        }
        if ((kt0 & 1u) == 0u && tid < 64u) sS[(kt0 >> 1) & 1u][tid] = rs;
        lds_barrier();
        if (kt0 + 1u < kt1) {
            ap  += 64;
            wp0 += 1024;
            wp1 += 1024;
            ra  = *(iqr_g4u)ap;
            rw0 = *(iqr_g4u)wp0;
            rw1 = *(iqr_g4u)wp1;
            if (((kt0 + 1u) & 1u) == 0u && tid < 64u) rs = sp[(kt0 + 1u) >> 1];
        }
    }

    uint32_t nflush = 0u;
    for (uint32_t kt = kt0; kt < kt1; ++kt) {
        const uint32_t buf = (kt - kt0) & 1u, nxt = buf ^ 1u;

        auto dot_half = [&](const r2d_u32x4& a4, const r2d_u32x4& w, int coff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[im][coff + in] = r2d_sdot4((int)a4[im], (int)w[in], tmp[im][coff + in]);
        };
#pragma unroll 1
        for (uint32_t kg = 0u; kg < 4u; ++kg) {
            const uint32_t sw = kg << 3;
            const uint32_t* pa  = &sA[buf][kg * 4u][a_col0 ^ sw];
            const uint32_t* pw0 = &sW[buf][kg * 4u][w_col0 ^ sw];
            const uint32_t* pw1 = &sW[buf][kg * 4u][w_col1 ^ sw];
#pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa  + t * 64u);
                const r2d_u32x4 w0 = *(const r2d_u32x4*)(pw0 + t * 128u);
                const r2d_u32x4 w1 = *(const r2d_u32x4*)(pw1 + t * 128u);
                dot_half(a4, w0, 0);
                dot_half(a4, w1, 4);
            }
        }

        if (kt & 1u) {
            const uint32_t g = kt >> 1;
            if constexpr (ROWF) {
                const float sbw = fold_f32<F>(c, 0u, g);
#pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const float sb = sbw * sS[g & 1u][a_col0 + (uint32_t)im];
                    corr[im] += sb;
#pragma unroll
                    for (int in = 0; in < 8; ++in) {
                        acc[im][in] = __builtin_fmaf(__int_as_float(tmp[im][in]), sb, acc[im][in]);
                        tmp[im][in] = kRbBias;
                    }
                }
                if (++nflush == kRbFlush) {
#pragma unroll
                    for (int im = 0; im < 4; ++im) {
#pragma unroll
                        for (int in = 0; in < 8; ++in)
                            acc[im][in] = __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]);
                        corr[im] = 0.0f;
                    }
                    nflush = 0u;
                }
            } else {
                const iqr_v2u rws0 = *(iqr_g2u)(wsp0 + (size_t)g * 16u);
                const iqr_v2u rws1 = *(iqr_g2u)(wsp1 + (size_t)g * 16u);
                const uint32_t rw_arr[4] = { rws0[0], rws0[1], rws1[0], rws1[1] };
#pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const float as = sS[g & 1u][a_col0 + (uint32_t)im];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float w_lo = __uint_as_float(rw_arr[p] << 16);
                        const float w_hi = __uint_as_float(rw_arr[p] & 0xFFFF0000u);
                        acc[im][2 * p]     = __builtin_fmaf((float)tmp[im][2 * p],     as * w_lo, acc[im][2 * p]);
                        acc[im][2 * p + 1] = __builtin_fmaf((float)tmp[im][2 * p + 1], as * w_hi, acc[im][2 * p + 1]);
                        tmp[im][2 * p] = 0;
                        tmp[im][2 * p + 1] = 0;
                    }
                }
            }
        }
        if (kt + 1u < kt1) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                sA[nxt][ag * 4u + (uint32_t)t][asw_col] = ra[t];
                sW[nxt][wsw_row0 + (uint32_t)t][wsw_col0] = rw0[t];
                sW[nxt][wsw_row1 + (uint32_t)t][wsw_col1] = rw1[t];
            }
            if (((kt + 1u) & 1u) == 0u && tid < 64u) sS[((kt + 1u) >> 1) & 1u][tid] = rs;
            lds_barrier();
            if (kt + 2u < kt1) {
                ap  += 64;
                wp0 += 1024;
                wp1 += 1024;
                ra  = *(iqr_g4u)ap;
                rw0 = *(iqr_g4u)wp0;
                rw1 = *(iqr_g4u)wp1;
                if (((kt + 2u) & 1u) == 0u && tid < 64u) rs = sp[(kt + 2u) >> 1];
            }
        }
    }

    const uint32_t mbase = m0 + wm * 32u + lm * 4u;
    if constexpr (SPLIT) {
        const uint32_t lc0 = n0 + wn * 32u + ln * 4u, lc1 = lc0 + 16u;
        for (int im = 0; im < 4; ++im) {
            const uint32_t m = mbase + (uint32_t)im;
            if (m < M) {
                float* pp = partial + (((size_t)ks * M + m) * ns);
                float v[8];
#pragma unroll
                for (int in = 0; in < 8; ++in)
                    v[in] = ROWF ? __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) : acc[im][in];
                *(float4*)(pp + lc0) = make_float4(v[0], v[1], v[2], v[3]);
                *(float4*)(pp + lc1) = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
        if constexpr (CH::on) r2d_chain_done();
        return;
    }

    float rsc[8];
    if constexpr (ROWF) {
        const float* rbase = (const float*)c.S;
        const r2d_u32x4 v0 = *(iqr_g4u)(rbase + wcol0);
        const r2d_u32x4 v1 = *(iqr_g4u)(rbase + wcol1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            rsc[k]     = __uint_as_float(v0[k]);
            rsc[k + 4] = __uint_as_float(v1[k]);
        }
    }

    if (m0 + wm * 32u + 32u <= M) {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            uint16_t* rp = Y + (size_t)(mbase + (uint32_t)im) * N;
            float v[8];
#pragma unroll
            for (int in = 0; in < 8; ++in)
                v[in] = ROWF ? __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) * rsc[in]
                             : acc[im][in];
            *(iqr_g2uw)(rp + ncol0) = iqr_v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
            *(iqr_g2uw)(rp + ncol1) = iqr_v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
        }
    } else {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            const uint32_t m = mbase + (uint32_t)im;
            if (m < M) {
                uint16_t* rp = Y + (size_t)m * N;
                float v[8];
#pragma unroll
                for (int in = 0; in < 8; ++in)
                    v[in] = ROWF ? __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) * rsc[in]
                                 : acc[im][in];
                *(iqr_g2uw)(rp + ncol0) = iqr_v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
                *(iqr_g2uw)(rp + ncol1) = iqr_v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
            }
        }
    }
    if constexpr (CH::on) r2d_chain_done();
}

template <class F>
__device__ __forceinline__ void iqr_pf_dot4_128_core(Ctx c, const int8_t* __restrict__ X,
                                                    const float* __restrict__ XS,
                                                    const int8_t* __restrict__ W_i8,
                                                    uint16_t* __restrict__ Y, uint32_t M, uint32_t K,
                                                    uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                                                    uint32_t n_off, uint32_t m0, uint32_t n0) {
    constexpr bool ROWF = F::SC == kRowF32;
    __shared__ __attribute__((aligned(16))) uint32_t sA[2][16][128];
    __shared__ __attribute__((aligned(16))) uint32_t sW[2][16][128];
    __shared__ float sS[2][128];

    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t wm = wave >> 2, wn = wave & 3u;
    const uint32_t lm = lane >> 2, ln = lane & 3u;


    const uint32_t kt1 = c.nkb * 2u;

    const uint32_t r0 = tid >> 2, r1 = r0 + 64u, ag = tid & 3u;
    const uint32_t agr0 = m0 + r0 < M ? m0 + r0 : M - 1u;
    const uint32_t agr1 = m0 + r1 < M ? m0 + r1 : M - 1u;
    const int8_t* ap0 = X + (size_t)agr0 * x_ld + ag * 16u;
    const int8_t* ap1 = X + (size_t)agr1 * x_ld + ag * 16u;
    const uint32_t nkt = K >> 6;
    const uint32_t wt0 = tid >> 6, wo0 = (tid & 63u) * 16u;
    const size_t wp_stride = (size_t)4u * nkt * 1024u;
    const int8_t* wp0 = W_i8 + (size_t)((n0 >> 4) + wt0) * nkt * 1024u + wo0;
    const uint32_t sw_col0 = r0 ^ (ag << 3), sw_col1 = r1 ^ (ag << 3), sw_row = ag * 4u;

    const float* sp = XS + (size_t)(tid < 128u ? (m0 + tid < M ? m0 + tid : M - 1u) : 0u) * xs_ld;
    const uint32_t ncol0 = n_off + n0 + wn * 32u + ln * 4u;
    const uint32_t ncol1 = ncol0 + 16u;
    const uint32_t wcol0 = c.w_row + ncol0;
    const uint32_t wcol1 = wcol0 + 16u;
    const uint16_t* wsp0 = ROWF ? nullptr
                                : ((const uint16_t*)c.S + ((size_t)(wcol0 >> 4) * c.nkb * 16u + ln * 4u));
    const uint16_t* wsp1 = ROWF ? nullptr : (wsp0 + (size_t)c.nkb * 16u);

    float acc[8][8];
    int tmp[8][8];
    float corr[8];
#pragma unroll
    for (int im = 0; im < 8; ++im) {
        corr[im] = 0.0f;
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in] = 0.0f;
            tmp[im][in] = ROWF ? kRbBias : 0;
        }
    }

    if (kt1 > 0u) {
        const r2d_u32x4 ra0 = *(iqr_g4u)ap0;
        const r2d_u32x4 ra1 = *(iqr_g4u)ap1;
        const r2d_u32x4 rw0 = *(iqr_g4u)wp0;
        const r2d_u32x4 rw1 = *(iqr_g4u)(wp0 + wp_stride);
        const float rs = (tid < 128u) ? sp[0] : 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sA[0][sw_row + (uint32_t)t][sw_col0] = ra0[t];
            sA[0][sw_row + (uint32_t)t][sw_col1] = ra1[t];
            sW[0][sw_row + (uint32_t)t][sw_col0] = rw0[t];
            sW[0][sw_row + (uint32_t)t][sw_col1] = rw1[t];
        }
        if (tid < 128u) sS[0][tid] = rs;
        lds_barrier();
    }

    const uint32_t a_col0 = wm * 64u + lm * 4u, a_col1 = a_col0 + 32u;
    const uint32_t w_col0 = wn * 32u + ln * 4u, w_col1 = w_col0 + 16u;
    uint32_t nflush = 0u;

    for (uint32_t kt = 0u; kt < kt1; ++kt) {
        const uint32_t buf = kt & 1u, nxt = buf ^ 1u;
        const bool has_next = (kt + 1u < kt1);
        r2d_u32x4 ra0{}, ra1{}, rw0{}, rw1{};
        float rs = 0.0f;
        if (has_next) {
            ap0 += 64; ap1 += 64; wp0 += 1024;
            ra0 = *(iqr_g4u)ap0;
            ra1 = *(iqr_g4u)ap1;
            rw0 = *(iqr_g4u)wp0;
            rw1 = *(iqr_g4u)(wp0 + wp_stride);
            if (((kt + 1u) & 1u) == 0u && tid < 128u) rs = sp[(kt + 1u) >> 1];
        }

        auto dot_4x4 = [&](const r2d_u32x4& a, const r2d_u32x4& w, int moff, int noff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[moff + im][noff + in] = r2d_sdot4((int)a[im], (int)w[in], tmp[moff + im][noff + in]);
        };
        auto dot_4x4_init = [&](const r2d_u32x4& a, const r2d_u32x4& w, int moff, int noff) {
            const int add = ROWF ? kRbBias : 0;
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[moff + im][noff + in] = iqr_sdot4_init((int)a[im], (int)w[in], add);
        };
#pragma unroll
        for (uint32_t kg = 0u; kg < 4u; ++kg) {
            const uint32_t sw = kg << 3;
            const uint32_t* pa0 = &sA[buf][kg * 4u][a_col0 ^ sw];
            const uint32_t* pa1 = &sA[buf][kg * 4u][a_col1 ^ sw];
            const uint32_t* pw0 = &sW[buf][kg * 4u][w_col0 ^ sw];
            const uint32_t* pw1 = &sW[buf][kg * 4u][w_col1 ^ sw];
#pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const r2d_u32x4 w0 = *(const r2d_u32x4*)(pw0 + t * 128u);
                const r2d_u32x4 w1 = *(const r2d_u32x4*)(pw1 + t * 128u);
                const r2d_u32x4 a0 = *(const r2d_u32x4*)(pa0 + t * 128u);
                const r2d_u32x4 a1 = *(const r2d_u32x4*)(pa1 + t * 128u);
                if (kg == 0u && t == 0u && (kt & 1u) == 0u) {
                    dot_4x4_init(a0, w0, 0, 0);
                    dot_4x4_init(a0, w1, 0, 4);
                    dot_4x4_init(a1, w0, 4, 0);
                    dot_4x4_init(a1, w1, 4, 4);
                } else {
                    dot_4x4(a0, w0, 0, 0);
                    dot_4x4(a0, w1, 0, 4);
                    dot_4x4(a1, w0, 4, 0);
                    dot_4x4(a1, w1, 4, 4);
                }
            }
        }

        if (kt & 1u) {
            const uint32_t g = kt >> 1;
            if constexpr (ROWF) {
                const float sbw = fold_f32<F>(c, 0u, g);
#pragma unroll
                for (int im = 0; im < 8; ++im) {
                    const uint32_t sidx = (im < 4) ? (a_col0 + (uint32_t)im) : (a_col1 + (uint32_t)(im - 4));
                    const float sb = sbw * sS[g & 1u][sidx];
                    corr[im] += sb;
#pragma unroll
                    for (int in = 0; in < 8; ++in) {
                        acc[im][in] = __builtin_fmaf(__int_as_float(tmp[im][in]), sb, acc[im][in]);

                    }
                }
                if (++nflush == kRbFlush) {
#pragma unroll
                    for (int im = 0; im < 8; ++im) {
#pragma unroll
                        for (int in = 0; in < 8; ++in)
                            acc[im][in] = __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]);
                        corr[im] = 0.0f;
                    }
                    nflush = 0u;
                }
            } else {
                const iqr_v2u rws0 = *(iqr_g2u)(wsp0 + (size_t)g * 16u);
                const iqr_v2u rws1 = *(iqr_g2u)(wsp1 + (size_t)g * 16u);
                const uint32_t rw_arr[4] = { rws0[0], rws0[1], rws1[0], rws1[1] };
#pragma unroll
                for (int im = 0; im < 8; ++im) {
                    const uint32_t sidx = (im < 4) ? (a_col0 + (uint32_t)im) : (a_col1 + (uint32_t)(im - 4));
                    const float as = sS[g & 1u][sidx];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float w_lo = __uint_as_float(rw_arr[p] << 16);
                        const float w_hi = __uint_as_float(rw_arr[p] & 0xFFFF0000u);
                        acc[im][2 * p]     = __builtin_fmaf((float)tmp[im][2 * p],     as * w_lo, acc[im][2 * p]);
                        acc[im][2 * p + 1] = __builtin_fmaf((float)tmp[im][2 * p + 1], as * w_hi, acc[im][2 * p + 1]);
                        tmp[im][2 * p] = 0;
                        tmp[im][2 * p + 1] = 0;
                    }
                }
            }
        }

        if (has_next) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                sA[nxt][sw_row + (uint32_t)t][sw_col0] = ra0[t];
                sA[nxt][sw_row + (uint32_t)t][sw_col1] = ra1[t];
                sW[nxt][sw_row + (uint32_t)t][sw_col0] = rw0[t];
                sW[nxt][sw_row + (uint32_t)t][sw_col1] = rw1[t];
            }
            if (((kt + 1u) & 1u) == 0u && tid < 128u) sS[((kt + 1u) >> 1) & 1u][tid] = rs;
            lds_barrier();
        }
    }

    float rsc[8];
    if constexpr (ROWF) {
        const float* rbase = (const float*)c.S;
        const r2d_u32x4 v0 = *(iqr_g4u)(rbase + wcol0);
        const r2d_u32x4 v1 = *(iqr_g4u)(rbase + wcol1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            rsc[k]     = __uint_as_float(v0[k]);
            rsc[k + 4] = __uint_as_float(v1[k]);
        }
    }

    const uint32_t mbase0 = m0 + a_col0, mbase1 = m0 + a_col1;
    if (m0 + wm * 64u + 64u <= M) {
#pragma unroll
        for (int im = 0; im < 8; ++im) {
            const uint32_t m = (im < 4) ? (mbase0 + (uint32_t)im) : (mbase1 + (uint32_t)(im - 4));
            uint16_t* rp = Y + (size_t)m * N;
            float v[8];
#pragma unroll
            for (int in = 0; in < 8; ++in)
                v[in] = ROWF ? __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) * rsc[in]
                             : acc[im][in];
            *(iqr_g2uw)(rp + ncol0) = iqr_v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
            *(iqr_g2uw)(rp + ncol1) = iqr_v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
        }
    } else {
#pragma unroll
        for (int im = 0; im < 8; ++im) {
            const uint32_t m = (im < 4) ? (mbase0 + (uint32_t)im) : (mbase1 + (uint32_t)(im - 4));
            if (m < M) {
                uint16_t* rp = Y + (size_t)m * N;
                float v[8];
#pragma unroll
                for (int in = 0; in < 8; ++in)
                    v[in] = ROWF ? __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) * rsc[in]
                                 : acc[im][in];
                *(iqr_g2uw)(rp + ncol0) = iqr_v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
                *(iqr_g2uw)(rp + ncol1) = iqr_v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
            }
        }
    }
}

/* ---- Pass 2 (128x128x64, 8x8 thread tile, 6w/SIMD): -33% LDS reads & -50% W_i8 L2 reads ------ */
template <class F, class CH = R2dUnchained>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 6)))
void iqr_pf_dot4_128_kernel(Ctx c, const int8_t* __restrict__ X, const float* __restrict__ XS,
                            const int8_t* __restrict__ W_i8, uint16_t* __restrict__ Y,
                            uint32_t M, uint32_t K, uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                            uint32_t n_off) {
    if constexpr (CH::on) r2d_chain_wait();
    constexpr uint32_t kGroupM = 8u;
    const uint32_t per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * kGroupM, rr = lin % per;
    const uint32_t gm = min((uint32_t)gridDim.y - first, kGroupM);
    const uint32_t m0 = (first + (rr % gm)) * 128u;
    const uint32_t n0 = (rr / gm) * 128u;
    iqr_pf_dot4_128_core<F>(c, X, XS, W_i8, Y, M, K, N, x_ld, xs_ld, n_off, m0, n0);
    if constexpr (CH::on) r2d_chain_done();
}

/* 128x128x128 K tile: one scale group per iteration, double-buffered in 64 KiB LDS, scales read directly from XS. */
template <class F>
__device__ __forceinline__ void iqr_pf_dot4_k128_core(Ctx c, const int8_t* __restrict__ X,
                                                       const float* __restrict__ XS,
                                                       const int8_t* __restrict__ W_i8,
                                                       uint16_t* __restrict__ Y, uint32_t M, uint32_t K,
                                                       uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                                                       uint32_t n_off, uint32_t m0, uint32_t n0) {
    static_assert(F::SC == kRowF32, "prototype rowf32 only");
    __shared__ __attribute__((aligned(16))) uint32_t sA[2][32][128];
    __shared__ __attribute__((aligned(16))) uint32_t sW[2][32][128];

    const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t wm = wave >> 2, wn = wave & 3u;
    const uint32_t lm = lane >> 2, ln = lane & 3u;
    const uint32_t niters = c.nkb;      // K / 128
    const uint32_t nkt = c.nkb * 2u;    // K / 64 (W layout blocks)

    const uint32_t r0 = tid >> 2, r1 = r0 + 64u, ag = tid & 3u;
    const uint32_t agr0 = m0 + r0 < M ? m0 + r0 : M - 1u;
    const uint32_t agr1 = m0 + r1 < M ? m0 + r1 : M - 1u;
    const int8_t* ap0 = X + (size_t)agr0 * x_ld + ag * 16u;
    const int8_t* ap1 = X + (size_t)agr1 * x_ld + ag * 16u;
    const uint32_t wt0 = tid >> 6, wo0 = (tid & 63u) * 16u;
    const size_t wp_stride = (size_t)4u * nkt * 1024u;
    const int8_t* wp0 = W_i8 + (size_t)((n0 >> 4) + wt0) * nkt * 1024u + wo0;
    const uint32_t sw_col0 = r0 ^ (ag << 3), sw_col1 = r1 ^ (ag << 3), sw_row = ag * 4u;

    const uint32_t a_col0 = wm * 64u + lm * 4u, a_col1 = a_col0 + 32u;
    const uint32_t w_col0 = wn * 32u + ln * 4u, w_col1 = w_col0 + 16u;
    const uint32_t mbase0 = m0 + a_col0, mbase1 = m0 + a_col1;
    const uint32_t mr0 = min(mbase0 + 0u, M - 1u), mr1 = min(mbase0 + 1u, M - 1u);
    const uint32_t mr2 = min(mbase0 + 2u, M - 1u), mr3 = min(mbase0 + 3u, M - 1u);
    const uint32_t mr4 = min(mbase1 + 0u, M - 1u), mr5 = min(mbase1 + 1u, M - 1u);
    const uint32_t mr6 = min(mbase1 + 2u, M - 1u), mr7 = min(mbase1 + 3u, M - 1u);
    const uint32_t sx0 = mr0 * xs_ld, sx1 = mr1 * xs_ld, sx2 = mr2 * xs_ld, sx3 = mr3 * xs_ld;
    const uint32_t sx4 = mr4 * xs_ld, sx5 = mr5 * xs_ld, sx6 = mr6 * xs_ld, sx7 = mr7 * xs_ld;

    const uint32_t ncol0 = n_off + n0 + wn * 32u + ln * 4u;
    const uint32_t ncol1 = ncol0 + 16u;

    float acc[8][8];
    int tmp[8][8];
    float corr[8];
#pragma unroll
    for (int im = 0; im < 8; ++im) {
        corr[im] = 0.0f;
#pragma unroll
        for (int in = 0; in < 8; ++in) { acc[im][in] = 0.0f; tmp[im][in] = kRbBias; }
    }

    auto store_tile = [&](int buf, const r2d_u32x4& a00, const r2d_u32x4& a10,
                          const r2d_u32x4& a01, const r2d_u32x4& a11,
                          const r2d_u32x4& w00, const r2d_u32x4& w10,
                          const r2d_u32x4& w01, const r2d_u32x4& w11) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sA[buf][sw_row + (uint32_t)t][sw_col0] = a00[t];
            sA[buf][sw_row + (uint32_t)t][sw_col1] = a10[t];
            sA[buf][16u + sw_row + (uint32_t)t][sw_col0] = a01[t];
            sA[buf][16u + sw_row + (uint32_t)t][sw_col1] = a11[t];
            sW[buf][sw_row + (uint32_t)t][sw_col0] = w00[t];
            sW[buf][sw_row + (uint32_t)t][sw_col1] = w10[t];
            sW[buf][16u + sw_row + (uint32_t)t][sw_col0] = w01[t];
            sW[buf][16u + sw_row + (uint32_t)t][sw_col1] = w11[t];
        }
    };

    r2d_u32x4 ca00{}, ca10{}, ca01{}, ca11{}, cw00{}, cw10{}, cw01{}, cw11{};
    if (niters > 0u) {
        ca00 = *(iqr_g4u)ap0; ca10 = *(iqr_g4u)ap1;
        ca01 = *(iqr_g4u)(ap0 + 64); ca11 = *(iqr_g4u)(ap1 + 64);
        cw00 = *(iqr_g4u)wp0; cw10 = *(iqr_g4u)(wp0 + wp_stride);
        cw01 = *(iqr_g4u)(wp0 + 1024); cw11 = *(iqr_g4u)(wp0 + 1024 + wp_stride);
        store_tile(0, ca00, ca10, ca01, ca11, cw00, cw10, cw01, cw11);
        lds_barrier();
    }

    uint32_t nflush = 0u;
    for (uint32_t it = 0u; it < niters; ++it) {
        const uint32_t buf = it & 1u, nxt = buf ^ 1u;
        const bool has_next = (it + 1u < niters);
        r2d_u32x4 na00{}, na10{}, na01{}, na11{}, nw00{}, nw10{}, nw01{}, nw11{};
        const float sbw = fold_f32<F>(c, 0u, it);
        float sc[8];
        sc[0] = XS[sx0 + it]; sc[1] = XS[sx1 + it]; sc[2] = XS[sx2 + it]; sc[3] = XS[sx3 + it];
        sc[4] = XS[sx4 + it]; sc[5] = XS[sx5 + it]; sc[6] = XS[sx6 + it]; sc[7] = XS[sx7 + it];
        if (has_next) {
            ap0 += 128; ap1 += 128; wp0 += 2048;
            na00 = *(iqr_g4u)ap0; na10 = *(iqr_g4u)ap1;
            na01 = *(iqr_g4u)(ap0 + 64); na11 = *(iqr_g4u)(ap1 + 64);
            nw00 = *(iqr_g4u)wp0; nw10 = *(iqr_g4u)(wp0 + wp_stride);
            nw01 = *(iqr_g4u)(wp0 + 1024); nw11 = *(iqr_g4u)(wp0 + 1024 + wp_stride);
        }
        auto dot_4x4 = [&](const r2d_u32x4& a, const r2d_u32x4& w, int moff, int noff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[moff + im][noff + in] = r2d_sdot4((int)a[im], (int)w[in], tmp[moff + im][noff + in]);
        };
        auto dot_4x4_init = [&](const r2d_u32x4& a, const r2d_u32x4& w, int moff, int noff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[moff + im][noff + in] = iqr_sdot4_init((int)a[im], (int)w[in], kRbBias);
        };
#pragma unroll
        for (uint32_t kg = 0u; kg < 8u; ++kg) {
            const uint32_t sw = (kg & 3u) << 3;
            const uint32_t* pa0 = &sA[buf][kg * 4u][a_col0 ^ sw];
            const uint32_t* pa1 = &sA[buf][kg * 4u][a_col1 ^ sw];
            const uint32_t* pw0 = &sW[buf][kg * 4u][w_col0 ^ sw];
            const uint32_t* pw1 = &sW[buf][kg * 4u][w_col1 ^ sw];
#pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const r2d_u32x4 w0 = *(const r2d_u32x4*)(pw0 + t * 128u);
                const r2d_u32x4 w1 = *(const r2d_u32x4*)(pw1 + t * 128u);
                const r2d_u32x4 a0 = *(const r2d_u32x4*)(pa0 + t * 128u);
                const r2d_u32x4 a1 = *(const r2d_u32x4*)(pa1 + t * 128u);
                if (kg == 0u && t == 0u) {
                    dot_4x4_init(a0, w0, 0, 0);
                    dot_4x4_init(a0, w1, 0, 4);
                    dot_4x4_init(a1, w0, 4, 0);
                    dot_4x4_init(a1, w1, 4, 4);
                } else {
                    dot_4x4(a0, w0, 0, 0);
                    dot_4x4(a0, w1, 0, 4);
                    dot_4x4(a1, w0, 4, 0);
                    dot_4x4(a1, w1, 4, 4);
                }
            }
        }
#pragma unroll
        for (int im = 0; im < 8; ++im) {
            const float sb = sbw * sc[im];
            corr[im] += sb;
#pragma unroll
            for (int in = 0; in < 8; ++in)
                acc[im][in] = __builtin_fmaf(__int_as_float(tmp[im][in]), sb, acc[im][in]);
        }
        if (++nflush == kRbFlush) {
#pragma unroll
            for (int im = 0; im < 8; ++im) {
#pragma unroll
                for (int in = 0; in < 8; ++in)
                    acc[im][in] = __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]);
                corr[im] = 0.0f;
            }
            nflush = 0u;
        }
        if (has_next) {
            store_tile(nxt, na00, na10, na01, na11, nw00, nw10, nw01, nw11);
            lds_barrier();
        }
    }

    const float* rbase = (const float*)c.S;
    const r2d_u32x4 v0 = *(iqr_g4u)(rbase + c.w_row + ncol0);
    const r2d_u32x4 v1 = *(iqr_g4u)(rbase + c.w_row + ncol1);
    float rsc[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        rsc[k] = __uint_as_float(v0[k]);
        rsc[k + 4] = __uint_as_float(v1[k]);
    }
    if (m0 + wm * 64u + 64u <= M) {
#pragma unroll
        for (int im = 0; im < 8; ++im) {
            const uint32_t m = (im < 4) ? (mbase0 + (uint32_t)im) : (mbase1 + (uint32_t)(im - 4));
            uint16_t* rp = Y + (size_t)m * N;
            float v[8];
#pragma unroll
            for (int in = 0; in < 8; ++in)
                v[in] = __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) * rsc[in];
            *(iqr_g2uw)(rp + ncol0) = iqr_v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
            *(iqr_g2uw)(rp + ncol1) = iqr_v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
        }
    } else {
#pragma unroll
        for (int im = 0; im < 8; ++im) {
            const uint32_t m = (im < 4) ? (mbase0 + (uint32_t)im) : (mbase1 + (uint32_t)(im - 4));
            if (m < M) {
                uint16_t* rp = Y + (size_t)m * N;
                float v[8];
#pragma unroll
                for (int in = 0; in < 8; ++in)
                    v[in] = __builtin_fmaf(-kRbBiasF, corr[im], acc[im][in]) * rsc[in];
                *(iqr_g2uw)(rp + ncol0) = iqr_v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
                *(iqr_g2uw)(rp + ncol1) = iqr_v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
            }
        }
    }
}

template <class F, class CH = R2dUnchained>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 6)))
void iqr_pf_dot4_k128_kernel(Ctx c, const int8_t* __restrict__ X, const float* __restrict__ XS,
                             const int8_t* __restrict__ W_i8, uint16_t* __restrict__ Y,
                             uint32_t M, uint32_t K, uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                             uint32_t n_off) {
    if constexpr (CH::on) r2d_chain_wait();
    constexpr uint32_t kGroupM = 8u;
    const uint32_t per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * kGroupM, rr = lin % per;
    const uint32_t gm = min((uint32_t)gridDim.y - first, kGroupM);
    const uint32_t m0 = (first + (rr % gm)) * 128u;
    const uint32_t n0 = (rr / gm) * 128u;
    iqr_pf_dot4_k128_core<F>(c, X, XS, W_i8, Y, M, K, N, x_ld, xs_ld, n_off, m0, n0);
    if constexpr (CH::on) r2d_chain_done();
}

template <class F, class CH = R2dUnchained>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 6)))
void iqr_pf_dot4_k128_multi_kernel(IqrMultiSlices S, uint32_t M, uint32_t K) {
    if constexpr (CH::on) r2d_chain_wait();
    constexpr uint32_t kGroupM = 8u;
    const uint32_t per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * kGroupM, rr = lin % per;
    const uint32_t gm = min((uint32_t)gridDim.y - first, kGroupM);
    const uint32_t m0 = (first + (rr % gm)) * 128u;
    const uint32_t gnt = rr / gm;
    uint32_t s = 0u, start = 0u;
    while (s + 1u < S.n && gnt >= S.end_tiles[s]) { start = S.end_tiles[s]; ++s; }
    const uint32_t n0 = (gnt - start) * 128u;
    iqr_pf_dot4_k128_core<F>(S.c[s], S.x[s], S.xs[s], S.w[s], S.y[s], M, K, S.N[s], S.x_ld[s],
                             S.xs_ld[s], 0u, m0, n0);
    if constexpr (CH::on) r2d_chain_done();
}

template <class F, class CH = R2dUnchained>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 6)))
void iqr_pf_dot4_128_multi_kernel(IqrMultiSlices S, uint32_t M, uint32_t K) {
    if constexpr (CH::on) r2d_chain_wait();
    constexpr uint32_t kGroupM = 8u;
    const uint32_t per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first = (lin / per) * kGroupM, rr = lin % per;
    const uint32_t gm = min((uint32_t)gridDim.y - first, kGroupM);
    const uint32_t m0 = (first + (rr % gm)) * 128u;
    const uint32_t gnt = rr / gm;
    uint32_t s = 0u, start = 0u;
    while (s + 1u < S.n && gnt >= S.end_tiles[s]) { start = S.end_tiles[s]; ++s; }
    const uint32_t n0 = (gnt - start) * 128u;
    iqr_pf_dot4_128_core<F>(S.c[s], S.x[s], S.xs[s], S.w[s], S.y[s], M, K, S.N[s], S.x_ld[s],
                            S.xs_ld[s], 0u, m0, n0);
    if constexpr (CH::on) r2d_chain_done();
}

template <class F, class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void iqr_pf_splitk_reduce_kernel(Ctx c, const float* __restrict__ partial, uint16_t* __restrict__ Y,
                                 uint32_t M, uint32_t N, uint32_t ns, uint32_t n_off,
                                 uint32_t sk) {
    if constexpr (CH::on) r2d_chain_wait();
    constexpr bool ROWF = F::SC == kRowF32;
    const uint32_t c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    const uint32_t m = blockIdx.y;
    if (c0 < ns && m < M) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t ks = 0u; ks < sk; ++ks) {
            const float4 p = *(const float4*)(partial + ((size_t)ks * M + m) * ns + c0);
            s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
        }
        if constexpr (ROWF) {
            const float4 r = *(const float4*)((const float*)c.S + c.w_row + n_off + c0);
            s.x *= r.x; s.y *= r.y; s.z *= r.z; s.w *= r.w;
        }
        *(iqr_g2uw)(Y + (size_t)m * N + n_off + c0) =
            iqr_v2u{ bf16x2_rne(s.x, s.y), bf16x2_rne(s.z, s.w) };
    }
    if constexpr (CH::on) r2d_chain_done();
}

template <class F, class CH = R2dUnchained>
__global__ __launch_bounds__(128)
void iqr_pf_splitk_reduce_gated_kernel(Ctx c, const float* __restrict__ partial,
                                       uint8_t* __restrict__ q, float* __restrict__ s_out,
                                       uint16_t* __restrict__ yb, uint32_t M, uint32_t n,
                                       uint32_t sk, uint32_t yb_ld, uint32_t q_ld, uint32_t s_ld) {
    if constexpr (CH::on) r2d_chain_wait();
    constexpr bool ROWF = F::SC == kRowF32;
    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.x * 4u + wave;
    const uint32_t m = blockIdx.y;
    const uint32_t n_groups = n / 128u;
    if (g < n_groups && m < M) {

    const uint32_t c0 = g * 128u + lane * 4u;
    const uint32_t N = 2u * n;
    float4 sg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 su = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t ks = 0u; ks < sk; ++ks) {
        const float* base = partial + ((size_t)ks * M + m) * N;
        const float4 pg = *(const float4*)(base + c0);
        const float4 pu = *(const float4*)(base + n + c0);
        sg.x += pg.x; sg.y += pg.y; sg.z += pg.z; sg.w += pg.w;
        su.x += pu.x; su.y += pu.y; su.z += pu.z; su.w += pu.w;
    }
    if constexpr (ROWF) {
        const float4 rg = *(const float4*)((const float*)c.S + c.w_row + c0);
        const float4 ru = *(const float4*)((const float*)c.S + c.w_row + n + c0);
        sg.x *= rg.x; sg.y *= rg.y; sg.z *= rg.z; sg.w *= rg.w;
        su.x *= ru.x; su.y *= ru.y; su.z *= ru.z; su.w *= ru.w;
    }
    const uint16_t gb[4] = { f32_to_bf16(sg.x), f32_to_bf16(sg.y), f32_to_bf16(sg.z), f32_to_bf16(sg.w) };
    const uint16_t ub[4] = { f32_to_bf16(su.x), f32_to_bf16(su.y), f32_to_bf16(su.z), f32_to_bf16(su.w) };

    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gv = __uint_as_float((uint32_t)gb[j] << 16);
        const float uv = __uint_as_float((uint32_t)ub[j] << 16);
        const float a = gv / (1.0f + __expf(-gv));
        const float prod = a * uv;
        const uint16_t h = (uint16_t)((__float_as_uint(prod) + 0x8000u) >> 16);
        if (yb) yb[(size_t)m * yb_ld + c0 + (uint32_t)j] = h;
        v[j] = __uint_as_float((uint32_t)h << 16);
    }
    r2d_fwht_wave<128>(v, (int)lane);
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    mx = r2d_wave_max(mx);
    const float sc = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
    if (lane == 0u) s_out[(size_t)m * s_ld + g] = sc;
    const uint32_t pk = q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
    *(uint32_t*)(q + (size_t)m * q_ld + c0) = pk;
    }
    if constexpr (CH::on) r2d_chain_done();
}

/* libr4d's measurement: the GEMV wins at one token on every width and at two on 2- and 3-bit
 * codes; from there the tile. */
template <class F>
constexpr uint32_t gemv_max() { return 4u; }

template <class F>
int launch_form(const Operands& g, RadStream stream, const GatedOut* gout = nullptr,
                bool* fused_done = nullptr) {
    const uint32_t N = (uint32_t)g.N, M = (uint32_t)g.M;
    const Ctx c = ctx_of(g);
    const int8_t* x = (const int8_t*)g.a->data;
    const float* xs = (const float*)g.as->data;
    uint16_t* y = (uint16_t*)g.y->data;
    const uint32_t a_ld = (uint32_t)g.a_ld, sa_ld = (uint32_t)g.sa_ld;
    int rc = RAD_E_SHAPE;
    /* Four waves a tile where the tiles alone nearly fill the card, eight on narrow weights.
     * (The T8 sweep raised this threshold to N >= 12288 for the 96-CU card and measured 1 % in
     * the per-op profile, so it is not kept: what limits these rows is the trellis decode, not
     * the wave count.) */
    const bool wide = N >= 2048u;
    Operands gc = g;
    gc.chain = g.chain && M <= 64u;   /* r2d_chain.h's decode heights */
    if (M >= 33u && (N % 128u) == 0u && g.K >= kFK && (g.K % kFK) == 0 &&
        g.scratch && g.scratch_bytes >= (long long)align256(128LL * g.K)) {
        IqrWSlot slot = iqr_wcache_get(g.instance, c, stream, N, g.K, g.word);
        int8_t* cached_w = slot.ptr;
        uint32_t* cached_flag = slot.flag;
        if (cached_w) {
            int8_t* w_i8 = cached_w;
            float* partial = (float*)g.scratch;
            const long long p_avail = g.scratch_bytes;
            auto pf_emit_cached = [&](auto ch_tag) -> int {
                using CH = decltype(ch_tag);
                const uint32_t nunits = (N / 16u) * c.nkb;
                rc = R2D_EMIT(stream, (iqr_decode_to_i8_kernel<F, CH>), dim3((nunits + 7u) / 8u),
                              dim3(256), 0, c, w_i8, (uint32_t)g.K, nunits,
                              (uint32_t)(c.w_row >> 4), cached_flag);
                iqr_wcache_finish(slot, rc);
                if (rc != RAD_OK) return R2D_NO(RAD_E_DEVICE);
                const uint32_t ns = N;
                const uint32_t n0 = 0u;
                uint32_t sk = iqr_pf_sk(M, ns, c.nkb);
                if (sk > 1u && p_avail < align256((long long)sk * M * ns * (long long)sizeof(float)))
                    sk = 1u;
                if (sk > 1u) {
                    const dim3 pgrid(ns / 128u, (M + 63u) / 64u, sk);
                    rc = R2D_EMIT(stream, (iqr_pf_dot4_kernel<F, true, CH>), pgrid, dim3(256), 0, c, x,
                                  xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0, partial, sk,
                                  ns);
                    if (rc != RAD_OK) return R2D_NO(RAD_E_DEVICE);
                    if (gout) {
                        const uint32_t n_half = N / 2u;
                        const dim3 rgrid(((n_half / 128u) + 3u) / 4u, M);
                        rc = R2D_EMIT(stream, (iqr_pf_splitk_reduce_gated_kernel<F, CH>), rgrid,
                                      dim3(128), 0, c, partial, gout->q, gout->sc, gout->yb, M,
                                      n_half, sk, gout->yb_ld, gout->q_ld, gout->s_ld);
                        if (rc == RAD_OK && hipGetLastError() == hipSuccess) {
                            if (fused_done) *fused_done = true;
                            return RAD_OK;
                        }
                        return R2D_NO(RAD_E_DEVICE);
                    } else {
                        const dim3 rgrid(((ns / 4u) + 255u) / 256u, M);
                        rc = R2D_EMIT(stream, (iqr_pf_splitk_reduce_kernel<F, CH>), rgrid, dim3(256), 0,
                                      c, partial, y, M, N, ns, n0, sk);
                    }
                } else {
                    const uint32_t g128 = (ns / 128u) * ((M + 127u) / 128u);
                    if (M >= 128u && g128 >= 108u) {
                        const dim3 pgrid(ns / 128u, (M + 127u) / 128u);
                        if constexpr (F::SC == kRowF32)
                            rc = R2D_EMIT(stream, (iqr_pf_dot4_k128_kernel<F, CH>), pgrid, dim3(256), 0,
                                          c, x, xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0);
                        else
                            rc = R2D_EMIT(stream, (iqr_pf_dot4_128_kernel<F, CH>), pgrid, dim3(256), 0,
                                          c, x, xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0);
                    } else {
                        const dim3 pgrid(ns / 128u, (M + 63u) / 64u);
                        rc = R2D_EMIT(stream, (iqr_pf_dot4_kernel<F, false, CH>), pgrid, dim3(256), 0, c, x,
                                      xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0, nullptr, 1u,
                                      0u);
                    }
                }
                return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
            };
            return gc.chain ? pf_emit_cached(r4dchain{}) : pf_emit_cached(R2dUnchained{});
        }
        const uint32_t n_cap = (uint32_t)(((64ull << 20) / (size_t)g.K) & ~127ull);
        const uint32_t n_buf = (uint32_t)((((size_t)g.scratch_bytes) / (size_t)g.K) & ~127ull);
        const uint32_t n_chunk = std::min(N, std::min(n_cap, n_buf));
        if (n_chunk >= 128u) {
            int8_t* w_i8 = (int8_t*)g.scratch;
            const long long w_bytes = align256((long long)n_chunk * g.K);
            float* partial = (float*)((char*)g.scratch + w_bytes);
            const long long p_avail = g.scratch_bytes > w_bytes ? g.scratch_bytes - w_bytes : 0;
            auto pf_emit = [&](auto ch_tag) -> int {
                using CH = decltype(ch_tag);
                for (uint32_t n0 = 0u; n0 < N; n0 += n_chunk) {
                    const uint32_t ns = std::min(n_chunk, N - n0);
                    const uint32_t nunits = (ns / 16u) * c.nkb;
                    rc = R2D_EMIT(stream, (iqr_decode_to_i8_kernel<F, CH>), dim3((nunits + 7u) / 8u),
                                  dim3(256), 0, c, w_i8, (uint32_t)g.K, nunits,
                                  (uint32_t)(n0 / 16u + (c.w_row >> 4)),
                                  (uint32_t*)nullptr);
                    if (rc != RAD_OK) break;
                    uint32_t sk = iqr_pf_sk(M, ns, c.nkb);
                    if (sk > 1u && p_avail < align256((long long)sk * M * ns * (long long)sizeof(float)))
                        sk = 1u;
                    if (sk > 1u) {
                        const dim3 pgrid(ns / 128u, (M + 63u) / 64u, sk);
                        rc = R2D_EMIT(stream, (iqr_pf_dot4_kernel<F, true, CH>), pgrid, dim3(256), 0, c, x,
                                      xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0, partial, sk,
                                      ns);
                        if (rc != RAD_OK) break;
                        if (gout && n_chunk == N) {
                            const uint32_t n_half = N / 2u;
                            const dim3 rgrid(((n_half / 128u) + 3u) / 4u, M);
                            rc = R2D_EMIT(stream, (iqr_pf_splitk_reduce_gated_kernel<F, CH>), rgrid,
                                          dim3(128), 0, c, partial, gout->q, gout->sc, gout->yb, M,
                                          n_half, sk, gout->yb_ld, gout->q_ld, gout->s_ld);
                            if (rc == RAD_OK && hipGetLastError() == hipSuccess) {
                                if (fused_done) *fused_done = true;
                                return RAD_OK;
                            }
                            return R2D_NO(RAD_E_DEVICE);
                        } else {
                            const dim3 rgrid(((ns / 4u) + 255u) / 256u, M);
                            rc = R2D_EMIT(stream, (iqr_pf_splitk_reduce_kernel<F, CH>), rgrid, dim3(256), 0,
                                          c, partial, y, M, N, ns, n0, sk);
                            if (rc != RAD_OK) break;
                        }
                    } else {
                        const uint32_t g128 = (ns / 128u) * ((M + 127u) / 128u);
                        if (M >= 128u && g128 >= 108u) {
                            const dim3 pgrid(ns / 128u, (M + 127u) / 128u);
                            if constexpr (F::SC == kRowF32)
                                rc = R2D_EMIT(stream, (iqr_pf_dot4_k128_kernel<F, CH>), pgrid, dim3(256), 0,
                                              c, x, xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0);
                            else
                                rc = R2D_EMIT(stream, (iqr_pf_dot4_128_kernel<F, CH>), pgrid, dim3(256), 0,
                                              c, x, xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0);
                        } else {
                            const dim3 pgrid(ns / 128u, (M + 63u) / 64u);
                            rc = R2D_EMIT(stream, (iqr_pf_dot4_kernel<F, false, CH>), pgrid, dim3(256), 0, c, x,
                                          xs, w_i8, y, M, (uint32_t)g.K, N, a_ld, sa_ld, n0, nullptr, 1u,
                                          0u);
                        }
                        if (rc != RAD_OK) break;
                    }
                }
                return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
            };
            return gc.chain ? pf_emit(r4dchain{}) : pf_emit(R2dUnchained{});
        }
    }
    if (M <= gemv_max<F>()) {
#define R2D_IQR_GV(mt_, kw_)                                                                     \
        rc = gc.chain                                                                              \
           ? R2D_EMIT(stream, (iqr_gemv_kernel<F, mt_, kw_, r4dchain>), dim3(N / 16u),           \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld)                         \
           : R2D_EMIT(stream, (iqr_gemv_kernel<F, mt_, kw_, R2dUnchained>), dim3(N / 16u),      \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld)
        switch (M) {
            case 1u: if (wide) R2D_IQR_GV(1u, 4u); else R2D_IQR_GV(1u, 8u); break;
            case 2u: if (wide) R2D_IQR_GV(2u, 4u); else R2D_IQR_GV(2u, 8u); break;
            case 3u: if (wide) R2D_IQR_GV(3u, 4u); else R2D_IQR_GV(3u, 8u); break;
            case 4u: if (wide) R2D_IQR_GV(4u, 4u); else R2D_IQR_GV(4u, 8u); break;
            case 5u: if (wide) R2D_IQR_GV(5u, 4u); else R2D_IQR_GV(5u, 8u); break;
            case 6u: if (wide) R2D_IQR_GV(6u, 4u); else R2D_IQR_GV(6u, 8u); break;
            case 7u: if (wide) R2D_IQR_GV(7u, 4u); else R2D_IQR_GV(7u, 8u); break;
            default: if (wide) R2D_IQR_GV(8u, 4u); else R2D_IQR_GV(8u, 8u); break;
        }
#undef R2D_IQR_GV
    } else {
        /* Eight 16-token tiles a block where the row takes them: one decoded weight unit then
         * serves 128 tokens, so a 2048-token prefill chunk is 16 groups of 128 instead of 32 of
         * 64. Measured on the 27B: -6 % on the prefill IQR rows, much less than the halved
         * decode count suggests, so the LDS/WMMA path, not the decode, is most of their time.
         * Shares and cuts are as they were, so each output's sum keeps its order. */
        uint32_t nt = (M + 15u) / 16u;
        if (nt > 8u) nt = 8u;
        /* Eight waves of eight token tiles is 8 x (8 x 8 x 32 f32 + 2.3 KiB) = 84 KiB of LDS,
         * over the 64 KiB a workgroup has: the narrow rows keep four tiles. */
        if (!wide && nt > 4u) nt = 4u;
        const dim3 grid(N / 16u, (M + 16u * nt - 1u) / (16u * nt));
#define R2D_IQR_T(kw_, nt_)                                                                      \
        rc = gc.chain                                                                              \
           ? R2D_EMIT(stream, (iqr_tile_kernel<F, kw_, nt_, r4dchain>), grid, dim3(kw_ * kWave),  \
                       0, c, x, xs, y, N, M, a_ld, sa_ld)                                         \
           : R2D_EMIT(stream, (iqr_tile_kernel<F, kw_, nt_, R2dUnchained>), grid,               \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, M, a_ld, sa_ld)
#define R2D_IQR_TK(nt_) do { if (wide) R2D_IQR_T(4u, nt_); else R2D_IQR_T(8u, nt_); } while (0)
        switch (nt) {
            case 1u: R2D_IQR_TK(1u); break;
            case 2u: R2D_IQR_TK(2u); break;
            case 3u: R2D_IQR_TK(3u); break;
            case 4u: R2D_IQR_TK(4u); break;
            /* The 128-token groups run on the four-wave row only (nt is clamped to 4 when the
             * row is narrow): eight waves of eight tiles would not fit LDS, so instantiating
             * that pair would fail the link, and no geometry asks for it. */
            case 5u: R2D_IQR_T(4u, 5u); break;
            case 6u: R2D_IQR_T(4u, 6u); break;
            case 7u: R2D_IQR_T(4u, 7u); break;
            default: R2D_IQR_T(4u, 8u); break;
        }
#undef R2D_IQR_TK
#undef R2D_IQR_T
    }
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

template <class F>
int launch_multi_form(const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M, bool chain,
                      RadStream stream) {
    int rc = RAD_E_SHAPE;
    if (M > 8u) {
        uint32_t nt = 0u;
        for (uint32_t s = 0u; s < S.n; ++s) {
            if ((S.N[s] % 128u) != 0u || !S.w[s]) return R2D_NO(RAD_E_SHAPE);
            nt += S.N[s] / 128u;
        }
        if (nt == 0u) return R2D_NO(RAD_E_SHAPE);
        const uint32_t K = S.c[0].nkb * kBlock;
        for (uint32_t s = 0u; s < S.n; ++s) {
            const uint32_t nunits = (S.N[s] / 16u) * S.c[s].nkb;
            rc = R2D_EMIT(stream, (iqr_decode_to_i8_kernel<F, R2dUnchained>),
                          dim3((nunits + 7u) / 8u), dim3(256), 0, S.c[s], S.w[s], K, nunits,
                          (uint32_t)(S.c[s].w_row >> 4), S.wflag[s]);
            if (rc != RAD_OK) return R2D_NO(RAD_E_DEVICE);
        }
        const dim3 pgrid(nt, (M + 127u) / 128u);
        if constexpr (F::SC == kRowF32)
            rc = R2D_EMIT(stream, (iqr_pf_dot4_k128_multi_kernel<F, R2dUnchained>), pgrid, dim3(256), 0,
                          S, M, K);
        else
            rc = R2D_EMIT(stream, (iqr_pf_dot4_128_multi_kernel<F, R2dUnchained>), pgrid, dim3(256), 0,
                          S, M, K);
        return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
    }
    const bool wide = total_blocks >= 128u;
#define R2D_IQR_MGV(mt_, kw_)                                                                    \
    rc = chain                                                                                   \
       ? R2D_EMIT(stream, (iqr_gemv_multi_kernel<F, mt_, kw_, r4dchain>), dim3(total_blocks),    \
                   dim3(kw_ * kWave), 0, S)                                                      \
       : R2D_EMIT(stream, (iqr_gemv_multi_kernel<F, mt_, kw_, R2dUnchained>), dim3(total_blocks),\
                   dim3(kw_ * kWave), 0, S)
    switch (M) {
        case 1u: if (wide) R2D_IQR_MGV(1u, 4u); else R2D_IQR_MGV(1u, 8u); break;
        case 2u: if (wide) R2D_IQR_MGV(2u, 4u); else R2D_IQR_MGV(2u, 8u); break;
        case 3u: if (wide) R2D_IQR_MGV(3u, 4u); else R2D_IQR_MGV(3u, 8u); break;
        case 4u: if (wide) R2D_IQR_MGV(4u, 4u); else R2D_IQR_MGV(4u, 8u); break;
        case 5u: if (wide) R2D_IQR_MGV(5u, 4u); else R2D_IQR_MGV(5u, 8u); break;
        case 6u: if (wide) R2D_IQR_MGV(6u, 4u); else R2D_IQR_MGV(6u, 8u); break;
        case 7u: if (wide) R2D_IQR_MGV(7u, 4u); else R2D_IQR_MGV(7u, 8u); break;
        default: if (wide) R2D_IQR_MGV(8u, 4u); else R2D_IQR_MGV(8u, 8u); break;
    }
#undef R2D_IQR_MGV
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

}  // namespace

#define R2D_IQR_F_CASE(k, b, lv, l, lrb, sc)                                                        \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word())                                                  \
        return launch_form<FormT<k, b, lv, l, lrb, sc>>(g, stream, gout, fused_done);

#define R2D_IQR_MF_CASE(k, b, lv, l, lrb, sc)                                                       \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word())                                                  \
        return launch_multi_form<FormT<k, b, lv, l, lrb, sc>>(S, total_blocks, M, chain, stream);

#define R2D_IQR_DEFINE_GROUP(NAME, FORMS_MACRO)                                                     \
namespace r2d_iqr_impl {                                                                            \
int launch_##NAME(uint32_t kw, const Operands& g, RadStream stream, const GatedOut* gout,           \
                  bool* fused_done) {                                                               \
    FORMS_MACRO(R2D_IQR_F_CASE)                                                                     \
    return kIqrNoMatch;                                                                             \
}                                                                                                   \
int launch_multi_##NAME(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M,    \
                        bool chain, RadStream stream) {                                             \
    FORMS_MACRO(R2D_IQR_MF_CASE)                                                                    \
    return kIqrNoMatch;                                                                             \
}                                                                                                   \
}

#endif  /* R2D_IQR_HOST_ONLY */

#endif  /* R2D_GEMM_IQR_IMPL_H */

