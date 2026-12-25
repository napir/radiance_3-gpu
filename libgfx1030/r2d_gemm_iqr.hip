/* Derived from libr4d/r4d_gemm_iqr.hip by the libr2d rename transform (2026-11-17), then ported
 * to gfx1151; see libr2d/README.md. */
// r2d_gemm_iqr.hip -- gemm_nt_q over IQR weights (r2d_iqr.h), decoded from their codes where they
// are read; memory holds a B-bit weight in B bits. Two rows, as libr4d's:
//
//   gemm_iqr_nt_m64   M <= 64 (decode and speculative verify)
//   gemm_iqr_tiled    any M (prefill)
//
// Both run one launcher. At one token (two for 2- and 3-bit codes) a GEMV, libr4d's unchanged: a
// block a 16-row tile, its waves across K, each lane's decoded values one sudot4 against the
// activation -- no matrix instruction, so it ports as it is. Above, the 16-token tile, libr4d's
// iqr_m16_kernel moved to gfx11's fragments (r2d_wmma.h): each 128-K unit is decoded once, written
// row by row into the wave's LDS tile and read back as eight A fragments (a lane's sixteen
// consecutive k of row lane & 15, one 16-byte read); the activation's B fragment is a lane's token's
// sixteen consecutive bytes, read from global memory where the M x K activation sits in L2; and
// accumulator slot t is weight row 2t + (lane >> 4) of token lane & 15. A block serves up to four
// token tiles (64 tokens) against its decoded unit, and grid.y takes further groups of 64 tokens,
// so the prefill row is the same kernel over more groups: each group decodes the weight again,
// which at a 2048-token chunk is 32 decodes a unit -- the cost libr4d's int8 prefill tile avoids
// by decoding into a scratch plane once. Not ported (yet): that tile, the 16 < M <= 64 narrow tile
// and the gated fold; libr2d's minimal IQR-V4 port serves the computed trellis under one f32 scale
// a row (r2d_iqr.h's R2D_IQR_FORMS), the trunk form of IQR-V4.
//
// Every product is the one libr4d's tiles compute from the same int8 values (the unit's int32 sums
// biased so one fma folds them, flushed every kRbFlush units, the waves' partials summed through LDS
// in ascending order): the output is the product within f32 rounding.


#define R2D_IQR_HOST_ONLY 1
#include "r2d_gemm_iqr_impl.h"

namespace {

using namespace r2d_iqr_impl;

int iqr_launch(const RadArgs* a, RadStream stream, const GatedOut* gout = nullptr,
               bool* fused_done = nullptr) {
    Operands g{};
    int rc = operands(a, &g);
    if (rc != RAD_OK) return rc;
    const uint32_t kw = kernel_word(g.word);
    if ((rc = launch_v1(kw, g, stream, gout, fused_done)) != kIqrNoMatch) return rc;
    if ((rc = launch_rowf32_b23(kw, g, stream, gout, fused_done)) != kIqrNoMatch) return rc;
    if ((rc = launch_rowf32_b45(kw, g, stream, gout, fused_done)) != kIqrNoMatch) return rc;
    if ((rc = launch_rowf32_b67(kw, g, stream, gout, fused_done)) != kIqrNoMatch) return rc;
    if ((rc = launch_bf16_b45(kw, g, stream, gout, fused_done)) != kIqrNoMatch) return rc;
    if ((rc = launch_bf16_b67(kw, g, stream, gout, fused_done)) != kIqrNoMatch) return rc;
    return R2D_NO(RAD_E_UNSUPPORTED);
}

int iqr_multi_form(uint32_t kw, const IqrMultiSlices& S, uint32_t total_blocks, uint32_t M,
                   bool chain, RadStream stream) {
    int rc;
    if ((rc = launch_multi_v1(kw, S, total_blocks, M, chain, stream)) != kIqrNoMatch) return rc;
    if ((rc = launch_multi_rowf32_b23(kw, S, total_blocks, M, chain, stream)) != kIqrNoMatch) return rc;
    if ((rc = launch_multi_rowf32_b45(kw, S, total_blocks, M, chain, stream)) != kIqrNoMatch) return rc;
    if ((rc = launch_multi_rowf32_b67(kw, S, total_blocks, M, chain, stream)) != kIqrNoMatch) return rc;
    if ((rc = launch_multi_bf16_b45(kw, S, total_blocks, M, chain, stream)) != kIqrNoMatch) return rc;
    if ((rc = launch_multi_bf16_b67(kw, S, total_blocks, M, chain, stream)) != kIqrNoMatch) return rc;
    return R2D_NO(RAD_E_UNSUPPORTED);
}

enum { QM_A = 0, QM_B = 6, QM_Y = 16, QM_NIN = 3 };

int multi_launch(const RadArgs* a, RadStream stream) {
    static const char* const kN[kIqrMultiMax]   = { "N0", "N1", "N2", "N3", "N4" };
    static const char* const kSrc[kIqrMultiMax] = { "src0", "src1", "src2", "src3", "src4" };
    if (!a || !a->t) return R2D_NO(RAD_E_INVAL);
    if (r2d_geti_or(a, "group", 0) != (long long)kBlock) return R2D_NO(RAD_E_SHAPE);
    RadTensor sub_t[kIqrMultiMax][5];
    RadArgs   sub_a[kIqrMultiMax];
    Operands  op[kIqrMultiMax]{};
    uint32_t  kw[kIqrMultiMax]{};
    uint32_t  n_slices = 0;
    long long M = -1, K = -1;
    for (uint32_t i = 0; i < kIqrMultiMax; ++i) {
        const long long Ni = r2d_geti_or(a, kN[i], 0);
        if (Ni <= 0) break;
        const long long src = r2d_geti_or(a, kSrc[i], 0);
        if (src < 0 || src >= QM_NIN) return R2D_NO(RAD_E_SHAPE);
        const int at[5] = { QM_A + 2 * (int)src, QM_A + 2 * (int)src + 1, QM_B + 2 * (int)i,
                            QM_B + 2 * (int)i + 1, QM_Y + (int)i };
        for (int k = 0; k < 5; ++k) {
            const RadTensor* x = r2d_opt(a, at[k]);
            if (!x) return R2D_NO(RAD_E_INVAL);
            sub_t[i][k] = *x;
        }
        sub_a[i] = *a;
        sub_a[i].t = sub_t[i];
        sub_a[i].n_t = 5;
        sub_a[i].scratch = nullptr;
        sub_a[i].scratch_bytes = 0;
        const int rc = operands(&sub_a[i], &op[i]);
        if (rc != RAD_OK) return rc;
        if (op[i].N != Ni) return R2D_NO(RAD_E_SHAPE);
        if ((M >= 0 && op[i].M != M) || (K >= 0 && op[i].K != K)) return R2D_NO(RAD_E_SHAPE);
        M = op[i].M;
        K = op[i].K;
        kw[i] = kernel_word(op[i].word);
        n_slices = i + 1;
    }
    if (n_slices == 0 || M < 1) return R2D_NO(RAD_E_SHAPE);
    const bool chain = r2d_geti_or(a, "chain", 0) != 0;
    if (M > 8) {
        bool ok = true;
        uint32_t nt = 0u;
        IqrMultiSlices S{};
        IqrWSlot slots[kIqrMultiMax]{};
        const uint32_t kw0 = kw[0];
        IqrWCacheInst* inst = a->instance ? static_cast<IqrWCacheInst*>(a->instance) : nullptr;
        if (inst && iqr_wcache_enabled()) {
            std::unique_lock<std::mutex> lk(inst->mu);
            for (uint32_t i = 0; i < n_slices; ++i) {
                if (kw[i] != kw0 || (op[i].N % 128) != 0 || (op[i].K % kFK) != 0 ||
                    !op[i].instance) { ok = false; break; }
                const Ctx c = ctx_of(op[i]);
                slots[i] = iqr_wcache_get_locked(static_cast<IqrWCacheInst*>(op[i].instance),
                                                 nullptr, c, stream, (uint32_t)op[i].N, op[i].K,
                                                 op[i].word);
                if (!slots[i].ptr) { ok = false; break; }
                const uint32_t s = S.n++;
                S.c[s] = c;
                S.x[s] = (const int8_t*)op[i].a->data;
                S.xs[s] = (const float*)op[i].as->data;
                S.y[s] = (uint16_t*)op[i].y->data;
                S.N[s] = (uint32_t)op[i].N;
                S.x_ld[s] = (uint32_t)op[i].a_ld;
                S.xs_ld[s] = (uint32_t)op[i].sa_ld;
                S.w[s] = slots[i].ptr;
                S.wflag[s] = slots[i].flag;
                nt += S.N[s] / 128u;
                S.end_tiles[s] = nt;
            }
            if (ok && S.n >= 2u) {
                const int rc = iqr_multi_form(kw0, S, nt, (uint32_t)M, false, stream);
                for (uint32_t i = 0; i < n_slices; ++i)
                    iqr_wcache_finish_locked(slots[i], rc);
                if (rc == RAD_OK) return RAD_OK;
            } else {
                for (uint32_t i = 0; i < n_slices; ++i)
                    iqr_wcache_finish_locked(slots[i], RAD_E_DEVICE);
            }
        }
        for (uint32_t i = 0; i < n_slices; ++i) {
            sub_a[i].scratch = a->scratch;
            sub_a[i].scratch_bytes = a->scratch_bytes;
            const int rc = iqr_launch(&sub_a[i], stream);
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }
    bool done[kIqrMultiMax]{};
    uint32_t n_groups = 0;
    for (uint32_t i = 0; i < n_slices; ++i) {
        if (done[i]) continue;
        ++n_groups;
        for (uint32_t j = i; j < n_slices; ++j)
            if (kw[j] == kw[i]) done[j] = true;
    }
    std::memset(done, 0, sizeof done);
    for (uint32_t i = 0; i < n_slices; ++i) {
        if (done[i]) continue;
        IqrMultiSlices S{};
        uint32_t blocks = 0;
        uint32_t last_j = i;
        for (uint32_t j = i; j < n_slices; ++j) {
            if (kw[j] != kw[i]) continue;
            done[j] = true;
            last_j = j;
            const uint32_t s = S.n++;
            S.c[s] = ctx_of(op[j]);
            S.x[s] = (const int8_t*)op[j].a->data;
            S.xs[s] = (const float*)op[j].as->data;
            S.y[s] = (uint16_t*)op[j].y->data;
            S.N[s] = (uint32_t)op[j].N;
            S.x_ld[s] = (uint32_t)op[j].a_ld;
            S.xs_ld[s] = (uint32_t)op[j].sa_ld;
            blocks += (uint32_t)(op[j].N / 16);
            S.end[s] = blocks;
        }
        int rc = RAD_OK;
        if (S.n >= 2u) {
            rc = iqr_multi_form(kw[i], S, blocks, (uint32_t)M, chain && n_groups == 1u, stream);
        } else {
            if (!chain || n_groups > 1u) op[last_j].chain = false;
            rc = iqr_launch(&sub_a[last_j], stream);
        }
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

/* gemm_nt_q_gated at i8a8h over an IQR [2n, K] gate_up plane: [0] a [1] a_scale [2] b [3] b_scale
 * [4] q [5] scale [6] out_bf16. The GEMM into the op's scratch ([M, 2n] bf16), then
 * gated_had_quant_i8g over it: the pair the op is defined as (libr4d folds the quantiser into the
 * GEMM's epilogue, saving the launch and the [M, 2n] round trip). */
int gated_launch(const RadArgs* a, RadStream stream) {
    const RadTensor* q = r2d_opt(a, 4);
    const RadTensor* sc = r2d_opt(a, 5);
    const RadTensor* yb = r2d_opt(a, 6);
    const RadTensor* b = r2d_opt(a, 2);
    const RadTensor* x = r2d_opt(a, 0);
    if (!q || !sc || !b || !x || b->rank != 2 || x->rank < 2) return R2D_NO(RAD_E_INVAL);
    const long long M = x->shape[0], N = b->shape[0];
    if (M < 1 || N % 256) return R2D_NO(RAD_E_SHAPE);
    if (!a->scratch || a->scratch_bytes < align256(M * N * 2)) return R2D_NO(RAD_E_SCRATCH);
    RadTensor y{};
    y.data = a->scratch;
    y.dtype = RAD_BF16;
    y.rank = 2;
    y.shape[0] = M;
    y.shape[1] = N;
    y.stride[0] = N;
    y.stride[1] = 1;
    RadTensor t[5] = { a->t[0], a->t[1], a->t[2], a->t[3], y };
    const long long ybytes = align256(M * N * 2);
    RadArgs g = *a;
    g.t = t;
    g.n_t = 5;
    g.scratch = (char*)a->scratch + ybytes;
    g.scratch_bytes = a->scratch_bytes > ybytes ? a->scratch_bytes - ybytes : 0;
    const char* act_s = r2d_gets(a, "act");
    const bool is_silu = !act_s || !std::strcmp(act_s, "silu");
    const long long grp = r2d_geti_or(a, "group", 128);
    if (is_silu && grp == 128 && r2d_contig(q) && r2d_contig(sc) && (!yb || r2d_contig(yb))) {
        GatedOut gout{};
        gout.q = (uint8_t*)q->data;
        gout.sc = (float*)sc->data;
        gout.yb = yb ? (uint16_t*)yb->data : nullptr;
        gout.yb_ld = (uint32_t)(N / 2);
        gout.q_ld = (uint32_t)(N / 2);
        gout.s_ld = (uint32_t)(N / 256);
        bool fused_done = false;
        int rc = iqr_launch(&g, stream, &gout, &fused_done);
        if (rc != RAD_OK) return rc;
        if (fused_done) return RAD_OK;
    } else {
        int rc = iqr_launch(&g, stream);
        if (rc != RAD_OK) return rc;
    }
    RadTensor u[4] = { y, *q, *sc, RadTensor{} };
    if (yb) u[3] = *yb;
    RadArgs h = *a;
    h.t = u;
    h.n_t = yb ? 4 : 3;
    h.scratch = nullptr;
    h.scratch_bytes = 0;
    return r2d_rad_gated_had_quant_i8g(&h, stream);
}

}  // namespace

extern "C" int r2d_init_iqr_wcache(const RadParam*, int, int rank, int, void** out) {
    if (!out) return RAD_E_INVAL;
    auto* inst = new (std::nothrow) IqrWCacheInst();
    if (!inst) return RAD_E_NOMEM;
    inst->rank = rank;
    *out = inst;
    return RAD_OK;
}

extern "C" void r2d_fini_iqr_wcache(void* inst_v) {
    auto* inst = static_cast<IqrWCacheInst*>(inst_v);
    if (!inst) return;
    int prev_dev = 0;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    int cur_dev = have_prev ? prev_dev : -1;
    {
        std::lock_guard<std::mutex> lk(inst->mu);
        for (const auto& kv : inst->map) {
            if (kv.second.ptr) {
                if (kv.second.dev != cur_dev) {
                    if (hipSetDevice(kv.second.dev) != hipSuccess) continue;
                    cur_dev = kv.second.dev;
                }
                (void)hipFree(kv.second.ptr);
            }
        }
        inst->map.clear();
    }
    if (have_prev && cur_dev != prev_dev) (void)hipSetDevice(prev_dev);
    delete inst;
}

extern "C" int r2d_rad_gemm_iqr_gated(const RadArgs* a, RadStream s) { return gated_launch(a, s); }
extern "C" int64_t r2d_rad_gemm_iqr_scratch(const RadArgs* a);
extern "C" int64_t r2d_rad_gemm_iqr_gated_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0), N = r2d_geti_or(a, "N", 0);
    if (M < 1 || N < 2) return 0;
    return (int64_t)align256(M * N * 2) + r2d_rad_gemm_iqr_scratch(a);
}
extern "C" int r2d_rad_gemm_iqr_m64(const RadArgs* a, RadStream s) { return iqr_launch(a, s); }
extern "C" int r2d_rad_gemm_iqr_multi(const RadArgs* a, RadStream s) { return multi_launch(a, s); }
extern "C" int r2d_rad_gemm_iqr_tiled(const RadArgs* a, RadStream s) { return iqr_launch(a, s); }
extern "C" int64_t r2d_rad_gemm_iqr_multi_scratch(const RadArgs* a) {
    static const char* const kN[kIqrMultiMax] = { "N0", "N1", "N2", "N3", "N4" };
    const long long M = r2d_geti_or(a, "M", 0);
    if (M < 33) return 0;
    const long long K = r2d_geti_or(a, "K", 0);
    if (K < kFK || (K % kFK) != 0) return 0;
    long long need = 0;
    for (uint32_t i = 0; i < kIqrMultiMax; ++i) {
        const long long N = r2d_geti_or(a, kN[i], 0);
        if (N <= 0) break;
        if (N < 128 || (N % 128) != 0) continue;
        const size_t w_need = std::min((size_t)N * (size_t)K, (size_t)(64ull << 20));
        const uint32_t ns_max = (uint32_t)std::min<size_t>((size_t)N, (w_need / (size_t)K) & ~127ull);
        const uint32_t sk = iqr_pf_sk((uint32_t)M, ns_max, (uint32_t)(K / kBlock));
        const size_t p_need = sk > 1u ? (size_t)sk * (size_t)M * (size_t)ns_max * sizeof(float) : 0u;
        const long long cur = (long long)align256((long long)w_need) + (long long)align256((long long)p_need);
        if (cur > need) need = cur;
    }
    return need;
}
extern "C" int64_t r2d_rad_gemm_iqr_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0);
    const long long N = r2d_geti_or(a, "N", 0);
    const long long K = r2d_geti_or(a, "K", 0);
    if (M < 33 || N < 128 || (N % 128) || K < kFK || (K % kFK)) return 0;
    const size_t w_need = std::min((size_t)N * (size_t)K, (size_t)(64ull << 20));
    const uint32_t ns_max = (uint32_t)std::min<size_t>((size_t)N, (w_need / (size_t)K) & ~127ull);
    const uint32_t sk = iqr_pf_sk((uint32_t)M, ns_max, (uint32_t)(K / kBlock));
    const size_t p_need = sk > 1u ? (size_t)sk * (size_t)M * (size_t)ns_max * sizeof(float) : 0u;
    return (int64_t)(align256((long long)w_need) + align256((long long)p_need));
}
