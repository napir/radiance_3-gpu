/* r2d_moe_device_test.cpp -- live RDNA2 (gfx103x) GPU verification for libr2d's MoE rows:
 *   - r2d_moe_gemm_q_i8   (i8a8h / i8a8, decode/prefill MT, token/sorted, a_group 128/256,
 *                          stacked & pointer tables, unequal N_odd/K_odd, parts 1/2, K tails,
 *                          drops, EP-split off[0]>0 / tail zeroing, nseg > 65535, Qwen4 shapes)
 *   - r2d_moe_gemm_q_iqr  (all 6 built trellis forms (2,15),(2,16),(3,16),(4,16),(5,16),(6,16),
 *                          layout/relayout/unrelayout + refusal checks, token/sorted, a_group
 *                          128/256, unequal classes, parts 1/2, EP-split off[0]>0, nseg > 65535)
 *   - r2d_moe_gemm_q_w4nl (w4nl64a8i8h, layout/relayout/unrelayout + wrong-table refusal,
 *                          token/sorted, a_group 64/128/256, unequal classes, parts 1/2, exact
 *                          int8-level check + bounded rel_l2 vs libref, EP-split, nseg > 65535)
 *   - r2d_gated_had_quant_i8g_g128 / r2d_gate_had_quant_i8g_g128 (group=128 vs libref)
 *   - r2d_moe_gemm_bf16   (EP-split off[0]>0 & tail-zeroing regression for shared r2d_moe.h)
 *
 * Pass <libr2d.so> <libref.so>. Skips cleanly (exit 77) when no gfx103x card is visible.
 */
#include "rad_abi.h"
#include "rad_encoding.h"
#include "rad_planes.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"
#include "../libr2d/r2d_codecs.h"
#include "../libr2d/r2d_iqr.h"
#include "../libr2d/r2d_w4nl.h"
#ifdef R2D_TEST_HAVE_GGML
#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace rad_devtest;

namespace {

int g_pass = 0;
int g_fail = 0;

void pass_msg(const char* tag) {
    ++g_pass;
    std::printf("PASS [%s]\n", tag);
}

void fail_msg(const char* tag, const char* msg) {
    ++g_fail;
    std::fprintf(stderr, "FAIL [%s]: %s\n", tag, msg);
}

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint32_t rng_u32() {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ull) >> 32);
}

float rng_f32(float lo = -1.0f, float hi = 1.0f) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0x00ffffffu) / (float)0x01000000u);
}

std::vector<int8_t> rand_i8(size_t n) {
    std::vector<int8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (int8_t)((int)(rng_u32() % 255u) - 127);
    return v;
}

std::vector<float> rand_f32(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng_f32(lo, hi);
    return v;
}

std::vector<uint16_t> rand_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rad_f32_to_bf16(rng_f32(lo, hi));
    return v;
}

const RadKernelInfo* find_row(const KernelPlugin& p, const char* name) {
    if (!p.count || !p.at) return nullptr;
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* r = p.at(i);
        if (r && r->name && std::strcmp(r->name, name) == 0) return r;
    }
    return nullptr;
}

const RadKernelInfo* find_op(const KernelPlugin& p, const char* op) {
    if (!p.count || !p.at) return nullptr;
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* r = p.at(i);
        if (r && r->op && std::strcmp(r->op, op) == 0) return r;
    }
    return nullptr;
}

struct DevPool {
    std::vector<void*> ptrs;
    template <class T>
    void* upload(const std::vector<T>& v) {
        void* p = nullptr;
        const size_t bytes = v.size() * sizeof(T);
        hipcheck(hipMalloc(&p, bytes ? bytes : 16), "pool malloc");
        ptrs.push_back(p);
        if (bytes) hipcheck(hipMemcpy(p, v.data(), bytes, hipMemcpyHostToDevice), "pool h2d");
        return p;
    }
    void* upload_raw(const void* data, size_t bytes) {
        void* p = nullptr;
        hipcheck(hipMalloc(&p, bytes ? bytes : 16), "pool malloc");
        ptrs.push_back(p);
        if (bytes) hipcheck(hipMemcpy(p, data, bytes, hipMemcpyHostToDevice), "pool h2d");
        return p;
    }
    ~DevPool() {
        for (void* p : ptrs) (void)hipFree(p);
    }
};

/* Build a valid routing (sorted_tok, expert_offset) with optional dropped slots. */
void make_routing(int64_t M, int64_t top_k, int64_t ne, bool drop_some,
                  std::vector<int32_t>& sorted, std::vector<int32_t>& off) {
    const int64_t T = M * top_k;
    std::vector<std::vector<int32_t>> buckets((size_t)ne);
    std::vector<int32_t> dropped;
    for (int64_t f = 0; f < T; ++f) {
        if (drop_some && (f % 7 == 3)) {
            dropped.push_back(-1);
        } else {
            const int64_t e = (int64_t)(rng_u32() % (uint32_t)ne);
            buckets[(size_t)e].push_back((int32_t)f);
        }
    }
    sorted.clear();
    sorted.reserve((size_t)T);
    off.assign((size_t)ne + 1, 0);
    for (int64_t e = 0; e < ne; ++e) {
        off[(size_t)e] = (int32_t)sorted.size();
        for (int32_t f : buckets[(size_t)e]) sorted.push_back(f);
    }
    off[(size_t)ne] = (int32_t)sorted.size();
    for (size_t i = 0; i < dropped.size(); ++i) sorted.push_back(-1);
}

/* Pack `n` uB-bit little-endian codes per row (libquant's sub-byte bit packing). */
std::vector<uint8_t> pack_bits_2d(const std::vector<uint8_t>& vals, int rows, int cols, int bits) {
    const size_t row_bytes = ((size_t)cols * (size_t)bits + 7u) / 8u;
    std::vector<uint8_t> out((size_t)rows * row_bytes, 0);
    const uint32_t mask = (1u << bits) - 1u;
    for (int r = 0; r < rows; ++r) {
        uint8_t* dst = out.data() + (size_t)r * row_bytes;
        for (int c = 0; c < cols; ++c) {
            const uint32_t v = (uint32_t)vals[(size_t)r * cols + c] & mask;
            const size_t bit = (size_t)c * (size_t)bits;
            const size_t by = bit >> 3;
            const unsigned sh = (unsigned)(bit & 7u);
            uint32_t cur = dst[by] | ((by + 1 < row_bytes ? (uint32_t)dst[by + 1] : 0u) << 8);
            cur |= v << sh;
            dst[by] = (uint8_t)(cur & 0xffu);
            if (by + 1 < row_bytes) dst[by + 1] = (uint8_t)((cur >> 8) & 0xffu);
        }
    }
    return out;
}

double rel_l2_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b,
                   size_t rows, size_t cols, size_t ld) {
    double num = 0.0, den = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            const double x = (double)rad_bf16_to_f32(a[r * ld + c]);
            const double y = (double)rad_bf16_to_f32(b[r * ld + c]);
            const double d = x - y;
            num += d * d;
            den += y * y;
        }
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

bool compare_bf16_exact(const char* tag, const std::vector<uint16_t>& got,
                        const std::vector<uint16_t>& ref, size_t rows, size_t cols, size_t ld) {
    size_t bad = 0;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            const uint16_t g = got[r * ld + c], e = ref[r * ld + c];
            if (g != e) {
                if (bad < 4) {
                    std::fprintf(stderr, "  [%s] mismatch at (%zu,%zu): got=0x%04x (%g) ref=0x%04x (%g)\n",
                                 tag, r, c, g, (double)rad_bf16_to_f32(g), e, (double)rad_bf16_to_f32(e));
                }
                ++bad;
            }
        }
    }
    if (bad) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "%zu bf16 mismatches", bad);
        fail_msg(tag, buf);
        return false;
    }
    return true;
}

/* ================================================================== 1. r2d_moe_gemm_q_i8 */

void test_moe_i8(const KernelPlugin& r2d, const KernelPlugin& ref) {
    const RadKernelInfo* kr   = find_row(r2d, "r2d_moe_gemm_q_i8");
    const RadKernelInfo* kref = find_op(ref, "moe_gemm_q");
    if (!kr || !kref) { fail_msg("moe_i8_rows", "missing r2d_moe_gemm_q_i8 or ref_moe_gemm_q"); return; }

    struct Case {
        int64_t M, top_k, ne;
        int64_t N0, K0, N1, K1, parts;
        int64_t a_group;
        const char* dtype;
        bool a_sorted;
        bool ptr_table;
        bool drop_some;
        int64_t a_pad, y_pad;
        int64_t ep_lo, ep_hi_trim; /* if ep_lo > 0, test sub-slice off[0]=ep_lo and off[ne]=T-ep_hi_trim */
        const char* tag;
    };

    const Case cases[] = {
        /* Qwen4-35B-A3B decode & prefill shapes (256 experts, top-8, hidden 2048, ff 512) */
        {  1, 8, 256, 1024, 2048, 1024, 2048, 2, 128, "i8a8h", false, true,  false, 0, 0, 0, 0, "i8_qwen4_dec_gu" },
        {  1, 8, 256, 2048,  512, 2048,  512, 1, 128, "i8a8h", true,  true,  false, 0, 0, 0, 0, "i8_qwen4_dec_dn" },
        { 32, 8, 256, 1024, 2048, 1024, 2048, 2, 128, "i8a8h", false, true,  true,  0, 0, 0, 0, "i8_qwen4_pre_gu" },
        { 32, 8, 256, 2048,  512, 2048,  512, 1, 128, "i8a8h", true,  true,  true,  0, 0, 0, 0, "i8_qwen4_pre_dn" },
        /* MT ladder (1, 2, 4, 8, 16) + runs longer than MT=16 */
        { 40, 4,   4,  128,  256,  128,  256, 1, 128, "i8a8h", false, false, false, 0, 0, 0, 0, "i8_long_runs_mt16" },
        /* Unequal parity classes, parts=2, a_group=256, dtype=i8a8, odd N, K tail, unaligned pitches */
        {  3, 4,   6,  134,  300,   70,  196, 2, 128, "i8a8",  false, true,  true,  5, 3, 0, 0, "i8_unequal_ktail_unaligned" },
        {  4, 4,   5,  192,  512,   96,  256, 2, 256, "i8a8h", true,  false, true,  3, 5, 0, 0, "i8_ag256_sorted_stacked" },
        {  2, 2,   1,   37,  256,   37,  256, 1, 256, "i8a8h", false, false, false, 0, 0, 0, 0, "i8_ne1_oddN" },
        /* EP-split / cohort-split: off[0] > 0 untouched, [off[0], off[ne]) computed, [off[ne], T) zeroed */
        {  8, 4,   6,  128,  256,   64,  256, 2, 128, "i8a8h", false, true,  false, 0, 4, 7, 5, "i8_epsplit_off0_and_tail_tok" },
        { 12, 4,   8,  160,  256,  160,  256, 1, 128, "i8a8h", true,  false, false, 0, 0, 11, 9, "i8_epsplit_off0_and_tail_srt" },
    };

    for (const auto& c : cases) {
        const int64_t T = c.M * c.top_k;
        const int64_t N = std::max(c.N0, c.N1);
        const int64_t K = std::max(c.K0, c.K1);
        const int64_t AR = c.a_sorted ? T : c.M;
        const int64_t a_ld = K + c.a_pad;
        const int64_t y_ld = N + c.y_pad;
        const int64_t sa_c = (K + c.a_group - 1) / c.a_group;
        const int64_t ne0 = (c.ne + 1) / 2;
        const int64_t ne1 = c.ne / 2;
        const int64_t g0 = (c.K0 + 127) / 128;
        const int64_t g1 = (c.K1 + 127) / 128;

        std::vector<int32_t> h_sorted, h_off;
        if (c.ep_lo > 0) {
            /* Construct cohort window [ep_lo, T - ep_hi_trim) over the c.ne experts. */
            const int64_t live = T - c.ep_lo - c.ep_hi_trim;
            h_sorted.assign((size_t)T, -1);
            for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
            h_off.assign((size_t)c.ne + 1, (int32_t)c.ep_lo);
            int64_t cur = c.ep_lo;
            for (int64_t e = 0; e < c.ne; ++e) {
                h_off[(size_t)e] = (int32_t)cur;
                const int64_t share = (e + 1 == c.ne) ? (c.ep_lo + live - cur)
                                                      : (live / c.ne + (e < (live % c.ne) ? 1 : 0));
                cur += share;
            }
            h_off[(size_t)c.ne] = (int32_t)cur;
        } else {
            make_routing(c.M, c.top_k, c.ne, c.drop_some, h_sorted, h_off);
        }

        auto hA  = rand_i8((size_t)(AR * a_ld));
        auto hAS = rand_f32((size_t)(AR * sa_c), 0.005f, 0.03f);
        auto hW0 = rand_i8((size_t)(ne0 * c.N0 * c.K0));
        auto hS0 = rand_bf16((size_t)(ne0 * c.N0 * g0), 0.004f, 0.025f);
        auto hW1 = rand_i8((size_t)(std::max<int64_t>(1, ne1) * c.N1 * c.K1));
        auto hS1 = rand_bf16((size_t)(std::max<int64_t>(1, ne1) * c.N1 * g1), 0.004f, 0.025f);

        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("N", c.N0), RAD_INT("K", c.K0),
            RAD_INT("N_odd", c.N1), RAD_INT("K_odd", c.K1), RAD_INT("parts", c.parts),
            RAD_INT("n_expert", c.ne), RAD_INT("top_k", c.top_k),
            RAD_INT("group", 128), RAD_INT("a_group", c.a_group),
            RAD_STR("a_order", c.a_sorted ? "sorted" : "token"),
            RAD_STR("dtype", c.dtype),
        };

        constexpr uint16_t kSentinel = 0xBEEFu;
        std::vector<uint16_t> hY_ref((size_t)(T * y_ld), kSentinel);
        {
            RadTensor ts[9] = {
                tens(hA.data(), RAD_I8, {AR, K}, {a_ld, 1}),
                tens(hAS.data(), RAD_F32, {AR, sa_c}),
                tens(hW0.data(), RAD_I8, {ne0, c.N0, c.K0}),
                tens(hS0.data(), RAD_BF16, {ne0, c.N0, g0}),
                tens(h_sorted.data(), RAD_I32, {T}),
                tens(h_off.data(), RAD_I32, {c.ne + 1}),
                tens(hW1.data(), RAD_I8, {std::max<int64_t>(1, ne1), c.N1, c.K1}),
                tens(hS1.data(), RAD_BF16, {std::max<int64_t>(1, ne1), c.N1, g1}),
                tens(hY_ref.data(), RAD_BF16, {T, N}, {y_ld, 1}),
            };
            RadArgs a{};
            a.t = ts; a.n_t = 9; a.p = ps; a.n_p = (int)(sizeof ps / sizeof *ps);
            const int rc = kref->launch(&a, nullptr);
            if (rc != RAD_OK) { fail_msg(c.tag, "libref failed"); continue; }
        }

        DevPool pool;
        void* dA  = pool.upload(hA);
        void* dAS = pool.upload(hAS);
        void* dST = pool.upload(h_sorted);
        void* dOF = pool.upload(h_off);
        std::vector<uint16_t> hY_init((size_t)(T * y_ld), kSentinel);
        Device<uint16_t> dY(hY_init);

        RadTensor tW0{}, tS0{}, tW1{}, tS1{};
        if (c.ptr_table) {
            std::vector<void*> pW0((size_t)ne0), pS0((size_t)ne0);
            for (int64_t i = 0; i < ne0; ++i) {
                pW0[(size_t)i] = pool.upload_raw(hW0.data() + i * c.N0 * c.K0, (size_t)(c.N0 * c.K0));
                pS0[(size_t)i] = pool.upload_raw(hS0.data() + i * c.N0 * g0, (size_t)(c.N0 * g0 * 2));
            }
            tW0 = tens(pool.upload(pW0), RAD_I8, {ne0, c.N0, c.K0}, {0, c.K0, 1});
            tS0 = tens(pool.upload(pS0), RAD_BF16, {ne0, c.N0, g0}, {0, g0, 1});

            const int64_t n1 = std::max<int64_t>(1, ne1);
            std::vector<void*> pW1((size_t)n1), pS1((size_t)n1);
            for (int64_t i = 0; i < n1; ++i) {
                pW1[(size_t)i] = pool.upload_raw(hW1.data() + i * c.N1 * c.K1, (size_t)(c.N1 * c.K1));
                pS1[(size_t)i] = pool.upload_raw(hS1.data() + i * c.N1 * g1, (size_t)(c.N1 * g1 * 2));
            }
            tW1 = tens(pool.upload(pW1), RAD_I8, {n1, c.N1, c.K1}, {0, c.K1, 1});
            tS1 = tens(pool.upload(pS1), RAD_BF16, {n1, c.N1, g1}, {0, g1, 1});
        } else {
            tW0 = tens(pool.upload(hW0), RAD_I8, {ne0, c.N0, c.K0});
            tS0 = tens(pool.upload(hS0), RAD_BF16, {ne0, c.N0, g0});
            const int64_t n1 = std::max<int64_t>(1, ne1);
            tW1 = tens(pool.upload(hW1), RAD_I8, {n1, c.N1, c.K1});
            tS1 = tens(pool.upload(hS1), RAD_BF16, {n1, c.N1, g1});
        }

        RadTensor ts[9] = {
            tens(dA, RAD_I8, {AR, K}, {a_ld, 1}),
            tens(dAS, RAD_F32, {AR, sa_c}),
            tW0, tS0,
            tens(dST, RAD_I32, {T}),
            tens(dOF, RAD_I32, {c.ne + 1}),
            tW1, tS1,
            tens(dY.p, RAD_BF16, {T, N}, {y_ld, 1}),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 9; a.p = ps; a.n_p = (int)(sizeof ps / sizeof *ps);
        const int rc = kr->launch(&a, nullptr);
        if (rc != RAD_OK) { fail_msg(c.tag, "r2d launch failed"); continue; }
        hipcheck(hipDeviceSynchronize(), c.tag);
        auto hY_got = dY.get();

        if (!compare_bf16_exact(c.tag, hY_got, hY_ref, (size_t)T, (size_t)N, (size_t)y_ld)) continue;
        /* Verify padding columns and rows below off[0] kept sentinel untouched. */
        bool pad_ok = true;
        for (int64_t r = 0; r < T && pad_ok; ++r) {
            for (int64_t col = N; col < y_ld; ++col) {
                if (hY_got[(size_t)(r * y_ld + col)] != kSentinel) { pad_ok = false; break; }
            }
            if (r < c.ep_lo) {
                for (int64_t col = 0; col < N; ++col) {
                    if (hY_got[(size_t)(r * y_ld + col)] != kSentinel) { pad_ok = false; break; }
                }
            }
        }
        if (!pad_ok) { fail_msg(c.tag, "sentinel corrupted in pad or pre-off[0] rows"); continue; }
        pass_msg(c.tag);
    }

    /* Large-grid stress test: nseg > 65535 (tests that segment tiles are on gridDim.x, not y).
     * M = 530000, top_k = 2 => T = 1,060,000, ne = 4 => mt = 16, nseg = 66250 + 4 + 1 = 66255 > 65535.
     * Expert 0 owns rows [0, 1059984) (66249 tiles) and expert 3 owns [1059984, 1060000) (tile 66249,
     * well past 65535!). */
    {
        const char* tag = "i8_large_grid_nseg_gt_65535";
        const int64_t M = 530000, top_k = 2, T = M * top_k, ne = 4, N = 32, K = 128;
        std::vector<int8_t> hA((size_t)(M * K), 0);
        std::vector<float> hAS((size_t)M, 1.0f);
        /* Fill last 8 tokens (rows 529992..529999) with non-zero data. */
        for (int64_t t = M - 8; t < M; ++t)
            for (int64_t k = 0; k < K; ++k) hA[(size_t)(t * K + k)] = (int8_t)((t + k) % 17 - 8);
        std::vector<int32_t> h_sorted((size_t)T, 0);
        for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
        std::vector<int32_t> h_off = { 0, (int32_t)(T - 16), (int32_t)(T - 16), (int32_t)(T - 16), (int32_t)T };
        auto hW0 = rand_i8((size_t)(2 * N * K));
        auto hS0 = rand_bf16((size_t)(2 * N), 0.01f, 0.05f);
        auto hW1 = rand_i8((size_t)(2 * N * K));
        auto hS1 = rand_bf16((size_t)(2 * N), 0.01f, 0.05f);

        DevPool pool;
        void* dA  = pool.upload(hA);
        void* dAS = pool.upload(hAS);
        void* dST = pool.upload(h_sorted);
        void* dOF = pool.upload(h_off);
        void* dW0 = pool.upload(hW0);
        void* dS0 = pool.upload(hS0);
        void* dW1 = pool.upload(hW1);
        void* dS1 = pool.upload(hS1);
        void* dY = nullptr;
        hipcheck(hipMalloc(&dY, (size_t)(T * N * 2)), tag);
        hipcheck(hipMemset(dY, 0x5A, (size_t)(T * N * 2)), tag);

        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
            RAD_INT("group", 128), RAD_INT("a_group", 128),
            RAD_STR("a_order", "token"), RAD_STR("dtype", "i8a8h"),
        };
        RadTensor ts[9] = {
            tens(dA, RAD_I8, {M, K}), tens(dAS, RAD_F32, {M, 1}),
            tens(dW0, RAD_I8, {2, N, K}), tens(dS0, RAD_BF16, {2, N, 1}),
            tens(dST, RAD_I32, {T}), tens(dOF, RAD_I32, {ne + 1}),
            tens(dW1, RAD_I8, {2, N, K}), tens(dS1, RAD_BF16, {2, N, 1}),
            tens(dY, RAD_BF16, {T, N}),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 9; a.p = ps; a.n_p = (int)(sizeof ps / sizeof *ps);
        const int rc = kr->launch(&a, nullptr);
        if (rc != RAD_OK) {
            (void)hipFree(dY);
            fail_msg(tag, "launch failed on nseg > 65535");
        } else {
            hipcheck(hipDeviceSynchronize(), tag);
            /* Download and check the final 16 rows (tile index 66249 > 65535, expert 3 = class 1 entry 1). */
            std::vector<uint16_t> tail((size_t)(16 * N));
            hipcheck(hipMemcpy(tail.data(), (const uint16_t*)dY + (size_t)(T - 16) * N,
                               tail.size() * 2, hipMemcpyDeviceToHost), tag);
            (void)hipFree(dY);
            std::vector<uint16_t> expect((size_t)(16 * N));
            for (int r = 0; r < 16; ++r) {
                const int64_t tok = (T - 16 + r) / top_k;
                for (int n = 0; n < N; ++n) {
                    int32_t sub = 0;
                    for (int k = 0; k < K; ++k)
                        sub += (int32_t)hA[(size_t)(tok * K + k)] * (int32_t)hW1[(size_t)((1 * N + n) * K + k)];
                    const float acc = ((float)sub * hAS[(size_t)tok]) * rad_bf16_to_f32(hS1[(size_t)(1 * N + n)]);
                    expect[(size_t)(r * N + n)] = rad_f32_to_bf16(acc);
                }
            }
            if (compare_bf16_exact(tag, tail, expect, 16, (size_t)N, (size_t)N)) pass_msg(tag);
        }
    }
}

/* ================================================================== 2. r2d_moe_gemm_q_iqr */

struct IqrExpert {
    int N, K, B, L, run;
    RadEncoding enc{};
    uint32_t coeff[2];
    std::vector<uint8_t> raw_codes;   /* [N, K] unpacked 0..(1<<B)-1 */
    std::vector<uint8_t> packed;      /* bit-packed uB codes */
    std::vector<int8_t> book;         /* [1<<L] */
    std::vector<float> row_s, col_s;  /* [N], [K/128] */

    IqrExpert(int N_, int K_, int B_, int L_, int run_, unsigned seed)
        : N(N_), K(K_), B(B_), L(L_), run(run_),
          coeff{ (0x19660du + 2u * seed) & 0xffffffu, 0x3c6ef35fu - seed },
          raw_codes((size_t)N_ * K_), book(1u << L_), row_s((size_t)N_), col_s((size_t)(K_ / 128)) {
        const uint32_t code_dt = (B == 2) ? RAD_U2 : (B == 3) ? RAD_U3 : (B == 4) ? RAD_U4 :
                                 (B == 5) ? RAD_U5 : RAD_U6;
        rad_enc_copy_str(enc.scheme, "trellis");
        rad_enc_copy_str(enc.transform, "fwht128");
        rad_enc_add_plane(&enc, "codes", code_dt, 1, 1);
        rad_enc_add_table(&enc, "trellis", RAD_I8, (int64_t)(1u << L), 1);
        enc.plane[1].block[0] = run;
        enc.plane[1].block[1] = 1;
        rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&enc, "scale", RAD_F32, 1, 0);
        rad_enc_add_plane(&enc, "scale.col", RAD_F32, 0, 128);

        for (uint32_t st = 0; st < (1u << L); ++st) {
            const uint32_t h = ((st & 0xffffffu) * coeff[0] + coeff[1]) & 0x3f3f3f3fu;
            int sum = -126;
            for (int sh = 0; sh < 32; sh += 8) sum += (int)((h >> sh) & 0xffu);
            book[st] = (int8_t)sum;
        }
        uint32_t r = seed * 747796405u + 2891336453u;
        const uint32_t mask = (1u << B) - 1u;
        for (auto& c : raw_codes) {
            r = 1664525u * r + 1013904223u;
            c = (uint8_t)((r >> 24) & mask);
        }
        packed = pack_bits_2d(raw_codes, N, K, B);
        for (int i = 0; i < N; ++i) row_s[(size_t)i] = (float)(1 + ((i + (int)seed) % 13)) / 97.0f;
        for (int g = 0; g < K / 128; ++g) col_s[(size_t)g] = (float)(2 + ((g + (int)seed) % 9)) / 53.0f;
    }

    uint32_t code_dtype() const { return enc.plane[0].dtype; }

    std::array<RadTensor, 5> planes() {
        return {
            tens(packed.data(), code_dtype(), {N, K}),
            tens(book.data(), RAD_I8, {(int64_t)(1u << L), 1}),
            tens(coeff, RAD_U32, {2, 1}),
            tens(row_s.data(), RAD_F32, {N, 1}),
            tens(col_s.data(), RAD_F32, {1, K / 128}),
        };
    }

    /* Scalar reference decode of the tail-biting trellis over `run` rows. */
    std::vector<int8_t> decode_scalar() const {
        std::vector<int8_t> out((size_t)N * K);
        const uint32_t st_mask = (1u << L) - 1u;
        const int tail_rows = (L - 1) / B + 1;
        for (int c = 0; c < K; ++c) {
            for (int r0 = 0; r0 < N; r0 += run) {
                /* Tail-biting: row `r` carries its own B-bit code lowest, followed by rows r+1, r+2...
                 * wrapping within [r0, r0 + run) -- wait: verify direction against rad_iqr_layout.h!
                 * In rad_iqr_layout.h, bottom-up position q = 15 - rw has row 15 first, row 0 last,
                 * followed by the previous tile (tile rt - 1, or run_end - 1 at rt = 0).
                 * So state at row `r` holds code(r) at bits [0..B-1], code(r-1) at [B..2B-1], ...
                 * wrapping modulo `run`! */
                for (int i = 0; i < run; ++i) {
                    uint32_t st = 0;
                    int bit = 0;
                    for (int step = 0; step < tail_rows && bit < L; ++step) {
                        const int rr = r0 + ((i - step + run * 4) % run);
                        const uint32_t cd = raw_codes[(size_t)rr * K + c];
                        st |= (cd << bit);
                        bit += B;
                    }
                    st &= st_mask;
                    out[(size_t)(r0 + i) * K + c] = book[st];
                }
            }
        }
        return out;
    }
};

void test_moe_iqr(const KernelPlugin& r2d) {
    const RadKernelInfo* kr = find_row(r2d, "r2d_moe_gemm_q_iqr");
    if (!kr || !kr->layout || !kr->relayout || !kr->unrelayout) {
        fail_msg("moe_iqr_row", "missing r2d_moe_gemm_q_iqr or layout hooks");
        return;
    }

    /* 2a. Layout/relayout/unrelayout round-trip and refusal checks */
    {
        const char* tag = "iqr_layout_hooks_and_refusal";
        IqrExpert ex(128, 256, 4, 16, 128, 11);
        const RadParam ps[] = {
            RAD_INT("M", 2), RAD_INT("N", 128), RAD_INT("K", 256),
            RAD_INT("n_expert", 4), RAD_INT("top_k", 2), RAD_INT("group", 128),
            RAD_INT("a_group", 128), RAD_INT("parts", 1),
            RAD_STR("dtype", "i8a8h"), RAD_STR("a_order", "token"),
        };
        const int n_ps = (int)(sizeof ps / sizeof *ps);
        auto pl = ex.planes();
        const int sel_w[3] = { 0, 1, 2 };
        const int sel_s[2] = { 3, 4 };
        RadLayout lw{}, ls{};
        bool ok = (kr->layout(ps, n_ps, 2, &ex.enc, sel_w, pl.data(), 3, &lw) == RAD_OK) &&
                  (kr->layout(ps, n_ps, 3, &ex.enc, sel_s, pl.data() + 3, 2, &ls) == RAD_OK);
        if (ok) {
            std::vector<uint8_t> bw((size_t)lw.bytes), bs((size_t)ls.bytes);
            ok = (kr->relayout(ps, n_ps, 2, &ex.enc, sel_w, pl.data(), 3, bw.data(), lw.bytes) == RAD_OK) &&
                 (kr->relayout(ps, n_ps, 3, &ex.enc, sel_s, pl.data() + 3, 2, bs.data(), ls.bytes) == RAD_OK);
            /* Unrelayout round-trip */
            std::vector<uint8_t> u_codes(ex.packed.size(), 0);
            std::vector<int8_t>  u_book(ex.book.size(), 0);
            uint32_t u_coeff[2] = { 0, 0 };
            std::vector<float> u_row(ex.row_s.size(), 0.0f), u_col(ex.col_s.size(), 0.0f);
            RadTensor upl[5] = {
                tens(u_codes.data(), ex.code_dtype(), {ex.N, ex.K}),
                tens(u_book.data(), RAD_I8, {(int64_t)(1u << ex.L), 1}),
                tens(u_coeff, RAD_U32, {2, 1}),
                tens(u_row.data(), RAD_F32, {ex.N, 1}),
                tens(u_col.data(), RAD_F32, {1, ex.K / 128}),
            };
            ok = ok &&
                 (kr->unrelayout(ps, n_ps, 2, &ex.enc, sel_w, bw.data(), lw.bytes, upl, 3) == RAD_OK) &&
                 (kr->unrelayout(ps, n_ps, 3, &ex.enc, sel_s, bs.data(), ls.bytes, upl + 3, 2) == RAD_OK) &&
                 (u_codes == ex.packed) &&
                 (u_coeff[0] == ex.coeff[0] && u_coeff[1] == ex.coeff[1]) &&
                 (u_row == ex.row_s) && (u_col == ex.col_s);
        }
        /* Must refuse plain int8 encoding (2 planes, scheme="affine") */
        RadEncoding plain{};
        rad_enc_copy_str(plain.scheme, "affine");
        rad_enc_copy_str(plain.transform, "fwht128");
        rad_enc_add_plane(&plain, "codes", RAD_I8, 1, 1);
        rad_enc_add_plane(&plain, "scale", RAD_BF16, 1, 128);
        RadTensor ppl[2] = {
            tens(nullptr, RAD_I8, {128, 256}),
            tens(nullptr, RAD_BF16, {128, 2}),
        };
        const int sel_p[1] = { 0 };
        RadLayout lbad{};
        const int rc_plain = kr->layout(ps, n_ps, 2, &plain, sel_p, ppl, 1, &lbad);
        if (!ok || rc_plain == RAD_OK) fail_msg(tag, "round-trip or plain-i8 refusal failed");
        else pass_msg(tag);
    }

    /* 2b. All 6 built forms + geometries + EP-split off[0]>0 + tail zeroing */
    struct Case {
        int B, L, run;
        int64_t M, top_k, ne;
        int64_t N0, K0, N1, K1, parts, a_group;
        bool a_sorted, drop_some;
        int64_t ep_lo, ep_hi_trim;
        const char* tag;
    };
    const Case cases[] = {
        { 2, 15, 128,  1, 4,  6,  256,  512,  256,  512, 2, 128, false, false, 0, 0, "iqr_b2_l15_dec" },
        { 2, 16, 128,  2, 4,  6,  256,  512,  128,  256, 2, 128, false, true,  0, 0, "iqr_b2_l16_unequal" },
        { 3, 16, 128,  4, 4,  4,  256,  512,  256,  512, 1, 256, true,  true,  0, 0, "iqr_b3_l16_sorted_ag256" },
        { 4, 16, 128,  1, 8, 16, 1024, 2048, 1024, 2048, 2, 128, false, false, 0, 0, "iqr_b4_l16_qwen4_gu_dec" },
        { 5, 16, 128,  8, 8, 16, 2048,  512, 2048,  512, 1, 128, true,  true,  0, 0, "iqr_b5_l16_qwen4_dn_mt4" },
        { 6, 16, 256, 32, 4,  4,  256,  512,  256,  512, 1, 128, false, true,  0, 0, "iqr_b6_l16_run256_mt16" },
        { 4, 16, 128,  8, 4,  6,  256,  256,  128,  256, 2, 128, false, false, 7, 5, "iqr_epsplit_off0_tail" },
    };

    const int sel_w[3] = { 0, 1, 2 };
    const int sel_s[2] = { 3, 4 };
    constexpr uint16_t kSentinel = 0xBEEFu;

    for (const auto& c : cases) {
        const int64_t T = c.M * c.top_k;
        const int64_t N = std::max(c.N0, c.N1);
        const int64_t K = std::max(c.K0, c.K1);
        const int64_t AR = c.a_sorted ? T : c.M;
        const int64_t sa_c = K / c.a_group;
        const int64_t ne0 = (c.ne + 1) / 2;
        const int64_t ne1 = c.ne / 2;

        std::vector<int32_t> h_sorted, h_off;
        if (c.ep_lo > 0) {
            const int64_t live = T - c.ep_lo - c.ep_hi_trim;
            h_sorted.resize((size_t)T);
            for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
            h_off.assign((size_t)c.ne + 1, (int32_t)c.ep_lo);
            int64_t cur = c.ep_lo;
            for (int64_t e = 0; e < c.ne; ++e) {
                h_off[(size_t)e] = (int32_t)cur;
                const int64_t share = (e + 1 == c.ne) ? (c.ep_lo + live - cur)
                                                      : (live / c.ne + (e < (live % c.ne) ? 1 : 0));
                cur += share;
            }
            h_off[(size_t)c.ne] = (int32_t)cur;
        } else {
            make_routing(c.M, c.top_k, c.ne, c.drop_some, h_sorted, h_off);
        }

        auto hA  = rand_i8((size_t)(AR * K));
        auto hAS = rand_f32((size_t)(AR * sa_c), 0.004f, 0.025f);

        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("N", c.N0), RAD_INT("K", c.K0),
            RAD_INT("N_odd", c.N1), RAD_INT("K_odd", c.K1), RAD_INT("parts", c.parts),
            RAD_INT("n_expert", c.ne), RAD_INT("top_k", c.top_k),
            RAD_INT("group", 128), RAD_INT("a_group", c.a_group),
            RAD_STR("a_order", c.a_sorted ? "sorted" : "token"),
            RAD_STR("dtype", "i8a8h"),
        };
        const int n_ps = (int)(sizeof ps / sizeof *ps);

        DevPool pool;
        std::vector<void*> pW[2], pS[2];
        pW[0].resize((size_t)ne0); pS[0].resize((size_t)ne0);
        pW[1].resize((size_t)std::max<int64_t>(1, ne1));
        pS[1].resize((size_t)std::max<int64_t>(1, ne1));
        uint32_t w_dt = 0, s_dt = 0;

        std::vector<IqrExpert> experts;
        experts.reserve((size_t)c.ne);
        std::vector<std::vector<int8_t>> decoded((size_t)c.ne);
        bool layout_ok = true;

        for (int64_t e = 0; e < c.ne; ++e) {
            const int q = (int)(e & 1);
            const int64_t nq = q ? c.N1 : c.N0;
            const int64_t kq = q ? c.K1 : c.K0;
            const int port = q ? 6 : 2;
            experts.emplace_back((int)nq, (int)kq, c.B, c.L, c.run, (unsigned)(100 + e));
            IqrExpert& ex = experts.back();
            decoded[(size_t)e] = ex.decode_scalar();
            auto pl = ex.planes();
            RadLayout lw{}, ls{};
            if (kr->layout(ps, n_ps, port, &ex.enc, sel_w, pl.data(), 3, &lw) != RAD_OK ||
                kr->layout(ps, n_ps, port + 1, &ex.enc, sel_s, pl.data() + 3, 2, &ls) != RAD_OK) {
                layout_ok = false; break;
            }
            std::vector<uint8_t> bw((size_t)lw.bytes), bs((size_t)ls.bytes);
            if (kr->relayout(ps, n_ps, port, &ex.enc, sel_w, pl.data(), 3, bw.data(), lw.bytes) != RAD_OK ||
                kr->relayout(ps, n_ps, port + 1, &ex.enc, sel_s, pl.data() + 3, 2, bs.data(), ls.bytes) != RAD_OK) {
                layout_ok = false; break;
            }
            w_dt = lw.dtype;
            s_dt = ls.dtype;
            pW[q][(size_t)(e >> 1)] = pool.upload(bw);
            pS[q][(size_t)(e >> 1)] = pool.upload(bs);
        }
        if (!layout_ok) { fail_msg(c.tag, "IQR layout/relayout failed"); continue; }

        /* Scalar reference matching r4d/r3d/r2d moe_iqr chain: fmaf((float)sub, fb * sa, acc), then * rsf. */
        std::vector<uint16_t> hY_ref((size_t)(T * N), kSentinel);
        const int64_t fy = N / c.parts;
        const int a_shift = (c.a_group == 256) ? 1 : 0;
        const int64_t row_lo = std::max<int64_t>(0, std::min<int64_t>(T, h_off[0]));
        const int64_t row_hi = std::max<int64_t>(row_lo, std::min<int64_t>(T, h_off[(size_t)c.ne]));
        for (int64_t i = row_lo; i < T; ++i) {
            std::fill_n(hY_ref.data() + i * N, N, (uint16_t)0);
            if (i >= row_hi) continue;
            const int32_t f = h_sorted[(size_t)i];
            if (f < 0) continue;
            const int64_t tok = c.a_sorted ? i : (f / c.top_k);
            if (tok >= AR) continue;
            int64_t e = 0;
            while (e + 1 < c.ne && h_off[(size_t)(e + 1)] <= i) ++e;
            const IqrExpert& ex = experts[(size_t)e];
            const auto& Wd = decoded[(size_t)e];
            const int64_t fc = ex.N / c.parts;
            const int64_t nkb = ex.K / 128;
            for (int64_t pp = 0; pp < c.parts; ++pp) {
                for (int64_t jj = 0; jj < fc; ++jj) {
                    const int64_t wr = pp * fc + jj;
                    float acc = 0.0f;
                    for (int64_t g = 0; g < nkb; ++g) {
                        int32_t sub = 0;
                        for (int k = 0; k < 128; ++k)
                            sub += (int32_t)hA[(size_t)(tok * K + g * 128 + k)] *
                                   (int32_t)Wd[(size_t)(wr * ex.K + g * 128 + k)];
                        const float sa = hAS[(size_t)(tok * sa_c + (g >> a_shift))];
                        acc = std::fmaf((float)sub, ex.col_s[(size_t)g] * sa, acc);
                    }
                    hY_ref[(size_t)(i * N + pp * fy + jj)] = rad_f32_to_bf16(acc * ex.row_s[(size_t)wr]);
                }
            }
        }

        void* dA  = pool.upload(hA);
        void* dAS = pool.upload(hAS);
        void* dST = pool.upload(h_sorted);
        void* dOF = pool.upload(h_off);
        std::vector<uint16_t> hY_init((size_t)(T * N), kSentinel);
        Device<uint16_t> dY(hY_init);

        const int64_t n1 = std::max<int64_t>(1, ne1);
        RadTensor ts[9] = {
            tens(dA, RAD_I8, {AR, K}),
            tens(dAS, RAD_F32, {AR, sa_c}),
            tens(pool.upload(pW[0]), w_dt, {ne0, c.N0, c.K0}, {0, c.K0, 1}),
            tens(pool.upload(pS[0]), s_dt, {ne0, c.N0, c.K0 / 128}, {0, c.K0 / 128, 1}),
            tens(dST, RAD_I32, {T}),
            tens(dOF, RAD_I32, {c.ne + 1}),
            tens(pool.upload(pW[1]), w_dt, {n1, c.N1, c.K1}, {0, c.K1, 1}),
            tens(pool.upload(pS[1]), s_dt, {n1, c.N1, c.K1 / 128}, {0, c.K1 / 128, 1}),
            tens(dY.p, RAD_BF16, {T, N}),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 9; a.p = ps; a.n_p = n_ps;
        const int rc = kr->launch(&a, nullptr);
        if (rc != RAD_OK) { fail_msg(c.tag, "r2d IQR launch failed"); continue; }
        hipcheck(hipDeviceSynchronize(), c.tag);
        auto hY_got = dY.get();
        if (compare_bf16_exact(c.tag, hY_got, hY_ref, (size_t)T, (size_t)N, (size_t)N)) pass_msg(c.tag);
    }

    /* 2c. IQR large grid: nseg > 65535 */
    {
        const char* tag = "iqr_large_grid_nseg_gt_65535";
        const int64_t M = 530000, top_k = 2, T = M * top_k, ne = 2, N = 128, K = 128;
        std::vector<int8_t> hA((size_t)(M * K), 0);
        std::vector<float> hAS((size_t)M, 1.0f);
        for (int64_t t = M - 8; t < M; ++t)
            for (int64_t k = 0; k < K; ++k) hA[(size_t)(t * K + k)] = (int8_t)((t + k) % 19 - 9);
        std::vector<int32_t> h_sorted((size_t)T);
        for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
        std::vector<int32_t> h_off = { 0, (int32_t)(T - 16), (int32_t)T };

        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
            RAD_INT("group", 128), RAD_INT("a_group", 128),
            RAD_STR("a_order", "token"), RAD_STR("dtype", "i8a8h"),
        };
        const int n_ps = (int)(sizeof ps / sizeof *ps);

        DevPool pool;
        IqrExpert e0((int)N, (int)K, 4, 16, 128, 21), e1((int)N, (int)K, 4, 16, 128, 22);
        auto pack_ex = [&](IqrExpert& ex, int port, uint32_t& wdt, uint32_t& sdt, void*& dw, void*& ds) {
            auto pl = ex.planes();
            RadLayout lw{}, ls{};
            if (kr->layout(ps, n_ps, port, &ex.enc, sel_w, pl.data(), 3, &lw) != RAD_OK ||
                kr->layout(ps, n_ps, port + 1, &ex.enc, sel_s, pl.data() + 3, 2, &ls) != RAD_OK) return false;
            std::vector<uint8_t> bw((size_t)lw.bytes), bs((size_t)ls.bytes);
            if (kr->relayout(ps, n_ps, port, &ex.enc, sel_w, pl.data(), 3, bw.data(), lw.bytes) != RAD_OK ||
                kr->relayout(ps, n_ps, port + 1, &ex.enc, sel_s, pl.data() + 3, 2, bs.data(), ls.bytes) != RAD_OK) return false;
            wdt = lw.dtype; sdt = ls.dtype;
            dw = pool.upload(bw); ds = pool.upload(bs);
            return true;
        };
        uint32_t wdt = 0, sdt = 0;
        std::vector<void*> pw0(1), ps0(1), pw1(1), ps1(1);
        if (!pack_ex(e0, 2, wdt, sdt, pw0[0], ps0[0]) || !pack_ex(e1, 6, wdt, sdt, pw1[0], ps1[0])) {
            fail_msg(tag, "layout failed");
        } else {
            void* dA = pool.upload(hA);
            void* dAS = pool.upload(hAS);
            void* dST = pool.upload(h_sorted);
            void* dOF = pool.upload(h_off);
            void* dY = nullptr;
            hipcheck(hipMalloc(&dY, (size_t)(T * N * 2)), tag);
            hipcheck(hipMemset(dY, 0x5A, (size_t)(T * N * 2)), tag);
            RadTensor ts[9] = {
                tens(dA, RAD_I8, {M, K}), tens(dAS, RAD_F32, {M, 1}),
                tens(pool.upload(pw0), wdt, {1, N, K}, {0, K, 1}),
                tens(pool.upload(ps0), sdt, {1, N, 1}, {0, 1, 1}),
                tens(dST, RAD_I32, {T}), tens(dOF, RAD_I32, {ne + 1}),
                tens(pool.upload(pw1), wdt, {1, N, K}, {0, K, 1}),
                tens(pool.upload(ps1), sdt, {1, N, 1}, {0, 1, 1}),
                tens(dY, RAD_BF16, {T, N}),
            };
            RadArgs a{};
            a.t = ts; a.n_t = 9; a.p = ps; a.n_p = n_ps;
            const int rc = kr->launch(&a, nullptr);
            if (rc != RAD_OK) {
                (void)hipFree(dY);
                fail_msg(tag, "IQR launch failed on nseg > 65535");
            } else {
                hipcheck(hipDeviceSynchronize(), tag);
                std::vector<uint16_t> tail((size_t)(16 * N));
                hipcheck(hipMemcpy(tail.data(), (const uint16_t*)dY + (size_t)(T - 16) * N,
                                   tail.size() * 2, hipMemcpyDeviceToHost), tag);
                (void)hipFree(dY);
                auto Wd = e1.decode_scalar();
                std::vector<uint16_t> expect((size_t)(16 * N));
                for (int r = 0; r < 16; ++r) {
                    const int64_t tok = (T - 16 + r) / top_k;
                    for (int n = 0; n < N; ++n) {
                        int32_t sub = 0;
                        for (int k = 0; k < K; ++k)
                            sub += (int32_t)hA[(size_t)(tok * K + k)] * (int32_t)Wd[(size_t)(n * K + k)];
                        const float acc = std::fmaf((float)sub, e1.col_s[0] * hAS[(size_t)tok], 0.0f);
                        expect[(size_t)(r * N + n)] = rad_f32_to_bf16(acc * e1.row_s[(size_t)n]);
                    }
                }
                if (compare_bf16_exact(tag, tail, expect, 16, (size_t)N, (size_t)N)) pass_msg(tag);
            }
        }
    }
}

/* ================================================================== 3. r2d_moe_gemm_q_w4nl */

struct W4nlExpert {
    int N, K;
    RadEncoding enc{};
    std::vector<uint8_t> raw_codes;   /* [N, K] 0..15 */
    std::vector<uint8_t> packed;      /* [N, K/2] u4 */
    std::array<float, 16> table;
    std::vector<uint8_t> scales;      /* [N, K/64] fp8_e4m3 */
    float scale2;

    W4nlExpert(int N_, int K_, unsigned seed, bool bad_table = false)
        : N(N_), K(K_), raw_codes((size_t)N_ * K_), scales((size_t)N_ * (size_t)(K_ / 64)),
          scale2(r2d_w4nl::kScale2) {
        for (int i = 0; i < 16; ++i) table[(size_t)i] = r2d_w4nl::kTable[i];
        if (bad_table) table[0] = 1.25f;

        rad_enc_copy_str(enc.scheme, "codebook");
        rad_enc_copy_str(enc.transform, "fwht128");
        rad_enc_add_plane(&enc, "codes", RAD_U4, 1, 1);
        rad_enc_add_table(&enc, "table", RAD_F32, 1, 16);
        rad_enc_add_plane(&enc, "scale", RAD_F8E4M3, 1, 64);
        rad_enc_add_plane(&enc, "scale.1", RAD_F32, 0, 0);

        uint32_t r = seed * 747796405u + 2891336453u;
        for (auto& c : raw_codes) {
            r = 1664525u * r + 1013904223u;
            c = (uint8_t)((r >> 24) & 0xFu);
        }
        packed = pack_bits_2d(raw_codes, N, K, 4);
        for (auto& s : scales) {
            r = 1664525u * r + 1013904223u;
            const float f = 0.5f + 16.0f * (float)((r >> 16) & 0xffu) / 255.0f;
            s = f32_to_e4m3(f);
        }
    }

    std::array<RadTensor, 4> planes() {
        return {
            tens(packed.data(), RAD_U4, {N, K}),
            tens(table.data(), RAD_F32, {1, 16}),
            tens(scales.data(), RAD_F8E4M3, {N, K / 64}),
            tens(&scale2, RAD_F32, {1, 1}),
        };
    }
};

void test_moe_w4nl(const KernelPlugin& r2d, const KernelPlugin& ref) {
    const RadKernelInfo* kr   = find_row(r2d, "r2d_moe_gemm_q_w4nl");
    const RadKernelInfo* kref = find_op(ref, "moe_gemm_q");
    if (!kr || !kref || !kr->layout || !kr->relayout || !kr->unrelayout) {
        fail_msg("moe_w4nl_row", "missing r2d_moe_gemm_q_w4nl or ref_moe_gemm_q");
        return;
    }

    const int sel_w[2] = { 0, 1 };
    const int sel_s[2] = { 2, 3 };

    /* 3a. Layout/relayout/unrelayout round-trip + wrong codebook refusal */
    {
        const char* tag = "w4nl_layout_and_refusal";
        W4nlExpert good(64, 256, 7, false);
        W4nlExpert bad(64, 256, 8, true);
        const RadParam ps[] = {
            RAD_INT("M", 2), RAD_INT("N", 64), RAD_INT("K", 256),
            RAD_INT("n_expert", 4), RAD_INT("top_k", 2), RAD_INT("group", 128),
            RAD_INT("a_group", 128), RAD_INT("parts", 1),
            RAD_STR("dtype", "w4nl64a8i8h"), RAD_STR("a_order", "token"),
        };
        const int n_ps = (int)(sizeof ps / sizeof *ps);
        auto pl = good.planes();
        RadLayout lw{}, ls{};
        bool ok = (kr->layout(ps, n_ps, 2, &good.enc, sel_w, pl.data(), 2, &lw) == RAD_OK) &&
                  (kr->layout(ps, n_ps, 3, &good.enc, sel_s, pl.data() + 2, 2, &ls) == RAD_OK);
        if (ok) {
            std::vector<uint8_t> bw((size_t)lw.bytes), bs((size_t)ls.bytes);
            ok = (kr->relayout(ps, n_ps, 2, &good.enc, sel_w, pl.data(), 2, bw.data(), lw.bytes) == RAD_OK) &&
                 (kr->relayout(ps, n_ps, 3, &good.enc, sel_s, pl.data() + 2, 2, bs.data(), ls.bytes) == RAD_OK);
            std::vector<uint8_t> uc(good.packed.size(), 0), us(good.scales.size(), 0);
            std::array<float, 16> ut{};
            float us2 = 0.0f;
            RadTensor upl[4] = {
                tens(uc.data(), RAD_U4, {good.N, good.K}),
                tens(ut.data(), RAD_F32, {1, 16}),
                tens(us.data(), RAD_F8E4M3, {good.N, good.K / 64}),
                tens(&us2, RAD_F32, {1, 1}),
            };
            ok = ok &&
                 (kr->unrelayout(ps, n_ps, 2, &good.enc, sel_w, bw.data(), lw.bytes, upl, 2) == RAD_OK) &&
                 (kr->unrelayout(ps, n_ps, 3, &good.enc, sel_s, bs.data(), ls.bytes, upl + 2, 2) == RAD_OK) &&
                 (uc == good.packed) && (ut == good.table) && (us == good.scales) && (us2 == good.scale2);
        }
        /* Wrong codebook table must be refused at relayout. */
        auto bpl = bad.planes();
        RadLayout blw{};
        int rc_bad = RAD_OK;
        if (kr->layout(ps, n_ps, 2, &bad.enc, sel_w, bpl.data(), 2, &blw) == RAD_OK) {
            std::vector<uint8_t> bbw((size_t)blw.bytes);
            rc_bad = kr->relayout(ps, n_ps, 2, &bad.enc, sel_w, bpl.data(), 2, bbw.data(), blw.bytes);
        }
        if (!ok || rc_bad == RAD_OK) fail_msg(tag, "round-trip or bad-codebook refusal failed");
        else pass_msg(tag);
    }

    /* 3b. Kernel execution: token & sorted, a_group 64/128/256, unequal classes, parts 1/2, EP-split */
    struct Case {
        int64_t M, top_k, ne;
        int64_t N0, K0, N1, K1, parts, a_group;
        bool a_sorted, drop_some;
        int64_t ep_lo, ep_hi_trim;
        const char* tag;
    };
    const Case cases[] = {
        {  1, 8,  16, 1024, 512, 1024, 512, 2, 128, false, false, 0, 0, "w4nl_dec_token_parts2" },
        {  1, 8,  16,  512, 256,  512, 256, 1,  64, true,  false, 0, 0, "w4nl_dec_sorted_ag64" },
        {  4, 4,   6,  128, 512,   64, 256, 2, 256, false, true,  0, 0, "w4nl_unequal_ag256_token" },
        { 16, 4,   4,  128, 256,  128, 256, 1, 128, true,  true,  0, 0, "w4nl_mt16_sorted_drops" },
        {  8, 4,   6,  128, 256,   64, 256, 2, 128, false, false, 7, 5, "w4nl_epsplit_off0_tail" },
    };

    constexpr uint16_t kSentinel = 0xBEEFu;

    for (const auto& c : cases) {
        const int64_t T = c.M * c.top_k;
        const int64_t N = std::max(c.N0, c.N1);
        const int64_t K = std::max(c.K0, c.K1);
        const int64_t AR = c.a_sorted ? T : c.M;
        const int64_t sa_c = K / c.a_group;
        const int64_t ne0 = (c.ne + 1) / 2;
        const int64_t ne1 = c.ne / 2;

        std::vector<int32_t> h_sorted, h_off;
        if (c.ep_lo > 0) {
            const int64_t live = T - c.ep_lo - c.ep_hi_trim;
            h_sorted.resize((size_t)T);
            for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
            h_off.assign((size_t)c.ne + 1, (int32_t)c.ep_lo);
            int64_t cur = c.ep_lo;
            for (int64_t e = 0; e < c.ne; ++e) {
                h_off[(size_t)e] = (int32_t)cur;
                const int64_t share = (e + 1 == c.ne) ? (c.ep_lo + live - cur)
                                                      : (live / c.ne + (e < (live % c.ne) ? 1 : 0));
                cur += share;
            }
            h_off[(size_t)c.ne] = (int32_t)cur;
        } else {
            make_routing(c.M, c.top_k, c.ne, c.drop_some, h_sorted, h_off);
        }

        auto hA  = rand_i8((size_t)(AR * K));
        auto hAS = rand_f32((size_t)(AR * sa_c), 0.005f, 0.03f);

        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("N", c.N0), RAD_INT("K", c.K0),
            RAD_INT("N_odd", c.N1), RAD_INT("K_odd", c.K1), RAD_INT("parts", c.parts),
            RAD_INT("n_expert", c.ne), RAD_INT("top_k", c.top_k),
            RAD_INT("group", 128), RAD_INT("a_group", c.a_group),
            RAD_STR("a_order", c.a_sorted ? "sorted" : "token"),
            RAD_STR("dtype", "w4nl64a8i8h"),
        };
        const int n_ps = (int)(sizeof ps / sizeof *ps);

        DevPool pool;
        std::vector<W4nlExpert> experts;
        experts.reserve((size_t)c.ne);
        std::vector<std::vector<uint8_t>> host_w((size_t)c.ne), host_s((size_t)c.ne);
        std::vector<void*> hpW[2], hpS[2], dpW[2], dpS[2];
        hpW[0].resize((size_t)ne0); hpS[0].resize((size_t)ne0);
        dpW[0].resize((size_t)ne0); dpS[0].resize((size_t)ne0);
        const int64_t n1 = std::max<int64_t>(1, ne1);
        hpW[1].resize((size_t)n1); hpS[1].resize((size_t)n1);
        dpW[1].resize((size_t)n1); dpS[1].resize((size_t)n1);
        bool layout_ok = true;

        for (int64_t e = 0; e < c.ne; ++e) {
            const int q = (int)(e & 1);
            const int64_t nq = q ? c.N1 : c.N0;
            const int64_t kq = q ? c.K1 : c.K0;
            const int port = q ? 6 : 2;
            experts.emplace_back((int)nq, (int)kq, (unsigned)(300 + e), false);
            W4nlExpert& ex = experts.back();
            auto pl = ex.planes();
            RadLayout lw{}, ls{};
            if (kr->layout(ps, n_ps, port, &ex.enc, sel_w, pl.data(), 2, &lw) != RAD_OK ||
                kr->layout(ps, n_ps, port + 1, &ex.enc, sel_s, pl.data() + 2, 2, &ls) != RAD_OK) {
                layout_ok = false; break;
            }
            host_w[(size_t)e].resize((size_t)lw.bytes);
            host_s[(size_t)e].resize((size_t)ls.bytes);
            if (kr->relayout(ps, n_ps, port, &ex.enc, sel_w, pl.data(), 2, host_w[(size_t)e].data(), lw.bytes) != RAD_OK ||
                kr->relayout(ps, n_ps, port + 1, &ex.enc, sel_s, pl.data() + 2, 2, host_s[(size_t)e].data(), ls.bytes) != RAD_OK) {
                layout_ok = false; break;
            }
            hpW[q][(size_t)(e >> 1)] = host_w[(size_t)e].data();
            hpS[q][(size_t)(e >> 1)] = host_s[(size_t)e].data();
            dpW[q][(size_t)(e >> 1)] = pool.upload(host_w[(size_t)e]);
            dpS[q][(size_t)(e >> 1)] = pool.upload(host_s[(size_t)e]);
        }
        if (!layout_ok) { fail_msg(c.tag, "w4nl layout/relayout failed"); continue; }

        /* Exact int8-level scalar model (must match GPU bit-for-bit!) */
        std::vector<uint16_t> hY_int8((size_t)(T * N), kSentinel);
        const int64_t fy = N / c.parts;
        const int a_shift = (c.a_group == 256) ? 2 : (c.a_group == 128 ? 1 : 0);
        const int64_t row_lo = std::max<int64_t>(0, std::min<int64_t>(T, h_off[0]));
        const int64_t row_hi = std::max<int64_t>(row_lo, std::min<int64_t>(T, h_off[(size_t)c.ne]));
        for (int64_t i = row_lo; i < T; ++i) {
            std::fill_n(hY_int8.data() + i * N, N, (uint16_t)0);
            if (i >= row_hi) continue;
            const int32_t f = h_sorted[(size_t)i];
            if (f < 0) continue;
            const int64_t tok = c.a_sorted ? i : (f / c.top_k);
            if (tok >= AR) continue;
            int64_t e = 0;
            while (e + 1 < c.ne && h_off[(size_t)(e + 1)] <= i) ++e;
            const W4nlExpert& ex = experts[(size_t)e];
            const int64_t fc = ex.N / c.parts;
            const int64_t ngrp = ex.K / 64;
            for (int64_t pp = 0; pp < c.parts; ++pp) {
                for (int64_t jj = 0; jj < fc; ++jj) {
                    const int64_t wr = pp * fc + jj;
                    float acc = 0.0f;
                    for (int64_t g = 0; g < ngrp; ++g) {
                        int32_t sub = 0;
                        for (int k = 0; k < 64; ++k) {
                            const int code = ex.raw_codes[(size_t)(wr * ex.K + g * 64 + k)];
                            sub += (int32_t)hA[(size_t)(tok * K + g * 64 + k)] * (int32_t)r2d_w4nl::kLevel[code];
                        }
                        const float sb = e4m3_to_f32(ex.scales[(size_t)(wr * ngrp + g)]) * ex.scale2;
                        const float sa = hAS[(size_t)(tok * sa_c + (g >> a_shift))];
                        const float subf = (float)sub * r2d_w4nl::kUnit;
                        acc = acc + (subf * sa) * sb;
                    }
                    hY_int8[(size_t)(i * N + pp * fy + jj)] = rad_f32_to_bf16(acc);
                }
            }
        }

        /* libref f32-codebook reference (compare bounded rel_l2 over live rows) */
        std::vector<uint16_t> hY_ref((size_t)(T * N), kSentinel);
        {
            RadTensor ts[9] = {
                tens(hA.data(), RAD_I8, {AR, K}),
                tens(hAS.data(), RAD_F32, {AR, sa_c}),
                tens(hpW[0].data(), RAD_U4, {ne0, c.N0, c.K0}, {0, c.K0, 1}),
                tens(hpS[0].data(), RAD_F8E4M3, {ne0, c.N0, c.K0 / 64}, {0, c.K0 / 64, 1}),
                tens(h_sorted.data(), RAD_I32, {T}),
                tens(h_off.data(), RAD_I32, {c.ne + 1}),
                tens(hpW[1].data(), RAD_U4, {n1, c.N1, c.K1}, {0, c.K1, 1}),
                tens(hpS[1].data(), RAD_F8E4M3, {n1, c.N1, c.K1 / 64}, {0, c.K1 / 64, 1}),
                tens(hY_ref.data(), RAD_BF16, {T, N}),
            };
            RadArgs a{};
            a.t = ts; a.n_t = 9; a.p = ps; a.n_p = n_ps;
            const int rc = kref->launch(&a, nullptr);
            if (rc != RAD_OK) { fail_msg(c.tag, "libref w4nl failed"); continue; }
        }

        void* dA  = pool.upload(hA);
        void* dAS = pool.upload(hAS);
        void* dST = pool.upload(h_sorted);
        void* dOF = pool.upload(h_off);
        std::vector<uint16_t> hY_init((size_t)(T * N), kSentinel);
        Device<uint16_t> dY(hY_init);

        RadTensor ts[9] = {
            tens(dA, RAD_I8, {AR, K}),
            tens(dAS, RAD_F32, {AR, sa_c}),
            tens(pool.upload(dpW[0]), RAD_U4, {ne0, c.N0, c.K0}, {0, c.K0, 1}),
            tens(pool.upload(dpS[0]), RAD_F8E4M3, {ne0, c.N0, c.K0 / 64}, {0, c.K0 / 64, 1}),
            tens(dST, RAD_I32, {T}),
            tens(dOF, RAD_I32, {c.ne + 1}),
            tens(pool.upload(dpW[1]), RAD_U4, {n1, c.N1, c.K1}, {0, c.K1, 1}),
            tens(pool.upload(dpS[1]), RAD_F8E4M3, {n1, c.N1, c.K1 / 64}, {0, c.K1 / 64, 1}),
            tens(dY.p, RAD_BF16, {T, N}),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 9; a.p = ps; a.n_p = n_ps;
        const int rc = kr->launch(&a, nullptr);
        if (rc != RAD_OK) { fail_msg(c.tag, "r2d w4nl launch failed"); continue; }
        hipcheck(hipDeviceSynchronize(), c.tag);
        auto hY_got = dY.get();

        /* 1) Bit-exact match against the int8-level model (also checks sentinel below off[0] & zeros past off[ne]). */
        if (!compare_bf16_exact(c.tag, hY_got, hY_int8, (size_t)T, (size_t)N, (size_t)N)) continue;

        /* 2) Bounded rel_l2 vs libref's f32 codebook over [row_lo, T). */
        std::vector<uint16_t> live_got(hY_got.begin() + row_lo * N, hY_got.end());
        std::vector<uint16_t> live_ref(hY_ref.begin() + row_lo * N, hY_ref.end());
        const double rl2 = rel_l2_bf16(live_got, live_ref, (size_t)(T - row_lo), (size_t)N, (size_t)N);
        std::printf("  [%s] rel_l2 vs libref f32-codebook = %.4e\n", c.tag, rl2);
        if (!(rl2 < 6.0e-3)) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "rel_l2 %.4e >= 6.0e-3", rl2);
            fail_msg(c.tag, buf);
            continue;
        }
        pass_msg(c.tag);
    }

    /* 3c. w4nl large grid: nseg > 65535 */
    {
        const char* tag = "w4nl_large_grid_nseg_gt_65535";
        const int64_t M = 530000, top_k = 2, T = M * top_k, ne = 2, N = 32, K = 128;
        std::vector<int8_t> hA((size_t)(M * K), 0);
        std::vector<float> hAS((size_t)M, 1.0f);
        for (int64_t t = M - 8; t < M; ++t)
            for (int64_t k = 0; k < K; ++k) hA[(size_t)(t * K + k)] = (int8_t)((t + k) % 15 - 7);
        std::vector<int32_t> h_sorted((size_t)T);
        for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
        std::vector<int32_t> h_off = { 0, (int32_t)(T - 16), (int32_t)T };

        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
            RAD_INT("group", 128), RAD_INT("a_group", 128),
            RAD_STR("a_order", "token"), RAD_STR("dtype", "w4nl64a8i8h"),
        };
        const int n_ps = (int)(sizeof ps / sizeof *ps);
        DevPool pool;
        W4nlExpert e0((int)N, (int)K, 41), e1((int)N, (int)K, 42);
        auto pack_w4 = [&](W4nlExpert& ex, int port, int64_t& wsz, int64_t& ssz, void*& dw, void*& ds) {
            auto pl = ex.planes();
            RadLayout lw{}, ls{};
            if (kr->layout(ps, n_ps, port, &ex.enc, sel_w, pl.data(), 2, &lw) != RAD_OK ||
                kr->layout(ps, n_ps, port + 1, &ex.enc, sel_s, pl.data() + 2, 2, &ls) != RAD_OK) return false;
            std::vector<uint8_t> bw((size_t)lw.bytes), bs((size_t)ls.bytes);
            if (kr->relayout(ps, n_ps, port, &ex.enc, sel_w, pl.data(), 2, bw.data(), lw.bytes) != RAD_OK ||
                kr->relayout(ps, n_ps, port + 1, &ex.enc, sel_s, pl.data() + 2, 2, bs.data(), ls.bytes) != RAD_OK) return false;
            wsz = lw.bytes; ssz = ls.bytes;
            dw = pool.upload(bw); ds = pool.upload(bs);
            return true;
        };
        int64_t wsz0 = 0, ssz0 = 0, wsz1 = 0, ssz1 = 0;
        std::vector<void*> pw0(1), ps0(1), pw1(1), ps1(1);
        if (!pack_w4(e0, 2, wsz0, ssz0, pw0[0], ps0[0]) || !pack_w4(e1, 6, wsz1, ssz1, pw1[0], ps1[0])) {
            fail_msg(tag, "layout failed");
        } else {
            void* dA = pool.upload(hA);
            void* dAS = pool.upload(hAS);
            void* dST = pool.upload(h_sorted);
            void* dOF = pool.upload(h_off);
            void* dY = nullptr;
            hipcheck(hipMalloc(&dY, (size_t)(T * N * 2)), tag);
            hipcheck(hipMemset(dY, 0x5A, (size_t)(T * N * 2)), tag);
            RadTensor ts[9] = {
                tens(dA, RAD_I8, {M, K}), tens(dAS, RAD_F32, {M, 1}),
                tens(pool.upload(pw0), RAD_U4, {1, wsz0}, {0, 1}),
                tens(pool.upload(ps0), RAD_F8E4M3, {1, ssz0}, {0, 1}),
                tens(dST, RAD_I32, {T}), tens(dOF, RAD_I32, {ne + 1}),
                tens(pool.upload(pw1), RAD_U4, {1, wsz1}, {0, 1}),
                tens(pool.upload(ps1), RAD_F8E4M3, {1, ssz1}, {0, 1}),
                tens(dY, RAD_BF16, {T, N}),
            };
            RadArgs a{};
            a.t = ts; a.n_t = 9; a.p = ps; a.n_p = n_ps;
            const int rc = kr->launch(&a, nullptr);
            if (rc != RAD_OK) {
                (void)hipFree(dY);
                fail_msg(tag, "w4nl launch failed on nseg > 65535");
            } else {
                hipcheck(hipDeviceSynchronize(), tag);
                std::vector<uint16_t> tail((size_t)(16 * N));
                hipcheck(hipMemcpy(tail.data(), (const uint16_t*)dY + (size_t)(T - 16) * N,
                                   tail.size() * 2, hipMemcpyDeviceToHost), tag);
                (void)hipFree(dY);
                std::vector<uint16_t> expect((size_t)(16 * N));
                for (int r = 0; r < 16; ++r) {
                    const int64_t tok = (T - 16 + r) / top_k;
                    for (int n = 0; n < N; ++n) {
                        float acc = 0.0f;
                        for (int g = 0; g < 2; ++g) {
                            int32_t sub = 0;
                            for (int k = 0; k < 64; ++k)
                                sub += (int32_t)hA[(size_t)(tok * K + g * 64 + k)] *
                                       (int32_t)r2d_w4nl::kLevel[e1.raw_codes[(size_t)(n * K + g * 64 + k)]];
                            const float sb = e4m3_to_f32(e1.scales[(size_t)(n * 2 + g)]) * e1.scale2;
                            acc = acc + (((float)sub * r2d_w4nl::kUnit) * hAS[(size_t)tok]) * sb;
                        }
                        expect[(size_t)(r * N + n)] = rad_f32_to_bf16(acc);
                    }
                }
                if (compare_bf16_exact(tag, tail, expect, 16, (size_t)N, (size_t)N)) pass_msg(tag);
            }
        }
    }
}

/* ================================================================== 4. gated/gate_had_quant_i8g group=128 */

void test_gated_had_g128(const KernelPlugin& r2d, const KernelPlugin& ref) {
    const RadKernelInfo* k_gated  = find_row(r2d, "r2d_gated_had_quant_i8g_g128");
    const RadKernelInfo* k_gate   = find_row(r2d, "r2d_gate_had_quant_i8g_g128");
    const RadKernelInfo* kref_hq  = find_op(ref, "had_quant_act_i8g");
    if (!k_gated || !k_gate || !kref_hq) {
        fail_msg("gated_had_g128_rows", "missing g128 rows or ref had_quant_act_i8g");
        return;
    }

    for (const char* act : { "silu", "sigmoid" }) {
        const bool is_silu = std::strcmp(act, "silu") == 0;
        const int64_t M = 17, n = 512, grp = 128, ng = n / grp;
        auto hGU = rand_bf16((size_t)(M * 2 * n), -3.0f, 3.0f);
        std::vector<uint16_t> hOB_ref((size_t)(M * n)), hOB_got((size_t)(M * n));
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t j = 0; j < n; ++j) {
                const float g = rad_bf16_to_f32(hGU[(size_t)(m * 2 * n + j)]);
                const float u = rad_bf16_to_f32(hGU[(size_t)(m * 2 * n + n + j)]);
                const float sg = 1.0f / (1.0f + std::exp(-g));
                const float a = is_silu ? g * sg : sg;
                hOB_ref[(size_t)(m * n + j)] = rad_f32_to_bf16(a * u);
            }
        }
        std::vector<int8_t> hQ_ref((size_t)(M * n)), hQ_got((size_t)(M * n));
        std::vector<float> hS_ref((size_t)(M * ng)), hS_got((size_t)(M * ng));
        {
            const RadParam rps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp), RAD_STR("dtype", "bf16"),
            };
            RadTensor ts[3] = {
                tens(hOB_ref.data(), RAD_BF16, {M, n}),
                tens(hQ_ref.data(), RAD_I8, {M, n}),
                tens(hS_ref.data(), RAD_F32, {M, ng}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 3; a.p = rps; a.n_p = 4;
            if (kref_hq->launch(&a, nullptr) != RAD_OK) { fail_msg("gated_g128", "libref failed"); return; }
        }
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp),
            RAD_STR("dtype", "bf16"), RAD_STR("act", act),
        };
        Device<uint16_t> dGU(hGU), dOB(hOB_got);
        Device<int8_t> dQ(hQ_got);
        Device<float> dS(hS_got);
        RadTensor ts[4] = {
            tens(dGU.p, RAD_BF16, {M, 2 * n}),
            tens(dQ.p, RAD_I8, {M, n}),
            tens(dS.p, RAD_F32, {M, ng}),
            tens(dOB.p, RAD_BF16, {M, n}),
        };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps; a.n_p = 5;
        if (k_gated->launch(&a, nullptr) != RAD_OK) { fail_msg("gated_g128", "launch failed"); return; }
        hipcheck(hipDeviceSynchronize(), "gated_g128");
        hQ_got = dQ.get(); hS_got = dS.get(); hOB_got = dOB.get();

        int max_dq = 0;
        double max_ds = 0.0;
        for (size_t i = 0; i < hQ_ref.size(); ++i)
            max_dq = std::max(max_dq, std::abs((int)hQ_got[i] - (int)hQ_ref[i]));
        for (size_t i = 0; i < hS_ref.size(); ++i)
            max_ds = std::max(max_ds, std::fabs((double)hS_got[i] - (double)hS_ref[i]) /
                                      std::max(1e-7, std::fabs((double)hS_ref[i])));
        char tag[64];
        std::snprintf(tag, sizeof tag, "gated_had_g128_%s", act);
        if (max_dq > 1 || max_ds > 1e-5) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "max_dq=%d max_ds=%.2e", max_dq, max_ds);
            fail_msg(tag, buf);
        } else {
            pass_msg(tag);
        }
    }

    /* gate_had_quant_i8g at group=128 with strided gate view */
    {
        const char* tag = "gate_had_g128_sigmoid_strided";
        const int64_t M = 19, n = 256, grp = 128, ng = n / grp, g_ld = 2 * n;
        auto hG = rand_bf16((size_t)(M * g_ld), -3.0f, 3.0f);
        auto hX = rand_bf16((size_t)(M * n), -2.0f, 2.0f);
        std::vector<uint16_t> hOB_ref((size_t)(M * n));
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t j = 0; j < n; ++j) {
                const float g = rad_bf16_to_f32(hG[(size_t)(m * g_ld + j)]);
                const float x = rad_bf16_to_f32(hX[(size_t)(m * n + j)]);
                const uint16_t sb = rad_f32_to_bf16(1.0f / (1.0f + std::exp(-g)));
                hOB_ref[(size_t)(m * n + j)] = rad_f32_to_bf16(x * rad_bf16_to_f32(sb));
            }
        }
        std::vector<int8_t> hQ_ref((size_t)(M * n)), hQ_got((size_t)(M * n));
        std::vector<float> hS_ref((size_t)(M * ng)), hS_got((size_t)(M * ng));
        {
            const RadParam rps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp), RAD_STR("dtype", "bf16"),
            };
            RadTensor ts[3] = {
                tens(hOB_ref.data(), RAD_BF16, {M, n}),
                tens(hQ_ref.data(), RAD_I8, {M, n}),
                tens(hS_ref.data(), RAD_F32, {M, ng}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 3; a.p = rps; a.n_p = 4;
            if (kref_hq->launch(&a, nullptr) != RAD_OK) { fail_msg(tag, "libref failed"); return; }
        }
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp),
            RAD_STR("dtype", "bf16"), RAD_STR("act", "sigmoid"),
        };
        Device<uint16_t> dG(hG), dX(hX);
        Device<int8_t> dQ(hQ_got);
        Device<float> dS(hS_got);
        RadTensor ts[4] = {
            tens(dG.p, RAD_BF16, {M, n}, {g_ld, 1}),
            tens(dX.p, RAD_BF16, {M, n}),
            tens(dQ.p, RAD_I8, {M, n}),
            tens(dS.p, RAD_F32, {M, ng}),
        };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps; a.n_p = 5;
        if (k_gate->launch(&a, nullptr) != RAD_OK) { fail_msg(tag, "launch failed"); return; }
        hipcheck(hipDeviceSynchronize(), tag);
        hQ_got = dQ.get(); hS_got = dS.get();
        int max_dq = 0;
        double max_ds = 0.0;
        for (size_t i = 0; i < hQ_ref.size(); ++i)
            max_dq = std::max(max_dq, std::abs((int)hQ_got[i] - (int)hQ_ref[i]));
        for (size_t i = 0; i < hS_ref.size(); ++i)
            max_ds = std::max(max_ds, std::fabs((double)hS_got[i] - (double)hS_ref[i]) /
                                      std::max(1e-7, std::fabs((double)hS_ref[i])));
        if (max_dq > 1 || max_ds > 1e-5) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "max_dq=%d max_ds=%.2e", max_dq, max_ds);
            fail_msg(tag, buf);
        } else {
            pass_msg(tag);
        }
    }
}

/* ================================================================== 5. r2d_moe_gemm_bf16 EP-split regression */

void test_moe_bf16_epsplit(const KernelPlugin& r2d, const KernelPlugin& ref) {
    const RadKernelInfo* kr   = find_row(r2d, "r2d_moe_gemm_bf16");
    const RadKernelInfo* kref = find_op(ref, "moe_gemm");
    if (!kr || !kref) { fail_msg("moe_bf16_rows", "missing rows"); return; }

    /* Both decode arm (T <= 16*top_k && T <= 16*ne) and tiled64 arm (above). */
    struct Case { int64_t M, top_k, ne, N, K, ep_lo, ep_hi_trim; const char* tag; };
    const Case cases[] = {
        {  4, 2, 4,  96, 128,  2, 2, "moe_bf16_decode_epsplit" },
        { 32, 4, 4, 128, 128, 13, 9, "moe_bf16_tiled64_epsplit" },
    };
    constexpr uint16_t kSentinel = 0xBEEFu;
    for (const auto& c : cases) {
        const int64_t T = c.M * c.top_k;
        const int64_t live = T - c.ep_lo - c.ep_hi_trim;
        std::vector<int32_t> h_sorted((size_t)T);
        for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
        std::vector<int32_t> h_off((size_t)c.ne + 1);
        int64_t cur = c.ep_lo;
        for (int64_t e = 0; e < c.ne; ++e) {
            h_off[(size_t)e] = (int32_t)cur;
            const int64_t share = (e + 1 == c.ne) ? (c.ep_lo + live - cur)
                                                  : (live / c.ne + (e < (live % c.ne) ? 1 : 0));
            cur += share;
        }
        h_off[(size_t)c.ne] = (int32_t)cur;

        auto hA = rand_bf16((size_t)(c.M * c.K), -1.0f, 1.0f);
        auto hW = rand_bf16((size_t)(c.ne * c.N * c.K), -0.5f, 0.5f);
        std::vector<uint16_t> hY_ref((size_t)(T * c.N), kSentinel);
        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("N", c.N), RAD_INT("K", c.K),
            RAD_INT("n_expert", c.ne), RAD_INT("top_k", c.top_k),
            RAD_STR("a_order", "token"), RAD_STR("dtype", "bf16"),
        };
        {
            RadTensor ts[5] = {
                tens(hA.data(), RAD_BF16, {c.M, c.K}),
                tens(hW.data(), RAD_BF16, {c.ne, c.N, c.K}),
                tens(h_sorted.data(), RAD_I32, {T}),
                tens(h_off.data(), RAD_I32, {c.ne + 1}),
                tens(hY_ref.data(), RAD_BF16, {T, c.N}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 7;
            if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); continue; }
        }

        Device<uint16_t> dA(hA), dW(hW);
        Device<int32_t> dST(h_sorted), dOF(h_off);
        std::vector<uint16_t> hY_init((size_t)(T * c.N), kSentinel);
        Device<uint16_t> dY(hY_init);
        RadTensor ts[5] = {
            tens(dA.p, RAD_BF16, {c.M, c.K}),
            tens(dW.p, RAD_BF16, {c.ne, c.N, c.K}),
            tens(dST.p, RAD_I32, {T}),
            tens(dOF.p, RAD_I32, {c.ne + 1}),
            tens(dY.p, RAD_BF16, {T, c.N}),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 7;
        if (kr->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "launch failed"); continue; }
        hipcheck(hipDeviceSynchronize(), c.tag);
        auto hY_got = dY.get();

        /* Pre-off[0] rows must be sentinel, tail rows must be 0, live rows must match within 1 bf16 step (exact on tiled64). */
        bool ok = true;
        for (int64_t r = 0; r < c.ep_lo && ok; ++r)
            for (int64_t col = 0; col < c.N; ++col)
                if (hY_got[(size_t)(r * c.N + col)] != kSentinel) ok = false;
        for (int64_t r = h_off[(size_t)c.ne]; r < T && ok; ++r)
            for (int64_t col = 0; col < c.N; ++col)
                if (hY_got[(size_t)(r * c.N + col)] != 0u) ok = false;
        const double rl2 = rel_l2_bf16(hY_got, hY_ref, (size_t)T, (size_t)c.N, (size_t)c.N);
        if (!ok || rl2 > 1e-3) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "ok=%d rel_l2=%.3e", (int)ok, rl2);
            fail_msg(c.tag, buf);
        } else {
            pass_msg(c.tag);
        }
    }
}

/* ================================================================== 6. r2d_moe_gemm_ggml (DeepSeek-V4.1) */

#ifdef R2D_TEST_HAVE_GGML
void test_moe_ggml(const KernelPlugin& r2d, const KernelPlugin& ref) {
    const RadKernelInfo* k256 = find_row(r2d, "r2d_moe_gemm_ggml_qk256");
    const RadKernelInfo* k32  = find_row(r2d, "r2d_moe_gemm_ggml_qk32");
    const RadKernelInfo* kref = find_op(ref, "moe_gemm_ggml");
    if (!k256 || !k32 || !kref) {
        fail_msg("moe_ggml_rows", "missing r2d_moe_gemm_ggml_qk256/qk32 or ref_moe_gemm_ggml");
        return;
    }

    auto find_kind = [](const char* name) -> const lq::ggml::PlaneKind* {
        for (uint32_t t = 0; t < 64; ++t) {
            const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(t);
            if (k && !std::strcmp(k->name, name)) return k;
        }
        return nullptr;
    };

    /* Fill random valid raw native blocks for `k` (keeping fp16 scales finite and moderate). */
    auto make_blocks = [](const lq::ggml::PlaneKind* k, int64_t rows, int64_t K) {
        const int64_t nb = K / k->block;
        const int64_t rb = nb * (int64_t)k->block_bytes;
        std::vector<uint8_t> buf((size_t)(rows * rb));
        auto f32_to_f16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, 4);
            const uint32_t s = (u >> 16) & 0x8000u;
            int e = (int)((u >> 23) & 0xffu) - 127 + 15;
            uint32_t m = (u >> 13) & 0x3ffu;
            if (e <= 0) return (uint16_t)s;
            if (e >= 31) return (uint16_t)(s | 0x7bffu);
            return (uint16_t)(s | ((uint32_t)e << 10) | m);
        };
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint8_t)(rng_u32() & 0xffu);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + (size_t)(r * rb + b * (int64_t)k->block_bytes);
                const uint16_t d = f32_to_f16(rng_f32(0.01f, 0.08f));
                const uint16_t dm = f32_to_f16(rng_f32(0.005f, 0.04f));
                if (!std::strcmp(k->name, "q6_K")) {
                    std::memcpy(p + 208, &d, 2);
                } else if (!std::strcmp(k->name, "q5_K")) {
                    std::memcpy(p + 0, &d, 2);
                    std::memcpy(p + 2, &dm, 2);
                } else {
                    std::memcpy(p + 0, &d, 2);
                }
            }
        }
        return buf;
    };

    /* 6a. Layout / relayout / unrelayout round-trip across all 7 GGML types */
    {
        const char* tag = "ggml_layout_roundtrip_all7";
        bool ok = true;
        for (const char* tname : { "iq1_s", "iq2_xxs", "iq3_xxs", "q5_K", "q6_K", "iq4_nl", "q8_0" }) {
            const lq::ggml::PlaneKind* k = find_kind(tname);
            const RadKernelInfo* kr = (k && k->block == 256) ? k256 : k32;
            if (!k || !kr->layout || !kr->relayout || !kr->unrelayout) { ok = false; break; }
            const int64_t N = 16, K = k->block * 2;
            const auto native = make_blocks(k, N, K);
            const RadEncoding enc = lq::ggml::encoding_of(k->type);
            std::vector<int> sel((size_t)enc.n_planes);
            std::vector<std::vector<uint8_t>> pbuf((size_t)enc.n_planes);
            std::vector<RadTensor> pt((size_t)enc.n_planes);
            for (int i = 0; i < enc.n_planes; ++i) {
                sel[(size_t)i] = i;
                const RadEncPlane& pl = enc.plane[i];
                if (pl.kind == RAD_PLANE_TABLE) {
                    const int64_t rb = rad_enc_row_bytes(pl.dtype, pl.extent[1]);
                    pbuf[(size_t)i].assign((size_t)(pl.extent[0] * rb), 0);
                    pt[(size_t)i] = tens(pbuf[(size_t)i].data(), pl.dtype, {pl.extent[0], pl.extent[1]});
                } else {
                    const int64_t rows = pl.block[0] > 0 ? N / pl.block[0] : 1;
                    const int64_t cols = pl.block[1] > 0 ? K / pl.block[1] : 1;
                    const int64_t rb = rad_enc_row_bytes(pl.dtype, cols);
                    pbuf[(size_t)i].assign((size_t)(rows * rb), 0);
                    pt[(size_t)i] = tens(pbuf[(size_t)i].data(), pl.dtype, {rows, cols});
                }
            }
            const RadParam ps[] = {
                RAD_INT("M", 2), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("n_expert", 4), RAD_INT("top_k", 2),
                RAD_STR("type", tname), RAD_STR("dtype", "bf16"), RAD_STR("a_order", "token"),
            };
            const int n_ps = (int)(sizeof ps / sizeof *ps);
            RadLayout lay{};
            if (kr->layout(ps, n_ps, 1, &enc, sel.data(), pt.data(), enc.n_planes, &lay) != RAD_OK) {
                ok = false; break;
            }
            if (kr->unrelayout(ps, n_ps, 1, &enc, sel.data(), native.data(), (int64_t)native.size(),
                               pt.data(), enc.n_planes) != RAD_OK) {
                ok = false; break;
            }
            std::vector<uint8_t> repacked((size_t)lay.bytes, 0);
            if (kr->relayout(ps, n_ps, 1, &enc, sel.data(), pt.data(), enc.n_planes,
                             repacked.data(), lay.bytes) != RAD_OK) {
                ok = false; break;
            }
            if (repacked != native) { ok = false; break; }
        }
        if (ok) pass_msg(tag);
        else    fail_msg(tag, "ggml layout/unrelayout/relayout mismatch");
    }

    /* 6b. GPU execution across all 7 native types + f32 logical form + EP-split off[0]>0 */
    struct Case {
        const char* type;
        int64_t M, top_k, ne, N, K;
        bool a_sorted, ptr_table, drop_some, logical_f32;
        int64_t ep_lo, ep_hi_trim;
        const char* tag;
    };
    const Case cases[] = {
        /* DeepSeek-V4.1-Flash routed experts: iq1_s & iq2_xxs, decode & prefill, token & sorted */
        { "iq1_s",   1, 8, 64, 512, 1024, false, true,  false, false, 0, 0, "ggml_iq1s_ds41_dec_tok" },
        { "iq1_s",  16, 4,  8, 256,  512, true,  true,  true,  false, 0, 0, "ggml_iq1s_pre_srt_mt8" },
        { "iq2_xxs", 1, 8, 64, 512, 1024, false, true,  false, false, 0, 0, "ggml_iq2xxs_ds41_dec_tok" },
        { "iq2_xxs",32, 4,  4, 192,  512, true,  false, true,  false, 0, 0, "ggml_iq2xxs_pre_mt16_stk" },
        { "iq3_xxs", 4, 4,  6, 128,  512, false, true,  true,  false, 0, 0, "ggml_iq3xxs_tok" },
        { "q5_K",    3, 4,  6,  96,  512, false, true,  false, false, 0, 0, "ggml_q5K_tok" },
        { "q6_K",    4, 4,  6, 128,  512, true,  false, true,  false, 0, 0, "ggml_q6K_srt_stk" },
        { "iq4_nl",  2, 4,  8, 128,   96, false, true,  true,  false, 0, 0, "ggml_iq4nl_k96_dspark" },
        { "q8_0",    6, 4,  6, 137,  160, true,  true,  false, false, 0, 0, "ggml_q8_0_oddN_k160" },
        { "iq2_xxs", 4, 4,  6,  96,  256, false, false, true,  true,  0, 0, "ggml_logical_f32_stacked" },
        /* EP-split / cohort-split off[0] > 0 & tail zeroing */
        { "iq1_s",   8, 4,  6, 128,  256, false, true,  false, false, 7, 5, "ggml_iq1s_epsplit_off0_tail" },
        { "iq4_nl",  8, 4,  6, 128,  128, true,  true,  false, false, 9, 4, "ggml_iq4nl_epsplit_off0_tail" },
    };

    constexpr uint16_t kSentinel = 0xBEEFu;
    for (const auto& c : cases) {
        const lq::ggml::PlaneKind* k = find_kind(c.type);
        const RadKernelInfo* kr = (k->block == 256) ? k256 : k32;
        const int64_t T = c.M * c.top_k;
        const int64_t AR = c.a_sorted ? T : c.M;
        const int64_t rb = (c.K / k->block) * (int64_t)k->block_bytes;

        std::vector<int32_t> h_sorted, h_off;
        if (c.ep_lo > 0) {
            const int64_t live = T - c.ep_lo - c.ep_hi_trim;
            h_sorted.resize((size_t)T);
            for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
            h_off.assign((size_t)c.ne + 1, (int32_t)c.ep_lo);
            int64_t cur = c.ep_lo;
            for (int64_t e = 0; e < c.ne; ++e) {
                h_off[(size_t)e] = (int32_t)cur;
                const int64_t share = (e + 1 == c.ne) ? (c.ep_lo + live - cur)
                                                      : (live / c.ne + (e < (live % c.ne) ? 1 : 0));
                cur += share;
            }
            h_off[(size_t)c.ne] = (int32_t)cur;
        } else {
            make_routing(c.M, c.top_k, c.ne, c.drop_some, h_sorted, h_off);
        }

        auto hA = rand_bf16((size_t)(AR * c.K), -1.0f, 1.0f);
        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("N", c.N), RAD_INT("K", c.K),
            RAD_INT("n_expert", c.ne), RAD_INT("top_k", c.top_k),
            RAD_STR("type", c.type), RAD_STR("dtype", "bf16"),
            RAD_STR("a_order", c.a_sorted ? "sorted" : "token"),
        };
        const int n_ps = (int)(sizeof ps / sizeof *ps);

        std::vector<uint8_t> hW_u8;
        std::vector<float> hW_f32;
        if (c.logical_f32) hW_f32 = rand_f32((size_t)(c.ne * c.N * c.K), -0.5f, 0.5f);
        else               hW_u8  = make_blocks(k, c.ne * c.N, c.K);

        /* Reference via libref */
        std::vector<uint16_t> hY_ref((size_t)(T * c.N), kSentinel);
        {
            RadTensor tW = c.logical_f32
                ? tens(hW_f32.data(), RAD_F32, {c.ne, c.N, c.K})
                : tens(hW_u8.data(), RAD_U8, {c.ne, c.N, rb});
            RadTensor ts[5] = {
                tens(hA.data(), RAD_BF16, {AR, c.K}),
                tW,
                tens(h_sorted.data(), RAD_I32, {T}),
                tens(h_off.data(), RAD_I32, {c.ne + 1}),
                tens(hY_ref.data(), RAD_BF16, {T, c.N}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = n_ps;
            if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); continue; }
            /* Note: libref leaves rows >= off[ne] untouched when sorted_tok >= 0, while device
             * MoE kernels zero rows >= off[ne] (matching moe_gemm / moe_gemm_q). Normalize tail
             * expectation to 0 for ep_hi_trim > 0. */
            if (c.ep_hi_trim > 0) {
                for (int64_t r = h_off[(size_t)c.ne]; r < T; ++r)
                    std::fill_n(hY_ref.data() + r * c.N, c.N, (uint16_t)0u);
            }
        }

        DevPool pool;
        void* dA  = pool.upload(hA);
        void* dST = pool.upload(h_sorted);
        void* dOF = pool.upload(h_off);
        std::vector<uint16_t> hY_init((size_t)(T * c.N), kSentinel);
        Device<uint16_t> dY(hY_init);

        RadTensor tW{};
        if (c.logical_f32) {
            tW = tens(pool.upload(hW_f32), RAD_F32, {c.ne, c.N, c.K});
        } else if (c.ptr_table) {
            std::vector<void*> pW((size_t)c.ne);
            for (int64_t e = 0; e < c.ne; ++e)
                pW[(size_t)e] = pool.upload_raw(hW_u8.data() + e * c.N * rb, (size_t)(c.N * rb));
            /* Pass declared [ne, N, K] shape (like core/runtime/ctx.cpp) on ptr_table! */
            tW = tens(pool.upload(pW), RAD_U8, {c.ne, c.N, c.K}, {0, c.K, 1});
        } else {
            tW = tens(pool.upload(hW_u8), RAD_U8, {c.ne, c.N, rb});
        }

        RadTensor ts[5] = {
            tens(dA, RAD_BF16, {AR, c.K}),
            tW,
            tens(dST, RAD_I32, {T}),
            tens(dOF, RAD_I32, {c.ne + 1}),
            tens(dY.p, RAD_BF16, {T, c.N}),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = n_ps;
        if (kr->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "r2d launch failed"); continue; }
        hipcheck(hipDeviceSynchronize(), c.tag);
        auto hY_got = dY.get();

        bool sent_ok = true;
        for (int64_t r = 0; r < c.ep_lo && sent_ok; ++r)
            for (int64_t col = 0; col < c.N; ++col)
                if (hY_got[(size_t)(r * c.N + col)] != kSentinel) sent_ok = false;
        for (int64_t r = h_off[(size_t)c.ne]; r < T && sent_ok; ++r)
            for (int64_t col = 0; col < c.N; ++col)
                if (hY_got[(size_t)(r * c.N + col)] != 0u) sent_ok = false;

        const double rl2 = rel_l2_bf16(hY_got, hY_ref, (size_t)T, (size_t)c.N, (size_t)c.N);
        std::printf("  [%s] rel_l2 vs libref = %.4e\n", c.tag, rl2);
        if (!sent_ok || rl2 > 1e-3) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "sent_ok=%d rel_l2=%.4e", (int)sent_ok, rl2);
            fail_msg(c.tag, buf);
        } else {
            pass_msg(c.tag);
        }
    }

    /* 6c. Large grid nseg > 65535 on iq1_s */
    {
        const char* tag = "ggml_iq1s_large_grid_nseg_gt_65535";
        const lq::ggml::PlaneKind* k = find_kind("iq1_s");
        const int64_t M = 530000, top_k = 2, T = M * top_k, ne = 2, N = 32, K = 256;
        const int64_t rb = (K / k->block) * (int64_t)k->block_bytes;
        std::vector<uint16_t> hA((size_t)(M * K), 0u);
        for (int64_t t = M - 8; t < M; ++t)
            for (int64_t j = 0; j < K; ++j)
                hA[(size_t)(t * K + j)] = rad_f32_to_bf16(0.05f * (float)((t + j) % 13 - 6));
        std::vector<int32_t> h_sorted((size_t)T);
        for (int64_t i = 0; i < T; ++i) h_sorted[(size_t)i] = (int32_t)i;
        std::vector<int32_t> h_off = { 0, (int32_t)(T - 16), (int32_t)T };
        auto hW = make_blocks(k, ne * N, K);

        DevPool pool;
        void* dA  = pool.upload(hA);
        void* dW  = pool.upload(hW);
        void* dST = pool.upload(h_sorted);
        void* dOF = pool.upload(h_off);
        void* dY = nullptr;
        hipcheck(hipMalloc(&dY, (size_t)(T * N * 2)), tag);
        hipcheck(hipMemset(dY, 0x5A, (size_t)(T * N * 2)), tag);
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
            RAD_STR("type", "iq1_s"), RAD_STR("dtype", "bf16"), RAD_STR("a_order", "token"),
        };
        RadTensor ts[5] = {
            tens(dA, RAD_BF16, {M, K}),
            tens(dW, RAD_U8, {ne, N, rb}),
            tens(dST, RAD_I32, {T}),
            tens(dOF, RAD_I32, {ne + 1}),
            tens(dY, RAD_BF16, {T, N}),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 8;
        if (k256->launch(&a, nullptr) != RAD_OK) {
            (void)hipFree(dY);
            fail_msg(tag, "launch failed on nseg > 65535");
        } else {
            hipcheck(hipDeviceSynchronize(), tag);
            std::vector<uint16_t> tail((size_t)(16 * N));
            hipcheck(hipMemcpy(tail.data(), (const uint16_t*)dY + (size_t)(T - 16) * N,
                               tail.size() * 2, hipMemcpyDeviceToHost), tag);
            (void)hipFree(dY);
            const lq::ggml::DequantFn dq = lq::ggml::dequant_of(k->type);
            std::vector<float> wr((size_t)K);
            std::vector<uint16_t> expect((size_t)(16 * N));
            for (int n = 0; n < N; ++n) {
                dq(hW.data() + (size_t)((1 * N + n) * rb), wr.data(), K);
                for (int r = 0; r < 16; ++r) {
                    const int64_t tok = (T - 16 + r) / top_k;
                    float acc = 0.0f;
                    for (int j = 0; j < K; ++j)
                        acc += rad_bf16_to_f32(hA[(size_t)(tok * K + j)]) * wr[(size_t)j];
                    expect[(size_t)(r * N + n)] = rad_f32_to_bf16(acc);
                }
            }
            const double rl2 = rel_l2_bf16(tail, expect, 16, (size_t)N, (size_t)N);
            std::printf("  [%s] rel_l2 = %.4e\n", tag, rl2);
            if (rl2 > 1e-3) fail_msg(tag, "rel_l2 too high on tail > 65535");
            else pass_msg(tag);
        }
    }
}
#endif

}  /* namespace */

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <libr2d.so> <libref.so>\n", argv[0]);
        return 2;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("no HIP device visible: skipped\n");
        return 77;
    }
    int r2d_dev = -1;
    for (int d = 0; d < ndev; ++d) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, d) == hipSuccess &&
            std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) {
            r2d_dev = d;
            std::printf("Using RDNA2 device %d: %s (%s)\n", d, prop.name, prop.gcnArchName);
            break;
        }
    }
    if (r2d_dev < 0) {
        std::printf("no RDNA2 (gfx103x) HIP device visible: skipped\n");
        return 77;
    }
    hipcheck(hipSetDevice(r2d_dev), "hipSetDevice");

    KernelPlugin r2d, ref;
    if (!r2d.open(argv[1], false)) {
        std::fprintf(stderr, "failed to open libr2d: %s\n", dlerror());
        return 1;
    }
    if (auto open_fn = r2d.sym<int (*)(void)>("rad_plugin_open"); !open_fn || open_fn() != RAD_OK) {
        std::printf("libr2d declines this card: skipped\n");
        return 77;
    }
    if (!ref.open(argv[2], false)) {
        std::fprintf(stderr, "failed to open libref: %s\n", dlerror());
        return 1;
    }

    test_moe_i8(r2d, ref);
    test_moe_iqr(r2d);
    test_moe_w4nl(r2d, ref);
    test_gated_had_g128(r2d, ref);
    test_moe_bf16_epsplit(r2d, ref);
#ifdef R2D_TEST_HAVE_GGML
    test_moe_ggml(r2d, ref);
#endif

    std::printf("r2d_moe_device_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
