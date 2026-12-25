/* NemoChonk's sparse attention (`*` layers, arch/mistrallarge5/rad_block_sdsa.h) on the card:
 * libr4d's rows against libref's launch of the same op, at the block's shapes.
 *
 *   dsa_quant         (dsa_quant_pow2_e4m3)       byte-identical codes and scales
 *   kv_store_fp8ds    (kv_store_fp8ds)            byte-identical 528-byte rows, nothing else written
 *   kv_store_streamed_fp8ds (same)                both planes byte-identical, residency map too
 *   mqa_attn_sparse   (mqa_attn_sparse_h256_*)    bf16 and fp8_ds caches, 16 and 8 heads, decode
 *                                                 (split) and prefill, against libref's f32 softmax
 *   dsa_token_score   (dsa_token_score_fp8)       the indexer at 4 heads, window 0
 *   dsa_token_select  (dsa_token_select_i32)      top 2048 at window 0, slot-identical
 *
 * Both plugins are dlopen'd and each row is found by name, so the device answer is the one the
 * engine would reach. `--perf` also times the rows at decode (M = 1, 4) and prefill (M = 512,
 * 2048) shapes. Pass libr4d.so (or libr3d.so, on gfx110x) and
 * libref.so; exits 77 when the card is not the library's. */
#include "rad_abi.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::pstr;

constexpr int64_t D = 256, BS = 16, TOPK = 2048, IDX_H = 4, IDX_D = 128;

std::mt19937 rng(20261217);
float nrm() { static std::normal_distribution<float> d(0.f, 1.f); return d(rng); }

int g_fails = 0;
void report(const std::string& what, bool ok, const std::string& detail) {
    std::printf("  %-4s %-70s %s\n", ok ? "ok" : "FAIL", what.c_str(), detail.c_str());
    if (!ok) ++g_fails;
}
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}

RadTensor tensor(void* p, uint32_t dt, std::vector<int64_t> shape, std::vector<int64_t> strides = {}) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = strides.empty() ? st : strides[i];
        st *= shape[i];
    }
    return t;
}

int run(const RadKernelInfo* k, std::vector<RadTensor> t, std::vector<RadParam> p,
        void* scratch = nullptr, int64_t sb = 0) {
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    a.scratch = scratch;
    a.scratch_bytes = sb;
    return k->launch(&a, nullptr);
}

int64_t scratch_of(const RadKernelInfo* k, std::vector<RadTensor> t, std::vector<RadParam> p) {
    if (!k->scratch) return 0;
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    return k->scratch(&a);
}

/* A device copy of a host byte buffer; `at(off)` is a pointer into it at the host offset. */
struct Dbuf {
    uint8_t* p = nullptr;
    size_t n = 0;
    explicit Dbuf(const std::vector<uint8_t>& h) : n(h.size()) {
        hipcheck(hipMalloc(&p, n + 16), "malloc");
        hipcheck(hipMemcpy(p, h.data(), n, hipMemcpyHostToDevice), "h2d");
    }
    ~Dbuf() { (void)hipFree(p); }
    std::vector<uint8_t> get() const {
        std::vector<uint8_t> h(n);
        hipcheck(hipMemcpy(h.data(), p, n, hipMemcpyDeviceToHost), "d2h");
        return h;
    }
    void put(const std::vector<uint8_t>& h) {
        hipcheck(hipMemcpy(p, h.data(), std::min(n, h.size()), hipMemcpyHostToDevice), "h2d");
    }
};
template <class T> std::vector<uint8_t> bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
template <class T> T* as(std::vector<uint8_t>& b, size_t off = 0) { return (T*)(b.data() + off); }

struct Timer {
    hipEvent_t a, b;
    Timer() { hipcheck(hipEventCreate(&a)); hipcheck(hipEventCreate(&b)); }
    ~Timer() { (void)hipEventDestroy(a); (void)hipEventDestroy(b); }
    template <class F> double us(F&& f, int iters) {
        f();
        hipcheck(hipDeviceSynchronize());
        hipcheck(hipEventRecord(a, nullptr));
        for (int i = 0; i < iters; ++i) f();
        hipcheck(hipEventRecord(b, nullptr));
        hipcheck(hipEventSynchronize(b));
        float ms = 0;
        hipcheck(hipEventElapsedTime(&ms, a, b));
        return 1000.0 * ms / iters;
    }
};

/* ====================================================================== dsa_quant */

void dsa_quant_case(const KernelPlugin& r4d, const KernelPlugin& ref, const char* tag, int64_t T,
                    int64_t heads, int64_t n, bool packed_x, double floor_v, bool perf) {
    const RadKernelInfo* g = r4d.row("dsa_quant_pow2_e4m3");
    const RadKernelInfo* o = ref.row("ref_dsa_quant");
    if (!g || !o) { report(fmt("dsa_quant %s", tag), false, "row missing"); return; }
    const int64_t R = T * heads, xp = heads * n + (packed_x ? 8 : 0);
    std::vector<uint16_t> x((size_t)(T * xp) + 64);
    for (auto& v : x) v = rad_f32_to_bf16(nrm() * 3.0f);
    /* edge rows: all zero, an exact power-of-two multiple of 448 (amax/448 a power of two), tiny
     * values that code subnormal, and a huge one */
    if (R > 4) {
        for (int64_t d = 0; d < n; ++d) {
            const int64_t r1 = 1, r2 = 2, r3 = 3, r4 = 4;
            auto at = [&](int64_t r) -> uint16_t& {
                return x[(size_t)((r / heads) * xp + (r % heads) * n + d)];
            };
            at(r1) = 0;
            at(r2) = rad_f32_to_bf16(d == 7 ? -448.0f * 0.25f : (float)(d % 9) * 0.37f);
            at(r3) = rad_f32_to_bf16((float)((int)d - 64) * 1e-7f);
            at(r4) = rad_f32_to_bf16(d == 0 ? 3.0e30f : nrm());
        }
    }
    std::vector<uint8_t> hx = bytes(x);
    std::vector<uint8_t> hq((size_t)(R * n) + 64, 0xa5), hs((size_t)R * 4 + 64, 0xa5);
    Dbuf dx(hx), dq(hq), ds(hs);
    auto tens = [&](void* xp_, void* qp, void* sp) {
        return std::vector<RadTensor>{
            packed_x ? tensor(xp_, RAD_BF16, { T, heads * n }, { xp, 1 })
                     : tensor(xp_, RAD_BF16, { R, n }),
            tensor(qp, RAD_F8E4M3, { R, n }), tensor(sp, RAD_F32, { R, 1 }) };
    };
    std::vector<RadParam> ps = { pint("M", R), pint("n", n), pstr("dtype", "bf16") };
    if (floor_v > 0) ps.push_back(pf64("floor", floor_v));
    const int orc = run(o, tens(hx.data(), hq.data(), hs.data()), ps);
    const int grc = run(g, tens(dx.p, dq.p, ds.p), ps);
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto gq = dq.get(), gs = ds.get();
    size_t dq_n = 0, ds_n = 0;
    for (size_t i = 0; i < hq.size(); ++i) dq_n += gq[i] != hq[i];
    for (size_t i = 0; i < hs.size(); ++i) ds_n += gs[i] != hs[i];
    std::string extra;
    if (perf) {
        Timer tm;
        const double us = tm.us([&] { run(g, tens(dx.p, dq.p, ds.p), ps); }, 50);
        extra = fmt("  %.2f us (%.0f GB/s)", us, (double)(R * n * 3 + R * 4) / us * 1e-3);
    }
    report(fmt("dsa_quant %s rows=%lld n=%lld", tag, (long long)R, (long long)n),
           orc == RAD_OK && grc == RAD_OK && dq_n == 0 && ds_n == 0,
           fmt("orc=%d grc=%d code diffs %zu scale diffs %zu%s", orc, grc, dq_n, ds_n, extra.c_str()));
}

/* ====================================================================== kv_store_fp8ds */

/* k and v are column views of a qkv row [T, qd + 2 D], as the block passes them. */
void kv_store_case(const KernelPlugin& r4d, const KernelPlugin& ref, int64_t T, int64_t qd,
                   bool perf) {
    const RadKernelInfo* g = r4d.row("kv_store_fp8ds");
    const RadKernelInfo* o = ref.row("ref_kv_store_fp8ds");
    if (!g || !o) { report("kv_store_fp8ds", false, "row missing"); return; }
    const int64_t pitch = qd + 2 * D, row = 528, pages = (T + BS - 1) / BS + 3;
    std::vector<uint16_t> qkv((size_t)(T * pitch));
    for (auto& v : qkv) v = rad_f32_to_bf16(nrm() * 2.0f);
    for (int64_t d = 0; d < D && T > 2; ++d) {
        qkv[(size_t)(1 * pitch + qd + d)] = 0;                        /* a zero K */
        qkv[(size_t)(2 * pitch + qd + D + d)] = rad_f32_to_bf16(d == 5 ? 896.0f : 1.0f);
    }
    std::vector<int32_t> sm((size_t)T);
    std::vector<int32_t> perm((size_t)(pages * BS));
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int64_t t = 0; t < T; ++t) sm[(size_t)t] = (t % 7 == 3) ? -1 : perm[(size_t)t];
    std::vector<uint8_t> hkv((size_t)(pages * BS * row), 0xa5);
    std::vector<uint8_t> hqkv = bytes(qkv), hsm = bytes(sm);
    Dbuf dqkv(hqkv), dsm(hsm), dkv(hkv);
    auto tens = [&](uint8_t* qp, uint8_t* sp, uint8_t* kp) {
        return std::vector<RadTensor>{
            tensor(qp + qd * 2, RAD_BF16, { T, D }, { pitch, 1 }),
            tensor(qp + (qd + D) * 2, RAD_BF16, { T, D }, { pitch, 1 }),
            tensor(sp, RAD_I32, { T }), tensor(kp, RAD_U8, { pages, 1, BS, row }) };
    };
    std::vector<RadParam> ps = { pint("M", T), pint("head_dim", D), pint("block_size", BS) };
    const int orc = run(o, tens(hqkv.data(), hsm.data(), hkv.data()), ps);
    const int grc = run(g, tens(dqkv.p, dsm.p, dkv.p), ps);
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto gkv = dkv.get();
    size_t diffs = 0;
    for (size_t i = 0; i < hkv.size(); ++i) diffs += gkv[i] != hkv[i];
    std::string extra;
    if (perf) {
        Timer tm;
        const double us = tm.us([&] { run(g, tens(dqkv.p, dsm.p, dkv.p), ps); }, 50);
        extra = fmt("  %.2f us", us);
    }
    report(fmt("kv_store_fp8ds T=%lld", (long long)T), orc == RAD_OK && grc == RAD_OK && diffs == 0,
           fmt("orc=%d grc=%d byte diffs %zu (cache incl. untouched rows)%s", orc, grc, diffs,
               extra.c_str()));
}

/* ================================================================== kv_store_streamed_fp8ds */

/* The streamed FP8-DS store at the block's geometry (one-token pages): the same quantised row in
 * the host mirror and the ring. The map covers every arm the residency claim takes: claimed blocks
 * written, an unclaimed block claimed by its first token, a claimed slot whose block differs (not
 * written to the ring), and a negative slot (mirror only). The map itself must match too. */
void kv_store_streamed_fp8ds_case(const KernelPlugin& r4d, const KernelPlugin& ref) {
    const RadKernelInfo* g = r4d.row("kv_store_streamed_fp8ds");
    const RadKernelInfo* o = ref.row("ref_kv_store_streamed");
    if (!g || !o) { report("kv_store_streamed_fp8ds", false, "row missing"); return; }
    const int64_t T = 17, slots = 8, row = 528;
    std::mt19937 l_rng(0x5a17f8u);
    std::normal_distribution<float> l_nrm(0.0f, 1.0f);
    std::vector<uint16_t> qkv((size_t)(T * 2 * D));
    for (auto& v : qkv) v = rad_f32_to_bf16(l_nrm(l_rng) * 2.0f);
    for (int64_t d = 0; d < D && T > 2; ++d) {
        qkv[(size_t)(1 * 2 * D + d)] = 0;                             /* a zero K */
        qkv[(size_t)(2 * 2 * D + D + d)] = rad_f32_to_bf16(d == 5 ? 896.0f : 1.0f);
    }
    std::vector<int32_t> sm((size_t)T, -1), res((size_t)T, -1), sblk((size_t)slots, -1);
    for (int64_t t = 0; t < 5; ++t) { sm[(size_t)t] = (int32_t)t; res[(size_t)t] = (int32_t)t; sblk[(size_t)t] = (int32_t)t; }
    sm[5] = 5; sblk[5] = 99;                                          /* slot 5 held by another block */
    /* token 6 keeps sm[6] = -1 (skipped); token 7 claims free slot 7; 8..16 mirror-only */
    for (int64_t t = 7; t < T; ++t) sm[(size_t)t] = (int32_t)t;
    std::vector<uint8_t> hqkv = bytes(qkv);
    std::vector<uint8_t> hsm = bytes(sm), hres = bytes(res), hsblk = bytes(sblk);
    std::vector<uint8_t> hkv((size_t)(slots * row), 0xa5), hhost((size_t)(T * row), 0xa5);
    Dbuf dqkv(hqkv), dsm(hsm), dres(hres), dsblk(hsblk), dkv(hkv), dhost(hhost);
    auto tens = [&](uint8_t* qp, void* sp, void* rp, void* bp, void* kp, void* hp) {
        return std::vector<RadTensor>{
            tensor(qp, RAD_BF16, { T, D }, { 2 * D, 1 }),
            tensor(qp + D * 2, RAD_BF16, { T, D }, { 2 * D, 1 }),
            tensor(sp, RAD_I32, { T }), tensor(kp, RAD_U8, { slots, 1, 1, row }),
            tensor(rp, RAD_I32, { T }),
            tensor(hp, RAD_U8, { T, row }), tensor(bp, RAD_I32, { slots }) };
    };
    std::vector<RadParam> ps = { pint("M", T), pint("head_dim", D), pint("n_head_kv", 1),
                                 pint("block_size", 1), pstr("kv_dtype", "fp8_ds") };
    const int orc = run(o, tens(hqkv.data(), sm.data(), res.data(), sblk.data(), hkv.data(),
                                hhost.data()), ps);
    const int grc = run(g, tens(dqkv.p, dsm.p, dres.p, dsblk.p, dkv.p, dhost.p), ps);
    hipcheck(hipDeviceSynchronize(), "sync");
    auto gkv = dkv.get(); auto ghost = dhost.get(); auto gres = dres.get(); auto gsblk = dsblk.get();
    size_t kvd = 0, hostd = 0, resd = 0, sbd = 0;
    for (size_t i = 0; i < hkv.size(); ++i) kvd += gkv[i] != hkv[i];
    for (size_t i = 0; i < hhost.size(); ++i) hostd += ghost[i] != hhost[i];
    for (int64_t i = 0; i < T; ++i) resd += (as<int32_t>(gres)[i] != res[(size_t)i]);
    for (int64_t i = 0; i < slots; ++i) sbd += (as<int32_t>(gsblk)[i] != sblk[(size_t)i]);
    report(fmt("kv_store_streamed_fp8ds T=%lld slots=%lld", (long long)T, (long long)slots),
           orc == RAD_OK && grc == RAD_OK && kvd == 0 && hostd == 0 && resd == 0 && sbd == 0,
           fmt("orc=%d grc=%d ring %zu mirror %zu res %zu slot_block %zu", orc, grc, kvd, hostd,
               resd, sbd));
}

/* ====================================================================== mqa_attn_sparse */

struct MqaCase {
    const char* tag;
    int64_t T, heads, ctx;
    bool fp8;
    std::vector<int32_t> lens;   /* per row; empty: each row min(TOPK, ctx) */
    float q_amp = 1.0f;
    int64_t check_rows = 0;      /* 0: all; else the first and last check_rows rows */
    bool no_scratch = false;
};

void mqa_case(const KernelPlugin& r4d, const KernelPlugin& ref, const MqaCase& c, bool perf) {
    const char* rname = c.fp8 ? "mqa_attn_sparse_h256_fp8ds" : "mqa_attn_sparse_h256_bf16";
    const RadKernelInfo* g = r4d.row(rname);
    const RadKernelInfo* o = ref.row("ref_mqa_attn_sparse");
    const RadKernelInfo* st = ref.row("ref_kv_store_fp8ds");
    if (!g || !o || !st) { report(fmt("mqa_attn_sparse %s", c.tag), false, "row missing"); return; }
    const int64_t T = c.T, H = c.heads, pitch = H * D + 2 * D;
    const int64_t pages = (c.ctx + BS - 1) / BS + 2, slots_n = pages * BS;
    const int64_t row = c.fp8 ? 528 : 2 * D;
    const int64_t sel_w = TOPK + 3;    /* the slot row's pitch, wider than the list */

    /* the cache: bf16 [K | V] rows, or kv_store_fp8ds's rows of random K and V */
    std::vector<uint8_t> hkv;
    {
        std::vector<uint16_t> kv((size_t)(slots_n * 2 * D));
        for (auto& v : kv) v = rad_f32_to_bf16(nrm());
        if (!c.fp8) {
            hkv = bytes(kv);
        } else {
            hkv.assign((size_t)(slots_n * row), 0);
            std::vector<int32_t> sm((size_t)slots_n);
            std::iota(sm.begin(), sm.end(), 0);
            const int rc = run(st, { tensor(kv.data(), RAD_BF16, { slots_n, D }, { 2 * D, 1 }),
                                     tensor(kv.data() + D, RAD_BF16, { slots_n, D }, { 2 * D, 1 }),
                                     tensor(sm.data(), RAD_I32, { slots_n }),
                                     tensor(hkv.data(), RAD_U8, { pages, 1, BS, row }) },
                               { pint("M", slots_n), pint("head_dim", D), pint("block_size", BS) });
            if (rc != RAD_OK) { report(c.tag, false, "fp8 cache fill failed"); return; }
        }
    }
    std::vector<uint16_t> qkv((size_t)(T * pitch));
    for (auto& v : qkv) v = rad_f32_to_bf16(nrm() * c.q_amp);
    std::vector<int32_t> len((size_t)T), slots((size_t)(T * sel_w), -1);
    std::vector<int32_t> perm((size_t)slots_n);
    std::iota(perm.begin(), perm.end(), 0);
    for (int64_t r = 0; r < T; ++r) {
        int32_t L = c.lens.empty() ? (int32_t)std::min<int64_t>(TOPK, c.ctx)
                                   : c.lens[(size_t)(r % (int64_t)c.lens.size())];
        len[(size_t)r] = L;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t k = 0; k < std::min<int64_t>(L, TOPK); ++k) {
            int32_t s = perm[(size_t)k];
            if (k % 97 == 13) s = -1;                       /* padding inside the list */
            if (k % 389 == 101) s = (int32_t)slots_n + 5;   /* out of range: skipped */
            slots[(size_t)(r * sel_w + k)] = s;
        }
    }
    std::vector<uint16_t> out_init((size_t)(T * H * D), 0x7fc1);   /* NaN bits: all must be written */
    std::vector<uint8_t> hq = bytes(qkv), hsl = bytes(slots), hln = bytes(len), ho = bytes(out_init);
    std::vector<uint8_t> ref_o = ho;
    Dbuf dq(hq), dkv(hkv), dsl(hsl), dln(hln), dout(ho);

    auto tens = [&](uint8_t* qp, uint8_t* kp, uint8_t* sp, uint8_t* lp, uint8_t* op, int64_t r0,
                    int64_t rows) {
        return std::vector<RadTensor>{
            tensor(qp + r0 * pitch * 2, RAD_BF16, { rows, H, D }, { pitch, D, 1 }),
            c.fp8 ? tensor(kp, RAD_U8, { pages, 1, BS, row })
                  : tensor(kp, RAD_BF16, { pages, 1, BS, row }),
            tensor(sp + r0 * sel_w * 4, RAD_I32, { rows, TOPK }, { sel_w, 1 }),
            tensor(lp + r0 * 4, RAD_I32, { rows }),
            tensor(op + r0 * H * D * 2, RAD_BF16, { rows, H * D }) };
    };
    auto params = [&](int64_t rows) {
        return std::vector<RadParam>{ pint("M", rows), pint("heads", H), pint("head_dim", D),
                                      pint("block_size", BS), pf64("scale", 0.0625),
                                      pstr("dtype", "bf16"), pstr("kv_dtype", c.fp8 ? "fp8_ds" : "bf16") };
    };
    /* libref on the checked rows, on the host */
    std::vector<std::pair<int64_t, int64_t>> spans;
    if (c.check_rows <= 0 || 2 * c.check_rows >= T) spans.push_back({ 0, T });
    else { spans.push_back({ 0, c.check_rows }); spans.push_back({ T - c.check_rows, c.check_rows }); }
    for (auto [r0, rows] : spans) {
        const int orc = run(o, tens(hq.data(), hkv.data(), hsl.data(), hln.data(), ref_o.data(), r0, rows),
                            params(rows));
        if (orc != RAD_OK) { report(c.tag, false, fmt("libref rc %d", orc)); return; }
    }
    /* the card, whole step */
    const auto gt = tens(dq.p, dkv.p, dsl.p, dln.p, dout.p, 0, T);
    const int64_t sb = c.no_scratch ? 0 : scratch_of(g, gt, params(T));
    void* scratch = nullptr;
    if (sb > 0) hipcheck(hipMalloc(&scratch, (size_t)sb), "scratch");
    const int grc = run(g, gt, params(T), scratch, sb);
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto got = dout.get();
    double se = 0, sr = 0, worst = 0;
    size_t bad = 0, unwritten = 0, n_cmp = 0;
    for (auto [r0, rows] : spans)
        for (int64_t i = r0 * H * D; i < (r0 + rows) * H * D; ++i) {
            const uint16_t gb = ((const uint16_t*)got.data())[i], rb = ((const uint16_t*)ref_o.data())[i];
            if (gb == 0x7fc1) { ++unwritten; continue; }
            const double gv = rad_bf16_to_f32(gb), rv = rad_bf16_to_f32(rb);
            const double e = std::fabs(gv - rv);
            se += e * e;
            sr += rv * rv;
            worst = std::max(worst, e);
            if (!(e <= 2e-3 + 0.015 * std::fabs(rv))) ++bad;
            ++n_cmp;
        }
    const double rl2 = std::sqrt(se / std::max(sr, 1e-30));
    /* a row with no live slot is exactly zero; every other checked output has to be non-trivial */
    std::string extra;
    if (perf) {
        Timer tm;
        const double us = tm.us([&] { run(g, gt, params(T), scratch, sb); }, T >= 512 ? 5 : 50);
        int64_t live = 0;
        for (int64_t r = 0; r < T; ++r) live += std::min<int64_t>(len[(size_t)r], TOPK);
        const double flops = 4.0 * (double)live * H * D;
        extra = fmt("  %.1f us  %.2f TFLOP/s", us, flops / us * 1e-6);
    }
    if (scratch) (void)hipFree(scratch);
    const bool ok = grc == RAD_OK && unwritten == 0 && bad == 0 && rl2 < 4e-3 && sr > 0;
    report(fmt("mqa_attn_sparse %s (%s, T=%lld, heads=%lld, scratch %lld B)", c.tag,
               c.fp8 ? "fp8_ds" : "bf16", (long long)T, (long long)H, (long long)sb),
           ok, fmt("grc=%d rel_l2 %.2e max_abs %.2e bad %zu/%zu unwritten %zu%s", grc, rl2, worst,
                   bad, n_cmp, unwritten, extra.c_str()));
}

/* A row's bits with and without other rows in the launch (the split band) and split against the
 * unsplit kernel (close, not identical: chunked online softmax). */
void mqa_identity_case(const KernelPlugin& r4d) {
    const RadKernelInfo* g = r4d.row("mqa_attn_sparse_h256_bf16");
    if (!g) { report("mqa identity", false, "row missing"); return; }
    const int64_t T = 6, H = 16, pitch = H * D + 2 * D, ctx = 5000;
    const int64_t pages = (ctx + BS - 1) / BS + 2, slots_n = pages * BS;
    std::vector<uint16_t> kv((size_t)(slots_n * 2 * D)), qkv((size_t)(T * pitch));
    for (auto& v : kv) v = rad_f32_to_bf16(nrm());
    for (auto& v : qkv) v = rad_f32_to_bf16(nrm() * 2.0f);
    std::vector<int32_t> len = { 2048, 1000, 17, 2048, 0, 1999 }, slots((size_t)(T * TOPK), -1);
    std::vector<int32_t> perm((size_t)slots_n);
    std::iota(perm.begin(), perm.end(), 0);
    for (int64_t r = 0; r < T; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t k = 0; k < len[(size_t)r]; ++k) slots[(size_t)(r * TOPK + k)] = perm[(size_t)k];
    }
    std::vector<uint8_t> hq = bytes(qkv), hkv = bytes(kv), hsl = bytes(slots), hln = bytes(len);
    std::vector<uint8_t> ho((size_t)(T * H * D * 2), 0);
    Dbuf dq(hq), dkv(hkv), dsl(hsl), dln(hln), dall(ho), done(ho), dnos(ho);
    auto tens = [&](int64_t r0, int64_t rows, uint8_t* op) {
        return std::vector<RadTensor>{
            tensor(dq.p + r0 * pitch * 2, RAD_BF16, { rows, H, D }, { pitch, D, 1 }),
            tensor(dkv.p, RAD_BF16, { pages, 1, BS, 2 * D }),
            tensor(dsl.p + r0 * TOPK * 4, RAD_I32, { rows, TOPK }),
            tensor(dln.p + r0 * 4, RAD_I32, { rows }),
            tensor(op + r0 * H * D * 2, RAD_BF16, { rows, H * D }) };
    };
    auto ps = [&](int64_t rows) {
        return std::vector<RadParam>{ pint("M", rows), pint("heads", H), pint("head_dim", D),
                                      pint("block_size", BS), pf64("scale", 0.0625),
                                      pstr("dtype", "bf16"), pstr("kv_dtype", "bf16") };
    };
    const int64_t sb = scratch_of(g, tens(0, T, dall.p), ps(T));
    void* scratch = nullptr;
    hipcheck(hipMalloc(&scratch, (size_t)sb), "scratch");
    int rc = run(g, tens(0, T, dall.p), ps(T), scratch, sb);
    for (int64_t r = 0; r < T; ++r) rc |= run(g, tens(r, 1, done.p), ps(1), scratch, sb);
    rc |= run(g, tens(0, T, dnos.p), ps(T), nullptr, 0);
    hipcheck(hipDeviceSynchronize(), "sync");
    (void)hipFree(scratch);
    const auto a = dall.get(), b = done.get(), u = dnos.get();
    size_t bit = 0;
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size() / 2; ++i) {
        const uint16_t x = ((const uint16_t*)a.data())[i], y = ((const uint16_t*)b.data())[i];
        bit += x != y;
        const double xs = rad_bf16_to_f32(x), us = rad_bf16_to_f32(((const uint16_t*)u.data())[i]);
        se += (xs - us) * (xs - us);
        sr += us * us;
    }
    report("mqa_attn_sparse split rows bit-identical across M (6 rows vs 1)", rc == RAD_OK && bit == 0,
           fmt("rc=%d %zu bf16 diffs", rc, bit));
    const double rl = std::sqrt(se / std::max(sr, 1e-30));
    report("mqa_attn_sparse split vs unsplit (no scratch) agree", rc == RAD_OK && rl < 4e-3,
           fmt("rel_l2 %.2e", rl));
}

/* relu2_clamped_quant_fp8 (the experts' activation into MXFP8 codes) against libref: the device's
 * tanhf may put a rare value one bf16 ulp, so one code, away. `active` < 0: no active_rows. */
void relu2_quant_case(const KernelPlugin& r4d, const KernelPlugin& ref, int64_t M, int64_t n, int ue8m0,
                      int active, bool want_x) {
    const RadKernelInfo* g = r4d.row("relu2_clamped_quant_fp8_g32");
    const RadKernelInfo* o = ref.row("ref_relu2_clamped_quant_fp8");
    const std::string tag = fmt("relu2_clamped_quant_fp8 M=%lld n=%lld ue8m0=%d active=%d bf16 out=%d",
                                (long long)M, (long long)n, ue8m0, active, (int)want_x);
    if (!g || !o) { report(tag, false, "row missing"); return; }
    std::vector<uint16_t> x((size_t)(M * n));
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = rad_f32_to_bf16((i / 32) % 11 == 4 ? -std::fabs(nrm()) : nrm() * 6.0f);   /* dead groups too */
    const std::vector<uint8_t> q0((size_t)(M * n), 0x5a), s0((size_t)(M * n / 32 * 4), 0xff),
        y0((size_t)(M * n * 2), 0xa5);
    std::vector<uint8_t> hx = bytes(x), rq = q0, rs = s0, ry = y0, ha = bytes(std::vector<int32_t>{ active });
    Dbuf dx(hx), dq(q0), ds(s0), dy(y0), da(ha);
    auto tens = [&](uint8_t* xp, uint8_t* qp, uint8_t* sp, uint8_t* yp, uint8_t* ap) {
        std::vector<RadTensor> t = { tensor(xp, RAD_BF16, { M, n }), tensor(qp, RAD_F8E4M3, { M, n }),
                                     tensor(sp, RAD_F32, { M, n / 32 }), tensor(yp, RAD_BF16, { M, n }),
                                     tensor(ap, RAD_I32, { 1 }) };
        if (!want_x) t[3] = RadTensor{};
        if (active < 0) t[4] = RadTensor{};
        return t;
    };
    const std::vector<RadParam> ps = { pint("M", M), pint("n", n), pf64("limit", 16.0), pint("round", 1),
                                       pint("group", 32), pint("ue8m0", ue8m0), pstr("dtype", "bf16") };
    const int orc = run(o, tens(hx.data(), rq.data(), rs.data(), ry.data(), ha.data()), ps);
    const int grc = run(g, tens(dx.p, dq.p, ds.p, dy.p, da.p), ps);
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto q = dq.get(), sc = ds.get(), y = dy.get();
    size_t off = 0, soff = 0, yoff = 0;
    int worst = 0, yworst = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        const int d = std::abs((int)q[i] - (int)rq[i]);
        off += d != 0; worst = std::max(worst, d);
        const int e = std::abs((int)((const uint16_t*)y.data())[i] - (int)((const uint16_t*)ry.data())[i]);
        yoff += e != 0; yworst = std::max(yworst, e);
    }
    for (size_t i = 0; i < sc.size(); i += 4) soff += std::memcmp(&sc[i], &rs[i], 4) != 0;
    report(tag, orc == RAD_OK && grc == RAD_OK && worst <= 1 && off <= q.size() / 500 + 1 &&
                    yworst <= 2 && yoff <= q.size() / 100 + 1 && soff <= sc.size() / 4 / 100 + 1,
           fmt("orc=%d grc=%d codes off %zu (worst %d) scales off %zu bf16 off %zu (worst %d)", orc, grc,
               off, worst, soff, yoff, yworst));
}

/* The int8 trunk's two fused producers, relu2_clamped_had_quant_i8g (streams 0) and
 * wres_read_had_quant_i8g, against libref. A device tanhf / expf may move a rare bf16 value one ulp;
 * the rotation spreads it over its group's codes, one code at most. */
void had_producer_case(const KernelPlugin& r4d, const KernelPlugin& ref, int64_t M, int64_t n, int streams,
                       bool want_x) {
    const char* op = streams ? "wres_read_had_quant_i8g" : "relu2_clamped_had_quant_i8g";
    const RadKernelInfo* g = r4d.row(op);
    const RadKernelInfo* o = ref.row((std::string("ref_") + op).c_str());
    const std::string tag = fmt("%s M=%lld n=%lld streams=%d bf16 out=%d", op, (long long)M, (long long)n,
                                streams, (int)want_x);
    if (!g || !o) { report(tag, false, "row missing"); return; }
    const int64_t wide = streams ? streams * n : n;
    std::vector<uint16_t> x((size_t)(M * wide));
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = rad_f32_to_bf16((i % (size_t)n) / 128 == 3 ? (streams ? 0.0f : -1.0f) : nrm() * 3.0f);
    std::vector<float> lg((size_t)std::max(streams, 1)), w((size_t)n);
    for (auto& v : lg) v = nrm();
    for (auto& v : w) v = 1.0f + 0.2f * nrm();
    const std::vector<uint8_t> q0((size_t)(M * n), 0x5a), s0((size_t)(M * n / 128 * 4), 0xff),
        y0((size_t)(M * n * 2), 0xa5);
    std::vector<uint8_t> hx = bytes(x), hl = bytes(lg), hw = bytes(w), rq = q0, rs = s0, ry = y0;
    Dbuf dx(hx), dl(hl), dw(hw), dq(q0), ds(s0), dy(y0);
    auto tens = [&](uint8_t* xp, uint8_t* lp, uint8_t* wp, uint8_t* qp, uint8_t* sp, uint8_t* yp) {
        std::vector<RadTensor> t = { tensor(xp, RAD_BF16, { M, wide }) };
        if (streams) {
            t.push_back(tensor(lp, RAD_F32, { streams }));
            t.push_back(tensor(wp, RAD_F32, { n }));
        }
        t.push_back(tensor(qp, RAD_I8, { M, n }));
        t.push_back(tensor(sp, RAD_F32, { M, n / 128 }));
        t.push_back(want_x ? tensor(yp, RAD_BF16, { M, n }) : RadTensor{});
        return t;
    };
    std::vector<RadParam> ps = { pint("M", M), pint("n", n), pint("group", 128), pstr("dtype", "bf16") };
    if (streams) { ps.push_back(pint("streams", streams)); ps.push_back(pf64("eps", 1e-5)); ps.push_back(pf64("wadd", 0.0)); }
    else { ps.push_back(pf64("limit", 16.0)); ps.push_back(pint("round", 0)); }
    const int orc = run(o, tens(hx.data(), hl.data(), hw.data(), rq.data(), rs.data(), ry.data()), ps);
    const int grc = run(g, tens(dx.p, dl.p, dw.p, dq.p, ds.p, dy.p), ps);
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto q = dq.get(), sc = ds.get(), y = dy.get();
    size_t off = 0, yoff = 0;
    int worst = 0, yworst = 0;
    double srel = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        const int d = std::abs((int)(int8_t)q[i] - (int)(int8_t)rq[i]);
        off += d != 0; worst = std::max(worst, d);
        const int e = std::abs((int)((const uint16_t*)y.data())[i] - (int)((const uint16_t*)ry.data())[i]);
        yoff += e != 0; yworst = std::max(yworst, e);
    }
    for (size_t i = 0; i < sc.size() / 4; ++i) {
        const double a = ((const float*)sc.data())[i], b = ((const float*)rs.data())[i];
        const double e = std::fabs(a - b) / std::max(std::fabs(b), 1e-30);
        srel = e <= 1e30 ? std::max(srel, e) : 1e30;
    }
    report(tag, orc == RAD_OK && grc == RAD_OK && worst <= 1 && off <= q.size() / 100 + 1 && yworst <= 1 &&
                    yoff <= q.size() / 100 + 1 && srel < 5e-3,
           fmt("orc=%d grc=%d codes off %zu/%zu (worst %d) scale rel %.1e bf16 off %zu (worst %d)", orc, grc,
               off, q.size(), worst, srel, yoff, yworst));
}

/* embed_attn, the Pixtral tower's whole-image attention: two segments, against libref. */
void embed_attn_case(const KernelPlugin& r4d, const KernelPlugin& ref, int64_t hd, int64_t H, int64_t s0,
                     int64_t s1) {
    const RadKernelInfo* g = r4d.row(hd == 64 ? "embed_attn_h64_bf16" : "embed_attn_h128_bf16");
    const RadKernelInfo* o = ref.row("ref_embed_attn");
    const std::string tag = fmt("embed_attn head_dim=%lld heads=%lld segments %lld + %lld", (long long)hd,
                                (long long)H, (long long)s0, (long long)s1);
    if (!g || !o) { report(tag, false, "row missing"); return; }
    const int64_t M = s0 + s1, W = H * hd;
    std::vector<uint16_t> in[3];
    for (auto& v : in) { v.resize((size_t)(M * W)); for (auto& e : v) e = rad_f32_to_bf16(nrm()); }
    std::vector<uint8_t> hq = bytes(in[0]), hk = bytes(in[1]), hv = bytes(in[2]),
                         hc = bytes(std::vector<int32_t>{ 0, (int32_t)s0, (int32_t)M }),
                         ho((size_t)(M * W * 2), 0xa5), ro = ho;
    Dbuf dq(hq), dk(hk), dv(hv), dc(hc), dout(ho);
    auto tens = [&](uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* d, uint8_t* e) {
        return std::vector<RadTensor>{ tensor(a, RAD_BF16, { M, W }), tensor(b, RAD_BF16, { M, W }),
                                       tensor(c, RAD_BF16, { M, W }), tensor(d, RAD_I32, { 3 }),
                                       tensor(e, RAD_BF16, { M, W }) };
    };
    const std::vector<RadParam> ps = { pint("M", M), pint("head_dim", hd), pint("gqa", 1), pint("causal", 0),
                                       pint("max_seqlen", M), pf64("scale", 1.0 / std::sqrt((double)hd)),
                                       pstr("dtype", "bf16") };
    const int orc = run(o, tens(hq.data(), hk.data(), hv.data(), hc.data(), ro.data()), ps);
    const auto gt = tens(dq.p, dk.p, dv.p, dc.p, dout.p);
    const int64_t sb = scratch_of(g, gt, ps);
    void* scratch = nullptr;
    if (sb > 0) hipcheck(hipMalloc(&scratch, (size_t)sb), "scratch");
    const int grc = run(g, gt, ps, scratch, sb);
    hipcheck(hipDeviceSynchronize(), "sync");
    if (scratch) (void)hipFree(scratch);
    const auto got = dout.get();
    double se = 0, sr = 0;
    for (int64_t i = 0; i < M * W; ++i) {
        const double a = rad_bf16_to_f32(((const uint16_t*)got.data())[i]),
                     b = rad_bf16_to_f32(((const uint16_t*)ro.data())[i]);
        se += (a - b) * (a - b); sr += b * b;
    }
    const double rl = std::sqrt(se / std::max(sr, 1e-30));
    report(tag, orc == RAD_OK && grc == RAD_OK && sr > 0 && rl < 1e-2,
           fmt("orc=%d grc=%d rel_l2 %.2e", orc, grc, rl));
}

/* The optional o_q / o_scale: `out` unchanged by them, and the codes and scales those of
 * had_quant_act_i8g over `out`, at one scale per 128 and per 256 columns. libref's
 * mqa_attn_sparse has no such output, so its quantiser runs over the card's own `out`. */
void mqa_quant_case(const KernelPlugin& r4d, const KernelPlugin& ref, int64_t T, int64_t H, int64_t group) {
    const RadKernelInfo* g = r4d.row("mqa_attn_sparse_h256_bf16");
    const RadKernelInfo* o = ref.row("ref_had_quant_act_i8g");
    const std::string tag = fmt("mqa_attn_sparse o_q/o_scale T=%lld heads=%lld group=%lld", (long long)T,
                                (long long)H, (long long)group);
    if (!g || !o) { report(tag, false, "row missing"); return; }
    const int64_t n = H * D, ng = n / group, ctx = 3000, pages = (ctx + BS - 1) / BS, slots_n = pages * BS;
    std::vector<uint16_t> kv((size_t)(slots_n * 2 * D)), q((size_t)(T * n));
    for (auto& v : kv) v = rad_f32_to_bf16(nrm());
    for (auto& v : q) v = rad_f32_to_bf16(nrm() * 2.0f);
    std::vector<int32_t> len((size_t)T), slots((size_t)(T * TOPK), -1);
    for (int64_t r = 0; r < T; ++r) {
        len[(size_t)r] = r % 5 == 3 ? 0 : (int32_t)(TOPK - 37 * (r % 7));    /* a row of no slots too */
        for (int64_t k = 0; k < len[(size_t)r]; ++k)
            slots[(size_t)(r * TOPK + k)] = (int32_t)((r * 131 + k) % slots_n);
    }
    const std::vector<uint8_t> ho((size_t)(T * n * 2), 0xa5), hc((size_t)(T * n), 0x5a),
        hs((size_t)(T * ng * 4), 0xff);
    Dbuf dq(bytes(q)), dkv(bytes(kv)), dsl(bytes(slots)), dln(bytes(len)), dplain(ho), dout(ho),
        dcode(hc), dsc(hs);
    auto tens = [&](uint8_t* op) {
        return std::vector<RadTensor>{ tensor(dq.p, RAD_BF16, { T, H, D }),
                                       tensor(dkv.p, RAD_BF16, { pages, 1, BS, 2 * D }),
                                       tensor(dsl.p, RAD_I32, { T, TOPK }), tensor(dln.p, RAD_I32, { T }),
                                       tensor(op, RAD_BF16, { T, n }) };
    };
    const std::vector<RadParam> ps = { pint("M", T), pint("heads", H), pint("head_dim", D),
                                       pint("block_size", BS), pf64("scale", 0.0625),
                                       pstr("dtype", "bf16"), pstr("kv_dtype", "bf16") };
    auto fused = tens(dout.p);
    fused.push_back(tensor(dcode.p, RAD_I8, { T, n }));
    fused.push_back(tensor(dsc.p, RAD_F32, { T, ng }));
    const int64_t sb = scratch_of(g, tens(dplain.p), ps);
    void* scratch = nullptr;
    if (sb > 0) hipcheck(hipMalloc(&scratch, (size_t)sb), "scratch");
    const int rc1 = run(g, tens(dplain.p), ps, scratch, sb), rc2 = run(g, fused, ps, scratch, sb);
    hipcheck(hipDeviceSynchronize(), "sync");
    if (scratch) (void)hipFree(scratch);
    auto plain = dplain.get();
    const auto out = dout.get(), code = dcode.get(), sc = dsc.get();
    std::vector<uint8_t> rcode = hc, rs = hs;
    const int orc = run(o, { tensor(plain.data(), RAD_BF16, { T, n }), tensor(rcode.data(), RAD_I8, { T, n }),
                             tensor(rs.data(), RAD_F32, { T, ng }) },
                        { pint("M", T), pint("n", n), pint("group", group), pstr("dtype", "bf16") });
    size_t off = 0, bits = 0;
    int worst = 0;
    double srel = 0;
    for (size_t i = 0; i < out.size(); ++i) bits += out[i] != plain[i];
    for (size_t i = 0; i < code.size(); ++i) {
        const int d = std::abs((int)(int8_t)code[i] - (int)(int8_t)rcode[i]);
        off += d != 0;
        worst = std::max(worst, d);
    }
    for (int64_t i = 0; i < T * ng; ++i) {
        const double a = ((const float*)sc.data())[i], b = ((const float*)rs.data())[i];
        const double e = std::fabs(a - b) / std::max(std::fabs(b), 1e-30);
        srel = e <= 1e30 ? std::max(srel, e) : 1e30;
    }
    report(tag, rc1 == RAD_OK && rc2 == RAD_OK && orc == RAD_OK && bits == 0 && worst <= 1 &&
                    off <= code.size() / 1000 && srel < 1e-5,
           fmt("rc=%d/%d orc=%d out byte diffs %zu codes off %zu (worst %d) scale rel %.1e", rc1, rc2,
               orc, bits, off, worst, srel));
}

/* ====================================================================== the indexer */

/* dsa_token_score at 4 heads x 128, window 0, against libref; then dsa_token_select (top 2048,
 * window 0) on libref's scores, slot-identical. One sequence of `ctx` tokens; the T rows are its
 * last T positions (a prefill chunk or decode). */
/* `flat`: the score plane as the block passes it, one axis of rows packed at the live columns. */
void indexer_case(const KernelPlugin& r4d, const KernelPlugin& ref, int64_t T, int64_t ctx,
                  bool perf, bool flat = false) {
    const RadKernelInfo* gs = r4d.row("dsa_token_score_lanes_fp8");   /* libr3d below 16 heads */
    if (!gs) gs = r4d.row("dsa_token_score_fp8");
    const RadKernelInfo* os = ref.row("ref_dsa_token_score");
    const RadKernelInfo* gl = r4d.row("dsa_token_select_i32");
    const RadKernelInfo* ol = ref.row("ref_dsa_token_select");
    if (!gs || !os || !gl || !ol) { report("indexer", false, "row missing"); return; }
    const int64_t blocks = (ctx + BS - 1) / BS, cols = blocks * BS, pages = blocks + 1;
    const int64_t crow = IDX_D + 4;
    const float amp = std::getenv("SDSA_IDX_AMP") ? (float)std::atof(std::getenv("SDSA_IDX_AMP")) : 100.0f;
    /* the indexer cache: [pages, 1, 16, 132] rows, E4M3 codes + an f32 power-of-two scale */
    std::vector<uint8_t> cache((size_t)(pages * BS * crow), 0);
    for (int64_t s = 0; s < pages * BS; ++s) {
        uint8_t* p = cache.data() + s * crow;
        for (int64_t d = 0; d < IDX_D; ++d) p[d] = rad_f32_to_fp8e4m3(std::clamp(nrm() * amp, -448.0f, 448.0f));
        const float sc = std::ldexp(1.0f, -(int)(s % 5) - 6);
        std::memcpy(p + IDX_D, &sc, 4);
    }
    std::vector<int32_t> bt((size_t)blocks);
    for (int64_t b = 0; b < blocks; ++b) bt[(size_t)b] = (int32_t)((b * 7 + 3) % pages);
    std::vector<uint8_t> q((size_t)(T * IDX_H * IDX_D));
    for (auto& v : q) v = rad_f32_to_fp8e4m3(std::clamp(nrm() * amp, -448.0f, 448.0f));
    std::vector<float> qs((size_t)(T * IDX_H)), gate((size_t)(T * IDX_H));
    for (auto& v : qs) v = std::ldexp(1.0f, -(int)(rng() % 4) - 6);
    for (auto& v : gate) v = rad_bf16_to_f32(rad_f32_to_bf16(nrm()));
    std::vector<int32_t> pos((size_t)T), cu = { 0, (int32_t)T };
    for (int64_t r = 0; r < T; ++r) pos[(size_t)r] = (int32_t)(ctx - T + r);
    std::vector<float> score((size_t)(T * cols), 0.0f);

    std::vector<uint8_t> hq = q, hqs = bytes(qs), hg = bytes(gate), hc = cache, hbt = bytes(bt),
                         hp = bytes(pos), hcu = bytes(cu), hsc = bytes(score);
    Dbuf dq(hq), dqs(hqs), dg(hg), dc(hc), dbt(hbt), dp(hp), dcu(hcu), dsc(hsc);
    auto stens = [&](uint8_t* q_, uint8_t* qs_, uint8_t* g_, uint8_t* c_, uint8_t* bt_, uint8_t* p_,
                     uint8_t* cu_, uint8_t* o_) {
        RadTensor none{};
        return std::vector<RadTensor>{
            tensor(q_, RAD_F8E4M3, { T * IDX_H, IDX_D }), tensor(qs_, RAD_F32, { T * IDX_H, 1 }),
            tensor(g_, RAD_F32, { T, IDX_H }), tensor(c_, RAD_U8, { pages, 1, BS, crow }),
            tensor(bt_, RAD_I32, { 1, blocks }), tensor(p_, RAD_I32, { T }),
            tensor(cu_, RAD_I32, { 2 }),
            flat ? tensor(o_, RAD_F32, { T * cols }) : tensor(o_, RAD_F32, { T, cols }), none };
    };
    const std::vector<RadParam> sps = { pint("M", T), pint("n", IDX_D), pint("heads", IDX_H),
                                        pint("window", 0), pint("block_size", BS), pint("seqs", 1),
                                        pstr("dtype", "fp8_e4m3") };
    const int orc = run(os, stens(hq.data(), hqs.data(), hg.data(), hc.data(), hbt.data(), hp.data(),
                                  hcu.data(), hsc.data()), sps);
    const auto gt = stens(dq.p, dqs.p, dg.p, dc.p, dbt.p, dp.p, dcu.p, dsc.p);
    const int grc = run(gs, gt, sps);
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto gsc = dsc.get();
    size_t bad = 0, infs = 0;
    double worst = 0;
    for (size_t i = 0; i < score.size(); ++i) {
        const float w = ((const float*)hsc.data())[i], a = ((const float*)gsc.data())[i];
        if (std::isinf(w)) { infs += !(std::isinf(a) && std::signbit(a) == std::signbit(w)); continue; }
        const double e = std::fabs((double)a - w);
        worst = std::max(worst, e / (1e-3 + std::fabs(w)));
        const bool b_ = !(std::isfinite(a) && e <= 1e-3 + 5e-3 * std::fabs(w));
        if (b_ && bad < 6 && std::getenv("SDSA_DEBUG"))
            std::printf("    score[%zu] (row %zu col %zu) want %.6g got %.6g\n", i, i / (size_t)cols,
                        i % (size_t)cols, w, a);
        bad += b_;
    }
    std::string extra;
    if (perf) {
        Timer tm;
        extra = fmt("  %.1f us", tm.us([&] { run(gs, gt, sps); }, T >= 256 ? 5 : 50));
    }
    report(fmt("dsa_token_score heads=4 window=0 T=%lld ctx=%lld%s", (long long)T, (long long)ctx, flat ? " flat" : ""),
           orc == RAD_OK && grc == RAD_OK && bad == 0 && infs == 0,
           fmt("orc=%d grc=%d bad %zu inf mismatches %zu max rel %.2e%s", orc, grc, bad, infs, worst,
               extra.c_str()));

    /* select on libref's scores, both sides */
    dsc.put(hsc);
    std::vector<int32_t> sl0((size_t)(T * TOPK), 7), ln0((size_t)T, 7);
    std::vector<uint8_t> hsl = bytes(sl0), hln = bytes(ln0);
    Dbuf dsl(hsl), dln(hln);
    auto ltens = [&](uint8_t* sc_, uint8_t* bt_, uint8_t* p_, uint8_t* cu_, uint8_t* sl_, uint8_t* ln_) {
        return std::vector<RadTensor>{
            flat ? tensor(sc_, RAD_F32, { T * cols }) : tensor(sc_, RAD_F32, { T, cols }),
            tensor(bt_, RAD_I32, { 1, blocks }),
            tensor(p_, RAD_I32, { T }), tensor(cu_, RAD_I32, { 2 }),
            tensor(sl_, RAD_I32, { T, TOPK }), tensor(ln_, RAD_I32, { T }) };
    };
    const std::vector<RadParam> lps = { pint("M", T), pint("topk", TOPK), pint("window", 0),
                                        pint("block_size", BS), pint("seqs", 1) };
    const int olc = run(ol, ltens(hsc.data(), hbt.data(), hp.data(), hcu.data(), hsl.data(), hln.data()), lps);
    const auto glt = ltens(dsc.p, dbt.p, dp.p, dcu.p, dsl.p, dln.p);
    const int glc = run(gl, glt, lps);
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto gsl = dsl.get(), gln = dln.get();
    size_t sdiff = 0, ldiff = 0;
    for (size_t i = 0; i < hsl.size(); ++i) sdiff += gsl[i] != hsl[i];
    for (size_t i = 0; i < hln.size(); ++i) ldiff += gln[i] != hln[i];
    extra.clear();
    if (perf) {
        Timer tm;
        extra = fmt("  %.1f us", tm.us([&] { run(gl, glt, lps); }, T >= 256 ? 5 : 50));
    }
    report(fmt("dsa_token_select top=2048 window=0 T=%lld ctx=%lld (len %d)", (long long)T,
               (long long)ctx, ((const int32_t*)hln.data())[0]),
           olc == RAD_OK && glc == RAD_OK && sdiff == 0 && ldiff == 0,
           fmt("orc=%d grc=%d slot byte diffs %zu length diffs %zu%s", olc, glc, sdiff, ldiff,
               extra.c_str()));
}

/* ====================================================================== selection */

/* The libr4d row whose constraints hold for the block's geometry (rad_block_sdsa.h), by the
 * engine's own constraint_holds. Every op here has one libr4d row at its geometry, so the first
 * match is the one the selector resolves to. */
void selection_case(const KernelPlugin& r4d, const char* op, const char* want,
                    std::initializer_list<std::pair<const char*, long long>> ints,
                    std::initializer_list<std::pair<const char*, const char*>> strs) {
    rad::Geometry g;
    for (auto& [k, v] : ints) g.set_i(k, v);
    for (auto& [k, v] : strs) g.set_s(k, v);
    const RadKernelInfo* hit = r4d.find_if([&](const RadKernelInfo* k) {
        if (!k->op || std::strcmp(k->op, op) || k->domain != RAD_DOMAIN_DEVICE) return false;
        for (int j = 0; j < k->n_constraints; ++j)
            if (!rad::constraint_holds(k->constraints[j], g)) return false;
        return true;
    });
    report(fmt("selects %s for %s", want, g.str().c_str()), hit && !std::strcmp(hit->name, want),
           hit ? hit->name : "no row");
}

}  // namespace

/* dsa_token_score's tiled prefill form (64+ rows at 4, 8 or 16 heads) against its per-row form,
 * bit for bit: the same rows scored in bands of 32 (row_part), which the per-row kernel takes.
 * Three sequences, the boundaries inside the tiled form's token blocks, and rows past the last
 * sequence (-inf throughout). */
void tiled_score_case(const KernelPlugin& r4d, int64_t H, int64_t window, bool perf) {
    const RadKernelInfo* gs = (H < 16 && r4d.row("dsa_token_score_lanes_fp8"))
                                  ? r4d.row("dsa_token_score_lanes_fp8")
                                  : r4d.row("dsa_token_score_fp8");
    if (!gs) { report("tiled score", false, "row missing"); return; }
    constexpr int64_t T = 224, band = 32, crow = IDX_D + 4;
    const std::vector<int64_t> len = { 70, 80, 41 }, ctx = { 1500, 80, 3000 };  /* 191 live rows */
    const int64_t seqs = (int64_t)len.size(), blocks = (3000 + BS - 1) / BS, cols = blocks * BS;
    const int64_t pages = seqs * blocks + 1;
    std::vector<uint8_t> cache((size_t)(pages * BS * crow), 0);
    for (int64_t sl = 0; sl < pages * BS; ++sl) {
        uint8_t* p = cache.data() + sl * crow;
        for (int64_t d = 0; d < IDX_D; ++d) p[d] = rad_f32_to_fp8e4m3(std::clamp(nrm() * 100.0f, -448.0f, 448.0f));
        const float sc = std::ldexp(1.0f, -(int)(sl % 5) - 6);
        std::memcpy(p + IDX_D, &sc, 4);
    }
    std::vector<int32_t> bt((size_t)(seqs * blocks));
    for (int64_t i = 0; i < seqs * blocks; ++i) bt[(size_t)i] = (int32_t)((i * 7 + 3) % pages);
    std::vector<uint8_t> q((size_t)(T * H * IDX_D));
    for (auto& v : q) v = rad_f32_to_fp8e4m3(std::clamp(nrm() * 100.0f, -448.0f, 448.0f));
    std::vector<float> qs((size_t)(T * H)), gate((size_t)(T * H));
    for (auto& v : qs) v = std::ldexp(1.0f, -(int)(rng() % 4) - 6);
    for (auto& v : gate) v = rad_bf16_to_f32(rad_f32_to_bf16(nrm()));
    std::vector<int32_t> pos((size_t)T, 0), cu = { 0 };
    for (int64_t sq = 0, r = 0; sq < seqs; ++sq) {
        for (int64_t i = 0; i < len[(size_t)sq]; ++i, ++r)
            pos[(size_t)r] = (int32_t)(ctx[(size_t)sq] - len[(size_t)sq] + i);
        cu.push_back(cu.back() + (int32_t)len[(size_t)sq]);
    }
    std::vector<float> nan0((size_t)(T * cols), std::nanf(""));
    Dbuf dq(q), dqs(bytes(qs)), dg(bytes(gate)), dc(cache), dbt(bytes(bt)), dp(bytes(pos)),
        dcu(bytes(cu)), dfull(bytes(nan0)), dband(bytes(nan0));
    auto tens = [&](int64_t rows, uint8_t* o) {
        RadTensor none{};
        return std::vector<RadTensor>{
            tensor(dq.p, RAD_F8E4M3, { T * H, IDX_D }), tensor(dqs.p, RAD_F32, { T * H, 1 }),
            tensor(dg.p, RAD_F32, { T, H }), tensor(dc.p, RAD_U8, { pages, 1, BS, crow }),
            tensor(dbt.p, RAD_I32, { seqs, blocks }), tensor(dp.p, RAD_I32, { T }),
            tensor(dcu.p, RAD_I32, { seqs + 1 }), tensor(o, RAD_F32, { rows, cols }), none };
    };
    auto params = [&](int64_t M, int64_t part) {
        std::vector<RadParam> ps = { pint("M", M), pint("n", IDX_D), pint("heads", H),
                                     pint("window", window), pint("block_size", BS),
                                     pint("seqs", seqs), pstr("dtype", "fp8_e4m3") };
        if (part >= 0) ps.push_back(pint("row_part", part));
        return ps;
    };
    int rc = run(gs, tens(T, dfull.p), params(T, -1));
    for (int64_t pt = 0; pt < T / band && rc == RAD_OK; ++pt)
        rc = run(gs, tens(band, dband.p + pt * band * cols * 4), params(band, pt));
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto a = dfull.get(), b = dband.get();
    size_t diff = 0, nans = 0;
    for (size_t i = 0; i < (size_t)(T * cols); ++i) {
        uint32_t x, y;
        std::memcpy(&x, a.data() + i * 4, 4);
        std::memcpy(&y, b.data() + i * 4, 4);
        diff += x != y;
        nans += std::isnan(((const float*)a.data())[i]);
    }
    std::string extra;
    if (perf) {
        Timer tm;
        const auto t = tens(T, dfull.p);
        const auto ps = params(T, -1);
        extra = fmt("  %.1f us", tm.us([&] { run(gs, t, ps); }, 20));
    }
    report(fmt("dsa_token_score tiled == per-row, heads=%lld window=%lld, 3 seqs + 33 idle rows",
               (long long)H, (long long)window),
           rc == RAD_OK && diff == 0 && nans == 0,
           fmt("rc=%d differing words %zu unwritten %zu%s", rc, diff, nans, extra.c_str()));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s libr4d.so libref.so [--perf]\n", argv[0]);
        return 2;
    }
    const bool perf = argc > 3 && !std::strcmp(argv[3], "--perf");
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r4d, ref;
    if (!rad_devtest::open_r4d_and_ref(r4d, ref, argv[1], argv[2])) return 1;

    std::printf("selection at the block's geometries\n");
    for (long long M : { 1LL, 2048LL }) {
        for (long long H : { 16LL, 8LL }) {
            selection_case(r4d, "mqa_attn_sparse", "mqa_attn_sparse_h256_bf16",
                           { { "M", M }, { "heads", H }, { "head_dim", 256 }, { "block_size", 16 } },
                           { { "dtype", "bf16" }, { "kv_dtype", "bf16" } });
            selection_case(r4d, "mqa_attn_sparse", "mqa_attn_sparse_h256_fp8ds",
                           { { "M", M }, { "heads", H }, { "head_dim", 256 }, { "block_size", 16 } },
                           { { "dtype", "bf16" }, { "kv_dtype", "fp8_ds" } });
        }
        selection_case(r4d, "kv_store_fp8ds", "kv_store_fp8ds",
                       { { "M", M }, { "head_dim", 256 }, { "block_size", 16 } }, {});
        if (r4d.row("kv_store_streamed_fp8ds")) {
            selection_case(r4d, "kv_store_streamed", "kv_store_streamed_fp8ds",
                           { { "M", M }, { "head_dim", 256 }, { "n_head_kv", 1 }, { "block_size", 1 } },
                           { { "kv_dtype", "fp8_ds" } });
        }
        selection_case(r4d, "dsa_quant", "dsa_quant_pow2_e4m3", { { "M", M * 4 }, { "n", 128 } },
                       { { "dtype", "bf16" } });
        selection_case(r4d, "dsa_index_store", "dsa_index_store_fp8",
                       { { "M", M }, { "n", 128 }, { "block_size", 16 } }, {});
        selection_case(r4d, "dsa_token_score",
                       r4d.row("dsa_token_score_lanes_fp8") ? "dsa_token_score_lanes_fp8" : "dsa_token_score_fp8",
                       { { "M", M }, { "n", 128 }, { "heads", 4 }, { "window", 0 },
                         { "block_size", 16 }, { "seqs", 8 } },
                       { { "dtype", "fp8_e4m3" } });
        selection_case(r4d, "dsa_token_select", "dsa_token_select_i32",
                       { { "M", M }, { "topk", 2048 }, { "window", 0 }, { "block_size", 16 },
                         { "seqs", 8 } }, {});
    }

    std::printf("dsa_quant\n");
    dsa_quant_case(r4d, ref, "indexer q [T*4, 128]", 7, IDX_H, IDX_D, false, 0.0, false);
    dsa_quant_case(r4d, ref, "indexer q as [T, 4*128] pitched", 9, IDX_H, IDX_D, true, 0.0, false);
    dsa_quant_case(r4d, ref, "indexer k [T, 128]", 33, 1, IDX_D, false, 0.0, false);
    dsa_quant_case(r4d, ref, "n=100 floor 1e-4 (scalar path)", 13, 1, 100, false, 1e-4, false);
    dsa_quant_case(r4d, ref, "prefill q, T=2048", 2048, IDX_H, IDX_D, false, 0.0, perf);

    std::printf("kv_store_fp8ds\n");
    for (int64_t T : { 1, 5, 512 }) kv_store_case(r4d, ref, T, 16 * D, false);
    kv_store_case(r4d, ref, 2048, 16 * D, perf);

    if (r4d.row("kv_store_streamed_fp8ds")) {
        std::printf("kv_store_streamed_fp8ds\n");
        kv_store_streamed_fp8ds_case(r4d, ref);
    }

    std::printf("mqa_attn_sparse\n");
    const std::vector<MqaCase> cases = {
        { "decode, 2048 slots", 1, 16, 8000, false, {} },
        { "decode, 2048 slots", 1, 16, 8000, true, {} },
        { "decode x4, ragged lengths incl. 0", 4, 16, 3000, false, { 2048, 0, 1, 777 } },
        { "decode x4, ragged lengths incl. 0", 4, 16, 3000, true, { 15, 2048, 17, 0 } },
        { "TP2 (8 heads), 16 rows (split band edge)", 16, 8, 4000, true, { 2048, 1500, 33, 64 } },
        { "17 rows (wide split)", 17, 16, 4000, false, { 2048, 100, 1, 2047 } },
        { "64 rows (wide split edge)", 64, 16, 4000, true, { 2048, 1000, 0, 2047 } },
        { "65 rows (unsplit)", 65, 16, 4000, false, { 2048, 1000, 3, 2047 } },
        { "M=4 without scratch (unsplit)", 4, 16, 3000, false, {}, 1.0f, 0, true },
        { "large logits (q x 6)", 3, 16, 3000, false, {}, 6.0f },
        { "prefill 512 rows, short causal lists", 512, 16, 512, false,
          [] { std::vector<int32_t> v(512); for (int i = 0; i < 512; ++i) v[(size_t)i] = i + 1; return v; }() },
        { "prefill 512 rows at 2048 slots", 512, 16, 20000, false, {}, 1.0f, 64 },
        { "prefill 512 rows at 2048 slots", 512, 16, 20000, true, {}, 1.0f, 64 },
        { "prefill 2048 rows at 2048 slots", 2048, 16, 40000, false, {}, 1.0f, 32 },
        { "prefill 2048 rows at 2048 slots", 2048, 16, 40000, true, {}, 1.0f, 32 },
    };
    for (const auto& c : cases) mqa_case(r4d, ref, c, perf);
    mqa_identity_case(r4d);
    mqa_quant_case(r4d, ref, 1, 16, 128);
    mqa_quant_case(r4d, ref, 6, 8, 256);
    mqa_quant_case(r4d, ref, 65, 16, 256);
    relu2_quant_case(r4d, ref, 1, 4096, 1, -1, false);
    relu2_quant_case(r4d, ref, 37, 4096, 1, 20, true);
    relu2_quant_case(r4d, ref, 300, 96, 0, -1, true);
    relu2_quant_case(r4d, ref, 9000, 4096, 1, -1, false);
    had_producer_case(r4d, ref, 1, 12288, 0, false);
    had_producer_case(r4d, ref, 70, 2048, 0, true);
    had_producer_case(r4d, ref, 2048, 4096, 0, false);
    had_producer_case(r4d, ref, 1, 3072, 3, true);
    had_producer_case(r4d, ref, 33, 4096, 8, true);
    had_producer_case(r4d, ref, 2048, 3072, 3, false);
    embed_attn_case(r4d, ref, 128, 16, 1, 37);
    embed_attn_case(r4d, ref, 128, 16, 400, 112);
    embed_attn_case(r4d, ref, 64, 4, 61, 200);

    std::printf("indexer (ERNIE's rows at NemoChonk's geometry)\n");
    indexer_case(r4d, ref, 1, 5000, perf);
    indexer_case(r4d, ref, 4, 3000, false);
    indexer_case(r4d, ref, 64, 2100, false);
    indexer_case(r4d, ref, 512, 6000, perf);
    indexer_case(r4d, ref, 1, 2300, false, true);
    indexer_case(r4d, ref, 300, 2600, false, true);
    for (int64_t H : { 4, 8, 16 })
        for (int64_t w : { 0, 7 }) tiled_score_case(r4d, H, w, perf && H == 4 && w == 0);

    std::printf("sdsa on the card: %d failure(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
