/* cdna_moe_iqr_device_test.cpp -- libcdna's `moe_gemm_iqr` rows on a gfx908 card.
 *
 *   cdna_moe_iqr_device_test libcdna.so
 *
 * moe_gemm_q at i8a8h over routed experts stored as IQR-V4 weights (IQ4R-V4's gate_up and down):
 * each expert's B-bit codes [N, K] are a bitshift trellis down the rows, tail-biting over runs of
 * `run` rows, state (prev << B | code) mod 2^16 and value the computed hash
 * bytesum((state * A + Bc) & 0x3F3F3F3F) - 126, under one f32 scale a row and an f32 factor a
 * 128-K block ("scale.col"). Every expert is laid out by the row's own hooks and handed over as
 * device pointer tables (even and odd experts, or four classes for moe_gemm_q_mod4), the routed
 * rows sorted by expert with a few dropped slots at the end.
 *
 * Each case is held to the double-precision sum within the f32 accumulation and bf16 output
 * rounding: the gemv path (T <= 64) and the MFMA tile past it, token and sorted activation order,
 * an activation scale per 128 or per 256 of K, two to six bits. MOE_IQR_BENCH=1 times Qwen4-35B's
 * expert shapes instead (no reference). Seeded, no data files. Exit 77 (skipped) without a gfx908
 * card; with other cards visible, re-runs itself pinned to the gfx908 one.
 */
#include "rad_abi.h"
#include "rad_encoding.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct Row {
    RadLaunchFn launch = nullptr;
    RadScratchFn scratch = nullptr;
    RadLayoutFn layout = nullptr;
    RadRelayoutFn relayout = nullptr;
};

Row find_row(const char* path, const char* name) {
    Row r;
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return r; }
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (open && open() < 0) { std::fprintf(stderr, "%s: rad_plugin_open refused\n", path); return r; }
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return r;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->name || std::strcmp(k->name, name)) continue;
        r.launch = k->launch; r.scratch = k->scratch; r.layout = k->layout; r.relayout = k->relayout;
        return r;
    }
    return r;
}

float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

int mad_value(uint32_t st, uint32_t a, uint32_t b) {
    const uint32_t h = ((st & 0xFFFFFFu) * (a & 0xFFFFFFu) + b) & 0x3F3F3F3Fu;
    return (int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126;
}

struct Params {
    std::vector<RadParam> p;
    std::vector<std::string> keep;
    void i(const char* k, int64_t v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void s(const char* k, const char* v) {
        keep.emplace_back(v);
        RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = nullptr; p.push_back(x);
    }
    void fix() {
        size_t j = 0;
        for (auto& x : p) if (x.kind == RAD_P_STR) x.sval = keep[j++].c_str();
    }
};

RadTensor mk(void* d, uint32_t dt, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int i = 0;
    for (int64_t s : shape) t.shape[i++] = s;
    int64_t st = 1;
    for (int d2 = (int)t.rank - 1; d2 >= 0; --d2) { t.stride[d2] = st; st *= t.shape[d2]; }
    return t;
}

uint32_t udt(int B) {
    static const uint32_t kU[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    return kU[B - 1];
}

/* One expert's planes, its decoded int8 values and its laid-out blobs on the card. */
struct Expert {
    std::vector<uint8_t> codes;   /* [N][rowbytes], LSB first */
    std::vector<int8_t> table;    /* 2^16 */
    uint32_t mad[2] = { 0, 0 };
    std::vector<float> rs, cf;
    std::vector<int8_t> val;      /* [N][K] */
    void* dw = nullptr;
    void* ds = nullptr;
    size_t wbytes = 0, sbytes = 0;
};

struct Case {
    int M, N, K, E, top_k, B, run, ag, ncls, drop;
    bool sorted_a;
    int parts = 1;
    bool stacked = false;   /* the classes as stacked tables (stride[0] the entry), not pointer tables */
};

struct Tally { int cases = 0, fails = 0; double worst = 0; };
int g_dev_err = 0;

#define HC(x) do { if ((x) != hipSuccess) { ++g_dev_err; std::printf("  hip error at %d\n", __LINE__); return; } } while (0)

void run_case(Tally& T, const Row& cd, std::mt19937& rng, const Case& c, bool bench) {
    const int M = c.M, N = c.N, K = c.K, E = c.E, k = c.top_k, B = c.B, nkb = K / 128;
    const int Tr = M * k;
    const int64_t rb = ((int64_t)K * B + 7) / 8;
    /* routing: each token's k distinct experts, slots sorted by expert; the last `drop` rows of
     * the sorted order dropped (past off[E]) */
    std::vector<int> ex((size_t)Tr);
    {
        std::vector<int> perm(E);
        std::iota(perm.begin(), perm.end(), 0);
        for (int t = 0; t < M; ++t) {
            /* skew: low-numbered experts are hotter, so runs differ in length */
            for (int j = 0; j < k; ++j) {
                std::uniform_int_distribution<int> pick(j, E - 1);
                const int q = pick(rng);
                std::swap(perm[j], perm[q]);
            }
            for (int j = 0; j < k; ++j) ex[(size_t)t * k + j] = perm[j];
        }
    }
    const int drop = std::min(c.drop, Tr - 1);
    std::vector<int> order((size_t)Tr);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ex[a] < ex[b]; });
    std::vector<int32_t> sorted((size_t)Tr), off((size_t)E + 1, 0);
    const int live = Tr - drop;
    for (int i = 0; i < Tr; ++i) sorted[i] = i < live ? order[i] : -1;
    for (int i = 0; i < live; ++i) off[(size_t)ex[order[i]] + 1]++;
    for (int e = 0; e < E; ++e) off[(size_t)e + 1] += off[e];

    /* activations: token order [M, K] or sorted [Tr, K]; scales per (row, ag) */
    const int AR = c.sorted_a ? Tr : M;
    const int lda = K + 16;
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> ua(0.01f, 0.05f), urs(0.001f, 0.01f), ucf(0.5f, 2.0f);
    std::vector<int8_t> A((size_t)AR * lda, 0);
    std::vector<float> As((size_t)AR * (K / c.ag));
    for (int r = 0; r < AR; ++r) for (int kk = 0; kk < K; ++kk) A[(size_t)r * lda + kk] = (int8_t)code(rng);
    for (auto& v : As) v = ua(rng);

    /* experts */
    std::vector<Expert> X((size_t)E);
    std::uniform_int_distribution<uint32_t> u32;
    Params P;
    P.i("M", M); P.i("N", N); P.i("K", K); P.i("group", 128); P.i("a_group", c.ag);
    P.i("n_expert", E); P.i("top_k", k); P.s("dtype", "i8a8h");
    P.s("a_order", c.sorted_a ? "sorted" : "token");
    if (c.parts > 1) P.i("parts", c.parts);
    if (c.ncls == 2) { P.i("N_odd", N); P.i("K_odd", K); }
    else for (const char* s : { "N_1", "N_2", "N_3" }) P.i(s, N);
    if (c.ncls == 4) for (const char* s : { "K_1", "K_2", "K_3" }) P.i(s, K);
    P.fix();

    RadEncoding enc{};
    rad_enc_copy_str(enc.scheme, "trellis");
    rad_enc_copy_str(enc.transform, "fwht128");
    const int ic = rad_enc_add_plane(&enc, "codes", udt(B), 1, 1);
    const int is = rad_enc_add_plane(&enc, "scale", RAD_F32, 1, 0);
    const int it = rad_enc_add_table(&enc, "trellis", RAD_I8, 65536, 1);
    enc.plane[it].block[0] = c.run;
    const int im = rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
    const int ics = rad_enc_add_plane(&enc, "scale.col", RAD_F32, 0, 128);

    uint32_t wdt = 0, sdt = 0;
    for (int e = 0; e < E; ++e) {
        Expert& x = X[(size_t)e];
        x.codes.assign((size_t)(N * rb), 0);
        for (auto& b : x.codes) b = (uint8_t)(u32(rng) & 0xFF);
        x.mad[0] = u32(rng) | 1u; x.mad[1] = u32(rng);
        x.table.resize(65536);
        for (uint32_t s = 0; s < 65536; ++s) x.table[s] = (int8_t)mad_value(s, x.mad[0], x.mad[1]);
        x.rs.resize((size_t)N); x.cf.resize((size_t)nkb);
        for (auto& v : x.rs) v = urs(rng);
        for (auto& v : x.cf) v = ucf(rng);
        if (!bench) {
            /* decode: down the rows of each column, tail-biting over runs */
            auto cb = [&](int row, int col) {
                const int64_t o = (int64_t)col * B;
                const uint8_t* p = x.codes.data() + (size_t)row * rb + (o >> 3);
                uint32_t w = p[0];
                if ((o >> 3) + 1 < rb) w |= (uint32_t)p[1] << 8;
                return (w >> (o & 7)) & ((1u << B) - 1u);
            };
            x.val.assign((size_t)N * K, 0);
            const int pre = (16 + B - 1) / B;
            for (int col = 0; col < K; ++col)
                for (int r0 = 0; r0 < N; r0 += c.run) {
                    uint32_t st = 0;
                    for (int r = r0 + c.run - pre; r < r0 + c.run; ++r) st = ((st << B) | cb(r, col)) & 0xFFFFu;
                    for (int r = r0; r < r0 + c.run; ++r) {
                        st = ((st << B) | cb(r, col)) & 0xFFFFu;
                        x.val[(size_t)r * K + col] = x.table[st];
                    }
                }
        }
        /* layout */
        RadTensor wpl[3] = { mk(x.codes.data(), udt(B), { N, K }), mk(x.table.data(), RAD_I8, { 65536, 1 }),
                             mk(x.mad, RAD_U32, { 2, 1 }) };
        const int wsel[3] = { ic, it, im };
        RadTensor spl[2] = { mk(x.rs.data(), RAD_F32, { N, 1 }), mk(x.cf.data(), RAD_F32, { 1, nkb }) };
        const int ssel[2] = { is, ics };
        const int opw = (e % c.ncls) == 0 ? 2 : 4 + 2 * (e % c.ncls);
        RadLayout lw{}, ls{};
        int rc = cd.layout(P.p.data(), (int)P.p.size(), opw, &enc, wsel, wpl, 3, &lw);
        if (rc == RAD_OK) rc = cd.layout(P.p.data(), (int)P.p.size(), opw + 1, &enc, ssel, spl, 2, &ls);
        if (rc != RAD_OK) { ++T.cases; ++T.fails; std::printf("  layout rc %d\n", rc); return; }
        std::vector<uint8_t> bw((size_t)lw.bytes), bs((size_t)ls.bytes);
        rc = cd.relayout(P.p.data(), (int)P.p.size(), opw, &enc, wsel, wpl, 3, bw.data(), lw.bytes);
        if (rc == RAD_OK) rc = cd.relayout(P.p.data(), (int)P.p.size(), opw + 1, &enc, ssel, spl, 2, bs.data(), ls.bytes);
        if (rc != RAD_OK) { ++T.cases; ++T.fails; std::printf("  relayout rc %d\n", rc); return; }
        wdt = lw.dtype; sdt = ls.dtype;
        HC(hipMalloc(&x.dw, bw.size()));
        HC(hipMalloc(&x.ds, bs.size()));
        HC(hipMemcpy(x.dw, bw.data(), bw.size(), hipMemcpyHostToDevice));
        HC(hipMemcpy(x.ds, bs.data(), bs.size(), hipMemcpyHostToDevice));
        x.wbytes = bw.size();
        x.sbytes = bs.size();
    }

    /* the reference */
    std::vector<double> want((size_t)Tr * N, 0.0), mag((size_t)Tr * N, 0.0);
    if (!bench)
        for (int e = 0; e < E; ++e)
            for (int i = off[e]; i < off[(size_t)e + 1]; ++i) {
                const int tok = c.sorted_a ? i : sorted[i] / k;
                const int8_t* a = A.data() + (size_t)tok * lda;
                const Expert& x = X[(size_t)e];
                for (int n = 0; n < N; ++n) {
                    double s = 0, s2 = 0;
                    for (int kb = 0; kb < nkb; ++kb) {
                        long long is_ = 0, ia = 0;
                        const int8_t* v = x.val.data() + (size_t)n * K + kb * 128;
                        for (int j = 0; j < 128; ++j) {
                            is_ += (long long)v[j] * a[kb * 128 + j];
                            ia += std::llabs((long long)v[j] * a[kb * 128 + j]);
                        }
                        const double f = (double)x.cf[kb] * As[(size_t)tok * (K / c.ag) + kb * 128 / c.ag];
                        s += f * is_;
                        s2 += f * ia;
                    }
                    want[(size_t)i * N + n] = s * x.rs[n];
                    mag[(size_t)i * N + n] = s2 * x.rs[n];
                }
            }

    /* device operands */
    std::vector<void*> owned;
    auto up = [&](const void* h, size_t bytes) -> void* {
        void* d = nullptr;
        if (hipMalloc(&d, std::max<size_t>(bytes, 4)) != hipSuccess) { ++g_dev_err; return nullptr; }
        owned.push_back(d);
        if (bytes && h) (void)hipMemcpy(d, h, bytes, hipMemcpyHostToDevice);
        return d;
    };
    void* dA = up(A.data(), A.size());
    void* dAs = up(As.data(), As.size() * 4);
    void* dso = up(sorted.data(), sorted.size() * 4);
    void* doff = up(off.data(), off.size() * 4);
    std::vector<uint16_t> y((size_t)Tr * N, 0x7FC0);   /* NaN: every row must be written */
    void* dY = up(y.data(), y.size() * 2);
    std::vector<RadTensor> t((size_t)(c.ncls == 4 ? 13 : 9));
    t[0] = mk(dA, RAD_I8, { AR, K }); t[0].stride[0] = lda;
    t[1] = mk(dAs, RAD_F32, { AR, K / c.ag });
    t[4] = mk(dso, RAD_I32, { Tr });
    t[5] = mk(doff, RAD_I32, { E + 1 });
    t[(size_t)(c.ncls == 4 ? 12 : 8)] = mk(dY, RAD_BF16, { Tr, N });
    for (int q = 0; q < c.ncls; ++q) {
        std::vector<void*> pw, ps;
        for (int e = q; e < E; e += c.ncls) { pw.push_back(X[(size_t)e].dw); ps.push_back(X[(size_t)e].ds); }
        const int ow = q == 0 ? 2 : 4 + 2 * q;
        if (c.stacked) {
            /* the class's entries back to back, the layout's bytes each */
            const size_t wb = X[(size_t)q].wbytes, sbb = X[(size_t)q].sbytes;
            uint8_t* tw = (uint8_t*)up(nullptr, wb * pw.size());
            uint8_t* ts = (uint8_t*)up(nullptr, sbb * ps.size());
            for (size_t j = 0; j < pw.size(); ++j) {
                (void)hipMemcpy(tw + j * wb, pw[j], wb, hipMemcpyDeviceToDevice);
                (void)hipMemcpy(ts + j * sbb, ps[j], sbb, hipMemcpyDeviceToDevice);
            }
            t[(size_t)ow] = mk(tw, wdt, { (int64_t)pw.size(), N, K });
            t[(size_t)ow + 1] = mk(ts, sdt, { (int64_t)ps.size(), N, nkb });
        } else {
            void* tw = up(pw.data(), pw.size() * sizeof(void*));
            void* ts = up(ps.data(), ps.size() * sizeof(void*));
            t[(size_t)ow] = mk(tw, wdt, { (int64_t)pw.size(), N, K }); t[(size_t)ow].stride[0] = 0;
            t[(size_t)ow + 1] = mk(ts, sdt, { (int64_t)ps.size(), N, nkb }); t[(size_t)ow + 1].stride[0] = 0;
        }
    }
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = P.p.data(); a.n_p = (int)P.p.size(); a.world_size = 1;
    const int64_t sb = cd.scratch ? cd.scratch(&a) : 0;
    void* dscr = up(nullptr, (size_t)std::max<int64_t>(sb, 0));
    a.scratch = dscr; a.scratch_bytes = sb;
    int rc = cd.launch(&a, nullptr);
    if (hipDeviceSynchronize() != hipSuccess) { rc = RAD_E_DEVICE; ++g_dev_err; }
    if (rc == RAD_OK && bench) {
        for (int w = 0; w < 3; ++w) cd.launch(&a, nullptr);
        hipEvent_t e0, e1; (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
        (void)hipEventRecord(e0, nullptr);
        for (int it2 = 0; it2 < 20; ++it2) cd.launch(&a, nullptr);
        (void)hipEventRecord(e1, nullptr); (void)hipEventSynchronize(e1);
        float ms = 0; (void)hipEventElapsedTime(&ms, e0, e1);
        int act = 0;
        for (int e = 0; e < E; ++e) act += off[(size_t)e + 1] > off[e];
        const double us = ms * 1000.0 / 20;
        std::printf("  bench M=%4d N=%d K=%d B=%d: %8.1f us, %d experts, %.0f GB/s of weight\n", M, N, K, B, us,
                    act, (double)act * N * K * B / 8 / (us * 1e3));
    }
    if (rc == RAD_OK) (void)hipMemcpy(y.data(), dY, y.size() * 2, hipMemcpyDeviceToHost);
    for (void* d : owned) (void)hipFree(d);
    for (auto& x : X) { (void)hipFree(x.dw); (void)hipFree(x.ds); }
    ++T.cases;
    if (rc != RAD_OK) {
        ++T.fails;
        std::printf("  FAIL rc %d M=%d N=%d K=%d B=%d\n", rc, M, N, K, B);
        return;
    }
    if (bench) return;
    double worst = 0;
    long long nan = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const float got = bf16_to_f32(y[i]);
        if (std::isnan(got)) { ++nan; worst = 1e9; continue; }
        const double tol = std::fabs(want[i]) / 128.0 + mag[i] * 1e-5 + 1e-6;
        worst = std::max(worst, std::fabs((double)got - want[i]) / tol);
    }
    T.worst = std::max(T.worst, worst);
    if (!(worst <= 1.0)) {
        ++T.fails;
        std::printf("  FAIL M=%d N=%d K=%d E=%d k=%d B=%d run=%d ag=%d cls=%d drop=%d %s: worst |err|/tol %.3f, %lld unwritten\n",
                    M, N, K, E, k, B, c.run, c.ag, c.ncls, drop, c.sorted_a ? "sorted" : "token", worst, nan);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s libcdna.so\n", argv[0]); return 2; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) { std::printf("no card: skipped\n"); return 77; }
    int dev = -1;
    for (int i = 0; i < ndev && dev < 0; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess && !std::strncmp(prop.gcnArchName, "gfx908", 6))
            dev = i;
    }
    if (dev < 0) { std::printf("no gfx908 card among the %d visible: skipped\n", ndev); return 77; }
    if (ndev > 1 && !std::getenv("RAD_CDNA_TEST_PINNED")) {
        const std::string vis = std::to_string(dev);
        setenv("ROCR_VISIBLE_DEVICES", vis.c_str(), 1);
        setenv("RAD_CDNA_TEST_PINNED", "1", 1);
        std::fflush(stdout);
        execv("/proc/self/exe", argv);
        return 1;
    }
    if (hipSetDevice(dev) != hipSuccess) return 1;

    const Row cd = find_row(argv[1], "moe_gemm_iqr");
    const Row cd4 = find_row(argv[1], "moe_gemm_iqr_mod4");
    if (!cd.launch || !cd.layout || !cd.relayout || !cd4.launch) { std::fprintf(stderr, "libcdna: no moe_gemm_iqr rows\n"); return 1; }

    Tally T;
    std::mt19937 rng(23);
    if (const char* b = std::getenv("MOE_IQR_BENCH"); b && !std::strcmp(b, "inkling")) {
        /* Inkling 2 Mini: 128 experts, top 8; gate_up 2304 x 2304 (run 128), down 2304 x 1152 (run 256) */
        for (int M : { 1, 2, 4, 8, 16, 64, 512 }) {
            run_case(T, cd, rng, { M, 2304, 2304, 128, 8, 4, 128, 128, 2, 0, false }, true);
            run_case(T, cd, rng, { M, 2304, 1152, 128, 8, 4, 256, 128, 2, 0, true }, true);
        }
        std::printf("  %d failure(s)\n", T.fails);
        return T.fails ? 1 : 0;
    }
    if (std::getenv("MOE_IQR_BENCH")) {
        /* Qwen4-35B-A3B: 256 experts, top 8; gate_up 1024 x 2048 (run 128), down 2048 x 512 (run 256) */
        for (int M : { 1, 2, 4, 8, 16, 64, 512, 2048 }) {
            run_case(T, cd, rng, { M, 1024, 2048, 256, 8, 4, 128, 128, 2, 0, false, 2 }, true);
            run_case(T, cd, rng, { M, 2048, 512, 256, 8, 4, 256, 128, 2, 0, true }, true);
        }
        std::printf("  %d failure(s)\n", T.fails);
        return T.fails ? 1 : 0;
    }
    /* the gemv path (T <= 64) and the MFMA tile (BM 16 / 32 / 64) */
    for (int M : { 1, 2, 3, 5, 8, 40, 200 })
        for (int B : { 4, 2, 3, 5, 6 }) {
            const int run = B == 4 ? 128 : 256;
            run_case(T, cd, rng, { M, 256, 512, 16, 4, B, run, 128, 2, M > 2 ? 3 : 0, false, B == 4 ? 2 : 1 }, false);
            run_case(T, cd, rng, { M, 512, 256, 32, 8, B, 256, 128, 2, 0, true }, false);
        }
    for (int M : { 1, 6, 120 }) {
        run_case(T, cd, rng, { M, 256, 512, 8, 2, 4, 128, 256, 2, 1, false }, false);      /* a_group 256 */
        run_case(T, cd4, rng, { M, 256, 384, 12, 3, 4, 128, 128, 4, 2, false }, false);    /* four classes */
        run_case(T, cd, rng, { M, 384, 256, 6, 6, 3, 128, 128, 2, 0, true }, false);       /* one row a slot of every expert */
        run_case(T, cd, rng, { M, 256, 512, 16, 4, 4, 128, 128, 2, 1, false, 2, true }, false);  /* stacked tables */
        run_case(T, cd4, rng, { M, 256, 384, 12, 3, 5, 128, 128, 4, 0, false, 1, true }, false); /* stacked, four classes */
    }
    std::printf("  moe_gemm_iqr: %d cases, %d failure(s); worst |err|/tol %.3f\n", T.cases, T.fails, T.worst);
    if (g_dev_err) std::printf("  %d device call(s) failed\n", g_dev_err);
    const bool bad = T.fails || g_dev_err || T.cases == 0;
    std::printf(bad ? "FAIL\n" : "ok\n");
    return bad ? 1 : 0;
}
