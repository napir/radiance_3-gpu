/* cdna_ink_fused_device_test.cpp -- libcdna's port of libr4d's Inkling 2 fusions (cdna_ink_fused.hip)
 * against host references of the chains they replace: loop_ctl (two weightless rms norms, the
 * down, gain and forget projections, tanh and the blend), loop_ctl_blend, and attn_res_mix3 /
 * attn_res_mix4 (attn_res_mix at three and four queries, libref/ref_attn_res.cpp's contract).
 * libref has no row for these, so kbench cannot check them; the kernels are libr4d's 32-lane-wave
 * code run as two halves of each 64-lane wave, and this is what checks that port.
 *
 *   cdna_ink_fused_device_test <libcdna.so>    (skips, 77, without a gfx908 card) */
#include "rad_abi.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct Row {
    RadLaunchFn launch = nullptr;
    RadScratchFn scratch = nullptr;
};

Row find_row(void* h, const char* name) {
    Row r;
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return r;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (k && k->name && !std::strcmp(k->name, name)) { r.launch = k->launch; r.scratch = k->scratch; return r; }
    }
    return r;
}

float bf(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t tobf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

struct Params {
    std::vector<RadParam> p;
    std::vector<std::string> keep;
    void i(const char* k, int64_t v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void d(const char* k, double v) { RadParam x{}; x.key = k; x.kind = RAD_P_F64; x.dval = v; p.push_back(x); }
    void s(const char* k, const char* v) { keep.emplace_back(v); RadParam x{}; x.key = k; x.kind = RAD_P_STR; p.push_back(x); }
    void fix() { size_t j = 0; for (auto& x : p) if (x.kind == RAD_P_STR) x.sval = keep[j++].c_str(); }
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

int g_fail = 0, g_cases = 0;
std::vector<void*> g_owned;
void* up(const void* h, size_t bytes) {
    void* d = nullptr;
    if (hipMalloc(&d, std::max<size_t>(bytes, 4)) != hipSuccess) return nullptr;
    g_owned.push_back(d);
    if (h && bytes) (void)hipMemcpy(d, h, bytes, hipMemcpyHostToDevice);
    return d;
}
std::vector<uint16_t> down(const void* d, size_t n) {
    std::vector<uint16_t> v(n);
    (void)hipMemcpy(v.data(), d, n * 2, hipMemcpyDeviceToHost);
    return v;
}

std::vector<uint16_t> rnd_bf(std::mt19937& rng, size_t n, float sc) {
    std::normal_distribution<float> nd(0.0f, sc);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = tobf(nd(rng));
    return v;
}

/* rel_l2 of got against want, and every value written (no NaN fill left) */
void check(const char* what, const std::vector<uint16_t>& got, const std::vector<double>& want, double tol) {
    double e2 = 0, w2 = 0;
    bool nan = false;
    for (size_t i = 0; i < want.size(); ++i) {
        const double g = bf(got[i]);
        if (std::isnan(g)) nan = true;
        e2 += (g - want[i]) * (g - want[i]);
        w2 += want[i] * want[i];
    }
    const double rel = std::sqrt(e2 / std::max(w2, 1e-30));
    ++g_cases;
    const bool bad = nan || !(rel <= tol);
    if (bad) ++g_fail;
    std::printf("  %-44s rel_l2 %.3e%s%s\n", what, rel, nan ? " NaN" : "", bad ? "  FAIL" : "");
}

int launch(const Row& r, RadArgs& a) {
    const int64_t sb = r.scratch ? r.scratch(&a) : 0;
    a.scratch = sb > 0 ? up(nullptr, (size_t)sb) : nullptr;
    a.scratch_bytes = sb;
    const int rc = r.launch(&a, nullptr);
    if (hipDeviceSynchronize() != hipSuccess) return RAD_E_DEVICE;
    return rc;
}

/* loop_ctl: y = (1 - tanh(F g)) x + tanh(G g) msg, g = D [rms x | rms msg] (norms weightless and
 * rounded to bf16, as the chain's rmsnorm writes them; g in f32, as the fusion keeps it) */
void case_loop_ctl(const Row& r, std::mt19937& rng, int M, int n, int rank) {
    auto x = rnd_bf(rng, (size_t)M * n, 1.0f), msg = rnd_bf(rng, (size_t)M * n, 0.7f);
    auto wd = rnd_bf(rng, (size_t)rank * 2 * n, 0.02f);
    auto wg = rnd_bf(rng, (size_t)n * rank, 0.08f), wf = rnd_bf(rng, (size_t)n * rank, 0.08f);
    const float eps = 1e-6f;
    std::vector<double> want((size_t)M * n);
    for (int m = 0; m < M; ++m) {
        double sx = 0, sm = 0;
        for (int c = 0; c < n; ++c) { const double a = bf(x[m * n + c]), b = bf(msg[m * n + c]); sx += a * a; sm += b * b; }
        const float rx = 1.0f / std::sqrt((float)(sx / n) + eps), rm = 1.0f / std::sqrt((float)(sm / n) + eps);
        std::vector<double> xn(n), mn(n), g(rank);
        for (int c = 0; c < n; ++c) { xn[c] = bf(tobf(bf(x[m * n + c]) * rx)); mn[c] = bf(tobf(bf(msg[m * n + c]) * rm)); }
        for (int k = 0; k < rank; ++k) {
            double s = 0;
            for (int c = 0; c < n; ++c) s += bf(wd[(size_t)k * 2 * n + c]) * xn[c] + bf(wd[(size_t)k * 2 * n + n + c]) * mn[c];
            g[k] = s;
        }
        for (int c = 0; c < n; ++c) {
            double gp = 0, fp = 0;
            for (int k = 0; k < rank; ++k) { gp += bf(wg[(size_t)c * rank + k]) * g[k]; fp += bf(wf[(size_t)c * rank + k]) * g[k]; }
            want[(size_t)m * n + c] = (1.0 - std::tanh(fp)) * bf(x[m * n + c]) + std::tanh(gp) * bf(msg[m * n + c]);
        }
    }
    std::vector<uint16_t> y((size_t)M * n, 0x7FC0);
    void* dy = up(y.data(), y.size() * 2);
    RadTensor t[6] = { mk(up(x.data(), x.size() * 2), RAD_BF16, { M, n }), mk(up(msg.data(), msg.size() * 2), RAD_BF16, { M, n }),
                       mk(up(wd.data(), wd.size() * 2), RAD_BF16, { rank, 2 * n }),
                       mk(up(wg.data(), wg.size() * 2), RAD_BF16, { n, rank }), mk(up(wf.data(), wf.size() * 2), RAD_BF16, { n, rank }),
                       mk(dy, RAD_BF16, { M, n }) };
    Params P; P.i("M", M); P.i("n", n); P.i("rank", rank); P.d("eps", eps); P.s("dtype", "bf16"); P.fix();
    RadArgs a{}; a.t = t; a.n_t = 6; a.p = P.p.data(); a.n_p = (int)P.p.size(); a.world_size = 1;
    char what[96];
    std::snprintf(what, sizeof what, "loop_ctl M=%d n=%d rank=%d", M, n, rank);
    if (launch(r, a) != RAD_OK) { ++g_fail; ++g_cases; std::printf("  %-44s refused or failed  FAIL\n", what); return; }
    check(what, down(dy, y.size()), want, 2e-2);
}

void case_blend(const Row& r, std::mt19937& rng, int M, int n) {
    auto x = rnd_bf(rng, (size_t)M * n, 1.0f), msg = rnd_bf(rng, (size_t)M * n, 1.0f);
    auto gp = rnd_bf(rng, (size_t)M * n, 1.0f), fp = rnd_bf(rng, (size_t)M * n, 1.0f);
    std::vector<double> want((size_t)M * n);
    for (size_t i = 0; i < want.size(); ++i)
        want[i] = (1.0 - std::tanh((double)bf(fp[i]))) * bf(x[i]) + std::tanh((double)bf(gp[i])) * bf(msg[i]);
    std::vector<uint16_t> y((size_t)M * n, 0x7FC0);
    void* dy = up(y.data(), y.size() * 2);
    RadTensor t[5] = { mk(up(x.data(), x.size() * 2), RAD_BF16, { M, n }), mk(up(msg.data(), msg.size() * 2), RAD_BF16, { M, n }),
                       mk(up(gp.data(), gp.size() * 2), RAD_BF16, { M, n }), mk(up(fp.data(), fp.size() * 2), RAD_BF16, { M, n }),
                       mk(dy, RAD_BF16, { M, n }) };
    Params P; P.i("M", M); P.i("n", n); P.s("dtype", "bf16"); P.fix();
    RadArgs a{}; a.t = t; a.n_t = 5; a.p = P.p.data(); a.n_p = (int)P.p.size(); a.world_size = 1;
    char what[96];
    std::snprintf(what, sizeof what, "loop_ctl_blend M=%d n=%d", M, n);
    if (launch(r, a) != RAD_OK) { ++g_fail; ++g_cases; std::printf("  %-44s refused or failed  FAIL\n", what); return; }
    check(what, down(dy, y.size()), want, 1e-2);
}

/* attn_res_mix at NQ queries (ref_attn_res_mix's arithmetic), the states [nS, M, n], optional gains */
void case_mix(const Row& r, std::mt19937& rng, int NQ, int M, int n, int nS, bool gains) {
    const int K = nS + 1;
    auto st = rnd_bf(rng, (size_t)std::max(nS, 1) * M * n, 1.0f), cur = rnd_bf(rng, (size_t)M * n, 1.5f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> q(NQ, std::vector<float>(n)), w(NQ, std::vector<float>(n));
    for (auto& v : q) for (auto& e : v) e = nd(rng);
    for (auto& v : w) for (auto& e : v) e = 1.0f + 0.2f * nd(rng);
    const float eps = 1e-6f;
    std::vector<std::vector<double>> want(NQ, std::vector<double>((size_t)M * n));
    for (int t = 0; t < M; ++t) {
        std::vector<double> v((size_t)K * n);
        for (int i = 0; i < K; ++i)
            for (int c = 0; c < n; ++c) v[(size_t)i * n + c] = i < nS ? bf(st[((size_t)i * M + t) * n + c]) : bf(cur[(size_t)t * n + c]);
        for (int i = 0; i < K; ++i) {
            double s2 = 0;
            for (int c = 0; c < n; ++c) s2 += v[(size_t)i * n + c] * v[(size_t)i * n + c];
            const double rr = 1.0 / std::sqrt(s2 / n + eps);
            for (int c = 0; c < n; ++c) v[(size_t)i * n + c] *= rr;
        }
        for (int qi = 0; qi < NQ; ++qi) {
            std::vector<double> p(K), mm(n, 0.0);
            double mx = -1e300, den = 0;
            for (int i = 0; i < K; ++i) {
                double d = 0;
                for (int c = 0; c < n; ++c) d += v[(size_t)i * n + c] * q[qi][c];
                p[i] = d / std::sqrt((double)n);
                mx = std::max(mx, p[i]);
            }
            for (int i = 0; i < K; ++i) { p[i] = std::exp(p[i] - mx); den += p[i]; }
            for (int i = 0; i < K; ++i) for (int c = 0; c < n; ++c) mm[c] += p[i] / den * v[(size_t)i * n + c];
            if (gains) {
                double s2 = 0;
                for (int c = 0; c < n; ++c) s2 += mm[c] * mm[c];
                const double rr = 1.0 / std::sqrt(s2 / n + eps);
                for (int c = 0; c < n; ++c) mm[c] *= rr * w[qi][c];
            }
            for (int c = 0; c < n; ++c) want[qi][(size_t)t * n + c] = mm[c];
        }
    }
    std::vector<RadTensor> t((size_t)(2 + 3 * NQ));
    t[0] = mk(nS > 0 ? up(st.data(), st.size() * 2) : nullptr, RAD_BF16, { std::max(nS, 1), M, n });
    t[1] = mk(up(cur.data(), cur.size() * 2), RAD_BF16, { M, n });
    std::vector<void*> dy(NQ);
    for (int i = 0; i < NQ; ++i) {
        t[(size_t)(2 + i)] = mk(up(q[i].data(), (size_t)n * 4), RAD_F32, { n });
        std::vector<uint16_t> y((size_t)M * n, 0x7FC0);
        dy[i] = up(y.data(), y.size() * 2);
        t[(size_t)(2 + NQ + i)] = mk(dy[i], RAD_BF16, { M, n });
        if (gains) t[(size_t)(2 + 2 * NQ + i)] = mk(up(w[i].data(), (size_t)n * 4), RAD_F32, { n });
    }
    Params P; P.i("M", M); P.i("n", n); P.i("n_state", nS); P.d("eps", eps); P.s("dtype", "bf16"); P.fix();
    RadArgs a{}; a.t = t.data(); a.n_t = gains ? (int)t.size() : 2 + 2 * NQ; a.p = P.p.data(); a.n_p = (int)P.p.size();
    a.world_size = 1;
    char what[96];
    std::snprintf(what, sizeof what, "attn_res_mix%d M=%d n=%d n_state=%d%s", NQ, M, n, nS, gains ? " gains" : "");
    if (launch(r, a) != RAD_OK) { ++g_fail; ++g_cases; std::printf("  %-44s refused or failed  FAIL\n", what); return; }
    for (int i = 0; i < NQ; ++i) {
        char w2[112];
        std::snprintf(w2, sizeof w2, "%s y%d", what, i);
        check(w2, down(dy[i], (size_t)M * n), want[i], 1e-2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <libcdna.so>\n", argv[0]); return 2; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) { std::printf("no card: skipped\n"); return 77; }
    int dev = -1;
    for (int i = 0; i < ndev && dev < 0; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess && !std::strncmp(prop.gcnArchName, "gfx908", 6)) dev = i;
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
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror()); return 1; }
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (open && open() < 0) { std::fprintf(stderr, "rad_plugin_open refused\n"); return 1; }
    const Row lc = find_row(h, "loop_ctl_bf16"), lb = find_row(h, "loop_ctl_blend_bf16");
    const Row m3 = find_row(h, "attn_res_mix3_bf16"), m4 = find_row(h, "attn_res_mix4_bf16");
    if (!lc.launch || !lb.launch || !m3.launch || !m4.launch) { std::fprintf(stderr, "libcdna: missing rows\n"); return 1; }

    std::mt19937 rng(7);
    for (int M : { 1, 3, 8, 16 }) {
        case_loop_ctl(lc, rng, M, 2304, 64);
        case_loop_ctl(lc, rng, M, 1000, 40);    /* the unvectorised paths */
        case_blend(lb, rng, M, 2304);
        case_blend(lb, rng, M, 1003);
    }
    case_blend(lb, rng, 200, 2304);
    for (int M : { 1, 8, 33 }) {
        for (int nS : { 0, 1, 3, 4, 6 }) {
            case_mix(m3, rng, 3, M, 2304, nS, false);
            case_mix(m3, rng, 3, M, 2304, nS, true);
            case_mix(m4, rng, 4, M, 2304, nS, false);
        }
        case_mix(m3, rng, 3, M, 4000, 2, true);   /* past the register-cached path */
        case_mix(m4, rng, 4, M, 1000, 1, false);
    }
    for (void* d : g_owned) (void)hipFree(d);
    std::printf("  ink fused: %d cases, %d failure(s)\n%s\n", g_cases, g_fail, g_fail ? "FAIL" : "ok");
    return g_fail ? 1 : 0;
}
