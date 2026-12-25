/* NemoChonk's gated DeltaProduct mixer on the card: libr4d's gdp_update and gdp_chunk rows
 * (libr4d/r4d_gdp.hip) against libref's launches of the same ops, and the libgeneric rows that
 * serve the rest of the mixer (arch/mistrallarge5/rad_block_gdp.h: ple_conv, act_mul, the
 * gainless rmsnorm over head_v groups, mul_weight) against libref at the mixer's shapes.
 *
 * Every token operand is laid out as the block issues it: q, k and v are column slices of the
 * convolution's [T, q|k|v] rows, a and b of the [T, a|b] projection's, each read at the fused
 * row's pitch. Inputs draw a release-like spread of decays (one head at layer 0's A_log 7.84,
 * dt_bias 3.5, whose state is wiped every token), a few zero keys (the L2 eps alone in the root),
 * decay logits past softplus's threshold and saturated betas. Both plugins are dlopen'd and rows
 * found by name, so the device answer is the one the engine would reach.
 *
 * Usage: gdp_device_test libr4d.so libref.so [--perf]. Exits 77 when no gfx12 card is visible;
 * libr3d.so in libr4d.so's place runs its rows of the same names on gfx110x.
 * --perf adds the timing table at NemoChonk's shapes (24 heads, TP1; 12, TP2; 40, Flash) and
 * libr4d's gdn_chunk_scan at the equivalent expanded-step count for comparison. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using Fn = int (*)(const RadArgs*, RadStream);

constexpr int K = 128;

std::mt19937 rng(20261217);
float nrm() { static std::normal_distribution<float> d(0.f, 1.f); return d(rng); }
float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
uint16_t bf(float x) { return rad_f32_to_bf16(x); }
float fb(uint16_t h) { return rad_bf16_to_f32(h); }

RadTensor tensor(const void* p, uint32_t dt, std::vector<int64_t> shape,
                 std::vector<int64_t> strides = {}) {
    RadTensor t{};
    t.data = const_cast<void*>(p);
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

struct Params {
    std::vector<RadParam> p;
    void i(const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void f(const char* k, double v) { RadParam x{}; x.key = k; x.kind = RAD_P_F64; x.dval = v; p.push_back(x); }
    void s(const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); }
};

double rel_l2_bf(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, double* norm) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = fb(ref[i]), g = fb(got[i]);
        se += (g - r) * (g - r);
        sr += r * r;
    }
    if (norm) *norm = std::sqrt(sr);
    return std::sqrt(se / std::max(sr, 1e-30));
}
double rel_l2_f(const std::vector<float>& ref, const std::vector<float>& got, double* maxabs) {
    double se = 0, sr = 0, ma = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double)got[i] - ref[i];
        se += d * d;
        sr += (double)ref[i] * ref[i];
        ma = std::max(ma, std::fabs(d));
        if (std::isnan(got[i]) != std::isnan(ref[i])) ma = INFINITY;
    }
    if (maxabs) *maxabs = ma;
    return std::sqrt(se / std::max(sr, 1e-30));
}

/* ================================================================== the gated DeltaProduct */

struct Case {
    const char* name;
    bool chunk;
    std::vector<int> len;       /* tokens a sequence */
    int H = 24, V = 64, n = 3;
    int width = 1;              /* state_idx columns (verify: candidates a row) */
    std::vector<int> accepted;  /* verify: num_accepted a sequence (empty: all 1) */
    std::vector<int> init;      /* has_init a sequence (empty: all 1) */
    int dead = -1;              /* a sequence whose slot is -1 */
    bool edges = true;          /* zero keys, softplus past 20, saturated betas */
    int chunk_param = 64;
    bool perf = false;          /* a timing row, not a correctness one */
    bool anchor = false;        /* state_form anchor: columns 0..2 the anchor, 3..5 the records */
    double lower_bound = 0.0;   /* < 0: Flash step-0 log-decay clamp */
};

struct Data {
    int T = 0, N = 0, cw = 0, abw = 0, slots = 0;
    std::vector<uint16_t> qkv, ab, o;
    std::vector<float> alog, dtb, state;
    std::vector<int32_t> idx, cu, acc, init;
};

Data make(const Case& c) {
    Data d;
    d.N = (int)c.len.size();
    d.cu.assign(d.N + 1, 0);
    for (int s = 0; s < d.N; ++s) d.cu[s + 1] = d.cu[s] + c.len[s];
    d.T = d.cu[d.N];
    const int H = c.H, V = c.V, n = c.n;
    /* The fused rows, each a little wider than its parts so the views carry a real pitch. */
    d.cw = H * K + H * n * K + H * n * V + 16;
    d.abw = H + H * n + 8;
    d.qkv.resize((size_t)d.T * d.cw);
    for (auto& x : d.qkv) x = bf(nrm());
    d.ab.resize((size_t)d.T * d.abw);
    for (int t = 0; t < d.T; ++t) {
        for (int h = 0; h < H; ++h) d.ab[(size_t)t * d.abw + h] = bf(1.5f * nrm());
        for (int j = 0; j < H * n; ++j) d.ab[(size_t)t * d.abw + H + j] = bf(1.5f * nrm());
        for (int j = H + H * n; j < d.abw; ++j) d.ab[(size_t)t * d.abw + j] = bf(9.f);
    }
    if (c.edges) {
        for (int t = 0; t < d.T; t += 7) {
            const int h = t % H, j = t % n;
            uint16_t* kp = &d.qkv[(size_t)t * d.cw + H * K + (size_t)(h * n + j) * K];
            std::fill(kp, kp + K, (uint16_t)0);                             /* a zero key */
        }
        for (int t = 3; t < d.T; t += 11) d.ab[(size_t)t * d.abw + (t % H)] = bf(30.f);
        for (int t = 5; t < d.T; t += 13) {
            d.ab[(size_t)t * d.abw + H + (t % (H * n))] = bf(t % 2 ? 25.f : -25.f);
        }
        for (int t = 2; t < d.T; t += 17) d.ab[(size_t)t * d.abw + ((t + 1) % H)] = bf(-30.f);
    }
    d.alog.resize(H);
    d.dtb.resize(H);
    for (int h = 0; h < H; ++h) { d.alog[h] = uni(-4.f, 1.5f); d.dtb[h] = uni(-5.f, 1.f); }
    d.alog[0] = 7.84f; d.dtb[0] = 3.5f;           /* layer 0's head 5: g = -8900 a token */
    if (H > 2) { d.alog[1] = -8.f; d.dtb[1] = -6.f; }   /* almost no decay */
    /* Slots: width a sequence, shuffled, and two the batch never names. */
    d.slots = d.N * c.width + 2;
    std::vector<int32_t> perm(d.slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    d.idx.resize((size_t)d.N * c.width);
    for (int s = 0; s < d.N; ++s)
        for (int j = 0; j < c.width; ++j) d.idx[(size_t)s * c.width + j] = perm[(size_t)s * c.width + j];
    /* The anchor's row names one anchor slot in columns 0..2 and one factor slot in 3..5 (the core's
     * two copies, KVManager::state_index_row). */
    if (c.anchor)
        for (int s = 0; s < d.N; ++s)
            for (int j = 0; j < c.width; ++j)
                d.idx[(size_t)s * c.width + j] = perm[(size_t)s * c.width + (j < 3 ? 0 : 3)];
    if (c.dead >= 0)
        for (int j = 0; j < c.width; ++j) d.idx[(size_t)c.dead * c.width + j] = -1;
    d.state.resize((size_t)d.slots * H * V * K);
    for (auto& x : d.state) x = 0.3f * nrm();
    /* A factor block starts zero, as the core clears a granted slot: a zero record replays as the
     * identity. */
    if (c.anchor)
        for (int s = 0; s < d.N; ++s)
            std::fill(d.state.begin() + (size_t)perm[(size_t)s * c.width + 3] * H * V * K,
                      d.state.begin() + (size_t)(perm[(size_t)s * c.width + 3] + 1) * H * V * K, 0.f);
    d.acc = c.accepted.empty() ? std::vector<int32_t>(d.N, 1) : c.accepted;
    d.init = c.init.empty() ? std::vector<int32_t>(d.N, 1) : c.init;
    d.o.assign((size_t)d.T * H * V, bf(7.f));
    return d;
}

struct Bufs { const void *qkv, *ab, *alog, *dtb, *idx, *cu, *acc, *init; void *state, *o; };

int launch_gdp(const Case& c, const Data& d, const Bufs& b, Fn fn, RadStream stream = nullptr,
               void* scratch = nullptr, int64_t scratch_bytes = 0) {
    const int H = c.H, V = c.V, n = c.n, T = d.T;
    const uint16_t* base = (const uint16_t*)b.qkv;
    const uint16_t* abb = (const uint16_t*)b.ab;
    std::vector<RadTensor> t;
    t.push_back(tensor(base, RAD_BF16, { T, H, K }, { d.cw, K, 1 }));
    t.push_back(tensor(base + H * K, RAD_BF16, { T, H, n, K }, { d.cw, n * K, K, 1 }));
    t.push_back(tensor(base + H * K + H * n * K, RAD_BF16, { T, H, n, V }, { d.cw, n * V, V, 1 }));
    t.push_back(tensor(abb, RAD_BF16, { T, H }, { d.abw, 1 }));
    t.push_back(tensor(abb + H, RAD_BF16, { T, H, n }, { d.abw, n, 1 }));
    t.push_back(tensor(b.alog, RAD_F32, { H }));
    t.push_back(tensor(b.dtb, RAD_F32, { H }));
    t.push_back(tensor(b.state, RAD_F32, { d.slots, H, V, K }));
    t.push_back(tensor(b.idx, RAD_I32, { d.N, c.width }));
    t.push_back(tensor(b.cu, RAD_I32, { d.N + 1 }));
    if (!c.chunk) t.push_back(tensor(b.acc, RAD_I32, { d.N }));
    t.push_back(tensor(b.init, RAD_I32, { d.N }));
    t.push_back(tensor(b.o, RAD_BF16, { T, H, V }));
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
    if (c.chunk) P.i("chunk", c.chunk_param);
    P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
    if (c.lower_bound < 0.0) P.f("lower_bound", c.lower_bound);
    if (!c.chunk) P.s("mode", "verify");
    if (c.anchor) P.s("state_form", "anchor");
    P.s("dtype", "bf16");
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = P.p.data(); a.n_p = (int)P.p.size();
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, stream);
}

/* gdp_chunk's scratch at this case's M, from the row's own hook (0: the row asks for none). */
int64_t chunk_scratch_bytes(const Case& c, const Data& d, const RadKernelInfo* k) {
    if (!k->scratch) return 0;
    Params P;
    P.i("M", d.T); P.i("heads", c.H); P.i("head_k", K); P.i("head_v", c.V); P.i("householder", c.n);
    P.i("chunk", c.chunk_param); P.s("dtype", "bf16");
    RadArgs a{};
    a.p = P.p.data(); a.n_p = (int)P.p.size();
    return k->scratch(&a);
}

/* A device scratch buffer, poisoned so a read of anything the preamble did not write shows. */
struct Scratch {
    void* p = nullptr;
    int64_t bytes = 0;
    explicit Scratch(int64_t b) : bytes(b) {
        if (b > 0) {
            hipcheck(hipMalloc(&p, (size_t)b), "scratch");
            hipcheck(hipMemset(p, 0xff, (size_t)b), "scratch poison");
        }
    }
    ~Scratch() { if (p) (void)hipFree(p); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
};

/* gdp_update in prefill mode: the same operands, mode "prefill". */
int launch_gdp_prefill(const Case& c, const Data& d, const Bufs& b, Fn fn) {
    const int H = c.H, V = c.V, n = c.n, T = d.T;
    const uint16_t* base = (const uint16_t*)b.qkv;
    const uint16_t* abb = (const uint16_t*)b.ab;
    RadTensor t[13] = {
        tensor(base, RAD_BF16, { T, H, K }, { d.cw, K, 1 }),
        tensor(base + H * K, RAD_BF16, { T, H, n, K }, { d.cw, n * K, K, 1 }),
        tensor(base + H * K + H * n * K, RAD_BF16, { T, H, n, V }, { d.cw, n * V, V, 1 }),
        tensor(abb, RAD_BF16, { T, H }, { d.abw, 1 }),
        tensor(abb + H, RAD_BF16, { T, H, n }, { d.abw, n, 1 }),
        tensor(b.alog, RAD_F32, { H }), tensor(b.dtb, RAD_F32, { H }),
        tensor(b.state, RAD_F32, { d.slots, H, V, K }),
        tensor(b.idx, RAD_I32, { d.N, c.width }), tensor(b.cu, RAD_I32, { d.N + 1 }),
        RadTensor{}, tensor(b.init, RAD_I32, { d.N }), tensor(b.o, RAD_BF16, { T, H, V }) };
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
    P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
    if (c.lower_bound < 0.0) P.f("lower_bound", c.lower_bound);
    P.s("mode", "prefill"); P.s("dtype", "bf16");
    RadArgs a{};
    a.t = t; a.n_t = 13; a.p = P.p.data(); a.n_p = (int)P.p.size();
    return fn(&a, nullptr);
}

int g_fail = 0;

struct DevData {
    Device<uint16_t> qkv, ab, o;
    Device<float> alog, dtb, state;
    Device<int32_t> idx, cu, acc, init;
    explicit DevData(const Data& d)
        : qkv(d.qkv), ab(d.ab), o(d.o), alog(d.alog), dtb(d.dtb), state(d.state), idx(d.idx),
          cu(d.cu), acc(d.acc), init(d.init) {}
    Bufs bufs() const {
        return { qkv.p, ab.p, alog.p, dtb.p, idx.p, cu.p, acc.p, init.p, state.p, o.p };
    }
};

/* Bounds: libref is f32 throughout and so are these kernels' state products, so the gap is
 * summation order plus bf16 output rounding. The kbench tolerance of the gdn rows is 2e-2; these
 * hold the device ten to a hundred times tighter. */
constexpr double kOutTol = 2e-3, kStateTol = 2e-4;

void check_case(const Case& c, const KernelPlugin& r4d, const KernelPlugin& ref, bool prefill_mode) {
    const Data d = make(c);
    const char* ref_name = c.chunk ? "ref_gdp_chunk" : "ref_gdp_update";
    const char* dev_name = c.chunk ? "gdp_chunk_k128_c64_bf16" : "gdp_update_k128_bf16";
    const RadKernelInfo* rk = ref.row(ref_name);
    const RadKernelInfo* dk = r4d.row(dev_name);
    if (!rk || !dk) { std::printf("  missing row %s or %s\n", ref_name, dev_name); ++g_fail; return; }
    std::vector<uint16_t> ro = d.o;
    std::vector<float> rs = d.state;
    Bufs hb{ d.qkv.data(), d.ab.data(), d.alog.data(), d.dtb.data(), d.idx.data(), d.cu.data(),
             d.acc.data(), d.init.data(), rs.data(), ro.data() };
    const int rrc = prefill_mode ? launch_gdp_prefill(c, d, hb, rk->launch) : launch_gdp(c, d, hb, rk->launch);
    /* gdp_chunk twice: the fused kernel (no scratch) and the split prep + scan (the row's
     * scratch); gdp_update once. */
    const int forms = c.chunk ? 2 : 1;
    for (int f = 0; f < forms; ++f) {
        DevData dd(d);
        Scratch scr(c.chunk && f == 1 ? chunk_scratch_bytes(c, d, dk) : 0);
        if (c.chunk && f == 1 && !scr.p) {
            /* A row without a split form (libcdna's walks the rows in one kernel) has nothing
             * more to check here. */
            std::printf("  %-70s the row asks for no scratch: one form only\n", c.name);
            continue;
        }
        const int drc = prefill_mode ? launch_gdp_prefill(c, d, dd.bufs(), dk->launch)
                                     : launch_gdp(c, d, dd.bufs(), dk->launch, nullptr, scr.p, scr.bytes);
        hipcheck(hipDeviceSynchronize(), "sync");
        const std::string name = std::string(c.name) + (!c.chunk ? "" : f ? " [split]" : " [fused]");
        if (rrc != RAD_OK || drc != RAD_OK) {
            std::printf("  %-70s ref rc %d, card rc %d  FAIL\n", name.c_str(), rrc, drc);
            ++g_fail;
            continue;
        }
        double onorm = 0, sma = 0;
        const double eo = rel_l2_bf(ro, dd.o.get(), &onorm);
        const double es = rel_l2_f(rs, dd.state.get(), &sma);
        /* Untouched slots and a dead sequence's rows must match exactly; rel_l2 covers both, and a
         * zero reference must still be a real answer. */
        const bool ok = eo < kOutTol && es < kStateTol && onorm > 0 && std::isfinite(sma);
        std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e (max abs %.1e)  %s\n", name.c_str(), eo, es,
                    sma, ok ? "PASS" : "FAIL");
        if (!ok) ++g_fail;
    }
}

/* The chunk must agree with the sequential recurrence on the same inputs (gdp_update prefill). */
void check_chunk_vs_update(const Case& c, const KernelPlugin& r4d) {
    const Data d = make(c);
    const RadKernelInfo* ck = r4d.row("gdp_chunk_k128_c64_bf16");
    const RadKernelInfo* uk = r4d.row("gdp_update_k128_bf16");
    DevData a(d), b(d);
    Case cc = c; cc.chunk = true;
    Scratch scr(chunk_scratch_bytes(cc, d, ck));
    const int r1 = launch_gdp(cc, d, a.bufs(), ck->launch, nullptr, scr.p, scr.bytes);
    const int r2 = launch_gdp_prefill(c, d, b.bufs(), uk->launch);
    hipcheck(hipDeviceSynchronize(), "sync");
    double sma = 0;
    const double eo = rel_l2_bf(b.o.get(), a.o.get(), nullptr);
    const double es = rel_l2_f(b.state.get(), a.state.get(), &sma);
    const bool ok = r1 == RAD_OK && r2 == RAD_OK && eo < kOutTol && es < kStateTol;
    std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e  %s\n",
                (std::string(c.name) + ": chunk [split] vs update prefill").c_str(), eo, es, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

/* The anchor form across two steps: step one verifies a window of four candidates a sequence and
 * accepts c1.accepted; step two verifies two tokens a sequence and replays step one's records. libref
 * runs both steps from the same initial state; the device runs step two from its own step-one state.
 * Step two's outputs and the whole state must agree. */
void check_anchor_two_steps(const Case& c1, const KernelPlugin& r4d, const KernelPlugin& ref) {
    const RadKernelInfo* rk = ref.row("ref_gdp_update");
    const RadKernelInfo* dk = r4d.row("gdp_update_k128_bf16");
    if (!rk || !dk) { std::printf("  missing rows\n"); ++g_fail; return; }
    const Data d1 = make(c1);
    std::vector<uint16_t> ro1 = d1.o;
    std::vector<float> rs1 = d1.state;
    Bufs hb1{ d1.qkv.data(), d1.ab.data(), d1.alog.data(), d1.dtb.data(), d1.idx.data(), d1.cu.data(),
              d1.acc.data(), d1.init.data(), rs1.data(), ro1.data() };
    const int rc1 = launch_gdp(c1, d1, hb1, rk->launch);
    DevData dd1(d1);
    const int dc1 = launch_gdp(c1, d1, dd1.bufs(), dk->launch);
    hipcheck(hipDeviceSynchronize(), "sync");
    /* Step two: two tokens a sequence, each sequence's accepted count from step one's window. */
    Case c2 = c1;
    c2.len.assign(c1.len.size(), 2);
    c2.accepted.assign(c1.len.size(), 1);
    for (size_t s = 0; s < c2.accepted.size(); ++s) c2.accepted[s] = 1 + (int)(s % 4);
    Data d2 = make(c2);
    d2.idx = d1.idx;
    d2.alog = d1.alog;
    d2.dtb = d1.dtb;
    d2.acc = c2.accepted;
    std::vector<uint16_t> ro2 = d2.o;
    std::vector<float> rs2 = rs1;
    Bufs hb2{ d2.qkv.data(), d2.ab.data(), d2.alog.data(), d2.dtb.data(), d2.idx.data(), d2.cu.data(),
              d2.acc.data(), d2.init.data(), rs2.data(), ro2.data() };
    const int rc2 = launch_gdp(c2, d2, hb2, rk->launch);
    Data d2d = d2;
    d2d.state = dd1.state.get();
    DevData dd2(d2d);
    const int dc2 = launch_gdp(c2, d2d, dd2.bufs(), dk->launch);
    hipcheck(hipDeviceSynchronize(), "sync");
    double onorm = 0, sma = 0;
    const double eo = rel_l2_bf(ro2, dd2.o.get(), &onorm);
    const double es = rel_l2_f(rs2, dd2.state.get(), &sma);
    const bool ok = rc1 == RAD_OK && dc1 == RAD_OK && rc2 == RAD_OK && dc2 == RAD_OK &&
                    eo < kOutTol && es < kStateTol && onorm > 0 && std::isfinite(sma);
    std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e  %s\n",
                (std::string(c1.name) + ": step two").c_str(), eo, es, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

/* Fused gdp_update (conv + ab + gated RMSNorm + FWHT128 + per-128 int8 quant) against unfused
 * gdp_update (conv + ab) + gdp_gate_norm_had_quant_i8g on the card, plus fused libref and a
 * back-to-back repeat launch checking pair_ctr reset. */
void check_fused_gate_norm_quant(const KernelPlugin& r4d, const KernelPlugin& ref) {
    const RadKernelInfo* dk = r4d.row("gdp_update_k128_bf16");
    const RadKernelInfo* gk = r4d.row("gdp_gate_norm_had_quant_i8g");
    const RadKernelInfo* rk = ref.row("ref_gdp_update");
    if (!dk || !gk || !rk) {
        std::printf("  fused gate+norm+had+quant: missing row  FAIL\n");
        ++g_fail;
        return;
    }
    struct FCase {
        const char* name;
        std::vector<int> len, acc, init;
        int H, width, dead, o_pad;
        bool anchor;
    };
    const FCase fcases[] = {
        { "fused gate+quant: anchor H=24 ragged+cold+dead",
          { 4, 3, 2, 4, 1 }, { 4, 1, 2, 3, 1 }, { 1, 0, 1, 1, 1 }, 24, 6, 3, 0, true },
        { "fused gate+quant: per_candidate H=12 decode+cold+dead",
          { 1, 1, 1, 1 }, { 1, 1, 1, 1 }, { 1, 0, 1, 1 }, 12, 1, 2, 0, false },
        { "fused gate+quant: anchor H=12 unaligned o/o_q pitch",
          { 3, 2 }, { 2, 1 }, { 1, 1 }, 12, 6, -1, 2, true },
    };
    const int V = 64, n = 3, K_in = 256, cslen = 8;
    const double norm_eps = 1e-5;
    for (const FCase& fc : fcases) {
        Case c{ fc.name, false, fc.len };
        c.H = fc.H; c.V = V; c.n = n; c.width = fc.width;
        c.accepted = fc.acc; c.init = fc.init; c.dead = fc.dead; c.anchor = fc.anchor;
        const Data d = make(c);
        const int H = fc.H, T = d.T, N = d.N;
        const int qd = H * K, kd = H * n * K, vd = H * n * V, conv_dim = qd + kd + vd;
        const int zd = H * V, ng = H / 2;
        const int in_w = conv_dim + zd;
        const int o_ld = zd + fc.o_pad, q_ld = zd + fc.o_pad, s_ld = ng + (fc.o_pad ? 1 : 0);
        const int cslots = N + 2;

        std::vector<uint16_t> in_raw((size_t)T * in_w);
        for (auto& x : in_raw) x = bf(nrm());
        std::vector<uint16_t> in_x((size_t)T * K_in), ab_w((size_t)(H + H * n) * K_in);
        for (auto& x : in_x) x = bf(0.25f * nrm());
        for (auto& x : ab_w) x = bf(0.25f * nrm());
        std::vector<uint16_t> cw((size_t)conv_dim * 4), cstate((size_t)cslots * conv_dim * cslen);
        for (auto& x : cw) x = bf(0.5f * nrm());
        for (auto& x : cstate) x = bf(0.5f * nrm());
        std::vector<int32_t> cidx(N);
        for (int s = 0; s < N; ++s) cidx[s] = s == fc.dead ? -1 : (cslots - 1 - s);
        std::vector<float> gain(zd);
        for (auto& x : gain) x = uni(0.5f, 1.5f);

        auto run_update = [&](Fn fn, const void* raw_p, const void* inx_p, const void* abw_p,
                              const void* al_p, const void* dt_p, void* st_p, const void* idx_p,
                              const void* cu_p, const void* acc_p, const void* init_p, void* o_p,
                              const void* cw_p, void* cs_p, const void* cidx_p,
                              bool with_gate, void* oq_p, void* os_p, const void* gw_p) {
            const uint16_t* bp = (const uint16_t*)raw_p;
            std::vector<RadTensor> t;
            t.push_back(tensor(bp, RAD_BF16, { T, H, K }, { in_w, K, 1 }));
            t.push_back(tensor(bp + qd, RAD_BF16, { T, H, n, K }, { in_w, n * K, K, 1 }));
            t.push_back(tensor(bp + qd + kd, RAD_BF16, { T, H, n, V }, { in_w, n * V, V, 1 }));
            t.push_back(RadTensor{});
            t.push_back(RadTensor{});
            t.push_back(tensor(al_p, RAD_F32, { H }));
            t.push_back(tensor(dt_p, RAD_F32, { H }));
            t.push_back(tensor(st_p, RAD_F32, { d.slots, H, V, K }));
            t.push_back(tensor(idx_p, RAD_I32, { N, fc.width }));
            t.push_back(tensor(cu_p, RAD_I32, { N + 1 }));
            t.push_back(tensor(acc_p, RAD_I32, { N }));
            t.push_back(tensor(init_p, RAD_I32, { N }));
            t.push_back(tensor(o_p, RAD_BF16, { T, zd }, { o_ld, 1 }));
            t.push_back(tensor(cw_p, RAD_BF16, { conv_dim, 4 }));
            t.push_back(tensor(cs_p, RAD_BF16, { cslots, conv_dim, cslen }));
            t.push_back(tensor(cidx_p, RAD_I32, { N }));
            t.push_back(tensor(inx_p, RAD_BF16, { T, K_in }));
            t.push_back(tensor(abw_p, RAD_BF16, { H + H * n, K_in }));
            if (with_gate) {
                t.push_back(tensor(bp + conv_dim, RAD_BF16, { T, zd }, { in_w, 1 }));
                t.push_back(tensor(gw_p, RAD_F32, { zd }));
                t.push_back(tensor(oq_p, RAD_I8, { T, zd }, { q_ld, 1 }));
                t.push_back(tensor(os_p, RAD_F32, { T, ng }, { s_ld, 1 }));
            }
            Params P;
            P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
            P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
            P.s("mode", "verify"); P.s("dtype", "bf16");
            P.s("state_form", fc.anchor ? "anchor" : "per_candidate");
            if (with_gate) P.f("norm_eps", norm_eps);
            RadArgs a{};
            a.t = t.data(); a.n_t = (int)t.size(); a.p = P.p.data(); a.n_p = (int)P.p.size();
            /* A row that asks for scratch gets it, as the engine would give it (libr3d's does). */
            const int64_t sb = fn == dk->launch && dk->scratch ? dk->scratch(&a) : 0;
            const Scratch scr(sb);
            a.scratch = scr.p; a.scratch_bytes = sb;
            const int rc = fn(&a, nullptr);
            if (sb > 0) hipcheck(hipDeviceSynchronize(), "scratch sync");
            return rc;
        };

        /* 1. Unfused device baseline: gdp_update(conv+ab) -> gdp_gate_norm_had_quant_i8g. */
        Device<uint16_t> din(in_raw), dinx(in_x), dabw(ab_w), dcw(cw);
        Device<float> dal(d.alog), ddt(d.dtb), dgw(gain);
        Device<int32_t> didx(d.idx), dcu(d.cu), dacc(d.acc), dinit(d.init), dcidx(cidx);

        Device<float> u_st(d.state);
        Device<uint16_t> u_cs(cstate), u_oraw(std::vector<uint16_t>((size_t)T * o_ld, bf(7.f)));
        Device<uint16_t> u_y(std::vector<uint16_t>((size_t)T * o_ld, bf(7.f)));
        Device<float> u_s(std::vector<float>((size_t)T * s_ld, -7.f));
        const int u_rc1 = run_update(dk->launch, din.p, dinx.p, dabw.p, dal.p, ddt.p, u_st.p,
                                     didx.p, dcu.p, dacc.p, dinit.p, u_oraw.p, dcw.p, u_cs.p,
                                     dcidx.p, false, nullptr, nullptr, nullptr);
        std::vector<int8_t> uq((size_t)T * q_ld, 0x5a);
        int u_rc2 = RAD_OK;
        {
            /* gdp_gate_norm_had_quant_i8g requires 4-byte aligned q stride; use dense scratch for
             * the unfused reference when o_pad is unaligned. */
            const int gq_ld = (q_ld & 3) ? zd : q_ld;
            Device<int8_t> gq_buf(std::vector<int8_t>((size_t)T * gq_ld, 0x5a));
            RadTensor gt[6] = {
                tensor(din.p + conv_dim, RAD_BF16, { T, zd }, { in_w, 1 }),
                tensor(u_oraw.p, RAD_BF16, { T, zd }, { o_ld, 1 }),
                tensor(dgw.p, RAD_F32, { zd }),
                tensor(gq_buf.p, RAD_I8, { T, zd }, { gq_ld, 1 }),
                tensor(u_s.p, RAD_F32, { T, ng }, { s_ld, 1 }),
                tensor(u_y.p, RAD_BF16, { T, zd }, { o_ld, 1 }),
            };
            Params P;
            P.i("M", T); P.i("n", zd); P.i("head_dim", V); P.f("eps", norm_eps);
            P.i("group", 128); P.s("dtype", "bf16");
            RadArgs a{};
            a.t = gt; a.n_t = 6; a.p = P.p.data(); a.n_p = (int)P.p.size();
            u_rc2 = gk->launch(&a, nullptr);
            hipcheck(hipDeviceSynchronize(), "unfused gate sync");
            const std::vector<int8_t> tmp_q = gq_buf.get();
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < zd; ++j) uq[(size_t)t * q_ld + j] = tmp_q[(size_t)t * gq_ld + j];
        }

        /* 2. Fused device path, plus back-to-back repeat on the same output buffers. */
        Device<float> f_st(d.state);
        Device<uint16_t> f_cs(cstate), f_y(std::vector<uint16_t>((size_t)T * o_ld, bf(7.f)));
        Device<int8_t> f_q(std::vector<int8_t>((size_t)T * q_ld, 0x5a));
        Device<float> f_s(std::vector<float>((size_t)T * s_ld, -7.f));
        const int f_rc1 = run_update(dk->launch, din.p, dinx.p, dabw.p, dal.p, ddt.p, f_st.p,
                                     didx.p, dcu.p, dacc.p, dinit.p, f_y.p, dcw.p, f_cs.p, dcidx.p,
                                     true, f_q.p, f_s.p, dgw.p);
        hipcheck(hipDeviceSynchronize(), "fused sync 1");
        const std::vector<uint16_t> fy1 = f_y.get(), fcs1 = f_cs.get();
        const std::vector<int8_t> fq1 = f_q.get();
        const std::vector<float> fs1 = f_s.get(), fst1 = f_st.get();

        Device<float> f_st2(d.state);
        Device<uint16_t> f_cs2(cstate);
        const int f_rc2 = run_update(dk->launch, din.p, dinx.p, dabw.p, dal.p, ddt.p, f_st2.p,
                                     didx.p, dcu.p, dacc.p, dinit.p, f_y.p, dcw.p, f_cs2.p, dcidx.p,
                                     true, f_q.p, f_s.p, dgw.p);
        hipcheck(hipDeviceSynchronize(), "fused sync 2");
        const bool repeat_exact = (fy1 == f_y.get()) && (fq1 == f_q.get()) && (fs1 == f_s.get()) &&
                                  (fst1 == f_st2.get()) && (fcs1 == f_cs2.get());

        /* 3. Fused libref on host. */
        std::vector<float> r_st = d.state, r_s((size_t)T * s_ld, -7.f);
        std::vector<uint16_t> r_cs = cstate, r_y((size_t)T * o_ld, bf(7.f));
        std::vector<int8_t> r_q((size_t)T * q_ld, 0x5a);
        const int r_rc = run_update(rk->launch, in_raw.data(), in_x.data(), ab_w.data(),
                                    d.alog.data(), d.dtb.data(), r_st.data(), d.idx.data(),
                                    d.cu.data(), d.acc.data(), d.init.data(), r_y.data(), cw.data(),
                                    r_cs.data(), cidx.data(), true, r_q.data(), r_s.data(),
                                    gain.data());

        const std::vector<uint16_t> uy = u_y.get(), ucs = u_cs.get();
        const std::vector<float> us = u_s.get(), ust = u_st.get();

        double es_dev = rel_l2_f(ust, fst1, nullptr);
        double ecs_dev = rel_l2_bf(ucs, fcs1, nullptr);
        int max_bf_ulp = 0, max_q_diff = 0, max_ref_q_diff = 0;
        double max_s_rel = 0.0, max_ref_s_rel = 0.0;
        bool dead_ok = true, guards_ok = true;
        for (int t = 0; t < T; ++t) {
            const bool is_dead = fc.dead >= 0 && t >= d.cu[fc.dead] && t < d.cu[fc.dead + 1];
            for (int j = 0; j < zd; ++j) {
                const size_t oi = (size_t)t * o_ld + j, qi = (size_t)t * q_ld + j;
                const uint16_t a = uy[oi], b = fy1[oi];
                const int ulp = ((a == b) || (((a & 0x7fffu) == 0) && ((b & 0x7fffu) == 0)))
                                    ? 0
                                    : std::abs((int)a - (int)b);
                if (ulp > max_bf_ulp) max_bf_ulp = ulp;
                const int qd_d = std::abs((int)uq[qi] - (int)fq1[qi]);
                if (qd_d > max_q_diff) max_q_diff = qd_d;
                const int qd_r = std::abs((int)r_q[qi] - (int)fq1[qi]);
                if (qd_r > max_ref_q_diff) max_ref_q_diff = qd_r;
                if (is_dead && (fy1[oi] != 0 || fq1[qi] != 0)) dead_ok = false;
            }
            for (int j = zd; j < o_ld; ++j) {
                if (fy1[(size_t)t * o_ld + j] != bf(7.f)) guards_ok = false;
                if (fq1[(size_t)t * q_ld + j] != (int8_t)0x5a) guards_ok = false;
            }
            for (int g = 0; g < ng; ++g) {
                const size_t si = (size_t)t * s_ld + g;
                const double rel_d = std::fabs((double)fs1[si] - us[si]) /
                                     std::max(1e-6, std::fabs((double)us[si]));
                const double rel_r = std::fabs((double)fs1[si] - r_s[si]) /
                                     std::max(1e-6, std::fabs((double)r_s[si]));
                if (rel_d > max_s_rel) max_s_rel = rel_d;
                if (rel_r > max_ref_s_rel) max_ref_s_rel = rel_r;
                if (is_dead && fs1[si] != 1.0f) dead_ok = false;
            }
            for (int g = ng; g < s_ld; ++g)
                if (fs1[(size_t)t * s_ld + g] != -7.f) guards_ok = false;
        }
        const double ey_ref = rel_l2_bf(r_y, fy1, nullptr);
        const double es_ref = rel_l2_f(r_st, fst1, nullptr);
        const double ecs_ref = rel_l2_bf(r_cs, fcs1, nullptr);   /* raw inputs: bits move */
        const bool ok = ecs_ref == 0.0 && u_rc1 == RAD_OK && u_rc2 == RAD_OK && f_rc1 == RAD_OK && f_rc2 == RAD_OK &&
                        r_rc == RAD_OK && es_dev == 0.0 && ecs_dev == 0.0 && max_bf_ulp <= 1 &&
                        max_q_diff <= 1 && max_s_rel < 1e-3 && repeat_exact && dead_ok &&
                        guards_ok && ey_ref < kOutTol && es_ref < kStateTol &&
                        max_ref_s_rel < 5e-3 && max_ref_q_diff <= 2;
        std::printf("  %-58s ulp %d q %d s %.1e rep %d ref(y %.1e q %d)  %s\n",
                    fc.name, max_bf_ulp, max_q_diff, max_s_rel, (int)repeat_exact, ey_ref,
                    max_ref_q_diff, ok ? "PASS" : "FAIL");
        if (!ok) ++g_fail;
    }
}

/* ================================================================== the rest of the mixer */

/* ple_conv over the block's [q|k|v] slice of the gdp_in row, prefill (has_init) and a decode step
 * (num_accepted), against libref; then act_mul, the per-head rmsnorm and mul_weight. */
void check_mixer_ops(const KernelPlugin& r4d, const KernelPlugin& ref, int H) {
    const int n = 3, V = 64;
    const int conv = H * K + H * n * K + H * n * V, zd = H * V, inw = conv + zd;
    struct Shape { const char* name; std::vector<int> len; bool decode; };
    const Shape shapes[] = { { "prefill 2 sequences (300, 212 rows)", { 300, 212 }, false },
                             { "decode 4 sequences, one row each", { 1, 1, 1, 1 }, true } };
    for (const Shape& sh : shapes) {
        const int N = (int)sh.len.size();
        std::vector<int32_t> cu(N + 1, 0);
        for (int s = 0; s < N; ++s) cu[s + 1] = cu[s] + sh.len[s];
        const int T = cu[N];
        std::vector<uint16_t> in((size_t)T * inw), w((size_t)conv * 4), core((size_t)T * zd);
        for (auto& x : in) x = bf(nrm());
        for (auto& x : w) x = bf(0.5f * nrm());
        for (auto& x : core) x = bf(nrm());
        const int slots = N + 3, SL = 3;
        std::vector<uint16_t> cst((size_t)slots * conv * SL);
        for (auto& x : cst) x = bf(nrm());
        std::vector<int32_t> cidx(N), hinit(N), nacc(N, 1);
        for (int s = 0; s < N; ++s) { cidx[s] = slots - 1 - s; hinit[s] = s % 2; }
        std::vector<float> gain(zd);
        for (auto& x : gain) x = uni(0.5f, 1.5f);

        auto run_conv = [&](Fn fn, void* x, void* wv, void* st, void* c, void* ci, void* hi,
                            void* na, void* y) {
            RadTensor t[9] = {
                tensor(x, RAD_BF16, { T, conv }, { inw, 1 }), tensor(wv, RAD_BF16, { conv, 4 }),
                tensor(st, RAD_BF16, { slots, conv, SL }), tensor(c, RAD_I32, { N + 1 }), RadTensor{},
                tensor(ci, RAD_I32, { N }), sh.decode ? RadTensor{} : tensor(hi, RAD_I32, { N }),
                sh.decode ? tensor(na, RAD_I32, { N }) : RadTensor{}, tensor(y, RAD_BF16, { T, conv }) };
            Params P;
            P.i("M", T); P.i("n", conv); P.i("width", 4); P.i("dilation", 1); P.s("dtype", "bf16");
            RadArgs a{};
            a.t = t; a.n_t = 9; a.p = P.p.data(); a.n_p = (int)P.p.size();
            return fn(&a, nullptr);
        };
        /* conv */
        {
            std::vector<uint16_t> ry((size_t)T * conv, 0), rst = cst;
            const RadKernelInfo* rk = ref.row("ref_ple_conv");
            const RadKernelInfo* gk = r4d.row("ple_conv_bf16");
            const int rrc = run_conv(rk->launch, in.data(), w.data(), rst.data(), cu.data(),
                                     cidx.data(), hinit.data(), nacc.data(), ry.data());
            Device<uint16_t> din(in), dw(w), dst(cst), dy(std::vector<uint16_t>((size_t)T * conv, 0));
            Device<int32_t> dcu(cu), dci(cidx), dhi(hinit), dna(nacc);
            const int grc = run_conv(gk->launch, din.p, dw.p, dst.p, dcu.p, dci.p, dhi.p, dna.p, dy.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            double nn = 0;
            const double ey = rel_l2_bf(ry, dy.get(), &nn), es = rel_l2_bf(rst, dst.get(), nullptr);
            const bool ok = rrc == RAD_OK && grc == RAD_OK && ey < 4e-3 && es == 0.0 && nn > 0;
            std::printf("  ple_conv_bf16 (libgeneric), n %d, %-36s y %.2e  window %.1e  %s\n", conv,
                        sh.name, ey, es, ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
        /* act_mul(silu(z), o) with z the gate slice of the gdp_in row */
        std::vector<uint16_t> ry((size_t)T * zd, 0);
        {
            auto run = [&](Fn fn, void* z, void* o, void* y) {
                RadTensor t[3] = { tensor(z, RAD_BF16, { T, zd }, { inw, 1 }),
                                   tensor(o, RAD_BF16, { T, zd }), tensor(y, RAD_BF16, { T, zd }) };
                Params P;
                P.i("M", T); P.i("n", zd); P.s("act", "silu"); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            const int rrc = run(ref.row("ref_act_mul")->launch, in.data() + conv, core.data(), ry.data());
            Device<uint16_t> din(in), dc(core), dy(std::vector<uint16_t>((size_t)T * zd, 0));
            const int grc = run(r4d.row("act_mul_bf16")->launch, din.p + conv, dc.p, dy.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const double e = rel_l2_bf(ry, dy.get(), nullptr);
            const bool ok = rrc == RAD_OK && grc == RAD_OK && e < 4e-3;
            std::printf("  act_mul_bf16 (libgeneric), silu gate, n %d, %-36s %.2e  %s\n", zd, sh.name, e,
                        ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
        /* rmsnorm with no gain over rows of head_v (M = T * H), in place, then mul_weight */
        {
            auto run_norm = [&](Fn fn, void* x) {
                RadTensor t[3] = { tensor(x, RAD_BF16, { (int64_t)T * H, V }), RadTensor{},
                                   tensor(x, RAD_BF16, { (int64_t)T * H, V }) };
                Params P;
                P.i("M", (int64_t)T * H); P.i("n", V); P.f("eps", 1e-5); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            auto run_gain = [&](Fn fn, void* x, void* gw) {
                RadTensor t[3] = { tensor(x, RAD_BF16, { T, zd }), tensor(gw, RAD_F32, { zd }),
                                   tensor(x, RAD_BF16, { T, zd }) };
                Params P;
                P.i("M", T); P.i("n", zd); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            std::vector<uint16_t> rx = ry;
            const int r1 = run_norm(ref.row("ref_rmsnorm")->launch, rx.data());
            std::vector<uint16_t> rn = rx;
            const int r2 = run_gain(ref.row("ref_mul_weight")->launch, rx.data(), gain.data());
            Device<uint16_t> dx(ry);
            Device<float> dg(gain);
            const int g1 = run_norm(r4d.row("rmsnorm_bf16")->launch, dx.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const std::vector<uint16_t> dn = dx.get();
            const int g2 = run_gain(r4d.row("mul_weight_bf16")->launch, dx.p, dg.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const double en = rel_l2_bf(rn, dn, nullptr), eg = rel_l2_bf(rx, dx.get(), nullptr);
            const bool ok = r1 == RAD_OK && r2 == RAD_OK && g1 == RAD_OK && g2 == RAD_OK && en < 4e-3 &&
                            eg < 6e-3;
            std::printf("  rmsnorm_bf16 gainless (n %d) + mul_weight_bf16 f32 gain, %-26s %.2e / %.2e  %s\n",
                        V, sh.name, en, eg, ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
    }
}

/* ================================================================== timing */

float time_ms(const std::function<void()>& f, int iters) {
    hipEvent_t a, b;
    hipcheck(hipEventCreate(&a)); hipcheck(hipEventCreate(&b));
    f();
    hipcheck(hipDeviceSynchronize(), "warm");
    hipcheck(hipEventRecord(a, nullptr));
    for (int i = 0; i < iters; ++i) f();
    hipcheck(hipEventRecord(b, nullptr));
    hipcheck(hipEventSynchronize(b));
    float ms = 0;
    hipcheck(hipEventElapsedTime(&ms, a, b));
    (void)hipEventDestroy(a); (void)hipEventDestroy(b);
    return ms / iters;
}

void perf(const KernelPlugin& r4d) {
    std::printf("\ntiming (us a launch, mean of 20 after one warm-up):\n");
    const RadKernelInfo* ck = r4d.row("gdp_chunk_k128_c64_bf16");
    const RadKernelInfo* uk = r4d.row("gdp_update_k128_bf16");
    for (int H : { 24, 12, 40 }) {
        for (int M : { 512, 2048 }) {
            Case c{ "perf", true, { M } };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            Scratch scr(chunk_scratch_bytes(c, d, ck));
            const float uf = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), ck->launch); }, 20);
            const float us = 1e3f * time_ms([&] {
                (void)launch_gdp(c, d, dd.bufs(), ck->launch, nullptr, scr.p, scr.bytes); }, 20);
            std::printf("  gdp_chunk   heads %2d  prefill M=%4d (one sequence)  fused %9.1f us  split %9.1f us"
                        "  (%.2f us a token, scratch %.1f MB)\n", H, M, uf, us, us / M, scr.bytes / 1e6);
        }
        for (int N : { 1, 8, 32 }) {
            Case c{ "perf", false, std::vector<int>(N, 1) };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            const float us = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), uk->launch); }, 20);
            std::printf("  gdp_update  heads %2d  decode M=1 x %2d sequences (verify)   %9.1f us\n", H, N, us);
        }
    }
    /* libr4d's gated delta net chunk scan over the same expanded-step count (3 x M steps), for
     * scale: its value head is 128 wide where GDP's is 64, and it takes A from gdn_kkt_solve. */
    const RadKernelInfo* gk = r4d.row("gdn_chunk_scan_k128_v128_c64_bf16");
    if (gk) {
        for (int M : { 512, 2048 }) {
            const int T = 3 * M, H = 24;
            std::vector<uint16_t> q((size_t)T * H * K), A((size_t)T * H * 64, bf(0.01f)), vv((size_t)T * H * 128);
            for (auto& x : q) x = bf(0.1f * nrm());
            for (auto& x : vv) x = bf(nrm());
            std::vector<float> g((size_t)T * H, -0.01f), be((size_t)T * H, 0.5f), st((size_t)H * 128 * K, 0.f);
            std::vector<int32_t> cu = { 0, T }, sidx = { 0 };
            Device<uint16_t> dq(q), dA(A), dv(vv), dout(std::vector<uint16_t>((size_t)T * H * 128));
            Device<float> dg(g), db(be), dst(st);
            Device<int32_t> dcu(cu), dsi(sidx);
            RadTensor t[11] = {
                tensor(dq.p, RAD_BF16, { T, H, K }), tensor(dq.p, RAD_BF16, { T, H, K }),
                tensor(dv.p, RAD_BF16, { T, H, 128 }), tensor(dA.p, RAD_BF16, { T, H, 64 }),
                tensor(dg.p, RAD_F32, { T, H }), tensor(db.p, RAD_F32, { T, H }),
                tensor(dst.p, RAD_F32, { 1, H, 128, K }), tensor(dcu.p, RAD_I32, { 2 }),
                tensor(dout.p, RAD_BF16, { T, H, 128 }), tensor(dst.p, RAD_F32, { 1, H, 128, K }),
                tensor(dsi.p, RAD_I32, { 1, 1 }) };
            Params P;
            P.i("M", T); P.i("head_k", K); P.i("head_v", 128); P.i("chunk", 64); P.f("scale", 0.088);
            RadArgs a{};
            a.t = t; a.n_t = 11; a.p = P.p.data(); a.n_p = (int)P.p.size();
            const float us = 1e3f * time_ms([&] { (void)gk->launch(&a, nullptr); }, 20);
            std::printf("  gdn_chunk_scan (reference) heads 24, V 128, %5d steps (= 3 x %4d)  %9.1f us\n",
                        T, M, us);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s libr4d.so libref.so [--perf]\n", argv[0]);
        return 2;
    }
    const bool want_perf = argc > 3 && !std::strcmp(argv[3], "--perf");
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r4d, ref;
    if (!rad_devtest::open_r4d_and_ref(r4d, ref, argv[1], argv[2])) return 1;

    std::printf("gdp_chunk / gdp_update against libref (o: bf16 output, state: f32 slots):\n");
    std::vector<Case> cases;
    /* prefill (gdp_chunk) */
    cases.push_back({ "chunk: one sequence of 512 tokens, 24 heads", true, { 512 } });
    cases.push_back({ "chunk: one sequence of 2048 tokens, 24 heads", true, { 2048 } });
    {
        Case c{ "chunk: ragged 1, 21, 22, 300, 7 tokens; cold, dead and warm", true, { 1, 21, 22, 300, 7 } };
        c.init = { 1, 0, 1, 1, 0 };
        c.dead = 3;
        cases.push_back(c);
    }
    { Case c{ "chunk: 12 heads (TP2), 3 sequences of 100, 64 and 333", true, { 100, 64, 333 } }; c.H = 12; cases.push_back(c); }
    { Case c{ "chunk: 40 heads (Flash), 200 tokens", true, { 200 } }; c.H = 40; cases.push_back(c); }
    { Case c{ "chunk: 40 heads (Flash, lower_bound -20), 200 tokens", true, { 200 } }; c.H = 40; c.lower_bound = -20.0; cases.push_back(c); }
    { Case c{ "chunk: householder 2, head_v 32, 4 heads, 257 tokens", true, { 257 } }; c.H = 4; c.V = 32; c.n = 2; cases.push_back(c); }
    { Case c{ "chunk: householder 4, head_v 128, 3 heads, 130 tokens", true, { 130 } }; c.H = 3; c.V = 128; c.n = 4; cases.push_back(c); }
    { Case c{ "chunk: `chunk` 16 requested (blocks of 64 served), 150 tokens", true, { 150 } }; c.chunk_param = 16; cases.push_back(c); }
    { Case c{ "chunk: no edge inputs, 24 heads, 1000 tokens", true, { 1000 } }; c.edges = false; cases.push_back(c); }
    /* decode and verify (gdp_update) */
    cases.push_back({ "update: decode, 1 sequence, 24 heads", false, { 1 } });
    { Case c{ "update: decode, 32 sequences, 24 heads, one cold, one dead", false, std::vector<int>(32, 1) };
      c.init = std::vector<int>(32, 1); c.init[5] = 0; c.dead = 9; cases.push_back(c); }
    { Case c{ "update: verify 4 candidates, num_accepted 1..4, 12 heads", false, { 4, 3, 4, 2 } };
      c.H = 12; c.width = 4; c.accepted = { 1, 2, 4, 3 }; cases.push_back(c); }
    { Case c{ "update: 40 heads (Flash), decode 8 sequences", false, std::vector<int>(8, 1) }; c.H = 40; cases.push_back(c); }
    { Case c{ "update: 40 heads (Flash, lower_bound -20), verify 4 candidates", false, { 4, 3 } };
      c.H = 40; c.width = 4; c.accepted = { 2, 1 }; c.lower_bound = -20.0; cases.push_back(c); }
    /* the anchor form (state_form anchor): one window, then cold, dead and ragged windows */
    { Case c{ "anchor: verify 4 candidates, num_accepted 1..4, 12 heads", false, { 4, 4, 4, 4 } };
      c.H = 12; c.width = 6; c.anchor = true; c.accepted = { 1, 2, 3, 4 }; cases.push_back(c); }
    { Case c{ "anchor: cold, dead and ragged windows of 4, 3, 2, 4, 1 tokens, 24 heads", false, { 4, 3, 2, 4, 1 } };
      c.width = 6; c.anchor = true; c.accepted = { 4, 1, 2, 3, 1 }; c.init = { 1, 0, 1, 1, 1 }; c.dead = 3;
      cases.push_back(c); }
    { Case c{ "update: householder 1, head_v 128, 2 heads", false, { 1, 1 } }; c.H = 2; c.V = 128; c.n = 1; cases.push_back(c); }
    for (const Case& c : cases) check_case(c, r4d, ref, false);
    /* gdp_update's prefill mode: a sequential run of tokens, column 0 read and written once. */
    { Case c{ "update: prefill mode, 2 sequences of 37 and 90 tokens", false, { 37, 90 } };
      check_case(c, r4d, ref, true); }
    { Case c{ "chunk vs update, 24 heads, 700 tokens", false, { 700 } }; check_chunk_vs_update(c, r4d); }
    { Case c{ "chunk vs update, 40 heads (Flash, lower_bound -20), 257 tokens", false, { 257 } };
      c.H = 40; c.lower_bound = -20.0; check_chunk_vs_update(c, r4d); }
    { Case c{ "anchor: two steps, windows of 4 then 2, 12 heads", false, { 4, 4, 4, 4 } };
      c.H = 12; c.width = 6; c.anchor = true; c.accepted = { 1, 2, 3, 4 }; check_anchor_two_steps(c, r4d, ref); }
    check_fused_gate_norm_quant(r4d, ref);

    std::printf("\nthe rest of the mixer (libgeneric rows the selector reaches on gfx1201) against libref:\n");
    check_mixer_ops(r4d, ref, 24);

    if (want_perf) perf(r4d);
    std::printf("\ngdp device test: %d failure(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
