/* ref_test.cpp -- libref, op by op, on shapes small enough to check by hand.
 *
 * libref is the oracle rad-kbench holds every resolved kernel to (spec §17); if it is wrong,
 * wrong kernels are certified and the engine's output is fluent, wrong and unbisectable. So every
 * expected value is computed on paper and written as a literal, never produced by a second call
 * into the same code. Where a literal is impossible (the seeded sampler's draw) the test checks
 * properties: determinism, range, a non-constant generator. Two cross-checks compare different
 * routes instead: the gated-delta-net chunked scan against the recurrent update, and paged
 * attention at q_len 2 against a hand-computed softmax.
 *
 * The plugin is reached through RadKernelInfo::launch with a hand-built RadArgs, as the engine
 * reaches it, so the operand order and parameter names in libref/ref_registry.cpp are tested too.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "../libref/ref_common.h"
#include "../core/sample/host_ref.h"   /* the host chain, for the whitelist's op-for-op form */
#include "rad_sample.h"
#include "rad_philox.h"
#include "rad_runtime.h"   /* RAD_VGEOM_* */
#include "rad_planes.h"
#include "rad_umt5_attention.h"
#include "../libquant/lq_ggml_dequant.h"
#include "mistrallarge5_moe_golden.h"
#include "../libquant/lq_ggml_planes.h"
#include "../libquant/lq_ggml_port.h"
#include "rad_kv_fp8.h"
#include "rad_kv_i4r.h"
#include "rad_yarn.h"
#include "gdp_golden.h"
#include "sdsa_golden.h"   /* tests/gen/mk_sdsa_golden.py */
#include "anima_er_golden.h"   /* ComfyUI-derived beta schedule + er_sde / euler_ancestral goldens */

#include <algorithm>
#include <cmath>
#include <deque>
#include <string>
#include <thread>
#include <vector>
#include <cstddef>
#include <cstdlib>
#include <dlfcn.h>

using namespace ref;

/* ================================================================== reaching the plugin
 * Weak references first: linked directly against the plugin sources, the symbols are present.
 * Built by CMake it links rad_core only, the weak references stay null, and the plugin is
 * dlopen'd from $RADIANCE_HOME as the engine loads it. Both paths exercise the same table. */
extern "C" {
__attribute__((weak)) int                  rad_kernel_count(void);
__attribute__((weak)) const RadKernelInfo* rad_kernel_at(int);
__attribute__((weak)) int                  rad_kernel_schema_count(void);
__attribute__((weak)) const RadOpSchema*   rad_kernel_schema_at(int);
__attribute__((weak)) uint32_t             rad_plugin_abi_version(void);
__attribute__((weak)) const RadPluginInfo* rad_plugin_info(void);
}

namespace {

struct Api {
    void*                handle                       = nullptr;   /* null when linked in */
    int                  (*kernel_count)(void)        = nullptr;
    const RadKernelInfo* (*kernel_at)(int)            = nullptr;
    int                  (*schema_count)(void)        = nullptr;
    const RadOpSchema*   (*schema_at)(int)            = nullptr;
    uint32_t             (*abi_version)(void)         = nullptr;
    const RadPluginInfo* (*info)(void)                = nullptr;
};

Api load_api() {
    Api a;
    if (&rad_kernel_count) {
        a.kernel_count = rad_kernel_count;
        a.kernel_at    = rad_kernel_at;
        a.schema_count = rad_kernel_schema_count;
        a.schema_at    = rad_kernel_schema_at;
        a.abi_version  = rad_plugin_abi_version;
        a.info         = rad_plugin_info;
        return a;
    }
    std::vector<std::string> paths;
    if (const char* home = std::getenv("RADIANCE_HOME"))
        paths.push_back(std::string(home) + "/kernels/libref.so");
    paths.push_back("radiance_home/kernels/libref.so");
    paths.push_back("build/radiance_home/kernels/libref.so");
    paths.push_back("./libref.so");
    for (auto& p : paths) {
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        a.handle       = h;
        a.kernel_count = (int (*)(void))dlsym(h, "rad_kernel_count");
        a.kernel_at    = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        a.schema_count = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
        a.schema_at    = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
        a.abi_version  = (uint32_t (*)(void))dlsym(h, "rad_plugin_abi_version");
        a.info         = (const RadPluginInfo* (*)(void))dlsym(h, "rad_plugin_info");
        if (a.kernel_count) return a;
    }
    fprintf(stderr, "ref_test: libref not found. Set RADIANCE_HOME or link the plugin.\n");
    std::exit(2);
}

const Api& api() { static Api a = load_api(); return a; }

/* A test hook the plugin exports beside the ABI entry points (ref_collective_timeout_ms). */
void* plugin_sym(const char* name) {
    return dlsym(api().handle ? api().handle : RTLD_DEFAULT, name);
}

const RadKernelInfo* kern(const char* op) {
    for (int i = 0; i < api().kernel_count(); ++i) {
        const RadKernelInfo* k = api().kernel_at(i);
        if (k && std::strcmp(k->op, op) == 0) return k;
    }
    return nullptr;
}

const RadOpSchema* schema(const char* op) {
    for (int i = 0; i < api().schema_count(); ++i) {
        const RadOpSchema* s = api().schema_at(i);
        if (s && std::strcmp(s->op, op) == 0) return s;
    }
    return nullptr;
}

/* ================================================================== tiny tensors */
int64_t dt_bytes(uint32_t dt, int64_t n) {
    switch (dt) {
        case RAD_F32: case RAD_I32: case RAD_U32:            return n * 4;
        case RAD_I64:                                        return n * 8;
        case RAD_F16: case RAD_BF16: case RAD_I16:           return n * 2;
        case RAD_I8: case RAD_U8: case RAD_BOOL:
        case RAD_F8E4M3: case RAD_F8E5M2:
        case RAD_I4R: case RAD_I6R:                          return n;   /* cache rows are bytes */
        case RAD_I4: case RAD_FP4E2M1:                         return (n + 1) / 2;
        case RAD_I2:                                         return (n + 3) / 4;
        default:                                             return n * 4;
    }
}

struct T {
    std::vector<uint8_t> mem;
    RadTensor t{};

    T(uint32_t dt, std::vector<int64_t> shape) {
        t.dtype = dt;
        t.rank = (uint32_t)shape.size();
        int64_t n = 1;
        for (size_t i = 0; i < shape.size(); ++i) { t.shape[i] = shape[i]; n *= shape[i]; }
        int64_t acc = 1;
        for (int i = (int)shape.size() - 1; i >= 0; --i) { t.stride[i] = acc; acc *= shape[i]; }
        mem.assign((size_t)dt_bytes(dt, n) + 8, 0);
        t.data = mem.data();
    }
    T& f(std::vector<float> v) {
        for (size_t i = 0; i < v.size(); ++i) st_dt(t.dtype, t.data, (int64_t)i, v[i]);
        return *this;
    }
    T& raw(std::vector<uint8_t> v) {
        for (size_t i = 0; i < v.size(); ++i) mem[i] = v[i];
        return *this;
    }
    T& n(std::vector<int64_t> v) {
        for (size_t i = 0; i < v.size(); ++i) st_int(t.dtype, t.data, (int64_t)i, v[i]);
        return *this;
    }
    void     set(int64_t i, float v) { st_dt(t.dtype, t.data, i, v); }
    float    at(int64_t i) const  { return ld_dt(t.dtype, t.data, i); }
    int64_t  iat(int64_t i) const { return ld_int(t.dtype, t.data, i); }
};

uint32_t lcg32(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }

/* ================================================================== the sampler's params row */
/* Every sampler op takes its scalars as an operand of RadSampleParams rows, not as parameters: a
 * parameter is geometry and freezes at declare, so top_p as a parameter would make two requests
 * with different top_p two resolutions of one op (abi/rad_sample.h). This builds that operand:
 * identity defaults, then the case sets the one field it is about. */
struct SP {
    std::vector<RadSampleParams> rows;
    T                            t;

    explicit SP(int64_t n)
        : rows((size_t)n), t(RAD_U32, {n, (int64_t)(sizeof(RadSampleParams) / 4)}) {
        for (auto& r : rows) {
            std::memset(&r, 0, sizeof r);
            r.temp = 1.0f;
            r.top_p = 1.0f;
            r.min_p = 0.0f;
            r.typical_p = 1.0f;
            r.rep_penalty = 1.0f;
            r.mask_row = -1;
            /* The whole history; 0 would turn the history stages off (llama.cpp's meaning). */
            r.penalty_last_n = -1;
            r.dry_penalty_last_n = -1;
        }
    }
    RadSampleParams& operator[](size_t i) { return rows[i]; }
    /* Copied on demand, so a case can set fields after construction and before the call. */
    const T& operand() {
        std::memcpy(t.mem.data(), rows.data(), rows.size() * sizeof(RadSampleParams));
        return t;
    }
};

/* ================================================================== argument builder */
struct A {
    std::vector<RadTensor>  ts;
    std::vector<RadParam>   ps;
    std::deque<std::string> strs;      /* stable addresses, unlike a vector's */
    std::vector<float>      scratch;
    RadArgs                 a{};

    A& t(const T& x)   { ts.push_back(x.t); return *this; }
    A& tnull()         { ts.push_back(RadTensor{}); return *this; }
    A& i(const char* k, long long v) { ps.push_back(RAD_INT(k, v)); return *this; }
    /* A float parameter is RAD_P_F64 (docs/OPS.md). This test calls the launch directly, with no
     * declare to catch a kind mismatch, so a case spelling it otherwise would prove nothing about
     * the schema it claims to test. */
    A& d(const char* k, double v) { ps.push_back(RAD_F64(k, v)); return *this; }
    A& s(const char* k, const char* v) {
        strs.emplace_back(v);
        ps.push_back(RAD_STR(k, strs.back().c_str()));
        return *this;
    }
    A& scr(int64_t n) { scratch.assign((size_t)n, 0.0f); return *this; }

    const RadArgs* get(int rank = 0, int world = 1) {
        a.t = ts.data();
        a.n_t = (int)ts.size();
        a.p = ps.data();
        a.n_p = (int)ps.size();
        a.scratch = scratch.empty() ? nullptr : scratch.data();
        a.scratch_bytes = (int64_t)scratch.size() * 4;
        a.instance = nullptr;
        a.rank = rank;
        a.world_size = world;
        return &a;
    }
};

int run(const char* op, A& args, int rank = 0, int world = 1) {
    const RadKernelInfo* k = kern(op);
    if (!k || !k->launch) return RAD_E_NOKERNEL;
    return k->launch(args.get(rank, world), nullptr);
}

int run(const char* op, A&& args, int rank = 0, int world = 1) {
    return run(op, args, rank, world);
}

void check_near(const T& y, std::initializer_list<double> want, double tol, int64_t off = 0) {
    int64_t i = off;
    for (double w : want) CHECK_NEAR(y.at(i++), w, tol);
}

void check_eq_i(const T& y, std::initializer_list<int64_t> want, int64_t off = 0) {
    int64_t i = off;
    for (int64_t w : want) CHECK_EQ(y.iat(i++), w);
}

}  /* namespace */

TEST(manifold_read_uses_whole_stream_rms_and_unaveraged_pre_mix) {
    T h(RAD_F32, {1, 2}); h.f({1, 3});
    T fn(RAD_F32, {8, 2});
    fn.f({3.0f * std::log(3.0f), 0});
    T scale(RAD_F32, {3}); scale.f({1, 1, 1});
    T base(RAD_F32, {8}); base.f({0, 0, std::log(3.0f), 0, 0, 0, 0, 0});
    T x(RAD_F32, {1, 1}), post(RAD_F32, {1, 2}), comb(RAD_F32, {1, 4});
    A a; a.t(h).t(fn).t(scale).t(base).t(x).t(post).t(comb)
        .i("M", 1).i("n", 1).i("hc", 2).i("iterations", 20)
        .d("eps", 4).d("hc_eps", 0).s("dtype", "f32");
    REQUIRE_EQ(run("mhc_pre", a), RAD_OK);
    /* RMS inverse = 1/3, pre = [3/4,1/2], post = [3/2,1]. */
    CHECK_NEAR(x.at(0), 2.25f, 1e-6);
    CHECK_NEAR(post.at(0), 1.5f, 1e-6);
    CHECK_EQ(post.at(1), 1.0f);
    for (int i = 0; i < 4; ++i) CHECK_EQ(comb.at(i), 0.5f);
    a.ps[3].ival = 0;
    CHECK_EQ(run("mhc_pre", a), RAD_E_SHAPE);
}

/* Two ranks each project half of the chunks; their partials, joined row by row as the
 * row-interleaved all_gather lays them out, finish to mhc_pre. Quarter-step inputs keep every
 * product and sum exact, so the split is compared bit for bit. */
TEST(manifold_read_split_by_chunks_finishes_to_the_whole_read) {
    const int64_t M = 3, n = 8, hc = 4, W = hc * n, mix = hc * (hc + 2), S = 28;
    T h(RAD_F32, {M, W}), fn(RAD_F32, {mix, W}), scale(RAD_F32, {3}), base(RAD_F32, {mix});
    std::vector<float> hv((size_t)(M * W)), fv((size_t)(mix * W)), bv((size_t)mix);
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = (float)((int)((i * 7) % 9) - 4) * 0.25f;
    for (size_t i = 0; i < fv.size(); ++i) fv[i] = (float)((int)((i * 5) % 7) - 3) * 0.125f;
    for (size_t i = 0; i < bv.size(); ++i) bv[i] = (float)((int)(i % 5) - 2) * 0.5f;
    h.f(hv); fn.f(fv); scale.f({0.5f, 0.25f, 1.0f}); base.f(bv);
    T x(RAD_F32, {M, n}), post(RAD_F32, {M, hc}), comb(RAD_F32, {M, hc * hc});
    REQUIRE_EQ(run("mhc_pre", A().t(h).t(fn).t(scale).t(base).t(x).t(post).t(comb)
        .i("M", M).i("n", n).i("hc", hc).i("iterations", 20)
        .d("eps", 1e-5).d("hc_eps", 1e-6).s("dtype", "f32")), RAD_OK);
    T gathered(RAD_F32, {M, 4 * S});
    for (int rank = 0; rank < 2; ++rank) {
        T part(RAD_F32, {M, 2 * S});
        part.f(std::vector<float>((size_t)(M * 2 * S), 9.0f));
        REQUIRE_EQ(run("mhc_pre_partial", A().t(h).t(fn).t(part).i("M", M).i("n", n).i("hc", hc).i("chunk", 8)
            .i("first", 2 * rank).i("chunks", 2).s("dtype", "f32")), RAD_OK);
        for (int64_t r = 0; r < M; ++r) for (int64_t c = 0; c < 2; ++c)
            for (int64_t j = mix + 1; j < S; ++j) CHECK_EQ(part.at(r * 2 * S + c * S + j), 0.0f);
        for (int64_t r = 0; r < M; ++r) for (int64_t i = 0; i < 2 * S; ++i)
            st_dt(RAD_F32, gathered.t.data, r * 4 * S + rank * 2 * S + i, part.at(r * 2 * S + i));
    }
    T x2(RAD_F32, {M, n}), post2(RAD_F32, {M, hc}), comb2(RAD_F32, {M, hc * hc});
    A fa; fa.t(gathered).t(h).t(scale).t(base).t(x2).t(post2).t(comb2)
        .i("M", M).i("n", n).i("hc", hc).i("iterations", 20)
        .d("eps", 1e-5).d("hc_eps", 1e-6).i("chunk", 8).s("dtype", "f32");
    REQUIRE_EQ(run("mhc_pre_finish", fa), RAD_OK);
    for (int64_t i = 0; i < M * n; ++i) CHECK_EQ(x2.at(i), x.at(i));
    for (int64_t i = 0; i < M * hc; ++i) CHECK_EQ(post2.at(i), post.at(i));
    for (int64_t i = 0; i < M * hc * hc; ++i) CHECK_EQ(comb2.at(i), comb.at(i));
    /* A chunk that does not divide the residual, or a range past its end, is refused. */
    T part(RAD_F32, {M, 2 * S});
    A bad; bad.t(h).t(fn).t(part).i("M", M).i("n", n).i("hc", hc).i("chunk", 8)
        .i("first", 3).i("chunks", 2).s("dtype", "f32");
    CHECK_EQ(run("mhc_pre_partial", bad), RAD_E_SHAPE);
    fa.ps[6].ival = 7;
    CHECK_EQ(run("mhc_pre_finish", fa), RAD_E_SHAPE);
}

TEST(manifold_post_mixes_sources_into_destinations_and_contracts_by_mean) {
    T h(RAD_F32, {1, 6}); h.f({10, 20, 30, 40, 50, 60});
    T x(RAD_F32, {1, 2}); x.f({2, 4});
    T post(RAD_F32, {1, 3}); post.f({1, 2, 3});
    T comb(RAD_F32, {1, 9}); comb.f({0, 1, 0, 0, 0, 1, 1, 0, 0});
    T out(RAD_F32, {1, 6});
    A a; a.t(x).t(h).t(post).t(comb).t(out).i("M", 1).i("n", 2).i("hc", 3).s("dtype", "f32");
    REQUIRE_EQ(run("mhc_post", a), RAD_OK);
    const float expected[] = {52, 64, 14, 28, 36, 52};
    for (int i = 0; i < 6; ++i) CHECK_EQ(out.at(i), expected[i]);
    /* The input remains the unnormalized residual. */
    CHECK_EQ(h.at(0), 10.0f);
    a.ts[4] = h.t;
    CHECK_EQ(run("mhc_post", a), RAD_E_SHAPE);
    T contracted(RAD_F32, {1, 2});
    REQUIRE_EQ(run("mhc_contract", A().t(h).t(contracted).i("M", 1).i("n", 2).i("hc", 3).s("dtype", "f32")), RAD_OK);
    CHECK_EQ(contracted.at(0), 30.0f);
    CHECK_EQ(contracted.at(1), 40.0f);
}

/* mhc_mix is mhc_pre with the collapse moved out: its post and comb are mhc_pre's, its pre gates
 * collapse h through mhc_collapse into mhc_pre's x, and with every gate 1/hc the collapse is
 * mhc_contract. */
TEST(manifold_mix_and_collapse_are_mhc_pre_split_in_two) {
    const int64_t M = 3, n = 5, hc = 4, W = hc * n, mix = hc * (hc + 2);
    T h(RAD_F32, {M, W}), fn(RAD_F32, {mix, W}), scale(RAD_F32, {3}), base(RAD_F32, {mix});
    for (int64_t i = 0; i < M * W; ++i) h.set(i, std::sin(0.37f * (float)i) * 2.0f);
    for (int64_t i = 0; i < mix * W; ++i) fn.set(i, std::cos(0.11f * (float)i) * 0.3f);
    scale.f({0.7f, 1.3f, 0.9f});
    for (int64_t i = 0; i < mix; ++i) base.set(i, 0.05f * (float)(i % 7) - 0.1f);
    T x(RAD_F32, {M, n}), post(RAD_F32, {M, hc}), comb(RAD_F32, {M, hc * hc});
    REQUIRE_EQ(run("mhc_pre", A().t(h).t(fn).t(scale).t(base).t(x).t(post).t(comb).i("M", M).i("n", n).i("hc", hc)
        .i("iterations", 20).d("eps", 1e-6).d("hc_eps", 1e-6).s("dtype", "f32")), RAD_OK);
    T pre(RAD_F32, {M, hc}), post2(RAD_F32, {M, hc}), comb2(RAD_F32, {M, hc * hc});
    REQUIRE_EQ(run("mhc_mix", A().t(h).t(fn).t(scale).t(base).t(pre).t(post2).t(comb2).i("M", M).i("n", n).i("hc", hc)
        .i("iterations", 20).d("eps", 1e-6).d("hc_eps", 1e-6).s("dtype", "f32")), RAD_OK);
    for (int64_t i = 0; i < M * hc; ++i) CHECK_EQ(post2.at(i), post.at(i));
    for (int64_t i = 0; i < M * hc * hc; ++i) CHECK_EQ(comb2.at(i), comb.at(i));
    for (int64_t i = 0; i < M * hc; ++i) CHECK(pre.at(i) > 0.0f && pre.at(i) < 1.01f);
    T x2(RAD_F32, {M, n});
    REQUIRE_EQ(run("mhc_collapse", A().t(h).t(pre).t(x2).i("M", M).i("n", n).i("hc", hc).s("dtype", "f32")), RAD_OK);
    for (int64_t i = 0; i < M * n; ++i) CHECK_EQ(x2.at(i), x.at(i));
    /* Uniform gates are the mean. */
    for (int64_t i = 0; i < M * hc; ++i) pre.set(i, 1.0f / (float)hc);
    T x3(RAD_F32, {M, n}), xm(RAD_F32, {M, n});
    REQUIRE_EQ(run("mhc_collapse", A().t(h).t(pre).t(x3).i("M", M).i("n", n).i("hc", hc).s("dtype", "f32")), RAD_OK);
    REQUIRE_EQ(run("mhc_contract", A().t(h).t(xm).i("M", M).i("n", n).i("hc", hc).s("dtype", "f32")), RAD_OK);
    for (int64_t i = 0; i < M * n; ++i) CHECK(std::fabs(x3.at(i) - xm.at(i)) <= 1e-6f * (1 + std::fabs(xm.at(i))));
    /* A gate matrix of the wrong width is refused. */
    T badpre(RAD_F32, {M, hc + 1});
    CHECK_EQ(run("mhc_collapse", A().t(h).t(badpre).t(x3).i("M", M).i("n", n).i("hc", hc).s("dtype", "f32")), RAD_E_SHAPE);
}

/* router_scored_topk: "sigmoid" is router_sigmoid_topk byte for byte; "sqrtsoftplus" weights the
 * picks by sqrt(softplus(logit)) while the bias alone moves the pick; an unknown name is refused. */
TEST(router_scored_topk_names_its_score_function) {
    T lg(RAD_F32, {2, 5}); lg.f({0.3f, -1.0f, 2.0f, 25.0f, -30.0f, 1.0f, 1.0f, -2.0f, 0.5f, 0.0f});
    T bias(RAD_F32, {5}); bias.f({0, 0.5f, 0, 0, 0});
    T ids(RAD_I32, {2, 3}), w(RAD_F32, {2, 3}), ids2(RAD_I32, {2, 3}), w2(RAD_F32, {2, 3});
    A a; a.t(lg).t(bias).t(ids).t(w).i("M", 2).i("n_expert", 5).i("top_k", 3).i("norm", 1)
        .d("route_scale", 1.5).s("score", "sigmoid").s("dtype", "f32");
    REQUIRE_EQ(run("router_scored_topk", a), RAD_OK);
    REQUIRE_EQ(run("router_sigmoid_topk", A().t(lg).t(bias).t(ids2).t(w2).i("M", 2).i("n_expert", 5).i("top_k", 3).i("norm", 1)
        .d("route_scale", 1.5).s("dtype", "f32")), RAD_OK);
    for (int i = 0; i < 6; ++i) { CHECK_EQ(ids.iat(i), ids2.iat(i)); CHECK_EQ(w.at(i), w2.at(i)); }
    REQUIRE_EQ(run("router_scored_topk", A().t(lg).t(bias).t(ids).t(w).i("M", 2).i("n_expert", 5).i("top_k", 3).i("norm", 1)
        .d("route_scale", 1.5).s("score", "sqrtsoftplus").s("dtype", "f32")), RAD_OK);
    auto sp = [](double x) { return x > 20 ? x : std::log1p(std::exp(x)); };
    /* Row 0: sqrt(softplus): 25 -> 5, 2 -> 1.46, .3 -> .92, -1 -> .56 (+.5 bias = 1.06). */
    const int e0[3] = {3, 2, 1};
    double s0[3], sum0 = 0;
    for (int j = 0; j < 3; ++j) { s0[j] = std::sqrt(sp(lg.at(e0[j]))); sum0 += s0[j]; }
    for (int j = 0; j < 3; ++j) {
        CHECK_EQ(ids.iat(j), e0[j]);
        CHECK(std::fabs(w.at(j) - s0[j] * 1.5 / sum0) < 1e-6);
    }
    /* Row 1: scores 1.15, 1.15, .36, .99, .83; the +.5 bias puts expert 1 first, ahead of its tie
     * with expert 0, yet it is weighted by its own unbiased score. */
    const int e1[3] = {1, 0, 3};
    double s1[3], sum1 = 0;
    for (int j = 0; j < 3; ++j) { s1[j] = std::sqrt(sp(lg.at(5 + e1[j]))); sum1 += s1[j]; }
    for (int j = 0; j < 3; ++j) {
        CHECK_EQ(ids.iat(3 + j), e1[j]);
        CHECK(std::fabs(w.at(3 + j) - s1[j] * 1.5 / sum1) < 1e-6);
    }
    A d; d.t(lg).t(bias).t(ids).t(w).i("M", 2).i("n_expert", 5).i("top_k", 3).i("norm", 1)
        .d("route_scale", 1.5).s("score", "relu").s("dtype", "f32");
    CHECK_EQ(run("router_scored_topk", d), RAD_E_UNSUPPORTED);

    /* "sigmoid_logit" (Mistral 5 Flash): ranks raw logit + bias in f32 while mixture weights use
     * unbiased sigmoid(logit). Near-saturated logits (4.0 vs 5.0) differ by < 0.012 in sigmoid
     * score, so a +1.5 bias flips selection in logit space (4.0 + 1.5 = 5.5 > 5.0) while score
     * space would also flip differently at negative logits (-4.0 + 1.5 = -2.5 < 0.0, whereas in
     * score space sigmoid(-4.0) + 1.5 = 1.518 > sigmoid(0.0) = 0.5!). */
    T flg(RAD_F32, {1, 4}); flg.f({0.0f, -4.0f, -1.0f, -2.0f});
    T fbias(RAD_F32, {4});  fbias.f({0.0f, 1.5f, 0.0f, 0.0f});
    T fids(RAD_I32, {1, 2}), fw(RAD_F32, {1, 2});
    REQUIRE_EQ(run("router_scored_topk",
                   A().t(flg).t(fbias).t(fids).t(fw).i("M", 1).i("n_expert", 4).i("top_k", 2)
                       .i("norm", 1).d("route_scale", 3.16).s("score", "sigmoid_logit")
                       .s("dtype", "f32")),
               RAD_OK);
    /* Logit keys: [0.0, -2.5, -1.0, -2.0] -> top-2 are experts 0 and 2 (NOT expert 1!). */
    CHECK_EQ(fids.iat(0), 0);
    CHECK_EQ(fids.iat(1), 2);
    const double p0 = 1.0 / (1.0 + std::exp(0.0)), p2 = 1.0 / (1.0 + std::exp(1.0));
    CHECK(std::fabs(fw.at(0) - p0 / (p0 + p2) * 3.16) < 1e-5);
    CHECK(std::fabs(fw.at(1) - p2 / (p0 + p2) * 3.16) < 1e-5);
}

/* stop_status (Ming-3.0-tts): a lane that stopped at its previous frame ends now; a stop counts
 * from min_frame; the context's last row stops the lane whatever the head says; frame 0 starts
 * afresh; and p1 is rounded to the logits' dtype before the 0.5 test, so bf16 logits a hair apart
 * do not stop where f32 ones do. */
TEST(stop_status_keeps_the_stop_frame_and_ends_the_next) {
    T lg(RAD_F32, {4, 2}); lg.f({0, 1,  0, 1,  1, 0,  0, 1});
    T lane(RAD_I32, {4}); lane.n({2, 0, 1, 3});
    T fr(RAD_I32, {4}); fr.n({5, 2, 7, 0});
    T pos(RAD_I32, {4}); pos.n({100, 50, 511, 40});
    T ended(RAD_I32, {4}); ended.n({0, 0, 1, 1});
    T st(RAD_I32, {4}); st.n({9, 9, 9, 9});
    REQUIRE_EQ(run("stop_status", A().t(lg).t(lane).t(fr).t(pos).t(ended).t(st).i("M", 4)
                                      .i("min_frame", 4).i("cap", 512)), RAD_OK);
    /* lane 2 had stopped: it ends, and stops again; lane 0 is before min_frame; lane 1 reached
     * the cap; lane 3 is at frame 0, so its stale flag is no end. */
    CHECK_EQ(st.iat(2), -1); CHECK_EQ(ended.iat(2), 1);
    CHECK_EQ(st.iat(0), 2);  CHECK_EQ(ended.iat(0), 0);
    CHECK_EQ(st.iat(1), 7);  CHECK_EQ(ended.iat(1), 1);
    CHECK_EQ(st.iat(3), 0);  CHECK_EQ(ended.iat(3), 0);

    for (const uint32_t dt : { (uint32_t)RAD_BF16, (uint32_t)RAD_F32 }) {
        T l2(dt, {1, 2}); l2.f({0.5f, 0.50390625f});
        T ln(RAD_I32, {1}); ln.n({0});
        T f2(RAD_I32, {1}); f2.n({9});
        T p2(RAD_I32, {1}); p2.n({10});
        T e2(RAD_I32, {1}); e2.n({0});
        T s2(RAD_I32, {1}); s2.n({0});
        REQUIRE_EQ(run("stop_status", A().t(l2).t(ln).t(f2).t(p2).t(e2).t(s2).i("M", 1)
                                          .i("min_frame", 4).i("cap", 512)), RAD_OK);
        CHECK_EQ(s2.iat(0), 9);
        CHECK_EQ(e2.iat(0), dt == RAD_BF16 ? 0 : 1);
    }
}

/* spec_polar (Ming-3.0-tts's ISTFT head): mag = min(exp(m), clip) in f32, the cosine and sine
 * rounded to x's dtype before the product; a log-magnitude past log(clip) is clipped. */
TEST(spec_polar_rounds_the_phase_to_the_inputs_dtype_and_clips_the_magnitude) {
    for (const uint32_t dt : { (uint32_t)RAD_BF16, (uint32_t)RAD_F32 }) {
        T x(dt, {2, 4}); x.f({0.0f, 10.0f, 1.0f, 0.5f,   -1.0f, 2.0f, -2.0f, 3.0f});
        T y(RAD_F32, {2, 4});
        REQUIRE_EQ(run("spec_polar", A().t(x).t(y).i("M", 2).i("n", 2)
                                         .s("dtype", dt == RAD_BF16 ? "bf16" : "f32")
                                         .d("clip", 100.0)), RAD_OK);
        T one(dt, {1});
        auto rd = [&](float v) { one.set(0, v); return one.at(0); };
        auto xv = [&](int i) { return x.at(i); };   /* x as stored (bf16 rounds its inputs) */
        const float m0 = std::exp(xv(0)), m1 = 100.0f;
        CHECK_NEAR(y.at(0), m0 * rd(std::cos(xv(2))), 1e-6f);
        CHECK_NEAR(y.at(1), m1 * rd(std::cos(xv(3))), 1e-4f);
        CHECK_NEAR(y.at(2), m0 * rd(std::sin(xv(2))), 1e-6f);
        CHECK_NEAR(y.at(3), m1 * rd(std::sin(xv(3))), 1e-4f);
        CHECK_NEAR(y.at(4), std::exp(xv(4)) * rd(std::cos(xv(6))), 1e-6f);
        CHECK_NEAR(y.at(7), std::exp(xv(5)) * rd(std::sin(xv(7))), 1e-5f);
    }
}

/* irfft: bin 1 alone is 2 cos(2 pi n / N) / N, Nyquist alone (-1)^n / N, DC's and Nyquist's
 * imaginary parts are ignored, bin 1's imaginary part is -2 sin(2 pi n / N) / N; the window
 * multiplies each sample. */
TEST(irfft_inverts_the_half_spectrum_and_windows_each_sample) {
    const int N = 8, K = N / 2 + 1;
    T w(RAD_F32, {N}); w.f({ 1, 2, 1, 0.5f, 1, 1, 3, 1 });
    T x(RAD_F32, {3, 2 * K});
    std::vector<float> xv((size_t)(3 * 2 * K), 0.0f);
    xv[1] = 1.0f;                               /* row 0: re[1] */
    xv[(size_t)(2 * K + N / 2)] = 1.0f;         /* row 1: re[N/2], with DC's and Nyquist's */
    xv[(size_t)(2 * K + K)] = 5.0f;             /*        imaginary parts set (ignored) */
    xv[(size_t)(2 * K + K + N / 2)] = -7.0f;
    xv[(size_t)(4 * K + K + 1)] = 1.0f;         /* row 2: im[1] */
    x.f(xv);
    T y(RAD_F32, {3, N});
    REQUIRE_EQ(run("irfft", A().t(x).t(w).t(y).i("M", 3).i("n_fft", N)), RAD_OK);
    for (int n = 0; n < N; ++n) {
        const double t = 2.0 * 3.14159265358979323846 * n / N;
        CHECK_NEAR(y.at(n), (float)(w.at(n) * 2.0 * std::cos(t) / N), 1e-7f);
        CHECK_NEAR(y.at(N + n), (float)(w.at(n) * ((n & 1) ? -1.0 : 1.0) / N), 1e-7f);
        CHECK_NEAR(y.at(2 * N + n), (float)(-w.at(n) * 2.0 * std::sin(t) / N), 1e-7f);
    }
}

/* kaldi_fbank over a two-sample frame, one bin and one mel band: the basis's real row sums the
 * frame, its imaginary row takes the second sample; power, the band's gain of 2 and the log. With
 * `cmn` the column mean over the frames comes off; a band with no energy is log(FLT_EPSILON). */
TEST(kaldi_fbank_frames_the_samples_through_the_basis_and_subtracts_the_mean) {
    T x(RAD_F32, {3}); x.f({1, 2, 3});
    T B(RAD_F32, {2, 2}); B.f({1, 1,   0, 1});
    T mel(RAD_F32, {2, 1}); mel.f({2, 0});
    for (int cmn = 0; cmn < 2; ++cmn) {
        T y(RAD_F32, {2, 2});
        REQUIRE_EQ(run("kaldi_fbank", A().t(x).t(B).t(mel).t(y).i("M", 2).i("frame", 2)
                                          .i("shift", 1).i("bins", 1).i("n_mel", 2).i("cmn", cmn)
                                          .s("dtype", "f32")), RAD_OK);
        /* frame 0 [1, 2]: re 3, im 2, power 13; frame 1 [2, 3]: re 5, im 3, power 34. */
        const float l0 = std::log(26.0f), l1 = std::log(68.0f), m = cmn ? (l0 + l1) / 2 : 0.0f;
        const float le = std::log(1.1920928955078125e-7f);
        CHECK_NEAR(y.at(0), l0 - m, 1e-5f);
        CHECK_NEAR(y.at(2), l1 - m, 1e-5f);
        CHECK_NEAR(y.at(1), cmn ? 0.0f : le, 1e-5f);
        CHECK_NEAR(y.at(3), cmn ? 0.0f : le, 1e-5f);
    }
}

/* attn_dense_rope is its definition: ds41_rope_rows over copies of q and k, then attn_dense
 * bidirectional, exactly; q and k are left as they were. Two heads of two, two segments, the
 * second row rotated by (0.6, 0.8), the third at a position past the table (left). */
TEST(attn_dense_rope_is_the_rotary_on_copies_then_attn_dense) {
    const std::vector<float> qv{ 1, 2, -1, 0.5f,   0.25f, -2, 3, 1,   -1, 1, 2, -0.5f };
    const std::vector<float> kv{ 0.5f, 1, 2, -1,   -1, 0.75f, 1, 2,   2, -2, 0.5f, 1 };
    T q(RAD_F32, {3, 4}); q.f(qv);
    T k(RAD_F32, {3, 4}); k.f(kv);
    T v(RAD_F32, {3, 4}); v.f({ 1, 2, 3, 4,   -1, 0, 1, 2,   5, 6, 7, 8 });
    T cs(RAD_F32, {2, 2}); cs.f({ 1, 0,   0.6f, 0.8f });
    T pos(RAD_I32, {3}); pos.n({ 0, 1, 2 });
    T cu(RAD_I32, {3}); cu.n({ 0, 2, 3 });
    T out(RAD_F32, {3, 4});
    REQUIRE_EQ(run("attn_dense_rope", A().t(q).t(k).t(v).t(cs).t(pos).t(cu).t(out).i("M", 3)
                                          .i("head_dim", 2).i("n_head", 2).i("rot", 2)
                                          .s("mode", "gptj").s("dtype", "f32").d("scale", 0.5)
                                          .i("max_seqlen", 2)), RAD_OK);
    T q2(RAD_F32, {3, 4}); q2.f(qv);
    T k2(RAD_F32, {3, 4}); k2.f(kv);
    for (T* x : { &q2, &k2 })
        REQUIRE_EQ(run("ds41_rope_rows", A().t(*x).t(cs).t(pos).i("M", 3).i("n_head", 2)
                                             .i("head_dim", 2).i("rot", 2).i("off", 0)
                                             .s("mode", "gptj").i("inverse", 0).s("dtype", "f32")),
                   RAD_OK);
    CHECK(q2.at(4) != qv[4]);   /* the second row did turn */
    T want(RAD_F32, {3, 4});
    REQUIRE_EQ(run("attn_dense", A().t(q2).t(k2).t(v).t(cu).t(want).i("M", 3).i("head_dim", 2)
                                     .i("gqa", 1).i("causal", 0).s("dtype", "f32").d("scale", 0.5)
                                     .i("max_seqlen", 2)), RAD_OK);
    for (int i = 0; i < 12; ++i) {
        CHECK_EQ(out.at(i), want.at(i));
        CHECK_EQ(q.at(i), qv[(size_t)i]);
        CHECK_EQ(k.at(i), kv[(size_t)i]);
    }
}

/* stats_pool: a segment's mean and its unbiased std; a one-row segment's std is 0. */
TEST(stats_pool_gives_each_segments_mean_and_unbiased_std) {
    T x(RAD_F32, {4, 1}); x.f({1, 2, 4, 5});
    T cu(RAD_I32, {3}); cu.n({0, 3, 4});
    T y(RAD_F32, {2, 2});
    REQUIRE_EQ(run("stats_pool", A().t(x).t(cu).t(y).i("M", 4).i("n", 1).s("dtype", "f32")), RAD_OK);
    CHECK_NEAR(y.at(0), 7.0f / 3.0f, 1e-6f);
    CHECK_NEAR(y.at(1), std::sqrt(7.0f / 3.0f), 1e-6f);
    CHECK_NEAR(y.at(2), 5.0f, 1e-6f);
    CHECK_EQ(y.at(3), 0.0f);
}

/* gauss_sample: mean + (softplus(scale) + min_std) z, z from the seed's stream `stream`; at bf16
 * every step is rounded. */
TEST(gauss_sample_draws_the_seeds_stream_through_a_softplus_std) {
    const uint64_t seed = 0x1234567890abcdefull;
    for (const uint32_t dt : { (uint32_t)RAD_F32, (uint32_t)RAD_BF16 }) {
        T x(dt, {2, 2}); x.f({0.5f, -3.0f,   0.0f, 25.0f});   /* rows [mean | scale] */
        T sd(RAD_I32, {2}); sd.n({(int64_t)(int32_t)(uint32_t)seed, (int64_t)(int32_t)(uint32_t)(seed >> 32)});
        T y(dt, {2, 1});
        REQUIRE_EQ(run("gauss_sample", A().t(x).t(sd).t(y).i("M", 2).i("n", 1).i("stream", 1)
                                           .d("min_std", 1e-4)
                                           .s("dtype", dt == RAD_BF16 ? "bf16" : "f32")), RAD_OK);
        T one(dt, {1});
        auto rd = [&](float v) { one.set(0, v); return one.at(0); };
        const float sp0 = std::log1p(std::exp(x.at(1))), sp1 = x.at(3);   /* 25 > 20: identity */
        const float z0 = rd(rad_philox_normal_s(seed, 1, 0)), z1 = rd(rad_philox_normal_s(seed, 1, 1));
        const float e0 = rd(x.at(0) + rd(rd(rd(sp0) + 1e-4f) * z0));
        const float e1 = rd(x.at(2) + rd(rd(rd(sp1) + 1e-4f) * z1));
        CHECK_NEAR(y.at(0), e0, dt == RAD_F32 ? 1e-6f : 0.0f);
        CHECK_NEAR(y.at(1), e1, dt == RAD_F32 ? 1e-5f : 0.0f);
    }
}

/* conv2d's stride_w steps the width alone: a 1x1 kernel at stride_w 2 keeps the even columns of
 * every row, all rows kept. */
TEST(conv2d_stride_w_strides_the_width_and_keeps_every_row) {
    T x(RAD_F32, {2, 4}); x.f({1, 2, 3, 4,   5, 6, 7, 8});
    T w(RAD_F32, {1, 1, 1, 1}); w.f({1});
    T cu(RAD_I32, {2}); cu.n({0, 2});
    T y(RAD_F32, {2, 2});
    REQUIRE_EQ(run("conv2d", A().t(x).t(w).t(cu).tnull().t(y).i("M", 2).i("width", 4).i("cin", 1)
                                 .i("cout", 1).i("kh", 1).i("kw", 1).i("stride", 1).i("pad", 0)
                                 .i("stride_w", 2).s("dtype", "f32")), RAD_OK);
    CHECK_EQ(y.at(0), 1.0f); CHECK_EQ(y.at(1), 3.0f);
    CHECK_EQ(y.at(2), 5.0f); CHECK_EQ(y.at(3), 7.0f);
}

/* istft_ola: overlap-add divided by the window envelope over the rows present. n_fft 4, hop 2:
 * row r covers [2r, 2r + 4); a lead skips samples; the last samples, under one row, divide by
 * that row's square alone; a zero envelope gives 0. */
TEST(istft_ola_divides_the_overlap_add_by_the_rows_window_envelope) {
    T fr(RAD_F32, {3, 4}); fr.f({1, 2, 3, 4,   5, 6, 7, 8,   9, 10, 11, 12});
    T w(RAD_F32, {4}); w.f({0.5f, 1.0f, 1.0f, 0.0f});
    T y(RAD_F32, {7});
    REQUIRE_EQ(run("istft_ola", A().t(fr).t(w).t(y).i("M", 7).i("n_fft", 4).i("hop", 2)
                                   .i("lead", 1)), RAD_OK);
    /* t = 1..7: t1 row0[1]; t2 row0[2]+row1[0]; t3 row0[3]+row1[1]; t4 row1[2]+row2[0];
     * t5 row1[3]+row2[1]; t6 row2[2]; t7 row2[3] (envelope 0). */
    const float e[7] = { 2.0f / 1.0f, (3 + 5) / 1.25f, (4 + 6) / 1.0f, (7 + 9) / 1.25f,
                         (8 + 10) / 1.0f, 11.0f / 1.0f, 0.0f };
    for (int i = 0; i < 7; ++i) CHECK_NEAR(y.at(i), e[i], 1e-6f);
}

/* rope_rows over DeepSeek-V4's layout: the last rot columns of each head, adjacent pairs, angles
 * from rope_table with YaRN. The rotation is the complex product, the inverse undoes it, the head's
 * other columns and a row with a negative position are untouched, and neox pairs i with i+rot/2. */
TEST(rope_rows_rotates_a_window_of_each_head_and_inverts) {
    const int64_t M = 4, nh = 3, hd = 16, rot = 8, off = hd - rot;
    T pos(RAD_I32, {M}); pos.n({0, 5, 1000, -1});
    T cs(RAD_F32, {1024, rot});
    T tp(RAD_I32, {M}); tp.n({0, 5, 1000, 3});
    REQUIRE_EQ(run("rope_table", A().t(tp).t(cs).i("M", M).i("rot", rot).d("theta", 160000.0).d("scale", 1.0)
        .s("dtype", "f32").d("yarn_factor", 16.0).d("yarn_low", 0.0).d("yarn_high", 3.0)), RAD_OK);
    T x(RAD_F32, {M, nh * hd}), x0(RAD_F32, {M, nh * hd});
    for (int64_t i = 0; i < M * nh * hd; ++i) { x.set(i, std::sin(0.7f * (float)i + 0.1f)); x0.set(i, x.at(i)); }
    A a; a.t(x).t(cs).t(pos).i("M", M).i("n_head", nh).i("head_dim", hd).i("rot", rot).i("off", off)
        .s("mode", "gptj").i("inverse", 0).s("dtype", "f32");
    REQUIRE_EQ(run("ds41_rope_rows", a), RAD_OK);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t h = 0; h < nh; ++h) {
            const int64_t b = m * nh * hd + h * hd;
            for (int64_t c = 0; c < off; ++c) CHECK_EQ(x.at(b + c), x0.at(b + c));
            const int64_t p = pos.iat(m);
            for (int64_t i = 0; i < rot / 2; ++i) {
                const float va = x0.at(b + off + 2 * i), vb = x0.at(b + off + 2 * i + 1);
                if (p < 0) { CHECK_EQ(x.at(b + off + 2 * i), va); continue; }
                const float c = cs.at(p * rot + i), s = cs.at(p * rot + rot / 2 + i);
                CHECK_EQ(x.at(b + off + 2 * i), va * c - vb * s);
                CHECK_EQ(x.at(b + off + 2 * i + 1), va * s + vb * c);
            }
        }
    a.ps[6].ival = 1;   /* inverse */
    REQUIRE_EQ(run("ds41_rope_rows", a), RAD_OK);
    for (int64_t i = 0; i < M * nh * hd; ++i) CHECK(std::fabs(x.at(i) - x0.at(i)) < 1e-5f);
    /* neox pairs i with i + rot/2. */
    T y(RAD_F32, {M, nh * hd});
    for (int64_t i = 0; i < M * nh * hd; ++i) y.set(i, x0.at(i));
    REQUIRE_EQ(run("ds41_rope_rows", A().t(y).t(cs).t(pos).i("M", M).i("n_head", nh).i("head_dim", hd).i("rot", rot).i("off", off)
        .s("mode", "neox").i("inverse", 0).s("dtype", "f32")), RAD_OK);
    {
        const int64_t b = 1 * nh * hd + 2 * hd;   /* row 1 (position 5), head 2 */
        const float va = x0.at(b + off + 1), vb = x0.at(b + off + 1 + rot / 2);
        const float c = cs.at(5 * rot + 1), s = cs.at(5 * rot + rot / 2 + 1);
        CHECK_EQ(y.at(b + off + 1), va * c - vb * s);
        CHECK_EQ(y.at(b + off + 1 + rot / 2), va * s + vb * c);
    }
    /* A window past the head is refused, as is an unknown mode. */
    CHECK_EQ(run("ds41_rope_rows", A().t(x).t(cs).t(pos).i("M", M).i("n_head", nh).i("head_dim", hd).i("rot", rot).i("off", off + 2)
        .s("mode", "gptj").i("inverse", 0).s("dtype", "f32")), RAD_E_SHAPE);
    CHECK_EQ(run("ds41_rope_rows", A().t(x).t(cs).t(pos).i("M", M).i("n_head", nh).i("head_dim", hd).i("rot", rot).i("off", off)
        .s("mode", "spiral").i("inverse", 0).s("dtype", "f32")), RAD_E_UNSUPPORTED);
}

/* quant_roundtrip against hand-worked blocks: fp8 with a power-of-two scale, fp4 with an e4m3
 * scale (and an all-zero block floored, not divided by zero), fp4 with a power-of-two scale and
 * ties to the even code; a second pass changes nothing. */
TEST(quant_roundtrip_rounds_blocks_as_the_reference_kernels_do) {
    T x(RAD_F32, {1, 8}); x.f({0.1f, -0.2f, 0.3f, 0.4f, 0, 0, 0, 0});
    A a; a.t(x).i("M", 1).i("n", 8).i("block", 4).s("format", "fp8_e4m3").s("scale", "ue8m0")
        .s("dtype", "f32");
    REQUIRE_EQ(run("quant_roundtrip", a), RAD_OK);
    /* amax .4: scale 2^-10; 102.4 -> 104, 204.8 -> 208, 307.2 -> 320, 409.6 -> 416. */
    const float e8[8] = {104 / 1024.0f, -208 / 1024.0f, 320 / 1024.0f, 416 / 1024.0f, 0, 0, 0, 0};
    for (int i = 0; i < 8; ++i) CHECK_EQ(x.at(i), e8[i]);
    REQUIRE_EQ(run("quant_roundtrip", a), RAD_OK);
    for (int i = 0; i < 8; ++i) CHECK_EQ(x.at(i), e8[i]);

    T y(RAD_BF16, {1, 32});
    std::vector<float> yv(32, 0.0f);
    yv[0] = 0.6f; yv[1] = 1.2f; yv[2] = -3.0f;
    y.f(yv);
    REQUIRE_EQ(run("quant_roundtrip", A().t(y).i("M", 1).i("n", 32).i("block", 16).s("format", "fp4_e2m1").s("scale", "e4m3")
        .s("dtype", "bf16")), RAD_OK);
    /* amax 3: scale fp8(.5) = .5; 1.19.. -> 1, 2.39.. -> 2, -6 -> -6. The zero block stays zero. */
    CHECK_EQ(y.at(0), 0.5f);
    CHECK_EQ(y.at(1), 1.0f);
    CHECK_EQ(y.at(2), -3.0f);
    for (int i = 3; i < 32; ++i) CHECK_EQ(y.at(i), 0.0f);

    T z(RAD_F32, {1, 32});
    std::vector<float> zv(32, 0.0f);
    zv[0] = 5.0f; zv[1] = 0.75f; zv[2] = 2.5f; zv[3] = -0.25f; zv[4] = 0.7f;
    z.f(zv);
    REQUIRE_EQ(run("quant_roundtrip", A().t(z).i("M", 1).i("n", 32).i("block", 32).s("format", "fp4_e2m1").s("scale", "ue8m0")
        .s("dtype", "f32")), RAD_OK);
    /* amax 5: scale 1; the ties 5, .75, 2.5 and .25 go to the even code: 4, 1, 2, 0. */
    CHECK_EQ(z.at(0), 4.0f);
    CHECK_EQ(z.at(1), 1.0f);
    CHECK_EQ(z.at(2), 2.0f);
    CHECK_EQ(z.at(3), 0.0f);
    CHECK_EQ(z.at(4), 0.5f);
    /* fp4 has no f32 scale and fp8 no e4m3 one; a block that does not divide the row is refused. */
    CHECK_EQ(run("quant_roundtrip", A().t(z).i("M", 1).i("n", 32).i("block", 32).s("format", "fp4_e2m1").s("scale", "f32")
        .s("dtype", "f32")), RAD_E_UNSUPPORTED);
    CHECK_EQ(run("quant_roundtrip", A().t(z).i("M", 1).i("n", 32).i("block", 12).s("format", "fp4_e2m1").s("scale", "ue8m0")
        .s("dtype", "f32")), RAD_E_SHAPE);
}

/* softmax_pool: per channel, the softmax of the scores weights the values; a negative page skips
 * the entry. */
TEST(softmax_pool_weights_each_channel_by_its_own_softmax) {
    T st(RAD_F32, {4, 4});
    st.f({1, 2, 0, 0,                       /* entry 0, row 0: values 1 2, scores 0 0 */
          3, 4, 0, std::log(3.0f),          /* entry 0, row 1: values 3 4, scores 0 ln3 */
          5, 6, 1, 1,
          7, 8, 1, 1});
    T out(RAD_F32, {2, 2}); out.f({99, 99, 99, 99});
    T page(RAD_I32, {2}); page.n({0, -1});
    A a; a.t(st).t(out).t(page).i("M", 2).i("n", 2).i("ratio", 2).s("dtype", "f32");
    REQUIRE_EQ(run("softmax_pool", a), RAD_OK);
    CHECK_EQ(out.at(0), 2.0f);
    CHECK(std::fabs(out.at(1) - 3.5f) < 1e-6f);
    CHECK_EQ(out.at(2), 99.0f);
    CHECK_EQ(out.at(3), 99.0f);
    REQUIRE_EQ(run("softmax_pool", A().t(st).t(out).i("M", 2).i("n", 2).i("ratio", 2).s("dtype", "f32")), RAD_OK);
    CHECK_EQ(out.at(2), 6.0f);
    CHECK_EQ(out.at(3), 7.0f);
}

/* attn_sparse_sink against keys listed by hand: row 0 (position 4, window 3) reads window slots
 * 4, 5 (block 1 -> 2) and 2 (block 2 -> 1) plus compressed entries 0 (block 2) and 2 (block 0);
 * row 1 (position 1) reads window slots 6, 7 (block 0 -> 3), skips position -1, skips the -1
 * selection and entry 1, whose block is unmapped. The sink joins only the denominator. Then the
 * window table rebased at position 2 (a window group that dropped its first block): row 0 reads
 * positions 2, 3 in table block 0 (-> 3) and 4 in table block 1 (-> 2); row 1's positions all lie
 * before the table, so with no compressed key either its row is zero. */
TEST(attn_sparse_sink_reads_the_window_and_the_selected_entries) {
    const int64_t D = 4, H = 2;
    T q(RAD_F32, {2, H * D}), wc(RAD_F32, {4, 1, 2, D}), cc(RAD_F32, {3, 1, 2, D / 2});
    for (int64_t i = 0; i < 2 * H * D; ++i) q.set(i, std::sin(0.9f * (float)i + 0.3f));
    for (int64_t i = 0; i < 4 * 2 * D; ++i) wc.set(i, std::cos(0.37f * (float)i));
    for (int64_t i = 0; i < 3 * 2 * (D / 2); ++i) cc.set(i, std::sin(0.53f * (float)i - 1.0f));
    T wbt(RAD_I32, {1, 4}); wbt.n({3, 2, 1, 0});
    T cbt(RAD_I32, {1, 3}); cbt.n({2, -1, 0});
    T sel(RAD_I32, {2, 2}); sel.n({0, 2, -1, 1});
    T pos(RAD_I32, {2}); pos.n({4, 1});
    T cu(RAD_I32, {2}); cu.n({0, 2});
    T used(RAD_I32, {1}); used.n({2});          /* last row at position 1 holds 2: first = 0 */
    T sink(RAD_F32, {H}); sink.f({0.3f, -0.5f});
    T out(RAD_F32, {2, H * D});
    REQUIRE_EQ(run("attn_sparse_sink", A().t(q).t(wc).t(wbt).t(used).t(cc).t(cbt).t(sel).t(pos).t(cu).t(sink).t(out).i("M", 2).i("heads", H)
        .i("dim", D).i("window", 3).i("ratio", 2).i("topk", 2).d("scale", 0.5).s("dtype", "f32")), RAD_OK);
    struct Key { const T* t; int64_t off; };
    auto expect = [&](const std::vector<std::vector<Key>>& keys) {
        for (int64_t m = 0; m < 2; ++m)
            for (int64_t h = 0; h < H; ++h) {
                if (keys[(size_t)m].empty()) {
                    for (int64_t d = 0; d < D; ++d) CHECK_EQ(out.at(m * H * D + h * D + d), 0.0f);
                    continue;
                }
                std::vector<double> sc;
                double mx = -1e30;
                for (const Key& k : keys[(size_t)m]) {
                    double dot = 0;
                    for (int64_t d = 0; d < D; ++d) dot += (double)q.at(m * H * D + h * D + d) * k.t->at(k.off + d);
                    sc.push_back(dot * 0.5);
                    mx = std::max(mx, sc.back());
                }
                double den = std::exp((double)sink.at(h) - mx);
                std::vector<double> acc((size_t)D, 0.0);
                for (size_t i = 0; i < sc.size(); ++i) {
                    const double pk = std::exp(sc[i] - mx);
                    den += pk;
                    for (int64_t d = 0; d < D; ++d) acc[(size_t)d] += pk * keys[(size_t)m][i].t->at(keys[(size_t)m][i].off + d);
                }
                for (int64_t d = 0; d < D; ++d)
                    CHECK(std::fabs(out.at(m * H * D + h * D + d) - acc[(size_t)d] / den) < 1e-5);
            }
    };
    expect({ {{&wc, 16}, {&wc, 20}, {&wc, 8}, {&cc, 8}, {&cc, 0}}, {{&wc, 24}, {&wc, 28}} });
    /* Rebased at 2: the last row (position 1) holds nothing of the table, used = 0. */
    T used2(RAD_I32, {1}); used2.n({0});
    REQUIRE_EQ(run("attn_sparse_sink", A().t(q).t(wc).t(wbt).t(used2).t(cc).t(cbt).t(sel).t(pos).t(cu).t(sink).t(out).i("M", 2).i("heads", H)
        .i("dim", D).i("window", 3).i("ratio", 2).i("topk", 2).d("scale", 0.5).s("dtype", "f32")), RAD_OK);
    expect({ {{&wc, 24}, {&wc, 28}, {&wc, 16}, {&cc, 8}, {&cc, 0}}, {} });
    /* Window only (ratio 0): the compressed operands may be absent. */
    REQUIRE_EQ(run("attn_sparse_sink", A().t(q).t(wc).t(wbt).t(used).tnull().tnull().tnull().t(pos).t(cu).t(sink).t(out).i("M", 2).i("heads", H)
        .i("dim", D).i("window", 3).i("ratio", 0).i("topk", 0).d("scale", 0.5).s("dtype", "f32")), RAD_OK);
    /* A compressed entry wider than the cache's block is refused. */
    CHECK_EQ(run("attn_sparse_sink", A().t(q).t(wc).t(wbt).t(used).t(cc).t(cbt).t(sel).t(pos).t(cu).t(sink).t(out).i("M", 2).i("heads", H)
        .i("dim", D).i("window", 3).i("ratio", 4).i("topk", 2).d("scale", 0.5).s("dtype", "f32")), RAD_E_SHAPE);
}

/* index_score: row 0 (position 3, ratio 2) has passed entries 0 (block 1) and 1 (block 0) and
 * scores entry 2 -inf; row 1 (position 0) has passed none. */
TEST(index_score_gates_relu_dots_per_head_and_masks_the_future) {
    const int64_t H = 2, D = 4;
    T q(RAD_F32, {2, H * D}), w(RAD_F32, {2, H}), kc(RAD_F32, {3, 1, 2, D / 2});
    for (int64_t i = 0; i < 2 * H * D; ++i) q.set(i, std::sin(1.3f * (float)i));
    w.f({0.7f, -0.4f, 1.0f, 1.0f});
    for (int64_t i = 0; i < 3 * D; ++i) kc.set(i, std::cos(0.8f * (float)i + 0.2f));
    T bt(RAD_I32, {1, 3}); bt.n({1, 0, 2});
    T pos(RAD_I32, {2}); pos.n({3, 0});
    T cu(RAD_I32, {2}); cu.n({0, 2});
    T sc(RAD_F32, {2, 3});
    REQUIRE_EQ(run("index_score", A().t(q).t(w).t(kc).t(bt).t(pos).t(cu).t(sc).i("M", 2).i("heads", H).i("dim", D).i("ratio", 2)
        .i("width", 3).d("wscale", 0.5).s("dtype", "f32")), RAD_OK);
    const int64_t koff[2] = {4, 0};   /* entry 0 -> block 1, entry 1 -> block 0 */
    for (int j = 0; j < 2; ++j) {
        double e = 0;
        for (int64_t h = 0; h < H; ++h) {
            double dot = 0;
            for (int64_t d = 0; d < D; ++d) dot += (double)q.at(h * D + d) * kc.at(koff[j] + d);
            e += std::max(dot, 0.0) * (w.at(h) * 0.5);
        }
        CHECK(std::fabs(sc.at(j) - e) < 1e-5);
    }
    CHECK(std::isinf(sc.at(2)) && sc.at(2) < 0);
    for (int j = 0; j < 3; ++j) CHECK(std::isinf(sc.at(3 + j)) && sc.at(3 + j) < 0);
}

/* Block-scaled E4M3 cache entries (rad_kv_fp8.h): DeepSeek-V4.1's compressed latent (quant_roundtrip
 * fp4_e2m1 / e4m3 / 16) and index keys (fp4_e2m1 / ue8m0 / 32) stored by entry_store into an E4M3
 * cache give back every bf16 value bit for bit, and attn_sparse_sink / index_score over them are
 * the bf16 caches' bits. Blocks span magnitudes down to subnormal E4M3 scales, with all-zero and
 * negative-zero blocks. A block quant_roundtrip did not produce still packs (lossy). */
namespace kvf {
/* Values of blocks of `blk` with per-block magnitudes from 2^-14 to 2^4, some zero, some -0. */
void draw(T& x, int64_t n_rows, int64_t n, int64_t blk, uint32_t seed) {
    uint32_t s = seed;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (float)((s >> 8) & 0xffffff) / 16777216.0f; };
    for (int64_t r = 0; r < n_rows; ++r)
        for (int64_t b = 0; b < n / blk; ++b) {
            const int k = (int)(rnd() * 20.0f);
            const float amp = k == 0 ? 0.0f : std::ldexp(1.0f, k - 15);
            for (int64_t i = 0; i < blk; ++i) {
                float v = (rnd() * 2.0f - 1.0f) * amp;
                if (k <= 1 && (i & 1)) v = -0.0f;
                x.set(r * n + b * blk + i, v);
            }
        }
}
uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
}  // namespace kvf

TEST(fp8_cache_entries_give_the_bf16_caches_bits) {
    /* the packing: every quant_roundtrip block back bit for bit, the padding zero */
    for (int f : { (int)RAD_KVF_E4M3_E4M3_16, (int)RAD_KVF_E4M3_UE8M0_32 }) {
        const int64_t n = 512, ne = rad_kvf_bytes(f, n), rows = 64;
        CHECK_EQ(ne, f == RAD_KVF_E4M3_E4M3_16 ? 544 : 528);
        T x(RAD_BF16, {rows, n});
        kvf::draw(x, rows, n, rad_kvf_block(f), 7u + (uint32_t)f);
        for (const char* fmt : { "fp4_e2m1", "fp8_e4m3" }) {
            if (f == RAD_KVF_E4M3_E4M3_16 && !std::strcmp(fmt, "fp8_e4m3")) continue;
            T y(RAD_BF16, {rows, n});
            for (int64_t i = 0; i < rows * n; ++i) y.set(i, x.at(i));
            A q; q.t(y).i("M", rows).i("n", n).i("block", rad_kvf_block(f)).s("format", fmt)
                .s("scale", f == RAD_KVF_E4M3_E4M3_16 ? "e4m3" : "ue8m0").s("dtype", "bf16");
            REQUIRE_EQ(run("quant_roundtrip", q), RAD_OK);
            std::vector<float> row((size_t)n);
            std::vector<uint8_t> e((size_t)ne, 0xee);
            int bad = 0;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t i = 0; i < n; ++i) row[(size_t)i] = y.at(r * n + i);
                rad_kvf_pack(f, row.data(), n, e.data());
                for (int64_t i = 0; i < n; ++i)
                    bad += kvf::bits(rad_kvf_value(f, e.data(), n, i)) != kvf::bits(row[(size_t)i]);
                for (int64_t i = n + n / rad_kvf_block(f); i < ne; ++i) bad += e[(size_t)i] != 0;
            }
            CHECK_EQ(bad, 0);
        }
    }
    /* not quant_roundtrip output: packed by the rule, every value close */
    {
        float v[16];
        for (int i = 0; i < 16; ++i) v[i] = 0.1f + 0.01f * (float)i;
        uint8_t c[16];
        const uint8_t sb = rad_kvf_pack_block(RAD_KVF_E4M3_E4M3_16, v, c);
        for (int i = 0; i < 16; ++i) {
            const float d = rad_fp8e4m3_to_f32(c[i]) * rad_fp8e4m3_to_f32(sb);
            CHECK(std::fabs(d - v[i]) <= 0.07f * v[i]);
        }
    }

    /* entry_store, then attn_sparse_sink (latent, ratio 2) and index_score (keys, ratio 2) over
     * the bf16 and the E4M3 caches: the same bits. Entry e sits in block e. */
    const int64_t D = 512, DI = 128, H = 3, HI = 4, win = 4, ratio = 2, topk = 6, M = 5, NE = 12;
    T lat(RAD_BF16, {NE, D}), ik(RAD_BF16, {NE, DI});
    kvf::draw(lat, NE, D, 16, 11u);
    kvf::draw(ik, NE, DI, 32, 13u);
    {
        A q; q.t(lat).i("M", NE).i("n", D).i("block", 16).s("format", "fp4_e2m1").s("scale", "e4m3").s("dtype", "bf16");
        REQUIRE_EQ(run("quant_roundtrip", q), RAD_OK);
        REQUIRE_EQ(run("quant_roundtrip", A().t(ik).i("M", NE).i("n", DI).i("block", 32).s("format", "fp4_e2m1").s("scale", "ue8m0").s("dtype", "bf16")), RAD_OK);
    }
    const int64_t le = rad_kvf_bytes(RAD_KVF_E4M3_E4M3_16, D), ie = rad_kvf_bytes(RAD_KVF_E4M3_UE8M0_32, DI);
    T page(RAD_I32, {NE});
    for (int64_t e = 0; e < NE; ++e) st_int(RAD_I32, page.t.data, e, e);
    T cb(RAD_BF16, {NE, 1, ratio, D / ratio}), cf(RAD_F8E4M3, {NE, 1, ratio, le / ratio});
    T kb(RAD_BF16, {NE, 1, ratio, DI / ratio}), kf(RAD_F8E4M3, {NE, 1, ratio, ie / ratio});
    {
        REQUIRE_EQ(run("entry_store", A().t(lat).t(page).t(cb).i("M", NE).i("n", D).i("block_size", ratio).s("dtype", "bf16")), RAD_OK);
        REQUIRE_EQ(run("entry_store", A().t(lat).t(page).t(cf).i("M", NE).i("n", D).i("block_size", ratio).s("dtype", "bf16")
            .s("format", "e4m3_e4m3_16")), RAD_OK);
        REQUIRE_EQ(run("entry_store", A().t(ik).t(page).t(kb).i("M", NE).i("n", DI).i("block_size", ratio).s("dtype", "bf16")), RAD_OK);
        REQUIRE_EQ(run("entry_store", A().t(ik).t(page).t(kf).i("M", NE).i("n", DI).i("block_size", ratio).s("dtype", "bf16")
            .s("format", "e4m3_ue8m0_32")), RAD_OK);
        /* the wrong cache width is refused */
        CHECK_EQ(run("entry_store", A().t(lat).t(page).t(cb).i("M", NE).i("n", D).i("block_size", ratio).s("dtype", "bf16")
            .s("format", "e4m3_e4m3_16")), RAD_E_SHAPE);
    }
    int bad = 0;
    for (int64_t e = 0; e < NE; ++e) {
        for (int64_t d = 0; d < D; ++d)
            bad += kvf::bits(rad_kvf_value(RAD_KVF_E4M3_E4M3_16, (const uint8_t*)cf.t.data + e * le, D, d)) !=
                   kvf::bits(cb.at(e * D + d));
        for (int64_t d = 0; d < DI; ++d)
            bad += kvf::bits(rad_kvf_value(RAD_KVF_E4M3_UE8M0_32, (const uint8_t*)kf.t.data + e * ie, DI, d)) !=
                   kvf::bits(kb.at(e * DI + d));
    }
    CHECK_EQ(bad, 0);

    T q(RAD_BF16, {M, H * D}), wc(RAD_BF16, {4, 1, 4, D});
    kvf::draw(q, M, H * D, 64, 17u);
    kvf::draw(wc, 16, D, 64, 19u);
    T wbt(RAD_I32, {1, 4}); wbt.n({3, 2, 1, 0});
    T cbt(RAD_I32, {1, NE});
    for (int64_t e = 0; e < NE; ++e) st_int(RAD_I32, cbt.t.data, e, (e * 5) % NE);
    T sel(RAD_I32, {M, topk});
    for (int64_t i = 0; i < M * topk; ++i) st_int(RAD_I32, sel.t.data, i, (i * 7) % 9 == 8 ? -1 : (i * 7) % 9);
    T pos(RAD_I32, {M}); pos.n({8, 9, 10, 11, 12});
    T cu(RAD_I32, {2}); cu.n({0, M});
    T used(RAD_I32, {1}); used.n({13});
    T sink(RAD_F32, {H}); sink.f({0.3f, -0.5f, 1.0f});
    T ob(RAD_BF16, {M, H * D}), of(RAD_BF16, {M, H * D});
    auto attn = [&](T& cc, T& out, const char* lf) {
        A a; a.t(q).t(wc).t(wbt).t(used).t(cc).t(cbt).t(sel).t(pos).t(cu).t(sink).t(out).i("M", M).i("heads", H)
            .i("dim", D).i("window", win).i("ratio", ratio).i("topk", topk).d("scale", 0.0441941738)
            .s("dtype", "bf16");
        if (lf) a.s("latent_format", lf);
        return run("attn_sparse_sink", a);
    };
    REQUIRE_EQ(attn(cb, ob, nullptr), RAD_OK);
    REQUIRE_EQ(attn(cf, of, "e4m3_e4m3_16"), RAD_OK);
    CHECK(std::memcmp(ob.t.data, of.t.data, (size_t)(M * H * D * 2)) == 0);
    CHECK_EQ(attn(cb, of, "e4m3_e4m3_16"), RAD_E_SHAPE);     /* a bf16 cache under the fp8 format */
    CHECK_EQ(attn(cf, of, "fp4"), RAD_E_UNSUPPORTED);

    T iq(RAD_BF16, {M, HI * DI}), iw(RAD_BF16, {M, HI});
    kvf::draw(iq, M, HI * DI, 32, 23u);
    iw.f({0.5f, -1.0f, 2.0f, 0.25f, 1.0f, 1.0f, -0.5f, 0.75f, 0.1f, 0.2f, 0.3f, 0.4f,
          1.5f, -2.0f, 0.5f, 1.0f, 0.6f, 0.7f, 0.8f, 0.9f});
    T sb(RAD_F32, {M, NE}), sf(RAD_F32, {M, NE});
    auto score = [&](T& kc, T& sc, const char* kfmt) {
        A a; a.t(iq).t(iw).t(kc).t(cbt).t(pos).t(cu).t(sc).i("M", M).i("heads", HI).i("dim", DI)
            .i("ratio", ratio).i("width", NE).d("wscale", 0.125).s("dtype", "bf16");
        if (kfmt) a.s("key_format", kfmt);
        return run("index_score", a);
    };
    REQUIRE_EQ(score(kb, sb, nullptr), RAD_OK);
    REQUIRE_EQ(score(kf, sf, "e4m3_ue8m0_32"), RAD_OK);
    CHECK(std::memcmp(sb.t.data, sf.t.data, (size_t)(M * NE * 4)) == 0);
}

/* index_candidates: blocks of 8 over 20 positions. Row 0 (position 17, ratio 1) pins block 2 and
 * keeps the better of blocks 0 and 1; row 1 (position 3) pins block 0, and the -inf blocks it
 * could also pick stay out. keep is a bit a block: one word for 3 blocks. */
TEST(index_candidates_keeps_the_best_blocks_and_pins_the_newest) {
    const int64_t C = 20;
    T sc(RAD_F32, {2, C});
    for (int64_t j = 0; j < C; ++j) sc.set(j, j < 18 ? (j == 5 ? 5.0f : (j == 12 ? 7.0f : 0.0f)) : -INFINITY);
    for (int64_t j = 0; j < C; ++j) sc.set(C + j, j < 4 ? 1.0f : -INFINITY);
    T pos(RAD_I32, {2}); pos.n({17, 3});
    T keep(RAD_I32, {2, 1}); keep.n({-1, -1});
    A a; a.t(sc).t(pos).t(keep).i("M", 2).i("width", C).i("block", 8).i("topk_blocks", 2).i("ratio", 1);
    REQUIRE_EQ(run("index_candidates", a), RAD_OK);
    CHECK_EQ(keep.iat(0), 6);   /* blocks 1 and 2 */
    CHECK_EQ(keep.iat(1), 1);   /* block 0 */
    /* A mask as wide as the positions (a word a position) is refused. */
    T wide(RAD_I32, {2, C});
    CHECK_EQ(run("index_candidates", A().t(sc).t(pos).t(wide).i("M", 2).i("width", C).i("block", 8).i("topk_blocks", 2).i("ratio", 1)), RAD_E_SHAPE);
}

/* index_candidates over 70 blocks (three words): the kept blocks' bits, block 69's word padded
 * with zeros past it. Scores rise with the block, so the top 33 are blocks 37..69. */
TEST(index_candidates_packs_a_bit_a_block_across_words) {
    const int64_t block = 2, nb = 70, C = nb * block - 1;   /* a short last block */
    T sc(RAD_F32, {1, C});
    for (int64_t j = 0; j < C; ++j) sc.set(j, (float)(j / block));
    T pos(RAD_I32, {1}); pos.n({C - 1});
    T keep(RAD_I32, {1, 3}); keep.n({-1, -1, -1});
    REQUIRE_EQ(run("index_candidates", A().t(sc).t(pos).t(keep).i("M", 1).i("width", C).i("block", block).i("topk_blocks", 33)
        .i("ratio", 1)), RAD_OK);
    for (int64_t wd = 0; wd < 3; ++wd) {
        uint32_t e = 0;
        for (int64_t b = wd * 32; b < std::min<int64_t>(nb, wd * 32 + 32); ++b)
            if (b >= nb - 33) e |= 1u << (b % 32);
        CHECK_EQ((uint32_t)keep.iat(wd), e);
    }
}

/* index_topk: the passed positions only, inside keep, ties to the lower position, ascending, -1
 * padded. */
TEST(index_topk_selects_passed_positions_in_order) {
    T sc(RAD_F32, {3, 6});
    sc.f({1, 5, 3, 5, 2, 9,   1, 5, 3, 5, 2, 9,   4, 4, 4, 4, 4, 4});
    T pos(RAD_I32, {3}); pos.n({9, 9, 7});
    T sel(RAD_I32, {3, 3});
    REQUIRE_EQ(run("index_topk", A().t(sc).tnull().t(pos).t(sel).i("M", 3).i("width", 6).i("topk", 3).i("ratio", 2)), RAD_OK);
    const int64_t e0[9] = {1, 2, 3,  1, 2, 3,  0, 1, 2};
    for (int i = 0; i < 9; ++i) CHECK_EQ(sel.iat(i), e0[i]);
    /* keep as index_candidates writes it, blocks of 1: positions {0,1,3,4,5}, all, {3}. */
    T keep(RAD_I32, {3, 1}); keep.n({0x3b, 0x3f, 0x08});
    T pos2(RAD_I32, {3}); pos2.n({9, 2, 7});
    REQUIRE_EQ(run("index_topk", A().t(sc).t(keep).t(pos2).t(sel).i("M", 3).i("width", 6).i("topk", 3).i("ratio", 2).i("block", 1)), RAD_OK);
    const int64_t e1[9] = {1, 3, 4,  0, -1, -1,  3, -1, -1};
    for (int i = 0; i < 9; ++i) CHECK_EQ(sel.iat(i), e1[i]);
    /* Blocks of 2 at the first positions: row 0 keeps blocks 0 and 2 (positions 0, 1, 4; 5 is not
     * passed), row 1 block 1, row 2 none. */
    T keep2(RAD_I32, {3, 1}); keep2.n({0x5, 0x2, 0x0});
    REQUIRE_EQ(run("index_topk", A().t(sc).t(keep2).t(pos).t(sel).i("M", 3).i("width", 6).i("topk", 3).i("ratio", 2).i("block", 2)), RAD_OK);
    const int64_t e2[9] = {0, 1, 4,  2, 3, -1,  -1, -1, -1};
    for (int i = 0; i < 9; ++i) CHECK_EQ(sel.iat(i), e2[i]);
    /* keep without block is refused. */
    CHECK_EQ(run("index_topk", A().t(sc).t(keep2).t(pos).t(sel).i("M", 3).i("width", 6).i("topk", 3).i("ratio", 2)), RAD_E_SHAPE);
}

/* index_score's runs (row_part): five rows of two sequences scored in runs of two rows into one
 * two-row plane are the unsplit op's rows bit for bit; the run past the step's fifth row scores
 * -inf there. */
TEST(index_score_runs_are_the_unsplit_rows) {
    const int64_t H = 2, D = 4, M = 5, C = 4, R = 2;
    T q(RAD_BF16, {M, H * D}), w(RAD_BF16, {M, H}), kc(RAD_BF16, {4, 1, 2, D / 2});
    for (int64_t i = 0; i < M * H * D; ++i) q.set(i, std::sin(1.3f * (float)i));
    for (int64_t i = 0; i < M * H; ++i) w.set(i, std::cos(0.9f * (float)i));
    for (int64_t i = 0; i < 4 * D; ++i) kc.set(i, std::cos(0.8f * (float)i + 0.2f));
    T bt(RAD_I32, {2, 2}); bt.n({1, 0,  3, 2});
    T pos(RAD_I32, {M}); pos.n({5, 6, 7, 1, 2});   /* sequence 0 rows 0-2, sequence 1 rows 3-4 */
    T cu(RAD_I32, {3}); cu.n({0, 3, 5});
    T whole(RAD_F32, {M, C});
    A a; a.t(q).t(w).t(kc).t(bt).t(pos).t(cu).t(whole).i("M", M).i("heads", H).i("dim", D)
        .i("ratio", 2).i("width", C).d("wscale", 0.5).s("dtype", "bf16");
    REQUIRE_EQ(run("index_score", a), RAD_OK);
    for (int64_t p = 0; p < 3; ++p) {
        T part(RAD_F32, {R, C});
        REQUIRE_EQ(run("index_score", A().t(q).t(w).t(kc).t(bt).t(pos).t(cu).t(part).i("M", R).i("heads", H).i("dim", D)
            .i("ratio", 2).i("width", C).d("wscale", 0.5).s("dtype", "bf16").i("row_part", p)), RAD_OK);
        for (int64_t i = 0; i < R; ++i)
            for (int64_t j = 0; j < C; ++j) {
                const float got = part.at(i * C + j);
                if (p * R + i < M) {
                    const float want = whole.at((p * R + i) * C + j);
                    CHECK(std::memcmp(&got, &want, 4) == 0);
                } else {
                    CHECK(std::isinf(got) && got < 0);
                }
            }
    }
    /* Without row_part the plane must hold the step's rows. */
    T short_(RAD_F32, {R, C});
    CHECK_EQ(run("index_score", A().t(q).t(w).t(kc).t(bt).t(pos).t(cu).t(short_).i("M", R).i("heads", H).i("dim", D)
        .i("ratio", 2).i("width", C).d("wscale", 0.5).s("dtype", "bf16")), RAD_E_SHAPE);
}

/* entry_store writes whole blocks at their pages and skips a negative page. */
TEST(entry_store_writes_one_entry_a_block) {
    T x(RAD_F32, {3, 4}); x.f({1, 2, 3, 4,  5, 6, 7, 8,  9, 10, 11, 12});
    T page(RAD_I32, {3}); page.n({2, -1, 0});
    T cache(RAD_F32, {3, 1, 2, 2}); cache.f({0, 0, 0, 0,  -1, -1, -1, -1,  0, 0, 0, 0});
    A a; a.t(x).t(page).t(cache).i("M", 3).i("n", 4).i("block_size", 2).s("dtype", "f32");
    REQUIRE_EQ(run("entry_store", a), RAD_OK);
    const float e[12] = {9, 10, 11, 12,  -1, -1, -1, -1,  1, 2, 3, 4};
    for (int i = 0; i < 12; ++i) CHECK_EQ(cache.at(i), e[i]);
}

/* token_map: ids through a table, -1 outside it. stream_gate_add against Engram.forward worked in
 * double: each stream's own normalized dot gates the shared value row. */
TEST(token_map_and_stream_gate_add) {
    T ids(RAD_I32, {4}); ids.n({0, 3, 7, 2});
    T tab(RAD_I32, {5}); tab.n({10, 11, 2, 2, 14});
    T y(RAD_I32, {4});
    A a; a.t(ids).t(tab).t(y).i("M", 4).i("n_vocab", 5);
    REQUIRE_EQ(run("token_map", a), RAD_OK);
    const int64_t e[4] = {10, 2, -1, 2};
    for (int i = 0; i < 4; ++i) CHECK_EQ(y.iat(i), e[i]);

    const int64_t M = 2, n = 6, hc = 3;
    T h(RAD_F32, {M, hc * n}), k(RAD_F32, {M, hc * n}), v(RAD_F32, {M, n}), w(RAD_F32, {hc * n});
    T out(RAD_F32, {M, hc * n});
    for (int64_t i = 0; i < M * hc * n; ++i) { h.set(i, std::sin(0.9f * (float)i)); k.set(i, std::cos(0.4f * (float)i)); }
    for (int64_t i = 0; i < M * n; ++i) v.set(i, 0.1f * (float)i - 0.3f);
    for (int64_t i = 0; i < hc * n; ++i) w.set(i, 0.5f + 0.05f * (float)i);
    REQUIRE_EQ(run("stream_gate_add", A().t(h).t(k).t(v).t(w).t(out).i("M", M).i("n", n).i("hc", hc).d("eps", 1e-20).d("gate_eps", 1e-6)
        .s("dtype", "f32")), RAD_OK);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t s = 0; s < hc; ++s) {
            double sh = 0, sk = 0, dot = 0;
            for (int64_t i = 0; i < n; ++i) {
                const double hv = h.at(m * hc * n + s * n + i), kv = k.at(m * hc * n + s * n + i);
                sh += hv * hv; sk += kv * kv; dot += hv * w.at(s * n + i) * kv;
            }
            dot *= 1.0 / std::sqrt(sh / n + 1e-20) / std::sqrt(sk / n + 1e-20) / std::sqrt((double)n);
            const double gate = 1.0 / (1.0 + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6)), dot)));
            for (int64_t i = 0; i < n; ++i)
                CHECK(std::fabs(out.at(m * hc * n + s * n + i) -
                                (h.at(m * hc * n + s * n + i) + gate * v.at(m * n + i))) < 1e-5);
        }
}

/* gemm_nt_ggml over native blocks of every type it reads: each weight row dequantised as
 * llama.cpp's dequantize_row_<type> does, dotted in f32 in index order, so the product equals a
 * dot over those dequantised values bit for bit -- and the logical f32 form of the same weight
 * gives the same bits. Random blocks, each f16 super-scale set finite. */
TEST(gemm_nt_ggml_reads_native_blocks_as_llama_cpp_dequantises) {
    struct Ty { const char* name; uint32_t type; std::vector<size_t> f16_at; };
    const Ty types[] = {
        { "q8_0",    8,  { offsetof(lq::ggml::block_q8_0, d) } },
        { "q5_K",    13, { offsetof(lq::ggml::block_q5_K, d), offsetof(lq::ggml::block_q5_K, dmin) } },
        { "q6_K",    14, { offsetof(lq::ggml::block_q6_K, d) } },
        { "iq4_nl",  20, { offsetof(lq::ggml::block_iq4_nl, d) } },
        { "iq2_xxs", 16, { offsetof(lq::ggml::block_iq2_xxs, d) } },
        { "iq1_s",   19, { offsetof(lq::ggml::block_iq1_s, d) } },
        { "iq3_xxs", 18, { offsetof(lq::ggml::block_iq3_xxs, d) } },
    };
    uint64_t seed = 0x2545F4914F6CDD1Dull;
    auto rnd = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; };
    for (const Ty& ty : types) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(ty.type);
        REQUIRE(k != nullptr);
        const int64_t M = 3, N = 4, K = 2 * k->block, nb = K / k->block;
        const int64_t rb = nb * (int64_t)k->block_bytes;
        std::vector<uint8_t> blocks((size_t)(N * rb));
        for (uint8_t& b : blocks) b = (uint8_t)rnd();
        for (int64_t i = 0; i < N * nb; ++i)
            for (size_t off : ty.f16_at) {
                const uint16_t h = (uint16_t)((rnd() & 0x8000u) | ((8u + rnd() % 8u) << 10) | (rnd() & 0x3FFu));
                std::memcpy(blocks.data() + i * (int64_t)k->block_bytes + off, &h, 2);
            }
        T w(RAD_U8, {N, rb}); w.raw(blocks);
        T wl(RAD_F32, {N, K});
        std::vector<float> deq((size_t)(N * K));
        for (int64_t n = 0; n < N; ++n) lq::ggml::dequant_of(ty.type)(blocks.data() + n * rb, deq.data() + n * K, K);
        for (int64_t i = 0; i < N * K; ++i) wl.set(i, deq[(size_t)i]);
        T x(RAD_F32, {M, K});
        for (int64_t i = 0; i < M * K; ++i) x.set(i, std::sin(0.37f * (float)i + 0.1f));
        T y(RAD_F32, {M, N}), yl(RAD_F32, {M, N});
        A a; a.t(x).t(w).t(y).i("M", M).i("N", N).i("K", K).s("type", ty.name).s("dtype", "f32");
        REQUIRE_EQ(run("gemm_nt_ggml", a), RAD_OK);
        REQUIRE_EQ(run("gemm_nt_ggml", A().t(x).t(wl).t(yl).i("M", M).i("N", N).i("K", K).s("type", ty.name).s("dtype", "f32")), RAD_OK);
        /* the engine's form: the relayouted bytes at the declared shape [N, K] (core/runtime/ctx.cpp) */
        T we(RAD_U8, {N, rb}); we.raw(blocks);              /* the stored bytes ... */
        we.t.shape[1] = K;                                   /* ... at the declared shape */
        we.t.stride[0] = K;
        T ye(RAD_F32, {M, N});
        REQUIRE_EQ(run("gemm_nt_ggml", A().t(x).t(we).t(ye).i("M", M).i("N", N).i("K", K).s("type", ty.name).s("dtype", "f32")), RAD_OK);
        for (int64_t i = 0; i < M * N; ++i) CHECK_EQ(ye.at(i), y.at(i));
        for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int64_t i = 0; i < K; ++i) acc += x.at(m * K + i) * deq[(size_t)(n * K + i)];
                CHECK_EQ(y.at(m * N + n), acc);
                CHECK_EQ(yl.at(m * N + n), acc);
            }
        /* a K that is not whole blocks is refused */
        A c; c.t(x).t(w).t(y).i("M", M).i("N", N).i("K", K - 1).s("type", ty.name).s("dtype", "f32");
        CHECK(run("gemm_nt_ggml", c) < 0);
    }
}

/* moe_gemm_ggml over native blocks of every type it reads: real routing from moe_scatter (one slot
 * then dropped), both activation orders, and the float logical form. Each live row must equal the
 * f32 index-order dot of its activation row with its expert's dequantised weight row, bit for bit;
 * a dropped row is zeros. */
TEST(moe_gemm_ggml_routes_rows_to_native_block_experts) {
    struct Ty { const char* name; uint32_t type; std::vector<size_t> f16_at; };
    const Ty types[] = {
        { "q8_0",    8,  { offsetof(lq::ggml::block_q8_0, d) } },
        { "q6_K",    14, { offsetof(lq::ggml::block_q6_K, d) } },
        { "iq2_xxs", 16, { offsetof(lq::ggml::block_iq2_xxs, d) } },
        { "iq1_s",   19, { offsetof(lq::ggml::block_iq1_s, d) } },
        { "iq3_xxs", 18, { offsetof(lq::ggml::block_iq3_xxs, d) } },
    };
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; };
    const int64_t M = 3, TK = 2, NE = 3, NR = M * TK;
    /* token 0 -> experts 2, 0; token 1 -> 0, 1; token 2 -> 2, 1 */
    T ids(RAD_I32, {M, TK}); ids.n({2, 0, 0, 1, 2, 1});
    T sorted(RAD_I32, {NR}), off(RAD_I32, {NE + 1}), cnt(RAD_I32, {NE});
    REQUIRE_EQ(run("moe_scatter", A().t(ids).t(sorted).t(off).t(cnt).i("M", M).i("n_expert", NE).i("top_k", TK)), RAD_OK);
    const int64_t dropped = 3;                       /* a sorted position whose slot is dropped */
    st_int(sorted.t.dtype, sorted.t.data, dropped, -1);
    for (const Ty& ty : types) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(ty.type);
        REQUIRE(k != nullptr);
        const int64_t N = 4, K = 2 * k->block, nb = K / k->block;
        const int64_t rb = nb * (int64_t)k->block_bytes;
        std::vector<uint8_t> blocks((size_t)(NE * N * rb));
        for (uint8_t& b : blocks) b = (uint8_t)rnd();
        for (int64_t i = 0; i < NE * N * nb; ++i)
            for (size_t o : ty.f16_at) {
                const uint16_t h = (uint16_t)((rnd() & 0x8000u) | ((8u + rnd() % 8u) << 10) | (rnd() & 0x3FFu));
                std::memcpy(blocks.data() + i * (int64_t)k->block_bytes + o, &h, 2);
            }
        T w(RAD_U8, {NE, N, rb}); w.raw(blocks);
        std::vector<float> deq((size_t)(NE * N * K));
        for (int64_t r = 0; r < NE * N; ++r)
            lq::ggml::dequant_of(ty.type)(blocks.data() + r * rb, deq.data() + r * K, K);
        T wl(RAD_F32, {NE, N, K});
        for (int64_t i = 0; i < NE * N * K; ++i) wl.set(i, deq[(size_t)i]);
        for (const char* order : { "token", "sorted" }) {
            const bool srt = !std::strcmp(order, "sorted");
            const int64_t AR = srt ? NR : M;
            T x(RAD_F32, {AR, K});
            for (int64_t i = 0; i < AR * K; ++i) x.set(i, std::sin(0.29f * (float)i + 0.3f));
            T y(RAD_F32, {NR, N}), yl(RAD_F32, {NR, N});
            for (int64_t i = 0; i < NR * N; ++i) { y.set(i, 7.0f); yl.set(i, 7.0f); }  /* stale bytes */
            A a; a.t(x).t(w).t(sorted).t(off).t(y).i("M", M).i("N", N).i("K", K).i("n_expert", NE)
                 .i("top_k", TK).s("a_order", order).s("type", ty.name).s("dtype", "f32");
            REQUIRE_EQ(run("moe_gemm_ggml", a), RAD_OK);
            REQUIRE_EQ(run("moe_gemm_ggml", A().t(x).t(wl).t(sorted).t(off).t(yl).i("M", M).i("N", N).i("K", K).i("n_expert", NE)
                 .i("top_k", TK).s("a_order", order).s("type", ty.name).s("dtype", "f32")), RAD_OK);
            /* the engine's form: a WEIGHT TABLE (leading stride 0, one pointer an expert) whose
             * entries are relayouted bytes at the declared shape [N, K] */
            std::vector<void*> ptrs((size_t)NE);
            for (int64_t e = 0; e < NE; ++e) ptrs[(size_t)e] = blocks.data() + e * N * rb;
            T tab(RAD_U8, {NE, N, K});
            tab.t.data = ptrs.data();
            tab.t.stride[0] = 0;
            T yt(RAD_F32, {NR, N});
            REQUIRE_EQ(run("moe_gemm_ggml", A().t(x).t(tab).t(sorted).t(off).t(yt).i("M", M).i("N", N).i("K", K).i("n_expert", NE)
                  .i("top_k", TK).s("a_order", order).s("type", ty.name).s("dtype", "f32")), RAD_OK);
            for (int64_t i = 0; i < NR * N; ++i) CHECK_EQ(yt.at(i), y.at(i));
            for (int64_t i = 0; i < NR; ++i) {
                const int64_t flat = sorted.iat(i);
                int64_t e = 0;
                while (e + 1 < NE && off.iat(e + 1) <= i) ++e;
                const int64_t row = srt ? i : flat / TK;
                for (int64_t n = 0; n < N; ++n) {
                    float want = 0.0f;
                    if (flat >= 0)
                        for (int64_t c = 0; c < K; ++c) want += x.at(row * K + c) * deq[(size_t)((e * N + n) * K + c)];
                    CHECK_EQ(y.at(i * N + n), want);
                    CHECK_EQ(yl.at(i * N + n), want);
                }
            }
        }
        /* a K that is not whole blocks, or a table narrower than N, is refused */
        T x(RAD_F32, {M, K}), y(RAD_F32, {NR, N});
        A c; c.t(x).t(w).t(sorted).t(off).t(y).i("M", M).i("N", N).i("K", K - 1).i("n_expert", NE)
             .i("top_k", TK).s("a_order", "token").s("type", ty.name).s("dtype", "f32");
        CHECK(run("moe_gemm_ggml", c) < 0);
        T y5(RAD_F32, {NR, N + 1});
        A d; d.t(x).t(w).t(sorted).t(off).t(y5).i("M", M).i("N", N + 1).i("K", K).i("n_expert", NE)
             .i("top_k", TK).s("a_order", "token").s("type", ty.name).s("dtype", "f32");
        CHECK(run("moe_gemm_ggml", d) < 0);
    }
}

/* The vocabulary ops over native blocks, in the engine's form (relayouted bytes at the declared
 * shape): logits_gemm_ggml equals gemm_nt_ggml over the same head bit for bit (f32 logits), and
 * embed_lookup_ggml writes each id's dequantised row times `mult`, zeros for padding and for ids
 * outside a vocab-parallel slice, and refuses an id past a whole vocabulary. */
TEST(vocab_ggml_ops_read_native_blocks) {
    const uint32_t type = 14;                                  /* q6_K */
    const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(type);
    REQUIRE(k != nullptr);
    uint64_t seed = 0x51AB7E5u;
    auto rnd = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; };
    const int64_t V = 6, E = k->block, M = 4, rb = (int64_t)k->block_bytes;
    std::vector<uint8_t> blocks((size_t)(V * rb));
    for (uint8_t& b : blocks) b = (uint8_t)rnd();
    for (int64_t r = 0; r < V; ++r) {
        const uint16_t h = (uint16_t)((rnd() & 0x8000u) | ((8u + rnd() % 8u) << 10) | (rnd() & 0x3FFu));
        std::memcpy(blocks.data() + r * rb + offsetof(lq::ggml::block_q6_K, d), &h, 2);
    }
    std::vector<float> deq((size_t)(V * E));
    for (int64_t r = 0; r < V; ++r) lq::ggml::dequant_of(type)(blocks.data() + r * rb, deq.data() + r * E, E);
    T w(RAD_U8, {V, rb}); w.raw(blocks); w.t.shape[1] = E; w.t.stride[0] = E;
    T x(RAD_F32, {M, E});
    for (int64_t i = 0; i < M * E; ++i) x.set(i, std::cos(0.13f * (float)i));
    T lg(RAD_F32, {M, V}), y(RAD_F32, {M, V});
    A a; a.t(x).t(w).t(lg).i("M", M).i("n_vocab", V).i("n_embd", E).s("type", "q6_K").s("dtype", "f32");
    REQUIRE_EQ(run("logits_gemm_ggml", a), RAD_OK);
    REQUIRE_EQ(run("gemm_nt_ggml", A().t(x).t(w).t(y).i("M", M).i("N", V).i("K", E).s("type", "q6_K").s("dtype", "f32")), RAD_OK);
    for (int64_t i = 0; i < M * V; ++i) CHECK_EQ(lg.at(i), y.at(i));
    /* the gather: ids 4, -1 (padding), 0, 5 on the whole vocabulary, mult 0.5 */
    T tok(RAD_I32, {M}); tok.n({4, -1, 0, 5});
    T e(RAD_F32, {M, E});
    REQUIRE_EQ(run("embed_lookup_ggml", A().t(tok).t(w).t(e).i("M", M).i("n_embd", E).i("n_vocab", V).s("type", "q6_K").s("dtype", "f32").d("mult", 0.5)), RAD_OK);
    const int64_t ids[] = {4, -1, 0, 5};
    for (int64_t m = 0; m < M; ++m)
        for (int64_t i = 0; i < E; ++i)
            CHECK_EQ(e.at(m * E + i), ids[m] < 0 ? 0.0f : deq[(size_t)(ids[m] * E + i)] * 0.5f);
    /* a slice [3, 6) of a larger vocabulary: id 4 is its row 1, ids 0 and -1 zeros */
    T e2(RAD_F32, {M, E});
    A c; c.t(tok).t(w).t(e2).i("M", M).i("n_embd", E).i("n_vocab", 3).i("vocab_offset", 3)
           .s("type", "q6_K").s("dtype", "f32");
    REQUIRE_EQ(run("embed_lookup_ggml", c, 0, 2), RAD_OK);
    for (int64_t i = 0; i < E; ++i) {
        CHECK_EQ(e2.at(0 * E + i), deq[(size_t)(1 * E + i)]);
        CHECK_EQ(e2.at(1 * E + i), 0.0f);
        CHECK_EQ(e2.at(2 * E + i), 0.0f);
        CHECK_EQ(e2.at(3 * E + i), deq[(size_t)(2 * E + i)]);
    }
    /* an id past a whole vocabulary fails */
    T bad(RAD_I32, {M}); bad.n({0, 1, 6, 2});
    A d; d.t(bad).t(w).t(e).i("M", M).i("n_embd", E).i("n_vocab", V).s("type", "q6_K").s("dtype", "f32");
    CHECK(run("embed_lookup_ggml", d) < 0);
}

/* embed_lookup_planes over the planes libquant imports a GGUF table as (llama.cpp's blocks
 * unpacked: IQ4_NL's u4 codes into a 16-entry table with an f16 scale per 32, Q8_0's i8 codes and
 * Q4_0's i4 codes with no table) gathers each id's row equal to llama.cpp's dequantize_row_<type>
 * of the same blocks, bit for bit; padding and an id past the vocabulary as embed_lookup. */
TEST(embed_lookup_planes_gathers_imported_ggml_tables_in_place) {
    uint64_t seed = 0xE16A11u;
    auto rnd = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; };
    int ran = 0;
    for (uint32_t type : { 20u /* iq4_nl */, 8u /* q8_0 */, 2u /* q4_0: skipped while it has no native reader */ }) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(type);
        if (!k || !lq::ggml::dequant_of(type)) continue;
        ++ran;
        const RadEncoding e = lq::ggml::encoding_of(k->type);
        const int64_t V = 5, E = 2 * k->block, nb = E / k->block, rb = nb * (int64_t)k->block_bytes;
        std::vector<uint8_t> blocks((size_t)(V * rb));
        for (uint8_t& b : blocks) b = (uint8_t)rnd();
        for (int64_t i = 0; i < V * nb; ++i) {      /* every type here has its f16 d first */
            const uint16_t h = (uint16_t)((rnd() & 0x8000u) | ((8u + rnd() % 8u) << 10) | (rnd() & 0x3FFu));
            std::memcpy(blocks.data() + i * (int64_t)k->block_bytes, &h, 2);
        }
        /* the planes, as the import writes them */
        std::vector<std::vector<uint8_t>> planes((size_t)e.n_planes);
        std::vector<int64_t> prb((size_t)e.n_planes, 0);
        for (int i = 0; i < e.n_planes; ++i) {
            const RadEncPlane& pl = e.plane[i];
            int64_t pr = 0, pc = 0;
            if (pl.kind == RAD_PLANE_TABLE) { pr = pl.extent[0]; pc = pl.extent[1]; }
            else rad_enc_plane_dims(&pl, V, E, &pr, &pc);
            prb[(size_t)i] = rad_enc_row_bytes(pl.dtype, pc);
            planes[(size_t)i].assign((size_t)(pr * prb[(size_t)i] + 8), 0);
        }
        std::vector<uint8_t*> row((size_t)e.n_planes);
        for (int64_t r = 0; r < V; ++r) {
            for (int i = 0; i < e.n_planes; ++i)
                row[(size_t)i] = e.plane[i].kind == RAD_PLANE_TABLE ? nullptr
                                                                    : planes[(size_t)i].data() + r * prb[(size_t)i];
            k->unpack(blocks.data() + r * rb, nb, row.data());
        }
        std::vector<void*> all((size_t)e.n_planes);
        for (int i = 0; i < e.n_planes; ++i) all[(size_t)i] = planes[(size_t)i].data();
        lq::ggml::write_shared(k->type, e, all.data());
        const int ic = rad_enc_find(&e, "codes"), is = rad_enc_find(&e, "scale"), it = rad_enc_find(&e, "table");
        REQUIRE(ic >= 0 && is >= 0);
        const int64_t G = e.plane[is].block[1];
        T codes(e.plane[ic].dtype, {V, E}); codes.raw(planes[(size_t)ic]);
        T scale(e.plane[is].dtype, {V, E / G}); scale.raw(planes[(size_t)is]);
        std::vector<float> deq((size_t)(V * E));
        for (int64_t r = 0; r < V; ++r) lq::ggml::dequant_of(type)(blocks.data() + r * rb, deq.data() + r * E, E);
        T tok(RAD_I32, {4}); tok.n({3, -1, 0, 4});
        T x(RAD_F32, {4, E});
        A a; a.t(tok).t(codes).t(scale);
        T table(it >= 0 ? e.plane[it].dtype : RAD_I8, {1, it >= 0 ? e.plane[it].extent[1] : 1});
        if (it >= 0) { table.raw(planes[(size_t)it]); a.t(table); } else a.tnull();
        a.t(x).i("M", 4).i("n_embd", E).i("n_vocab", V).i("group", G).s("dtype", "f32");
        REQUIRE_EQ(run("embed_lookup_planes", a), RAD_OK);
        const int64_t ids[] = {3, -1, 0, 4};
        for (int64_t m = 0; m < 4; ++m)
            for (int64_t i = 0; i < E; ++i)
                CHECK_EQ(x.at(m * E + i), ids[m] < 0 ? 0.0f : deq[(size_t)(ids[m] * E + i)]);
        T bad(RAD_I32, {4}); bad.n({0, 5, 1, 2});
        A b; b.t(bad).t(codes).t(scale);
        if (it >= 0) b.t(table); else b.tnull();
        b.t(x).i("M", 4).i("n_embd", E).i("n_vocab", V).i("group", G).s("dtype", "f32");
        CHECK(run("embed_lookup_planes", b) < 0);
    }
    CHECK(ran >= 2);
}

/* embed_lookup_planes over E4M3 codes with an e8m0 scale per 32, the Engram table as
 * DeepSeek-V4.1-Flash-1214 ships it, gathers the bytes embed_lookup gathers from the same table
 * cast to bf16 at conversion (code times scale in f32, rounded once to nearest even). Every code
 * but the two NaNs appears, under scales from 2^-127 (subnormal products) to 2^7; padding and the
 * last row as embed_lookup. A table beside E4M3 codes is refused. */
TEST(embed_lookup_planes_reads_e4m3_codes_as_their_bf16_cast) {
    const int64_t V = 64, E = 256, G = 32, M = 6;
    std::vector<uint8_t> cb((size_t)(V * E)), sb((size_t)(V * E / G)), wb((size_t)(V * E * 2));
    for (int64_t i = 0; i < V * E; ++i) {
        uint8_t c = (uint8_t)(i * 167 + i / 256);
        if ((c & 0x7F) == 0x7F) c ^= 1;
        cb[(size_t)i] = c;
    }
    for (int64_t i = 0; i < V * E / G; ++i) sb[(size_t)i] = (uint8_t)((i * 7) % 135);
    for (int64_t i = 0; i < V * E; ++i) {
        const uint16_t h = rad_f32_to_bf16(rad_fp8e4m3_to_f32(cb[(size_t)i]) *
                                           rad_e8m0_to_f32(sb[(size_t)(i / G)]));
        std::memcpy(&wb[(size_t)(2 * i)], &h, 2);
    }
    T codes(RAD_F8E4M3, {V, E}); codes.raw(cb);
    T scale(RAD_E8M0, {V, E / G}); scale.raw(sb);
    T wte(RAD_BF16, {V, E}); wte.raw(wb);
    T tok(RAD_I32, {M}); tok.n({5, -1, 63, 0, 17, 40});
    T x(RAD_BF16, {M, E}), y(RAD_BF16, {M, E});
    REQUIRE_EQ(run("embed_lookup", A().t(tok).t(wte).t(x).i("M", M).i("n_embd", E)
                                      .i("n_vocab", V).s("dtype", "bf16")), RAD_OK);
    REQUIRE_EQ(run("embed_lookup_planes", A().t(tok).t(codes).t(scale).tnull().t(y).i("M", M)
                                             .i("n_embd", E).i("n_vocab", V).i("group", G)
                                             .s("dtype", "bf16")), RAD_OK);
    CHECK(x.mem == y.mem);
    int64_t nz = 0;
    for (int64_t i = 0; i < M * E; ++i) nz += y.at(i) != 0.0f;
    CHECK(nz > M * E / 2);
    T tab(RAD_F32, {1, 256});
    CHECK_EQ(run("embed_lookup_planes", A().t(tok).t(codes).t(scale).t(tab).t(y).i("M", M)
                                            .i("n_embd", E).i("n_vocab", V).i("group", G)
                                            .s("dtype", "bf16")), RAD_E_DTYPE);
}

TEST(manifold_sinkhorn_first_pass_and_epsilon_are_distinct) {
    T h(RAD_F32, {1, 2}); h.f({1, 3});
    T fn(RAD_F32, {8, 2}), scale(RAD_F32, {3}); scale.f({1, 1, 1});
    T base(RAD_F32, {8}); base.f({0, 0, 0, 0, std::log(3.0f), 0, 0, 0});
    T x(RAD_F32, {1, 1}), post(RAD_F32, {1, 2}), comb(RAD_F32, {1, 4});
    A a; a.t(h).t(fn).t(scale).t(base).t(x).t(post).t(comb)
        .i("M", 1).i("n", 1).i("hc", 2).i("iterations", 1)
        .d("eps", 1e-5).d("hc_eps", 0).s("dtype", "f32");
    REQUIRE_EQ(run("mhc_pre", a), RAD_OK);
    const float first[] = {0.6f, 1.0f / 3, 0.4f, 2.0f / 3};
    for (int i = 0; i < 4; ++i) CHECK_NEAR(comb.at(i), first[i], 1e-6);
    a.ps[3].ival = 20;
    REQUIRE_EQ(run("mhc_pre", a), RAD_OK);
    CHECK_NEAR(comb.at(0), 0.633974596f, 1e-6);
    CHECK_NEAR(comb.at(1), 0.366025404f, 1e-6);
    /* Uniform logits: first pass is (.5 + .25) / (1.5 + .25) = 3/7. */
    base.f({0, 0, 0, 0, 0, 0, 0, 0});
    a.ps[3].ival = 1;
    a.ps[5].dval = 0.25;
    REQUIRE_EQ(run("mhc_pre", a), RAD_OK);
    CHECK_EQ(x.at(0), 3.0f);
    for (int i = 0; i < 4; ++i) CHECK_NEAR(comb.at(i), 3.0f / 7, 1e-6);
}

/* ERNIE-5.5's learned output contraction (hc_head), on paper. The residual row has unit RMS, so
 * the two eps placements part by a whole factor at eps 1: 1 / (sqrt(1) + 1) = 1/2 with eps
 * outside the root (the default: SGLang ernie55.py's fused_hc_head(eps_outside_sqrt=True), the
 * Megatron-Bridge training contract's mhc_norm_eps_inside_sqrt=False), 1 / sqrt(1 + 1) inside it
 * (upstream vLLM's DeepSeek-V4 hc_head). Stream 0's gate comes from its base alone (sigmoid(ln 3)
 * = 3/4), stream 1's from its projection, the RMS factor and its scale: sigmoid(2 ln 3 * inv * 2),
 * 9/10 at inv 1/2. hc_eps is added to both gates. */
TEST(manifold_head_contracts_streams_with_eps_outside_the_root) {
    const float l3 = std::log(3.0f);
    T h(RAD_F32, {1, 4}); h.f({1, 1, -1, 1});
    T fn(RAD_F32, {2, 4}); fn.f({0, 0, 0, 0, 0, 0, -2 * l3, 0});
    T scale(RAD_F32, {2}); scale.f({1, 2});
    T base(RAD_F32, {2}); base.f({l3, 0});
    T x(RAD_F32, {1, 2});
    A a; a.t(h).t(fn).t(scale).t(base).t(x)
        .i("M", 1).i("n", 2).i("hc", 2).d("eps", 1).d("hc_eps", 0).s("dtype", "f32");
    /* Without the key: eps outside. */
    REQUIRE_EQ(run("mhc_head", a), RAD_OK);
    CHECK_NEAR(x.at(0), 0.75f - 0.9f, 1e-6);
    CHECK_NEAR(x.at(1), 0.75f + 0.9f, 1e-6);
    const float out0 = x.at(0);
    A o; o.t(h).t(fn).t(scale).t(base).t(x)
        .i("M", 1).i("n", 2).i("hc", 2).d("eps", 1).d("hc_eps", 0).i("eps_outside", 1)
        .s("dtype", "f32");
    REQUIRE_EQ(run("mhc_head", o), RAD_OK);
    CHECK_EQ(x.at(0), out0);
    /* eps_outside 0: rsqrt(mean + eps). */
    o.ps[5].ival = 0;
    REQUIRE_EQ(run("mhc_head", o), RAD_OK);
    const float p1 = 1.0f / (1.0f + std::exp(-2.0f * l3 * 2.0f / std::sqrt(2.0f)));
    CHECK_NEAR(x.at(0), 0.75f - p1, 1e-6);
    CHECK_NEAR(x.at(1), 0.75f + p1, 1e-6);
    CHECK(std::fabs(x.at(0) - out0) > 1e-2f);
    /* hc_eps lifts both gates: x1 = (3/4 + 1/4) + (9/10 + 1/4). */
    o.ps[5].ival = 1;
    o.ps[4].dval = 0.25;
    REQUIRE_EQ(run("mhc_head", o), RAD_OK);
    CHECK_NEAR(x.at(0), 1.0f - 1.15f, 1e-6);
    CHECK_NEAR(x.at(1), 1.0f + 1.15f, 1e-6);
    /* A non-positive eps, or a scale that is not one per stream, is refused. */
    o.ps[3].dval = 0;
    CHECK_EQ(run("mhc_head", o), RAD_E_SHAPE);
    o.ps[3].dval = 1;
    T scale1(RAD_F32, {1}); scale1.f({1});
    o.ts[2] = scale1.t;
    CHECK_EQ(run("mhc_head", o), RAD_E_SHAPE);
}

/* ERNIE-5.5's multimax logit activation, on paper:
 *   y = x + t0 ReLU(r0 - x) + t1 ReLU(x - r1) + t2 ReLU(r2 - x)^2 + t3 ReLU(x - r3)^2
 * with r = (-1, 1, -2, 2) and t = (1/2, 1/4, 1/8, 2), at points below, between and above every
 * knee. Every term is exact in f32. In place (y aliasing x) is the plugin's form. */
TEST(op_multimax) {
    T x(RAD_F32, {1, 5}); x.f({-3.0f, -1.5f, 0.0f, 1.5f, 3.0f});
    T r(RAD_F32, {4}); r.f({-1, 1, -2, 2});
    T t(RAD_F32, {4}); t.f({0.5f, 0.25f, 0.125f, 2.0f});
    T y(RAD_F32, {1, 5});
    REQUIRE_EQ(run("multimax", A().t(x).t(r).t(t).t(y).i("M", 1).i("n", 5).s("dtype", "f32")), RAD_OK);
    /* -3: -3 + 1/2*2 + 1/8*1;  -1.5: -1.5 + 1/2*0.5;  1.5: 1.5 + 1/4*0.5;  3: 3 + 1/4*2 + 2*1. */
    const float want[] = {-1.875f, -1.25f, 0.0f, 1.625f, 5.5f};
    for (int i = 0; i < 5; ++i) CHECK_EQ(y.at(i), want[i]);
    REQUIRE_EQ(run("multimax", A().t(x).t(r).t(t).t(x).i("M", 1).i("n", 5).s("dtype", "f32")), RAD_OK);
    for (int i = 0; i < 5; ++i) CHECK_EQ(x.at(i), want[i]);
    /* The knees and slopes are four values each. */
    T r3(RAD_F32, {3}); r3.f({-1, 1, -2});
    CHECK_EQ(run("multimax", A().t(y).t(r3).t(t).t(y).i("M", 1).i("n", 5).s("dtype", "f32")), RAD_E_SHAPE);
}

TEST(kda_candidate_states_restore_the_accepted_prefix) {
    T q(RAD_F32, {2, 1, 2}); q.f({1, 0, 1, 0});
    T k(RAD_F32, {2, 1, 2}); k.f({1, 0, 1, 0});
    T v(RAD_F32, {2, 1, 1}); v.f({2, 2});
    T g(RAD_F32, {2, 1, 2}); g.f({0, std::log(3.0f), 0, std::log(3.0f)});
    T b(RAD_F32, {2, 1}), alog(RAD_F32, {1}), bias(RAD_F32, {2});
    T state(RAD_F32, {3, 1, 1, 2}); state.f({4, 8, 0, 0, 123, 456});
    T idx(RAD_I32, {1, 2}); idx.n({0, 1});
    T cu(RAD_I32, {2}); cu.n({0, 2});
    T accepted(RAD_I32, {1}); accepted.n({1});
    T out(RAD_F32, {2, 1, 1});
    A a; a.t(q).t(k).t(v).t(g).t(b).t(alog).t(bias).t(state).t(idx).t(cu).t(accepted).tnull().t(out)
        .i("M", 2).i("heads", 1).i("head_k", 2).i("head_v", 1)
        .d("lower_bound", -std::log(16.0)).d("scale", 1).d("l2_eps", 1e-6)
        .s("mode", "verify").s("dtype", "f32");
    REQUIRE_EQ(run("kda_update", a), RAD_OK);
    /* Decays [1/4,1/8] distinguish the per-channel gate from a scalar gate. */
    CHECK_NEAR(out.at(0), 1.5f, 3e-6);
    CHECK_NEAR(out.at(1), 1.1875f, 3e-6);
    check_near(state, {1.5f, 1.0f, 1.1875f, 0.125f}, 3e-6);
    CHECK_EQ(state.at(4), 123.0f);
    CHECK_EQ(state.at(5), 456.0f);
    /* The next step rejects candidate 1 and reads candidate 0, then writes candidate 0's slot. */
    cu.n({0, 1});
    REQUIRE_EQ(run("kda_update", a), RAD_OK);
    CHECK_NEAR(out.at(0), 1.1875f, 3e-6);
    /* Accepting both candidates instead starts from slot 1. */
    accepted.n({2});
    REQUIRE_EQ(run("kda_update", a), RAD_OK);
    CHECK_NEAR(out.at(0), 1.1484375f, 3e-6);
    accepted.n({3});
    CHECK_EQ(run("kda_update", a), RAD_E_SHAPE);
}

TEST(kda_prefill_commits_final_state_and_uses_absolute_cu_offsets) {
    T q(RAD_F32, {3, 1, 2}); q.f({1000, 1000, 1, 0, 1, 0});
    T k(RAD_F32, {3, 1, 2}); k.f({1000, 1000, 1, 0, 1, 0});
    T v(RAD_F32, {3, 1, 1}); v.f({1000, 2, 2});
    T g(RAD_F32, {3, 1, 2}); g.f({0, 0, 0, std::log(3.0f), 0, std::log(3.0f)});
    T b(RAD_F32, {3, 1}), alog(RAD_F32, {1}), bias(RAD_F32, {2});
    T state(RAD_F32, {2, 1, 1, 2}); state.f({4, 8, 123, 456});
    T idx(RAD_I32, {1, 1}); idx.n({0});
    T cu(RAD_I32, {2}); cu.n({1, 3});
    T init(RAD_I32, {1}); init.n({1});
    T out(RAD_F32, {3, 1, 1}); out.f({77, 77, 77});
    A a; a.t(q).t(k).t(v).t(g).t(b).t(alog).t(bias).t(state).t(idx).t(cu).tnull().t(init).t(out)
        .i("M", 3).i("heads", 1).i("head_k", 2).i("head_v", 1)
        .d("lower_bound", -std::log(16.0)).d("scale", 1).d("l2_eps", 1e-6)
        .s("mode", "prefill").s("dtype", "f32");
    REQUIRE_EQ(run("kda_update", a), RAD_OK);
    CHECK_EQ(out.at(0), 77.0f);
    CHECK_NEAR(out.at(1), 1.5f, 3e-6);
    CHECK_NEAR(out.at(2), 1.1875f, 3e-6);
    CHECK_NEAR(state.at(0), 1.1875f, 3e-6);
    CHECK_NEAR(state.at(1), 0.125f, 3e-6);
    CHECK_EQ(state.at(2), 123.0f);
    init.n({0});
    REQUIRE_EQ(run("kda_update", a), RAD_OK);
    CHECK_NEAR(out.at(1), 1.0f, 3e-6);
    CHECK_NEAR(out.at(2), 1.125f, 3e-6);
    idx.n({-1});
    REQUIRE_EQ(run("kda_update", a), RAD_OK);
    CHECK_EQ(out.at(1), 0.0f);
    CHECK_EQ(out.at(2), 0.0f);
}

/* ================================================================== the gated DeltaProduct
 * gdp_update and gdp_chunk against NemoChonk's sequential reference in torch float32
 * (tests/gen/mkgdpgolden.py, tests/gdp_golden.h). The header holds only outputs; the inputs come
 * from the generator both sides share (splitmix64, a uniform in float32, rounded to bf16). */
namespace {

struct GdpDraw {
    uint64_t x;
    uint64_t next() {
        x += 0x9E3779B97F4A7C15ull;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    static float bf16(float f) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
        std::memcpy(&f, &b, 4);
        return f;
    }
    void fill(T& t, int64_t count, float lo, float hi) {
        const float span = hi - lo;
        for (int64_t i = 0; i < count; ++i) {
            const float u = (float)(next() >> 40) * 0x1p-24f;
            const float scaled = u * span;
            t.set(i, bf16(lo + scaled));
        }
    }
};

/* One golden case's operands, as the op reads them: [T, H, Dk] q, [T, H, n, Dk] k, and so on. */
struct GdpIn {
    const GdpCase& c;
    int64_t tok = 0;
    T q, k, v, a, b, alog, dtb, state, idx, cu, init, o;
    GdpIn(const GdpCase& cs, const float* al, const float* db)
        : c(cs), tok(total(cs)),
          q(RAD_F32, {tok, cs.H, cs.Dk}), k(RAD_F32, {tok, cs.H, cs.n, cs.Dk}),
          v(RAD_F32, {tok, cs.H, cs.n, cs.Dv}), a(RAD_F32, {tok, cs.H}),
          b(RAD_F32, {tok, cs.H, cs.n}), alog(RAD_F32, {cs.H}), dtb(RAD_F32, {cs.H}),
          state(RAD_F32, {cs.S, cs.H, cs.Dv, cs.Dk}), idx(RAD_I32, {cs.S, 1}),
          cu(RAD_I32, {cs.S + 1}), init(RAD_I32, {cs.S}), o(RAD_F32, {tok, cs.H, cs.Dv}) {
        GdpDraw d{ cs.seed };
        d.fill(q, tok * c.H * c.Dk, -1, 1);
        d.fill(k, tok * c.H * c.n * c.Dk, -1, 1);
        d.fill(v, tok * c.H * c.n * c.Dv, -1, 1);
        d.fill(a, tok * c.H, -3, 3);
        d.fill(b, tok * c.H * c.n, -3, 3);
        reset_state();
        for (int h = 0; h < c.H; ++h) {
            alog.set(h, al[h]);
            dtb.set(h, db[h]);
        }
        int64_t at = 0;
        for (int s = 0; s < c.S; ++s) {
            st_int(RAD_I32, idx.t.data, s, s);
            st_int(RAD_I32, cu.t.data, s, at);
            st_int(RAD_I32, init.t.data, s, c.init[s]);
            at += c.lens[s];
        }
        st_int(RAD_I32, cu.t.data, c.S, at);
    }
    static int64_t total(const GdpCase& cs) {
        int64_t n = 0;
        for (int s = 0; s < cs.S; ++s) n += cs.lens[s];
        return n;
    }
    /* The initial states are the draws after the token operands, so a redraw replays them. */
    void reset_state() {
        GdpDraw d{ c.seed };
        for (int64_t i = 0; i < tok * c.H * (c.Dk + c.n * (c.Dk + c.Dv) + 1 + c.n); ++i) d.next();
        d.fill(state, (int64_t)c.S * c.H * c.Dv * c.Dk, -0.5f, 0.5f);
    }
    A args(const char* op, const T& qq, const T& kk, const T& vv, const T& aa, const T& bb,
           int64_t chunk = 0) {
        A x;
        x.t(qq).t(kk).t(vv).t(aa).t(bb).t(alog).t(dtb).t(state).t(idx).t(cu);
        const bool update = !std::strcmp(op, "gdp_update");
        if (update) x.tnull();
        x.t(init).t(o);
        x.i("M", tok).i("heads", c.H).i("head_k", c.Dk).i("head_v", c.Dv).i("householder", c.n);
        if (chunk) x.i("chunk", chunk);
        x.d("scale", 1.0 / std::sqrt((double)c.Dk)).d("l2_eps", 1e-6);
        if (update) x.s("mode", "prefill");
        x.s("dtype", "f32");
        return x;
    }
};

/* max over i of |got - want| / (1 + |want|). */
double gdp_err(const T& got, const float* want, int64_t n) {
    double worst = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double e = std::fabs((double)got.at(i) - want[i]) / (1.0 + std::fabs(want[i]));
        worst = e > worst || std::isnan(e) ? (std::isnan(e) ? 1e30 : e) : worst;
    }
    return worst;
}

/* A column view [rows, width] of a [rows, C] f32 buffer. */
T gdp_view(const T& base, int64_t col, int64_t width) {
    T v(RAD_F32, {base.t.shape[0], width});
    v.t.data = (uint8_t*)base.t.data + col * 4;
    v.t.stride[0] = base.t.stride[0];
    return v;
}

void gdp_check_case(const GdpCase& c, const float* al, const float* db, const float* want_o,
                    const float* want_s, const char* name) {
    GdpIn in(c, al, db);
    const int64_t no = in.tok * c.H * c.Dv, ns = (int64_t)c.S * c.H * c.Dv * c.Dk;
    /* The recurrent form over whole prompts. */
    {
        A x = in.args("gdp_update", in.q, in.k, in.v, in.a, in.b);
        REQUIRE_EQ(run("gdp_update", x), RAD_OK);
        const double eo = gdp_err(in.o, want_o, no), es = gdp_err(in.state, want_s, ns);
        std::printf("  %s gdp_update: o err %.3g, state err %.3g\n", name, eo, es);
        CHECK(eo < 2e-6);
        CHECK(es < 2e-6);
    }
    T seq_o(RAD_F32, {in.tok, c.H, c.Dv});
    std::memcpy(seq_o.mem.data(), in.o.mem.data(), (size_t)no * 4);
    /* The chunked form at the reference's 64 steps, at a width that splits every token, at one
     * step a chunk, and wider than the prompt. */
    for (int64_t chunk : { 64, 7, 1, 512 }) {
        in.reset_state();
        A x = in.args("gdp_chunk", in.q, in.k, in.v, in.a, in.b, chunk);
        REQUIRE_EQ(run("gdp_chunk", x), RAD_OK);
        const double eo = gdp_err(in.o, want_o, no), es = gdp_err(in.state, want_s, ns);
        const double ex = gdp_err(in.o, (const float*)seq_o.mem.data(), no);
        std::printf("  %s gdp_chunk %lld: o err %.3g, state err %.3g, vs gdp_update %.3g\n", name,
                    (long long)chunk, eo, es, ex);
        CHECK(eo < 2e-6);
        CHECK(es < 2e-6);
        CHECK(ex < 2e-6);
    }
}

}  /* namespace */

TEST(gdp_update_and_chunk_match_torch_small) {
    gdp_check_case(kGdpSmall, kGdpSmallALog, kGdpSmallDtBias, kGdpSmallO, kGdpSmallState,
                   "small");
}

/* The release's head shape (128 x 64), with layer 0's real gates: a head whose decay is near 1
 * and one whose decay underflows to 0 every token. */
TEST(gdp_update_and_chunk_match_torch_release_heads) {
    gdp_check_case(kGdpFull, kGdpFullALog, kGdpFullDtBias, kGdpFullO, kGdpFullState, "full");
}

/* Flash's gdp.decay.lower_bound (-20.0): a head whose raw log-decay -exp(A_log)*softplus(a+dt_bias)
 * would underflow to ~-1000 clamps to lower_bound on step 0, preserving exp(lower_bound) of the
 * initial state, and gdp_update agrees with gdp_chunk; positive lower_bound is refused. */
TEST(gdp_lower_bound_clamps_step0_log_decay) {
    const GdpCase& c = kGdpFull;
    GdpIn u(c, kGdpFullALog, kGdpFullDtBias), ch(c, kGdpFullALog, kGdpFullDtBias);
    const int64_t no = u.tok * c.H * c.Dv, ns = (int64_t)c.S * c.H * c.Dv * c.Dk;
    for (int s = 0; s < c.S; ++s) {
        st_int(RAD_I32, u.init.t.data, s, 1);
        st_int(RAD_I32, ch.init.t.data, s, 1);
    }

    A au = u.args("gdp_update", u.q, u.k, u.v, u.a, u.b);
    au.d("lower_bound", -2.0);
    REQUIRE_EQ(run("gdp_update", au), RAD_OK);

    A ac = ch.args("gdp_chunk", ch.q, ch.k, ch.v, ch.a, ch.b, 7);
    ac.d("lower_bound", -2.0);
    REQUIRE_EQ(run("gdp_chunk", ac), RAD_OK);

    CHECK(gdp_err(u.o, (const float*)ch.o.mem.data(), no) < 2e-5);
    CHECK(gdp_err(u.state, (const float*)ch.state.mem.data(), ns) < 2e-5);

    /* Unbounded vs bounded must differ on the fast-decay head in kGdpFull. */
    GdpIn unb(c, kGdpFullALog, kGdpFullDtBias);
    for (int s = 0; s < c.S; ++s) st_int(RAD_I32, unb.init.t.data, s, 1);
    REQUIRE_EQ(run("gdp_update", unb.args("gdp_update", unb.q, unb.k, unb.v, unb.a, unb.b)), RAD_OK);
    CHECK(gdp_err(u.state, (const float*)unb.state.mem.data(), ns) > 1e-3);

    A bad = u.args("gdp_update", u.q, u.k, u.v, u.a, u.b);
    bad.d("lower_bound", 0.5);
    CHECK_EQ(run("gdp_update", bad), RAD_E_SHAPE);
}

/* The convolution's output is one row [q | k | v] and the gates one row [a | b]; the ops read
 * column views of both with their own row pitch, and must agree with the packed operands. */
TEST(gdp_reads_column_views_of_fused_rows) {
    const GdpCase& c = kGdpSmall;
    GdpIn in(c, kGdpSmallALog, kGdpSmallDtBias);
    const int64_t T_ = in.tok, H = c.H, qw = H * c.Dk, kw = H * c.n * c.Dk, vw = H * c.n * c.Dv;
    const int64_t C = qw + kw + vw + 5, G = H + H * c.n + 3;   /* padded pitches */
    T fused(RAD_F32, {T_, C}), gates(RAD_F32, {T_, G});
    for (int64_t t = 0; t < T_; ++t) {
        for (int64_t i = 0; i < qw; ++i) fused.set(t * C + i, in.q.at(t * qw + i));
        for (int64_t i = 0; i < kw; ++i) fused.set(t * C + qw + i, in.k.at(t * kw + i));
        for (int64_t i = 0; i < vw; ++i) fused.set(t * C + qw + kw + i, in.v.at(t * vw + i));
        for (int64_t i = 0; i < H; ++i) gates.set(t * G + i, in.a.at(t * H + i));
        for (int64_t i = 0; i < H * c.n; ++i) gates.set(t * G + H + i, in.b.at(t * H * c.n + i));
    }
    const T qv = gdp_view(fused, 0, qw), kv = gdp_view(fused, qw, kw),
            vv = gdp_view(fused, qw + kw, vw), av = gdp_view(gates, 0, H),
            bv = gdp_view(gates, H, H * c.n);
    for (const char* op : { "gdp_update", "gdp_chunk" }) {
        in.reset_state();
        A x = in.args(op, qv, kv, vv, av, bv);
        REQUIRE_EQ(run(op, x), RAD_OK);
        CHECK(gdp_err(in.o, kGdpSmallO, T_ * H * c.Dv) < 2e-6);
    }
}

/* Verify keeps every candidate's state: candidate t's slot holds the state a prefill of t + 1
 * tokens commits, and the next step resumes from the accepted prefix's slot. Sequence 1 of the
 * small case, from its drawn initial state. */
TEST(gdp_verify_candidates_restore_the_accepted_prefix) {
    const GdpCase& c = kGdpSmall;
    GdpIn in(c, kGdpSmallALog, kGdpSmallDtBias);
    const int64_t H = c.H, Dv = c.Dv, Dk = c.Dk, per = H * Dv * Dk, b0 = c.lens[0];
    T s0(RAD_F32, {H, Dv, Dk});
    for (int64_t i = 0; i < per; ++i) s0.set(i, in.state.at(per + i));
    auto rows = [&](const T& src, int64_t t0, int64_t n, int64_t w) {
        T r(RAD_F32, {n, w});
        r.t.data = (uint8_t*)src.t.data + t0 * w * 4;
        return r;
    };
    const int64_t qw = H * Dk, kw = H * c.n * Dk, vw = H * c.n * Dv;
    /* Prefill references: the state after 1..4 tokens and the outputs of 6 tokens. */
    std::vector<std::vector<float>> after(5);
    T ref_o(RAD_F32, {6, H, Dv});
    for (int64_t m : { 1, 2, 3, 4, 6 }) {
        T st(RAD_F32, {1, H, Dv, Dk}), id(RAD_I32, {1, 1}), cu(RAD_I32, {2}), o(RAD_F32, {m, H, Dv});
        for (int64_t i = 0; i < per; ++i) st.set(i, s0.at(i));
        cu.n({0, m});
        A x;
        x.t(rows(in.q, b0, m, qw)).t(rows(in.k, b0, m, kw)).t(rows(in.v, b0, m, vw))
            .t(rows(in.a, b0, m, H)).t(rows(in.b, b0, m, H * c.n)).t(in.alog).t(in.dtb).t(st)
            .t(id).t(cu).tnull().tnull().t(m == 6 ? ref_o : o)
            .i("M", m).i("heads", H).i("head_k", Dk).i("head_v", Dv).i("householder", c.n)
            .d("scale", 1.0 / std::sqrt((double)Dk)).d("l2_eps", 1e-6).s("mode", "prefill")
            .s("dtype", "f32");
        REQUIRE_EQ(run("gdp_update", x), RAD_OK);
        if (m <= 4) after[(size_t)m].assign((const float*)st.mem.data(), (const float*)st.mem.data() + per);
    }
    /* One verify window of 4 candidates: slot 1 holds the committed state, candidates write 1..4. */
    T st(RAD_F32, {6, H, Dv, Dk}), id(RAD_I32, {1, 4}), cu(RAD_I32, {2}), acc(RAD_I32, {1}),
        o(RAD_F32, {4, H, Dv});
    for (int64_t i = 0; i < per; ++i) st.set(per + i, s0.at(i));
    for (int64_t i = 0; i < per; ++i) st.set(5 * per + i, 777.0f);
    id.n({1, 2, 3, 4});
    cu.n({0, 4});
    acc.n({1});
    auto verify = [&](int64_t t0, int64_t m, T& out) {
        A x;
        x.t(rows(in.q, b0 + t0, m, qw)).t(rows(in.k, b0 + t0, m, kw))
            .t(rows(in.v, b0 + t0, m, vw)).t(rows(in.a, b0 + t0, m, H))
            .t(rows(in.b, b0 + t0, m, H * c.n)).t(in.alog).t(in.dtb).t(st).t(id).t(cu).t(acc)
            .tnull().t(out)
            .i("M", m).i("heads", H).i("head_k", Dk).i("head_v", Dv).i("householder", c.n)
            .d("scale", 1.0 / std::sqrt((double)Dk)).d("l2_eps", 1e-6).s("mode", "verify")
            .s("dtype", "f32");
        return run("gdp_update", x);
    };
    REQUIRE_EQ(verify(0, 4, o), RAD_OK);
    for (int64_t t = 1; t <= 4; ++t)
        for (int64_t i = 0; i < per; ++i) CHECK_EQ(st.at(t * per + i), after[(size_t)t][(size_t)i]);
    CHECK_EQ(st.at(5 * per), 777.0f);
    for (int64_t i = 0; i < 4 * H * Dv; ++i) CHECK_EQ(o.at(i), ref_o.at(i));
    /* Two candidates accepted: the next window (tokens 2..3 again, then 4..5 of the reference)
     * reads slot id[1] = 2, the state after two tokens. */
    acc.n({2});
    cu.n({0, 4});
    T o2(RAD_F32, {4, H, Dv});
    REQUIRE_EQ(verify(2, 4, o2), RAD_OK);
    for (int64_t i = 0; i < 4 * H * Dv; ++i) CHECK_EQ(o2.at(i), ref_o.at(2 * H * Dv + i));
    /* A window wider than the state_idx row is refused before any write. */
    acc.n({1});
    cu.n({0, 5});
    T o5(RAD_F32, {5, H, Dv});
    CHECK_EQ(verify(0, 5, o5), RAD_E_SHAPE);
}

/* The anchor form (state_form "anchor", the core's two copies): column 0 names the committed state
 * and column 3 the factor block, one record a token. Sequence 0 verifies four candidates and sweeps
 * every accepted count; each next window must match the sequential outputs of its own tokens. */
TEST(gdp_anchor_verify_replays_every_accepted_prefix) {
    const GdpCase& c = kGdpFull;
    GdpIn in(c, kGdpFullALog, kGdpFullDtBias);
    const int64_t H = c.H, Dv = c.Dv, Dk = c.Dk, per = H * Dv * Dk, b0 = 0;
    const int64_t qw = H * Dk, kw = H * c.n * Dk, vw = H * c.n * Dv;
    auto rows = [&](const T& src, int64_t t0, int64_t n, int64_t w) {
        T r(RAD_F32, {n, w});
        r.t.data = (uint8_t*)src.t.data + t0 * w * 4;
        return r;
    };
    T s0(RAD_F32, {H, Dv, Dk});
    for (int64_t i = 0; i < per; ++i) s0.set(i, in.state.at(i));
    T ref_o(RAD_F32, {6, H, Dv});
    {
        T st(RAD_F32, {1, H, Dv, Dk}), id(RAD_I32, {1, 1}), cu(RAD_I32, {2});
        for (int64_t i = 0; i < per; ++i) st.set(i, s0.at(i));
        cu.n({0, 6});
        A x;
        x.t(rows(in.q, b0, 6, qw)).t(rows(in.k, b0, 6, kw)).t(rows(in.v, b0, 6, vw))
            .t(rows(in.a, b0, 6, H)).t(rows(in.b, b0, 6, H * c.n)).t(in.alog).t(in.dtb).t(st)
            .t(id).t(cu).tnull().tnull().t(ref_o)
            .i("M", 6).i("heads", H).i("head_k", Dk).i("head_v", Dv).i("householder", c.n)
            .d("scale", 1.0 / std::sqrt((double)Dk)).d("l2_eps", 1e-6).s("mode", "prefill")
            .s("dtype", "f32");
        REQUIRE_EQ(run("gdp_update", x), RAD_OK);
    }
    for (int64_t na = 1; na <= 4; ++na) {
        /* Window one: tokens 0..3 from s0. Slot 1 is the anchor, slot 4 the factors (zero). */
        T st(RAD_F32, {6, H, Dv, Dk}), id(RAD_I32, {1, 6}), cu(RAD_I32, {2}), acc(RAD_I32, {1});
        for (int64_t i = 0; i < per; ++i) st.set(per + i, s0.at(i));
        id.n({1, 1, 1, 4, 4, 4});
        auto verify = [&](int64_t t0, int64_t m, int64_t accepted, T& out) {
            cu.n({0, m});
            acc.n({accepted});
            A x;
            x.t(rows(in.q, b0 + t0, m, qw)).t(rows(in.k, b0 + t0, m, kw))
                .t(rows(in.v, b0 + t0, m, vw)).t(rows(in.a, b0 + t0, m, H))
                .t(rows(in.b, b0 + t0, m, H * c.n)).t(in.alog).t(in.dtb).t(st).t(id).t(cu).t(acc)
                .tnull().t(out)
                .i("M", m).i("heads", H).i("head_k", Dk).i("head_v", Dv).i("householder", c.n)
                .d("scale", 1.0 / std::sqrt((double)Dk)).d("l2_eps", 1e-6).s("mode", "verify")
                .s("state_form", "anchor").s("dtype", "f32");
            return run("gdp_update", x);
        };
        T o1(RAD_F32, {4, H, Dv});
        REQUIRE_EQ(verify(0, 4, 1, o1), RAD_OK);
        for (int64_t i = 0; i < 4 * H * Dv; ++i) CHECK_EQ(o1.at(i), ref_o.at(i));
        /* Window two: `na` of the four survived, so tokens na, na+1 resume from the state after na. */
        T o2(RAD_F32, {2, H, Dv});
        REQUIRE_EQ(verify(na, 2, na, o2), RAD_OK);
        for (int64_t i = 0; i < 2 * H * Dv; ++i) CHECK_EQ(o2.at(i), ref_o.at(na * H * Dv + i));
    }
}

/* Two sequences in one anchor window, ragged: sequence 0 verifies four candidates and accepts
 * three, sequence 1 verifies two and accepts one. Each gets its own anchor and factor slots (1/4,
 * 2/5). The full case supplies the tokens and the initial state (its one state, slot 0). */
TEST(gdp_anchor_verify_is_ragged_across_sequences) {
    const GdpCase& c = kGdpFull;
    GdpIn in(c, kGdpFullALog, kGdpFullDtBias);
    const int64_t H = c.H, Dv = c.Dv, Dk = c.Dk, per = H * Dv * Dk, b0 = 0;
    const int64_t qw = H * Dk, kw = H * c.n * Dk, vw = H * c.n * Dv;
    auto rows = [&](const T& src, int64_t t0, int64_t n, int64_t w) {
        T r(RAD_F32, {n, w});
        r.t.data = (uint8_t*)src.t.data + t0 * w * 4;
        return r;
    };
    T s0(RAD_F32, {H, Dv, Dk});
    for (int64_t i = 0; i < per; ++i) s0.set(i, in.state.at(i));
    /* References: sequence 0 is tokens 0..5 from s0; sequence 1 is tokens 4..5 from s0. */
    T ref0(RAD_F32, {6, H, Dv}), ref1(RAD_F32, {2, H, Dv});
    auto prefill = [&](int64_t t0, int64_t m, T& out) {
        T st(RAD_F32, {1, H, Dv, Dk}), id(RAD_I32, {1, 1}), cu(RAD_I32, {2});
        for (int64_t i = 0; i < per; ++i) st.set(i, s0.at(i));
        cu.n({0, m});
        A x;
        x.t(rows(in.q, b0 + t0, m, qw)).t(rows(in.k, b0 + t0, m, kw)).t(rows(in.v, b0 + t0, m, vw))
            .t(rows(in.a, b0 + t0, m, H)).t(rows(in.b, b0 + t0, m, H * c.n)).t(in.alog).t(in.dtb)
            .t(st).t(id).t(cu).tnull().tnull().t(out)
            .i("M", m).i("heads", H).i("head_k", Dk).i("head_v", Dv).i("householder", c.n)
            .d("scale", 1.0 / std::sqrt((double)Dk)).d("l2_eps", 1e-6).s("mode", "prefill")
            .s("dtype", "f32");
        return run("gdp_update", x);
    };
    REQUIRE_EQ(prefill(0, 6, ref0), RAD_OK);
    REQUIRE_EQ(prefill(4, 2, ref1), RAD_OK);
    /* Slots 1 and 2 hold the committed states, 4 and 5 the zero factor blocks. */
    T st(RAD_F32, {6, H, Dv, Dk}), id(RAD_I32, {2, 6}), cu(RAD_I32, {3}), acc(RAD_I32, {2});
    for (int64_t i = 0; i < per; ++i) {
        st.set(1 * per + i, s0.at(i));
        st.set(2 * per + i, s0.at(i));
    }
    id.n({1, 1, 1, 4, 4, 4, 2, 2, 2, 5, 5, 5});
    auto verify = [&](int64_t t0, int64_t m, std::vector<int64_t> cuv, std::vector<int64_t> accv,
                      T& out) {
        cu.n(cuv);
        acc.n(accv);
        A x;
        x.t(rows(in.q, b0 + t0, m, qw)).t(rows(in.k, b0 + t0, m, kw))
            .t(rows(in.v, b0 + t0, m, vw)).t(rows(in.a, b0 + t0, m, H))
            .t(rows(in.b, b0 + t0, m, H * c.n)).t(in.alog).t(in.dtb).t(st).t(id).t(cu).t(acc)
            .tnull().t(out)
            .i("M", m).i("heads", H).i("head_k", Dk).i("head_v", Dv).i("householder", c.n)
            .d("scale", 1.0 / std::sqrt((double)Dk)).d("l2_eps", 1e-6).s("mode", "verify")
            .s("state_form", "anchor").s("dtype", "f32");
        return run("gdp_update", x);
    };
    T o1(RAD_F32, {6, H, Dv});
    REQUIRE_EQ(verify(0, 6, { 0, 4, 6 }, { 1, 1 }, o1), RAD_OK);
    for (int64_t i = 0; i < 4 * H * Dv; ++i) CHECK_EQ(o1.at(i), ref0.at(i));
    for (int64_t i = 0; i < 2 * H * Dv; ++i) CHECK_EQ(o1.at(4 * H * Dv + i), ref1.at(i));
    /* Window two: sequence 0 resumes at token 3 after three accepted, sequence 1 at token 5 after one.
     * Both windows share the rows of the input at 3..5. */
    T o2(RAD_F32, {3, H, Dv});
    REQUIRE_EQ(verify(3, 3, { 0, 2, 3 }, { 3, 1 }, o2), RAD_OK);
    for (int64_t i = 0; i < 2 * H * Dv; ++i) CHECK_EQ(o2.at(i), ref0.at(3 * H * Dv + i));
    for (int64_t i = 0; i < H * Dv; ++i) CHECK_EQ(o2.at(2 * H * Dv + i), ref1.at(H * Dv + i));
}

/* The refusals: a Householder count past four, an f16 state, an unknown mode. */
TEST(gdp_refuses_what_it_does_not_implement) {
    const GdpCase& c = kGdpSmall;
    GdpIn in(c, kGdpSmallALog, kGdpSmallDtBias);
    A x = in.args("gdp_update", in.q, in.k, in.v, in.a, in.b);
    x.ps[4].ival = 5;
    CHECK_EQ(run("gdp_update", x), RAD_E_SHAPE);
    A y = in.args("gdp_update", in.q, in.k, in.v, in.a, in.b);
    y.ps.back() = RAD_STR("dtype", "f32");
    y.ps[y.ps.size() - 2] = RAD_STR("mode", "decode");
    CHECK_EQ(run("gdp_update", y), RAD_E_INVAL);
    T s16(RAD_F16, {c.S, c.H, c.Dv, c.Dk});
    A z = in.args("gdp_chunk", in.q, in.k, in.v, in.a, in.b);
    z.ts[7] = s16.t;
    CHECK_EQ(run("gdp_chunk", z), RAD_E_UNSUPPORTED);
}

/* dt = 0 with no bias gives softplus(0) = ln 2, so A_log 0 and ln 2 decay by exactly 1/2 and 1/4. */
TEST(ssd_prefill_decays_per_head_and_adds_the_skip) {
    const float l2 = std::log(2.0f);
    T x(RAD_F32, {2, 2, 1}); x.f({1, 2, 3, 4});
    T B(RAD_F32, {2, 1, 2}); B.f({1, 0, 0, 1});
    T C(RAD_F32, {2, 1, 2}); C.f({1, 1, 1, 0});
    T dt(RAD_F32, {2, 2}), dtb(RAD_F32, {2});
    T alog(RAD_F32, {2}); alog.f({0, l2});
    T D(RAD_F32, {2}); D.f({1, 0});
    T state(RAD_F32, {1, 2, 1, 2}); state.f({9, 9, 9, 9});
    T idx(RAD_I32, {1, 1}); idx.n({0});
    T cu(RAD_I32, {2}); cu.n({0, 2});
    T init(RAD_I32, {1}); init.n({0});
    T out(RAD_F32, {2, 2, 1});
    A a; a.t(x).t(B).t(C).t(dt).t(alog).t(dtb).t(D).t(state).t(idx).t(cu).tnull().t(init).t(out)
        .i("M", 2).i("heads", 2).i("head_dim", 1).i("d_state", 2).i("groups", 1)
        .s("mode", "prefill").s("dtype", "f32");
    REQUIRE_EQ(run("ssd_update", a), RAD_OK);
    /* has_init 0 ignores the 9s; head 0 carries D = 1, head 1 none. */
    check_near(out, {l2 + 1, 2 * l2, l2 / 2 + 3, l2 / 2}, 3e-6);
    check_near(state, {l2 / 2, 3 * l2, l2 / 2, 4 * l2}, 3e-6);
    /* Above softplus's threshold of 20 dt passes through: e^{-25} is zero to f32 at this scale. */
    dt.f({25, 0, 0, 0});
    REQUIRE_EQ(run("ssd_update", a), RAD_OK);
    CHECK_NEAR(out.at(0), 25 + 1, 3e-5);
    a.ps[4].ival = 3;
    CHECK_EQ(run("ssd_update", a), RAD_E_SHAPE);
}

TEST(ssd_candidate_states_restore_the_accepted_prefix) {
    const float l2 = std::log(2.0f);
    T x(RAD_F32, {2, 1, 1}); x.f({2, 2});
    T B(RAD_F32, {2, 1, 1}); B.f({1, 1});
    T C(RAD_F32, {2, 1, 1}); C.f({1, 1});
    T dt(RAD_F32, {2, 1}), alog(RAD_F32, {1}), dtb(RAD_F32, {1}), D(RAD_F32, {1});
    T state(RAD_F32, {3, 1, 1, 1}); state.f({4, 0, 123});
    T idx(RAD_I32, {1, 2}); idx.n({0, 1});
    T cu(RAD_I32, {2}); cu.n({0, 2});
    T accepted(RAD_I32, {1}); accepted.n({1});
    T out(RAD_F32, {2, 1, 1});
    A a; a.t(x).t(B).t(C).t(dt).t(alog).t(dtb).t(D).t(state).t(idx).t(cu).t(accepted).tnull().t(out)
        .i("M", 2).i("heads", 1).i("head_dim", 1).i("d_state", 1).i("groups", 1)
        .s("mode", "verify").s("dtype", "f32");
    REQUIRE_EQ(run("ssd_update", a), RAD_OK);
    CHECK_NEAR(out.at(0), 2 + 2 * l2, 3e-6);
    CHECK_NEAR(out.at(1), 1 + 3 * l2, 3e-6);
    CHECK_NEAR(state.at(0), 2 + 2 * l2, 3e-6);
    CHECK_NEAR(state.at(1), 1 + 3 * l2, 3e-6);
    CHECK_EQ(state.at(2), 123.0f);
    /* The next step keeps only candidate 0 and reads its slot. */
    cu.n({0, 1});
    REQUIRE_EQ(run("ssd_update", a), RAD_OK);
    CHECK_NEAR(out.at(0), 1 + 3 * l2, 3e-6);
    /* Keeping both instead starts from slot 1. */
    state.f({4, 1 + 3 * l2, 123});
    accepted.n({2});
    REQUIRE_EQ(run("ssd_update", a), RAD_OK);
    CHECK_NEAR(out.at(0), 0.5f * (1 + 3 * l2) + 2 * l2, 3e-6);
    accepted.n({3});
    CHECK_EQ(run("ssd_update", a), RAD_E_SHAPE);
}

/* The anchor form against the per-candidate one over two verify windows: the same outputs, and the
 * committed state after a window is the candidate state its accepted prefix left, bit for bit. */
TEST(ssd_anchor_replays_only_the_accepted_prefix_of_the_previous_window) {
    constexpr int H = 2, P = 8, N = 16, W = 3;
    for (int accepted : { 1, 2, 3 }) {
        T x(RAD_F32, { W, H, P }), B(RAD_F32, { W, 1, N }), C(RAD_F32, { W, 1, N });
        T dt(RAD_F32, { W, H }), al(RAD_F32, { H }), dtb(RAD_F32, { H }), D(RAD_F32, { H });
        T anchor(RAD_F32, { 2, H, P, N }), candidate(RAD_F32, { W, H, P, N });
        T ai(RAD_I32, { 1, 6 }), ci(RAD_I32, { 1, W }), cu(RAD_I32, { 2 }), na(RAD_I32, { 1 }),
            init(RAD_I32, { 1 });
        T ao(RAD_F32, { W, H, P }), co(RAD_F32, { W, H, P });
        std::vector<float> v(W * H * P);
        for (size_t j = 0; j < v.size(); ++j) v[j] = (float)((int)(j % 13) - 6) * 0.125f;
        x.f(v);
        std::vector<float> bc(W * N);
        for (size_t j = 0; j < bc.size(); ++j) bc[j] = (float)((int)(j % 7) - 3) * 0.25f;
        B.f(bc);
        for (size_t j = 0; j < bc.size(); ++j) bc[j] = (float)((int)(j % 5) - 2) * 0.5f;
        C.f(bc);
        dt.f({ 0.5f, -1, 0, 1, -0.5f, 2 });
        al.f({ 0, -0.5f });
        dtb.f({ 0.25f, -0.25f });
        D.f({ 1, 0.5f });
        anchor.f(std::vector<float>(2 * H * P * N, 0));
        candidate.f(std::vector<float>(W * H * P * N, 0));
        ai.n({ 0, 0, 0, 1, 1, 1 });
        ci.n({ 0, 1, 2 });
        cu.n({ 0, W });
        na.n({ 1 });
        init.n({ 1 });
        auto args = [&](T& state, T& idx, T& out, bool anc) {
            A a;
            a.t(x).t(B).t(C).t(dt).t(al).t(dtb).t(D).t(state).t(idx).t(cu).t(na).t(init).t(out)
                .i("M", W).i("heads", H).i("head_dim", P).i("d_state", N).i("groups", 1)
                .s("mode", "verify").s("dtype", "f32");
            if (anc) a.s("state_form", "anchor");
            return a;
        };
        A a = args(anchor, ai, ao, true), c = args(candidate, ci, co, false);
        REQUIRE_EQ(run("ssd_update", a), RAD_OK);
        REQUIRE_EQ(run("ssd_update", c), RAD_OK);
        for (int j = 0; j < W * H * P; ++j) CHECK_EQ(ao.at(j), co.at(j));
        /* Nothing is committed before the next step says how much was accepted. */
        for (int j = 0; j < H * P * N; ++j) CHECK_EQ(anchor.at(j), 0);
        std::vector<float> committed(H * P * N);
        for (int j = 0; j < H * P * N; ++j)
            committed[j] = candidate.at((accepted - 1) * H * P * N + j);
        na.n({ accepted });
        REQUIRE_EQ(run("ssd_update", a), RAD_OK);
        REQUIRE_EQ(run("ssd_update", c), RAD_OK);
        for (int j = 0; j < W * H * P; ++j) CHECK_EQ(ao.at(j), co.at(j));
        for (int j = 0; j < H * P * N; ++j) CHECK_EQ(anchor.at(j), committed[j]);
        const auto saved = anchor.mem;
        na.n({ 4 });
        CHECK_EQ(run("ssd_update", a), RAD_E_SHAPE);
        CHECK(anchor.mem == saved);
    }
}

/* Head h reads group h / (heads / groups): heads 0 and 1 share group 0, not heads 0 and 2. */
TEST(ssd_heads_read_their_group_in_blocks) {
    const float l2 = std::log(2.0f);
    T x(RAD_F32, {1, 4, 1}); x.f({1, 1, 1, 1});
    T B(RAD_F32, {1, 2, 2}); B.f({1, 0, 0, 1});
    T C(RAD_F32, {1, 2, 2}); C.f({1, 0, 0, 2});
    T dt(RAD_F32, {1, 4}), alog(RAD_F32, {4}), dtb(RAD_F32, {4}), D(RAD_F32, {4});
    T state(RAD_F32, {1, 4, 1, 2});
    T idx(RAD_I32, {1, 1}); idx.n({0});
    T cu(RAD_I32, {2}); cu.n({0, 1});
    T out(RAD_F32, {1, 4, 1});
    REQUIRE_EQ(run("ssd_update", A().t(x).t(B).t(C).t(dt).t(alog).t(dtb).t(D).t(state).t(idx).t(cu).tnull().tnull().t(out)
        .i("M", 1).i("heads", 4).i("head_dim", 1).i("d_state", 2).i("groups", 2)
        .s("mode", "prefill").s("dtype", "f32")), RAD_OK);
    const float want[] = {l2, l2, 2 * l2, 2 * l2};
    for (int h = 0; h < 4; ++h) CHECK_NEAR(out.at(h), want[h], 3e-6);
}

TEST(mla_attention_reads_one_latent_and_masks_the_last_selected_page) {
    T q(RAD_F32, { 1, 1, 2 }), kv(RAD_F32, { 2, 1, 2, 2 }), bt(RAD_I32, { 1, 2 });
    T len(RAD_I32, { 1 }), out(RAD_F32, { 1, 1, 2 });
    q.f({ 0, 0 });
    kv.f({ 3, 5, 1000, -1000, 1, 0, 0, 1 });
    bt.n({ 1, 0 });
    len.n({ 3 });
    A a;
    a.t(q)
        .t(kv)
        .t(bt)
        .t(len)
        .t(out)
        .i("M", 7)
        .i("latent_dim", 2)
        .i("heads", 1)
        .i("blocks", 2)
        .i("block_size", 2)
        .d("scale", 1)
        .s("dtype", "f32");
    REQUIRE_EQ(run("mla_attn", a), RAD_OK);
    CHECK_NEAR(out.at(0), 4.0 / 3, 1e-6);
    CHECK_EQ(out.at(1), 2);
    q.f({ std::log(3.0f), 0 });
    kv.f({ 0, 0, 1000, -1000, 1, 0, 0, 0 });
    len.n({ 2 });
    REQUIRE_EQ(run("mla_attn", a), RAD_OK);
    CHECK_NEAR(out.at(0), 0.75, 1e-6);
    CHECK_EQ(out.at(1), 0);
    len.n({ 0 });
    REQUIRE_EQ(run("mla_attn", a), RAD_OK);
    CHECK_EQ(out.at(0), 0);
    CHECK_EQ(out.at(1), 0);
    len.n({ 3 });
    bt.n({ -1, 99 });
    REQUIRE_EQ(run("mla_attn", a), RAD_OK);
    CHECK_EQ(out.at(0), 0);
    CHECK_EQ(out.at(1), 0);
}

/* An E4M3 cache (kv_dtype fp8_e4m3, kv_store_fp8 at descale 1) is read as the codes' values: the
 * first case above with the latent as E4M3 codes and a bf16 query and output. */
TEST(mla_attention_reads_an_e4m3_latent_cache_as_its_values) {
    T q(RAD_BF16, { 1, 1, 2 }), kv(RAD_F8E4M3, { 2, 1, 2, 2 }), bt(RAD_I32, { 1, 2 });
    T len(RAD_I32, { 1 }), out(RAD_BF16, { 1, 1, 2 });
    q.f({ 0, 0 });
    kv.f({ 3, 5, 448, -448, 1, 0, 0, 1 });
    bt.n({ 1, 0 });
    len.n({ 3 });
    A a;
    a.t(q)
        .t(kv)
        .t(bt)
        .t(len)
        .t(out)
        .i("M", 7)
        .i("latent_dim", 2)
        .i("heads", 1)
        .i("blocks", 2)
        .i("block_size", 2)
        .d("scale", 1)
        .s("dtype", "bf16")
        .s("kv_dtype", "fp8_e4m3");
    REQUIRE_EQ(run("mla_attn", a), RAD_OK);
    CHECK_NEAR(out.at(0), 4.0 / 3, 1e-2);
    CHECK_EQ(out.at(1), 2);
}

/* These expectations come from two decoded latent vectors, not a second attention call.
 * D512 embeds the D2 example at channels 0 and 256, across the two separately scaled halves. */
TEST(mla_attention_reads_both_i8_latent_half_scales_in_qk_and_pv) {
    for (int64_t d : { 2LL, 512LL }) {
        T q(RAD_F32, { 1, 1, d }), kv(RAD_I8, { 2, 1, 4, d + 4 });
        T bt(RAD_I32, { 1, 2 }), len(RAD_I32, { 1 }), out(RAD_F32, { 1, 1, d });
        bt.n({ 1, 0 });
        len.n({ 2 });
        auto put = [&](int token, int a, int b, float s0, float s1) {
            const int64_t base = (4 + token) * (d + 4); // page 1, not a dense prefix
            std::fill(kv.mem.begin() + base, kv.mem.begin() + base + d, 0);
            kv.mem[(size_t)base] = (uint8_t)(int8_t)a;
            kv.mem[(size_t)(base + d / 2)] = (uint8_t)(int8_t)b;
            const uint16_t bits[] = { f32_to_f16(s0), f32_to_f16(s1) };
            std::memcpy(kv.mem.data() + base + d, bits, sizeof bits);
        };
        put(0, 1, 2, 2, 3); // z0 = (2,6)
        put(1, 3, 1, 1, 4); // z1 = (3,4)
        // Invisible rows contain NaN scales: reading past length cannot accidentally pass.
        put(2, 127, 127, NAN, NAN);
        put(3, 127, 127, NAN, NAN);
        A a;
        a.t(q).t(kv).t(bt).t(len).t(out).i("M", 32).i("latent_dim", d).i("heads", 1)
         .i("blocks", 2).i("block_size", 4).d("scale", 1).s("dtype", "f32").s("kv_dtype", "i8");
        for (int part : { -1, 0, 1 }) {
            std::fill(q.mem.begin(), q.mem.end(), 0);
            if (part >= 0) st_dt(RAD_F32, q.t.data, part * (d / 2), 1);
            const double w = part < 0 ? 0.5 : part == 0 ? 1 / (1 + std::exp(1.0))
                                                                    : 1 / (1 + std::exp(-2.0));
            REQUIRE_EQ(run("mla_attn", a), RAD_OK);
            for (int64_t c = 0; c < d; ++c) {
                const double want = c == 0 ? 2 * w + 3 * (1 - w)
                                    : c == d / 2 ? 6 * w + 4 * (1 - w) : 0;
                CHECK_NEAR(out.at(c), want, 2e-6);
            }
        }
        // A single token exposes the exact F32 product, including signed codes and a scale
        // whose product is not BF16. Quantization's zero-scale half must stay zero too.
        put(0, -127, 127, 0.3333f, 0.001f);
        len.n({ 1 });
        REQUIRE_EQ(run("mla_attn", a), RAD_OK);
        CHECK_EQ(out.at(0), -127.0f * f16_to_f32(f32_to_f16(0.3333f)));
        CHECK_EQ(out.at(d / 2), 127.0f * f16_to_f32(f32_to_f16(0.001f)));
        put(0, 0, -127, 0, 0.125f);
        REQUIRE_EQ(run("mla_attn", a), RAD_OK);
        CHECK_EQ(out.at(0), 0);
        CHECK_EQ(out.at(d / 2), -15.875f);
        len.n({ 0 });
        REQUIRE_EQ(run("mla_attn", a), RAD_OK);
        for (int64_t c = 0; c < d; ++c) CHECK_EQ(out.at(c), 0);
        len.n({ 2 });
        bt.n({ -1, 99 });
        REQUIRE_EQ(run("mla_attn", a), RAD_OK);
        for (int64_t c = 0; c < d; ++c) CHECK_EQ(out.at(c), 0);
    }
}

TEST(mla_attention_reads_a_latent_written_by_the_i8_kv_store) {
    constexpr int64_t D = 512, HD = D / 2, BS = 4;
    T k(RAD_BF16, { BS, 1, HD }), v(RAD_BF16, { BS, 1, HD });
    T slots(RAD_I32, { BS }), kv(RAD_I8, { 2, 1, BS, D + 4 });
    for (int64_t t = 0; t < BS; ++t)
        for (int64_t c = 0; c < HD; ++c) {
            st_dt(RAD_BF16, k.t.data, t * HD + c, (float)(t + 1));
            st_dt(RAD_BF16, v.t.data, t * HD + c, (float)(-2 * (t + 1)));
        }
    slots.n({ 4, 5, 6, 7 });
    A store;
    store.t(k).t(v).t(slots).t(kv).i("M", BS).i("head_dim", HD).i("n_head_kv", 1)
         .i("block_size", BS).s("kv_dtype", "i8");
    REQUIRE_EQ(run("kv_store", store), RAD_OK);
    T q(RAD_F32, { 1, 1, D }), bt(RAD_I32, { 1, 1 }), len(RAD_I32, { 1 });
    T out(RAD_F32, { 1, 1, D });
    bt.n({ 1 });
    len.n({ BS });
    A a;
    a.t(q).t(kv).t(bt).t(len).t(out).i("M", 1).i("latent_dim", D).i("heads", 1)
     .i("blocks", 1).i("block_size", BS).d("scale", 0.0625).s("dtype", "f32").s("kv_dtype", "i8");
    REQUIRE_EQ(run("mla_attn", a), RAD_OK);
    float want[2] = {};
    for (int t = 0; t < BS; ++t) {
        want[0] += 127.0f * f16_to_f32(f32_to_f16((float)(t + 1) / 127.0f));
        want[1] -= 127.0f * f16_to_f32(f32_to_f16((float)(2 * (t + 1)) / 127.0f));
    }
    for (int64_t c = 0; c < D; ++c) CHECK_EQ(out.at(c), want[c >= HD] / BS);
}

TEST(mla_i8_latent_refuses_a_missing_scale_plane_odd_dimension_or_overlapping_rows) {
    T q(RAD_F32, { 1, 1, 512 }), kv(RAD_I8, { 1, 1, 4, 516 });
    T bt(RAD_I32, { 1, 1 }), len(RAD_I32, { 1 }), out(RAD_F32, { 1, 1, 512 });
    len.n({ 1 });
    std::fill(out.mem.begin(), out.mem.end(), 0x5a);
    const auto before = out.mem;
    auto refused = [&](RadTensor cache, int64_t d, int rc) {
        A a;
        a.t(q).t(kv).t(bt).t(len).t(out).i("M", 1).i("latent_dim", d).i("heads", 1)
         .i("blocks", 1).i("block_size", 4).d("scale", 1).s("dtype", "f32").s("kv_dtype", "i8");
        a.ts[0].shape[2] = a.ts[4].shape[2] = d;
        a.ts[1] = cache;
        CHECK_EQ(run("mla_attn", a), rc);
        CHECK(out.mem == before);
    };
    RadTensor bad = kv.t;
    bad.shape[3] = 512;
    refused(bad, 512, RAD_E_SHAPE);
    bad = kv.t;
    bad.shape[3] = 515;
    refused(bad, 511, RAD_E_SHAPE);
    bad = kv.t;
    bad.stride[3] = 2;
    refused(bad, 512, RAD_E_STRIDE);
    bad = kv.t;
    bad.stride[2] = 515;
    refused(bad, 512, RAD_E_STRIDE);
    bad = kv.t;
    bad.stride[0] = 4 * 516 - 1;
    refused(bad, 512, RAD_E_STRIDE);
}

TEST(mla_attention_reads_a_rotated_int6_latent_cache) {
    constexpr int64_t D = 512, HD = D / 2, BS = 4, ROW = 388;
    static_assert(ROW == (D / 2) * 6 / 4 + 4, "i6r's row at GLM's latent");
    /* Deterministic, O(1) values; the rows go through the codec, so the expectation is the
     * attention over the decoded latent, not over the input. */
    std::vector<float> lat((size_t)(BS * D));
    for (int64_t i = 0; i < BS * D; ++i)
        lat[(size_t)i] = std::sin(0.37f * (float)i) * (1.0f + (float)(i % 7) * 0.1f);
    T kv(RAD_I6R, { 1, 1, BS, ROW });
    std::vector<float> dec((size_t)(BS * D));
    for (int64_t t = 0; t < BS; ++t) {
        uint8_t* row = kv.mem.data() + t * ROW;
        rad_kvr_put(row, (int)HD, 6, 0, lat.data() + t * D);
        rad_kvr_put(row, (int)HD, 6, 1, lat.data() + t * D + HD);
        rad_kvr_get(row, (int)HD, 6, 0, dec.data() + t * D);
        rad_kvr_get(row, (int)HD, 6, 1, dec.data() + t * D + HD);
    }
    T q(RAD_F32, { 1, 1, D });
    for (int64_t c = 0; c < D; ++c) q.set(c, std::cos(0.11f * (float)c));
    T bt(RAD_I32, { 1, 1 }); bt.n({ 0 });
    T len(RAD_I32, { 1 }); len.n({ BS });
    T out(RAD_F32, { 1, 1, D });
    A a;
    a.t(q).t(kv).t(bt).t(len).t(out).i("M", 1).i("latent_dim", D).i("heads", 1)
     .i("blocks", 1).i("block_size", BS).d("scale", 0.0625).s("dtype", "f32")
     .s("kv_dtype", "i6r");
    REQUIRE_EQ(run("mla_attn", a), RAD_OK);
    const double scale = 0.0625;
    double score[BS], mx = -INFINITY;
    for (int64_t t = 0; t < BS; ++t) {
        double s = 0;
        for (int64_t c = 0; c < D; ++c) s += (double)q.at(c) * dec[(size_t)(t * D + c)];
        score[t] = s * scale;
        mx = std::max(mx, score[t]);
    }
    double want[D] = {}, den = 0;
    for (int64_t t = 0; t < BS; ++t) {
        const double w = std::exp(score[t] - mx);
        den += w;
        for (int64_t c = 0; c < D; ++c) want[c] += w * dec[(size_t)(t * D + c)];
    }
    /* Same order of summation as the reference: the channels in ascending order, f32. */
    for (int64_t c = 0; c < D; ++c) CHECK_NEAR(out.at(c), want[c] / den, 1e-5);

    /* And the loss against the exact latent, so the cache's width is measured here too. Every
     * value is a 64-level midrise code, so the read-back attention is close but not identical. */
    double got = 0, err = 0;
    for (int64_t c = 0; c < D; ++c) {
        double e = 0;
        for (int64_t t = 0; t < BS; ++t) e += dec[(size_t)(t * D + c)];
        got += e * e;
    }
    for (int64_t c = 0; c < D; ++c) {
        double e = 0;
        for (int64_t t = 0; t < BS; ++t)
            e += (double)lat[(size_t)(t * D + c)] - dec[(size_t)(t * D + c)];
        err += e * e;
    }
    CHECK(std::sqrt(err) < 0.05 * std::sqrt(got));
}

TEST(mla_latent_shape_keeps_queries_wide_and_appends_only_cache_metadata_bytes) {
    const RadKernelInfo* k = kern("mla_attn");
    REQUIRE(k && k->opd_shape);
    for (const char* cache : { "", "bf16", "fp8_e4m3", "i8", "i6r", "i4r" }) {
        A a;
        a.i("M", 3).i("latent_dim", 512).i("heads", 16).i("blocks", 2).i("block_size", 4)
         .d("scale", 0.0625).s("dtype", "bf16");
        if (*cache) a.s("kv_dtype", cache);
        const RadArgs* args = a.get();
        RadOpdDesc q{}, kv{}, out{};
        REQUIRE_EQ(k->opd_shape(args->p, args->n_p, 0, &q), RAD_OK);
        REQUIRE_EQ(k->opd_shape(args->p, args->n_p, 1, &kv), RAD_OK);
        REQUIRE_EQ(k->opd_shape(args->p, args->n_p, 4, &out), RAD_OK);
        CHECK_EQ(q.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(out.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(q.shape[2], 512LL);
        CHECK_EQ(out.shape[2], 512LL);
        CHECK_EQ(kv.rank, 4u);
        CHECK_EQ(kv.shape[0], 6LL);
        CHECK_EQ(kv.shape[2], 4LL);
        const bool i8 = !std::strcmp(cache, "i8");
        const bool i6r = !std::strcmp(cache, "i6r");
        const bool i4r = !std::strcmp(cache, "i4r");
        const uint32_t want_dt = i8 ? (uint32_t)RAD_I8 : i6r ? (uint32_t)RAD_I6R
                               : i4r ? (uint32_t)RAD_I4R
                               : !std::strcmp(cache, "fp8_e4m3") ? (uint32_t)RAD_F8E4M3
                                                                 : (uint32_t)RAD_BF16;
        CHECK_EQ(kv.dtype, want_dt);
        const int64_t want_row = i6r ? 388 : i4r ? 260 : i8 ? 516 : 512;
        CHECK_EQ(kv.shape[3], want_row);
    }
    A odd;
    odd.i("M", 1).i("latent_dim", 511).i("heads", 1).i("blocks", 1).i("block_size", 4)
       .d("scale", 1).s("dtype", "bf16").s("kv_dtype", "i8");
    const RadArgs* args = odd.get();
    RadOpdDesc kv{};
    CHECK_EQ(k->opd_shape(args->p, args->n_p, 1, &kv), RAD_E_UNSUPPORTED);
    /* An even latent whose halves are not a power-of-two head width: 510 -> 255. */
    A halved;
    halved.i("M", 1).i("latent_dim", 510).i("heads", 1).i("blocks", 1).i("block_size", 4)
          .d("scale", 1).s("dtype", "bf16").s("kv_dtype", "i6r");
    args = halved.get();
    CHECK_EQ(k->opd_shape(args->p, args->n_p, 1, &kv), RAD_E_UNSUPPORTED);
}

TEST(dsa_score_relu_is_per_head_before_signed_weights_and_masks_invalid_history) {
    T q(RAD_F8E4M3, { 2, 2, 2 }), qs(RAD_F32, { 2, 2 }), gate(RAD_F32, { 2, 2 });
    T k(RAD_F8E4M3, { 3, 2 }), ks(RAD_F32, { 3 }), bt(RAD_I32, { 2, 3 });
    T cu(RAD_I32, { 3 }), nc(RAD_I32, { 2 }), out(RAD_F32, { 2, 3 });
    q.f({ 1, 0, 0, 1, -1, 0, 0, -1 });
    qs.f({ 2, 0.5, 1, 1 });
    gate.f({ -1, 4, 2, -1 });
    k.f({ 1, -1, 2, 3, -2, -4 });
    ks.f({ 0.25, 0.5, 1 });
    bt.n({ 0, 1, -1, 2, 0, 1 });
    cu.n({ 0, 1, 2 });
    nc.n({ 2, 1 });
    A a;
    a.t(q)
        .t(qs)
        .t(gate)
        .t(k)
        .t(ks)
        .t(bt)
        .t(cu)
        .t(nc)
        .t(out)
        .i("M", 9)
        .i("n", 2)
        .i("heads", 2)
        .i("blocks", 3)
        .i("seqs", 2)
        .s("dtype", "fp8_e4m3");
    REQUIRE_EQ(run("dsa_score", a), RAD_OK);
    CHECK_EQ(out.at(0), -0.25f);
    CHECK_EQ(out.at(1), 0.5f);
    CHECK_EQ(out.at(3), 0);
    for (int i : { 2, 4, 5 }) CHECK_EQ(out.at(i), -INFINITY);
    bt.n({ 99, 1, -1, 2, 0, 1 });
    REQUIRE_EQ(run("dsa_score", a), RAD_OK);
    CHECK_EQ(out.at(0), -INFINITY);
}

TEST(dsa_score_row_part_scores_its_run_of_rows_and_rebases_cu) {
    T q(RAD_F8E4M3, { 2, 2, 2 }), qs(RAD_F32, { 2, 2 }), gate(RAD_F32, { 2, 2 });
    T k(RAD_F8E4M3, { 3, 2 }), ks(RAD_F32, { 3 }), bt(RAD_I32, { 2, 3 });
    T cu(RAD_I32, { 3 }), nc(RAD_I32, { 2 }), out(RAD_F32, { 1, 3 }), cu_part(RAD_I32, { 3 });
    q.f({ 1, 0, 0, 1, -1, 0, 0, -1 });
    qs.f({ 2, 0.5, 1, 1 });
    gate.f({ -1, 4, 2, -1 });
    k.f({ 1, -1, 2, 3, -2, -4 });
    ks.f({ 0.25, 0.5, 1 });
    bt.n({ 0, 1, -1, 2, 0, 1 });
    cu.n({ 0, 1, 2 });
    nc.n({ 2, 1 });
    A a;
    a.t(q).t(qs).t(gate).t(k).t(ks).t(bt).t(cu).t(nc).t(out).t(cu_part);
    a.i("M", 1).i("n", 2).i("heads", 2).i("blocks", 3).i("seqs", 2).s("dtype", "fp8_e4m3");
    a.i("row_part", 1);
    REQUIRE_EQ(run("dsa_score", a), RAD_OK);
    CHECK_EQ(out.at(0), 0);
    CHECK_EQ(out.at(1), -INFINITY);
    CHECK_EQ(out.at(2), -INFINITY);
    CHECK_EQ(cu_part.at(0), -1);
    CHECK_EQ(cu_part.at(1), 0);
    CHECK_EQ(cu_part.at(2), 1);
    /* Part 2 of one-row runs is past the step: no sequence holds its row. */
    T q3(RAD_F8E4M3, { 3, 2, 2 }), qs3(RAD_F32, { 3, 2 }), gate3(RAD_F32, { 3, 2 });
    q3.f({ 1, 0, 0, 1, -1, 0, 0, -1, 1, 1, 1, 1 });
    qs3.f({ 2, 0.5, 1, 1, 1, 1 });
    gate3.f({ -1, 4, 2, -1, 1, 1 });
    A past;
    past.t(q3).t(qs3).t(gate3).t(k).t(ks).t(bt).t(cu).t(nc).t(out).t(cu_part);
    past.i("M", 1).i("n", 2).i("heads", 2).i("blocks", 3).i("seqs", 2).s("dtype", "fp8_e4m3");
    past.i("row_part", 2);
    REQUIRE_EQ(run("dsa_score", past), RAD_OK);
    for (int i : { 0, 1, 2 }) CHECK_EQ(out.at(i), -INFINITY);
    CHECK_EQ(cu_part.at(2), 0);
    /* A part needs query rows for its whole run. */
    A short_q;
    short_q.t(q).t(qs).t(gate).t(k).t(ks).t(bt).t(cu).t(nc).t(out).t(cu_part);
    short_q.i("M", 1).i("n", 2).i("heads", 2).i("blocks", 3).i("seqs", 2).s("dtype", "fp8_e4m3");
    short_q.i("row_part", 2);
    CHECK_EQ(run("dsa_score", short_q), RAD_E_SHAPE);
}

TEST(kda_anchor_replays_only_the_accepted_prefix_of_the_previous_window) {
    constexpr int D = 128;
    for (int accepted : { 1, 2, 3 }) {
        T q(RAD_BF16, { 3, 1, D }), k(RAD_BF16, { 3, 1, D }), v(RAD_BF16, { 3, 1, D }),
            g(RAD_BF16, { 3, 1, D });
        T beta(RAD_BF16, { 3, 1 }), al(RAD_F32, { 1 }), bias(RAD_F32, { D });
        T anchor(RAD_F32, { 2, 1, D, D }), candidate(RAD_F32, { 3, 1, D, D });
        T ai(RAD_I32, { 1, 6 }), ci(RAD_I32, { 1, 3 }), cu(RAD_I32, { 2 }), na(RAD_I32, { 1 }),
            init(RAD_I32, { 1 });
        T ao(RAD_BF16, { 3, 1, D }), co(RAD_BF16, { 3, 1, D });
        std::vector<float> values(3 * D);
        for (int j = 0; j < 3 * D; ++j) values[j] = (float)(j % 17 - 8) * 0.125f;
        q.f(values);
        v.f(values);
        for (int j = 0; j < 3 * D; ++j) values[j] = (float)(j % 11 - 5) * 0.25f;
        k.f(values);
        g.f(std::vector<float>(3 * D, 0));
        beta.f({ 0, 0.5f, -0.5f });
        al.f({ 0 });
        bias.f(std::vector<float>(D, -1));
        anchor.f(std::vector<float>(2 * D * D, 0));
        candidate.f(std::vector<float>(3 * D * D, 0));
        ai.n({ 0, 0, 0, 1, 1, 1 });
        ci.n({ 0, 1, 2 });
        cu.n({ 0, 3 });
        na.n({ 1 });
        init.n({ 1 });
        A a;
        a.t(q)
            .t(k)
            .t(v)
            .t(g)
            .t(beta)
            .t(al)
            .t(bias)
            .t(anchor)
            .t(ai)
            .t(cu)
            .t(na)
            .t(init)
            .t(ao)
            .i("M", 3)
            .i("heads", 1)
            .i("head_k", D)
            .i("head_v", D)
            .d("lower_bound", -5)
            .d("scale", 1.0 / std::sqrt(128.0))
            .d("l2_eps", 1e-6)
            .s("mode", "verify")
            .s("dtype", "bf16")
            .s("state_form", "anchor");
        A c;
        c.t(q)
            .t(k)
            .t(v)
            .t(g)
            .t(beta)
            .t(al)
            .t(bias)
            .t(candidate)
            .t(ci)
            .t(cu)
            .t(na)
            .t(init)
            .t(co)
            .i("M", 3)
            .i("heads", 1)
            .i("head_k", D)
            .i("head_v", D)
            .d("lower_bound", -5)
            .d("scale", 1.0 / std::sqrt(128.0))
            .d("l2_eps", 1e-6)
            .s("mode", "verify")
            .s("dtype", "bf16");
        REQUIRE_EQ(run("kda_update", a), RAD_OK);
        REQUIRE_EQ(run("kda_update", c), RAD_OK);
        for (int j = 0; j < 3 * D; ++j) CHECK_EQ(ao.at(j), co.at(j));
        for (int j = 0; j < D * D; ++j) CHECK_EQ(anchor.at(j), 0);
        std::vector<float> committed(D * D);
        for (int j = 0; j < D * D; ++j) committed[j] = candidate.at((accepted - 1) * D * D + j);
        na.n({ accepted });
        REQUIRE_EQ(run("kda_update", a), RAD_OK);
        REQUIRE_EQ(run("kda_update", c), RAD_OK);
        for (int j = 0; j < 3 * D; ++j) CHECK_EQ(ao.at(j), co.at(j));
        for (int j = 0; j < D * D; ++j) CHECK_EQ(anchor.at(j), committed[j]);
        const auto saved = anchor.mem;
        na.n({ 4 });
        CHECK_EQ(run("kda_update", a), RAD_E_SHAPE);
        CHECK(anchor.mem == saved);
    }
}

TEST(mla_projects_the_key_and_value_halves_with_opposite_orientations) {
    T q(RAD_BF16, { 1, 2, 2 }), w(RAD_BF16, { 8, 3 }), latent(RAD_BF16, { 1, 2, 3 }),
        out(RAD_BF16, { 1, 2, 2 });
    q.f({ 2, -1, 3, 1 });
    w.f({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1, 0, 1, 2, 0, -2, 2, 3, 4, 5, 6, 7 });
    A a;
    a.t(q)
        .t(w)
        .t(latent)
        .i("M", 7)
        .i("heads", 2)
        .i("head_dim", 2)
        .i("latent_dim", 3)
        .s("mode", "absorb")
        .s("dtype", "bf16");
    REQUIRE_EQ(run("mla_project", a), RAD_OK);
    CHECK_EQ(latent.at(0), -2);
    CHECK_EQ(latent.at(1), -1);
    CHECK_EQ(latent.at(2), 0);
    CHECK_EQ(latent.at(3), -1);
    CHECK_EQ(latent.at(4), 0);
    CHECK_EQ(latent.at(5), 1);
    A b;
    b.t(latent)
        .t(w)
        .t(out)
        .i("M", 7)
        .i("heads", 2)
        .i("head_dim", 2)
        .i("latent_dim", 3)
        .s("mode", "expand")
        .s("dtype", "bf16");
    REQUIRE_EQ(run("mla_project", b), RAD_OK);
    CHECK_EQ(out.at(0), -22);
    CHECK_EQ(out.at(1), -31);
    CHECK_EQ(out.at(2), 2);
    CHECK_EQ(out.at(3), 2);
    auto flatten = [](RadTensor& t) {
        t.rank = 2;
        t.shape[1] *= t.shape[2];
        t.stride[1] = t.stride[2];
    };
    flatten(a.ts[0]);
    flatten(a.ts[2]);
    REQUIRE_EQ(run("mla_project", a), RAD_OK);
    flatten(b.ts[0]);
    flatten(b.ts[2]);
    REQUIRE_EQ(run("mla_project", b), RAD_OK);
    CHECK_EQ(out.at(0), -22);
    CHECK_EQ(out.at(1), -31);
    CHECK_EQ(out.at(2), 2);
    CHECK_EQ(out.at(3), 2);
}

TEST(moe_gather_preserves_f32_mixture_weights_between_bf16_expert_outputs) {
    T experts(RAD_BF16, { 2, 1 }), weights(RAD_F32, { 1, 2 }), sorted(RAD_I32, { 2 }),
        out(RAD_BF16, { 1, 1 });
    experts.f({ 1024, -1024 });
    weights.f({ 1.0f + 1.0f / 8192, 1 });
    sorted.n({ 0, 1 });
    A a;
    a.t(experts)
        .t(weights)
        .t(sorted)
        .tnull()
        .tnull()
        .t(out)
        .i("M", 1)
        .i("n", 1)
        .i("top_k", 2)
        .s("dtype", "bf16");
    REQUIRE_EQ(run("moe_gather", a), RAD_OK);
    CHECK_EQ(out.at(0), 0.125f);
}

TEST(dsa_query_normalizes_the_rotation_and_rounds_power_of_two_scales) {
    T x(RAD_BF16, { 1, 4 }), q(RAD_F8E4M3, { 1, 4 }), scale(RAD_F32, { 1, 1 });
    A a;
    a.t(x).t(q).t(scale).i("M", 7).i("n", 4).s("dtype", "bf16");
    x.f({ 3, 4, 7, 7 });
    REQUIRE_EQ(run("dsa_query", a), RAD_OK);
    CHECK_EQ(scale.at(0), 1.0f / 32);
    CHECK_EQ(q.at(0), 320);
    CHECK_EQ(q.at(1), -16);
    CHECK_EQ(q.at(2), -112);
    CHECK_EQ(q.at(3), -16);
    for (float v : { 0.0f, 224.0f, 225.0f }) {
        x.f({ v, v, v, v });
        REQUIRE_EQ(run("dsa_query", a), RAD_OK);
        CHECK_EQ(scale.at(0), v == 0 ? std::ldexp(1.0f, -22) : v == 224 ? 1.0f : 2.0f);
        CHECK_EQ(q.at(0), v == 0 ? 0 : v == 224 ? 448 : 224);
        for (int d = 1; d < 4; ++d) CHECK_EQ(q.at(d), 0);
    }
}

TEST(f32_projection_preserves_small_weight_differences_and_output_bits) {
    T x(RAD_BF16, { 1, 2 }), w(RAD_F32, { 2, 2 }), y(RAD_F32, { 1, 2 });
    x.f({ 1, -1 });
    w.f({ 1.0001f, 1.0f, 2.0002f, 2.0f });
    A a;
    a.t(x).t(w).t(y).i("M", 7).i("N", 2).i("K", 2).s("dtype", "bf16");
    REQUIRE_EQ(run("gemm_nt_f32", a), RAD_OK);
    CHECK_EQ(y.at(0), 1.0001f - 1.0f);
    CHECK_EQ(y.at(1), 2.0002f - 2.0f);
}

TEST(dsa_pool_writes_paged_codes_and_scales_and_the_scorer_reads_them) {
    T kg(RAD_BF16, { 12, 256 }), ape(RAD_F32, { 4, 128 }), q(RAD_F8E4M3, { 3, 128 }),
        scales(RAD_F32, { 3, 1 });
    T pages(RAD_I32, { 3 }), cache(RAD_U8, { 4, 1, 4, 34 });
    std::vector<float> input(12 * 256, 0);
    for (int r = 0; r < 12; ++r)
        for (int d = 0; d < 128; ++d) input[r * 256 + d] = 1;
    kg.f(input);
    ape.f(std::vector<float>(512, 0));
    pages.n({ 2, -1, 9 });
    std::fill(cache.mem.begin(), cache.mem.end(), 0xa5);
    A pool;
    pool.t(kg)
        .t(ape)
        .t(q)
        .t(scales)
        .t(pages)
        .t(cache)
        .i("M", 3)
        .i("n", 128)
        .i("ratio", 4)
        .s("dtype", "bf16");
    REQUIRE_EQ(run("dsa_pool", pool), RAD_OK);
    for (int i = 0; i < 4 * 136; ++i)
        if (i >= 2 * 136 && i < 2 * 136 + 128)
            CHECK_EQ(cache.mem[i], q.mem[i - 2 * 136]);
        else if (i < 2 * 136 + 128 || i >= 2 * 136 + 132)
            CHECK_EQ(cache.mem[i], 0xa5);
    float stored = 0;
    std::memcpy(&stored, cache.mem.data() + 2 * 136 + 128, sizeof(stored));
    CHECK_EQ(stored, scales.at(0));
    T query(RAD_F8E4M3, { 1, 32, 128 }), qs(RAD_F32, { 1, 32 }), gate(RAD_F32, { 1, 32 });
    query.f(std::vector<float>(32 * 128, 1));
    qs.f(std::vector<float>(32, 1));
    gate.f(std::vector<float>(32, 1));
    T bt(RAD_I32, { 1, 3 }), cu(RAD_I32, { 2 }), nc(RAD_I32, { 1 }), out(RAD_F32, { 1, 3 });
    bt.n({ 2, -1, 9 });
    cu.n({ 0, 1 });
    nc.n({ 3 });
    A score;
    score.t(query)
        .t(qs)
        .t(gate)
        .t(cache)
        .tnull()
        .t(bt)
        .t(cu)
        .t(nc)
        .t(out)
        .i("M", 1)
        .i("n", 128)
        .i("heads", 32)
        .i("blocks", 3)
        .i("seqs", 1)
        .s("dtype", "fp8_e4m3");
    REQUIRE_EQ(run("dsa_score", score), RAD_OK);
    CHECK_EQ(out.at(0), 5.5f);
    CHECK(std::isinf(out.at(1)) && out.at(1) < 0);
    CHECK(std::isinf(out.at(2)) && out.at(2) < 0);
}

TEST(dsa_pool_uses_channel_gates_bf16_boundaries_and_power_of_two_scales) {
    T kg(RAD_BF16, { 2, 8 }), ape(RAD_F32, { 2, 4 }), q(RAD_F8E4M3, { 1, 4 }),
        scale(RAD_F32, { 1, 1 });
    kg.f({ 0, 2, 4, 6, 0, 0, 0, 0, 4, 6, 8, 10, 0, 0, 0, 0 });
    ape.f({ 0, 0, 0, 0, std::log(3.0f), 0, std::log(3.0f), -std::log(3.0f) });
    A a;
    a.t(kg).t(ape).t(q).t(scale).i("M", 7).i("n", 4).i("ratio", 2).s("dtype", "bf16");
    REQUIRE_EQ(run("dsa_pool", a), RAD_OK);
    // Pooled [3,4,7,7]; H4/sqrt(4) = [10.5,-.5,-3.5,-.5].
    // 10.5*32=336 is the FP8 midpoint 320/352, rounded to even 320.
    CHECK_EQ(scale.at(0), 1.0f / 32);
    CHECK_EQ(q.at(0), 320);
    CHECK_EQ(q.at(1), -16);
    CHECK_EQ(q.at(2), -112);
    CHECK_EQ(q.at(3), -16);
    ape.f(std::vector<float>(8, 0));
    for (float key : { 0.0f, 224.0f, 225.0f }) {
        kg.f({ key, key, key, key, 0, 0, 0, 0, key, key, key, key, 0, 0, 0, 0 });
        REQUIRE_EQ(run("dsa_pool", a), RAD_OK);
        CHECK_EQ(scale.at(0), key == 0 ? std::ldexp(1.0f, -22) : key == 224 ? 1.0f : 2.0f);
        CHECK_EQ(q.at(0), key == 0 ? 0 : key == 224 ? 448 : 224);
        for (int i = 1; i < 4; ++i) CHECK_EQ(q.at(i), 0);
    }
}

TEST(swiglu_clamping_is_asymmetric_and_precedes_the_activation) {
    T gu(RAD_F32, { 1, 12 }), y(RAD_F32, { 1, 6 });
    gu.f({ -20, -2, 0, 2, 10, 20, -20, 20, 20, -20, 20, 20 });
    A a;
    a.t(gu).t(y).i("M", 9).i("n", 6).d("limit", 10).s("dtype", "f32");
    REQUIRE_EQ(run("swiglu_clamped", a), RAD_OK);
    const float gate[] = { -20, -2, 0, 2, 10, 10 }, up[] = { -10, 10, 10, -10, 10, 10 };
    for (int i = 0; i < 6; ++i)
        CHECK_NEAR(y.at(i), (gate[i] / (1 + std::exp(-gate[i]))) * up[i], 1e-5);
    CHECK(y.at(0) > 0 && y.at(0) < 1e-5); // a negative gate must not clamp to -10
    CHECK_EQ(y.at(4), y.at(5));
    A bad;
    bad.t(gu).t(y).i("M", 1).i("n", 6).d("limit", 0).s("dtype", "f32");
    CHECK_EQ(run("swiglu_clamped", bad), RAD_E_SHAPE);
}

/* Mistral's clamped ReLU^2 against torch (tests/gen/mk_relu2_clamped_vectors.py, c = 16): the
 * one-rounding form (ML5/mlp.py, dense and shared expert) and, with `round` 1, the routed-expert
 * reference that rounds the clamp to bf16 before squaring (ML5/moe.py:195-199). bf16 in and out,
 * compared bit for bit; then the f32 form against the formula and the refusals. */
TEST(op_relu2_clamped_matches_torch) {
    /* 96 inputs; the two forms differ in 22 outputs. */
    static const uint16_t kIn[] = {
        0x0000, 0x8000, 0x3a83, 0xba83, 0x3f00, 0x3f80, 0x4040, 0x40f0, 0x4140, 0x4170,
        0x4180, 0x4188, 0x41a0, 0x41c0, 0x41fc, 0x4220, 0x4280, 0xc180, 0xc280, 0x3580,
        0x415e, 0x4117, 0xc21f, 0x4242, 0xc08c, 0x422d, 0x4241, 0x4200, 0xc25e, 0x40d9,
        0x41d1, 0x420a, 0xc198, 0xc1db, 0xc1ef, 0x41ce, 0xc183, 0x41e7, 0x409e, 0x4143,
        0xc22f, 0xc1f5, 0xc054, 0x40e8, 0x4219, 0x41e1, 0xbf07, 0xc198, 0xc245, 0x4160,
        0x426f, 0x41f3, 0xc228, 0x41cf, 0xc238, 0xc24f, 0x41e8, 0xbffe, 0xc1e2, 0xc183,
        0xc253, 0xc23a, 0xc23e, 0xbf8e, 0x4112, 0xbd18, 0x40d9, 0xc0ab, 0x40e5, 0xc06a,
        0xc0a6, 0xc075, 0xc055, 0x40a3, 0x40a1, 0x4074, 0x4116, 0x4078, 0x3fc9, 0x401e,
        0x40f5, 0xbf09, 0x401e, 0xbd27, 0xc125, 0xc14e, 0xc010, 0xc0af, 0x3f32, 0xc08d,
        0x4028, 0xbfa2, 0xc074, 0xbff3, 0xbff6, 0x4086 };
    static const uint16_t kFused[] = {
        0x0000, 0x0000, 0x3586, 0x0000, 0x3e80, 0x3f7f, 0x410d, 0x4244, 0x42cf, 0x430a,
        0x4314, 0x431e, 0x4338, 0x4352, 0x436d, 0x4379, 0x4380, 0x0000, 0x0000, 0x2b80,
        0x42fb, 0x4290, 0x0000, 0x437e, 0x0000, 0x437b, 0x437e, 0x436e, 0x0000, 0x4224,
        0x435c, 0x4373, 0x0000, 0x0000, 0x0000, 0x435a, 0x0000, 0x4366, 0x41b7, 0x42d3,
        0x0000, 0x0000, 0x0000, 0x4238, 0x4378, 0x4363, 0x0000, 0x0000, 0x0000, 0x42fe,
        0x437f, 0x436a, 0x0000, 0x435b, 0x0000, 0x0000, 0x4366, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x4288, 0x0000, 0x4224, 0x0000, 0x4234, 0x0000,
        0x0000, 0x0000, 0x0000, 0x41c2, 0x41be, 0x4160, 0x428e, 0x4167, 0x401d, 0x40c0,
        0x424b, 0x0000, 0x40c0, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x3ef7, 0x0000,
        0x40d9, 0x0000, 0x0000, 0x0000, 0x0000, 0x4186 };
    static const uint16_t kRouted[] = {
        0x0000, 0x0000, 0x3586, 0x0000, 0x3e80, 0x3f80, 0x410d, 0x4244, 0x42d0, 0x430a,
        0x4315, 0x431e, 0x4338, 0x4352, 0x436c, 0x437a, 0x4380, 0x0000, 0x0000, 0x2b80,
        0x42fa, 0x4290, 0x0000, 0x437e, 0x0000, 0x437c, 0x437e, 0x436e, 0x0000, 0x4224,
        0x435b, 0x4372, 0x0000, 0x0000, 0x0000, 0x435a, 0x0000, 0x4367, 0x41b7, 0x42d2,
        0x0000, 0x0000, 0x0000, 0x4238, 0x4378, 0x4363, 0x0000, 0x0000, 0x0000, 0x42fd,
        0x4380, 0x436a, 0x0000, 0x435b, 0x0000, 0x0000, 0x4367, 0x0000, 0x0000, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x4288, 0x0000, 0x4224, 0x0000, 0x4235, 0x0000,
        0x0000, 0x0000, 0x0000, 0x41c3, 0x41be, 0x415f, 0x428e, 0x4167, 0x401c, 0x40c1,
        0x424b, 0x0000, 0x40c1, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x3ef8, 0x0000,
        0x40da, 0x0000, 0x0000, 0x0000, 0x0000, 0x4186 };
    const int64_t n = (int64_t)(sizeof kIn / sizeof kIn[0]);
    auto bf = [](uint16_t u) { uint32_t w = (uint32_t)u << 16; float f; std::memcpy(&f, &w, 4); return f; };
    T x(RAD_BF16, { 2, n / 2 });
    for (int64_t i = 0; i < n; ++i) x.set(i, bf(kIn[i]));
    for (int rnd = 0; rnd < 2; ++rnd) {
        T y(RAD_BF16, { 2, n / 2 });
        A a;
        a.t(x).t(y).i("M", 2).i("n", n / 2).d("limit", 16).s("dtype", "bf16");
        if (rnd) a.i("round", 1);
        REQUIRE_EQ(run("relu2_clamped", a), RAD_OK);
        const uint16_t* want = rnd ? kRouted : kFused;
        int bad = 0;
        for (int64_t i = 0; i < n; ++i)
            if (y.at(i) != bf(want[i])) {
                if (++bad <= 4)
                    fprintf(stderr, "    relu2_clamped round=%d [%lld] x=%g: %g, torch %g\n", rnd,
                            (long long)i, bf(kIn[i]), y.at(i), bf(want[i]));
            }
        CHECK_EQ(bad, 0);
    }
    /* f32 throughout: the formula, saturation at limit^2, and nothing below zero. */
    T xf(RAD_F32, { 1, 5 }), yf(RAD_F32, { 1, 5 });
    xf.f({ -3, 0, 0.25f, 4, 1000 });
    A f;
    f.t(xf).t(yf).i("M", 1).i("n", 5).d("limit", 2).s("dtype", "f32");
    REQUIRE_EQ(run("relu2_clamped", f), RAD_OK);
    CHECK_EQ(yf.at(0), 0.0f);
    CHECK_EQ(yf.at(1), 0.0f);
    CHECK_NEAR(yf.at(2), std::pow(2 * std::tanh(0.125f), 2.0f), 1e-7);
    CHECK_NEAR(yf.at(3), std::pow(2 * std::tanh(2.0f), 2.0f), 1e-6);
    CHECK_EQ(yf.at(4), 4.0f);
    A bad;
    bad.t(xf).t(yf).i("M", 1).i("n", 5).d("limit", 0).s("dtype", "f32");
    CHECK_EQ(run("relu2_clamped", bad), RAD_E_SHAPE);
}

/* NemoChonk's latent shortcut MoE (arch/mistrallarge5/rad_block_latent_moe.h), op by op in libref in the
 * order and with the parameters the block declares, against torch at a toy geometry
 * (tests/gen/mk_mistrallarge5_moe_golden.py; nemochonk-ref spec moe.md §4): the F32 router over the
 * shortcut, the BF16 down projection, MXFP8 latent codes, MXFP4 w1 (low nibble = even element,
 * E8M0 per 32), the bf16-rounded clamp at 16, MXFP4 w2, the f32-weighted gather, the latent norm,
 * the up projection, the f32 clamped shared expert and the combine. Inputs and weights come from
 * one LCG both sides run; the golden holds the outputs. Routing must match exactly; the bf16
 * planes within two ulps (the GEMMs' summation order differs from numpy's). */
TEST(op_mistrallarge5_latent_moe_chain_matches_torch) {
    using namespace mistrallarge5_golden;
    uint32_t st = kSeed;
    auto uni = [&](float r) {
        const float u = (float)(lcg32(st) >> 8) * (1.0f / 16777216.0f);
        return (u * 2.0f - 1.0f) * r;
    };
    auto fill = [&](T& t, int64_t n, float r) { for (int64_t i = 0; i < n; ++i) t.set(i, uni(r)); };
    const int64_t E2 = kE / 2, TK = kT * kK;
    T sc(RAD_BF16, { kT, kH }), in(RAD_BF16, { kT, kH }), gate(RAD_F32, { kE, kH });
    T bias(RAD_F32, { kE }), down(RAD_BF16, { kL, kH });
    fill(sc, kT * kH, 2.0f);
    fill(in, kT * kH, 2.0f);
    for (int64_t i = 0; i < kE * kH; ++i) gate.set(i, round_dt(RAD_BF16, uni(0.25f)));
    fill(bias, kE, 0.0625f);
    fill(down, kL * kH, 0.25f);
    /* Experts by parity, as MoeQ declares them: entry e / 2 of the even or the odd table. */
    T w1(RAD_FP4E2M1, { E2, kF, kL }), w1o(RAD_FP4E2M1, { E2, kF, kL });
    T s1(RAD_E8M0, { E2, kF, kL / 32 }), s1o(RAD_E8M0, { E2, kF, kL / 32 });
    T w2(RAD_FP4E2M1, { E2, kL, kF }), w2o(RAD_FP4E2M1, { E2, kL, kF });
    T s2(RAD_E8M0, { E2, kL, kF / 32 }), s2o(RAD_E8M0, { E2, kL, kF / 32 });
    auto bytes = [&](T& ev, T& od, int64_t per, uint32_t base, uint32_t mask) {
        for (int64_t e = 0; e < kE; ++e)
            for (int64_t i = 0; i < per; ++i) {
                const uint32_t x = lcg32(st) >> 24;
                (e % 2 ? od : ev).mem[(size_t)((e / 2) * per + i)] =
                    (uint8_t)(mask ? base + (x & mask) : x);
            }
    };
    bytes(w1, w1o, kF * kL / 2, 0, 0);
    bytes(s1, s1o, kF * kL / 32, 122, 3);
    bytes(w2, w2o, kL * kF / 2, 0, 0);
    bytes(s2, s2o, kL * kF / 32, 121, 3);
    T lnw(RAD_F32, { kL }), up(RAD_BF16, { kH, kL }), sw1(RAD_BF16, { kS, kH }),
        sw2(RAD_BF16, { kH, kS });
    for (int64_t i = 0; i < kL; ++i) lnw.set(i, round_dt(RAD_BF16, 1.0f + uni(0.25f)));
    fill(up, kH * kL, 0.25f);
    fill(sw1, kS * kH, 1.0f);
    fill(sw2, kH * kS, 0.125f);

    /* The router: gemm_nt_f32 over the BF16 shortcut, router_sigmoid_topk. */
    T logits(RAD_F32, { kT, kE }), ids(RAD_I32, { kT, kK }), ew(RAD_F32, { kT, kK });
    REQUIRE_EQ(run("gemm_nt_f32", A().t(sc).t(gate).t(logits).i("M", kT).i("N", kE).i("K", kH)
                                      .s("dtype", "bf16")), RAD_OK);
    REQUIRE_EQ(run("router_sigmoid_topk", A().t(logits).t(bias).t(ids).t(ew).i("M", kT)
                                              .i("n_expert", kE).i("top_k", kK).i("norm", 1)
                                              .d("route_scale", 3.16).s("dtype", "f32")), RAD_OK);
    for (int64_t i = 0; i < TK; ++i) {
        CHECK_EQ(ids.iat(i), (int64_t)kIds[i]);
        CHECK_NEAR(ew.at(i), kEw[i], 1e-5f * std::fabs(kEw[i]));
    }

    /* down_proj, the latent's MXFP8 codes, the sort, w1, the clamp, its codes, w2, the gather. */
    T z(RAD_BF16, { kT, kL }), zq(RAD_F8E4M3, { kT, kL }), zs(RAD_F32, { kT, kL / 32 });
    REQUIRE_EQ(run("gemm_nt", A().t(sc).t(down).t(z).i("M", kT).i("N", kL).i("K", kH)
                                  .s("dtype", "bf16")), RAD_OK);
    REQUIRE_EQ(run("quant_act_fp8", A().t(z).t(zq).t(zs).i("M", kT).i("n", kL).i("group", 32)
                                        .s("dtype", "bf16").i("ue8m0", 1)), RAD_OK);
    T sorted(RAD_I32, { TK }), off(RAD_I32, { kE + 1 }), cnt(RAD_I32, { kE });
    REQUIRE_EQ(run("moe_scatter", A().t(ids).t(sorted).t(off).t(cnt).i("M", kT)
                                      .i("n_expert", kE).i("top_k", kK)), RAD_OK);
    auto gemm = [&](const T& a, const T& as, const T& w, const T& ws, const T& wo, const T& wso,
                    T& y, int64_t N, int64_t Kd, const char* order) {
        return run("moe_gemm_q", A().t(a).t(as).t(w).t(ws).t(sorted).t(off).t(wo).t(wso).t(y)
                                     .i("M", kT).i("N", N).i("K", Kd).i("n_expert", kE)
                                     .i("top_k", kK).i("group", 128).s("a_order", order)
                                     .s("dtype", "mxfp4a8").i("N_odd", N).i("K_odd", Kd)
                                     .i("parts", 1).i("a_group", 32));
    };
    T h(RAD_BF16, { TK, kF }), act(RAD_BF16, { TK, kF });
    T aq(RAD_F8E4M3, { TK, kF }), as_(RAD_F32, { TK, kF / 32 }), y(RAD_BF16, { TK, kL });
    REQUIRE_EQ(gemm(zq, zs, w1, s1, w1o, s1o, h, kF, kL, "token"), RAD_OK);
    REQUIRE_EQ(run("relu2_clamped", A().t(h).t(act).i("M", TK).i("n", kF).d("limit", 16)
                                        .i("round", 1).s("dtype", "bf16")), RAD_OK);
    REQUIRE_EQ(run("quant_act_fp8", A().t(act).t(aq).t(as_).i("M", TK).i("n", kF).i("group", 32)
                                        .s("dtype", "bf16").i("ue8m0", 1)), RAD_OK);
    REQUIRE_EQ(gemm(aq, as_, w2, s2, w2o, s2o, y, kL, kF, "sorted"), RAD_OK);
    T lat(RAD_BF16, { kT, kL });
    REQUIRE_EQ(run("moe_gather", A().t(y).t(ew).t(sorted).tnull().tnull().t(lat).i("M", kT)
                                     .i("n", kL).i("top_k", kK).s("dtype", "bf16")
                                     .s("act", "none")), RAD_OK);

    /* routed_expert_norm, up_proj; the shared expert; the combine. */
    T ln(RAD_BF16, { kT, kL }), routed(RAD_BF16, { kT, kH });
    REQUIRE_EQ(run("rmsnorm", A().t(lat).t(lnw).t(ln).i("M", kT).i("n", kL).d("eps", 1e-5)
                                  .s("dtype", "bf16")), RAD_OK);
    REQUIRE_EQ(run("gemm_nt", A().t(ln).t(up).t(routed).i("M", kT).i("N", kH).i("K", kL)
                                  .s("dtype", "bf16")), RAD_OK);
    T hs(RAD_BF16, { kT, kS }), sa(RAD_BF16, { kT, kS }), sout(RAD_BF16, { kT, kH });
    T out(RAD_BF16, { kT, kH });
    REQUIRE_EQ(run("gemm_nt", A().t(in).t(sw1).t(hs).i("M", kT).i("N", kS).i("K", kH)
                                  .s("dtype", "bf16")), RAD_OK);
    REQUIRE_EQ(run("relu2_clamped", A().t(hs).t(sa).i("M", kT).i("n", kS).d("limit", 16)
                                        .s("dtype", "bf16")), RAD_OK);
    REQUIRE_EQ(run("gemm_nt", A().t(sa).t(sw2).t(sout).i("M", kT).i("N", kH).i("K", kS)
                                  .s("dtype", "bf16")), RAD_OK);
    REQUIRE_EQ(run("add", A().t(routed).t(sout).t(out).i("M", kT).i("n", kH).s("dtype", "bf16")),
               RAD_OK);

    /* Each plane in bf16 ulps of the larger magnitude. */
    auto bfv = [](uint16_t u) { uint32_t w = (uint32_t)u << 16; float f; std::memcpy(&f, &w, 4); return f; };
    auto worst = [&](const char* what, const T& got, const uint16_t* want, int64_t n) {
        double mx = 0;
        int64_t at = -1;
        for (int64_t i = 0; i < n; ++i) {
            const float a = got.at(i), b = bfv(want[i]);
            const float m = std::max(std::fabs(a), std::fabs(b));
            const double ulp = m > 0 ? std::ldexp(1.0, std::ilogb(m) - 7) : 1e-30;
            const double d = std::fabs((double)a - (double)b) / ulp;
            if (d > mx) { mx = d; at = i; }
        }
        fprintf(stderr, "    %-7s worst %.2f ulp%s", what, mx, at >= 0 ? "" : "\n");
        if (at >= 0) fprintf(stderr, " at %lld (%g vs torch %g)\n", (long long)at, got.at(at),
                             bfv(want[at]));
        return mx;
    };
    CHECK(worst("latent", lat, kLatent, kT * kL) <= 2.0);
    CHECK(worst("routed", routed, kRouted, kT * kH) <= 2.0);
    CHECK(worst("shared", sout, kShared, kT * kH) <= 2.0);
    CHECK(worst("out", out, kOut, kT * kH) <= 2.0);
}

TEST(swiglu_step_clips_the_activation_not_the_gate) {
    T gu(RAD_F32, { 1, 8 }), y(RAD_F32, { 1, 4 });
    gu.f({ -20, 2, 4.02f, 20, 9, 9, 9, -9 });
    A a;
    a.t(gu).t(y).i("M", 9).i("n", 4).d("limit", 4).s("dtype", "f32");
    REQUIRE_EQ(run("swiglu_step", a), RAD_OK);
    auto silu = [](float g) { return g / (1 + std::exp(-g)); };
    CHECK_NEAR(y.at(0), silu(-20) * 4, 1e-6);   // a negative activation is not clipped
    CHECK_NEAR(y.at(1), silu(2) * 4, 1e-5);
    CHECK_NEAR(y.at(2), silu(4.02f) * 4, 1e-5); // silu(4.02) is under 4: unclipped
    CHECK_EQ(y.at(3), -16.0f);                  // silu(20) clips to exactly 4, up to -4
    T gc(RAD_F32, { 1, 4 });
    A c;
    c.t(gu).t(gc).i("M", 9).i("n", 4).d("limit", 4).s("dtype", "f32");
    REQUIRE_EQ(run("swiglu_clamped", c), RAD_OK);
    CHECK(gc.at(3) > y.at(3));                  // the gate-first form stops at silu(4) * -4
}

TEST(group_router_selects_only_inside_the_best_groups) {
    T lg(RAD_F32, { 1, 8 }), bias(RAD_F32, { 8 }), ids(RAD_I32, { 1, 2 }), w(RAD_F32, { 1, 2 });
    auto logit = [](float p) { return std::log(p / (1 - p)); };
    // Group sums of the top two: 1.0, 1.5, 0.86, 1.2 -> groups 1 and 3 are kept, so the single
    // best experts (0 at 0.9, 4 at 0.85) are out and 2 and 3 are chosen.
    lg.f({ logit(0.9f), logit(0.1f), logit(0.8f), logit(0.7f), logit(0.85f), logit(0.01f),
           logit(0.6f), logit(0.6f) });
    bias.f({ 0, 0, 0, 0, 0, 0, 0, 0 });
    A a;
    a.t(lg).t(bias).t(ids).t(w).i("M", 1).i("n_expert", 8).i("top_k", 2).i("n_group", 4)
        .i("topk_group", 2).i("norm", 1).d("route_scale", 2.5).s("dtype", "f32");
    REQUIRE_EQ(run("router_sigmoid_group_topk", a), RAD_OK);
    CHECK_EQ(ids.at(0), 2);
    CHECK_EQ(ids.at(1), 3);
    CHECK_NEAR(w.at(0), 2.5 * 0.8 / 1.5, 1e-5);
    CHECK_NEAR(w.at(1), 2.5 * 0.7 / 1.5, 1e-5);
    // The bias ranks groups and experts and never weights them.
    bias.f({ 0, 0, 0, 0, 0, 0, 1, 0 });
    REQUIRE_EQ(run("router_sigmoid_group_topk", a), RAD_OK);
    CHECK_EQ(ids.at(0), 6);
    CHECK_EQ(ids.at(1), 2);
    CHECK_NEAR(w.at(0), 2.5 * 0.6 / 1.4, 1e-5);
    A bad;
    bad.t(lg).t(bias).t(ids).t(w).i("M", 1).i("n_expert", 8).i("top_k", 2).i("n_group", 3)
        .i("topk_group", 2).i("norm", 1).d("route_scale", 2.5).s("dtype", "f32");
    CHECK_EQ(run("router_sigmoid_group_topk", bad), RAD_E_SHAPE);
}

TEST(group_router_at_the_tiny_geometry_keeps_four_of_eight_sixteen_expert_groups) {
    T lg(RAD_F32, { 1, 128 }), bias(RAD_F32, { 128 }), ids(RAD_I32, { 1, 8 }), w(RAD_F32, { 1, 8 });
    // One planted expert a group (16 a group): p 0.90, 0.30, 0.85, 0.10, 0.80, 0.05, 0.75, 0.70,
    // and a floor of 0.001 everywhere else. The planted sums lead, so topk_group 4 keeps groups
    // 0, 2, 4 and 6: the four largest planted experts are in, groups 1, 3, 5 and 7 bring nothing.
    const float planted[8] = { 0.90f, 0.30f, 0.85f, 0.10f, 0.80f, 0.05f, 0.75f, 0.70f };
    std::vector<float> p(128, 0.001f), lgv;
    for (int g = 0; g < 8; ++g) p[g * 16 + 2] = planted[g];
    for (size_t i = 0; i < p.size(); ++i) lgv.push_back(std::log(p[i] / (1 - p[i])));
    lg.f(lgv);
    bias.f(std::vector<float>(128, 0.0f));
    A a;
    a.t(lg).t(bias).t(ids).t(w).i("M", 1).i("n_expert", 128).i("top_k", 8).i("n_group", 8)
        .i("topk_group", 4).i("norm", 1).d("route_scale", 2.5).s("dtype", "f32");
    auto has = [&](int e) {
        for (int i = 0; i < 8; ++i)
            if (ids.iat(i) == e) return true;
        return false;
    };
    REQUIRE_EQ(run("router_sigmoid_group_topk", a), RAD_OK);
    CHECK_EQ(ids.iat(0), 2);    // the kept groups' planted experts, in score order:
    CHECK_EQ(ids.iat(1), 34);   // 0.90, 0.85, 0.80, 0.75
    CHECK_EQ(ids.iat(2), 66);
    CHECK_EQ(ids.iat(3), 98);
    for (int g : { 1, 3, 5, 7 }) CHECK(!has(g * 16 + 2));  // the dropped groups stay out
    CHECK_NEAR(w.at(0), 2.5f * 0.90f / (0.90f + 0.85f + 0.80f + 0.75f + 0.004f), 1e-5);
    // A correction bias ranks group 3's sum past group 6's and seats its expert; the weights
    // stay the unbias'd sigmoid.
    std::vector<float> bs(128, 0.0f);
    bs[3 * 16 + 2] = 0.9f;
    bias.f(bs);
    REQUIRE_EQ(run("router_sigmoid_group_topk", a), RAD_OK);
    CHECK(has(50));
    CHECK(!has(98));
}

TEST(paged_latent_attention_is_causal_adds_the_rotary_part_and_gates_per_head) {
    // One sequence of three tokens, the last two queried (positions 1 and 2). Token 0 and 1 sit
    // in page 1, token 2 in page 0; a row is the latent (2) then the rotary part (2).
    T q(RAD_F32, { 2, 1, 2 }), qr(RAD_F32, { 2, 1, 2 }), kv(RAD_F32, { 2, 1, 2, 4 });
    T bt(RAD_I32, { 1, 2 }), su(RAD_I32, { 1 }), cu(RAD_I32, { 2 }), out(RAD_F32, { 2, 1, 2 });
    q.f({ 0, 0, 0, 0 });
    qr.f({ 0, 0, 0, 0 });
    kv.f({ 5, 6, 0, 0, 77, 77, 77, 77, 1, 2, 1, 0, 3, 4, 0, 0 });
    bt.n({ 1, 0 });
    su.n({ 3 });
    cu.n({ 0, 2 });
    A a;
    a.t(q).t(qr).t(kv).t(bt).t(su).t(cu).tnull().t(out).i("M", 9).i("heads", 1)
        .i("latent_dim", 2).i("rope_dim", 2).i("block_size", 2).d("scale", 1).s("dtype", "f32");
    REQUIRE_EQ(run("mla_attn_paged", a), RAD_OK);
    CHECK_NEAR(out.at(0), 2, 1e-6);   // position 1 sees tokens 0 and 1
    CHECK_NEAR(out.at(1), 3, 1e-6);
    CHECK_NEAR(out.at(2), 3, 1e-6);   // position 2 sees all three
    CHECK_NEAR(out.at(3), 4, 1e-6);
    // The rotary part alone scores token 0 at ln 3 and token 1 at 0: weights 3/4 and 1/4.
    qr.f({ std::log(3.0f), 0, 0, 0 });
    REQUIRE_EQ(run("mla_attn_paged", a), RAD_OK);
    CHECK_NEAR(out.at(0), 1.5, 1e-6);
    CHECK_NEAR(out.at(1), 2.5, 1e-6);
    // A gate logit of 0 halves the head.
    T gate(RAD_F32, { 2, 1 });
    gate.f({ 0, 0 });
    A g;
    g.t(q).t(qr).t(kv).t(bt).t(su).t(cu).t(gate).t(out).i("M", 9).i("heads", 1)
        .i("latent_dim", 2).i("rope_dim", 2).i("block_size", 2).d("scale", 1).s("dtype", "f32");
    REQUIRE_EQ(run("mla_attn_paged", g), RAD_OK);
    check_near(out, {0.75, 1.25, 1.5}, 1e-6);
}

TEST(sigmoid_router_uses_correction_only_for_selection_and_stable_ties) {
    T lg(RAD_F32, { 1, 4 }), bias(RAD_F32, { 4 }), ids(RAD_I32, { 1, 2 }), w(RAD_F32, { 1, 2 });
    lg.f({ -std::log(3.0f), std::log(3.0f), 0, 0 });
    bias.f({ 1, -1, 0, 0 });
    for (int norm : { 0, 1 }) {
        A a;
        a.t(lg)
            .t(bias)
            .t(ids)
            .t(w)
            .i("M", 9)
            .i("n_expert", 4)
            .i("top_k", 2)
            .i("norm", norm)
            .d("route_scale", 2.5)
            .s("dtype", "f32");
        REQUIRE_EQ(run("router_sigmoid_topk", a), RAD_OK);
        CHECK_EQ(ids.at(0), 0);
        CHECK_EQ(ids.at(1), 2);
        CHECK_NEAR(w.at(0), norm ? 2.5 / 3 : 0.625, 1e-6);
        CHECK_NEAR(w.at(1), norm ? 5.0 / 3 : 1.25, 1e-6);
    }
    lg.f({ 0, 0, 0, 0 });
    bias.f({ 0, 0, 0, 0 });
    A tie;
    tie.t(lg)
        .t(bias)
        .t(ids)
        .t(w)
        .i("M", 1)
        .i("n_expert", 4)
        .i("top_k", 2)
        .i("norm", 1)
        .d("route_scale", 2.5)
        .s("dtype", "f32");
    REQUIRE_EQ(run("router_sigmoid_topk", tie), RAD_OK);
    CHECK_EQ(ids.at(0), 0);
    CHECK_EQ(ids.at(1), 1);
    CHECK_EQ(w.at(0), 1.25f);
    CHECK_EQ(w.at(1), 1.25f);
}

TEST(ernie_router_dual_sigmoid_and_per_expert_scale) {
    T lg(RAD_F32, { 1, 8 }), bias(RAD_F32, { 4 }), sc(RAD_F32, { 4 }),
      ids(RAD_I32, { 1, 2 }), w(RAD_F32, { 1, 2 });
    // scores[e] = sigmoid(l0[e]) + sigmoid(l1[e]):
    // e0: sig(-ln3)+sig(-ln3) = 0.25 + 0.25 = 0.5, + bias 1.0 = 1.5
    // e1: sig(ln3)+sig(ln3) = 0.75 + 0.75 = 1.5, + bias -1.0 = 0.5
    // e2: sig(0)+sig(0) = 0.5 + 0.5 = 1.0, + bias 0.0 = 1.0
    // e3: sig(0)+sig(0) = 1.0, + bias -0.5 = 0.5
    lg.f({ -std::log(3.0f), std::log(3.0f), 0, 0, -std::log(3.0f), std::log(3.0f), 0, 0 });
    bias.f({ 1.0f, -1.0f, 0.0f, -0.5f });
    sc.f({ 2.0f, 3.0f, 4.0f, 5.0f });
    for (int norm : { 0, 1 }) {
        A a;
        a.t(lg).t(bias).t(sc).t(ids).t(w)
            .i("M", 1).i("n_expert", 4).i("top_k", 2).i("norm", norm).s("dtype", "f32");
        REQUIRE_EQ(run("router_ernie_topk", a), RAD_OK);
        CHECK_EQ(ids.at(0), 0);
        CHECK_EQ(ids.at(1), 2);
        // chosen scores: e0=0.5, e2=1.0; sum=1.5
        CHECK_NEAR(w.at(0), norm ? (0.5f / 1.5f) * 2.0f : 0.5f * 2.0f, 1e-6);
        CHECK_NEAR(w.at(1), norm ? (1.0f / 1.5f) * 4.0f : 1.0f * 4.0f, 1e-6);
    }
    // Tie break to lower index
    lg.f({ 0, 0, 0, 0, 0, 0, 0, 0 });
    bias.f({ 0, 0, 0, 0 });
    sc.f({ 1.5f, -0.5f, 2.0f, 3.0f });
    A tie;
    tie.t(lg).t(bias).t(sc).t(ids).t(w)
        .i("M", 1).i("n_expert", 4).i("top_k", 2).i("norm", 1).s("dtype", "f32");
    REQUIRE_EQ(run("router_ernie_topk", tie), RAD_OK);
    CHECK_EQ(ids.at(0), 0);
    CHECK_EQ(ids.at(1), 1);
    CHECK_NEAR(w.at(0), 0.75f, 1e-6);
    CHECK_NEAR(w.at(1), -0.25f, 1e-6);
}

TEST(gemm_nt_f32_supports_bf16_weights) {
    T x(RAD_BF16, { 2, 4 }), w(RAD_BF16, { 3, 4 }), y(RAD_F32, { 2, 3 });
    x.f({ 1, 2, -1, 0.5f, -2, 0, 3, 1 });
    w.f({ 1, 1, 1, 1, 2, -1, 0, 4, 0.5f, 0.5f, 0.5f, 0.5f });
    A a;
    a.t(x).t(w).t(y).i("M", 2).i("N", 3).i("K", 4).s("dtype", "bf16").s("w_dtype", "bf16");
    REQUIRE_EQ(run("gemm_nt_f32", a), RAD_OK);
    check_near(y, {2.5f, 2.0f, 1.25f, 2.0f, 0.0f, 1.0f}, 1e-5);
}

TEST(grouped_mxfp4_preserves_e2m1_codes_and_e8m0_scales) {
    T input(RAD_F8E4M3, { 2, 64 });
    std::vector<float> values(128, 1.0f);
    for (int i = 64; i < 128; ++i) values[(size_t)i] = 2;
    input.f(values);
    T as(RAD_F32, { 2, 1 });
    as.f({ 0.5f, 0.5f });
    T even(RAD_FP4E2M1, { 1, 1, 64 });
    even.raw(std::vector<uint8_t>(32, 0x22));
    T odd(RAD_FP4E2M1, { 1, 1, 64 });
    odd.raw(std::vector<uint8_t>(32, 0x33));
    T es(RAD_U8, { 1, 1, 2 });
    es.raw({ 127, 128 });
    T os(RAD_U8, { 1, 1, 2 });
    os.raw({ 126, 127 });
    T sorted(RAD_I32, { 2 });
    sorted.n({ 1, 0 });
    T offsets(RAD_I32, { 3 });
    offsets.n({ 0, 1, 2 });
    T out(RAD_BF16, { 2, 1 });
    A a;
    a.t(input)
        .t(as)
        .t(even)
        .t(es)
        .t(sorted)
        .t(offsets)
        .t(odd)
        .t(os)
        .t(out)
        .i("M", 2)
        .i("N", 1)
        .i("K", 64)
        .i("n_expert", 2)
        .i("top_k", 1)
        .i("group", 64)
        .s("a_order", "token")
        .s("dtype", "mxfp4a8");
    REQUIRE_EQ(run("moe_gemm_q", a), RAD_OK);
    /* E2M1 0x2=1, 0x3=1.5. The second half of each row has its own power-of-two scale. */
    CHECK_EQ(out.at(0), 96.0f);
    CHECK_EQ(out.at(1), 36.0f);
    a.strs.emplace_back("sorted");
    a.ps[6].sval = a.strs.back().c_str();
    REQUIRE_EQ(run("moe_gemm_q", a), RAD_OK);
    CHECK_EQ(out.at(0), 48.0f);
    CHECK_EQ(out.at(1), 72.0f);
    /* Each expert may have a separate address, including host-resident weights. */
    void* wp0[] = { even.t.data };
    void* wp1[] = { odd.t.data };
    void* sp0[] = { es.t.data };
    void* sp1[] = { os.t.data };
    const int operands[] = { 2, 3, 6, 7 };
    void* tables[] = { wp0, sp0, wp1, sp1 };
    for (int i = 0; i < 4; ++i) {
        a.ts[(size_t)operands[i]].data = tables[i];
        a.ts[(size_t)operands[i]].stride[0] = 0;
    }
    a.ts[3].dtype = a.ts[7].dtype = RAD_E8M0;
    REQUIRE_EQ(run("moe_gemm_q", a), RAD_OK);
    CHECK_EQ(out.at(0), 48.0f);
    CHECK_EQ(out.at(1), 72.0f);
}

/* ================================================================== the plugin surface */
TEST(plugin_surface) {
    CHECK(api().abi_version != nullptr);
    CHECK_EQ((long long)api().abi_version(), (long long)RAD_ABI_VERSION);
    const RadPluginInfo* pi = api().info();
    REQUIRE(pi != nullptr);
    CHECK_EQ((long long)pi->kind, (long long)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(pi->name, "libref") == 0);

    /* Every kernel row is host domain at priority 0 and has a launch and a schema. Ref sits last
     * in the hierarchy and must never outbid anything. */
    for (int i = 0; i < api().kernel_count(); ++i) {
        const RadKernelInfo* k = api().kernel_at(i);
        CHECK(k->launch != nullptr);
        CHECK_EQ(k->domain, RAD_DOMAIN_HOST);
        CHECK_EQ(k->priority, 0);
        if (!schema(k->op)) fprintf(stderr, "    no schema for op '%s'\n", k->op);
        CHECK(schema(k->op) != nullptr);
    }
}

/* The conventional vocabulary, spelled out, so a missing op is named. An op leaving ref's list no
 * longer has a fallback or an oracle, which must be a decision, not an oversight (docs/OPS.md). */
TEST(op_vocabulary) {
    static const char* kOps[] = {

        "flow_unipc_step",

        "timestep_embed_f64",

        "wan_vae_frame_cu",
        "wan_vae_history",
        "wan_vae_expand",
        "wan_unpatch",
        "wan_mod_norm",
        "wan_gated_add",
        "wan_rope_table",
        "wan_rope",

        "attn_umt5",
        "gelu_umt5",
        "attn_dense_ref",

        "rmsnorm", "rmsnorm_p", "rmsnorm_add", "hc_enter", "hc_read", "hc_write", "hc_write_read", "hc_project",
        "hc_cast_route", "hc_cast_add", "hc_token_gate_eval", "hc_token_gate_pid",
        "hc_token_gate_add", "hc_cast_tgate_add",
        "mtp_enter",
        "mhc_mix", "mhc_collapse", "router_scored_topk", "ds41_rope_rows", "quant_roundtrip", "softmax_pool", "attn_sparse_sink", "index_score", "index_candidates", "index_topk", "entry_store", "token_map", "stream_gate_add", "embed_lookup_planes",
        "mhc_pre", "mhc_pre_partial", "mhc_pre_finish", "mhc_post", "mhc_contract", "mhc_head",
        "swiglu_clamped", "relu2_clamped", "router_sigmoid_topk", "router_ernie_topk", "dsa_pool", "dsa_query", "dsa_score", "mla_attn", "mla_project", "gemm_nt_f32",
        "swiglu_step", "router_sigmoid_group_topk", "mla_attn_paged",
        "kda_update", "ssd_update", "rda_v_scale", "gdp_update", "gdp_chunk",
        "layernorm", "add", "mul", "mul_weight", "silu_mul", "gelu_mul", "act_mul", "seg_mean",
        "seg_softmax_pool",
        "seg_mean_bf16_sum",
        "pool_rows", "pool_cols", "point_fourier", "relu", "clamp", "conv2d", "conv2d_unfold",
        "conv1d_dw",
        /* Cohere Transcribe 2's encoder: the subsampler's grouped and depthwise convolutions, the
         * [256, 16] plane read as a GEMM's input, and the alignment head's clip-wide norm and
         * subframe expansion. */
        "seg_groupnorm", "subframe_expand",
        "rel_sinusoid",
        "seg_sinusoid", "attn_local_rel", "gelu", "silu", "sigmoid", "logit_softcap", "multimax", "scale",
        "fill",
        "gather_rows", "scatter_rows", "ngram_ids", "ple_gate", "ple_conv", "causal_conv1d",
        /* Mamba-2's conv1d (Nemotron-3.5-Bolt): ple_conv with a bias inside the silu. */
        "ple_conv_bias", "sconv_res",
        "embed_lookup_q", "cast",
        "scale_rows",
        "softmax",
        "quant_act_i8", "quant_act_i8g", "quant_act_fp8", "quant_cols_fp8", "had_quant_act_i8",
        "had_quant_act_i8g",
        "gram_accum",
        /* The fused fp8 forms. A host run needs every op covered, so these keep a host-backend run
         * from failing with "site 'host' is unavailable for this band". */
        "rmsnorm_quant_fp8", "gated_quant_fp8", "gemm_nt_q_gated",
        "gemm_nt_q_quant_fp8", "gemm_nt_q_relu2_had_i8g", "dflash_select",
        "dflash_markov_greedy", "dflash_markov_greedy_f32",
        /* Tree verification (rad_drafter_tree): the drafter's tree and the attention over it. */
        "dflash_tree", "attn_paged_tree", "attn_paged_anchor_window",
        "rmsnorm_had_quant_i8",
        "gated_had_quant_i8",
        "dequant", "dequant_w4",
        "gemm_nt", "gemm_nt_multi", "gemm_nt_bias", "gemm_nt_q", "gemm_nt_q_bias",
        "grid_embed",
        /* Runtime LoRA's two halves, issued by the core beside a trunk GEMM. */
        "lora_shrink", "lora_expand", "lora_expand_mm",
        "grid_embed_aa", "grid_embed_cpe", "grid_embed_hw", "grid_embed_pad", "window_order", "posemb_resample",
        "attn_paged", "attn_dense", "attn_dense_rope", "kv_store", "rmsnorm_kv_store", "kv_store_streamed",
        "rope", "rope_table",
        "attn_paged_sink", "attn_paged_rel",
        "qk_norm_rope", "qsa_block_key",
        /* libr4d's row-form names, served by the base op's row. */
        "rmsnorm_rows", "rope_rows",
        /* The rest of the QSA indexer and DFlash2's convolution: not fusions, so a model that
         * issues them has no other host path. */
        "qsa_score", "qsa_select", "qsa_tail_store", "qsa_work", "kv_resolve", "dflash_conv",
        "router_topk", "moe_scatter", "router_topk_scatter", "router_gemm_topk_scatter",
        "router_sigmoid_gemm_topk_scatter",
        "moe_gemm", "moe_gemm_q", "moe_gemm_q_mod4", "moe_gemm_q_relu2_fp8",
        "moe_gemm_q_sparse6", "moe_gather",
        "row_topk",
        "row_topk_merge", "pair_argmax", "logit_rerank",
        "gdn_conv_prep", "gdn_conv_update", "gdn_kkt_solve", "gdn_chunk_scan",
        "gdn_recurrent_update", "gdn_conv_recurrent_update", "gdn_gated_rmsnorm",
        "gdn_conv_update_tree", "gdn_recurrent_update_tree", "gdn_conv_recurrent_update_tree",
        "all_reduce", "all_gather", "ar_reduce_scatter", "all_gather_pack",
        "embed_lookup", "logits_gemm",
        "sample_penalties", "sample_dry", "sample_ngram_ban", "sample_temp", "sample_topk",
        "sample_topp", "sample_minp", "sample_typical", "sample_xtc", "sample_mask",
        "sample_logit_bias", "sample_pick",
        "sample_argmax", "sample_merge_topk", "sample_logprobs",
        /* The image generator's (arch/qwenimage21): a DiT's modulation and gates, the per-lane
         * sampler state, the VAE's convolutions and shortcuts, attention over a cached prefix. */
        "ln_mod", "gate_add", "timestep_embed", "gather_rows2", "lane_gather", "lane_store",
        "randn_lanes", "flow_euler", "flow_sampler", "chan_affine", "conv2d_nhwc", "im2col_nhwc", "l2norm_chan",
        "d2s_add", "s2d_avg_add", "to_rgba8", "gelu_tanh", "scatter_add_rows", "attn_prefix_self",
        /* SDXL's (arch/sdxl): CLIP-L's activation and the k-diffusion sampler over a
         * discrete-time denoiser. */
        "gelu_quick", "kd_input", "kd_step",
        /* The upscalers' (arch/esrgan, arch/realplksr, arch/dat): scaled residuals, depth/space
         * shuffles, DAT's depthwise conv, window and channel attention and gated mix. */
        "add_scaled", "pixel_unshuffle", "pixel_shuffle", "conv2d_dw", "attn_swin", "attn_xca_map",
        "attn_xca_apply", "gate_mix",
        /* SeedVR2's colour fix (arch/seedvr2). */
        "wavelet_blur",
        /* U^2-Net's pooling (arch/u2net). */
        "max_pool_nhwc",
        /* The music generator's (arch/minimaxmusic3): the codec's convolutions and activation, the
         * guided frame sampler and the frame embeddings, the window states of the latent
         * denoiser, and the index helpers that feed them. */
        "conv1d", "conv_t1d", "snake", "cfg_topk_sample", "rvq_embed", "frame_mix_store",
        "end_status", "resample_nearest", "fourier_embed", "win_input", "win_prep", "win_finish",
        "chan_split", "interleave2", "iota", "cu_repeat", "int_affine", "frame_store",
        /* Fish Audio drama-3's (arch/fishomni): the repetition-aware choice between two draws,
         * and its codec encoder's residual quantiser step. */
        "ras_pick", "vq_encode", "vq_euclidean", "elu",
        /* Ming-3.0-tts's (arch/ming3tts): its stop head's status, the stop frame kept, and its
         * vocoder's ISTFT head. */
        "stop_status", "spec_polar", "irfft", "istft_ola",
        /* and its reference clip's: the speaker encoder's filterbank and statistics pooling, the
         * prompt encoder's posterior. */
        "kaldi_fbank", "stats_pool", "gauss_sample",
        /* The video generator's (MiniMax-H3): its DiT's modulated norm and sampler step, its
         * decoder's patch unfold, tiles, stitch and positions, and the vocoder's alias-free
         * activation. */
        "rms_mod", "rms_mod_had_quant_i8g", "flow_x0_step", "flow_res_multistep", "patch_unfold",
        "vtile_gather",
        "vtile_stitch", "grid_pos3", "snake_aa",
        /* Its step-distilled form's video sparse attention: the tile selection and the
         * block-sparse attention over it. */
        "vsa_select", "attn_vsa",
        /* Its latent upscaler: the 3-D and temporal convolutions, the group norm, the resize,
         * the fold back into patch rows and the re-noising. */
        "conv3d_ndhwc", "group_norm", "tconv_dw", "resize_bilinear", "patch_fold",
        "flow_renoise", "cond_aug",
        /* Its encoder's tiling for one-frame media bigger than a tile: the plan, the cut and
         * the moments' blend back into the latent canvas. */
        "vtile_plan", "vtile_crop", "vtile_join",
        /* The joint image generators' (Krea 2, FLUX.3): attention over separate key bounds, a
         * per-layer table added to every row, a learned mix of consecutive rows, and the VAE's
         * channel statistics. */
        "attn_cross", "table_add", "mix_rows", "chan_stats",
        /* LTX-2's: its rotary over fractional coordinates, the per-head gate and the guided
         * sampler step. */
        "rope_split", "head_gate", "ltx_guide",
        /* Its VAE's norm, resampling and patches; its vocoder's spectrogram and resampler. */
        "pixel_norm", "d2s3d", "s2d3d", "pix_patch", "stft_logmel", "bwe_up",
        /* Its VAE decoded in tiles: the boxes, a tile's latent, the blended stitch. */
        "tile_grid", "tile_crop", "tile_stitch",
        /* LTX-2.5's diffusion decoder: its rotary's voxel coordinates and its neighborhood
         * attention. */
        "vol_index", "attn_na3d",
        /* FlashVSR's block-sparse attention: the selection and the attention it masks. */
        "attn_block_select", "attn_block_sparse",
        /* Unlimited-OCR's SAM tower: windowed attention with decomposed relative position. */
        "sam_attn",
        /* A pipelined prefill's first-piece KV length, a device length less a device offset. */
        "sub_i32",
        "position_scale", "embed_attn", "ministral_rope", "pixtral_rope", "pixtral_merge",
        "ds41_vit_rope2d", "ds41_pack3x3", "ds41_span_rows", "router_scored_topk_vl",
        /* LiLiCorr's candidate correlator (Nemotron-3.5-Bolt's drafter). */
        "lili_cand", "lili_attn", "lili_factor", "lili_walk",
        /* Block attention residuals and SiTU (Inkling 2). */
        "attn_res_mix", "situ_mul", "l2_clip",
        /* Raon-1's multi-stream residual (Raon_mHC). */
        "raon_mhc_route", "raon_mhc_agg", "raon_mhc_mix",
        /* NemoChonk's wide residual: the read port and the write port with retention. */
        "wres_read", "wres_write",
        /* Fused NemoChonk quantisation ops. */
        "relu2_clamped_quant_fp8", "relu2_clamped_had_quant_i8g",
        "wres_read_had_quant_i8g", "gdp_gate_norm_had_quant_i8g",
        /* The GEMMs and the gather over llama.cpp's native blocks (a GGUF's own block types). */
        "gemm_nt_ggml", "moe_gemm_ggml", "logits_gemm_ggml", "embed_lookup_ggml",
        /* ERNIE-5.5 HCA & VHA ops. */
        "vha_postmix", "vha_postmix_partial", "vha_postmix_finish", "hca_compress", "hca_attn",
        /* ERNIE-5.5 DSA & Sparse MLA ops. */
        "dsa_index_store", "dsa_token_score", "dsa_token_select", "mla_attn_sparse",
        /* NemoChonk's sparse attention: the indexer's plain FP8 quantiser, the FP8 K|V row and
         * the sparse MQA over per-row slots. */
        "dsa_quant", "kv_store_fp8ds", "mqa_attn_sparse",
        /* GPT-OSS: alpha-scaled clamped SwiGLU with +1 up offset, and per-expert MoE bias. */
        "swiglu_oss", "moe_bias_add",
        /* Hy4-Flash ops. */
        "attn_kv_sink", "dfly_sel", "dsa_query_i8", "engram_gate", "engram_gate_ihc_attn", "engram_ids", "engram_ids_multi", "engram_norm", "gate_mul", "grid_embed_sf", "idx_pool_gated", "idx_pool_gated_fp8", "idx_pool_gated_i8", "idx_score", "ihc_post", "ihc_pre", "mla_attn_paged_sink", "mla_attn_sel_sink", "mla_expand_gate", "mla_expand_gate_had_quant_i8g", "mla_kv_split", "mla_project_kv", "rmsnorm_ihc_junction", "swiglu_clamped_had_quant_i8g",
        /* Mistral 5 / NemoChonk ops. */
        "clamped_relu2", "gdp_conv_step", "gdp_recurrence", "gdp_rmsnorm_gated", "quant_fp8_pow2", "sparse_mqa_attn", "wide_res_init", "wide_res_read_rmsnorm", "wide_res_write",
        /* VoxCPM2 audio / flow-matching ops. */
        "fsq_tanh_round", "cfg_zero_euler",
    };
    for (const char* op : kOps) {
        if (!kern(op)) fprintf(stderr, "    missing op '%s'\n", op);
        CHECK(kern(op) != nullptr);
    }
    CHECK_EQ(api().kernel_count(), (int)(sizeof(kOps) / sizeof(kOps[0])));

    /* The structural constraint on the paged block, and only that; everything else must match
     * anything. attn_paged_tree, attn_paged_anchor_window and attn_paged_sink take attn_paged's. */
    CHECK_EQ(kern("attn_paged")->n_constraints, 1);
    CHECK(std::strcmp(kern("attn_paged")->constraints[0].key, "block_size") == 0);
    CHECK_EQ(kern("attn_paged_tree")->n_constraints, 1);
    CHECK_EQ(kern("attn_paged_rel")->n_constraints, 1);
    CHECK_EQ(kern("attn_paged_sink")->n_constraints, 1);
    CHECK(std::strcmp(kern("attn_paged_sink")->constraints[0].key, "block_size") == 0);
    CHECK_EQ(kern("kv_store")->n_constraints, 1);
    CHECK_EQ(kern("gemm_nt")->n_constraints, 0);
    CHECK_EQ(kern("gdn_chunk_scan")->n_constraints, 0);
    int constrained = 0;
    for (int i = 0; i < api().kernel_count(); ++i) constrained += api().kernel_at(i)->n_constraints > 0;
    CHECK_EQ(constrained, 6);   /* the paged-block rows (attn_paged_rel among them) and kv_store */
}

TEST(rope_offset_and_inverse_rotate_subband_and_recover_input) {
    const int64_t M = 2, nh = 2, nkv = 1, hd = 8, rot = 4, roff = 4;
    const int64_t width = (nh + 2 * nkv) * hd;
    std::vector<float> orig((size_t)(M * width));
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = 0.125f * (float)((int)(i % 13) - 6) + 0.05f;
    T qkv(RAD_F32, {M, width}); qkv.f(orig);
    T pos(RAD_I32, {M}); pos.n({5, 17});

    A fwd; fwd.t(qkv).t(pos).i("M", M).i("head_dim", hd).i("n_head", nh).i("n_head_kv", nkv)
              .d("theta", 10000.0).d("scale", 1.0).s("mode", "gptj").i("rotary_dim", rot)
              .d("yarn_factor", 16.0).d("yarn_low", 1.0).d("yarn_high", 3.0)
              .d("yarn_magnitude", 1.0).i("rotary_offset", roff).i("inverse", 0);
    REQUIRE_EQ(run("rope", fwd), RAD_OK);

    int moved = 0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t h = 0; h < nh + nkv; ++h) {
            for (int64_t d = 0; d < roff; ++d)
                CHECK_EQ(qkv.at(m * width + h * hd + d), orig[(size_t)(m * width + h * hd + d)]);
            for (int64_t d = roff; d < hd; ++d)
                moved += std::fabs(qkv.at(m * width + h * hd + d) - orig[(size_t)(m * width + h * hd + d)]) > 1e-4f;
        }
        for (int64_t h = nh + nkv; h < nh + 2 * nkv; ++h)
            for (int64_t d = 0; d < hd; ++d)
                CHECK_EQ(qkv.at(m * width + h * hd + d), orig[(size_t)(m * width + h * hd + d)]);
    }
    CHECK(moved > 0);

    REQUIRE_EQ(run("rope", A().t(qkv).t(pos).i("M", M).i("head_dim", hd).i("n_head", nh).i("n_head_kv", nkv)
              .d("theta", 10000.0).d("scale", 1.0).s("mode", "gptj").i("rotary_dim", rot)
              .d("yarn_factor", 16.0).d("yarn_low", 1.0).d("yarn_high", 3.0)
              .d("yarn_magnitude", 1.0).i("rotary_offset", roff).i("inverse", 1)), RAD_OK);
    for (size_t i = 0; i < orig.size(); ++i) CHECK_NEAR(qkv.at((int64_t)i), orig[i], 1e-5f);

    A bad_inv = fwd; bad_inv.ps.back().ival = 2;
    CHECK_EQ(run("rope", bad_inv), RAD_E_INVAL);
    A bad_off = fwd; bad_off.ps[bad_off.ps.size() - 2].ival = 6;
    CHECK_EQ(run("rope", bad_off), RAD_E_SHAPE);
    A neg_off = fwd; neg_off.ps[neg_off.ps.size() - 2].ival = -2;
    CHECK_EQ(run("rope", neg_off), RAD_E_SHAPE);
    CHECK_EQ(run("rope", A().t(qkv).t(pos).i("M", M).i("head_dim", hd).i("n_head", nh)
                     .i("n_head_kv", nkv).d("theta", 10000.0).d("scale", 1.0).s("mode", "neox")
                     .s("ladder", "head").i("rotary_dim", rot).i("rotary_offset", 2)), RAD_E_SHAPE);
}

TEST(vha_postmix_mixes_heads_and_refuses_aliasing) {
    const int64_t M = 2, H = 3, D = 4, R = 2;
    std::vector<float> xv((size_t)(M * H * D)), uv((size_t)(H * R)), vv((size_t)(H * R));
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = round_dt(RAD_BF16, 0.25f * (float)((int)(i % 9) - 4));
    for (size_t i = 0; i < uv.size(); ++i) uv[i] = round_dt(RAD_BF16, 0.1f * (float)((int)i + 1));
    for (size_t i = 0; i < vv.size(); ++i) vv[i] = round_dt(RAD_BF16, -0.1f * (float)((int)i - 2));

    T x3(RAD_BF16, {M, H, D}), u0(RAD_BF16, {H, R}), u(RAD_BF16, {H, R}), v(RAD_BF16, {H, R});
    x3.f(xv); u.f(uv); v.f(vv);
    T out_id(RAD_BF16, {M, H, D}), out3(RAD_BF16, {M, H, D}), out2(RAD_BF16, {M, H * D});

    REQUIRE_EQ(run("vha_postmix", A().t(x3).t(u0).t(v).t(out_id).i("M", M).i("heads", H).i("head_dim", D).i("rank", R)
              .s("dtype", "bf16")), RAD_OK);
    for (size_t i = 0; i < xv.size(); ++i) CHECK_EQ(out_id.at((int64_t)i), xv[i]);

    REQUIRE_EQ(run("vha_postmix", A().t(x3).t(u).t(v).t(out3).i("M", M).i("heads", H).i("head_dim", D).i("rank", R)
            .s("dtype", "bf16")), RAD_OK);

    T x2(RAD_BF16, {M, H * D}); x2.f(xv);
    REQUIRE_EQ(run("vha_postmix", A().t(x2).t(u).t(v).t(out2).i("M", M).i("heads", H).i("head_dim", D).i("rank", R)
            .s("dtype", "bf16")), RAD_OK);

    for (int64_t m = 0; m < M; ++m)
        for (int64_t i = 0; i < H; ++i)
            for (int64_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int64_t j = 0; j < H; ++j) {
                    float m_ij = (i == j) ? 1.0f : 0.0f;
                    for (int64_t k = 0; k < R; ++k) m_ij += vv[i * R + k] * uv[j * R + k];
                    acc += round_dt(RAD_BF16, m_ij) * xv[m * H * D + j * D + d];
                }
                const float want = round_dt(RAD_BF16, acc);
                const int64_t idx = (m * H + i) * D + d;
                CHECK_EQ(out3.at(idx), want);
                CHECK_EQ(out2.at(idx), want);
            }

    CHECK_EQ(run("vha_postmix", A().t(x3).t(u).t(v).t(x3).i("M", M).i("heads", H).i("head_dim", D).i("rank", R)
                  .s("dtype", "bf16")), RAD_E_INVAL);
}

/* The head-range pair against the whole mix, which is how the attention ranks divide it: each adds
 * its own heads' part, the world sums the parts, and the finish folds the sum back into the rows of
 * the heads it holds. Not bit-identical by design: the whole form rounds I + V U^T one head pair at
 * a time, so the comparison carries a bf16 mix's rounding rather than an equality. */
TEST(vha_postmix_split_over_head_ranges_matches_the_whole_mix) {
    const int64_t M = 2, H = 6, D = 8, R = 4, H1 = 4, H2 = H - H1;
    std::vector<float> xv((size_t)(M * H * D)), uv((size_t)(H * R)), vv((size_t)(H * R));
    for (size_t i = 0; i < xv.size(); ++i)
        xv[i] = round_dt(RAD_BF16, 0.25f * (float)((int)(i % 11) - 5));
    for (size_t i = 0; i < uv.size(); ++i)
        uv[i] = round_dt(RAD_BF16, 0.08f * (float)((int)(i % 7) - 3));
    for (size_t i = 0; i < vv.size(); ++i)
        vv[i] = round_dt(RAD_BF16, 0.06f * (float)((int)(i % 5) - 2));

    std::vector<float> xlo((size_t)(M * H1 * D)), xhi((size_t)(M * H2 * D));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t i = 0; i < H; ++i)
            for (int64_t d = 0; d < D; ++d) {
                const float val = xv[(m * H + i) * D + d];
                (i < H1 ? xlo : xhi)[(m * (i < H1 ? H1 : H2) + (i < H1 ? i : i - H1)) * D + d] = val;
            }
    T x_lo(RAD_BF16, {M, H1, D}), x_hi(RAD_BF16, {M, H2, D});
    T u_lo(RAD_BF16, {H1, R}), u_hi(RAD_BF16, {H2, R});
    T v_lo(RAD_BF16, {H1, R}), v_hi(RAD_BF16, {H2, R});
    x_lo.f(xlo); x_hi.f(xhi);
    u_lo.f(std::vector<float>(uv.begin(), uv.begin() + H1 * R));
    u_hi.f(std::vector<float>(uv.begin() + H1 * R, uv.end()));
    v_lo.f(std::vector<float>(vv.begin(), vv.begin() + H1 * R));
    v_hi.f(std::vector<float>(vv.begin() + H1 * R, vv.end()));

    T part_lo(RAD_F32, {M, R, D}), part_hi(RAD_F32, {M, R, D}), part_sum(RAD_F32, {M, R, D});
    T out_lo(RAD_BF16, {M, H1, D}), out_hi(RAD_BF16, {M, H2, D});
    A p1; p1.t(x_lo).t(u_lo).t(part_lo).i("M", M).i("heads", H1).i("head_dim", D).i("rank", R)
            .s("dtype", "bf16");
    REQUIRE_EQ(run("vha_postmix_partial", p1), RAD_OK);
    A p2; p2.t(x_hi).t(u_hi).t(part_hi).i("M", M).i("heads", H2).i("head_dim", D).i("rank", R)
            .s("dtype", "bf16");
    REQUIRE_EQ(run("vha_postmix_partial", p2), RAD_OK);

    std::vector<float> psum((size_t)(M * R * D));
    for (int64_t i = 0; i < M * R * D; ++i) psum[(size_t)i] = part_lo.at(i) + part_hi.at(i);
    part_sum.f(psum);

    A f1; f1.t(x_lo).t(v_lo).t(part_sum).t(out_lo).i("M", M).i("heads", H1).i("head_dim", D)
            .i("rank", R).s("dtype", "bf16");
    REQUIRE_EQ(run("vha_postmix_finish", f1), RAD_OK);
    A f2; f2.t(x_hi).t(v_hi).t(part_sum).t(out_hi).i("M", M).i("heads", H2).i("head_dim", D)
            .i("rank", R).s("dtype", "bf16");
    REQUIRE_EQ(run("vha_postmix_finish", f2), RAD_OK);

    T xall(RAD_BF16, {M, H, D}), uall(RAD_BF16, {H, R}), vall(RAD_BF16, {H, R});
    T outall(RAD_BF16, {M, H, D});
    xall.f(xv); uall.f(uv); vall.f(vv);
    A w; w.t(xall).t(uall).t(vall).t(outall).i("M", M).i("heads", H).i("head_dim", D).i("rank", R)
          .s("dtype", "bf16");
    REQUIRE_EQ(run("vha_postmix", w), RAD_OK);

    for (int64_t m = 0; m < M; ++m)
        for (int64_t i = 0; i < H; ++i) {
            const T& got = i < H1 ? out_lo : out_hi;
            const int64_t li = i < H1 ? i : i - H1;
            for (int64_t d = 0; d < D; ++d) {
                const float want = outall.at((m * H + i) * D + d);
                CHECK_NEAR(got.at((m * (i < H1 ? H1 : H2) + li) * D + d), want,
                           0.02f * (1.0f + std::fabs(want)));
            }
        }

    /* The part is the world's, in f32, whatever the activation dtype: a bf16 part would round every
     * rank's contribution before the sum. */
    T part_bf(RAD_BF16, {M, R, D});
    A pb; pb.t(x_lo).t(u_lo).t(part_bf).i("M", M).i("heads", H1).i("head_dim", D).i("rank", R)
            .s("dtype", "bf16");
    CHECK_EQ(run("vha_postmix_partial", pb), RAD_E_DTYPE);
    A fa; fa.t(x_lo).t(v_lo).t(part_sum).t(x_lo).i("M", M).i("heads", H1).i("head_dim", D)
            .i("rank", R).s("dtype", "bf16");
    CHECK_EQ(run("vha_postmix_finish", fa), RAD_E_INVAL);
}

TEST(hca_compress_pools_norms_rotates_and_scatters_pages) {
    const int64_t M = 3, n = 8, ratio = 4, rot = 4, roff = 4;
    const float eps = 1e-6f, theta = 160000.0f;
    RadYarn yarn{ 16.0f, 1.0f, 3.0f, 1.0f };
    std::vector<float> kgv((size_t)(M * ratio * 2 * n)), apev((size_t)(ratio * n)), wv((size_t)n);
    for (size_t i = 0; i < kgv.size(); ++i) kgv[i] = round_dt(RAD_BF16, 0.2f * std::sin((float)i * 0.37f));
    for (size_t i = 0; i < apev.size(); ++i) apev[i] = 0.1f * std::cos((float)i * 0.23f);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = 0.8f + 0.1f * (float)i;

    T kg(RAD_BF16, {M * ratio, 2 * n}); kg.f(kgv);
    T ape(RAD_F32, {ratio, n}); ape.f(apev);
    T w(RAD_F32, {n}); w.f(wv);
    T pos1(RAD_I32, {2}); pos1.n({0, 128});
    T out_flat(RAD_BF16, {2, n});

    REQUIRE_EQ(run("hca_compress", A().t(kg).t(ape).t(w).tnull().t(pos1).t(out_flat)
                .i("M", 2).i("n", n).i("ratio", ratio).i("rotary_dim", rot).i("rotary_offset", roff)
                .i("block_size", ratio).d("eps", eps).d("theta", theta).s("dtype", "bf16")
                .d("yarn_factor", 16.0).d("yarn_low", 1.0).d("yarn_high", 3.0).d("yarn_magnitude", 1.0)), RAD_OK);

    auto ref_block = [&](int64_t b, int64_t pv) {
        std::vector<float> buf((size_t)n);
        double ss = 0.0;
        for (int64_t c = 0; c < n; ++c) {
            float mx = -1e30f;
            for (int64_t j = 0; j < ratio; ++j)
                mx = std::max(mx, kgv[(b * ratio + j) * 2 * n + n + c] + apev[j * n + c]);
            float num = 0.0f, den = 0.0f;
            for (int64_t j = 0; j < ratio; ++j) {
                const float ew = ref_exp(kgv[(b * ratio + j) * 2 * n + n + c] + apev[j * n + c] - mx);
                den += ew; num += ew * kgv[(b * ratio + j) * 2 * n + c];
            }
            buf[(size_t)c] = round_dt(RAD_BF16, num / den);
            ss += (double)buf[(size_t)c] * (double)buf[(size_t)c];
        }
        const float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int64_t c = 0; c < n; ++c) buf[(size_t)c] = round_dt(RAD_BF16, buf[(size_t)c] * inv * wv[c]);
        for (int64_t i = 0; i < rot / 2; ++i) {
            const float iv = yarn.frequency(1.0f / ref_pow(theta, (float)(2 * i) / (float)rot), (int)i);
            const float cs = ref_cos((float)pv * iv), sn = ref_sin((float)pv * iv);
            const float x0 = buf[(size_t)(roff + 2 * i)], x1 = buf[(size_t)(roff + 2 * i + 1)];
            buf[(size_t)(roff + 2 * i)] = round_dt(RAD_BF16, x0 * cs - x1 * sn);
            buf[(size_t)(roff + 2 * i + 1)] = round_dt(RAD_BF16, x0 * sn + x1 * cs);
        }
        return buf;
    };

    const int64_t p1[2] = { 0, 128 };
    for (int64_t b = 0; b < 2; ++b) {
        auto want = ref_block(b, p1[b]);
        for (int64_t c = 0; c < n; ++c) CHECK_NEAR(out_flat.at(b * n + c), want[(size_t)c], 1e-6f);
    }

    T page(RAD_I32, {M}); page.n({-1, 2, 0});
    T pos2(RAD_I32, {M, 2}); pos2.n({999, -1, 256, -1, 0, -1});
    T out_cache(RAD_BF16, {4, 1, 4, 2});
    out_cache.f(std::vector<float>((size_t)(4 * n), 7.5f));
    REQUIRE_EQ(run("hca_compress", A().t(kg).t(ape).t(w).t(page).t(pos2).t(out_cache)
                  .i("M", M).i("n", n).i("ratio", ratio).i("rotary_dim", rot).i("rotary_offset", roff)
                  .i("block_size", ratio).d("eps", eps).d("theta", theta).s("dtype", "bf16")
                  .d("yarn_factor", 16.0).d("yarn_low", 1.0).d("yarn_high", 3.0).d("yarn_magnitude", 1.0)), RAD_OK);
    for (int64_t p_idx : { 1, 3 })
        for (int64_t c = 0; c < n; ++c) CHECK_EQ(out_cache.at(p_idx * n + c), 7.5f);
    for (auto [b, slot, pv] : std::vector<std::tuple<int64_t, int64_t, int64_t>>{{1, 2, 256}, {2, 0, 0}}) {
        auto want = ref_block(b, pv);
        for (int64_t c = 0; c < n; ++c) CHECK_NEAR(out_cache.at(slot * n + c), want[(size_t)c], 1e-6f);
    }

    /* Band ceiling M=5 above 1-row live tensors must succeed using the operand's row count. */
    T kg1(RAD_BF16, {ratio, 2 * n}); kg1.f(std::vector<float>(kgv.begin(), kgv.begin() + ratio * 2 * n));
    T pg1(RAD_I32, {1}); pg1.n({1});
    T pos1_b(RAD_I32, {1}); pos1_b.n({0});
    REQUIRE_EQ(run("hca_compress", A().t(kg1).t(ape).t(w).t(pg1).t(pos1_b).t(out_cache)
                .i("M", 5).i("n", n).i("ratio", ratio).i("rotary_dim", rot).i("rotary_offset", roff)
                .i("block_size", ratio).d("eps", eps).d("theta", theta).s("dtype", "bf16")
                .d("yarn_factor", 16.0).d("yarn_low", 1.0).d("yarn_high", 3.0).d("yarn_magnitude", 1.0)), RAD_OK);
    auto want0 = ref_block(0, 0);
    for (int64_t c = 0; c < n; ++c) CHECK_NEAR(out_cache.at(1 * n + c), want0[(size_t)c], 1e-6f);
}

TEST(hca_attn_combines_compressed_and_window_with_sink) {
    const int64_t M = 4, H = 2, D = 4, ratio = 4, win = 3, bs = 2;
    const float scale = 0.5f;
    std::vector<float> qv((size_t)(M * H * D)), ckv((size_t)(3 * D)), rkv((size_t)(5 * bs * D));
    for (size_t i = 0; i < qv.size(); ++i) qv[i] = 0.25f * std::sin((float)i * 0.41f);
    for (size_t i = 0; i < ckv.size(); ++i) ckv[i] = 0.3f * std::cos((float)i * 0.29f);
    for (size_t i = 0; i < rkv.size(); ++i) rkv[i] = 0.2f * std::sin((float)i * 0.17f + 0.5f);

    T q(RAD_F32, {M, H, D}); q.f(qv);
    T comp_kv(RAD_F32, {3, D}); comp_kv.f(ckv);
    T comp_bt(RAD_I32, {2, 2}); comp_bt.n({1, -1, 0, 2});
    T raw_kv(RAD_F32, {5, 1, bs, D}); raw_kv.f(rkv);
    T raw_bt(RAD_I32, {2, 4}); raw_bt.n({2, 0, 4, -1, 1, 3, 2, 0});
    T pos(RAD_I32, {M}); pos.n({1, 5, 0, 7});
    T cu(RAD_I32, {3}); cu.n({0, 2, 4});
    T sinks(RAD_F32, {H}); sinks.f({-1.0f, 0.5f});
    T out(RAD_F32, {M, H, D});

    A a; a.t(q).t(comp_kv).t(comp_bt).t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks).t(out)
          .i("M", M).i("heads", H).i("latent_dim", D).i("ratio", ratio).i("window", win)
          .i("block_size", bs).d("scale", scale).s("dtype", "f32");
    REQUIRE_EQ(run("hca_attn", a), RAD_OK);

    for (int64_t r = 0; r < M; ++r) {
        const int64_t seq = (r < 2) ? 0 : 1;
        const int64_t p   = pos.iat(r);
        const int64_t nc  = (p + 1) / ratio;
        const int64_t wlo = std::max<int64_t>(0, p - win + 1), whi = p + 1;
        for (int64_t h = 0; h < H; ++h) {
            std::vector<const float*> ptrs;
            std::vector<float> scs;
            for (int64_t j = 0; j < nc; ++j) {
                const int64_t pg = comp_bt.iat(seq * 2 + j);
                if (pg < 0) continue;
                const float* kp = &ckv[(size_t)(pg * D)];
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) dot += qv[(r * H + h) * D + d] * kp[d];
                ptrs.push_back(kp); scs.push_back(dot * scale);
            }
            for (int64_t t = wlo; t < whi; ++t) {
                const int64_t pg = raw_bt.iat(seq * 4 + t / bs);
                if (pg < 0) continue;
                const float* kp = &rkv[(size_t)((pg * bs + t % bs) * D)];
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) dot += qv[(r * H + h) * D + d] * kp[d];
                ptrs.push_back(kp); scs.push_back(dot * scale);
            }
            float mx = sinks.at(h);
            for (float s : scs) mx = std::max(mx, s);
            float den = ref_exp(sinks.at(h) - mx);
            std::vector<float> acc((size_t)D, 0.0f);
            for (size_t i = 0; i < scs.size(); ++i) {
                const float w = ref_exp(scs[i] - mx);
                den += w;
                for (int64_t d = 0; d < D; ++d) acc[(size_t)d] += w * ptrs[i][d];
            }
            for (int64_t d = 0; d < D; ++d)
                CHECK_NEAR(out.at((r * H + h) * D + d), acc[(size_t)d] / den, 1e-6f);
        }
    }

    /* Stronger sink shrinks output magnitude; all -1 pages produce exact zeros (no NaN). */
    T out_hi(RAD_F32, {M, H, D});
    sinks.f({4.0f, 5.5f});
    A ahi; ahi.t(q).t(comp_kv).t(comp_bt).t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks).t(out_hi)
              .i("M", M).i("heads", H).i("latent_dim", D).i("ratio", ratio).i("window", win)
              .i("block_size", bs).d("scale", scale).s("dtype", "f32");
    REQUIRE_EQ(run("hca_attn", ahi), RAD_OK);
    for (int64_t rh = 0; rh < M * H; ++rh) {
        double n0 = 0.0, n1 = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            n0 += out.at(rh * D + d) * out.at(rh * D + d);
            n1 += out_hi.at(rh * D + d) * out_hi.at(rh * D + d);
        }
        if (n0 > 1e-12) CHECK(n1 < n0);
    }

    comp_bt.n({-1, -1, -1, -1});
    raw_bt.n({-1, -1, -1, -1, -1, -1, -1, -1});
    REQUIRE_EQ(run("hca_attn", ahi), RAD_OK);
    for (int64_t i = 0; i < M * H * D; ++i) CHECK_EQ(out_hi.at(i), 0.0f);
}

/* A RAD_KV_WINDOW group's table starts at the sequence's first held block and its seqused counts
 * from there (core/sched/batch.cpp), so with `raw_used` raw token t of sequence s is at column
 * (t - first) / block_size, first = positions[cu[s]] + rows - raw_used[s]. The same keys through
 * the rebased table and through an absolute one (no raw_used) give the same output, and a table
 * only as wide as the held span still reaches the newest keys. */
TEST(hca_attn_raw_used_indexes_a_rebased_window_table) {
    const int64_t H = 2, D = 4, ratio = 4, win = 3, bs = 2;
    const float scale = 0.5f;
    /* Sequence 0: a 3-row chunk at positions 9..11 whose table starts at 8 (blocks 4, 5);
     * sequence 1: one decode row at 6, its table starting at 4 (blocks 2, 3). */
    const std::vector<int32_t> posv = { 9, 10, 11, 6 };
    const std::vector<int64_t> first = { 8, 4 };
    const int64_t M = 4, pages = 9;
    std::vector<float> qv((size_t)(M * H * D)), ckv((size_t)(4 * D)), rkv((size_t)(pages * bs * D));
    for (size_t i = 0; i < qv.size(); ++i) qv[i] = 0.25f * std::sin((float)i * 0.37f);
    for (size_t i = 0; i < ckv.size(); ++i) ckv[i] = 0.3f * std::cos((float)i * 0.23f);
    for (size_t i = 0; i < rkv.size(); ++i) rkv[i] = 0.2f * std::sin((float)i * 0.19f + 0.3f);
    T q(RAD_F32, {M, H, D}); q.f(qv);
    T comp_kv(RAD_F32, {4, D}); comp_kv.f(ckv);
    T comp_bt(RAD_I32, {2, 3}); comp_bt.n({3, 1, 0, 2, -1, -1});
    T raw_kv(RAD_F32, {pages, 1, bs, D}); raw_kv.f(rkv);
    /* Absolute tables (6 blocks each): sequence 0 holds blocks 4, 5 at pages 7, 2; sequence 1
     * blocks 2, 3 at pages 5, 8. The rebased tables hold the same pages from their first block. */
    T abs_bt(RAD_I32, {2, 6}); abs_bt.n({-1, -1, -1, -1, 7, 2, -1, -1, 5, 8, -1, -1});
    T reb_bt(RAD_I32, {2, 2}); reb_bt.n({7, 2, 5, 8});
    T used(RAD_I32, {2});
    used.n({ (int32_t)(posv[0] + 3 - first[0]), (int32_t)(posv[3] + 1 - first[1]) });
    T pos(RAD_I32, {M}); pos.n(std::vector<int64_t>(posv.begin(), posv.end()));
    T cu(RAD_I32, {3}); cu.n({0, 3, 4});
    T sinks(RAD_F32, {H}); sinks.f({-0.5f, 0.25f});
    T out_abs(RAD_F32, {M, H, D}), out_reb(RAD_F32, {M, H, D}), out_bad(RAD_F32, {M, H, D});
    auto args = [&](A& a, const T& bt, bool with_used, T& out) {
        a.t(q).t(comp_kv).t(comp_bt).t(raw_kv).t(bt);
        if (with_used) a.t(used); else a.tnull();
        a.t(pos).t(cu).t(sinks).t(out).i("M", M).i("heads", H).i("latent_dim", D)
         .i("ratio", ratio).i("window", win).i("block_size", bs).d("scale", scale)
         .s("dtype", "f32");
    };
    A aa; args(aa, abs_bt, false, out_abs);
    REQUIRE_EQ(run("hca_attn", aa), RAD_OK);
    A ar; args(ar, reb_bt, true, out_reb);
    REQUIRE_EQ(run("hca_attn", ar), RAD_OK);
    for (int64_t i = 0; i < M * H * D; ++i) CHECK_EQ(out_reb.at(i), out_abs.at(i));

    /* The expected value, from the absolute table: compressed entries then window keys. */
    for (int64_t r = 0; r < M; ++r) {
        const int64_t seq = r < 3 ? 0 : 1, p = posv[(size_t)r];
        for (int64_t h = 0; h < H; ++h) {
            std::vector<const float*> keys;
            for (int64_t j = 0; j < std::min<int64_t>((p + 1) / ratio, 3); ++j) {
                const int64_t pg = comp_bt.iat(seq * 3 + j);
                if (pg >= 0) keys.push_back(&ckv[(size_t)(pg * D)]);
            }
            for (int64_t t = std::max<int64_t>(0, p - win + 1); t <= p; ++t) {
                const int64_t pg = abs_bt.iat(seq * 6 + t / bs);
                if (pg >= 0) keys.push_back(&rkv[(size_t)((pg * bs + t % bs) * D)]);
            }
            CHECK(!keys.empty());
            std::vector<float> sc;
            float mx = sinks.at(h);
            for (const float* k : keys) {
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) dot += qv[(size_t)((r * H + h) * D + d)] * k[d];
                sc.push_back(dot * scale);
                mx = std::max(mx, sc.back());
            }
            float den = ref_exp(sinks.at(h) - mx);
            std::vector<float> acc((size_t)D, 0.0f);
            for (size_t i = 0; i < keys.size(); ++i) {
                const float w = ref_exp(sc[i] - mx);
                den += w;
                for (int64_t d = 0; d < D; ++d) acc[(size_t)d] += w * keys[i][d];
            }
            for (int64_t d = 0; d < D; ++d)
                CHECK_NEAR(out_reb.at((r * H + h) * D + d), acc[(size_t)d] / den, 1e-6f);
        }
    }

    /* The rebased table read without raw_used (today's absolute indexing) is a different set of
     * keys: the fix is what makes a window group's table readable. */
    A ab; args(ab, reb_bt, false, out_bad);
    REQUIRE_EQ(run("hca_attn", ab), RAD_OK);
    bool differs = false;
    for (int64_t i = 0; i < M * H * D; ++i) differs |= out_bad.at(i) != out_abs.at(i);
    CHECK(differs);

    /* A raw_used of the wrong dtype or too few sequences is refused. */
    T used_short(RAD_I32, {1}); used_short.n({3});
    CHECK_EQ(run("hca_attn", A().t(q).t(comp_kv).t(comp_bt).t(raw_kv).t(reb_bt).t(used_short).t(pos).t(cu).t(sinks)
              .t(out_reb).i("M", M).i("heads", H).i("latent_dim", D).i("ratio", ratio)
              .i("window", win).i("block_size", bs).d("scale", scale).s("dtype", "f32")), RAD_E_SHAPE);
    T used_f(RAD_F32, {2}); used_f.f({3.0f, 3.0f});
    CHECK_EQ(run("hca_attn", A().t(q).t(comp_kv).t(comp_bt).t(raw_kv).t(reb_bt).t(used_f).t(pos).t(cu).t(sinks)
              .t(out_reb).i("M", M).i("heads", H).i("latent_dim", D).i("ratio", ratio)
              .i("window", win).i("block_size", bs).d("scale", scale).s("dtype", "f32")), RAD_E_DTYPE);
}

/* A block drafter's form (ERNIE-5.5's DSpark, `anchor` 1): every row of a sequence sees the same
 * keys, the window behind its first row (the anchor) and every row of the block, its own later
 * rows included. At `ratio` 0 there are no compressed entries and comp_kv / comp_bt are absent.
 * Each row's result equals an ordinary causal row at the block's last position whose window is
 * widened to reach back to the anchor's: the same keys in the same order. */
TEST(hca_attn_anchor_block_shares_the_anchor_window_and_sees_the_whole_block) {
    const int64_t H = 2, D = 4, win = 4, bs = 2;
    const float scale = 0.5f;
    /* Sequence 0: a 3-row block at 6..8 (anchor 6, keys 3..8); sequence 1: 2 rows at 1..2. */
    const std::vector<int32_t> posv = { 6, 7, 8, 1, 2 };
    const int64_t M = 5, pages = 8, blocks = 5;
    std::vector<float> qv((size_t)(M * H * D)), rkv((size_t)(pages * bs * D));
    for (size_t i = 0; i < qv.size(); ++i) qv[i] = 0.25f * std::sin((float)i * 0.43f);
    for (size_t i = 0; i < rkv.size(); ++i) rkv[i] = 0.2f * std::sin((float)i * 0.21f + 0.7f);
    T q(RAD_F32, {M, H, D}); q.f(qv);
    T raw_kv(RAD_F32, {pages, 1, bs, D}); raw_kv.f(rkv);
    T raw_bt(RAD_I32, {2, blocks}); raw_bt.n({3, 6, 0, 5, 7, 1, 4, -1, -1, -1});
    T pos(RAD_I32, {M}); pos.n(std::vector<int64_t>(posv.begin(), posv.end()));
    T cu(RAD_I32, {3}); cu.n({0, 3, 5});
    T sinks(RAD_F32, {H}); sinks.f({-0.75f, 0.4f});
    T out(RAD_F32, {M, H, D});
    REQUIRE_EQ(run("hca_attn", A().t(q).tnull().tnull().t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks).t(out)
          .i("M", M).i("heads", H).i("latent_dim", D).i("ratio", 0).i("window", win)
          .i("block_size", bs).d("scale", scale).s("dtype", "f32").i("anchor", 1)), RAD_OK);

    for (int64_t r = 0; r < M; ++r) {
        const int64_t seq = r < 3 ? 0 : 1;
        const int64_t anc = seq == 0 ? 6 : 1, end = seq == 0 ? 8 : 2;
        for (int64_t h = 0; h < H; ++h) {
            std::vector<const float*> keys;
            for (int64_t t = std::max<int64_t>(0, anc - win + 1); t <= end; ++t) {
                const int64_t pg = raw_bt.iat(seq * blocks + t / bs);
                if (pg >= 0) keys.push_back(&rkv[(size_t)((pg * bs + t % bs) * D)]);
            }
            REQUIRE(!keys.empty());
            std::vector<float> sc;
            float mx = sinks.at(h);
            for (const float* k : keys) {
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) dot += qv[(size_t)((r * H + h) * D + d)] * k[d];
                sc.push_back(dot * scale);
                mx = std::max(mx, sc.back());
            }
            float den = ref_exp(sinks.at(h) - mx);
            std::vector<float> acc((size_t)D, 0.0f);
            for (size_t i = 0; i < keys.size(); ++i) {
                const float w = ref_exp(sc[i] - mx);
                den += w;
                for (int64_t d = 0; d < D; ++d) acc[(size_t)d] += w * keys[i][d];
            }
            for (int64_t d = 0; d < D; ++d)
                CHECK_NEAR(out.at((r * H + h) * D + d), acc[(size_t)d] / den, 1e-6f);
        }
    }

    /* The causal form at the same keys: the block's first row sees only itself and its window,
     * so it differs from the anchor form, while the block's last row with the window widened to
     * the anchor's reach is the same computation, bit for bit. */
    T out_c(RAD_F32, {M, H, D});
    REQUIRE_EQ(run("hca_attn", A().t(q).tnull().tnull().t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks).t(out_c)
          .i("M", M).i("heads", H).i("latent_dim", D).i("ratio", 0).i("window", win)
          .i("block_size", bs).d("scale", scale).s("dtype", "f32")), RAD_OK);
    bool first_differs = false;
    for (int64_t i = 0; i < H * D; ++i) first_differs |= out_c.at(i) != out.at(i);
    CHECK(first_differs);
    T out_w(RAD_F32, {M, H, D});
    REQUIRE_EQ(run("hca_attn", A().t(q).tnull().tnull().t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks).t(out_w)
          .i("M", M).i("heads", H).i("latent_dim", D).i("ratio", 0).i("window", win + 2)
          .i("block_size", bs).d("scale", scale).s("dtype", "f32")), RAD_OK);
    for (int64_t i = 0; i < H * D; ++i) CHECK_EQ(out_w.at(2 * H * D + i), out.at(2 * H * D + i));

    /* With compressed entries, the anchor bounds them too: (anchor + 1) / ratio blocks. Anchor 6
     * at ratio 4 sees one block, while the causal row at 8 would see two. */
    std::vector<float> ckv((size_t)(3 * D));
    for (size_t i = 0; i < ckv.size(); ++i) ckv[i] = 0.3f * std::cos((float)i * 0.31f);
    T comp_kv(RAD_F32, {3, D}); comp_kv.f(ckv);
    T comp_bt(RAD_I32, {2, 3}); comp_bt.n({2, 0, -1, 1, -1, -1});
    T out_r(RAD_F32, {M, H, D}), out_r2(RAD_F32, {M, H, D});
    REQUIRE_EQ(run("hca_attn", A().t(q).t(comp_kv).t(comp_bt).t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks).t(out_r)
            .i("M", M).i("heads", H).i("latent_dim", D).i("ratio", 4).i("window", win)
            .i("block_size", bs).d("scale", scale).s("dtype", "f32").i("anchor", 1)), RAD_OK);
    /* Block 1 (page 0) is past the anchor's reach: removing it changes nothing. */
    comp_bt.n({2, -1, -1, 1, -1, -1});
    REQUIRE_EQ(run("hca_attn", A().t(q).t(comp_kv).t(comp_bt).t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks)
              .t(out_r2).i("M", M).i("heads", H).i("latent_dim", D).i("ratio", 4)
              .i("window", win).i("block_size", bs).d("scale", scale).s("dtype", "f32")
              .i("anchor", 1)), RAD_OK);
    bool any_comp = false;
    for (int64_t i = 0; i < M * H * D; ++i) {
        CHECK_EQ(out_r2.at(i), out_r.at(i));
        any_comp |= out_r.at(i) != out.at(i);
    }
    CHECK(any_comp);   /* the one visible block (page 2) does enter */

    /* ratio > 0 with comp operands absent, and an anchor other than 0 or 1, are refused. */
    CHECK_EQ(run("hca_attn", A().t(q).tnull().tnull().t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks).t(out)
              .i("M", M).i("heads", H).i("latent_dim", D).i("ratio", 4).i("window", win)
              .i("block_size", bs).d("scale", scale).s("dtype", "f32").i("anchor", 1)), RAD_E_INVAL);
    CHECK_EQ(run("hca_attn", A().t(q).tnull().tnull().t(raw_kv).t(raw_bt).tnull().t(pos).t(cu).t(sinks).t(out)
               .i("M", M).i("heads", H).i("latent_dim", D).i("ratio", 0).i("window", win)
               .i("block_size", bs).d("scale", scale).s("dtype", "f32").i("anchor", 2)), RAD_E_INVAL);
}

TEST(mla_project_asymmetric_w_stride_and_offset) {
    const int64_t M = 2, H = 3, L = 6, dk = 3, dv = 4, ws = dk + dv;
    T w(RAD_BF16, {H * ws, L});
    for (int64_t h = 0; h < H; ++h)
        for (int64_t r = 0; r < ws; ++r)
            for (int64_t k = 0; k < L; ++k)
                st_dt(RAD_BF16, w.t.data, (h * ws + r) * L + k, 0.05f * (float)((h + 1) * (r + 1) - (k + 2)));

    T xk(RAD_BF16, {M, H, dk}), ok(RAD_BF16, {M, H, L});
    for (int64_t i = 0; i < M * H * dk; ++i) st_dt(RAD_BF16, xk.t.data, i, 0.1f * (float)((i % 7) - 3));
    A ak;
    ak.t(xk).t(w).t(ok).i("M", M).i("heads", H).i("head_dim", dk).i("latent_dim", L)
      .i("w_stride", ws).i("w_offset", 0).s("mode", "absorb").s("dtype", "bf16");
    REQUIRE_EQ(run("mla_project", ak), RAD_OK);
    for (int64_t r = 0; r < M; ++r)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t k = 0; k < L; ++k) {
                float acc = 0.0f;
                for (int64_t d = 0; d < dk; ++d)
                    acc += xk.at((r * H + h) * dk + d) * w.at((h * ws + d) * L + k);
                CHECK_EQ(ok.at((r * H + h) * L + k), round_dt(RAD_BF16, acc));
            }

    T xv(RAD_BF16, {M, H, L}), ov(RAD_BF16, {M, H, dv});
    for (int64_t i = 0; i < M * H * L; ++i) st_dt(RAD_BF16, xv.t.data, i, 0.1f * (float)((i % 5) - 2));
    A av;
    av.t(xv).t(w).t(ov).i("M", M).i("heads", H).i("head_dim", dv).i("latent_dim", L)
      .i("w_stride", ws).i("w_offset", dk).s("mode", "expand").s("dtype", "bf16");
    REQUIRE_EQ(run("mla_project", av), RAD_OK);
    for (int64_t r = 0; r < M; ++r)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t d = 0; d < dv; ++d) {
                float acc = 0.0f;
                for (int64_t k = 0; k < L; ++k)
                    acc += xv.at((r * H + h) * L + k) * w.at((h * ws + dk + d) * L + k);
                CHECK_EQ(ov.at((r * H + h) * dv + d), round_dt(RAD_BF16, acc));
            }

    A bad;
    bad.t(xv).t(w).t(ov).i("M", M).i("heads", H).i("head_dim", dv).i("latent_dim", L)
       .i("w_stride", ws).i("w_offset", dk + 1).s("mode", "expand").s("dtype", "bf16");
    CHECK_EQ(run("mla_project", bad), RAD_E_SHAPE);
}

TEST(dsa_index_store_and_token_score_end_to_end) {
    const int64_t n = 8, H = 4, bs = 4, win = 2, seqs = 2, pages = 3;
    const int64_t M_tok = 6; /* 5 keys for seq 0 (slots in pages 2,0) + 1 key + 1 invalid slot */
    T k(RAD_F8E4M3, {M_tok + 1, n}), ks(RAD_F32, {M_tok + 1, 1}), sm(RAD_I32, {M_tok + 1});
    T cache(RAD_U8, {pages, 1, bs, n + 8});
    std::memset(cache.mem.data(), 0, cache.mem.size());
    for (int64_t i = 0; i < (M_tok + 1) * n; ++i)
        st_dt(RAD_F8E4M3, k.t.data, i, 0.25f * (float)((i % 9) - 4));
    for (int64_t m = 0; m <= M_tok; ++m) st_dt(RAD_F32, ks.t.data, m, 0.5f + 0.125f * (float)m);
    /* Page 2 slots 0..3 -> t=0..3 of seq 0; page 0 slot 0 -> t=4 of seq 0; page 1 slot 0 -> t=0 of seq 1. */
    sm.n({8, 9, 10, 11, 0, 4, -1});
    A ast;
    ast.t(k).t(ks).t(sm).t(cache).i("M", M_tok + 1).i("n", n).i("block_size", bs);
    REQUIRE_EQ(run("dsa_index_store", ast), RAD_OK);

    /* Verify F32 scale was written into cache[page, 0, off, n..n+4). */
    for (int64_t m = 0; m < M_tok; ++m) {
        const int64_t sl = sm.iat(m), pg = sl / bs, off = sl % bs;
        const size_t boff = (size_t)((pg * bs + off) * (n + 8));
        float sc = 0.0f;
        std::memcpy(&sc, cache.mem.data() + boff + n, 4);
        CHECK_EQ(sc, ks.at(m));
    }

    const int64_t M = 3, cols = 8;
    T q(RAD_F8E4M3, {M, H, n}), qs(RAD_F32, {M, H}), gate(RAD_F32, {M, H});
    T bt(RAD_I32, {seqs, 2}), pos(RAD_I32, {M}), cu(RAD_I32, {seqs + 1}), out(RAD_F32, {M, cols});
    for (int64_t i = 0; i < M * H * n; ++i) st_dt(RAD_F8E4M3, q.t.data, i, 0.25f * (float)((i % 7) - 2));
    for (int64_t i = 0; i < M * H; ++i) {
        st_dt(RAD_F32, qs.t.data, i, 0.5f + 0.1f * (float)(i % 3));
        st_dt(RAD_F32, gate.t.data, i, (i % 2 == 0 ? 1.0f : -0.5f) * (1.0f + 0.2f * (float)(i / H)));
    }
    bt.n({2, 0, 1, -1});
    pos.n({5, 3, 1});
    cu.n({0, 2, 3});
    A asc;
    asc.t(q).t(qs).t(gate).t(cache).t(bt).t(pos).t(cu).t(out)
       .i("M", M).i("n", n).i("heads", H).i("window", win).i("block_size", bs)
       .i("seqs", seqs).s("dtype", "fp8_e4m3");
    REQUIRE_EQ(run("dsa_token_score", asc), RAD_OK);

    const float norm = 1.0f / std::sqrt((float)(H * n));
    for (int64_t r = 0; r < M; ++r) {
        const int64_t seq = (r < 2) ? 0 : 1;
        const int64_t rem_end = std::max<int64_t>(0, pos.iat(r) - win + 1);
        for (int64_t t = 0; t < cols; ++t) {
            if (t >= rem_end) { CHECK(out.at(r * cols + t) == -INFINITY); continue; }
            const int64_t pg = bt.iat(seq * 2 + t / bs);
            if (pg < 0) { CHECK(out.at(r * cols + t) == -INFINITY); continue; }
            const uint8_t* kp = cache.mem.data() + (pg * bs + t % bs) * (n + 8);
            float ksc = 0.0f;
            std::memcpy(&ksc, kp + n, 4);
            float sum = 0.0f;
            for (int64_t h = 0; h < H; ++h) {
                float dot = 0.0f;
                for (int64_t d = 0; d < n; ++d)
                    dot += q.at((r * H + h) * n + d) * rad_fp8e4m3_to_f32(kp[d]);
                sum += std::max(dot, 0.0f) * qs.at(r * H + h) * gate.at(r * H + h);
            }
            CHECK_NEAR(out.at(r * cols + t), sum * ksc * norm, 1e-6f);
        }
    }

    /* row_part=1 slice with cu_part + flattened 2D q[M*H, n], qs[M*H, 1]. */
    T q2(RAD_F8E4M3, {M * H, n}), qs2(RAD_F32, {M * H, 1});
    std::memcpy(q2.mem.data(), q.mem.data(), q.mem.size());
    std::memcpy(qs2.mem.data(), qs.mem.data(), qs.mem.size());
    T out_p(RAD_F32, {1, cols}), cu_p(RAD_I32, {seqs + 1});
    A ap;
    ap.t(q2).t(qs2).t(gate).t(cache).t(bt).t(pos).t(cu).t(out_p).t(cu_p)
      .i("M", 1).i("n", n).i("heads", H).i("window", win).i("block_size", bs)
      .i("seqs", seqs).i("row_part", 1).s("dtype", "fp8_e4m3");
    REQUIRE_EQ(run("dsa_token_score", ap), RAD_OK);
    CHECK_EQ(cu_p.iat(0), -1); CHECK_EQ(cu_p.iat(1), 1); CHECK_EQ(cu_p.iat(2), 2);
    for (int64_t t = 0; t < cols; ++t) CHECK_EQ(out_p.at(t), out.at(1 * cols + t));
}

TEST(dsa_token_select_ranks_ties_low_and_appends_window) {
    const int64_t M = 3, topk = 3, win = 2, bs = 4, seqs = 2, cols = 8;
    T sc(RAD_F32, {M, cols}), bt(RAD_I32, {seqs, 2}), pos(RAD_I32, {M}), cu(RAD_I32, {seqs + 1});
    T slots(RAD_I32, {M, topk + win}), len(RAD_I32, {M});
    bt.n({2, 0, 1, -1});
    cu.n({0, 2, 3});
    /* Row 0: pos=6 -> win=[5, 7), rem=[0, 5): ties at 0.5f and -0.0f vs +0.0f. */
    /* Row 1: pos=3 -> win=[2, 4), rem=[0, 2) (fewer than topk, plus unmapped skip). */
    /* Row 2: pos=3 on seq 1 -> block 0=page 1, valid window only for short ctx without scores. */
    pos.n({6, 3, 3});
    sc.f({
        0.5f, -0.0f, 1.5f, 0.5f, 0.5f, -9.0f, -9.0f, -9.0f,
        -INFINITY, 2.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    });
    A a;
    a.t(sc).t(bt).t(pos).t(cu).t(slots).t(len)
     .i("M", M).i("topk", topk).i("window", win).i("block_size", bs).i("seqs", seqs);
    REQUIRE_EQ(run("dsa_token_select", a), RAD_OK);

    /* Row 0: strictly above thr(0.5)=t2(10), then ties in index order t0(8), t3(11); window t5(1), t6(2). */
    CHECK_EQ(len.iat(0), 5);
    CHECK_EQ(slots.iat(0), 10); CHECK_EQ(slots.iat(1), 8); CHECK_EQ(slots.iat(2), 11);
    CHECK_EQ(slots.iat(3), 1);  CHECK_EQ(slots.iat(4), 2);
    /* Row 1: t0 has -inf (dropped), only t1(9) remote live + window t2(10), t3(11), padded -1. */
    CHECK_EQ(len.iat(1), 3);
    CHECK_EQ(slots.iat(5), 9); CHECK_EQ(slots.iat(6), 10); CHECK_EQ(slots.iat(7), 11);
    CHECK_EQ(slots.iat(8), -1); CHECK_EQ(slots.iat(9), -1);

    /* Short-context omit scores (null operand 0) selects up to topk remote + window. */
    T slots2(RAD_I32, {M, topk + win}), len2(RAD_I32, {M});
    A a2;
    a2.tnull().t(bt).t(pos).t(cu).t(slots2).t(len2)
      .i("M", M).i("topk", topk).i("window", win).i("block_size", bs).i("seqs", seqs);
    REQUIRE_EQ(run("dsa_token_select", a2), RAD_OK);
    CHECK_EQ(len2.iat(2), 4); /* rem=[0,2) -> slots 4,5; win=[2,4) -> slots 6,7 */
    CHECK_EQ(slots2.iat(2 * 5 + 0), 4); CHECK_EQ(slots2.iat(2 * 5 + 1), 5);
    CHECK_EQ(slots2.iat(2 * 5 + 2), 6); CHECK_EQ(slots2.iat(2 * 5 + 3), 7);
    CHECK_EQ(slots2.iat(2 * 5 + 4), -1);
}

TEST(mla_attn_sparse_combines_latent_rope_and_sink) {
    const int64_t M = 2, H = 2, L = 6, R = 4, bs = 4, pages = 2, max_sel = 4;
    const float scale = 0.25f;
    T q(RAD_BF16, {M, H, L}), qr(RAD_BF16, {M, H, R}), kv(RAD_BF16, {pages, 1, bs, L + R});
    T slots(RAD_I32, {M, max_sel}), len(RAD_I32, {M}), sinks(RAD_F32, {H}), out(RAD_BF16, {M, H, L});
    for (int64_t i = 0; i < M * H * L; ++i) st_dt(RAD_BF16, q.t.data, i, 0.1f * (float)((i % 7) - 3));
    for (int64_t i = 0; i < M * H * R; ++i) st_dt(RAD_BF16, qr.t.data, i, 0.15f * (float)((i % 5) - 2));
    for (int64_t i = 0; i < pages * bs * (L + R); ++i) st_dt(RAD_BF16, kv.t.data, i, 0.08f * (float)((i % 11) - 5));
    slots.n({5, -1, 1, 7,  2, 0, 99, 3});
    len.n({4, 0}); /* row 1 has length 0 -> exact zero output without NaN */
    sinks.f({0.5f, 1.2f});

    A a;
    a.t(q).t(qr).t(kv).t(slots).t(len).t(sinks).t(out)
     .i("M", M).i("heads", H).i("latent_dim", L).i("rope_dim", R)
     .i("block_size", bs).d("scale", scale).s("dtype", "bf16");
    REQUIRE_EQ(run("mla_attn_sparse", a), RAD_OK);

    for (int64_t h = 0; h < H; ++h) {
        std::vector<float> scs;
        std::vector<int64_t> bases;
        float mx = sinks.at(h);
        for (int64_t k = 0; k < 4; ++k) {
            const int64_t sl = slots.iat(k);
            if (sl < 0 || sl >= pages * bs) continue;
            const int64_t kb = sl * (L + R);
            float dot = 0.0f;
            for (int64_t d = 0; d < L; ++d) dot += q.at(h * L + d) * kv.at(kb + d);
            for (int64_t d = 0; d < R; ++d) dot += qr.at(h * R + d) * kv.at(kb + L + d);
            const float sc = dot * scale;
            mx = std::max(mx, sc);
            scs.push_back(sc);
            bases.push_back(kb);
        }
        float den = ref_exp(sinks.at(h) - mx);
        std::vector<float> acc((size_t)L, 0.0f);
        for (size_t i = 0; i < scs.size(); ++i) {
            const float w = ref_exp(scs[i] - mx);
            den += w;
            for (int64_t d = 0; d < L; ++d) acc[(size_t)d] += w * kv.at(bases[i] + d);
        }
        for (int64_t d = 0; d < L; ++d)
            CHECK_NEAR(out.at(h * L + d), round_dt(RAD_BF16, acc[(size_t)d] / den), 1e-2f);
        CHECK_EQ(out.at((1 * H + h) * L + 0), 0.0f);
    }

    /* Omit both optional operands (q_rope for R=0 and sinks). */
    len.n({2, 2});
    T sinks_b(RAD_BF16, {H});
    sinks_b.f({0.5f, 1.2f});
    A a0;
    a0.t(q).tnull().t(kv).t(slots).t(len).tnull().t(out)
      .i("M", M).i("heads", H).i("latent_dim", L).i("rope_dim", 0)
      .i("block_size", bs).d("scale", scale).s("dtype", "bf16");
    REQUIRE_EQ(run("mla_attn_sparse", a0), RAD_OK);
    a0.t(q).t(qr).t(kv).t(slots).t(len).t(sinks_b).t(out)
      .i("M", M).i("heads", H).i("latent_dim", L).i("rope_dim", R)
      .i("block_size", bs).d("scale", scale).s("dtype", "bf16");
    REQUIRE_EQ(run("mla_attn_sparse", a0), RAD_OK);
}

/* kv_dtype i8: the latent and rope row stored by kv_store into kv_store_i8's row (head_dim
 * (L + R) / 2, a f16 scale a half) and read back by mla_attn_sparse gives the bf16 cache's answer
 * to within the int8 rounding, the rope columns reading the second half's scale. A cache row of
 * the wrong width, or i8 named over a bf16 cache, is refused. */
TEST(mla_attn_sparse_reads_the_int8_latent_row) {
    const int64_t M = 2, H = 3, L = 16, R = 8, bs = 4, pages = 3, max_sel = 6, hd = (L + R) / 2;
    const float scale = 0.2f;
    T q(RAD_BF16, {M, H, L}), qr(RAD_BF16, {M, H, R});
    T kvb(RAD_BF16, {pages, 1, bs, L + R}), kv8(RAD_I8, {pages, 1, bs, 2 * hd + 4});
    T src(RAD_BF16, {pages * bs, L + R}), sm(RAD_I32, {pages * bs});
    T slots(RAD_I32, {M, max_sel}), len(RAD_I32, {M}), sinks(RAD_F32, {H});
    T ob(RAD_BF16, {M, H, L}), o8(RAD_BF16, {M, H, L});
    for (int64_t i = 0; i < M * H * L; ++i) st_dt(RAD_BF16, q.t.data, i, 0.1f * (float)((i % 9) - 4));
    for (int64_t i = 0; i < M * H * R; ++i) st_dt(RAD_BF16, qr.t.data, i, 0.12f * (float)((i % 5) - 2));
    /* The two halves at different magnitudes, so a wrong half's scale shows. */
    for (int64_t t = 0; t < pages * bs; ++t) {
        for (int64_t c = 0; c < L + R; ++c) {
            const float v = (c < hd ? 0.05f : 0.4f) * (float)(((t * 7 + c * 3) % 13) - 6);
            st_dt(RAD_BF16, src.t.data, t * (L + R) + c, v);
            st_dt(RAD_BF16, kvb.t.data, t * (L + R) + c, v);
        }
        st_int(RAD_I32, sm.t.data, t, t);
    }
    /* k = the first half, v = the second: the plugin's two views of its 576-wide row. */
    T k(RAD_BF16, {pages * bs, hd}), v(RAD_BF16, {pages * bs, hd});
    k.t.data = src.t.data;
    k.t.stride[0] = L + R;
    v.t.data = (uint8_t*)src.t.data + hd * 2;
    v.t.stride[0] = L + R;
    A st;
    st.t(k).t(v).t(sm).t(kv8).i("M", pages * bs).i("head_dim", hd).i("n_head_kv", 1)
      .i("block_size", bs).s("kv_dtype", "i8");
    REQUIRE_EQ(run("kv_store", st), RAD_OK);

    slots.n({ 5, 0, 11, -1, 3, 7,   2, 9, 4, 1, 6, 10 });
    len.n({ 6, 5 });
    sinks.f({ 0.3f, -0.4f, 1.1f });
    auto attend = [&](T& kv, T& out, const char* kvd) {
        A a;
        a.t(q).t(qr).t(kv).t(slots).t(len).t(sinks).t(out)
         .i("M", M).i("heads", H).i("latent_dim", L).i("rope_dim", R)
         .i("block_size", bs).d("scale", scale).s("dtype", "bf16").s("kv_dtype", kvd);
        return run("mla_attn_sparse", a);
    };
    REQUIRE_EQ(attend(kvb, ob, "bf16"), RAD_OK);
    REQUIRE_EQ(attend(kv8, o8, "i8"), RAD_OK);
    float worst = 0.0f;
    for (int64_t i = 0; i < M * H * L; ++i) {
        const float d = std::fabs(o8.at(i) - ob.at(i));
        worst = std::max(worst, d);
        CHECK_NEAR(o8.at(i), ob.at(i), 0.02f + 0.02f * std::fabs(ob.at(i)));
    }
    CHECK(worst > 0.0f); /* the int8 cache was read, not the bf16 one */

    T bad(RAD_I8, {pages, 1, bs, L + R});
    CHECK_EQ(attend(bad, o8, "i8"), RAD_E_SHAPE);
    CHECK_EQ(attend(kvb, o8, "i8"), RAD_E_DTYPE);
}

/* ================================================================== the numerics
 * Hand-written bit patterns, not round-trips: a round-trip through a broken pair of converters
 * passes. */
/* ================================================================== NemoChonk sparse attention
 * The `*` layers' new ops (libref/ref_sdsa.cpp) and the indexer chain they run with ERNIE's
 * scoring and selection, against nemochonk-ref/spec/attention.md: hand cases for each op, then the
 * whole layer after its projections against the PyTorch reference of §7 (tests/sdsa_golden.h,
 * tests/gen/mk_sdsa_golden.py). */

/* dsa_quant: one power-of-two scale a row, ceil(amax / 448) from the f32 bits, no transform; a zero
 * row is a zero scale and zero codes (floor 0), `floor` raises it; a [rows, k n] input reads as k
 * rows each. */
TEST(dsa_quant_is_pow2_e4m3_with_no_transform) {
    const int64_t n = 8;
    T x(RAD_BF16, {2, 2 * n}), q(RAD_F8E4M3, {4, n}), s(RAD_F32, {4, 1});
    /* Row 0: amax 112 = 448/4 exactly, scale 0.25. Row 1: amax 3 -> 3/448 -> 2^-7. Row 2: zeros.
     * Row 3: amax 0.5 -> 2^-9 (0.5/448 = 2^-9.8). */
    const float r0[n] = { 112.0f, -56.0f, 1.0f, 0.3f, -0.1f, 7.0f, 0.0f, -112.0f };
    const float r1[n] = { 3.0f, -1.5f, 0.75f, 0.01f, -2.0f, 1.0f, 0.5f, -0.25f };
    const float r3[n] = { 0.5f, -0.25f, 0.125f, 0.1f, 0.0f, 0.3f, -0.5f, 0.2f };
    for (int64_t d = 0; d < n; ++d) {
        x.set(d, r0[d]);
        x.set(n + d, r1[d]);
        x.set(2 * n + d, 0.0f);
        x.set(3 * n + d, r3[d]);
    }
    A a;
    a.t(x).t(q).t(s).i("M", 4).i("n", n).s("dtype", "bf16");
    REQUIRE_EQ(run("dsa_quant", a), RAD_OK);
    CHECK_EQ(s.at(0), 0.25f);
    CHECK_EQ(s.at(1), std::ldexp(1.0f, -7));
    CHECK_EQ(s.at(2), 0.0f);
    CHECK_EQ(s.at(3), std::ldexp(1.0f, -9));
    const float* rows[4] = { r0, r1, nullptr, r3 };
    for (int64_t r = 0; r < 4; ++r)
        for (int64_t d = 0; d < n; ++d) {
            const float xv = rows[r] ? round_dt(RAD_BF16, rows[r][d]) : 0.0f;
            const float want = s.at(r) == 0.0f ? 0.0f
                             : round_dt(RAD_F8E4M3, std::clamp(xv / s.at(r), -448.0f, 448.0f));
            CHECK_EQ(q.at(r * n + d), want);
        }
    /* A floor above the zero row's amax gives it a scale and still zero codes. */
    A f;
    f.t(x).t(q).t(s).i("M", 4).i("n", n).s("dtype", "bf16").d("floor", 1e-4);
    REQUIRE_EQ(run("dsa_quant", f), RAD_OK);
    CHECK_EQ(s.at(2), std::ldexp(1.0f, -22));   /* 1e-4 / 448 = 2.2e-7 -> 2^-22 */
    CHECK_EQ(q.at(2 * n), 0.0f);
    A z;
    z.t(x).t(q).t(s).i("M", 0).i("n", n).s("dtype", "bf16");
    CHECK_EQ(run("dsa_quant", z), RAD_E_SHAPE);
}

/* kv_store_fp8ds: the 528-byte row of §5.1 at head_dim 256 -- K codes, V codes, then sK0 sK1 sV0
 * sV1 -- each 128-group at its own power of two; an all-zero group is scale 0 and zero codes; a
 * negative slot writes nothing. Read back through mqa_attn_sparse's fp8_ds path it is the dequantized
 * value. */
TEST(kv_store_fp8ds_writes_the_528_byte_row) {
    const int64_t D = 256, bs = 2, pages = 2, row = 528;
    T k(RAD_BF16, {3, D}), v(RAD_BF16, {3, D}), sm(RAD_I32, {3}), kv(RAD_U8, {pages, 1, bs, row});
    std::memset(kv.mem.data(), 0xAB, kv.mem.size());
    for (int64_t t = 0; t < 3; ++t)
        for (int64_t d = 0; d < D; ++d) {
            k.set(t * D + d, (d < 128 ? 0.01f : 3.0f) * (float)((d * 7 + t) % 11 - 5));
            v.set(t * D + d, d < 128 ? 0.0f : 0.2f * (float)((d * 3 + t) % 9 - 4));
        }
    sm.n({3, -1, 0});
    A a;
    a.t(k).t(v).t(sm).t(kv).i("M", 3).i("head_dim", D).i("block_size", bs);
    REQUIRE_EQ(run("kv_store_fp8ds", a), RAD_OK);
    for (int64_t t : { 0, 2 }) {
        const int64_t sl = sm.iat(t);
        const uint8_t* rp = kv.mem.data() + sl * row;
        float sc[4];
        std::memcpy(sc, rp + 2 * D, 16);
        CHECK_EQ(sc[0], std::ldexp(1.0f, -13));   /* amax bf16(0.05) / 448 = 2^-13.1 */
        CHECK_EQ(sc[1], std::ldexp(1.0f, -4));    /* 15 / 448 = 2^-4.9 */
        CHECK_EQ(sc[2], 0.0f);                    /* V's first half is all zero */
        CHECK_EQ(sc[3], std::ldexp(1.0f, -9));    /* bf16(0.8) / 448 = 2^-9.1 */
        for (int64_t d = 0; d < 2 * D; ++d) {
            const T& src = d < D ? k : v;
            const float xv = src.at(t * D + (d % D));
            const float s = sc[d / 128];
            const float want = s == 0.0f ? 0.0f
                             : round_dt(RAD_F8E4M3, std::clamp(xv / s, -448.0f, 448.0f));
            CHECK_EQ(rad_fp8e4m3_to_f32(rp[d]), want);
        }
    }
    /* Slot 2 (page 1, offset 0) belonged to the padded row and is untouched. */
    CHECK_EQ(kv.mem[(size_t)(2 * row)], 0xAB);
}

/* mqa_attn_sparse: every head attends the same one K/V head through the row's slots; -1 and
 * out-of-range slots are skipped, length bounds the list, a row with no live slot is zero; q may be
 * a column view of a fused q|k|v row. At f32 p is not rounded, so this is the plain softmax. */
TEST(mqa_attn_sparse_is_a_softmax_over_the_selected_slots) {
    const int64_t M = 3, H = 2, D = 4, bs = 2, pages = 3, W = H * D + 2 * D;
    const float scale = 0.5f;
    T qkv(RAD_F32, {M, W}), kv(RAD_F32, {pages, 1, bs, 2 * D});
    T slots(RAD_I32, {M, 4}), len(RAD_I32, {M}), out(RAD_F32, {M, H, D});
    for (int64_t i = 0; i < M * W; ++i) qkv.set(i, 0.1f * (float)((i * 5) % 13 - 6));
    for (int64_t i = 0; i < pages * bs * 2 * D; ++i) kv.set(i, 0.07f * (float)((i * 3) % 17 - 8));
    slots.n({ 4, -1, 1, 99,   5, 0, 2, 3,   -1, 1, 2, 3 });
    len.n({ 4, 2, 1 });
    T q(RAD_F32, {1});
    q.t = qkv.t;
    q.t.rank = 2;
    q.t.shape[0] = M;
    q.t.shape[1] = H * D;
    q.t.stride[0] = W;
    q.t.stride[1] = 1;
    A a;
    a.t(q).t(kv).t(slots).t(len).t(out).i("M", M).i("heads", H).i("head_dim", D)
     .i("block_size", bs).d("scale", scale).s("dtype", "f32").s("kv_dtype", "f32");
    REQUIRE_EQ(run("mqa_attn_sparse", a), RAD_OK);
    for (int64_t r = 0; r < M; ++r)
        for (int64_t h = 0; h < H; ++h) {
            std::vector<int64_t> live;
            for (int64_t k = 0; k < len.iat(r); ++k) {
                const int64_t sl = slots.iat(r * 4 + k);
                if (sl >= 0 && sl < pages * bs) live.push_back(sl);
            }
            double mx = -1e30, den = 0.0;
            std::vector<double> lg;
            for (int64_t sl : live) {
                double dot = 0.0;
                for (int64_t d = 0; d < D; ++d)
                    dot += (double)qkv.at(r * W + h * D + d) * kv.at(sl * 2 * D + d);
                lg.push_back(dot * scale);
                mx = std::max(mx, lg.back());
            }
            for (int64_t d = 0; d < D; ++d) {
                double acc = 0.0;
                den = 0.0;
                for (size_t i = 0; i < live.size(); ++i) {
                    const double p = std::exp(lg[i] - mx);
                    den += p;
                    acc += p * kv.at(live[i] * 2 * D + D + d);
                }
                const double want = live.empty() ? 0.0 : acc / den;
                CHECK_NEAR(out.at((r * H + h) * D + d), want, 2e-6);
            }
        }
    CHECK_EQ(out.at((2 * H) * D), 0.0f);   /* row 2: its one listed slot is -1 */
    A z;
    z.t(q).t(kv).t(slots).t(len).t(out).i("M", 0).i("heads", H).i("head_dim", D)
     .i("block_size", bs).d("scale", scale).s("dtype", "f32").s("kv_dtype", "f32");
    CHECK_EQ(run("mqa_attn_sparse", z), RAD_E_SHAPE);
}

/* mqa_attn_sparse at bf16: §7 "Precision points" -- the numerator is Σ rd(p)·V with p rounded to
 * bf16 before the PV product, the denominator the f32 Σ p. Each row attends two slots whose V rows
 * are negatives of each other, and the logits sit a few thousandths apart, so the non-maximal p lies
 * in (0.98, 1) off the bf16 grid (step 2^-8 there) and the output is (rd(p0) - rd(p1))·V0 / Σ p:
 * a small difference the rounding of p moves by tens of percent, far beyond the bf16 output's ulp.
 * One head has p = 0.99902, which rounds to 1, so its exact output is 0 where the unrounded form is
 * not. The case checks that most outputs discriminate (the unrounded form misses by > 8
 * tolerances) before checking the op at the rounded value. */
TEST(mqa_attn_sparse_rounds_p_to_bf16_before_pv) {
    const int64_t M = 2, H = 2, D = 4, bs = 4, pages = 1, S = 2;
    const float scale = 0.0009765625f;   /* 2^-10: logit gaps of a few 1e-3 */
    T q(RAD_BF16, {M, H, D}), kv(RAD_BF16, {pages, 1, bs, 2 * D});
    T slots(RAD_I32, {M, S}), len(RAD_I32, {M}), out(RAD_BF16, {M, H, D});
    /* K: small integers, so q.K and its scaling are exact in f32. */
    const float kk[4][4] = { { 1, 0, 2, 0 }, { 3, 1, 0, 1 }, { 0, 5, 1, 2 }, { 7, 2, 3, 0 } };
    /* V: tokens 0/1 and 2/3 are negatives of each other, bf16-exact. */
    const float vv[4][4] = { { 1, -1, 0.5f, 2 }, { -1, 1, -0.5f, -2 },
                             { 0.25f, -0.75f, 1, 0.5f }, { -0.25f, 0.75f, -1, -0.5f } };
    for (int64_t t = 0; t < bs; ++t)
        for (int64_t d = 0; d < D; ++d) {
            kv.set(t * 2 * D + d, kk[t][d]);
            kv.set(t * 2 * D + D + d, vv[t][d]);
        }
    for (int64_t i = 0; i < M * H * D; ++i) q.set(i, (float)((i * 3) % 5 + 1));
    slots.n({ 0, 1,   2, 3 });
    len.n({ 2, 2 });
    A a;
    a.t(q).t(kv).t(slots).t(len).t(out).i("M", M).i("heads", H).i("head_dim", D)
     .i("block_size", bs).d("scale", scale).s("dtype", "bf16").s("kv_dtype", "bf16");
    REQUIRE_EQ(run("mqa_attn_sparse", a), RAD_OK);
    int discriminating = 0;
    for (int64_t r = 0; r < M; ++r)
        for (int64_t h = 0; h < H; ++h) {
            float lg[S], mx = -1e30f;
            for (int64_t k = 0; k < S; ++k) {
                const int64_t sl = slots.iat(r * S + k);
                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) dot += q.at((r * H + h) * D + d) * kk[sl][d];
                lg[k] = dot * scale;
                mx = std::max(mx, lg[k]);
            }
            for (int64_t d = 0; d < D; ++d) {
                double den = 0.0, num_rd = 0.0, num_ex = 0.0;
                for (int64_t k = 0; k < S; ++k) {
                    const float p = std::exp(lg[k] - mx);
                    const double v = vv[slots.iat(r * S + k)][d];
                    den += p;
                    num_rd += (double)round_dt(RAD_BF16, p) * v;
                    num_ex += (double)p * v;
                }
                const double want = num_rd / den, plain = num_ex / den;
                const double tol = std::ldexp(std::fabs(want), -8) + 1e-6;
                CHECK_NEAR(out.at((r * H + h) * D + d), want, tol);
                if (std::fabs(want - plain) > 8.0 * tol) ++discriminating;
            }
        }
    /* Most outputs must tell rd(p) from p, or the case would not catch a dropped rounding. */
    CHECK(discriminating >= 8);
}

/* mqa_attn_sparse with optional (o_q, o_scale) writes the exact same width-128 rotated int8 codes
 * and scales as standalone mqa_attn_sparse followed by had_quant_act_i8g at both group 128 and
 * group 256, including zero-length rows. */
TEST(mqa_attn_sparse_fused_had_quant_i8g_matches_standalone) {
    const int64_t M = 3, H = 2, D = 256, bs = 4, pages = 2, S = 4;
    const float scale = 0.0625f;
    T q(RAD_BF16, {M, H, D}), kv(RAD_BF16, {pages, 1, bs, 2 * D});
    T slots(RAD_I32, {M, S}), len(RAD_I32, {M});
    for (int64_t i = 0; i < pages * bs * 2 * D; ++i)
        kv.set(i, ((float)((i * 17 + 5) % 41) - 20.0f) * 0.05f);
    for (int64_t i = 0; i < M * H * D; ++i)
        q.set(i, ((float)((i * 13 + 3) % 37) - 18.0f) * 0.04f);
    slots.n({ 0, 2, -1, 5,   1, 3, 4, 7,   0, 1, 2, 3 });
    len.n({ 4, 3, 0 });

    T out_ref(RAD_BF16, {M, H * D});
    A a_ref;
    a_ref.t(q).t(kv).t(slots).t(len).t(out_ref).i("M", M).i("heads", H).i("head_dim", D)
         .i("block_size", bs).d("scale", scale).s("dtype", "bf16").s("kv_dtype", "bf16");
    REQUIRE_EQ(run("mqa_attn_sparse", a_ref), RAD_OK);

    for (int64_t grp : { int64_t(128), int64_t(256) }) {
        const int64_t ngrp = (H * D) / grp;
        T rq(RAD_I8, {M, H * D}), rs(RAD_F32, {M, ngrp});
        A aq;
        aq.t(out_ref).t(rq).t(rs).i("M", M).i("n", H * D).i("group", grp).s("dtype", "bf16");
        REQUIRE_EQ(run("had_quant_act_i8g", aq), RAD_OK);

        T out_f(RAD_BF16, {M, H * D}), fq(RAD_I8, {M, H * D}), fs(RAD_F32, {M, ngrp});
        A af;
        af.t(q).t(kv).t(slots).t(len).t(out_f).t(fq).t(fs)
          .i("M", M).i("heads", H).i("head_dim", D).i("block_size", bs)
          .d("scale", scale).s("dtype", "bf16").s("kv_dtype", "bf16");
        REQUIRE_EQ(run("mqa_attn_sparse", af), RAD_OK);
        CHECK(std::memcmp(out_ref.mem.data(), out_f.mem.data(), out_ref.mem.size()) == 0);
        CHECK(std::memcmp(rq.mem.data(), fq.mem.data(), rq.mem.size()) == 0);
        CHECK(std::memcmp(rs.mem.data(), fs.mem.data(), rs.mem.size()) == 0);
    }
}

namespace {

/* tests/gen/mk_sdsa_golden.py's sdsa_val: element i of a buffer from a 32-bit hash, uniform in
 * [-amp, amp] on a 1/1000 grid, then rounded to bf16 (by the caller's store). */
float sdsa_val(uint32_t seed, uint64_t i, float amp) {
    uint32_t h = (uint32_t)(i * 2654435761ull + (uint64_t)seed * 0x9E3779B1ull + 0x7F4A7C15ull);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return ((float)((int)(h % 2001u) - 1000) / 1000.0f) * amp;
}

/* A [rows, cols] view of `base` from (r0, c0), keeping its row stride. */
T sub(const T& base, int64_t r0, int64_t rows, int64_t c0, int64_t cols) {
    T v(base.t.dtype, {1});
    v.t = base.t;
    v.t.rank = 2;
    v.t.shape[0] = rows;
    v.t.shape[1] = cols;
    v.t.stride[1] = 1;
    v.t.data = (uint8_t*)base.t.data + (r0 * base.t.stride[0] + c0) * dt_bytes(base.t.dtype, 1);
    return v;
}

/* One `*` layer of an N-token request after its projections, queried at its last Tq positions,
 * through the op chain rad_block_sdsa.h issues:
 *   layernorm (k_norm) -> dsa_quant -> dsa_index_store;  dsa_quant (q);  cast (head weights)
 *   -> dsa_token_score (heads 4, window 0) -> dsa_token_select (top 2048, window 0)
 *   kv_store (bf16) | kv_store_fp8ds -> mqa_attn_sparse.
 * Both caches are paged at 16 with permuted page tables, so a slot is never its token. Returns the
 * attention output [Tq, 16, 256] in `res` (left empty when an op fails) and checks the indexer
 * against the golden where it has one. */
struct SdsaRun {
    std::vector<float> out;
    std::vector<std::vector<int64_t>> sel;   /* each row's selected tokens */
    std::vector<int64_t> len;
};

void sdsa_run(int64_t N, int64_t Tq, bool fp8, SdsaRun& res) {
    const int64_t H = 16, D = 256, IH = 4, ID = 128, QKV = H * D + 2 * D, bs = 16;
    const int64_t nb = (N + bs - 1) / bs, pages = nb + 2, r0 = N - Tq;
    T qkv(RAD_BF16, {N, QKV}), iq(RAD_BF16, {N, IH * ID}), kw(RAD_BF16, {N, ID + IH});
    T knw(RAD_F32, {ID}), knb(RAD_F32, {ID});
    for (int64_t i = 0; i < N * QKV; ++i)   /* the query 4x: a peaked softmax (the generator's) */
        qkv.set(i, round_dt(RAD_BF16, sdsa_val(1, (uint64_t)i, 1.5f)) * (i % QKV < H * D ? 4.0f : 1.0f));
    for (int64_t i = 0; i < N * IH * ID; ++i) {
        const int64_t t = i / (IH * ID), h = (i / ID) % IH;
        iq.set(i, round_dt(RAD_BF16, sdsa_val(2, (uint64_t)i, 2.0f)) *
                      std::ldexp(1.0f, (int)((t + h) % 5) - 2));
    }
    for (int64_t i = 0; i < N * (ID + IH); ++i) kw.set(i, sdsa_val(3, (uint64_t)i, 1.5f));
    for (int64_t i = 0; i < ID; ++i) {
        knw.set(i, round_dt(RAD_BF16, 1.0f + round_dt(RAD_BF16, sdsa_val(4, (uint64_t)i, 0.25f))));
        knb.set(i, round_dt(RAD_BF16, sdsa_val(5, (uint64_t)i, 0.1f)));
    }
    /* Page tables: the index cache's pages reversed, the core cache's rotated by 1. */
    T bt_i(RAD_I32, {1, nb}), bt_c(RAD_I32, {1, nb}), sm_i(RAD_I32, {N}), sm_c(RAD_I32, {N});
    for (int64_t b = 0; b < nb; ++b) {
        st_int(RAD_I32, bt_i.t.data, b, pages - 1 - b);
        st_int(RAD_I32, bt_c.t.data, b, (b + 1) % pages);
    }
    for (int64_t t = 0; t < N; ++t) {
        st_int(RAD_I32, sm_i.t.data, t, bt_i.iat(t / bs) * bs + t % bs);
        st_int(RAD_I32, sm_c.t.data, t, bt_c.iat(t / bs) * bs + t % bs);
    }

    /* Indexer keys for the whole request. */
    T ik(RAD_BF16, {N, ID}), ikq(RAD_F8E4M3, {N, ID}), iks(RAD_F32, {N, 1});
    T icache(RAD_U8, {pages, 1, bs, ID + 4});
    REQUIRE_EQ(run("layernorm", A().t(sub(kw, 0, N, 0, ID)).t(knw).t(knb).t(ik)
                                   .i("M", N).i("n", ID).d("eps", 1e-6).s("dtype", "bf16")),
               RAD_OK);
    REQUIRE_EQ(run("dsa_quant", A().t(ik).t(ikq).t(iks).i("M", N).i("n", ID).s("dtype", "bf16")),
               RAD_OK);
    if (N == kSdsaLongN) {
        int bad = 0;
        for (int64_t t = 0; t < N; ++t) bad += iks.at(t) != std::ldexp(1.0f, kSdsaKScaleLog2[t]);
        CHECK_EQ(bad, 0);
        int bad_codes = 0;
        for (int64_t i = 0; i < 2 * ID; ++i) bad_codes += ikq.mem[(size_t)i] != kSdsaKCodes2[i];
        CHECK_EQ(bad_codes, 0);
    }
    REQUIRE_EQ(run("dsa_index_store", A().t(ikq).t(iks).t(sm_i).t(icache)
                                         .i("M", N).i("n", ID).i("block_size", bs)),
               RAD_OK);

    /* The core cache, bf16 [K | V] (kv_store at one KV head) or the 528-byte FP8 row. */
    T kvc(fp8 ? RAD_U8 : RAD_BF16, {pages, 1, bs, fp8 ? 528 : 2 * D});
    const T kk = sub(qkv, 0, N, H * D, D), vv = sub(qkv, 0, N, H * D + D, D);
    if (fp8)
        REQUIRE_EQ(run("kv_store_fp8ds", A().t(kk).t(vv).t(sm_c).t(kvc)
                                            .i("M", N).i("head_dim", D).i("block_size", bs)),
                   RAD_OK);
    else
        REQUIRE_EQ(run("kv_store", A().t(kk).t(vv).t(sm_c).t(kvc).i("M", N).i("head_dim", D)
                                      .i("n_head_kv", 1).i("block_size", bs)
                                      .s("kv_dtype", "bf16")),
                   RAD_OK);

    /* The queried rows: indexer query and weights, score, select, attend. */
    T iqq(RAD_F8E4M3, {Tq * IH, ID}), iqs(RAD_F32, {Tq * IH, 1}), gate(RAD_F32, {Tq, IH});
    T pos(RAD_I32, {Tq}), cu(RAD_I32, {2}), scores(RAD_F32, {Tq, nb * bs});
    T slots(RAD_I32, {Tq, 2048}), len(RAD_I32, {Tq}), out(RAD_BF16, {Tq, H, D});
    for (int64_t r = 0; r < Tq; ++r) st_int(RAD_I32, pos.t.data, r, r0 + r);
    cu.n({ 0, Tq });
    REQUIRE_EQ(run("dsa_quant", A().t(sub(iq, r0, Tq, 0, IH * ID)).t(iqq).t(iqs)
                                   .i("M", Tq * IH).i("n", ID).s("dtype", "bf16")),
               RAD_OK);
    if (N == kSdsaLongN)
        for (int64_t i = 0; i < Tq * IH; ++i)
            CHECK_EQ(iqs.at(i), std::ldexp(1.0f, kSdsaLongQScaleLog2[i]));
    REQUIRE_EQ(run("cast", A().t(sub(kw, r0, Tq, ID, IH)).t(gate).i("M", Tq).i("n", IH)
                              .s("from", "bf16").s("to", "f32")),
               RAD_OK);
    REQUIRE_EQ(run("dsa_token_score", A().t(iqq).t(iqs).t(gate).t(icache).t(bt_i).t(pos).t(cu)
                                         .t(scores).i("M", Tq).i("n", ID).i("heads", IH)
                                         .i("window", 0).i("block_size", bs).i("seqs", 1)
                                         .s("dtype", "fp8_e4m3")),
               RAD_OK);
    if (N == kSdsaLongN)
        for (int64_t r = 0; r < Tq; ++r)
            for (int64_t t = 0; t < 8; ++t)
                CHECK_NEAR(scores.at(r * nb * bs + t), kSdsaLongScore8[r * 8 + t],
                           1e-5 + 1e-5 * std::fabs(kSdsaLongScore8[r * 8 + t]));
    REQUIRE_EQ(run("dsa_token_select", A().t(scores).t(bt_c).t(pos).t(cu).t(slots).t(len)
                                          .i("M", Tq).i("topk", 2048).i("window", 0)
                                          .i("block_size", bs).i("seqs", 1)),
               RAD_OK);
    REQUIRE_EQ(run("mqa_attn_sparse", A().t(sub(qkv, r0, Tq, 0, H * D)).t(kvc).t(slots).t(len)
                                         .t(out).i("M", Tq).i("heads", H).i("head_dim", D)
                                         .i("block_size", bs).d("scale", 0.0625)
                                         .s("dtype", "bf16").s("kv_dtype", fp8 ? "fp8_ds" : "bf16")),
               RAD_OK);

    std::vector<int64_t> tok_of_page((size_t)pages, -1);
    for (int64_t b = 0; b < nb; ++b) tok_of_page[(size_t)bt_c.iat(b)] = b;
    for (int64_t r = 0; r < Tq; ++r) {
        res.len.push_back(len.iat(r));
        std::vector<int64_t> s;
        for (int64_t k = 0; k < len.iat(r); ++k) {
            const int64_t sl = slots.iat(r * 2048 + k);
            s.push_back(sl < 0 ? -1 : tok_of_page[(size_t)(sl / bs)] * bs + sl % bs);
        }
        std::sort(s.begin(), s.end());
        res.sel.push_back(s);
    }
    for (int64_t i = 0; i < Tq * H * D; ++i) res.out.push_back(out.at(i));
}

/* The sampled output columns against the golden, to bf16 rounding of the result plus the bf16
 * rounding of p, which may fall on the other side of a tie when the f32 logits differ in order. */
int sdsa_compare(const std::vector<float>& out, const float* want, int64_t Tq) {
    const int64_t H = 16, D = 256, S = kSdsaSample;
    int bad = 0;
    float worst = 0.0f;
    for (int64_t r = 0; r < Tq; ++r)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t c = 0; c < D; c += S) {
                const float got = out[(size_t)((r * H + h) * D + c)];
                const float w = want[((r * H + h) * D + c) / S];
                worst = std::max(worst, std::fabs(got - w) / (1e-3f + std::fabs(w)));
                if (std::fabs(got - w) > 2e-3f + 8e-3f * std::fabs(w)) {
                    if (bad < 5)
                        fprintf(stderr, "    row %lld head %lld col %lld: %g, reference %g\n",
                                (long long)r, (long long)h, (long long)c, got, w);
                    ++bad;
                }
            }
    if (std::getenv("RAD_SDSA_VERBOSE")) fprintf(stderr, "    worst relative error %g\n", worst);
    return bad;
}

}  /* namespace */

/* Six tokens, every row a query: under 2048 keys the indexer selects every causal key, so the
 * layer is dense causal attention (§4.4 "Short sequences"). */
TEST(sdsa_layer_short_is_dense_causal_and_matches_torch) {
    for (bool fp8 : { false, true }) {
        SdsaRun r;
        sdsa_run(kSdsaShortN, kSdsaShortN, fp8, r);
        REQUIRE_EQ((int64_t)r.out.size(), kSdsaShortN * 16 * 256);
        for (int64_t t = 0; t < kSdsaShortN; ++t) {
            CHECK_EQ(r.len[(size_t)t], t + 1);
            for (int64_t k = 0; k <= t; ++k) CHECK_EQ(r.sel[(size_t)t][(size_t)k], k);
        }
        CHECK_EQ(sdsa_compare(r.out, fp8 ? kSdsaShortOut_fp8 : kSdsaShortOut_bf16, kSdsaShortN), 0);
    }
}

/* 2100 cached tokens, the last three queried: each row keeps the top 2048 of its pos + 1 causal
 * keys (§4.4), the same set the reference keeps, and attends them through either cache. */
TEST(sdsa_layer_long_selects_top_2048_and_matches_torch) {
    const int32_t* excluded[3] = { kSdsaLongExcluded0, kSdsaLongExcluded1, kSdsaLongExcluded2 };
    for (bool fp8 : { false, true }) {
        SdsaRun r;
        sdsa_run(kSdsaLongN, kSdsaLongT, fp8, r);
        REQUIRE_EQ((int64_t)r.out.size(), kSdsaLongT * 16 * 256);
        for (int64_t t = 0; t < kSdsaLongT; ++t) {
            const int64_t n = kSdsaLongN - kSdsaLongT + t + 1;
            CHECK_EQ(r.len[(size_t)t], 2048);
            /* The selected set is every causal key except the reference's excluded ones. */
            std::vector<int64_t> want;
            int64_t e = 0;
            for (int64_t k = 0; k < n; ++k) {
                if (e < n - 2048 && excluded[t][e] == k) { ++e; continue; }
                want.push_back(k);
            }
            CHECK_EQ((int64_t)want.size(), 2048);
            CHECK(r.sel[(size_t)t] == want);
        }
        CHECK_EQ(sdsa_compare(r.out, fp8 ? kSdsaLongOut_fp8 : kSdsaLongOut_bf16, kSdsaLongT), 0);
    }
}

TEST(dtype_bf16) {
    CHECK_EQ(bf16_to_f32(0x3f80), 1.0f);
    CHECK_EQ(bf16_to_f32(0xbf80), -1.0f);
    CHECK_EQ(bf16_to_f32(0x4000), 2.0f);
    CHECK_EQ((long long)f32_to_bf16(1.0f), 0x3f80LL);
    CHECK_EQ((long long)f32_to_bf16(-2.0f), 0xc000LL);

    /* Round to nearest, ties to even. 0x3f808000 is exactly halfway between bf16 0x3f80 (even)
     * and 0x3f81, so it rounds down; 0x3f818000 is halfway between 0x3f81 (odd) and 0x3f82, so it
     * rounds up. */
    float half_even, half_odd, above;
    uint32_t u;
    u = 0x3f808000u; std::memcpy(&half_even, &u, 4);
    u = 0x3f818000u; std::memcpy(&half_odd, &u, 4);
    u = 0x3f808001u; std::memcpy(&above, &u, 4);
    CHECK_EQ((long long)f32_to_bf16(half_even), 0x3f80LL);
    CHECK_EQ((long long)f32_to_bf16(half_odd),  0x3f82LL);
    CHECK_EQ((long long)f32_to_bf16(above),     0x3f81LL);

    CHECK_EQ((long long)f32_to_bf16(INFINITY), 0x7f80LL);
    CHECK((f32_to_bf16(std::nanf("")) & 0x7f80u) == 0x7f80u);
    CHECK((f32_to_bf16(std::nanf("")) & 0x007fu) != 0u);   /* still a NaN, not an infinity */
}

TEST(dtype_f16) {
    CHECK_EQ(f16_to_f32(0x3c00), 1.0f);
    CHECK_EQ(f16_to_f32(0xc000), -2.0f);
    CHECK_EQ(f16_to_f32(0x0400), std::ldexp(1.0f, -14));    /* smallest normal */
    CHECK_EQ(f16_to_f32(0x0001), std::ldexp(1.0f, -24));    /* smallest subnormal */
    CHECK_EQ((long long)f32_to_f16(1.0f), 0x3c00LL);
    CHECK_EQ((long long)f32_to_f16(std::ldexp(1.0f, -24)), 0x0001LL);
    CHECK_EQ((long long)f32_to_f16(70000.0f), 0x7c00LL);    /* overflow -> infinity */
    CHECK_EQ(f16_to_f32(f32_to_f16(0.5f)), 0.5f);
}

TEST(dtype_fp8) {
    CHECK_EQ(fp8e4m3_to_f32(0x38), 1.0f);                   /* e=7 m=0 */
    CHECK_EQ(fp8e4m3_to_f32(0xb8), -1.0f);
    CHECK_EQ(fp8e4m3_to_f32(0x7e), 448.0f);                 /* the largest finite */
    CHECK_EQ((long long)f32_to_fp8e4m3(1.0f), 0x38LL);
    CHECK_EQ((long long)f32_to_fp8e4m3(448.0f), 0x7eLL);
    CHECK_EQ((long long)f32_to_fp8e4m3(1e30f), 0x7eLL);     /* saturates, never NaN */
    CHECK_EQ(fp8e5m2_to_f32(0x3c), 1.0f);
    /* e5m2 rounds once, to nearest even, from f32. 1.125 is the tie between 0x3c (1.0) and 0x3d
     * (1.25) and goes to the even code; anything above it goes up. Rounding through f16 first
     * would land 1.125 + 2^-13 on the f16 tie and send it down. */
    CHECK_EQ((long long)f32_to_fp8e5m2(1.125f), 0x3cLL);
    CHECK_EQ((long long)f32_to_fp8e5m2(1.125f + std::ldexp(1.0f, -13)), 0x3dLL);

    /* The band under the smallest subnormal. 2^-9 is code 0x01 and 2^-10 is the tie between it
     * and zero: the tie goes to the even code, anything above goes up, and only what is below
     * flushes. */
    CHECK_EQ(fp8e4m3_to_f32(0x01), std::ldexp(1.0f, -9));
    CHECK_EQ((long long)f32_to_fp8e4m3(std::ldexp(1.0f, -10)), 0x00LL);
    CHECK_EQ((long long)f32_to_fp8e4m3(std::nextafter(std::ldexp(1.0f, -10), 1.0f)), 0x01LL);
    CHECK_EQ((long long)f32_to_fp8e4m3(std::ldexp(1.5f, -10)), 0x01LL);
    CHECK_EQ((long long)f32_to_fp8e4m3(-std::ldexp(1.5f, -10)), 0x81LL);
    CHECK_EQ((long long)f32_to_fp8e4m3(std::nextafter(std::ldexp(1.0f, -10), 0.0f)), 0x00LL);
    CHECK_EQ((long long)f32_to_fp8e4m3(std::ldexp(3.0f, -10)), 0x02LL);   /* tie 1|2 -> even */
}

/* The e4m3 encoder against an independent rounding written from the format's definition: the 127
 * non-negative finite codes decoded with ldexp, nearest in double, ties to the even code, at or
 * past 448 saturating. Every rounding boundary sits at or above f32 mantissa bit 12, so the sweep
 * covers every sign, exponent and top-eleven-mantissa value, and under them the low twelve bits
 * around zero and around the halfway point: every tie, one ulp either side, and every code. */
TEST(dtype_fp8_encode_rounds_to_nearest_even) {
    double tab[127];
    for (int c = 0; c < 127; ++c) {
        const int e = (c >> 3) & 15, m = c & 7;
        tab[c] = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
    }
    auto want = [&](float f) -> uint8_t {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        const uint8_t s = (uint8_t)((u >> 24) & 0x80u);
        if (std::isnan(f)) return (uint8_t)(s | 0x7fu);
        const double a = std::fabs((double)f);
        if (a >= 448.0) return (uint8_t)(s | 0x7eu);
        int lo = 0, hi = 126;
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (tab[mid] <= a) lo = mid; else hi = mid;
        }
        const double dl = a - tab[lo], dh = tab[hi] - a;
        const int c = dl < dh ? lo : dh < dl ? hi : ((lo & 1) ? hi : lo);
        return (uint8_t)(s | c);
    };
    static const uint32_t kLow[] = { 0x000u, 0x001u, 0x7ffu, 0x800u, 0x801u, 0xfffu };
    long long bad = 0, n = 0;
    uint32_t first = 0;
    for (uint32_t hi = 0; hi < (1u << 20); ++hi) {           /* sign, exponent, top 11 mantissa */
        for (uint32_t lo : kLow) {
            const uint32_t u = (hi << 12) | lo;
            float f;
            std::memcpy(&f, &u, 4);
            ++n;
            if (f32_to_fp8e4m3(f) != want(f) && bad++ == 0) first = u;
        }
    }
    if (bad) fprintf(stderr, "    first mismatch at f32 bits 0x%08x\n", first);
    CHECK_EQ(bad, 0LL);
    CHECK_EQ(n, 6LL << 20);
}

TEST(dtype_packed) {
    /* w4: element 2i in the low nibble, value = (n ^ 8) - 8, plain 4-bit two's complement: codes
     * 0..7 are 0..7 and codes 8..15 are -8..-1. */
    uint8_t b = 0x21;                     /* low 0x1 -> 1, high 0x2 -> 2 */
    CHECK_EQ(w4_code(&b, 0), 1.0f);
    CHECK_EQ(w4_code(&b, 1), 2.0f);
    uint8_t c = 0xf8;                     /* low 0x8 -> -8, high 0xf -> -1 */
    CHECK_EQ(w4_code(&c, 0), -8.0f);
    CHECK_EQ(w4_code(&c, 1), -1.0f);

    /* w2 is the same construction one radix down: 0->0, 1->1, 2->-2, 3->-1. */
    uint8_t d = 0xe4;                     /* 0b11_10_01_00, codes 0,1,2,3 from the low end */
    CHECK_EQ(w2_code(&d, 0), 0.0f);
    CHECK_EQ(w2_code(&d, 1), 1.0f);
    CHECK_EQ(w2_code(&d, 2), -2.0f);
    CHECK_EQ(w2_code(&d, 3), -1.0f);

    uint8_t m = 0xa2;                     /* low 0x2 = +1.0, high 0xa = -1.0 */
    CHECK_EQ(mxfp4_code(&m, 0), 1.0f);
    CHECK_EQ(mxfp4_code(&m, 1), -1.0f);
    CHECK_EQ(e8m0_to_f32(127), 1.0f);
    CHECK_EQ(e8m0_to_f32(128), 2.0f);
    CHECK_EQ(e8m0_to_f32(126), 0.5f);
}

/* ================================================================== elementwise and norms */
TEST(op_rmsnorm) {
    T x(RAD_F32, {1, 4}); x.f({1, 2, 3, 4});
    T w(RAD_F32, {4});    w.f({1, 1, 1, 1});
    T y(RAD_F32, {1, 4});
    A a; a.t(x).t(w).t(y).i("M", 1).i("n", 4).d("eps", 0).s("dtype", "f32");
    CHECK_OK(run("rmsnorm", a));
    /* rms = sqrt((1+4+9+16)/4) = sqrt(7.5) = 2.7386128 */
    const float s = 1.0f / 2.7386128f;
    CHECK_NEAR(y.at(0), 1 * s, 1e-6);
    CHECK_NEAR(y.at(3), 4 * s, 1e-6);

    /* wadd is GemmaRMSNorm's `1 +`: a zero-centred gain of 0 must behave as a gain of 1. */
    T w0(RAD_F32, {4}); w0.f({0, 0, 0, 0});
    T y2(RAD_F32, {1, 4});
    CHECK_OK(run("rmsnorm", A().t(x).t(w0).t(y2).i("M", 1).i("n", 4).d("eps", 0).s("dtype", "f32").d("wadd", 1)));
    CHECK_NEAR(y2.at(3), 4 * s, 1e-6);
}

/* The weightless rmsnorm: rmsnorm with no gain, so the row divides by its rms and stops. The
 * literals are op_rmsnorm's, since a plain norm is rmsnorm with gain one. */
TEST(op_rmsnorm_p) {
    T x(RAD_F32, {1, 4}); x.f({1, 2, 3, 4});
    T y(RAD_F32, {1, 4});
    A a; a.t(x).t(y).i("M", 1).i("n", 4).d("eps", 0).s("dtype", "f32");
    CHECK_OK(run("rmsnorm_p", a));
    /* rms = sqrt((1+4+9+16)/4) = sqrt(7.5) = 2.7386128 */
    const float s = 1.0f / 2.7386128f;
    CHECK_NEAR(y.at(0), 1 * s, 1e-6);
    CHECK_NEAR(y.at(3), 4 * s, 1e-6);

    /* A non-positive n is not a normalisation, so it is refused rather than answered. */
    A bb; bb.t(x).t(y).i("M", 1).i("n", 0).d("eps", 0).s("dtype", "f32");
    CHECK(run("rmsnorm_p", bb) != RAD_OK);
}

TEST(op_rmsnorm_add) {
    T x(RAD_F32, {1, 2});   x.f({1, 3});
    T res(RAD_F32, {1, 2}); res.f({1, 1});
    T w(RAD_F32, {2});      w.f({1, 1});
    T y(RAD_F32, {1, 2}), ro(RAD_F32, {1, 2});
    CHECK_OK(run("rmsnorm_add", A().t(x).t(res).t(w).t(y).t(ro).i("M", 1).i("n", 2).d("eps", 0).s("dtype", "f32")));
    /* residual_out = [2, 4]; rms = sqrt((4+16)/2) = sqrt(10) = 3.1622777 */
    CHECK_EQ(ro.at(0), 2.0f);
    CHECK_EQ(ro.at(1), 4.0f);
    CHECK_NEAR(y.at(0), 2.0f / 3.1622777f, 1e-6);
    CHECK_NEAR(y.at(1), 4.0f / 3.1622777f, 1e-6);
}

TEST(op_layernorm) {
    T x(RAD_F32, {1, 4}); x.f({1, 2, 3, 4});
    T w(RAD_F32, {4});    w.f({1, 1, 1, 1});
    T b(RAD_F32, {4});    b.f({0, 0, 0, 0});
    T y(RAD_F32, {1, 4});
    A a; a.t(x).t(w).t(b).t(y).i("M", 1).i("n", 4).d("eps", 0).s("dtype", "f32");
    CHECK_OK(run("layernorm", a));
    /* mean 2.5, biased var 1.25, sd 1.1180340 */
    CHECK_NEAR(y.at(0), -1.5f / 1.1180340f, 1e-6);
    CHECK_NEAR(y.at(3),  1.5f / 1.1180340f, 1e-6);

    /* The bias operand is optional; a null tensor is not an error. */
    T y2(RAD_F32, {1, 4});
    CHECK_OK(run("layernorm", A().t(x).t(w).tnull().t(y2).i("M", 1).i("n", 4).d("eps", 0).s("dtype", "f32")));
    CHECK_NEAR(y2.at(0), -1.5f / 1.1180340f, 1e-6);
}

TEST(op_add_mul) {
    T p(RAD_F32, {2, 2}); p.f({1, 2, 3, 4});
    T q(RAD_F32, {2, 2}); q.f({10, 20, 30, 40});
    T y(RAD_F32, {2, 2});
    CHECK_OK(run("add", A().t(p).t(q).t(y).i("M", 2).i("n", 2).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 11.0f);
    CHECK_EQ(y.at(3), 44.0f);

    CHECK_OK(run("mul", A().t(p).t(q).t(y).i("M", 2).i("n", 2).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 10.0f);
    CHECK_EQ(y.at(3), 160.0f);

    /* One row broadcasts along rows: the bias-add case and the only broadcast there is. */
    T bias(RAD_F32, {2}); bias.f({100, 200});
    CHECK_OK(run("add", A().t(p).t(bias).t(y).i("M", 2).i("n", 2).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 101.0f);
    CHECK_EQ(y.at(3), 204.0f);
}

/* HYV3's two already-rounded arms must be added in FP32, then narrowed once. BF16 add is
 * exactly that, without materialising three FP32 scratch planes. Exercise every BF16 bit pattern,
 * including subnormals, ties, signed zero and nonfinite values, against the former cast chain. */
TEST(bf16_add_matches_explicit_fp32_combine) {
    constexpr int64_t M = 32, N = 2048;
    T routed(RAD_BF16, {M, N}), shared(RAD_BF16, {M, N});
    T rf(RAD_F32, {M, N}), sf(RAD_F32, {M, N}), sum(RAD_F32, {M, N});
    T chain(RAD_BF16, {M, N}), folded(RAD_BF16, {M, N});
    for (uint32_t i = 0; i < M * N; ++i) {
        const uint16_t r = (uint16_t)i, s = (uint16_t)(i * 40503u + 73u);
        std::memcpy(routed.mem.data() + i * 2, &r, 2);
        std::memcpy(shared.mem.data() + i * 2, &s, 2);
    }
    A r; r.t(routed).t(rf).i("M", M).i("n", N).s("from", "bf16").s("to", "f32");
    A s; s.t(shared).t(sf).i("M", M).i("n", N).s("from", "bf16").s("to", "f32");
    A a; a.t(rf).t(sf).t(sum).i("M", M).i("n", N).s("dtype", "f32");
    A c; c.t(sum).t(chain).i("M", M).i("n", N).s("from", "f32").s("to", "bf16");
    A f; f.t(routed).t(shared).t(folded).i("M", M).i("n", N).s("dtype", "bf16");
    CHECK_OK(run("cast", r)); CHECK_OK(run("cast", s));
    CHECK_OK(run("add", a)); CHECK_OK(run("cast", c)); CHECK_OK(run("add", f));
    CHECK_EQ(std::memcmp(chain.mem.data(), folded.mem.data(), M * N * 2), 0);
}

TEST(w4a16_bf16_activation_matches_the_former_explicit_f16_cast) {
    constexpr int64_t M = 1, N = 16, K = 128;
    T bf16(RAD_BF16, {M, K}), f16(RAD_F16, {M, K});
    T codes(RAD_U4, {N, K}), scales(RAD_F16, {N, 1}), zeros(RAD_U8, {N, 1});
    T out_bf16(RAD_BF16, {M, N}), out_f16(RAD_BF16, {M, N});
    const float edge = std::ldexp(1.0f + 1.0f / 128.0f, -20);
    const uint16_t b = f32_to_bf16(edge);
    const uint16_t f = f32_to_f16(bf16_to_f32(b));
    for (int64_t k = 0; k < K; ++k) {
        std::memcpy((uint8_t*)bf16.t.data + k * 2, &b, 2);
        std::memcpy((uint8_t*)f16.t.data + k * 2, &f, 2);
    }
    std::fill(codes.mem.begin(), codes.mem.end(), 0x11); // every u4 code is one
    scales.f(std::vector<float>((size_t)N, 1.0f));
    zeros.n(std::vector<int64_t>((size_t)N, 0));

    RadEncoding enc = rad_enc_affine(RAD_U4, RAD_F16, 1, K);
    rad_enc_add_plane(&enc, "zero", RAD_U8, 1, K);
    const int selected[] = { 1, 2 };
    RadTensor planes[] = { scales.t, zeros.t };
    RadLayout layout{};
    REQUIRE_EQ(rad_planes_layout(&enc, selected, planes, 2, &layout), RAD_OK);
    std::vector<uint8_t> joined((size_t)layout.bytes);
    REQUIRE_EQ(rad_planes_relayout(&enc, selected, planes, 2, joined.data(), layout.bytes), RAD_OK);
    RadTensor scale_zero{};
    scale_zero.data = joined.data(); scale_zero.dtype = layout.dtype; scale_zero.rank = 1;
    scale_zero.shape[0] = layout.bytes; scale_zero.stride[0] = 1;

    const RadKernelInfo* gemm = kern("gemm_nt_q");
    REQUIRE(gemm && gemm->launch);
    RadParam params[] = { { "M", RAD_P_INT, M }, { "N", RAD_P_INT, N },
                          { "K", RAD_P_INT, K }, { "group", RAD_P_INT, K },
                          { "dtype", RAD_P_STR, 0, 0, "w4a16_asym" } };
    auto launch = [&](T& activation, T& output) {
        RadTensor ts[7]{};
        ts[0] = activation.t; ts[2] = codes.t; ts[3] = scale_zero; ts[4] = output.t;
        RadArgs args{}; args.t = ts; args.n_t = 7; args.p = params; args.n_p = 5;
        args.world_size = 1;
        return gemm->launch(&args, nullptr);
    };
    REQUIRE_EQ(launch(f16, out_f16), RAD_OK);
    REQUIRE_EQ(launch(bf16, out_bf16), RAD_OK);
    CHECK_EQ(std::memcmp(out_f16.t.data, out_bf16.t.data, (size_t)M * N * 2), 0);
    CHECK_EQ(*(const uint16_t*)out_bf16.t.data, (uint16_t)0x3900);
}

/* add's `div` divides the sum after its rounding to y's dtype: 1 + 0.01953125 rounds to bf16
 * 1.015625 (a tie, to even), and 1.015625 / 3 to 0.337890625; the unrounded sum's third would be
 * 0.33984375. In f32 the quotient is f32(4 / 3). */
TEST(add_div_divides_the_rounded_sum) {
    T a1(RAD_BF16, {1, 1}); a1.f({1});
    T b1(RAD_BF16, {1, 1}); b1.f({0.01953125f});
    T y1(RAD_BF16, {1, 1});
    CHECK_OK(run("add", A().t(a1).t(b1).t(y1).i("M", 1).i("n", 1).s("dtype", "bf16").d("div", 3.0)));
    CHECK_EQ(y1.at(0), 0.337890625f);

    T a2(RAD_F32, {1, 3}); a2.f({1, 2, 4});
    T b2(RAD_F32, {1, 3}); b2.f({2, 2, 2});
    T y2(RAD_F32, {1, 3});
    CHECK_OK(run("add", A().t(a2).t(b2).t(y2).i("M", 1).i("n", 3).s("dtype", "f32").d("div", 3.0)));
    CHECK_EQ(y2.at(0), 1.0f); CHECK_EQ(y2.at(1), 4.0f / 3.0f); CHECK_EQ(y2.at(2), 2.0f);

    CHECK_EQ(run("add", A().t(a2).t(b2).t(y2).i("M", 1).i("n", 3).s("dtype", "f32").d("div", 0.0)), RAD_E_INVAL);
}

TEST(op_silu_mul_and_unary) {
    T gu(RAD_F32, {1, 4}); gu.f({1, 2, 3, 4});      /* gate [1,2], up [3,4] */
    T y(RAD_F32, {1, 2});
    A a; a.t(gu).t(y).i("M", 1).i("n", 2).s("dtype", "f32");
    CHECK_OK(run("silu_mul", a));
    CHECK_NEAR(y.at(0), 0.73105858f * 3.0f, 1e-6);
    CHECK_NEAR(y.at(1), 1.76159416f * 4.0f, 1e-6);

    T x(RAD_F32, {2}); x.f({0, 1});
    T g(RAD_F32, {2}), s(RAD_F32, {2});
    CHECK_OK(run("gelu", A().t(x).t(g).i("M", 1).i("n", 2).s("dtype", "f32")));
    CHECK_EQ(g.at(0), 0.0f);
    CHECK_NEAR(g.at(1), 0.84134475f, 1e-6);          /* the exact erf gelu, not tanh */
    A c; c.t(x).t(s).i("M", 1).i("n", 2).s("dtype", "f32");
    CHECK_OK(run("silu", c));
    CHECK_NEAR(s.at(1), 0.73105858f, 1e-6);
}

/* Block attention residuals against a double-precision reference of the same contract (OPS.md),
 * over state planes pitched in a [max_blocks, max_tok, n] buffer: only the first n_state planes
 * and the first M rows of each are read. */
static std::vector<double> attn_res_expect(const std::vector<float>& st, int64_t MT, int64_t nS,
                                           const std::vector<float>& cur,
                                           const std::vector<float>* add,
                                           const std::vector<float>& q,
                                           const std::vector<float>* w, int64_t M, int64_t n,
                                           int64_t nQ, double eps) {
    std::vector<double> y((size_t)(nQ * M * n));
    for (int64_t t = 0; t < M; ++t) {
        std::vector<std::vector<double>> v;
        for (int64_t i = 0; i <= nS; ++i) {
            std::vector<double> x((size_t)n);
            for (int64_t c = 0; c < n; ++c) {
                if (i < nS) x[(size_t)c] = st[(size_t)(i * MT * n + t * n + c)];
                else x[(size_t)c] = (double)cur[(size_t)(t * n + c)] +
                                    (add ? (double)(*add)[(size_t)(t * n + c)] : 0.0);
            }
            double ms = 0;
            for (double e : x) ms += e * e;
            const double r = 1.0 / std::sqrt(ms / n + eps);
            for (double& e : x) e *= r;
            v.push_back(x);
        }
        for (int64_t qq = 0; qq < nQ; ++qq) {
            std::vector<double> sc;
            double mx = -1e300;
            for (auto& x : v) {
                double d = 0;
                for (int64_t c = 0; c < n; ++c) d += x[(size_t)c] * q[(size_t)(qq * n + c)];
                sc.push_back(d / std::sqrt((double)n));
                mx = std::max(mx, sc.back());
            }
            double den = 0;
            for (double& s : sc) { s = std::exp(s - mx); den += s; }
            std::vector<double> m((size_t)n, 0.0);
            for (size_t i = 0; i < v.size(); ++i)
                for (int64_t c = 0; c < n; ++c) m[(size_t)c] += sc[i] / den * v[i][(size_t)c];
            if (w) {
                double ms = 0;
                for (double e : m) ms += e * e;
                const double r = 1.0 / std::sqrt(ms / n + eps);
                for (int64_t c = 0; c < n; ++c)
                    m[(size_t)c] = m[(size_t)c] * r * (*w)[(size_t)(qq * n + c)];
            }
            for (int64_t c = 0; c < n; ++c) y[(size_t)((qq * M + t) * n + c)] = m[(size_t)c];
        }
    }
    return y;
}

TEST(op_attn_res_mix) {
    const int64_t M = 3, n = 6, nS = 2, nQ = 3, MB = 4, MT = 5;
    const double eps = 1e-6;
    std::vector<float> st((size_t)(MB * MT * n)), cur((size_t)(M * n)), add((size_t)(M * n));
    std::vector<float> q((size_t)(nQ * n)), w((size_t)(nQ * n));
    for (size_t i = 0; i < st.size(); ++i) st[i] = std::sin(0.37f * (float)i) * (1.0f + (float)(i % 4));
    for (size_t i = 0; i < cur.size(); ++i) { cur[i] = std::cos(0.91f * (float)i); add[i] = 0.1f * (float)i - 0.4f; }
    for (size_t i = 0; i < q.size(); ++i) { q[i] = std::sin(1.3f * (float)i + 0.2f); w[i] = 1.0f + 0.05f * (float)i; }

    T S(RAD_F32, { MB, MT, n }); S.f(st);
    T C(RAD_F32, { M, n }); C.f(cur);
    T AD(RAD_F32, { M, n }); AD.f(add);
    T Q(RAD_F32, { nQ, n }); Q.f(q);
    T W(RAD_F32, { nQ, n }); W.f(w);
    T Y(RAD_F32, { nQ, M, n });

    A a; a.t(S).t(C).t(AD).t(Q).t(W).t(Y).i("M", M).i("n", n).i("n_state", nS).i("n_query", nQ)
          .s("dtype", "f32").d("eps", eps);
    CHECK_OK(run("attn_res_mix", a));
    auto want = attn_res_expect(st, MT, nS, cur, &add, q, &w, M, n, nQ, eps);
    for (size_t i = 0; i < want.size(); ++i) CHECK_NEAR(Y.at((int64_t)i), want[i], 2e-5);

    /* Without addend or w, and with no state planes: the depth is cur alone, so the mix is the
     * rms-normed cur. */
    T Y2(RAD_F32, { nQ, M, n }), Y0(RAD_F32, { nQ, M, n });
    CHECK_OK(run("attn_res_mix", A().t(S).t(C).tnull().t(Q).tnull().t(Y2).i("M", M).i("n", n).i("n_state", nS)
          .i("n_query", nQ).s("dtype", "f32").d("eps", eps)));
    auto want2 = attn_res_expect(st, MT, nS, cur, nullptr, q, nullptr, M, n, nQ, eps);
    for (size_t i = 0; i < want2.size(); ++i) CHECK_NEAR(Y2.at((int64_t)i), want2[i], 2e-5);
    CHECK_OK(run("attn_res_mix", A().tnull().t(C).tnull().t(Q).tnull().t(Y0).i("M", M).i("n", n).i("n_state", 0)
          .i("n_query", nQ).s("dtype", "f32").d("eps", eps)));
    for (int64_t t = 0; t < M; ++t) {
        double ms = 0;
        for (int64_t k = 0; k < n; ++k) ms += (double)cur[(size_t)(t * n + k)] * cur[(size_t)(t * n + k)];
        const double r = 1.0 / std::sqrt(ms / n + eps);
        for (int64_t k = 0; k < n; ++k)
            CHECK_NEAR(Y0.at((int64_t)(t * n + k)), cur[(size_t)(t * n + k)] * r, 2e-5);
    }
    /* A query row count of 0 and a state count beyond the buffer are refused. */
    CHECK_EQ(run("attn_res_mix", A().t(S).t(C).tnull().t(Q).tnull().t(Y).i("M", M).i("n", n).i("n_state", nS).i("n_query", 0)
          .s("dtype", "f32").d("eps", eps)), RAD_E_SHAPE);
    CHECK_EQ(run("attn_res_mix", A().t(S).t(C).tnull().t(Q).tnull().t(Y).i("M", M).i("n", n).i("n_state", MB + 1)
           .i("n_query", nQ).s("dtype", "f32").d("eps", eps)), RAD_E_SHAPE);
}

TEST(op_raon_mhc) {
    const int64_t M = 2, n = 5, s = 4, hn = s * n, nm = s - 1, m = nm * nm, sel = 2 * s + m;
    const double eps = 1e-5, pf = 2.0;
    std::vector<float> st((size_t)(M * hn)), wsel((size_t)(sel * hn));
    std::vector<float> b_pre((size_t)s), b_post((size_t)s), b_z((size_t)m);
    auto frand = [&]() { return std::sin(0.41f * (float)(rand() % 97)) * 0.5f; };
    for (auto& v : st) v = frand();
    for (auto& v : wsel) v = 0.05f * frand();
    for (int64_t i = 0; i < s; ++i) { b_pre[i] = 0.1f * (float)i - 0.15f; b_post[i] = 0.2f - 0.05f * (float)i; }
    for (int64_t i = 0; i < m; ++i) b_z[i] = 0.07f * (float)i - 0.1f;

    T S(RAD_F32, { M, hn }); S.f(st);
    T FN(RAD_F32, { sel, hn }); FN.f(wsel);
    std::vector<float> sc = { 1.3f, -0.7f, 0.9f, -0.6f };
    std::vector<float> bs((size_t)sel);
    for (int64_t i = 0; i < s; ++i) { bs[i] = b_pre[i]; bs[s + i] = b_post[i]; }
    for (int64_t i = 0; i < m; ++i) bs[2 * s + i] = b_z[i];
    T SC(RAD_F32, { 4 }); SC.f(sc);
    T BS(RAD_F32, { sel }); BS.f(bs);
    T HP(RAD_F32, { M, s }), HO(RAD_F32, { M, s }), HR(RAD_F32, { M, s, s });
    A a; a.t(S).t(FN).t(SC).t(BS).t(HP).t(HO).t(HR)
         .i("M", M).i("n", n).i("streams", s).s("dtype", "f32").d("eps", eps).d("post_factor", pf);
    CHECK_OK(run("raon_mhc_route", a));

    const double q[4][3] = { { 0.70710678118654752, 0.40824829046386302, 0.28867513459481288 },
                             { -0.70710678118654752, 0.40824829046386302, 0.28867513459481288 },
                             { 0.0, -0.81649658092772603, 0.28867513459481288 },
                             { 0.0, 0.0, -0.86602540378443871 } };
    const double gam = 1.0 / (1.0 + std::exp(0.6));
    for (int64_t r = 0; r < M; ++r) {
        double msq = 0, z[17];
        for (int64_t i = 0; i < hn; ++i) msq += (double)st[r * hn + i] * st[r * hn + i];
        const double inv = 1.0 / std::sqrt(msq / hn + eps);
        for (int64_t k = 0; k < sel; ++k) {
            double acc = 0;
            for (int64_t i = 0; i < hn; ++i) acc += (double)st[r * hn + i] * wsel[k * hn + i];
            z[k] = acc * inv;
        }
        for (int64_t c = 0; c < s; ++c) {
            const double tp = 1.3 * z[c] + b_pre[c], to = -0.7 * z[s + c] + b_post[c];
            CHECK_NEAR(HP.at(r * s + c), 1.0 / (1.0 + std::exp(-tp)), 1e-6);
            CHECK_NEAR(HO.at(r * s + c), pf / (1.0 + std::exp(-to)), 1e-6);
        }
        double tz[3][3], e[4][4];
        for (int64_t p = 0; p < 3; ++p)
            for (int64_t qq = 0; qq < 3; ++qq)
                tz[p][qq] = 0.9 * z[2 * s + p * 3 + qq] + b_z[p * 3 + qq];
        double rho = 0.0;
        for (int64_t i = 0; i < 4; ++i)
            for (int64_t j = 0; j < 4; ++j) {
                double acc = 0;
                for (int64_t p = 0; p < 3; ++p)
                    for (int64_t t2 = 0; t2 < 3; ++t2) acc += q[i][p] * tz[p][t2] * q[j][t2];
                e[i][j] = acc;
            }
        for (int64_t i = 0; i < 4; ++i)
            for (int64_t j = 0; j < 4; ++j) {
                const double B = 0.5 * ((i == j) ? 1.25 : 0.25), v = -e[i][j] / B;
                if (v > rho) rho = v;
            }
        for (int64_t i = 0; i < 4; ++i)
            for (int64_t j = 0; j < 4; ++j) {
                const double B = 0.5 * ((i == j) ? 1.25 : 0.25);
                const double phi = B + e[i][j] / (1.0 + rho);
                CHECK_NEAR(HR.at(r * 16 + i * 4 + j),
                           (1.0 - gam) * (i == j ? 1.0 : 0.0) + gam * phi, 1e-5);
            }
    }

    T Y(RAD_F32, { M, n });
    A g; g.t(S).t(HP).t(Y).i("M", M).i("n", n).i("streams", s).s("dtype", "f32");
    CHECK_OK(run("raon_mhc_agg", g));
    for (int64_t r = 0; r < M; ++r)
        for (int64_t k = 0; k < n; ++k) {
            double acc = 0;
            for (int64_t c = 0; c < s; ++c) acc += (double)HP.at(r * s + c) * st[r * hn + c * n + k];
            CHECK_NEAR(Y.at(r * n + k), acc, 1e-6);
        }

    std::vector<float> br((size_t)(M * n));
    for (auto& v : br) v = 0.3f * frand();
    T BR(RAD_F32, { M, n }); BR.f(br);
    T OUT(RAD_F32, { M, hn });
    A x; x.t(S).t(BR).t(HO).t(HR).t(OUT).i("M", M).i("n", n).i("streams", s).s("dtype", "f32");
    CHECK_OK(run("raon_mhc_mix", x));
    for (int64_t r = 0; r < M; ++r)
        for (int64_t i = 0; i < s; ++i)
            for (int64_t k = 0; k < n; ++k) {
                double acc = 0;
                for (int64_t j = 0; j < s; ++j)
                    acc += (double)HR.at(r * 16 + i * 4 + j) * st[r * hn + j * n + k];
                acc += (double)HO.at(r * s + i) * br[r * n + k];
                CHECK_NEAR(OUT.at(r * hn + i * n + k), acc, 1e-5);
            }

    A bad; bad.t(S).t(FN).t(SC).t(BS).t(HP).t(HO).t(HR)
             .i("M", M).i("n", n).i("streams", 1).s("dtype", "f32").d("eps", eps).d("post_factor", pf);
    CHECK_EQ(run("raon_mhc_route", bad), RAD_E_SHAPE);
}

/* NemoChonk's wide residual (ref_wres.cpp, spec skeleton.md §3). In f32 the rounding points are
 * identities, so the ports must equal the formulas computed in double: the read an unnormalised
 * sigmoid-weighted sum, the write gamma * s + beta * U into every stream, U = u + u2 when the
 * shortcut MoE's second branch is present. In bf16 the write rounds s * gamma before the add, which
 * a gamma of exactly one (a retention logit of +inf would be needed; 30 is as good) leaves alone.
 * max_forget outside [0, 1] is refused. */
TEST(op_wres) {
    const int64_t M = 3, n = 7, s = 3, hn = s * n;
    std::vector<float> st((size_t)(M * hn)), uv((size_t)(M * n)), u2v((size_t)(M * n));
    auto frand = [&]() { return std::sin(0.37f * (float)(rand() % 101)) * 0.8f; };
    for (auto& v : st) v = frand();
    for (auto& v : uv) v = frand();
    for (auto& v : u2v) v = frand();
    const std::vector<float> rl = { 0.4f, -1.1f, 2.3f }, wl = { -0.2f, 0.9f, -3.0f },
                             ql = { 4.0f, -0.5f, 1.5f };
    const double mf = 0.1;
    auto sig = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };

    T S(RAD_F32, { M, hn }); S.f(st);
    T R(RAD_F32, { s }); R.f(rl);
    T Y(RAD_F32, { M, n });
    CHECK_OK(run("wres_read", A().t(S).t(R).t(Y).i("M", M).i("n", n).i("streams", s)
                                  .s("dtype", "f32")));
    for (int64_t r = 0; r < M; ++r)
        for (int64_t i = 0; i < n; ++i) {
            double acc = 0;
            for (int64_t k = 0; k < s; ++k) acc += sig(rl[k]) * st[r * hn + k * n + i];
            CHECK_NEAR(Y.at(r * n + i), acc, 1e-6);
        }

    for (int with2 = 0; with2 < 2; ++with2) {
        T S2(RAD_F32, { M, hn }); S2.f(st);
        T U(RAD_F32, { M, n }); U.f(uv);
        T U2(RAD_F32, { M, n }); U2.f(u2v);
        T W(RAD_F32, { s }); W.f(wl);
        T Q(RAD_F32, { s }); Q.f(ql);
        A a; a.t(U);
        if (with2) a.t(U2); else a.tnull();
        a.t(W).t(Q).t(S2).i("M", M).i("n", n).i("streams", s).d("max_forget", mf)
         .s("dtype", "f32");
        CHECK_OK(run("wres_write", a));
        for (int64_t r = 0; r < M; ++r)
            for (int64_t k = 0; k < s; ++k)
                for (int64_t i = 0; i < n; ++i) {
                    const double U0 = uv[r * n + i] + (with2 ? u2v[r * n + i] : 0.0);
                    const double g = 1.0 - mf * sig(-ql[k]), b = 2.0 * sig(wl[k]);
                    CHECK_NEAR(S2.at(r * hn + k * n + i), g * st[r * hn + k * n + i] + b * U0, 1e-6);
                }
    }

    /* bf16: gamma rounds to exactly 1, so the kept stream is unrounded and the result is
     * bf16(s + bf16(beta) * U). */
    {
        T S3(RAD_BF16, { 1, hn }), U(RAD_BF16, { 1, n });
        std::vector<float> s3(st.begin(), st.begin() + hn), u3(uv.begin(), uv.begin() + n);
        S3.f(s3); U.f(u3);
        T W(RAD_F32, { s }); W.f(wl);
        T Q(RAD_F32, { s }); Q.f({ 30.0f, 30.0f, 30.0f });
        CHECK_OK(run("wres_write", A().t(U).tnull().t(W).t(Q).t(S3).i("M", 1).i("n", n)
                                        .i("streams", s).d("max_forget", mf).s("dtype", "bf16")));
        for (int64_t k = 0; k < s; ++k)
            for (int64_t i = 0; i < n; ++i) {
                const float sk = bf16_to_f32(f32_to_bf16(s3[k * n + i]));
                const float ui = bf16_to_f32(f32_to_bf16(u3[i]));
                const float b = bf16_to_f32(f32_to_bf16((float)(2.0 * sig(wl[k]))));
                CHECK_EQ(S3.at(k * n + i), bf16_to_f32(f32_to_bf16(sk + ui * b)));
            }
    }
    T S4(RAD_F32, { M, hn }); S4.f(st);
    T U(RAD_F32, { M, n }); U.f(uv);
    T W(RAD_F32, { s }); W.f(wl);
    CHECK_EQ(run("wres_write", A().t(U).tnull().t(W).t(W).t(S4).i("M", M).i("n", n)
                                   .i("streams", s).d("max_forget", 1.5).s("dtype", "f32")),
             RAD_E_INVAL);
}

/* Gemma's gated FFN, on paper: silu_mul's fused layout (gate the first half, up the second) but the
 * gate runs the tanh GELU, not silu. gelu_tanh matches the gemm_nt_bias tanh epilogue and differs
 * from the unary `gelu` (exact erf); the check at 1.0 pins that difference: erf gelu(1) is
 * 0.84134..., the tanh form 0.84119.... */
TEST(op_gelu_mul) {
    T gu(RAD_F32, {1, 4}); gu.f({1, 2, 3, 4});      /* gate [1,2], up [3,4] */
    T y(RAD_F32, {1, 2});
    A a; a.t(gu).t(y).i("M", 1).i("n", 2).s("dtype", "f32");
    CHECK_OK(run("gelu_mul", a));
    CHECK_NEAR(y.at(0), 0.84119199f * 3.0f, 1e-6);   /* gelu_tanh(1) * up */
    CHECK_NEAR(y.at(1), 1.95459769f * 4.0f, 1e-6);   /* gelu_tanh(2) * up */
    /* The negative side, where tanh gelu and erf gelu drift furthest. */
    T gx(RAD_F32, {1, 4}); gx.f({-2, -1, 3, 4});     /* gate [-2,-1], up [3,4] */
    T gy(RAD_F32, {1, 2});
    CHECK_OK(run("gelu_mul", A().t(gx).t(gy).i("M", 1).i("n", 2).s("dtype", "f32")));
    CHECK_NEAR(gy.at(0), -0.04540231f * 3.0f, 1e-6); /* gelu_tanh(-2) * up */
    CHECK_NEAR(gy.at(1), -0.15880801f * 4.0f, 1e-6); /* gelu_tanh(-1) * up */
}

/* The final-logit softcap, on paper. `cap` at 30 (Gemma's value), and inputs reduced to the five
 * ratios the formula can take: 0, cap/2, both signs of cap, and 2 cap. Every ratio is exact in
 * f32, so the literals are tanh of a small integer, and the check is the f32 rounding of the
 * product only. */
TEST(op_logit_softcap) {
    T x(RAD_F32, {5}); x.f({ 0.0f, 15.0f, 30.0f, -30.0f, 60.0f });
    T y(RAD_F32, {5});
    A a; a.t(x).t(y).i("M", 1).i("n", 5).d("cap", 30.0).s("dtype", "f32");
    CHECK_OK(run("logit_softcap", a));
    CHECK_EQ(y.at(0), 0.0f);
    CHECK_NEAR(y.at(1), 30.0f * 0.4621171573f, 1e-5);   /* tanh(1/2) */
    CHECK_NEAR(y.at(2), 30.0f * 0.7615941560f, 1e-5);   /* tanh(1)   */
    CHECK_NEAR(y.at(3), -30.0f * 0.7615941560f, 1e-5);  /* tanh(-1)  */
    CHECK_NEAR(y.at(4), 30.0f * 0.9640275801f, 1e-5);   /* tanh(2)   */

    /* A non-positive cap is a division by zero in every lane, so it is refused, not answered. */
    T y2(RAD_F32, {5});
    A b; b.t(x).t(y2).i("M", 1).i("n", 5).d("cap", 0.0).s("dtype", "f32");
    CHECK(run("logit_softcap", b) != RAD_OK);
}

/* The per-tensor scalar scale. `s` is a [1] weight broadcast over every element, so the answer is
 * a literal times the literal. A scalar with no element is a shape error, not a broadcast of zero
 * (a zero would be a plausible number). */
TEST(op_scale) {
    T x(RAD_F32, {5}); x.f({ 0.0f, 2.0f, 4.0f, -6.0f, 8.0f });
    T s(RAD_F32, {1}); s.f({ 3.0f });
    T y(RAD_F32, {5});
    A a; a.t(x).t(s).t(y).i("M", 1).i("n", 5).s("dtype", "f32");
    CHECK_OK(run("scale", a));
    CHECK_EQ(y.at(0), 0.0f);
    CHECK_EQ(y.at(1), 6.0f);
    CHECK_EQ(y.at(2), 12.0f);
    CHECK_EQ(y.at(3), -18.0f);
    CHECK_EQ(y.at(4), 24.0f);

    /* A scalar with no element is a shape error, not a broadcast of zero. */
    T s0(RAD_F32, {0});
    T y2(RAD_F32, {5});
    A b; b.t(x).t(s0).t(y2).i("M", 1).i("n", 5).s("dtype", "f32");
    CHECK(run("scale", b) != RAD_OK);
}

/* The sharded draft head's merge at R = 1, three rows of four pairs, one rule each. Row 0 ties on
 * 2.0 between ids 9 and 3 (lower id wins, whatever the slot) beside a pad carrying the largest
 * value (a pad is a negative id and is dropped); row 1 is all pads (-1 and -inf); row 2 is all
 * negative (the largest still wins). `idx` is written at a pitch of two and the gaps are left
 * alone. */
TEST(op_pair_argmax) {
    struct P { int32_t id; float v; };
    const P rows[3][4] = {
        { { 5, 1.0f }, { 9, 2.0f }, { 3, 2.0f }, { -1, 7.0f } },
        { { -1, 9.0f }, { -1, 9.0f }, { -1, 9.0f }, { -1, 9.0f } },
        { { 7, -3.0f }, { 2, -4.0f }, { 11, -1.0f }, { 4, -1.5f } },
    };
    T pairs(RAD_F32, {3, 4, 2});
    float* pf = (float*)pairs.t.data;
    for (int m = 0; m < 3; ++m)
        for (int j = 0; j < 4; ++j) {
            std::memcpy(&pf[(m * 4 + j) * 2], &rows[m][j].id, 4);
            pf[(m * 4 + j) * 2 + 1] = rows[m][j].v;
        }
    T idx(RAD_I32, {3, 2}); idx.n({ 100, 100, 100, 100, 100, 100 });
    idx.t.shape[1] = 1;                     /* [3, 1] at a row pitch of 2 */
    T val(RAD_F32, {3});
    CHECK_OK(run("pair_argmax", A().t(pairs).t(idx).t(val).i("M", 3).i("n", 4).s("dtype", "f32")));
    CHECK_EQ(idx.iat(0), 3);   CHECK_EQ(val.at(0), 2.0f);
    CHECK_EQ(idx.iat(2), -1);  CHECK(std::isinf(val.at(1)) && val.at(1) < 0);
    CHECK_EQ(idx.iat(4), 11);  CHECK_EQ(val.at(2), -1.0f);
    CHECK_EQ(idx.iat(1), 100); CHECK_EQ(idx.iat(3), 100);

    /* `val` is optional, and the ids do not depend on it. */
    T idx2(RAD_I32, {3});
    CHECK_OK(run("pair_argmax", A().t(pairs).t(idx2).tnull().i("M", 3).i("n", 4).s("dtype", "f32")));
    CHECK_EQ(idx2.iat(0), 3); CHECK_EQ(idx2.iat(1), -1); CHECK_EQ(idx2.iat(2), 11);
}

/* The quantised gather. The E4M3 codes are chosen so their values are exact literals: 0x38 is 1.0,
 * 0x40 is 2.0, 0x3c is 1.5, 0xb8 is -1.0 (see abi/rad_plugin.h's decoder). */
TEST(op_embed_lookup_q) {
    T wte(RAD_F8E4M3, {4, 2});
    wte.raw({ 0x38, 0x40,      /* row 0:  1.0,  2.0 */
              0x3c, 0xb8,      /* row 1:  1.5, -1.0 */
              0x00, 0x38,      /* row 2:  0.0,  1.0 */
              0x40, 0x40 });   /* row 3:  2.0,  2.0 */
    T sc(RAD_BF16, {1}); sc.f({ 0.25f });
    T tok(RAD_I32, {3}); tok.n({ 1, 3, -1 });
    T x(RAD_BF16, {3, 2});

    A a; a.t(tok).t(wte).t(sc).t(x)
         .i("M", 3).i("n_embd", 2).i("n_vocab", 4).s("dtype", "bf16");
    CHECK_OK(run("embed_lookup_q", a));

    CHECK_EQ(x.at(0), 0.375f);      /*  1.5 * 0.25 */
    CHECK_EQ(x.at(1), -0.25f);      /* -1.0 * 0.25 */
    CHECK_EQ(x.at(2), 0.5f);        /*  2.0 * 0.25 */
    CHECK_EQ(x.at(3), 0.5f);
    /* A negative id is padding and writes a zero row, as in embed_lookup; a vocab-sharded table
     * depends on it: every rank writes zeros for ids outside its slice and the following
     * all_reduce sums to the right row. */
    CHECK_EQ(x.at(4), 0.0f);
    CHECK_EQ(x.at(5), 0.0f);

    /* An id at the table's row count is refused rather than read, since it would read whatever
     * the container put after the table. */
    T bad(RAD_I32, {1}); bad.n({ 4 });
    T y(RAD_BF16, {1, 2});
    A b; b.t(bad).t(wte).t(sc).t(y)
         .i("M", 1).i("n_embd", 2).i("n_vocab", 4).s("dtype", "bf16");
    CHECK(run("embed_lookup_q", b) != RAD_OK);

    /* Rank 0 of a vocab-parallel split also has offset 0, and there the same id is another rank's
     * token: a zero row, not a refusal. */
    T y0(RAD_BF16, {1, 2}); y0.f({ 9.0f, 9.0f });
    A c; c.t(bad).t(wte).t(sc).t(y0)
         .i("M", 1).i("n_embd", 2).i("n_vocab", 4).s("dtype", "bf16");
    CHECK_OK(run("embed_lookup_q", c, 0, 2));
    CHECK_EQ(y0.at(0), 0.0f);
    CHECK_EQ(y0.at(1), 0.0f);
}

/* PLE's gate, on paper. n = 2 and hc = 2, the smallest shape showing both asymmetries of the op:
 * the rsqrt is per n-wide stream while the gain spans hc*n, and the single `v` row is gated
 * differently into each stream.
 *
 * Every norm is exactly 1: a stream of (1, -1) or (1, 1) has mean square 1, so with eps 0 the
 * rsqrt is 1 and the normed value is the input times its gain, which makes the op hand-checkable.
 *
 *   stream 0:  K = (1, -1),  Q = (1, 1)  ->  dot 0       -> s = 0, and sign(0) = 0 so it stays 0
 *   stream 1:  K = (1,  1),  Q = (1, 1)  ->  dot 2       -> 2/sqrt(2) = sqrt(2), then sqrt again
 *
 * Stream 0 is the case a clamp gets wrong: clamping the magnitude to 1e-6 and re-signing the
 * clamped value gives 1e-3 where torch gives 0. */
TEST(op_ple_gate) {
    T k(RAD_F32, {1, 4}); k.f({ 1, -1,  1, 1 });
    T q(RAD_F32, {1, 4}); q.f({ 1,  1,  1, 1 });
    T v(RAD_F32, {1, 2}); v.f({ 4, 8 });
    T wk(RAD_F32, {4}); wk.f({ 1, 1, 1, 1 });
    T wq(RAD_F32, {4}); wq.f({ 1, 1, 1, 1 });
    T wc(RAD_F32, {4}); wc.f({ 1, 1, 1, 1 });
    T gv(RAD_F32, {1, 4}), gvn(RAD_F32, {1, 4});

    A a; a.t(k).t(q).t(v).t(wk).t(wq).t(wc).t(gv).t(gvn)
         .i("M", 1).i("n", 2).i("hc", 2).d("eps", 0).s("dtype", "f32");
    CHECK_OK(run("ple_gate", a));

    /* Stream 0: sigmoid(0) = 0.5 exactly. */
    CHECK_NEAR(gv.at(0), 0.5f * 4.0f, 1e-6);
    CHECK_NEAR(gv.at(1), 0.5f * 8.0f, 1e-6);
    /* Stream 1: s = 2/sqrt(2) = 1.41421356, then sqrt -> 1.18920712, sigmoid -> 0.76659. */
    const float g1 = 1.0f / (1.0f + std::exp(-1.18920712f));
    CHECK_NEAR(gv.at(2), g1 * 4.0f, 1e-5);
    CHECK_NEAR(gv.at(3), g1 * 8.0f, 1e-5);

    /* The convolution branch does not see the gate at all, a property of the model: gv[c] is the
     * scalar g[c] times one shared v row, and norm_conv's rms is taken per n-wide stream, so the
     * scalar divides back out. gvn[c][d] is v[d]/rms(v) times its gain, whatever the gate did. A
     * kernel whose `gvn` varies with the gate has fused something it should not have. This holds
     * only in exact arithmetic (gv is narrowed before the norm reads it), so it is an invariant to
     * check, not a shortcut: computing gvn from v directly would differ in the last bits.
     *
     * Stream 0 holds (2, 4), so rms = sqrt(10) and the normed row is (2, 4)/sqrt(10). */
    const float r0 = 1.0f / std::sqrt((4.0f + 16.0f) / 2.0f);
    check_near(gvn, {2.0f * r0, 4.0f * r0, gvn.at(0), gvn.at(1)}, 1e-5);

    /* wadd is the `1 +` of Qwen4ExpTextRMSNorm: a zero-centred gain must behave as a gain of 1. */
    T w0(RAD_F32, {4}); w0.f({ 0, 0, 0, 0 });
    T gv2(RAD_F32, {1, 4}), gvn2(RAD_F32, {1, 4});
    A b; b.t(k).t(q).t(v).t(w0).t(w0).t(w0).t(gv2).t(gvn2)
         .i("M", 1).i("n", 2).i("hc", 2).d("eps", 0).s("dtype", "f32").d("wadd", 1);
    CHECK_OK(run("ple_gate", b));
    for (int i = 0; i < 4; ++i) CHECK_NEAR(gv2.at(i), gv.at(i), 1e-6);

    /* The sign survives. Flipping stream 1's query makes the dot -2, and the gate must land below
     * a half rather than at zero, which is what a signed root is for. */
    T qn(RAD_F32, {1, 4}); qn.f({ 1, 1, -1, -1 });
    T gv3(RAD_F32, {1, 4}), gvn3(RAD_F32, {1, 4});
    A c; c.t(k).t(qn).t(v).t(wk).t(wq).t(wc).t(gv3).t(gvn3)
         .i("M", 1).i("n", 2).i("hc", 2).d("eps", 0).s("dtype", "f32");
    CHECK_OK(run("ple_gate", c));
    const float gneg = 1.0f / (1.0f + std::exp(1.18920712f));
    CHECK_NEAR(gv3.at(2), gneg * 4.0f, 1e-5);
    CHECK(gv3.at(2) > 0.0f);            /* below half, not zero */
}

/* PLE's dilated convolution. Width 3 at dilation 2, so the taps are 4, 2 and 0 timesteps back and
 * the history is (3-1)*2 = 4: small enough to check by hand, wide enough that a kernel ignoring
 * the dilation (reading 2, 1, 0) is caught.
 *
 * The weights are (100, 10, 1), so the accumulator reads out as a decimal number: taps (a, b, c)
 * accumulate to 100a + 10b + c and any misread tap changes a digit. silu is applied after, so
 * the expectation is silu of that number.
 */
/* Mamba-2's conv1d: ple_conv_bias at dilation one and with no residual. The bias
 * must sit inside the activation, so silu(b + conv) and not b + silu(conv). */
TEST(op_ple_conv_bias_is_inside_the_silu) {
    auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
    T x(RAD_F32, {3, 2}); x.f({ 1, 10, 2, 20, 3, 30 });
    T w(RAD_F32, {2, 2}); w.f({ 1, 1, 0.5f, -1 });
    T cs(RAD_F32, {1, 2, 1}); cs.f({ 4, 8 });
    T cu(RAD_I32, {2}); cu.n({ 0, 3 });
    T ci(RAD_I32, {1}); ci.n({ 0 });
    T hi(RAD_I32, {1}); hi.n({ 1 });
    T y(RAD_F32, {3, 2});
    T b(RAD_F32, {2}); b.f({ -2, 3 });
    A a; a.t(x).t(w).t(cs).t(cu).tnull().t(ci).t(hi).tnull().t(b).t(y)
         .i("M", 3).i("n", 2).i("width", 2).i("dilation", 1).s("dtype", "f32");
    CHECK_OK(run("ple_conv_bias", a));
    /* channel 0: taps (prev, cur) * (1, 1) - 2; channel 1: (prev, cur) * (0.5, -1) + 3 */
    check_near(y, {silu(4 + 1 - 2.0f), silu(0.5f * 8 - 10 + 3.0f), silu(1 + 2 - 2.0f)}, 1e-5);
    CHECK_NEAR(y.at(5), silu(0.5f * 20 - 30 + 3.0f), 1e-5);
    /* the window keeps the inputs, not the biased sums */
    CHECK_EQ(cs.at(0), 3.0f);
    CHECK_EQ(cs.at(1), 30.0f);
    T bad(RAD_F32, {3});
    a.ts[8] = bad.t;
    CHECK_EQ(run("ple_conv_bias", a), RAD_E_SHAPE);
}

TEST(op_ple_conv) {
    auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
    const int n = 1, wid = 3, dil = 2, hist = (wid - 1) * dil;   /* 4 */

    /* ---- cold: the window in front of the sequence is zeros, not the slot's contents --------- */
    {
        T x(RAD_F32, {6, 1}); x.f({ 1, 2, 3, 4, 5, 6 });
        T w(RAD_F32, {1, 3}); w.f({ 100, 10, 1 });
        T cs(RAD_F32, {1, 1, hist}); cs.f({ 7, 7, 7, 7 });   /* a recycled slot's leftovers */
        T cu(RAD_I32, {2}); cu.n({ 0, 6 });
        T ci(RAD_I32, {1}); ci.n({ 0 });
        T hi(RAD_I32, {1}); hi.n({ 0 });                  /* cold */
        T y(RAD_F32, {6, 1});
        A a; a.t(x).t(w).t(cs).t(cu).tnull().t(ci).t(hi).tnull().t(y)
             .i("M", 6).i("n", n).i("width", wid).i("dilation", dil).s("dtype", "f32");
        CHECK_OK(run("ple_conv", a));
        /* t=0 reads x[-4], x[-2], x[0] = 0, 0, 1  -> 1
         * t=1 reads x[-3], x[-1], x[1] = 0, 0, 2  -> 2
         * t=2 reads x[-2], x[0],  x[2] = 0, 1, 3  -> 13
         * t=4 reads x[0],  x[2],  x[4] = 1, 3, 5  -> 135  <- every tap in the sequence */
        check_near(y, {silu(1.0f), silu(2.0f), silu(13.0f)}, 1e-4);
        CHECK_NEAR(y.at(4), silu(135.0f), 1e-4);
        /* The state left behind is the last `hist` inputs, at offset zero. */
        CHECK_EQ(cs.at(0), 3.0f);
        CHECK_EQ(cs.at(1), 4.0f);
        CHECK_EQ(cs.at(2), 5.0f);
        CHECK_EQ(cs.at(3), 6.0f);
    }

    /* ---- warm: the same six tokens as two steps must equal them as one ----------------------- */
    {
        T w(RAD_F32, {1, 3}); w.f({ 100, 10, 1 });
        T cs(RAD_F32, {1, 1, 4}); cs.f({ 0, 0, 0, 0 });
        T cu(RAD_I32, {2}); cu.n({ 0, 4 });
        T ci(RAD_I32, {1}); ci.n({ 0 });
        T cold(RAD_I32, {1}); cold.n({ 0 });
        T warm(RAD_I32, {1}); warm.n({ 1 });

        T x1(RAD_F32, {4, 1}); x1.f({ 1, 2, 3, 4 });
        T y1(RAD_F32, {4, 1});
        A a; a.t(x1).t(w).t(cs).t(cu).tnull().t(ci).t(cold).tnull().t(y1)
             .i("M", 4).i("n", n).i("width", wid).i("dilation", dil).s("dtype", "f32");
        CHECK_OK(run("ple_conv", a));

        T x2(RAD_F32, {2, 1}); x2.f({ 5, 6 });
        T cu2(RAD_I32, {2}); cu2.n({ 0, 2 });
        T y2(RAD_F32, {2, 1});
        CHECK_OK(run("ple_conv", A().t(x2).t(w).t(cs).t(cu2).tnull().t(ci).t(warm).tnull().t(y2)
             .i("M", 2).i("n", n).i("width", wid).i("dilation", dil).s("dtype", "f32")));
        /* The continuation's t=0 is the whole sequence's t=4, which reads 1, 3, 5 -> 135. A cache
         * off by one fails here: with history width-1 = 2 instead of (width-1)*dilation = 4 it
         * would keep only (5, 6) and read zeros where the 1 belongs. */
        CHECK_NEAR(y2.at(0), silu(135.0f), 1e-4);
        CHECK_NEAR(y2.at(1), silu(246.0f), 1e-4);
    }

    /* ---- `resid` is added after the silu, and `num_accepted` shifts the read ----------------- */
    {
        T x(RAD_F32, {1, 1}); x.f({ 1 });
        T w(RAD_F32, {1, 3}); w.f({ 100, 10, 1 });
        /* A window of six for a read window of four: two slots of speculative slack. */
        T cs(RAD_F32, {1, 1, 6}); cs.f({ 9, 9, 2, 0, 3, 0 });
        T cu(RAD_I32, {2}); cu.n({ 0, 1 });
        T ci(RAD_I32, {1}); ci.n({ 0 });
        T hi(RAD_I32, {1}); hi.n({ 1 });
        T na(RAD_I32, {1}); na.n({ 3 });                  /* off = 2 */
        T rs(RAD_F32, {1, 1}); rs.f({ 1000 });
        T y(RAD_F32, {1, 1});
        A a; a.t(x).t(w).t(cs).t(cu).t(rs).t(ci).t(hi).t(na).t(y)
             .i("M", 1).i("n", n).i("width", wid).i("dilation", dil).s("dtype", "f32");
        CHECK_OK(run("ple_conv", a));
        /* off = num_accepted - 1 = 2, so the window is cs[2..5] = (2, 0, 3, 0) and t=0 reads
         * hist[0]=2, hist[2]=3, x[0]=1 -> 231. Read at offset 0 it would have been 9,2,1 = 921. */
        CHECK_NEAR(y.at(0), 1000.0f + silu(231.0f), 1e-3);
    }
}

namespace {

struct GridCase { int h, w; std::vector<float> want; };

void check_grid_embed(const char* op, T& tab, int side, int n,
                      std::initializer_list<GridCase> cases) {
    for (const GridCase& g : cases) {
        const int M = g.h * g.w;
        T x(RAD_F32, {M, n});
        T crd(RAD_I32, {4, M});
        std::vector<int64_t> c((size_t)(4 * M));
        for (int r = 0; r < M; ++r) {
            c[(size_t)r] = r / g.w;
            c[(size_t)(M + r)] = r % g.w;
            c[(size_t)(2 * M + r)] = g.h;
            c[(size_t)(3 * M + r)] = g.w;
        }
        crd.n(c);
        A a; a.t(x).t(tab).t(crd).i("M", M).i("n", n).i("side", side).s("dtype", "f32");
        CHECK_OK(run(op, a));
        for (int i = 0; i < M * n; ++i) CHECK_NEAR(x.at(i), g.want[(size_t)i], 2e-5);
    }
}

T grid_cpe_tab() {
    T tab(RAD_F32, {16, 2});
    tab.f({ -5.0f, -1.75f, 2.0f, 5.25f, -2.0f, 1.25f, 5.0f, -2.75f, 1.0f, 4.25f, -3.0f, 0.25f,
            4.0f, -3.75f, 0.0f, 3.25f, -4.0f, -0.75f, 3.0f, -4.75f, -1.0f, 2.25f, -5.0f, -1.75f,
            2.0f, 5.25f, -2.0f, 1.25f, 5.0f, -2.75f, 1.0f, 4.25f });
    return tab;
}

}  /* namespace */

/* SigLIP2's position resample, against torch's own F.interpolate(bilinear, align_corners=False,
 * antialias=True) of the same 4 x 4 x 2 table: shrinking to 2 x 3 (the filter widens), growing to
 * 6 x 5 (half-pixel taps, edges clamped) and to 1 x 1 (the whole table, averaged). */
TEST(op_grid_embed_aa_is_torchs_antialiased_bilinear) {
    T tab(RAD_F32, {16, 2});
    tab.f({ 0.0f, -0.5f, 0.25f, 1.25f, 0.5f, 0.0f, 0.75f, 1.75f, 1.0f, 2.0f, 1.25f, 0.75f, 1.5f, 2.5f,
            1.75f, 1.25f, 2.0f, 1.5f, 2.25f, 3.25f, 2.5f, 2.0f, 2.75f, 3.75f, 3.0f, 4.0f, 3.25f,
            2.75f, 3.5f, 4.5f, 3.75f, 3.25f });
    check_grid_embed("grid_embed_aa", tab, 4, 2, {
        { 2, 3, { 0.789286f, 0.996429f, 1.089286f, 1.339286f, 1.389286f, 1.682143f, 2.360714f,
                  2.653571f, 2.660714f, 2.910714f, 2.960714f, 3.167857f } },
        { 6, 5, { 0.0f, -0.5f, 0.175f, 0.725f, 0.375f, 0.625f, 0.575f, 0.525f, 0.75f, 1.75f, 0.5f,
                  0.75f, 0.675f, 0.925f, 0.875f, 1.125f, 1.075f, 1.325f, 1.25f, 1.5f, 1.166667f,
                  1.916667f, 1.341667f, 1.391667f, 1.541667f, 1.791667f, 1.741667f, 2.191667f,
                  1.916667f, 1.666667f, 1.833333f, 1.583333f, 2.008333f, 2.458334f, 2.208333f,
                  2.458333f, 2.408334f, 2.458333f, 2.583333f, 3.333334f, 2.5f, 2.75f, 2.675f,
                  2.925f, 2.875f, 3.125f, 3.075f, 3.325f, 3.25f, 3.5f, 3.0f, 4.0f, 3.175f, 3.125f,
                  3.375f, 3.625f, 3.575f, 4.125f, 3.75f, 3.25f } },
        { 1, 1, { 1.875f, 2.125f } },
    });
}

/* RADIO's cropped position embedding, against torch's F.interpolate(bilinear, align_corners=False)
 * onto a d x d square cropped to the grid (values from torch 2.11). A 3 x 5 grid upsamples the
 * 4 x 4 table to 5 x 5 and keeps three rows; a 2 x 2 grid downsamples it, which antialias would
 * change, so the two cases tell this op from grid_embed_aa. */
TEST(op_grid_embed_cpe_is_torchs_bilinear_on_a_square_cropped) {
    const int side = 4, n = 2;
    T tab = grid_cpe_tab();
    check_grid_embed("grid_embed_cpe", tab, side, n, {
        { 3, 5, { -5.0f, -1.75f, -0.1f, 3.15f, 0.0f, 3.25f, 0.1f, 0.05f, 5.0f, -2.75f, -0.8f,
                  2.45f, -1.29f, 1.96f, 0.35f, -0.25f, 1.99f, -1.14f, 1.5f, 1.45f, -1.5f, 1.75f,
                  -0.45f, -1.05f, 0.75f, -1.5f, 0.3f, -0.3f, -2.5f, 0.75f } },
        { 2, 2, { -1.25f, 2.0f, 1.75f, -0.5f, -0.25f, 0.25f, 0.0f, 0.5f } },
    });
    /* The rows ahead of a segment's patches: row coordinate -1, the column naming the prefix row.
     * Two of them, then the 2 x 2 grid's (1, 0), which still takes the resampled table. */
    T pre(RAD_F32, {2, n}); pre.f({ 10.0f, 11.0f, 20.0f, 21.0f });
    T x(RAD_F32, {3, n}); x.f({ 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f });
    T crd(RAD_I32, {4, 3}); crd.n({ -1, -1, 1,   1, 0, 0,   2, 2, 2,   2, 2, 2 });
    CHECK_OK(run("grid_embed_cpe", A().t(x).t(tab).t(crd).t(pre).i("M", 3).i("n", n).i("side", side).i("n_prefix", 2)
            .s("dtype", "f32")));
    CHECK_NEAR(x.at(0), 20.5f, 1e-6); CHECK_NEAR(x.at(1), 21.5f, 1e-6);   /* 0.5 + prefix row 1 */
    CHECK_NEAR(x.at(2), 10.0f, 1e-6); CHECK_NEAR(x.at(3), 11.0f, 1e-6);   /* prefix row 0 */
    CHECK_NEAR(x.at(4), -0.25f, 2e-5); CHECK_NEAR(x.at(5), 0.25f, 2e-5);  /* torch's (1, 0) */
}

/* grid_embed_hw: torch's F.interpolate(size=(h, w), bilinear, align_corners=False) of the same
 * 4 x 4 table, each axis onto its own extent (values from torch 2.11). 3 x 5 and 5 x 3 grow one axis
 * and shrink the other, which grid_embed_cpe's square would not; 2 x 2 is square and agrees with
 * grid_embed_cpe's. The prefix row (Inkling 2's class token) takes its learned row. */
TEST(op_grid_embed_hw_is_torchs_bilinear_on_the_grid) {
    const int side = 4, n = 2;
    T tab = grid_cpe_tab();
    check_grid_embed("grid_embed_hw", tab, side, n, {
        { 3, 5, { -4.0f, -0.75f, -0.383333f, 2.866667f, 0.083333f, 2.416667f, 0.55f, -0.233333f,
                  4.166667f, -1.75f, -1.5f, 1.75f, -0.45f, -1.05f, 0.75f, -1.5f, 0.3f, -0.3f,
                  -2.5f, 0.75f, 1.0f, 4.25f, -0.516667f, 1.45f, 1.416667f, -0.833333f, 2.8f,
                  -0.366667f, 0.0f, 3.25f } },
        { 5, 3, { -3.833333f, -0.583333f, 0.0f, 3.25f, 3.833334f, -2.083334f, -0.916666f,
                  2.333333f, 0.35f, -0.25f, 1.616666f, 0.833334f, -1.25f, 1.083333f, 0.75f, -1.5f,
                  -1.833334f, 0.5f, -1.583333f, 0.383333f, 1.15f, -1.1f, -2.533334f, 0.166666f,
                  1.333333f, 4.583333f, 1.5f, -0.75f, 1.666666f, 3.083334f } },
        { 2, 2, { -1.25f, 2.0f, 1.75f, -0.5f, -0.25f, 0.25f, 0.0f, 0.5f } },
    });
    T pre(RAD_F32, {1, n}); pre.f({ 10.0f, 11.0f });
    T x(RAD_F32, {2, n}); x.f({ 0.5f, 0.5f, 0.0f, 0.0f });
    T crd(RAD_I32, {4, 2}); crd.n({ -1, 1,   0, 0,   2, 2,   2, 2 });
    CHECK_OK(run("grid_embed_hw", A().t(x).t(tab).t(crd).t(pre).i("M", 2).i("n", n).i("side", side).i("n_prefix", 1)
            .s("dtype", "f32")));
    CHECK_NEAR(x.at(0), 10.5f, 1e-6); CHECK_NEAR(x.at(1), 11.5f, 1e-6);   /* 0.5 + the prefix row */
    CHECK_NEAR(x.at(2), -0.25f, 2e-5); CHECK_NEAR(x.at(3), 0.25f, 2e-5);  /* torch's (1, 0) */
}

/* LFM2's short convolution: ple_conv's window at dilation one, with no activation. */
TEST(op_causal_conv1d) {
    const int n = 1, wid = 3;
    /* Cold: zeros in front of the sequence, and the last width-1 inputs left at offset zero. */
    {
        T x(RAD_F32, {4, 1}); x.f({ 1, 2, 3, 4 });
        T w(RAD_F32, {1, 3}); w.f({ 100, 10, 1 });
        T cs(RAD_F32, {1, 1, 2}); cs.f({ 7, 7 });          /* a recycled slot's leftovers */
        T cu(RAD_I32, {2}); cu.n({ 0, 4 });
        T ci(RAD_I32, {1}); ci.n({ 0 });
        T hi(RAD_I32, {1}); hi.n({ 0 });
        T y(RAD_F32, {4, 1});
        A a; a.t(x).t(w).t(cs).t(cu).t(ci).t(hi).tnull().t(y)
             .i("M", 4).i("n", n).i("width", wid).s("dtype", "f32");
        CHECK_OK(run("causal_conv1d", a));
        CHECK_NEAR(y.at(0), 1.0f, 1e-5);                 /* 0, 0, 1 -- no silu */
        CHECK_NEAR(y.at(1), 12.0f, 1e-5);                /* 0, 1, 2 */
        CHECK_NEAR(y.at(3), 234.0f, 1e-5);               /* 2, 3, 4 */
        CHECK_EQ(cs.at(0), 3.0f);
        CHECK_EQ(cs.at(1), 4.0f);
    }
    /* Warm, as two chunks, then a decode step read at num_accepted - 1. */
    {
        T w(RAD_F32, {1, 3}); w.f({ 100, 10, 1 });
        T cs(RAD_F32, {1, 1, 4}); cs.f({ 0, 0, 0, 0 });
        T ci(RAD_I32, {1}); ci.n({ 0 });
        T cold(RAD_I32, {1}); cold.n({ 0 });
        T warm(RAD_I32, {1}); warm.n({ 1 });
        T x1(RAD_F32, {3, 1}); x1.f({ 1, 2, 3 });
        T cu1(RAD_I32, {2}); cu1.n({ 0, 3 });
        T y1(RAD_F32, {3, 1});
        A a; a.t(x1).t(w).t(cs).t(cu1).t(ci).t(cold).tnull().t(y1)
             .i("M", 3).i("n", n).i("width", wid).s("dtype", "f32");
        CHECK_OK(run("causal_conv1d", a));
        T x2(RAD_F32, {1, 1}); x2.f({ 4 });
        T cu2(RAD_I32, {2}); cu2.n({ 0, 1 });
        T y2(RAD_F32, {1, 1});
        CHECK_OK(run("causal_conv1d", A().t(x2).t(w).t(cs).t(cu2).t(ci).t(warm).tnull().t(y2)
             .i("M", 1).i("n", n).i("width", wid).s("dtype", "f32")));
        CHECK_NEAR(y2.at(0), 234.0f, 1e-5);              /* the one-pass t=3 */
        /* A verify of two drafts (5, 6) behind it, then a step that kept one of them. */
        T x3(RAD_F32, {2, 1}); x3.f({ 5, 6 });
        T cu3(RAD_I32, {2}); cu3.n({ 0, 2 });
        T na1(RAD_I32, {1}); na1.n({ 1 });
        T y3(RAD_F32, {2, 1});
        A c; c.t(x3).t(w).t(cs).t(cu3).t(ci).t(warm).t(na1).t(y3)
             .i("M", 2).i("n", n).i("width", wid).s("dtype", "f32");
        CHECK_OK(run("causal_conv1d", c));
        CHECK_NEAR(y3.at(0), 345.0f, 1e-5);
        CHECK_NEAR(y3.at(1), 456.0f, 1e-5);
        T x4(RAD_F32, {1, 1}); x4.f({ 9 });
        T cu4(RAD_I32, {2}); cu4.n({ 0, 1 });
        T na2(RAD_I32, {1}); na2.n({ 1 });               /* only 5 was kept: history is (4, 5) */
        T y4(RAD_F32, {1, 1});
        CHECK_OK(run("causal_conv1d", A().t(x4).t(w).t(cs).t(cu4).t(ci).t(warm).t(na2).t(y4)
             .i("M", 1).i("n", n).i("width", wid).s("dtype", "f32")));
        CHECK_NEAR(y4.at(0), 459.0f, 1e-5);
    }
}

/* sconv_res against the formula over whole sequences: each sequence starts on zeros, so a row's
 * taps reach back through `k - 1` earlier rows of its own sequence and no further. */
static std::vector<float> sconv_ref(const std::vector<float>& x, int64_t L, int64_t n,
                                    const std::vector<float>& w, const std::vector<float>& dyn,
                                    int64_t heads, int64_t k) {
    const bool has_dyn = !dyn.empty();
    const double div = std::sqrt((double)((has_dyn ? 2 : 1) * k + 1));
    std::vector<float> y((size_t)(L * n));
    for (int64_t t = 0; t < L; ++t)
        for (int64_t c = 0; c < n; ++c) {
            double acc = x[t * n + c];
            for (int64_t lag = 0; lag < k && t - lag >= 0; ++lag) {
                double tap = w[c * k + (k - 1 - lag)];
                if (has_dyn) tap += dyn[t * heads * k + (c / (n / heads)) * k + lag];
                acc += tap * x[(t - lag) * n + c];
            }
            y[t * n + c] = (float)(acc / div);
        }
    return y;
}

/* The rows `idx` of a [*, width] table, in that order. */
static std::vector<float> pick_rows(const std::vector<float>& v, const std::vector<int>& idx, int64_t width) {
    std::vector<float> out;
    for (int i : idx) out.insert(out.end(), v.begin() + i * width, v.begin() + (i + 1) * width);
    return out;
}

/* sconv_res over a ragged prefill, then one sequence through a speculative verify with partial
 * acceptance and the steps after it. `dyn` selects the input-dependent taps (heads 2); without it
 * the op is the plain form with heads 0. The state is [slots, n, 5]: (k-1) + 3 drafts - 1. */
static void sconv_steps(bool dyn) {
    const int64_t n = 8, k = 4, S = 5, heads = dyn ? 2 : 0, dw = dyn ? heads * k : 0;
    std::vector<float> w((size_t)(n * k));
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.05f * (float)((i * 7) % 11) - 0.25f;
    auto mk = [](size_t count, float seed) {
        std::vector<float> v(count);
        for (size_t i = 0; i < count; ++i) v[i] = std::sin(0.7f * (float)i + seed);
        return v;
    };
    /* Token rows of one stream, and the same rows' input-dependent taps. */
    const std::vector<float> X = mk(16 * n, 0.3f), D = dyn ? mk(16 * dw, 1.1f) : std::vector<float>();

    /* Ragged prefill: sequence A (rows 0..2) in slot 1, B (rows 3..7) in slot 0, both cold. */
    {
        const std::vector<float> xa = pick_rows(X, { 0, 1, 2 }, n), xb = pick_rows(X, { 3, 4, 5, 6, 7 }, n);
        const std::vector<float> da = dyn ? pick_rows(D, { 0, 1, 2 }, dw) : std::vector<float>();
        const std::vector<float> db = dyn ? pick_rows(D, { 3, 4, 5, 6, 7 }, dw) : std::vector<float>();
        std::vector<float> xs = xa; xs.insert(xs.end(), xb.begin(), xb.end());
        std::vector<float> ds = da; ds.insert(ds.end(), db.begin(), db.end());
        T x(RAD_F32, { 8, n }); x.f(xs);
        T cu(RAD_I32, { 3 }); cu.n({ 0, 3, 8 });
        T ci(RAD_I32, { 2 }); ci.n({ 1, 0 });
        T hi(RAD_I32, { 2 }); hi.n({ 0, 0 });
        T wt(RAD_F32, { n, k }); wt.f(w);
        T cs(RAD_F32, { 2, n, S }); cs.f(std::vector<float>((size_t)(2 * n * S), 7.0f));
        T dd(RAD_F32, { 8, dw ? dw : 1 }); if (dyn) dd.f(ds);
        T y(RAD_F32, { 8, n });
        A a; a.t(x).t(wt).t(cs).t(cu);
        if (dyn) a.t(dd); else a.tnull();
        a.t(ci).t(hi).tnull().t(y).i("M", 8).i("n", n).i("width", k).i("heads", heads).s("dtype", "f32");
        CHECK_OK(run("sconv_res", a));
        const std::vector<float> ya = sconv_ref(xa, 3, n, w, da, heads, k);
        const std::vector<float> yb = sconv_ref(xb, 5, n, w, db, heads, k);
        for (int64_t i = 0; i < 3 * n; ++i) CHECK_NEAR(y.at(i), ya[i], 1e-5);
        for (int64_t i = 0; i < 5 * n; ++i) CHECK_NEAR(y.at(3 * n + i), yb[i], 1e-5);
        /* The window left behind: the last k-1 inputs of each sequence, at offset zero. */
        for (int64_t c = 0; c < n; ++c)
            for (int64_t i = 0; i < k - 1; ++i) {
                CHECK_NEAR(cs.at(1 * n * S + c * S + i), xa[i * n + c], 1e-6);
                CHECK_NEAR(cs.at(0 * n * S + c * S + i), xb[(2 + i) * n + c], 1e-6);
            }
    }

    /* One sequence in slot 0: a prefix of 3 rows (cold), a verify of drafts 3..5 with num_accepted
     * 1, then a step after two of them were kept (num_accepted 2), then one more after one kept.
     * Every step is checked against the formula over the sequence it has committed. */
    const std::vector<int> prefix = { 0, 1, 2 }, drafts = { 3, 4, 5 };
    T cs(RAD_F32, { 1, n, S }); cs.f(std::vector<float>((size_t)(n * S), 7.0f));
    T ci(RAD_I32, { 1 }); ci.n({ 0 });
    T wt(RAD_F32, { n, k }); wt.f(w);
    std::vector<int> committed;
    auto step = [&](const std::vector<int>& rows, int hinit, int nacc, const char* what) {
        const int64_t M = (int64_t)rows.size();
        const std::vector<float> xr = pick_rows(X, rows, n);
        const std::vector<float> dr = dyn ? pick_rows(D, rows, dw) : std::vector<float>();
        T x(RAD_F32, { M, n }); x.f(xr);
        T cu(RAD_I32, { 2 }); cu.n({ 0, M });
        T hi(RAD_I32, { 1 }); hi.n({ hinit });
        T dd(RAD_F32, { M, dw ? dw : 1 }); if (dyn) dd.f(dr);
        T y(RAD_F32, { M, n });
        A a; a.t(x).t(wt).t(cs).t(cu);
        if (dyn) a.t(dd); else a.tnull();
        a.t(ci).t(hi);
        T na(RAD_I32, { 1 });                      /* outlives the launch: the operand points into it */
        if (nacc > 0) { na.n({ nacc }); a.t(na); } else a.tnull();
        a.t(y).i("M", M).i("n", n).i("width", k).i("heads", heads).s("dtype", "f32");
        CHECK_OK(run("sconv_res", a));
        /* The formula over the committed history ending at this step's rows. */
        std::vector<int> seq = committed;
        seq.insert(seq.end(), rows.begin(), rows.end());
        const size_t from = committed.size();
        const std::vector<float> xs = pick_rows(X, seq, n);
        const std::vector<float> ds = dyn ? pick_rows(D, seq, dw) : std::vector<float>();
        const std::vector<float> ref = sconv_ref(xs, (int64_t)seq.size(), n, w, ds, heads, k);
        for (int64_t i = 0; i < M; ++i)
            for (int64_t c = 0; c < n; ++c) CHECK_NEAR(y.at(i * n + c), ref[(from + i) * n + c], 1e-5);
        (void)what;
    };
    step(prefix, 0, 0, "prefix");                 /* cold, every token commits */
    committed = prefix;
    step(drafts, 1, 1, "verify");                 /* warm; the window read at offset 0 */
    committed.push_back(drafts[0]);
    committed.push_back(drafts[1]);               /* two of the three drafts are kept */
    step({ 6 }, 1, 2, "after two kept");          /* read at offset 1: history ends at draft 2 */
    committed.push_back(6);
    step({ 7 }, 1, 1, "after one kept");          /* the row before it was kept: offset 0 */
}

TEST(op_sconv_res) {
    sconv_steps(true);
    sconv_steps(false);
}

/* l2_clip against the formula, in double: the scale before the norm, each group's norm, the
 * position tau after the clip. */
static std::vector<double> l2_ref(const std::vector<float>& x, int64_t M, int64_t n, int64_t g,
                                  const std::vector<float>& w, bool has_w, const std::vector<int>& pos,
                                  bool has_pos, double thr, double flr, double alpha) {
    std::vector<double> y((size_t)(M * n));
    for (int64_t r = 0; r < M; ++r) {
        const double tau = has_pos ? 1.0 + alpha * std::log(std::max(1.0, (pos[r] + 1.0) / flr)) : 1.0;
        for (int64_t g0 = 0; g0 < n; g0 += g) {
            double ss = 0;
            for (int64_t i = g0; i < g0 + g; ++i) {
                const double v = (double)x[r * n + i] * (has_w ? (double)w[i] : 1.0);
                ss += v * v;
            }
            const double f = std::min(1.0, thr / (std::sqrt(ss) + 1e-6));
            for (int64_t i = g0; i < g0 + g; ++i)
                y[r * n + i] = (double)x[r * n + i] * (has_w ? (double)w[i] : 1.0) * f * tau;
        }
    }
    return y;
}

/* One launch with the scale and positions present or absent, the views pitched, and y either a
 * separate tensor or x itself. The output is read through its own pitch. */
static void l2_check(bool has_w, bool has_pos, bool pitched, bool inplace) {
    const int64_t M = 5, n = 24, g = 8, P = pitched ? n + 5 : n;
    std::vector<float> X((size_t)(M * n)), W((size_t)n);
    for (size_t i = 0; i < X.size(); ++i) X[i] = 3.0f * std::sin(0.7 * (double)i + 0.3);
    for (size_t i = 0; i < W.size(); ++i) W[i] = 0.5f + 0.5f * std::cos((double)i);
    const std::vector<int> pos = { 0, 3, 10, 100, 1000 };
    const double thr = 1.5, flr = 2.0, alpha = 0.3;

    T x(RAD_F32, { M, P });
    x.t.shape[1] = n; x.t.stride[0] = P; x.t.stride[1] = 1;
    for (int64_t r = 0; r < M; ++r)
        for (int64_t c = 0; c < n; ++c) st_dt(RAD_F32, x.t.data, r * P + c, X[r * n + c]);
    T wt(RAD_F32, { n }); wt.f(W);
    T pt(RAD_I32, { M }); pt.n(std::vector<int64_t>(pos.begin(), pos.end()));
    T y(RAD_F32, { M, P });
    y.t.shape[1] = n; y.t.stride[0] = P; y.t.stride[1] = 1;

    A a;
    a.t(x);
    if (has_w) a.t(wt); else a.tnull();
    if (has_pos) a.t(pt); else a.tnull();
    if (inplace) a.t(x); else a.t(y);
    a.i("M", M).i("n", n).i("group", g).d("threshold", thr).s("dtype", "f32");
    a.d("floor", flr).d("alpha", alpha);
    CHECK_OK(run("l2_clip", a));

    const std::vector<double> ref = l2_ref(X, M, n, g, W, has_w, pos, has_pos, thr, flr, alpha);
    const T& out = inplace ? x : y;
    for (int64_t r = 0; r < M; ++r)
        for (int64_t c = 0; c < n; ++c)
            CHECK_NEAR(out.at(r * P + c), ref[r * n + c], 2e-5);
}

TEST(op_l2_clip) {
    l2_check(true, true, false, false);    /* the model's shape: scale, positions */
    l2_check(false, false, false, false);  /* the plain clip */
    l2_check(true, true, true, false);     /* pitched views */
    l2_check(true, true, false, true);     /* in place */
    l2_check(false, true, true, true);     /* in place, pitched, positions only */
}

/* PLE's n-gram ids, on the real checkpoint constants.
 *
 * The multipliers, vocab sizes and offsets below are the bytes of
 * `model.language_model.layers.1.ple.ple_embedding.*` in Qwen3.8-Flash-Next, read from the
 * safetensors: a synthetic multiplier would not reach the 10^13 magnitude that makes the products
 * fill 63 bits, which is where a hash goes wrong.
 *
 * The expectations are properties, not a second copy of the formula. What is checked is what the
 * reference's `_shift_right_ignore_eos` and its head blocking say, read off the Python rather than
 * ref_ngram.cpp:
 *
 *   - a 2-gram head depends on t0 and t1 and not on t2; a 3-gram head depends on all three;
 *   - an EOS at p-1 makes both t1 and t2 fall back to eos, so the row equals one whose history is
 *     entirely eos;
 *   - an EOS at p-2 alone makes t2 fall back but leaves t1, and since t2 was that eos anyway the
 *     row is unchanged (the identity that reduces the reference's cummax to two compares);
 *   - the first rows of a sequence read `prev`, and later ones read the batch;
 *   - two sequences in one batch do not see each other's tokens.
 */
TEST(op_ngram_ids) {
    const int64_t kEos = 248044, kHeads = 16, kNgram = 3;
    const int64_t mult[3] = { 23703573157769LL, 20109073645365LL, 8052911324071LL };
    const int64_t vsz[16] = { 20000003, 20000023, 20000033, 20000047, 20000059, 20000063,
                              20000069, 20000077, 20000081, 20000093, 20000107, 20000147,
                              20000153, 20000159, 20000161, 20000171 };
    int64_t offs[16];
    offs[0] = 0;
    for (int i = 1; i < 16; ++i) offs[i] = offs[i - 1] + vsz[i - 1];

    T tm(RAD_I64, {3});  tm.n({ mult[0], mult[1], mult[2] });
    T tv(RAD_I64, {16}); T to(RAD_I64, {16});
    { std::vector<int64_t> a(vsz, vsz + 16), b(offs, offs + 16); tv.n(a); to.n(b); }

    /* Every id lands inside its head's slice of the 320-million-row table: what makes the offsets
     * meaningful, and what a harness drawing small vocab sizes would miss. */
    auto in_slice = [&](const T& ids, int64_t row, int64_t h) {
        const int64_t v = ids.iat(row * kHeads + h);
        return v >= offs[h] && v < offs[h] + vsz[h];
    };

    /* `prev` is the warm contents of a one-slot state window, oldest first. The state is INOUT, so
     * each call gets its own; a shared one would carry the previous case's tail forward. */
    auto run4 = [&](std::vector<int64_t> tok, std::vector<int64_t> prev, T& ids) {
        const int64_t M = (int64_t)tok.size();
        T tt(RAD_I32, {M}); tt.n(tok);
        T ts(RAD_I32, {1, 2}); ts.n(prev);
        T tc(RAD_I32, {2}); tc.n({0, M});
        T ci(RAD_I32, {1}); ci.n({0});
        T hi(RAD_I32, {1}); hi.n({1});            /* warm: read the window as given */
        A a; a.t(tt).t(ts).t(tc).t(tm).t(tv).t(to).t(ci).t(hi).tnull().t(ids)
             .i("M", M).i("heads", kHeads).i("ngram", kNgram).i("eos", kEos);
        return run("ngram_ids", a);
    };

    /* --- the head blocks: 0..7 are the 2-gram, 8..15 the 3-gram ------------------------------ */
    T base(RAD_I32, {1, kHeads}), t2_changed(RAD_I32, {1, kHeads}),
      t1_changed(RAD_I32, {1, kHeads});
    CHECK_OK(run4({ 11 }, { 700, 22 }, base));           /* t0=11 t1=22 t2=700 */
    CHECK_OK(run4({ 11 }, { 701, 22 }, t2_changed));     /* only t2 differs */
    CHECK_OK(run4({ 11 }, { 700, 23 }, t1_changed));     /* only t1 differs */
    for (int64_t h = 0; h < 8; ++h) {
        CHECK_EQ(base.iat(h), t2_changed.iat(h));        /* a 2-gram head cannot see t2 */
        CHECK(base.iat(h) != t1_changed.iat(h));
        CHECK(in_slice(base, 0, h));
    }
    for (int64_t h = 8; h < 16; ++h) {
        CHECK(base.iat(h) != t2_changed.iat(h));         /* a 3-gram head must */
        CHECK(in_slice(base, 0, h));
    }

    /* --- the EOS rule ------------------------------------------------------------------------ */
    T all_eos(RAD_I32, {1, kHeads}), eos_at_p1(RAD_I32, {1, kHeads}),
      eos_at_p2(RAD_I32, {1, kHeads});
    CHECK_OK(run4({ 11 }, { kEos, kEos }, all_eos));
    CHECK_OK(run4({ 11 }, { 700, kEos }, eos_at_p1));    /* t1 is the eos: t2 must follow it */
    CHECK_OK(run4({ 11 }, { kEos, 22 }, eos_at_p2));     /* t2 is the eos: t1 survives */
    for (int64_t h = 0; h < 16; ++h) CHECK_EQ(all_eos.iat(h), eos_at_p1.iat(h));
    /* An eos at p-2 changes nothing, because the value it substitutes is the value there. */
    T eos_p2_ref(RAD_I32, {1, kHeads});
    CHECK_OK(run4({ 11 }, { kEos, 22 }, eos_p2_ref));
    for (int64_t h = 0; h < 16; ++h) CHECK_EQ(eos_at_p2.iat(h), eos_p2_ref.iat(h));

    /* --- `prev` vs the batch: a row deep enough in the step must not read `prev` at all ------- */
    T deep_a(RAD_I32, {3, kHeads}), deep_b(RAD_I32, {3, kHeads});
    CHECK_OK(run4({ 5, 6, 11 }, { 900, 901 }, deep_a));
    CHECK_OK(run4({ 5, 6, 11 }, { 902, 903 }, deep_b));
    for (int64_t h = 0; h < 16; ++h) CHECK_EQ(deep_a.iat(2 * kHeads + h), deep_b.iat(2 * kHeads + h));
    CHECK(deep_a.iat(0) != deep_b.iat(0));               /* but row 0 does */
    /* Row 2 of [5, 6, 11] sees exactly the history row 0 of [11] sees with prev = [5, 6]. */
    T from_prev(RAD_I32, {1, kHeads});
    CHECK_OK(run4({ 11 }, { 5, 6 }, from_prev));
    for (int64_t h = 0; h < 16; ++h) CHECK_EQ(deep_a.iat(2 * kHeads + h), from_prev.iat(h));

    /* --- two sequences in one batch do not see each other, and each reads its own slot --------- */
    {
        T tt(RAD_I32, {4}); tt.n({ 5, 6, 11, 11 });      /* seq0 = [5,6,11], seq1 = [11] */
        T ts(RAD_I32, {2, 2}); ts.n({ 900, 901, 5, 6 });
        T tc(RAD_I32, {3}); tc.n({ 0, 3, 4 });
        T ci(RAD_I32, {2}); ci.n({ 0, 1 });
        T hi(RAD_I32, {2}); hi.n({ 1, 1 });
        T ids(RAD_I32, {4, kHeads});
        A a; a.t(tt).t(ts).t(tc).t(tm).t(tv).t(to).t(ci).t(hi).tnull().t(ids)
             .i("M", 4).i("heads", kHeads).i("ngram", kNgram).i("eos", kEos);
        CHECK_OK(run("ngram_ids", a));
        /* seq1's only row has a window of [5, 6] and token 11, the same history as `from_prev`,
         * although tokens 5 and 6 also sit in the batch two rows earlier. */
        for (int64_t h = 0; h < 16; ++h) CHECK_EQ(ids.iat(3 * kHeads + h), from_prev.iat(h));
        for (int64_t h = 0; h < 16; ++h) CHECK_EQ(ids.iat(2 * kHeads + h), from_prev.iat(h));
        /* Each slot was written with its own tail, at offset zero: seq0 ran [5,6,11] so its window
         * becomes (6, 11); seq1 ran [11] against (5, 6) so its window becomes (6, 11) too, by a
         * different route (one value carried from the old window, one from `tok`). */
        CHECK_EQ(ts.iat(0), 6);   CHECK_EQ(ts.iat(1), 11);
        CHECK_EQ(ts.iat(2), 6);   CHECK_EQ(ts.iat(3), 11);
    }

    /* --- a cold slot is EOS, not zero, and not what the slot last held ------------------------ */
    {
        T tt(RAD_I32, {1}); tt.n({ 11 });
        T ts(RAD_I32, {1, 2}); ts.n({ 700, 22 });        /* a recycled slot's leftovers */
        T tc(RAD_I32, {2}); tc.n({ 0, 1 });
        T ci(RAD_I32, {1}); ci.n({ 0 });
        T hi(RAD_I32, {1}); hi.n({ 0 });                 /* cold */
        T ids(RAD_I32, {1, kHeads});
        A a; a.t(tt).t(ts).t(tc).t(tm).t(tv).t(to).t(ci).t(hi).tnull().t(ids)
             .i("M", 1).i("heads", kHeads).i("ngram", kNgram).i("eos", kEos);
        CHECK_OK(run("ngram_ids", a));
        /* Identical to a warm slot whose window is already all EOS, which is what "cold means eos"
         * means. Zero would be a real token and would hash elsewhere. */
        for (int64_t h = 0; h < 16; ++h) CHECK_EQ(ids.iat(h), all_eos.iat(h));
    }

    /* --- `num_accepted` shifts the read inside a deeper window -------------------------------- */
    {
        T tt(RAD_I32, {1}); tt.n({ 11 });
        T ts(RAD_I32, {1, 4}); ts.n({ 900, 901, 5, 6 }); /* two slots of speculative slack */
        T tc(RAD_I32, {2}); tc.n({ 0, 1 });
        T ci(RAD_I32, {1}); ci.n({ 0 });
        T hi(RAD_I32, {1}); hi.n({ 1 });
        T na(RAD_I32, {1}); na.n({ 3 });                 /* off = 2, so the window is (5, 6) */
        T ids(RAD_I32, {1, kHeads});
        A a; a.t(tt).t(ts).t(tc).t(tm).t(tv).t(to).t(ci).t(hi).t(na).t(ids)
             .i("M", 1).i("heads", kHeads).i("ngram", kNgram).i("eos", kEos);
        CHECK_OK(run("ngram_ids", a));
        for (int64_t h = 0; h < 16; ++h) CHECK_EQ(ids.iat(h), from_prev.iat(h));
        /* The write still lands at offset zero, not at the offset it read from. */
        CHECK_EQ(ts.iat(0), 6);   CHECK_EQ(ts.iat(1), 11);
    }

    /* --- `ahead_ids`: the prompt that follows, hashed as the step that runs it will ------------
     *
     * Step one is two sequences, [5, 6] and [11, 42], and `tok` carries three more tokens of the
     * last one, [7, 8, 9]. Their ids must equal the ids step two computes when it runs [7, 8, 9]
     * against the window step one leaves, and that window and the other sequence must be what they
     * would have been without `ahead_ids`. */
    {
        T tt(RAD_I32, {7}); tt.n({ 5, 6, 11, 42, 7, 8, 9 });
        T ts(RAD_I32, {2, 2}); ts.n({ 900, 901, 902, 903 });
        T tc(RAD_I32, {3}); tc.n({ 0, 2, 4 });
        T ci(RAD_I32, {2}); ci.n({ 0, 1 });
        T hi(RAD_I32, {2}); hi.n({ 1, 1 });
        T ids(RAD_I32, {4, kHeads}), ahead(RAD_I32, {3, kHeads});
        A a; a.t(tt).t(ts).t(tc).t(tm).t(tv).t(to).t(ci).t(hi).tnull().t(ids).t(ahead)
             .i("M", 4).i("heads", kHeads).i("ngram", kNgram).i("eos", kEos);
        CHECK_OK(run("ngram_ids", a));
        CHECK_EQ(ts.iat(0), 5);   CHECK_EQ(ts.iat(1), 6);    /* seq0's window: its own tail */
        CHECK_EQ(ts.iat(2), 11);  CHECK_EQ(ts.iat(3), 42);   /* seq1's: its own, not the ahead */

        /* The same step without `ahead_ids`: the same ids for the step's own rows. */
        T tt0(RAD_I32, {4}); tt0.n({ 5, 6, 11, 42 });
        T ts0(RAD_I32, {2, 2}); ts0.n({ 900, 901, 902, 903 });
        T ids0(RAD_I32, {4, kHeads});
        CHECK_OK(run("ngram_ids", A().t(tt0).t(ts0).t(tc).t(tm).t(tv).t(to).t(ci).t(hi).tnull().t(ids0)
              .i("M", 4).i("heads", kHeads).i("ngram", kNgram).i("eos", kEos)));
        for (int64_t i = 0; i < 4 * kHeads; ++i) CHECK_EQ(ids.iat(i), ids0.iat(i));

        /* Step two: seq1 runs [7, 8, 9] against the window step one left. */
        T tt2(RAD_I32, {3}); tt2.n({ 7, 8, 9 });
        T ts2(RAD_I32, {1, 2}); ts2.n({ ts.iat(2), ts.iat(3) });
        T tc2(RAD_I32, {2}); tc2.n({ 0, 3 });
        T ci2(RAD_I32, {1}); ci2.n({ 0 });
        T hi2(RAD_I32, {1}); hi2.n({ 1 });
        T ids2(RAD_I32, {3, kHeads});
        CHECK_OK(run("ngram_ids", A().t(tt2).t(ts2).t(tc2).t(tm).t(tv).t(to).t(ci2).t(hi2).tnull().t(ids2)
              .i("M", 3).i("heads", kHeads).i("ngram", kNgram).i("eos", kEos)));
        for (int64_t i = 0; i < 3 * kHeads; ++i) CHECK_EQ(ahead.iat(i), ids2.iat(i));
    }
}

/* ============================================================ the PLE windows across a verify
 *
 * Definition: a step's outputs depend only on the committed history and its own tokens. So row t
 * of any step must equal the last row of one cold prefill over (committed tokens ++ the step's
 * first t + 1 tokens). A verify of n that kept k commits k and the next `num_accepted` is k; a
 * prefill chunk commits everything and the next `num_accepted` is 1. The window is also checked
 * directly: after a verify, offset k - 1 holds the last committed values for every possible k;
 * after a prefill chunk, offset zero does.
 *
 * No single layout passes both kinds of step: tail-at-zero gives a next step that kept one token
 * a history ending at the last rejected draft; the shifted layout alone gives a short prefill
 * chunk's next step a history ending at the chunk's first token. The chains include a two-token
 * prefill chunk, verifies accepting every count, and a check that the rejected drafts' history
 * really differs. */
namespace {

/* The n-gram op's constants: the real checkpoint's multipliers and a slice of its vocabulary. */
struct NgK {
    static constexpr int64_t kEos = 248044, kHeads = 16, kNgram = 3, kCtx = 2;
    T tm{RAD_I64, {3}}, tv{RAD_I64, {16}}, to{RAD_I64, {16}};
    NgK() {
        tm.n({ 23703573157769LL, 20109073645365LL, 8052911324071LL });
        std::vector<int64_t> v, o;
        int64_t acc = 0;
        for (int i = 0; i < 16; ++i) {
            v.push_back(20000003 + 10 * i);
            o.push_back(acc);
            acc += v.back();
        }
        tv.n(v);
        to.n(o);
    }
};

/* One launch over several sequences, sequence i on state slot `slots[i]`. `nacc` null means the
 * operand is absent (the prefill form), not a row of ones. */
int ng_launch(const NgK& K, const std::vector<std::vector<int64_t>>& seqs, T& state,
              const std::vector<int64_t>& slots, const std::vector<int64_t>& hini,
              const std::vector<int64_t>* nacc, T& ids) {
    std::vector<int64_t> tok, cu{ 0 };
    for (const auto& s : seqs) {
        tok.insert(tok.end(), s.begin(), s.end());
        cu.push_back((int64_t)tok.size());
    }
    const int64_t M = (int64_t)tok.size(), S = (int64_t)seqs.size();
    T tt(RAD_I32, {M}); tt.n(tok);
    T tc(RAD_I32, {S + 1}); tc.n(cu);
    T ci(RAD_I32, {S}); ci.n(slots);
    T hi(RAD_I32, {S}); hi.n(hini);
    T na(RAD_I32, {S});
    if (nacc) na.n(*nacc);
    A a; a.t(tt).t(state).t(tc).t(K.tm).t(K.tv).t(K.to).t(ci).t(hi);
    if (nacc) a.t(na); else a.tnull();
    a.t(ids).i("M", M).i("heads", NgK::kHeads).i("ngram", NgK::kNgram).i("eos", NgK::kEos);
    return run("ngram_ids", a);
}

/* The definition: the last row of one cold prefill over `hist`. */
std::vector<int64_t> ng_fresh(const NgK& K, const std::vector<int64_t>& hist) {
    const int64_t L = (int64_t)hist.size();
    T st(RAD_I32, {1, NgK::kCtx});
    T ids(RAD_I32, {L, NgK::kHeads});
    std::vector<int64_t> row((size_t)NgK::kHeads, -1);
    if (ng_launch(K, { hist }, st, { 0 }, { 0 }, nullptr, ids) != RAD_OK) return row;
    for (int64_t h = 0; h < NgK::kHeads; ++h) row[(size_t)h] = ids.iat((L - 1) * NgK::kHeads + h);
    return row;
}

std::vector<int64_t> ng_row(const T& ids, int64_t r) {
    std::vector<int64_t> row((size_t)NgK::kHeads);
    for (int64_t h = 0; h < NgK::kHeads; ++h) row[(size_t)h] = ids.iat(r * NgK::kHeads + h);
    return row;
}

/* The last `n` values of `v`, cold-padded on the left with `cold`. */
template <class V>
std::vector<V> last_n(const std::vector<V>& v, int64_t n, V cold) {
    std::vector<V> out((size_t)n, cold);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t src = (int64_t)v.size() - n + i;
        if (src >= 0) out[(size_t)i] = v[(size_t)src];
    }
    return out;
}

/* A step of a chain: `n` tokens, `k` of them kept. A prefill keeps all of them. */
struct ChainStep { bool prefill; int n; int k; };
const ChainStep kChain[] = {
    { true, 3, 3 }, { true, 2, 2 },                    /* a cold chunk, then a short warm one */
    { false, 4, 1 }, { false, 4, 4 }, { false, 4, 2 },  /* verifies of 1 + n_spec = 4 */
    { false, 1, 1 },                                    /* a decode that drafted nothing */
    { false, 4, 3 }, { false, 3, 1 }, { false, 4, 2 }, { false, 2, 2 },
};
constexpr int64_t kNspec = 3;

}  /* namespace */

TEST(ngram_window_follows_the_committed_history) {
    const NgK K;
    const int64_t W = NgK::kCtx + kNspec;       /* what RAD_KV_CONV sizes: ctx + n_spec */
    T st(RAD_I32, {1, W});
    st.n(std::vector<int64_t>((size_t)W, 777)); /* a recycled slot's leftovers */

    uint64_t lcg = 0x5EEDull;
    auto draw = [&]() {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        return (int64_t)((lcg >> 33) % 150000) + 1;
    };

    std::vector<int64_t> committed, wrong;   /* `wrong` keeps every draft, rejected or not */
    int64_t nacc_next = 1;
    bool cold = true, after_partial = false;
    int step_no = 0;
    for (const ChainStep& cs : kChain) {
        std::vector<int64_t> tok;
        for (int i = 0; i < cs.n; ++i) tok.push_back(draw());
        if (step_no == 6) tok[1] = NgK::kEos;     /* the EOS rule inside a verify, once */

        T ids(RAD_I32, {cs.n, NgK::kHeads});
        const std::vector<int64_t> na{ nacc_next };
        CHECK_OK(ng_launch(K, { tok }, st, { 0 }, { cold ? 0 : 1 }, cs.prefill ? nullptr : &na,
                           ids));

        /* Every row against the definition. */
        for (int t = 0; t < cs.n; ++t) {
            std::vector<int64_t> h = committed;
            h.insert(h.end(), tok.begin(), tok.begin() + t + 1);
            CHECK(ng_row(ids, t) == ng_fresh(K, h));
        }
        /* The sensitivity check: the history keeping the rejected drafts gives a different
         * answer, so agreement above says which history was read. */
        if (after_partial) {
            std::vector<int64_t> h = wrong;
            h.push_back(tok[0]);
            CHECK(ng_row(ids, 0) != ng_fresh(K, h));
        }

        /* The window left behind, at every offset the next step could read. */
        const int kmax = cs.prefill ? 1 : cs.n;
        for (int kk = 1; kk <= kmax; ++kk) {
            std::vector<int64_t> h = committed;
            h.insert(h.end(), tok.begin(), tok.begin() + (cs.prefill ? cs.n : kk));
            const std::vector<int64_t> want = last_n<int64_t>(h, NgK::kCtx, NgK::kEos);
            for (int64_t i = 0; i < NgK::kCtx; ++i) CHECK_EQ(st.iat(kk - 1 + i), want[(size_t)i]);
        }

        committed.insert(committed.end(), tok.begin(), tok.begin() + cs.k);
        wrong.insert(wrong.end(), tok.begin(), tok.end());
        after_partial = !cs.prefill && cs.k < cs.n;
        if (!after_partial) wrong = committed;
        nacc_next = cs.prefill ? 1 : cs.k;
        cold = false;
        ++step_no;
    }

    /* One case written out: history {1, 2, 3}, a verify of {4, 100, 200, 300} that kept only the
     * 4. The next step's two ids in front must be (3, 4), not (200, 300), the tail of rejected
     * drafts. */
    {
        T s2(RAD_I32, {1, W});
        T i1(RAD_I32, {3, NgK::kHeads}), i2(RAD_I32, {4, NgK::kHeads});
        CHECK_OK(ng_launch(K, { { 1, 2, 3 } }, s2, { 0 }, { 0 }, nullptr, i1));
        const std::vector<int64_t> one{ 1 };
        CHECK_OK(ng_launch(K, { { 4, 100, 200, 300 } }, s2, { 0 }, { 1 }, &one, i2));
        CHECK_EQ(s2.iat(0), 3LL);
        CHECK_EQ(s2.iat(1), 4LL);
        T i3(RAD_I32, {1, NgK::kHeads});
        CHECK_OK(ng_launch(K, { { 9 } }, s2, { 0 }, { 1 }, &one, i3));
        CHECK(ng_row(i3, 0) == ng_fresh(K, { 1, 2, 3, 4, 9 }));
    }

    /* Two sequences in one launch, on swapped slots and with different acceptances: each reads its
     * own window at its own offset. */
    {
        T s2(RAD_I32, {2, W});
        const std::vector<int64_t> A0{ 11, 12, 13 }, B0{ 21, 22, 23, 24 };
        T i1(RAD_I32, {7, NgK::kHeads});
        CHECK_OK(ng_launch(K, { A0, B0 }, s2, { 1, 0 }, { 0, 0 }, nullptr, i1));
        const std::vector<int64_t> A1{ 31, 32, 33, 34 }, B1{ 41, 42, 43 };
        const std::vector<int64_t> ones{ 1, 1 };
        T i2(RAD_I32, {7, NgK::kHeads});
        CHECK_OK(ng_launch(K, { A1, B1 }, s2, { 1, 0 }, { 1, 1 }, &ones, i2));
        const std::vector<int64_t> kept{ 2, 3 };  /* A kept 31, 32; B kept 41, 42, 43 */
        T i3(RAD_I32, {2, NgK::kHeads});
        CHECK_OK(ng_launch(K, { { 50 }, { 60 } }, s2, { 1, 0 }, { 1, 1 }, &kept, i3));
        CHECK(ng_row(i3, 0) == ng_fresh(K, { 11, 12, 13, 31, 32, 50 }));
        CHECK(ng_row(i3, 1) == ng_fresh(K, { 21, 22, 23, 24, 41, 42, 43, 60 }));
    }

    /* A decode step whose window is too shallow for the step it must leave behind is refused, not
     * truncated: ctx + n_spec slots hold a step of 1 + n_spec ids and no more. */
    {
        T s2(RAD_I32, {1, W});
        T ids(RAD_I32, {5, NgK::kHeads});
        const std::vector<int64_t> one{ 1 };
        CHECK_EQ(ng_launch(K, { { 1, 2, 3, 4, 5 } }, s2, { 0 }, { 1 }, &one, ids), RAD_E_SHAPE);
    }
}

namespace {

/* ple_conv at width 3 and dilation 2 (history 4) over two channels, f32 throughout so the
 * comparison against the definition is exact rather than a tolerance. */
struct PcK {
    static constexpr int64_t kN = 2, kWid = 3, kDil = 2, kHist = (kWid - 1) * kDil;
    T w{RAD_F32, {kN, kWid}};
    PcK() { w.f({ 0.5f, -0.25f, 1.0f, 0.125f, 0.75f, -0.5f }); }
};

/* A token's input row: a function of the token, so a history of tokens is a history of rows. */
float pc_x(int64_t tok, int64_t c) { return (float)((tok * 37 + c * 11) % 101) * 0.0625f - 3.0f; }

int pc_launch(const PcK& K, const std::vector<std::vector<int64_t>>& seqs, T& state,
              const std::vector<int64_t>& slots, const std::vector<int64_t>& hini,
              const std::vector<int64_t>* nacc, T& y) {
    std::vector<int64_t> cu{ 0 };
    std::vector<float> xv;
    for (const auto& s : seqs) {
        for (int64_t t : s)
            for (int64_t c = 0; c < PcK::kN; ++c) xv.push_back(pc_x(t, c));
        cu.push_back(cu.back() + (int64_t)s.size());
    }
    const int64_t M = cu.back(), S = (int64_t)seqs.size();
    T x(RAD_F32, {M, PcK::kN}); x.f(xv);
    T tc(RAD_I32, {S + 1}); tc.n(cu);
    T ci(RAD_I32, {S}); ci.n(slots);
    T hi(RAD_I32, {S}); hi.n(hini);
    T na(RAD_I32, {S});
    if (nacc) na.n(*nacc);
    A a; a.t(x).t(K.w).t(state).t(tc).tnull().t(ci).t(hi);
    if (nacc) a.t(na); else a.tnull();
    a.t(y).i("M", M).i("n", PcK::kN).i("width", PcK::kWid).i("dilation", PcK::kDil)
     .s("dtype", "f32");
    return run("ple_conv", a);
}

std::vector<float> pc_fresh(const PcK& K, const std::vector<int64_t>& hist) {
    const int64_t L = (int64_t)hist.size();
    T st(RAD_F32, {1, PcK::kN, PcK::kHist});
    T y(RAD_F32, {L, PcK::kN});
    std::vector<float> row((size_t)PcK::kN, NAN);
    if (pc_launch(K, { hist }, st, { 0 }, { 0 }, nullptr, y) != RAD_OK) return row;
    for (int64_t c = 0; c < PcK::kN; ++c) row[(size_t)c] = y.at((L - 1) * PcK::kN + c);
    return row;
}

std::vector<float> pc_row(const T& y, int64_t r) {
    std::vector<float> row((size_t)PcK::kN);
    for (int64_t c = 0; c < PcK::kN; ++c) row[(size_t)c] = y.at(r * PcK::kN + c);
    return row;
}

}  /* namespace */

TEST(ple_conv_window_follows_the_committed_history) {
    const PcK K;
    const int64_t W = PcK::kHist + kNspec;      /* (width-1)*dilation + n_spec */
    T st(RAD_F32, {1, PcK::kN, W});
    st.f(std::vector<float>((size_t)(PcK::kN * W), 9.0f));

    uint64_t lcg = 0xC0FFEEull;
    auto draw = [&]() {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        return (int64_t)((lcg >> 33) % 1000);
    };

    std::vector<int64_t> committed, wrong;
    int64_t nacc_next = 1;
    bool cold = true, after_partial = false;
    for (const ChainStep& cs : kChain) {
        std::vector<int64_t> tok;
        for (int i = 0; i < cs.n; ++i) tok.push_back(draw());

        T y(RAD_F32, {cs.n, PcK::kN});
        const std::vector<int64_t> na{ nacc_next };
        CHECK_OK(pc_launch(K, { tok }, st, { 0 }, { cold ? 0 : 1 }, cs.prefill ? nullptr : &na, y));

        for (int t = 0; t < cs.n; ++t) {
            std::vector<int64_t> h = committed;
            h.insert(h.end(), tok.begin(), tok.begin() + t + 1);
            CHECK(pc_row(y, t) == pc_fresh(K, h));
        }
        if (after_partial) {
            std::vector<int64_t> h = wrong;
            h.push_back(tok[0]);
            CHECK(pc_row(y, 0) != pc_fresh(K, h));
        }

        const int kmax = cs.prefill ? 1 : cs.n;
        for (int kk = 1; kk <= kmax; ++kk) {
            std::vector<int64_t> h = committed;
            h.insert(h.end(), tok.begin(), tok.begin() + (cs.prefill ? cs.n : kk));
            const std::vector<int64_t> want = last_n<int64_t>(h, PcK::kHist, -1);
            for (int64_t c = 0; c < PcK::kN; ++c)
                for (int64_t i = 0; i < PcK::kHist; ++i) {
                    const int64_t tk = want[(size_t)i];
                    CHECK_EQ(st.at(c * W + kk - 1 + i), tk < 0 ? 0.0f : pc_x(tk, c));
                }
        }

        committed.insert(committed.end(), tok.begin(), tok.begin() + cs.k);
        wrong.insert(wrong.end(), tok.begin(), tok.end());
        after_partial = !cs.prefill && cs.k < cs.n;
        if (!after_partial) wrong = committed;
        nacc_next = cs.prefill ? 1 : cs.k;
        cold = false;
    }

    /* Two sequences in one launch, swapped slots, different acceptances. */
    {
        T s2(RAD_F32, {2, PcK::kN, W});
        const std::vector<int64_t> A0{ 11, 12, 13, 14, 15 }, B0{ 21, 22 };
        T y1(RAD_F32, {7, PcK::kN});
        CHECK_OK(pc_launch(K, { A0, B0 }, s2, { 1, 0 }, { 0, 0 }, nullptr, y1));
        const std::vector<int64_t> A1{ 31, 32, 33, 34 }, B1{ 41, 42, 43, 44 };
        const std::vector<int64_t> ones{ 1, 1 };
        T y2(RAD_F32, {8, PcK::kN});
        CHECK_OK(pc_launch(K, { A1, B1 }, s2, { 1, 0 }, { 1, 1 }, &ones, y2));
        const std::vector<int64_t> kept{ 1, 3 };
        T y3(RAD_F32, {2, PcK::kN});
        CHECK_OK(pc_launch(K, { { 50 }, { 60 } }, s2, { 1, 0 }, { 1, 1 }, &kept, y3));
        CHECK(pc_row(y3, 0) == pc_fresh(K, { 11, 12, 13, 14, 15, 31, 50 }));
        CHECK(pc_row(y3, 1) == pc_fresh(K, { 21, 22, 41, 42, 43, 60 }));
    }

    /* Too shallow for the window a decode step of this length leaves: refused, not truncated. */
    {
        T s2(RAD_F32, {1, PcK::kN, W});
        T y(RAD_F32, {5, PcK::kN});
        const std::vector<int64_t> one{ 1 };
        CHECK_EQ(pc_launch(K, { { 1, 2, 3, 4, 5 } }, s2, { 0 }, { 1 }, &one, y), RAD_E_SHAPE);
    }
}

TEST(op_cast) {
    T x(RAD_F32, {4}); x.f({2.5f, -1.5f, 200.0f, 1.4f});
    T y(RAD_I8, {4});
    CHECK_OK(run("cast", A().t(x).t(y).i("M", 1).i("n", 4).s("from", "f32").s("to", "i8")));
    CHECK_EQ(y.iat(0), 2LL);      /* ties to even */
    CHECK_EQ(y.iat(1), -2LL);
    CHECK_EQ(y.iat(2), 127LL);    /* saturates rather than wrapping */
    CHECK_EQ(y.iat(3), 1LL);

    /* Integer to integer must not pass through f32: 2^25 + 1 is not representable there. */
    T big(RAD_I64, {1}); big.n({33554433});
    T out(RAD_I32, {1});
    CHECK_OK(run("cast", A().t(big).t(out).i("M", 1).i("n", 1).s("from", "i64").s("to", "i32")));
    CHECK_EQ(out.iat(0), 33554433LL);
}

TEST(op_softmax) {
    T x(RAD_F32, {1, 2}); x.f({0.0f, 0.69314718f});   /* ln 2 */
    T y(RAD_F32, {1, 2});
    A a; a.t(x).t(y).i("M", 1).i("n", 2).s("dtype", "f32");
    CHECK_OK(run("softmax", a));
    CHECK_NEAR(y.at(0), 1.0f / 3.0f, 1e-6);
    CHECK_NEAR(y.at(1), 2.0f / 3.0f, 1e-6);
}

/* ================================================================== quantisation */
/* The column quant_act_i8 stores at byte j of a row, as libr4d's quantiser computes it: the middle
 * two dwords of every sixteen-byte step exchanged. */
static int64_t step_src(int64_t j) {
    return (j & ~15LL) + 8 * ((j & 7) >> 2) + 4 * ((j & 15) >> 3) + (j & 3);
}

TEST(op_quant_act_i8) {
    /* Row 0 runs -1.75 .. 2 in quarters: amax 2, scale 2/127, codes round(x * 63.5) with ties to
     * even. Row 1 is zero: the scale floors at 1e-8 / 127 and every code is 0. */
    const int64_t n = 16;
    std::vector<float> xv((size_t)(2 * n), 0.0f);
    for (int64_t c = 0; c < n; ++c) xv[(size_t)c] = 0.25f * (float)(c - 7);
    T x(RAD_F32, {2, n}); x.f(xv);
    T q(RAD_I8, {2, n}), s(RAD_F32, {2, 1});
    /* `asum` at group 8: [2 groups][16 rows], rows 2..15 padding the kernel leaves alone. */
    T as(RAD_F32, {2, 16}); as.f(std::vector<float>(32, -1.0f));
    CHECK_OK(run("quant_act_i8", A().t(x).t(q).t(s).t(as).i("M", 2).i("n", n).i("group", 8)));
    CHECK_NEAR(s.at(0), 2.0f / 127.0f, 1e-9);
    CHECK_NEAR(s.at(1), 1e-8f / 127.0f, 1e-15);
    int64_t bad = 0, sum[2] = { 0, 0 };
    for (int64_t j = 0; j < n; ++j) {
        const int64_t want = (int64_t)std::nearbyintf(xv[(size_t)step_src(j)] * 63.5f);
        bad += q.iat(j) != want;
        bad += q.iat(n + j) != 0;
        sum[step_src(j) / 8] += want;
    }
    CHECK_EQ(bad, 0LL);
    CHECK_EQ(as.at(0), (float)sum[0]);
    CHECK_EQ(as.at(16), (float)sum[1]);
    CHECK_EQ(as.at(1), 0.0f);       /* row 1's sums */
    CHECK_EQ(as.at(2), -1.0f);      /* padding, not written */

    /* A row that is not whole sixteen-byte steps has no step order. */
    T x3(RAD_F32, {1, 8}), q3(RAD_I8, {1, 8}), s3(RAD_F32, {1, 1});
    CHECK_EQ(run("quant_act_i8", A().t(x3).t(q3).t(s3).i("M", 1).i("n", 8).i("group", 8)), RAD_E_SHAPE);
}

TEST(op_quant_act_i8g) {
    T x(RAD_F32, {1, 4}); x.f({1, -2, 0.5f, 2});
    T q(RAD_I8, {1, 4}), s(RAD_F32, {1, 1});
    CHECK_OK(run("quant_act_i8g", A().t(x).t(q).t(s).i("M", 1).i("n", 4).i("group", 4)));
    /* amax 2, so q = round(x * 63.5): 63.5 -> 64 (ties to even), -127, 31.75 -> 32, 127. */
    check_eq_i(q, {64LL, -127LL, 32LL, 127LL});
    CHECK_NEAR(s.at(0), 2.0f / 127.0f, 1e-9);

    /* Two groups of two, each with its own scale; an all-zero group gets scale 1. */
    T x2(RAD_F32, {1, 4}); x2.f({1, -2, 0, 0});
    T q2(RAD_I8, {1, 4}), s2(RAD_F32, {1, 2});
    CHECK_OK(run("quant_act_i8g", A().t(x2).t(q2).t(s2).i("M", 1).i("n", 4).i("group", 2)));
    CHECK_NEAR(s2.at(0), 2.0f / 127.0f, 1e-9);
    CHECK_EQ(s2.at(1), 1.0f);
    CHECK_EQ(q2.iat(0), 64LL);
    CHECK_EQ(q2.iat(3), 0LL);
}

TEST(op_had_quant_act_i8) {
    /* One rotation block of two: the butterfly is [a+b, a-b]. The row is padded to a whole step of
     * sixteen; the zeros rotate to zeros and the block's two codes stay at columns 0 and 1, which
     * the step order leaves in place. */
    T x(RAD_F32, {1, 16}); x.f({1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T q(RAD_I8, {1, 16}), s(RAD_F32, {1});
    A a; a.t(x).t(q).t(s).i("M", 1).i("n", 16).i("group", 2);
    CHECK_OK(run("had_quant_act_i8", a));
    /* rotated [4, -2], amax 4, q = round(v * 127/4) = [127, -63.5 -> -64] */
    CHECK_EQ(q.iat(0), 127LL);
    CHECK_EQ(q.iat(1), -64LL);
    /* the scale carries the 1/sqrt(group) the rotation left out */
    CHECK_NEAR(s.at(0), 4.0f / 127.0f / 1.41421356f, 1e-9);
}

/* The card's step order, by hand. x = e_4 rotated over one block of sixteen is v_i = (-1)^bit2(i):
 * -1 at columns 4..7 and 12..15, +1 elsewhere. amax 1, so the codes are +-127, and the step order
 * (i8_step_pos swaps bits 2 and 3) sends column 4 to byte 8 and 12 to byte 12: bytes 0..7 hold +127
 * and bytes 8..15 hold -127. Column order would put -127 at bytes 4..7 and 12..15. The scale is
 * 1/127 / sqrt(16). Also: a row that is not whole steps is refused. */
TEST(op_had_quant_act_i8_step_order) {
    T x(RAD_F32, {1, 16}); x.f({0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T q(RAD_I8, {1, 16}), s(RAD_F32, {1});
    CHECK_OK(run("had_quant_act_i8", A().t(x).t(q).t(s).i("M", 1).i("n", 16).i("group", 16)));
    for (int i = 0; i < 8; ++i) CHECK_EQ(q.iat(i), 127LL);
    for (int i = 8; i < 16; ++i) CHECK_EQ(q.iat(i), -127LL);
    CHECK_NEAR(s.at(0), 1.0f / 127.0f / 4.0f, 1e-9);

    T x8(RAD_F32, {1, 8}), q8(RAD_I8, {1, 8}), s8(RAD_F32, {1});
    CHECK_EQ(run("had_quant_act_i8", A().t(x8).t(q8).t(s8).i("M", 1).i("n", 8).i("group", 8)), RAD_E_SHAPE);
}

TEST(op_rmsnorm_had_quant_i8) {
    /* Operand 1 is the optional `residual`; absent here, exercised below. Padded to a step: the
     * sum of squares is 2 over sixteen, so the rms is sqrt(1/8); normed [s, s, 0...] with s =
     * sqrt(8); rotated [2s, 0]. */
    T x(RAD_F32, {1, 16}); x.f({1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T w(RAD_F32, {16});    w.f({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
    T q(RAD_I8, {1, 16}), s(RAD_F32, {1});
    A a; a.t(x).tnull().t(w).t(q).t(s).i("M", 1).i("n", 16).d("eps", 0).i("group", 2);
    CHECK_OK(run("rmsnorm_had_quant_i8", a));
    /* rotated [2*sqrt(8), 0], amax 2*sqrt(8) = 5.657 */
    CHECK_EQ(q.iat(0), 127LL);
    CHECK_EQ(q.iat(1), 0LL);
    CHECK_NEAR(s.at(0), 4.0f / 127.0f, 1e-6);
}

/* The fused_add_rms_norm form. The residual add happens first and is written back (which makes
 * `residual` inout and is what the next layer's shortcut reads), and `out_bf16` carries the
 * post-norm, pre-rotation tensor for a layer that also has a bf16 consumer of it. Padded to a
 * step as above: the residual sum is [2, 2, 0...], its sum of squares 8 over sixteen, so the
 * norm is sqrt(2) and the normed values are 2*sqrt(2). */
TEST(op_rmsnorm_had_quant_i8_residual) {
    T x(RAD_F32, {1, 16});   x.f({1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T res(RAD_F32, {1, 16}); res.f({1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T w(RAD_F32, {16});      w.f({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
    T q(RAD_I8, {1, 16}), s(RAD_F32, {1}), ob(RAD_F32, {1, 16});
    CHECK_OK(run("rmsnorm_had_quant_i8", A().t(x).t(res).t(w).t(q).t(s).t(ob).i("M", 1).i("n", 16).d("eps", 0).i("group", 2)));
    /* residual becomes [2, 2]; rms sqrt(2); normed [2 sqrt2, 2 sqrt2]; rotated [4 sqrt2, 0]. */
    CHECK_EQ(res.at(0), 2.0f);
    CHECK_EQ(res.at(1), 2.0f);
    CHECK_NEAR(ob.at(0), 2.0f * std::sqrt(2.0f), 1e-5);
    CHECK_NEAR(ob.at(1), 2.0f * std::sqrt(2.0f), 1e-5);
    CHECK_EQ(q.iat(0), 127LL);
    CHECK_EQ(q.iat(1), 0LL);
    CHECK_NEAR(s.at(0), 4.0f / 127.0f, 1e-6);
}

TEST(op_gated_had_quant_i8) {
    /* `b` absent is the packed form: `a` is [M, 2n], gate first half, up second. Padded to a step:
     * the gate is zero, so sigmoid(0)*[5,7] = [2.5, 3.5] in columns 0 and 1 and zeros after. */
    T gu(RAD_F32, {1, 32});
    gu.f({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          5, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T q(RAD_I8, {1, 16}), s(RAD_F32, {1});
    CHECK_OK(run("gated_had_quant_i8", A().t(gu).tnull().t(q).t(s).i("M", 1).i("n", 16).i("group", 2).s("act", "sigmoid")));
    /* rotated [6, -1]; amax 6 */
    CHECK_EQ(q.iat(0), 127LL);
    CHECK_EQ(q.iat(1), (long long)std::nearbyintf(-1.0f * 127.0f / 6.0f));
    CHECK_NEAR(s.at(0), 6.0f / 127.0f / 1.41421356f, 1e-9);

    /* The split form: the same numbers from two operands, with `mode` as libr4d's integer spelling
     * of the same activation. The two readings must agree, or the schema's union of them would
     * mean two different ops. */
    T ga(RAD_F32, {1, 16}); ga.f({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T up(RAD_F32, {1, 16}); up.f({5, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T q2(RAD_I8, {1, 16}), s2(RAD_F32, {1});
    CHECK_OK(run("gated_had_quant_i8", A().t(ga).t(up).t(q2).t(s2).i("M", 1).i("n", 16).i("group", 2).i("mode", 1)));
    CHECK_EQ(q2.iat(0), 127LL);
    CHECK_EQ(q2.iat(1), (long long)std::nearbyintf(-1.0f * 127.0f / 6.0f));
    CHECK_NEAR(s2.at(0), 6.0f / 127.0f / 1.41421356f, 1e-9);
}

TEST(op_gated_had_quant_i8_situ) {
    /* One live element, so the rotation is the identity: the code is the sign and the scale is
     * |v|/127, with v = gcap tanh(g/gcap) sigmoid(g) ucap tanh(u/ucap) at gate 1, up 2, caps 4 and
     * 25. The other fifteen are zero in gate and up, so they contribute zero to the row. */
    T gu(RAD_F32, {1, 32});
    gu.f({1.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          2.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    T q(RAD_I8, {1, 16}), s(RAD_F32, {1});
    CHECK_OK(run("gated_had_quant_i8", A().t(gu).tnull().t(q).t(s).i("M", 1).i("n", 16).i("group", 1).s("act", "situ")
          .d("gate_cap", 4.0).d("up_cap", 25.0)));
    const double sig = 1.0 / (1.0 + std::exp(-1.0));
    const double v = 4.0 * std::tanh(1.0 / 4.0) * sig * 25.0 * std::tanh(2.0 / 25.0);
    CHECK_EQ(q.iat(0), 127LL);
    CHECK_NEAR(s.at(0), v / 127.0, 1e-6);
}

TEST(op_dequant) {
    T q(RAD_I8, {1, 4}); q.n({1, 2, 3, 4});
    T s(RAD_F32, {1, 2}); s.f({0.5f, 2.0f});
    T y(RAD_F32, {1, 4});
    CHECK_OK(run("dequant", A().t(q).t(s).t(y).i("M", 1).i("n", 4).i("group", 2).s("dtype", "i8")));
    CHECK_EQ(y.at(0), 0.5f);
    CHECK_EQ(y.at(1), 1.0f);
    CHECK_EQ(y.at(2), 6.0f);
    CHECK_EQ(y.at(3), 8.0f);
}

/* ================================================================== gemm */
TEST(op_gemm_nt) {
    /* 2x3 times a transposed 4x3, checkable by hand. */
    T a_(RAD_F32, {2, 3}); a_.f({1, 2, 3, 4, 5, 6});
    T b_(RAD_F32, {4, 3}); b_.f({1, 0, 0,  0, 1, 0,  0, 0, 1,  1, 1, 1});
    T y(RAD_F32, {2, 4});
    A a; a.t(a_).t(b_).t(y).i("M", 2).i("N", 4).i("K", 3).s("dtype", "f32");
    CHECK_OK(run("gemm_nt", a));
    CHECK_EQ(y.at(0), 1.0f); CHECK_EQ(y.at(1), 2.0f);
    CHECK_EQ(y.at(2), 3.0f); CHECK_EQ(y.at(3), 6.0f);
    CHECK_EQ(y.at(4), 4.0f); CHECK_EQ(y.at(5), 5.0f);
    CHECK_EQ(y.at(6), 6.0f); CHECK_EQ(y.at(7), 15.0f);

    T bias(RAD_F32, {4}); bias.f({1, 2, 3, 4});
    T y2(RAD_F32, {2, 4});
    CHECK_OK(run("gemm_nt_bias", A().t(a_).t(b_).t(bias).tnull().t(y2).i("M", 2).i("N", 4).i("K", 3).s("dtype", "f32")));
    CHECK_EQ(y2.at(0), 2.0f);
    CHECK_EQ(y2.at(7), 19.0f);

    /* The same GEMM in bf16: every value here is exact in bf16, so the answer is exact and the
     * bf16 path is checked by equality, not tolerance. */
    T ab(RAD_BF16, {2, 3}); ab.f({1, 2, 3, 4, 5, 6});
    T bb(RAD_BF16, {4, 3}); bb.f({1, 0, 0,  0, 1, 0,  0, 0, 1,  1, 1, 1});
    T yb(RAD_BF16, {2, 4});
    CHECK_OK(run("gemm_nt", A().t(ab).t(bb).t(yb).i("M", 2).i("N", 4).i("K", 3).s("dtype", "bf16")));
    CHECK_EQ(yb.at(3), 6.0f);
    CHECK_EQ(yb.at(7), 15.0f);
}

/* Runtime LoRA, by hand. Every value is exact in its dtype, so the answers are equalities. Which
 * rows are touched is under test as much as what lands in them: a row whose slot is -1 or S is a
 * base row, its `t` row keeps the sentinel shrink found there and its `y` row keeps its bits, a -0
 * included (which `y + 0` would turn into +0). */
TEST(op_lora_shrink) {
    /* `a` is a column slice: columns 1..4 of a [3, 6] buffer, row stride 6. */
    T aw(RAD_BF16, {3, 6});
    aw.f({9, 1, 2, 3, 4, 9,   9, 5, 6, 7, 8, 9,   9, 1, 1, 1, 1, 9});
    T a_ = aw;                                   /* the slice shares aw's bytes */
    a_.t.data = (uint16_t*)aw.mem.data() + 1;
    a_.t.shape[1] = 4;
    T sl(RAD_I32, {3}); sl.n({1, -1, 0});
    T la(RAD_BF16, {2, 2, 4});
    la.f({1, 0, 0, 0,   0, 1, 0, 0,               /* slot 0: j0, j1 */
          1, 1, 1, 1,   1, -1, 0, 0.5f});         /* slot 1 */
    T t(RAD_F32, {3, 2}); t.f({99, 99, 99, 99, 99, 99});
    A a; a.t(a_).tnull().t(sl).t(la).t(t)
          .i("M", 3).i("K", 4).i("R", 2).i("S", 2).i("group", 0).s("dtype", "bf16");
    CHECK_OK(run("lora_shrink", a));
    CHECK_EQ(t.at(0), 10.0f);                    /* 1+2+3+4 */
    CHECK_EQ(t.at(1), 1.0f);                     /* 1-2+0+4*0.5 */
    CHECK_EQ(t.at(2), 99.0f);                    /* base row: not written */
    CHECK_EQ(t.at(3), 99.0f);
    CHECK_EQ(t.at(4), 1.0f);                     /* slot 0 picks a[2][0], a[2][1] */
    CHECK_EQ(t.at(5), 1.0f);

    /* An E4M3 activation with an f32 scale every two columns: x = code * its group's scale. */
    T q(RAD_F8E4M3, {1, 4}); q.f({1, 2, 0.5f, -1});
    T qs(RAD_F32, {1, 2});   qs.f({2.0f, 0.25f});
    T sq(RAD_I32, {1});      sq.n({0});
    T lq(RAD_BF16, {1, 1, 4}); lq.f({1, 1, 1, 1});
    T tq(RAD_F32, {1, 1});
    CHECK_OK(run("lora_shrink", A().t(q).t(qs).t(sq).t(lq).t(tq)
          .i("M", 1).i("K", 4).i("R", 1).i("S", 1).i("group", 2).s("dtype", "fp8_e4m3")));
    CHECK_EQ(tq.at(0), 5.875f);                  /* 2 + 4 + 0.125 - 0.25 */

    /* A code with no scale has no value: refused, never read as scale one. */
    CHECK_EQ(run("lora_shrink", A().t(q).tnull().t(sq).t(lq).t(tq)
          .i("M", 1).i("K", 4).i("R", 1).i("S", 1).i("group", 0).s("dtype", "fp8_e4m3")), RAD_E_INVAL);
    /* A `group` the stream does not state is a caller describing other bytes. */
    CHECK_EQ(run("lora_shrink", A().t(q).t(qs).t(sq).t(lq).t(tq)
          .i("M", 1).i("K", 4).i("R", 1).i("S", 1).i("group", 4).s("dtype", "fp8_e4m3")), RAD_E_SHAPE);
}

TEST(op_lora_expand) {
    T t(RAD_F32, {4, 2}); t.f({10, 1,   5, 5,   1, 1,   7, 7});
    T sl(RAD_I32, {4});   sl.n({1, -1, 0, 2});   /* 2 == S: a base row like -1 */
    T lb(RAD_BF16, {2, 3, 2});
    lb.f({1, 0,   0, 1,   1, 1,                   /* slot 0: n0, n1, n2 */
          2, 0,   0, 0.5f, 1, -1});               /* slot 1 */
    T sc(RAD_F32, {2, 3}); sc.f({1, 1, 1,   0.5f, 2, 1});
    /* `y` is a column slice too: columns 0..2 of a [4, 5] buffer. */
    T yw(RAD_BF16, {4, 5});
    yw.f({1, 1, 1, 9, 9,   -0.0f, 3, 7, 9, 9,   0, 0, 0, 9, 9,   -0.0f, -0.0f, 5, 9, 9});
    T y = yw;
    y.t.shape[1] = 3;
    A a; a.t(t).t(sl).t(lb).t(sc).t(y).i("M", 4).i("N", 3).i("R", 2).i("S", 2).s("dtype", "bf16");
    CHECK_OK(run("lora_expand", a));
    const uint16_t* yr = (const uint16_t*)yw.mem.data();
    CHECK_EQ(yw.at(0), 11.0f);                   /* 1 + 0.5 * (10*2 + 1*0) */
    CHECK_EQ(yw.at(1), 2.0f);                    /* 1 + 2 * (1*0.5) */
    CHECK_EQ(yw.at(2), 10.0f);                   /* 1 + 1 * (10 - 1) */
    CHECK_EQ((long long)yr[5], 0x8000LL);        /* base row: -0 keeps its sign bit */
    CHECK_EQ(yw.at(6), 3.0f);
    CHECK_EQ(yw.at(7), 7.0f);
    CHECK_EQ(yw.at(10), 1.0f);                   /* slot 0 over t[2] = (1, 1) */
    CHECK_EQ(yw.at(11), 1.0f);
    CHECK_EQ(yw.at(12), 2.0f);
    CHECK_EQ((long long)yr[15], 0x8000LL);       /* slot S: a base row */
    CHECK_EQ((long long)yr[16], 0x8000LL);
    CHECK_EQ(yw.at(17), 5.0f);
    for (int r = 0; r < 4; ++r) {                /* the slice's neighbours are not touched */
        CHECK_EQ(yw.at(r * 5 + 3), 9.0f);
        CHECK_EQ(yw.at(r * 5 + 4), 9.0f);
    }
}

TEST(op_gemm_nt_q) {
    /* int8 x int8 with a per-row activation scale and a per-row weight scale. */
    T a_(RAD_I8, {2, 2}); a_.n({1, 2, 3, 4});
    T as(RAD_F32, {2});   as.f({0.5f, 1.0f});
    T b_(RAD_I8, {2, 2}); b_.n({1, 1, 2, 0});
    T bs(RAD_F32, {2});   bs.f({2.0f, 1.0f});
    T y(RAD_F32, {2, 2});
    A a; a.t(a_).t(as).t(b_).t(bs).t(y)
          .i("M", 2).i("N", 2).i("K", 2).i("group", 2).s("dtype", "i8a8");
    CHECK_OK(run("gemm_nt_q", a));
    CHECK_EQ(y.at(0), 3.0f);    /* (1*1 + 2*1) * 0.5 * 2 */
    CHECK_EQ(y.at(1), 1.0f);    /* (1*2 + 2*0) * 0.5 * 1 */
    CHECK_EQ(y.at(2), 14.0f);   /* (3*1 + 4*1) * 1.0 * 2 */
    CHECK_EQ(y.at(3), 6.0f);    /* (3*2 + 4*0) * 1.0 * 1 */

    /* A 4-bit weight in the packed layout ref_common.h documents: element 2i in the low nibble,
     * value = (code ^ 8) - 8. Row 0 is byte 0x21 -> codes 1, 2 -> values 1, 2; row 1 is 0x0f ->
     * codes 0xf, 0x0 -> values -1, 0. At w4a8 the activation is quant_act_i8's, sixteen columns a
     * step; only columns 0 and 1 are non-zero, which the step order leaves in place. */
    std::vector<int64_t> a16(32, 0);
    a16[0] = 1; a16[1] = 2; a16[16] = 3; a16[17] = 4;
    T a4(RAD_I8, {2, 16}); a4.n(a16);
    std::vector<uint8_t> w16(16, 0);
    w16[0] = 0x21; w16[8] = 0x0f;
    T bw(RAD_I4, {2, 16}); bw.raw(w16);
    T bws(RAD_F32, {2});  bws.f({1.0f, 1.0f});
    T y2(RAD_F32, {2, 2});
    CHECK_OK(run("gemm_nt_q", A().t(a4).t(as).t(bw).t(bws).t(y2)
          .i("M", 2).i("N", 2).i("K", 16).i("group", 16).s("dtype", "w4a8")));
    CHECK_EQ(y2.at(0), 2.5f);   /* (1*1 + 2*2) * 0.5 */
    CHECK_EQ(y2.at(1), -0.5f);  /* (1*-1 + 2*0) * 0.5 */
    CHECK_EQ(y2.at(2), 11.0f);  /* (3*1 + 4*2) * 1.0 */
    CHECK_EQ(y2.at(3), -3.0f);

    /* mxfp4: e2m1 elements with an e8m0 block exponent. Codes 0x2 (+1) and 0x4 (+2); the byte is
     * 0x42 and the shared exponent 128 doubles both. */
    T bm(RAD_FP4E2M1, {1, 2}); bm.raw({0x42});
    T bms(RAD_U8, {1});      bms.n({128});
    T y3(RAD_F32, {2, 1});
    CHECK_OK(run("gemm_nt_q", A().t(a_).t(as).t(bm).t(bms).t(y3)
          .i("M", 2).i("N", 1).i("K", 2).i("group", 2).s("dtype", "mxfp4a8")));
    CHECK_EQ(y3.at(0), (1 * 2.0f + 2 * 4.0f) * 0.5f);
    CHECK_EQ(y3.at(1), (3 * 2.0f + 4 * 4.0f) * 1.0f);
}

/* quant_act_i8 into gemm_nt_q at w8a8, the pair a w8a8 linear issues: the GEMM must read the codes
 * back out of the step order. Integer sums are exact in f32, so only the two scale products
 * round. */
TEST(op_gemm_nt_q_reads_quant_act_i8s_step_order) {
    const int64_t M = 3, N = 5, K = 32;
    uint32_t rng = 11;
    auto nxt = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 9; };
    std::vector<float> xv((size_t)(M * K));
    for (auto& v : xv) v = 0.01f * (float)((int)(nxt() % 401) - 200);
    T x(RAD_F32, {M, K}); x.f(xv);
    T q(RAD_I8, {M, K}), s(RAD_F32, {M, 1});
    A a; a.t(x).t(q).t(s).tnull().i("M", M).i("n", K).i("group", K);
    CHECK_OK(run("quant_act_i8", a));

    std::vector<int64_t> wv((size_t)(N * K));
    for (auto& v : wv) v = (int64_t)(nxt() % 255) - 127;
    T w(RAD_I8, {N, K}); w.n(wv);
    T ws(RAD_F32, {N}); ws.f({ 0.5f, 0.25f, 1.0f, 2.0f, 0.125f });
    T y(RAD_F32, {M, N});
    CHECK_OK(run("gemm_nt_q", A().t(q).t(s).t(w).t(ws).t(y)
          .i("M", M).i("N", N).i("K", K).i("group", K).s("dtype", "w8a8")));

    int64_t bad = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            int64_t acc = 0;
            for (int64_t k = 0; k < K; ++k)
                acc += q.iat(m * K + step_src(k)) * wv[(size_t)(n * K + k)];
            const float want = (float)acc * s.at(m) * ws.at(n);
            bad += std::fabs(y.at(m * N + n) - want) > 1e-6f * std::fabs(want) + 1e-6f;
        }
    CHECK_EQ(bad, 0LL);
}

/* A weight whose row parts meet their own copy of the activation: parts = 2 rows [0, 16) and
 * [16, 32) over K = 128, the copies side by side in one row of `a`. The parted product must equal
 * each part's rows against its own copy, computed here as two plain calls. */
TEST(op_gemm_nt_q_parts_read_their_own_activation_copy) {
    const int64_t M = 3, N = 32, K = 128, P = 2;
    uint32_t rng = 7;
    auto nxt = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 9; };
    T a2(RAD_F8E4M3, {M, P * K});
    std::vector<float> av((size_t)(M * P * K));
    for (auto& v : av) v = (float)((int)(nxt() % 15) - 7) * 0.25f;
    a2.f(av);
    T as2(RAD_F32, {M, P});
    std::vector<float> asv((size_t)(M * P));
    for (auto& v : asv) v = 0.01f * (float)(1 + nxt() % 9);
    as2.f(asv);
    T b_(RAD_FP4E2M1, {N, K});
    for (int64_t i = 0; i < N * K / 2; ++i) b_.mem[(size_t)i] = (uint8_t)nxt();
    T bs(RAD_U8, {N, K / 32});
    for (int64_t i = 0; i < N * K / 32; ++i) bs.mem[(size_t)i] = (uint8_t)(124 + nxt() % 5);

    T y(RAD_BF16, {M, N});
    A a; a.t(a2).t(as2).t(b_).t(bs).t(y).tnull().tnull()
          .i("M", M).i("N", N).i("K", K).i("group", 32).s("dtype", "mxfp4a8").i("pb1", 16);
    CHECK_OK(run("gemm_nt_q", a));

    for (int64_t p = 0; p < P; ++p) {
        T ap(RAD_F8E4M3, {M, K}), asp(RAD_F32, {M, 1});
        std::vector<float> v1((size_t)(M * K)), v2((size_t)M);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t k = 0; k < K; ++k) v1[(size_t)(m * K + k)] = av[(size_t)(m * P * K + p * K + k)];
            v2[(size_t)m] = asv[(size_t)(m * P + p)];
        }
        ap.f(v1);
        asp.f(v2);
        T bp(RAD_FP4E2M1, {N / P, K}), bsp(RAD_U8, {N / P, K / 32});
        std::memcpy(bp.mem.data(), b_.mem.data() + p * (N / P) * K / 2, (size_t)((N / P) * K / 2));
        std::memcpy(bsp.mem.data(), bs.mem.data() + p * (N / P) * K / 32, (size_t)((N / P) * K / 32));
        T yp(RAD_BF16, {M, N / P});
        CHECK_OK(run("gemm_nt_q", A().t(ap).t(asp).t(bp).t(bsp).t(yp).tnull().tnull()
              .i("M", M).i("N", N / P).i("K", K).i("group", 32).s("dtype", "mxfp4a8")));
        int bad = 0;
        for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N / P; ++n)
                if (y.at(m * N + p * (N / P) + n) != yp.at(m * (N / P) + n)) ++bad;
        CHECK_EQ(bad, 0);
    }
}

/* A block grid whose last block is partial, on both axes. K = 300 at 128 is scales over 128, 128
 * and 44 columns; N = 129 is two row blocks (the second of one row), N = 300 three. With every
 * code 1, output n is the sum over column groups of width times scale[n / 128][g]. The block is
 * not extent / block count (100 at 300), and a scale stream with fewer rows than the operand is
 * still a block grid, not a per-row stream to read past. Checked with and without `group`. */
TEST(op_gemm_nt_q_partial_block_grid) {
    const int64_t K = 300, G = 128, gk = 3;
    const int64_t width[3] = { 128, 128, 44 };
    for (int64_t N : { 129, 300 }) {
        const int64_t gn = (N + G - 1) / G;
        T a_(RAD_F32, {1, K}); a_.f(std::vector<float>((size_t)K, 1.0f));
        T b_(RAD_F32, {N, K}); b_.f(std::vector<float>((size_t)(N * K), 1.0f));
        std::vector<float> sv;
        for (int64_t r = 0; r < gn; ++r)
            for (int64_t g = 0; g < gk; ++g) sv.push_back((float)(1 + 10 * r + g));
        T bs(RAD_F32, {gn, gk}); bs.f(sv);
        for (int with_group = 0; with_group < 2; ++with_group) {
            T y(RAD_F32, {1, N});
            A a; a.t(a_).tnull().t(b_).t(bs).t(y).i("M", 1).i("N", N).i("K", K).s("dtype", "f32");
            if (with_group) a.i("group", G);
            CHECK_OK(run("gemm_nt_q", a));
            for (int64_t n = 0; n < N; ++n) {
                float want = 0.0f;
                for (int64_t g = 0; g < gk; ++g)
                    want += (float)width[g] * sv[(size_t)((n / G) * gk + g)];
                CHECK_EQ(y.at(n), want);
            }
        }
    }
}

/* ================================================================== the fp8 fused quantisers */

/* gemm_nt_q_gated against the pair it replaces (gemm_nt_q then gated_quant_fp8), which libref and
 * libr4d both claim it is byte-identical to. The paths meet only at `quant_dot` (the pair through
 * the compile-time-dispatched gemm_quant, the fold through runtime-dispatched quant_dot), so
 * agreement is evidence. The per-op oracle cannot make this comparison, since the container stores
 * an fp8a8 weight in libr4d's WMMA fragment order; here both sides are row-major. Shapes are the
 * smallest the fold admits (a 128-column scale group, a 128x128 weight-scale block). */
TEST(op_gemm_nt_q_gated_is_the_pair) {
    const int64_t M = 3, K = 256, nout = 256, N = 2 * nout;
    const int64_t kb = K / 128, nb = N / 128, ng = nout / 128;

    /* One stream for both planes: a shared generator keeps the weight and activation uncorrelated,
     * which a per-tensor pattern does not. */
    uint32_t rs = 0x9e3779b9u;
    auto rnd = [&]() {
        rs = rs * 1664525u + 1013904223u;
        return (float)((int32_t)((rs >> 13) & 0xffu) - 128) / 64.0f;
    };

    T a_(RAD_F8E4M3, {M, K});
    for (int64_t i = 0; i < M * K; ++i) st_dt(RAD_F8E4M3, a_.t.data, i, rnd() * 2.0f);
    T b_(RAD_F8E4M3, {N, K});
    for (int64_t i = 0; i < N * K; ++i) st_dt(RAD_F8E4M3, b_.t.data, i, rnd());
    T as(RAD_F32, {M, kb});
    for (int64_t i = 0; i < M * kb; ++i) st_dt(RAD_F32, as.t.data, i, 0.5f + 0.25f * (float)i);
    T bs(RAD_BF16, {nb, kb});
    for (int64_t i = 0; i < nb * kb; ++i) st_dt(RAD_BF16, bs.t.data, i, 0.75f + 0.125f * (float)i);

    /* The fold: no [M, N] plane is ever written. */
    T q1(RAD_F8E4M3, {M, nout}), s1(RAD_F32, {M, ng}), y1(RAD_BF16, {M, nout});
    CHECK_OK(run("gemm_nt_q_gated", A().t(a_).t(as).t(b_).t(bs).t(q1).t(s1).t(y1)
          .i("M", M).i("N", N).i("K", K).i("group", 128)
          .s("dtype", "fp8a8").s("act", "silu")));

    /* The pair, over the plane the fold does not write. `N` is the weight's rows on the GEMM and
     * `n` is half of it on the quantiser, the parameter a caller coming from gemm_nt_q gets wrong;
     * r4d_fuse.cpp's decomposition of this op names it for the same reason. */
    T y(RAD_BF16, {M, N});
    CHECK_OK(run("gemm_nt_q", A().t(a_).t(as).t(b_).t(bs).t(y)
          .i("M", M).i("N", N).i("K", K).i("group", 128).s("dtype", "fp8a8")));

    T q2(RAD_F8E4M3, {M, nout}), s2(RAD_F32, {M, ng}), y2(RAD_BF16, {M, nout});
    CHECK_OK(run("gated_quant_fp8", A().t(y).t(q2).t(s2).t(y2)
          .i("M", M).i("n", nout).i("group", 128).s("dtype", "bf16").s("act", "silu")));

    /* Two planes of zeros would agree, so the operands are asserted live first: an all-zero group
     * takes scale 1 and codes 0 by fp8_row's rule, which is what an unwritten output looks like. */
    int64_t nz = 0;
    for (int64_t i = 0; i < M * nout; ++i) if (q1.mem[(size_t)i]) ++nz;
    REQUIRE(nz > M * nout / 2);

    int64_t bad_q = 0, bad_s = 0, bad_y = 0;
    for (int64_t i = 0; i < M * nout; ++i) {
        if (q1.mem[(size_t)i] != q2.mem[(size_t)i]) ++bad_q;
        if (y1.mem[(size_t)(2 * i)]     != y2.mem[(size_t)(2 * i)] ||
            y1.mem[(size_t)(2 * i + 1)] != y2.mem[(size_t)(2 * i + 1)]) ++bad_y;
    }
    for (int64_t i = 0; i < M * ng; ++i) if (s1.at(i) != s2.at(i)) ++bad_s;
    CHECK_EQ(bad_q, (int64_t)0);
    CHECK_EQ(bad_s, (int64_t)0);
    CHECK_EQ(bad_y, (int64_t)0);

    /* The gate half is the first n weight rows and the up half the second, so swapping them gives a
     * different answer; without this the case would pass on an implementation reading either. */
    T q3(RAD_F8E4M3, {M, nout}), s3(RAD_F32, {M, ng});
    T yswap(RAD_BF16, {M, N});
    for (int64_t m = 0; m < M; ++m)
        for (int64_t i = 0; i < nout; ++i) {
            yswap.mem[(size_t)((m * N + i) * 2)]          = y.mem[(size_t)((m * N + nout + i) * 2)];
            yswap.mem[(size_t)((m * N + i) * 2 + 1)]      = y.mem[(size_t)((m * N + nout + i) * 2 + 1)];
            yswap.mem[(size_t)((m * N + nout + i) * 2)]   = y.mem[(size_t)((m * N + i) * 2)];
            yswap.mem[(size_t)((m * N + nout + i) * 2 + 1)] = y.mem[(size_t)((m * N + i) * 2 + 1)];
        }
    CHECK_OK(run("gated_quant_fp8", A().t(yswap).t(q3).t(s3)
          .i("M", M).i("n", nout).i("group", 128).s("dtype", "bf16").s("act", "silu")));
    int64_t differs = 0;
    for (int64_t i = 0; i < M * nout; ++i) if (q1.mem[(size_t)i] != q3.mem[(size_t)i]) ++differs;
    CHECK(differs > M * nout / 4);
}

TEST(op_gemm_nt_q_quant_fp8_is_the_pair) {
    const int64_t M = 3, K = 256, N = 128;
    const int64_t kb = K / 128, ng = N / 32;

    uint32_t rs = 0x517cc1b7u;
    auto rnd_i8 = [&]() -> int8_t {
        rs = rs * 1664525u + 1013904223u;
        return (int8_t)((int32_t)((rs >> 16) & 0xffu) - 128);
    };

    T a_(RAD_I8, {M, K});
    for (int64_t i = 0; i < M * K; ++i) ((int8_t*)a_.t.data)[i] = rnd_i8();
    T b_(RAD_I8, {N, K});
    for (int64_t i = 0; i < N * K; ++i) ((int8_t*)b_.t.data)[i] = rnd_i8();
    T as(RAD_F32, {M, kb});
    for (int64_t i = 0; i < M * kb; ++i) st_dt(RAD_F32, as.t.data, i, 0.02f + 0.01f * (float)i);
    T bs(RAD_BF16, {N, kb});
    for (int64_t i = 0; i < N * kb; ++i) st_dt(RAD_BF16, bs.t.data, i, 0.03f + 0.005f * (float)(i % 17));

    for (int ue : { 0, 1 }) {
        T q1(RAD_F8E4M3, {M, N}), s1(RAD_F32, {M, ng}), y1(RAD_BF16, {M, N});
        CHECK_OK(run("gemm_nt_q_quant_fp8", A().t(a_).t(as).t(b_).t(bs).t(q1).t(s1).t(y1)
              .i("M", M).i("N", N).i("K", K).i("group", 128).i("out_group", 32)
              .i("ue8m0", ue).s("dtype", "i8a8h")));

        T y2(RAD_BF16, {M, N});
        CHECK_OK(run("gemm_nt_q", A().t(a_).t(as).t(b_).t(bs).t(y2)
              .i("M", M).i("N", N).i("K", K).i("group", 128).s("dtype", "i8a8h")));

        T q2(RAD_F8E4M3, {M, N}), s2(RAD_F32, {M, ng});
        CHECK_OK(run("quant_act_fp8", A().t(y2).t(q2).t(s2)
              .i("M", M).i("n", N).i("group", 32).i("ue8m0", ue).s("dtype", "bf16")));

        int64_t bad_q = 0, bad_s = 0, bad_y = 0;
        for (int64_t i = 0; i < M * N; ++i) {
            if (q1.mem[(size_t)i] != q2.mem[(size_t)i]) ++bad_q;
            if (y1.mem[(size_t)(2 * i)]     != y2.mem[(size_t)(2 * i)] ||
                y1.mem[(size_t)(2 * i + 1)] != y2.mem[(size_t)(2 * i + 1)]) ++bad_y;
        }
        for (int64_t i = 0; i < M * ng; ++i) if (s1.at(i) != s2.at(i)) ++bad_s;
        CHECK_EQ(bad_q, (int64_t)0);
        CHECK_EQ(bad_s, (int64_t)0);
        CHECK_EQ(bad_y, (int64_t)0);
    }
}

TEST(op_gemm_nt_q_relu2_had_i8g_is_the_pair) {
    const int64_t M = 3, K = 256, N = 256;
    const int64_t kb = K / 128, ng = N / 128;

    uint32_t rs = 0x243f6a88u;
    auto rnd_i8 = [&]() -> int8_t {
        rs = rs * 1664525u + 1013904223u;
        return (int8_t)((int32_t)((rs >> 16) & 0xffu) - 128);
    };

    T a_(RAD_I8, {M, K});
    for (int64_t i = 0; i < M * K; ++i) ((int8_t*)a_.t.data)[i] = rnd_i8();
    T b_(RAD_I8, {N, K});
    for (int64_t i = 0; i < N * K; ++i) ((int8_t*)b_.t.data)[i] = rnd_i8();
    T as(RAD_F32, {M, kb});
    for (int64_t i = 0; i < M * kb; ++i) st_dt(RAD_F32, as.t.data, i, 0.02f + 0.01f * (float)i);
    T bs(RAD_BF16, {N, kb});
    for (int64_t i = 0; i < N * kb; ++i) st_dt(RAD_BF16, bs.t.data, i, 0.03f + 0.005f * (float)(i % 13));

    for (int rd : { 0, 1 }) {
        T q1(RAD_I8, {M, N}), s1(RAD_F32, {M, ng}), y1(RAD_BF16, {M, N});
        CHECK_OK(run("gemm_nt_q_relu2_had_i8g", A().t(a_).t(as).t(b_).t(bs).t(q1).t(s1).t(y1)
              .i("M", M).i("N", N).i("K", K).i("group", 128)
              .d("limit", 16.0).i("round", rd).s("dtype", "i8a8h")));

        T ym(RAD_BF16, {M, N});
        CHECK_OK(run("gemm_nt_q", A().t(a_).t(as).t(b_).t(bs).t(ym)
              .i("M", M).i("N", N).i("K", K).i("group", 128).s("dtype", "i8a8h")));

        T q2(RAD_I8, {M, N}), s2(RAD_F32, {M, ng}), y2(RAD_BF16, {M, N});
        CHECK_OK(run("relu2_clamped_had_quant_i8g", A().t(ym).t(q2).t(s2).t(y2)
              .i("M", M).i("n", N).d("limit", 16.0).i("round", rd)
              .i("group", 128).s("dtype", "bf16")));

        int64_t bad_q = 0, bad_s = 0, bad_y = 0;
        for (int64_t i = 0; i < M * N; ++i) {
            if (q1.mem[(size_t)i] != q2.mem[(size_t)i]) ++bad_q;
            if (y1.mem[(size_t)(2 * i)]     != y2.mem[(size_t)(2 * i)] ||
                y1.mem[(size_t)(2 * i + 1)] != y2.mem[(size_t)(2 * i + 1)]) ++bad_y;
        }
        for (int64_t i = 0; i < M * ng; ++i) if (s1.at(i) != s2.at(i)) ++bad_s;
        CHECK_EQ(bad_q, (int64_t)0);
        CHECK_EQ(bad_s, (int64_t)0);
        CHECK_EQ(bad_y, (int64_t)0);
    }
}

/* gated_quant_fp8 into an int8 `q` (a shared expert's gate in front of its int8 down projection,
 * ActQ::q8_fed) writes quant_act_i8g's codes over the bf16 product, as libr4d's kernel does:
 * scale amax / 127 per group, not E4M3's amax / 448 saturated into int8. Checked against the pair
 * it replaces, the product's bf16 plane through quant_act_i8g. */
TEST(op_gated_quant_fp8_into_int8_is_quant_act_i8g) {
    const int64_t M = 3, n = 256, ng = n / 128;
    T gu(RAD_BF16, {M, 2 * n});
    uint32_t rs = 0x2545f491u;
    for (int64_t i = 0; i < M * 2 * n; ++i) {
        rs = rs * 1664525u + 1013904223u;
        st_dt(RAD_BF16, gu.t.data, i, (float)((int32_t)((rs >> 12) & 0x3ffu) - 512) / 128.0f);
    }
    T q(RAD_I8, {M, n}), s(RAD_F32, {M, ng}), y(RAD_BF16, {M, n});
    A a; a.t(gu).t(q).t(s).t(y).i("M", M).i("n", n).i("group", 128).s("dtype", "bf16")
          .s("act", "silu");
    CHECK_OK(run("gated_quant_fp8", a));

    T q2(RAD_I8, {M, n}), s2(RAD_F32, {M, ng});
    CHECK_OK(run("quant_act_i8g", A().t(y).t(q2).t(s2).i("M", M).i("n", n).i("group", 128)));
    int64_t bad = 0, top = 0;
    for (int64_t i = 0; i < M * n; ++i) {
        bad += q.iat(i) != q2.iat(i);
        top += q.iat(i) == 127 || q.iat(i) == -127;
    }
    for (int64_t i = 0; i < M * ng; ++i) bad += s.at(i) != s2.at(i);
    CHECK_EQ(bad, (int64_t)0);
    /* One code a group sits at the amax; saturating E4M3 codes would pin many more. */
    CHECK(top >= M * ng && top < M * n / 8);
}

TEST(op_vocab_edges) {
    T wte(RAD_F32, {3, 2}); wte.f({1, 2, 3, 4, 5, 6});
    T tok(RAD_I32, {3});    tok.n({2, 0, -1});
    T x(RAD_F32, {3, 2});
    A a; a.t(tok).t(wte).t(x).i("M", 3).i("n_embd", 2).i("n_vocab", 3).s("dtype", "f32");
    CHECK_OK(run("embed_lookup", a));
    CHECK_EQ(x.at(0), 5.0f); CHECK_EQ(x.at(1), 6.0f);
    CHECK_EQ(x.at(2), 1.0f); CHECK_EQ(x.at(3), 2.0f);
    CHECK_EQ(x.at(4), 0.0f); CHECK_EQ(x.at(5), 0.0f);   /* a negative id is padding */

    /* A runtime gather scale multiplies the rows that are found; a missed row stays zero, not zero
     * times the scale. Without it, the lookup is the plain gather (the first block). */
    T xs(RAD_F32, {3, 2});
    CHECK_OK(run("embed_lookup", A().t(tok).t(wte).t(xs).i("M", 3).i("n_embd", 2).i("n_vocab", 3)
          .s("dtype", "f32").d("mult", 2.0)));
    CHECK_EQ(xs.at(0), 10.0f); CHECK_EQ(xs.at(1), 12.0f);
    CHECK_EQ(xs.at(2), 2.0f);  CHECK_EQ(xs.at(3), 4.0f);
    CHECK_EQ(xs.at(4), 0.0f);  CHECK_EQ(xs.at(5), 0.0f);

    /* An id at or above n_vocab fails the launch rather than returning a plausible row. */
    T bad(RAD_I32, {1}); bad.n({7});
    T x2(RAD_F32, {1, 2});
    A b; b.t(bad).t(wte).t(x2).i("M", 1).i("n_embd", 2).i("n_vocab", 3).s("dtype", "f32");
    CHECK(run("embed_lookup", b) == RAD_E_INVAL);

    T h(RAD_F32, {1, 2});   h.f({1, 2});
    T lm(RAD_F32, {3, 2});  lm.f({1, 0, 0, 1, 1, 1});
    T lg(RAD_F32, {1, 3});
    CHECK_OK(run("logits_gemm", A().t(h).t(lm).t(lg).i("M", 1).i("n_vocab", 3).i("n_embd", 2).s("dtype", "f32")));
    CHECK_EQ(lg.at(0), 1.0f); CHECK_EQ(lg.at(1), 2.0f); CHECK_EQ(lg.at(2), 3.0f);
}

/* ================================================================== attention */
TEST(op_attn_paged) {
    /* Two query tokens, two query heads over one kv head, head_dim 2, one block of 2 slots.
     *   slot 0: K = [1,0]  V = [1,0]
     *   slot 1: K = [0,1]  V = [0,1]
     * Query head 0 takes q = [1,0] then [0,1]; head 1 takes q = [0,1] then [1,0]. */
    const float sc = 1.0f / 1.41421356f;
    T q(RAD_F32, {2, 2, 2});
    q.f({ 1, 0,   0, 1,      /* token 0: head0 [1,0], head1 [0,1] */
          0, 1,   1, 0 });   /* token 1: head0 [0,1], head1 [1,0] */
    T kv(RAD_F32, {1, 1, 2, 4});
    kv.f({ 1, 0, 1, 0,       /* slot 0: K then V */
           0, 1, 0, 1 });    /* slot 1 */
    T bt(RAD_I32, {1, 1}); bt.n({0});
    T su(RAD_I32, {1});    su.n({2});
    T out(RAD_F32, {2, 2, 2});
    A a; a.t(q).t(kv).t(bt).t(su).tnull().tnull().tnull().t(out)
          .i("q_len", 2).i("head_dim", 2).i("gqa", 2).i("block_size", 2)
          .i("causal", 1).i("window", 0).s("q_dtype", "f32").s("kv_dtype", "f32");
    CHECK_OK(run("attn_paged", a));

    /* Token 0 sits at position 0 and sees key 0 only, so the softmax is trivial and both heads
     * return V0 = [1, 0]. */
    CHECK_NEAR(out.at(0), 1.0f, 1e-6); CHECK_NEAR(out.at(1), 0.0f, 1e-6);
    CHECK_NEAR(out.at(2), 1.0f, 1e-6); CHECK_NEAR(out.at(3), 0.0f, 1e-6);

    /* Token 1 sees both keys. Head 0, q = [0,1]: scores 0 and 1/sqrt(2); the weights are
     * exp(-0.70710678) = 0.49306869 and 1, summing to 1.49306869. */
    const float w0 = std::exp(-sc), sum = w0 + 1.0f;
    CHECK_NEAR(out.at(4), w0 / sum, 1e-6);
    CHECK_NEAR(out.at(5), 1.0f / sum, 1e-6);
    /* Head 1, q = [1,0]: the mirror image. */
    CHECK_NEAR(out.at(6), 1.0f / sum, 1e-6);
    CHECK_NEAR(out.at(7), w0 / sum, 1e-6);

    /* A window of 1 leaves token 1 seeing only its own key. */
    T out2(RAD_F32, {2, 2, 2});
    CHECK_OK(run("attn_paged", A().t(q).t(kv).t(bt).t(su).tnull().tnull().tnull().t(out2)
          .i("q_len", 2).i("head_dim", 2).i("gqa", 2).i("block_size", 2)
          .i("causal", 1).i("window", 1).s("q_dtype", "f32").s("kv_dtype", "f32")));
    CHECK_NEAR(out2.at(4), 0.0f, 1e-6);
    CHECK_NEAR(out2.at(5), 1.0f, 1e-6);
}

/* ================================================================== the rotated int4 / int6 caches
 * kv-cache-dtype i4r and i6r (abi/rad_kv_i4r.h). The store must write exactly the codec's bytes; the
 * attention must equal, to float rounding, attention over the cache's values read back in the
 * model's basis (which proves the query's rotation and the output's un-rotation), and be within the
 * quantisation's reach of attention over the exact K and V, on random keys and on keys with a few
 * large channels. */
namespace {

/* K (or V) of `n` tokens at head_dim `hd`, with `nout` channels `big` times larger. */
std::vector<float> i4r_draw(uint32_t seed, int64_t n, int64_t hd, int nout, float big) {
    std::vector<float> x((size_t)(n * hd));
    uint32_t r = seed * 2654435761u + 12345u;
    for (auto& v : x) {
        float a = 0;
        for (int k = 0; k < 4; ++k) {          /* a sum of uniforms: near-Gaussian, var 1/3 */
            r = r * 1664525u + 1013904223u;
            a += (float)(r >> 8) / 16777216.0f - 0.5f;
        }
        v = a * 1.7f;
    }
    for (int64_t t = 0; t < n; ++t)
        for (int c = 0; c < nout; ++c) x[(size_t)(t * hd + (c * 37 + 5) % hd)] *= big;
    return x;
}

/* Exact attention in double for one query row over `n` keys: softmax(q . k * scale) v. */
std::vector<double> i4r_attend(const float* q, const std::vector<float>& K,
                               const std::vector<float>& V, int64_t n, int64_t hd, double scale) {
    std::vector<double> s((size_t)n), o((size_t)hd, 0.0);
    double mx = -1e300;
    for (int64_t j = 0; j < n; ++j) {
        double d = 0;
        for (int64_t i = 0; i < hd; ++i) d += (double)q[i] * K[(size_t)(j * hd + i)];
        s[(size_t)j] = d * scale;
        mx = std::max(mx, s[(size_t)j]);
    }
    double z = 0;
    for (int64_t j = 0; j < n; ++j) { s[(size_t)j] = std::exp(s[(size_t)j] - mx); z += s[(size_t)j]; }
    for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < hd; ++i) o[(size_t)i] += s[(size_t)j] / z * V[(size_t)(j * hd + i)];
    return o;
}

}  /* namespace */

TEST(op_kv_store_i4r_and_i6r_write_the_codecs_bytes) {
    for (int bits : { 4, 6 }) {
    const uint32_t DT = bits == 6 ? RAD_I6R : RAD_I4R;
    const char* dts = bits == 6 ? "i6r" : "i4r";
    const int64_t HD = 64, KVH = 2, BS = 4, NB = 3, M = 3, ROW = rad_kvr_row_bytes(HD, bits);
    const std::vector<float> kf = i4r_draw(1, M * KVH, HD, 3, 15.0f);
    const std::vector<float> vf = i4r_draw(2, M * KVH, HD, 0, 1.0f);
    T k(RAD_BF16, {M, KVH, HD}); k.f(kf);
    T v(RAD_BF16, {M, KVH, HD}); v.f(vf);
    T sm(RAD_I32, {M}); sm.n({ 0, 5, -1 });
    T kv(DT, {NB, KVH, BS, ROW});
    for (size_t i = 0; i < (size_t)(NB * KVH * BS * ROW); ++i) kv.mem[i] = 0xA5;
    A a; a.t(k).t(v).t(sm).t(kv)
          .i("M", M).i("head_dim", HD).i("n_head_kv", KVH).i("block_size", BS)
          .s("kv_dtype", dts);
    CHECK_OK(run("kv_store", a));
    std::vector<uint8_t> want((size_t)(NB * KVH * BS * ROW), 0xA5);
    const int64_t slots[2] = { 0, 5 };
    for (int64_t t = 0; t < 2; ++t)
        for (int64_t h = 0; h < KVH; ++h) {
            uint8_t* row = &want[(size_t)((((slots[t] / BS) * KVH + h) * BS + slots[t] % BS) * ROW)];
            float x[64];
            for (int64_t d = 0; d < HD; ++d) x[d] = bf16_to_f32(f32_to_bf16(kf[(size_t)((t * KVH + h) * HD + d)]));
            rad_kvr_put(row, (int)HD, bits, 0, x);
            for (int64_t d = 0; d < HD; ++d) x[d] = bf16_to_f32(f32_to_bf16(vf[(size_t)((t * KVH + h) * HD + d)]));
            rad_kvr_put(row, (int)HD, bits, 1, x);
        }
    CHECK(std::memcmp(kv.mem.data(), want.data(), want.size()) == 0);

    /* A row that is not the width's bytes, or a width the format does not define, is refused. */
    T bad(DT, {NB, KVH, BS, 2 * HD + 4});
    CHECK_EQ(run("kv_store", A().t(k).t(v).t(sm).t(bad)
          .i("M", M).i("head_dim", HD).i("n_head_kv", KVH).i("block_size", BS)
          .s("kv_dtype", dts)), RAD_E_SHAPE);
    }
}

TEST(op_attn_paged_i4r_and_i6r_rotate_the_query_and_unrotate_the_output) {
    /* One sequence, two query heads on one kv head, head_dim 64, pages of 4, 11 keys in 3 pages
     * placed out of order, a verify of 3 rows (causal). */
    for (int bits : { 4, 6 })
    for (int outl = 0; outl < 2; ++outl) {
        const uint32_t DT = bits == 6 ? RAD_I6R : RAD_I4R;
        const int64_t HD = 64, G = 2, BS = 4, NB = 4, CTX = 11, QL = 3;
        const int64_t ROW = rad_kvr_row_bytes(HD, bits);
        const std::vector<float> K = i4r_draw(10 + outl, CTX, HD, outl ? 4 : 0, 12.0f);
        const std::vector<float> V = i4r_draw(20 + outl, CTX, HD, outl ? 2 : 0, 6.0f);
        const std::vector<float> Q = i4r_draw(30 + outl, QL * G, HD, 0, 1.0f);
        const int32_t table[3] = { 2, 0, 3 };
        T kv(DT, {NB, 1, BS, ROW});
        std::vector<float> Kh((size_t)(CTX * HD)), Vh((size_t)(CTX * HD));
        for (int64_t j = 0; j < CTX; ++j) {
            uint8_t* row = &kv.mem[(size_t)((table[j / BS] * BS + j % BS) * ROW)];
            rad_kvr_put(row, (int)HD, bits, 0, &K[(size_t)(j * HD)]);
            rad_kvr_put(row, (int)HD, bits, 1, &V[(size_t)(j * HD)]);
            rad_kvr_get(row, (int)HD, bits, 0, &Kh[(size_t)(j * HD)]);
            rad_kvr_get(row, (int)HD, bits, 1, &Vh[(size_t)(j * HD)]);
        }
        T q(RAD_F32, {QL, G, HD}); q.f(Q);
        T bt(RAD_I32, {1, 3}); bt.n({ table[0], table[1], table[2] });
        T su(RAD_I32, {1}); su.n({ CTX });
        T out(RAD_F32, {QL, G, HD});
        CHECK_OK(run("attn_paged", A().t(q).t(kv).t(bt).t(su).tnull().tnull().tnull().t(out)
              .i("q_len", QL).i("head_dim", HD).i("gqa", G).i("block_size", BS)
              .i("causal", 1).i("window", 0).s("q_dtype", "f32")
              .s("kv_dtype", bits == 6 ? "i6r" : "i4r")));
        const double scale = 1.0 / 8.0;
        double e_read = 0, e_exact = 0, nrm = 0;
        for (int64_t i = 0; i < QL; ++i)
            for (int64_t g = 0; g < G; ++g) {
                const int64_t n = CTX - QL + i + 1;      /* causal */
                const float* qr = &Q[(size_t)((i * G + g) * HD)];
                const std::vector<double> oh = i4r_attend(qr, Kh, Vh, n, HD, scale);
                const std::vector<double> ox = i4r_attend(qr, K, V, n, HD, scale);
                for (int64_t d = 0; d < HD; ++d) {
                    const double got = out.at((i * G + g) * HD + d);
                    e_read  += (got - oh[(size_t)d]) * (got - oh[(size_t)d]);
                    e_exact += (got - ox[(size_t)d]) * (got - ox[(size_t)d]);
                    nrm     += ox[(size_t)d] * ox[(size_t)d];
                }
            }
        /* The same values, rotated or not: float rounding only. */
        CHECK(std::sqrt(e_read / nrm) < 2e-5);
        /* Within the quantisation's reach of the exact attention, when both halves are rotated
         * (the default; RADIANCE_KV_I4R_ROTATE's ablations are meant to be worse on outliers):
         * 64 levels are about four times finer than 16. */
        if (rad_kv_i4r_rot_mask() == 3) CHECK(std::sqrt(e_exact / nrm) < (bits == 6 ? 0.05 : 0.2));
        if (std::getenv("RAD_I4R_STATS"))
            std::printf("  attn_paged %s, %s: rel err vs read-back %.2e, vs exact K/V %.3e\n",
                        bits == 6 ? "i6r" : "i4r", outl ? "outlier K/V" : "random K/V",
                        std::sqrt(e_read / nrm), std::sqrt(e_exact / nrm));
    }
}

TEST(op_kv_store_streamed_i4r_and_i6r_write_both_planes_alike) {
    for (int bits : { 4, 6 }) {
    const uint32_t DT = bits == 6 ? RAD_I6R : RAD_I4R;
    const int64_t HD = 64, KVH = 1, BS = 2, ROW = rad_kvr_row_bytes(HD, bits), BROW = KVH * BS * ROW;
    const std::vector<float> kf = i4r_draw(40, 2, HD, 2, 20.0f), vf = i4r_draw(41, 2, HD, 0, 1.0f);
    T k(RAD_BF16, {2, KVH, HD}); k.f(kf);
    T v(RAD_BF16, {2, KVH, HD}); v.f(vf);
    T sm(RAD_I32, {2});  sm.n({ 0, 3 });       /* block 0 offset 0 (absent), block 1 offset 1 */
    T res(RAD_I32, {2}); res.n({ -1, 0 });
    T host(RAD_U8, {2, BROW});
    T kv(DT, {1, KVH, BS, ROW});
    A a; a.t(k).t(v).t(sm).t(kv).t(res).t(host)
          .i("M", 2).i("head_dim", HD).i("n_head_kv", KVH).i("block_size", BS)
          .s("kv_dtype", bits == 6 ? "i6r" : "i4r");
    CHECK_OK(run("kv_store_streamed", a));
    uint8_t want[2][100];
    for (int t = 0; t < 2; ++t) {
        float x[64];
        for (int d = 0; d < HD; ++d) x[d] = bf16_to_f32(f32_to_bf16(kf[(size_t)(t * HD + d)]));
        rad_kvr_put(want[t], (int)HD, bits, 0, x);
        for (int d = 0; d < HD; ++d) x[d] = bf16_to_f32(f32_to_bf16(vf[(size_t)(t * HD + d)]));
        rad_kvr_put(want[t], (int)HD, bits, 1, x);
    }
    CHECK(std::memcmp(host.mem.data(), want[0], (size_t)ROW) == 0);                  /* block 0 pos 0 */
    CHECK(std::memcmp(host.mem.data() + BROW + ROW, want[1], (size_t)ROW) == 0);     /* block 1 pos 1 */
    CHECK(std::memcmp(kv.mem.data() + ROW, want[1], (size_t)ROW) == 0);              /* its ring slot */
    for (int64_t i = 0; i < ROW; ++i) CHECK_EQ((int)kv.mem[(size_t)i], 0);           /* not resident */
    }
}

/* An image span split by a step cannot give its first rows keys not staged yet.
 * Compare the exact same Q/K/V with full-span versus chunk-bounded key counts. This
 * records the scheduler fallback's numerical limit; it is not a full-model parity test. */
TEST(op_attn_paged_split_image_span_is_not_full_span_bidirectional_attention) {
    T q_all(RAD_F32, {2, 1, 2}); q_all.f({0, 0, 0, 0});
    T q_one(RAD_F32, {1, 1, 2}); q_one.f({0, 0});
    T kv(RAD_F32, {1, 1, 2, 4});
    kv.f({0, 0, 1, 0,  0, 0, 3, 0});
    T bt(RAD_I32, {1, 1}); bt.n({0});
    T full_keys(RAD_I32, {1}); full_keys.n({2});
    T first_keys(RAD_I32, {1}); first_keys.n({1});
    T full(RAD_F32, {2, 1, 2}), first(RAD_F32, {1, 1, 2}), last(RAD_F32, {1, 1, 2});
    auto attend = [&](const T& q, const T& used, const T& out, int n) {
        A a; a.t(q).t(kv).t(bt).t(used).tnull().tnull().tnull().t(out)
              .i("q_len", n).i("head_dim", 2).i("gqa", 1).i("block_size", 2)
              .i("causal", 0).i("window", 2).s("q_dtype", "f32").s("kv_dtype", "f32");
        return run("attn_paged", a);
    };
    REQUIRE_EQ(attend(q_all, full_keys, full, 2), RAD_OK);
    REQUIRE_EQ(attend(q_one, first_keys, first, 1), RAD_OK);
    REQUIRE_EQ(attend(q_one, full_keys, last, 1), RAD_OK);
    CHECK_NEAR(full.at(0), 2.0f, 1e-6);
    CHECK_NEAR(full.at(2), 2.0f, 1e-6);
    CHECK_NEAR(first.at(0), 1.0f, 1e-6);
    CHECK_NEAR(last.at(0), 2.0f, 1e-6);
    const double diff = first.at(0) - full.at(0);
    const double rel_l2 = std::sqrt(diff * diff / 8.0);
    CHECK_NEAR(rel_l2, 0.3535533905932738, 1e-6);
}

TEST(op_attn_paged_sink) {
    /* op_attn_paged's cache and queries, non-causal, with a sink logit a head: token 0 now sees both
     * keys too, and each sink adds exp(sink) to the denominator only. Head 0, token 0, q = [1,0]:
     * scores 1/sqrt(2) and 0, so weights 1, exp(-1/sqrt(2)) and exp(sink0 - 1/sqrt(2)). */
    const float sc = 1.0f / 1.41421356f;
    T q(RAD_F32, {2, 2, 2});
    q.f({ 1, 0,   0, 1,
          0, 1,   1, 0 });
    T kv(RAD_F32, {1, 1, 2, 4});
    kv.f({ 1, 0, 1, 0,
           0, 1, 0, 1 });
    T bt(RAD_I32, {1, 1}); bt.n({0});
    T su(RAD_I32, {1});    su.n({2});
    T sk(RAD_F32, {2});    sk.f({ 0.5f, 3.0f });     /* head 1's sink lies above every score */
    T out(RAD_F32, {2, 2, 2});
    CHECK_OK(run("attn_paged_sink", A().t(q).t(kv).t(bt).t(su).tnull().tnull().tnull().t(sk).t(out)
          .i("q_len", 2).i("head_dim", 2).i("gqa", 2).i("block_size", 2)
          .i("causal", 0).i("window", 0).s("q_dtype", "f32").s("kv_dtype", "f32")));
    const float w = std::exp(-sc);
    const float d0 = 1.0f + w + std::exp(0.5f - sc);          /* head 0, either token */
    CHECK_NEAR(out.at(0), 1.0f / d0, 1e-6); CHECK_NEAR(out.at(1), w / d0, 1e-6);
    CHECK_NEAR(out.at(4), w / d0, 1e-6);    CHECK_NEAR(out.at(5), 1.0f / d0, 1e-6);
    const float d1 = 1.0f + w + std::exp(3.0f - sc);          /* head 1 */
    CHECK_NEAR(out.at(2), w / d1, 1e-6);    CHECK_NEAR(out.at(3), 1.0f / d1, 1e-6);
    CHECK_NEAR(out.at(6), 1.0f / d1, 1e-6); CHECK_NEAR(out.at(7), w / d1, 1e-6);

    /* A sink far below every score changes nothing: attn_paged's values, causal. */
    T sk2(RAD_F32, {2}); sk2.f({ -1e30f, -1e30f });
    T o1(RAD_F32, {2, 2, 2}), o2(RAD_F32, {2, 2, 2});
    CHECK_OK(run("attn_paged", A().t(q).t(kv).t(bt).t(su).tnull().tnull().tnull().t(o1)
          .i("q_len", 2).i("head_dim", 2).i("gqa", 2).i("block_size", 2)
          .i("causal", 1).i("window", 0).s("q_dtype", "f32").s("kv_dtype", "f32")));
    CHECK_OK(run("attn_paged_sink", A().t(q).t(kv).t(bt).t(su).tnull().tnull().tnull().t(sk2).t(o2)
          .i("q_len", 2).i("head_dim", 2).i("gqa", 2).i("block_size", 2)
          .i("causal", 1).i("window", 0).s("q_dtype", "f32").s("kv_dtype", "f32")));
    for (int i = 0; i < 8; ++i) CHECK_NEAR(o2.at(i), o1.at(i), 1e-7);
}

TEST(op_attn_paged_rel) {
    /* Inkling 2's attention on one sequence of three keys at positions 0..2, decode at position 2,
     * head_dim 2, one head, scale 1. K = [1,0] [0,1] [1,1], V = [1,0] [0,1] [2,2], q = [1,0].
     * r = [1,0] against rel_proj rows [0.5, 0, 1] and [0, 0, 0] (extent 3): the bias is 0.5 at
     * distance 0, 0 at distance 1 and 1 at distance 2. Logits 2, 0, 1.5 for keys 0, 1, 2. */
    T q(RAD_F32, {1, 1, 2});   q.f({ 1, 0 });
    T kv(RAD_F32, {2, 1, 2, 4});       /* two 2-slot blocks, K then V inside a slot */
    kv.f({ 1,0,1,0,  0,1,0,1,          /* block 0: keys 0 and 1 */
           1,1,2,2,  0,0,0,0 });       /* block 1: key 2 */
    T bt(RAD_I32, {1, 2});   bt.n({ 0, 1 });
    T su(RAD_I32, {1});      su.n({ 3 });
    T r(RAD_F32, {1, 1, 2}); r.f({ 1, 0 });
    T rp(RAD_F32, {2, 3});   rp.f({ 0.5f, 0, 1,  0, 0, 0 });
    T sk(RAD_F32, {1, 1});   sk.f({ 0 });

    /* One decode call; `rr` is r's operand so a case can pass a view of a wider buffer. */
    auto go = [&](const RadTensor& rr, const T& proj, const T& sinks, const T& blocks, T& o,
                  int window, int extent) {
        A a;
        a.t(q).t(kv).t(blocks).t(su).tnull().tnull().tnull();
        a.ts.push_back(rr);
        a.t(proj).t(sinks).t(o)
         .i("q_len", 1).i("head_dim", 2).i("gqa", 1).i("block_size", 2).i("causal", 1)
         .i("window", window).i("d_rel", 2).i("extent", extent)
         .s("q_dtype", "f32").s("kv_dtype", "f32").d("scale", 1.0);
        return run("attn_paged_rel", a);
    };
    const double e0 = 1.0, e1 = std::exp(1.0), e15 = std::exp(1.5), e2 = std::exp(2.0);

    T out(RAD_F32, {1, 1, 2});
    CHECK_OK(go(r.t, rp, sk, bt, out, 0, 3));
    const double D = e2 + e0 + e15 + e0;                     /* keys 0..2 and the sink */
    CHECK_NEAR(out.at(0), (e2 * 1 + e15 * 2) / D, 1e-6);
    CHECK_NEAR(out.at(1), (e0 * 1 + e15 * 2) / D, 1e-6);

    /* r as a column slice of a wider row: columns 2 and 3 of a [1, 4] buffer at q's pitch. */
    T wide(RAD_F32, {1, 4});   wide.f({ 9, 9, 1, 0 });
    RadTensor view = wide.t;
    view.rank = 3; view.shape[0] = 1; view.shape[1] = 1; view.shape[2] = 2;
    view.stride[0] = 4; view.stride[1] = 2; view.stride[2] = 1;
    view.data = (uint8_t*)wide.t.data + 2 * sizeof(float);
    T out2(RAD_F32, {1, 1, 2});
    CHECK_OK(go(view, rp, sk, bt, out2, 0, 3));
    CHECK_NEAR(out2.at(0), out.at(0), 1e-7);
    CHECK_NEAR(out2.at(1), out.at(1), 1e-7);

    /* Window 2 hides key 0 (distance 2): keys 1 and 2 remain against the sink's weight 1. */
    T out3(RAD_F32, {1, 1, 2});
    CHECK_OK(go(r.t, rp, sk, bt, out3, 2, 3));
    const double D3 = 1 + e0 + e15;
    CHECK_NEAR(out3.at(0), (e15 * 2) / D3, 1e-6);
    CHECK_NEAR(out3.at(1), (e0 * 1 + e15 * 2) / D3, 1e-6);

    /* Extent 2 zeroes the bias at distance 2 (key 0's logit is then 1), and key 2 keeps its 0.5. */
    T rp2(RAD_F32, {2, 2});   rp2.f({ 0.5f, 0, 0, 0 });
    T out4(RAD_F32, {1, 1, 2});
    CHECK_OK(go(r.t, rp2, sk, bt, out4, 0, 2));
    /* Logits 1, 0, 1.5 for keys 0, 1, 2 (key 0 at distance 2 takes no bias), and the sink. */
    const double D4 = e1 + e0 + e15 + e0;
    CHECK_NEAR(out4.at(0), (e1 * 1 + e15 * 2) / D4, 1e-6);
    CHECK_NEAR(out4.at(1), (e0 * 1 + e15 * 2) / D4, 1e-6);

    /* A sink far above every logit takes the row: the keys' weights are e^(logit - 40). */
    T big(RAD_F32, {1, 1});   big.f({ 40 });
    T out5(RAD_F32, {1, 1, 2});
    CHECK_OK(go(r.t, rp, big, bt, out5, 0, 3));
    CHECK_NEAR(out5.at(0), 0.0, 1e-12);
    CHECK_NEAR(out5.at(1), 0.0, 1e-12);

    /* A row whose keys are all unmapped (block -1) is a zero row, sink or not. */
    T gone(RAD_I32, {1, 2});   gone.n({ -1, -1 });
    T out6(RAD_F32, {1, 1, 2});  out6.f({ 7, 7 });
    CHECK_OK(go(r.t, rp, sk, gone, out6, 0, 3));
    CHECK_NEAR(out6.at(0), 0.0, 0.0);
    CHECK_NEAR(out6.at(1), 0.0, 0.0);
}

TEST(op_attn_paged_rel_consistency) {
    /* Two properties the single cases above do not reach, on a batch with real structure: a ragged
     * batch (cu_seqlens, a verify block of 3 and a decode row) is each of its sequences run alone,
     * and a gqa-3 call over one KV head is the three gqa-1 calls, each on its own query head. Head
     * dim 4, extent 8 (below both contexts, so most keys take no bias), d_rel 4, window 0 or 16. */
    const int HD = 4, BS = 16, DR = 4, E = 8, NH = 3, ROWS = 4, MB = 3;
    const int qlen[2] = { 3, 1 }, ctx[2] = { 40, 20 }, cu[3] = { 0, 3, 4 };
    auto fv = [](int i, float a) { return std::sin(0.37f * (float)i + a) * 1.3f; };
    for (int window : { 0, 16 }) {
        T q(RAD_F32, { ROWS, NH, HD });        q.f([&] { std::vector<float> v; for (int i = 0; i < ROWS * NH * HD; ++i) v.push_back(fv(i, 0.1f)); return v; }());
        T kv(RAD_F32, { 5, 1, BS, 2 * HD });   kv.f([&] { std::vector<float> v; for (int i = 0; i < 5 * BS * 2 * HD; ++i) v.push_back(fv(i, 0.7f)); return v; }());
        T bt(RAD_I32, { 2, MB });              bt.n({ 0, 1, 2, 3, 4, -1 });
        T su(RAD_I32, { 2 });                  su.n({ ctx[0], ctx[1] });
        T cus(RAD_I32, { 3 });                 cus.n({ cu[0], cu[1], cu[2] });
        T r(RAD_F32, { ROWS, NH, DR });        r.f([&] { std::vector<float> v; for (int i = 0; i < ROWS * NH * DR; ++i) v.push_back(fv(i, 1.9f)); return v; }());
        T rp(RAD_F32, { DR, E });              rp.f([&] { std::vector<float> v; for (int i = 0; i < DR * E; ++i) v.push_back(0.5f * fv(i, 2.3f)); return v; }());
        T sk(RAD_F32, { ROWS, NH });           sk.f([&] { std::vector<float> v; for (int i = 0; i < ROWS * NH; ++i) v.push_back(fv(i, 3.1f)); return v; }());
        T all(RAD_F32, { ROWS, NH, HD });
        A a; a.t(q).t(kv).t(bt).t(su).tnull().tnull().t(cus).t(r).t(rp).t(sk).t(all)
              .i("q_len", 3).i("head_dim", HD).i("gqa", NH).i("block_size", BS).i("causal", 1)
              .i("window", window).i("d_rel", DR).i("extent", E).i("n_head", NH)
              .s("q_dtype", "f32").s("kv_dtype", "f32").d("scale", 0.5);
        CHECK_OK(run("attn_paged_rel", a));

        /* Each sequence alone: no cu_seqlens, its own rows of q, r and sinks, its own block row. */
        for (int s = 0; s < 2; ++s) {
            const int n = qlen[s];
            auto sub = [](const T& x, size_t elem_off, std::vector<int64_t> shape) {
                RadTensor v = x.t;
                v.data = (uint8_t*)x.t.data + elem_off * dt_bytes(x.t.dtype, 1);
                v.rank = (uint32_t)shape.size();
                int64_t st = 1;
                for (int i = (int)shape.size() - 1; i >= 0; --i) { v.shape[i] = shape[i]; v.stride[i] = st; st *= shape[i]; }
                return v;
            };
            T one(RAD_F32, { n, NH, HD });
            A b;
            b.ts.push_back(sub(q, (size_t)cu[s] * NH * HD, { n, NH, HD }));
            b.t(kv);
            b.ts.push_back(sub(bt, (size_t)s * MB, { 1, MB }));
            b.ts.push_back(sub(su, (size_t)s, { 1 }));
            b.tnull().tnull().tnull();
            b.ts.push_back(sub(r, (size_t)cu[s] * NH * DR, { n, NH, DR }));
            b.t(rp);
            b.ts.push_back(sub(sk, (size_t)cu[s] * NH, { n, NH }));
            b.t(one);
            b.i("q_len", n).i("head_dim", HD).i("gqa", NH).i("block_size", BS).i("causal", 1)
             .i("window", window).i("d_rel", DR).i("extent", E).i("n_head", NH)
             .s("q_dtype", "f32").s("kv_dtype", "f32").d("scale", 0.5);
            CHECK_OK(run("attn_paged_rel", b));
            for (int k = 0; k < n * NH * HD; ++k)
                CHECK_NEAR(one.at(k), all.at((size_t)cu[s] * NH * HD + k), 1e-7);
        }

        /* gqa 3 over one KV head against three gqa-1 calls, each with one query head's view of q,
         * r and sinks (a view's row pitch is its head axis's, so the size-1 head axis takes the
         * full row). */
        T g3(RAD_F32, { ROWS, NH, HD });
        CHECK_OK(run("attn_paged_rel", A().t(q).t(kv).t(bt).t(su).tnull().tnull().t(cus).t(r).t(rp).t(sk).t(g3)
              .i("q_len", 3).i("head_dim", HD).i("gqa", NH).i("block_size", BS).i("causal", 1)
              .i("window", window).i("d_rel", DR).i("extent", E).i("n_head", NH)
              .s("q_dtype", "f32").s("kv_dtype", "f32").d("scale", 0.5)));
        for (int h = 0; h < NH; ++h) {
            RadTensor qv = q.t; qv.data = (uint8_t*)q.t.data + h * HD * sizeof(float);
            qv.rank = 3; qv.shape[0] = ROWS; qv.shape[1] = 1; qv.shape[2] = HD;
            qv.stride[0] = NH * HD; qv.stride[1] = NH * HD; qv.stride[2] = 1;
            RadTensor rv = r.t; rv.data = (uint8_t*)r.t.data + h * DR * sizeof(float);
            rv.rank = 3; rv.shape[0] = ROWS; rv.shape[1] = 1; rv.shape[2] = DR;
            rv.stride[0] = NH * DR; rv.stride[1] = NH * DR; rv.stride[2] = 1;
            RadTensor sv = sk.t; sv.data = (uint8_t*)sk.t.data + h * sizeof(float);
            sv.rank = 2; sv.shape[0] = ROWS; sv.shape[1] = 1;
            sv.stride[0] = NH; sv.stride[1] = 1;
            T one(RAD_F32, { ROWS, 1, HD });
            A d; d.ts.push_back(qv); d.t(kv).t(bt).t(su).tnull().tnull().t(cus);
            d.ts.push_back(rv); d.t(rp); d.ts.push_back(sv); d.t(one);
            d.i("q_len", 3).i("head_dim", HD).i("gqa", 1).i("block_size", BS).i("causal", 1)
             .i("window", window).i("d_rel", DR).i("extent", E).i("n_head", 1)
             .s("q_dtype", "f32").s("kv_dtype", "f32").d("scale", 0.5);
            CHECK_OK(run("attn_paged_rel", d));
            for (int t = 0; t < ROWS; ++t)
                for (int k = 0; k < HD; ++k)
                    CHECK_NEAR(one.at((size_t)t * HD + k), g3.at(((size_t)t * NH + h) * HD + k), 1e-6);
        }
    }
}

TEST(op_attn_paged_ragged) {
    /* A ragged batch, as a serving step really looks: sequence 0 prefills two tokens while
     * sequence 1 decodes one. total_q is 3 and n_seq is 2, so without cu_seqlens this batch cannot
     * be expressed (the op would have to assume 1.5 query rows each).
     *
     * One query head over one KV head, head_dim 2, one 2-slot block per sequence, both sequences
     * holding the same keys: slot 0 K = V = [1,0], slot 1 K = V = [0,1]. */
    const float sc = 1.0f / 1.41421356f;
    T q(RAD_F32, {3, 1, 2});
    q.f({ 1, 0,        /* seq 0 token 0 */
          0, 1,        /* seq 0 token 1 */
          0, 1 });     /* seq 1, its only row, at position 1 */
    T kv(RAD_F32, {2, 1, 2, 4});
    kv.f({ 1, 0, 1, 0,   0, 1, 0, 1,      /* block 0 */
           1, 0, 1, 0,   0, 1, 0, 1 });   /* block 1 */
    T bt(RAD_I32, {2, 1}); bt.n({0, 1});
    T su(RAD_I32, {2});    su.n({2, 2});
    T cu(RAD_I32, {3});    cu.n({0, 2, 3});
    T out(RAD_F32, {3, 1, 2});
    A a; a.t(q).t(kv).t(bt).t(su).tnull().tnull().t(cu).t(out)
          .i("q_len", 2).i("head_dim", 2).i("gqa", 1).i("block_size", 2)
          .i("causal", 1).i("window", 0).s("q_dtype", "f32").s("kv_dtype", "f32");
    CHECK_OK(run("attn_paged", a));

    /* Sequence 0's first token is at position 0 and sees key 0 only. */
    CHECK_NEAR(out.at(0), 1.0f, 1e-6); CHECK_NEAR(out.at(1), 0.0f, 1e-6);

    /* Its second is at position 1 and sees both. */
    const float w0 = std::exp(-sc), sum = w0 + 1.0f;
    CHECK_NEAR(out.at(2), w0 / sum, 1e-6);
    CHECK_NEAR(out.at(3), 1.0f / sum, 1e-6);

    /* Sequence 1 carries one row, so its position is ctx-1 = 1, not ctx-q_len+0 for the batch's
     * q_len of 2; with the batch maximum it would sit at position 0 and return V0 = [1,0]. */
    CHECK_NEAR(out.at(4), w0 / sum, 1e-6);
    CHECK_NEAR(out.at(5), 1.0f / sum, 1e-6);
}

/* A run longer than its context: four query rows over two keys, as an MTP head's history pass
 * right after a one-token prompt is (core/sched/advance_impl.h ADV_HIST ends the context at the
 * last committed position). Rows sit at seqused - q_len + j = -2, -1, 0, 1: the first two see no
 * key and are zero, not NaN, and the last two are as if the run were two rows. */
TEST(op_attn_paged_anchor_window_is_exact_at_512_history_and_shared_across_rows) {
    constexpr int qlen = 7, ctx = 520, bs = 16, seqs = 2, window = 513;
    const int blocks = (ctx + bs - 1) / bs;
    T q(RAD_F32, {seqs * qlen, 1, 1});
    T kv(RAD_F32, {seqs * blocks, 1, bs, 2});
    for (int s = 0; s < seqs; ++s) {
        const int slot_base = s * blocks * bs;
        const float before = s == 0 ? 500.0f : 700.0f;  /* anchor - 513: masked */
        const float edge = s == 0 ? 10.0f : 20.0f;       /* anchor - 512: visible */
        const float future = s == 0 ? 1000.0f : 2000.0f;
        st_dt(RAD_F32, kv.t.data, (int64_t)(slot_base + 0) * 2 + 1, before);
        st_dt(RAD_F32, kv.t.data, (int64_t)(slot_base + 1) * 2 + 1, edge);
        st_dt(RAD_F32, kv.t.data, (int64_t)(slot_base + ctx - 1) * 2 + 1, future);
    }
    T bt(RAD_I32, {seqs, blocks});
    std::vector<int64_t> block_ids(seqs * blocks);
    for (int s = 0; s < seqs; ++s)
        for (int b = 0; b < blocks; ++b) block_ids[s * blocks + b] = s * blocks + b;
    bt.n(block_ids);
    T su(RAD_I32, {seqs}); su.n({ctx, ctx});
    T cu(RAD_I32, {seqs + 1}); cu.n({0, qlen, 2 * qlen});
    T out(RAD_F32, {seqs * qlen, 1, 1});
    for (int causal : {0, 1}) {
        CHECK_OK(run("attn_paged_anchor_window", A().t(q).t(kv).t(bt).t(su).tnull().tnull().t(cu).t(out)
              .i("q_len", qlen).i("head_dim", 1).i("gqa", 1).i("block_size", bs)
              .i("causal", causal).i("window", window).s("q_dtype", "f32").s("kv_dtype", "f32")));
        const float denom = causal ? 513.0f : 519.0f;
        const float expected0 = causal ? 10.0f / denom : 1010.0f / denom;
        const float expected1 = causal ? 20.0f / denom : 2020.0f / denom;
        for (int i = 0; i < qlen; ++i) {
            CHECK_NEAR(out.at(i), expected0, 1e-6);
            CHECK_NEAR(out.at(qlen + i), expected1, 1e-6);
        }
    }
}

TEST(op_attn_paged_rows_before_the_context) {
    const float sc = 1.0f / 1.41421356f;
    T q(RAD_F32, {4, 1, 2});
    q.f({ 1, 0,   0, 1,   1, 0,   0, 1 });
    T kv(RAD_F32, {1, 1, 2, 4});
    kv.f({ 1, 0, 1, 0,
           0, 1, 0, 1 });
    T bt(RAD_I32, {1, 1}); bt.n({0});
    T su(RAD_I32, {1});    su.n({2});
    T out(RAD_F32, {4, 1, 2});
    CHECK_OK(run("attn_paged", A().t(q).t(kv).t(bt).t(su).tnull().tnull().tnull().t(out)
          .i("q_len", 4).i("head_dim", 2).i("gqa", 1).i("block_size", 2)
          .i("causal", 1).i("window", 0).s("q_dtype", "f32").s("kv_dtype", "f32")));
    for (int e = 0; e < 4; ++e) CHECK_EQ(out.at(e), 0.0f);
    /* Row 2 at position 0 sees key 0; row 3 at position 1 sees both, q = [0,1]. */
    CHECK_NEAR(out.at(4), 1.0f, 1e-6); CHECK_NEAR(out.at(5), 0.0f, 1e-6);
    const float w0 = std::exp(-sc), sum = w0 + 1.0f;
    CHECK_NEAR(out.at(6), w0 / sum, 1e-6);
    CHECK_NEAR(out.at(7), 1.0f / sum, 1e-6);
}

TEST(op_attn_dense) {
    const float sc = 1.0f / 1.41421356f;
    T q(RAD_F32, {2, 1, 2}); q.f({1, 0, 0, 1});
    T k(RAD_F32, {2, 1, 2}); k.f({1, 0, 0, 1});
    T v(RAD_F32, {2, 1, 2}); v.f({1, 0, 0, 1});
    T cu(RAD_I32, {2});      cu.n({0, 2});
    T o(RAD_F32, {2, 1, 2});
    A a; a.t(q).t(k).t(v).t(cu).t(o)
          .i("M", 2).i("head_dim", 2).i("gqa", 1).i("causal", 0).s("dtype", "f32");
    CHECK_OK(run("attn_dense", a));
    const float w0 = std::exp(-sc), sum = w0 + 1.0f;
    check_near(o, {1.0f / sum, w0 / sum, w0 / sum, 1.0f / sum}, 1e-6);
}

/* The window is two-sided when the attention is: with window 2 a key one position away on either
 * side is visible and one two away is not. Three tokens, unit queries and keys, values naming the
 * key they came from: token 0 sees keys 0..1, token 1 sees 0..2, token 2 sees 1..2. */
TEST(op_attn_dense_window) {
    T q(RAD_F32, {3, 1, 1}); q.f({0, 0, 0});           /* zero scores: a plain mean of the keys */
    T k(RAD_F32, {3, 1, 1}); k.f({0, 0, 0});
    T v(RAD_F32, {3, 1, 1}); v.f({1, 10, 100});
    T cu(RAD_I32, {2});      cu.n({0, 3});
    T o(RAD_F32, {3, 1, 1});
    A a; a.t(q).t(k).t(v).t(cu).t(o)
          .i("M", 3).i("head_dim", 1).i("gqa", 1).i("causal", 0).i("window", 2)
          .s("dtype", "f32");
    CHECK_OK(run("attn_dense", a));
    check_near(o, {11.0f / 2, 111.0f / 3, 110.0f / 2}, 1e-5);
    /* Causal with the same window: token 2 sees keys 1..2 and nothing after itself. */
    T o2(RAD_F32, {3, 1, 1});
    CHECK_OK(run("attn_dense", A().t(q).t(k).t(v).t(cu).t(o2)
          .i("M", 3).i("head_dim", 1).i("gqa", 1).i("causal", 1).i("window", 2)
          .s("dtype", "f32")));
    check_near(o2, {1.0f, 11.0f / 2, 110.0f / 2}, 1e-5);
}

/* Blocks cut a segment into windows that do not see each other, counted from the segment's start;
 * cu_div reads the bounds in units finer than the rows. Five tokens over two segments [0, 2) and
 * [2, 5) as cu {0, 4, 10} at cu_div 2, blocks of 2: token 2 and 3 see each other, token 4 alone. */
TEST(op_attn_dense_block) {
    T q(RAD_F32, {5, 1, 1}); q.f({0, 0, 0, 0, 0});
    T k(RAD_F32, {5, 1, 1}); k.f({0, 0, 0, 0, 0});
    T v(RAD_F32, {5, 1, 1}); v.f({1, 10, 100, 1000, 10000});
    T cu(RAD_I32, {3});      cu.n({0, 4, 10});
    T o(RAD_F32, {5, 1, 1});
    CHECK_OK(run("attn_dense", A().t(q).t(k).t(v).t(cu).t(o)
          .i("M", 5).i("head_dim", 1).i("gqa", 1).i("causal", 0).i("block", 2).i("cu_div", 2)
          .s("dtype", "f32")));
    CHECK_NEAR(o.at(0), 11.0f / 2, 1e-4);
    CHECK_NEAR(o.at(1), 11.0f / 2, 1e-4);
    CHECK_NEAR(o.at(2), 1100.0f / 2, 1e-3);
    CHECK_NEAR(o.at(3), 1100.0f / 2, 1e-3);
    CHECK_NEAR(o.at(4), 10000.0f, 1e-2);
}

/* act_mul over two column slices of one fused row, the way an MLP's gate_up reaches it. */
TEST(op_act_mul) {
    T gu(RAD_F32, {2, 4}); gu.f({ 1, -2, 3, 4,   0.5f, 0, -1, 2 });
    T g(RAD_F32, {2, 2}), u(RAD_F32, {2, 2});
    g.t.data = gu.t.data;                         g.t.stride[0] = 4;
    u.t.data = (void*)((float*)gu.t.data + 2);    u.t.stride[0] = 4;
    T y(RAD_F32, {2, 2});
    auto gt = [](float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x))); };
    CHECK_OK(run("act_mul", A().t(g).t(u).t(y).i("M", 2).i("n", 2).s("act", "gelu_tanh").s("dtype", "f32")));
    check_near(y, {gt(1) * 3, gt(-2) * 4, gt(0.5f) * -1}, 1e-5);
    CHECK_NEAR(y.at(3), 0.0f, 1e-6);
    A bad; bad.t(g).t(u).t(y).i("M", 2).i("n", 2).s("act", "tanh").s("dtype", "f32");
    CHECK(run("act_mul", bad) < 0);
}

/* act_mul's relu over one tensor in both operands: relu(x)^2, zero below. */
TEST(op_act_mul_relu_of_one_tensor_squares_it) {
    T x(RAD_F32, {1, 4}); x.f({ 3, -2, 0.5f, 0 });
    T y(RAD_F32, {1, 4});
    A a; a.t(x).t(x).t(y).i("M", 1).i("n", 4).s("act", "relu").s("dtype", "f32");
    CHECK_OK(run("act_mul", a));
    check_near(y, {9.0f, 0.0f, 0.25f, 0.0f}, 1e-6);
}

/* seg_mean: one row per segment, an empty segment a zero row. */
TEST(op_seg_mean) {
    T x(RAD_F32, {4, 2}); x.f({ 1, 2,  3, 4,  5, 6,  7, 9 });
    T cu(RAD_I32, {4});    cu.n({0, 3, 3, 4});
    T y(RAD_F32, {3, 2});
    A a; a.t(x).t(cu).t(y).i("M", 4).i("n", 2).s("dtype", "f32");
    CHECK_OK(run("seg_mean", a));
    CHECK_NEAR(y.at(0), 3.0f, 1e-6); CHECK_NEAR(y.at(1), 4.0f, 1e-6);
    CHECK_EQ(y.at(2), 0.0f);         CHECK_EQ(y.at(3), 0.0f);
    CHECK_NEAR(y.at(4), 7.0f, 1e-6); CHECK_NEAR(y.at(5), 9.0f, 1e-6);
}

/* seg_softmax_pool: a segment's rows summed with the softmax of their scores as weights. Scores 0
 * and ln 3 weigh two rows 1/4 and 3/4; an empty segment is a zero row. */
TEST(op_seg_softmax_pool) {
    T sc(RAD_F32, {4});   sc.f({ 0.0f, 1.0986123f, 5.0f, 2.0f });
    T v(RAD_F32, {4, 2}); v.f({ 1, 2,  5, 6,  7, 9,  3, 3 });
    T cu(RAD_I32, {4});   cu.n({0, 2, 2, 4});
    T y(RAD_F32, {3, 2});
    CHECK_OK(run("seg_softmax_pool", A().t(sc).t(v).t(cu).t(y).i("M", 4).i("n", 2).s("dtype", "f32")));
    CHECK_NEAR(y.at(0), 4.0f, 1e-5);   CHECK_NEAR(y.at(1), 5.0f, 1e-5);
    CHECK_EQ(y.at(2), 0.0f);           CHECK_EQ(y.at(3), 0.0f);
    /* Scores 5 and 2: weights 1 / (1 + e^-3) and the rest. */
    CHECK_NEAR(y.at(4), 6.8103f, 1e-3); CHECK_NEAR(y.at(5), 8.7155f, 1e-3);
}

/* relu and clamp: the plain element rules. */
TEST(op_relu_clamp) {
    T x(RAD_F32, {1, 3}); x.f({ -3.0f, 0.5f, 4.0f });
    T y(RAD_F32, {1, 3});
    A a; a.t(x).t(y).i("M", 1).i("n", 3).s("dtype", "f32");
    CHECK_OK(run("relu", a));
    CHECK_EQ(y.at(0), 0.0f); CHECK_EQ(y.at(1), 0.5f); CHECK_EQ(y.at(2), 4.0f);
    T lo(RAD_F32, {1}); lo.f({ -1.0f });
    T hi(RAD_F32, {1}); hi.f({ 2.0f });
    CHECK_OK(run("clamp", A().t(x).t(lo).t(hi).t(y).i("M", 1).i("n", 3).s("dtype", "f32")));
    CHECK_EQ(y.at(0), -1.0f); CHECK_EQ(y.at(1), 0.5f); CHECK_EQ(y.at(2), 2.0f);
}

/* rmsnorm's mult scales the normed row; act_mul's sigmoid is a GLU gate. */
TEST(op_rmsnorm_mult_act_sigmoid) {
    T x(RAD_F32, {1, 2}); x.f({ 3, 4 });
    T y(RAD_F32, {1, 2});
    A a; a.t(x).tnull().t(y).i("M", 1).i("n", 2).d("eps", 0.0).d("mult", 0.5).s("dtype", "f32");
    CHECK_OK(run("rmsnorm", a));
    const float r = 0.5f / std::sqrt(12.5f);
    CHECK_NEAR(y.at(0), 3.0f * r, 1e-6); CHECK_NEAR(y.at(1), 4.0f * r, 1e-6);
    T g(RAD_F32, {1, 2}); g.f({ 0.0f, 2.0f });
    T u(RAD_F32, {1, 2}); u.f({ 3.0f, 1.0f });
    CHECK_OK(run("act_mul", A().t(g).t(u).t(y).i("M", 1).i("n", 2).s("act", "sigmoid").s("dtype", "f32")));
    CHECK_NEAR(y.at(0), 1.5f, 1e-6);
    CHECK_NEAR(y.at(1), 1.0f / (1.0f + std::exp(-2.0f)), 1e-6);
}

/* conv2d: a 3x3 stride-2 window of ones over (time, width), each segment padded at its own
 * edges, and the row mask. */
TEST(op_conv2d) {
    T x(RAD_F32, {4, 2}); x.f({ 1, 2,  3, 4,  5, 6,  7, 8 });
    T w(RAD_F32, {1, 1, 3, 3}); w.f({ 1, 1, 1, 1, 1, 1, 1, 1, 1 });
    T cu(RAD_I32, {2}); cu.n({ 0, 4 });
    T y(RAD_F32, {2, 1});
    auto args = [&](A& a) {
        a.i("M", 4).i("width", 2).i("cin", 1).i("cout", 1).i("kh", 3).i("kw", 3).i("stride", 2)
         .i("pad", 1).s("dtype", "f32");
    };
    A a; a.t(x).t(w).t(cu).tnull().t(y); args(a);
    CHECK_OK(run("conv2d", a));
    CHECK_NEAR(y.at(0), 1 + 2 + 3 + 4, 1e-6);          /* rows -1..1, cols -1..1 */
    CHECK_NEAR(y.at(1), 3 + 4 + 5 + 6 + 7 + 8, 1e-6);  /* rows 1..3 */
    T valid(RAD_I32, {4}); valid.n({ 1, 1, 0, 1 });
    A b; b.t(x).t(w).t(cu).t(valid).t(y); args(b);
    CHECK_OK(run("conv2d", b));
    CHECK_NEAR(y.at(1), 3 + 4 + 7 + 8, 1e-6);          /* row 2 masked */
    T cu2(RAD_I32, {3}); cu2.n({ 0, 2, 4 });
    A c; c.t(x).t(w).t(cu2).tnull().t(y); args(c);
    CHECK_OK(run("conv2d", c));
    CHECK_NEAR(y.at(0), 1 + 2 + 3 + 4, 1e-6);
    CHECK_NEAR(y.at(1), 5 + 6 + 7 + 8, 1e-6);          /* row 1 is the other segment's */
}

/* conv2d's epilogue and the time-last kernel. A 3x3 kernel whose taps say where they are, over a
 * single input value at (time 1, width 1): output (0, 0) reads it through tap (time 1, width 1)
 * either way, and output (1, 0) at stride 1 reads it through tap (0, 1) -- time first -- or the
 * tap at kernel index [1][0] when the checkpoint's kernel is [width][time]. The bias lands before
 * the rounding and gelu after it. */
TEST(op_conv2d_bias_gelu_time_last) {
    T x(RAD_F32, {3, 3}); x.f({ 0, 0, 0,  0, 1, 0,  0, 0, 0 });
    T w(RAD_F32, {1, 1, 3, 3}); w.f({ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    T cu(RAD_I32, {2}); cu.n({ 0, 3 });
    T bias(RAD_F32, {1}); bias.f({ 0.5f });
    T y(RAD_F32, {3, 3});
    auto args = [&](A& a, int tlast, const char* act) {
        a.i("M", 3).i("width", 3).i("cin", 1).i("cout", 1).i("kh", 3).i("kw", 3).i("stride", 1)
         .i("pad", 1).s("dtype", "f32").i("t_last", tlast).s("act", act);
    };
    A a; a.t(x).t(w).t(cu).tnull().t(y).t(bias); args(a, 0, "none");
    CHECK_OK(run("conv2d", a));
    CHECK_NEAR(y.at(0), 9 + 0.5f, 1e-6);               /* tap [2][2] */
    CHECK_NEAR(y.at(1), 8 + 0.5f, 1e-6);               /* tap [2][1]: time 2, width 1 */
    CHECK_NEAR(y.at(3), 6 + 0.5f, 1e-6);               /* tap [1][2]: time 1, width 2 */
    A b; b.t(x).t(w).t(cu).tnull().t(y).t(bias); args(b, 1, "none");
    CHECK_OK(run("conv2d", b));
    CHECK_NEAR(y.at(1), 6 + 0.5f, 1e-6);               /* time 2, width 1 is [width 1][time 2] */
    CHECK_NEAR(y.at(3), 8 + 0.5f, 1e-6);
    A c; c.t(x).t(w).t(cu).tnull().t(y).t(bias); args(c, 0, "gelu");
    CHECK_OK(run("conv2d", c));
    const float v = 9.5f;
    CHECK_NEAR(y.at(0), 0.5f * v * (1.0f + std::erf(v / std::sqrt(2.0f))), 1e-5);
    CHECK_NEAR(y.at(8), 0.5f * 1.5f * (1.0f + std::erf(1.5f / std::sqrt(2.0f))), 1e-5);
}

/* conv2d_unfold times the weight is conv2d: two segments, a masked row, stride 2, both kernel
 * layouts, against conv2d itself over the same input. */
TEST(op_conv2d_unfold_then_a_gemm_is_conv2d) {
    const int M = 8, W = 5, cin = 3, cout = 4, K = cin * 9;
    T x(RAD_F32, {M, W * cin});
    std::vector<float> xv;
    for (int i = 0; i < M * W * cin; ++i) xv.push_back(std::sin(0.37f * (float)i + 0.1f));
    x.f(xv);
    T w(RAD_F32, {cout, cin, 3, 3});
    std::vector<float> wv;
    for (int i = 0; i < cout * K; ++i) wv.push_back(std::cos(0.23f * (float)i));
    w.f(wv);
    T cu(RAD_I32, {3}); cu.n({ 0, 4, 8 });
    T valid(RAD_I32, {M}); valid.n({ 1, 1, 0, 1, 1, 1, 1, 0 });
    const int To = 4, Wo = 3;
    for (int tl : { 0, 1 }) {
        T y(RAD_F32, {To, Wo * cout});
        CHECK_OK(run("conv2d", A().t(x).t(w).t(cu).t(valid).t(y)
              .i("M", M).i("width", W).i("cin", cin).i("cout", cout).i("kh", 3).i("kw", 3)
              .i("stride", 2).i("pad", 1).s("dtype", "f32").i("t_last", tl)));
        T u(RAD_F32, {To * Wo, K});
        CHECK_OK(run("conv2d_unfold", A().t(x).t(cu).t(valid).t(u)
              .i("M", M).i("width", W).i("cin", cin).i("kh", 3).i("kw", 3).i("stride", 2)
              .i("pad", 1).s("dtype", "f32").i("t_last", tl)));
        for (int r = 0; r < To * Wo; ++r)
            for (int co = 0; co < cout; ++co) {
                float s = 0.0f;
                for (int k = 0; k < K; ++k) s += u.at(r * K + k) * wv[(size_t)(co * K + k)];
                CHECK_NEAR(s, y.at(r * cout + co), 1e-4);
            }
    }
}

/* seg_sinusoid: positions restart at each segment's start and every `period` rows inside it. */
TEST(op_seg_sinusoid) {
    T cu(RAD_I32, {3}); cu.n({ 0, 5, 7 });
    T y(RAD_F32, {7, 4});
    A a; a.t(cu).t(y).i("M", 7).i("n", 4).i("period", 3).s("dtype", "f32");
    CHECK_OK(run("seg_sinusoid", a));
    const int pos[7] = { 0, 1, 2, 0, 1, 0, 1 };
    const float inc = std::log(10000.0f) / 1.0f;
    for (int r = 0; r < 7; ++r)
        for (int i = 0; i < 2; ++i) {
            const float ang = (float)pos[r] * std::exp((float)i * -inc);
            CHECK_NEAR(y.at(r * 4 + i), std::sin(ang), 1e-6);
            CHECK_NEAR(y.at(r * 4 + 2 + i), std::cos(ang), 1e-6);
        }
}

/* conv1d_dw: causal, the taps before a segment's start read as zero. */
TEST(op_conv1d_dw) {
    T x(RAD_F32, {4, 1}); x.f({ 1, 1, 1, 1 });
    T w(RAD_F32, {1, 1, 3}); w.f({ 1, 2, 3 });
    T cu(RAD_I32, {3}); cu.n({ 0, 2, 4 });
    T y(RAD_F32, {4, 1});
    CHECK_OK(run("conv1d_dw", A().t(x).t(w).t(cu).t(y).i("M", 4).i("n", 1).i("k", 3).s("dtype", "f32")));
    CHECK_NEAR(y.at(0), 3.0f, 1e-6); CHECK_NEAR(y.at(1), 5.0f, 1e-6);
    CHECK_NEAR(y.at(2), 3.0f, 1e-6); CHECK_NEAR(y.at(3), 5.0f, 1e-6);
}

/* rel_sinusoid: sin then cos over the timescales. */
TEST(op_rel_sinusoid) {
    T y(RAD_F32, {2, 4});
    CHECK_OK(run("rel_sinusoid", A().t(y).i("M", 2).i("n", 4).d("max_timescale", 10000.0).s("dtype", "f32")));
    const float inv1 = std::exp(-std::log(10000.0f));
    CHECK_EQ(y.at(0), 0.0f); CHECK_EQ(y.at(2), 1.0f);
    CHECK_NEAR(y.at(4), std::sin(1.0f), 1e-6); CHECK_NEAR(y.at(5), std::sin(inv1), 1e-9);
    CHECK_NEAR(y.at(6), std::cos(1.0f), 1e-6); CHECK_NEAR(y.at(7), std::cos(inv1), 1e-6);
}

/* attn_local_rel: the window, the relative term and the softcap, against the formula. */
TEST(op_attn_local_rel) {
    const int Tn = 3, D = 2, L = 1;
    T q(RAD_F32, {Tn, D}); q.f({ 0.5f, -1.0f, 1.0f, 0.25f, -0.5f, 2.0f });
    T k(RAD_F32, {Tn, D}); k.f({ 1.0f, 0.0f, 0.5f, 0.5f, -1.0f, 1.5f });
    T v(RAD_F32, {Tn, D}); v.f({ 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f });
    T rk(RAD_F32, {L + 1, D}); rk.f({ 0.1f, 0.2f, -0.3f, 0.4f });
    T pds(RAD_F32, {D}); pds.f({ 0.0f, 1.0f });
    T cu(RAD_I32, {2}); cu.n({ 0, Tn });
    T o(RAD_F32, {Tn, D});
    CHECK_OK(run("attn_local_rel", A().t(q).t(k).t(v).t(rk).t(pds).t(cu).t(o).i("M", Tn).i("head_dim", D).i("n_head", 1)
          .i("left", L).i("right", 0).d("softcap", 5.0).s("dtype", "f32")));
    const float qs = (float)(1.0 / std::sqrt((double)D) / std::log(2.0));
    const float ks = (float)(std::log(1.0 + std::exp(1.0)) / std::log(2.0));
    for (int i = 0; i < Tn; ++i) {
        float lg[2], p[2], qf[2];
        for (int d = 0; d < D; ++d) {
            const float x = pds.at(d);
            qf[d] = q.at(i * D + d) * qs * std::log1p(std::exp(x));
        }
        const int j0 = i - L > 0 ? i - L : 0;
        float mx = -1e30f, sum = 0.0f;
        for (int j = j0; j <= i; ++j) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d)
                s += qf[d] * k.at(j * D + d) * ks + qf[d] * rk.at((i - j) * D + d);
            lg[j - j0] = 5.0f * std::tanh(s / 5.0f);
            mx = lg[j - j0] > mx ? lg[j - j0] : mx;
        }
        for (int j = j0; j <= i; ++j) { p[j - j0] = std::exp(lg[j - j0] - mx); sum += p[j - j0]; }
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int j = j0; j <= i; ++j) acc += p[j - j0] / sum * v.at(j * D + d);
            CHECK_NEAR(o.at(i * D + d), acc, 1e-5);
        }
    }
}

/* pool_rows: the mean of every k rows, rounded, then the multiplier. */
TEST(op_pool_rows) {
    T x(RAD_F32, {4, 2}); x.f({ 1, 2,  3, 4,  5, 6,  7, 9 });
    T y(RAD_F32, {2, 2});
    A a; a.t(x).t(y).i("M", 4).i("n", 2).i("k", 2).d("mult", 2.0).s("dtype", "f32");
    CHECK_OK(run("pool_rows", a));
    CHECK_NEAR(y.at(0), 4.0f, 1e-6);  CHECK_NEAR(y.at(1), 6.0f, 1e-6);
    CHECK_NEAR(y.at(2), 12.0f, 1e-6); CHECK_NEAR(y.at(3), 15.0f, 1e-6);
    A bad; bad.t(x).t(y).i("M", 4).i("n", 2).i("k", 3).s("dtype", "f32");
    CHECK(run("pool_rows", bad) < 0);
}

/* pool_cols: the mean of every k columns of a row, rounded, then the multiplier. */
TEST(op_pool_cols) {
    T x(RAD_F32, {2, 4}); x.f({ 1, 2,  3, 4,  5, 6,  7, 9 });
    T y(RAD_F32, {2, 2});
    CHECK_OK(run("pool_cols", A().t(x).t(y).i("M", 2).i("n", 4).i("k", 2).d("mult", 2.0).s("dtype", "f32")));
    CHECK_NEAR(y.at(0), 3.0f, 1e-6);  CHECK_NEAR(y.at(1), 7.0f, 1e-6);
    CHECK_NEAR(y.at(2), 11.0f, 1e-6); CHECK_NEAR(y.at(3), 16.0f, 1e-6);
    A bad; bad.t(x).t(y).i("M", 2).i("n", 4).i("k", 3).s("dtype", "f32");
    CHECK(run("pool_cols", bad) < 0);
}

/* point_fourier: [x | sin(x 2^j) | cos(x 2^j)], sines and cosines each value-major then octave;
 * with `pi`, the octaves times pi. */
TEST(op_point_fourier) {
    T x(RAD_F32, {2, 2}); x.f({ 0.5f, -0.25f,  1.0f, 0.0f });
    T y(RAD_F32, {2, 10});
    A a; a.t(x).t(y).i("M", 2).i("n", 2).i("freqs", 2).s("dtype", "f32");
    CHECK_OK(run("point_fourier", a));
    const float v[2][2] = { { 0.5f, -0.25f }, { 1.0f, 0.0f } };
    for (int r = 0; r < 2; ++r)
        for (int i = 0; i < 2; ++i) {
            CHECK_EQ(y.at(r * 10 + i), v[r][i]);
            for (int j = 0; j < 2; ++j) {
                const float t = v[r][i] * (float)(1 << j);
                CHECK_NEAR(y.at(r * 10 + 2 + i * 2 + j), std::sin(t), 1e-6);
                CHECK_NEAR(y.at(r * 10 + 6 + i * 2 + j), std::cos(t), 1e-6);
            }
        }
    CHECK_OK(run("point_fourier", A().t(x).t(y).i("M", 2).i("n", 2).i("freqs", 2).i("pi", 1).s("dtype", "f32")));
    CHECK_NEAR(y.at(3), std::sin(0.5f * 2.0f * 3.14159265f), 1e-6);
    A bad; bad.t(x).t(y).i("M", 2).i("n", 2).i("freqs", 3).s("dtype", "f32");
    CHECK(run("point_fourier", bad) < 0);
}

/* rmsnorm with no gain: a unit gain. */
TEST(op_rmsnorm_no_gain) {
    T x(RAD_F32, {1, 2}); x.f({ 3, 4 });
    T y(RAD_F32, {1, 2});
    CHECK_OK(run("rmsnorm", A().t(x).tnull().t(y).i("M", 1).i("n", 2).d("eps", 0.0).s("dtype", "f32")));
    const float r = 1.0f / std::sqrt(12.5f);
    CHECK_NEAR(y.at(0), 3.0f * r, 1e-6); CHECK_NEAR(y.at(1), 4.0f * r, 1e-6);
}

/* qk_norm_rope `blocks`: each section rotates its own channel block by its own component. */
TEST(op_qk_norm_rope_blocks) {
    /* one token, one q head and one k head of 8 channels; sections "2 2", comps "1 0". */
    T qkv(RAD_F32, {1, 24});
    std::vector<float> v(24);
    for (int i = 0; i < 24; ++i) v[(size_t)i] = 0.1f * (float)(i + 1);
    qkv.f(v);
    T pos(RAD_I32, {2, 1}); pos.n({ 3, 5 });
    T qw(RAD_F32, {8}); qw.f({ 1, 1, 1, 1, 1, 1, 1, 1 });
    T kw(RAD_F32, {8}); kw.f({ 1, 1, 1, 1, 1, 1, 1, 1 });
    A a; a.t(qkv).t(pos).t(qw).t(kw).i("M", 1).i("head_dim", 8).i("n_head", 1).i("n_head_kv", 1)
          .d("theta", 100.0).d("eps", 0.0).s("mode", "blocks").s("sections", "2 2").s("comps", "1 0");
    CHECK_OK(run("qk_norm_rope", a));
    /* The q head: normed, then block 0 (channels 0..3) turned by component 1 (5) and block 1
     * (channels 4..7) by component 0 (3), pairs (j, j+2) at theta^(-j/2). */
    float h[8], ss = 0.0f;
    for (int i = 0; i < 8; ++i) { h[i] = 0.1f * (float)(i + 1); ss += h[i] * h[i]; }
    const float sc = 1.0f / std::sqrt(ss / 8.0f);
    for (int i = 0; i < 8; ++i) h[i] *= sc;
    const float p[2] = { 5.0f, 3.0f };
    for (int c = 0; c < 2; ++c)
        for (int j = 0; j < 2; ++j) {
            const float ang = p[c] / std::pow(100.0f, (float)j / 2.0f);
            const float x0 = h[4 * c + j], x1 = h[4 * c + 2 + j];
            CHECK_NEAR(qkv.at(4 * c + j), x0 * std::cos(ang) - x1 * std::sin(ang), 1e-5);
            CHECK_NEAR(qkv.at(4 * c + 2 + j), x0 * std::sin(ang) + x1 * std::cos(ang), 1e-5);
        }
}

/* mul_weight: a one-element weight scales every element, a one-row weight every column. */
TEST(op_mul_weight) {
    T x(RAD_F32, {2, 3}); x.f({ 1, 2, 3, 4, 5, 6 });
    T s(RAD_F32, {1});    s.f({ 0.5f });
    T y(RAD_F32, {2, 3});
    CHECK_OK(run("mul_weight", A().t(x).t(s).t(y).i("M", 2).i("n", 3).s("dtype", "f32")));
    for (int i = 0; i < 6; ++i) CHECK_NEAR(y.at(i), 0.5f * (float)(i + 1), 1e-6);
    T r(RAD_F32, {3});    r.f({ 1, 10, 100 });
    CHECK_OK(run("mul_weight", A().t(x).t(r).t(y).i("M", 2).i("n", 3).s("dtype", "f32")));
    CHECK_NEAR(y.at(4), 50.0f, 1e-6);
    T bad(RAD_F32, {2});  bad.f({ 1, 2 });
    A c; c.t(x).t(bad).t(y).i("M", 2).i("n", 3).s("dtype", "f32");
    CHECK(run("mul_weight", c) < 0);
}

/* v_norm: the v heads are RMS-normed with unit gain and not rotated; q and k as before. */
TEST(op_qk_norm_rope_v_norm) {
    T qkv(RAD_F32, {1, 6}); qkv.f({ 3, 4,   1, 1,   6, 8 });   /* one q, one k, one v head of 2 */
    T pos(RAD_I32, {1});    pos.n({ 0 });                       /* position 0: no rotation */
    T qw(RAD_F32, {2});     qw.f({ 1, 1 });
    T kw(RAD_F32, {2});     kw.f({ 2, 2 });
    CHECK_OK(run("qk_norm_rope", A().t(qkv).t(pos).t(qw).t(kw)
          .i("M", 1).i("head_dim", 2).i("n_head", 1).i("n_head_kv", 1)
          .d("theta", 10000.0).d("eps", 0.0).i("v_norm", 1)));
    const float r = 1.0f / std::sqrt(12.5f);
    CHECK_NEAR(qkv.at(0), 3 * r, 1e-5);   CHECK_NEAR(qkv.at(1), 4 * r, 1e-5);
    CHECK_NEAR(qkv.at(2), 2.0f, 1e-5);    CHECK_NEAR(qkv.at(3), 2.0f, 1e-5);
    const float rv = 1.0f / std::sqrt(50.0f);
    CHECK_NEAR(qkv.at(4), 6 * rv, 1e-5);  CHECK_NEAR(qkv.at(5), 8 * rv, 1e-5);
}

TEST(op_kv_store) {
    T k(RAD_F32, {2, 1, 2}); k.f({1, 2, 5, 6});
    T v(RAD_F32, {2, 1, 2}); v.f({3, 4, 7, 8});
    T sm(RAD_I32, {2});      sm.n({1, -1});         /* the second token has no slot */
    T kv(RAD_F32, {1, 1, 2, 4});
    A a; a.t(k).t(v).t(sm).t(kv)
          .i("M", 2).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 2).s("kv_dtype", "f32");
    CHECK_OK(run("kv_store", a));
    /* K then V inside slot 1 of block 0. */
    CHECK_EQ(kv.at(4), 1.0f); CHECK_EQ(kv.at(5), 2.0f);
    CHECK_EQ(kv.at(6), 3.0f); CHECK_EQ(kv.at(7), 4.0f);
    /* Slot 0 was never mapped and must be untouched. */
    CHECK_EQ(kv.at(0), 0.0f); CHECK_EQ(kv.at(3), 0.0f);
}

/* The int8 cache: each head's K and V as codes against its own f16 scale, the head's absmax / 127,
 * after the codes; and attention reads a key back as code times scale. */
TEST(op_kv_store_int8_and_the_attention_that_reads_it) {
    T k(RAD_BF16, {1, 1, 2}); k.f({ 254, -64 });
    T v(RAD_BF16, {1, 1, 2}); v.f({ 31.75f, 8 });
    T sm(RAD_I32, {1});       sm.n({ 1 });
    T kv(RAD_I8, {1, 1, 2, 8});
    A a; a.t(k).t(v).t(sm).t(kv)
          .i("M", 1).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 2).s("kv_dtype", "i8");
    CHECK_OK(run("kv_store", a));
    /* Position 1: K scale 2.0 (f16 0x4000), V scale 0.25 (0x3400). */
    const int want[8] = { 127, -32, 127, 32, 0x00, 0x40, 0x00, 0x34 };
    for (int i = 0; i < 8; ++i) CHECK_EQ((int)kv.at(8 + i), want[i]);
    for (int i = 0; i < 8; ++i) CHECK_EQ(kv.at(i), 0.0f);

    /* One query over that one key: the output is the key's V, 127 * 0.25 and 32 * 0.25. */
    T q(RAD_BF16, {1, 1, 2}); q.f({ 1, 1 });
    T bt(RAD_I32, {1, 1});    bt.n({ 0 });
    T su(RAD_I32, {1});       su.n({ 2 });
    T out(RAD_BF16, {1, 1, 2});
    /* a window of one: the query at position 1 sees the key at position 1 alone */
    CHECK_OK(run("attn_paged", A().t(q).t(kv).t(bt).t(su).tnull().tnull().tnull().t(out)
          .i("q_len", 1).i("head_dim", 2).i("gqa", 1).i("block_size", 2).i("causal", 1)
          .i("window", 1).s("q_dtype", "bf16").s("kv_dtype", "i8").d("scale", 1.0)));
    CHECK_NEAR(out.at(0), 31.75f, 1e-3); CHECK_NEAR(out.at(1), 8.0f, 1e-3);
}

/* The engine hands k and v a column slice, not a dense plane. Without de-interleaving, the KV
 * halves are declared over the fused qkv buffer, [tokens, kv_heads * head_dim] with the whole
 * projection's row stride. Deriving the stride from the shape puts every token after the first
 * inside the previous token's query rows: a cache that looks written, passes extent checks, and
 * holds the wrong keys. */
TEST(op_kv_store_reads_the_row_stride_and_not_the_shape) {
    /* A [3, 6] projection: columns 0..1 are the query, 2..3 the key, 4..5 the value. */
    T qkv(RAD_F32, {3, 6});
    qkv.f({ 90, 91,  1,  2,  3,  4,
            92, 93,  5,  6,  7,  8,
            94, 95,  9, 10, 11, 12 });
    T kslice(RAD_F32, {3, 2}), vslice(RAD_F32, {3, 2});
    kslice.t.data = (void*)((float*)qkv.t.data + 2); kslice.t.stride[0] = 6;
    vslice.t.data = (void*)((float*)qkv.t.data + 4); vslice.t.stride[0] = 6;

    T sm(RAD_I32, {3}); sm.n({0, 1, 2});
    T kv(RAD_F32, {1, 1, 4, 4});          /* one block, one kv head, four slots, K|V of width 2 */
    A a; a.t(kslice).t(vslice).t(sm).t(kv)
          .i("M", 3).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 4).s("kv_dtype", "f32");
    CHECK_OK(run("kv_store", a));
    for (int64_t t = 0; t < 3; ++t) {
        CHECK_EQ(kv.at(t * 4 + 0), 1.0f + 4 * (float)t);   /* k */
        CHECK_EQ(kv.at(t * 4 + 1), 2.0f + 4 * (float)t);
        CHECK_EQ(kv.at(t * 4 + 2), 3.0f + 4 * (float)t);   /* v */
        CHECK_EQ(kv.at(t * 4 + 3), 4.0f + 4 * (float)t);
    }
    /* Nothing reached the query columns and nothing reached the unmapped fourth slot. */
    CHECK_EQ(qkv.at(0), 90.0f);
    CHECK_EQ(kv.at(12), 0.0f); CHECK_EQ(kv.at(15), 0.0f);
}

/* kv_store_streamed: the group's host mirror is written for every token with a slot, and the ring
 * slot only when the residency map says the block is resident. The two planes are the same paged
 * layout, so a token's bytes land at the same offset in either.
 *
 * The case that decides the design: block 0 is NOT resident and block 1 is, and one token lands in
 * each. Block 1's token must reach both copies (the ring's copy of a resident block would otherwise
 * fall behind, and the resolve does not re-copy a resident block); block 0's must reach the mirror
 * only, leaving the ring untouched until a resolve copies the whole block in. */
TEST(op_kv_store_streamed_writes_the_mirror_always_and_the_ring_when_resident) {
    /* The int8 cache at head_dim 2, one kv head, block_size 2: a position is [K codes 2][V codes 2]
     * [K scale f16][V scale f16] = 8 bytes, a block row 16. Each head's larger element is 127 times
     * a power of two, so its scale is that power exactly and its codes the elements over it. */
    T k(RAD_BF16, {2, 1, 2}); k.f({ 127, 64, 254, -2 });
    T v(RAD_BF16, {2, 1, 2}); v.f({ -127, 2, 4, 508 });
    T sm(RAD_I32, {2});       sm.n({ 0, 3 });        /* block 0 offset 0, block 1 offset 1 */
    T res(RAD_I32, {2});      res.n({ -1, 0 });      /* block 0 absent, block 1 in ring slot 0 */
    T host(RAD_U8, {2, 16});
    T kv(RAD_I8, {1, 1, 2, 8});                      /* one ring slot, one block deep */
    CHECK_OK(run("kv_store_streamed", A().t(k).t(v).t(sm).t(kv).t(res).t(host)
          .i("M", 2).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 2)
          .s("kv_dtype", "i8")));
    /* Token 0, block 0, position 0, mirror only: scales 1.0 and 1.0 (f16 0x3C00). */
    const int t0[8] = { 127, 64, 129 /* -127 */, 2, 0x00, 0x3C, 0x00, 0x3C };
    for (int i = 0; i < 8; ++i) CHECK_EQ((int)host.at(i), t0[i]);
    /* Token 1, block 1, position 1: scales 2.0 (0x4000) and 4.0 (0x4400); both planes, at the same
     * in-block offset, so the same bytes. */
    const int t1[8] = { 127, 255 /* -1 */, 1, 127, 0x00, 0x40, 0x00, 0x44 };
    for (int i = 0; i < 8; ++i) {
        CHECK_EQ((int)host.at(24 + i), t1[i]);
        CHECK_EQ((int)(uint8_t)(int8_t)kv.at(8 + i), t1[i]);
    }
    /* Nothing else: block 0 has no slot, so its ring stays as it was, and block 1's position 0 is
     * another token's. */
    for (int i = 0; i < 8; ++i) CHECK_EQ(kv.at(i), 0.0f);
    for (int i = 8; i < 24; ++i) CHECK_EQ(host.at(i), 0.0f);
}

/* kv_store into the rotated int6 cache (abi/rad_kv_i4r.h): each 256-wide half of a token's row is
 * the codec's row, so a token is 388 bytes and the bytes are rad_kvr_put's -- the function the
 * device store reproduces (tests/r4d_emu/test_kvi6r holds that side byte for byte). The float
 * values are drawn through sin/cos with an outlier, so the scale search picks a clipping candidate;
 * a negative slot and a slot past the cache leave their rows as they were. */
TEST(op_kv_store_i6r_writes_the_codec_rows) {
    constexpr int64_t HD = 256, BS = 4, ROW = 388;
    const int64_t nt = 3, n_blocks = 2;
    std::vector<float> kf((size_t)(nt * HD)), vf((size_t)(nt * HD));
    for (int64_t t = 0; t < nt; ++t)
        for (int64_t d = 0; d < HD; ++d) {
            kf[(size_t)(t * HD + d)] = std::sin(0.013f * (float)(t * HD + d)) * (1.0f + (float)(d % 5));
            vf[(size_t)(t * HD + d)] = std::cos(0.017f * (float)(t * HD + d)) * (1.0f + (float)((d + 1) % 4));
        }
    kf[7] = 40.0f;                                    /* a head's outlier, for the scale search */
    T k(RAD_BF16, { nt, 1, HD }); k.f(kf);
    T v(RAD_BF16, { nt, 1, HD }); v.f(vf);
    T sm(RAD_I32, { nt });        sm.n({ 5, -1, 2 }); /* block 1 offset 1, padding, block 0 offset 2 */
    T kv(RAD_I6R, { n_blocks, 1, BS, ROW });
    const std::vector<uint8_t> sentinel((size_t)(n_blocks * BS * ROW), 0xa5);
    kv.raw(sentinel);
    A a; a.t(k).t(v).t(sm).t(kv)
          .i("M", nt).i("head_dim", HD).i("n_head_kv", 1).i("block_size", BS)
          .s("kv_dtype", "i6r");
    CHECK_OK(run("kv_store", a));
    std::vector<uint8_t> want(sentinel);
    for (int64_t t = 0; t < nt; ++t) {
        const int32_t sl = t == 0 ? 5 : t == 1 ? -1 : 2;
        if (sl < 0) continue;
        uint8_t* row = want.data() + (size_t)(sl / BS * BS + sl % BS) * ROW;
        float x[HD];
        for (int64_t d = 0; d < HD; ++d) x[d] = k.at(t * HD + d);   /* the bf16 the kernel reads */
        rad_kvr_put(row, (int)HD, 6, 0, x);
        for (int64_t d = 0; d < HD; ++d) x[d] = v.at(t * HD + d);
        rad_kvr_put(row, (int)HD, 6, 1, x);
    }
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < want.size(); ++i)
        if (kv.mem[i] != want[i]) {
            if (!bad) first = i;
            ++bad;
        }
    CHECK_EQ(bad, (size_t)0);
    if (bad)
        std::fprintf(stderr, "    %zu of %zu bytes differ from rad_kvr_put_rot, first at %zu\n", bad,
                     want.size(), first);
    /* And the row reads back as the codec decodes it: the attention over this cache is the
     * attention over the decoded latent (tests/ref_test's i6r case covers that read). */
    std::vector<float> got((size_t)HD);
    rad_kvr_get(kv.mem.data() + (size_t)(5 / BS * BS + 5 % BS) * ROW, (int)HD, 6, 0, got.data());
    for (int64_t d = 0; d < HD; d += 37) CHECK(std::isfinite(got[(size_t)d]));
}

/* The streamed rotated int6 store: the mirror always, the ring slot only for a resident block, both
 * planes the codec's bytes. */
TEST(op_kv_store_streamed_i6r_writes_the_codec_rows_into_both_planes) {
    constexpr int64_t HD = 256, BS = 4, ROW = 388;
    const int64_t nt = 2, blocks = 2, slots = 1;
    std::vector<float> kf((size_t)(nt * HD)), vf((size_t)(nt * HD));
    for (int64_t i = 0; i < nt * HD; ++i) {
        kf[(size_t)i] = std::sin(0.021f * (float)i) * 3.0f;
        vf[(size_t)i] = std::cos(0.029f * (float)i) * 2.0f;
    }
    T k(RAD_BF16, { nt, 1, HD }); k.f(kf);
    T v(RAD_BF16, { nt, 1, HD }); v.f(vf);
    T sm(RAD_I32, { nt });        sm.n({ 0, 5 });     /* block 0 offset 0, block 1 offset 1 */
    T res(RAD_I32, { blocks });   res.n({ -1, 0 });   /* block 0 absent, block 1 in ring slot 0 */
    T host(RAD_U8, { blocks, BS * ROW });
    T kv(RAD_I6R, { slots, 1, BS, ROW });
    const std::vector<uint8_t> sentinel((size_t)(blocks * BS * ROW), 0xa5);
    std::vector<uint8_t> sentinel_ring((size_t)(slots * BS * ROW), 0xa5);
    host.raw(sentinel);
    kv.raw(sentinel_ring);
    A a; a.t(k).t(v).t(sm).t(kv).t(res).t(host)
          .i("M", nt).i("head_dim", HD).i("n_head_kv", 1).i("block_size", BS)
          .s("kv_dtype", "i6r");
    CHECK_OK(run("kv_store_streamed", a));
    std::vector<uint8_t> want_mirror(sentinel), want_ring(sentinel_ring);
    for (int64_t t = 0; t < nt; ++t) {
        const int32_t sl = t == 0 ? 0 : 5;
        const int64_t blk = sl / BS, off = sl % BS;
        float x[HD];
        /* The mirror always, at the block's own row. */
        uint8_t* mirror = &want_mirror[(size_t)(blk * BS + off) * ROW];
        for (int64_t d = 0; d < HD; ++d) x[d] = k.at(t * HD + d);
        rad_kvr_put(mirror, (int)HD, 6, 0, x);
        for (int64_t d = 0; d < HD; ++d) x[d] = v.at(t * HD + d);
        rad_kvr_put(mirror, (int)HD, 6, 1, x);
        /* The ring only where the residency map says the block is in a slot. */
        if (res.iat(blk) < 0) continue;
        uint8_t* ring = &want_ring[(size_t)(res.iat(blk) * BS + off) * ROW];
        for (int64_t d = 0; d < HD; ++d) x[d] = k.at(t * HD + d);
        rad_kvr_put(ring, (int)HD, 6, 0, x);
        for (int64_t d = 0; d < HD; ++d) x[d] = v.at(t * HD + d);
        rad_kvr_put(ring, (int)HD, 6, 1, x);
    }
    CHECK_EQ(std::memcmp(host.mem.data(), want_mirror.data(), want_mirror.size()), 0);
    CHECK_EQ(std::memcmp(kv.mem.data(), want_ring.data(), want_ring.size()), 0);
}

/* The bf16 streamed store: both planes hold the values themselves, two bytes an element, exactly
 * as kv_store_bf16 writes them. */
TEST(op_kv_store_streamed_bf16_writes_the_values_into_both_planes) {
    T k(RAD_BF16, {2, 1, 2}); k.f({ 1, 2, 5, 6 });
    T v(RAD_BF16, {2, 1, 2}); v.f({ 3, 4, 7, 8 });
    T sm(RAD_I32, {2});       sm.n({ 0, 3 });        /* block 0 offset 0, block 1 offset 1 */
    T res(RAD_I32, {2});      res.n({ -1, 0 });      /* block 0 absent, block 1 in ring slot 0 */
    T host(RAD_U8, {2, 16});                         /* 1 kv head, 2 positions, 2*hd=4, bf16 */
    T kv(RAD_BF16, {1, 1, 2, 4});                    /* one ring slot, one block deep */
    A a; a.t(k).t(v).t(sm).t(kv).t(res).t(host)
          .i("M", 2).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 2)
          .s("kv_dtype", "bf16").d("k_scale", 0.5).d("v_scale", 2.0);
    CHECK_OK(run("kv_store_streamed", a));
    auto at16 = [](const std::vector<uint8_t>& m, size_t i) {
        return (unsigned)((unsigned)m[i] | ((unsigned)m[i + 1] << 8));
    };
    /* Token 0, block 0: mirror only, the values themselves. */
    CHECK_EQ(at16(host.mem, 0), (unsigned)f32_to_bf16(1.0f));
    CHECK_EQ(at16(host.mem, 2), (unsigned)f32_to_bf16(2.0f));
    CHECK_EQ(at16(host.mem, 4), (unsigned)f32_to_bf16(3.0f));
    CHECK_EQ(at16(host.mem, 6), (unsigned)f32_to_bf16(4.0f));
    /* Token 1, block 1 position 1: both planes at the same in-block offset. */
    CHECK_EQ(at16(host.mem, 24), (unsigned)f32_to_bf16(5.0f));
    CHECK_EQ(at16(host.mem, 26), (unsigned)f32_to_bf16(6.0f));
    CHECK_EQ(at16(host.mem, 28), (unsigned)f32_to_bf16(7.0f));
    CHECK_EQ(at16(host.mem, 30), (unsigned)f32_to_bf16(8.0f));
    for (size_t i = 0; i < 8; ++i) CHECK_EQ(kv.mem[i], 0);       /* block 0 wrote no slot */
    for (size_t i = 0; i < 8; ++i) CHECK_EQ((int)kv.mem[8 + i], (int)host.mem[24 + i]);
}

/* The FP8-DS core's streamed path is the standalone row in both planes. Rather than duplicate the
 * power-of-two E4M3 quantiser, this calls the reference row itself for the expected mirror and
 * ring: a block absent from the ring reaches the mirror only. */
TEST(op_kv_store_streamed_fp8ds_writes_the_reference_rows_into_both_planes) {
    constexpr int64_t HD = 128, ROW = 2 * HD + 4 * (2 * HD / 128);
    T k(RAD_BF16, {2, 1, HD});
    T v(RAD_BF16, {2, 1, HD});
    std::vector<float> kf((size_t)(2 * HD)), vf((size_t)(2 * HD));
    for (int64_t i = 0; i < 2 * HD; ++i) {
        kf[(size_t)i] = std::sin(0.019f * (float)i) * (1.0f + (float)(i % 5));
        vf[(size_t)i] = std::cos(0.023f * (float)i) * (1.0f + (float)((i + 1) % 7));
    }
    k.f(kf);
    v.f(vf);
    T sm(RAD_I32, {2});        sm.n({0, 1});
    T res(RAD_I32, {2});       res.n({-1, 0});
    T host(RAD_U8, {2, ROW});
    T kv(RAD_U8, {1, 1, 1, ROW});
    CHECK_OK(run("kv_store_streamed",
                 A().t(k).t(v).t(sm).t(kv).t(res).t(host)
                     .i("M", 2).i("head_dim", HD).i("n_head_kv", 1).i("block_size", 1)
                     .s("kv_dtype", "fp8_ds")));

    T expected_host(RAD_U8, {2, 1, 1, ROW});
    T expected_host_sm(RAD_I32, {2});
    expected_host_sm.n({0, 1});
    CHECK_OK(run("kv_store_fp8ds",
                 A().t(k).t(v).t(expected_host_sm).t(expected_host)
                     .i("M", 2).i("head_dim", HD).i("block_size", 1)));
    T expected_ring(RAD_U8, {1, 1, 1, ROW});
    T expected_ring_sm(RAD_I32, {2});
    expected_ring_sm.n({-1, 0});
    CHECK_OK(run("kv_store_fp8ds",
                 A().t(k).t(v).t(expected_ring_sm).t(expected_ring)
                     .i("M", 2).i("head_dim", HD).i("block_size", 1)));
    CHECK_EQ(std::memcmp(host.mem.data(), expected_host.mem.data(), expected_host.mem.size()), 0);
    CHECK_EQ(std::memcmp(kv.mem.data(), expected_ring.mem.data(), expected_ring.mem.size()), 0);
}

/* A block absent from the ring is written to the mirror alone, whatever the map holds: this is the
 * state every token of a block's first step is in, and the resolve copies the whole block in. */
TEST(op_kv_store_streamed_a_block_with_no_slot_reaches_only_the_mirror) {
    T k(RAD_BF16, {1, 1, 2}); k.f({ 127, 1 });
    T v(RAD_BF16, {1, 1, 2}); v.f({ 2, -254 });
    T sm(RAD_I32, {1});       sm.n({ 3 });           /* block 1, position 1 */
    T res(RAD_I32, {2});      res.n({ -1, -1 });
    T host(RAD_U8, {2, 16});
    T kv(RAD_I8, {1, 1, 2, 8});
    A a; a.t(k).t(v).t(sm).t(kv).t(res).t(host)
          .i("M", 1).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 2)
          .s("kv_dtype", "i8");
    CHECK_OK(run("kv_store_streamed", a));
    const int want[8] = { 127, 1, 1, 129 /* -127 */, 0x00, 0x3C, 0x00, 0x40 };
    for (int i = 0; i < 8; ++i) CHECK_EQ((int)host.at(24 + i), want[i]);
    for (int i = 0; i < 16; ++i) CHECK_EQ(kv.at(i), 0.0f);      /* the ring is untouched */
}

/* The refusals libref makes before its first write: a slot naming a block past the mirror, a
 * residency entry outside [-1, slots), and a mirror row wider than the block. Nothing is written on
 * any of them - a half-written mirror is what the next step's copies would believe. */
TEST(op_kv_store_streamed_refuses_a_state_fault_before_writing) {
    T k(RAD_BF16, {1, 1, 2}); k.f({ 1, 2 });
    T v(RAD_BF16, {1, 1, 2}); v.f({ 3, 4 });
    auto refuse = [&](int64_t slot, std::vector<int64_t> r, int64_t host_stride, int want,
                      bool check_zero) {
        T sm(RAD_I32, {1});  sm.n({ slot });
        T res(RAD_I32, {2}); res.n(std::move(r));
        T host(RAD_U8, {2, 16});
        if (host_stride) host.t.stride[0] = host_stride;
        T kv(RAD_I8, {1, 1, 2, 8});
        A a; a.t(k).t(v).t(sm).t(kv).t(res).t(host)
              .i("M", 1).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 2)
              .s("kv_dtype", "i8");
        CHECK_EQ(run("kv_store_streamed", a), want);
        if (check_zero) for (int i = 0; i < 16; ++i) CHECK_EQ(host.at(i), 0.0f);
    };
    /* A map entry naming a slot the ring does not have (slot 1 of a one-slot ring). */
    refuse(0, { 1, -1 }, 0, RAD_E_INVAL, true);
    /* A slot naming a block past the mirror's extent (block 2 of a two-block mirror). */
    refuse(4, { -1, -1 }, 0, RAD_E_SHAPE, true);
    /* A mirror row that is not the block's byte pitch: a copy into it would spill over. */
    refuse(0, { -1, -1 }, 20, RAD_E_STRIDE, false);
}

TEST(op_rope) {
    /* head_dim 2 means one rotary pair with inv_freq 1, so the angle is the position itself. */
    T qkv(RAD_F32, {1, 6}); qkv.f({1, 0,  1, 0,  9, 9});   /* q, k, v */
    T pos(RAD_I32, {1});    pos.n({1});
    A a; a.t(qkv).t(pos).i("M", 1).i("head_dim", 2).i("n_head", 1).i("n_head_kv", 1)
          .d("theta", 10000).d("scale", 1).s("mode", "neox");
    CHECK_OK(run("rope", a));
    check_near(qkv, {std::cos(1.0f), std::sin(1.0f), std::cos(1.0f), std::sin(1.0f)}, 1e-6);
    CHECK_EQ(qkv.at(4), 9.0f);          /* the value heads are left alone */
    CHECK_EQ(qkv.at(5), 9.0f);
}

/* Static YaRN, in double: cos and sin of rotary pair i at one position. The inverse frequency
 * theta^(-2i/rot) is blended toward inv/factor over the linear ramp [low, high] as vLLM's
 * YaRNScalingRotaryEmbedding blends it, times the magnitude. The bounds are vLLM's correction range
 * at factor 2 over 262144 trained positions, theta 1e7 (tests/yarn_test.cpp holds yarn_from to the
 * same integers), so these and the formula are the whole of the vLLM agreement.
 *
 * `tol` is the f32 evaluation's allowance: 8 ulp of the angle (powf, the reciprocal, the blend and
 * the product each cost about one) plus the rounding of the result. It is a few 1e-5 where the
 * ramp sits at position 524287, loose only in the fastest pairs there, which YaRN leaves unscaled
 * and no f32 rotary places better than its angle's own ulp. */
struct YarnRef { double c, s, tol; };
YarnRef yarn_ref(double pos, int i, int rot, double low, double high) {
    const double theta = 1e7, factor = 2.0, magnitude = 1.0 + 0.1 * std::log(2.0);
    const double inv  = std::pow(theta, -2.0 * i / rot);
    const double ramp = std::min(1.0, std::max(0.0, (i - low) / (high == low ? 0.001 : high - low)));
    const double a    = pos * (inv / factor * ramp + inv * (1.0 - ramp));
    return { std::cos(a) * magnitude, std::sin(a) * magnitude,
             magnitude * (std::fabs(a) * 0x1p-20 + 0x1p-21) };
}

TEST(yarn_rotary_matches_a_double_yarn_through_524287) {
    const std::vector<int64_t> positions = { 0, 1, 4096, 262143, 262144, 500000, 524287 };
    const double magnitude = 1.0 + 0.1 * std::log(2.0);
    const struct { int rot; double low, high; } cases[] = { { 64, 14, 22 }, { 128, 28, 43 },
                                                            { 256, 56, 85 } };
    for (const auto& c : cases) {
        const int rot = c.rot, half = rot / 2, hd = rot + 16;
        T pos(RAD_I32, {(int64_t)positions.size()}); pos.n(positions);
        T qkv(RAD_F32, {(int64_t)positions.size(), hd * 3});
        std::vector<float> values(positions.size() * hd * 3, 9.0f);
        for (size_t m = 0; m < positions.size(); ++m)
            for (int h = 0; h < 2; ++h)
                for (int i = 0; i < rot; ++i) values[m * hd * 3 + h * hd + i] = i < half ? 1.0f : 0.0f;
        qkv.f(values);
        CHECK_OK(run("rope", A().t(qkv).t(pos).i("M", positions.size()).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 1)
            .i("rotary_dim", rot).d("theta", 1e7).d("scale", 1).s("mode", "neox")
            .d("yarn_factor", 2).d("yarn_low", c.low).d("yarn_high", c.high).d("yarn_magnitude", magnitude)));
        /* The table is position-addressed: allocate its real extent, not a compact stand-in. */
        T table(RAD_F32, {524288, rot});
        CHECK_OK(run("rope_table", A().t(pos).t(table).i("M", positions.size()).i("rot", rot).d("theta", 1e7).d("scale", 1).s("dtype", "f32")
            .d("yarn_factor", 2).d("yarn_low", c.low).d("yarn_high", c.high).d("yarn_magnitude", magnitude)));
        for (size_t m = 0; m < positions.size(); ++m) {
            for (int i = 0; i < half; ++i) {
                const YarnRef y = yarn_ref((double)positions[m], i, rot, c.low, c.high);
                /* A unit pair (1, 0) rotated is (cos, sin). */
                CHECK_NEAR(qkv.at(m * hd * 3 + i), y.c, y.tol);
                CHECK_NEAR(qkv.at(m * hd * 3 + half + i), y.s, y.tol);
                CHECK_EQ(table.at(positions[m] * rot + i), qkv.at(m * hd * 3 + i));
                CHECK_EQ(table.at(positions[m] * rot + half + i), qkv.at(m * hd * 3 + half + i));
                CHECK_EQ(qkv.at(m * hd * 3 + hd + i), qkv.at(m * hd * 3 + i));
            }
            for (int i = rot; i < hd; ++i) CHECK_EQ(qkv.at(m * hd * 3 + i), 9.0f);
            for (int i = 0; i < hd; ++i) CHECK_EQ(qkv.at(m * hd * 3 + 2 * hd + i), 9.0f);
        }
    }
}

/* The reference is not vacuous: the same op with the bounds one pair off, or without the
 * magnitude, lands outside yarn_ref's bound somewhere in the ramp. */
TEST(yarn_reference_bound_sees_a_shifted_ramp_and_a_missing_magnitude) {
    const int rot = 64, hd = 64;
    const double magnitude = 1.0 + 0.1 * std::log(2.0);
    for (int variant = 0; variant < 2; ++variant) {
        T pos(RAD_I32, {1}); pos.n({500000});
        T qkv(RAD_F32, {1, hd});
        std::vector<float> values((size_t)hd, 0.0f);
        for (int i = 0; i < rot / 2; ++i) values[(size_t)i] = 1.0f;
        qkv.f(values);
        A a; a.t(qkv).t(pos).i("M", 1).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 0)
            .i("rotary_dim", rot).d("theta", 1e7).d("scale", 1).s("mode", "neox")
            .d("yarn_factor", 2).d("yarn_low", variant == 0 ? 15 : 14)
            .d("yarn_high", variant == 0 ? 23 : 22).d("yarn_magnitude", variant == 0 ? magnitude : 1.0);
        CHECK_OK(run("rope", a));
        int outside = 0;
        for (int i = 0; i < rot / 2; ++i) {
            const YarnRef y = yarn_ref(500000.0, i, rot, 14, 22);
            outside += std::fabs(qkv.at(i) - y.c) > y.tol || std::fabs(qkv.at(rot / 2 + i) - y.s) > y.tol;
        }
        CHECK(outside > 0);
    }
}

/* QSA's compressed key. Identical unit keys pool to one and a unit gain with eps 0 norms to one,
 * so what is left is the rotation at the block's position: c - s, then s + c, then the unrotated
 * tail, held to yarn_ref with YaRN on. Then the op's three other jobs: the mean rounded to k's
 * dtype before the norm, `page` choosing the output row (-1 for none), and an [M, 3] position
 * list read per frequency under imrope. */
TEST(op_qsa_block_key) {
    const int64_t n = 128, ratio = 4, rot = 64;
    const double magnitude = 1.0 + 0.1 * std::log(2.0);
    {
        const std::vector<int64_t> blocks = { 0, 262144, 524287 };
        const int64_t M = (int64_t)blocks.size();
        T k(RAD_F32, {M * ratio, n}); k.f(std::vector<float>((size_t)(M * ratio * n), 1.0f));
        T w(RAD_F32, {n}); w.f(std::vector<float>((size_t)n, 1.0f));
        T pos(RAD_I32, {M}); pos.n(blocks);
        T out(RAD_F32, {M, n});
        A a; a.t(k).t(w).tnull().t(pos).t(out).i("M", M).i("n", n).i("ratio", ratio)
            .i("rotary_dim", rot).d("eps", 0).d("theta", 1e7).d("scale", 1).d("wadd", 0)
            .s("dtype", "f32").d("yarn_factor", 2).d("yarn_low", 14).d("yarn_high", 22)
            .d("yarn_magnitude", magnitude);
        CHECK_OK(run("qsa_block_key", a));
        for (int64_t b = 0; b < M; ++b)
            for (int64_t i = 0; i < n; ++i) {
                if (i >= rot) { CHECK_EQ(out.at(b * n + i), 1.0f); continue; }
                const YarnRef y = yarn_ref((double)blocks[(size_t)b], (int)(i % (rot / 2)), (int)rot,
                                           14, 22);
                CHECK_NEAR(out.at(b * n + i), i < rot / 2 ? y.c - y.s : y.c + y.s, 2 * y.tol + 1e-6);
            }
    }
    {   /* bf16 keys whose lane-0 mean, 1 + 2^-9, rounds to 1 before the norm reads it. */
        T k(RAD_BF16, {ratio, 2});
        k.f({ 1.0f, 2.0f, 1.0f, 2.0f, 1.0f, 2.0f, 1.0f + 0x1p-7f, 2.0f });
        T w(RAD_F32, {2}); w.f({ 1.0f, 1.0f });
        T out(RAD_F32, {1, 2});
        A a; a.t(k).t(w).tnull().tnull().t(out).i("M", 1).i("n", 2).i("ratio", ratio)
            .i("rotary_dim", 0).i("pos0", 0).d("eps", 0).d("theta", 1e7).d("wadd", 0)
            .s("dtype", "bf16");
        CHECK_OK(run("qsa_block_key", a));
        CHECK_NEAR(out.at(0), 1.0 / std::sqrt(2.5), 1e-6);
        CHECK_NEAR(out.at(1), 2.0 / std::sqrt(2.5), 1e-6);
    }
    {   /* page: block 0 to row 1, block 1 nowhere, block 2 to row 0. Block b's lanes are
         * (1, b + 1), so each normed row says which block it came from. */
        T k(RAD_F32, {3 * ratio, 2});
        std::vector<float> kv;
        for (int b = 0; b < 3; ++b)
            for (int r = 0; r < ratio; ++r) { kv.push_back(1.0f); kv.push_back((float)(b + 1)); }
        k.f(kv);
        T w(RAD_F32, {2}); w.f({ 1.0f, 1.0f });
        T page(RAD_I32, {3}); page.n({ 1, -1, 0 });
        T out(RAD_F32, {2, 2}); out.f({ 7, 7, 7, 7 });
        A a; a.t(k).t(w).t(page).tnull().t(out).i("M", 3).i("n", 2).i("ratio", ratio)
            .i("rotary_dim", 0).i("pos0", 0).d("eps", 0).d("theta", 1e7).d("wadd", 0)
            .s("dtype", "f32");
        CHECK_OK(run("qsa_block_key", a));
        check_near(out, {1.0 / std::sqrt(5.0), 3.0 / std::sqrt(5.0), 1.0, 1.0}, 1e-6);
    }
    {   /* imrope with a [M, 3] list: equal components are the one-position rotation, and moving
         * component 1 moves frequency 1 (i % 3 == 1) and leaves frequency 0 alone. */
        T k(RAD_F32, {ratio, n}); k.f(std::vector<float>((size_t)(ratio * n), 1.0f));
        T w(RAD_F32, {n}); w.f(std::vector<float>((size_t)n, 1.0f));
        auto key = [&](std::vector<int64_t> p, bool multi) {
            T pos(RAD_I32, multi ? std::vector<int64_t>{1, 3} : std::vector<int64_t>{1}); pos.n(p);
            T out(RAD_F32, {1, n});
            CHECK_OK(run("qsa_block_key", A().t(k).t(w).tnull().t(pos).t(out).i("M", 1).i("n", n).i("ratio", ratio)
                .i("rotary_dim", rot).d("eps", 0).d("theta", 1e7).d("wadd", 0).s("dtype", "f32")
                .s("mode", "imrope").s("sections", "11 11 10")));
            std::vector<float> v((size_t)n);
            for (int64_t i = 0; i < n; ++i) v[(size_t)i] = out.at(i);
            return v;
        };
        const std::vector<float> one = key({ 5000 }, false), same = key({ 5000, 5000, 5000 }, true);
        const std::vector<float> moved = key({ 5000, 9000, 5000 }, true);
        for (int64_t i = 0; i < n; ++i) CHECK_EQ(same[(size_t)i], one[(size_t)i]);
        CHECK_EQ(moved[0], one[0]);
        CHECK(std::fabs(moved[1] - one[1]) > 1e-3);
    }
}

TEST(disabled_yarn_ignores_auxiliary_coefficients) {
    for (double magnitude : {2.0, (double)NAN}) {
        T pos(RAD_I32, {1}); pos.n({0});
        T qkv(RAD_F32, {1, 4}); qkv.f({1, 2, 3, 4});
        CHECK_OK(run("rope", A().t(qkv).t(pos).i("M", 1).i("head_dim", 4)
            .i("n_head", 1).i("n_head_kv", 0).d("theta", 10000).d("scale", 1)
            .s("mode", "neox").d("yarn_factor", 0).d("yarn_low", NAN)
            .d("yarn_high", NAN).d("yarn_magnitude", magnitude)));
        for (int i = 0; i < 4; ++i) CHECK_EQ(qkv.at(i), (float)(i + 1));
        T table(RAD_F32, {1, 4});
        CHECK_OK(run("rope_table", A().t(pos).t(table).i("M", 1).i("rot", 4).d("theta", 10000)
            .d("scale", 1).s("dtype", "f32").d("yarn_factor", 0)
            .d("yarn_low", NAN).d("yarn_high", NAN).d("yarn_magnitude", magnitude)));
        CHECK_EQ(table.at(0), 1.0f); CHECK_EQ(table.at(1), 1.0f);
        CHECK_EQ(table.at(2), 0.0f); CHECK_EQ(table.at(3), 0.0f);
    }
}

TEST(yarn_multimodal_positions_and_invalid_parameters) {
    const int rot = 64, hd = 80;
    T positions(RAD_I32, {3, 1}); positions.n({262144, 500000, 524287});
    T mixed(RAD_F32, {1, hd});
    std::vector<float> seed(hd, 9.0f);
    for (int i = 0; i < rot; ++i) seed[i] = i < rot/2 ? 1.0f : 0.0f;
    mixed.f(seed);
    auto params = [&](A& a, const char* mode) -> A& {
        return a.i("M", 1).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 0)
            .i("rotary_dim", rot).d("theta", 1e7).d("scale", 1).s("mode", mode)
            .s("sections", "11 11 10").d("yarn_factor", 2).d("yarn_low", 14)
            .d("yarn_high", 22).d("yarn_magnitude", 1.069314718);
    };
    A ma; ma.t(mixed).t(positions); params(ma, "imrope");
    CHECK_OK(run("rope", ma));
    for (int component = 0; component < 3; ++component) {
        T plain(RAD_F32, {1, hd}); plain.f(seed);
        T pos(RAD_I32, {1}); pos.n({positions.iat(component)});
        A a; a.t(plain).t(pos); params(a, "neox");
        CHECK_OK(run("rope", a));
        for (int i = 0; i < 32; ++i) {
            const int selected = i % 3 == 1 && i < 33 ? 1 : (i % 3 == 2 && i < 30 ? 2 : 0);
            if (selected != component) continue;
            CHECK_EQ(mixed.at(i), plain.at(i)); CHECK_EQ(mixed.at(i+32), plain.at(i+32));
        }
    }
    for (int i = rot; i < hd; ++i) CHECK_EQ(mixed.at(i), 9.0f);
    T single(RAD_I32, {1}); single.n({1});
    A invalid; invalid.t(mixed).t(single); params(invalid, "axial");
    CHECK_EQ(run("rope", invalid), RAD_E_UNSUPPORTED);
    for (auto& p : invalid.ps) if (!std::strcmp(p.key, "yarn_factor")) p = RAD_F64("yarn_factor", NAN);
    CHECK_EQ(run("rope", invalid), RAD_E_INVAL);
}

/* The epilogue is the unfused chain: the biased product, then its activation, then the residual,
 * each rounded where a separate tensor would be. */
TEST(op_gemm_nt_bias_epilogue) {
    T a_(RAD_F32, {1, 2}); a_.f({1, -1});
    T b_(RAD_F32, {3, 2}); b_.f({1, 0,  0, 1,  2, 1});
    T bias(RAD_F32, {3}); bias.f({0.5f, 0.25f, -1.0f});
    T res(RAD_F32, {1, 3}); res.f({10, 20, 30});
    const float pre[3] = { 1.5f, -0.75f, 0.0f };      /* a . b + bias */
    for (const char* act : { "gelu", "gelu_tanh" }) {
        T y(RAD_F32, {1, 3});
        CHECK_OK(run("gemm_nt_bias", A().t(a_).t(b_).t(bias).t(res).t(y).i("M", 1).i("N", 3).i("K", 2).s("dtype", "f32")
              .s("act", act)));
        for (int n = 0; n < 3; ++n) {
            const float x = pre[n];
            const float g = !std::strcmp(act, "gelu")
                ? 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)))
                : 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
            CHECK_NEAR(y.at(n), res.at(n) + g, 1e-5);
        }
    }
    /* bf16 rounds at each step: 1.5 * 1.5 is exact, but the residual sum 258 + 2.25 is not. */
    T a2(RAD_BF16, {1, 1}); a2.f({1.5f});
    T b2(RAD_BF16, {1, 1}); b2.f({1.5f});
    T bias2(RAD_BF16, {1}); bias2.f({0.0f});
    T res2(RAD_BF16, {1, 1}); res2.f({258.0f});
    T y2(RAD_BF16, {1, 1});
    CHECK_OK(run("gemm_nt_bias", A().t(a2).t(b2).t(bias2).t(res2).t(y2).i("M", 1).i("N", 1).i("K", 1).s("dtype", "bf16")));
    CHECK_EQ(y2.at(0), rad_bf16_to_f32(rad_f32_to_bf16(258.0f + 2.25f)));
}

/* The multi-component rotary. With every component of every token equal, the interleaved form is
 * NeoX to the bit; with them different, each frequency reads the component its section names. */
TEST(op_rope_multi_component) {
    const int64_t hd = 12, rot = 12;           /* six frequencies: sections 2 2 2 */
    std::vector<float> row(3 * hd);
    for (int64_t i = 0; i < 3 * hd; ++i) row[(size_t)i] = 0.1f * (float)(i + 1);
    T ref(RAD_F32, {1, 3 * hd}); ref.f(row);
    T pos1(RAD_I32, {1}); pos1.n({7});
    A a; a.t(ref).t(pos1).i("M", 1).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 1)
          .d("theta", 100).d("scale", 1).s("mode", "neox").i("rotary_dim", rot);
    CHECK_OK(run("rope", a));
    for (const char* mode : { "imrope", "mrope" }) {
        T got(RAD_F32, {1, 3 * hd}); got.f(row);
        T pos3(RAD_I32, {3, 1}); pos3.n({7, 7, 7});
        A b; b.t(got).t(pos3).i("M", 1).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 1)
              .d("theta", 100).d("scale", 1).s("mode", mode).i("rotary_dim", rot)
              .s("sections", "2 2 2");
        CHECK_OK(run("rope", b));
        for (int64_t i = 0; i < 3 * hd; ++i) CHECK_EQ(got.at(i), ref.at(i));
    }
    /* Distinct components: frequency i of the interleaved form reads t, h, w, t, h, w for sections
     * 2 2 2 (i % 3 == 1 and i < 6 is h, i % 3 == 2 and i < 6 is w). */
    {
        T got(RAD_F32, {1, 2 * hd}); got.f(std::vector<float>(2 * hd, 1.0f));
        T pos3(RAD_I32, {3, 1}); pos3.n({1, 2, 3});
        A b; b.t(got).t(pos3).i("M", 1).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 0)
              .d("theta", 100).d("scale", 1).s("mode", "imrope").i("rotary_dim", rot)
              .s("sections", "2 2 2");
        CHECK_OK(run("rope", b));
        const int comp[6] = { 0, 1, 2, 0, 1, 2 };
        const float p[3] = { 1, 2, 3 };
        for (int i = 0; i < 6; ++i) {
            const float inv = 1.0f / std::pow(100.0f, (float)(2 * i) / (float)rot);
            const float ang = p[comp[i]] * inv;
            CHECK_NEAR(got.at(i), std::cos(ang) - std::sin(ang), 1e-6);
            CHECK_NEAR(got.at(i + 6), std::sin(ang) + std::cos(ang), 1e-6);
        }
    }
    /* Axial: two sections of three, each restarting its ladder at theta^0. */
    {
        T got(RAD_F32, {1, 2 * hd}); got.f(std::vector<float>(2 * hd, 1.0f));
        T pos2(RAD_I32, {2, 1}); pos2.n({5, 9});
        CHECK_OK(run("rope", A().t(got).t(pos2).i("M", 1).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 0)
              .d("theta", 100).d("scale", 1).s("mode", "axial").i("rotary_dim", rot)
              .s("sections", "3 3")));
        for (int i = 0; i < 6; ++i) {
            const int c = i < 3 ? 0 : 1, j = i < 3 ? i : i - 3;
            const float inv = 1.0f / std::pow(100.0f, (float)(2 * j) / 6.0f);
            const float ang = (c ? 9.0f : 5.0f) * inv;
            CHECK_NEAR(got.at(i), std::cos(ang) - std::sin(ang), 1e-6);
        }
    }
}

/* The proportional ladder. With head_dim wider than rotary_dim the two ladders give frequency 1
 * different angles: `rotary` divides by rotary_dim, `head` by head_dim. They also pair different
 * channels: `rotary` is a complete rotary of rotary_dim's width, pair i = (i, i + rot/2), with the
 * tail past rot untouched, while `head` is HF's proportional RoPE
 * (_compute_proportional_rope_parameters + rotate_half over the whole head): pair i is
 * (i, i + head_dim/2) and every frequency past rot/2 is zero, so only rot/2 pairs turn.
 * Frequency 0 is theta^0 under both; frequency 1 pins the ladder, the partner index the pairing. */
TEST(op_rope_ladder) {
    const int64_t hd = 8, rot = 4;        /* two frequencies, a partial rotary (hd > rot) */
    const float pos = 7.0f;
    for (const char* lad : { "rotary", "head" }) {
        const bool head = lad[0] == 'h';
        const int64_t den = head ? hd : rot;
        const int64_t poff = head ? hd / 2 : rot / 2;   /* where pair i's partner sits */
        T got(RAD_F32, { 1, hd });
        got.f(std::vector<float>(hd, 1.0f));
        T p1(RAD_I32, { 1 }); p1.n({ 7 });
        A a; a.t(got).t(p1).i("M", 1).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 0)
              .d("theta", 100).d("scale", 1).s("mode", "neox").i("rotary_dim", rot)
              .s("ladder", lad);
        CHECK_OK(run("rope", a));
        std::vector<bool> turned(hd, false);
        for (int i = 0; i < rot / 2; ++i) {
            const float inv = 1.0f / std::pow(100.0f, (float)(2 * i) / (float)den);
            const float ang = pos * inv;
            CHECK_NEAR(got.at(i), std::cos(ang) - std::sin(ang), 1e-5);
            CHECK_NEAR(got.at(i + poff), std::sin(ang) + std::cos(ang), 1e-5);
            turned[i] = turned[i + poff] = true;
        }
        for (int d = 0; d < hd; ++d)
            if (!turned[d]) CHECK_EQ(got.at(d), 1.0f);   /* every other channel untouched */
    }
    /* absent ladder == rotary: models that never set it keep their angles bit for bit */
    {
        T got(RAD_F32, { 1, hd });
        got.f(std::vector<float>(hd, 1.0f));
        T p1(RAD_I32, { 1 }); p1.n({ 7 });
        A a; a.t(got).t(p1).i("M", 1).i("head_dim", hd).i("n_head", 1).i("n_head_kv", 0)
              .d("theta", 100).d("scale", 1).s("mode", "neox").i("rotary_dim", rot);
        CHECK_OK(run("rope", a));
        const float ang = pos * (1.0f / std::pow(100.0f, (float)(2 * 1) / (float)rot));
        CHECK_NEAR(got.at(1), std::cos(ang) - std::sin(ang), 1e-5);
    }
}

/* posemb_resample: the vision tower's position table resampled to a grid and written as a table of
 * its own (align_corners=False, edge taps clamped). The oracle below writes the formula out in
 * double, tap by tap, and shares no loop with the kernel. */
static std::vector<float> posemb_table(int64_t Sh, int64_t Sw, int64_t n) {
    std::vector<float> v((size_t)(Sh * Sw * n));
    for (size_t i = 0; i < v.size(); ++i) v[i] = (float)std::sin(0.37 * (double)i + 0.5);
    return v;
}

static std::vector<double> posemb_direct(const std::vector<float>& tab, int64_t Sh, int64_t Sw,
                                         int64_t Th, int64_t Tw, int64_t n) {
    auto axis = [](int64_t i, int64_t S, int64_t T, int64_t* lo, int64_t* hi, double* w1) {
        double c = (double)S * ((double)i + 0.5) / (double)T - 0.5;
        c = std::min(std::max(c, 0.0), (double)(S - 1));
        const int64_t f = (int64_t)std::floor(c);
        *lo = f;
        *hi = std::min<int64_t>(f + 1, S - 1);
        *w1 = c - (double)f;
    };
    std::vector<double> out((size_t)(Th * Tw * n));
    for (int64_t ih = 0; ih < Th; ++ih)
        for (int64_t iw = 0; iw < Tw; ++iw) {
            int64_t h0, h1, w0, w1;
            double fh, fw;
            axis(ih, Sh, Th, &h0, &h1, &fh);
            axis(iw, Sw, Tw, &w0, &w1, &fw);
            for (int64_t c = 0; c < n; ++c) {
                auto at = [&](int64_t h, int64_t w) { return (double)tab[(size_t)((h * Sw + w) * n + c)]; };
                out[(size_t)((ih * Tw + iw) * n + c)] =
                    (1 - fh) * (1 - fw) * at(h0, w0) + (1 - fh) * fw * at(h0, w1) +
                    fh * (1 - fw) * at(h1, w0) + fh * fw * at(h1, w1);
            }
        }
    return out;
}

/* The same grid is the table itself: every coordinate is exactly its own row, so the weights are
 * 1 and 0 and the output is the input bit for bit. */
TEST(op_posemb_resample_same_grid_is_the_table) {
    const int64_t S = 32, n = 3;
    const std::vector<float> tab = posemb_table(S, S, n);
    T table(RAD_F32, {S * S, n}); table.f(tab);
    T y(RAD_F32, {S * S, n}); y.f(std::vector<float>((size_t)(S * S * n), -7.0f));
    CHECK_OK(run("posemb_resample", A().t(table).t(y).i("S_h", S).i("S_w", S).i("T_h", S).i("T_w", S).i("n", n).s("dtype", "f32")));
    for (int64_t i = 0; i < S * S * n; ++i) CHECK_EQ(y.at(i), tab[(size_t)i]);
}

/* One cell: the coordinate is 32 * 0.5 - 0.5 = 15.5 on both axes, so the cell is the mean of the
 * table's four centre rows. */
TEST(op_posemb_resample_one_cell_is_the_centre_four) {
    const int64_t S = 32, n = 2;
    const std::vector<float> tab = posemb_table(S, S, n);
    T table(RAD_F32, {S * S, n}); table.f(tab);
    T y(RAD_F32, {1, n}); y.f({0, 0});
    A a; a.t(table).t(y).i("S_h", S).i("S_w", S).i("T_h", 1).i("T_w", 1).i("n", n).s("dtype", "f32");
    CHECK_OK(run("posemb_resample", a));
    for (int64_t c = 0; c < n; ++c) {
        const double want = 0.25 * ((double)tab[(size_t)((15 * S + 15) * n + c)] +
                                    (double)tab[(size_t)((15 * S + 16) * n + c)] +
                                    (double)tab[(size_t)((16 * S + 15) * n + c)] +
                                    (double)tab[(size_t)((16 * S + 16) * n + c)]);
        CHECK_NEAR(y.at(c), want, 1e-6);
    }
}

/* The shapes the tower draws: a 32 x 32 table onto 15 x 25 (both axes resampled, neither an
 * integer ratio), 103 x 103 (a 4096 px image cut into 40 px cells), 2 x 7 (a strong shrink on one
 * axis), and 1 x 32 (the whole table along one axis). Every cell against the double formula. */
TEST(op_posemb_resample_matches_the_formula_in_double) {
    const int64_t S = 32, n = 4;
    const std::vector<float> tab = posemb_table(S, S, n);
    T table(RAD_F32, {S * S, n}); table.f(tab);
    const int64_t shapes[][2] = { { 15, 25 }, { 103, 103 }, { 2, 7 }, { 1, 32 } };
    for (const auto& g : shapes) {
        const int64_t Th = g[0], Tw = g[1];
        T y(RAD_F32, {Th * Tw, n});
        CHECK_OK(run("posemb_resample", A().t(table).t(y).i("S_h", S).i("S_w", S).i("T_h", Th).i("T_w", Tw).i("n", n).s("dtype", "f32")));
        const std::vector<double> want = posemb_direct(tab, S, S, Th, Tw, n);
        double worst = 0.0;
        for (int64_t i = 0; i < Th * Tw * n; ++i)
            worst = std::max(worst, std::fabs((double)y.at(i) - want[(size_t)i]));
        if (worst > 1e-5) std::fprintf(stderr, "    posemb_resample %lldx%lld: worst %g\n", (long long)Th, (long long)Tw, worst);
        CHECK(worst <= 1e-5);
    }
}

/* bf16 operands: the table is read as stored, the four taps summed in f32, and y rounded once to
 * bf16 (relative error 2^-9 on the output). The oracle reads the same stored table. */
TEST(op_posemb_resample_bf16_rounds_once) {
    const int64_t S = 16, Th = 15, Tw = 25, n = 3;
    T table(RAD_BF16, {S * S, n}); table.f(posemb_table(S, S, n));
    std::vector<float> stored((size_t)(S * S * n));
    for (size_t i = 0; i < stored.size(); ++i) stored[i] = table.at((int64_t)i);
    T y(RAD_BF16, {Th * Tw, n});
    A a; a.t(table).t(y).i("S_h", S).i("S_w", S).i("T_h", Th).i("T_w", Tw).i("n", n).s("dtype", "bf16");
    CHECK_OK(run("posemb_resample", a));
    const std::vector<double> want = posemb_direct(stored, S, S, Th, Tw, n);
    for (int64_t i = 0; i < Th * Tw * n; ++i) CHECK_NEAR(y.at(i), want[(size_t)i], 4e-3 * std::fabs(want[(size_t)i]) + 1e-6);
}

/* Refused as RAD_E_SHAPE: an empty grid, an empty source, a table whose rows are not S_h * S_w,
 * and a width that disagrees with n. */
TEST(op_posemb_resample_refuses_bad_shapes) {
    const int64_t S = 4, n = 2;
    T table(RAD_F32, {S * S, n}); table.f(posemb_table(S, S, n));
    T y(RAD_F32, {9, n});
    {
        A a; a.t(table).t(y).i("S_h", S).i("S_w", S).i("T_h", 0).i("T_w", 3).i("n", n).s("dtype", "f32");
        CHECK_EQ(run("posemb_resample", a), RAD_E_SHAPE);
    }
    {
        A a; a.t(table).t(y).i("S_h", S).i("S_w", S).i("T_h", 3).i("T_w", 0).i("n", n).s("dtype", "f32");
        CHECK_EQ(run("posemb_resample", a), RAD_E_SHAPE);
    }
    {
        A a; a.t(table).t(y).i("S_h", 0).i("S_w", S).i("T_h", 3).i("T_w", 3).i("n", n).s("dtype", "f32");
        CHECK_EQ(run("posemb_resample", a), RAD_E_SHAPE);
    }
    {
        A a; a.t(table).t(y).i("S_h", 3).i("S_w", S).i("T_h", 3).i("T_w", 3).i("n", n).s("dtype", "f32");
        CHECK_EQ(run("posemb_resample", a), RAD_E_SHAPE);
    }
    {
        A a; a.t(table).t(y).i("S_h", S).i("S_w", S).i("T_h", 3).i("T_w", 3).i("n", n + 1).s("dtype", "f32");
        CHECK_EQ(run("posemb_resample", a), RAD_E_SHAPE);
    }
}

/* Aligned corners: a grid's first and last rows and columns sit exactly on the table's, so a
 * corner patch reads one table row whole; an interior one blends four. */
TEST(op_grid_embed) {
    const int64_t side = 3, n = 2;
    std::vector<float> tab((size_t)(side * side * n));
    for (int64_t r = 0; r < side * side; ++r)
        for (int64_t i = 0; i < n; ++i) tab[(size_t)(r * n + i)] = (float)(r * 10 + i);
    T table(RAD_F32, {side * side, n}); table.f(tab);
    /* Three rows of a 5 x 4 grid: the top-left corner, the bottom-right, and (2, 1). */
    T x(RAD_F32, {3, n}); x.f({0, 0,  100, 100,  0, 0});
    T crd(RAD_I32, {4, 3}); crd.n({0, 4, 2,   0, 3, 1,   5, 5, 5,   4, 4, 4});
    CHECK_OK(run("grid_embed", A().t(x).t(table).t(crd).i("M", 3).i("n", n).i("side", side).s("dtype", "f32")));
    CHECK_EQ(x.at(0), 0.0f);  CHECK_EQ(x.at(1), 1.0f);                /* table row 0 */
    CHECK_EQ(x.at(2), 180.0f); CHECK_EQ(x.at(3), 181.0f);             /* 100 + table row 8 */
    /* (2, 1) of 5 x 4 sits at table (1.0, 0.6667): rows 3 and 4 by 1/3 and 2/3. */
    const float want = (30.0f * (1.0f / 3.0f) + 40.0f * (2.0f / 3.0f));
    CHECK_NEAR(x.at(4), want, 1e-4);
}

/* grid_embed_pad: the half-pixel resample with grid_sample's zeros padding. A side-4 table onto
 * rows of an 8 x 8 grid: src(i) = i / 2 - 0.25, so row 0 keeps only the in-range tap 0 (weight
 * 3/4, the tap -1 masked), row 7 only tap 3 at 3/4 (tap 4 masked), and interior rows blend two.
 * Table row h * 4 + w holds (4h + w + 1) and (4h + w + 1) / 2 in its two channels. */
TEST(op_grid_embed_pad_zeroes_taps_beyond_the_table) {
    const int64_t side = 4, n = 2;
    std::vector<float> tab((size_t)(side * side * n));
    for (int64_t r = 0; r < side * side; ++r)
        for (int64_t i = 0; i < n; ++i) tab[(size_t)(r * n + i)] = (float)(r + 1) * (i ? 0.5f : 1.0f);
    T table(RAD_F32, { side * side, n }); table.f(tab);
    /* Rows (0,0), (7,7), (1,3), (4,2), (7,0), (3,7) of the 8 x 8 grid. */
    T x(RAD_F32, { 6, n }); x.f({ 100, 100, 100, 100, 100, 100,
                                  100, 100, 100, 100, 100, 100 });
    T crd(RAD_I32, { 4, 6 });
    crd.n({ 0, 7, 1, 4, 7, 3,   0, 7, 3, 2, 0, 7,   8, 8, 8, 8, 8, 8,   8, 8, 8, 8, 8, 8 });
    A a; a.t(x).t(table).t(crd).i("M", 6).i("n", n).i("side", side).s("dtype", "f32");
    CHECK_OK(run("grid_embed_pad", a));
    /* Hand-computed: joint weight = the product of the axes' in-range hat weights (the off-table
     * tap contributes nothing), v(h,w) = 4h + w + 1; channel 1 holds v / 2, x starts at 100. */
    /* (0,0): both axes tap 0 only, at 3/4 each -> 9/16 * 1 = 0.5625. */
    /* (7,7): both axes tap 3 only at 3/4 -> 9/16 * 16 = 9. */
    /* (1,3): rows 0,1 at 3/4, 1/4; cols 1,2 at 3/4, 1/4 -> 3.25.
       (4,2): rows 1,2 at 1/4, 3/4; cols 0,1 at 1/4, 3/4 -> 8.75. */
    /* (7,0): row tap 3 at 3/4 (tap 4 masked), col tap 0 at 3/4 (tap -1 masked) -> 9/16 * 13 = 7.3125. */
    /* (3,7): rows 1,2; col tap 3 at 3/4 (tap 4 masked) -> 9/16 * 8 + 3/16 * 12 = 6.75. */
    const float want[6] = { 0.5625f, 9.0f, 3.25f, 8.75f, 7.3125f, 6.75f };
    for (int64_t m = 0; m < 6; ++m) {
        CHECK_NEAR(x.at(m * n), 100.0f + want[m], 1e-5);
        CHECK_NEAR(x.at(m * n + 1), 100.0f + want[m] * 0.5f, 1e-5);
    }
}

/* A grid no larger than the table never masks a tap, and at scale 1 the half-pixel form reads
 * each row whole: a 4 x 4 grid on the side-4 table is the table itself. */
TEST(op_grid_embed_pad_in_range_reads_the_table) {
    const int64_t side = 4, n = 1;
    std::vector<float> tab((size_t)(side * side));
    for (int64_t r = 0; r < side * side; ++r) tab[(size_t)r] = (float)(r + 1);
    T table(RAD_F32, { side * side, n }); table.f(tab);
    T x(RAD_F32, { 2, n }); x.f({ 0, 0 });
    T crd(RAD_I32, { 4, 2 }); crd.n({ 2, 3,   1, 2,   4, 4,   4, 4 });
    A a; a.t(x).t(table).t(crd).i("M", 2).i("n", n).i("side", side).s("dtype", "f32");
    CHECK_OK(run("grid_embed_pad", a));
    CHECK_NEAR(x.at(0), 10.0f, 1e-6);   /* table row 2 * 4 + 1 = 10 */
    CHECK_NEAR(x.at(1), 15.0f, 1e-6);   /* table row 3 * 4 + 2 = 15 */
}

/* window_order: the permutation, its inverse, the rope positions and every cuw boundary, checked
 * against an in-test reference that sorts the patches by (segment, window row, window column,
 * raster) -- no arithmetic shared with the slot formula. The grids are laid out segment by
 * segment, each a raster gh x gw block. */
namespace {

struct WinCase {
    std::vector<std::pair<int64_t, int64_t>> grids;   /* (height, width) per segment */
    int64_t window;
};

/* Builds the case, runs the op, checks the outputs against the sort reference and the hand-derived
 * cuw boundaries. Returns the number of disagreements. */
int64_t run_window_case(const char* name, const WinCase& c, const std::vector<int64_t>& cuw_want,
                        std::vector<int64_t>* idx_out = nullptr) {
    int64_t P = 0;
    std::vector<int64_t> cu{ 0 };
    for (const auto& g : c.grids) { P += g.first * g.second; cu.push_back((int64_t)P); }
    std::vector<int64_t> crd(4 * (size_t)P, 0);
    struct Ord { int64_t seg, wr, wc, r, cc, p; };
    std::vector<Ord> ord;
    for (size_t s = 0; s < c.grids.size(); ++s) {
        const int64_t base = s ? cu[s] : 0;
        for (int64_t r = 0; r < c.grids[s].first; ++r)
            for (int64_t q = 0; q < c.grids[s].second; ++q) {
                const int64_t p = base + r * c.grids[s].second + q;
                crd[(size_t)p] = (int32_t)r;
                crd[(size_t)P + (size_t)p] = (int32_t)q;
                crd[2 * (size_t)P + (size_t)p] = (int32_t)c.grids[s].first;
                crd[3 * (size_t)P + (size_t)p] = (int32_t)c.grids[s].second;
                ord.push_back({ (int64_t)s, c.window > 0 ? r / c.window : 0,
                                c.window > 0 ? q / c.window : 0, r, q, p });
            }
    }
    std::stable_sort(ord.begin(), ord.end(), [](const Ord& l, const Ord& r) {
        if (l.seg != r.seg) return l.seg < r.seg;
        if (l.wr != r.wr) return l.wr < r.wr;
        if (l.wc != r.wc) return l.wc < r.wc;
        if (l.r != r.r) return l.r < r.r;
        return l.cc < r.cc;
    });
    T crd_t(RAD_I32, { 4, P }); crd_t.n(crd);
    T cu_t(RAD_I32, { 1, (int64_t)cu.size() }); cu_t.n(cu);
    T idx(RAD_I32, { 1, P }); T inv(RAD_I32, { 1, P });
    T pos(RAD_I32, { 2, P }); T cuw(RAD_I32, { 1, P + 1 });
    CHECK_OK(run("window_order", A().t(crd_t).t(cu_t).t(idx).t(inv).t(pos).t(cuw).i("M", P).i("window", c.window)));
    int64_t bad = 0;
    for (int64_t slot = 0; slot < P; ++slot) {
        const int64_t src = idx.iat(slot), want = ord[(size_t)slot].p;
        if (src != want) { ++bad; fprintf(stderr, "  %s: idx[%lld] %lld want %lld\n", name,
                                          (long long)slot, (long long)src, (long long)want); }
        if (inv.iat(want) != slot) ++bad;
        if (idx.iat(inv.iat(slot)) != slot) ++bad;   /* idx and inv are inverses */
        /* pos: (col + 1, row + 1) of the slot's source patch, read off the reference's order. */
        if (pos.iat(slot) != ord[(size_t)slot].cc + 1) ++bad;
        if (pos.iat(P + slot) != ord[(size_t)slot].r + 1) ++bad;
    }
    for (size_t i = 0; i < cuw_want.size(); ++i)
        if (cuw.iat((int64_t)i) != cuw_want[i]) {
            ++bad;
            fprintf(stderr, "  %s: cuw[%zu] %lld want %lld\n", name, i,
                    (long long)cuw.iat((int64_t)i), (long long)cuw_want[i]);
        }
    if (idx_out) for (int64_t i = 0; i < P; ++i) idx_out->push_back(idx.iat(i));
    // Narrow a larger arena exactly as the encoder does. Padding must stay untouched.
    const int64_t pitch = P + 17;
    T view(RAD_I32, { 2, pitch });
    view.t.shape[1] = P;
    CHECK_OK(run("window_order", A().t(crd_t).t(cu_t).t(idx).t(inv).t(view).t(cuw)
                                     .i("M", P).i("window", c.window)));
    for (int64_t k = 0; k < 2; ++k)
        for (int64_t p = 0; p < pitch; ++p)
            if (view.iat(k * pitch + p) != (p < P ? pos.iat(k * P + p) : 0)) ++bad;
    int64_t count = 1;
    while (cuw_want.at(count - 1) != P) ++count;
    T compact(RAD_I32, { count });
    CHECK_OK(run("window_order", A().t(crd_t).t(cu_t).t(idx).t(inv).t(view).t(compact)
                                     .i("M", pitch).i("window", c.window)));
    for (int64_t i = 0; i < count; ++i)
        if (compact.iat(i) != cuw_want[i]) ++bad;
    compact.t.shape[0] = count - 1;
    CHECK_EQ(run("window_order", A().t(crd_t).t(cu_t).t(idx).t(inv).t(view).t(compact)
                                     .i("M", pitch).i("window", c.window)), RAD_E_SHAPE);
    return bad;
}

}  /* namespace */

/* One 48 x 40 segment, window 32: windows 32 x 32, 32 x 8, 16 x 32, 16 x 8 -- ragged right and
 * bottom. The first patch of the second window is row 0, column 32, patch 256. */
TEST(op_window_order_ragged_segment) {
    std::vector<int64_t> gather;
    const int64_t bad = run_window_case(
        "48x40 w32", { { { 48, 40 } }, 32 }, { 0, 1024, 1280, 1792, 1920, 1920, 1920 }, &gather);
    CHECK_EQ(bad, 0LL);
    CHECK_EQ(gather[0], 0LL);
    CHECK_EQ(gather[1024], 32LL);    /* window (0,1) starts at row 0, column 32: patch 32 */
    CHECK_EQ(gather[1920 - 1], 48 * 40 - 1LL);
}

/* Video-style: two segments back to back, windows never across the segment boundary. */
TEST(op_window_order_two_segments) {
    const int64_t bad = run_window_case(
        "two segments w16", { { { 32, 32 }, { 16, 16 } }, 16 },
        { 0, 256, 512, 768, 1024, 1280, 1280, 1280, 1280 });
    CHECK_EQ(bad, 0LL);
}

/* Window-divisible: every window exactly window x window. */
TEST(op_window_order_divisible) {
    const int64_t bad = run_window_case(
        "16x24 w8", { { { 16, 24 } }, 8 }, { 0, 64, 128, 192, 256, 320, 384, 384 });
    CHECK_EQ(bad, 0LL);
}

/* window 0: the identity, cuw = cu, the rope positions still swapped and offset by one. */
TEST(op_window_order_window_zero_is_the_identity) {
    const int64_t P = 9 * 7 + 5 * 5;
    std::vector<int64_t> gather;
    const int64_t bad = run_window_case("identity w0", { { { 9, 7 }, { 5, 5 } }, 0 },
                                        { 0, 63, 88, 88 }, &gather);
    CHECK_EQ(bad, 0LL);
    for (int64_t i = 0; i < P; ++i) CHECK_EQ(gather[(size_t)i], i);
}

TEST(op_qk_norm_rope) {
    /* At position 0 the rotation is the identity, so this isolates the per-head RMS norm. */
    T qkv(RAD_F32, {1, 6}); qkv.f({3, 4,  3, 4,  7, 7});
    T pos(RAD_I32, {1});    pos.n({0});
    T qw(RAD_F32, {2});     qw.f({1, 1});
    T kw(RAD_F32, {2});     kw.f({2, 2});
    A a; a.t(qkv).t(pos).t(qw).t(kw).i("M", 1).i("head_dim", 2).i("n_head", 1).i("n_head_kv", 1)
          .d("theta", 10000).d("eps", 0);
    CHECK_OK(run("qk_norm_rope", a));
    const float rms = std::sqrt((9.0f + 16.0f) / 2.0f);   /* 3.5355339 */
    check_near(qkv, {3.0f / rms, 4.0f / rms, 2.0f * 3.0f / rms, 2.0f * 4.0f / rms}, 1e-6);
    CHECK_EQ(qkv.at(4), 7.0f);
}

/* qk_norm_rope `axial`: NeoX pairs (i, i + rot/2), section c's frequencies turned by position
 * component c on its own ladder (one pair a section here, so theta^0 = 1). Positions are f32
 * [C, M] and read as they are. q's gain 2 plus wadd 1 scales its normed row by 3; k has no gain,
 * which is a unit gain without wadd. Every head is [1, -1, 1, -1] (rms 1); v is left alone. */
TEST(qk_norm_rope_axial_turns_each_section_by_its_component) {
    T qkv(RAD_F32, {1, 12}); qkv.f({1, -1, 1, -1,  1, -1, 1, -1,  7, 7, 7, 7});
    T pos(RAD_F32, {2, 1}); pos.f({0.5f, -1.25f});
    T qw(RAD_F32, {4}); qw.f({2, 2, 2, 2});
    CHECK_OK(run("qk_norm_rope", A().t(qkv).t(pos).t(qw).tnull().i("M", 1).i("head_dim", 4).i("n_head", 1)
          .i("n_head_kv", 1).d("theta", 100).d("eps", 0).d("wadd", 1).s("mode", "axial")
          .i("rotary_dim", 4).s("sections", "1 1")));
    const double ca = std::cos(0.5), sa = std::sin(0.5), cb = std::cos(-1.25), sb = std::sin(-1.25);
    /* q pairs (0, 2) at 0.5 over (3, 3) and (1, 3) at -1.25 over (-3, -3). */
    CHECK_NEAR(qkv.at(0), 3 * ca - 3 * sa, 1e-5);
    CHECK_NEAR(qkv.at(2), 3 * sa + 3 * ca, 1e-5);
    CHECK_NEAR(qkv.at(1), -3 * cb + 3 * sb, 1e-5);
    CHECK_NEAR(qkv.at(3), -3 * sb - 3 * cb, 1e-5);
    CHECK_NEAR(qkv.at(4), ca - sa, 1e-6);
    CHECK_NEAR(qkv.at(6), sa + ca, 1e-6);
    CHECK_NEAR(qkv.at(5), -cb + sb, 1e-6);
    CHECK_NEAR(qkv.at(7), -sb - cb, 1e-6);
    for (int i = 8; i < 12; ++i) CHECK_EQ(qkv.at(i), 7.0f);
}

/* Rank-1 positions in `axial` are every component at once, still on the section ladders: with
 * sections "1 1" both pairs turn by the position itself (2), where neox at theta 100 would turn
 * the second by 2 * 100^(-1/2) = 0.2. `rotary_dim` 0 is the norm alone and takes no positions:
 * [3, 4, 0, 0] / 2.5 and [2, 2, 2, 2] / 2. */
TEST(qk_norm_rope_axial_rank1_and_the_norm_alone) {
    T qkv(RAD_F32, {1, 4}); qkv.f({1, -1, 1, -1});
    T pos(RAD_I32, {1}); pos.n({2});
    CHECK_OK(run("qk_norm_rope", A().t(qkv).t(pos).tnull().tnull().i("M", 1).i("head_dim", 4).i("n_head", 1)
          .i("n_head_kv", 0).d("theta", 100).d("eps", 0).s("mode", "axial").i("rotary_dim", 4)
          .s("sections", "1 1")));
    const double c = std::cos(2.0), s = std::sin(2.0);
    CHECK_NEAR(qkv.at(0), c - s, 1e-6);  CHECK_NEAR(qkv.at(2), s + c, 1e-6);
    CHECK_NEAR(qkv.at(1), -c + s, 1e-6); CHECK_NEAR(qkv.at(3), -s - c, 1e-6);

    T q2(RAD_F32, {2, 4}); q2.f({3, 4, 0, 0,  2, 2, 2, 2});
    CHECK_OK(run("qk_norm_rope", A().t(q2).tnull().tnull().tnull().i("M", 2).i("head_dim", 4).i("n_head", 1)
          .i("n_head_kv", 0).d("theta", 100).d("eps", 0).i("rotary_dim", 0)));
    CHECK_NEAR(q2.at(0), 1.2f, 1e-6); CHECK_NEAR(q2.at(1), 1.6f, 1e-6);
    CHECK_EQ(q2.at(2), 0.0f); CHECK_EQ(q2.at(3), 0.0f);
    for (int i = 4; i < 8; ++i) CHECK_NEAR(q2.at(i), 1.0f, 1e-6);

    /* A rotation without positions is refused. */
    CHECK_EQ(run("qk_norm_rope", A().t(q2).tnull().tnull().tnull().i("M", 2).i("head_dim", 4).i("n_head", 1)
           .i("n_head_kv", 0).d("theta", 100).d("eps", 0)), RAD_E_INVAL);
}

/* rope reads an f32 `positions` as it is, divided by `scale`: 0.75 / 0.5 = 1.5 and -0.3 / 0.5;
 * an integer one stays integer, 3 / 2 = 1.5. */
TEST(rope_reads_f32_positions_as_fractions) {
    T qkv(RAD_F32, {2, 2}); qkv.f({1, 0, 1, 0});
    T pos(RAD_F32, {2}); pos.f({0.75f, -0.3f});
    CHECK_OK(run("rope", A().t(qkv).t(pos).i("M", 2).i("head_dim", 2).i("n_head", 1).i("n_head_kv", 0)
          .d("theta", 10000).d("scale", 0.5).s("mode", "neox")));
    CHECK_NEAR(qkv.at(0), std::cos(1.5), 1e-6); CHECK_NEAR(qkv.at(1), std::sin(1.5), 1e-6);
    CHECK_NEAR(qkv.at(2), std::cos(-0.6), 1e-6); CHECK_NEAR(qkv.at(3), std::sin(-0.6), 1e-6);

    T q2(RAD_F32, {1, 2}); q2.f({1, 0});
    T p2(RAD_I32, {1}); p2.n({3});
    CHECK_OK(run("rope", A().t(q2).t(p2).i("M", 1).i("head_dim", 2).i("n_head", 1).i("n_head_kv", 0)
          .d("theta", 10000).d("scale", 2.0).s("mode", "neox")));
    CHECK_NEAR(q2.at(0), std::cos(1.5), 1e-6); CHECK_NEAR(q2.at(1), std::sin(1.5), 1e-6);
}

/* ================================================================== mixture of experts */
TEST(op_router_topk) {
    T lg(RAD_F32, {1, 4}); lg.f({1, 2, 3, 0});
    T ids(RAD_I32, {1, 2}), w(RAD_F32, {1, 2});
    A a; a.t(lg).t(ids).t(w).i("M", 1).i("n_expert", 4).i("top_k", 2).i("norm", 0)
          .s("dtype", "f32");
    CHECK_OK(run("router_topk", a));
    CHECK_EQ(ids.iat(0), 2LL);
    CHECK_EQ(ids.iat(1), 1LL);
    const float sum = std::exp(1.0f - 3.0f) + std::exp(2.0f - 3.0f) + 1.0f + std::exp(-3.0f);
    CHECK_NEAR(w.at(0), 1.0f / sum, 1e-6);
    CHECK_NEAR(w.at(1), std::exp(-1.0f) / sum, 1e-6);

    /* Renormalised, the kept pair is the softmax of {3, 2}, i.e. sigmoid(1) and its complement, a
     * number this test can state exactly. */
    T ids2(RAD_I32, {1, 2}), w2(RAD_F32, {1, 2});
    CHECK_OK(run("router_topk", A().t(lg).t(ids2).t(w2).i("M", 1).i("n_expert", 4).i("top_k", 2).i("norm", 1)
          .s("dtype", "f32")));
    CHECK_NEAR(w2.at(0), 0.73105858f, 1e-6);
    CHECK_NEAR(w2.at(1), 0.26894142f, 1e-6);
}

TEST(op_router_gemm_topk_scatter) {
    /* THE GATE-ABSENT FORM: the plugin-owned shared arm issues the gate itself, so the fused op
     * resolves with `gate_b` and `gate` as NULL SLOTS. Two tokens, three columns, four experts,
     * top-two. */
    const int64_t M = 2, K = 3, ne = 4, k = 2;
    T x(RAD_F32, {M, K});   x.f({1, 0, 0,   0, 1, 0});
    T w(RAD_F32, {ne, K});  w.f({1, 0, 0,   0, 2, 0,   0, 0, 3,   1, 1, 0});
    T lg(RAD_F32, {M, ne});
    T ids(RAD_I32, {M, k}), ew(RAD_F32, {M, k});
    T sorted(RAD_I32, {M * k}), eoff(RAD_I32, {ne + 1}), ecnt(RAD_I32, {ne});
    A a; a.t(x).t(w).tnull().t(lg).t(ids).t(ew).t(sorted).t(eoff).t(ecnt).tnull()
          .i("M", M).i("K", K).i("n_expert", ne).i("n_local", ne).i("top_k", k).i("norm", 0)
          .s("dtype", "f32").i("expert_base", 0);
    CHECK_OK(run("router_gemm_topk_scatter", a));
    /* Row 0: logits {1, 0, 0, 1} -- experts 0 and 3 tie at 1, the LOWER id is selected first,
     * then 3; row 1: {0, 2, 0, 1} -- 1 at 2, then 3 at 1. */
    CHECK_EQ(ids.iat(0), 0LL); CHECK_EQ(ids.iat(1), 3LL);
    CHECK_EQ(ids.iat(2), 1LL); CHECK_EQ(ids.iat(3), 3LL);
    CHECK_NEAR(lg.at(3), 1.0f, 1e-6);
    CHECK_NEAR(lg.at(5), 2.0f, 1e-6);
    /* The sort: expert 0 has slot 0, expert 1 slot 2, expert 3 slots 1 and 3 -- sorted by pair. */
    CHECK_EQ(eoff.iat(0), 0LL); CHECK_EQ(eoff.iat(1), 1LL); CHECK_EQ(eoff.iat(2), 2LL);
    CHECK_EQ(eoff.iat(3), 2LL); CHECK_EQ(eoff.iat(4), 4LL);
    CHECK_EQ(sorted.iat(0), 0LL); CHECK_EQ(sorted.iat(1), 2LL);
    CHECK_EQ(sorted.iat(2), 1LL); CHECK_EQ(sorted.iat(3), 3LL);
    CHECK_NEAR(ew.at(0) + ew.at(1),
               (std::exp(0.0f) + std::exp(0.0f)) /
                   (2.0f * std::exp(0.0f) + 2.0f * std::exp(-1.0f)), 1e-5);

    /* THE GATE PRESENT: `gate` = x @ gate_b^T at N = 1, beside the router, over the same x. */
    T gb(RAD_F32, {1, K}); gb.f({2, 3, 0});
    T gate(RAD_F32, {M, 1});
    T lg2(RAD_F32, {M, ne});
    T ids2(RAD_I32, {M, k}), ew2(RAD_F32, {M, k});
    T sorted2(RAD_I32, {M * k}), eoff2(RAD_I32, {ne + 1}), ecnt2(RAD_I32, {ne});
    CHECK_OK(run("router_gemm_topk_scatter", A().t(x).t(w).t(gb).t(lg2).t(ids2).t(ew2).t(sorted2).t(eoff2).t(ecnt2).t(gate)
          .i("M", M).i("K", K).i("n_expert", ne).i("n_local", ne).i("top_k", k).i("norm", 1)
          .s("dtype", "f32").i("expert_base", 0)));
    CHECK_NEAR(gate.at(0), 2.0f, 1e-6);
    CHECK_NEAR(gate.at(1), 3.0f, 1e-6);
    CHECK_NEAR(ew2.at(0) + ew2.at(1), 1.0f, 1e-6);   /* renormalised to sum to one */
}

TEST(op_router_sigmoid_gemm_topk_scatter) {
    const int64_t M = 2, K = 3, ne = 4, k = 2;
    T x(RAD_BF16, {M, K});  x.f({1, 0, 0,   0, 1, 0});
    T w(RAD_BF16, {ne, K}); w.f({1, 0, 0,   0, 2, 0,   0, 0, 3,   1, 1, 0});
    T bias(RAD_F32, {ne});  bias.f({0.0f, 0.5f, 0.0f, 0.25f});
    T lg(RAD_F32, {M, ne});
    T ids(RAD_I32, {M, k}), ew(RAD_F32, {M, k});
    T sorted(RAD_I32, {M * k}), eoff(RAD_I32, {ne + 1}), ecnt(RAD_I32, {ne}), inv(RAD_I32, {M * k});
    CHECK_OK(run("router_sigmoid_gemm_topk_scatter",
                 A().t(x).t(w).t(bias).t(lg).t(ids).t(ew).t(sorted).t(eoff).t(ecnt).t(inv)
                    .i("M", M).i("K", K).i("n_expert", ne).i("n_local", ne).i("top_k", k)
                    .i("norm", 1).d("route_scale", 3.16).s("dtype", "bf16").i("expert_base", 0)));
    CHECK_NEAR(lg.at(0), 1.0f, 1e-5);
    CHECK_NEAR(lg.at(3), 1.0f, 1e-5);
    CHECK_NEAR(lg.at(5), 2.0f, 1e-5);
    /* Row 0: logits {1, 0, 0, 1}, bias {0, 0.5, 0, 0.25} -> sigmoid(0)+0.5=1.0 > sigmoid(1)+0.25=0.981. */
    CHECK_EQ(ids.iat(0), 1LL); CHECK_EQ(ids.iat(1), 3LL);
    /* Row 1: logits {0, 2, 0, 1}, bias {0, 0.5, 0, 0.25} -> experts 1 then 3. */
    CHECK_EQ(ids.iat(2), 1LL); CHECK_EQ(ids.iat(3), 3LL);
    CHECK_NEAR(ew.at(0) + ew.at(1), 3.16f, 1e-5);
    CHECK_NEAR(ew.at(2) + ew.at(3), 3.16f, 1e-5);
    /* Inverse maps each slot to its position in sorted_tok. */
    for (int64_t p = 0; p < M * k; ++p) CHECK_EQ(inv.iat(sorted.iat(p)), p);

    /* Optional bias and inverse absent. */
    T lg2(RAD_F32, {M, ne}), ids2(RAD_I32, {M, k}), ew2(RAD_F32, {M, k});
    T sorted2(RAD_I32, {M * k}), eoff2(RAD_I32, {ne + 1}), ecnt2(RAD_I32, {ne});
    CHECK_OK(run("router_sigmoid_gemm_topk_scatter",
                 A().t(x).t(w).tnull().t(lg2).t(ids2).t(ew2).t(sorted2).t(eoff2).t(ecnt2).tnull()
                    .i("M", M).i("K", K).i("n_expert", ne).i("n_local", ne).i("top_k", k)
                    .i("norm", 0).d("route_scale", 1.0).s("dtype", "bf16").i("expert_base", 0)));
    CHECK_EQ(ids2.iat(0), 0LL); CHECK_EQ(ids2.iat(1), 3LL);
}

/* The four-class grouped GEMM: expert e is entry e / 4 of class e % 4, each class at its own
 * width, and a narrower class's columns past its width are zero. Ten experts, so classes 0 and 1
 * hold three and 2 and 3 hold two (the shape of a layer with 510 quantised experts), and class 1
 * is the wide one, as on rank 1. Every value is a small integer, so the sums are exact. */
TEST(op_moe_gemm_q_mod4) {
    const int64_t K = 3, top_k = 2, M = 3, ne = 10;
    const int64_t Nq[4] = { 2, 4, 2, 2 };
    auto wv = [](int64_t e, int64_t n, int64_t k) { return (float)(e * 100 + n * 10 + k); };
    std::vector<T> w, ws;
    w.reserve(4);
    ws.reserve(4);
    for (int q = 0; q < 4; ++q) {
        const int64_t cnt = (ne + 3 - q) / 4;
        w.emplace_back(RAD_F32, std::vector<int64_t>{ cnt, Nq[q], K });
        std::vector<float> v;
        for (int64_t j = 0; j < cnt; ++j)
            for (int64_t n = 0; n < Nq[q]; ++n)
                for (int64_t k = 0; k < K; ++k) v.push_back(wv(q + 4 * j, n, k));
        w.back().f(v);
        /* One unit scale per expert: the arithmetic under test is which weight a row reads. */
        ws.emplace_back(RAD_F32, std::vector<int64_t>{ cnt, 1, 1 });
        ws.back().f(std::vector<float>((size_t)cnt, 1.0f));
    }
    T act(RAD_F32, {M, K});
    act.f({ 1, 2, 3,  4, 5, 6,  7, 8, 9 });
    T as(RAD_F32, {M, 1});
    as.f({ 1, 1, 1 });
    /* Rows by expert: 1 owns rows 0-1, 2 row 2, 6 row 3, 9 rows 4-5, the rest none. */
    const std::vector<int64_t> eoff = { 0, 0, 2, 3, 3, 3, 3, 4, 4, 4, 6 };
    const std::vector<int64_t> flat = { 0, 2, 1, 4, 3, 5 };
    T sorted(RAD_I32, {6}); sorted.n(flat);
    T off(RAD_I32, {ne + 1}); off.n(eoff);
    T y(RAD_F32, {6, 4});
    A a;
    a.t(act).t(as).t(w[0]).t(ws[0]).t(sorted).t(off).t(w[1]).t(ws[1]).t(w[2]).t(ws[2]).t(w[3])
     .t(ws[3]).t(y)
     .i("M", M).i("N", Nq[0]).i("K", K).i("N_1", Nq[1]).i("K_1", K).i("N_2", Nq[2]).i("K_2", K)
     .i("N_3", Nq[3]).i("K_3", K).i("n_expert", ne).i("top_k", top_k).s("a_order", "token")
     .s("dtype", "f32");
    CHECK_OK(run("moe_gemm_q_mod4", a));
    for (int64_t i = 0; i < 6; ++i) {
        int64_t e = 0;
        while (eoff[(size_t)(e + 1)] <= i) ++e;
        const int64_t tok = flat[(size_t)i] / top_k;
        for (int64_t n = 0; n < 4; ++n) {
            float want = 0.0f;
            if (n < Nq[e % 4])
                for (int64_t k = 0; k < K; ++k) want += act.at(tok * K + k) * wv(e, n, k);
            CHECK_EQ(y.at(i * 4 + n), want);
        }
    }
}

/* w6nl64a8h through the grouped GEMM: two experts whose relaid u6 codes index one 64-entry table,
 * each weight its level times an E4M3 scale per (row, 64 of K) and the f32 level above it. */
TEST(op_moe_gemm_q_reads_six_bit_codebook_experts) {
    constexpr int64_t N = 2, K = 128;
    T codes0(RAD_U6, {N, K}), codes1(RAD_U6, {N, K});
    T table(RAD_F32, {1, 64}), scale(RAD_F8E4M3, {N, 2}), level(RAD_F32, {1, 1});
    std::vector<float> levels(64);
    for (int c = 0; c < 64; ++c) levels[(size_t)c] = c < 32 ? (float)(c + 1) : (float)(31 - c);
    table.f(levels); scale.f({ 1, 2, 2, 1 }); level.f({ 0.5f });
    for (int64_t n = 0; n < N; ++n) for (int64_t k = 0; k < K; ++k) {
        const int base = (int)((k % 32 + (k / 64) * 32 + n * 5) % 64);
        rad_store_code(codes0.mem.data() + n * (K * 6 / 8), RAD_U6, k, base);
        rad_store_code(codes1.mem.data() + n * (K * 6 / 8), RAD_U6, k, (base + 3) % 64);
    }
    RadEncoding enc{};
    rad_enc_clear(&enc);
    rad_enc_copy_str(enc.scheme, "affine");
    rad_enc_copy_str(enc.transform, "fwht128");
    rad_enc_add_plane(&enc, "codes", RAD_U6, 1, 1);
    rad_enc_add_plane(&enc, "scale", RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&enc, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&enc, "table", RAD_F32, 1, 64);
    const int cs[] = { 0, 3 }, ss[] = { 1, 2 };
    RadTensor cp0[] = { codes0.t, table.t }, cp1[] = { codes1.t, table.t }, sp[] = { scale.t, level.t };
    RadLayout cl{}, sl{};
    REQUIRE_EQ(rad_planes_layout(&enc, cs, cp0, 2, &cl), RAD_OK);
    REQUIRE_EQ(rad_planes_layout(&enc, ss, sp, 2, &sl), RAD_OK);
    std::vector<uint8_t> even((size_t)cl.bytes), odd((size_t)cl.bytes), scales((size_t)sl.bytes);
    REQUIRE_EQ(rad_planes_relayout(&enc, cs, cp0, 2, even.data(), cl.bytes), RAD_OK);
    REQUIRE_EQ(rad_planes_relayout(&enc, cs, cp1, 2, odd.data(), cl.bytes), RAD_OK);
    REQUIRE_EQ(rad_planes_relayout(&enc, ss, sp, 2, scales.data(), sl.bytes), RAD_OK);
    T input(RAD_F32, {2, K}), as(RAD_F32, {2, 1}), sorted(RAD_I32, {2});
    T off(RAD_I32, {3}), out(RAD_F32, {2, N});
    T w0(RAD_U6, {1, N, K}), w1(RAD_U6, {1, N, K});
    T s0(RAD_F8E4M3, {1, N, K}), s1(RAD_F8E4M3, {1, N, K});
    input.f(std::vector<float>((size_t)(2 * K), 1.0f)); as.f({1, 1});
    sorted.n({0, 1}); off.n({0, 1, 2});
    A a;
    a.t(input).t(as).t(w0).t(s0).t(sorted).t(off).t(w1).t(s1).t(out)
     .i("M", 2).i("N", N).i("K", K).i("n_expert", 2).i("top_k", 1).i("group", 128)
     .s("a_order", "token").s("dtype", "w6nl64a8h");
    void* p0[] = { even.data() }, *p1[] = { odd.data() }, *ps[] = { scales.data() };
    a.ts[2].data = p0; a.ts[3].data = ps; a.ts[6].data = p1; a.ts[7].data = ps;
    for (int i : { 2, 3, 6, 7 }) a.ts[(size_t)i].stride[0] = 0;
    REQUIRE_EQ(run("moe_gemm_q", a), RAD_OK);
    for (int e = 0; e < 2; ++e) for (int n = 0; n < N; ++n) {
        float want = 0;
        for (int k = 0; k < K; ++k) {
            const int code = ((k % 32 + (k / 64) * 32 + n * 5) + e * 3) % 64;
            const float subscale = n == 0 ? (k < 64 ? 1.0f : 2.0f) : (k < 64 ? 2.0f : 1.0f);
            want += levels[(size_t)code] * subscale * 0.5f;
        }
        CHECK_EQ(out.at(e * N + n), want);
    }
}

/* The weight scale grid is the one the dtype names, in both grouped GEMMs: 128x128 tiles for block
 * fp8; for four-bit experts one scale per row per K group of 128 (w4a8/w4a8h/w4nla8h), 64
 * (w4nl64a8h/w5nl64a8h) or 32 (w4nl32a8h). The oracle inverts a relaid weight into exactly this
 * description (core/runtime/oracle.cpp). The final case is one last-class expert at K = 128 whose
 * 64-wide halves scale by 2 and 3 under one 0.5 activation scale; any other grid reads differently. */
TEST(op_moe_gemm_q_scale_grid_by_dtype) {
    struct Want { const char* dt; int64_t rows, cols; };
    /* N 256, K 512, group 128; the last class at N 128, K 256. */
    const Want wants[] = { { "fp8a8", 2, 4 },      { "w4a8", 256, 4 },     { "w4a8h", 256, 4 },
                           { "w4nla8h", 256, 4 },  { "w4nl64a8h", 256, 8 }, { "w5nl64a8h", 256, 8 },
                           { "w6nl64a8h", 256, 8 }, { "w4nl32a8h", 256, 16 }, { "mxfp4a8", 256, 16 } };
    for (const char* op : { "moe_gemm_q", "moe_gemm_q_mod4" }) {
        const RadKernelInfo* k = kern(op);
        REQUIRE(k != nullptr && k->opd_shape != nullptr);
        const bool four = std::strcmp(op, "moe_gemm_q_mod4") == 0;
        const int last = four ? 11 : 7;
        for (const Want& w : wants) {
            A a;
            a.i("M", 2).i("N", 256).i("K", 512).i("n_expert", 8).i("top_k", 2).i("group", 128)
             .s("a_order", "token").s("dtype", w.dt);
            if (four) a.i("N_3", 128).i("K_3", 256);
            else      a.i("N_odd", 128).i("K_odd", 256);
            const RadArgs* r = a.get();
            RadOpdDesc d{}, dl{};
            REQUIRE_EQ(k->opd_shape(r->p, r->n_p, 3, &d), RAD_OK);
            REQUIRE_EQ(k->opd_shape(r->p, r->n_p, last, &dl), RAD_OK);
            CHECK_EQ(d.dtype, !std::strcmp(w.dt, "mxfp4a8") ? (uint32_t)RAD_U8 : (uint32_t)RAD_BF16);
            CHECK_EQ(d.rank, 3u);
            CHECK_EQ(d.shape[0], four ? 2LL : 4LL);
            if (d.shape[1] != w.rows || d.shape[2] != w.cols)
                std::fprintf(stderr, "    %s at %s: w_scale [%lld, %lld], want [%lld, %lld]\n", op,
                             w.dt, (long long)d.shape[1], (long long)d.shape[2],
                             (long long)w.rows, (long long)w.cols);
            CHECK_EQ(d.shape[1], w.rows);
            CHECK_EQ(d.shape[2], w.cols);
            /* the last class at its own geometry, on the same grid */
            CHECK_EQ(dl.shape[1], w.rows == 2 ? 1LL : 128LL);
            CHECK_EQ(dl.shape[2], w.cols / 2);
        }
    }

    for (const char* op : { "moe_gemm_q", "moe_gemm_q_mod4" }) {
        const RadKernelInfo* k = kern(op);
        REQUIRE(k != nullptr && k->opd_shape != nullptr);
        const bool four = std::strcmp(op, "moe_gemm_q_mod4") == 0;
        const int ncls = four ? 4 : 2, ne = ncls, n_opd = four ? 13 : 9;
        auto params = [&](A& x) {
            x.i("M", 1).i("N", 2).i("K", 128).i("n_expert", ne).i("top_k", 1).i("group", 128)
             .s("a_order", "token").s("dtype", "w4nl64a8h");
        };
        A p;
        params(p);
        const RadArgs* pr = p.get();
        std::deque<T> opd;
        for (int i = 0; i < n_opd; ++i) {
            RadOpdDesc d{};
            REQUIRE_EQ(k->opd_shape(pr->p, pr->n_p, i, &d), RAD_OK);
            opd.emplace_back(d.dtype, std::vector<int64_t>(d.shape, d.shape + d.rank));
        }
        /* the classes' (codes, scale) operand pairs, class 0 first */
        std::vector<std::pair<int, int>> cls = { { 2, 3 }, { 6, 7 } };
        if (four) cls.insert(cls.end(), { { 8, 9 }, { 10, 11 } });
        for (int q = 0; q < ncls; ++q) {
            T& w = opd[(size_t)cls[(size_t)q].first];
            T& s = opd[(size_t)cls[(size_t)q].second];
            REQUIRE_EQ(s.t.shape[1], 2LL);
            REQUIRE_EQ(s.t.shape[2], 2LL);
            const bool hit = q == ncls - 1;
            std::vector<float> wv(256);
            for (int64_t n = 0; n < 2; ++n)
                for (int64_t kk = 0; kk < 128; ++kk)
                    wv[(size_t)(n * 128 + kk)] = hit ? (float)(n + 1) : 7.0f;
            w.f(wv);
            s.f(hit ? std::vector<float>{ 2, 3, 2, 3 } : std::vector<float>{ 1, 1, 1, 1 });
        }
        opd[0].f(std::vector<float>(128, 1.0f));
        opd[1].f({ 0.5f });
        opd[4].n({ 0 });
        /* every expert empty but the last one, which owns the one row */
        std::vector<int64_t> off((size_t)ne + 1, 0);
        off[(size_t)ne] = 1;
        opd[5].n(off);
        A a;
        for (int i = 0; i < n_opd; ++i) a.t(opd[(size_t)i]);
        params(a);
        CHECK_OK(run(op, a));
        const T& y = opd[(size_t)n_opd - 1];
        CHECK_EQ(y.at(0), 160.0f);                   /* 0.5 * (64*1*2 + 64*1*3) */
        CHECK_EQ(y.at(1), 320.0f);                   /* 0.5 * (64*2*2 + 64*2*3) */
    }

    /* A dtype naming none of those grids (another op's format, or no dtype) is declined for every
     * operand, scale planes included: a plane sized on a guessed grid has the wrong extent. */
    for (const char* op : { "moe_gemm_q", "moe_gemm_q_mod4" }) {
        const RadKernelInfo* k = kern(op);
        REQUIRE(k != nullptr && k->opd_shape != nullptr);
        for (const char* dt : { "w8a8", "invalid", "" }) {
            A a;
            a.i("M", 2).i("N", 256).i("K", 512).i("n_expert", 8).i("top_k", 2).i("group", 128)
             .s("a_order", "token");
            if (*dt) a.s("dtype", dt);
            const RadArgs* r = a.get();
            for (int opd : { 0, 2, 3 }) {
                RadOpdDesc d{};
                if (k->opd_shape(r->p, r->n_p, opd, &d) != RAD_E_UNSUPPORTED)
                    std::fprintf(stderr, "    %s at dtype '%s': operand %d described\n", op, dt,
                                 opd);
                CHECK_EQ(k->opd_shape(r->p, r->n_p, opd, &d), RAD_E_UNSUPPORTED);
            }
        }
    }
}

TEST(op_moe_chain) {
    /* Two tokens, two experts, top_k 2: every token visits every expert, so the whole chain is
     * checkable without routing subtleties. */
    T ids(RAD_I32, {2, 2}); ids.n({1, 0, 0, 1});
    T sorted(RAD_I32, {4}), off(RAD_I32, {3}), cnt(RAD_I32, {2});
    A a; a.t(ids).t(sorted).t(off).t(cnt).i("M", 2).i("n_expert", 2).i("top_k", 2);
    CHECK_OK(run("moe_scatter", a));
    CHECK_EQ(cnt.iat(0), 2LL); CHECK_EQ(cnt.iat(1), 2LL);
    CHECK_EQ(off.iat(0), 0LL); CHECK_EQ(off.iat(1), 2LL); CHECK_EQ(off.iat(2), 4LL);
    /* expert 0 owns flat slots 1 and 2; expert 1 owns 0 and 3, in ascending flat order. */
    CHECK_EQ(sorted.iat(0), 1LL); CHECK_EQ(sorted.iat(1), 2LL);
    CHECK_EQ(sorted.iat(2), 0LL); CHECK_EQ(sorted.iat(3), 3LL);

    T act(RAD_F32, {2, 2}); act.f({1, 2, 3, 4});
    T w(RAD_F32, {2, 1, 2}); w.f({1, 0,  0, 1});     /* expert 0 picks dim 0, expert 1 dim 1 */
    T ye(RAD_F32, {4, 1});
    CHECK_OK(run("moe_gemm", A().t(act).t(w).t(sorted).t(off).t(ye)
          .i("M", 2).i("N", 1).i("K", 2).i("n_expert", 2).i("top_k", 2).s("dtype", "f32")));
    CHECK_EQ(ye.at(0), 1.0f);   /* sorted[0] = flat 1 -> token 0, expert 0 -> a[0][0] */
    CHECK_EQ(ye.at(1), 3.0f);
    CHECK_EQ(ye.at(2), 2.0f);
    CHECK_EQ(ye.at(3), 4.0f);

    T ew(RAD_F32, {2, 2}); ew.f({0.5f, 0.5f, 0.25f, 0.75f});
    T y(RAD_F32, {2, 1});
    CHECK_OK(run("moe_gather", A().t(ye).t(ew).t(sorted).tnull().tnull().t(y)
          .i("M", 2).i("n", 1).i("top_k", 2).s("dtype", "f32")));
    /* token 0: slot 0 is at sorted position 2 (value 2), slot 1 at position 0 (value 1). */
    CHECK_NEAR(y.at(0), 0.5f * 2.0f + 0.5f * 1.0f, 1e-6);
    CHECK_NEAR(y.at(1), 0.25f * 3.0f + 0.75f * 4.0f, 1e-6);

    /* The shared arm folded in: the same routed result plus `shared * act(gate)`, the
     * `scale_rows` this op's output would otherwise go to. Both or neither: one alone is an error,
     * since a gate with nothing to gate means a caller who thinks they folded and did not. */
    T sh(RAD_F32, {2, 1}); sh.f({10.0f, 20.0f});
    T sg(RAD_F32, {2, 1}); sg.f({0.5f, 0.25f});
    T yf(RAD_F32, {2, 1});
    CHECK_OK(run("moe_gather", A().t(ye).t(ew).t(sorted).t(sh).t(sg).t(yf)
          .i("M", 2).i("n", 1).i("top_k", 2).s("dtype", "f32").s("act", "none")));
    CHECK_NEAR(yf.at(0), 10.0f * 0.5f + 1.5f, 1e-6);
    CHECK_NEAR(yf.at(1), 20.0f * 0.25f + 3.75f, 1e-6);

    /* `act` applies to the scalar, not the product: sigmoid(0) = 0.5 exactly. */
    T sg0(RAD_F32, {2, 1}); sg0.f({0.0f, 0.0f});
    CHECK_OK(run("moe_gather", A().t(ye).t(ew).t(sorted).t(sh).t(sg0).t(yf)
          .i("M", 2).i("n", 1).i("top_k", 2).s("dtype", "f32").s("act", "sigmoid")));
    CHECK_NEAR(yf.at(0), 10.0f * 0.5f + 1.5f, 1e-6);
    CHECK_NEAR(yf.at(1), 20.0f * 0.5f + 3.75f, 1e-6);

    CHECK_EQ(run("moe_gather", A().t(ye).t(ew).t(sorted).t(sh).tnull().t(yf)
          .i("M", 2).i("n", 1).i("top_k", 2).s("dtype", "f32")), RAD_E_INVAL);
}

TEST(op_moe_gemm_split_offset_range) {
    /* Protected-expert split layers run two moe_gemm calls over the same sorted buffer:
     * the first owns [0, split) and zeroes trailing rows >= off[n_expert]; the second owns
     * [split, T) with off[0] == split and must leave rows < off[0] untouched. */
    T act(RAD_F32, {2, 2}); act.f({1, 2, 3, 4});
    T sorted(RAD_I32, {4}); sorted.n({0, 2, 1, 3});
    T w_main(RAD_F32, {2, 1, 2}); w_main.f({1, 0,  0, 1});
    T off_main(RAD_I32, {3}); off_main.n({0, 2, 3});
    T ye(RAD_F32, {4, 1}); ye.f({9, 9, 9, 9});
    CHECK_OK(run("moe_gemm", A().t(act).t(w_main).t(sorted).t(off_main).t(ye)
          .i("M", 2).i("N", 1).i("K", 2).i("n_expert", 2).i("top_k", 2).s("dtype", "f32")));
    CHECK_EQ(ye.at(0), 1.0f);   /* expert 0, token 0 */
    CHECK_EQ(ye.at(1), 3.0f);   /* expert 0, token 1 */
    CHECK_EQ(ye.at(2), 2.0f);   /* expert 1, token 0 */
    CHECK_EQ(ye.at(3), 0.0f);   /* row >= off[n_expert] zeroed */

    T w_prot(RAD_F32, {2, 1, 2}); w_prot.f({10, 0,  0, 10});
    T off_prot(RAD_I32, {3}); off_prot.n({3, 3, 4});
    CHECK_OK(run("moe_gemm", A().t(act).t(w_prot).t(sorted).t(off_prot).t(ye)
          .i("M", 2).i("N", 1).i("K", 2).i("n_expert", 2).i("top_k", 2).s("dtype", "f32")));
    CHECK_EQ(ye.at(0), 1.0f);   /* rows < off[0] preserved */
    CHECK_EQ(ye.at(1), 3.0f);
    CHECK_EQ(ye.at(2), 2.0f);
    CHECK_EQ(ye.at(3), 40.0f);  /* protected expert 1, token 1: 4 * 10 */

    /* Second split slice with zero routed hits (off = [4, 4, 4]): every row preserved. */
    T off_empty(RAD_I32, {3}); off_empty.n({4, 4, 4});
    CHECK_OK(run("moe_gemm", A().t(act).t(w_prot).t(sorted).t(off_empty).t(ye)
          .i("M", 2).i("N", 1).i("K", 2).i("n_expert", 2).i("top_k", 2).s("dtype", "f32")));
    CHECK_EQ(ye.at(0), 1.0f);
    CHECK_EQ(ye.at(1), 3.0f);
    CHECK_EQ(ye.at(2), 2.0f);
    CHECK_EQ(ye.at(3), 40.0f);
}

TEST(op_moe_scatter_expert_base) {
    /* Expert parallelism, which `expert_base` is for: four experts in the model, this rank owns
     * [2, 4), and the replicated router picks from all four. Slots routed to other ranks must be
     * dropped here and the rest sorted by local index, since the offsets, counts and weight table
     * downstream are all this rank's.
     *
     * Two tokens, top_k 2: flat slots 0..3 route to experts 3, 0, 2, 1. Only slots 0 (expert 3 ->
     * local 1) and 2 (expert 2 -> local 0) are ours. */
    T ids(RAD_I32, {2, 2}); ids.n({3, 0, 2, 1});
    T sorted(RAD_I32, {4}), off(RAD_I32, {3}), cnt(RAD_I32, {2});
    CHECK_OK(run("moe_scatter", A().t(ids).t(sorted).t(off).t(cnt)
          .i("M", 2).i("n_expert", 2).i("top_k", 2).i("expert_base", 2)));
    CHECK_EQ(cnt.iat(0), 1LL); CHECK_EQ(cnt.iat(1), 1LL);
    CHECK_EQ(off.iat(0), 0LL); CHECK_EQ(off.iat(1), 1LL); CHECK_EQ(off.iat(2), 2LL);
    CHECK_EQ(sorted.iat(0), 2LL);   /* local expert 0 (global 2) owns flat slot 2 */
    CHECK_EQ(sorted.iat(1), 0LL);   /* local expert 1 (global 3) owns flat slot 0 */
    /* The tail is -1, which tells the GEMM there is no row there. Two of the four slots belong to
     * another rank and this one computes nothing for them; its partial is summed with that rank's
     * by the block's end-of-block all-reduce. */
    CHECK_EQ(sorted.iat(2), -1LL); CHECK_EQ(sorted.iat(3), -1LL);

    /* base 0 with the full count is the single-rank case: every slot is kept. */
    T s2(RAD_I32, {4}), o2(RAD_I32, {5}), c2(RAD_I32, {4});
    CHECK_OK(run("moe_scatter", A().t(ids).t(s2).t(o2).t(c2).i("M", 2).i("n_expert", 4).i("top_k", 2)));
    CHECK_EQ(o2.iat(4), 4LL);
    CHECK_EQ(s2.iat(0), 1LL); CHECK_EQ(s2.iat(1), 3LL);
    CHECK_EQ(s2.iat(2), 2LL); CHECK_EQ(s2.iat(3), 0LL);
}

TEST(op_row_topk) {
    T x(RAD_F32, {1, 4}); x.f({3, 1, 3, 2});
    T idx(RAD_I32, {1, 2}), val(RAD_F32, {1, 2});
    CHECK_OK(run("row_topk", A().t(x).t(idx).t(val).i("M", 1).i("N", 4).i("R", 2).s("dtype", "f32")));
    CHECK_EQ(idx.iat(0), 0LL);      /* ties go to the lower column */
    CHECK_EQ(idx.iat(1), 2LL);
    CHECK_EQ(val.at(0), 3.0f);
    CHECK_EQ(val.at(1), 3.0f);
}

/* ================================================================== gated delta net */
TEST(op_gdn_conv_prep) {
    /* One sequence, two tokens, one head each of k and v, all width 1, conv width 2 with the
     * weight [0, 1], so the convolution is the identity on the current token and only the silu
     * acts on it. x is the fused row [q | k | v | a | b], five channels. */
    const int64_t conv_dim = 3, D = 5;
    T x(RAD_F32, {2, D});
    x.f({ 1, 1, 1, 0, 0,
          2, 2, 2, 0, 0 });
    T w(RAD_F32, {conv_dim, 2}); w.f({0, 1, 0, 1, 0, 1});
    T b(RAD_F32, {conv_dim});    b.f({0, 0, 0});
    T alog(RAD_F32, {1});        alog.f({0});
    T dtb(RAD_F32, {1});         dtb.f({0});
    T cs(RAD_F32, {1, conv_dim, 1});
    T cu(RAD_I32, {2});          cu.n({0, 2});
    T q(RAD_F32, {2, 1, 1}), k(RAD_F32, {2, 1, 1}), v(RAD_F32, {2, 1, 1});
    T g(RAD_F32, {2, 1}), beta(RAD_F32, {2, 1});
    /* Inputs first, outputs last: x, w, b, A_log, dt_bias, conv_state, cu, then the four optional
     * inputs (a, b_gate, cache_idx, has_init), then q, k, v, g, beta. `a` and `b_gate` are absent
     * here, so the gate and beta come out of the fused x row's last two columns. */
    A a; a.t(x).t(w).t(b).t(alog).t(dtb).t(cs).t(cu).tnull().tnull().tnull().tnull()
          .t(q).t(k).t(v).t(g).t(beta)
          .i("M", 2).i("head_k", 1).i("head_v", 1).i("chunk", 2).i("conv_width", 2);
    CHECK_OK(run("gdn_conv_prep", a));

    /* v is not normalised, so it is exactly silu of the input. */
    CHECK_NEAR(v.at(0), 0.73105858f, 1e-6);
    CHECK_NEAR(v.at(1), 1.76159416f, 1e-6);
    /* q and k are l2-normalised over a one-element head, so they are 1 up to the epsilon. */
    CHECK_NEAR(q.at(0), 1.0f, 1e-4);
    CHECK_NEAR(k.at(1), 1.0f, 1e-4);
    /* g = -exp(A_log) * softplus(a + dt_bias) = -ln 2, cumulative within the chunk. */
    CHECK_NEAR(g.at(0), -0.69314718f, 1e-6);
    CHECK_NEAR(g.at(1), -1.38629436f, 1e-6);
    CHECK_NEAR(beta.at(0), 0.5f, 1e-6);
    /* The conv state keeps the sequence's last conv_width-1 raw tokens. */
    CHECK_NEAR(cs.at(0), 2.0f, 1e-6);
    CHECK_NEAR(cs.at(2), 2.0f, 1e-6);

    /* The separate gate and beta projections. The same numbers must come out when `a` and
     * `b_gate` are named operands rather than the tail of x, or the schema's union of the two
     * readings would mean two ops. `cache_idx` names the slot and `has_init` 0 says it holds no
     * history; the conv weight [0, 1] multiplies the history by zero either way, so this case
     * proves the operand positions, not the zeroing. */
    T x2(RAD_F32, {2, conv_dim});
    x2.f({ 1, 1, 1,
           2, 2, 2 });
    T ta(RAD_F32, {2, 1});   ta.f({0, 0});
    T tb(RAD_F32, {2, 1});   tb.f({0, 0});
    T cidx(RAD_I32, {1});    cidx.n({0});
    T hini(RAD_U8, {1});     hini.n({0});
    T cs2(RAD_F32, {1, conv_dim, 1});
    for (int c = 0; c < conv_dim; ++c) st_dt(RAD_F32, cs2.t.data, c, 99.0f);   /* must be ignored */
    T q2(RAD_F32, {2, 1, 1}), k2(RAD_F32, {2, 1, 1}), v2(RAD_F32, {2, 1, 1});
    T g2(RAD_F32, {2, 1}), beta2(RAD_F32, {2, 1});
    CHECK_OK(run("gdn_conv_prep", A().t(x2).t(w).t(b).t(alog).t(dtb).t(cs2).t(cu).t(ta).t(tb).t(cidx).t(hini)
            .t(q2).t(k2).t(v2).t(g2).t(beta2)
            .i("M", 2).i("head_k", 1).i("head_v", 1).i("chunk", 2).i("conv_width", 2)));
    CHECK_NEAR(v2.at(0), 0.73105858f, 1e-6);
    CHECK_NEAR(v2.at(1), 1.76159416f, 1e-6);
    CHECK_NEAR(g2.at(0), -0.69314718f, 1e-6);
    CHECK_NEAR(g2.at(1), -1.38629436f, 1e-6);
    CHECK_NEAR(beta2.at(0), 0.5f, 1e-6);
}

TEST(op_gdn_conv_update_rollback) {
    /* The speculative rollback contract, the reason this op exists separately. conv_width 3, so the
     * state holds two history entries plus this step's tokens; a step of two candidate tokens
     * needs (width-2) + 2 = 3 slots. The state starts as [1, 2, 3] and num_accepted = 2 means the
     * read window is slots [1, 2] = [2, 3]. */
    const int64_t conv_dim = 3, D = 3, W = 3;
    T x(RAD_F32, {2, D});
    x.f({ 10, 10, 10,
          20, 20, 20 });
    T w(RAD_F32, {conv_dim, W}); w.f({1, 1, 1,  1, 1, 1,  1, 1, 1});
    T b(RAD_F32, {conv_dim});    b.f({0, 0, 0});
    T cs(RAD_F32, {1, conv_dim, 3});
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 3; ++i) st_dt(RAD_F32, cs.t.data, c * 3 + i, (float)(i + 1));
    T sidx(RAD_I32, {1}); sidx.n({0});
    T nacc(RAD_I32, {1}); nacc.n({2});
    T cu(RAD_I32, {2});   cu.n({0, 2});
    T q(RAD_F32, {2, 1, 1}), k(RAD_F32, {2, 1, 1}), v(RAD_F32, {2, 1, 1});
    A a; a.t(x).t(w).t(b).t(cs).t(sidx).t(nacc).t(cu).t(q).t(k).t(v)
          .i("q_len", 2).i("head_k", 1).i("head_v", 1).i("conv_width", 3);
    CHECK_OK(run("gdn_conv_update", a));

    /* Token 0's window is [state[1], state[2], x0] = [2, 3, 10] -> sum 15 -> silu(15). */
    CHECK_NEAR(v.at(0), 15.0f * (1.0f / (1.0f + std::exp(-15.0f))), 1e-4);
    /* Token 1's window is [state[2], x0, x1] = [3, 10, 20] -> 33. */
    CHECK_NEAR(v.at(1), 33.0f * (1.0f / (1.0f + std::exp(-33.0f))), 1e-3);

    /* The buffer has shifted down by one: [old[2], x0, x1]. Invariant: the last accepted token of
     * a step sits at slot (its index) + width - 2, so the next step reads at num_accepted - 1 and
     * finds exactly the right history. */
    check_near(cs, {3.0f, 10.0f, 20.0f}, 1e-6);
}

TEST(op_gdn_kkt_solve) {
    /* One chunk of two tokens, one head, head_k 1, both keys [1]. Then
     *     M[1][0] = beta1 * (k1 . k0) * exp(g1 - g0) = 0.5
     * and the inverse of the unit lower triangular I + M is I - M. */
    T k(RAD_F32, {2, 1, 1}); k.f({1, 1});
    T beta(RAD_F32, {2, 1}); beta.f({1.0f, 0.5f});
    T g(RAD_F32, {2, 1});    g.f({0, 0});
    T cu(RAD_I32, {2});      cu.n({0, 2});
    T A_(RAD_F32, {2, 1, 2});
    CHECK_OK(run("gdn_kkt_solve", A().t(k).t(beta).t(g).t(cu).t(A_).i("M", 2).i("head_k", 1).i("chunk", 2)));
    check_near(A_, {1.0f, 0.0f, -0.5f, 1.0f}, 1e-6);
}

TEST(op_gdn_chunk_scan_matches_recurrence) {
    /* The cross-check. The chunked scan and the plain recurrence compute the same thing by
     * different routes (a triangular solve against a sequential update), so comparing them on one
     * input is worth more than either alone.
     *
     * Two tokens, one head, head_k = head_v = 1, no gating (g = 0, beta = 1), q = k = [1].
     * By hand, recurrently:  S=0; u0 = 1*(1 - 0) = 1, S = 1, o0 = S*q0 = 1;
     *                             u1 = 1*(2 - 1) = 1, S = 2, o1 = 2.
     * The chunked form must produce the same o and the same final state. */
    T q(RAD_F32, {2, 1, 1}); q.f({1, 1});
    T k(RAD_F32, {2, 1, 1}); k.f({1, 1});
    T v(RAD_F32, {2, 1, 1}); v.f({1, 2});
    T g(RAD_F32, {2, 1});    g.f({0, 0});
    T beta(RAD_F32, {2, 1}); beta.f({1, 1});
    T cu(RAD_I32, {2});      cu.n({0, 2});

    /* A comes from the kkt solve on the same input, so the two ops are chained as a real layer
     * chains them. */
    T A_(RAD_F32, {2, 1, 2});
    CHECK_OK(run("gdn_kkt_solve", A().t(k).t(beta).t(g).t(cu).t(A_).i("M", 2).i("head_k", 1).i("chunk", 2)));
    CHECK_NEAR(A_.at(2), -1.0f, 1e-6);          /* beta1 * k1.k0 * e^0 = 1 */

    T h0(RAD_F32, {1, 1, 1, 1});
    T o(RAD_F32, {2, 1, 1}), ht(RAD_F32, {1, 1, 1, 1});
    A a; a.t(q).t(k).t(v).t(A_).t(g).t(beta).t(h0).t(cu).t(o).t(ht)
          .i("M", 2).i("head_k", 1).i("head_v", 1).i("chunk", 2);
    CHECK_OK(run("gdn_chunk_scan", a));
    CHECK_NEAR(o.at(0), 1.0f, 1e-5);
    CHECK_NEAR(o.at(1), 2.0f, 1e-5);
    CHECK_NEAR(ht.at(0), 2.0f, 1e-5);

    /* A null h0 is a zero initial state, which is what a fresh sequence has. */
    T o2(RAD_F32, {2, 1, 1}), ht2(RAD_F32, {1, 1, 1, 1});
    CHECK_OK(run("gdn_chunk_scan", A().t(q).t(k).t(v).t(A_).t(g).t(beta).tnull().t(cu).t(o2).t(ht2)
          .i("M", 2).i("head_k", 1).i("head_v", 1).i("chunk", 2)));
    CHECK_NEAR(o2.at(1), 2.0f, 1e-5);
}

TEST(op_gdn_chunk_scan_matches_recurrence_gated) {
    /* The same cross-check with gating on and across a chunk boundary. The identity case above
     * cannot see that `g` arrives as a per-chunk inclusive cumsum (gdn_conv_prep writes it so;
     * kkt_solve and chunk_scan read differences), or that carried state decays by the whole chunk.
     * Six tokens at chunk 4 is two chunks, one partial, as in a real prefill. The expectation is a
     * sequential recurrence written out here. */
    const int64_t Tn = 6, C = 4, K = 2, V = 2;
    const float qd[Tn][K] = {{1.0f,0.0f},{0.5f,0.5f},{0.0f,1.0f},{1.0f,-0.5f},{0.25f,0.75f},{-1.0f,0.5f}};
    const float kd[Tn][K] = {{0.5f,0.5f},{1.0f,0.0f},{0.25f,-0.5f},{0.0f,1.0f},{0.75f,0.25f},{0.5f,-1.0f}};
    const float vd[Tn][V] = {{1.0f,2.0f},{-1.0f,0.5f},{0.25f,1.0f},{2.0f,-1.0f},{0.5f,0.5f},{1.0f,0.0f}};
    const float gr[Tn]    = {-0.1f, -0.4f, -0.2f, -0.7f, -0.3f, -0.5f};   /* raw log-decay */
    const float bt[Tn]    = { 0.9f,  0.3f,  0.6f,  0.2f,  0.8f,  0.5f};

    T q(RAD_F32, {Tn, 1, K}), k(RAD_F32, {Tn, 1, K}), v(RAD_F32, {Tn, 1, V});
    T g(RAD_F32, {Tn, 1}), beta(RAD_F32, {Tn, 1});
    std::vector<float> qf, kf, vf, gf, bf;
    for (int64_t t = 0; t < Tn; ++t) {
        for (int64_t d = 0; d < K; ++d) { qf.push_back(qd[t][d]); kf.push_back(kd[t][d]); }
        for (int64_t e = 0; e < V; ++e) vf.push_back(vd[t][e]);
        bf.push_back(bt[t]);
        /* the per-chunk inclusive cumsum, restarted at every chunk boundary */
        const float prev = (t % C == 0) ? 0.0f : gf.back();
        gf.push_back(prev + gr[t]);
    }
    q.f(qf); k.f(kf); v.f(vf); g.f(gf); beta.f(bf);
    T cu(RAD_I32, {2}); cu.n({0, (int)Tn});

    T A_(RAD_F32, {Tn, 1, C});
    CHECK_OK(run("gdn_kkt_solve", A().t(k).t(beta).t(g).t(cu).t(A_).i("M", Tn).i("head_k", K).i("chunk", C)));

    T o(RAD_F32, {Tn, 1, V}), ht(RAD_F32, {1, 1, V, K});
    CHECK_OK(run("gdn_chunk_scan", A().t(q).t(k).t(v).t(A_).t(g).t(beta).tnull().t(cu).t(o).t(ht)
          .i("M", Tn).i("head_k", K).i("head_v", V).i("chunk", C)));

    /* S *= e^g ; u = beta (v - S k) ; S += u k^T ; o = S q -- the delta rule, in order. */
    double S[V][K] = {{0, 0}, {0, 0}};
    for (int64_t t = 0; t < Tn; ++t) {
        const double dec = std::exp((double)gr[t]);
        double u[V];
        for (int64_t e = 0; e < V; ++e) {
            double sk = 0;
            for (int64_t d = 0; d < K; ++d) { S[e][d] *= dec; sk += S[e][d] * kd[t][d]; }
            u[e] = bt[t] * (vd[t][e] - sk);
        }
        for (int64_t e = 0; e < V; ++e) {
            double so = 0;
            for (int64_t d = 0; d < K; ++d) { S[e][d] += u[e] * kd[t][d]; so += S[e][d] * qd[t][d]; }
            CHECK_NEAR(o.at(t * V + e), (float)so, 2e-5);
        }
    }
    for (int64_t e = 0; e < V; ++e)
        for (int64_t d = 0; d < K; ++d)
            CHECK_NEAR(ht.at(e * K + d), (float)S[e][d], 2e-5);
}

TEST(op_gdn_recurrent_update) {
    /* One sequence, one token, one head, head_k 1 and head_v 2, so the gated norm over the head
     * is meaningful. A_log = 0 and a = 0 give g = -ln 2; b = 0 gives beta = 1/2. */
    T q(RAD_F32, {1, 1, 1}); q.f({1});
    T k(RAD_F32, {1, 1, 1}); k.f({1});
    T v(RAD_F32, {1, 1, 2}); v.f({3, 4});
    T av(RAD_F32, {1, 1});   av.f({0});
    T bv(RAD_F32, {1, 1});   bv.f({0});
    T alog(RAD_F32, {1});    alog.f({0});
    T dtb(RAD_F32, {1});     dtb.f({0});
    T state(RAD_F32, {2, 1, 2, 1});                   /* two slots */
    T sidx(RAD_I32, {1, 1}); sidx.n({1});
    T nacc(RAD_I32, {1});    nacc.n({1});
    T cu(RAD_I32, {2});      cu.n({0, 1});
    T z(RAD_F32, {1, 1, 2}); z.f({0, 0});
    T nw(RAD_F32, {2});      nw.f({1, 1});
    T o(RAD_F32, {1, 1, 2});
    /* `cu` sits between num_accepted and z, the same slot the sibling gdn_conv_update uses. It is
     * required: libr4d's kernel reads cu[n] before any null test, so a schema omitting it would
     * make the launch fault, not make it optional. */
    CHECK_OK(run("gdn_recurrent_update", A().t(q).t(k).t(v).t(av).t(bv).t(alog).t(dtb).t(state).t(sidx).t(nacc).t(cu).t(z).t(nw)
          .t(o)
          .i("q_len", 1).i("head_k", 1).i("head_v", 2).d("eps", 0).s("act", "sigmoid")));

    /* The state is written to slot state_idx[0][0] = 1: u = beta * v = [1.5, 2], and the state
     * update is u k^T with k l2-normalised to 1. */
    CHECK_NEAR(state.at(2), 1.5f, 1e-4);
    CHECK_NEAR(state.at(3), 2.0f, 1e-4);
    /* o_raw = S q = [1.5, 2]; the gated norm divides by sqrt(mean(o^2)) = sqrt(3.125) and
     * multiplies by sigmoid(0) = 0.5. */
    const float sc = 1.0f / std::sqrt(3.125f);
    CHECK_NEAR(o.at(0), 1.5f * sc * 0.5f, 1e-4);
    CHECK_NEAR(o.at(1), 2.0f * sc * 0.5f, 1e-4);
}

/* The fused op is defined as gdn_conv_update then gdn_recurrent_update. In f32, so the q/k/v
 * staging between them holds four-byte elements. */
TEST(op_gdn_conv_recurrent_update_is_the_pair) {
    const int64_t TT = 2, Hg = 1, K = 4, Hv = 2, V = 4, W = 3, CD = 2 * Hg * K + Hv * V;
    auto fill = [](T& t, float s) {
        int64_t n = 1;
        for (uint32_t d = 0; d < t.t.rank; ++d) n *= t.t.shape[d];
        for (int64_t i = 0; i < n; ++i) st_dt(t.t.dtype, t.t.data, i, s * (float)((i * 7) % 11 - 5));
    };
    T x(RAD_F32, {TT, CD}), w(RAD_F32, {CD, W});
    T cs1(RAD_F32, {1, CD, W - 2 + TT}), cs2(RAD_F32, {1, CD, W - 2 + TT});
    T av(RAD_F32, {TT, Hv}), bv(RAD_F32, {TT, Hv}), alog(RAD_F32, {Hv}), dtb(RAD_F32, {Hv});
    T st1(RAD_F32, {TT, Hv, V, K}), st2(RAD_F32, {TT, Hv, V, K});
    T z(RAD_F32, {TT, Hv, V}), nw(RAD_F32, {V});
    fill(x, 0.1f); fill(w, 0.2f); fill(cs1, 0.05f); fill(cs2, 0.05f); fill(av, 0.3f);
    fill(bv, 0.25f); fill(alog, 0.1f); fill(dtb, 0.1f); fill(st1, 0.02f); fill(st2, 0.02f);
    fill(z, 0.3f); fill(nw, 0.1f);
    T cidx(RAD_I32, {1});     cidx.n({0});
    T sidx(RAD_I32, {1, TT}); sidx.n({0, 1});
    T nacc(RAD_I32, {1});     nacc.n({1});
    T cu(RAD_I32, {2});       cu.n({0, TT});
    T o1(RAD_F32, {TT, Hv, V}), o2(RAD_F32, {TT, Hv, V});
    T q(RAD_F32, {TT, Hg, K}), k(RAD_F32, {TT, Hg, K}), v(RAD_F32, {TT, Hv, V});

    CHECK_OK(run("gdn_conv_recurrent_update", A().t(x).t(w).tnull().t(cs1).t(cidx).t(av).t(bv).t(alog).t(dtb).t(st1).t(sidx).t(nacc)
          .t(cu).t(z).t(nw).t(o1)
          .i("q_len", TT).i("head_k", K).i("head_v", V).i("conv_width", W)));

    CHECK_OK(run("gdn_conv_update", A().t(x).t(w).tnull().t(cs2).t(cidx).t(nacc).t(cu).t(q).t(k).t(v)
          .i("q_len", TT).i("head_k", K).i("head_v", V).i("conv_width", W)));
    CHECK_OK(run("gdn_recurrent_update", A().t(q).t(k).t(v).t(av).t(bv).t(alog).t(dtb).t(st2).t(sidx).t(nacc).t(cu).t(z).t(nw)
          .t(o2).i("q_len", TT).i("head_k", K).i("head_v", V)));

    for (int64_t i = 0; i < TT * Hv * V; ++i) CHECK_EQ(o1.at(i), o2.at(i));
    for (int64_t i = 0; i < TT * Hv * V * K; ++i) CHECK_EQ(st1.at(i), st2.at(i));
    for (int64_t i = 0; i < CD * (W - 2 + TT); ++i) CHECK_EQ(cs1.at(i), cs2.at(i));
}

/* The tree form (rad_drafter_tree): every row's output is the one the chain op gives that row at
 * the end of its root path, under both state forms, and a chain-shaped tree is the chain op. */
TEST(op_gdn_conv_recurrent_update_tree_runs_each_root_path_as_the_chain) {
    const int64_t Hg = 1, K = 8, Hv = 2, V = 8, W = 4, CD = 2 * Hg * K + Hv * V, TT = 3;
    auto fill = [](T& t, float s) {
        int64_t n = 1;
        for (uint32_t d = 0; d < t.t.rank; ++d) n *= t.t.shape[d];
        for (int64_t i = 0; i < n; ++i) st_dt(t.t.dtype, t.t.data, i, s * (float)((i * 7) % 11 - 5));
    };
    /* `rows` of a [TT, w] plane, in order. */
    auto pick = [](const T& src, int64_t w, std::initializer_list<int> rows, T& dst) {
        int64_t r = 0;
        for (int row : rows) {
            for (int64_t i = 0; i < w; ++i) st_dt(RAD_F32, dst.t.data, r * w + i, src.at(row * w + i));
            ++r;
        }
    };
    T x(RAD_F32, {TT, CD}), w(RAD_F32, {CD, W}), av(RAD_F32, {TT, Hv}), bv(RAD_F32, {TT, Hv});
    T alog(RAD_F32, {Hv}), dtb(RAD_F32, {Hv}), z(RAD_F32, {TT, Hv, V}), nw(RAD_F32, {V});
    fill(x, 0.1f); fill(w, 0.2f); fill(av, 0.3f); fill(bv, 0.25f); fill(alog, 0.1f);
    fill(dtb, 0.1f); fill(z, 0.3f); fill(nw, 0.1f);
    T cidx(RAD_I32, {1}); cidx.n({0});
    T nacc(RAD_I32, {1}); nacc.n({1});

    for (int anc = 0; anc < 2; ++anc) {
        /* One run: `rows` of the step as a chain, or all of it as a tree under `parents`. */
        auto run_rows = [&](std::initializer_list<int> rows, const std::vector<int64_t>* parents,
                            std::vector<float>* out) {
            const int64_t n = (int64_t)rows.size();
            T xs(RAD_F32, {n, CD}), as(RAD_F32, {n, Hv}), bs(RAD_F32, {n, Hv});
            T zs(RAD_F32, {n, Hv, V}), o(RAD_F32, {n, Hv, V});
            pick(x, CD, rows, xs); pick(av, Hv, rows, as); pick(bv, Hv, rows, bs);
            pick(z, Hv * V, rows, zs);
            T cs(RAD_F32, {1, CD, W - 2 + TT});
            fill(cs, 0.05f);
            /* anchor: slot 0 the state, slot 1 its factor records; else a slot a row */
            T st(RAD_F32, {anc ? 2 : TT, Hv, V, K});
            fill(st, 0.02f);
            if (anc)
                for (int64_t i = Hv * V * K; i < 2 * Hv * V * K; ++i) st_dt(RAD_F32, st.t.data, i, 0);
            T sidx(RAD_I32, {1, anc ? 6 : TT});
            if (anc) sidx.n({0, 0, 0, 1, 1, 1}); else sidx.n({0, 1, 2});
            T cu(RAD_I32, {2}); cu.n({0, n});
            A f; f.t(xs).t(w).tnull().t(cs).t(cidx).t(as).t(bs).t(alog).t(dtb).t(st).t(sidx)
                  .t(nacc).t(cu).t(zs).t(nw).t(o);
            T par(RAD_I32, {n});
            if (parents) { par.n(*parents); f.tnull().tnull().t(par); }
            f.i("q_len", n).i("head_k", K).i("head_v", V).i("conv_width", W);
            if (anc) f.s("state_form", "anchor");
            CHECK_OK(run(parents ? "gdn_conv_recurrent_update_tree" : "gdn_conv_recurrent_update", f));
            out->clear();
            for (int64_t i = 0; i < n * Hv * V; ++i) out->push_back(o.at(i));
        };
        std::vector<float> tree, chain, path;
        const std::vector<int64_t> branched = { -1, 0, 0 }, line = { -1, 0, 1 };
        run_rows({0, 1, 2}, &branched, &tree);
        run_rows({0, 1}, nullptr, &chain);
        run_rows({0, 2}, nullptr, &path);
        for (int64_t i = 0; i < 2 * Hv * V; ++i) CHECK_EQ(tree[(size_t)i], chain[(size_t)i]);
        for (int64_t i = 0; i < Hv * V; ++i)
            CHECK_EQ(tree[(size_t)(2 * Hv * V + i)], path[(size_t)(Hv * V + i)]);
        run_rows({0, 1, 2}, &line, &tree);
        run_rows({0, 1, 2}, nullptr, &chain);
        CHECK(tree == chain);
    }
}

TEST(op_gdn_gated_rmsnorm) {
    T x(RAD_F32, {1, 2}); x.f({3, 4});
    T z(RAD_F32, {1, 2}); z.f({0, 0});
    T w(RAD_F32, {2});    w.f({1, 1});
    T o(RAD_F32, {1, 2});
    CHECK_OK(run("gdn_gated_rmsnorm", A().t(x).t(z).t(w).t(o).i("M", 1).i("channels", 2).d("eps", 0).s("act", "sigmoid")));
    const float sc = 1.0f / std::sqrt(12.5f);
    CHECK_NEAR(o.at(0), 3.0f * sc * 0.5f, 1e-6);
    CHECK_NEAR(o.at(1), 4.0f * sc * 0.5f, 1e-6);
}

namespace {
double logsig64(double x) {
    return x >= 0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x));
}
float logsig32(float x) {
    return x >= 0.0f ? -ref_log1p(ref_exp(-x)) : x - ref_log1p(ref_exp(x));
}
}

TEST(op_rda_v_scale) {
    T v0(RAD_F32, {2, 4}); v0.f({1.5f, -2.25f, 0.75f, 0.0f});
    T b0(RAD_F32, {2, 2}); b0.f({0.7f, -1.3f, 2.0f, 0.0f});
    T d0(RAD_F32, {2, 2}); d0.f({0.0f, 0.0f, 0.0f, 0.0f});
    T o0(RAD_F32, {2, 4});
    A a0; a0.t(v0).t(b0).t(d0).t(o0).i("M", 2).i("heads", 2).i("head_v", 2).s("dtype", "f32");
    CHECK_OK(run("rda_v_scale", a0));
    for (int i = 0; i < 4; ++i) CHECK_EQ(o0.at(i), v0.at(i));

    T v1(RAD_F32, {1, 1}); v1.f({2.0f});
    T b1(RAD_F32, {1, 1}); b1.f({0.0f});
    T d1(RAD_F32, {1, 1}); d1.f({1.0f});
    T o1(RAD_F32, {1, 1});
    A a1; a1.t(v1).t(b1).t(d1).t(o1).i("M", 1).i("heads", 1).i("head_v", 1).s("dtype", "f32");
    CHECK_OK(run("rda_v_scale", a1));
    CHECK_NEAR(o1.at(0), (float)(2.0 * std::exp(logsig64(1.0) - logsig64(0.0))), 1e-6);

    const int64_t M = 3, H = 40, D = 128, W = H * D;
    uint32_t rng = 0x5EED1u;
    auto rnd = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (float)((int)(rng >> 9) % 2001 - 1000) / 128.0f;
    };
    std::vector<float> vv((size_t)M * W), bv((size_t)M * H), dv((size_t)M * H);
    for (auto& x : vv) x = rnd() * 5.0f;
    for (int64_t h = 0; h < H; ++h) {
        bv[h] = rnd() * 3.0f; dv[h] = rnd() * 3.0f;
        bv[H + h] = -30.0f + 0.25f * rnd(); dv[H + h] = (h % 2 ? 0.0f : 1.5f * rnd());
        bv[2 * H + h] = 25.0f; dv[2 * H + h] = rnd();
    }
    T v(RAD_F32, {M, W}); v.f(vv);
    T beta(RAD_F32, {M, H}); beta.f(bv);
    T delta(RAD_F32, {M, H}); delta.f(dv);
    T o(RAD_F32, {M, W});
    A a; a.t(v).t(beta).t(delta).t(o).i("M", M).i("heads", H).i("head_v", D).s("dtype", "f32");
    CHECK_OK(run("rda_v_scale", a));
    double worst = 0.0;
    int bad = 0;
    for (int64_t r = 0; r < M; ++r)
        for (int64_t h = 0; h < H; ++h) {
            const float b = beta.at(r * H + h), d = delta.at(r * H + h);
            const double want = std::exp(logsig64(b + d) - logsig64(b));
            const float scale32 = ref_exp(logsig32(b + d) - logsig32(b));
            for (int64_t i = 0; i < D; ++i) {
                const int64_t e = r * W + h * D + i;
                if (o.at(e) != v.at(e) * scale32) ++bad;
                const double rel = std::fabs((double)o.at(e) - want * v.at(e)) /
                                   std::max({1.0, std::fabs((double)o.at(e))});
                if (rel > worst) worst = rel;
            }
        }
    CHECK_EQ(bad, 0);
    CHECK(worst < 1e-5);

    std::vector<float> vbv((size_t)W), bbv((size_t)H), dbv((size_t)H);
    for (auto& x : vbv) x = rnd() * 3.0f;
    for (auto& x : bbv) x = rnd() * 4.0f;
    for (auto& x : dbv) x = rnd() * 4.0f;
    T vb(RAD_BF16, {1, W}); vb.f(vbv);
    T bb(RAD_BF16, {1, H}); bb.f(bbv);
    T db(RAD_BF16, {1, H}); db.f(dbv);
    T ob(RAD_BF16, {1, W});
    A ab; ab.t(vb).t(bb).t(db).t(ob).i("M", 1).i("heads", H).i("head_v", D).s("dtype", "bf16");
    CHECK_OK(run("rda_v_scale", ab));
    double worst16 = 0.0;
    int bad16 = 0;
    for (int64_t h = 0; h < H; ++h) {
        const float b = bb.at(h), d = db.at(h);
        const double want = std::exp(logsig64(b + d) - logsig64(b));
        const float scale32 = ref_exp(logsig32(b + d) - logsig32(b));
        for (int64_t i = 0; i < D; ++i) {
            const int64_t e = h * D + i;
            if (ob.at(e) != bf16_to_f32(f32_to_bf16(vb.at(e) * scale32))) ++bad16;
            const double rel = std::fabs((double)ob.at(e) - want * vb.at(e)) /
                               std::max({1.0, std::fabs((double)ob.at(e))});
            if (rel > worst16) worst16 = rel;
        }
    }
    CHECK_EQ(bad16, 0);
    CHECK(worst16 < 6e-3);

    T osm(RAD_F32, {M, W - 1});
    A aosm; aosm.t(v).t(beta).t(delta).t(osm).i("M", M).i("heads", H).i("head_v", D)
               .s("dtype", "f32");
    CHECK_EQ(run("rda_v_scale", aosm), RAD_E_SHAPE);
}

/* ================================================================== collectives */
TEST(op_collectives_world1) {
    T x(RAD_F32, {2}); x.f({1, 2});
    CHECK_OK(run("all_reduce", A().t(x).i("world_size", 1).i("numel", 2).s("dtype", "f32").i("exact", 1)));
    CHECK_EQ(x.at(0), 1.0f);        /* inout: the answer was already there */
    CHECK_EQ(x.at(1), 2.0f);

    T y(RAD_F32, {2});
    CHECK_OK(run("all_gather", A().t(x).t(y).i("world_size", 1).i("numel", 2).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 1.0f);
    CHECK_EQ(y.at(1), 2.0f);
}

TEST(op_collectives_world2) {
    /* The fake multi-device host backend: two rank threads in one address space, as the engine
     * runs tensor parallel (spec §1). */
    T x0(RAD_F32, {2}); x0.f({1, 2});
    T x1(RAD_F32, {2}); x1.f({10, 20});
    T g0(RAD_F32, {4}), g1(RAD_F32, {4});
    int st[2] = { 0, 0 };

    auto rank_body = [&](int r, T& x, T& gy) {
        A a; a.t(x).i("world_size", 2).i("numel", 2).s("dtype", "f32").i("exact", 1);
        int s = run("all_reduce", a, r, 2);
        A b; b.t(x).t(gy).i("world_size", 2).i("numel", 2).s("dtype", "f32");
        int s2 = run("all_gather", b, r, 2);
        st[r] = (s < 0) ? s : s2;
    };
    std::thread t0(rank_body, 0, std::ref(x0), std::ref(g0));
    std::thread t1(rank_body, 1, std::ref(x1), std::ref(g1));
    t0.join();
    t1.join();
    CHECK_OK(st[0]);
    CHECK_OK(st[1]);

    CHECK_EQ(x0.at(0), 11.0f); CHECK_EQ(x0.at(1), 22.0f);
    CHECK_EQ(x1.at(0), 11.0f); CHECK_EQ(x1.at(1), 22.0f);
    /* After the reduce both ranks hold the same values, so the gather is four copies of them. */
    CHECK_EQ(g0.at(0), 11.0f); CHECK_EQ(g0.at(2), 11.0f);
    CHECK_EQ(g1.at(1), 22.0f); CHECK_EQ(g1.at(3), 22.0f);
}

TEST(op_ar_reduce_scatter_world2) {
    T xw1(RAD_F32, {4}); xw1.f({1, 2, 3, 4});
    T yw1(RAD_F32, {4});
    CHECK_OK(run("ar_reduce_scatter", A().t(xw1).t(yw1).i("world_size", 1).i("numel", 4).s("dtype", "f32")));
    check_near(yw1, {1, 2, 3, 4}, 1e-6);

    T x0(RAD_F32, {4}); x0.f({1, 2, 3, 4});
    T x1(RAD_F32, {4}); x1.f({10, 20, 30, 40});
    T y0(RAD_F32, {2}), y1(RAD_F32, {2});
    int st[2] = { 0, 0 };
    auto worker = [&](int r, T& x, T& y) {
        st[r] = run("ar_reduce_scatter", A().t(x).t(y).i("world_size", 2).i("numel", 4).s("dtype", "f32"), r, 2);
    };
    std::thread t0(worker, 0, std::ref(x0), std::ref(y0));
    std::thread t1(worker, 1, std::ref(x1), std::ref(y1));
    t0.join(); t1.join();
    CHECK_OK(st[0]); CHECK_OK(st[1]);
    check_near(y0, {11, 22}, 1e-6);
    check_near(y1, {33, 44}, 1e-6);

    /* Non-positive numel must yield zero scratch rather than a negative size. */
    const RadKernelInfo* rs = nullptr;
    for (int i = 0; i < api().kernel_count(); ++i) {
        const RadKernelInfo* k = api().kernel_at(i);
        if (k && k->op && std::strcmp(k->op, "ar_reduce_scatter") == 0) { rs = k; break; }
    }
    REQUIRE(rs && rs->scratch);
    RadParam negp[] = { RAD_INT("world_size", 2), RAD_INT("numel", -4) };
    RadArgs na{}; na.p = negp; na.n_p = 2; na.world_size = 2;
    CHECK_EQ(rs->scratch(&na), 0LL);
}

TEST(op_all_gather_pack_world2) {
    T a0(RAD_F32, {2}); a0.f({1, 2});
    T a1(RAD_F32, {2}); a1.f({3, 4});
    T oa0(RAD_F32, {4}), oa1(RAD_F32, {4});
    T b0(RAD_I32, {3}); b0.n({10, 20, 30});
    T b1(RAD_I32, {3}); b1.n({40, 50, 60});
    T ob0(RAD_I32, {6}), ob1(RAD_I32, {6});
    int st[2] = { 0, 0 };
    auto worker = [&](int r, T& sa, T& da, T& sb, T& db) {
        st[r] = run("all_gather_pack", A().t(sa).t(da).t(sb).t(db).i("world_size", 2).i("n_seg", 2), r, 2);
    };
    std::thread t0(worker, 0, std::ref(a0), std::ref(oa0), std::ref(b0), std::ref(ob0));
    std::thread t1(worker, 1, std::ref(a1), std::ref(oa1), std::ref(b1), std::ref(ob1));
    t0.join(); t1.join();
    CHECK_OK(st[0]); CHECK_OK(st[1]);
    check_near(oa0, {1, 2, 3, 4}, 1e-6);
    check_near(oa1, {1, 2, 3, 4}, 1e-6);
    CHECK_EQ(ob0.iat(0), 10LL); CHECK_EQ(ob0.iat(3), 40LL);
    CHECK_EQ(ob1.iat(2), 30LL); CHECK_EQ(ob1.iat(5), 60LL);

    /* Invalid segment 1 must be rejected before mutating segment 0's output. */
    T oa_guard(RAD_F32, {2}); oa_guard.f({99, 100});
    T bad_b(RAD_I32, {3}); bad_b.n({1, 2, 3});
    T bad_ob(RAD_F32, {3});
    CHECK_EQ(run("all_gather_pack", A().t(a0).t(oa_guard).t(bad_b).t(bad_ob).i("world_size", 1).i("n_seg", 2)),
             RAD_E_DTYPE);
    check_near(oa_guard, {99, 100}, 1e-6);
}

TEST(op_moe_gemm_q_mod4_and_gather_stripped) {
    const int64_t K = 3, top_k = 2, M = 3, ne = 6, N = 4;
    const int64_t Nq[4] = { 2, 4, 2, 4 };
    auto wv = [](int64_t e, int64_t n, int64_t k) { return (float)(e * 100 + n * 10 + k); };
    std::vector<T> w, ws;
    w.reserve(4); ws.reserve(4);
    for (int q = 0; q < 4; ++q) {
        const int64_t cnt = (ne + 3 - q) / 4;
        w.emplace_back(RAD_F32, std::vector<int64_t>{ cnt, Nq[q], K });
        std::vector<float> v;
        for (int64_t j = 0; j < cnt; ++j)
            for (int64_t n = 0; n < Nq[q]; ++n)
                for (int64_t k = 0; k < K; ++k) v.push_back(wv(q + 4 * j, n, k));
        w.back().f(v);
        ws.emplace_back(RAD_F32, std::vector<int64_t>{ cnt, 1, 1 });
        ws.back().f(std::vector<float>((size_t)cnt, 1.0f));
    }
    T act(RAD_F32, {M, K}); act.f({1, 2, 3, 4, 5, 6, 7, 8, 9});
    T as(RAD_F32, {M, 1}); as.f({1, 1, 1});
    T sorted(RAD_I32, {6}); sorted.n({0, 2, 1, 4, 3, 5});
    T off(RAD_I32, {ne + 1}); off.n({0, 1, 2, 3, 4, 5, 6});
    T ew(RAD_F32, {M, top_k}); ew.f({0.5f, 0.5f, 0.25f, 0.75f, 0.6f, 0.4f});

    auto make_mg = [&](T& out) {
        return A().t(act).t(as).t(w[0]).t(ws[0]).t(sorted).t(off)
                  .t(w[1]).t(ws[1]).t(w[2]).t(ws[2]).t(w[3]).t(ws[3]).t(out)
                  .i("M", M).i("N", Nq[0]).i("K", K).i("N_1", Nq[1]).i("K_1", K)
                  .i("N_2", Nq[2]).i("K_2", K).i("N_3", Nq[3]).i("K_3", K)
                  .i("n_expert", ne).i("top_k", top_k).s("a_order", "token").s("dtype", "f32");
    };
    T ye_full(RAD_F32, {6, N}), y_full(RAD_F32, {M, N});
    CHECK_OK(run("moe_gemm_q_mod4", make_mg(ye_full)));
    CHECK_OK(run("moe_gather", A().t(ye_full).t(ew).t(sorted).tnull().tnull().t(y_full)
        .i("M", M).i("n", N).i("top_k", top_k).s("dtype", "f32")));

    T y_strip(RAD_F32, {M, N});
    for (int64_t off_c : { 0LL, 2LL }) {
        T ye_s(RAD_F32, {6, 2});
        CHECK_OK(run("moe_gemm_q_mod4", make_mg(ye_s).i("col_off", off_c).i("col_n", 2)));
        CHECK_OK(run("moe_gather", A().t(ye_s).t(ew).t(sorted).tnull().tnull().t(y_strip)
            .i("M", M).i("n", N).i("top_k", top_k).i("col_off", off_c).i("col_n", 2).s("dtype", "f32")));
    }
    for (int64_t i = 0; i < M * N; ++i)
        CHECK_NEAR(y_strip.at(i), y_full.at(i), 1e-6);

    /* Non-mod4 moe_gemm_q must reject column stripping. */
    T w0_2(RAD_F32, {3, Nq[0], K}), ws0_2(RAD_F32, {3, 1, 1});
    T w1_2(RAD_F32, {3, Nq[1], K}), ws1_2(RAD_F32, {3, 1, 1});
    T ye_bad(RAD_F32, {6, 2});
    CHECK_EQ(run("moe_gemm_q", A().t(act).t(as).t(w0_2).t(ws0_2).t(sorted).t(off)
        .t(w1_2).t(ws1_2).t(ye_bad)
        .i("M", M).i("N", Nq[0]).i("K", K).i("N_odd", Nq[1]).i("K_odd", K)
        .i("n_expert", ne).i("top_k", top_k).i("col_off", 0).i("col_n", 2)
        .s("a_order", "token").s("dtype", "f32")), RAD_E_UNSUPPORTED);
}

/* ================================================================== sampling */
/* Every scalar is a field of the params row, not a parameter (see SP above and
 * abi/rad_sample.h). These cases check that arithmetic against the schema core/sample/sampler.h
 * issues against. */
TEST(op_sample_penalties) {
    T lg(RAD_F32, {1, 4}); lg.f({1, -1, 2, 0});
    T hist(RAD_I32, {1, 3}); hist.n({0, 0, 2});
    SP sp(1);
    sp[0].rep_penalty = 2.0f; sp[0].freq_penalty = 0.5f; sp[0].pres_penalty = 1.0f;
    sp[0].hist_len = 3; sp[0].flags = RAD_SP_PENALTY;
    A a; a.t(lg).t(sp.operand()).t(hist).i("M", 1).i("n_vocab", 4);
    CHECK_OK(run("sample_penalties", a));
    /* token 0 appears twice: 1/2 - 2*0.5 - 1 = -1.5. token 2 appears once: 2/2 - 0.5 - 1 = -0.5. */
    check_near(lg, {-1.5f, -1.0f, -0.5f, 0.0f}, 1e-6);

    /* A negative logit is multiplied by the repetition penalty, never divided; dividing would make
     * it larger, the opposite of a penalty. */
    T l2(RAD_F32, {1, 2}); l2.f({-2, 0});
    T h2(RAD_I32, {1, 1}); h2.n({0});
    SP sp2(1);
    sp2[0].rep_penalty = 2.0f; sp2[0].hist_len = 1; sp2[0].flags = RAD_SP_PENALTY;
    CHECK_OK(run("sample_penalties", A().t(l2).t(sp2.operand()).t(h2).i("M", 1).i("n_vocab", 2)));
    CHECK_NEAR(l2.at(0), -4.0f, 1e-6);

    /* Without the flag the row is untouched whatever the floats say: the flag lets a kernel skip
     * a stage for one sequence of a mixed batch. */
    T l3(RAD_F32, {1, 2}); l3.f({-2, 0});
    SP sp3(1);
    sp3[0].rep_penalty = 2.0f; sp3[0].hist_len = 1;      /* flags left at 0 */
    CHECK_OK(run("sample_penalties", A().t(l3).t(sp3.operand()).t(h2).i("M", 1).i("n_vocab", 2)));
    CHECK_EQ(l3.at(0), -2.0f);
}

TEST(op_sample_dry) {
    /* History "a b c a b": the last two tokens (a b) reproduce positions 0-1, so the token that
     * followed there (c) would extend the repeat, and it is the one penalised. */
    T lg(RAD_F32, {1, 4}); lg.f({0, 0, 0, 0});
    T hist(RAD_I32, {1, 5}); hist.n({0, 1, 2, 0, 1});
    SP sp(1);
    sp[0].dry_multiplier = 1.0f; sp[0].dry_base = 2.0f; sp[0].dry_allowed_length = 2;
    sp[0].hist_len = 5; sp[0].flags = RAD_SP_DRY;
    CHECK_OK(run("sample_dry", A().t(lg).t(sp.operand()).t(hist).i("M", 1).i("n_vocab", 4)));
    CHECK_NEAR(lg.at(2), -1.0f, 1e-6);     /* n == allowed_length, so base^0 = 1 */
    CHECK_EQ(lg.at(3), 0.0f);              /* nothing else is touched */
}

TEST(op_sample_temp_topk_argmax) {
    T lg(RAD_F32, {1, 4}); lg.f({1, 3, 2, 3});
    SP sp(1); sp[0].temp = 0.5f;
    A a; a.t(lg).t(sp.operand()).i("M", 1).i("n_vocab", 4);
    CHECK_OK(run("sample_temp", a));
    CHECK_EQ(lg.at(0), 2.0f);
    CHECK_EQ(lg.at(1), 6.0f);

    T ci(RAD_I32, {1, 2}), cv(RAD_F32, {1, 2});
    SP spk(1); spk[0].top_k = 2;
    CHECK_OK(run("sample_topk", A().t(lg).t(spk.operand()).t(ci).t(cv).i("M", 1).i("n_vocab", 4)));
    CHECK_EQ(ci.iat(0), 1LL);       /* the tie between index 1 and 3 goes to the lower first */
    CHECK_EQ(ci.iat(1), 3LL);
    CHECK_EQ(cv.at(0), 6.0f);

    /* A row's top_k narrower than the buffer leaves holes, which every later stage skips. */
    T ci2(RAD_I32, {1, 4}), cv2(RAD_F32, {1, 4});
    SP sp1(1); sp1[0].top_k = 1;
    CHECK_OK(run("sample_topk", A().t(lg).t(sp1.operand()).t(ci2).t(cv2).i("M", 1).i("n_vocab", 4)));
    CHECK_EQ(ci2.iat(0), 1LL);
    CHECK_EQ(ci2.iat(1), -1LL);
    CHECK(cv2.at(1) == -INFINITY);

    T tk(RAD_I32, {1});
    SP spa(1);
    CHECK_OK(run("sample_argmax", A().t(lg).t(spa.operand()).t(tk).i("M", 1).i("n_vocab", 4)));
    CHECK_EQ(tk.iat(0), 1LL);

    /* temp <= 0 leaves the row untouched: greedy is sample_argmax, not a special temperature. */
    SP spz(1); spz[0].temp = 0.0f;
    CHECK_OK(run("sample_temp", A().t(lg).t(spz.operand()).i("M", 1).i("n_vocab", 4)));
    CHECK_EQ(lg.at(1), 6.0f);
}

/* The raw distribution's summary: max, sum of exp(l - max), the k largest with the lower id first
 * on a tie, slots past the vocabulary as holes, global ids under an offset, and a row without the
 * flag left as it was. */
TEST(op_sample_logprobs) {
    T lg(RAD_F32, {2, 4}); lg.f({1, 3, 2, 3,  0, 0, 0, 0});
    T st(RAD_F32, {2, 2 + 2 * 5});
    st.f(std::vector<float>(2 * 12, 9.0f));
    SP sp(2); sp[0].flags = RAD_SP_LOGPROBS;
    CHECK_OK(run("sample_logprobs", A().t(lg).t(sp.operand()).t(st).i("M", 2).i("n_vocab", 4).i("k", 5).i("vocab_off", 100)));
    CHECK_EQ(st.at(0), 3.0f);
    CHECK_NEAR(st.at(1), std::exp(-2.0f) + 1.0f + std::exp(-1.0f) + 1.0f, 1e-6);
    CHECK_EQ(st.at(2), 101.0f); CHECK_EQ(st.at(3), 3.0f);     /* the tie: id 1 before id 3 */
    CHECK_EQ(st.at(4), 103.0f); CHECK_EQ(st.at(5), 3.0f);
    CHECK_EQ(st.at(6), 102.0f); CHECK_EQ(st.at(7), 2.0f);
    CHECK_EQ(st.at(8), 100.0f); CHECK_EQ(st.at(9), 1.0f);
    CHECK_EQ(st.at(10), -1.0f);                                /* four tokens, five slots */
    CHECK(st.at(11) == -INFINITY);
    CHECK_EQ(st.at(12), 9.0f);                                 /* row 1 asked for nothing */
}

TEST(op_sample_narrowing) {
    /* Two candidates whose probabilities are 3/4 and 1/4. */
    const float ln3 = 1.09861229f;
    T ci(RAD_I32, {1, 2}); ci.n({5, 7});
    T cv(RAD_F32, {1, 2}); cv.f({ln3, 0});
    SP sp(1); sp[0].top_p = 0.7f;
    A a; a.t(ci).t(cv).t(sp.operand()).i("M", 1).i("n_cand", 2);
    CHECK_OK(run("sample_topp", a));
    CHECK_EQ(ci.iat(0), 5LL);
    CHECK_EQ(ci.iat(1), -1LL);              /* dropped: index -1, value -infinity */
    CHECK(cv.at(1) == -INFINITY);

    T ci2(RAD_I32, {1, 2}); ci2.n({5, 7});
    T cv2(RAD_F32, {1, 2}); cv2.f({ln3, 0});
    SP sp2(1); sp2[0].top_p = 0.9f;
    CHECK_OK(run("sample_topp", A().t(ci2).t(cv2).t(sp2.operand()).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(ci2.iat(1), 7LL);              /* 0.75 alone does not reach 0.9 */

    T ci3(RAD_I32, {1, 2}); ci3.n({5, 7});
    T cv3(RAD_F32, {1, 2}); cv3.f({ln3, 0});
    SP sp3(1); sp3[0].min_p = 0.5f;
    CHECK_OK(run("sample_minp", A().t(ci3).t(cv3).t(sp3.operand()).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(ci3.iat(1), -1LL);             /* 1/3 of the peak is below 0.5 */

    T ci4(RAD_I32, {1, 2}); ci4.n({5, 7});
    T cv4(RAD_F32, {1, 2}); cv4.f({ln3, 0});
    SP sp4(1); sp4[0].min_p = 0.2f;
    CHECK_OK(run("sample_minp", A().t(ci4).t(cv4).t(sp4.operand()).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(ci4.iat(1), 7LL);

    /* An identity setting is a no-op rather than a narrowing: top_p 1 keeps everything. */
    T ci5(RAD_I32, {1, 2}); ci5.n({5, 7});
    T cv5(RAD_F32, {1, 2}); cv5.f({ln3, 0});
    SP sp5(1);
    CHECK_OK(run("sample_topp", A().t(ci5).t(cv5).t(sp5.operand()).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(ci5.iat(1), 7LL);
}

TEST(op_sample_xtc) {
    /* Two candidates both above the threshold, and probability 1 so the draw always fires: the
     * more likely one is dropped and the least likely above the threshold survives, the inversion
     * the stage exists for. */
    T ci(RAD_I32, {1, 2}); ci.n({5, 7});
    T cv(RAD_F32, {1, 2}); cv.f({0.0f, 0.0f});
    SP sp(1); sp[0].xtc_probability = 1.0f; sp[0].xtc_threshold = 0.4f; sp[0].flags = RAD_SP_XTC;
    A a; a.t(ci).t(cv).t(sp.operand()).i("M", 1).i("n_cand", 2);
    CHECK_OK(run("sample_xtc", a));
    CHECK_EQ(ci.iat(0), -1LL);
    CHECK_EQ(ci.iat(1), 7LL);

    /* One candidate above the threshold is a no-op: dropping it would leave the row no choice of
     * its own. */
    T ci2(RAD_I32, {1, 2}); ci2.n({5, 7});
    T cv2(RAD_F32, {1, 2}); cv2.f({0.0f, -80.0f});
    SP sp2(1); sp2[0].xtc_probability = 1.0f; sp2[0].xtc_threshold = 0.4f;
    CHECK_OK(run("sample_xtc", A().t(ci2).t(cv2).t(sp2.operand()).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(ci2.iat(0), 5LL);
    CHECK_EQ(ci2.iat(1), 7LL);
}

TEST(op_sample_typical) {
    /* A uniform distribution is entirely typical: every candidate's surprisal is the entropy, so
     * nothing is dropped whatever typical_p asks. */
    T ci(RAD_I32, {1, 4}); ci.n({1, 2, 3, 4});
    T cv(RAD_F32, {1, 4}); cv.f({0, 0, 0, 0});
    SP sp(1); sp[0].typical_p = 0.5f;
    A a; a.t(ci).t(cv).t(sp.operand()).i("M", 1).i("n_cand", 4);
    CHECK_OK(run("sample_typical", a));
    for (int i = 0; i < 4; ++i) CHECK(ci.iat(i) >= 0);

    /* A peaked row: logits {4, 0, 0} are probabilities {0.964, 0.018, 0.018}, entropy 0.180. The
     * peak's surprisal is 0.037 (distance 0.143) and the tail's 4.017 (distance 3.837). So the
     * peak is the typical one and the tail is dropped, the opposite of what "exclude the most
     * likely" suggests: typical sampling is a distance from the entropy, not a rank.
     *
     * typical_p 0.1 is reached by the peak alone (0.964), so the cut lands at its distance. */
    T ci2(RAD_I32, {1, 3}); ci2.n({1, 2, 3});
    T cv2(RAD_F32, {1, 3}); cv2.f({4.0f, 0.0f, 0.0f});
    SP sp2(1); sp2[0].typical_p = 0.1f;
    CHECK_OK(run("sample_typical", A().t(ci2).t(cv2).t(sp2.operand()).i("M", 1).i("n_cand", 3)));
    check_eq_i(ci2, {1LL, -1LL, -1LL});
}

TEST(op_sample_mask) {
    T lg(RAD_F32, {1, 4}); lg.f({1, 2, 3, 4});
    T bm(RAD_U32, {1, 1}); bm.n({0x5});     /* a set bit means allowed: tokens 0 and 2 */
    SP sp(1); sp[0].mask_row = 0; sp[0].flags = RAD_SP_MASK;
    A a; a.t(lg).t(sp.operand()).t(bm).i("M", 1).i("n_vocab", 4);
    CHECK_OK(run("sample_mask", a));
    CHECK_EQ(lg.at(0), 1.0f);
    CHECK(lg.at(1) == -INFINITY);
    CHECK_EQ(lg.at(2), 3.0f);
    CHECK(lg.at(3) == -INFINITY);

    /* mask_row -1 is an unconstrained sequence sharing the plane with a constrained one. */
    T l2(RAD_F32, {1, 4}); l2.f({1, 2, 3, 4});
    SP sp2(1); sp2[0].mask_row = -1; sp2[0].flags = RAD_SP_MASK;
    CHECK_OK(run("sample_mask", A().t(l2).t(sp2.operand()).t(bm).i("M", 1).i("n_vocab", 4)));
    CHECK_EQ(l2.at(1), 2.0f);
}

TEST(op_sample_pick) {
    /* A degenerate distribution has one answer whatever the draw is. */
    T ci(RAD_I32, {1, 2}); ci.n({5, 7});
    T cv(RAD_F32, {1, 2}); cv.f({0.0f, -80.0f});
    T tk(RAD_I32, {1});
    SP sp(1); sp[0].seed = 12345; sp[0].pos = 0;
    A a; a.t(ci).t(cv).t(sp.operand()).t(tk).i("M", 1).i("n_cand", 2);
    CHECK_OK(run("sample_pick", a));
    CHECK_EQ(tk.iat(0), 5LL);

    /* Determinism: the same (seed, pos) gives the same token, every time. */
    T ci2(RAD_I32, {1, 2}); ci2.n({5, 7});
    T cv2(RAD_F32, {1, 2}); cv2.f({0.0f, 0.0f});
    int64_t first = -1;
    for (int rep = 0; rep < 4; ++rep) {
        T tk2(RAD_I32, {1});
        CHECK_OK(run("sample_pick", A().t(ci2).t(cv2).t(sp.operand()).t(tk2).i("M", 1).i("n_cand", 2)));
        if (rep == 0) first = tk2.iat(0);
        CHECK_EQ(tk2.iat(0), first);
    }
    CHECK(first == 5 || first == 7);

    /* The stream is not constant: over a run of positions an even split produces both. */
    int saw5 = 0, saw7 = 0;
    for (int off = 0; off < 64; ++off) {
        SP spo(1); spo[0].seed = 12345; spo[0].pos = (uint64_t)off;
        T tk3(RAD_I32, {1});
        CHECK_OK(run("sample_pick", A().t(ci2).t(cv2).t(spo.operand()).t(tk3).i("M", 1).i("n_cand", 2)));
        if (tk3.iat(0) == 5) ++saw5; else ++saw7;
    }
    CHECK(saw5 > 8);
    CHECK(saw7 > 8);

    /* A dropped candidate is skipped, never picked. */
    T ci3(RAD_I32, {1, 2}); ci3.n({-1, 7});
    T cv3(RAD_F32, {1, 2}); cv3.f({-INFINITY, 0.0f});
    T tk4(RAD_I32, {1});
    CHECK_OK(run("sample_pick", A().t(ci3).t(cv3).t(sp.operand()).t(tk4).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(tk4.iat(0), 7LL);
}

TEST(op_sample_merge_topk) {
    /* Two ranks' candidate sets, already carrying global token ids, as (u32 id, f32 logit) pairs.
     * The merge is the k largest across both, descending. */
    T gt(RAD_U32, {1, 8});
    float* gf = (float*)gt.t.data;
    uint32_t* gi = (uint32_t*)gt.t.data;
    gi[0] = 11; gf[1] = 3.0f;      /* rank 0 */
    gi[2] = 12; gf[3] = 1.0f;
    gi[4] = 20; gf[5] = 4.0f;      /* rank 1 */
    gi[6] = 21; gf[7] = 2.0f;
    T ci(RAD_I32, {1, 3}), cv(RAD_F32, {1, 3});
    SP sp(1);
    A a; a.t(gt).t(sp.operand()).t(ci).t(cv).i("M", 1).i("n_cand", 3);
    CHECK_OK(run("sample_merge_topk", a));
    CHECK_EQ(ci.iat(0), 20LL); CHECK_EQ(cv.at(0), 4.0f);
    CHECK_EQ(ci.iat(1), 11LL); CHECK_EQ(cv.at(1), 3.0f);
    CHECK_EQ(ci.iat(2), 21LL); CHECK_EQ(cv.at(2), 2.0f);

    /* Holes (id 0xffffffff, logit -inf) are skipped: with fewer live candidates than n_cand the
     * tail is -1, also through an i64 cand_idx that would show a widened hole id. */
    T gh(RAD_U32, {1, 4});
    uint32_t* hi = (uint32_t*)gh.t.data;
    float* hf = (float*)gh.t.data;
    hi[0] = 11; hf[1] = 3.0f;
    hi[2] = 0xffffffffu; hf[3] = -INFINITY;
    T hci(RAD_I64, {1, 2}), hcv(RAD_F32, {1, 2});
    CHECK_OK(run("sample_merge_topk", A().t(gh).t(sp.operand()).t(hci).t(hcv).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(hci.iat(0), 11LL);
    CHECK_EQ(hci.iat(1), -1LL);
}

/* ------------------------------------------------------------------ the history stages, per row */

/* Every row reads its own row of the history plane. hist_off is an offset within the row, so the
 * engine stages 0 for every row, and a second sampled row (another sequence, or a speculative
 * verify's next position) is penalised against its own tokens, not left alone. */
TEST(op_sample_history_stages_read_each_rows_own_row) {
    T lg(RAD_F32, {2, 4}); lg.f({1, 1, 1, 1,  1, 1, 1, 1});
    T hist(RAD_I32, {2, 3}); hist.n({0, 0, 0,  3, 3, 3});
    SP sp(2);
    for (size_t m = 0; m < 2; ++m) {
        sp[m].rep_penalty = 2.0f; sp[m].hist_len = 3; sp[m].flags = RAD_SP_PENALTY;
    }
    A a; a.t(lg).t(sp.operand()).t(hist).i("M", 2).i("n_vocab", 4);
    CHECK_OK(run("sample_penalties", a));
    CHECK_NEAR(lg.at(0), 0.5f, 1e-6);          /* row 0 penalises token 0 ... */
    CHECK_NEAR(lg.at(3), 1.0f, 1e-6);
    CHECK_NEAR(lg.at(4 + 3), 0.5f, 1e-6);      /* ... and row 1 token 3, from its own row */
    CHECK_NEAR(lg.at(4 + 0), 1.0f, 1e-6);

    /* The same for DRY: row 1's history "a b c a b" repeats, row 0's does not. */
    T l2(RAD_F32, {2, 4}); l2.f({0, 0, 0, 0,  0, 0, 0, 0});
    T h2(RAD_I32, {2, 5}); h2.n({0, 1, 2, 3, 0,  0, 1, 2, 0, 1});
    SP sd(2);
    for (size_t m = 0; m < 2; ++m) {
        sd[m].dry_multiplier = 1.0f; sd[m].dry_base = 2.0f; sd[m].dry_allowed_length = 2;
        sd[m].hist_len = 5; sd[m].flags = RAD_SP_DRY;
    }
    CHECK_OK(run("sample_dry", A().t(l2).t(sd.operand()).t(h2).i("M", 2).i("n_vocab", 4)));
    for (int i = 0; i < 4; ++i) CHECK_EQ(l2.at(i), 0.0f);
    CHECK_NEAR(l2.at(4 + 2), -1.0f, 1e-6);
}

/* A split vocabulary: the history holds global ids and the row is this rank's shard, so a token's
 * column is its id less vocab_off, and an id another rank owns is not a column here at all. */
TEST(op_sample_history_stages_subtract_the_vocab_offset) {
    /* This rank holds ids 4..7. */
    T lg(RAD_F32, {1, 4}); lg.f({1, 1, 1, 1});
    T hist(RAD_I32, {1, 3}); hist.n({5, 1, 6});
    SP sp(1);
    sp[0].rep_penalty = 2.0f; sp[0].hist_len = 3; sp[0].flags = RAD_SP_PENALTY;
    CHECK_OK(run("sample_penalties", A().t(lg).t(sp.operand()).t(hist).i("M", 1).i("n_vocab", 4).i("vocab_off", 4)));
    CHECK_NEAR(lg.at(0), 1.0f, 1e-6);          /* id 4: not in the history */
    CHECK_NEAR(lg.at(1), 0.5f, 1e-6);          /* id 5 */
    CHECK_NEAR(lg.at(2), 0.5f, 1e-6);          /* id 6 */
    CHECK_NEAR(lg.at(3), 1.0f, 1e-6);          /* id 7; and id 1 is rank 0's, not column 1 */

    /* DRY: "4 5 7 4 5" repeats "4 5", so id 7 (column 3) is the continuation. */
    T l2(RAD_F32, {1, 4}); l2.f({0, 0, 0, 0});
    T h2(RAD_I32, {1, 5}); h2.n({4, 5, 7, 4, 5});
    SP sd(1);
    sd[0].dry_multiplier = 1.0f; sd[0].dry_base = 2.0f; sd[0].dry_allowed_length = 2;
    sd[0].hist_len = 5; sd[0].flags = RAD_SP_DRY;
    CHECK_OK(run("sample_dry", A().t(l2).t(sd.operand()).t(h2).i("M", 1).i("n_vocab", 4).i("vocab_off", 4)));
    CHECK_NEAR(l2.at(3), -1.0f, 1e-6);
    CHECK_EQ(l2.at(0), 0.0f);
    CHECK_EQ(l2.at(1), 0.0f);
    CHECK_EQ(l2.at(2), 0.0f);
}

/* repeat_last_n and dry_penalty_last_n are llama.cpp's: 0 is OFF, negative is the whole history,
 * n > 0 is the last n tokens. */
TEST(op_sample_history_window_of_zero_turns_the_stage_off) {
    auto penal = [](int32_t last_n) {
        T lg(RAD_F32, {1, 4}); lg.f({1, 1, 1, 1});
        T hist(RAD_I32, {1, 3}); hist.n({0, 1, 2});
        SP sp(1);
        sp[0].rep_penalty = 2.0f; sp[0].hist_len = 3; sp[0].penalty_last_n = last_n;
        sp[0].flags = RAD_SP_PENALTY;
        A a; a.t(lg).t(sp.operand()).t(hist).i("M", 1).i("n_vocab", 4);
        CHECK_OK(run("sample_penalties", a));
        return std::vector<float>{ lg.at(0), lg.at(1), lg.at(2) };
    };
    const auto off = penal(0), all = penal(-1), tail = penal(2);
    CHECK_EQ(off[0], 1.0f); CHECK_EQ(off[1], 1.0f); CHECK_EQ(off[2], 1.0f);
    CHECK_NEAR(all[0], 0.5f, 1e-6); CHECK_NEAR(all[2], 0.5f, 1e-6);
    CHECK_EQ(tail[0], 1.0f);                   /* the window is the tail */
    CHECK_NEAR(tail[1], 0.5f, 1e-6); CHECK_NEAR(tail[2], 0.5f, 1e-6);

    T l2(RAD_F32, {1, 4}); l2.f({0, 0, 0, 0});
    T h2(RAD_I32, {1, 5}); h2.n({0, 1, 2, 0, 1});
    SP sd(1);
    sd[0].dry_multiplier = 1.0f; sd[0].dry_base = 2.0f; sd[0].dry_allowed_length = 2;
    sd[0].hist_len = 5; sd[0].dry_penalty_last_n = 0; sd[0].flags = RAD_SP_DRY;
    A b; b.t(l2).t(sd.operand()).t(h2).i("M", 1).i("n_vocab", 4);
    CHECK_OK(run("sample_dry", b));
    CHECK_EQ(l2.at(2), 0.0f);
}

/* DRY penalises a token once, by its longest repeat. History "a b x a b x a b": the suffix "a b"
 * also ends at position 1 (a repeat of 2) and at position 4 (a repeat of 5), and x follows both.
 * llama.cpp takes the longer: 1 * 2^(5-2) = 8; summing would give 9. */
TEST(op_sample_dry_penalises_each_token_once_by_its_longest_repeat) {
    T lg(RAD_F32, {1, 3}); lg.f({0, 0, 0});
    T hist(RAD_I32, {1, 8}); hist.n({0, 1, 2, 0, 1, 2, 0, 1});
    SP sp(1);
    sp[0].dry_multiplier = 1.0f; sp[0].dry_base = 2.0f; sp[0].dry_allowed_length = 2;
    sp[0].hist_len = 8; sp[0].flags = RAD_SP_DRY;
    A a; a.t(lg).t(sp.operand()).t(hist).i("M", 1).i("n_vocab", 3);
    CHECK_OK(run("sample_dry", a));
    CHECK_EQ(lg.at(2), -8.0f);
    CHECK_EQ(lg.at(0), 0.0f);
    CHECK_EQ(lg.at(1), 0.0f);
}

/* The breakers reach the kernel. A position the breaker plane marks holds a whole sequence
 * breaker, which DRY never penalises, and the row's dry_rep_limit caps how long a repeat may
 * count, down to "not at all" below allowed_length. */
TEST(op_sample_dry_honours_the_breaker_plane_and_the_repeat_limit) {
    auto dry = [](int32_t rep_limit, bool mark_x) {
        T lg(RAD_F32, {1, 3}); lg.f({0, 0, 0});
        T hist(RAD_I32, {1, 8}); hist.n({0, 1, 2, 0, 1, 2, 0, 1});
        T brk(RAD_U8, {1, 8});
        for (int i = 0; i < 8; ++i) st_int(RAD_U8, brk.t.data, i, 0);
        if (mark_x) { st_int(RAD_U8, brk.t.data, 2, 1); st_int(RAD_U8, brk.t.data, 5, 1); }
        SP sp(1);
        sp[0].dry_multiplier = 1.0f; sp[0].dry_base = 2.0f; sp[0].dry_allowed_length = 2;
        sp[0].hist_len = 8; sp[0].dry_rep_limit = rep_limit; sp[0].flags = RAD_SP_DRY;
        A a; a.t(lg).t(sp.operand()).t(hist).t(brk).i("M", 1).i("n_vocab", 3);
        CHECK_OK(run("sample_dry", a));
        return lg.at(2);
    };
    CHECK_EQ(dry(0, false), -8.0f);            /* the plane present and empty changes nothing */
    CHECK_EQ(dry(0, true), 0.0f);              /* x is a breaker */
    CHECK_EQ(dry(3, false), -2.0f);            /* the repeat of 5 counts as 3: 2^(3-2) */
    CHECK_EQ(dry(1, false), 0.0f);             /* below allowed_length nothing counts */
}

/* ------------------------------------------------------------------ greedy rows in a mixed batch */

/* A greedy row's token is the argmax's. In a batch mixing greedy and sampled rows the argmax and
 * the candidate chain both run over every row, so every candidate stage must treat a greedy row as
 * having no candidates, or the pick replaces its argmax with a draw. */
TEST(op_sample_candidate_stages_leave_a_greedy_row_alone) {
    T lg(RAD_F32, {2, 4}); lg.f({0, 5, 0, 0,  -80, -80, 0, -80});
    SP sp(2);
    sp[0].flags = RAD_SP_GREEDY;
    sp[0].seed = 1; sp[1].seed = 1;

    T ci(RAD_I32, {2, 4}), cv(RAD_F32, {2, 4});
    A k; k.t(lg).t(sp.operand()).t(ci).t(cv).i("M", 2).i("n_vocab", 4);
    CHECK_OK(run("sample_topk", k));
    for (int i = 0; i < 4; ++i) CHECK_EQ(ci.iat(i), -1LL);   /* row 0: no candidates */
    CHECK_EQ(ci.iat(4), 2LL);                                /* row 1: its own set */

    T tk(RAD_I32, {2}); tk.n({1, -7});                      /* the argmax already wrote row 0 */
    CHECK_OK(run("sample_pick", A().t(ci).t(cv).t(sp.operand()).t(tk).i("M", 2).i("n_cand", 4)));
    CHECK_EQ(tk.iat(0), 1LL);
    CHECK_EQ(tk.iat(1), 2LL);

    /* The narrowing stages leave a greedy row's set as it is, holes or not. */
    T c2(RAD_I32, {1, 2}); c2.n({5, 7});
    T v2(RAD_F32, {1, 2}); v2.f({0.0f, 0.0f});
    SP sg(1); sg[0].flags = RAD_SP_GREEDY; sg[0].top_p = 0.3f;
    CHECK_OK(run("sample_topp", A().t(c2).t(v2).t(sg.operand()).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(c2.iat(1), 7LL);

    /* The merge writes a greedy row an empty set. */
    T gt(RAD_U32, {1, 4});
    uint32_t* gi = (uint32_t*)gt.t.data;
    float* gf = (float*)gt.t.data;
    gi[0] = 11; gf[1] = 3.0f; gi[2] = 20; gf[3] = 4.0f;
    T mi(RAD_I32, {1, 2}), mv(RAD_F32, {1, 2});
    CHECK_OK(run("sample_merge_topk", A().t(gt).t(sg.operand()).t(mi).t(mv).i("M", 1).i("n_cand", 2)));
    CHECK_EQ(mi.iat(0), -1LL);
    CHECK_EQ(mi.iat(1), -1LL);
}

/* The pick's fall-through never lands on a masked candidate. top-k fills its width from a masked
 * row, so the grammar's forbidden tokens sit at -infinity at the tail of the set, and a draw that
 * walks past every comparison (float drift at the top of the range) takes the last candidate,
 * which must be the last one the distribution allows. A NaN logit makes the sum NaN and forces
 * the fall-through on every draw, which makes the case checkable. */
TEST(op_sample_pick_falls_through_to_an_allowed_candidate) {
    T ci(RAD_I32, {1, 3}); ci.n({5, 6, 7});
    T cv(RAD_F32, {1, 3}); cv.f({0.0f, NAN, -INFINITY});
    SP sp(1); sp[0].seed = 3;
    for (uint64_t pos = 0; pos < 8; ++pos) {
        sp[0].pos = pos;
        T tk(RAD_I32, {1});
        CHECK_OK(run("sample_pick", A().t(ci).t(cv).t(sp.operand()).t(tk).i("M", 1).i("n_cand", 3)));
        CHECK_EQ(tk.iat(0), 5LL);
    }
}

/* The pick's draw is rad_sample.h's, on the pick's key: the same uniform the host reference and
 * every other implementation take for (seed, pos). Two candidates at 1/4 and 3/4 split exactly at
 * u = 0.25, so the token says which side the draw fell. */
TEST(op_sample_pick_draws_the_specified_uniform) {
    const float ln3 = 1.09861229f;
    int agree = 0;
    for (uint64_t pos = 0; pos < 64; ++pos) {
        T ci(RAD_I32, {1, 2}); ci.n({5, 7});
        T cv(RAD_F32, {1, 2}); cv.f({0.0f, ln3});
        SP sp(1); sp[0].seed = 99; sp[0].pos = pos;
        T tk(RAD_I32, {1});
        A a; a.t(ci).t(cv).t(sp.operand()).t(tk).i("M", 1).i("n_cand", 2);
        CHECK_OK(run("sample_pick", a));
        const float u = rad_sample_uniform01(99 ^ RAD_SAMPLE_KEY_PICK, pos);
        const int64_t want = u < 0.25f ? 5 : 7;
        if (std::fabs(u - 0.25f) > 1e-5f) { CHECK_EQ(tk.iat(0), want); ++agree; }
    }
    CHECK(agree > 60);
}

/* ================================================================== the n-gram ban */
/* Unlimited-OCR's SlidingWindowNoRepeatNgramProcessor, ported straight from
 * modeling_unlimitedocr.py:353-383 as the oracle's second formulation. `s` is the row's history
 * oldest first; `whitelist` is its `whitelist_token_ids`, removed from the banned set after it is
 * built (line 379). The result marks every global token id it bans. */
static std::vector<char> ref_ngram_banned(const std::vector<int32_t>& s, int n, int window,
                                          const std::vector<int32_t>& whitelist = {}) {
    std::vector<char> banned(256, 0);
    if (n <= 0 || (int64_t)s.size() < (int64_t)n) return banned;
    const int64_t len = (int64_t)s.size();
    const int64_t search_start = window > 0 ? std::max<int64_t>(0, len - window) : 0;
    const int64_t search_end   = len - n + 1;
    if (search_end <= search_start) return banned;
    std::vector<int32_t> prefix;
    if (n > 1) prefix.assign(s.begin() + (size_t)(len - n + 1), s.end());
    for (int64_t idx = search_start; idx < search_end; ++idx) {
        bool match = true;
        for (size_t j = 0; j < prefix.size(); ++j)
            if (s[(size_t)(idx + (int64_t)j)] != prefix[j]) { match = false; break; }
        if (!match) continue;
        const int32_t tok = s[(size_t)(idx + n - 1)];
        if (tok >= 0 && tok < (int32_t)banned.size()) banned[(size_t)tok] = 1;
    }
    for (int32_t id : whitelist)
        if (id >= 0 && id < (int32_t)banned.size()) banned[(size_t)id] = 0;
    return banned;
}

/* The op over one row: returns the banned global ids it wrote as -infinity, and whether every other
 * column is bit-for-bit its input. `whitelist` ids arrive as the bitmask operand (a set bit marks
 * an exempt column); an empty list passes an all-zero plane, and `no_operand` passes no 5th
 * operand at all -- the default serving form. */
static std::vector<int32_t> ref_ngram_op(const std::vector<int32_t>& s, int n, int window,
                                         int n_vocab, bool* untouched_out,
                                         const std::vector<int32_t>& whitelist = {},
                                         bool no_operand = false) {
    const int64_t H = 8;   /* the history plane's extent in these cases */
    T lg(RAD_F32, {1, n_vocab});
    std::vector<float> in((size_t)n_vocab);
    for (int64_t i = 0; i < n_vocab; ++i) in[(size_t)i] = 0.5f * (float)i - 1.0f;
    lg.f(in);
    T hist(RAD_I32, {1, H});
    std::vector<int64_t> hv((size_t)H, 0);
    for (size_t i = 0; i < s.size() && i < (size_t)H; ++i) hv[i] = s[i];
    hist.n(hv);

    SP sp(1);
    sp[0].hist_off = 0;
    sp[0].hist_len = (int32_t)std::min<size_t>(s.size(), (size_t)H);
    T ng(RAD_I32, {1, 2}); ng.n({ n, window });
    const int64_t words = (n_vocab + 31) / 32;
    T wl(RAD_I32, {1, words});
    std::vector<int64_t> wv((size_t)words, 0);
    for (int32_t id : whitelist)
        if (id >= 0 && id < n_vocab) wv[(size_t)(id >> 5)] |= 1LL << (id & 31);
    wl.n(wv);

    A a; a.t(lg).t(sp.operand()).t(hist).t(ng);
    if (!no_operand) a.t(wl);
    a.i("M", 1).i("n_vocab", n_vocab);
    if (run("sample_ngram_ban", a) != RAD_OK) return { -99 };

    std::vector<int32_t> banned;
    bool untouched = true;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = lg.at(i);
        if (std::isinf(v) && v < 0.0f) banned.push_back((int32_t)i);
        else if (std::memcmp(&v, &in[(size_t)i], 4) != 0) untouched = false;
    }
    if (untouched_out) *untouched_out = untouched;
    return banned;
}

/* The reference's banned set and the op's, over:
 *   - every binary history of length 0..6, n 1..4 and windows 0, 2, 3, 4 and 64. A binary
 *     alphabet makes repeats and the "abcabc" shapes dense, and lengths short of, equal to and
 *     longer than n cover the early exits;
 *   - 200 random histories over five ids, lengths 1..24, n 1..8 and windows 0..16, where the
 *     window boundary falls inside repeated runs;
 *   - 300 of those shapes repeated with a random whitelist of 0..32 ids (some outside the
 *     vocabulary), asserting `banned.difference_update(self.whitelist)`: the whitelist removes
 *     bans and bans nothing, and every column it spares keeps its input bits;
 *   - the named shapes: an n-gram whose last token is the window's last (idx == search_end - 1),
 *     an n-gram that starts at search_start while an earlier copy starts before it, n == 1 (the
 *     empty prefix, every window token banned) and n == 0 (off), each once with a whitelist. */
TEST(op_sample_ngram_ban_matches_the_reference_processor) {
    int64_t trials = 0, mismatches = 0, bans = 0, wl_trials = 0, wl_bans = 0;
    bool all_untouched = true;

    auto trial = [&](const std::vector<int32_t>& s_in, int n, int window,
                     const std::vector<int32_t>& whitelist = {}, bool wl_case = false) {
        /* The engine's plane holds the LAST H tokens of the sequence (build_step truncates the
         * oldest), so the oracle and the op must both see that span. */
        const std::vector<int32_t> s = s_in.size() > 8
                                           ? std::vector<int32_t>(s_in.end() - 8, s_in.end())
                                           : s_in;
        const int n_vocab = 8;
        bool untouched = true;
        const std::vector<int32_t> got = ref_ngram_op(s, n, window, n_vocab, &untouched, whitelist);
        if (got.size() == 1 && got[0] == -99) { ++mismatches; return; }
        const std::vector<char> want = ref_ngram_banned(s, n, window, whitelist);
        ++trials;
        bans += (int64_t)got.size();
        if (wl_case) { ++wl_trials; wl_bans += (int64_t)got.size(); }
        all_untouched = all_untouched && untouched;
        int64_t live = 0;
        for (int id = 0; id < n_vocab; ++id) live += want[(size_t)id] ? 1 : 0;
        if (live != (int64_t)got.size()) { ++mismatches; return; }
        for (int32_t id : got)
            if (id < 0 || id >= n_vocab || !want[(size_t)id]) { ++mismatches; return; }
    };

    /* Every binary history of length 0..6. */
    for (int64_t len = 0; len <= 6; ++len) {
        for (int64_t bits = 0; bits < (int64_t)1 << len; ++bits) {
            std::vector<int32_t> s;
            for (int64_t i = 0; i < len; ++i) s.push_back((int32_t)((bits >> i) & 1));
            for (int n = 1; n <= 4; ++n)
                for (int w : { 0, 2, 3, 4, 64 }) trial(s, n, w);
        }
    }

    /* Random histories over five ids: 200 plain, then 300 with random whitelists (0..32 ids over a
     * range wider than the vocabulary, so exempt, non-banned and out-of-vocabulary ids all occur). */
    uint32_t rs = 0x9e3779b9u;
    for (int it = 0; it < 500; ++it) {
        const int64_t len = 1 + (int64_t)((lcg32(rs) >> 8) % 24u);
        std::vector<int32_t> s((size_t)len);
        for (int64_t i = 0; i < len; ++i) s[(size_t)i] = (int32_t)((lcg32(rs) >> 12) % 5u);
        const int n = 1 + (int)((lcg32(rs) >> 8) % 8u);
        const int w = (int)((lcg32(rs) >> 8) % 17u);
        if (it < 200) {
            trial(s, n, w);
        } else {
            const int k = (int)((lcg32(rs) >> 8) % 33u);           /* 0..32 ids, empty included */
            std::vector<int32_t> wl((size_t)k);
            for (int j = 0; j < k; ++j)
                wl[(size_t)j] = (int32_t)((lcg32(rs) >> 12) % 12u); /* 8..11 are out of vocab */
            trial(s, n, w, wl, true);
        }
    }

    /* The named shapes. [4,1,2, 4,1,2, 4,1,2] with n 3 and window 6: the newest complete n-gram
     * starts exactly at search_end - 1, and the earlier copy at search_start bans the same token;
     * window 3 moves search_start so that only the spanning copy is searched. */
    trial({ 4, 1, 2, 4, 1, 2, 4, 1, 2 }, 3, 6);
    trial({ 4, 1, 2, 4, 1, 2, 4, 1, 2 }, 3, 3);
    trial({ 1, 1, 1, 1, 1, 1 }, 2, 4);        /* repeated tokens, every position matches */
    trial({ 1, 1, 1, 1, 1, 1 }, 1, 3);        /* n 1: the entire window is banned */
    trial({ 1, 1, 1, 1, 1, 1 }, 0, 3);        /* off */
    trial({ 7, 2, 7, 2, 7 }, 2, 0);           /* window 0: the whole span */
    /* The same shapes with whitelists: the banned token exempted (ban vanishes), a token that
     * would not be banned exempted (inert), an out-of-vocabulary id (inert) and n 0 with a
     * whitelist (still off). */
    trial({ 4, 1, 2, 4, 1, 2, 4, 1, 2 }, 3, 6, { 2 }, true);   /* a non-banned id: inert */
    trial({ 4, 1, 2, 4, 1, 2, 4, 1, 2 }, 3, 6, { 4 }, true);   /* the banned id: ban vanishes */
    trial({ 4, 1, 2, 4, 1, 2, 4, 1, 2 }, 3, 6, { 4, 2 }, true);
    trial({ 1, 1, 1, 1, 1, 1 }, 1, 3, { 1 }, true);        /* n 1, the whole window exempted */
    trial({ 1, 1, 1, 1, 1, 1 }, 1, 3, { 7 }, true);        /* out of vocabulary: inert */
    trial({ 1, 1, 1, 1, 1, 1 }, 0, 3, { 1 }, true);        /* off stays off with a whitelist */
    trial({ 7, 2, 7, 2, 7 }, 2, 0, { 7, 2 }, true);        /* every banned token exempted */

    /* The whitelist as a plain bitmask must agree with the same case with the operand absent
     * (the reference's empty whitelist): an all-zero plane bans exactly what no plane bans. */
    {
        bool u1 = true, u2 = true;
        const std::vector<int32_t> s = { 4, 1, 2, 4, 1, 2, 4, 1 };
        const std::vector<int32_t> a = ref_ngram_op(s, 3, 0, 8, &u1);
        const std::vector<int32_t> b = ref_ngram_op(s, 3, 0, 8, &u2, {}, true);
        CHECK(a == b);
        CHECK(!a.empty());
    }

    CHECK(trials > 2500);
    CHECK(mismatches == 0);
    CHECK(bans > 0);
    CHECK(wl_trials >= 300);
    /* The whitelist bites: random whitelists leave bans on the table AND remove some, so a
     * kernel that ignored the plane would fail the sweeps above, not merely agree with them. */
    CHECK(wl_bans > 0);
    /* Every column the reference does not ban is bit-for-bit its input: the op writes -infinity
     * and nothing else, so penalties and temperature see the same numbers. */
    CHECK(all_untouched);
}

/* Off is the default, and off must be invisible to greedy decoding: sample_ngram_ban writes
 * nothing for a row with ngram_ban_n 0 -- with a whitelist plane present as well, the reference's
 * empty-whitelist default -- so the argmax over the same row is the same token and the logits are
 * bit-identical. With the ban on, the outcome changes exactly when the ban covers the argmax's
 * token, and the whitelist moves it back. */
TEST(op_sample_ngram_ban_off_leaves_greedy_decoding_unchanged) {
    /* Token 5 is the clear maximum. Its id appears 4 times in the history, so both the ban and the
     * penalties have something to do; the ban is off here. */
    T hist(RAD_I32, {1, 8}); hist.n({ 5, 1, 5, 2, 5, 3, 5, 1 });

    auto greedy = [&](int n, int window, std::vector<float>* after, int wl_id = -1) {
        T lg(RAD_F32, {1, 8});
        lg.f({ 0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 4.0f, 0.5f, 0.6f });
        SP sp(1);
        sp[0].hist_off = 0;
        sp[0].hist_len = 8;
        T ng(RAD_I32, {1, 2}); ng.n({ n, window });
        T wl(RAD_I32, {1, 1});
        wl.n({ wl_id >= 0 ? (int64_t)1 << wl_id : 0 });
        A a; a.t(lg).t(sp.operand()).t(hist).t(ng).t(wl).i("M", 1).i("n_vocab", 8);
        CHECK_OK(run("sample_ngram_ban", a));
        T tk(RAD_I32, {1});
        CHECK_OK(run("sample_argmax", A().t(lg).t(sp.operand()).t(tk).i("M", 1).i("n_vocab", 8)));
        if (after)
            for (int64_t i = 0; i < 8; ++i) after->push_back(lg.at(i));
        return tk.iat(0);
    };

    std::vector<float> off_logits;
    CHECK_EQ(greedy(0, 0, &off_logits, 5), 5);
    /* Bit-identical to the input: the stage did not run, whitelist plane present or not. */
    static const float kIn[8] = { 0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 4.0f, 0.5f, 0.6f };
    for (int64_t i = 0; i < 8; ++i) CHECK(std::memcmp(&off_logits[(size_t)i], &kIn[i], 4) == 0);
    std::vector<float> off_plain;
    CHECK_EQ(greedy(0, 0, &off_plain), 5);
    CHECK(off_plain == off_logits);

    /* The history's prefix (5,1) is followed by token 5 at positions 0 and 2 in [5,1,5,2,5,3,5,1]:
     * with n 2 the ban covers 5, so greedy moves to the next best (token 7). */
    CHECK_EQ(greedy(2, 8, nullptr), 7);
    /* The whitelist removes 5 from the banned set (the reference's difference_update), and greedy
     * is back on the maximum. */
    CHECK_EQ(greedy(2, 8, nullptr, 5), 5);
    /* A ban that only names other tokens leaves the argmax alone: with n 2 and a one-token window,
     * search_start == search_end - 1 is impossible (window 1 < n), so nothing is banned. */
    CHECK_EQ(greedy(2, 1, nullptr), 5);
}

/* The host chain (core/sample/host_ref.cpp) reproduces the reference op for op: the banned set,
 * then the whitelist removed from it, then -inf -- and off (ngram_ban_n 0) leaves the logits
 * bit-identical through the greedy chain, whitelist plane present or not. */
TEST(host_ngram_ban_whitelist_matches_the_reference) {
    using namespace rad;
    const std::vector<float> in = { 0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 4.0f, 0.5f, 0.6f };
    const std::vector<int32_t> hist = { 5, 1, 5, 2, 5, 3, 5, 1 };
    auto bit = [](std::vector<uint32_t>& v, int id) { v[(size_t)(id >> 5)] |= 1u << (uint32_t)(id & 31); };

    /* The bare ban: token 5 (the prefix (1) is followed by 5 in the window) gets -infinity, every
     * other candidate keeps its input bits. */
    {
        CandidateSet s;
        s.from_logits(in.data(), 8);
        host_ngram_ban(s, hist.data(), 8, 2, 8);
        int64_t banned = 0;
        for (const Candidate& c : s.c) {
            if (std::isinf(c.logit) && c.logit < 0.0f) { ++banned; CHECK_EQ(c.id, 5); }
            else CHECK(std::memcmp(&c.logit, &in[(size_t)c.id], 4) == 0);
        }
        CHECK_EQ(banned, 1LL);
    }
    /* The whitelist bit for the banned token: banned.difference_update, nothing written. */
    {
        std::vector<uint32_t> wl(1, 0);
        bit(wl, 5);
        CandidateSet s;
        s.from_logits(in.data(), 8);
        host_ngram_ban(s, hist.data(), 8, 2, 8, wl.data(), 1);
        for (const Candidate& c : s.c) CHECK(std::memcmp(&c.logit, &in[(size_t)c.id], 4) == 0);
    }
    /* A bit for a token that is not banned is inert; a bit past the plane marks nothing, so the
     * ban stands. */
    {
        std::vector<uint32_t> wl(1, 0);
        bit(wl, 3);
        CandidateSet s;
        s.from_logits(in.data(), 8);
        host_ngram_ban(s, hist.data(), 8, 2, 8, wl.data(), 1);
        bool five = false;
        for (const Candidate& c : s.c) {
            if (c.id == 5) { five = std::isinf(c.logit) && c.logit < 0.0f; continue; }
            CHECK(std::memcmp(&c.logit, &in[(size_t)c.id], 4) == 0);
        }
        CHECK(five);
    }
    /* Off is invisible to the whole greedy chain: ngram_ban_n 0 with the whitelist input set and
     * with it clear take the same token over bit-identical logits. */
    {
        std::vector<uint32_t> wl(1, 0);
        bit(wl, 5);
        SamplingParams sp;
        sp.temp = 0.0f;                       /* greedy */
        HostRefInput plain;
        plain.history = hist.data();
        plain.n_history = 8;
        HostRefInput with = plain;
        with.ngram_whitelist = wl.data();
        with.ngram_whitelist_words = 1;
        CandidateSet a, b;
        a.from_logits(in.data(), 8);
        b.from_logits(in.data(), 8);
        CHECK_EQ(host_sample_into(a, sp, plain), 5);
        CHECK_EQ(host_sample_into(b, sp, with), 5);
        for (size_t i = 0; i < a.c.size(); ++i) {
            CHECK(std::memcmp(&a.c[i].logit, &in[(size_t)a.c[i].id], 4) == 0);
            CHECK(std::memcmp(&b.c[i].logit, &in[(size_t)b.c[i].id], 4) == 0);
        }
    }
}

/* ================================================================== failure modes */
/* Nothing that did not do the work returns RAD_OK. The engine turns these into a named abort
 * rather than a silent fallback (spec §17). */
TEST(errors_are_values) {
    T x(RAD_F32, {4});
    A a; a.t(x).i("M", 1).i("n", 0).d("eps", 0).s("dtype", "f32");
    CHECK(run("rmsnorm", a) < 0);              /* n = 0 is a shape, not a no-op */

    CHECK_EQ(run("rmsnorm", A().i("M", 1).i("n", 4).d("eps", 0).s("dtype", "f32")), RAD_E_INVAL);  /* no operands at all */

    /* A rotation wider than the reference does in one frame says so by name instead of rotating a
     * narrower block. */
    T big(RAD_F32, {1, 8192});
    T q(RAD_I8, {1, 8192}), s(RAD_F32, {1});
    CHECK_EQ(run("had_quant_act_i8", A().t(big).t(q).t(s).i("M", 1).i("n", 8192).i("group", 8192)), RAD_E_UNSUPPORTED);
}

TEST(op_attn_umt5_preserves_direction_and_packed_sequence_boundaries) {
    constexpr int64_t width = 128, pitch = 131;
    T q(RAD_BF16, {3, pitch}), k(RAD_BF16, {3, pitch}), v(RAD_BF16, {3, pitch});
    T cu(RAD_I32, {3}), bias(RAD_BF16, {32, 2}), out(RAD_BF16, {3, pitch});
    for (T* matrix : { &q, &k, &v, &out }) matrix->t.shape[1] = width;
    auto put = [](T& t, int64_t off, float value) {
        st_dt(t.t.dtype, t.t.data, off, value);
    };
    for (int h = 0; h < 2; ++h) {
        const int64_t col = h * 64;
        put(q, col, 1.0f); put(q, pitch + col, .5f);
        put(k, col, .75f); put(k, pitch + col, .25f);
        put(v, col, h == 0 ? 1.0f : 3.0f);
        put(v, pitch + col, h == 0 ? 3.0f : 1.0f);
        put(v, 2 * pitch + col, 16.0f);
    }
    put(bias, 17 * 2, .75f); put(bias, 1 * 2, -.125f);
    put(bias, 17 * 2 + 1, -.125f); put(bias, 1 * 2 + 1, .75f);
    put(out, pitch - 1, 21.0f);
    cu.n({0, 2, 3});
    A a; a.t(q).t(k).t(v).t(cu).t(bias).t(out).i("M", 3).i("heads", 2).s("dtype", "bf16");
    CHECK_OK(run("attn_umt5", a));
    // The pinned UMT5 attention expression in PyTorch BF16, no qk scaling.
    CHECK_EQ(out.at(0), 2.125f);
    CHECK_EQ(out.at(pitch), 1.9375f);
    CHECK_EQ(out.at(64), 2.3125f);
    CHECK_EQ(out.at(pitch + 64), 2.46875f);
    CHECK_EQ(out.at(2 * pitch), 16.0f);
    CHECK_EQ(out.at(pitch - 1), 21.0f);
    cu.n({0, 0, 3});
    CHECK_EQ(run("attn_umt5", a), RAD_E_SHAPE);
}

TEST(umt5_relative_buckets_match_the_reference_distance_thresholds) {
    const int starts[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 23, 32, 46, 64, 91 };
    for (int i = 1; i < 16; ++i) {
        CHECK_EQ(rad_umt5::bucket(-starts[i]), i);
        CHECK_EQ(rad_umt5::bucket(starts[i]), 16 + i);
        CHECK_EQ(rad_umt5::bucket(1 - starts[i]), i - 1);
    }
    CHECK_EQ(rad_umt5::bucket(-511), 15);
    CHECK_EQ(rad_umt5::bucket(511), 31);
}

TEST(gelu_umt5_preserves_wan_bf16_rounding) {
    const std::vector<float> input = {-4, -3.125f, -2.5f, -1.75f, -1.25f, -.875f, -.375f, 0,
                                      .125f, .625f, 1.25f, 2.5f, 3.125f, 4};
    // Official Wan GELU.forward on PyTorch 2.8.0 with BF16 input.
    const std::vector<float> expected = {-0.0f, -0.0f, -.0146484375f, -.07177734375f, -.134765625f,
                                         -.16796875f, -.1328125f, 0, .06884765625f, .458984375f,
                                         1.109375f, 2.484375f, 3.125f, 4};
    T x(RAD_BF16, {2, 7}); x.f(input);
    T y(RAD_BF16, {2, 7});
    CHECK_OK(run("gelu_umt5", A().t(x).t(y).i("M", 2).i("n", 7).s("dtype", "bf16")));
    for (size_t i = 0; i < expected.size(); ++i) CHECK_EQ(y.at(i), expected[i]);
}

TEST(op_attn_dense_ref_boost_and_neutral_attention) {
    T q(RAD_F32, {3, 1, 1}); q.f({0, 0, 0});
    T k(RAD_F32, {3, 1, 1}); k.f({0, 0, 0});
    T v(RAD_F32, {3, 1, 1}); v.f({0, 6, 0});
    T cu(RAD_I32, {2}); cu.n({0, 3});
    T modes(RAD_I32, {4}); modes.n({0, 1, 2, 3});
    T bias(RAD_F32, {1});
    T out(RAD_F32, {3, 1, 1});
    A a; a.t(q).t(k).t(v).t(cu).t(out).t(modes).t(bias)
          .i("M", 3).i("head_dim", 1).i("gqa", 1).i("causal", 0).s("dtype", "f32");
    bias.f({std::log(4.0f)});
    CHECK_OK(run("attn_dense_ref", a));
    check_near(out, {2.0f, 2.0f, 4.0f}, 1e-6);
    bias.f({0});
    CHECK_OK(run("attn_dense_ref", a));
    check_near(out, {2.0f, 2.0f, 2.0f}, 1e-6);
    bias.f({-INFINITY});
    CHECK_OK(run("attn_dense_ref", a));
    check_near(out, {2.0f, 6.0f, 2.0f}, 1e-6);
}

TEST(reference_attention_refuses_ranges_outside_the_sequence_before_writing) {
    T q(RAD_F32, {3, 1, 1}); q.f({0, 0, 0});
    T k(RAD_F32, {3, 1, 1}); k.f({0, 0, 0});
    T v(RAD_F32, {3, 1, 1}); v.f({0, 6, 0});
    T cu(RAD_I32, {2}); cu.n({0, 3});
    T modes(RAD_I32, {4});
    T bias(RAD_F32, {1}); bias.f({0});
    T out(RAD_F32, {3, 1, 1});
    A a; a.t(q).t(k).t(v).t(cu).t(out).t(modes).t(bias)
          .i("M", 3).i("head_dim", 1).i("gqa", 1).i("causal", 0).s("dtype", "f32");
    for (const auto& range : {std::pair{-1, 2}, std::pair{1, 4}, std::pair{2, 1}}) {
        modes.n({0, range.first, range.second, 3});
        out.f({17, 17, 17});
        CHECK_EQ(run("attn_dense_ref", a), RAD_E_SHAPE);
        for (int row = 0; row < 3; ++row) CHECK_EQ(out.at(row), 17.0f);
    }
}
TEST(reference_attention_validates_all_outer_bounds_and_biases_before_writing) {
    T q(RAD_F32, {6, 1, 1}); q.f({0,0,0,0,0,0});
    T k(RAD_F32, {6, 1, 1}); k.f({0,0,0,0,0,0});
    T v(RAD_F32, {6, 1, 1}); v.f({1,2,3,4,5,6});
    T cu(RAD_I32, {3});
    T modes(RAD_I32, {7}); modes.n({0,1,2,3,4,5,6});
    T bias(RAD_F32, {2}); bias.f({0,0});
    T out(RAD_F32, {6, 1, 1});
    A args; args.t(q).t(k).t(v).t(cu).t(out).t(modes).t(bias)
        .i("M", 6).i("head_dim", 1).i("gqa", 1).i("causal", 0).s("dtype", "f32");
    for (const auto& bounds : {std::vector<int64_t>{0,3,7}, {0,3,2}, {-1,3,6}, {0,3,3}}) {
        cu.n(bounds);
        out.f({17,17,17,17,17,17});
        CHECK_EQ(run("attn_dense_ref", args), RAD_E_SHAPE);
        for (int row=0; row<6; ++row) CHECK_EQ(out.at(row), 17.0f);
    }
    cu.n({0,3,6});
    for (float invalid : {INFINITY, NAN, 17.0f, -17.0f, 3.0e38f}) {
        bias.f({0,invalid});
        out.f({17,17,17,17,17,17});
        CHECK_EQ(run("attn_dense_ref", args), RAD_E_SHAPE);
        for (int row=0; row<6; ++row) CHECK_EQ(out.at(row), 17.0f);
    }
}


/* scatter_rows: the three rules that distinguish it from the gather it mirrors, each because the
 * destination is live memory (a KV pool other sequences use) rather than a fresh buffer. */
TEST(op_scatter_rows_writes_only_the_rows_it_is_given) {
    T v(RAD_F32, {2, 3});   v.f({ 10, 11, 12,  20, 21, 22 });
    T ix(RAD_I32, {2});     ix.n({ 3, 0 });
    T x(RAD_F32, {4, 3});   x.f({ 1, 1, 1,  2, 2, 2,  3, 3, 3,  4, 4, 4 });

    A a; a.t(v).t(ix).t(x).i("M", 2).i("n", 3).s("dtype", "f32");
    CHECK_OK(run("scatter_rows", a));

    CHECK_EQ(x.at(0), 20.0f);  CHECK_EQ(x.at(2), 22.0f);    /* row 0 <- v[1] */
    CHECK_EQ(x.at(9), 10.0f);  CHECK_EQ(x.at(11), 12.0f);   /* row 3 <- v[0] */
    /* The unnamed rows are untouched, the property the op is shaped around: rows 1 and 2 belong
     * to someone else, and a scatter that rewrote or zeroed them would silently destroy another
     * sequence's context. */
    CHECK_EQ(x.at(3), 2.0f);   CHECK_EQ(x.at(5), 2.0f);
    CHECK_EQ(x.at(6), 3.0f);   CHECK_EQ(x.at(8), 3.0f);
}

TEST(op_scatter_rows_skips_a_negative_index_rather_than_zeroing) {
    /* gather_rows reads a zero row for a negative index (the padding a short prefill chunk leaves
     * behind). The mirror here would be a zero fill, which against a live pool is data loss, so
     * the row is left alone. */
    T v(RAD_F32, {2, 2});   v.f({ 7, 7,  8, 8 });
    T ix(RAD_I32, {2});     ix.n({ -1, 1 });
    T x(RAD_F32, {3, 2});   x.f({ 5, 5,  6, 6,  9, 9 });

    CHECK_OK(run("scatter_rows", A().t(v).t(ix).t(x).i("M", 2).i("n", 2).s("dtype", "f32")));
    CHECK_EQ(x.at(0), 5.0f);   CHECK_EQ(x.at(1), 5.0f);   /* nothing written, not zeroed */
    CHECK_EQ(x.at(2), 8.0f);   CHECK_EQ(x.at(3), 8.0f);
    CHECK_EQ(x.at(4), 9.0f);   CHECK_EQ(x.at(5), 9.0f);
}

TEST(op_scatter_rows_refuses_an_index_past_the_destination) {
    /* The same rule as gather_rows, for the mirrored reason: reading past the operand would read
     * another sequence's state, and writing past it would corrupt one. */
    T v(RAD_F32, {1, 2});   v.f({ 1, 2 });
    T ix(RAD_I32, {1});     ix.n({ 3 });
    T x(RAD_F32, {3, 2});   x.f({ 0, 0,  0, 0,  0, 0 });
    CHECK_EQ(run("scatter_rows", A().t(v).t(ix).t(x).i("M", 1).i("n", 2).s("dtype", "f32")), RAD_E_INVAL);
}

TEST(op_scatter_rows_round_trips_opaque_bytes_through_u8) {
    /* The dtype the tier traffic uses. A KV fragment is whatever the attention kernel wrote, so it
     * is described as bytes and never interpreted; gathered out and scattered back, every byte
     * must survive. u8 makes that checkable here: ref's float path carries 0..255 exactly, where a
     * bf16 NaN payload need not survive. */
    const int n = 8, rows = 4;
    T src(RAD_U8, {rows, n});
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < n; ++i)
            st_dt(src.t.dtype, src.t.data, r * n + i, (float)((r * 37 + i * 11) & 0xff));

    T ix(RAD_I32, {2});   ix.n({ 2, 0 });
    T packed(RAD_U8, {2, n});
    A g; g.t(src).t(ix).t(packed).i("M", 2).i("n", n).s("dtype", "u8");
    CHECK_OK(run("gather_rows", g));

    T dst(RAD_U8, {rows, n});
    for (int i = 0; i < rows * n; ++i) st_dt(dst.t.dtype, dst.t.data, i, 0.0f);
    A s; s.t(packed).t(ix).t(dst).i("M", 2).i("n", n).s("dtype", "u8");
    CHECK_OK(run("scatter_rows", s));

    for (int i = 0; i < n; ++i) {
        CHECK_EQ(dst.at(2 * n + i), src.at(2 * n + i));   /* the two gathered rows came back */
        CHECK_EQ(dst.at(0 * n + i), src.at(0 * n + i));
        CHECK_EQ(dst.at(1 * n + i), 0.0f);                /* and the others are still untouched */
        CHECK_EQ(dst.at(3 * n + i), 0.0f);
    }
}

/* ================================================================== hyper-connections
 * docs/OPS.md "Hyper-connections". The expectations are the formulas evaluated in double from the
 * operands, so a mix that sums instead of averaging, a gate argument missing its `/ hc`, or a write
 * into the normed stream fails by far more than the tolerance (each case checks that its
 * alternative would). f32 operands keep libref's own roundings at f32 level. */
namespace {

struct HcCase {
    int64_t hc = 2, n = 4, lr = 2, rows = 2;
    std::vector<float> h, w, down, up, injw;
    float eps = 1e-6f, wadd = 0.25f;
    HcCase() {
        uint32_t s = 5;
        auto u = [&]() { s = s * 1664525u + 1013904223u; return (float)((int)(s >> 20) % 41 - 20) / 16.0f; };
        const int64_t hn = hc * n;
        for (int64_t i = 0; i < rows * hn; ++i) h.push_back(u() * (i % hn < n ? 1.0f : 3.0f));
        for (int64_t i = 0; i < hn; ++i) w.push_back(1.0f + u() / 8.0f);
        for (int64_t i = 0; i < lr * hn; ++i) down.push_back(u());
        for (int64_t i = 0; i < hn * lr; ++i) up.push_back(u());
        for (int64_t i = 0; i < hc * hn; ++i) injw.push_back(u());
    }
    /* N, the grouped norm of row r, in double. */
    std::vector<double> normed(int64_t r) const {
        const int64_t hn = hc * n;
        std::vector<double> N((size_t)hn);
        for (int64_t c = 0; c < hc; ++c) {
            double ss = 0;
            for (int64_t i = 0; i < n; ++i) ss += (double)h[r * hn + c * n + i] * h[r * hn + c * n + i];
            const double rs = 1.0 / std::sqrt(ss / n + eps);
            for (int64_t i = 0; i < n; ++i)
                N[c * n + i] = h[r * hn + c * n + i] * rs * (w[c * n + i] + wadd);
        }
        return N;
    }
    /* x of row r, with the three divisions by hc switchable to show what each one changes. */
    std::vector<double> mix(int64_t r, double down_div, double mean_div) const {
        const int64_t hn = hc * n;
        const std::vector<double> N = normed(r);
        std::vector<double> d((size_t)lr);
        for (int64_t j = 0; j < lr; ++j) {
            double acc = 0;
            for (int64_t i = 0; i < hn; ++i) acc += N[i] * down[j * hn + i];
            const double z = acc / down_div;
            d[j] = z / (1.0 + std::exp(-z));
        }
        std::vector<double> x((size_t)n, 0.0);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t c = 0; c < hc; ++c) {
                double gv = 0;
                for (int64_t j = 0; j < lr; ++j) gv += d[j] * up[(c * n + i) * lr + j];
                x[i] += N[c * n + i] / (1.0 + std::exp(-gv));
            }
            x[i] /= mean_div;
        }
        return x;
    }
    std::vector<double> inject(int64_t r, double div) const {
        const int64_t hn = hc * n;
        const std::vector<double> N = normed(r);
        std::vector<double> g((size_t)hc);
        for (int64_t c = 0; c < hc; ++c) {
            double acc = 0;
            for (int64_t i = 0; i < hn; ++i) acc += N[i] * injw[c * hn + i];
            g[c] = 2.0 / (1.0 + std::exp(-acc / div));
        }
        return g;
    }
};

}  /* namespace */

/* hc_enter: the wide stream starts as hc copies of the embedding row. */
TEST(hc_enter_copies_x_into_every_stream) {
    T x(RAD_F32, {2, 3}); x.f({1, 2, 3, 4, 5, 6});
    T h(RAD_F32, {2, 6});
    A a; a.t(x).t(h).i("M", 2).i("n", 3).i("hc", 2).s("dtype", "f32");
    CHECK_OK(run("hc_enter", a));
    const float want[12] = { 1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6 };
    for (int i = 0; i < 12; ++i) CHECK_EQ(h.at(i), want[i]);
}

/* hc_read's x is the mean over the streams of the gated normed streams, and both gate arguments
 * carry their own / hc. The sum, or a missing division, would change x by tens of percent. */
TEST(hc_read_is_the_mean_of_the_gated_streams_with_each_gate_divided_by_hc) {
    const HcCase c;
    const int64_t hn = c.hc * c.n;
    T h(RAD_F32, {c.rows, hn}); h.f(c.h);
    T w(RAD_F32, {hn}); w.f(c.w);
    T dn(RAD_F32, {c.lr, hn}); dn.f(c.down);
    T up(RAD_F32, {hn, c.lr}); up.f(c.up);
    T iw(RAD_F32, {c.hc, hn}); iw.f(c.injw);
    T x(RAD_F32, {c.rows, c.n}), inj(RAD_F32, {c.rows, c.hc});
    A a; a.t(h).t(w).t(dn).t(up).t(iw).t(x).t(inj).tnull().tnull().tnull().tnull()
          .i("M", c.rows).i("n", c.n).i("hc", c.hc).i("lowrank", c.lr).d("eps", c.eps)
          .s("dtype", "f32").d("wadd", c.wadd);
    CHECK_OK(run("hc_read", a));
    double sum_err = 0, div_err = 0;
    for (int64_t r = 0; r < c.rows; ++r) {
        const std::vector<double> want = c.mix(r, (double)c.hc, (double)c.hc);
        const std::vector<double> as_sum = c.mix(r, (double)c.hc, 1.0);
        const std::vector<double> no_div = c.mix(r, 1.0, (double)c.hc);
        for (int64_t i = 0; i < c.n; ++i) {
            const float got = x.at(r * c.n + i);
            CHECK_NEAR(got, want[i], 1e-5 * (1.0 + std::fabs(want[i])));
            sum_err = std::max(sum_err, std::fabs(got - as_sum[i]));
            div_err = std::max(div_err, std::fabs(got - no_div[i]));
        }
        const std::vector<double> g = c.inject(r, (double)c.hc), g1 = c.inject(r, 1.0);
        for (int64_t s = 0; s < c.hc; ++s) {
            CHECK_NEAR(inj.at(r * c.hc + s), g[s], 1e-5);
            CHECK(std::fabs(inj.at(r * c.hc + s) - g1[s]) > 1e-3);
        }
    }
    CHECK(sum_err > 1e-2);     /* the case tells a mean from a sum */
    CHECK(div_err > 1e-3);     /* and a divided silu argument from an undivided one */
}

/* hc_write adds inj[s] * y into the stream it is given, unnormed and in place. */
TEST(hc_write_adds_into_the_unnormed_stream) {
    T y(RAD_F32, {1, 4}); y.f({1, 1, 1, 1});
    T inj(RAD_F32, {1, 2}); inj.f({0.5f, 2.0f});
    T h(RAD_F32, {1, 8}); h.f({1, 2, 3, 4, 5, 6, 7, 8});
    A a; a.t(y).t(inj).t(h).i("M", 1).i("n", 4).i("hc", 2).s("dtype", "f32");
    CHECK_OK(run("hc_write", a));
    const float want[8] = { 1.5f, 2.5f, 3.5f, 4.5f, 7, 8, 9, 10 };
    for (int i = 0; i < 8; ++i) CHECK_EQ(h.at(i), want[i]);
}

/* hc_write_read is hc_write then hc_read: the same h' (written back) and the same read outputs, and
 * it refuses the previous gains when they are this read's own. */
TEST(hc_write_read_is_the_write_then_the_read) {
    const HcCase c;
    const int64_t hn = c.hc * c.n;
    std::vector<float> y, g;
    for (int64_t i = 0; i < c.rows * c.n; ++i) y.push_back(0.125f * (float)((i * 7) % 11) - 0.5f);
    for (int64_t i = 0; i < c.rows * c.hc; ++i) g.push_back(0.25f + 0.5f * (float)(i % 3));
    T w(RAD_F32, {hn}); w.f(c.w);
    T dn(RAD_F32, {c.lr, hn}); dn.f(c.down);
    T up(RAD_F32, {hn, c.lr}); up.f(c.up);
    T iw(RAD_F32, {c.hc, hn}); iw.f(c.injw);
    /* The pair. */
    T h1(RAD_F32, {c.rows, hn}); h1.f(c.h);
    T y1(RAD_F32, {c.rows, c.n}); y1.f(y);
    T g1(RAD_F32, {c.rows, c.hc}); g1.f(g);
    T inj1(RAD_F32, {c.rows, c.hc});
    A wa; wa.t(y1).t(g1).t(h1).i("M", c.rows).i("n", c.n).i("hc", c.hc).s("dtype", "f32");
    CHECK_OK(run("hc_write", wa));
    A ra; ra.t(h1).t(w).t(dn).t(up).t(iw).t(y1).t(inj1).tnull().tnull().tnull().tnull()
           .i("M", c.rows).i("n", c.n).i("hc", c.hc).i("lowrank", c.lr).d("eps", c.eps)
           .s("dtype", "f32").d("wadd", c.wadd);
    CHECK_OK(run("hc_read", ra));
    /* The fused op over the same inputs. */
    T h2(RAD_F32, {c.rows, hn}); h2.f(c.h);
    T y2(RAD_F32, {c.rows, c.n}); y2.f(y);
    T g2(RAD_F32, {c.rows, c.hc}); g2.f(g);
    T inj2(RAD_F32, {c.rows, c.hc});
    A fa; fa.t(h2).t(w).t(dn).t(up).t(iw).t(y2).t(inj2).tnull().tnull().tnull().tnull().t(g2)
           .i("M", c.rows).i("n", c.n).i("hc", c.hc).i("lowrank", c.lr).d("eps", c.eps)
           .s("dtype", "f32").d("wadd", c.wadd);
    CHECK_OK(run("hc_write_read", fa));
    for (int64_t i = 0; i < c.rows * hn; ++i) CHECK_EQ(h2.at(i), h1.at(i));
    for (int64_t i = 0; i < c.rows * c.n; ++i) CHECK_EQ(y2.at(i), y1.at(i));
    for (int64_t i = 0; i < c.rows * c.hc; ++i) CHECK_EQ(inj2.at(i), inj1.at(i));
    /* inj_prev aliasing this read's own gains is refused. */
    A bad; bad.t(h2).t(w).t(dn).t(up).t(iw).t(y2).t(inj2).tnull().tnull().tnull().tnull().t(inj2)
              .i("M", c.rows).i("n", c.n).i("hc", c.hc).i("lowrank", c.lr).d("eps", c.eps)
              .s("dtype", "f32").d("wadd", c.wadd);
    CHECK(run("hc_write_read", bad) != RAD_OK);
}

/* hc_project removes each stream's component along the layer's unit direction, and leaves a row
 * whose switch is 0 untouched. The second half is the property the feature leans on: a request that
 * did not ask for the vector computes exactly what it computes with no vector loaded. */
TEST(hc_project_removes_the_direction_per_stream_and_skips_off_rows) {
    /* Two rows, hc 2, n 2: v = (3,4)/5 is unit; the first stream of row 0 is entirely along it. */
    T h(RAD_F32, {2, 4}); h.f({ 0.6f, 0.8f, 1.0f, 0.0f, 2.0f, 3.0f, 4.0f, 5.0f });
    T v(RAD_F32, {2});    v.f({ 0.6f, 0.8f });
    T on(RAD_I32, {2});   on.n({ 1, 0 });
    A a; a.t(h).t(v).t(on).i("M", 2).i("n", 2).i("hc", 2).d("scale", 1.0).s("dtype", "f32");
    CHECK_OK(run("hc_project", a));
    /* Row 0, stream 0: (0.6, 0.8) is v itself, dot 1, so it becomes (0, 0). */
    CHECK_NEAR(h.at(0), 0.0f, 1e-6);
    CHECK_NEAR(h.at(1), 0.0f, 1e-6);
    /* Row 0, stream 1: (1, 0) has dot 0.6, leaving (1, 0) - 0.6 * (0.6, 0.8). */
    CHECK_NEAR(h.at(2), 0.64f, 1e-6);
    CHECK_NEAR(h.at(3), -0.48f, 1e-6);
    /* Row 1 asked for the stock model: bit for bit what it was. */
    CHECK_EQ(h.at(4), 2.0f);
    CHECK_EQ(h.at(5), 3.0f);
    CHECK_EQ(h.at(6), 4.0f);
    CHECK_EQ(h.at(7), 5.0f);
}

/* A nonzero switch names the row's direction, `switch - 1` elements past the `v` operand
 * (RAD_KERNEL_CAP_CVEC_ROW_OFFSET): three slots of a one-layer table, then a NaN guard. */
TEST(hc_project_takes_each_rows_direction_from_its_switch) {
    T h(RAD_F32, {4, 4});
    h.f({ 1, 2, 3, 4,  1, 2, 3, 4,  1, 2, 3, 4,  1, 2, 3, 4 });
    const float nan = std::nanf("");
    /* The operand is [n] = [2]; the storage behind it holds the other slots. */
    T table(RAD_F32, {8}); table.f({ 1, 0,  0, 1,  0.6f, 0.8f,  nan, nan });
    table.t.shape[0] = 2;
    T on(RAD_I32, {4}); on.n({ 0, 1, 1 + 2, 1 + 4 });
    CHECK_OK(run("hc_project", A().t(h).t(table).t(on).i("M", 4).i("n", 2).i("hc", 2).d("scale", 1.0).s("dtype", "f32")));
    const float want[16] = { 1, 2, 3, 4,  0, 2, 0, 4,  1, 0, 3, 0,
                             -0.32f, 0.24f, 0, 0 };
    for (int i = 0; i < 16; ++i) CHECK_NEAR(h.at(i), want[i], 1e-5);
}

/* With `group`, hc_read also emits x as block-scaled fp8 taken over the stored (narrowed) x: byte
 * for byte what quant_act_fp8 produces from the stored x. `rotate` adds the Hadamard-rotated twin
 * beside it and leaves the plain pair as it is. */
TEST(hc_read_fp8_forms_are_the_quantisers_of_the_stored_x) {
    const HcCase c;
    const int64_t hn = c.hc * c.n, g = 2;
    T h(RAD_F32, {c.rows, hn}); h.f(c.h);
    T w(RAD_F32, {hn}); w.f(c.w);
    T dn(RAD_F32, {c.lr, hn}); dn.f(c.down);
    T up(RAD_F32, {hn, c.lr}); up.f(c.up);
    T x(RAD_BF16, {c.rows, c.n});
    T q(RAD_F8E4M3, {c.rows, c.n}), s(RAD_F32, {c.rows, c.n / g});
    T rq(RAD_F8E4M3, {c.rows, c.n}), rs(RAD_F32, {c.rows, c.n / g});
    CHECK_OK(run("hc_read", A().t(h).t(w).t(dn).t(up).tnull().t(x).tnull().t(q).t(s).t(rq).t(rs)
          .i("M", c.rows).i("n", c.n).i("hc", c.hc).i("lowrank", c.lr).d("eps", c.eps)
          .s("dtype", "bf16").d("wadd", c.wadd).i("inject", 0).i("group", g).i("rotate", 1)));

    T q2(RAD_F8E4M3, {c.rows, c.n}), s2(RAD_F32, {c.rows, c.n / g});
    CHECK_OK(run("quant_act_fp8", A().t(x).t(q2).t(s2).i("M", c.rows).i("n", c.n).i("group", g).s("dtype", "bf16")));
    CHECK(std::memcmp(q.t.data, q2.t.data, (size_t)(c.rows * c.n)) == 0);
    CHECK(std::memcmp(s.t.data, s2.t.data, (size_t)(c.rows * c.n / g * 4)) == 0);
}

/* mtp_enter with `ngroup` hc (one rsqrt per sub-stream) and 1 (one over the wide row), on streams
 * of different scale: each matches its own formula and the two differ. */
TEST(mtp_enter_grouped_and_flat_norms_follow_their_formulas) {
    const int64_t n = 2, hc = 2, hn = 4;
    const std::vector<float> hv = { 1, 2, 6, -9 }, ev = { 3, -1 };
    const std::vector<float> wh = { 1, 2, 0.5f, 1 }, we = { 1, 0.5f };
    const std::vector<float> fch = { 1, 2, -1, 0.5f }, fce = { 0.25f, 1, 2, -3 };
    const float eps = 1e-6f, wadd = 0.0f;
    auto expect = [&](bool grouped, int64_t k, int64_t i) {
        double se = 0;
        for (float v : ev) se += (double)v * v;
        const double rse = 1.0 / std::sqrt(se / n + eps);
        double fe = 0;
        for (int64_t j = 0; j < n; ++j) fe += fce[i * n + j] * (ev[j] * rse * (we[j] + wadd));
        double ss = 0;
        const int64_t lo = grouped ? k * n : 0, hi = grouped ? k * n + n : hn;
        for (int64_t j = lo; j < hi; ++j) ss += (double)hv[j] * hv[j];
        const double rs = 1.0 / std::sqrt(ss / (double)(hi - lo) + eps);
        double fh = 0;
        for (int64_t j = 0; j < n; ++j) fh += fch[i * n + j] * (hv[k * n + j] * rs * (wh[k * n + j] + wadd));
        return fh + fe;
    };
    float got[2][4];
    for (int grouped = 0; grouped < 2; ++grouped) {
        T h(RAD_F32, {1, hn}); h.f(hv);
        T e(RAD_F32, {1, n}); e.f(ev);
        T w_h(RAD_F32, {hn}); w_h.f(wh);
        T w_e(RAD_F32, {n}); w_e.f(we);
        T f_h(RAD_F32, {n, n}); f_h.f(fch);
        T f_e(RAD_F32, {n, n}); f_e.f(fce);
        T x(RAD_F32, {1, hn});
        A a; a.t(h).t(e).t(w_h).t(w_e).t(f_h).t(f_e).t(x).i("M", 1).i("n", n).i("hc", hc)
              .d("eps", eps).s("dtype", "f32").i("ngroup", grouped ? hc : 1);
        CHECK_OK(run("mtp_enter", a));
        for (int64_t k = 0; k < hc; ++k)
            for (int64_t i = 0; i < n; ++i) {
                got[grouped][k * n + i] = x.at(k * n + i);
                CHECK_NEAR(x.at(k * n + i), expect(grouped != 0, k, i), 1e-5);
            }
    }
    CHECK(std::fabs(got[0][0] - got[1][0]) > 1e-2);
}

/* ================================================================== image generation
 * docs/OPS.md "Image generation", one case per op. Values are chosen so every rounding the
 * statement names is exact or lands on a known bf16 value. */

/* ln_mod: bf16(bf16(LN(x)) * bf16(1 + s[seq])), a gainless layer norm and its sequence's row. */
TEST(ln_mod_scales_each_rows_layer_norm_by_its_sequences_row) {
    T x(RAD_BF16, {2, 2}); x.f({1, 3, 0, 4});           /* both normalise to [-1, 1] */
    T s(RAD_BF16, {2, 2}); s.f({0.5f, -0.5f, 1, 0});
    T cu(RAD_I32, {3}); cu.n({0, 1, 2});
    T y(RAD_BF16, {2, 2});
    A a; a.t(x).t(s).t(cu).t(y).i("M", 2).i("n", 2).d("eps", 0.0).s("dtype", "bf16");
    CHECK_OK(run("ln_mod", a));
    CHECK_EQ(y.at(0), -1.5f); CHECK_EQ(y.at(1), 0.5f);
    CHECK_EQ(y.at(2), -2.0f); CHECK_EQ(y.at(3), 1.0f);
}

/* gate_add: x += bf16(bf16(tanh(g[seq])) * y). tanh(0) gates a row off; tanh(+-20) is +-1 in f32. */
TEST(gate_add_adds_y_through_its_sequences_tanh_gate) {
    T y(RAD_BF16, {2, 2}); y.f({5, 6, 7, 8});
    T g(RAD_BF16, {2, 2}); g.f({0, 0, 20, -20});
    T cu(RAD_I32, {3}); cu.n({0, 1, 2});
    T x(RAD_BF16, {2, 2}); x.f({1, 2, 3, 4});
    A a; a.t(y).t(g).t(cu).t(x).i("M", 2).i("n", 2).s("dtype", "bf16");
    CHECK_OK(run("gate_add", a));
    CHECK_EQ(x.at(0), 1.0f); CHECK_EQ(x.at(1), 2.0f);
    CHECK_EQ(x.at(2), 10.0f); CHECK_EQ(x.at(3), -4.0f);
}

/* gate_add with `act` none: x = bf16(x + bf16(g[seq] * y)), the gate as it is. An f32 gate of
 * 1.00390625 is not rounded first: 3 g = 3.01171875 rounds to 3.015625, where bf16(g) = 1 (a tie,
 * to even) would give 3. */
TEST(gate_add_act_none_adds_through_the_gate_itself) {
    T y(RAD_BF16, {2, 2}); y.f({5, 6, 7, 8});
    T g(RAD_BF16, {2, 2}); g.f({0.5f, -2, 0.25f, 3});
    T cu(RAD_I32, {3}); cu.n({0, 1, 2});
    T x(RAD_BF16, {2, 2}); x.f({1, 2, 3, 4});
    CHECK_OK(run("gate_add", A().t(y).t(g).t(cu).t(x).i("M", 2).i("n", 2).s("dtype", "bf16").s("act", "none")));
    CHECK_EQ(x.at(0), 3.5f); CHECK_EQ(x.at(1), -10.0f);
    CHECK_EQ(x.at(2), 4.75f); CHECK_EQ(x.at(3), 28.0f);

    T y1(RAD_BF16, {1, 1}); y1.f({3});
    T g1(RAD_F32, {1, 1}); g1.f({1.00390625f});
    T cu1(RAD_I32, {2}); cu1.n({0, 1});
    T x1(RAD_BF16, {1, 1}); x1.f({0});
    CHECK_OK(run("gate_add", A().t(y1).t(g1).t(cu1).t(x1).i("M", 1).i("n", 1).s("dtype", "bf16").s("act", "none")));
    CHECK_EQ(x1.at(0), 3.015625f);

    CHECK_EQ(run("gate_add", A().t(y1).t(g1).t(cu1).t(x1).i("M", 1).i("n", 1).s("dtype", "bf16").s("act", "silu")), RAD_E_INVAL);
}

/* timestep_embed: [cos | sin] of t' f_i, f_i = exp(-ln(max_period) i / (n/2)); with `round`, t' is
 * scale * bf16(bf16(t * scale) / scale), the value diffusers hands its transformer. */
TEST(timestep_embed_is_cos_then_sin_of_the_scaled_time) {
    T t(RAD_F32, {2}); t.f({0, 1});
    T y(RAD_F32, {2, 4});
    A a; a.t(t).t(y).i("M", 2).i("n", 4).d("scale", 1.0).d("max_period", 100.0).s("dtype", "f32");
    CHECK_OK(run("timestep_embed", a));
    CHECK_EQ(y.at(0), 1.0f); CHECK_EQ(y.at(1), 1.0f);
    CHECK_EQ(y.at(2), 0.0f); CHECK_EQ(y.at(3), 0.0f);
    CHECK_NEAR(y.at(4), std::cos(1.0), 1e-6); CHECK_NEAR(y.at(5), std::cos(0.1), 1e-6);
    CHECK_NEAR(y.at(6), std::sin(1.0), 1e-6); CHECK_NEAR(y.at(7), std::sin(0.1), 1e-6);

    /* 0.3 * 1000 = 300 is exact in bf16; 300 / 1000 rounds to bf16 0.30078125. */
    T t2(RAD_F32, {1}); t2.f({0.3f});
    T y2(RAD_F32, {1, 2});
    A b; b.t(t2).t(y2).i("M", 1).i("n", 2).d("scale", 1000.0).d("max_period", 100.0)
          .i("round", 1).s("dtype", "f32");
    CHECK_OK(run("timestep_embed", b));
    CHECK_NEAR(y2.at(0), std::cos(300.78125), 1e-5);
    CHECK_NEAR(y2.at(1), std::sin(300.78125), 1e-5);

    /* clamp_min raises a timestep below it to it before the embedding (the pinned references'
     * near-clean timestep). h = n/2 = 1, so f_0 = 1 and the row is [cos | sin](t'). Row 0's t is
     * below the floor and is embedded at it; row 1's is above and is embedded as it is. */
    T t3(RAD_F32, {2}); t3.f({0.05f, 1.0f});
    T y3(RAD_F32, {2, 2});
    CHECK_OK(run("timestep_embed", A().t(t3).t(y3).i("M", 2).i("n", 2).d("scale", 1.0).d("max_period", 100.0)
           .d("clamp_min", 0.999).s("dtype", "f32")));
    CHECK_NEAR(y3.at(0), std::cos(0.999), 1e-6); CHECK_NEAR(y3.at(1), std::sin(0.999), 1e-6);
    CHECK_NEAR(y3.at(2), std::cos(1.0), 1e-6);   CHECK_NEAR(y3.at(3), std::sin(1.0), 1e-6);
}

/* gather_rows2: idx >= 0 reads a, idx < 0 reads b[-1 - idx], and a row past either source is
 * zeros. */
TEST(gather_rows2_reads_two_sources_by_the_index_sign) {
    T a_(RAD_F32, {2, 2}); a_.f({1, 2, 3, 4});
    T b_(RAD_F32, {1, 2}); b_.f({5, 6});
    T idx(RAD_I32, {5}); idx.n({1, -1, 0, -2, 5});
    T y(RAD_F32, {5, 2}); y.f({9, 9, 9, 9, 9, 9, 9, 9, 9, 9});
    CHECK_OK(run("gather_rows2", A().t(a_).t(b_).t(idx).t(y).i("M", 5).i("n", 2).s("dtype", "f32")));
    const float want[10] = { 3, 4, 5, 6, 1, 2, 0, 0, 0, 0 };
    for (int i = 0; i < 10; ++i) CHECK_EQ(y.at(i), want[i]);
}

/* lane_gather copies entry e's rows out of lane lane[e] (`stride` rows apart); lane_store copies
 * one source into every listed lane and leaves the rest. */
TEST(lane_gather_and_lane_store_address_lanes_by_stride) {
    T src(RAD_F32, {8, 1}); src.f({0, 1, 2, 3, 4, 5, 6, 7});
    T lane(RAD_I32, {2}); lane.n({3, 1});
    T cu(RAD_I32, {3}); cu.n({0, 2, 3});
    T y(RAD_F32, {3, 1});
    A a; a.t(src).t(lane).t(cu).t(y).i("M", 3).i("n", 1).i("stride", 2).s("dtype", "f32");
    CHECK_OK(run("lane_gather", a));
    CHECK_EQ(y.at(0), 6.0f); CHECK_EQ(y.at(1), 7.0f); CHECK_EQ(y.at(2), 2.0f);

    /* An entry longer than its lane is refused. */
    T cu2(RAD_I32, {2}); cu2.n({0, 3});
    T y2(RAD_F32, {3, 1});
    CHECK_EQ(run("lane_gather", A().t(src).t(lane).t(cu2).t(y2).i("M", 3).i("n", 1).i("stride", 2).s("dtype", "f32")), RAD_E_SHAPE);

    T s2(RAD_F32, {2, 1}); s2.f({10, 20});
    T l2(RAD_I32, {2}); l2.n({0, 2});
    T dst(RAD_F32, {8, 1});
    CHECK_OK(run("lane_store", A().t(s2).t(l2).t(dst).i("M", 2).i("n", 1).i("stride", 2).s("dtype", "f32")));
    const float want[8] = { 10, 20, 0, 0, 10, 20, 0, 0 };
    for (int i = 0; i < 8; ++i) CHECK_EQ(dst.at(i), want[i]);
}

/* randn_lanes: a first-step entry's lane rows become its seed's normal stream, element (k, c) the
 * stream's k * n + c, whatever lane or batch it is in; other entries' lanes are untouched. */
TEST(randn_lanes_is_the_seed_stream_independent_of_lane_and_batch) {
    const int64_t n = 2, st = 2;
    const uint64_t seed = 0x123456789abcull;
    T fl(RAD_I32, {2}); fl.n({1, 0});
    T sd(RAD_U32, {2, 2}); sd.n({(int64_t)(seed & 0xffffffffu), (int64_t)(seed >> 32), 7, 9});
    T lane(RAD_I32, {2}); lane.n({1, 0});
    T cu(RAD_I32, {3}); cu.n({0, 2, 3});
    T dst(RAD_BF16, {2 * st, n});
    A a; a.t(fl).t(sd).t(lane).t(cu).t(dst).i("M", 3).i("n", n).i("stride", st).s("dtype", "bf16");
    CHECK_OK(run("randn_lanes", a));
    for (int64_t k = 0; k < 2; ++k)
        for (int64_t c = 0; c < n; ++c) {
            CHECK_EQ(dst.at((st + k) * n + c),
                     round_dt(RAD_BF16, rad_philox_normal(seed, (uint64_t)(k * n + c))));
            CHECK_EQ(dst.at(k * n + c), 0.0f);           /* entry 1 is not a first step */
        }
    /* The same entry alone, in lane 0: the same values. */
    T fl1(RAD_I32, {1}); fl1.n({1});
    T sd1(RAD_U32, {1, 2}); sd1.n({(int64_t)(seed & 0xffffffffu), (int64_t)(seed >> 32)});
    T ln1(RAD_I32, {1}); ln1.n({0});
    T cu1(RAD_I32, {2}); cu1.n({0, 2});
    T d1(RAD_BF16, {st, n});
    CHECK_OK(run("randn_lanes", A().t(fl1).t(sd1).t(ln1).t(cu1).t(d1).i("M", 2).i("n", n).i("stride", st).s("dtype", "bf16")));
    for (int64_t i = 0; i < st * n; ++i) CHECK_EQ(d1.at(i), dst.at(st * n + i));
}

/* randn_lanes with flag 32 and the lanes' picture latents: a first step from a picture is that
 * picture noised to the entry's sigma with the seed's stream; a plain first step is the stream. */
TEST(randn_lanes_starts_a_lane_from_its_picture_noised_to_sigma) {
    const int64_t n = 2, st = 1;
    const uint64_t seed = 0x2468ace0ull;
    T fl(RAD_I32, {2}); fl.n({1 | 32, 1});
    T sd(RAD_U32, {2, 2}); sd.n({(int64_t)seed, 0, (int64_t)seed, 0});
    T lane(RAD_I32, {2}); lane.n({0, 1});
    T cu(RAD_I32, {3}); cu.n({0, 1, 2});
    T dst(RAD_BF16, {2 * st, n});
    T sg(RAD_F32, {2}); sg.f({0.25f, 0.75f});
    T inp(RAD_BF16, {2 * st, n}); inp.f({2, -1, 5, 5});
    CHECK_OK(run("randn_lanes", A().t(fl).t(sd).t(lane).t(cu).t(dst).t(sg).t(inp).i("M", 2)
                 .i("n", n).i("stride", st).s("dtype", "bf16")));
    const float src[2] = { 2, -1 };
    for (int64_t c = 0; c < n; ++c) {
        const float z = rad_philox_normal(seed, (uint64_t)c);
        CHECK_EQ(dst.at(c), round_dt(RAD_BF16, 0.75f * src[c] + 0.25f * z));
        CHECK_EQ(dst.at(n + c), round_dt(RAD_BF16, z));
    }
}

/* flow_euler: entry 0 is guided by entry 1 (pair 1) and previews, entry 1 is a negative
 * conditioning (pair -2) that moves no lane, entry 2 is unguided and repaints its kept region
 * (mask 0) at the last step (sigma_next 0), which is its source latent exactly. */
TEST(flow_euler_guides_previews_and_repaints_as_stated) {
    const int64_t n = 2, st = 2;
    T v(RAD_BF16, {3, n}); v.f({1, 2, 0.5f, 0.5f, 4, -4});
    T sg(RAD_F32, {3}); sg.f({1, 1, 1});
    T sgn(RAD_F32, {3}); sgn.f({0.5f, 0.5f, 0});
    T cfg(RAD_F32, {3}); cfg.f({3, 1, 1});
    T pair(RAD_I32, {3}); pair.n({1, -2, -1});
    T lane(RAD_I32, {3}); lane.n({0, 1, 2});
    T fl(RAD_I32, {3}); fl.n({4, 0, 2});
    T sd(RAD_U32, {3, 2}); sd.n({1, 2, 3, 4, 5, 6});
    T cu(RAD_I32, {4}); cu.n({0, 1, 2, 3});
    T inp(RAD_BF16, {3 * st, n}); inp.f({0, 0, 0, 0, 0, 0, 0, 0, 7, 8, 0, 0});
    T mask(RAD_F32, {3 * st}); mask.f({1, 1, 1, 1, 0, 1});
    T state(RAD_BF16, {3 * st, n}); state.f({2, 2, 0, 0, 3, 3, 0, 0, 1, 1, 0, 0});
    T prev(RAD_BF16, {3 * st, n});
    CHECK_OK(run("flow_euler", A().t(v).t(sg).t(sgn).t(cfg).t(pair).t(lane).t(fl).t(sd).t(cu).t(inp).t(mask).t(state)
          .t(prev).i("M", 3).i("n", n).i("stride", st).s("dtype", "bf16")));
    /* Entry 0: v' = 0.5 + 3 * (v - 0.5) = [2, 5]; preview x - v' = [0, -3]; x' = x - 0.5 v'. */
    CHECK_EQ(prev.at(0), 0.0f); CHECK_EQ(prev.at(1), -3.0f);
    CHECK_EQ(state.at(0), 1.0f); CHECK_EQ(state.at(1), -0.5f);
    /* Entry 1's lane is unchanged; entry 2's kept row is its source. */
    CHECK_EQ(state.at(4), 3.0f); CHECK_EQ(state.at(5), 3.0f);
    CHECK_EQ(state.at(8), 7.0f); CHECK_EQ(state.at(9), 8.0f);
}

/* flow_euler with renorm=1 rescales guided comb velocity to ||v_cond||_2 per token row, leaves
 * unguided rows unchanged, and refuses invalid renorm values with RAD_E_INVAL. */
TEST(flow_euler_renorm_rescales_guided_velocity_to_cond_norm) {
    const int64_t n = 2, st = 2;
    T v(RAD_BF16, {3, n}); v.f({1, 2, 0.5f, 0.5f, 4, -4});
    T sg(RAD_F32, {3}); sg.f({1, 1, 1});
    T sgn(RAD_F32, {3}); sgn.f({0.5f, 0.5f, 0});
    T cfg(RAD_F32, {3}); cfg.f({3, 1, 1});
    T pair(RAD_I32, {3}); pair.n({1, -2, -1});
    T lane(RAD_I32, {3}); lane.n({0, 1, 2});
    T fl(RAD_I32, {3}); fl.n({4, 0, 2});
    T sd(RAD_U32, {3, 2}); sd.n({1, 2, 3, 4, 5, 6});
    T cu(RAD_I32, {4}); cu.n({0, 1, 2, 3});
    T inp(RAD_BF16, {3 * st, n}); inp.f({0, 0, 0, 0, 0, 0, 0, 0, 7, 8, 0, 0});
    T mask(RAD_F32, {3 * st}); mask.f({1, 1, 1, 1, 0, 1});
    T state(RAD_BF16, {3 * st, n}); state.f({2, 2, 0, 0, 3, 3, 0, 0, 1, 1, 0, 0});
    T prev(RAD_BF16, {3 * st, n});
    A a; a.t(v).t(sg).t(sgn).t(cfg).t(pair).t(lane).t(fl).t(sd).t(cu).t(inp).t(mask).t(state)
          .t(prev).i("M", 3).i("n", n).i("stride", st).s("dtype", "bf16").i("renorm", 1);
    CHECK_OK(run("flow_euler", a));
    /* Entry 0: v_cond = [1, 2], ||v_cond||_2 = sqrt(5); comb = [2, 5], ||comb||_2 = sqrt(29).
     * Scaled v' = [2, 5] * sqrt(5 / 29), preview = 2 - v', x' = 2 - 0.5 * v'. */
    const float sc = std::sqrt(5.0f) / std::sqrt(29.0f);
    const float v0 = rad_bf16_to_f32(rad_f32_to_bf16(2.0f * sc));
    const float v1 = rad_bf16_to_f32(rad_f32_to_bf16(5.0f * sc));
    CHECK_EQ(prev.at(0), rad_bf16_to_f32(rad_f32_to_bf16(2.0f - v0)));
    CHECK_EQ(prev.at(1), rad_bf16_to_f32(rad_f32_to_bf16(2.0f - v1)));
    CHECK_EQ(state.at(0), rad_bf16_to_f32(rad_f32_to_bf16(2.0f - 0.5f * v0)));
    CHECK_EQ(state.at(1), rad_bf16_to_f32(rad_f32_to_bf16(2.0f - 0.5f * v1)));
    /* Entry 1's lane is unchanged; entry 2's kept row is its source. */
    CHECK_EQ(state.at(4), 3.0f); CHECK_EQ(state.at(5), 3.0f);
    CHECK_EQ(state.at(8), 7.0f); CHECK_EQ(state.at(9), 8.0f);

    A bad; bad.t(v).t(sg).t(sgn).t(cfg).t(pair).t(lane).t(fl).t(sd).t(cu).t(inp).t(mask).t(state)
              .t(prev).i("M", 3).i("n", n).i("stride", st).s("dtype", "bf16").i("renorm", 2);
    CHECK_EQ(run("flow_euler", bad), (int)RAD_E_INVAL);
}

/* kd_input: entry 0's first step fills its lane with the seed's stream times sqrt(1 + sigma^2)
 * and writes x / sqrt(sigma^2 + 1) to its rows and its pair's (entry 1, pair -2, writes nothing of
 * its own); entry 2 reads its lane as it is. */
TEST(kd_input_starts_the_lane_and_scales_by_c_in) {
    const int64_t n = 2, st = 2;
    const uint64_t seed = 0xabcdef12345ull;
    T sg(RAD_F32, {3}); sg.f({3, 3, 1});
    T pair(RAD_I32, {3}); pair.n({1, -2, -1});
    T lane(RAD_I32, {3}); lane.n({0, 1, 2});
    T fl(RAD_I32, {3}); fl.n({1, 0, 0});
    T sd(RAD_U32, {3, 2}); sd.n({(int64_t)(seed & 0xffffffffu), (int64_t)(seed >> 32), 0, 0, 5, 0});
    T cu(RAD_I32, {4}); cu.n({0, 2, 4, 5});
    T state(RAD_F32, {3 * st, n}); state.f({0, 0, 0, 0, 7, 7, 7, 7, 4, -2, 9, 9});
    T y(RAD_F32, {5, n});
    A a; a.t(sg).t(pair).t(lane).t(fl).t(sd).t(cu).t(state).t(y).i("M", 5).i("n", n)
          .i("stride", st).s("dtype", "f32");
    CHECK_OK(run("kd_input", a));
    const float init = std::sqrt(1.0f + 9.0f), cin = 1.0f / std::sqrt(9.0f + 1.0f);
    for (int64_t k = 0; k < 2; ++k)
        for (int64_t c = 0; c < n; ++c) {
            const float x0 = rad_philox_normal(seed, (uint64_t)(k * n + c)) * init;
            CHECK_EQ(state.at(k * n + c), x0);
            CHECK_EQ(y.at(k * n + c), x0 * cin);
            CHECK_EQ(y.at((2 + k) * n + c), x0 * cin);
            CHECK_EQ(state.at((st + k) * n + c), 7.0f);   /* the parked entry's lane */
        }
    CHECK_NEAR(y.at(8), 4.0f / std::sqrt(2.0f), 1e-6); CHECK_NEAR(y.at(9), -2.0f / std::sqrt(2.0f), 1e-6);
    /* A repaint is refused. */
    T fl2(RAD_I32, {3}); fl2.n({2, 0, 0});
    CHECK_EQ(run("kd_input", A().t(sg).t(pair).t(lane).t(fl2).t(sd).t(cu).t(state).t(y).i("M", 5).i("n", n)
          .i("stride", st).s("dtype", "f32")), RAD_E_UNSUPPORTED);
}

/* kd_step, one element an entry: Euler guided against a parked entry with a preview; Euler
 * ancestral at sigma_next 0 and above it; DPM++ 2M's first step, its second-order step and its
 * last step; and a v-prediction model. */
TEST(kd_step_denoises_guides_and_steps_each_sampler) {
    const int64_t n = 1, st = 1;
    /* entry: 0 euler guided, 1 parked, 2 ancestral to 0, 3 ancestral, 4 dpm first, 5 dpm second,
     * 6 dpm last */
    T o(RAD_F32, {7, n}); o.f({0.5f, 0.25f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f});
    T sg(RAD_F32, {7}); sg.f({2, 2, 2, 2, 2, 2, 2});
    T sgn(RAD_F32, {7}); sgn.f({1, 1, 0, 1, 1, 1, 0});
    T sgp(RAD_F32, {7}); sgp.f({0, 0, 0, 0, 0, 4, 4});
    T cfg(RAD_F32, {7}); cfg.f({3, 1, 1, 1, 1, 1, 1});
    T pair(RAD_I32, {7}); pair.n({1, -2, -1, -1, -1, -1, -1});
    T lane(RAD_I32, {7}); lane.n({0, 1, 2, 3, 4, 5, 6});
    T fl(RAD_I32, {7}); fl.n({4, 0, 0, 0, 1, 0, 0});
    T sd(RAD_U32, {7, 2}); sd.n({0, 0, 0, 0, 0, 0, 77, 0, 0, 0, 0, 0, 0, 0});
    T smp(RAD_I32, {7}); smp.n({0, 0, 1, 1, 2, 2, 2});
    T stp(RAD_I32, {7}); stp.n({0, 0, 0, 5, 0, 1, 2});
    T cu(RAD_I32, {8}); cu.n({0, 1, 2, 3, 4, 5, 6, 7});
    T state(RAD_F32, {7, n}); state.f({2, 9, 2, 2, 2, 2, 2});
    T hist(RAD_F32, {7, n}); hist.f({0, 0, 0, 0, 0, 0.5f, 0});
    T prev(RAD_F32, {7, n});
    A a; a.t(o).t(sg).t(sgn).t(sgp).t(cfg).t(pair).t(lane).t(fl).t(sd).t(smp).t(stp).t(cu)
          .t(state).t(hist).t(prev).i("M", 7).i("n", n).i("stride", st).s("pred", "eps")
          .s("dtype", "f32");
    CHECK_OK(run("kd_step", a));
    /* D = x - sigma o: 1 for the positive entry, 1.5 for its negative, guided 1.5 + 3 (1 - 1.5) =
     * 0; Euler: x + (1 - 2)(2 - 0) / 2 = 1. */
    CHECK_EQ(prev.at(0), 0.0f);
    CHECK_EQ(state.at(0), 1.0f);
    CHECK_EQ(hist.at(0), 0.0f);
    CHECK_EQ(state.at(1), 9.0f);                     /* parked */
    CHECK_EQ(state.at(2), 1.0f);                     /* ancestral to 0: D */
    {
        /* sigma_up = min(1, sqrt(1 (4 - 1) / 4)) = sqrt(0.75), sigma_down = sqrt(1 - 0.75). */
        const float sup = std::sqrt(0.75f), sdown = std::sqrt(1.0f - sup * sup);
        const float d = (2.0f - 1.0f) / 2.0f;
        const float want = 2.0f + d * (sdown - 2.0f) + rad_philox_normal_s(77, 6, 0) * sup;
        CHECK_NEAR(state.at(3), want, 1e-6);
    }
    /* DPM++ 2M: h = ln 2, so x' = x / 2 - expm1(-ln 2) D = 1 + 0.5 D' with D = 1. */
    CHECK_NEAR(state.at(4), 1.5f, 1e-6);
    /* r = (ln 4 - ln 2) / ln 2 = 1: D' = 1.5 D - 0.5 hist = 1.25. */
    CHECK_NEAR(state.at(5), 1.625f, 1e-6);
    CHECK_EQ(state.at(6), 1.0f);                     /* to sigma 0: D */
    CHECK_EQ(hist.at(5), 1.0f);

    /* v-prediction at sigma 1: D = x / 2 - o / sqrt(2), so o = sqrt(2) at x = 2 gives D = 0, and
     * Euler to 0 lands on it. */
    T ov(RAD_F32, {1, 1}); ov.f({std::sqrt(2.0f)});
    T s1(RAD_F32, {1}); s1.f({1});
    T z1(RAD_F32, {1}); z1.f({0});
    T c1(RAD_F32, {1}); c1.f({1});
    T p1(RAD_I32, {1}); p1.n({-1});
    T l1(RAD_I32, {1}); l1.n({0});
    T f1(RAD_I32, {1}); f1.n({0});
    T d1(RAD_U32, {1, 2}); d1.n({0, 0});
    T m1(RAD_I32, {1}); m1.n({0});
    T cu1(RAD_I32, {2}); cu1.n({0, 1});
    T x1(RAD_F32, {1, 1}); x1.f({2});
    T h1(RAD_F32, {1, 1});
    CHECK_OK(run("kd_step", A().t(ov).t(s1).t(z1).t(z1).t(c1).t(p1).t(l1).t(f1).t(d1).t(m1).t(m1).t(cu1).t(x1).t(h1)
          .i("M", 1).i("n", 1).i("stride", 1).s("pred", "v").s("dtype", "f32")));
    CHECK_NEAR(x1.at(0), 0.0f, 1e-6);

    /* An unknown sampler is refused, and so is a preview without its operand. */
    T bad(RAD_I32, {1}); bad.n({3});
    CHECK_EQ(run("kd_step", A().t(ov).t(s1).t(z1).t(z1).t(c1).t(p1).t(l1).t(f1).t(d1).t(bad).t(m1).t(cu1).t(x1).t(h1)
          .i("M", 1).i("n", 1).i("stride", 1).s("pred", "v").s("dtype", "f32")), RAD_E_UNSUPPORTED);
    T f4(RAD_I32, {1}); f4.n({4});
    CHECK_EQ(run("kd_step", A().t(ov).t(s1).t(z1).t(z1).t(c1).t(p1).t(l1).t(f4).t(d1).t(m1).t(m1).t(cu1).t(x1).t(h1)
          .i("M", 1).i("n", 1).i("stride", 1).s("pred", "v").s("dtype", "f32")), RAD_E_INVAL);
}

/* gelu_quick rounds the scaled input and the sigmoid to y's dtype before the product. */
TEST(gelu_quick_rounds_like_torch_in_bf16) {
    T x(RAD_BF16, {1, 3}); x.f({1.0f, -2.0f, 0.375f});
    T y(RAD_BF16, {1, 3});
    CHECK_OK(run("gelu_quick", A().t(x).t(y).i("M", 1).i("n", 3).s("dtype", "bf16")));
    for (int i = 0; i < 3; ++i) {
        const float v = x.at(i);
        const float t = round_dt(RAD_BF16, 1.702f * v);
        const float s = round_dt(RAD_BF16, 1.0f / (1.0f + std::exp(-t)));
        CHECK_EQ(y.at(i), round_dt(RAD_BF16, v * s));
    }
    T xf(RAD_F32, {1, 1}); xf.f({0.5f});
    T yf(RAD_F32, {1, 1});
    CHECK_OK(run("gelu_quick", A().t(xf).t(yf).i("M", 1).i("n", 1).s("dtype", "f32")));
    CHECK_EQ(yf.at(0), 0.5f * (1.0f / (1.0f + std::exp(-0.851f))));
}

/* chan_affine: lists are bf16 values; fma is bf16(bf16(x * mul) + add) and inv its inverse. */
TEST(chan_affine_reads_bf16_lists_and_inverts) {
    T x(RAD_BF16, {1, 3}); x.f({1, 1, 1});
    T y(RAD_BF16, {1, 3});
    A a; a.t(x).t(y).i("M", 1).i("n", 3).s("mul", "2 4 0.5").s("add", "1 -1 0.25")
          .s("mode", "fma").s("dtype", "bf16");
    CHECK_OK(run("chan_affine", a));
    CHECK_EQ(y.at(0), 3.0f); CHECK_EQ(y.at(1), 3.0f); CHECK_EQ(y.at(2), 0.75f);
    T z(RAD_BF16, {1, 3});
    CHECK_OK(run("chan_affine", A().t(y).t(z).i("M", 1).i("n", 3).s("mul", "2 4 0.5").s("add", "1 -1 0.25")
          .s("mode", "inv").s("dtype", "bf16")));
    CHECK_EQ(z.at(0), 1.0f); CHECK_EQ(z.at(1), 1.0f); CHECK_EQ(z.at(2), 1.0f);
    /* 0.1 is read as bf16(0.1), not 0.1. */
    T w(RAD_F32, {1, 1});
    T x1(RAD_F32, {1, 1}); x1.f({1});
    CHECK_OK(run("chan_affine", A().t(x1).t(w).i("M", 1).i("n", 1).s("mul", "0.1").s("add", "0").s("mode", "fma")
          .s("dtype", "f32")));
    CHECK_EQ(w.at(0), round_dt(RAD_BF16, 0.1f));
}

/* chan_affine with `round` 0: f32 lists and f32 arithmetic, rounded once into y. fma of 10 with
 * mul 0.3 and add 0.1 is f32(f32(10 * 0.3f) + 0.1f) = 3.1f (the bf16 lists would give
 * 3.10009765625); inv is f32(f32(10 - 0.1f) / 0.3f) = 32.999996f (bf16: 32.75); a bf16 y rounds
 * only the result, 3.09375 and 33. */
TEST(chan_affine_round_0_keeps_f32_lists_and_rounds_once) {
    T x(RAD_F32, {1, 2}); x.f({10, 10});
    T y(RAD_F32, {1, 2});
    A a; a.t(x).t(y).i("M", 1).i("n", 2).s("mul", "0.3 2").s("add", "0.1 -1").s("mode", "fma")
          .s("dtype", "f32").i("round", 0);
    CHECK_OK(run("chan_affine", a));
    CHECK_EQ(y.at(0), 3.1f); CHECK_EQ(y.at(1), 19.0f);
    CHECK_OK(run("chan_affine", A().t(x).t(y).i("M", 1).i("n", 2).s("mul", "0.3 2").s("add", "0.1 -1").s("mode", "inv")
          .s("dtype", "f32").i("round", 0)));
    CHECK_EQ(y.at(0), 32.999996f); CHECK_EQ(y.at(1), 5.5f);

    T yb(RAD_BF16, {1, 2});
    CHECK_OK(run("chan_affine", A().t(x).t(yb).i("M", 1).i("n", 2).s("mul", "0.3 2").s("add", "0.1 -1").s("mode", "fma")
          .s("dtype", "bf16").i("round", 0)));
    CHECK_EQ(yb.at(0), 3.09375f);
    CHECK_OK(run("chan_affine", A().t(x).t(yb).i("M", 1).i("n", 2).s("mul", "0.3 2").s("add", "0.1 -1").s("mode", "inv")
          .s("dtype", "bf16").i("round", 0)));
    CHECK_EQ(yb.at(0), 33.0f);
}

/* conv2d_nhwc: `same` padding sums a zero-padded window; `up` 2 reads the input upsampled
 * nearest-neighbour. */
TEST(conv2d_nhwc_pads_and_upsamples) {
    T x(RAD_F32, {3, 3}); x.f({1, 2, 3, 4, 5, 6, 7, 8, 9});
    T w(RAD_F32, {1, 1, 3, 3}); w.f({1, 1, 1, 1, 1, 1, 1, 1, 1});
    T b(RAD_F32, {1}); b.f({0.5f});
    T y(RAD_F32, {3, 3});
    A a; a.t(x).t(w).t(b).t(y).i("M", 9).i("cin", 1).i("cout", 1).i("k", 3).i("stride", 1)
          .s("pad", "same").i("up", 1).s("dtype", "f32");
    CHECK_OK(run("conv2d_nhwc", a));
    CHECK_EQ(y.at(0), 12.5f);    /* 1 + 2 + 4 + 5 */
    CHECK_EQ(y.at(4), 45.5f);    /* all nine */
    CHECK_EQ(y.at(8), 28.5f);    /* 5 + 6 + 8 + 9 */

    T x2(RAD_F32, {2, 2}); x2.f({1, 2, 3, 4});
    T w1(RAD_F32, {1, 1, 1, 1}); w1.f({1});
    T b0(RAD_F32, {1}); b0.f({0});
    T y2(RAD_F32, {4, 4});
    CHECK_OK(run("conv2d_nhwc", A().t(x2).t(w1).t(b0).t(y2).i("M", 16).i("cin", 1).i("cout", 1).i("k", 1).i("stride", 1)
          .s("pad", "same").i("up", 2).s("dtype", "f32")));
    const float want[16] = { 1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4 };
    for (int i = 0; i < 16; ++i) CHECK_EQ(y2.at(i), want[i]);
}

/* im2col_nhwc: its rows times the weight read as [cout, cin k k] are conv2d_nhwc, at both paddings
 * of a stride-2 conv, the upsample and a 1x1, with x at a row pitch. Small integers keep every sum
 * exact, so the two orders of accumulation agree to the bit. */
TEST(im2col_nhwc_times_the_weight_is_the_convolution) {
    struct Case { const char* pad; int64_t cin, cout, k, stride, up, H, W; };
    for (const Case& c : { Case{ "same", 3, 4, 3, 1, 1, 5, 6 }, Case{ "same", 2, 3, 3, 2, 1, 7, 5 },
                           Case{ "down", 3, 2, 3, 2, 1, 6, 8 }, Case{ "same", 2, 3, 3, 1, 2, 3, 4 },
                           Case{ "same", 5, 2, 1, 1, 1, 4, 3 } }) {
        const bool down = !std::strcmp(c.pad, "down");
        const int64_t Hv = c.H * c.up, Wv = c.W * c.up, pads = down ? 1 : 2 * (c.k / 2);
        const int64_t Ho = (Hv + pads - c.k) / c.stride + 1, Wo = (Wv + pads - c.k) / c.stride + 1;
        const int64_t KK = c.cin * c.k * c.k, ld = c.W * c.cin + 3;
        std::vector<float> xv((size_t)(c.H * ld)), wv((size_t)(c.cout * KK)), bv((size_t)c.cout);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = (float)((int)(i * 7 % 11) - 5);
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = (float)((int)(i * 5 % 7) - 3);
        for (size_t i = 0; i < bv.size(); ++i) bv[i] = (float)i - 1.0f;
        T xbuf(RAD_F32, {c.H, ld}); xbuf.f(xv);
        T x = xbuf;
        x.t.shape[1] = c.W * c.cin;                  /* [H, W cin] at a row pitch of ld */
        T w(RAD_F32, {c.cout, c.cin, c.k, c.k}); w.f(wv);
        T w2(RAD_F32, {c.cout, KK}); w2.f(wv);
        T b(RAD_F32, {c.cout}); b.f(bv);
        T y(RAD_F32, {Ho, Wo * c.cout});
        A a; a.t(x).t(w).t(b).t(y).i("M", Ho * Wo).i("cin", c.cin).i("cout", c.cout).i("k", c.k)
              .i("stride", c.stride).s("pad", c.pad).i("up", c.up).s("dtype", "f32");
        CHECK_OK(run("conv2d_nhwc", a));
        T u(RAD_F32, {Ho * Wo, KK});
        CHECK_OK(run("im2col_nhwc", A().t(x).t(u).i("M", Ho * Wo).i("cin", c.cin).i("k", c.k).i("stride", c.stride)
              .s("pad", c.pad).i("up", c.up).s("dtype", "f32")));
        T g(RAD_F32, {Ho * Wo, c.cout});
        CHECK_OK(run("gemm_nt_bias", A().t(u).t(w2).t(b).tnull().t(g).i("M", Ho * Wo).i("N", c.cout).i("K", KK)
              .s("dtype", "f32")));
        for (int64_t i = 0; i < Ho * Wo * c.cout; ++i) CHECK_EQ(g.at(i), y.at(i));
        /* Spot the column order: (ci, i, j), the weight's own. */
        const int64_t oy = Ho - 1, ox = 0, ci = c.cin - 1, i = c.k - 1, j = 0;
        const int64_t iy = oy * c.stride + i - (down ? 0 : c.k / 2);
        const int64_t ix = ox * c.stride + j - (down ? 0 : c.k / 2);
        const float want = iy < 0 || iy >= Hv || ix < 0 || ix >= Wv
                               ? 0.0f : xv[(size_t)((iy / c.up) * ld + (ix / c.up) * c.cin + ci)];
        CHECK_EQ(u.at((oy * Wo + ox) * KK + (ci * c.k + i) * c.k + j), want);
    }
    /* y must be exactly the output pixels. */
    T x(RAD_F32, {3, 3}), y(RAD_F32, {8, 9});
    A a; a.t(x).t(y).i("M", 8).i("cin", 1).i("k", 3).i("stride", 1).s("pad", "same").i("up", 1)
          .s("dtype", "f32");
    CHECK_EQ(run("im2col_nhwc", a), RAD_E_SHAPE);
}

/* im2col_nhwc at a dilation: the taps `dil` apart, the padding dil * (k / 2) a side, so the output
 * keeps the input's size. */
TEST(im2col_nhwc_dilates_its_taps) {
    T x(RAD_F32, {5, 5});
    std::vector<float> xv(25);
    for (int i = 0; i < 25; ++i) xv[(size_t)i] = (float)(i + 1);
    x.f(xv);
    T u(RAD_F32, {25, 9});
    CHECK_OK(run("im2col_nhwc", A().t(x).t(u).i("M", 25).i("cin", 1).i("k", 3).i("stride", 1)
                                     .s("pad", "same").i("up", 1).i("dil", 2).s("dtype", "f32")));
    /* The centre pixel (2, 2): rows 0, 2, 4 and columns 0, 2, 4. */
    const float centre[9] = { 1, 3, 5, 11, 13, 15, 21, 23, 25 };
    for (int t = 0; t < 9; ++t) CHECK_EQ(u.at(12 * 9 + t), centre[t]);
    /* Pixel (0, 1): the row above and column -1 fall outside. */
    const float edge[9] = { 0, 0, 0, 0, 2, 4, 0, 12, 14 };
    for (int t = 0; t < 9; ++t) CHECK_EQ(u.at(1 * 9 + t), edge[t]);
}

/* max_pool_nhwc: 2 x 2 windows at stride 2 in ceil mode, so an odd side's last window is clipped
 * to the one row or column left; each channel its own maximum. */
TEST(max_pool_nhwc_takes_ceil_mode_window_maxima) {
    T x(RAD_F32, {3, 3 * 2});
    std::vector<float> xv(18);
    for (int p = 0; p < 9; ++p) {
        xv[(size_t)(2 * p)] = (float)p;
        xv[(size_t)(2 * p + 1)] = (float)(-p);
    }
    x.f(xv);
    T y(RAD_F32, {4, 2});
    CHECK_OK(run("max_pool_nhwc", A().t(x).t(y).i("M", 4).i("cin", 2).i("k", 2).i("stride", 2)
                                       .s("dtype", "f32")));
    const float want[8] = { 4, 0, 5, -2, 7, -6, 8, -8 };
    for (int i = 0; i < 8; ++i) CHECK_EQ(y.at(i), want[i]);
    T short_y(RAD_F32, {3, 2});
    CHECK_EQ(run("max_pool_nhwc", A().t(x).t(short_y).i("M", 3).i("cin", 2).i("k", 2)
                                       .i("stride", 2).s("dtype", "f32")), RAD_E_SHAPE);
}

/* l2norm_chan: each pixel to unit L2, times sqrt(n), times gamma, then the optional silu; an
 * all-zero pixel stays zero (the 1e-12 floor). */
TEST(l2norm_chan_normalises_each_pixel) {
    T x(RAD_F32, {2, 2}); x.f({3, 4, 0, 0});
    T g(RAD_F32, {2}); g.f({1, 2});
    T y(RAD_F32, {2, 2});
    A a; a.t(x).t(g).t(y).i("M", 2).i("n", 2).s("act", "none").s("dtype", "f32");
    CHECK_OK(run("l2norm_chan", a));
    CHECK_NEAR(y.at(0), 0.6 * std::sqrt(2.0), 1e-6);
    CHECK_NEAR(y.at(1), 1.6 * std::sqrt(2.0), 1e-6);
    CHECK_EQ(y.at(2), 0.0f); CHECK_EQ(y.at(3), 0.0f);
    T ys(RAD_F32, {2, 2});
    CHECK_OK(run("l2norm_chan", A().t(x).t(g).t(ys).i("M", 2).i("n", 2).s("act", "silu").s("dtype", "f32")));
    const double v = 1.6 * std::sqrt(2.0);
    CHECK_NEAR(ys.at(1), v / (1.0 + std::exp(-v)), 1e-6);
}

/* d2s_add deals each input channel group over a 2x2 block; s2d_avg_add is its inverse on that
 * layout. With ft 2 the zero frame the reference pads in counts in the mean. */
TEST(d2s_add_and_s2d_avg_add_are_inverse_shortcuts) {
    T x(RAD_F32, {1, 4}); x.f({1, 2, 3, 4});
    T y(RAD_F32, {2, 2}); y.f({10, 10, 10, 10});
    CHECK_OK(run("d2s_add", A().t(x).t(y).i("M", 4).i("cin", 4).i("cout", 1).i("ft", 1).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 11.0f); CHECK_EQ(y.at(1), 12.0f);
    CHECK_EQ(y.at(2), 13.0f); CHECK_EQ(y.at(3), 14.0f);

    T x8(RAD_F32, {1, 8}); x8.f({0, 0, 0, 0, 5, 6, 7, 8});
    T y8(RAD_F32, {2, 2});
    CHECK_OK(run("d2s_add", A().t(x8).t(y8).i("M", 4).i("cin", 8).i("cout", 1).i("ft", 2).s("dtype", "f32")));
    CHECK_EQ(y8.at(0), 5.0f); CHECK_EQ(y8.at(3), 8.0f);    /* channels 4 + 2i + j */

    T img(RAD_F32, {2, 2}); img.f({1, 2, 3, 4});
    T back(RAD_F32, {1, 4});
    CHECK_OK(run("s2d_avg_add", A().t(img).t(back).i("M", 1).i("cin", 1).i("cout", 4).i("ft", 1).s("dtype", "f32")));
    for (int i = 0; i < 4; ++i) CHECK_EQ(back.at(i), (float)(i + 1));

    T one(RAD_F32, {1, 1});
    CHECK_OK(run("s2d_avg_add", A().t(img).t(one).i("M", 1).i("cin", 1).i("cout", 1).i("ft", 2).s("dtype", "f32")));
    CHECK_EQ(one.at(0), 10.0f / 8.0f);     /* four values and four padded zeros */
}

/* to_rgba8: round(clamp(bf16(bf16(clamp(x, -1, 1) / 2) + 0.5), 0, 1) * 255), half to even. */
TEST(to_rgba8_clamps_halves_and_rounds_to_even) {
    T x(RAD_F32, {1, 5}); x.f({-2, 2, 0, 0.5f, -0.5f});
    T y(RAD_U8, {1, 5});
    CHECK_OK(run("to_rgba8", A().t(x).t(y).i("M", 1).i("n", 5).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 0.0f);
    CHECK_EQ(y.at(1), 255.0f);
    CHECK_EQ(y.at(2), 128.0f);   /* 127.5 to even */
    CHECK_EQ(y.at(3), 191.0f);   /* 191.25 */
    CHECK_EQ(y.at(4), 64.0f);    /* 63.75 */
}

TEST(gelu_tanh_is_the_tanh_approximation) {
    const std::vector<float> xv = { -3, -0.5f, 0, 0.7f, 2.5f };
    T x(RAD_F32, {1, 5}); x.f(xv);
    T y(RAD_F32, {1, 5});
    A a; a.t(x).t(y).i("M", 1).i("n", 5).s("dtype", "f32");
    CHECK_OK(run("gelu_tanh", a));
    for (int i = 0; i < 5; ++i) {
        const double v = xv[(size_t)i];
        CHECK_NEAR(y.at(i), 0.5 * v * (1 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))),
                   1e-6);
    }
}

/* scatter_add_rows adds into the indexed rows, skips a negative index, and refuses an index past
 * the destination before writing anything. */
TEST(scatter_add_rows_accumulates_skips_and_refuses) {
    T v(RAD_F32, {2, 2}); v.f({10, 20, 30, 40});
    T idx(RAD_I32, {2}); idx.n({2, -1});
    T x(RAD_F32, {3, 2}); x.f({1, 1, 2, 2, 3, 3});
    CHECK_OK(run("scatter_add_rows", A().t(v).t(idx).t(x).i("M", 2).i("n", 2).s("dtype", "f32")));
    const float want[6] = { 1, 1, 2, 2, 13, 23 };
    for (int i = 0; i < 6; ++i) CHECK_EQ(x.at(i), want[i]);
    T bad(RAD_I32, {2}); bad.n({0, 3});
    CHECK_EQ(run("scatter_add_rows", A().t(v).t(bad).t(x).i("M", 2).i("n", 2).s("dtype", "f32")), RAD_E_INVAL);
    for (int i = 0; i < 6; ++i) CHECK_EQ(x.at(i), want[i]);
}

/* attn_prefix_self: every prefix key is visible, own row i sees own rows j <= i under `causal`.
 * head_dim 1 with zero keys makes every score equal, so each output is the plain mean of the
 * values it may see. */
TEST(attn_prefix_self_sees_the_whole_prefix_and_its_own_causal_rows) {
    const int64_t hd = 1, bs = 2;
    T q(RAD_F32, {2, 1}); q.f({1, 1});
    T k(RAD_F32, {2, 1}); k.f({0, 0});
    T v(RAD_F32, {2, 1}); v.f({20, 40});
    /* kv_cache [blocks 1, kv_heads 1, block 2, 2 * head_dim]: one prefix key, k 0 and v 10. */
    T kv(RAD_F32, {1, 1, bs, 2 * hd}); kv.f({0, 10, 0, 0});
    T bt(RAD_I32, {1, 1}); bt.n({0});
    T su(RAD_I32, {1}); su.n({1});
    T cu(RAD_I32, {2}); cu.n({0, 2});
    T out(RAD_F32, {2, 1});
    CHECK_OK(run("attn_prefix_self", A().t(q).t(k).t(v).t(kv).t(bt).t(su).t(cu).tnull().tnull().tnull().tnull().t(out)
          .i("q_len", 2).i("head_dim", hd).i("gqa", 1).i("block_size", bs).i("causal", 1)
          .s("q_dtype", "f32").s("kv_dtype", "f32")));
    CHECK_EQ(out.at(0), 15.0f);                 /* (10 + 20) / 2 */
    CHECK_NEAR(out.at(1), 70.0 / 3.0, 1e-5);    /* (10 + 20 + 40) / 3 */
    T out2(RAD_F32, {2, 1});
    CHECK_OK(run("attn_prefix_self", A().t(q).t(k).t(v).t(kv).t(bt).t(su).t(cu).tnull().tnull().tnull().tnull().t(out2)
          .i("q_len", 2).i("head_dim", hd).i("gqa", 1).i("block_size", bs).i("causal", 0)
          .s("q_dtype", "f32").s("kv_dtype", "f32")));
    CHECK_NEAR(out2.at(0), 70.0 / 3.0, 1e-5);
}

/* quant_cols_fp8: one scale per column over all rows, amax / 448, 1 for an all-zero column.
 * Column 0 [1, -2, 0.5]: scale 2/448, codes 224, -448, 112 (all E4M3 values). Column 1 zero. */
TEST(quant_cols_fp8_scales_each_column_by_its_own_max) {
    T x(RAD_F32, {3, 2}); x.f({1, 0, -2, 0, 0.5f, 0});
    T y(RAD_F8E4M3, {3, 2});
    T s(RAD_F32, {2});
    A a; a.t(x).t(y).t(s).i("M", 3).i("n", 2).s("dtype", "f32");
    CHECK_OK(run("quant_cols_fp8", a));
    CHECK_EQ(s.at(0), 2.0f * (1.0f / 448.0f));
    CHECK_EQ(s.at(1), 1.0f);
    CHECK_EQ(y.at(0), 224.0f); CHECK_EQ(y.at(2), -448.0f); CHECK_EQ(y.at(4), 112.0f);
    CHECK_EQ(y.at(1), 0.0f); CHECK_EQ(y.at(3), 0.0f); CHECK_EQ(y.at(5), 0.0f);
}

/* The fp8 P.V form, prefix-free: w = e4m3(448 p), o = sum(w v) v_scale / (448 sum p). One query
 * against two keys whose scores differ by ln 2: p = 1 and 1/2, w = 448 and 224 exactly, so with
 * value codes 3 and 5 and a column scale of 2, o = 2 (448 3 + 224 5) / (448 1.5) = 2 5.5 / 1.5. */
TEST(attn_prefix_self_fp8_pv_rounds_each_weight_to_e4m3) {
    const float l2 = std::log(2.0f);
    T q(RAD_F32, {3, 1}); q.f({1, 0, 0});
    T k(RAD_F32, {3, 1}); k.f({l2, 0, -9.0f * l2});
    T v(RAD_F8E4M3, {3, 1}); v.f({3, 5, 7});
    T vs(RAD_F32, {1}); vs.f({2});
    T cu(RAD_I32, {2}); cu.n({0, 3});
    T o(RAD_F32, {3, 1});
    A a; a.t(q).t(k).t(v).tnull().tnull().tnull().t(cu).tnull().tnull().tnull().tnull().t(o).t(vs)
          .i("q_len", 3).i("head_dim", 1).i("gqa", 1).i("block_size", 16).i("causal", 1)
          .i("max_ctx", 0).s("q_dtype", "f32").s("kv_dtype", "f32").d("scale", 1).s("pv", "fp8");
    CHECK_OK(run("attn_prefix_self", a));
    /* Row 0 sees key 0 only: o = 3 2 = 6. Row 1 (q 0) sees keys 0 and 1 at score 0: w 448 each,
     * o = 2 (3 + 5) / 2 = 8. */
    CHECK_NEAR(o.at(0), 6.0f, 1e-5);
    CHECK_NEAR(o.at(1), 8.0f, 1e-5);
    /* Row 2 (q 0) sees all three at score 0. */
    CHECK_NEAR(o.at(2), 2.0f * (3 + 5 + 7) / 3.0f, 1e-5);
    /* Row 0 against keys 0 and 1 directly: scores ln 2 and 0. */
    T q2(RAD_F32, {1, 1}); q2.f({1});
    T k2(RAD_F32, {2, 1}); k2.f({l2, 0});
    T v2(RAD_F8E4M3, {2, 1}); v2.f({3, 5});
    T cu2(RAD_I32, {2}); cu2.n({0, 2});
    T o2(RAD_F32, {2, 1});
    T q3(RAD_F32, {2, 1}); q3.f({1, 1});
    CHECK_OK(run("attn_prefix_self", A().t(q3).t(k2).t(v2).tnull().tnull().tnull().t(cu2).tnull().tnull().tnull().tnull().t(o2)
          .t(vs).i("q_len", 2).i("head_dim", 1).i("gqa", 1).i("block_size", 16).i("causal", 0)
          .i("max_ctx", 0).s("q_dtype", "f32").s("kv_dtype", "f32").d("scale", 1).s("pv", "fp8")));
    CHECK_NEAR(o2.at(0), 2.0f * 5.5f / 1.5f, 1e-5);
    /* pv fp8 without v_scale, or with a prefix, is refused. */
    A c; c.t(q3).t(k2).t(v2).tnull().tnull().tnull().t(cu2).tnull().tnull().tnull().tnull().t(o2)
          .tnull().i("q_len", 2).i("head_dim", 1).i("gqa", 1).i("block_size", 16)
          .i("causal", 0).i("max_ctx", 0).s("q_dtype", "f32").s("kv_dtype", "f32")
          .s("pv", "fp8");
    CHECK_EQ(run("attn_prefix_self", c), (int)RAD_E_INVAL);
}

/* With no prefix the op is dense attention over the pass's own rows. */
TEST(attn_prefix_self_with_an_empty_prefix_is_dense_attention) {
    const int64_t M = 3, hd = 4, heads = 2;
    std::vector<float> qv, kvv, vv;
    uint32_t s = 3;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return (float)((int)(s >> 20) % 33 - 16) / 8.0f; };
    for (int64_t i = 0; i < M * heads * hd; ++i) { qv.push_back(u()); kvv.push_back(u()); vv.push_back(u()); }
    T q(RAD_F32, {M, heads * hd}); q.f(qv);
    T k(RAD_F32, {M, heads * hd}); k.f(kvv);
    T v(RAD_F32, {M, heads * hd}); v.f(vv);
    T kv(RAD_F32, {1, heads, 2, 2 * hd});
    T bt(RAD_I32, {1, 1}); bt.n({0});
    T su(RAD_I32, {1}); su.n({0});
    T cu(RAD_I32, {2}); cu.n({0, M});
    T o1(RAD_F32, {M, heads * hd}), o2(RAD_F32, {M, heads * hd});
    A a; a.t(q).t(k).t(v).t(kv).t(bt).t(su).t(cu).tnull().tnull().tnull().tnull().t(o1)
          .i("q_len", M).i("head_dim", hd).i("gqa", 1).i("block_size", 2).i("causal", 1)
          .s("q_dtype", "f32").s("kv_dtype", "f32");
    CHECK_OK(run("attn_prefix_self", a));
    CHECK_OK(run("attn_dense", A().t(q).t(k).t(v).t(cu).t(o2).i("M", M).i("head_dim", hd).i("gqa", 1).i("causal", 1)
          .s("dtype", "f32")));
    for (int64_t i = 0; i < M * heads * hd; ++i) CHECK_NEAR(o1.at(i), o2.at(i), 1e-5);

    /* The prefix-free form (no cache, block table or prefix lengths) is the same attention, causal
     * or not; one or two of the three prefix operands alone are refused. */
    for (int causal = 0; causal < 2; ++causal) {
        T o3(RAD_F32, {M, heads * hd}), o4(RAD_F32, {M, heads * hd});
        CHECK_OK(run("attn_prefix_self", A().t(q).t(k).t(v).tnull().tnull().tnull().t(cu).tnull().tnull().tnull().tnull().t(o3)
              .i("q_len", M).i("head_dim", hd).i("gqa", 1).i("block_size", 2)
              .i("causal", causal).i("max_ctx", 0).s("q_dtype", "f32").s("kv_dtype", "f32")));
        CHECK_OK(run("attn_dense", A().t(q).t(k).t(v).t(cu).t(o4).i("M", M).i("head_dim", hd).i("gqa", 1)
              .i("causal", causal).s("dtype", "f32")));
        for (int64_t i = 0; i < M * heads * hd; ++i) CHECK_NEAR(o3.at(i), o4.at(i), 1e-5);
    }
    T o5(RAD_F32, {M, heads * hd});
    A e; e.t(q).t(k).t(v).t(kv).tnull().tnull().t(cu).tnull().tnull().tnull().tnull().t(o5)
          .i("q_len", M).i("head_dim", hd).i("gqa", 1).i("block_size", 2).i("causal", 0)
          .s("q_dtype", "f32").s("kv_dtype", "f32");
    CHECK_EQ(run("attn_prefix_self", e), (int)RAD_E_INVAL);
}

/* ================================================================== video generation
 * docs/OPS.md "Video generation": MiniMax-H3's DiT norm and sampler step, and its decoder's patch
 * unfold, tiles, stitch and positions. */

/* rms_mod: with `gated` the branch first, x = bf16(x + bf16(g * y)) (no tanh); then
 * n1 = bf16(x rsqrt(mean(x^2) + eps)), n2 = bf16(n1 w), m = bf16(n2 bf16(1 + scale)),
 * z = bf16(m + shift), each row of `s` [shift | scale].
 *   Row 0, sequence 0: x [1, -1] gains [0.5 * 2, 0.25 * -4], so it is [2, -2], rms 2; n1 [1, -1],
 *   n2 [1.5, -0.75], times 1 + [0.5, 0.25], plus [0.125, 1]: [2.375, 0.0625]. The halves read the
 *   other way round would give [2.1875, -1.25].
 *   Row 1, sequence 1, gate 0: x [1, 2], rms sqrt(2.5); n1 = bf16(0.63245553) = 0.6328125 and
 *   bf16(1.2649111) = 1.265625; n2 0.94921875 twice; 1 + 2^-8 rounds to 1 (a tie, to even); plus
 *   [0, 0.5]: [0.94921875, 1.453125]. One f32 chain rounded at the end gives
 *   [0.953125, 1.4453125]. */
TEST(rms_mod_rounds_each_step_and_reads_shift_then_scale) {
    T y(RAD_BF16, {2, 2}); y.f({2, -4, 7, 7});
    T g(RAD_BF16, {2, 2}); g.f({0.5f, 0.25f, 0, 0});
    T s(RAD_BF16, {2, 4}); s.f({0.125f, 1, 0.5f, 0.25f,  0, 0.5f, 0.00390625f, 0});
    T w(RAD_BF16, {2}); w.f({1.5f, 0.75f});
    T cu(RAD_I32, {3}); cu.n({0, 1, 2});
    T x(RAD_BF16, {2, 2}); x.f({1, -1, 1, 2});
    T z(RAD_BF16, {2, 2});
    A a; a.t(y).t(g).t(s).t(w).t(cu).t(x).t(z).i("M", 2).i("n", 2).d("eps", 0).i("gated", 1)
          .s("dtype", "bf16");
    CHECK_OK(run("rms_mod", a));
    CHECK_EQ(x.at(0), 2.0f); CHECK_EQ(x.at(1), -2.0f);
    CHECK_EQ(x.at(2), 1.0f); CHECK_EQ(x.at(3), 2.0f);
    CHECK_EQ(z.at(0), 2.375f); CHECK_EQ(z.at(1), 0.0625f);
    CHECK_EQ(z.at(2), 0.94921875f); CHECK_EQ(z.at(3), 1.453125f);

    /* Ungated, without the branch's operands: the residual is normed as it is, and kept. */
    T x2(RAD_BF16, {2, 2}); x2.f({1, -1, 1, 2});
    T z2(RAD_BF16, {2, 2});
    CHECK_OK(run("rms_mod", A().tnull().tnull().t(s).t(w).t(cu).t(x2).t(z2).i("M", 2).i("n", 2).d("eps", 0)
          .s("dtype", "bf16")));
    CHECK_EQ(x2.at(0), 1.0f); CHECK_EQ(x2.at(1), -1.0f);
    CHECK_EQ(z2.at(0), 2.375f); CHECK_EQ(z2.at(1), 0.0625f);
    CHECK_EQ(z2.at(2), 0.94921875f); CHECK_EQ(z2.at(3), 1.453125f);

    /* Gated without a branch is refused. */
    CHECK_EQ(run("rms_mod", A().tnull().tnull().t(s).t(w).t(cu).t(x2).t(z2).i("M", 2).i("n", 2).d("eps", 0)
          .i("gated", 1).s("dtype", "bf16")), RAD_E_SHAPE);
}

/* The optional column map: sequences that share a modulation cell read one table row, and the
 * gate and table may hold fewer rows than there are sequences. A mapped run must equal the same
 * computation with the rows laid out in sequence order and no map. */
TEST(rms_mod_column_map_redirects_sequences_to_table_columns) {
    const std::vector<float> yv = { 2, -4, 2, -4, 2, -4 };
    T w(RAD_BF16, {2}); w.f({1.5f, 0.75f});
    T cu(RAD_I32, {3}); cu.n({0, 1, 3});         /* row 0 is sequence 0, rows 1-2 sequence 1 */
    /* Mapped: columns {B, A} read by sequences {1, 0} -- A's shift/scale/gate land on sequence 0,
     * B's on the rest, exactly the identity run's pairing with the table rows swapped. */
    T sA(RAD_BF16, {2, 4}); sA.f({0, 0.5f, 0.00390625f, 0,   0.125f, 1, 0.5f, 0.25f});
    T gA(RAD_BF16, {2, 2}); gA.f({0, 0,  0.5f, 0.25f});
    T cm(RAD_I32, {2}); cm.n({1, 0});
    T y(RAD_BF16, {3, 2}); y.f(yv);
    T x1(RAD_BF16, {3, 2}); x1.f({1, -1, 1, -1, 1, -1});
    T z1(RAD_BF16, {3, 2});
    A a; a.t(y).t(gA).t(sA).t(w).t(cu).t(x1).t(z1).t(cm).i("M", 3).i("n", 2).d("eps", 0)
          .i("gated", 1).s("dtype", "bf16");
    CHECK_OK(run("rms_mod", a));
    CHECK_EQ(x1.at(0), 2.0f); CHECK_EQ(x1.at(1), -2.0f);          /* sequence 0: A's gate */
    CHECK_EQ(z1.at(0), 2.375f); CHECK_EQ(z1.at(1), 0.0625f);      /* sequence 0: A's row */
    CHECK_EQ(z1.at(2), 1.5f);   CHECK_EQ(z1.at(3), -0.25f);       /* rows 1-2: B, ungated */
    CHECK_EQ(z1.at(4), 1.5f);   CHECK_EQ(z1.at(5), -0.25f);

    /* The same output with no map, columns in sequence order. */
    T sB(RAD_BF16, {2, 4}); sB.f({0.125f, 1, 0.5f, 0.25f,  0, 0.5f, 0.00390625f, 0});
    T gB(RAD_BF16, {2, 2}); gB.f({0.5f, 0.25f,  0, 0});
    T x2(RAD_BF16, {3, 2}); x2.f({1, -1, 1, -1, 1, -1});
    T z2(RAD_BF16, {3, 2});
    CHECK_OK(run("rms_mod", A().t(y).t(gB).t(sB).t(w).t(cu).t(x2).t(z2).i("M", 3).i("n", 2).d("eps", 0)
          .i("gated", 1).s("dtype", "bf16")));
    CHECK(x1.mem == x2.mem);
    CHECK(z1.mem == z2.mem);

    /* One column for two sequences: the map makes a smaller-than-sequences gate and table legal,
     * and without the map the same call is refused. */
    T s1(RAD_BF16, {1, 4}); s1.f({0.125f, 1, 0.5f, 0.25f});
    T g1(RAD_BF16, {1, 2}); g1.f({0.5f, 0.25f});
    T cm1(RAD_I32, {2}); cm1.n({0, 0});
    T x3(RAD_BF16, {3, 2}); x3.f({1, -1, 1, -1, 1, -1});
    T z3(RAD_BF16, {3, 2});
    A d; d.t(y).t(g1).t(s1).t(w).t(cu).t(x3).t(z3).t(cm1).i("M", 3).i("n", 2).d("eps", 0)
          .i("gated", 1).s("dtype", "bf16");
    CHECK_OK(run("rms_mod", d));
    for (int64_t r = 0; r < 3; ++r) {
        CHECK_EQ(z3.at(2 * r), 2.375f);
        CHECK_EQ(z3.at(2 * r + 1), 0.0625f);
    }
    CHECK_EQ(run("rms_mod", A().t(y).t(g1).t(s1).t(w).t(cu).t(x3).t(z3).i("M", 3).i("n", 2).d("eps", 0)
          .i("gated", 1).s("dtype", "bf16")), RAD_E_SHAPE);

    /* A map that is not i32, or shorter than the sequence count, is refused. */
    T cmf(RAD_F32, {2}); cmf.f({1, 0});
    T x4(RAD_BF16, {3, 2}); x4.f({1, -1, 1, -1, 1, -1});
    T z4(RAD_BF16, {3, 2});
    CHECK_EQ(run("rms_mod", A().t(y).t(gA).t(sA).t(w).t(cu).t(x4).t(z4).t(cmf).i("M", 3).i("n", 2).d("eps", 0)
          .i("gated", 1).s("dtype", "bf16")), RAD_E_SHAPE);
    T cms(RAD_I32, {1}); cms.n({1});
    CHECK_EQ(run("rms_mod", A().t(y).t(gA).t(sA).t(w).t(cu).t(x4).t(z4).t(cms).i("M", 3).i("n", 2).d("eps", 0)
          .i("gated", 1).s("dtype", "bf16")), RAD_E_SHAPE);
}

TEST(rms_mod_had_quant_i8g_layer_norm_and_colmap) {
    /* LayerNorm (w == nullptr) + 128-wide FWHT + int8 group quantisation + colmap, comparing
     * against rms_mod + had_quant_act_i8g (also with optional z omitted). */
    constexpr int64_t M = 3, n = 128, grp = 128;
    T y(RAD_BF16, {M, n});
    T g(RAD_BF16, {2, n});
    T s(RAD_BF16, {2, 2 * n});
    T cu(RAD_I32, {3}); cu.n({0, 1, 3});
    T cm(RAD_I32, {2}); cm.n({1, 0});
    T x1(RAD_BF16, {M, n});
    T x2(RAD_BF16, {M, n});
    std::vector<float> yv_v(M * n), xv_v(M * n), gv_v(2 * n), sv_v(4 * n);
    for (int64_t r = 0; r < M; ++r)
        for (int64_t c = 0; c < n; ++c) {
            yv_v[r * n + c] = (float)((c % 7) - 3) * 0.25f;
            xv_v[r * n + c] = (float)(((r * 13 + c) % 11) - 5) * 0.5f;
        }
    for (int64_t seq = 0; seq < 2; ++seq)
        for (int64_t c = 0; c < n; ++c) {
            gv_v[seq * n + c] = seq == 0 ? 0.5f : 0.25f;
            sv_v[seq * 2 * n + c] = seq == 0 ? 0.125f : -0.25f;
            sv_v[seq * 2 * n + n + c] = seq == 0 ? 0.5f : 0.25f;
        }
    y.f(yv_v); x1.f(xv_v); x2.f(xv_v); g.f(gv_v); s.f(sv_v);

    T z_ref(RAD_BF16, {M, n}), z_fused(RAD_BF16, {M, n});
    A a_rms;
    a_rms.t(y).t(g).t(s).tnull().t(cu).t(x1).t(z_ref).t(cm)
         .i("M", M).i("n", n).d("eps", 1e-6).i("gated", 1).s("dtype", "bf16").s("norm", "layer");
    CHECK_OK(run("rms_mod", a_rms));

    T q_ref(RAD_I8, {M, n}), sc_ref(RAD_F32, {M, n / grp});
    A a_hq;
    a_hq.t(z_ref).t(q_ref).t(sc_ref).i("M", M).i("n", n).i("group", grp).s("dtype", "bf16");
    CHECK_OK(run("had_quant_act_i8g", a_hq));

    T q_fused(RAD_I8, {M, n}), sc_fused(RAD_F32, {M, n / grp});
    A a_fused;
    a_fused.t(y).t(g).t(s).tnull().t(cu).t(x2).t(q_fused).t(sc_fused).t(z_fused).t(cm)
           .i("M", M).i("n", n).d("eps", 1e-6).i("group", grp).i("gated", 1)
           .s("dtype", "bf16").s("norm", "layer");
    CHECK_OK(run("rms_mod_had_quant_i8g", a_fused));

    CHECK(x1.mem == x2.mem);
    CHECK(z_ref.mem == z_fused.mem);
    CHECK(q_ref.mem == q_fused.mem);
    CHECK(sc_ref.mem == sc_fused.mem);

    /* Optional z omitted, ungated, norm="layer". */
    T q_noz(RAD_I8, {M, n}), sc_noz(RAD_F32, {M, n / grp});
    A a_noz;
    a_noz.tnull().tnull().t(s).tnull().t(cu).t(x2).t(q_noz).t(sc_noz).tnull().t(cm)
         .i("M", M).i("n", n).d("eps", 1e-6).i("group", grp).i("gated", 0)
         .s("dtype", "bf16").s("norm", "layer");
    CHECK_OK(run("rms_mod_had_quant_i8g", a_noz));
}

TEST(rms_mod_had_quant_i8g_rejects_non_i8_output) {
    constexpr int64_t M = 2, n = 128, grp = 128;
    T s(RAD_BF16, {1, 2 * n});
    T cu(RAD_I32, {2}); cu.n({0, M});
    T x(RAD_BF16, {M, n});
    T q_fp8(RAD_F8E4M3, {M, n});
    T sc(RAD_F32, {M, n / grp});
    A a;
    a.tnull().tnull().t(s).tnull().t(cu).t(x).t(q_fp8).t(sc).tnull().tnull()
     .i("M", M).i("n", n).d("eps", 1e-6).i("group", grp).i("gated", 0)
     .s("dtype", "bf16").s("norm", "layer");
    CHECK_EQ(run("rms_mod_had_quant_i8g", a), (int)RAD_E_DTYPE);
}

/* flow_x0_step in f32 steps: st = 1 - 0.3f, r = 0.4f / 0.7f, d = x + st v, x' = r x + (1 - r) d.
 * From x 1, v 3 that is 1.8999999f (0x3ff33333), where the algebraically equal x + (1 - r) st v
 * gives 1.9f; from x -2.5, v 0.75 it is -2.275f. */
TEST(flow_x0_step_blends_toward_the_clean_estimate_in_f32_steps) {
    T v(RAD_F32, {1, 2}); v.f({3, 0.75f});
    T t(RAD_F32, {1}); t.f({0.3f});
    T sg(RAD_F32, {1}); sg.f({0.7f});
    T sn(RAD_F32, {1}); sn.f({0.4f});
    T x(RAD_F32, {1, 2}); x.f({1, -2.5f});
    A a; a.t(v).t(t).t(sg).t(sn).t(x).i("M", 1).i("n", 2).s("dtype", "f32");
    CHECK_OK(run("flow_x0_step", a));
    CHECK_EQ(x.at(0), 1.8999999f);
    CHECK(x.at(0) != 1.9f);
    CHECK_EQ(x.at(1), -2.275f);
}

/* patch_unfold: patch rows (f, i, j) of columns (c, a, b, d) dealt to voxel rows (t, yy, xx) and
 * denormalised, f32(f32(x mul[c]) + add[c]) with the lists in f32. Two 1 x 2 x 2 patches side by
 * side (geom (1, 1, 2)), x[p][col] = 100 p + col: voxel row (yy, xx) reads patch xx / 2 at column
 * c 4 + yy 2 + xx % 2. mul 0.3 is f32(0.3), not bf16's 0.30078125 (which would put the first
 * value at -1.796875). Row 8 is past the voxels and keeps its value. */
TEST(patch_unfold_deals_patches_to_voxels_and_denormalises) {
    T x(RAD_F32, {2, 8});
    std::vector<float> xv(16);
    for (int p = 0; p < 2; ++p)
        for (int c = 0; c < 8; ++c) xv[(size_t)(p * 8 + c)] = (float)(100 * p + c);
    x.f(xv);
    T geom(RAD_I32, {3}); geom.n({1, 1, 2});
    T y(RAD_F32, {9, 2}); y.f(std::vector<float>(18, -9.0f));
    A a; a.t(x).t(geom).t(y).i("M", 9).i("C", 2).i("pt", 1).i("ph", 2).i("pw", 2)
          .s("mul", "2 0.3").s("add", "1 -3").s("dtype", "f32");
    CHECK_OK(run("patch_unfold", a));
    const float c0[8] = { 1, 3, 201, 203, 5, 7, 205, 207 };
    const float c1[8] = { -1.8f, -1.5f, 28.2f, 28.5f, -1.2f, -0.9f, 28.8f, 29.1f };
    for (int r = 0; r < 8; ++r) {
        CHECK_EQ(y.at(2 * r), c0[r]);
        CHECK_NEAR(y.at(2 * r + 1), c1[r], 1e-5);
    }
    CHECK_EQ(y.at(16), -9.0f); CHECK_EQ(y.at(17), -9.0f);
}

/* vtile_gather's tiles are diffusers' _split_tiles in latent units. MiniMax-H3's 768 x 1344 frame
 * is 48 x 84 latents; tiles of 16 at least 4 apart: 48 takes 4 tiles (16 4 - 4 3 - 48 = 4 to
 * spare, overlaps [6, 5, 5], starts 0, 10, 21, 32) and 84 takes 7 (overlaps [5, 5, 5, 5, 4, 4],
 * starts 0, 11, 22, 33, 44, 56, 68). x[yy, xx] = 1000 yy + xx; each tile is 256 voxels, a register
 * row and a zero row. */
TEST(vtile_gather_splits_as_diffusers_tiles) {
    const int64_t H = 48, W = 84, period = 258;
    T x(RAD_F32, {H * W, 1});
    std::vector<float> xv((size_t)(H * W));
    for (int64_t i = 0; i < H * W; ++i) xv[(size_t)i] = (float)(1000 * (i / W) + i % W);
    x.f(xv);
    T reg(RAD_F32, {1, 1}); reg.f({0.5f});
    T geom(RAD_I32, {3}); geom.n({1, H, W});
    T y(RAD_F32, {28 * period, 1});
    CHECK_OK(run("vtile_gather", A().t(x).t(reg).t(geom).t(y).i("M", 28 * period).i("n", 1).i("tile", 16).i("overlap", 4)
          .i("frames", 1).i("period", period).i("n_reg", 1).s("dtype", "f32")));
    const int64_t sy[4] = { 0, 10, 21, 32 }, sx[7] = { 0, 11, 22, 33, 44, 56, 68 };
    for (int64_t i = 0; i < 4; ++i)
        for (int64_t j = 0; j < 7; ++j) {
            const int64_t k = i * 7 + j;
            CHECK_EQ(y.at(k * period), (float)(1000 * sy[i] + sx[j]));
            CHECK_EQ(y.at(k * period + 255), (float)(1000 * (sy[i] + 15) + sx[j] + 15));
            CHECK_EQ(y.at(k * period + 256), 0.5f);
            CHECK_EQ(y.at(k * period + 257), 0.0f);
        }
}

/* A tile's voxels are (t, ty, tx) row-major across its frames. Two frames of 3 x 2 in tiles of
 * 2 over 1: rows split at 0 and 1, the columns are one tile; x holds its row index. */
TEST(vtile_gather_lays_each_tile_frame_major_and_refuses_a_short_axis) {
    T x(RAD_F32, {12, 1}); x.f({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    T reg(RAD_F32, {1, 1}); reg.f({-1});
    T geom(RAD_I32, {3}); geom.n({2, 3, 2});
    T y(RAD_F32, {18, 1});
    A a; a.t(x).t(reg).t(geom).t(y).i("M", 18).i("n", 1).i("tile", 2).i("overlap", 1)
          .i("frames", 2).i("period", 9).i("n_reg", 1).s("dtype", "f32");
    CHECK_OK(run("vtile_gather", a));
    const float want[18] = { 0, 1, 2, 3, 6, 7, 8, 9, -1,   2, 3, 4, 5, 8, 9, 10, 11, -1 };
    for (int i = 0; i < 18; ++i) CHECK_EQ(y.at(i), want[i]);

    /* An axis shorter than a tile, frames other than the parameter's, and y short of the tiles. */
    T g1(RAD_I32, {3}); g1.n({2, 1, 2});
    CHECK_EQ(run("vtile_gather", A().t(x).t(reg).t(g1).t(y).i("M", 18).i("n", 1).i("tile", 2).i("overlap", 1)
          .i("frames", 2).i("period", 9).i("n_reg", 1).s("dtype", "f32")), RAD_E_SHAPE);
    T g2(RAD_I32, {3}); g2.n({3, 3, 2});
    A c; c.t(x).t(reg).t(g2).t(y).i("M", 18).i("n", 1).i("tile", 2).i("overlap", 1)
          .i("frames", 2).i("period", 9).i("n_reg", 1).s("dtype", "f32");
    CHECK_EQ(run("vtile_gather", c), RAD_E_SHAPE);
    T y2(RAD_F32, {17, 1});
    CHECK_EQ(run("vtile_gather", A().t(x).t(reg).t(geom).t(y2).i("M", 17).i("n", 1).i("tile", 2).i("overlap", 1)
          .i("frames", 2).i("period", 9).i("n_reg", 1).s("dtype", "f32")), RAD_E_SHAPE);
}

namespace {

/* A 3 x 3 latent of four frames, tiles of 2 over 1 at scale 2 (6 x 6 pixels, 4 x 4 a tile, kept
 * ranges [0, 2) and [2, 6) on each axis, 2-pixel blends), each tile constant: colour c of clip
 * frame fc in tile (i, j) is base[i][j] + 2 fc + c, base [[4, 8], [16, 32]]. */
struct Stitch {
    T x{RAD_BF16, {4 * 16, 12}};
    T geom{RAD_I32, {5}};
    T prev{RAD_BF16, {2 * 36, 3}};
    Stitch(int first, int last) {
        static const float kBase[4] = { 4, 8, 16, 32 };
        std::vector<float> xv((size_t)(4 * 16 * 12));
        for (int64_t k = 0; k < 4; ++k)
            for (int64_t r = 0; r < 16; ++r)
                for (int64_t col = 0; col < 12; ++col)
                    xv[(size_t)((k * 16 + r) * 12 + col)] = kBase[k] + 2.0f * (float)(r / 4) +
                                                            (float)(col / 4);
        x.f(xv);
        geom.n({4, 3, 3, first, last});
        std::vector<float> pv((size_t)(2 * 36 * 3));
        for (size_t i = 0; i < pv.size(); ++i) pv[i] = i < 36 * 3 ? 1.0f : 2.0f;
        prev.f(pv);
    }
    int run_on(T& y, int64_t frames_out) {
        A a; a.t(x).t(geom).t(prev).t(y).i("M", frames_out * 36).i("tile", 2).i("overlap", 1)
              .i("scale", 2).i("pt", 1).i("skip", 0).i("keep", 2).i("blend", 2).i("period", 16)
              .s("mean", "0 0 0").s("std", "0.015625 0.015625 0.015625");
        return run("vtile_stitch", a);
    }
};

}  /* namespace */

/* vtile_stitch: each pixel belongs to the tile whose kept range holds it; its top `ev` rows are
 * blended with the tile above (as decoded), then its left `eh` columns with the tile to its left
 * (as decoded, not blended), wa = bf16(1 - p/e), wb = bf16(p/e). At clip frame 2 the tiles are
 * [[8, 12], [20, 36]], and pixel (3, 3) is row 1 and column 1 of tile (1, 1): V = 0.5 12 + 0.5 36
 * = 24, then S = 0.5 20 + 0.5 V = 22. Blending across first would give 20, a vertically blended
 * left tile 19, a horizontally blended tile above 21.5.
 *
 * In time (skip 0, keep 2, blend 2): output frame k < blend of a chunk that is not first is
 * bf16(bf16(prev[k] wa(k, 2)) + bf16(S wb(k, 2))): frame 0 is prev[0] = 1, frame 1 at (3, 3) is
 * 0.5 2 + 0.5 S(1) = 1 + 10 = 11 (colour 2: 12). prev becomes S(2), S(3), which a last chunk also
 * writes as frames 2 and 3. A byte is round(255 clamp(v / 64, 0, 1)): 1 -> 4, 11 -> 44, 12 -> 48,
 * 18 -> 72, 20 -> 80, 22 -> 88, 24 -> 96. */
TEST(vtile_stitch_blends_down_then_across_and_carries_the_overlap) {
    Stitch st(0, 1);
    T y(RAD_U8, {4 * 36, 3});
    CHECK_OK(st.run_on(y, 4));
    auto px = [](int64_t f, int64_t Y, int64_t X, int64_t c) {
        return (f * 36 + Y * 6 + X) * 3 + c;
    };
    /* prev now holds clip frames 2 and 3, stitched. */
    const float row2[6] = { 8, 8, 20, 16, 12, 12 }, row3[6] = { 14, 14, 20, 22, 24, 24 };
    for (int64_t X = 0; X < 6; ++X) {
        CHECK_EQ(st.prev.at(px(0, 2, X, 0)), row2[X]);
        CHECK_EQ(st.prev.at(px(0, 3, X, 0)), row3[X]);
    }
    CHECK_EQ(st.prev.at(px(1, 3, 3, 0)), 24.0f);
    CHECK_EQ(y.at(px(0, 3, 3, 0)), 4.0f);
    CHECK_EQ(y.at(px(0, 0, 0, 2)), 4.0f);
    CHECK_EQ(y.at(px(1, 3, 3, 0)), 44.0f);
    CHECK_EQ(y.at(px(1, 3, 3, 2)), 48.0f);
    CHECK_EQ(y.at(px(1, 5, 5, 0)), 72.0f);
    CHECK_EQ(y.at(px(2, 3, 3, 0)), 88.0f);
    CHECK_EQ(y.at(px(3, 3, 3, 0)), 96.0f);

    /* A first chunk does not blend in time, and one that is not last writes only its kept
     * frames: frames 0 and 1 at (3, 3) are S(0) = 18 and S(1) = 20. */
    Stitch s1(1, 0);
    T y1(RAD_U8, {2 * 36, 3});
    CHECK_OK(s1.run_on(y1, 2));
    CHECK_EQ(y1.at(px(0, 3, 3, 0)), 72.0f);
    CHECK_EQ(y1.at(px(1, 3, 3, 0)), 80.0f);
    CHECK_EQ(s1.prev.at(px(0, 3, 3, 0)), 22.0f);

    /* Refused, nothing written: bytes short of the last chunk's four frames. */
    Stitch s2(0, 1);
    T y2(RAD_U8, {2 * 36, 3});
    const std::vector<uint8_t> before = s2.prev.mem;
    CHECK_EQ(s2.run_on(y2, 2), RAD_E_SHAPE);
    CHECK(s2.prev.mem == before);
}

/* grid_pos3: token (t, i, j) of each `period`-row tile at scale (2 (c + 0.5) / n - 1) per axis, in
 * f32 steps, the period's last rows (registers) at 0. Tiles of 2 x 3 x 4 every 26 rows, scale 2,
 * into a [3, 30] view of a [3, 32] plane: rows 30 and 31 of each component are not written.
 * 2 g(0, 3) = 2 f32(f32(2 f32(0.5 / 3)) - 1) = -1.3333333f. */
TEST(grid_pos3_places_each_tile_token_and_zeroes_the_rest) {
    T y(RAD_F32, {3, 32}); y.f(std::vector<float>(96, -9.0f));
    y.t.shape[1] = 30;
    A a; a.t(y).i("M", 30).i("T", 2).i("H", 3).i("W", 4).i("period", 26).d("scale", 2.0);
    CHECK_OK(run("grid_pos3", a));
    auto at3 = [&](int c, int m) { return y.at(c * 32 + m); };
    CHECK_EQ(at3(0, 0), -1.0f);  CHECK_EQ(at3(1, 0), -1.3333333f);  CHECK_EQ(at3(2, 0), -1.5f);
    CHECK_EQ(at3(0, 5), -1.0f);  CHECK_EQ(at3(1, 5), 0.0f);          CHECK_EQ(at3(2, 5), -0.5f);
    CHECK_EQ(at3(0, 23), 1.0f);  CHECK_EQ(at3(1, 23), 1.3333333f);   CHECK_EQ(at3(2, 23), 1.5f);
    for (int c = 0; c < 3; ++c) {
        CHECK_EQ(at3(c, 24), 0.0f); CHECK_EQ(at3(c, 25), 0.0f);
        CHECK_EQ(at3(c, 26), at3(c, 0));
        CHECK_EQ(at3(c, 30), -9.0f); CHECK_EQ(at3(c, 31), -9.0f);
    }
    CHECK_EQ(at3(2, 29), 1.5f);
}

/* ================================================================== the tiled encoder
 * docs/OPS.md "Video generation", the tiled encoder: vae.py's split over a one-frame plane, the
 * plane cut into tiles, and the per-tile moments blended back with the RAW neighbours. */

/* 640 x 320 px in latent units is 40 x 20: the rows split at 0, 12, 24 and the columns at 0, 4
 * -- six tiles, every one 16 latents a side (256 px). Level L's volume is the tile over
 * 2^min(L,4) pixels a side, and a plane smaller than one tile is one short tile (vae.py's
 * ([0], [len], [])), 128 x 96 px here with levels down to 8 x 6. */
TEST(vtile_plan_plans_one_frame_the_way_vae_py_splits_it) {
    T geom(RAD_I32, {3}); geom.n({1, 640, 320});
    T y(RAD_I32, {6, 22});
    A a; a.t(geom).t(y).i("M", 6).i("tile", 16).i("overlap", 4).i("ratio", 16);
    CHECK_OK(run("vtile_plan", a));
    const int64_t y0[6] = { 0, 0, 192, 192, 384, 384 }, x0[6] = { 0, 64, 0, 64, 0, 64 };
    for (int64_t t = 0; t < 6; ++t) {
        CHECK_EQ(y.iat(t * 22 + 0), y0[t]);
        CHECK_EQ(y.iat(t * 22 + 1), x0[t]);
        CHECK_EQ(y.iat(t * 22 + 2), 256);
        CHECK_EQ(y.iat(t * 22 + 3), 256);
        const int64_t d[6] = { 1, 2, 4, 8, 16, 16 };
        for (int L = 0; L < 6; ++L) {
            CHECK_EQ(y.iat(t * 22 + 4 + 3 * L + 0), 1);
            CHECK_EQ(y.iat(t * 22 + 4 + 3 * L + 1), 256 / d[L]);
            CHECK_EQ(y.iat(t * 22 + 4 + 3 * L + 2), 256 / d[L]);
        }
    }
    T g1(RAD_I32, {3}); g1.n({1, 128, 96});
    T y1(RAD_I32, {1, 22});
    CHECK_OK(run("vtile_plan", A().t(g1).t(y1).i("M", 1).i("tile", 16).i("overlap", 4).i("ratio", 16)));
    const int64_t lone[22] = { 0, 0, 128, 96,   1, 128, 96,   1, 64, 48,   1, 32, 24,
                               1, 16, 12,   1, 8, 6,   1, 8, 6 };
    for (int i = 0; i < 22; ++i) CHECK_EQ(y1.iat(i), lone[i]);

    /* A 96 x 768 px plane: one short row band (6 latents) and 48 latents a row, split at 0, 10,
     * 21, 32 -- the slack of 4 going to the overlaps one at a time round-robin (6, 5, 5),
     * so the last column still runs the full 16 latents to the plane's edge. A short band only
     * ever stands alone on its axis, but it still has the other axis' neighbours. */
    T g3(RAD_I32, {3}); g3.n({1, 96, 768});
    T y3(RAD_I32, {4, 22});
    CHECK_OK(run("vtile_plan", A().t(g3).t(y3).i("M", 4).i("tile", 16).i("overlap", 4).i("ratio", 16)));
    const int64_t x3[4] = { 0, 160, 336, 512 };
    for (int64_t t = 0; t < 4; ++t) {
        CHECK_EQ(y3.iat(t * 22 + 0), 0);
        CHECK_EQ(y3.iat(t * 22 + 1), x3[t]);
        CHECK_EQ(y3.iat(t * 22 + 2), 96);
        CHECK_EQ(y3.iat(t * 22 + 3), 256);
        const int64_t d[6] = { 1, 2, 4, 8, 16, 16 };
        for (int L = 0; L < 6; ++L) {
            CHECK_EQ(y3.iat(t * 22 + 4 + 3 * L + 0), 1);
            CHECK_EQ(y3.iat(t * 22 + 4 + 3 * L + 1), 96 / d[L]);
            CHECK_EQ(y3.iat(t * 22 + 4 + 3 * L + 2), 256 / d[L]);
        }
    }

    /* A row count that is not the tile count, and a plane the ratio does not divide. */
    T y2(RAD_I32, {5, 22});
    CHECK_EQ(run("vtile_plan", A().t(geom).t(y2).i("M", 5).i("tile", 16).i("overlap", 4).i("ratio", 16)), RAD_E_SHAPE);
    T g2(RAD_I32, {3}); g2.n({1, 100, 96});
    CHECK_EQ(run("vtile_plan", A().t(g2).t(y1).i("M", 1).i("tile", 16).i("overlap", 4).i("ratio", 16)), RAD_E_SHAPE);

    /* The engine binds M to the band's bound (m.tiles), never to this call: a ceiling above the
     * tiles plans the same rows, and a y that cannot hold them is still refused. */
    T yb(RAD_I32, {6, 22});
    CHECK_OK(run("vtile_plan", A().t(geom).t(yb).i("M", 33).i("tile", 16).i("overlap", 4).i("ratio", 16)));
    for (int64_t t = 0; t < 6; ++t) CHECK_EQ(yb.iat(t * 22 + 0), y0[t]);
    T ys(RAD_I32, {5, 22});
    CHECK_EQ(run("vtile_plan", A().t(geom).t(ys).i("M", 33).i("tile", 16).i("overlap", 4).i("ratio", 16)), RAD_E_SHAPE);
}

/* A 20 x 20 px plane in ratio 4, tiles of 3 latents (12 px) with overlap 1: each axis splits at
 * 0 and 2 -- four tiles of 12 x 12 px, 576 rows, tile-major (row band first). x holds
 * (Y, X, Y W + X) per row, so every tile row says which plane pixel it cut. */
TEST(vtile_crop_cuts_the_plane_tile_major) {
    T x(RAD_F32, {400, 3});
    std::vector<float> xv(1200);
    for (int64_t i = 0; i < 400; ++i)
        xv[(size_t)i * 3] = (float)(i / 20), xv[(size_t)i * 3 + 1] = (float)(i % 20),
        xv[(size_t)i * 3 + 2] = (float)i;
    x.f(xv);
    T geom(RAD_I32, {3}); geom.n({1, 20, 20});
    T y(RAD_F32, {576, 3});
    A a; a.t(x).t(geom).t(y).i("M", 576).i("tile", 3).i("overlap", 1).i("ratio", 4);
    CHECK_OK(run("vtile_crop", a));
    const int64_t sy[2] = { 0, 8 }, sx[2] = { 0, 8 };   /* latent starts 0 and 2, in px */
    for (int64_t i = 0; i < 2; ++i)
        for (int64_t j = 0; j < 2; ++j) {
            const int64_t off = (i * 2 + j) * 144;
            for (int64_t k = 0; k < 144; ++k) {
                const int64_t py = sy[i] + k / 12, pxx = sx[j] + k % 12;
                CHECK_EQ(y.at((off + k) * 3 + 0), (float)py);
                CHECK_EQ(y.at((off + k) * 3 + 1), (float)pxx);
                CHECK_EQ(y.at((off + k) * 3 + 2), (float)(py * 20 + pxx));
            }
        }

    /* A plane whose row axis is below one tile and whose column axis is not: one short row band
     * with two column neighbours -- 8 x 20 px in ratio 4 is 2 x 5 latents, columns at 0 and 2
     * (8 px), so two tiles of 8 x 12 px, 192 rows, the overlap column range cut twice. */
    T g4(RAD_I32, {3}); g4.n({1, 8, 20});
    T x4(RAD_F32, {160, 3});
    std::vector<float> x4v(480);
    for (int64_t i = 0; i < 160; ++i)
        x4v[(size_t)i * 3] = (float)(i / 20), x4v[(size_t)i * 3 + 1] = (float)(i % 20),
        x4v[(size_t)i * 3 + 2] = (float)i;
    x4.f(x4v);
    T y4(RAD_F32, {192, 3});
    CHECK_OK(run("vtile_crop", A().t(x4).t(g4).t(y4).i("M", 192).i("tile", 3).i("overlap", 1).i("ratio", 4)));
    for (int64_t j = 0; j < 2; ++j)
        for (int64_t k = 0; k < 96; ++k) {
            const int64_t py = k / 12, pxx = 8 * j + k % 12;
            CHECK_EQ(y4.at((j * 96 + k) * 3 + 0), (float)py);
            CHECK_EQ(y4.at((j * 96 + k) * 3 + 1), (float)pxx);
            CHECK_EQ(y4.at((j * 96 + k) * 3 + 2), (float)(py * 20 + pxx));
        }

    /* A plane below one tile is a lone tile -- the crop is the plane itself. */
    T g1(RAD_I32, {3}); g1.n({1, 8, 8});
    T x1(RAD_F32, {64, 3});
    std::vector<float> x1v(192);
    for (int64_t i = 0; i < 64; ++i) x1v[(size_t)i * 3] = (float)i;
    x1.f(x1v);
    T y1(RAD_F32, {64, 3});
    CHECK_OK(run("vtile_crop", A().t(x1).t(g1).t(y1).i("M", 64).i("tile", 3).i("overlap", 1).i("ratio", 4)));
    for (int64_t i = 0; i < 64; ++i) CHECK_EQ(y1.at(i * 3), (float)i);

    /* A row count that is not the tiles' pixel sum, and a plane short of geom. */
    T y2(RAD_F32, {575, 3});
    CHECK_EQ(run("vtile_crop", A().t(x).t(geom).t(y2).i("M", 575).i("tile", 3).i("overlap", 1).i("ratio", 4)), RAD_E_SHAPE);
    T x2(RAD_F32, {399, 3});
    CHECK_EQ(run("vtile_crop", A().t(x2).t(geom).t(y).i("M", 576).i("tile", 3).i("overlap", 1).i("ratio", 4)), RAD_E_SHAPE);

    /* The engine binds M to the band's bound, never to this call: a ceiling above the cut copies
     * the same rows, and a y that cannot hold the tiles is still refused. */
    T yb(RAD_F32, {576, 3});
    CHECK_OK(run("vtile_crop", A().t(x).t(geom).t(yb).i("M", 33 * 256 * 256).i("tile", 3).i("overlap", 1).i("ratio", 4)));
    CHECK_EQ(yb.at(575 * 3 + 2), (float)399);
    T ys(RAD_F32, {575, 3});
    CHECK_EQ(run("vtile_crop", A().t(x).t(geom).t(ys).i("M", 33 * 256 * 256).i("tile", 3).i("overlap", 1).i("ratio", 4)), RAD_E_SHAPE);
}

/* A 6 x 6 latent canvas, tiles of 4 with overlap 2: each axis splits at 0 and 2, the kept ranges
 * are [0, 2) and [2, 6), and the blends are two rows and two columns wide. Tile (i, j) is the
 * constant 4 << (2 i + j) -- [[4, 8], [16, 32]] -- so every blend shows its two sources: (2, 0)
 * is the top row of the bottom-left tile fully from the tile above (wb(0, 2) = 0), (3, 0) is its
 * second row, half and half; (2, 2) is the bottom-right tile's corner blended up (8) and then
 * left (16 -- the RAW tile to the left, never a blended one), and (3, 3) takes half of 8 up and
 * then half of 16 left of that: rd(rd(8 0.5) + rd(32 0.5)) = 20, then rd(rd(16 0.5) + rd(20 0.5))
 * = 18. Blending across first, or reading a blended neighbour, gives other numbers. */
TEST(vtile_join_blends_raw_neighbours_down_then_across) {
    T x(RAD_BF16, {64, 1});
    std::vector<float> xv(64);
    const float base[4] = { 4, 8, 16, 32 };
    for (int64_t k = 0; k < 4; ++k)
        for (int64_t r = 0; r < 16; ++r) xv[(size_t)(k * 16 + r)] = base[k];
    x.f(xv);
    T geom(RAD_I32, {3}); geom.n({1, 6, 6});
    T y(RAD_BF16, {36, 1});
    A a; a.t(x).t(geom).t(y).i("M", 36).i("tile", 4).i("overlap", 2).i("n", 1).s("dtype", "bf16");
    CHECK_OK(run("vtile_join", a));
    auto px = [&](int64_t Y, int64_t X) { return y.at(Y * 6 + X); };
    CHECK_EQ(px(0, 0), 4.0f);    CHECK_EQ(px(0, 2), 4.0f);   /* left blend at wb(0, 2) = 0 */
    CHECK_EQ(px(0, 3), 6.0f);    CHECK_EQ(px(2, 0), 4.0f);   /* top blend at wa(0, 2) = 1 */
    CHECK_EQ(px(2, 2), 16.0f);   CHECK_EQ(px(3, 0), 10.0f);
    CHECK_EQ(px(4, 3), 24.0f);   CHECK_EQ(px(3, 3), 18.0f);
    CHECK_EQ(px(5, 5), 32.0f);   CHECK_EQ(px(4, 0), 16.0f);

    /* A 6 x 9 latent canvas, tiles of 4 with overlap 1: rows split at 0, 2 (slack 1 -> overlap
     * 2) and columns at 0, 2, 5 (slack 1 to the FIRST boundary: overlaps 2 then 1 -- distributing
     * the slack to every boundary instead would start the columns at 0, 2, 4). Six tiles of 4 x 4,
     * tile
     * (i, j) the constant 1 << (2 i + j) -- [[1, 2, 4], [8, 16, 32]]. Top before left, RAW
     * neighbours, in bf16 halves: (3, 0) is half of 1 up and half of 8 = 4.5; (3, 5) blends up to
     * half of 4 and half of 8 = 6 and then fully to the RAW left 16; (1, 2) has no top (i = 0)
     * and takes 1 fully left; (5, 3) takes half of 8 left of 16 = 12; (2, 5) takes 4 fully up,
     * then 16 fully left; (3, 6) takes half of 4 up of its 32 = 18 and no left at lx = 1.
     */
    T g5(RAD_I32, {3}); g5.n({1, 6, 9});
    T x5(RAD_BF16, {96, 1});
    std::vector<float> x5v(96);
    for (int64_t t = 0; t < 6; ++t)
        for (int64_t r = 0; r < 16; ++r) x5v[(size_t)t * 16 + r] = (float)(1 << t);
    x5.f(x5v);
    T y5(RAD_BF16, {54, 1});
    CHECK_OK(run("vtile_join", A().t(x5).t(g5).t(y5).i("M", 54).i("tile", 4).i("overlap", 1).i("n", 1).s("dtype", "bf16")));
    auto qx = [&](int64_t Y, int64_t X) { return y5.at(Y * 9 + X); };
    CHECK_EQ(qx(0, 0), 1.0f);    CHECK_EQ(qx(1, 2), 1.0f);    /* no top at i = 0; 1 fully left */
    CHECK_EQ(qx(0, 3), 1.5f);    CHECK_EQ(qx(0, 5), 2.0f);    /* half of 1 left of 2; 2 fully */
    CHECK_EQ(qx(3, 0), 4.5f);    CHECK_EQ(qx(2, 5), 16.0f);   /* half up, then RAW left overrides */
    CHECK_EQ(qx(3, 5), 16.0f);   CHECK_EQ(qx(3, 6), 18.0f);   /* left fully at lx = 0; half up at 1 */
    CHECK_EQ(qx(5, 2), 8.0f);    CHECK_EQ(qx(5, 3), 12.0f);   /* fully left at lx = 0, half at 1 */
    CHECK_EQ(qx(0, 8), 4.0f);    CHECK_EQ(qx(4, 2), 8.0f);    /* past every blend: own or fully left */

    /* A canvas below one tile is a lone tile: the join is the copy. */
    T g1(RAD_I32, {3}); g1.n({1, 3, 3});
    T x1(RAD_BF16, {9, 1});
    std::vector<float> x1v(9);
    for (int64_t i = 0; i < 9; ++i) x1v[(size_t)i] = (float)(i + 1);
    x1.f(x1v);
    T y1(RAD_BF16, {9, 1});
    CHECK_OK(run("vtile_join", A().t(x1).t(g1).t(y1).i("M", 9).i("tile", 4).i("overlap", 2).i("n", 1).s("dtype", "bf16")));
    for (int64_t i = 0; i < 9; ++i) CHECK_EQ(y1.at(i), (float)(i + 1));

    /* M is the canvas, x holds every tile. */
    T y2(RAD_BF16, {35, 1});
    CHECK_EQ(run("vtile_join", A().t(x).t(geom).t(y2).i("M", 35).i("tile", 4).i("overlap", 2).i("n", 1).s("dtype", "bf16")), RAD_E_SHAPE);
    T x2(RAD_BF16, {63, 1});
    CHECK_EQ(run("vtile_join", A().t(x2).t(geom).t(y).i("M", 36).i("tile", 4).i("overlap", 2).i("n", 1).s("dtype", "bf16")), RAD_E_SHAPE);

    /* The engine binds M to the band's bound, never to this call: a ceiling above the canvas
     * blends the same rows, and a y short of the canvas is still refused. */
    T yb(RAD_BF16, {36, 1});
    CHECK_OK(run("vtile_join", A().t(x).t(geom).t(yb).i("M", 320 * 320).i("tile", 4).i("overlap", 2).i("n", 1)
             .s("dtype", "bf16")));
    CHECK_EQ(yb.at(5 * 6 + 5), 32.0f);
    T ys(RAD_BF16, {35, 1});
    CHECK_EQ(run("vtile_join", A().t(x).t(geom).t(ys).i("M", 320 * 320).i("tile", 4).i("overlap", 2).i("n", 1)
             .s("dtype", "bf16")), RAD_E_SHAPE);
}

/* ================================================================== the latent upscaler
 * docs/OPS.md "The latent upscaler": voxel rows (t, i, j) of a T x H x W volume, channels
 * innermost, the volume in `geom`. */

/* conv3d_ndhwc's `same` padding: an all-ones 3 x 3 x 3 kernel over a 3 x 3 x 3 volume of ones
 * counts each voxel's in-volume neighbours, 2 on an axis at an edge and 3 inside, plus the bias:
 * a corner 8.5, the centre 27.5, a face's middle 18.5, an edge's middle 12.5. Refused: an even
 * kernel, and y short of the volume's rows. */
TEST(conv3d_ndhwc_pads_each_axis_with_zeros) {
    T x(RAD_F32, {27, 1}); x.f(std::vector<float>(27, 1.0f));
    T w(RAD_F32, {1, 1, 3, 3, 3}); w.f(std::vector<float>(27, 1.0f));
    T b(RAD_F32, {1}); b.f({0.5f});
    T geom(RAD_I32, {3}); geom.n({3, 3, 3});
    T y(RAD_F32, {27, 1});
    CHECK_OK(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).tnull().t(y).i("M", 27).i("cin", 1).i("cout", 1).i("k", 3)
          .i("kt", 3).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 8.5f);      /* (0, 0, 0) */
    CHECK_EQ(y.at(13), 27.5f);    /* (1, 1, 1) */
    CHECK_EQ(y.at(4), 18.5f);     /* (0, 1, 1): the first frame's centre */
    CHECK_EQ(y.at(10), 18.5f);    /* (1, 0, 1): the middle frame's top edge */
    CHECK_EQ(y.at(1), 12.5f);     /* (0, 0, 1) */
    CHECK_EQ(y.at(26), 8.5f);     /* (2, 2, 2) */

    CHECK_EQ(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).tnull().t(y).i("M", 27).i("cin", 1).i("cout", 1).i("k", 2)
          .i("kt", 3).s("dtype", "f32")), RAD_E_SHAPE);
    T y2(RAD_F32, {26, 1});
    A s; s.t(x).t(w).t(b).t(geom).tnull().t(y2).i("M", 26).i("cin", 1).i("cout", 1).i("k", 3)
          .i("kt", 3).s("dtype", "f32");
    CHECK_EQ(run("conv3d_ndhwc", s), RAD_E_SHAPE);
}

/* The weight is PyTorch's [cout, cin, kt, k, k] and tap (dt, kh, kw) reads voxel
 * (t + dt - 1, i + kh - 1, j + kw - 1). Two frames of 1 x 3, two channels holding r + 1 at row r;
 * only w[1, 0, 2, 1, 0] = 1 (frame t + 1, column j - 1) and w[1, 1, 0, 1, 2] = 10 (frame t - 1,
 * column j + 1) are set, so output channel 1 at (t, 0, j) is x[(t + 1, j - 1), 0] +
 * 10 x[(t - 1, j + 1), 1] + b[1] and channel 0 is its bias. */
TEST(conv3d_ndhwc_reads_the_weight_as_pytorch_lays_it_out) {
    T x(RAD_F32, {6, 2}); x.f({1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6});
    std::vector<float> wv(2 * 2 * 27, 0.0f);
    wv[75] = 1.0f;     /* ((1 * 2 + 0) * 3 + 2) * 9 + 1 * 3 + 0 */
    wv[86] = 10.0f;    /* ((1 * 2 + 1) * 3 + 0) * 9 + 1 * 3 + 2 */
    T w(RAD_F32, {2, 2, 3, 3, 3}); w.f(wv);
    T b(RAD_F32, {2}); b.f({0.5f, -1.0f});
    T geom(RAD_I32, {3}); geom.n({2, 1, 3});
    T y(RAD_F32, {6, 2});
    A a; a.t(x).t(w).t(b).t(geom).tnull().t(y).i("M", 6).i("cin", 2).i("cout", 2).i("k", 3)
          .i("kt", 3).s("dtype", "f32");
    CHECK_OK(run("conv3d_ndhwc", a));
    const float want[6] = { -1, 3, 4, 19, 29, -1 };
    for (int r = 0; r < 6; ++r) {
        CHECK_EQ(y.at(2 * r), 0.5f);
        CHECK_EQ(y.at(2 * r + 1), want[r]);
    }
}

/* With `res`, y = bf16(bf16(acc + b) + res): 1 + 0.0087890625 rounds to 1.0078125 first, and
 * 1.0078125 + 2 = 3.0078125 is a tie that goes to 3, where the unrounded sum 3.0087890625 would
 * give 3.015625. -1 + 0.0087890625 rounds to -0.9921875, plus 0.5 is -0.4921875. The residual may
 * be y itself, and adds in place. */
TEST(conv3d_ndhwc_rounds_the_conv_before_the_residual_in_place) {
    T x(RAD_BF16, {2, 1}); x.f({1.0f, -1.0f});
    T w(RAD_BF16, {1, 1, 1, 1, 1}); w.f({1.0f});
    T b(RAD_F32, {1}); b.f({0.0087890625f});
    T geom(RAD_I32, {3}); geom.n({1, 1, 2});
    T y(RAD_BF16, {2, 1}); y.f({2.0f, 0.5f});
    A a; a.t(x).t(w).t(b).t(geom).t(y).t(y).i("M", 2).i("cin", 1).i("cout", 1).i("k", 1)
          .i("kt", 1).s("dtype", "bf16");
    CHECK_OK(run("conv3d_ndhwc", a));
    CHECK_EQ(y.at(0), 3.0f);
    CHECK_EQ(y.at(1), -0.4921875f);

    T res(RAD_BF16, {2, 1}); res.f({2.0f, 0.5f});
    T y2(RAD_BF16, {2, 1});
    CHECK_OK(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).t(res).t(y2).i("M", 2).i("cin", 1).i("cout", 1).i("k", 1)
          .i("kt", 1).s("dtype", "bf16")));
    CHECK(y2.mem == y.mem);
    /* Without a residual, the one rounding: 1.0078125. */
    CHECK_OK(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).tnull().t(y2).i("M", 2).i("cin", 1).i("cout", 1).i("k", 1)
          .i("kt", 1).s("dtype", "bf16")));
    CHECK_EQ(y2.at(0), 1.0078125f);
}

/* The causal video VAE's convolution forms: `stride` and `stride_t` stride after the padding,
 * `causal` 1 pads time in front only, `pad` `down` pads one row and column below and right only,
 * and `reflect` 1 mirrors the spatial padding. Three frames of 2 x 2, causal, spatial stride 2
 * with `down` and `reflect`: one voxel a frame, frame t reading frames t - 2, t - 1 and t. The
 * taps (dt, kh, kw) are w(1,0,0) = 1, w(2,1,1) = 3, w(0,2,2) = 100, w(0,0,2) = 10 and
 * w(0,2,0) = 20; row and column 2 reflect to 0, so the three dt = 0 taps all read (0, 0) and
 * output t is 3 x(t,1,1) + x(t-1,0,0) + 130 x(t-2,0,0) + b, a frame before the first reading
 * zero: 120.5, 250.5 and 3 * 120 + 50 + 130 * 10 + 0.5 = 1710.5. Refused: a stride with a 5-wide
 * kernel, a `pad` neither `same` nor `down`, a reflect pad on an axis of 1, a zero stride, a
 * `causal` neither 0 nor 1, and y short of the strided output. */
TEST(conv3d_ndhwc_causal_forms_stride_mirror_and_pad_front_only) {
    T x(RAD_F32, {12, 1}); x.f({10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120});
    std::vector<float> wv(27, 0.0f);
    wv[9] = 1.0f;     /* (dt 1, kh 0, kw 0): the previous frame's (0, 0) */
    wv[22] = 3.0f;    /* (dt 2, kh 1, kw 1): this frame's (1, 1) */
    wv[8] = 100.0f;   /* (dt 0, kh 2, kw 2): both axes reflect to (0, 0) */
    wv[2] = 10.0f;    /* (dt 0, kh 0, kw 2): the column reflects to 0 */
    wv[6] = 20.0f;    /* (dt 0, kh 2, kw 0): the row reflects to 0 */
    T w(RAD_F32, {1, 1, 3, 3, 3}); w.f(wv);
    T b(RAD_F32, {1}); b.f({0.5f});
    T geom(RAD_I32, {3}); geom.n({3, 2, 2});
    T y(RAD_F32, {3, 1});
    A a; a.t(x).t(w).t(b).t(geom).tnull().t(y).i("M", 3).i("cin", 1).i("cout", 1).i("k", 3)
          .i("kt", 3).s("dtype", "f32").i("stride", 2).i("stride_t", 1).i("causal", 1)
          .s("pad", "down").i("reflect", 1);
    CHECK_OK(run("conv3d_ndhwc", a));
    CHECK_EQ(y.at(0), 120.5f);
    CHECK_EQ(y.at(1), 250.5f);
    CHECK_EQ(y.at(2), 1710.5f);

    CHECK_EQ(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).tnull().t(y).i("M", 3).i("cin", 1).i("cout", 1).i("k", 5)
           .i("kt", 3).s("dtype", "f32").i("stride", 2)), RAD_E_SHAPE);
    CHECK_EQ(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).tnull().t(y).i("M", 3).i("cin", 1).i("cout", 1).i("k", 3)
            .i("kt", 3).s("dtype", "f32").s("pad", "mirror")), RAD_E_SHAPE);
    T g1(RAD_I32, {3}); g1.n({2, 1, 2});
    CHECK_EQ(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(g1).tnull().t(y).i("M", 4).i("cin", 1).i("cout", 1).i("k", 3)
            .i("kt", 3).s("dtype", "f32").i("causal", 1).i("reflect", 1)), RAD_E_SHAPE);
    CHECK_EQ(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).tnull().t(y).i("M", 3).i("cin", 1).i("cout", 1).i("k", 3)
             .i("kt", 3).s("dtype", "f32").i("stride", 0)), RAD_E_SHAPE);
    CHECK_EQ(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).tnull().t(y).i("M", 3).i("cin", 1).i("cout", 1).i("k", 3)
             .i("kt", 3).s("dtype", "f32").i("causal", 2)), RAD_E_SHAPE);
    T y2(RAD_F32, {2, 1});
    CHECK_EQ(run("conv3d_ndhwc", A().t(x).t(w).t(b).t(geom).tnull().t(y2).i("M", 2).i("cin", 1).i("cout", 1).i("k", 3)
             .i("kt", 3).s("dtype", "f32").i("stride", 2).i("stride_t", 1).i("causal", 1)
             .s("pad", "down").i("reflect", 1)), RAD_E_SHAPE);
}

/* group_norm's statistics are over every row of a group's channels. Two rows of four channels in
 * two groups: group 0 (channels 0 and 1) holds 1, 1, 3, 3, so mean 2 and var 1 (a per-row mean
 * would make row 0 constant); group 1 holds 8, 12, 12, 8, mean 10 and var 4, rstd 0.5 (eps 0).
 * Normalised, row 0 is (-1, -1, -1, 1) and row 1 (1, 1, 1, -1); times w (1, 2, 3, 4) plus
 * b (0, 0.5, -1, 0). stats gets (2, 1, 10, 0.5) and the rest of it is not written. */
TEST(group_norm_takes_each_group_over_all_rows) {
    T x(RAD_F32, {2, 4}); x.f({1, 1, 8, 12, 3, 3, 12, 8});
    T w(RAD_F32, {4}); w.f({1, 2, 3, 4});
    T b(RAD_F32, {4}); b.f({0, 0.5f, -1, 0});
    T st(RAD_F32, {2 * (2 + 3 * 1024)}); st.f(std::vector<float>(2 * (2 + 3 * 1024), -7.0f));
    T y(RAD_F32, {2, 4});
    A a; a.t(x).t(w).t(b).tnull().t(st).t(y).i("M", 2).i("n", 4).i("groups", 2).d("eps", 0.0)
          .s("act", "none").s("dtype", "f32");
    CHECK_OK(run("group_norm", a));
    const float want[8] = { -1, -1.5f, -4, 4, 1, 2.5f, 2, -4 };
    for (int i = 0; i < 8; ++i) CHECK_EQ(y.at(i), want[i]);
    CHECK_EQ(st.at(0), 2.0f); CHECK_EQ(st.at(1), 1.0f);
    CHECK_EQ(st.at(2), 10.0f); CHECK_EQ(st.at(3), 0.5f);
    CHECK_EQ(st.at(4), -7.0f); CHECK_EQ(st.at(2 * (2 + 3 * 1024) - 1), -7.0f);

    /* Modulated by one row [scale | shift], then silu, in place: v (1 + scale) + shift is
     * (-2, -0.5, -2, 4.25) and (2, 3.5, 1, -3.75), and silu(v) = v / (1 + e^-v). */
    T mod(RAD_F32, {8}); mod.f({1, 0, -0.5f, 0, 0, 1, 0, 0.25f});
    CHECK_OK(run("group_norm", A().t(x).t(w).t(b).t(mod).t(st).t(x).i("M", 2).i("n", 4).i("groups", 2).d("eps", 0.0)
          .s("act", "silu").s("dtype", "f32")));
    const double v[8] = { -2, -0.5, -2, 4.25, 2, 3.5, 1, -3.75 };
    for (int i = 0; i < 8; ++i) CHECK_NEAR(x.at(i), v[i] / (1.0 + std::exp(-v[i])), 1e-5);

    /* Refused: a stats short of groups (2 + 3 1024), groups not dividing n, an unknown act. */
    T sm(RAD_F32, {2 * (2 + 3 * 1024) - 1});
    CHECK_EQ(run("group_norm", A().t(x).t(w).t(b).tnull().t(sm).t(y).i("M", 2).i("n", 4).i("groups", 2).d("eps", 0.0)
          .s("act", "none").s("dtype", "f32")), RAD_E_SHAPE);
    CHECK_EQ(run("group_norm", A().t(x).t(w).t(b).tnull().t(st).t(y).i("M", 2).i("n", 4).i("groups", 3).d("eps", 0.0)
          .s("act", "none").s("dtype", "f32")), RAD_E_SHAPE);
    CHECK_EQ(run("group_norm", A().t(x).t(w).t(b).tnull().t(st).t(y).i("M", 2).i("n", 4).i("groups", 2).d("eps", 0.0)
          .s("act", "gelu").s("dtype", "f32")), RAD_E_INVAL);
}

/* The variance is taken about the mean, not as E[x^2] - mean^2: 4095 and 4097 have mean 4096 and
 * var 1, where an f32 sum of squares (4 4096^2 + 4 = 67108868, 8 apart from its neighbours in
 * f32) cancels to 0. */
TEST(group_norm_keeps_a_small_variance_under_a_large_mean) {
    T x(RAD_F32, {2, 2}); x.f({4095, 4097, 4097, 4095});
    T w(RAD_F32, {2}); w.f({1, 1});
    T b(RAD_F32, {2}); b.f({0, 0});
    T st(RAD_F32, {2 + 3 * 1024});
    T y(RAD_F32, {2, 2});
    CHECK_OK(run("group_norm", A().t(x).t(w).t(b).tnull().t(st).t(y).i("M", 2).i("n", 2).i("groups", 1).d("eps", 0.0)
          .s("act", "none").s("dtype", "f32")));
    const float want[4] = { -1, 1, 1, -1 };
    for (int i = 0; i < 4; ++i) CHECK_EQ(y.at(i), want[i]);
    CHECK_EQ(st.at(0), 4096.0f); CHECK_EQ(st.at(1), 1.0f);
}

/* tconv_dw along the frames: three frames of two rows, channel 0's taps (1, 10, 100) on frames
 * t - 1, t, t + 1 (w[c k + j]) over x = 1..6, channel 1's (0, 1, 0) over -(1..6); frames outside
 * the volume are zero, and each row reads its own position in the other frames. */
TEST(tconv_dw_convolves_each_position_across_frames) {
    T x(RAD_F32, {6, 2}); x.f({1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6});
    T w(RAD_F32, {2, 1, 3, 1, 1}); w.f({1, 10, 100, 0, 1, 0});
    T b(RAD_F32, {2}); b.f({0.5f, 2});
    T geom(RAD_I32, {3}); geom.n({3, 1, 2});
    T y(RAD_F32, {6, 2});
    A a; a.t(x).t(w).t(b).t(geom).t(y).i("M", 6).i("n", 2).i("k", 3).s("dtype", "f32");
    CHECK_OK(run("tconv_dw", a));
    const float c0[6] = { 310.5f, 420.5f, 531.5f, 642.5f, 53.5f, 64.5f };
    for (int r = 0; r < 6; ++r) {
        CHECK_EQ(y.at(2 * r), c0[r]);
        CHECK_EQ(y.at(2 * r + 1), (float)(1 - r));
    }
}

/* wavelet_blur at dilation 2 over two one-row frames: the taps past an edge read the edge
 * (torch's replicate padding), and neither frame reads the other. Frame 0, [0 4 8 12], becomes
 * [1 2 1] / 4 over (0, 0, 8), (0, 4, 12), (0, 8, 12) and (4, 12, 12). */
TEST(wavelet_blur_replicates_edges_frame_by_frame) {
    T x(RAD_F32, {8, 1}); x.f({0, 4, 8, 12, 16, 16, 16, 16});
    T geom(RAD_I32, {4}); geom.n({2, 1, 4, 2});
    T y(RAD_F32, {8, 1});
    CHECK_OK(run("wavelet_blur", A().t(x).t(geom).t(y).i("M", 8).i("n", 1).s("dtype", "f32")));
    const float want[8] = { 2, 5, 7, 10, 16, 16, 16, 16 };
    for (int r = 0; r < 8; ++r) CHECK_EQ(y.at(r), want[r]);
}

/* resize_bilinear as torch's align_corners=False at a size: 2 x 2 to 4 x 4 gives the familiar
 * [[1, 1.25, 1.75, 2], [1.5, 1.75, 2.25, 2.5], [2.5, 2.75, 3.25, 3.5], [3, 3.25, 3.75, 4]]. The
 * first row's source clamps to 0; the last's is 1.25, whose neighbour is clamped to row 1, so it
 * is row 1. Channel 1 holds the negatives. */
TEST(resize_bilinear_matches_torch_and_clamps_at_the_border) {
    T x(RAD_F32, {4, 2}); x.f({1, -1, 2, -2, 3, -3, 4, -4});
    T geom(RAD_I32, {5}); geom.n({1, 2, 2, 4, 4});
    T y(RAD_F32, {16, 2});
    A a; a.t(x).t(geom).t(y).i("M", 16).i("n", 2).s("dtype", "f32");
    CHECK_OK(run("resize_bilinear", a));
    const float want[16] = { 1, 1.25f, 1.75f, 2, 1.5f, 1.75f, 2.25f, 2.5f,
                             2.5f, 2.75f, 3.25f, 3.5f, 3, 3.25f, 3.75f, 4 };
    for (int r = 0; r < 16; ++r) {
        CHECK_EQ(y.at(2 * r), want[r]);
        CHECK_EQ(y.at(2 * r + 1), -want[r]);
    }
}

/* Frames resize on their own, and shrinking averages: two frames of 4 x 1 to 2 x 1 read source
 * rows 0.5 and 2.5. 3 to 5 at a ratio f32 cannot hold exactly: row 0's source clamps to 0, row
 * 4's (2.2) has its neighbour clamped onto row 2, and rows 1 and 3 read 0.4 and 1.6. */
TEST(resize_bilinear_resizes_each_frame_and_shrinks) {
    T x(RAD_F32, {8, 1}); x.f({1, 2, 4, 8, 10, 20, 40, 80});
    T geom(RAD_I32, {5}); geom.n({2, 4, 1, 2, 1});
    T y(RAD_F32, {4, 1});
    CHECK_OK(run("resize_bilinear", A().t(x).t(geom).t(y).i("M", 4).i("n", 1).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 1.5f); CHECK_EQ(y.at(1), 6.0f);
    CHECK_EQ(y.at(2), 15.0f); CHECK_EQ(y.at(3), 60.0f);

    T x3(RAD_F32, {3, 1}); x3.f({0, 10, 20});
    T g3(RAD_I32, {5}); g3.n({1, 3, 1, 5, 1});
    T y5(RAD_F32, {5, 1});
    A c; c.t(x3).t(g3).t(y5).i("M", 5).i("n", 1).s("dtype", "f32");
    CHECK_OK(run("resize_bilinear", c));
    CHECK_EQ(y5.at(0), 0.0f);
    CHECK_NEAR(y5.at(1), 4.0, 1e-5);
    CHECK_NEAR(y5.at(3), 16.0, 1e-5);
    CHECK_NEAR(y5.at(4), 20.0, 1e-5);
}

/* patch_fold deals voxel rows (yy, xx) of x [8, 2] (x[r, c] = 10 r + c) into the 1 x 2 x 2 patches
 * side by side (geom (1, 1, 2)): patch j's column c 4 + b 2 + d is voxel (b, 2 j + d), times mul
 * plus add, f32. Row 2 is past the patches and keeps its value. */
TEST(patch_fold_gathers_voxels_into_patches_and_normalises) {
    std::vector<float> xv(16);
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 2; ++c) xv[(size_t)(r * 2 + c)] = (float)(10 * r + c);
    T x(RAD_F32, {8, 2}); x.f(xv);
    T geom(RAD_I32, {3}); geom.n({1, 1, 2});
    T y(RAD_F32, {3, 8}); y.f(std::vector<float>(24, -9.0f));
    CHECK_OK(run("patch_fold", A().t(x).t(geom).t(y).i("M", 3).i("C", 2).i("pt", 1).i("ph", 2).i("pw", 2)
          .s("mul", "1 2").s("add", "0 0.5").s("dtype", "f32")));
    const float want[16] = { 0, 10, 40, 50, 2.5f, 22.5f, 82.5f, 102.5f,
                             20, 30, 60, 70, 42.5f, 62.5f, 122.5f, 142.5f };
    for (int i = 0; i < 16; ++i) CHECK_EQ(y.at(i), want[i]);
    for (int i = 16; i < 24; ++i) CHECK_EQ(y.at(i), -9.0f);
}

/* patch_fold undoes patch_unfold: two frames of 1 x 2 patches of 2 x 1 x 2 with three channels,
 * unfolded through (x 2 + 1, x 4 - 2, x 0.5 + 3) and folded back through their inverses, exact
 * in f32 at these integers. */
TEST(patch_fold_inverts_patch_unfold) {
    std::vector<float> pv(4 * 12);
    for (size_t i = 0; i < pv.size(); ++i) pv[i] = (float)((int)i * 7 % 23 - 11);
    T p(RAD_F32, {4, 12}); p.f(pv);
    T geom(RAD_I32, {3}); geom.n({2, 1, 2});
    T vox(RAD_F32, {16, 3});
    CHECK_OK(run("patch_unfold", A().t(p).t(geom).t(vox).i("M", 16).i("C", 3).i("pt", 2).i("ph", 1).i("pw", 2)
          .s("mul", "2 4 0.5").s("add", "1 -2 3").s("dtype", "f32")));
    T back(RAD_F32, {4, 12});
    CHECK_OK(run("patch_fold", A().t(vox).t(geom).t(back).i("M", 4).i("C", 3).i("pt", 2).i("ph", 1).i("pw", 2)
          .s("mul", "0.5 0.25 2").s("add", "-0.5 0.5 -6").s("dtype", "f32")));
    for (int i = 0; i < 48; ++i) CHECK_EQ(back.at(i), pv[(size_t)i]);
}

/* flow_renoise: x = f32(f32(0.75 x) + f32(0.25 z(k n + c))) with z the (seed, 1) normal stream,
 * indexed by the row's position k n + c, not its pitch: x is [2, 3] at a pitch of 5, whose last
 * two columns are not written. Both products are exact here, so the expectation has one
 * rounding. Stream 0 (rad_philox_normal) is a different draw. */
TEST(flow_renoise_draws_its_own_stream_by_element) {
    const uint64_t seed = 0x0123456789abcdefull;
    T sg(RAD_F32, {1}); sg.f({0.25f});
    T sd(RAD_U32, {2}); sd.n({(int64_t)(seed & 0xffffffffu), (int64_t)(seed >> 32)});
    const float xv[6] = { 2, 4, -8, 6, 0, 10 };
    T x(RAD_F32, {2, 5});
    x.f({ xv[0], xv[1], xv[2], -9, -9, xv[3], xv[4], xv[5], -9, -9 });
    x.t.shape[1] = 3;
    A a; a.t(sg).t(sd).t(x).i("M", 2).i("n", 3).i("stream", 1).s("dtype", "f32");
    CHECK_OK(run("flow_renoise", a));
    bool differs = false;
    for (int k = 0; k < 2; ++k) {
        for (int c = 0; c < 3; ++c) {
            const uint64_t e = (uint64_t)(k * 3 + c);
            const float z = rad_philox_normal_s(seed, 1, e);
            const float want = 0.75f * xv[k * 3 + c] + 0.25f * z;
            CHECK_EQ(x.at(k * 5 + c), want);
            differs = differs || want != 0.75f * xv[k * 3 + c] + 0.25f * rad_philox_normal(seed, e);
        }
        CHECK_EQ(x.at(k * 5 + 3), -9.0f);
        CHECK_EQ(x.at(k * 5 + 4), -9.0f);
    }
    CHECK(differs);
}

/* cond_aug: x = f32(f32(a x) + f32(oma z(k n + c))) with a = 0.999 the f64 parameter and oma
 * the f32 of the f64 1 - a -- NOT the f32 difference 1.0f - 0.999f, whose low bits differ; the
 * reference subtracts that scalar in python double -- and z the (seed, 2) normal stream. x is
 * [2, 3] at a pitch of 5, last two columns not written. The second call is the caller's
 * per-item restart: item B issued alone with the same (seed, stream) draws from e = 0 again,
 * which a single joined call would not (its row 1 reads k n + c). aug 1 -- the audio twin's
 * disabled spelling -- and a missing aug are refused, not approximated. */
TEST(cond_aug_blends_conditions_with_a_restarted_stream) {
    const uint64_t seed = 0x0000f00dbeef000dull;
    T sd(RAD_U32, {2}); sd.n({(int64_t)(seed & 0xffffffffu), (int64_t)(seed >> 32)});
    const float av = 0.999f, omv = (float)(1.0 - 0.999);
    const float xa[3] = { 1, -2, 3 }, xb[3] = { 0.5f, 0, -4 };
    T x(RAD_F32, {2, 5});
    x.f({ xa[0], xa[1], xa[2], -9, -9, xb[0], xb[1], xb[2], -9, -9 });
    x.t.shape[1] = 3;
    CHECK_OK(run("cond_aug", A().t(sd).t(x).i("M", 2).i("n", 3).i("stream", 2).d("aug", 0.999).s("dtype", "f32")));
    for (int k = 0; k < 2; ++k) {
        for (int c = 0; c < 3; ++c) {
            const float z = rad_philox_normal_s(seed, 2, (uint64_t)(k * 3 + c));
            CHECK_EQ(x.at(k * 5 + c), av * (k ? xb[c] : xa[c]) + omv * z);
        }
        CHECK_EQ(x.at(k * 5 + 3), -9.0f);
        CHECK_EQ(x.at(k * 5 + 4), -9.0f);
    }
    T y(RAD_F32, {1, 3});
    y.f({ xb[0], xb[1], xb[2] });
    CHECK_OK(run("cond_aug", A().t(sd).t(y).i("M", 1).i("n", 3).i("stream", 2).d("aug", 0.999).s("dtype", "f32")));
    for (int c = 0; c < 3; ++c) {
        const float restarted = av * xb[c] + omv * rad_philox_normal_s(seed, 2, (uint64_t)c);
        CHECK_EQ(y.at(c), restarted);
        CHECK(restarted != x.at(5 + c));   // joined, row 1 read element 3 + c instead
    }
    CHECK_EQ(run("cond_aug", A().t(sd).t(y).i("M", 1).i("n", 3).i("stream", 2).d("aug", 1.0).s("dtype", "f32")), RAD_E_SHAPE);
    CHECK_EQ(run("cond_aug", A().t(sd).t(y).i("M", 1).i("n", 3).i("stream", 2).s("dtype", "f32")), RAD_E_SHAPE);
    CHECK_EQ(run("cond_aug", A().t(y).i("M", 1).i("n", 3).i("stream", 2).d("aug", 0.999).s("dtype", "f32")), RAD_E_INVAL);
}

/* ================================================================== video sparse attention
 * docs/OPS.md "Video sparse attention": the tiles over a packed sequence of dense segments and a
 * video grid, vsa_select's top-k of pooled scores and its coarse branch, attn_vsa's block-sparse
 * attention and its gated epilogue. */
namespace {

/* `geom` as the run phase writes it: (frames, latent height, latent width) at RAD_VGEOM_*, and
 * values in the other entries that no tile reads. */
void vsa_geom(T& g, int64_t frames, int64_t lat_h, int64_t lat_w) {
    std::vector<int64_t> v(RAD_VGEOM_N);
    for (int64_t i = 0; i < RAD_VGEOM_N; ++i) v[(size_t)i] = 1000 + i;
    v[RAD_VGEOM_LAT_FRAMES] = frames;
    v[RAD_VGEOM_LAT_H] = lat_h;
    v[RAD_VGEOM_LAT_W] = lat_w;
    g.n(v);
}

A& vsa_params(A& a, int64_t M, int64_t hd, int64_t tt, int64_t th, int64_t tw, int64_t patch,
              double sparsity) {
    return a.i("M", M).i("head_dim", hd).i("tile_t", tt).i("tile_h", th).i("tile_w", tw)
            .i("patch", patch).d("sparsity", sparsity);
}

/* A small geometry with every edge case: dense segments of 13 and 14 rows (a text and a stereo
 * soundtrack of 7 rows a channel), then a 6 x 5 x 7 grid of patches (a 10 x 14 latent at patch
 * 2), 237 rows. In boxes of 4 x 4 x 4 the segments are a tile each and the grid's edge boxes are
 * short on every axis: tiles 2 .. 9 are boxes (0,0,0), (0,0,1), (0,1,0), (0,1,1), (1,0,0),
 * (1,0,1), (1,1,0), (1,1,1) of 64, 48, 16, 12, 32, 24, 8 and 6 rows. */
constexpr int64_t kVsaRows = 237;

int64_t vsa_row(int64_t t, int64_t h, int64_t w) { return 27 + (t * 5 + h) * 7 + w; }

}  /* namespace */

/* vsa_select over the small geometry, one column a head (head_dim 1), sparsity 0.8: k =
 * ceil(0.2 8) = 2. Head 0's keys are 1 over box (0,1,1) and 2 over box (1,0,0), 0 over the rest
 * of the grid and 9 over the prefix (no candidate): every video query tile takes tiles 5 and 6,
 * ascending, but box (1,1,1)'s queries are -1, so its scores are -kp and it takes the ties at -0,
 * the two lowest, 2 and 3. A box numbering other than (t, h, w) raster with w fastest names other
 * tiles (w-major makes 5 and 6 into 8 and 3). Head 1's keys are -1 over the whole grid: [2, 3]
 * everywhere. Prefix query tiles' rows, the slot past k and the spare tile row are not written. */
TEST(vsa_select_numbers_the_boxes_t_h_w_and_breaks_ties_low) {
    const int64_t R = kVsaRows;
    std::vector<float> qv((size_t)(R * 2), 1.0f), kv((size_t)(R * 2), 0.0f);
    for (int64_t r = 0; r < 27; ++r) { kv[(size_t)(r * 2)] = 9.0f; kv[(size_t)(r * 2 + 1)] = 5.0f; }
    for (int64_t r = 27; r < R; ++r) kv[(size_t)(r * 2 + 1)] = -1.0f;
    for (int64_t t = 0; t < 4; ++t)
        for (int64_t w = 4; w < 7; ++w) kv[(size_t)(vsa_row(t, 4, w) * 2)] = 1.0f;
    for (int64_t t = 4; t < 6; ++t)
        for (int64_t h = 0; h < 4; ++h)
            for (int64_t w = 0; w < 4; ++w) kv[(size_t)(vsa_row(t, h, w) * 2)] = 2.0f;
    for (int64_t t = 4; t < 6; ++t)
        for (int64_t w = 4; w < 7; ++w) qv[(size_t)(vsa_row(t, 4, w) * 2)] = -1.0f;
    T q(RAD_F32, {R, 2}); q.f(qv);
    T k(RAD_F32, {R, 2}); k.f(kv);
    T segs(RAD_I32, {4}); segs.n({0, 13, 27, R});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 6, 10, 14);
    T sel(RAD_I32, {2, 11, 3}); sel.n(std::vector<int64_t>(66, -7));
    A a; a.t(q).t(k).tnull().t(segs).t(geom).t(sel).tnull();
    vsa_params(a, R, 1, 4, 4, 4, 2, 0.8);
    CHECK_OK(run("vsa_select", a));
    auto at = [&](int64_t h, int64_t i, int64_t s) { return sel.iat((h * 11 + i) * 3 + s); };
    for (int64_t i = 2; i < 10; ++i) {
        CHECK_EQ(at(0, i, 0), (int64_t)(i == 9 ? 2 : 5));
        CHECK_EQ(at(0, i, 1), (int64_t)(i == 9 ? 3 : 6));
        CHECK_EQ(at(1, i, 0), (int64_t)2);
        CHECK_EQ(at(1, i, 1), (int64_t)3);
    }
    for (int64_t h = 0; h < 2; ++h)
        for (int64_t s = 0; s < 3; ++s) {
            CHECK_EQ(at(h, 0, s), (int64_t)-7);
            CHECK_EQ(at(h, 1, s), (int64_t)-7);
            CHECK_EQ(at(h, 10, s), (int64_t)-7);
            for (int64_t i = 2; i < 10; ++i) if (s == 2) CHECK_EQ(at(h, i, s), (int64_t)-7);
        }
}

/* Each dense segment is cut on its own: segments of 13, 0 and 14 rows in boxes of 2 x 2 x 2
 * (8 rows) are tiles [0, 8), [8, 13), [13, 21), [21, 27), four of them, the empty one none; a
 * 2 x 2 x 3 grid follows as tiles 4 (8 rows) and 5 (4 rows). With q 0 every score is 0 and the
 * coarse branch is the plain mean of the six tile means of v = row index: (3.5 + 10 + 16.5 +
 * 23.5 + 32 + 33.5) / 6 = 19.8333, for every tile, prefix ones too. Chunks running across the
 * segments ([8, 16), [16, 24), [24, 27)) would give 20.8333. At sparsity 0 every video tile is
 * selected: [4, 5]. */
TEST(vsa_select_chunks_each_dense_segment_and_averages_every_tile) {
    const int64_t R = 39;
    std::vector<float> rows((size_t)R);
    for (int64_t r = 0; r < R; ++r) rows[(size_t)r] = (float)r;
    T q(RAD_F32, {R, 1}); q.f(std::vector<float>((size_t)R, 0.0f));
    T k(RAD_F32, {R, 1}); k.f(std::vector<float>((size_t)R, 0.0f));
    T v(RAD_F32, {R, 1}); v.f(rows);
    T segs(RAD_I32, {5}); segs.n({0, 13, 13, 27, R});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 2, 2, 3);
    T sel(RAD_I32, {1, 6, 2}); sel.n(std::vector<int64_t>(12, -7));
    T co(RAD_F32, {1, 6, 1});
    A a; a.t(q).t(k).t(v).t(segs).t(geom).t(sel).t(co);
    vsa_params(a, R, 1, 2, 2, 2, 1, 0.0);
    CHECK_OK(run("vsa_select", a));
    CHECK_EQ(sel.iat(8), (int64_t)4);  CHECK_EQ(sel.iat(9), (int64_t)5);
    CHECK_EQ(sel.iat(10), (int64_t)4); CHECK_EQ(sel.iat(11), (int64_t)5);
    for (int64_t i = 0; i < 8; ++i) CHECK_EQ(sel.iat(i), (int64_t)-7);
    for (int64_t i = 0; i < 6; ++i) CHECK_NEAR(co.at(i), 119.0f / 6.0f, 1e-5);
}

/* k = max(1, min(ceil((1 - sparsity) V), V)) in f64, as the trained schedule computes it. One-row
 * tiles (boxes of 1) over a grid with no prefix, q 1 and k = row index, so the selection is the k
 * last tiles. (1 - 0.8) 660 is 131.99999999999997: 132 at MiniMax-H3's 1344 x 768 (37 x 24 x 42
 * in boxes of 4: 10 x 6 x 11). (1 - 0.7) 10 is 3.0000000000000004: 4, where exact arithmetic
 * gives 3. (1 - 0.8) 5 is 0.9999999999999998: 1, and at least one tile is kept. */
TEST(vsa_select_computes_k_in_f64) {
    struct Case { int64_t F, H, W; double sparsity; int64_t k; };
    static const Case kCases[] = { { 10, 6, 11, 0.8, 132 }, { 1, 1, 10, 0.7, 4 },
                                   { 1, 1, 5, 0.8, 1 },     { 1, 1, 7, 0.5, 4 },
                                   { 1, 1, 7, 0.0, 7 },     { 1, 1, 8, 0.8, 2 },
                                   { 2, 2, 2, 0.99, 1 } };
    for (const Case& c : kCases) {
        const int64_t V = c.F * c.H * c.W;
        std::vector<float> kv((size_t)V);
        for (int64_t r = 0; r < V; ++r) kv[(size_t)r] = (float)r;
        T q(RAD_F32, {V, 1}); q.f(std::vector<float>((size_t)V, 1.0f));
        T k(RAD_F32, {V, 1}); k.f(kv);
        T segs(RAD_I32, {2}); segs.n({0, V});
        T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, c.F, c.H, c.W);
        T sel(RAD_I32, {1, V, V + 1}); sel.n(std::vector<int64_t>((size_t)(V * (V + 1)), -1));
        A a; a.t(q).t(k).tnull().t(segs).t(geom).t(sel).tnull();
        vsa_params(a, V, 1, 1, 1, 1, 1, c.sparsity);
        CHECK_OK(run("vsa_select", a));
        for (int64_t i : { (int64_t)0, V - 1 }) {
            int64_t n = 0;
            while (n <= V && sel.iat(i * (V + 1) + n) != -1) ++n;
            CHECK_EQ(n, c.k);
            CHECK_EQ(sel.iat(i * (V + 1)), V - c.k);
            CHECK_EQ(sel.iat(i * (V + 1) + c.k - 1), V - 1);
        }
    }
}

/* Equal scores go to the lower tile, and the selection is written in ascending tile order
 * whatever the scores' order. Five one-row video tiles, q 1, so tile j scores k[j]: of
 * [1, 3, 2, 3, 3], k = 2 (sparsity 0.6) takes 1 and 3, k = 3 (0.4) takes 1, 3 and 4; of
 * [2, 1, 1, 1, 5], k = 2 takes 4 and 0, written [0, 4]. A NaN ranks above every number. */
TEST(vsa_select_breaks_score_ties_towards_the_lower_tile) {
    struct Case { float k[5]; double sparsity; int64_t n; int64_t want[3]; };
    static const Case kCases[] = { { { 1, 3, 2, 3, 3 }, 0.6, 2, { 1, 3, -1 } },
                                   { { 1, 3, 2, 3, 3 }, 0.4, 3, { 1, 3, 4 } },
                                   { { 2, 1, 1, 1, 5 }, 0.6, 2, { 0, 4, -1 } },
                                   { { 2, NAN, 1, 7, 5 }, 0.6, 2, { 1, 3, -1 } } };
    for (const Case& c : kCases) {
        T q(RAD_F32, {5, 1}); q.f({1, 1, 1, 1, 1});
        T k(RAD_F32, {5, 1}); k.f({c.k[0], c.k[1], c.k[2], c.k[3], c.k[4]});
        T segs(RAD_I32, {2}); segs.n({0, 5});
        T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 1, 1, 5);
        T sel(RAD_I32, {1, 5, 3}); sel.n(std::vector<int64_t>(15, -1));
        A a; a.t(q).t(k).tnull().t(segs).t(geom).t(sel).tnull();
        vsa_params(a, 5, 1, 1, 1, 1, 1, c.sparsity);
        CHECK_OK(run("vsa_select", a));
        for (int64_t i = 0; i < 5; ++i)
            for (int64_t s = 0; s < 3; ++s) CHECK_EQ(sel.iat(i * 3 + s), c.want[s]);
    }
}

/* attn_vsa over the small geometry with q 0, so every visible key weighs the same and a row's
 * output is the mean of v = row index over what it sees. Sparsity 0.9: k = 1, and video tile i
 * selects tile 11 - i. Prefix query rows see all 237 rows: 118. Row 27 (box (0,0,0), tile 2)
 * sees the prefix's 27 rows (sum 351) and tile 9's 6 rows (sum 1305): 1656 / 33. Row 236 (tile 9)
 * sees tile 2's 64 rows (sum 5856): 6207 / 91. Row 171, patch (4, 0, 4) of box (1,0,1), tile 7,
 * sees tile 4's 16 rows (sum 1744): 2095 / 43. The prefix query tiles' rows of `sel` are neither
 * read nor checked. */
TEST(attn_vsa_sees_the_prefix_and_the_selected_boxes) {
    const int64_t R = kVsaRows;
    std::vector<float> rows((size_t)R);
    for (int64_t r = 0; r < R; ++r) rows[(size_t)r] = (float)r;
    T q(RAD_F32, {R, 1}); q.f(std::vector<float>((size_t)R, 0.0f));
    T k(RAD_F32, {R, 1}); k.f(std::vector<float>((size_t)R, 0.0f));
    T v(RAD_F32, {R, 1}); v.f(rows);
    T segs(RAD_I32, {4}); segs.n({0, 13, 27, R});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 6, 10, 14);
    T sel(RAD_I32, {1, 10, 1}); sel.n({-5, -5, 9, 8, 7, 6, 5, 4, 3, 2});
    T o(RAD_F32, {R, 1});
    A a; a.t(q).t(k).t(v).t(segs).t(geom).t(sel).tnull().tnull().t(o);
    vsa_params(a, R, 1, 4, 4, 4, 2, 0.9);
    CHECK_OK(run("attn_vsa", a));
    CHECK_NEAR(o.at(0), 118.0f, 1e-4);
    CHECK_NEAR(o.at(26), 118.0f, 1e-4);
    CHECK_NEAR(o.at(27), 1656.0f / 33.0f, 1e-4);
    CHECK_NEAR(o.at(236), 6207.0f / 91.0f, 1e-4);
    CHECK_EQ(vsa_row(4, 0, 4), (int64_t)171);
    CHECK_NEAR(o.at(171), 2095.0f / 43.0f, 1e-4);
}

/* At sparsity 0, k is V and vsa_select selects every video tile in order, and attn_vsa over that
 * selection is attn_dense over the whole sequence: the same keys, taken tile by tile. */
TEST(attn_vsa_at_sparsity_zero_is_dense_attention) {
    const int64_t R = kVsaRows, nh = 2, hd = 8;
    uint32_t s = 7;
    auto draw = [&s](int64_t n) {
        std::vector<float> x((size_t)n);
        for (auto& e : x) {
            s = s * 1664525u + 1013904223u;
            e = (float)((int)((s >> 8) % 2001) - 1000) / 1000.0f;
        }
        return x;
    };
    T q(RAD_F32, {R, nh, hd}); q.f(draw(R * nh * hd));
    T k(RAD_F32, {R, nh, hd}); k.f(draw(R * nh * hd));
    T v(RAD_F32, {R, nh, hd}); v.f(draw(R * nh * hd));
    T segs(RAD_I32, {4}); segs.n({0, 13, 27, R});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 6, 10, 14);
    T sel(RAD_I32, {nh, 10, 8});
    A a; a.t(q).t(k).tnull().t(segs).t(geom).t(sel).tnull();
    vsa_params(a, R, hd, 4, 4, 4, 2, 0.0);
    CHECK_OK(run("vsa_select", a));
    for (int64_t h = 0; h < nh; ++h)
        for (int64_t i = 2; i < 10; ++i)
            for (int64_t j = 0; j < 8; ++j) CHECK_EQ(sel.iat((h * 10 + i) * 8 + j), j + 2);
    T o1(RAD_F32, {R, nh, hd}), o2(RAD_F32, {R, nh, hd});
    A b; b.t(q).t(k).t(v).t(segs).t(geom).t(sel).tnull().tnull().t(o1);
    vsa_params(b, R, hd, 4, 4, 4, 2, 0.0);
    CHECK_OK(run("attn_vsa", b));
    T cu(RAD_I32, {2}); cu.n({0, R});
    CHECK_OK(run("attn_dense", A().t(q).t(k).t(v).t(cu).t(o2).i("M", R).i("head_dim", hd).i("gqa", 1).i("causal", 0)
          .s("dtype", "f32")));
    for (int64_t i = 0; i < R * nh * hd; ++i) CHECK_NEAR(o1.at(i), o2.at(i), 1e-5);

    /* The int8 score form is attn_prefix_self's, prefix-free, over the same selection: k's codes
     * and scales per (row, head) as quant_act_i8g writes them, the query quantised inside. */
    T k8(RAD_I8, {R, nh * hd}), ks(RAD_F32, {R, nh});
    CHECK_OK(run("quant_act_i8g", A().t(k).t(k8).t(ks).i("M", R).i("n", nh * hd).i("group", hd).s("dtype", "f32")));
    T o3(RAD_F32, {R, nh, hd}), o4(RAD_F32, {R, nh * hd});
    A e; e.t(q).t(k).t(v).t(segs).t(geom).t(sel).tnull().tnull().t(o3).t(k8).t(ks).s("qk", "i8");
    vsa_params(e, R, hd, 4, 4, 4, 2, 0.0);
    CHECK_OK(run("attn_vsa", e));
    CHECK_OK(run("attn_prefix_self", A().t(q).t(k).t(v).tnull().tnull().tnull().t(cu).tnull().tnull().t(k8).t(ks).t(o4)
          .i("q_len", R).i("head_dim", hd).i("gqa", 1).i("block_size", 16).i("causal", 0)
          .i("max_ctx", 0).s("q_dtype", "f32").s("kv_dtype", "f32").s("qk", "i8")));
    for (int64_t i = 0; i < R * nh * hd; ++i) CHECK_NEAR(o3.at(i), o4.at(i), 1e-5);

    /* The fp8 P.V form, likewise: the values as quant_cols_fp8's codes and column scales. */
    T v8(RAD_F8E4M3, {R, nh * hd}), vs(RAD_F32, {nh * hd});
    CHECK_OK(run("quant_cols_fp8", A().t(v).t(v8).t(vs).i("M", R).i("n", nh * hd).s("dtype", "f32")));
    T o5(RAD_F32, {R, nh, hd}), o6(RAD_F32, {R, nh * hd});
    A h; h.t(q).t(k).t(v8).t(segs).t(geom).t(sel).tnull().tnull().t(o5).t(k8).t(ks).t(vs)
          .s("qk", "i8").s("pv", "fp8");
    vsa_params(h, R, hd, 4, 4, 4, 2, 0.0);
    CHECK_OK(run("attn_vsa", h));
    CHECK_OK(run("attn_prefix_self", A().t(q).t(k).t(v8).tnull().tnull().tnull().t(cu).tnull().tnull().t(k8).t(ks).t(o6).t(vs)
          .i("q_len", R).i("head_dim", hd).i("gqa", 1).i("block_size", 16).i("causal", 0)
          .i("max_ctx", 0).s("q_dtype", "f32").s("kv_dtype", "f32").s("qk", "i8").s("pv", "fp8")));
    for (int64_t i = 0; i < R * nh * hd; ++i) CHECK_NEAR(o5.at(i), o6.at(i), 1e-5);
}

/* The coarse branch rounds once. Two video tiles of two rows (a 1 x 1 x 4 grid in boxes of
 * 1 x 1 x 2), q 0, so p is 1/2 each. v rows 1, 1 + 2^-7, 1 + 2^-7, 1 + 2^-7 make the tile means
 * 1 + 2^-8 and 1 + 2^-7 and their mix 1 + 3 2^-9, which bf16 rounds to 1 + 2^-7 = 1.0078125.
 * Rounding the means to bf16 first, or each product, gives 1. */
TEST(vsa_select_rounds_the_coarse_mix_once) {
    const float a7 = 1.0078125f;
    T q(RAD_BF16, {4, 1}); q.f({0, 0, 0, 0});
    T k(RAD_BF16, {4, 1}); k.f({0, 0, 0, 0});
    T v(RAD_BF16, {4, 1}); v.f({1, a7, a7, a7});
    T segs(RAD_I32, {2}); segs.n({0, 4});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 1, 1, 4);
    T sel(RAD_I32, {1, 2, 2});
    T co(RAD_BF16, {1, 2, 1});
    A a; a.t(q).t(k).t(v).t(segs).t(geom).t(sel).t(co);
    vsa_params(a, 4, 1, 1, 1, 2, 1, 0.0);
    CHECK_OK(run("vsa_select", a));
    CHECK_EQ(co.at(0), a7);
    CHECK_EQ(co.at(1), a7);
}

/* The gated epilogue rounds the attention to the output's dtype before the add:
 * out = bf16(bf16(o) + coarse gate). The same two tiles, both visible (sparsity 0), q 0, v rows
 * 1, 1 + 2^-7, 1, 1 + 2^-7 in both columns: o = 1 + 2^-8 everywhere, which bf16 rounds to 1 (a
 * tie, to even). coarse gate = 2^-8 then gives 1 + 2^-8, a tie, 1; -2^-8 gives 1 - 2^-8 =
 * 0.99609375 exactly. Added to the unrounded o they would give 1.0078125 and 1. Tile 1's coarse
 * 3 2^-4 in column 0 gives 1 + 3 2^-8, a tie, 1.015625: the row reads its own tile's coarse.
 * Without coarse and gate the output is bf16(o) = 1. */
TEST(attn_vsa_rounds_the_attention_before_the_gated_coarse_term) {
    const float a7 = 1.0078125f, e4 = 0.0625f;
    T q(RAD_BF16, {4, 2}); q.f({0, 0, 0, 0, 0, 0, 0, 0});
    T k(RAD_BF16, {4, 2}); k.f({0, 0, 0, 0, 0, 0, 0, 0});
    T v(RAD_BF16, {4, 2}); v.f({1, 1, a7, a7, 1, 1, a7, a7});
    T segs(RAD_I32, {2}); segs.n({0, 4});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 1, 1, 4);
    T sel(RAD_I32, {1, 2, 2}); sel.n({0, 1, 0, 1});
    T co(RAD_BF16, {1, 2, 2}); co.f({e4, e4, 3 * e4, e4});
    T gate(RAD_BF16, {4, 2}); gate.f({e4, -e4, e4, -e4, e4, -e4, e4, -e4});
    T o(RAD_BF16, {4, 2});
    A a; a.t(q).t(k).t(v).t(segs).t(geom).t(sel).t(co).t(gate).t(o);
    vsa_params(a, 4, 2, 1, 1, 2, 1, 0.0);
    CHECK_OK(run("attn_vsa", a));
    const float want[8] = { 1.0f, 0.99609375f, 1.0f, 0.99609375f,
                            1.015625f, 0.99609375f, 1.015625f, 0.99609375f };
    for (int i = 0; i < 8; ++i) CHECK_EQ(o.at(i), want[i]);

    T o2(RAD_BF16, {4, 2});
    A b; b.t(q).t(k).t(v).t(segs).t(geom).t(sel).tnull().tnull().t(o2);
    vsa_params(b, 4, 2, 1, 1, 2, 1, 0.0);
    CHECK_OK(run("attn_vsa", b));
    for (int i = 0; i < 8; ++i) CHECK_EQ(o2.at(i), 1.0f);
}

/* What both ops refuse, writing nothing: a last segment that is not the grid's F Hp Wp rows,
 * segments past the operands' rows, a sparsity of 1, and the optional pairs half given (coarse
 * without v, coarse without gate); attn_vsa also a `sel` row that is not k ascending video tiles
 * (RAD_E_INVAL) and either op a `sel` other than i32. */
TEST(vsa_ops_refuse_a_wrong_grid_a_bad_selection_and_half_a_pair) {
    T q(RAD_BF16, {4, 2}); q.f({1, 2, 3, 4, 5, 6, 7, 8});
    T k(RAD_BF16, {4, 2}); k.f({8, 7, 6, 5, 4, 3, 2, 1});
    T v(RAD_BF16, {4, 2}); v.f({1, 1, 2, 2, 3, 3, 4, 4});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 1, 1, 4);
    T co(RAD_BF16, {1, 2, 2}); co.f({1, 1, 1, 1});
    T gate(RAD_BF16, {4, 2}); gate.f({1, 1, 1, 1, 1, 1, 1, 1});
    auto attn = [&](const T& segs, const T& g, const T& sel, bool with_co, bool with_gate,
                    double sparsity) {
        T o(RAD_BF16, {4, 2}); o.f({-3, -3, -3, -3, -3, -3, -3, -3});
        const std::vector<uint8_t> before = o.mem;
        A a; a.t(q).t(k).t(v).t(segs).t(g).t(sel);
        if (with_co) a.t(co); else a.tnull();
        if (with_gate) a.t(gate); else a.tnull();
        a.t(o);
        vsa_params(a, 4, 2, 1, 1, 2, 1, sparsity);
        const int rc = run("attn_vsa", a);
        if (rc < 0) CHECK(o.mem == before);
        return rc;
    };
    T segs(RAD_I32, {2}); segs.n({0, 4});
    T good(RAD_I32, {1, 2, 2}); good.n({0, 1, 0, 1});
    CHECK_OK(attn(segs, geom, good, true, true, 0.0));

    T g3(RAD_I32, {RAD_VGEOM_N}); vsa_geom(g3, 1, 1, 3);
    CHECK_EQ(attn(segs, g3, good, true, true, 0.0), RAD_E_SHAPE);
    T s5(RAD_I32, {2}); s5.n({0, 5});
    CHECK_EQ(attn(s5, geom, good, true, true, 0.0), RAD_E_SHAPE);
    CHECK_EQ(attn(segs, geom, good, true, true, 1.0), RAD_E_SHAPE);
    CHECK_EQ(attn(segs, geom, good, true, false, 0.0), RAD_E_SHAPE);
    for (const std::vector<int64_t>& bad : { std::vector<int64_t>{ 1, 0, 0, 1 },
                                             std::vector<int64_t>{ 0, 1, 0, 2 },
                                             std::vector<int64_t>{ 0, 1, 1, 1 } }) {
        T sel(RAD_I32, {1, 2, 2}); sel.n(bad);
        CHECK_EQ(attn(segs, geom, sel, true, true, 0.0), RAD_E_INVAL);
    }
    T s64(RAD_I64, {1, 2, 2}); s64.n({0, 1, 0, 1});
    CHECK_EQ(attn(segs, geom, s64, true, true, 0.0), RAD_E_DTYPE);

    T sel(RAD_I32, {1, 2, 2}); sel.n({-7, -7, -7, -7});
    const std::vector<uint8_t> before = sel.mem;
    A a; a.t(q).t(k).tnull().t(segs).t(g3).t(sel).tnull();
    vsa_params(a, 4, 2, 1, 1, 2, 1, 0.5);
    CHECK_EQ(run("vsa_select", a), RAD_E_SHAPE);
    A b; b.t(q).t(k).tnull().t(segs).t(geom).t(sel).t(co);
    vsa_params(b, 4, 2, 1, 1, 2, 1, 0.5);
    CHECK_EQ(run("vsa_select", b), RAD_E_SHAPE);
    CHECK(sel.mem == before);
}

/* The top-CDF form over five one-row video tiles (a 1 x 1 x 5 grid), q 1, so tile j scores k[j]
 * and p is its softmax. Equal scores make p 0.2 each and the running sums 0.2, 0.4, 0.6, 0.8, 1
 * in ascending tile order: cdf 0.7 (cut 0.3) drops tile 0 and cdf 0.5 tiles 0 and 1, the lower
 * tiles first. Scores [3, 0, 0, 0, 0] put 0.834 on tile 0 and 0.0415 on each other, whose sums
 * stay under the 0.2 cut of cdf 0.8: tile 0 alone, then a 1 x 1 x 3 window adds the query tile's
 * neighbours along w (tile 4: 3 and 4). Rows end in -1 to k_cap. */
TEST(vsa_select_top_cdf_keeps_the_mass_ascending_and_the_window) {
    struct Case { float k[5]; double cdf; int64_t sta; int64_t row; int64_t want[6]; };
    static const Case kCases[] = {
        { { 1, 1, 1, 1, 1 }, 0.7, 0, 0, { 1, 2, 3, 4, -1, -1 } },
        { { 1, 1, 1, 1, 1 }, 0.5, 0, 2, { 2, 3, 4, -1, -1, -1 } },
        { { 3, 0, 0, 0, 0 }, 0.8, 0, 4, { 0, -1, -1, -1, -1, -1 } },
        { { 3, 0, 0, 0, 0 }, 0.8, 3, 4, { 0, 3, 4, -1, -1, -1 } },
        { { 3, 0, 0, 0, 0 }, 0.8, 3, 2, { 0, 1, 2, 3, -1, -1 } } };
    for (const Case& c : kCases) {
        T q(RAD_F32, {5, 1}); q.f({1, 1, 1, 1, 1});
        T k(RAD_F32, {5, 1}); k.f({c.k[0], c.k[1], c.k[2], c.k[3], c.k[4]});
        T segs(RAD_I32, {2}); segs.n({0, 5});
        T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 1, 1, 5);
        T sel(RAD_I32, {1, 5, 6}); sel.n(std::vector<int64_t>(30, -7));
        A a; a.t(q).t(k).tnull().t(segs).t(geom).t(sel).tnull();
        a.i("M", 5).i("head_dim", 1).i("tile_t", 1).i("tile_h", 1).i("tile_w", 1).i("patch", 1)
         .d("cdf", c.cdf).d("scale", 1.0);
        if (c.sta) a.i("sta_t", 1).i("sta_h", 1).i("sta_w", c.sta);
        CHECK_OK(run("vsa_select", a));
        for (int64_t s = 0; s < 6; ++s) CHECK_EQ(sel.iat(c.row * 6 + s), c.want[s]);
    }
}

/* The top-CDF form rounds as NABLA's bf16 reference does: ten tiles of equal score in bf16 have
 * p = bf16(0.1) = 0.10009765625, and the second running sum 0.2001953125 reaches the cut
 * bf16(1 - 0.8), which is the same value, so only tile 0 is dropped. The window is in tiles: a
 * 2 x 4 x 8 grid of 1 x 2 x 2 boxes (2 x 2 x 4 tiles) with a window of 1 x 1 x 3 around tile
 * (1, 1, 3) adds tile (1, 1, 2), 14, and nothing in frame 0. */
TEST(vsa_select_top_cdf_rounds_to_bf16_and_windows_in_tiles) {
    {
        T q(RAD_BF16, {10, 1}); q.f(std::vector<float>(10, 0.0f));
        T k(RAD_BF16, {10, 1}); k.f(std::vector<float>(10, 0.0f));
        T segs(RAD_I32, {2}); segs.n({0, 10});
        T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 1, 1, 10);
        T sel(RAD_I32, {1, 10, 10});
        A a; a.t(q).t(k).tnull().t(segs).t(geom).t(sel).tnull();
        a.i("M", 10).i("head_dim", 1).i("tile_t", 1).i("tile_h", 1).i("tile_w", 1).i("patch", 1)
         .d("cdf", 0.8);
        CHECK_OK(run("vsa_select", a));
        for (int64_t s = 0; s < 10; ++s) CHECK_EQ(sel.iat(9 * 10 + s), s < 9 ? s + 1 : -1);
    }
    /* q 0: every tile has p 1/16; cdf 0.01 keeps only the last tile in ascending order, 15. */
    T q(RAD_F32, {64, 1}); q.f(std::vector<float>(64, 0.0f));
    T k(RAD_F32, {64, 1}); k.f(std::vector<float>(64, 0.0f));
    T segs(RAD_I32, {2}); segs.n({0, 64});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 2, 4, 8);
    T sel(RAD_I32, {1, 16, 16});
    A a; a.t(q).t(k).tnull().t(segs).t(geom).t(sel).tnull();
    a.i("M", 64).i("head_dim", 1).i("tile_t", 1).i("tile_h", 2).i("tile_w", 2).i("patch", 1)
     .d("cdf", 0.01).i("sta_t", 1).i("sta_h", 1).i("sta_w", 3);
    CHECK_OK(run("vsa_select", a));
    const int64_t want[16] = { 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    for (int64_t s = 0; s < 16; ++s) CHECK_EQ(sel.iat(15 * 16 + s), want[s]);
}

/* attn_vsa without `sparsity` reads rows of any length ended by -1. Over the small geometry with
 * q 0 a row's output is the mean of v = row index over what it sees: tile 2 selecting [9, 4]
 * sees the prefix (sum 351), tile 4's 16 rows (sum 1744) and tile 9's 6 (sum 1305): 3400 / 49;
 * tile 9 selecting nothing sees the prefix alone, 13. A tile after a -1, a descending row, a
 * prefix tile or -2 are refused; with `sparsity` a -1 is refused too. */
TEST(attn_vsa_reads_padded_rows) {
    const int64_t R = kVsaRows;
    std::vector<float> rows((size_t)R);
    for (int64_t r = 0; r < R; ++r) rows[(size_t)r] = (float)r;
    T q(RAD_F32, {R, 1}); q.f(std::vector<float>((size_t)R, 0.0f));
    T k(RAD_F32, {R, 1}); k.f(std::vector<float>((size_t)R, 0.0f));
    T v(RAD_F32, {R, 1}); v.f(rows);
    T segs(RAD_I32, {4}); segs.n({0, 13, 27, R});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 6, 10, 14);
    std::vector<int64_t> pad(30, -1);
    for (int64_t i = 2; i < 9; ++i) pad[(size_t)(i * 3)] = 2;
    pad[6] = 4; pad[7] = 9;
    auto attn = [&](const std::vector<int64_t>& row, T& o, bool sparsity) {
        T sel(RAD_I32, {1, 10, 3}); sel.n(row);
        A a; a.t(q).t(k).t(v).t(segs).t(geom).t(sel).tnull().tnull().t(o);
        a.i("M", R).i("head_dim", 1).i("tile_t", 4).i("tile_h", 4).i("tile_w", 4).i("patch", 2);
        if (sparsity) a.d("sparsity", 0.9);
        return run("attn_vsa", a);
    };
    T o(RAD_F32, {R, 1});
    CHECK_OK(attn(pad, o, false));
    CHECK_NEAR(o.at(27), 3400.0f / 49.0f, 1e-4);
    CHECK_NEAR(o.at(236), 13.0f, 1e-4);
    CHECK_NEAR(o.at(0), 118.0f, 1e-4);
    for (auto [slot, value] : { std::pair<int, int64_t>{ 11, 5 }, { 8, 5 }, { 7, 3 }, { 7, 1 }, { 8, -2 } }) {
        std::vector<int64_t> bad = pad;
        bad[(size_t)slot] = value;
        T o2(RAD_F32, {R, 1});
        CHECK_EQ(attn(bad, o2, false), RAD_E_INVAL);
    }
    T o3(RAD_F32, {R, 1});
    CHECK_EQ(attn(pad, o3, true), RAD_E_INVAL);
}

/* What the top-CDF form refuses: both or neither of `sparsity` and `cdf`, a cdf outside (0, 1],
 * the coarse branch, a window without `cdf` or with a missing extent (RAD_E_INVAL); and a k_cap
 * short of V (RAD_E_SHAPE). */
TEST(vsa_select_top_cdf_refuses_a_mixed_mode) {
    T q(RAD_F32, {4, 1}); q.f({1, 1, 1, 1});
    T v(RAD_F32, {4, 1}); v.f({1, 1, 1, 1});
    T segs(RAD_I32, {2}); segs.n({0, 4});
    T geom(RAD_I32, {RAD_VGEOM_N}); vsa_geom(geom, 1, 1, 4);
    auto select = [&](int64_t kc, bool coarse, auto&& with) {
        T sel(RAD_I32, {1, 4, kc});
        T co(RAD_F32, {1, 4, 1});
        A a; a.t(q).t(q);
        if (coarse) a.t(v); else a.tnull();
        a.t(segs).t(geom).t(sel);
        if (coarse) a.t(co); else a.tnull();
        a.i("M", 4).i("head_dim", 1).i("tile_t", 1).i("tile_h", 1).i("tile_w", 1).i("patch", 1);
        with(a);
        return run("vsa_select", a);
    };
    CHECK_OK(select(4, false, [](A& a) { a.d("cdf", 0.9).i("sta_t", 1).i("sta_h", 1).i("sta_w", 1); }));
    CHECK_EQ(select(4, false, [](A& a) { a.d("cdf", 0.9).d("sparsity", 0.5); }), RAD_E_INVAL);
    CHECK_EQ(select(4, false, [](A&) {}), RAD_E_INVAL);
    CHECK_EQ(select(4, false, [](A& a) { a.d("cdf", 0.0); }), RAD_E_INVAL);
    CHECK_EQ(select(4, false, [](A& a) { a.d("cdf", 1.5); }), RAD_E_INVAL);
    CHECK_EQ(select(4, true, [](A& a) { a.d("cdf", 0.9); }), RAD_E_INVAL);
    CHECK_EQ(select(4, false, [](A& a) { a.d("sparsity", 0.5).i("sta_t", 1).i("sta_h", 1).i("sta_w", 1); }),
             RAD_E_INVAL);
    CHECK_EQ(select(4, false, [](A& a) { a.d("cdf", 0.9).i("sta_t", 1).i("sta_w", 1); }), RAD_E_INVAL);
    CHECK_EQ(select(3, false, [](A& a) { a.d("cdf", 0.9); }), RAD_E_SHAPE);
}

/* ================================================================== the audio vocoder
 * BigVGAN's forms (MiniMax-H3's audio decoder). */

/* conv_t1d at kernel 9, stride 5, pad 2: output row o sums x[i] w[o + 2 - 5 i] over the rows with
 * 0 <= o + 2 - 5 i < 9, the bias first. PyTorch's ConvTranspose1d(1, 1, 9, 5, padding 2) over
 * [1, 10] is the full [1, 2, 3, 4, 5, 16, 27, 38, 49, 50, 60, 70, 80, 90] cropped by 2 a side.
 * The second sequence ([100]) reads only itself. Kernel 12 at stride 2 pads 5, past a stride:
 * [1, 10] gives the full product's rows 5..8, [6 + 40, 7 + 50, 8 + 60, 9 + 70]. */
TEST(conv_t1d_takes_any_kernel_of_at_least_a_stride) {
    T x(RAD_F32, {3, 1}); x.f({1, 10, 100});
    T w(RAD_F32, {1, 1, 9}); w.f({1, 2, 3, 4, 5, 6, 7, 8, 9});
    T b(RAD_F32, {1}); b.f({0.5f});
    T cu(RAD_I32, {3}); cu.n({0, 2, 3});
    T y(RAD_F32, {15, 1});
    A a; a.t(x).t(w).t(b).t(cu).t(y).i("M", 3).i("cin", 1).i("cout", 1).i("stride", 5)
          .i("k", 9).s("dtype", "f32");
    CHECK_OK(run("conv_t1d", a));
    const float want[15] = { 3.5f, 4.5f, 5.5f, 16.5f, 27.5f, 38.5f, 49.5f, 50.5f, 60.5f, 70.5f,
                             300.5f, 400.5f, 500.5f, 600.5f, 700.5f };
    for (int i = 0; i < 15; ++i) CHECK_EQ(y.at(i), want[i]);

    T x2(RAD_F32, {2, 1}); x2.f({1, 10});
    T w2(RAD_F32, {1, 1, 12}); w2.f({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    T b2(RAD_F32, {1}); b2.f({0});
    T cu2(RAD_I32, {2}); cu2.n({0, 2});
    T y2(RAD_F32, {4, 1});
    CHECK_OK(run("conv_t1d", A().t(x2).t(w2).t(b2).t(cu2).t(y2).i("M", 2).i("cin", 1).i("cout", 1).i("stride", 2)
          .i("k", 12).s("dtype", "f32")));
    CHECK_EQ(y2.at(0), 46.0f); CHECK_EQ(y2.at(1), 57.0f);
    CHECK_EQ(y2.at(2), 68.0f); CHECK_EQ(y2.at(3), 79.0f);

    /* A kernel short of a stride, and k - stride odd with no pad to break the tie, are refused. */
    CHECK_EQ(run("conv_t1d", A().t(x2).t(w2).t(b2).t(cu2).t(y2).i("M", 2).i("cin", 1).i("cout", 1).i("stride", 4)
          .i("k", 3).s("dtype", "f32")), RAD_E_SHAPE);
    CHECK_EQ(run("conv_t1d", A().t(x2).t(w2).t(b2).t(cu2).t(y2).i("M", 2).i("cin", 1).i("cout", 1).i("stride", 2)
          .i("k", 5).s("dtype", "f32")), RAD_E_SHAPE);
}

/* conv1d's strided form (a DAC encoder's downsample): kernel 2 stride, pad stride / 2, one
 * sequence. x rows [1 .. 8], w [1, 2, 3, 4], stride 2, pad 1: output row m reads
 * x[2m - 1 + t] (zeros outside [0, 8)): 20, 40, 60, 44 — 8 rows halve to exactly 4. */
TEST(conv1d_strided_downsamples_one_sequence) {
    T x(RAD_BF16, {8, 1}); x.f({1, 2, 3, 4, 5, 6, 7, 8});
    T w(RAD_BF16, {1, 1, 4}); w.f({1, 2, 3, 4});
    T cu(RAD_I32, {2}); cu.n({0, 8});
    T y(RAD_BF16, {4, 1});
    A a; a.t(x).t(w).t(cu).tnull().t(y).tnull().i("M", 8).i("cin", 1).i("cout", 1).i("k", 4)
          .i("dil", 1).i("stride", 2).i("pad", 1).s("dtype", "bf16");
    CHECK_OK(run("conv1d", a));
    CHECK_EQ(y.at(0), 20.0f); CHECK_EQ(y.at(1), 40.0f);
    CHECK_EQ(y.at(2), 60.0f); CHECK_EQ(y.at(3), 44.0f);

    /* The refusals: `pad` without a stride, a stride without `pad`, a stride over more than
     * one sequence, a y that is not the formula's rows, and a stride on the f32 rows. */
    CHECK_EQ(run("conv1d", A().t(x).t(w).t(cu).tnull().t(y).tnull().i("M", 8).i("cin", 1).i("cout", 1).i("k", 4)
           .i("dil", 1).i("pad", 1).s("dtype", "bf16")), RAD_E_SHAPE);
    CHECK_EQ(run("conv1d", A().t(x).t(w).t(cu).tnull().t(y).tnull().i("M", 8).i("cin", 1).i("cout", 1).i("k", 4)
           .i("dil", 1).i("stride", 2).s("dtype", "bf16")), RAD_E_SHAPE);
    T cu2(RAD_I32, {3}); cu2.n({0, 4, 8});
    CHECK_EQ(run("conv1d", A().t(x).t(w).t(cu2).tnull().t(y).tnull().i("M", 8).i("cin", 1).i("cout", 1).i("k", 4)
           .i("dil", 1).i("stride", 2).i("pad", 1).s("dtype", "bf16")), RAD_E_SHAPE);
    T y5(RAD_BF16, {5, 1});
    CHECK_EQ(run("conv1d", A().t(x).t(w).t(cu).tnull().t(y5).tnull().i("M", 8).i("cin", 1).i("cout", 1).i("k", 4)
           .i("dil", 1).i("stride", 2).i("pad", 1).s("dtype", "bf16")), RAD_E_SHAPE);
    T xf(RAD_F32, {8, 1}); xf.f({1, 2, 3, 4, 5, 6, 7, 8});
    T wf(RAD_F32, {1, 1, 4}); wf.f({1, 2, 3, 4});
    T yf(RAD_F32, {4, 1});
    CHECK_EQ(run("conv1d", A().t(xf).t(wf).t(cu).tnull().t(yf).tnull().i("M", 8).i("cin", 1).i("cout", 1).i("k", 4)
           .i("dil", 1).i("stride", 2).i("pad", 1).s("dtype", "f32")), RAD_E_DTYPE);
}

/* conv1d `act` clamp: min(max(y, -1), 1) after the bias. */
TEST(conv1d_act_clamp_bounds_the_output) {
    T x(RAD_F32, {4, 1}); x.f({0.5f, 2, -3, -1});
    T w(RAD_F32, {1, 1, 1}); w.f({1});
    T cu(RAD_I32, {2}); cu.n({0, 4});
    T y(RAD_F32, {4, 1});
    T b(RAD_F32, {1}); b.f({0.25f});
    A a; a.t(x).t(w).t(cu).tnull().t(y).t(b).i("M", 4).i("cin", 1).i("cout", 1).i("k", 1)
          .i("dil", 1).s("act", "clamp").s("dtype", "f32");
    CHECK_OK(run("conv1d", a));
    CHECK_EQ(y.at(0), 0.75f); CHECK_EQ(y.at(1), 1.0f);
    CHECK_EQ(y.at(2), -1.0f); CHECK_EQ(y.at(3), -0.75f);
}

/* conv1d `stride`: Fish Audio's causal downsampling conv (modded_dac.py, CausalConvNet), the reach
 * k less the stride padded on the left. k 4, stride 2 over [1..8] pads 2: windows [0 0 1 2],
 * [1 2 3 4], [3 4 5 6], [5 6 7 8] against taps 1, 10, 100, 1000 are 2100, 4321, 6543, 8765. A
 * second sequence [1 2 3 4] starts its own padding; a bound that is not a whole stride, and a
 * stride on the symmetric form, are refused. `cu_div` reads the same bounds in samples. */
TEST(conv1d_stride_downsamples_each_sequence_causally) {
    T x(RAD_F32, {12, 1}); x.f({1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4});
    T w(RAD_F32, {1, 1, 4}); w.f({1, 10, 100, 1000});
    T cu(RAD_I32, {3}); cu.n({0, 8, 12});
    T y(RAD_F32, {6, 1});
    A a; a.t(x).t(w).t(cu).tnull().t(y).i("M", 12).i("cin", 1).i("cout", 1).i("k", 4)
          .i("dil", 1).i("causal", 1).i("stride", 2).s("dtype", "f32");
    CHECK_OK(run("conv1d", a));
    CHECK_EQ(y.at(0), 2100.0f); CHECK_EQ(y.at(1), 4321.0f);
    CHECK_EQ(y.at(2), 6543.0f); CHECK_EQ(y.at(3), 8765.0f);
    CHECK_EQ(y.at(4), 2100.0f); CHECK_EQ(y.at(5), 4321.0f);
    T cu2(RAD_I32, {3}); cu2.n({0, 7, 12});
    CHECK_EQ(run("conv1d", A().t(x).t(w).t(cu2).tnull().t(y).i("M", 12).i("cin", 1).i("cout", 1).i("k", 4)
          .i("dil", 1).i("causal", 1).i("stride", 2).s("dtype", "f32")), RAD_E_SHAPE);
    T w3(RAD_F32, {1, 1, 3}); w3.f({1, 1, 1});
    CHECK_EQ(run("conv1d", A().t(x).t(w3).t(cu).tnull().t(y).i("M", 12).i("cin", 1).i("cout", 1).i("k", 3)
          .i("dil", 1).i("stride", 2).s("dtype", "f32")), RAD_E_SHAPE);
    /* The same bounds in units of 4 rows (samples, 4 a row): the same rows; a bound that is not
     * a whole number of strides in rows is refused. */
    T y2(RAD_F32, {6, 1});
    T cu4(RAD_I32, {3}); cu4.n({0, 32, 48});
    CHECK_OK(run("conv1d", A().t(x).t(w).t(cu4).tnull().t(y2).i("M", 12).i("cin", 1).i("cout", 1).i("k", 4)
          .i("dil", 1).i("causal", 1).i("stride", 2).i("cu_div", 4).s("dtype", "f32")));
    for (int64_t i = 0; i < 6; ++i) CHECK_EQ(y2.at(i), y.at(i));
    T cu6(RAD_I32, {3}); cu6.n({0, 28, 48});
    A e; e.t(x).t(w).t(cu6).tnull().t(y2).i("M", 12).i("cin", 1).i("cout", 1).i("k", 4)
          .i("dil", 1).i("causal", 1).i("stride", 2).i("cu_div", 4).s("dtype", "f32");
    CHECK_EQ(run("conv1d", e), RAD_E_SHAPE);
}

/* vq_encode by hand. in_w scales the first channel by 2; codebook rows 0 and 2 point the same way
 * (a cosine tie, so the lower index), row 1 the other; out_w the identity and out_b
 * [0.5, -0.5]. Row [4, 1]: e [8, 1], code 0, x - [1.5, -0.5] = [2.5, 1.5]. Row [-1, 3]: e [-2, 3],
 * code 1, x - [0.5, 1.5] = [-1.5, 1.5]. Row [0, 0]: e 0, every cosine 0, code 0. */
TEST(vq_encode_takes_the_nearest_code_by_cosine_and_leaves_the_residual) {
    T x(RAD_F32, {3, 2}); x.f({4, 1, -1, 3, 0, 0});
    T iw(RAD_F32, {2, 2}); iw.f({2, 0, 0, 1});
    T ib(RAD_F32, {2}); ib.f({0, 0});
    T cb(RAD_F32, {3, 2}); cb.f({1, 0, 0, 2, 3, 0});
    T ow(RAD_F32, {2, 2}); ow.f({1, 0, 0, 1});
    T ob(RAD_F32, {2}); ob.f({0.5f, -0.5f});
    T codes(RAD_I32, {3}); codes.n({-1, -1, -1});
    CHECK_OK(run("vq_encode", A().t(x).t(iw).t(ib).t(cb).t(ow).t(ob).t(codes).i("M", 3).i("n", 2).i("dim", 2)
          .i("bins", 3).s("dtype", "f32")));
    CHECK_EQ(codes.iat(0), 0); CHECK_EQ(codes.iat(1), 1); CHECK_EQ(codes.iat(2), 0);
    CHECK_EQ(x.at(0), 2.5f); CHECK_EQ(x.at(1), 1.5f);
    CHECK_EQ(x.at(2), -1.5f); CHECK_EQ(x.at(3), 1.5f);
    CHECK_EQ(x.at(4), -1.5f); CHECK_EQ(x.at(5), 0.5f);
    CHECK_EQ(run("vq_encode", A().t(x).t(iw).t(ib).t(cb).t(ow).t(ob).t(codes).i("M", 3).i("n", 2).i("dim", 2)
          .i("bins", 4).s("dtype", "f32")), RAD_E_SHAPE);
}

TEST(breeze_euclidean_quantisation_preserves_distance_and_tie_order) {
    T x(RAD_F32, {3, 2}); x.f({4, 0, 2, 0, 0, 3});
    T cb(RAD_F32, {3, 2}); cb.f({1, 0, 3, 0, 0, 2});
    T codes(RAD_I32, {3});
    A a; a.t(x).t(cb).t(codes).i("M", 3).i("n", 2).i("bins", 3).s("dtype", "f32");
    CHECK_OK(run("vq_euclidean", a));
    /* Cosine would choose 0 for [4, 0]; Euclidean must choose the longer centroid 1.
     * [2, 0] is exactly equidistant from 0 and 1 and chooses the lower index. */
    CHECK_EQ(codes.iat(0), 1); CHECK_EQ(codes.iat(1), 0); CHECK_EQ(codes.iat(2), 2);
    CHECK_EQ(x.at(0), 1.0f); CHECK_EQ(x.at(1), 0.0f);
    CHECK_EQ(x.at(2), 1.0f); CHECK_EQ(x.at(3), 0.0f);
    CHECK_EQ(x.at(4), 0.0f); CHECK_EQ(x.at(5), 1.0f);
    CHECK_OK(run("vq_euclidean", a));  /* next residual step, not the original vector */
    CHECK_EQ(codes.iat(0), 0); CHECK_EQ(codes.iat(1), 0); CHECK_EQ(codes.iat(2), 2);
    CHECK_EQ(run("vq_euclidean", A().t(x).t(cb).t(codes).i("M", 3).i("n", 2).i("bins", 4).s("dtype", "f32")), RAD_E_SHAPE);
}

TEST(breeze_elu_has_unit_alpha_and_works_in_place) {
    T x(RAD_F32, {4, 1}); x.f({-1, 0, 2, -100});
    CHECK_OK(run("elu", A().t(x).t(x).i("M", 4).i("n", 1).s("dtype", "f32")));
    CHECK(std::abs(x.at(0) - (-0.6321205588f)) < 1e-7f);
    CHECK_EQ(x.at(1), 0.0f); CHECK_EQ(x.at(2), 2.0f); CHECK_EQ(x.at(3), -1.0f);
}

TEST(breeze_downsample_replication_is_a_prefix_and_crop) {
    /* Original [1, 2, 3, 4], replicate left pad of 2 -> [1, 1, 1, 2, 3, 4].
     * An ordinary causal conv on the prefixed input gives one extra leading row. */
    T x(RAD_F32, {6, 1}); x.f({1, 1, 1, 2, 3, 4});
    T w(RAD_F32, {1, 1, 4}); w.f({1, 10, 100, 1000});
    T cu(RAD_I32, {2}); cu.n({0, 6});
    T y(RAD_F32, {3, 1});
    A a; a.t(x).t(w).t(cu).tnull().t(y).i("M", 6).i("cin", 1).i("cout", 1).i("k", 4)
          .i("dil", 1).i("causal", 1).i("stride", 2).s("dtype", "f32");
    CHECK_OK(run("conv1d", a));
    CHECK_EQ(y.at(1), 2111.0f); CHECK_EQ(y.at(2), 4321.0f);
}

/* snake_aa's paddings, with the activation the identity (alpha 0: sin(0 u) = 0). Ratio 2, filters
 * of 4: P = 1. Sequence [10, 20, 40] pads to [10, 10, 20, 40, 40]; the transposed f_up [1, 2, 3, 4]
 * gives [10, 20, 40, 60, 50, 80, 100, 160, 160, 240, 120, 160], doubled and cropped by 3 a side:
 * u [120, 100, 160, 200, 320, 320]. u pads 1 left and 2 right, [120, 120, 100, 160, 200, 320,
 * 320, 320, 320], and f_down [1, 2, 3, 4] at stride 2 gives 1300, 2300, 3080. The one-row
 * sequence [5] pads to [5, 5, 5], u [60, 40], [60, 60, 40, 40, 40]: 460. */
TEST(snake_aa_pads_each_sequence_by_replication) {
    T x(RAD_F32, {4, 1}); x.f({10, 20, 40, 5});
    T al(RAD_F32, {1}); al.f({0});
    T be(RAD_F32, {1}); be.f({1});
    T fu(RAD_F32, {1, 1, 4}); fu.f({1, 2, 3, 4});
    T fd(RAD_F32, {1, 1, 4}); fd.f({1, 2, 3, 4});
    T cu(RAD_I32, {3}); cu.n({0, 3, 4});
    T y(RAD_F32, {4, 1});
    A a; a.t(x).t(al).t(be).t(fu).t(fd).t(cu).t(y).i("M", 4).i("n", 1).i("ratio", 2).i("k", 4)
          .s("dtype", "f32");
    CHECK_OK(run("snake_aa", a));
    CHECK_EQ(y.at(0), 1300.0f); CHECK_EQ(y.at(1), 2300.0f);
    CHECK_EQ(y.at(2), 3080.0f); CHECK_EQ(y.at(3), 460.0f);
}

/* snake_aa's SnakeBeta with `log` 1: alpha = beta = 0 read as e^0 = 1, so a = u + sin(u)^2. A
 * constant 0.125 upsamples by f_up [1, 2, 3, 4] to u alternating 2 (2 + 4) 0.125 = 1.5 and
 * 2 (1 + 3) 0.125 = 1.0; f_down 0.25 each is the mean of four. In f32 steps: 2.2982655,
 * 2.1015348, 1.9048042. */
TEST(snake_aa_applies_snakebeta_between_the_filters) {
    T x(RAD_F32, {3, 1}); x.f({0.125f, 0.125f, 0.125f});
    T al(RAD_F32, {1}); al.f({0});
    T be(RAD_F32, {1}); be.f({0});
    T fu(RAD_F32, {1, 1, 4}); fu.f({1, 2, 3, 4});
    T fd(RAD_F32, {1, 1, 4}); fd.f({0.25f, 0.25f, 0.25f, 0.25f});
    T cu(RAD_I32, {2}); cu.n({0, 3});
    T y(RAD_F32, {3, 1});
    A a; a.t(x).t(al).t(be).t(fu).t(fd).t(cu).t(y).i("M", 3).i("n", 1).i("ratio", 2).i("k", 4)
          .i("log", 1).s("dtype", "f32");
    CHECK_OK(run("snake_aa", a));
    check_near(y, {2.2982655f, 2.1015348f, 1.9048042f}, 1e-6);
}

/* ================================================================== the QSA indexer and dflash_conv
 * docs/OPS.md "Sparse attention (QSA)" and "Draft heads". */

/* qsa_score: per block, the relus of each head's dot summed over heads, over sqrt(n); a negative
 * page id scores -inf; blocks at or past nc and rows outside every sequence are not written. Block
 * 1's heads dot to -1 and 2: relu-then-sum gives 2, sum-then-relu would give 1. */
TEST(qsa_score_sums_per_head_relus_and_marks_absent_pages) {
    const int64_t n = 2, heads = 2;
    T q(RAD_BF16, {2, heads * n}); q.f({1, 0, 0, 1, 9, 9, 9, 9});
    T bk(RAD_BF16, {3, n}); bk.f({1, 1, -1, 2, 3, -5});
    T bt(RAD_I32, {1, 4}); bt.n({0, 1, -1, 2});
    T cu(RAD_I32, {2}); cu.n({0, 1});
    T nc(RAD_I32, {1}); nc.n({3});
    T sc(RAD_F32, {2, 4}); sc.f({99, 99, 99, 99, 99, 99, 99, 99});
    A a; a.t(q).t(bk).t(bt).t(cu).t(nc).t(sc).i("M", 2).i("n", n).i("heads", heads)
          .i("blocks", 4).i("seqs", 1).s("dtype", "bf16");
    CHECK_OK(run("qsa_score", a));
    const float r2 = 2.0f / std::sqrt(2.0f);
    CHECK_EQ(sc.at(0), r2);
    CHECK_EQ(sc.at(1), r2);
    CHECK(std::isinf(sc.at(2)) && sc.at(2) < 0);
    CHECK_EQ(sc.at(3), 99.0f);                       /* past nc */
    for (int i = 4; i < 8; ++i) CHECK_EQ(sc.at(i), 99.0f);   /* row 1 is in no sequence */
}

namespace {
/* One qsa_select call over a single sequence: returns sel (topk + 1), nsel and seqused per row. */
struct Sel { std::vector<int64_t> sel, nsel, su; };
Sel qsa_select_run(const std::vector<float>& score, int64_t nb, const std::vector<int64_t>& bt,
                   int64_t nc, const std::vector<int64_t>& pos, int64_t topk, int64_t ratio) {
    const int64_t M = (int64_t)pos.size();
    T sc(RAD_F32, {M, nb}); sc.f(score);
    T tb(RAD_I32, {1, (int64_t)bt.size()}); tb.n(bt);
    T ncs(RAD_I32, {1}); ncs.n({nc});
    T po(RAD_I32, {M}); po.n(pos);
    T cu(RAD_I32, {2}); cu.n({0, M});
    T se(RAD_I32, {M, topk + 1}), ns(RAD_I32, {M}), su(RAD_I32, {M});
    A a; a.t(sc).t(tb).t(ncs).t(po).t(cu).t(se).t(ns).t(su).i("M", M).i("blocks", nb)
          .i("topk", topk).i("ratio", ratio).i("seqs", 1);
    Sel r;
    if (run("qsa_select", a) != RAD_OK) return r;
    for (int64_t i = 0; i < M * (topk + 1); ++i) r.sel.push_back(se.iat(i));
    for (int64_t i = 0; i < M; ++i) { r.nsel.push_back(ns.iat(i)); r.su.push_back(su.iat(i)); }
    return r;
}
}  /* namespace */

/* qsa_select takes the blocks above the topk-th score in block order, then ties at it in block
 * order (lower index first), never a dead page, then the partial page when the query is not on a
 * block's last token; -1 pads to topk + 1, and seqused is the attention length over the table. */
TEST(qsa_select_orders_above_then_ties_and_appends_the_partial_page) {
    const float ninf = -INFINITY;
    /* Scores 3 6 5 1 5 and a dead block; topk 2: block 2 (6), then the first tie at 5 (block 1). */
    const std::vector<float> s1 = { 3, 5, 6, 1, 5, 100, ninf };
    const std::vector<int64_t> bt = { 10, 11, 12, 13, 14, -1, 16 };
    Sel r = qsa_select_run(s1, 7, bt, 6, { 25 }, 2, 4);
    REQUIRE_EQ(r.sel.size(), (size_t)3);
    CHECK_EQ(r.sel[0], 12LL); CHECK_EQ(r.sel[1], 11LL);
    CHECK_EQ(r.sel[2], 16LL);                        /* partial page: (25 + 1) % 4 != 0 */
    CHECK_EQ(r.nsel[0], 3LL);
    CHECK_EQ(r.su[0], 2LL * 4 + 25 % 4 + 1);

    /* All ties: the lower blocks win. */
    const std::vector<float> s2 = { 3, 5, 5, 1, 5, 0, 0 };
    r = qsa_select_run(s2, 7, bt, 6, { 23 }, 2, 4);
    REQUIRE_EQ(r.sel.size(), (size_t)3);
    CHECK_EQ(r.sel[0], 11LL); CHECK_EQ(r.sel[1], 12LL);
    CHECK_EQ(r.sel[2], -1LL);                        /* 23 is a block's last token: no partial */
    CHECK_EQ(r.su[0], 2LL * 4);

    /* The query's own bound: at position 7 only blocks 0 and 1 are in its past. */
    r = qsa_select_run(s1, 7, bt, 6, { 7 }, 4, 4);
    REQUIRE_EQ(r.sel.size(), (size_t)5);
    CHECK_EQ(r.sel[0], 10LL); CHECK_EQ(r.sel[1], 11LL);
    CHECK_EQ(r.sel[2], -1LL); CHECK_EQ(r.sel[4], -1LL);
    CHECK_EQ(r.nsel[0], 2LL);
    CHECK_EQ(r.su[0], 1LL * 4 + 3 + 1);
}

/* At or below the exactness bound (every complete block fits in topk) a row at the end of its
 * sequence's context selects the head of the block table, in table order, then the partial page,
 * and its seqused is the context's length, whatever the blocks score. The attention block issues
 * such a row over the sequence's own table and length and the indexer selects nothing
 * (AttnGatedQ::qsa_use, docs/QSA.md "Below the bound"); this is the equality that rests on. */
TEST(qsa_select_below_the_bound_is_the_block_table_and_the_context_length) {
    const int64_t ratio = 4, topk = 8, nb = 12;
    std::vector<int64_t> bt;
    for (int64_t b = 0; b < nb; ++b) bt.push_back(100 + 7 * ((b * 5) % nb));   /* scattered pages */
    uint32_t g = 12345;
    for (int64_t p = 0; p <= topk * ratio + ratio - 2; ++p) {       /* every position up to the bound */
        for (int variant = 0; variant < 3; ++variant) {
            std::vector<float> sc((size_t)nb);
            for (int64_t b = 0; b < nb; ++b) {
                g = g * 1664525u + 1013904223u;
                /* scores as they come: positive, equal ones, and exact zeros (a relu's) */
                sc[(size_t)b] = variant == 0 ? (float)((g >> 20) % 7) * 0.25f
                              : variant == 1 ? 0.0f : 3.5f;
            }
            const int64_t n = (p + 1) / ratio;                      /* complete blocks, this row's */
            const Sel r = qsa_select_run(sc, nb, bt, n, { p }, topk, ratio);
            REQUIRE_EQ(r.sel.size(), (size_t)(topk + 1));
            const int64_t pages = (p + ratio) / ratio;              /* ceil((p + 1) / ratio) */
            CHECK_EQ(r.nsel[0], pages);
            CHECK_EQ(r.su[0], p + 1);
            for (int64_t i = 0; i <= topk; ++i)
                CHECK_EQ(r.sel[(size_t)i], i < pages ? bt[(size_t)i] : -1LL);
        }
    }
}

/* The rows of a chain verify or a prefill chunk at or below the bound select the same bytes
 * whatever they score -- here over a plane of zeros against random scores: every row its own
 * complete blocks in table order, the partial page, the count and seqused. The sparse attention of
 * such a step (between 1025 and 2047 tokens of context a multi-row step is the sparse row a query)
 * therefore reads, at every layer, the selection the pass's first full-attention layer issued
 * (QsaIndexer::step, kQsaOnce). The last positions put a row on exactly `topk` blocks plus a
 * partial page. */
TEST(qsa_select_of_a_chains_rows_over_a_constant_plane_is_the_scored_selection_below_the_bound) {
    const int64_t ratio = 4, topk = 8, nb = 16, M = 4;
    std::vector<int64_t> bt;
    for (int64_t b = 0; b < nb; ++b) bt.push_back(200 + 3 * ((b * 7) % nb));   /* scattered pages */
    uint32_t g = 777;
    int partial_at_topk = 0;
    for (int64_t p0 = 0; p0 + M - 1 <= topk * ratio + ratio - 2; ++p0) {
        std::vector<int64_t> pos;
        for (int64_t j = 0; j < M; ++j) pos.push_back(p0 + j);
        const int64_t nc = (pos.back() + 1) / ratio;                /* the sequence's, after the step */
        std::vector<float> sc((size_t)(M * nb));
        for (auto& v : sc) { g = g * 1664525u + 1013904223u; v = (float)((g >> 20) % 5) * 0.5f; }
        const Sel scored = qsa_select_run(sc, nb, bt, nc, pos, topk, ratio);
        const Sel flat = qsa_select_run(std::vector<float>((size_t)(M * (topk + 1)), 0.0f), topk + 1,
                                        bt, nc, pos, topk, ratio);
        REQUIRE_EQ(scored.sel.size(), (size_t)(M * (topk + 1)));
        REQUIRE_EQ(flat.sel.size(), scored.sel.size());
        CHECK(flat.sel == scored.sel);
        CHECK(flat.nsel == scored.nsel);
        CHECK(flat.su == scored.su);
        for (int64_t j = 0; j < M; ++j) {
            CHECK_EQ(flat.su[(size_t)j], pos[(size_t)j] + 1);
            if ((pos[(size_t)j] + 1) / ratio == topk && flat.nsel[(size_t)j] == topk + 1) ++partial_at_topk;
        }
    }
    CHECK(partial_at_topk > 0);
}

/* ================================================================== kv_resolve
 * The residency map of a streamed group: selected block ids in, ring slots out, a block copied in
 * from the host mirror when it is not resident (docs/OPS.md "kv_resolve",
 * docs/KV-STREAMING.md §3.4). */
namespace {
/* One pool's worth of state. A block's bytes in the mirror are `10 * b + i` for i < block_bytes, so
 * a copied block is recognisable byte by byte; a slot nothing wrote holds NOB (a marker, not a
 * block's bytes). */
enum { kKvNob = 0xEE };
struct KVF {
    const int64_t M, blocks, slots, pitch, bbytes;
    T sel, nsel, res, sblk, sst, ctl, host, pool;

    KVF(int64_t M_, int64_t blocks_, int64_t slots_, int64_t pitch_, int64_t bbytes_)
        : M(M_), blocks(blocks_), slots(slots_), pitch(pitch_), bbytes(bbytes_),
          sel(RAD_I32, {M, pitch}), nsel(RAD_I32, {M}), res(RAD_I32, {blocks_}),
          sblk(RAD_I32, {slots_}), sst(RAD_I32, {slots_, 2}), ctl(RAD_I32, {16}),
          host(RAD_U8, {blocks_, bbytes_}), pool(RAD_U8, {slots_, bbytes_}) {}

    void fill_host() {
        for (int64_t b = 0; b < blocks; ++b)
            for (int64_t i = 0; i < bbytes; ++i)
                host.mem[(size_t)(b * bbytes + i)] = (uint8_t)(10 * b + i);
    }
    /* The pool as a resident block leaves it, and a slot no block occupies. */
    void put(int64_t s, int64_t b) {
        for (int64_t i = 0; i < bbytes; ++i)
            pool.mem[(size_t)(s * bbytes + i)] = (uint8_t)(10 * b + i);
    }
    void clear_slot(int64_t s) {
        for (int64_t i = 0; i < bbytes; ++i) pool.mem[(size_t)(s * bbytes + i)] = (uint8_t)kKvNob;
    }
    /* Fill the host mirror and bind slots 0..slots-1 to consecutive blocks starting at b0. */
    void map_seq(int64_t b0) {
        fill_host();
        std::vector<int64_t> r((size_t)blocks, -1), sb((size_t)slots);
        for (int64_t s = 0; s < slots; ++s) { put(s, b0 + s); r[(size_t)(b0 + s)] = s; sb[(size_t)s] = b0 + s; }
        res.n(r);
        sblk.n(sb);
    }
    int call() {
        A a; a.t(sel).t(nsel).t(res).t(sblk).t(sst).t(ctl).t(host).t(pool)
            .i("M", M).i("blocks", blocks).i("slots", slots).i("sel_pitch", pitch)
            .i("block_bytes", bbytes);
        return run("kv_resolve", a);
    }
    int64_t slot(int64_t s, int64_t i) const { return pool.mem[(size_t)(s * bbytes + i)]; }
};

/* A slot's bytes are block b's, from the mirror. */
#define CHECK_SLOT_HOLDS(F, S, B)                                                                \
    for (int64_t i_ = 0; i_ < (F).bbytes; ++i_)                                                  \
        CHECK_EQ((F).slot((S), i_), (int64_t)(uint8_t)(10 * (B) + i_))

/* A whole int operand, element by element, against the values on paper. */
#define CHECK_ENTRIES(T, ...)                                                                    \
    do {                                                                                         \
        const std::vector<int64_t> want_ = { __VA_ARGS__ };                                      \
        REQUIRE_EQ((int64_t)want_.size(), numel(&(T).t));                                        \
        for (size_t i_ = 0; i_ < want_.size(); ++i_) CHECK_EQ((T).iat((int64_t)i_), want_[i_]);   \
    } while (0)
}  /* namespace */

/* Blocks 2 and 5 are resident; the selection names them (hits), then 6 and 4 (misses). The epoch
 * reaches the hit slots, the two misses are claimed once each and placed in ascending block order
 * (4 then 6) - not the order the rows name them - and the copies land in the mirror's bytes. */
TEST(kv_resolve_hits_take_the_epoch_and_misses_are_placed_in_block_order) {
    KVF f(2, 8, 4, 4, 8);
    f.fill_host();
    f.put(0, 2); f.put(3, 5); f.clear_slot(1); f.clear_slot(2);
    f.res.n({ -1, -1, 0, -1, -1, 3, -1, -1 });
    f.sblk.n({ 2, -1, -1, 5 });
    f.sst.n({ 0, 1, 0, 0, 0, 0, 0, 0 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 2, 5, 6, -1, 2, 4, -1, -1 });
    f.nsel.n({ 3, 2 });
    REQUIRE_EQ(f.call(), RAD_OK);

    /* Block 6 came after block 4 in the selection, and still lands after it: ascending block id. */
    CHECK_ENTRIES(f.res, -1, -1, 0, -1, 1, 3, 2, -1);
    CHECK_ENTRIES(f.sblk, 2, 4, 6, 5);
    /* Slot 0 was referenced already (counter 1), so its use takes it to 2; slot 3's block was
     * resident but cold, as the two placements are, so they land at 1. That is the counter doing
     * its job on a normal decode call. */
    CHECK_ENTRIES(f.sst, 1, 2, 1, 1, 1, 1, 1, 1);
    CHECK_ENTRIES(f.sel, 0, 3, 2, -1, 0, 1, -1, -1);
    CHECK_SLOT_HOLDS(f, 0, 2);
    CHECK_SLOT_HOLDS(f, 1, 4);
    CHECK_SLOT_HOLDS(f, 2, 6);
    CHECK_SLOT_HOLDS(f, 3, 5);
    CHECK_EQ(f.ctl.iat(0), 1);            /* epoch */
    CHECK_EQ(f.ctl.iat(1), 3);            /* hand, just past the last slot taken */
    CHECK_EQ(f.ctl.iat(2), 2);            /* placed */
    CHECK_EQ(f.ctl.iat(3), 0);            /* no overflow */
    CHECK_EQ(f.ctl.iat(4), 2);            /* u64 misses */
    CHECK_EQ(f.ctl.iat(6), 5);            /* u64 lookups: 3 + 2 entries, one each */
    CHECK_EQ(f.ctl.iat(8), 1);            /* u64 calls */
}

/* An unreferenced resident slot is the victim, and the block it held leaves the map: the sweep
 * re-points both maps, so a block that is no longer anywhere resident reads as -1. */
TEST(kv_resolve_evicts_an_unreferenced_slot_and_unmaps_its_block) {
    KVF f(1, 8, 4, 1, 4);
    f.map_seq(1);
    f.sst.n({ 0, 1, 0, 0, 0, 1, 0, 0 });   /* slot 1's block is unreferenced */
    f.ctl.n({ 0, 1, 0, 0 });               /* the hand starts on slot 1 */
    f.sel.n({ 0 });
    f.nsel.n({ 1 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.res, 1, 0, -1, 2, 3, -1, -1, -1);
    CHECK_ENTRIES(f.sblk, 1, 0, 3, 4);
    CHECK_ENTRIES(f.sst, 0, 1, 1, 1, 0, 1, 0, 0);
    CHECK_ENTRIES(f.sel, 1);
    CHECK_SLOT_HOLDS(f, 1, 0);
    CHECK_EQ(f.ctl.iat(1), 2);
    CHECK_EQ(f.ctl.iat(2), 1);
}

/* A free slot is claimed before any live block is evicted, even when the hand starts on an
 * unreferenced resident slot: the ring's empty region is not a victim. The block in that slot
 * stays resident, its map entry and its heat counter untouched. */
TEST(kv_resolve_takes_a_free_slot_before_an_unreferenced_one) {
    KVF f(1, 8, 4, 1, 4);
    f.fill_host();
    f.put(0, 3);
    f.res.n({ -1, -1, -1, 0, -1, -1, -1, -1 });
    f.sblk.n({ 3, -1, -1, -1 });
    f.sst.n({ 0, 0, 0, 0, 0, 0, 0, 0 });
    f.ctl.n({ 0, 0, 0, 0 });               /* the hand starts on the resident slot */
    f.sel.n({ 0 });
    f.nsel.n({ 1 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.res, 1, -1, -1, 0, -1, -1, -1, -1);
    CHECK_ENTRIES(f.sblk, 3, 0, -1, -1);
    CHECK_ENTRIES(f.sst, 0, 0, 1, 1, 0, 0, 0, 0);   /* slot 0 never went through CLOCK */
    CHECK_ENTRIES(f.sel, 1);
    CHECK_SLOT_HOLDS(f, 1, 0);
    CHECK_SLOT_HOLDS(f, 0, 3);             /* block 3 was not evicted */
    CHECK_EQ(f.ctl.iat(1), 2);             /* hand just past the slot taken */
    CHECK_EQ(f.ctl.iat(2), 1);
}

/* A block whose id fits the ring and whose own slot is free takes that slot, not the hand's: the
 * map stays res[b] = b while the context is shorter than the ring, which is the layout that makes
 * the attention's gather of adjacent ids sequential inside one layer's stripe. Identity does not
 * move the hand, so ctl[1] is still where the call found it. */
TEST(kv_resolve_places_a_block_in_its_own_slot_when_that_slot_is_free) {
    KVF f(1, 12, 8, 4, 4);
    f.fill_host();
    f.res.n({ -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 });
    f.sblk.n({ -1, -1, -1, -1, -1, -1, -1, -1 });
    f.sst.n({ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 6, 3, 7, 3 });
    f.nsel.n({ 4 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.res, -1, -1, -1, 3, -1, -1, 6, 7, -1, -1, -1, -1);
    CHECK_ENTRIES(f.sblk, -1, -1, -1, 3, -1, -1, 6, 7);
    CHECK_ENTRIES(f.sel, 6, 3, 7, 3);
    CHECK_SLOT_HOLDS(f, 3, 3);
    CHECK_SLOT_HOLDS(f, 6, 6);
    CHECK_SLOT_HOLDS(f, 7, 7);
    CHECK_EQ(f.ctl.iat(1), 0);            /* identity never moves the hand */
    CHECK_EQ(f.ctl.iat(2), 3);
}

/* A clash is not an eviction. Block 3's own slot holds block 5, so the placement is the ordinary
 * free-slot walk from the hand -- slot 0 here -- and block 5 stays resident and referenced. Block
 * 4's slot is free and takes it even though the hand has moved past it. */
TEST(kv_resolve_own_slot_occupied_falls_back_to_a_free_slot) {
    KVF f(1, 12, 8, 3, 4);
    f.fill_host();
    f.put(3, 5);
    f.res.n({ -1, -1, -1, -1, -1, 3, -1, -1, -1, -1, -1, -1 });
    f.sblk.n({ -1, -1, -1, 5, -1, -1, -1, -1 });
    f.sst.n({ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 3, 4, -1 });
    f.nsel.n({ 2 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.res, -1, -1, -1, 0, 4, 3, -1, -1, -1, -1, -1, -1);
    CHECK_ENTRIES(f.sblk, 3, -1, -1, 5, 4, -1, -1, -1);
    CHECK_ENTRIES(f.sel, 0, 4, -1);
    CHECK_SLOT_HOLDS(f, 0, 3);
    CHECK_SLOT_HOLDS(f, 4, 4);
    CHECK_SLOT_HOLDS(f, 3, 5);
    CHECK_EQ(f.ctl.iat(1), 1);            /* only the fallback moved it */
    CHECK_EQ(f.ctl.iat(2), 2);
}

/* Second chance: every slot is referenced, so the hand clears all four bits and the miss takes the
 * slot it started on, one full turn later. The bit it passed stays cleared. */
TEST(kv_resolve_gives_a_referenced_slot_a_second_chance) {
    KVF f(1, 8, 4, 2, 4);
    f.map_seq(4);
    f.sst.n({ 0, 1, 0, 1, 0, 1, 0, 1 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 0, 1 });
    f.nsel.n({ 2 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.res, 0, 1, -1, -1, -1, -1, 2, 3);
    CHECK_ENTRIES(f.sblk, 0, 1, 6, 7);
    CHECK_ENTRIES(f.sst, 1, 1, 1, 1, 0, 0, 0, 0);   /* 2 and 3 lost their second chance */
    CHECK_ENTRIES(f.sel, 0, 1);
    CHECK_SLOT_HOLDS(f, 0, 0);
    CHECK_SLOT_HOLDS(f, 1, 1);
    CHECK_SLOT_HOLDS(f, 2, 6);            /* untouched: still block 6 */
    CHECK_EQ(f.ctl.iat(1), 2);
}

/* The heat counter is what makes this different from a one-bit CLOCK: slot 0 was hit on two
 * earlier calls (counter 2), slots 1 and 2 once each. A CLOCK sweep would clear all three bits and
 * evict slot 0 on the second pass; the counter halves 2 -> 1 -> 0, so slot 0 survives two passes and
 * slot 1, whose single step of heat the first pass spends, is the victim. Same inputs, a different
 * slot: the fixture is here to pin the policy and not only agreement between two implementations. */
TEST(kv_resolve_a_slot_hit_twice_survives_two_sweep_passes) {
    KVF f(1, 32, 3, 1, 8);
    f.map_seq(10);
    f.sst.n({ 0, 2, 0, 1, 0, 1 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 20 });
    f.nsel.n({ 1 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.sblk, 10, 20, 12);     /* slot 0, the hot one, was not the victim */
    /* The sweep writes only the counter; the epoch column is what a hit or a placement stamps, so
     * slots 0 and 2 keep the 0 they entered with. */
    CHECK_ENTRIES(f.sst, 0, 0, 1, 1, 0, 0);
    CHECK_ENTRIES(f.sel, 1);
    CHECK_EQ(f.ctl.iat(1), 2);
    CHECK_EQ(f.ctl.iat(2), 1);
}

/* The halving sequence, across three calls, with the hand put back on slot 0 so each call passes
 * the hot slot once -- the same visits a hand that wraps once gives it. A saturated 3 is 1 after one
 * pass (a one-bit CLOCK would have cleared it to 0, and the next call would evict it), 1 is 0 after
 * the second, and only the third pass takes the slot. Each step is checked, because the whole of the
 * policy is the difference between 1 and 0 here. */
TEST(kv_resolve_halves_a_saturated_counter_three_to_one_to_zero) {
    KVF f(1, 32, 3, 1, 8);
    f.map_seq(10);
    f.sst.n({ 0, 3, 0, 0, 0, 0 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 20 });
    f.nsel.n({ 1 });
    REQUIRE_EQ(f.call(), RAD_OK);
    /* 3 -> 1: the pass cost it one halving, not the whole counter. Slot 1 (cold) was the victim. */
    CHECK_ENTRIES(f.sblk, 10, 20, 12);
    CHECK_ENTRIES(f.sst, 0, 1, 1, 1, 0, 0);

    f.sel.n({ 21 });
    ((int32_t*)f.ctl.t.data)[1] = 0;       /* the hand back on slot 0, the epoch untouched */
    REQUIRE_EQ(f.call(), RAD_OK);
    /* 1 -> 0: slot 0 passed again and is still resident; slot 2 (cold) is the victim. */
    CHECK_ENTRIES(f.sblk, 10, 20, 21);
    CHECK_ENTRIES(f.sst, 0, 0, 1, 0, 2, 1);

    f.sel.n({ 22 });
    ((int32_t*)f.ctl.t.data)[1] = 0;
    REQUIRE_EQ(f.call(), RAD_OK);
    /* 0: the third visit takes it. */
    CHECK_ENTRIES(f.sblk, 22, 20, 21);
    CHECK_ENTRIES(f.sst, 3, 1, 1, 0, 2, 1);
    CHECK_EQ(f.res.iat(10), -1);           /* evicted on the third pass */
    CHECK_EQ(f.res.iat(20), 1);
    CHECK_EQ(f.res.iat(21), 2);
    CHECK_EQ(f.res.iat(22), 0);
}

/* A saturated counter and a slot placed on the previous call differ by two steps of heat, and the
 * sweep spends the fresh one first: {3,1,1,1} walks two full laps, leaving the 3 at 1 then 0 and
 * taking slot 1. A one-bit CLOCK, for which all four are "referenced", evicts slot 0 -- the hottest
 * block in the ring. */
TEST(kv_resolve_a_saturated_counter_outlasts_a_fresh_placement) {
    KVF f(1, 32, 4, 1, 8);
    f.map_seq(10);
    f.sst.n({ 0, 3, 0, 1, 0, 1, 0, 1 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 20 });
    f.nsel.n({ 1 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.sblk, 10, 20, 12, 13);
    CHECK_ENTRIES(f.sst, 0, 0, 1, 1, 0, 0, 0, 0);
    CHECK_EQ(f.ctl.iat(1), 2);
}

/* One bump a slot a call, not one an entry: block 10 is resident and named by both entries, so its
 * counter goes 1 -> 2 rather than 1 -> 3. The device kernel counts the first thread to stamp a slot
 * (`atomicExch`), so a per-entry bump in the reference would be a real disagreement, not a detail. */
TEST(kv_resolve_counts_one_bump_a_slot_a_call) {
    KVF f(1, 32, 3, 2, 8);
    f.map_seq(10);
    f.sst.n({ 0, 1, 0, 0, 0, 0 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 10, 10 });
    f.nsel.n({ 2 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.sst, 1, 2, 0, 0, 0, 0);
    CHECK_ENTRIES(f.sel, 0, 0);
    CHECK_EQ(f.ctl.iat(2), 0);
}

/* Overflow: three hits hold slots 0..2 and two misses want the one slot left. The first is placed,
 * the second has nowhere and must NOT steal the slot the first took (every slot of the ring is
 * marked with this call's epoch, so the sweep passes it), nor any hit's. ctl[3] latches, the
 * unplaced block reverts to -1, and its selection entry is rewritten to slot 0: leaving the block id
 * would make a device attention dereference an address past the ring, and ctl[3] is what says the
 * table is unusable. */
TEST(kv_resolve_overflow_latches_instead_of_taking_a_slot_it_just_filled) {
    KVF f(1, 8, 4, 5, 4);
    f.fill_host();
    for (int64_t s = 0; s < 3; ++s) f.put(s, s);
    f.clear_slot(3);
    f.res.n({ 0, 1, 2, -1, -1, -1, -1, -1 });
    f.sblk.n({ 0, 1, 2, -1 });
    f.sst.n({ 0, 1, 0, 1, 0, 1, 0, 0 });
    f.ctl.n({ 0, 3, 0, 0 });               /* the hand starts on the one free slot */
    f.sel.n({ 6, 7, 0, 1, 2 });
    f.nsel.n({ 5 });
    REQUIRE_EQ(f.call(), RAD_OK);

    CHECK_ENTRIES(f.res, 0, 1, 2, -1, -1, -1, 3, -1);
    CHECK_ENTRIES(f.sblk, 0, 1, 2, 6);
    CHECK_ENTRIES(f.sst, 1, 2, 1, 2, 1, 2, 1, 1);   /* three hits on referenced slots, one placement */
    /* Entry 1 is block 7, unplaced: it names slot 0, a defined address inside the ring, and ctl[3]
     * below is what marks the table unusable. */
    CHECK_ENTRIES(f.sel, 3, 0, 0, 1, 2);
    CHECK_SLOT_HOLDS(f, 3, 6);             /* the second miss did not overwrite the first */
    CHECK_SLOT_HOLDS(f, 0, 0);
    CHECK_EQ(f.ctl.iat(2), 1);
    CHECK_EQ(f.ctl.iat(3), 1);             /* overflow, latched */
    CHECK_EQ(f.ctl.iat(4), 1);
    CHECK_EQ(f.ctl.iat(6), 5);
}

/* A launch's claim count is derived from its own operands, never a constant: one claim is one
 * distinct absent block a selection entry names, so a launch makes at most `M * sel_pitch` of them
 * -- 2052 for four rows of 513, which is what `--max-num-seqs 4` selects -- and the miss list has to
 * hold every one of them. This runs the same fixture at 2048 and at 2052 claims and holds the wider
 * launch to the narrower one's placement: every block the two share lands in the same slot, so the
 * launch above the old fixed list is not a different placement, and ctl[12] reports the depth the
 * list had to hold. */
TEST(kv_resolve_places_2052_claims_exactly_as_it_places_2048) {
    const int64_t bbytes = 8, blocks = 4096, pitch = 513, M = 4, slots = 2100, first = 100;
    /* Every slot free: ids below the ring take their own slot, and the ids past it walk the free
     * slots from the hand. */
    auto launch = [&](int64_t per_row) {
        KVF f(M, blocks, slots, pitch, bbytes);
        f.fill_host();
        std::vector<int64_t> sel((size_t)(M * pitch), -1), nsel((size_t)M, per_row);
        for (int64_t q = 0; q < M; ++q)
            for (int64_t i = 0; i < per_row; ++i)
                sel[(size_t)(q * pitch + i)] = first + q * per_row + i;
        f.sel.n(sel);
        f.nsel.n(nsel);
        f.res.n(std::vector<int64_t>((size_t)blocks, -1));
        f.sblk.n(std::vector<int64_t>((size_t)slots, -1));
        f.sst.n(std::vector<int64_t>((size_t)(slots * 2), 0));
        f.ctl.n(std::vector<int64_t>(16, 0));
        CHECK_EQ(f.call(), RAD_OK);
        return f;
    };
    KVF small = launch(512);   /* 4 x 512 = 2048 claims */
    KVF large = launch(513);   /* 4 x 513 = 2052 claims */

    /* 2052 claims are all placed, ascending from the first, and the counters say so. Identity
     * covers every id below the ring: block `first + k` takes slot `first + k`. The 52 ids past
     * `slots` (2100..2151) fall back to the first free slots after the hand, which is still 0. */
    for (int64_t k = 0; k < 2000; ++k) {              /* ids first .. slots - 1 */
        CHECK_EQ(large.res.iat(first + k), first + k);
        CHECK_EQ(large.sblk.iat(first + k), first + k);
    }
    for (int64_t j = 0; j < 52; ++j) {                /* ids slots .. first + 2051 */
        CHECK_EQ(large.res.iat(slots + j), j);
        CHECK_EQ(large.sblk.iat(j), slots + j);
    }
    CHECK_EQ(large.ctl.iat(12), 2052);    /* the claim list's depth */
    CHECK_EQ(large.ctl.iat(10), 2052);    /* every claim is a miss: no block was resident */
    CHECK_EQ(large.ctl.iat(2), 2052);
    CHECK_EQ(large.ctl.iat(1), 52);       /* identity never moves the hand: 52 fallbacks did */
    CHECK_EQ(large.ctl.iat(3), 0);
    CHECK_SLOT_HOLDS(large, 0, slots);
    CHECK_SLOT_HOLDS(large, 51, first + 2051);
    CHECK_SLOT_HOLDS(large, 2051, first + 1951);

    /* The 2048-claim launch places its own blocks in exactly those slots. The four blocks only the
     * wider launch names (2148..2151) are the sole difference, so they are skipped. */
    for (int64_t s = 0; s < slots; ++s)
        if (large.sblk.iat(s) < first + 2048)
            CHECK_EQ(small.sblk.iat(s), large.sblk.iat(s));
    for (int64_t k = 0; k < 2048; ++k)
        CHECK_EQ(small.res.iat(first + k), large.res.iat(first + k));
    CHECK_EQ(small.ctl.iat(12), 2048);
    CHECK_EQ(small.ctl.iat(2), 2048);
    /* The rewrite: every valid entry names the slot of its block, and the padding past nsel[q] is
     * -1 (the 2048-claim launch has one such entry a row). */
    for (int64_t q = 0; q < M; ++q)
        for (int64_t i = 0; i < pitch; ++i) {
            const int64_t e = q * pitch + i;
            /* The block's own id while it fits the ring, then the slot it fell back to. The wider
             * launch packs 513 a row, the narrower one 512. */
            const int64_t bl = first + q * pitch + i;
            const int64_t bs = first + q * 512 + i;
            CHECK_EQ(large.sel.iat(e), bl < slots ? bl : bl - slots);
            if (i < 512) CHECK_EQ(small.sel.iat(e), bs < slots ? bs : bs - slots);
            else         CHECK_EQ(small.sel.iat(e), -1);
        }
}


/* A block id handed to a new sequence while the ring still holds its old owner's bytes. Under
 * --kv-host-tokens ids come back from the free list all the time, and nothing invalidates the ring
 * when one does: correctness rests on the writer (docs/KV-STREAMING.md §3.3). The new owner's
 * store finds the block resident and writes the ring as well as the mirror, so the resolve's hit,
 * which copies nothing, reads the new owner's token at every position it has written; the old
 * owner's bytes survive only at positions the new owner has not reached, which its attention
 * never reads. */
TEST(kv_resolve_a_reused_block_id_reads_its_new_owner_through_the_ring) {
    /* int8 at head_dim 2, one kv head, block_size 2: 8 bytes a position, 16 a block. Block 1 is
     * resident in ring slot 0, and both copies hold the old owner's bytes (0x55). */
    T k(RAD_BF16, {1, 1, 2}); k.f({ 127, 64 });
    T v(RAD_BF16, {1, 1, 2}); v.f({ -127, 2 });
    T sm(RAD_I32, {1});       sm.n({ 2 });           /* the new owner's first token: block 1, pos 0 */
    T res(RAD_I32, {2});      res.n({ -1, 0 });
    T host(RAD_U8, {2, 16});
    T kv(RAD_I8, {1, 1, 2, 8});
    for (int i = 0; i < 16; ++i) { host.mem[(size_t)(16 + i)] = 0x55; kv.mem[(size_t)i] = 0x55; }
    A a; a.t(k).t(v).t(sm).t(kv).t(res).t(host)
          .i("M", 1).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 2)
          .s("kv_dtype", "i8");
    CHECK_OK(run("kv_store_streamed", a));
    const int t0[8] = { 127, 64, 129 /* -127 */, 2, 0x00, 0x3C, 0x00, 0x3C };

    /* The attention's selection names block 1: a hit, no copy, rewritten to slot 0. */
    KVF f(1, 2, 1, 1, 16);
    for (int64_t i = 0; i < 32; ++i) f.host.mem[(size_t)i] = host.mem[(size_t)i];
    for (int64_t i = 0; i < 16; ++i) f.pool.mem[(size_t)i] = kv.mem[(size_t)i];
    f.res.n({ -1, 0 });
    f.sblk.n({ 1 });
    f.sst.n({ 0, 1 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 1 });
    f.nsel.n({ 1 });
    REQUIRE_EQ(f.call(), RAD_OK);
    CHECK_ENTRIES(f.sel, 0);
    CHECK_EQ(f.ctl.iat(4), 0);             /* no miss: nothing was copied over the slot */
    /* Position 0, the one the new owner wrote and its attention reads, is its token in both
     * copies; position 1 is still the old owner's, unread until the new owner writes it. */
    for (int i = 0; i < 8; ++i) {
        CHECK_EQ((int)f.slot(0, i), t0[i]);
        CHECK_EQ((int)f.host.mem[(size_t)(16 + i)], t0[i]);
        CHECK_EQ((int)f.slot(0, 8 + i), 0x55);
    }
}

/* The same reuse under the rotated caches (kv-cache-dtype i4r, i6r; abi/rad_kv_i4r.h), whose
 * streamed rows are whole codec rows (the nibbles, at i6r the high pairs, the two scales) rather
 * than codes a dim: the new owner's token at block 1 position 0 lands as the codec's bytes in the
 * mirror and in the ring slot the block is resident in; the resolve's hit copies nothing; position
 * 1 keeps the old owner's bytes; and an attention over the resolved slot (one key) returns the new
 * owner's V read back through the codec, in the model's basis. A host token budget changes which
 * ids come back, not how a row is written, so this is the rotated caches' whole streamed path at
 * the reference level. */
TEST(kv_resolve_a_reused_block_id_reads_its_new_owner_through_the_ring_rotated) {
    for (int bits : { 4, 6 }) {
        const uint32_t DT = bits == 6 ? RAD_I6R : RAD_I4R;
        const char* dts = bits == 6 ? "i6r" : "i4r";
        const int64_t HD = 64, BS = 2, ROW = rad_kvr_row_bytes(HD, bits), BB = BS * ROW;
        std::vector<float> kf((size_t)HD), vf((size_t)HD);
        for (int64_t d = 0; d < HD; ++d) {
            kf[(size_t)d] = (float)((d * 7) % 13 - 6) * (d == 9 ? 12.0f : 0.5f);
            vf[(size_t)d] = (float)((d * 5) % 11 - 5) * 0.25f;
        }
        T k(RAD_BF16, {1, 1, HD}); k.f(kf);
        T v(RAD_BF16, {1, 1, HD}); v.f(vf);
        T sm(RAD_I32, {1});  sm.n({ 2 });             /* the new owner's first token: block 1, pos 0 */
        T res(RAD_I32, {2}); res.n({ -1, 0 });
        T host(RAD_U8, {2, BB});
        T kv(DT, {1, 1, BS, ROW});
        for (int64_t i = 0; i < BB; ++i) { host.mem[(size_t)(BB + i)] = 0x55; kv.mem[(size_t)i] = 0x55; }
        A a; a.t(k).t(v).t(sm).t(kv).t(res).t(host)
              .i("M", 1).i("head_dim", HD).i("n_head_kv", 1).i("block_size", BS)
              .s("kv_dtype", dts);
        CHECK_OK(run("kv_store_streamed", a));
        std::vector<uint8_t> want((size_t)ROW);
        {
            float x[64];
            for (int64_t d = 0; d < HD; ++d) x[d] = bf16_to_f32(f32_to_bf16(kf[(size_t)d]));
            rad_kvr_put(want.data(), (int)HD, bits, 0, x);
            for (int64_t d = 0; d < HD; ++d) x[d] = bf16_to_f32(f32_to_bf16(vf[(size_t)d]));
            rad_kvr_put(want.data(), (int)HD, bits, 1, x);
        }

        KVF f(1, 2, 1, 1, BB);
        for (int64_t i = 0; i < 2 * BB; ++i) f.host.mem[(size_t)i] = host.mem[(size_t)i];
        for (int64_t i = 0; i < BB; ++i) f.pool.mem[(size_t)i] = kv.mem[(size_t)i];
        f.res.n({ -1, 0 });
        f.sblk.n({ 1 });
        f.sst.n({ 0, 1 });
        f.ctl.n({ 0, 0, 0, 0 });
        f.sel.n({ 1 });
        f.nsel.n({ 1 });
        REQUIRE_EQ(f.call(), RAD_OK);
        CHECK_ENTRIES(f.sel, 0);
        CHECK_EQ(f.ctl.iat(4), 0);             /* a hit: nothing copied over the slot */
        int bad = 0;
        for (int64_t i = 0; i < ROW; ++i) {
            bad += f.slot(0, i) != (int64_t)want[(size_t)i];
            bad += (int64_t)f.host.mem[(size_t)(BB + i)] != (int64_t)want[(size_t)i];
            bad += f.slot(0, ROW + i) != 0x55;
        }
        CHECK_EQ(bad, 0);

        /* One query over the resolved slot, one key: the output is that key's V as the codec reads
         * it back. */
        T ring(DT, {1, 1, BS, ROW});
        for (int64_t i = 0; i < BB; ++i) ring.mem[(size_t)i] = (uint8_t)f.slot(0, i);
        std::vector<float> qv((size_t)HD, 0.25f);
        T q(RAD_F32, {1, 1, HD}); q.f(qv);
        T bt(RAD_I32, {1, 1}); bt.n({ (int32_t)f.sel.iat(0) });
        T su(RAD_I32, {1}); su.n({ 1 });
        T out(RAD_F32, {1, 1, HD});
        CHECK_OK(run("attn_paged", A().t(q).t(ring).t(bt).t(su).tnull().tnull().tnull().t(out)
              .i("q_len", 1).i("head_dim", HD).i("gqa", 1).i("block_size", BS)
              .i("causal", 1).i("window", 0).s("q_dtype", "f32").s("kv_dtype", dts)));
        std::vector<float> vb((size_t)HD);
        rad_kvr_get(want.data(), (int)HD, bits, 1, vb.data());
        double e = 0, n = 0;
        for (int64_t d = 0; d < HD; ++d) {
            e += ((double)out.at(d) - vb[(size_t)d]) * ((double)out.at(d) - vb[(size_t)d]);
            n += (double)vb[(size_t)d] * vb[(size_t)d];
        }
        CHECK(std::sqrt(e / n) < 1e-5);
    }
}

TEST(kv_resolve_refuses_a_selection_that_does_not_fit_the_maps) {
    KVF f(1, 8, 4, 2, 4);
    f.fill_host();
    f.res.n({ -1, -1, -1, -1, -1, -1, -1, -1 });
    f.sblk.n({ -1, -1, -1, -1 });
    f.sst.n({ 0, 0, 0, 0, 0, 0, 0, 0 });
    f.ctl.n({ 0, 0, 0, 0 });
    f.sel.n({ 8, -1 });                    /* block 8 is outside [0, blocks) */
    f.nsel.n({ 1 });
    CHECK_EQ(f.call(), RAD_E_INVAL);
    CHECK_EQ(f.sel.iat(0), 8);             /* nothing rewritten */
    CHECK_ENTRIES(f.res, -1, -1, -1, -1, -1, -1, -1, -1);
    CHECK_ENTRIES(f.sel, 8, -1);
    CHECK_EQ(f.ctl.iat(0), 0);             /* no epoch bump either */
    f.sel.n({ 1, 1 });
    f.nsel.n({ 3 });                       /* more entries than the row holds */
    CHECK_EQ(f.call(), RAD_E_SHAPE);
    CHECK_EQ(f.ctl.iat(0), 0);
}

/* qsa_tail_store: only the last `ring` tokens of a sequence write, to row pos % ring of the
 * sequence's slot; a sequence with no slot and every untargeted row are left alone. */
TEST(qsa_tail_store_writes_the_last_ring_tokens_into_the_sequences_slot) {
    const int64_t n = 2, ratio = 4, ring = 6, slots = 4;
    /* Sequence 0: rows 0..7 at positions 10..17. Sequence 1: rows 8..9, no slot. Sequence 2:
     * rows 10..11 at positions 5, 6 (wrapping the ring). */
    std::vector<float> kv;
    for (int t = 0; t < 12; ++t) { kv.push_back((float)t); kv.push_back((float)-t); }
    T k(RAD_BF16, {12, n}); k.f(kv);
    T pos(RAD_I32, {12}); pos.n({10, 11, 12, 13, 14, 15, 16, 17, 0, 1, 5, 6});
    T cu(RAD_I32, {4}); cu.n({0, 8, 10, 12});
    std::vector<float> init((size_t)(slots * ring * n), -100.0f);
    T st(RAD_BF16, {slots, 1, ring, n}); st.f(init);
    T sx(RAD_I32, {3, 2}); sx.n({3, 0, -1, 0, 1, 0});
    A a; a.t(k).t(pos).t(cu).t(st).t(sx).i("M", 12).i("n", n).i("ratio", ratio).i("ring", ring)
          .i("seqs", 3).s("dtype", "bf16");
    CHECK_OK(run("qsa_tail_store", a));
    auto at = [&](int64_t slot, int64_t row, int64_t d) { return st.at((slot * ring + row) * n + d); };
    for (int t = 2; t < 8; ++t) {                        /* positions 12..17 -> rows 0..5 */
        CHECK_EQ(at(3, (10 + t) % ring, 0), (float)t);
        CHECK_EQ(at(3, (10 + t) % ring, 1), (float)-t);
    }
    CHECK_EQ(at(1, 5, 0), 10.0f); CHECK_EQ(at(1, 0, 0), 11.0f);
    CHECK_EQ(at(1, 1, 0), -100.0f);
    for (int64_t row = 0; row < ring; ++row) {
        CHECK_EQ(at(0, row, 0), -100.0f);
        CHECK_EQ(at(2, row, 0), -100.0f);
    }
}

/* qsa_work over a batch whose first sequence starts mid-block: block 2 takes positions 8..10 from
 * the tail (row q % ring of the sequence's slot) and 11 from the batch, block 3 is all batch; the
 * second sequence (positions 0..2) completes nothing; slots past the count are -1 and position 0. */
TEST(qsa_work_gathers_completing_blocks_from_the_tail_and_the_batch) {
    const int64_t n = 2, ratio = 4, ring = 7, slots = 2, work = 4;
    std::vector<float> kv;
    for (int t = 0; t < 9; ++t) { kv.push_back((float)(100 + t)); kv.push_back((float)(200 + t)); }
    T k(RAD_BF16, {9, n}); k.f(kv);
    T pos(RAD_I32, {9}); pos.n({11, 12, 13, 14, 15, 16, 0, 1, 2});
    T cu(RAD_I32, {3}); cu.n({0, 6, 9});
    std::vector<float> tv;
    for (int s = 0; s < slots; ++s)
        for (int r = 0; r < ring; ++r) { tv.push_back((float)(-10 * s - r)); tv.push_back(0.5f); }
    T tail(RAD_BF16, {slots, 1, ring, n}); tail.f(tv);
    T sx(RAD_I32, {2, 1}); sx.n({1, 0});
    T bt(RAD_I32, {2, 8}); bt.n({50, 51, 52, 53, 54, 55, 56, 57, 60, 61, 62, 63, 64, 65, 66, 67});
    std::vector<float> nines((size_t)(work * ratio * n), 9.0f);
    T stage(RAD_BF16, {work * ratio, n}); stage.f(nines);
    T page(RAD_I32, {work}), bpos(RAD_I32, {work}), nc(RAD_I32, {2});
    A a; a.t(k).t(pos).t(cu).t(tail).t(sx).t(bt).tnull().t(stage).t(page).t(bpos).t(nc)
          .i("M", 9).i("n", n).i("ratio", ratio).i("ring", ring).i("seqs", 2).i("work", work)
          .s("dtype", "bf16");
    CHECK_OK(run("qsa_work", a));
    CHECK_EQ(nc.iat(0), 4LL); CHECK_EQ(nc.iat(1), 0LL);
    CHECK_EQ(page.iat(0), 52LL); CHECK_EQ(page.iat(1), 53LL);
    CHECK_EQ(page.iat(2), -1LL); CHECK_EQ(page.iat(3), -1LL);
    CHECK_EQ(bpos.iat(0), 8LL); CHECK_EQ(bpos.iat(1), 12LL);
    CHECK_EQ(bpos.iat(2), 0LL); CHECK_EQ(bpos.iat(3), 0LL);
    /* Block 2: tail rows 8 % 7, 9 % 7, 10 % 7 of slot 1, then batch row 0 (position 11). */
    CHECK_EQ(stage.at(0 * n), -11.0f); CHECK_EQ(stage.at(1 * n), -12.0f);
    CHECK_EQ(stage.at(2 * n), -13.0f); CHECK_EQ(stage.at(3 * n), 100.0f);
    /* Block 3: batch rows 1..4 (positions 12..15). */
    for (int i = 0; i < 4; ++i) CHECK_EQ(stage.at((4 + i) * n), (float)(101 + i));
    CHECK_EQ(stage.at(8 * n), 9.0f);                 /* an empty slot's rows are not written */

    /* With the step's rotary components, a first token in the batch reads its own and an earlier
     * one its position plus the first row's shift. */
    std::vector<int64_t> rv;
    for (int c = 0; c < 3; ++c)
        for (int t = 0; t < 9; ++t) rv.push_back(1000 * (c + 1) + t);
    T rope(RAD_I32, {3, 9}); rope.n(rv);
    T bp3(RAD_I32, {work, 3});
    CHECK_OK(run("qsa_work", A().t(k).t(pos).t(cu).t(tail).t(sx).t(bt).t(rope).t(stage).t(page).t(bp3).t(nc)
          .i("M", 9).i("n", n).i("ratio", ratio).i("ring", ring).i("seqs", 2).i("work", work)
          .s("dtype", "bf16")));
    for (int c = 0; c < 3; ++c) CHECK_EQ(bp3.iat(0 * 3 + c), 8LL + (1000 - 11));   /* 8 + rope[0][0] - 11 */
    for (int c = 0; c < 3; ++c) CHECK_EQ(bp3.iat(1 * 3 + c), 1000LL * (c + 1) + 1);
}

/* dflash_conv: tap 0 always, tap 1 only past a block's first row; each tap's coefficient is base
 * plus its group's delta, read from the first taps * NG columns of a twice-as-wide row. */
TEST(dflash_conv_resets_its_taps_at_each_block) {
    const int64_t T_ = 4, H = 4, NG = 2, taps = 2;
    std::vector<float> xv;
    for (int i = 0; i < T_ * H; ++i) xv.push_back((float)(i + 1));
    T x(RAD_F32, {T_, H}); x.f(xv);
    std::vector<float> dv;
    for (int t = 0; t < T_; ++t) {
        dv.insert(dv.end(), { 0, 0, 0, 1 });           /* delta[t][0][g] = 0, delta[t][1][g] = g */
        dv.insert(dv.end(), { 1000, 1000, 1000, 1000 });  /* the other half of the projection */
    }
    T dl(RAD_F32, {T_, 2 * taps * NG}); dl.f(dv);
    T base(RAD_F32, {taps, H}); base.f({1, 1, 1, 1, 0.5f, 0.5f, 0.5f, 0.5f});
    T out(RAD_F32, {T_, H});
    A a; a.t(x).t(dl).t(base).t(out).i("T", T_).i("hidden_size", H).i("taps", taps)
          .i("group_size", 2).i("NG", NG).i("block_size", 2).s("dtype", "f32");
    CHECK_OK(run("dflash_conv", a));
    const float want[16] = { 1, 2, 3, 4, 5.5f, 7, 11.5f, 14, 9, 10, 11, 12, 17.5f, 19, 31.5f, 34 };
    for (int i = 0; i < 16; ++i) CHECK_EQ(out.at(i), want[i]);
    CHECK_EQ(run("dflash_conv", A().t(x).t(dl).t(base).t(x).i("T", T_).i("hidden_size", H).i("taps", taps)
          .i("group_size", 2).i("NG", NG).i("block_size", 2).s("dtype", "f32")), RAD_E_INVAL);      /* out aliasing x */
}

/* ================================================================== production and drafter ops
 * The ops with no case above, each on a hand-checkable input. */

/* rmsnorm_quant_fp8 with a residual stores the sum first and takes the variance from the narrowed
 * sum: 1 + 2^-9 is 1.0 in bf16, so the normed row is exactly 1 (from the f32 sum it would be
 * 0.996 after rounding). An all-zero group gets scale 1 and zero codes. */
TEST(rmsnorm_quant_fp8_norms_the_narrowed_sum) {
    T x(RAD_BF16, {2, 2}); x.f({1, 1, 0, 0});
    T res(RAD_BF16, {2, 2}); res.f({0x1p-9f, 0x1p-9f, 0, 0});
    T w(RAD_BF16, {2}); w.f({1, 1});
    T q(RAD_F8E4M3, {2, 2}), s(RAD_F32, {2, 1}), ob(RAD_BF16, {2, 2});
    CHECK_OK(run("rmsnorm_quant_fp8", A().t(x).t(res).t(w).t(q).t(s).t(ob).i("M", 2).i("n", 2).d("eps", 1e-6).i("group", 2)
          .s("dtype", "bf16")));
    CHECK_EQ(res.at(0), 1.0f); CHECK_EQ(res.at(1), 1.0f);
    CHECK_EQ(ob.at(0), 1.0f); CHECK_EQ(ob.at(1), 1.0f);
    CHECK_EQ(s.at(0), 1.0f / 448.0f);
    CHECK_EQ(q.at(0), 448.0f); CHECK_EQ(q.at(1), 448.0f);
    CHECK_EQ(s.at(1), 1.0f);
    CHECK_EQ(q.at(2), 0.0f); CHECK_EQ(q.at(3), 0.0f);
}

/* scale_rows: one scalar per row, through `act`, then the optional add of the narrowed product. */
TEST(scale_rows_gates_each_row_by_its_scalar) {
    T x(RAD_F32, {2, 2}); x.f({1, 2, 3, 4});
    T s(RAD_F32, {2}); s.f({0, 2});
    T y(RAD_F32, {2, 2});
    A a; a.t(x).t(s).tnull().t(y).i("M", 2).i("n", 2).s("act", "sigmoid").s("dtype", "f32");
    CHECK_OK(run("scale_rows", a));
    CHECK_EQ(y.at(0), 0.5f); CHECK_EQ(y.at(1), 1.0f);
    CHECK_NEAR(y.at(2), 3.0 / (1.0 + std::exp(-2.0)), 1e-6);
    T add(RAD_F32, {2, 2}); add.f({10, 20, 30, 40});
    T y2(RAD_F32, {2, 2});
    CHECK_OK(run("scale_rows", A().t(x).t(s).t(add).t(y2).i("M", 2).i("n", 2).s("act", "none").s("dtype", "f32")));
    CHECK_EQ(y2.at(0), 10.0f); CHECK_EQ(y2.at(1), 20.0f);
    CHECK_EQ(y2.at(2), 36.0f); CHECK_EQ(y2.at(3), 48.0f);
}

/* tile_grid: diffusers' tiled_decode boxes -- a tile every `stride` latents while it starts inside
 * the axis, `tile` long or to the edge -- one row (t, h, w, t0, y0, x0, k, count) a tile, rows past
 * the count zero. 29 rows at stride 14 are bands of 16, 15 and 1; 16 columns are bands of 16 and
 * 2. Under `intervals` (the diffusion decoder's _tile_intervals) an axis of `tile` cells or fewer
 * is one band and a last band shorter than `min` joins the one before: 61 frames at 40 / 28 are
 * [0, 40) and [28, 61); 68 rows at 96 / 88 one band; 100 columns at 96 / 88, min 13, one band
 * of 96 and then [88, 100) is 12 < 13, merged: [0, 100). The last time band carries `tail` more. */
TEST(tile_grid_cuts_where_tiled_decode_does) {
    T g(RAD_I32, {3}); g.n({3, 29, 16});
    T y(RAD_I32, {7, 8});
    A a; a.t(g).t(y).i("M", 7).i("tile", 16).i("stride", 14);
    CHECK_OK(run("tile_grid", a));
    const int32_t want[7][8] = { { 3, 16, 16, 0, 0, 0, 0, 6 },   { 3, 16, 2, 0, 0, 14, 1, 6 },
                                 { 3, 15, 16, 0, 14, 0, 2, 6 },  { 3, 15, 2, 0, 14, 14, 3, 6 },
                                 { 3, 1, 16, 0, 28, 0, 4, 6 },   { 3, 1, 2, 0, 28, 14, 5, 6 },
                                 { 0, 0, 0, 0, 0, 0, 0, 0 } };
    for (int k = 0; k < 7; ++k)
        for (int e = 0; e < 8; ++e) CHECK_EQ(y.iat(k * 8 + e), want[k][e]);
    T g2(RAD_I32, {3}); g2.n({61, 68, 100});
    T y2(RAD_I32, {3, 8});
    CHECK_OK(run("tile_grid", A().t(g2).t(y2).i("M", 3).i("tile", 96).i("stride", 88).s("rule", "intervals").i("min", 13)
        .i("tile_t", 40).i("stride_t", 28).i("min_t", 6).i("tail", 8)));
    const int32_t want2[3][8] = { { 40, 68, 100, 0, 0, 0, 0, 2 }, { 41, 68, 100, 28, 0, 0, 1, 2 },
                                  { 0, 0, 0, 0, 0, 0, 0, 0 } };
    for (int k = 0; k < 3; ++k)
        for (int e = 0; e < 8; ++e) CHECK_EQ(y2.iat(k * 8 + e), want2[k][e]);
}

/* attn_na3d is attention over each query's window: on a 2 x 4 x 5 volume with a 3 x 3 x 3 window
 * (2 in time, the axis's length), the window of the corner voxel (0, 0, 0) is shifted inward to
 * start at (0, 0, 0), and of (1, 3, 4) to start at (0, 1, 2); against attention over exactly those
 * keys. */
TEST(attn_na3d_attends_the_inward_shifted_window) {
    const int64_t Tn = 2, Hn = 4, Wn = 5, V = Tn * Hn * Wn, hd = 4;
    auto val = [](int64_t i) { return (float)((i * 29) % 23 - 11) / 8.0f; };
    std::vector<float> qv((size_t)(V * hd)), kv((size_t)(V * hd)), vv((size_t)(V * hd));
    for (int64_t i = 0; i < V * hd; ++i) { qv[(size_t)i] = val(i); kv[(size_t)i] = val(i + 7); vv[(size_t)i] = val(i + 13); }
    T q(RAD_F32, {V, hd}); q.f(qv);
    T k(RAD_F32, {V, hd}); k.f(kv);
    T v(RAD_F32, {V, hd}); v.f(vv);
    T g(RAD_I32, {3}); g.n({Tn, Hn, Wn});
    T o(RAD_F32, {V, hd});
    A a; a.t(q).t(k).t(v).t(g).t(o).i("M", V).i("head_dim", hd).i("kt", 3).i("kh", 3).i("kw", 3)
        .s("dtype", "f32");
    CHECK_OK(run("attn_na3d", a));
    struct Q { int64_t t, i, j, t0, i0, j0; };
    for (const Q c : { Q{ 0, 0, 0, 0, 0, 0 }, Q{ 1, 3, 4, 0, 1, 2 }, Q{ 0, 2, 2, 0, 1, 1 } }) {
        const int64_t r = (c.t * Hn + c.i) * Wn + c.j;
        std::vector<double> sc;
        std::vector<int64_t> keys;
        for (int64_t a1 = c.t0; a1 < c.t0 + 2; ++a1)
            for (int64_t b1 = c.i0; b1 < c.i0 + 3; ++b1)
                for (int64_t c1 = c.j0; c1 < c.j0 + 3; ++c1) {
                    const int64_t key = (a1 * Hn + b1) * Wn + c1;
                    double d = 0;
                    for (int64_t e = 0; e < hd; ++e) d += (double)qv[(size_t)(r * hd + e)] * kv[(size_t)(key * hd + e)];
                    sc.push_back(d / 2.0);
                    keys.push_back(key);
                }
        double mx = -1e30, sum = 0;
        for (double x : sc) mx = std::max(mx, x);
        for (double& x : sc) { x = std::exp(x - mx); sum += x; }
        for (int64_t e = 0; e < hd; ++e) {
            double want = 0;
            for (size_t n = 0; n < keys.size(); ++n) want += sc[n] / sum * vv[(size_t)(keys[n] * hd + e)];
            CHECK_NEAR(o.at(r * hd + e), want, 1e-5);
        }
    }
}

/* Kandinsky ImageSR 2.0 Flash's attention geometry: 2-D 31 x 31 sliding neighborhood (kt = 1) at
 * head_dim 128 over strided Q, K, V slices of a packed [M, 3 * nh * 128] bf16 QKV plane. Checks
 * corner, edge and interior queries against exact shifted-edge neighborhood attention. */
TEST(attn_na3d_h128_2d_31x31_strided_qkv) {
    const int64_t Hn = 34, Wn = 35, V = Hn * Wn, hd = 128, nh = 2, D = nh * hd, Wqkv = 3 * D;
    const int64_t win = 31;
    std::vector<float> qkv_f((size_t)(V * Wqkv));
    for (int64_t i = 0; i < V * Wqkv; ++i)
        qkv_f[(size_t)i] = (float)(((i * 37 + 13) % 29) - 14) / 32.0f;
    T qkv(RAD_BF16, {V, Wqkv});
    qkv.f(qkv_f);
    for (int64_t i = 0; i < V * Wqkv; ++i) qkv_f[(size_t)i] = qkv.at(i);

    RadTensor qt = qkv.t, kt = qkv.t, vt = qkv.t;
    qt.shape[1] = kt.shape[1] = vt.shape[1] = D;
    kt.data = (uint8_t*)qkv.t.data + (size_t)D * 2;
    vt.data = (uint8_t*)qkv.t.data + (size_t)(2 * D) * 2;
    T g(RAD_I32, {3});
    g.n({1, Hn, Wn});
    T o(RAD_BF16, {V, D});
    A a;
    a.ts.push_back(qt);
    a.ts.push_back(kt);
    a.ts.push_back(vt);
    a.t(g).t(o)
     .i("M", V).i("head_dim", hd).i("kt", 1).i("kh", win).i("kw", win)
     .s("dtype", "bf16").d("scale", 1.0 / std::sqrt((double)hd));
    CHECK_OK(run("attn_na3d", a));

    const double inv_root = 1.0 / std::sqrt((double)hd);
    auto start = [](int64_t c, int64_t n, int64_t L) {
        return std::min(std::max<int64_t>(c - n / 2, 0), L - n);
    };
    struct P { int64_t i, j; };
    for (const P p : { P{ 0, 0 }, P{ 0, Wn - 1 }, P{ Hn - 1, 0 }, P{ Hn - 1, Wn - 1 },
                       P{ 16, 17 }, P{ 2, 20 } }) {
        const int64_t r = p.i * Wn + p.j;
        const int64_t i0 = start(p.i, win, Hn), j0 = start(p.j, win, Wn);
        for (int64_t h = 0; h < nh; ++h) {
            std::vector<double> sc;
            std::vector<int64_t> keys;
            sc.reserve((size_t)(win * win));
            keys.reserve((size_t)(win * win));
            double mx = -1e300;
            for (int64_t bi = i0; bi < i0 + win; ++bi)
                for (int64_t bj = j0; bj < j0 + win; ++bj) {
                    const int64_t key = bi * Wn + bj;
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += (double)qkv_f[(size_t)(r * Wqkv + h * hd + d)] *
                               (double)qkv_f[(size_t)(key * Wqkv + D + h * hd + d)];
                    const double s = dot * inv_root;
                    sc.push_back(s);
                    keys.push_back(key);
                    mx = std::max(mx, s);
                }
            double sum = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); sum += s; }
            for (int64_t d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (size_t u = 0; u < keys.size(); ++u)
                    acc += (sc[u] / sum) *
                           (double)qkv_f[(size_t)(keys[u] * Wqkv + 2 * D + h * hd + d)];
                CHECK_NEAR(o.at(r * D + h * hd + d), acc, 2e-3);
            }
        }
    }
}

/* attn_block_select: windows on a 2 x 2 grid, radius 0, so query block i's candidates are key
 * blocks i % 4 (keys 0) and i % 4 + 4 (keys 1) with probabilities 1 - sigmoid(c_i) and sigmoid(c_i).
 * With topk 7 the threshold is the eighth largest of the sixteen, row 0's larger: rows 1-7 keep
 * their second candidate and row 0, left empty, its first. */
TEST(attn_block_select_keeps_one_threshold_a_head) {
    T q(RAD_F32, {8, 1});
    q.f({0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.75f, 2.0f});
    T k(RAD_F32, {8, 1});
    k.f({0, 0, 0, 0, 1, 1, 1, 1});
    for (const int topk : {7, 16}) {
        T p(RAD_F32, {8, 8}), m(RAD_U8, {8, 8});
        A a; a.t(q).t(k).t(p).t(m).i("M", 8).i("heads", 1).i("head_dim", 1).i("grid_h", 2)
            .i("grid_w", 2).i("radius", 0).i("topk", topk);
        CHECK_OK(run("attn_block_select", a));
        for (int i = 0; i < 8; ++i) {
            const double hi = 1.0 / (1.0 + std::exp(-0.25 * (i + 1)));
            for (int j = 0; j < 8; ++j) {
                const bool first = j == i % 4, second = j == i % 4 + 4;
                CHECK_NEAR(p.at(i * 8 + j), first ? 1.0 - hi : second ? hi : -1.0, 1e-6);
                const bool kept = topk == 16 ? first || second : i ? second : first;
                CHECK_EQ(m.iat(i * 8 + j), kept ? 1 : 0);
            }
        }
    }
    /* Runtime geom override {grid_h, grid_w, topk} supersedes static params (FlashVSR smaller clips). */
    {
        T p(RAD_F32, {8, 8}), m(RAD_U8, {8, 8}), geom(RAD_I32, {3});
        geom.n({2, 2, 7});
        A a; a.t(q).t(k).t(p).t(m).t(geom).i("M", 8).i("heads", 1).i("head_dim", 1)
            .i("grid_h", 8).i("grid_w", 8).i("radius", 0).i("topk", 999);
        CHECK_OK(run("attn_block_select", a));
        for (int i = 0; i < 8; ++i) {
            const double hi = 1.0 / (1.0 + std::exp(-0.25 * (i + 1)));
            for (int j = 0; j < 8; ++j) {
                const bool first = j == i % 4, second = j == i % 4 + 4;
                CHECK_NEAR(p.at(i * 8 + j), first ? 1.0 - hi : second ? hi : -1.0, 1e-6);
                CHECK_EQ(m.iat(i * 8 + j), (i ? second : first) ? 1 : 0);
            }
        }
    }
}

/* attn_block_sparse: blocks of two rows; query block 0 sees key block 1 only, block 1 both. Without
 * a mask every row sees every key. */
TEST(attn_block_sparse_attends_the_kept_blocks) {
    const int64_t M = 4, hd = 2;
    auto val = [](int64_t i) { return (float)((i * 29) % 23 - 11) / 8.0f; };
    std::vector<float> qv(M * hd), kv(M * hd), vv(M * hd);
    for (int64_t i = 0; i < M * hd; ++i) { qv[i] = val(i); kv[i] = val(i + 7); vv[i] = val(i + 13); }
    T q(RAD_F32, {M, hd}); q.f(qv);
    T k(RAD_F32, {M, hd}); k.f(kv);
    T v(RAD_F32, {M, hd}); v.f(vv);
    T mask(RAD_U8, {2, 2}); mask.n({0, 1, 1, 1});
    for (const bool masked : {true, false}) {
        T o(RAD_F32, {M, hd});
        A a; a.t(q).t(k).t(v);
        if (masked) a.t(mask); else a.tnull();
        a.t(o).i("M", M).i("heads", 1).i("head_dim", hd).i("block", 2).s("dtype", "f32");
        CHECK_OK(run("attn_block_sparse", a));
        for (int64_t r = 0; r < M; ++r) {
            const int64_t first = masked && r < 2 ? 2 : 0;
            std::vector<double> sc;
            double mx = -1e30, sum = 0;
            for (int64_t j = first; j < M; ++j) {
                double d = 0;
                for (int64_t e = 0; e < hd; ++e) d += (double)qv[r * hd + e] * kv[j * hd + e];
                sc.push_back(d / std::sqrt(2.0));
                mx = std::max(mx, sc.back());
            }
            for (double& x : sc) { x = std::exp(x - mx); sum += x; }
            for (int64_t e = 0; e < hd; ++e) {
                double want = 0;
                for (int64_t j = first; j < M; ++j) want += sc[j - first] / sum * vv[j * hd + e];
                CHECK_NEAR(o.at(r * hd + e), want, 1e-5);
            }
        }
    }
}

/* vol_index: a 2 x 2 x 3 volume's coordinates, component-major; voxel 7 is (1, 0, 1). */
TEST(vol_index_writes_each_voxels_coordinates) {
    T g(RAD_I32, {3}); g.n({2, 2, 3});
    T y(RAD_I32, {3, 12});
    A a; a.t(g).t(y).i("M", 12);
    CHECK_OK(run("vol_index", a));
    CHECK_EQ(y.iat(7), 1); CHECK_EQ(y.iat(12 + 7), 0); CHECK_EQ(y.iat(24 + 7), 1);
    CHECK_EQ(y.iat(11), 1); CHECK_EQ(y.iat(12 + 11), 1); CHECK_EQ(y.iat(24 + 11), 2);
}

/* tile_crop copies a box out of the volume: a 2 x 3 x 4 volume of its row indices, the 1 x 2 x 2
 * box at (1, 1, 1). */
TEST(tile_crop_copies_the_box) {
    T x(RAD_F32, {24, 1});
    std::vector<float> v(24);
    for (int i = 0; i < 24; ++i) v[(size_t)i] = (float)i;
    x.f(v);
    T g(RAD_I32, {3}); g.n({2, 3, 4});
    T b(RAD_I32, {6}); b.n({1, 2, 2, 1, 1, 1});
    T y(RAD_F32, {4, 1});
    A a; a.t(x).t(g).t(b).t(y).i("M", 4).i("C", 1).s("dtype", "f32");
    CHECK_OK(run("tile_crop", a));
    CHECK_EQ(y.at(0), 17.0f); CHECK_EQ(y.at(1), 18.0f);
    CHECK_EQ(y.at(2), 21.0f); CHECK_EQ(y.at(3), 22.0f);
}

/* tile_stitch: tiles cut from one picture stitch back to that picture's bytes (every blend mixes
 * equal values; with an extent of 2 the weights are 0, 0.5 and 1, so exactly); and across a seam
 * between a tile of zeros and one of ones, the first column of the right tile is the left tile's
 * margin and the second their mean. A 5 x 5 latent grid at tile 4, stride 3, a latent 1 x 1 patch
 * of 2 x 2 pixels: bands of 4 and 2 latents, 8 and 4 pixels, kept to 6. */
TEST(tile_stitch_blends_as_tiled_decode_and_keeps_a_cut_picture) {
    const int64_t H = 5, W = 5, tile = 4, stride = 3, p = 2, Hp = H * p, Wp = W * p;
    auto band = [&](int64_t L, int64_t k) { return std::min(tile, L - k * stride); };
    auto band_of = [](int64_t L, int64_t k, int64_t t, int64_t s) { return std::min(t, L - k * s); };
    std::vector<float> img((size_t)(Hp * Wp));
    for (int64_t i = 0; i < Hp * Wp; ++i) img[(size_t)i] = (float)((i * 37) % 63 - 31) / 32.0f;
    auto store = [&](auto value) {
        std::vector<float> v;
        for (int64_t i = 0; i < 2; ++i)
            for (int64_t j = 0; j < 2; ++j)
                for (int64_t py = 0; py < band(H, i); ++py)      /* patch rows of the tile */
                    for (int64_t px = 0; px < band(W, j); ++px)
                        for (int64_t dx = 0; dx < p; ++dx)        /* order wh: column offset outer */
                            for (int64_t dy = 0; dy < p; ++dy)
                                v.push_back(value(i, j, py * p + dy, px * p + dx));
        return v;
    };
    auto run_stitch = [&](const std::vector<float>& tiles, std::vector<uint8_t>* out) {
        T x(RAD_F32, {(int64_t)tiles.size() / (p * p), p * p}); x.f(tiles);
        T g(RAD_I32, {3}); g.n({1, H, W});
        T f(RAD_I32, {1}); f.n({0});
        T y(RAD_U8, {Hp, Wp});
        A a; a.t(x).t(g).t(f).t(y).i("M", Hp).i("tile", tile).i("stride", stride).i("scale", 1)
            .i("p", p).i("C", 1).s("dtype", "f32");
        CHECK_OK(run("tile_stitch", a));
        out->resize((size_t)(Hp * Wp));
        for (int64_t i = 0; i < Hp * Wp; ++i) (*out)[(size_t)i] = y.mem[(size_t)i];
    };
    std::vector<uint8_t> got;
    run_stitch(store([&](int64_t i, int64_t j, int64_t yy, int64_t xx) {
                   return img[(size_t)((i * stride * p + yy) * Wp + j * stride * p + xx)];
               }), &got);
    for (int64_t i = 0; i < Hp * Wp; ++i) {
        const float u = std::min(std::max(img[(size_t)i] / 2.0f + 0.5f, 0.0f), 1.0f);
        CHECK_EQ((int)got[(size_t)i], (int)std::nearbyint(u * 255.0f));
    }
    /* Left tiles zeros, right tiles ones: row 0 is 0 to column 6, the margin (0) at 6, the mean at
     * 7, then 1 (bytes 128, 128, 191, 255). */
    run_stitch(store([](int64_t, int64_t j, int64_t, int64_t) { return j ? 1.0f : 0.0f; }), &got);
    CHECK_EQ((int)got[5], 128); CHECK_EQ((int)got[6], 128);
    CHECK_EQ((int)got[7], 191); CHECK_EQ((int)got[8], 255);

    /* In time too: 4 cells of 2 frames, the first one frame (7 frames), cut at tile_t 3, stride_t 2
     * into cells [0, 3) (frames 0..4) and [2, 4) (frames 3..6); each tile is its box of a 7-frame
     * clip, and every frame stitches back to the clip's bytes. */
    const int64_t nfr = 7;
    std::vector<float> clip((size_t)(nfr * Hp * Wp));
    for (int64_t i = 0; i < (int64_t)clip.size(); ++i) clip[(size_t)i] = (float)((i * 53) % 61 - 30) / 32.0f;
    std::vector<float> tiles3;
    for (int64_t kt = 0; kt < 2; ++kt) {
        const int64_t P = kt == 0 ? 0 : 3, F = kt == 0 ? 5 : 4;
        for (int64_t i = 0; i < 2; ++i)
            for (int64_t j = 0; j < 2; ++j)
                for (int64_t f = 0; f < F; ++f)
                    for (int64_t py = 0; py < band_of(H, i, tile, stride); ++py)
                        for (int64_t px = 0; px < band_of(W, j, tile, stride); ++px)
                            for (int64_t dx = 0; dx < p; ++dx)
                                for (int64_t dy = 0; dy < p; ++dy)
                                    tiles3.push_back(clip[(size_t)(((P + f) * Hp + i * stride * p +
                                                                    py * p + dy) * Wp +
                                                                   j * stride * p + px * p + dx)]);
    }
    {
        T x(RAD_F32, {(int64_t)tiles3.size() / (p * p), p * p}); x.f(tiles3);
        T g(RAD_I32, {3}); g.n({4, H, W});
        T f(RAD_I32, {1}); f.n({0});
        T y(RAD_U8, {nfr * Hp, Wp});
        CHECK_OK(run("tile_stitch", A().t(x).t(g).t(f).t(y).i("M", nfr * Hp).i("tile", tile).i("stride", stride)
            .i("tile_t", 3).i("stride_t", 2).i("scale", 1).i("scale_t", 2).i("p", p).i("C", 1)
            .s("dtype", "f32")));
        int64_t bad = 0;
        for (int64_t i = 0; i < nfr * Hp * Wp; ++i) {
            const float u = std::min(std::max(clip[(size_t)i] / 2.0f + 0.5f, 0.0f), 1.0f);
            bad += (int)y.mem[(size_t)i] != (int)std::nearbyint(u * 255.0f);
        }
        CHECK_EQ(bad, (int64_t)0);
    }
}

TEST(sigmoid_is_the_logistic_function) {
    T x(RAD_F32, {1, 4}); x.f({0, 100, -100, 1});
    T y(RAD_F32, {1, 4});
    CHECK_OK(run("sigmoid", A().t(x).t(y).i("M", 1).i("n", 4).s("dtype", "f32")));
    CHECK_EQ(y.at(0), 0.5f); CHECK_EQ(y.at(1), 1.0f);
    CHECK_NEAR(y.at(2), 0.0, 1e-30);
    CHECK_NEAR(y.at(3), 1.0 / (1.0 + std::exp(-1.0)), 1e-7);
}

/* fill writes `value` (0 when absent) over its extent at the operand's row pitch, and nothing
 * between rows. */
TEST(fill_writes_its_value_at_the_row_pitch_only) {
    T buf(RAD_F32, {2, 5}); buf.f({9, 9, 9, 9, 9, 9, 9, 9, 9, 9});
    T view = buf;
    view.t = buf.t;
    view.t.shape[1] = 3;                  /* [2, 3] at a row pitch of 5 */
    CHECK_OK(run("fill", A().t(view).i("M", 2).i("n", 3).s("dtype", "f32").d("value", 1.5)));
    const float want[10] = { 1.5f, 1.5f, 1.5f, 9, 9, 1.5f, 1.5f, 1.5f, 9, 9 };
    for (int i = 0; i < 10; ++i) CHECK_EQ(buf.at(i), want[i]);
    CHECK_OK(run("fill", A().t(view).i("M", 2).i("n", 3).s("dtype", "f32")));
    CHECK_EQ(buf.at(0), 0.0f); CHECK_EQ(buf.at(3), 9.0f);
}

/* had_quant_act_i8g is the same at int8 codes: amax / 127, nothing folded either. */
TEST(had_quant_act_i8g_rotates_before_the_absmax) {
    T x(RAD_F32, {1, 4}); x.f({1, 1, 1, -1});
    T q(RAD_I8, {1, 4}), s(RAD_F32, {1, 2});
    A a; a.t(x).t(q).t(s).i("M", 1).i("n", 4).i("group", 2).s("dtype", "f32");
    CHECK_OK(run("had_quant_act_i8g", a));
    CHECK_EQ(s.at(0), 2.0f / 127.0f); CHECK_EQ(s.at(1), 2.0f / 127.0f);
    CHECK_EQ(q.at(0), 127.0f); CHECK_EQ(q.at(1), 0.0f);
    CHECK_EQ(q.at(2), 0.0f); CHECK_EQ(q.at(3), 127.0f);
}

namespace {
void put_pair(T& t, int64_t i, int32_t id, float v) {
    std::memcpy((float*)t.t.data + 2 * i, &id, 4);
    ((float*)t.t.data)[2 * i + 1] = v;
}
}  /* namespace */

/* row_topk_merge over two ranks' candidate sets equals row_topk over the unsharded row: values
 * descending, ties to the lower id, a -1 hole dropped. */
TEST(row_topk_merge_equals_a_top_r_over_the_unsharded_row) {
    /* Twelve columns, ranks own [0, 6) and [6, 12). */
    const std::vector<float> row = { 0.1f, 0.2f, 0.5f, 0.5f, 0.0f, 1.0f,
                                     -1.0f, 1.0f, 0.3f, 0.75f, 0.5f, -2.0f };
    T x(RAD_F32, {1, 12}); x.f(row);
    T ix(RAD_I32, {1, 4}), vx(RAD_F32, {1, 4});
    A a; a.t(x).t(ix).t(vx).tnull().i("M", 1).i("N", 12).i("R", 4).s("dtype", "f32");
    CHECK_OK(run("row_topk", a));
    CHECK_EQ(ix.iat(0), 5LL); CHECK_EQ(ix.iat(1), 7LL);
    CHECK_EQ(ix.iat(2), 9LL); CHECK_EQ(ix.iat(3), 2LL);

    T g(RAD_F32, {1, 2 * 4 * 2});
    put_pair(g, 0, 5, 1.0f); put_pair(g, 1, 2, 0.5f); put_pair(g, 2, 3, 0.5f); put_pair(g, 3, -1, -INFINITY);
    put_pair(g, 4, 7, 1.0f); put_pair(g, 5, 9, 0.75f); put_pair(g, 6, 10, 0.5f); put_pair(g, 7, 8, 0.3f);
    T im(RAD_I32, {1, 4}), vm(RAD_F32, {1, 4});
    CHECK_OK(run("row_topk_merge", A().t(g).t(im).t(vm).i("M", 1).i("R", 4).i("world_size", 2).s("dtype", "f32")));
    for (int i = 0; i < 4; ++i) {
        CHECK_EQ(im.iat(i), ix.iat(i));
        CHECK_EQ(vm.at(i), vx.at(i));
    }
    /* A row of holes merges to -1 and -inf. */
    T h(RAD_F32, {1, 4});
    put_pair(h, 0, -1, 3.0f); put_pair(h, 1, -1, 2.0f);
    T ih(RAD_I32, {1, 2}), vh(RAD_F32, {1, 2});
    CHECK_OK(run("row_topk_merge", A().t(h).t(ih).t(vh).i("M", 1).i("R", 1).i("world_size", 2).s("dtype", "f32")));
    CHECK_EQ(ih.iat(0), -1LL);
    CHECK(std::isinf(vh.at(0)) && vh.at(0) < 0);
}

/* logit_rerank rescores each candidate with the exact head row, sorts descending with ties to the
 * lower id, and turns an id outside this rank's slice into a pad that sorts last. */
TEST(logit_rerank_rescores_sorts_and_pads) {
    T x(RAD_F32, {1, 2}); x.f({1, 2});
    T head(RAD_F32, {4, 2}); head.f({1, 0, 0, 1, 1, 1, 2, 0.5f});   /* scores 1, 2, 3, 3 */
    T in(RAD_I32, {1, 5}); in.n({3, 0, 2, 9, -1});
    T ix(RAD_I32, {1, 5}), vx(RAD_F32, {1, 5});
    CHECK_OK(run("logit_rerank", A().t(x).t(head).t(in).t(ix).t(vx).tnull().i("M", 1).i("R", 5).i("n_vocab", 4)
          .i("n_embd", 2).s("dtype", "f32")));
    const int64_t wid[5] = { 2, 3, 0, -1, -1 };
    const float wv[3] = { 3, 3, 1 };
    for (int i = 0; i < 5; ++i) CHECK_EQ(ix.iat(i), wid[i]);
    for (int i = 0; i < 3; ++i) CHECK_EQ(vx.at(i), wv[i]);
    CHECK(std::isinf(vx.at(4)) && vx.at(4) < 0);

    /* A slice holding ids 2 and 3: id 1 is another rank's. */
    T hs(RAD_F32, {2, 2}); hs.f({1, 1, 2, 0.5f});
    T in2(RAD_I32, {1, 2}); in2.n({1, 3});
    T ix2(RAD_I32, {1, 2}), vx2(RAD_F32, {1, 2});
    CHECK_OK(run("logit_rerank", A().t(x).t(hs).t(in2).t(ix2).t(vx2).tnull().i("M", 1).i("R", 2).i("n_vocab", 2)
          .i("n_embd", 2).i("vocab_off", 2).s("dtype", "f32")));
    CHECK_EQ(ix2.iat(0), 3LL); CHECK_EQ(vx2.at(0), 3.0f);
    CHECK_EQ(ix2.iat(1), -1LL);
}

/* dflash_select's walk scores each step's candidates against the previous step's pick, not the
 * anchor: here step 1 picks token 0 after step 0 picked 1, where the anchor would pick 3. */
TEST(dflash_select_walks_from_its_own_previous_pick) {
    T cand(RAD_I32, {2, 2}); cand.n({1, 2, 3, 0});
    T un(RAD_F32, {2, 2}); un.f({0, 0, 0, 0.5f});
    T anc(RAD_I32, {1}); anc.n({0});
    T pred(RAD_F32, {4, 1}); pred.f({1, -1, 2, 0});
    T succ(RAD_F32, {4, 1}); succ.f({0, 3, 1, 2});
    T tok(RAD_I32, {1, 2});
    CHECK_OK(run("dflash_select", A().t(cand).t(un).tnull().t(anc).t(pred).t(succ).t(tok).i("M", 1).i("steps", 2)
          .i("top_k", 2).i("rank", 1).i("n_vocab", 4).s("dtype", "f32")));
    CHECK_EQ(tok.iat(0), 1LL);
    CHECK_EQ(tok.iat(1), 0LL);
}

/* The DSpark reference scores all vocabulary entries after applying the Markov bias. Both
 * sequences choose tokens outside their base-logit top 16; step 1 conditions on the prior greedy
 * choice, and the step-0 tie across tile boundaries resolves to the lower token id. */
TEST(dflash_markov_greedy_scans_full_vocab_and_keeps_sequences_independent) {
    constexpr int V = 130, R = 32, M = 2, steps = 2, tiles = 3;
    std::vector<float> logits_values(M * steps * V, 0.0f);
    for (int r = 0; r < M * steps; r += 2)
        for (int v = 0; v < 16; ++v) logits_values[r * V + v] = 100 - v;
    T logits(RAD_BF16, {M * steps, V}); logits.f(logits_values);
    T anchor(RAD_I32, {M, 2}); anchor.n({1, -1, 2, -1});
    std::vector<float> pred_values(V * R, 0.0f), succ_values(V * R, 0.0f);
    pred_values[1 * R + 0] = 1;       /* sequence 0, step 0 predecessor */
    succ_values[127 * R + 0] = 200;   /* outside the base top 16 */
    succ_values[129 * R + 0] = 200;   /* equal biased score in a later tile */
    pred_values[127 * R + 1] = 1;     /* sequence 0 step 1 depends on token 127 */
    succ_values[100 * R + 1] = 100;
    pred_values[2 * R + 2] = 1;       /* sequence 1 has a separate anchor/codebook walk */
    succ_values[80 * R + 2] = 200;
    pred_values[80 * R + 3] = 1;
    succ_values[101 * R + 3] = 90;
    T pred(RAD_BF16, {V, R}); pred.f(pred_values);
    T succ(RAD_BF16, {V, R}); succ.f(succ_values);
    T tile_scores(RAD_F32, {M, tiles});
    T tile_tokens(RAD_I32, {M, tiles});
    T out(RAD_I32, {M, steps});
    CHECK_OK(run("dflash_markov_greedy", A().t(logits).t(anchor).t(pred).t(succ).t(tile_scores).t(tile_tokens).t(out)
          .i("M", M).i("steps", steps).i("rank", R).i("n_vocab", V)
          .i("anchor_stride", 2).s("dtype", "bf16")));
    check_eq_i(out, {127LL, 100LL, 80LL, 101LL});
    check_eq_i(tile_tokens, {0LL, 100LL, 128LL});
    CHECK_EQ(tile_scores.at(0), 0.0f);
    CHECK_EQ(tile_scores.at(1), 100.0f);
    CHECK_EQ(tile_scores.at(2), 0.0f);
}

TEST(dflash_markov_f32_preserves_a_near_tie_and_refuses_bf16) {
    T logits(RAD_F32, {1, 2}); logits.f({1.001f, 1.002f});
    T anchor(RAD_I32, {1}); anchor.n({0});
    T pred(RAD_BF16, {2, 32}), succ(RAD_BF16, {2, 32});
    T score(RAD_F32, {1, 1}), token(RAD_I32, {1, 1}), out(RAD_I32, {1, 1});
    A a; a.t(logits).t(anchor).t(pred).t(succ).t(score).t(token).t(out)
        .i("M", 1).i("steps", 1).i("rank", 32).i("n_vocab", 2).s("dtype", "bf16");
    CHECK_OK(run("dflash_markov_greedy_f32", a));
    CHECK_EQ(out.iat(0), 1);
    T bad_anchor(RAD_F32, {1}); bad_anchor.f({0});
    a.ts[1] = bad_anchor.t;
    CHECK_EQ(run("dflash_markov_greedy_f32", a), RAD_E_SHAPE);
    a.ts[1] = anchor.t;
    CHECK(run("dflash_markov_greedy", a) != RAD_OK);
    T bf_logits(RAD_BF16, {1, 2}); bf_logits.f({1.001f, 1.002f});
    a.ts[0] = bf_logits.t;
    CHECK(run("dflash_markov_greedy_f32", a) != RAD_OK);
    CHECK_OK(run("dflash_markov_greedy", a));
    CHECK_EQ(out.iat(0), 0);
}

/* Independent pitches in the two scratch arrays are part of the tensor contract. Guard cells
 * distinguish correct row addressing from treating both outputs as tightly packed. */
TEST(dflash_markov_greedy_padded_scratch_rows) {
    constexpr int V=130, R=32, M=2, tiles=3;
    T logits(RAD_BF16, {M, V}), anchor(RAD_I32, {M}); anchor.n({1, 2});
    T pred(RAD_BF16, {V, R}), succ(RAD_BF16, {V, R});
    st_dt(RAD_BF16, pred.t.data, R, 1); st_dt(RAD_BF16, pred.t.data, 2*R+1, 1);
    st_dt(RAD_BF16, succ.t.data, 129*R, 4); st_dt(RAD_BF16, succ.t.data, 80*R+1, 8);
    T scores(RAD_F32, {M, 5}); scores.f(std::vector<float>(10, -777));
    T tokens(RAD_I32, {M, 7}); tokens.n(std::vector<int64_t>(14, -777));
    scores.t.shape[1]=tiles; tokens.t.shape[1]=tiles;
    T out(RAD_I32, {M, 1});
    A a; a.t(logits).t(anchor).t(pred).t(succ).t(scores).t(tokens).t(out)
        .i("M", M).i("steps", 1).i("rank", R).i("n_vocab", V).s("dtype", "bf16");
    CHECK_OK(run("dflash_markov_greedy", a));
    CHECK_EQ(out.iat(0), 129); CHECK_EQ(out.iat(1), 80);
    CHECK_EQ(tokens.iat(2), 129); CHECK_EQ(tokens.iat(7+1), 80);
    CHECK_EQ(scores.at(2), 4); CHECK_EQ(scores.at(5+1), 8);
    for (int i : {3,4,8,9}) CHECK_EQ(scores.at(i), -777);
    for (int i : {3,4,5,6,10,11,12,13}) CHECK_EQ(tokens.iat(i), -777);
}

/* A one-row, one-layer DSpark oracle assembled from libref's ordinary ops. The literals check the
 * architecture-specific chain rather than only each primitive: each tap has its own RMS gain,
 * the normalized taps feed fc/h_norm then context K/V projections, context and draft K/V land in
 * the paged cache, and a gated attention residual plus the exact-GELU MLP gives the layer output. */
TEST(dspark_taps_context_kv_and_layer_output_match_hand_oracle) {
    T tap0_src(RAD_F32, {1, 2}); tap0_src.f({1, 1});
    T tap0_gain(RAD_BF16, {2}); tap0_gain.f({1, 2});
    T tap0(RAD_BF16, {1, 2});
    CHECK_OK(run("rmsnorm", A().t(tap0_src).t(tap0_gain).t(tap0)
                 .i("M", 1).i("n", 2).d("eps", 0).s("dtype", "bf16")));
    CHECK_EQ(tap0.at(0), 1.0f); CHECK_EQ(tap0.at(1), 2.0f);

    T tap1_src(RAD_F32, {1, 2}); tap1_src.f({2, 2});
    T tap1_gain(RAD_BF16, {2}); tap1_gain.f({2, 1});
    T tap1(RAD_BF16, {1, 2});
    CHECK_OK(run("rmsnorm", A().t(tap1_src).t(tap1_gain).t(tap1)
                 .i("M", 1).i("n", 2).d("eps", 0).s("dtype", "bf16")));
    CHECK_EQ(tap1.at(0), 2.0f); CHECK_EQ(tap1.at(1), 1.0f);

    T taps(RAD_BF16, {1, 4}); taps.f({tap0.at(0), tap0.at(1), tap1.at(0), tap1.at(1)});
    T fc_w(RAD_BF16, {2, 4}); fc_w.f({1, 0, 0, 0,  0, 0, 0, 1});
    T context(RAD_BF16, {1, 2});
    CHECK_OK(run("gemm_nt", A().t(taps).t(fc_w).t(context).i("M", 1).i("N", 2).i("K", 4).s("dtype", "bf16")));
    CHECK_EQ(context.at(0), 1.0f); CHECK_EQ(context.at(1), 1.0f);

    T context_gain(RAD_BF16, {2}); context_gain.f({1, 1});
    T context_norm(RAD_BF16, {1, 2});
    CHECK_OK(run("rmsnorm", A().t(context).t(context_gain).t(context_norm)
            .i("M", 1).i("n", 2).d("eps", 0).s("dtype", "bf16")));
    CHECK_EQ(context_norm.at(0), 1.0f); CHECK_EQ(context_norm.at(1), 1.0f);

    T wq(RAD_BF16, {2, 2}); wq.f({0, 0, 0, 0});
    T wk(RAD_BF16, {2, 2}); wk.f({0, 0, 0, 0});
    T wv(RAD_BF16, {2, 2}); wv.f({0, 0, 1, 1});
    T q_proj(RAD_BF16, {1, 2}), k_ctx(RAD_BF16, {1, 2}), v_ctx(RAD_BF16, {1, 2});
    A qa; qa.t(context_norm).t(wq).t(q_proj).i("M", 1).i("N", 2).i("K", 2).s("dtype", "bf16");
    A ka; ka.t(context_norm).t(wk).t(k_ctx).i("M", 1).i("N", 2).i("K", 2).s("dtype", "bf16");
    A va; va.t(context_norm).t(wv).t(v_ctx).i("M", 1).i("N", 2).i("K", 2).s("dtype", "bf16");
    CHECK_OK(run("gemm_nt", qa)); CHECK_OK(run("gemm_nt", ka)); CHECK_OK(run("gemm_nt", va));
    CHECK_EQ(k_ctx.at(0), 0.0f); CHECK_EQ(k_ctx.at(1), 0.0f);
    CHECK_EQ(v_ctx.at(0), 0.0f); CHECK_EQ(v_ctx.at(1), 2.0f);

    /* The query projection is from the draft row, but has the same simple normalized input. */
    T query_src(RAD_F32, {1, 2}); query_src.f({1, 1});
    T query_norm(RAD_BF16, {1, 2});
    CHECK_OK(run("rmsnorm", A().t(query_src).t(context_gain).t(query_norm)
            .i("M", 1).i("n", 2).d("eps", 0).s("dtype", "bf16")));
    T k_query(RAD_BF16, {1, 2}), v_query(RAD_BF16, {1, 2});
    A kqa; kqa.t(query_norm).t(wk).t(k_query).i("M", 1).i("N", 2).i("K", 2).s("dtype", "bf16");
    A vqa; vqa.t(query_norm).t(wv).t(v_query).i("M", 1).i("N", 2).i("K", 2).s("dtype", "bf16");
    CHECK_OK(run("gemm_nt", kqa)); CHECK_OK(run("gemm_nt", vqa));

    T keys(RAD_BF16, {2, 1, 2}); keys.f({k_ctx.at(0), k_ctx.at(1), k_query.at(0), k_query.at(1)});
    T values(RAD_BF16, {2, 1, 2}); values.f({v_ctx.at(0), v_ctx.at(1), v_query.at(0), v_query.at(1)});
    T slots(RAD_I32, {2}); slots.n({0, 1});
    T cache(RAD_BF16, {1, 1, 2, 4});
    CHECK_OK(run("kv_store", A().t(keys).t(values).t(slots).t(cache)
              .i("M", 2).i("head_dim", 2).i("n_head_kv", 1).i("block_size", 2).s("kv_dtype", "bf16")));
    for (int slot = 0; slot < 2; ++slot) {
        CHECK_EQ(cache.at(slot * 4 + 0), 0.0f); CHECK_EQ(cache.at(slot * 4 + 1), 0.0f);
        CHECK_EQ(cache.at(slot * 4 + 2), 0.0f); CHECK_EQ(cache.at(slot * 4 + 3), 2.0f);
    }

    T q(RAD_BF16, {1, 1, 2}); q.f({q_proj.at(0), q_proj.at(1)});
    T bt(RAD_I32, {1, 1}); bt.n({0});
    T used(RAD_I32, {1}); used.n({2});
    T attended(RAD_BF16, {1, 1, 2});
    CHECK_OK(run("attn_paged_anchor_window", A().t(q).t(cache).t(bt).t(used).tnull().tnull().tnull().t(attended)
               .i("q_len", 1).i("head_dim", 2).i("gqa", 1).i("block_size", 2)
               .i("causal", 0).i("window", 513).i("n_head", 1)
               .s("q_dtype", "bf16").s("kv_dtype", "bf16")));
    CHECK_EQ(attended.at(0), 0.0f); CHECK_EQ(attended.at(1), 2.0f);

    T gate_w(RAD_BF16, {1, 2}); gate_w.f({0, 0});
    T gate_logit(RAD_BF16, {1, 1}), gate(RAD_BF16, {1, 1});
    CHECK_OK(run("gemm_nt", A().t(query_norm).t(gate_w).t(gate_logit)
           .i("M", 1).i("N", 1).i("K", 2).s("dtype", "bf16")));
    CHECK_OK(run("sigmoid", A().t(gate_logit).t(gate).i("M", 1).i("n", 1).s("dtype", "bf16")));
    CHECK_EQ(gate.at(0), 0.5f);
    T gated(RAD_BF16, {1, 2});
    CHECK_OK(run("scale_rows", A().t(attended).t(gate).tnull().t(gated)
              .i("M", 1).i("n", 2).s("act", "none").s("dtype", "bf16")));
    CHECK_EQ(gated.at(0), 0.0f); CHECK_EQ(gated.at(1), 1.0f);

    T wo(RAD_BF16, {2, 2}); wo.f({1, 0, 0, 1});
    T delta(RAD_BF16, {1, 2});
    CHECK_OK(run("gemm_nt", A().t(gated).t(wo).t(delta).i("M", 1).i("N", 2).i("K", 2).s("dtype", "bf16")));
    CHECK_EQ(delta.at(0), 0.0f); CHECK_EQ(delta.at(1), 1.0f);
    T residual(RAD_F32, {1, 2}); residual.f({1, 1});
    T after_attn(RAD_F32, {1, 2});
    CHECK_OK(run("add", A().t(residual).t(delta).t(after_attn).i("M", 1).i("n", 2).s("dtype", "f32")));
    CHECK_EQ(after_attn.at(0), 1.0f); CHECK_EQ(after_attn.at(1), 2.0f);

    T ff_norm(RAD_BF16, {1, 2});
    CHECK_OK(run("rmsnorm", A().t(after_attn).t(context_gain).t(ff_norm)
            .i("M", 1).i("n", 2).d("eps", 0).s("dtype", "bf16")));
    T ff_w(RAD_BF16, {2, 2}); ff_w.f({1, 0, 1, 0});
    T gate_up(RAD_BF16, {1, 2});
    CHECK_OK(run("gemm_nt", A().t(ff_norm).t(ff_w).t(gate_up)
             .i("M", 1).i("N", 2).i("K", 2).s("dtype", "bf16")));
    T ff(RAD_BF16, {1, 1});
    A act; act.t(gate_up).t(gate_up).t(ff)
             .i("M", 1).i("n", 1).s("act", "gelu").s("dtype", "bf16");
    CHECK_OK(run("act_mul", act));
    T down_w(RAD_BF16, {2, 1}); down_w.f({1, 0});
    T down(RAD_BF16, {1, 2});
    CHECK_OK(run("gemm_nt", A().t(ff).t(down_w).t(down).i("M", 1).i("N", 2).i("K", 1).s("dtype", "bf16")));
    const float normalized = bf16_to_f32((uint16_t)f32_to_bf16(1.0f / std::sqrt(2.5f)));
    const float gelu = 0.5f * normalized * (1.0f + std::erf(normalized / std::sqrt(2.0f)));
    const float rounded_gelu = bf16_to_f32((uint16_t)f32_to_bf16(gelu));
    const float expected_ff = bf16_to_f32((uint16_t)f32_to_bf16(rounded_gelu * normalized));
    CHECK_NEAR(ff.at(0), expected_ff, 1e-6);
    CHECK_EQ(down.at(0), expected_ff); CHECK_EQ(down.at(1), 0.0f);
    T layer_out(RAD_F32, {1, 2});
    CHECK_OK(run("add", A().t(after_attn).t(down).t(layer_out).i("M", 1).i("n", 2).s("dtype", "f32")));
    CHECK_NEAR(layer_out.at(0), 1.0f + expected_ff, 1e-6);
    CHECK_EQ(layer_out.at(1), 2.0f);
}

TEST(gemm_nt_q_bias_adds_a_bias_per_column) {
    T a_(RAD_I8, {1, 2}); a_.n({1, 2});
    T as(RAD_F32, {1}); as.f({0.5f});
    T b_(RAD_I8, {2, 2}); b_.n({1, 1, 2, 0});
    T bs(RAD_F32, {2}); bs.f({2, 1});
    T bias(RAD_F32, {2}); bias.f({10, 20});
    T y(RAD_F32, {1, 2});
    A a; a.t(a_).t(as).t(b_).t(bs).t(bias).t(y).i("M", 1).i("N", 2).i("K", 2).i("group", 2)
          .s("dtype", "i8a8");
    CHECK_OK(run("gemm_nt_q_bias", a));
    CHECK_EQ(y.at(0), 13.0f);
    CHECK_EQ(y.at(1), 21.0f);
}

/* gram_accum adds x^T x into h (twice is twice once); with a scale, x is dequantised per group. */
TEST(gram_accum_accumulates_the_dequantised_gram) {
    T a_(RAD_BF16, {2, 2}); a_.f({1, 2, 3, 4});
    T h(RAD_F32, {2, 2});
    for (int round = 1; round <= 2; ++round) {
        CHECK_OK(run("gram_accum", A().t(a_).tnull().t(h).i("M", 2).i("n", 2).i("group", 2).s("dtype", "bf16")));
        CHECK_EQ(h.at(0), 10.0f * round); CHECK_EQ(h.at(1), 14.0f * round);
        CHECK_EQ(h.at(2), 14.0f * round); CHECK_EQ(h.at(3), 20.0f * round);
    }
    T q(RAD_F8E4M3, {2, 2}); q.f({1, 2, 3, 4});
    T s(RAD_F32, {2, 1}); s.f({0.5f, 2});
    T h2(RAD_F32, {2, 2});
    CHECK_OK(run("gram_accum", A().t(q).t(s).t(h2).i("M", 2).i("n", 2).i("group", 2).s("dtype", "fp8a8")));
    CHECK_EQ(h2.at(0), 36.25f); CHECK_EQ(h2.at(1), 48.5f); CHECK_EQ(h2.at(3), 65.0f);
}

/* ================================================================== unsupported inputs refused
 * libref returns an error for what it cannot compute instead of RAD_OK with another function's
 * answer (docs/OPS.md, Conventions). */
TEST(gemm_nt_q_refuses_unread_codes_and_operands) {
    T a_(RAD_I8, {1, 32}), as(RAD_F32, {1, 1});
    T b4(RAD_U4, {2, 32}), bs(RAD_F16, {2, 1});
    T y(RAD_F32, {1, 2}); y.f({7, 7});
    A a; a.t(a_).t(as).t(b4).t(bs).t(y).tnull().tnull().i("M", 1).i("N", 2).i("K", 32)
          .i("group", 32).s("dtype", "w4a8_asym");
    CHECK_EQ(run("gemm_nt_q", a), RAD_E_DTYPE);
    CHECK_EQ(y.at(0), 7.0f);

    /* A zero-point correction it does not read, and a reference exponent beside a non-mxfp4
     * weight. */
    T b8(RAD_I8, {2, 32});
    T asum(RAD_F32, {2, 16});
    CHECK_EQ(run("gemm_nt_q", A().t(a_).t(as).t(b8).t(bs).t(y).t(asum).tnull().i("M", 1).i("N", 2).i("K", 32)
          .i("group", 32).s("dtype", "w8a8")), RAD_E_UNSUPPORTED);
    T bref(RAD_U8, {2});
    CHECK_EQ(run("gemm_nt_q", A().t(a_).t(as).t(b8).t(bs).t(y).tnull().t(bref).i("M", 1).i("N", 2).i("K", 32)
          .i("group", 32).s("dtype", "w8a8")), RAD_E_UNSUPPORTED);
    CHECK_EQ(y.at(0), 7.0f);
}

TEST(cast_refuses_a_dtype_it_cannot_convert) {
    T x(RAD_U4, {1, 4}); x.raw({0x21, 0x43});
    T y(RAD_F32, {1, 4});
    A a; a.t(x).t(y).i("M", 1).i("n", 4).s("from", "u4").s("to", "f32");
    CHECK_EQ(run("cast", a), RAD_E_DTYPE);
    T z(RAD_U4, {1, 4});
    CHECK_EQ(run("cast", A().t(y).t(z).i("M", 1).i("n", 4).s("from", "f32").s("to", "u4")), RAD_E_DTYPE);
}

/* mxfp4a8 reads an E8M0 scale plane as 2^(e - 127), as it reads a u8 one, and accepts `b_ref`
 * beside the e2m1 weight without changing the product: 32 codes of 1.5 at 2^-1 against ones. */
TEST(gemm_nt_q_mxfp4_reads_e8m0_scales_and_accepts_the_reference) {
    T a_(RAD_F8E4M3, {1, 32}); a_.f(std::vector<float>(32, 1.0f));
    T as(RAD_F32, {1, 1}); as.f({1});
    std::vector<uint8_t> codes(16, 0x33);                /* e2m1 0x3 is 1.5 */
    T b(RAD_FP4E2M1, {1, 32}); b.raw(codes);
    T se(RAD_E8M0, {1, 1}); se.raw({126});
    T su(RAD_U8, {1, 1}); su.raw({126});
    T y1(RAD_F32, {1, 1}), y2(RAD_F32, {1, 1}), y3(RAD_F32, {1, 1});
    A a; a.t(a_).t(as).t(b).t(se).t(y1).tnull().tnull().i("M", 1).i("N", 1).i("K", 32)
          .i("group", 32).s("dtype", "mxfp4a8");
    CHECK_OK(run("gemm_nt_q", a));
    CHECK_EQ(y1.at(0), 24.0f);
    CHECK_OK(run("gemm_nt_q", A().t(a_).t(as).t(b).t(su).t(y2).tnull().tnull().i("M", 1).i("N", 1).i("K", 32)
          .i("group", 32).s("dtype", "mxfp4a8")));
    CHECK_EQ(y2.at(0), 24.0f);
    CHECK_OK(run("gemm_nt_q", A().t(a_).t(as).t(b).t(se).t(y3).tnull().t(se).i("M", 1).i("N", 1).i("K", 32)
          .i("group", 32).s("dtype", "mxfp4a8")));
    CHECK_EQ(y3.at(0), 24.0f);
}

/* An operand of a dtype libref cannot read never reaches an op. */
TEST(an_unknown_operand_dtype_is_refused_at_launch) {
    T x(RAD_F32, {1, 4}); x.f({1, 2, 3, 4});
    T y(RAD_F32, {1, 4}); y.f({5, 5, 5, 5});
    T xb = x;
    xb.t.dtype = RAD_DT_PLUGIN_BASE + 3;
    A a; a.t(xb).tnull().t(y).i("M", 1).i("n", 4).d("eps", 1e-6).s("dtype", "f32");
    CHECK_EQ(run("rmsnorm", a), RAD_E_DTYPE);
    CHECK_EQ(y.at(0), 5.0f);
    T yb = y;
    yb.t.dtype = RAD_E8M0;                /* readable as a scale, but libref cannot store it */
    CHECK_EQ(run("rmsnorm", A().t(x).tnull().t(yb).i("M", 1).i("n", 4).d("eps", 1e-6).s("dtype", "f32")), RAD_E_DTYPE);
}

/* ================================================================== the collective rendezvous
 * A rank that times out withdraws its arrival, so the next collective pairs from a clean start;
 * once no rank is mid-collective, a new world size is accepted. */
TEST(collective_rendezvous_recovers_after_a_timeout) {
    auto set_timeout = (void (*)(int))plugin_sym("ref_collective_timeout_ms");
    REQUIRE(set_timeout != nullptr);
    set_timeout(50);
    {   /* Rank 0 alone: its peer never calls, so it times out. */
        T x(RAD_F32, {2}); x.f({1, 2});
        A a; a.t(x).tnull().i("world_size", 2).i("numel", 2).s("dtype", "f32").i("exact", 1);
        CHECK_EQ(run("all_reduce", a, 0, 2), RAD_E_DEVICE);
    }
    T x0(RAD_F32, {2}); x0.f({1, 2});
    T x1(RAD_F32, {2}); x1.f({10, 20});
    int st[2] = { 1, 1 };
    auto body = [&](int r, T& x) {
        A a; a.t(x).tnull().i("world_size", 2).i("numel", 2).s("dtype", "f32").i("exact", 1);
        st[r] = run("all_reduce", a, r, 2);
    };
    set_timeout(10000);       /* the pair below must not race a short timeout */
    std::thread t1(body, 1, std::ref(x1));
    body(0, x0);
    t1.join();
    CHECK_OK(st[0]); CHECK_OK(st[1]);
    CHECK_EQ(x0.at(0), 11.0f); CHECK_EQ(x1.at(1), 22.0f);

    /* Then three ranks in the same process. */
    T y[3] = { T(RAD_F32, {1}), T(RAD_F32, {1}), T(RAD_F32, {1}) };
    for (int r = 0; r < 3; ++r) y[r].f({(float)(r + 1)});
    int s3[3] = { 1, 1, 1 };
    auto body3 = [&](int r) {
        A a; a.t(y[r]).tnull().i("world_size", 3).i("numel", 1).s("dtype", "f32").i("exact", 1);
        s3[r] = run("all_reduce", a, r, 3);
    };
    std::thread u1(body3, 1), u2(body3, 2);
    body3(0);
    u1.join(); u2.join();
    for (int r = 0; r < 3; ++r) { CHECK_OK(s3[r]); CHECK_EQ(y[r].at(0), 6.0f); }
    set_timeout(0);
}

/* A multi-model fleet process can keep models of different TP sizes (e.g. TP4 and TP2) resident
 * simultaneously; each world size gets its own host collective group. */
TEST(collective_different_world_sizes_coexist_in_same_process) {
    const RadKernelInfo* k = nullptr;
    const int nk = api().kernel_count();
    for (int i = 0; i < nk; ++i) {
        const RadKernelInfo* ki = api().kernel_at(i);
        if (ki && std::strcmp(ki->name, "ref_all_reduce") == 0) { k = ki; break; }
    }
    REQUIRE(k != nullptr && k->init != nullptr && k->fini != nullptr);
    RadParam p4 = RAD_INT("world_size", 4);
    RadParam p2 = RAD_INT("world_size", 2);
    void* inst4[4] = {};
    void* inst2[2] = {};
    for (int r = 0; r < 4; ++r) CHECK_OK(k->init(&p4, 1, r, 4, &inst4[r]));
    /* Opening a 2-rank group while the 4-rank group is live must succeed. */
    for (int r = 0; r < 2; ++r) CHECK_OK(k->init(&p2, 1, r, 2, &inst2[r]));
    T x0(RAD_F32, {2}); x0.f({3, 4});
    T x1(RAD_F32, {2}); x1.f({7, 8});
    int st[2] = { 1, 1 };
    auto body2 = [&](int r, T& x) {
        A a; a.t(x).tnull().i("world_size", 2).i("numel", 2).s("dtype", "f32").i("exact", 1);
        st[r] = run("all_reduce", a, r, 2);
    };
    std::thread t1(body2, 1, std::ref(x1));
    body2(0, x0);
    t1.join();
    CHECK_OK(st[0]); CHECK_OK(st[1]);
    CHECK_EQ(x0.at(0), 10.0f); CHECK_EQ(x1.at(1), 12.0f);
    for (int r = 0; r < 2; ++r) k->fini(inst2[r]);
    for (int r = 0; r < 4; ++r) k->fini(inst4[r]);
}

/* ================================================================== the GEMM summation order
 * Each output of libref's GEMMs is one chain (ref_common.h): acc from zero, acc + a[k] * b[k] over
 * ascending k with two roundings a step, then the bias; quantised, a sub-chain per scale group
 * folded as acc + (sub * sa) * sb. The tiled kernels (ref_gemm.h) run many chains side by side and
 * must still give exactly those bits, here at shapes that are not multiples of the tiles and with
 * strided activation rows. The expectations are the chains written out, each step rounded through
 * a volatile so no contraction can creep in. */
namespace {

uint32_t g_chain_rng = 0x2545F491u;
float chain_val() {
    g_chain_rng = g_chain_rng * 1664525u + 1013904223u;
    return (float)((int)(g_chain_rng >> 16) % 2001 - 1000) / 256.0f;
}

/* The quantised chain over one output: `a` and `b` are the widened codes, `sa(g)` and `sb(g)` the
 * group scales (1 for an absent stream). */
template <class SA, class SB>
float group_chain(const float* a, const float* b, int64_t K, int64_t g, const SA& sa, const SB& sb) {
    float acc = 0.0f;
    for (int64_t k0 = 0; k0 < K; k0 += g) {
        float sub = 0.0f;
        for (int64_t k = k0; k < k0 + g && k < K; ++k) {
            volatile float p = a[k] * b[k];
            sub = sub + p;
        }
        volatile float t = sub * sa(k0 / g);
        volatile float u = t * sb(k0 / g);
        acc = acc + u;
    }
    return acc;
}

bool same_bits(float x, float y) { return std::memcmp(&x, &y, sizeof x) == 0; }

}  /* namespace */

TEST(gemm_nt_is_one_ascending_chain_per_output) {
    const int64_t M = 5, N = 37, K = 300, lda = 311;
    T abuf(RAD_BF16, {M, lda});
    std::vector<float> av((size_t)(M * lda)), bv((size_t)(N * K)), biasv((size_t)N);
    for (auto& v : av) v = round_dt(RAD_BF16, chain_val());
    for (auto& v : bv) v = round_dt(RAD_BF16, chain_val());
    for (auto& v : biasv) v = chain_val();
    abuf.f(av);
    T a_ = abuf;
    a_.t = abuf.t;
    a_.t.shape[1] = K;                         /* [M, K] at a row pitch of lda */
    T b_(RAD_BF16, {N, K}); b_.f(bv);
    T bias(RAD_F32, {N}); bias.f(biasv);
    T y(RAD_F32, {M, N}), yb(RAD_F32, {M, N});
    A a; a.t(a_).t(b_).t(y).i("M", M).i("N", N).i("K", K).s("dtype", "bf16");
    CHECK_OK(run("gemm_nt", a));
    CHECK_OK(run("gemm_nt_bias", A().t(a_).t(b_).t(bias).tnull().t(yb).i("M", M).i("N", N).i("K", K).s("dtype", "bf16")));
    int64_t bad = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                volatile float p = av[(size_t)(m * lda + k)] * bv[(size_t)(n * K + k)];
                acc = acc + p;
            }
            bad += !same_bits(y.at(m * N + n), acc);
            volatile float wb = acc + biasv[(size_t)n];
            bad += !same_bits(yb.at(m * N + n), wb);
        }
    CHECK_EQ(bad, 0LL);
}

/* fp8a8 against a block grid that N = 37 only partly fills, K three groups of 128. */
TEST(gemm_nt_q_folds_each_group_into_one_chain) {
    const int64_t M = 7, N = 37, K = 384, g = 128;
    std::vector<float> av((size_t)(M * K)), bv((size_t)(N * K));
    for (auto& v : av) v = fp8e4m3_to_f32(f32_to_fp8e4m3(chain_val()));
    for (auto& v : bv) v = fp8e4m3_to_f32(f32_to_fp8e4m3(chain_val()));
    std::vector<float> sav((size_t)(M * 3)), sbv(3);
    for (auto& v : sav) v = std::fabs(chain_val()) / 64.0f + 0.01f;
    for (auto& v : sbv) v = round_dt(RAD_BF16, std::fabs(chain_val()) / 64.0f + 0.01f);
    T a_(RAD_F8E4M3, {M, K}); a_.f(av);
    T as(RAD_F32, {M, 3}); as.f(sav);
    T b_(RAD_F8E4M3, {N, K}); b_.f(bv);
    T bs(RAD_BF16, {1, 3}); bs.f(sbv);
    T y(RAD_F32, {M, N});
    A a; a.t(a_).t(as).t(b_).t(bs).t(y).tnull().tnull().i("M", M).i("N", N).i("K", K)
          .i("group", g).s("dtype", "fp8a8");
    CHECK_OK(run("gemm_nt_q", a));
    int64_t bad = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            const float want = group_chain(&av[(size_t)(m * K)], &bv[(size_t)(n * K)], K, g,
                                           [&](int64_t gi) { return sav[(size_t)(m * 3 + gi)]; },
                                           [&](int64_t gi) { return sbv[(size_t)gi]; });
            bad += !same_bits(y.at(m * N + n), want);
        }
    CHECK_EQ(bad, 0LL);
}

/* moe_gemm_q: each sorted row is its expert's chain against its token's activation row, and a
 * dropped slot is a zero row. */
TEST(moe_gemm_q_rows_are_their_experts_chains) {
    const int64_t M = 4, top_k = 2, ne = 3, N = 20, K = 256, g = 128, T_ = M * top_k;
    std::vector<float> av((size_t)(M * K)), wv((size_t)(2 * N * K)), w1v((size_t)(N * K));
    for (auto& v : av) v = fp8e4m3_to_f32(f32_to_fp8e4m3(chain_val()));
    for (auto& v : wv) v = fp8e4m3_to_f32(f32_to_fp8e4m3(chain_val()));
    for (auto& v : w1v) v = fp8e4m3_to_f32(f32_to_fp8e4m3(chain_val()));
    std::vector<float> sav((size_t)(M * 2)), wsv((size_t)(2 * 2)), ws1v(2);
    for (auto& v : sav) v = std::fabs(chain_val()) / 64.0f + 0.01f;
    for (auto& v : wsv) v = round_dt(RAD_BF16, std::fabs(chain_val()) / 64.0f + 0.01f);
    for (auto& v : ws1v) v = round_dt(RAD_BF16, std::fabs(chain_val()) / 64.0f + 0.01f);
    T a_(RAD_F8E4M3, {M, K}); a_.f(av);
    T as(RAD_F32, {M, 2}); as.f(sav);
    T w(RAD_F8E4M3, {2, N, K}); w.f(wv);                 /* experts 0 and 2 */
    T ws(RAD_BF16, {2, 1, 2}); ws.f(wsv);
    T w1(RAD_F8E4M3, {1, N, K}); w1.f(w1v);              /* expert 1 */
    T ws1(RAD_BF16, {1, 1, 2}); ws1.f(ws1v);
    /* Experts own sorted rows [0, 3), [3, 5), [5, 7); row 7 is a dropped slot. */
    T st(RAD_I32, {T_}); st.n({0, 5, 6, 1, 2, 3, 4, -1});
    T off(RAD_I32, {ne + 1}); off.n({0, 3, 5, 7});
    T y(RAD_F32, {T_, N});
    A a; a.t(a_).t(as).t(w).t(ws).t(st).t(off).t(w1).t(ws1).t(y)
          .i("M", M).i("N", N).i("K", K).i("n_expert", ne).i("top_k", top_k).i("group", g)
          .s("a_order", "token").s("dtype", "fp8a8");
    CHECK_OK(run("moe_gemm_q", a));
    const int64_t flat[T_] = { 0, 5, 6, 1, 2, 3, 4, -1 };
    const int64_t expert[T_] = { 0, 0, 0, 1, 1, 2, 2, -1 };
    int64_t bad = 0;
    for (int64_t i = 0; i < T_; ++i)
        for (int64_t n = 0; n < N; ++n) {
            float want = 0.0f;
            if (expert[i] >= 0) {
                const int64_t tok = flat[i] / top_k, e = expert[i];
                const float* wr = e == 1 ? &w1v[(size_t)(n * K)] : &wv[(size_t)((e / 2) * N * K + n * K)];
                const float* sr = e == 1 ? &ws1v[0] : &wsv[(size_t)((e / 2) * 2)];
                want = group_chain(&av[(size_t)(tok * K)], wr, K, g,
                                   [&](int64_t gi) { return sav[(size_t)(tok * 2 + gi)]; },
                                   [&](int64_t gi) { return sr[gi]; });
            }
            bad += !same_bits(y.at(i * N + n), want);
        }
    CHECK_EQ(bad, 0LL);
}

/* ================================================================== every op, generically
 * A small geometry per op, the operands sized and filled from libref's own descriptions
 * (RadKernelInfo::opd_shape) as rad-kbench fills them. Two contracts are checked across the whole
 * vocabulary: each op runs on its own description (so a fixture recording can draw it), and each
 * refuses a call over zero rows with RAD_E_SHAPE without writing (docs/OPS.md, Conventions). */
namespace {

struct Geo {
    const char* op;
    const char* key;               /* the ranged parameter */
    int64_t     r;                 /* its value in the running case */
    void (*set)(A&, int64_t);      /* every parameter, the ranged one at the given value */
};

#define G(op, key, r, body) { op, key, r, [](A& a, int64_t R) { body; } }
std::vector<Geo> geometries() {
    return {
        G("flow_unipc_step", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),

        G("timestep_embed_f64", "M", 3, a.i("M", R).i("n", 8).d("max_period", 10000.0)
                                        .s("dtype", "f32")),

        G("wan_rope", "M", 8, a.i("M", R).i("heads", 2).s("dtype", "bf16")),

        G("wan_rope_table", "M", 16, a.i("M", R).s("dtype", "f32")),

        G("wan_gated_add", "M", 4, a.i("M", R).i("n", 8).i("gate", 5).s("dtype", "f32")),

        G("wan_mod_norm", "M", 4, a.i("M", R).i("n", 8).i("group", 3).s("dtype", "bf16")),

        G("wan_unpatch", "M", 16, a.i("M", R).i("n", 2).s("dtype", "bf16")),

        G("wan_vae_expand", "M", 8, a.i("M", R).i("cin", 8).i("cout", 8).i("st", 2)
                                       .i("s", 2).i("drop", 1).i("temporal", 0).s("dtype", "bf16")),

        G("wan_vae_history", "M", 4, a.i("M", R).i("temporal", 1).i("reset", 0).s("dtype", "bf16")),

        G("wan_vae_frame_cu", "M", 3, a.i("M", R)),

        G("attn_umt5", "M", 6, a.i("M", R).i("heads", 2).s("dtype", "bf16")),
        G("gelu_umt5", "M", 3, a.i("M", R).i("n", 8).s("dtype", "bf16")),
        G("attn_dense_ref", "M", 6, a.i("M", R).i("head_dim", 8).i("gqa", 2).i("causal", 0)
                                    .s("dtype", "f32")),

        G("position_scale", "M", 3, a.i("M", R).i("n", 8).i("original", 16384)
                                       .d("beta", 0.1).s("dtype", "f32")),
        G("embed_attn", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head", 2).i("gqa", 2)
                                    .i("causal", 0).s("dtype", "f32")),
        G("ministral_rope", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head", 2)
                                       .i("n_head_kv", 1).d("theta", 1e6).s("dtype", "f32")),
        G("pixtral_rope", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head", 2)
                                     .d("theta", 10000.0).s("dtype", "f32")),
        G("pixtral_merge", "M", 4, a.i("M", R).i("n", 8).i("merge", 2).s("dtype", "f32")),
        G("ds41_vit_rope2d", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head", 2)
                                        .d("theta", 10000.0).s("dtype", "bf16")),
        G("ds41_pack3x3", "M", 4, a.i("M", R).i("n", 8).i("merge", 2).s("dtype", "bf16")),
        G("ds41_span_rows", "n", 8, a.i("n", R).s("dtype", "bf16")),
        G("router_scored_topk_vl", "M", 3, a.i("M", R).i("n_expert", 6).i("top_k", 2).i("norm", 1)
                                            .d("route_scale", 1.5).s("score", "sqrtsoftplus")
                                            .s("dtype", "f32")),
        G("rmsnorm", "M", 3, a.i("M", R).i("n", 8).d("eps", 1e-6).s("dtype", "f32")),
        G("rmsnorm_rows", "M", 3, a.i("M", R).i("n", 8).d("eps", 1e-6).s("dtype", "f32")),
        G("rmsnorm_p", "M", 3, a.i("M", R).i("n", 8).d("eps", 1e-6).s("dtype", "f32")),
        G("rmsnorm_add", "M", 3, a.i("M", R).i("n", 8).d("eps", 1e-6).s("dtype", "f32")),
        G("hc_enter", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).s("dtype", "f32")),
        G("hc_read", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).i("lowrank", 2).d("eps", 1e-6)
                             .s("dtype", "f32").i("group", 4).i("rotate", 1)),
        G("hc_write", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).s("dtype", "f32")),
        G("hc_write_read", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).i("lowrank", 2).d("eps", 1e-6)
                                   .s("dtype", "f32").i("group", 4).i("rotate", 1)),
        G("hc_project", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).d("scale", 1.0).s("dtype", "f32")),
        G("hc_cast_route", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).i("n_routes", 2).i("max_slots", 4).d("min_margin", 0.0).s("dtype", "f32")),
        G("hc_cast_add", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).i("n_routes", 2).i("n_experts", 2).i("max_slots", 4).d("scale", 1.0).s("dtype", "f32")),
        G("hc_token_gate_eval", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).i("n_gates", 2).s("dtype", "f32")),
        G("hc_token_gate_pid", "M", 2, a.i("M", R).i("n_gates", 2).i("max_slots", 4).i("pid_hist", 65)),
        G("hc_token_gate_add", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).i("n_gates", 2).d("scale", 1.0).s("dtype", "f32")),
        G("hc_cast_tgate_add", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).i("n_routes", 2).i("n_experts", 2).i("max_slots", 4).i("n_gates", 2).d("scale", 1.0).d("tscale", 1.0).s("dtype", "f32")),
        G("mtp_enter", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).d("eps", 1e-6).s("dtype", "f32")),
        G("grid_embed", "M", 3, a.i("M", R).i("n", 8).i("side", 4).s("dtype", "f32")),
        G("grid_embed_pad", "M", 3, a.i("M", R).i("n", 8).i("side", 4).s("dtype", "f32")),
        G("window_order", "M", 12, a.i("M", R).i("window", 4)),
        G("grid_embed_aa", "M", 3, a.i("M", R).i("n", 8).i("side", 4).s("dtype", "f32")),
        G("grid_embed_cpe", "M", 3, a.i("M", R).i("n", 8).i("side", 4).s("dtype", "f32")),
        G("grid_embed_hw", "M", 3, a.i("M", R).i("n", 8).i("side", 4).s("dtype", "f32")),
        G("posemb_resample", "T_h", 3, a.i("S_h", 4).i("S_w", 4).i("T_h", R).i("T_w", 5)
                                       .i("n", 8).s("dtype", "f32")),
        G("lili_cand", "M", 3, a.i("M", R).i("k", 4).i("world", 1).i("steps", 3).i("n", 8)
                                .s("dtype", "f32")),
        G("lili_attn", "M", 8, a.i("M", R).i("steps", 2).i("k", 2).i("n_head", 2).i("head_dim", 4)
                                .s("dtype", "f32")),
        G("lili_factor", "M", 8, a.i("M", R).i("L", 4).i("n", 8).s("dtype", "f32")),
        G("situ_mul", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32").d("gate_cap", 4.0)
                               .d("up_cap", 25.0)),
        G("attn_res_mix", "M", 3, a.i("M", R).i("n", 8).i("n_state", 2).i("n_query", 2)
                                   .s("dtype", "f32").d("eps", 1e-6)),
        G("raon_mhc_route", "M", 3, a.i("M", R).i("n", 8).i("streams", 4).s("dtype", "f32")
                                    .d("eps", 1e-5).d("post_factor", 2.0)),
        G("raon_mhc_agg", "M", 3, a.i("M", R).i("n", 8).i("streams", 4).s("dtype", "f32")),
        G("raon_mhc_mix", "M", 3, a.i("M", R).i("n", 8).i("streams", 4).s("dtype", "f32")),
        G("wres_read", "M", 3, a.i("M", R).i("n", 8).i("streams", 3).s("dtype", "f32")),
        G("wres_write", "M", 3, a.i("M", R).i("n", 8).i("streams", 3).d("max_forget", 0.1)
                                 .s("dtype", "f32")),
        G("lili_walk", "M", 2, a.i("M", R).i("steps", 3).i("k", 2).i("n", 8).s("dtype", "f32")
                                .d("eps", 1e-4).d("scale", 8.0)),
        G("layernorm", "M", 3, a.i("M", R).i("n", 8).d("eps", 1e-6).s("dtype", "f32")),
        G("add", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("mul", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("mul_weight", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("act_mul", "M", 3, a.i("M", R).i("n", 8).s("act", "silu").s("dtype", "f32")),
        G("seg_mean", "M", 6, a.i("M", R).i("n", 8).s("dtype", "f32").i("n_seq", 2)),
        G("seg_groupnorm", "M", 6,
          a.i("M", R).i("n", 8).s("dtype", "f32").d("eps", 1e-5).i("n_seq", 2)),
        G("seg_softmax_pool", "M", 6, a.i("M", R).i("n", 8).s("dtype", "f32").i("n_seq", 2)),
        G("seg_mean_bf16_sum", "M", 6, a.i("M", R).i("n", 8).s("dtype", "bf16").i("n_seq", 2)),
        G("vha_postmix", "M", 3, a.i("M", R).i("heads", 4).i("head_dim", 8).i("rank", 2)
                                  .s("dtype", "bf16")),
        G("vha_postmix_partial", "M", 3,
          a.i("M", R).i("heads", 4).i("head_dim", 8).i("rank", 2).s("dtype", "bf16")),
        G("vha_postmix_finish", "M", 3,
          a.i("M", R).i("heads", 4).i("head_dim", 8).i("rank", 2).s("dtype", "bf16")),
        G("hca_compress", "M", 2, a.i("M", R).i("n", 32).i("ratio", 4).i("rotary_dim", 16)
                                   .i("rotary_offset", 16).i("block_size", 4).d("eps", 1e-6)
                                   .d("theta", 160000.0).s("dtype", "bf16")
                                   .d("yarn_factor", 16.0).d("yarn_low", 6.0).d("yarn_high", 18.0)
                                   .d("yarn_magnitude", 1.0)),
        G("hca_attn", "M", 3, a.i("M", R).i("heads", 4).i("latent_dim", 512).i("ratio", 4)
                               .i("window", 8).i("block_size", 4).d("scale", 0.0625)
                               .s("dtype", "bf16")),
        G("dsa_index_store", "M", 4, a.i("M", R).i("n", 8).i("block_size", 4)),
        G("dsa_token_score", "M", 4, a.i("M", R).i("n", 8).i("heads", 4).i("window", 2)
                                      .i("block_size", 4).i("seqs", 2).s("dtype", "fp8_e4m3")),
        G("dsa_token_select", "M", 4, a.i("M", R).i("topk", 3).i("window", 2)
                                       .i("block_size", 4).i("seqs", 2)),
        G("mla_attn_sparse", "M", 3, a.i("M", R).i("heads", 4).i("latent_dim", 16).i("rope_dim", 8)
                                      .i("block_size", 4).d("scale", 0.25).s("dtype", "bf16")),
        G("dsa_quant", "M", 3, a.i("M", R).i("n", 8).s("dtype", "bf16")),
        G("kv_store_fp8ds", "M", 3, a.i("M", R).i("head_dim", 128).i("block_size", 4)),
        G("mqa_attn_sparse", "M", 3, a.i("M", R).i("heads", 4).i("head_dim", 16)
                                      .i("block_size", 4).d("scale", 0.25).s("dtype", "bf16")),
        G("pool_rows", "M", 6, a.i("M", R).i("n", 8).i("k", 2).s("dtype", "f32")),
        G("pool_cols", "M", 6, a.i("M", R).i("n", 8).i("k", 2).s("dtype", "f32")),
        G("point_fourier", "M", 3, a.i("M", R).i("n", 3).i("freqs", 2).s("dtype", "f32")),
        G("relu", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("relu2_clamped", "M", 3, a.i("M", R).i("n", 8).d("limit", 16.0).i("round", 1)
                                      .s("dtype", "bf16")),
        G("clamp", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("conv2d", "M", 8, a.i("M", R).i("width", 4).i("cin", 2).i("cout", 3).i("kh", 3).i("kw", 3)
                            .i("stride", 2).i("pad", 1).s("dtype", "f32")),
        G("conv2d_unfold", "M", 8, a.i("M", R).i("width", 4).i("cin", 2).i("kh", 3).i("kw", 3)
                                   .i("stride", 2).i("pad", 1).s("dtype", "f32")),
        G("conv1d_dw", "M", 8, a.i("M", R).i("n", 8).i("k", 3).s("dtype", "f32")),
        G("subframe_expand", "M", 4, a.i("M", R).i("n", 8).i("mult", 3).s("dtype", "f32")),
        G("rel_sinusoid", "M", 5, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("seg_sinusoid", "M", 5, a.i("M", R).i("n", 8).i("period", 3).s("dtype", "f32")),
        G("attn_local_rel", "M", 8, a.i("M", R).i("head_dim", 8).i("n_head", 2).i("left", 3)
                                    .i("right", 0).d("softcap", 50.0).s("dtype", "f32")),
        G("silu_mul", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("gelu_mul", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("gelu", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("silu", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("sigmoid", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("fill", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32").d("value", 1.5)),
        G("logit_softcap", "M", 3, a.i("M", R).i("n", 8).d("cap", 30.0).s("dtype", "f32")),
        G("multimax", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("scale", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("softmax", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("gather_rows", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("scatter_rows", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("ple_gate", "M", 2, a.i("M", R).i("n", 8).i("hc", 2).d("eps", 1e-6).s("dtype", "f32")),
        G("ple_conv", "M", 6, a.i("M", R).i("n", 8).i("width", 3).i("dilation", 2).s("dtype", "f32")),
        G("ple_conv_bias", "M", 6, a.i("M", R).i("n", 8).i("width", 4).i("dilation", 1)
                                    .s("dtype", "f32")),
        G("causal_conv1d", "M", 6, a.i("M", R).i("n", 8).i("width", 4).s("dtype", "f32")),
        G("sconv_res", "M", 6, a.i("M", R).i("n", 8).i("width", 4).i("heads", 2).s("dtype", "f32")),
        G("l2_clip", "M", 3, a.i("M", R).i("n", 8).i("group", 4).d("threshold", 2.0).s("dtype", "f32")),
        G("ngram_ids", "M", 4, a.i("M", R).i("heads", 2).i("ngram", 3).i("eos", 1)),
        G("cast", "M", 3, a.i("M", R).i("n", 8).s("from", "f32").s("to", "bf16")),
        G("quant_act_i8", "M", 3, a.i("M", R).i("n", 32).i("group", 16).s("dtype", "f32")),
        G("quant_act_i8g", "M", 3, a.i("M", R).i("n", 32).i("group", 16).s("dtype", "f32")),
        G("quant_act_fp8", "M", 3, a.i("M", R).i("n", 32).i("group", 16).s("dtype", "f32")),
        G("quant_cols_fp8", "M", 3, a.i("M", R).i("n", 32).s("dtype", "f32")),
        G("had_quant_act_i8g", "M", 3, a.i("M", R).i("n", 32).i("group", 16).s("dtype", "f32")),
        G("had_quant_act_i8", "M", 3, a.i("M", R).i("n", 32).i("group", 16).s("dtype", "f32")),
        G("rmsnorm_had_quant_i8", "M", 3, a.i("M", R).i("n", 32).d("eps", 1e-6).i("group", 16)
                                          .s("dtype", "f32")),
        G("gated_had_quant_i8", "M", 3, a.i("M", R).i("n", 32).i("group", 16).s("dtype", "f32")),
        G("gram_accum", "M", 3, a.i("M", R).i("n", 16).i("group", 8).s("dtype", "fp8a8")),
        G("dequant", "M", 3, a.i("M", R).i("n", 32).i("group", 16).s("dtype", "f32")),
        G("dequant_w4", "N", 16, a.i("N", R).i("K", 64).i("group", 64).i("twos", 1)
                                   .s("dtype", "w4a8")),
        G("dequant_w4", "N", 16, a.i("N", R).i("K", 128).i("group", 128).i("twos", 0)
                                   .s("dtype", "w4a8")),
        G("rmsnorm_quant_fp8", "M", 3, a.i("M", R).i("n", 32).d("eps", 1e-6).i("group", 16)
                                       .s("dtype", "bf16")),
        G("gated_quant_fp8", "M", 3, a.i("M", R).i("n", 32).i("group", 16).s("dtype", "bf16")
                                     .s("act", "silu")),
        G("gemm_nt_q_gated", "M", 3, a.i("M", R).i("N", 32).i("K", 128).i("group", 128)
                                     .s("dtype", "fp8a8").s("act", "silu")),
        G("gemm_nt_q_quant_fp8", "M", 3, a.i("M", R).i("N", 64).i("K", 128).i("group", 128)
                                         .i("out_group", 32).i("ue8m0", 1).s("dtype", "i8a8h")),
        G("gemm_nt_q_relu2_had_i8g", "M", 3, a.i("M", R).i("N", 128).i("K", 128).i("group", 128)
                                             .d("limit", 16.0).i("round", 0).s("dtype", "i8a8h")),
        G("dflash_select", "M", 2, a.i("M", R).i("steps", 3).i("top_k", 4).i("rank", 8)
                                   .i("n_vocab", 30).s("dtype", "bf16")),
        G("dflash_markov_greedy", "M", 2, a.i("M", R).i("steps", 3).i("rank", 32)
                                             .i("n_vocab", 130).i("anchor_stride", 1)
                                             .s("dtype", "bf16")),
        G("dflash_markov_greedy_f32", "M", 2, a.i("M", R).i("steps", 3).i("rank", 32)
                                                 .i("n_vocab", 130).i("anchor_stride", 1)
                                                 .s("dtype", "bf16")),
        G("dflash_tree", "M", 2, a.i("M", R).i("steps", 3).i("top_k", 4).i("rank", 8)
                                 .i("n_vocab", 30).i("nodes", 3).s("dtype", "bf16")),
        G("gemm_nt", "M", 3, a.i("M", R).i("N", 20).i("K", 40).s("dtype", "f32")),
        /* The fused projections' forms: one input and one slice, one input and three, and
         * two inputs with a slice each (the KDA forget_b/gate_b pair). */
        G("gemm_nt_multi", "M", 3, a.i("M", R).i("K", 40).i("N0", 16).s("dtype", "f32")),
        G("gemm_nt_multi", "M", 3, a.i("M", R).i("K", 40).i("N0", 16).i("N1", 12)
                                    .i("N2", 8).s("dtype", "f32").i("src2", 1)),
        G("gemm_nt_multi", "M", 3, a.i("M", R).i("K", 40).i("N0", 16).i("N1", 12)
                                    .s("dtype", "f32").i("src1", 1)),
        G("gemm_nt_ggml", "M", 3, a.i("M", R).i("N", 5).i("K", 64).s("type", "q8_0").s("dtype", "bf16")),
        G("gemm_nt_bias", "M", 3, a.i("M", R).i("N", 20).i("K", 40).s("dtype", "f32")),
        G("gemm_nt_q", "M", 3, a.i("M", R).i("N", 20).i("K", 256).i("group", 128).s("dtype", "fp8a8")),
        G("gemm_nt_q_bias", "M", 3, a.i("M", R).i("N", 20).i("K", 256).i("group", 128)
                                    .s("dtype", "fp8a8")),
        G("lora_shrink", "M", 3, a.i("M", R).i("K", 40).i("R", 8).i("S", 2).s("dtype", "f32")),
        G("lora_expand", "M", 3, a.i("M", R).i("N", 20).i("R", 8).i("S", 2).s("dtype", "f32")),
        G("lora_expand_mm", "M", 3, a.i("M", R).i("N", 20).i("R", 8).i("S", 2).s("dtype", "f32")),
        G("attn_paged", "q_len", 3, a.i("q_len", R).i("head_dim", 8).i("gqa", 2).i("block_size", 4)
                                    .i("causal", 1).i("window", 0).s("q_dtype", "f32")
                                    .s("kv_dtype", "f32").i("n_head", 4).i("ctx", 9)),
        G("attn_paged_anchor_window", "q_len", 3,
          a.i("q_len", R).i("head_dim", 8).i("gqa", 2).i("block_size", 4).i("causal", 1)
           .i("window", 4).s("q_dtype", "f32").s("kv_dtype", "f32").i("n_head", 4).i("ctx", 9)),
        G("attn_paged_tree", "q_len", 3, a.i("q_len", R).i("head_dim", 8).i("gqa", 2)
                                         .i("block_size", 4).i("causal", 1).i("window", 0)
                                         .s("q_dtype", "f32").s("kv_dtype", "f32").i("n_head", 4)
                                         .i("ctx", 9)),
        G("attn_paged_sink", "q_len", 3, a.i("q_len", R).i("head_dim", 8).i("gqa", 2)
                                         .i("block_size", 4).i("causal", 0).i("window", 0)
                                         .s("q_dtype", "f32").s("kv_dtype", "f32").i("n_head", 4)
                                         .i("ctx", 9)),
        G("attn_paged_rel", "q_len", 3, a.i("q_len", R).i("head_dim", 8).i("gqa", 2)
                                         .i("block_size", 4).i("causal", 1).i("window", 0)
                                         .s("q_dtype", "f32").s("kv_dtype", "f32").i("n_head", 4)
                                         .i("ctx", 9).i("d_rel", 4).i("extent", 8)),
        G("attn_dense", "M", 6, a.i("M", R).i("head_dim", 8).i("gqa", 2).i("causal", 1)
                                .s("dtype", "f32").i("n_head", 4)),
        G("attn_dense_rope", "M", 6, a.i("M", R).i("head_dim", 8).i("n_head", 2).i("rot", 4)
                                     .s("mode", "gptj").s("dtype", "f32").i("max_seqlen", 3)),
        /* One-row segments, so M is also the segment count (n_seq, the description's hint for
         * cu_seqlens). The real grids are op_sam_attn_*'s. */
        G("sam_attn", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head", 2).i("grid_h", 1)
                              .i("grid_w", 1).i("window", 1).i("n_seq", R)
                              .d("scale", 0.3535533905932738).s("dtype", "bf16")),
        G("kv_store", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head_kv", 2).i("block_size", 4)
                              .s("kv_dtype", "f32")),
        G("rmsnorm_kv_store", "M", 3, a.i("M", R).i("n", 16).i("head_dim", 8)
                                      .i("n_head_kv", 1).i("block_size", 4).d("eps", 1e-6)
                                      .s("dtype", "bf16").s("kv_dtype", "f32")),
        G("kv_store_streamed", "M", 3,
          a.i("M", R).i("head_dim", 8).i("n_head_kv", 2).i("block_size", 8)
           .s("kv_dtype", "i8")),
        G("rope", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head", 2).i("n_head_kv", 1)
                          .d("theta", 1e4).d("scale", 1.0).s("mode", "neox")),
        G("rope_rows", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head", 2).i("n_head_kv", 1)
                          .d("theta", 1e4).d("scale", 1.0).s("mode", "neox")),
        G("qk_norm_rope", "M", 3, a.i("M", R).i("head_dim", 8).i("n_head", 2).i("n_head_kv", 1)
                                  .d("theta", 1e4).d("eps", 1e-6)),
        G("rope_table", "M", 3, a.i("M", R).i("rot", 8).d("theta", 1e4).d("scale", 1.0)
                                .s("dtype", "f32")),
        G("quant_roundtrip", "M", 3, a.i("M", R).i("n", 64).i("block", 32).s("format", "fp4_e2m1")
                                     .s("scale", "ue8m0").s("dtype", "bf16")),
        G("softmax_pool", "M", 3, a.i("M", R).i("n", 8).i("ratio", 2).s("dtype", "bf16")),
        G("attn_sparse_sink", "M", 3, a.i("M", R).i("heads", 2).i("dim", 8).i("window", 4).i("ratio", 2)
                                      .i("topk", 3).d("scale", 0.35).s("dtype", "f32")),
        G("index_score", "M", 3, a.i("M", R).i("heads", 2).i("dim", 8).i("ratio", 2).i("width", 5)
                                 .d("wscale", 0.25).s("dtype", "bf16")),
        G("index_candidates", "M", 3, a.i("M", R).i("width", 20).i("block", 8).i("topk_blocks", 2)
                                      .i("ratio", 1)),
        G("index_topk", "M", 3, a.i("M", R).i("width", 9).i("topk", 4).i("ratio", 2)),
        G("index_topk", "M", 3, a.i("M", R).i("width", 9).i("topk", 4).i("ratio", 2).i("block", 2)),
        G("index_score", "M", 3, a.i("M", R).i("heads", 2).i("dim", 8).i("ratio", 2).i("width", 5)
                                 .d("wscale", 0.25).s("dtype", "bf16").i("row_part", 2)),
        G("entry_store", "M", 3, a.i("M", R).i("n", 8).i("block_size", 2).s("dtype", "bf16")),
        G("token_map", "M", 3, a.i("M", R).i("n_vocab", 11)),
        G("gemm_nt_ggml", "M", 3, a.i("M", R).i("N", 5).i("K", 64).s("type", "q8_0").s("dtype", "bf16")),
        G("stream_gate_add", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).d("eps", 1e-6).d("gate_eps", 1e-6)
                                     .s("dtype", "bf16")),
        G("ds41_rope_rows", "M", 3, a.i("M", R).i("n_head", 2).i("head_dim", 12).i("rot", 8).i("off", 4)
                               .s("mode", "gptj").i("inverse", 0).s("dtype", "f32")),
        G("qsa_block_key", "M", 2, a.i("M", R).i("n", 32).i("ratio", 4).i("rotary_dim", 8)
                                   .d("eps", 1e-6).d("theta", 1e4).s("dtype", "bf16")),
        G("qsa_score", "M", 4, a.i("M", R).i("n", 32).i("heads", 2).i("blocks", 6).i("seqs", 2)
                               .s("dtype", "bf16")),
        G("qsa_select", "M", 4, a.i("M", R).i("blocks", 6).i("topk", 3).i("ratio", 4).i("seqs", 2)),
        G("kv_resolve", "M", 3, a.i("M", R).i("blocks", 8).i("slots", 6).i("sel_pitch", 4)
                                 .i("block_bytes", 8)),
        G("qsa_tail_store", "M", 4, a.i("M", R).i("n", 32).i("ratio", 4).i("ring", 6).i("seqs", 2)
                                    .s("dtype", "bf16")),
        G("qsa_work", "M", 6, a.i("M", R).i("n", 32).i("ratio", 4).i("ring", 6).i("seqs", 2)
                              .i("work", 8).s("dtype", "bf16")),
        G("dflash_conv", "T", 6, a.i("T", R).i("hidden_size", 32).i("taps", 2).i("group_size", 16)
                                 .i("NG", 2).i("block_size", 4).s("dtype", "bf16")),
        G("scale_rows", "M", 3, a.i("M", R).i("n", 8).s("act", "sigmoid").s("dtype", "f32")),
        G("router_topk", "M", 3, a.i("M", R).i("n_expert", 6).i("top_k", 2).i("norm", 1)
                                 .s("dtype", "f32")),
        G("router_topk_scatter", "M", 3, a.i("M", R).i("n_expert", 6).i("n_local", 4)
                                         .i("top_k", 2).i("norm", 1).s("dtype", "f32")),
        G("router_gemm_topk_scatter", "M", 3, a.i("M", R).i("K", 32).i("n_expert", 4)
                                              .i("n_local", 4).i("top_k", 2).i("norm", 0)
                                              .s("dtype", "f32")),
        G("router_sigmoid_gemm_topk_scatter", "M", 3, a.i("M", R).i("K", 32).i("n_expert", 4)
                                                      .i("n_local", 4).i("top_k", 2).i("norm", 1)
                                                      .d("route_scale", 3.16).s("dtype", "bf16")),
        G("moe_scatter", "M", 3, a.i("M", R).i("n_expert", 6).i("top_k", 2)),
        G("moe_gemm", "M", 3, a.i("M", R).i("N", 16).i("K", 32).i("n_expert", 4).i("top_k", 2)
                              .s("a_order", "token").s("dtype", "f32")),
        G("moe_gemm_ggml", "M", 3, a.i("M", R).i("N", 16).i("K", 64).i("n_expert", 4).i("top_k", 2)
                                   .s("a_order", "token").s("type", "q8_0").s("dtype", "f32")),
        G("moe_gemm_q", "M", 3, a.i("M", R).i("N", 16).i("K", 128).i("n_expert", 4).i("top_k", 2)
                                .i("group", 128).s("a_order", "token").s("dtype", "fp8a8")),
        G("moe_gemm_q", "M", 3, a.i("M", R).i("N", 16).i("K", 128).i("n_expert", 4).i("top_k", 2)
                                .i("group", 128).s("a_order", "token").s("dtype", "w4a8")),
        G("moe_gemm_q", "M", 3, a.i("M", R).i("N", 16).i("K", 128).i("n_expert", 4).i("top_k", 2)
                                .i("group", 128).s("a_order", "sorted").s("dtype", "w4a8")),
        G("moe_gemm_q", "M", 3, a.i("M", R).i("N", 16).i("K", 128).i("n_expert", 4).i("top_k", 2)
                                .i("group", 128).s("a_order", "token").s("dtype", "w4a4")),
        G("moe_gemm_q", "M", 3, a.i("M", R).i("N", 16).i("K", 128).i("n_expert", 4).i("top_k", 2)
                                .i("group", 128).s("a_order", "sorted").s("dtype", "w4a4")),
        G("moe_gemm_q_mod4", "M", 3, a.i("M", R).i("N", 16).i("K", 128).i("n_expert", 5)
                                     .i("top_k", 2).i("group", 128).s("a_order", "sorted")
                                     .s("dtype", "fp8a8")),
        G("moe_gemm_q_relu2_fp8", "M", 3, a.i("M", R).i("N", 64).i("K", 128).i("n_expert", 4)
                                          .i("top_k", 2).i("group", 128).i("a_group", 32)
                                          .i("parts", 1).d("limit", 16.0).i("round", 1)
                                          .i("out_group", 32).i("ue8m0", 1)
                                          .s("a_order", "token").s("dtype", "mxfp4a8")),
        G("moe_gemm_q_sparse6", "M", 3, a.i("M", R).i("N", 16).i("K", 128).i("n_expert", 13)
                                     .i("top_k", 2).i("group", 128).i("skip_mod6", 0)
                                     .s("a_order", "token").s("dtype", "fp8a8")),
        G("moe_gemm_q_sparse6", "M", 3, a.i("M", R).i("N", 16).i("K", 128).i("n_expert", 13)
                                     .i("top_k", 2).i("group", 128).i("skip_mod6", 5)
                                     .s("a_order", "sorted").s("dtype", "w4a8")),
        G("moe_gather", "M", 3, a.i("M", R).i("n", 8).i("top_k", 2).s("dtype", "f32")),
        G("row_topk", "M", 3, a.i("M", R).i("N", 20).i("R", 4).s("dtype", "f32")),
        G("row_topk_merge", "M", 3, a.i("M", R).i("R", 4).i("world_size", 2).s("dtype", "f32")),
        G("pair_argmax", "M", 3, a.i("M", R).i("n", 4).s("dtype", "f32")),
        G("logit_rerank", "M", 3, a.i("M", R).i("R", 4).i("n_vocab", 20).i("n_embd", 8)
                                  .s("dtype", "f32")),
        G("gdn_conv_prep", "M", 6, a.i("M", R).i("head_k", 8).i("head_v", 8).i("chunk", 4)
                                   .i("conv_width", 4).i("n_head_k", 1).i("n_head_v", 2)
                                   .i("n_seq", 2)),
        /* One sequence: a fixture's cu_seqlens spreads the ranged value (here q_len, not the
         * token count) over the sequences. */
        G("gdn_conv_update", "q_len", 2, a.i("q_len", R).i("head_k", 8).i("head_v", 8)
                                         .i("conv_width", 4).i("n_head_k", 1).i("n_head_v", 2)),
        G("gdn_kkt_solve", "M", 6, a.i("M", R).i("head_k", 8).i("head_v", 8).i("chunk", 4)
                                   .i("n_head_k", 1).i("n_head_v", 2).i("n_seq", 2)),
        G("gdn_chunk_scan", "M", 6, a.i("M", R).i("head_k", 8).i("head_v", 8).i("chunk", 4)
                                    .i("n_head_k", 1).i("n_head_v", 2).i("n_seq", 2)),
        G("gdn_recurrent_update", "q_len", 2, a.i("q_len", R).i("head_k", 8).i("head_v", 8)
                                              .i("n_head_k", 1).i("n_head_v", 2)),
        G("gdn_conv_recurrent_update", "q_len", 2, a.i("q_len", R).i("head_k", 8).i("head_v", 8)
                                                   .i("conv_width", 4).i("n_head_k", 1)
                                                   .i("n_head_v", 2)),
        G("gdn_conv_update_tree", "q_len", 2, a.i("q_len", R).i("head_k", 8).i("head_v", 8)
                                              .i("conv_width", 4).i("n_head_k", 1).i("n_head_v", 2)),
        G("gdn_recurrent_update_tree", "q_len", 2, a.i("q_len", R).i("head_k", 8).i("head_v", 8)
                                                   .i("n_head_k", 1).i("n_head_v", 2)),
        G("gdn_conv_recurrent_update_tree", "q_len", 2, a.i("q_len", R).i("head_k", 8)
                                                        .i("head_v", 8).i("conv_width", 4)
                                                        .i("n_head_k", 1).i("n_head_v", 2)),
        G("gdn_gated_rmsnorm", "M", 3, a.i("M", R).i("channels", 8).d("eps", 1e-6).s("act", "silu")),
        G("rda_v_scale", "M", 3, a.i("M", R).i("heads", 2).i("head_v", 8).s("dtype", "bf16")),
        G("all_reduce", "numel", 16, a.i("world_size", 1).i("numel", R).s("dtype", "f32")
                                     .i("exact", 1)),
        G("all_gather", "numel", 16, a.i("world_size", 1).i("numel", R).s("dtype", "f32")),
        G("ar_reduce_scatter", "numel", 16, a.i("world_size", 1).i("numel", R).s("dtype", "f32")),
        G("all_gather_pack", "numel", 16, a.i("world_size", 1).i("numel", R).i("n_seg", 2).s("dtype", "f32")),
        G("embed_lookup", "M", 3, a.i("M", R).i("n_embd", 8).i("n_vocab", 20).s("dtype", "f32")),
        G("embed_lookup_q", "M", 3, a.i("M", R).i("n_embd", 8).i("n_vocab", 20)
                                    .s("dtype", "fp8_e4m3")),
        G("logits_gemm", "M", 3, a.i("M", R).i("n_vocab", 20).i("n_embd", 8).s("dtype", "f32")),
        G("logits_gemm_ggml", "M", 3, a.i("M", R).i("n_vocab", 20).i("n_embd", 64).s("type", "q8_0").s("dtype", "f32")),
        G("embed_lookup_planes", "M", 3, a.i("M", R).i("n_embd", 64).i("n_vocab", 20).i("group", 32).s("dtype", "f32")),
        G("embed_lookup_ggml", "M", 3, a.i("M", R).i("n_embd", 64).i("n_vocab", 20).s("type", "q8_0").s("dtype", "f32")),
        G("sample_penalties", "M", 2, a.i("M", R).i("n_vocab", 64)),
        G("sample_dry", "M", 2, a.i("M", R).i("n_vocab", 64)),
        G("sample_ngram_ban", "M", 2, a.i("M", R).i("n_vocab", 64)),
        G("sample_temp", "M", 2, a.i("M", R).i("n_vocab", 64)),
        G("sample_topk", "M", 2, a.i("M", R).i("n_vocab", 64)),
        G("sample_topp", "M", 2, a.i("M", R).i("n_cand", 16)),
        G("sample_minp", "M", 2, a.i("M", R).i("n_cand", 16)),
        G("sample_typical", "M", 2, a.i("M", R).i("n_cand", 16)),
        G("sample_xtc", "M", 2, a.i("M", R).i("n_cand", 16)),
        G("sample_mask", "M", 2, a.i("M", R).i("n_vocab", 64)),
        G("sample_logit_bias", "M", 2, a.i("M", R).i("n_vocab", 64)),
        G("sample_pick", "M", 2, a.i("M", R).i("n_cand", 16)),
        G("sample_merge_topk", "M", 2, a.i("M", R).i("n_cand", 16)),
        G("sample_argmax", "M", 2, a.i("M", R).i("n_vocab", 64)),
        G("sample_logprobs", "M", 2, a.i("M", R).i("n_vocab", 64).i("k", 4)),
        G("ln_mod", "M", 4, a.i("M", R).i("n", 8).d("eps", 1e-6).s("dtype", "bf16")),
        G("gate_add", "M", 4, a.i("M", R).i("n", 8).s("dtype", "bf16")),
        G("timestep_embed", "M", 3, a.i("M", R).i("n", 8).d("scale", 1000.0)
                                    .d("max_period", 10000.0).d("clamp_min", 0.3).s("dtype", "f32")),
        /* The curve form: the same op over a precomputed table instead of the sinusoid. */
        G("timestep_embed", "M", 3, a.i("M", R).i("n", 8).i("curve", 5).d("clamp_min", 0.3)
                                    .s("dtype", "f32")),
        G("gather_rows2", "M", 4, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("lane_gather", "M", 4, a.i("M", R).i("n", 8).i("stride", 4).s("dtype", "bf16")),
        G("lane_store", "M", 4, a.i("M", R).i("n", 8).i("stride", 8).s("dtype", "bf16")),
        G("randn_lanes", "M", 4, a.i("M", R).i("n", 8).i("stride", 4).s("dtype", "bf16")),
        G("flow_euler", "M", 4, a.i("M", R).i("n", 8).i("stride", 4).s("dtype", "bf16")),
        G("flow_euler", "M", 4, a.i("M", R).i("n", 8).i("stride", 4).s("dtype", "bf16").i("renorm", 1)),
        G("flow_sampler", "M", 4, a.i("M", R).i("n", 8).i("stride", 4).s("dtype", "bf16")),
        G("kd_input", "M", 4, a.i("M", R).i("n", 4).i("stride", 4).s("dtype", "bf16")),
        G("kd_step", "M", 4, a.i("M", R).i("n", 4).i("stride", 4).s("pred", "eps")
                             .s("dtype", "bf16")),
        G("chan_affine", "M", 2, a.i("M", R).i("n", 3).s("mul", "1 2 3").s("add", "0 1 2")
                                 .s("mode", "fma").s("dtype", "bf16")),
        G("conv2d_nhwc", "M", 16, a.i("M", R).i("cin", 2).i("cout", 3).i("k", 3).i("stride", 1)
                                  .s("pad", "same").i("up", 1).s("dtype", "bf16")),
        G("im2col_nhwc", "M", 16, a.i("M", R).i("cin", 2).i("k", 3).i("stride", 1)
                                  .s("pad", "same").i("up", 1).s("dtype", "bf16")),
        G("im2col_nhwc", "M", 16, a.i("M", R).i("cin", 2).i("k", 3).i("stride", 1)
                                  .s("pad", "same").i("up", 1).i("dil", 2).s("dtype", "bf16")),
        G("max_pool_nhwc", "M", 16, a.i("M", R).i("cin", 3).i("k", 2).i("stride", 2)
                                    .s("dtype", "bf16")),
        G("l2norm_chan", "M", 3, a.i("M", R).i("n", 8).s("act", "silu").s("dtype", "f32")),
        G("d2s_add", "M", 16, a.i("M", R).i("cin", 4).i("cout", 2).i("ft", 1).s("dtype", "bf16")),
        G("s2d_avg_add", "M", 16, a.i("M", R).i("cin", 2).i("cout", 4).i("ft", 1).s("dtype", "bf16")),
        G("to_rgba8", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("gelu_tanh", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("gelu_quick", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("scatter_add_rows", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("add_scaled", "M", 3, a.i("M", R).i("n", 8).d("alpha", 0.2).s("dtype", "f32")),
        G("pixel_unshuffle", "M", 16, a.i("M", R).i("C", 3).i("r", 2).s("dtype", "bf16")),
        G("pixel_shuffle", "M", 16, a.i("M", R).i("C", 3).i("r", 2).s("dtype", "bf16")),
        G("conv2d_dw", "M", 16, a.i("M", R).i("n", 5).i("width", 4).i("k", 3).s("act", "gelu")
                                .s("dtype", "bf16")),
        G("wavelet_blur", "M", 7, a.i("M", R).i("n", 3).s("dtype", "f32")),
        G("attn_swin", "M", 16, a.i("M", R).i("head_dim", 4).i("n_head", 2).i("width", 4)
                                .i("win_h", 2).i("win_w", 2).i("shift_h", 1).i("shift_w", 1)
                                .d("scale", 0.5).s("dtype", "bf16")),
        G("attn_xca_map", "M", 3, a.i("M", R).i("head_dim", 4).i("n_head", 2).s("dtype", "bf16")),
        G("attn_xca_apply", "M", 3, a.i("M", R).i("head_dim", 4).i("n_head", 2).s("dtype", "bf16")),
        G("gate_mix", "M", 3, a.i("M", R).i("n", 8).s("dtype", "bf16")),
        G("attn_prefix_self", "q_len", 3, a.i("q_len", R).i("head_dim", 8).i("gqa", 2)
                                          .i("block_size", 4).i("causal", 1).s("q_dtype", "bf16")
                                          .s("kv_dtype", "bf16").i("n_head", 4).i("ctx", 5)),
        G("mhc_pre", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).i("iterations", 20).d("eps", 1e-5)
                             .d("hc_eps", 1e-6).s("dtype", "f32")),
        G("mhc_pre_partial", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).i("chunk", 8).i("first", 1)
                                     .i("chunks", 2).s("dtype", "f32")),
        G("mhc_pre_finish", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).i("iterations", 20)
                                    .d("eps", 1e-5).d("hc_eps", 1e-6).i("chunk", 8)
                                    .s("dtype", "f32")),
        G("mhc_post", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).s("dtype", "f32")),
        G("mhc_contract", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).s("dtype", "f32")),
        G("mhc_mix", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).i("iterations", 20).d("eps", 1e-5)
                             .d("hc_eps", 1e-6).s("dtype", "f32")),
        G("mhc_collapse", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).s("dtype", "f32")),
        G("mhc_head", "M", 3, a.i("M", R).i("n", 8).i("hc", 4).d("eps", 1e-6).d("hc_eps", 1e-6)
                              .i("eps_outside", 1).s("dtype", "f32")),
        G("kda_update", "M", 3, a.i("M", R).i("heads", 2).i("head_k", 8).i("head_v", 8)
                                .d("lower_bound", -5.0).d("scale", 0.35).d("l2_eps", 1e-6)
                                .s("mode", "prefill").s("dtype", "f32")),
        G("ssd_update", "M", 3, a.i("M", R).i("heads", 4).i("head_dim", 4).i("d_state", 8)
                                .i("groups", 2).s("mode", "prefill").s("dtype", "f32")),
        G("gdp_update", "M", 3, a.i("M", R).i("heads", 2).i("head_k", 8).i("head_v", 4)
                                .i("householder", 3).d("scale", 0.35).d("l2_eps", 1e-6)
                                .s("mode", "prefill").s("dtype", "f32")),
        G("gdp_chunk", "M", 3, a.i("M", R).i("heads", 2).i("head_k", 8).i("head_v", 4)
                               .i("householder", 3).i("chunk", 4).d("scale", 0.35)
                               .d("l2_eps", 1e-6).s("dtype", "f32")),
        G("mla_attn", "M", 3, a.i("M", R).i("latent_dim", 8).i("heads", 2).i("blocks", 2)
                              .i("block_size", 4).d("scale", 0.125).s("dtype", "f32")),
        G("mla_project", "M", 3, a.i("M", R).i("heads", 2).i("head_dim", 4).i("latent_dim", 6)
                                 .s("mode", "absorb").s("dtype", "bf16")),
        G("mla_attn_paged", "M", 3, a.i("M", R).i("heads", 2).i("latent_dim", 8).i("rope_dim", 4)
                                    .i("block_size", 4).d("scale", 0.25).i("ctx", 6)
                                    .s("dtype", "f32")),
        G("dsa_score", "M", 4, a.i("M", R).i("n", 8).i("heads", 2).i("blocks", 3).i("seqs", 2)
                               .s("dtype", "fp8_e4m3")),
        G("dsa_pool", "M", 3, a.i("M", R).i("n", 8).i("ratio", 4).s("dtype", "bf16")),
        G("dsa_query", "M", 3, a.i("M", R).i("n", 8).s("dtype", "bf16")),
        G("gemm_nt_f32", "M", 3, a.i("M", R).i("N", 20).i("K", 40).s("dtype", "bf16")),
        G("swiglu_clamped", "M", 3, a.i("M", R).i("n", 8).d("limit", 0.5).s("dtype", "f32")),
        G("swiglu_oss", "M", 3, a.i("M", R).i("n", 8).d("alpha", 1.702).d("limit", 7.0).s("dtype", "f32")),
        G("moe_bias_add", "M", 3, a.i("M", R).i("N", 8).i("n_expert", 4).i("top_k", 2).s("dtype", "f32")),
        G("swiglu_step", "M", 3, a.i("M", R).i("n", 8).d("limit", 0.5).s("dtype", "f32")),
        G("router_sigmoid_group_topk", "M", 3, a.i("M", R).i("n_expert", 8).i("top_k", 2)
                                               .i("n_group", 4).i("topk_group", 2).i("norm", 1)
                                               .d("route_scale", 2.5).s("dtype", "f32")),
        G("router_sigmoid_topk", "M", 3, a.i("M", R).i("n_expert", 6).i("top_k", 2).i("norm", 1)
                                         .d("route_scale", 2.5).s("dtype", "f32")),
        G("router_scored_topk", "M", 3, a.i("M", R).i("n_expert", 6).i("top_k", 2).i("norm", 1)
                                        .d("route_scale", 1.5).s("score", "sqrtsoftplus")
                                        .s("dtype", "f32")),
        G("router_ernie_topk", "M", 3, a.i("M", R).i("n_expert", 6).i("top_k", 2).i("norm", 1)
                                       .s("dtype", "f32")),
        G("conv1d", "M", 8, a.i("M", R).i("cin", 2).i("cout", 3).i("k", 3).i("dil", 1)
                            .s("dtype", "f32")),
        G("conv_t1d", "M", 8, a.i("M", R).i("cin", 2).i("cout", 3).i("stride", 2).s("dtype", "f32")),
        G("snake", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("cfg_topk_sample", "M", 4, a.i("M", R).i("n_vocab", 64).i("k", 8).i("rep", 2)
                                     .d("cfg", 1.5).i("stream", 0).s("dtype", "f32")),
        G("rvq_embed", "M", 3, a.i("M", R).i("n_embd", 8).i("n_codes", 3).i("vocab", 16)
                               .i("off0", 4).d("scale", 1.0).s("dtype", "bf16")),
        G("frame_mix_store", "M", 2, a.i("M", R).i("n_embd", 8).i("L", 3).i("stride", 4)
                                     .i("rep", 2).s("dtype", "bf16")),
        G("end_status", "M", 2, a.i("M", R).i("end", 5).i("rep", 2)),
        G("stop_status", "M", 2, a.i("M", R).i("min_frame", 4).i("cap", 16)),
        G("spec_polar", "M", 2, a.i("M", R).i("n", 9).s("dtype", "bf16").d("clip", 100.0)),
        G("irfft", "M", 2, a.i("M", R).i("n_fft", 12)),
        G("istft_ola", "M", 2, a.i("M", R).i("n_fft", 16).i("hop", 4).i("lead", 6)),
        G("kaldi_fbank", "M", 2, a.i("M", R).i("frame", 24).i("shift", 8).i("bins", 9).i("n_mel", 5)
                                  .i("cmn", 1).s("dtype", "f32")),
        G("stats_pool", "M", 6, a.i("M", R).i("n", 8).s("dtype", "f32").i("n_seq", 2)),
        G("gauss_sample", "M", 2, a.i("M", R).i("n", 8).i("stream", 1).d("min_std", 1e-4)
                                   .s("dtype", "bf16")),
        G("ras_pick", "M", 2, a.i("M", R).i("win", 4).i("lo", 1).i("hi", 9).i("rep", 1)),
        G("vq_encode", "M", 3, a.i("M", R).i("n", 16).i("dim", 4).i("bins", 24)
                                .s("dtype", "f32")),
        G("vq_euclidean", "M", 3, a.i("M", R).i("n", 16).i("bins", 24).s("dtype", "f32")),
        G("elu", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("resample_nearest", "M", 6, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("fourier_embed", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("win_input", "M", 8, a.i("M", R).i("n_lat", 4).i("n_zero", 2).i("n_cond", 3)
                               .i("stride", 4).s("dtype", "bf16")),
        G("win_prep", "M", 8, a.i("M", R).i("n", 4).i("stride", 4).i("ov", 2).s("dtype", "bf16")),
        G("win_finish", "M", 8, a.i("M", R).i("n", 4).i("n_cond", 3).i("stride", 4).i("ov", 2)
                                .s("dtype", "bf16")),
        G("chan_split", "M", 3, a.i("M", R).i("n", 4).i("parts", 2).s("dtype", "f32")),
        G("interleave2", "M", 4, a.i("M", R).s("dtype", "f32")),
        G("iota", "M", 4, a.i("M", R).i("start", 0).i("step", 1)),
        G("cu_repeat", "M", 3, a.i("M", R).i("mult", 2)),
        G("int_affine", "M", 3, a.i("M", R).s("src", "0 -1 2").s("mul", "2 0 4").s("add", "-1 5 -3")),
        G("sub_i32", "M", 3, a.i("M", R)),
        G("frame_store", "M", 2, a.i("M", R).i("n_codes", 4).i("stride", 6).i("rep", 2)
                                 .i("skip", 0)),
        G("rms_mod", "M", 4, a.i("M", R).i("n", 8).d("eps", 1e-6).i("gated", 1).s("dtype", "bf16")),
        G("rms_mod_had_quant_i8g", "M", 4, a.i("M", R).i("n", 256).d("eps", 1e-6).i("group", 128)
                                            .i("gated", 1).s("dtype", "bf16").s("norm", "layer")),
        G("flow_x0_step", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("flow_res_multistep", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("patch_unfold", "M", 32, a.i("M", R).i("C", 3).i("pt", 1).i("ph", 2).i("pw", 2)
                                   .s("mul", "1 2 3").s("add", "0 1 2").s("dtype", "f32")),
        G("vtile_gather", "M", 60, a.i("M", R).i("n", 8).i("tile", 2).i("overlap", 1)
                                   .i("frames", 3).i("period", 15).i("n_reg", 2)
                                   .s("dtype", "f32")),
        G("vtile_stitch", "M", 108, a.i("M", R).i("tile", 2).i("overlap", 1).i("scale", 2)
                                    .i("pt", 2).i("skip", 1).i("keep", 2).i("blend", 1)
                                    .i("period", 13).s("mean", "0.485 0.456 0.406")
                                    .s("std", "0.229 0.224 0.225")),
        G("grid_pos3", "M", 40, a.i("M", R).i("T", 2).i("H", 3).i("W", 4).i("period", 27)
                                .d("scale", 1.0)),
        G("snake_aa", "M", 8, a.i("M", R).i("n", 8).i("ratio", 2).i("k", 12).s("dtype", "f32")),
        G("fsq_tanh_round", "M", 4, a.i("M", R).i("n", 8).d("scale", 9.0).s("dtype", "f32")),
        G("cfg_zero_euler", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        /* A 3 x 3 x 3 grid in boxes of 2 and two dense segments of its 27 rows; attn_vsa at
         * k = 1, the one selection its description draws. */
        G("vsa_select", "M", 81, a.i("M", R).i("head_dim", 8).i("tile_t", 2).i("tile_h", 2)
                                 .i("tile_w", 2).i("patch", 1).d("sparsity", 0.8)
                                 .s("dtype", "f32")),
        G("attn_vsa", "M", 81, a.i("M", R).i("head_dim", 8).i("tile_t", 2).i("tile_h", 2)
                               .i("tile_w", 2).i("patch", 1).d("sparsity", 0.9)
                               .s("dtype", "f32")),
        G("conv3d_ndhwc", "M", 27, a.i("M", R).i("cin", 3).i("cout", 5).i("k", 3).i("kt", 3)
                                   .s("dtype", "f32")),
        G("group_norm", "M", 4, a.i("M", R).i("n", 8).i("groups", 2).d("eps", 1e-5)
                                .s("act", "silu").s("dtype", "f32")),
        G("tconv_dw", "M", 8, a.i("M", R).i("n", 8).i("k", 5).s("dtype", "f32")),
        G("resize_bilinear", "M", 8, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("patch_fold", "M", 8, a.i("M", R).i("C", 3).i("pt", 1).i("ph", 2).i("pw", 2)
                                .s("mul", "1 2 3").s("add", "0 1 2").s("dtype", "f32")),
        G("flow_renoise", "M", 3, a.i("M", R).i("n", 8).i("stream", 1).s("dtype", "f32")),
        G("cond_aug", "M", 3, a.i("M", R).i("n", 8).i("stream", 2).d("aug", 0.999)
                             .s("dtype", "f32")),
        /* The drawn frame is 20 latent units a side (ref_shapes.cpp), so a tile of 16 with
         * overlap 4 splits it 2 x 2: the plan has 4 rows, the crop (ratio 16) 4 tiles of 256
         * pixels -- 512 x 512 px of plane into 4 x 256 x 256 = 262144 rows -- and the join
         * blends 4 x 16 x 16 = 1024 moment rows into the 400-row canvas. */
        G("vtile_plan", "M", 4, a.i("M", R).i("tile", 16).i("overlap", 4).i("ratio", 16)),
        G("vtile_crop", "M", 262144, a.i("M", R).i("tile", 16).i("overlap", 4).i("ratio", 16)
                                    .s("dtype", "f32")),
        G("vtile_join", "M", 400, a.i("M", R).i("tile", 16).i("overlap", 4).i("n", 48)
                                 .s("dtype", "bf16")),
        G("attn_cross", "M", 6, a.i("M", R).i("head_dim", 8).i("gqa", 2).i("causal", 0)
                                .s("dtype", "f32").i("n_head", 2)),
        G("table_add", "M", 3, a.i("M", R).i("n", 8).i("L", 3).s("dtype", "f32")),
        G("mix_rows", "M", 3, a.i("M", R).i("n", 8).i("k", 4).s("dtype", "f32")),
        G("chan_stats", "M", 3, a.i("M", R).i("n", 8).s("mode", "norm").s("dtype", "f32")),
        G("rope_split", "M", 3, a.i("M", R).i("n_head", 2).i("head_dim", 8).i("dim", 16)
                                .i("n_dims", 3).d("theta", 10000.0).s("max", "20 2048 2048")
                                .s("dtype", "f32")),
        G("head_gate", "M", 3, a.i("M", R).i("n_head", 2).i("head_dim", 8).s("dtype", "f32")),
        G("ltx_guide", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("pixel_norm", "M", 4, a.i("M", R).i("n", 8).d("eps", 1e-6).s("form", "rsqrt")
                                .i("ileave", 2).d("mult", 2.5).s("dtype", "f32")),
        /* M 7 is a cube of side 1 and 14 one of side 2, so the zero-row call sees the volume
         * change. */
        G("d2s3d", "M", 7, a.i("M", R).i("C", 3).i("st", 2).i("sh", 2).i("sw", 2).s("dtype", "f32")),
        G("s2d3d", "M", 7, a.i("M", R).i("C", 6).i("st", 1).i("sh", 1).i("sw", 1)
                           .i("group", 2).s("mode", "mean").s("dtype", "f32")),
        G("pix_patch", "M", 4, a.i("M", R).i("p", 2).i("C", 3).s("dtype", "f32")),
        G("stft_logmel", "M", 3, a.i("M", R).i("hop", 4).i("nfft", 8).i("n_mel", 3).i("ch", 2)
                                 .s("dtype", "f32")),
        G("bwe_up", "M", 6, a.i("M", R).i("ratio", 3).i("ch", 2).s("dtype", "f32")),
        G("tile_grid", "M", 4, a.i("M", R).i("tile", 4).i("stride", 3)),
        G("vol_index", "M", 7, a.i("M", R)),
        G("attn_na3d", "M", 7, a.i("M", R).i("head_dim", 8).i("kt", 3).i("kh", 3).i("kw", 3)
                               .s("dtype", "f32")),
        G("attn_block_select", "M", 8, a.i("M", R).i("heads", 2).i("head_dim", 8).i("grid_h", 2)
                                       .i("grid_w", 2).i("radius", 1).i("topk", 5)),
        G("attn_block_sparse", "M", 8, a.i("M", R).i("heads", 2).i("head_dim", 8).i("block", 4)
                                       .s("dtype", "f32")),
        G("tile_crop", "M", 7, a.i("M", R).i("C", 3).s("dtype", "f32")),
        G("tile_stitch", "M", 100, a.i("M", R).i("tile", 4).i("stride", 3).i("scale", 2).i("p", 2)
                                   .i("C", 3).s("dtype", "f32")),
        /* Hy4Flash ops. */
        G("attn_kv_sink", "M", 3, a.i("M", R).i("N", R + 2).i("heads", 2).i("head_dim", 6)
                                     .i("window", 3).d("scale", 0.4).s("dtype", "f32")),
        G("dfly_sel", "M", 6, a.i("M", R).i("blocks_in", 4).i("blocks", 6).i("ratio", 4).i("seqs", 2)),
        G("dsa_query_i8", "M", 3, a.i("M", R).i("n", 8).s("dtype", "bf16")),
        G("engram_gate", "M", 3, a.i("M", R).i("n", 8).i("hc", 2).d("eps", 1e-6).s("dtype", "f32")),
        G("engram_gate_ihc_attn", "M", 3, a.i("M", R).i("n", 8).i("hc", 2).i("rows", 4)
                                           .d("engram_eps", 1e-6).d("eps", 1e-6)
                                           .d("ihc_eps", 1e-5).d("hc_eps", 1e-6)
                                           .d("post_mag", 2.0).s("dtype", "bf16")),
        G("engram_ids", "M", 4, a.i("M", R).i("heads", 4).i("ngram", 3).i("pad", 2).i("map_size", 50)),
        G("engram_ids_multi", "M", 4, a.i("M", R).i("heads", 4).i("ngram", 3).i("pad", 2)
                                       .i("map_size", 50).i("n_layers", 2)),
        G("engram_norm", "M", 3, a.i("M", R).i("heads", 2).i("n", 4).d("eps", 1e-6).s("dtype", "f32")),
        G("gate_mul", "M", 3, a.i("M", R).i("n", 8).s("dtype", "f32")),
        G("grid_embed_sf", "M", 3, a.i("M", R).i("n", 8).i("side", 4).d("offset", 0.1)
                                    .s("dtype", "f32")),
        G("idx_pool_gated", "M", 3, a.i("M", R).i("n", 8).i("ratio", 4).i("rotary_dim", 4).d("eps", 1e-6)
                                       .d("theta", 1e4).s("mode", "gptj").s("dtype", "f32")),
        G("idx_pool_gated_fp8", "M", 3, a.i("M", R).i("n", 8).i("ratio", 4).i("rotary_dim", 4).d("eps", 1e-6)
                                           .d("theta", 1e4).s("mode", "gptj").s("dtype", "f32")),
        G("idx_pool_gated_i8", "M", 3, a.i("M", R).i("n", 8).i("ratio", 4).i("rotary_dim", 4).d("eps", 1e-6)
                                          .d("theta", 1e4).s("mode", "gptj").s("dtype", "f32")),
        G("idx_score", "M", 4, a.i("M", R).i("n", 8).i("heads", 2).i("blocks", 3).i("seqs", 2)
                                  .s("dtype", "f32")),
        G("ihc_post", "M", 3, a.i("M", R).i("n", 8).i("hc", 2).s("dtype", "f32")),
        G("ihc_pre", "M", 3, a.i("M", R).i("n", 8).i("hc", 2).i("rows", 4).d("eps", 1e-5)
                                 .d("hc_eps", 1e-6).d("post_mag", 2.0).s("dtype", "f32")),
        G("mla_attn_paged_sink", "M", 3, a.i("M", R).i("heads", 2).i("latent_dim", 8).i("rope_dim", 4)
                                            .i("block_size", 4).i("window", 3).d("scale", 0.25)
                                            .i("ctx", 6).s("dtype", "f32")),
        G("mla_attn_sel_sink", "M", 3, a.i("M", R).i("heads", 2).i("latent_dim", 8).i("rope_dim", 4)
                                          .i("blocks", 2).i("block_size", 4).d("scale", 0.25)
                                          .s("dtype", "f32")),
        G("mla_expand_gate", "M", 3, a.i("M", R).i("heads", 2).i("k_dim", 4).i("v_dim", 5)
                                        .i("latent_dim", 6).s("dtype", "bf16")),
        G("mla_expand_gate_had_quant_i8g", "M", 3, a.i("M", R).i("heads", 2).i("k_dim", 4).i("v_dim", 16)
                                                    .i("latent_dim", 6).i("group", 16).s("dtype", "bf16")),
        G("mla_kv_split", "M", 3, a.i("M", R).i("heads", 2).i("k_dim", 4).i("v_dim", 5)
                                     .i("rope_dim", 2).s("dtype", "f32")),
        G("mla_project_kv", "M", 3, a.i("M", R).i("heads", 2).i("k_dim", 4).i("v_dim", 5)
                                       .i("latent_dim", 6).s("mode", "expand").s("dtype", "bf16")),
        G("rmsnorm_ihc_junction", "M", 3, a.i("M", R).i("n", 8).i("hc", 2).i("rows", 4)
                                              .d("eps", 1e-6).d("ihc_eps", 1e-5).d("hc_eps", 1e-6)
                                              .d("post_mag", 2.0).s("dtype", "f32")),
        G("swiglu_clamped_had_quant_i8g", "M", 3, a.i("M", R).i("n", 32).d("limit", 0.5).i("group", 16)
                                                   .s("dtype", "f32")),
        /* Mistral 5 / NemoChonk ops. */
        G("clamped_relu2", "M", 3, a.i("M", R).i("n", 16).d("clamp_scale", 16.0).s("dtype", "bf16")),
        G("gdp_conv_step", "M", 4, a.i("M", R).i("channels", 16).i("width", 4).i("seqs", 2)
                                    .s("dtype", "bf16")),
        G("gdp_recurrence", "M", 4, a.i("M", R).i("n_heads", 2).i("k_dim", 8).i("v_dim", 8)
                                     .i("num_householder", 3).i("seqs", 2).i("has_lower_bound", 0)
                                     .d("lower_bound", -20.0).s("dtype", "bf16")),
        G("gdp_rmsnorm_gated", "M", 3, a.i("M", R).i("n_heads", 2).i("head_dim", 8).d("eps", 1e-5)
                                        .s("dtype", "bf16")),
        G("quant_fp8_pow2", "M", 3, a.i("M", R).i("n", 16).s("dtype", "bf16")),
        G("sparse_mqa_attn", "M", 3, a.i("M", R).i("n_head", 2).i("head_dim", 16).i("max_sel", 4)
                                      .i("block_size", 4).d("scale", 0.25).s("dtype", "bf16")
                                      .s("kv_dtype", "bf16")),
        G("wide_res_init", "M", 3, a.i("M", R).i("n", 16).i("streams", 3).s("dtype", "bf16")),
        G("wide_res_read_rmsnorm", "M", 3, a.i("M", R).i("n", 16).i("streams", 3).d("eps", 1e-5)
                                            .s("dtype", "bf16")),
        G("wide_res_write", "M", 3, a.i("M", R).i("n", 16).i("streams", 3).d("max_forget", 0.1)
                                     .s("dtype", "bf16")),
        G("relu2_clamped_quant_fp8", "M", 3, a.i("M", R).i("n", 32).d("limit", 16.0).i("group", 32)
                                              .s("dtype", "bf16")),
        G("relu2_clamped_had_quant_i8g", "M", 3, a.i("M", R).i("n", 128).d("limit", 16.0).i("group", 128)
                                                  .s("dtype", "bf16")),
        G("wres_read_had_quant_i8g", "M", 3, a.i("M", R).i("n", 128).i("streams", 2).d("eps", 1e-6)
                                              .i("group", 128).s("dtype", "bf16")),
        G("gdp_gate_norm_had_quant_i8g", "M", 3, a.i("M", R).i("n", 128).i("head_dim", 64)
                                                  .d("eps", 1e-5).i("group", 128).s("dtype", "bf16")),
    };
}
#undef G

/* Ops whose description declines every geometry (a rotation, a candidate merge or a signed index
 * cannot be drawn; ref_shapes.cpp says why). The sweeps skip them; their hand cases above cover
 * them. */
bool undrawable(const char* op) {
    // Complete raster grids need the hand-built cases in nemotron35_test, not random indices.
    return !std::strcmp(op, "sample_merge_topk") || !std::strcmp(op, "gather_rows2") ||
           !std::strcmp(op, "pixtral_merge") || !std::strcmp(op, "ds41_pack3x3") ||
           /* sample_logprobs rows (sorted pairs, positive sums): avx_check_hand.cpp builds them */
           !std::strcmp(op, "lili_cand") ||
           /* Whole raster grids with segment boundaries: the window_order cases here and in
            * avx_check_hand.cpp build them. */
           !std::strcmp(op, "window_order") ||
           /* flow_sampler refuses sampler id 2 and the inpaint flag, both of which a random
            * draw of its sampler / flags operands would produce; the hand-built er_sde and
            * euler_ancestral parity cases build its operands. The exclusion is not free: it
            * leaves the op's shape and geometry checks to those same hand-built cases plus the
            * one fixed entry in geometries(). */
           !std::strcmp(op, "flow_sampler");
}

uint32_t lcg(uint32_t* s) { *s = *s * 1664525u + 1013904223u; return *s >> 8; }

/* Operands built from a description, filled the way rad-kbench fills them: each fill law's domain,
 * indices in their range, cu_seqlens splitting `rows` evenly. `zero` marks the dimensions to
 * empty, for the zero-row call. */
struct Built {
    std::vector<std::vector<uint8_t>> mem;
    std::vector<RadTensor> t;
};

void fill_operand(const RadOpdDesc& d, int64_t rows, int64_t prev_lead, uint32_t seed,
                  std::vector<uint8_t>& m, RadTensor& t) {
    int64_t n = 1;
    for (uint32_t i = 0; i < d.rank; ++i) n *= d.shape[i];
    uint32_t s = seed;
    if (d.fill == RAD_FILL_INDEX) {
        if (d.flags & RAD_OPD_F_IDX_CU) {
            const int64_t S = n > 1 ? n - 1 : 1;
            for (int64_t i = 0; i < n; ++i) st_int(t.dtype, t.data, i, (i * rows) / S);
        } else if (d.flags & RAD_OPD_F_IDX_PREFIX) {
            const int64_t S = n > 1 ? n - 1 : 1;
            const int64_t T = d.idx_max > 0 ? d.idx_max - 1 : 0;
            for (int64_t i = 0; i < n; ++i) st_int(t.dtype, t.data, i, (i * T) / S);
        } else if (d.idx_const >= 0) {
            for (int64_t i = 0; i < n; ++i) st_int(t.dtype, t.data, i, d.idx_const);
        } else {
            const int64_t range = d.idx_max > 0 ? d.idx_max : (prev_lead > 0 ? prev_lead : 1);
            std::vector<int64_t> pool;
            if (d.flags & RAD_OPD_F_IDX_UNIQUE)
                for (int64_t i = 0; i < range; ++i) pool.push_back(i);
            for (int64_t i = 0; i < n; ++i) {
                if (d.flags & RAD_OPD_F_IDX_UNIQUE) {
                    if (i >= range) { st_int(t.dtype, t.data, i, -1); continue; }
                    const int64_t j = i + (int64_t)(lcg(&s) % (uint32_t)(range - i));
                    std::swap(pool[(size_t)i], pool[(size_t)j]);
                    st_int(t.dtype, t.data, i, pool[(size_t)i]);
                } else {
                    st_int(t.dtype, t.data, i, (int64_t)(lcg(&s) % (uint32_t)range));
                }
            }
        }
        return;
    }
    const int bits = rad_dtype_bits(t.dtype);
    if (bits > 0 && bits < 8) {                  /* packed codes: any bit pattern is a value */
        for (size_t i = 0; i < m.size(); ++i) m[i] = (uint8_t)lcg(&s);
        return;
    }
    if (t.dtype == RAD_E8M0) {
        for (int64_t i = 0; i < n; ++i) ((uint8_t*)t.data)[i] = (uint8_t)(123 + lcg(&s) % 9);
        return;
    }
    std::vector<float> v((size_t)n);
    for (auto& x : v) x = (float)((int)(lcg(&s) % 2001) - 1000) / 1000.0f;
    const int64_t last = d.rank ? d.shape[d.rank - 1] : 1;
    if (d.fill == RAD_FILL_SIGMOID) {
        for (auto& x : v) x = 1.0f / (1.0f + std::exp(-2.0f * x));
    } else if (d.fill == RAD_FILL_GATE_CUMSUM) {
        const int64_t heads = last, rws = heads ? n / heads : n;
        const int64_t ch = d.fill_chunk > 0 ? d.fill_chunk : rws;
        for (int64_t h = 0; h < heads; ++h) {
            float acc = 0;
            for (int64_t r = 0; r < rws; ++r) {
                if (r % ch == 0) acc = 0;
                acc -= std::log1p(std::exp(v[(size_t)(r * heads + h)]));
                v[(size_t)(r * heads + h)] = acc;
            }
        }
    } else if (d.fill == RAD_FILL_TRI_LOWER) {
        /* [rows, heads, chunk]: unit diagonal at row % chunk, small below, zero above. */
        const int64_t ch = d.fill_chunk > 0 ? d.fill_chunk : 1;
        const int64_t heads = d.rank >= 3 ? d.shape[1] : 1;
        const int64_t rws = n / (heads * ch);
        for (int64_t r = 0; r < rws; ++r)
            for (int64_t h = 0; h < heads; ++h)
                for (int64_t j = 0; j < ch; ++j) {
                    float& x = v[(size_t)((r * heads + h) * ch + j)];
                    x = j > r % ch ? 0.0f : (j == r % ch ? 1.0f : x * 0.25f);
                }
    } else if (d.fill == RAD_FILL_UNIT_ROW && last > 0) {
        for (int64_t r = 0; r < n / last; ++r) {
            double ss = 0;
            for (int64_t i = 0; i < last; ++i) ss += (double)v[(size_t)(r * last + i)] * v[(size_t)(r * last + i)];
            const float inv = ss > 0 ? (float)(1.0 / std::sqrt(ss)) : 0.0f;
            for (int64_t i = 0; i < last; ++i) v[(size_t)(r * last + i)] *= inv;
        }
    }
    for (int64_t i = 0; i < n; ++i) st_dt(t.dtype, t.data, i, v[(size_t)i]);
    /* A cache's codes, then each row's two scales (RAD_FILL_KV_SCALES). */
    if (d.fill == RAD_FILL_KV_SCALES && d.rank > 0 && rad_dtype_bits(t.dtype) == 8)
        rad_fill_kv_scales((uint8_t*)t.data, n / d.shape[d.rank - 1], d.shape[d.rank - 1], seed);
}

/* Describes every operand of `op` with the parameters in `a`; RAD_E_UNSUPPORTED when the
 * description declines. */
int describe(const char* op, A& a, std::vector<RadOpdDesc>* d) {
    const RadKernelInfo* k = kern(op);
    const RadOpSchema* sc = schema(op);
    if (!k || !sc || !k->opd_shape) return RAD_E_NOKERNEL;
    d->assign((size_t)sc->n_operands, RadOpdDesc{});
    for (int i = 0; i < sc->n_operands; ++i) {
        const int rc = k->opd_shape(a.ps.data(), (int)a.ps.size(), i, &(*d)[(size_t)i]);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

void build(const std::vector<RadOpdDesc>& d, const std::vector<bool>& zero_dims_of,
           const std::vector<RadOpdDesc>& d2, int64_t rows, Built* b) {
    b->mem.assign(d.size(), {});
    b->t.assign(d.size(), RadTensor{});
    int64_t prev_lead = 0;
    for (size_t i = 0; i < d.size(); ++i) {
        RadTensor& t = b->t[i];
        if (d[i].flags & RAD_OPD_F_ABSENT) { prev_lead = 0; continue; }
        t.dtype = d[i].dtype;
        t.rank = d[i].rank;
        RadOpdDesc de = d[i];                       /* the description at the extents built */
        int64_t n = 1;
        for (uint32_t k = 0; k < d[i].rank; ++k) {
            int64_t e = d[i].shape[k];
            if (!zero_dims_of.empty() && zero_dims_of[i] && d2[i].shape[k] != e) e = 0;
            t.shape[k] = de.shape[k] = e;
            n *= e;
        }
        int64_t acc = 1;
        for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = acc; acc *= std::max<int64_t>(1, t.shape[k]); }
        const int64_t bytes = rad_dtype_bytes(t.dtype, n) > 0 ? rad_dtype_bytes(t.dtype, n) : n * 4;
        b->mem[i].assign((size_t)bytes + 64, 0xA5);
        t.data = b->mem[i].data();
        fill_operand(de, rows, prev_lead, 0x9E3779B9u ^ (uint32_t)(i * 7919), b->mem[i], t);
        prev_lead = t.rank ? t.shape[0] : 0;
    }
}

}  /* namespace */

/* Every libref row has a geometry here, so an op added without one fails this test by name. */
TEST(every_libref_op_has_a_sweep_geometry) {
    const std::vector<Geo> g = geometries();
    for (int i = 0; i < api().kernel_count(); ++i) {
        const char* op = api().kernel_at(i)->op;
        bool found = false;
        for (const Geo& e : g) found = found || !std::strcmp(e.op, op);
        if (!found) fprintf(stderr, "    no sweep geometry for '%s'\n", op);
        CHECK(found);
    }
}

/* Each op runs on operands sized and filled from its own description: the description agrees with
 * the kernel, so rad-kbench can draw and record the op. */
TEST(every_op_runs_on_its_own_description) {
    for (const Geo& g : geometries()) {
        if (undrawable(g.op)) continue;
        A a; g.set(a, g.r);
        std::vector<RadOpdDesc> d;
        const int rc = describe(g.op, a, &d);
        if (rc != RAD_OK) fprintf(stderr, "    %s: description declined (%s)\n", g.op, rad_strerror(rc));
        CHECK_EQ(rc, RAD_OK);
        if (rc != RAD_OK) continue;
        Built b;
        build(d, {}, {}, g.r, &b);
        a.ts = b.t;
        const int st = run(g.op, a);
        if (st != RAD_OK) fprintf(stderr, "    %s: %s\n", g.op, rad_strerror(st));
        CHECK_EQ(st, RAD_OK);
    }
}

/* Zero rows is not a call: every op refuses it with RAD_E_SHAPE and writes nothing. The row
 * dimensions are found by describing the op at the running value and at twice it; every extent
 * that changes is set to zero. */
TEST(every_op_refuses_zero_rows_without_writing) {
    for (const Geo& g : geometries()) {
        if (undrawable(g.op)) continue;
        A a1; g.set(a1, g.r);
        A a2; g.set(a2, 2 * g.r);
        std::vector<RadOpdDesc> d1, d2;
        if (describe(g.op, a1, &d1) != RAD_OK || describe(g.op, a2, &d2) != RAD_OK) {
            fprintf(stderr, "    %s: no description to empty\n", g.op);
            CHECK(false);
            continue;
        }
        std::vector<bool> zero(d1.size(), true);
        Built b;
        build(d1, zero, d2, 0, &b);
        A a; g.set(a, 0);
        a.ts = b.t;
        const std::vector<std::vector<uint8_t>> before = b.mem;
        const int st = run(g.op, a);
        if (st != RAD_E_SHAPE) fprintf(stderr, "    %s at zero rows: %s\n", g.op, rad_strerror(st));
        CHECK_EQ(st, RAD_E_SHAPE);
        if (b.mem != before) fprintf(stderr, "    %s wrote at zero rows\n", g.op);
        CHECK(b.mem == before);
    }
}

/* ================================================================== the anchor state form
 * gdn_recurrent_update under `anchor` keeps one state a sequence and replays the previous step's
 * accepted prefix from its factor block (docs/OPS.md, `state_form`). With an f32 state the replay
 * repeats the per-candidate arithmetic exactly, so over a schedule of acceptances 1, 2, 3, 1 both
 * forms must give the same `o` bit for bit. The anchor's six columns slide by 0, +1, 0, -1 pages, so
 * the stamp and the column algebra are exercised; and a run that ignores num_accepted (always 1)
 * must differ, so the case is sensitive to the replay. */
namespace {
struct AnchorRun {
    int     status     = RAD_OK;   /* the first refusal of any call, else RAD_OK */
    int64_t differ_pc  = 0;        /* steps whose anchor `o` differs from the per-candidate one */
    int64_t differ_one = 0;        /* the same with num_accepted held at 1 */
};

/* Four steps of two sequences at head [V, K], QL tokens a sequence a step, accepting
 * `nacc_sched[step]` of the previous step's tokens, under per_candidate and under anchor. */
AnchorRun anchor_against_per_candidate(int64_t K, int64_t V, int64_t QL, const int nacc_sched[4]) {
    const int64_t H = 2, N = 2, T_ = N * QL, PAGES = 7;
    const int win_sched[4] = { 0, 1, 1, 0 };
    AnchorRun r;
    uint32_t rs = 77;
    auto rnd = [&rs]() { rs = rs * 1664525u + 1013904223u; return (float)((int)(rs >> 9) % 2001 - 1000) / 1000.0f; };
    std::vector<float> init((size_t)(N * H * V * K));
    for (auto& x : init) x = 0.1f * rnd();
    T alog(RAD_F32, {H}); alog.f({-2.0f, -1.75f});
    T dtb(RAD_F32, {H}); dtb.f({-1.0f, -0.5f});
    std::vector<float> nwv((size_t)V);
    for (auto& x : nwv) x = 1.0f + 0.25f * rnd();
    T nw(RAD_F32, {V}); nw.f(nwv);
    T cu(RAD_I32, {N + 1}); cu.n({0, QL, 2 * QL});

    /* Per-candidate: slot n * QL + t per candidate token, the initial state at column 0. */
    T st_pc(RAD_F32, {N * QL, H, V, K});
    /* Anchor: PAGES slots a sequence, the initial state at the first window's column 2. */
    T st_an(RAD_F32, {N * PAGES, H, V, K}), st_one(RAD_F32, {N * PAGES, H, V, K});
    for (int64_t n = 0; n < N; ++n)
        for (int64_t i = 0; i < H * V * K; ++i) {
            const float x = init[(size_t)(n * H * V * K + i)];
            ((float*)st_pc.t.data)[(n * QL) * H * V * K + i] = x;
            ((float*)st_an.t.data)[(n * PAGES + win_sched[0] + 2) * H * V * K + i] = x;
            ((float*)st_one.t.data)[(n * PAGES + win_sched[0] + 2) * H * V * K + i] = x;
        }
    T idx_pc(RAD_I32, {N, QL});
    for (int64_t n = 0; n < N; ++n)
        for (int64_t t = 0; t < QL; ++t) ((int32_t*)idx_pc.t.data)[n * QL + t] = (int32_t)(n * QL + t);

    for (int step = 0; step < 4; ++step) {
        std::vector<float> qv((size_t)(T_ * K)), kv((size_t)(T_ * K)), vv((size_t)(T_ * H * V));
        std::vector<float> avv((size_t)(T_ * H)), bvv((size_t)(T_ * H)), zv((size_t)(T_ * H * V));
        for (auto& x : qv) x = rnd();
        for (auto& x : kv) x = rnd();
        for (auto& x : vv) x = rnd();
        for (auto& x : avv) x = rnd();
        for (auto& x : bvv) x = rnd();
        for (auto& x : zv) x = rnd();
        T q(RAD_BF16, {T_, 1, K}); q.f(qv);
        T k(RAD_BF16, {T_, 1, K}); k.f(kv);
        T v(RAD_BF16, {T_, H, V}); v.f(vv);
        T av(RAD_BF16, {T_, H}); av.f(avv);
        T bv(RAD_BF16, {T_, H}); bv.f(bvv);
        T z(RAD_BF16, {T_, H, V}); z.f(zv);
        T nacc(RAD_I32, {N}); nacc.n({nacc_sched[step], nacc_sched[step]});
        T ones(RAD_I32, {N}); ones.n({1, 1});
        T idx_an(RAD_I32, {N, 6});
        for (int64_t n = 0; n < N; ++n)
            for (int64_t c = 0; c < 6; ++c)
                ((int32_t*)idx_an.t.data)[n * 6 + c] = (int32_t)(n * PAGES + win_sched[step] + c);
        auto go = [&](T& st, T& idx, T& na, const char* form, T& o) {
            A a; a.t(q).t(k).t(v).t(av).t(bv).t(alog).t(dtb).t(st).t(idx).t(na).t(cu).t(z).t(nw)
                  .t(o).tnull().tnull().i("q_len", QL).i("head_k", K).i("head_v", V)
                  .i("n_head_v", H).d("scale", 0.125).d("eps", 1e-6).s("act", "silu")
                  .s("state_form", form);
            return run("gdn_recurrent_update", a);
        };
        T o_pc(RAD_F32, {T_, H, V}), o_an(RAD_F32, {T_, H, V}), o_one(RAD_F32, {T_, H, V});
        for (int s : { go(st_pc, idx_pc, nacc, "per_candidate", o_pc),
                       go(st_an, idx_an, nacc, "anchor", o_an),
                       go(st_one, idx_an, ones, "anchor", o_one) })
            if (s < 0) { r.status = s; return r; }
        r.differ_pc += o_pc.mem != o_an.mem;
        r.differ_one += o_pc.mem != o_one.mem;
    }
    return r;
}
}  /* namespace */

TEST(gdn_recurrent_anchor_replays_the_accepted_prefix) {
    const int sched[4] = { 1, 2, 3, 1 };
    const AnchorRun r = anchor_against_per_candidate(64, 64, 3, sched);
    CHECK_OK(r.status);
    CHECK_EQ(r.differ_pc, 0LL);
    CHECK(r.differ_one > 0);
}

/* r4d_selftest's anchor case (gdn_recurrent_anchor) at libr4d's kernel shape: 128 x 128 heads,
 * four 32-row groups, two heads, two sequences of three tokens, the window sliding by +1, 0 and -1
 * over acceptances 1, 2, 3, 1. The selftest compares the card's kernel with a host walk of the
 * per-candidate chain; here libref's anchor form must equal its per-candidate form bit for bit. */
TEST(gdn_recurrent_anchor_at_libr4ds_shape_follows_the_selftests_schedule) {
    const int sched[4] = { 1, 2, 3, 1 };
    const AnchorRun r = anchor_against_per_candidate(128, 128, 3, sched);
    CHECK_OK(r.status);
    CHECK_EQ(r.differ_pc, 0LL);
    CHECK(r.differ_one > 0);
}

/* libr4d's kernel replays each 32-row group of V from that group's own copy of k and its own
 * (g, beta) in the factor block (r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip, the
 * replay loop's `grp`). A step writes equal copies, but a block drawn at random (as a kernel
 * recording draws the state) holds four different ones, and a reader that took the first copy for
 * every row would answer differently. Here the block is random, three groups (V = 80, the last
 * partial), two tokens replayed: the anchor libref publishes at column 2 must be the per-group
 * replay written out, and a first-copy-only replay must differ from it. */
TEST(gdn_recurrent_anchor_replays_each_row_group_from_its_own_copy) {
    const int64_t K = 32, V = 80, SLOTS = 6, NACC = 2;
    const int64_t groups = (V + 31) / 32, fstr = groups * K + V + 2 * groups;
    const int64_t vb = groups * K, gb = groups * K + V;
    uint32_t rs = 5;
    auto rnd = [&rs]() { rs = rs * 1664525u + 1013904223u; return (float)((int)(rs >> 9) % 2001 - 1000) / 2000.0f; };
    T st(RAD_F32, {SLOTS, 1, V, K});
    float* S = (float*)st.t.data;
    for (int64_t i = 0; i < SLOTS * V * K; ++i) S[i] = rnd();
    const int64_t fb = 4 * V * K;                    /* column 4's block: the factors read */
    const int64_t tmax = std::min<int64_t>(16, (V * K - 1) / fstr);
    S[fb + tmax * fstr] = 2.0f;                      /* stamp 2: no shift, the anchor at column 2 */
    for (int64_t t = 0; t < NACC; ++t)
        for (int64_t gi = 0; gi < groups; ++gi) S[fb + t * fstr + gb + 2 * gi] = -std::fabs(S[fb + t * fstr + gb + 2 * gi]);
    std::vector<float> before(S, S + SLOTS * V * K);

    T q(RAD_F32, {1, 1, K}), k(RAD_F32, {1, 1, K}), v(RAD_F32, {1, 1, V});
    T av(RAD_F32, {1, 1}), bv(RAD_F32, {1, 1}), z(RAD_F32, {1, 1, V}), o(RAD_F32, {1, 1, V});
    std::vector<float> qv((size_t)K), kv((size_t)K), vv((size_t)V), zv((size_t)V), ones((size_t)V, 1.0f);
    for (auto& x : qv) x = rnd();
    for (auto& x : kv) x = rnd();
    for (auto& x : vv) x = rnd();
    for (auto& x : zv) x = rnd();
    q.f(qv); k.f(kv); v.f(vv); z.f(zv); av.f({0.1f}); bv.f({0.2f});
    T alog(RAD_F32, {1}); alog.f({-2.0f});
    T dtb(RAD_F32, {1}); dtb.f({-1.0f});
    T nw(RAD_F32, {V}); nw.f(ones);
    T idx(RAD_I32, {1, 6}); idx.n({0, 1, 2, 3, 4, 5});
    T nacc(RAD_I32, {1}); nacc.n({NACC});
    T cu(RAD_I32, {2}); cu.n({0, 1});
    A a; a.t(q).t(k).t(v).t(av).t(bv).t(alog).t(dtb).t(st).t(idx).t(nacc).t(cu).t(z).t(nw).t(o)
          .tnull().tnull().i("q_len", 1).i("head_k", K).i("head_v", V).i("n_head_v", 1)
          .d("scale", 0.125).d("eps", 1e-6).s("act", "silu").s("state_form", "anchor");
    REQUIRE_EQ(run("gdn_recurrent_update", a), RAD_OK);

    /* The replay written out, from the block as it was: per group, its own k copy and (g, beta),
     * or (first_only) group 0's for every row. */
    auto replay = [&](bool first_only) {
        std::vector<float> h(before.begin() + 2 * V * K, before.begin() + 3 * V * K);
        for (int64_t t = 0; t < NACC; ++t) {
            const float* f = before.data() + fb + t * fstr;
            for (int64_t e = 0; e < V; ++e) {
                const int64_t gi = first_only ? 0 : e / 32;
                const float dec = std::exp(f[gb + 2 * gi]), bt = f[gb + 2 * gi + 1];
                float* r = h.data() + e * K;
                double dot = 0.0;
                for (int64_t d = 0; d < K; ++d) { r[d] *= dec; dot += (double)r[d] * f[gi * K + d]; }
                const float u = bt * (f[vb + e] - (float)dot);
                for (int64_t d = 0; d < K; ++d) r[d] += u * f[gi * K + d];
            }
        }
        return h;
    };
    const std::vector<float> want = replay(false), first = replay(true);
    double err = 0.0, apart = 0.0;
    for (int64_t i = 0; i < V * K; ++i) {
        const double got = S[2 * V * K + i];
        err = std::max(err, std::fabs(got - want[(size_t)i]));
        apart = std::max(apart, std::fabs(got - first[(size_t)i]));
    }
    CHECK(err < 1e-5);
    CHECK(apart > 1e-2);
}

/* A head whose [V, K] block cannot hold libr4d's 16 tokens of factors holds as many as fit before
 * the stamp: at 16 x 16 a token's factors are 34 floats of the block's 256, so 7. A full 7-token
 * step and a 7-token accepted prefix replay exactly; an 8-token step is refused, not written past
 * the block. */
TEST(gdn_recurrent_anchor_fits_a_small_heads_block) {
    const int sched[4] = { 1, 7, 4, 7 };
    const AnchorRun r = anchor_against_per_candidate(16, 16, 7, sched);
    CHECK_OK(r.status);
    CHECK_EQ(r.differ_pc, 0LL);
    CHECK(r.differ_one > 0);
    const int one[4] = { 1, 1, 1, 1 };
    CHECK_EQ(anchor_against_per_candidate(16, 16, 8, one).status, RAD_E_SHAPE);
}

/* ================================================================== integer and packed stores
 * ref_common.h st_dt, through ops that store what they read. */

/* A float store into an integer dtype rounds to nearest even, saturates to the type's range and
 * stores NaN as 0: never wraps, never undefined. */
TEST(integer_stores_round_saturate_and_zero_nan) {
    const std::vector<float> xv = { NAN, 3e9f, -3e9f, 2.5f, -2.5f, 70000.0f };
    T x(RAD_F32, {1, 6}); x.f(xv);
    T y32(RAD_I32, {1, 6}), y16(RAD_U16, {1, 6}), y8(RAD_I8, {1, 6});
    A a; a.t(x).t(y32).i("M", 1).i("n", 6).s("from", "f32").s("to", "i32");
    CHECK_OK(run("cast", a));
    const int64_t w32[6] = { 0, INT32_MAX, INT32_MIN, 2, -2, 70000 };
    for (int i = 0; i < 6; ++i) CHECK_EQ(y32.iat(i), w32[i]);
    CHECK_OK(run("cast", A().t(x).t(y16).i("M", 1).i("n", 6).s("from", "f32").s("to", "u16")));
    const float w16[6] = { 0, 65535, 0, 2, 0, 65535 };
    for (int i = 0; i < 6; ++i) CHECK_EQ(y16.at(i), w16[i]);
    CHECK_OK(run("cast", A().t(x).t(y8).i("M", 1).i("n", 6).s("from", "f32").s("to", "i8")));
    const float w8[6] = { 0, 127, -128, 2, -2, 127 };
    for (int i = 0; i < 6; ++i) CHECK_EQ(y8.at(i), w8[i]);
}

/* Packed codes move exactly: a gather of 3-code int4 rows, whose odd rows start mid-byte, into a
 * destination whose rows share bytes, and a cast to e2m1 that rounds to the nearest code. */
TEST(gather_rows_moves_packed_codes_exactly) {
    /* Codes 0..8 of a [3, 3] int4 plane: 1 2 3 | 4 5 6 | 7 -8 -7. */
    T x(RAD_I4, {3, 3}); x.raw({0x21, 0x43, 0x65, 0x87, 0x09});
    T idx(RAD_I32, {3}); idx.n({2, 0, 1});
    T y(RAD_I4, {3, 3});
    A a; a.t(x).t(idx).t(y).i("M", 3).i("n", 3).s("dtype", "i4");
    CHECK_OK(run("gather_rows", a));
    const float want[9] = { 7, -8, -7, 1, 2, 3, 4, 5, 6 };
    for (int i = 0; i < 9; ++i) CHECK_EQ(y.at(i), want[i]);

    T f(RAD_F32, {1, 6}); f.f({0.74f, 0.76f, -2.5f, 7.0f, -0.25f, 5.0f});
    T e(RAD_FP4E2M1, {1, 6});
    CHECK_OK(run("cast", A().t(f).t(e).i("M", 1).i("n", 6).s("from", "f32").s("to", "fp4_e2m1")));
    /* 0.74 -> 0.5, 0.76 -> 1, -2.5 ties to the even code (2), 7 saturates, -0.25 ties to +-0,
     * 5 ties to the even code (4). */
    const float wf[6] = { 0.5f, 1.0f, -2.0f, 6.0f, 0.0f, 4.0f };
    for (int i = 0; i < 6; ++i) CHECK_EQ(e.at(i), wf[i]);
}

/* ================================================================== sam_attn
 * Unlimited-OCR's SAM tower attention (arch/common/rad_block_sam.h, libref/ref_sam_attn.cpp).
 *
 * The expected values are a direct port of deepencoder.py's Attention.forward /
 * add_decomposed_rel_pos / window_partition in double, not a second call into libref: the padding
 * rule, the per-head rel_pos channel dot and the resampling of a table along its row axis each have
 * a way to be wrong that an oracle sharing libref's code could not see. */

namespace {

struct SamIn {
    int64_t gh = 1, gw = 1, win = 0, nh = 1, hd = 1, nseq = 1;
    int64_t raw_rows = 0;                 /* 0: the geometry's own 2*tile-1; else the staged rows */
    std::vector<float> q, k, v, rh, rw;   /* [M, nh*hd] and [tab(), hd], row-major */
    int64_t W()    const { return nh * hd; }
    int64_t rows() const { return nseq * gh * gw; }
    int64_t tab()  const {
        if (raw_rows > 0) return raw_rows;
        return 2 * (win > 0 ? win : (gh > gw ? gh : gw)) - 1;
    }
};

/* A deterministic draw in [-1, 1]: index-driven, so a wrong pitch or row map reads other numbers. */
static void sam_fill(SamIn& in, uint32_t seed) {
    uint32_t s = seed | 1u;
    auto next = [&s] { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffffu) / 32767.5f - 1.0f; };
    in.q.resize((size_t)(in.rows() * in.W()));
    in.k.resize(in.q.size());
    in.v.resize(in.q.size());
    for (auto* x : { &in.q, &in.k, &in.v })
        for (auto& f : *x) f = next();
    in.rh.resize((size_t)(in.tab() * in.hd));
    in.rw.resize(in.rh.size());
    for (auto* x : { &in.rh, &in.rw })
        for (auto& f : *x) f = 0.1f * next();
}

/* F.interpolate(..., size=want, mode="linear"), align_corners False, over dim 0. */
static std::vector<double> sam_table(const std::vector<float>& raw, int64_t hd, int64_t want) {
    const int64_t rows = hd > 0 ? (int64_t)raw.size() / hd : 0;
    std::vector<double> out((size_t)(want * hd), 0.0);
    const double span = (double)rows / (double)want;
    for (int64_t d = 0; d < want; ++d) {
        double src = ((double)d + 0.5) * span - 0.5;
        if (src < 0.0) src = 0.0;
        if (src > (double)(rows - 1)) src = (double)(rows - 1);
        const int64_t i0 = (int64_t)src, i1 = i0 + 1 < rows ? i0 + 1 : i0;
        const double f = src - (double)i0;
        for (int64_t c = 0; c < hd; ++c)
            out[(size_t)(d * hd + c)] = raw[(size_t)(i0 * hd + c)] * (1.0 - f) +
                                        raw[(size_t)(i1 * hd + c)] * f;
    }
    return out;
}

/* `drop_pads` is the WRONG reading of window_partition: pad keys removed from the softmax instead of
 * attending as zeros. Used only to prove a case can tell the two apart. */
static std::vector<float> sam_oracle(const SamIn& in, bool drop_pads = false) {
    const int64_t W = in.W(), R = in.gh * in.gw, M = in.rows();
    const int64_t th = in.win > 0 ? in.win : in.gh, tw = in.win > 0 ? in.win : in.gw;
    const std::vector<double> Rh = sam_table(in.rh, in.hd, 2 * th - 1);
    const std::vector<double> Rw = sam_table(in.rw, in.hd, 2 * tw - 1);
    const double scale = 1.0 / std::sqrt((double)in.hd);
    std::vector<float> out((size_t)(M * W), 0.0f);
    std::vector<double> logits, acc;
    for (int64_t s = 0; s < in.nseq; ++s)
        for (int64_t ih = 0; ih < in.gh; ++ih)
            for (int64_t iw = 0; iw < in.gw; ++iw) {
                const int64_t row = s * R + ih * in.gw + iw;
                const int64_t ty = in.win > 0 ? ih / in.win : 0;
                const int64_t tx = in.win > 0 ? iw / in.win : 0;
                const int64_t lh = ih - ty * th, lw = iw - tx * tw;
                for (int64_t h = 0; h < in.nh; ++h) {
                    const float* qf = &in.q[(size_t)(row * W + h * in.hd)];
                    logits.clear();
                    std::vector<int64_t> kvrow;
                    for (int64_t jh = 0; jh < th; ++jh) {
                        const double* hrp = &Rh[(size_t)((lh - jh + th - 1) * in.hd)];
                        double hr = 0.0;
                        for (int64_t c = 0; c < in.hd; ++c) hr += qf[c] * hrp[c];
                        for (int64_t jw = 0; jw < tw; ++jw) {
                            const int64_t kh = ty * th + jh, kw = tx * tw + jw;
                            const bool real = kh < in.gh && kw < in.gw;
                            if (drop_pads && !real) continue;
                            const double* wrp = &Rw[(size_t)((lw - jw + tw - 1) * in.hd)];
                            double sc = hr;
                            for (int64_t c = 0; c < in.hd; ++c) sc += qf[c] * wrp[c];
                            if (real) {
                                const float* kf = &in.k[(size_t)((s * R + kh * in.gw + kw) * W +
                                                                h * in.hd)];
                                double d = 0.0;
                                for (int64_t c = 0; c < in.hd; ++c) d += qf[c] * kf[c];
                                sc += scale * d;
                                kvrow.push_back(s * R + kh * in.gw + kw);
                            } else {
                                kvrow.push_back(-1);
                            }
                            logits.push_back(sc);
                        }
                    }
                    double mx = -INFINITY;
                    for (double v : logits) mx = std::max(mx, v);
                    double sum = 0.0;
                    for (double& v : logits) { v = std::exp(v - mx); sum += v; }
                    acc.assign((size_t)in.hd, 0.0);
                    for (size_t j = 0; j < logits.size(); ++j) {
                        if (kvrow[j] < 0) continue;
                        const float* vf = &in.v[(size_t)(kvrow[j] * W + h * in.hd)];
                        const double p = logits[j] / sum;
                        for (int64_t c = 0; c < in.hd; ++c) acc[(size_t)c] += p * vf[c];
                    }
                    for (int64_t c = 0; c < in.hd; ++c)
                        out[(size_t)(row * W + h * in.hd + c)] = (float)acc[(size_t)c];
                }
            }
    return out;
}

/* Run the op; `pitch` > 0 stores every operand at that row pitch (a column slice of a wider
 * buffer), 0 uses W. Returns the output read back at the same pitch. */
static std::vector<float> sam_run(const SamIn& in, int64_t pitch, int* rc) {
    const int64_t W = in.W(), R = in.gh * in.gw, M = in.rows();
    const int64_t ld = pitch > 0 ? pitch : W;
    T q(RAD_BF16, { M, ld }), k(RAD_BF16, { M, ld }), v(RAD_BF16, { M, ld }), o(RAD_BF16, { M, ld });
    for (int64_t r = 0; r < M; ++r)
        for (int64_t c = 0; c < W; ++c) {
            st_dt(RAD_BF16, q.t.data, r * ld + c, in.q[(size_t)(r * W + c)]);
            st_dt(RAD_BF16, k.t.data, r * ld + c, in.k[(size_t)(r * W + c)]);
            st_dt(RAD_BF16, v.t.data, r * ld + c, in.v[(size_t)(r * W + c)]);
        }
    T rh(RAD_BF16, { in.tab(), in.hd }), rw(RAD_BF16, { in.tab(), in.hd });
    for (size_t i = 0; i < in.rh.size(); ++i) {
        st_dt(RAD_BF16, rh.t.data, (int64_t)i, in.rh[i]);
        st_dt(RAD_BF16, rw.t.data, (int64_t)i, in.rw[i]);
    }
    T cu(RAD_I32, { in.nseq + 1 });
    for (int64_t s = 0; s <= in.nseq; ++s) st_int(RAD_I32, cu.t.data, s, s * R);

    A a;
    /* A pitch wider than W is a strided VIEW of the storage: shape [M, W], stride[0] = ld, which is
     * what the tower's column slices of one fused projection are. */
    auto view = [&](const T& x) {
        RadTensor v = x.t;
        v.shape[1] = W;
        v.stride[0] = ld;
        v.stride[1] = 1;
        return v;
    };
    a.ts.push_back(view(q));
    a.ts.push_back(view(k));
    a.ts.push_back(view(v));
    a.t(cu);
    a.ts.push_back(view(o));
    a.t(rh).t(rw)
     .i("M", M).i("head_dim", in.hd).i("n_head", in.nh).i("grid_h", in.gh).i("grid_w", in.gw)
     .i("window", in.win).d("scale", 1.0 / std::sqrt((double)in.hd)).s("dtype", "bf16");
    *rc = run("sam_attn", a);
    std::vector<float> out((size_t)(M * W), 0.0f);
    for (int64_t r = 0; r < M; ++r)
        for (int64_t c = 0; c < W; ++c) out[(size_t)(r * W + c)] = ld_dt(RAD_BF16, o.t.data, r * ld + c);
    return out;
}

/* Compare two [M, W] rows: max absolute difference and the number outside 2e-3 + 2e-2 * |want|. */
static void sam_cmp(const std::vector<float>& got, const std::vector<float>& want, float* maxd,
                    int64_t* bad) {
    *maxd = 0.0f;
    *bad = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const float d = std::fabs(got[i] - want[i]);
        if (d > *maxd) *maxd = d;
        if (d > 2e-3f + 2e-2f * std::fabs(want[i])) ++*bad;
    }
}

}  /* namespace */

/* One row, one key: the softmax is 1 and the output is v, bit for bit after bf16 rounding. The same
 * with window 1 over a 1x3 grid, where every row is a tile of its own. */
TEST(op_sam_attn_single_key_returns_v) {
    SamIn one;
    one.gh = one.gw = 1; one.win = 1; one.nh = 1; one.hd = 4;
    one.q = { 3.0f, -1.0f, 0.5f, 2.0f };
    one.k = { 1.0f, 2.0f, 3.0f, 4.0f };
    one.v = { 0.5f, -1.0f, 2.0f, 0.25f };
    one.rh.assign(4, 0.0f);
    one.rw.assign(4, 0.0f);
    int rc = 0;
    std::vector<float> got = sam_run(one, 0, &rc);
    CHECK_EQ(rc, (int)RAD_OK);
    for (int64_t c = 0; c < 4; ++c) CHECK_EQ(got[(size_t)c], one.v[(size_t)c]);

    SamIn strip = one;
    strip.gh = 1; strip.gw = 3;
    strip.q = { 1, 2, 3, 4, -1, 0, 1, -2, 0.5f, 0.5f, 0.5f, 0.5f };
    strip.k = { 1, 0, 0, 0, 1, 1, 0, 0, 2, 2, 2, 2 };
    strip.v = { 0.5f, 0.25f, 0.125f, 0.0625f, -0.5f, -0.25f, -0.125f, -0.0625f,
                9.0f, 8.0f, 7.0f, 6.0f };
    strip.rh.assign(4, 0.25f);
    strip.rw.assign(4, -0.25f);
    got = sam_run(strip, 0, &rc);
    CHECK_EQ(rc, (int)RAD_OK);
    for (int64_t i = 0; i < 12; ++i) CHECK_EQ(got[(size_t)i], strip.v[(size_t)i]);
}

/* Window 14 over 16x16: the grid pads to 28x28, so the last two rows and columns of the last window
 * are ZERO keys that still take part in the softmax. Compared against the double port, then against
 * the port with the pads removed: the two differ, which is what makes this case able to see the
 * rule. */
TEST(op_sam_attn_windowed_matches_the_reference_port) {
    SamIn in;
    in.gh = 16; in.gw = 16; in.win = 14; in.nh = 2; in.hd = 8;
    sam_fill(in, 0x51ed2701u);
    int rc = 0;
    const std::vector<float> got = sam_run(in, 0, &rc);
    CHECK_EQ(rc, (int)RAD_OK);
    float maxd = 0.0f; int64_t bad = 0;
    const std::vector<float> want = sam_oracle(in);
    sam_cmp(got, want, &maxd, &bad);
    CHECK_EQ(bad, 0LL);
    CHECK(maxd < 2e-3f);

    const std::vector<float> nopad = sam_oracle(in, true);
    float pad_max = 0.0f;
    for (size_t i = 0; i < nopad.size(); ++i)
        pad_max = std::max(pad_max, std::fabs(nopad[i] - want[i]));
    CHECK(pad_max > 1e-3f);          /* the case can tell the two rules apart */
}

/* Window 0: the whole segment is one tile, over a square grid and over a 6x10 one whose rel_pos
 * tables are 2*10-1 rows long and must be resampled to 2*6-1 for the row axis. */
TEST(op_sam_attn_global_and_non_square) {
    SamIn sq;
    sq.gh = 16; sq.gw = 16; sq.win = 0; sq.nh = 2; sq.hd = 8;
    sam_fill(sq, 0xa341316cu);
    int rc = 0;
    float maxd = 0.0f; int64_t bad = 0;
    sam_cmp(sam_run(sq, 0, &rc), sam_oracle(sq), &maxd, &bad);
    CHECK_EQ(rc, (int)RAD_OK);
    CHECK_EQ(bad, 0LL);
    CHECK(maxd < 2e-3f);

    SamIn ns;
    ns.gh = 6; ns.gw = 10; ns.win = 0; ns.nh = 3; ns.hd = 4;
    sam_fill(ns, 0x7f4a7c15u);
    CHECK_EQ(ns.tab(), 19LL);
    sam_cmp(sam_run(ns, 0, &rc), sam_oracle(ns), &maxd, &bad);
    CHECK_EQ(rc, (int)RAD_OK);
    CHECK_EQ(bad, 0LL);
    CHECK(maxd < 2e-3f);

    /* The production case the tower hits: a 40x40 global block whose wanted rel_pos rows are 79,
     * served from the checkpoint's 127-row tables (both axes resize). */
    SamIn p40;
    p40.gh = p40.gw = 40; p40.win = 0; p40.nh = 2; p40.hd = 8; p40.raw_rows = 127;
    sam_fill(p40, 0x2545f491u);
    CHECK_EQ(p40.tab(), 127LL);
    sam_cmp(sam_run(p40, 0, &rc), sam_oracle(p40), &maxd, &bad);
    CHECK_EQ(rc, (int)RAD_OK);
    CHECK_EQ(bad, 0LL);
    CHECK(maxd < 2e-3f);
}

/* Two segments: each is one tile (window 0). The second segment's rows are computed from its own
 * data only, so changing the first segment's q/k/v must leave them bit for bit unchanged while the
 * first segment's move. */
TEST(op_sam_attn_segments_are_independent) {
    SamIn in;
    in.gh = 8; in.gw = 8; in.win = 0; in.nh = 2; in.hd = 8; in.nseq = 2;
    sam_fill(in, 0x2545f491u);
    int rc = 0;
    const std::vector<float> base = sam_run(in, 0, &rc);
    CHECK_EQ(rc, (int)RAD_OK);
    float maxd = 0.0f; int64_t bad = 0;
    sam_cmp(base, sam_oracle(in), &maxd, &bad);
    CHECK_EQ(bad, 0LL);
    CHECK(maxd < 2e-3f);

    SamIn alt = in;
    for (int64_t i = 0; i < 64 * in.W(); ++i) {        /* the first segment's rows */
        alt.q[(size_t)i] = -alt.q[(size_t)i];
        alt.k[(size_t)i] += 0.25f;
    }
    const std::vector<float> moved = sam_run(alt, 0, &rc);
    CHECK_EQ(rc, (int)RAD_OK);
    const size_t half = base.size() / 2;
    bool first_changed = false, second_same = true;
    for (size_t i = 0; i < half; ++i)
        first_changed |= base[i] != moved[i];
    for (size_t i = half; i < base.size(); ++i)
        second_same &= base[i] == moved[i];
    CHECK(first_changed);
    CHECK(second_same);
}

/* The tower's q/k/v are the three column slices of one fused projection, so every operand is read
 * at a row pitch wider than W. The result must be bit-identical to the dense-pitch one. */
TEST(op_sam_attn_reads_at_a_row_pitch) {
    SamIn in;
    in.gh = 16; in.gw = 16; in.win = 14; in.nh = 2; in.hd = 8;
    sam_fill(in, 0x1234567u);
    int rc = 0;
    const std::vector<float> dense = sam_run(in, 0, &rc);
    CHECK_EQ(rc, (int)RAD_OK);
    const std::vector<float> strided = sam_run(in, in.W() + 3, &rc);
    CHECK_EQ(rc, (int)RAD_OK);
    for (size_t i = 0; i < dense.size(); ++i) CHECK_EQ(strided[i], dense[i]);
}

/* Refusals: a segment that is not one grid, an absent table, a negative window, a zero head. */
TEST(op_sam_attn_refuses_malformed_geometry) {
    SamIn in;
    in.gh = 4; in.gw = 4; in.win = 0; in.nh = 1; in.hd = 4; in.nseq = 2;
    sam_fill(in, 0x9e3779b9u);
    const int64_t W = in.W(), R = in.gh * in.gw, M = in.rows();

    auto build = [&](T& q, T& k, T& v, T& cu, T& o, T& rh, T& rw, A& a, int64_t window) {
        a.t(q).t(k).t(v).t(cu).t(o).t(rh).t(rw)
         .i("M", M).i("head_dim", in.hd).i("n_head", in.nh).i("grid_h", in.gh)
         .i("grid_w", in.gw).i("window", window).d("scale", 0.5).s("dtype", "bf16");
    };
    T q(RAD_BF16, { M, W }), k(RAD_BF16, { M, W }), v(RAD_BF16, { M, W }), o(RAD_BF16, { M, W });
    q.f(in.q); k.f(in.k); v.f(in.v);
    T rh(RAD_BF16, { in.tab(), in.hd }), rw(RAD_BF16, { in.tab(), in.hd });
    rh.f(in.rh); rw.f(in.rw);

    /* cu says the first segment is half a grid. */
    T cu_short(RAD_I32, { 3 }); cu_short.n({ 0, R / 2, M });
    A a1; build(q, k, v, cu_short, o, rh, rw, a1, 0);
    CHECK_EQ(run("sam_attn", a1), (int)RAD_E_SHAPE);

    T cu_ok(RAD_I32, { 3 }); cu_ok.n({ 0, R, M });
    A a2; build(q, k, v, cu_ok, o, rh, rw, a2, 0);
    CHECK_OK(run("sam_attn", a2));

    /* An absent rel_pos table. */
    A a3; a3.t(q).t(k).t(v).t(cu_ok).t(o).t(rh).tnull()
          .i("M", M).i("head_dim", in.hd).i("n_head", in.nh).i("grid_h", in.gh)
          .i("grid_w", in.gw).i("window", 0).d("scale", 0.5).s("dtype", "bf16");
    CHECK_EQ(run("sam_attn", a3), (int)RAD_E_INVAL);

    /* A negative window, and a zero head width. */
    A a4; build(q, k, v, cu_ok, o, rh, rw, a4, -1);
    CHECK_EQ(run("sam_attn", a4), (int)RAD_E_SHAPE);
    A a5; a5.t(q).t(k).t(v).t(cu_ok).t(o).t(rh).t(rw)
          .i("M", M).i("head_dim", 0).i("n_head", in.nh).i("grid_h", in.gh)
          .i("grid_w", in.gw).i("window", 0).d("scale", 0.5).s("dtype", "bf16");
    CHECK_EQ(run("sam_attn", a5), (int)RAD_E_SHAPE);
}


TEST(wan_rotary_resets_the_frequency_ladder_on_each_axis) {
    T geom(RAD_I32, {3}); geom.n({2, 4, 6});
    T table(RAD_F32, {12, 128});
    CHECK_OK(run("wan_rope_table", A().t(geom).t(table).i("M", 12).s("dtype", "f32")));
    // Row 11 is patch (1, 1, 2). Pair zero of each axis has frequency 1.
    CHECK_EQ(table.at(11 * 128), static_cast<float>(std::cos(1.0)));
    CHECK_EQ(table.at(11 * 128 + 44), static_cast<float>(std::cos(1.0)));
    CHECK_EQ(table.at(11 * 128 + 86), static_cast<float>(std::cos(2.0)));
    CHECK_NEAR(table.at(11 * 128 + 2), std::cos(std::pow(10000.0, -1.0 / 22.0)), 1e-7);
    CHECK_NEAR(table.at(11 * 128 + 46), std::cos(std::pow(10000.0, -1.0 / 21.0)), 1e-7);

    std::vector<float> qv(12 * 128), kv(qv);
    for (size_t i = 0; i < qv.size(); i += 2) { qv[i] = 1.0f; kv[i + 1] = 1.0f; }
    T q(RAD_BF16, {12, 128}); q.f(qv);
    T k(RAD_BF16, {12, 128}); k.f(kv);
    CHECK_OK(run("wan_rope", A().t(q).t(k).t(table).i("M", 12).i("heads", 1).s("dtype", "bf16")));
    CHECK_EQ(q.at(0), 1.0f); CHECK_EQ(q.at(1), 0.0f);
    CHECK_EQ(q.at(11 * 128 + 44), .5390625f);
    CHECK_EQ(q.at(11 * 128 + 45), .83984375f);
    CHECK_EQ(k.at(11 * 128 + 86), -.91015625f);
    CHECK_EQ(k.at(11 * 128 + 87), -.416015625f);
}


TEST(wan_block_modulation_and_gates_select_the_first_frame_row) {
    T x(RAD_F32, {2, 2}); x.f({1, -1, 1, -1});
    T time(RAD_F32, {2, 12}); time.f({1, 1, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0,
                                      2, 2, 1, 1, 3, 4, 0, 0, 0, 0, 0, 0});
    T table(RAD_F32, {1, 6, 2}); table.f({0, 0, 0, 0, .5f, -.5f, 0, 0, 0, 0, 0, 0});
    T split(RAD_I32, {1}); split.n({1});
    T bf(RAD_BF16, {2, 2});
    CHECK_OK(run("wan_mod_norm", A().t(x).t(time).t(table).t(split).t(bf).i("M", 2).i("n", 2)
        .i("group", 0).d("eps", 1e-6).i("round_norm", 1).s("dtype", "bf16")));
    CHECK_EQ(bf.at(0), 2.0f); CHECK_EQ(bf.at(1), 0.0f);
    CHECK_EQ(bf.at(2), 4.0f); CHECK_EQ(bf.at(3), 0.0f);
    T update(RAD_BF16, {2, 2}); update.f({.25f, .5f, .25f, .5f});
    CHECK_OK(run("wan_gated_add", A().t(x).t(update).t(time).t(table).t(split).i("M", 2).i("n", 2)
        .i("gate", 2).s("dtype", "f32")));
    CHECK_EQ(x.at(0), 1.375f); CHECK_EQ(x.at(1), -.25f);
    CHECK_EQ(x.at(2), 1.875f); CHECK_EQ(x.at(3), .75f);

    T head_time(RAD_F32, {1, 2}); head_time.f({1, 2});
    T head_table(RAD_F32, {1, 2, 2}); head_table.f({3, 4, 5, 6});
    T state(RAD_F32, {1, 2}); state.f({3, 3});
    T head(RAD_F32, {1, 2});
    CHECK_OK(run("wan_mod_norm", A().t(state).t(head_time).t(head_table).tnull().t(head).i("M", 1).i("n", 2)
        .i("group", -1).s("dtype", "f32")));
    CHECK_EQ(head.at(0), 4.0f); CHECK_EQ(head.at(1), 6.0f);
}


TEST(wan_unpatch_preserves_spatial_order_and_emits_float_velocity) {
    T geom(RAD_I32, {3}); geom.n({2, 2, 4});
    T x(RAD_BF16, {4, 8}); x.f({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                               16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31});
    T y(RAD_F32, {16, 2});
    A a; a.t(x).t(geom).t(y).i("M", 4).i("n", 2).s("dtype", "bf16");
    CHECK_OK(run("wan_unpatch", a));
    const float expected[] = {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
                              16, 17, 18, 19, 24, 25, 26, 27, 20, 21, 22, 23, 28, 29, 30, 31};
    for (int i = 0; i < 32; ++i) CHECK_EQ(y.at(i), expected[i]);
    geom.n({2, 3, 4});
    CHECK_EQ(run("wan_unpatch", a), RAD_E_SHAPE);
}


TEST(wan_vae_frame_cu_separates_each_spatial_plane) {
    T dims(RAD_I32, {3}); dims.n({2, 2, 3});
    T offsets(RAD_I32, {3});
    CHECK_OK(run("wan_vae_frame_cu", A().t(dims).t(offsets).i("M", 3)));
    const auto* cu = static_cast<const int32_t*>(offsets.t.data);
    CHECK_EQ(cu[0], 0); CHECK_EQ(cu[1], 6); CHECK_EQ(cu[2], 12);
}


TEST(wan_vae_decoder_history_tracks_short_and_long_chunks) {
    T x(RAD_BF16, {2, 2}); x.f({1, 2, 3, 4});
    T history(RAD_BF16, {4, 2}); history.f({33, 33, 33, 33, 33, 33, 33, 33});
    T windows(RAD_BF16, {2, 6});
    A reset; reset.t(x).t(history).t(windows).i("M", 2).i("temporal", 1).i("reset", 1).s("dtype", "bf16");
    CHECK_OK(run("wan_vae_history", reset));
    const float expected_windows[] = {0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4};
    for (int i = 0; i < 12; ++i) CHECK_EQ(windows.at(i), expected_windows[i]);
    CHECK_EQ(history.at(0), 0.0f); CHECK_EQ(history.at(4), 1.0f);

    T next(RAD_BF16, {4, 2}); next.f({5, 6, 7, 8, 9, 10, 11, 12});
    T volume(RAD_BF16, {8, 2});
    CHECK_OK(run("wan_vae_history", A().t(next).t(history).t(volume).i("M", 4).i("temporal", 0).i("reset", 0).s("dtype", "bf16")));
    for (int i = 0; i < 4; ++i) CHECK_EQ(volume.at(i), 0.0f);
    for (int i = 4; i < 16; ++i) CHECK_EQ(volume.at(i), static_cast<float>(i - 3));
    for (int i = 0; i < 8; ++i) CHECK_EQ(history.at(i), static_cast<float>(i + 5));
}


TEST(wan_vae_temporal_shuffle_and_shortcut_keep_reference_order) {
    T grid(RAD_I32, {3}); grid.n({2, 1, 2});
    T x(RAD_BF16, {4, 4}); x.f({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
    T y(RAD_BF16, {8, 2});
    CHECK_OK(run("wan_vae_expand", A().t(x).t(grid).t(y).i("M", 4).i("cin", 4).i("cout", 2)
        .i("st", 2).i("s", 1).i("drop", 0).i("temporal", 1).s("dtype", "bf16")));
    const float expected[] = {0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15};
    for (int i = 0; i < 16; ++i) CHECK_EQ(y.at(i), expected[i]);

    T shortcut_grid(RAD_I32, {3}); shortcut_grid.n({1, 1, 1});
    T input(RAD_BF16, {1, 4}); input.f({1, 2, 3, 4});
    T cropped(RAD_BF16, {4, 1});
    CHECK_OK(run("wan_vae_expand", A().t(input).t(shortcut_grid).t(cropped).i("M", 1).i("cin", 4).i("cout", 1)
        .i("st", 2).i("s", 2).i("drop", 1).i("temporal", 0).s("dtype", "bf16")));
    CHECK_EQ(cropped.at(0), 3.0f); CHECK_EQ(cropped.at(1), 3.0f);
    CHECK_EQ(cropped.at(2), 4.0f); CHECK_EQ(cropped.at(3), 4.0f);
}


TEST(timestep_embed_f64_matches_pinned_wan_sinusoidal_embedding) {
    T t(RAD_F32, {2}); t.f({0, 999});
    T y(RAD_F32, {2, 256});
    CHECK_OK(run("timestep_embed_f64", A().t(t).t(y).i("M", 2).i("n", 256).d("max_period", 10000.0).s("dtype", "f32")));
    for (int i = 0; i < 128; ++i) {
        CHECK_EQ(y.at(i), 1.0f);
        CHECK_EQ(y.at(128 + i), 0.0f);
    }
    // Wan's FP64 sinusoidal_embedding_1d, then narrowed to FP32 for the MLP.
    CHECK_EQ(y.at(256 + 3), 0x1.68de3cp-1f);
    CHECK_EQ(y.at(256 + 63), -0x1.077d74p-2f);
    CHECK_EQ(y.at(256 + 131), 0x1.6b349ap-1f);
    CHECK_EQ(y.at(256 + 191), -0x1.eec282p-1f);
    y.t.stride[0] = 255;
    CHECK_EQ(run("timestep_embed_f64", A().t(t).t(y).i("M", 2).i("n", 256).d("max_period", 10000.0).s("dtype", "f32")), RAD_E_STRIDE);
    T wrong_rank(RAD_F32, {1, 2, 256});
    CHECK_EQ(run("timestep_embed_f64", A().t(t).t(wrong_rank).i("M", 2).i("n", 256).d("max_period", 10000.0).s("dtype", "f32")), RAD_E_SHAPE);
}


TEST(flow_unipc_step_updates_two_inout_views_and_refuses_overlapping_rows) {
    T v(RAD_BF16, { 2, 1 }), coeff(RAD_F32, { 8 });
    T history(RAD_F32, { 2, 5 }), x(RAD_F32, { 2, 2 });
    history.t.shape[1] = 3;
    x.t.shape[1] = 1;
    x.f({ 1, 9, 1, 9 });
    history.f({ 0, 0, 0, 8, 8, 0, 0, 0, 8, 8 });
    auto step = [&] {
        A a;
        a.t(v).t(coeff).t(history).t(x).i("M", 2).i("n", 1).s("dtype", "f32");
        return run("flow_unipc_step", a);
    };
    v.f({ .5f, .5f });
    coeff.f({ .5f, 0, 0, 0, 0, .5f, .5f, 0 });
    CHECK_OK(step());
    CHECK_EQ(x.at(0), .875f);
    CHECK_EQ(history.at(0), 1.0f);
    CHECK_EQ(history.at(1), .75f);
    v.f({ 1, 1 });
    coeff.f({ .25f, .5f, .5f, 0, .25f, .25f, .75f, -.125f });
    CHECK_OK(step());
    for (int row = 0; row < 2; ++row) {
        CHECK_EQ(x.at(2 * row), .6640625f);
        CHECK_EQ(x.at(2 * row + 1), 9.0f);
        CHECK_EQ(history.at(5 * row), .84375f);
        CHECK_EQ(history.at(5 * row + 1), .625f);
        CHECK_EQ(history.at(5 * row + 2), .75f);
        CHECK_EQ(history.at(5 * row + 3), 8.0f);
        CHECK_EQ(history.at(5 * row + 4), 8.0f);
    }
    history.t.stride[0] = 2;
    CHECK_EQ(step(), RAD_E_STRIDE);
    history.t.rank = 3;
    CHECK_EQ(step(), RAD_E_SHAPE);
}


TEST(flow_unipc_step_blends_classifier_free_guidance_before_updating_history) {
    T v(RAD_F32, {1, 1}), coeff(RAD_F32, {8}), history(RAD_F32, {1, 3});
    T x(RAD_F32, {1, 1}), negative(RAD_F32, {1, 1}), guidance(RAD_F32, {1});
    v.f({1.0f});
    negative.f({.5f});
    guidance.f({3.0f});
    coeff.f({.5f, 0, 0, 0, 0, .5f, .5f, 0});
    history.f({0, 0, 0});
    x.f({3.0f});
    A incomplete;
    incomplete.t(v).t(coeff).t(history).t(x).t(negative).i("M", 1).i("n", 1).s("dtype", "f32");
    CHECK_EQ(run("flow_unipc_step", incomplete), RAD_E_INVAL);
    A guided;
    guided.t(v).t(coeff).t(history).t(x).t(negative).t(guidance)
        .i("M", 1).i("n", 1).s("dtype", "f32");
    CHECK_OK(run("flow_unipc_step", guided));
    CHECK_EQ(x.at(0), 2.5f);
    CHECK_EQ(history.at(1), 2.0f);
}


TEST(wan_vae_norm_rounds_length_before_division) {
    T x(RAD_BF16, {1, 8}); x.f({6, 1, 0, 0, 0, 0, 0, 0});
    T gain(RAD_BF16, {8, 1, 1, 1}); gain.f(std::vector<float>(8, 1.0f));
    T y(RAD_BF16, {1, 8});
    CHECK_OK(run("l2norm_chan", A().t(x).t(gain).t(y).i("M", 1).i("n", 8).i("round_length", 1)
        .s("act", "none").s("dtype", "bf16")));
    CHECK_EQ(y.at(0), 2.78125f); CHECK_EQ(y.at(1), 0.46484375f);
}

TEST(hc_cast_add_geodesic_scale_invariant_and_safe) {
    /* mode == 3 (geodesic_cosine_clamp): verify scale-invariant angular interpolation across
     * 100x different stream norms, exact clamp at L_d >= 1, and sin_theta <= 1e-4 safety. */
    const int64_t n = 4, hc = 2;
    T h(RAD_F32, {1, hc * n});
    /* stream 0: ||h|| = 1, stream 1: ||h|| = 100; both orthogonal to v = [0, 1, 0, 0]. */
    h.f({1.0f, 0.0f, 0.0f, 0.0f,  100.0f, 0.0f, 0.0f, 0.0f});
    T v(RAD_F32, {1, hc * n});
    v.f({0.0f, 1.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f, 0.0f});
    T on(RAD_I32, {1});        on.n({2});         /* phase 2, slot 0 */
    T seq_route(RAD_I32, {1}); seq_route.n({0});  /* route 0 */
    T rmap(RAD_I32, {3});      rmap.n({0, 0, 0}); /* expert 0 */
    T ecfg(RAD_F32, {4});      ecfg.f({3.0f, 0.5f, 1.0f, 1.0f}); /* mode=3, target_cos=0.5, is_cos=1, on=1 */

    CHECK_OK(run("hc_cast_add", A().t(h).t(v).t(on).t(seq_route).t(rmap).t(ecfg)
        .i("M", 1).i("n", n).i("hc", hc).i("n_routes", 1).i("n_experts", 1)
        .i("max_slots", 1).d("scale", 0.25).s("dtype", "f32")));

    /* theta = pi/2, theta_star = acos(0.5) = pi/3, t = 0.25 -> theta_p = 11*pi/24. */
    const double theta = std::acos(0.0);
    const double theta_star = std::acos(0.5);
    const double theta_p = theta - 0.25 * (theta - theta_star);
    const double want_cos = std::cos(theta_p);
    const double want_sin = std::sin(theta_p);
    /* Stream 0 (||h|| = 1) and stream 1 (||h|| = 100) must rotate by the exact same angle. */
    CHECK_NEAR(h.at(0), want_sin, 1e-5);
    CHECK_NEAR(h.at(1), want_cos, 1e-5);
    CHECK_NEAR(h.at(4), 100.0 * want_sin, 1e-3);
    CHECK_NEAR(h.at(5), 100.0 * want_cos, 1e-3);

    /* Full clamp when L_d >= 1.0: reaches target_cos = 0.5 with exact norm preservation. */
    h.f({1.0f, 0.0f, 0.0f, 0.0f,  -1.0f, 0.0f, 0.0f, 0.0f});
    /* Stream 1 is anti-aligned with v = [-1, 0, 0, 0] -> sin_theta = 0 <= 1e-4 -> no-op. */
    v.f({0.0f, 1.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f, 0.0f});
    CHECK_OK(run("hc_cast_add", A().t(h).t(v).t(on).t(seq_route).t(rmap).t(ecfg)
        .i("M", 1).i("n", n).i("hc", hc).i("n_routes", 1).i("n_experts", 1)
        .i("max_slots", 1).d("scale", 2.0).s("dtype", "f32")));
    CHECK_NEAR(h.at(0), std::sqrt(0.75), 1e-5);
    CHECK_NEAR(h.at(1), 0.5, 1e-5);
    CHECK_NEAR(h.at(4), -1.0, 1e-6);
    CHECK_NEAR(h.at(5), 0.0, 1e-6);
}

TEST(op_moe_gemm_q_sparse6_keeps_global_routes) {
    const int64_t ne = 13, N = 2, K = 3, top_k = 2, M = 7, Trows = M * top_k;
    for (int skip = 0; skip < 6; ++skip) for (bool sorted_a : {false, true}) {
        const int64_t count = ne - (ne + 5 - skip) / 6;
        T act(RAD_F32, {sorted_a ? Trows : M, K});
        std::vector<float> av((size_t)(sorted_a ? Trows : M) * K);
        for (size_t i = 0; i < av.size(); ++i) av[i] = (float)(i % 7 + 1);
        act.f(av);
        T as(RAD_F32, {sorted_a ? Trows : M, 1});
        as.f(std::vector<float>((size_t)(sorted_a ? Trows : M), 1.0f));
        T w(RAD_F32, {count, N, K}), ws(RAD_F32, {count, 1, 1});
        std::vector<float> weights;
        for (int64_t e = 0; e < ne; ++e) if (e % 6 != skip)
            for (int64_t n = 0; n < N; ++n) for (int64_t k = 0; k < K; ++k)
                weights.push_back((float)(10 * e + 3 * n + k));
        w.f(weights); ws.f(std::vector<float>((size_t)count, 1.0f));
        T sorted(RAD_I32, {Trows}), off(RAD_I32, {ne + 1}), y(RAD_F32, {Trows, N});
        std::vector<int64_t> ids, offsets;
        for (int64_t i = 0; i < Trows; ++i) ids.push_back(i < ne ? i : -1);
        for (int64_t i = 0; i <= ne; ++i) offsets.push_back(i);
        sorted.n(ids); off.n(offsets); y.f(std::vector<float>((size_t)Trows * N, -999));
        A a;
        a.t(act).t(as).t(w).t(ws).t(sorted).t(off).t(y)
         .i("M", M).i("N", N).i("K", K).i("n_expert", ne).i("top_k", top_k)
         .i("skip_mod6", skip).s("a_order", sorted_a ? "sorted" : "token").s("dtype", "f32");
        REQUIRE_EQ(run("moe_gemm_q_sparse6", a), RAD_OK);
        for (int64_t e = 0; e < Trows; ++e) for (int64_t n = 0; n < N; ++n) {
            float want = 0;
            if (e < ne && e % 6 != skip) for (int64_t k = 0; k < K; ++k)
                want += act.at((sorted_a ? e : e / top_k) * K + k) * (float)(10 * e + 3 * n + k);
            CHECK_EQ(y.at(e * N + n), want);
        }
    }
}
TEST(op_moe_gemm_q_relu2_fp8_is_the_pair) {
    const int64_t M = 4, top_k = 2, Trows = M * top_k, N = 64, K = 128, ne = 4;
    const int64_t ne0 = (ne + 1) / 2, ne1 = ne / 2;
    const int64_t ag = 32, og = 32, ngrp = N / og;

    uint32_t rs = 0x9e3779b9u;
    auto next_u8 = [&]() -> uint8_t {
        rs = rs * 1664525u + 1013904223u;
        return (uint8_t)(rs >> 24);
    };

    T act(RAD_F8E4M3, { M, K }), as(RAD_F32, { M, K / ag });
    for (int64_t i = 0; i < M * K; ++i) {
        const float v = ((float)(int)(next_u8() % 31) - 15.0f) * 0.125f;
        st_dt(RAD_F8E4M3, act.t.data, i, v);
    }
    for (int64_t i = 0; i < M * (K / ag); ++i)
        st_dt(RAD_F32, as.t.data, i, 0.25f + 0.125f * (float)(i % 5));

    T w0(RAD_FP4E2M1, { ne0, N, K }), ws0(RAD_U8, { ne0, N, K / 32 });
    T w1(RAD_FP4E2M1, { ne1, N, K }), ws1(RAD_U8, { ne1, N, K / 32 });
    for (size_t i = 0; i < w0.mem.size(); ++i) w0.mem[i] = next_u8();
    for (size_t i = 0; i < w1.mem.size(); ++i) w1.mem[i] = next_u8();
    for (size_t i = 0; i < ws0.mem.size(); ++i) ws0.mem[i] = (uint8_t)(124 + (next_u8() % 6));
    for (size_t i = 0; i < ws1.mem.size(); ++i) ws1.mem[i] = (uint8_t)(124 + (next_u8() % 6));

    /* 6 live sorted rows across 4 experts + 2 dropped tail rows (-1). */
    T sorted(RAD_I32, { Trows }), off(RAD_I32, { ne + 1 });
    sorted.n({ 0, 3, 2, 5, 4, 7, -1, -1 });
    off.n({ 0, 2, 3, 5, 6 });

    for (int rd : { 0, 1 }) {
        for (int ue : { 0, 1 }) {
            for (int nzt : { 0, 1 }) {
                T q1(RAD_F8E4M3, { Trows, N }), s1(RAD_F32, { Trows, ngrp });
                std::fill(q1.mem.begin(), q1.mem.end(), (uint8_t)0x5au);
                for (int64_t i = 0; i < Trows * ngrp; ++i) st_dt(RAD_F32, s1.t.data, i, -7.0f);

                CHECK_OK(run("moe_gemm_q_relu2_fp8",
                             A().t(act).t(as).t(w0).t(ws0).t(sorted).t(off).t(w1).t(ws1)
                                 .t(q1).t(s1)
                                 .i("M", M).i("N", N).i("K", K).i("n_expert", ne)
                                 .i("top_k", top_k).i("group", 128).i("a_group", ag)
                                 .i("parts", 1).d("limit", 16.0).i("round", rd)
                                 .i("out_group", og).i("ue8m0", ue).i("no_zero_tail", nzt)
                                 .s("a_order", "token").s("dtype", "mxfp4a8")));

                T ym(RAD_BF16, { Trows, N });
                CHECK_OK(run("moe_gemm_q",
                             A().t(act).t(as).t(w0).t(ws0).t(sorted).t(off).t(w1).t(ws1).t(ym)
                                 .i("M", M).i("N", N).i("K", K).i("n_expert", ne)
                                 .i("top_k", top_k).i("group", 128).i("a_group", ag)
                                 .i("parts", 1).s("a_order", "token").s("dtype", "mxfp4a8")));

                T q2(RAD_F8E4M3, { Trows, N }), s2(RAD_F32, { Trows, ngrp });
                CHECK_OK(run("relu2_clamped_quant_fp8",
                             A().t(ym).t(q2).t(s2)
                                 .i("M", Trows).i("n", N).d("limit", 16.0).i("round", rd)
                                 .i("group", og).i("ue8m0", ue).s("dtype", "bf16")));

                const int64_t live = 6;
                const int64_t check_rows = nzt ? live : Trows;
                int64_t bad_q = 0, bad_s = 0;
                for (int64_t i = 0; i < check_rows * N; ++i)
                    if (q1.mem[(size_t)i] != q2.mem[(size_t)i]) ++bad_q;
                for (int64_t i = 0; i < check_rows * ngrp; ++i)
                    if (s1.at(i) != s2.at(i)) ++bad_s;
                CHECK_EQ(bad_q, (int64_t)0);
                CHECK_EQ(bad_s, (int64_t)0);

                if (nzt) {
                    /* Tail rows must remain untouched at sentinel values. */
                    for (int64_t i = live * N; i < Trows * N; ++i)
                        CHECK_EQ(q1.mem[(size_t)i], (uint8_t)0x5au);
                    for (int64_t i = live * ngrp; i < Trows * ngrp; ++i)
                        CHECK_EQ(s1.at(i), -7.0f);
                } else {
                    /* Tail rows must be zero codes with unit scales. */
                    for (int64_t i = live * N; i < Trows * N; ++i)
                        CHECK_EQ(q1.mem[(size_t)i], (uint8_t)0);
                    for (int64_t i = live * ngrp; i < Trows * ngrp; ++i)
                        CHECK_EQ(s1.at(i), 1.0f);
                }
            }
        }
    }
}

/* ================================================================== anima sampler parity
 *
 * The beta schedule is checked against a golden computed from ComfyUI's own code, and the er_sde /
 * euler_ancestral update rules against goldens computed from transcriptions of its inner loops
 * (tests/gen/mkanimaer_golden.py -> tests/anima_er_golden.h, with the noise sequence dumped by
 * tests/gen/animaer_noise_dump.cpp). The schedule must match ComfyUI bit for bit; the trajectories
 * match within a small tolerance because radiance computes in f32 where the golden computes in f64
 * -- the noise is radiance's own Philox stream, so the update rule is exercised with identical
 * noise. Euler is checked bit for bit against flow_euler, so routing the default path through
 * flow_sampler provably changes nothing. */

/* gen.cpp's beta schedule and er_sde first-sigma offset. ref_test links rad_core, which defines
 * these; the declarations are repeated here so the case does not pull in all of core/gen/gen.h. */
namespace rad { namespace gen {
std::vector<float> schedule_flow_beta(const RadGeneratorDecl& d, int32_t steps);
float flow_percent_to_sigma(double shift, double percent);
int32_t sampler_id(const std::string& name);
}}

/* The beta schedule, for every step count the golden covers, is bit for bit ComfyUI's
 * beta_scheduler: the same rint indices (the bisection beta_ppf reaches adjacent f64 values of
 * scipy's, and none of these products lands on a .5 boundary) and the same f32 table reads. */
TEST(flow_sampler_beta_schedule_matches_comfyui) {
    RadGeneratorDecl decl{};
    decl.shift = 3.0;
    decl.sigma_grid = 1000;
    const int nrows = (int)(sizeof(anima_er_golden::kSchedSteps) /
                           sizeof(anima_er_golden::kSchedSteps[0]));
    int off = 0;
    for (int r = 0; r < nrows; ++r) {
        const int steps = anima_er_golden::kSchedSteps[r];
        const int len = anima_er_golden::kSchedLen[r];
        std::vector<float> sig = rad::gen::schedule_flow_beta(decl, steps);
        REQUIRE_EQ((int)sig.size(), len);
        for (int i = 0; i < len; ++i)
            CHECK_EQ(sig[i], anima_er_golden::kSchedules[off + i]);
        off += len;
    }
}

/* ComfyUI spells euler_ancestral both ways; the API accepts both, and an unknown
 * name still resolves to no sampler. */
TEST(sampler_id_accepts_euler_a_alias) {
    REQUIRE(rad::gen::sampler_id("euler_ancestral") >= 0);
    REQUIRE_EQ(rad::gen::sampler_id("euler_a"), rad::gen::sampler_id("euler_ancestral"));
    REQUIRE_EQ(rad::gen::sampler_id("dpmpp_2m_sde"), -1);
}

/* Sampler 0 (Euler) is flow_euler's arithmetic bit for bit, so the default path is unchanged:
 * the same inputs give the same state and preview through either op. */
TEST(flow_sampler_euler_is_bit_identical_to_flow_euler) {
    const int64_t n = 2, len = 2, st = len;
    T v(RAD_BF16, {2 * len, n});
    v.f({1.0f, -0.5f, 0.25f, 0.5f, -0.5f, 0.25f, 0.75f, -0.25f});
    T sg(RAD_F32, {2});  sg.f({0.8f, 0.8f});
    T sgn(RAD_F32, {2}); sgn.f({0.4f, 0.4f});
    T sgp(RAD_F32, {2}); sgp.f({0.0f, 0.0f});
    T spp(RAD_F32, {2}); spp.f({0.0f, 0.0f});
    T cfg(RAD_F32, {2}); cfg.f({4.0f, 0.0f});
    T pair(RAD_I32, {2}); pair.n({1, -2});
    T lane(RAD_I32, {2}); lane.n({0, 0});
    T fl(RAD_I32, {2}); fl.n({4, 0});
    T seed(RAD_U32, {4}); seed.n({0x1234ABCD, 0x5678EF01, 0, 0});
    T smp(RAD_I32, {2}); smp.n({0, 0});
    T stp(RAD_I32, {2}); stp.n({0, 0});
    T cu(RAD_I32, {3}); cu.n({0, len, 2 * len});
    T hist(RAD_F32, {2 * len, n});
    T state_e(RAD_BF16, {len, n}); state_e.f({0.5f, -0.5f, 0.25f, 0.75f});
    T prev_e(RAD_BF16, {len, n});
    CHECK_OK(run("flow_euler", A().t(v).t(sg).t(sgn).t(cfg).t(pair).t(lane).t(fl).t(seed).t(cu)
                 .tnull().tnull().t(state_e).t(prev_e)
                 .i("M", 2).i("n", n).i("stride", st).s("dtype", "bf16")));
    T state_s(RAD_BF16, {len, n}); state_s.f({0.5f, -0.5f, 0.25f, 0.75f});
    T prev_s(RAD_BF16, {len, n});
    CHECK_OK(run("flow_sampler", A().t(v).t(sg).t(sgn).t(sgp).t(spp).t(cfg).t(pair).t(lane)
                 .t(fl).t(seed).t(smp).t(stp).t(cu).t(state_s).t(hist).t(prev_s)
                 .i("M", 2).i("n", n).i("stride", st).s("dtype", "bf16")));
    for (int64_t i = 0; i < len * n; ++i) {
        CHECK_EQ(state_s.at(i), state_e.at(i));
        CHECK_EQ(prev_s.at(i), prev_e.at(i));
    }
}

/* er_sde over the four golden steps, with the first-sigma offset the driver applies, matching
 * ComfyUI's sample_er_sde given the dumped noise. f32 against f64 leaves the state within 1e-3. */
TEST(flow_sampler_er_sde_matches_comfyui) {
    const int64_t n = anima_er_golden::kN, len = anima_er_golden::kLen, st = len;
    const int N = anima_er_golden::kSteps;
    T v(RAD_F32, {2 * len, n});
    T state(RAD_F32, {len, n});
    for (int64_t i = 0; i < len * n; ++i) {
        v.set(i, anima_er_golden::kVc[i]);
        v.set(len * n + i, anima_er_golden::kVn[i]);
        state.set(i, anima_er_golden::kX0[i]);
    }
    T hist(RAD_F32, {2 * len, n});
    T sg(RAD_F32, {2}), sgn(RAD_F32, {2}), sgp(RAD_F32, {2}), spp(RAD_F32, {2});
    T cfg(RAD_F32, {2}); cfg.f({(float)anima_er_golden::kCfg, 0.0f});
    T pair(RAD_I32, {2}); pair.n({1, -2});
    T lane(RAD_I32, {2}); lane.n({0, 0});
    T fl(RAD_I32, {2}); fl.n({0, 0});
    T seed(RAD_U32, {4});
    seed.n({(int64_t)anima_er_golden::kSeedLo, (int64_t)anima_er_golden::kSeedHi, 0, 0});
    T smp(RAD_I32, {2}); smp.n({3, 3});
    T stp(RAD_I32, {2});
    T cu(RAD_I32, {3}); cu.n({0, len, 2 * len});
    RadGeneratorDecl decl{};
    decl.shift = 3.0;
    decl.sigma_grid = 1000;
    std::vector<float> sig = rad::gen::schedule_flow_beta(decl, N);
    /* The driver's er_sde offset: a schedule starting at 1 steps from percent_to_sigma(1e-4). */
    if (sig[0] >= 1.0f) sig[0] = rad::gen::flow_percent_to_sigma(decl.shift, 1.0e-4);
    for (int i = 0; i < N; ++i) {
        sg.f({sig[i], sig[i]});
        sgn.f({sig[i + 1], sig[i + 1]});
        sgp.f({i > 0 ? sig[i - 1] : 0.0f, 0.0f});
        spp.f({i > 1 ? sig[i - 2] : 0.0f, 0.0f});
        stp.n({i, i});
        CHECK_OK(run("flow_sampler", A().t(v).t(sg).t(sgn).t(sgp).t(spp).t(cfg).t(pair).t(lane)
                     .t(fl).t(seed).t(smp).t(stp).t(cu).t(state).t(hist).tnull()
                     .i("M", 2).i("n", n).i("stride", st).s("dtype", "f32")));
        for (int64_t j = 0; j < len * n; ++j)
            CHECK_NEAR(state.at(j), anima_er_golden::kErSde[i * len * n + j], 1e-3);
    }
}

/* euler_ancestral over the same four steps, on the raw (unoffset) beta schedule -- its ComfyUI
 * sampler never offsets -- matching ComfyUI's sample_euler_ancestral_RF given the same noise. */
TEST(flow_sampler_euler_ancestral_matches_comfyui) {
    const int64_t n = anima_er_golden::kN, len = anima_er_golden::kLen, st = len;
    const int N = anima_er_golden::kSteps;
    T v(RAD_F32, {2 * len, n});
    T state(RAD_F32, {len, n});
    for (int64_t i = 0; i < len * n; ++i) {
        v.set(i, anima_er_golden::kVc[i]);
        v.set(len * n + i, anima_er_golden::kVn[i]);
        state.set(i, anima_er_golden::kX0[i]);
    }
    T hist(RAD_F32, {2 * len, n});
    T sg(RAD_F32, {2}), sgn(RAD_F32, {2}), sgp(RAD_F32, {2}), spp(RAD_F32, {2});
    T cfg(RAD_F32, {2}); cfg.f({(float)anima_er_golden::kCfg, 0.0f});
    T pair(RAD_I32, {2}); pair.n({1, -2});
    T lane(RAD_I32, {2}); lane.n({0, 0});
    T fl(RAD_I32, {2}); fl.n({0, 0});
    T seed(RAD_U32, {4});
    seed.n({(int64_t)anima_er_golden::kSeedLo, (int64_t)anima_er_golden::kSeedHi, 0, 0});
    T smp(RAD_I32, {2}); smp.n({1, 1});
    T stp(RAD_I32, {2});
    T cu(RAD_I32, {3}); cu.n({0, len, 2 * len});
    RadGeneratorDecl decl{};
    decl.shift = 3.0;
    decl.sigma_grid = 1000;
    std::vector<float> sig = rad::gen::schedule_flow_beta(decl, N);   /* no offset */
    for (int i = 0; i < N; ++i) {
        sg.f({sig[i], sig[i]});
        sgn.f({sig[i + 1], sig[i + 1]});
        sgp.f({i > 0 ? sig[i - 1] : 0.0f, 0.0f});
        spp.f({i > 1 ? sig[i - 2] : 0.0f, 0.0f});
        stp.n({i, i});
        CHECK_OK(run("flow_sampler", A().t(v).t(sg).t(sgn).t(sgp).t(spp).t(cfg).t(pair).t(lane)
                     .t(fl).t(seed).t(smp).t(stp).t(cu).t(state).t(hist).tnull()
                     .i("M", 2).i("n", n).i("stride", st).s("dtype", "f32")));
        for (int64_t j = 0; j < len * n; ++j)
            CHECK_NEAR(state.at(j), anima_er_golden::kEulerAnc[i * len * n + j], 1e-3);
    }
}

RAD_TEST_MAIN()
