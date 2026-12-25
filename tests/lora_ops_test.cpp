/* lora_ops_test.cpp -- lora_shrink and lora_expand in libref and libavx, over one case matrix.
 *
 * The matrix and the checks are tests/lora_cases.h's: M in {1, 3, 17, 64, 130}, R in {16, 32, 48},
 * S = 4, K and N in {64, 256, 1000}, `a` bf16 or E4M3 with a 128-column scale stream (and f16, f32,
 * `y` bf16, f32 (and f16), `a`/`y` as column slices, slots mixing -1, -5, 0..3 and S. Each library
 * is held separately to the same double-precision sums -- so libref and libavx agree with each
 * other to twice the bound -- and to the base-row contract by bytes: shrink leaves a sentinel NaN
 * in a base row of `t`, expand leaves a base row of `y` exactly as it was, -0 included.
 *
 * avx_check already compares libavx with libref at every ISA level on drawn geometries; what this
 * adds is the hand-built part a draw cannot reach: the -1 and -5 spellings of a base row (a draw
 * never produces a negative slot), the sentinel and -0 bytes, and wide row strides on `a`, its
 * scale and `y`. libavx is run at every level this machine executes.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "plugin_loader.h"
#include "lora_cases.h"
#include "format/safetensors.h"
#include "lora/lora.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace rad;

namespace {

struct Lib {
    KernelPlugin plug;
    lora_cases::LaunchFn shrink = nullptr, expand = nullptr;
    int (*isa_force)(int) = nullptr;
    const char* (*isa_name)(int) = nullptr;

    void open(const char* so) {
        std::vector<std::string> paths;
        if (const char* home = std::getenv("RADIANCE_HOME"))
            paths.push_back(std::string(home) + "/kernels/" + so);
        paths.push_back(std::string("radiance_home/kernels/") + so);
        paths.push_back(std::string("build/radiance_home/kernels/") + so);
        for (auto& p : paths)
            if (plug.open(p.c_str(), false)) break;
        if (!plug.handle) return;
        /* As the loader does: libavx builds its fp8 decode table here, and a launch before it reads
         * every scalar-path fp8 code as 0. */
        auto open_fn = plug.sym<int (*)(void)>("rad_plugin_open");
        if (open_fn && open_fn() < 0) return;
        isa_force = plug.sym<int (*)(int)>("avx_isa_force");
        isa_name = plug.sym<const char* (*)(int)>("avx_isa_name");
        if (const auto* k = plug.find_if([](const RadKernelInfo* r) {
                return r->op && !std::strcmp(r->op, "lora_shrink");
            }))
            shrink = k->launch;
        if (const auto* k = plug.find_if([](const RadKernelInfo* r) {
                return r->op && !std::strcmp(r->op, "lora_expand");
            }))
            expand = k->launch;
    }
};

}  /* namespace */

TEST(lora_libref_and_libavx_over_the_matrix) {
    Lib ref, avx;
    ref.open("libref.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(ref.expand != nullptr);
    avx.open("libavx.so");
    REQUIRE(avx.shrink != nullptr);
    REQUIRE(avx.expand != nullptr);
    /* Every ISA level the machine executes; a level the CPU lacks is clamped by avx_isa_force and
     * then not counted, as avx_check does. Without the symbol, the level libavx picked itself. */
    const int levels = avx.isa_force ? 4 : 1;
    for (int lvl = 0; lvl < levels; ++lvl) {
        if (avx.isa_force && avx.isa_force(lvl) != lvl) continue;
        std::vector<lora_cases::Impl> impls = {
            { "libref", ref.shrink, ref.expand, false },
            { "libavx", avx.shrink, avx.expand, false },
        };
        lora_cases::Tally T;
        lora_cases::run_matrix(T, impls, 11 + (unsigned)lvl);
        std::fprintf(stderr, "    libavx at %s: %d implementation-cases, %d failure(s); worst "
                     "|err|/tol shrink %.3f, expand %.3f\n",
                     avx.isa_name ? avx.isa_name(lvl) : "its own level", T.cases, T.fails,
                     T.worst_shrink, T.worst_expand);
        CHECK(T.cases > 0);
        CHECK_EQ(T.fails, 0);
    }
    if (avx.isa_force) avx.isa_force(3);           /* back to the highest the machine allows */
}

TEST(lora_shrink_r_scale_optional_and_per_rank) {
    Lib ref, avx;
    ref.open("libref.so");
    avx.open("libavx.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(avx.shrink != nullptr);

    constexpr int64_t M = 10, K = 32, R = 8, S = 2;
    std::vector<uint16_t> x((size_t)(M * K));
    std::vector<uint16_t> la((size_t)(S * R * K));
    std::vector<int32_t> sl = { 0, -1, 1, 0, 1, -5, 0, 1, 0, 1 };
    std::vector<float> rs = {
        0.5f, 0.0f, -1.25f, 2.0f, 1.0f, 0.25f, 0.0f, -0.5f,   /* slot 0 */
        -0.75f, 1.5f, 0.0f, 0.0f, 0.3f, 0.9f, -1.0f, 0.0f     /* slot 1 */
    };
    for (size_t i = 0; i < x.size(); ++i)  x[i]  = rad_f32_to_bf16(0.1f * (float)((int)(i % 13) - 6));
    for (size_t i = 0; i < la.size(); ++i) la[i] = rad_f32_to_bf16(0.08f * (float)((int)(i % 11) - 5));

    auto run_one = [&](lora_cases::LaunchFn fn, bool pass_6, bool valid_rs, std::vector<float>* out) {
        out->assign((size_t)(M * R), -999.0f);
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S), RAD_STR("dtype", "bf16")
        };
        RadTensor ts[6]{};
        ts[0].data = x.data(); ts[0].dtype = RAD_BF16; ts[0].rank = 2;
        ts[0].shape[0] = M; ts[0].shape[1] = K; ts[0].stride[0] = K; ts[0].stride[1] = 1;
        ts[1].dtype = RAD_DT_INVALID;   /* absent a_scale */
        ts[2].data = sl.data(); ts[2].dtype = RAD_I32; ts[2].rank = 1;
        ts[2].shape[0] = M; ts[2].stride[0] = 1;
        ts[3].data = la.data(); ts[3].dtype = RAD_BF16; ts[3].rank = 3;
        ts[3].shape[0] = S; ts[3].shape[1] = R; ts[3].shape[2] = K;
        ts[3].stride[0] = R * K; ts[3].stride[1] = K; ts[3].stride[2] = 1;
        ts[4].data = out->data(); ts[4].dtype = RAD_F32; ts[4].rank = 2;
        ts[4].shape[0] = M; ts[4].shape[1] = R; ts[4].stride[0] = R; ts[4].stride[1] = 1;
        if (valid_rs) {
            ts[5].data = rs.data(); ts[5].dtype = RAD_F32; ts[5].rank = 2;
            ts[5].shape[0] = S; ts[5].shape[1] = R; ts[5].stride[0] = R; ts[5].stride[1] = 1;
        } else {
            ts[5].dtype = RAD_DT_INVALID;
        }
        RadArgs a{};
        a.p = ps; a.n_p = 5; a.t = ts; a.n_t = pass_6 ? 6 : 5;
        REQUIRE_EQ(fn(&a, nullptr), RAD_OK);
    };

    for (auto fn : { ref.shrink, avx.shrink }) {
        std::vector<float> t5, t6_null, t6_scaled;
        run_one(fn, false, false, &t5);
        run_one(fn, true,  false, &t6_null);
        run_one(fn, true,  true,  &t6_scaled);
        /* 5-operand call and 6-operand call with absent r_scale must be bit-identical. */
        CHECK(t5 == t6_null);
        for (int64_t m = 0; m < M; ++m) {
            const int32_t s = sl[(size_t)m];
            for (int64_t j = 0; j < R; ++j) {
                const size_t idx = (size_t)(m * R + j);
                if (s < 0 || s >= S) {
                    CHECK_EQ(t6_scaled[idx], -999.0f);  /* base row untouched */
                } else if (rs[(size_t)(s * R + j)] == 0.0f) {
                    CHECK_EQ(t6_scaled[idx], 0.0f);     /* exact zero */
                } else {
                    const float expected = t5[idx] * rs[(size_t)(s * R + j)];
                    CHECK_NEAR(t6_scaled[idx], expected, 1e-5f);
                }
            }
        }
    }
}

/* A text model's rotated linear (gemm_nt_q at i8a8h) is fed had_quant_act_i8g's codes of H128(x),
 * not x; its LoRA site packs A rotated into that basis (lora::pack_modules on an fwht128_input
 * site) and lora_shrink reads the GEMM's own codes and scales. The pair must give A.x: here
 * libref's own quantiser writes the codes, at a scale group of 128 and of 256 (two rotations under
 * one scale, IQ8R's form), libref and libavx shrink them, and both are held to the
 * double-precision A.x within what the int8 codes cost (a code is off by at most half a step, so
 * |t - A.x| <= sum over k of |A_rot[k]| * (s_g / 2), plus A's own bf16 rounding). The rows mix two
 * adapter slots and base rows: each adapter row gets its own slot's A, and a base row of `t` is
 * left as it was. A packed without the rotation is far off. */
TEST(lora_shrink_over_rotated_int8_codes_gives_the_plain_product) {
    Lib ref, avx;
    ref.open("libref.so");
    avx.open("libavx.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(avx.shrink != nullptr);
    lora_cases::LaunchFn quant = nullptr;
    if (const auto* k = ref.plug.find_if([](const RadKernelInfo* r) {
            return r->op && !std::strcmp(r->op, "had_quant_act_i8g");
        }))
        quant = k->launch;
    REQUIRE(quant != nullptr);

    constexpr int64_t M = 5, K = 512, R = 16, S = 2, rank = 12;
    const int32_t kSlots[M] = { 0, -1, 1, 0, -1 };   /* -1: a base row */
    std::vector<float> x((size_t)(M * K));
    std::vector<std::vector<float>> a(S, std::vector<float>((size_t)(rank * K)));
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin(0.37f * (float)i) * (i % 97 == 5 ? 9.0f : 1.0f);   /* a few outliers */
    for (int64_t sl = 0; sl < S; ++sl)
        for (size_t i = 0; i < a[(size_t)sl].size(); ++i)
            a[(size_t)sl][i] = std::cos(0.051f * (float)(i * 7 + 3) + 1.3f * (float)sl) * 0.2f;

    /* One adapter's A packed as a site over an fwht128 weight packs it (or, for contrast, as a
     * plain one); the slots' pool is the two packed one after the other. */
    auto pack = [&](bool fwht, std::vector<float>& av, std::vector<uint16_t>* out) {
        const std::string mod = "model.layers.0.self_attn.q_proj";
        lora::Site site;
        site.pool = 0; site.weight = "blk.0.attn_q.weight"; site.max_rank = (int)R; site.R = R;
        site.K_r = K; site.K_full = K; site.N_r = 16; site.fwht128_input = fwht;
        site.parts_resolved = true; site.part_total = { 16 };
        lora::SiteSource src;
        src.module = mod; src.slot = 0; src.targeted = true; src.part_lo = 0; src.part_hi = 1;
        site.sources.push_back(src);
        lora::SitePart sp;
        sp.module = mod; sp.src_lo = 0; sp.src_hi = 16;
        site.parts.push_back(sp);
        std::vector<float> b((size_t)(16 * rank), 0.5f);
        StTensor ta, tb;
        ta.name = mod + ".lora_A.weight"; ta.dtype = RAD_F32; ta.dtype_str = "F32";
        ta.shape = { rank, K }; ta.bytes = av.size() * 4;
        ta.data = reinterpret_cast<const uint8_t*>(av.data());
        tb.name = mod + ".lora_B.weight"; tb.dtype = RAD_F32; tb.dtype_str = "F32";
        tb.shape = { 16, rank }; tb.bytes = b.size() * 4;
        tb.data = reinterpret_cast<const uint8_t*>(b.data());
        std::map<std::string, lora::AdModule> mods;
        mods[mod] = { mod, &ta, &tb, rank, 16.0, 16.0f / (float)rank };
        lora::AdapterInfo info;
        std::vector<lora::PackedSite> packed;
        std::string err;
        REQUIRE_EQ(lora::pack_modules({ site }, (int)R, mods, &info, &packed, &err), RAD_OK);
        REQUIRE_EQ(packed.size(), (size_t)1);
        out->insert(out->end(), packed[0].a.begin(), packed[0].a.end());
    };
    std::vector<uint16_t> a_rot, a_plain;
    for (int64_t sl = 0; sl < S; ++sl) {
        pack(true, a[(size_t)sl], &a_rot);
        pack(false, a[(size_t)sl], &a_plain);
    }
    REQUIRE_EQ(a_rot.size(), (size_t)(S * R * K));

    for (const int64_t G : { (int64_t)128, (int64_t)256 }) {
        /* The GEMM's activation: [M, K] int8 codes of H128(x), one f32 scale a group. */
        std::vector<int8_t> q((size_t)(M * K));
        std::vector<float>  s((size_t)(M * (K / G)));
        {
            RadParam ps[2] = { RAD_INT("n", K), RAD_INT("group", G) };
            RadTensor ts[3]{};
            ts[0].data = x.data(); ts[0].dtype = RAD_F32; ts[0].rank = 2;
            ts[0].shape[0] = M; ts[0].shape[1] = K; ts[0].stride[0] = K; ts[0].stride[1] = 1;
            ts[1].data = q.data(); ts[1].dtype = RAD_I8; ts[1].rank = 2;
            ts[1].shape[0] = M; ts[1].shape[1] = K; ts[1].stride[0] = K; ts[1].stride[1] = 1;
            ts[2].data = s.data(); ts[2].dtype = RAD_F32; ts[2].rank = 2;
            ts[2].shape[0] = M; ts[2].shape[1] = K / G; ts[2].stride[0] = K / G;
            ts[2].stride[1] = 1;
            RadArgs args{};
            args.p = ps; args.n_p = 2; args.t = ts; args.n_t = 3;
            REQUIRE_EQ(quant(&args, nullptr), RAD_OK);
        }

        auto shrink = [&](lora_cases::LaunchFn fn, std::vector<uint16_t>& la,
                          std::vector<float>* t) {
            std::vector<int32_t> slot(kSlots, kSlots + M);
            t->assign((size_t)(M * R), std::nanf(""));
            RadParam ps[6] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("R", R),
                               RAD_INT("S", S), RAD_INT("group", G), RAD_STR("dtype", "i8") };
            RadTensor ts[5]{};
            ts[0].data = q.data(); ts[0].dtype = RAD_I8; ts[0].rank = 2;
            ts[0].shape[0] = M; ts[0].shape[1] = K; ts[0].stride[0] = K; ts[0].stride[1] = 1;
            ts[1].data = s.data(); ts[1].dtype = RAD_F32; ts[1].rank = 2;
            ts[1].shape[0] = M; ts[1].shape[1] = K / G; ts[1].stride[0] = K / G;
            ts[1].stride[1] = 1;
            ts[2].data = slot.data(); ts[2].dtype = RAD_I32; ts[2].rank = 1;
            ts[2].shape[0] = M; ts[2].stride[0] = 1;
            ts[3].data = la.data(); ts[3].dtype = RAD_BF16; ts[3].rank = 3;
            ts[3].shape[0] = S; ts[3].shape[1] = R; ts[3].shape[2] = K;
            ts[3].stride[0] = R * K; ts[3].stride[1] = K; ts[3].stride[2] = 1;
            ts[4].data = t->data(); ts[4].dtype = RAD_F32; ts[4].rank = 2;
            ts[4].shape[0] = M; ts[4].shape[1] = R; ts[4].stride[0] = R; ts[4].stride[1] = 1;
            RadArgs args{};
            args.p = ps; args.n_p = 6; args.t = ts; args.n_t = 5;
            REQUIRE_EQ(fn(&args, nullptr), RAD_OK);
        };

        for (auto fn : { ref.shrink, avx.shrink }) {
            std::vector<float> t_rot, t_plain;
            shrink(fn, a_rot, &t_rot);
            shrink(fn, a_plain, &t_plain);
            double worst = 0.0, plain_err = 0.0, norm = 0.0;
            for (int64_t m = 0; m < M; ++m) {
                const int32_t sl = kSlots[m];
                for (int64_t j = 0; j < R; ++j) {
                    const float got = t_rot[(size_t)(m * R + j)];
                    if (sl < 0) {   /* a base row: left as it was */
                        CHECK(std::isnan(got));
                        continue;
                    }
                    const std::vector<float>& av = a[(size_t)sl];
                    const uint16_t* ar = a_rot.data() + (size_t)sl * R * K;
                    double want = 0.0, tol = 1e-4;
                    if (j < rank) {
                        for (int64_t k = 0; k < K; ++k)
                            want += (double)av[(size_t)(j * K + k)] *
                                    (double)x[(size_t)(m * K + k)];
                        for (int64_t g = 0; g < K / G; ++g) {
                            const double sg = s[(size_t)(m * (K / G) + g)];
                            for (int64_t k = g * G; k < (g + 1) * G; ++k) {
                                const double r = std::fabs(rad_bf16_to_f32(ar[j * K + k]));
                                const double hx = std::fabs((double)q[(size_t)(m * K + k)] * sg);
                                tol += r * (0.5 * sg + hx / 256.0);   /* half a code; bf16 A */
                            }
                        }
                    }
                    worst = std::max(worst, std::fabs(got - want) / tol);
                    plain_err = std::max(plain_err,
                                         std::fabs((double)t_plain[(size_t)(m * R + j)] - want));
                    norm = std::max(norm, std::fabs(want));
                    CHECK(std::fabs(got - want) <= tol);
                }
            }
            std::fprintf(stderr, "    group %lld: rotated A over rotated codes: worst |err|/tol "
                         "%.3f; unrotated A: max |err| %.3g against max |A.x| %.3g\n",
                         (long long)G, worst, plain_err, norm);
            CHECK(plain_err > 0.1 * norm);   /* the rotation is what makes it right */
        }
    }
}

RAD_TEST_MAIN()
