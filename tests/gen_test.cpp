/* gen_test.cpp -- the image generator's request side (core/gen/gen.h) and its pass driver's
 * admission (core/gen/driver.h), against sched_fakes.h's KV manager and device layer.
 */
#include "sched_fakes.h"

using namespace sched_fake;

#include "gen/driver.h"
#include "gen/gen.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace rad;

namespace {

RadGeneratorDecl decl_base() {
    RadGeneratorDecl d{};
    d.name = "test";
    d.layout = RAD_GEN_LAYOUT_JOINT_GRID;
    d.latent_scale = 16;
    d.size_multiple = 32;
    d.pixel_channels = 4;
    d.slot_rows = 4;
    d.max_tokens = 1024;
    d.max_refs = 2;
    d.ref_area = 256 * 256;
    d.default_steps = 4;
    d.shift = 1.0;
    d.max_lanes = 4;
    return d;
}

/* The schedule diffusers' FlowMatchEulerDiscreteScheduler.set_timesteps gives, in double:
 * linspace(1, 1/n, n), shifted (exp(mu) / (exp(mu) + 1/t - 1) dynamically, s*t / (1 + (s-1)*t)
 * statically), stretched so the last sigma is the terminal, then a closing 0. */
std::vector<double> diffusers_sigmas(const RadGeneratorDecl& d, int n, int64_t tokens) {
    std::vector<double> s;
    for (int i = 0; i < n; ++i) s.push_back(n == 1 ? 1.0 : 1.0 + (1.0 / n - 1.0) * i / (n - 1));
    if (d.dyn_shift) {
        const double m = (d.max_shift - d.base_shift) / (double)(d.max_seq - d.base_seq);
        const double mu = (double)tokens * m + d.base_shift - m * (double)d.base_seq;
        const double e = d.shift_exp ? std::exp(mu) : mu;
        for (double& t : s) t = e / (e + (1.0 / t - 1.0));
    } else {
        for (double& t : s) t = d.shift * t / (1.0 + (d.shift - 1.0) * t);
    }
    if (d.shift_terminal > 0) {
        const double scale = (1.0 - s.back()) / (1.0 - d.shift_terminal);
        for (double& t : s) t = 1.0 - (1.0 - t) / scale;
    }
    s.push_back(0.0);
    return s;
}

bool close_to(const std::vector<float>& got, const std::vector<double>& want, double tol) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i)
        if (std::fabs((double)got[i] - want[i]) > tol) return false;
    return true;
}

}  /* namespace */

/* ================================================================== the schedule */
/* The sigmas follow diffusers' FlowMatchEuler for both shifts, the exponential and linear
 * dynamic forms and the terminal stretch, and end in 0. A wrong sigma degrades every image with
 * no error anywhere. */
TEST(the_schedule_is_diffusers_flow_match_euler) {
    RadGeneratorDecl d = decl_base();
    d.dyn_shift = 1; d.shift_exp = 1;
    d.base_shift = 0.5; d.max_shift = 0.9; d.base_seq = 256; d.max_seq = 8192;
    d.shift_terminal = 0.02;
    for (int n : { 1, 4, 30 })
        for (int64_t tokens : { (int64_t)256, (int64_t)1024, (int64_t)4096 }) {
            const std::vector<float> s = gen::schedule(d, {}, n, tokens);
            CHECK(close_to(s, diffusers_sigmas(d, n, tokens), 2e-6));
            CHECK_EQ(s.back(), 0.0f);
            if (n > 1) CHECK_NEAR(s[(size_t)n - 1], 0.02, 2e-6);   /* the terminal */
        }
    d.shift_exp = 0;
    CHECK(close_to(gen::schedule(d, {}, 6, 2048), diffusers_sigmas(d, 6, 2048), 2e-6));
    d.dyn_shift = 0; d.shift_terminal = 0; d.shift = 3.0;
    CHECK(close_to(gen::schedule(d, {}, 5, 999), diffusers_sigmas(d, 5, 999), 2e-6));
    /* 0 steps is the model's default. */
    CHECK_EQ(gen::schedule(d, {}, 0, 64).size(), (size_t)d.default_steps + 1);
}

/* FLUX.2's mu comes from the token count and the step count together (diffusers'
 * compute_empirical_mu); the values are that function's, and its pipeline's sigmas. */
TEST(the_empirical_mu_schedule_is_diffusers_flux2) {
    CHECK_NEAR(gen::empirical_mu(4096, 4), 2.2911798941, 1e-9);
    CHECK_NEAR(gen::empirical_mu(4096, 50), 2.0233511571, 1e-9);
    CHECK_NEAR(gen::empirical_mu(1024, 28), 1.8591765772, 1e-9);
    CHECK_NEAR(gen::empirical_mu(4300, 10), 2.2740714253, 1e-9);
    /* Past 4300 tokens the step count drops out. */
    CHECK_NEAR(gen::empirical_mu(4301, 10), 1.1846969300, 1e-9);
    CHECK_NEAR(gen::empirical_mu(8192, 4), 1.8433265000, 1e-9);
    RadGeneratorDecl d = decl_base();
    d.dyn_shift = 1; d.shift_exp = 1; d.shift_terminal = 0; d.sigma_lower = 0;
    d.base_shift = 0.5; d.max_shift = 1.15; d.base_seq = 256; d.max_seq = 4096;
    d.shift_empirical_mu = 1;
    CHECK(close_to(gen::schedule(d, {}, 4, 4096),
                   { 1.0, 0.96738399, 0.90814392, 0.76719996, 0.0 }, 2e-6));
    const std::vector<float> s = gen::schedule(d, {}, 50, 4096);
    REQUIRE_EQ(s.size(), (size_t)51);
    CHECK_NEAR(s[1], 0.99730906, 2e-6);
    CHECK_NEAR(s[3], 0.99163158, 2e-6);
    CHECK_NEAR(s[49], 0.13371896, 2e-6);
}

/* With a t stride the k-th reference sits at t = stride (1 + k) and l = 0, and every text row,
 * padding included, carries its own index on l: FLUX.2's position ids. */
TEST(references_on_the_t_axis_are_flux2_position_ids) {
    gen::Branch b;
    b.tokens.assign(5, 7);
    gen::Layout lay;
    std::string why;
    REQUIRE_EQ(gen::build_joint_layout(
                   b, { .pad_multiple = 8, .hw_scale = 1.0, .text_l = true, .ref_t_stride = 10.0 },
                   { { 2, 3 }, { 1, 2 } }, &lay, &why),
               (int)RAD_OK);
    REQUIRE_EQ(lay.rows, (int64_t)16);
    CHECK_EQ(lay.n_pad, (int32_t)3);
    auto at = [&](int plane, int64_t row) { return lay.rope_f[(size_t)(plane * lay.rows + row)]; };
    for (int64_t i = 0; i < 8; ++i) {
        CHECK_EQ(at(0, i), 0.0f);
        CHECK_EQ(at(3, i), (float)i);
    }
    for (int64_t i = 0; i < 6; ++i) {
        CHECK_EQ(at(0, 8 + i), 10.0f);
        CHECK_EQ(at(1, 8 + i), (float)(i / 3));
        CHECK_EQ(at(2, 8 + i), (float)(i % 3));
        CHECK_EQ(at(3, 8 + i), 0.0f);
    }
    for (int64_t i = 0; i < 2; ++i) {
        CHECK_EQ(at(0, 14 + i), 20.0f);
        CHECK_EQ(at(2, 14 + i), (float)i);
        CHECK_EQ(at(3, 14 + i), 0.0f);
    }
}

/* A declared lower bound replaces 1/n as the end of the unshifted linspace. MOSSImageScheduler's
 * table is linspace(1, shift / (train_steps + shift - 1), n) through the static shift, so its last
 * sigma before the closing 0 is the same at every step count (25/1024 at shift 5 over 1000
 * training steps), where the default's is shift / (n + shift - 1): 5/12 at 8 steps, which leaves
 * 42% of the noise in the picture. 0 is the default, and one step is sigma 1 either way. */
TEST(a_declared_lower_bound_ends_the_schedule_at_every_step_count) {
    RadGeneratorDecl d = decl_base();
    d.dyn_shift = 0; d.shift_terminal = 0; d.shift = 5.0;
    d.sigma_lower = 5.0 / 1004.0;
    for (int n : { 2, 8, 20, 50 }) {
        std::vector<double> want;
        for (int i = 0; i < n; ++i) {
            const double v = 1.0 + (d.sigma_lower - 1.0) * i / (n - 1);
            want.push_back(d.shift * v / (1.0 + (d.shift - 1.0) * v));
        }
        want.push_back(0.0);
        const std::vector<float> s = gen::schedule(d, {}, n, 1024);
        REQUIRE_EQ(s.size(), (size_t)n + 1);
        CHECK(close_to(s, want, 2e-6));
        CHECK_EQ(s[0], 1.0f);
        CHECK_NEAR(s[(size_t)n - 1], 25.0 / 1024.0, 2e-6);
        CHECK_EQ(s.back(), 0.0f);
        for (size_t i = 1; i < s.size(); ++i) CHECK(s[i] < s[i - 1]);
    }
    const std::vector<float> one = gen::schedule(d, {}, 1, 1024);
    REQUIRE_EQ(one.size(), (size_t)2);
    CHECK_EQ(one[0], 1.0f);
    /* The bound is applied before the shift, whichever shift that is. */
    d.dyn_shift = 1; d.shift_exp = 1;
    d.base_shift = 0.5; d.max_shift = 0.9; d.base_seq = 256; d.max_seq = 8192;
    const double m = (0.9 - 0.5) / (8192 - 256), e = std::exp(1024 * m + 0.5 - 256 * m);
    CHECK_NEAR(gen::schedule(d, {}, 8, 1024)[7], e / (e + (1004.0 / 5.0 - 1.0)), 2e-6);
    /* Unset, the bound is diffusers' 1/n. */
    d.dyn_shift = 0; d.sigma_lower = 0;
    const std::vector<float> stock = gen::schedule(d, {}, 8, 1024);
    CHECK(close_to(stock, diffusers_sigmas(d, 8, 1024), 2e-6));
    CHECK_NEAR(stock[7], 5.0 / 12.0, 2e-6);
}

/* A schedule off a table of timesteps is ComfyUI's `simple` scheduler over its discrete flow
 * sampling (1000 timesteps, shift 3, multiplier 1): the sigmas below are what ComfyUI hands its
 * sampler, as f32. */
TEST(a_sigma_grid_is_comfyui_simple_schedule) {
    RadGeneratorDecl d = decl_base();
    d.dyn_shift = 0; d.shift_terminal = 0; d.shift = 3.0;
    d.sigma_grid = 1000;
    const double want30[] = { 1, 0.988752544, 0.976987481, 0.964285672, 0.951353252, 0.937781036,
                              0.923076987, 0.908050597, 0.892220497, 0.87499994, 0.857326388,
                              0.838624299, 0.818181813, 0.797094703, 0.774661541, 0.75,
                              0.724405408, 0.697002113, 0.666666687, 0.634948134, 0.600719392,
                              0.5625, 0.522164285, 0.478201658, 0.428571463, 0.375562221,
                              0.317034721, 0.25, 0.177248672, 0.095505625, 0 };
    const std::vector<float> s = gen::schedule(d, {}, 30, 4096);
    REQUIRE_EQ(s.size(), (size_t)31);
    for (size_t i = 0; i < s.size(); ++i) CHECK_NEAR(s[i], want30[i], 1e-8);
    const double want7[] = { 1, 0.94771713, 0.882716119, 0.800373137, 0.69268024, 0.54580152,
                             0.333592534, 0 };
    const std::vector<float> s7 = gen::schedule(d, {}, 7, 1024);
    REQUIRE_EQ(s7.size(), (size_t)8);
    for (size_t i = 0; i < s7.size(); ++i) CHECK_NEAR(s7[i], want7[i], 1e-8);
}

/* A fixed schedule is taken as declared (with shift 1), then closed with 0. */
TEST(a_fixed_schedule_is_used_as_declared) {
    RadGeneratorDecl d = decl_base();
    const std::vector<float> s = gen::schedule(d, { 0.9, 0.5, 0.125 }, 10, 64);
    REQUIRE_EQ(s.size(), (size_t)4);
    CHECK_EQ(s[0], 0.9f); CHECK_EQ(s[1], 0.5f); CHECK_EQ(s[2], 0.125f); CHECK_EQ(s[3], 0.0f);
}

/* ================================================================== a discrete-time schedule */
/* Stable Diffusion XL's: 1000 timesteps, scaled-linear betas 0.00085..0.012. */
RadGeneratorDecl decl_discrete() {
    RadGeneratorDecl d = decl_base();
    d.train_steps = 1000;
    d.beta_schedule = RAD_GEN_BETAS_SCALED_LINEAR;
    d.beta_start = 0.00085;
    d.beta_end = 0.012;
    d.samplers = (1u << RAD_GEN_SAMPLER_COUNT) - 1;
    d.default_steps = 5;
    return d;
}

/* Each scheduler places five sigmas as ComfyUI's ModelSamplingDiscrete does (reference values
 * from its schedulers over the same table), and each sigma is conditioned at the timestep
 * ComfyUI picks for it. The table's ends are SDXL's sigma_min and sigma_max. */
TEST(a_discrete_schedule_is_comfyuis) {
    const RadGeneratorDecl d = decl_discrete();
    gen::DiscreteTable t;
    std::string why;
    REQUIRE_EQ(gen::discrete_table(d, &t, &why), (int)RAD_OK);
    CHECK_NEAR(t.sigma_min(), 0.0291671585, 1e-8);
    CHECK_NEAR(t.sigma_max(), 14.6146412, 2e-5);
    struct Want { int32_t sched; double s[5]; int32_t ts[5]; };
    const Want want[] = {
        { RAD_GEN_SCHED_NORMAL, { 14.6146402, 4.08608103, 1.61558032, 0.695149541, 0.0291671604 },
          { 999, 749, 500, 250, 0 } },
        { RAD_GEN_SCHED_KARRAS, { 14.6146431, 4.79653454, 1.27410078, 0.247949973, 0.0291671772 },
          { 999, 786, 427, 59, 0 } },
        { RAD_GEN_SCHED_EXPONENTIAL,
          { 14.6146402, 3.08897638, 0.652891755, 0.137996376, 0.0291671604 },
          { 999, 681, 233, 20, 0 } },
        { RAD_GEN_SCHED_SGM_UNIFORM,
          { 14.6146402, 5.09240818, 2.27973056, 1.16286457, 0.571188867 },
          { 999, 799, 599, 400, 200 } },
        { RAD_GEN_SCHED_SIMPLE, { 14.6146412, 5.08776331, 2.27646303, 1.16057837, 0.569284916 },
          { 999, 799, 599, 399, 199 } },
    };
    for (const Want& w : want) {
        const std::vector<float> s = gen::schedule_discrete(d, t, w.sched, 0);
        REQUIRE_EQ(s.size(), (size_t)6);
        for (int i = 0; i < 5; ++i) {
            CHECK_NEAR(s[(size_t)i], w.s[i], 2e-6 * w.s[i] + 1e-7);
            CHECK_EQ(t.timestep(s[(size_t)i]), w.ts[i]);
        }
        CHECK_EQ(s[5], 0.0f);
        CHECK_EQ(std::string(gen::scheduler_name(w.sched)).empty(), false);
        CHECK_EQ(gen::scheduler_id(gen::scheduler_name(w.sched)), w.sched);
    }
    /* Zero terminal SNR keeps the smallest sigma and makes the largest ComfyUI's 4518.76. */
    RadGeneratorDecl z = d;
    z.zero_snr = 1;
    gen::DiscreteTable tz;
    REQUIRE_EQ(gen::discrete_table(z, &tz, &why), (int)RAD_OK);
    CHECK_NEAR(tz.sigma_min(), 0.0291671585, 1e-8);
    CHECK_NEAR(tz.sigma_max(), 4518.76367, 0.01);
    CHECK_EQ(gen::sampler_id("dpmpp_2m"), (int32_t)RAD_GEN_SAMPLER_DPMPP_2M);
    CHECK_EQ(gen::sampler_id("ddim"), (int32_t)-1);
}

/* A discrete-time model's step carries, per entry, its sigmas (the one before included), the
 * timestep, the request's sampler, the step, the image's size, and on the host the entry's
 * conditioning rows, size and branch; the conditioning pass carries its tokens on the host. */
TEST(a_discrete_step_carries_its_sampler_and_each_entrys_geometry) {
    Program prog;
    prog.generator = decl_discrete();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.latent_scale = 8;
    d.cond_rows = 2 * 77;
    d.rope_hw_scale = 1.0;
    d.chunk_tokens = 75;
    d.chunk_bos = 49406;
    d.chunk_eos = 49407;
    d.pad_token = 49407;
    prog.ctx.max_tok = 4096;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto r = std::make_unique<gen::Request>();
    r->width = 64;
    r->height = 32;
    r->steps = 3;
    r->sampler = RAD_GEN_SAMPLER_DPMPP_2M;
    r->scheduler = RAD_GEN_SCHED_KARRAS;
    r->pos.tokens.assign(77, 5);
    r->has_neg = true;
    r->neg.tokens.assign(77, 6);
    r->cfg = 6.0f;
    r->ticket = std::make_shared<gen::Ticket>();
    std::string why;
    REQUIRE_EQ(drv.submit(std::move(r), &why), (int)RAD_OK);
    const RadBatch* b = drv.next(0);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
    REQUIRE(b->gen_b->tokens_h != nullptr);
    CHECK_EQ(b->gen_b->tokens_h[76], (int32_t)5);
    CHECK_OK(drv.done());
    REQUIRE(drv.next(1) != nullptr);
    CHECK_OK(drv.done());
    gen::DiscreteTable t;
    REQUIRE_EQ(gen::discrete_table(d, &t, &why), (int)RAD_OK);
    const std::vector<float> s = gen::schedule_discrete(d, t, RAD_GEN_SCHED_KARRAS, 3);
    for (int step = 0; step < 3; ++step) {
        b = drv.next(2 + step);
        REQUIRE(b != nullptr);
        REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
        const RadGenBatch* G = b->gen_b;
        REQUIRE_EQ(b->n_seq, (int64_t)2);
        CHECK_EQ(b->n_tok, (int64_t)(2 * (77 + 32)));
        for (int e = 0; e < 2; ++e) {
            CHECK_EQ(G->sigma[e], s[(size_t)step]);
            CHECK_EQ(G->sigma_next[e], s[(size_t)step + 1]);
            CHECK_EQ(G->sigma_prev[e], step ? s[(size_t)step - 1] : 0.0f);
            CHECK_EQ(G->timestep[e], (float)t.timestep(s[(size_t)step]));
            CHECK_EQ(G->sampler[e], (int32_t)RAD_GEN_SAMPLER_DPMPP_2M);
            CHECK_EQ(G->step[e], (int32_t)step);
            CHECK_EQ(G->size_px[2 * e], 32.0f);
            CHECK_EQ(G->size_px[2 * e + 1], 64.0f);
            CHECK_EQ(G->entry_h[4 * e], (int32_t)77);
            CHECK_EQ(G->entry_h[4 * e + 1], (int32_t)32);
            CHECK_EQ(G->entry_h[4 * e + 2], (int32_t)64);
            CHECK_EQ(G->entry_h[4 * e + 3], (int32_t)e);
        }
        CHECK_OK(drv.done());
    }
    /* A sampler the model does not serve is refused at submit. */
    d.samplers = 1u << RAD_GEN_SAMPLER_EULER;
    gen::Driver drv2;
    REQUIRE_EQ(drv2.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto r2 = std::make_unique<gen::Request>();
    r2->width = 64;
    r2->height = 32;
    r2->sampler = RAD_GEN_SAMPLER_EULER_ANCESTRAL;
    r2->pos.tokens.assign(77, 5);
    r2->ticket = std::make_shared<gen::Ticket>();
    CHECK_EQ(drv2.submit(std::move(r2), &why), (int)RAD_E_INVAL);
    /* So is `beta`, a flow-matching schedule a discrete table has no case for: taking it would
     * fall through to schedule_discrete's `normal` and render a normal-schedule image the caller
     * did not ask for. */
    d.samplers = (1u << RAD_GEN_SAMPLER_COUNT) - 1;
    gen::Driver drv3;
    REQUIRE_EQ(drv3.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto r3 = std::make_unique<gen::Request>();
    r3->width = 64;
    r3->height = 32;
    r3->sampler = RAD_GEN_SAMPLER_EULER;
    r3->scheduler = RAD_GEN_SCHED_BETA;
    r3->pos.tokens.assign(77, 5);
    r3->ticket = std::make_shared<gen::Ticket>();
    CHECK_EQ(drv3.submit(std::move(r3), &why), (int)RAD_E_INVAL);
}

/* ================================================================== the sequence */
/* An h x w image at frame `pos`: every row at that frame, height and width centred on zero. */
TEST(image_rotary_positions_centre_the_grid_on_its_frame) {
    int32_t p[3 * 12];
    gen::image_rope(7, 3, 4, p, 12);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) {
            const int k = r * 4 + c;
            CHECK_EQ(p[k], 7);
            CHECK_EQ(p[12 + k], r - 2);
            CHECK_EQ(p[24 + k], c - 2);
        }
}

/* The generator's sequence: the prompt past its fixed prefix, text rows at consecutive rotary
 * positions, each picture's slots replaced by its latent rows on a grid at one frame, and a
 * segment per run (bidirectional for a picture). Refused, by name, when a picture sits in the
 * prefix or its slots do not tile its latent grid. */
TEST(the_generators_sequence_lays_out_text_and_pictures) {
    gen::Branch b;
    b.tokens = { 90, 91, 92, 3, 4, 500, 500, 7, 8 };
    b.n_drop = 3;
    b.media = std::make_shared<mm::PromptMedia>();
    mm::RopeLayout::Run run;
    run.tok = 5; run.n = 2; run.item = 0;
    b.media->rope.runs.push_back(run);
    gen::Layout L;
    std::string why;
    REQUIRE_EQ(gen::build_layout(b, /*slot_rows=*/2, { { 2, 2 } }, &L, &why), (int)RAD_OK);
    REQUIRE_EQ(L.rows, (int64_t)8);
    const std::vector<int32_t> src = { 3, 4, -1, -2, -3, -4, 7, 8 };
    CHECK(L.src == src);
    const int32_t t[8] = { 0, 1, 2, 2, 2, 2, 4, 5 };
    const int32_t h[8] = { 0, 1, -1, -1, 0, 0, 4, 5 };
    const int32_t w[8] = { 0, 1, -1, 0, -1, 0, 4, 5 };
    for (int i = 0; i < 8; ++i) {
        CHECK_EQ(L.rope[(size_t)i], t[i]);
        CHECK_EQ(L.rope[(size_t)(8 + i)], h[i]);
        CHECK_EQ(L.rope[(size_t)(16 + i)], w[i]);
    }
    CHECK(L.seg == std::vector<int32_t>({ 0, 2, 6, 8 }));
    CHECK(L.bidi == std::vector<int32_t>({ 0, 1, 0 }));
    CHECK_EQ(L.next_pos, 6);

    CHECK_EQ(gen::build_layout(b, 2, { { 3, 2 } }, &L, &why), (int)RAD_E_INVAL);
    CHECK(has(why, "do not tile"));
    CHECK_EQ(gen::build_layout(b, 2, {}, &L, &why), (int)RAD_E_INVAL);
    CHECK(has(why, "were encoded for it"));
    b.media->rope.runs[0].tok = 2;
    CHECK_EQ(gen::build_layout(b, 2, { { 2, 2 } }, &L, &why), (int)RAD_E_INVAL);
    CHECK(has(why, "inside the prompt's fixed prefix"));
    b.media.reset();
    b.n_drop = 9;
    CHECK_EQ(gen::build_layout(b, 2, {}, &L, &why), (int)RAD_E_INVAL);
    CHECK(has(why, "no longer than its fixed prefix"));
}

/* ================================================================== the ticket */
/* Images pushed before the end are all delivered, the first finish wins, and an empty ticket
 * that has not ended times out rather than reporting the end. */
TEST(a_ticket_delivers_every_image_before_its_end) {
    gen::Ticket t;
    gen::Image im;
    bool timed_out = false;
    CHECK(!t.next(&im, 0, &timed_out));
    CHECK(timed_out);
    gen::Image a; a.index = 0;
    gen::Image b; b.index = 1;
    t.push(std::move(a));
    t.push(std::move(b));
    t.finish(RAD_OK);
    t.finish(RAD_E_STATE, "late");
    CHECK(!t.finished());
    CHECK(t.next(&im, 0, &timed_out) && im.index == 0);
    CHECK(t.next(&im, 0, &timed_out) && im.index == 1);
    CHECK(!t.next(&im, 0, &timed_out));
    CHECK(!timed_out);
    CHECK(t.finished());
    CHECK_EQ(t.status(), (int)RAD_OK);
}

/* ================================================================== the driver */
namespace {
struct GenFixture {
    Program prog;
    FakeKV  kv;
    gen::Driver drv;
    void build(int64_t max_tok = 2048, int64_t kv_blocks = 4096) {
        prog.generator = decl_base();
        prog.ctx.max_tok = max_tok;
        prog.ctx.max_seqs = 8;
        prog.kv_groups.emplace_back();
        prog.kv_groups[0].block_size = 16;
        KVGroupInfo g;
        g.name = "cond";
        g.decl.kind = RAD_KV_FULL;
        g.block_size = 16;
        prog.kv_groups.push_back(g);
        kv.setup(prog.kv_groups, 1 << 20, kv_blocks, 4);
    }
    int start() { return drv.init(prog, &kv, { gen::Driver::RankIO{} }); }
    std::unique_ptr<gen::Request> req(int w, int h, int n = 1) {
        auto r = std::make_unique<gen::Request>();
        r->width = w;
        r->height = h;
        r->n = n;
        r->pos.tokens = { 1, 2, 3, 4 };
        r->ticket = std::make_shared<gen::Ticket>();
        return r;
    }
};
}  /* namespace */

/* A request that can never run is refused at submission, naming the field: the size multiple,
 * the largest image, the rows a step with guidance would need, n, the picture count, the prompt's
 * length, the partial image count and an inpainting mask of the wrong size. */
TEST(the_generator_refuses_a_request_that_can_never_run_by_field) {
    GenFixture f;
    f.build(/*max_tok=*/1500);
    CHECK_OK(f.start());
    std::string why;
    auto refused = [&](std::unique_ptr<gen::Request> r, const char* says) {
        why.clear();
        CHECK_EQ(f.drv.submit(std::move(r), &why), (int)RAD_E_INVAL);
        const bool named = has(why, says);
        CHECK(named);
        if (!named) std::fprintf(stderr, "    refusal said: %s\n", why.c_str());
    };
    for (float bias : {INFINITY, -INFINITY, NAN, 17.0f, -17.0f, 3.0e38f}) {
        auto invalid_bias = f.req(64, 64);
        invalid_bias->ref_log_bias = bias;
        refused(std::move(invalid_bias), "reference log bias");
    }
    auto unsupported_boost = f.req(64, 64);
    unsupported_boost->ref_log_bias = 1.0f;
    refused(std::move(unsupported_boost), "grounded reference conditioning");
    refused(f.req(100, 64), "whole multiples of 32");
    refused(f.req(1024, 1024), "the largest this model makes is 1024 latent tokens");
    auto g = f.req(512, 512);
    g->has_neg = true;
    g->neg.tokens = { 1 };
    refused(std::move(g), "with guidance needs 2048 rows");
    refused(f.req(64, 64, 0), "n must be 1..4");
    refused(f.req(64, 64, 5), "n must be 1..4");
    auto refs = f.req(64, 64);
    refs->refs.resize(3);
    refused(std::move(refs), "at most 2 pictures");
    auto longp = f.req(64, 64);
    longp->pos.tokens.assign(1501, 7);
    refused(std::move(longp), "the prompt is 1501 tokens");
    auto prev = f.req(64, 64);
    prev->previews = 4;
    refused(std::move(prev), "partial_images must be 0..3");
    auto inp = f.req(64, 64);
    inp->inpaint = true;
    inp->inp_src.w = 64; inp->inp_src.h = 64;
    inp->inp_mask.assign(3, 1.0f);
    refused(std::move(inp), "the mask's picture is not at the size being made");
    CHECK_OK(f.drv.submit(f.req(512, 512), &why));
    CHECK_EQ(f.drv.queued(), (int64_t)1);
}

/* The reference pictures a request brings are what its context holds, as Qwen-Image 2.1 sizes them
 * (1024 x 1024 at most, 4569 rows each with slack): unguided, one branch takes both --max-model-len
 * sequences of the cache, so 8192 holds 3 and 20480 holds 8 of the 10 declared; guided, each of
 * two branches holds one. The joint layout keeps no cache and its declared count stands. */
TEST(an_image_models_reference_count_is_what_its_context_holds) {
    RadGeneratorDecl d = decl_base();
    d.max_refs = 10;
    d.ref_area = 1024 * 1024;
    d.default_cfg = 1.0;
    CHECK_EQ(gen::refs_within(d, 8192), (int64_t)3);
    CHECK_EQ(gen::refs_within(d, 20480), (int64_t)8);
    CHECK_EQ(gen::refs_within(d, 65536), (int64_t)10);
    d.default_cfg = 4.0;
    CHECK_EQ(gen::refs_within(d, 8192), (int64_t)1);
    CHECK_EQ(gen::refs_within(d, 20480), (int64_t)4);
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    CHECK_EQ(gen::refs_within(d, 8192), (int64_t)10);
}

/* A request's passes in order: its conditioning, then denoise steps over both images at once, a
 * preview of each image at the step its partial image falls on (decoded before the next step
 * overwrites the preview latent), then each final image, which ends the ticket and frees the
 * lanes for the next request. Image i carries seed + i. */
TEST(a_request_runs_its_conditioning_its_steps_its_previews_and_its_images_in_order) {
    GenFixture f;
    f.build();
    CHECK_OK(f.start());
    std::string why;
    auto r = f.req(64, 64, 2);
    r->previews = 1;
    r->steps = 4;
    r->seed = 100;
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    std::string kinds;
    std::vector<gen::Image> got;
    for (int i = 0; i < 20 && !t->finished(); ++i) {
        const RadBatch* b = f.drv.next(i);
        REQUIRE(b != nullptr);
        kinds += b->gen == RAD_GEN_PASS_COND ? 'C' : b->gen == RAD_GEN_PASS_DENOISE ? 'S'
                                                   : b->gen == RAD_GEN_PASS_DECODE ? 'D' : '?';
        CHECK_OK(f.drv.done());
        gen::Image im;
        bool to = false;
        while (t->next(&im, 0, &to)) got.push_back(std::move(im));
    }
    CHECK_EQ(kinds, std::string("CSSDDSSDD"));
    REQUIRE_EQ(got.size(), (size_t)4);
    for (int i = 0; i < 2; ++i) {
        CHECK(got[(size_t)i].preview);
        CHECK_EQ(got[(size_t)i].index, i);
        CHECK(!got[(size_t)(2 + i)].preview);
        CHECK_EQ(got[(size_t)(2 + i)].index, i);
        CHECK_EQ(got[(size_t)(2 + i)].seed, (uint64_t)(100 + i));
    }
    CHECK_EQ(t->status(), (int)RAD_OK);
    /* Every lane is free again: a request for all four images is admitted at once. */
    CHECK_OK(f.drv.submit(f.req(64, 64, 4), &why));
    const RadBatch* b = f.drv.next(20);
    CHECK(b != nullptr && b->gen == RAD_GEN_PASS_COND);
    CHECK_EQ(f.drv.running(), (int64_t)1);
    CHECK_EQ(f.drv.queued(), (int64_t)0);
}

/* Admission is in order: a request that cannot get lanes for every image blocks the requests
 * behind it, even one that would fit, so a large request is not starved by small ones. A
 * shutdown answers every ticket, queued or running, with the status that stopped the engine. */
TEST(the_generator_admits_in_order_and_shutdown_answers_every_ticket) {
    GenFixture f;
    f.build();
    CHECK_OK(f.start());
    std::string why;
    auto a = f.req(64, 64, 3), b = f.req(64, 64, 2), c = f.req(64, 64, 1);
    auto ta = a->ticket, tb = b->ticket, tc = c->ticket;
    CHECK_OK(f.drv.submit(std::move(a), &why));
    CHECK_OK(f.drv.submit(std::move(b), &why));
    CHECK_OK(f.drv.submit(std::move(c), &why));
    const RadBatch* p = f.drv.next(0);                /* A's conditioning */
    CHECK(p != nullptr);
    CHECK_EQ(f.drv.running(), (int64_t)1);            /* A holds 3 of 4 lanes */
    CHECK_EQ(f.drv.queued(), (int64_t)2);             /* B needs 2; C, behind it, waits too */
    CHECK_EQ(ta->steps, (int32_t)4);                  /* the default schedule */
    CHECK_EQ(ta->out_tokens, (int64_t)(4 * 4 * 3));   /* 64x64 at scale 16, three images */

    f.drv.shutdown("the engine stopped", RAD_E_UNSUPPORTED);
    for (const auto& t : { ta, tb, tc }) {
        gen::Image im;
        bool to = false;
        CHECK(!t->next(&im, 0, &to));
        CHECK(t->finished());
        CHECK_EQ(t->status(), (int)RAD_E_UNSUPPORTED);
        CHECK_EQ(t->why(), std::string("the engine stopped"));
    }
    CHECK_EQ(f.drv.submit(f.req(64, 64), &why), (int)RAD_E_UNSUPPORTED);
    CHECK(f.drv.next(1) == nullptr);
}

/* A request whose conditioning the KV cache cannot hold with nothing else running is refused as
 * a request this deployment cannot serve (RAD_E_INVAL, which the server answers with a 400): here
 * each guidance branch (4 rows and 1, one 16-token block each) fits the empty 1-block cache, but
 * not both at once. */
TEST(the_generator_refuses_a_request_the_idle_kv_cache_cannot_hold) {
    GenFixture f;
    f.build(/*max_tok=*/2048, /*kv_blocks=*/1);
    CHECK_OK(f.start());
    std::string why;
    auto r = f.req(64, 64);
    r->has_neg = true;
    r->neg.tokens = { 1 };
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    CHECK(f.drv.next(0) == nullptr);
    CHECK(t->finished());
    CHECK_EQ(t->status(), (int)RAD_E_INVAL);
    CHECK(has(t->why(), "the KV cache cannot hold this prompt"));
}

/* A higher `priority` goes ahead of the requests waiting before it, as in the chat scheduler's
 * waiting queue, but never ahead of one already admitted: C, at priority 1, takes the lane B (two
 * images, priority 0) waits behind A for. */
TEST(the_generator_admits_a_higher_priority_ahead_of_the_waiting_ones) {
    GenFixture f;
    f.build();
    CHECK_OK(f.start());
    std::string why;
    CHECK_OK(f.drv.submit(f.req(64, 64, 3), &why));
    CHECK(f.drv.next(0) != nullptr);                  /* A holds 3 of 4 lanes */
    auto b = f.req(64, 64, 2), c = f.req(64, 64, 1);
    c->priority = 1;
    CHECK_OK(f.drv.submit(std::move(b), &why));
    CHECK_OK(f.drv.submit(std::move(c), &why));
    CHECK_OK(f.drv.done());
    CHECK(f.drv.next(1) != nullptr);
    CHECK_EQ(f.drv.running(), (int64_t)2);            /* A and C */
    CHECK_EQ(f.drv.queued(), (int64_t)1);             /* B */
}

/* `max_text_tokens` cuts the prompt after the dropped prefix, as a tokenizer's truncation does,
 * and `pad_positions` gives each padding token its own index in place of position 1. */
TEST(a_long_prompt_is_cut_and_its_padding_sits_at_its_own_positions) {
    for (int own : { 0, 1 }) {
        Program prog;
        prog.generator = decl_base();
        RadGeneratorDecl& d = prog.generator;
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.cond_rows = 64;
        d.pad_multiple = 8;
        d.pad_token = 99;
        d.rope_hw_scale = 1.0;
        d.rope_text_l = 1;
        d.max_text_tokens = 4;
        d.pad_positions = own;
        prog.ctx.max_tok = 2048;
        prog.ctx.max_seqs = 8;
        prog.kv_groups.emplace_back();
        gen::Driver drv;
        REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
        auto r = std::make_unique<gen::Request>();
        r->width = 64;
        r->height = 32;
        r->n = 1;
        r->pos.tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        r->pos.n_drop = 1;
        r->ticket = std::make_shared<gen::Ticket>();
        std::string why;
        REQUIRE_EQ(drv.submit(std::move(r), &why), (int)RAD_OK);
        const RadBatch* b = drv.next(0);
        REQUIRE(b != nullptr);
        REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
        CHECK_EQ(b->gen_b->valid_cu[1], (int32_t)5);      /* the dropped token and four more */
        REQUIRE_EQ(b->n_tok, (int64_t)9);                 /* and four padding */
        CHECK_EQ(b->token_ids[4], (int32_t)5);
        CHECK_EQ(b->token_ids[5], (int32_t)99);
        CHECK_EQ(b->positions[4], (int32_t)4);
        for (int i = 5; i < 9; ++i) CHECK_EQ(b->positions[i], (int32_t)(own ? i : 1));
        CHECK_OK(drv.done());
    }
}

/* `text_rows` refuses a prompt longer than it after the dropped prefix, though `cond_rows` has room
 * for it beside pictures the request does not carry. */
TEST(a_prompt_past_text_rows_is_refused_not_cut) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 64;
    d.text_rows = 4;
    d.rope_hw_scale = 1.0;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    for (int n : { 5, 6 }) {
        auto r = std::make_unique<gen::Request>();
        r->width = 64;
        r->height = 32;
        r->n = 1;
        for (int i = 0; i < n; ++i) r->pos.tokens.push_back(i + 1);
        r->pos.n_drop = 1;
        r->ticket = std::make_shared<gen::Ticket>();
        std::string why;
        const int st = drv.submit(std::move(r), &why);
        CHECK_EQ(st == RAD_OK, n == 5);
        if (n == 6) CHECK(why.find("at most 4") != std::string::npos);
    }
}

/* The joint layout (RAD_GEN_LAYOUT_JOINT_STEP): no KV group; the conditioning's prompt padded to
 * the declared multiple (padding at position 1, valid_cu bounding the prompt), the reference
 * picture's tokens after it with its own l and scaled positions, and stored for every lane of the
 * request. A denoising entry is that conditioning, read from its lane and branch's store rows,
 * then the image, both in the pass order and mode by mode. */
TEST(the_joint_layout_carries_the_conditioning_in_every_step) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 64;
    d.pad_multiple = 8;
    d.pad_token = 99;
    d.rope_hw_scale = 0.5;
    d.rope_text_l = 1;
    d.ref_area = 32 * 32;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto r = std::make_unique<gen::Request>();
    r->width = 64;
    r->height = 32;
    r->n = 2;
    r->pos.tokens = { 1, 2, 3, 4, 5 };
    r->pos.n_drop = 1;
    r->has_neg = true;
    r->neg.tokens = { 1, 6 };
    r->neg.n_drop = 1;
    r->cfg = 3.0f;
    gen::Pixels px;
    px.w = 32;
    px.h = 32;
    px.ch = 4;
    px.bf16.assign(32 * 32 * 4, 0);
    r->refs.push_back(px);
    r->ticket = std::make_shared<gen::Ticket>();
    std::string why;
    REQUIRE_EQ(drv.submit(std::move(r), &why), (int)RAD_OK);

    /* The positive conditioning: 4 text rows padded to 8, then the picture's 2 x 2 tokens. */
    const RadBatch* b = drv.next(0);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
    const RadGenBatch* G = b->gen_b;
    CHECK_EQ(b->n_kv_groups, (int32_t)0);
    CHECK_EQ(b->n_tok, (int64_t)9);                   /* five tokens and four padding */
    CHECK_EQ(G->rows, (int64_t)12);                   /* 8 text rows and 4 picture tokens */
    CHECK_EQ(G->n_pad, (int32_t)4);
    CHECK_EQ(G->branch, (int32_t)0);
    CHECK_EQ(G->valid_cu[1], (int32_t)5);
    CHECK_EQ(b->token_ids[8], (int32_t)99);
    CHECK_EQ(b->positions[8], (int32_t)1);
    CHECK_EQ(G->n_lane, (int64_t)2);
    CHECK_EQ(G->src[0], (int32_t)1);                  /* the prompt row after the drop */
    CHECK_EQ(G->src[8], (int32_t)-1);                 /* the picture's first latent row */
    CHECK_EQ(G->rope_f[3 * 12 + 2], 2.0f);            /* text row 2: l = 2 */
    CHECK_EQ(G->rope_f[3 * 12 + 9], -1.0f);           /* the picture: l = -1 */
    CHECK_EQ(G->rope_f[2 * 12 + 9], 0.5f);            /* its token (0, 1): w = 0.5 */
    CHECK_OK(drv.done());
    b = drv.next(1);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->gen_b->branch, (int32_t)1);
    CHECK_EQ(b->gen_b->rows, (int64_t)12);            /* one token padded to 8, the picture */
    CHECK_OK(drv.done());

    /* A step: four entries (two images, each with its negative), 12 + 8 rows each. */
    b = drv.next(2);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
    G = b->gen_b;
    REQUIRE_EQ(b->n_seq, (int64_t)4);
    CHECK_EQ(b->n_tok, (int64_t)80);
    CHECK_EQ(G->n_img, (int64_t)32);
    CHECK_EQ(b->cu_seqlens[1], (int32_t)20);
    const int32_t lane0 = G->lane_dh[0];
    CHECK_EQ(G->src[0], (int32_t)(2 * lane0 * 64));             /* lane 0's positive row 0 */
    CHECK_EQ(G->src[20], (int32_t)((2 * lane0 + 1) * 64));      /* its negative row 0 */
    CHECK_EQ(G->src[12], (int32_t)-1);                          /* the first image row */
    CHECK_EQ(G->img_rows[0], (int32_t)12);
    CHECK_EQ(G->img_cu[1], (int32_t)8);
    CHECK_EQ(G->mode_cu[1], (int32_t)8);                        /* entry 0: text 0..8 */
    CHECK_EQ(G->mode_cu[2], (int32_t)12);                       /* pictures 8..12 */
    CHECK_EQ(G->mode_cu[3], (int32_t)20);                       /* image to 20 */
    CHECK_EQ(G->n_mode_h[0], (int64_t)32);
    CHECK_EQ(G->n_mode_h[1], (int64_t)16);
    CHECK_EQ(G->n_mode_h[2], (int64_t)32);
    CHECK_EQ(G->mode_rows[32], (int32_t)8);                     /* the first picture row */
    CHECK_EQ(G->mode_ccu[1 * 5 + 1], (int32_t)4);               /* pictures: entry 1 from 4 */
    CHECK_EQ(G->mode_rope_f[4 * 32 + 3 * 16 + 0], -1.0f);       /* the pictures' l plane */
    CHECK_EQ(G->rope_f[1 * 80 + 12 + 4], 0.5f);                 /* image token (1, 0): h = 0.5 */
    CHECK_OK(drv.done());
}

/* A generator that reads its prompt through a second tokenizer (RadGeneratorDecl::aux_tokens):
 * each branch's COND pass carries that branch's ids and {0, n} on the device, and no other pass
 * does; a branch with none, or more than declared, is refused at submission. */
TEST(a_second_tokenizers_ids_ride_in_each_conditioning) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 16;
    d.pad_multiple = 16;
    d.pad_token = 99;
    d.aux_tokens = 1;
    d.aux_max_tokens = 6;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto mk = [](std::vector<int32_t> aux, std::vector<int32_t> neg_aux) {
        auto r = std::make_unique<gen::Request>();
        r->width = 64;
        r->height = 64;
        r->pos.tokens = { 1, 2, 3 };
        r->pos.aux = std::move(aux);
        r->has_neg = true;
        r->neg.tokens = { 5 };
        r->neg.aux = std::move(neg_aux);
        r->cfg = 4.0f;
        r->ticket = std::make_shared<gen::Ticket>();
        return r;
    };
    std::string why;
    CHECK_EQ(drv.submit(mk({ 7, 8 }, {}), &why), (int)RAD_E_INVAL);
    CHECK(has(why, "second tokenizer"));
    CHECK_EQ(drv.submit(mk({ 1, 2, 3, 4, 5, 6, 7 }, { 1 }), &why), (int)RAD_E_INVAL);
    REQUIRE_EQ(drv.submit(mk({ 7, 8, 1 }, { 1 }), &why), (int)RAD_OK);

    const RadBatch* b = drv.next(0);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
    const RadGenBatch* G = b->gen_b;
    REQUIRE_EQ(G->n_aux, (int64_t)3);
    CHECK_EQ(G->aux_ids[0], (int32_t)7);
    CHECK_EQ(G->aux_ids[2], (int32_t)1);
    CHECK_EQ(G->aux_cu[0], (int32_t)0);
    CHECK_EQ(G->aux_cu[1], (int32_t)3);
    CHECK_OK(drv.done());
    b = drv.next(1);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen_b->n_aux, (int64_t)1);
    CHECK_EQ(b->gen_b->aux_ids[0], (int32_t)1);
    CHECK_EQ(b->gen_b->aux_cu[1], (int32_t)1);
    CHECK_OK(drv.done());
    b = drv.next(2);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
    CHECK_EQ(b->gen_b->n_aux, (int64_t)0);
    CHECK(b->gen_b->aux_ids == nullptr);
    CHECK_OK(drv.done());
}

/* A request's conditioning options (RAD_GEN_COND_*) ride in its COND passes and in no other, a
 * request asking for one the generator does not declare is refused at submit, and a generator
 * that declares an option this engine does not know is refused at init. */
TEST(conditioning_options_ride_in_the_cond_passes_the_generator_declared) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 16;
    d.pad_multiple = 16;
    d.pad_token = 99;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    auto mk = [](int32_t opts) {
        auto r = std::make_unique<gen::Request>();
        r->width = 64;
        r->height = 64;
        r->pos.tokens = { 1, 2, 3 };
        r->has_neg = true;
        r->neg.tokens = { 5 };
        r->cfg = 4.0f;
        r->cond_opts = opts;
        r->ticket = std::make_shared<gen::Ticket>();
        return r;
    };
    std::string why;
    {
        gen::Driver drv;
        REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
        CHECK_EQ(drv.submit(mk(RAD_GEN_COND_REBALANCE), &why), (int)RAD_E_INVAL);
        CHECK(has(why, "rebalance"));
    }
    d.cond_opts = RAD_GEN_COND_REBALANCE;
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    REQUIRE_EQ(drv.submit(mk(RAD_GEN_COND_REBALANCE), &why), (int)RAD_OK);
    for (int branch = 0; branch < 2; ++branch) {
        const RadBatch* b = drv.next(branch);
        REQUIRE(b != nullptr);
        REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
        CHECK_EQ(b->gen_b->cond_opts, (int32_t)RAD_GEN_COND_REBALANCE);
        CHECK_OK(drv.done());
    }
    const RadBatch* b = drv.next(2);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
    CHECK_EQ(b->gen_b->cond_opts, (int32_t)0);
    CHECK_OK(drv.done());

    d.cond_opts = 0x80;
    gen::Driver bad;
    int rc = 0;
    const std::string said = stderr_of([&] { rc = bad.init(prog, nullptr, { gen::Driver::RankIO{} }); });
    CHECK_EQ(rc, (int)RAD_E_UNSUPPORTED);
    CHECK(has(said, "conditioning options 0x80"));
}


/* A request with strength below 1 runs its steps over the end of a schedule of steps / strength
 * (ComfyUI's denoise) and its first step starts from its picture (RAD_GEN_F_INIT); a fixed
 * schedule runs its last strength part; a model without RAD_GEN_COND_INIT refuses it. */
TEST(strength_starts_the_image_from_its_picture_partway_down_the_schedule) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 16;
    d.pad_multiple = 16;
    d.pad_token = 99;
    d.cond_opts = RAD_GEN_COND_INPAINT;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    auto mk = [](double strength) {
        auto r = std::make_unique<gen::Request>();
        r->width = 64;
        r->height = 64;
        r->steps = 4;
        r->strength = strength;
        r->pos.tokens = { 1, 2, 3 };
        r->inpaint = true;
        r->inp_src.w = 64;
        r->inp_src.h = 64;
        r->inp_src.bf16.assign((size_t)64 * 64 * 4, 0);
        r->inp_mask.assign(16, 1.0f);
        r->cond_opts = RAD_GEN_COND_INPAINT | RAD_GEN_COND_INIT;
        r->ticket = std::make_shared<gen::Ticket>();
        return r;
    };
    std::string why;
    {
        gen::Driver drv;
        REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
        CHECK_EQ(drv.submit(mk(0.5), &why), (int)RAD_E_INVAL);
    }
    d.cond_opts = RAD_GEN_COND_INPAINT | RAD_GEN_COND_INIT;
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    CHECK_EQ(drv.submit(mk(0.0), &why), (int)RAD_E_INVAL);
    REQUIRE_EQ(drv.submit(mk(0.5), &why), (int)RAD_OK);
    REQUIRE(drv.next(0) != nullptr);
    CHECK_OK(drv.done());
    const float want[] = { 0.5f, 0.375f, 0.25f, 0.125f, 0.0f };
    for (int step = 0; step < 4; ++step) {
        const RadBatch* b = drv.next(1 + step);
        REQUIRE(b != nullptr);
        REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
        CHECK_EQ(b->gen_b->sigma[0], want[step]);
        CHECK_EQ(b->gen_b->sigma_next[0], want[step + 1]);
        CHECK_EQ(b->gen_b->flags[0] & (RAD_GEN_F_FIRST | RAD_GEN_F_INIT),
                 step ? 0 : (int32_t)(RAD_GEN_F_FIRST | RAD_GEN_F_INIT));
        CHECK_OK(drv.done());
    }
}

TEST(guidance_requires_enough_simultaneous_entries_at_submission) {
    for (const int entries : {1, 2}) {
        GenFixture f;
        f.build();
        f.prog.ctx.max_seqs = entries;
        REQUIRE_EQ(f.start(), (int)RAD_OK);
        auto guided = f.req(64, 64);
        guided->has_neg = true;
        guided->neg.tokens = {5, 6};
        std::string why;
        CHECK_EQ(f.drv.submit(std::move(guided), &why),
                 entries == 1 ? (int)RAD_E_INVAL : (int)RAD_OK);
        if (entries == 1) CHECK(has(why, "--max-num-seqs"));
        CHECK_EQ(f.drv.submit(f.req(64, 64), &why), (int)RAD_OK);
        f.drv.shutdown("test finished", RAD_E_STATE);
    }
}

TEST(grounded_joint_edit_stages_two_distinct_references_in_both_branches) {
    Program prog;
    prog.generator = decl_base();
    auto& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.max_tokens = 16;
    d.max_refs = 2;
    d.cond_rows = 2 * d.max_tokens + 8;
    d.ref_area = 64 * 64;
    d.rope_hw_scale = 1.0;
    d.pixel_channels = 3;
    prog.gen_str.tmpl_image = "{image}";
    prog.ctx.max_tok = 128;
    prog.ctx.max_seqs = 2;
    prog.ctx.max_enc_patches = 12;
    prog.encoder.modalities = RAD_MM_IMAGE;
    prog.encoder.patch_dim = 1;

    auto picture = [](int h, int w, uint16_t fill) {
        auto item = std::make_shared<mm::Item>();
        item->n_seg = item->grid_t = 1;
        item->rows_h = h;
        item->rows_w = w;
        item->grid_h = h * 2;
        item->grid_w = w * 2;
        item->seg_rows = h * w;
        item->n_patch = item->grid_h * item->grid_w;
        item->patch_dim = 1;
        item->pixels.assign(item->n_patch, fill);
        item->expand.assign(item->seg_rows, 5);
        item->seg_at = {0};
        return item;
    };
    auto req = std::make_unique<gen::Request>();
    req->width = req->height = 64;
    req->cfg = 2;
    req->steps = 1;
    req->has_neg = true;
    req->ref_log_bias = std::log(2.0f);
    req->pos.tokens = {1, 5, 5, 6, 5, 7, 8, 9};
    req->pos.media = std::make_shared<mm::PromptMedia>();
    req->pos.media->items = {{picture(2, 1, 21), 1}, {picture(1, 1, 42), 4}};
    req->pos.media->layout();
    req->neg = req->pos;
    for (auto [w, h] : {std::pair{32, 64}, std::pair{64, 32}}) {
        gen::Pixels ref;
        ref.w = w; ref.h = h; ref.ch = 3;
        ref.bf16.resize(w * h * 3);
        req->refs.push_back(std::move(ref));
    }
    req->ticket = std::make_shared<gen::Ticket>();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, {gen::Driver::RankIO{}}), RAD_OK);
    std::string why;
    req->pos.tokens.push_back(10);
    auto too_long = std::make_unique<gen::Request>(*req);
    CHECK_EQ(drv.submit(std::move(too_long), &why), RAD_E_INVAL);
    CHECK(has(why, "conditioning token limit"));
    req->pos.tokens.pop_back();
    REQUIRE_EQ(drv.submit(std::move(req), &why), RAD_OK);
    for (int branch = 0; branch < 2; ++branch) {
        const RadBatch* b = drv.next(branch);
        REQUIRE(b && b->gen == RAD_GEN_PASS_COND);
        CHECK_EQ(b->enc_n_seg, 2);
        CHECK_EQ(b->enc_n_patch, 12);
        CHECK_EQ(b->enc_cu[1], 8);
        CHECK_EQ(b->enc_cu[2], 12);
        CHECK_EQ(static_cast<const uint16_t*>(b->enc_pixels)[0], 21);
        CHECK_EQ(static_cast<const uint16_t*>(b->enc_pixels)[8], 42);
        CHECK_EQ(b->gen_b->n_px, 2);
        CHECK_EQ(b->gen_b->px_h[3], 32 * 64);
        CHECK_EQ(b->gen_b->px_cu[1], 8);
        CHECK_EQ(b->gen_b->px_cu[3], 8);
        CHECK_OK(drv.done());
    }
    const RadBatch* b = drv.next(2);
    REQUIRE(b && b->gen == RAD_GEN_PASS_DENOISE);
    REQUIRE_EQ(b->n_seq, 2);
    const auto& g = *b->gen_b;
    for (int i = 0; i < 2; ++i) {
        const int32_t first = g.mode_cu[3 * i + 1];
        const int32_t second = first + 8;
        CHECK_EQ(g.mode_cu[3 * i + 2], second + 8);
        CHECK_EQ(g.rope_f[first], 1.0f);
        CHECK_EQ(g.rope_f[second], 2.0f);
        CHECK_EQ(g.rope_f[b->n_tok + first], 0.0f);
        CHECK_EQ(g.rope_f[2 * b->n_tok + first], 1.0f);
        CHECK_EQ(g.rope_f[b->n_tok + second], 1.0f);
        CHECK_EQ(g.rope_f[2 * b->n_tok + second], 0.0f);
        CHECK_EQ(g.ref_log_bias[i], std::log(2.0f));
    }
    CHECK_OK(drv.done());
}

TEST(registered_outfill_uses_comfyui_flux_schedule_and_zero_reference_timestep) {
    const std::vector<float> eight{1.0f, 0.95672369f, 0.90453076f, 0.84034878f, 0.75951093f,
                                  0.65456682f, 0.51284409f, 0.31090108f, 0.0f};
    const std::vector<float> seven{1.0f, 0.94989479f, 0.88759035f, 0.80814070f, 0.70316905f,
                                  0.55826634f, 0.34492800f, 0.0f};
    auto run = [](int requested_steps, int width, const std::vector<float>& want) {
        Program prog;
        prog.generator = decl_base();
        auto& d = prog.generator;
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.max_refs = 1;
        d.cond_rows = d.max_tokens + 64;
        d.rope_hw_scale = 1.0;
        d.ref_area = 64 * 64;
        d.base_seq = d.max_seq = 256;
        d.shift_terminal = 0.25;
        prog.gen_str.tmpl_image = "{image}";
        prog.ctx.max_tok = 2048;
        prog.ctx.max_seqs = 2;
        gen::Driver drv;
        REQUIRE_EQ(drv.init(prog, nullptr, {gen::Driver::RankIO{}}), RAD_OK);
        auto req = std::make_unique<gen::Request>();
        req->width = width;
        req->height = 64;
        req->steps = requested_steps;
        req->pos.tokens = {1, 2, 3};
        req->pos.n_drop = 1;
        req->outfill = {32, 0, 32, 64};
        gen::Pixels ref;
        ref.w = ref.h = 32;
        ref.ch = 4;
        ref.bf16.resize(32 * 32 * 4);
        req->refs.push_back(std::move(ref));
        req->ticket = std::make_shared<gen::Ticket>();
        auto ticket = req->ticket;
        std::string why;
        for (int invalid_width : {-32, 0}) {
            auto invalid = std::make_unique<gen::Request>(*req);
            invalid->outfill.w = invalid_width;
            CHECK_EQ(drv.submit(std::move(invalid), &why), RAD_E_INVAL);
        }
        /* A rectangle must lie inside the canvas, exactly: every other box is refused. */
        const int32_t big = 0x7fffffff;
        const int32_t boxes[][4] = { {-1, 0, 32, 64}, {32, -1, 32, 64}, {32, 0, 32, 0},
                                     {32, 0, 32, -64}, {32, 1, 32, 64}, {width - 31, 0, 32, 64},
                                     {big, 0, 32, 64}, {32, 0, big, 64}, {32, big, 32, 64},
                                     {32, 0, 32, big}, {width, 0, 32, 64}, {32, 0, width, 64} };
        for (const auto& box : boxes) {
            auto invalid = std::make_unique<gen::Request>(*req);
            invalid->outfill = {box[0], box[1], box[2], box[3]};
            CHECK_EQ(drv.submit(std::move(invalid), &why), RAD_E_INVAL);
        }
        auto boosted = std::make_unique<gen::Request>(*req);
        boosted->ref_log_bias = 1.0f;
        CHECK_EQ(drv.submit(std::move(boosted), &why), RAD_E_INVAL);
        REQUIRE_EQ(drv.submit(std::move(req), &why), RAD_OK);
        const RadBatch* cond = drv.next(0);
        REQUIRE(cond && cond->gen == RAD_GEN_PASS_COND);
        const RadGenBatch& g = *cond->gen_b;
        REQUIRE_EQ(g.rows, 6);
        CHECK_EQ(g.rope_f[2], 1.0f);
        CHECK_EQ(g.rope_f[6 + 2], 0.5f);
        CHECK_EQ(g.rope_f[2 * 6 + 2], 2.0f);
        CHECK_OK(drv.done());
        CHECK_EQ(ticket->steps, (int32_t)want.size() - 1);
        for (size_t i = 0; i + 1 < want.size(); ++i) {
            const RadBatch* step = drv.next((int64_t)i + 1);
            REQUIRE(step && step->gen == RAD_GEN_PASS_DENOISE);
            CHECK_EQ(step->gen_b->ref_log_bias[0], -INFINITY);
            CHECK_NEAR(step->gen_b->mode_sigma[0], want[i], 2e-7);
            CHECK_EQ(step->gen_b->mode_sigma[1], 0.0f);
            CHECK_NEAR(step->gen_b->mode_sigma[2], want[i], 2e-7);
            CHECK_NEAR(step->gen_b->sigma_next[0], want[i + 1], 2e-7);
            CHECK_OK(drv.done());
        }
    };
    run(0, 64, eight);
    run(0, 96, eight);
    run(7, 64, seven);
}

TEST(qwen_edit_plus_relaxes_ref_bound_stages_enc_segs_and_avoids_double_shift) {
    Program prog;
    prog.generator = decl_base();
    auto& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.slot_rows = 1;
    d.max_tokens = 4096;          /* up to 1024x1024 output */
    d.max_refs = 2;
    d.ref_area = 1024 * 1024;
    d.vit_ref_area = 384 * 384;
    d.cond_rows = 8192;
    d.rope_hw_scale = 1.0;
    d.default_steps = 40;
    d.shift = 1.0;
    d.dyn_shift = 1;
    d.shift_exp = 1;
    d.base_shift = 0.5;
    d.max_shift = 0.9;
    d.base_seq = 256;
    d.max_seq = 8192;
    d.shift_terminal = 0.02;
    d.cfg_original = 0;
    d.default_cfg = 4.0;
    d.pixel_channels = 3;
    prog.gen_str.tmpl_text = "P{prompt}";
    prog.gen_str.tmpl_edit = "PE{images}{prompt}";
    prog.gen_str.tmpl_image = "Picture {n}: {image}";
    prog.gen_str.tmpl_image_sep = "";
    prog.gen_str.drop_prefix = "P";
    prog.gen_str.drop_prefix_edit = "PE";
    prog.gen_str.default_negative = " ";
    prog.ctx.max_tok = 16384;
    prog.ctx.max_seqs = 2;
    prog.ctx.max_enc_patches = 32;
    prog.encoder.modalities = RAD_MM_IMAGE;
    prog.encoder.patch_dim = 1;

    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), RAD_OK);

    auto picture = [](int h, int w, uint16_t fill) {
        auto item = std::make_shared<mm::Item>();
        item->n_seg = item->grid_t = 1;
        item->rows_h = h;
        item->rows_w = w;
        item->grid_h = h * 2;
        item->grid_w = w * 2;
        item->seg_rows = h * w;
        item->n_patch = item->grid_h * item->grid_w;
        item->patch_dim = 1;
        item->pixels.assign(item->n_patch, fill);
        item->expand.assign(item->seg_rows, 5);
        item->seg_at = { 0 };
        return item;
    };

    auto req = std::make_unique<gen::Request>();
    req->width = 512;
    req->height = 512;
    req->steps = 4;
    req->pos.tokens = { 1, 2, 5, 5, 5, 5, 5, 5, 3 };
    req->pos.n_drop = 2;
    req->pos.media = std::make_shared<mm::PromptMedia>();
    req->pos.media->items = { { picture(2, 3, 21), 2 } };
    req->pos.media->layout();
    gen::Pixels ref;
    ref.w = 1024;
    ref.h = 1024;                 /* larger than 512x512 output; allowed when vit_ref_area > 0 */
    ref.ch = 3;
    ref.bf16.assign((size_t)(ref.w * ref.h * 3), 0);
    req->refs.push_back(std::move(ref));
    req->ticket = std::make_shared<gen::Ticket>();
    std::string why;
    const int sub_st = drv.submit(std::move(req), &why);
    if (sub_st != RAD_OK) std::fprintf(stderr, "submit failed: %s\n", why.c_str());
    REQUIRE_EQ(sub_st, RAD_OK);

    const RadBatch* cond = drv.next(0);
    REQUIRE(cond && cond->gen == RAD_GEN_PASS_COND);
    REQUIRE(cond->enc_n_seg == 1);
    REQUIRE(cond->enc_seg_h != nullptr);
    REQUIRE(cond->enc_seg_w != nullptr);
    CHECK_EQ(cond->enc_seg_h[0], 4);
    CHECK_EQ(cond->enc_seg_w[0], 6);
    CHECK_OK(drv.done());

    const RadBatch* den = drv.next(1);
    REQUIRE(den && den->gen == RAD_GEN_PASS_DENOISE);
    CHECK(den->enc_seg_h == nullptr);
    CHECK(den->enc_seg_w == nullptr);
    CHECK_EQ(den->enc_max_seg, (int64_t)0);

    /* Verify single-shifted schedule matches diffusers FlowMatchEulerDiscreteScheduler. */
    const std::vector<double> want = diffusers_sigmas(d, 4, 1024);
    CHECK_NEAR(den->gen_b->sigma[0], want[0], 1e-6);
    CHECK_NEAR(den->gen_b->sigma_next[0], want[1], 1e-6);
    CHECK_OK(drv.done());

    /* Verify 1-step schedule with shift_terminal > 0 stays finite (no 0/0 NaN). */
    const std::vector<float> s1 = gen::schedule(d, {}, 1, 64);
    REQUIRE_EQ(s1.size(), (size_t)2);
    CHECK(std::isfinite(s1[0]) && s1[0] == 1.0f);
    CHECK(s1[1] == 0.0f);
}

/* When vit_ref_area > 0 (e.g. qwen-image-edit-plus, store_rows = txt_cap + max_refs * ref_cap),
 * Driver::submit() must refuse prompts exceeding the text slice and single references exceeding
 * ref_tokens_max(d) instead of letting step_cond() call rad_step_fail() and kill gen_loop(). */
TEST(qwen_edit_plus_rejects_oversized_text_and_reference_tokens) {
    Program prog;
    prog.generator = decl_base();
    auto& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.slot_rows = 1;
    d.max_tokens = 4096;
    d.max_refs = 3;
    d.ref_area = 1024 * 1024;
    d.vit_ref_area = 384 * 384;
    const int64_t ref_cap = (d.ref_area + 255) / 256 * 11 / 10 + 64;  /* 4569 */
    const int64_t txt_cap = 1792;
    d.cond_rows = txt_cap + d.max_refs * ref_cap;                     /* 15499 */
    d.pixel_channels = 3;
    prog.gen_str.tmpl_image = "Picture {n}: {image}";
    prog.ctx.max_tok = 16384;
    prog.ctx.max_seqs = 2;

    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), RAD_OK);

    /* 1. Prompt text > txt_cap (1793 > 1792) even though total < cond_rows (15499). */
    {
        auto req = std::make_unique<gen::Request>();
        req->width = 512;
        req->height = 512;
        req->steps = 4;
        req->pos.n_drop = 4;
        req->pos.tokens.assign((size_t)(req->pos.n_drop + txt_cap + 1), 7);
        req->ticket = std::make_shared<gen::Ticket>();
        std::string why;
        CHECK_EQ(drv.submit(std::move(req), &why), RAD_E_INVAL);
    }

    /* 2. Single extreme-aspect reference (12960x96 -> 4860 > 4569 ref tokens). */
    {
        auto req = std::make_unique<gen::Request>();
        req->width = 512;
        req->height = 512;
        req->steps = 4;
        req->pos.tokens = { 1, 2, 3, 4 };
        req->pos.n_drop = 1;
        gen::Pixels ref;
        ref.w = 12960;
        ref.h = 96;
        ref.ch = 3;
        ref.bf16.assign((size_t)(ref.w * ref.h * 3), 0);
        req->refs.push_back(std::move(ref));
        req->ticket = std::make_shared<gen::Ticket>();
        std::string why;
        CHECK_EQ(drv.submit(std::move(req), &why), RAD_E_INVAL);
    }

    /* 3. Prompt at exact txt_cap (1792) with a valid 1024x1024 ref (4096 <= 4569) succeeds. */
    {
        auto req = std::make_unique<gen::Request>();
        req->width = 512;
        req->height = 512;
        req->steps = 4;
        req->pos.n_drop = 4;
        req->pos.tokens.assign((size_t)(req->pos.n_drop + txt_cap), 7);
        gen::Pixels ref;
        ref.w = 1024;
        ref.h = 1024;
        ref.ch = 3;
        ref.bf16.assign((size_t)(ref.w * ref.h * 3), 0);
        req->refs.push_back(std::move(ref));
        req->ticket = std::make_shared<gen::Ticket>();
        std::string why;
        CHECK_EQ(drv.submit(std::move(req), &why), RAD_OK);
    }
}

/* When a flex KV cache temporarily has no fleet room (e.g. while a restore or sibling load is
 * finishing), Driver::admit_locked() must wait for fleet flex growth instead of failing the
 * prompt on an idle engine. Once room opens, the waiting request admits and runs. Without fleet
 * growth pending, an idle shortage still fails immediately with RAD_E_FULL. */
TEST(generator_waits_for_fleet_flex_kv_instead_of_refusing_prompt) {
    GenFixture f;
    f.build(/*max_tok=*/2048, /*kv_blocks=*/4);
    REQUIRE_EQ(f.start(), RAD_OK);

    /* Occupy 3 of 4 blocks, leaving 1 block (16 tokens) free. */
    REQUIRE_EQ(f.kv.add_sequence(999), RAD_OK);
    REQUIRE_EQ(f.kv.ensure(999, 48), RAD_OK);

    f.kv.waiting_for_fleet = true;
    auto r1 = f.req(64, 64);
    r1->pos.tokens.assign(35, 7);   /* 3 blocks > 1 free block, <= 4 total blocks */
    auto t1 = r1->ticket;
    std::string why;
    REQUIRE_EQ(f.drv.submit(std::move(r1), &why), RAD_OK);

    /* Fleet room not yet available: driver waits rather than failing the ticket. */
    CHECK(f.drv.next(0) == nullptr);
    CHECK(!t1->finished());

    /* Fleet flex room opens: next tick admits and starts conditioning. */
    f.kv.free_sequence(999);
    f.kv.waiting_for_fleet = false;
    const RadBatch* b = f.drv.next(1);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->gen, (int)RAD_GEN_PASS_COND);
    CHECK_OK(f.drv.done());
    t1->cancel.store(true, std::memory_order_release);
    CHECK(f.drv.next(2) == nullptr);

    /* Non-flex shortage with nothing running still fails immediately with RAD_E_INVAL. */
    REQUIRE_EQ(f.kv.add_sequence(1000), RAD_OK);
    REQUIRE_EQ(f.kv.ensure(1000, 48), RAD_OK);
    auto r2 = f.req(64, 64);
    r2->pos.tokens.assign(35, 7);
    auto t2 = r2->ticket;
    REQUIRE_EQ(f.drv.submit(std::move(r2), &why), RAD_OK);
    CHECK(f.drv.next(3) == nullptr);
    CHECK(t2->finished());
    CHECK_EQ(t2->status(), (int)RAD_E_INVAL);
    f.kv.free_sequence(1000);
}

/* Audit 53 (2cd21c5b): Driver::submit() must validate Pixels dimensions and bf16 buffer lengths
 * even when grounded_joint_ is false (preventing heap OOB memcpy during staging). */
TEST(submit_rejects_invalid_pixels_and_short_bf16_when_not_grounded_joint) {
    GenFixture f;
    f.build();
    REQUIRE_EQ(f.start(), RAD_OK);
    std::string why;

    /* Invalid ref with w <= 0 */
    {
        auto r = f.req(64, 64);
        gen::Pixels bad;
        bad.w = 0; bad.h = 64; bad.ch = 3;
        r->refs.push_back(std::move(bad));
        CHECK(f.drv.submit(std::move(r), &why) != RAD_OK);
    }
    /* Ref with truncated bf16 buffer (< w * h * ch) */
    {
        auto r = f.req(64, 64);
        gen::Pixels short_buf;
        short_buf.w = 32; short_buf.h = 32; short_buf.ch = 3;
        short_buf.bf16.assign(16, 0);
        r->refs.push_back(std::move(short_buf));
        CHECK(f.drv.submit(std::move(r), &why) != RAD_OK);
    }
    /* Non-finite ref_log_bias or guidance_scale must also be refused */
    {
        auto r = f.req(64, 64);
        r->ref_log_bias = std::numeric_limits<float>::infinity();
        CHECK(f.drv.submit(std::move(r), &why) != RAD_OK);
    }
}


/* ================================================================== Ideogram 4.6 */
namespace {

/* The standard normal's quantile by bisection on 0.5 erfc(-x / sqrt 2): slow, independent of
 * gen::ndtri, exact to double rounding. */
double ndtri_bisect(double p) {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    double lo = -40.0, hi = 40.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (0.5 * std::erfc(-mid / std::sqrt(2.0)) < p ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

/* Ideogram46Pipeline's _logit_normal_sigmas at _resolution_aware_mu, then the closing 0. */
std::vector<double> ideogram_sigmas(int n, int64_t px) {
    const double mu = 1.25 + 0.25 * std::log((double)px / (512.0 * 512.0));
    const double t_min = 1.0 / (1.0 + std::exp(0.5 * 18.0));
    const double t_max = 1.0 / (1.0 + std::exp(0.5 * -15.0));
    std::vector<double> s;
    for (int k = 0; k < n; ++k) {
        const double y = mu + 2.25 * ndtri_bisect((double)(n - k) / (double)n);
        double t = 1.0 - 1.0 / (1.0 + std::exp(-y));
        t = std::min(std::max(t, t_min), t_max);
        s.push_back((double)(float)(1.0 - t));
    }
    s.push_back(0.0);
    return s;
}

RadGeneratorDecl ideogram_decl() {
    RadGeneratorDecl d = decl_base();
    d.default_steps = 12;
    d.ln_mu = 1.25;
    d.ln_std = 2.25;
    d.ln_alpha = 0.25;
    d.ln_base_px = 512 * 512;
    d.ln_logsnr_min = -15.0;
    d.ln_logsnr_max = 18.0;
    return d;
}

}  /* namespace */

/* The quantile the logit-normal schedule reads, against bisection, tails included. */
TEST(ndtri_is_the_standard_normal_quantile) {
    for (double p : { 1e-12, 1e-6, 0.001, 0.02425, 0.1, 0.25, 0.5, 0.6, 0.9, 0.97575, 0.999 })
        CHECK_NEAR(gen::ndtri(p), ndtri_bisect(p), 1e-9 * std::max(1.0, std::fabs(ndtri_bisect(p))));
    /* Near 1 the quantile is its mirror's (the bisection's 0.5 erfc rounds there). */
    CHECK_NEAR(gen::ndtri(1.0 - 1e-9), -gen::ndtri(1e-9), 1e-6);
    CHECK(std::isinf(gen::ndtri(1.0)) && gen::ndtri(1.0) > 0);
    CHECK(std::isinf(gen::ndtri(0.0)) && gen::ndtri(0.0) < 0);
}

/* The logit-normal schedule: the pipeline's sigmas, f32, at the image's area (its mean moves with
 * log(pixels / 512^2)), first clamped at log-SNR 18, closing 0, no shift applied after. */
TEST(the_logit_normal_schedule_is_ideograms) {
    const RadGeneratorDecl d = ideogram_decl();
    for (int n : { 1, 4, 12, 30 })
        for (int64_t tokens : { (int64_t)1024, (int64_t)4096, (int64_t)16384 }) {
            const std::vector<float> s = gen::schedule(d, {}, n, tokens);
            CHECK(close_to(s, ideogram_sigmas(n, tokens * 256), 1e-7));
            CHECK_EQ(s.back(), 0.0f);
            CHECK_NEAR(s[0], 1.0 - 1.0 / (1.0 + std::exp(9.0)), 1e-7);
            for (size_t i = 1; i < s.size(); ++i) CHECK(s[i] <= s[i - 1]);
        }
    /* A larger image keeps more noise mid-schedule. */
    CHECK(gen::schedule(d, {}, 12, 16384)[6] > gen::schedule(d, {}, 12, 1024)[6]);
    CHECK_EQ(gen::schedule(d, {}, 0, 4096).size(), (size_t)13);
}

/* Qwen-VL positions on the joint layout: text row i at (i, i, i), a reference picture's grid from
 * the end of the text (its tokens 32 px, so a 64 x 64 picture is 2 x 2), the image at 65536 +
 * (0, r, c). */
TEST(the_joint_layout_places_qwen_positions) {
    Program prog;
    prog.generator = decl_base();
    RadGeneratorDecl& d = prog.generator;
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.cond_rows = 64;
    d.size_multiple = 16;
    d.ref_area = 64 * 64;
    d.ref_latent_scale = 32;
    d.rope_scheme = RAD_GEN_ROPE_QWEN;
    d.rope_img_offset = 65536;
    prog.ctx.max_tok = 2048;
    prog.ctx.max_seqs = 8;
    prog.kv_groups.emplace_back();
    gen::Driver drv;
    REQUIRE_EQ(drv.init(prog, nullptr, { gen::Driver::RankIO{} }), (int)RAD_OK);
    auto r = std::make_unique<gen::Request>();
    r->width = 64;
    r->height = 32;
    r->n = 1;
    r->pos.tokens = { 1, 2, 3, 4, 5 };
    r->pos.n_drop = 1;
    gen::Pixels px;
    px.w = 64;
    px.h = 64;
    px.ch = 4;
    px.bf16.assign(64 * 64 * 4, 0);
    r->refs.push_back(px);
    r->ticket = std::make_shared<gen::Ticket>();
    std::string why;
    REQUIRE_EQ(drv.submit(std::move(r), &why), (int)RAD_OK);

    const RadBatch* b = drv.next(0);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_COND);
    const RadGenBatch* G = b->gen_b;
    REQUIRE_EQ(G->rows, (int64_t)8);                  /* 4 text rows, 2 x 2 picture tokens */
    CHECK_EQ(G->px_cu[1], (int32_t)16);               /* the encoder still sees 16 px tokens */
    for (int i = 0; i < 4; ++i)
        for (int p = 0; p < 3; ++p) CHECK_EQ(G->rope_f[p * 8 + i], (float)i);
    for (int k = 0; k < 4; ++k) {
        CHECK_EQ(G->rope_f[0 * 8 + 4 + k], 4.0f);
        CHECK_EQ(G->rope_f[1 * 8 + 4 + k], 4.0f + (float)(k / 2));
        CHECK_EQ(G->rope_f[2 * 8 + 4 + k], 4.0f + (float)(k % 2));
        CHECK_EQ(G->rope_f[3 * 8 + 4 + k], 0.0f);
    }
    CHECK_OK(drv.done());

    b = drv.next(1);
    REQUIRE(b != nullptr);
    REQUIRE_EQ(b->gen, (int32_t)RAD_GEN_PASS_DENOISE);
    G = b->gen_b;
    REQUIRE_EQ(b->n_tok, (int64_t)16);                /* 8 conditioning rows, a 2 x 4 image */
    CHECK_EQ(G->n_img, (int64_t)8);
    for (int k = 0; k < 8; ++k) {
        CHECK_EQ(G->rope_f[0 * 16 + 8 + k], 65536.0f);
        CHECK_EQ(G->rope_f[1 * 16 + 8 + k], 65536.0f + (float)(k / 4));
        CHECK_EQ(G->rope_f[2 * 16 + 8 + k], 65536.0f + (float)(k % 4));
    }
    CHECK_EQ(G->rope_f[1 * 16 + 4 + 3], 5.0f);        /* the picture's (1, 1) token */
    CHECK_OK(drv.done());
}

RAD_TEST_MAIN()
