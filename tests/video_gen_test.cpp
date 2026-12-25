/* video_gen_test.cpp -- the video generator's pass driver (core/gen/video_driver.h) and the
 * request shape and schedule it shares with the server (core/gen/video.h). The plugin's side of
 * each pass is played by the test: it writes the decode passes' outputs where the driver reads
 * them back, and a fake rad_arch_video_positions lays the rows out.
 */
#include "sched_fakes.h"

using namespace sched_fake;

#include "gen/video_driver.h"
#include "rad_plugin.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace rad;

namespace {

/* Two frames a chunk and one more at the end, a latent frame a chunk and one more, two latent
 * frames a decode; 32-pixel sides to 64 x 64; 40 soundtrack latents a second at 800 Hz. */
RadVideoGenDecl decl_small() {
    RadVideoGenDecl d{};
    d.max_text = 8;
    d.fps_num = 4;
    d.fps_den = 1;
    d.frames_per_chunk = 2;
    d.frames_tail = 1;
    d.latents_per_chunk = 1;
    d.latents_tail = 1;
    d.dec_latents = 2;
    d.min_chunks = 1;
    d.max_chunks = 3;
    d.latent_scale = 16;
    d.latent_channels = 4;
    d.patch = 2;
    d.size_multiple = 32;
    d.min_side = 32;
    d.max_area = 64 * 64;
    d.max_aspect = 2;
    d.default_width = 64;
    d.default_height = 32;
    d.default_chunks = 1;
    d.sample_rate = 800;
    d.audio_rate = 40;
    d.audio_channels = 2;
    d.audio_latent_channels = 4;
    d.default_steps = 3;
    d.max_steps = 5;
    d.shift_video = 12.0;
    d.shift_audio = 3.0;
    d.max_lanes = 2;
    d.frames_out = 1;
    d.audio_out = 2;
    return d;
}

/* The soundtrack's rows a latent in fake_positions' layout: the declaration's audio_streams, or its
 * two channels. */
int g_audio_streams = 2;

/* The packed layout's rows, each position the row's index; a decode pass, ten rows a frame. */
int64_t fake_positions(int which, const RadVideoGeom* g, float* pos, int64_t cap) {
    const int64_t rows = g->n_text + g_audio_streams * (int64_t)g->n_audio +
                         (int64_t)g->lat_frames * (g->lat_h / 2) * (g->lat_w / 2);
    if (which == RAD_VPOS_DECODE) return 10 * (int64_t)g->frames;
    if (pos) {
        if (cap < rows) return RAD_E_INVAL;
        for (int64_t c = 0; c < 3; ++c)
            for (int64_t i = 0; i < rows; ++i) pos[c * rows + i] = (float)(c * 1000 + i);
    }
    return rows;
}

/* A reference pack for this fake's layout: [text | 2 rows a keyframe | 4 a reference | the
 * soundtrack | the video], its modulation groups the segments themselves, each its own cell, and
 * the positions 1000 c + i in channel c. Not the real arithmetic: the shape the driver stages. */
int64_t fake_pack(const RadVideoGeom* g, const int32_t* ref_tab, int32_t* seg, int32_t* n_seg,
                  int32_t* mod, int32_t* n_mod, float* pos, int64_t cap_pos) {
    const int32_t nr = ref_tab[0], nk = ref_tab[1];
    const int64_t audio = 2 * (int64_t)g->n_audio;
    const int64_t video = (int64_t)g->lat_frames * (g->lat_h / 2) * (g->lat_w / 2);
    const int64_t rows = g->n_text + 2 * (int64_t)nk + 4 * (int64_t)nr + audio + video;
    const int32_t ns = nk + nr + 4;
    std::vector<int32_t> b = { 0 };
    int64_t cur = g->n_text;
    for (int32_t k = 0; k < nk; ++k, cur += 2) b.push_back((int32_t)cur);
    for (int32_t r = 0; r < nr; ++r, cur += 4) b.push_back((int32_t)cur);
    b.push_back((int32_t)cur);
    b.push_back((int32_t)(cur + audio));
    b.push_back((int32_t)rows);
    if (seg && *n_seg < ns) return RAD_E_INVAL;
    if (seg) std::copy(b.begin(), b.end(), seg);
    if (n_seg) *n_seg = ns;
    const int32_t nm = 2 * ns - 1;
    if (mod && *n_mod < nm) return RAD_E_INVAL;
    if (mod) {
        std::copy(b.begin(), b.end(), mod);
        for (int32_t k = 0; k + 1 < ns; ++k) mod[ns + k] = k;
    }
    if (n_mod) *n_mod = nm;
    if (pos) {
        if (cap_pos < 3 * rows) return RAD_E_INVAL;
        for (int64_t c = 0; c < 3; ++c)
            for (int64_t i = 0; i < rows; ++i) pos[c * rows + i] = (float)(c * 1000 + i);
    }
    return rows;
}

/* The real encoders' geometry where the driver reads it: a video of T frames pads to whole
 * 17-frame clips (entry 23) of 5 latents less 3 (entry 24), a picture stays one frame; a
 * soundtrack pads to whole 800-sample hops (entry 0) of a latent each (entry 12). */
int64_t fake_encode_geom(int32_t kind, const int64_t* in, int32_t* gd, int64_t cap) {
    const int64_t need = kind == RAD_GEN_PASS_AENCODE ? 13 : 25;
    if (!gd) return need;
    if (cap < need) return RAD_E_INVAL;
    for (int64_t i = 0; i < need; ++i) gd[i] = 0;
    if (kind == RAD_GEN_PASS_AENCODE) {
        const int64_t lat = (in[0] + 799) / 800;
        gd[0] = (int32_t)(lat * 800);
        gd[12] = (int32_t)lat;
    } else {
        const int64_t clips = (in[0] + 16) / 17;
        gd[22] = (int32_t)clips;
        gd[23] = in[0] == 1 ? 1 : (int32_t)(clips * 17);
        gd[24] = in[0] == 1 ? 1 : (int32_t)(clips * 5 - 3);
    }
    return need;
}

char kind_of(int gen) {
    switch (gen) {
    case RAD_GEN_PASS_VCOND:    return 'C';
    case RAD_GEN_PASS_VSTEP:    return 'S';
    case RAD_GEN_PASS_ADECODE:  return 'A';
    case RAD_GEN_PASS_VDECODE:  return 'D';
    case RAD_GEN_PASS_VUPSCALE: return 'U';
    case RAD_GEN_PASS_VENCODE:  return 'E';
    case RAD_GEN_PASS_AENCODE:  return 'g';
    default:                    return '?';
    }
}

struct VideoFixture {
    Program prog;
    gen::VideoDriver drv;
    void build() {
        prog.video_gen = decl_small();
        prog.vgen_str.name = "test";
        prog.vgen_str.tmpl = "{prompt}";
        prog.ctx.max_tok = 256;
        prog.ctx.max_seqs = 1;
    }
    void build_upscale(double max_f = 4.0, int32_t refine = 1) {
        build();
        prog.video_gen.upscale_max = max_f;
        prog.video_gen.upscale_refine = refine;
    }
    void disable_audio() {
        auto& d = prog.video_gen;
        d.sample_rate = d.audio_rate = d.audio_channels = d.audio_latent_channels = 0;
        d.audio_out = RAD_NULL_HANDLE;
        d.shift_audio = 0;
    }
    int start() { return drv.init(prog, fake_positions, { gen::VideoDriver::RankIO{} }); }
    /* With the reference conditioning of a container with the video VAE's encoder, and the audio
     * VAE's too when `audio`. */
    int start_refs(bool audio = true, int ranks = 1) {
        RadVideoGenDecl& d = prog.video_gen;
        d.max_ref_images = 9;
        d.max_ref_videos = 3;
        d.max_ref_audios = audio ? 3 : 0;
        d.max_enc_frames = 289;
        d.max_enc_side = 256;
        d.max_enc_samples = audio ? 500000 : 0;
        d.enc_ratio = 16;
        d.max_mod_cells = 8;
        return drv.init(prog, fake_positions,
                        std::vector<gen::VideoDriver::RankIO>((size_t)ranks), fake_pack,
                        fake_encode_geom);
    }
    std::unique_ptr<gen::VideoRequest> req(int32_t chunks = 2, int32_t steps = 0) {
        auto r = std::make_unique<gen::VideoRequest>();
        r->tokens = { 1, 2, 3 };
        r->width = 64;
        r->height = 32;
        r->chunks = chunks;
        r->steps = steps;
        r->seed = 7;
        r->ticket = std::make_shared<gen::VideoTicket>();
        return r;
    }
    std::unique_ptr<gen::VideoRequest> req_up(int32_t chunks = 1, int32_t steps = 4,
                                              double factor = 2.0, int32_t side = 64) {
        auto r = req(chunks, steps);
        r->width = r->height = side;
        r->upscale = factor;
        return r;
    }
    void submit_refused(std::unique_ptr<gen::VideoRequest> r, const char* what) {
        std::string why;
        CHECK_EQ(drv.submit(std::move(r), &why), (int)RAD_E_INVAL);
        CHECK(has(why, what));
    }
    /* The plugin's answer to a decode pass: each byte or sample its index plus `base`. */
    void answer(int base) {
        for (const gen::IPassDriver::Readback& rb : drv.readbacks()) {
            if (rb.buf == prog.video_gen.frames_out) {
                uint8_t* x = static_cast<uint8_t*>(rb.host);
                for (int64_t i = 0; i < rb.bytes; ++i) x[i] = (uint8_t)(base + i);
            } else {
                float* x = static_cast<float*>(rb.host);
                for (int64_t i = 0; i < rb.bytes / 4; ++i) x[i] = (float)(base + i);
            }
        }
    }
    template <class Fn>
    std::string run_passes(int limit, Fn&& fn, int base_mult = 0) {
        std::string kinds;
        for (int i = 0; i < limit; ++i) {
            const RadBatch* b = drv.next(i);
            if (!b) break;
            kinds += kind_of(b->gen);
            fn(i, b);
            answer(base_mult * i);
            CHECK_OK(drv.done());
        }
        return kinds;
    }
};

}  /* namespace */

/* A request's shape: frames and latent frames from its chunks, the soundtrack's latents its length
 * at the soundtrack's rate (ties to even), the rows of a step. */
TEST(a_request_shape_follows_the_declaration) {
    const RadVideoGenDecl d = decl_small();
    const gen::VideoShape s = gen::video_shape(d, 64, 32, 2);
    CHECK_EQ(s.frames, 5);                 /* 2 * 2 + 1 */
    CHECK_EQ(s.lat_frames, 3);             /* 1 * 2 + 1 */
    CHECK_EQ(s.lat_h, 2);
    CHECK_EQ(s.lat_w, 4);
    CHECK_EQ(s.n_audio, 50);               /* 5 frames at 4 a second, 40 latents a second */
    CHECK_EQ(s.video_rows, (int64_t)3 * 1 * 2);
    CHECK_EQ(s.audio_rows, (int64_t)100);
    /* MiniMax-H3's: 124 frames are 206.67 soundtrack latents, which round to 207. */
    RadVideoGenDecl h = d;
    h.fps_num = 24;
    h.frames_per_chunk = 17;
    h.frames_tail = 5;
    h.latents_per_chunk = 5;
    h.latents_tail = 2;
    const gen::VideoShape hs = gen::video_shape(h, 1344, 768, 7);
    CHECK_EQ(hs.frames, 124);
    CHECK_EQ(hs.lat_frames, 37);
    CHECK_EQ(hs.n_audio, 207);
    CHECK_EQ(hs.video_rows, (int64_t)37 * 24 * 42);
}

/* The schedule: `steps` grid points from sigma 1 to 0, each shifted, one evaluation fewer; the
 * video's and the soundtrack's shifts give two schedules of the same length. */
TEST(the_schedule_counts_grid_points_and_shifts_each_modality) {
    const RadVideoGenDecl d = decl_small();
    const gen::VideoSchedule s = gen::video_schedule(d, 50);
    REQUIRE_EQ(s.sig_v.size(), (size_t)50);
    REQUIRE_EQ(s.sig_a.size(), (size_t)50);
    CHECK_EQ(s.steps, 49);
    CHECK_EQ(s.sig_v.front(), 1.0f);
    CHECK_EQ(s.sig_v.back(), 0.0f);
    CHECK_EQ(s.sig_a.back(), 0.0f);
    for (size_t i = 1; i < s.sig_v.size(); ++i) {
        CHECK(s.sig_v[i] < s.sig_v[i - 1]);
        CHECK(s.sig_a[i] < s.sig_a[i - 1]);
    }
    /* A grid point past the middle is linspace's from the end: 1 - 30/49 there. */
    const double b = 1.0 - 30.0 / 49.0;
    CHECK(std::fabs(s.sig_v[30] - 12.0 * b / (1.0 + 11.0 * b)) < 1e-6);
    CHECK(std::fabs(s.sig_a[30] - 3.0 * b / (1.0 + 2.0 * b)) < 1e-6);
    CHECK_EQ(gen::video_schedule(d, 2).steps, 1);
}

/* A request's shift re-shapes ONLY the stream it names; the stream it leaves at 0 keeps the
 * declaration's trained shift (decl_small is video 12, audio 3). */
TEST(a_request_shift_overrides_the_declaration_per_stream) {
    const RadVideoGenDecl d = decl_small();
    const gen::VideoSchedule base = gen::video_schedule(d, 50);
    const gen::VideoSchedule s = gen::video_schedule(d, 50, 0, false, 6.0, 0.0);   /* video -> 6, audio keep 3 */
    REQUIRE_EQ(s.sig_v.size(), base.sig_v.size());
    REQUIRE_EQ(s.sig_a.size(), base.sig_a.size());
    const double b = 1.0 - 30.0 / 49.0;
    CHECK(std::fabs(s.sig_v[30] - 6.0 * b / (1.0 + 5.0 * b)) < 1e-6);    /* re-shifted by 6 */
    CHECK(std::fabs(s.sig_a[30] - 3.0 * b / (1.0 + 2.0 * b)) < 1e-6);    /* still the decl's 3 */
    CHECK(s.sig_v[30] != base.sig_v[30]);                                /* video actually moved */
    CHECK(std::fabs(s.sig_a[30] - base.sig_a[30]) < 1e-9);               /* audio untouched */
}

/* A trained schedule (a distilled checkpoint's): its rungs in f32, each modality's shift applied
 * as the reference's tensor arithmetic does (f32 throughout), then the terminal 0; one evaluation a
 * rung, and no other step count. */
TEST(a_trained_schedule_shifts_its_rungs_and_fixes_the_step_count) {
    static const double kRungs[] = { 0.999, 0.874, 0.749, 0.624, 0.5, 0.375, 0.25, 0.125 };
    RadVideoGenDecl d = decl_small();
    d.shift_video = 10.0;
    d.n_rungs = 8;
    d.rungs = kRungs;
    d.default_steps = d.max_steps = 9;
    const gen::VideoSchedule s = gen::video_schedule(d, 9);
    REQUIRE_EQ(s.sig_v.size(), (size_t)9);
    REQUIRE_EQ(s.sig_a.size(), (size_t)9);
    CHECK_EQ(s.steps, 8);
    CHECK_EQ(s.sig_v.back(), 0.0f);
    CHECK_EQ(s.sig_a.back(), 0.0f);
    for (int i = 0; i < 8; ++i) {
        const float b = (float)kRungs[i];
        CHECK_EQ(s.sig_v[(size_t)i], (10.0f * b) / (1.0f + 9.0f * b));
        CHECK_EQ(s.sig_a[(size_t)i], (3.0f * b) / (1.0f + 2.0f * b));
    }
    CHECK_EQ(gen::video_schedule(d, 8).steps, 0);
    CHECK_EQ(gen::video_schedule(d, 50).steps, 0);

    VideoFixture f;
    f.build();
    f.prog.video_gen = d;
    f.prog.video_gen.rungs = nullptr;
    f.prog.vgen_str.rungs.assign(kRungs, kRungs + 8);
    CHECK_OK(f.start());
    f.submit_refused(f.req(1, 5), "num_inference_steps must be 9");
    std::string why;
    CHECK_OK(f.drv.submit(f.req(1, 0), &why));
}

/* One request's passes: its prompt with the whole schedule, a step per evaluation (the first
 * naming itself the first, each with its two timesteps and sigmas and the packed rows' positions),
 * the soundtrack, then the chunks in order, the last one longer. The ticket carries the steps,
 * the soundtrack and the frames, in that order, then the end. */
TEST(a_request_runs_prompt_steps_soundtrack_and_chunks_in_order) {
    VideoFixture f;
    f.build();
    CHECK_OK(f.start());
    std::string why;
    auto r = f.req(2);
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    CHECK_EQ(t->frames.load(), 5);
    CHECK_EQ(t->steps.load(), 2);
    std::vector<int32_t> frames_out;
    const std::string kinds = f.run_passes(20, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        REQUIRE(V != nullptr);
        CHECK_EQ(V->geom.n_text, 3);
        CHECK_EQ(V->geom.frames, 5);
        if (b->gen == RAD_GEN_PASS_VCOND) {
            CHECK_EQ(b->n_tok, (int64_t)3);
            CHECK_EQ(V->n_steps, 2);
        } else if (b->gen == RAD_GEN_PASS_VSTEP) {
            CHECK_EQ(b->n_tok, (int64_t)(3 + 100 + 6));
        } else if (b->gen == RAD_GEN_PASS_VDECODE) {
            CHECK_EQ(b->n_tok, (int64_t)50);
            frames_out.push_back(V->n_frames_out);
        }
    }, 10);
    CHECK_EQ(kinds, std::string("CSSADD"));
    CHECK(frames_out == std::vector<int32_t>({ 2, 3 }));
    std::string ev;
    gen::VideoEvent e;
    bool to = false;
    int32_t next_frame = 0;
    while (t->next(&e, 0, &to)) {
        ev += e.kind == gen::VideoEvent::STEP ? 's' : e.kind == gen::VideoEvent::AUDIO ? 'a' : 'f';
        if (e.kind == gen::VideoEvent::AUDIO) {
            CHECK_EQ(e.samples.size(), (size_t)(50 * 20 * 2));
        }
        if (e.kind == gen::VideoEvent::FRAMES) {
            CHECK_EQ(e.first, next_frame);
            CHECK_EQ(e.rgb.size(), (size_t)e.n * 64 * 32 * 3);
            next_frame += e.n;
        }
    }
    CHECK_EQ(ev, std::string("ssaff"));
    CHECK_EQ(next_frame, 5);
    CHECK_EQ(t->status(), (int)RAD_OK);
}

TEST(a_video_only_request_finishes_without_an_audio_pass) {
    VideoFixture f;
    f.build();
    f.disable_audio();
    f.prog.video_gen.guidance = 1;
    f.prog.video_gen.guidance_default[0] = 1.0;
    REQUIRE_EQ(f.start(), RAD_OK);

    auto r = f.req();
    auto ticket = r->ticket;
    std::string why;
    REQUIRE_EQ(f.drv.submit(std::move(r), &why), RAD_OK);
    CHECK_EQ(ticket->channels, 0);
    CHECK_EQ(ticket->sample_rate, 0);

    const std::string passes = f.run_passes(10, [&](int, const RadBatch* b) {
        CHECK_EQ(b->vgen_b->geom.n_audio, 0);
    }, 1);
    CHECK_EQ(passes, std::string("CSSDD"));
    CHECK_EQ(ticket->status(), RAD_OK);

    gen::VideoEvent e;
    bool timeout = false;
    int frames = 0;
    while (ticket->next(&e, 0, &timeout)) {
        CHECK(e.kind != gen::VideoEvent::AUDIO);
        if (e.kind == gen::VideoEvent::FRAMES) frames += e.n;
    }
    CHECK_EQ(frames, 5);
}

/* A second request is conditioned while the first waits for its first step, and denoised once the
 * first has finished: requests are denoised one after another. */
TEST(a_second_request_is_conditioned_early_and_denoised_after_the_first) {
    VideoFixture f;
    f.build();
    CHECK_OK(f.start());
    std::string why;
    CHECK_OK(f.drv.submit(f.req(1, 2), &why));
    CHECK_OK(f.drv.submit(f.req(1, 2), &why));
    CHECK_EQ(f.run_passes(20, [](int, const RadBatch*) {}), std::string("CCSADSAD"));
}

/* Latent upscaling's small size: each side over the factor, rounded half up to the size multiple,
 * at least one multiple and at most the side. */
TEST(the_small_size_is_each_side_over_the_factor_at_the_multiple) {
    const RadVideoGenDecl d = decl_small();
    struct Case { int32_t w, h; double f; int32_t ew, eh; };
    const Case cases[] = {
        { 1344, 768, 2.0, 672, 384 },
        { 1344, 768, 4.0, 352, 192 },  /* 336 is 10.5 multiples, rounded up */
        { 1280, 768, 4.0, 320, 192 },
        { 64,   32,  4.0, 32,  32  },  /* never below one multiple */
        { 64,   64,  1.2, 64,  64  },  /* 1.67 multiples round back to the side */
    };
    for (const Case& c : cases) {
        int32_t w = 0, h = 0;
        gen::video_small_size(d, c.w, c.h, c.f, &w, &h);
        CHECK_EQ(w, c.ew);
        CHECK_EQ(h, c.eh);
    }
}

/* An upscaled request: its first evaluations at the small size, the last of them stepping to the
 * clean estimate, then the upscale pass with both geometries, the factor and the first full-size
 * step's sigmas, then the full-size steps and the decodes at the full size. */
TEST(an_upscaled_request_runs_small_steps_then_the_upscale_then_full_steps) {
    VideoFixture f;
    f.build_upscale();
    CHECK_OK(f.start());
    const gen::VideoSchedule sc = gen::video_schedule(f.prog.video_gen, 4);
    REQUIRE_EQ(sc.steps, 3);
    std::string why;
    auto r = f.req_up();
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    CHECK_EQ(t->small_width.load(), 32);
    CHECK_EQ(t->small_height.load(), 32);
    CHECK_EQ(t->refine.load(), 1);
    CHECK_EQ(t->steps.load(), 3);
    /* 3 frames: 2 latent frames, 30 soundtrack latents a channel. Small: 1 x 1 patches a frame;
     * full: 2 x 2. */
    const int64_t small_rows = 3 + 60 + 2 * 1, full_rows = 3 + 60 + 2 * 4;
    int steps_seen = 0;
    const std::string kinds = f.run_passes(20, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        REQUIRE(V != nullptr);
        if (b->gen == RAD_GEN_PASS_VSTEP) {
            const bool small = steps_seen < 2;
            CHECK_EQ(b->n_tok, small ? small_rows : full_rows);
            CHECK_EQ(V->geom.lat_h, small ? 2 : 4);
            CHECK_EQ(V->geom.lat_w, small ? 2 : 4);
            CHECK_EQ(V->geom_d[RAD_VGEOM_LAT_H], small ? 2 : 4);
            CHECK_EQ(V->seg_cu[3], (int32_t)(small ? small_rows : full_rows));
            CHECK_EQ(V->sched[1], sc.sig_v[(size_t)steps_seen]);
            /* The last small step lands on the clean estimate. */
            CHECK_EQ(V->sched[2], steps_seen == 1 ? 0.0f : sc.sig_v[(size_t)steps_seen + 1]);
            CHECK_EQ(V->sched[5], steps_seen == 1 ? 0.0f : sc.sig_a[(size_t)steps_seen + 1]);
            ++steps_seen;
        } else if (b->gen == RAD_GEN_PASS_VUPSCALE) {
            CHECK_EQ(b->n_tok, (int64_t)0);
            CHECK_EQ(V->geom.lat_h, 4);
            CHECK_EQ(V->geom_from.lat_h, 2);
            CHECK_EQ(V->geom_from.lat_w, 2);
            CHECK_EQ(V->upscale[0], 2.0f);
            CHECK_EQ(V->sched[1], sc.sig_v[2]);
            CHECK_EQ(V->sched[4], sc.sig_a[2]);
            const int32_t* g = V->geom_d;
            CHECK(std::vector<int32_t>(g + RAD_VGEOM_UP_SRC, g + RAD_VGEOM_UP_SRC + 14) ==
                  std::vector<int32_t>({ 2, 2, 2, 4, 4, 2, 4, 4, 2, 1, 1, 2, 2, 2 }));
        } else if (b->gen == RAD_GEN_PASS_VDECODE) {
            CHECK_EQ(V->geom.lat_h, 4);
        }
    });
    CHECK_EQ(kinds, std::string("CSSUSAD"));
    CHECK(t->t_small_ns > 0 && t->t_upscaled_ns >= t->t_small_ns);
    CHECK_EQ(t->status(), (int)RAD_OK);
}

/* Upscaling is refused when the model has none, past its largest factor, when the factor leaves
 * the size as it is, and when the refinement leaves no small step or takes none. */
TEST(an_upscale_that_cannot_run_is_refused_at_submit) {
    VideoFixture f;
    f.build();
    CHECK_OK(f.start());
    auto r = f.req(1, 4);
    r->upscale = 2.0;
    f.submit_refused(std::move(r), "no latent upscaler");

    VideoFixture g;
    g.build_upscale();
    CHECK_OK(g.start());
    auto refused = [&](double factor, int32_t refine, const char* what) {
        auto q = g.req_up(1, 4, factor);
        q->refine = refine;
        g.submit_refused(std::move(q), what);
    };
    refused(5.0, 0, "at most 4");
    refused(1.2, 0, "leaves 64x64");
    refused(2.0, 3, "1..2");
    std::string why;
    auto ok = g.req_up();
    ok->refine = 2;
    CHECK_OK(g.drv.submit(std::move(ok), &why));
}

/* What can never run is refused at submit: an empty or long prompt, a size off the multiple,
 * below the least side, over the area or the aspect, a length outside the chunks, steps outside
 * 2..max. A length of 0 chunks is none named. */
TEST(a_request_that_cannot_run_is_refused_at_submit) {
    VideoFixture f;
    f.build();
    CHECK_OK(f.start());
    auto r = f.req();
    r->tokens.clear();
    f.submit_refused(std::move(r), "prompt");
    r = f.req();
    r->tokens.assign(9, 1);
    f.submit_refused(std::move(r), "1..8");
    r = f.req();
    r->width = 48;
    f.submit_refused(std::move(r), "size");
    r = f.req();
    r->width = 96;
    r->height = 32;
    f.submit_refused(std::move(r), "size");
    r = f.req();
    r->width = 64;
    r->height = 96;
    f.submit_refused(std::move(r), "size");
    f.submit_refused(f.req(4), "chunks");
    f.submit_refused(f.req(1, 6), "num_inference_steps");
    f.submit_refused(f.req(1, 1), "num_inference_steps");
    /* No length named is the model's default. */
    std::string why;
    auto none = f.req(0);
    gen::VideoTicket* t = none->ticket.get();
    CHECK_OK(f.drv.submit(std::move(none), &why));
    CHECK_EQ(t->frames.load(), 3);
}

/* Decoders (RadVideoGenDecl::decoders): a request's index reaches every VDECODE pass; an index past
 * the list, or a frame over the decoder's area, is refused at submit. */
TEST(the_decoder_a_request_names_reaches_its_decode_passes) {
    VideoFixture f;
    f.build();
    f.prog.vgen_str.decoders = { "vae", "diffusion" };
    f.prog.vgen_str.decoder_max_area = { 64 * 64, 32 * 32 };
    CHECK_OK(f.start());
    std::string why;
    auto r = f.req(1);
    r->decoder = 1;
    f.submit_refused(std::move(r), "diffusion");  /* 64 x 32 over 32 x 32 */
    r = f.req(1);
    r->decoder = 2;
    CHECK_EQ(f.drv.submit(std::move(r), &why), (int)RAD_E_INVAL);
    r = f.req(1);
    r->decoder = 1;
    r->width = r->height = 32;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    int decodes = 0;
    f.run_passes(20, [&](int, const RadBatch* b) {
        if (b->gen == RAD_GEN_PASS_VDECODE) {
            CHECK_EQ(b->vgen_b->decoder, 1);
            ++decodes;
        }
    });
    CHECK(decodes > 0);
}

/* A length head (RadVideoGenDecl::duration_out): a request that names no length is shaped at the
 * default until its VCOND pass, whose prediction (ln seconds, read back) the driver turns into
 * chunks -- clamped to the declared seconds, rounded half to even to frames, floored to the chunk
 * grid and lifted a chunk under the minimum -- then held to the chunks the model makes. */
TEST(a_length_head_sets_the_length_after_the_prompt_pass) {
    struct Case { double sec; int32_t frames; };
    /* 4 fps, 2 frames a chunk + 1, 1..3 chunks, 0.5..2 s (2..8 frames): 1.3 s is 5.2 frames, 5;
     * 1.125 s is 4.5, which rounds to 4 (half to even) and floors to 3; 0.1 s is held to 2
     * frames, which floor to 1 and are lifted to 3; 9 s is held to 8 frames, 7 on the grid. */
    const Case cases[] = { { 1.3, 5 }, { 1.125, 3 }, { 0.1, 3 }, { 9.0, 7 } };
    for (const Case& k : cases) {
        VideoFixture f;
        f.build();
        f.prog.video_gen.duration_out = 3;
        f.prog.video_gen.duration_min = 0.5;
        f.prog.video_gen.duration_max = 2.0;
        f.prog.video_gen.duration_dtype = RAD_F32;
        CHECK_OK(f.start());
        std::string why;
        auto r = f.req(0);
        std::shared_ptr<gen::VideoTicket> t = r->ticket;
        CHECK_OK(f.drv.submit(std::move(r), &why));
        CHECK_EQ(t->frames.load(), 3);                       /* the default, one chunk */
        const RadBatch* b = f.drv.next(0);
        REQUIRE(b != nullptr);
        CHECK_EQ(b->gen, (int)RAD_GEN_PASS_VCOND);
        REQUIRE_EQ(f.drv.readbacks().size(), (size_t)1);
        CHECK_EQ(f.drv.readbacks()[0].buf, (rad_buf)3);
        *static_cast<float*>(f.drv.readbacks()[0].host) = (float)std::log(k.sec);
        CHECK_OK(f.drv.done());
        CHECK_EQ(t->frames.load(), k.frames);
        gen::VideoEvent e;
        bool to = false;
        REQUIRE(t->next(&e, 0, &to));
        CHECK_EQ(e.kind, (int)gen::VideoEvent::LENGTH);
        CHECK_EQ(e.n, k.frames);
        /* The steps run at that length. */
        b = f.drv.next(1);
        REQUIRE(b != nullptr);
        CHECK_EQ(b->gen, (int)RAD_GEN_PASS_VSTEP);
        CHECK_EQ(b->vgen_b->geom.frames, k.frames);
    }
}

/* ---- form 1 (LTX-2's FlowMatchEulerDiscrete): evaluations, not grid points */

static uint32_t bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
}

/* The dev schedule bit for bit against diffusers' scheduler (numpy 2.5): 30 evaluations of a
 * 6144-token video shift by mu 2.7833 and stretch to end at 0.1; and 7 of a 1500-token one. */
TEST(form_one_is_ltx2s_dynamically_shifted_schedule_bit_for_bit) {
    RadVideoGenDecl d = decl_small();
    d.sched_kind = 1;
    d.dyn_shift = 1;
    d.base_shift = 0.95;
    d.max_shift = 2.05;
    d.base_seq = 1024;
    d.max_seq = 4096;
    d.shift_terminal = 0.1;
    const gen::VideoSchedule s = gen::video_schedule(d, 30, 6144);
    REQUIRE_EQ(s.sig_v.size(), (size_t)31);
    CHECK_EQ(s.steps, 30);
    const std::pair<int, uint32_t> want[] = {
        { 0, 0x3f800000u }, { 1, 0x3f7f3c87u }, { 2, 0x3f7e6c02u }, { 15, 0x3f6b19eeu },
        { 27, 0x3eff5f82u }, { 28, 0x3eb2f452u }, { 29, 0x3dccccd0u }, { 30, 0u },
    };
    for (const auto& w : want) CHECK_EQ(bits(s.sig_v[(size_t)w.first]), w.second);
    CHECK(s.sig_a == s.sig_v);
    const gen::VideoSchedule s7 = gen::video_schedule(d, 7, 1500);
    const uint32_t want7[] = { 0x3f800000u, 0x3f6e0d50u, 0x3f57d30eu, 0x3f3b945eu, 0x3f167dc8u,
                               0x3ec74586u, 0x3dccccd0u, 0u };
    REQUIRE_EQ(s7.sig_v.size(), (size_t)8);
    for (int i = 0; i < 8; ++i) CHECK_EQ(bits(s7.sig_v[(size_t)i]), want7[i]);
    /* One evaluation is a schedule of form 1 and must stay finite (no 0/0 NaN from shift_terminal). */
    const gen::VideoSchedule s1 = gen::video_schedule(d, 1, 6144);
    CHECK_EQ(s1.steps, 1);
    REQUIRE_EQ(s1.sig_v.size(), (size_t)2);
    CHECK(std::isfinite(s1.sig_v[0]) && s1.sig_v[0] == 1.0f);
    CHECK_EQ(s1.sig_v[1], 0.0f);
    CHECK(s1.sig_a == s1.sig_v);
}

static const double kDistilled[] = { 1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725,
                                     0.421875 };
static const double kStage2[] = { 0.909375, 0.725, 0.421875 };

RadVideoGenDecl decl_distilled() {
    RadVideoGenDecl d = decl_small();
    d.sched_kind = 1;
    d.n_rungs = 8;
    d.rungs = kDistilled;
    d.default_steps = d.max_steps = 8;
    d.upscale_max = 2.0;
    d.n_refine_rungs = 3;
    d.refine_rungs = kStage2;
    d.upscale_refine = 3;
    return d;
}

/* A trained schedule of form 1 is its rungs as given, and with refinement the second stage's rungs
 * follow the first's in place of the 0. */
TEST(form_one_rungs_are_used_as_given_and_the_refinement_follows_them) {
    const RadVideoGenDecl d = decl_distilled();
    const gen::VideoSchedule s = gen::video_schedule(d, 8);
    REQUIRE_EQ(s.sig_v.size(), (size_t)9);
    CHECK_EQ(s.steps, 8);
    for (int i = 0; i < 8; ++i) CHECK_EQ(s.sig_v[(size_t)i], (float)kDistilled[i]);
    CHECK_EQ(s.sig_v[8], 0.0f);
    CHECK_EQ(gen::video_schedule(d, 9).steps, 0);
    const gen::VideoSchedule r = gen::video_schedule(d, 8, 0, true);
    REQUIRE_EQ(r.sig_v.size(), (size_t)12);
    CHECK_EQ(r.steps, 11);
    CHECK_EQ(r.sig_v[8], (float)kStage2[0]);
    CHECK_EQ(r.sig_v[10], (float)kStage2[2]);
    CHECK_EQ(r.sig_v[11], 0.0f);
}

/* Two stages: every first-stage rung at the small size, the last to the clean estimate; the
 * upscale re-noises to the second stage's first sigma; the second stage's rungs at the full size.
 * The request's refinement is the second stage's length or nothing. */
TEST(a_two_stage_request_runs_the_second_stages_own_rungs_after_the_upscale) {
    VideoFixture f;
    f.build();
    f.prog.video_gen = decl_distilled();
    f.prog.video_gen.rungs = nullptr;
    f.prog.video_gen.refine_rungs = nullptr;
    f.prog.vgen_str.rungs.assign(kDistilled, kDistilled + 8);
    f.prog.vgen_str.refine_rungs.assign(kStage2, kStage2 + 3);
    CHECK_OK(f.start());
    std::string why;
    auto bad = f.req_up(1, 0);
    bad->refine = 2;
    f.submit_refused(std::move(bad), "upscale_refine_steps must be 3");
    auto r = f.req_up(1, 0);
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    CHECK_EQ(t->steps.load(), 11);
    CHECK_EQ(t->refine.load(), 3);
    int n = 0;
    const std::string kinds = f.run_passes(40, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        if (b->gen == RAD_GEN_PASS_VSTEP) {
            const float cur = n < 8 ? (float)kDistilled[n] : (float)kStage2[n - 8];
            const float nxt = n == 7 || n == 10 ? 0.0f
                            : n < 7 ? (float)kDistilled[n + 1] : (float)kStage2[n - 7];
            CHECK_EQ(V->sched[1], cur);
            CHECK_EQ(V->sched[2], nxt);
            CHECK_EQ(V->geom.lat_h, n < 8 ? 2 : 4);
            ++n;
        } else if (b->gen == RAD_GEN_PASS_VUPSCALE) {
            CHECK_EQ(V->sched[1], (float)kStage2[0]);
            CHECK_EQ(V->sched[4], (float)kStage2[0]);
        }
    });
    CHECK_EQ(kinds, std::string("CSSSSSSSSUSSSAD"));
    CHECK_EQ(t->status(), (int)RAD_OK);
}

/* A guided model: the request's terms over the model's defaults reach every pass; the negative
 * prompt rides in the VCOND pass after the prompt, each from position 0, only while a scale asks
 * for the unconditional branch; the text rows of a step are the model's fixed count. */
TEST(guidance_and_the_negative_prompt_reach_the_passes) {
    VideoFixture f;
    f.build();
    RadVideoGenDecl& d = f.prog.video_gen;
    d.guidance = 1;
    const double defaults[8] = { 3.0, 1.0, 3.0, 0.7, 7.0, 1.0, 3.0, 0.7 };
    std::memcpy(d.guidance_default, defaults, sizeof defaults);
    d.step_text_rows = 6;
    CHECK_OK(f.start());
    std::string why;
    auto r = f.req(1, 3);
    r->neg_tokens = { 9, 8 };
    r->guidance[1] = 0.0;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    const RadBatch* b = f.drv.next(0);
    REQUIRE(b && b->gen == RAD_GEN_PASS_VCOND);
    const RadVideoGenBatch* V = b->vgen_b;
    CHECK_EQ(b->n_tok, (int64_t)5);
    CHECK_EQ(b->n_seq, 2);
    CHECK_EQ(V->n_neg, 2);
    CHECK(std::vector<int32_t>(b->cu_seqlens, b->cu_seqlens + 3) == std::vector<int32_t>({ 0, 3, 5 }));
    CHECK(std::vector<int32_t>(b->token_ids, b->token_ids + 5) ==
          std::vector<int32_t>({ 1, 2, 3, 9, 8 }));
    CHECK(std::vector<int32_t>(b->positions, b->positions + 5) ==
          std::vector<int32_t>({ 0, 1, 2, 0, 1 }));
    CHECK_EQ(V->geom.n_text, 6);
    REQUIRE(V->guidance_h != nullptr);
    CHECK_EQ(V->guidance_h[0], 3.0f);
    CHECK_EQ(V->guidance_h[1], 0.0f);
    CHECK_EQ(V->guidance_h[3], 0.7f);
    CHECK_OK(f.drv.done());
    b = f.drv.next(1);
    REQUIRE(b && b->gen == RAD_GEN_PASS_VSTEP);
    CHECK_EQ(b->n_tok, (int64_t)(6 + 60 + 2 * 2));
    CHECK_EQ(b->vgen_b->guidance_h[4], 7.0f);
    /* The device copy the ops read. */
    REQUIRE(b->vgen_b->guidance != nullptr);
    CHECK_EQ(b->vgen_b->guidance[0], 3.0f);
    CHECK_EQ(b->vgen_b->guidance[4], 7.0f);
    CHECK_OK(f.drv.done());

    /* Both scales 1: no unconditional branch, so no negative prompt. */
    VideoFixture g;
    g.build();
    g.prog.video_gen = d;
    CHECK_OK(g.start());
    auto u = g.req(1, 3);
    u->neg_tokens = { 9 };
    u->guidance[0] = 1.0;
    u->guidance[4] = 1.0;
    CHECK_OK(g.drv.submit(std::move(u), &why));
    b = g.drv.next(0);
    REQUIRE(b && b->gen == RAD_GEN_PASS_VCOND);
    CHECK_EQ(b->n_tok, (int64_t)3);
    CHECK_EQ(b->n_seq, 1);
    CHECK_EQ(b->vgen_b->n_neg, 0);

    /* A guided request with no negative prompt cannot run; an unguided model takes no terms. */
    g.submit_refused(g.req(1, 3), "negative prompt");
    VideoFixture h;
    h.build();
    CHECK_OK(h.start());
    auto q = h.req(1, 3);
    q->guidance[2] = 2.0;
    h.submit_refused(std::move(q), "no guidance");
}

/* A first frame reaches the VCOND pass as bf16 x / 255 * 2 - 1 at the size the first steps run
 * at, and every pass of the request says it has one; a model without image conditioning, or a
 * frame of another size, is refused. */
TEST(a_first_frame_reaches_the_prompt_pass_at_the_first_steps_size) {
    VideoFixture f;
    f.build_upscale(2.0, 1);
    f.prog.video_gen.image_cond = 1;
    CHECK_OK(f.start());
    std::string why;
    auto r = f.req_up(1, 3);
    r->image.assign(32 * 32 * 3, 0);
    r->image[0] = 255;
    r->image[1] = 128;
    auto wrong = f.req_up(1, 3);
    wrong->image.assign(64 * 32 * 3, 0);
    f.submit_refused(std::move(wrong), "32x32");
    CHECK_OK(f.drv.submit(std::move(r), &why));
    const RadBatch* b = f.drv.next(0);
    REQUIRE(b && b->gen == RAD_GEN_PASS_VCOND);
    const RadVideoGenBatch* V = b->vgen_b;
    REQUIRE(V->image != nullptr);
    CHECK_EQ(V->has_image, 1);
    CHECK_EQ(V->image[0], rad_f32_to_bf16(1.0f));
    CHECK_EQ(V->image[1], rad_f32_to_bf16(2.0f * (128.0f / 255.0f) - 1.0f));
    CHECK_EQ(V->image[2], rad_f32_to_bf16(-1.0f));
    CHECK_OK(f.drv.done());
    b = f.drv.next(1);
    REQUIRE(b && b->gen == RAD_GEN_PASS_VSTEP);
    CHECK(b->vgen_b->image == nullptr);
    CHECK_EQ(b->vgen_b->has_image, 1);

    VideoFixture g;
    g.build();
    CHECK_OK(g.start());
    auto q = g.req(1, 3);
    q->image.assign(64 * 32 * 3, 0);
    g.submit_refused(std::move(q), "picture");
}

/* A left-padded encoder's prompt ends at text_left_pad - 1, the negative prompt too; one stream of
 * soundtrack rows a latent; an exact upscaler takes its factor only, over sides it divides. */
TEST(left_padded_prompts_one_audio_stream_and_an_exact_upscaler) {
    VideoFixture f;
    f.build_upscale(2.0, 1);
    RadVideoGenDecl& d = f.prog.video_gen;
    d.guidance = 1;
    d.guidance_default[0] = 3.0;
    d.guidance_default[4] = 1.0;
    d.text_left_pad = 8;
    d.audio_streams = 1;
    d.upscale_exact = 1;
    g_audio_streams = 1;
    CHECK_OK(f.start());
    std::string why;
    auto r = f.req(1, 3);
    r->neg_tokens = { 9, 8 };
    CHECK_OK(f.drv.submit(std::move(r), &why));
    const RadBatch* b = f.drv.next(0);
    REQUIRE(b && b->gen == RAD_GEN_PASS_VCOND);
    CHECK(std::vector<int32_t>(b->positions, b->positions + 5) ==
          std::vector<int32_t>({ 5, 6, 7, 6, 7 }));
    CHECK_OK(f.drv.done());
    b = f.drv.next(1);
    REQUIRE(b && b->gen == RAD_GEN_PASS_VSTEP);
    /* 3 text rows, 30 soundtrack latents in one stream, 2 x 2 video patches. */
    CHECK_EQ(b->n_tok, (int64_t)(3 + 30 + 2 * 2));
    /* The soundtrack as a (30, 1, 1) volume; the video's rows cut at its first latent frame. */
    const int32_t* gd = b->vgen_b->geom_d;
    CHECK(std::vector<int32_t>(gd + RAD_VGEOM_AUDIO_VOL, gd + RAD_VGEOM_AUDIO_VOL + 3) ==
          std::vector<int32_t>({ 30, 1, 1 }));
    CHECK_EQ(gd[RAD_VGEOM_FIRST_CU], 0);
    CHECK_EQ(gd[RAD_VGEOM_FIRST_CU + 2], 4);
    CHECK_EQ(gd[RAD_VGEOM_FIRST_CU + 1] * gd[RAD_VGEOM_LAT_FRAMES], 4);
    CHECK_OK(f.drv.done());

    auto u = f.req(1, 3);
    u->upscale = 2.0;
    u->neg_tokens = { 9 };
    f.submit_refused(std::move(u), "multiples of 64");
    auto v = f.req_up(1, 3, 1.5);
    v->neg_tokens = { 9 };
    f.submit_refused(std::move(v), "exactly 2");
    g_audio_streams = 2;
}

namespace {

/* A picture as the processor hands one to the vision tower: eight patches merged into two rows,
 * on the two placeholder tokens 700 and 701. */
std::shared_ptr<mm::Item> synthetic_picture(int64_t patch_dim) {
    auto it = std::make_shared<mm::Item>();
    it->kind = mm::Kind::Image;
    it->grid_t = 1;
    it->grid_h = 2;
    it->grid_w = 4;
    it->n_patch = 8;
    it->patch_dim = patch_dim;
    it->pixels.resize((size_t)(it->n_patch * patch_dim));
    for (size_t i = 0; i < it->pixels.size(); ++i) it->pixels[i] = (uint16_t)i;
    it->n_seg = 1;
    it->seg_rows = 2;
    it->rows_h = 1;
    it->rows_w = 2;
    it->expand = { 700, 701 };
    it->seg_at = { 0 };
    return it;
}

/* The picture placed at prompt token `tok`. */
std::shared_ptr<mm::PromptMedia> picture_media(int64_t patch_dim, int32_t tok) {
    auto pm = std::make_shared<mm::PromptMedia>();
    mm::Placed pl;
    pl.item = synthetic_picture(patch_dim);
    pl.tok = tok;
    pm->items.push_back(std::move(pl));
    pm->layout();
    return pm;
}

void with_tower(VideoFixture& f, int64_t max_enc) {
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.patch_dim = 6;
    f.prog.ctx.max_enc_patches = max_enc;
}

/* A reference picture or keyframe of w x h, or a video of `frames` frames, in the encoder's form;
 * a soundtrack of `samples` samples a channel. */
gen::VideoRefMedia picture(gen::VideoRefMedia::Kind kind, const char* name, int32_t index,
                           int32_t w = 16, int32_t h = 16, int32_t frames = 1) {
    gen::VideoRefMedia m;
    m.kind = kind;
    m.index = index;
    m.name = name;
    m.enc_frames = frames;
    m.enc_w = w;
    m.enc_h = h;
    m.enc_pixels.assign((size_t)frames * w * h * 3, 1.0f);
    return m;
}
gen::VideoRefMedia sound(gen::VideoRefMedia::Kind kind, const char* name, int32_t index,
                         int64_t samples) {
    gen::VideoRefMedia m;
    m.kind = kind;
    m.index = index;
    m.name = name;
    m.enc_n = samples;
    m.enc_channels = 2;
    m.enc_samples.assign((size_t)(2 * samples), 0.5f);
    return m;
}

gen::VideoRefMedia keyframe_up(int32_t full = 64, int32_t small = 32) {
    gen::VideoRefMedia kf = picture(gen::VideoRefMedia::FIRST_FRAME, "first_frame", 1, full, full);
    kf.small_w = small;
    kf.small_h = small;
    kf.small_pixels.assign((size_t)small * small * 3, 2.0f);
    return kf;
}

}  /* namespace */

/* A reference picture: encoded first, then shown to the tower in the prompt pass, then laid by the
 * plugin between the prompt and the latents of every step; the sampler steps the latents alone. */
TEST(a_reference_picture_is_encoded_shown_and_laid_into_the_step) {
    VideoFixture f;
    f.build();
    with_tower(f, 16);
    CHECK_OK(f.start_refs());
    std::string why;
    auto r = f.req(2);
    r->tokens = { 1, 700, 701, 2, 3 };
    r->refs.push_back(picture(gen::VideoRefMedia::IMAGE, "ref_image_1", 1));
    r->media = picture_media(6, 1);
    CHECK_OK(f.drv.submit(std::move(r), &why));

    const std::string kinds = f.run_passes(12, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        REQUIRE(V != nullptr);
        if (b->gen == RAD_GEN_PASS_VENCODE) {
            CHECK_EQ(V->enc_kind, (int32_t)RAD_ENC_IMAGE);
            CHECK_EQ(V->enc_slot, 1);
            CHECK_EQ(V->enc_frames, 1);
            /* {references, keyframes}, then the picture: its kind, slot, 1 x 1 latent grid, one
             * latent frame and no soundtrack. */
            const int32_t want[8] = { 1, 0, RAD_VREF_PICTURE, 1, 1, 1, 1, 0 };
            for (int k = 0; k < 8; ++k) CHECK_EQ(V->ref_tab[k], want[k]);
        } else if (b->gen == RAD_GEN_PASS_VCOND) {
            CHECK_EQ(b->rope_mixed, 1);
            CHECK_EQ(b->n_mm_rows, (int64_t)2);
            CHECK_EQ(b->enc_n_patch, (int64_t)8);
            CHECK_EQ(b->enc_n_seg, 1);
            CHECK_EQ(b->enc_max_seg, 8);
        } else if (b->gen == RAD_GEN_PASS_VSTEP) {
            CHECK_EQ(b->enc_n_patch, (int64_t)0);
            CHECK_EQ(b->n_tok, (int64_t)(5 + 4 + 100 + 6));
            const int32_t seg[5] = { 0, 5, 9, 109, 115 };
            for (int k = 0; k < 5; ++k) {
                CHECK_EQ(V->seg_cu[k], seg[k]);
                CHECK_EQ(V->mod_cu[k], seg[k]);
            }
            CHECK_EQ(V->lat_cu[1], 6);
            CHECK_EQ(V->lat_cu[3], 100);
            CHECK_EQ(V->pos[3 * 115 - 1], (float)(2000 + 114));
        }
    });
    CHECK_EQ(kinds, std::string("ECSSADD"));
}

/* Mixed host/device encoders read their small geometry on either execution site. All ranks
 * must receive the shared pinned-host table, not their separate, CPU-inaccessible VRAM copies. */
TEST(reference_encoder_geometry_is_shared_by_host_and_device_ranks) {
    VideoFixture f;
    f.build();
    CHECK_OK(f.start_refs(true, 2));
    auto r = f.req(2);
    r->refs.push_back(picture(gen::VideoRefMedia::FIRST_FRAME, "first_frame", 1, 64, 32));
    r->refs.push_back(sound(gen::VideoRefMedia::AUDIO, "ref_audio_1", 1, 1000));
    std::string why;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    int encoded = 0;
    f.run_passes(16, [&](int, const RadBatch* b) {
        if (b->gen == RAD_GEN_PASS_VENCODE || b->gen == RAD_GEN_PASS_AENCODE) {
            const RadBatch* other = f.drv.batch_for(1);
            REQUIRE(other != nullptr);
            const int32_t* geometry = b->vgen_b->enc_geom_d;
            REQUIRE(geometry != nullptr);
            CHECK(geometry == other->vgen_b->enc_geom_d);
            int32_t want[32] = {};
            const bool audio = b->gen == RAD_GEN_PASS_AENCODE;
            const int64_t in[4] = { audio ? 1000 : 1, audio ? 0 : 32,
                                     audio ? 0 : 64, audio ? 2 : 3 };
            const int64_t n = fake_encode_geom(b->gen, in, want, 32);
            REQUIRE(n > 0);
            for (int64_t j = 0; j < n; ++j) CHECK_EQ(geometry[j], want[j]);
            ++encoded;
        }
    });
    CHECK_EQ(encoded, 2);
}

/* A first and a last frame at the video's size: one Vencode pass each, the keyframe table pinning
 * frame 0 and the last frame, and their blocks ahead of the latents. */
TEST(a_keyframe_pair_is_encoded_and_pins_both_ends) {
    VideoFixture f;
    f.build();
    with_tower(f, 16);
    CHECK_OK(f.start_refs());
    std::string why;
    auto r = f.req(2);
    r->refs.push_back(picture(gen::VideoRefMedia::FIRST_FRAME, "first_frame", 1, 64, 32));
    r->refs.push_back(picture(gen::VideoRefMedia::LAST_FRAME, "last_frame", 2, 64, 32));
    CHECK_OK(f.drv.submit(std::move(r), &why));
    const int32_t frames = gen::video_shape(f.prog.video_gen, 64, 32, 2).frames;

    int encodes = 0;
    bool stepped = false;
    f.run_passes(12, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        if (b->gen == RAD_GEN_PASS_VENCODE) {
            CHECK_EQ(V->enc_kind, (int32_t)RAD_ENC_KEYFRAME);
            CHECK_EQ(V->enc_slot, ++encodes);
        } else if (b->gen == RAD_GEN_PASS_VSTEP) {
            stepped = true;
            CHECK_EQ(b->n_tok, (int64_t)(3 + 2 * 2 + 100 + 6));
            const int32_t seg[6] = { 0, 3, 5, 7, 107, 113 };
            for (int k = 0; k < 6; ++k) CHECK_EQ(V->seg_cu[k], seg[k]);
            const int32_t want[8] = { 0, 2, 0, 1, 0, frames - 1, 1, 0 };
            for (int k = 0; k < 8; ++k) CHECK_EQ(V->ref_tab[k], want[k]);
        }
    });
    CHECK_EQ(encodes, 2);
    CHECK(stepped);
}

/* Two concurrent first-frame jobs: the VAE encoder slots are shared across lanes, so the second
 * job must not encode its keyframe while the first is still denoising (issue #810). */
TEST(concurrent_keyframe_jobs_do_not_clobber_shared_encode_slots) {
    VideoFixture f;
    f.build();
    with_tower(f, 16);
    CHECK_OK(f.start_refs());
    std::string why;

    auto a = f.req(1, 4);   /* 3 denoising steps */
    auto ta = a->ticket;
    a->refs.push_back(picture(gen::VideoRefMedia::FIRST_FRAME, "first_frame", 1, 64, 32));
    CHECK_OK(f.drv.submit(std::move(a), &why));

    /* Run A through VENCODE, VCOND, and its first denoising step. */
    int step_idx = 0;
    const RadBatch* b = f.drv.next(step_idx++);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->gen, (int)RAD_GEN_PASS_VENCODE);
    const int32_t lane_a = b->vgen_b->lane;
    CHECK_OK(f.drv.done());

    b = f.drv.next(step_idx++);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->gen, (int)RAD_GEN_PASS_VCOND);
    CHECK_EQ(b->vgen_b->lane, lane_a);
    CHECK_OK(f.drv.done());

    b = f.drv.next(step_idx++);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->gen, (int)RAD_GEN_PASS_VSTEP);
    CHECK_EQ(b->vgen_b->lane, lane_a);
    CHECK_OK(f.drv.done());

    /* Submit B with its own first_frame while A still has 2 denoising steps left. */
    auto r2 = f.req(1, 3);  /* 2 denoising steps */
    auto tb = r2->ticket;
    r2->refs.push_back(picture(gen::VideoRefMedia::FIRST_FRAME, "first_frame", 1, 64, 32));
    CHECK_OK(f.drv.submit(std::move(r2), &why));

    int a_steps = 1;
    bool b_encoded = false;
    while (step_idx < 30) {
        b = f.drv.next(step_idx++);
        if (!b) break;
        const int32_t lane = b->vgen_b->lane;
        if (b->gen == RAD_GEN_PASS_VSTEP && lane == lane_a) {
            CHECK(!b_encoded);  /* B must not overwrite encode slots while A is still stepping */
            ++a_steps;
        }
        if (b->gen == RAD_GEN_PASS_VENCODE) {
            CHECK_EQ(a_steps, 3);   /* A has completed all 3 denoising steps */
            b_encoded = true;
        }
        f.answer(0);
        CHECK_OK(f.drv.done());
    }
    CHECK_EQ(a_steps, 3);
    CHECK(b_encoded);
    CHECK_EQ(ta->status(), RAD_OK);
    CHECK_EQ(tb->status(), RAD_OK);
}

/* References ride a latent upscale, laid out again at the small size for the steps before it. */
TEST(references_are_laid_out_again_at_an_upscales_small_size) {
    VideoFixture f;
    f.build_upscale();
    with_tower(f, 16);
    CHECK_OK(f.start_refs());
    std::string why;
    auto r = f.req_up();
    r->tokens = { 1, 700, 701, 2, 3 };
    r->refs.push_back(picture(gen::VideoRefMedia::IMAGE, "ref_image_1", 1));
    r->media = picture_media(6, 1);
    CHECK_OK(f.drv.submit(std::move(r), &why));

    /* 5 prompt rows, 4 reference rows, 60 soundtrack rows, then a video of 2 rows small, 8 full. */
    int steps = 0;
    const std::string kinds = f.run_passes(20, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        if (b->gen == RAD_GEN_PASS_VSTEP) {
            const int64_t rows = 5 + 4 + 60 + (steps++ < 2 ? 2 : 8);
            CHECK_EQ(b->n_tok, rows);
            CHECK_EQ(V->seg_cu[3], 69);
            CHECK_EQ(V->seg_cu[4], (int32_t)rows);
            CHECK_EQ(V->pos[3 * rows - 1], (float)(2000 + rows - 1));
        } else if (b->gen == RAD_GEN_PASS_VUPSCALE) {
            CHECK_EQ(V->seg_cu[3], 5 + 60 + 8);
        }
    }, 10);
    CHECK_EQ(kinds, std::string("ECSSUSAD"));
}

/* A keyframe rides a latent upscale pinned on the grid the steps run on: encoded at the small size
 * before the prompt, and again at the full size, into the same slot, between the upscale and the
 * first full-size step. Without its small picture the request is refused. */
TEST(a_keyframe_is_encoded_again_at_the_full_size_after_an_upscale) {
    VideoFixture f;
    f.build_upscale();
    with_tower(f, 16);
    CHECK_OK(f.start_refs());
    std::string why;
    auto r = f.req_up();
    r->refs.push_back(keyframe_up());
    const int64_t T = (int64_t)r->tokens.size();
    CHECK_OK(f.drv.submit(std::move(r), &why));

    /* The prompt, a keyframe's 2 rows and 60 soundtrack rows, then a video of 2 rows small, 8 full. */
    int steps = 0, encodes = 0;
    const std::string kinds = f.run_passes(20, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        if (b->gen == RAD_GEN_PASS_VENCODE) {
            const int32_t side = encodes++ == 0 ? 32 : 64;
            CHECK_EQ(V->enc_kind, (int32_t)RAD_ENC_KEYFRAME);
            CHECK_EQ(V->enc_slot, 1);
            CHECK_EQ(V->enc_height, side);
            CHECK_EQ(V->enc_width, side);
        } else if (b->gen == RAD_GEN_PASS_VSTEP) {
            CHECK_EQ(b->n_tok, T + 2 + 60 + (steps++ < 2 ? 2 : 8));
            CHECK_EQ(V->ref_tab[1], 1);
        }
    }, 10);
    CHECK_EQ(kinds, std::string("ECSSUESAD"));

    VideoFixture g;
    g.build_upscale();
    CHECK_OK(g.start_refs());
    r = g.req_up();
    r->refs.push_back(picture(gen::VideoRefMedia::FIRST_FRAME, "first_frame", 1, 64, 64));
    g.submit_refused(std::move(r), "small size");
}

/* A reference video with its soundtrack and a standalone soundtrack: one encode pass each, the
 * soundtrack first and under the video's number, each media padded to the encoder's clips and
 * hops; the video and its soundtrack are one row of the table. */
TEST(reference_videos_and_soundtracks_are_encoded_into_the_table) {
    VideoFixture f;
    f.build();
    CHECK_OK(f.start_refs());
    std::string why;
    auto r = f.req(2, 2);
    r->refs.push_back(picture(gen::VideoRefMedia::VIDEO, "ref_video_1", 1, 16, 16, 5));
    r->refs.push_back(sound(gen::VideoRefMedia::VIDEO_AUDIO, "ref_video_audio_1", 1, 1600));
    r->refs.push_back(sound(gen::VideoRefMedia::AUDIO, "ref_audio_2", 2, 850));
    CHECK_OK(f.drv.submit(std::move(r), &why));

    std::string passes;
    std::vector<int32_t> tab;
    for (int i = 0; i < 3; ++i) {
        const RadBatch* b = f.drv.next(i);
        REQUIRE(b != nullptr);
        const RadVideoGenBatch* V = b->vgen_b;
        if (b->gen == RAD_GEN_PASS_VENCODE) {
            passes += "V";
            CHECK_EQ(V->enc_kind, (int32_t)RAD_ENC_VIDEO);
            CHECK_EQ(V->enc_frames, 17);
        } else {
            REQUIRE_EQ(b->gen, (int)RAD_GEN_PASS_AENCODE);
            passes += V->enc_kind == RAD_ENC_VAUDIO ? "s" : "a";
            CHECK_EQ(V->enc_slot, V->enc_kind == RAD_ENC_VAUDIO ? 1 : 2);
            CHECK_EQ(V->enc_n_samples, (int64_t)1600);
        }
        tab.assign(V->ref_tab, V->ref_tab + 14);
        f.answer(0);
        CHECK_OK(f.drv.done());
    }
    CHECK_EQ(passes, std::string("sVa"));
    /* The video: 1 x 1 grid, 5 frames to 2 latent frames, a soundtrack of 2 latents; the
     * standalone soundtrack: 850 samples to 2 latents. */
    const std::vector<int32_t> want = { 2, 0, RAD_VREF_VIDEO, 1, 1, 1, 2, 2,
                                        RAD_VREF_AUDIO, 2, 0, 0, 0, 2 };
    CHECK(tab == want);
}

/* A song guide (ComfyUI's MiniMaxH3AddGuide): one Aencode pass of its own kind, after the
 * references', and a keyframe without a picture in the table, its soundtrack the song's latents
 * cut to floor(n_audio - audio_rate / fps * frame), here 50 - 10 a frame. */
TEST(a_song_guide_is_encoded_cut_and_pinned_as_a_keyframe) {
    for (const int32_t frame : { 4, 0 }) {
        VideoFixture f;
        f.build();
        CHECK_OK(f.start_refs());
        std::string why;
        auto r = f.req(2, 2);
        r->refs.push_back(sound(gen::VideoRefMedia::AUDIO, "ref_audio_1", 1, 850));
        gen::VideoRefMedia song = sound(gen::VideoRefMedia::GUIDE_AUDIO, "guide_audio", 1, 10000);
        song.frame = frame;
        r->refs.push_back(song);
        CHECK_OK(f.drv.submit(std::move(r), &why));

        std::string passes;
        std::vector<int32_t> tab;
        for (int i = 0; i < 3; ++i) {
            const RadBatch* b = f.drv.next(i);
            REQUIRE(b != nullptr);
            const RadVideoGenBatch* V = b->vgen_b;
            if (b->gen == RAD_GEN_PASS_AENCODE) {
                passes += V->enc_kind == RAD_ENC_GUIDE ? "g" : "a";
                CHECK_EQ(V->enc_slot, 1);
                if (V->enc_kind == RAD_ENC_GUIDE) CHECK_EQ(V->enc_n_samples, (int64_t)10400);
            } else {
                passes += kind_of(b->gen);
                tab.assign(V->ref_tab, V->ref_tab + 12);
            }
            f.answer(0);
            CHECK_OK(f.drv.done());
        }
        CHECK_EQ(passes, std::string("agC"));
        /* The song is 13 latents: cut to 10 from frame 4, whole from frame 0. */
        const std::vector<int32_t> want = { 1, 1, RAD_VREF_AUDIO, 1, 0, 0, 0, 2,
                                            frame, 0, frame == 4 ? 10 : 13, 0 };
        CHECK(tab == want);
    }
}

/* A song guide rides a latent upscale beside a keyframe: its latents do not depend on the size,
 * so it is encoded once, before the prompt, with the keyframe's small picture; only the keyframe
 * is encoded again after the upscale. */
TEST(a_song_guide_is_encoded_once_under_an_upscale) {
    VideoFixture f;
    f.build_upscale();
    CHECK_OK(f.start_refs());
    std::string why;
    auto r = f.req_up();
    r->refs.push_back(keyframe_up());
    gen::VideoRefMedia song = sound(gen::VideoRefMedia::GUIDE_AUDIO, "guide_audio", 1, 1600);
    song.frame = 1;
    r->refs.push_back(song);
    CHECK_OK(f.drv.submit(std::move(r), &why));

    const std::string kinds = f.run_passes(20, [&](int, const RadBatch* b) {
        if (b->gen == RAD_GEN_PASS_VSTEP) {
            /* The keyframe, then the guide: 2 latents from frame 1 of 3. */
            CHECK_EQ(b->vgen_b->ref_tab[1], 2);
            const int32_t want[6] = { 0, 1, 0, 1, 0, 2 };
            for (int k = 0; k < 6; ++k) CHECK_EQ(b->vgen_b->ref_tab[2 + k], want[k]);
        }
    }, 10);
    CHECK_EQ(kinds, std::string("EgCSSUESAD"));
}

/* A song guide outside the video, a second one, or one without the audio encoder is refused at
 * submit, by name. */
TEST(a_song_guide_the_model_cannot_take_is_refused) {
    auto song = [](int32_t frame) {
        gen::VideoRefMedia m = sound(gen::VideoRefMedia::GUIDE_AUDIO, "guide_audio", 1, 800);
        m.frame = frame;
        return m;
    };
    VideoFixture f;
    f.build();
    CHECK_OK(f.start_refs());
    auto r = f.req(2);
    r->refs.push_back(song(5));
    f.submit_refused(std::move(r), "outside the video's 5 frames");
    r = f.req(2);
    r->refs.push_back(song(0));
    r->refs.push_back(song(1));
    f.submit_refused(std::move(r), "one song guide");

    VideoFixture g;
    g.build();
    CHECK_OK(g.start_refs(false));
    r = g.req(2);
    r->refs.push_back(song(0));
    g.submit_refused(std::move(r), "guide_audio");
}

/* Media the model cannot condition on are refused at submit, by name. */
TEST(references_the_model_cannot_take_are_refused) {
    VideoFixture plain;
    plain.build();
    CHECK_OK(plain.start());
    auto r = plain.req();
    r->refs.push_back(picture(gen::VideoRefMedia::VIDEO, "ref_video_1", 1));
    plain.submit_refused(std::move(r), "conditions on no reference media");

    VideoFixture f;
    f.build();
    with_tower(f, 16);
    CHECK_OK(f.start_refs());
    r = f.req();
    r->refs.push_back(picture(gen::VideoRefMedia::IMAGE, "ref_image_1", 1));
    f.submit_refused(std::move(r), "does not show it");
    r = f.req();
    r->tokens = { 1, 2, 3 };
    r->refs.push_back(picture(gen::VideoRefMedia::IMAGE, "ref_image_1", 1));
    r->media = picture_media(6, 3);
    f.submit_refused(std::move(r), "past the end");
    r = f.req();
    r->refs.push_back(picture(gen::VideoRefMedia::VIDEO, "ref_video_4", 4));
    f.submit_refused(std::move(r), "takes 3");
    r = f.req();
    r->refs.push_back(picture(gen::VideoRefMedia::IMAGE, "ref_image_1", 1, 24, 16));
    r->media = picture_media(6, 0);
    f.submit_refused(std::move(r), "ref_image_1");
    r = f.req(2);
    r->refs.push_back(picture(gen::VideoRefMedia::LAST_FRAME, "last_frame", 2));
    f.submit_refused(std::move(r), "not the video's size");

    VideoFixture g;
    g.build();
    CHECK_OK(g.start_refs(false));
    r = g.req();
    r->refs.push_back(sound(gen::VideoRefMedia::AUDIO, "ref_audio_1", 1, 800));
    g.submit_refused(std::move(r), "ref_audio_1");

    VideoFixture h;
    h.build();
    with_tower(h, 4);
    CHECK_OK(h.start_refs());
    r = h.req();
    r->tokens = { 1, 700, 701, 2, 3 };
    r->refs.push_back(picture(gen::VideoRefMedia::IMAGE, "ref_image_1", 1));
    r->media = picture_media(6, 1);
    h.submit_refused(std::move(r), "at most 4");
}

TEST(unipc_stages_wan_timesteps_and_coefficients_for_each_video_step) {
    VideoFixture f;
    f.build();
    f.disable_audio();
    auto& d = f.prog.video_gen;
    d.shift_video = 5;
    d.default_steps = 4;
    d.sched_kind = RAD_VIDEO_SCHEDULE_UNIPC;
    REQUIRE_EQ(f.start(), RAD_OK);

    std::string why;
    auto euler = f.req();
    euler->sampler = RAD_SAMPLER_EULER;
    f.submit_refused(std::move(euler), "sampler");
    auto request = f.req();
    REQUIRE_EQ(f.drv.submit(std::move(request), &why), RAD_OK);
    const int32_t expected_times[] = { 999, 937, 833, 624 };
    const auto sched = gen::video_schedule(d, 4);
    REQUIRE_EQ(sched.steps, 4);
    REQUIRE_EQ(sched.unipc.size(), 4u);
    const RadBatch* pass = f.drv.next(0);
    REQUIRE(pass && pass->gen == RAD_GEN_PASS_VCOND);
    for (int i = 0; i < 4; ++i) {
        CHECK_EQ(pass->vgen_b->t_video[i], static_cast<float>(expected_times[i]));
        CHECK_EQ(pass->vgen_b->t_audio[i], 0.0f);
    }
    CHECK_OK(f.drv.done());
    for (int i = 0; i < 4; ++i) {
        pass = f.drv.next(i + 1);
        REQUIRE(pass && pass->gen == RAD_GEN_PASS_VSTEP);
        const RadVideoGenBatch& batch = *pass->vgen_b;
        CHECK_EQ(batch.sampler, RAD_SAMPLER_UNIPC);
        CHECK_EQ(batch.sched[0], static_cast<float>(expected_times[i]));
        CHECK_EQ(batch.sched[1], sched.sig_v[i]);
        CHECK_EQ(batch.sched[2], sched.sig_v[i + 1]);
        float coefficients[rad_unipc::COUNT];
        sched.unipc[i].coefficients(coefficients);
        for (int k = 0; k < rad_unipc::COUNT; ++k)
            CHECK_EQ(batch.sched[RAD_VIDEO_UNIPC_COEFF_OFFSET + k], coefficients[k]);
        CHECK_OK(f.drv.done());
    }
}


TEST(a_causal_video_decoder_can_trim_only_the_first_chunk) {
    VideoFixture f;
    f.build();
    auto& d = f.prog.video_gen;
    d.frames_per_chunk = 4;
    d.frames_tail = -3;
    d.latents_tail = 0;
    d.dec_latents = 1;
    REQUIRE_EQ(f.start(), RAD_OK);

    for (const int chunks : {1, 3}) {
        auto r = f.req(chunks);
        auto ticket = r->ticket;
        std::string why;
        REQUIRE_EQ(f.drv.submit(std::move(r), &why), RAD_OK);
        const int frames = 4 * chunks - 3;
        CHECK_EQ(ticket->frames.load(), frames);
        f.run_passes(12, [&](int, const RadBatch* b) {
            if (b->gen == RAD_GEN_PASS_VDECODE) {
                const auto& v = *b->vgen_b;
                CHECK_EQ(v.n_frames_out, v.chunk == 0 ? 1 : 4);
                CHECK_EQ(v.geom_d[RAD_VGEOM_CHUNK_LAT0], v.chunk);
                CHECK_EQ(f.drv.readbacks().front().bytes, v.n_frames_out * 64 * 32 * 3);
            }
        }, 1);
        CHECK_EQ(ticket->status(), RAD_OK);
        gen::VideoEvent e;
        bool timeout = false;
        int n = 0;
        while (ticket->next(&e, 0, &timeout)) {
            if (e.kind != gen::VideoEvent::FRAMES) continue;
            CHECK_EQ(e.first, n);
            n += e.n;
        }
        CHECK_EQ(n, frames);
    }
}

/* Audit 53 (2cd21c5b): VideoDriver::predicted_chunks() via VCOND duration_out readback must
 * clamp huge/non-finite log_seconds cleanly without signed int64_t overflow UB. */
TEST(predicted_chunks_clamps_huge_and_nonfinite_log_seconds_without_ub) {
    const float pinf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    struct Case { float log_sec; int32_t want_min_frames; int32_t want_max_frames; };
    /* 4 fps, 2 frames/chunk + 1, 1..3 chunks (3..7 frames), duration_min=0.5s, duration_max=2.0s.
     * Huge/non-finite log_seconds MUST clamp to the valid [3, 7] frame window without int64 UB. */
    const Case cases[] = {
        { (float)std::log(1e25), 7, 7 }, /* huge finite exp(log_sec) clamps to hi -> 7 frames */
        { 1e30f, 7, 7 },                 /* exp(1e30) == +Inf -> clamps to hi -> 7 frames */
        { pinf,  7, 7 },                 /* +Inf -> clamps to hi -> 7 frames */
        { -pinf, 3, 3 },                 /* -Inf -> exp(-Inf)=0 <= duration_min -> lo -> 3 frames */
        { qnan,  3, 7 },                 /* NaN -> safe non-finite clamp within [3, 7] */
    };
    for (const Case& c : cases) {
        VideoFixture f;
        f.build();
        f.prog.video_gen.duration_out = 3;
        f.prog.video_gen.duration_dtype = RAD_F32;
        f.prog.video_gen.duration_min = 0.5;
        f.prog.video_gen.duration_max = 2.0;
        REQUIRE_EQ(f.start(), RAD_OK);
        std::string why;
        auto r = f.req(0);
        auto t = r->ticket;
        REQUIRE_EQ(f.drv.submit(std::move(r), &why), RAD_OK);
        const RadBatch* b = f.drv.next(0);
        REQUIRE(b != nullptr && b->gen == RAD_GEN_PASS_VCOND);
        REQUIRE_EQ(f.drv.readbacks().size(), (size_t)1);
        *static_cast<float*>(f.drv.readbacks()[0].host) = c.log_sec;
        REQUIRE_EQ(f.drv.done(), RAD_OK);
        const int32_t fr = t->frames.load();
        CHECK(fr >= c.want_min_frames && fr <= c.want_max_frames);
    }
}

/* Audit 53/54 (2cd21c5b, 34239673): concurrent HTTP reader polling VideoTicket atomic geometry
 * while driver thread publishes shaped fields must be 100% race-free under TSan. */
TEST(video_ticket_atomic_geometry_is_race_free_under_concurrent_readers) {
    gen::VideoTicket t;
    std::atomic<bool> stop{ false };
    std::thread reader([&] {
        int seen = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const int w = t.width.load(std::memory_order_acquire);
            const int h = t.height.load(std::memory_order_acquire);
            const int fr = t.frames.load(std::memory_order_acquire);
            if (w > 0 && h > 0 && fr > 0) ++seen;
        }
        CHECK(seen >= 0);
    });
    for (int i = 1; i <= 500; ++i) {
        t.width.store(64 * (1 + (i % 4)), std::memory_order_release);
        t.height.store(64 * (1 + (i % 3)), std::memory_order_release);
        t.frames.store(8 * (1 + (i % 5)), std::memory_order_release);
    }
    stop.store(true, std::memory_order_release);
    reader.join();
    CHECK(t.width.load() > 0 && t.height.load() > 0 && t.frames.load() > 0);
}

/* Rolling-window long video: partitions chunks > max_chunks into overlapping windows, runs a
 * full VCOND once and tables-only VCOND on continuation windows, carries clean tail latents into
 * step 0 and blends them on the final step, advances seeds deterministically, preserves the VAE
 * stitch boundary across windows, crossfades PCM audio over the overlap midpoint, and emits exact
 * total frame and audio sample counts. */
TEST(rolling_windows_chain_latents_crossfade_audio_and_keep_exact_duration) {
    VideoFixture f;
    f.build();
    f.prog.ctx.max_tok = 512;
    f.prog.video_long.max_long_chunks = 8;
    f.prog.video_long.long_overlap_chunks = 1;
    CHECK_OK(f.start_refs());

    /* Above max_long_chunks is refused. */
    f.submit_refused(f.req(9), "chunks");

    std::string why;
    auto r = f.req(6, 3);  /* 6 chunks -> 13 frames, 2 steps per window; max_chunks=3, ov=1 -> 3 windows */
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    CHECK_EQ(t->frames.load(), 13);

    int n_cond_full = 0, n_cond_tables = 0;
    int n_copy_passes = 0, n_blend_passes = 0;
    int n_chunk_first = 0, n_chunk_last = 0;
    int n_windows = 0;
    std::vector<uint32_t> step_seeds;
    int32_t prev_step = -1;
    f.run_passes(80, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        REQUIRE(V != nullptr);
        const RadVideoGenCont* W = &rad::VideoGenPass::of(V)->cont;
        if (b->gen == RAD_GEN_PASS_VCOND) {
            if (W->cond_tables_only) ++n_cond_tables;
            else ++n_cond_full;
            ++n_windows;
        } else if (b->gen == RAD_GEN_PASS_VSTEP) {
            const int win = n_windows - 1;
            if (V->step == 0) step_seeds.push_back(V->seed[0]);
            if (win == 0) {
                CHECK_EQ(W->cont_has_cond, 0);
                CHECK_EQ(W->cont_copy_v, 0);
                CHECK_EQ(W->cont_blend_v, 0);
            } else {
                CHECK_EQ(W->cont_has_cond, 1);
                CHECK_EQ(V->ref_tab[1], 1);
                CHECK_EQ(V->ref_tab[2], 0);      /* frame 0 continuation keyframe */
                CHECK(V->ref_tab[3] > 0);        /* ov_lat video latents */
                CHECK(V->ref_tab[4] > 0);        /* ov_aud audio latents */
                if (V->step == 0) {
                    ++n_copy_passes;
                    CHECK(W->cont_copy_v > 0);
                    CHECK(W->cont_copy_a > 0);
                    CHECK_EQ(W->cont_blend_v, 0);
                } else {
                    ++n_blend_passes;
                    CHECK_EQ(W->cont_copy_v, 0);
                    CHECK(W->cont_blend_v > 0);
                    CHECK(W->cont_blend_a > 0);
                    REQUIRE(W->cont_weights != nullptr);
                    CHECK(W->cont_weights[0] < W->cont_weights[W->cont_blend_v - 1]);
                }
            }
            prev_step = V->step;
        } else if (b->gen == RAD_GEN_PASS_VDECODE) {
            if (V->geom_d[RAD_VGEOM_CHUNK_FIRST]) ++n_chunk_first;
            if (V->geom_d[RAD_VGEOM_CHUNK_LAST]) ++n_chunk_last;
        }
    }, 100);
    (void)prev_step;
    CHECK(n_windows >= 2);
    CHECK_EQ(n_cond_full, 1);
    CHECK_EQ(n_cond_tables, n_windows - 1);
    CHECK_EQ(n_copy_passes, n_windows - 1);
    CHECK_EQ(n_blend_passes, n_windows - 1);
    CHECK_EQ(n_chunk_first, 1);
    CHECK_EQ(n_chunk_last, 1);
    CHECK_EQ(t->steps.load(), n_windows * 2);
    REQUIRE_EQ(step_seeds.size(), (size_t)n_windows);
    for (int w = 0; w < n_windows; ++w) CHECK_EQ(step_seeds[(size_t)w], (uint32_t)(7 + w));

    gen::VideoEvent e;
    bool to = false;
    int32_t next_frame = 0;
    int32_t last_step = 0;
    size_t total_audio = 0;
    while (t->next(&e, 0, &to)) {
        if (e.kind == gen::VideoEvent::STEP) {
            CHECK(e.steps_done == last_step + 1);
            last_step = e.steps_done;
        } else if (e.kind == gen::VideoEvent::AUDIO) {
            total_audio += e.samples.size();
        } else if (e.kind == gen::VideoEvent::FRAMES) {
            CHECK_EQ(e.first, next_frame);
            next_frame += e.n;
        }
    }
    CHECK_EQ(last_step, n_windows * 2);
    CHECK_EQ(next_frame, 13);
    /* 13 frames at 4 fps, 800 Hz stereo = 13 * 200 * 2 = 5200 interleaved floats. */
    CHECK_EQ(total_audio, (size_t)(13 * 200 * 2));
    CHECK_EQ(t->status(), (int)RAD_OK);
}

/* Rolling windows carry reference media across every window (encoded once), pin first_frame on
 * window 0 only, pin last_frame on the final window only, and slice guide_audio per window. */
TEST(rolling_windows_keep_refs_pin_endpoints_and_slice_guide_audio) {
    VideoFixture f;
    f.build();
    f.prog.ctx.max_tok = 512;
    f.prog.video_long.max_long_chunks = 6;
    f.prog.video_long.long_overlap_chunks = 1;
    f.prog.video_long.keyframes_with_refs = 1;
    with_tower(f, 16);
    CHECK_OK(f.start_refs());

    std::string why;
    auto r = f.req(5, 2);   /* 5 chunks -> 11 frames -> 2 windows: [0..3) and [2..5) */
    r->tokens = { 1, 700, 701, 2, 3 };
    r->refs.push_back(picture(gen::VideoRefMedia::IMAGE, "ref_image_1", 1));
    r->refs.push_back(picture(gen::VideoRefMedia::FIRST_FRAME, "first_frame", 2, 64, 32));
    r->refs.push_back(picture(gen::VideoRefMedia::LAST_FRAME, "last_frame", 3, 64, 32));
    gen::VideoRefMedia song = sound(gen::VideoRefMedia::GUIDE_AUDIO, "guide_audio", 1, 2400);
    song.frame = 1;   /* starts at frame 1, spans well into window 1 (starts at frame 4) */
    r->refs.push_back(song);
    r->media = picture_media(6, 1);
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));

    int ref_img_enc = 0, kf_enc = 0, guide_enc = 0;
    int win = -1;
    std::vector<std::vector<int32_t>> win_tabs;
    f.run_passes(60, [&](int, const RadBatch* b) {
        const RadVideoGenBatch* V = b->vgen_b;
        if (b->gen == RAD_GEN_PASS_VENCODE) {
            if (V->enc_kind == RAD_ENC_IMAGE) ++ref_img_enc;
            if (V->enc_kind == RAD_ENC_KEYFRAME) ++kf_enc;
        } else if (b->gen == RAD_GEN_PASS_AENCODE && V->enc_kind == RAD_ENC_GUIDE) {
            ++guide_enc;
        } else if (b->gen == RAD_GEN_PASS_VCOND) {
            ++win;
        } else if (b->gen == RAD_GEN_PASS_VSTEP && V->step == 0) {
            const int32_t nr = V->ref_tab[0], nk = V->ref_tab[1];
            const size_t n = (size_t)(2 + 6 * nr + 3 * nk);
            win_tabs.emplace_back(V->ref_tab, V->ref_tab + n);
        }
    }, 10);

    CHECK_EQ(ref_img_enc, 1);   /* reference image encoded once on window 0 */
    CHECK_EQ(kf_enc, 2);        /* first_frame on window 0, last_frame on final window */
    CHECK_EQ(guide_enc, 2);     /* guide_audio encoded for window 0 and sliced for window 1 */
    REQUIRE_EQ(win_tabs.size(), (size_t)2);
    /* Window 0: 1 ref_image + 2 keyframes (first_frame at 0, guide_audio at 1); NO last_frame. */
    CHECK_EQ(win_tabs[0][0], 1);
    CHECK_EQ(win_tabs[0][1], 2);
    CHECK_EQ(win_tabs[0][2 + 6 + 0], 0);   /* first_frame at frame 0 */
    CHECK_EQ(win_tabs[0][2 + 6 + 1], 1);   /* video_t = 1 */
    CHECK_EQ(win_tabs[0][2 + 6 + 3], 1);   /* guide_audio at frame 1 */
    /* Window 1: 1 ref_image + 3 keyframes (continuation at 0, last_frame at 6, guide_audio at 0). */
    CHECK_EQ(win_tabs[1][0], 1);
    CHECK_EQ(win_tabs[1][1], 3);
    CHECK_EQ(win_tabs[1][2 + 6 + 0], 0);   /* continuation at frame 0 */
    CHECK(win_tabs[1][2 + 6 + 1] > 1);     /* multi-frame video continuation */
    CHECK_EQ(win_tabs[1][2 + 6 + 2], 0);   /* guide_audio covers frame 0 -> cont audio dropped */
    CHECK_EQ(win_tabs[1][2 + 6 + 3], 6);   /* last_frame pinned at window 1's last frame (3 chunks -> 7 frames) */
    CHECK_EQ(win_tabs[1][2 + 6 + 4], 1);
    CHECK_EQ(win_tabs[1][2 + 6 + 6], 0);   /* sliced guide_audio starts at window 1's frame 0 */
    CHECK(win_tabs[1][2 + 6 + 8] > 0);
    CHECK_EQ(t->status(), (int)RAD_OK);
}

/* Rolling windows with latent upscale upscale window 0 only: a continuation window runs at the full
 * size throughout, conditioned on the previous window's final latents. */
TEST(rolling_windows_upscale_only_the_first_window) {
    VideoFixture f;
    f.build_upscale();
    f.prog.ctx.max_tok = 512;
    f.prog.video_long.max_long_chunks = 6;
    f.prog.video_long.long_overlap_chunks = 1;
    CHECK_OK(f.start_refs());

    std::string why;
    auto r = f.req_up(5, 4, 2.0, 64);  /* 4 sigma points -> 3 steps: 2 small + 1 refine on window 0 */
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));

    int win = -1, upscales = 0, full_steps = 0, copies = 0;
    int32_t full_h = 0;
    f.run_passes(60, [&](int, const RadBatch* b) {
        const RadVideoGenCont* W = &rad::VideoGenPass::of(b->vgen_b)->cont;
        if (b->gen == RAD_GEN_PASS_VCOND) {
            ++win;
        } else if (b->gen == RAD_GEN_PASS_VUPSCALE) {
            CHECK_EQ(win, 0);
            full_h = b->vgen_b->geom.lat_h;
            ++upscales;
        } else if (b->gen == RAD_GEN_PASS_VSTEP && win > 0) {
            CHECK_EQ(b->vgen_b->geom.lat_h, full_h);
            ++full_steps;
            if (W->cont_copy_v > 0) ++copies;
        }
    }, 10);
    CHECK_EQ(win, 1);
    CHECK_EQ(upscales, 1);
    CHECK_EQ(full_steps, 3);   /* all 3 steps of window 1 at the full size */
    CHECK_EQ(copies, 1);
    CHECK_EQ(t->steps.load(), 6);
    CHECK_EQ(t->status(), (int)RAD_OK);
}

/* Cancelling a multi-window job mid-flight stops cleanly and releases the lane. */
TEST(rolling_windows_stop_cleanly_when_cancelled_between_windows) {
    VideoFixture f;
    f.build();
    f.prog.ctx.max_tok = 512;
    f.prog.video_long.max_long_chunks = 6;
    f.prog.video_long.long_overlap_chunks = 1;
    CHECK_OK(f.start_refs());

    std::string why;
    auto r = f.req(5, 2);
    auto t = r->ticket;
    CHECK_OK(f.drv.submit(std::move(r), &why));
    int passes = 0;
    for (int i = 0; i < 30; ++i) {
        const RadBatch* b = f.drv.next(i);
        if (!b) break;
        ++passes;
        f.answer(0);
        if (b->gen == RAD_GEN_PASS_VDECODE) t->cancel.store(true);
        CHECK_OK(f.drv.done());
    }
    CHECK(passes > 0 && passes < 10);
    CHECK_EQ(t->status(), (int)RAD_E_CANCELLED);
    CHECK(f.drv.next(100) == nullptr);
    /* Lane and encode lock are free for a subsequent job. */
    auto r2 = f.req(2, 2);
    auto t2 = r2->ticket;
    CHECK_OK(f.drv.submit(std::move(r2), &why));
    f.run_passes(20, [&](int, const RadBatch*) {}, 1);
    CHECK_EQ(t2->status(), (int)RAD_OK);
}

RAD_TEST_MAIN()
