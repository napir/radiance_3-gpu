// SPDX-License-Identifier: Apache-2.0
#include "server_fakes.h"
#include "gen/restoration_driver.h"
#include "mm/media.h"
#include "mm/mp4.h"
#include "rad_device.h"
#include "rad_plugin.h"

#include <future>

namespace {

struct Bridge final : IImageFilter {
    gen::RestorationDriver& drv;
    explicit Bridge(gen::RestorationDriver& d) : drv(d) {}
    const gen::FilterInfo& info() const override { return drv.info(); }
    int submit(std::unique_ptr<gen::FilterRequest> r, std::string* why) override {
        return drv.submit(std::move(r), why);
    }
    int64_t queued() const override { return drv.queued(); }
    int64_t running() const override { return drv.running(); }
};

}  /* namespace */

TEST(images_edits_upscales_through_a_restoration_model) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    struct Stream {
        RadStream value = nullptr;
        ~Stream() { if (value) rad_stream_destroy(value); }
    } device;
    REQUIRE_EQ(rad_stream_create(&device.value, 0), RAD_OK);
    Program program;
    program.restoration = {16, 4, 1};
    gen::RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, device.value), RAD_OK);
    Bridge bridge(driver);
    Fixture fixture(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.filter_model = true;
        d.filter = &bridge;
    }});
    const json caps = json::parse(fixture.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK(caps.value("image_upscale", false));
    CHECK(caps["upscale_scales"] == json::array({1, 2, 4}));
    CHECK_EQ(caps.value("upscale_scale", 0), 4);
    CHECK_EQ(caps.value("upscale_levels", -1), 0);

    std::vector<uint8_t> pixels(12 * 7 * 3, 64), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);
    HttpRequest edit;
    edit.method = "POST";
    edit.path = "/v1/images/edits";
    edit.form = {{"model", "", "", "test-model"}, {"prompt", "", "", "ignored"},
                 {"creativity", "", "", "3"},
                 {"image", "a.png", "image/png", std::string(png.begin(), png.end())}};
    const auto refused = fixture.srv->router().dispatch(edit);
    CHECK_EQ(refused.status, 400);

    edit.form[2] = {"scale", "", "", "2"};
    auto reply = std::async(std::launch::async, [&] { return fixture.srv->router().dispatch(edit); });
    for (int i = 0; !driver.queued() && i < 200; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    for (int pass = 0; pass < 6; ++pass) {
        REQUIRE(driver.next(pass));
        if (pass % 3 == 2) {
            const auto& output = driver.readbacks().front();
            std::fill_n(static_cast<uint16_t*>(output.host), output.bytes / 2, 0);
        }
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    const auto done = reply.get();
    REQUIRE_EQ(done.status, 200);
    const json body = json::parse(done.body);
    CHECK_EQ(body["size"], "24x14");
    CHECK_EQ(body["scale"], 2);
    CHECK_EQ(body["model"], "test-model");
    CHECK_EQ(body["usage"]["tiles"], 2);
    std::vector<uint8_t> file;
    REQUIRE(base64_decode(body["data"][0]["b64_json"].get<std::string>(), &file));
    mm::Frame frame;
    REQUIRE_EQ(mm::decode_image(file.data(), file.size(), 1 << 20, &frame, &why), RAD_OK);
    CHECK_EQ(frame.w, 24);
    CHECK_EQ(frame.h, 14);

    /* A target and no scale run the smallest scale reaching it: two tiles at 2. */
    edit.form[2] = {"outscale", "", "", "1.5"};
    reply = std::async(std::launch::async, [&] { return fixture.srv->router().dispatch(edit); });
    for (int i = 0; !driver.queued() && i < 200; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    int passes = 0;
    for (; (driver.queued() || driver.running()) && passes < 100; ++passes) {
        REQUIRE(driver.next(passes));
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    CHECK_EQ(passes, 6);
    const auto smaller = reply.get();
    REQUIRE_EQ(smaller.status, 200);
    CHECK_EQ(json::parse(smaller.body)["size"], "18x11");
    CHECK_EQ(json::parse(smaller.body)["scale"], 2);
}

/* A model that restores clips states video_upscale, their frame count, the upscaled frame's side
 * bound and grid; one that restores stills only (no clip deps) or a build that cannot encode H.264
 * states none. */
TEST(a_clip_restoration_card_states_its_frame_side_and_multiple) {
    struct Clips final : IRestorationGen {
        RadRestorationDecl decl{};
        const RadRestorationDecl& info() const override { return decl; }
        int submit(gen::ClipRestorationRequest, std::string*) override { return RAD_E_STATE; }
    } clips;
    clips.decl.tile_side = 1024;
    clips.decl.latent_scale = 16;
    clips.decl.clip_frames = 21;
    Fixture fixture(Fixture::Tweak{[&](ServerOptions&, Deps& d) { d.restoration = &clips; }});
    json caps = json::parse(fixture.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK_EQ(caps.value("video_upscale", false), mm::h264_roundtrip_available());
    if (mm::h264_roundtrip_available()) {
        CHECK_EQ(caps.value("upscale_max_frames", 0), 256);
        CHECK_EQ(caps.value("upscale_max_clip_side", 0), 1024);
        CHECK_EQ(caps.value("upscale_clip_size_multiple", 0), 16);
    } else {
        CHECK(!caps.contains("upscale_max_clip_side"));
    }
    Fixture stills(Fixture::Tweak{[&](ServerOptions&, Deps&) {}});
    caps = json::parse(stills.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK(!caps.value("video_upscale", true));
    CHECK(!caps.contains("upscale_max_frames"));
    CHECK(!caps.contains("upscale_max_clip_side"));
    CHECK(!caps.contains("upscale_clip_size_multiple"));
}
/* A clip job reports the engine's passes as its progress while it runs. */
TEST(a_clip_job_reports_progress_as_passes_finish) {
    if (!mm::h264_roundtrip_available()) SKIP("H.264 unavailable");
    struct Clips final : IRestorationGen {
        RadRestorationDecl decl{};
        std::shared_ptr<gen::VideoTicket> ticket;
        const RadRestorationDecl& info() const override { return decl; }
        int submit(gen::ClipRestorationRequest r, std::string*) override {
            r.ticket->steps = 6;
            ticket = r.ticket;
            return RAD_OK;
        }
    } clips;
    clips.decl.tile_side = 64;
    clips.decl.latent_scale = 16;
    clips.decl.clip_frames = 5;
    Fixture fixture(Fixture::Tweak{[&](ServerOptions&, Deps& d) { d.restoration = &clips; }});
    std::vector<uint8_t> rgb(3 * 32 * 32 * 3, 100);
    std::string mp4, why;
    mm::Mp4Writer writer;
    REQUIRE(writer.open(32, 32, 24, 1, 0, 0, &why) >= 0);
    REQUIRE(writer.add_frames(rgb.data(), 3, &why) >= 0);
    REQUIRE(writer.finish(&mp4, &why) >= 0);
    HttpRequest create;
    create.method = "POST";
    create.path = "/v1/videos";
    create.form = {{"model", "", "", "test-model"}, {"scale", "", "", "2"},
                   {"input_reference", "clip.mp4", "video/mp4", mp4}};
    const auto created = fixture.srv->router().dispatch(create);
    REQUIRE_EQ(created.status, 200);
    REQUIRE(clips.ticket);
    const std::string path = "/v1/videos/" + json::parse(created.body)["id"].get<std::string>();
    gen::VideoEvent step;
    step.kind = gen::VideoEvent::STEP;
    step.steps_done = 3;
    clips.ticket->push(std::move(step));
    json job;
    for (int i = 0; i < 200; ++i) {
        job = json::parse(fixture.get(path.c_str()).body);
        if (job.value("progress", 0)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_EQ(job.value("progress", 0), 45);
    CHECK_EQ(job.value("steps_done", 0), 3);
    CHECK_EQ(job.value("steps_total", 0), 6);
    CHECK_EQ(job.value("phase", ""), std::string("sampling"));
    /* After the last step the clip is being decoded. */
    step = {};
    step.kind = gen::VideoEvent::STEP;
    step.steps_done = 6;
    clips.ticket->push(std::move(step));
    for (int i = 0; i < 200; ++i) {
        job = json::parse(fixture.get(path.c_str()).body);
        if (job.value("steps_done", 0) == 6) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_EQ(job.value("phase", ""), std::string("decoding"));
    clips.ticket->finish(RAD_E_CANCELLED, "the test is over");

    /* Invalid UTF-8 multipart prompt and non-finite/huge seeds are refused cleanly without
     * poisoning GET /v1/videos. */
    HttpRequest bad_utf8;
    bad_utf8.method = "POST";
    bad_utf8.path = "/v1/videos";
    bad_utf8.form = {{"model", "", "", "test-model"},
                     {"prompt", "", "", std::string("\xff\xfe", 2)},
                     {"input_reference", "clip.mp4", "video/mp4", mp4}};
    CHECK_EQ(fixture.srv->router().dispatch(bad_utf8).status, 400);
    CHECK_EQ(fixture.get("/v1/videos").status, 200);

    for (const char* bad_seed : {"inf", "-inf", "nan", "1e30"}) {
        HttpRequest bad_s;
        bad_s.method = "POST";
        bad_s.path = "/v1/videos";
        bad_s.form = {{"model", "", "", "test-model"},
                      {"seed", "", "", bad_seed},
                      {"input_reference", "clip.mp4", "video/mp4", mp4}};
        CHECK_EQ(fixture.srv->router().dispatch(bad_s).status, 400);
    }
}
RAD_TEST_MAIN()
