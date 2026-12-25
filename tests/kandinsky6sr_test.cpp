/* kandinsky6sr_test.cpp -- the Kandinsky 6.0 Video SR plugin (arch/kandinsky6sr) end to end on
 * the host: tests/gen/mkkandinsky6srgolden.py's tiny random pipeline, read through rad-convert's
 * checkpoint reader (which bakes the PiFlow steps), declared through the real builder and run by
 * libref through a clip's encode, step and decode passes. Each stage starts from the bf16
 * pipeline's input to it and is held to that pipeline's own error against the float64 run. */
#include "rad_test.h"
#define RAD_ARCH_NO_EXPORTS
#include "../arch/kandinsky6sr/kandinsky6sr.cpp"

#include "build/rad_build.h"
#include "device/device.h"
#include "format/checkpoint.h"
#include "plugin/registry.h"
#include "rad_core.h"
#include "runtime/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace rad;

namespace {

constexpr int kFrames = 5, kSide = 128, kLatTok = 2 * 8 * 8;
constexpr int64_t kLat = int64_t(kLatTok) * 64, kVideo = int64_t(kFrames) * kSide * kSide * 3;

const std::string kDir = std::string(RAD_GOLDEN_FIXTURES) + "/kandinsky6sr_tiny";

/* Every declared weight resolved through the checkpoint (maps and baked tables included), in the
 * form its kernel reads it. */
int load_weights(Checkpoint& ck, Program& prog, RadStream stream, std::vector<void*>* owned) {
    for (size_t i = 1; i < prog.weights.size(); ++i) {
        WeightInfo& w = prog.weights[i];
        CkptWeight cw;
        std::string why;
        RAD_TRY(ckpt_resolve(ck, prog, w.name, false, &cw, &why));
        std::vector<float> rows(size_t(cw.rows * cw.cols));
        RAD_TRY(ckpt_rows_f32(cw, 0, cw.rows, rows.data(), &why));
        const RadKernelInfo* ki = weight_layout_kernel(prog, w);
        const uint32_t dt = ki ? w.decl.dtype : w.stored_dtype;
        if (dt != RAD_BF16 && dt != RAD_F32) return RAD_E_DTYPE;
        std::vector<uint8_t> bytes(rows.size() * (dt == RAD_F32 ? 4 : 2));
        for (size_t k = 0; k < rows.size(); ++k) {
            if (dt == RAD_F32) std::memcpy(&bytes[4 * k], &rows[k], 4);
            else reinterpret_cast<uint16_t*>(bytes.data())[k] = rad_f32_to_bf16(rows[k]);
        }
        std::vector<uint8_t> laid;
        if (ki) {
            if (w.n_sel != 1 || !ki->relayout) return RAD_E_STATE;
            const Resolved& res = prog.ops[size_t(w.lay_op)].bands[size_t(w.lay_band)].dom[w.lay_dom];
            RadTensor planes[RAD_ENC_MAX_PLANES];
            weight_planes(w, planes);
            planes[0].data = bytes.data();
            laid.resize(size_t(w.stored_bytes));
            RAD_TRY(ki->relayout(res.geom.params(), res.geom.n_params(), w.lay_operand, &w.enc, w.sel, planes,
                                 w.n_sel, laid.data(), w.stored_bytes));
            bytes.swap(laid);
        }
        if (int64_t(bytes.size()) != w.stored_bytes) return RAD_E_SHAPE;
        void* p = rad_dev_alloc(w.stored_bytes, RAD_MEM_DEVICE);
        if (!p) return RAD_E_NOMEM;
        owned->push_back(p);
        RAD_TRY(rad_memcpy_async(p, bytes.data(), w.stored_bytes, stream));
        RAD_TRY(rad_stream_sync(stream));
        w.ptr = p;
    }
    return RAD_OK;
}

/* Within 25% of the bf16 pipeline's relative RMS error against float64, and 50% of its largest.
 * The steps need the margin: their modulation tables and gated adds round to bf16 where the
 * pipeline keeps f32 (about 12% at this size). */
void check_spread(const char* what, const std::vector<float>& native, const float* precise,
                  const uint16_t* upstream, size_t n) {
    double native_sum = 0, upstream_sum = 0, signal = 0, native_max = 0, upstream_max = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = native[i] - precise[i], u = rad_bf16_to_f32(upstream[i]) - precise[i];
        REQUIRE(std::isfinite(a));
        native_sum += a * a;
        upstream_sum += u * u;
        signal += double(precise[i]) * precise[i];
        native_max = std::max(native_max, std::abs(a));
        upstream_max = std::max(upstream_max, std::abs(u));
    }
    const double native_rel = std::sqrt(native_sum / signal), upstream_rel = std::sqrt(upstream_sum / signal);
    std::printf("  %s versus float64: native max %.4g relative %.4g, bf16 pipeline max %.4g relative %.4g\n", what,
                native_max, native_rel, upstream_max, upstream_rel);
    CHECK(native_rel <= 1.25 * upstream_rel);
    CHECK(native_max <= 1.5 * upstream_max);
}

std::vector<float> read_bf16(Ctx& ctx, rad_buf b, size_t n) {
    std::vector<uint16_t> raw(n);
    if (rad_memcpy_async(raw.data(), ctx.buf_ptr(b), int64_t(n * 2), ctx.stream()) < 0 ||
        rad_stream_sync(ctx.stream()) < 0)
        return {};
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = rad_bf16_to_f32(raw[i]);
    return out;
}

/* A stage's input replaced by the bf16 pipeline's, so a stage is judged on its own error. */
void write_bf16(Ctx& ctx, rad_buf b, const uint16_t* src, size_t n) {
    REQUIRE_OK(rad_memcpy_async(ctx.buf_ptr(b), src, int64_t(n * 2), ctx.stream()));
    REQUIRE_OK(rad_stream_sync(ctx.stream()));
}

}  // namespace

TEST(kandinsky6sr_window_geometry) {
    int32_t g[25];
    const int64_t clip[] = {6, 256, 384, 3};
    REQUIRE_EQ(k6sr::encode_geom(RAD_GEN_PASS_VENCODE, clip, g, 25), int64_t(25));
    CHECK_EQ(g[0], 6);
    CHECK_EQ(g[1], 16);
    CHECK_EQ(g[2], 24);
    CHECK_EQ(g[3], 0);
    CHECK_EQ(g[23], 9);
    CHECK_EQ(g[24], 3);
    const int64_t still[] = {1, 128, 128, 3};
    REQUIRE_EQ(k6sr::encode_geom(RAD_GEN_PASS_VENCODE, still, g, 25), int64_t(25));
    CHECK_EQ(g[0], 1);
    CHECK_EQ(g[23], 5);
    CHECK_EQ(g[24], 2);
    /* NABLA's 8 x 8 latent tiles need pixel sides of 128. */
    const int64_t odd[] = {5, 128, 144, 3};
    CHECK(k6sr::encode_geom(RAD_GEN_PASS_VENCODE, odd, nullptr, 0) < 0);
}

TEST(kandinsky6sr_clip_parity) {
    NEED_ARTIFACT(kDir + "/model_index.json");
    const std::string golden = read_file(std::string(RAD_GOLDEN_FIXTURES) + "/kandinsky6sr_golden.bin");
    REQUIRE_EQ(golden.size(), size_t((2 * kLat + kVideo) * 6));

    Checkpoint ck;
    REQUIRE_OK(ck.open(kDir));
    REQUIRE_EQ(ck.meta().arch, std::string("kandinsky6sr"));
    ck.meta().set("restoration.tile_side", std::to_string(kSide));
    /* Declared for a longer clip than it runs, as a server declares for its largest window. */
    ck.meta().set("restoration.clip_frames", std::to_string(kFrames + 4));
    ck.meta().finish();

    Registry reg;
    REQUIRE(reg.load_plugin(home() + "/kernels/libref.so", 0) >= 0);
    RadBuildCtx bc{};
    bc.world_size = 1;
    bc.max_seqs = 1;
    bc.max_tok = kLatTok + 8 * 8;
    bc.scope = "";
    Builder b(reg, ck.meta().m, bc);
    REQUIRE_OK(k6sr::declare(&b, &ck.meta().m, &bc));
    REQUIRE(b.finish() >= 0);
    Program prog = std::move(b.program());

    RadStream stream = nullptr;
    REQUIRE_OK(rad_stream_create(&stream, 0));
    std::vector<void*> owned;
    REQUIRE_OK(load_weights(ck, prog, stream, &owned));
    Ctx ctx;
    CtxDesc cd;
    cd.program = &prog;
    cd.arch_step = &k6sr::step;
    cd.record_passes = false;
    REQUIRE(ctx.init(cd) >= 0);
    for (size_t i = 1; i < prog.ops.size(); ++i) REQUIRE(ctx.set_op_domain(rad_op(i), RAD_DOMAIN_HOST) >= 0);

    /* mkkandinsky6srgolden.py's clip_bytes, as the driver stages it: f32 0..255. */
    std::vector<float> pixels(static_cast<size_t>(kVideo));
    for (int t = 0, k = 0; t < kFrames; ++t)
        for (int i = 0; i < kSide; ++i)
            for (int j = 0; j < kSide; ++j)
                for (int c = 0; c < 3; ++c, ++k)
                    pixels[size_t(k)] = float((3 * i + 5 * j + 37 * t + 85 * c + (7 * i * j + 13 * t) % 23 * 3) % 256);
    const uint32_t seed[4] = {7, 0, 7, 0x80000000u};
    RadVideoGenBatch video{};
    /* The second of a longer clip's windows, as the restoration driver numbers them. */
    video.chunk = 1;
    video.n_chunks = 2;
    video.enc_pixels = pixels.data();
    video.enc_frames = kFrames;
    video.enc_height = video.enc_width = kSide;
    video.seed = seed;
    video.geom.frames = kFrames;
    video.geom.lat_frames = 2;
    video.geom.lat_h = video.geom.lat_w = 8;
    RadBatch batch{};
    batch.n_seq = 1;
    batch.vgen_b = &video;

    const k6sr::Model& m = k6sr::g_model[0];
    const char* at = golden.data();
    auto next = [&](size_t n) {
        const auto* precise = reinterpret_cast<const float*>(at);
        const auto* upstream = reinterpret_cast<const uint16_t*>(at + 4 * n);
        at += 6 * n;
        return std::make_pair(precise, upstream);
    };
    batch.gen = RAD_GEN_PASS_VENCODE;
    REQUIRE_OK(ctx.run_step(&batch));
    auto [lq, lq_up] = next(size_t(kLat));
    check_spread("encoded latent", read_bf16(ctx, m.enc.latent, size_t(kLat)), lq, lq_up, size_t(kLat));
    write_bf16(ctx, m.enc.latent, lq_up, size_t(kLat));
    batch.gen = RAD_GEN_PASS_VSTEP;
    batch.n_tok = kLatTok;
    REQUIRE_OK(ctx.run_step(&batch));
    auto [x, x_up] = next(size_t(kLat));
    check_spread("sample after both steps", read_bf16(ctx, m.b_x, size_t(kLat)), x, x_up, size_t(kLat));
    write_bf16(ctx, m.b_x, x_up, size_t(kLat));
    batch.gen = RAD_GEN_PASS_VDECODE;
    batch.n_tok = 0;
    REQUIRE_OK(ctx.run_step(&batch));
    auto [rgb, rgb_up] = next(size_t(kVideo));
    std::vector<float> decoded = read_bf16(ctx, m.dec.rgb, size_t(kVideo));
    for (float& v : decoded) v = std::clamp(v, -1.0f, 1.0f);
    check_spread("decoded clip", decoded, rgb, rgb_up, size_t(kVideo));

    ctx.shutdown();
    for (void* p : owned) rad_dev_free(p, RAD_MEM_DEVICE);
    rad_stream_destroy(stream);
}

RAD_TEST_MAIN()
