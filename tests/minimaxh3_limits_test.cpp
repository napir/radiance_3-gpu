/* Deployment bounds without allocating weights or touching a GPU. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/minimaxh3/minimaxh3.cpp"
#include "../arch/minimaxh3/rad_ref2va_pack.cpp"
#include "../arch/minimaxh3/rad_vae_geom.cpp"

TEST(h3_output_limits_cover_every_accepted_canvas) {
    using namespace minimaxh3;
    for (const int64_t requested : {int64_t(256 * 256), int64_t(864 * 480), int64_t(kMaxArea), INT64_MAX}) {
        const int64_t area = video_area(requested);
        REQUIRE(area <= kMaxArea);
        const int64_t cap = max_tiles(area);
        REQUIRE(cap > 0);
        for (int64_t width = kMinSide; width <= area / kMinSide; width += kMult) {
            for (int64_t height = kMinSide; height <= area / width; height += kMult) {
                if (!size_ok(width, height, area)) continue;
                CHECK(tiles_of(height / kScale, width / kScale) <= cap);
                CHECK((height / kMult) * (width / kMult) * max_lat_frames() <= max_video_rows(area));
            }
        }
    }
    CHECK_EQ(video_area(0), kMaxArea);
    CHECK_EQ(video_area(-1), kMaxArea);
    CHECK(max_tiles(864 * 480) < max_tiles(kMaxArea));
}

TEST(h3_shorter_clips_reduce_the_required_step_budget) {
    using namespace minimaxh3;
    for (int64_t chunks = kMinChunks; chunks < kMaxChunks; ++chunks)
        CHECK(max_step_rows(864 * 480, chunks) < max_step_rows(864 * 480, chunks + 1));
}

TEST(h3_probe_reports_deployment_bounds_and_rejects_impossible_canvases) {
    RadModelMeta meta{};
    RadArchProbe baseline{};
    REQUIRE_EQ(minimaxh3::probe(&meta, &baseline), RAD_OK);
    CHECK_EQ(baseline.ar_slots_bounded, 1);
    CHECK_EQ(baseline.gen_video, 1);
    CHECK(baseline.gen_rows > 0);
    RadArchProbe capped{};
    capped.gen_max_pixels = 864 * 480;
    REQUIRE_EQ(minimaxh3::probe(&meta, &capped), RAD_OK);
    CHECK(capped.gen_rows < baseline.gen_rows);
    // The planner must cover complete video passes, independently of tensor-parallel rank count.
    CHECK(capped.gen_rows >= minimaxh3::max_tiles(864 * 480) * minimaxh3::kPeriod);
    CHECK(capped.gen_rows >= minimaxh3::max_step_rows(864 * 480));
    for (const int64_t area : {int64_t(1), int64_t(256 * 256 - 1)}) {
        RadArchProbe impossible{};
        impossible.gen_max_pixels = area;
        CHECK_EQ(minimaxh3::probe(&meta, &impossible), RAD_E_INVAL);
    }
    RadArchProbe excessive{};
    excessive.gen_max_pixels = INT64_MAX;
    REQUIRE_EQ(minimaxh3::probe(&meta, &excessive), RAD_OK);
    CHECK_EQ(excessive.gen_rows, baseline.gen_rows);
    CHECK_EQ(minimaxh3::probe(nullptr, &baseline), RAD_E_INVAL);
    CHECK_EQ(minimaxh3::probe(&meta, nullptr), RAD_E_INVAL);
}
namespace {
RadVideoGenDecl recorded_video{};
int recorded_video_calls = 0;
struct { int64_t max_long_chunks; int32_t long_overlap_chunks, keyframes_with_refs; } recorded_long{};

std::string repeated_values(int count, int value) {
    std::string out = "[";
    for (int i = 0; i < count; ++i) out += (i ? "," : "") + std::to_string(value);
    return out + "]";
}
MetaKV h3_fixture() {
    RadModelMeta base{};
    base.arch_id = "minimaxh3"; base.name = "synthetic-h3-limits";
    base.n_layers = 51; base.n_embd = 256; base.n_head = 2; base.n_head_kv = 2;
    base.head_dim = 128; base.n_ff = 256; base.n_vocab = 256;
    base.n_ctx_train = 32768; base.rms_eps = 1e-6; base.rope_theta = 10000;
    MetaKV meta(base);
    meta.set("pipeline._class_name", "MiniMaxH3Pipeline")
        .set("transformer.in_channels", "24").set("transformer.audio_in_channels", "32")
        .set("transformer.rope_freq_dim", "16").set("transformer.num_layers", "1")
        .set("transformer.hidden_size", "256").set("transformer.text_dim", "256").set("transformer.num_attention_heads", "2")
        .set("transformer.attention_head_dim", "128").set("transformer.ffn_dim", "256")
        .set("vae.latent_channels", "24").set("vae.clip_length", "17").set("vae.token_drop", "3")
        .set("vae.decoder_num_register_tokens", "4").set("vae.decoder_num_layers", "1")
        .set("vae.block_out_channels", "[128,256,256,512,512,1024]")
        .set("vae.spatial_downsample_factors", "[2,2,2,2,1,1]")
        .set("vae.temporal_downsample_factors", "[1,2,2,1,1,1]")
        .set("audio_vae.latent_channels", "32").set("audio_vae.sampling_rate", "32000")
        .set("audio_vae.decoder_rates", "[2,2,2,2,2,5,5]")
        .set("audio_vae.decoder_kernel_sizes", "[4,4,4,4,4,10,10]")
        .set("audio_vae.resblock_kernel_sizes", "[3,7,11]");
    meta.set("vae.latents_mean", repeated_values(24, 0).c_str());
    meta.set("vae.latents_std", repeated_values(24, 1).c_str());
    meta.set("audio_vae.latents_mean", repeated_values(32, 0).c_str());
    meta.set("audio_vae.latents_std", repeated_values(32, 1).c_str());
    return meta;
}
void h3_encodings(RadBuilder& builder) {
    builder.encs.push_back({"dit.blk.", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128)});
    builder.encs.push_back({"venc.cin.weight", rad_enc_plain(RAD_F32)});
}
const RecBuf* named_buffer(const RadBuilder& builder, const char* name) {
    for (const auto& buffer : builder.bufs) if (buffer.name == name) return &buffer;
    return nullptr;
}
}
extern "C" int rad_declare_video_generator(RadBuilder*, const RadVideoGenDecl* d) {
    if (!d) return RAD_E_INVAL;
    recorded_video = *d;
    // Only scalar geometry is inspected after declare; its borrowed strings are not retained.
    recorded_video.name = recorded_video.tmpl = nullptr;
    recorded_video.rungs = nullptr;
    ++recorded_video_calls;
    return RAD_OK;
}
extern "C" int rad_video_long(RadBuilder*, int64_t max_long_chunks, int32_t long_overlap_chunks,
                              int32_t keyframes_with_refs) {
    recorded_long = { max_long_chunks, long_overlap_chunks, keyframes_with_refs };
    return RAD_OK;
}

TEST(h3_declaration_preserves_defaults_and_caps_output_without_capping_reference_encoder) {
    auto meta = h3_fixture();
    RadBuilder baseline;
    h3_encodings(baseline);
    RadBuildCtx full = build_ctx();
    full.max_tok = 1000000;
    const int before = recorded_video_calls;
    REQUIRE_EQ(minimaxh3::declare(&baseline, meta.meta(), &full), RAD_OK);
    REQUIRE_EQ(recorded_video_calls, before + 1);
    CHECK_EQ(recorded_video.default_width, 1344);
    CHECK_EQ(recorded_video.default_height, 768);
    CHECK_EQ(recorded_video.default_chunks, 7);
    CHECK_EQ(recorded_video.max_chunks, 20);
    const RecBuf* full_ref = named_buffer(baseline, "venc.tplan");
    const RecBuf* full_decode = named_buffer(baseline, "vae.x");
    REQUIRE(full_ref); REQUIRE(full_decode);
    const int64_t ref_tiles = full_ref->d.shape[0], full_decode_rows = full_decode->d.shape[0];
    RadBuilder capped;
    h3_encodings(capped);
    RadBuildCtx small = full;
    small.gen_max_pixels = 864 * 480;
    REQUIRE_EQ(minimaxh3::declare(&capped, meta.meta(), &small), RAD_OK);
    CHECK(recorded_video.default_width * recorded_video.default_height <= small.gen_max_pixels);
    CHECK_EQ(recorded_video.max_area, small.gen_max_pixels);
    CHECK_EQ(recorded_video.default_chunks, 7);
    CHECK_EQ(recorded_video.max_chunks, 20);
    const RecBuf* small_ref = named_buffer(capped, "venc.tplan");
    const RecBuf* small_decode = named_buffer(capped, "vae.x");
    REQUIRE(small_ref); REQUIRE(small_decode);
    CHECK_EQ(small_ref->d.shape[0], ref_tiles);
    CHECK(small_decode->d.shape[0] < full_decode_rows);
}

TEST(h3_declaration_obeys_chunk_thresholds_on_both_tensor_parallel_ranks) {
    auto meta = h3_fixture();
    const int64_t area = 864 * 480;
    const int64_t threshold = minimaxh3::max_step_rows(area, 10);
    for (const int rank : {0, 1}) {
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx(rank, 2);
        ctx.gen_max_pixels = area;
        ctx.max_tok = threshold;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        CHECK_EQ(recorded_video.max_chunks, 10);
        const auto* decoder = named_buffer(builder, "vae.x");
        const auto* rank_pos = named_buffer(builder, "vae.pos");
        REQUIRE(decoder); REQUIRE(rank_pos);
        CHECK_EQ(decoder->d.shape[0], minimaxh3::max_tiles(area) * minimaxh3::kPeriod);
        CHECK_EQ(rank_pos->d.shape[1], ((minimaxh3::max_tiles(area) + 1) / 2) * minimaxh3::kPeriod);
        RadBuilder below;
        h3_encodings(below);
        --ctx.max_tok;
        REQUIRE_EQ(minimaxh3::declare(&below, meta.meta(), &ctx), RAD_OK);
        CHECK_EQ(recorded_video.max_chunks, 9);
    }
    RadBuilder insufficient;
    h3_encodings(insufficient);
    auto ctx = build_ctx(0, 2);
    ctx.gen_max_pixels = area;
    ctx.max_tok = minimaxh3::max_tiles(area) * minimaxh3::kPeriod - 1;
    REQUIRE(ctx.max_tok >= minimaxh3::max_step_rows(area, minimaxh3::kMinChunks));
    CHECK_EQ(minimaxh3::declare(&insufficient, meta.meta(), &ctx), RAD_E_INVAL);
}
/* A song guide is a keyframe of the soundtrack alone, after the first and last frames: the plugin
 * lays it out, reads it from the guide's own soundtrack slot, and takes one. */
TEST(h3_a_song_guide_keyframe_reads_its_own_soundtrack_slot) {
    using namespace minimaxh3;
    const RadVideoGeom g{ 64, 124, 37, 48, 84, 207 };   /* n_text, frames, latents, sound */
    /* A standalone soundtrack reference, then a first frame and the guide at frame 100, no pads. */
    std::vector<int32_t> tab = { 1, 2, RAD_VREF_AUDIO, 1, 0, 0, 0, 40, 0, 1, 0, 100, 0, 40, 0 };
    Ref2VAPack p;
    REQUIRE(ref_pack_of(&g, tab.data(), &p, false));
    std::vector<RefPart> parts;
    ref_parts(tab.data(), &parts);
    REQUIRE_EQ(parts.size(), (size_t)3);
    CHECK_EQ(parts[0].audio, 0);
    CHECK_EQ(parts[0].row, venc_slot_row(RAD_ENC_KEYFRAME, 1));
    CHECK_EQ(parts[1].audio, 1);
    CHECK_EQ(parts[1].row, (int64_t)6 * kEncSlotRowsA);
    CHECK_EQ(parts[2].row, aenc_slot_row(RAD_ENC_AUDIO, 1));
    /* The guide's slot is past the six reference soundtracks' and inside the buffer. */
    CHECK(aenc_slot_row(RAD_ENC_GUIDE, 1) + kEncSlotRowsA <= (int64_t)kEncSlotsA * kEncSlotRowsA);
    CHECK_EQ(aenc_slot_row(RAD_ENC_GUIDE, 2), (int64_t)-1);
    /* A second soundtrack keyframe has no slot. */
    tab = { 0, 2, 0, 0, 40, 100, 0, 40, 0 };
    CHECK(!ref_pack_of(&g, tab.data(), &p, false));
}

TEST(h3_sparse_capacity_covers_packed_video_and_prefix_padding) {
    using namespace minimaxh3;
    CHECK_EQ(vsa_prefix_tiles(INT64_MAX), INT64_MAX / kVsaRows + 1);
    const int64_t area = 864 * 480, budget = 32768;
    int64_t tiles = 0, keep = 0;
    vsa_bounds(0.9, area, budget, &tiles, &keep);
    REQUIRE(tiles > 0 && tiles <= kVsaTileLimit);
    REQUIRE(keep > 0 && keep <= tiles);
    for (int64_t width = kMult; width * width <= kMaxAspect * area; width += kMult)
        for (int64_t height = kMult; height * height <= kMaxAspect * area && height * width <= area; height += kMult)
            for (int64_t chunks = kMinChunks; chunks <= kMaxChunks; ++chunks) {
                const int64_t frames = max_lat_frames(chunks);
                const int64_t rows = frames * (height / kMult) * (width / kMult);
                if (rows >= budget) continue;
                const int64_t video = vsa_video_tiles(frames, height / kMult, width / kMult);
                const int64_t prefix = vsa_prefix_tiles(budget - rows) + kVsaPrefixSegments;
                if (prefix + video <= kVsaTileLimit) CHECK(prefix + video <= tiles);
                CHECK(vsa_keep(0.9, video) <= keep);
            }
}

TEST(h3_sparse_profiles_select_dense_prefixes_and_reject_invalid_cutoffs) {
    for (bool gated : {false, true}) {
        auto meta = h3_fixture();
        meta.set("transformer.num_layers", "2")
            .set("fastvideo_inference.attention_backend", "VIDEO_SPARSE_ATTN_H3")
            .set("fastvideo_inference.vsa_sparsity", "0.9")
            .set("fastvideo_inference.vsa_tile_size", "64")
            .set("fastvideo_inference.vsa_gate_compress", gated ? "1" : "0")
            .set("fastvideo_inference.vsa_dense_prefix_layers", gated ? "0" : "1")
            .set("fastvideo_inference.vsa_min_tokens", gated ? "0" : "4096");
        for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
            RadBuilder builder;
            h3_encodings(builder);
            auto ctx = build_ctx(rank, world);
            ctx.max_tok = 1000000;
            REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
            const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
            CHECK_EQ(model.vsa_gated, gated);
            CHECK_EQ(model.dit[0].op_vsa != 0, gated);
            CHECK(model.dit[1].op_vsa != 0);
            CHECK_EQ(model.dit[0].op_attn != 0, !gated);
            CHECK_EQ(model.dit[1].op_attn != 0, !gated);
            const auto* qkv = named_buffer(builder, "dit.qkv");
            REQUIRE(qkv);
            CHECK_EQ(qkv->d.shape[1], (gated ? 4 : 3) * model.gd.q_dim());
        }
    }
    for (const char* value : {"-1", "2"}) {
        auto meta = h3_fixture();
        meta.set("transformer.num_layers", "2")
            .set("fastvideo_inference.attention_backend", "VIDEO_SPARSE_ATTN_H3")
            .set("fastvideo_inference.vsa_gate_compress", "0")
            .set("fastvideo_inference.vsa_dense_prefix_layers", value)
            .set("fastvideo_inference.vsa_sparsity", "0.9")
            .set("fastvideo_inference.vsa_tile_size", "64");
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx(); ctx.max_tok = 1000000;
        CHECK_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
}

namespace {
struct DitStep {
    std::vector<std::string> ops;          // the op of every issue, in order
    std::vector<std::vector<bool>> none;   // for each issue, whether each operand is RAD_NONE
    std::string failure;
    size_t lint = 0;
};
// One VSTEP pass on a declared model, recorded: no references, no GPU. Returns the issued ops.
DitStep issue_dit_step(RadBuilder& builder, int64_t n_text, int32_t n_audio) {
    const int32_t lat_frames = 4, lat_h = 8, lat_w = 8;
    const int64_t arows = minimaxh3::kAudioCh * n_audio;
    const int64_t vrows = (int64_t)lat_frames * (lat_h / minimaxh3::kPatch) * (lat_w / minimaxh3::kPatch);
    const int64_t rows = n_text + arows + vrows;
    std::vector<int32_t> seg_cu = {0, (int32_t)n_text, (int32_t)(n_text + arows), (int32_t)rows};
    std::vector<int32_t> lat_cu = {0, (int32_t)vrows, 0, (int32_t)(minimaxh3::kAudioCh * n_audio)};
    std::vector<int32_t> geom_d(RAD_VGEOM_N, 0), one = {0, 1}, cu = {0, (int32_t)rows};
    std::vector<float> sched(16, 0.5f), pos(3 * (size_t)rows, 0.f);
    std::vector<uint32_t> seed = {1, 0, 2, 0};
    RadVideoGenBatch v{};
    v.lane = 0;
    v.geom = {(int32_t)n_text, 17, lat_frames, lat_h, lat_w, n_audio};
    v.geom_d = geom_d.data(); v.lane_d = one.data(); v.first_d = one.data() + 1;
    v.seg_cu = seg_cu.data(); v.lat_cu = lat_cu.data();
    v.step = 1; v.sched = sched.data(); v.pos = pos.data(); v.seed = seed.data();
    v.mod_cu = seg_cu.data();
    RadBatch batch{};
    batch.gen = RAD_GEN_PASS_VSTEP;
    batch.n_tok = rows; batch.n_seq = 1;
    batch.cu_seqlens = cu.data();
    batch.vgen_b = &v;
    RadCtx run{};
    run.b = &builder;
    run.batch = &batch;
    minimaxh3::step(&run, &batch);
    DitStep out;
    out.failure = run.step_fail;
    for (const auto& issue : run.issues) {
        out.ops.push_back(builder.op_of(issue.op)->op);
        std::vector<bool> none;
        for (const auto& operand : issue.opd) none.push_back(operand.kind == RAD_OPK_NONE);
        out.none.push_back(none);
    }
    if (out.failure.empty()) out.lint = report_lint(lint_step(builder, {&run}));
    return out;
}
int count_op(const DitStep& s, const char* op) {
    int n = 0;
    for (const auto& o : s.ops) n += o == op;
    return n;
}
}

// The recorder test the declare-only tests above lack: it issues a VSTEP on the recorded graph and
// lints it, for the gated profile, the ungated one above vsa_min_tokens, the ungated one below it
// (dense fallback on every layer) and the ungated one with a dense prefix layer.
TEST(h3_sparse_profiles_issue_the_ops_each_profile_declares) {
    struct Case { bool gated; const char* prefix; const char* min_tokens; int sparse_layers; int dense_layers; };
    const Case cases[] = {
        {true,  "0", "0",       2, 0},   // gated: every layer sparse
        {false, "0", "1",       2, 0},   // ungated, step above vsa_min_tokens: every layer sparse
        {false, "0", "1000000", 0, 2},   // ungated, step below it: dense fallback on every layer
        {false, "1", "1",       1, 1},   // ungated, dense prefix layer 0, sparse layer 1
        {false, "1", "1000000", 0, 2},   // dense prefix and below the cutoff: all dense
    };
    for (const Case& cs : cases) {
        auto meta = h3_fixture();
        meta.set("transformer.num_layers", "2")
            .set("fastvideo_inference.attention_backend", "VIDEO_SPARSE_ATTN_H3")
            .set("fastvideo_inference.vsa_sparsity", "0.9")
            .set("fastvideo_inference.vsa_tile_size", "64")
            .set("fastvideo_inference.vsa_gate_compress", cs.gated ? "1" : "0")
            .set("fastvideo_inference.vsa_dense_prefix_layers", cs.prefix)
            .set("fastvideo_inference.vsa_min_tokens", cs.min_tokens);
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx();
        ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        const DitStep s = issue_dit_step(builder, 100, 50);
        CHECK(s.failure.empty());
        CHECK_EQ(s.lint, (size_t)0);
        CHECK_EQ(count_op(s, "attn_vsa"), cs.sparse_layers);
        CHECK_EQ(count_op(s, "vsa_select"), cs.sparse_layers);
        CHECK_EQ(count_op(s, "attn_dense") + count_op(s, "attn_prefix_self"), cs.dense_layers);
        // The ungated sparse issues pass the pooled values, coarse buffer and gate as none; the gated
        // form passes all three.
        for (size_t i = 0; i < s.ops.size(); ++i) {
            if (s.ops[i] == "vsa_select") {
                CHECK_EQ(s.none[i][2], !cs.gated);   // pooled values
                CHECK_EQ(s.none[i][6], !cs.gated);   // coarse
            } else if (s.ops[i] == "attn_vsa") {
                CHECK_EQ(s.none[i][6], !cs.gated);   // coarse
                CHECK_EQ(s.none[i][7], !cs.gated);   // gate
            }
        }
    }
}

TEST(h3_audio_encoder_snake_operands_are_host_domain) {
    // The f32 snake has only a host kernel; a host op handed a VRAM pointer faults the CPU.
    auto meta = h3_fixture();
    meta.set("audio_vae.encoder_rates", "[2,4,4,5,5]").set("audio_vae.latent_dim", "2048")
        .set("audio_vae.encoder_dim", "64").set("audio_vae.num_attention_heads", "8");
    RadBuilder builder; h3_encodings(builder);
    builder.encs.push_back({"aenc.mp.weight", rad_enc_plain(RAD_F32)});
    auto ctx = build_ctx(); ctx.max_tok = 1000000;
    REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
    int snakes = 0;
    for (const auto& op : builder.ops) {
        if (op.op != "snake") continue;
        ++snakes;
        for (const auto* list : {&op.reads, &op.writes})
            for (const rad_buf id : *list) {
                REQUIRE(id >= 1 && (size_t)id <= builder.bufs.size());   // handles are 1-based
                const auto& buf = builder.bufs[(size_t)id - 1];
                CHECK_EQ(buf.d.domain, RAD_DOMAIN_HOST);
            }
    }
    CHECK_EQ(snakes, 5 * 7 + 1);   // a block: three units of two, one closing; plus the last
}

/* A rotated four-bit DiT needs rotated activation producers on every TP rank;
 * interpreting its codes in the unrotated W8A8 basis changes the denoiser. */
TEST(h3_rotated_w4a8_selects_matching_modulation_producers_or_refuses) {
    auto meta = h3_fixture();
    auto encoding = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    rad_enc_copy_str(encoding.transform, "fwht128");
    rad_enc_add_plane(&encoding, "zero", RAD_U8, 1, 128);
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank)
        for (bool supported : {true, false}) {
            RadBuilder builder;
            for (const char* projection : {"attn_qkv", "attn_output", "ffn_gate_up", "ffn_down"})
                builder.encs.push_back({std::string("dit.blk.0.") + projection + ".weight", encoding});
            h3_encodings(builder);
            if (!supported) builder.undeclared.insert("rms_mod_had_quant_i8g");
            auto ctx = build_ctx(rank, world);
            ctx.max_tok = 1000000;
            REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx),
                       supported ? RAD_OK : RAD_E_UNSUPPORTED);
            if (!supported) continue;
            const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
            CHECK(model.a_hm.q8_rot);
            CHECK(model.a_attn.q8_rot);
            const auto* attention_quant = builder.op_of(model.dit[0].q_attn.op);
            REQUIRE(attention_quant);
            CHECK_EQ(attention_quant->op, std::string("had_quant_act_i8g"));
            // ffn_down is not fed by a producer (silu only): it quantizes its own input, and for a
            // rotated weight that quantizer must be the rotating one, read by the rotated GEMM.
            const auto* down_quant = builder.op_of(model.dit[0].down.op_q);
            REQUIRE(down_quant);
            CHECK_EQ(down_quant->op, std::string("had_quant_act_i8g"));
            const auto* down_gemm = builder.op_of(model.dit[0].down.op);
            REQUIRE(down_gemm);
            CHECK_EQ(pstr(down_gemm, "dtype"), std::string("w4a8i8_asym"));
            int producers = 0;
            for (const auto& op : builder.ops)
                producers += op.op == "rms_mod_had_quant_i8g";
            CHECK(producers > 0);
        }
}

/* Rotated four-bit modulation projections (DenseQ w4a8i8_asym) and text encoder weights share the
 * rotated int8 activation path and add their bias into the lane's modulation table. */
TEST(h3_rotated_w4a8_conditioning_and_modulation_select_w4a8i8_asym) {
    auto meta = h3_fixture();
    auto encoding = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    rad_enc_copy_str(encoding.transform, "fwht128");
    rad_enc_add_plane(&encoding, "zero", RAD_U8, 1, 128);
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
        RadBuilder builder;
        for (const char* projection : {"attn_qkv", "attn_output", "ffn_gate_up", "ffn_down"}) {
            for (int l = 0; l < 50; ++l)
                builder.encs.push_back({"te.blk." + std::to_string(l) + "." + projection + ".weight",
                                        encoding});
            for (int l = 0; l < 2; ++l)
                builder.encs.push_back({"ref.blk." + std::to_string(l) + "." + projection + ".weight",
                                        encoding});
        }
        for (int md = 0; md < 3; ++md)
            builder.encs.push_back({"dit.blk.0.ada" + std::to_string(md) + ".weight", encoding});
        h3_encodings(builder);
        auto ctx = build_ctx(rank, world);
        ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
        CHECK(model.te_i8);
        CHECK_EQ(model.te_g8, 128);
        CHECK(model.ref_i8);
        CHECK_EQ(model.ref_g8, 128);
        CHECK(model.ada_i8);
        CHECK_EQ(model.ada_g8, 128);
        const auto* te_gemm = builder.op_of(model.te[0].qkv.op);
        REQUIRE(te_gemm);
        CHECK_EQ(pstr(te_gemm, "dtype"), std::string("w4a8i8_asym"));
        const auto* ada_quant = builder.op_of(model.q_temb.op);
        REQUIRE(ada_quant);
        CHECK_EQ(ada_quant->op, std::string("had_quant_act_i8g"));
        const auto* ada_gemm = builder.op_of(model.dit[0].op_ada[0]);
        REQUIRE(ada_gemm);
        CHECK_EQ(pstr(ada_gemm, "dtype"), std::string("w4a8i8_asym"));
        const auto* ada_bias = builder.op_of(model.dit[0].op_ada_b[0]);
        REQUIRE(ada_bias);
        CHECK_EQ(ada_bias->op, std::string("table_add"));
    }
}

/* Reference clips and pictures use the same device encoder graph on every rank. */
TEST(h3_reference_encoder_issues_complete_device_geometry_on_each_rank) {
    for (bool same_final_width : {false, true}) {
        auto meta = h3_fixture();
        if (same_final_width) meta.set("vae.block_out_channels", "[128,256,256,512,512,512]");
        for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
            RadBuilder builder;
            h3_encodings(builder);
            auto ctx = build_ctx(rank, world); ctx.max_tok = 1000000;
            REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
            const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
            REQUIRE(model.venc);
            for (int frames : {1, 17}) {
                int32_t geometry[25]{};
                REQUIRE(minimaxh3::venc_geom(frames, 256, 256, geometry));
                std::vector<float> pixels((size_t)geometry[23] * 256 * 256 * 3);
                RadVideoGenBatch video{};
                video.enc_pixels = pixels.data(); video.enc_geom_d = geometry;
                video.enc_frames = geometry[23]; video.enc_height = video.enc_width = 256;
                video.enc_kind = frames == 1 ? RAD_ENC_IMAGE : RAD_ENC_VIDEO;
                video.enc_slot = 1;
                RadBatch batch{}; batch.gen = RAD_GEN_PASS_VENCODE; batch.vgen_b = &video;
                RadCtx call; call.b = &builder; call.batch = &batch; call.rank = rank; call.world = world;
                minimaxh3::step(&call, &batch);
                CHECK(call.step_fail.empty());
                for (int level = 0; level < 4; ++level) {
                    const auto* down = builder.op_of(model.v_lv[(size_t)level].op_dn);
                    REQUIRE(down);
                    CHECK_EQ(pint(down, "stride"), 2);
                    CHECK_EQ(pint(down, "stride_t"), level == 1 || level == 2 ? 2 : 1);
                    const int geometry_level = level + 1;
                    const int64_t expected_rows = (int64_t)geometry[3 * geometry_level] *
                        geometry[3 * geometry_level + 1] * geometry[3 * geometry_level + 2];
                    bool found = false;
                    for (const auto& issue : call.issues)
                        if (issue.op == model.v_lv[(size_t)level].op_dn) {
                            found = true;
                            CHECK_EQ(issue.n, expected_rows);
                        }
                    CHECK(found);
                }
                int convolutions = 0;
                for (const auto& issue : call.issues) {
                    const auto* op = builder.op_of(issue.op);
                    if (!op || op->op != "conv3d_ndhwc") continue;
                    ++convolutions;
                    if (pstr(op, "pad") == "down") {
                        CHECK_EQ(pint(op, "stride"), 2);
                        CHECK(pint(op, "stride_t") == 1 || pint(op, "stride_t") == 2);
                    } else {
                        CHECK_EQ(pint(op, "stride"), 1);
                        CHECK_EQ(pint(op, "stride_t"), 1);
                        CHECK_EQ(pstr(op, "pad"), std::string("same"));
                    }
                }
                CHECK(convolutions > 0);
                CHECK_LINT(builder, &call);
            }
        }
    }
}

TEST(h3_reference_encoder_refuses_stride_profiles_its_geometry_cannot_serve) {
    for (bool spatial : {false, true}) {
        auto meta = h3_fixture();
        meta.set(spatial ? "vae.spatial_downsample_factors" : "vae.temporal_downsample_factors",
                 spatial ? "[1,2,2,2,2,1]" : "[1,1,2,2,1,1]");
        RadBuilder builder; h3_encodings(builder);
        auto ctx = build_ctx(); ctx.max_tok = 1000000;
        CHECK_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
}

/* The audio decoder's declared weight names are the container schema: every baked container holds
 * the final activation under 2.4.1's act_post, not the checkpoint module's activation_post. */
TEST(h3_audio_decoder_declares_the_weight_names_baked_containers_hold) {
    auto meta = h3_fixture();
    RadBuilder builder;
    h3_encodings(builder);
    RadBuildCtx ctx = build_ctx();
    ctx.max_tok = 1000000;
    REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
    std::vector<std::string> aud;
    for (const auto& w : builder.weights)
        if (w.name.rfind("aud.", 0) == 0) aud.push_back(w.name);
    const auto has = [&aud](const char* name) {
        return std::find(aud.begin(), aud.end(), name) != aud.end();
    };
    /* The final SnakeBeta: the activation after conv_post. */
    CHECK(has("aud.act_post.alpha"));
    CHECK(has("aud.act_post.beta"));
    CHECK(has("aud.act_post.up"));
    CHECK(has("aud.act_post.down"));
    /* The rest of the decoder's schema, spot-checked. */
    CHECK(has("aud.in_proj.weight"));
    CHECK(has("aud.conv_pre.weight"));
    CHECK(has("aud.conv_post.weight"));
    CHECK(has("aud.s0.up.weight"));
    CHECK(has("aud.s0.amp0.d0.act1.alpha"));
    CHECK(has("aud.s0.amp2.d2.conv2.bias"));
    /* The checkpoint module's name must not leak into the declared schema. */
    for (const auto& n : aud) CHECK(n.rfind("aud.activation_post", 0) != 0);
}

/* ---- MiniMax-H3-Image: the same container family, served as an image generator. */
namespace {
MetaKV h3_image_fixture() {
    MetaKV meta = h3_fixture();
    meta.set("pipeline._class_name", "MiniMaxH3ImageModularPipeline")
        .set("pipeline.sample_sigmas", "[1.0,0.9675236940383911,0.8875485062599182,0.75,"
                                       "0.5327739119529724,0.23200887441635132,0.0]")
        .set("transformer.num_pdd_heads", "6").set("transformer.patch_size", "[1,2,2]")
        .set("vae.decoder_num_attention_heads", "16").set("vae.decoder_rope_dim_ratio", "0.5")
        .set("vision_start_token_id", "151652").set("vision_end_token_id", "151653");
    return meta;
}
// Issues past their op's declared range, which the runtime aborts on (core/runtime/issue.cpp).
size_t issues_past_range(const RadBuilder& builder, const RadCtx& c) {
    size_t bad = 0;
    for (const auto& issue : c.issues) {
        const RecOp* op = builder.op_of(issue.op);
        const int64_t n = issue.n == RAD_N_BATCH ? c.batch->n_tok : issue.n;
        if (!op) continue;
        for (const auto& p : op->p)
            if (p.kind == RAD_P_RANGE && (n < p.ival || n > p.ihi)) {
                std::fprintf(stderr, "  %s issued at %lld, declared %lld..%lld\n", op->op.c_str(),
                             (long long)n, p.ival, p.ihi);
                ++bad;
            }
    }
    return bad;
}
// A missing buffer fails the check and reads as one of no shape.
const RecBuf* image_buffer(const RadBuilder& builder, const char* name) {
    static const RecBuf missing{};
    const RecBuf* buffer = named_buffer(builder, name);
    CHECK(buffer != nullptr);
    return buffer ? buffer : &missing;
}
}

TEST(h3_image_declares_a_six_step_generator_with_a_head_a_step) {
    auto meta = h3_image_fixture();
    RadBuilder builder;
    h3_encodings(builder);
    auto ctx = build_ctx(); ctx.max_tok = 1000000;
    const int before = recorded_video_calls;
    REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
    CHECK_EQ(recorded_video_calls, before);
    const RadGeneratorDecl& d = builder.generator;
    CHECK_EQ(builder.generator_name, std::string("minimax-h3-image"));
    CHECK_EQ(d.layout, RAD_GEN_LAYOUT_JOINT_STEP);
    CHECK_EQ(d.latent_scale, 32);
    CHECK_EQ(d.latent_channels, 96);
    CHECK_EQ(d.default_width, 2048);
    CHECK_EQ(d.default_height, 2048);
    CHECK_EQ(d.max_tokens, 5024 * 3360 / 1024);
    CHECK_EQ(d.max_lanes, 1);
    CHECK_EQ(d.default_cfg, 1.0);
    /* The reference's canvas and short-edge sizing; 4:1 references at most. */
    CHECK_EQ(d.min_gen_area, 2048 * 2048);
    CHECK_EQ(d.ref_short_min, 1024);
    CHECK_EQ(d.ref_short_max, 2048);
    CHECK_EQ(d.ref_area, 2048 * 8192);
    CHECK_EQ(d.ref_crop_top_left, 1);
    CHECK_EQ(d.vit_short_min, 1024);
    CHECK_EQ(d.vit_short_max, 1024);
    /* The terminal 0 is the core's. */
    REQUIRE_EQ(d.n_sigmas, 6);
    CHECK_EQ(d.image_out, (rad_buf)(image_buffer(builder, "frames_out") - builder.bufs.data() + 1));
    const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
    REQUIRE_EQ(model.sigmas.size(), (size_t)6);
    CHECK_EQ(model.sigmas[3], 0.75);
    CHECK_EQ(model.op_pdd.size(), (size_t)6);
    /* Every step's row of the modulation tables, three cells a block. */
    const int64_t L = model.gd.n_layer;
    CHECK_EQ(image_buffer(builder, "lane.ada")->d.shape[0], 6);
    CHECK_EQ(image_buffer(builder, "lane.ada")->d.shape[1], L * 3 * model.Ws);
    CHECK_EQ(image_buffer(builder, "lane.nout")->d.shape[1], 3 * 2 * model.D);
    /* The decoder: 1024 wide, a 2D rotary of two 8-frequency sections, 32 tiles a run. */
    CHECK_EQ(model.vdim, 1024);
    CHECK_EQ(image_buffer(builder, "vae.pos")->d.shape[1],
             std::min<int64_t>(model.tpr, minimaxh3::kImgDecTiles) * minimaxh3::kImgPeriod);
    CHECK_EQ(pstr(builder.op_of(model.vit[0].op_qkr), "sections"), std::string("8 8"));
    CHECK_EQ(image_buffer(builder, "frames_out")->d.shape[0], 5024 * 3360);
    /* No soundtrack, no video head. */
    for (const auto& w : builder.weights) {
        CHECK(w.name.rfind("aud.", 0) != 0);
        CHECK(w.name != "dit.video_out.weight");
    }
    /* The blocks' adapter names land on the tensors the plugin maps, as MiniMax-H3's do. */
    std::set<std::string> sources;
    for (const RecMap& map : builder.maps) for (const std::string& x : map.src) sources.insert(x);
    int block_aliases = 0;
    for (const auto& alias : builder.lora_aliases) {
        if (alias.from.rfind("blocks.#.", 0) != 0 || alias.to.find("gate_compress") != std::string::npos)
            continue;
        std::string to = alias.native + alias.to;
        to.replace(to.find('#'), 1, "0");
        CHECK(sources.count(to + ".weight"));
        ++block_aliases;
    }
    CHECK_EQ(block_aliases, 8);
}

TEST(h3_image_packs_its_text_references_and_image) {
    using namespace minimaxh3;
    const int64_t S = 6;
    /* t2i: the prompt, then the image's 2x2 patches on the time after it. */
    ImgCond t2i;
    t2i.n_text = 10;
    Ref2VAPack p;
    Ref2VAModGroups g;
    REQUIRE(img_pack(t2i, 64, 48, S, &p, &g, true));
    CHECK_EQ(p.rows, 10 + 32 * 24);
    CHECK_EQ(p.segs.back().start, 10);
    CHECK_EQ(p.pos[(size_t)p.rows - 1], 10.0f);
    REQUIRE_EQ(g.md.size(), (size_t)2);
    CHECK_EQ(g.md[0], 1);
    CHECK_EQ(g.md[1], 0);
    CHECK_EQ(g.r0[1], 0);
    /* An edit: two pictures' vision tokens in the prompt read the image's cell, the references
     * after it the pinned one, each a time of its own. */
    ImgCond edit;
    edit.n_text = 300;
    edit.runs = { { 3, 100, 0 }, { 150, 250, 0 } };
    edit.refs = { { kR2VRefImage, 16, 16, 1, 0 }, { kR2VRefImage, 32, 16, 1, 0 } };
    REQUIRE(img_pack(edit, 32, 32, S, &p, &g, true));
    CHECK_EQ(p.rows, 300 + 64 + 128 + 256);
    CHECK_EQ(p.segs.back().start, 300 + 64 + 128);
    REQUIRE_EQ(g.md.size(), (size_t)3);
    CHECK_EQ(g.r0[2], 2 * S);
    CHECK_EQ(g.col.back(), g.col[1]);
    CHECK_EQ(p.pos[300], 300.0f);
    CHECK_EQ(p.pos[300 + 64], 301.0f);
    CHECK_EQ(p.pos[(size_t)p.rows - 1], 302.0f);
}

TEST(h3_image_passes_issue_on_every_rank_and_refuse_guidance_and_long_prompts) {
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
        auto meta = h3_image_fixture();
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx(rank, world); ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];

        const int32_t T = 12, side = 512, nimg = (side / 32) * (side / 32), R = T + nimg;
        std::vector<int32_t> tokens(T, 7), positions(T), cu = { 0, T }, step_cu = { 0, R };
        for (int32_t i = 0; i < T; ++i) positions[(size_t)i] = i;
        RadGenBatch cond{};
        cond.rows = T;
        cond.tokens_h = tokens.data();
        RadBatch cb{};
        cb.gen = RAD_GEN_PASS_COND; cb.gen_b = &cond;
        cb.n_tok = T; cb.n_seq = 1;
        cb.token_ids = tokens.data(); cb.positions = positions.data(); cb.cu_seqlens = cu.data();
        RadCtx c0; c0.b = &builder; c0.batch = &cb; c0.rank = rank; c0.world = world;
        minimaxh3::step(&c0, &cb);
        CHECK(c0.step_fail.empty());

        std::vector<int32_t> entry = { T, side, side, 0 }, lane = { 0 }, flags = { 1 }, step = { 2 };
        std::vector<int32_t> img_cu = { 0, nimg };
        std::vector<float> sigma = { 0.75f }, sigma_next = { 0.5327739f };
        std::vector<uint32_t> seed = { 1, 0 };
        RadGenBatch den{};
        den.entry_h = entry.data(); den.lane = lane.data(); den.lane_dh = lane.data();
        den.flags = flags.data(); den.step = step.data(); den.img_cu = img_cu.data();
        den.sigma = sigma.data(); den.sigma_next = sigma_next.data(); den.seed = seed.data();
        den.n_img = nimg;
        RadBatch db{};
        db.gen = RAD_GEN_PASS_DENOISE; db.gen_b = &den;
        db.n_tok = R; db.n_seq = 1; db.cu_seqlens = step_cu.data();
        RadCtx c1; c1.b = &builder; c1.batch = &db; c1.rank = rank; c1.world = world;
        minimaxh3::step(&c1, &db);
        CHECK(c1.step_fail.empty());
        /* Every step's head runs; the step's is picked by the device's step index, and so are its
         * table row and timestep, which the sampler reads. */
        int heads = 0;
        bool picked = false, sampled = false;
        for (const auto& issue : c1.issues) {
            for (rad_op op : model.op_pdd) heads += issue.op == op;
            if (issue.op == model.op_gpdd) picked = issue.opd[1].raw == (const void*)step.data();
            if (issue.op == model.op_ev) sampled = issue.opd[1].kind == RAD_OPK_BUF;
        }
        CHECK_EQ(heads, 6);
        CHECK(picked);
        CHECK(sampled);

        RadGenBatch dec{};
        dec.dec_height = side; dec.dec_width = side;
        RadBatch xb{};
        xb.gen = RAD_GEN_PASS_DECODE; xb.gen_b = &dec;
        RadCtx c2; c2.b = &builder; c2.batch = &xb; c2.rank = rank; c2.world = world;
        minimaxh3::step(&c2, &xb);
        CHECK(c2.step_fail.empty());
        CHECK_EQ(issue_of(builder, c2, "patch_unfold")->opd[0].handle, model.b_vstate);
        CHECK_LINT(builder, &c0, &c1, &c2);
        /* A preview decodes the step's clean estimate. */
        dec.dec_preview = 1;
        RadCtx c3; c3.b = &builder; c3.batch = &xb; c3.rank = rank; c3.world = world;
        minimaxh3::step(&c3, &xb);
        CHECK(c3.step_fail.empty());
        CHECK_EQ(issue_of(builder, c3, "patch_unfold")->opd[0].handle, model.b_lprev);
        CHECK_LINT(builder, &c0, &c1, &c3);
        /* 1152 x 864's canvas: 108 tiles, more than one run of the decoder a rank. */
        dec.dec_preview = 0;
        dec.dec_height = 1760; dec.dec_width = 2368;
        RadCtx c4; c4.b = &builder; c4.batch = &xb; c4.rank = rank; c4.world = world;
        minimaxh3::step(&c4, &xb);
        CHECK(c4.step_fail.empty());
        CHECK_LINT(builder, &c4);

        cond.branch = 1;
        RadCtx guided; guided.b = &builder; guided.batch = &cb; guided.rank = rank; guided.world = world;
        minimaxh3::step(&guided, &cb);
        CHECK(!guided.step_fail.empty());
        cond.branch = 0;
        std::vector<int32_t> longer(4097, 7);
        cond.rows = 4097; cond.tokens_h = longer.data();
        cb.n_tok = 4097; cb.token_ids = longer.data();
        RadCtx refused; refused.b = &builder; refused.batch = &cb;
        refused.rank = rank; refused.world = world;
        minimaxh3::step(&refused, &cb);
        CHECK(refused.step_fail.find("4096 tokens") != std::string::npos);
    }
}

/* An edit: two reference pictures, one larger than an encoder tile, through the VAE encoder at
 * the conditioning pass, their latents read by every step after the prompt; and with images
 * bounded to fewer rows than the references have. */
TEST(h3_image_edit_encodes_its_references_and_steps_over_them) {
    for (const int64_t max_px : { (int64_t)0, (int64_t)256 * 256 }) {
        auto meta = h3_image_fixture();
        meta.set("vision_config.depth", "3").set("vision_config.hidden_size", "128")
            .set("vision_config.num_heads", "4").set("vision_config.intermediate_size", "256")
            .set("vision_config.patch_size", "16").set("vision_config.temporal_patch_size", "2")
            .set("vision_config.in_channels", "3").set("vision_config.spatial_merge_size", "2")
            .set("vision_config.out_hidden_size", "256")
            .set("vision_config.num_position_embeddings", "16")
            .set("vision_config.deepstack_visual_indexes", "0 1 2");
        RadBuilder builder;
        h3_encodings(builder);
        builder.encs.push_back({"v.patch.weight", rad_enc_plain(RAD_BF16)});
        auto ctx = build_ctx(); ctx.max_tok = 1000000; ctx.max_enc_patches = 4 * 4505;
        ctx.gen_max_pixels = max_px;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        const auto& model = minimaxh3::g_model[rad_build_slot(&ctx)];
        REQUIRE(model.media);
        REQUIRE(model.venc);
        CHECK_EQ(builder.generator.max_refs, 4);

        /* "Picture 1: " <start> pads <end>, twice, then the prompt. */
        std::vector<int32_t> tokens;
        for (int pic = 0; pic < 2; ++pic) {
            tokens.insert(tokens.end(), 4, 7);
            tokens.push_back(151652);
            tokens.insert(tokens.end(), 6, 151655);
            tokens.push_back(151653);
        }
        tokens.insert(tokens.end(), 5, 7);
        const int32_t T = (int32_t)tokens.size();
        const int32_t refs = (512 / 32) * (512 / 32) + (256 / 32) * (128 / 32);
        std::vector<int32_t> positions(T), cu = { 0, T }, seg_h = { 0, T, T + refs };
        for (int32_t i = 0; i < T; ++i) positions[(size_t)i] = i;
        std::vector<int32_t> px_h = { 0, 512, 512, 512 * 512, 256, 128 };
        std::vector<uint16_t> px((size_t)3 * (512 * 512 + 256 * 128));
        RadGenBatch cond{};
        cond.rows = T + refs; cond.n_seg = 2; cond.seg_h = seg_h.data();
        cond.n_px = 2; cond.px = px.data(); cond.px_h = px_h.data();
        cond.tokens_h = tokens.data();
        RadBatch cb{};
        cb.gen = RAD_GEN_PASS_COND; cb.gen_b = &cond;
        cb.n_tok = T; cb.n_seq = 1;
        cb.token_ids = tokens.data(); cb.positions = positions.data(); cb.cu_seqlens = cu.data();
        RadCtx c0; c0.b = &builder; c0.batch = &cb;
        minimaxh3::step(&c0, &cb);
        REQUIRE(c0.step_fail.empty());
        const auto& ic = model.icond;
        REQUIRE_EQ(ic.runs.size(), (size_t)2);
        CHECK_EQ(ic.runs[1].start, 16);
        CHECK_EQ(ic.runs[1].end, 24);
        REQUIRE_EQ(ic.refs.size(), (size_t)2);
        CHECK_EQ(ic.refs[1].lat_h, 16);
        CHECK_EQ(ic.refs[1].lat_w, 8);
        int tiled = 0, folds = 0;
        for (const auto& issue : c0.issues) {
            tiled += issue.op == model.op_vt_join;
            folds += issue.op == model.op_ve_fold;
        }
        CHECK_EQ(tiled, 1);
        CHECK_EQ(folds, 2);

        const int32_t side = 256, nimg = (side / 32) * (side / 32), R = T + refs + nimg;
        std::vector<int32_t> entry = { T + refs, side, side, 0 }, lane = { 0 }, flags = { 0 };
        std::vector<int32_t> step = { 5 }, img_cu = { 0, nimg }, step_cu = { 0, R };
        std::vector<float> sigma = { 0.232f }, sigma_next = { 0.0f };
        std::vector<uint32_t> seed = { 1, 0 };
        RadGenBatch den{};
        den.entry_h = entry.data(); den.lane = lane.data(); den.lane_dh = lane.data();
        den.flags = flags.data(); den.step = step.data(); den.img_cu = img_cu.data();
        den.sigma = sigma.data(); den.sigma_next = sigma_next.data(); den.seed = seed.data();
        den.n_img = nimg;
        RadBatch db{};
        db.gen = RAD_GEN_PASS_DENOISE; db.gen_b = &den;
        db.n_tok = R; db.n_seq = 1; db.cu_seqlens = step_cu.data();
        RadCtx c1; c1.b = &builder; c1.batch = &db;
        minimaxh3::step(&c1, &db);
        CHECK(c1.step_fail.empty());
        bool augmented = false;
        for (const auto& issue : c1.issues)
            if (issue.op == model.op_irefaug) augmented = issue.n == refs;
        CHECK(augmented);
        if (max_px) CHECK(model.maxV < refs);
        CHECK_EQ(issues_past_range(builder, c0) + issues_past_range(builder, c1), (size_t)0);
        CHECK_LINT(builder, &c0, &c1);
    }
}

TEST(h3_image_probe_bounds_its_step_and_vision_patches) {
    auto meta = h3_image_fixture();
    RadArchProbe probe{};
    REQUIRE_EQ(minimaxh3::probe(meta.meta(), &probe), RAD_OK);
    CHECK_EQ(probe.ar_slots_bounded, 1);
    CHECK_EQ(probe.gen_video, 0);
    CHECK_EQ(probe.gen_rows, minimaxh3::img_step_rows(5024 * 3360, 4));
    CHECK(probe.gen_patches >= 4 * 1024 * 1024 / 256);
}

TEST(h3_comfyui_and_transformer_ref_layouts_map_expected_sources) {
    auto find_map = [](const RadBuilder& b, const char* decl) -> const RecMap* {
        for (const RecMap& m : b.maps)
            if (m.declared == decl) return &m;
        return nullptr;
    };

    /* 1. Diffusers transformer_ref/ selection (even when transformer.* keys are absent). */
    {
        auto base = h3_fixture();
        RadModelMeta raw = *base.meta();
        raw.n_kv = 0; raw.kv_key = nullptr; raw.kv_val = nullptr;
        MetaKV meta(raw);
        for (int64_t i = 0; i < base.meta()->n_kv; ++i) {
            std::string k = base.meta()->kv_key[i];
            if (k.starts_with("transformer.")) k = "transformer_ref." + k.substr(12);
            meta.set(k.c_str(), base.meta()->kv_val[i]);
        }
        meta.set("minimaxh3.transformer", "transformer_ref");
        RadBuilder builder;
        h3_encodings(builder);
        RadBuildCtx ctx = build_ctx();
        ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        const RecMap* qkv = find_map(builder, "dit.blk.0.attn_qkv.weight");
        const RecMap* ctxm = find_map(builder, "ref.ctx.weight");
        REQUIRE(qkv && ctxm);
        REQUIRE_EQ(qkv->src.size(), (size_t)3);
        CHECK_EQ(qkv->src[0], std::string("transformer_ref.transformer_blocks.0.attn.to_q.weight"));
        CHECK_EQ(ctxm->src[0], std::string("transformer_ref.context_embedder.weight"));
        REQUIRE_EQ(builder.lora_roots.size(), (size_t)1);
        CHECK_EQ(builder.lora_roots[0].first, std::string("transformer_ref."));
        CHECK(!builder.lora_aliases.empty());
    }

    /* 2. ComfyUI layout, both full timestep MLP and pruned curve-form (adaln_t_table). */
    for (bool curve : { false, true }) {
        auto meta = h3_fixture();
        meta.set("minimaxh3.transformer_layout", "comfy")
            .set("minimaxh3.transformer_prefix", "model.diffusion_model.");
        if (curve) {
            meta.set("transformer.adaln_curve_grid", "1025")
                .set("transformer.time_embed_dim", "8");
        }
        RadBuilder builder;
        h3_encodings(builder);
        RadBuildCtx ctx = build_ctx();
        ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        const RecMap* qkv = find_map(builder, "dit.blk.0.attn_qkv.weight");
        const RecMap* ffn = find_map(builder, "dit.blk.0.ffn_gate_up.weight");
        const RecMap* vout = find_map(builder, "dit.video_out.weight");
        REQUIRE(qkv && ffn && vout);
        CHECK_EQ(qkv->mode, (int)RAD_MAP_COPY);
        CHECK_EQ(qkv->src[0], std::string("model.diffusion_model.blocks.0.attn.qkv_proj.weight"));
        CHECK_EQ(ffn->mode, (int)RAD_MAP_COPY);   /* already [gate | value], no row swap */
        CHECK_EQ(ffn->src[0], std::string("model.diffusion_model.blocks.0.mlp.fc1.weight"));
        CHECK_EQ(vout->src[0], std::string("model.diffusion_model.final_layer.video_out.weight"));
        if (curve) {
            const RecMap* tab = find_map(builder, "tmb.table");
            REQUIRE(tab);
            CHECK_EQ(tab->src[0], std::string("model.diffusion_model.adaln_t_table"));
        } else {
            const RecMap* t1 = find_map(builder, "tmb.l1.weight");
            REQUIRE(t1);
            CHECK_EQ(t1->src[0], std::string("model.diffusion_model.time_embedder.proj_in.weight"));
        }
        REQUIRE_EQ(builder.lora_roots.size(), (size_t)1);
        CHECK_EQ(builder.lora_roots[0].first, std::string("model.diffusion_model."));
        CHECK(builder.lora_aliases.empty());
    }
}

TEST(h3_declaration_advertises_long_video_and_keyframes_with_refs) {
    auto meta = h3_fixture();
    {
        RadBuilder builder;
        h3_encodings(builder);
        auto ctx = build_ctx();
        ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        CHECK_EQ(recorded_video.max_chunks, minimaxh3::kMaxChunks);
        CHECK_EQ(recorded_long.max_long_chunks, minimaxh3::kMaxLongChunks);
        CHECK_EQ(recorded_long.long_overlap_chunks, minimaxh3::kLongOverlapChunks);
        CHECK_EQ(recorded_long.keyframes_with_refs, 1);
        CHECK_EQ(recorded_video.max_mod_cells, minimaxh3::kMaxSegs);
    }
    {
        /* Without the video VAE encoder, keyframes_with_refs stays off. */
        RadBuilder builder;
        builder.encs.push_back({"dit.blk.", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128)});
        auto ctx = build_ctx();
        ctx.max_tok = 1000000;
        REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
        CHECK_EQ(recorded_long.keyframes_with_refs, 0);
        CHECK_EQ(recorded_long.max_long_chunks, minimaxh3::kMaxLongChunks);
    }
}

TEST(h3_keyframe_slots_do_not_alias_refs_and_support_continuation_parts) {
    using namespace minimaxh3;
    std::vector<int64_t> used;
    for (int32_t s = 1; s <= 9; ++s) used.push_back(venc_slot_row(RAD_ENC_IMAGE, s));
    for (int32_t s = 1; s <= 3; ++s) used.push_back(venc_slot_row(RAD_ENC_VIDEO, s));
    for (int32_t s = 1; s <= 2; ++s) {
        const int64_t r = venc_slot_row(RAD_ENC_KEYFRAME, s);
        CHECK(r >= 0);
        CHECK(r + kEncSlotRowsV <= (int64_t)kEncSlotsV * kEncSlotRowsV);
        for (int64_t other : used) CHECK(r != other);
        used.push_back(r);
    }
    CHECK_EQ(venc_slot_row(RAD_ENC_KEYFRAME, 3), (int64_t)-1);

    /* Paired continuation keyframe + last_frame + guide_audio + ref_image_1. */
    const RadVideoGeom g{ 32, 124, 37, 16, 16, 207 };
    const std::vector<int32_t> tab = {
        1, 3,
        RAD_VREF_PICTURE, 1, 8, 8, 1, 0,
        0, 12, 65,
        123, 1, 0,
        60, 0, 40,
        0
    };
    Ref2VAPack p;
    REQUIRE(ref_pack_of(&g, tab.data(), &p, false));
    std::vector<RefPart> parts;
    ref_parts(tab.data(), &parts, true);
    REQUIRE_EQ(parts.size(), (size_t)5);
    CHECK_EQ(parts[0].cont, 1);
    CHECK_EQ(parts[0].audio, 0);
    CHECK_EQ(parts[1].cont, 1);
    CHECK_EQ(parts[1].audio, 1);
    CHECK_EQ(parts[2].cont, 0);
    CHECK_EQ(parts[2].audio, 0);
    CHECK_EQ(parts[2].row, venc_slot_row(RAD_ENC_KEYFRAME, 1));
    CHECK_EQ(parts[3].cont, 0);
    CHECK_EQ(parts[3].audio, 1);
    CHECK_EQ(parts[3].row, aenc_slot_row(RAD_ENC_GUIDE, 1));
    CHECK_EQ(parts[4].cont, 0);
    CHECK_EQ(parts[4].audio, 0);
    CHECK_EQ(parts[4].row, venc_slot_row(RAD_ENC_IMAGE, 1));
}

TEST(h3_continuation_passes_issue_and_lint_cleanly) {
    using namespace minimaxh3;
    auto meta = h3_fixture();
    meta.set("latent_upscaler._class_name", "LatentResizer3D")
        .set("latent_upscaler.channels", "32")
        .set("latent_upscaler.embed_dim", "16")
        .set("latent_upscaler.norm_num_groups", "8")
        .set("latent_upscaler.in_blocks", "1")
        .set("latent_upscaler.out_blocks", "1")
        .set("latent_upscaler.temporal_every", "1")
        .set("latent_upscaler.temporal_kernel", "3")
        .set("latent_upscaler.conv_kernel_size", "3")
        .set("latent_upscaler.scale_range", "[1.0, 2.0]")
        .set("latent_upscaler.latent_normalization.mean", repeated_values(24, 0).c_str())
        .set("latent_upscaler.latent_normalization.std", repeated_values(24, 1).c_str());
    RadBuilder builder;
    h3_encodings(builder);
    auto ctx = build_ctx();
    ctx.max_tok = 1000000;
    REQUIRE_EQ(minimaxh3::declare(&builder, meta.meta(), &ctx), RAD_OK);
    const auto& model = g_model[rad_build_slot(&ctx)];
    REQUIRE(model.ups);

    const int32_t n_text = 8, lat_frames = 12, lat_h = 8, lat_w = 8, n_audio = 60;
    const int32_t ov_lat = 7, ov_aud = 35;
    const RadVideoGeom geom{ n_text, 39, lat_frames, lat_h, lat_w, n_audio };
    /* 1 ref image + 1 paired continuation keyframe. */
    const std::vector<int32_t> tab = {
        1, 1,
        RAD_VREF_PICTURE, 1, 4, 4, 1, 0,
        0, ov_lat, ov_aud,
        0
    };
    Ref2VAPack pack;
    REQUIRE(ref_pack_of(&geom, tab.data(), &pack, false));
    Ref2VAModGroups grp;
    ref2va_mod_groups(pack, 2, {}, &grp);
    std::vector<int32_t> seg_cu, mod_cu;
    for (const Ref2VASeg& s : pack.segs) seg_cu.push_back((int32_t)s.start);
    seg_cu.push_back((int32_t)pack.rows);
    for (int64_t x : grp.bound) mod_cu.push_back((int32_t)x);
    for (int c : grp.col) mod_cu.push_back((int32_t)c);

    const int64_t fpp = (lat_h / kPatch) * (lat_w / kPatch);
    const int64_t vrows = (int64_t)lat_frames * fpp;
    const int64_t arows = kAudioCh * n_audio;
    std::vector<int32_t> lat_cu = { 0, (int32_t)vrows, 0, (int32_t)arows };
    std::vector<int32_t> geom_d(RAD_VGEOM_N, 0), lane_d = { 0 }, first_y = { 1 }, first_n = { 0 };
    std::vector<int32_t> cu_cond = { 0, n_text }, cu_step = { 0, (int32_t)pack.rows };
    std::vector<int32_t> pos_tok(n_text);
    for (int32_t i = 0; i < n_text; ++i) pos_tok[(size_t)i] = i;
    std::vector<float> t_vid = { 1000.0f, 500.0f }, t_aud = { 1000.0f, 500.0f };
    std::vector<float> sched(16, 0.5f);
    sched[3] = 0.0f; sched[7] = 0.0f;
    std::vector<uint32_t> seed = { 1, 0, 2, 0 };
    std::vector<float> weights(256, 0.5f);

    /* 1. Tables-only VCOND on continuation window (skips prompt LLM). */
    RadVideoGenBatch vc{};
    vc.lane = 0; vc.geom = geom; vc.geom_d = geom_d.data(); vc.lane_d = lane_d.data();
    vc.n_steps = 2; vc.t_video = t_vid.data(); vc.t_audio = t_aud.data();
    vc.ref_tab = tab.data();
    RadVideoGenCont wc{};
    wc.cond_tables_only = 1;
    RadBatch b_cond{};
    b_cond.gen = RAD_GEN_PASS_VCOND; b_cond.n_tok = n_text; b_cond.n_seq = 1;
    b_cond.positions = pos_tok.data(); b_cond.cu_seqlens = cu_cond.data(); b_cond.vgen_b = &vc;
    RadCtx r_cond{}; r_cond.b = &builder; r_cond.batch = &b_cond; r_cond.vgen_cont = &wc;
    minimaxh3::step(&r_cond, &b_cond);
    CHECK(r_cond.step_fail.empty());

    /* 2. Continuation VSTEP at step 0 (copies clean tail + cond_aug, projects cont keyframe). */
    RadVideoGenBatch vs0{};
    vs0.lane = 0; vs0.geom = geom; vs0.geom_d = geom_d.data(); vs0.lane_d = lane_d.data();
    vs0.first_d = first_y.data(); vs0.seg_cu = seg_cu.data(); vs0.lat_cu = lat_cu.data();
    vs0.mod_cu = mod_cu.data(); vs0.ref_tab = tab.data(); vs0.step = 0; vs0.n_steps = 2;
    vs0.sched = sched.data(); vs0.pos = pack.pos.data(); vs0.seed = seed.data();
    RadVideoGenCont ws0{};
    ws0.cont_has_cond = 1;
    ws0.cont_src_v = (int32_t)(5 * fpp); ws0.cont_copy_v = (int32_t)(ov_lat * fpp);
    ws0.cont_src_a = 25; ws0.cont_copy_a = ov_aud; ws0.cont_prev_audio = n_audio;
    RadBatch b_s0{};
    b_s0.gen = RAD_GEN_PASS_VSTEP; b_s0.n_tok = pack.rows; b_s0.n_seq = 1;
    b_s0.cu_seqlens = cu_step.data(); b_s0.vgen_b = &vs0;
    RadCtx r_s0{}; r_s0.b = &builder; r_s0.batch = &b_s0; r_s0.vgen_cont = &ws0;
    minimaxh3::step(&r_s0, &b_s0);
    CHECK(r_s0.step_fail.empty());

    /* 3. Continuation VSTEP at final step (blends saved clean tail into denoised head). */
    RadVideoGenBatch vs1 = vs0;
    vs1.first_d = first_n.data(); vs1.step = 1;
    RadVideoGenCont ws1 = ws0;
    ws1.cont_copy_v = 0; ws1.cont_copy_a = 0;
    ws1.cont_blend_v = ov_lat; ws1.cont_blend_a = ov_aud;
    ws1.cont_blend_a_step = 4; ws1.cont_blend_a_total = ov_aud;
    ws1.cont_weights = weights.data();
    RadBatch b_s1 = b_s0;
    b_s1.vgen_b = &vs1;
    RadCtx r_s1{}; r_s1.b = &builder; r_s1.batch = &b_s1; r_s1.vgen_cont = &ws1;
    minimaxh3::step(&r_s1, &b_s1);
    CHECK(r_s1.step_fail.empty());

    CHECK_EQ(issues_past_range(builder, r_cond) + issues_past_range(builder, r_s0) +
             issues_past_range(builder, r_s1), (size_t)0);
    CHECK_LINT(builder, &r_cond, &r_s0, &r_s1);
}

RAD_TEST_MAIN()
