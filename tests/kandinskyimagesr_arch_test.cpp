/* Kandinsky ImageSR 2.0 and 2.0 Flash (arch/kandinskyimagesr) on the recording builder:
 * uniform 50-block 4B with full attention and 47-block Flash with per-block flash_layout widths,
 * fused qkv, 31x31 sliding neighborhood attention, bridge before block 35 and 5-level wavelet
 * colour correction, at both bf16 and rotated int8 (IQ8R). */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/kandinskyimagesr/kandinskyimagesr.cpp"

#include <cstring>
#include <string>
#include <vector>

namespace {

const char* kBaked =
    "0.005 0.01 0.015 0.02 0.025 0.035 0.05 0.07 0.086 0.1 0.118 0.134 0.15 0.17 0.18 "
    "0.1885 0.207 0.21 0.2255 0.244 0.27 0.278 0.3 0.312 0.346 0.38";

/* The published Kandinsky-ImageSR-2.0-Flash 47-block layout: (heads, ff_width) pairs. */
const int kFlashPairs[47][2] = {
    { 12, 1280 }, { 12, 1280 }, { 10, 1280 }, { 12, 1280 }, { 10, 2560 }, { 16, 2560 },
    { 16, 3840 }, { 20, 5120 }, { 20, 5120 }, { 18, 5120 }, { 20, 5120 }, { 20, 5120 },
    { 18, 6400 }, { 20, 5120 }, { 20, 6400 }, { 20, 7680 }, { 20, 8960 }, { 20, 7680 },
    { 20, 7680 }, { 20, 7680 }, { 20, 7680 }, { 20, 8960 }, { 20, 8960 }, { 20, 8960 },
    { 20, 8960 }, { 18, 7680 }, { 20, 7680 }, { 20, 7680 }, { 12, 8960 }, { 18, 7680 },
    { 18, 7680 }, { 20, 7680 }, { 12, 6400 }, { 10, 3840 }, {  8, 2560 }, {  4, 1280 },
    {  6, 1280 }, {  4, 1280 }, {  6, 1280 }, {  8, 1280 }, {  4, 1280 }, {  2, 1280 },
    {  2, 1280 }, {  4, 1280 }, {  2, 1280 }, {  4, 1280 }, {  4, 1280 },
};

std::string flash_layout_str() {
    std::string s;
    for (int i = 0; i < 47; ++i) {
        if (i) s += ' ';
        s += std::to_string(kFlashPairs[i][0]) + " " + std::to_string(kFlashPairs[i][1]);
    }
    return s;
}

MetaKV kisr_meta(bool flash) {
    RadModelMeta m{};
    m.arch_id = "kandinskyimagesr";
    m.name = flash ? "kandinsky-imagesr-flash" : "kandinsky-imagesr";
    m.quant = "";
    m.n_layers = flash ? 47 : 50;
    m.n_embd = 2560;
    m.n_head = m.n_head_kv = 20;
    m.head_dim = 128;
    m.n_ff = 10240;
    m.n_vocab = 1;
    m.n_ctx_train = 4096;
    m.rms_eps = 1e-5f;
    m.rope_theta = 10000.0f;
    m.rope_scale = 1.0f;
    MetaKV k(m);
    k.set("transformer.model_dim", "2560")
     .set("transformer.ff_dim", "10240")
     .set("transformer.num_visual_blocks", flash ? "47" : "50")
     .set("transformer.axes_dims", "32 48 48")
     .set("transformer.baked_latent_size", "128")
     .set("transformer.in_visual_dim", "16")
     .set("transformer.baked_timesteps", kBaked)
     .set("vae.block_out_channels", "128 256 512 512")
     .set("vae.layers_per_block", "2")
     .set("vae.norm_num_groups", "32")
     .set("vae.latent_channels", "16")
     .set("vae.scaling_factor", "0.3611");
    if (flash) {
        static const std::string fl = flash_layout_str();
        k.set("transformer.flash_layout", fl.c_str());
    }
    return k;
}

RadBuildCtx kisr_ctx() {
    RadBuildCtx c = build_ctx(0, 1);
    const RadModelMeta meta{};
    RadArchProbe p{};
    kisr::probe(&meta, &p);
    c.max_tok = p.gen_rows;
    return c;
}

void set_encodings(RadBuilder& b, bool iq8r) {
    if (iq8r) {
        for (const char* leaf : { ".attn_qkv.weight", ".attn_out.weight", ".ffn_in.weight",
                                  ".ffn_out.weight" })
            b.encs.push_back({ leaf, rad_enc_iq8r() });
    }
    b.encs.push_back({ "", rad_enc_plain(RAD_BF16) });
}

void run_filter_pass(RadBuilder& b, int32_t scale, int32_t level, RadCtx* run) {
    static const float dummy_px[4] = {};
    RadFilterBatch fb{};
    fb.pixels = dummy_px;
    fb.tile = 1024;
    fb.scale = scale;
    fb.level = level;
    RadBatch batch{};
    batch.gen = RAD_GEN_PASS_FILTER;
    batch.filt_b = &fb;
    batch.n_tok = 1024 * 1024;
    batch.n_seq = 1;
    run->b = &b;
    run->batch = &batch;
    run->capture_copies = true;
    kisr::step(run, &batch);
    REQUIRE(run->step_fail.empty());
    CHECK_LINT(b, run);
}

}  // namespace

TEST(kandinskyimagesr_flash_declares_per_block_widths_bridge_na3d_and_wavelet) {
    for (const bool iq8r : { false, true }) {
        RadBuilder b{};
        set_encodings(b, iq8r);
        MetaKV meta = kisr_meta(/*flash=*/true);
        RadBuildCtx ctx = kisr_ctx();
        REQUIRE_OK(kisr::declare(&b, meta.meta(), &ctx));
        CHECK_EQ(b.filter_name, std::string("kandinsky-imagesr"));
        CHECK_EQ(b.filter.tile, 1024);

        /* 47 Flash blocks use attn_na3d at head_dim 128, 1 x 31 x 31; only the VAE encoder and
         * decoder mid-blocks use attn_dense (2 total). */
        CHECK_EQ(count_op(b, "attn_na3d"), 47);
        CHECK_EQ(count_op(b, "attn_dense"), 2);
        CHECK_EQ(count_op(b, "wavelet_blur"), 2);

        int na_idx = 0;
        for (const auto& op : b.ops) {
            if (op.op != "attn_na3d") continue;
            CHECK_EQ(pint(&op, "head_dim"), 128);
            CHECK_EQ(pint(&op, "kt"), 1);
            CHECK_EQ(pint(&op, "kh"), 31);
            CHECK_EQ(pint(&op, "kw"), 31);
            ++na_idx;
        }
        CHECK_EQ(na_idx, 47);

        /* Per-block weights and ops match flash_layout; block 0 is (12, 1280), block 41 is
         * (2, 1280), block 21 is (20, 8960). */
        for (int l : { 0, 4, 16, 21, 35, 41, 46 }) {
            const int64_t nh = kFlashPairs[l][0], inner = nh * 128, ff = kFlashPairs[l][1];
            const std::string pre = "ksr.blk." + std::to_string(l);
            const auto* qkv_b = find_w(b, (pre + ".qkv_bias").c_str());
            const auto* att_w = find_w(b, (pre + ".attn_qkv.weight").c_str());
            const auto* out_w = find_w(b, (pre + ".attn_out.weight").c_str());
            const auto* up_w  = find_w(b, (pre + ".ffn_in.weight").c_str());
            const auto* dn_w  = find_w(b, (pre + ".ffn_out.weight").c_str());
            REQUIRE(qkv_b && att_w && out_w && up_w && dn_w);
            CHECK_EQ(qkv_b->d.shape[1], 3 * inner);
            CHECK_EQ(att_w->d.shape[0], 3 * inner);
            CHECK_EQ(att_w->d.shape[1], 2560);
            CHECK_EQ(out_w->d.shape[0], 2560);
            CHECK_EQ(out_w->d.shape[1], inner);
            CHECK_EQ(up_w->d.shape[0], ff);
            CHECK_EQ(up_w->d.shape[1], 2560);
            CHECK_EQ(dn_w->d.shape[0], 2560);
            CHECK_EQ(dn_w->d.shape[1], ff);

            /* Fused qkv source mapping (single tensor, not 3-way concat). */
            const auto* qkv_m = find_map(b, (pre + ".attn_qkv.weight").c_str());
            REQUIRE(qkv_m);
            CHECK_EQ(qkv_m->src.size(), (size_t)1);
            CHECK_EQ(qkv_m->src[0], "transformer.visual_transformer_blocks." + std::to_string(l) +
                                        ".self_attention.qkv.weight");
        }

        /* Bridge weights before block 35. */
        const auto* bw = find_w(b, "ksr.bridge.weight");
        const auto* bb = find_w(b, "ksr.bridge.bias");
        REQUIRE(bw && bb);
        CHECK_EQ(bw->d.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(bw->d.shape[0], 2560);
        CHECK_EQ(bw->d.shape[1], 2560);
        CHECK_EQ(bb->d.dtype, (uint32_t)RAD_F32);
        CHECK_EQ(bb->d.shape[1], 2560);

        /* Step issues lint-clean, uploads (1, 64, 64) for na3d and 5 wavelet dilations, and runs
         * bridge between block 34 and block 35. */
        RadCtx run{};
        run_filter_pass(b, 4, 4, &run);

        int issued_na3d = 0, issued_wave = 0;
        int na3d_before_bridge = -1;
        for (const auto& is : run.issues) {
            const RecOp* op = b.op_of(is.op);
            if (op->op == "attn_na3d") ++issued_na3d;
            if (op->op == "wavelet_blur") ++issued_wave;
            if (op->op == "gemm_nt" && !op->w.empty() &&
                b.weights[(size_t)op->w[0] - 1].name == "ksr.bridge.weight")
                na3d_before_bridge = issued_na3d;
        }
        CHECK_EQ(issued_na3d, 47);
        CHECK_EQ(issued_wave, 5);
        CHECK_EQ(na3d_before_bridge, 35);

        bool saw_na_geom = false, saw_wave_geom = false;
        for (const auto& cp : run.copy_data) {
            if (cp.data.size() == 3 * sizeof(int32_t)) {
                int32_t g[3];
                std::memcpy(g, cp.data.data(), sizeof(g));
                if (g[0] == 1 && g[1] == 64 && g[2] == 64) saw_na_geom = true;
            }
            if (cp.data.size() == 5 * 4 * sizeof(int32_t)) {
                int32_t g[5][4];
                std::memcpy(g, cp.data.data(), sizeof(g));
                saw_wave_geom = g[0][3] == 1 && g[1][3] == 2 && g[2][3] == 4 && g[3][3] == 8 &&
                                g[4][3] == 16 && g[0][1] == 1024 && g[0][2] == 1024;
            }
        }
        CHECK(saw_na_geom);
        CHECK(saw_wave_geom);
    }
}

TEST(kandinskyimagesr_4b_remains_uniform_full_attention) {
    for (const bool iq8r : { false, true }) {
        RadBuilder b{};
        set_encodings(b, iq8r);
        MetaKV meta = kisr_meta(/*flash=*/false);
        RadBuildCtx ctx = kisr_ctx();
        REQUIRE_OK(kisr::declare(&b, meta.meta(), &ctx));
        CHECK_EQ(count_op(b, "attn_na3d"), 0);
        CHECK_EQ(count_op(b, "attn_dense"), 52);
        CHECK_EQ(count_op(b, "wavelet_blur"), 0);
        CHECK(find_w(b, "ksr.bridge.weight") == nullptr);
        const auto* qkv_m = find_map(b, "ksr.blk.0.attn_qkv.weight");
        REQUIRE(qkv_m);
        CHECK_EQ(qkv_m->src.size(), (size_t)3);
        RadCtx run{};
        run_filter_pass(b, 4, 4, &run);
    }
}

TEST(kandinskyimagesr_flash_refuses_malformed_layout) {
    /* Wrong block count (50 instead of 47). */
    {
        RadBuilder b{};
        set_encodings(b, false);
        MetaKV meta = kisr_meta(/*flash=*/true);
        meta.set("transformer.num_visual_blocks", "50");
        RadBuildCtx ctx = kisr_ctx();
        CHECK_EQ(stderr_of_rc([&] { return kisr::declare(&b, meta.meta(), &ctx); }), RAD_E_UNSUPPORTED);
    }
    /* Truncated flash_layout. */
    {
        RadBuilder b{};
        set_encodings(b, false);
        MetaKV meta = kisr_meta(/*flash=*/true);
        meta.set("transformer.flash_layout", "12 1280 12 1280");
        RadBuildCtx ctx = kisr_ctx();
        CHECK_EQ(stderr_of_rc([&] { return kisr::declare(&b, meta.meta(), &ctx); }), RAD_E_UNSUPPORTED);
    }
    /* Zero heads in block 0. */
    {
        RadBuilder b{};
        set_encodings(b, false);
        MetaKV meta = kisr_meta(/*flash=*/true);
        std::string bad = flash_layout_str();
        bad.replace(0, 2, "0");
        meta.set("transformer.flash_layout", bad.c_str());
        RadBuildCtx ctx = kisr_ctx();
        CHECK_EQ(stderr_of_rc([&] { return kisr::declare(&b, meta.meta(), &ctx); }), RAD_E_UNSUPPORTED);
    }
}

RAD_TEST_MAIN()
