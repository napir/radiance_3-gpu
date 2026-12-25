/* MOSS-Image (arch/mossimage) on the recording builder: the `references` option's declarations
 * and the rows a denoising pass with reference pictures runs. The passes themselves write the
 * plugin's host-domain buffers, which the recording builder does not back. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/mossimage/mossimage.cpp"

namespace {

/* The release's DiT and VAE (the format check fixes both) under a four-layer trunk. */
MetaKV moss_meta() {
    RadModelMeta m{};
    m.arch_id = "mossimage"; m.name = "test-moss-image"; m.quant = "";
    m.n_layers = 4; m.n_embd = 4096; m.n_head = 16; m.n_head_kv = 4; m.head_dim = 256;
    m.n_ff = 12288; m.n_vocab = 248320; m.n_ctx_train = 262144;
    m.rms_eps = 1e-6f; m.rope_theta = 1e7f; m.rope_scale = 1.0f;
    MetaKV k(m);
    k.set("pipeline._class_name", "MOSSImagePipeline")
     .set("text_config.layer_types",
          "linear_attention linear_attention linear_attention full_attention")
     .set("text_config.linear_key_head_dim", "128")
     .set("text_config.linear_value_head_dim", "128")
     .set("transformer.latent_channels", "128")
     .set("transformer.num_layers", "42")
     .set("transformer.num_heads", "24")
     .set("transformer.dim", "3072")
     .set("transformer.ffn_dim", "8192")
     .set("transformer.text_dim", "4096")
     .set("vae.latent_channels", "32")
     .set("vae.block_out_channels", "128 256 512 512")
     .set("vae.layers_per_block", "2")
     .set("vae.norm_num_groups", "32")
     .set("vae.batch_norm_eps", "0.0001");
    return k;
}

const RadParam kRefsOn[] = { { "references", RAD_P_STR, 0, 0, "prefix-t0", 0.0 } };

const RadModelMeta* with_refs(MetaKV& k, bool on) {
    const RadModelMeta* m = k.meta();
    k.m.options = on ? kRefsOn : nullptr;
    k.m.n_options = on ? 1 : 0;
    return m;
}

RadBuildCtx moss_ctx(const RadModelMeta* meta, int rank = 0, int world = 1) {
    RadBuildCtx c = build_ctx(rank, world);
    c.gen_max_pixels = 256 * 256;
    c.max_seqs = 2;
    RadArchProbe p{};
    p.gen_max_pixels = c.gen_max_pixels;
    mossimage::probe(meta, &p);
    c.max_tok = p.gen_rows;
    return c;
}

const RecBuf* buf(const RadBuilder& b, const std::string& name) {
    for (const RecBuf& r : b.bufs)
        if (r.name == name) return &r;
    return nullptr;
}

}  /* namespace */

/* Off by default: no pictures, no cache and the conditioning of a prompt alone. With the option
 * one picture a request unless --image-gen-max-refs says more, its rows in the conditioning and
 * the probe but not in the DiT's pass, and the encoder read under the names the containers
 * already hold. */
TEST(mossimage_declares_reference_pictures_only_with_the_option) {
    MetaKV mk = moss_meta();
    int64_t pass_rows[2] = {};
    for (bool on : { false, true }) {
        const RadModelMeta* meta = with_refs(mk, on);
        RadBuilder b;
        RadBuildCtx ctx = moss_ctx(meta);
        REQUIRE_EQ(mossimage::declare(&b, meta, &ctx), RAD_OK);
        const RadGeneratorDecl& d = b.generator;
        const int64_t rows = on ? mossimage::ref_tokens_max() : 0;
        CHECK_EQ(d.max_refs, (int64_t)(on ? 1 : 0));
        CHECK_EQ(d.cond_rows, (int64_t)mossimage::kMaxCond + rows);
        CHECK_EQ(d.max_text_tokens, 0);
        CHECK_EQ(d.text_rows, on ? (int64_t)mossimage::kMaxCond : 0);
        CHECK_EQ(buf(b, "dit.refkv") != nullptr, on);
        REQUIRE(buf(b, "dit.h") != nullptr);
        pass_rows[on] = buf(b, "dit.h")->d.shape[0];
        bool enc = false;
        for (const RecMap& mp : b.maps)
            enc |= mp.declared == "venc.conv_in.weight" &&
                   mp.src == std::vector<std::string>({ "vae.encoder.conv_in.weight" });
        CHECK(enc);
    }
    CHECK_EQ(pass_rows[0], pass_rows[1]);
    const RadModelMeta* meta = with_refs(mk, true);
    RadBuildCtx ctx = moss_ctx(meta);
    ctx.gen_max_refs = 9;
    RadBuilder b;
    REQUIRE_EQ(mossimage::declare(&b, meta, &ctx), RAD_OK);
    CHECK_EQ(b.generator.max_refs, (int64_t)mossimage::kMaxRefs);
    RadArchProbe p{};
    p.gen_max_pixels = 256 * 256;
    p.gen_max_refs = 2;
    REQUIRE_EQ(mossimage::probe(meta, &p), RAD_OK);
    CHECK_EQ(p.gen_rows, 2 * ((int64_t)mossimage::kMaxCond + 2 * mossimage::ref_tokens_max() + 256));
}

/* Each entry runs [prompt | image] from the store and the image rows, the core's picture rows
 * left out, and its keys are its own rows followed by the pictures' cache rows. */
TEST(mossimage_plans_a_pass_without_the_picture_rows) {
    const int32_t entry[8] = { 32 + 16, 32, 48, 0, 64 + 16, 16, 16, 1 };
    const int32_t lane[2] = { 0, 0 };
    mossimage::RefPlan p;
    mossimage::plan_refs(2, entry, lane, 1000, 16, &p);
    CHECK(p.cu == std::vector<int32_t>({ 0, 38, 103 }));
    CHECK(p.ck == std::vector<int32_t>({ 0, 54, 135 }));
    REQUIRE_EQ(p.src.size(), (size_t)103);
    CHECK_EQ(p.src[0], 0);
    CHECK_EQ(p.src[31], 31);
    CHECK_EQ(p.src[32], -1);
    CHECK_EQ(p.src[37], -6);
    CHECK_EQ(p.src[38], 1000);
    CHECK_EQ(p.src[101], 1063);
    CHECK_EQ(p.src[102], -7);
    CHECK(p.img == std::vector<int32_t>({ 32, 33, 34, 35, 36, 37, 102 }));
    REQUIRE_EQ(p.kv.size(), (size_t)135);
    CHECK_EQ(p.kv[0], -1);
    CHECK_EQ(p.kv[37], -38);
    CHECK_EQ(p.kv[38], 0);
    CHECK_EQ(p.kv[53], 15);
    CHECK_EQ(p.kv[54], -39);
    CHECK_EQ(p.kv[118], -103);
    CHECK_EQ(p.kv[119], 0);
}

/* Fused `layers.#.proj.qkv` adapters split onto the checkpoint's separate `proj.q`, `proj.k`,
 * `proj.v` tensors at full DiT width across TP1, TP2 branch split, and TP2 weight split. */
TEST(mossimage_declares_fused_qkv_lora_aliases) {
    struct Case { int world; const char* tp_split; };
    const Case cases[] = {
        { 1, nullptr },
        { 2, "auto" },
        { 2, "weights" },
    };
    const int64_t D = 3072;
    (void)&mossimage::step;
    for (const Case& tc : cases) {
        for (int rank = 0; rank < tc.world; ++rank) {
            MetaKV mk = moss_meta();
            RadParam opt{};
            if (tc.tp_split) {
                opt = RAD_STR("tp-split", tc.tp_split);
                mk.m.options = &opt;
                mk.m.n_options = 1;
            }
            RadBuilder b;
            RadBuildCtx ctx = moss_ctx(mk.meta(), rank, tc.world);
            REQUIRE_EQ(mossimage::declare(&b, mk.meta(), &ctx), RAD_OK);

            REQUIRE_EQ(b.lora_roots.size(), (size_t)1);
            CHECK_EQ(b.lora_roots[0].first, std::string("transformer."));
            CHECK(b.lora_roots[0].second.find("diffusion_model.") != std::string::npos);
            CHECK(b.lora_roots[0].second.find("lora_unet_") != std::string::npos);

            REQUIRE_EQ(b.lora_aliases.size(), (size_t)3);
            std::set<std::string> srcs;
            for (const RecMap& mp : b.maps)
                for (const std::string& s : mp.src) srcs.insert(s);

            const char* targets[3] = { "layers.#.proj.q", "layers.#.proj.k", "layers.#.proj.v" };
            for (int i = 0; i < 3; ++i) {
                const auto& a = b.lora_aliases[(size_t)i];
                CHECK_EQ(a.native, std::string("transformer."));
                CHECK_EQ(a.from, std::string("layers.#.proj.qkv"));
                CHECK_EQ(a.to, std::string(targets[i]));
                CHECK_EQ(a.from_lo, (int64_t)i * D);
                CHECK_EQ(a.from_hi, (int64_t)(i + 1) * D);
                CHECK_EQ(a.to_lo, (int64_t)0);

                for (const char* idx : { "0", "41" }) {
                    std::string ck = a.native + a.to;
                    ck.replace(ck.find('#'), 1, idx);
                    CHECK(srcs.count(ck + ".weight"));
                }
            }
        }
    }
}

RAD_TEST_MAIN()
