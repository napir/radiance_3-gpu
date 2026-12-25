/* Recording and host-kernel tests for VoxCPM2 (arch/voxcpm2 + conv1d_dw dil + fsq_tanh_round +
 * cfg_zero_euler); runs without model weights or GPU. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "plugin_loader.h"
#include "../arch/voxcpm2/voxcpm2.cpp"

#include <cmath>
#include <cstring>

static RadAudioGenDecl g_last_agen{};
static int g_agen_calls = 0;

extern "C" int rad_declare_audio_generator(RadBuilder*, const RadAudioGenDecl* d) {
    if (d) g_last_agen = *d;
    ++g_agen_calls;
    return RAD_OK;
}
extern "C" int rad_audio_kind(RadBuilder*, int32_t) { return RAD_OK; }

namespace {

struct Fixture {
    RadBuilder b;
    RadBuildCtx ctx{};
    RadModelMeta meta{};
    RadParam opts[4]{};
    const char* kv_k[3] = {
        "residual_lm_num_layers",
        "encoder_config.num_layers",
        "dit_config.num_layers",
    };
    const char* kv_v[3] = { "2", "2", "2" };

    explicit Fixture(int64_t lanes = 2, const char* clone_mode = nullptr, int64_t voc_chunk = 0,
                     bool cpu_only = false, bool iq8r = false) {
        g_agen_calls = 0;
        g_last_agen = RadAudioGenDecl{};
        if (cpu_only) b.refuse.insert("add_rmsnorm");
        if (iq8r) {
            RadEncoding e{};
            std::snprintf(e.scheme, sizeof e.scheme, "affine");
            std::snprintf(e.transform, sizeof e.transform, "fwht128");
            e.n_planes = 3;
            std::snprintf(e.plane[0].role, sizeof e.plane[0].role, "codes");
            e.plane[0].dtype = RAD_I8;
            e.plane[0].block[0] = 1;
            e.plane[0].block[1] = 1;
            std::snprintf(e.plane[1].role, sizeof e.plane[1].role, "scale");
            e.plane[1].dtype = RAD_U8;
            e.plane[1].block[0] = 1;
            e.plane[1].block[1] = 256;
            std::snprintf(e.plane[2].role, sizeof e.plane[2].role, "scale.1");
            e.plane[2].dtype = RAD_BF16;
            e.plane[2].block[0] = 1;
            e.plane[2].block[1] = 0;
            for (const char* k : { "qkv.weight", ".o.weight", "gate_up.weight", "down.weight" })
                b.encs.push_back({ k, e });
        }
        ctx.world_size = 1;
        ctx.rank = 0;
        ctx.max_seqs = lanes;
        ctx.max_tok = voxcpm2::kMaxPrompt;
        ctx.max_ctx = voxcpm2::kTotalCtx;
        meta.n_layers = 2; /* compact layer count for fast host recording tests */
        meta.n_vocab = 73448;
        meta.n_kv = 3;
        meta.kv_key = kv_k;
        meta.kv_val = kv_v;
        int nopt = 0;
        if (clone_mode) opts[nopt++] = RAD_STR("clone-mode", clone_mode);
        if (voc_chunk > 0) opts[nopt++] = RAD_INT("voc-chunk", voc_chunk);
        meta.options = opts;
        meta.n_options = nopt;
        CHECK_OK(voxcpm2::declare(&b, &meta, &ctx));
    }

    voxcpm2::Model& model() { return voxcpm2::g_model[0]; }
};

static const RadKernelInfo* find_ref_kernel(KernelPlugin& kp, const char* op) {
    for (int i = 0; i < kp.count(); ++i) {
        const RadKernelInfo* k = kp.at(i);
        if (k && k->op && std::strcmp(k->op, op) == 0) return k;
    }
    return nullptr;
}

static RadTensor make_f32_2d(float* data, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = data;
    t.dtype = RAD_F32;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = c;
    t.stride[1] = 1;
    return t;
}

static RadTensor make_i32_1d(int32_t* data, int64_t n) {
    RadTensor t{};
    t.data = data;
    t.dtype = RAD_I32;
    t.rank = 1;
    t.shape[0] = n;
    t.stride[0] = 1;
    return t;
}

}  /* namespace */

TEST(voxcpm2_declarations_match_real_libref_schemas) {
    const auto ref_schemas = load_raw_schemas("libref.so");
    REQUIRE(!ref_schemas.empty());
    /* 1. CPU-only (libref vocabulary: add_rmsnorm undeclared). */
    {
        Fixture f(2, nullptr, 0, true);
        CHECK_EQ(g_agen_calls, 1);
        CHECK_EQ(g_last_agen.branches, 1);
        CHECK_EQ(g_last_agen.sample_rate, (int64_t)48000);
        CHECK_EQ(g_last_agen.samples_per_latent, (int64_t)7680);
        CHECK_EQ(g_last_agen.voc_context, (int64_t)5);
        CHECK_EQ(g_last_agen.ref_rate, (int64_t)16000);
        CHECK_EQ(g_last_agen.ref_hop, (int64_t)2560);
        CHECK_EQ(g_last_agen.ref_pad_left, 1);
        CHECK(g_last_agen.tmpl_ref != nullptr &&
              std::strstr(g_last_agen.tmpl_ref, "{ref_text}") != nullptr);
        CHECK(g_last_agen.tmpl_ref_instruct != nullptr &&
              std::strstr(g_last_agen.tmpl_ref_instruct, "{instructions}") != nullptr);

        for (const auto& op : f.b.ops) {
            if (!op.resolved) continue;
            REQUIRE(ref_schemas.count(op.op) != 0);
            const auto* s = ref_schemas.at(op.op);
            for (const auto& p : op.p) {
                bool known = false;
                for (int i = 0; i < s->n_params; ++i) known |= p.key == s->params[i].key;
                CHECK(known);
            }
            for (int i = 0; i < s->n_params; ++i) {
                if (!s->params[i].required) continue;
                CHECK(std::any_of(op.p.begin(), op.p.end(),
                                  [&](const auto& p) { return p.key == s->params[i].key; }));
            }
            size_t min_w = 0, max_w = 0;
            for (int i = 0; i < s->n_operands; ++i) {
                if (s->operands[i].role == RAD_OPD_WEIGHT) {
                    ++max_w;
                    if (!s->operands[i].optional) ++min_w;
                }
            }
            CHECK(op.w.size() >= min_w && op.w.size() <= max_w);
            for (auto w : op.w) CHECK(w != 0 && w <= f.b.weights.size());
        }
    }
    /* 2. GPU path (add_rmsnorm fused): every op must exist in libref U libgeneric (when built). */
    const auto gen_schemas = load_raw_schemas("libgeneric.so");
    if (!gen_schemas.empty()) {
        auto all_schemas = ref_schemas;
        for (const auto& kv : gen_schemas)
            all_schemas.emplace(kv.first, kv.second);
        Fixture f(2, nullptr, 0, false);
        for (const auto& op : f.b.ops) {
            REQUIRE(all_schemas.count(op.op) != 0);
            const auto* s = all_schemas.at(op.op);
            for (const auto& p : op.p) {
                bool known = false;
                for (int i = 0; i < s->n_params; ++i) known |= p.key == s->params[i].key;
                CHECK(known);
            }
        }
    }
}

TEST(voxcpm2_clone_mode_reference_and_refused_options) {
    Fixture f(1, "reference", 4);
    CHECK_EQ(g_last_agen.voc_chunk, (int64_t)4);
    CHECK_EQ(g_last_agen.ref_pad_left, 0);
    CHECK(g_last_agen.ref_item != nullptr &&
          std::strstr(g_last_agen.ref_item, "<|ref_audio_start|>") != nullptr);
    CHECK(g_last_agen.tmpl_ref != nullptr &&
          std::strstr(g_last_agen.tmpl_ref, "{references}") != nullptr);

    /* Probe check + refused: world_size != 1, bad voc-chunk, bad clone-mode. */
    RadArchProbe pr{};
    CHECK_OK(voxcpm2::probe(&f.meta, &pr));
    CHECK_EQ(pr.gen_audio, 1);
    CHECK_EQ(pr.chain_pays, (int)RAD_CHAIN_ALWAYS);

    RadBuilder b2;
    RadBuildCtx bad_ctx = f.ctx;
    bad_ctx.world_size = 2;
    CHECK_EQ(voxcpm2::declare(&b2, &f.meta, &bad_ctx), RAD_E_UNSUPPORTED);

    RadParam bad_opt = RAD_INT("voc-chunk", 9);
    RadModelMeta bad_meta = f.meta;
    bad_meta.options = &bad_opt;
    bad_meta.n_options = 1;
    CHECK_EQ(voxcpm2::declare(&b2, &bad_meta, &f.ctx), RAD_E_INVAL);

    bad_opt = RAD_STR("clone-mode", "bogus");
    CHECK_EQ(voxcpm2::declare(&b2, &bad_meta, &f.ctx), RAD_E_INVAL);
}

TEST(voxcpm2_prompt_frame_and_vocode_passes_lint_cleanly) {
    Fixture f(2, "continuation", 2);
    auto& m = f.model();

    /* 1. Prompt with 2 continuation reference patches at end of sequence (rows 4, 5 of T=6). */
    int32_t tokens[6] = { 10, 20, 30, 101, 0, 0 };
    int32_t pos[6] = { 0, 1, 2, 3, 4, 5 };
    int32_t cu[2] = { 0, 6 };
    int32_t ref_cu[2] = { 0, (int32_t)(2 * voxcpm2::kRefHop) };
    int32_t ref_len[1] = { (int32_t)(2 * voxcpm2::kRefHop) };
    int32_t ref_map[6] = { -1, -1, -1, -1, 0, 1 };
    int32_t last_row[1] = { 5 }, slot[1] = { 0 }, lane[1] = { 0 }, last_f[1] = { 1 };
    uint32_t seed[2] = { 123, 456 };
    int32_t kv_slots[6] = { 0, 1, 2, 3, 4, 5 }, bt[4] = { 0, 1, 2, 3 }, seqused[1] = { 6 };
    float ref_pcm[2 * voxcpm2::kRefHop]{};

    RadKVGroupBatch kvb{};
    kvb.group = m.kv;
    kvb.slot_mapping = kv_slots;
    kvb.block_table = bt;
    kvb.block_table_pitch = 4;
    kvb.seqused = seqused;

    RadAudioGenBatch A{};
    A.n_lane = 1;
    A.lane = lane;
    A.lane_h = lane;
    A.slot = slot;
    A.last = last_f;
    A.last_row = last_row;
    A.seed = seed;
    A.n_ref = 1;
    A.ref_samples = 2 * voxcpm2::kRefHop;
    A.ref_cu = ref_cu;
    A.ref_cu_h = ref_cu;
    A.ref_len_h = ref_len;
    A.ref_audio = ref_pcm;
    A.ref_frame_h = ref_map;

    RadBatch bp{};
    bp.gen = RAD_GEN_PASS_PROMPT;
    bp.n_tok = 6;
    bp.n_seq = 1;
    bp.max_q_len = 6;
    bp.token_ids = tokens;
    bp.positions = pos;
    bp.cu_seqlens = cu;
    bp.kv = &kvb;
    bp.n_kv_groups = 1;
    bp.agen_b = &A;

    RadCtx cp{};
    cp.b = &f.b;
    cp.batch = &bp;
    voxcpm2::step(&cp, &bp);
    CHECK(cp.step_fail.empty());
    CHECK_EQ(m.ref_ctx_n[0], (int64_t)2);
    /* Ensure reference audio + feat_encoder finish before op_embed writes transient lm.x. */
    int idx_venc_out = -1, idx_enc_lm = -1, idx_embed = -1;
    for (int i = 0; i < (int)cp.issues.size(); ++i) {
        if (cp.issues[(size_t)i].op == m.venc.op_cast_out) idx_venc_out = i;
        if (cp.issues[(size_t)i].op == m.op_enc_lm) idx_enc_lm = i;
        if (cp.issues[(size_t)i].op == m.op_embed) idx_embed = i;
    }
    CHECK(idx_venc_out >= 0 && idx_enc_lm > idx_venc_out && idx_embed > idx_enc_lm);
    CHECK_LINT(f.b, &cp);

    /* 2. Frame pass with 1 active lane: must issue 9 CFG-Zero* Euler steps + stop_status. */
    int32_t f_pos[1] = { 6 }, f_cu[2] = { 0, 1 }, f_frame[1] = { 0 };
    float f_cfg[1] = { 2.0f };
    kvb.seqused = f_pos;
    RadAudioGenBatch AF{};
    AF.n_lane = 1;
    AF.lane = lane;
    AF.lane_h = lane;
    AF.slot = slot;
    AF.frame = f_frame;
    AF.cfg = f_cfg;

    RadBatch bf{};
    bf.gen = RAD_GEN_PASS_FRAME;
    bf.n_tok = 1;
    bf.n_seq = 1;
    bf.max_q_len = 1;
    bf.positions = f_pos;
    bf.cu_seqlens = f_cu;
    bf.kv = &kvb;
    bf.n_kv_groups = 1;
    bf.agen_b = &AF;

    RadCtx cf{};
    cf.b = &f.b;
    cf.batch = &bf;
    voxcpm2::step(&cf, &bf);
    CHECK(cf.step_fail.empty());
    int euler_calls = 0, status_calls = 0;
    for (const auto& is : cf.issues) {
        if (is.op == m.op_euler) ++euler_calls;
        if (is.op == m.op_status) ++status_calls;
    }
    CHECK_EQ(euler_calls, (int)voxcpm2::kSteps);
    CHECK_EQ(status_calls, 1);
    CHECK_LINT(f.b, &cf);

    /* 3. Vocode chunk 0 (prepends 2 continuation ref patches) and chunk 1 (prepends 2 ref + 2 gen). */
    RadAudioGenBatch AV{};
    AV.voc_lane = 0;
    AV.voc_frame0 = 0;
    AV.voc_latents = 2;
    AV.voc_left = 0;
    AV.voc_right = 0;
    RadBatch bv{};
    bv.gen = RAD_GEN_PASS_VOCODE;
    bv.agen_b = &AV;
    RadCtx cv{};
    cv.b = &f.b;
    cv.batch = &bv;
    voxcpm2::step(&cv, &bv);
    CHECK(cv.step_fail.empty());
    int vlat_r_calls = 0;
    for (const auto& is : cv.issues)
        if (is.op == m.op_vlat_r) ++vlat_r_calls;
    CHECK_EQ(vlat_r_calls, 1);
    CHECK_LINT(f.b, &cv);
}

TEST(voxcpm2_text_prepare_blocks_control_token_injection) {
    char out[128];
    CHECK_EQ(voxcpm2::text_prepare(RAD_TEXT_INPUT, "  Hallo Welt! \n", out, sizeof(out)), 11);
    CHECK_EQ(std::strcmp(out, "Hallo Welt!"), 0);
    for (const char* tok : { "<|audio_start|>", "<|audio_end|>",
                             "<|ref_audio_start|>", "<|ref_audio_end|>" }) {
        CHECK_EQ(voxcpm2::text_prepare(RAD_TEXT_INPUT, tok, out, sizeof(out)), (int64_t)RAD_E_INVAL);
        CHECK_EQ(voxcpm2::text_prepare(RAD_TEXT_INSTRUCTIONS, tok, out, sizeof(out)),
                 (int64_t)RAD_E_INVAL);
        CHECK_EQ(voxcpm2::text_prepare(RAD_TEXT_REFERENCE, tok, out, sizeof(out)),
                 (int64_t)RAD_E_INVAL);
    }
}

TEST(voxcpm2_libref_kernels_fsq_cfg_zero_and_dilated_conv1d_dw) {
    KernelPlugin kp;
    REQUIRE(kp.open_named("libref", false));

    /* 1. fsq_tanh_round (including round-half-to-even + refused scale <= 0) */
    const RadKernelInfo* k_fsq = find_ref_kernel(kp, "fsq_tanh_round");
    REQUIRE(k_fsq != nullptr);
    {
        float x[4] = { 0.0f, 10.0f, -10.0f, 0.3f }, y[4]{};
        RadTensor ts[2] = { make_f32_2d(x, 1, 4), make_f32_2d(y, 1, 4) };
        RadParam ps[4] = { RAD_INT("M", 1), RAD_INT("n", 4), RAD_F64("scale", 9.0),
                           RAD_STR("dtype", "f32") };
        RadArgs a{};
        a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 4;
        CHECK_OK(k_fsq->launch(&a, nullptr));
        CHECK(std::fabs(y[0] - 0.0f) < 1e-6f);
        CHECK(std::fabs(y[1] - 1.0f) < 1e-6f);
        CHECK(std::fabs(y[2] + 1.0f) < 1e-6f);
        const float exp3 = std::nearbyintf(std::tanh(0.3f) * 9.0f) / 9.0f;
        CHECK(std::fabs(y[3] - exp3) < 1e-6f);

        ps[2] = RAD_F64("scale", 0.0);
        CHECK_EQ(k_fsq->launch(&a, nullptr), RAD_E_SHAPE);
    }

    /* 2. cfg_zero_euler (analytic check + v_neg == 0 stability) */
    const RadKernelInfo* k_eul = find_ref_kernel(kp, "cfg_zero_euler");
    REQUIRE(k_eul != nullptr);
    {
        float x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        /* vel [2*2, 2]: row 0 pos=(2,0), row 1 pos=(1,2), row 2 neg=(1,0), row 3 neg=(0,0) */
        float vel[8] = { 2.0f, 0.0f, 1.0f, 2.0f, 1.0f, 0.0f, 0.0f, 0.0f };
        float cfg[2] = { 2.0f, 2.0f };
        float dt[1] = { 0.5f };
        float y[4]{};
        RadTensor ts[5] = {
            make_f32_2d(x, 2, 2),
            make_f32_2d(vel, 4, 2),
            make_f32_2d(cfg, 2, 1),
            make_f32_2d(dt, 1, 1),
            make_f32_2d(y, 2, 2),
        };
        RadParam ps[3] = { RAD_INT("M", 2), RAD_INT("n", 2), RAD_STR("dtype", "f32") };
        RadArgs a{};
        a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 3;
        CHECK_OK(k_eul->launch(&a, nullptr));
        /* Row 0: dot_pn=2, dot_nn=1 => st=2 => ns=(2,0) => dphi=(2,0)+2*(0,0)=(2,0) => y=(0,2). */
        CHECK(std::fabs(y[0] - 0.0f) < 1e-5f);
        CHECK(std::fabs(y[1] - 2.0f) < 1e-5f);
        /* Row 1: v_neg=(0,0) => st=0 => dphi=2*(1,2)=(2,4) => y=(3-1, 4-2)=(2,2). */
        CHECK(std::fabs(y[2] - 2.0f) < 1e-5f);
        CHECK(std::fabs(y[3] - 2.0f) < 1e-5f);
    }

    /* 3. conv1d_dw with dilation=3 in f32 + refused dil=0 */
    const RadKernelInfo* k_dw = find_ref_kernel(kp, "conv1d_dw");
    REQUIRE(k_dw != nullptr);
    {
        /* 8 timesteps, 1 channel, k=3, dil=3 => taps at t-6, t-3, t with weights [1, 2, 3], bias 0.5 */
        float x[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, w[3] = { 1, 2, 3 }, b[1] = { 0.5f }, y[8]{};
        int32_t cu[2] = { 0, 8 };
        RadTensor ts[5] = {
            make_f32_2d(x, 8, 1),
            make_f32_2d(w, 1, 3),
            make_i32_1d(cu, 2),
            make_f32_2d(y, 8, 1),
            make_f32_2d(b, 1, 1),
        };
        RadParam ps[5] = { RAD_INT("M", 8), RAD_INT("n", 1), RAD_INT("k", 3), RAD_INT("dil", 3),
                           RAD_STR("dtype", "f32") };
        RadArgs a{};
        a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
        CHECK_OK(k_dw->launch(&a, nullptr));
        /* t=7: 1*x[1] + 2*x[4] + 3*x[7] + 0.5 = 2 + 10 + 24 + 0.5 = 36.5 */
        CHECK(std::fabs(y[7] - 36.5f) < 1e-5f);
        /* t=2: 3*x[2] + 0.5 = 9.5 (t-3=-1 and t-6=-4 are causal zero-padded) */
        CHECK(std::fabs(y[2] - 9.5f) < 1e-5f);

        ps[3] = RAD_INT("dil", 0);
        CHECK_EQ(k_dw->launch(&a, nullptr), RAD_E_SHAPE);
    }
}

TEST(voxcpm2_iq8r_all_four_stacks_and_isolated_two_lane_lint_cleanly) {
    /* 1. IQ8R encoding across all four Transformer stacks (base_lm, residual_lm, enc, dit)
     *    in isolated reference mode + 2 concurrent active lanes in FRAME. */
    Fixture f(2, "reference", 2, false, true);
    auto& m = f.model();
    CHECK(m.lm_i8);
    CHECK(m.res_i8);
    CHECK(m.enc.is_i8);
    CHECK(m.dit.is_i8);
    CHECK_EQ(m.lm_g8, (int64_t)256);
    CHECK_EQ(m.res_g8, (int64_t)256);
    CHECK_EQ(m.enc.g8, (int64_t)256);
    CHECK_EQ(m.dit.g8, (int64_t)256);

    int i8a8h_gemms = 0, had_quants = 0;
    for (const auto& op : f.b.ops) {
        if (op.op == "had_quant_act_i8g") ++had_quants;
        if (op.op == "gemm_nt_q") {
            for (const auto& p : op.p)
                if (p.key == "dtype" && p.sval == "i8a8h") ++i8a8h_gemms;
        }
    }
    /* 4 stacks * 2 layers * 4 linears = 32 IQ8R linears, each with its own had_quant_act_i8g. */
    CHECK_EQ(i8a8h_gemms, 32);
    CHECK_EQ(had_quants, 32);

    /* Isolated reference prompt: <|audio_prompt_start|>[ref0, ref1]<|audio_prompt_end|>text<|audio_start|>
     * Audio rows are [1, 2] of T=6 (NOT trailing), so ref_ctx_n[0] must stay 0. */
    int32_t tokens[6] = { 103, 0, 0, 104, 50, 101 };
    int32_t pos[6] = { 0, 1, 2, 3, 4, 5 };
    int32_t cu[2] = { 0, 6 };
    int32_t ref_cu[2] = { 0, (int32_t)(2 * voxcpm2::kRefHop) };
    int32_t ref_len[1] = { (int32_t)(2 * voxcpm2::kRefHop) };
    int32_t ref_map[6] = { -1, 0, 1, -1, -1, -1 };
    int32_t last_row[1] = { 5 }, slot[1] = { 0 }, lane[1] = { 0 }, last_f[1] = { 1 };
    uint32_t seed[2] = { 7, 9 };
    int32_t kv_slots[6] = { 0, 1, 2, 3, 4, 5 }, bt[4] = { 0, 1, 2, 3 }, seqused[1] = { 6 };
    float ref_pcm[2 * voxcpm2::kRefHop]{};

    RadKVGroupBatch kvb{};
    kvb.group = m.kv;
    kvb.slot_mapping = kv_slots;
    kvb.block_table = bt;
    kvb.block_table_pitch = 4;
    kvb.seqused = seqused;

    RadAudioGenBatch A{};
    A.n_lane = 1; A.lane = lane; A.lane_h = lane; A.slot = slot;
    A.last = last_f; A.last_row = last_row; A.seed = seed;
    A.n_ref = 1; A.ref_samples = 2 * voxcpm2::kRefHop;
    A.ref_cu = ref_cu; A.ref_cu_h = ref_cu; A.ref_len_h = ref_len;
    A.ref_audio = ref_pcm; A.ref_frame_h = ref_map;

    RadBatch bp{};
    bp.gen = RAD_GEN_PASS_PROMPT; bp.n_tok = 6; bp.n_seq = 1; bp.max_q_len = 6;
    bp.token_ids = tokens; bp.positions = pos; bp.cu_seqlens = cu;
    bp.kv = &kvb; bp.n_kv_groups = 1; bp.agen_b = &A;
    RadCtx cp{}; cp.b = &f.b; cp.batch = &bp;
    voxcpm2::step(&cp, &bp);
    CHECK(cp.step_fail.empty());
    CHECK_EQ(m.ref_ctx_n[0], (int64_t)0);
    CHECK_LINT(f.b, &cp);

    /* 2-lane concurrent FRAME pass: E = 4 CFG branches, 9 Euler steps, IQ8R GEMMs. */
    int32_t f_pos[2] = { 6, 4 }, f_cu[3] = { 0, 1, 2 }, f_lanes[2] = { 0, 1 };
    int32_t f_slots[2] = { 0, 1 }, f_frame[2] = { 0, 1 }, f_kv_slots[2] = { 6, 7 };
    int32_t f_bt[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }, f_seq[2] = { 7, 5 };
    float f_cfg[2] = { 2.0f, 1.5f };
    kvb.slot_mapping = f_kv_slots;
    kvb.block_table = f_bt;
    kvb.seqused = f_seq;
    RadAudioGenBatch AF{};
    AF.n_lane = 2; AF.lane = f_lanes; AF.lane_h = f_lanes; AF.slot = f_slots;
    AF.frame = f_frame; AF.cfg = f_cfg;
    RadBatch bf{};
    bf.gen = RAD_GEN_PASS_FRAME; bf.n_tok = 2; bf.n_seq = 2; bf.max_q_len = 1;
    bf.positions = f_pos; bf.cu_seqlens = f_cu; bf.kv = &kvb; bf.n_kv_groups = 1; bf.agen_b = &AF;
    RadCtx cf{}; cf.b = &f.b; cf.batch = &bf;
    voxcpm2::step(&cf, &bf);
    CHECK(cf.step_fail.empty());
    CHECK_LINT(f.b, &cf);
}

RAD_TEST_MAIN()
