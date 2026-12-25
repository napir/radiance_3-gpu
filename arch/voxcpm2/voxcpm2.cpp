/* voxcpm2 -- VoxCPM2 (OpenBMB): 2.38B tokenizer-free speech generator; 48 kHz mono output.
 *
 * ============================== THE MODEL ==============================
 *
 * Five networks run together (OpenBMB/VoxCPM `voxcpm2.py`, BF16 trunks + F32 AudioVAE V2, or
 * INT8/IQ8R trunks via LinearQ):
 *
 *   base_lm      28-layer MiniCPM4 (D=2048, FF=6144, 16Q/2KV, hd=128, eps=1e-5, LongRoPE via
 *                short_factor, use_mup=false, vocab=73448). Runs causal over the prompt and one
 *                row per lane per frame (KV layers 0..27).
 *   fsq_layer    Finite scalar quantisation (2048 -> 512 -> round(tanh(x) * 9) / 9 -> 2048),
 *                applied to audio rows in PROMPT and to every base_lm output row in FRAME.
 *   residual_lm  8-layer MiniCPM4 (same 2048/6144/16Q/2KV/128, no_rope=true, KV layers 28..35)
 *                over fusion_concat_proj([enc_outputs | audio_mask * feat_embed]).
 *   feat_decoder 12-layer LocalDiT (D=1024, FF=4096, 16Q/2KV, hd=128, non-causal, LongRoPE over
 *                11 rows: [mu_lm, mu_res, temb[k], cond[0..3], x[0..3]]). Ten sway Euler steps
 *                with CFG-Zero* (step 0 zero-init, 9 active steps), outputting one 4-latent patch
 *                ([4, 64] = 160 ms at 48 kHz) per frame.
 *   feat_encoder 12-layer LocalEncoder (same 1024/4096/16Q/2KV/128, non-causal, 5 rows per patch:
 *                [special_token, in_proj(p0..p3)]), CLS row 0 projected 1024 -> 2048.
 *   AudioVAE V2  Strictly causal 16 kHz encoder (hop 640, 2560 samples/patch) and strictly causal
 *                48 kHz super-resolution decoder (hop 1920, 7680 samples/patch, exact causal
 *                receptive field 20 latents = 5 patches), in F32.
 *
 * ============================== MODES ==============================
 *
 * All five VoxCPM2 user modes fit RadAudioGenDecl with one LM branch (CFG runs inside LocalDiT):
 *   1. Plain TTS:              "{input}<|audio_start|>"
 *   2. Voice design:           "({instructions}){input}<|audio_start|>"
 *   3. Continuation cloning:   "{ref_text}{input}<|audio_start|>{ref_audio}" (clone-mode=continuation)
 *   4. Controllable cloning:   "{ref_text}({instructions}){input}<|audio_start|>{ref_audio}" or
 *                              "{references}({instructions}){input}<|audio_start|>" (clone-mode=reference)
 *   5. Isolated ref cloning:   "{references}{input}<|audio_start|>" (clone-mode=reference)
 *
 * Single card (world = 1): 2.38B parameters, latency-bound per step.
 */
#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "audiovae.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace voxcpm2 {

using namespace rad::arch;

/* ================================================================== constants */
constexpr int64_t kMaxLanes = 4;
constexpr int64_t kMaxPrompt = 512;
constexpr int64_t kCap = 1024;
constexpr int64_t kTotalCtx = kMaxPrompt + kCap + 4;
constexpr int64_t kPatch = 4;
constexpr int64_t kLat = 64;
constexpr int64_t kPatchDim = kPatch * kLat;           /* 256 */
constexpr int64_t kSamplesPerLatent = 7680;            /* 4 * 1920 @ 48 kHz (160 ms) */
constexpr int64_t kSampleRate = 48000;
constexpr int64_t kRefRate = 16000;
constexpr int64_t kRefHop = 2560;                      /* 4 * 640 @ 16 kHz (160 ms) */
constexpr int64_t kRefMaxPatches = 125;                /* 20 s max reference clip */
constexpr int64_t kRefMaxLat = kRefMaxPatches * kPatch;
constexpr int64_t kRefMaxSamples = kRefMaxPatches * kRefHop;

constexpr int64_t kVocCtx = 5;                         /* exact causal RF = 20 latents = 5 patches */
constexpr int64_t kVocChunkDef = 2;
constexpr int64_t kVocChunkMax = 4;
constexpr int64_t kRowTabLen = 2048;                   /* covers max_lat (<=500) and ctx indices */

/* base_lm + residual_lm */
constexpr int64_t kD = 2048;
constexpr int64_t kFf = 6144;
constexpr int64_t kHeads = 16;
constexpr int64_t kKvHeads = 2;
constexpr int64_t kHd = 128;
constexpr int64_t kQd = kHeads * kHd;                  /* 2048 */
constexpr int64_t kKd = kKvHeads * kHd;                /* 256 */
constexpr int64_t kQkv = kQd + 2 * kKd;                /* 2560 */

/* feat_encoder + feat_decoder (LocalDiT) */
constexpr int64_t kDd = 1024;
constexpr int64_t kDFf = 4096;
constexpr int64_t kDHeads = 16;
constexpr int64_t kDKvHeads = 2;
constexpr int64_t kDHd = 128;
constexpr int64_t kDQd = kDHeads * kDHd;               /* 2048 */
constexpr int64_t kDKd = kDKvHeads * kDHd;             /* 256 */
constexpr int64_t kDQkv = kDQd + 2 * kDKd;             /* 2560 */
constexpr int64_t kEncSeq = 1 + kPatch;                /* 5: [cls, p0..p3] */
constexpr int64_t kDitSeq = 2 + 1 + kPatch + kPatch;   /* 11: [mu0, mu1, temb, cond0..3, x0..3] */
constexpr int64_t kSteps = 9;                          /* 10 Euler steps, step 0 is zero-init */
constexpr int64_t kFsqDim = 512;
static const double kFsqScale = 9.0;
static const double kEps = 1e-5;
constexpr int64_t kMinStop = 3;                        /* reference: i > min_len (2) -> frame >= 3 */

enum : int {
    kGrpLm   = 0,
    kGrpRes  = 100,
    kGrpEnc  = 200,
    kGrpDit  = 300,
    kGrpHead = 400,
    kGrpVoc  = 500,
    kGrpVenc = 600,
};

/* ================================================================== templates */
static const char* const kTmplPlain = "{input}<|audio_start|>";
static const char* const kTmplDesign = "({instructions}){input}<|audio_start|>";
/* Continuation cloning (clone-mode = continuation, default): transcript precedes input, ref audio
 * follows <|audio_start|> so generation continues the clip directly. */
static const char* const kTmplRefCont = "{ref_text}{input}<|audio_start|>{ref_audio}";
static const char* const kTmplRefContInst =
    "{ref_text}({instructions}){input}<|audio_start|>{ref_audio}";
/* Isolated reference cloning (clone-mode = reference): ref audio sits inside prompt tags before
 * input/instructions, decoupling timbre from prosody/continuation. */
static const char* const kRefItemIso = "{text}<|ref_audio_start|>{audio}<|ref_audio_end|>";
static const char* const kTmplRefIso = "{references}{input}<|audio_start|>";
static const char* const kTmplRefIsoInst = "{references}({instructions}){input}<|audio_start|>";

/* ================================================================== sub-networks */
/* One MiniCPM4 causal LM layer (used by base_lm with RoPE and residual_lm without RoPE). */
struct LmLayer {
    rad_weight n1 = 0, n2 = 0;
    LinearQ    qkv{}, o{}, gu{}, down{};
    rad_op     op_n1 = 0, op_rope = 0, op_kv = 0, op_q_cp = 0, op_attn = 0;
    rad_op     op_an2 = 0, op_add1 = 0, op_n2 = 0, op_act = 0, op_anx = 0, op_add2 = 0;
};

/* One non-causal MiniCPM4 local Transformer layer (feat_encoder and feat_decoder). */
struct LocalLayer {
    rad_weight n1 = 0, n2 = 0;
    LinearQ    qkv{}, o{}, gu{}, down{};
    rad_op     op_n1 = 0, op_rope = 0, op_attn = 0;
    rad_op     op_an2 = 0, op_add1 = 0, op_n2 = 0, op_act = 0, op_anx = 0, op_add2 = 0;
};

struct LocalStack {
    std::vector<LocalLayer> blk;
    int64_t    max_rows = 0, seq = 0;
    bool       is_i8 = false;
    int64_t    g8 = RAD_SCALE_GROUP;
    rad_weight nf = 0;
    rad_buf    b_x = 0, b_qkv = 0, b_h2 = 0, b_gu = 0;
    ActQ       a_h{}, a_attn{}, a_ff{};
    rad_buf    b_cu = 0, b_pos = 0;
    rad_op     op_cu = 0, op_pos = 0;
};

struct Model {
    Names   nm{""};
    Geom    g{};
    int64_t lanes = 0;
    int64_t n_lm = 28;
    int64_t n_res = 8;
    int64_t n_enc = 12;
    int64_t n_dit = 12;
    int64_t vc = kVocChunkDef;
    bool    ref_isolated = false;
    bool    have_vae = false;
    rad_kvgroup kv = 0;

    /* ---- base_lm + residual_lm shared activation buffers */
    bool    lm_i8 = false, res_i8 = false;
    int64_t lm_g8 = RAD_SCALE_GROUP, res_g8 = RAD_SCALE_GROUP;
    rad_weight w_tok = 0, w_rope = 0, w_lm_norm = 0, w_res_norm = 0;
    rad_op  op_embed = 0, op_lm_norm = 0, op_res_norm = 0;
    rad_buf b_x = 0, b_qkv = 0, b_q = 0, b_h2 = 0, b_gu = 0;
    ActQ    a_lm_h{}, a_lm_attn{}, a_lm_ff{};
    ActQ    a_res_h{}, a_res_attn{}, a_res_ff{};
    std::vector<LmLayer> lm, res;

    /* ---- FSQ + fusion + stop head */
    rad_weight w_fsq_in = 0, w_fsq_inb = 0, w_fsq_out = 0, w_fsq_outb = 0;
    rad_weight w_fuse = 0, w_fuseb = 0;
    rad_weight w_stop_p = 0, w_stop_pb = 0, w_stop_h = 0;
    rad_buf b_lm_out = 0, b_femb = 0, b_fcat = 0, b_fsq_h = 0;
    rad_buf b_stop_h = 0, b_slog = 0;
    rad_op  op_femb_zero = 0, op_femb_cp = 0, op_fcat_l = 0, op_fcat_r = 0;
    rad_op  op_fsq_in = 0, op_fsq_act = 0, op_fsq_out = 0;
    rad_op  op_fuse = 0;
    rad_op  op_stop_p = 0, op_stop_act = 0, op_stop_h = 0, op_status = 0;

    /* ---- persistent per-lane state */
    rad_buf b_lm_hid = 0;       /* [lanes, 2048] */
    rad_buf b_res_hid = 0;      /* [lanes, 2048] */
    rad_buf b_hist = 0;         /* [lanes, 256] last generated or ref patch */
    rad_buf b_noise = 0;        /* [lanes * kCap, 256] */
    rad_buf b_lat = 0;          /* [lanes * kCap, 256] all generated patches */
    rad_buf b_ref_ctx = 0;      /* [lanes * kVocCtx, 256] trailing continuation ref patches */
    rad_buf b_ended = 0, b_status = 0;
    rad_buf b_rowtab = 0;       /* [kRowTabLen] 0, 1, 2, ... */
    rad_buf b_ncu = 0, b_zero_p = 0, b_last_tmp = 0;
    rad_op  op_rowtab = 0, op_ncu = 0, op_randn = 0, op_zero_p = 0, op_hreset = 0;
    rad_op  op_plast = 0, op_lm_store = 0, op_res_store = 0;
    mutable int64_t ref_ctx_n[kMaxLanes]{};

    /* ---- feat_encoder (shared by PROMPT ref clips and FRAME generated patches) */
    LocalStack enc{};
    rad_weight w_enc_cls = 0, w_enc_in = 0, w_enc_inb = 0, w_enc_lm = 0, w_enc_lmb = 0;
    rad_buf b_enc_in = 0, b_enc_pack = 0, b_enc_z = 0, b_enc_sel = 0, b_enc_cls = 0, b_enc_n = 0;
    rad_buf b_enc_out = 0;
    rad_op  op_enc_in = 0, op_enc_z = 0, op_enc_cls = 0, op_enc_cp = 0, op_enc_flat = 0;
    rad_op  op_enc_sel = 0, op_enc_g = 0, op_enc_nf = 0, op_enc_lm = 0, op_enc_to_x = 0;

    /* ---- feat_decoder (LocalDiT) + CFG-Zero* flow matching */
    LocalStack dit{};
    rad_weight w_drope = 0, w_temb = 0, w_dt = 0;
    rad_weight w_lm_dit = 0, w_lm_ditb = 0, w_res_dit = 0, w_res_ditb = 0;
    rad_weight w_dit_cond = 0, w_dit_condb = 0, w_dit_in = 0, w_dit_inb = 0;
    rad_weight w_dit_out = 0, w_dit_outb = 0;
    rad_buf b_lm_cur = 0, b_res_cur = 0;
    rad_buf b_xlat = 0, b_hlat = 0, b_cemb = 0, b_xemb = 0;
    rad_buf b_dit_pack = 0, b_dit_z = 0, b_dit_oidx = 0, b_dit_sel = 0, b_dit_n = 0, b_vel = 0;
    rad_buf b_nidx = 0;
    rad_op  op_lm_g = 0, op_res_g = 0, op_h_g = 0;
    rad_op  op_nl[kMaxLanes]{}, op_nf = 0, op_noise_g = 0;
    rad_op  op_dit_zero = 0, op_lm_dit = 0, op_res_dit = 0, op_dit_cond = 0;
    rad_op  op_cond_cp0 = 0, op_cond_cp1 = 0, op_dit_z = 0, op_temb_b = 0;
    rad_op  op_dit_in = 0, op_x_cp0 = 0, op_x_cp1 = 0, op_dit_flat = 0;
    rad_op  op_dit_oidx = 0, op_dit_g = 0, op_dit_nf = 0, op_dit_out = 0;
    rad_op  op_euler = 0, op_lstore = 0, op_hstore = 0;

    /* ---- AudioVAE V2 (reference encoder + 48 kHz streaming decoder) */
    rad_buf     b_audio = 0;      /* [vc * kSamplesPerLatent, 1] f32 (audio_out) */
    rad_buf     b_vlat = 0;       /* [(kVocCtx + vc) * 4, 64] bf16 staging for chunk-0 ref ctx */
    rad_buf     b_ref_lat = 0;    /* [kRefMaxPatches, 256] bf16 (encoded reference patches) */
    rad_op      op_vlat_r = 0, op_vlat_g = 0, op_rctx_cp = 0, op_hclone = 0;
    AudioVaeDec vdec{};
    AudioVaeEnc venc{};
};

static Model g_model[MAX_SLOTS];

/* ================================================================== helpers */
static rad_buf pb(RadBuilder* b, Names& nm, const char* name, uint32_t dt,
                  std::initializer_list<int64_t> sh) {
    return decl_b(b, nm.f("%s", name), dt, sh, RAD_BUF_PERSIST);
}

static rad_buf tb(RadBuilder* b, Names& nm, const char* name, uint32_t dt,
                  std::initializer_list<int64_t> sh) {
    return decl_b(b, nm.f("%s", name), dt, sh);
}

static rad_weight W(RadBuilder* b, Names& nm, const char* dn, const char* src, uint32_t dt,
                    std::initializer_list<int64_t> sh, int grp) {
    return wcopy(b, nm.f("%s", dn), src, dt, sh, RAD_ACCESS_PER_TOKEN, grp);
}

static rad_op norm_op(RadBuilder* b, int64_t rows, int64_t n, rad_weight w, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", kEps),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w)),
              { x }, { y });
}

static rad_op add_norm_op(RadBuilder* b, int64_t rows, int64_t n, rad_weight w, rad_buf x,
                          rad_buf a, rad_buf y) {
    const rad_op h = RAD_OP_OPT(b, "add_rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                           RAD_F64("eps", kEps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w));
    return h ? rw(b, h, { x, a }, { x, y }) : 0;
}

static rad_op bias_op(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w,
                      rad_weight bias, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "gemm_nt_bias",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w, bias)),
              { x }, { y });
}

static rad_op fill_op(RadBuilder* b, int64_t rows, int64_t n, const char* dt, double v, rad_buf y) {
    return rw(b, RAD_OP(b, "fill",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", dt),
                                   RAD_F64("value", v)),
                        RAD_NOWEIGHTS),
              {}, { y });
}

static rad_op const_op(RadBuilder* b, const std::vector<int64_t>& v, rad_buf x, rad_buf y) {
    std::string src, mul, add;
    for (size_t j = 0; j < v.size(); ++j) {
        if (j) { src += ' '; mul += ' '; add += ' '; }
        src += "-1";
        mul += "0";
        add += std::to_string(v[j]);
    }
    return rw(b, RAD_OP(b, "int_affine",
                        RAD_PARAMS(RAD_RANGE("M", 1, (int64_t)v.size()),
                                   RAD_STR("src", src.c_str()), RAD_STR("mul", mul.c_str()),
                                   RAD_STR("add", add.c_str())),
                        RAD_NOWEIGHTS),
              { x }, { y });
}

/* ================================================================== causal LM stacks */
static int declare_lm_stack(RadBuilder* b, Model& m, std::vector<LmLayer>& layers, int64_t nl,
                            const char* dn_pre, const char* ckpt_pre, int grp0, int kv_base,
                            bool use_rope, bool& out_i8, int64_t& out_g8,
                            ActQ& a_h, ActQ& a_attn, ActQ& a_ff) {
    Names& nm = m.nm;
    const int64_t T = m.g.max_tok;
    layers.resize((size_t)nl);

    /* Probe layer 0 qkv to learn whether this stack is plain bf16 or int8/IQ8R. */
    Geom probe_g = m.g;
    probe_g.w_bf16 = true;
    {
        auto s0 = [&](const char* s) { return nm.ckpt("%s.layers.0.%s", ckpt_pre, s); };
        RAD_ARCH_TRY(layers[0].qkv.probe(b, nm, probe_g, nm.f("%s.0.qkv", dn_pre),
                                         { s0("self_attn.q_proj.weight"),
                                           s0("self_attn.k_proj.weight"),
                                           s0("self_attn.v_proj.weight") }));
        out_i8 = layers[0].qkv.probed_i8;
        out_g8 = layers[0].qkv.probed_g8;
    }

    Geom sg = m.g;
    sg.w_bf16 = !out_i8;
    a_h.x = tb(b, nm, nm.ckpt("%s.h", dn_pre), RAD_BF16, { T, kD });
    a_attn.x = tb(b, nm, nm.ckpt("%s.attn", dn_pre), RAD_BF16, { T, kQd });
    a_ff.x = tb(b, nm, nm.ckpt("%s.ff", dn_pre), RAD_BF16, { T, kFf });
    if (!a_h.x || !a_attn.x || !a_ff.x) return RAD_E_INVAL;
    RAD_ARCH_TRY(a_h.declare_qs(b, nm, sg, nm.f("%s.h", dn_pre), kD, T, out_i8, false, out_g8));
    RAD_ARCH_TRY(a_attn.declare_qs(b, nm, sg, nm.f("%s.attn", dn_pre), kQd, T, out_i8, false, out_g8));
    RAD_ARCH_TRY(a_ff.declare_qs(b, nm, sg, nm.f("%s.ff", dn_pre), kFf, T, out_i8, false, out_g8));

    bool fused_an = false;
    for (int64_t l = 0; l < nl; ++l) {
        LmLayer& L = layers[(size_t)l];
        const int li = (int)l, grp = grp0 + 1 + li;
        auto src = [&](const char* s) { return nm.ckpt("%s.layers.%d.%s", ckpt_pre, li, s); };
        auto dn = [&](const char* s) { return nm.f("%s.%d.%s", dn_pre, li, s); };
        L.n1 = wcopy(b, dn("attn_norm.weight"), src("input_layernorm.weight"), RAD_F32, { kD },
                     RAD_ACCESS_PER_TOKEN, grp);
        L.n2 = wcopy(b, dn("ffn_norm.weight"), src("post_attention_layernorm.weight"), RAD_F32,
                     { kD }, RAD_ACCESS_PER_TOKEN, grp);
        if (!L.n1 || !L.n2) return RAD_E_INVAL;

        RAD_ARCH_TRY(L.qkv.declare(b, nm, sg, dn("qkv"), kQkv, kD, RAD_SHARD_NONE, grp_layer(grp),
                                   { src("self_attn.q_proj.weight"),
                                     src("self_attn.k_proj.weight"),
                                     src("self_attn.v_proj.weight") },
                                   a_h, m.b_qkv, T));
        RAD_ARCH_TRY(L.o.declare(b, nm, sg, dn("o"), kD, kQd, RAD_SHARD_NONE, grp_layer(grp),
                                 { src("self_attn.o_proj.weight") }, a_attn, m.b_h2, T));
        RAD_ARCH_TRY(L.gu.declare(b, nm, sg, dn("gate_up"), 2 * kFf, kD, RAD_SHARD_NONE,
                                  grp_layer(grp),
                                  { src("mlp.gate_proj.weight"), src("mlp.up_proj.weight") },
                                  a_h, m.b_gu, T));
        RAD_ARCH_TRY(L.down.declare(b, nm, sg, dn("down"), kD, kFf, RAD_SHARD_NONE, grp_layer(grp),
                                    { src("mlp.down_proj.weight") }, a_ff, m.b_h2, T));

        if (l == 0) {
            L.op_n1 = norm_op(b, T, kD, L.n1, m.b_x, a_h.x);
            L.op_an2 = add_norm_op(b, T, kD, L.n2, m.b_x, m.b_h2, a_h.x);
            fused_an = L.op_an2 != 0;
        } else {
            if (!fused_an) L.op_n1 = norm_op(b, T, kD, L.n1, m.b_x, a_h.x);
            if (fused_an) L.op_an2 = add_norm_op(b, T, kD, L.n2, m.b_x, m.b_h2, a_h.x);
        }
        if (use_rope) {
            L.op_rope = rw(b, RAD_OP(b, "ds41_rope_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                RAD_INT("n_head", kHeads + kKvHeads),
                                                RAD_INT("head_dim", kHd), RAD_INT("rot", kHd),
                                                RAD_INT("off", 0), RAD_STR("mode", "neox"),
                                                RAD_INT("inverse", 0), RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { m.b_qkv }, { m.b_qkv });
            if (!L.op_rope) return RAD_E_INVAL;
        }
        L.op_kv = rw(b, RAD_OP(b, "kv_store",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd),
                                          RAD_INT("n_head_kv", kKvHeads),
                                          RAD_INT("block_size", RAD_KV_BLOCK),
                                          RAD_STR("kv_dtype", m.g.kv_dtype)),
                               RAD_NOWEIGHTS),
                     { m.b_qkv }, {});
        L.op_q_cp = cast_op(b, T, kQd, "bf16", "bf16", m.b_qkv, m.b_q);
        L.op_attn = rw(b, RAD_OP(b, "attn_paged",
                                 RAD_PARAMS(RAD_RANGE("q_len", 1, T), RAD_INT("head_dim", kHd),
                                            RAD_INT("gqa", kHeads / kKvHeads), RAD_INT("causal", 1),
                                            RAD_INT("window", 0), RAD_INT("n_head", kHeads),
                                            RAD_INT("block_size", RAD_KV_BLOCK),
                                            RAD_INT("max_seqs", m.g.max_seqs),
                                            RAD_INT("max_ctx", m.g.max_ctx),
                                            RAD_STR("q_dtype", "bf16"),
                                            RAD_STR("kv_dtype", m.g.kv_dtype)),
                                 RAD_NOWEIGHTS),
                       { m.b_q }, { a_attn.x });
        if (!fused_an) {
            L.op_add1 = add_op(b, T, kD, m.b_x, m.b_h2, m.b_x);
            L.op_n2 = norm_op(b, T, kD, L.n2, m.b_x, a_h.x);
        }
        L.op_act = rows_op(b, "silu_mul", T, kFf, { m.b_gu }, { a_ff.x });
        if (((l == 0 || !fused_an) && !L.op_n1) || !L.op_kv || !L.op_q_cp || !L.op_attn ||
            (fused_an ? !L.op_an2 : (!L.op_add1 || !L.op_n2)) || !L.op_act)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, kv_base + li, m.kv));
    }
    for (int64_t l = 0; l < nl; ++l) {
        LmLayer& L = layers[(size_t)l];
        if (fused_an && l + 1 < nl) {
            L.op_anx = add_norm_op(b, T, kD, layers[(size_t)l + 1].n1, m.b_x, m.b_h2, a_h.x);
            if (!L.op_anx) return RAD_E_INVAL;
        } else {
            L.op_add2 = add_op(b, T, kD, m.b_x, m.b_h2, m.b_x);
            if (!L.op_add2) return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

static void step_lm_stack(RadCtx* c, const RadBatch* batch, const Model& m,
                          const std::vector<LmLayer>& layers, int kv_base, bool use_rope,
                          const ActQ& a_h, const ActQ& a_attn, const ActQ& a_ff) {
    const int64_t T = batch->n_tok;
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const RadOperand rope = RAD_W(m.w_rope);
    const RadKVGroupBatch* kvb = kv_batch(batch, m.kv);
    const RadOperand bt = praw2(kvb->block_table, RAD_I32, batch->n_seq, kvb->block_table_pitch);
    const RadOperand bcu = praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1);
    const int64_t nl = (int64_t)layers.size();

    RAD_ISSUE_N(c, layers[0].op_n1, T, brows(m.b_x, T), RAD_W(layers[0].n1), brows(a_h.x, T));
    for (int64_t l = 0; l < nl; ++l) {
        const LmLayer& L = layers[(size_t)l];
        const int kl = kv_base + (int)l;
        L.qkv.step(c, a_h, m.b_qkv, T);
        if (use_rope)
            RAD_ISSUE_N(c, L.op_rope, T, bcol(m.b_qkv, 0, kQd + kKd, T), rope, pos);
        RAD_ISSUE_N(c, L.op_kv, T, bcol(m.b_qkv, kQd, kKd, T), bcol(m.b_qkv, kQd + kKd, kKd, T),
                    praw(kvb->slot_mapping, RAD_I32, T), kv_cache(m.kv, kl));
        RAD_ISSUE_N(c, L.op_q_cp, T, bcol(m.b_qkv, 0, kQd, T), brows(m.b_q, T));
        RAD_ISSUE_N(c, L.op_attn, batch->max_q_len, brows(m.b_q, T), kv_cache(m.kv, kl),
                    bt, praw(kvb->seqused, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE, bcu,
                    brows(a_attn.x, T));
        L.o.step(c, a_attn, m.b_h2, T);
        if (L.op_an2) {
            RAD_ISSUE_N(c, L.op_an2, T, brows(m.b_x, T), brows(m.b_h2, T), RAD_W(L.n2),
                        brows(a_h.x, T));
        } else {
            RAD_ISSUE_N(c, L.op_add1, T, brows(m.b_x, T), brows(m.b_h2, T), brows(m.b_x, T));
            RAD_ISSUE_N(c, L.op_n2, T, brows(m.b_x, T), RAD_W(L.n2), brows(a_h.x, T));
        }
        L.gu.step(c, a_h, m.b_gu, T);
        RAD_ISSUE_N(c, L.op_act, T, brows(m.b_gu, T), brows(a_ff.x, T));
        L.down.step(c, a_ff, m.b_h2, T);
        if (L.op_anx) {
            RAD_ISSUE_N(c, L.op_anx, T, brows(m.b_x, T), brows(m.b_h2, T),
                        RAD_W(layers[(size_t)l + 1].n1), brows(a_h.x, T));
        } else {
            RAD_ISSUE_N(c, L.op_add2, T, brows(m.b_x, T), brows(m.b_h2, T), brows(m.b_x, T));
            if (l + 1 < nl)
                RAD_ISSUE_N(c, layers[(size_t)l + 1].op_n1, T, brows(m.b_x, T),
                            RAD_W(layers[(size_t)l + 1].n1), brows(a_h.x, T));
        }
    }
}

/* ================================================================== non-causal local stacks */
static int declare_local_stack(RadBuilder* b, Model& m, LocalStack& s, int64_t nl,
                               const char* dn_pre, const char* ckpt_pre, int64_t max_entries,
                               int64_t seq, int grp0) {
    Names& nm = m.nm;
    const int64_t R = max_entries * seq;
    s.max_rows = R;
    s.seq = seq;
    s.blk.resize((size_t)nl);

    Geom probe_g = m.g;
    probe_g.w_bf16 = true;
    {
        auto s0 = [&](const char* k) { return nm.ckpt("%s.layers.0.%s", ckpt_pre, k); };
        RAD_ARCH_TRY(s.blk[0].qkv.probe(b, nm, probe_g, nm.f("%s.0.qkv", dn_pre),
                                        { s0("self_attn.q_proj.weight"),
                                          s0("self_attn.k_proj.weight"),
                                          s0("self_attn.v_proj.weight") }));
        s.is_i8 = s.blk[0].qkv.probed_i8;
        s.g8 = s.blk[0].qkv.probed_g8;
    }

    Geom sg = m.g;
    sg.w_bf16 = !s.is_i8;
    sg.max_tok = R;
    s.b_x = pb(b, nm, nm.ckpt("%s.x", dn_pre), RAD_BF16, { R, kDd });
    s.b_qkv = tb(b, nm, nm.ckpt("%s.qkv", dn_pre), RAD_BF16, { R, kDQkv });
    s.b_h2 = tb(b, nm, nm.ckpt("%s.h2", dn_pre), RAD_BF16, { R, kDd });
    s.b_gu = tb(b, nm, nm.ckpt("%s.gu", dn_pre), RAD_BF16, { R, 2 * kDFf });
    s.a_h.x = tb(b, nm, nm.ckpt("%s.h", dn_pre), RAD_BF16, { R, kDd });
    s.a_attn.x = tb(b, nm, nm.ckpt("%s.attn", dn_pre), RAD_BF16, { R, kDQd });
    s.a_ff.x = tb(b, nm, nm.ckpt("%s.ff", dn_pre), RAD_BF16, { R, kDFf });
    s.b_cu = pb(b, nm, nm.ckpt("%s.cu", dn_pre), RAD_I32, { max_entries + 1 });
    s.b_pos = pb(b, nm, nm.ckpt("%s.pos", dn_pre), RAD_I32, { R });
    if (!s.b_x || !s.b_qkv || !s.b_h2 || !s.b_gu || !s.a_h.x || !s.a_attn.x || !s.a_ff.x ||
        !s.b_cu || !s.b_pos)
        return RAD_E_INVAL;
    RAD_ARCH_TRY(s.a_h.declare_qs(b, nm, sg, nm.f("%s.h", dn_pre), kDd, R, s.is_i8, false, s.g8));
    RAD_ARCH_TRY(s.a_attn.declare_qs(b, nm, sg, nm.f("%s.attn", dn_pre), kDQd, R, s.is_i8, false, s.g8));
    RAD_ARCH_TRY(s.a_ff.declare_qs(b, nm, sg, nm.f("%s.ff", dn_pre), kDFf, R, s.is_i8, false, s.g8));

    s.op_cu = iota_op(b, max_entries + 1, 0, seq, s.b_cu);
    s.op_pos = rw(b, RAD_OP(b, "iota",
                            RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("start", 0),
                                       RAD_INT("step", 1), RAD_INT("period", seq)),
                            RAD_NOWEIGHTS),
                  {}, { s.b_pos });
    s.nf = wcopy(b, nm.f("%s.norm.weight", dn_pre), nm.ckpt("%s.norm.weight", ckpt_pre),
                 RAD_F32, { kDd }, RAD_ACCESS_PER_TOKEN, grp0);
    if (!s.op_cu || !s.op_pos || !s.nf) return RAD_E_INVAL;

    bool fused_an = false;
    for (int64_t l = 0; l < nl; ++l) {
        LocalLayer& L = s.blk[(size_t)l];
        const int li = (int)l, grp = grp0 + 1 + li;
        auto src = [&](const char* k) { return nm.ckpt("%s.layers.%d.%s", ckpt_pre, li, k); };
        auto dn = [&](const char* k) { return nm.f("%s.%d.%s", dn_pre, li, k); };
        L.n1 = wcopy(b, dn("attn_norm.weight"), src("input_layernorm.weight"), RAD_F32, { kDd },
                     RAD_ACCESS_PER_TOKEN, grp);
        L.n2 = wcopy(b, dn("ffn_norm.weight"), src("post_attention_layernorm.weight"), RAD_F32,
                     { kDd }, RAD_ACCESS_PER_TOKEN, grp);
        if (!L.n1 || !L.n2) return RAD_E_INVAL;

        RAD_ARCH_TRY(L.qkv.declare(b, nm, sg, dn("qkv"), kDQkv, kDd, RAD_SHARD_NONE,
                                   grp_layer(grp),
                                   { src("self_attn.q_proj.weight"),
                                     src("self_attn.k_proj.weight"),
                                     src("self_attn.v_proj.weight") },
                                   s.a_h, s.b_qkv, R));
        RAD_ARCH_TRY(L.o.declare(b, nm, sg, dn("o"), kDd, kDQd, RAD_SHARD_NONE, grp_layer(grp),
                                 { src("self_attn.o_proj.weight") }, s.a_attn, s.b_h2, R));
        RAD_ARCH_TRY(L.gu.declare(b, nm, sg, dn("gate_up"), 2 * kDFf, kDd, RAD_SHARD_NONE,
                                  grp_layer(grp),
                                  { src("mlp.gate_proj.weight"), src("mlp.up_proj.weight") },
                                  s.a_h, s.b_gu, R));
        RAD_ARCH_TRY(L.down.declare(b, nm, sg, dn("down"), kDd, kDFf, RAD_SHARD_NONE,
                                    grp_layer(grp), { src("mlp.down_proj.weight") },
                                    s.a_ff, s.b_h2, R));

        if (l == 0) {
            L.op_n1 = norm_op(b, R, kDd, L.n1, s.b_x, s.a_h.x);
            L.op_an2 = add_norm_op(b, R, kDd, L.n2, s.b_x, s.b_h2, s.a_h.x);
            fused_an = L.op_an2 != 0;
        } else {
            if (!fused_an) L.op_n1 = norm_op(b, R, kDd, L.n1, s.b_x, s.a_h.x);
            if (fused_an) L.op_an2 = add_norm_op(b, R, kDd, L.n2, s.b_x, s.b_h2, s.a_h.x);
        }
        L.op_rope = rw(b, RAD_OP(b, "ds41_rope_rows",
                                 RAD_PARAMS(RAD_RANGE("M", 1, R),
                                            RAD_INT("n_head", kDHeads + kDKvHeads),
                                            RAD_INT("head_dim", kDHd), RAD_INT("rot", kDHd),
                                            RAD_INT("off", 0), RAD_STR("mode", "neox"),
                                            RAD_INT("inverse", 0), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { s.b_qkv, s.b_pos }, { s.b_qkv });
        L.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                 RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("head_dim", kDHd),
                                            RAD_INT("gqa", kDHeads / kDKvHeads),
                                            RAD_INT("causal", 0), RAD_STR("dtype", "bf16"),
                                            RAD_INT("max_seqlen", seq)),
                                 RAD_NOWEIGHTS),
                       { s.b_qkv, s.b_cu }, { s.a_attn.x });
        if (!fused_an) {
            L.op_add1 = add_op(b, R, kDd, s.b_x, s.b_h2, s.b_x);
            L.op_n2 = norm_op(b, R, kDd, L.n2, s.b_x, s.a_h.x);
        }
        L.op_act = rows_op(b, "silu_mul", R, kDFf, { s.b_gu }, { s.a_ff.x });
        if (((l == 0 || !fused_an) && !L.op_n1) || !L.op_rope || !L.op_attn ||
            (fused_an ? !L.op_an2 : (!L.op_add1 || !L.op_n2)) || !L.op_act)
            return RAD_E_INVAL;
    }
    for (int64_t l = 0; l < nl; ++l) {
        LocalLayer& L = s.blk[(size_t)l];
        if (fused_an && l + 1 < nl) {
            L.op_anx = add_norm_op(b, R, kDd, s.blk[(size_t)l + 1].n1, s.b_x, s.b_h2, s.a_h.x);
            if (!L.op_anx) return RAD_E_INVAL;
        } else {
            L.op_add2 = add_op(b, R, kDd, s.b_x, s.b_h2, s.b_x);
            if (!L.op_add2) return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

static void step_local_stack(RadCtx* c, const Model& m, const LocalStack& s, int64_t E) {
    const int64_t R = E * s.seq;
    const RadOperand cu = brows(s.b_cu, E + 1);
    const RadOperand pos = brows(s.b_pos, R);
    const RadOperand rope = RAD_W(m.w_drope);
    const int64_t nl = (int64_t)s.blk.size();

    RAD_ISSUE_N(c, s.op_cu, E + 1, cu);
    RAD_ISSUE_N(c, s.op_pos, R, pos);
    RAD_ISSUE_N(c, s.blk[0].op_n1, R, brows(s.b_x, R), RAD_W(s.blk[0].n1), brows(s.a_h.x, R));
    for (int64_t l = 0; l < nl; ++l) {
        const LocalLayer& L = s.blk[(size_t)l];
        L.qkv.step(c, s.a_h, s.b_qkv, R);
        RAD_ISSUE_N(c, L.op_rope, R, bcol(s.b_qkv, 0, kDQd + kDKd, R), rope, pos);
        RAD_ISSUE_N(c, L.op_attn, R, bcol(s.b_qkv, 0, kDQd, R), bcol(s.b_qkv, kDQd, kDKd, R),
                    bcol(s.b_qkv, kDQd + kDKd, kDKd, R), cu, brows(s.a_attn.x, R));
        L.o.step(c, s.a_attn, s.b_h2, R);
        if (L.op_an2) {
            RAD_ISSUE_N(c, L.op_an2, R, brows(s.b_x, R), brows(s.b_h2, R), RAD_W(L.n2),
                        brows(s.a_h.x, R));
        } else {
            RAD_ISSUE_N(c, L.op_add1, R, brows(s.b_x, R), brows(s.b_h2, R), brows(s.b_x, R));
            RAD_ISSUE_N(c, L.op_n2, R, brows(s.b_x, R), RAD_W(L.n2), brows(s.a_h.x, R));
        }
        L.gu.step(c, s.a_h, s.b_gu, R);
        RAD_ISSUE_N(c, L.op_act, R, brows(s.b_gu, R), brows(s.a_ff.x, R));
        L.down.step(c, s.a_ff, s.b_h2, R);
        if (L.op_anx) {
            RAD_ISSUE_N(c, L.op_anx, R, brows(s.b_x, R), brows(s.b_h2, R),
                        RAD_W(s.blk[(size_t)l + 1].n1), brows(s.a_h.x, R));
        } else {
            RAD_ISSUE_N(c, L.op_add2, R, brows(s.b_x, R), brows(s.b_h2, R), brows(s.b_x, R));
            if (l + 1 < nl)
                RAD_ISSUE_N(c, s.blk[(size_t)l + 1].op_n1, R, brows(s.b_x, R),
                            RAD_W(s.blk[(size_t)l + 1].n1), brows(s.a_h.x, R));
        }
    }
}

/* ================================================================== declare */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    if (ctx->world_size != 1) {
        fprintf(stderr, "radiance: voxcpm2 runs on one device (world_size=1; got %d)\n",
                ctx->world_size);
        return RAD_E_UNSUPPORTED;
    }

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;
    Geom& g = m.g;
    g.dtype = "bf16";
    g.world = 1;
    g.rank = 0;
    g.n_vocab_all = meta->n_vocab > 0 ? meta->n_vocab : rad_meta_geti(meta, "lm_config.vocab_size", 73448);
    g.n_embd = kD;
    g.n_layer = meta->n_layers > 0 ? meta->n_layers : rad_meta_geti(meta, "lm_config.num_hidden_layers", 28);
    m.n_lm = g.n_layer;
    m.n_res = rad_meta_geti(meta, "residual_lm_num_layers", 8);
    m.n_enc = rad_meta_geti(meta, "encoder_config.num_layers", 12);
    m.n_dit = rad_meta_geti(meta, "dit_config.num_layers", 12);
    if (m.n_lm < 1 || m.n_lm > 64 || m.n_res < 1 || m.n_res > 64 ||
        m.n_enc < 1 || m.n_enc > 64 || m.n_dit < 1 || m.n_dit > 64)
        return RAD_E_INVAL;

    m.lanes = std::min<int64_t>(ctx->max_seqs > 0 ? ctx->max_seqs : 1, kMaxLanes);
    g.max_seqs = m.lanes;
    g.max_tok = kMaxPrompt;
    g.max_ctx = kTotalCtx;

    /* Plugin options: voc-chunk (1..4, default 2) and clone-mode (continuation|reference). */
    m.vc = rad_param_geti(meta->options, meta->n_options, "voc-chunk", kVocChunkDef);
    if (m.vc < 1 || m.vc > kVocChunkMax) {
        fprintf(stderr, "radiance: voxcpm2 voc-chunk %lld outside 1..%lld\n", (long long)m.vc,
                (long long)kVocChunkMax);
        return RAD_E_INVAL;
    }
    const char* cm = rad_param_gets(meta->options, meta->n_options, "clone-mode", "continuation");
    if (cm && std::strcmp(cm, "reference") == 0) {
        m.ref_isolated = true;
    } else if (cm && std::strcmp(cm, "continuation") != 0) {
        fprintf(stderr, "radiance: voxcpm2 clone-mode '%s': use continuation or reference\n", cm);
        return RAD_E_INVAL;
    }
    m.have_vae = true;

    /* ---- 1. Unified 36-layer paged KV group (base_lm 0..n_lm-1, residual_lm n_lm..n_lm+n_res-1) */
    {
        RadKVGroupDecl kdcl{};
        kdcl.kind = RAD_KV_FULL;
        kdcl.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
        kdcl.n_head_kv = kKvHeads;
        kdcl.head_dim = kHd;
        m.kv = rad_decl_kv_group(b, nm.f("kv_lm"), &kdcl);
        if (!m.kv) return RAD_E_INVAL;
        g.kv_dtype = rad_dtype_name(kdcl.dtype);
    }

    const int64_t T = g.max_tok, V = g.n_vocab_all, Lx = m.lanes, L2 = 2 * Lx;
    m.w_tok = W(b, nm, "lm.tok.weight", "base_lm.embed_tokens.weight", RAD_BF16, { V, kD }, kGrpLm);
    m.w_rope = W(b, nm, "lm.rope", "voxcpm2.rope", RAD_F32, { 8192, kHd }, kGrpLm);
    m.w_lm_norm = W(b, nm, "lm.norm.weight", "base_lm.norm.weight", RAD_F32, { kD }, kGrpLm);
    m.w_res_norm = W(b, nm, "res.norm.weight", "residual_lm.norm.weight", RAD_F32, { kD }, kGrpRes);
    if (!m.w_tok || !m.w_rope || !m.w_lm_norm || !m.w_res_norm) return RAD_E_INVAL;

    m.b_x = tb(b, nm, "lm.x", RAD_BF16, { T, kD });
    m.b_qkv = tb(b, nm, "lm.qkv", RAD_BF16, { T, kQkv });
    m.b_q = tb(b, nm, "lm.q", RAD_BF16, { T, kQd });
    m.b_h2 = tb(b, nm, "lm.h2", RAD_BF16, { T, kD });
    m.b_gu = tb(b, nm, "lm.gu", RAD_BF16, { T, 2 * kFf });
    if (!m.b_x || !m.b_qkv || !m.b_q || !m.b_h2 || !m.b_gu) return RAD_E_INVAL;

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", kD),
                                         RAD_INT("n_vocab", V), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_x });
    if (!m.op_embed) return RAD_E_INVAL;

    RAD_ARCH_TRY(declare_lm_stack(b, m, m.lm, m.n_lm, "lm", "base_lm", kGrpLm, 0, true,
                                  m.lm_i8, m.lm_g8, m.a_lm_h, m.a_lm_attn, m.a_lm_ff));
    RAD_ARCH_TRY(declare_lm_stack(b, m, m.res, m.n_res, "res", "residual_lm", kGrpRes,
                                  (int)m.n_lm, false, m.res_i8, m.res_g8,
                                  m.a_res_h, m.a_res_attn, m.a_res_ff));

    /* ---- 2. FSQ, fusion_concat_proj, stop head */
    m.w_fsq_in = W(b, nm, "fsq.in.weight", "fsq_layer.in_proj.weight", RAD_BF16,
                   { kFsqDim, kD }, kGrpHead);
    m.w_fsq_inb = W(b, nm, "fsq.in.bias", "fsq_layer.in_proj.bias", RAD_BF16,
                    { kFsqDim }, kGrpHead);
    m.w_fsq_out = W(b, nm, "fsq.out.weight", "fsq_layer.out_proj.weight", RAD_BF16,
                    { kD, kFsqDim }, kGrpHead);
    m.w_fsq_outb = W(b, nm, "fsq.out.bias", "fsq_layer.out_proj.bias", RAD_BF16,
                     { kD }, kGrpHead);
    m.w_fuse = W(b, nm, "fuse.weight", "fusion_concat_proj.weight", RAD_BF16,
                 { kD, 2 * kD }, kGrpHead);
    m.w_fuseb = W(b, nm, "fuse.bias", "fusion_concat_proj.bias", RAD_BF16, { kD }, kGrpHead);
    m.w_stop_p = W(b, nm, "stop.proj.weight", "stop_proj.weight", RAD_BF16, { kD, kD }, kGrpHead);
    m.w_stop_pb = W(b, nm, "stop.proj.bias", "stop_proj.bias", RAD_BF16, { kD }, kGrpHead);
    m.w_stop_h = W(b, nm, "stop.head.weight", "stop_head.weight", RAD_BF16, { 2, kD }, kGrpHead);
    if (!m.w_fsq_in || !m.w_fsq_inb || !m.w_fsq_out || !m.w_fsq_outb || !m.w_fuse || !m.w_fuseb ||
        !m.w_stop_p || !m.w_stop_pb || !m.w_stop_h)
        return RAD_E_INVAL;

    m.b_lm_out = pb(b, nm, "lm.out", RAD_BF16, { T, kD });
    m.b_femb = pb(b, nm, "lm.femb", RAD_BF16, { T, kD });
    m.b_fcat = pb(b, nm, "lm.fcat", RAD_BF16, { T, 2 * kD });
    m.b_fsq_h = pb(b, nm, "fsq.h", RAD_BF16, { T, kFsqDim });
    m.b_stop_h = pb(b, nm, "stop.h", RAD_BF16, { Lx, kD });
    m.b_slog = pb(b, nm, "stop.logits", RAD_BF16, { Lx, 2 });
    if (!m.b_lm_out || !m.b_femb || !m.b_fcat || !m.b_fsq_h || !m.b_stop_h || !m.b_slog)
        return RAD_E_INVAL;

    m.op_lm_norm = norm_op(b, T, kD, m.w_lm_norm, m.b_x, m.b_lm_out);
    m.op_res_norm = norm_op(b, T, kD, m.w_res_norm, m.b_x, m.b_lm_out);
    m.op_femb_zero = fill_op(b, T, kD, "bf16", 0.0, m.b_femb);
    m.op_fcat_l = cast_op(b, T, kD, "bf16", "bf16", m.b_lm_out, m.b_fcat);
    m.op_fcat_r = cast_op(b, T, kD, "bf16", "bf16", m.b_femb, m.b_fcat);
    m.op_fsq_in = bias_op(b, T, kFsqDim, kD, m.w_fsq_in, m.w_fsq_inb, m.b_lm_out, m.b_fsq_h);
    m.op_fsq_act = rw(b, RAD_OP(b, "fsq_tanh_round",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kFsqDim),
                                           RAD_F64("scale", kFsqScale), RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { m.b_fsq_h }, { m.b_fsq_h });
    m.op_fsq_out = bias_op(b, T, kD, kFsqDim, m.w_fsq_out, m.w_fsq_outb, m.b_fsq_h, m.b_lm_out);
    m.op_fuse = bias_op(b, T, kD, 2 * kD, m.w_fuse, m.w_fuseb, m.b_fcat, m.b_x);

    /* ---- 3. Persistent lane state */
    m.b_lm_hid = pb(b, nm, "lane.lm_hid", RAD_BF16, { Lx, kD });
    m.b_res_hid = pb(b, nm, "lane.res_hid", RAD_BF16, { Lx, kD });
    m.b_hist = pb(b, nm, "lane.hist", RAD_BF16, { Lx, kPatchDim });
    m.b_noise = pb(b, nm, "lane.noise", RAD_BF16, { Lx * kCap, kPatchDim });
    m.b_lat = pb(b, nm, "lane.latents", RAD_BF16, { Lx * kCap, kPatchDim });
    m.b_ref_ctx = pb(b, nm, "lane.ref_ctx", RAD_BF16, { Lx * kVocCtx, kPatchDim });
    m.b_ended = pb(b, nm, "lane.ended", RAD_I32, { Lx });
    m.b_status = pb(b, nm, "lane.status", RAD_I32, { Lx });
    m.b_rowtab = pb(b, nm, "lane.rowtab", RAD_I32, { kRowTabLen });
    m.b_ncu = pb(b, nm, "lane.ncu", RAD_I32, { Lx + 1 });
    m.b_zero_p = pb(b, nm, "lane.zero_p", RAD_BF16, { Lx, kPatchDim });
    m.b_last_tmp = pb(b, nm, "lane.last_tmp", RAD_BF16, { Lx, kD });
    if (!m.b_lm_hid || !m.b_res_hid || !m.b_hist || !m.b_noise || !m.b_lat || !m.b_ref_ctx ||
        !m.b_ended || !m.b_status || !m.b_rowtab || !m.b_ncu || !m.b_zero_p || !m.b_last_tmp)
        return RAD_E_INVAL;

    m.op_rowtab = iota_op(b, kRowTabLen, 0, 1, m.b_rowtab);
    m.op_ncu = iota_op(b, Lx + 1, 0, kCap, m.b_ncu);
    m.op_randn = rw(b, RAD_OP(b, "randn_lanes",
                              RAD_PARAMS(RAD_RANGE("M", 1, Lx * kCap), RAD_INT("n", kPatchDim),
                                         RAD_INT("stride", kCap), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_ncu, m.b_noise }, { m.b_noise });
    m.op_zero_p = fill_op(b, Lx, kPatchDim, "bf16", 0.0, m.b_zero_p);
    m.op_hreset = rows_op(b, "scatter_rows", Lx, kPatchDim, { m.b_zero_p }, { m.b_hist });
    m.op_plast = rows_op(b, "gather_rows", Lx, kD, { m.b_lm_out }, { m.b_last_tmp });
    m.op_lm_store = rows_op(b, "scatter_rows", Lx, kD, { m.b_last_tmp }, { m.b_lm_hid });
    m.op_res_store = rows_op(b, "scatter_rows", Lx, kD, { m.b_last_tmp }, { m.b_res_hid });

    /* ---- 4. feat_encoder (max_entries = max(Lx, kRefMaxPatches)) */
    const int64_t enc_max = std::max(Lx, kRefMaxPatches);
    m.w_drope = W(b, nm, "dit.rope", "voxcpm2.dit_rope", RAD_F32, { kDitSeq, kDHd }, kGrpDit);
    m.w_enc_cls = W(b, nm, "enc.special_token", "feat_encoder.special_token", RAD_BF16,
                    { 1, 1, 1, kDd }, kGrpEnc);
    m.w_enc_in = W(b, nm, "enc.in.weight", "feat_encoder.in_proj.weight", RAD_BF16,
                   { kDd, kLat }, kGrpEnc);
    m.w_enc_inb = W(b, nm, "enc.in.bias", "feat_encoder.in_proj.bias", RAD_BF16, { kDd }, kGrpEnc);
    m.w_enc_lm = W(b, nm, "enc.to_lm.weight", "enc_to_lm_proj.weight", RAD_BF16,
                   { kD, kDd }, kGrpEnc);
    m.w_enc_lmb = W(b, nm, "enc.to_lm.bias", "enc_to_lm_proj.bias", RAD_BF16, { kD }, kGrpEnc);
    if (!m.w_drope || !m.w_enc_cls || !m.w_enc_in || !m.w_enc_inb || !m.w_enc_lm || !m.w_enc_lmb)
        return RAD_E_INVAL;

    RAD_ARCH_TRY(declare_local_stack(b, m, m.enc, m.n_enc, "enc", "feat_encoder.encoder",
                                     enc_max, kEncSeq, kGrpEnc));
    m.b_enc_in = pb(b, nm, "enc.in", RAD_BF16, { enc_max * kPatch, kDd });
    m.b_enc_pack = pb(b, nm, "enc.pack", RAD_BF16, { enc_max, kEncSeq * kDd });
    m.b_enc_z = pb(b, nm, "enc.z", RAD_I32, { enc_max });
    m.b_enc_sel = pb(b, nm, "enc.sel", RAD_I32, { enc_max });
    m.b_enc_cls = pb(b, nm, "enc.cls", RAD_BF16, { enc_max, kDd });
    m.b_enc_n = pb(b, nm, "enc.n", RAD_BF16, { enc_max, kDd });
    m.b_enc_out = pb(b, nm, "enc.out", RAD_BF16, { enc_max, kD });
    m.b_ref_lat = pb(b, nm, "ref.lat", RAD_BF16, { kRefMaxPatches * kPatch, kLat });
    if (!m.b_enc_in || !m.b_enc_pack || !m.b_enc_z || !m.b_enc_sel || !m.b_enc_cls || !m.b_enc_n ||
        !m.b_enc_out || !m.b_ref_lat)
        return RAD_E_INVAL;

    m.op_enc_z = iota_op(b, enc_max, 0, 0, m.b_enc_z);
    m.op_enc_sel = iota_op(b, enc_max, 0, kEncSeq, m.b_enc_sel);
    m.op_enc_cls = rows_op(b, "gather_rows", enc_max, kDd, { m.b_enc_z }, { m.b_enc_pack });
    m.op_enc_cp = cast_op(b, enc_max, kPatch * kDd, "bf16", "bf16", m.b_enc_in, m.b_enc_pack);
    m.op_enc_flat = cast_op(b, enc_max * kEncSeq, kDd, "bf16", "bf16", m.b_enc_pack, m.enc.b_x);
    m.op_enc_g = rows_op(b, "gather_rows", enc_max, kDd, { m.enc.b_x, m.b_enc_sel }, { m.b_enc_cls });
    m.op_enc_nf = norm_op(b, enc_max, kDd, m.enc.nf, m.b_enc_cls, m.b_enc_n);
    m.op_enc_lm = bias_op(b, enc_max, kD, kDd, m.w_enc_lm, m.w_enc_lmb, m.b_enc_n, m.b_enc_out);
    m.op_enc_to_x = cast_op(b, enc_max, kD, "bf16", "bf16", m.b_enc_out, m.b_x);
    m.op_femb_cp = cast_op(b, enc_max, kD, "bf16", "bf16", m.b_enc_out, m.b_femb);

    /* ---- 5. feat_decoder (LocalDiT, 2 * Lx entries x 11 tokens) + CFG-Zero* Euler */
    m.w_temb = W(b, nm, "dit.temb", "voxcpm2.temb", RAD_BF16, { kSteps, kDd }, kGrpDit);
    m.w_dt = W(b, nm, "dit.dt", "voxcpm2.dt", RAD_F32, { kSteps }, kGrpDit);
    m.w_lm_dit = W(b, nm, "dit.lm_proj.weight", "lm_to_dit_proj.weight", RAD_BF16,
                   { kDd, kD }, kGrpDit);
    m.w_lm_ditb = W(b, nm, "dit.lm_proj.bias", "lm_to_dit_proj.bias", RAD_BF16, { kDd }, kGrpDit);
    m.w_res_dit = W(b, nm, "dit.res_proj.weight", "res_to_dit_proj.weight", RAD_BF16,
                    { kDd, kD }, kGrpDit);
    m.w_res_ditb = W(b, nm, "dit.res_proj.bias", "res_to_dit_proj.bias", RAD_BF16,
                     { kDd }, kGrpDit);
    m.w_dit_cond = W(b, nm, "dit.cond.weight", "feat_decoder.estimator.cond_proj.weight", RAD_BF16,
                     { kDd, kLat }, kGrpDit);
    m.w_dit_condb = W(b, nm, "dit.cond.bias", "feat_decoder.estimator.cond_proj.bias", RAD_BF16,
                      { kDd }, kGrpDit);
    m.w_dit_in = W(b, nm, "dit.in.weight", "feat_decoder.estimator.in_proj.weight", RAD_BF16,
                   { kDd, kLat }, kGrpDit);
    m.w_dit_inb = W(b, nm, "dit.in.bias", "feat_decoder.estimator.in_proj.bias", RAD_BF16,
                    { kDd }, kGrpDit);
    m.w_dit_out = W(b, nm, "dit.out.weight", "feat_decoder.estimator.out_proj.weight", RAD_BF16,
                    { kLat, kDd }, kGrpDit);
    m.w_dit_outb = W(b, nm, "dit.out.bias", "feat_decoder.estimator.out_proj.bias", RAD_BF16,
                     { kLat }, kGrpDit);
    if (!m.w_temb || !m.w_dt || !m.w_lm_dit || !m.w_lm_ditb || !m.w_res_dit || !m.w_res_ditb ||
        !m.w_dit_cond || !m.w_dit_condb || !m.w_dit_in || !m.w_dit_inb || !m.w_dit_out ||
        !m.w_dit_outb)
        return RAD_E_INVAL;

    RAD_ARCH_TRY(declare_local_stack(b, m, m.dit, m.n_dit, "dit", "feat_decoder.estimator.decoder",
                                     L2, kDitSeq, kGrpDit));
    m.b_lm_cur = pb(b, nm, "frame.lm_cur", RAD_BF16, { Lx, kD });
    m.b_res_cur = pb(b, nm, "frame.res_cur", RAD_BF16, { Lx, kD });
    m.b_xlat = pb(b, nm, "frame.xlat", RAD_BF16, { Lx * kPatch, kLat });
    m.b_hlat = pb(b, nm, "frame.hlat", RAD_BF16, { Lx * kPatch, kLat });
    m.b_cemb = pb(b, nm, "frame.cemb", RAD_BF16, { Lx * kPatch, kDd });
    m.b_xemb = pb(b, nm, "frame.xemb", RAD_BF16, { Lx * kPatch, kDd });
    m.b_dit_pack = pb(b, nm, "dit.pack", RAD_BF16, { L2, kDitSeq * kDd });
    m.b_dit_z = pb(b, nm, "dit.z", RAD_I32, { L2 });
    m.b_dit_oidx = pb(b, nm, "dit.oidx", RAD_I32, { L2 * kPatch });
    m.b_dit_sel = pb(b, nm, "dit.sel", RAD_BF16, { L2 * kPatch, kDd });
    m.b_dit_n = pb(b, nm, "dit.n", RAD_BF16, { L2 * kPatch, kDd });
    m.b_vel = pb(b, nm, "dit.vel", RAD_BF16, { L2 * kPatch, kLat });
    m.b_nidx = pb(b, nm, "frame.nidx", RAD_I32, { Lx });
    if (!m.b_lm_cur || !m.b_res_cur || !m.b_xlat || !m.b_hlat || !m.b_cemb || !m.b_xemb ||
        !m.b_dit_pack || !m.b_dit_z || !m.b_dit_oidx || !m.b_dit_sel || !m.b_dit_n || !m.b_vel ||
        !m.b_nidx)
        return RAD_E_INVAL;

    /* feat_encoder input reads b_ref_lat (PROMPT) or b_xlat (FRAME). */
    m.op_enc_in = rw(b, RAD_OP(b, "gemm_nt_bias",
                               RAD_PARAMS(RAD_RANGE("M", 1, enc_max * kPatch), RAD_INT("N", kDd),
                                          RAD_INT("K", kLat), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(m.w_enc_in, m.w_enc_inb)),
                     { m.b_ref_lat, m.b_xlat }, { m.b_enc_in });

    m.op_lm_g = rows_op(b, "gather_rows", Lx, kD, { m.b_lm_hid }, { m.b_lm_cur });
    m.op_res_g = rows_op(b, "gather_rows", Lx, kD, { m.b_res_hid }, { m.b_res_cur });
    m.op_stop_p = bias_op(b, Lx, kD, kD, m.w_stop_p, m.w_stop_pb, m.b_lm_cur, m.b_stop_h);
    m.op_stop_act = rows_op(b, "silu", Lx, kD, { m.b_stop_h }, { m.b_stop_h });
    m.op_stop_h = gemm_op(b, Lx, 2, kD, m.w_stop_h, m.b_stop_h, m.b_slog);
    m.op_status = rw(b, RAD_OP(b, "stop_status",
                               RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("min_frame", kMinStop),
                                          RAD_INT("cap", kMaxPrompt + kCap)),
                               RAD_NOWEIGHTS),
                     { m.b_slog, m.b_ended, m.b_status }, { m.b_ended, m.b_status });

    m.op_h_g = rows_op(b, "gather_rows", Lx, kPatchDim, { m.b_hist }, { m.b_hlat });
    for (int64_t n = 1; n <= Lx; ++n) {
        std::string src, mul, add;
        for (int64_t j = 0; j < n; ++j) {
            if (j) { src += ' '; mul += ' '; add += ' '; }
            src += std::to_string(j);
            mul += std::to_string(kCap);
            add += "0";
        }
        m.op_nl[n - 1] = rw(b, RAD_OP(b, "int_affine",
                                      RAD_PARAMS(RAD_RANGE("M", n, n), RAD_STR("src", src.c_str()),
                                                 RAD_STR("mul", mul.c_str()),
                                                 RAD_STR("add", add.c_str())),
                                      RAD_NOWEIGHTS),
                            {}, { m.b_nidx });
        if (!m.op_nl[n - 1]) return RAD_E_INVAL;
    }
    m.op_nf = add_op(b, Lx, 1, "i32", m.b_nidx, 0, m.b_nidx);
    m.op_noise_g = rows_op(b, "gather_rows", Lx, kPatchDim, { m.b_noise, m.b_nidx }, { m.b_xlat });

    m.op_dit_zero = fill_op(b, L2, kDitSeq * kDd, "bf16", 0.0, m.b_dit_pack);
    m.op_lm_dit = bias_op(b, Lx, kDd, kD, m.w_lm_dit, m.w_lm_ditb, m.b_lm_cur, m.b_dit_pack);
    m.op_res_dit = bias_op(b, Lx, kDd, kD, m.w_res_dit, m.w_res_ditb, m.b_res_cur, m.b_dit_pack);
    m.op_dit_cond = bias_op(b, Lx * kPatch, kDd, kLat, m.w_dit_cond, m.w_dit_condb, m.b_hlat,
                            m.b_cemb);
    m.op_cond_cp0 = cast_op(b, Lx, kPatch * kDd, "bf16", "bf16", m.b_cemb, m.b_dit_pack);
    m.op_cond_cp1 = cast_op(b, Lx, kPatch * kDd, "bf16", "bf16", m.b_cemb, m.b_dit_pack);
    m.op_dit_z = iota_op(b, L2, 0, 0, m.b_dit_z);
    m.op_temb_b = rows_op(b, "gather_rows", L2, kDd, { m.b_dit_z }, { m.b_dit_pack });
    m.op_dit_in = bias_op(b, Lx * kPatch, kDd, kLat, m.w_dit_in, m.w_dit_inb, m.b_xlat, m.b_xemb);
    m.op_x_cp0 = cast_op(b, Lx, kPatch * kDd, "bf16", "bf16", m.b_xemb, m.b_dit_pack);
    m.op_x_cp1 = cast_op(b, Lx, kPatch * kDd, "bf16", "bf16", m.b_xemb, m.b_dit_pack);
    m.op_dit_flat = cast_op(b, L2 * kDitSeq, kDd, "bf16", "bf16", m.b_dit_pack, m.dit.b_x);
    {
        std::vector<int64_t> v;
        for (int64_t e = 0; e < L2; ++e)
            for (int64_t p = 0; p < kPatch; ++p) v.push_back(e * kDitSeq + 7 + p);
        m.op_dit_oidx = const_op(b, v, m.b_dit_z, m.b_dit_oidx);
    }
    m.op_dit_g = rows_op(b, "gather_rows", L2 * kPatch, kDd, { m.dit.b_x, m.b_dit_oidx },
                         { m.b_dit_sel });
    m.op_dit_nf = norm_op(b, L2 * kPatch, kDd, m.dit.nf, m.b_dit_sel, m.b_dit_n);
    m.op_dit_out = bias_op(b, L2 * kPatch, kLat, kDd, m.w_dit_out, m.w_dit_outb, m.b_dit_n,
                           m.b_vel);
    m.op_euler = rw(b, RAD_OP(b, "cfg_zero_euler",
                              RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", kPatchDim),
                                         RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(m.w_dt)),
                    { m.b_xlat, m.b_vel }, { m.b_xlat });
    m.op_lstore = rows_op(b, "scatter_rows", Lx, kPatchDim, { m.b_xlat, m.b_nidx }, { m.b_lat });
    m.op_hstore = rows_op(b, "scatter_rows", Lx, kPatchDim, { m.b_xlat }, { m.b_hist });

    /* ---- 6. AudioVAE V2 (48 kHz decoder + 16 kHz reference encoder) */
    const int64_t max_voc_patches = kVocCtx + m.vc;
    const int64_t max_voc_lat = max_voc_patches * kPatch;
    const int64_t max_out_samples = m.vc * kSamplesPerLatent;
    m.b_audio = pb(b, nm, "voc.audio", RAD_F32, { max_out_samples, 1 });
    m.b_vlat = pb(b, nm, "voc.lat_stage", RAD_BF16, { max_voc_lat, kLat });
    if (!m.b_audio || !m.b_vlat) return RAD_E_INVAL;
    m.op_vlat_r = cast_op(b, kVocCtx, kPatchDim, "bf16", "bf16", m.b_ref_ctx, m.b_vlat);
    m.op_vlat_g = cast_op(b, max_voc_patches, kPatchDim, "bf16", "bf16", m.b_lat, m.b_vlat);
    m.op_rctx_cp = cast_op(b, kVocCtx, kPatchDim, "bf16", "bf16", m.b_ref_lat, m.b_ref_ctx);
    m.op_hclone = rows_op(b, "scatter_rows", Lx, kPatchDim, { m.b_ref_lat }, { m.b_hist });

    RAD_ARCH_TRY(declare_vae_dec(b, nm, m.vdec, max_voc_lat, max_out_samples, m.b_vlat, m.b_audio,
                                 kGrpVoc));
    RAD_ARCH_TRY(declare_vae_enc(b, nm, m.venc, kRefMaxLat, m.b_ref_lat, kGrpVenc));

    if (!m.op_lm_norm || !m.op_res_norm || !m.op_femb_zero || !m.op_fcat_l || !m.op_fcat_r ||
        !m.op_fsq_in || !m.op_fsq_act || !m.op_fsq_out || !m.op_fuse || !m.op_rowtab ||
        !m.op_ncu || !m.op_randn || !m.op_zero_p || !m.op_hreset || !m.op_plast ||
        !m.op_lm_store || !m.op_res_store || !m.op_enc_z || !m.op_enc_sel || !m.op_enc_cls ||
        !m.op_enc_cp || !m.op_enc_flat || !m.op_enc_g || !m.op_enc_nf || !m.op_enc_lm ||
        !m.op_enc_to_x || !m.op_femb_cp || !m.op_enc_in || !m.op_lm_g || !m.op_res_g ||
        !m.op_stop_p || !m.op_stop_act || !m.op_stop_h || !m.op_status || !m.op_h_g ||
        !m.op_nf || !m.op_noise_g || !m.op_dit_zero || !m.op_lm_dit || !m.op_res_dit ||
        !m.op_dit_cond || !m.op_cond_cp0 || !m.op_cond_cp1 || !m.op_dit_z || !m.op_temb_b ||
        !m.op_dit_in || !m.op_x_cp0 || !m.op_x_cp1 || !m.op_dit_flat || !m.op_dit_oidx ||
        !m.op_dit_g || !m.op_dit_nf || !m.op_dit_out || !m.op_euler || !m.op_lstore ||
        !m.op_hstore || !m.op_vlat_r || !m.op_vlat_g || !m.op_rctx_cp || !m.op_hclone)
        return RAD_E_INVAL;

    if (!ctx->shape_probe) {
        RadAudioGenDecl d{};
        d.name = "voxcpm2";
        d.tmpl = kTmplDesign;
        d.tmpl_plain = kTmplPlain;
        d.branches = 1;
        d.prompt_whole = 1;
        d.first_frame = 0;
        d.max_prompt = kMaxPrompt;
        d.max_frames = kCap;
        d.frame_rate_num = 25;
        d.frame_rate_den = 4;               /* 6.25 Hz (160 ms per patch) */
        d.lat_num = 1;
        d.lat_den = 1;
        d.samples_per_latent = kSamplesPerLatent;
        d.sample_rate = kSampleRate;
        d.channels = 1;
        d.default_steps = 10;
        d.default_cfg = 2.0;
        d.max_lanes = m.lanes;
        d.status = m.b_status;
        d.audio_out = m.b_audio;
        d.voc_chunk = m.vc;
        d.voc_context = kVocCtx;
        d.voc_lookahead = 0;
        d.split_words = 0;
        if (m.ref_isolated) {
            d.tmpl_ref = kTmplRefIso;
            d.tmpl_ref_instruct = kTmplRefIsoInst;
            d.ref_item = kRefItemIso;
            d.ref_pad_left = 0;
        } else {
            d.tmpl_ref = kTmplRefCont;
            d.tmpl_ref_instruct = kTmplRefContInst;
            d.ref_item = nullptr;
            d.ref_pad_left = 1;
        }
        d.ref_rate = kRefRate;
        d.ref_hop = kRefHop;
        d.ref_max_samples = kRefMaxSamples;
        d.ref_max = 1;
        RAD_ARCH_TRY(rad_declare_audio_generator(b, &d));
        RAD_ARCH_TRY(rad_audio_kind(b, RAD_AUDIO_SPEECH));
    }
    rad_note(b, "VoxCPM2 -- base_lm %lldL (%s) + residual_lm %lldL (%s) + enc %lldL (%s) + dit "
                "%lldL (%s), 48 kHz AudioVAE V2 (voc-chunk %lld, clone-mode %s), %lld lanes",
             (long long)m.n_lm, m.lm_i8 ? "i8" : "bf16",
             (long long)m.n_res, m.res_i8 ? "i8" : "bf16",
             (long long)m.n_enc, m.enc.is_i8 ? "i8" : "bf16",
             (long long)m.n_dit, m.dit.is_i8 ? "i8" : "bf16",
             (long long)m.vc, m.ref_isolated ? "reference" : "continuation",
             (long long)m.lanes);
    return RAD_OK;
}

/* ================================================================== step helpers */
static void step_feat_encoder(RadCtx* c, const Model& m, const RadOperand& patches_lat64,
                              int64_t E) {
    /* patches_lat64: [E * 4, 64] bf16 -> m.b_enc_out: [E, 2048] bf16 */
    RAD_ISSUE_N(c, m.op_enc_in, E * kPatch, patches_lat64, RAD_W(m.w_enc_in), RAD_W(m.w_enc_inb),
                RAD_NONE, brows(m.b_enc_in, E * kPatch));
    RAD_ISSUE_N(c, m.op_enc_z, E, brows(m.b_enc_z, E));
    RAD_ISSUE_N(c, m.op_enc_cls, E, RAD_W(m.w_enc_cls), brows(m.b_enc_z, E),
                bcol(m.b_enc_pack, 0, kDd, E));
    RAD_ISSUE_N(c, m.op_enc_cp, E, brows(m.b_enc_in, E * kPatch),
                bcol(m.b_enc_pack, kDd, kPatch * kDd, E));
    RAD_ISSUE_N(c, m.op_enc_flat, E * kEncSeq, brows(m.b_enc_pack, E),
                brows(m.enc.b_x, E * kEncSeq));
    step_local_stack(c, m, m.enc, E);
    RAD_ISSUE_N(c, m.op_enc_sel, E, brows(m.b_enc_sel, E));
    RAD_ISSUE_N(c, m.op_enc_g, E, brows(m.enc.b_x, E * kEncSeq), brows(m.b_enc_sel, E),
                brows(m.b_enc_cls, E));
    RAD_ISSUE_N(c, m.op_enc_nf, E, brows(m.b_enc_cls, E), RAD_W(m.enc.nf), brows(m.b_enc_n, E));
    RAD_ISSUE_N(c, m.op_enc_lm, E, brows(m.b_enc_n, E), RAD_W(m.w_enc_lm), RAD_W(m.w_enc_lmb),
                RAD_NONE, brows(m.b_enc_out, E));
}

static void step_prompt(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t T = batch->n_tok, n = A->n_lane, Lx = m.lanes;
    if (batch->n_seq != n || n <= 0 || n > Lx || T <= 0 || T > kMaxPrompt) {
        rad_step_fail(c, "voxcpm2: invalid prompt batch geometry");
        return;
    }

    RAD_ISSUE_N(c, m.op_rowtab, kRowTabLen, brows(m.b_rowtab, kRowTabLen));

    int64_t ref_t0 = -1, ref_nf = 0;
    bool has_continuation = false;
    if (A->n_ref > 0) {
        if (A->n_ref != 1 || n != 1 || !A->ref_cu_h || !A->ref_len_h || !A->ref_frame_h) {
            rad_step_fail(c, "voxcpm2: a prompt carries one reference on one lane");
            return;
        }
        const int64_t P = A->ref_cu_h[1];
        const int64_t nf = P / kRefHop;
        for (int64_t t = 0; t < T; ++t) {
            if (A->ref_frame_h[t] >= 0) {
                if (ref_t0 < 0) ref_t0 = t;
                if (A->ref_frame_h[t] != t - ref_t0) ref_t0 = -2;
                ++ref_nf;
            }
        }
        if (P <= 0 || P % kRefHop || nf > kRefMaxPatches || ref_t0 < 0 || ref_nf != nf ||
            ref_t0 + nf > T) {
            rad_step_fail(c, "voxcpm2: reference frames do not match reference clip patches");
            return;
        }
        const int64_t n_lat = nf * kPatch;
        /* Encode reference audio BEFORE writing transient m.b_x so venc/enc scratch buffers
         * (which share the arena with lm.x) cannot clobber the prompt token embeddings. */
        step_vae_enc(c, m.venc, praw2(A->ref_audio, RAD_F32, P, 1),
                     brow_slice(m.b_rowtab, n_lat, 1, 1), n_lat, m.b_ref_lat);
        step_feat_encoder(c, m, brow_slice(m.b_ref_lat, 0, n_lat, kLat), nf);
        has_continuation = (ref_t0 + nf == T);
    }

    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                brows(m.b_x, T));
    RAD_ISSUE_N(c, m.op_femb_zero, T, brows(m.b_femb, T));
    if (ref_nf > 0) {
        /* Place encoded reference embeddings into b_x (replacing placeholder tokens) and b_femb. */
        RAD_ISSUE_N(c, m.op_enc_to_x, ref_nf, brows(m.b_enc_out, ref_nf),
                    brow_slice(m.b_x, ref_t0, ref_nf, kD));
        RAD_ISSUE_N(c, m.op_femb_cp, ref_nf, brows(m.b_enc_out, ref_nf),
                    brow_slice(m.b_femb, ref_t0, ref_nf, kD));
    }

    /* base_lm -> norm -> FSQ (audio rows only) -> store last row per lane */
    step_lm_stack(c, batch, m, m.lm, 0, true, m.a_lm_h, m.a_lm_attn, m.a_lm_ff);
    RAD_ISSUE_N(c, m.op_lm_norm, T, brows(m.b_x, T), RAD_W(m.w_lm_norm), brows(m.b_lm_out, T));
    if (ref_nf > 0) {
        RAD_ISSUE_N(c, m.op_fsq_in, ref_nf, brow_slice(m.b_lm_out, ref_t0, ref_nf, kD),
                    RAD_W(m.w_fsq_in), RAD_W(m.w_fsq_inb), RAD_NONE, brows(m.b_fsq_h, ref_nf));
        RAD_ISSUE_N(c, m.op_fsq_act, ref_nf, brows(m.b_fsq_h, ref_nf), brows(m.b_fsq_h, ref_nf));
        RAD_ISSUE_N(c, m.op_fsq_out, ref_nf, brows(m.b_fsq_h, ref_nf), RAD_W(m.w_fsq_out),
                    RAD_W(m.w_fsq_outb), RAD_NONE, brow_slice(m.b_lm_out, ref_t0, ref_nf, kD));
    }
    const RadOperand last_row = praw(A->last_row, RAD_I32, n);
    const RadOperand slot = praw(A->slot, RAD_I32, n);
    RAD_ISSUE_N(c, m.op_plast, n, brows(m.b_lm_out, T), last_row, brows(m.b_last_tmp, n));
    RAD_ISSUE_N(c, m.op_lm_store, n, brows(m.b_last_tmp, n), slot, brows(m.b_lm_hid, Lx));

    /* fusion_concat_proj([enc_outputs | audio_mask * feat_embed]) -> residual_lm (no RoPE) */
    RAD_ISSUE_N(c, m.op_fcat_l, T, brows(m.b_lm_out, T), bcol(m.b_fcat, 0, kD, T));
    RAD_ISSUE_N(c, m.op_fcat_r, T, brows(m.b_femb, T), bcol(m.b_fcat, kD, kD, T));
    RAD_ISSUE_N(c, m.op_fuse, T, brows(m.b_fcat, T), RAD_W(m.w_fuse), RAD_W(m.w_fuseb), RAD_NONE,
                brows(m.b_x, T));
    step_lm_stack(c, batch, m, m.res, (int)m.n_lm, false, m.a_res_h, m.a_res_attn, m.a_res_ff);
    RAD_ISSUE_N(c, m.op_res_norm, T, brows(m.b_x, T), RAD_W(m.w_res_norm), brows(m.b_lm_out, T));
    RAD_ISSUE_N(c, m.op_plast, n, brows(m.b_lm_out, T), last_row, brows(m.b_last_tmp, n));
    RAD_ISSUE_N(c, m.op_res_store, n, brows(m.b_last_tmp, n), slot, brows(m.b_res_hid, Lx));

    /* Draw noise streams and initialise patch history + continuation VAE context. */
    const RadOperand lanes = praw(A->lane, RAD_I32, n);
    RAD_ISSUE_N(c, m.op_ncu, n + 1, brows(m.b_ncu, n + 1));
    RAD_ISSUE_N(c, m.op_randn, n * kCap, praw(A->last, RAD_I32, n), praw(A->seed, RAD_U32, 2 * n),
                lanes, brows(m.b_ncu, n + 1), brows(m.b_noise, Lx * kCap));
    RAD_ISSUE_N(c, m.op_zero_p, n, brows(m.b_zero_p, n));
    RAD_ISSUE_N(c, m.op_hreset, n, brows(m.b_zero_p, n), lanes, brows(m.b_hist, Lx));
    if (A->lane_h) {
        for (int64_t i = 0; i < n; ++i) {
            const int64_t li = A->lane_h[i];
            if (li >= 0 && li < kMaxLanes) m.ref_ctx_n[li] = 0;
        }
    }
    if (has_continuation) {
        RAD_ISSUE_N(c, m.op_hclone, 1,
                    brow_slice(m.b_ref_lat, (ref_nf - 1) * kPatch, kPatch, kLat), lanes,
                    brows(m.b_hist, Lx));
        if (A->lane_h && A->lane_h[0] >= 0 && A->lane_h[0] < kMaxLanes) {
            const int64_t li = A->lane_h[0];
            const int64_t rc = std::min(ref_nf, kVocCtx);
            m.ref_ctx_n[li] = rc;
            RAD_ISSUE_N(c, m.op_rctx_cp, rc,
                        brow_slice(m.b_ref_lat, (ref_nf - rc) * kPatch, rc * kPatch, kLat),
                        brow_slice(m.b_ref_ctx, li * kVocCtx, rc, kPatchDim));
        }
    }
}

static void step_frame(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t n = A->n_lane, Lx = m.lanes, E = 2 * n;
    if (batch->n_seq != n || batch->n_tok != n || n <= 0 || n > Lx) {
        rad_step_fail(c, "voxcpm2: a frame pass needs one row per active lane");
        return;
    }
    const RadOperand lanes = praw(A->lane, RAD_I32, n);
    const RadOperand frame = praw(A->frame, RAD_I32, n);
    const RadOperand slot = praw(A->slot, RAD_I32, n);

    /* 1. Gather LM + residual hidden states and update stop_status (stop frame is still emitted). */
    RAD_ISSUE_N(c, m.op_lm_g, n, brows(m.b_lm_hid, Lx), slot, brows(m.b_lm_cur, n));
    RAD_ISSUE_N(c, m.op_res_g, n, brows(m.b_res_hid, Lx), slot, brows(m.b_res_cur, n));
    RAD_ISSUE_N(c, m.op_stop_p, n, brows(m.b_lm_cur, n), RAD_W(m.w_stop_p), RAD_W(m.w_stop_pb),
                RAD_NONE, brows(m.b_stop_h, n));
    RAD_ISSUE_N(c, m.op_stop_act, n, brows(m.b_stop_h, n), brows(m.b_stop_h, n));
    RAD_ISSUE_N(c, m.op_stop_h, n, brows(m.b_stop_h, n), RAD_W(m.w_stop_h), brows(m.b_slog, n));
    RAD_ISSUE_N(c, m.op_status, n, brows(m.b_slog, n), lanes, frame,
                praw(batch->positions, RAD_I32, n), brows(m.b_ended, Lx), brows(m.b_status, Lx));

    /* 2. Gather previous patch (cond) and starting noise x(lane * kCap + frame). */
    RAD_ISSUE_N(c, m.op_h_g, n, brows(m.b_hist, Lx), lanes, brows(m.b_hlat, n * kPatch));
    RAD_ISSUE_N(c, m.op_nl[n - 1], n, lanes, brows(m.b_nidx, n));
    RAD_ISSUE_N(c, m.op_nf, n, brows(m.b_nidx, n), praw2(A->frame, RAD_I32, n, 1),
                brows(m.b_nidx, n));
    RAD_ISSUE_N(c, m.op_noise_g, n, brows(m.b_noise, Lx * kCap), brows(m.b_nidx, n),
                brows(m.b_xlat, n * kPatch));

    /* 3. Precompute static DiT prefix columns once before the 9 active Euler steps:
     *    rows 0..n-1 positive [mu0, mu1, temb, cond, x]; rows n..2n-1 negative [0, 0, temb, cond, x]. */
    RAD_ISSUE_N(c, m.op_dit_zero, E, brows(m.b_dit_pack, E));
    RAD_ISSUE_N(c, m.op_lm_dit, n, brows(m.b_lm_cur, n), RAD_W(m.w_lm_dit), RAD_W(m.w_lm_ditb),
                RAD_NONE, bcol(m.b_dit_pack, 0, kDd, n));
    RAD_ISSUE_N(c, m.op_res_dit, n, brows(m.b_res_cur, n), RAD_W(m.w_res_dit), RAD_W(m.w_res_ditb),
                RAD_NONE, bcol(m.b_dit_pack, kDd, kDd, n));
    RAD_ISSUE_N(c, m.op_dit_cond, n * kPatch, brow_slice(m.b_hlat, 0, n * kPatch, kLat),
                RAD_W(m.w_dit_cond), RAD_W(m.w_dit_condb), RAD_NONE, brows(m.b_cemb, n * kPatch));
    const RadOperand cemb_p = brows(m.b_cemb, n * kPatch);
    RAD_ISSUE_N(c, m.op_cond_cp0, n, cemb_p, bcol(m.b_dit_pack, 3 * kDd, kPatch * kDd, n));
    RAD_ISSUE_N(c, m.op_cond_cp1, n, cemb_p,
                bcol_at(m.b_dit_pack, n, kDitSeq * kDd, 3 * kDd, kPatch * kDd, n));
    RAD_ISSUE_N(c, m.op_dit_z, E, brows(m.b_dit_z, E));
    RAD_ISSUE_N(c, m.op_dit_oidx, 2 * Lx * kPatch, brows(m.b_dit_z, E),
                brows(m.b_dit_oidx, 2 * Lx * kPatch));

    /* 4. Nine active CFG-Zero* flow-matching Euler steps. */
    const RadOperand cfg_op = praw2(A->cfg, RAD_F32, n, 1);
    for (int64_t k = 0; k < kSteps; ++k) {
        RadOperand te = RAD_W(m.w_temb);
        te.offset = k * kDd;
        te.rows = 1;
        RAD_ISSUE_N(c, m.op_temb_b, E, te, brows(m.b_dit_z, E), bcol(m.b_dit_pack, 2 * kDd, kDd, E));
        RAD_ISSUE_N(c, m.op_dit_in, n * kPatch, brow_slice(m.b_xlat, 0, n * kPatch, kLat),
                    RAD_W(m.w_dit_in), RAD_W(m.w_dit_inb), RAD_NONE, brows(m.b_xemb, n * kPatch));
        const RadOperand xemb_p = brows(m.b_xemb, n * kPatch);
        RAD_ISSUE_N(c, m.op_x_cp0, n, xemb_p, bcol(m.b_dit_pack, 7 * kDd, kPatch * kDd, n));
        RAD_ISSUE_N(c, m.op_x_cp1, n, xemb_p,
                    bcol_at(m.b_dit_pack, n, kDitSeq * kDd, 7 * kDd, kPatch * kDd, n));
        RAD_ISSUE_N(c, m.op_dit_flat, E * kDitSeq, brows(m.b_dit_pack, E),
                    brows(m.dit.b_x, E * kDitSeq));
        step_local_stack(c, m, m.dit, E);
        RAD_ISSUE_N(c, m.op_dit_g, E * kPatch, brows(m.dit.b_x, E * kDitSeq),
                    brows(m.b_dit_oidx, E * kPatch), brows(m.b_dit_sel, E * kPatch));
        RAD_ISSUE_N(c, m.op_dit_nf, E * kPatch, brows(m.b_dit_sel, E * kPatch), RAD_W(m.dit.nf),
                    brows(m.b_dit_n, E * kPatch));
        RAD_ISSUE_N(c, m.op_dit_out, E * kPatch, brows(m.b_dit_n, E * kPatch), RAD_W(m.w_dit_out),
                    RAD_W(m.w_dit_outb), RAD_NONE, brow_slice(m.b_vel, 0, E * kPatch, kLat));
        RadOperand dt = RAD_W(m.w_dt);
        dt.offset = k;
        dt.rows = 1;
        RAD_ISSUE_N(c, m.op_euler, n, brows(m.b_xlat, n * kPatch), brows(m.b_vel, E * kPatch),
                    cfg_op, dt, brows(m.b_xlat, n * kPatch));
    }

    /* 5. Persist predicted patch to lane history and vocoder ring. */
    RAD_ISSUE_N(c, m.op_lstore, n, brows(m.b_xlat, n * kPatch), brows(m.b_nidx, n),
                brows(m.b_lat, Lx * kCap));
    RAD_ISSUE_N(c, m.op_hstore, n, brows(m.b_xlat, n * kPatch), lanes, brows(m.b_hist, Lx));

    /* 6. Encode predicted patch via feat_encoder -> base_lm -> FSQ -> fusion -> residual_lm. */
    step_feat_encoder(c, m, brow_slice(m.b_xlat, 0, n * kPatch, kLat), n);
    RAD_ISSUE_N(c, m.op_enc_to_x, n, brows(m.b_enc_out, n), brows(m.b_x, n));
    RAD_ISSUE_N(c, m.op_femb_cp, n, brows(m.b_enc_out, n), brows(m.b_femb, n));

    step_lm_stack(c, batch, m, m.lm, 0, true, m.a_lm_h, m.a_lm_attn, m.a_lm_ff);
    RAD_ISSUE_N(c, m.op_lm_norm, n, brows(m.b_x, n), RAD_W(m.w_lm_norm), brows(m.b_lm_out, n));
    RAD_ISSUE_N(c, m.op_fsq_in, n, brows(m.b_lm_out, n), RAD_W(m.w_fsq_in), RAD_W(m.w_fsq_inb),
                RAD_NONE, brows(m.b_fsq_h, n));
    RAD_ISSUE_N(c, m.op_fsq_act, n, brows(m.b_fsq_h, n), brows(m.b_fsq_h, n));
    RAD_ISSUE_N(c, m.op_fsq_out, n, brows(m.b_fsq_h, n), RAD_W(m.w_fsq_out), RAD_W(m.w_fsq_outb),
                RAD_NONE, brows(m.b_lm_out, n));
    RAD_ISSUE_N(c, m.op_lm_store, n, brows(m.b_lm_out, n), slot, brows(m.b_lm_hid, Lx));

    RAD_ISSUE_N(c, m.op_fcat_l, n, brows(m.b_lm_out, n), bcol(m.b_fcat, 0, kD, n));
    RAD_ISSUE_N(c, m.op_fcat_r, n, brows(m.b_femb, n), bcol(m.b_fcat, kD, kD, n));
    RAD_ISSUE_N(c, m.op_fuse, n, brows(m.b_fcat, n), RAD_W(m.w_fuse), RAD_W(m.w_fuseb), RAD_NONE,
                brows(m.b_x, n));
    step_lm_stack(c, batch, m, m.res, (int)m.n_lm, false, m.a_res_h, m.a_res_attn, m.a_res_ff);
    RAD_ISSUE_N(c, m.op_res_norm, n, brows(m.b_x, n), RAD_W(m.w_res_norm), brows(m.b_lm_out, n));
    RAD_ISSUE_N(c, m.op_res_store, n, brows(m.b_lm_out, n), slot, brows(m.b_res_hid, Lx));
}

static void step_vocode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t L = A->voc_lane;
    const int64_t f0 = A->voc_frame0;
    const int64_t n_tot = A->voc_latents;
    const int64_t left = A->voc_left;
    const int64_t right = A->voc_right;
    const int64_t n_new = n_tot - left - right;
    const int64_t max_patches = kVocCtx + m.vc;
    if (L < 0 || L >= m.lanes || n_new <= 0 || n_new > m.vc || n_tot <= 0 ||
        n_tot > max_patches || right != 0 || f0 < 0 || f0 + n_tot > kCap) {
        rad_step_fail(c, "voxcpm2: vocode chunk outside declared bounds");
        return;
    }

    RAD_ISSUE_N(c, m.op_rowtab, kRowTabLen, brows(m.b_rowtab, kRowTabLen));
    const int64_t avail_rc = m.ref_ctx_n[L];
    const int64_t rc = (f0 == 0 && left < kVocCtx && avail_rc > 0)
                           ? std::min(avail_rc, kVocCtx - left)
                           : 0;
    const int64_t total_patches = rc + n_tot;
    if (total_patches > max_patches) {
        rad_step_fail(c, "voxcpm2: vocode continuation context exceeds stage capacity");
        return;
    }
    if (rc > 0) {
        RAD_ISSUE_N(c, m.op_vlat_r, rc,
                    brow_slice(m.b_ref_ctx, L * kVocCtx + (avail_rc - rc), rc, kPatchDim),
                    brow_slice(m.b_vlat, 0, rc * kPatch, kLat));
        RAD_ISSUE_N(c, m.op_vlat_g, n_tot, brow_slice(m.b_lat, L * kCap + f0, n_tot, kPatchDim),
                    brow_slice(m.b_vlat, rc * kPatch, n_tot * kPatch, kLat));
    } else {
        RAD_ISSUE_N(c, m.op_vlat_g, n_tot, brow_slice(m.b_lat, L * kCap + f0, n_tot, kPatchDim),
                    brow_slice(m.b_vlat, 0, n_tot * kPatch, kLat));
    }
    const int64_t n_lat = total_patches * kPatch;
    const int64_t drop_samples = (rc + left) * kSamplesPerLatent;
    const int64_t emit_samples = n_new * kSamplesPerLatent;
    step_vae_dec(c, m.vdec, brow_slice(m.b_vlat, 0, n_lat, kLat),
                 brow_slice(m.b_rowtab, n_lat, 1, 1), n_lat, drop_samples, emit_samples, m.b_audio);
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    if (!batch->gen || !batch->agen_b) {
        rad_step_fail(c, "voxcpm2 is an audio generator and runs generator passes only");
        return;
    }
    switch (batch->gen) {
    case RAD_GEN_PASS_PROMPT: step_prompt(c, batch, m); return;
    case RAD_GEN_PASS_FRAME:  step_frame(c, batch, m); return;
    case RAD_GEN_PASS_VOCODE: step_vocode(c, batch, m); return;
    default:
        rad_step_fail(c, "voxcpm2: unsupported generator pass kind");
    }
}

/* ================================================================== probe & text_prepare */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = kMaxPrompt;
    out->gen_audio = 1;
    out->gen_ctx = kTotalCtx;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    return RAD_OK;
}

static std::string strip(const std::string& t) {
    const size_t a = t.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return std::string();
    const size_t z = t.find_last_not_of(" \t\r\n");
    return t.substr(a, z - a + 1);
}

static bool has_control_token(const std::string& s) {
    return s.find("<|audio_start|>") != std::string::npos ||
           s.find("<|audio_end|>") != std::string::npos ||
           s.find("<|ref_audio_start|>") != std::string::npos ||
           s.find("<|ref_audio_end|>") != std::string::npos;
}

static int64_t text_prepare(int field, const char* in, char* out, int64_t cap) {
    if (!in) return RAD_E_INVAL;
    auto refuse = [&](const char* why) -> int64_t {
        if (cap > 0) std::snprintf(out, (size_t)cap, "%s", why);
        return RAD_E_INVAL;
    };
    std::string r = strip(in);
    if (field == RAD_TEXT_INPUT || field == RAD_TEXT_INSTRUCTIONS || field == RAD_TEXT_REFERENCE) {
        if (has_control_token(r))
            return refuse("voxcpm2: control tokens (<|audio_*|>) are not allowed in text fields");
    }
    if ((int64_t)r.size() < cap) {
        std::memcpy(out, r.data(), r.size());
        out[r.size()] = 0;
    }
    return (int64_t)r.size();
}

}  /* namespace voxcpm2 */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(voxcpm2)
static const char* const kCloneModes[] = { "continuation", "reference" };
static const RadOptionSpec kOptions[] = {
    { "voc-chunk", RAD_OPT_INT, "2", nullptr, 0,
      "patches a vocoder pass plays, 1 to 4 (each 160 ms of 48 kHz audio)" },
    { "clone-mode", RAD_OPT_ENUM, "continuation", kCloneModes, 2,
      "reference cloning layout: continuation (ref_text + input + ref_audio) or reference "
      "(isolated audio prompt tags before input)" },
};
extern "C" int rad_plugin_option_count(void) { return 2; }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return (i >= 0 && i < 2) ? &kOptions[i] : nullptr;
}
extern "C" int64_t rad_arch_text_prepare(int field, const char* in, char* out, int64_t cap) {
    return voxcpm2::text_prepare(field, in, out, cap);
}
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(voxcpm2, "voxcpm2", "", "0.1.0",
                "VoxCPM2: 28L MiniCPM4 base LM, 8L residual LM, 12L LocalEncoder/LocalDiT flow "
                "head and causal 48 kHz AudioVAE V2")
#endif
