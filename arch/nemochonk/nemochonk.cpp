/* nemochonk -- Mistral 5 / NemoChonk family architecture plugin:
 *   - mistralai/NemoChonk-Nano-95B-A7B-Preview  (D=3072, 72L / 40 fused blocks, H_q=16, H_gdp=24,
 *     H_idx=4, D_lat=768, D_exp=4096, 512 top-10 MXFP4 experts, router_bias_space=score)
 *   - mistralai/NemoChonk-Flash-422B-A24B-Preview (D=5632, 92L / 52 fused blocks, H_q=32, H_gdp=40,
 *     H_idx=8, D_lat=1536, D_exp=7168, 512 top-10 MXFP4 experts, router_bias_space=logit,
 *     gdp.decay.lower_bound=-20.0)
 *
 * Architectural components (language-only; vision encoder & MTP layers cleanly skipped):
 *   1. Wide Residual (S=3 FP32 streams): broadcast embed -> per-sublayer sigmoid read+RMSNorm,
 *      sigmoid write + retention discount (1 - max_forget * sigmoid(-ret)), final readout+RMSNorm.
 *   2. Hybrid layer pattern (M=GDP, *=DSA, -=Dense FFN, E=Shortcut Latent MoE):
 *      - GDP (M): 3-step Householder Gated DeltaProduct (d_k=128, d_v=64, conv_k=4 + SiLU,
 *        softplus log-decay, Mamba2 norm_before_gate=false gated RMSNorm).
 *      - DSA (*): NoPE Sparse MQA (n_kv_heads=1, head_dim=256) with FP8 Lightning Indexer
 *        (LayerNorm q_input_norm & k_norm, upward pow2 FP8 without WHT, top-2048 causal select).
 *      - Dense FFN (-): non-gated 2-matrix MLP with clamped squared-ReLU (C=16.0), stored under
 *        its own pattern index `layers.{i}.ffn.ffn.{w1,w2}.weight`.
 *      - Shortcut Latent MoE (E): routed branch reads PRE-mixer wide residual via
 *        shortcut_moe_reader + shortcut_moe_pre_norm, projects D -> D_lat, runs 512 OCP MXFP4
 *        experts (top-10, normalized sigmoid + correction bias, scale 3.16, clamped squared-ReLU),
 *        latent RMSNorm, projects D_lat -> D, summed with post-mixer shared expert before wide
 *        residual write. Stored under preceding mixer's index `layers.{mixer_idx}.*`.
 *
 * Parallelism:
 *   - Trunk (GDP, DSA, dense FFN, router, latent projections, shared expert) is replicated.
 *   - Routed MXFP4 experts are expert-parallel across `world` ranks (whole even/odd expert slices),
 *     with one all-reduce of the D_lat-wide latent sum before routed_expert_norm.
 *   - Vocab (tok_embeddings, output) is row-sharded with all-reduce after embed_lookup.
 */
#include <arch/rad_arch.h>
#include <arch/rad_expert_split.h>

#include "pixtral.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace nemochonk {
using namespace rad::arch;

enum MixerKind { MIX_GDP = 0, MIX_DSA = 1 };
enum FfnKind   { FFN_NONE = 0, FFN_DENSE = 1, FFN_MOE = 2 };

struct BlockSpec {
    MixerKind mixer = MIX_GDP;
    FfnKind   ffn   = FFN_NONE;
    int       mixer_ckpt_idx = 0;   /* pattern index for mixer (and MoE when ffn == FFN_MOE) */
    int       ffn_ckpt_idx   = -1;  /* pattern index for dense FFN (mixer_ckpt_idx + 1) */
};

struct Config {
    int64_t n_embd = 0;
    int64_t n_layers = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 1;
    int64_t head_dim = 256;
    int64_t hidden_dim = 0;
    int64_t n_vocab = 0;
    double  norm_eps = 1e-5;
    double  clamp_scale = 16.0;

    /* Wide residual */
    int64_t num_residuals = 3;
    double  max_forget = 0.1;

    /* GDP */
    int64_t gdp_n_heads = 24;
    int64_t gdp_k_dim = 128;
    int64_t gdp_v_dim = 64;
    int64_t gdp_conv_k = 4;
    int64_t gdp_nh = 3;
    bool    gdp_has_lb = false;
    double  gdp_lb = -20.0;

    /* DSA */
    int64_t dsa_topk = 2048;
    int64_t dsa_n_heads = 4;
    int64_t dsa_head_dim = 128;
    double  dsa_norm_eps = 1e-6;

    /* MoE */
    int64_t n_expert_all = 512;
    int64_t top_k = 10;
    double  routed_scale = 3.16;
    int64_t expert_hidden_dim = 4096;
    int64_t expert_latent_dim = 768;
    int64_t num_shared_experts = 1;
    int     router_bias_space = 0;  /* 0 = score (Nano), 1 = logit (Flash) */

    /* Native sequential MTP drafter (MistralLarge5MTP) */
    int64_t mtp_n_layers = 0;
    int64_t mtp_depth = 3;
    bool    mtp_is_moe = true;
    bool    mtp_shortcut_moe = false;
    int64_t mtp_dsa_topk = 2048;
    int64_t mtp_dsa_n_heads = 4;
    int64_t mtp_dsa_head_dim = 128;
    double  mtp_dsa_norm_eps = 1e-6;

    std::string pattern;
    std::vector<BlockSpec> blocks;
};

struct WideConnOps {
    rad_weight read_logit = 0;
    rad_weight norm_w = 0;
    rad_weight write_logit = 0;
    rad_weight ret_logit = 0;
    rad_op     op_read = 0;
    rad_op     op_write = 0;
};

struct GdpBlock {
    int kv_layer = 0;
    rad_weight wq = 0, wk = 0, wv = 0, wo_gate = 0, w_decay = 0, w_beta = 0;
    rad_weight q_conv = 0, k_conv = 0, v_conv = 0;
    rad_weight a_log = 0, dt_bias = 0, o_norm = 0, wo = 0;
    rad_op op_wq = 0, op_wk = 0, op_wv = 0, op_wog = 0, op_wdec = 0, op_wbeta = 0;
    rad_op op_qconv = 0, op_kconv = 0, op_vconv = 0;
    rad_op op_rec = 0, op_onorm = 0, op_wo = 0, op_ar = 0;
};

struct DsaBlock {
    int kv_layer = 0;
    rad_weight wq = 0, wk = 0, wv = 0, wo = 0;
    rad_weight q_in_norm_w = 0, q_in_norm_b = 0;
    rad_weight idx_wqb = 0, idx_wk = 0;
    rad_weight idx_knorm_w = 0, idx_knorm_b = 0;
    rad_weight idx_weights = 0;
    rad_op op_wq = 0, op_wk = 0, op_wv = 0, op_kv_store = 0;
    rad_op op_q_in_norm = 0, op_idx_wqb = 0, op_idx_qq = 0;
    rad_op op_idx_wk = 0, op_idx_knorm = 0, op_idx_kq = 0, op_idx_store = 0;
    rad_op op_idx_gate = 0, op_score = 0, op_select = 0;
    rad_op op_attn = 0, op_wo = 0, op_ar = 0;
};

struct DenseFfnBlock {
    rad_weight w1 = 0, w2 = 0;
    rad_op op_w1 = 0, op_act = 0, op_w2 = 0, op_ar = 0;
};

struct MoeBlock {
    /* Pre-mixer shortcut read */
    rad_weight sc_read_logit = 0, sc_pre_norm = 0;
    rad_op     op_sc_read = 0;

    /* Router */
    rad_weight w_gate = 0, w_bias = 0;
    rad_op     op_gate = 0, op_router = 0, op_scatter = 0;

    /* Latent down / norm / up */
    rad_weight w_down = 0, w_lat_norm = 0, w_up = 0;
    rad_op     op_down = 0, op_q_lat = 0, op_lat_ar = 0, op_lat_norm = 0, op_up = 0;

    /* Routed MXFP4 experts (even/odd parity handle runs) */
    rad_weight w1_e = 0, s1_e = 0, w1_o = 0, s1_o = 0;
    rad_weight w2_e = 0, s2_e = 0, w2_o = 0, s2_o = 0;
    int64_t    n_even = 0, n_odd = 0;
    rad_op     op_w1 = 0, op_exp_act = 0, op_q_exp = 0, op_w2 = 0, op_gather = 0;

    /* Shared expert */
    rad_weight sh_w1 = 0, sh_w2 = 0;
    rad_op     op_sh_w1 = 0, op_sh_act = 0, op_sh_w2 = 0, op_sh_ar = 0, op_add_sh = 0;
};

struct Block {
    BlockSpec     spec{};
    WideConnOps   attn_conn{};
    WideConnOps   ffn_conn{};
    GdpBlock      gdp{};
    DsaBlock      dsa{};
    DenseFfnBlock dense{};
    MoeBlock      moe{};
};

struct MtpHead {
    Names nm{ "mtp" };
    bool  shortcut_moe = false;
    int   layer_grp = 0;

    rad_buf x = 0, hidden = 0, emb = 0, cat = 0, out = 0, sc_in = 0;

    rad_weight w_enorm = 0, w_hnorm = 0, w_eh = 0, w_out_norm = 0;
    rad_weight w_attn_norm = 0, w_ffn_norm = 0, w_sc_norm = 0;

    rad_op op_prev = 0, op_emb = 0, op_emb_ar = 0, op_mm_scatter = 0, op_enorm = 0, op_hnorm = 0, op_eh = 0;
    rad_op op_attn_norm = 0, op_sc_gather = 0, op_sc_copy = 0, op_attn_add = 0;
    rad_op op_sel_gather = 0, op_sel_back = 0;
    rad_op op_ffn_norm = 0, op_sc_norm = 0, op_ffn_add = 0;
    rad_op op_out_norm = 0, op_out_copy = 0, op_head = 0;

    DsaBlock dsa{};
    MoeBlock moe{};
};

struct Model {
    Names  nm{};
    Geom   g{};
    Config c{};

    int64_t n_expert_local = 0;
    int64_t expert_base = 0;
    int64_t dsa_score_cols = 0;
    int64_t kv_block_size = RAD_KV_BLOCK;

    /* KV / linear state groups */
    rad_kvgroup kv_dsa_kv = 0;
    rad_kvgroup kv_dsa_idx = 0;
    rad_kvgroup kv_gdp_cq = 0;
    rad_kvgroup kv_gdp_ck = 0;
    rad_kvgroup kv_gdp_cv = 0;
    rad_kvgroup kv_gdp_st = 0;

    /* Shared activation buffers */
    rad_buf x_emb = 0;      /* [T, D] BF16 */
    rad_buf r_buf = 0;      /* [T, S*D] F32 wide residual streams */
    rad_buf h_attn = 0;     /* [T, D] BF16 mixer input */
    rad_buf h_sc = 0;       /* [T, D] BF16 shortcut MoE pre-mixer input */
    rad_buf h_ffn = 0;      /* [T, D] BF16 FFN/shared input */
    rad_buf u_out = 0;      /* [T, D] BF16 branch output */

    /* GDP scratch */
    rad_buf gdp_q_raw = 0, gdp_k_raw = 0, gdp_v_raw = 0;
    rad_buf gdp_q = 0, gdp_k = 0, gdp_v = 0;
    rad_buf gdp_z = 0, gdp_a = 0, gdp_b = 0, gdp_o = 0, gdp_on = 0;

    /* DSA scratch */
    rad_buf dsa_q = 0, dsa_k = 0, dsa_v = 0, dsa_o = 0;
    rad_buf dsa_qin = 0, dsa_iq_raw = 0, dsa_iq_q = 0, dsa_iq_s = 0;
    rad_buf dsa_ik_raw = 0, dsa_ik = 0, dsa_ik_q = 0, dsa_ik_s = 0;
    rad_buf dsa_igate = 0, dsa_scores = 0, dsa_slots = 0, dsa_len = 0;

    /* Dense FFN scratch */
    rad_buf dff_mid = 0, dff_act = 0;

    /* MoE scratch */
    rad_buf moe_logits = 0, moe_ids = 0, moe_ew = 0;
    rad_buf moe_sorted = 0, moe_off = 0, moe_cnt = 0;
    rad_buf moe_z_in = 0, moe_z_q = 0, moe_z_s = 0;
    rad_buf moe_e1 = 0, moe_ea = 0, moe_ea_q = 0, moe_ea_s = 0;
    rad_buf moe_e2 = 0, moe_z_out = 0, moe_z_norm = 0;
    rad_buf moe_sh1 = 0, moe_sha = 0, moe_sh_out = 0;

    /* Final readout & logits */
    rad_buf h_final = 0, h_out = 0, logits = 0;

    /* Top-level weights & ops */
    rad_weight w_emb = 0, w_out_read = 0, w_out_norm = 0, w_lm_head = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_wr_init = 0;
    rad_op op_final_read = 0, op_gather = 0, op_logits = 0;

    /* Vision media injection (Pixtral tower -> x_emb before wide_res_init) */
    rad_buf mm_rows = 0;
    rad_op  op_mm_copy = 0, op_mm_reduce = 0, op_mm_scatter = 0;
    PixtralVision vision{};

    std::vector<Block> blocks;

    /* Native sequential MTP drafter (declared when container carries mtp_* and speculation is on) */
    bool    have_mtp = false;
    MtpHead mtp{};
};

static bool meta_text_getb(const RadModelMeta* meta, const char* key, bool def) {
    const char* s = meta_text_gets(meta, key, nullptr);
    if (!s || !*s || std::strcmp(s, "null") == 0) return def;
    if (std::strcmp(s, "true") == 0 || std::strcmp(s, "1") == 0) return true;
    if (std::strcmp(s, "false") == 0 || std::strcmp(s, "0") == 0) return false;
    return def;
}

static std::unique_ptr<Model> g_models[MAX_SLOTS];

static int parse_config(const RadModelMeta* meta, Config& c) {
    c.n_embd = meta->n_embd;
    c.n_layers = meta->n_layers;
    c.n_head = meta->n_head;
    c.n_head_kv = meta->n_head_kv > 0 ? meta->n_head_kv : 1;
    c.head_dim = meta->head_dim;
    c.hidden_dim = meta->n_ff;
    c.n_vocab = meta->n_vocab;
    c.norm_eps = meta->rms_eps > 0 ? (double)meta->rms_eps : 1e-5;
    c.clamp_scale = meta_text_getf(meta, "squared_relu_tanh_clamp_scale", 16.0);

    c.num_residuals = meta_text_geti(meta, "residual.wide_residual.num_residuals", 3);
    c.max_forget = meta_text_getf(meta, "residual.wide_residual.retention.max_forget", 0.1);

    c.gdp_n_heads = meta_text_geti(meta, "gdp.n_v_heads", 24);
    c.gdp_k_dim   = meta_text_geti(meta, "gdp.qk_head_dim", 128);
    c.gdp_v_dim   = meta_text_geti(meta, "gdp.v_head_dim", 64);
    c.gdp_conv_k  = meta_text_geti(meta, "gdp.conv_kernel_size", 4);
    c.gdp_nh      = meta_text_geti(meta, "gdp.num_householder", 3);
    if (const char* lb = meta_text_gets(meta, "gdp.decay.lower_bound", nullptr)) {
        if (*lb && std::strcmp(lb, "null") != 0) {
            char* end = nullptr;
            const double v = std::strtod(lb, &end);
            if (!end || end == lb || *end != '\0' || !std::isfinite(v)) {
                fprintf(stderr, "radiance: nemochonk: invalid gdp.decay.lower_bound '%s'\n", lb);
                return RAD_E_INVAL;
            }
            c.gdp_has_lb = true;
            c.gdp_lb = v;
        }
    }

    c.dsa_topk     = meta_text_geti(meta, "dsa.topk", 2048);
    c.dsa_n_heads  = meta_text_geti(meta, "dsa.n_heads", 4);
    c.dsa_head_dim = meta_text_geti(meta, "dsa.head_dim", 128);
    c.dsa_norm_eps = meta_text_getf(meta, "dsa.norm_eps", 1e-6);

    c.n_expert_all       = meta_text_geti(meta, "moe.num_experts", meta->n_expert);
    c.top_k              = meta_text_geti(meta, "moe.num_experts_per_tok", meta->n_expert_used);
    c.routed_scale       = meta_text_getf(meta, "moe.routed_scale", 3.16);
    c.expert_hidden_dim  = meta_text_geti(meta, "moe.expert_hidden_dim", 4096);
    c.expert_latent_dim  = meta_text_geti(meta, "moe.expert_latent_dim", 768);
    c.num_shared_experts = meta_text_geti(meta, "moe.num_shared_experts", 1);
    if (const char* bs = meta_text_gets(meta, "moe.router_bias_space", "score")) {
        if (std::strcmp(bs, "score") == 0) {
            c.router_bias_space = 0;
        } else if (std::strcmp(bs, "logit") == 0) {
            c.router_bias_space = 1;
        } else {
            fprintf(stderr, "radiance: nemochonk: unknown moe.router_bias_space '%s' "
                            "(expected 'score' or 'logit')\n", bs);
            return RAD_E_INVAL;
        }
    }

    c.mtp_n_layers     = meta_text_geti(meta, "mtp.n_layers", 0);
    c.mtp_depth        = meta_text_geti(meta, "mtp.depth", 3);
    c.mtp_is_moe       = meta_text_getb(meta, "mtp.is_moe", true);
    c.mtp_shortcut_moe = meta_text_getb(meta, "mtp.shortcut_moe", false);
    c.mtp_dsa_topk     = meta_text_geti(meta, "mtp.dsa.topk", c.dsa_topk);
    c.mtp_dsa_n_heads  = meta_text_geti(meta, "mtp.dsa.n_heads", c.dsa_n_heads);
    c.mtp_dsa_head_dim = meta_text_geti(meta, "mtp.dsa.head_dim", c.dsa_head_dim);
    c.mtp_dsa_norm_eps = meta_text_getf(meta, "mtp.dsa.norm_eps", c.dsa_norm_eps);
    if (c.mtp_n_layers > 0 &&
        (c.mtp_dsa_topk != c.dsa_topk || c.mtp_dsa_n_heads != c.dsa_n_heads ||
         c.mtp_dsa_head_dim != c.dsa_head_dim ||
         !std::isfinite(c.mtp_dsa_norm_eps) || c.mtp_dsa_norm_eps <= 0.0)) {
        fprintf(stderr, "radiance: nemochonk: mtp.dsa geometry (heads=%lld, dim=%lld, topk=%lld, "
                        "eps=%g) must match trunk dsa (heads=%lld, dim=%lld, topk=%lld)\n",
                (long long)c.mtp_dsa_n_heads, (long long)c.mtp_dsa_head_dim,
                (long long)c.mtp_dsa_topk, c.mtp_dsa_norm_eps,
                (long long)c.dsa_n_heads, (long long)c.dsa_head_dim, (long long)c.dsa_topk);
        return RAD_E_INVAL;
    }

    const char* pat = meta_text_gets(meta, "hybrid_layer_pattern", nullptr);
    if (!pat || !*pat) {
        fprintf(stderr, "radiance: nemochonk: missing hybrid_layer_pattern in metadata\n");
        return RAD_E_FORMAT;
    }
    c.pattern = pat;
    if ((int64_t)c.pattern.size() != c.n_layers) {
        fprintf(stderr, "radiance: nemochonk: hybrid_layer_pattern length %zu != n_layers %lld\n",
                c.pattern.size(), (long long)c.n_layers);
        return RAD_E_FORMAT;
    }
    if (c.n_embd < 16 || c.n_vocab < 1 || c.n_head < 1 || c.n_head_kv != 1 || c.head_dim < 16 ||
        c.num_residuals < 1 || c.num_residuals > 8 || c.gdp_conv_k < 2 || c.gdp_nh < 1) {
        fprintf(stderr, "radiance: nemochonk: invalid geometry (D=%lld, V=%lld, H=%lld/%lldx%lld)\n",
                (long long)c.n_embd, (long long)c.n_vocab, (long long)c.n_head,
                (long long)c.n_head_kv, (long long)c.head_dim);
        return RAD_E_UNSUPPORTED;
    }

    /* Parse hybrid_layer_pattern into fused blocks. */
    c.blocks.clear();
    for (int i = 0; i < (int)c.pattern.size(); ) {
        const char ch = c.pattern[(size_t)i];
        if (ch != 'M' && ch != '*') {
            fprintf(stderr, "radiance: nemochonk: expected mixer ('M' or '*') at pattern[%d], got '%c'\n",
                    i, ch);
            return RAD_E_FORMAT;
        }
        BlockSpec bs{};
        bs.mixer = (ch == 'M') ? MIX_GDP : MIX_DSA;
        bs.mixer_ckpt_idx = i;
        bs.ffn = FFN_NONE;
        bs.ffn_ckpt_idx = -1;
        if (i + 1 < (int)c.pattern.size()) {
            const char nx = c.pattern[(size_t)(i + 1)];
            if (nx == '-') {
                bs.ffn = FFN_DENSE;
                bs.ffn_ckpt_idx = i + 1;
                i += 2;
            } else if (nx == 'E') {
                bs.ffn = FFN_MOE;
                bs.ffn_ckpt_idx = i;  /* Shortcut MoE tensors live under preceding mixer index */
                i += 2;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
        c.blocks.push_back(bs);
    }
    return RAD_OK;
}

static rad_op decl_gemm_bf16(RadBuilder* b, int64_t T, int64_t N, int64_t K, rad_weight w,
                             rad_buf in, rad_buf out) {
    return rw(b,
              RAD_OP(b, "gemm_nt",
                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", N), RAD_INT("K", K),
                                RAD_STR("dtype", "bf16")),
                     RAD_WEIGHTS(w)),
              { in }, { out });
}

static int decl_wide_conn(RadBuilder* b, Names& nm, const Config& c, int64_t T, int blk_idx,
                          const char* rad_prefix, const char* ckpt_conn, const char* ckpt_norm,
                          rad_buf r_buf, rad_buf read_out, rad_buf write_in,
                          WideConnOps* out, RadWeightGroup wg) {
    const char* rl_nm = nm.f("%s.read_logit", rad_prefix);
    const char* nw_nm = nm.f("%s.norm.weight", rad_prefix);
    const char* wl_nm = nm.f("%s.write_logit", rad_prefix);
    const char* rt_nm = nm.f("%s.retention_logit", rad_prefix);
    RAD_ARCH_TRY(map_copy(b, rl_nm, nm.ckpt("%s.reader.read_logit", ckpt_conn)));
    RAD_ARCH_TRY(map_copy(b, nw_nm, nm.ckpt("%s", ckpt_norm)));
    RAD_ARCH_TRY(map_copy(b, wl_nm, nm.ckpt("%s.writer.write_logit", ckpt_conn)));
    RAD_ARCH_TRY(map_copy(b, rt_nm, nm.ckpt("%s.writer.discount.retention_logit", ckpt_conn)));

    out->read_logit  = decl_w(b, rl_nm, RAD_F32, { c.num_residuals }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
    out->norm_w      = decl_w(b, nw_nm, RAD_F32, { c.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
    out->write_logit = decl_w(b, wl_nm, RAD_F32, { c.num_residuals }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
    out->ret_logit   = decl_w(b, rt_nm, RAD_F32, { c.num_residuals }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
    if (!out->read_logit || !out->norm_w || !out->write_logit || !out->ret_logit)
        return RAD_E_INVAL;

    out->op_read = rw(b,
                      RAD_OP(b, "wide_res_read_rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.n_embd),
                                        RAD_INT("streams", c.num_residuals),
                                        RAD_F64("eps", c.norm_eps), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(out->read_logit, out->norm_w)),
                      { r_buf }, { read_out });
    out->op_write = rw(b,
                       RAD_OP(b, "wide_res_write",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.n_embd),
                                         RAD_INT("streams", c.num_residuals),
                                         RAD_F64("max_forget", c.max_forget),
                                         RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(out->write_logit, out->ret_logit)),
                       { r_buf, write_in }, { r_buf });
    (void)blk_idx;
    return out->op_read && out->op_write ? RAD_OK : RAD_E_INVAL;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    auto owned = std::make_unique<Model>();
    Model& m = *owned;
    m.nm = Names(ctx->scope);

    /* arch_splits_ff = true: experts are split across world ranks; trunk is replicated.
     * attn_replicate_ok = true: a world that does not divide n_head (world 3) runs all DSA heads
     * on every rank through the tp_dsa=false path, which declares no all-reduce on its output. */
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16, /*arch_splits_ff=*/true,
                           /*attn_world_ok=*/false, /*attn_replicate_ok=*/true));
    RAD_ARCH_TRY(parse_config(meta, m.c));

    const Geom& g = m.g;
    const Config& c = m.c;
    Names& nm = m.nm;
    const int64_t T = g.max_tok;
    const int64_t D = c.n_embd;

    bool has_gdp = false, has_dsa = false, has_dense = false, has_moe = false;
    for (const BlockSpec& bs : c.blocks) {
        if (bs.mixer == MIX_GDP) has_gdp = true;
        if (bs.mixer == MIX_DSA) has_dsa = true;
        if (bs.ffn == FFN_DENSE) has_dense = true;
        if (bs.ffn == FFN_MOE)   has_moe = true;
    }

    /* Probe backing container before buffer/KV declaration so old .rad files without MTP weights
     * degrade cleanly while new checkpoints & rad-convert pack and serve native MTP. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("tok_embeddings.weight")));
    RadEncoding te_enc{};
    const bool has_backing = weight_enc(b, nm.f("token_embd.weight"), &te_enc);

    bool want_mtp = (rad_ctx_draft_head(ctx) != 0) && c.mtp_n_layers >= 1 && c.mtp_is_moe;
    if (want_mtp) {
        const char* eh_nm = m.mtp.nm.f("eh_proj.weight");
        RAD_ARCH_TRY(map_copy(b, eh_nm, nm.ckpt("mtp_linear.weight")));
        RadEncoding eh_enc{};
        if (has_backing && !weight_enc(b, eh_nm, &eh_enc)) {
            want_mtp = false;
            rad_note(b, "nemochonk: container has no MTP weights; native MTP disabled");
        }
    }

    bool want_vision = (ctx->max_enc_patches > 0) && PixtralVision::present(meta);
    if (want_vision) {
        const int vrc = PixtralVision::probe_backing(b, nm, has_backing);
        if (vrc < 0) return vrc;
        if (vrc == 0) {
            want_vision = false;
            rad_note(b, "nemochonk: container has no vision weights; Pixtral vision disabled");
        }
    }

    const bool need_dsa = has_dsa || want_mtp;
    const bool need_moe = has_moe || want_mtp;

    if (need_moe) {
        if (c.n_expert_all < 2 || c.top_k < 1 || c.top_k > c.n_expert_all ||
            (c.expert_latent_dim % 32) != 0 || (c.expert_hidden_dim % 32) != 0) {
            fprintf(stderr, "radiance: nemochonk: invalid MoE config (E=%lld, top_k=%lld, "
                            "world=%d, lat=%lld, exp_ff=%lld)\n",
                    (long long)c.n_expert_all, (long long)c.top_k, g.world,
                    (long long)c.expert_latent_dim, (long long)c.expert_hidden_dim);
            return RAD_E_UNSUPPORTED;
        }
        bool split_given = false;
        if (!rad_expert_split(c.n_expert_all, g.world, g.rank, /*step=*/2,
                              ctx ? ctx->expert_split : nullptr,
                              &m.n_expert_local, &m.expert_base, &split_given)) {
            if (split_given) {
                fprintf(stderr, "radiance: nemochonk: --expert-split '%s' does not match "
                                "E=%lld across world=%d (counts must be even and sum to E)\n",
                        ctx->expert_split, (long long)c.n_expert_all, g.world);
                return RAD_E_INVAL;
            }
            if ((c.n_expert_all % g.world) != 0) {
                fprintf(stderr, "radiance: nemochonk: E=%lld not divisible by world=%d\n",
                        (long long)c.n_expert_all, g.world);
                return RAD_E_UNSUPPORTED;
            }
            /* Small synthetic single-expert-per-rank test fallback */
            m.n_expert_local = c.n_expert_all / g.world;
            m.expert_base    = m.n_expert_local * g.rank;
        }
    }

    /* ---- KV & linear state groups ---- */
    const int kv_dt = rad_kv_cache_dtype(ctx, RAD_BF16);
    if (kv_dt != RAD_BF16 && kv_dt != RAD_F8E4M3) {
        fprintf(stderr, "radiance: nemochonk serves bf16 or fp8_e4m3 KV cache, not %s\n",
                rad_dtype_name((uint32_t)kv_dt));
        return RAD_E_UNSUPPORTED;
    }
    const char* kv_dt_name = rad_dtype_name((uint32_t)kv_dt);

    if (need_dsa) {
        RadKVGroupDecl kd{};
        kd.kind      = RAD_KV_FULL;
        kd.dtype     = kv_dt;
        kd.n_head_kv = 1;
        kd.head_dim  = c.head_dim;
        m.kv_dsa_kv  = rad_decl_kv_group(b, nm.f("kv_dsa"), &kd);
        if (!m.kv_dsa_kv) return RAD_E_INVAL;
        if (g.world > 1) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_dsa_kv));
        m.kv_block_size = 16;

        RadKVGroupDecl id{};
        id.kind      = RAD_KV_FULL;
        id.dtype     = RAD_U8;
        id.n_head_kv = 1;
        id.head_dim  = (c.dsa_head_dim + 4) / 2;  /* row_bytes = dsa_head_dim + 4 (132 B) */
        m.kv_dsa_idx = rad_decl_kv_group(b, nm.f("kv_dsa_idx"), &id);
        if (!m.kv_dsa_idx) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_kv_group_dense_read(b, m.kv_dsa_idx));
        if (g.world > 1) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_dsa_idx));

        m.dsa_score_cols = ((g.max_ctx + m.kv_block_size - 1) / m.kv_block_size) * m.kv_block_size;
    }

    const bool tp_gdp    = g.world > 1 && (c.gdp_n_heads % g.world) == 0;
    const bool tp_dsa    = g.world > 1 && (c.n_head % g.world) == 0;
    const bool tp_dense  = g.world > 1 && (c.hidden_dim % g.world) == 0;
    const bool tp_shared = g.world > 1 && c.num_shared_experts > 0 &&
                           (c.expert_hidden_dim % g.world) == 0;

    const int64_t gdp_h_loc = tp_gdp    ? (c.gdp_n_heads / g.world)      : c.gdp_n_heads;
    const int64_t dsa_h_loc = tp_dsa    ? (c.n_head / g.world)           : c.n_head;
    const int64_t dff_loc   = tp_dense  ? (c.hidden_dim / g.world)       : c.hidden_dim;
    const int64_t sh_loc    = tp_shared ? (c.expert_hidden_dim / g.world) : c.expert_hidden_dim;

    const int64_t gdp_q_dim = gdp_h_loc * c.gdp_k_dim;
    const int64_t gdp_k_dim = gdp_h_loc * c.gdp_nh * c.gdp_k_dim;
    const int64_t gdp_v_dim = gdp_h_loc * c.gdp_nh * c.gdp_v_dim;
    const int64_t gdp_o_dim = gdp_h_loc * c.gdp_v_dim;

    if (has_gdp) {
        auto decl_conv_grp = [&](const char* name, int64_t ch) -> rad_kvgroup {
            RadKVGroupDecl d{};
            d.kind       = RAD_KV_CONV;
            d.dtype      = RAD_BF16;
            d.n_head_kv  = 1;
            d.head_dim   = ch;
            d.conv_width = c.gdp_conv_k;
            return rad_decl_kv_group(b, nm.f("%s", name), &d);
        };
        m.kv_gdp_cq = decl_conv_grp("kv_gdp_conv_q", gdp_q_dim);
        m.kv_gdp_ck = decl_conv_grp("kv_gdp_conv_k", gdp_k_dim);
        m.kv_gdp_cv = decl_conv_grp("kv_gdp_conv_v", gdp_v_dim);

        RadKVGroupDecl sd{};
        sd.kind         = RAD_KV_LINEAR;
        sd.dtype        = RAD_F32;
        sd.n_head_kv    = gdp_h_loc;
        sd.state_dim[0] = c.gdp_v_dim;
        sd.state_dim[1] = c.gdp_k_dim;
        m.kv_gdp_st     = rad_decl_kv_group(b, nm.f("kv_gdp_state"), &sd);
        if (!m.kv_gdp_cq || !m.kv_gdp_ck || !m.kv_gdp_cv || !m.kv_gdp_st) return RAD_E_INVAL;
    }

    /* ---- Activation buffers ---- */
    m.x_emb  = decl_b(b, nm.f("x_emb"), RAD_BF16, { T, D });
    m.r_buf  = decl_b(b, nm.f("wide_r"), RAD_F32, { T, c.num_residuals * D });
    m.h_attn = decl_b(b, nm.f("h_attn"), RAD_BF16, { T, D });
    m.h_sc   = decl_b(b, nm.f("h_sc"), RAD_BF16, { T, D });
    m.h_ffn  = decl_b(b, nm.f("h_ffn"), RAD_BF16, { T, D });
    m.u_out  = decl_b(b, nm.f("u_out"), RAD_BF16, { T, D });

    if (has_gdp) {
        m.gdp_q_raw = decl_b(b, nm.f("gdp.q_raw"), RAD_BF16, { T, gdp_q_dim });
        m.gdp_k_raw = decl_b(b, nm.f("gdp.k_raw"), RAD_BF16, { T, gdp_k_dim });
        m.gdp_v_raw = decl_b(b, nm.f("gdp.v_raw"), RAD_BF16, { T, gdp_v_dim });
        m.gdp_q     = decl_b(b, nm.f("gdp.q"), RAD_BF16, { T, gdp_q_dim });
        m.gdp_k     = decl_b(b, nm.f("gdp.k"), RAD_BF16, { T, gdp_k_dim });
        m.gdp_v     = decl_b(b, nm.f("gdp.v"), RAD_BF16, { T, gdp_v_dim });
        m.gdp_z     = decl_b(b, nm.f("gdp.z"), RAD_BF16, { T, gdp_o_dim });
        m.gdp_a     = decl_b(b, nm.f("gdp.a"), RAD_BF16, { T, gdp_h_loc });
        m.gdp_b     = decl_b(b, nm.f("gdp.b"), RAD_BF16, { T, gdp_h_loc * c.gdp_nh });
        m.gdp_o     = decl_b(b, nm.f("gdp.o"), RAD_BF16, { T, gdp_o_dim });
        m.gdp_on    = decl_b(b, nm.f("gdp.on"), RAD_BF16, { T, gdp_o_dim });
    }

    if (need_dsa) {
        const int64_t qd = dsa_h_loc * c.head_dim;
        const int64_t dsa_nh = std::max(c.dsa_n_heads, want_mtp ? c.mtp_dsa_n_heads : 0);
        const int64_t dsa_hd = std::max(c.dsa_head_dim, want_mtp ? c.mtp_dsa_head_dim : 0);
        const int64_t dsa_tk = std::max(c.dsa_topk, want_mtp ? c.mtp_dsa_topk : 0);
        m.dsa_q      = decl_b(b, nm.f("dsa.q"), RAD_BF16, { T, qd });
        m.dsa_k      = decl_b(b, nm.f("dsa.k"), RAD_BF16, { T, c.head_dim });
        m.dsa_v      = decl_b(b, nm.f("dsa.v"), RAD_BF16, { T, c.head_dim });
        m.dsa_o      = decl_b(b, nm.f("dsa.o"), RAD_BF16, { T, qd });
        m.dsa_qin    = decl_b(b, nm.f("dsa.q_in"), RAD_BF16, { T, D });
        m.dsa_iq_raw = decl_b(b, nm.f("dsa.iq_raw"), RAD_BF16, { T, dsa_nh * dsa_hd });
        m.dsa_iq_q   = decl_b(b, nm.f("dsa.iq_q"), RAD_F8E4M3, { T * dsa_nh, dsa_hd });
        m.dsa_iq_s   = decl_b(b, nm.f("dsa.iq_s"), RAD_F32, { T * dsa_nh, 1 });
        m.dsa_ik_raw = decl_b(b, nm.f("dsa.ik_raw"), RAD_BF16, { T, dsa_hd });
        m.dsa_ik     = decl_b(b, nm.f("dsa.ik"), RAD_BF16, { T, dsa_hd });
        m.dsa_ik_q   = decl_b(b, nm.f("dsa.ik_q"), RAD_F8E4M3, { T, dsa_hd });
        m.dsa_ik_s   = decl_b(b, nm.f("dsa.ik_s"), RAD_F32, { T, 1 });
        m.dsa_igate  = decl_b(b, nm.f("dsa.igate"), RAD_F32, { T, dsa_nh });
        m.dsa_scores = decl_b(b, nm.f("dsa.scores"), RAD_F32, { T, m.dsa_score_cols });
        m.dsa_slots  = decl_b(b, nm.f("dsa.slots"), RAD_I32, { T, dsa_tk });
        m.dsa_len    = decl_b(b, nm.f("dsa.len"), RAD_I32, { T });
    }

    if (has_dense) {
        m.dff_mid = decl_b(b, nm.f("dff.mid"), RAD_BF16, { T, dff_loc });
        m.dff_act = decl_b(b, nm.f("dff.act"), RAD_BF16, { T, dff_loc });
    }

    if (need_moe) {
        const int64_t S = T * c.top_k;
        const int64_t g_act = 128;
        m.moe_logits = decl_b(b, nm.f("moe.logits"), RAD_F32, { T, c.n_expert_all });
        m.moe_ids    = decl_b(b, nm.f("moe.ids"), RAD_I32, { T, c.top_k });
        m.moe_ew     = decl_b(b, nm.f("moe.ew"), RAD_F32, { T, c.top_k });
        m.moe_sorted = decl_b(b, nm.f("moe.sorted"), RAD_I32, { S });
        m.moe_off    = decl_b(b, nm.f("moe.off"), RAD_I32, { m.n_expert_local + 1 });
        m.moe_cnt    = decl_b(b, nm.f("moe.cnt"), RAD_I32, { m.n_expert_local }, RAD_BUF_PERSIST);

        m.moe_z_in   = decl_b(b, nm.f("moe.z_in"), RAD_BF16, { T, c.expert_latent_dim });
        m.moe_z_q    = decl_b(b, nm.f("moe.z_q"), RAD_F8E4M3, { T, c.expert_latent_dim });
        m.moe_z_s    = decl_b(b, nm.f("moe.z_s"), RAD_F32, { T, (c.expert_latent_dim + g_act - 1) / g_act });

        m.moe_e1     = decl_b(b, nm.f("moe.e1"), RAD_BF16, { S, c.expert_hidden_dim });
        m.moe_ea     = decl_b(b, nm.f("moe.ea"), RAD_BF16, { S, c.expert_hidden_dim });
        m.moe_ea_q   = decl_b(b, nm.f("moe.ea_q"), RAD_F8E4M3, { S, c.expert_hidden_dim });
        m.moe_ea_s   = decl_b(b, nm.f("moe.ea_s"), RAD_F32, { S, (c.expert_hidden_dim + g_act - 1) / g_act });

        m.moe_e2     = decl_b(b, nm.f("moe.e2"), RAD_BF16, { S, c.expert_latent_dim });
        m.moe_z_out  = decl_b(b, nm.f("moe.z_out"), RAD_BF16, { T, c.expert_latent_dim });
        m.moe_z_norm = decl_b(b, nm.f("moe.z_norm"), RAD_BF16, { T, c.expert_latent_dim });

        if (c.num_shared_experts > 0) {
            m.moe_sh1    = decl_b(b, nm.f("moe.sh1"), RAD_BF16, { T, sh_loc });
            m.moe_sha    = decl_b(b, nm.f("moe.sha"), RAD_BF16, { T, sh_loc });
            m.moe_sh_out = decl_b(b, nm.f("moe.sh_out"), RAD_BF16, { T, D });
        }
    }

    m.h_final = decl_b(b, nm.f("h_final"), RAD_BF16, { T, D },
                       want_mtp ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    m.h_out   = decl_b(b, nm.f("h_out"), RAD_BF16, { g.max_logit_rows, D });
    m.logits  = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    /* ---- Embeddings & wide residual init ---- */
    RAD_ARCH_TRY(map_copy(b, nm.f("wide_readout.read_logit"), nm.ckpt("wide_residual_readout.read_logit")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("output.weight")));

    m.w_emb = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, D },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_read = decl_w(b, nm.f("wide_readout.read_logit"), RAD_F32, { c.num_residuals },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { D },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_lm_head = decl_w(b, nm.f("output.weight"), RAD_BF16, { g.n_vocab, D },
                         RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    if (!m.w_emb || !m.w_out_read || !m.w_out_norm || !m.w_lm_head) return RAD_E_INVAL;
    /* Ragged vocab shards (world 3): give the loader each rank's checkpoint row span. Without
     * it share.cpp takes the even-share path and refuses 262144 rows that do not divide by 3. */
    if (g.world > 1 && g.n_vocab_all % g.world) {
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_emb, g.vocab_off, g.vocab_off + g.n_vocab));
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_lm_head, g.vocab_off, g.vocab_off + g.n_vocab));
    }

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", D),
                                  RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                  RAD_INT("vocab_offset", g.vocab_off)),
                       RAD_WEIGHTS(m.w_emb)),
                    {}, { m.x_emb });
    if (g.world > 1) m.op_embed_ar = decl_all_reduce_exact(b, g, m.x_emb);

    if (want_vision) {
        m.mm_rows = decl_b(b, nm.f("mm_rows"), RAD_BF16, { T, D });
        if (!m.mm_rows) return RAD_E_INVAL;
        m.op_mm_copy = rw(b, RAD_OP(b, "cast",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                        RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                             RAD_NOWEIGHTS),
                          {}, { m.mm_rows });
        if (g.world > 1) m.op_mm_reduce = decl_all_reduce_exact(b, g, m.mm_rows);
        m.op_mm_scatter = rw(b, RAD_OP(b, "scatter_rows",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                             { m.mm_rows, m.x_emb }, { m.x_emb });
        if (!m.op_mm_copy || !m.op_mm_scatter) return RAD_E_INVAL;
    }

    m.op_wr_init = rw(b, RAD_OP(b, "wide_res_init",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                    RAD_INT("streams", c.num_residuals), RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                      { m.x_emb }, { m.r_buf });

    /* ---- Blocks ---- */
    m.blocks.resize(c.blocks.size());
    int gdp_layer_i = 0;
    int dsa_layer_i = 0;

    for (int bi = 0; bi < (int)c.blocks.size(); ++bi) {
        Block& blk = m.blocks[(size_t)bi];
        blk.spec = c.blocks[(size_t)bi];
        const int mi = blk.spec.mixer_ckpt_idx;
        const RadWeightGroup wg = grp_layer(bi);

        /* Mixer wide residual read/write */
        RAD_ARCH_TRY(decl_wide_conn(
            b, nm, c, T, bi, nm.f("blk.%d.attn_conn", bi),
            nm.f("layers.%d.attention_connection", mi),
            nm.f("layers.%d.attention_norm.weight", mi),
            m.r_buf, m.h_attn, m.u_out, &blk.attn_conn, wg));

        /* Shortcut MoE pre-mixer read (must happen BEFORE mixer writes to r_buf!) */
        if (blk.spec.ffn == FFN_MOE) {
            MoeBlock& mb = blk.moe;
            const char* rl_nm = nm.f("blk.%d.sc_moe.read_logit", bi);
            const char* nw_nm = nm.f("blk.%d.sc_moe.pre_norm.weight", bi);
            RAD_ARCH_TRY(map_copy(b, rl_nm, nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", mi)));
            RAD_ARCH_TRY(map_copy(b, nw_nm, nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", mi)));
            mb.sc_read_logit = decl_w(b, rl_nm, RAD_F32, { c.num_residuals }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            mb.sc_pre_norm   = decl_w(b, nw_nm, RAD_F32, { D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            if (!mb.sc_read_logit || !mb.sc_pre_norm) return RAD_E_INVAL;
            mb.op_sc_read = rw(b,
                               RAD_OP(b, "wide_res_read_rmsnorm",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                                 RAD_INT("streams", c.num_residuals),
                                                 RAD_F64("eps", c.norm_eps), RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(mb.sc_read_logit, mb.sc_pre_norm)),
                               { m.r_buf }, { m.h_sc });
        }

        /* ---- Mixer: GDP or DSA ---- */
        if (blk.spec.mixer == MIX_GDP) {
            GdpBlock& gb = blk.gdp;
            gb.kv_layer = gdp_layer_i++;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, gb.kv_layer, m.kv_gdp_cq));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, gb.kv_layer, m.kv_gdp_ck));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, gb.kv_layer, m.kv_gdp_cv));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, gb.kv_layer, m.kv_gdp_st));

            const int gdp_sh_r = tp_gdp ? RAD_SHARD_ROW : RAD_SHARD_NONE;
            const int gdp_sh_c = tp_gdp ? RAD_SHARD_COL : RAD_SHARD_NONE;
            auto mw_bf16 = [&](const char* rname, const char* ckpt_sfx,
                               std::initializer_list<int64_t> sh, int shard) -> rad_weight {
                const char* rn = nm.f("blk.%d.%s", bi, rname);
                if (map_copy(b, rn, nm.ckpt("layers.%d.attention.%s", mi, ckpt_sfx)) < 0) return 0;
                return decl_w(b, rn, RAD_BF16, sh, RAD_ACCESS_PER_TOKEN, shard, wg);
            };
            auto mw_f32 = [&](const char* rname, const char* ckpt_sfx,
                              std::initializer_list<int64_t> sh, int shard) -> rad_weight {
                const char* rn = nm.f("blk.%d.%s", bi, rname);
                if (map_copy(b, rn, nm.ckpt("layers.%d.attention.%s", mi, ckpt_sfx)) < 0) return 0;
                return decl_w(b, rn, RAD_F32, sh, RAD_ACCESS_PER_TOKEN, shard, wg);
            };

            gb.wq      = mw_bf16("gdp_wq.weight", "wq.weight", { gdp_q_dim, D }, gdp_sh_r);
            gb.wk      = mw_bf16("gdp_wk.weight", "wk.weight", { gdp_k_dim, D }, gdp_sh_r);
            gb.wv      = mw_bf16("gdp_wv.weight", "wv.weight", { gdp_v_dim, D }, gdp_sh_r);
            gb.wo_gate = mw_bf16("gdp_wog.weight", "wo_gate.weight", { gdp_o_dim, D }, gdp_sh_r);
            gb.w_decay = mw_bf16("gdp_wdec.weight", "w_decay.weight", { gdp_h_loc, D }, gdp_sh_r);
            gb.w_beta  = mw_bf16("gdp_wbeta.weight", "w_beta.weight", { gdp_h_loc * c.gdp_nh, D }, gdp_sh_r);
            gb.q_conv  = mw_bf16("gdp_qconv.weight", "q_conv1d.weight", { gdp_q_dim, c.gdp_conv_k }, gdp_sh_r);
            gb.k_conv  = mw_bf16("gdp_kconv.weight", "k_conv1d.weight", { gdp_k_dim, c.gdp_conv_k }, gdp_sh_r);
            gb.v_conv  = mw_bf16("gdp_vconv.weight", "v_conv1d.weight", { gdp_v_dim, c.gdp_conv_k }, gdp_sh_r);
            gb.a_log   = mw_f32 ("gdp_alog.weight", "decay.A_log", { gdp_h_loc }, gdp_sh_r);
            gb.dt_bias = mw_f32 ("gdp_dtbias.weight", "decay.dt_bias", { gdp_h_loc }, gdp_sh_r);
            gb.o_norm  = mw_f32 ("gdp_onorm.weight", "o_norm.weight", { gdp_o_dim }, gdp_sh_r);
            gb.wo      = mw_bf16("gdp_wo.weight", "wo.weight", { D, gdp_o_dim }, gdp_sh_c);
            if (!gb.wq || !gb.wk || !gb.wv || !gb.wo_gate || !gb.w_decay || !gb.w_beta ||
                !gb.q_conv || !gb.k_conv || !gb.v_conv || !gb.a_log || !gb.dt_bias ||
                !gb.o_norm || !gb.wo)
                return RAD_E_INVAL;

            gb.op_wq    = decl_gemm_bf16(b, T, gdp_q_dim, D, gb.wq, m.h_attn, m.gdp_q_raw);
            gb.op_wk    = decl_gemm_bf16(b, T, gdp_k_dim, D, gb.wk, m.h_attn, m.gdp_k_raw);
            gb.op_wv    = decl_gemm_bf16(b, T, gdp_v_dim, D, gb.wv, m.h_attn, m.gdp_v_raw);
            gb.op_wog   = decl_gemm_bf16(b, T, gdp_o_dim, D, gb.wo_gate, m.h_attn, m.gdp_z);
            gb.op_wdec  = decl_gemm_bf16(b, T, gdp_h_loc, D, gb.w_decay, m.h_attn, m.gdp_a);
            gb.op_wbeta = decl_gemm_bf16(b, T, gdp_h_loc * c.gdp_nh, D, gb.w_beta, m.h_attn, m.gdp_b);

            auto decl_conv_op = [&](int64_t ch, rad_weight w, rad_buf in, rad_buf out) {
                return rw(b, RAD_OP(b, "ple_conv",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", ch),
                                        RAD_INT("width", c.gdp_conv_k), RAD_INT("dilation", 1),
                                        RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(w)),
                          { in }, { out });
            };
            gb.op_qconv = decl_conv_op(gdp_q_dim, gb.q_conv, m.gdp_q_raw, m.gdp_q);
            gb.op_kconv = decl_conv_op(gdp_k_dim, gb.k_conv, m.gdp_k_raw, m.gdp_k);
            gb.op_vconv = decl_conv_op(gdp_v_dim, gb.v_conv, m.gdp_v_raw, m.gdp_v);

            gb.op_rec = rw(b, RAD_OP(b, "gdp_recurrence",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_heads", gdp_h_loc),
                                         RAD_INT("k_dim", c.gdp_k_dim), RAD_INT("v_dim", c.gdp_v_dim),
                                         RAD_INT("num_householder", c.gdp_nh),
                                         RAD_INT("seqs", g.max_seqs),
                                         RAD_INT("has_lower_bound", c.gdp_has_lb ? 1 : 0),
                                         RAD_F64("lower_bound", c.gdp_lb),
                                         RAD_STR("dtype", "bf16"),
                                         RAD_STR("state_form",
                                                 g.max_spec > 0 ? "anchor" : "per_candidate")),
                              RAD_WEIGHTS(gb.a_log, gb.dt_bias)),
                           { m.gdp_q, m.gdp_k, m.gdp_v, m.gdp_a, m.gdp_b }, { m.gdp_o });

            gb.op_onorm = rw(b, RAD_OP(b, "gdp_rmsnorm_gated",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_heads", gdp_h_loc),
                                           RAD_INT("head_dim", c.gdp_v_dim),
                                           RAD_F64("eps", c.norm_eps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(gb.o_norm)),
                             { m.gdp_o, m.gdp_z }, { m.gdp_on });

            gb.op_wo = decl_gemm_bf16(b, T, D, gdp_o_dim, gb.wo, m.gdp_on, m.u_out);
            if (tp_gdp) gb.op_ar = decl_all_reduce_exact(b, g, m.u_out);
        } else {
            /* DSA Sparse MQA + Lightning Indexer */
            DsaBlock& db = blk.dsa;
            db.kv_layer = dsa_layer_i++;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, db.kv_layer, m.kv_dsa_kv));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, db.kv_layer, m.kv_dsa_idx));

            const int64_t qd = dsa_h_loc * c.head_dim;
            const int dsa_sh_r = tp_dsa ? RAD_SHARD_ROW : RAD_SHARD_NONE;
            const int dsa_sh_c = tp_dsa ? RAD_SHARD_COL : RAD_SHARD_NONE;
            auto mw_bf16 = [&](const char* rname, const char* ckpt_sfx,
                               std::initializer_list<int64_t> sh,
                               int shard = RAD_SHARD_NONE) -> rad_weight {
                const char* rn = nm.f("blk.%d.%s", bi, rname);
                if (map_copy(b, rn, nm.ckpt("layers.%d.attention.%s", mi, ckpt_sfx)) < 0) return 0;
                return decl_w(b, rn, RAD_BF16, sh, RAD_ACCESS_PER_TOKEN, shard, wg);
            };
            auto mw_f32 = [&](const char* rname, const char* ckpt_sfx,
                              std::initializer_list<int64_t> sh) -> rad_weight {
                const char* rn = nm.f("blk.%d.%s", bi, rname);
                if (map_copy(b, rn, nm.ckpt("layers.%d.attention.%s", mi, ckpt_sfx)) < 0) return 0;
                return decl_w(b, rn, RAD_F32, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            };

            db.wq = mw_bf16("dsa_wq.weight", "wq.weight", { qd, D }, dsa_sh_r);
            db.wk = mw_bf16("dsa_wk.weight", "wk.weight", { c.head_dim, D });
            db.wv = mw_bf16("dsa_wv.weight", "wv.weight", { c.head_dim, D });
            db.wo = mw_bf16("dsa_wo.weight", "wo.weight", { D, qd }, dsa_sh_c);

            db.q_in_norm_w = mw_f32("dsa_idx_qnorm.weight", "indexer.q_input_norm.weight", { D });
            db.q_in_norm_b = mw_f32("dsa_idx_qnorm.bias", "indexer.q_input_norm.bias", { D });
            db.idx_wqb     = mw_bf16("dsa_idx_wqb.weight", "indexer.wq_b.weight",
                                     { c.dsa_n_heads * c.dsa_head_dim, D });
            db.idx_wk      = mw_bf16("dsa_idx_wk.weight", "indexer.wk.weight",
                                     { c.dsa_head_dim, D });
            db.idx_knorm_w = mw_f32("dsa_idx_knorm.weight", "indexer.k_norm.weight", { c.dsa_head_dim });
            db.idx_knorm_b = mw_f32("dsa_idx_knorm.bias", "indexer.k_norm.bias", { c.dsa_head_dim });
            db.idx_weights = mw_bf16("dsa_idx_weights.weight", "indexer.weights_proj.weight",
                                     { c.dsa_n_heads, D });
            if (!db.wq || !db.wk || !db.wv || !db.wo || !db.q_in_norm_w || !db.q_in_norm_b ||
                !db.idx_wqb || !db.idx_wk || !db.idx_knorm_w || !db.idx_knorm_b || !db.idx_weights)
                return RAD_E_INVAL;

            db.op_wq = decl_gemm_bf16(b, T, qd, D, db.wq, m.h_attn, m.dsa_q);
            db.op_wk = decl_gemm_bf16(b, T, c.head_dim, D, db.wk, m.h_attn, m.dsa_k);
            db.op_wv = decl_gemm_bf16(b, T, c.head_dim, D, db.wv, m.h_attn, m.dsa_v);
            db.op_kv_store = rw(b, RAD_OP(b, "kv_store",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", c.head_dim),
                                              RAD_INT("n_head_kv", 1),
                                              RAD_INT("block_size", m.kv_block_size),
                                              RAD_STR("kv_dtype", kv_dt_name)),
                                   RAD_NOWEIGHTS),
                                { m.dsa_k, m.dsa_v }, {});

            db.op_q_in_norm = rw(b, RAD_OP(b, "layernorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                               RAD_F64("eps", c.dsa_norm_eps),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(db.q_in_norm_w, db.q_in_norm_b)),
                                 { m.h_attn }, { m.dsa_qin });
            db.op_idx_wqb = decl_gemm_bf16(b, T, c.dsa_n_heads * c.dsa_head_dim, D, db.idx_wqb,
                                           m.dsa_qin, m.dsa_iq_raw);
            db.op_idx_qq = rw(b, RAD_OP(b, "quant_fp8_pow2",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T * c.dsa_n_heads),
                                            RAD_INT("n", c.dsa_head_dim), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                              { m.dsa_iq_raw }, { m.dsa_iq_q, m.dsa_iq_s });

            db.op_idx_wk = decl_gemm_bf16(b, T, c.dsa_head_dim, D, db.idx_wk, m.h_attn, m.dsa_ik_raw);
            db.op_idx_knorm = rw(b, RAD_OP(b, "layernorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.dsa_head_dim),
                                               RAD_F64("eps", c.dsa_norm_eps),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(db.idx_knorm_w, db.idx_knorm_b)),
                                 { m.dsa_ik_raw }, { m.dsa_ik });
            db.op_idx_kq = rw(b, RAD_OP(b, "quant_fp8_pow2",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.dsa_head_dim),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                              { m.dsa_ik }, { m.dsa_ik_q, m.dsa_ik_s });
            db.op_idx_store = rw(b, RAD_OP(b, "dsa_index_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.dsa_head_dim),
                                               RAD_INT("block_size", m.kv_block_size)),
                                    RAD_NOWEIGHTS),
                                 { m.dsa_ik_q, m.dsa_ik_s }, {});
            db.op_idx_gate = rw(b, RAD_OP(b, "gemm_nt_f32",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", c.dsa_n_heads),
                                              RAD_INT("K", D), RAD_STR("dtype", "bf16"),
                                              RAD_STR("w_dtype", "bf16")),
                                   RAD_WEIGHTS(db.idx_weights)),
                                { m.h_attn }, { m.dsa_igate });
            db.op_score = rw(b, RAD_OP(b, "dsa_token_score",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.dsa_head_dim),
                                           RAD_INT("heads", c.dsa_n_heads), RAD_INT("window", 0),
                                           RAD_INT("block_size", m.kv_block_size),
                                           RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "fp8_e4m3")),
                                RAD_NOWEIGHTS),
                             { m.dsa_iq_q, m.dsa_iq_s, m.dsa_igate }, { m.dsa_scores });
            db.op_select = rw(b, RAD_OP(b, "dsa_token_select",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("topk", c.dsa_topk),
                                            RAD_INT("window", 0),
                                            RAD_INT("block_size", m.kv_block_size),
                                            RAD_INT("seqs", g.max_seqs)),
                                 RAD_NOWEIGHTS),
                              { m.dsa_scores }, { m.dsa_slots, m.dsa_len });
            db.op_attn = rw(b, RAD_OP(b, "sparse_mqa_attn",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_head", dsa_h_loc),
                                          RAD_INT("head_dim", c.head_dim),
                                          RAD_INT("max_sel", c.dsa_topk),
                                          RAD_INT("block_size", m.kv_block_size),
                                          RAD_F64("scale", 1.0 / std::sqrt((double)c.head_dim)),
                                          RAD_STR("dtype", "bf16"),
                                          RAD_STR("kv_dtype", kv_dt_name)),
                               RAD_NOWEIGHTS),
                            { m.dsa_q, m.dsa_slots, m.dsa_len }, { m.dsa_o });
            db.op_wo = decl_gemm_bf16(b, T, D, qd, db.wo, m.dsa_o, m.u_out);
            if (tp_dsa) db.op_ar = decl_all_reduce_exact(b, g, m.u_out);
        }

        /* ---- FFN: Dense or Shortcut Latent MoE ---- */
        if (blk.spec.ffn == FFN_DENSE) {
            const int fi = blk.spec.ffn_ckpt_idx;
            RAD_ARCH_TRY(decl_wide_conn(
                b, nm, c, T, bi, nm.f("blk.%d.ffn_conn", bi),
                nm.f("layers.%d.ffn_connection", fi),
                nm.f("layers.%d.ffn_norm.weight", fi),
                m.r_buf, m.h_ffn, m.u_out, &blk.ffn_conn, wg));

            DenseFfnBlock& df = blk.dense;
            const char* w1_nm = nm.f("blk.%d.dff_w1.weight", bi);
            const char* w2_nm = nm.f("blk.%d.dff_w2.weight", bi);
            RAD_ARCH_TRY(map_copy(b, w1_nm, nm.ckpt("layers.%d.ffn.ffn.w1.weight", fi)));
            RAD_ARCH_TRY(map_copy(b, w2_nm, nm.ckpt("layers.%d.ffn.ffn.w2.weight", fi)));
            df.w1 = decl_w(b, w1_nm, RAD_BF16, { dff_loc, D }, RAD_ACCESS_PER_TOKEN,
                           tp_dense ? RAD_SHARD_ROW : RAD_SHARD_NONE, wg);
            df.w2 = decl_w(b, w2_nm, RAD_BF16, { D, dff_loc }, RAD_ACCESS_PER_TOKEN,
                           tp_dense ? RAD_SHARD_COL : RAD_SHARD_NONE, wg);
            if (!df.w1 || !df.w2) return RAD_E_INVAL;
            df.op_w1 = decl_gemm_bf16(b, T, dff_loc, D, df.w1, m.h_ffn, m.dff_mid);
            df.op_act = rw(b, RAD_OP(b, "clamped_relu2",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", dff_loc),
                                         RAD_F64("clamp_scale", c.clamp_scale),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                           { m.dff_mid }, { m.dff_act });
            df.op_w2 = decl_gemm_bf16(b, T, D, dff_loc, df.w2, m.dff_act, m.u_out);
            if (tp_dense) df.op_ar = decl_all_reduce_exact(b, g, m.u_out);
        } else if (blk.spec.ffn == FFN_MOE) {
            const int fi = blk.spec.ffn_ckpt_idx; /* == mi */
            RAD_ARCH_TRY(decl_wide_conn(
                b, nm, c, T, bi, nm.f("blk.%d.ffn_conn", bi),
                nm.f("layers.%d.ffn_connection", fi),
                nm.f("layers.%d.ffn_norm.weight", fi),
                m.r_buf, m.h_ffn, m.u_out, &blk.ffn_conn, wg));

            MoeBlock& mb = blk.moe;
            const int64_t DL = c.expert_latent_dim;
            const int64_t DE = c.expert_hidden_dim;
            const int64_t S = T * c.top_k;

            /* Router */
            const char* gate_nm = nm.f("blk.%d.moe_gate.weight", bi);
            const char* bias_nm = nm.f("blk.%d.moe_router_biases", bi);
            RAD_ARCH_TRY(map_copy(b, gate_nm, nm.ckpt("layers.%d.gate.weight", fi)));
            RAD_ARCH_TRY(map_copy(b, bias_nm, nm.ckpt("layers.%d.router_biases", fi)));
            mb.w_gate = decl_w(b, gate_nm, RAD_BF16, { c.n_expert_all, D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            mb.w_bias = decl_w(b, bias_nm, RAD_F32, { c.n_expert_all }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            mb.op_gate = rw(b, RAD_OP(b, "gemm_nt_f32",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", c.n_expert_all),
                                           RAD_INT("K", D), RAD_STR("dtype", "bf16"),
                                           RAD_STR("w_dtype", "bf16")),
                                RAD_WEIGHTS(mb.w_gate)),
                            { m.h_sc }, { m.moe_logits });
            mb.op_router = rw(b, RAD_OP(b, "router_sigmoid_topk",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_expert", c.n_expert_all),
                                             RAD_INT("top_k", c.top_k), RAD_INT("norm", 1),
                                             RAD_F64("route_scale", c.routed_scale),
                                             RAD_STR("dtype", "f32"),
                                             RAD_INT("bias_space", c.router_bias_space)),
                                  RAD_WEIGHTS(mb.w_bias)),
                              { m.moe_logits }, { m.moe_ids, m.moe_ew });
            mb.op_scatter = rw(b, RAD_OP(b, "moe_scatter",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_expert", m.n_expert_local),
                                              RAD_INT("top_k", c.top_k),
                                              RAD_INT("expert_base", m.expert_base)),
                                   RAD_NOWEIGHTS),
                               { m.moe_ids }, { m.moe_sorted, m.moe_off, m.moe_cnt });

            /* Latent down / norm / up */
            const char* dn_nm = nm.f("blk.%d.moe_lat_down.weight", bi);
            const char* ln_nm = nm.f("blk.%d.moe_lat_norm.weight", bi);
            const char* up_nm = nm.f("blk.%d.moe_lat_up.weight", bi);
            RAD_ARCH_TRY(map_copy(b, dn_nm, nm.ckpt("layers.%d.routed_expert_down_proj.weight", fi)));
            RAD_ARCH_TRY(map_copy(b, ln_nm, nm.ckpt("layers.%d.routed_expert_norm.weight", fi)));
            RAD_ARCH_TRY(map_copy(b, up_nm, nm.ckpt("layers.%d.routed_expert_up_proj.weight", fi)));
            mb.w_down     = decl_w(b, dn_nm, RAD_BF16, { DL, D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            mb.w_lat_norm = decl_w(b, ln_nm, RAD_F32, { DL }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            mb.w_up       = decl_w(b, up_nm, RAD_BF16, { D, DL }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            mb.op_down    = decl_gemm_bf16(b, T, DL, D, mb.w_down, m.h_sc, m.moe_z_in);
            mb.op_q_lat   = rw(b, RAD_OP(b, "quant_act_fp8",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", DL),
                                              RAD_INT("group", 128),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                               { m.moe_z_in }, { m.moe_z_q, m.moe_z_s });

            /* Routed MXFP4 experts (even/odd parity contiguous handle runs) */
            for (int64_t le = 0; le < m.n_expert_local; ++le) {
                const int64_t ge = m.expert_base + le;
                RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.exp.%lld.w1.weight", bi, (long long)ge),
                                      nm.ckpt("layers.%d.experts.%lld.w1.weight", fi, (long long)ge)));
                RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.exp.%lld.w2.weight", bi, (long long)ge),
                                      nm.ckpt("layers.%d.experts.%lld.w2.weight", fi, (long long)ge)));
            }
            mb.n_even = (m.n_expert_local + 1) / 2;
            mb.n_odd  = m.n_expert_local / 2;

            auto decl_exp_run = [&](const char* proj, int slot, int64_t N, int64_t K,
                                    rad_weight* we, rad_weight* se, rad_weight* wo, rad_weight* so) -> int {
                for (int q = 0; q < 2; ++q) {
                    for (int64_t le = q; le < m.n_expert_local; le += 2) {
                        const int64_t ge = m.expert_base + le;
                        const char* wn = nm.f("blk.%d.exp.%lld.%s.weight", bi, (long long)ge, proj);
                        rad_weight h = decl_view(b, wn, nullptr, "codes", RAD_FP4E2M1,
                                                 { N, K }, RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE,
                                                 grp_expert_slot(bi, (int)le, slot));
                        if (!h) return RAD_E_INVAL;
                        if (le == 0) *we = h;
                        if (le == 1) *wo = h;
                    }
                    for (int64_t le = q; le < m.n_expert_local; le += 2) {
                        const int64_t ge = m.expert_base + le;
                        const char* wn = nm.f("blk.%d.exp.%lld.%s.weight", bi, (long long)ge, proj);
                        const char* sn = nm.f("blk.%d.exp.%lld.%s.scale", bi, (long long)ge, proj);
                        rad_weight h = decl_view(b, sn, wn, "scale", RAD_E8M0,
                                                 { N, K / 32 }, RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE,
                                                 grp_expert_slot(bi, (int)le, slot));
                        if (!h) return RAD_E_INVAL;
                        if (le == 0) *se = h;
                        if (le == 1) *so = h;
                    }
                }
                return RAD_OK;
            };
            RAD_ARCH_TRY(decl_exp_run("w1", 0, DE, DL, &mb.w1_e, &mb.s1_e, &mb.w1_o, &mb.s1_o));
            RAD_ARCH_TRY(decl_exp_run("w2", 1, DL, DE, &mb.w2_e, &mb.s2_e, &mb.w2_o, &mb.s2_o));

            std::vector<rad_weight> tab1, tab2;
            auto append_tab = [&](std::vector<rad_weight>& tab, rad_weight we, rad_weight se,
                                  rad_weight wo, rad_weight so) {
                for (int64_t i = 0; i < mb.n_even; ++i) tab.push_back((rad_weight)(we + i));
                for (int64_t i = 0; i < mb.n_even; ++i) tab.push_back((rad_weight)(se + i));
                for (int64_t i = 0; i < mb.n_odd;  ++i) tab.push_back((rad_weight)(wo + i));
                for (int64_t i = 0; i < mb.n_odd;  ++i) tab.push_back((rad_weight)(so + i));
            };
            append_tab(tab1, mb.w1_e, mb.s1_e, mb.w1_o, mb.s1_o);
            append_tab(tab2, mb.w2_e, mb.s2_e, mb.w2_o, mb.s2_o);

            const RadParam p1[] = {
                RAD_RANGE("M", 1, T), RAD_INT("N", DE), RAD_INT("K", DL),
                RAD_INT("n_expert", m.n_expert_local), RAD_INT("top_k", c.top_k),
                RAD_INT("group", 128), RAD_STR("a_order", "token"),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("N_odd", DE), RAD_INT("K_odd", DL),
                RAD_INT("parts", 1),
            };
            mb.op_w1 = rw(b, rad_decl_op(b, "moe_gemm_q", p1, 11, tab1.data(), (int)tab1.size()),
                          { m.moe_z_q, m.moe_z_s, m.moe_sorted, m.moe_off }, { m.moe_e1 });

            mb.op_exp_act = rw(b, RAD_OP(b, "clamped_relu2",
                                   RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", DE),
                                              RAD_F64("clamp_scale", c.clamp_scale),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                               { m.moe_e1 }, { m.moe_ea });
            mb.op_q_exp = rw(b, RAD_OP(b, "quant_act_fp8",
                                 RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", DE),
                                            RAD_INT("group", 128),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                             { m.moe_ea }, { m.moe_ea_q, m.moe_ea_s });

            const RadParam p2[] = {
                RAD_RANGE("M", 1, T), RAD_INT("N", DL), RAD_INT("K", DE),
                RAD_INT("n_expert", m.n_expert_local), RAD_INT("top_k", c.top_k),
                RAD_INT("group", 128), RAD_STR("a_order", "sorted"),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("N_odd", DL), RAD_INT("K_odd", DE),
                RAD_INT("parts", 1),
            };
            mb.op_w2 = rw(b, rad_decl_op(b, "moe_gemm_q", p2, 11, tab2.data(), (int)tab2.size()),
                          { m.moe_ea_q, m.moe_ea_s, m.moe_sorted, m.moe_off }, { m.moe_e2 });

            mb.op_gather = rw(b, RAD_OP(b, "moe_gather",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", DL),
                                             RAD_INT("top_k", c.top_k), RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                              { m.moe_e2, m.moe_ew, m.moe_sorted }, { m.moe_z_out });
            if (g.world > 1)
                mb.op_lat_ar = decl_all_reduce_exact(b, g, m.moe_z_out, DL, T, g.dtype);
            mb.op_lat_norm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", DL),
                                               RAD_F64("eps", c.norm_eps), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(mb.w_lat_norm)),
                                { m.moe_z_out }, { m.moe_z_norm });
            mb.op_up = decl_gemm_bf16(b, T, D, DL, mb.w_up, m.moe_z_norm, m.u_out);

            /* Shared expert (reads post-mixer h_ffn) */
            if (c.num_shared_experts > 0) {
                const char* sw1 = nm.f("blk.%d.moe_sh_w1.weight", bi);
                const char* sw2 = nm.f("blk.%d.moe_sh_w2.weight", bi);
                RAD_ARCH_TRY(map_copy(b, sw1, nm.ckpt("layers.%d.shared_experts.w1.weight", fi)));
                RAD_ARCH_TRY(map_copy(b, sw2, nm.ckpt("layers.%d.shared_experts.w2.weight", fi)));
                mb.sh_w1 = decl_w(b, sw1, RAD_BF16, { sh_loc, D }, RAD_ACCESS_PER_TOKEN,
                                  tp_shared ? RAD_SHARD_ROW : RAD_SHARD_NONE, wg);
                mb.sh_w2 = decl_w(b, sw2, RAD_BF16, { D, sh_loc }, RAD_ACCESS_PER_TOKEN,
                                  tp_shared ? RAD_SHARD_COL : RAD_SHARD_NONE, wg);
                mb.op_sh_w1 = decl_gemm_bf16(b, T, sh_loc, D, mb.sh_w1, m.h_ffn, m.moe_sh1);
                mb.op_sh_act = rw(b, RAD_OP(b, "clamped_relu2",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", sh_loc),
                                                 RAD_F64("clamp_scale", c.clamp_scale),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                                  { m.moe_sh1 }, { m.moe_sha });
                mb.op_sh_w2 = decl_gemm_bf16(b, T, D, sh_loc, mb.sh_w2, m.moe_sha, m.moe_sh_out);
                if (tp_shared) mb.op_sh_ar = decl_all_reduce_exact(b, g, m.moe_sh_out);
                mb.op_add_sh = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                                  { m.u_out, m.moe_sh_out }, { m.u_out });
            }
        }
    }

    /* ---- Final wide residual collapse + output logits (FP32) ---- */
    m.op_final_read = rw(b, RAD_OP(b, "wide_res_read_rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                       RAD_INT("streams", c.num_residuals),
                                       RAD_F64("eps", c.norm_eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(m.w_out_read, m.w_out_norm)),
                         { m.r_buf }, { m.h_final });
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", D),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
                     { m.h_final }, { m.h_out });
    m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", D),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(m.w_lm_head)),
                     { m.h_out }, { m.logits });

    /* ---- Optional native sequential MTP drafter (MistralLarge5MTP) ---- */
    if (want_mtp) {
        MtpHead& mtp = m.mtp;
        Names& mnm = mtp.nm;
        mtp.shortcut_moe = c.mtp_shortcut_moe;
        mtp.layer_grp = (int)std::max<int64_t>(meta->n_layers, (int64_t)c.blocks.size());
        const RadWeightGroup wg_mtp = grp_layer(mtp.layer_grp);

        mtp.x      = decl_b(b, mnm.f("x"), RAD_BF16, { T, D });
        mtp.hidden = decl_b(b, mnm.f("hidden"), RAD_BF16, { T, D }, RAD_BUF_PERSIST);
        mtp.emb    = decl_b(b, mnm.f("embedding"), RAD_BF16, { T, D });
        mtp.cat    = decl_b(b, mnm.f("concat"), RAD_BF16, { T, 2 * D });
        mtp.out    = decl_b(b, mnm.f("final"), RAD_BF16, { T, D });
        if (mtp.shortcut_moe) mtp.sc_in = decl_b(b, mnm.f("sc_in"), RAD_BF16, { T, D });
        if (!mtp.x || !mtp.hidden || !mtp.emb || !mtp.cat || !mtp.out ||
            (mtp.shortcut_moe && !mtp.sc_in))
            return RAD_E_INVAL;

        auto mtp_gain = [&](const char* rn, const char* src) -> rad_weight {
            const char* name = mnm.f("%s", rn);
            if (map_copy(b, name, nm.ckpt("%s", src)) < 0) return 0;
            return decl_w(b, name, RAD_F32, { D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg_mtp);
        };
        mtp.w_enorm     = mtp_gain("enorm.weight", "mtp_norm_e.weight");
        mtp.w_hnorm     = mtp_gain("hnorm.weight", "mtp_norm_h.weight");
        mtp.w_attn_norm = mtp_gain("blk.0.attn_norm.weight", "mtp_layers.0.attention_norm.weight");
        mtp.w_ffn_norm  = mtp_gain("blk.0.ffn_norm.weight", "mtp_layers.0.ffn_norm.weight");
        if (mtp.shortcut_moe)
            mtp.w_sc_norm = mtp_gain("blk.0.sc_moe.pre_norm.weight",
                                     "mtp_layers.0.shortcut_moe_pre_norm.weight");
        mtp.w_out_norm  = mtp_gain("output_norm.weight", "mtp_norm.weight");
        /* eh_proj.weight was already mapped above for the backing-container probe. */
        mtp.w_eh = decl_w(b, mnm.f("eh_proj.weight"), RAD_BF16, { D, 2 * D },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg_mtp);
        if (!mtp.w_enorm || !mtp.w_hnorm || !mtp.w_attn_norm || !mtp.w_ffn_norm ||
            (mtp.shortcut_moe && !mtp.w_sc_norm) || !mtp.w_out_norm || !mtp.w_eh)
            return RAD_E_INVAL;

        mtp.op_prev = rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                         { m.h_final }, { mtp.hidden });
        mtp.op_emb = rw(b, RAD_OP(b, "embed_lookup",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", D),
                                      RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                      RAD_INT("vocab_offset", g.vocab_off)),
                           RAD_WEIGHTS(m.w_emb)),
                        {}, { mtp.emb });
        if (g.world > 1) mtp.op_emb_ar = decl_all_reduce_exact(b, g, mtp.emb);
        if (want_vision) {
            mtp.op_mm_scatter = rw(b, RAD_OP(b, "scatter_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                                  { m.mm_rows, mtp.emb }, { mtp.emb });
            if (!mtp.op_mm_scatter) return RAD_E_INVAL;
        }
        auto mtp_rms = [&](rad_weight gw, rad_buf in, rad_buf out) -> rad_op {
            return rw(b, RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                    RAD_F64("eps", c.norm_eps), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(gw)),
                      { in }, { out });
        };
        mtp.op_enorm     = mtp_rms(mtp.w_enorm, mtp.emb, mtp.cat);
        mtp.op_hnorm     = mtp_rms(mtp.w_hnorm, mtp.hidden, mtp.cat);
        mtp.op_eh        = decl_gemm_bf16(b, T, D, 2 * D, mtp.w_eh, mtp.cat, mtp.x);
        mtp.op_attn_norm = mtp_rms(mtp.w_attn_norm, mtp.x, m.h_attn);

        /* MTP DSA Sparse MQA + Lightning Indexer (shares kv_dsa / kv_dsa_idx at kv_layer = dsa_layer_i) */
        {
            DsaBlock& db = mtp.dsa;
            db.kv_layer = dsa_layer_i++;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, db.kv_layer, m.kv_dsa_kv));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, db.kv_layer, m.kv_dsa_idx));

            const int64_t qd = dsa_h_loc * c.head_dim;
            const int dsa_sh_r = tp_dsa ? RAD_SHARD_ROW : RAD_SHARD_NONE;
            const int dsa_sh_c = tp_dsa ? RAD_SHARD_COL : RAD_SHARD_NONE;
            auto mw_bf16 = [&](const char* rname, const char* ckpt_sfx,
                               std::initializer_list<int64_t> sh,
                               int shard = RAD_SHARD_NONE) -> rad_weight {
                const char* rn = mnm.f("blk.0.%s", rname);
                if (map_copy(b, rn, nm.ckpt("mtp_layers.0.attention.%s", ckpt_sfx)) < 0) return 0;
                return decl_w(b, rn, RAD_BF16, sh, RAD_ACCESS_PER_TOKEN, shard, wg_mtp);
            };
            auto mw_f32 = [&](const char* rname, const char* ckpt_sfx,
                              std::initializer_list<int64_t> sh) -> rad_weight {
                const char* rn = mnm.f("blk.0.%s", rname);
                if (map_copy(b, rn, nm.ckpt("mtp_layers.0.attention.%s", ckpt_sfx)) < 0) return 0;
                return decl_w(b, rn, RAD_F32, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg_mtp);
            };

            db.wq = mw_bf16("dsa_wq.weight", "wq.weight", { qd, D }, dsa_sh_r);
            db.wk = mw_bf16("dsa_wk.weight", "wk.weight", { c.head_dim, D });
            db.wv = mw_bf16("dsa_wv.weight", "wv.weight", { c.head_dim, D });
            db.wo = mw_bf16("dsa_wo.weight", "wo.weight", { D, qd }, dsa_sh_c);

            db.q_in_norm_w = mw_f32("dsa_idx_qnorm.weight", "indexer.q_input_norm.weight", { D });
            db.q_in_norm_b = mw_f32("dsa_idx_qnorm.bias", "indexer.q_input_norm.bias", { D });
            db.idx_wqb     = mw_bf16("dsa_idx_wqb.weight", "indexer.wq_b.weight",
                                     { c.mtp_dsa_n_heads * c.mtp_dsa_head_dim, D });
            db.idx_wk      = mw_bf16("dsa_idx_wk.weight", "indexer.wk.weight",
                                     { c.mtp_dsa_head_dim, D });
            db.idx_knorm_w = mw_f32("dsa_idx_knorm.weight", "indexer.k_norm.weight", { c.mtp_dsa_head_dim });
            db.idx_knorm_b = mw_f32("dsa_idx_knorm.bias", "indexer.k_norm.bias", { c.mtp_dsa_head_dim });
            db.idx_weights = mw_bf16("dsa_idx_weights.weight", "indexer.weights_proj.weight",
                                     { c.mtp_dsa_n_heads, D });
            if (!db.wq || !db.wk || !db.wv || !db.wo || !db.q_in_norm_w || !db.q_in_norm_b ||
                !db.idx_wqb || !db.idx_wk || !db.idx_knorm_w || !db.idx_knorm_b || !db.idx_weights)
                return RAD_E_INVAL;

            db.op_wq = decl_gemm_bf16(b, T, qd, D, db.wq, m.h_attn, m.dsa_q);
            db.op_wk = decl_gemm_bf16(b, T, c.head_dim, D, db.wk, m.h_attn, m.dsa_k);
            db.op_wv = decl_gemm_bf16(b, T, c.head_dim, D, db.wv, m.h_attn, m.dsa_v);
            db.op_kv_store = rw(b, RAD_OP(b, "kv_store",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", c.head_dim),
                                              RAD_INT("n_head_kv", 1),
                                              RAD_INT("block_size", m.kv_block_size),
                                              RAD_STR("kv_dtype", kv_dt_name)),
                                   RAD_NOWEIGHTS),
                                { m.dsa_k, m.dsa_v }, {});
            db.op_q_in_norm = rw(b, RAD_OP(b, "layernorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                               RAD_F64("eps", c.mtp_dsa_norm_eps),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(db.q_in_norm_w, db.q_in_norm_b)),
                                 { m.h_attn }, { m.dsa_qin });
            db.op_idx_wqb = decl_gemm_bf16(b, T, c.mtp_dsa_n_heads * c.mtp_dsa_head_dim, D,
                                           db.idx_wqb, m.dsa_qin, m.dsa_iq_raw);
            db.op_idx_qq = rw(b, RAD_OP(b, "quant_fp8_pow2",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T * c.mtp_dsa_n_heads),
                                            RAD_INT("n", c.mtp_dsa_head_dim), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                              { m.dsa_iq_raw }, { m.dsa_iq_q, m.dsa_iq_s });
            db.op_idx_wk = decl_gemm_bf16(b, T, c.mtp_dsa_head_dim, D, db.idx_wk, m.h_attn, m.dsa_ik_raw);
            db.op_idx_knorm = rw(b, RAD_OP(b, "layernorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.mtp_dsa_head_dim),
                                               RAD_F64("eps", c.mtp_dsa_norm_eps),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(db.idx_knorm_w, db.idx_knorm_b)),
                                 { m.dsa_ik_raw }, { m.dsa_ik });
            db.op_idx_kq = rw(b, RAD_OP(b, "quant_fp8_pow2",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.mtp_dsa_head_dim),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                              { m.dsa_ik }, { m.dsa_ik_q, m.dsa_ik_s });
            db.op_idx_store = rw(b, RAD_OP(b, "dsa_index_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.mtp_dsa_head_dim),
                                               RAD_INT("block_size", m.kv_block_size)),
                                    RAD_NOWEIGHTS),
                                 { m.dsa_ik_q, m.dsa_ik_s }, {});
            db.op_idx_gate = rw(b, RAD_OP(b, "gemm_nt_f32",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", c.mtp_dsa_n_heads),
                                              RAD_INT("K", D), RAD_STR("dtype", "bf16"),
                                              RAD_STR("w_dtype", "bf16")),
                                   RAD_WEIGHTS(db.idx_weights)),
                                { m.h_attn }, { m.dsa_igate });
            db.op_score = rw(b, RAD_OP(b, "dsa_token_score",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", c.mtp_dsa_head_dim),
                                           RAD_INT("heads", c.mtp_dsa_n_heads), RAD_INT("window", 0),
                                           RAD_INT("block_size", m.kv_block_size),
                                           RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "fp8_e4m3")),
                                RAD_NOWEIGHTS),
                             { m.dsa_iq_q, m.dsa_iq_s, m.dsa_igate }, { m.dsa_scores });
            db.op_select = rw(b, RAD_OP(b, "dsa_token_select",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("topk", c.mtp_dsa_topk),
                                            RAD_INT("window", 0),
                                            RAD_INT("block_size", m.kv_block_size),
                                            RAD_INT("seqs", g.max_seqs)),
                                 RAD_NOWEIGHTS),
                              { m.dsa_scores }, { m.dsa_slots, m.dsa_len });
            db.op_attn = rw(b, RAD_OP(b, "sparse_mqa_attn",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_head", dsa_h_loc),
                                          RAD_INT("head_dim", c.head_dim),
                                          RAD_INT("max_sel", c.mtp_dsa_topk),
                                          RAD_INT("block_size", m.kv_block_size),
                                          RAD_F64("scale", 1.0 / std::sqrt((double)c.head_dim)),
                                          RAD_STR("dtype", "bf16"),
                                          RAD_STR("kv_dtype", kv_dt_name)),
                               RAD_NOWEIGHTS),
                            { m.dsa_q, m.dsa_slots, m.dsa_len }, { m.dsa_o });
            db.op_wo = decl_gemm_bf16(b, T, D, qd, db.wo, m.dsa_o, m.u_out);
            if (tp_dsa) db.op_ar = decl_all_reduce_exact(b, g, m.u_out);
        }

        if (mtp.shortcut_moe) {
            mtp.op_sc_gather = rw(b, RAD_OP(b, "gather_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", D),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                                  { mtp.x }, { mtp.sc_in });
            mtp.op_sc_copy = cast_op(b, T, D, "bf16", "bf16", mtp.x, mtp.sc_in);
        }
        mtp.op_attn_add = rw(b, RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                             { mtp.x, m.u_out }, { mtp.x });
        mtp.op_sel_gather = rw(b, RAD_OP(b, "gather_rows",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", D),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                               { mtp.x }, { mtp.hidden });
        mtp.op_sel_back = cast_op(b, T, D, "bf16", "bf16", mtp.hidden, mtp.x);
        mtp.op_ffn_norm = mtp_rms(mtp.w_ffn_norm, mtp.x, m.h_ffn);
        if (mtp.shortcut_moe) mtp.op_sc_norm = mtp_rms(mtp.w_sc_norm, mtp.sc_in, m.h_sc);

        /* MTP MoE (same latent MXFP4 routed experts + shared expert; routed reads h_sc if shortcut_moe else h_ffn) */
        {
            MoeBlock& mb = mtp.moe;
            const int64_t DL = c.expert_latent_dim;
            const int64_t DE = c.expert_hidden_dim;
            const int64_t S = T * c.top_k;
            const rad_buf routed_in = mtp.shortcut_moe ? m.h_sc : m.h_ffn;

            const char* gate_nm = mnm.f("blk.0.moe_gate.weight");
            const char* bias_nm = mnm.f("blk.0.moe_router_biases");
            RAD_ARCH_TRY(map_copy(b, gate_nm, nm.ckpt("mtp_layers.0.gate.weight")));
            RAD_ARCH_TRY(map_copy(b, bias_nm, nm.ckpt("mtp_layers.0.router_biases")));
            mb.w_gate = decl_w(b, gate_nm, RAD_BF16, { c.n_expert_all, D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg_mtp);
            mb.w_bias = decl_w(b, bias_nm, RAD_F32, { c.n_expert_all }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg_mtp);
            mb.op_gate = rw(b, RAD_OP(b, "gemm_nt_f32",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", c.n_expert_all),
                                           RAD_INT("K", D), RAD_STR("dtype", "bf16"),
                                           RAD_STR("w_dtype", "bf16")),
                                RAD_WEIGHTS(mb.w_gate)),
                            { routed_in }, { m.moe_logits });
            mb.op_router = rw(b, RAD_OP(b, "router_sigmoid_topk",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_expert", c.n_expert_all),
                                             RAD_INT("top_k", c.top_k), RAD_INT("norm", 1),
                                             RAD_F64("route_scale", c.routed_scale),
                                             RAD_STR("dtype", "f32"),
                                             RAD_INT("bias_space", c.router_bias_space)),
                                  RAD_WEIGHTS(mb.w_bias)),
                              { m.moe_logits }, { m.moe_ids, m.moe_ew });
            mb.op_scatter = rw(b, RAD_OP(b, "moe_scatter",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_expert", m.n_expert_local),
                                              RAD_INT("top_k", c.top_k),
                                              RAD_INT("expert_base", m.expert_base)),
                                   RAD_NOWEIGHTS),
                               { m.moe_ids }, { m.moe_sorted, m.moe_off, m.moe_cnt });

            const char* dn_nm = mnm.f("blk.0.moe_lat_down.weight");
            const char* ln_nm = mnm.f("blk.0.moe_lat_norm.weight");
            const char* up_nm = mnm.f("blk.0.moe_lat_up.weight");
            RAD_ARCH_TRY(map_copy(b, dn_nm, nm.ckpt("mtp_layers.0.routed_expert_down_proj.weight")));
            RAD_ARCH_TRY(map_copy(b, ln_nm, nm.ckpt("mtp_layers.0.routed_expert_norm.weight")));
            RAD_ARCH_TRY(map_copy(b, up_nm, nm.ckpt("mtp_layers.0.routed_expert_up_proj.weight")));
            mb.w_down     = decl_w(b, dn_nm, RAD_BF16, { DL, D }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg_mtp);
            mb.w_lat_norm = decl_w(b, ln_nm, RAD_F32, { DL }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg_mtp);
            mb.w_up       = decl_w(b, up_nm, RAD_BF16, { D, DL }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg_mtp);
            mb.op_down    = decl_gemm_bf16(b, T, DL, D, mb.w_down, routed_in, m.moe_z_in);
            mb.op_q_lat   = rw(b, RAD_OP(b, "quant_act_fp8",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", DL),
                                              RAD_INT("group", 128), RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                               { m.moe_z_in }, { m.moe_z_q, m.moe_z_s });

            for (int64_t le = 0; le < m.n_expert_local; ++le) {
                const int64_t ge = m.expert_base + le;
                RAD_ARCH_TRY(map_copy(b, mnm.f("blk.0.exp.%lld.w1.weight", (long long)ge),
                                      nm.ckpt("mtp_layers.0.experts.%lld.w1.weight", (long long)ge)));
                RAD_ARCH_TRY(map_copy(b, mnm.f("blk.0.exp.%lld.w2.weight", (long long)ge),
                                      nm.ckpt("mtp_layers.0.experts.%lld.w2.weight", (long long)ge)));
            }
            mb.n_even = (m.n_expert_local + 1) / 2;
            mb.n_odd  = m.n_expert_local / 2;

            auto decl_mtp_exp_run = [&](const char* proj, int slot, int64_t N, int64_t K,
                                        rad_weight* we, rad_weight* se, rad_weight* wo, rad_weight* so) -> int {
                for (int q = 0; q < 2; ++q) {
                    for (int64_t le = q; le < m.n_expert_local; le += 2) {
                        const int64_t ge = m.expert_base + le;
                        const char* wn = mnm.f("blk.0.exp.%lld.%s.weight", (long long)ge, proj);
                        rad_weight h = decl_view(b, wn, nullptr, "codes", RAD_FP4E2M1,
                                                 { N, K }, RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE,
                                                 grp_expert_slot(mtp.layer_grp, (int)le, slot));
                        if (!h) return RAD_E_INVAL;
                        if (le == 0) *we = h;
                        if (le == 1) *wo = h;
                    }
                    for (int64_t le = q; le < m.n_expert_local; le += 2) {
                        const int64_t ge = m.expert_base + le;
                        const char* wn = mnm.f("blk.0.exp.%lld.%s.weight", (long long)ge, proj);
                        const char* sn = mnm.f("blk.0.exp.%lld.%s.scale", (long long)ge, proj);
                        rad_weight h = decl_view(b, sn, wn, "scale", RAD_E8M0,
                                                 { N, K / 32 }, RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE,
                                                 grp_expert_slot(mtp.layer_grp, (int)le, slot));
                        if (!h) return RAD_E_INVAL;
                        if (le == 0) *se = h;
                        if (le == 1) *so = h;
                    }
                }
                return RAD_OK;
            };
            RAD_ARCH_TRY(decl_mtp_exp_run("w1", 0, DE, DL, &mb.w1_e, &mb.s1_e, &mb.w1_o, &mb.s1_o));
            RAD_ARCH_TRY(decl_mtp_exp_run("w2", 1, DL, DE, &mb.w2_e, &mb.s2_e, &mb.w2_o, &mb.s2_o));

            std::vector<rad_weight> tab1, tab2;
            auto append_tab = [&](std::vector<rad_weight>& tab, rad_weight we, rad_weight se,
                                  rad_weight wo, rad_weight so) {
                for (int64_t i = 0; i < mb.n_even; ++i) tab.push_back((rad_weight)(we + i));
                for (int64_t i = 0; i < mb.n_even; ++i) tab.push_back((rad_weight)(se + i));
                for (int64_t i = 0; i < mb.n_odd;  ++i) tab.push_back((rad_weight)(wo + i));
                for (int64_t i = 0; i < mb.n_odd;  ++i) tab.push_back((rad_weight)(so + i));
            };
            append_tab(tab1, mb.w1_e, mb.s1_e, mb.w1_o, mb.s1_o);
            append_tab(tab2, mb.w2_e, mb.s2_e, mb.w2_o, mb.s2_o);

            const RadParam p1[] = {
                RAD_RANGE("M", 1, T), RAD_INT("N", DE), RAD_INT("K", DL),
                RAD_INT("n_expert", m.n_expert_local), RAD_INT("top_k", c.top_k),
                RAD_INT("group", 128), RAD_STR("a_order", "token"),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("N_odd", DE), RAD_INT("K_odd", DL),
                RAD_INT("parts", 1),
            };
            mb.op_w1 = rw(b, rad_decl_op(b, "moe_gemm_q", p1, 11, tab1.data(), (int)tab1.size()),
                          { m.moe_z_q, m.moe_z_s, m.moe_sorted, m.moe_off }, { m.moe_e1 });
            mb.op_exp_act = rw(b, RAD_OP(b, "clamped_relu2",
                                   RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", DE),
                                              RAD_F64("clamp_scale", c.clamp_scale),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                               { m.moe_e1 }, { m.moe_ea });
            mb.op_q_exp = rw(b, RAD_OP(b, "quant_act_fp8",
                                 RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", DE),
                                            RAD_INT("group", 128), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                             { m.moe_ea }, { m.moe_ea_q, m.moe_ea_s });
            const RadParam p2[] = {
                RAD_RANGE("M", 1, T), RAD_INT("N", DL), RAD_INT("K", DE),
                RAD_INT("n_expert", m.n_expert_local), RAD_INT("top_k", c.top_k),
                RAD_INT("group", 128), RAD_STR("a_order", "sorted"),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("N_odd", DL), RAD_INT("K_odd", DE),
                RAD_INT("parts", 1),
            };
            mb.op_w2 = rw(b, rad_decl_op(b, "moe_gemm_q", p2, 11, tab2.data(), (int)tab2.size()),
                          { m.moe_ea_q, m.moe_ea_s, m.moe_sorted, m.moe_off }, { m.moe_e2 });
            mb.op_gather = rw(b, RAD_OP(b, "moe_gather",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", DL),
                                             RAD_INT("top_k", c.top_k), RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                              { m.moe_e2, m.moe_ew, m.moe_sorted }, { m.moe_z_out });
            if (g.world > 1)
                mb.op_lat_ar = decl_all_reduce_exact(b, g, m.moe_z_out, DL, T, g.dtype);
            mb.op_lat_norm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", DL),
                                               RAD_F64("eps", c.norm_eps), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(mb.w_lat_norm)),
                                { m.moe_z_out }, { m.moe_z_norm });
            mb.op_up = decl_gemm_bf16(b, T, D, DL, mb.w_up, m.moe_z_norm, m.u_out);

            if (c.num_shared_experts > 0) {
                const char* sw1 = mnm.f("blk.0.moe_sh_w1.weight");
                const char* sw2 = mnm.f("blk.0.moe_sh_w2.weight");
                RAD_ARCH_TRY(map_copy(b, sw1, nm.ckpt("mtp_layers.0.shared_experts.w1.weight")));
                RAD_ARCH_TRY(map_copy(b, sw2, nm.ckpt("mtp_layers.0.shared_experts.w2.weight")));
                mb.sh_w1 = decl_w(b, sw1, RAD_BF16, { sh_loc, D }, RAD_ACCESS_PER_TOKEN,
                                  tp_shared ? RAD_SHARD_ROW : RAD_SHARD_NONE, wg_mtp);
                mb.sh_w2 = decl_w(b, sw2, RAD_BF16, { D, sh_loc }, RAD_ACCESS_PER_TOKEN,
                                  tp_shared ? RAD_SHARD_COL : RAD_SHARD_NONE, wg_mtp);
                mb.op_sh_w1 = decl_gemm_bf16(b, T, sh_loc, D, mb.sh_w1, m.h_ffn, m.moe_sh1);
                mb.op_sh_act = rw(b, RAD_OP(b, "clamped_relu2",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", sh_loc),
                                                 RAD_F64("clamp_scale", c.clamp_scale),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                                  { m.moe_sh1 }, { m.moe_sha });
                mb.op_sh_w2 = decl_gemm_bf16(b, T, D, sh_loc, mb.sh_w2, m.moe_sha, m.moe_sh_out);
                if (tp_shared) mb.op_sh_ar = decl_all_reduce_exact(b, g, m.moe_sh_out);
                mb.op_add_sh = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                                  { m.u_out, m.moe_sh_out }, { m.u_out });
            }
        }

        mtp.op_ffn_add  = rw(b, RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                             { mtp.x, m.u_out }, { mtp.x });
        mtp.op_out_norm = mtp_rms(mtp.w_out_norm, mtp.x, mtp.out);
        mtp.op_out_copy = cast_op(b, T, D, "bf16", "bf16", mtp.out, mtp.hidden);
        mtp.op_head = rw(b, RAD_OP(b, "logits_gemm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                       RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", D),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(m.w_lm_head)),
                         { mtp.hidden }, { m.logits });

        RadDrafterDecl dd{};
        dd.name       = "mtp";
        dd.kind       = RAD_DRAFT_SERIAL;
        dd.depth      = g.max_spec;
        dd.mask_token = -1;
        RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
        m.have_mtp = true;
    }

    /* ---- Optional Pixtral vision encoder + PatchMerger + VL adapter ---- */
    if (want_vision) {
        const int first_vision_group =
            (int)std::max<int64_t>(meta->n_layers, (int64_t)c.blocks.size()) + 1;
        RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, D, first_vision_group,
                                      /*patch_mapped=*/true));
    }

    if (!ctx->shape_probe) g_models[rad_build_slot(ctx)] = std::move(owned);
    return RAD_OK;
}

static void step_moe_rows(RadCtx* ctx, const Model& m, const MoeBlock& mb, int layer_grp,
                          int64_t rows, rad_buf routed_in, rad_buf shared_in) {
    const Config& c = m.c;
    const int64_t S = rows * c.top_k;
    RAD_ISSUE_N(ctx, mb.op_gate, rows, brows(routed_in, rows), RAD_W(mb.w_gate),
                brows(m.moe_logits, rows));
    RAD_ISSUE_N(ctx, mb.op_router, rows, brows(m.moe_logits, rows), RAD_W(mb.w_bias),
                brows(m.moe_ids, rows), brows(m.moe_ew, rows));
    RAD_ISSUE_N(ctx, mb.op_scatter, rows, brows(m.moe_ids, rows), brows(m.moe_sorted, S),
                brows(m.moe_off, m.n_expert_local + 1), brows(m.moe_cnt, m.n_expert_local));
    if (m.n_expert_local > 0) {
        RadRouting rr{};
        rr.expert_ids    = (const int32_t*)rad_buf_ptr(ctx, m.moe_ids);
        rr.expert_count  = (const int32_t*)rad_buf_ptr(ctx, m.moe_cnt);
        rr.sorted_tok    = (const int32_t*)rad_buf_ptr(ctx, m.moe_sorted);
        rr.expert_offset = (const int32_t*)rad_buf_ptr(ctx, m.moe_off);
        rr.top_k         = c.top_k;
        rr.n_expert      = m.n_expert_local;
        rad_route_report(ctx, layer_grp, &rr);
    }
    RAD_ISSUE_N(ctx, mb.op_down, rows, brows(routed_in, rows), RAD_W(mb.w_down),
                brows(m.moe_z_in, rows));
    RAD_ISSUE_N(ctx, mb.op_q_lat, rows, brows(m.moe_z_in, rows), brows(m.moe_z_q, rows),
                brows(m.moe_z_s, rows));
    RAD_ISSUE_N(ctx, mb.op_w1, rows, brows(m.moe_z_q, rows), brows(m.moe_z_s, rows),
                RAD_WTAB(mb.w1_e, mb.n_even), RAD_WTAB(mb.s1_e, mb.n_even),
                brows(m.moe_sorted, S), brows(m.moe_off, m.n_expert_local + 1),
                RAD_WTAB(mb.w1_o, mb.n_odd), RAD_WTAB(mb.s1_o, mb.n_odd),
                brows(m.moe_e1, S));
    RAD_ISSUE_N(ctx, mb.op_exp_act, S, brows(m.moe_e1, S), brows(m.moe_ea, S));
    RAD_ISSUE_N(ctx, mb.op_q_exp, S, brows(m.moe_ea, S), brows(m.moe_ea_q, S),
                brows(m.moe_ea_s, S));
    RAD_ISSUE_N(ctx, mb.op_w2, rows, brows(m.moe_ea_q, S), brows(m.moe_ea_s, S),
                RAD_WTAB(mb.w2_e, mb.n_even), RAD_WTAB(mb.s2_e, mb.n_even),
                brows(m.moe_sorted, S), brows(m.moe_off, m.n_expert_local + 1),
                RAD_WTAB(mb.w2_o, mb.n_odd), RAD_WTAB(mb.s2_o, mb.n_odd),
                brows(m.moe_e2, S));
    RAD_ISSUE_N(ctx, mb.op_gather, rows, brows(m.moe_e2, S), brows(m.moe_ew, rows),
                brows(m.moe_sorted, S), RAD_NONE, RAD_NONE, brows(m.moe_z_out, rows));
    if (mb.op_lat_ar)
        RAD_ISSUE_N(ctx, mb.op_lat_ar, rows * c.expert_latent_dim, brows(m.moe_z_out, rows), RAD_NONE);
    RAD_ISSUE_N(ctx, mb.op_lat_norm, rows, brows(m.moe_z_out, rows), RAD_W(mb.w_lat_norm),
                brows(m.moe_z_norm, rows));
    RAD_ISSUE_N(ctx, mb.op_up, rows, brows(m.moe_z_norm, rows), RAD_W(mb.w_up), brows(m.u_out, rows));

    if (c.num_shared_experts > 0) {
        RAD_ISSUE_N(ctx, mb.op_sh_w1, rows, brows(shared_in, rows), RAD_W(mb.sh_w1),
                    brows(m.moe_sh1, rows));
        RAD_ISSUE_N(ctx, mb.op_sh_act, rows, brows(m.moe_sh1, rows), brows(m.moe_sha, rows));
        RAD_ISSUE_N(ctx, mb.op_sh_w2, rows, brows(m.moe_sha, rows), RAD_W(mb.sh_w2),
                    brows(m.moe_sh_out, rows));
        if (mb.op_sh_ar)
            RAD_ISSUE_N(ctx, mb.op_sh_ar, rows * c.n_embd, brows(m.moe_sh_out, rows), RAD_NONE);
        RAD_ISSUE_N(ctx, mb.op_add_sh, rows, brows(m.u_out, rows), brows(m.moe_sh_out, rows),
                    brows(m.u_out, rows));
    }
}

static void draft_pass(RadCtx* ctx, const Model& m, const RadBatch* batch) {
    if (!m.have_mtp || batch->draft_pass == 1) {
        rad_step_fail(ctx, "nemochonk: MTP draft pass not declared or invalid round 1");
        return;
    }
    const Config& c = m.c;
    const MtpHead& mtp = m.mtp;
    const int64_t T = batch->n_tok;
    const int64_t S_seq = batch->n_seq;
    const int64_t D = c.n_embd;

    if (batch->draft_pass < 0 && batch->n_out > 0)
        RAD_ISSUE_N(ctx, mtp.op_prev, batch->n_out, RAD_B(m.h_final),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(mtp.hidden, batch->n_out));
    RAD_ISSUE_N(ctx, mtp.op_emb, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_emb),
                brows(mtp.emb, T));
    if (mtp.op_emb_ar) RAD_ISSUE_N(ctx, mtp.op_emb_ar, T * D, brows(mtp.emb, T), RAD_NONE);
    if (batch->n_mm_rows > 0) {
        const int64_t nmm = batch->n_mm_rows;
        if (!mtp.op_mm_scatter || !m.op_mm_copy || nmm > T || !batch->mm_embd || !batch->mm_rows) {
            rad_step_fail(ctx, "nemochonk: media rows supplied to MTP without active vision encoder");
            return;
        }
        RAD_ISSUE_N(ctx, m.op_mm_copy, nmm, praw2(batch->mm_embd, RAD_BF16, nmm, D),
                    brows(m.mm_rows, nmm));
        if (m.op_mm_reduce)
            RAD_ISSUE_N(ctx, m.op_mm_reduce, nmm * D, brows(m.mm_rows, nmm), RAD_NONE);
        RAD_ISSUE_N(ctx, mtp.op_mm_scatter, nmm, brows(m.mm_rows, nmm),
                    praw(batch->mm_rows, RAD_I32, nmm), brows(mtp.emb, T));
    }
    RAD_ISSUE_N(ctx, mtp.op_enorm, T, brows(mtp.emb, T), RAD_W(mtp.w_enorm),
                bcol(mtp.cat, 0, D, T));
    RAD_ISSUE_N(ctx, mtp.op_hnorm, T, brows(mtp.hidden, T), RAD_W(mtp.w_hnorm),
                bcol(mtp.cat, D, D, T));
    RAD_ISSUE_N(ctx, mtp.op_eh, T, brows(mtp.cat, T), RAD_W(mtp.w_eh), brows(mtp.x, T));

    /* MTP DSA attention */
    RAD_ISSUE_N(ctx, mtp.op_attn_norm, T, brows(mtp.x, T), RAD_W(mtp.w_attn_norm),
                brows(m.h_attn, T));
    const DsaBlock& db = mtp.dsa;
    const auto* kb = kv_batch(batch, m.kv_dsa_kv);
    const auto* ib = kv_batch(batch, m.kv_dsa_idx);
    if (!kb || !ib || !kb->slot_mapping || !ib->slot_mapping || !ib->block_table ||
        !batch->positions || !batch->cu_seqlens) {
        rad_step_fail(ctx, "nemochonk: missing MTP DSA KV/indexer batch bindings");
        return;
    }
    RAD_ISSUE_N(ctx, db.op_wk, T, brows(m.h_attn, T), RAD_W(db.wk), brows(m.dsa_k, T));
    RAD_ISSUE_N(ctx, db.op_wv, T, brows(m.h_attn, T), RAD_W(db.wv), brows(m.dsa_v, T));
    RAD_ISSUE_N(ctx, db.op_kv_store, T, brows(m.dsa_k, T), brows(m.dsa_v, T),
                praw(kb->slot_mapping, RAD_I32, T), kv_cache(m.kv_dsa_kv, db.kv_layer));
    RAD_ISSUE_N(ctx, db.op_idx_wk, T, brows(m.h_attn, T), RAD_W(db.idx_wk), brows(m.dsa_ik_raw, T));
    RAD_ISSUE_N(ctx, db.op_idx_knorm, T, brows(m.dsa_ik_raw, T), RAD_W(db.idx_knorm_w),
                RAD_W(db.idx_knorm_b), brows(m.dsa_ik, T));
    RAD_ISSUE_N(ctx, db.op_idx_kq, T, brows(m.dsa_ik, T), brows(m.dsa_ik_q, T),
                brows(m.dsa_ik_s, T));
    RAD_ISSUE_N(ctx, db.op_idx_store, T, brows(m.dsa_ik_q, T), brows(m.dsa_ik_s, T),
                praw(ib->slot_mapping, RAD_I32, T), kv_cache(m.kv_dsa_idx, db.kv_layer));

    /* A history pass with no proposal row only fills the MTP KV & index caches. */
    if (batch->draft_pass < 0 && batch->n_draft_out <= 0) return;

    RAD_ISSUE_N(ctx, db.op_wq, T, brows(m.h_attn, T), RAD_W(db.wq), brows(m.dsa_q, T));
    RAD_ISSUE_N(ctx, db.op_q_in_norm, T, brows(m.h_attn, T), RAD_W(db.q_in_norm_w),
                RAD_W(db.q_in_norm_b), brows(m.dsa_qin, T));
    RAD_ISSUE_N(ctx, db.op_idx_wqb, T, brows(m.dsa_qin, T), RAD_W(db.idx_wqb),
                brows(m.dsa_iq_raw, T));
    RAD_ISSUE_N(ctx, db.op_idx_qq, T * c.mtp_dsa_n_heads, brows(m.dsa_iq_raw, T),
                brows(m.dsa_iq_q, T * c.mtp_dsa_n_heads), brows(m.dsa_iq_s, T * c.mtp_dsa_n_heads));
    RAD_ISSUE_N(ctx, db.op_idx_gate, T, brows(m.h_attn, T), RAD_W(db.idx_weights),
                brows(m.dsa_igate, T));
    const int64_t live_cols = std::min<int64_t>(m.dsa_score_cols,
                                                ib->block_table_pitch * m.kv_block_size);
    RAD_ISSUE_N(ctx, db.op_score, T, brows(m.dsa_iq_q, T * c.mtp_dsa_n_heads),
                brows(m.dsa_iq_s, T * c.mtp_dsa_n_heads), brows(m.dsa_igate, T),
                kv_cache(m.kv_dsa_idx, db.kv_layer),
                praw2(ib->block_table, RAD_I32, S_seq, ib->block_table_pitch),
                praw(batch->positions, RAD_I32, T),
                praw(batch->cu_seqlens, RAD_I32, S_seq + 1),
                bcol(m.dsa_scores, 0, live_cols, T));
    RAD_ISSUE_N(ctx, db.op_select, T, bcol(m.dsa_scores, 0, live_cols, T),
                praw2(ib->block_table, RAD_I32, S_seq, ib->block_table_pitch),
                praw(batch->positions, RAD_I32, T),
                praw(batch->cu_seqlens, RAD_I32, S_seq + 1),
                brows(m.dsa_slots, T), brows(m.dsa_len, T));
    RAD_ISSUE_N(ctx, db.op_attn, T, brows(m.dsa_q, T), kv_cache(m.kv_dsa_kv, db.kv_layer),
                brows(m.dsa_slots, T), brows(m.dsa_len, T), brows(m.dsa_o, T));
    RAD_ISSUE_N(ctx, db.op_wo, T, brows(m.dsa_o, T), RAD_W(db.wo), brows(m.u_out, T));
    if (db.op_ar) RAD_ISSUE_N(ctx, db.op_ar, T * D, brows(m.u_out, T), RAD_NONE);

    const int64_t L = (batch->draft_pass < 0) ? batch->n_draft_out : T;
    if (mtp.shortcut_moe) {
        if (batch->draft_pass < 0)
            RAD_ISSUE_N(ctx, mtp.op_sc_gather, L, RAD_B(mtp.x),
                        praw(batch->draft_out_ids, RAD_I32, L), brows(mtp.sc_in, L));
        else
            RAD_ISSUE_N(ctx, mtp.op_sc_copy, L, brows(mtp.x, L), brows(mtp.sc_in, L));
    }
    RAD_ISSUE_N(ctx, mtp.op_attn_add, T, brows(mtp.x, T), brows(m.u_out, T), brows(mtp.x, T));
    if (batch->draft_pass < 0) {
        RAD_ISSUE_N(ctx, mtp.op_sel_gather, L, RAD_B(mtp.x),
                    praw(batch->draft_out_ids, RAD_I32, L), brows(mtp.hidden, L));
        RAD_ISSUE_N(ctx, mtp.op_sel_back, L, brows(mtp.hidden, L), brows(mtp.x, L));
    }

    RAD_ISSUE_N(ctx, mtp.op_ffn_norm, L, brows(mtp.x, L), RAD_W(mtp.w_ffn_norm), brows(m.h_ffn, L));
    if (mtp.shortcut_moe)
        RAD_ISSUE_N(ctx, mtp.op_sc_norm, L, brows(mtp.sc_in, L), RAD_W(mtp.w_sc_norm),
                    brows(m.h_sc, L));
    step_moe_rows(ctx, m, mtp.moe, mtp.layer_grp, L, mtp.shortcut_moe ? m.h_sc : m.h_ffn, m.h_ffn);
    RAD_ISSUE_N(ctx, mtp.op_ffn_add, L, brows(mtp.x, L), brows(m.u_out, L), brows(mtp.x, L));

    RAD_ISSUE_N(ctx, mtp.op_out_norm, L, brows(mtp.x, L), RAD_W(mtp.w_out_norm), brows(mtp.out, L));
    RAD_ISSUE_N(ctx, mtp.op_out_copy, L, brows(mtp.out, L), brows(mtp.hidden, L));
    RAD_ISSUE_N(ctx, mtp.op_head, L, brows(mtp.hidden, L), RAD_W(m.w_lm_head), brows(m.logits, L));
}

static void step(RadCtx* ctx, const RadBatch* batch) {
    if (!ctx || !batch) return;
    Model* mp = g_models[rad_slot(ctx)].get();
    if (!mp) return;
    const Model& m = *mp;
    if (batch->enc != 0) {
        m.vision.step(ctx, batch);
        return;
    }
    if (batch->n_tok < 1) return;
    if (batch->draft_pass != 0) {
        draft_pass(ctx, m, batch);
        return;
    }
    const Config& c = m.c;
    const int64_t T = batch->n_tok;
    const int64_t S_seq = batch->n_seq;

    RAD_ISSUE_N(ctx, m.op_embed, T, praw(batch->token_ids, RAD_I32, T),
                RAD_W(m.w_emb), brows(m.x_emb, T));
    if (m.op_embed_ar) RAD_ISSUE_N(ctx, m.op_embed_ar, T * c.n_embd, brows(m.x_emb, T), RAD_NONE);
    if (batch->n_mm_rows > 0) {
        const int64_t nmm = batch->n_mm_rows;
        if (!m.op_mm_scatter || nmm > T || !batch->mm_embd || !batch->mm_rows) {
            rad_step_fail(ctx, "nemochonk: media rows supplied without active vision encoder");
            return;
        }
        RAD_ISSUE_N(ctx, m.op_mm_copy, nmm, praw2(batch->mm_embd, RAD_BF16, nmm, c.n_embd),
                    brows(m.mm_rows, nmm));
        if (m.op_mm_reduce)
            RAD_ISSUE_N(ctx, m.op_mm_reduce, nmm * c.n_embd, brows(m.mm_rows, nmm), RAD_NONE);
        RAD_ISSUE_N(ctx, m.op_mm_scatter, nmm, brows(m.mm_rows, nmm),
                    praw(batch->mm_rows, RAD_I32, nmm), brows(m.x_emb, T));
    }
    RAD_ISSUE_N(ctx, m.op_wr_init, T, brows(m.x_emb, T), brows(m.r_buf, T));

    for (int bi = 0; bi < (int)m.blocks.size(); ++bi) {
        const Block& blk = m.blocks[(size_t)bi];
        /* 1. Read pre-mixer wide residual for mixer (and for shortcut MoE if present). */
        RAD_ISSUE_N(ctx, blk.attn_conn.op_read, T, brows(m.r_buf, T),
                    RAD_W(blk.attn_conn.read_logit), RAD_W(blk.attn_conn.norm_w),
                    brows(m.h_attn, T));
        if (blk.spec.ffn == FFN_MOE) {
            RAD_ISSUE_N(ctx, blk.moe.op_sc_read, T, brows(m.r_buf, T),
                        RAD_W(blk.moe.sc_read_logit), RAD_W(blk.moe.sc_pre_norm),
                        brows(m.h_sc, T));
        }

        /* 2. Run mixer -> u_out. */
        if (blk.spec.mixer == MIX_GDP) {
            const GdpBlock& gb = blk.gdp;
            const auto* cq_b = kv_batch(batch, m.kv_gdp_cq);
            const auto* ck_b = kv_batch(batch, m.kv_gdp_ck);
            const auto* cv_b = kv_batch(batch, m.kv_gdp_cv);
            const auto* st_b = kv_batch(batch, m.kv_gdp_st);
            if (!cq_b || !ck_b || !cv_b || !st_b || !batch->cu_seqlens || !batch->positions) {
                rad_step_fail(ctx, "nemochonk: missing GDP linear state batch bindings");
                return;
            }
            const int64_t st_w = st_b->state_index_pitch > 0 ? st_b->state_index_pitch : 1;

            RAD_ISSUE_N(ctx, gb.op_wq, T, brows(m.h_attn, T), RAD_W(gb.wq), brows(m.gdp_q_raw, T));
            RAD_ISSUE_N(ctx, gb.op_wk, T, brows(m.h_attn, T), RAD_W(gb.wk), brows(m.gdp_k_raw, T));
            RAD_ISSUE_N(ctx, gb.op_wv, T, brows(m.h_attn, T), RAD_W(gb.wv), brows(m.gdp_v_raw, T));
            RAD_ISSUE_N(ctx, gb.op_wog, T, brows(m.h_attn, T), RAD_W(gb.wo_gate), brows(m.gdp_z, T));
            RAD_ISSUE_N(ctx, gb.op_wdec, T, brows(m.h_attn, T), RAD_W(gb.w_decay), brows(m.gdp_a, T));
            RAD_ISSUE_N(ctx, gb.op_wbeta, T, brows(m.h_attn, T), RAD_W(gb.w_beta), brows(m.gdp_b, T));

            int64_t D_seq = 0, DT = 0;
            batch_split(batch, &D_seq, &DT);
            for (int verify = 1; verify >= 0; --verify) {
                const int64_t seq0 = verify ? 0 : D_seq;
                const int64_t seqs = verify ? D_seq : (S_seq - D_seq);
                const int64_t rows = verify ? DT : T;
                if (seqs <= 0) continue;
                const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
                const RadOperand init =
                    batch->ctx_lens ? praw(batch->ctx_lens + seq0, RAD_I32, seqs) : RAD_NONE;
                const RadOperand acc =
                    (verify && batch->num_accepted)
                        ? praw(batch->num_accepted + seq0, RAD_I32, seqs)
                        : RAD_NONE;
                RAD_ISSUE_N(ctx, gb.op_qconv, rows, brows(m.gdp_q_raw, rows), RAD_W(gb.q_conv),
                            kv_cache(m.kv_gdp_cq, gb.kv_layer), cu, RAD_NONE,
                            praw(cq_b->state_index + seq0, RAD_I32, seqs), init, acc,
                            brows(m.gdp_q, rows));
                RAD_ISSUE_N(ctx, gb.op_kconv, rows, brows(m.gdp_k_raw, rows), RAD_W(gb.k_conv),
                            kv_cache(m.kv_gdp_ck, gb.kv_layer), cu, RAD_NONE,
                            praw(ck_b->state_index + seq0, RAD_I32, seqs), init, acc,
                            brows(m.gdp_k, rows));
                RAD_ISSUE_N(ctx, gb.op_vconv, rows, brows(m.gdp_v_raw, rows), RAD_W(gb.v_conv),
                            kv_cache(m.kv_gdp_cv, gb.kv_layer), cu, RAD_NONE,
                            praw(cv_b->state_index + seq0, RAD_I32, seqs), init, acc,
                            brows(m.gdp_v, rows));
                RAD_ISSUE_N(ctx, gb.op_rec, rows, brows(m.gdp_q, rows), brows(m.gdp_k, rows),
                            brows(m.gdp_v, rows), brows(m.gdp_a, rows), brows(m.gdp_b, rows),
                            RAD_W(gb.a_log), RAD_W(gb.dt_bias), kv_cache(m.kv_gdp_st, gb.kv_layer),
                            cu, praw2(st_b->state_index + seq0 * st_w, RAD_I32, seqs, st_w),
                            praw(batch->positions, RAD_I32, rows), brows(m.gdp_o, rows), acc);
            }

            RAD_ISSUE_N(ctx, gb.op_onorm, T, brows(m.gdp_o, T), brows(m.gdp_z, T),
                        RAD_W(gb.o_norm), brows(m.gdp_on, T));
            RAD_ISSUE_N(ctx, gb.op_wo, T, brows(m.gdp_on, T), RAD_W(gb.wo), brows(m.u_out, T));
            if (gb.op_ar) RAD_ISSUE_N(ctx, gb.op_ar, T * c.n_embd, brows(m.u_out, T), RAD_NONE);
        } else {
            const DsaBlock& db = blk.dsa;
            const auto* kb = kv_batch(batch, m.kv_dsa_kv);
            const auto* ib = kv_batch(batch, m.kv_dsa_idx);
            if (!kb || !ib || !kb->slot_mapping || !ib->slot_mapping || !ib->block_table ||
                !batch->positions || !batch->cu_seqlens) {
                rad_step_fail(ctx, "nemochonk: missing DSA KV/indexer batch bindings");
                return;
            }
            RAD_ISSUE_N(ctx, db.op_wq, T, brows(m.h_attn, T), RAD_W(db.wq), brows(m.dsa_q, T));
            RAD_ISSUE_N(ctx, db.op_wk, T, brows(m.h_attn, T), RAD_W(db.wk), brows(m.dsa_k, T));
            RAD_ISSUE_N(ctx, db.op_wv, T, brows(m.h_attn, T), RAD_W(db.wv), brows(m.dsa_v, T));
            RAD_ISSUE_N(ctx, db.op_kv_store, T, brows(m.dsa_k, T), brows(m.dsa_v, T),
                        praw(kb->slot_mapping, RAD_I32, T), kv_cache(m.kv_dsa_kv, db.kv_layer));

            RAD_ISSUE_N(ctx, db.op_q_in_norm, T, brows(m.h_attn, T), RAD_W(db.q_in_norm_w),
                        RAD_W(db.q_in_norm_b), brows(m.dsa_qin, T));
            RAD_ISSUE_N(ctx, db.op_idx_wqb, T, brows(m.dsa_qin, T), RAD_W(db.idx_wqb),
                        brows(m.dsa_iq_raw, T));
            RAD_ISSUE_N(ctx, db.op_idx_qq, T * c.dsa_n_heads, brows(m.dsa_iq_raw, T),
                        brows(m.dsa_iq_q, T * c.dsa_n_heads), brows(m.dsa_iq_s, T * c.dsa_n_heads));

            RAD_ISSUE_N(ctx, db.op_idx_wk, T, brows(m.h_attn, T), RAD_W(db.idx_wk),
                        brows(m.dsa_ik_raw, T));
            RAD_ISSUE_N(ctx, db.op_idx_knorm, T, brows(m.dsa_ik_raw, T), RAD_W(db.idx_knorm_w),
                        RAD_W(db.idx_knorm_b), brows(m.dsa_ik, T));
            RAD_ISSUE_N(ctx, db.op_idx_kq, T, brows(m.dsa_ik, T), brows(m.dsa_ik_q, T),
                        brows(m.dsa_ik_s, T));
            RAD_ISSUE_N(ctx, db.op_idx_store, T, brows(m.dsa_ik_q, T), brows(m.dsa_ik_s, T),
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(m.kv_dsa_idx, db.kv_layer));

            RAD_ISSUE_N(ctx, db.op_idx_gate, T, brows(m.h_attn, T), RAD_W(db.idx_weights),
                        brows(m.dsa_igate, T));
            const int64_t live_cols = std::min<int64_t>(m.dsa_score_cols,
                                                        ib->block_table_pitch * m.kv_block_size);
            RAD_ISSUE_N(ctx, db.op_score, T, brows(m.dsa_iq_q, T * c.dsa_n_heads),
                        brows(m.dsa_iq_s, T * c.dsa_n_heads), brows(m.dsa_igate, T),
                        kv_cache(m.kv_dsa_idx, db.kv_layer),
                        praw2(ib->block_table, RAD_I32, S_seq, ib->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S_seq + 1),
                        bcol(m.dsa_scores, 0, live_cols, T));
            RAD_ISSUE_N(ctx, db.op_select, T, bcol(m.dsa_scores, 0, live_cols, T),
                        praw2(ib->block_table, RAD_I32, S_seq, ib->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S_seq + 1),
                        brows(m.dsa_slots, T), brows(m.dsa_len, T));
            RAD_ISSUE_N(ctx, db.op_attn, T, brows(m.dsa_q, T), kv_cache(m.kv_dsa_kv, db.kv_layer),
                        brows(m.dsa_slots, T), brows(m.dsa_len, T), brows(m.dsa_o, T));
            RAD_ISSUE_N(ctx, db.op_wo, T, brows(m.dsa_o, T), RAD_W(db.wo), brows(m.u_out, T));
            if (db.op_ar) RAD_ISSUE_N(ctx, db.op_ar, T * c.n_embd, brows(m.u_out, T), RAD_NONE);
        }

        /* 3. Write mixer output into wide residual streams. */
        RAD_ISSUE_N(ctx, blk.attn_conn.op_write, T, brows(m.r_buf, T), brows(m.u_out, T),
                    RAD_W(blk.attn_conn.write_logit), RAD_W(blk.attn_conn.ret_logit));

        /* 4. Optional FFN (Dense or Shortcut Latent MoE). */
        if (blk.spec.ffn == FFN_DENSE) {
            const DenseFfnBlock& df = blk.dense;
            RAD_ISSUE_N(ctx, blk.ffn_conn.op_read, T, brows(m.r_buf, T),
                        RAD_W(blk.ffn_conn.read_logit), RAD_W(blk.ffn_conn.norm_w),
                        brows(m.h_ffn, T));
            RAD_ISSUE_N(ctx, df.op_w1, T, brows(m.h_ffn, T), RAD_W(df.w1), brows(m.dff_mid, T));
            RAD_ISSUE_N(ctx, df.op_act, T, brows(m.dff_mid, T), brows(m.dff_act, T));
            RAD_ISSUE_N(ctx, df.op_w2, T, brows(m.dff_act, T), RAD_W(df.w2), brows(m.u_out, T));
            if (df.op_ar) RAD_ISSUE_N(ctx, df.op_ar, T * c.n_embd, brows(m.u_out, T), RAD_NONE);
            RAD_ISSUE_N(ctx, blk.ffn_conn.op_write, T, brows(m.r_buf, T), brows(m.u_out, T),
                        RAD_W(blk.ffn_conn.write_logit), RAD_W(blk.ffn_conn.ret_logit));
        } else if (blk.spec.ffn == FFN_MOE) {
            /* Post-mixer read for shared expert; routed experts use pre-mixer h_sc. */
            RAD_ISSUE_N(ctx, blk.ffn_conn.op_read, T, brows(m.r_buf, T),
                        RAD_W(blk.ffn_conn.read_logit), RAD_W(blk.ffn_conn.norm_w),
                        brows(m.h_ffn, T));
            step_moe_rows(ctx, m, blk.moe, bi, T, m.h_sc, m.h_ffn);
            RAD_ISSUE_N(ctx, blk.ffn_conn.op_write, T, brows(m.r_buf, T), brows(m.u_out, T),
                        RAD_W(blk.ffn_conn.write_logit), RAD_W(blk.ffn_conn.ret_logit));
        }
    }

    /* Final readout & logits */
    RAD_ISSUE_N(ctx, m.op_final_read, T, brows(m.r_buf, T), RAD_W(m.w_out_read),
                RAD_W(m.w_out_norm), brows(m.h_final, T));
    if (batch->n_out > 0) {
        const int64_t R = batch->n_out;
        RAD_ISSUE_N(ctx, m.op_gather, R, brows(m.h_final, T), praw(batch->out_ids, RAD_I32, R),
                    brows(m.h_out, R));
        RAD_ISSUE_N(ctx, m.op_logits, R, brows(m.h_out, R), RAD_W(m.w_lm_head),
                    brows(m.logits, R));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    if (meta_text_geti(meta, "mtp.n_layers", 0) >= 1 &&
        meta_text_getb(meta, "mtp.is_moe", true)) {
        const int64_t depth = meta_text_geti(meta, "mtp.depth", 3);
        out->draft_depth = (int)(depth > 0 ? depth : 3);
    }
    const int64_t enc_merge = PixtralVision::merge_factor(meta);
    if (enc_merge > 0) out->enc_merge = (int)enc_merge;
    out->shape_probe_ok = 1;
    out->kv_fp8_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    return RAD_OK;
}

static const RadChatFormat* chat_format(const RadModelMeta*) {
    static const char* const kToolTriggers[] = { "[TOOL_CALLS]" };
    static const RadChatFormat f = [] {
        RadChatFormat x{};
        x.struct_size = sizeof(x);
        x.name = "plugin:nemochonk";
        x.reasoning_open = "[THINK]";
        x.reasoning_close = "[/THINK]";
        x.reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT;
        x.reasoning_breaks = kToolTriggers;
        x.n_reasoning_breaks = 1;
        x.args_form = RAD_CHAT_ARGS_OBJECT;
        x.name_prefix = "[TOOL_CALLS]";
        x.name_suffix = "[ARGS]";
        x.triggers = kToolTriggers;
        x.n_triggers = 1;
        return x;
    }();
    return &f;
}

}  /* namespace nemochonk */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(nemochonk)
RAD_ARCH_CHAT_FORMAT(nemochonk)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(nemochonk, "nemochonk", "", "0.1.0",
                "Mistral 5 / NemoChonk (GDP linear attention + NoPE Sparse MQA + Wide Residual + "
                "Shortcut Latent OCP MXFP4 MoE)")
#endif
