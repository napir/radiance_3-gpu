/* ernie55 -- ERNIE-5.5-Flash (`model_type: ernie5_5_moe`) served with an IQ8R trunk (rotated int8
 * codes at group 256) and byte-exact OCP MXFP4 routed experts (data/recipes/ernie55-iq8r.recipe):
 * four mHC residual streams over 37 HCA layers (heavily compressed attention: one entry per 128
 * tokens plus a 128-token window) and 6 DSA layers (absorbed MLA over a token-level indexer's top
 * 2048 plus the window), a dense SiTU layer 0 and 42 latent MoE layers (512 MXFP4 experts at top 10
 * in a 2048-wide latent, W4A8 as Baidu trained them), and a multimax logit head.
 * With --num-speculative-tokens 7 the bundled DSpark drafter (model.mtp.*) proposes a block of
 * seven: three more H+MoE layers over the outputs of trunk layers 40, 41 and 42.
 * docs/ARCHITECTURES.md describes the model, its drafter and their traps.
 *
 * The blocks live in arch/common (installed as <arch/...>), one a file:
 *
 *   rad_block_glm_mhc.h      ManifoldConn  the four-stream residual read and write (eps outside)
 *   rad_block_ernie_hca.h    ErnieHca      the 37 HCA layers, their window, entries and compressor
 *   rad_block_ernie_dsa.h    ErnieDsa      the 6 DSA layers, their latent and index caches
 *   rad_block_ernie_moe.h    ErnieDense    layer 0's SiTU feed-forward
 *                            ErnieMoe      the latent MoE of layers 1-42
 *   rad_block_ernie_dspark.h ErnieDspark   the bundled drafter: taps, context, stages, walk
 *
 * Tensor parallelism: the trunk is replicated on every rank and the routed experts are expert
 * parallel, whole even-pair slices of 512 a rank (equal at TP1/2/4/8; 172+170+170 at TP3). The
 * only collective of a layer is the
 * all-reduce of the routed experts' 2048-wide latent sum, before its norm; the vocabulary is
 * row-sharded with one all-reduce after the lookup. On cards without peer access every collective
 * goes through host memory, so this layout trades replicated attention reads for no attention
 * collective (docs/ARCHITECTURES.md).
 *
 * This file declares the buffers the blocks share, places the blocks and issues the step's order.
 * Declaration order is liveness, and the issue order is the recorded pass, so both are kept as they
 * read here. This plugin uses only the public ABI and the installed common headers. */
#include <arch/rad_block_glm_mhc.h>
#include <arch/rad_block_hc.h>
#include "rad_block_ernie_hca.h"
#include "rad_block_ernie_dsa.h"
#include "rad_block_ernie_moe.h"
#include "rad_block_ernie_dspark.h"
#include "rad_calib_ernie_exp.h"
#include <arch/rad_calib_full.h>
#include <rad_expert_split.h>
#include "chat.h"
#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>

namespace ernie55 {
using namespace rad::arch;

constexpr int64_t kLayers = 43, kEmbd = 4096, kStreams = 4, kVocab = 201216, kExperts = 512;
/* Layers 7, 14, 21, 28, 35 and 42 are DSA (`compress_ratios` -2); the rest HCA (128). */
inline bool is_dsa(int l) { return l > 0 && l % 7 == 0; }

struct Layer {
    bool dsa = false;
    ManifoldConn attn_hc{}, ffn_hc{};
    rad_weight    attn_gain = 0, ffn_gain = 0;
    NormQuantPair attn_nq{}, ffn_nq{};
    ErnieHca hca{};
    ErnieDsa sparse{};
    ErnieDense dense{};
    ErnieMoe moe{};
    /* Control-vector projection / CAST steering for this layer (arch/common/rad_block_hc.h). */
    HcProject proj{};
    /* The layer's calibration inputs (CalibFull sites), -1 where this run records none here: the
     * attention block's input, the query latent, wo_a's eight group inputs, the gated product
     * (o_proj's input), the feed-forward's input, the shared expert's and latent_out's inputs, and
     * layer 0's dense down input. */
    int cs_in = -1, cs_cq = -1, cs_wo[8] = { -1, -1, -1, -1, -1, -1, -1, -1 }, cs_gated = -1,
        cs_ffn = -1, cs_sff = -1, cs_ln = -1, cs_dff = -1;
};
struct Model {
    Names nm{};
    Geom g{};
    /* The real declare's max_tok, also in a sizing declare, so DSA's multi-sequence chunking ops
     * match across arena-sizing probes. */
    int64_t score_tok = 0;
    std::vector<Layer> layers;
    /* The streams and the step's stream-wide buffers. */
    rad_buf h0 = 0, h1 = 0, x = 0, y = 0, post = 0, comb = 0, final_hidden = 0, logit_input = 0,
            logits = 0;
    /* The normalised layer input and its rotated int8 codes (group 256), read by every block. */
    ActQ act{};
    ErnieHca::Config hca_cfg{};
    ErnieHca::Wire hw{};
    ErnieHca::Caches hca_caches{};
    ErnieDsa::Wire dw{};
    ErnieDsa::Caches dsa_caches{};
    ErnieDense::Wire fw{};
    ErnieMoe::Config moe_cfg{};
    ErnieMoe::Wire mw{};
    /* The hot-first split's router labels (ErnieMoe::Config::order), [layer][label]; empty when
     * the experts keep their numbering. */
    std::vector<std::vector<int32_t>> ep_order;
    rad_weight token = 0, head = 0, final_gain = 0, hc_fn = 0, hc_scale = 0, hc_base = 0,
               mm_r = 0, mm_t = 0;
    /* IQ8R lm_head: gemm_nt_q over a self-quantised logit row, then cast to f32. Absent on a
     * bf16 head, which keeps logits_gemm. */
    bool head_iq8r = false;
    bool expand_hc = false;
    LinearQ head_q{};
    ActQ head_act{};
    rad_buf head_bf16 = 0;
    rad_op embed = 0, embed_ar = 0, attn_ar = 0, ar_post_attn = 0, ar_post_l0 = 0, zero_y = 0,
           expand = 0, contract = 0, norm = 0, gather = 0, head_op = 0, head_cast = 0, multimax = 0;
    /* --calib-dir: trunk linear Hessians (`calib` when lo == 0) or routed-expert Hessians
     * (`exp_calib` when lo >= 1). */
    CalibFull     calib;
    ErnieExpCalib exp_calib;
    /* The attention-zero rank's stand-ins for the split inputs it joins the gathers of, by width. */
    std::map<int64_t, rad_buf> calib_dummy;
    /* wo_a's group inputs are columns of o_mix, which gram_accum reads whole rows of: each is
     * copied into this [max_tok, 4096] stage first. */
    rad_buf calib_stage = 0;
    rad_op  calib_copy = 0;
    /* The bundled DSpark drafter, declared when the serve drafts (or when calibrating layers
     * 43..45 via RAD_DRAFT_HISTORY): the trunk writes tapped layer means into `taps`. */
    bool draft = false;
    bool draft_calib = false;
    int tap_at[ErnieDspark::kTaps] = {};
    rad_buf taps = 0;
    rad_op op_tap[ErnieDspark::kTaps] = {};
    ErnieDspark ds{};
    /* Control-vector steering (arch/common/rad_block_hc.h): the deployment's vector, the
     * per-token switch, and the CAST row-gates, declared once in declare() and threaded to
     * every layer(). Null cvec (the stock deployment) makes every proj.declare a no-op. */
    const RadControlVector* cvec = nullptr;
    rad_buf proj_on = 0, row_gates = 0;
};
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

static int64_t cfg(const RadModelMeta* m, const char* key, int64_t fallback) {
    return rad_meta_geti(m, key, fallback);
}
static rad_op copy(RadBuilder* b, const Geom& g, rad_buf x, rad_buf y) {
    return rw(b,
              RAD_OP(b, "cast",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                     RAD_NOWEIGHTS),
              { x }, { y });
}
static rad_op rmsnorm(RadBuilder* b, const Geom& g, rad_weight w, rad_buf x, rad_buf y) {
    return rw(b,
              RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                     RAD_WEIGHTS(w)),
              { x }, { y });
}

/* ------------------------------------------------------------------ the shared activations */
static int stream_buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    const int64_t T = g.max_tok;
    m.h0 = decl_b(b, nm.f("manifold"), RAD_BF16, { T, kStreams * kEmbd });
    m.h1 = decl_b(b, nm.f("manifold_mid"), RAD_BF16, { T, kStreams * kEmbd });
    m.x = decl_b(b, nm.f("collapsed"), RAD_BF16, { T, kEmbd });
    m.y = decl_b(b, nm.f("block_out"), RAD_BF16, { T, kEmbd });
    m.post = decl_b(b, nm.f("post"), RAD_F32, { T, kStreams });
    m.comb = decl_b(b, nm.f("mix"), RAD_F32, { T, kStreams * kStreams });
    m.act.x = decl_b(b, nm.f("normalized"), RAD_BF16, { T, kEmbd });
    RAD_ARCH_TRY(m.act.declare_trunk(b, nm, g, "normalized", kEmbd));
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, kEmbd }, RAD_BUF_PERSIST);
    m.logit_input = decl_b(b, nm.f("logit_input"), RAD_BF16, { g.max_logit_rows, kEmbd });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    if (!m.h0 || !m.h1 || !m.x || !m.y || !m.post || !m.comb || !m.act.x || !m.final_hidden ||
        !m.logit_input || !m.logits)
        return RAD_E_INVAL;
    /* Written by the trunk step and read by the drafter's passes after it, row for row. */
    if ((m.draft || m.draft_calib) && !g.attn_zero) {
        m.taps = decl_b(b, nm.f("draft_taps"), RAD_BF16, { T, ErnieDspark::kTaps * kEmbd },
                        RAD_BUF_PERSIST);
        if (!m.taps) return RAD_E_INVAL;
    }
    return rad_declare_logits(b, m.logits);
}
static int block_wires(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    m.hw.in = m.act;
    m.hw.out = m.y;
    m.dw.in = m.act;
    m.dw.out = m.y;
    m.fw.in = m.act;
    m.fw.out = m.y;
    RAD_ARCH_TRY(ErnieHca::declare_wire(b, nm, g, m.hca_cfg, &m.hw));
    RAD_ARCH_TRY(ErnieDsa::declare_wire(b, nm, g, &m.dw, m.score_tok));
    if (!g.attn_zero) {
        RAD_ARCH_TRY(ErnieDense::declare_wire(b, nm, g, &m.fw));
    }
    m.mw.in = m.act;
    m.mw.out = m.y;
    return ErnieMoe::declare_wire(b, nm, g, m.moe_cfg, &m.mw);
}

/* ------------------------------------------------------------------ calibration (--calib-dir)
 * The Hessian of each trunk linear's input over a --calib-corpus run, from the bf16 inputs the
 * served container's own GEMMs read. Every input but two is replicated on the attention ranks
 * (0 and 1 at TP3, one of which records a layer); the gated product (o_proj's input) and layer
 * 0's dense SiTU product are split across the attention ranks, so every rank joins their gather,
 * the attention-zero rank with a dummy buffer, and the Gram takes the whole row. */
static int calib_begin(RadBuilder* b, Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    if (!ctx->calib_dir || !*ctx->calib_dir) return RAD_OK;
    if (ctx->calib_layer_hi > 0 && ctx->calib_layer_lo >= 1) {
        m.exp_calib.init(ctx, g);
        if (m.exp_calib.on) {
            RAD_ARCH_TRY(m.exp_calib.declare_shared(ErnieMoe::pass_rows(g, m.moe_cfg)));
            m.moe_cfg.calib_exp_hook.fn  = ErnieExpCalib::hook;
            m.moe_cfg.calib_exp_hook.arg = &m.exp_calib;
        }
        return RAD_OK;
    }
    const int64_t lo = ctx->calib_layer_hi ? ctx->calib_layer_lo : 0;
    const int64_t hi = ctx->calib_layer_hi ? std::min<int64_t>(ctx->calib_layer_hi, kLayers) : kLayers;
    int64_t widest = 4096, split = 128;
    const bool sharded = g.attn_world < g.world;
    for (int64_t l = lo; l < hi; ++l) {
        const int64_t gated = is_dsa((int)l) ? 16384 : 8192;
        widest = std::max(widest, gated);
        if (sharded) split = std::max(split, gated / g.attn_world * g.world);
        if (l == 0) {
            widest = std::max<int64_t>(widest, 14336);
            if (sharded) split = std::max<int64_t>(split, 14336 / g.attn_world * g.world);
        }
    }
    m.calib.own_world = g.attn_world;
    RAD_ARCH_TRY(m.calib.begin(b, m.nm, g, ctx, kLayers, split, widest));
    if (m.calib.on && !g.attn_zero) {
        m.calib_stage = decl_b(b, m.nm.f("calib.stage"), RAD_BF16, { g.max_tok, kEmbd });
        if (!m.calib_stage) return RAD_E_INVAL;
        m.calib_copy = copy(b, g, m.hw.o_mix, m.calib_stage);
        if (!m.calib_copy) return RAD_E_INVAL;
    }
    if (m.calib.on && g.attn_zero && g.world > 1) {
        for (int64_t w : { (int64_t)4096, (int64_t)8192, (int64_t)7168 }) {
            rad_buf d = decl_b(b, m.nm.f("calib.dummy.%lld", (long long)w), RAD_BF16,
                               { g.max_tok, w });
            if (!d) return RAD_E_INVAL;
            m.calib_dummy[w] = d;
        }
    }
    return RAD_OK;
}
static int calib_sites(RadBuilder* b, Model& m, Layer& lay, int l) {
    auto& cf = m.calib;
    auto& g = m.g;
    if (!cf.records(l)) return RAD_OK;
    char stem[96], lins[256];
    auto add = [&](int* slot, const char* st, const char* li, rad_buf local, int64_t k_local,
                   int64_t K, int part = 0, int64_t col0 = 0) {
        *slot = (int)cf.sites.size();
        return cf.site(b, g, l, st, li, local, k_local, K, part, col0);
    };
    const bool sharded = g.attn_world < g.world;
    const int part = sharded ? g.attn_world : 0;
    const int64_t gated_k = is_dsa(l) ? 16384 : 8192;
    const ActQ& gated = lay.dsa ? m.dw.gated : m.hw.gated;
    if (!g.attn_zero) {
        std::snprintf(stem, sizeof stem, "blk.%d.attn_in.input", l);
        if (lay.dsa)
            std::snprintf(lins, sizeof lins, "blk.%d.attn_q_a,blk.%d.attn_kv_a_lat", l, l);
        else
            std::snprintf(lins, sizeof lins, "blk.%d.attn_q_a,blk.%d.attn_kv", l, l);
        RAD_ARCH_TRY(add(&lay.cs_in, stem, lins, m.act.x, kEmbd, kEmbd));
        std::snprintf(stem, sizeof stem, "blk.%d.attn_cq.input", l);
        if (lay.dsa)
            std::snprintf(lins, sizeof lins, "blk.%d.attn_q_b,blk.%d.attn_idx_wq_b,blk.%d.attn_gate",
                          l, l, l);
        else
            std::snprintf(lins, sizeof lins, "blk.%d.attn_q_up,blk.%d.attn_gate", l, l);
        RAD_ARCH_TRY(add(&lay.cs_cq, stem, lins, lay.dsa ? m.dw.c_q.x : m.hw.c_q.x, 1024, 1024));
        if (!lay.dsa)
            for (int gi = 0; gi < 8; ++gi) {
                std::snprintf(stem, sizeof stem, "blk.%d.attn_wo_a.%d.input", l, gi);
                std::snprintf(lins, sizeof lins, "blk.%d.attn_wo_a.%d", l, gi);
                RAD_ARCH_TRY(add(&lay.cs_wo[gi], stem, lins, m.calib_stage, 4096, 4096));
            }
    }
    std::snprintf(stem, sizeof stem, "blk.%d.attn_output.input", l);
    std::snprintf(lins, sizeof lins, "blk.%d.attn_output", l);
    if (!g.attn_zero)
        RAD_ARCH_TRY(add(&lay.cs_gated, stem, lins, gated.x,
                         sharded ? gated_k / g.attn_world : gated_k, gated_k, part));
    else if (sharded)
        RAD_ARCH_TRY(add(&lay.cs_gated, stem, lins, m.calib_dummy[gated_k / g.attn_world],
                         gated_k / g.attn_world, gated_k, part));
    if (l == 0) {
        std::snprintf(stem, sizeof stem, "blk.0.ffn_down.input");
        const int64_t F = sharded ? 14336 / g.attn_world : 14336;
        if (!g.attn_zero)
            RAD_ARCH_TRY(add(&lay.cs_dff, stem, "blk.0.ffn_down", m.fw.ff.x, F, 14336, part));
        else if (sharded)
            RAD_ARCH_TRY(add(&lay.cs_dff, stem, "blk.0.ffn_down", m.calib_dummy[14336 / g.attn_world],
                             14336 / g.attn_world, 14336, part));
        if (!g.attn_zero)
            RAD_ARCH_TRY(add(&lay.cs_ffn, "blk.0.ffn_in.input", "blk.0.ffn_gate_up", m.act.x, kEmbd,
                             kEmbd));
        return RAD_OK;
    }
    if (g.attn_zero) return RAD_OK;
    std::snprintf(stem, sizeof stem, "blk.%d.ffn_in.input", l);
    std::snprintf(lins, sizeof lins, "blk.%d.ffn_gate_up_shexp,blk.%d.ffn_latent_in", l, l);
    RAD_ARCH_TRY(add(&lay.cs_ffn, stem, lins, m.act.x, kEmbd, kEmbd));
    std::snprintf(stem, sizeof stem, "blk.%d.ffn_shexp.input", l);
    std::snprintf(lins, sizeof lins, "blk.%d.ffn_down_shexp", l);
    RAD_ARCH_TRY(add(&lay.cs_sff, stem, lins, m.mw.sff.x, 2048, 2048));
    std::snprintf(stem, sizeof stem, "blk.%d.ffn_latent_out.input", l);
    std::snprintf(lins, sizeof lins, "blk.%d.ffn_latent_out", l);
    return add(&lay.cs_ln, stem, lins, m.mw.ln.x, 2048, 2048);
}

/* ------------------------------------------------------------------ one layer */
static int connection(RadBuilder* b, Model& m, ManifoldConn& hc, const char* pre, const char* kind,
                      int l, const ManifoldConn::Wire& w) {
    ManifoldConn::Config c;
    c.hc = kStreams;
    c.iterations = 20;
    c.eps = m.g.eps;
    c.hc_eps = 1e-6;
    c.eps_outside = true;
    c.split = false;
    ManifoldConn::Src s;
    s.fn = m.nm.ckpt("%s.%s_hyper_connection.mapping_proj.weight", pre, kind);
    s.fn_transposed = true;
    s.scale_parts[0] = m.nm.ckpt("%s.%s_hyper_connection.alpha_pre", pre, kind);
    s.scale_parts[1] = m.nm.ckpt("%s.%s_hyper_connection.alpha_post", pre, kind);
    s.scale_parts[2] = m.nm.ckpt("%s.%s_hyper_connection.alpha_res", pre, kind);
    s.base = m.nm.ckpt("%s.%s_hyper_connection.bias", pre, kind);
    const char* name = m.nm.f("blk.%d.hc_%s", l, kind[0] == 's' ? "attn" : "ffn");
    return hc.declare(b, m.nm, m.g, l, name, c, w, s, true);
}
static int norm_quant(RadBuilder* b, Model& m, const char* declared, const char* src, int l,
                      rad_weight* gain, NormQuantPair* nq) {
    RAD_ARCH_TRY(map_copy(b, declared, src));
    *gain = decl_w(b, declared, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                   grp_layer(l));
    return *gain ? nq->declare(b, m.g, *gain, m.x, m.act, kEmbd) : RAD_E_INVAL;
}
static int layer(RadBuilder* b, Model& m, Layer& lay, int l) {
    auto& nm = m.nm;
    const auto& g = m.g;
    lay.dsa = is_dsa(l);
    const char* pre = nm.ckpt("model.layers.%d", l);
    RAD_ARCH_TRY(connection(b, m, lay.attn_hc, pre, "self_attention", l,
                            { m.h0, m.x, m.y, m.h1, m.post, m.comb }));
    if (!g.attn_zero) {
        RAD_ARCH_TRY(norm_quant(b, m, nm.f("blk.%d.attn_norm.weight", l),
                                nm.ckpt("%s.input_layernorm.weight", pre), l, &lay.attn_gain,
                                &lay.attn_nq));
        RAD_ARCH_TRY(lay.attn_hc.declare_pre_nq(b, lay.attn_gain, m.act));
    }
    const char* ap = nm.ckpt("%s.self_attn", pre);
    if (lay.dsa)
        RAD_ARCH_TRY(lay.sparse.declare(b, nm, g, l, m.dw, ap, &m.dsa_caches, m.calib.records(l),
                                        m.score_tok));
    else {
        ErnieHca::Config hcfg = m.hca_cfg;
        hcfg.calib_gated = m.calib.records(l);
        RAD_ARCH_TRY(lay.hca.declare(b, nm, g, l, hcfg, m.hw, ap, &m.hca_caches));
    }
    // The ffn connection is declared after the attention's post: declaration order is liveness.
    RAD_ARCH_TRY(lay.attn_hc.declare_post(b));
    RAD_ARCH_TRY(connection(b, m, lay.ffn_hc, pre, "mlp", l,
                            { m.h1, m.x, m.y, m.h0, m.post, m.comb }));
    if (!(l == 0 && g.attn_zero)) {
        RAD_ARCH_TRY(norm_quant(b, m, nm.f("blk.%d.ffn_norm.weight", l),
                                nm.ckpt("%s.post_attention_layernorm.weight", pre), l, &lay.ffn_gain,
                                &lay.ffn_nq));
        RAD_ARCH_TRY(lay.ffn_hc.declare_pre_nq(b, lay.ffn_gain, m.act));
    }
    if (l == 0)
        RAD_ARCH_TRY(lay.dense.declare(b, nm, g, l, m.fw, nm.ckpt("%s.mlp", pre)));
    else
        RAD_ARCH_TRY(lay.moe.declare(b, nm, g, l, m.moe_cfg, m.mw,
                                     nm.ckpt("%s.block_sparse_moe", pre)));
    RAD_ARCH_TRY(lay.ffn_hc.declare_post(b));
    /* Control-vector projection / CAST steering on the layer's output streams (m.h0 after the ffn
     * write). Inert when the deployment has no vector or this layer is outside its range
     * (HcProject::declare). */
    RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long) l), g, l, m.cvec,
                                  m.proj_on, m.h0, kStreams, 0, m.row_gates));
    /* A drafter tap reads the layer's output: the mean of the streams after its ffn write. */
    for (int t = 0; (m.draft || m.draft_calib) && !g.attn_zero && t < ErnieDspark::kTaps; ++t)
        if (m.tap_at[t] == l) {
            m.op_tap[t] = ErnieDspark::decl_tap(b, g, m.h0, m.taps);
            if (!m.op_tap[t]) return RAD_E_INVAL;
        }
    return calib_sites(b, m, lay, l);
}

/* ------------------------------------------------------------------ the head */
/* The learned contraction of the four streams (mhc_head, eps outside the root), the final norm,
 * the logits in f32 and multimax over them in place. */
static int head(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    RAD_ARCH_TRY(map_transpose(b, nm.f("output_hc.fn"), nm.ckpt("model.mhc_contract.hc_head_fn")));
    const char* hc_sc = nm.ckpt("model.mhc_contract.hc_head_scale");
    RAD_ARCH_TRY(map_concat(b, nm.f("output_hc.scale"), { hc_sc, hc_sc, hc_sc, hc_sc }));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_hc.base"), nm.ckpt("model.mhc_contract.hc_head_base")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.multimax_r"), nm.ckpt("model.lm_head.multimax_ranges")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.multimax_t"), nm.ckpt("model.lm_head.multimax_ts")));
    m.hc_fn = decl_w(b, nm.f("output_hc.fn"), RAD_F32, { kStreams, kStreams * kEmbd },
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.hc_scale = decl_w(b, nm.f("output_hc.scale"), RAD_F32, { kStreams }, RAD_ACCESS_PER_TOKEN,
                        RAD_SHARD_NONE, grp_model());
    m.hc_base = decl_w(b, nm.f("output_hc.base"), RAD_F32, { kStreams }, RAD_ACCESS_PER_TOKEN,
                       RAD_SHARD_NONE, grp_model());
    m.mm_r = decl_w(b, nm.f("output.multimax_r"), RAD_F32, { 4 }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_model());
    m.mm_t = decl_w(b, nm.f("output.multimax_t"), RAD_F32, { 4 }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_model());
    if (!m.hc_fn || !m.hc_scale || !m.hc_base || !m.mm_r || !m.mm_t) return RAD_E_INVAL;
    m.contract = rw(b,
                    RAD_OP(b, "mhc_head",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                      RAD_INT("hc", kStreams), RAD_F64("eps", g.eps),
                                      RAD_F64("hc_eps", 1e-6), RAD_INT("eps_outside", 1),
                                      RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(m.hc_fn, m.hc_scale, m.hc_base)),
                    { m.h0 }, { m.x });
    m.norm = rmsnorm(b, g, m.final_gain, m.x, m.final_hidden);
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", kEmbd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    if (m.head_iq8r) {
        m.head_act.x = m.logit_input;
        RAD_ARCH_TRY(m.head_act.declare_trunk_self(b, nm, g, "logit_q", kEmbd, g.max_logit_rows));
        m.head_bf16 = decl_b(b, nm.f("logit_bf16"), RAD_BF16, { g.max_logit_rows, g.n_vocab });
        if (!m.head_bf16) return RAD_E_INVAL;
        m.head_q.access = RAD_ACCESS_VOCAB;
        m.head_q.mapped = true;
        RAD_ARCH_TRY(m.head_q.declare(b, nm, g, nm.f("output"), g.n_vocab, kEmbd, RAD_SHARD_ROW,
                                      grp_model(), { nm.ckpt("lm_head.weight") }, m.head_act,
                                      m.head_bf16, g.max_logit_rows));
        m.head = m.head_q.w;
        m.head_op = m.head_q.op;
        m.head_cast = cast_op(b, g.max_logit_rows, g.n_vocab, "bf16", "f32", m.head_bf16, m.logits);
        if (!m.head || !m.head_op || !m.head_q.op_q || !m.head_cast) return RAD_E_INVAL;
    } else {
        m.head_op =
            rw(b,
               RAD_OP(b, "logits_gemm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                 RAD_INT("n_embd", kEmbd), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(m.head)),
               { m.logit_input }, { m.logits });
        if (!m.head_op) return RAD_E_INVAL;
    }
    m.multimax = rw(b,
                    RAD_OP(b, "multimax",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_vocab),
                                      RAD_STR("dtype", "f32")),
                           RAD_WEIGHTS(m.mm_r, m.mm_t)),
                    { m.logits }, { m.logits });
    return m.contract && m.norm && m.gather && m.head_op && m.multimax &&
                   (!m.head_iq8r || m.head_cast)
               ? RAD_OK
               : RAD_E_INVAL;
}

/* ------------------------------------------------------------------ the drafter */
/* Whether the model has the bundled drafter's planes. A container converted with --max-spec 0
 * holds the trunk's tensors and none of model.mtp.*, while its config.json still names the
 * drafter (dspark_block_size), so the metadata cannot tell; the container's own names can. Asked
 * before any name map is declared: a container answers by its logical names, while a checkpoint
 * served as it stands, or a builder with no model behind it, answers neither and is taken to have
 * the drafter (the release ships model.mtp.*, and drafter() refuses a checkpoint without it). */
static bool drafter_planes(RadBuilder* b, const char* scope) {
    Names nm(scope);
    RadEncoding e{};
    return !weight_enc(b, nm.f("token_embd.weight"), &e) ||
           weight_enc(b, nm.f("dspark.feature_proj.weight"), &e);
}

/* The bundled drafter's config.json keys, each refused by name where the graph assumes the
 * release's value; `tap_at` gets the tapped trunk layers. */
static int draft_config(const RadModelMeta* meta, const RadBuildCtx* ctx, int* tap_at,
                        bool check_spec = true) {
    const long long block = cfg(meta, "dspark_block_size", 0);
    if (block <= 0) {
        fprintf(stderr, "radiance: ernie55: --num-speculative-tokens %d; this checkpoint's config "
                        "names no bundled DSpark drafter (dspark_block_size), so it serves without "
                        "speculation\n", ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    if (check_spec && ctx->max_spec != ErnieDspark::kBlock) {
        fprintf(stderr, "radiance: ernie55: --num-speculative-tokens %d; the bundled DSpark drafter "
                        "proposes a block of exactly %lld tokens (dspark_block_size); run it at "
                        "%lld\n", ctx->max_spec, (long long)ErnieDspark::kBlock,
                (long long)ErnieDspark::kBlock);
        return RAD_E_UNSUPPORTED;
    }
    if (check_spec && ctx->max_tok < ErnieDspark::kBlock) {
        fprintf(stderr, "radiance: ernie55: a step here carries %lld tokens and one DSpark block is "
                        "%lld rows; raise --max-num-batched-tokens to draft\n",
                (long long)ctx->max_tok, (long long)ErnieDspark::kBlock);
        return RAD_E_UNSUPPORTED;
    }
    const struct {
        const char* what;
        long long   got, want;
    } keys[] = { { "dspark_block_size", block, ErnieDspark::kBlock },
                 { "dspark_markov_rank", cfg(meta, "dspark_markov_rank", 0), ErnieDspark::kRank },
                 { "dspark_noise_token_id", cfg(meta, "dspark_noise_token_id", -1),
                   ErnieDspark::kNoise } };
    for (const auto& k : keys)
        if (k.got != k.want) {
            fprintf(stderr, "radiance: ernie55: the drafter's %s is %lld; this plugin's DSpark graph "
                            "is the release's, where it is %lld\n", k.what, k.got, k.want);
            return RAD_E_UNSUPPORTED;
        }
    int ids[ErnieDspark::kTaps + 1] = {};
    const int n = parse_layer_ids(rad_meta_gets(meta, "dspark_target_layer_ids", nullptr), kLayers,
                                  ids, ErnieDspark::kTaps + 1);
    for (int t = 0; t < ErnieDspark::kTaps; ++t) tap_at[t] = ids[t];
    if (n != ErnieDspark::kTaps || ids[0] != 40 || ids[1] != 41 || ids[2] != 42) {
        fprintf(stderr, "radiance: ernie55: the drafter's dspark_target_layer_ids are not [40, 41, "
                        "42]; its feature projection reads the outputs of those three layers\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* The drafter's graph over the trunk's wires, and its declaration to the core: a block of seven
 * rows, every one predicting (block = depth), the noise id in every row after the anchor, and its
 * attention's 128-key window behind the anchor. */
static int drafter(RadBuilder* b, Model& m) {
    auto& nm = m.nm;
    ErnieDspark::Trunk t{};
    t.h0 = m.h0; t.h1 = m.h1; t.x = m.x; t.y = m.y; t.post = m.post; t.comb = m.comb;
    t.act = m.act;
    t.hw = m.hw;
    t.mw = m.mw;
    t.moe_cfg = m.moe_cfg;
    t.token = m.token; t.head = m.head; t.mm_r = m.mm_r; t.mm_t = m.mm_t;
    t.head_q = m.head_iq8r ? &m.head_q : nullptr;
    t.taps = m.taps;
    ErnieDspark::Config c{};
    c.base_layer = (int)kLayers;
    c.calib_history = m.draft_calib;
    RAD_ARCH_TRY(m.ds.declare(b, nm, m.g, c, t));
    /* A checkpoint without model.mtp.* (a container without it was refused in declare, before
     * anything was declared). */
    RadEncoding e{};
    const char* mtp_probe = m.g.attn_zero
        ? (m.draft_calib ? nm.f("blk.43.ffn_norm.weight") : nm.f("dspark.norm.weight"))
        : nm.f("dspark.feature_proj.weight");
    if (weight_enc(b, nm.f("token_embd.weight"), &e) && !weight_enc(b, mtp_probe, &e)) {
        fprintf(stderr, "radiance: ernie55: the model holds no model.mtp.feature_projection; "
                        "serve it with --num-speculative-tokens 0, or convert the checkpoint with "
                        "its bundled drafter to speculate\n");
        return RAD_E_UNSUPPORTED;
    }
    RadDrafterDecl d{};
    d.name = "dspark-ernie55";
    if (m.draft_calib) {
        d.kind = RAD_DRAFT_HISTORY;
        d.depth = 0;
        d.mask_token = -1;
        return rad_declare_drafter(b, &d);
    }
    d.kind = RAD_DRAFT_BLOCK;
    d.depth = (int)ErnieDspark::kBlock;
    d.block = ErnieDspark::kBlock;
    d.proposal = m.ds.proposal();
    d.proposal_pitch = ErnieDspark::kBlock;
    d.window = ErnieDspark::kWindow;
    d.mask_token = ErnieDspark::kNoise;
    return rad_declare_drafter(b, &d);
}

/* Hot-first expert parallelism (with --expert-profile, under an attention-free rank).
 *
 * The attention-free rank (rank 2 at TP3) holds its experts in VRAM, while the attention ranks keep
 * about half of theirs in the pinned host pool and read every miss across PCIe on the step's
 * critical path. An index range hands the attention-free rank arbitrary experts. Instead, each
 * layer's experts are ranked by the profile's share of selections (ties to the lower expert) and
 * the attention-free ranks take the hottest, as many as their counts; the attention ranks are
 * dealt the rest in heat order, each next expert to the rank least full for its count, so their
 * colder sets need fewer host reads and split them evenly. The extra routings on the
 * attention-free rank read VRAM, and that rank runs no attention.
 *
 * Experts are labels: label j of a layer is model expert order[j], and rank r keeps the label
 * window ep_split gives it. ErnieMoe loads the router rows, bias and scale in label order, so every
 * label scores exactly as its expert does; the routing differs from the model's numbering only in
 * an exact tie of two scores, which the selection breaks to the lower label. Each layer with no
 * profile entries keeps its numbering. Returns with `order` empty when nothing is relabelled.
 *
 * A layer whose experts are stored at two rates (IQ3R-V4 beside IQ4R-V4) needs each rate in one
 * run of labels -- the MoeQ block serves one rate per grouped GEMM and proves the runs contiguous
 * (rad_block_moe_q.h). So the dealt stream is rate-first, the hottest rate group (by summed share)
 * first: every rank holds its experts of one rate before its experts of the next, and the
 * attention-free ranks -- which take the head of the stream -- get the hot rate's experts. A layer
 * at one rate, every model shipped, deals exactly as the heat order alone describes it. On a world
 * where no rank is free of attention (TP1, or one that attends everywhere) a two-rate layer is
 * still dealt rate-first -- the runs belong to the grouped GEMMs, not to the split -- while its
 * one-rate layers keep the checkpoint's numbering, exactly as they always did. */
static int ep_split(int rank, int world, const char* spec, int64_t* base, int64_t* count);
static int ep_order(RadBuilder* b, const Model& m, int world, const char* split_spec,
                    std::vector<std::vector<int32_t>>* order) {
    order->clear();
    const Geom& g = m.g;
    Names nm = m.nm;   /* rate_groups formats names through it; the copy shares no state */
    std::vector<int64_t> base((size_t)world), count((size_t)world);
    for (int r = 0; r < world; ++r)
        RAD_ARCH_TRY(ep_split(r, world, split_spec, &base[(size_t)r], &count[(size_t)r]));
    const int n_layer = (int)kLayers + (m.draft ? (int)ErnieDspark::kStages : 0);
    std::vector<float> share((size_t)kExperts);
    bool any = false;
    for (int l = 1; l < n_layer; ++l) {
        std::vector<int> rate((size_t)kExperts, 0);
        RAD_ARCH_TRY(MoeQ::rate_groups(b, nm, l, (int64_t)kExperts, &rate));
        size_t n_rate = 0;
        for (int t : rate) n_rate = std::max(n_rate, (size_t)t + 1);
        /* One rate and no attention-free ranks to feed: today's identity numbering, exactly as
         * every shipped model deals it. Two rates need the runs wherever they are served -- the
         * grouped GEMMs read them -- so those layers are ordered at any world. */
        if (n_rate < 2 && (world < 2 || g.attn_world >= world)) continue;
        const int st = rad_expert_profile(b, l, share.data(), kExperts);
        if (st == RAD_E_NOTFOUND && n_rate < 2) continue;   /* nothing to relabel, as before */
        if (st < 0 && st != RAD_E_NOTFOUND) return st;
        if (st == RAD_E_NOTFOUND) std::fill(share.begin(), share.end(), 0.0f);
        /* The stream: rate groups by summed share, hottest first -- the attention-free ranks take
         * the head, and the hot rate's experts belong to them -- and within a group, heat. One
         * group is the old `hot` list, byte for byte. */
        std::vector<double> tsum(n_rate, 0.0);
        for (int32_t e = 0; e < (int32_t)kExperts; ++e) tsum[(size_t)rate[(size_t)e]] += share[(size_t)e];
        std::vector<size_t> tord(n_rate);
        for (size_t t = 0; t < n_rate; ++t) tord[t] = t;
        std::stable_sort(tord.begin(), tord.end(),
                         [&](size_t x, size_t y) { return tsum[x] > tsum[y]; });
        std::vector<int32_t> hot;
        hot.reserve((size_t)kExperts);
        for (size_t t : tord) {
            size_t begin = hot.size();
            for (int32_t e = 0; e < (int32_t)kExperts; ++e)
                if ((size_t)rate[(size_t)e] == t) hot.push_back(e);
            std::stable_sort(hot.begin() + (long)begin, hot.end(), [&](int32_t a, int32_t c) {
                return share[(size_t)a] > share[(size_t)c];
            });
        }
        std::vector<std::vector<int32_t>> held((size_t)world);
        size_t next = 0;
        for (int r = g.attn_world; r < world; ++r)
            while ((int64_t)held[(size_t)r].size() < count[(size_t)r])
                held[(size_t)r].push_back(hot[next++]);
        /* Deal the attention ranks the stream in pairs of one rate whenever the layer has more
         * than one rate to keep (n_rate == 1 stays the byte-for-byte deal of the shipped
         * heat order). MoeQ::declare() refuses a parity class whose cohort is odd, and the
         * one-at-a-time deal lands an even rate total on odd per-rank counts (38 hot at TP2
         * reads 19,19) -- a pair is the unit a cohort can be cut from, and both ranks' cohort
         * counts stay even when the rate totals and the rank counts are. */
        auto pick_rank = [&](int64_t need) {
            int pick = -1;
            for (int r = 0; r < g.attn_world; ++r) {
                const int64_t have = (int64_t)held[(size_t)r].size();
                if (have + need > count[(size_t)r]) continue;
                /* least full for its count: have/count below the pick's, ties to the lower rank */
                if (pick < 0 || have * count[(size_t)pick] <
                                    (int64_t)held[(size_t)pick].size() * count[(size_t)r])
                    pick = r;
            }
            return pick;
        };
        for (; next < hot.size();) {
            const bool pair = n_rate >= 2 && next + 1 < hot.size() &&
                              rate[(size_t)hot[next]] == rate[(size_t)hot[next + 1]];
            int64_t take = pair ? 2 : 1;
            int pick = pick_rank(take);
            if (pick < 0 && take == 2) { take = 1; pick = pick_rank(1); }
            if (pick < 0) return RAD_E_INVAL;
            for (int64_t k = 0; k < take; ++k) held[(size_t)pick].push_back(hot[next++]);
        }
        if (order->empty()) order->assign((size_t)n_layer, {});
        std::vector<int32_t>& o = (*order)[(size_t)l];
        o.assign((size_t)kExperts, -1);
        for (int r = 0; r < world; ++r)
            for (size_t i = 0; i < held[(size_t)r].size(); ++i)
                o[(size_t)(base[(size_t)r] + (int64_t)i)] = held[(size_t)r][i];
        any = true;
    }
    if (!any) order->clear();
    return RAD_OK;
}

/* ------------------------------------------------------------------ declare */
static bool world_ok(int world) {
    return world == 1 || world == 2 || world == 3 || world == 4 || world == 8;
}
/* Partition 512 routed experts into `world` contiguous even-sized slices (ErnieMoe requires
 * even counts per rank): `--expert-split` (`ctx->expert_split`, e.g. `204,204,104` at TP3)
 * overrides per-rank counts via `rad_expert_split`; otherwise 256 pairs split remainder-first ->
 * TP3 gives 172, 170, 170; TP1/2/4/8 stay exact 512 / 256 / 128 / 64. */
static int ep_split(int rank, int world, const char* spec, int64_t* base, int64_t* count) {
    bool given = false;
    if (rad_expert_split(kExperts, world, rank, 2, spec, count, base, &given)) return RAD_OK;
    if (given) {
        fprintf(stderr, "radiance: ernie55: --expert-split '%s' must be %d comma-separated "
                        "even counts >= 2 summing to %lld\n",
                spec ? spec : "", world, (long long)kExperts);
        return RAD_E_INVAL;
    }
    const int64_t pairs = kExperts / 2;
    const int64_t q = pairs / world, rem = pairs % world;
    const int64_t before = rank * q + (rank < rem ? rank : rem);
    const int64_t mine = q + (rank < rem ? 1 : 0);
    *base = 2 * before;
    *count = 2 * mine;
    return RAD_OK;
}
static int geometry(Geom& g, const RadModelMeta* meta, const RadBuildCtx* ctx, int world) {
    g.n_layer = kLayers;
    g.n_embd = kEmbd;
    g.head_dim = 512;
    g.n_head_all = g.n_head = 64;
    g.n_head_kv_all = g.n_head_kv = 1;
    g.n_ff_all = g.n_ff = 14336;
    g.n_vocab_all = kVocab;
    g.n_vocab = shard_extent(kVocab, world, ctx->rank);
    g.vocab_off = shard_begin(kVocab, world, ctx->rank);
    g.rank = ctx->rank;
    g.world = world;
    /* The attention world (Geom::attn_world): the largest world that divides the 8 output groups
     * (wo_a), at most `world`. At TP3 that is ranks 0 and 1, which split the output path; rank 2
     * is attention-zero (no attention weights, no KV, a zero into the reduce) and spends its card
     * on experts. A third attention rank would only replicate the heads: neither 64 heads nor 8
     * groups divide by 3. */
    g.attn_world = world;
    while (8 % g.attn_world) --g.attn_world;
    g.attn_zero = ctx->rank >= g.attn_world;
    g.attn_rank = g.attn_zero ? g.attn_world - 1 : ctx->rank;
    if (g.attn_world < world && ctx->rank == 0 && !ctx->shape_probe)
        fprintf(stderr, "radiance: ernie55: world_size = %d: attention on %d rank(s), rank(s) "
                        "%d..%d carry no attention and hold experts only\n",
                world, g.attn_world, g.attn_world, world - 1);
    g.max_tok = ctx->max_tok;
    g.max_ctx = ctx->max_ctx;
    g.max_seqs = ctx->max_seqs;
    g.max_spec = ctx->max_spec;
    g.kv_resident = ctx->kv_resident_blocks;
    g.kv_host_tokens = ctx->kv_host_tokens;
    /* kv_dsa_latent, the streamed group, is bound by the DSA layers alone. */
    g.kv_stream_layers = 0;
    for (int l = 0; l < (int)meta->n_layers; ++l)
        if (is_dsa(l)) ++g.kv_stream_layers;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs * (g.max_spec + 1));
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.eps = meta->rms_eps;
    g.kv_dtype = ctx->kv_dtype == RAD_I8 ? "i8" : "bf16";
    g.wire_exact = !ctx->tp_wire_lossy;
    g.wire_min_bytes = ctx->tp_wire_min_bytes;
    g.trunk_shard = (ctx->calib_dir && *ctx->calib_dir) ? 0 : ctx->trunk_shard;
    g.attn_shard  = (ctx->calib_dir && *ctx->calib_dir) ? 0 : ctx->attn_shard;
    g.i8_group = RAD_I8_GROUP_WIDE;
    return g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 || g.eps <= 0 ? RAD_E_INVAL : RAD_OK;
}
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    if (!world_ok(world)) {
        fprintf(stderr, "radiance: ernie55: --tp %d; the expert split of this plugin is built for "
                        "1, 2, 3, 4 or 8 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    /* The graph is written for the released ERNIE-5.5-Flash and reads none of these from the
     * checkpoint, so a checkpoint that differs in any of them is refused by name. */
    const struct {
        const char* what;
        int64_t     got, want;
    } shape[] = { { "hidden_size", meta->n_embd, kEmbd },
                  { "num_hidden_layers", meta->n_layers, kLayers },
                  { "vocab_size", meta->n_vocab, kVocab },
                  { "hc_mult", cfg(meta, "hc_mult", 0), kStreams },
                  { "n_routed_experts", cfg(meta, "n_routed_experts", 0), kExperts },
                  { "num_experts_per_tok", cfg(meta, "num_experts_per_tok", 0), 10 },
                  { "moe_latent_size", cfg(meta, "moe_latent_size", 0), 2048 },
                  { "first_k_dense_replace", cfg(meta, "first_k_dense_replace", 0), 1 },
                  { "index_topk", cfg(meta, "index_topk", 0), 2048 },
                  { "sliding_window", cfg(meta, "sliding_window", 0), 128 } };
    for (const auto& s : shape)
        if (s.got != s.want) {
            fprintf(stderr, "radiance: ernie55: the checkpoint's %s is %lld; this plugin serves the "
                            "ERNIE-5.5-Flash geometry, where it is %lld\n",
                    s.what, (long long)s.got, (long long)s.want);
            return RAD_E_UNSUPPORTED;
        }
    int tap_at[ErnieDspark::kTaps] = {};
    /* Speculation off declares nothing of the drafter: none of its ~9.6 GiB is placed or loaded.
     * On, the container must carry it; that is checked before its depth, since a container
     * without it serves no depth but 0. */
    const bool exp_calib_on = ctx->calib_dir && *ctx->calib_dir &&
        ctx->calib_layer_hi > 0 && ctx->calib_layer_lo >= 1 &&
        std::max<int64_t>(1, ctx->calib_layer_lo) <
            std::min<int64_t>(ctx->calib_layer_hi, ErnieExpCalib::kTotalLayers);
    const bool draft_calib_on = exp_calib_on && ctx->max_spec == 0 &&
        std::min<int64_t>(ctx->calib_layer_hi, ErnieExpCalib::kTotalLayers) > kLayers;
    if ((ctx->max_spec > 0 || draft_calib_on) && !drafter_planes(b, ctx->scope)) {
        fprintf(stderr, "radiance: ernie55: --num-speculative-tokens %d; this container was "
                        "converted without the bundled DSpark drafter (it holds no dspark.* "
                        "weights: rad-convert --max-spec 0), so it serves with speculation off only "
                        "-- --num-speculative-tokens 0. Convert the checkpoint with its drafter to "
                        "speculate\n", ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_spec > 0)       RAD_ARCH_TRY(draft_config(meta, ctx, tap_at, true));
    else if (draft_calib_on)     RAD_ARCH_TRY(draft_config(meta, ctx, tap_at, false));
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_I8) {
        fprintf(stderr, "radiance: ernie55: --kv-cache-dtype %s; this plugin serves its latent "
                        "attention cache in bf16 or i8 only\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    m.draft = ctx->max_spec > 0;
    m.draft_calib = draft_calib_on;
    for (int t = 0; t < ErnieDspark::kTaps; ++t) m.tap_at[t] = tap_at[t];
    RAD_ARCH_TRY(geometry(g, meta, ctx, world));
    {
        const auto& real = models[rad_build_slot(ctx)];
        m.score_tok = ctx->shape_probe && real ? real->g.max_tok : g.max_tok;
    }
    /* A shape probe may pass rank >= world; it then declares rank 0's window. */
    const int ep_rank = g.rank < g.world ? g.rank : 0;
    RAD_ARCH_TRY(ep_split(ep_rank, world, ctx->expert_split, &m.moe_cfg.expert_base,
                          &m.moe_cfg.n_expert));
    RAD_ARCH_TRY(ep_order(b, m, world, ctx->expert_split, &m.ep_order));
    m.moe_cfg.order = m.ep_order.empty() ? nullptr : &m.ep_order;
    if (!m.ep_order.empty() && ctx->rank == 0 && !ctx->shape_probe) {
        if (g.attn_world < world)
            fprintf(stderr, "radiance: ernie55: experts split hot-first by --expert-profile: rank(s) "
                            "%d..%d hold each layer's hottest, ranks 0..%d share the rest by heat\n",
                    g.attn_world, world - 1, g.attn_world - 1);
        else
            fprintf(stderr, "radiance: ernie55: experts ordered by rate and heat for the grouped "
                            "GEMMs by --expert-profile: every rank serves its experts as one "
                            "cohort a rate\n");
    }
    const bool span_step = ctx->span_pass_step != 0 && !(ctx->calib_dir && *ctx->calib_dir);
    m.moe_cfg.rows = span_step ? g.max_tok : std::min<int64_t>(g.max_tok, 1024);
    m.moe_cfg.reduce = world > 1;
    /* Probe the trunk (IQ8R vs block-FP8) and routed experts (MXFP4 vs IQR-V4/IQ3R-S) on layer 1. */
    m.layers.resize(kLayers);
    {
        const char* pn = nm.f("blk.1.ffn_latent_in.weight");
        RAD_ARCH_TRY(map_linear(
            b, pn, { nm.ckpt("model.layers.1.block_sparse_moe.fc1_latent_proj.weight") }));
        m.layers[1].moe.fc1.mapped = true;
        RadEncoding enc{};
        const bool known = weight_enc(b, pn, &enc);
        const char* retired = known ? linear_retired(enc) : nullptr;
        if (!known || linear_is_iq8r(enc)) {
            g.i8_group = RAD_I8_GROUP_WIDE;
            g.native_fp = false;
        } else if (retired && std::strcmp(retired, "block fp8") == 0) {
            g.i8_group = 0;
            g.native_fp = true;
        } else {
            char en[256];
            rad_enc_format(&enc, en, sizeof en);
            fprintf(stderr, "radiance: ernie55: '%s' is stored as %s (%s); this build serves "
                            "ERNIE-5.5 with an IQ8R trunk (data/recipes/ernie55-iq8r.recipe, "
                            "ernie55-iqr-v4.recipe, ernie55-iq3r-s.recipe) or a block-FP8 trunk "
                            "(data/recipes/ernie55-native.recipe)\n",
                    pn, retired ? retired : "an unsupported format", en);
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(ErnieMoe::probe_format(b, nm, g, 1, "model.layers.1.block_sparse_moe",
                                            &m.moe_cfg));
    }
    RAD_ARCH_TRY(stream_buffers(b, m));
    /* The control vector's per-token switch and CAST row-gates, declared once. All zeros is the
     * stock model, so a request that does not ask for the vector is unaffected (HcProject). */
    m.cvec = ctx->cvec;
    m.proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, m.cvec);
    m.row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, m.cvec);
    RAD_ARCH_TRY(block_wires(b, m));
    RAD_ARCH_TRY(calib_begin(b, m, ctx));
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, kEmbd }, RAD_ACCESS_VOCAB,
                     RAD_SHARD_ROW, grp_model());
    {
        RadEncoding henc{};
        m.head_iq8r = weight_enc(b, nm.f("output.weight"), &henc) && linear_is_iq8r(henc);
    }
    if (!m.head_iq8r) {
        m.head = decl_w(b, nm.f("output.weight"), RAD_BF16, { g.n_vocab, kEmbd }, RAD_ACCESS_VOCAB,
                        RAD_SHARD_ROW, grp_model());
        if (!m.head) return RAD_E_INVAL;
    }
    m.final_gain = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    if (!m.token || !m.final_gain) return RAD_E_INVAL;
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", kEmbd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.x });
    m.embed_ar = GlmTp::reduce(b, g, m.x, true);
    if (ErnieHca::split_of(g).out) {
        m.attn_ar = GlmTp::reduce(b, g, m.y, true);
        if (!m.attn_ar) return RAD_E_INVAL;
        if (g.world == 3 && rad_op_declared(b, "ar_mhc_post") != 0) {
            const int64_t fuse_max = g.max_tok < 32 ? g.max_tok : 32;
            auto decl_ar_post = [&](rad_buf h, rad_buf out) {
                return rw(b,
                          RAD_OP(b, "ar_mhc_post",
                                 RAD_PARAMS(RAD_RANGE("M", 1, fuse_max), RAD_INT("n", kEmbd),
                                            RAD_INT("hc", kStreams), RAD_INT("world_size", g.world),
                                            RAD_STR("dtype", g.dtype), RAD_INT("wire", 0)),
                                 RAD_NOWEIGHTS),
                          { m.y, h, m.post, m.comb }, { m.y, out });
            };
            m.ar_post_attn = decl_ar_post(m.h0, m.h1);
            m.ar_post_l0 = decl_ar_post(m.h1, m.h0);
            if (!m.ar_post_attn || !m.ar_post_l0) return RAD_E_INVAL;
        }
        if (g.attn_zero) {
            m.zero_y = rw(b, RAD_OP(b, "fill",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                          {}, { m.y });
            if (!m.zero_y) return RAD_E_INVAL;
        }
    }
    m.expand_hc = rad_op_declared(b, "hc_enter") != 0;
    m.expand = m.expand_hc
        ? rw(b,
             RAD_OP(b, "hc_enter",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                               RAD_INT("hc", kStreams), RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
             { m.x }, { m.h0 })
        : copy(b, g, m.x, m.h0);
    if (!m.expand) return RAD_E_INVAL;
    for (int l = 0; l < kLayers; ++l) RAD_ARCH_TRY(layer(b, m, m.layers[l], l));
    /* Every rank keeps every paged cache whole when all ranks run attention (the trunk is
     * replicated); under attn_world < world (expert-only rank 2) mark all 5 paged groups zero on
     * rank 2 and skip replicated so TierExec lays out per-rank windows cleanly. */
    for (rad_kvgroup k : { m.hca_caches.raw, m.hca_caches.comp,
                           m.dsa_caches.latent, m.dsa_caches.index })
        if (k) {
            if (g.attn_world == g.world)
                RAD_ARCH_TRY(rad_kv_group_replicated(b, k));
            else if (g.attn_zero)
                RAD_ARCH_TRY(rad_kv_group_zero(b, k));
        }
    RAD_ARCH_TRY(head(b, m));
    if (m.draft || m.draft_calib) RAD_ARCH_TRY(drafter(b, m));
    rad_note(b, "ERNIE-5.5-Flash: TP%d, 43 mHC layers, 37 HCA + 6 DSA, %s experts (%lld a rank) "
                "under %s, %s",
             world,
             !m.moe_cfg.expert_iqr ? "MXFP4" : m.moe_cfg.probed_iqr ? "IQR trellis" : "int8-grid",
             (long long)m.moe_cfg.n_expert,
             g.i8_group ? "an IQ8R trunk" : "a block-FP8 trunk",
             m.draft ? "the bundled DSpark drafter (block 7)" : "no drafter");
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    /* A drafter pass: negative is the context pass over the rows the trunk step just ran,
     * positive the query pass over [anchor, noise x 6]. */
    if (batch->draft_pass != 0) {
        if (!m.draft && !m.draft_calib) {
            rad_step_fail(c, "ernie55: a draft pass, and this program declares no drafter");
            return;
        }
        if (m.draft_calib)             m.ds.calib_step(c, batch);
        else if (batch->draft_pass < 0) m.ds.context(c, batch);
        else                           m.ds.step(c, batch);
        return;
    }
    const int64_t T = batch->n_tok;
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * kEmbd, brows(m.x, T), RAD_NONE);
    if (m.expand_hc) {
        RAD_ISSUE_N(c, m.expand, T, brows(m.x, T), brows(m.h0, T));
    } else {
        for (int i = 0; i < kStreams; ++i)
            RAD_ISSUE_N(c, m.expand, T, brows(m.x, T), bcol(m.h0, i * kEmbd, kEmbd, T));
    }
    for (int i = 0; i < kLayers; ++i) {
        auto& l = m.layers[i];
        if (m.zero_y) {
            l.attn_hc.read(c, T);
            RAD_ISSUE_N(c, m.zero_y, T, brows(m.y, T));
            if (l.dsa)
                l.sparse.step(c, batch);
            else
                l.hca.step(c, batch);
        } else {
            if (l.attn_hc.op_pre_nq) {
                l.attn_hc.read_nq(c, T, l.attn_gain, m.act);
            } else {
                l.attn_hc.read(c, T);
                l.attn_nq.step(c, T, l.attn_gain, m.x, m.act);
            }
            if (l.dsa)
                l.sparse.step(c, batch);
            else
                l.hca.step(c, batch);
            if (l.cs_in >= 0) m.calib.tap(c, (size_t)l.cs_in, T);
            if (l.cs_cq >= 0) m.calib.tap(c, (size_t)l.cs_cq, T);
            for (int gi = 0; gi < 8; ++gi)
                if (l.cs_wo[gi] >= 0) {
                    RAD_ISSUE_N(c, m.calib_copy, T, bcol(m.hw.o_mix, (int64_t)gi * 4096, 4096, T),
                                brows(m.calib_stage, T));
                    m.calib.tap(c, (size_t)l.cs_wo[gi], T);
                }
        }
        /* The split inputs join their gather on every rank, before the attention all_reduce. */
        if (l.cs_gated >= 0) m.calib.tap(c, (size_t)l.cs_gated, T);
        if (m.ar_post_attn && T <= 32) {
            RAD_ISSUE_N(c, m.ar_post_attn, T, brows(m.y, T), brows(m.h0, T), brows(m.post, T),
                        brows(m.comb, T), brows(m.h1, T));
        } else {
            if (m.attn_ar) RAD_ISSUE_N(c, m.attn_ar, T * kEmbd, brows(m.y, T), RAD_NONE);
            l.attn_hc.write(c, T);
        }
        if (i == 0) {
            if (m.zero_y) {
                l.ffn_hc.read(c, T);
                RAD_ISSUE_N(c, m.zero_y, T, brows(m.y, T));
            } else {
                if (l.ffn_hc.op_pre_nq) {
                    l.ffn_hc.read_nq(c, T, l.ffn_gain, m.act);
                } else {
                    l.ffn_hc.read(c, T);
                    l.ffn_nq.step(c, T, l.ffn_gain, m.x, m.act);
                }
                l.dense.step(c, batch);
                if (l.cs_ffn >= 0) m.calib.tap(c, (size_t)l.cs_ffn, T);
            }
            if (l.cs_dff >= 0) m.calib.tap(c, (size_t)l.cs_dff, T);
            if (m.ar_post_l0 && T <= 32) {
                RAD_ISSUE_N(c, m.ar_post_l0, T, brows(m.y, T), brows(m.h1, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h0, T));
            } else {
                if (m.attn_ar) RAD_ISSUE_N(c, m.attn_ar, T * kEmbd, brows(m.y, T), RAD_NONE);
                l.ffn_hc.write(c, T);
            }
        } else {
            const bool take_ar = m.ar_post_l0 && l.moe.op_trunk_ar && T <= 32;
            if (l.ffn_hc.op_pre_nq) {
                l.ffn_hc.read_nq(c, T, l.ffn_gain, m.act);
            } else {
                l.ffn_hc.read(c, T);
                l.ffn_nq.step(c, T, l.ffn_gain, m.x, m.act);
            }
            l.moe.step(c, batch, take_ar);
            if (l.cs_ffn >= 0) m.calib.tap(c, (size_t)l.cs_ffn, T);
            if (l.cs_sff >= 0) m.calib.tap(c, (size_t)l.cs_sff, T);
            if (l.cs_ln >= 0) m.calib.tap(c, (size_t)l.cs_ln, T);
            if (take_ar)
                RAD_ISSUE_N(c, m.ar_post_l0, T, brows(m.y, T), brows(m.h1, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h0, T));
            else
                l.ffn_hc.write(c, T);
        }
        /* The control vector's projection / CAST steering for this layer, applied to the output
         * streams (in-place on h0) after its write. Inert without a vector (HcProject::step). */
        l.proj.step(c, batch, 0, T);
        for (int t = 0; (m.draft || m.draft_calib) && !m.g.attn_zero && t < ErnieDspark::kTaps;
             ++t)
            if (m.tap_at[t] == i) ErnieDspark::issue_tap(c, m.op_tap[t], m.h0, m.taps, t, T);
    }
    RAD_ISSUE_N(c, m.contract, T, brows(m.h0, T), RAD_W(m.hc_fn), RAD_W(m.hc_scale),
                RAD_W(m.hc_base), brows(m.x, T));
    RAD_ISSUE_N(c, m.norm, T, brows(m.x, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
    if (batch->n_out > 0) {
        const int64_t R = batch->n_out;
        RAD_ISSUE_N(c, m.gather, R, brows(m.final_hidden, T), praw(batch->out_ids, RAD_I32, R),
                    brows(m.logit_input, R));
        if (m.head_iq8r)
            m.head_q.step(c, m.head_act, m.head_bf16, R);
        else
            RAD_ISSUE_N(c, m.head_op, R, brows(m.logit_input, R), RAD_W(m.head), brows(m.logits, R));
        if (m.head_cast)
            RAD_ISSUE_N(c, m.head_cast, R, brows(m.head_bf16, R), brows(m.logits, R));
        RAD_ISSUE_N(c, m.multimax, R, brows(m.logits, R), RAD_W(m.mm_r), RAD_W(m.mm_t),
                    brows(m.logits, R));
    }
    m.calib.after_step(c, T);
}
/* The bundled drafter's depth: its block, and only that (it denoises exactly seven rows). */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    /* DSA's kv_dsa_latent group streams from host RAM; the HCA/index groups stay resident
     * (windowed, dense-read, or per-sequence state). */
    out->kv_stream_ok = 1;
    /* The gated residual applies a control vector after every block's write (HcProject). */
    out->control_vector_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    /* The trunk this plugin can shard: layers 1..n split their shared expert's intermediate AND
     * fc2 (`ffn_latent_out`) on identical 256-wide latent column slices (IQ8R: a code a weight and
     * a u8 scale per 256 of K), fold the local partials together and pay one exact 4096-wide bf16
     * all-reduce per MoE layer. Layer 0's dense MLP is already split over the attention ranks with
     * its sum riding the collective the attention branch pays, so it does not enter the trade. */
    using F = ErnieFfnShape;
    const int64_t moe_layers = meta->n_layers > 1 ? meta->n_layers - 1 : 0;
    const int64_t weights = moe_layers * (2 * F::kSharedFF * F::kEmbd +   /* shared gate_up */
                                          F::kEmbd * F::kSharedFF +       /* shared down */
                                          F::kEmbd * F::kLatent);         /* fc2_latent_proj */
    out->trunk_shard_ok = moe_layers > 0 ? 1 : 0;
    out->shard_bytes = weights + weights / F::kTrunkGroup;
    out->shard_ar_hops = (int32_t)moe_layers;
    out->shard_ar_bytes = moe_layers * F::kEmbd * (int64_t)sizeof(uint16_t);
    int64_t dsa_layers = 0;
    for (int l = 0; l < meta->n_layers; ++l)
        if (is_dsa(l)) ++dsa_layers;
    const int64_t hca_layers = meta->n_layers > dsa_layers ? meta->n_layers - dsa_layers : 0;
    const int64_t q_up_w = hca_layers * ErnieHca::kQDim * ErnieHca::kQLora;
    const int64_t qb_w   = dsa_layers * (ErnieDsa::kHeads * ErnieDsa::kQHead) * ErnieDsa::kQLora;
    const int64_t kvb_w  = dsa_layers * (ErnieDsa::kHeads * ErnieDsa::kKvBStride) * ErnieDsa::kLatent;
    out->attn_shard_ok = meta->n_layers > 0 ? 1 : 0;
    out->attn_shard_bytes = (q_up_w + q_up_w / F::kTrunkGroup) +
                            (qb_w + qb_w / F::kTrunkGroup) +
                            kvb_w * (int64_t)sizeof(uint16_t);
    out->attn_shard_ar_hops = (int32_t)meta->n_layers;
    out->attn_shard_ar_bytes =
        (hca_layers * ErnieHca::kVhaRank * ErnieHca::kHeadDim +
         dsa_layers * ErnieDsa::kVhaRank * ErnieDsa::kVHead) * (int64_t)sizeof(float);
    out->attn_shard_groups = (int32_t)ErnieHca::kOGroups;
    /* Every all-reduce row this block builds carries its message through the slot in windows, and
     * this model's pool is the largest consumer of peer scratch on the cards it runs on: at batch
     * 2816 across four ranks it is 1364 MiB a card, sized by the widest message the tuples could
     * carry and not by any message that arrives. Bounded, that VRAM goes back to expert residency
     * (+369 units resident at boot, hit +2.4 pp, decode +10% as served, +13.6% with copyless
     * residents, prefill unchanged). A model that leaves this zero is served the slots it has
     * always been served. */
    out->ar_slots_bounded = 1;
    out->draft_depth = 0;
    out->draft_depth_fixed = 0;
    const long long block = cfg(meta, "dspark_block_size", 0);
    if (block > 0) {
        out->draft_depth = (int)block;
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}
inline const RadChatFormat* chat_format(const RadModelMeta*) { return ernie55_chat_format(); }
} // namespace ernie55
#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(ernie55)
RAD_ARCH_CHAT_FORMAT(ernie55)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(ernie55, "ernie55", "", "0.1.0",
                "ERNIE-5.5-Flash IQ8R trunk + MXFP4 or IQR experts, mHC/HCA/DSA, latent MoE")
#endif
