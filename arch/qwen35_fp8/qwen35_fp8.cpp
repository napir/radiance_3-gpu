/* qwen35_fp8 -- Qwen3.5 / 3.6 / 3.8 dense, block-scaled FP8 weights and FP8 activations.
 *
 * The sibling of qwen35_bf16: same architecture, graph, metadata and name maps for everything but
 * the projection matrices. The architecture is described in qwen35_bf16.cpp and the block headers;
 * this file covers what differs. One plugin implements one architecture id for one quantisation
 * scheme (spec §2.4).
 *
 * ============================== WHAT IT SERVES ==============================
 *
 * A checkpoint whose config.json carries
 *
 *     "quantization_config": { "quant_method": "fp8", "fmt": "e4m3",
 *                              "activation_scheme": "dynamic",
 *                              "weight_block_size": [128, 128] }
 *
 * as in Qwen3.8-27B-FP8, Qwen3.6-27B-FP8 and other DeepSeek-style fp8 releases of this family.
 * Each large linear ships as `<name>.weight` in F8_E4M3 [N][K] beside `<name>.weight_scale_inv` in
 * BF16 [ceil(N/128)][ceil(K/128)]: the codes and scale plane of one weight,
 * `fp8_e4m3*bf16[128x128]`, which libr4d's block-scaled fp8 GEMMs (libr4d/r4d_fp8.cpp) read as
 * is. The checkpoint loads directly; widening to bf16 would double 24 GiB of weights to 48 GiB.
 *
 * ============================== WHAT IS AND IS NOT FP8 ==============================
 *
 * From the checkpoint's safetensors (the pattern is not simply "the big ones"):
 *
 *   F8_E4M3 + scale   self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj,
 *                     linear_attn.{in_proj_qkv, in_proj_z, out_proj}
 *   BF16, no scale    every norm, A_log, dt_bias, conv1d, embed_tokens, lm_head, AND
 *                     linear_attn.in_proj_a / in_proj_b
 *
 * in_proj_a and in_proj_b emit one column per value head (48), not a whole 128-row scale block,
 * so the checkpoint's quantiser left them bf16. That is why GdnQ splits the in-projection the
 * bf16 block fuses (rad_block_gdn_q.h).
 *
 * The lm_head is declared at whatever the model holds (bf16 as shipped, block fp8 where a recipe
 * quantised it), and the logits kernel for that encoding is selected.
 */
/* ============================== ONE SOURCE, TWO PLUGINS ==============================
 *
 * `qwen35moe` (Qwen3.6-35B-A3B-FP8) is this architecture with a routed feed-forward and
 * everything above it identical: the only structural difference is `mlp.experts.*` plus a router
 * and a shared expert in place of `mlp.{gate,up,down}_proj`.
 *
 * So one source builds two translation units; arch/qwen35moe_fp8/ defines the three macros below
 * and includes this file. Every difference is behind `#if QWEN35_MOE`: the expert-count check, the
 * routing geometry read from metadata, the block's buffers, the per-layer source names, the MTP
 * head's feed-forward, and the plugin identity. */
/* ============================== AND A THIRD: qwen35_w8a8 ==============================
 *
 * `qwen35_w8a8` is the dense build with an int8 trunk: every large linear `i8*bf16[1x128]/fwht128`,
 * rotated by a 128-wide Hadamard and served at i8a8h, each quantising its own input from the bf16
 * plane (LinearQ's int8 branch). The producers already write that plane, as they do for a rotated
 * MXFP4 linear, so the graph is this one. It is a plugin of its own because the quantisation
 * descriptor is half of the selection key: `w8a8_fwht128`, which names the rotation, so a plain
 * int8 trunk is refused.
 *
 * Its differences are behind `#if QWEN35_W8A8`: check_format's method, the probe that learns the
 * trunk is int8 before the activations are declared (and refuses one that is not), and the plugin
 * identity. The int8 activation pairs follow from the probe.
 *
 * Both macros together are `qwen35moe_w8a8`, the routed build with that trunk: the experts are
 * rotated too (int8 at a bf16 scale a 128 of K, or the four-bit forms) and read the int8 codes the
 * trunk's own quantisers write (rad_block_moe_q.h, MoeQ::a8). */
#ifndef QWEN35_MOE
#define QWEN35_MOE 0
#endif
#ifndef QWEN35_W8A8
#define QWEN35_W8A8 0
#endif
#ifndef QWEN35_BF16
#define QWEN35_BF16 0
#endif
/* The plugin's name for a message, expanded once more so it is QWEN35_NS's value. */
#define QWEN35_STR_X(x) #x
#define QWEN35_STR(x)   QWEN35_STR_X(x)
#ifndef QWEN35_NS
#define QWEN35_NS qwen35_fp8
#endif
#ifndef QWEN35_ARCH_ID
#define QWEN35_ARCH_ID "qwen35"
#endif

#include <arch/rad_arch.h>
#include <arch/rad_block_attn_gated_q.h>
#include <arch/rad_block_gdn_q.h>
#include <arch/rad_block_hc.h>
#include <arch/rad_calib_full.h>
#include <arch/rad_block_mlp_q.h>
#if QWEN35_MOE
#include <arch/rad_block_moe_q.h>
#endif
#include <arch/rad_block_mtp_q.h>
#include <arch/rad_block_dflash2.h>
#include <arch/rad_block_vit.h>

#include <cstdlib>
#include <cstring>
#include <vector>

namespace QWEN35_NS {

using namespace rad::arch;

/* The feed-forward this build declares, under one name. Both blocks take the same declare()
 * arity over their own Wire and Src (the routed one carries its geometry in its Src for this), so
 * every site below is spelled once. */
#if QWEN35_MOE
using Ffn    = MoeQ;
using MtpHead = MtpBlockQ<MoeQ>;
#else
using Ffn    = MlpQ;
using MtpHead = MtpQ;
#endif

/* The weight reads beside the decode all-reduces (prefetch_beside, rad_arch.h): a weight's first
 * kPrefetchBytes, on decode steps of up to kPrefetchStepRows rows. 12 MB was best (Qwen3.8-27B
 * MXFP4 + DFlash2, tp 2: +11 % at one stream, +9 % at eight); past that the read outlasts the
 * reduction and takes bandwidth from the GEMM it feeds. At 32 and 64 rows the reads are a wash.
 * The drafter's reads (Dflash2::Config::prefetch) take the same size. */
constexpr int64_t kPrefetchBytes    = (int64_t)12 << 20;
constexpr int64_t kPrefetchStepRows = 32;
/* The delta net's out-projection read into the on-die cache beside its decode recurrent update
 * (GdnQ::op_pf_out): the update runs one workgroup per (sequence, head) and leaves the memory
 * mostly idle, so the whole projection (7.9 MB a rank in MXFP4; the read stops at the weight's
 * end) is read there. Only up to four sequences: at eight, their state traffic fills the memory
 * and the read competes with it (25.22 -> 25.48 ms a step, against 19.40 -> 19.10 at one). */
constexpr int64_t kGdnOutPrefetchBytes = (int64_t)8 << 20;
constexpr int64_t kGdnOutPrefetchSeqs  = 4;
#if QWEN35_BF16
constexpr int64_t kPfGateUpBytes = (int64_t)12 << 20;
constexpr int64_t kPfNextBytes   = (int64_t)8 << 20;
constexpr int64_t kPfOutBytes    = (int64_t)12 << 20;
constexpr int64_t kPfOutSeqs     = 4;
constexpr int64_t kPfDraftBytes  = (int64_t)12 << 20;
#endif

struct Layer {
    int          full = 0;
    AttnGatedQ attn;
    GdnQ       gdn;
    Ffn          mlp;
    HcProject    proj;
    /* gate_up's leading bytes beside the mixer's reduction, the next layer's first projection's
     * beside the feed-forward's; 0 where none is declared. */
    rad_op       op_pf_gu = 0, op_pf_next = 0;
    rad_weight   pf_gu_w = 0, pf_next_w = 0;
    /* The layer's calibration inputs (rad_calib_full.h, site_i8), -1 where this run does not record
     * it: the mixer's input and its output projection's, the feed-forward's and its down's. */
    int          cs_in = -1, cs_o = -1, cs_mlp = -1, cs_down = -1;
};

struct Model {
    Names          nm{""};
    Geom           g{};
    GdnQ::Config gcfg{};
    int64_t        n_rot  = 0;
    int64_t        n_main = 0;
    /* Optional explicit per-layer schedule from `layer_types` (1 = full attention, 0 = GDN). */
    std::vector<int> layer_kind;

    rad_kvgroup kv_full = 0, kv_state = 0, kv_conv = 0;

    /* The trunk's linears are int8 (LinearQ::i8), learned before the activations are declared
     * because it decides whether they carry an int8 code pair. Only qwen35_w8a8 sets it. */
    bool trunk_i8 = false;
    /* The int8 trunk's scale group: 128, or 256 for IQ8R (linear_w8h_group). */
    int64_t trunk_g8 = RAD_SCALE_GROUP;

    /* the residual stream and the two vocabulary edges */
    rad_buf b_x = 0, b_hout = 0, b_logits = 0, b_proj_on = 0;
    ActQ  a_h{};
    /* full attention */
    rad_buf b_qg = 0, b_k = 0, b_v = 0, b_q = 0;
#if QWEN35_BF16
    rad_buf b_gate = 0, b_z = 0;
    int     cs_head = -1;
#endif
    /* [rope_table_rows, n_rot] f32, the rope cos/sin every attention layer reads: one fill per
     * step instead of a rope launch per layer (rad_block_attn_gated_q.h, op_fused). */
    rad_buf b_rope_cs = 0;
    ActQ  a_attn{};
    /* gated delta net */
    ActQ  a_in{}, a_go{};
    rad_buf b_ab = 0, b_gq = 0, b_gk = 0, b_gv = 0;
    rad_buf b_gdec = 0, b_beta = 0, b_kkt = 0;
    /* feed-forward */
    rad_buf b_gate_up = 0;
    ActQ  a_ffn{};
#if QWEN35_MOE
    /* The routed expert path's intermediates. `moe_rows` tall, not max_tok, because expert planes
     * are top_k times as tall as the step (rad_block_moe_q.h). */
    MoeQ::Config moecfg{};
    rad_buf b_rlogits = 0, b_eids = 0, b_ew = 0, b_sorted = 0, b_eoff = 0, b_ecnt = 0;
    rad_buf b_egu = 0, b_edn = 0, b_emoe = 0;
    ActQ  a_eff{};
    rad_buf b_sgu = 0, b_sout = 0, b_sgate = 0;
    ActQ  a_sff{};
    /* Rotated codes of the expert input, for rotated four-bit experts (MoeQ::Config::expert_rot). */
    ActQ  a_hr{};
#endif

    /* The DFlash2 drafter, declared only when the container carries one and the deployment
     * speculates. An MTP head runs one chained forward per draft token; this runs one forward for
     * the whole block. If a container carries both, only DFlash2 is declared, being the better
     * drafter on this target. */
    bool          have_df = false;
    /* Tree verification (RadBuildCtx::draft_tree): every trunk layer has its tree form -- the
     * attention's attn_paged_tree, the delta net's gdn_conv_recurrent_update_tree -- and the
     * drafter proposes trees once it has declared dflash_tree too. */
    bool          tree = false;
    Dflash2       df{};
    Dflash2::Wire dfw{};
    rad_kvgroup   kv_draft = 0;

    /* the multi-token-prediction head, declared only when the deployment speculates */
    bool     have_mtp = false;
    MtpHead  mtp{};
    rad_buf  b_mtp_e = 0, b_mtp_c = 0, b_mtp_x = 0, b_mtp_h = 0;
    rad_buf  b_mtp_dq = 0, b_mtp_ds = 0, b_mtp_dsum = 0;
    rad_buf  b_mtp_dlog = 0, b_mtp_didx = 0, b_mtp_dval = 0;

    /* Auxiliary hidden-state taps, declared only when the container carries a drafter that wants
     * them. A DFlash2 drafter reads the residual stream at several intermediate layers and
     * projects the concatenation down (`fc` is [n_embd, n_taps * n_embd]), so its input must be one
     * contiguous row. The trunk's one residual buffer is overwritten by every layer, so each tap's
     * rows are copied into its column slice as they pass. */
    enum { MAX_TAPS = 8 };
    int      n_taps = 0;
    int      tap_layer[MAX_TAPS] = {};
    rad_buf  b_dfsrc = 0;                 /* [max_tok, n_taps * n_embd] */
    rad_op   op_tap = 0;

    rad_weight w_tok = 0, w_out_norm = 0, w_lm_head = 0;
    /* Matilda Quokka 1's relay, x = W x + b in f32 after layer `relay_layer` (-1: none): the
     * product in f32, rounded to bf16, the f32 bias added and rounded again. Each rank holds the
     * whole map. */
    int64_t    relay_layer = -1;
    rad_weight w_relay = 0, w_relay_b = 0;
    rad_buf    b_relay = 0;
    rad_op     op_relay = 0, op_relay_cast = 0, op_relay_bias = 0;
    /* A vocabulary-weighted head (logits_gemm_vocab): its width classes' codes, scales and rows'
     * vocabulary ids, and this rank's rows of each. */
    enum { MAX_VCLS = 4 };
    int        n_vcls = 0;
    rad_weight w_vw[MAX_VCLS] = {}, w_vs[MAX_VCLS] = {}, w_vi[MAX_VCLS] = {}, w_vrow = 0;
    int64_t    vcls_rows[MAX_VCLS] = {};
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;
    /* Set by a plugin built over this one whose head answers a request from its words
     * (RadBatch::plugin_words): a `fill` of the logits rows that plugin declared. A step every
     * sampled row of which carries words then skips the lm_head and leaves those zero rows for the
     * sampler, whose token the request discards. Zero, the lm_head runs as it always has, and the
     * graph this plugin declares is unchanged. */
    rad_op op_logits_fill = 0;
    rad_op op_rope_cs = 0;   /* rope_table, if the fused prologue is reachable */

    /* ---- media (arch/common/rad_block_vit.h): the vision tower and the scatter of its rows,
     * declared only when the container carries a tower and the deployment asked for media. */
    bool        media = false;
    VisionTower vit{};
    MediaRows   mrows{};

    std::vector<Layer> layers;
    CalibFull          calib;   /* --calib-dir over an int8 trunk (rad_calib_full.h) */

    /* The pipelined prefill (step_pipelined): on where declare allowed it; the bounds buffer it
     * cuts a step by, rewritten by every pipelined step from the pinned table `pipe_tbl` of
     * {0, pipe_rows(T), T} for every T, made once; and whether rank 0 has said it pipelines. */
    bool      pipe_on = false;
    rad_buf   b_pipe_cu = 0;
    int32_t*  pipe_tbl = nullptr;
    bool      pipe_tbl_tried = false;
    bool      pipe_noted = false;
    bool      pipe_serial_noted = false;
};

static Model g_model[MAX_SLOTS];

static bool layer_is_full(const Model& m, int64_t l, int64_t interval) {
    if (!m.layer_kind.empty() && (size_t)l < m.layer_kind.size())
        return m.layer_kind[(size_t)l] != 0;
    return is_full_attention(l, interval);
}

#if !QWEN35_MOE
/* The narrowest step the pipelined prefill takes, and its first piece: half the step rounded up
 * to 64 rows, so both pieces sit in one bucket band (core/runtime/ctx.h) and the second is never
 * wider than the first. */
static const int64_t kPipeMinRows = 1024;
static int64_t pipe_rows(int64_t T) { return ((T + 1) / 2 + 63) / 64 * 64; }
#endif

/* Checks the container's statement of its format, since every mismatch is silent: a
 * `weight_block_size` of [64,64] against kernels that shift by 7 reads the right bytes with the
 * wrong gain, and e5m2 decoded as e4m3 gives merely implausible numbers. A container that states
 * nothing (a .rad converted from a GGUF) is accepted; weight shapes and scale planes are checked
 * where they are read. */
static int check_format(const RadModelMeta* meta) {
#if QWEN35_BF16
    (void)meta;
    return RAD_OK;
#else
    const char* method = rad_meta_gets(meta, "quantization_config.quant_method", nullptr);
    const char* fmt    = rad_meta_gets(meta, "quantization_config.fmt", nullptr);
#if QWEN35_W8A8
    /* The format the convert stated (the recipe's --set keys); the trunk probe in declare() holds
     * the weights to it. */
    if (!method || std::strcmp(method, "w8a8") != 0 || !fmt || std::strcmp(fmt, "fwht128") != 0) {
        fprintf(stderr, "radiance: " QWEN35_STR(QWEN35_NS) " serves a container converted for an "
                        "int8 trunk (quant_method 'w8a8', fmt 'fwht128': data/recipes/"
                        "q38-27b-iq8r.recipe's --set keys); this one says '%s' / '%s'.\n",
                method ? method : "(none)", fmt ? fmt : "(none)");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
#else
    const char* block  = rad_meta_gets(meta, "quantization_config.weight_block_size", nullptr);

    if (method && std::strcmp(method, "fp8") != 0) {
        fprintf(stderr, "radiance: qwen35_fp8 refuses a container quantised by '%s'. This plugin "
                        "serves block-scaled fp8 only; qwen35_bf16 serves an unquantised one.\n",
                method);
        return RAD_E_UNSUPPORTED;
    }
    if (fmt && std::strcmp(fmt, "e4m3") != 0) {
        fprintf(stderr, "radiance: qwen35_fp8 refuses fp8 format '%s'. libr4d's block-scaled GEMMs "
                        "decode E4M3 and nothing else; an e5m2 weight read as e4m3 is a different "
                        "number at every element.\n", fmt);
        return RAD_E_UNSUPPORTED;
    }
    if (block) {
        long long b0 = 0, b1 = 0;
        if (std::sscanf(block, "%lld %lld", &b0, &b1) != 2) { b0 = 0; b1 = 0; }
        if (b0 != RAD_SCALE_GROUP || b1 != RAD_SCALE_GROUP) {
            fprintf(stderr, "radiance: qwen35_fp8 refuses weight_block_size [%lld, %lld]. The "
                            "block is %d in both dimensions and is compiled into libr4d as a "
                            "shift, so another width reads the right bytes with the wrong gain.\n",
                    b0, b1, RAD_SCALE_GROUP);
            return RAD_E_UNSUPPORTED;
        }
    }
    return RAD_OK;
#endif
#endif
}

/* The DFlash2 drafter: its geometry, KV group, buffers and block.
 *
 * A second model, not a head: it has its own layer count, head count, feed-forward width, rope
 * base, norm convention and vocabulary claim. Its Geom starts as a copy of the trunk's (n_embd,
 * deployment bounds, rank, wire) and takes everything else from the drafter's config.
 *
 * Nothing is defaulted quietly: a `draft.` config that does not describe a drafter this engine
 * implements is refused by name, because a silently ignored scale factor would only lower
 * acceptance (spec §17). */
static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m, int base_layer) {
    Dflash2MetaOpts o{};
    o.base_layer   = base_layer;
    o.n_taps       = m.n_taps;
#if QWEN35_BF16
    o.prefetch     = ctx->weight_prefetch_off ? 0 : kPfDraftBytes;
    o.src_buf      = m.b_dfsrc;
    o.tok_embd     = m.w_tok;
    o.head_w       = m.w_lm_head;
    o.rerank_bf16  = true;
    o.allow_couple = true;
#else
    o.prefetch     = kPrefetchBytes;
    o.src_buf      = m.b_dfsrc;
    o.tok_embd     = m.w_tok;
    o.head_w       = m.w_lm_head;
    o.short_block  = true;
    o.allow_couple = true;
    o.tree         = &m.tree;
#endif
    RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, ctx, m.g, o, &m.df, &m.dfw, &m.kv_draft));
    m.have_df = true;
    return RAD_OK;
}

/* What a plugin built over this one (a decision model's, arch/readout_w8a8) asks of the trunk.
 * The defaults are this plugin's own graph, unchanged. */
struct TrunkOptions {
    /* Every sequence of a step is a whole prompt, as in a program that declares a pooled output:
     * the full-attention layers attend over the whole prompt both ways (AttnGatedQ::bidir) and the
     * delta net starts each prompt from a zero state (GdnQ::fresh_state). */
    bool whole_prompts = false;
    /* Declare the lm_head, the logits buffer and the MTP head; off for a plugin that declares its
     * own output. */
    bool lm_head = true;
    /* Layers after which the residual stream `x` holds the whole hidden state: no block folds its
     * delta across them into the next block's norm (layer_fold, as at a drafter tap), so a plugin
     * can read and rewrite `x` there. */
    int whole_x[8] = {};
    int n_whole_x  = 0;
    /* A tower `vision_config` names is declared only where the checkpoint ships its weights
     * (VisionTower::declare's gate_weights): decision releases keep a vision config and may drop
     * the tower. */
    bool vision_gated = false;
    /* Read `layer_types` as an explicit schedule instead of requiring `full_attention_interval`
     * regularity (readout models such as d3-edge). */
    bool layer_types_schedule = false;
};

/* The relay's weights and ops, declared after its layer so its buffer lives between the layers. */
static int declare_relay(RadBuilder* b, Model& m) {
    const Geom& g = m.g;
    Names& nm = m.nm;
    RAD_ARCH_TRY(map_copy(b, nm.f("relay.weight"), nm.ckpt("model.language_model.relay.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("relay.bias"), nm.ckpt("model.language_model.relay.bias")));
    m.w_relay   = decl_w(b, nm.f("relay.weight"), RAD_F32, {g.n_embd, g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_relay_b = decl_w(b, nm.f("relay.bias"), RAD_F32, {g.n_embd}, RAD_ACCESS_PER_TOKEN,
                         RAD_SHARD_NONE, grp_model());
    m.b_relay   = decl_b(b, nm.f("relay"), RAD_F32, {g.max_tok, g.n_embd});
    m.op_relay  = rw(b, RAD_OP(b, "gemm_nt_f32",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", g.n_embd),
                                    RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype),
                                    RAD_STR("w_dtype", "f32")),
                         RAD_WEIGHTS(m.w_relay)),
                     {m.b_x}, {m.b_relay});
    m.op_relay_cast = cast_op(b, g.max_tok, g.n_embd, "f32", g.dtype, m.b_relay, m.b_x);
    m.op_relay_bias = rw(b, RAD_OP(b, "table_add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_INT("L", 1), RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(m.w_relay_b)),
                          {m.b_x}, {m.b_x});
    if (!m.w_relay || !m.w_relay_b || !m.b_relay || !m.op_relay || !m.op_relay_cast ||
        !m.op_relay_bias)
        return RAD_E_INVAL;
    rad_note(b, "relay: an f32 affine map of the residual stream after layer %lld",
             (long long)m.relay_layer);
    return RAD_OK;
}

static void step_relay(RadCtx* c, const Model& m, int64_t li, int64_t T) {
    if (li != m.relay_layer) return;
    RAD_ISSUE(c, m.op_relay, brows(m.b_x, T), RAD_W(m.w_relay), brows(m.b_relay, T));
    RAD_ISSUE(c, m.op_relay_cast, brows(m.b_relay, T), brows(m.b_x, T));
    RAD_ISSUE(c, m.op_relay_bias, brows(m.b_x, T), RAD_W(m.w_relay_b), brows(m.b_x, T));
}

static int declare_trunk(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                         const TrunkOptions& opt) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = g_model[rad_build_slot(ctx)];
    if (m.pipe_tbl) rad_dev_free(m.pipe_tbl, RAD_MEM_HOST_PINNED);
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(check_format(meta));
    /* "bf16" is the activation dtype every op but the fp8 linears matches on: norms, rope,
     * attention, delta-net kernels and collectives run on bf16, and E4M3 activations exist only
     * between quant_act_fp8 and the GEMM that reads them. */
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

#if QWEN35_MOE
    if (meta->n_expert <= 0) {
        fprintf(stderr, "radiance: qwen35moe_fp8 needs a routed checkpoint and this one declares "
                        "no experts; that is qwen35\n");
        return RAD_E_UNSUPPORTED;
    }
#else
    if (meta->n_expert > 0) {
        fprintf(stderr, "radiance: " QWEN35_STR(QWEN35_NS) " refuses a checkpoint with %lld "
                        "experts; that is qwen35moe\n", (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }
#endif

    Geom&  g  = m.g;
    Names& nm = m.nm;

    bool have_interval = false;
    const int64_t interval = meta_int2(meta, "qwen35.full_attention_interval",
                                       "full_attention_interval", 4, &have_interval);
    const int64_t nextn    = meta_int2(meta, "qwen35.nextn_predict_layers",
                                       "mtp_num_hidden_layers", 0);
    if (interval <= 0 || nextn < 0 || nextn >= g.n_layer) {
        fprintf(stderr, "radiance: qwen35: full_attention_interval %lld / nextn %lld out of range "
                        "for %lld layers\n",
                (long long)interval, (long long)nextn, (long long)g.n_layer);
        return RAD_E_INVAL;
    }
    if (opt.layer_types_schedule) {
        const char* kinds = meta_text_gets(meta, "layer_types", nullptr);
        if (kinds && *kinds) {
            RAD_ARCH_TRY(parse_layer_kinds("qwen35", kinds, {"full_attention"},
                                           "linear_attention", &m.layer_kind));
            if ((int64_t)m.layer_kind.size() < g.n_layer) {
                fprintf(stderr, "radiance: qwen35: layer_types names %zu layers and the model has "
                                "%lld\n", m.layer_kind.size(), (long long)g.n_layer);
                return RAD_E_UNSUPPORTED;
            }
        }
    } else {
        RAD_ARCH_TRY(check_layer_schedule("qwen35", meta_text_gets(meta, "layer_types", nullptr),
                                          g.n_layer, interval, {"full_attention"}));
    }
    /* Every declared layer is a trunk layer: `mtp_num_hidden_layers` is not part of
     * `num_hidden_layers` in this family. Qwen3.8-27B-FP8 ships layers 0..63 under
     * `model.language_model.layers.N` and its MTP block separately under `mtp.`; subtracting it
     * would drop full-attention layer 63 and silently run a trunk one layer short. */
    m.n_main = g.n_layer;
    m.relay_layer = rad_meta_geti(meta, "relay_after_layer", -1);
    if (m.relay_layer >= m.n_main) {
        fprintf(stderr, "radiance: qwen35: relay_after_layer %lld is past the %lld layers\n",
                (long long)m.relay_layer, (long long)m.n_main);
        return RAD_E_INVAL;
    }
#if !QWEN35_BF16
    const bool calib_requested = ctx->calib_dir && *ctx->calib_dir;
    const bool calib_mtp_layer = QWEN35_W8A8 && !QWEN35_MOE && calib_requested && nextn > 0 &&
        ctx->calib_layer_lo == m.n_main && ctx->calib_layer_hi == m.n_main + 1;
#if !QWEN35_MOE
    const bool calib_trunk_layers = calib_requested &&
        (!ctx->calib_layer_hi || ctx->calib_layer_lo < m.n_main);
#endif
    if (calib_requested && !calib_mtp_layer && ctx->calib_layer_hi > m.n_main) {
        if (nextn > 0)
            fprintf(stderr, "radiance: qwen35: select only the virtual MTP layer for draft-head "
                            "calibration on dense qwen35_w8a8\n");
        else
            fprintf(stderr, "radiance: qwen35: --calib-layers extends past the trunk, with no MTP "
                            "layer to calibrate\n");
        return RAD_E_INVAL;
    }
#endif

    /* Qwen3.5's norms are GemmaRMSNorm, `x_hat * (1 + w)` (vLLM imports GemmaRMSNorm as
     * Qwen3_5RMSNorm). This covers input_layernorm, post_attention_layernorm, the final norm and
     * the q/k head norms, but not the delta net's ssm_norm, a plain RMSNormGated (gains ~0.88).
     * The checkpoint confirms it: layer norm weights of 0.07..0.29 and partly negative q/k norm
     * weights only make sense as `1 + w`. The final norm (0.68..0.96) is ambiguous and follows the
     * reference implementation. */
    g.wadd    = 1.0f;
    g.wadd_qk = 1.0f;
    const float final_wadd = 1.0f;

    m.n_rot = meta_int2(meta, "qwen35.rope.dimension_count", "rope_dimension_count", 0);
    if (m.n_rot <= 0) {
        /* Both spellings occur in this family: Qwen3.8-27B-FP8 states `partial_rotary_factor`
         * at the top level and inside `rope_parameters`, Qwen3.5-0.8B only inside
         * `rope_parameters` (rad-convert flattens nested config with a dot). */
        double prf = rad_meta_getf(meta, "partial_rotary_factor", 0.0);
        if (!(prf > 0.0)) prf = rad_meta_getf(meta, "rope_parameters.partial_rotary_factor", 0.0);
        if (prf > 0.0) m.n_rot = (int64_t)(g.head_dim * prf);
    }
    if (m.n_rot <= 0 || m.n_rot > g.head_dim || (m.n_rot & 1)) {
        fprintf(stderr, "radiance: qwen35: no usable rotary width -- give the container "
                        "qwen35.rope.dimension_count or partial_rotary_factor (head_dim %lld)\n",
                (long long)g.head_dim);
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(yarn_from(g, meta, "", m.n_rot));
    GdnQ::Config& gc = m.gcfg;
    const int64_t n_head_k_all = meta_int2(meta, "qwen35.ssm.group_count",
                                           "linear_num_key_heads", 0);
    const int64_t n_head_v_all = meta_int2(meta, "qwen35.ssm.time_step_rank",
                                           "linear_num_value_heads", 0);
    gc.head_k     = meta_int2(meta, "qwen35.ssm.state_size", "linear_key_head_dim", 0);
    gc.head_v     = meta_int2(meta, "qwen35.ssm.value_head_dim", "linear_value_head_dim", 0);
    gc.conv_width = meta_int2(meta, "qwen35.ssm.conv_kernel", "linear_conv_kernel_dim", 0);
    if (gc.head_v <= 0) {
        const int64_t inner = meta_int2(meta, "qwen35.ssm.inner_size", "linear_inner_size", 0);
        if (inner > 0 && n_head_v_all > 0) gc.head_v = inner / n_head_v_all;
    }
    if (n_head_k_all <= 0 || n_head_v_all <= 0 || gc.head_k <= 0 || gc.head_v <= 0 ||
        gc.conv_width <= 0) {
        fprintf(stderr, "radiance: qwen35: the container does not describe the linear layers "
                        "(key heads %lld, value heads %lld, key width %lld, value width %lld, "
                        "conv width %lld)\n",
                (long long)n_head_k_all, (long long)n_head_v_all, (long long)gc.head_k,
                (long long)gc.head_v, (long long)gc.conv_width);
        return RAD_E_INVAL;
    }
    gc.chunk = 64;

    int s;
    if ((s = divide_or_fail(n_head_k_all, g.world, "linear_num_key_heads",   &gc.n_head_k)) < 0)
        return s;
    if ((s = divide_or_fail(n_head_v_all, g.world, "linear_num_value_heads", &gc.n_head_v)) < 0)
        return s;

    const int64_t q_dim    = g.q_dim();
    const int64_t kv_dim   = g.kv_dim();
    const int64_t v_dim    = gc.v_dim();
    const int64_t conv_dim = gc.conv_dim();

    /* ---- the three KV groups. The attention cache is bf16 by default; `kv_dtype` follows it.
     *
     * --kv-cache-dtype i8 makes it the int8 cache (abi/rad_builder.h): K and V as int8 codes
     * with one f16 scale each per token and head, half the bf16 cache's bytes. The cache is paid
     * only by the 16 attention layers; the 48 delta-net layers carry fixed-size state. At eight
     * sequences of 16k the bf16 cache is 8.6 GB of reads per step, most of the cost of depth at
     * that concurrency, and int8 halves it along with each sequence's KV pool footprint.
     *
     * Off by default because it changes the model's output slightly. The core sizes a page from
     * the group's dtype, and the drafter's cache takes the same dtype (declare_dflash2).
     *
     * --kv-cache-dtype i6r / i4r is the rotated int6 / int4 cache (abi/rad_kv_i4r.h), as
     * qwen4exp_fp8 serves it: the rows (libr4d, libhalo, libr3d) are at head_dim 256 with 4-token
     * pages and four, six, eight or twelve queries a KV head. The 27B's 24 heads over 4 KV heads
     * are six a KV head at tp 1 and 2, and a 9B's 16 over 4 are four, so their attention layers
     * and the MTP head page at 4 tokens under it; any other geometry is refused here, by name. A
     * DFlash2 drafter's own cache keeps int8 (drafter_kv_group). */
    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype_i4r(ctx, RAD_BF16);
    if ((fd.dtype == RAD_I4R || fd.dtype == RAD_I6R) &&
        (g.head_dim != 256 ||
         (g.gqa() != 4 && g.gqa() != 6 && g.gqa() != 8 && g.gqa() != 12))) {
        fprintf(stderr, "radiance: --kv-cache-dtype %s: the rotated cache's attention rows are at "
                        "head_dim 256 with four, six, eight or twelve queries a KV head, this model's are %lld "
                        "and %lld; i8 is the 8-bit cache\n",
                fd.dtype == RAD_I6R ? "i6r" : "i4r", (long long)g.head_dim, (long long)g.gqa());
        return RAD_E_UNSUPPORTED;
    }
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
    /* The op parameter must use the spelling the rows band on, which is rad_dtype_name's. */
    g.kv_dtype = rad_dtype_name(fd.dtype);

    /* The SSM state cache is f32, or f16 under --state-cache-dtype f16 (RadBuildCtx::state_dtype).
     *
     * State reads and writes dominate the two GDN kernels: one [128,128] state is 64 KiB at f32,
     * and a step reads a sequence's state and writes it back (under the anchor form once, whatever
     * the draft depth). libr4d compiles both widths (`SDT`, from the cache's dtype); the f16
     * round trip is ~5e-4 relative (elements are O(0.1)). f16 halves the state pool, its host
     * checkpoints and the state traffic, and changes the generated text, so f32 is the default. */
    RadKVGroupDecl sd{};
    sd.kind         = RAD_KV_LINEAR;
#if QWEN35_BF16
    sd.dtype        = RAD_F32;
#else
    sd.dtype        = ctx->state_dtype == RAD_F16 ? RAD_F16 : RAD_F32;
    if (sd.dtype == RAD_F16) rad_note(b, "GDN state cache f16 (--state-cache-dtype f16)");
#endif
    sd.n_head_kv    = gc.n_head_v;
    sd.state_dim[0] = gc.head_v;
    sd.state_dim[1] = gc.head_k;
    m.kv_state = rad_decl_kv_group(b, nm.f("kv_gdn_state"), &sd);

    RadKVGroupDecl cd{};
    cd.kind       = RAD_KV_CONV;
    cd.dtype      = RAD_BF16;
    cd.n_head_kv  = 2 * gc.n_head_k + gc.n_head_v;
    cd.head_dim   = gc.head_k;
    cd.conv_width = gc.conv_width;
    m.kv_conv = rad_decl_kv_group(b, nm.f("kv_gdn_conv"), &cd);
    if (!m.kv_full || !m.kv_state || !m.kv_conv) return RAD_E_INVAL;

#if QWEN35_W8A8
    /* ---- the trunk's stored format, read from the first delta-net layer's input projection as
     * qwen4exp_fp8 reads its own: the activations below carry an int8 code pair only for an int8
     * trunk, and this build serves only the rotated one its descriptor names. The probe maps the
     * weight through the layer's own LinearQ, which then does not map it again; the resize
     * before the layer loop keeps the layers sized here. */
    m.layers.resize((size_t)m.n_main);
    for (int64_t l = 0; l < m.n_main; ++l) {
        if (layer_is_full(m, l, interval)) continue;
        const char* pre = "model.language_model.layers";
        RAD_ARCH_TRY(m.layers[(size_t)l].gdn.in.probe(
            b, nm, g, nm.f("blk.%lld.ssm_inz", (long long)l),
            { nm.ckpt("%s.%lld.linear_attn.in_proj_qkv.weight", pre, (long long)l),
              nm.ckpt("%s.%lld.linear_attn.in_proj_z.weight", pre, (long long)l) }));
        RadEncoding enc{};
        m.trunk_i8 = weight_enc(b, nm.f("blk.%lld.ssm_inz.weight", (long long)l), &enc) &&
                     (linear_is_w8h(enc) || linear_is_wnh(enc));
        if (m.trunk_i8) m.trunk_g8 = linear_w8h_group(enc);
        break;
    }
    if (!m.trunk_i8) {
        fprintf(stderr, "radiance: qwen35_w8a8 serves a rotated int8 trunk (i8 codes with a bf16 "
                        "scale a [1 x 128], /fwht128), and this container's first delta-net input "
                        "projection is not one; convert with "
                        "data/recipes/q38-27b-w8a8-df2.recipe\n");
        return RAD_E_DTYPE;
    }
#endif

#if QWEN35_BF16
    m.b_x       = decl_b(b, nm.f("x"),         g.act_dtype, {g.max_tok, g.n_embd});
    m.a_h.x     = decl_b(b, nm.f("h"),         g.act_dtype, {g.max_tok, g.n_embd});
    m.b_qg      = decl_b(b, nm.f("attn_qg"),   g.act_dtype, {g.max_tok, g.n_head, 2 * g.head_dim});
    m.b_k       = decl_b(b, nm.f("attn_k"),    g.act_dtype, {g.max_tok, kv_dim});
    m.b_v       = decl_b(b, nm.f("attn_v"),    g.act_dtype, {g.max_tok, kv_dim});
    m.b_q       = decl_b(b, nm.f("attn_q"),    g.act_dtype, {g.max_tok, q_dim});
    /* Keep sigmoid(gate) in f32 until multiplied into attn_out, matching fused_sigmoid_mul (and
     * silu_mul / gdn_gated_rmsnorm) instead of rounding the sigmoid to bf16 first. */
    m.b_gate    = decl_b(b, nm.f("attn_gate"), RAD_F32,     {g.max_tok, q_dim});
    m.a_attn.x  = decl_b(b, nm.f("attn_out"),  g.act_dtype, {g.max_tok, q_dim});
    m.a_in.x    = decl_b(b, nm.f("gdn_in"),    g.act_dtype, {g.max_tok, gc.in_dim()});
    m.b_z       = decl_b(b, nm.f("gdn_z"),     g.act_dtype, {g.max_tok, v_dim});
    m.b_gq      = decl_b(b, nm.f("gdn_q"),     g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gk      = decl_b(b, nm.f("gdn_k"),     g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gv      = decl_b(b, nm.f("gdn_v"),     g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});
    m.b_gdec    = decl_b(b, nm.f("gdn_g"),     RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_beta    = decl_b(b, nm.f("gdn_beta"),  RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_kkt     = decl_b(b, nm.f("gdn_kkt"),   RAD_BF16,    {g.max_tok, gc.n_head_v, gc.chunk});
    m.a_go.x    = decl_b(b, nm.f("gdn_o"),     g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});
    m.b_gate_up = decl_b(b, nm.f("gate_up"),   g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.a_ffn.x   = decl_b(b, nm.f("ffn"),       g.act_dtype, {g.max_tok, g.n_ff});
#else
    /* ---- activation buffers. Every activation that feeds a GEMM has an fp8 copy: an E4M3 plane
     * of the same shape and an f32 scale plane with one column per 128. They are transients that
     * liveness analysis can share, but not free: the largest, `ffn`'s, is 8192 x 17408 bytes
     * (143 MiB) beside its 285 MiB bf16 buffer. */
    m.b_x       = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.a_h.x     = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
    RAD_ARCH_TRY(m.a_h.declare_qs(b, nm, g, "h", g.n_embd, 0, m.trunk_i8, true,
                                   m.trunk_g8));

    m.b_qg      = decl_b(b, nm.f("attn_qg"),  g.act_dtype, {g.max_tok, g.n_head, 2 * g.head_dim});
    m.b_k       = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_v       = decl_b(b, nm.f("attn_v"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_q       = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.a_attn.x  = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});
    /* The rope table, shared by all sixteen attention layers (same positions, same theta). Only
     * the rows a step names are written. One row per absolute position, past `max_ctx` by the
     * speculative window (rope_table_rows), because the fused kernel indexes it by absolute
     * position. f32, so the fused rotation uses the same cosines `rope` computes.
     *
     * PERSIST: its rows outlive the step that wrote them, and it is read across the whole step, so
     * it must not share storage with transients. */
    m.b_rope_cs = decl_b(b, nm.f("rope_cs"), RAD_F32, {rope_table_rows(g), m.n_rot},
                         RAD_BUF_PERSIST);
    RAD_ARCH_TRY(m.a_attn.declare_qs(b, nm, g, "attn_out", q_dim, 0, m.trunk_i8, true,
                                   m.trunk_g8));

    /* `gdn_in` is conv_dim + v_dim, not in_dim: a and b have their own buffer because the
     * checkpoint keeps them bf16, while the fp8 output gate is the tail of this one
     * (rad_block_gdn_q.h). The convolution input and the gate are column views of it. */
    m.a_in.x    = decl_b(b, nm.f("gdn_in"),   g.act_dtype, {g.max_tok, conv_dim + v_dim});
    RAD_ARCH_TRY(m.a_in.declare_qs(b, nm, g, "gdn_in", conv_dim + v_dim));
    m.b_ab      = decl_b(b, nm.f("gdn_ab"),   g.act_dtype, {g.max_tok, gc.ab_dim()});
    m.b_gq      = decl_b(b, nm.f("gdn_q"),    g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gk      = decl_b(b, nm.f("gdn_k"),    g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gv      = decl_b(b, nm.f("gdn_v"),    g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});
    m.b_gdec    = decl_b(b, nm.f("gdn_g"),    RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_beta    = decl_b(b, nm.f("gdn_beta"), RAD_F32,     {g.max_tok, gc.n_head_v});
    /* bf16, not f32: gdn_kkt_solve writes this plane as `unsigned short*` and gdn_chunk_scan
     * reads it the same way. libref reads the declared dtype and is correct either way, so a wrong
     * declaration would not show up on the host path. */
    m.b_kkt     = decl_b(b, nm.f("gdn_kkt"),  RAD_BF16,    {g.max_tok, gc.n_head_v, gc.chunk});
    /* Rank 3, as libr4d's scan and recurrent kernels require; the quantiser reads dim 0 as the
     * row. */
    m.a_go.x    = decl_b(b, nm.f("gdn_o"),    g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});
    RAD_ARCH_TRY(m.a_go.declare_qs(b, nm, g, "gdn_o", v_dim, 0, m.trunk_i8, true,
                                   m.trunk_g8));

#if QWEN35_MOE
    /* ---- the routing geometry, read here so a refusal names the container's key. `n_ff` is
     * already the per-rank expert width: rad-convert falls `intermediate_size` back to
     * `moe_intermediate_size` and geom_from divided it by world_size.
     *
     * The expert count is not divided. Every rank holds every expert and routes every token the
     * same way; tensor parallelism splits each expert's intermediate width. */
    {
        MoeQ::Config& mc = m.moecfg;
        mc.n_expert = meta->n_expert;
        mc.top_k    = meta->n_expert_used > 0 ? meta->n_expert_used
                                              : meta_int2(meta, "qwen35.expert_used_count",
                                                          "num_experts_per_tok", 0);
        mc.n_ff_exp = g.n_ff;
        /* `norm_topk_prob` defaults to true in this family (Qwen2-MoE onward). Without it the
         * top-k weights of a softmax over 256 experts sum to roughly 0.4 here, shrinking every
         * routed contribution by more than half. */
        mc.norm_topk = (int)meta_int2(meta, "qwen35.expert_weights_norm", "norm_topk_prob", 1);
        const int64_t sh_all = meta_int2(meta, "qwen35.expert_shared_feed_forward_length",
                                         "shared_expert_intermediate_size", 0);
        if (sh_all > 0) {
            int s2;
            if ((s2 = divide_or_fail(sh_all, g.world, "shared_expert_intermediate_size",
                                     &mc.n_ff_shared)) < 0) return s2;
        }
        /* The pass height. 2048 is the prefill chunk this family runs at, so the shipped
         * configuration is one pass; a deployment with a larger chunk slices rather than carrying
         * top_k times a whole chunk of expert intermediates. */
        const int64_t moe_rows = 2048;
        mc.rows = g.max_tok < moe_rows ? g.max_tok : moe_rows;
        if (mc.top_k <= 0 || mc.top_k > mc.n_expert) {
            fprintf(stderr, "radiance: qwen35moe: top_k %lld is not in [1, %lld]; the container "
                            "must give num_experts_per_tok\n",
                    (long long)mc.top_k, (long long)mc.n_expert);
            return RAD_E_INVAL;
        }
        /* GPTQ calibration run (MoeQ::Config::calib), on when the output directory is set. */
        mc.calib = calib_dir() != nullptr ? 1 : 0;
        /* Each rank holds a width slice of every expert (n_ff is per rank), so its down
         * projection's Hessian would be of the slice, without the cross terms between slices. */
        if (mc.calib && g.world > 1) {
            fprintf(stderr, "radiance: qwen35moe: calibration (RADIANCE_CALIB_DIR) runs at one "
                            "rank; at %d ranks each holds a slice of every expert's width, and "
                            "the down projection's Hessian would be of the slice\n", g.world);
            return RAD_E_UNSUPPORTED;
        }
        /* The experts' stored format, read from layer 0's first expert as qwen4exp does, so a
         * container with four-bit experts is served in that format. */
        {
            MoeQ::Src ps{};
            RAD_ARCH_TRY(moe_expert_sources(b, nm, "format",
                                            "model.language_model.layers.0.mlp.experts", &ps));
            RAD_ARCH_TRY(MoeQ::probe(b, nm, 0, ps, &mc));
        }
        if (mc.expert_bf16) {
            fprintf(stderr, "radiance: qwen35moe: plain bf16 experts are not served by this "
                            "plugin; convert with a quantising recipe\n");
            return RAD_E_UNSUPPORTED;
        }
    }
    {
        /* The step's height for everything with one row per token, and a pass's height only for
         * the four planes with one row per (token, slot); see the rule at rad_block_moe_q.h,
         * Wire. */
        const MoeQ::Config& mc = m.moecfg;
        const int64_t R = g.max_tok, K = mc.rows * mc.top_k;
        m.b_rlogits = decl_b(b, nm.f("moe_logits"), g.act_dtype, {R, mc.n_expert});
        m.b_eids    = decl_b(b, nm.f("moe_ids"),    RAD_I32,     {R, mc.top_k});
        m.b_ew      = decl_b(b, nm.f("moe_w"),      g.act_dtype, {R, mc.top_k});
        m.b_sorted  = decl_b(b, nm.f("moe_sorted"), RAD_I32,     {K});
        m.b_eoff    = decl_b(b, nm.f("moe_off"),    RAD_I32,     {mc.n_expert + 1});
        /* PERSIST: the histogram's only reader is rad_route_report, not a declared op, so
         * liveness would see it dead as soon as moe_scatter wrote it. */
        m.b_ecnt    = decl_b(b, nm.f("moe_cnt"),    RAD_I32,     {mc.n_expert},
                             RAD_BUF_PERSIST);
        m.b_egu     = decl_b(b, nm.f("moe_gate_up"), g.act_dtype, {K, 2 * mc.n_ff_exp});
        m.a_eff.x   = decl_b(b, nm.f("moe_ffn"),    g.act_dtype, {K, mc.n_ff_exp});
        if (m.trunk_i8) {
            /* An int8 trunk's routed arm is int8 throughout: the gated product's rotated codes
             * at one scale a 128 of K, an expert's width a rank being whole 128s and not always
             * whole 256s (MoeQ::a8). */
            m.a_eff.g8 = RAD_SCALE_GROUP;
            m.a_eff.q8 = decl_b(b, nm.f("moe_ffn.q8"), RAD_I8,  {K, mc.n_ff_exp});
            m.a_eff.s8 = decl_b(b, nm.f("moe_ffn.s8"), RAD_F32, {K, scale_groups(mc.n_ff_exp)});
            m.a_eff.q8_fed = m.a_eff.q8_rot = true;
        } else {
            m.a_eff.q   = decl_b(b, nm.f("moe_ffn.q"),  RAD_F8E4M3,  {K, mc.n_ff_exp});
            m.a_eff.s   = decl_b(b, nm.f("moe_ffn.s"),  RAD_F32,
                                {K, scale_groups(mc.n_ff_exp)});
        }
        m.b_edn     = decl_b(b, nm.f("moe_down"),   g.act_dtype, {K, g.n_embd});
        if (mc.n_ff_shared > 0) {
            m.b_emoe  = decl_b(b, nm.f("moe_out"),   g.act_dtype, {R, g.n_embd});
            m.b_sgu   = decl_b(b, nm.f("shexp_gate_up"), g.act_dtype, {R, 2 * mc.n_ff_shared});
            m.a_sff.x = decl_b(b, nm.f("shexp_ffn"),     g.act_dtype, {R, mc.n_ff_shared});
            if (m.trunk_i8) {
                /* The shared expert's down projection is a trunk linear, and its input's codes
                 * take the group its own weight is stored at, read from layer 0's through that
                 * layer's own LinearQ (which then maps it once): a recipe keeps it at a 128
                 * where a rank's share of its width is not whole 256s. */
                LinearQ& sd = m.layers[0].mlp.sh_down;
                /* MoeQ's own probe is skipped once this one has mapped the weight. */
                const std::string sd_src =
                    nm.ckpt("model.language_model.layers.0.mlp.shared_expert.down_proj.weight");
                RAD_ARCH_TRY(sd.probe(b, nm, g, nm.f("blk.0.ffn_down_shexp"),
                                      { sd_src.c_str() }));
                /* The weight's own group, so a group-128 shared shard need not be divisible
                 * by the trunk's 256. */
                const int64_t sg = sd.probed_i8 ? sd.probed_g8 : m.trunk_g8;
                RAD_ARCH_TRY(m.a_sff.declare_pair(b, nm, g, "shexp_ffn", mc.n_ff_shared, R, true,
                                                  sg, "gated_had_quant_i8g"));
            } else {
            m.a_sff.q = decl_b(b, nm.f("shexp_ffn.q"),   RAD_F8E4M3,  {R, mc.n_ff_shared});
            m.a_sff.s = decl_b(b, nm.f("shexp_ffn.s"),   RAD_F32,
                              {R, scale_groups(mc.n_ff_shared)});
            }
            m.b_sout  = decl_b(b, nm.f("shexp_out"),     g.act_dtype, {R, g.n_embd});
            m.b_sgate = decl_b(b, nm.f("shexp_gate"),    g.act_dtype, {R, 1});
        }
        /* The experts' rotated copy of the block input. An int8 trunk whose norms write rotated
         * int8 codes (below) needs none: the experts read `h`'s own. Where they do not (the CPU
         * kernels), had_quant_act_i8g writes this one at a scale a 128. */
        const bool h_fed = m.trunk_i8 && rad_op_declared(b, "rmsnorm_had_quant_i8g") &&
                           (g.world != 2 || rad_op_declared(b, "ar_rmsnorm_had_quant_i8g"));
        if (m.trunk_i8 && !h_fed) {
            RAD_ARCH_TRY(m.a_hr.declare_qs(b, nm, g, "moe_hr", g.n_embd, 0, true, false,
                                           RAD_SCALE_GROUP));
            m.a_hr.q8_fed = m.a_hr.q8_rot = true;
        } else if (mc.expert_rot && !m.trunk_i8) {
            RAD_ARCH_TRY(m.a_hr.declare_qs(b, nm, g, "moe_hr", g.n_embd));
        }
    }
#else
    m.b_gate_up = decl_b(b, nm.f("gate_up"),  g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.a_ffn.x   = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    RAD_ARCH_TRY(m.a_ffn.declare_qs(b, nm, g, "ffn", g.n_ff, 0, m.trunk_i8, true,
                                   m.trunk_g8));
#endif

#if QWEN35_W8A8
    /* ---- the rotated trunk's quantisers in their producers. Every reader of `h`'s codes is a
     * rotated int8 projection (q, k, v; the delta net's qkv|z; gate_up), and of `ffn`'s the down
     * projection, so where libr4d serves the `_had_quant_i8g` forms the norms and the gated
     * product write had_quant_act_i8g's codes themselves (ActQ::q8_rot) and those projections
     * declare no quantiser: one launch for q, k and v instead of three, and none before down. The
     * codes are the same bytes. Where the forms are not declared (the CPU kernels), each
     * projection quantises its own input from the bf16 plane, as before. */
    if (rad_op_declared(b, "rmsnorm_had_quant_i8g") &&
        (g.world != 2 || rad_op_declared(b, "ar_rmsnorm_had_quant_i8g")))
        m.a_h.q8_fed = m.a_h.q8_rot = true;
#if !QWEN35_MOE
    if (rad_op_declared(b, "gated_had_quant_i8g")) m.a_ffn.q8_fed = m.a_ffn.q8_rot = true;
#endif
    /* The delta net's output likewise, from the decode conv fold's epilogue
     * (gdn_conv_recurrent_update_had) and had_quant_act_i8g on the other rows (GdnQ::q_o). */
    if (rad_op_declared(b, "gdn_conv_recurrent_update_had") && rad_op_declared(b, "had_quant_act_i8g"))
        m.a_go.q8_fed = m.a_go.q8_rot = true;
    /* And the gated attention's output, from its gate (gate_had_quant_i8g). */
    if (rad_op_declared(b, "gate_had_quant_i8g") && rad_op_declared(b, "had_quant_act_i8g"))
        m.a_attn.q8_fed = m.a_attn.q8_rot = true;
#endif
#endif

    if (opt.lm_head)
        m.b_hout = decl_b(b, nm.f("h_out"),   g.act_dtype, {g.max_logit_rows, g.n_embd});

    /* The auxiliary taps, only when the container carries the drafter and the deployment
     * speculates: one residual stream per tap, 100 MiB at a 2048-token chunk and five taps. `cast`
     * does the copy into a column slice (libr4d/r4d_rows.cpp). */
    if (ctx->max_spec > 0) {
        const char* da = rad_meta_gets(meta, "draft.architectures", "");
        if (da && std::strstr(da, "DFlash")) {
            m.n_taps = parse_layer_ids(
                rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr),
                m.n_main, m.tap_layer, Model::MAX_TAPS);
            if (m.n_taps > 0) {
                m.b_dfsrc = decl_b(b, nm.f("dflash_src"), g.act_dtype,
                                   {g.max_tok, (int64_t)m.n_taps * g.n_embd});
                m.op_tap = cast_op(b, g.max_tok, g.n_embd, g.dtype, g.dtype, m.b_x, m.b_dfsrc);
            }
        }
    }
    if (opt.lm_head) {
        m.b_logits = decl_b(b, nm.f("logits"), RAD_F32,     {g.max_logit_rows, g.n_vocab});
        RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));
    }

    /* ---- vocabulary edges. The embedding is bf16. The lm_head is declared at its codes' dtype
     * (bf16 as shipped, or block fp8 where the recipe made it so; the widest GEMM at half the
     * bytes), selecting the logits kernel for that encoding.
     *
     * Both are row-sharded with the vocabulary; replicating one would put 248320 x 5120 bf16
     * (2.43 GiB) on every rank, at the expense of KV cache. `embed_lookup` takes a `vocab_offset`:
     * a rank gathers the ids in its slice and writes zero rows for the rest, and the all_reduce
     * below sums the ranks into x.
     *
     * The name maps come first, since they are how the checkpoint is queried for each weight. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("model.language_model.norm.weight")));
    if (opt.lm_head)
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                                  nm.ckpt("model.language_model.embed_tokens.weight")));

#if QWEN35_BF16
    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    if (opt.lm_head)
        m.w_lm_head = decl_w(b, nm.f("output.weight"),
                             weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                             {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
#else
    /* A table stored on the int8 grid (int8 or narrower codes and a bf16 scale per row and 128
     * columns) is declared over all its planes at the codes' dtype; embed_lookup's IQR gather
     * (libr4d embed_lookup_iqr) reads the codes where they are held and decodes the rows it
     * gathers. */
    {
        RadEncoding te{};
        const bool q = weight_enc(b, nm.f("token_embd.weight"), &te) && !rad_enc_is(&te, "plain");
        m.w_tok = q ? decl_view(b, nm.f("token_embd.weight"), nullptr, nullptr, te.plane[0].dtype,
                                {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model())
                    : decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                             RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    }
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    /* A vocabulary-weighted head, where the model holds one in place of output.weight: the rows
     * sorted by their token's probability into classes of one computed-trellis width each,
     * `output.k<B>.weight`, with `output.k<B>.ids` [rows, 1] each row's vocabulary id, and
     * `output.vrow` [n_vocab, 1] the inverse (each id's class width and row). Each class is
     * row-sharded like any lm_head, the converter keeping an id's row among its rank's rows
     * (libr4d's logits_gemm_vocab). */
    for (int B = 7; B >= 2 && opt.lm_head; --B) {
        const char* wn = nm.f("output.k%d.weight", B);
        RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt("lm_head.k%d.weight", B)));
        RadEncoding e{};
        int64_t shp[RAD_MAX_RANK] = {};
        if (rad_weight_encoding(b, wn, &e, shp, nullptr) != RAD_OK) continue;
        if (m.n_vcls == Model::MAX_VCLS || shp[0] % (256 * g.world) || shp[1] != g.n_embd) {
            fprintf(stderr, "radiance: '%s' is not a head class this build reads (at most %d "
                            "classes, rows a multiple of 256 a rank)\n", wn, (int)Model::MAX_VCLS);
            return RAD_E_SHAPE;
        }
        const int64_t n = shp[0] / g.world;
        const int k = m.n_vcls++;
        m.w_vw[k] = decl_view(b, wn, nullptr, "codes,trellis,trellis.mad", e.plane[0].dtype,
                              {n, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        m.w_vs[k] = decl_view(b, nm.f("output.k%d.scale", B), wn,
                              rad_enc_plane(&e, "scale.col") ? "scale,scale.col" : "scale",
                              RAD_F32, {n, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        const char* in = nm.f("output.k%d.ids", B);
        RAD_ARCH_TRY(map_copy(b, in, nm.ckpt("lm_head.k%d.ids", B)));
        m.w_vi[k] = decl_w(b, in, RAD_I32, {n, 1}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        m.vcls_rows[k] = n;
    }
    if (m.n_vcls) {
        RAD_ARCH_TRY(map_copy(b, nm.f("output.vrow"), nm.ckpt("lm_head.vrow")));
        m.w_vrow = decl_w(b, nm.f("output.vrow"), RAD_I32, {g.n_vocab, 1}, RAD_ACCESS_VOCAB,
                          RAD_SHARD_ROW, grp_model());
    } else if (opt.lm_head) {
        /* A head stored in a retired format (block fp8, MXFP4) has no logits_gemm form on the
         * card; refuse it by name here rather than at placement, whose refusal names the tier. */
        const char* hn = nm.f("output.weight");
        RadEncoding he{};
        int64_t hs[RAD_MAX_RANK] = {};
        if (rad_weight_encoding(b, hn, &he, hs, nullptr) == RAD_OK)
            if (const char* gone = linear_retired(he)) return linear_refuse_retired(hn, gone);
        /* Row-sharded with the vocabulary: g.n_vocab is this rank's share (rad_arch.h). */
        m.w_lm_head = decl_w(b, nm.f("output.weight"),
                             weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                             {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    }
#endif

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.w_tok)),
                    {}, {m.b_x});
    /* The encoder's rows overwrite the lookup before its reduction, which layer 0's norm folds
     * in at two ranks, so this is the only place for them (see MediaRows). */
    m.media = VisionTower::present(meta) && ctx->max_enc_patches > 0;
    if (m.media) RAD_ARCH_TRY(m.mrows.declare(b, g.max_tok, g.n_embd, m.b_x));
#if QWEN35_BF16
    if (g.world > 1)
        m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);

    AttnGatedQ::Wire aw{};
    aw.x = m.b_x; aw.h = m.a_h; aw.qg = m.b_qg; aw.k = m.b_k; aw.v = m.b_v;
    aw.q = m.b_q; aw.gate = m.b_gate; aw.attn = m.a_attn;

    GdnQ::Wire gw{};
    gw.x = m.b_x; gw.h = m.a_h; gw.in = m.a_in; gw.z = m.b_z;
    gw.q = m.b_gq; gw.k = m.b_gk; gw.v = m.b_gv;
    gw.gdec = m.b_gdec; gw.beta = m.b_beta; gw.kkt = m.b_kkt; gw.o = m.a_go;

    Ffn::Wire mw{};
    mw.x = m.b_x; mw.h = m.a_h; mw.gate_up = m.b_gate_up; mw.ffn = m.a_ffn;

    RAD_ARCH_TRY(m.calib.begin(b, nm, g, ctx, m.n_main, g.n_ff * g.world,
                               std::max({ g.n_embd, q_dim * g.world, v_dim * g.world,
                                          g.n_ff * g.world })));
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    const rad_buf row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, ctx->cvec);
    const bool fold_ar = g.world == 2 && rad_op_declared(b, "ar_rmsnorm") && !m.calib.on &&
                         !m.b_proj_on;
    m.layers.resize((size_t)m.n_main);
    for (int64_t l = 0; l < m.n_main; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.full = layer_is_full(m, l, interval) ? 1 : 0;
        lay.attn.bf16_pack = lay.gdn.bf16_pack = lay.mlp.bf16_pack = true;
        /* The drafter's taps and the plugin's whole-`x` layers (TrunkOptions) both end a fold. */
        int fold_at[Model::MAX_TAPS + 9];
        int n_fold_at = 0;
        for (int t = 0; t < m.n_taps; ++t) fold_at[n_fold_at++] = m.tap_layer[t];
        for (int t = 0; t < opt.n_whole_x; ++t) fold_at[n_fold_at++] = opt.whole_x[t];
        if (m.relay_layer >= 0) fold_at[n_fold_at++] = (int)m.relay_layer;
        const LayerFold f = fold_ar ? layer_fold(g, l, m.n_main, fold_at, n_fold_at, false)
                                    : LayerFold{};
        lay.attn.bidir = lay.gdn.fresh_state = opt.whole_prompts;
        const bool mix_fold = fold_ar && f.mix_fold;
        const char* pre = "model.language_model.layers";
        if (lay.full) {
            AttnGatedQ::Src as{};
            as.norm   = nm.ckpt("%s.%lld.input_layernorm.weight",     pre, (long long)l);
            as.qg     = nm.ckpt("%s.%lld.self_attn.q_proj.weight",    pre, (long long)l);
            as.k      = nm.ckpt("%s.%lld.self_attn.k_proj.weight",    pre, (long long)l);
            as.v      = nm.ckpt("%s.%lld.self_attn.v_proj.weight",    pre, (long long)l);
            as.q_norm = nm.ckpt("%s.%lld.self_attn.q_norm.weight",    pre, (long long)l);
            as.k_norm = nm.ckpt("%s.%lld.self_attn.k_norm.weight",    pre, (long long)l);
            as.o      = nm.ckpt("%s.%lld.self_attn.o_proj.weight",    pre, (long long)l);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as,
                                          mix_fold, !fold_ar, mix_fold ? kArAny : kArNone,
                                          fold_ar));
        } else {
            GdnQ::Src gs{};
            gs.norm     = nm.ckpt("%s.%lld.input_layernorm.weight",         pre, (long long)l);
            gs.in_qkv   = nm.ckpt("%s.%lld.linear_attn.in_proj_qkv.weight", pre, (long long)l);
            gs.in_a     = nm.ckpt("%s.%lld.linear_attn.in_proj_a.weight",   pre, (long long)l);
            gs.in_b     = nm.ckpt("%s.%lld.linear_attn.in_proj_b.weight",   pre, (long long)l);
            gs.in_z     = nm.ckpt("%s.%lld.linear_attn.in_proj_z.weight",   pre, (long long)l);
            gs.conv1d   = nm.ckpt("%s.%lld.linear_attn.conv1d.weight",      pre, (long long)l);
            gs.a_log    = nm.ckpt("%s.%lld.linear_attn.A_log",              pre, (long long)l);
            gs.dt_bias  = nm.ckpt("%s.%lld.linear_attn.dt_bias",            pre, (long long)l);
            gs.out_norm = nm.ckpt("%s.%lld.linear_attn.norm.weight",        pre, (long long)l);
            gs.out      = nm.ckpt("%s.%lld.linear_attn.out_proj.weight",    pre, (long long)l);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_state));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_conv));
            RAD_ARCH_TRY(lay.gdn.declare(b, nm, g, gc, (int)l, m.kv_state, m.kv_conv, gw, gs,
                                         mix_fold, !fold_ar, mix_fold ? kArAny : kArNone,
                                         fold_ar));
        }
        if (m.calib.records(l)) {
            const std::string L = std::string(pre) + "." + std::to_string(l);
            lay.cs_in = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".input",
                                      lay.full ? L + ".self_attn.q_proj," + L + ".self_attn.k_proj," + L + ".self_attn.v_proj"
                                               : L + ".linear_attn.in_proj_qkv," + L + ".linear_attn.in_proj_z," +
                                                 L + ".linear_attn.in_proj_a," + L + ".linear_attn.in_proj_b",
                                      m.a_h.x, g.n_embd, g.n_embd));
            lay.cs_o = (int)m.calib.sites.size();
            if (lay.full)
                RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".self_attn.o_proj.input", L + ".self_attn.o_proj",
                                          m.a_attn.x, q_dim, q_dim * g.world));
            else
                RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".linear_attn.out_proj.input", L + ".linear_attn.out_proj",
                                          m.a_go.x, v_dim, v_dim * g.world));
        }
        Ffn::Src ms{};
        ms.norm = nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l);
        ms.gate = nm.ckpt("%s.%lld.mlp.gate_proj.weight",            pre, (long long)l);
        ms.up   = nm.ckpt("%s.%lld.mlp.up_proj.weight",              pre, (long long)l);
        ms.down = nm.ckpt("%s.%lld.mlp.down_proj.weight",            pre, (long long)l);
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, fold_ar, !fold_ar || f.mlp_add,
                                     fold_ar ? kArAny : kArNone, fold_ar && f.mlp_ar_out));
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long)l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1, 0, row_gates));
        if (l == m.relay_layer) RAD_ARCH_TRY(declare_relay(b, m));
        if (m.calib.records(l)) {
            const std::string L = std::string(pre) + "." + std::to_string(l);
            lay.cs_mlp = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".post_attention.input",
                                      L + ".mlp.gate_proj," + L + ".mlp.up_proj", m.a_h.x, g.n_embd, g.n_embd));
            lay.cs_down = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".mlp.down_proj.input", L + ".mlp.down_proj",
                                      m.a_ffn.x, g.n_ff, g.n_ff * g.world));
        }
    }
    int64_t n_pf = 0;
    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        auto read = [&](rad_weight w, int64_t want, int64_t n, int64_t k) {
            const rad_op op = decl_prefetch(b, w, std::min(want, n * k));
            n_pf += op != 0;
            return op;
        };
        for (int64_t l = 0; l < m.n_main; ++l) {
            Layer& lay = m.layers[(size_t)l];
            const rad_op gu = read(lay.mlp.gate_up.w, kPfGateUpBytes, 2 * g.n_ff, g.n_embd);
            if (lay.full) { lay.attn.op_pf = gu; lay.attn.pf_w = lay.mlp.gate_up.w; }
            else          { lay.gdn.op_pf  = gu; lay.gdn.pf_w  = lay.mlp.gate_up.w; }
            if (l + 1 < m.n_main) {
                const Layer& nx = m.layers[(size_t)l + 1];
                lay.mlp.pf_w  = nx.full ? nx.attn.qg.w : nx.gdn.in.w;
                lay.mlp.op_pf = read(lay.mlp.pf_w, kPfNextBytes,
                                     nx.full ? 2 * g.q_dim() : gc.in_dim(), g.n_embd);
            } else if (m.w_lm_head) {
                lay.mlp.pf_w  = m.w_lm_head;
                lay.mlp.op_pf = read(m.w_lm_head, kPfNextBytes, g.n_vocab, g.n_embd);
            }
            if (!lay.full && !rad_chain_on()) {
                lay.gdn.op_pf_out   = read(lay.gdn.out.w, kPfOutBytes, g.n_embd, gc.v_dim());
                lay.gdn.pf_out_seqs = kPfOutSeqs;
            }
        }
    }
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", final_wadd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)), {m.b_x}, {m.a_h.x});
    if (m.calib.on && m.calib.hi == m.n_main) {
        m.cs_head = (int)m.calib.sites.size();
        RAD_ARCH_TRY(m.calib.site(b, g, -1, "lm_head.input", "lm_head", m.a_h.x, g.n_embd, g.n_embd));
    }
    if (opt.lm_head) {
        m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                        RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS), {m.a_h.x}, {m.b_hout});
        m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                        RAD_INT("n_vocab", g.n_vocab),
                                        RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_lm_head)), {m.b_hout}, {m.b_logits});
    }
    if (m.n_taps > 0) RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m, (int)m.n_main));
    (void)n_pf;
    if (m.media)
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer + 64, false,
                                   opt.vision_gated));
    return RAD_OK;
#else
    /* Always exact, not g.wire_exact: this all_reduce sums disjoint rows (each token's embedding
     * comes from one rank, the others contribute zero), so a lossy wire would only add error.
     * min_bytes stays 0 for the same reason.
     *
     * The second lane's window opens here and closes after the final norm (rad_lane1_window_begin):
     * the embedding's reduction and the pipelined prefill's boundaries are declared inside it, so
     * the concurrent buffers stay live only there and the drafter and the heads can share their
     * bytes. */
    RAD_ARCH_TRY(rad_lane1_window_begin(b));
    if (g.world > 1)
        m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    const rad_buf row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, ctx->cvec);
#if !QWEN35_MOE
    /* The pipelined prefill (step_pipelined), at two ranks wherever a step can be wide enough.
     * Its second lane needs a narrow `overlap` all-reduce beside the GEMMs; two ranks is the only
     * rank count where the step has been timed against the serial one, so elsewhere prefill stays
     * serial. The second lane touches the residual stream, the normed input in both forms and the
     * bounds, so those leave the sharing pool (Ctx::lane1_; the drafter taps are copied on the
     * first lane, pipe_taps); the bounds also because no declared op reads them, which would leave
     * a transient dead before the kernels that take them raw. */
    m.pipe_on = g.world == 2 && g.max_tok >= kPipeMinRows && !m.b_proj_on &&
                m.relay_layer < 0;
    if (m.pipe_on) {
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_x));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.a_h.x));
        if (m.a_h.cq()) RAD_ARCH_TRY(rad_buf_concurrent(b, m.a_h.cq()));
        if (m.a_h.cs()) RAD_ARCH_TRY(rad_buf_concurrent(b, m.a_h.cs()));
        m.b_pipe_cu = decl_b(b, nm.f("pipe_cu"), RAD_I32, {4});
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_pipe_cu));
    }
#endif

    /* ---- the layers. */
    /* The rope table's fill, declared before the layers that read it. If it does not resolve,
     * `aw.cos_sin` is cleared and every attention block uses its unfused norm + rope pair. Its band
     * is the fused prologue's (qk_fuse_rows), so a step the prologue does not serve (a prefill
     * chunk, where the fill's grid is one block per token) issues no fill either. */
    m.op_rope_cs = rw(b, decl_rotary(b, g, "rope_table",
                         RAD_PARAMS(RAD_RANGE("M", 1, qk_fuse_rows(g)), RAD_INT("rot", m.n_rot),
                                    RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                    RAD_STR("dtype", "f32")),
                         RAD_NOWEIGHTS),
                     {}, {m.b_rope_cs});

    AttnGatedQ::Wire aw{};
    aw.x = m.b_x; aw.h = m.a_h; aw.qg = m.b_qg; aw.k = m.b_k; aw.v = m.b_v;
    aw.q = m.b_q; aw.attn = m.a_attn;
    aw.cos_sin = m.op_rope_cs ? m.b_rope_cs : 0;

    GdnQ::Wire gw{};
    gw.x = m.b_x; gw.h = m.a_h; gw.in = m.a_in; gw.ab = m.b_ab;
    gw.q = m.b_gq; gw.k = m.b_gk; gw.v = m.b_gv;
    gw.gdec = m.b_gdec; gw.beta = m.b_beta; gw.kkt = m.b_kkt; gw.o = m.a_go;

    Ffn::Wire mw{};
#if QWEN35_MOE
    mw.x = m.b_x; mw.h = m.a_h;
    mw.logits = m.b_rlogits; mw.ids = m.b_eids; mw.ew = m.b_ew;
    mw.sorted = m.b_sorted;  mw.eoff = m.b_eoff; mw.ecnt = m.b_ecnt;
    mw.egu = m.b_egu; mw.eff = m.a_eff; mw.edn = m.b_edn; mw.moe = m.b_emoe;
    mw.sgu = m.b_sgu; mw.sff = m.a_sff; mw.sout = m.b_sout; mw.sgate = m.b_sgate;
    mw.hr = m.a_hr;
#else
    mw.x = m.b_x; mw.h = m.a_h; mw.gate_up = m.b_gate_up; mw.ffn = m.a_ffn;
#endif

    /* ---- where the residual add happens (rad_linear.h, layer_fold): each block folds its
     * predecessor's delta into its own norm, saving ~128 dispatches per step. The MTP head stays
     * unfolded: it is a separate chain over its own residual buffer and saves only two launches a
     * step. */
    m.layers.resize((size_t)m.n_main);
    /* Tree verification for a DFlash2 drafter (RadBuildCtx::draft_tree, which the engine sets
     * from this plugin's probe; rad_drafter_tree): asked of every layer here, before the drafter,
     * and used only if every layer has its tree form. Only where more nodes are asked for than
     * the block's chain holds: at the drafter's own depth (the default) a tree of that many
     * nodes measured level with the chain, so the chain stays and the graph is mainline's. */
    const long long tree_chain = rad_meta_geti(meta, "draft.dflash_config.block_size", 8) - 1;
    const bool tree_want = ctx->max_spec > tree_chain && m.n_taps > 0 && ctx->draft_tree != 0;
    bool tree_all = tree_want;
#if !QWEN35_MOE
    /* GPTQ calibration over the trunk's own int8 codes (rad_calib_full.h, site_i8): one rank, the
     * serial step. MTP-only calibration selects virtual layer n_main and does not touch this tap. */
    if (calib_trunk_layers && g.world > 1) {
        fprintf(stderr, "radiance: qwen35: --calib-dir records an int8 trunk at --tp 1 only; "
                        "select only the MTP layer for replicated-head calibration\n");
        return RAD_E_INVAL;
    }
    if (calib_trunk_layers)
        RAD_ARCH_TRY(m.calib.begin(b, nm, g, ctx, m.n_main, 0,
                                   std::max<int64_t>(g.n_ff, g.n_embd)));
#endif
    bool first_gdn_done = false;
    for (int64_t l = 0; l < m.n_main; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.full = layer_is_full(m, l, interval) ? 1 : 0;
#if !QWEN35_MOE
        /* The pipelined prefill runs every block's all-reduce beside the other piece's work, so
         * each declares its collective a second time at `overlap` 1, a launch that leaves the CUs
         * to that work (the lane rows of libr4d/r4d_rows.cpp); the fused all-reduce and norm
         * would hold the card while it waits on the link. */
        lay.attn.ar_overlap = lay.gdn.ar_overlap = lay.mlp.ar_overlap = m.pipe_on ? 1 : 0;
#endif

        /* The drafter's taps and the plugin's whole-`x` layers (TrunkOptions) both end a fold. */
        int fold_at[Model::MAX_TAPS + 9];
        int n_fold_at = 0;
        for (int t = 0; t < m.n_taps; ++t) fold_at[n_fold_at++] = m.tap_layer[t];
        for (int t = 0; t < opt.n_whole_x; ++t) fold_at[n_fold_at++] = opt.whole_x[t];
        if (m.relay_layer >= 0) fold_at[n_fold_at++] = (int)m.relay_layer;
        LayerFold f = layer_fold(g, l, m.n_main, fold_at, n_fold_at, m.op_embed_ar != 0);
        if (m.b_proj_on && ctx->cvec) {
            const bool steered      = HcProject::layer_active(ctx->cvec, l);
            const bool prev_steered = HcProject::layer_active(ctx->cvec, l - 1);
            if (prev_steered) { f.mix_fold = false; f.mix_ar_in = kArNone; }
            if (steered)      { f.mlp_add  = true;  f.mlp_ar_out = false; }
        }
        lay.attn.tree = lay.gdn.tree = tree_want;
        lay.attn.bidir = lay.gdn.fresh_state = opt.whole_prompts;

        const char* pre = "model.language_model.layers";
        if (lay.full) {
            AttnGatedQ::Src as{};
            as.norm   = nm.ckpt("%s.%lld.input_layernorm.weight",     pre, (long long)l);
            as.qg     = nm.ckpt("%s.%lld.self_attn.q_proj.weight",    pre, (long long)l);
            as.k      = nm.ckpt("%s.%lld.self_attn.k_proj.weight",    pre, (long long)l);
            as.v      = nm.ckpt("%s.%lld.self_attn.v_proj.weight",    pre, (long long)l);
            as.q_norm = nm.ckpt("%s.%lld.self_attn.q_norm.weight",    pre, (long long)l);
            as.k_norm = nm.ckpt("%s.%lld.self_attn.k_norm.weight",    pre, (long long)l);
            as.o      = nm.ckpt("%s.%lld.self_attn.o_proj.weight",    pre, (long long)l);
            /* The rotated caches' rows are 4-token pages (the KV groups above). */
            if (ctx->kv_dtype == RAD_I4R || ctx->kv_dtype == RAD_I6R) lay.attn.kv_block = 4;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as,
                                          f.mix_fold, false, f.mix_ar_in, f.mix_ar_out));
        } else {
            GdnQ::Src gs{};
            gs.norm     = nm.ckpt("%s.%lld.input_layernorm.weight",           pre, (long long)l);
            gs.in_qkv   = nm.ckpt("%s.%lld.linear_attn.in_proj_qkv.weight",   pre, (long long)l);
            gs.in_a     = nm.ckpt("%s.%lld.linear_attn.in_proj_a.weight",     pre, (long long)l);
            gs.in_b     = nm.ckpt("%s.%lld.linear_attn.in_proj_b.weight",     pre, (long long)l);
            gs.in_z     = nm.ckpt("%s.%lld.linear_attn.in_proj_z.weight",     pre, (long long)l);
            gs.conv1d   = nm.ckpt("%s.%lld.linear_attn.conv1d.weight",        pre, (long long)l);
            gs.a_log    = nm.ckpt("%s.%lld.linear_attn.A_log",                pre, (long long)l);
            gs.dt_bias  = nm.ckpt("%s.%lld.linear_attn.dt_bias",              pre, (long long)l);
            gs.out_norm = nm.ckpt("%s.%lld.linear_attn.norm.weight",          pre, (long long)l);
            gs.out      = nm.ckpt("%s.%lld.linear_attn.out_proj.weight",      pre, (long long)l);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_state));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_conv));
            /* Lane 1 carries no collectives here (rad_block_gdn_q.h, ab_lane). */
            lay.gdn.ab_lane = true;
            lay.gdn.first_gdn = !first_gdn_done;
            first_gdn_done = true;
            RAD_ARCH_TRY(lay.gdn.declare(b, nm, g, gc, (int)l, m.kv_state, m.kv_conv, gw, gs,
                                         f.mix_fold, false, f.mix_ar_in, f.mix_ar_out));
        }
        if (tree_want && !(lay.full ? lay.attn.op_attn_tree : lay.gdn.op_cr_tree))
            tree_all = false;

        Ffn::Src ms{};
#if QWEN35_MOE
        ms.cfg         = m.moecfg;
        ms.norm        = nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l);
        ms.router      = nm.ckpt("%s.%lld.mlp.gate.weight",                 pre, (long long)l);
        RAD_ARCH_TRY(moe_expert_sources(b, nm, "layer",
                                        nm.ckpt("%s.%lld.mlp.experts", pre, (long long)l), &ms));
        if (m.moecfg.n_ff_shared > 0) {
            ms.shared      = nm.ckpt("%s.%lld.mlp.shared_expert",              pre, (long long)l);
            ms.shared_gate = nm.ckpt("%s.%lld.mlp.shared_expert_gate.weight",  pre, (long long)l);
        }
#else
        ms.norm = nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l);
        ms.gate = nm.ckpt("%s.%lld.mlp.gate_proj.weight",            pre, (long long)l);
        ms.up   = nm.ckpt("%s.%lld.mlp.up_proj.weight",              pre, (long long)l);
        ms.down = nm.ckpt("%s.%lld.mlp.down_proj.weight",            pre, (long long)l);
#endif
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, true, f.mlp_add,
                                     f.mlp_ar_in, f.mlp_ar_out));
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long)l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1, 0, row_gates));
        if (l == m.relay_layer) RAD_ARCH_TRY(declare_relay(b, m));
#if !QWEN35_MOE
        if (m.calib.records(l)) {
            /* The codes each int8 GEMM reads, in the domain its weight is stored in (i8_rot). */
            const ActQ& ao = lay.full ? m.a_attn : m.a_go;
            const LinearQ& li = lay.full ? lay.attn.qg : lay.gdn.in;
            const LinearQ& lo = lay.full ? lay.attn.o : lay.gdn.out;
            if (!m.a_h.q8 || !ao.q8 || !m.a_ffn.q8 || !lay.mlp.gate_up.i8 || !lo.i8) {
                fprintf(stderr, "radiance: qwen35: --calib-dir records an int8 trunk; layer %lld "
                                "is not one\n", (long long)l);
                return RAD_E_INVAL;
            }
            auto dom = [](const LinearQ& w) { return w.i8_rot ? (uint32_t)RAD_SCALE_GROUP : 0u; };
            const std::string L = "model.language_model.layers." + std::to_string(l);
            const std::string mix = L + (lay.full ? ".self_attn" : ".linear_attn");
            const std::string op = lay.full ? ".o_proj" : ".out_proj";
            lay.cs_in = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site_i8(b, g, l, L + ".input", mix, m.a_h.q8, m.a_h.s8, g.n_embd,
                                         dom(li)));
            lay.cs_o = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site_i8(b, g, l, mix + op + ".input", mix + op, ao.q8, ao.s8, lo.K,
                                         dom(lo)));
            lay.cs_mlp = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site_i8(b, g, l, L + ".post_attention.input",
                                         L + ".mlp.gate_proj," + L + ".mlp.up_proj", m.a_h.q8,
                                         m.a_h.s8, g.n_embd, dom(lay.mlp.gate_up)));
            lay.cs_down = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site_i8(b, g, l, L + ".mlp.down_proj.input", L + ".mlp.down_proj",
                                         m.a_ffn.q8, m.a_ffn.s8, g.n_ff, dom(lay.mlp.down)));
        }
#endif
    }
#if QWEN35_MOE
    /* Each routed layer predicts the next one's experts at its router input (MoeQ::xp_next). */
    for (int64_t l = 0; l + 1 < m.n_main; ++l) m.layers[(size_t)l].mlp.xp_next = &m.layers[(size_t)l + 1].mlp;
#endif

#if !QWEN35_MOE
    /* ---- the weight reads beside the decode all-reduces. A decode-height reduction leaves the
     * card's memory idle for its round trip, so the next GEMM's leading weight bytes are read
     * into the on-die cache then: gate_up behind the mixer's, the next layer's first projection
     * behind the feed-forward's. At more than one rank; --weight-prefetch off declares none. */
    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        for (int64_t l = 0; l < m.n_main; ++l) {
            Layer& lay = m.layers[(size_t)l];
            lay.pf_gu_w  = lay.mlp.gate_up.w;
            lay.op_pf_gu = decl_prefetch(b, lay.pf_gu_w, kPrefetchBytes);
            if (!lay.full) {
                lay.gdn.op_pf_out   = decl_prefetch(b, lay.gdn.out.w, kGdnOutPrefetchBytes);
                lay.gdn.pf_out_rows = kPrefetchStepRows;
                lay.gdn.pf_out_seqs = kGdnOutPrefetchSeqs;
            }
            if (l + 1 < m.n_main) {
                const Layer& nx = m.layers[(size_t)l + 1];
                lay.pf_next_w  = nx.full ? nx.attn.qg.w : nx.gdn.in.w;
                lay.op_pf_next = decl_prefetch(b, lay.pf_next_w, kPrefetchBytes);
            }
        }
    }
#endif

    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", final_wadd), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.a_h.x});
    RAD_ARCH_TRY(rad_lane1_window_end(b));

    if (opt.lm_head) {
        m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                        RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                         {m.a_h.x}, {m.b_hout});

        m.op_logits = m.n_vcls
            ? rw(b, RAD_OP(b, "logits_gemm_vocab",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype),
                                RAD_INT("vocab_offset", g.vocab_off),
                                RAD_INT("rows0", m.vcls_rows[0]), RAD_INT("rows1", m.vcls_rows[1]),
                                RAD_INT("rows2", m.vcls_rows[2]), RAD_INT("rows3", m.vcls_rows[3])),
                     RAD_WEIGHTS(m.w_vw[0], m.w_vs[0], m.w_vi[0], m.w_vw[1], m.w_vs[1], m.w_vi[1],
                                 m.w_vw[2], m.w_vs[2], m.w_vi[2], m.w_vw[3], m.w_vs[3], m.w_vi[3],
                                 m.w_vrow)),
                 {m.b_hout}, {m.b_logits})
            : rw(b, RAD_OP(b, "logits_gemm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(m.w_lm_head)),
                 {m.b_hout}, {m.b_logits});
    }

    /* ---- the multi-token-prediction head (rad_block_mtp_q.h).
     *
     * Declared only when the deployment speculates, since its ~0.5 GB of weights would otherwise
     * be loaded and never issued. rad-convert declares at a non-zero max_spec so the container
     * carries everything the model can serve.
     *
     * Also only when there is no DFlash2 drafter (`n_taps` == 0): a deployment drafts with one,
     * and DFlash2 (one forward per block rather than one per token) is the better one here. */
    if (calib_mtp_layer && m.n_taps > 0) {
        fprintf(stderr, "radiance: qwen35: MTP draft-head calibration cannot use a DFlash2 drafter\n");
        return RAD_E_UNSUPPORTED;
    }
    const bool want_mtp = opt.lm_head && nextn > 0 && (g.max_spec > 0 || calib_mtp_layer) &&
                          !m.n_taps;
    const bool draft_q2 = want_mtp &&
        mtp_draft_head_q2(b, nm.f("mtp.draft_head.weight"), nm.ckpt("lm_head.weight"));
    if (calib_mtp_layer && !draft_q2) {
        fprintf(stderr, "radiance: qwen35: MTP draft-head calibration requires a U2 "
                        "mtp.draft_head.weight\n");
        return RAD_E_UNSUPPORTED;
    }
    /* A split target has no single output.weight. It can still verify the proposals of an
     * independent U2 head. Older split-head containers carry neither that head nor the MTP
     * block, even if the checkpoint metadata advertises NextN. Leave them trunk-only. */
    if (want_mtp && (m.w_lm_head || draft_q2 || ctx->draft_coupling)) {
        const int pitch = MtpHead::proposal_pitch(ctx->draft_coupling != 0);
        /* Sized at max_tok, not max_logit_rows: a draft round is one row per sequence, but the
         * history pass that fills the head's own K and V is one row per token over a whole prefill
         * chunk (26 MiB at a 512-token chunk, beside 477 MiB of head weights). */
        m.b_mtp_h = decl_b(b, nm.f("mtp_h"), g.act_dtype, {g.max_tok, g.n_embd});
        m.b_mtp_e = decl_b(b, nm.f("mtp_e"), g.act_dtype, {g.max_tok, g.n_embd});
        m.b_mtp_c = decl_b(b, nm.f("mtp_c"), g.act_dtype, {g.max_tok, 2 * g.n_embd});
        m.b_mtp_x = decl_b(b, nm.f("mtp_x"), g.act_dtype, {g.max_tok, g.n_embd});

        /* One row per drafting sequence, even if verification or KLD needs many more target
         * logits rows. mtp_dsum is quant_act_i8's group-major [n_embd/128][ceil(M/16)*16]. */
        if (draft_q2 && !calib_mtp_layer) {
            const int64_t dmpad = ((g.max_seqs + 15) / 16) * 16;
            m.b_mtp_dq   = decl_b(b, nm.f("mtp_dq"),   RAD_I8,   {g.max_seqs, g.n_embd});
            m.b_mtp_ds   = decl_b(b, nm.f("mtp_ds"),   RAD_F32,  {g.max_seqs, 1});
            m.b_mtp_dsum = decl_b(b, nm.f("mtp_dsum"), RAD_F32,  {g.n_embd / 128, dmpad});
            m.b_mtp_dlog = decl_b(b, nm.f("mtp_dlog"), g.act_dtype, {g.max_seqs, g.n_vocab_all});
            /* A draft round's proposal comes out of row_topk here, never through the sampler's
             * token buffer. */
            m.b_mtp_didx = decl_b(b, nm.f("mtp_didx"), RAD_I32, {g.max_seqs, pitch});
            m.b_mtp_dval = decl_b(b, nm.f("mtp_dval"), RAD_F32, {g.max_seqs, pitch});
        }

        /* The head reuses the trunk's working buffers (`attn_qg`, `attn_k`, the ffn planes, `h`),
         * all dead by the time a draft round runs; a second set would be 150 MiB. Only the
         * residual stream is its own, because the trunk's `x` is still needed by the next step's
         * prefill. */
        AttnGatedQ::Wire tw_attn = aw; tw_attn.x = m.b_mtp_x;
        Ffn::Wire          tw_mlp  = mw; tw_mlp.x  = m.b_mtp_x;

        MtpHead::Wire tw{};
        tw.src = m.a_h.x;   tw.hout = m.b_mtp_h; tw.logits = m.b_logits;
        tw.e = m.b_mtp_e;   tw.c = m.b_mtp_c;    tw.x = m.b_mtp_x;
        tw.dq = m.b_mtp_dq; tw.ds = m.b_mtp_ds;  tw.dsum = m.b_mtp_dsum;
        tw.dlog = m.b_mtp_dlog; tw.didx = m.b_mtp_didx; tw.dval = m.b_mtp_dval;
        tw.attn = tw_attn;  tw.mlp = tw_mlp;
        tw.coupled = !calib_mtp_layer && ctx->draft_coupling != 0;
        if (calib_mtp_layer) {
            tw.calib_dir = ctx->calib_dir;
            tw.calib_tokens = ctx->calib_tokens;
        }

        MtpHead::Src ts{};
        ts.fc                 = nm.ckpt("mtp.fc.weight");
        ts.norm               = nm.ckpt("mtp.norm.weight");
        ts.pre_norm_hidden    = nm.ckpt("mtp.pre_fc_norm_hidden.weight");
        ts.pre_norm_embedding = nm.ckpt("mtp.pre_fc_norm_embedding.weight");
        ts.attn.norm   = nm.ckpt("mtp.layers.0.input_layernorm.weight");
        ts.attn.qg     = nm.ckpt("mtp.layers.0.self_attn.q_proj.weight");
        ts.attn.k      = nm.ckpt("mtp.layers.0.self_attn.k_proj.weight");
        ts.attn.v      = nm.ckpt("mtp.layers.0.self_attn.v_proj.weight");
        ts.attn.q_norm = nm.ckpt("mtp.layers.0.self_attn.q_norm.weight");
        ts.attn.k_norm = nm.ckpt("mtp.layers.0.self_attn.k_norm.weight");
        ts.attn.o      = nm.ckpt("mtp.layers.0.self_attn.o_proj.weight");
        ts.mlp.norm    = nm.ckpt("mtp.layers.0.post_attention_layernorm.weight");
#if QWEN35_MOE
        /* The head's feed-forward is routed too, with its own 256 experts: `mtp.layers.0` carries
         * `mlp.experts.*`, `mlp.gate` and a shared expert like a trunk layer. That is why
         * MtpBlockQ is a template over the feed-forward. */
        ts.mlp.cfg     = m.moecfg;
        ts.mlp.router  = nm.ckpt("mtp.layers.0.mlp.gate.weight");
        RAD_ARCH_TRY(moe_expert_sources(b, nm, "mtp", nm.ckpt("mtp.layers.0.mlp.experts"),
                                        &ts.mlp));
        if (m.moecfg.n_ff_shared > 0) {
            ts.mlp.shared      = nm.ckpt("mtp.layers.0.mlp.shared_expert");
            ts.mlp.shared_gate = nm.ckpt("mtp.layers.0.mlp.shared_expert_gate.weight");
        }
#else
        ts.mlp.gate    = nm.ckpt("mtp.layers.0.mlp.gate_proj.weight");
        ts.mlp.up      = nm.ckpt("mtp.layers.0.mlp.up_proj.weight");
        ts.mlp.down    = nm.ckpt("mtp.layers.0.mlp.down_proj.weight");
#endif
        /* Bound as one more layer of the trunk's full-attention group, at absolute index n_main,
         * so a draft round writes its K and V at the slot of the trunk's token for that position.
         * A rejected draft is then overwritten rather than rolled back (rad_block_mtp_q.h). */
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)m.n_main, m.kv_full));
        /* The MTP head shares the trunk's group, so its pages too. */
        if (ctx->kv_dtype == RAD_I4R || ctx->kv_dtype == RAD_I6R) m.mtp.attn.kv_block = 4;
        m.mtp.media = m.media;
        RAD_ARCH_TRY(m.mtp.declare(b, nm, g, (int)m.n_main, m.kv_full, m.n_rot, m.w_tok,
                                   m.w_lm_head, final_wadd, tw, ts));
        m.have_mtp = true;

        /* A U2 drafter writes a greedy or coupled proposal to column zero. The BF16 fallback
         * uses the ordinary sampler. Calibration carries no projection, proposal or draft depth. */
        RadDrafterDecl dd{};
        dd.name           = "mtp";
        dd.kind           = calib_mtp_layer ? RAD_DRAFT_HISTORY : RAD_DRAFT_SERIAL;
        dd.depth          = ctx->max_spec;
        dd.proposal       = m.b_mtp_didx;
        dd.proposal_pitch = calib_mtp_layer ? 0 : pitch;
        dd.mask_token     = -1;
        RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
    }

    /* ---- the DFlash2 drafter (rad_block_dflash2.h), at absolute layers n_main.. of its own KV
     * group. `n_taps` is non-zero only when `draft.architectures` names a DFlash model and
     * max_spec is positive. */
    if (tree_want && !tree_all)
        rad_note(b, "DFlash2 tree: no library serves a tree verify for every layer here "
                    "(attn_paged_tree, gdn_conv_recurrent_update_tree); the drafter proposes a "
                    "chain");
    m.tree = tree_all;
    if (m.n_taps > 0) {
        RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m, (int)m.n_main));
        if (nextn > 0)
            rad_note(b, "the DFlash2 drafter replaces the %lld-layer MTP head, which is not "
                        "declared or carried; convert without --draft-model for the MTP head",
                     (long long)nextn);
    }

    int64_t n_full = 0;
    for (int64_t l = 0; l < m.n_main; ++l) n_full += m.layers[(size_t)l].full ? 1 : 0;
    rad_note(b, "rank %d/%d: %lld trunk layers, %lld full attention + %lld gated delta net, "
                "n_head=%lld n_head_kv=%lld head_dim=%lld n_ff=%lld vocab=[%lld,%lld)",
             g.rank, g.world, (long long)m.n_main,
             (long long)n_full, (long long)(m.n_main - n_full),
             (long long)g.n_head, (long long)g.n_head_kv, (long long)g.head_dim,
             (long long)g.n_ff, (long long)g.vocab_off, (long long)(g.vocab_off + g.n_vocab));
#if QWEN35_BF16
    rad_note(b, "weights and activations are bf16 (no trunk quantisation), read by gemm_nt");
#else
    if (m.trunk_i8) {
        rad_note(b, "weights are FWHT-128 rotated quantised weights (group=%lld), read by "
                    "gemm_nt_q against rotated int8 activations (i8a8h / w*a8i8h)",
                 (long long)m.trunk_g8);
        rad_note(b, "activations are rotated (FWHT-128) and quantised to per-%lld-group int8 "
                    "every step, once per activation: the attention projections share one, as do "
                    "the delta net's qkv and z",
                 (long long)m.trunk_g8);
        rad_note(b, "bf16 in the checkpoint: every norm, A_log, dt_bias, conv1d, the embedding, the "
                    "lm_head (unless a recipe quantised it) and the delta net's in_proj_a / in_proj_b, "
                    "which run as a separate gemm_nt");
    } else {
        rad_note(b, "weights are block-scaled fp8: E4M3 [N,K] with a bf16 [N/%d,K/%d] scale plane, "
                    "read by gemm_nt_q at fp8a8 as stored",
                 RAD_SCALE_GROUP, RAD_SCALE_GROUP);
        rad_note(b, "activations are quantised to E4M3 every step (activation_scheme: dynamic), once "
                    "per activation: the attention projections share one, as do the delta net's qkv "
                    "and z");
        rad_note(b, "bf16 in the checkpoint: every norm, A_log, dt_bias, conv1d, the embedding, the "
                    "lm_head (unless a recipe quantised it) and the delta net's in_proj_a / in_proj_b, "
                    "whose 48 rows are not a whole %d-row scale block and run as a separate gemm_nt",
                 RAD_SCALE_GROUP);
    }
#endif
    rad_note(b, "gdn: %lld key heads x %lld, %lld value heads x %lld, conv width %lld, chunk %lld; "
                "conv row %lld channels, a|b row %lld",
             (long long)gc.n_head_k, (long long)gc.head_k, (long long)gc.n_head_v,
             (long long)gc.head_v, (long long)gc.conv_width, (long long)gc.chunk,
             (long long)conv_dim, (long long)gc.ab_dim());
    rad_note(b, "ssm_a_log holds A_log itself: the kernels form -exp(A_log) * softplus(a + dt), "
                "so a GGUF's ssm_a = -exp(A_log) must be converted back");
    rad_note(b, "rope: %s over %lld of %lld head dims%s%s", g.rope_mode, (long long)m.n_rot,
             (long long)g.head_dim, g.rope_mc ? ", sections " : "", g.rope_sections);
    if (!have_interval && m.layer_kind.empty())
        rad_note(b, "the container did not state full_attention_interval; assuming %lld, which "
                    "makes layers 3,7,... full attention", (long long)interval);
    if (m.have_mtp)
        rad_note(b, "MTP head: the first of %lld NextN layer(s) under `mtp.`, as absolute layer "
                    "%lld of the full-attention KV group",
                 (long long)nextn, (long long)m.n_main);
    else if (want_mtp && m.n_vcls)
        rad_note(b, "no native MTP: this split-head container has no independent U2 draft head");
    else if (nextn > 0 && !m.have_df)
        rad_note(b, "the %lld MTP/NextN layer(s) under `mtp.` are not loaded: this deployment "
                    "does not speculate", (long long)nextn);

    /* The vision tower, last: an encoder pass issues nothing else, so its activations share the
     * arena with every buffer above. Its weight groups start past every text layer, the MTP head
     * and a drafter's. */
    if (m.media)
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer + 64, false,
                                   opt.vision_gated));
    return RAD_OK;
#endif
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    return declare_trunk(b, meta, ctx, TrunkOptions{});
}

/* The lm_head over the gathered rows: the one weight, or a vocabulary-weighted head's classes. */
static void issue_logits(RadCtx* c, const Model& m, int n) {
    if (!m.n_vcls) {
        RAD_ISSUE_N(c, m.op_logits, n, brows(m.b_hout, n), RAD_W(m.w_lm_head),
                    brows(m.b_logits, n));
        return;
    }
    auto w = [](rad_weight h) { return h ? RAD_W(h) : RAD_NONE; };
    RAD_ISSUE_N(c, m.op_logits, n, brows(m.b_hout, n), w(m.w_vw[0]), w(m.w_vs[0]), w(m.w_vi[0]),
                w(m.w_vw[1]), w(m.w_vs[1]), w(m.w_vi[1]), w(m.w_vw[2]), w(m.w_vs[2]), w(m.w_vi[2]),
                w(m.w_vw[3]), w(m.w_vs[3]), w(m.w_vi[3]), RAD_W(m.w_vrow), brows(m.b_logits, n));
}

#if !QWEN35_MOE
/* ============================== A prefill step in two pieces ==============================
 *
 * At two ranks every layer of a prefill chunk makes two all-reduces, each folded into the next
 * block's norm (layer_fold) and each in a hard chain on one stream: block -> all-reduce + norm ->
 * block. On a 2048-token chunk they are about a fifth of the step, nearly all of it the link, with
 * nothing beside them.
 *
 * A step of one prefill sequence of at least kPipeMinRows tokens is cut into two pieces of about
 * half (pipe_rows), each the chunk a narrower batch makes. Every block runs a piece at a time on
 * the first lane, and the work between two blocks runs a piece at a time on the second: the
 * block's all-reduce at `overlap` 1 (a narrow launch that leaves the CUs to the compute beside it;
 * the fused all-reduce and norm would hold its blocks on the card while it waits on the link and
 * slow the GEMM beside it by a third), then the next block's plain norm, and after a feed-forward
 * that keeps its add, the add and the final norm (the drafter taps go on the first lane, pipe_taps).
 *
 *   mixer     the delta net and the dense attention run whole a piece at a time and hand the
 *             first piece off behind its out projection (ArPieces), so its boundary runs beside
 *             the second piece's mixer;
 *   ffn       its first piece runs beside the mixer's second boundary, its second beside its own
 *             first boundary; the next mixer's first piece runs beside its second.
 *
 * A piece computes the bytes the narrower chunk does: every op is per row, both pieces sit in the
 * band of a whole step (pipe_rows), the all-reduce reduces within a row, the delta net carries its
 * state through the cache as between two chunks, and each attention piece sees the cache up to its
 * own end. The narrow all-reduce and the plain norm write the fused op's bytes, so a pipelined
 * step is bit for bit the serial one.
 *
 * The second lane's requirements (Ctx::lane1_) hold: every collective of the step is on it, the
 * embedding's included; none carries a device-wide arrival counter (the all-reduce's sequence
 * counters order its own launches, which one lane keeps in order); and the buffers it touches left
 * the sharing pool at declare (the drafter taps it does not touch: pipe_taps). */

template <class F>
static void pipe_on1(RadCtx* c, const F& issue) {
    rad_lane(c, 1);
    rad_lane_join(c, 0, 1);
    issue();
    rad_lane(c, 0);
}
/* Lane 0 waits for everything issued on lane 1 so far. */
static void pipe_wait1(RadCtx* c) { rad_lane_join(c, 1, 0); }

/* The work after block `s` (2l the mixer of layer l, 2l + 1 its feed-forward) for rows
 * [r0, r0 + n). */
static void pipe_boundary(RadCtx* c, const Model& m, int64_t T, int64_t s, int64_t r0, int64_t n) {
    const Geom& g = m.g;
    const int64_t li = s / 2;
    const Layer& l = m.layers[(size_t)li];
    if (s % 2 == 0) {
        if (l.full) l.attn.issue_ar(c, r0, n);
        else        l.gdn.issue_ar(c, r0, n);
        l.mlp.nq_h.step_plain(c, T, r0, n);
        return;
    }
    l.mlp.issue_ar(c, r0, n);
    if (l.mlp.op_add)
        RAD_ISSUE_N(c, l.mlp.op_add, n, brow_slice(m.b_x, r0, n, g.n_embd),
                    brow_slice(m.a_h.x, r0, n, g.n_embd), brow_slice(m.b_x, r0, n, g.n_embd));
    if (li + 1 < (int64_t)m.layers.size()) {
        const Layer& nx = m.layers[(size_t)li + 1];
        (nx.full ? nx.attn.nq_h : nx.gdn.nq_h).step_plain(c, T, r0, n);
    } else {
        RAD_ISSUE_N(c, m.op_final_norm, n, brow_slice(m.b_x, r0, n, g.n_embd), RAD_W(m.w_out_norm),
                    brow_slice(m.a_h.x, r0, n, g.n_embd));
    }
}

/* Layer `li`'s drafter taps of rows [r0, r0 + n), on lane 0. Issued once lane 0 has waited for that
 * piece's feed-forward boundary (its add is the last write to those rows of x before the next
 * block's boundary, which lane 1 starts only behind lane 0's next issues), so the taps buffer is
 * never touched from lane 1 and stays in the sharing pool: rad_buf_concurrent would hold its
 * [max_tok, n_taps * n_embd] for the whole program. */
static void pipe_taps(RadCtx* c, const Model& m, int64_t li, int64_t r0, int64_t n) {
    for (int t = 0; t < m.n_taps; ++t) {
        if (m.tap_layer[t] != (int)li) continue;
        RAD_ISSUE_N(c, m.op_tap, n, brow_slice(m.b_x, r0, n, m.g.n_embd),
                    bcol_at(m.b_dfsrc, r0, (int64_t)m.n_taps * m.g.n_embd, (int64_t)t * m.g.n_embd,
                            m.g.n_embd, n));
    }
}

/* A mixer's first piece is done (ArPieces): lane 0 takes the previous block's second boundary
 * before the second piece (and the previous layer's second-piece taps behind it), and lane 1 this
 * block's first behind it. */
struct PipeHand {
    RadCtx*      c = nullptr;
    const Model* m = nullptr;
    int64_t      T = 0, s = 0;
};
static void pipe_hand(void* u, int64_t r0, int64_t n) {
    const PipeHand& h = *(const PipeHand*)u;
    pipe_wait1(h.c);
    if (h.s >= 2) {
        const int64_t R = pipe_rows(h.T);
        pipe_taps(h.c, *h.m, h.s / 2 - 1, R, h.T - R);
    }
    pipe_on1(h.c, [&] { pipe_boundary(h.c, *h.m, h.T, h.s, r0, n); });
}

/* The bounds of this step's pieces on the card, {0, pipe_rows(T), T}, if the step is pipelined;
 * null for a serial step, and null with `failed` set when the step has been failed. Copied on the
 * step's stream ahead of every layer from the pinned table, whose rows never change, so a captured
 * step replays the same copy. */
static const int32_t* pipe_ready(RadCtx* c, const RadBatch* batch, Model& m, bool* failed) {
    const int64_t T = batch->n_tok;
    if (!m.pipe_on || !m.b_pipe_cu || T < kPipeMinRows || T > m.g.max_tok ||
        batch->phase != RAD_PHASE_PREFILL)
        return nullptr;
    /* A prefill step wide enough that runs serially says why, once, so a deployment that never
     * pipelines does not look like one that gains nothing from it. */
    auto serial = [&](const char* why) -> const int32_t* {
        if (!m.pipe_serial_noted && m.g.rank == 0)
            fprintf(stderr, "radiance: qwen35: a %lld-row prefill step runs serially: %s\n",
                    (long long)T, why);
        m.pipe_serial_noted = true;
        return nullptr;
    };
    if (batch->n_seq != 1 || batch->n_seq_decode != 0) return serial("more than one sequence");
    if (!batch->positions) return serial("no positions");
    if (rope_mixed(batch) || batch->n_mm_rows > 0) return serial("media rows in the step");
    if (dbg_resid_on()) return serial("residual debugging is on");
    int32_t* d = (int32_t*)rad_buf_ptr(c, m.b_pipe_cu);
    if (!d) {
        /* Not a rank-local fallback to the serial step: the other rank would pipeline, and the two
         * would issue different collectives. Fail the step, as gemma3 does. */
        rad_step_fail(c, "qwen35: the pipelined prefill's bounds have no storage");
        *failed = true;
        return nullptr;
    }
    const int64_t R = pipe_rows(T);
    ArPieces pc{};
    pc.rows = R; pc.done = pipe_hand; pc.cu = d; pc.in_ready = true;
    for (const Layer& l : m.layers) {
        if (!(l.full ? l.attn.takes_pieces(batch, &pc) : l.gdn.takes_pieces(batch, &pc)))
            return serial(l.full ? "an attention block cannot run in pieces"
                                 : "a delta-net block cannot run in pieces");
        /* Every boundary issues its block's all-reduce itself, narrow, then the plain norm. */
        if (!(l.full ? l.attn.op_ar_ov : l.gdn.op_ar_ov) || !l.mlp.op_ar_ov)
            return serial("a block declares no overlap all-reduce");
    }
    if (!m.pipe_tbl_tried) {
        m.pipe_tbl_tried = true;
        const int64_t n = m.g.max_tok + 1;
        m.pipe_tbl = (int32_t*)rad_dev_alloc(3 * n * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
        if (m.pipe_tbl) {
            for (int64_t t = 0; t < n; ++t) {
                m.pipe_tbl[3 * t]     = 0;
                m.pipe_tbl[3 * t + 1] = (int32_t)pipe_rows(t);
                m.pipe_tbl[3 * t + 2] = (int32_t)t;
            }
        }
    }
    /* Everything above depends only on the batch and the build, the same on every rank; what
     * follows is this rank's own, and falling back to the serial step here would leave the other
     * rank pipelining, the two issuing different collectives on the shared all-reduce instance
     * (a hang or a wrong sum). So it fails the step. */
    if (!m.pipe_tbl ||
        rad_memcpy_async(d, m.pipe_tbl + 3 * T, 3 * (int64_t)sizeof(int32_t), rad_stream(c)) !=
            RAD_OK) {
        rad_step_fail(c, "qwen35: the pipelined prefill's piece bounds could not be put on the card "
                         "(no pinned host memory, or the copy failed)");
        *failed = true;
        return nullptr;
    }
    return d;
}

static void step_pipelined(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* pcu) {
    const Geom& g = m.g;
    const int64_t T = batch->n_tok, R = pipe_rows(T);
    const int64_t L = (int64_t)m.layers.size();
    if (!m.pipe_noted) {
        m.pipe_noted = true;
        if (g.rank == 0)
            fprintf(stderr, "radiance: qwen35: prefill steps of one sequence from %lld rows are "
                            "pipelined: two pieces, block boundaries on the second lane\n",
                    (long long)kPipeMinRows);
    }

    RAD_ISSUE(c, m.op_embed,
              praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    /* The embedding's reduction and layer 0's norm over the whole step, on lane 1 with every
     * other collective (the norm takes the reduction where the wire is exact). */
    pipe_on1(c, [&] {
        if (m.op_embed_ar && !ar_wire_is_exact(g, T))
            RAD_ISSUE_N(c, m.op_embed_ar, T * g.n_embd, brows(m.b_x, T), RAD_NONE);
        if (L > 0) (m.layers[0].full ? m.layers[0].attn.nq_h : m.layers[0].gdn.nq_h).step(c, T);
    });
    pipe_wait1(c);
    if (m.op_rope_cs && T <= qk_fuse_rows(g) && !rope_mixed(batch))
        RAD_ISSUE_N(c, m.op_rope_cs, T, rope_pos1(batch, T), RAD_B(m.b_rope_cs));

    for (int64_t li = 0; li < L; ++li) {
        const Layer& l = m.layers[(size_t)li];
        PipeHand h{c, &m, T, 2 * li};
        ArPieces pc{};
        pc.rows = R; pc.done = pipe_hand; pc.u = &h; pc.cu = pcu; pc.in_ready = true;
        if (l.full) l.attn.step(c, batch, false, &pc);
        else        l.gdn.step(c, batch, false, &pc);
        if (pc.handed != 1) {
            rad_step_fail(c, "qwen35: a mixer did not run its two pieces in a pipelined prefill "
                             "step (pipe_ready and the block's takes_pieces disagree)");
            return;
        }
        pipe_wait1(c);
        pipe_on1(c, [&] { pipe_boundary(c, m, T, 2 * li, R, T - R); });
        l.mlp.body(c, T, 0, R);
        pipe_wait1(c);
        pipe_on1(c, [&] { pipe_boundary(c, m, T, 2 * li + 1, 0, R); });
        l.mlp.body(c, T, R, T - R);
        pipe_wait1(c);
        pipe_taps(c, m, li, 0, R);
        pipe_on1(c, [&] { pipe_boundary(c, m, T, 2 * li + 1, R, T - R); });
    }
    pipe_wait1(c);
    if (L > 0) pipe_taps(c, m, L - 1, R, T - R);

    if (batch->n_out > 0) {
        if (m.op_logits_fill && plugin_words_cover_rows(batch)) {
            RAD_ISSUE_N(c, m.op_logits_fill, batch->n_out, brows(m.b_logits, batch->n_out));
            return;
        }
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.a_h.x, T), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        issue_logits(c, m, batch->n_out);
    }
}
#endif

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];

    /* An encoder pass runs only the vision tower (RadBatch::enc). */
    if (batch->enc) {
        m.vit.step(c, batch);
        return;
    }

    /* A drafter pass runs only the drafter. For MTP, the trunk already left its hidden states in
     * `h`; the head turns the rows it wants into a draft token or one more position of its own
     * attention history, by the sign of `draft_pass` (rad_block_mtp_q.h). Zero is a trunk step. */
    if (batch->draft_pass != 0) {
        /* Fill the drafter's own cos/sin rows first. A drafter pass runs past the committed end
         * (the MTP head's round k is at position head_i + k - 1), at rows the trunk step never
         * wrote; a stale row would silently cost acceptance only. A row depends only on its
         * position, so re-filling is idempotent. */
        if (m.op_rope_cs && batch->n_tok <= qk_fuse_rows(m.g) && !rope_mixed(batch))
            RAD_ISSUE_N(c, m.op_rope_cs, batch->n_tok,
                        rope_pos1(batch, batch->n_tok), RAD_B(m.b_rope_cs));
        /* For DFlash2, positive is the query pass, proposing the whole block at once, and
         * negative the context pass, turning the tokens the trunk just committed into the
         * drafter's own K and V. */
        if (m.have_df) {
            if (batch->draft_pass > 0) m.df.step(c, batch);
            else                      m.df.context(c, batch);
            return;
        }
        if (!m.have_mtp) {
            rad_step_fail(c, "the batch asks for a drafter pass and no drafter is declared: the "
                             "container has neither an `mtp.` block nor a `draft.` one, or "
                             "declare ran at max_spec 0");
            return;
        }
        m.mtp.step(c, batch);
        return;
    }

#if !QWEN35_MOE && !QWEN35_BF16
    bool pipe_failed = false;
    if (const int32_t* pcu = pipe_ready(c, batch, m, &pipe_failed)) {
        step_pipelined(c, batch, m, pcu);
        return;
    }
    if (pipe_failed) return;
#endif

    RAD_ISSUE(c, m.op_embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.w_tok),
              brows(m.b_x, batch->n_tok));
    m.mrows.step(c, batch, m.b_x, batch->n_tok);
#if QWEN35_BF16
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.b_x, batch->n_tok), RAD_NONE);
    const int64_t T = batch->n_tok;
    for (int64_t li = 0; li < (int64_t)m.layers.size(); ++li) {
        const Layer& l = m.layers[(size_t)li];
        if (l.cs_in >= 0) {
            if (l.full) RAD_ISSUE(c, l.attn.nq_h.op, brows(m.b_x, T), RAD_W(l.attn.w_norm), brows(m.a_h.x, T));
            else        RAD_ISSUE(c, l.gdn.nq_h.op,  brows(m.b_x, T), RAD_W(l.gdn.w_norm),  brows(m.a_h.x, T));
            m.calib.tap(c, (size_t)l.cs_in, T);
        }
        if (l.full) l.attn.step(c, batch);
        else        l.gdn.step(c, batch);
        if (l.cs_o >= 0) m.calib.tap(c, (size_t)l.cs_o, T);
        if (l.cs_mlp >= 0) {
            RAD_ISSUE(c, l.mlp.nq_h.op, brows(m.b_x, T), RAD_W(l.mlp.w_norm), brows(m.a_h.x, T));
            m.calib.tap(c, (size_t)l.cs_mlp, T);
        }
        l.mlp.step(c, batch);
        if (l.cs_down >= 0) m.calib.tap(c, (size_t)l.cs_down, T);
        step_relay(c, m, li, T);
        l.proj.step(c, batch, 0, T);
        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] != (int)li) continue;
            RAD_ISSUE(c, m.op_tap, brows(m.b_x, T),
                      bcol(m.b_dfsrc, (int64_t)t * m.g.n_embd, m.g.n_embd, T));
        }
    }
    RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.a_h.x, T));
    if (m.cs_head >= 0) m.calib.tap(c, (size_t)m.cs_head, T);
    m.calib.after_step(c, T);
#else
    /* The vocab shard's reduction, only where layer 0's norm does not fold it. At tp1 there is no
     * op; at tp2 the fused norm normally takes it (every step for n_embd 5120). The standalone op
     * stays declared because ar_fused_ok depends on T and the width, and an n_embd the compressed
     * wire cannot tile falls back to it. */
    if (m.op_embed_ar && !ar_wire_is_exact(m.g, batch->n_tok))
        RAD_ISSUE_N(c, m.op_embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.b_x, batch->n_tok), RAD_NONE);

    /* One rope-table fill per step for all attention layers, writing only this step's rows, and
     * only when the fused prologue serves the step (a prefill chunk takes the unfused pair). The
     * band comes from `qk_fuse_rows`, so the fill and its reader agree. */
    if (m.op_rope_cs && batch->n_tok <= qk_fuse_rows(m.g) && !rope_mixed(batch))
        RAD_ISSUE_N(c, m.op_rope_cs, batch->n_tok,
                    rope_pos1(batch, batch->n_tok), RAD_B(m.b_rope_cs));

    /* Decode steps of up to kPrefetchStepRows rows only. This ceiling decides, not
     * prefetch_beside's own (16): it is passed a height of 1 where the step qualifies. */
    const int64_t pf_h =
        batch->phase == RAD_PHASE_DECODE && batch->n_tok <= kPrefetchStepRows ? 1 : INT64_MAX;
    for (int64_t li = 0; li < (int64_t)m.layers.size(); ++li) {
        const Layer& l = m.layers[(size_t)li];
        if (l.full) l.attn.step(c, batch);
        else        l.gdn.step(c, batch);
        /* The calibration taps read the codes the block's GEMMs just read, before the next block's
         * norm rewrites the shared input planes. */
        if (l.cs_in >= 0) m.calib.tap(c, (size_t)l.cs_in, batch->n_tok);
        if (l.cs_o >= 0) m.calib.tap(c, (size_t)l.cs_o, batch->n_tok);
        prefetch_beside(c, l.op_pf_gu, l.pf_gu_w, pf_h);
        dbg_resid(c, (int)li, "mix", m.g.n_embd, m.b_x, m.a_h.x);
        l.mlp.step(c, batch);
        if (l.cs_mlp >= 0) m.calib.tap(c, (size_t)l.cs_mlp, batch->n_tok);
        if (l.cs_down >= 0) m.calib.tap(c, (size_t)l.cs_down, batch->n_tok);
        prefetch_beside(c, l.op_pf_next, l.pf_next_w, pf_h);
        dbg_resid(c, (int)li, "ffn", m.g.n_embd, m.b_x, m.a_h.x);
        step_relay(c, m, li, batch->n_tok);
        l.proj.step(c, batch, 0, batch->n_tok);

        /* The tap, after the layer: the drafter conditions on this layer's output, which the next
         * layer overwrites, so the rows are copied into this tap's column slice now. */
        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] != (int)li) continue;
            RAD_ISSUE(c, m.op_tap, brows(m.b_x, batch->n_tok),
                      bcol(m.b_dfsrc, (int64_t)t * m.g.n_embd, m.g.n_embd, batch->n_tok));
        }
    }

    m.calib.after_step(c, batch->n_tok);

    RAD_ISSUE(c, m.op_final_norm,
              brows(m.b_x, batch->n_tok), RAD_W(m.w_out_norm), brows(m.a_h.x, batch->n_tok));
#endif

    if (batch->n_out > 0) {
        if (m.op_logits_fill && plugin_words_cover_rows(batch)) {
            RAD_ISSUE_N(c, m.op_logits_fill, batch->n_out, brows(m.b_logits, batch->n_out));
            return;
        }
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.a_h.x, batch->n_tok),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        issue_logits(c, m, batch->n_out);
    }
}

/* ================================================================== the probe
 *
 * The speculation depth this container's drafter supports, answered before declare because
 * `max_spec` sizes the drafter's buffers, bands kernels and sets the scheduler's window.
 *
 * An MTP head is serial: depth d is d chained passes, so each extra token costs more as it gets
 * less likely. On Qwen3.8-27B-FP8 at two ranks throughput is flat across depths 2-4 and falls
 * after, so 3 is used.
 *
 * DFlash2 proposes the whole block in one pass, so its depth is the block length it was trained
 * at (block_size 8: one anchor and 7 mask positions), and any other depth is refused.
 *
 * 0 when the container carries no drafter. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* The vision tower's merged block, so a pass size the core picks itself is whole output rows. */
    if (VisionTower::present(meta)) {
        const int64_t k = rad_meta_geti(meta, "vision_config.spatial_merge_size", 0);
        if (k > 0 && k <= INT64_MAX / k) out->enc_merge = k * k;
    }
#if QWEN35_BF16
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->control_vector_ok = 1;
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    if (da && std::strstr(da, "DFlash2")) {
        const long long bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 8);
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 7;
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
#else
    /* The delta-net state cache is declared at RadBuildCtx::state_dtype. */
    out->state_f16_ok = 1;
    out->control_vector_ok = 1;
#if QWEN35_W8A8 && !QWEN35_MOE
    /* Chained launches pay on an int8 or a trellis trunk with and without its drafter: every
     * kernel of its decode chain has a chained form (libr4d's rad_kernel_chain), the two-rank
     * junctions among them. Qwen3.8-27B, ms a decode step unchained / chained, on two R9700: as
     * IQ8R 32.14 / 21.98 without a drafter and 36.54 / 26.52 with DFlash2 (40.75 / 32.09 at four
     * sequences), as IQ4R-S-V4 with DFlash2 29.32 / 20.46 (35.37 / 26.81). On one R9700, which
     * has no junction to wait behind, the IQ8R trunk measured 49.57 / 47.94 without a drafter and
     * 56.13 / 54.23 with DFlash2.
     *
     * Not the routed build: libr4d serves no chained form for its grouped GEMMs, router and
     * gather, and Qwen3.6-35B-A3B on two R9700s measured a decode step of 10.27 / 11.77 / 12.35 ms
     * at 1, 4 and 8 sequences with them against 10.25 / 11.58 / 12.25 without. (libr3d's routed
     * rows do have chained forms now; they stay opt-in below.) */
    out->chain_pays = RAD_CHAIN_ALWAYS;
#endif
#if QWEN35_MOE
    /* The routed build chains on gfx1100 (libr3d: moe_gemm_w4nl and
     * moe_router_gemm_topk_scatter_upto64 resolve `chain`): qwen3.5-35B-A3B on one RX 7900 XTX
     * decode 6.95 -> 6.14 ms/step. R9700 (libr4d) measured it 1-2% slower chained, so it is
     * opt-in until more boxes confirm. */
    if (const char* s = std::getenv("RADIANCE_QWEN35_MOE_CHAIN"))
        if (!std::strcmp(s, "1")) out->chain_pays = RAD_CHAIN_ALWAYS;
#endif
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    if (da && std::strstr(da, "DFlash2")) {
        const long long bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 8);
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 7;
        out->draft_depth_fixed = 1;   /* trained at exactly this block; any other is a refusal */
        /* Its proposals verified as a tree (dflash_tree, rad_drafter_tree), where the trunk's
         * layers have their tree forms (declare falls back to the chain where one has none);
         * `num-speculative-tokens` then counts the tree's nodes, up to 15. Qwen3.8-27B IQ6R-S-V4 on
         * one R9700, i8 KV, greedy, eight prompts of 800 tokens, one stream: the chain of 7 71.1
         * tok/s, a tree of 13 nodes 87.4. At the drafter's own depth (7, the default) the chain
         * runs; a tree is verified only when more nodes are asked for. The routed builds keep the
         * chain: no tree has been measured on them. */
#if !QWEN35_MOE
        out->tree_pays = 1;
#endif
        return RAD_OK;
    }
    if (meta_int2(meta, "qwen35.nextn_predict_layers", "mtp_num_hidden_layers", 0) > 0)
#if QWEN35_MOE
        out->draft_depth = 3;   /* the routed builds are unmeasured */
#else
        out->draft_depth = 5;   /* Qwen3.6-27B MTP on a 7900 XTX: depth sweep 1..5, reports/46b-spec-depth-defaults.md */
#endif
    return RAD_OK;
#endif
}

}  /* namespace QWEN35_NS */

#ifndef RAD_ARCH_NO_EXPORTS
/* One more level of expansion is required. RAD_ARCH_PLUGIN stringifies its NS argument to name
 * the plugin, and `#` applies to the parameter as written, so passing QWEN35_NS directly would
 * register "QWEN35_NS" for both builds. An argument not stringified in the intermediate macro is
 * expanded first, so these forward the expanded namespace. */
#define QWEN35_PROBE_X(NS)              RAD_ARCH_PROBE(NS)
#define QWEN35_PLUGIN_X(NS, ...)        RAD_ARCH_PLUGIN(NS, __VA_ARGS__)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
QWEN35_PROBE_X(QWEN35_NS)
#if QWEN35_BF16
QWEN35_PLUGIN_X(QWEN35_NS, QWEN35_ARCH_ID, "", "0.1.0",
                "Qwen3.5 / 3.6 / 3.8 dense (0.8B..27B), bf16 weights and activations, gated "
                "attention over paged KV every fourth layer and gated delta net between")
#elif QWEN35_MOE && QWEN35_W8A8
QWEN35_PLUGIN_X(QWEN35_NS, QWEN35_ARCH_ID, "w8a8_fwht128", "0.1.0",
                "Qwen3.5 / 3.6 MoE (35B-A3B), an int8 trunk and int8 experts: i8 weights rotated "
                "by a 128-wide Hadamard against int8 activations the same rotation quantises; the "
                "dense graph with a routed feed-forward (256 experts, 8 a token, and a shared "
                "expert), gated attention over paged KV every fourth layer and gated delta net "
                "between")
/* An imported checkpoint is never a rotated int8 trunk: qwen35moe_fp8 serves those. */
RAD_ARCH_SERVES_IMPORTS(0)
#elif QWEN35_MOE
QWEN35_PLUGIN_X(QWEN35_NS, QWEN35_ARCH_ID, "fp8_e4m3", "0.1.0",
                "Qwen3.5 / 3.6 MoE (35B-A3B), block-scaled fp8 weights and fp8 activations: the "
                "dense graph with a routed feed-forward (256 experts, 8 a token, and a shared "
                "expert), gated attention over paged KV every fourth layer and gated delta net "
                "between")
#elif QWEN35_W8A8
QWEN35_PLUGIN_X(QWEN35_NS, QWEN35_ARCH_ID, "w8a8_fwht128", "0.1.0",
                "Qwen3.5 / 3.6 / 3.8 dense (0.8B..27B), an int8 trunk: i8 weights with a bf16 "
                "scale a 128 of K, rotated by a 128-wide Hadamard, against int8 activations the "
                "same rotation quantises; gated attention over paged KV every fourth layer and "
                "gated delta net between")
/* An imported checkpoint is never a rotated int8 trunk: qwen35_fp8 serves those. */
RAD_ARCH_SERVES_IMPORTS(0)
#else
QWEN35_PLUGIN_X(QWEN35_NS, QWEN35_ARCH_ID, "fp8_e4m3", "0.1.0",
                "Qwen3.5 / 3.6 / 3.8 dense (0.8B..27B), block-scaled fp8 weights and fp8 "
                "activations, gated attention over paged KV every fourth layer and gated delta "
                "net between")
#endif
#endif
