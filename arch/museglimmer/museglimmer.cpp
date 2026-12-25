/* museglimmer_ct.cpp -- Meta's Muse Glimmer 30B under compressed-tensors quantisation.
 *
 * The same graph arch/museglimmer/museglimmer.cpp declares at the unquantised release, with every trunk
 * linear encoding-aware (arch/gemma3's G3Linear shape, gemma4_bf16's G4Linear grids): the weight's
 * container encoding picks the op. Plain bf16 rides `gemm_nt`; the symmetric int4/int8 grid the
 * museglimmer-30b-w4a8 recipe writes (`codes=i4/i8 group=128 scale=f16`) rides quant_act_i8 +
 * gemm_nt_q at w4a8 / w8a8; asymmetric int4/int5 affine per
 * [1 x 128] (`codes=u4/u5 zero=u8 group=128 scale=f16`) rides quant_act_i8g + gemm_nt_q at
 * w4a8i8_asym / w5a8i8, with the a16 low-latency decode form w4a16_asym / w5a16 under 64 rows;
 * int8 a 128 (i8g) rides gemm_nt_q at i8a8. Anything else is refused by name. A vision linear is
 * BF16, or int8 with a bf16 scale per (row, 128 of K) read by gemm_i8a8_row; block FP8 is retired.
 * The stem, position table, norms and biases stay BF16 and are refused by name if quantised.
 *
 * Rotated i8a8h trunks are detected from the first rotated trunk linear before any activation is
 * declared; any trunk linear may stay plain bf16 beside them (a measured mix). IQ8R uses a
 * 256-column scale group; computed-trellis IQR (including IQ4R-V4) uses 128. Both reuse LinearQ's
 * encoding-aware IQR views and GEMMs. The two centered pre-norms produce rotated int8 pairs, the
 * gated product produces the down-projection pair, and o_proj quantises its gated attention input.
 * q, gate, k and v share one pair. Every rotated trunk linear must use the same family at the same
 * group, and every other one must be plain bf16 (it rides gemm_nt over the bf16 row the producer
 * writes beside the codes); any other mix fails at declaration with the offending name.
 *
 * The lm_head is declared at whatever the model holds (weight_codes_dtype): bf16, or a recipe-made
 * int8 head (`codes=i8 group=128 scale=bf16`), which `logits_gemm` then reads with the int8 head
 * kernel. The drafter reads the same declared head.
 */
#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "rad_block_museglimmer_vision.h"
#include <arch/rad_block_dflash2.h>
#include <arch/rad_block_dflash1.h>
#include <arch/rad_calib_full.h>
#include "rad_museglimmer_chat.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* Older ABI-52 hosts lack this optional query. Keep the private head there. */
#pragma weak rad_same_bf16_matrix

namespace museglimmer {

using namespace rad::arch;

static bool muse_draft_is_dflash2(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "DFlash2");
}

/* The family's shape, as the bf16 plugin states it: 52 layers, hidden 6656, ffn 19968, vocab
 * 202048; sliding_window 2048 with the sliding layers owning the rotary; q and the output gate
 * separate checkpoint tensors; four centered norms a layer; a weightless q/k RMS norm with
 * qk_scale_factor on the query; a weightless embedding norm; a plain-gain final norm carrying
 * output_multiplier before the tanh softcap.
 */

/* ---- one trunk linear, encoding-aware (shared with gemma3 / gemma4 via rad_gemma_linear.h). */
#include <arch/rad_gemma_linear.h>
using MlLinear = G4Linear;

/* A layer's seven trunk linears, in declaration order; bit i of Layer::rot is kTrunkLinear[i]. */
constexpr const char* kTrunkLinear[7] = { "attn_q",      "attn_gate",   "attn_k",  "attn_v",
                                          "attn_output", "ffn_gate_up", "ffn_down" };
enum : uint8_t {
    kRotQ = 1, kRotGate = 2, kRotK = 4, kRotV = 8, kRotO = 16, kRotGU = 32, kRotDown = 64,
    kRotIn = kRotQ | kRotGate | kRotK | kRotV,
};

/* Fused exact-wire sandwich + IQ8R (256-group) rotated int8 quantisation junction:
 *   all_reduce(x) -> rmsnorm(w_post, post_eps, wadd=1) -> res += pv ->
 *   rmsnorm(w, eps, wadd=1) -> Hadamard/IQ8R quant(q8, s8)
 * Passes out_bf16 = RAD_NONE because q/gate/k/v/gate_up read only the q8/s8 pair when q8_fed. */
struct MuseJunction {
    rad_op     op = 0;
    rad_op     op_sp = 0;
    int64_t    hi = 0;
    int64_t    sp_lo = 4, sp_hi = 16;
    rad_buf    x = 0, res = 0, q8 = 0, s8 = 0;
    rad_weight w = 0, wp = 0;

    int declare(RadBuilder* b, const Geom& g, double post_eps, rad_buf x_, rad_buf res_,
                rad_weight w_, rad_weight wp_, const ActQ& into, int64_t max_rows,
                bool full_res = false, bool allow_sp = false) {
        x = x_; res = res_; w = w_; wp = wp_; q8 = into.q8; s8 = into.s8;
        if (!x || !res || !w || !wp || !q8 || !s8 || max_rows < 1) return RAD_OK;
        const int64_t band = std::min<int64_t>(g.max_tok, max_rows);
        if (!rad_op_declared(b, "ar_rmsnorm_post_had_quant_i8g")) return RAD_OK;
        const RadParam p[] = {
            RAD_RANGE("M", 1, band), RAD_INT("n", g.n_embd),
            RAD_F64("eps", g.eps), RAD_F64("post_eps", post_eps),
            RAD_INT("group", 256), RAD_INT("world_size", g.world),
            RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0),
            RAD_INT("wire", 0),
        };
        const rad_weight ws[2] = { w, wp };
        op = rad_decl_op(b, "ar_rmsnorm_post_had_quant_i8g", p, (int)(sizeof p / sizeof p[0]),
                         ws, 2);
        if (!op) return RAD_OK;
        const rad_buf rd[2] = { x, res };
        const rad_buf wr[4] = { x, res, q8, s8 };
        rad_op_reads(b, op, rd, 2);
        rad_op_writes(b, op, wr, 4);
        hi = band;
        if (allow_sp && g.world == 4 && g.max_tok >= sp_lo) {
            const int64_t top = std::min<int64_t>(g.max_tok, sp_hi);
            const RadParam ps[] = {
                RAD_RANGE("M", 1, top), RAD_INT("n", g.n_embd),
                RAD_F64("eps", g.eps), RAD_F64("post_eps", post_eps),
                RAD_INT("group", 256), RAD_INT("world_size", g.world),
                RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0),
                RAD_INT("wire", 0), RAD_INT("sp", full_res ? 2 : 1),
            };
            op_sp = rad_decl_op(b, "ar_rmsnorm_post_had_quant_i8g", ps,
                                (int)(sizeof ps / sizeof ps[0]), ws, 2);
            if (op_sp) {
                rad_op_reads(b, op_sp, rd, 2);
                rad_op_writes(b, op_sp, wr, 4);
                sp_hi = top;
            }
        }
        return RAD_OK;
    }
    bool fits(int64_t T) const { return op && T >= 1 && T <= hi; }
    void step(RadCtx* c, int64_t T) const {
        const rad_op o = (op_sp && T >= sp_lo && T <= sp_hi) ? op_sp : op;
        RAD_ISSUE_N(c, o, T, brows(x, T), brows(res, T), RAD_W(w), brows(q8, T), brows(s8, T),
                    RAD_NONE, RAD_W(wp));
    }
};

/* One trunk layer. The rope ops exist only where layer_rope_theta says so; the branch is fixed
 * per layer by the model. */
/* A prefill step at least this many rows in each slice can split in two and overlap its
 * all-reduces with the other slice's compute (trunk_overlap). */
static constexpr int64_t kOverlapRows = 512;

struct Layer {
    int full = 0;      /* full attention (no window, no rope in this family) */
    int rope = 0;      /* carries a rotary (the sliding layers) */

    rad_weight w_norm = 0, w_post = 0;
    rad_weight w_fnorm = 0, w_fpost = 0;
    MlLinear lq, lgate, lk, lv, lo, lgu, ldown;

    /* The seven rotated linears in an IQ8R or IQR trunk, at gemm_nt_q i8a8h. The pre-norms
     * write their int8 pair as rmsnorm_had_quant_i8g when available; the gated product writes the
     * down-projection pair as gated_had_quant_i8g. Otherwise the first consumer quantises with
     * had_quant_act_i8g. `rot_group` is 256 for IQ8R, 128 for computed-trellis IQR. */
    LinearQ    rq, rgate, rk, rv, ro, rgu, rdown;
    NormQuant nq_attn, nq_ffn;
    GateQuant gq_ffn;
    MuseJunction j_am, j_ma;
    /* Which of the seven are rotated (kRot*): all in a whole rotated trunk, none in a plain one. A
     * rotated trunk may keep any linear plain bf16 (a recipe's measured promotions); that linear
     * rides gemm_nt over the bf16 plane its producer writes beside the codes. */
    uint8_t rot = 0;
    /* Which of the seven the trunk probe already name-mapped (kRot* bits): asking a weight's
     * encoding needs its map first in rad-convert, so the probe makes it and the declare below
     * does not make it again. */
    uint8_t premap = 0;

    rad_op op_norm = 0, op_qn = 0, op_kn = 0, op_rq = 0, op_rk = 0;
    rad_op op_qkv_store = 0, op_kv = 0, op_attn = 0, op_gate_q = 0, op_gate_mul = 0, op_sig = 0, op_mul = 0, op_ar = 0;
    /* One gemm_nt_q_multi launch for prefill's q|gate|k|v where the library serves it. */
    rad_op op_qkv_multi = 0;
    rad_op op_fused_att = 0, op_fused_ffn = 0;
    rad_op op_post = 0, op_add = 0;
    rad_op op_fnorm = 0, op_act = 0, op_far = 0, op_fpost = 0, op_fadd = 0;
    /* Lane-1 all-reduce forms for the prefill overlap (overlap 1). */
    rad_op op_ar_att_ov = 0, op_ar_ff_ov = 0;

    /* The layer's calibration inputs (rad_calib_full.h): -1 where the run does not record it. */
    int cs_in = -1, cs_o = -1, cs_mlp = -1, cs_down = -1;
};

struct Model {
    Names nm{""};
    Geom  g{};        /* the trunk geometry, the rank's shard of it */
    Geom  g_rope{};   /* the same, with the sliding layers' rotary base (decl_rope reads theta) */
    float qk_mult  = 0;   /* qk_scale_factor */
    float post_eps = 0;   /* post_norm_eps */
    float out_mult = 0;   /* output_multiplier */
    float softcap  = 0;   /* final_logit_softcapping; 0: none */
    int64_t window = 0;   /* sliding_window */

    rad_kvgroup kv_win = 0, kv_full = 0;

    /* the residual stream and the two vocabulary edges */
    rad_buf b_x = 0, b_h = 0, b_hout = 0, b_logits = 0;
    rad_buf b_q = 0, b_gate = 0, b_k = 0, b_v = 0, b_attn = 0;
    rad_buf b_gu = 0, b_ffn = 0;

    /* A rotated-int8 trunk, its family read from the first rotated trunk linear (layer 0's q in a
     * whole rotated trunk). `iq8r` is the wide-group (256) case; IQR-V4 is computed trellis/MAD
     * at group 128. Every other trunk linear is the same family at the same group or plain bf16. */
    bool   rotated_i8 = false, iq8r = false, iqr_v4 = false;
    bool   fuse_junc = false;
    int64_t rot_group = RAD_SCALE_GROUP;
    ActQ a_h{}, a_attn{}, a_ffn{};

    rad_weight w_tok = 0, w_out_norm = 0, w_lm_head = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_embed_norm = 0;
    rad_op op_final_norm = 0, op_gather = 0, op_logits = 0, op_cap = 0;

    /* ---- media (arch/museglimmer/rad_block_museglimmer_vision.h): the vision tower and the scatter of
     * its rows, declared only when the container carries a tower and the deployment asked for
     * media. The tower is declared last, so its activations share the arena with every buffer
     * above. */
    bool      media = false;
    rad_op    op_media_rows = 0;
    MuseTower vit{};

    /* ---- Meta's DFlash or incoai's DFlash2, selected by draft.architectures. */
    bool        have_df = false, have_df2 = false;
    MuseDflash  df{};
    MuseDflash::Wire dfw{};
    Dflash2     df2{};
    Dflash2::Wire df2w{};
    MuseTaps    taps{};
    rad_kvgroup kv_draft = 0;

    /* A prefill step of 2 * kOverlapRows rows or more runs as two slices, each slice's all-reduces
     * on the runtime's second lane beside the other slice's compute. Set at declare. */
    bool       overlap = false;

    /* The slices' attention, one KV group's trimmed context end for slice A (kv_len_trim). */
    struct SliceTrim {
        rad_kvgroup kv = 0;
        rad_op      op = 0;
        rad_buf     used = 0;
    };
    SliceTrim trim[2]{};
    int       n_trim = 0;
    bool      slice_attn = false;
    rad_buf trim_kv(rad_kvgroup kv) const {
        for (int i = 0; i < n_trim; ++i)
            if (trim[i].kv == kv) return trim[i].used;
        return 0;
    }

    std::vector<Layer> layers;

    /* --calib-dir: the whole Hessian of every linear's input over a --calib-corpus run. */
    CalibFull calib;
    int       cs_head = -1;
};

/* Declare runs once per rank of an instance, on the rank's own thread (spec §1, §9); every
 * instance's state is its slot's (rad_build_slot / rad_slot). */
static Model g_model[MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    /* A routed model is not this family. */
    if (meta->n_expert > 0) {
        fprintf(stderr, "radiance: museglimmer refuses a checkpoint with %lld experts\n",
                (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }

    Geom&  g  = m.g;
    Names& nm = m.nm;

    /* ---- the family's own config. Everything that changes the mathematics is required or read
     * from the family defaults the reference config class states; a wrong default yields fluent
     * wrong text, so nothing here falls back to a "reasonable" value silently. */
    m.qk_mult  = (float)meta_text_getf(meta, "qk_scale_factor", 3.87);
    m.post_eps = (float)meta_text_getf(meta, "post_norm_eps", 1e-8);
    m.out_mult = (float)meta_text_getf(meta, "output_multiplier", 0.19611613513818404);
    m.softcap  = (float)meta_text_getf(meta, "final_logit_softcapping", 20.0);
    m.window   = meta_text_geti(meta, "sliding_window", 2048);
    const double theta_rope = meta_text_getf(meta, "rope_parameters.rope_theta",
                                    meta_text_getf(meta, "rope_theta", 0.0));
    if (!(m.qk_mult > 0.0f) || !(m.out_mult > 0.0f) || !(m.post_eps > 0.0f) || m.window <= 0 ||
        !(theta_rope > 0.0)) {
        fprintf(stderr, "radiance: museglimmer: qk_scale_factor %g output_multiplier %g "
                        "post_norm_eps %g sliding_window %lld rope theta %g are all required\n",
                (double)m.qk_mult, (double)m.out_mult, (double)m.post_eps,
                (long long)m.window, theta_rope);
        return RAD_E_INVAL;
    }
    if (g.rope_mc) {
        fprintf(stderr, "radiance: museglimmer: the trunk has one-component rotary; a container "
                        "with mrope_section is not this family\n");
        return RAD_E_UNSUPPORTED;
    }

    /* The rotary width is the full head: rope_parameters has no partial_rotary_factor and the
     * reference rotates all of head_dim. */
    const int64_t n_rot = g.head_dim;

    /* ---- layer kinds. The config ships `layer_types`; where it does not (a GGUF container), the
     * interval rule stands in. The two must agree where both exist: the schedule decides which
     * layers keep a long context, and a wrong layer still generates fluent text. */
    std::vector<int> full;
    const char* kinds = meta_text_gets(meta, "layer_types", nullptr);
    if (kinds && *kinds)
        RAD_ARCH_TRY(parse_layer_kinds("museglimmer", kinds, {"full_attention"},
                                       "sliding_attention", &full));
    const int64_t interval = 4;
    if ((int64_t)full.size() < g.n_layer) {
        full.assign((size_t)g.n_layer, 0);
        for (int64_t l = 0; l < g.n_layer; ++l) full[(size_t)l] = is_full_attention(l, interval);
        if (kinds && *kinds)
            rad_note(b, "the container's layer_types named %zu layers and the model has %lld; "
                        "building the full-attention layers by the interval %lld",
                    full.size() - (size_t)g.n_layer + (size_t)g.n_layer, (long long)g.n_layer,
                    (long long)interval);
    } else {
        for (int64_t l = 0; l < g.n_layer; ++l) {
            if ((full[(size_t)l] != 0) != is_full_attention(l, interval)) {
                fprintf(stderr, "radiance: museglimmer: layer_types makes layer %lld %s and "
                                "full_attention_interval %lld makes it %s\n",
                        (long long)l, full[(size_t)l] ? "full" : "sliding", (long long)interval,
                        is_full_attention(l, interval) ? "full" : "sliding");
                return RAD_E_UNSUPPORTED;
            }
        }
    }

    /* Per-layer rotary: the shipped `layer_rope_theta`, else the family pattern (theta on the
     * sliding layers, 0 -- NoPE -- on the full ones). */
    std::vector<float> theta((size_t)g.n_layer, 0.0f);
    const char* thetas = meta_text_gets(meta, "layer_rope_theta", nullptr);
    if (thetas && *thetas) {
        size_t i = 0;
        for_each_token(thetas, [&](const char* t, size_t n) {
            if (i >= theta.size()) return false;
            const std::string tok(t, n);
            char* e = nullptr;
            const double v = std::strtod(tok.c_str(), &e);
            theta[i++] = e == tok.c_str() ? -1.0f : (float)v;
            return true;
        });
        if (i < theta.size()) {
            fprintf(stderr, "radiance: museglimmer: layer_rope_theta names %zu layers and the "
                            "model has %lld\n", i, (long long)g.n_layer);
            return RAD_E_INVAL;
        }
    } else {
        for (int64_t l = 0; l < g.n_layer; ++l)
            theta[(size_t)l] = full[(size_t)l] ? 0.0f : (float)theta_rope;
    }
    for (int64_t l = 0; l < g.n_layer; ++l) {
        if (!(theta[(size_t)l] >= 0.0f)) {
            fprintf(stderr, "radiance: museglimmer: layer_rope_theta[%lld] is not a number\n",
                    (long long)l);
            return RAD_E_INVAL;
        }
    }

    /* The rotary scaling is read into the rope Geom, against the sliding layers' own base: the
     * extension reaches their rope and leaves the NoPE full layers untouched (they have no rotary
     * to scale); the mechanical extension past the trained positions is the no-keys default. */
    m.g_rope          = g;
    m.g_rope.theta    = (float)theta_rope;
    RAD_ARCH_TRY(yarn_from(m.g_rope, meta, "", g.head_dim));

    const int64_t q_dim  = g.q_dim();
    const int64_t kv_dim = g.kv_dim();

    /* ---- two KV groups (spec §7.2): the sliding layers' pool recycles blocks below the window,
     * the full layers' does not. A group with no bound layers is a declare error. */
    const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
    RadKVGroupDecl sd{};
    sd.kind      = RAD_KV_WINDOW;
    sd.dtype     = kvdt;
    sd.window    = m.window;
    sd.n_head_kv = g.n_head_kv;
    sd.head_dim  = g.head_dim;
    m.kv_win = rad_decl_kv_group(b, nm.f("kv_sliding"), &sd);
    RadKVGroupDecl gd{};
    gd.kind      = RAD_KV_FULL;
    gd.dtype     = kvdt;
    gd.n_head_kv = g.n_head_kv;
    gd.head_dim  = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f("kv_full"), &gd);
    g.kv_dtype = rad_dtype_name(kvdt);
    if (m.kv_win == 0 || m.kv_full == 0) {
        fprintf(stderr, "radiance: museglimmer: a KV group failed to declare\n");
        return RAD_E_INVAL;
    }

    /* ---- the trunk's form, read from layer 0's q projection before any activation is declared:
     * IQ8R and computed-trellis IQR activations carry an int8 code pair. The probe maps layer 0's
     * q weight, so neither linear maps it again. */
    const char* const pre = "model.language_model.layers";
    m.layers.resize((size_t)g.n_layer);
    RAD_ARCH_TRY(m.layers[0].rq.probe(b, nm, g, nm.f("blk.0.attn_q"),
                                      { nm.ckpt("%s.0.self_attn.q_proj.weight", pre) }));
    int64_t q_run = 0;
    m.layers[0].premap = kRotQ;
    /* Make linear i of layer l's name map, once. rad_weight_encoding answers a name only after
     * its map (in rad-convert the recipe is matched through it), so the trunk probe and rot_mask
     * map each linear before they ask; the declares then pass no sources for it. */
    auto premap = [&](int l, int i) -> int {
        Layer& ly = m.layers[(size_t)l];
        const uint8_t bit = (uint8_t)(1u << i);
        if (ly.premap & bit) return RAD_OK;
        static const char* const kSrc[7] = { "self_attn.q_proj", "self_attn.gate_proj",
                                             "self_attn.k_proj", "self_attn.v_proj",
                                             "self_attn.o_proj", nullptr, "mlp.down_proj" };
        const char* wn = nm.f("blk.%d.%s.weight", l, kTrunkLinear[i]);
        if (i == 5)
            RAD_ARCH_TRY(map_linear(b, wn, { nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, (long long)l),
                                             nm.ckpt("%s.%lld.mlp.up_proj.weight", pre, (long long)l) }));
        else
            RAD_ARCH_TRY(map_linear(b, wn, { nm.ckpt("%s.%lld.%s.weight", pre, (long long)l,
                                                     kSrc[i]) }));
        ly.premap |= bit;
        return RAD_OK;
    };
    for (int l = 0; l < g.n_layer && !m.rotated_i8; ++l)
        for (int ti = 0; ti < 7; ++ti) {
            const char* t = kTrunkLinear[ti];
            RAD_ARCH_TRY(premap(l, ti));
            RadEncoding e{};
            if (!weight_enc(b, nm.f("blk.%d.%s.weight", l, t), &e)) continue;
            m.iq8r = linear_is_iq8r(e);
            m.iqr_v4 = !m.iq8r && linear_w8h_form(e) == W8hForm::Trellis && linear_w8h_mad(e);
            m.rotated_i8 = m.iq8r || m.iqr_v4;
            if (!m.rotated_i8) continue;
            m.rot_group = linear_w8h_group(e);
            if (m.iqr_v4 && l == 0 && ti == 0) {
                const RadEncPlane* tp = rad_enc_plane(&e, "trellis");
                if (tp && tp->block[0] > 0) q_run = tp->block[0];
            }
            break;
        }
    if (m.iqr_v4 && q_run == 0) {
        RadEncoding e0{};
        if (weight_enc(b, nm.f("blk.0.attn_q.weight"), &e0)) {
            const RadEncPlane* tp = rad_enc_plane(&e0, "trellis");
            if (tp && tp->block[0] > 0) q_run = tp->block[0];
        }
    }
    /* IQR-V4's computed trellis tail-bites over runs of `tcq_rows` weight rows, and IQ8R's
     * activations scale per 256 columns: the feed-forward share starts and ends on a whole
     * aligned block (trellis run or activation group). Probe layer 0's gate_up now to read the
     * trellis run width; the block's later declare reuses that map. */
    int64_t ff_align = m.iq8r ? m.rot_group : 0, ff_lo = 0, ff_hi = 0;
    if (m.iqr_v4) {
        RAD_ARCH_TRY(m.layers[0].rgu.probe(
            b, nm, g, nm.f("blk.0.ffn_gate_up"),
            { nm.ckpt("%s.0.mlp.gate_proj.weight", pre),
              nm.ckpt("%s.0.mlp.up_proj.weight", pre) }));
        RadEncoding egu{};
        if (weight_enc(b, nm.f("blk.0.ffn_gate_up.weight"), &egu)) {
            const RadEncPlane* tp = rad_enc_plane(&egu, "trellis");
            if (tp && tp->block[0] > 0) ff_align = tp->block[0];
        }
    }
    if (!aligned_shard_span(g.n_ff_all, g.world, g.rank, ff_align, &ff_lo, &ff_hi)) {
        fprintf(stderr, "radiance: museglimmer: feed-forward width %lld does not split over %d "
                        "ranks%s\n", (long long)g.n_ff_all, g.world,
                ff_align > 0 ? " on whole aligned blocks" : "");
        return RAD_E_UNSUPPORTED;
    }
    if (ff_align > 0) g.n_ff = ff_hi - ff_lo;
    if (m.rotated_i8 && (g.n_embd % m.rot_group || q_dim % m.rot_group ||
                         g.n_ff % m.rot_group)) {
        fprintf(stderr, "radiance: museglimmer: the rotated trunk's %lld-column activation group "
                        "does not divide this rank's widths (hidden %lld, attention %lld, "
                        "feed-forward %lld)\n", (long long)m.rot_group, (long long)g.n_embd,
                (long long)q_dim, (long long)g.n_ff);
        return RAD_E_UNSUPPORTED;
    }
    /* An IQR-V4 q/gate rank narrower than the trellis run loads the whole containing run and
     * feeds its slice to the GEMM at `w_row`; the continuation of the first row tile stays in
     * the stored run instead of crossing ranks. */
    bool q_extended = false;
    int64_t q_w_row = 0, q_span_lo = 0, q_span_hi = 0;
    if (m.iqr_v4 && q_run > q_dim) {
        const int64_t q_full = q_dim * g.world;
        if (q_run <= q_full) {
            if (q_run % q_dim || q_full % q_run) {
                fprintf(stderr, "radiance: museglimmer: attention width %lld over %d ranks does "
                                "not split on %lld-row trellis runs\n", (long long)q_full,
                        g.world, (long long)q_run);
                return RAD_E_UNSUPPORTED;
            }
            q_extended = true;
            const int64_t row0 = (int64_t)g.rank * q_dim;
            q_span_lo = (row0 / q_run) * q_run;
            q_span_hi = q_span_lo + q_run;
            q_w_row = row0 - q_span_lo;
        }
    }

    /* ---- activation buffers, sized at max_tok and shared by every layer; liveness over the
     * declared read and write sets fits them in one arena (spec §3.1). */
    m.b_x    = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_h    = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_q    = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.b_gate = decl_b(b, nm.f("attn_gate"),g.act_dtype, {g.max_tok, q_dim});
    m.b_k    = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_v    = decl_b(b, nm.f("attn_v"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_attn = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});
    m.b_gu   = decl_b(b, nm.f("gate_up"),  g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn  = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    /* Rotated int8 pairs, one scale per row and `rot_group` columns. The two centered pre-norms
     * can fuse normalization and quantisation; the gated product can fuse its quantiser. The
     * attention gate/multiply stays BF16, so o_proj quantises that product separately. */
    if (m.rotated_i8) {
        m.a_h.x = m.b_h;
        RAD_ARCH_TRY(m.a_h.declare_qs(b, nm, g, "h", g.n_embd, 0, true, false, m.rot_group));
        m.a_h.q8_fed = m.a_h.q8_rot = rad_op_declared(b, "rmsnorm_had_quant_i8g") != 0;
        m.a_attn.x = m.b_attn;
        RAD_ARCH_TRY(m.a_attn.declare_qs(b, nm, g, "attn_out", q_dim, 0, true, false,
                                         m.rot_group));
        m.a_attn.q8_fed = m.a_attn.q8_rot = rad_op_declared(b, "gate_had_quant_i8g") != 0;
        m.a_ffn.x = m.b_ffn;
        RAD_ARCH_TRY(m.a_ffn.declare_qs(b, nm, g, "ffn", g.n_ff, 0, true, false, m.rot_group));
        m.a_ffn.q8_fed = m.a_ffn.q8_rot = rad_op_declared(b, "gated_had_quant_i8g") != 0;
    }
    /* The lm_head runs over the sampled rows only (RadBatch::out_ids), not the whole step. */
    m.b_hout   = decl_b(b, nm.f("h_out"),   g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits = decl_b(b, nm.f("logits"),  RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the drafter's taps, declared before the trunk's layers: the buffer planner takes
     * lifetimes in declaration order (see the bf16 plugin's note). */
    if (ctx->max_spec > 0 && m.taps.read(meta, g.n_layer) > 0) {
        RAD_ARCH_TRY(m.taps.declare(b, nm, g, g.max_tok, m.b_x, g.act_dtype));
        if (m.taps.n <= 0) {
            fprintf(stderr, "radiance: museglimmer: the container carries a drafter whose "
                            "draft.target_layer_ids name no layer of this %lld-layer trunk\n",
                    (long long)g.n_layer);
            return RAD_E_INVAL;
        }
    }


    /* ---- vocabulary edges, both row-sharded. The 30B does not tie its head; the second source
     * serves family members that do, first present wins. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("model.language_model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("model.language_model.embed_tokens.weight")));

    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    /* A plain RMSNorm with a gain: declared at f32, cast at load, read with wadd 0. */
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_BF16, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_lm_head  = decl_w(b, nm.f("output.weight"),
                          weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                          {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.w_tok)),
                    {}, {m.b_x});
    if (g.world > 1)
        m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);
    /* The embedding norm, after the vocabulary shard's reduction: a weightless RMS norm at
     * rms_norm_eps, in place. Weightless because MuseGlimmerTextNormedEmbedding has no gain. */
    m.op_embed_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                         {m.b_x}, {m.b_x});

    /* The encoder's rows overwrite the lookup before its reduction (as rad_block_vit.h's
     * MediaRows): declared only when the tower is served, issued on the passes that carry rows,
     * so the reduction counts each row once. */
    m.media = MuseTower::present(meta) && ctx->max_enc_patches > 0;
    if (m.media)
        m.op_media_rows = rw(b, RAD_OP(b, "scatter_rows",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                          {m.b_x}, {m.b_x});

    /* ---- calibration: the widest split input bounds the Hessian's width. */
    RAD_ARCH_TRY(m.calib.begin(b, nm, g, ctx, g.n_layer,
                               std::max({g.n_embd, q_dim * g.world, g.n_ff_all}),
                               std::max({g.n_embd, q_dim * g.world, g.n_ff_all})));

    /* ---- the layers. */
    /* The attention scale stays 1/sqrt(head_dim): the query's qk_scale_factor rides the q norm's
     * `mult`. */

    /* One rotated linear: IQ8R must stay IQ8R; IQR-V4 must be a computed MAD trellis. LinearQ
     * selects the stored code/trellis/scale views and gemm_nt_q i8a8h at the proper scale group. */
    auto rot_linear = [&](int64_t l, LinearQ& L, const char* base,
                          std::initializer_list<const char*> src, int64_t n_out, int64_t n_in,
                          int shard, const ActQ& a, rad_buf y,
                          std::initializer_list<int64_t> parts,
                          int64_t span_lo = 0, int64_t span_hi = 0,
                          int64_t expect_run = 0) -> int {
        if (!L.mapped) RAD_ARCH_TRY(L.probe(b, nm, g, base, src));
        const char* wn = nm.f("%s.weight", base);
        RadEncoding e{};
        const bool known = weight_enc(b, wn, &e);
        const W8hForm form = known ? linear_w8h_form(e) : W8hForm::None;
        const bool valid = known && (m.iq8r ? linear_is_iq8r(e)
                                             : m.iqr_v4 && form == W8hForm::Trellis &&
                                                   linear_w8h_mad(e));
        if (!valid || linear_w8h_group(e) != m.rot_group) {
            char en[256] = "plain bf16";
            if (known) rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s; a linear of this %s trunk is %s at group "
                            "%lld or plain bf16\n", wn, en,
                    m.iq8r ? "IQ8R" : "computed-trellis IQR",
                    m.iq8r ? "IQ8R" : "computed-trellis IQR", (long long)m.rot_group);
            return RAD_E_DTYPE;
        }
        if (expect_run > 0) {
            const RadEncPlane* tp = rad_enc_plane(&e, "trellis");
            if (!tp || tp->block[0] != expect_run) {
                fprintf(stderr, "radiance: '%s' has trellis runs of %lld rows, not the %lld-row "
                                "run its rank slice expects\n", wn,
                        (long long)(tp ? tp->block[0] : 0), (long long)expect_run);
                return RAD_E_DTYPE;
            }
        }
        return L.declare(b, nm, g, base, n_out, n_in, shard, grp_layer((int)l), src, a, y, 0,
                         parts, span_lo, span_hi);
    };
    /* Which of layer l's linears are rotated: in a rotated trunk every linear but a plain bf16 one
     * (rot_linear refuses any other form by name); none in a plain trunk. */
    auto rot_mask = [&](int l, uint8_t* out) -> int {
        *out = 0;
        if (!m.rotated_i8) return RAD_OK;
        uint8_t mask = 0;
        for (int i = 0; i < 7; ++i) {
            RAD_ARCH_TRY(premap(l, i));
            RadEncoding e{};
            const bool known = weight_enc(b, nm.f("blk.%d.%s.weight", l, kTrunkLinear[i]), &e);
            const bool bf16 = !known || (rad_enc_is(&e, "plain") && e.n_planes == 1 &&
                                         e.plane[0].dtype == RAD_BF16);
            if (!bf16) mask |= (uint8_t)(1u << i);
        }
        *out = mask;
        return RAD_OK;
    };
    /* A plain bf16 (or plain-trunk) linear: its sources, or none where premap made its map. */
    auto plain_linear = [&](Layer& ly, int i, MlLinear& L, const char* base,
                            std::initializer_list<const char*> src, int64_t n_out, int64_t n_in,
                            int shard, int l, rad_buf a, rad_buf y,
                            std::initializer_list<int64_t> parts = {},
                            const MlLinear* in_from = nullptr) -> int {
        if (ly.premap & (1u << i))
            return L.declare(b, nm, g, base, {}, n_out, n_in, shard, grp_layer(l), a, y, parts,
                             in_from);
        return L.declare(b, nm, g, base, src, n_out, n_in, shard, grp_layer(l), a, y, parts,
                         in_from);
    };
    int n_plain = 0;   /* bf16 linears beside a rotated trunk, for the note */
    /* The pre-norms' geometry for NormQuant, which reads `wadd` from it: this family's input
     * and pre-feed-forward norms are centered, x_hat * (1 + w), at rms_norm_eps. */
    Geom gn = g;
    gn.wadd = 1.0f;
    const bool fuse_nq = m.iqr_v4 && m.rotated_i8 && m.a_h.q8_fed && !m.calib.on;
    const bool fuse_post = fuse_nq && rad_op_declared(b, "rmsnorm_post_had_quant_i8g");
    auto layer_tapped = [&](int64_t li) {
        for (int t = 0; t < m.taps.n; ++t)
            if (m.taps.layer[t] == (int)li) return true;
        return false;
    };

    for (int l = 0; l < g.n_layer; ++l) {
        Layer&   lay  = m.layers[(size_t)l];
        lay.full     = full[(size_t)l];
        lay.rope     = theta[(size_t)l] > 0.0f;
        RAD_ARCH_TRY(rot_mask(l, &lay.rot));
        {   /* a rotated linear premap mapped: its probe does not map it again */
            LinearQ* const rl[7] = { &lay.rq, &lay.rgate, &lay.rk, &lay.rv,
                                     &lay.ro, &lay.rgu,   &lay.rdown };
            for (int i = 0; i < 7; ++i)
                if (lay.premap & (1u << i)) rl[i]->mapped = true;
        }
        if (m.rotated_i8)
            for (int i = 0; i < 7; ++i) n_plain += !(lay.rot & (1u << i));
        const bool   glob = lay.full;
        rad_kvgroup  kg   = glob ? m.kv_full : m.kv_win;
        const Geom&  gr   = lay.rope ? m.g_rope : m.g;

        /* -- weights. Shapes are [out, in]; gemm_nt reads B transposed. The linears are declared
         * encoding-aware; the norm gains stay in their source bf16 (exact in f32). q is declared
         * first: gate, k and v quantise its same norm output and, on the grouped grids, read its
         * int8 pair (MlLinear::in_from). */
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.%lld.input_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post.weight", l),
                              nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                              nm.ckpt("%s.%lld.pre_feedforward_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_post.weight", l),
                              nm.ckpt("%s.%lld.post_feedforward_layernorm.weight", pre, (long long)l)));

        lay.w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_BF16, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        lay.w_post = decl_w(b, nm.f("blk.%d.attn_post.weight", l), RAD_BF16, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        lay.w_fnorm  = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_BF16, {g.n_embd},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        lay.w_fpost  = decl_w(b, nm.f("blk.%d.ffn_post.weight", l), RAD_BF16, {g.n_embd},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

        /* -- ops, in run order except attn_paged, declared before kv_store like every family: the
         * two touch disjoint buffers and the block size comes from the resolved kernel. */
        /* A rotated trunk can fuse the centered norm and its int8 pair into one pass; an IQR-V4
         * trunk can absorb the preceding branch's post-norm and the residual add into it. */
        if (fuse_post && l > 0 && !layer_tapped(l - 1)) {
            lay.op_fused_att = rw(b, RAD_OP(b, "rmsnorm_post_had_quant_i8g",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                             RAD_F64("eps", g.eps), RAD_F64("eps_post", m.post_eps),
                                             RAD_INT("group", m.rot_group), RAD_STR("dtype", g.dtype),
                                             RAD_F64("wadd", 1.0), RAD_F64("wadd_post", 1.0)),
                                  RAD_WEIGHTS(m.layers[(size_t)l - 1].w_fpost, lay.w_norm)),
                              {m.b_h, m.b_x}, {m.b_x, m.a_h.cq(), m.a_h.cs()});
        } else if (fuse_nq && l > 0 && !layer_tapped(l - 1))
            RAD_ARCH_TRY(lay.nq_attn.declare(b, gn, lay.w_norm, m.b_h, m.a_h, g.n_embd, m.b_x));
        else if ((lay.rot & kRotIn) && m.a_h.q8_fed)
            RAD_ARCH_TRY(lay.nq_attn.declare(b, gn, lay.w_norm, m.b_x, m.a_h, g.n_embd));
        else
            lay.op_norm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                           RAD_F64("eps", g.eps), RAD_F64("wadd", 1.0),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(lay.w_norm)),
                            {m.b_x}, {m.b_h});
        const char* const src_q = nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l);
        const char* const src_gate =
            nm.ckpt("%s.%lld.self_attn.gate_proj.weight", pre, (long long)l);
        const char* const src_k = nm.ckpt("%s.%lld.self_attn.k_proj.weight", pre, (long long)l);
        const char* const src_v = nm.ckpt("%s.%lld.self_attn.v_proj.weight", pre, (long long)l);
        const bool kv_repl = g.world > g.n_head_kv_all;
        const int64_t kv_lo = kv_repl ? g.kv_off : 0;
        const int64_t kv_hi = kv_repl ? g.kv_off + kv_dim : 0;
        const int64_t kv_all = g.n_head_kv_all * g.head_dim;
        if (lay.rot & kRotIn) {
            /* The rotated ones of q, gate, k and v read one int8 pair of the norm output: the
             * norm's, or the first rotated one's own quantiser where the norm writes none; those
             * after it read the pair as fed. A plain bf16 one reads the norm's bf16 row. */
            ActQ h_shared = m.a_h;
            h_shared.q8_fed = h_shared.q8_rot = true;
            if (q_extended) {
                lay.rq.w_rows = lay.rgate.w_rows = q_run;
                lay.rq.w_row = lay.rgate.w_row = q_w_row;
            }
            bool first = true;
            struct In { uint8_t bit; LinearQ* r; MlLinear* p; const char* t; const char* src;
                        int64_t n; rad_buf y; bool is_kv; bool is_q; };
            const In ins[4] = { { kRotQ, &lay.rq, &lay.lq, "attn_q", src_q, q_dim, m.b_q, false, true },
                                { kRotGate, &lay.rgate, &lay.lgate, "attn_gate", src_gate, q_dim,
                                  m.b_gate, false, true },
                                { kRotK, &lay.rk, &lay.lk, "attn_k", src_k, kv_dim, m.b_k, true, false },
                                { kRotV, &lay.rv, &lay.lv, "attn_v", src_v, kv_dim, m.b_v, true, false } };
            for (const In& x : ins) {
                const char* base = nm.f("blk.%d.%s", (int)l, x.t);
                if (lay.rot & x.bit) {
                    const int64_t lo = x.is_kv ? kv_lo : (x.is_q && q_extended ? q_span_lo : 0);
                    const int64_t hi = x.is_kv ? kv_hi : (x.is_q && q_extended ? q_span_hi : 0);
                    const int64_t er = x.is_q ? q_run : 0;
                    RAD_ARCH_TRY(rot_linear(l, *x.r, base, {x.src}, x.n, g.n_embd, RAD_SHARD_ROW,
                                            first ? m.a_h : h_shared, x.y, {}, lo, hi, er));
                    first = false;
                } else {
                    RAD_ARCH_TRY(plain_linear(lay, __builtin_ctz(x.bit), *x.p, base, {x.src},
                                              x.n, g.n_embd, RAD_SHARD_ROW, (int)l, m.b_h, x.y));
                    if (x.is_kv && kv_repl)
                        RAD_ARCH_TRY(x.p->span_parts(b, &kv_lo, &kv_hi, &kv_all, 1));
                }
            }
        } else {
            /* The linears, declared in run order after the norm that feeds them: q first, so
             * gate, k and v quantise its same norm output and, on the grouped grids, read its
             * int8 pair (MlLinear::in_from). o and down are cut along K, in whole scale groups. */
            RAD_ARCH_TRY(plain_linear(lay, 0, lay.lq, nm.f("blk.%d.attn_q", (int)l), {src_q},
                                      q_dim, g.n_embd, RAD_SHARD_ROW, (int)l, m.b_h, m.b_q));
            RAD_ARCH_TRY(plain_linear(lay, 1, lay.lgate, nm.f("blk.%d.attn_gate", (int)l),
                                      {src_gate}, q_dim, g.n_embd, RAD_SHARD_ROW, (int)l, m.b_h,
                                      m.b_gate, {}, &lay.lq));
            RAD_ARCH_TRY(plain_linear(lay, 2, lay.lk, nm.f("blk.%d.attn_k", (int)l), {src_k},
                                      kv_dim, g.n_embd, RAD_SHARD_ROW, (int)l, m.b_h, m.b_k, {},
                                      &lay.lq));
            RAD_ARCH_TRY(plain_linear(lay, 3, lay.lv, nm.f("blk.%d.attn_v", (int)l), {src_v},
                                      kv_dim, g.n_embd, RAD_SHARD_ROW, (int)l, m.b_h, m.b_v, {},
                                      &lay.lq));
            if (kv_repl) {
                RAD_ARCH_TRY(lay.lk.span_parts(b, &kv_lo, &kv_hi, &kv_all, 1));
                RAD_ARCH_TRY(lay.lv.span_parts(b, &kv_lo, &kv_hi, &kv_all, 1));
            }
        }
        if (m.rotated_i8 && m.iqr_v4 && m.rot_group == RAD_SCALE_GROUP &&
            ((lay.rot & kRotIn) == kRotIn) &&
            (g.n_embd % 256) == 0 && (q_dim % 128) == 0 && (kv_dim % 128) == 0 &&
            lay.rq.w_rows == lay.rq.N && lay.rgate.w_rows == lay.rgate.N &&
            lay.rq.iqr && lay.rgate.iqr && lay.rk.iqr && lay.rv.iqr &&
            lay.rq.w && lay.rgate.w && lay.rk.w && lay.rv.w &&
            lay.rq.ws && lay.rgate.ws && lay.rk.ws && lay.rv.ws &&
            rad_op_declared(b, "gemm_nt_q_multi")) {
            const rad_op qm = RAD_OP_OPT(
                b, "gemm_nt_q_multi",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("K", g.n_embd),
                           RAD_INT("group", m.rot_group), RAD_STR("dtype", lay.rq.qdt_name),
                           RAD_INT("N0", lay.rq.N), RAD_INT("N1", lay.rgate.N),
                           RAD_INT("N2", lay.rk.N), RAD_INT("N3", lay.rv.N),
                           RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0),
                           RAD_INT("src3", 0)),
                RAD_WEIGHTS(lay.rq.w, lay.rq.ws, lay.rgate.w, lay.rgate.ws,
                            lay.rk.w, lay.rk.ws, lay.rv.w, lay.rv.ws));
            if (qm && rad_op_resolved(b, qm))
                lay.op_qkv_multi = rw(b, qm, {m.a_h.cq(), m.a_h.cs()},
                                      {m.b_q, m.b_gate, m.b_k, m.b_v});
        }
        /* Fuse weightless Q/K RMSNorm, optional sliding NeoX RoPE (with YaRN), and paged KV store
         * into one chained launch when supported (head_dim 128/256/512, bf16); otherwise declare
         * the separate ops. The attention op below asks for RAD_KV_BLOCK; the group's block size
         * can only be read back once that op has resolved, which is after this point. */
        if ((g.head_dim == 128 || g.head_dim == 256 || g.head_dim == 512) &&
            !std::strcmp(g.dtype, "bf16") && rad_op_declared(b, "qkv_norm_rope_kv_store")) {
            const RadParam qp[] = {
                RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                RAD_F64("theta", gr.theta), RAD_F64("eps", g.eps),
                RAD_F64("scale", gr.rope_scale), RAD_STR("mode", "neox"),
                RAD_INT("rotary_dim", lay.rope ? n_rot : 0),
                RAD_F64("q_mult", (double)m.qk_mult), RAD_INT("v_norm", 0),
                RAD_STR("dtype", g.dtype), RAD_INT("block_size", RAD_KV_BLOCK),
                RAD_STR("kv_dtype", g.kv_dtype),
            };
            const Geom& qg = lay.rope ? gr : g;
            lay.op_qkv_store = decl_rotary(b, qg, "qkv_norm_rope_kv_store", qp,
                                           (int)(sizeof(qp) / sizeof(qp[0])), nullptr, 0, true);
            if (lay.op_qkv_store)
                rw(b, lay.op_qkv_store, {m.b_q, m.b_k, m.b_v}, {m.b_q, m.b_k});
        }
        if (!lay.op_qkv_store) {
            /* the q/k norms are weightless (no gain operand), the query carrying qk_scale_factor on
             * `mult`. Both run in place: a row's scale is computed before the row is written. */
            lay.op_qn = rw(b, RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                         RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                         RAD_F64("mult", (double)m.qk_mult), RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                          {m.b_q}, {m.b_q});
            lay.op_kn = rw(b, RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                         RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                          {m.b_k}, {m.b_k});

            if (lay.rope) {
                lay.op_rq = rw(b, decl_rope(b, gr, g.max_tok, g.head_dim, g.n_head, 0, n_rot, "neox"),
                               {m.b_q}, {m.b_q});
                lay.op_rk = rw(b, decl_rope(b, gr, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, "neox"),
                               {m.b_k}, {m.b_k});
            }
        }

        lay.op_attn = rw(b, rad_decl_op(b, "attn_paged",
                             RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                        RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                        RAD_INT("causal", 1),
                                        RAD_INT("window", glob ? 0 : m.window),
                                        RAD_INT("n_head", g.n_head),
                                        RAD_INT("block_size", RAD_KV_BLOCK),
                                        RAD_INT("max_seqs", g.max_seqs),
                                        RAD_INT("max_ctx", g.max_ctx),
                                        RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                             RAD_NOWEIGHTS),
                         {m.b_q}, {m.b_attn});

        if (!lay.op_qkv_store)
            lay.op_kv = rw(b, RAD_OP(b, "kv_store",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                          RAD_INT("n_head_kv", g.n_head_kv),
                                          RAD_INT("block_size", rad_kv_block_size(b, kg)),
                                          RAD_STR("kv_dtype", g.kv_dtype)),
                               RAD_NOWEIGHTS),
                           {m.b_k, m.b_v}, {});

        /* out = attn * sigmoid(gate); a rotated trunk fuses gate, product and o_proj's
         * rotated int8 quantiser into one gate_had_quant_i8g when a library serves it.
         * Otherwise fused act_mul when declared, else sigmoid + mul. */
        if ((lay.rot & kRotO) && m.a_attn.q8_fed)
            lay.op_gate_q = rw(b, RAD_OP(b, "gate_had_quant_i8g",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                             RAD_INT("group", m.rot_group), RAD_STR("dtype", g.dtype),
                                             RAD_STR("act", "sigmoid")),
                                  RAD_NOWEIGHTS),
                                {m.b_gate, m.b_attn},
                                {m.a_attn.cq(), m.a_attn.cs(), m.b_attn});
        else if (rad_op_declared(b, "act_mul")) {
            lay.op_gate_mul = rw(b, RAD_OP_OPT(b, "act_mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                             RAD_STR("act", "sigmoid"), RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                                 {m.b_gate, m.b_attn}, {m.b_attn});
        }
        if (!lay.op_gate_q && !lay.op_gate_mul) {
            lay.op_sig = rw(b, RAD_OP(b, "sigmoid",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                           RAD_INT("n", g.head_dim), RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {m.b_gate}, {m.b_gate});
            lay.op_mul = rw(b, RAD_OP(b, "mul",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {m.b_attn, m.b_gate}, {m.b_attn});
        }
        const char* const src_o = nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l);
        /* A rotated o_proj quantises its gated product into its int8 pair. */
        if (lay.rot & kRotO)
            RAD_ARCH_TRY(rot_linear(l, lay.ro, nm.f("blk.%d.attn_output", (int)l), {src_o},
                                    g.n_embd, q_dim, RAD_SHARD_COL, m.a_attn, m.b_h, {}));
        else
            RAD_ARCH_TRY(plain_linear(lay, 4, lay.lo, nm.f("blk.%d.attn_output", l), {src_o},
                                      g.n_embd, q_dim, RAD_SHARD_COL, l, m.b_attn, m.b_h));

        if (g.world > 1)
            lay.op_ar = decl_all_reduce(b, g, m.b_h);
        /* The branch's own norm, at post_norm_eps, before the residual add; an IQR-V4 trunk folds
         * both into the following pre-norm's fused op. */
        if (!fuse_post) {
            lay.op_post = rw(b, RAD_OP(b, "rmsnorm",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                            RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                            RAD_STR("dtype", g.dtype)),
                                 RAD_WEIGHTS(lay.w_post)),
                             {m.b_h}, {m.b_h});
            lay.op_add = rw(b, RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {m.b_x, m.b_h}, {m.b_x});
        }

        /* ---- the feed-forward, the same double norm. A rotated gate/up can fuse the norm and pair. */
        if (fuse_post)
            lay.op_fused_ffn = rw(b, RAD_OP(b, "rmsnorm_post_had_quant_i8g",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_F64("eps", g.eps),
                                              RAD_F64("eps_post", m.post_eps),
                                              RAD_INT("group", m.rot_group),
                                              RAD_STR("dtype", g.dtype),
                                              RAD_F64("wadd", 1.0), RAD_F64("wadd_post", 1.0)),
                                   RAD_WEIGHTS(lay.w_post, lay.w_fnorm)),
                               {m.b_h, m.b_x}, {m.b_x, m.a_h.cq(), m.a_h.cs()});
        else if (fuse_nq)
            RAD_ARCH_TRY(lay.nq_ffn.declare(b, gn, lay.w_fnorm, m.b_h, m.a_h, g.n_embd, m.b_x));
        else if ((lay.rot & kRotGU) && m.a_h.q8_fed)
            RAD_ARCH_TRY(lay.nq_ffn.declare(b, gn, lay.w_fnorm, m.b_x, m.a_h, g.n_embd));
        else
            lay.op_fnorm = rw(b, RAD_OP(b, "rmsnorm",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                             RAD_F64("eps", g.eps), RAD_F64("wadd", 1.0),
                                             RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(lay.w_fnorm)),
                          {m.b_x}, {m.b_h});
        const char* const src_gate_ff = nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, (long long)l);
        const char* const src_up = nm.ckpt("%s.%lld.mlp.up_proj.weight", pre, (long long)l);
        const char* const src_down = nm.ckpt("%s.%lld.mlp.down_proj.weight", pre, (long long)l);
        /* gate|up in the checkpoint's row order, two row parts; then silu(gate) * up. A rotated
         * gate/up reads the norm's pair; a plain bf16 one its bf16 row. Where down_proj is rotated
         * and `a_ffn` is fed, gated_had_quant_i8g writes down_proj's int8 pair, and the bf16 product
         * only when the calibration taps read it (down_proj reads codes alone). Otherwise
         * silu_mul writes the product, which a rotated down_proj quantises and a bf16 one reads. */
        if (lay.rot & kRotGU) {
            RAD_ARCH_TRY(rot_linear(l, lay.rgu, nm.f("blk.%d.ffn_gate_up", (int)l),
                                    {src_gate_ff, src_up}, 2 * g.n_ff, g.n_embd, RAD_SHARD_ROW,
                                    m.a_h, m.b_gu, {g.n_ff, g.n_ff}, ff_lo, ff_hi));
            if (ff_align > 0 && g.world > 1) {
                const int64_t lo2[2] = { ff_lo, ff_lo }, hi2[2] = { ff_hi, ff_hi },
                              tot2[2] = { g.n_ff_all, g.n_ff_all };
                RAD_ARCH_TRY(lay.rgu.span_parts(b, lo2, hi2, tot2, 2));
            }
        } else {
            RAD_ARCH_TRY(plain_linear(lay, 5, lay.lgu, nm.f("blk.%d.ffn_gate_up", l),
                                      {src_gate_ff, src_up}, 2 * g.n_ff, g.n_embd, RAD_SHARD_ROW,
                                      l, m.b_h, m.b_gu, {g.n_ff, g.n_ff}));
            if (ff_hi > 0) {
                const int64_t lo2[2] = { ff_lo, ff_lo }, hi2[2] = { ff_hi, ff_hi },
                              tot2[2] = { g.n_ff_all, g.n_ff_all };
                RAD_ARCH_TRY(lay.lgu.span_parts(b, lo2, hi2, tot2, 2));
            }
        }
        if ((lay.rot & kRotDown) && m.a_ffn.q8_fed)
            RAD_ARCH_TRY(lay.gq_ffn.declare(b, g, m.b_gu, m.a_ffn, g.n_ff, "silu", 0,
                                            m.calib.records(l)));
        else
            lay.op_act = rw(b, RAD_OP(b, "silu_mul",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                          {m.b_gu}, {m.b_ffn});
        if (lay.rot & kRotDown) {
            RAD_ARCH_TRY(rot_linear(l, lay.rdown, nm.f("blk.%d.ffn_down", (int)l), {src_down},
                                    g.n_embd, g.n_ff, RAD_SHARD_COL, m.a_ffn, m.b_h, {}, ff_lo,
                                    ff_hi));
        } else {
            RAD_ARCH_TRY(plain_linear(lay, 6, lay.ldown, nm.f("blk.%d.ffn_down", l), {src_down},
                                      g.n_embd, g.n_ff, RAD_SHARD_COL, l, m.b_ffn, m.b_h));
            if (ff_hi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, lay.ldown.w, ff_lo, ff_hi));
        }
        if (g.world > 1)
            lay.op_far = decl_all_reduce(b, g, m.b_h);
        const bool fpost_fused = fuse_post && l + 1 < g.n_layer && !layer_tapped(l);
        if (!fpost_fused) {
            lay.op_fpost = rw(b, RAD_OP(b, "rmsnorm",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                             RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_WEIGHTS(lay.w_fpost)),
                              {m.b_h}, {m.b_h});
            lay.op_fadd = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                              {m.b_x, m.b_h}, {m.b_x});
        }

        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, kg));

        /* -- calibration taps, the same four a dense family records. */
        if (m.calib.records(l)) {
            const std::string L = std::string(pre) + "." + std::to_string(l);
            lay.cs_in = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".input",
                                      L + ".self_attn.q_proj," + L + ".self_attn.k_proj," +
                                      L + ".self_attn.v_proj," + L + ".self_attn.gate_proj",
                                      m.b_h, g.n_embd, g.n_embd));
            lay.cs_o = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".self_attn.o_proj.input", L + ".self_attn.o_proj",
                                      m.b_attn, q_dim, q_dim * g.world));
            lay.cs_mlp = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".pre_feedforward.input",
                                      L + ".mlp.gate_proj," + L + ".mlp.up_proj",
                                      m.b_h, g.n_embd, g.n_embd));
            lay.cs_down = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".mlp.down_proj.input", L + ".mlp.down_proj",
                                      m.b_ffn, g.n_ff, g.n_ff_all));
        }
    }

    /* ---- the prefill overlap (trunk_overlap): two row slices whose all-reduces ride the second
     * lane beside the other slice's compute. The exact wire keeps a slice's bits the whole step's;
     * calibration taps and drafter taps are not sliced here. */
    m.overlap = g.world > 1 && g.wire_exact && m.rotated_i8 &&
                g.max_tok >= 2 * kOverlapRows && !m.calib.on;
    for (const Layer& lay : m.layers) m.overlap = m.overlap && lay.op_ar && lay.op_far;
    if (m.overlap) RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_h));
    if (m.overlap) {
        auto lane_ar = [&]() {
            return rw(b, RAD_OP(b, "all_reduce",
                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                    RAD_RANGE("numel", kOverlapRows * g.n_embd,
                                              g.max_tok * g.n_embd),
                                    RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                    RAD_INT("min_bytes", g.wire_min_bytes),
                                    RAD_INT("overlap", 1)),
                         RAD_NOWEIGHTS),
                      {m.b_h}, {m.b_h});
        };
        for (Layer& lay : m.layers) {
            lay.op_ar_att_ov = lane_ar();
            lay.op_ar_ff_ov  = lane_ar();
        }
    }
    /* Per-slice attention: a slice A's context ends at its last row (kv_len_trim), and a one-sequence
     * step only. Attention runs one slice at a time so every reduction has the other slice's
     * attention or feed-forward behind it. */
    if (m.overlap && rad_op_declared(b, "kv_len_trim")) {
        bool ok = !g.rope_mc;
        for (const Layer& lay : m.layers)
            ok = ok && lay.op_attn && lay.op_qn && lay.op_kn && lay.op_kv &&
                 (lay.op_gate_q || (lay.op_sig && lay.op_mul));
        for (const Layer& lay : m.layers) {
            if (!ok) break;
            const rad_kvgroup kv = lay.full ? m.kv_full : m.kv_win;
            if (m.trim_kv(kv)) continue;
            if (m.n_trim == 2) { ok = false; break; }
            Model::SliceTrim& t = m.trim[m.n_trim];
            t.kv = kv;
            t.used = decl_b(b, nm.f("slice_used_%d", m.n_trim), RAD_I32, {g.max_seqs});
            ok = t.used && rad_buf_concurrent(b, t.used) == RAD_OK;
            t.op = ok ? rw(b, RAD_OP(b, "kv_len_trim",
                                RAD_PARAMS(RAD_RANGE("trim", 1, g.max_tok),
                                           RAD_INT("max_seqs", g.max_seqs)),
                                RAD_NOWEIGHTS),
                           {}, {t.used})
                      : 0;
            ok = ok && t.op;
            ++m.n_trim;
        }
        m.slice_attn = ok && m.n_trim > 0;
    }

    /* ---- fused exact-wire sandwich + IQ8R quantisation junctions (ar_rmsnorm_post_had_quant_i8g).
     * Replaces all_reduce + post-norm + add + next pre-norm/quant on eligible attn and FFN
     * junctions (the last layer feeds the plain-gain final norm, wadd=0). MuseJunction passes
     * out_bf16 = RAD_NONE, so j_am requires a rotated gate_up and j_ma requires all four of the
     * next layer's attention input projections (q, gate, k, v) to be rotated. Disabled during calib. */
    if (m.iq8r && m.rotated_i8 && m.rot_group == 256 && m.a_h.q8_fed &&
        (g.world == 2 || g.world == 4) && g.wire_exact && !m.calib.on &&
        g.n_embd % 256 == 0 && g.n_embd <= 28672 &&
        rad_op_declared(b, "ar_rmsnorm_post_had_quant_i8g")) {
        const int64_t max_rows = g.world == 4 ? std::min<int64_t>(g.max_tok, 32) : g.max_tok;
        const bool allow_sp = (g.world == 4);
        bool ok = true, any = false;
        for (size_t li = 0; li < m.layers.size(); ++li) {
            Layer& lay = m.layers[li];
            const bool last_layer = (li + 1 == m.layers.size());
            const bool next_ma = !last_layer && ((m.layers[li + 1].rot & kRotIn) == kRotIn);
            if (lay.rot & kRotGU) {
                /* If the next consumer of b_x is unfused (last layer or next layer cannot fuse
                 * j_ma), gather full residual (sp=2). */
                RAD_ARCH_TRY(lay.j_am.declare(b, g, m.post_eps, m.b_h, m.b_x, lay.w_fnorm,
                                              lay.w_post, m.a_h, max_rows,
                                              last_layer || !next_ma, allow_sp));
                if (!lay.j_am.op) ok = false;
                else any = true;
            }
            if (next_ma) {
                bool tapped = false;
                for (int t = 0; t < m.taps.n; ++t)
                    if (m.taps.layer[t] == (int)li) tapped = true;
                const bool next_am = (m.layers[li + 1].rot & kRotGU) != 0;
                RAD_ARCH_TRY(lay.j_ma.declare(b, g, m.post_eps, m.b_h, m.b_x,
                                              m.layers[li + 1].w_norm, lay.w_fpost, m.a_h, max_rows,
                                              tapped || !next_am, allow_sp));
                if (!lay.j_ma.op) ok = false;
                else any = true;
            }
        }
        m.fuse_junc = ok && any;
    }

    /* ---- the head. The final norm is a plain RMSNorm (wadd 0) that also carries the logits'
     * pre-scale: its output feeds only the head, so mult here is logits * output_multiplier
     * exactly. */
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                        RAD_F64("mult", (double)m.out_mult), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.b_h});
    if (m.calib.on && m.calib.hi == g.n_layer) {
        m.cs_head = (int)m.calib.sites.size();
        RAD_ARCH_TRY(m.calib.site(b, g, -1, "lm_head.input", "lm_head", m.b_h, g.n_embd, g.n_embd));
    }

    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.b_h}, {m.b_hout});
    m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(m.w_lm_head)),
                     {m.b_hout}, {m.b_logits});
    /* cap * tanh(x / cap) over the f32 logits, after the pre-scale. */
    if (m.softcap > 0.0f) {
        m.op_cap = rw(b, RAD_OP(b, "logit_softcap",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n", g.n_vocab), RAD_F64("cap", (double)m.softcap),
                                     RAD_STR("dtype", "f32")),
                          RAD_NOWEIGHTS),
                      {m.b_logits}, {m.b_logits});
        if (!m.op_cap)
            rad_note(b, "warning: no kernel serves `logit_softcap` (load libr4d or libavx), so "
                        "the logits skip %g * tanh(x / %g): greedy output is unchanged, sampled "
                        "output draws from a sharper distribution", (double)m.softcap,
                    (double)m.softcap);
    }

    /* ---- media: the vision tower, declared last so its activations share the arena with every
     * buffer above (the trunk's weights were mapped and declared first). A tower linear is BF16
     * or int8 with a bf16 scale per (row, 128 of K); block FP8 is retired. The stem, norms and
     * biases stay BF16, which the tower refuses by name if a recipe quantised them. */
    if (m.media) {
        const char* tower_srcs[] = {
            nm.ckpt("model.vision_tower.patch_embedder.patch_embedding.weight"),
            nm.ckpt("model.vision_tower.layers.0.attn.q_proj.weight"),
            nm.ckpt("model.vision_tower.layers.0.mlp.fc1.weight"),
            nm.ckpt("model.vision_adapter.fc1.weight"),
            nm.ckpt("model.vision_projection.weight"),
        };
        for (const char* src : tower_srcs) {
            RadEncoding te{};
            if (!weight_enc(b, src, &te)) continue;
            const bool plain = rad_enc_is(&te, "plain") && te.n_planes == 1 &&
                               te.plane[0].dtype == RAD_BF16;
            if (plain || linear_is_w8(te)) continue;
            if (const char* gone = linear_retired(te))
                return linear_refuse_retired(src, gone);
            char ten[256];
            rad_enc_format(&te, ten, sizeof ten);
            fprintf(stderr, "radiance: '%s' is %s; a vision linear is BF16 or int8 with a bf16 "
                            "scale per (row, 128 of K)\n", src, ten);
            return RAD_E_DTYPE;
        }
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer));
    }

    /* ---- the drafter is declared last so its buffers cannot overlap trunk temporaries. */
    if (m.taps.n > 0) {
        if (muse_draft_is_dflash2(meta)) {
            Dflash2MetaOpts o{};
            o.log_prefix   = "radiance: museglimmer";
            o.base_layer   = (int)g.n_layer;
            o.n_taps       = m.taps.n;
            o.prefetch     = (int64_t)12 << 20;
            o.src_buf      = m.taps.src;
            o.tok_embd     = m.w_tok;
            o.head_w       = m.w_lm_head;
            o.kv_repl_ok   = true;
            o.check_embd   = true;
            o.short_block  = true;
            o.allow_escale = true;
            o.allow_logits = true;
            /* Share the target logits kernel only for an identical, unsharded BF16 head.
             * Leave quantised drafts and paths with a separate logit transform alone. */
            auto equal = rad_same_bf16_matrix;
            if (equal && m.w_lm_head && g.world == 1 && g.act_dtype == RAD_BF16 &&
                rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0) == 0.0 &&
                equal(b, "output.weight", "dflash.draft_head.weight", g.n_vocab_all, g.n_embd)) {
                m.df2.w_thead = m.w_lm_head;
                rad_note(b, "DFlash2 shares the identical BF16 target head (F32 logits)");
            }
            o.allow_couple = true;
            o.ff_align     = ff_align;
            RAD_ARCH_TRY(declare_dflash2_from_meta(b, nm, meta, ctx, g, o,
                                                   &m.df2, &m.df2w, &m.kv_draft));
            m.have_df2 = true;
        } else {
            RAD_ARCH_TRY(declare_muse_dflash(&m.df, &m.dfw, &m.kv_draft, b, nm, meta, ctx, g,
                                             m.taps, (int)g.n_layer, m.w_tok, m.w_lm_head));
            m.have_df = true;
        }
    }

    /* ---- notes for --debug-graph. */
    int64_t nfull = 0, nrope = 0;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        nfull += full[(size_t)l];
        nrope += theta[(size_t)l] > 0.0f;
    }
    rad_note(b, "rank %d/%d: %lld layers (%lld full attention, %lld sliding over a %lld-token "
                "window; %lld with rotary at theta %g), n_head=%lld n_head_kv=%lld head_dim=%lld "
                "n_ff=%lld vocab=[%lld,%lld)",
             g.rank, g.world, (long long)g.n_layer, (long long)nfull,
             (long long)(g.n_layer - nfull), (long long)m.window, (long long)nrope,
             theta_rope, (long long)g.n_head, (long long)g.n_head_kv, (long long)g.head_dim,
             (long long)g.n_ff, (long long)g.vocab_off, (long long)(g.vocab_off + g.n_vocab));
    rad_note(b, "centered norms (1 + w): input/pre at eps %g, post at eps %g; the final norm is a "
                "plain gain; the embedding and the q/k norms are weightless", (double)g.eps,
            (double)m.post_eps);
    rad_note(b, "attention scale 1/sqrt(%lld) with the query pre-scaled by qk_scale_factor %g; "
                "logits pre-scaled by output_multiplier %g%s%g",
             (long long)g.head_dim, (double)m.qk_mult, (double)m.out_mult,
             m.softcap > 0.0f ? " and soft-capped at " : "", (double)m.softcap);
    if (m.g_rope.theta != g.theta)
        rad_note(b, "rotary runs on the sliding layers only (theta %g); the full-attention layers "
                    "are NoPE", (double)m.g_rope.theta);
    if (m.rotated_i8)
        rad_note(b, "%s trunk: gemm_nt_q i8a8h over 128-wide Hadamard codes, one activation scale "
                    "per %lld K columns; the pre-norms %s, the gated product %s, o_proj quantises "
                    "its own input; q, gate, k and v read one pair",
                 m.iq8r ? "IQ8R" : "computed-trellis IQR", (long long)m.rot_group,
                 m.a_h.q8_fed ? "write the codes (rmsnorm_had_quant_i8g)"
                              : "are plain (q and gate/up quantise)",
                 m.a_ffn.q8_fed ? "writes down_proj's codes (gated_had_quant_i8g)"
                                : "is plain (down_proj quantises)");
    if (m.rotated_i8 && n_plain > 0)
        rad_note(b, "%d of the trunk's %lld linears are plain bf16 beside the rotated ones "
                    "(gemm_nt over the producers' bf16 rows)", n_plain, (long long)(7 * g.n_layer));
    rad_note(b, "logits for at most %lld sampled rows a step (of %lld tokens): gather_rows "
                "selects RadBatch::out_ids before the lm_head", (long long)g.max_logit_rows,
            (long long)g.max_tok);

    return RAD_OK;
}

/* q|gate|k|v in one gemm_nt_q_multi launch on passes that have prefill rows. */
static void qkv_multi_step(RadCtx* c, const Model& m, const Layer& y, int64_t T, int64_t r0,
                           int64_t n) {
    RAD_ISSUE_N(c, y.op_qkv_multi, n,
                brow_slice(m.a_h.cq(), r0, n, m.g.n_embd),
                brow_slice(m.a_h.cs(), r0, n, m.g.n_embd / m.rot_group),
                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                RAD_W(y.rq.w), RAD_W(y.rq.ws), RAD_W(y.rgate.w), RAD_W(y.rgate.ws),
                RAD_W(y.rk.w), RAD_W(y.rk.ws), RAD_W(y.rv.w), RAD_W(y.rv.ws),
                RAD_NONE, RAD_NONE,
                brow_slice(m.b_q, r0, n, m.g.q_dim()),
                brow_slice(m.b_gate, r0, n, m.g.q_dim()),
                brow_slice(m.b_k, r0, n, m.g.kv_dim()),
                brow_slice(m.b_v, r0, n, m.g.kv_dim()),
                RAD_NONE);
    (void)T;
}

/* ==================================================================== the prefill overlap
 *
 * A prefill step in two row slices, each slice's all-reduces on the second lane beside the other
 * slice's compute, as arch/gemma4_bf16's trunk_overlap. Attention runs whole between the slices:
 * both slices' q|k|v|gate projections and prologue run first, then the one attention block, then
 * each slice's o_proj, post-norm/add and feed-forward run as before. Only the exact wire, where
 * a slice folds its words as the whole step does. */
static int64_t overlap_split(const Model& m, int64_t T) {
    if (!m.overlap || T < 2 * kOverlapRows) return 0;
    int64_t k = ((T + 127) / 128) / 2;
    if ((k & 1) && k > 1) --k;        /* even 128-row slices: the 18-tile multi fills all 36 CUs */
    return k * 128;
}

static void trunk_overlap(RadCtx* c, const Model& m, const RadBatch* batch, int64_t cut) {
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    const int64_t a0 = 0, an = cut, b0 = cut, bn = T - cut;
    bool lanes_ok = true;
    /* An all-reduce in place over rows [r0, r0 + n) of `h`, on lane 1 behind lane 0. */
    auto reduce = [&](rad_op op, int64_t r0, int64_t n) {
        lanes_ok = lanes_ok && rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK;
        RAD_ISSUE_N(c, op, n * E, brow_slice(m.b_h, r0, n, E), RAD_NONE);
        lanes_ok = rad_lane(c, 0) == RAD_OK && lanes_ok;
    };
    /* The all-reduce and the fused FFN post-norm/quant that consumes it on lane 1, so the norm
     * rides behind the other slice's compute instead of the critical lane 0. */
    auto reduce_norm = [&](rad_op op, int64_t r0, int64_t n, const Layer& y) {
        lanes_ok = lanes_ok && rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK;
        RAD_ISSUE_N(c, op, n * E, brow_slice(m.b_h, r0, n, E), RAD_NONE);
        if (y.op_fused_ffn)
            RAD_ISSUE_N(c, y.op_fused_ffn, n,
                        brow_slice(m.b_h, r0, n, E), RAD_W(y.w_post),
                        brow_slice(m.b_x, r0, n, E), RAD_W(y.w_fnorm),
                        brow_slice(m.a_h.cq(), r0, n, E),
                        brow_slice(m.a_h.cs(), r0, n, E / m.rot_group));
        lanes_ok = rad_lane(c, 0) == RAD_OK && lanes_ok;
    };
    auto join_back = [&] { lanes_ok = rad_lane_join(c, 1, 0) == RAD_OK && lanes_ok; };

    auto proj = [&](const Layer& y, int64_t r0, int64_t n) {
        if (y.op_fused_att) {
            /* issued by join_ff of the previous layer, before its projections */
        } else if (y.nq_attn.op) y.nq_attn.step(c, T, r0, n);
        else
            RAD_ISSUE_N(c, y.op_norm, n, brow_slice(m.b_x, r0, n, E), RAD_W(y.w_norm),
                        brow_slice(m.b_h, r0, n, E));
        if (m.rotated_i8) {
            if (y.op_qkv_multi && batch->phase != RAD_PHASE_DECODE)
                qkv_multi_step(c, m, y, T, r0, n);
            else {
                y.rq.step(c, m.a_h, m.b_q, T, r0, n);
                y.rgate.step(c, m.a_h, m.b_gate, T, r0, n);
                y.rk.step(c, m.a_h, m.b_k, T, r0, n);
                y.rv.step(c, m.a_h, m.b_v, T, r0, n);
            }
        } else {
            y.lq.step_rows(c, m.b_h, m.b_q, r0, n);
            y.lgate.step_rows(c, m.b_h, m.b_gate, r0, n);
            y.lk.step_rows(c, m.b_h, m.b_k, r0, n);
            y.lv.step_rows(c, m.b_h, m.b_v, r0, n);
        }
    };

    auto attend = [&](const Layer& y, size_t li) {
        const rad_kvgroup kg = y.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table  : nullptr;
        const int32_t* used  = kvb ? kvb->seqused      : nullptr;
        RAD_ISSUE_N(c, y.op_qn, T * m.g.n_head, brows(m.b_q, T), RAD_NONE, brows(m.b_q, T));
        RAD_ISSUE_N(c, y.op_kn, T * m.g.n_head_kv, brows(m.b_k, T), RAD_NONE, brows(m.b_k, T));
        if (y.rope) {
            RAD_ISSUE(c, y.op_rq, brows(m.b_q, T), rope_posmc(m.g, batch, T));
            RAD_ISSUE(c, y.op_rk, brows(m.b_k, T), rope_posmc(m.g, batch, T));
        }
        RAD_ISSUE(c, y.op_kv, brows(m.b_k, T), brows(m.b_v, T), praw(slot, RAD_I32, T),
                  kv_cache(kg, (int)li));
        RAD_ISSUE_N(c, y.op_attn, batch->max_q_len,
                    brows(m.b_q, T), kv_cache(kg, (int)li),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(m.b_attn, T));
        if (y.op_gate_q)
            RAD_ISSUE_N(c, y.op_gate_q, T, brows(m.b_gate, T), brows(m.b_attn, T),
                        brows(m.a_attn.cq(), T), brows(m.a_attn.cs(), T), brows(m.b_attn, T));
        else {
            RAD_ISSUE_N(c, y.op_sig, T * m.g.n_head, brows(m.b_gate, T), brows(m.b_gate, T));
            RAD_ISSUE(c, y.op_mul, brows(m.b_attn, T), brows(m.b_gate, T), brows(m.b_attn, T));
        }
    };
    auto attend_slice = [&](const Layer& y, size_t li, int64_t r0, int64_t n, bool a_slice) {
        const rad_kvgroup kg = y.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table  : nullptr;
        const int64_t qd = m.g.q_dim(), kvd = m.g.kv_dim();
        RAD_ISSUE_N(c, y.op_qn, n * m.g.n_head, brow_slice(m.b_q, r0, n, qd), RAD_NONE,
                    brow_slice(m.b_q, r0, n, qd));
        RAD_ISSUE_N(c, y.op_kn, n * m.g.n_head_kv, brow_slice(m.b_k, r0, n, kvd), RAD_NONE,
                    brow_slice(m.b_k, r0, n, kvd));
        if (y.rope) {
            const RadOperand pos = praw(batch->positions + r0, RAD_I32, n);
            RAD_ISSUE(c, y.op_rq, brow_slice(m.b_q, r0, n, qd), pos);
            RAD_ISSUE(c, y.op_rk, brow_slice(m.b_k, r0, n, kvd), pos);
        }
        RAD_ISSUE(c, y.op_kv, brow_slice(m.b_k, r0, n, kvd), brow_slice(m.b_v, r0, n, kvd),
                  praw(slot ? slot + r0 : nullptr, RAD_I32, n), kv_cache(kg, (int)li));
        const RadOperand used = a_slice ? brows(m.trim_kv(kg), 1)
                                        : praw(kvb ? kvb->seqused : nullptr, RAD_I32, 1);
        RAD_ISSUE_N(c, y.op_attn, n,
                    brow_slice(m.b_q, r0, n, qd), kv_cache(kg, (int)li),
                    praw2(table, RAD_I32, 1, kvb ? kvb->block_table_pitch : 0), used,
                    RAD_NONE, RAD_NONE, RAD_NONE, brow_slice(m.b_attn, r0, n, qd));
        if (y.op_gate_q)
            RAD_ISSUE_N(c, y.op_gate_q, n,
                        brow_slice(m.b_gate, r0, n, qd),
                        brow_slice(m.b_attn, r0, n, qd),
                        brow_slice(m.a_attn.cq(), r0, n, qd),
                        brow_slice(m.a_attn.cs(), r0, n, qd / m.rot_group),
                        brow_slice(m.b_attn, r0, n, qd));
        else {
            RAD_ISSUE_N(c, y.op_sig, n * m.g.n_head, brow_slice(m.b_gate, r0, n, qd),
                        brow_slice(m.b_gate, r0, n, qd));
            RAD_ISSUE(c, y.op_mul, brow_slice(m.b_attn, r0, n, qd),
                      brow_slice(m.b_gate, r0, n, qd), brow_slice(m.b_attn, r0, n, qd));
        }
    };

    auto out_proj = [&](const Layer& y, int64_t r0, int64_t n) {
        if (m.rotated_i8) y.ro.step(c, m.a_attn, m.b_h, T, r0, n);
        else              y.lo.step_rows(c, m.b_attn, m.b_h, r0, n);
    };
    auto join_att = [&](const Layer& y, int64_t r0, int64_t n) {
        if (y.op_fused_ffn) return;   /* absorbed into the feed-forward's fused norm */
        if (y.op_post)
            RAD_ISSUE_N(c, y.op_post, n, brow_slice(m.b_h, r0, n, E), RAD_W(y.w_post),
                        brow_slice(m.b_h, r0, n, E));
        if (y.op_add && !y.nq_ffn.res)
            RAD_ISSUE_N(c, y.op_add, n, brow_slice(m.b_x, r0, n, E),
                        brow_slice(m.b_h, r0, n, E), brow_slice(m.b_x, r0, n, E));
    };
    auto ffn = [&](const Layer& y, int64_t r0, int64_t n, bool norm_done = false) {
        if (y.op_fused_ffn) {
            if (!norm_done)
                RAD_ISSUE_N(c, y.op_fused_ffn, n,
                            brow_slice(m.b_h, r0, n, E), RAD_W(y.w_post),
                            brow_slice(m.b_x, r0, n, E), RAD_W(y.w_fnorm),
                            brow_slice(m.a_h.cq(), r0, n, E),
                            brow_slice(m.a_h.cs(), r0, n, E / m.rot_group));
        }
        else if (y.nq_ffn.op) y.nq_ffn.step(c, T, r0, n);
        else
            RAD_ISSUE_N(c, y.op_fnorm, n, brow_slice(m.b_x, r0, n, E), RAD_W(y.w_fnorm),
                        brow_slice(m.b_h, r0, n, E));
        if (m.rotated_i8) {
            y.rgu.step(c, m.a_h, m.b_gu, T, r0, n);
            if (y.gq_ffn.op) y.gq_ffn.step(c, m.b_gu, T, r0, n);
            else
                RAD_ISSUE_N(c, y.op_act, n, brow_slice(m.b_gu, r0, n, 2 * m.g.n_ff),
                            brow_slice(m.b_ffn, r0, n, m.g.n_ff));
            y.rdown.step(c, m.a_ffn, m.b_h, T, r0, n);
        } else {
            y.lgu.step_rows(c, m.b_h, m.b_gu, r0, n);
            RAD_ISSUE_N(c, y.op_act, n, brow_slice(m.b_gu, r0, n, 2 * m.g.n_ff),
                        brow_slice(m.b_ffn, r0, n, m.g.n_ff));
            y.ldown.step_rows(c, m.b_ffn, m.b_h, r0, n);
        }
    };
    auto join_ff = [&](size_t lii, int64_t r0, int64_t n) {
        const Layer& y = m.layers[lii];
        const bool next_att = lii + 1 < m.layers.size() && m.layers[lii + 1].op_fused_att;
        if (next_att) {
            const Layer& nx = m.layers[lii + 1];
            RAD_ISSUE_N(c, nx.op_fused_att, n,
                        brow_slice(m.b_h, r0, n, E), RAD_W(y.w_fpost),
                        brow_slice(m.b_x, r0, n, E), RAD_W(nx.w_norm),
                        brow_slice(m.a_h.cq(), r0, n, E),
                        brow_slice(m.a_h.cs(), r0, n, E / m.rot_group));
        } else {
            if (y.op_fpost)
                RAD_ISSUE_N(c, y.op_fpost, n, brow_slice(m.b_h, r0, n, E), RAD_W(y.w_fpost),
                            brow_slice(m.b_h, r0, n, E));
            if (y.op_fadd && !(lii + 1 < m.layers.size() && m.layers[lii + 1].nq_attn.res))
                RAD_ISSUE_N(c, y.op_fadd, n, brow_slice(m.b_x, r0, n, E),
                            brow_slice(m.b_h, r0, n, E), brow_slice(m.b_x, r0, n, E));
        }
        m.taps.step_rows(c, m.b_x, r0, n, (int64_t)lii, E);
    };

    const bool slice = m.slice_attn && batch->n_seq == 1 && batch->positions != nullptr;
    if (slice) {
        for (int i = 0; i < m.n_trim; ++i) {
            const Model::SliceTrim& t = m.trim[i];
            const RadKVGroupBatch* kvb = kv_batch(batch, t.kv);
            RAD_ISSUE_N(c, t.op, bn, praw(kvb ? kvb->seqused : nullptr, RAD_I32, 1),
                        praw(batch->positions + b0, RAD_I32, bn), brows(t.used, 1));
        }
        for (size_t li = 0; li < m.layers.size(); ++li) {
            const Layer& y = m.layers[li];
            if (li > 0) join_ff(li - 1, a0, an);
            proj(y, a0, an);
            attend_slice(y, li, a0, an, true);
            out_proj(y, a0, an);
            if (li > 0) join_back();             /* previous layer's feed-forward, slice B */
            reduce_norm(y.op_ar_att_ov ? y.op_ar_att_ov : y.op_ar, a0, an, y);
            if (li > 0) join_ff(li - 1, b0, bn);
            proj(y, b0, bn);
            attend_slice(y, li, b0, bn, false);
            out_proj(y, b0, bn);
            join_back();                         /* attention, slice A */
            reduce_norm(y.op_ar_att_ov ? y.op_ar_att_ov : y.op_ar, b0, bn, y);

            join_att(y, a0, an);
            ffn(y, a0, an, y.op_fused_ffn != 0);
            join_back();                         /* attention, slice B */
            reduce(y.op_ar_ff_ov ? y.op_ar_ff_ov : y.op_ar, a0, an);

            join_att(y, b0, bn);
            ffn(y, b0, bn, y.op_fused_ffn != 0);
            join_back();                         /* feed-forward, slice A */
            reduce(y.op_ar_ff_ov ? y.op_ar_ff_ov : y.op_ar, b0, bn);
        }
    } else {
        const size_t L = m.layers.size();
        for (size_t li = 0; li < L; ++li) {
            const Layer& y = m.layers[li];
            if (li == 0) {
                proj(y, a0, an);
                proj(y, b0, bn);
            } else {
                join_ff(li - 1, a0, an);
                proj(y, a0, an);
                join_back();                     /* previous layer's feed-forward, slice B */
                join_ff(li - 1, b0, bn);
                proj(y, b0, bn);
            }
            attend(y, li);

            out_proj(y, a0, an);
            reduce(y.op_ar_att_ov ? y.op_ar_att_ov : y.op_ar, a0, an);
            out_proj(y, b0, bn);
            join_back();                         /* attention, slice A */
            reduce(y.op_ar_att_ov ? y.op_ar_att_ov : y.op_ar, b0, bn);

            join_att(y, a0, an);
            ffn(y, a0, an);
            join_back();                         /* attention, slice B */
            reduce(y.op_ar_ff_ov ? y.op_ar_ff_ov : y.op_ar, a0, an);

            join_att(y, b0, bn);
            ffn(y, b0, bn);
            join_back();                         /* feed-forward, slice A */
            reduce(y.op_ar_ff_ov ? y.op_ar_ff_ov : y.op_ar, b0, bn);
        }
    }
    join_ff(m.layers.size() - 1, a0, an);
    join_back();                                 /* last feed-forward, slice B */
    join_ff(m.layers.size() - 1, b0, bn);
    if (!lanes_ok)
        rad_step_fail(c, "museglimmer: the prefill overlap could not order its second lane "
                         "against the first");
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];

    /* An encoder pass runs only the vision tower (RadBatch::enc). */
    if (batch->enc) {
        m.vit.step(c, batch);
        return;
    }

    /* A draft pass runs only the drafter: >0 the query pass on the staged block, <0 the context
     * pass that projects and stores K/V for the tokens the trunk just committed. */
    if (batch->draft_pass != 0) {
        if (m.have_df2) {
            if (batch->draft_pass > 0) m.df2.step(c, batch);
            else                       m.df2.context(c, batch);
            return;
        }
        if (!m.have_df) {
            rad_step_fail(c, "this serve stages a draft pass but the container carries no drafter");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }

    RAD_ISSUE(c, m.op_embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.w_tok),
              brows(m.b_x, batch->n_tok));
    /* The encoder's rows overwrite the lookup before the vocabulary shard's reduction, so the
     * reduction counts each row once. */
    if (m.op_media_rows && batch->n_mm_rows > 0)
        RAD_ISSUE_N(c, m.op_media_rows, batch->n_mm_rows,
                    praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, m.g.n_embd),
                    praw(batch->mm_rows, RAD_I32, batch->n_mm_rows),
                    brows(m.b_x, batch->n_tok));
    /* The vocab shard's reduction; declared only when world > 1, so tp1 is unchanged. */
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.b_x, batch->n_tok), RAD_NONE);
    /* The embedding norm, after the reduction: it normalises whole rows. */
    RAD_ISSUE(c, m.op_embed_norm, brows(m.b_x, batch->n_tok), RAD_NONE, brows(m.b_x, batch->n_tok));

    const int64_t T = batch->n_tok;
    bool skip_attn_norm = false;
    const int64_t cut = overlap_split(m, T);
    if (cut > 0) {
        trunk_overlap(c, m, batch, cut);
    } else for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table  : nullptr;
        const int32_t* used  = kvb ? kvb->seqused      : nullptr;

        /* -- attention. An IQ8R layer issues LinearQ's ops over the int8 pairs; a linear that
         * declared a quantiser (op_q) issues it first, over the pair's bf16 plane. */
        if (!skip_attn_norm) {
            if (l.op_fused_att) {
                const Layer& pv = m.layers[li - 1];
                RAD_ISSUE_N(c, l.op_fused_att, T,
                            brows(m.b_h, T), RAD_W(pv.w_fpost),
                            brows(m.b_x, T), RAD_W(l.w_norm),
                            brows(m.a_h.cq(), T),
                            brow_slice(m.a_h.cs(), 0, T, m.g.n_embd / m.rot_group));
            } else if (l.nq_attn.op) l.nq_attn.step(c, T);
            else if (l.op_norm)
                RAD_ISSUE(c, l.op_norm, brows(m.b_x, T), RAD_W(l.w_norm), brows(m.b_h, T));
        }
        skip_attn_norm = false;
        if (l.cs_in >= 0) m.calib.tap(c, (size_t)l.cs_in, T);
        if (l.op_qkv_multi && batch->phase != RAD_PHASE_DECODE) {
            qkv_multi_step(c, m, l, T, 0, T);
        } else {
            if (l.rot & kRotQ) l.rq.step(c, m.a_h, m.b_q, T);          else l.lq.step(c, m.b_h, m.b_q, T);
            if (l.rot & kRotGate) l.rgate.step(c, m.a_h, m.b_gate, T); else l.lgate.step(c, m.b_h, m.b_gate, T);
            if (l.rot & kRotK) l.rk.step(c, m.a_h, m.b_k, T);          else l.lk.step(c, m.b_h, m.b_k, T);
            if (l.rot & kRotV) l.rv.step(c, m.a_h, m.b_v, T);          else l.lv.step(c, m.b_h, m.b_v, T);
        }
        if (l.op_qkv_store) {
            RAD_ISSUE(c, l.op_qkv_store,
                      brows(m.b_q, T), brows(m.b_k, T), brows(m.b_v, T),
                      l.rope ? rope_posmc(m.g, batch, T) : RAD_NONE,
                      RAD_NONE, RAD_NONE,
                      praw(slot, RAD_I32, T), kv_cache(kg, (int)li));
        } else {
            RAD_ISSUE_N(c, l.op_qn, T * m.g.n_head,      brows(m.b_q, T), RAD_NONE, brows(m.b_q, T));
            RAD_ISSUE_N(c, l.op_kn, T * m.g.n_head_kv,   brows(m.b_k, T), RAD_NONE, brows(m.b_k, T));
            if (l.rope) {
                RAD_ISSUE(c, l.op_rq, brows(m.b_q, T), rope_posmc(m.g, batch, T));
                RAD_ISSUE(c, l.op_rk, brows(m.b_k, T), rope_posmc(m.g, batch, T));
            }
            RAD_ISSUE(c, l.op_kv,
                      brows(m.b_k, T), brows(m.b_v, T), praw(slot, RAD_I32, T),
                      kv_cache(kg, (int)li));
        }
        /* The longest query length, not the token count, selects the attention band. */
        RAD_ISSUE_N(c, l.op_attn, batch->max_q_len,
                    brows(m.b_q, T), kv_cache(kg, (int)li),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(m.b_attn, T));
        if (l.op_gate_q) {
            RAD_ISSUE_N(c, l.op_gate_q, T, brows(m.b_gate, T), brows(m.b_attn, T),
                        brows(m.a_attn.cq(), T), brows(m.a_attn.cs(), T), brows(m.b_attn, T));
        } else if (l.op_gate_mul) {
            RAD_ISSUE(c, l.op_gate_mul, brows(m.b_gate, T), brows(m.b_attn, T), brows(m.b_attn, T));
        } else {
            RAD_ISSUE_N(c, l.op_sig, T * m.g.n_head, brows(m.b_gate, T), brows(m.b_gate, T));
            RAD_ISSUE(c, l.op_mul, brows(m.b_attn, T), brows(m.b_gate, T), brows(m.b_attn, T));
        }
        if (l.cs_o >= 0) m.calib.tap(c, (size_t)l.cs_o, T);
        if (l.rot & kRotO) l.ro.step(c, m.a_attn, m.b_h, T);
        else               l.lo.step(c, m.b_attn, m.b_h, T);
        if (m.fuse_junc && l.j_am.fits(T)) {
            l.j_am.step(c, T);
        } else {
            if (l.op_ar) RAD_ISSUE_N(c, l.op_ar, T * m.g.n_embd, brows(m.b_h, T), RAD_NONE);
            if (l.op_post)
                RAD_ISSUE(c, l.op_post, brows(m.b_h, T), RAD_W(l.w_post), brows(m.b_h, T));
            if (l.op_add && !l.nq_ffn.res)
                RAD_ISSUE(c, l.op_add,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));

            /* -- feed-forward pre-norm. */
            if (l.op_fused_ffn)
                RAD_ISSUE_N(c, l.op_fused_ffn, T,
                            brows(m.b_h, T), RAD_W(l.w_post),
                            brows(m.b_x, T), RAD_W(l.w_fnorm),
                            brows(m.a_h.cq(), T),
                            brow_slice(m.a_h.cs(), 0, T, m.g.n_embd / m.rot_group));
            else if (l.nq_ffn.op) l.nq_ffn.step(c, T);
            else if (l.op_fnorm)
                RAD_ISSUE(c, l.op_fnorm, brows(m.b_x, T), RAD_W(l.w_fnorm), brows(m.b_h, T));
        }
        if (l.cs_mlp >= 0) m.calib.tap(c, (size_t)l.cs_mlp, T);
        if (l.rot & kRotGU) l.rgu.step(c, m.a_h, m.b_gu, T);
        else                l.lgu.step(c, m.b_h, m.b_gu, T);
        if (l.gq_ffn.op) l.gq_ffn.step(c, m.b_gu, T);
        else RAD_ISSUE(c, l.op_act, brows(m.b_gu, T), brows(m.b_ffn, T));
        if (l.rot & kRotDown) l.rdown.step(c, m.a_ffn, m.b_h, T);
        else                  l.ldown.step(c, m.b_ffn, m.b_h, T);
        if (l.cs_down >= 0) m.calib.tap(c, (size_t)l.cs_down, T);
        if (m.fuse_junc && l.j_ma.fits(T)) {
            l.j_ma.step(c, T);
            skip_attn_norm = true;
        } else {
            if (l.op_far) RAD_ISSUE_N(c, l.op_far, T * m.g.n_embd, brows(m.b_h, T), RAD_NONE);
            if (l.op_fpost)
                RAD_ISSUE(c, l.op_fpost, brows(m.b_h, T), RAD_W(l.w_fpost), brows(m.b_h, T));
            if (l.op_fadd && !(li + 1 < m.layers.size() && m.layers[li + 1].nq_attn.res))
                RAD_ISSUE(c, l.op_fadd,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
        }

        /* The drafter reads this layer's completed residual, if it taps it. */
        m.taps.step(c, m.b_x, T, (int64_t)li, m.g.n_embd);
    }

    RAD_ISSUE(c, m.op_final_norm,
              brows(m.b_x, batch->n_tok), RAD_W(m.w_out_norm), brows(m.b_h, batch->n_tok));
    if (m.cs_head >= 0) m.calib.tap(c, (size_t)m.cs_head, T);
    m.calib.after_step(c, T);

    /* The lm_head runs only on the rows the sampler asked for; a mid-prompt prefill chunk has
     * n_out zero and skips it. */
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.b_h, batch->n_tok),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out,
                    brows(m.b_hout, batch->n_out), RAD_W(m.w_lm_head),
                    brows(m.b_logits, batch->n_out));
        if (m.op_cap)
            RAD_ISSUE_N(c, m.op_cap, batch->n_out, brows(m.b_logits, batch->n_out),
                        brows(m.b_logits, batch->n_out));
    }
}

/* What the plugin says before it declares anything: this family's tower merges 4 patches into a
 * row, so an automatic --mm-max-patches rounds to whole merged rows. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    if (MuseTower::present(meta)) out->enc_merge = 4;
    /* The drafter denoises `block_size` positions, the anchor row proposes nothing. */
    if (muse_draft_is_dflash2(meta)) {
        const long long bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 16);
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 15;
        out->draft_depth_fixed = 1;
        return RAD_OK;
    }
    const long long bs = rad_meta_geti(meta, "draft.block_size", 0);
    if (bs > 1) {
        out->draft_depth = (int)(bs - 1);
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}

static const RadChatFormat* chat_format(const RadModelMeta*) {
    return museglimmer::muse_chat_format();
}

}  /* namespace museglimmer */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(museglimmer)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(museglimmer, "0.1.0",
                       "Meta Muse Glimmer 30B dense (bf16 or compressed-tensors): encoding-aware "
                       "trunk linears, gated attention alternating sliding-window (rotary) and "
                       "NoPE full-attention layers, Gemma-2 style double norms, bf16 vision "
                       "tower, and DFlash or DFlash2 drafter",
                       { "museglimmer", "",                   0, 0 },
                       { "museglimmer", "compressed-tensors", 0, 0 })
RAD_ARCH_CHAT_FORMAT(museglimmer)
#endif
