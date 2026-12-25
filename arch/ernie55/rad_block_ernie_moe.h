/* rad_block_ernie_moe.h -- ERNIE-5.5-Flash's feed-forward blocks: layer 0's dense SiTU MLP and the
 * latent MoE of layers 1..42.
 *
 *   ErnieDense   act -> gate_up (IQ8R) -> situ_mul -> had_quant_act_i8g (256) -> down (IQ8R) -> out
 *
 *   ErnieMoe     act.x -> gemm_nt_f32 [gate | gate_1] -> router_ernie_topk          -> ids, ew
 *                (IQ8R router: gemm_nt_q i8a8h over act's rotated codes, then cast to f32)
 *                act   -> shared gate_up (IQ8R) -> situ_mul -> had_quant_act_i8g -> down -> sout
 *                act   -> fc1_latent (IQ8R) -> z -> quant 32/ue8m0 (MXFP8)
 *                      -> MoeQ (scatter, MXFP4 gate_up a_group 32, situ_mul, quant 32/ue8m0,
 *                               MXFP4 down a_group 32, gather; all_reduce when Config::reduce)
 *                      -> latent_norm rmsnorm -> had_quant_act_i8g (256) -> fc2_latent (IQ8R) -> out
 *                out += sout
 *
 * ============================== FORMATS ==============================
 *
 * Every trunk linear is IQ8R (rotated int8 codes with a u8 scale per 256 of K under a bf16 row
 * scale, read by `gemm_nt_q` at `i8a8h`, group 256 against `had_quant_act_i8g` codes); the routed
 * experts stay byte-exact OCP MXFP4 (E2M1 codes, one E8M0 per 32 of K) read by `moe_gemm_q` at
 * `mxfp4a8` against per-32 E4M3 activations under E8M0 scales (`a_group` 32 on both GEMMs).
 *
 * ============================== PARALLELISM ==============================
 *
 * The trunk (dense MLP, shared expert, router, fc1, latent_norm, fc2) is replicated: every rank
 * holds every weight whole and computes every token. The routed experts are expert parallel, whole
 * experts [expert_base, expert_base + n_expert) a rank: the replicated router picks from all 512,
 * the scatter drops the slots outside the window, and each rank's gather is the partial latent sum
 * of its experts. With Config::reduce that 2048-wide partial is all-reduced over the world before
 * latent_norm, the layer's only collective.
 *
 * The window is in router labels. With Config::order a layer's labels are a permutation of the
 * model's experts: the router's rows, bias and scale are loaded in label order, so a rank's window
 * of labels may hold any experts (the plugin's hot-first split puts each layer's hottest on the
 * attention-free rank). The selection breaks exact ties to the lower label, which under a
 * permutation is not always the lower model expert.
 *
 * ============================== NAMES ==============================
 *
 *   blk.L.ffn_gate_up / ffn_down                 the dense MLP (layer 0), gate rows first
 *   blk.L.ernie_router.{weight,correction,scale} [gate.weight | gate.weight_1], bias, scale
 *   blk.L.ffn_gate_up_shexp / ffn_down_shexp     the shared expert (w1 | w3, w2)
 *   blk.L.ffn_latent_in / ffn_latent_out         fc1_latent_proj / fc2_latent_proj
 *   blk.L.ffn_latent_norm.weight                 latent_norm
 *   blk.L.ffn_{gate_up,down}_exps.E.{weight,scale}  routed expert E (w1 | w3, w2) in model numbering
 */
#ifndef RAD_BLOCK_ERNIE_MOE_H
#define RAD_BLOCK_ERNIE_MOE_H

#include <arch/rad_linear.h>
#include <arch/rad_block_moe_q.h>
#include <arch/rad_glm_tp.h>

#include <cstdio>
#include <vector>

namespace rad {
namespace arch {

/* The released geometry; the plugin refuses any other checkpoint by name. */
struct ErnieFfnShape {
    static constexpr int64_t kEmbd = 4096, kDenseFF = 14336, kSharedFF = 2048, kLatent = 2048,
                             kExpertFF = 2048, kExperts = 512, kTopK = 10;
    static constexpr double  kSituBeta = 4.0, kSituLinearBeta = 25.0;
    /* The routed experts' activation group (MXFP8) and the trunk's IQ8R group. */
    static constexpr int64_t kExpertGroup = RAD_MX_GROUP, kTrunkGroup = RAD_I8_GROUP_WIDE;
};

/* One SiTU-GLU over an IQ8R trunk activation: gate_up (gate rows first) into `gu`, situ_mul into
 * `ff.x`, down quantises `ff.x` with had_quant_act_i8g at g.i8_group into `ff.{q8,s8}` and writes
 * `out`. The dense MLP and the shared expert. */
struct ErnieGlu {
    LinearQ   gate_up{}, down{};
    GateQuant act{};
    ActQ      in{}, ff{};
    rad_buf   gu = 0, out = 0;
    int64_t   n_ff = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int layer, const char* gate_up_base,
                const char* down_base, const char* src_gate, const char* src_up,
                const char* src_down, int64_t width, const ActQ& input, rad_buf gate_up_out,
                const ActQ& inter, rad_buf output, int shard_row = RAD_SHARD_NONE,
                int shard_col = RAD_SHARD_NONE, int64_t span_off = 0, int64_t full_width = 0) {
        in = input;
        ff = inter;
        gu = gate_up_out;
        out = output;
        n_ff = width;
        if (!in.x || !in.cq() || !in.cs() || !gu || !ff.x ||
            (g.i8_group ? !(ff.q8 && ff.s8) : !(ff.q && ff.s)) || !out || n_ff <= 0)
            return RAD_E_INVAL;
        const RadWeightGroup grp = grp_layer(layer);
        if (shard_row != RAD_SHARD_NONE) {
            RAD_ARCH_TRY(gate_up.declare(b, nm, g, gate_up_base, 2 * n_ff, g.n_embd, shard_row,
                                         grp, { src_gate, src_up }, in, gu, 0, { n_ff, n_ff }));
            const int64_t lo[2] = { span_off, span_off };
            const int64_t hi[2] = { span_off + n_ff, span_off + n_ff };
            const int64_t tot[2] = { full_width, full_width };
            RAD_ARCH_TRY(gate_up.span_parts(b, lo, hi, tot, 2));
        } else {
            RAD_ARCH_TRY(gate_up.declare(b, nm, g, gate_up_base, 2 * n_ff, g.n_embd, RAD_SHARD_NONE,
                                         grp, { src_gate, src_up }, in, gu, 0, { n_ff, n_ff }));
        }
        act.silu_only = g.i8_group != 0 && !ff.q8_fed;
        act.situ_beta = ErnieFfnShape::kSituBeta;
        act.situ_linear_beta = ErnieFfnShape::kSituLinearBeta;
        RAD_ARCH_TRY(act.declare(b, g, gu, ff, n_ff, "situ", 0, act.silu_only));
        const int64_t d_hi = shard_col != RAD_SHARD_NONE ? span_off + n_ff : 0;
        return down.declare(b, nm, g, down_base, g.n_embd, n_ff, shard_col, grp, { src_down },
                            ff, out, 0, {}, span_off, d_hi);
    }
    void step(RadCtx* c, int64_t T) const {
        gate_up.step(c, in, gu, T);
        act.step(c, gu, T);
        down.step(c, ff, out, T);
    }
    /* The act + down half of step(), for callers that issued gate_up themselves (the fused
     * multi-GEMM writes `gu` directly). */
    void step_after_gu(RadCtx* c, int64_t T) const {
        act.step(c, gu, T);
        down.step(c, ff, out, T);
    }
};

/* The block input every ERNIE feed-forward reads: the post-attention norm's bf16 row and its
 * rotated int8 codes at group 256, written by the plugin. */
inline int ernie_check_input(const Geom& g, const ActQ& in, rad_buf out, const char* what) {
    const bool iq8r_ok = g.i8_group == ErnieFfnShape::kTrunkGroup;
    const bool fp8_ok = !g.i8_group && g.native_fp;
    if (g.n_embd != ErnieFfnShape::kEmbd || g.w_bf16 || (!iq8r_ok && !fp8_ok)) {
        fprintf(stderr, "radiance: %s is ERNIE-5.5-Flash's (n_embd %lld, IQ8R group-%lld or "
                        "block-FP8 linears); this geometry has n_embd %lld, i8_group %lld%s\n",
                what, (long long)ErnieFfnShape::kEmbd, (long long)ErnieFfnShape::kTrunkGroup,
                (long long)g.n_embd, (long long)g.i8_group,
                g.w_bf16 ? " and bf16 linears" : "");
        return RAD_E_UNSUPPORTED;
    }
    const bool pair_ok = iq8r_ok
        ? (in.q8 && in.s8 && in.q8_fed && in.q8_rot && in.g8 == ErnieFfnShape::kTrunkGroup)
        : (in.q && in.s && !in.q8_fed && in.group == RAD_SCALE_GROUP);
    if (!in.x || !pair_ok || !out) {
        fprintf(stderr, "radiance: %s reads the normed input's bf16 row and its %s codes (Wire::in), "
                        "and writes Wire::out; the wire lacks them\n",
                what, iq8r_ok ? "rotated int8 group-256" : "ue8m0 E4M3 group-128");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* ================================================================== layer 0: the dense MLP */
struct ErnieDense {
    struct Wire {
        ActQ    in{};      /* [max_tok, 4096]   bf16 + rotated i8 group-256 codes, set by caller */
        rad_buf out = 0;   /* [max_tok, 4096]   bf16, set by caller */
        rad_buf gu  = 0;   /* [max_tok, 28672]  bf16, gate | up */
        ActQ    ff{};      /* [max_tok, 14336]  bf16 SiTU product + i8 group-256 scratch for down */
    };

    Geom     g{};
    Wire     w{};
    int      layer = 0;
    ErnieGlu glu{};

    static bool sharded_world(const Geom& g, int* aw_out = nullptr) {
        const int aw = g.attn_world > 0 && g.attn_world < g.world ? g.attn_world : g.world;
        if (aw_out) *aw_out = aw;
        return (aw > 1 && aw < g.world) ||
               (g.attn_shard != 0 && aw > 1 && 64 % aw == 0 && 8 % aw == 0 &&
                ErnieFfnShape::kDenseFF % aw == 0 &&
                (ErnieFfnShape::kDenseFF / aw) % ErnieFfnShape::kTrunkGroup == 0);
    }

    /* Declares the scratch (gu, ff) once; `in` and `out` are the caller's and left as they are. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        int aw = 1;
        const bool sharded = !g.attn_zero && sharded_world(g, &aw);
        const int64_t T = g.max_tok;
        const int64_t F = sharded ? ErnieFfnShape::kDenseFF / aw : ErnieFfnShape::kDenseFF;
        w->gu = decl_b(b, nm.f("ernie_dense.gate_up"), RAD_BF16, { T, 2 * F });
        w->ff.x = decl_b(b, nm.f("ernie_dense.ff"), RAD_BF16, { T, F });
        if (!w->gu || !w->ff.x) return RAD_E_INVAL;
        return w->ff.declare_trunk(b, nm, g, "ernie_dense.ff", F);
    }

    /* `ckpt_mlp`: "model.layers.0.mlp". */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* ckpt_mlp) {
        g = geom;
        w = wire;
        layer = l;
        if (!b || !ckpt_mlp) return RAD_E_INVAL;
        if (g.attn_zero) return RAD_OK;
        RAD_ARCH_TRY(ernie_check_input(g, w.in, w.out, "the dense SiTU MLP"));
        int aw = 1;
        const bool sharded = sharded_world(g, &aw);
        if (sharded && ErnieFfnShape::kDenseFF % aw != 0) return RAD_E_UNSUPPORTED;
        const int64_t F = sharded ? ErnieFfnShape::kDenseFF / aw : ErnieFfnShape::kDenseFF;
        const int64_t off = sharded ? (int64_t)g.attn_rank * F : 0;
        return glu.declare(b, nm, g, l, nm.f("blk.%d.ffn_gate_up", l), nm.f("blk.%d.ffn_down", l),
                           nm.ckpt("%s.gate_proj.weight", ckpt_mlp),
                           nm.ckpt("%s.up_proj.weight", ckpt_mlp),
                           nm.ckpt("%s.down_proj.weight", ckpt_mlp), F,
                           w.in, w.gu, w.ff, w.out,
                           sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                           sharded ? RAD_SHARD_COL : RAD_SHARD_NONE,
                           off, ErnieFfnShape::kDenseFF);
    }

    /* act.in -> out, overwriting out. */
    void step(RadCtx* c, const RadBatch* batch) const {
        if (!g.attn_zero) glu.step(c, batch->n_tok);
    }
};

/* ================================================================== layers 1..42: the latent MoE */
struct ErnieMoe {
    struct Config {
        /* This rank's whole experts [expert_base, expert_base + n_expert) of the model's 512. */
        int64_t n_expert = 512, expert_base = 0;
        /* All-reduce the routed experts' latent partial sum over the world before latent_norm. */
        bool    reduce = false;
        /* Tokens per routed pass (MoeQ::Config::rows); 0 is the whole step. The expert planes
         * are rows * 10 tall. */
        int64_t rows = 0;
        /* Relabelled experts, per layer: (*order)[layer][j] is the model's expert behind router
         * label j, a permutation of the 512. The router's rows (both halves), its correction
         * bias and its scale are read in that order (rad_weight_row_order), so label j scores
         * exactly as model expert order[j] does, and this rank's window
         * [expert_base, expert_base + n_expert) of labels holds the experts named there. That lets
         * an expert-parallel split give a rank any set of experts, not only an index range.
         * Null, or an empty row for a layer: labels are the model's numbering. */
        const std::vector<std::vector<int32_t>>* order = nullptr;
        MoeQ::Config::CalibExpHook calib_exp_hook{};
        /* True for experts on the int8 grid (IQR-V4 / IQ3R-S / IQ8R / rotated 4-bit, rotated i8
         * group-128 activations); false for MXFP4. */
        bool    expert_iqr = false;
        /* Cached expert-format probe state (avoids re-mapping the probed expert on layer `probed_layer`). */
        int64_t probed_layer = -1, probed_expert = 0, probed_count = 0;
        bool    probed_i8 = false, probed_iqr = false, probed_w4 = false, probed_nl = false,
                probed_g64 = false, probed_known = false;
    };
    struct Wire {
        ActQ    in{};          /* [max_tok, 4096]  bf16 + rotated i8 group-256 codes, set by caller */
        rad_buf out = 0;       /* [max_tok, 4096]  bf16, set by caller */
        rad_buf logits = 0;    /* [max_tok, 1024]  f32, the two routers' logits side by side */
        rad_buf router_y = 0;  /* [max_tok, 1024]  bf16, IQ8R router GEMM before the f32 cast */
        rad_buf sgu = 0;       /* [max_tok, 4096]  bf16, the shared expert's w1 | w3 */
        ActQ    sff{};         /* [max_tok, 2048]  its SiTU product + i8 group-256 scratch for down */
        rad_buf sout = 0;      /* [max_tok, 4096]  bf16, the shared expert's output */
        /* fc1's output z with its per-32 E8M0-scaled E4M3 codes (MXFP8); then (MoeQ's gather) the
         * routed latent sum, all-reduced in place with Config::reduce. */
        ActQ    lat{};         /* [max_tok, 2048] */
        ActQ    ln{};          /* [max_tok, 2048]  latent_norm's output, rotated i8 group-256 */
        /* The routed arm's planes (ids, f32 ew, eoff, ecnt, sorted, egu, eff at group 32, edn);
         * its `h` is `lat`, set at declare. */
        MoeQ::Wire moe{};
    };

    Geom   g{};
    Config cfg{};
    Wire   w{};
    int    layer = 0;
    rad_weight w_router = 0, w_router_s = 0, w_bias = 0, w_scale = 0, w_lnorm = 0;
    rad_op op_router = 0, op_router_cast = 0, op_topk = 0, op_topk_scatter = 0, op_add = 0;
    int64_t topk_scatter_rows = 0;
    /* Row ceiling for the fused router + shared.gate_up + fc1 multi-GEMM (see declare). */
    static constexpr int64_t multi_max_m() { return 32; }
    rad_op op_ffn_multi = 0;
    bool   router_iq8r = false;
    ErnieGlu      shared{};
    LinearQ       fc1{}, fc2{};
    QuantAct      lat_q{};
    NormQuantPair ln_nq{};
    MoeQ          moe{};
    int64_t       shard_n = 0, shard_off = 0;
    rad_op        op_trunk_ar = 0;

    static int64_t shard_span(const Geom& g, int64_t* off) {
        using S = ErnieFfnShape;
        if (off) *off = 0;
        if (!g.trunk_shard || g.world < 2 || S::kSharedFF != S::kLatent) return 0;
        const int64_t ng = S::kSharedFF / S::kTrunkGroup;
        if (g.world > ng) return 0;
        const int64_t base = ng / g.world, extra = ng % g.world;
        const int64_t mine = base + (g.rank < extra ? 1 : 0);
        if (mine <= 0) return 0;
        int64_t o = 0;
        for (int r = 0; r < g.rank; ++r) o += (base + (r < extra ? 1 : 0)) * S::kTrunkGroup;
        if (off) *off = o;
        return mine * S::kTrunkGroup;
    }

    static int64_t pass_rows(const Geom& g, const Config& c) {
        return c.rows > 0 && c.rows < g.max_tok ? c.rows : g.max_tok;
    }

    static int check_config(const Config& c) {
        const int64_t ne = c.n_expert;
        if (ne < 2 || ne % 2 || c.expert_base < 0 || c.expert_base + ne > ErnieFfnShape::kExperts ||
            c.rows < 0) {
            fprintf(stderr, "radiance: ERNIE's routed experts are taken as whole experts, an even "
                            "count a rank inside the model's %lld; asked for [%lld, %lld)\n",
                    (long long)ErnieFfnShape::kExperts, (long long)c.expert_base,
                    (long long)(c.expert_base + ne));
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* Declares the scratch once, for every MoE layer; `in` and `out` are the caller's and left as
     * they are. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const Config& c, Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(check_config(c));
        using S = ErnieFfnShape;
        const int64_t T = g.max_tok, slots = pass_rows(g, c) * S::kTopK, ne = c.n_expert;
        /* With the trunk sharded, the shared expert's gate_up and SiTU buffers hold this rank's
         * slice; its output is the full 4096 wide partial the layer's all-reduce sums. */
        const int64_t sn = shard_span(g, nullptr);
        const int64_t sff_w = sn ? sn : S::kSharedFF;
        w->logits = decl_b(b, nm.f("ernie_moe.logits"), RAD_F32, { T, 2 * S::kExperts });
        w->router_y = decl_b(b, nm.f("ernie_moe.router_y"), RAD_BF16, { T, 2 * S::kExperts });
        w->sgu = decl_b(b, nm.f("ernie_moe.shared_gate_up"), RAD_BF16, { T, 2 * sff_w });
        w->sff.x = decl_b(b, nm.f("ernie_moe.shared_ff"), RAD_BF16, { T, sff_w });
        w->sout = decl_b(b, nm.f("ernie_moe.shared_out"), RAD_BF16, { T, S::kEmbd });
        w->lat.x = decl_b(b, nm.f("ernie_moe.latent"), RAD_BF16, { T, S::kLatent });
        w->ln.x = decl_b(b, nm.f("ernie_moe.latent_norm"), RAD_BF16, { T, S::kLatent });
        if (!w->logits || !w->router_y || !w->sgu || !w->sff.x || !w->sout || !w->lat.x ||
            !w->ln.x)
            return RAD_E_INVAL;
        auto decl_exp_act = [&](ActQ& a, const char* name, int64_t width, int64_t rows) {
            if (c.expert_iqr)
                return a.declare_pair(b, nm, g, name, width, rows, true, RAD_SCALE_GROUP,
                                      "had_quant_act_i8g");
            a.group = S::kExpertGroup;
            a.ue8m0 = true;
            return a.declare_qs(b, nm, g, name, width, rows);
        };
        RAD_ARCH_TRY(decl_exp_act(w->lat, "ernie_moe.latent", S::kLatent, 0));
        RAD_ARCH_TRY(w->sff.declare_trunk(b, nm, g, "ernie_moe.shared_ff", sff_w));
        RAD_ARCH_TRY(w->ln.declare_trunk(b, nm, g, "ernie_moe.latent_norm", S::kLatent));

        MoeQ::Wire& m = w->moe;
        m = MoeQ::Wire{};
        m.ids = decl_b(b, nm.f("ernie_moe.ids"), RAD_I32, { T, S::kTopK });
        m.ew = decl_b(b, nm.f("ernie_moe.ew"), RAD_F32, { T, S::kTopK });
        m.eoff = decl_b(b, nm.f("ernie_moe.eoff"), RAD_I32, { ne + 1 });
        m.ecnt = decl_b(b, nm.f("ernie_moe.ecnt"), RAD_I32, { ne }, RAD_BUF_PERSIST);
        m.sorted = decl_b(b, nm.f("ernie_moe.sorted"), RAD_I32, { slots });
        m.egu = decl_b(b, nm.f("ernie_moe.egu"), RAD_BF16, { slots, 2 * S::kExpertFF });
        m.eff.x = decl_b(b, nm.f("ernie_moe.eff"), RAD_BF16, { slots, S::kExpertFF });
        m.edn = decl_b(b, nm.f("ernie_moe.edn"), RAD_BF16, { slots, S::kLatent });
        if (!m.ids || !m.ew || !m.eoff || !m.ecnt || !m.sorted || !m.egu || !m.eff.x || !m.edn)
            return RAD_E_INVAL;
        return decl_exp_act(m.eff, "ernie_moe.eff", S::kExpertFF, slots);
    }

    static const int32_t* layer_order(const Config& c, int l) {
        if (!c.order || l < 0 || (size_t)l >= c.order->size() || (*c.order)[(size_t)l].empty())
            return nullptr;
        return (*c.order)[(size_t)l].data();
    }

    static void fill_moe_src(Names& nm, int l, const Geom& g, const Config& c,
                             const char* ckpt_moe, const int32_t* ord, MoeQ::Src* ms) {
        *ms = MoeQ::Src{};
        ms->experts = nm.ckpt("%s.experts", ckpt_moe);
        ms->expert_gate = "w1";
        ms->expert_up = "w3";
        ms->expert_down = "w2";
        MoeQ::Config& mc = ms->cfg;
        mc.n_expert = c.n_expert;
        mc.n_expert_all = ErnieFfnShape::kExperts;
        mc.expert_base = c.expert_base;
        mc.top_k = ErnieFfnShape::kTopK;
        mc.n_ff_exp = ErnieFfnShape::kExpertFF;
        mc.ext_router = 1;
        mc.situ = 1;
        mc.allow_mxfp4 = 1;
        mc.no_reduce = c.reduce ? 0 : 1;
        mc.rows = pass_rows(g, c);
        mc.expert_ids = ord ? ord + c.expert_base : nullptr;
        mc.probed_expert = ord ? ord[c.expert_base] : c.expert_base;
        mc.calib_exp_hook = c.calib_exp_hook;
    }

    /* Whether a probed expert format is read on the int8 arm: IQR's trellis, rotated int8, or
     * rotated 4-bit (grid or E4M3 codebook at group 64/32). */
    static bool int8_arm(const MoeQ::Config& mc) {
        if (mc.expert_iqr || mc.expert_i8) return true;
        return mc.expert_rot && mc.expert_w4 && !mc.expert_w5 && !mc.expert_w6 &&
               (!mc.expert_nl || mc.expert_g64);
    }

    /* Probes layer `l`'s routed expert format once before declare_wire() so wire buffers match. */
    static int probe_format(RadBuilder* b, Names& nm, const Geom& g, int l, const char* ckpt_moe,
                            Config* c) {
        if (!b || !ckpt_moe || !c) return RAD_E_INVAL;
        RAD_ARCH_TRY(check_config(*c));
        const int32_t* ord = layer_order(*c, l);
        if (ord && (int64_t)(*c->order)[(size_t)l].size() != ErnieFfnShape::kExperts)
            return RAD_E_INVAL;
        MoeQ::Src ms{};
        fill_moe_src(nm, l, g, *c, ckpt_moe, ord, &ms);
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, ms, &ms.cfg));
        c->probed_layer = ms.cfg.probed_layer;
        c->probed_expert = ms.cfg.probed_expert;
        c->probed_count = ms.cfg.probed_count;
        RadEncoding e{};
        const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                              (long long)(c->probed_expert + c->probed_count - 1));
        c->probed_known = weight_enc(b, pn, &e);
        if (c->probed_known) {
            c->expert_iqr = int8_arm(ms.cfg);
            c->probed_iqr = ms.cfg.expert_iqr != 0;
            c->probed_i8  = ms.cfg.expert_i8 != 0;
            c->probed_w4  = ms.cfg.expert_w4 != 0;
            c->probed_nl  = ms.cfg.expert_nl != 0;
            c->probed_g64 = ms.cfg.expert_g64 != 0;
        }
        return RAD_OK;
    }

    /* `ckpt_moe`: "model.layers.L.block_sparse_moe". */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& config,
                const Wire& wire, const char* ckpt_moe) {
        using S = ErnieFfnShape;
        g = geom;
        cfg = config;
        w = wire;
        layer = l;
        shard_off = 0;
        shard_n = shard_span(g, &shard_off);
        if (!b || !ckpt_moe) return RAD_E_INVAL;
        RAD_ARCH_TRY(ernie_check_input(g, w.in, w.out, "the latent MoE"));
        RAD_ARCH_TRY(check_config(cfg));
        const bool lat_ok = cfg.expert_iqr
            ? (w.lat.q8 && w.lat.s8 && w.lat.q8_fed && w.lat.q8_rot &&
               w.lat.g8 == RAD_SCALE_GROUP && w.moe.eff.q8_fed)
            : (w.lat.q && w.lat.s && w.lat.group == S::kExpertGroup && !w.moe.eff.q8_fed);
        if (!w.logits || !w.sgu || !w.sout || !w.lat.x || !lat_ok || !w.ln.x || !w.ln.cq() ||
            !w.ln.cs() || w.ln.cg() != (g.i8_group ? S::kTrunkGroup : (int64_t)RAD_SCALE_GROUP) ||
            !w.moe.ids || !w.moe.ew) {
            fprintf(stderr, "radiance: layer %d: the latent MoE's scratch is ErnieMoe::declare_wire's; "
                            "declare it before the layers\n", l);
            return RAD_E_INVAL;
        }
        const RadWeightGroup grp = grp_layer(l);
        const char* pre = ckpt_moe;
        const int32_t* ord = layer_order(cfg, l);
        if (cfg.order && l >= 0 && (size_t)l < cfg.order->size() &&
            !(*cfg.order)[(size_t)l].empty() &&
            (int64_t)(*cfg.order)[(size_t)l].size() != S::kExperts)
            return RAD_E_INVAL;

        /* ---- The split-feature router: both [512, 4096] projections as one [1024, 4096]
         * weight, f32 logits (a sigmoid each, summed, inside the selection), top 10 of
         * sum + correction bias, the unbiased sums renormalised then times the per-expert scale.
         * Replicated, so every rank routes alike and only the scatter knows the window.
         * BF16 stays gemm_nt_f32 (bit-identical). IQ8R reads the ffn norm's rotated codes and
         * casts the bf16 GEMM to f32; the scale view is `.wscale` so it does not collide with
         * the per-expert correction scale at `.scale`. */
        {
            const char* rn = nm.f("blk.%d.ernie_router.weight", l);
            const char* cn = nm.f("blk.%d.ernie_router.correction", l);
            const char* sn = nm.f("blk.%d.ernie_router.scale", l);
            RAD_ARCH_TRY(map_concat(b, rn, { nm.ckpt("%s.gate.weight", pre),
                                             nm.ckpt("%s.gate.weight_1", pre) }));
            RAD_ARCH_TRY(map_copy(b, cn, nm.ckpt("%s.e_score_correction_bias", pre)));
            RAD_ARCH_TRY(map_copy(b, sn, nm.ckpt("%s.gate.routed_scaling_factor_param", pre)));
            w_bias = decl_w(b, cn, RAD_F32, { S::kExperts }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp);
            w_scale = decl_w(b, sn, RAD_F32, { S::kExperts }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_bias || !w_scale) return RAD_E_INVAL;
            RadEncoding renc{};
            router_iq8r = weight_enc(b, rn, &renc) && linear_is_iq8r(renc);
            if (router_iq8r) {
                if (!w.in.q8 || !w.in.s8 || w.in.g8 != S::kTrunkGroup || !w.router_y)
                    return RAD_E_DTYPE;
                w_router = decl_view(b, rn, nullptr, "codes", RAD_I8,
                                     { 2 * S::kExperts, S::kEmbd }, RAD_ACCESS_PER_TOKEN,
                                     RAD_SHARD_NONE, grp);
                w_router_s = decl_view(b, nm.f("blk.%d.ernie_router.wscale", l), rn,
                                       "scale,scale.1", RAD_U8, { 2 * S::kExperts, S::kEmbd },
                                       RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
                if (!w_router || !w_router_s) return RAD_E_INVAL;
                op_router = decl_gemm_q(b, g.max_tok, 2 * S::kExperts, S::kEmbd,
                                        (int)S::kTrunkGroup, "i8a8h", w_router, w_router_s,
                                        { w.in.q8, w.in.s8 }, w.router_y);
                op_router_cast = cast_op(b, g.max_tok, 2 * S::kExperts, "bf16", "f32",
                                         w.router_y, w.logits);
                if (!op_router || !op_router_cast) return RAD_E_INVAL;
            } else {
                w_router = decl_w(b, rn, RAD_BF16, { 2 * S::kExperts, S::kEmbd },
                                  RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
                if (!w_router) return RAD_E_INVAL;
                op_router = rw(b,
                               RAD_OP(b, "gemm_nt_f32",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                 RAD_INT("N", 2 * S::kExperts),
                                                 RAD_INT("K", S::kEmbd), RAD_STR("dtype", "bf16"),
                                                 RAD_STR("w_dtype", "bf16")),
                                      RAD_WEIGHTS(w_router)),
                               { w.in.x }, { w.logits });
                if (!op_router) return RAD_E_INVAL;
            }
            if (ord) {
                /* Label j is model expert ord[j] in both halves of the split-feature router. */
                std::vector<int32_t> rows((size_t)(2 * S::kExperts));
                for (int64_t j = 0; j < S::kExperts; ++j) {
                    rows[(size_t)j] = ord[j];
                    rows[(size_t)(S::kExperts + j)] = (int32_t)S::kExperts + ord[j];
                }
                RAD_ARCH_TRY(rad_weight_row_order(b, w_router, rows.data(), 2 * S::kExperts));
                if (router_iq8r)
                    RAD_ARCH_TRY(rad_weight_row_order(b, w_router_s, rows.data(),
                                                      2 * S::kExperts));
                RAD_ARCH_TRY(rad_weight_row_order(b, w_bias, ord, S::kExperts));
                RAD_ARCH_TRY(rad_weight_row_order(b, w_scale, ord, S::kExperts));
            }
            op_topk = rw(b, RAD_OP(b, "router_ernie_topk",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                              RAD_INT("n_expert", S::kExperts),
                                              RAD_INT("top_k", S::kTopK), RAD_INT("norm", 1),
                                              RAD_STR("dtype", "f32")),
                                   RAD_WEIGHTS(w_bias, w_scale)),
                         { w.logits }, { w.moe.ids, w.moe.ew });
            if (!op_router || !op_topk) return RAD_E_INVAL;
        }

        /* ---- fc1 into the latent: declared before the shared expert so `w.lat.x`'s live range
         * spans `shared.act` / `shared.down` when `op_ffn_multi` writes `w.sgu` and `w.lat.x`
         * together ahead of `shared.step_after_gu()`. */
        RAD_ARCH_TRY(fc1.declare(b, nm, g, nm.f("blk.%d.ffn_latent_in", l), S::kLatent, S::kEmbd,
                                 RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.fc1_latent_proj.weight", pre) }, w.in, w.lat.x));

        /* ---- The shared expert, ungated, on the unprojected 4096-wide input. Sharded, this rank
         * takes columns [shard_off, shard_off + shard_n) of its intermediate: rows of gate_up in
         * both of its halves, and the same columns of `down`'s K, so `sout` is this rank's
         * partial over the columns it holds and the SiTU it feeds stays element-wise on the
         * slice it owns. */
        RAD_ARCH_TRY(shared.declare(b, nm, g, l, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                    nm.f("blk.%d.ffn_down_shexp", l),
                                    nm.ckpt("%s.shared_experts.w1.weight", pre),
                                    nm.ckpt("%s.shared_experts.w3.weight", pre),
                                    nm.ckpt("%s.shared_experts.w2.weight", pre),
                                    shard_n ? shard_n : S::kSharedFF,
                                    w.in, w.sgu, w.sff, w.sout,
                                    shard_n ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                                    shard_n ? RAD_SHARD_COL : RAD_SHARD_NONE, shard_off,
                                    S::kSharedFF));

        /* ---- Latent codes for the routed gate_up (rotated i8/128 or MXFP8). */
        RAD_ARCH_TRY(lat_q.declare(b, g, w.lat, S::kLatent));

        /* Fuse IQ8R ernie_router + shared.gate_up + fc1 (3-way) or shared.gate_up + fc1
         * (2-way when router is BF16) into one multi-GEMM at M <= multi_max_m(). */
        {
            const LinearQ& sgu = shared.gate_up;
            if (w.in.q8_fed && w.in.q8_rot &&
                w.in.g8 == S::kTrunkGroup &&
                sgu.i8_rot && !sgu.iqr && !sgu.op_q &&
                fc1.i8_rot && !fc1.iqr && !fc1.op_q &&
                rad_op_declared(b, "gemm_nt_q_multi")) {
                const int64_t m_hi = std::min<int64_t>(g.max_tok, multi_max_m());
                if (router_iq8r) {
                    const rad_op o = RAD_OP_OPT(
                        b, "gemm_nt_q_multi",
                        RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", S::kEmbd),
                                   RAD_INT("group", S::kTrunkGroup), RAD_STR("dtype", "i8a8h"),
                                   RAD_INT("N0", 2 * S::kExperts),
                                   RAD_INT("N1", 2 * shared.n_ff),
                                   RAD_INT("N2", S::kLatent),
                                   RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0)),
                        RAD_WEIGHTS(w_router, w_router_s, sgu.w, sgu.ws, fc1.w, fc1.ws));
                    if (o && rad_op_resolved(b, o))
                        op_ffn_multi = rw(b, o, { w.in.q8, w.in.s8 },
                                          { w.router_y, w.sgu, w.lat.x });
                } else {
                    const rad_op o = RAD_OP_OPT(
                        b, "gemm_nt_q_multi",
                        RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", S::kEmbd),
                                   RAD_INT("group", S::kTrunkGroup), RAD_STR("dtype", "i8a8h"),
                                   RAD_INT("N0", 2 * shared.n_ff),
                                   RAD_INT("N1", S::kLatent),
                                   RAD_INT("src0", 0), RAD_INT("src1", 0)),
                        RAD_WEIGHTS(sgu.w, sgu.ws, fc1.w, fc1.ws));
                    if (o && rad_op_resolved(b, o))
                        op_ffn_multi = rw(b, o, { w.in.q8, w.in.s8 }, { w.sgu, w.lat.x });
                }
            }
        }

        /* ---- The routed experts over the latent. */
        MoeQ::Src ms{};
        fill_moe_src(nm, l, g, cfg, pre, ord, &ms);
        MoeQ::Config& mc = ms.cfg;
        bool known = false;
        if (l == cfg.probed_layer && cfg.probed_count > 0) {
            mc.probed_layer = cfg.probed_layer;
            mc.probed_expert = cfg.probed_expert;
            mc.probed_count = cfg.probed_count;
            known = cfg.probed_known;
            if (known) {
                mc.expert_rot = cfg.expert_iqr ? 1 : 0;
                mc.expert_iqr = cfg.expert_iqr && cfg.probed_iqr ? 1 : 0;
                mc.expert_i8  = cfg.expert_iqr && cfg.probed_i8 ? 1 : 0;
                mc.expert_w4  = cfg.expert_iqr && cfg.probed_w4 ? 1 : 0;
                mc.expert_nl  = cfg.expert_iqr && cfg.probed_nl ? 1 : 0;
                mc.expert_g64 = cfg.expert_iqr && cfg.probed_g64 ? 1 : 0;
                mc.expert_mx  = cfg.expert_iqr ? 0 : 1;
            }
        } else {
            RAD_ARCH_TRY(MoeQ::probe(b, nm, l, ms, &mc));
            RadEncoding e{};
            const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                  (long long)(mc.probed_expert + mc.probed_count - 1));
            known = weight_enc(b, pn, &e);
        }
        if (known) {
            const bool want_iqr = cfg.expert_iqr;
            const bool ok = want_iqr ? int8_arm(mc) : (mc.expert_mx != 0);
            if (!ok) {
                RadEncoding e{};
                char en[256] = {};
                const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                      (long long)(mc.probed_expert + mc.probed_count - 1));
                if (weight_enc(b, pn, &e)) rad_enc_format(&e, en, sizeof en);
                fprintf(stderr, "radiance: '%s' is %s; ERNIE-5.5 routed experts require "
                                "IQR-V4/IQ3R-S (trellis/fwht128), rotated int8, or OCP MXFP4\n",
                        pn, en);
                return RAD_E_DTYPE;
            }
        } else {
            if (cfg.expert_iqr) { mc.expert_rot = 1; mc.expert_iqr = 1; }
            else                { mc.expert_mx = 1; }
        }
        Geom ge = g;
        ge.n_embd = S::kLatent;
        ge.n_ff_all = S::kExpertFF;
        MoeQ::Wire mw = w.moe;
        mw.h = w.lat;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));

        /* Single-token collaborative router+scatter fusion (M == 1): router_ernie_block_scatter
         * runs all 8 waves across 512 experts and folds moe_scatter into the same workgroup
         * (faster than separate launches at M=1; multi-row batches stay separate so router blocks
         * fan across CUs). */
        topk_scatter_rows = 0;
        op_topk_scatter = 0;
        const int64_t srows = std::min<int64_t>(moe.c.rows, 1);
        if (!moe.scatter_inv && srows > 0 && rad_op_declared(b, "router_ernie_topk_scatter")) {
            const int n_prot = moe.prot_list ? 1 : 0;
            const RadParam ps[] = { RAD_RANGE("M", 1, srows),
                                    RAD_INT("n_expert", S::kExperts),
                                    RAD_INT("n_local", cfg.n_expert),
                                    RAD_INT("top_k", S::kTopK),
                                    RAD_INT("norm", 1),
                                    RAD_STR("dtype", "f32"),
                                    RAD_INT("expert_base", cfg.expert_base),
                                    RAD_STR("protect", moe.prot_list) };
            op_topk_scatter = rw(b, rad_decl_op(b, "router_ernie_topk_scatter", ps, 7 + n_prot,
                                                RAD_WEIGHTS(w_bias, w_scale)),
                                 { w.logits },
                                 { w.moe.ids, w.moe.ew, w.moe.sorted, w.moe.eoff, w.moe.ecnt });
            if (op_topk_scatter) topk_scatter_rows = srows;
        }

        /* ---- latent_norm, its rotated int8 codes, fc2 back to 4096, plus the shared expert.
         * Sharded, fc2 and the shared expert both split the 2048-wide dim on identical column
         * slices [shard_off, shard_off + shard_n), sum their local partials into w.out first, and
         * finish with one all-reduce of w.out. */
        {
            const char* nn = nm.f("blk.%d.ffn_latent_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.latent_norm.weight", pre)));
            w_lnorm = decl_w(b, nn, RAD_F32, { S::kLatent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_lnorm) return RAD_E_INVAL;
            RAD_ARCH_TRY(ln_nq.declare(b, g, w_lnorm, w.lat.x, w.ln, S::kLatent));
        }
        if (shard_n) {
            fc2.a_full_k = S::kLatent;
            fc2.a_col_off = shard_off;
        }
        RAD_ARCH_TRY(fc2.declare(b, nm, g, nm.f("blk.%d.ffn_latent_out", l), S::kEmbd,
                                 shard_n ? shard_n : S::kLatent,
                                 shard_n ? RAD_SHARD_COL : RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.fc2_latent_proj.weight", pre) }, w.ln, w.out, 0, {},
                                 shard_off, shard_n ? shard_off + shard_n : 0));
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", S::kEmbd),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { w.out, w.sout }, { w.out });
        if (!op_add) return RAD_E_INVAL;
        /* Sharded, w.out holds this rank's fc2 partial and w.sout holds its shared-expert partial;
         * op_add folds them locally before one collective reduces w.out (or callers fuse that
         * collective with ffn_hc.write via ar_mhc_post at world == 3). Exact across every rank. */
        if (shard_n) op_trunk_ar = GlmTp::reduce(b, g, w.out, true);
        return shard_n && !op_trunk_ar ? RAD_E_INVAL : RAD_OK;
    }

    /* act.in -> out, overwriting out. In declaration order. With `ar_taken`, skips op_trunk_ar so
     * the caller can fuse the reduction into ar_mhc_post. */
    void step(RadCtx* c, const RadBatch* batch, bool ar_taken = false) const {
        using S = ErnieFfnShape;
        const int64_t T = batch->n_tok;
        const bool topk_fused = op_topk_scatter && T <= topk_scatter_rows;
        if (op_ffn_multi && T <= multi_max_m()) {
            /* The fused multi-GEMM writes router_y / sgu / lat.x in one pass; the router cast
             * (IQ8R) and the act + down half of the shared expert still run separately. */
            if (router_iq8r) {
                RAD_ISSUE_N(c, op_ffn_multi, T,
                            brow_slice(w.in.q8, 0, T, S::kEmbd),
                            brow_slice(w.in.s8, 0, T, S::kEmbd / w.in.g8),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(w_router), RAD_W(w_router_s),
                            RAD_W(shared.gate_up.w), RAD_W(shared.gate_up.ws),
                            RAD_W(fc1.w), RAD_W(fc1.ws),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            brow_slice(w.router_y, 0, T, 2 * S::kExperts),
                            brow_slice(w.sgu, 0, T, 2 * shared.n_ff),
                            brow_slice(w.lat.x, 0, T, S::kLatent),
                            RAD_NONE, RAD_NONE);
                RAD_ISSUE_N(c, op_router_cast, T, brows(w.router_y, T), brows(w.logits, T));
            } else {
                RAD_ISSUE_N(c, op_router, T, brows(w.in.x, T), RAD_W(w_router),
                            brows(w.logits, T));
                RAD_ISSUE_N(c, op_ffn_multi, T,
                            brow_slice(w.in.q8, 0, T, S::kEmbd),
                            brow_slice(w.in.s8, 0, T, S::kEmbd / w.in.g8),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(shared.gate_up.w), RAD_W(shared.gate_up.ws),
                            RAD_W(fc1.w), RAD_W(fc1.ws),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            brow_slice(w.sgu, 0, T, 2 * shared.n_ff),
                            brow_slice(w.lat.x, 0, T, S::kLatent),
                            RAD_NONE, RAD_NONE, RAD_NONE);
            }
            if (!topk_fused)
                RAD_ISSUE_N(c, op_topk, T, brows(w.logits, T), RAD_W(w_bias), RAD_W(w_scale),
                            brows(w.moe.ids, T), brows(w.moe.ew, T));
            shared.step_after_gu(c, T);
            lat_q.step(c, T);
        } else {
            if (router_iq8r) {
                RAD_ISSUE_N(c, op_router, T, brow_slice(w.in.q8, 0, T, S::kEmbd),
                            brow_slice(w.in.s8, 0, T, S::kEmbd / w.in.g8), RAD_W(w_router),
                            RAD_W(w_router_s), brow_slice(w.router_y, 0, T, 2 * S::kExperts),
                            RAD_NONE, RAD_NONE);
                RAD_ISSUE_N(c, op_router_cast, T, brows(w.router_y, T), brows(w.logits, T));
            } else {
                RAD_ISSUE_N(c, op_router, T, brows(w.in.x, T), RAD_W(w_router),
                            brows(w.logits, T));
            }
            if (!topk_fused)
                RAD_ISSUE_N(c, op_topk, T, brows(w.logits, T), RAD_W(w_bias), RAD_W(w_scale),
                            brows(w.moe.ids, T), brows(w.moe.ew, T));
            fc1.step(c, w.in, w.lat.x, T);
            shared.step(c, T);
            lat_q.step(c, T);
        }
        if (topk_fused) {
            const RadOperand ecnt = w.moe.ecnt_pitch > 0
                ? brow_slice(w.moe.ecnt, layer, 1, w.moe.ecnt_pitch)
                : brows(w.moe.ecnt, cfg.n_expert);
            RAD_ISSUE_N(c, op_topk_scatter, T, brows(w.logits, T), RAD_W(w_bias), RAD_W(w_scale),
                        brows(w.moe.ids, T), brows(w.moe.ew, T),
                        brows(w.moe.sorted, T * S::kTopK), brows(w.moe.eoff, cfg.n_expert + 1),
                        ecnt);
        }
        moe.step(c, batch, topk_fused);
        ln_nq.step(c, T, w_lnorm, w.lat.x, w.ln);
        fc2.step(c, w.ln, w.out, T);
        RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, S::kEmbd),
                    brow_slice(w.sout, 0, T, S::kEmbd), brow_slice(w.out, 0, T, S::kEmbd));
        /* The shard's one collective, and as late as the layer allows: everything from the router
         * down is independent of its answer, so the ranks meet here instead of waiting on each
         * other earlier. */
        if (op_trunk_ar && !ar_taken)
            RAD_ISSUE_N(c, op_trunk_ar, T * S::kEmbd, brows(w.out, T), RAD_NONE);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_ERNIE_MOE_H */
