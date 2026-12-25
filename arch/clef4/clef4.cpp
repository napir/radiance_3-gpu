/* clef4.cpp -- Cloudflare's clef-2 decision model: the Qwen4-Exp trunk (arch/qwen4exp_fp8,
 * `model_type: qwen4_exp`; the release is a Qwen4-35B-A3B fine-tune) with the joint schema head
 * on the card (arch/clef/rad_block_clef.h), served on /v1/systemone.
 *
 * The same shape as arch/clef for the qwen35 trunks: include the trunk verbatim with its exports
 * off, declare the head after it, and answer the step's rows from the head. Two trunk hooks carry
 * it: the trunk's `op_logits_fill` (the decision step skips the logits GEMM and zero-fills the
 * sampled rows) and the head reading the trunk's `a_x.x` -- output_hc's all-rows narrow output,
 * which the trunk's step is patched to produce for a decision batch even when only a few rows are
 * sampled (qwen35's final-norm output `a_h.x`).
 *
 * A new architecture id, not a second {"qwen4exp", ""} claim: claim matching is exact on
 * (arch_id, quant) (core/build/startup.cpp), so a second identical claim would make qwen4exp
 * ambiguous and route plain qwen4exp containers into this plugin. "clef4" is what
 * `rad-convert --arch clef4` stamps; the server routes /v1/systemone off decision.type=clef in
 * the container header, not off the id. */
#define RAD_ARCH_NO_EXPORTS 1
#include "../qwen4exp_fp8/qwen4exp_fp8.cpp"
#undef RAD_ARCH_NO_EXPORTS

#include "../clef/rad_block_clef.h"

#include <cstdio>

namespace clef4 {

using namespace rad::arch;

static ClefHead g_head[MAX_SLOTS];
/* The sizing declare's head, beside the trunk's namespace-scope probe_model: a shape_probe
 * declare must not overwrite the serving head, and the head's own arenas (its hn cache, the
 * per-request NM-row buffers) must be in the sizing pass that plans them. */
static thread_local ClefHead probe_head;

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    const int slot = rad_build_slot(ctx);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS)
        return RAD_E_INVAL;
    if (!ClefHead::present(meta)) {
        std::fprintf(stderr, "radiance: clef4 serves a container converted with "
                             "--arch clef4 --set decision.type=clef and the head added (--add "
                             "joint_head.safetensors); this one declares no decision model\n");
        return RAD_E_INVAL;
    }
    RAD_ARCH_TRY(qwen4exp_fp8::declare(b, meta, ctx));
    qwen4exp_fp8::Model& m =
        ctx->shape_probe ? qwen4exp_fp8::probe_model : qwen4exp_fp8::g_model[slot];
    ClefHead& h = ctx->shape_probe ? probe_head : g_head[slot];
    h = ClefHead{};
    m.op_logits_fill = clef_logits_fill(b, m.nm, m.g, m.b_logits);
    if (!m.op_logits_fill) return RAD_E_INVAL;
    return h.declare(b, meta, ctx, m.nm, m.g, m.a_x.x, m.b_logits, m.w_lm_head, m.kv_full,
                     (int)m.g.n_layer + 256);
}

static void step(RadCtx* c, const RadBatch* batch) {
    qwen4exp_fp8::step(c, batch);
    if (batch->enc || batch->draft_pass != 0) return;
    const int slot = rad_slot(c);
    ClefHead& h = g_head[slot];
    qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[slot];
    /* output_hc read every token row for this decision step (the trunk's decision_rows path);
     * cache them as the head's hn, then answer every sequence that carries words. */
    h.step_tokens(c, batch, m.a_x.x);
    if (batch->n_out > 0) h.step_heads(c, batch, m.b_logits, m.w_lm_head);
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    return qwen4exp_fp8::probe(meta, out);
}

}  /* namespace clef4 */

RAD_ARCH_PROBE(clef4)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(clef4, "0.1.0",
                       "Cloudflare's clef-2 (Qwen4-35B-A3B): Qwen4-Exp trunk with the joint "
                       "schema head on the card for /v1/systemone",
                       { "clef4", "", 0, 0 })
