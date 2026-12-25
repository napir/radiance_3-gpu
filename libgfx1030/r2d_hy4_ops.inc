#ifdef R2D_HY4_SPECS
static const int64_t kMlaSinkHg[] = { 0, 1, 2, 4 };
static const int64_t kMlaSinkKb[] = { 2, 1 };
static const int64_t kMlaKvMb[] = { 0, 1, 2, 4, 8 };
static const int64_t kMlaKvStage[] = { 0, 1 };
static const int64_t kAkvSinkBq[] = { 64, 128 };

static const RadConstraint cAttnKvSink[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("heads", 1), C_LE("heads", 65535), C_EQ("head_dim", 256),
    C_GE("window", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cEngramGate[] = { C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1),
                                             C_LE("hc", 8), C_IN("dtype", "bf16") };
static const RadConstraint cEngramGateIhcAttn[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16")
};
static const RadConstraint cDflySel[] = { C_GE("M", 1), C_GE("ratio", 1), C_GE("blocks", 1),
                                          C_GE("blocks_in", 1) };
static const RadConstraint cEngramIds[] = {
    C_GE("M", 1), C_GE("heads", 1), C_GE("ngram", 2), C_LE("ngram", 8),
    C_GE("map_size", 1),
};
static const RadConstraint cEngramIdsMulti[] = { C_GE("M", 1), C_GE("ngram", 2), C_LE("ngram", 8),
                                                 C_GE("heads", 1), C_GE("n_layers", 1) };
static const RadConstraint cEngramNorm[] = { C_GE("M", 1), C_GE("heads", 1), C_GE("n", 1),
                                             C_IN("dtype", "bf16") };
static const RadConstraint cGateMul[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1),
                                          C_IN("dtype", "bf16") };
static const RadConstraint cIdxPoolGated[] = {
    C_EQ("n", 128), C_EQ("ratio", 4), C_GE("rotary_dim", 2), C_LE("rotary_dim", 128),
    C_DIV("rotary_dim", 2), C_IN("mode", "gptj imrope_gptj"), C_IN("dtype", "bf16"),
};
static const RadConstraint cIdxScore[] = {
    C_EQ("n", 128), C_EQ("heads", 16), C_GE("blocks", 1), C_LE("blocks", 1048576),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cIhcJunction[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
};
static const RadConstraint cIhcPre[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1), C_LE("n", 16384), C_GE("hc", 2), C_LE("hc", 8),
    C_GE("rows", 2), C_LE("rows", 16), C_IN("dtype", "bf16"),
};
static const RadConstraint cHy4IhcPost[] = {
    C_GE("M", 1),  C_LE("M", 65535), C_GE("n", 1),          C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),    C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaAttnPagedSink[] = {
    C_GE("M", 1),       C_LE("M", 65535),      C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 8),   C_LE("heads", 64),     C_DIV("heads", 8),
    C_IN("block_size", "1 2 4 8 16 32 64 128 256"), C_GE("window", 0), C_IN("dtype", "bf16")
};
static const RadConstraint cMlaAttnSelSink[] = {
    C_GE("M", 1),       C_LE("M", 65535),      C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 8),   C_LE("heads", 64),     C_DIV("heads", 8),       C_GE("blocks", 1),
    C_IN("block_size", "1 2 4 8 16 32 64 128 256"), C_IN("dtype", "bf16")
};
static const RadConstraint cMlaExpandGate[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaExpandGateQuant[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaKvSplit[] = {
    C_GE("M", 1), C_GE("heads", 1), C_GE("k_dim", 1), C_GE("v_dim", 1), C_GE("rope_dim", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMlaProjectKv[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("k_dim", 192),
    C_EQ("v_dim", 256), C_EQ("latent_dim", 512), C_IN("mode", "absorb expand"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cSwigluClampedHadQuantI8g[] = {
    C_GE("M", 1), C_GE("n", 128), C_DIV("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadTunable tAttnKvSink[] = {
    { "bq", kAkvSinkBq, NELEM(kAkvSinkBq), 128, "query rows a workgroup: 128 or 64" },
};
static const RadTunable tMlaKv[] = {
    { "mb", kMlaKvMb, NELEM(kMlaKvMb), 0, "16-token tiles a wave shares each kv_b fragment over" },
    { "stage", kMlaKvStage, NELEM(kMlaKvStage), 0, "expand at four token tiles" },
};
static const RadTunable tMlaSink[] = {
    { "hg", kMlaSinkHg, NELEM(kMlaSinkHg), 0, "sixteen-head groups a workgroup" },
    { "kb", kMlaSinkKb, NELEM(kMlaSinkKb), 2, "key buffers in LDS" },
};
#endif

#ifdef R2D_HY4_ROWS
{ "mla_attn_paged_sink_bf16", "mla_attn_paged_sink", "attn",
  "absorbed MLA paged attention with learnable sink (gfx1030)",
  "latent_dim=512, rope_dim=64, heads 8..64 mult 8, block_size pow2<=256",
  "bf16 Q/rotary/cache/output, f32 sinks/softmax",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaAttnPagedSink), ROW(tMlaSink), nullptr,
  nullptr, nullptr, r2d_rad_mla_attn_paged_sink, r2d_rad_mla_attn_paged_sink_scratch, nullptr,
  nullptr, r2d_shape_mla_attn_paged_sink },
{ "mla_attn_sel_sink_bf16", "mla_attn_sel_sink", "attn",
  "absorbed MLA selected-block attention with learnable sink (gfx1030)",
  "latent_dim=512, rope_dim=64, heads 8..64 mult 8, block_size pow2<=256",
  "bf16 Q/rotary/cache/output, f32 sinks/softmax",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaAttnSelSink), ROW(tMlaSink), nullptr,
  nullptr, nullptr, r2d_rad_mla_attn_sel_sink, r2d_rad_mla_attn_sel_sink_scratch, nullptr,
  nullptr, r2d_shape_mla_attn_sel_sink },
{ "attn_kv_sink_h256", "attn_kv_sink", "attn",
  "dense causal attention over separate K/V with window and sink (gfx1030)",
  "head_dim=256, heads<=65535, any window, ragged cu_q/cu_k",
  "bf16 q/k/v/out, f32 sinks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cAttnKvSink), ROW(tAttnKvSink), nullptr,
  nullptr, nullptr, r2d_rad_attn_kv_sink_h256, nullptr, nullptr, nullptr,
  r2d_shape_attn_kv_sink },
{ "ihc_pre_bf16", "ihc_pre", "norm", "independent hyper-connection read (gfx1030)",
  "M 1..65535, n 1..16384, hc 2..8, rows hc or 2*hc",
  "bf16 activation, f32 weights and coefficients",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cIhcPre), NOTUNE,
  nullptr, nullptr, r2d_rad_ihc_pre, nullptr, nullptr, nullptr,
  r2d_shape_ihc_pre },
{ "ihc_post_bf16", "ihc_post", "norm", "independent hyper-connection write (gfx1030)",
  "M 1..65535, n 1..16384, hc 2..8", "bf16 activation, f32 post",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cHy4IhcPost), NOTUNE,
  nullptr, nullptr, r2d_rad_ihc_post, nullptr, nullptr, nullptr,
  r2d_shape_ihc_post },
{ "rmsnorm_ihc_junction_bf16", "rmsnorm_ihc_junction", "norm",
  "fused iHC junction (gfx1030)",
  "M 1..65535, n mult 8 <=16384, hc 2..8",
  "bf16 activations, f32 gains/tables",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cIhcJunction), NOTUNE,
  nullptr, nullptr, r2d_rad_rmsnorm_ihc_junction, nullptr, nullptr, nullptr,
  r2d_shape_rmsnorm_ihc_junction },
{ "gate_mul_bf16", "gate_mul", "elem", "a * sigmoid(g) (gfx1030)",
  "M 1..65535, any n", "bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cGateMul), NOTUNE,
  nullptr, nullptr, r2d_rad_gate_mul, nullptr, nullptr, nullptr,
  r2d_shape_gate_mul },
{ "mla_project_kv_bf16", "mla_project_kv", "attn",
  "absorbed MLA per-head projections (gfx1030)",
  "heads 1..64, k_dim 192, v_dim 256, latent 512, M 1..65535", "bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaProjectKv), ROW(tMlaKv), nullptr,
  nullptr, nullptr, r2d_rad_mla_project_kv, nullptr, nullptr, nullptr,
  r2d_shape_mla_project_kv },
{ "mla_expand_gate_bf16", "mla_expand_gate", "attn",
  "fused MLA expand + sigmoid gate (gfx1030)",
  "heads 1..64, k_dim 192, v_dim 256, latent 512", "bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaExpandGate), ROW(tMlaKv), nullptr,
  nullptr, nullptr, r2d_rad_mla_expand_gate, nullptr, nullptr, nullptr,
  r2d_shape_mla_expand_gate },
{ "mla_expand_gate_had_quant_i8g", "mla_expand_gate_had_quant_i8g", "attn",
  "fused MLA expand + sigmoid gate + FWHT128 i8 quant (gfx1030)",
  "heads 1..64, k_dim 192, v_dim 256, latent 512, group 128", "bf16 -> i8",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaExpandGateQuant), ROW(tMlaKv), nullptr,
  nullptr, nullptr, r2d_rad_mla_expand_gate_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_mla_expand_gate_had_quant_i8g },
{ "mla_kv_split_bf16", "mla_kv_split", "attn",
  "kv_b output split into k and v heads (gfx1030)",
  "any M, heads, k_dim, v_dim, rope_dim", "bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaKvSplit), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_kv_split, nullptr, nullptr, nullptr,
  r2d_shape_mla_kv_split },
{ "dfly_sel_i32", "dfly_sel", "attn",
  "DFly2/2.1 draft row page table and length (gfx1030)",
  "M >= 1, ratio >= 1, blocks >= 1, blocks_in >= 1",
  "i32 in and out; count optional",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDflySel), NOTUNE,
  nullptr, nullptr, r2d_rad_dfly_sel, nullptr, nullptr, nullptr,
  r2d_shape_dfly_sel },
{ "engram_ids_i32", "engram_ids", "vocab",
  "Engram hash ids and mask, one thread a (row, head) (gfx1030)",
  "ngram 2..8, heads a multiple of ngram-1; ids i32 or i64",
  "i32 tokens, positions, map, state and mask; i64 multipliers, vocabulary sizes and offsets",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cEngramIds), NOTUNE,
  nullptr, nullptr, r2d_rad_engram_ids, nullptr, nullptr, nullptr,
  r2d_shape_engram_ids },
{ "engram_ids_multi_i32", "engram_ids_multi", "vocab",
  "Engram hash ids across n_layers tables (gfx1030)",
  "n_layers >= 1, ngram 2..8, heads a multiple of ngram-1; ids i32 or i64",
  "i32 tokens, positions, state and mask; tables of map, mult, vocab_sizes, offsets",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cEngramIdsMulti), NOTUNE,
  nullptr, nullptr, r2d_rad_engram_ids_multi, nullptr, nullptr, nullptr,
  r2d_shape_engram_ids_multi },
{ "engram_norm_bf16", "engram_norm", "norm", "Engram per-head RMSNorm (gfx1030)",
  "M>=1, heads>=1, n>=1", "bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cEngramNorm), NOTUNE,
  nullptr, nullptr, r2d_rad_engram_norm, nullptr, nullptr, nullptr,
  r2d_shape_engram_norm },
{ "engram_gate_bf16", "engram_gate", "norm", "Engram per-stream gate add (gfx1030)",
  "M>=1, n>=1, hc 1..8", "bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cEngramGate), NOTUNE,
  nullptr, nullptr, r2d_rad_engram_gate, nullptr, nullptr, nullptr,
  r2d_shape_engram_gate },
{ "engram_gate_ihc_attn_bf16", "engram_gate_ihc_attn", "norm",
  "fused Engram gate + iHC pre + rmsnorm (gfx1030)",
  "M 1..65535, n mult 8 <=16384, hc 2..8", "bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cEngramGateIhcAttn), NOTUNE,
  nullptr, nullptr, r2d_rad_engram_gate_ihc_attn, nullptr, nullptr, nullptr,
  r2d_shape_engram_gate_ihc_attn },
{ "idx_pool_gated_fp8", "idx_pool_gated_fp8", "attn",
  "compressed indexer gated pool + FP8 (gfx1030)",
  "n 128, ratio 4, gptj/imrope_gptj", "bf16 -> fp8",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cIdxPoolGated), NOTUNE,
  nullptr, nullptr, r2d_rad_idx_pool_gated_fp8, nullptr, nullptr, nullptr,
  nullptr },
{ "idx_pool_gated_i8", "idx_pool_gated_i8", "attn",
  "compressed indexer gated pool + i8 (gfx1030)",
  "n 128, ratio 4, gptj/imrope_gptj", "bf16 -> i8",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cIdxPoolGated), NOTUNE,
  nullptr, nullptr, r2d_rad_idx_pool_gated_i8, nullptr, nullptr, nullptr,
  nullptr },
{ "idx_pool_gated_f32", "idx_pool_gated", "attn",
  "compressed indexer gated pool (gfx1030)",
  "n 128, ratio 4, gptj/imrope_gptj", "bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cIdxPoolGated), NOTUNE,
  nullptr, nullptr, r2d_rad_idx_pool_gated, nullptr, nullptr, nullptr,
  nullptr },
{ "idx_score_bf16", "idx_score", "attn",
  "compressed indexer group score (gfx1030)",
  "n 128, heads 16, blocks <=1M", "bf16 -> f32",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cIdxScore), NOTUNE,
  nullptr, nullptr, r2d_rad_idx_score, nullptr, nullptr, nullptr,
  nullptr },
{ "swiglu_clamped_had_quant_i8g", "swiglu_clamped_had_quant_i8g", "quant",
  "clamped SwiGLU + FWHT128 + symmetric i8 quant (gfx1030)",
  "M>=1, n mult 128, group 128", "bf16 -> i8",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cSwigluClampedHadQuantI8g), NOTUNE,
  nullptr, nullptr, r2d_rad_swiglu_clamped_had_quant_i8g, nullptr, nullptr, nullptr,
  nullptr },
#endif
