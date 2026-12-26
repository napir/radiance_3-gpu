/* r2d_ds41_sparse.inc -- DeepSeek-V4.1's sparse ops in r2d_rows.cpp, included three times:
 * R2D_DS41_SPECS (parameter/operand specs and constraints, file scope), R2D_DS41_SCHEMAS (entries of
 * kSchemas) and R2D_DS41_ROWS (entries of kKernels). No include guard, on purpose. */
#if defined(R2D_DS41_SPECS)

/* libref's schemas (libref/ref_registry.cpp), field for field. */

/* r2d_ds41_sparse.hip's launch checks. The latent is 512 wide (16-byte loads of 512/ratio-wide
 * compressed slots: ratio <= 64), at most 1024 window and 2048 selected keys a row (the per-row
 * key list and scores live in LDS). M is any: the grid loops over rows. */
static const RadConstraint cDs41AttnSparseSink[] = {
    C_GE("M", 1),       C_GE("heads", 1), C_EQ("dim", 512), C_GE("window", 1), C_LE("window", 1024),
    C_GE("ratio", 0),   C_LE("ratio", 64), C_GE("topk", 0),  C_LE("topk", 2048),
    C_IN("dtype", "bf16"),
};
/* 128-wide index keys held in registers, a slot dim/ratio wide read 16 bytes at a time. */
static const RadConstraint cDs41IndexScore[] = {
    C_GE("M", 1),     C_GE("heads", 1), C_EQ("dim", 128),      C_GE("ratio", 1), C_LE("ratio", 16),
    C_GE("width", 1), C_LE("width", 1073741823), C_IN("dtype", "bf16"),
};
static const RadConstraint cDs41IndexCand[] = {
    C_GE("M", 1),          C_GE("width", 1), C_LE("width", 1073741823), C_GE("block", 1),
    C_GE("topk_blocks", 1), C_GE("ratio", 1),
};
static const RadConstraint cDs41IndexTopk[] = {
    C_GE("M", 1), C_GE("width", 1), C_LE("width", 1073741823), C_GE("topk", 1),
    C_LE("topk", 1073741823), C_GE("ratio", 1),
};

static const RadConstraint cDs41IndexScorePos[] = {
    C_P2P, C_EQ("M", 1), C_EQ("heads", 32), C_EQ("dim", 128), C_GE("ratio", 1), C_LE("ratio", 2),
    C_GE("width", 4), C_LE("width", 268435452), C_DIV("width", 4),
    C_IN("dtype", "bf16"), C_IN("key_format", "e4m3_ue8m0_32"),
};
static const RadConstraint cDs41IndexPosPairs[] = {
    C_P2P, C_EQ("M", 1), C_EQ("topk", 512), C_GE("ratio", 1), C_LE("ratio", 2),
    C_GE("width", 4), C_LE("width", 268435452), C_DIV("width", 4),
};
static const RadConstraint cDs41IndexPosMerge[] = { C_P2P, C_EQ("M", 1), C_EQ("topk", 512) };
static const RadConstraint cDs41AttnMaterialize[] = {
    C_P2P, C_EQ("M", 5), C_EQ("dim", 512), C_EQ("topk", 512),
    C_GE("ratio", 1), C_LE("ratio", 2), C_GE("width", 1), C_LE("width", 1073741823),
    C_IN("latent_format", "e4m3_e4m3_16"),
};

#elif defined(R2D_DS41_ROWS)

{ "ds41_attn_sparse_sink_d512_bf16", "attn_sparse_sink", "attn",
  "latent attention (key = value) over the window keys and the selected compressed entries, "
  "per-head sinks; libref's key order and roundings (glibc expf algorithm), so libref's bits",
  "dim 512, any heads, window <= 1024, topk <= 2048, ratio 0..64; <= 48 rows one workgroup a "
  "(head group of 1/2/4/8, row); > 48 rows one workgroup a (d half, head group of 1/2/4/8, row)",
  "bf16 q, caches and out, or an E4M3 compressed cache (latent_format e4m3_e4m3_16: widened as "
  "read to the bf16 cache's words, its bits in every form; the decode band on the tiled PV); f32 "
  "sinks; i32 tables, positions, selections",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDs41AttnSparseSink), NOTUNE,
  nullptr, nullptr, r2d_rad_ds41_attn_sparse_sink, nullptr, nullptr, nullptr,
  r2d_shape_attn_sparse_sink },
{ "ds41_index_score_d128_bf16", "index_score", "attn",
  "indexer score sum_h relu(q_h.k_j) w_h over a paged index cache, libref's roundings and order",
  "dim 128, any heads, ratio 1..16, row_part; a thread an entry (1, 2, 4 or 8 waves an entry "
  "group by grid size), -inf past (pos+1)/ratio without reading keys",
  "bf16 q, w and cache, or an E4M3 cache (key_format e4m3_ue8m0_32: widened as read, the bf16 "
  "cache's bits); i32 tables and positions; f32 score",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDs41IndexScore), NOTUNE,
  nullptr, nullptr, r2d_rad_ds41_index_score, nullptr, nullptr, nullptr,
  r2d_shape_index_score },
{ "ds41_index_candidates", "index_candidates", "select",
  "two-level top-k level one: block maxima, newest block pinned, exact top topk_blocks by radix "
  "select, ties to the lower block",
  "any width and block; one 1024-thread block a row",
  "f32 score, i32 positions and keep (a bit a block, a wave's ballot a word)",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDs41IndexCand), NOTUNE,
  nullptr, nullptr, r2d_rad_ds41_index_candidates, nullptr, nullptr, nullptr,
  r2d_shape_index_candidates },
{ "ds41_index_topk", "index_topk", "select",
  "exact top-k passed positions by radix select, ties to the lower position, ascending, -1 fill",
  "any width and topk; one 1024-thread block a row, or at <= 16 rows over >= 4 chunks of 8192 "
  "positions (topk <= 2048) a chunk-parallel pass and a merge (scratch)",
  "f32 score, i32 keep (a bit a block), positions and sel",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDs41IndexTopk), NOTUNE,
  nullptr, nullptr, r2d_rad_ds41_index_topk, r2d_rad_ds41_index_topk_scratch, nullptr, nullptr,
  r2d_shape_index_topk },

{ "ds41_index_score_pos_d128", "index_score_pos", "attn",
  "exact M1 index score over a rank's contiguous quarter of global positions",
  "TP4 P2P; 32 heads, dim128, ratio1 or2; width is padded local score width",
  "bf16 q, w; E4M3 UE8M0 keys; f32 scores",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDs41IndexScorePos), NOTUNE,
  nullptr, nullptr, r2d_rad_ds41_index_score_pos, nullptr, nullptr, nullptr,
  r2d_shape_index_score_pos },
{ "ds41_index_pos_pairs", "index_pos_pairs", "select",
  "local exact top512 pairs: score key and global position, ascending position",
  "TP4 P2P; M1, optional global block8 keep, local score width multiple of4",
  "f32 scores, i32 mask and positions, 1024 i32 packed words",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDs41IndexPosPairs), NOTUNE,
  nullptr, nullptr, r2d_rad_ds41_index_pos_pairs, r2d_rad_ds41_index_pos_pairs_scratch, nullptr, nullptr,
  r2d_shape_index_pos_pairs },
{ "ds41_index_pos_merge", "index_pos_merge", "select",
  "exact global top512 from four rank-major local top512 packed pair lists",
  "TP4 P2P; M1, lower global ID tie wins, ascending selection, -1 padding",
  "4096 i32 packed words, 512 i32 global position IDs",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDs41IndexPosMerge), NOTUNE,
  nullptr, nullptr, r2d_rad_ds41_index_pos_merge, nullptr, nullptr, nullptr,
  r2d_shape_index_pos_merge },
{ "ds41_attn_materialize_fp8_bf16", "attn_sparse_materialize_fp8_bf16", "attn",
  "exact selected latent FP8 to canonical BF16 rows and identity/remapped I32 slots",
  "M5 S1 top512 dim512 original ratio1 or2, one wave per selected slot",
  "E4M3/E4M3-16 compressed paged cache -> BF16 canonical ratio1, I32 tables and selection",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDs41AttnMaterialize), NOTUNE,
  nullptr, nullptr, r2d_rad_ds41_attn_materialize, nullptr, nullptr, nullptr,
  r2d_shape_attn_sparse_materialize },

#endif
