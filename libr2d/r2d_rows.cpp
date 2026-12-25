/* r2d_rows.cpp -- kernel row table and plugin exports for libr2d (RDNA2: gfx1030 / gfx1031 /
 * gfx1032, and the `gfx10-3-generic` family target).
 *
 * Op schemas are drawn from abi/rad_op_schemas.h through rad_build_kernel_schema_subset(), so this
 * library declares no schema of its own. Every op libr2d does not implement is left to libgeneric,
 * which the loader ranks immediately behind it (rad_plugin_uses_generic() -> 1).
 */
#include "r2d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <dirent.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

#ifndef R2D_BUILD_TARGET
#  define R2D_BUILD_TARGET "gfx1031"
#endif

/* Between the two device libraries of one machine, a chip-specific BM here wins over libgeneric's
 * row for the same op band regardless of priority, because plugin order is absolute. Priority only
 * orders libr2d's own rows, and every one of them is a whole-op band: nothing in this library is a
 * narrower claim than the generic row it replaces. */
static constexpr int R2D_PRIO = 100;

/* ================================================================== constraints */

/* The bf16 trunk GEMM, every geometry. The two arms split at M: the launch picks the row-streaming
 * decode arm at 16 rows or fewer and the 64x64 tile above that, so one row covers both heights. */
static const RadConstraint cGemmBf16[] = {
    C_IN("dtype", "bf16"),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};

/* gemm_nt_q at dtype i8a8h, group 256: IQ8R, the w8a8 trunk GEMM. A rotated int8 activation (one f32
 * scale a (token, 256 of K)) against rotated int8 weight codes (one bf16 a (row, 256 of K), the
 * product of the stored u8 and bf16 levels, joined at load by r2d_layout.cpp). Both arms need K
 * whole 256-groups -- a group is one fold of the accumulator chain and the bound that makes its
 * int32 sub-sum an f32 libref holds exactly -- and nothing else about the geometry: M and N are free,
 * since a partial tile is a store bound and the scale streams are read per row and column.
 *
 * The dtype is shared with forms this row does not serve: the same rotation at group 128 (one bf16
 * level), the i4/i5/i6 and tcq families kept at their codes' width, and the unrotated i8a8 grid. The
 * group and K constraints keep the 128-column ones out; the entry point refuses a call whose operands
 * are not IQ8R's for its own band, and libgeneric serves the rest. */
static const RadConstraint cGemmIq8r[] = {
    C_IN("dtype", "i8a8h"),
    C_EQ("group", 256),
    C_DIV("K", 256),
    C_GE("M", 1), C_GE("N", 1),
};

/* gemm_nt_q at dtype i8a8h, group 128: the retrieval FFNs' narrow form, one bf16 scale a (row, 128
 * of K) and a 128-wide rotation (libquant `codes=i8 group=128 scale=bf16 transform=fwht128`, which
 * is what Qwen3-Embedding's FFN recipe states). One level instead of IQ8R's joined u8/bf16 pair, so
 * no layout adapter is needed: the stored plane is already the bf16 the kernel reads. A group's 128
 * int8 products still sum inside an i32, so the fold is libref's and only the count of folds
 * changes. Nothing else implements this op band on RDNA2 -- libgeneric has no gemm_nt_q row -- so a
 * container stored this way has no fallback. */
static const RadConstraint cGemmIq8r128[] = {
    C_IN("dtype", "i8a8h"),
    C_EQ("group", 128),
    C_DIV("K", 128),
    C_GE("M", 1), C_GE("N", 1),
};

/* gemm_nt_bias, the op a vision tower is made of: the same tile with the bias, the activation and
 * the residual in the store. Both activations the schema names are instantiated, and the bias
 * stream may be the checkpoint's bf16 or a converted container's f32, so nothing about the op is
 * left to the host. `K` is unconstrained: a K tail is staged as zeros. */
static const RadConstraint cGemmBiasBf16[] = {
    C_IN("dtype", "bf16"),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_IN("act", "none gelu gelu_tanh"),
};

/* The grouped bf16 GEMM over one unquantised weight table. Both arms serve the whole op -- the tile
 * arm above 16 sorted rows and the weight-streaming decode arm at or below it -- so the height is
 * not a constraint either. N and K are unconstrained: a column tile and a K pass both take a tail
 * as zeros. `a_order` is left unconstrained (both spellings are served, and an absent one is the
 * schema's "token", as in libref). `n_expert` is bounded because every block finds its run by
 * walking the offsets: 65536 experts is libr4d's ceiling for the same table, and a scan of that
 * length against a tile of K-long products is still under a percent. The quantised weight forms and
 * their `parts` stacking are moe_gemm_q's rows, which this one does not claim. */
static const RadConstraint cMoeGemmBf16[] = {
    C_IN("dtype", "bf16"),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65536), C_GE("top_k", 1),
};

/* moe_gemm_q at dtype i8a8h / i8a8: the routed experts at int8 codes both sides, one f32
 * activation scale a (row, `a_group` of K) and one bf16 weight scale a (row, 128 of K) per expert --
 * IQ8R's expert form, and the retrieval FFNs' one level. `group` is the fold: a 128-wide sub-sum of
 * int8 products is an exact integer, so libref's group sum is the VALU's and the row is bit-exact.
 * A finer activation group than the weight's is not a form the tree stores, so `a_group` is 128 or
 * 256 and the kernel reads the group's index of the activation's own grid.
 *
 * Nothing else about the geometry is claimed by a number: the classes may differ in N and K
 * (`N_odd`/`K_odd`), `parts` stacks a fused projection in the weight rows and the output columns, a
 * narrower class writes zeros after its own columns of each part, and N, K and the row counts need
 * divide nothing beyond the schema's own rule (N_q by `parts`). */
static const RadConstraint cMoeGemmQ8[] = {
    C_IN("dtype", "i8a8h i8a8"),
    C_EQ("group", 128),
    C_IN("a_group", "128 256"),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65536), C_GE("top_k", 1),
};

/* moe_gemm_q at an IQR computed trellis, the MoeQ block's `codes=u4 tcq=16 tcq_code=mad
 * tcq_rows=128 block=1x* scale=f32` gate_up. Its dtype word is `i8a8h`, the SAME string as the row
 * above, because that is what the block writes for both -- so this array does NOT separate them.
 * r2d_iqr_layout.cpp's hook does, through weight_refusal: a trellis expert selects five planes
 * (codes, trellis, trellis.mad, scale, scale.col) and `classify` answers RAD_E_DTYPE for the int8
 * row's two, while r2d_moe_gemm_q_i8 has no hook at all and is refused by the `!ki->layout` branch
 * of weight_refusal for those same five. Exactly one of the two survives every weight, so their
 * equal priority never decides anything.
 *
 * What the arrays can state is the entry point's geometric band: whole 128-K units, whole 16-row
 * tiles (the finest a trellis run can be), whole parts, at most 512 experts (the upper-bound launch
 * grid is a block an expert), `a_group` 128 or 256. `N % run` -- the run is the weight's, 16 to
 * 32768 rows by the layout's own form list, and 128 in every container in service -- cannot be
 * expressed as a constraint on N; r2d_rad_moe_gemm_iqr refuses it by RAD_E_SHAPE, at launch. */
static const RadConstraint cMoeGemmQ8Iqr[] = {
    C_IN("dtype", "i8a8h"),
    C_EQ("group", 128),
    C_IN("a_group", "128 256"),
    C_DIV("K", 128),
    C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};

/* moe_gemm_q at the w4nl codebook -- the MoeQ block's `table=w4nl group=64 scale=fp8_e4m3
 * scale2=f32` down projection, dtype `w4nl64a8i8h`. A word no int8 or trellis row claims, so this
 * array alone routes it. The codebook's group is 64 and is pinned by rad_moe_cb_check against the
 * encoding's own block rather than read from a knob; the op's `group` is the int8 forms' and states
 * 128, so the entry point accepts either spelling and the device re-checks the joined scale's block.
 * `a_group` may be 64 as well: the block states the down's input group as `w.eff.group` (the
 * codebook's 64) when a codebook at E4M3 scales is the projection -- fmt 7/12 -- and as
 * RAD_SCALE_GROUP otherwise, so both reach this row. */
static const RadConstraint cMoeGemmQW4Nl[] = {
    C_IN("dtype", "w4nl64a8i8h"),
    C_IN("a_group", "64 128 256"),
    C_DIV("K", 64),
    C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 65536), C_GE("top_k", 1),
};

#if defined(R2D_HAVE_GGML)
static const RadConstraint cMoeGemmGgml256[] = {
    C_IN("dtype", "bf16"),
    C_IN("type", "q5_K q6_K iq2_xxs iq1_s iq3_xxs"),
    C_IN("a_order", "token sorted"),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 256), C_DIV("K", 256),
    C_GE("n_expert", 1), C_LE("n_expert", 65536), C_GE("top_k", 1),
};
static const RadConstraint cMoeGemmGgml32[] = {
    C_IN("dtype", "bf16"),
    C_IN("type", "q8_0 iq4_nl"),
    C_IN("a_order", "token sorted"),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 32), C_DIV("K", 32),
    C_GE("n_expert", 1), C_LE("n_expert", 65536), C_GE("top_k", 1),
};
#endif

/* Paged attention over a bf16 cache, one row a head width: the lanes split the head into
 * head_dim / 32 elements each, so 64, 128 and 256 are the three the kernel is instantiated for and
 * a card is never handed a height it would have to refuse at launch. */
#define R2D_ATTN_CONS(HD)                                                                        \
    static const RadConstraint cAttnPaged##HD[] = {                                              \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"), C_EQ("head_dim", HD),                  \
        C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),               \
    }
R2D_ATTN_CONS(64);
R2D_ATTN_CONS(128);
R2D_ATTN_CONS(256);
#undef R2D_ATTN_CONS

/* The same op over the int8 cache (--kv-cache-dtype i8): K and V as int8 codes with one f16 scale
 * each, the pair in the last four bytes of a key's row (abi/rad_builder.h). One row for the three
 * widths the kernel is instantiated for, because the cache's element size is the op's `kv_dtype`
 * and not the head's. */
static const RadConstraint cAttnPagedI8[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"), C_IN("head_dim", "64 128 256"),
    C_GE("gqa", 1), C_GE("block_size", 1), C_GE("q_len", 1), C_GE("window", 0),
};

/* Dense attention, query-tiled: one thread a query row and the head in its registers, so the
 * lanes of a wave walk the same key at once and a key row is one broadcast load instead of 32
 * reads. Only the non-causal geometry claims it -- that is the shape whose lanes share a key range
 * (a vision tower's), and a causal one keeps the wave-a-row kernel below, whose bounds are uniform.
 * Everything else about the op (any gqa, pitched operands, ragged cu_seqlens) is the same
 * predicate the row below states.
 *
 * Two widths, each claimed by its own row: 64, and 72 for Qwen3.5-9B's vision tower. 72 is the
 * width the wave-a-row kernel cannot take -- it divides the head by the wave, so a lane holds
 * head_dim / 32 elements and the width has to be a multiple of 32 -- while this shape divides the
 * *rows* by the wave and keeps the head whole in a thread, so a width that is not a multiple of 32
 * is another width and not a case to pad. That is why the 72 row is here rather than beside the
 * three below. */
static const RadConstraint cAttnDenseQ64[] = {
    C_IN("dtype", "bf16"), C_EQ("head_dim", 64), C_GE("gqa", 1), C_EQ("causal", 0),
};
static const RadConstraint cAttnDenseQ72[] = {
    C_IN("dtype", "bf16"), C_EQ("head_dim", 72), C_GE("gqa", 1), C_EQ("causal", 0),
};

/* Dense attention: the same three head widths, the query and the cache at the op's one `dtype`.
 * No row of this op constrains M: a recorded geometry may carry it as the declared range, and a
 * constraint on a parameter the geometry does not resolve as a value does not hold. */
#define R2D_DENSE_CONS(HD)                                                                       \
    static const RadConstraint cAttnDense##HD[] = {                                              \
        C_IN("dtype", "bf16"), C_EQ("head_dim", HD), C_GE("gqa", 1),                             \
    }
R2D_DENSE_CONS(64);
R2D_DENSE_CONS(128);
R2D_DENSE_CONS(256);
#undef R2D_DENSE_CONS

/* Unlimited-OCR's SAM tower attention: the windowed 14x14 blocks and the whole-grid ones, both
 * at the tower's 12 x 64 heads. The means the kernel indexes by are all that is claimed here --
 * a grid any size, a window (or 0 for one tile over the segment) any width, a segment count from
 * `cu_seqlens`, operands at their own row pitch (the tower's q/k/v are the three column slices of
 * one fused projection) and a rel_pos table of any row count, resampled along dim 0 on read when
 * a geometry's tile needs another length (the 127-row global tables at a 40 grid are 79). The
 * width is a template constant and only 64 is instantiated, so another head is left to whatever
 * serves it rather than read past the registers. */
static const RadConstraint cSamAttn[] = {
    C_IN("dtype", "bf16"), C_EQ("head_dim", 64), C_GE("n_head", 1), C_GE("grid_h", 1),
    C_GE("grid_w", 1), C_GE("window", 0),
};

/* moe_scatter, the stable counting sort of the routing slots. What it claims is the slice the LDS
 * histograms and cursors serve, n_expert <= 512, and any token count and routing width: T =
 * M * top_k picks the arm inside the launch (one workgroup up to 2048 slots, three tiled launches
 * above), so no band here turns on a product the constraint language cannot state. The token count
 * is bounded only by the i32 slot indices the op is defined on. */
static const RadConstraint cMoeScatter[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};

/* The router fused with its top-k and the sort: the router's GEMM, the shared arm's one-column gate
 * when its weight and output are handed, then the selection and the sort. The bounds are what the
 * kernel is built for, not a taste:
 *   - M <= 64, the four 16-row groups the launch sizes its accumulators from; above it the
 *     architecture issues the router's gemm_nt and router_topk_scatter separately, which is also
 *     how a prefill chunk past the sort's single workgroup gets its own three-pass sort.
 *   - top_k <= 32, one winner parked on each lane of a wave, and M * top_k <= 2048 slots, which the
 *     entry point refuses above: every slot is ranked in one workgroup, since a selection's slots
 *     cannot be tiled apart from the selection that produced them. Together with the bounds above
 *     the product cannot exceed it.
 *   - n_expert <= 512: a lane holds ceil(n_expert / 32) logits in registers and the sort keeps
 *     n_expert + 1 counters in LDS (r2d_moe_sort.h), the same ceiling the row above states.
 * K, `n_local`, `expert_base` and `protect` are open: a K tail is staged as zeros, the slice is a
 * count below the router's own, and a list of up to eight protected experts sorts last. */
static const RadConstraint cRouterGemmTopkScatter[] = {
    C_IN("dtype", "bf16"),
    C_GE("M", 1), C_LE("M", 64), C_GE("K", 1),
    C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
};

/* The gated delta net's chunked prefill, at the geometry Qwen3.5's linear layers declare. */
static const RadConstraint cGdnKkt[]  = { C_EQ("head_k", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnScan[] = { C_EQ("head_k", 128), C_EQ("head_v", 128),
                                          C_EQ("chunk", 64) };

/* The lm head. `n_embd` is bounded by the width of the activation row a block stages in LDS; the
 * `anchor` state form is a second contract with its own replay layout, which libref declines too
 * and this library leaves to the row that serves it. */
static const RadConstraint cLogitsBf16[] = { C_IN("dtype", "bf16"), C_LE("n_embd", 2048),
                                             C_GE("n_vocab", 1) };
/* The same op over the int8 head an IQ8R container stores for `output.weight`: int8 codes with a
 * bf16 scale per (row, 128 of K), read in the row-tail arrangement r2d_layout_i8.cpp asks for
 * rather than widened to bf16. The 128 is the scale block a stored int8 head is quantised at, and
 * 16384 is the activation stage ceiling (kMaxK in r2d_logits_i8.hip). What the constraint pair
 * cannot say -- that the head is int8 and not bf16 -- the layout hook answers at selection: a bf16
 * head is refused with RAD_E_DTYPE (so n_embd <= 2048 keeps r2d_logits_gemm_bf16 and wider bf16
 * heads fall to libgeneric), while an int8 head at any multiple of 128 (including 2048-wide models
 * like Qwen4-35B-A3B) is served here. */
static const RadConstraint cLogitsI8[] = { C_IN("dtype", "bf16"), C_GE("n_embd", 128),
                                           C_LE("n_embd", 16384), C_DIV("n_embd", 128),
                                           C_GE("n_vocab", 1) };
static const RadConstraint cGdnRecurrent[] = { C_EQ("head_k", 128), C_EQ("head_v", 128),
                                               C_IN("state_form", "per_candidate") };
/* The same step under `anchor`. No `q_len` here: a head's factor block holds sixteen records, so
 * a step or an accepted prefix deeper than that is refused at launch, where the sequence count is
 * known -- a constraint on the parameter would refuse the whole band, since this op's declaration
 * does not carry it. */
static const RadConstraint cGdnRecurrentAnchor[] = { C_EQ("head_k", 128), C_EQ("head_v", 128),
                                                     C_IN("state_form", "anchor") };

/* The routed mixture of experts' gather, at the dtype the op's operands are declared at. `top_k`
 * is the ceiling the LDS slot table is sized for -- the kernel rebuilds a chunk of the inverse
 * permutation per block, so a token's slots have to fit -- and M and n are unbounded. */
static const RadConstraint cMoeGather[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_LE("top_k", 64),
};

/* ================================================================== the rotated int8 producers
 *
 * IQ8R's activation: one f32 scale per 256 columns, each 128-wide half rotated on its own, for a
 * weight stored at i8a8h whose scale carries the factor of 128 the rotation costs. `n` is whole
 * 256s because a rotation block may not straddle the end of a row: a half butterfly over padding
 * mixes real values with nothing, and no rotated weight block matches it. Everything else the ops
 * take (the gain at bf16 or f32, an optional residual, an optional bf16 plane) is read off the
 * operands, so nothing about them is left to the geometry. */
static const RadConstraint cHadQuantI8g[] = {
    C_EQ("group", 256), C_DIV("n", 256), C_IN("dtype", "bf16"),
};

/* The same pass where a scale covers a SINGLE 128-wide rotation: a routed arm whose expert width a
 * rank's share does not tile in 256s, and a drafter's linears, both of which the architectures
 * declare at 128. One arm of the same kernel, so the rotation and the quantiser cannot drift
 * between the two bands. */
static const RadConstraint cHadQuantActI8g128[] = {
    C_EQ("group", 128), C_DIV("n", 128), C_IN("dtype", "bf16"),
};

/* The two gated forms compute the activation the geometry names. `situ` softcaps the gate and the
 * up half and is a different function, so it is not claimed here -- a model that asks for it gets
 * the unfused `situ_mul` and a quantiser, which is what the architecture declares next. The packed
 * form's product and the gate form's are also not interchangeable: see r2d_quant_had.hip. */
static const RadConstraint cGatedHadQuantI8g[] = {
    C_EQ("group", 256), C_DIV("n", 256), C_IN("dtype", "bf16"), C_IN("act", "silu sigmoid"),
};

/* The same two gated quantisers where a scale covers a SINGLE 128-wide rotation, which is the band a
 * model whose trunk is int8 at RAD_SCALE_GROUP declares -- Qwen4-35B's 512-wide experts and 256-wide
 * attention gates. One arm of the same kernel (`SUB` 1 instead of 2), so the rotation and the
 * quantiser cannot drift between the two bands. */
static const RadConstraint cGatedHadQuantI8g128[] = {
    C_EQ("group", 128), C_DIV("n", 128), C_IN("dtype", "bf16"), C_IN("act", "silu sigmoid"),
};

/* The fused decode step -- the convolution, the recurrence and (for the `_had` op) the rotated
 * int8 codes -- at the geometry the model declares: head 128, conv width 4, and a step of at most
 * eight tokens a sequence, which is what the LDS window and the eight-token staging are built
 * for. `per_candidate` is the only state form it serves; see the unit's header for why `anchor` is
 * a second contract and not a flag.
 *
 * The `group` forms are two rows because the parameter is optional and a constraint can only hold
 * on a value: the wide one is IQ8R's paired scale and is refused unless `group` is 256, and the
 * narrow one is everything else -- a trunk whose codes are one scale a 128 columns declares the op
 * with no `group` at all, and an absent value matches no constraint. A declaration that names
 * another width reaches the narrow row's launch, which refuses it. */
static const RadConstraint cGdnConvRecurrent[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8),
    C_IN("state_form", "per_candidate"),
};
static const RadConstraint cGdnConvRecurrentWide[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8),
    /* The pair shares one scale, so an odd head count has no partner to arrive at. */
    C_DIV("n_head_v", 2),
    C_IN("state_form", "per_candidate"), C_IN("group", "256"),
};

/* The same two rows under `anchor`, the form a drafting deployment declares (rad_block_gdn_q.h):
 * one committed state replayed from the accepted prefix's records and the step's own records
 * written beside it, two state slots whatever the depth. Same geometry, same entry point, which
 * reads `state_form`; the form is a row of its own because a constraint can only hold on a value
 * and the two are different questions about the same operands. */
static const RadConstraint cGdnConvRecurrentAnchor[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8),
    C_IN("state_form", "anchor"),
};
static const RadConstraint cGdnConvRecurrentWideAnchor[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8),
    C_DIV("n_head_v", 2),
    C_IN("state_form", "anchor"), C_IN("group", "256"),
};

/* ================================================================== tunables */

/* The bf16 tile's arithmetic (r2d_tile64.h). 0, the untuned default: K stages folded as f16 pairs
 * by v_dot2_f32_f16, with each operand widened exactly and a tile that meets a value f16 cannot
 * hold rerun on the f32 chain; under 0.1% of outputs land one bf16 step from libref. 1: the f32
 * chain, libref's bytes bit for bit. Only the tiled arm (M > 16) reads it; the decode arm runs the
 * same kernel at either point. */
static const int64_t kImpl2[] = { 0, 1 };
static const RadTunable tTileImpl[] = {
    { "impl", kImpl2, NELEM(kImpl2), 0,
      "the tile's arithmetic: 0 = v_dot2_f32_f16 over exactly widened pairs, 1 = the f32 chain "
      "(libref's bytes)" },
};
static int r2d_impl_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    (void)p; (void)n_p;
    const long long impl = rad_param_geti(c, n_c, "impl", 0);
    return impl == 0 || impl == 1;
}

/* ================================================================== rows */

static const RadKernelInfo kKernels[] = {
    ROW_DEV("r2d_gemm_bf16", "gemm_nt", "gemm",
            "RDNA2 wave32 bf16 GEMM: weight-row streaming decode arm (M<=16) and an LDS tile "
            "above it (64x64, or 32x64 where M would leave most of 64 rows empty); the tile's "
            "impl axis: 0 = v_dot2_f32_f16 over exactly widened f16 pairs, 1 = f32 MACs in "
            "ascending k",
            "dtype=bf16, any M, N, K",
            "bf16 a, b -> bf16 y; impl 1 and the decode arm's f32 chain are libref's arithmetic, "
            "impl 0 folds each k pair with one rounding (under 0.1% of outputs one bf16 step off)",
            R2D_PRIO, cGemmBf16, tTileImpl, NELEM(tTileImpl), r2d_impl_tune_valid, nullptr, nullptr,
            /* launch, scratch, layout, relayout, opd_shape */
            r2d_rad_gemm_bf16, nullptr, nullptr, nullptr, r2d_shape_gemm_bf16),

    ROW_DEV_NOTUNE("r2d_gemm_i8a8h", "gemm_nt_q", "gemm",
                   "RDNA2 wave32 w8a8 trunk GEMM at IQ8R's group: int8 codes both sides, "
                   "v_dot4_i32_i8 sub-sums per 256 of K folded once with the two scales in libref's "
                   "order; a weight-row streaming decode arm to 16 rows and the 64x64 tile above",
                   "dtype=i8a8h, group=256, K a multiple of 256, any M and N",
                   "i8 a and i8 b codes, f32 a_scale per (row, 256 of K), bf16 b_scale per (row, "
                   "256 of K) -> bf16 y; libref's bytes in both arms",
                   R2D_PRIO, cGemmIq8r,
                   r2d_rad_gemm_i8a8h, nullptr, r2d_rad_layout_iq8r, r2d_rad_relayout_iq8r,
                   r2d_shape_gemm_i8a8h, nullptr),

    ROW_DEV_NOTUNE("r2d_gemm_i8a8h_g128", "gemm_nt_q", "gemm",
                   "RDNA2 wave32 w8a8 retrieval GEMM at group 128: int8 codes both sides, one "
                   "v_dot4_i32_i8 sub-sum per 128 of K folded once with the activation's f32 and "
                   "the weight's bf16 scale; the same two arms as the IQ8R row",
                   "dtype=i8a8h, group=128, K a multiple of 128, any M and N",
                   "i8 a and i8 b codes, f32 a_scale per (row, 128 of K), bf16 b_scale per (row, "
                   "128 of K) -> bf16 y; libref's bytes in both arms",
                   R2D_PRIO, cGemmIq8r128,
                   r2d_rad_gemm_i8a8h_g128, nullptr, nullptr, nullptr,
                   r2d_shape_gemm_i8a8h, nullptr),

    ROW_DEV("r2d_gemm_bias_bf16", "gemm_nt_bias", "gemm",
            "RDNA2 wave32 biased bf16 GEMM: the tile of r2d_tile64.h, with the bias, the "
            "activation (exact or tanh GELU) and the residual in the store, each step rounded as "
            "a separate tensor would be; the tile's impl axis as on r2d_gemm_bf16",
            "dtype=bf16, act none/gelu/gelu_tanh, bf16 or f32 bias, any M, N, K; `res` may "
            "be the output itself",
            "bf16 a, b, res and y, bf16 or f32 bias -> bf16 y",
            R2D_PRIO, cGemmBiasBf16, tTileImpl, NELEM(tTileImpl), r2d_impl_tune_valid, nullptr,
            nullptr,
            r2d_rad_gemm_nt_bias, nullptr, nullptr, nullptr, r2d_shape_gemm_nt_bias),

    ROW_DEV_NOTUNE("r2d_moe_gemm_bf16", "moe_gemm", "moe",
                   "RDNA2 wave32 grouped bf16 GEMM over an expert-sorted order: one run of one "
                   "expert's rows a block, weight-row streaming decode arm (16 rows) and the 64x64 "
                   "tile of r2d_tile64.h above it, f32 MACs in ascending k",
                   "dtype=bf16, any M, N, K, n_expert and top_k, a_order token or sorted",
                   "bf16 a and one bf16 [N, K] plane per expert, i32 sorted_tok and "
                   "expert_offset -> bf16 y",
                   R2D_PRIO, cMoeGemmBf16,
                   r2d_rad_moe_gemm_bf16),

    ROW_DEV_NOTUNE("r2d_moe_gemm_q_i8", "moe_gemm_q", "moe",
                   "RDNA2 wave32 grouped int8 GEMM over an expert-sorted order: one segment of "
                   "one expert's run a block against 32 output columns, a lane group a column with "
                   "eight lanes splitting a group's 128 codes, the group's exact int32 sub-sum "
                   "folded once with the activation's f32 scale and the weight's bf16 one",
                   "dtype=i8a8h or i8a8, group=128, a_group 128 or 256, any M, N, K, n_expert, "
                   "top_k and parts, a_order token or sorted",
                   "i8 a codes with an f32 scale per (row, a_group of K), two parity tables of i8 "
                   "expert planes with a bf16 scale per (row, 128 of K), i32 sorted_tok and "
                   "expert_offset -> bf16 y; libref's bytes at every geometry",
                   R2D_PRIO, cMoeGemmQ8,
                   r2d_rad_moe_gemm_q_i8, nullptr, nullptr, nullptr, r2d_shape_moe_gemm_q_i8),

    /* The trellis. Same op and same dtype word as the row above, a different weight: `layout` is
     * what tells them apart (cMoeGemmQ8Iqr). `opd_shape` is null -- this form ships no shape hook,
     * and the ABI reads null as "a tool that needs a buffer for this operand skips it by name",
     * which is what rad-kbench does. Writing one is the first follow-up, not a condition of the row
     * running: the engine builds its operands from the declaration, not from a shape hook. */
    ROW_DEV_NOTUNE("r2d_moe_gemm_q_iqr", "moe_gemm_q", "moe",
                   "RDNA2 wave32 grouped int8 GEMM over an IQR computed-trellis weight: one "
                   "segment of one expert's run a block against 32 output columns, a lane group a "
                   "column with eight lanes splitting a group's 128 codes, each lane extracting "
                   "its own row's sixteen states from four 64B lane segments of a 16-row x 128-K "
                   "unit (the trellis is tail-biting over the weight's run), the group's exact "
                   "int32 sub-sum folded once with the block's f32 factor times the activation's "
                   "scale and the row's own f32 one at the store",
                   "dtype=i8a8h, group=128, a_group 128 or 256, K a multiple of 128, N a multiple "
                   "of 16 and of the weight's trellis run (128 in every container in service), "
                   "N_q a multiple of 16 and of parts, n_expert <= 512, a_order token or sorted",
                   "i8 a codes with an f32 scale per (row, a_group of K), two parity tables of IQR "
                   "trellis units (codes, trellis, trellis.mad) with one f32 scale a row times one "
                   "f32 a 128-K block, i32 sorted_tok and expert_offset -> bf16 y",
                   R2D_PRIO, cMoeGemmQ8Iqr,
                   r2d_rad_moe_gemm_iqr, nullptr,
                   r2d_rad_layout_moe_iqr, r2d_rad_relayout_moe_iqr,
                   nullptr, r2d_rad_unrelayout_moe_iqr),

    /* The codebook. Its own dtype string, so no hook is needed to route it; the hook is still what
     * checks the container's table at load and what sizes the joined blob. */
    ROW_DEV_NOTUNE("r2d_moe_gemm_q_w4nl", "moe_gemm_q", "moe",
                   "RDNA2 wave32 grouped GEMM over the w4nl codebook read as the nearest of one "
                   "int8 level set (6 17 29 42 58 74 95 116 x 0.18965), four codes a "
                   "v_dot4_i32_i8 against the rotated int8 activation, each 64-code group closed "
                   "with its own E4M3 scale times the weight's second-level f32 applied exactly "
                   "once",
                   "dtype=w4nl64a8i8h, K a multiple of 64, N a multiple of 16, N_q a multiple of "
                   "16 and of parts, a_group 64, 128 or 256, a_order token or sorted",
                   "i8 a codes with an f32 scale per (row, a_group of K), two parity tables of the "
                   "joined planes (u4 codes + a 16-entry f32 table; an E4M3 scale per (row, 64) + "
                   "the f32 scale.1) -> bf16 y; the level set is not bit-exact against the "
                   "container's own table (rel L2 2.6e-3 measured on gfx1031), every index is",
                   R2D_PRIO, cMoeGemmQW4Nl,
                   r2d_rad_moe_gemm_w4nl64i8, nullptr,
                   r2d_rad_layout_moe_w4nl, r2d_rad_relayout_moe_w4nl,
                   nullptr, r2d_rad_unrelayout_moe_w4nl),

#if defined(R2D_HAVE_GGML)
    ROW_DEV_NOTUNE("r2d_moe_gemm_ggml_qk256", "moe_gemm_ggml", "moe",
                   "RDNA2 wave32 grouped expert GEMM over llama.cpp 256-value GGUF super-blocks "
                   "(iq1_s, iq2_xxs, iq3_xxs, q5_K, q6_K) and the f32 logical form: one segment "
                   "of an expert's run a block against 32 output columns, 8 lanes per column "
                   "decoding the 8 units of each super-block against LDS-staged bf16 activations",
                   "dtype=bf16, type in q5_K/q6_K/iq2_xxs/iq1_s/iq3_xxs, K a multiple of 256, "
                   "any M, N, n_expert <= 65536, top_k, a_order token or sorted",
                   "bf16 a, native GGUF-block (or f32 logical) expert table w, i32 sorted_tok and "
                   "expert_offset -> bf16 y; dequantised to f32 per llama.cpp, f32 accumulate",
                   R2D_PRIO, cMoeGemmGgml256,
                   r2d_rad_moe_gemm_ggml, nullptr,
                   r2d_rad_layout_ggml, r2d_rad_relayout_ggml,
                   r2d_shape_moe_gemm_ggml, r2d_rad_unrelayout_ggml),

    ROW_DEV_NOTUNE("r2d_moe_gemm_ggml_qk32", "moe_gemm_ggml", "moe",
                   "RDNA2 wave32 grouped expert GEMM over llama.cpp 32-value GGUF blocks "
                   "(q8_0, iq4_nl) and the f32 logical form",
                   "dtype=bf16, type in q8_0/iq4_nl, K a multiple of 32, any M, N, "
                   "n_expert <= 65536, top_k, a_order token or sorted",
                   "bf16 a, native GGUF-block (or f32 logical) expert table w, i32 sorted_tok and "
                   "expert_offset -> bf16 y; dequantised to f32 per llama.cpp, f32 accumulate",
                   R2D_PRIO, cMoeGemmGgml32,
                   r2d_rad_moe_gemm_ggml, nullptr,
                   r2d_rad_layout_ggml, r2d_rad_relayout_ggml,
                   r2d_shape_moe_gemm_ggml, r2d_rad_unrelayout_ggml),
#endif

    ROW_DEV_NOTUNE("r2d_attn_paged_h64", "attn_paged", "attn",
                   "RDNA2 wave32 paged attention, head 64: one wave a (row, head), online softmax, "
                   "each KV byte read once",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim=64, any gqa/block_size/q_len",
                   "bf16 q, bf16 paged kv, i32 block table and seqused -> bf16 out",
                   R2D_PRIO, cAttnPaged64,
                   r2d_rad_attn_paged, nullptr, nullptr, nullptr, r2d_shape_attn_paged),

    ROW_DEV_NOTUNE("r2d_attn_paged_h128", "attn_paged", "attn",
                   "RDNA2 wave32 paged attention, head 128",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim=128, any gqa/block_size/q_len",
                   "bf16 q, bf16 paged kv, i32 block table and seqused -> bf16 out",
                   R2D_PRIO, cAttnPaged128,
                   r2d_rad_attn_paged, nullptr, nullptr, nullptr, r2d_shape_attn_paged),

    ROW_DEV_NOTUNE("r2d_attn_paged_h256", "attn_paged", "attn",
                   "RDNA2 wave32 paged attention, head 256 (Gemma 4's sliding width, Qwen3.5's)",
                   "q_dtype=bf16, kv_dtype=bf16, head_dim=256, any gqa/block_size/q_len",
                   "bf16 q, bf16 paged kv, i32 block table and seqused -> bf16 out",
                   R2D_PRIO, cAttnPaged256,
                   r2d_rad_attn_paged, nullptr, nullptr, nullptr, r2d_shape_attn_paged),

    ROW_DEV_NOTUNE("r2d_attn_paged_i8", "attn_paged", "attn",
                   "RDNA2 wave32 paged attention over the int8 cache: the same one-pass online "
                   "softmax, each key's codes widened by the K scale stored in its row and each "
                   "value's by the V one",
                   "q_dtype=bf16, kv_dtype=i8, head_dim 64, 128 or 256, any gqa/block_size/q_len",
                   "bf16 q, i8 paged kv (2 * head_dim codes then two f16 scales a key row), i32 "
                   "block table and seqused -> bf16 out",
                   R2D_PRIO, cAttnPagedI8,
                   r2d_rad_attn_paged_i8, nullptr, nullptr, nullptr, r2d_shape_attn_paged_i8),

    ROW_DEV_NOTUNE("r2d_attn_dense_q64", "attn_dense", "attn",
                   "RDNA2 wave32 query-tiled dense attention, head 64, non-causal: a thread a "
                   "query row with q and the accumulator in registers, so a key row is one "
                   "broadcast load for the wave's 32 rows",
                   "dtype=bf16, head_dim=64, causal=0, any gqa and ragged lengths; window, "
                   "window_right and block as per-row bounds",
                   "bf16 q, k, v, i32 cu_seqlens -> bf16 out",
                   R2D_PRIO + 10, cAttnDenseQ64,
                   r2d_rad_attn_dense_q),

    ROW_DEV_NOTUNE("r2d_attn_dense_q72", "attn_dense", "attn",
                   "RDNA2 wave32 query-tiled dense attention, head 72, non-causal: the width a "
                   "lane split cannot serve (72 is not a multiple of the wave) held whole in a "
                   "thread a query row, nine 16-byte reads a key row broadcast to the wave's 32 "
                   "rows, no padding and no cross-lane reduction",
                   "dtype=bf16, head_dim=72, causal=0, any gqa and any M (a tower's patch count) "
                   "with ragged lengths; window, window_right and block as per-row bounds",
                   "bf16 q, k, v, i32 cu_seqlens -> bf16 out",
                   R2D_PRIO + 10, cAttnDenseQ72,
                   r2d_rad_attn_dense_q),

    ROW_DEV_NOTUNE("r2d_attn_dense_h64", "attn_dense", "attn",
                   "RDNA2 wave32 dense varlen attention, head 64: one wave a (row, head), causal, "
                   "window, block and ragged cu_seqlens as bounds",
                   "dtype=bf16, head_dim=64, any gqa/lengths",
                   "bf16 q, k, v, i32 cu_seqlens -> bf16 out",
                   R2D_PRIO, cAttnDense64,
                   r2d_rad_attn_dense),

    ROW_DEV_NOTUNE("r2d_attn_dense_h128", "attn_dense", "attn",
                   "RDNA2 wave32 dense varlen attention, head 128",
                   "dtype=bf16, head_dim=128, any gqa/lengths",
                   "bf16 q, k, v, i32 cu_seqlens -> bf16 out",
                   R2D_PRIO, cAttnDense128,
                   r2d_rad_attn_dense),

    ROW_DEV_NOTUNE("r2d_attn_dense_h256", "attn_dense", "attn",
                   "RDNA2 wave32 dense varlen attention, head 256",
                   "dtype=bf16, head_dim=256, any gqa/lengths",
                   "bf16 q, k, v, i32 cu_seqlens -> bf16 out",
                   R2D_PRIO, cAttnDense256,
                   r2d_rad_attn_dense),

    ROW_DEV_NOTUNE("r2d_sam_attn_bf16", "sam_attn", "attn",
                   "RDNA2 wave32 SAM tower attention, head 64: one block a (segment, head, tile, "
                   "row chunk) so a key row is one address for the whole wave, one thread a query "
                   "row with q and its f32 accumulator in registers, the keys walked in chords of "
                   "eight columns so a column's relative-position dot serves the whole tile",
                   "dtype=bf16, head_dim=64, any grid_h/grid_w, any window (0 is one tile over "
                   "the segment), any segment count via cu_seqlens, q/k/v/out at their own row "
                   "pitch, rel_pos tables of any row count >= 1 (one that is not 2*tile-1 rows is "
                   "linear-resampled on read, get_rel_pos)",
                   "bf16 q, k, v and rel_pos_h/rel_pos_w, i32 cu_seqlens -> bf16 out; the two "
                   "table terms added to scale*q.k in libref's order, one-pass online softmax in "
                   "f32 with exp2, one bf16 rounding at the store",
                   R2D_PRIO, cSamAttn,
                   r2d_rad_sam_attn, nullptr, nullptr, nullptr, r2d_shape_sam_attn),

    ROW_DEV_NOTUNE("r2d_gdn_kkt_solve_k128_c64", "gdn_kkt_solve", "gdn",
                   "RDNA2 wave32 gdn chunk preamble: blocked 16 -> 32 -> 64 f32 inverse, "
                   "varlen via cu",
                   "head_k 128, chunk 64, any value-head ratio",
                   "bf16 k, f32 beta and gate -> bf16 A",
                   R2D_PRIO, cGdnKkt,
                   r2d_rad_gdn_kkt_solve),

    ROW_DEV_NOTUNE("r2d_gdn_chunk_scan_k128_v128_c64", "gdn_chunk_scan", "gdn",
                   "RDNA2 wave32 gated delta net chunked scan, the state in registers (f32 or f16 "
                   "cache)",
                   "head_k 128, head_v 128, chunk 64, varlen via cu, optional h0/ht/state_idx",
                   "bf16 q/k/v/o and A, f32 gate and beta -> bf16 o, optional state",
                   R2D_PRIO, cGdnScan,
                   r2d_rad_gdn_chunk_scan),

    ROW_DEV_NOTUNE("r2d_gdn_recurrent_update_k128_v128_bf16", "gdn_recurrent_update", "gdn",
                   "RDNA2 wave32 gdn decode recurrence: the 128x128 state in registers, the gated "
                   "RMS norm folded in, per_candidate slots",
                   "head_k 128, head_v 128, state_form per_candidate, f32 or f16 state, any "
                   "q_len and head ratio",
                   "bf16 q/k/v/o and z, f32 a/b/A_log/dt_bias/norm_w -> bf16 o, in-place state",
                   R2D_PRIO, cGdnRecurrent,
                   r2d_rad_gdn_recurrent_update),

    /* The same step under `anchor`, the form a deployment that drafts declares
     * (rad_block_gdn_q.h): one committed state, replayed from the accepted prefix's records, with
     * this step's own records written beside it (abi/rad_gdn_anchor.h). Same entry point, which
     * reads `state_form`; the form is a row of its own because a constraint holds on a value and
     * the two are different questions about the same operands. */
    ROW_DEV_NOTUNE("r2d_gdn_recurrent_update_k128_v128_bf16_anchor", "gdn_recurrent_update", "gdn",
                   "the step above under the anchor state form: the accepted prefix's records "
                   "replayed onto the committed state, then this step's tokens, whose own factors "
                   "are written beside it",
                   "head_k 128, head_v 128, state_form anchor, f32 or f16 state; any head ratio, and a "
                   "step or an accepted prefix up to the sixteen records a block holds",
                   "bf16 q/k/v/o and z, f32 a/b/A_log/dt_bias/norm_w -> bf16 o, in-place state, "
                   "with a six-column state_idx (three anchor slots then three factor blocks) and "
                   "a state slot per column",
                   R2D_PRIO, cGdnRecurrentAnchor,
                   r2d_rad_gdn_recurrent_update),

    /* The same step with the convolution fused in front of it: q, k and v are never written, and
     * the workgroup convolves its own three quarters of a fused projection row into LDS. The
     * conv state's rolling window is gdn_conv_update's. */
    ROW_DEV_NOTUNE("r2d_gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update",
                   "gdn",
                   "RDNA2 wave32 gdn decode fold: the depthwise causal convolution of a key head's "
                   "q and k and a value head's v into LDS, then the 128x128-state recurrence and "
                   "the gated RMS norm, per_candidate slots",
                   "head_k 128, head_v 128, conv_width 4, q_len 1..8, state_form per_candidate, "
                   "f32 or f16 state; bf16 or f32 conv weight, any head ratio",
                   "bf16 x/conv_state/a/b/z/o, bf16 or f32 conv_w and conv_b, f32 "
                   "A_log/dt_bias/norm_w -> bf16 o, in-place conv and recurrent state",
                   R2D_PRIO, cGdnConvRecurrent,
                   r2d_rad_gdn_conv_recurrent_update, r2d_rad_gdn_conv_recurrent_scratch),

    /* The same fold under `anchor`: what a deployment that drafts issues, since a draft makes the
     * arch declare the form. The target a verifying step leaves is one committed state plus a
     * record block of its rows' rank-1 factors, and the next step replays the accepted prefix onto
     * the state before its own tokens (abi/rad_gdn_anchor.h). */
    ROW_DEV_NOTUNE("r2d_gdn_conv_recurrent_update_k128_v128_bf16_anchor",
                   "gdn_conv_recurrent_update", "gdn",
                   "the fold above under the anchor state form: the accepted prefix's records "
                   "replayed onto the committed state, then this step's tokens, whose own factors "
                   "are written beside it",
                   "head_k 128, head_v 128, conv_width 4, q_len 1..8, state_form anchor, f32 or f16 "
                   "state; bf16 or f32 conv weight, any head ratio",
                   "as the fold above, with a six-column state_idx (three anchor slots then three "
                   "factor blocks) and a state slot per column",
                   R2D_PRIO, cGdnConvRecurrentAnchor,
                   r2d_rad_gdn_conv_recurrent_update, r2d_rad_gdn_conv_recurrent_scratch),

    /* And the rotated int8 epilogue over that o: had_quant_act_i8g's codes, one scale a
     * (token, value head) at `group` 128, one a pair of heads at 256. The pair's amax spans two
     * workgroups, so this form is the one that keeps counters between launches. */
    ROW_DEV_NOTUNE("r2d_gdn_conv_recurrent_update_had_k128_v128_g256",
                   "gdn_conv_recurrent_update_had", "gdn",
                   "the fold above with had_quant_act_i8g's pass in its epilogue at IQ8R's "
                   "group 256: one scale over two value heads, each rotated on its own 128, from "
                   "the stored bf16 o",
                   "head_k 128, head_v 128, conv_width 4, q_len 1..8, group 256, state_form "
                   "per_candidate; the codes are had_quant_act_i8g's over o",
                   "as the fold, plus i8 o_q [tokens, n_head_v * head_v] and f32 o_scale "
                   "[tokens, n_head_v / 2]",
                   R2D_PRIO + 10, cGdnConvRecurrentWide,
                   r2d_rad_gdn_conv_recurrent_update_had, r2d_rad_gdn_conv_recurrent_scratch,
                   nullptr, nullptr, r2d_shape_gdn_conv_recurrent_had, nullptr,
                   r2d_fuse_gdn_conv_recurrent_update_had),

    /* IQ8R's epilogue over the anchor form: the row above at the width the 9B's rotated trunk
     * declares, which is the one this card serves a drafter with. */
    ROW_DEV_NOTUNE("r2d_gdn_conv_recurrent_update_had_k128_v128_g256_anchor",
                   "gdn_conv_recurrent_update_had", "gdn",
                   "the anchor fold above with had_quant_act_i8g's pass in its epilogue at IQ8R's "
                   "group 256: one scale over two value heads, each rotated on its own 128",
                   "head_k 128, head_v 128, conv_width 4, q_len 1..8, group 256, state_form "
                   "anchor; the codes are had_quant_act_i8g's over o",
                   "as the anchor fold, plus i8 o_q [tokens, n_head_v * head_v] and f32 o_scale "
                   "[tokens, n_head_v / 2]",
                   R2D_PRIO + 10, cGdnConvRecurrentWideAnchor,
                   r2d_rad_gdn_conv_recurrent_update_had, r2d_rad_gdn_conv_recurrent_scratch,
                   nullptr, nullptr, r2d_shape_gdn_conv_recurrent_had, nullptr,
                   r2d_fuse_gdn_conv_recurrent_update_had),

    /* The narrow form, and the one a trunk with no `group` parameter reaches: the scale is the
     * workgroup's own row, quantised in place, so nothing is kept between launches. */
    ROW_DEV_NOTUNE("r2d_gdn_conv_recurrent_update_had_k128_v128",
                   "gdn_conv_recurrent_update_had", "gdn",
                   "the fold above with had_quant_act_i8g's 128-wide rotation in its epilogue: one "
                   "scale a (token, value head) row, quantised where it was just written",
                   "head_k 128, head_v 128, conv_width 4, q_len 1..8, group absent or 128, "
                   "state_form per_candidate; the codes are had_quant_act_i8g's over o",
                   "as the fold, plus i8 o_q [tokens, n_head_v * head_v] and f32 o_scale "
                   "[tokens, n_head_v]",
                   R2D_PRIO, cGdnConvRecurrent,
                   r2d_rad_gdn_conv_recurrent_update_had, r2d_rad_gdn_conv_recurrent_scratch, nullptr, nullptr,
                   r2d_shape_gdn_conv_recurrent_had, nullptr,
                   r2d_fuse_gdn_conv_recurrent_update_had),

    ROW_DEV_NOTUNE("r2d_moe_scatter_i32", "moe_scatter", "moe",
                   "RDNA2 wave32 stable counting sort of the routing slots by expert: one "
                   "workgroup in LDS up to 2048 slots, three tiled launches above, and no atomic "
                   "deciding a slot's row",
                   "any M and top_k, n_expert <= 512, expert_base any non-negative slice, protect "
                   "up to eight local experts",
                   "i32 expert_ids -> i32 sorted_tok, expert_offset, expert_count",
                   R2D_PRIO, cMoeScatter,
                   r2d_rad_moe_scatter, r2d_rad_moe_scatter_scratch, nullptr, nullptr,
                   r2d_shape_moe_scatter),

    /* The router as one op. Its logits are the bits gemm_nt writes -- one lane a weight row,
     * ascending k, one rounding an add -- because everything downstream of them is a decision, and
     * its selection and sort are the same device code as the pair's: the sort is the row above's,
     * shared through r2d_moe_sort.h. Where it differs is the geometry the router itself wants: a
     * lane a weight row with the token rows in registers, and the shared arm's gate (one output
     * column) the other way round, a lane a token. */
    ROW_DEV_NOTUNE("r2d_router_gemm_topk_scatter_bf16", "router_gemm_topk_scatter", "moe",
                   "RDNA2 wave32 router as one op: the router's bf16 GEMM streaming the weight "
                   "once per lane over ascending k, the shared expert's one-column gate, then the "
                   "softmax top-k and the stable counting sort in one workgroup",
                   "dtype=bf16, M <= 64 (four 16-row groups), n_expert <= 512, top_k <= 32 and "
                   "M * top_k <= 2048, any K and slice; gate_b/gate together or not at all",
                   "bf16 a and router weight, optional bf16 gate weight -> bf16 logits, i32 "
                   "expert_ids, bf16 expert_w, i32 sorted_tok, expert_offset, expert_count, "
                   "optional bf16 gate; libref's logits bits and ids, its weights to an ulp",
                   R2D_PRIO, cRouterGemmTopkScatter,
                   r2d_rad_router_gemm_topk_scatter, nullptr, nullptr, nullptr,
                   r2d_shape_router_gemm_topk_scatter),

    ROW_DEV_NOTUNE("r2d_logits_gemm_bf16", "logits_gemm", "head",
                   "RDNA2 wave32 lm head: one wave a vocabulary row, the head's bytes read once, "
                   "f32 logits",
                   "dtype=bf16, n_embd <= 2048, any M and n_vocab",
                   "bf16 hout and head -> f32 logits",
                   R2D_PRIO, cLogitsBf16,
                   r2d_rad_logits_gemm),

    ROW_DEV_NOTUNE("r2d_moe_gather_bf16", "moe_gather", "moe",
                   "RDNA2 wave32 weighted scatter back to token order: a lane carries each output "
                   "element through the token's slots in ascending slot order, f32 with one bf16 "
                   "rounding at the store, no cross-lane reduction; the block rebuilds the slot "
                   "table from sorted_tok in LDS, so there is no scratch and no prepass",
                   "dtype=bf16, i32 sorted_tok a permutation of [0, M*top_k) with its tail -1 past "
                   "the live slots, top_k <= 64, any M and n, act none/sigmoid",
                   "bf16 y_expert, route weights, shared row and gate -> bf16 y, the shared arm's "
                   "scaled row rounded before the add as the unfused scale_rows + add rounds it; a "
                   "route plane kept at f32 is read at its own dtype",
                   R2D_PRIO, cMoeGather,
                   r2d_rad_moe_gather, nullptr, nullptr, nullptr, r2d_shape_moe_gather),
    /* The rotated int8 producers: the arm that writes the codes is the second pass of the norm
     * (pass one is the row's sum of squares) and, for the other three, the only pass -- one wave a
     * 256-column group, four values a lane, the rotation in registers and one dword of codes and
     * one f32 scale a lane group. `out_bf16` is the unrotated norm output or product when the
     * graph binds it, and nothing when it does not. */
    ROW_DEV_NOTUNE("r2d_rmsnorm_had_quant_i8g", "rmsnorm_had_quant_i8g", "quant",
                   "RDNA2 wave32 RMS norm, width-128 Hadamard and per-256 int8 quantiser in one "
                   "pass: one wave a row, the residual added and stored first (bf16-narrowed, as "
                   "the unfused add would be), pass two normalising, rotating and quantising",
                   "group=256, n a multiple of 256, dtype=bf16, an optional residual and an "
                   "optional unrotated bf16 norm output",
                   "bf16 x, a bf16 residual in and out, a bf16 or f32 gain -> int8 codes [M, n] "
                   "with an f32 scale per (row, 256 columns), an optional bf16 norm output",
                   R2D_PRIO, cHadQuantI8g,
                   r2d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
                   r2d_shape_rmsnorm_had_quant_i8g),

    ROW_DEV_NOTUNE("r2d_had_quant_act_i8g", "had_quant_act_i8g", "quant",
                   "RDNA2 wave32 width-128 Hadamard and per-256 int8 quantiser over an existing "
                   "bf16 row: one wave a 256-column group, no pass over the row and no barrier",
                   "group=256, n a multiple of 256, dtype=bf16",
                   "bf16 x -> int8 codes [M, n] with an f32 scale per (row, 256 columns)",
                   R2D_PRIO, cHadQuantI8g,
                   r2d_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
                   r2d_shape_had_quant_act_i8g),

    /* The per-(row, 128) band, and the one data/kernels.rkb's recorded cases of this op were taken
     * at: one 128-wide rotation per scale, so the group IS the rotation. */
    ROW_DEV_NOTUNE("r2d_had_quant_act_i8g_g128", "had_quant_act_i8g", "quant",
                   "RDNA2 wave32 width-128 Hadamard and the per-128 int8 quantiser over an "
                   "existing bf16 row: one wave a 128-column group",
                   "group=128, n a multiple of 128, dtype=bf16",
                   "bf16 x -> int8 codes [M, n] with an f32 scale per (row, 128 columns)",
                   R2D_PRIO, cHadQuantActI8g128,
                   r2d_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
                   r2d_shape_had_quant_act_i8g),

    ROW_DEV_NOTUNE("r2d_gated_had_quant_i8g", "gated_had_quant_i8g", "quant",
                   "RDNA2 wave32 silu- or sigmoid-gated product over a packed [M, 2n] plane, the "
                   "width-128 Hadamard and the per-256 int8 quantiser in one pass: the activation "
                   "stays in f32 and the product is narrowed once, as silu_mul does",
                   "group=256, n a multiple of 256, dtype=bf16, act silu or sigmoid, an optional "
                   "bf16 product",
                   "bf16 gate_up [M, 2n] -> int8 codes [M, n] with an f32 scale per (row, 256 "
                   "columns), an optional bf16 unrotated product",
                   R2D_PRIO, cGatedHadQuantI8g,
                   r2d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
                   r2d_shape_gated_had_quant_i8g),

    /* The same two passes at the 128-wide scale a quarter of these models declare (see the
     * constraints above): one rotation per scale, so the group IS the rotation. */
    ROW_DEV_NOTUNE("r2d_gated_had_quant_i8g_g128", "gated_had_quant_i8g", "quant",
                   "RDNA2 wave32 silu- or sigmoid-gated product over a packed [M, 2n] plane, the "
                   "width-128 Hadamard and the per-128 int8 quantiser in one pass: one scale a "
                   "rotation",
                   "group=128, n a multiple of 128, dtype=bf16, act silu or sigmoid, an optional "
                   "bf16 product",
                   "bf16 gate_up [M, 2n] -> int8 codes [M, n] with an f32 scale per (row, 128 "
                   "columns), an optional bf16 unrotated product",
                   R2D_PRIO, cGatedHadQuantI8g128,
                   r2d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
                   r2d_shape_gated_had_quant_i8g),

    /* A row here is a (token, head) pair: the gate is a column view of the [q|gate] projection at
     * twice the head's pitch and the attention output is the other operand, so the kernel reads two
     * pitches and writes one scale plane a head. */
    ROW_DEV_NOTUNE("r2d_gate_had_quant_i8g", "gate_had_quant_i8g", "quant",
                   "RDNA2 wave32 sigmoid(gate)*x with the gate on its own stride (a gated "
                   "attention's [q|gate] column view), the width-128 Hadamard and the per-256 int8 "
                   "quantiser in one pass: the activation is narrowed to bf16 before the multiply, "
                   "as the sigmoid buffer and `mul` of the unfused pair round it",
                   "group=256, n a multiple of 256, dtype=bf16, act silu or sigmoid, any pitch on "
                   "either operand",
                   "bf16 gate and bf16 x -> int8 codes [M, n] with an f32 scale per (row, 256 "
                   "columns), an optional bf16 product",
                   R2D_PRIO, cGatedHadQuantI8g,
                   r2d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr,
                   r2d_shape_gate_had_quant_i8g),

    ROW_DEV_NOTUNE("r2d_gate_had_quant_i8g_g128", "gate_had_quant_i8g", "quant",
                   "RDNA2 wave32 sigmoid(gate)*x with the gate on its own stride (a gated "
                   "attention's [q|gate] column view), the width-128 Hadamard and the per-128 int8 "
                   "quantiser in one pass: one scale a rotation",
                   "group=128, n a multiple of 128, dtype=bf16, act silu or sigmoid, any pitch on "
                   "either operand",
                   "bf16 gate and bf16 x -> int8 codes [M, n] with an f32 scale per (row, 128 "
                   "columns), an optional bf16 product",
                   R2D_PRIO, cGatedHadQuantI8g128,
                   r2d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr,
                   r2d_shape_gate_had_quant_i8g),

    ROW_DEV_NOTUNE("r2d_logits_gemm_i8", "logits_gemm", "head",
                   "RDNA2 wave32 lm head over an int8 head: one wave a vocabulary row streaming "
                   "its codes sixteen at a time, a bf16 scale per 128 columns applied to that "
                   "group's sum, the activation rows staged once a block in LDS, f32 logits",
                   "dtype=bf16, n_embd a multiple of 128 (128..16384), any M and n_vocab; the "
                   "head stored as i8 codes with a bf16 scale per (row, 128 of K) in each row's "
                   "tail",
                   "bf16 hout, i8 lm_head (r4d.i8lm.r128) -> f32 logits",
                   R2D_PRIO, cLogitsI8,
                   r2d_rad_logits_gemm_i8, nullptr, r2d_layout_i8_head, r2d_relayout_i8_head,
                   r2d_shape_logits_gemm, r2d_unrelayout_i8_head),
};

/* ================================================================== plugin exports */

static const RadKernelSchemaSubset& r2d_schemas() {
    static const RadKernelSchemaSubset s =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return s;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr2d",
    "0.1.0",
    "RDNA2 (gfx103x) wave32 kernel library",
    R2D_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
/* The hardware-neutral rows this library does not implement are libgeneric's. */
extern "C" int rad_plugin_uses_generic(void) { return 1; }

extern "C" int rad_kernel_schema_count(void) { return r2d_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const auto& s = r2d_schemas();
    return (i >= 0 && i < s.count) ? s.items[i] : nullptr;
}

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return (i >= 0 && i < NELEM(kKernels)) ? &kKernels[i] : nullptr;
}

/* Open iff KFD reports an RDNA2 card: gfx_target_version 100300..100306 is gfx1030..gfx1036. Every
 * other machine declines, which is how one installation carries a library per family: the loader
 * unloads this one and carries on with the rest. */
extern "C" int rad_plugin_open(void) {
    if (::access("/dev/kfd", R_OK | W_OK) != 0) return RAD_E_UNSUPPORTED;
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return RAD_E_UNSUPPORTED;
    bool found = false;
    while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        std::snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/properties",
                      e->d_name);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "gfx_target_version %llu", &v) == 1) {
                if (v >= 100300ull && v <= 100306ull) found = true;
                break;
            }
        }
        std::fclose(f);
        if (found) break;
    }
    closedir(d);
    return found ? RAD_OK : RAD_E_UNSUPPORTED;
}

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    return k->scratch == nullptr ? 1 : 0;
}
