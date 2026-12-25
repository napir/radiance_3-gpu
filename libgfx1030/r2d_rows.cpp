/* Derived from libr4d/r4d_rows.cpp by the libr2d rename transform (2026-10-26);
 * see libr2d/README.md. Op schemas, row names and stored weight layouts are
 * shared with libr4d by design. Everything else in this file is libr2d's own
 * and diverges as it is measured on gfx1151. */
/* r2d_rows.cpp -- the libr2d row table, and the op schemas that go with it.
 *
 * This is the single declaration of what libr2d can serve: a kernel missing from this table is
 * invisible to callers, and a second table would drift.
 *
 * A row's constraints restate its entry point's rules, and each row says where its band came from.
 * Three things differ from the kernel side's spelling, each marked at the row:
 *
 *   1. Key names. Op schemas use docs/OPS.md's vocabulary (what architecture plugins write and
 *      libref implements). Where the kernel's select() differs, the predicate and value are the
 *      kernel's and only the key is renamed, with the kernel-side key in a comment: `K` -> `n` in
 *      the quantiser family, `had` -> `group` for the rotation width, and `q_dtype`/`kv_dtype` ->
 *      `dtype` for the dense vision kernel.
 *
 *   2. Preference between matching rows is `priority`, not position: the R2D_PRIO_* constants,
 *      each naming the kernel-side ordering it preserves (r2d_plugin.h).
 *
 *   3. Some bands come from the entry point itself (the tiled and prefill W4A8/W8A8 GEMMs, the
 *      asymmetric grids, `quant_act_i8_asum`, `gemm_w8a8_nt_m64`): read off its rejection tests
 *      and header rather than a kernel-side registry row.
 *
 * Every row is RAD_DOMAIN_DEVICE: libr2d is a gfx1201 kernel library with no host execution site.
 */

#include "r2d_plugin.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define NELEM(a) ((int)(sizeof(a) / sizeof((a)[0])))

/* Spelled as the kernel side spells its constraints, so a row compares line for line. */
#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }

/* Required by every kernel that touches a peer's memory: the collectives write the other ranks'
 * scratch and flags directly. The engine measures this at launch (rad_types.h, device.p2p). */
#define C_P2P       C_EQ(RAD_FACT_P2P, 1)

/* libr2d's R2D_AR_TWOSHOT_WIDE_MAX_ELEMS, restated because this file must not include halo.h.
 * r2d_ar_entry.hip static_asserts the two against each other. */
#define R2D_AR_TWOSHOT_WIDE_MAX_ELEMS 268435456

/* The largest message, in elements (1 MiB of a 16-bit payload), a 4- or 8-rank exact all-reduce
 * keeps on the one-shot; above it the two-shot rows take it. The one-shot sends (ws-1)*N bytes per
 * rank in one hop, the two-shot 2*(ws-1)/ws*N in two, so the one-shot wins while the second hop's
 * latency outweighs the bytes saved. The value separates decode from prefill rather than marking a
 * measured crossover: on Qwen3.8-Flash-Next (5 KiB per row) the largest decode message is 640 KiB
 * (32 sequences verifying four tokens) and a 2048-token prefill chunk is 10 MiB. A multiple of 128
 * (see pAllReduce's `numel`). */
#define R2D_AR_WIDE_ONESHOT_MAX_ELEMS 524288
/* The same bound at eight ranks, where the one-shot's (ws-1)*N is seven times the message and
 * loses early: on eight R9700 the two-shot is faster from 16384 elements on (21.6 against 26.3
 * us), at a 48-row decode message of 4096 wide 3.4 times. A multiple of 64, the 8-rank
 * two-shot's DIV. */
#define R2D_AR_8RANK_ONESHOT_MAX_ELEMS 8192
#define R2D_XSTR(v) R2D_STR(v)
#define R2D_STR(v)  #v

/* ================================================================================ constraints
 *
 * Each row restates its entry point's admissibility rules, line for line where the keys agree;
 * the key renames are marked.
 */

static const RadConstraint cHcProject[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8), C_IN("dtype", "bf16"),
};

/* ---- Mistral 5 / NemoChonk (r2d_nemochonk.hip) ---------------------------------------------- */
static const RadConstraint cNcWideRes[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cNcClampedRelu2[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cNcGdpConv[] = {
    C_GE("M", 1), C_GE("channels", 1), C_GE("width", 2), C_LE("width", 16), C_GE("seqs", 1),
    C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cNcGdpRec[] = {
    C_GE("M", 1), C_GE("n_heads", 1), C_GE("k_dim", 1), C_LE("k_dim", 128),
    C_GE("v_dim", 1), C_LE("v_dim", 64), C_GE("num_householder", 1), C_LE("num_householder", 8),
    C_GE("seqs", 1), C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cNcGdpGnorm[] = {
    C_GE("M", 1), C_GE("n_heads", 1), C_GE("head_dim", 1), C_LE("head_dim", 256),
    C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cNcQuantFp8Pow2[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16 f32"),
};
static const RadConstraint cNcDsaIdxStore[] = {
    C_GE("M", 1), C_GE("n", 4), C_DIV("n", 4), C_GE("block_size", 1),
};
static const RadConstraint cNcDsaScore[] = {
    C_GE("M", 1), C_GE("n", 4), C_LE("n", 256), C_DIV("n", 4),
    C_GE("heads", 1), C_LE("heads", 64), C_GE("window", 0), C_GE("block_size", 1), C_GE("seqs", 1),
};
static const RadConstraint cNcDsaSelect[] = {
    C_GE("M", 1), C_GE("topk", 1), C_GE("window", 0), C_GE("block_size", 1), C_GE("seqs", 1),
};
static const RadConstraint cNcSparseMqa[] = {
    C_GE("M", 1), C_GE("n_head", 1), C_GE("head_dim", 1), C_LE("head_dim", 512),
    C_GE("max_sel", 1), C_GE("block_size", 1),
    C_IN("dtype", "bf16 f32"), C_IN("kv_dtype", "bf16 fp8_e4m3"),
};

/* ---- attention ------------------------------------------------------------------------------
 * `causal` is a constraint: the paged prefill kernels are causal and the vision kernel dense, and
 * neither serves the other's masking. */
static const RadConstraint cAttnPrefillFp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
/* The e4m3 product legs: the exact row's geometry over the same cache, and only for a caller whose
 * `prefill_fp8` states that leg set. */
#define C_ATTN_PREFILL_FP8(kv)                                                              \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),       \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", kv)
static const RadConstraint cAttnPrefillFp8Qk8[]   = { C_ATTN_PREFILL_FP8("fp8_e4m3"),
                                                      C_EQ("prefill_fp8", 1) };
static const RadConstraint cAttnPrefillFp8Pv8[]   = { C_ATTN_PREFILL_FP8("fp8_e4m3"),
                                                      C_EQ("prefill_fp8", 2) };
static const RadConstraint cAttnPrefillFp8QkPv8[] = { C_ATTN_PREFILL_FP8("fp8_e4m3"),
                                                      C_EQ("prefill_fp8", 3) };
static const RadConstraint cAttnPrefillFp8v4Qk8[]   = { C_ATTN_PREFILL_FP8("fp8_v4"),
                                                        C_EQ("prefill_fp8", 1) };
static const RadConstraint cAttnPrefillFp8v4Pv8[]   = { C_ATTN_PREFILL_FP8("fp8_v4"),
                                                        C_EQ("prefill_fp8", 2) };
static const RadConstraint cAttnPrefillFp8v4QkPv8[] = { C_ATTN_PREFILL_FP8("fp8_v4"),
                                                        C_EQ("prefill_fp8", 3) };
static const RadConstraint cAttnPrefillK6v4Qk8[]   = { C_ATTN_PREFILL_FP8("k6_v4"),
                                                       C_EQ("prefill_fp8", 1) };
static const RadConstraint cAttnPrefillK6v4Pv8[]   = { C_ATTN_PREFILL_FP8("k6_v4"),
                                                       C_EQ("prefill_fp8", 2) };
static const RadConstraint cAttnPrefillK6v4QkPv8[] = { C_ATTN_PREFILL_FP8("k6_v4"),
                                                       C_EQ("prefill_fp8", 3) };
#undef C_ATTN_PREFILL_FP8
static const RadConstraint cAttnPrefillI8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillBf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* q_len <= 10 is q_len*gqa <= 64 at the gqa 6 this kernel is compiled for. It is also the bucket
 * boundary splitting `attn_paged` into decode and prefill bands (spec §2.2). */
static const RadConstraint cAttnDecodeFp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
/* The fp8_v4 cache (E4M3 K, int4 V in groups of 32 with f16 scales) and the k6_v4 cache (int6 K,
 * int4 V); the row layouts are RAD_KVQ_*'s (abi/rad_builder.h). */
static const RadConstraint cAttnPrefillK6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeK6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnPrefillFp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeFp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeI8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeBf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The DFlash2 drafter: head_dim 128, 4 queries per kv head, and a sliding window, which this
 * kernel supports and the h256 pair above does not. */
static const RadConstraint cAttnDecodeH128Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 4 dense sliding window: head_dim 256, 2 queries per kv head, windowed decode
 * (r2d_attn_paged_h256_gqa2.hip). `window` is a launch argument (1024 in the model, 0 = full
 * attention). q_len <= 32 is q_len*gqa <= 64 at gqa 2, and the bucket boundary to prefill. */
static const RadConstraint cAttnDecodeH256Gqa2Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnTreeDecodeH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnTreeDecodeH256Gqa2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256Gqa2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Head_dim 128 at 8 queries per kv head under attn_paged_qrow: the gqa-4 kernel above with each kv
 * head mapped onto two query groups (R2dArgs::kv_rep), so q_len * 4 <= 64 bounds it where gqa 8's
 * own decode (q_len <= 8, no window) stops at 8. The 31B's DFlash drafter: 64 heads over 8 kv heads,
 * sliding layers over 2048 and a full non-causal one, at a block of 16. Under attn_paged_qrow, which
 * no host library declares, so a drafter asking for it learns whether a card serves it. */
static const RadConstraint cAttnQrowH128G8Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnQrowH128G8I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnQrowH128G8Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 4 dense sliding-window prefill (r2d_attn_paged_h256_gqa2.hip): the decode leg's geometry
 * without a q_len bound, serving q_len > 32. The kernel's WIN bit masks the window and skips tiles
 * below it. Without this row the prefill band would have no device kernel, which is fatal (spec
 * §17: libref is an opt-in fallback). */
static const RadConstraint cAttnPrefillH256Gqa2Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256Gqa2I8[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256Gqa2Bf16[] = {
    C_GE("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Gemma 3 sliding window: head_dim 128, 2 queries per kv head (r2d_attn_paged_h128_gqa2w.hip).
 * window >= 1 only: window 0 at this geometry is the tuned full-attention pair above. Decode is
 * q_len <= 32 (q_len*gqa <= 64), prefill takes the rest. */
static const RadConstraint cAttnDecodeH128Gqa2wFp8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128Gqa2wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa2wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa2wFp8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH128Gqa2wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128Gqa2wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Qwen4-35B-A3B DFlash2 sliding window (r2d_attn_paged_h128_gqa8w.hip). */
static const RadConstraint cAttnDecodeH128Gqa8wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128Gqa8wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128Gqa8wI8[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128Gqa8wBf16[] = {
    C_GE("window", 1), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Eight queries per KV head, at both head widths (r2d_attn_paged_gqa8.hip). q_len <= 8 is
 * `q_len * gqa <= 64` at gqa 8: a decode workgroup holds 64 rows, each query position claims gqa
 * of them. As on the gqa6 leg, it is also the decode/prefill bucket boundary (spec §2.2). */
static const RadConstraint cAttnPrefillH256G8Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The decode pair at gqa 8, head_dim 256. */
static const RadConstraint cAttnDecodeH256G8Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Four queries per KV head, head_dim 256 (r2d_attn_paged_h256_gqa4.hip): Qwen3.5-0.8B, 8 query
 * heads over 2. `q_len <= 16` is the same `q_len * gqa <= 64` bound, so every legal speculation
 * depth is a decode launch at this ratio. */
static const RadConstraint cAttnPrefillH256G4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH256G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The prefill pair at head_dim 64 (LFM2: 32 query heads over 8). No decode row exists at this
 * width (the split-KV kernel's lanes hold 128 or 256 columns), so the query-tiled kernel serves
 * every q_len. */
static const RadConstraint cAttnPrefillH64G4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH64G4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH64G4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 64), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The windowed kernels (r2d_attn_paged_window.hip): head_dim 128, 256 and 512, 1/2/4/8 queries per
 * KV head, any window, causal or not. Gemma 4's sliding layers are h256/gqa2 with a 1024-token
 * window, its full layers h512 at gqa 8 (TP1/TP2), 4 (TP4) or 2 (TP8); h128/gqa1 is Unlimited-OCR's
 * MHA decoder; h128/gqa4 is LFM3 (full layers, and sliding ones with a 256-token window), whose
 * decode band (q_len <= 16) stays on the h128/gqa4 decode leg, which ranks above these rows. One
 * kernel serves every q_len (splitting the key range when there are too few tiles
 * to fill the card), so `q_len` cuts no band. `causal` and `window` are runtime fields; block_size
 * is derived: 16.
 *
 * h256 at gqa 4 and 8 take a window only (C_GE 1), leaving the window-0 band to the gqa4 / gqa8
 * legs above. At h256/gqa2 these rows overlap the sliding leg's bands and rank below it
 * (R2D_PRIO_ATTN_WINDOW), as they do below the h128/gqa4 decode leg; every other geometry here
 * is theirs alone. */
#define R2D_WIN_C(NAME, HD, G, KV, WMIN)                                                           \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),           \
        C_GE("window", WMIN), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                       \
    };
R2D_WIN_C(cWinH128G1Bf16, 128, 1, "bf16", 0) R2D_WIN_C(cWinH128G1Fp8, 128, 1, "fp8_e4m3", 0)
R2D_WIN_C(cWinH128G4Bf16, 128, 4, "bf16", 0) R2D_WIN_C(cWinH128G4Fp8, 128, 4, "fp8_e4m3", 0)
R2D_WIN_C(cWinH256G1Bf16, 256, 1, "bf16", 0) R2D_WIN_C(cWinH256G1Fp8, 256, 1, "fp8_e4m3", 0)
R2D_WIN_C(cWinH256G2Bf16, 256, 2, "bf16", 0) R2D_WIN_C(cWinH256G2Fp8, 256, 2, "fp8_e4m3", 0)
R2D_WIN_C(cWinH256G4Bf16, 256, 4, "bf16", 1) R2D_WIN_C(cWinH256G4Fp8, 256, 4, "fp8_e4m3", 1)
R2D_WIN_C(cWinH256G8Bf16, 256, 8, "bf16", 1) R2D_WIN_C(cWinH256G8Fp8, 256, 8, "fp8_e4m3", 1)
R2D_WIN_C(cWinH512G1Bf16, 512, 1, "bf16", 0) R2D_WIN_C(cWinH512G1Fp8, 512, 1, "fp8_e4m3", 0)
R2D_WIN_C(cWinH512G2Bf16, 512, 2, "bf16", 0) R2D_WIN_C(cWinH512G2Fp8, 512, 2, "fp8_e4m3", 0)
R2D_WIN_C(cWinH512G4Bf16, 512, 4, "bf16", 0) R2D_WIN_C(cWinH512G4Fp8, 512, 4, "fp8_e4m3", 0)
R2D_WIN_C(cWinH512G8Bf16, 512, 8, "bf16", 0) R2D_WIN_C(cWinH512G8Fp8, 512, 8, "fp8_e4m3", 0)
/* The int8 cache at every geometry (libr4d's R4D_WIN_C rows), and the geometries libr4d adds:
 * h128 at gqa 8 and 16 (LiLiCorr's sink drafter, Muse Glimmer's sliding layers), h512 at gqa 16
 * (the Gemma 4 12B's full layers at one rank). */
R2D_WIN_C(cWinH64G7Bf16, 64, 7, "bf16", 0) R2D_WIN_C(cWinH64G7I8, 64, 7, "i8", 0)
R2D_WIN_C(cWinH128G1I8, 128, 1, "i8", 0) R2D_WIN_C(cWinH128G4I8, 128, 4, "i8", 0)
R2D_WIN_C(cWinH128G8Bf16, 128, 8, "bf16", 0) R2D_WIN_C(cWinH128G8I8, 128, 8, "i8", 0)
R2D_WIN_C(cWinH128G16Bf16, 128, 16, "bf16", 0) R2D_WIN_C(cWinH128G16I8, 128, 16, "i8", 0)
R2D_WIN_C(cWinH256G1I8, 256, 1, "i8", 0) R2D_WIN_C(cWinH256G2I8, 256, 2, "i8", 0)
R2D_WIN_C(cWinH256G4I8, 256, 4, "i8", 1) R2D_WIN_C(cWinH256G8I8, 256, 8, "i8", 1)
R2D_WIN_C(cWinH512G1I8, 512, 1, "i8", 0) R2D_WIN_C(cWinH512G2I8, 512, 2, "i8", 0)
R2D_WIN_C(cWinH512G4I8, 512, 4, "i8", 0) R2D_WIN_C(cWinH512G8I8, 512, 8, "i8", 0)
/* DSpark uses the same geometry constraints, but requires a positive window. */
R2D_WIN_C(cAnchorH128G1Bf16, 128, 1, "bf16", 1) R2D_WIN_C(cAnchorH128G1I8, 128, 1, "i8", 1)
R2D_WIN_C(cAnchorH256G1Bf16, 256, 1, "bf16", 1) R2D_WIN_C(cAnchorH256G1I8, 256, 1, "i8", 1)
R2D_WIN_C(cAnchorH256G2Bf16, 256, 2, "bf16", 1) R2D_WIN_C(cAnchorH256G2I8, 256, 2, "i8", 1)
R2D_WIN_C(cAnchorH256G4Bf16, 256, 4, "bf16", 1) R2D_WIN_C(cAnchorH256G4I8, 256, 4, "i8", 1)
R2D_WIN_C(cAnchorH256G8Bf16, 256, 8, "bf16", 1) R2D_WIN_C(cAnchorH256G8I8, 256, 8, "i8", 1)
R2D_WIN_C(cAnchorH512G1Bf16, 512, 1, "bf16", 1) R2D_WIN_C(cAnchorH512G1I8, 512, 1, "i8", 1)
R2D_WIN_C(cAnchorH512G2Bf16, 512, 2, "bf16", 1) R2D_WIN_C(cAnchorH512G2I8, 512, 2, "i8", 1)
R2D_WIN_C(cAnchorH512G4Bf16, 512, 4, "bf16", 1) R2D_WIN_C(cAnchorH512G4I8, 512, 4, "i8", 1)
R2D_WIN_C(cAnchorH512G8Bf16, 512, 8, "bf16", 1) R2D_WIN_C(cAnchorH512G8I8, 512, 8, "i8", 1)
R2D_WIN_C(cWinH512G16Bf16, 512, 16, "bf16", 0) R2D_WIN_C(cWinH512G16I8, 512, 16, "i8", 0)
#undef R2D_WIN_C
/* The open-ended window (attn_paged_ahead): non-causal, a window of at least one. */
#define R2D_WIN_AHEAD_C(NAME, HD, G, KV)                                                          \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", HD), C_EQ("gqa", G), C_EQ("block_size", 16), C_EQ("causal", 0),           \
        C_GE("window", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                          \
    };
R2D_WIN_AHEAD_C(cWinAheadH256G1Bf16, 256, 1, "bf16") R2D_WIN_AHEAD_C(cWinAheadH256G1I8, 256, 1, "i8")
R2D_WIN_AHEAD_C(cWinAheadH256G2Bf16, 256, 2, "bf16") R2D_WIN_AHEAD_C(cWinAheadH256G2I8, 256, 2, "i8")
R2D_WIN_AHEAD_C(cWinAheadH256G4Bf16, 256, 4, "bf16") R2D_WIN_AHEAD_C(cWinAheadH256G4I8, 256, 4, "i8")
R2D_WIN_AHEAD_C(cWinAheadH256G8Bf16, 256, 8, "bf16") R2D_WIN_AHEAD_C(cWinAheadH256G8I8, 256, 8, "i8")
#undef R2D_WIN_AHEAD_C
/* Twelve queries per KV head, head_dim 256 (r2d_attn_paged_h256_gqa12.hip): Qwen3.8-Flash-Next's
 * QSA layers, 24 query heads over 2. `q_len <= 5` is the same `q_len * gqa <= 64` bound, tighter
 * than the legal speculation depths: a depth-7 verify (q_len 8) takes the prefill kernel, which
 * serves any q_len causally. */
static const RadConstraint cAttnPrefillH256G12Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G12Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeGqH256G12Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G12I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G12Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* Six queries per KV head, head_dim 256, paged block 4 (r2d_attn_paged_h256_gqa6_bs4.hip): the
 * gqa12 leg's QSA layers at four ranks. The model's two KV heads are each replicated across a rank
 * pair, so a rank declares 6 queries over its 1 kv head. `q_len <= 10` is `q_len * gqa <= 64` at
 * 6, so a draft block of six or seven positions is a decode launch here. The page stays 4: it is
 * the indexer's block size.
 *
 * The `attn_paged_gate_quant` rows are registered here too (see attn_decode_gq_h256_gqa6_fp8kv):
 * the `_gq` entry points are instantiated at every ratio, and the block declares the fused op
 * beside its unfused pair, so an unregistered geometry would be reported as a band hole. */
static const RadConstraint cAttnPrefillH256G6Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G6Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* The gate and quantiser as the merge's epilogue at the four-rank ratio: the gqa12 pair's
 * constraints with ratio and verify width moved together (`q_len <= 10`, not `<= 5`). */
static const RadConstraint cAttnDecodeGqH256G6Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* The fp8_v4 and k6_v4 caches on the QSA layers' two ratios (r2d_attn_paged_gqa8.hip's
 * R2D_ATTN_V4): the fp8 rows' constraints at those kv_dtype values. */
static const RadConstraint cAttnPrefillH256G12Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeH256G12Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeGqH256G12Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G12K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeH256G12K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeGqH256G12K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G6Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeH256G6Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G6Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeH256G6Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeGqH256G6Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* Qwen4-35B-A3B QSA layers (block_size=4, head_dim=256): gqa=2 at TP8, gqa=4 at TP4, gqa=8 at TP1/TP2. */
static const RadConstraint cAttnPrefillH256G2Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G2Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G2Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G2Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G2Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G2Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 2), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* Qwen3.8-Flash-Next QSA layers at TP8 (24 query heads over 2 KV heads, block_size=4, head_dim=256): gqa=3, verify width 64/3 = 21. */
static const RadConstraint cAttnPrefillH256G3Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G3Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G3Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G3Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH256G3Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeGqH256G3Bs4Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G3Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeH256G3Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cAttnDecodeGqH256G3Bs4Fp8v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G3Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeH256G3Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cAttnDecodeGqH256G3Bs4K6v4[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "k6_v4"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G3Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G3Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G3Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G4Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeGqH256G8Bs4I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
/* Rotated int4 (i4r) and int6 (i6r) caches at head_dim 256, 4-token pages, GQA 4/6/8/12. */
#define R2D_ROT_CONSTRAINTS(Tag, DT)                                                              \
static const RadConstraint cAttnPrefillH256G12##Tag[] = {                                         \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),            \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),                           \
};                                                                                                \
static const RadConstraint cAttnDecodeH256G12##Tag[] = {                                          \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),            \
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),         \
};                                                                                                \
static const RadConstraint cAttnDecodeGqH256G12##Tag[] = {                                        \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4),            \
    C_GE("causal", 0), C_LE("q_len", 5), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),         \
    C_EQ("group", 128), C_IN("act", "sigmoid"),                                                  \
};                                                                                                \
static const RadConstraint cAttnPrefillH256G6Bs4##Tag[] = {                                       \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),             \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),                           \
};                                                                                                \
static const RadConstraint cAttnDecodeH256G6Bs4##Tag[] = {                                        \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),        \
};                                                                                                \
static const RadConstraint cAttnDecodeGqH256G6Bs4##Tag[] = {                                      \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 10), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),        \
    C_EQ("group", 128), C_IN("act", "sigmoid"),                                                  \
};                                                                                                \
static const RadConstraint cAttnPrefillH256G3Bs4##Tag[] = {                                       \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),             \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),                           \
};                                                                                                \
static const RadConstraint cAttnDecodeH256G3Bs4##Tag[] = {                                        \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),        \
};                                                                                                \
static const RadConstraint cAttnDecodeGqH256G3Bs4##Tag[] = {                                      \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 3), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 21), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),        \
    C_EQ("group", 128), C_IN("act", "sigmoid"),                                                  \
};                                                                                                \
static const RadConstraint cAttnPrefillH256G4Bs4##Tag[] = {                                       \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),             \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),                           \
};                                                                                                \
static const RadConstraint cAttnDecodeH256G4Bs4##Tag[] = {                                        \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),        \
};                                                                                                \
static const RadConstraint cAttnDecodeGqH256G4Bs4##Tag[] = {                                      \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 4), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),        \
    C_EQ("group", 128), C_IN("act", "sigmoid"),                                                  \
};                                                                                                \
static const RadConstraint cAttnPrefillH256G8Bs4##Tag[] = {                                       \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),             \
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),                           \
};                                                                                                \
static const RadConstraint cAttnDecodeH256G8Bs4##Tag[] = {                                        \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),         \
};                                                                                                \
static const RadConstraint cAttnDecodeGqH256G8Bs4##Tag[] = {                                      \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),             \
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", DT),         \
    C_EQ("group", 128), C_IN("act", "sigmoid"),                                                  \
};
R2D_ROT_CONSTRAINTS(I4r, "i4r")
R2D_ROT_CONSTRAINTS(I6r, "i6r")
#undef R2D_ROT_CONSTRAINTS
static const RadConstraint cAttnPrefillH128G8Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeGqH256G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cAttnPrefillH128G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Non-causal is served, the window is not.
 *
 * `causal` is a runtime field of R2dArgs: at cz == 0 the shared decode kernel bounds the key by
 * ctx - 1 instead of the row's own position, which is a block-diffusion drafter's block attending
 * to the whole context and itself (r2d_attn_decode_h256_gqa6.hip, klimit). DSpark issues a
 * non-causal gqa8 decode (16 heads over 2 kv at head_dim 128, over 7 noise rows).
 *
 * `window` stays C_EQ 0 because it is a template parameter: this dispatch instantiates WIN = 0,
 * so a windowed geometry would silently attend to everything. */
static const RadConstraint cAttnDecodeH128G8Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128G8I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G8Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 8), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

/* head_dim 128 at ratio ONE: plain MHA (the Unlimited-OCR decoder, 10 query heads over 10), from
 * r2d_attn_paged_h128_gqa1.hip. The decode leg caps at 64 query rows, which at this ratio is a
 * plain q_len <= 64; the prefill leg has no query-row cap. */
static const RadConstraint cAttnPrefillH128G1Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH128G1I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G1Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G1Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 64), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128G1I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 64), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G1Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 1), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 64), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};

/* Two queries per KV head at head_dim 128 (Qwen3-1.7B, Qwen3-ASR's decoder): the gqa8 pair's
 * constraints with the ratio and the decode verify width changed together. A decode workgroup
 * holds 64 (query, head) rows, so q_len <= 32 at gqa 2. */
static const RadConstraint cAttnPrefillH128G7I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G7Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G7I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 9), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G7Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 7), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 9), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128G16I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G16Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G16I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G16Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 16), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 8), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnPrefillH128G2Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnPrefillH128G2I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnPrefillH128G2Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_EQ("causal", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDecodeH128G2Fp8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cAttnDecodeH128G2I8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cAttnDecodeH128G2Bf16[] = {
    C_EQ("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 2), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 32), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
/* Key rename: libr2d writes C_IN("q_dtype","bf16") and C_IN("kv_dtype","bf16"); docs/OPS.md's
 * `attn_dense` has one `dtype`. The predicate is unchanged.
 *
 * No constraint on `window`: it is optional and vision towers omit it, and a constraint on an
 * absent key does not hold. The kernel refuses a non-zero window at launch (r2d_rad_attn_vit). */
static const RadConstraint cAttnDenseH80[] = {
    C_EQ("head_dim", 80), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH96[] = {
    C_EQ("head_dim", 96), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnVit[] = {
    C_EQ("head_dim", 72), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};

/* `cast` at bf16 -> bf16: a strided row copy, the device arm for an architecture that taps an
 * intermediate residual stream (DFlash2 conditions its drafter on the trunk's hidden states at five
 * layers) and must copy rows out of a buffer the next layer overwrites. Without it `cast` resolves
 * only to ref on the host. Only from == to == bf16: this kernel copies bytes, it does not
 * convert. */
static const RadConstraint cCastBf16[] = {
    C_IN("from", "bf16"), C_IN("to", "bf16"),
};
/* The audio attention's window: a query's keys are held in LDS, 64 of them at most. */
/* `cast` widening bf16 -> f32: an exact conversion, the form a pooled embedding leaves the
 * device in. */
static const RadConstraint cCastF32[] = {
    C_IN("from", "f32"), C_IN("to", "f32"),
};
/* `cast` narrowing bf16 -> f16, rounded to nearest: the f16 activation of a 4-bit weight's skinny
 * GEMM (w4a16_asym) where no rotation produces one. */
/* `cast` narrowing f32 -> bf16, rounded to nearest even: an f32 latent into a bf16 network (the
 * MiniMax-H3 latent upscaler's input voxels). */
/* Dense attention at the (head_dim, gqa) pairs r2d_attn_dense_bf16.hip compiles: an encoder's,
 * bidirectional with any window, or a text encoder's causal prompt. gqa 1 at 256 and 512 is
 * attn_dense_small_h256's and the wide kernel's. */
/* Causal or not at head_dim 64: a vision tower's heads, and a codec's sliding causal layers. */
/* KEY RENAME. libr2d writes C_IN("q_dtype","bf16") and C_IN("kv_dtype","bf16"); docs/OPS.md's
 * `attn_dense` has one `dtype` because nothing about a dense bf16 tower is mixed-precision. The
 * predicate -- "bf16, and nothing else" -- is unchanged. */
static const RadConstraint cAttnDenseH64[] = {
    C_EQ("head_dim", 64), C_EQ("gqa", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnWinSmallH64G7[] = {
    C_EQ("head_dim", 64), C_EQ("gqa", 7), C_EQ("block_size", 16), C_EQ("causal", 1),
    C_GE("window", 1), C_LE("window", 93), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDenseRopeH64[] = {
    C_EQ("head_dim", 64), C_GE("max_seqlen", 1), C_LE("max_seqlen", 8), C_IN("dtype", "bf16"),
};
/* head_dim 256 without GQA, sequences past the small kernel's. */
static const RadConstraint cAttnDenseH256G1[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 1), C_GE("max_seqlen", 33), C_IN("dtype", "bf16"),
};
/* Unlimited-OCR's SAM tower (r2d_sam_attn_bf16.hip): one block per (segment, tile, head), a thread
 * a query row, q and the output accumulator in registers; only head_dim 64 is instantiated and a
 * rel_pos table that is not 2*tile-1 rows is linear-resampled on read (get_rel_pos), so the 127-row
 * global tables serve a 40-grid block as 79 rows. */
static const RadConstraint cSamAttn[] = {
    C_EQ("head_dim", 64), C_IN("dtype", "bf16"),
};

static const RadConstraint cAttnDenseH256G2[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 2), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH256G4[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 4), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH256G6[] = {
    C_EQ("head_dim", 256), C_EQ("gqa", 6), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH256G8[] = {
    C_EQ("head_dim", 256), C_DIV("gqa", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH512G2[] = {
    C_EQ("head_dim", 512), C_EQ("gqa", 2), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH512G4[] = {
    C_EQ("head_dim", 512), C_EQ("gqa", 4), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH512G8[] = {
    C_EQ("head_dim", 512), C_DIV("gqa", 8), C_IN("dtype", "bf16"),
};
/* A head in a wave's registers with a rotary pair in one lane: head_dim a multiple of 32 up to
 * 1024. The shim refuses a rotary_dim whose half is not a multiple of 32 (neox) by name. */

/* ---- gated delta net ----------------------------------------------------------------------- */
static const RadConstraint cGdnChunkScan[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnConvPrep[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnConvUpdate[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128),
};
static const RadConstraint cGdnKktSolve[] = {
    C_EQ("head_k", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnRecurrentUpdate[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128),
};
/* q_len <= 16: the fold preloads a sequence's tokens into registers (CV=1 at T<=8, CV=2 at
 * T=9..16; selected dynamically in r2d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip). The
 * entry point checks the conv cache's depth against the same bound. */
static const RadConstraint cGdnConvRecurrentUpdate[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4), C_GE("q_len", 1),
    C_LE("q_len", 16),
};
static const RadConstraint cGdnGatedRmsNorm[] = {
    C_EQ("channels", 128),
};

/* ---- all-gather -------------------------------------------------------------------------------
 * Issued only by the vocab-parallel sampler's candidate merge. No `exact` key: a gather moves its
 * payload and cannot be lossy. dtype gives the element size (the pairs are half u32), and both
 * spellings of each type are listed because the arch blocks declare `bf16`/`fp32` and
 * core/sample/sampler.cpp `f32` (r2d_ar_dtype_code accepts either). */
static const RadConstraint cArGather2[] = {
    C_EQ("world_size", 2), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
/* The same gather at a width whose handshake is the wide family's tree, not one peer flag; the
 * dtype set is cArGather2's. */
static const RadConstraint cArGather4[] = {
    C_EQ("world_size", 4), C_IN("dtype", "bf16 fp16 f16 fp32 f32 i8"),
    C_P2P,
};
static const RadConstraint cArGather4Lane[] = {
    C_EQ("world_size", 4), C_IN("dtype", "bf16 fp16 f16 fp32 f32 i8"),
    C_EQ("overlap", 1), C_P2P,
};
static const RadConstraint cArGatherPack4[] = {
    C_EQ("world_size", 4), C_IN("dtype", "bf16"), C_GE("numel", 1),
    C_GE("n_seg", 1), C_LE("n_seg", 6),
    C_P2P,
};
static const RadConstraint cArGatherPack4Lane[] = {
    C_EQ("world_size", 4), C_IN("dtype", "bf16"), C_GE("numel", 1),
    C_GE("n_seg", 1), C_LE("n_seg", 6),
    C_EQ("overlap", 1), C_P2P,
};
static const RadConstraint cArRsExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16"),
    C_GE("numel", 256), C_DIV("numel", 256), C_P2P,
};
static const RadConstraint cArRsExact4Lane[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16"),
    C_GE("numel", 256), C_DIV("numel", 256), C_EQ("overlap", 1), C_P2P,
};
static const RadConstraint cArGather8[] = {
    C_EQ("world_size", 8), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};

/* ---- all-reduce ------------------------------------------------------------------------------
 * `exact` separates the exact sum from the lossy wire; a request that does not declare it gets no
 * kernel. Message size separates one-shot from two-shot at widths that have both: the two-shot rows
 * start above R2D_AR_WIDE_ONESHOT_MAX_ELEMS, so the band at or under it resolves only the one-shot,
 * and above it both match and R2D_PRIO_AR_TWOSHOT > R2D_PRIO_AR_ONESHOT picks the two-shot. The GE
 * is one past the bound so the lower band ends on it, a multiple of every DIV here (see
 * pAllReduce's `numel`). The selector makes the choice, so the band report names it. The ti8 wire
 * needs no such key: exact=0 separates it, and it serves its own small messages exactly. */
static const RadConstraint cArExact[] = {
    C_EQ("world_size", 2), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArGather3[] = {
    C_EQ("world_size", 3), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArExact3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
static const RadConstraint cArExact8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_P2P,
};
/* No DIV: the three-rank two-shot shards unevenly (r2d_rad_ar_twoshot_3rank_exact), so the only
 * shape it needs is the 16-byte push ar_setup already checks. */
static const RadConstraint cArTsExact3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_GE("numel", R2D_AR_WIDE_ONESHOT_MAX_ELEMS + 1), C_LE("numel", R2D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
static const RadConstraint cArTsExact4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_DIV("numel", 64), C_GE("numel", R2D_AR_WIDE_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R2D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
/* The same at `overlap` 1 (tArTs4Lane), so a pipelined prefill on the exact wire does not get the
 * wide launch above, which holds the card beside the other piece's work. */
static const RadConstraint cArTsExact4Lane[] = {
    C_EQ("world_size", 4), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_DIV("numel", 64), C_GE("numel", R2D_AR_WIDE_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R2D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_EQ("overlap", 1), C_P2P,
};
static const RadConstraint cArTsExact8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"),
    C_DIV("numel", 64), C_GE("numel", R2D_AR_8RANK_ONESHOT_MAX_ELEMS + 1),
    C_LE("numel", R2D_AR_TWOSHOT_WIDE_MAX_ELEMS),
    C_P2P,
};
static const RadConstraint cArWht6[] = {
    C_EQ("world_size", 2), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 64),
    C_P2P,
};
/* The same two at `overlap` 1: the rows below whose launch defaults leave the CUs to compute. */
static const RadConstraint cArExactLane[] = {
    C_EQ("world_size", 2), C_EQ("exact", 1), C_IN("dtype", "bf16 fp16 f16 fp32 f32"), C_EQ("overlap", 1),
    C_P2P,
};
static const RadConstraint cArWht6Lane[] = {
    C_EQ("world_size", 2), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 64),
    C_EQ("overlap", 1), C_P2P,
};
/* DIV 32, not 96: the three-rank split is uneven in whole groups (r2d_rad_ar_twoshot_3rank_ti8). */
static const RadConstraint cArTi8Ts3[] = {
    C_EQ("world_size", 3), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 32),
    C_P2P,
};
static const RadConstraint cArTi8Ts4[] = {
    C_EQ("world_size", 4), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 128),
    C_P2P,
};
/* The same at `overlap` 1 (tArTs4Lane). */
static const RadConstraint cArTi8Ts4Lane[] = {
    C_EQ("world_size", 4), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16"), C_DIV("numel", 128),
    C_EQ("overlap", 1), C_P2P,
};
/* No DIV: r2d_rad_ar_twoshot_8rank_ti8 falls back to the exact row when numel % 32 != 0 or
 * bytes < min_bytes, and ar_setup already checks the 16-byte push alignment. */
static const RadConstraint cArTi8Ts8[] = {
    C_EQ("world_size", 8), C_EQ("exact", 0), C_IN("dtype", "bf16 fp16 f16"),
    C_P2P,
};

/* ---- GEMM ------------------------------------------------------------------------------------
 * DFlash2's grouped dynamic depthwise convolution. block_size must be a power of two (the body
 * masks the position with block_size-1), which no constraint can express; the entry point
 * rejects others. */
/* Fused DFlash2 prepare conv + 128-wide FWHT + int8 activation quantisation (group 128 or 256)
 * and finish conv + in-place residual add + RMSNorm (r2d_dflash_conv_fused.hip). */
static const RadConstraint cDflashConvHadQuantI8g[] = {
    C_GE("T", 1), C_LE("T", 65535),
    C_DIV("hidden_size", 128), C_GE("hidden_size", 128),
    C_GE("taps", 2), C_LE("taps", 4),
    C_DIV("group_size", 4), C_GE("group_size", 4), C_LE("group_size", 128),
    C_DIV("group", 128), C_GE("group", 128), C_LE("group", 256),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cDflashConvAddRmsNorm[] = {
    C_GE("T", 1), C_LE("T", 65535),
    C_DIV("hidden_size", 32), C_GE("hidden_size", 32),
    C_GE("taps", 2), C_LE("taps", 4),
    C_GE("group_size", 1), C_LE("group_size", 256),
    C_IN("dtype", "bf16"),
};
/* dflash_tree's frontier (nodes x top_k children) and its node table live in LDS. */
/* The sandwich-norm joins hold 24 elements a thread over a 256-thread block (n <= 6144), and the
 * route form quantises in whole 128-column groups. pair_argmax takes any row; expert_scale's top_k
 * is the router's, at most 64. */
/* Runtime LoRA. Any M, K and N: the scalar kernels loop over whatever extents arrive, and the grid
 * is M blocks (shrink) or M strips of 256 columns (expand). R and S are bounded only by the shims'
 * 32-bit index sanity. The dtype set is every activation the decode reads (an fp8 or i8 one with
 * its scale stream) and the three outputs a GEMM writes. */
static const RadConstraint cLoraShrink[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32 fp8_e4m3 fp8_e5m2 i8"),
};
static const RadConstraint cLoraExpand[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32"),
};
/* The tiled rows (r2d_lora_bf16.hip). Shrink is two rows because a constraint on an absent
 * parameter does not hold: a bf16 activation has no `group`, and a coded one is the WMMA's only
 * when its group is whole 32-wide steps (the scale is applied a step at a time). Anything else
 * (f16, f32, a coded activation with another group or none declared) is the scalar row's. */
static const RadConstraint cLoraShrinkWmma[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576), C_IN("dtype", "bf16"),
};
static const RadConstraint cLoraShrinkWmmaQ[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "fp8_e4m3 fp8_e5m2 i8"), C_GE("group", 32), C_DIV("group", 32),
};

/* ---- the routed mixture of experts ----------------------------------------------------------
 *
 * The router's `n_expert` bound is a hard limit: the selection keeps a lane's share of a row's
 * logits in registers, and the scatter's small form keeps a one-word-per-expert LDS histogram,
 * both sized at r2d_moe.hip's kMaxExpert (see cRouterTopK). A wider model needs a different kernel.
 *
 * The GEMM's N%64 is the block's N tile and K%128 the fp8 scale block; `group` must equal that
 * block, so the selector, not the launch, declines any other quantisation. */
static const RadConstraint cScaleRows[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
/* The gated residual. `n <= 7552` and `hc <= 4` bound hc*n at 30208, inside the 30576 bf16
 * elements kernel A can hold the normed row in after its 4384 bytes of static planes in 64 KiB
 * (kHcLdsMaxHN); no device fallback exists for a wider stream (libref is host domain). 7552 is the
 * widest multiple of 128 under that bound at hc = 4. `n` divisible by 128 is both the workgroup's
 * channel tile and the fp8 scale group, so a workgroup owns whole groups. */
static const RadConstraint cHcRead[] = {
    C_GE("M", 1), C_DIV("n", 128), C_LE("n", 7552), C_GE("hc", 2), C_LE("hc", 4),
    C_GE("lowrank", 1), C_LE("group", 128), C_LE("inject", 1), C_IN("dtype", "bf16"),
    C_IN("mix", "bf16"),
};
/* The mixing matrices as E4M3 rows (r2d_hc_fp8.h). `n` a multiple of 512 keeps hc*n a whole
 * number of the down dot's 512-element steps at any hc; `lowrank` a multiple of 64 up to 512 makes
 * the up row's quarter (its scale group) one to eight sixteen-code loads. */
static const RadConstraint cHcReadE4m3[] = {
    C_GE("M", 1), C_DIV("n", 512), C_LE("n", 7552), C_GE("hc", 2), C_LE("hc", 4),
    C_DIV("lowrank", 64), C_LE("lowrank", 512), C_LE("group", 128), C_LE("inject", 1),
    C_IN("dtype", "bf16"), C_IN("mix", "e4m3"),
};
static const RadConstraint cHcWreadArE4m3[] = {
    C_GE("M", 1), C_LE("M", 16), C_GE("n", 2048), C_LE("n", 2560), C_DIV("n", 512), C_EQ("hc", 4),
    C_GE("lowrank", 256), C_DIV("lowrank", 64), C_LE("lowrank", 320),
    C_DIV("group", 128), C_LE("group", 128), C_LE("inject", 1),
    C_IN("dtype", "bf16"), C_IN("mix", "e4m3"), C_EQ("world_size", 4), C_EQ("wire", 0),
    C_P2P,
};
static const RadConstraint cHcGwreadArE4m3[] = {
    C_GE("M", 1), C_LE("M", 16), C_GE("n", 2048), C_LE("n", 2560), C_DIV("n", 512), C_EQ("hc", 4),
    C_GE("lowrank", 256), C_DIV("lowrank", 64), C_LE("lowrank", 320),
    C_DIV("group", 128), C_LE("group", 128), C_LE("inject", 1),
    C_IN("dtype", "bf16"), C_IN("mix", "e4m3"), C_EQ("world_size", 4), C_EQ("wire", 0),
    C_GE("top_k", 1), C_LE("top_k", 64),
    C_P2P,
};
static const RadConstraint cHcPlain[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cFp8F32Scale[] = {
    C_GE("M", 1),    C_GE("N", 128),     C_DIV("N", 128),          C_GE("K", 128),
    C_DIV("K", 128), C_EQ("group", 128), C_IN("dtype", "fp8a8f32")
};
static const RadConstraint cGemmNtF32[] = { C_GE("M", 1),         C_LE("M", 65535),
                                            C_GE("N", 1),         C_LE("N", 65536),
                                            C_GE("K", 1),         C_LE("K", 16384),
                                            C_IN("dtype", "bf16") };
static const RadConstraint cDsaScore[] = {
    C_GE("M", 1),      C_LE("M", 65535), C_EQ("n", 128),           C_EQ("heads", 32),
    C_GE("blocks", 1), C_GE("seqs", 1),  C_IN("dtype", "fp8_e4m3")
};
static const RadConstraint cMlaAttn[] = {
    C_GE("M", 1),      C_LE("M", 65535),  C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64), C_GE("blocks", 1), C_EQ("block_size", 4),   C_IN("dtype", "bf16")
};
static const RadConstraint cMlaAttnPaged[] = {
    C_GE("M", 1),       C_LE("M", 65535),     C_EQ("latent_dim", 512), C_EQ("rope_dim", 64),
    C_GE("heads", 1),   C_LE("heads", 64),    C_GE("block_size", 1),   C_LE("block_size", 256),
    C_IN("dtype", "bf16")
};
static const RadConstraint cMlaProject[] = { C_GE("M", 1),
                                             C_LE("M", 65535),
                                             C_GE("heads", 1),
                                             C_LE("heads", 64),
                                             C_IN("head_dim", "128 256"),
                                             C_EQ("latent_dim", 512),
                                             C_IN("mode", "absorb expand"),
                                             C_IN("dtype", "bf16") };
/* The matrix row outranks the wave row (mla_attn_bf16) at every M, the pairing walking the union
 * of both rows' pages: measured cold on gfx1201 (r2d_selftest --perfmla), a 2048-row chunk
 * with DSA tables (fill topk:16) takes 7.1 ms against 12.4 ms on the wave row and 13.0 ms on the
 * positional pairing, fresh 3.8 against 6.3 ms, a decode step of 8x6 rows 0.23 against 0.82 ms. */
static const RadConstraint cMlaMatrix[] = { C_GE("M", 1),
                                            C_LE("M", 65535),
                                            C_EQ("latent_dim", 512),
                                            C_GE("heads", 8),
                                            C_LE("heads", 64),
                                            C_DIV("heads", 8),
                                            C_GE("blocks", 1),
                                            C_EQ("block_size", 4),
                                            C_IN("dtype", "bf16") };
/* GLM's prefill splits MLA by rows, a rank holding every head of its rows: the rows row loads a
 * key chunk once for a workgroup of 64 heads and outranks the matrix row there. Measured on gfx1201
 * (r2d_selftest --perfmla 512 513 64 20 topk:16:16000), a rank's run of 512 rows takes 3.9 ms
 * against 12.3 ms on the matrix row, and the 4096 rows x 8 heads it replaces 14.0 ms on the paired
 * matrix row. Under 32 rows its launcher runs the matrix row's kernel (r2d_mla.hip); a bound on M
 * here would cut every mla_attn band at 32, the eight-head ones too. */
static const RadConstraint cMlaRows[] = { C_GE("M", 1),         C_LE("M", 65535),
                                          C_EQ("latent_dim", 512), C_EQ("heads", 64),
                                          C_GE("blocks", 1),       C_EQ("block_size", 4),
                                          C_IN("dtype", "bf16") };
/* `n` is bounded by LDS: nh (hc*n) and ne (n) are both bf16 and live through the second phase;
 * 28672 elements is that budget at hc 4. */
static const RadConstraint cMlaRowsFp8[] = { C_GE("M", 1),         C_LE("M", 65535),
                                             C_EQ("latent_dim", 512), C_EQ("heads", 64),
                                             C_GE("blocks", 1),       C_EQ("block_size", 4),
                                             C_IN("dtype", "bf16"),   C_IN("kv_dtype", "fp8_e4m3") };
static const RadConstraint cMlaMatrixFp8[] = { C_GE("M", 1),
                                               C_LE("M", 65535),
                                               C_EQ("latent_dim", 512),
                                               C_GE("heads", 8),
                                               C_LE("heads", 64),
                                               C_DIV("heads", 8),
                                               C_GE("blocks", 1),
                                               C_EQ("block_size", 4),
                                               C_IN("dtype", "bf16"),
                                               C_IN("kv_dtype", "fp8_e4m3") };
static const RadConstraint cMlaAttnFp8[] = {
    C_GE("M", 1),      C_LE("M", 65535),  C_EQ("latent_dim", 512), C_GE("heads", 1),
    C_LE("heads", 64), C_GE("blocks", 1), C_EQ("block_size", 4),   C_IN("dtype", "bf16"),
    C_IN("kv_dtype", "fp8_e4m3")
};
static const RadConstraint cMtpEnter[] = {
    C_GE("M", 1), C_GE("n", 128), C_LE("n", 5734), C_GE("hc", 2), C_LE("hc", 4),
    C_IN("dtype", "bf16"), C_IN("fc", "bf16"),
};
/* The fc matrices as E4M3 rows, read by the tiled kernel at every row count: `n` a multiple of
 * its 64-column K slice and of the 128-column scale group. */
static const RadConstraint cMtpEnterE4m3[] = {
    C_GE("M", 1), C_DIV("n", 128), C_LE("n", 5734), C_GE("hc", 2), C_LE("hc", 4),
    C_IN("dtype", "bf16"), C_IN("fc", "e4m3"),
};
/* 512 is r2d_moe.hip's kMaxExpert, a hard limit: the router keeps a lane's share of the row's
 * logits in registers (16 per lane at 512, a separate instantiation) and both scatter forms keep an
 * n_expert + 1 histogram in LDS. Qwen3.8-Flash-Next routes 10 of 512. */
static const RadConstraint cRouterTopK[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
    C_LE("top_k", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cRouterSigmoid[] = { C_GE("M", 1),        C_LE("M", 65535),
                                                C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                C_GE("top_k", 1),    C_LE("top_k", 32),
                                                C_IN("dtype", "f32") };
/* The sort's single-workgroup form bounds M * top_k at 1024, which the shim checks. */
static const RadConstraint cRouterSigmoidScatter[] = { C_GE("M", 1),        C_LE("M", 1024),
                                                       C_GE("n_expert", 1), C_LE("n_expert", 512),
                                                       C_GE("top_k", 1),    C_LE("top_k", 32),
                                                       C_IN("dtype", "f32") };
/* The selection's bounds and the skinny GEMM's decode band: four 16-row tiles. */
static const RadConstraint cRouterGemmTopkScatter[] = {
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 16), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeScatter[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};
static const RadConstraint cMoeGemmQ[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "fp8a8"),
};
static const RadConstraint cMoeMx[] = {
    C_GE("M", 1), C_LE("M", 32767), C_GE("N", 1), C_DIV("K", 128),
    C_GE("n_expert", 2), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
    C_EQ("group", 128), C_IN("dtype", "mxfp4a8"),
};
/* The same op at a four-bit expert weight: same band and operands, only the stored weight plane
 * and scale grid differ, so the dtype string alone separates the rows.
 *
 * `w4a8h` is the same row and launch: the weight was rotated by a 128-wide Hadamard along K before
 * quantisation, with the residual factor folded into the scale, so the kernel does not branch on
 * it. What differs is the layout tag (so a container converted one way is not served the other)
 * and the paired activation (`had_quant_act_fp8`, not `quant_act_fp8`).
 *
 * `w4nla8h` is the rotated plane with another code table: codes index libquant's w4nl levels
 * instead of -8..7, and the launcher passes the table (r2d_args.h). The layout hook checks the
 * container's table against the kernel's.
 *
 * `w4nl64a8h` is w4nla8h with one E4M3 scale per 64 of K under the fixed kW4G64Scale (the same
 * bytes as a bf16 scale per 128); `w4nl32a8h` one per 32, twice the bytes. `group` stays 128 (the
 * staged K block and the rotation), and the kernel sums each scale group separately.
 *
 * `w5nl64a8h` is w4nl64a8h at five bits: codes index libquant's 32-level w5nl table, whose high bit
 * is the sign; the kernel expands the low four as a w4nl magnitude and sets the sign from a bit
 * plane stored after each row's nibbles. */
static const RadConstraint cMoeGemmW4[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("dtype", "w4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h"),
};
/* The op over experts stored as IQR weights (r2d_iqr.h's computed trellis under one f32 scale a
 * row), against the rotated int8 activation: `i8a8h` as the int8 experts', the layout hook telling
 * the encodings apart. A class's rows are whole 16-row tiles a part. */
static const RadConstraint cMoeGemmIqr[] = {
    C_GE("M", 1), C_DIV("N", 16), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8h"), C_IN("a_group", "128 256"),
};
/* The int8 experts (moe_gemm_i8a8): libr4d's band, the activation's scale per 128 or per 256 of
 * K (an IQ8R-quantised activation). */
static const RadConstraint cMoeGemmI8[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128), C_IN("dtype", "i8a8 i8a8h"),
    C_IN("a_group", "128 256"),
};
/* moe_gemm_w4a8's planes against an int8 activation (libr4d's cMoeGemmW4I8), at the activation's
 * scale per 128 or 256 of K (the staged pass reads block b's at b, or b / 2). */
static const RadConstraint cMoeGemmW4I8[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 128), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("dtype", "w4a8i8 w4a8i8h w4nl64a8i8h w4nl32a8i8h"), C_IN("a_group", "128 256"),
};
/* The bf16 expert GEMM: 64-wide column tiles and 64-deep K passes, one table, no group. */
static const RadConstraint cMoeGemmBf16[] = {
    C_GE("M", 1), C_DIV("N", 64), C_DIV("K", 64), C_GE("n_expert", 1), C_LE("n_expert", 65536),
    C_GE("top_k", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeGather[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMoeGatherStrip[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_GE("col_n", 1), C_IN("dtype", "bf16"),
};

/* R <= 32 is stage 2's PT (R2D_TOPK_PT2): a lane holds the whole answer, so no distribution of the
 * candidates over lanes can lose one. The merge and the rerank share the limit. */
static const RadConstraint cRowTopK[] = {
    C_DIV("N", 8), C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cRowTopKMerge[] = {
    C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_GE("world_size", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cLogitRerank[] = {
    C_GE("M", 1), C_GE("R", 1), C_LE("R", 32), C_GE("n_vocab", 1), C_GE("n_embd", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNt[] = {
    C_LE("M", 16), C_DIV("K", 256), C_IN("dtype", "bf16"),
};
/* No 64-row cap: grid.y covers any row count, so the band is the grid's reach. A cap would force a
 * caller with a taller projection (the gated delta net's a|b) to slice it. */
static const RadConstraint cGemmNt64[] = {
    C_LE("M", 2147483647), C_DIV("K", 16), C_IN("dtype", "bf16"),
};
/* M > 64 is the prefill band, where the skinny row's per-wave fragment loads re-read the
 * activation once per N tile. N >= 64 because a 64-wide tile over a narrower N computes
 * mostly clamped rows; those shapes (the GDN a|b at 48, the shared-expert gate at 1) stay skinny. */
static const RadConstraint cGemmNtTiled[] = {
    C_GE("M", 65), C_LE("M", 2147483647), C_GE("N", 64), C_DIV("K", 64), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNtW4[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R2D_W4_GROUP), C_IN("dtype", "w4a16"),
};
/* w5a16 serves any M: the dispatcher takes rows past 64 as chunks of 64. */
static const RadConstraint cGemmNtW5[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R2D_W4_GROUP), C_IN("dtype", "w5a16"),
};
static const RadConstraint cGemmNtW4Asym[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R2D_W4_GROUP), C_IN("dtype", "w4a16_asym"),
};
static const RadConstraint cGemmNtW4A8I8[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R2D_W4_GROUP), C_IN("dtype", "w4a8i8_asym"),
};
static const RadConstraint cGemmNtW5A8I8[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R2D_W4_GROUP), C_IN("dtype", "w5a8i8"),
};
static const RadConstraint cGemmNtW2A8[] = {
    C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R2D_W2_GROUP), C_IN("dtype", "w2a8"),
};
static const RadConstraint cGemmNtW8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R2D_W8_GROUP), C_IN("dtype", "w8a16"),
};
static const RadConstraint cGemmNtW4A8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R2D_W4_GROUP), C_IN("dtype", "w4a8 w4a8_asym"),
};
static const RadConstraint cGemmNtMxfp4A8[] = {
    C_LE("M", 64), C_DIV("K", 32), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* ---- block-scaled fp8 -------------------------------------------------------------------------
 *
 * The `group` predicate has no kernel-side counterpart (the kernel's quantised GEMMs take the
 * group from a build flag), but docs/OPS.md's `gemm_nt_q` schema carries one and this family's
 * block belongs to the checkpoint. Any other group gets no kernel rather than a silent 128. */
static const RadConstraint cGemmNtFp8A16[] = {
    C_LE("M", 8), C_DIV("K", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK),
    C_IN("dtype", "fp8a16"),
};
/* K DIV 128, not 256: the entry serves a K that is a multiple of 128 by staging a 128-byte tile
 * instead of a 256-byte one (narrow_fk). The resolver offers shapes by declared constraints, so the
 * row must claim the band it can serve. */
static const RadConstraint cGemmNtFp8A8M16[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R2D_FP8_BLOCK),
    C_IN("dtype", "fp8a8"),
};
static const RadConstraint cGemmNtFp8A8Tiled[] = {
    C_DIV("K", R2D_FP8_BLOCK), C_DIV("N", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK),
    C_IN("dtype", "fp8a8"),
};
/* gemm_nt_q_bias on the narrow tile: the unbiased narrow row's band. The weight is the same
 * fragment-order plane, so the same layout hooks serve it. */
static const RadConstraint cGemmNtQBiasFp8A8M16[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R2D_FP8_BLOCK),
    C_IN("dtype", "fp8a8"),
};
/* The int8 twins: the same bands at dtype i8a8. `i8a8h` is the same launch over a weight rotated
 * by a 128-wide Hadamard, the 1/128 in its scale, as `w4a8h` is beside `w4a8`; only its layout
 * tag and its activation (had_quant_act_i8g) differ. */
/* The IQR weights (r2d_gemm_iqr.hip): libr4d's bands over a weight kept at its codes' width, K a
 * multiple of 256 in both rows so they serve one band. */
static const RadConstraint cGemmNtIqrM64[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 16), C_EQ("group", 128),
    C_IN("dtype", "i8a8 i8a8h"),
};
static const RadConstraint cGemmNtQMultiIqr[] = {
    C_GE("M", 1), C_LE("M", 4), C_DIV("K", 256), C_DIV("N0", 16), C_EQ("group", 128),
    C_IN("dtype", "i8a8 i8a8h"),
};
static const RadConstraint cGemmNtQMultiIqrTiled[] = {
    C_GE("M", 5), C_DIV("K", 256), C_DIV("N0", 128), C_EQ("group", 128),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* The gated fold over an IQR gate_up weight, to the 16-token band libr4d's row serves (the plugin
 * declares it no wider): the gated width a whole number of 128-column groups, silu only. */
static const RadConstraint cGemmNtQGatedIqr[] = {
    C_LE("M", 16), C_DIV("K", 256), C_DIV("N", 256), C_EQ("group", 128),
    C_IN("dtype", "i8a8h"), C_IN("act", "silu"),
};
static const RadConstraint cGemmNtIqrTiled[] = {
    C_DIV("K", 256), C_DIV("N", 128), C_EQ("group", 128),
    C_IN("dtype", "i8a8 i8a8h"),
};
static const RadConstraint cGemmNtI8A8M16[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R2D_FP8_BLOCK),
    C_IN("dtype", "i8a8 i8a8h"),
};
static const RadConstraint cGemmNtI8A8Tiled[] = {
    C_DIV("K", R2D_FP8_BLOCK), C_DIV("N", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* IQ8R: the int8 twins at one scale per 256 of K on both sides (R2D_I8_GROUP_WIDE), rotated
 * codes only; libr4d's bands. */
static const RadConstraint cGemmNtIq8rM16[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 16), C_EQ("group", R2D_I8_GROUP_WIDE),
    C_IN("dtype", "i8a8h"),
};
static const RadConstraint cGemmNtIq8rTiled[] = {
    C_DIV("K", 256), C_DIV("N", R2D_FP8_BLOCK), C_EQ("group", R2D_I8_GROUP_WIDE),
    C_IN("dtype", "i8a8h"),
};
/* The rb8 and rb32 tiles': a weight scale per whole 8- or 32-row blocks (`w_rb` a multiple). */
static const RadConstraint cGemmNtI8A8Rb8Tiled[] = {
    C_DIV("K", R2D_FP8_BLOCK), C_DIV("N", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK),
    C_IN("dtype", "i8a8 i8a8h"), C_GE("w_rb", 8), C_DIV("w_rb", 8),
};
static const RadConstraint cGemmNtI8A8Rb32Tiled[] = {
    C_DIV("K", R2D_FP8_BLOCK), C_DIV("N", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK),
    C_IN("dtype", "i8a8 i8a8h"), C_GE("w_rb", 32), C_DIV("w_rb", 32),
};
/* libr2d's `K DIV 4`, renamed to docs/OPS.md's `n` as in every quantiser row here. */
static const RadConstraint cQuantActFp8[] = {
    C_DIV("n", 4), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
/* The rotated form needs n divisible by the group, not just by 4: a rotation block cannot
 * straddle the end of a row (a zero-padded ragged tail would mix real values and padding in one
 * butterfly, matching no rotated weight block). */
static const RadConstraint cHadQuantActFp8[] = {
    C_DIV("n", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
/* IQ8R's activation: one scale per 256 columns, each 128-wide half rotated on its own. */
static const RadConstraint cHadQuantActIq8r[] = {
    C_DIV("n", R2D_I8_GROUP_WIDE), C_EQ("group", R2D_I8_GROUP_WIDE), C_IN("dtype", "bf16"),
};
/* ParoQuant's dense rotation: the same whole-group rule, and `out` one of the two quantisers its
 * epilogue has. */
static const RadConstraint cGivensDense[] = {
    C_DIV("n", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"), C_IN("out", "i8 fp8"),
};

/* No bound on `seqs`: the declared value is a deployment maximum (rad-convert declares 256), and a
 * row refusing it would not resolve at convert, leaving the op's weights out of the container. The
 * real count comes from `cu_seqlens` at issue and the launcher checks it. */

/* Fused QSA key-side pass (work list + block key + bounded tail store): one thread per dim at
 * n = 128 or 256, ratio fixed at 4, even rotary_dim <= n. No bound on seqs for the same reason
 * as qsa_work and qsa_score. */
static const RadConstraint cQsaWorkBkeyTail[] = {
    C_DIV("n", 128), C_GE("n", 128), C_LE("n", 256), C_EQ("ratio", 4), C_GE("ring", 4),
    C_GE("work", 1), C_DIV("rotary_dim", 2), C_GE("rotary_dim", 0), C_LE("rotary_dim", 256),
    C_IN("dtype", "bf16"),
};


/* No dtype: every operand is f32 or i32. */
static const RadConstraint cQsaSelect[] = { C_GE("blocks", 1), C_GE("topk", 1), C_GE("ratio", 1) };


/* A lane owns n/32 dims of both operands, so n is a wave multiple, at most eight of them. The
 * head bound is the register file: the query stays resident across the block loop. */
static const RadConstraint cQsaScore[] = {
    C_DIV("n", 32), C_GE("n", 32), C_LE("n", 256), C_GE("heads", 1), C_LE("heads", 8),
    C_GE("blocks", 1), C_IN("dtype", "bf16"),
};

/* The head dim is bounded by the LDS row the block reduction needs, and the rotary width by the
 * neox pairing (`rot/2` apart, so even and inside the head). The bounds are the kernel's. */

/* The dtype is the input's, already quantised: `fp8a8`, not `bf16` as elsewhere in this family.
 * `n` a multiple of 4 is the staging slot (one dword of four codes); the 64-wide C tile masks a
 * ragged tile. */
/* The bf16 form has no scale grid, so `group` constrains nothing; the staging slot is four
 * elements of a row. */
/* The fused fp8 forms carry the quantiser's own constraints; the int8 fusions below also need the
 * rotation's divisor. */
static const RadConstraint cRmsNormQuantFp8[] = {
    C_DIV("n", 4), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};

/* `n DIV 8`, not 4: `x` is also the all-reduce's message, pushed as 16-byte words. world_size 2:
 * the handshake is one peer flag per block (as cArLnHadQuantI8). */
static const RadConstraint cArRmsNormQuantFp8[] = {
    C_DIV("n", 8), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* The rotated int8 twins: `n DIV 128`, since a rotation block cannot straddle the end of a row
 * (which also gives the all-reduce's 16B words). */
static const RadConstraint cRmsNormHadQuantI8g[] = {
    C_DIV("n", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
static const RadConstraint cRmsNormPostI8g[] = {
    C_DIV("n", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
static const RadConstraint cArRmsNormHadQuantI8g[] = {
    C_DIV("n", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* IQ8R's group: one scale per 256 columns, the row whole 256s. */
static const RadConstraint cArRmsNormHadQuantIq8r[] = {
    C_DIV("n", R2D_I8_GROUP_WIDE), C_EQ("group", R2D_I8_GROUP_WIDE), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* hc_write's own bounds plus the all-reduce's: `n DIV 8` because `y` is pushed as 16B words, and
 * world_size 2 because the handshake is one peer flag per block. */
static const RadConstraint cArHcWrite[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
/* The same at four ranks, with the wide family's handshake (r2d_ar_wide.h). Exact wire only: the
 * four-rank lossy wire is the ti8 two-shot, which has no fused form, so `wire` 6 misses selection
 * and the caller keeps the unfused pair. Callers must state `wire` 0, since a constraint on an
 * absent key does not hold; init and the entry refuse other wires. */
static const RadConstraint cArHcWrite4[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_EQ("wire", 0),
    C_P2P,
};
/* ar_hc_write's bounds and the gather's: top_k up to the 64 slots a row's table holds in LDS. */
static const RadConstraint cArGatherHcWrite[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("top_k", 1), C_LE("top_k", 64),
    C_P2P,
};
/* The same at four ranks, exact wire only (see cArHcWrite4). */
static const RadConstraint cArGatherHcWrite4[] = {
    C_GE("M", 1), C_DIV("n", 8), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
    C_EQ("world_size", 4), C_EQ("wire", 0), C_GE("top_k", 1), C_LE("top_k", 64),
    C_P2P,
};
static const RadConstraint cGatedQuantFp8[] = {
    C_DIV("n", 4), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
/* n divisible by the group, as in cHadQuantActFp8. */
static const RadConstraint cGatedHadQuantFp8[] = {
    C_DIV("n", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
/* The narrow GEMM's row plus the fold's own constraints. `N DIV 256` is `nout DIV 128` on the
 * weight's extent: a block emits exactly one 128-column scale group. `act IN silu` because only
 * that arm is compiled (a sigmoid gate reaches `gate_quant_fp8`).
 *
 * `N GE 2048` is the split-K rule: the fold has no partial plane, so its entry point refuses any
 * shape the narrow split rule would split, which is K >= 512 with N/16 under 128 waves, i.e. every
 * N under 2048 (the K = 256 exception is a residual width no model has). Claiming that band would
 * fail at issue instead of being reported at declare. */
static const RadConstraint cGemmNtQGatedFp8[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 256), C_GE("N", 2048),
    C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "fp8a8"), C_IN("act", "silu"),
};
/* r2d_gemm_mxfp4a8_gated_gemv: the gemv row's WMMA form (K a multiple of 128, M <= 8) with a block
 * per 16-column tile pair of the gated output. N/2 is a multiple of 128, so each 128-column
 * group's eight blocks meet at its last arriver, which quantises the group. */
static const RadConstraint cGemmNtQGatedMx[] = {
    C_LE("M", 8), C_DIV("K", 128), C_DIV("N", 256), C_EQ("group", 32), C_IN("dtype", "mxfp4a8"),
    C_IN("act", "silu gelu_tanh"),
};
/* The rotated form: whole 128-column groups (a rotation block cannot straddle a row's end). */
static const RadConstraint cGateHadQuantI8g[] = {
    C_DIV("n", R2D_FP8_BLOCK), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};
/* IQ8R's group: the rotated int8 producers at one scale per 256 columns, the row whole 256s. */
static const RadConstraint cHadQuantI8gWide[] = {
    C_DIV("n", R2D_I8_GROUP_WIDE), C_EQ("group", R2D_I8_GROUP_WIDE), C_IN("dtype", "bf16"),
};
static const RadConstraint cGateQuantFp8[] = {
    C_DIV("n", 4), C_EQ("group", R2D_FP8_BLOCK), C_IN("dtype", "bf16"),
};

/* `n DIV 16`: a k step of the fragment order is sixteen bytes of one row. The row is staged in LDS
 * as bf16 for the cross-thread fragment store; `n <= 30720` is the shims' 60 KiB bound, stated
 * here so a wider row is refused at selection and the caller can keep the unfused chain. */
static const RadConstraint cRmsNormQuantI8[] = {
    C_DIV("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"),
};
/* The same at quant_act_i8g's grid: whole 128-column scale groups. */
static const RadConstraint cRmsNormQuantI8g[] = {
    C_DIV("n", 128), C_LE("n", 30720), C_IN("dtype", "bf16"),
};
static const RadConstraint cAddRmsNorm[] = {
    C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cPrefetch[] = {
    C_GE("bytes", 1),
};
/* head_dim 256 or 512: a workgroup is one head, a thread one channel. */
/* Gemma 3's prologue (arch/gemma3): head_dim 128, usually with v_norm 0. */
/* x is the message, pushed as 16B words, and the row is staged in LDS for the fragment store. */
static const RadConstraint cArRmsNormQuantI8[] = {
    C_DIV("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_P2P,
};
static const RadConstraint cArRmsNormQuantI8g[] = {
    C_DIV("n", 128), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 2), C_P2P,
};
/* The same at four ranks, on the wide family's transport. */
static const RadConstraint cArRmsNormQuantI84[] = {
    C_DIV("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
};
/* world_size 2: the handshake is one peer flag per block. `n <= 16256` is the widest row whose
 * fp32 staging fits LDS beside the reduction planes at the widest workgroup
 * (r2d_ar_ln_blocks_min), rounded down to a multiple of 128. The compressed wire also stages every
 * row a block owns, bounding M by the flag capacity times the rows that fit; the shim checks that
 * product. */
static const RadConstraint cArLnHadQuantI8[] = {
    C_DIV("n", 16), C_DIV("n", 128), C_LE("n", 16256), C_LE("group", 512), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2),
    C_P2P,
};
static const RadConstraint cQkNormRopeGate[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
};
static const RadConstraint cQkNormRopeGateKv[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cQkNormRopeGateKvStreamed[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3"),
};
static const RadConstraint cQkNormRopeGateKvStreamedI8[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQkNormRopeGateKvStreamedBf16[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cQkNormRopeGateKvFp8v4[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "fp8_v4"),
};
static const RadConstraint cQkNormRopeGateKvK6v4[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "k6_v4"),
};
static const RadConstraint cQkNormRopeGateKvI8[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQkNormRopeGateKvI4r[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("block_size", 1), C_IN("kv_dtype", "i4r"),
};
static const RadConstraint cQkNormRopeGateKvI6r[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("block_size", 1), C_IN("kv_dtype", "i6r"),
};
static const RadConstraint cQkNormRopeGateKvBf16[] = {
    C_IN("q_dtype", "bf16"), C_LE("head_dim", 256), C_DIV("head_dim", 32),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cRopeTable[] = {
    C_GE("M", 1), C_GE("rot", 2), C_DIV("rot", 2), C_IN("dtype", "f32 bf16"),
};

/* ---- the int4 / int8 / rotated-quant family, retained ------------------------------------------
 *
 * No architecture in this tree resolves a dense w4a8, w8a8, w4a16 or `*_had_quant_i8` row, and
 * `rad-quantize`'s w4_g128 output has no engine consumer. The rows stay because carrying a kernel
 * family is cheaper than rewriting it; `rad-kbench --bench` covers them and r2d_selftest checks
 * the fusion claims.
 */

/* ---- rows whose band is read off the entry point ---------------------------------------------
 * These constraints come from the entry point's own rejection tests and header rather than a
 * kernel-side row, a weaker source, so each is marked.
 */

/* r2d_gemm_w8a8_nt_m64: the 4-bit kernel's fragment order at twice the radix, one f16 scale per
 * (row, group of 128) in an f16-only plane. Rejection tests mirror the w4a8 kernel's (N % 16,
 * K % (SK*group)). Its MAX_M of 32768 is not structural; as a skinny kernel with a tiled sibling
 * above 64, it takes the w4a8 row's band. */
static const RadConstraint cGemmNtW8A8[] = {
    C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16),
    C_EQ("group", R2D_W8_GROUP), C_IN("dtype", "w8a8"),
};
/* r2d_gemm_w4a8_tiled / _asym_tiled. Entry point: N % 256, K % group, M >= 1. */
static const RadConstraint cGemmW4A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", R2D_W4_GROUP), C_IN("dtype", "w4a8 w4a8_asym"),
};
/* r2d_gemm_mxfp4a8_decode. Entry point: M <= 128, N % 16, K % 64, and N up to its counter block's
 * 36864. Above the skinny row by priority, so it takes the decode band; the skinny row keeps the
 * wider N up to M = 64 (from M = 9: the gemv row below takes M <= 8 at any N, and gemv_wide
 * M <= 64 where K % 128 == 0), the tiled row everything else. */
static const RadConstraint cGemmMxfp4A8Decode[] = {
    C_LE("M", 128), C_LE("N", 36864), C_DIV("K", 64), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* r2d_gemm_mxfp4a8_gemv. Entry point: M <= 8, N % 16, K % 64, no N bound (no counters). Above the
 * decode row by priority, so one stream's decode (M = 1 + the draft depth) takes it, at any N; the
 * decode row keeps M = 9..128. */
static const RadConstraint cGemmMxfp4A8Gemv[] = {
    C_LE("M", 8), C_DIV("K", 64), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* gemm_mxfp4a8_gemv_wide: the same entry at 9..64 rows, where only the WMMA form serves (K % 128).
 * The form's sum order for a row is its 16-row tile's chain alone, so a row's bits are the same in
 * both rows at every M. Several streams with speculation (4 x 1 + 7 drafts = 32) land here, except
 * in the decode kernel's short-K corner below, which sums 33..64 rows in the decode kernel's order (a
 * row's bits there change at M = 33). */
static const RadConstraint cGemmMxfp4A8GemvWide[] = {
    C_GE("M", 9), C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* gemm_mxfp4a8_decode_shortk: the decode entry at 33..64 rows of a wide, short weight, above
 * gemv_wide by priority. There gemv_wide's blocks hold three or four row tiles over a short K each,
 * so the cross-wave reduction of a block weighs more than its WMMAs, and the decode kernel's split
 * wins on gfx1201 (19456 x 2560 at 64 rows: 93.3 us against gemv_wide's 131.8). Narrower N and K
 * past 2560 stay with gemv_wide. */
static const RadConstraint cGemmMxfp4A8DecodeShortK[] = {
    C_GE("M", 33), C_LE("M", 64), C_GE("N", 8192), C_LE("N", 36864), C_LE("K", 2560), C_DIV("K", 64),
    C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* r2d_gemm_mxfp4a8_tiled. Entry point: N % 16 (the fragment-order weight), K % 64 (its narrowest
 * K slab), M >= 1. The decode and skinny rows outrank it in their bands by priority, so the band
 * starts at 1 rather than at a hand-picked crossover. */
static const RadConstraint cGemmMxfp4A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 64), C_DIV("N", 16), C_IN("dtype", "mxfp4a8"),
};
/* r2d_gemm_w8a8_tiled: the same kernel at radix 8. Its asym arm is not declared in halo.h, so
 * `w8a8_asym` is absent from the dtype set. */
static const RadConstraint cGemmW8A8Tiled[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", R2D_W8_GROUP), C_IN("dtype", "w8a8"),
};
/* r2d_gemm_w4a8_prefill. Entry point: N % BN and K % group, BN being the variant's block width
 * (256 except for the two 1024-thread arms). N % 256 is the default's condition; the shim refuses
 * a variant whose BN does not divide N (the per-call half of spec §2.1). */
static const RadConstraint cGemmW4A8Prefill[] = {
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256),
    C_EQ("group", R2D_W4_GROUP), C_IN("dtype", "w4a8"),
};

/* =================================================================================== tunables
 *
 * spec §15: constraint matching finds a kernel that is correct for a geometry; the tile
 * configuration depends on the shape and the machine. Below is the space each kernel can be
 * instantiated over, one axis at a time, plus cross-axis legality tests a product of independent
 * lists cannot express. Each axis carries the value an untuned install runs.
 *
 * Axes rather than named points: a hand-written point list has holes (thirty names over five axes
 * reach thirty of nine hundred points), and declaring the space lets the core tune a library it
 * was not compiled against.
 */

/* ------------------------------------------------------------------- the skinny GEMM's axes
 *
 * (WV, SK, MB, NPW, NT). Zero means "decide at issue" on the two axes with a law: SK is then the
 * shape's own ladder and MB covers every row tile in one block. The laws live in r2d_gemm_args.h
 * because they read M and the N tile count, known only at issue. A tuned value replaces the law.
 * A point such as "wv1_sk8_mb3_npw4" is wv=1 sk=8 mb=3 npw=4 nt=0; the space has nine hundred. */
static const int64_t kGemmWv[]  = { 1, 2, 4 };
static const int64_t kGemmSk[]  = { 0, 1, 2, 4, 5, 8, 10, 16, 20, 32 };
static const int64_t kGemmMb[]  = { 0, 1, 2, 3, 4 };
static const int64_t kGemmNpw[] = { 1, 2, 4 };
static const int64_t kGemmNt[]  = { 0, 1 };

/* The tile (BM, BN) is one axis because each value is one compiled arm. 0 is the shape's own
 * choice; see r2d_rad_gemm_bf16_tiled. */
static const int64_t kGemmBf16Tile[] = { 0, 1, 2, 3, 4 };
static const RadTunable tGemmBf16Tiled[] = {
  { "tile", kGemmBf16Tile, NELEM(kGemmBf16Tile), 0,
    "block tile: 1 = 64x128, 2 = 64x64, 3 = 32x32, 4 = 16x32. 0 = by the grid it gives" },
};
static const RadTunable tGemmSkinny[] = {
  { "wv",  kGemmWv,  NELEM(kGemmWv),  1, "waves per block; wv*sk*32 must stay inside the block bound" },
  { "sk",  kGemmSk,  NELEM(kGemmSk),  0, "split-K segment count, reduced in LDS. 0 = the shape's own ladder" },
  { "mb",  kGemmMb,  NELEM(kGemmMb),  0, "16-row tiles one block covers; grid.y is ceil(ceil(M/16)/mb). 0 = all of them" },
  { "npw", kGemmNpw, NELEM(kGemmNpw), 1, "N tiles per wave; widens the block to hide a dequantise, at MT*npw accumulators" },
  { "nt",  kGemmNt,  NELEM(kGemmNt),  1, "non-temporal weight loads" },
};

/* Geometry-only legality, so the tuner skips ~40% of the space without launching. wv*sk*32 is the
 * block's thread count, at most 1024 in hardware; the tighter per-MB/NPW bound depends on the row
 * and lives in r2d_gemm_args.h's block_bound(). K must divide into SK slices of the kernel's unit:
 * 16 for bf16, 128 where a quantised weight carries a scale per 128 K. cfg_for() refuses the same
 * combinations at issue. */
static int r2d_tune_valid_gemm(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    long long wv = 1, sk = 0;
    for (int i = 0; i < n_c; ++i) {
        if (c[i].kind != RAD_P_INT) continue;
        if      (!std::strcmp(c[i].key, "wv")) wv = c[i].ival;
        else if (!std::strcmp(c[i].key, "sk")) sk = c[i].ival;
    }
    if (sk <= 0) return 1;                       /* the law decides, legally */
    if (wv * sk * 32 > 1024) return 0;

    long long K = 0;
    const char* dt = nullptr;
    for (int i = 0; i < n_p; ++i) {
        if (p[i].kind == RAD_P_INT && !std::strcmp(p[i].key, "K")) K = p[i].ival;
        else if (p[i].kind == RAD_P_STR && !std::strcmp(p[i].key, "dtype")) dt = p[i].sval;
    }
    if (K <= 0) return 1;                        /* K is not pinned in this band: cannot say */
    const long long unit = (dt && !std::strcmp(dt, "bf16")) ? 16 : 128;
    return (K % (sk * unit)) == 0;
}

/* --------------------------------------------------------------- the tiled GEMM's tile ladder
 *
 * One axis, not a cross product: the tiled kernel switches over compiled template instantiations,
 * and only some (BM, BN) pairs have an arm. The values are arm ids, which r2d_cfg_tiled() maps to
 * (BM, BN). Only arms that compute a correct result are listed. */
static const int64_t kTileArms[] = { 0, 6, 10, 12, 57, 59, 114, 124, 125, 126, 128, 129, 138, 139, 146 };
static const RadTunable tGemmTiled[] = {
  { "tile", kTileArms, NELEM(kTileArms), 0,
    "compiled tile arm; 0 is BM 128 x BN 256, libr2d's own default" },
};

/* The prefill kernel's arms, likewise. */
static const int64_t kPrefillArms[] = { 0, 2, 3, 5, 6, 8, 9, 10, 13, 14, 27, 28, 29, 30 };
static const RadTunable tGemmPrefill[] = {
  { "tile", kPrefillArms, NELEM(kPrefillArms), 0,
    "compiled tile arm; 0 is BM 128 x BN 256, libr2d's own default" },
};

/* The MXFP4 tiled GEMM's one axis: compiled arms of one template. 0 is the M crossover (TN=4 from
 * M >= 2048), which needs M. */
static const int64_t kMxTn[] = { 0, 2, 4 };
static const RadTunable tGemmMxfp4Tiled[] = {
  { "tn", kMxTn, NELEM(kMxTn), 0,
    "the block tile: 2 = 64x64, 4 = 128x128 (same bytes either way). 0 = 128x128 once that grid reaches 32 blocks" },
};

/* The MXFP4 decode GEMM's axes. 0 on each is the kernel's own rule (r2d_gemm_mxfp4a8_decode.hip);
 * `nt` 1 streams the weight past the caches, 2 loads it plainly. */
static const int64_t kMxDecKs[] = { 0, 1, 2, 4, 8, 16 };
static const int64_t kMxDecBk[] = { 0, 64, 128 };
static const int64_t kMxDecNt[] = { 0, 1, 2 };
static const RadTunable tGemmMxfp4Decode[] = {
  { "ks", kMxDecKs, NELEM(kMxDecKs), 0, "split-K workgroups a column block. 0 = the fill rule" },
  { "bk", kMxDecBk, NELEM(kMxDecBk), 0, "K slab in bytes. 0 = 128, or 64 for a wide unsplit DTM 4" },
  { "nt", kMxDecNt, NELEM(kMxDecNt), 0, "weight loads: 1 non-temporal, 2 plain. 0 = by weight size" },
};

/* ------------------------------------------------------------------------ split-KV attention
 * 0 is libr2d's split law (table in r2d_attn_paged_h256_gqa6.hip), which reads num_seqs and
 * max_ctx at issue. The fixed counts are for a tuner with a concrete batch. RadScratchFn receives
 * the same choice, so the arena is sized for what this picks. */
static const int64_t kSplits[] = { 0, 8, 16, 32, 64 };
static const RadTunable tAttnSplit[] = {
  { "splits", kSplits, NELEM(kSplits), 0, "split-KV segments per sequence. 0 = libr2d's split law" },
};

/* ------------------------------------------------------------------- all-reduce launch geometry
 *
 * Four independent axes of the handshake: nblocks, nthreads, drain and acq. (`pub` is 1 in every
 * arm, a constant in r2d_cfg_ar.) nblocks 0 scales with the message and clamps; drain 3 is
 * s_waitcnt_vscnt, the correct wait for uncached IPC scratch on RDNA2.
 *
 * rad-tune cannot reach these rows: the two-rank kernels need a real peer over IPC and rad-tune
 * runs one process. A serving engine at --tp 2 can compare points via RADIANCE_TUNE, e.g.
 * `RADIANCE_TUNE=all_reduce:drain=1`. The defaults are the fastest point at both decode and
 * prefill message sizes.
 *
 * On the fp8 fused row only drain and acq apply: it forces `nthreads` to the norm's width for
 * bit-exactness, and pinning `nblocks` would undo r2d_ar_entry.hip's cap. No axis changes the
 * result. */
static const int64_t kArNblocks[]  = { 0, 2, 4, 8, 16, 24 };
static const int64_t kArNthreads[] = { 256, 512, 1024 };
static const int64_t kArDrain[]    = { 1, 3 };
static const int64_t kArAcq[]      = { 0, 1 };
/* `ts_min`: from this many elements the four-rank exact one-shot hands the message to the exact
 * two-shot on the same instance (the same per-element fold, so the same bytes): a rank then sends
 * 1.5x the message instead of 3x, for a second handshake. 32768 is about six rows of 5376, so an
 * 8-row DFlash2 verify's all-reduces take the two-shot too (on 4x R9700 the 31B decoded 2-3% faster
 * than at 65536, which kept them one-shot), as a 16-row verify's do. 0 keeps the one-shot to its
 * band's top. Read only by that adapter; declared by every all-reduce table so one
 * RADIANCE_TUNE=all_reduce:ts_min=N pin is legal for every row the op resolves to. */
static const int64_t kArTsMin[]    = { 0, 16384, 32768, 65536, 131072, 262144 };
static const RadTunable tAr[] = {
  { "nblocks",  kArNblocks,  NELEM(kArNblocks),  0, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kArNthreads, NELEM(kArNthreads), 1024, "threads per block; the fused fp8 row overrides this for bit-exactness" },
  { "drain",    kArDrain,    NELEM(kArDrain),    3, "store-drain wait before the flag: 3 = s_waitcnt_vscnt, 1 = vmcnt" },
  { "acq",      kArAcq,      NELEM(kArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kArTsMin,    NELEM(kArTsMin),    32768, "elements from which the four-rank one-shot takes the exact two-shot; 0 = never" },
};
/* The four-rank fused junction (ar_rmsnorm_quant_i8_4rank): tAr's axes with its own block counts,
 * and `tail`. A one-shot junction is bound by its handshakes, not its bytes (on 4x R9700 over PCIe
 * P2P about 22 us at one row of 5376 and 57 us at sixteen). Every block takes one handshake, a
 * system-scope release by its first thread and a system-scope acquire by every wave; without
 * either, the readers see stale scratch on those cards, so no point drops one. What can move is
 * the handshake count: fewer blocks (2 or 4, each owning several rows) take fewer. Only the
 * defaults have run on cards. No axis changes the result. */
static const int64_t kArQ84Tail[]  = { 1, 0 };
static const int64_t kArQ84Nblocks[] = { 0, 2, 4, 8, 16, 24 };
static const RadTunable tArQ84[] = {
  { "nblocks",  kArQ84Nblocks, NELEM(kArQ84Nblocks), 0, "blocks in the grid. 0 = one a row, clamped" },
  { "nthreads", kArNthreads, NELEM(kArNthreads), 1024, "unused: the norm's width sets the block for bit-exactness" },
  { "drain",    kArDrain,    NELEM(kArDrain),    3, "store-drain wait before the flag: 3 = s_waitcnt_vscnt, 1 = vmcnt" },
  { "acq",      kArAcq,      NELEM(kArAcq),      0, "acquire after the flag read: 0 system invalidate a wave, 1 full fence" },
  { "tail",     kArQ84Tail,  NELEM(kArQ84Tail),  1, "from 5 to 32 rows: the standalone two-shot with the junction as its tail, a block a row (no handshake or launch of its own); 0 = the one-shot" },
};
/* The four-rank two-shots beside compute: four blocks of 1024. A pipelined Flash-Next prefill at
 * TP4 (qwen4exp_fp8) runs each all-reduce of a 2048-row piece beside the other piece's MoE passes,
 * where the size-chosen 24 blocks hold a third of the card while they wait on the link. With every
 * all-reduce pinned, 4 blocks beat 8 by about 1.6 % at 18K-64K tokens, and 8 beat 16 and 24. */
static const int64_t kArNblocksLane4[] = { 0, 4, 8, 16, 24 };
static const RadTunable tArTs4Lane[] = {
  { "nblocks",  kArNblocksLane4, NELEM(kArNblocksLane4), 4, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kArNthreads, NELEM(kArNthreads), 1024, "threads per block" },
  { "drain",    kArDrain,    NELEM(kArDrain),    3, "store-drain wait before the flag: 3 = s_waitcnt_vscnt, 1 = vmcnt" },
  { "acq",      kArAcq,      NELEM(kArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kArTsMin,    NELEM(kArTsMin),    32768, "unused here (tAr says why it is declared)" },
};
/* The same axes with narrow defaults, for a collective issued beside compute (`overlap` 1). The
 * wide launch (up to 24 blocks of 1024 threads spinning on peer flags) suits an all-reduce that has
 * the card to itself; beside a GEMM it slows the GEMM by 1.45-2.1x. Eight blocks of 256 threads
 * still keep the link busy and were fastest on Qwen-Image's two-rank pass (ahead of 8 x 512 and
 * 24 x 256). */
static const RadTunable tArLane[] = {
  { "nblocks",  kArNblocks,  NELEM(kArNblocks),  8, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kArNthreads, NELEM(kArNthreads), 256, "threads per block" },
  { "drain",    kArDrain,    NELEM(kArDrain),    3, "store-drain wait before the flag: 3 = s_waitcnt_vscnt, 1 = vmcnt" },
  { "acq",      kArAcq,      NELEM(kArAcq),      0, "acquire fence after the flag read" },
  { "ts_min",   kArTsMin,    NELEM(kArTsMin),    32768, "unused here (tAr says why it is declared)" },
};

/* --------------------------------------------------------------------------------- row top-k
 * NCH is a request (libr2d rounds the chunk width up to a multiple of eight columns), so the
 * scratch hook asks r2d_rowtopk_bf16_chunks(). PT1 is the stage-1 partial depth in waves; the
 * entry point compiles 2, 4, 8 and 16. `rc`, the candidates a chunk keeps, is bounded by pt1*32
 * and derived. */
static const int64_t kTopkNch[] = { 0, 1024, 2048, 4096 };
static const int64_t kTopkPt1[] = { 2, 4, 8, 16 };
static const RadTunable tTopk[] = {
  { "nch", kTopkNch, NELEM(kTopkNch), 0, "requested chunk width in columns. 0 = derive from R and N at issue" },
  { "pt1", kTopkPt1, NELEM(kTopkPt1), 8, "stage-1 partial depth in waves" },
};

/* ------------------------------------------------------------------------------- fp8 matvec
 * Rows per wave. 0 is libr2d's own rule. 8 is offered though the rule never returns it: `rows_dot`
 * is templated and 8 divides 128, and the rule's ceiling of 4 was not derived from the served
 * models' shapes. */
static const int64_t kMvRb[] = { 0, 1, 2, 4, 8 };
static const RadTunable tMv[] = {
  { "rb", kMvRb, NELEM(kMvRb), 0, "rows of the weight one wave owns. 0 = libr2d's own rule" },
};

/* rmsnorm_quant_i8 at decode heights (1024 threads, n <= 8192): 1 loads every operand of the row
 * into registers before the first reduction (rmsnorm_quant_i8_reg_kernel), 0 re-reads the row in
 * each pass. The same bytes either way; on 4x R9700 the first is 8.2 us a launch, the second 11. */
static const int64_t kRmsQ8Reg[] = { 1, 0 };
static const RadTunable tRmsQ8[] = {
  { "reg", kRmsQ8Reg, NELEM(kRmsQ8Reg), 1, "decode heights: 1 = the row's operands loaded before the reductions, 0 = re-read each pass" },
};

/* ==================================================================================== the rows */

/* ------------------------------------------- the small model ops and the sampler chain -------
 *
 * A constraint is a necessary condition on the geometry (spec §2.1), and these ops have almost
 * none. The kernels require the activation width (they read through a uint16_t), so `dtype` is
 * the row; the shims also check operand dtypes per call.
 *
 * kv_store's `block_size >= 1`, as in ref, admits every value and refuses only a query that names
 * none. The paged block size is derived from the resolved attention kernel (spec §7.2): 16.
 *
 * The sampler rows constrain only the extent, so they cannot match a query that named nothing (as
 * cSampleChain). n_cand is bounded because the top-k's bitonic sort runs in LDS over a
 * power-of-two padding. */
static const RadConstraint cBf16Row[]   = { C_IN("dtype", "bf16") };
static const RadConstraint cNgramIds[]  = { C_GE("ngram", 2), C_LE("ngram", 8), C_GE("heads", 1) };
static const RadConstraint cSoftmax2[] = { C_IN("dtype", "f32"), C_EQ("n", 2) };
static const RadConstraint cF32Row[]    = { C_IN("dtype", "f32") };
/* bf16 rows over the byte copy, which moves four bytes a thread: an even width. */
static const RadConstraint cEncoderAttn[] = { C_IN("dtype", "f32"), C_EQ("head_dim", 64),
    C_EQ("gqa", 1), C_EQ("causal", 1), C_GE("M", 1), C_LE("M", 512) };
static const RadConstraint cBf16Row2[]  = { C_IN("dtype", "bf16"), C_DIV("n", 2) };
/* Opaque byte rows, four at a time: the vectorised copy's alignment, stated so the selector
 * refuses an unservable row at resolve rather than at launch. */
static const RadConstraint cU8Row4[]    = { C_IN("dtype", "u8"), C_DIV("n", 4) };
/* The n-gram hash reads no activation, so no dtype. The shift window lives in a register array;
 * `ngram` past 8 would spill it to scratch. */
/* PLE's convolution. The kernel bounds (width-1)*dilation, the state write-back's register
 * window, at 16; a constraint cannot express a product, so these are the tightest separate caps
 * admitting every combination under it. */
/* The same kernel undilated: the window is width-1 deep, and the taps are held in registers. */
static const RadConstraint cKvStore[]   = { C_GE("block_size", 1), C_IN("kv_dtype", "bf16") };
static const RadConstraint cKvStoreFp8[] = { C_GE("block_size", 1), C_IN("kv_dtype", "fp8_e4m3") };
/* The streamed store converts as the fp8 row does and requires the same divisible head. */
static const RadConstraint cKvStoreStreamedFp8[] = { C_GE("block_size", 1),
                                                     C_IN("kv_dtype", "fp8_e4m3"),
                                                     C_DIV("head_dim", 4) };
/* The same store into a bf16 cache: the mirror and the ring are the value itself, as kv_store_bf16
 * writes it. Head_dim needs only the four-column grouping. */
static const RadConstraint cKvStoreStreamedI8[] = { C_GE("block_size", 1), C_DIV("head_dim", 4),
                                                    C_LE("head_dim", 1024),
                                                    C_IN("kv_dtype", "i8") };
static const RadConstraint cKvStoreStreamedBf16[] = { C_GE("block_size", 1),
                                                      C_IN("kv_dtype", "bf16") };
static const RadConstraint cKvStoreI8[] = { C_GE("block_size", 1), C_DIV("head_dim", 4),
                                            C_LE("head_dim", 1024), C_IN("kv_dtype", "i8") };
static const RadConstraint cKvStoreI4r[] = { C_GE("block_size", 1), C_DIV("head_dim", 64),
                                             C_LE("head_dim", 256), C_IN("kv_dtype", "i4r") };
static const RadConstraint cKvStoreI6r[] = { C_GE("block_size", 1), C_DIV("head_dim", 64),
                                             C_LE("head_dim", 256), C_IN("kv_dtype", "i6r") };
static const RadConstraint cKvStoreFp8v4[] = { C_GE("block_size", 1), C_DIV("head_dim", 32),
                                               C_IN("kv_dtype", "fp8_v4") };
static const RadConstraint cKvStoreK6v4[] = { C_GE("block_size", 1), C_DIV("head_dim", 32),
                                              C_IN("kv_dtype", "k6_v4") };
static const RadConstraint cRopeRow[]   = { C_GE("head_dim", 1),
                                            C_IN("mode", "neox mrope gptj imrope axial imrope_gptj") };
static const RadConstraint cGemmBias[]  = { C_GE("M", 1), C_DIV("K", 8), C_IN("dtype", "bf16") };
/* The activation width the column loop vectorises over; M is unbounded -- the kernel chunks rows. */
static const RadConstraint cLogitsGemm[] = { C_DIV("n_embd", 8), C_IN("dtype", "bf16") };
static const RadConstraint cLogitsGemmCols[] = { C_EQ("n_embd", 4096), C_IN("dtype", "bf16") };
/* The fp8 head: n_embd on the 128 scale block, and no cap on M. The row relayouts the weight, so
 * it must cover the whole range; above a cap the bf16 projection would read the E4M3 codes as bf16.
 * The kernel chunks above 32, and core/build/rad_builder.cpp refuses a capped arrangement.
 *
 * A row's constraints must match what its layout can serve. r2d_rad_layout_fp8_logits stores a
 * vocabulary row as `n_embd` codes plus its scales, read sixteen codes at a time through a uint4.
 * Unpadded, K = 128j gives a row of 130j bytes, 16-aligned only when K % 1024 == 0, so at n_embd
 * 2560 the row would win selection and then fail at layout with no fallback. r2d_fp8_lm.h pads the
 * stored row to 16 bytes instead (under 0.3% at K = 2560), so every multiple of 128 is served. */
static const RadConstraint cLogitsGemmFp8[] = { C_DIV("n_embd", 128), C_IN("dtype", "bf16") };
static const RadConstraint cLogitsVocab[] = { C_DIV("n_embd", 256), C_IN("dtype", "bf16") };

/* No tunable axes. */
#define NOTUNE nullptr, 0, nullptr
#define R2D_REL_C(NAME, G, KV)                                                                    \
    static const RadConstraint NAME[] = {                                                          \
        C_EQ("head_dim", 128), C_EQ("gqa", G), C_EQ("block_size", 16), C_GE("causal", 0),          \
        C_GE("window", 0), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", KV),                          \
    };
R2D_REL_C(cRelG1Bf16, 1, "bf16") R2D_REL_C(cRelG1I8, 1, "i8")
R2D_REL_C(cRelG2Bf16, 2, "bf16") R2D_REL_C(cRelG2I8, 2, "i8")
R2D_REL_C(cRelG3Bf16, 3, "bf16") R2D_REL_C(cRelG3I8, 3, "i8")
R2D_REL_C(cRelG4Bf16, 4, "bf16") R2D_REL_C(cRelG4I8, 4, "i8")
R2D_REL_C(cRelG8Bf16, 8, "bf16") R2D_REL_C(cRelG8I8, 8, "i8")
#undef R2D_REL_C

/* The prefetch's workgroups. It runs beside a collective or a latency-bound kernel and should fill
 * that window's memory bandwidth without taking the compute units the other lane needs. */
static const int64_t kPrefetchNb[] = { 64, 32, 128, 256, 16, 24, 48 };
static const RadTunable tPrefetch[] = {
  { "nb", kPrefetchNb, NELEM(kPrefetchNb), 64, "workgroups of 256 lanes reading the weight" },
};

/* ---- image generation ------------------------------------------------------------------- */
/* Rows read 16 bytes at a time, so the widths are whole eights. */
static const RadConstraint cGenBf16[] = { C_IN("dtype", "bf16") };
/* A depth decoder's attention: a frame's handful of positions, one query head a key head. */
/* ---- video generation (r2d_video.hip). The modulated norms keep a row's 8-wide chunks in
 * registers, four a thread (n <= 8192), and read 16 bytes at a time; the lists are kernel
 * arguments, 64 floats at most; the alias-free activation stages its filters in 32 floats of
 * LDS. */
/* The rotating int8 form at either scale group; the launcher holds n to whole groups. */
/* vq_encode: e's sums staged in LDS, a codebook dimension of 32 at most. */
/* ---- a video latent upscaler (r2d_upscaler.hip). The convolution decodes 3 x 3 x 3 taps as
 * constants and reads 16-byte chunks of a voxel row; the group norm puts a thread on chunks of 8, 4
 * or 2 channels inside one group, a row's chunks spread over at most the 256-thread block (the
 * shim checks an even group width), and merges at most 256 groups; the temporal convolution keeps
 * its 5-frame window in registers; the fold's lists are kernel arguments, 64 floats at most. */
static const RadConstraint cConv3d[] = { C_IN("dtype", "bf16"), C_EQ("k", 3), C_EQ("kt", 3),
                                         C_DIV("cin", 8) };
/* The rotating int8 form at either scale group; the launcher holds n to whole groups. */
/* The lane copies move 32-bit words, so any row of whole words: bf16 latents and an f32 mask. */
/* gelu_quick: x and y of one dtype, any width and pitch. */
/* The two lists are kernel arguments, 64 floats each at most (r2d_gen.hip). */
/* No parity on `n`, which a curve table's need not have: the shim checks the sinusoid's. */
/* The paged prefix at libr2d's block of 16, both caches bf16, up to eight query heads a KV head
 * (the shim takes 1, 2, 4 and 8). */
static const RadConstraint cAttnPrefixSelf[] = {
    C_EQ("head_dim", 128), C_LE("gqa", 8), C_EQ("block_size", 16), C_IN("q_dtype", "bf16"),
    C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cAttnDenseH128[] = {
    C_EQ("head_dim", 128), C_LE("gqa", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnCrossH64[] = {
    C_EQ("head_dim", 64), C_LE("gqa", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH384[] = {
    C_EQ("head_dim", 384), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH512[] = {
    C_EQ("head_dim", 512), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH640[] = {
    C_EQ("head_dim", 640), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH1024[] = {
    C_EQ("head_dim", 1024), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH768[] = {
    C_EQ("head_dim", 768), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnDenseH1152[] = {
    C_EQ("head_dim", 1152), C_EQ("gqa", 1), C_EQ("causal", 0), C_IN("dtype", "bf16"),
};
/* Video sparse attention: head_dim 128 over 4 x 4 x 4 tiles. The dtypes, the tile capacity and
 * the optional pairs (v with coarse, coarse with gate) are the entry points' checks. */
static const RadConstraint cVsa[] = {
    C_EQ("head_dim", 128), C_EQ("tile_t", 4), C_EQ("tile_h", 4), C_EQ("tile_w", 4),
    C_GE("patch", 1),
};
/* A thread quantises eight columns: one 16-byte load and one 8-byte store a row. */
static const RadConstraint cQuantCols[] = { C_DIV("n", 8), C_IN("dtype", "bf16") };

static const RadConstraint cNemotronAttn64[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",64), C_EQ("causal",0) };
static const RadConstraint cNemotronAttn128[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim",128), C_EQ("causal",0) };

static const RadConstraint cArMhcPcn4[] = {
    C_GE("M", 1),  C_LE("M", 96), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
};
/* Three ranks: the exact wire only. */
static const RadConstraint cArMhcPcn3[] = {
    C_GE("M", 1),  C_LE("M", 96), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 3), C_P2P,
    C_EQ("wire", 0),
};
static const RadConstraint cArMhcPcn4Ti8[] = {
    C_GE("M", 1),  C_LE("M", 96), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
    C_EQ("wire", 6), C_DIV("n", 32), C_GE("n", 128),
};
static const RadConstraint cArMhcPost3Exact[] = {
    C_GE("M", 1),  C_LE("M", 96), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 3), C_P2P,
    C_EQ("wire", 0),
};
static const RadConstraint cArMhcPost4Exact[] = {
    C_GE("M", 1),  C_LE("M", 96), C_DIV("n", 16), C_GE("n", 16), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"), C_EQ("world_size", 4), C_P2P,
    C_EQ("wire", 0),
};

#define R2D_DS41_SPECS
#include "r2d_ds41_elem.inc"
#include "r2d_ds41_sparse.inc"
#include "r2d_ds41_ggml.inc"
#include "r2d_ds41_walk.inc"
#undef R2D_DS41_SPECS

#define R2D_HY4_SPECS
#include "r2d_hy4_ops.inc"
#undef R2D_HY4_SPECS

static const RadKernelInfo kKernels[] = {
{ "embed_attn_h64_bf16", "embed_attn", "attn", "One-pass fdot2 FlashAttention (three-pass fallback for unaligned strides)", "head_dim 64, pitched active rows; aligned path assumes BF16 values in FP16 range", "bf16",
  RAD_DOMAIN_DEVICE, 50, ROW(cNemotronAttn64), NOTUNE,
  nullptr, nullptr, r2d_rad_embed_attn, r2d_nemotron_scratch },
{ "embed_attn_h128_bf16", "embed_attn", "attn", "One-pass fdot2 FlashAttention (three-pass fallback for unaligned strides)", "head_dim 128, pitched active rows; aligned path assumes BF16 values in FP16 range", "bf16",
  RAD_DOMAIN_DEVICE, 50, ROW(cNemotronAttn128), NOTUNE,
  nullptr, nullptr, r2d_rad_embed_attn, r2d_nemotron_scratch },
/* ---------------------------------- the small model ops (r2d_model_bf16.hip) ----------------
 *
 * The ops between the larger kernels. They need device rows because the engine's buffers live in
 * VRAM, libref is host domain, and `rad_issue` refuses an op with no launch for its placed domain:
 * a missing device add is a fatal "no device kernel for this band".
 *
 * R2D_PRIO_ONLY throughout: nothing else in this plugin implements them.
 */
{ "embed_lookup_bf16", "embed_lookup", "vocab",
  "embedding gather, one workgroup a token",
  "any n_embd and n_vocab; a negative or out-of-range id writes a zero row",
  "i32 tokens, bf16 table and output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_embed_lookup, nullptr, nullptr, nullptr,
  r2d_shape_embed_lookup },


{ "embed_lookup_q_bf16", "embed_lookup_q", "vocab",
  "quantised embedding gather, four entries a thread",
  "any n_embd and n_vocab; a negative or out-of-range id writes a zero row",
  "i32 tokens, an E4M3 table with a bf16 or f32 scale or a plain bf16 one, bf16 output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_embed_lookup_q, nullptr, r2d_rad_layout_embed_q, nullptr,
  r2d_shape_embed_lookup_q },







{ "gather_rows_bf16", "gather_rows", "elem",
  "y[i, :] = x[idx[i], :], one workgroup a row",
  "any n; source and destination row pitches are read off the operands",
  "i32 indices, bf16 rows",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_gather_rows, nullptr, nullptr, nullptr,
  r2d_shape_gather_rows },

/* The byte forms, separate rows rather than a widened bf16 dtype. They move KV fragments (one
 * layer of one block) with arbitrary contents. libref's bf16 path loads through float, which need
 * not preserve a NaN payload; at u8 float carries every value exactly, so oracle and kernel agree
 * bit for bit. */
{ "gather_rows_u8", "gather_rows", "elem",
  "y[i, :] = x[idx[i], :] over opaque bytes, one workgroup a row, 4 bytes a thread",
  "n a multiple of 4; source and destination row pitches are read off the operands",
  "i32 indices, u8 rows",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cU8Row4), NOTUNE,
  nullptr, nullptr, r2d_rad_gather_rows_u8, nullptr, nullptr, nullptr,
  r2d_shape_gather_rows_u8 },

{ "scatter_rows_u8", "scatter_rows", "elem",
  "x[idx[i], :] = v[i, :] over opaque bytes, one workgroup a row, 4 bytes a thread",
  "n a multiple of 4; distinct indices; the destination pitch is read off the operand",
  "i32 indices, u8 rows",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cU8Row4), NOTUNE,
  nullptr, nullptr, r2d_rad_scatter_rows_u8, nullptr, nullptr, nullptr,
  r2d_shape_scatter_rows_u8 },

{ "scatter_rows_bf16", "scatter_rows", "elem",
  "x[idx[i], :] = v[i, :] for bf16 rows -- the u8 row's byte copy at twice the width",
  "any n; distinct indices; the destination pitch is read off the operand",
  "i32 indices, bf16 rows",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row2), NOTUNE,
  nullptr, nullptr, r2d_rad_scatter_rows_bf16, nullptr, nullptr, nullptr,
  r2d_shape_scatter_rows_bf16 },

{ "cast_bf16_bf16", "cast", "elem",
  "y = x, bf16 to bf16 -- a strided row copy through libr2d's 2D copy",
  "any M and n; both row pitches are read off the operands, so a COLUMN SLICE of a wider "
  "destination is expressible and is what an intermediate-hidden-state tap writes into",
  "bf16 in, bf16 out, byte-for-byte",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cCastBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_cast, nullptr, nullptr, nullptr,
  r2d_shape_cast },

{ "cast_f32_f32", "cast", "elem",
  "y = x, f32 to f32 -- a strided row copy through libr2d's 2D copy",
  "any M and n; both row pitches are read off the operands",
  "f32 in, f32 out, byte-for-byte",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cCastF32), NOTUNE,
  nullptr, nullptr, r2d_rad_cast, nullptr, nullptr, nullptr,
  r2d_shape_cast },

{ "rmsnorm_bf16", "rmsnorm", "norm",
  "root-mean-square norm with a gain, two passes over the row",
  "any n; the sum of squares accumulates in f32 and only the store narrows",
  "bf16 y, x bf16 or (with a gain) f32, bf16 or f32 gain, fp32 reduction",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_rmsnorm, nullptr, nullptr, nullptr,
  r2d_shape_rmsnorm },

/* The same norm under libr4d's op name for its short-row form (a wave a row at n <= 256 and 1024
 * rows or more). libr2d runs rmsnorm_bf16's launch: the op is defined as rmsnorm's bytes, and
 * the short-row form is libr4d's measurement, not re-made on gfx1151. */
{ "rmsnorm_rows_bf16", "rmsnorm_rows", "norm",
  "root-mean-square norm with a gain: rmsnorm_bf16's launch (libr4d's short-row form not ported)",
  "any n; byte-identical to rmsnorm",
  "bf16 y, x bf16 or (with a gain) f32, bf16 or f32 gain, fp32 reduction",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_rmsnorm_rows, nullptr, nullptr, nullptr,
  r2d_shape_rmsnorm },

{ "rmsnorm_p_bf16", "rmsnorm_p", "norm",
  "weightless root-mean-square norm (no gain), two passes over the row",
  "any n; the sum of squares accumulates in f32 and only the store narrows",
  "bf16 x / y, fp32 reduction",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_rmsnorm_p, nullptr, nullptr, nullptr,
  r2d_shape_unary },








{ "gemm_bf16_nt_bias_tiled", "gemm_nt_bias", "gemm",
  "biased GEMM C = res + act(A @ W^T + bias) over 64-deep K tiles, the K tail staged as zeros, "
  "the activation and residual in the store: from 32 blocks of 128x128 the weight read straight "
  "into registers and the activation staged through LDS, below that both staged at 64x64",
  "any M, N; K a multiple of 8; A rows 16-byte aligned; `res` may be the output itself",
  "bf16 A / W / C / res, bf16 or f32 bias, fp32 accumulate, three RNE roundings in the store",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGemmBias), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_nt_bias, nullptr, nullptr, nullptr,
  r2d_shape_gemm_nt_bias },


{ "attn_dense_h64_f32", "attn_dense", "attn",
  "f32 causal encoder attention without a global score plane", "M <= 512, head_dim 64, gqa 1", "f32",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cEncoderAttn), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_h64_f32 },

{ "add_bf16", "add", "elem",
  "elementwise sum, with the one row-broadcast form; `div` divides the rounded sum",
  "any n; `b` with exactly n elements broadcasts along rows and nothing else does",
  "bf16 in and out, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_add, nullptr, nullptr, nullptr,
  r2d_shape_binary },

{ "add_f32", "add", "elem",
  "elementwise f32 sum, the same broadcast rule and `div`, flat over the extent so a narrow row "
  "over a million rows keeps every lane busy",
  "any M and n; `y` may be `a` (an in-place residual)",
  "f32 in and out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cF32Row), NOTUNE,
  nullptr, nullptr, r2d_rad_add, nullptr, nullptr, nullptr,
  r2d_shape_binary },

{ "mul_bf16", "mul", "elem",
  "elementwise product, with the one row-broadcast form",
  "any n; the same broadcast rule as add",
  "bf16 in and out, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_mul, nullptr, nullptr, nullptr,
  r2d_shape_binary },

{ "mul_weight_bf16", "mul_weight", "elem",
  "activation times a learned scalar or one-row gain",
  "any n; the weight is one element or exactly n",
  "bf16 in and out, a bf16 or f32 weight, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_mul_weight, nullptr, nullptr, nullptr,
  r2d_shape_mul_weight },

{ "mul_weight_f32", "mul_weight", "elem",
  "activation times a learned scalar or one-row gain into an f32 output (a layer scale on a "
  "branch joining an f32 residual)",
  "any n; the weight is one element or exactly n",
  "bf16 or f32 in, a bf16 or f32 weight, f32 out, the product rounded once",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cF32Row), NOTUNE,
  nullptr, nullptr, r2d_rad_mul_weight, nullptr, nullptr, nullptr,
  r2d_shape_mul_weight },

{ "fill_bf16", "fill", "elem",
  "constant fill, a row a workgroup",
  "any M, n; a row pitch is honoured",
  "bf16 out; the value rounds to nearest even once",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_fill, nullptr, nullptr, nullptr,
  r2d_shape_fill },

{ "fill_f32", "fill", "elem",
  "constant fill, a row a workgroup",
  "any M, n; a row pitch is honoured",
  "f32 out, the value exactly",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cF32Row), NOTUNE,
  nullptr, nullptr, r2d_rad_fill, nullptr, nullptr, nullptr,
  r2d_shape_fill },

{ "softmax2_f32", "softmax", "elem",
  "Max-subtracted softmax over two scores", "One thread per pitched row", "f32 in and out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cSoftmax2), NOTUNE,
  nullptr, nullptr, r2d_rad_softmax2, nullptr, nullptr, nullptr,
  r2d_shape_unary },

{ "sigmoid_bf16", "sigmoid", "elem",
  "logistic sigmoid, grid-strided over the whole extent",
  "any extent; contiguous in and out",
  "bf16 in and out, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_sigmoid, nullptr, nullptr, nullptr,
  r2d_shape_unary },

{ "logit_softcap_bf16", "logit_softcap", "elem",
   "cap * tanh(x / cap), the final-logit softcap, a row spread over up to 64 blocks",
   "any extent; contiguous in and out",
   "bf16 in and out, fp32 arithmetic",
   RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
   ROW(cBf16Row), NOTUNE,
   nullptr, nullptr, r2d_rad_logit_softcap, nullptr, nullptr, nullptr,
   r2d_shape_unary },

{ "logit_softcap_f32", "logit_softcap", "elem",
   "cap * tanh(x / cap), the final-logit softcap, a row spread over up to 64 blocks",
   "any extent; contiguous in and out",
   "f32 in and out — the 1.3.0 sampling chain carries the logits as f32 from the gemm",
   RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
   ROW(cF32Row), NOTUNE,
   nullptr, nullptr, r2d_rad_logit_softcap, nullptr, nullptr, nullptr,
   r2d_shape_unary },

{ "scale_bf16", "scale", "elem",
   "x * s, s a [1] weight broadcast over the whole extent, grid-strided",
   "any extent; contiguous in and out",
   "bf16 in and out, fp32 arithmetic, s f32 or bf16",
   RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
   ROW(cBf16Row), NOTUNE,
   nullptr, nullptr, r2d_rad_scale, nullptr, nullptr, nullptr,
   r2d_shape_scale },

{ "mla_attn_rows_bf16", "mla_attn", "attn", "row-tiled WMMA latent attention, one key load for 64 heads",
  "latent_dim=512, heads=64, block_size=4",
  "bf16 operands; FP32 probabilities via high/low BF16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY + 2, ROW(cMlaRows), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_attn_rows, r2d_rad_mla_attn_matrix_scratch, nullptr, nullptr,
  r2d_shape_mla_attn },
{ "mla_attn_matrix_bf16", "mla_attn", "attn", "head-tiled WMMA latent attention with FP32 softmax",
  "latent_dim=512, heads a multiple of 8 (heads%16==8 pairs two requests a tile), block_size=4",
  "bf16 operands; FP32 probabilities via high/low BF16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY + 1, ROW(cMlaMatrix), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_attn_matrix, r2d_rad_mla_attn_matrix_scratch, nullptr, nullptr,
  r2d_shape_mla_attn },
{ "mla_attn_bf16", "mla_attn", "attn", "absorbed MLA with a shared latent cache and split history",
  "latent_dim=512, heads<=64, block_size=4", "bf16 Q/cache/output, f32 softmax and partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaAttn), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_attn, r2d_rad_mla_attn_scratch, nullptr, nullptr,
  r2d_shape_mla_attn },

{ "mla_attn_rows_fp8kv", "mla_attn", "attn",
  "mla_attn_rows_bf16 over an E4M3 latent cache, each key decoded exactly to bf16 at the load",
  "latent_dim=512, heads=64, block_size=4",
  "bf16 Q/output, fp8-e4m3 cache at descale 1; FP32 probabilities via high/low BF16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY + 5, ROW(cMlaRowsFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_attn_rows_fp8kv, r2d_rad_mla_attn_matrix_scratch, nullptr,
  nullptr, r2d_shape_mla_attn },

{ "mla_attn_matrix_fp8kv", "mla_attn", "attn",
  "mla_attn_matrix_bf16 over an E4M3 latent cache, each key decoded exactly to bf16 at the load",
  "latent_dim=512, heads a multiple of 8 (heads%16==8 pairs two requests a tile), block_size=4",
  "bf16 Q/output, fp8-e4m3 cache at descale 1; FP32 probabilities via high/low BF16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY + 4, ROW(cMlaMatrixFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_attn_matrix_fp8kv, r2d_rad_mla_attn_matrix_scratch, nullptr,
  nullptr, r2d_shape_mla_attn },

{ "mla_attn_fp8kv", "mla_attn", "attn",
  "mla_attn_bf16 over an E4M3 latent cache, each key decoded exactly at the load",
  "latent_dim=512, heads<=64, block_size=4",
  "bf16 Q/output, fp8-e4m3 cache at descale 1, f32 softmax and partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY + 3, ROW(cMlaAttnFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_attn_fp8kv, r2d_rad_mla_attn_scratch, nullptr, nullptr,
  r2d_shape_mla_attn },
{ "gemm_fp8a8_f32scale", "gemm_nt_q", "gemm", "FP8 WMMA with canonical F32 block scales",
  "N and K multiples of 128; pitched activations and row-major weights", "E4M3 codes, F32 scales, BF16 output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cFp8F32Scale), NOTUNE,
  nullptr, nullptr, r2d_rad_fp8_f32scale, nullptr, r2d_layout_fp8_f32scale, nullptr,
  nullptr },
{ "moe_gemm_fp8a8_f32scale", "moe_gemm_q", "moe", "grouped FP8 WMMA with canonical F32 block scales",
  "equal parity widths; token/sorted activations; canonical pointer tables", "E4M3 codes, F32 scales, BF16 output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cFp8F32Scale), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_fp8_f32scale, nullptr, r2d_layout_fp8_f32scale, nullptr,
  nullptr },
{ "dsa_score_fp8", "dsa_score", "attn", "32-head FP8 WMMA index scoring over paged keys",
  "n=128, heads=32; ragged sequences and pitched tensors", "E4M3 codes, f32 scales and gates",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cDsaScore), NOTUNE,
  nullptr, nullptr, r2d_rad_dsa_score, nullptr, nullptr, nullptr,
  r2d_shape_dsa_score },

{ "mla_attn_paged_bf16", "mla_attn_paged", "attn",
  "dense causal latent attention with a rotary part, a wave a (row, head), split history",
  "latent_dim=512, rope_dim=64, heads<=64, block_size<=256; one page table a sequence",
  "bf16 Q/rotary/cache/gate/output, f32 softmax and partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaAttnPaged), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_attn_paged, r2d_rad_mla_attn_paged_scratch, nullptr, nullptr,
  r2d_shape_mla_attn_paged },
{ "mla_project_bf16", "mla_project", "attn", "per-head absorbed MLA projections",
  "head_dim 128 or 256, latent_dim=512; pitched tensors", "bf16 input, weights and output; fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMlaProject), NOTUNE,
  nullptr, nullptr, r2d_rad_mla_project, nullptr, nullptr, nullptr,
  r2d_shape_mla_project },
{ "gemm_nt_f32_bf16", "gemm_nt_f32", "gemm", "F32 routing and index gate projection",
  "N<=65536, K<=16384; pitched rows", "bf16 input, f32 or bf16 weights, f32 output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cGemmNtF32), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_nt_f32, nullptr, nullptr, nullptr,
  r2d_shape_gemm_nt_f32 },
{ "silu_mul_bf16", "silu_mul", "elem",
  "silu-gated product over a fused [M, 2n] gate_up",
  "any n; the gate is the first half",
  "bf16 in and out, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_silu_mul, nullptr, nullptr, nullptr,
  r2d_shape_silu_mul },
{ "ngram_ids_i32", "ngram_ids", "vocab",
  "PLE's hashed n-gram row ids with LDS table cache, fast mod and coalesced stores",
  "any heads and n-gram size up to 8; heads must divide into ngram-1 equal blocks",
  "i32 tokens and state, i64 multipliers and per-head vocab sizes and offsets",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNgramIds), NOTUNE,
  nullptr, nullptr, r2d_rad_ngram_ids, nullptr, nullptr, nullptr,
  nullptr },
/* attn_paged_rel (Inkling 2's attention, r2d_attn_rel.hip): head_dim 128 at gqa 1, 2, 3, 4 and 8,
 * bf16 or int8 cache, any window (0 is full) and causal or not. One entry per cache form picks the
 * kernel per launch: the WMMA prefill, the packed WMMA verify, the split-KV decode, or the generic
 * kernel for the shapes the others do not take. */
#define R2D_REL_ROW(G, KVN, KVS, C, KVDOC)                                                        \
{ "attn_rel_h128_gqa" #G "_" #KVN, "attn_paged_rel", "attn",                                       \
  "paged attention with a relative-position bias and a sink logit per row; a workgroup a (row, "  \
  "head) pair, one thread a dimension",                                                            \
  "head_dim 128, " #G " queries per kv head, paged block 16, any q_len, varlen, any window",       \
  "bf16 query, bf16 r, rel_proj and sinks, " KVDOC " kv cache, bf16 out, f32 math",               \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,                                                               \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r2d_rad_attn_rel_h128_##KVS, r2d_rad_attn_rel_scratch, nullptr, nullptr,   \
  r2d_shape_attn_paged_rel, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },
R2D_REL_ROW(1, bf16kv, bf16kv, cRelG1Bf16, "bf16")
R2D_REL_ROW(1, i8kv, i8kv, cRelG1I8, "int8 (an f16 scale of K and of V per token and head)")
R2D_REL_ROW(2, bf16kv, bf16kv, cRelG2Bf16, "bf16")
R2D_REL_ROW(2, i8kv, i8kv, cRelG2I8, "int8 (an f16 scale of K and of V per token and head)")
R2D_REL_ROW(3, bf16kv, bf16kv, cRelG3Bf16, "bf16")
R2D_REL_ROW(3, i8kv, i8kv, cRelG3I8, "int8 (an f16 scale of K and of V per token and head)")
R2D_REL_ROW(4, bf16kv, bf16kv, cRelG4Bf16, "bf16")
R2D_REL_ROW(4, i8kv, i8kv, cRelG4I8, "int8 (an f16 scale of K and of V per token and head)")
R2D_REL_ROW(8, bf16kv, bf16kv, cRelG8Bf16, "bf16")
R2D_REL_ROW(8, i8kv, i8kv, cRelG8I8, "int8 (an f16 scale of K and of V per token and head)")
#undef R2D_REL_ROW

{ "gelu_mul_bf16", "gelu_mul", "elem",
  "gelu-gated product over a fused [M, 2n] gate_up",
  "any n; the gate is the first half",
  "bf16 in and out, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cBf16Row), NOTUNE,
  nullptr, nullptr, r2d_rad_gelu_mul, nullptr, nullptr, nullptr,
  r2d_shape_silu_mul },


/* The same rotation under libr4d's op name for its per-angle form (one angle a (token, pair),
 * every head turned with it). libr2d runs rope_bf16's launch, the op being rope's bytes. */
{ "rope_rows_bf16", "rope_rows", "attn",
  "rotary embedding in place: rope_bf16's launch (libr4d's per-angle form not ported)",
  "the rope row's geometry",
  "bf16 qkv, i32 positions, fp32 angles through the accurate sincosf; byte-identical to rope",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRopeRow), NOTUNE,
  nullptr, nullptr, r2d_rad_rope_rows, nullptr, nullptr, nullptr,
  r2d_shape_rope },

{ "kv_store_bf16", "kv_store", "attn",
  "scatter k and v into the paged cache, one workgroup a token",
  "cache exactly [n_blocks, kv_heads, block_size, 2*head_dim]; a negative or out-of-range slot "
  "stores nothing",
  "bf16 k / v / cache, i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStore), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store, nullptr, nullptr, nullptr,
  r2d_shape_kv_store },

/* The write side of the fp8kv attention family. Four columns per thread, so head_dim must be a
 * multiple of 4. */
{ "kv_store_fp8", "kv_store", "attn",
  "scatter k and v into a paged E4M3 cache, one workgroup a token",
  "cache exactly [n_blocks, kv_heads, block_size, 2*head_dim]; head_dim a multiple of 4; a "
  "negative or out-of-range slot stores nothing",
  "bf16 k / v, fp8-e4m3 cache, i32 slot mapping, scalar k_scale / v_scale descales",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_fp8, nullptr, nullptr, nullptr,
  r2d_shape_kv_store },

{ "kv_store_i8", "kv_store", "attn",
  "scatter k and v into a paged int8 cache, one workgroup a token and head",
  "cache exactly [n_blocks, kv_heads, block_size, 2*head_dim+4]; head_dim a multiple of 4, at most "
  "1024; a negative or out-of-range slot stores nothing",
  "bf16 k / v, int8 K and V with one f16 scale each per token and head (the head's absmax / 127), "
  "i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreI8), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_i8, nullptr, nullptr, nullptr,
  nullptr },

{ "kv_store_i4r", "kv_store", "attn",
  "scatter k and v into a rotated int4 paged cache (abi/rad_kv_i4r.h), two waves per (token, head)",
  "cache exactly [n_blocks, kv_heads, block_size, head_dim+4]; head_dim 64, 128 or 256; a negative "
  "or out-of-range slot stores nothing",
  "bf16 k / v, rotated 4-bit midrise K and V with one f16 scale each per token and head, i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreI4r), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_i4r, nullptr, nullptr, nullptr,
  nullptr },

{ "kv_store_i6r", "kv_store", "attn",
  "scatter k and v into a rotated int6 paged cache (abi/rad_kv_i4r.h), two waves per (token, head)",
  "cache exactly [n_blocks, kv_heads, block_size, 3*head_dim/2+4]; head_dim 64, 128 or 256; a negative "
  "or out-of-range slot stores nothing",
  "bf16 k / v, rotated 6-bit midrise K and V with one f16 scale each per token and head, i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreI6r), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_i4r, nullptr, nullptr, nullptr,
  nullptr },

{ "kv_store_fp8v4", "kv_store", "attn",
  "scatter k and v into a paged fp8_v4 cache, one workgroup a token",
  "cache exactly [n_blocks, kv_heads, block_size, 25*head_dim/16]; head_dim a multiple of 32; a "
  "negative or out-of-range slot stores nothing",
  "bf16 k / v, E4M3 K and int4 V in groups of 32 with f16 scales, i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreFp8v4), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_fp8v4, nullptr, nullptr, nullptr,
  nullptr },

{ "kv_store_k6v4", "kv_store", "attn",
  "scatter k and v into a paged k6_v4 cache, one workgroup a token",
  "cache exactly [n_blocks, kv_heads, block_size, 22*head_dim/16]; head_dim a multiple of 32; a "
  "negative or out-of-range slot stores nothing",
  "bf16 k / v, int6 K and int4 V in groups of 32 with f16 scales, i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreK6v4), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_k6v4, nullptr, nullptr, nullptr,
  nullptr },

/* The store of a streamed KV group: the host mirror always, the ring slot when resident. One
 * workgroup a token, two destinations; the mirror's row pitch is the block's, so a token's bytes
 * land at the same offsets in both planes. */
{ "kv_store_streamed_fp8", "kv_store_streamed", "attn",
  "scatter k and v into the host mirror always and into the ring slot the residency map names",
  "cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror [blocks, the same row pitch]; "
  "head_dim a multiple of 4; a negative slot stores nothing",
  "bf16 k / v, E4M3 mirror and ring, i32 slot mapping and residency map, scalar descales",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreStreamedFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_streamed, nullptr, nullptr, nullptr,
  r2d_shape_kv_store_streamed },

/* The same store into a bf16 cache: the mirror and the ring hold the values themselves, as
 * kv_store_bf16 writes them, and every plane offset is two bytes wide. */
{ "kv_store_streamed_i8", "kv_store_streamed", "attn",
  "scatter k and v into the host mirror always and into the ring slot the residency map names",
  "cache exactly [slots, kv_heads, block_size, 2*head_dim+4], mirror [blocks, the same row pitch]; "
  "head_dim a multiple of 4, at most 1024; a negative slot stores nothing",
  "bf16 k / v, int8 mirror and ring (kv_store_i8's bytes), i32 slot mapping and residency map",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreStreamedI8), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_streamed, nullptr, nullptr, nullptr,
  nullptr },

{ "kv_store_streamed_i4r", "kv_store_streamed", "attn",
  "scatter k and v into the host mirror always and into the ring slot the residency map names",
  "cache exactly [slots, kv_heads, block_size, head_dim+4], mirror [blocks, the same row pitch]; "
  "head_dim 64, 128 or 256; a negative slot stores nothing",
  "bf16 k / v, rotated-int4 mirror and ring (kv_store_i4r's bytes), i32 slot mapping and residency map",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreI4r), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_streamed, nullptr, nullptr, nullptr,
  nullptr },

{ "kv_store_streamed_i6r", "kv_store_streamed", "attn",
  "scatter k and v into the host mirror always and into the ring slot the residency map names",
  "cache exactly [slots, kv_heads, block_size, 3*head_dim/2+4], mirror [blocks, the same row pitch]; "
  "head_dim 64, 128 or 256; a negative slot stores nothing",
  "bf16 k / v, rotated-int6 mirror and ring (kv_store_i6r's bytes), i32 slot mapping and residency map",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreI6r), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_streamed, nullptr, nullptr, nullptr,
  nullptr },

{ "kv_store_streamed_bf16", "kv_store_streamed", "attn",
  "scatter k and v into the host mirror always and into the ring slot the residency map names",
  "cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror [blocks, the same row pitch as "
  "bytes]; head_dim a multiple of 4; a negative slot stores nothing",
  "bf16 k / v, bf16 mirror and ring, i32 slot mapping and residency map",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cKvStoreStreamedBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_kv_store_streamed, nullptr, nullptr, nullptr,
  r2d_shape_kv_store_streamed },

{ "logits_gemm_bf16", "logits_gemm", "vocab",
  "the lm_head projection: C[M, n_vocab] f32 = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T",
  "any M and any vocabulary; n_embd a multiple of 8. One workgroup a vocabulary column",
  "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cLogitsGemm), NOTUNE,
  nullptr, nullptr, r2d_rad_logits_gemm, nullptr, nullptr, nullptr,
  r2d_shape_logits_gemm },

{ "logits_gemm_bf16_cols", "logits_gemm", "vocab",
  "logits_gemm_bf16 with a wave per four vocabulary columns: lane l runs that row's threads 32q + l "
  "in turn, so each column keeps its k chunks, lane butterfly and wave order",
  "any M and any vocabulary; n_embd 4096 exactly; the activation's row pitch whole 16 bytes",
  "bf16 x and lm_head, F32 LOGITS OUT, fp32 accumulate. BYTE-IDENTICAL to logits_gemm_bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LOGITS_COLS,
  ROW(cLogitsGemmCols), NOTUNE,
  nullptr, nullptr, r2d_rad_logits_gemm_cols, nullptr, nullptr, nullptr,
  r2d_shape_logits_gemm },

{ "logits_gemm_fp8", "logits_gemm", "vocab",
  "the lm_head projection over an fp8 head: C[M, n_vocab] f32 = x[M, n_embd] @ dequant(W)^T, "
  "one wave a vocabulary row, the row's own scales in its tail",
  "any M -- one pass to 32 rows, instantiated exactly to 8 and rounded up to a multiple of 4 above "
  "it, to 64 rows in four tiles a wave, to 128 in two M halves of four that share the staged head "
  "tile, then chunked by 128; n_embd a multiple of 128, which is the group the scales are taken over. The "
  "stored row is padded to 16 bytes so the uint4 load stays aligned at any such n_embd",
  "bf16 x, E4M3 head with a bf16 scale per 128x128 tile stored PER ROW, F32 LOGITS OUT, fp32 "
  "accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LOGITS_FP8,
  ROW(cLogitsGemmFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_logits_gemm_fp8, nullptr,
  r2d_rad_layout_fp8_logits, r2d_rad_relayout_fp8_logits,
  nullptr, r2d_rad_unrelayout_fp8_logits },

{ "logits_gemm_i8", "logits_gemm", "vocab",
  "logits_gemm_fp8 over an INT8 head: the same stored row and the same two forms, i8 codes and each "
  "row's own scales in its tail",
  "logits_gemm_fp8's: any M, n_embd a multiple of 128",
  "bf16 x, i8 head with a bf16 scale per ROW per 128 columns stored in the row's tail, F32 LOGITS "
  "OUT, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LOGITS_FP8,
  ROW(cLogitsGemmFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_logits_gemm_i8, nullptr,
  r2d_rad_layout_i8_logits, r2d_rad_relayout_i8_logits,
  nullptr, r2d_rad_unrelayout_i8_logits },

{ "logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
  "the vocabulary-weighted IQR head in one launch over every class: each block decodes its "
  "class's computed-trellis codes (the class's width) into int8 fragments through LDS and runs "
  "two int8 WMMA passes against the rotated activation's sixteen bits (hi and lo planes); up to 32 "
  "tokens into a staging plane in row order gathered through vrow, above that at each row's id",
  "any M (64 tokens a pass); n_embd a multiple of 256; each class a multiple of 256 rows",
  "bf16 x, rotated by fwht128 and quantised to 16 bits a (token, 128) in the call's scratch; "
  "classes of tcq_code=mad codes (2 to 7 bits, runs of 256 rows) under one f32 scale a row; F32 "
  "LOGITS OUT, int32 block sums folded in fp32",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LOGITS_FP8,
  ROW(cLogitsVocab), NOTUNE,
  nullptr, nullptr, r2d_rad_logits_gemm_vocab, r2d_rad_logits_gemm_vocab_scratch,
  r2d_rad_layout_iqr_vocab, r2d_rad_relayout_iqr_vocab,
  nullptr, r2d_rad_unrelayout_iqr_vocab },

{ "logits_gemm_iqr", "logits_gemm", "vocab",
  "logits_gemm_i8 over an IQR head kept at its codes' width: each lane's sixteen codes read at "
  "their width and looked up in the head's table by byte permutes, then the int8 head's matvec "
  "or WMMA tile",
  "logits_gemm_fp8's: any M, n_embd a multiple of 128",
  "bf16 x, an IQR head (r2d_iqr.h's lm form: 2- to 6-bit codes indexing an int8 table, a bf16 "
  "scale per ROW per 128 columns in the row's tail), F32 LOGITS OUT, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LOGITS_FP8,
  ROW(cLogitsGemmFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_logits_gemm_iqr, nullptr,
  r2d_rad_layout_iqr_logits, r2d_rad_relayout_iqr_logits,
  nullptr, r2d_rad_unrelayout_iqr_logits },

/* ---------------------------- the decomposed sampler chain (r2d_sample_stages_f32.hip) ------
 *
 * Distinct from sample_chain, which fuses temperature, softmax, top_k, top_p, min_p and the draw
 * in vLLM's fixed order and produces the speculative verify's outputs. These are the ops the core
 * composes per request, including stages the fused form lacks: penalties, DRY, a grammar bitmask,
 * locally-typical, XTC (spec §2.3: fusion is a selection).
 */















/* ---------------------------------------------------------------------------------- attention */
{ "attn_prefill_h256_gqa6_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_fp8, r2d_rad_attn_prefill_h256_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

/* Lossy: they match only a caller whose `prefill_fp8` accepts their legs. */
{ "attn_prefill_h256_gqa6_fp8kv_qk8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), Q.K^T as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query rounded to e4m3 after the scale, fp8-e4m3 kv cache with per-(seq,head) descales, "
  "bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillFp8Qk8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_fp8_qk8, r2d_rad_attn_prefill_h256_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa6_fp8kv_pv8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), P.V as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, probabilities rounded to e4m3, "
  "bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillFp8Pv8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_fp8_pv8, r2d_rad_attn_prefill_h256_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa6_fp8kv_qk8pv8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), Q.K^T and P.V as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query and probabilities rounded to e4m3, fp8-e4m3 kv cache with per-(seq,head) "
  "descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillFp8QkPv8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_fp8_qk8pv8, r2d_rad_attn_prefill_h256_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa6_fp8v4", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillFp8v4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_fp8v4, r2d_rad_attn_prefill_h256_v4_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_fp8v4_qk8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), Q.K^T as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query rounded to e4m3 after the scale, "
  "fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), "
  "K as e4m3 in LDS, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillFp8v4Qk8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_fp8v4_qk8, r2d_rad_attn_prefill_h256_v4_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_fp8v4_pv8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), P.V as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query, probabilities rounded to e4m3, "
  "fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), "
  "V as e4m3 in LDS, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillFp8v4Pv8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_fp8v4_pv8, r2d_rad_attn_prefill_h256_v4_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_fp8v4_qk8pv8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), Q.K^T and P.V as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query and probabilities rounded to e4m3, "
  "fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), "
  "K and V as e4m3 in LDS, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillFp8v4QkPv8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_fp8v4_qk8pv8, r2d_rad_attn_prefill_h256_v4_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_k6v4", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillK6v4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_k6v4, r2d_rad_attn_prefill_h256_k6_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_k6v4_qk8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), Q.K^T as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query rounded to e4m3 after the scale, "
  "k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), "
  "K as e4m3 in LDS, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillK6v4Qk8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_k6v4_qk8, r2d_rad_attn_prefill_h256_k6_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_k6v4_pv8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), P.V as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query, probabilities rounded to e4m3, "
  "k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), "
  "V as e4m3 in LDS, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillK6v4Pv8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_k6v4_pv8, r2d_rad_attn_prefill_h256_k6_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_k6v4_qk8pv8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill), Q.K^T and P.V as e4m3 WMMA",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query and probabilities rounded to e4m3, "
  "k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), "
  "K and V as e4m3 in LDS, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL_FP8,
  ROW(cAttnPrefillK6v4QkPv8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_k6v4_qk8pv8, r2d_rad_attn_prefill_h256_k6_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillI8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_i8, r2d_rad_attn_prefill_h256_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa6_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_bf16, r2d_rad_attn_prefill_h256_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa6_fp8kv", "attn_paged", "attn",
  "paged causal attention, split-KV (decode / speculative verify)",
  "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeFp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_fp8, r2d_rad_attn_decode_h256_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa6_fp8v4", "attn_paged", "attn",
  "paged causal attention, split-KV (decode / speculative verify)",
  "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeFp8v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_fp8v4, r2d_rad_attn_decode_h256_v4_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa6_k6v4", "attn_paged", "attn",
  "paged causal attention, split-KV (decode / speculative verify)",
  "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeK6v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_k6v4, r2d_rad_attn_decode_h256_k6_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa6_i8", "attn_paged", "attn",
  "paged causal attention, split-KV (decode / speculative verify)",
  "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeI8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_i8, r2d_rad_attn_decode_h256_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa6_bf16kv", "attn_paged", "attn",
  "paged causal attention, split-KV (decode / speculative verify)",
  "head_dim 256, 6 queries per kv head, paged block 16, q_len*gqa <= 64",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeBf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_bf16, r2d_rad_attn_decode_h256_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa4_fp8kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / draft block)",
  "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_fp8, r2d_rad_attn_decode_h128_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa4_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / draft block)",
  "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_i8, r2d_rad_attn_decode_h128_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa4_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / draft block)",
  "head_dim 128, 4 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_bf16, r2d_rad_attn_decode_h128_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa2_fp8kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 2 queries per kv head, paged block 16, varlen, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256Gqa2Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa2_fp8, nullptr, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa2_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 2 queries per kv head, paged block 16, varlen, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256Gqa2I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa2_i8, nullptr,
  nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa2_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 2 queries per kv head, paged block 16, varlen, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256Gqa2Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa2_bf16, nullptr, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa2_fp8kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256Gqa2Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa2_fp8, r2d_rad_attn_decode_h256_gqa2_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa2_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256Gqa2I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa2_i8, r2d_rad_attn_decode_h256_gqa2_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa2_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256Gqa2Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa2_bf16, r2d_rad_attn_decode_h256_gqa2_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa2w_fp8kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 2 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa2wFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa2w_fp8, r2d_rad_attn_prefill_h128_gqa2w_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa2w_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 2 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa2wI8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa2w_i8, r2d_rad_attn_prefill_h128_gqa2w_i8_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa2w_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 2 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa2wBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa2w_bf16, r2d_rad_attn_prefill_h128_gqa2w_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa2w_fp8kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the "
  "launch argument",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa2wFp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa2w_fp8, r2d_rad_attn_decode_h128_gqa2w_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa2w_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the "
  "launch argument",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa2wI8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa2w_i8, r2d_rad_attn_decode_h128_gqa2w_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa2w_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the "
  "launch argument",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa2wBf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa2w_bf16, r2d_rad_attn_decode_h128_gqa2w_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa8w_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa8wI8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa8w_i8, r2d_rad_attn_prefill_h128_gqa8w_i8_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa8w_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128Gqa8wBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa8w_bf16, r2d_rad_attn_prefill_h128_gqa8w_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa8w_i8", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the launch argument",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa8wI8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa8w_i8, r2d_rad_attn_decode_h128_gqa8w_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa8w_bf16kv", "attn_paged", "attn",
  "paged causal attention with a sliding window, split-KV (decode / verify)",
  "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, window >= 1 from the launch argument",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128Gqa8wBf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa8w_bf16, r2d_rad_attn_decode_h128_gqa8w_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },
/* The same decode under attn_paged_qrow, reading q at its own row pitch: Gemma 4 31B's sliding
 * layers read q in the fused q|k|v row. It outranks the windowed qrow rows (R2D_PRIO_ONLY) in its
 * band, as attn_paged's does, since it takes 0.26-0.71 of their time there; above q_len 32 the
 * windowed kernel serves the op alone. No opd_shape, as for every qrow row: libref has none. */
{ "attn_qrow_decode_h256_gqa2_fp8kv", "attn_paged_qrow", "attn",
  "paged attention reading q at its own row pitch, sliding window, split-KV (decode / verify)",
  "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query (any row pitch, a multiple of 4), fp8-e4m3 kv cache with per-(seq,head) descales, "
  "bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256Gqa2Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_qrow_decode_h256_gqa2_fp8,
  r2d_rad_attn_qrow_decode_h256_gqa2_scratch,
  nullptr, nullptr, nullptr },

{ "attn_qrow_decode_h256_gqa2_i8", "attn_paged_qrow", "attn",
  "paged attention reading q at its own row pitch, sliding window, split-KV (decode / verify)",
  "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), "
  "bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256Gqa2I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_qrow_decode_h256_gqa2_i8,
  r2d_rad_attn_qrow_decode_h256_gqa2_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_qrow_decode_h256_gqa2_bf16kv", "attn_paged_qrow", "attn",
  "paged attention reading q at its own row pitch, sliding window, split-KV (decode / verify)",
  "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, "
  "window taken from the launch argument (0 = full attention)",
  "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256Gqa2Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_qrow_decode_h256_gqa2_bf16,
  r2d_rad_attn_qrow_decode_h256_gqa2_scratch,
  nullptr, nullptr, nullptr },

{ "attn_qrow_tree_decode_h256_gqa2_i8", "attn_paged_qrow_tree", "attn",
  "paged attention over a tree verify, q at its own row pitch, sliding window, split-KV",
  "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, causal",
  "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), "
  "i32 parents, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnTreeDecodeH256Gqa2I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_qrow_tree_decode_h256_gqa2_i8,
  r2d_rad_attn_qrow_decode_h256_gqa2_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_qrow_tree_decode_h256_gqa2_bf16kv", "attn_paged_qrow_tree", "attn",
  "paged attention over a tree verify, q at its own row pitch, sliding window, split-KV",
  "head_dim 256, 2 queries per kv head, paged block 16, q_len*gqa <= 64, causal",
  "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, i32 parents, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnTreeDecodeH256Gqa2Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_qrow_tree_decode_h256_gqa2_bf16,
  r2d_rad_attn_qrow_decode_h256_gqa2_scratch,
  nullptr, nullptr, nullptr },

/* Head_dim 128 at gqa 8 under attn_paged_qrow (cAttnQrowH128G8Fp8 says why). */
{ "attn_qrow_h128_gqa8_fp8kv", "attn_paged_qrow", "attn",
  "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
  "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
  "bf16 query (any row pitch, a multiple of 4), fp8-e4m3 kv cache with per-(seq,head) descales, "
  "bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnQrowH128G8Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_qrow_h128_gqa8_fp8, r2d_rad_attn_qrow_h128_gqa8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_qrow_h128_gqa8_i8", "attn_paged_qrow", "attn",
  "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
  "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
  "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), "
  "bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnQrowH128G8I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_qrow_h128_gqa8_i8, r2d_rad_attn_qrow_h128_gqa8_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_qrow_h128_gqa8_bf16kv", "attn_paged_qrow", "attn",
  "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
  "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
  "bf16 query (any row pitch, a multiple of 4), bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnQrowH128G8Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_qrow_h128_gqa8_bf16, r2d_rad_attn_qrow_h128_gqa8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_prefill_h128_gqa1_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 1 query per kv head (plain MHA), paged block 16, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G1Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa1_fp8, r2d_rad_attn_prefill_h128_gqa1_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa1_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 1 query per kv head (plain MHA), paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G1I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa1_i8, r2d_rad_attn_prefill_h128_gqa1_i8_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa1_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 1 query per kv head (plain MHA), paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G1Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa1_bf16, r2d_rad_attn_prefill_h128_gqa1_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa1_fp8kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify)",
  "head_dim 128, 1 query per kv head (plain MHA), paged block 16, q_len <= 64, no window",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G1Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa1_fp8, r2d_rad_attn_decode_h128_gqa1_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa1_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify)",
  "head_dim 128, 1 query per kv head (plain MHA), paged block 16, q_len <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G1I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa1_i8, r2d_rad_attn_decode_h128_gqa1_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa1_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify)",
  "head_dim 128, 1 query per kv head (plain MHA), paged block 16, q_len <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G1Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa1_bf16, r2d_rad_attn_decode_h128_gqa1_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa8_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 16, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa8_fp8, r2d_rad_attn_prefill_h256_gqa8_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa8_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa8_bf16, r2d_rad_attn_prefill_h256_gqa8_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa8_fp8kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa8_fp8, r2d_rad_attn_decode_h256_gqa8_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa8_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa8_bf16, r2d_rad_attn_decode_h256_gqa8_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa4_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 16, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa4_fp8, r2d_rad_attn_prefill_h256_gqa4_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa4_i8, r2d_rad_attn_prefill_h256_gqa4_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_prefill_h256_gqa4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa4_bf16, r2d_rad_attn_prefill_h256_gqa4_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa4_fp8kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa4_fp8, r2d_rad_attn_decode_h256_gqa4_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa4_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa4_i8, r2d_rad_attn_decode_h256_gqa4_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa4_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa4_bf16, r2d_rad_attn_decode_h256_gqa4_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h64_gqa4_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 64, 4 queries per kv head, paged block 16, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH64G4Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h64_gqa4_fp8, r2d_rad_attn_prefill_h64_gqa4_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h64_gqa4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 64, 4 queries per kv head, paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH64G4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h64_gqa4_i8, r2d_rad_attn_prefill_h64_gqa4_i8_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h64_gqa4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 64, 4 queries per kv head, paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH64G4Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h64_gqa4_bf16, r2d_rad_attn_prefill_h64_gqa4_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

/* The windowed kernels (r2d_attn_paged_window.hip), under attn_paged and, with the same launches
 * and constraints, under attn_paged_qrow. The qrow rows have no opd_shape: libref has no row for
 * that op, and tests/r2d_emu's attention cases already take q as a pitched slice. */
#define R2D_WIN_ROW(HD, G, KVN, KVS, C, KVDOC)                                                    \
{ "attn_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged", "attn",                                   \
  "paged attention, any window, causal or not; split-KV with a merge where tiles are few",        \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r2d_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r2d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  r2d_shape_attn_paged },                                                                          \
{ "attn_qrow_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow", "attn",                                \
  "paged attention reading q at its own row pitch, any window, causal or not",                    \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r2d_rad_attn_window_h##HD##_gqa##G##_##KVS,                                   \
  r2d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
/* libr4d's bf16 / int8 pair at each geometry, and this library's E4M3 row after it where it has
 * one. */
#define R2D_WIN_PAIR(HD, GQ)                                                                       \
    R2D_WIN_ROW(HD, GQ, bf16kv, bf16, cWinH##HD##G##GQ##Bf16, "bf16")                              \
    R2D_WIN_ROW(HD, GQ, i8kv, i8, cWinH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
#define R2D_WIN_TRIPLE(HD, GQ)                                                                     \
    R2D_WIN_PAIR(HD, GQ)                                                                           \
    R2D_WIN_ROW(HD, GQ, fp8kv, fp8, cWinH##HD##G##GQ##Fp8, "fp8-e4m3 (per-(seq,head) descales)")
R2D_WIN_PAIR(64, 7)     /* Ming-3.0-tts's 14/2-head talker, vocoder and ref encoder */
R2D_WIN_TRIPLE(128, 1) R2D_WIN_TRIPLE(128, 4)
R2D_WIN_PAIR(128, 16)   /* Muse Glimmer's 32/2-head sliding layers */
R2D_WIN_TRIPLE(256, 1) R2D_WIN_TRIPLE(256, 2) R2D_WIN_TRIPLE(256, 4) R2D_WIN_TRIPLE(256, 8)
R2D_WIN_TRIPLE(512, 1) R2D_WIN_TRIPLE(512, 2) R2D_WIN_TRIPLE(512, 4) R2D_WIN_TRIPLE(512, 8)
R2D_WIN_PAIR(512, 16)
#undef R2D_WIN_TRIPLE
#undef R2D_WIN_PAIR
#undef R2D_WIN_ROW
/* attn_paged_sink: the windowed kernels with the sink folded in (LiLiCorr's drafter, h128 at gqa 16
 * to TP 2, gqa 8 at TP 4). */
#define R2D_WINSINK_ROW(HD, G, KVN, KVS, C, KVDOC)                                                \
{ "attn_window_sink_h" #HD "_gqa" #G "_" #KVN, "attn_paged_sink", "attn",                         \
  "paged attention with a sink logit a head, any window, causal or not; split-KV with a merge",   \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, f32 sinks, bf16 out, f32 partials",                             \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r2d_rad_attn_window_sink_h##HD##_gqa##G##_##KVS,                              \
  r2d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr,                                                                                \
  r2d_shape_attn_paged_sink },
R2D_WINSINK_ROW(128, 8, bf16kv, bf16, cWinH128G8Bf16, "bf16")
R2D_WINSINK_ROW(128, 8, i8kv, i8, cWinH128G8I8, "int8 (an f16 scale of K and of V per token and head)")
R2D_WINSINK_ROW(128, 16, bf16kv, bf16, cWinH128G16Bf16, "bf16")
R2D_WINSINK_ROW(128, 16, i8kv, i8, cWinH128G16I8, "int8 (an f16 scale of K and of V per token and head)")
#undef R2D_WINSINK_ROW

/* DSpark's shared-anchor mask is intentionally a distinct op/kernel family, not an accepted
 * `window` variation of attn_paged's per-query visibility. Its base/upper key bounds are tied to
 * the sequence's first query row. */
#define R2D_ANCHOR_ROW(HD, G, KVN, KVS, C, KVDOC)                                                 \
{ "attn_anchor_window_h" #HD "_gqa" #G "_" #KVN, "attn_paged_anchor_window", "attn",              \
  "paged attention with the first query row as the shared sliding-window anchor",                \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_WINDOW,                                                         \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r2d_rad_attn_anchor_window_h##HD##_gqa##G##_##KVS,                            \
  r2d_rad_attn_window_h##HD##_scratch, nullptr, nullptr, r2d_shape_attn_paged },
#define R2D_ANCHOR_PAIR(HD, GQ)                                                                   \
    R2D_ANCHOR_ROW(HD, GQ, bf16kv, bf16kv, cAnchorH##HD##G##GQ##Bf16, "bf16")                     \
    R2D_ANCHOR_ROW(HD, GQ, i8kv, i8kv, cAnchorH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
R2D_ANCHOR_PAIR(128, 1)
R2D_ANCHOR_PAIR(256, 1) R2D_ANCHOR_PAIR(256, 2) R2D_ANCHOR_PAIR(256, 4) R2D_ANCHOR_PAIR(256, 8)
R2D_ANCHOR_PAIR(512, 1) R2D_ANCHOR_PAIR(512, 2) R2D_ANCHOR_PAIR(512, 4) R2D_ANCHOR_PAIR(512, 8)
#undef R2D_ANCHOR_PAIR
#undef R2D_ANCHOR_ROW
/* ...and the same kernels under attn_paged_ahead and attn_paged_qrow_ahead, where the window
 * bounds the keys behind only. */
#define R2D_WIN_AHEAD_ROW(HD, G, KVN, KVS, C, KVDOC)                                              \
{ "attn_ahead_h" #HD "_gqa" #G "_" #KVN, "attn_paged_ahead", "attn",                              \
  "paged attention, non-causal, a window over the keys behind only",                             \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query, " KVDOC " kv cache, bf16 out, f32 partials",                                        \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r2d_rad_attn_window_ahead_h##HD##_gqa##G##_##KVS,                             \
  r2d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },                                                                     \
{ "attn_qrow_ahead_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow_ahead", "attn",                    \
  "paged attention reading q at its own row pitch, non-causal, a window over the keys behind only", \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, bf16 out, f32 partials",                        \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r2d_rad_attn_window_ahead_h##HD##_gqa##G##_##KVS,                             \
  r2d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
#define R2D_WIN_AHEAD_PAIR(HD, GQ)                                                                 \
    R2D_WIN_AHEAD_ROW(HD, GQ, bf16kv, bf16, cWinAheadH##HD##G##GQ##Bf16, "bf16")                   \
    R2D_WIN_AHEAD_ROW(HD, GQ, i8kv, i8, cWinAheadH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
R2D_WIN_AHEAD_PAIR(256, 1) R2D_WIN_AHEAD_PAIR(256, 2) R2D_WIN_AHEAD_PAIR(256, 4)
R2D_WIN_AHEAD_PAIR(256, 8)
#undef R2D_WIN_AHEAD_PAIR
#undef R2D_WIN_AHEAD_ROW

/* ...and under attn_paged_qrow_tree, the scalar kernel with a tree verify's mask (the launch
 * refuses a non-causal one and never takes the WMMA kernel). */
#define R2D_WIN_TREE_ROW(HD, G, KVN, KVS, C, KVDOC)                                               \
{ "attn_qrow_tree_h" #HD "_gqa" #G "_" #KVN, "attn_paged_qrow_tree", "attn",                      \
  "paged attention over a tree verify, q at its own row pitch, any window, causal",               \
  "head_dim " #HD ", " #G " queries per kv head, paged block 16, any q_len, varlen",              \
  "bf16 query (any row pitch), " KVDOC " kv cache, i32 parents, bf16 out, f32 partials",          \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,                                                                \
  ROW(C), NOTUNE,                                                                                  \
  nullptr, nullptr, r2d_rad_attn_window_tree_h##HD##_gqa##G##_##KVS,                              \
  r2d_rad_attn_window_h##HD##_scratch,                                                             \
  nullptr, nullptr, nullptr },
#define R2D_WIN_TREE_PAIR(HD, GQ)                                                                  \
    R2D_WIN_TREE_ROW(HD, GQ, bf16kv, bf16, cWinH##HD##G##GQ##Bf16, "bf16")                         \
    R2D_WIN_TREE_ROW(HD, GQ, i8kv, i8, cWinH##HD##G##GQ##I8, "int8 (an f16 scale of K and of V per token and head)")
R2D_WIN_TREE_PAIR(256, 1) R2D_WIN_TREE_PAIR(256, 2) R2D_WIN_TREE_PAIR(256, 4)
R2D_WIN_TREE_PAIR(256, 8) R2D_WIN_TREE_PAIR(512, 1) R2D_WIN_TREE_PAIR(512, 2)
R2D_WIN_TREE_PAIR(512, 4) R2D_WIN_TREE_PAIR(512, 8)
#undef R2D_WIN_TREE_PAIR
#undef R2D_WIN_TREE_ROW

{ "attn_prefill_h256_gqa12_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 12 queries per kv head, paged block 4, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G12Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa12_fp8, r2d_rad_attn_prefill_h256_gqa12_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa12_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 12 queries per kv head, paged block 4, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G12Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa12_bf16, r2d_rad_attn_prefill_h256_gqa12_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa12_fp8kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G12Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa12_fp8, r2d_rad_attn_decode_h256_gqa12_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

/* The same decode dispatch with gate_quant_fp8 as the merge's epilogue: two launches instead of
 * three. */
{ "attn_decode_gq_h256_gqa12_fp8kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa12_fp8kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, fp8-e4m3 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G12Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa12_fp8, r2d_rad_attn_decode_h256_gqa12_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_h256_gqa12_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G12Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa12_bf16, r2d_rad_attn_decode_h256_gqa12_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

/* The bf16 cache's decode with gate_quant_fp8 in the merge, as the fp8 cache's row above. */
{ "attn_decode_gq_h256_gqa12_bf16kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa12_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G12Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa12_bf16, r2d_rad_attn_decode_h256_gqa12_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa12_bf16kv", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa12_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G12Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa12_bf16, r2d_rad_attn_decode_h256_gqa12_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

/* The TP4 leg of Flash-Next's sparse attention: the gqa12 rows' kernels at the ratio a four-rank
 * world hands a rank (see cAttnPrefillH256G6Bs4Fp8). `gqa` is per rank, so world 2 resolves only
 * the gqa12 rows and world 4 only these. */
{ "attn_prefill_h256_gqa6_bs4_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 4, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G6Bs4Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa6_fp8, r2d_rad_attn_prefill_h256_gqa6_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa6_bs4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 4, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G6Bs4Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa6_bf16, r2d_rad_attn_prefill_h256_gqa6_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa6_bs4_fp8kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G6Bs4Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa6_fp8, r2d_rad_attn_decode_h256_gqa6_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h256_gqa6_bs4_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G6Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa6_bf16, r2d_rad_attn_decode_h256_gqa6_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

/* The TP4 leg's sparse decode with the gate and quantiser in the merge, as the gqa12 pair above. */
{ "attn_decode_gq_h256_gqa6_bs4_fp8kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa6_bs4_fp8kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, fp8-e4m3 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G6Bs4Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa6_fp8, r2d_rad_attn_decode_h256_gqa6_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_gq_h256_gqa6_bs4_bf16kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa6_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G6Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa6_bf16, r2d_rad_attn_decode_h256_gqa6_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa6_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa6_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G6Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa6_bf16, r2d_rad_attn_decode_h256_gqa6_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

/* The fp8_v4 and k6_v4 caches on Flash-Next's QSA layers: gqa12 at one and two ranks, gqa6 with
 * 4-token pages at four. A token's row is 400 bytes (E4M3 K, int4 V, f16 group scales) or 352
 * (int6 K, int4 V); the layouts are RAD_KVQ_*'s (abi/rad_builder.h). */
{ "attn_prefill_h256_gqa12_fp8v4", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 12 queries per kv head, paged block 4, varlen",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G12Fp8v4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa12_fp8v4, r2d_rad_attn_prefill_h256_gqa12_fp8v4_scratch, nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa12_fp8v4", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G12Fp8v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa12_fp8v4, r2d_rad_attn_decode_h256_gqa12_fp8v4_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa12_fp8v4", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa12_fp8v4's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G12Fp8v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa12_fp8v4, r2d_rad_attn_decode_h256_gqa12_fp8v4_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_prefill_h256_gqa12_k6v4", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 12 queries per kv head, paged block 4, varlen",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G12K6v4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa12_k6v4, r2d_rad_attn_prefill_h256_gqa12_k6v4_scratch, nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa12_k6v4", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G12K6v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa12_k6v4, r2d_rad_attn_decode_h256_gqa12_k6v4_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa12_k6v4", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa12_k6v4's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G12K6v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa12_k6v4, r2d_rad_attn_decode_h256_gqa12_k6v4_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_prefill_h256_gqa6_bs4_fp8v4", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 4, varlen",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G6Bs4Fp8v4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa6_fp8v4, r2d_rad_attn_prefill_h256_gqa6_fp8v4_scratch, nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa6_bs4_fp8v4", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G6Bs4Fp8v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa6_fp8v4, r2d_rad_attn_decode_h256_gqa6_fp8v4_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa6_bs4_fp8v4", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa6_bs4_fp8v4's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G6Bs4Fp8v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa6_fp8v4, r2d_rad_attn_decode_h256_gqa6_fp8v4_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_prefill_h256_gqa6_bs4_k6v4", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 4, varlen",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G6Bs4K6v4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa6_k6v4, r2d_rad_attn_prefill_h256_gqa6_k6v4_scratch, nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa6_bs4_k6v4", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G6Bs4K6v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa6_k6v4, r2d_rad_attn_decode_h256_gqa6_k6v4_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa6_bs4_k6v4", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa6_bs4_k6v4's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G6Bs4K6v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa6_k6v4, r2d_rad_attn_decode_h256_gqa6_k6v4_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_prefill_h256_gqa12_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 12 queries per kv head, paged block 4, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G12I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa12_i8, r2d_rad_attn_prefill_h256_gqa12_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa12_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 12 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G12I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa12_i8, r2d_rad_attn_decode_h256_gqa12_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa12_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa12_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G12I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa12_i8, r2d_rad_attn_decode_h256_gqa12_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa12_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa12_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G12I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa12_i8, r2d_rad_attn_decode_h256_gqa12_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa6_bs4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 6 queries per kv head, paged block 4, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G6Bs4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa6_i8, r2d_rad_attn_prefill_h256_gqa6_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa6_bs4_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 6 queries per kv head, paged block 4, q_len*gqa <= 96 (q_len <= 16), no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G6Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa6_i8, r2d_rad_attn_decode_h256_gqa6_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa6_bs4_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa6_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G6Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa6_i8, r2d_rad_attn_decode_h256_gqa6_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa6_bs4_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa6_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G6Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa6_i8, r2d_rad_attn_decode_h256_gqa6_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa2_bs4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 2 queries per kv head, paged block 4, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G2Bs4Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa2_bs4_bf16, r2d_rad_attn_prefill_h256_gqa2_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_h256_gqa2_bs4_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 2 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G2Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa2_bs4_bf16, r2d_rad_attn_decode_h256_gqa2_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_gq_h256_gqa2_bs4_bf16kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa2_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G2Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa2_bs4_bf16, r2d_rad_attn_decode_h256_gqa2_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa2_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa2_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G2Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa2_bs4_bf16, r2d_rad_attn_decode_h256_gqa2_bs4_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa2_bs4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 2 queries per kv head, paged block 4, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G2Bs4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa2_bs4_i8, r2d_rad_attn_prefill_h256_gqa2_bs4_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_h256_gqa2_bs4_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 2 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G2Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa2_bs4_i8, r2d_rad_attn_decode_h256_gqa2_bs4_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_gq_h256_gqa2_bs4_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa2_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G2Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa2_bs4_i8, r2d_rad_attn_decode_h256_gqa2_bs4_i8_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa2_bs4_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa2_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G2Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa2_bs4_i8, r2d_rad_attn_decode_h256_gqa2_bs4_i8_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa3_bs4_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 3 queries per kv head, paged block 4, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G3Bs4Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa3_bs4_fp8, r2d_rad_attn_prefill_h256_gqa3_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_prefill_h256_gqa3_bs4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 3 queries per kv head, paged block 4, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G3Bs4Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa3_bs4_bf16, r2d_rad_attn_prefill_h256_gqa3_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_h256_gqa3_bs4_fp8kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 3 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G3Bs4Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa3_bs4_fp8, r2d_rad_attn_decode_h256_gqa3_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_h256_gqa3_bs4_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 3 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G3Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa3_bs4_bf16, r2d_rad_attn_decode_h256_gqa3_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_gq_h256_gqa3_bs4_fp8kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa3_bs4_fp8kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, fp8-e4m3 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G3Bs4Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa3_bs4_fp8, r2d_rad_attn_decode_h256_gqa3_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_gq_h256_gqa3_bs4_bf16kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa3_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G3Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa3_bs4_bf16, r2d_rad_attn_decode_h256_gqa3_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa3_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa3_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G3Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa3_bs4_bf16, r2d_rad_attn_decode_h256_gqa3_bs4_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa3_bs4_fp8v4", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 3 queries per kv head, paged block 4, varlen",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G3Bs4Fp8v4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa3_bs4_fp8v4, r2d_rad_attn_prefill_h256_gqa3_bs4_fp8v4_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_h256_gqa3_bs4_fp8v4", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 3 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G3Bs4Fp8v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa3_bs4_fp8v4, r2d_rad_attn_decode_h256_gqa3_bs4_fp8v4_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_gq_h256_gqa3_bs4_fp8v4", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa3_bs4_fp8v4's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, fp8_v4 kv cache (E4M3 K, int4 V in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G3Bs4Fp8v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa3_bs4_fp8v4, r2d_rad_attn_decode_h256_gqa3_bs4_fp8v4_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_prefill_h256_gqa3_bs4_k6v4", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 3 queries per kv head, paged block 4, varlen",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G3Bs4K6v4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa3_bs4_k6v4, r2d_rad_attn_prefill_h256_gqa3_bs4_k6v4_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_h256_gqa3_bs4_k6v4", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 3 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G3Bs4K6v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa3_bs4_k6v4, r2d_rad_attn_decode_h256_gqa3_bs4_k6v4_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_gq_h256_gqa3_bs4_k6v4", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa3_bs4_k6v4's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, k6_v4 kv cache (int6 K, int4 V, each in groups of 32 with f16 scales), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G3Bs4K6v4), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa3_bs4_k6v4, r2d_rad_attn_decode_h256_gqa3_bs4_k6v4_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_prefill_h256_gqa3_bs4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 3 queries per kv head, paged block 4, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G3Bs4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa3_bs4_i8, r2d_rad_attn_prefill_h256_gqa3_bs4_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_h256_gqa3_bs4_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 3 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G3Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa3_bs4_i8, r2d_rad_attn_decode_h256_gqa3_bs4_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_gq_h256_gqa3_bs4_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa3_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G3Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa3_bs4_i8, r2d_rad_attn_decode_h256_gqa3_bs4_i8_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa3_bs4_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa3_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G3Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa3_bs4_i8, r2d_rad_attn_decode_h256_gqa3_bs4_i8_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa4_bs4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 4, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4Bs4Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa4_bs4_bf16, r2d_rad_attn_prefill_h256_gqa4_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_h256_gqa4_bs4_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa4_bs4_bf16, r2d_rad_attn_decode_h256_gqa4_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_gq_h256_gqa4_bs4_bf16kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa4_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa4_bs4_bf16, r2d_rad_attn_decode_h256_gqa4_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa4_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa4_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa4_bs4_bf16, r2d_rad_attn_decode_h256_gqa4_bs4_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa4_bs4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 4 queries per kv head, paged block 4, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G4Bs4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa4_bs4_i8, r2d_rad_attn_prefill_h256_gqa4_bs4_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_h256_gqa4_bs4_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 4 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G4Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa4_bs4_i8, r2d_rad_attn_decode_h256_gqa4_bs4_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_gq_h256_gqa4_bs4_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa4_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa4_bs4_i8, r2d_rad_attn_decode_h256_gqa4_bs4_i8_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa4_bs4_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa4_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G4Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa4_bs4_i8, r2d_rad_attn_decode_h256_gqa4_bs4_i8_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa8_bs4_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 4, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8Bs4Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa8_bs4_bf16, r2d_rad_attn_prefill_h256_gqa8_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_h256_gqa8_bs4_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa8_bs4_bf16, r2d_rad_attn_decode_h256_gqa8_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged },

{ "attn_decode_gq_h256_gqa8_bs4_bf16kv", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa8_bs4_bf16kv's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa8_bs4_bf16, r2d_rad_attn_decode_h256_gqa8_bs4_scratch,
  nullptr, nullptr, r2d_shape_attn_paged_gate_quant, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa8_bs4_bf16kv", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa8_bs4_bf16kv's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, bf16 kv cache, bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa8_bs4_bf16, r2d_rad_attn_decode_h256_gqa8_bs4_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa8_bs4_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 4, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8Bs4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa8_bs4_i8, r2d_rad_attn_prefill_h256_gqa8_bs4_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_h256_gqa8_bs4_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 4, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa8_bs4_i8, r2d_rad_attn_decode_h256_gqa8_bs4_i8_scratch,
  nullptr, nullptr, nullptr },

{ "attn_decode_gq_h256_gqa8_bs4_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa8_bs4_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa8_bs4_i8, r2d_rad_attn_decode_h256_gqa8_bs4_i8_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa8_bs4_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa8_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8Bs4I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa8_bs4_i8, r2d_rad_attn_decode_h256_gqa8_bs4_i8_scratch,
  nullptr, nullptr, nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

/* Rotated int4 (i4r) and int6 (i6r) paged attention rows at head_dim 256, block_size 4, GQA 4/6/8/12. */
#define R2D_ROT_ATTN_ROWS(ROWG, SYMG, CG, GSTR, tag, Tag, W)                                      \
{ "attn_prefill_h256_gqa" #ROWG "_" #tag, "attn_paged", "attn",                                   \
  "paged causal attention, query-tiled (prefill / chunked prefill)",                              \
  "head_dim 256, " GSTR " queries per kv head, paged block 4, varlen",                            \
  "bf16 query, " #tag " kv cache (rotated " W "-bit K and V, one f16 scale each per token and head), bf16 out", \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,                                                       \
  ROW(cAttnPrefillH256##CG##Tag), NOTUNE,                                                         \
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa##SYMG##_##tag,                                  \
  r2d_rad_attn_prefill_h256_gqa##SYMG##_##tag##_scratch, nullptr, nullptr, nullptr },             \
{ "attn_decode_h256_gqa" #ROWG "_" #tag, "attn_paged", "attn",                                    \
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",         \
  "head_dim 256, " GSTR " queries per kv head, paged block 4, q_len*gqa <= 64, no window",        \
  "bf16 query, " #tag " kv cache (rotated " W "-bit K and V, one f16 scale each per token and head), bf16 out, f16 partials", \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,                                                        \
  ROW(cAttnDecodeH256##CG##Tag), ROW(tAttnSplit), nullptr,                                        \
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa##SYMG##_##tag,                                   \
  r2d_rad_attn_decode_h256_gqa##SYMG##_##tag##_scratch, nullptr, nullptr, nullptr },              \
{ "attn_decode_gq_h256_gqa" #ROWG "_" #tag, "attn_paged_gate_quant", "attn",                      \
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",      \
  "attn_decode_h256_gqa" #ROWG "_" #tag "'s geometry; gate_quant_fp8 over the merged (token, head) rows: " \
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",\
  "bf16 query, " #tag " kv cache (rotated " W "-bit K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns", \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,                                                        \
  ROW(cAttnDecodeGqH256##CG##Tag), ROW(tAttnSplit), nullptr,                                      \
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa##SYMG##_##tag,                                \
  r2d_rad_attn_decode_h256_gqa##SYMG##_##tag##_scratch, nullptr, nullptr,                         \
  nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },                                             \
{ "attn_decode_ghq_h256_gqa" #ROWG "_" #tag, "attn_paged_gate_had_quant", "attn",                 \
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge", \
  "attn_decode_gq_h256_gqa" #ROWG "_" #tag "'s geometry; gate_had_quant_i8g over the merged (token, head) rows: " \
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",\
  "bf16 query, " #tag " kv cache (rotated " W "-bit K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns", \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,                                                        \
  ROW(cAttnDecodeGqH256##CG##Tag), ROW(tAttnSplit), nullptr,                                      \
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa##SYMG##_##tag,                               \
  r2d_rad_attn_decode_h256_gqa##SYMG##_##tag##_scratch, nullptr, nullptr,                         \
  nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },
R2D_ROT_ATTN_ROWS(12,    12,    G12,   "12", i4r, I4r, "4")
R2D_ROT_ATTN_ROWS(12,    12,    G12,   "12", i6r, I6r, "6")
R2D_ROT_ATTN_ROWS(6_bs4, 6,     G6Bs4, "6",  i4r, I4r, "4")
R2D_ROT_ATTN_ROWS(6_bs4, 6,     G6Bs4, "6",  i6r, I6r, "6")
R2D_ROT_ATTN_ROWS(3_bs4, 3_bs4, G3Bs4, "3",  i4r, I4r, "4")
R2D_ROT_ATTN_ROWS(3_bs4, 3_bs4, G3Bs4, "3",  i6r, I6r, "6")
R2D_ROT_ATTN_ROWS(4_bs4, 4_bs4, G4Bs4, "4",  i4r, I4r, "4")
R2D_ROT_ATTN_ROWS(4_bs4, 4_bs4, G4Bs4, "4",  i6r, I6r, "6")
R2D_ROT_ATTN_ROWS(8_bs4, 8_bs4, G8Bs4, "8",  i4r, I4r, "4")
R2D_ROT_ATTN_ROWS(8_bs4, 8_bs4, G8Bs4, "8",  i6r, I6r, "6")
#undef R2D_ROT_ATTN_ROWS

{ "attn_prefill_h256_gqa8_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 256, 8 queries per kv head, paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH256G8I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h256_gqa8_i8, r2d_rad_attn_prefill_h256_gqa8_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h256_gqa8_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 256, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH256G8I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h256_gqa8_i8, r2d_rad_attn_decode_h256_gqa8_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_gq_h256_gqa8_i8", "attn_paged_gate_quant", "attn",
  "paged split-KV decode attention with the output gate and the fp8 quantiser in the merge",
  "attn_decode_h256_gqa8_i8's geometry; gate_quant_fp8 over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, E4M3 codes with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_gq_h256_gqa8_i8, r2d_rad_attn_decode_h256_gqa8_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa8_i8", "attn_paged_gate_had_quant", "attn",
  "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
  "attn_decode_gq_h256_gqa8_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: "
  "sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeGqH256G8I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_ghq_h256_gqa8_i8, r2d_rad_attn_decode_h256_gqa8_i8_scratch,
  nullptr, nullptr,
  nullptr, nullptr, r2d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h128_gqa8_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 8 queries per kv head, paged block 16, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G8Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa8_fp8, r2d_rad_attn_prefill_h128_gqa8_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa8_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 8 queries per kv head, paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G8Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa8_bf16, r2d_rad_attn_prefill_h128_gqa8_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa8_fp8kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G8Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa8_fp8, r2d_rad_attn_decode_h128_gqa8_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa8_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G8Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa8_bf16, r2d_rad_attn_decode_h128_gqa8_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa8_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 8 queries per kv head, paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G8I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa8_i8, r2d_rad_attn_prefill_h128_gqa8_i8_scratch, nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa8_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G8I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa8_i8, r2d_rad_attn_decode_h128_gqa8_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa7_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 7 queries per kv head, paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G7I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa7_i8, r2d_rad_attn_prefill_h128_gqa7_i8_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa7_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 7 queries per kv head, paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G7Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa7_bf16, r2d_rad_attn_prefill_h128_gqa7_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa7_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 128, 7 queries per kv head, paged block 16, q_len*gqa <= 63, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G7I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa7_i8, r2d_rad_attn_decode_h128_gqa7_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa7_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
  "head_dim 128, 7 queries per kv head, paged block 16, q_len*gqa <= 63, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G7Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa7_bf16, r2d_rad_attn_decode_h128_gqa7_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa2_fp8kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 2 queries per kv head, paged block 16, varlen",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G2Fp8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa2_fp8, r2d_rad_attn_prefill_h128_gqa2_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa2_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 2 queries per kv head, paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G2I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa2_i8, r2d_rad_attn_prefill_h128_gqa2_i8_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa2_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 2 queries per kv head, paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G2Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa2_bf16, r2d_rad_attn_prefill_h128_gqa2_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa2_fp8kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify)",
  "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, fp8-e4m3 kv cache with per-(seq,head) descales, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G2Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa2_fp8, r2d_rad_attn_decode_h128_gqa2_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa2_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify)",
  "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G2I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa2_i8, r2d_rad_attn_decode_h128_gqa2_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa2_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify)",
  "head_dim 128, 2 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G2Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa2_bf16, r2d_rad_attn_decode_h128_gqa2_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_prefill_h128_gqa16_i8", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 16 queries per kv head, paged block 16, varlen",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G16I8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa16_i8, r2d_rad_attn_prefill_h128_gqa16_i8_scratch, nullptr, nullptr,
  nullptr },

{ "attn_prefill_h128_gqa16_bf16kv", "attn_paged", "attn",
  "paged causal attention, query-tiled (prefill / chunked prefill)",
  "head_dim 128, 16 queries per kv head, paged block 16, varlen",
  "bf16 query, bf16 kv cache, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_PREFILL,
  ROW(cAttnPrefillH128G16Bf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefill_h128_gqa16_bf16, r2d_rad_attn_prefill_h128_gqa16_scratch, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_decode_h128_gqa16_i8", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify)",
  "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 128, no window",
  "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G16I8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa16_i8, r2d_rad_attn_decode_h128_gqa16_i8_scratch,
  nullptr, nullptr,
  nullptr },

{ "attn_decode_h128_gqa16_bf16kv", "attn_paged", "attn",
  "paged attention, causal or not, split-KV (decode / speculative verify)",
  "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 128, no window",
  "bf16 query, bf16 kv cache, bf16 out, f16 partials",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_DECODE,
  ROW(cAttnDecodeH128G16Bf16), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r2d_rad_attn_decode_h128_gqa16_bf16, r2d_rad_attn_decode_h128_gqa16_scratch,
  nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_vit_h72_bf16", "attn_dense", "attn",
  "dense non-causal vision-encoder attention, varlen over images / windows",
  "head_dim 72 native (no padding to 128), multi-head (no GQA), contiguous q/k/v/o, "
  "one cu_seqlens segment per image",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnVit), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_vit },

{ "sam_attn_bf16", "sam_attn", "attn",
  "Unlimited-OCR's SAM tower attention: windowed tiles with a decomposed relative-position term",
  "head_dim 64; any grid, window and segment count (a segment is one grid_h*grid_w); q/k/v/out at "
  "their own row pitch (column slices of one fused projection); rel_pos tables of any row count "
  ">= 1 (a table that is not 2*tile-1 rows is linear-resampled on read)",
  "bf16 query / key / value / out and rel_pos tables, i32 cu_seqlens, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cSamAttn), NOTUNE,
  nullptr, nullptr, r2d_rad_sam_attn },

{ "attn_dense_h64_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window or "
  "blocks, or causal with an optional window behind",
  "head_dim 64, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a "
  "fused projection allowed)",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH64), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_rope_h64_bf16", "attn_dense_rope", "attn",
  "ds41_rope_rows on q and k, then bidirectional attn_dense within each segment, one block a "
  "(segment, head)",
  "head_dim 64, multi-head, segments of at most 8 rows (max_seqlen <= 8); q/k/v/o at their own "
  "token pitches (column slices of a fused projection allowed)",
  "bf16 query / key / value / out, f32 cos | sin plane, i32 positions; the rotated q and k "
  "rounded to bf16, fp32 scores and softmax in libref's order",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseRopeH64), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_rope_h64 },

{ "attn_window_small_h64_gqa7_bf16kv", "attn_paged", "attn",
  "paged attention over a short causal window: one block a (2 query positions, kv head), the "
  "window's keys staged in LDS, dot and value sums in key order; no split, no scratch",
  "head_dim 64, 7 queries per kv head, causal, window 1..93, paged block 16, any q_len, varlen",
  "bf16 query, bf16 kv cache, bf16 out, f32 scores",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ATTN_WINSMALL,
  ROW(cAttnWinSmallH64G7), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_window_small_h64_gqa7_bf16, nullptr, nullptr, nullptr,
  r2d_shape_attn_paged },

{ "attn_dense_h80_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window or "
  "blocks, or causal with an optional window behind",
  "head_dim 80, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a "
  "fused projection allowed)",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH80), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h96_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window or "
  "blocks, or causal with an optional window behind",
  "head_dim 96, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a "
  "fused projection allowed)",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH96), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h256_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window or "
  "blocks, or causal with an optional window behind",
  "head_dim 256, multi-head (no GQA), q/k/v/o at their own token pitches (column slices of a "
  "fused projection allowed), sequences past the small kernel's 32-row LDS bound",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH256G1), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h256_gqa2_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or "
  "causal with an optional window behind",
  "head_dim 256, two query heads a KV head in one workgroup, the key range cut to the window",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH256G2), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h256_gqa4_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or "
  "causal with an optional window behind",
  "head_dim 256, four query heads a KV head in one workgroup, the key range cut to the window",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH256G4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h256_gqa6_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or "
  "causal with an optional window behind",
  "head_dim 256, six query heads a KV head in one workgroup, the key range cut to the window",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH256G6), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h256_gqa8_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or "
  "causal with an optional window behind",
  "head_dim 256, eight query heads a KV head in one workgroup (a multiple of eight as several), "
  "the key range cut to the window",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH256G8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h512_gqa2_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or "
  "causal with an optional window behind",
  "head_dim 512 split across two waves, two query heads a KV head in one workgroup",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH512G2), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h512_gqa4_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or "
  "causal with an optional window behind",
  "head_dim 512 split across two waves, four query heads a KV head in one workgroup",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH512G4), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

{ "attn_dense_h512_gqa8_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens: bidirectional with an optional two-sided window, or "
  "causal with an optional window behind",
  "head_dim 512 split across two waves, eight query heads a KV head in one workgroup (a "
  "multiple of eight as several workgroups)",
  "bf16 query / key / value / out, f16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH512G8), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense },

/* -------------------------------------------------------------------------- gated delta net */
{ "gdn_chunk_scan_k128_v128_c64_bf16", "gdn_chunk_scan", "gdn",
  "gated delta net chunked scan: WY recompute, state recurrence and output in one kernel",
  "head_k 128, head_v 128, chunk 64, varlen, state resident in WMMA accumulators",
  "bf16 q/k/v/A, fp32 gate/beta, bf16 out; the state cache is f32 or f16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGdnChunkScan), NOTUNE,
  nullptr, nullptr, r2d_rad_gdn_chunk_scan, r2d_rad_gdn_chunk_scan_scratch },

/* Unvalidated: the DPP row_xmask exchanges in this translation unit (r2d_common.h r2d_xor_lane,
 * used by the conv) are compile-verified only, not measured or correctness-gated. */
{ "gdn_conv_prep_w4_h128_bf16", "gdn_conv_prep", "gdn",
  "gdn prefill preamble: causal conv + qkv split + qk l2norm + gating + per-chunk cumsum "
  "[UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
  "conv width 4, head_k/head_v 128, chunk 64, varlen, conv state read and rewritten in place",
  "bf16 x / weights / conv state / q,k,v out, fp32 a,b and gate/beta out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGdnConvPrep), NOTUNE,
  nullptr, nullptr, r2d_rad_gdn_conv_prep },

/* Unvalidated, as gdn_conv_prep above (same translation unit and exchanges). */
{ "gdn_conv_update_w4_h128_bf16", "gdn_conv_update", "gdn",
  "gdn decode conv: rolling speculative window over the conv state cache, writes q/k/v "
  "[UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
  "conv width 4, head_k/head_v 128, state cache width-1 + num_spec, read at accepted offset",
  "bf16 x / weights / conv state / q,k,v out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGdnConvUpdate), NOTUNE,
  nullptr, nullptr, r2d_rad_gdn_conv_update },

{ "gdn_kkt_solve_k128_c64_bf16", "gdn_kkt_solve", "gdn",
  "gdn chunk preamble: A = (I + strict_lower(diag(beta) K K^T e^dg))^-1, gram never in HBM",
  "head_k 128, chunk 64, varlen; one gram per k head, applied to every v head of the group",
  "bf16 k and A out, fp32 beta / gate / gram / inverse",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGdnKktSolve), NOTUNE,
  nullptr, nullptr, r2d_rad_gdn_kkt_solve },

/* Unvalidated: the DPP row_xmask exchanges here replace 408 ds_bpermute, several inside the token
 * loop on the dependency chain, and are not measured or correctness-gated. */
{ "gdn_recurrent_update_k128_v128_bf16_fp32state", "gdn_recurrent_update", "gdn",
  "gdn decode recurrent update: gating, qk l2norm, delta-rule state update, gated rms norm and "
  "output [UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
  "head_k 128, head_v 128, paged state, one state written per candidate token",
  "bf16 q/k/v and out, fp32 a,b; the state cache is f32 or f16 and the operand says which",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGdnRecurrentUpdate), NOTUNE,
  nullptr, nullptr, r2d_rad_gdn_recurrent_update },

{ "gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update", "gdn",
  "gdn decode: the recurrent update with gdn_conv_update folded into its prologue -- each "
  "workgroup convolves its key head's q and k and its value head's v into LDS, and the last "
  "workgroup of a key head to arrive rewrites that head's conv state",
  "head_k/head_v 128, conv width 4, a sequence's window at most 16 tokens, the fused row norm",
  "bf16 x / conv weights / conv state / a,b / out; the state cache is f32 or f16. "
  "Byte-identical to gdn_conv_update followed by gdn_recurrent_update",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGdnConvRecurrentUpdate), NOTUNE,
  nullptr, nullptr, r2d_rad_gdn_conv_recurrent_update, nullptr, nullptr, nullptr, nullptr,
  nullptr, r2d_fuse_gdn_conv_recurrent_update },

{ "gdn_conv_recurrent_update_had_k128_v128_bf16", "gdn_conv_recurrent_update_had", "gdn",
  "gdn_conv_recurrent_update_k128_v128_bf16 followed by had_quant_act_i8g over its bf16 `o`, two "
  "launches behind one op (libr4d folds the quantiser into the update's epilogue)",
  "as gdn_conv_recurrent_update_k128_v128_bf16; int8 codes at group 128, or 256 for IQ8R's "
  "(one scale per two value heads, had_quant_act_iq8r's)",
  "as gdn_conv_recurrent_update_k128_v128_bf16, the codes had_quant_act_i8g's over `o`: the "
  "pair's bytes by construction",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGdnConvRecurrentUpdate), NOTUNE,
  nullptr, nullptr, r2d_rad_gdn_conv_recurrent_update_had },


/* ---------------------------------------------------------------- the gated residual --------
 * r2d_hc_bf16.hip. Three rows; the read is two launches behind one entry point, because `x`
 * depends on every column of the low-rank waist and the kernel boundary is the grid-wide
 * barrier. */
{ "hc_enter_bf16", "hc_enter", "norm",
  "hc identical copies of x into the wide residual stream",
  "any M, any n, hc 2..8",
  "bf16 in and out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcPlain), NOTUNE,
  nullptr, nullptr, r2d_rad_hc_enter, nullptr, nullptr, nullptr,
  r2d_shape_hc_enter },

{ "hc_write_bf16", "hc_write", "norm",
  "h[s] += inj[s] * y, in place on the unnormed stream",
  "any M, any n, hc 2..8",
  "bf16 throughout",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcPlain), NOTUNE,
  nullptr, nullptr, r2d_rad_hc_write, nullptr, nullptr, nullptr,
  r2d_shape_hc_write },

{ "hc_project_bf16", "hc_project", "norm",
  "control vector: project (on > 0) or add (on < 0) over hc streams",
  "any M, any n, hc 1..8",
  "bf16 stream, f32 direction, i32 switch",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcProject), NOTUNE,
  nullptr, nullptr, r2d_rad_hc_project, nullptr, nullptr, nullptr,
  r2d_shape_hc_project, nullptr, nullptr,
  RAD_KERNEL_CAP_CVEC_ROW_OFFSET | RAD_KERNEL_CAP_CVEC_ADD },

{ "mtp_enter_bf16", "mtp_enter", "norm",
  "MTP head entry: two norms, a per-sub-stream fc and one broadcast fc",
  "any M, n 128..5734, hc 2..4",
  "bf16 activations and fc, f32 gains",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMtpEnter), NOTUNE,
  nullptr, nullptr, r2d_rad_mtp_enter, r2d_rad_mtp_enter_scratch, nullptr, nullptr,
  r2d_shape_mtp_enter },

{ "mtp_enter_e4m3", "mtp_enter", "norm",
  "the MTP head's entry with fc_hidden and fc_embedding stored as E4M3 rows: half the bytes of the "
  "two square matrices every draft round reads",
  "any M, n a multiple of 128 up to 5734, hc 2..4",
  "bf16 activations, E4M3 fc rows with f32 128-column group scales in each row's tail, f32 gains",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMtpEnterE4m3), NOTUNE,
  nullptr, nullptr, r2d_rad_mtp_enter, r2d_rad_mtp_enter_scratch,
  r2d_rad_layout_mtp_e4m3, r2d_rad_relayout_mtp_e4m3,
  r2d_shape_mtp_enter, r2d_rad_unrelayout_mtp_e4m3 },

{ "hc_read_bf16", "hc_read", "norm",
  "grouped rmsnorm, the low-rank read gate, the stream mean, the per-branch write gains and the "
  "fp8 twin of the block input -- in two launches",
  "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
  "bf16 stream and mixing matrices, f32 gain, bf16 out, E4M3 + f32 scale for the optional twin",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcRead), NOTUNE,
  nullptr, nullptr, r2d_rad_hc_read, r2d_rad_hc_read_scratch, nullptr, nullptr,
  r2d_shape_hc_read },

{ "hc_read_e4m3", "hc_read", "norm",
  "hc_read with the two mixing matrices stored as E4M3 rows -- half their bytes, the largest "
  "weight stream a decode step reads after the experts -- in the same two launches",
  "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; "
  "group 0 or 128",
  "bf16 stream, E4M3 mixing matrices with f32 scales in each row (128-column groups for "
  "mix_down, a quarter row for mix_up), f32 gain, bf16 out, E4M3 + f32 scale for the twin",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcReadE4m3), NOTUNE,
  r2d_rad_hc_read_init, r2d_rad_hc_read_fini, r2d_rad_hc_read, r2d_rad_hc_read_scratch,
  r2d_rad_layout_hc_e4m3, r2d_rad_relayout_hc_e4m3,
  r2d_shape_hc_read, r2d_rad_unrelayout_hc_e4m3 },

{ "hc_write_read_bf16", "hc_write_read", "norm",
  "the previous connection's hc_write folded into hc_read_bf16's first launch: one launch fewer a connection at decode",
  "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
  "as hc_read_bf16, plus bf16 inj_prev",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcRead), NOTUNE,
  nullptr, nullptr, r2d_rad_hc_write_read, r2d_rad_hc_read_scratch, nullptr, nullptr,
  r2d_shape_hc_write_read },

{ "hc_write_read_e4m3", "hc_write_read", "norm",
  "the previous connection's hc_write folded into hc_read_e4m3's first launch: one launch fewer a connection at decode",
  "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
  "as hc_read_e4m3, plus bf16 inj_prev",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcReadE4m3), NOTUNE,
  r2d_rad_hc_read_init, r2d_rad_hc_read_fini, r2d_rad_hc_write_read, r2d_rad_hc_read_scratch,
  r2d_rad_layout_hc_e4m3, r2d_rad_relayout_hc_e4m3,
  r2d_shape_hc_write_read, r2d_rad_unrelayout_hc_e4m3 },

{ "hc_write_read_ar_e4m3", "hc_write_read_ar", "norm",
  "the four-rank exact decode write fused in front of hc_read_e4m3's normdec in one launch",
  "M 1..16; n 2048 or 2560; hc 4; lowrank 256 or 320; "
  "group 0 or 128; exact wire at four ranks, all peer-accessible",
  "as hc_read_e4m3, plus the exact four-rank all-reduce of x and bf16 inj_prev",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcWreadArE4m3), NOTUNE,
  r2d_rad_hc_wread_init, r2d_rad_hc_wread_fini, r2d_rad_hc_wread_ar, r2d_rad_hc_read_scratch,
  r2d_rad_layout_hc_e4m3, r2d_rad_relayout_hc_e4m3,
  r2d_shape_hc_write_read, r2d_rad_unrelayout_hc_e4m3 },

{ "hc_gather_write_read_ar_e4m3", "hc_gather_write_read_ar", "norm",
  "the four-rank exact decode gather+write fused in front of hc_read_e4m3's normdec in one launch",
  "M 1..16; n 2048 or 2560; hc 4; lowrank 256 or 320; "
  "group 0 or 128; top_k 1..64; exact wire at four ranks, all peer-accessible",
  "as hc_read_e4m3, plus MoE gather, exact four-rank all-reduce of x, and bf16 inj_prev",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHcGwreadArE4m3), NOTUNE,
  r2d_rad_hc_wread_init, r2d_rad_hc_wread_fini, r2d_rad_hc_gwread_ar, r2d_rad_hc_read_scratch,
  r2d_rad_layout_hc_e4m3, r2d_rad_relayout_hc_e4m3,
  r2d_shape_hc_gather_write_read, r2d_rad_unrelayout_hc_e4m3 },

{ "gdn_gated_rmsnorm_h128_bf16", "gdn_gated_rmsnorm", "gdn",
  "gated rms norm over a row: out = rms(x) . w . act(z), for the prefill path only",
  "128 channels per row, one wave per row; silu or sigmoid gate",
  "bf16 x / z / out, fp32 weight",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGdnGatedRmsNorm), NOTUNE,
  nullptr, nullptr, r2d_rad_gdn_gated_rmsnorm, nullptr, nullptr, nullptr,
  r2d_shape_gdn_gated_rmsnorm },

/* ---------------------------------------------------------------------------- all-reduce ----
 * The two-shot rows outrank the one-shots (see the all-reduce constraints above). */
{ "ar_twoshot_3rank_exact", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch, per-block pipelined "
  "handshake",
  "exactly 3 ranks, all peer-accessible; messages above "
  R2D_XSTR(R2D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shards as even as the word count "
  "allows (the first words % 3 take one more); shares the wide family's flag/seq/scratch set; in "
  "place; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks "
  "and to ar_oneshot_3rank_exact",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_TWOSHOT,
  ROW(cArTsExact3), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_twoshot_3rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_twoshot_4rank_exact", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch, per-block pipelined "
  "handshake",
  "exactly 4 ranks, all peer-accessible; messages above "
  R2D_XSTR(R2D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements, two hops; shares the wide family's "
  "flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_TWOSHOT,
  ROW(cArTsExact4), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_twoshot_4rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

/* The row above at `overlap` 1: the same entry point and the same arithmetic, a narrow launch
 * that leaves the CUs to the compute running beside it (tArTs4Lane). */
{ "ar_twoshot_4rank_exact_lane", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch; narrow launch beside "
  "compute",
  "exactly 4 ranks, all peer-accessible, overlap 1; messages above "
  R2D_XSTR(R2D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements; message must shard evenly over the ranks; "
  "in place; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks "
  "and to the wide row",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_TWOSHOT + 1,
  ROW(cArTsExact4Lane), ROW(tArTs4Lane), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_twoshot_4rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_twoshot_8rank_exact", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather over P2P IPC scratch, per-block pipelined "
  "handshake",
  "exactly 8 ranks, all peer-accessible; messages above "
  R2D_XSTR(R2D_AR_8RANK_ONESHOT_MAX_ELEMS) " elements, two hops; shares the wide family's "
  "flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_TWOSHOT,
  ROW(cArTsExact8), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_twoshot_8rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_gather_2rank", "all_gather", "ar",
  "all-gather, one-shot push over P2P IPC scratch, per-block flag handshake",
  "exactly 2 ranks, peer-accessible; y is [2 * numel] with rank r's input at r * numel; "
  "scratch sized by the full message; cudagraph-safe",
  "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the "
  "vocab-parallel sampler gathers survive intact",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArGather2), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_gather_2rank, nullptr, nullptr, nullptr,
  r2d_shape_all_gather },

{ "ar_gather_4rank", "all_gather", "ar",
  "all-gather, one-shot push over P2P IPC scratch, per-block handshake",
  "exactly 4 ranks, all peer-accessible; y is [4 * numel] with rank r's input at r * numel; one "
  "scratch slot per (parity, source rank); shares the wide family's flag/seq/scratch set; "
  "cudagraph-safe",
  "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the "
  "vocab-parallel sampler gathers survive intact",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArGather4), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_gather_4rank, nullptr, nullptr, nullptr,
  r2d_shape_all_gather },

{ "ar_gather_4rank_lane", "all_gather", "ar",
  "all-gather over P2P coarse scratch beside compute",
  "exactly 4 ranks, all peer-accessible, overlap 1; shares the wide family's flag/seq/scratch set",
  "exact copy",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT + 1,
  ROW(cArGather4Lane), ROW(tArTs4Lane), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_gather_4rank, nullptr, nullptr, nullptr,
  r2d_shape_all_gather },

{ "ar_gather_pack_4rank", "all_gather_pack", "ar",
  "packed multi-segment all-gather over P2P coarse scratch (1..6 segments, 1 barrier)",
  "exactly 4 ranks, all peer-accessible, coarse P2P; n_seg 1..6",
  "exact copy of each segment",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArGatherPack4), ROW(tAr), nullptr,
  r2d_rad_ar_coarse_init, r2d_rad_ar_fini, r2d_rad_ar_gather_pack_4rank, nullptr, nullptr, nullptr,
  r2d_shape_all_gather_pack },

{ "ar_gather_pack_4rank_lane", "all_gather_pack", "ar",
  "packed multi-segment all-gather over P2P coarse scratch beside compute",
  "exactly 4 ranks, all peer-accessible, coarse P2P, overlap 1; n_seg 1..6",
  "exact copy of each segment",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT + 1,
  ROW(cArGatherPack4Lane), ROW(tArTs4Lane), nullptr,
  r2d_rad_ar_coarse_init, r2d_rad_ar_fini, r2d_rad_ar_gather_pack_4rank, nullptr, nullptr, nullptr,
  r2d_shape_all_gather_pack },

{ "ar_rs_4rank_exact", "ar_reduce_scatter", "ar",
  "four-rank exact reduce-scatter using 12.125b/elem coded coarse shot-1",
  "exactly 4 ranks, all peer-accessible, coarse P2P; numel divisible by 256",
  "bf16 payload, fp32 accumulate in ascending rank order, bit-identical to exact two-shot",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_TWOSHOT,
  ROW(cArRsExact4), ROW(tAr), nullptr,
  r2d_rad_ar_coarse_init, r2d_rad_ar_fini, r2d_rad_ar_rs_4rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_ar_reduce_scatter },

{ "ar_rs_4rank_exact_lane", "ar_reduce_scatter", "ar",
  "four-rank exact reduce-scatter beside compute",
  "exactly 4 ranks, all peer-accessible, coarse P2P, overlap 1; numel divisible by 256",
  "bf16 payload, fp32 accumulate in ascending rank order, bit-identical to exact two-shot",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_TWOSHOT + 1,
  ROW(cArRsExact4Lane), ROW(tArTs4Lane), nullptr,
  r2d_rad_ar_coarse_init, r2d_rad_ar_fini, r2d_rad_ar_rs_4rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_ar_reduce_scatter },

{ "ar_gather_8rank", "all_gather", "ar",
  "all-gather, one-shot push over P2P IPC scratch, per-block handshake",
  "exactly 8 ranks, all peer-accessible; y is [8 * numel] with rank r's input at r * numel; one "
  "scratch slot per (parity, source rank); shares the wide family's flag/seq/scratch set; "
  "cudagraph-safe",
  "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the "
  "vocab-parallel sampler gathers survive intact",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArGather8), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_gather_8rank, nullptr, nullptr, nullptr,
  r2d_shape_all_gather },

{ "ar_oneshot_2rank_exact", "all_reduce", "ar",
  "all-reduce (sum), one-shot push over P2P IPC scratch",
  "exactly 2 ranks, peer-accessible; scratch sized by the full message; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArExact), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_oneshot_2rank_wht6", "all_reduce", "ar",
  "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy",
  "exactly 2 ranks, peer-accessible; groups of 64 elements; cudagraph-safe",
  "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArWht6), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

/* The two above at `overlap` 1: same entry points and arithmetic, with a launch that leaves the
 * CUs to the compute running beside it (tArLane). */
{ "ar_oneshot_2rank_exact_lane", "all_reduce", "ar",
  "all-reduce (sum), one-shot push over P2P IPC scratch, narrow launch beside compute",
  "exactly 2 ranks, peer-accessible, overlap 1; scratch sized by the full message; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks and to the wide row",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT + 1,
  ROW(cArExactLane), ROW(tArLane), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_oneshot_2rank_wht6_lane", "all_reduce", "ar",
  "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy; narrow launch "
  "beside compute",
  "exactly 2 ranks, peer-accessible, overlap 1; groups of 64 elements; cudagraph-safe",
  "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT + 1,
  ROW(cArWht6Lane), ROW(tArLane), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_gather_3rank", "all_gather", "ar",
  "all-gather, one-shot push over P2P IPC scratch, the wide family's per-block handshake",
  "exactly 3 ranks, all peer-accessible; y is [3 * numel] with rank r's input at r * numel, or "
  "row-interleaved [rows][3][row] when `row` is given; shares the wide family's "
  "flag/seq/scratch set; cudagraph-safe",
  "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the "
  "vocab-parallel sampler gathers survive intact",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArGather3), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_gather_3rank, nullptr, nullptr, nullptr,
  r2d_shape_all_gather },
{ "ar_oneshot_3rank_exact", "all_reduce", "ar",
  "all-reduce (sum), one-shot push over P2P IPC scratch, per-block handshake",
  "exactly 3 ranks, all peer-accessible; one scratch slot per (parity, source rank); in place; "
  "above " R2D_XSTR(R2D_AR_WIDE_ONESHOT_MAX_ELEMS) " elements ar_twoshot_3rank_exact outranks it; "
  "cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArExact3), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_oneshot_3rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },
{ "ar_oneshot_4rank_exact", "all_reduce", "ar",
  "all-reduce (sum), one-shot push over P2P IPC scratch, per-block handshake",
  "exactly 4 ranks, all peer-accessible; one scratch slot per (parity, source rank); in "
  "place; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArExact4), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_oneshot_4rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_oneshot_8rank_exact", "all_reduce", "ar",
  "all-reduce (sum), one-shot push over P2P IPC scratch, per-block handshake",
  "exactly 8 ranks, all peer-accessible; one scratch slot per (parity, source rank); in "
  "place; cudagraph-safe",
  "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArExact8), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_oneshot_8rank_exact, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_twoshot_3rank_ti8", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double "
  "quant, the owner storing the decode of its own words) -- lossy",
  "exactly 3 ranks, all peer-accessible; groups of 32, split over the shards as evenly as they "
  "divide (the first groups % 3 take one more); under min_bytes the exact one-shot; cudagraph-safe",
  "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in "
  "ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArTi8Ts3), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_twoshot_3rank_ti8, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_twoshot_4rank_ti8", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double "
  "quant, the owner storing the decode of its own words) -- lossy",
  "exactly 4 ranks, all peer-accessible; groups of 32 per shard (numel tiles 128); cudagraph-safe",
  "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in "
  "ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArTi8Ts4), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_twoshot_4rank_ti8, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

/* The row above at `overlap` 1: the same entry point and the same arithmetic, a launch that leaves
 * the CUs to the compute running beside it (tArTs4Lane). */
{ "ar_twoshot_4rank_ti8_lane", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather on the tiered-int8 wire -- lossy; narrow launch "
  "beside compute",
  "exactly 4 ranks, all peer-accessible, overlap 1; groups of 32 per shard (numel tiles 128); "
  "cudagraph-safe",
  "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in "
  "ascending rank order, bit-identical across ranks and to the wide row",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT + 1,
  ROW(cArTi8Ts4Lane), ROW(tArTs4Lane), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_twoshot_4rank_ti8, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

{ "ar_twoshot_8rank_ti8", "all_reduce", "ar",
  "all-reduce (sum), reduce-scatter + all-gather; both hops ride the tiered-int8 wire (double "
  "quant, the owner storing the decode of its own words) -- lossy",
  "exactly 8 ranks, all peer-accessible; groups of 32, split over the shards as evenly as they "
  "divide (the first groups % 8 take one more); under min_bytes or non-32-element multiples falls back to exact; cudagraph-safe",
  "bf16 / fp16 payload, int8 + fp16 scale + u32 record per group on the wire, fp32 accumulate in "
  "ascending rank order, bit-identical across ranks",
  RAD_DOMAIN_DEVICE, R2D_PRIO_AR_ONESHOT,
  ROW(cArTi8Ts8), ROW(tAr), nullptr,
  r2d_rad_ar_init, r2d_rad_ar_fini, r2d_rad_ar_twoshot_8rank_ti8, nullptr, nullptr, nullptr,
  r2d_shape_all_reduce },

/* ---------------------------------------------------------------------------------- GEMM ---- */
{ "gemm_bf16_nt_m16", "gemm_nt", "gemm",
  "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T, split-K reduced in LDS",
  "M <= 16; K divisible by SK and K/SK by 256; N, K otherwise runtime",
  "bf16 A / W / C, fp32 accumulate, deterministic reduction",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_M16,
  ROW(cGemmNt), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_bf16_m16, nullptr, nullptr, nullptr,
  r2d_shape_gemm_nt },

{ "gemm_bf16_nt_m64", "gemm_nt", "gemm",
  "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T with 16x16x16 WMMA, split-K reduced in LDS",
  "any M -- MT row tiles a block and grid.y covers the rest; K divisible by SK*16; N, K runtime",
  "bf16 A / W / C, fp32 accumulate, deterministic reduction",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNt64), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_bf16_m64, nullptr, nullptr, nullptr,
  r2d_shape_gemm_nt },

{ "gemm_bf16_nt_tiled", "gemm_nt", "gemm",
  "the same GEMM at prefill row counts: eight waves a block over an LDS-staged 64-deep K tile, "
  "the next tile prefetched in registers while the current one is computed",
  "M > 64; N >= 64; K a multiple of 64; fragment rows past M or N clamped, never stored",
  "bf16 A / W / C, fp32 accumulate. BYTE-IDENTICAL to gemm_bf16_nt_m64: the same WMMA sequence "
  "a tile and the same split count, the slices summed in the same order from 0.f",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_BF16_TILED,
  ROW(cGemmNtTiled), ROW(tGemmBf16Tiled), nullptr,
  nullptr, nullptr, r2d_rad_gemm_bf16_tiled, nullptr, nullptr, nullptr,
  r2d_shape_gemm_nt },

{ "gemm_w4a16_nt_m64", "gemm_nt_q", "gemm",
  "skinny GEMM with a 4-bit weight, 16x16x16 WMMA, split-K reduced in LDS",
  "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order",
  "f16 A, 4-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW4), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_w4a16_m64, nullptr, r2d_rad_layout_w4, r2d_rad_relayout_w4,
  nullptr, r2d_rad_unrelayout_w4 },

{ "gemm_w5a16_nt_m64", "gemm_nt_q", "gemm",
  "skinny GEMM with a 5-bit asymmetric weight (ParoQuant int5), 16x16x16 f16 WMMA, split-K reduced "
  "in LDS; rows past 64 in chunks of 64, a partitioned weight (pb1/pb2) one launch a part",
  "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, a nibble "
  "plane then a fifth-bit plane",
  "f16 A (parts side by side), 5-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 "
  "accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW5), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_w5a16_m64, nullptr, r2d_rad_layout_w5, r2d_rad_relayout_w5,
  nullptr, r2d_rad_unrelayout_w5 },

{ "gemm_w4a16_asym_nt_m64", "gemm_nt_q", "gemm",
  "skinny GEMM with a 4-bit ASYMMETRIC weight (z-lab's ParoQuant int4), the 5-bit row's kernel with "
  "no fifth-bit plane; rows past 64 in chunks of 64, a partitioned weight (pb1/pb2) one launch a part",
  "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, unsigned nibbles",
  "f16 A (parts side by side), 4-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 "
  "accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW4Asym), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_w4a16asym_m64, nullptr, r2d_rad_layout_w4, r2d_rad_relayout_w4,
  nullptr, r2d_rad_unrelayout_w4 },

{ "gemm_w4a8i8_tiled", "gemm_nt_q", "gemm",
  "the 4-bit ASYMMETRIC weight x int8 activation GEMM for prefill row counts (z-lab's ParoQuant int4): "
  "int8 WMMA over (code - zero), the weight and activation scales folded per 128 of K",
  "N a multiple of 16; K a multiple of 128; the activation scale per (row, 128 of K); weight in the "
  "f16 kernel's fragment order; a partitioned weight (pb1/pb2) one launch a part",
  "I8 A (parts side by side) with an f32 scale per (row, part, 128), 4-bit W with an f16 scale and "
  "integer zero per 128 K, bf16 C, int32 accumulate per 128 of K",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW4A8I8), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_w4a8i8_tiled, r2d_rad_gemm_mxfp4a8_tiled_scratch,
  r2d_rad_layout_w4, r2d_rad_relayout_w4, nullptr, r2d_rad_unrelayout_w4 },

{ "gemm_w5a8i8_tiled", "gemm_nt_q", "gemm",
  "the 5-bit ASYMMETRIC weight x int8 activation GEMM for prefill row counts (ParoQuant int5): int8 "
  "WMMA over (code - zero), the weight and activation scales folded per 128 of K",
  "N a multiple of 16; K a multiple of 128; the activation scale per (row, 128 of K); weight in the "
  "int5 kernel's two planes (nibbles, then fifth bits); a partitioned weight (pb1/pb2) one launch a part",
  "I8 A (parts side by side) with an f32 scale per (row, part, 128), 5-bit W with an f16 scale and "
  "integer zero per 128 K, bf16 C, int32 accumulate per 128 of K",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW5A8I8), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_w5a8i8_tiled, r2d_rad_gemm_mxfp4a8_tiled_scratch,
  r2d_rad_layout_w5, r2d_rad_relayout_w5, nullptr, r2d_rad_unrelayout_w5 },

{ "gemm_w8a16_nt_m64", "gemm_nt_q", "gemm",
  "skinny GEMM with an 8-bit weight, 16x16x16 WMMA, split-K reduced in LDS",
  "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, "
  "one packed block per 32 K",
  "f16 A, 8-bit W with an f16 scale and integer zero per 128 K, bf16 C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW8), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_w8a16_m64, nullptr, r2d_rad_layout_w8a16,
  r2d_rad_relayout_w8a16 },

{ "gemm_w4a8_nt_m64", "gemm_nt_q", "gemm",
  "skinny GEMM with a 4-bit weight and an 8-bit activation, 16x16x16 int8 WMMA, split-K reduced "
  "in LDS. dtype w4a8_asym takes the asymmetric grid, which reads the nibble UNSIGNED and needs "
  "the a_sum operand",
  "M <= 64; N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order "
  "and SHARED byte for byte with gemm_w4a16_nt_m64; activation byte-shuffled inside each k step",
  "int8 A with an f32 per-row scale, 4-bit W with an f16 scale per 128 K, bf16 C, int32 "
  "accumulate per group",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW4A8), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_w4a8_m64, nullptr, r2d_rad_layout_w4, r2d_rad_relayout_w4,
  nullptr, r2d_rad_unrelayout_w4 },

/* ------------------------------------------------------------------------ block-scaled fp8
 *
 * These read block-scaled FP8 checkpoints as shipped: `<linear>.weight` F8_E4M3 [N][K] with
 * `<linear>.weight_scale_inv` BF16 on a [ceil(N/128)][ceil(K/128)] grid. No repacking or scale
 * conversion, so a .rad costs what the checkpoint does, instead of a bf16 dequantisation at twice
 * the weight bytes.
 */
{ "gemm_fp8a16_nt_m1", "gemm_nt_q", "gemm",
  "block-scaled FP8 matvec against the checkpoint's own weight bytes: one wave a row, 512 "
  "coalesced bytes a pass, RB rows a wave",
  "M <= 8 (libr2d's kMaxMt; one weight read serves all M rows); K a multiple of 128 (one scale "
  "per 128 columns, and a ragged last block reads past the plane); N runtime including a ragged "
  "wave",
  "bf16 A read DIRECTLY -- no quantise launch -- E4M3 W with a bf16 scale per 128x128 tile, bf16 "
  "C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_M16,
  ROW(cGemmNtFp8A16), ROW(tMv), nullptr,
  nullptr, nullptr, r2d_rad_gemm_fp8a16_m1, nullptr,
  r2d_rad_layout_fp8_rowmajor, nullptr,
  r2d_shape_gemm_nt_q },

{ "gemm_fp8a8_nt_m16", "gemm_nt_q", "gemm",
  "block-scaled FP8 W8A8 GEMM at the speculative-verify width: 16-wide token tiles, NT up to 4 of "
  "them, 16x16x16 fp8 WMMA, split-K over the caller's scratch",
  "M <= 64, libr2d's max_m: NT takes up to 4 tiles of 16. K a multiple of 128 -- the narrow tile "
  "stages a whole 256-byte cacheline a row, and a K that is not a multiple of 128 makes a split "
  "slice overrun its own end; N a multiple of 16, "
  "because the weight lands on the A operand and the epilogue transposes on the way out",
  "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 tile, bf16 C. "
  "The split-K finisher sums its planes in INDEX order, so a run repeats exactly; but the split "
  "COUNT is chosen from M, so the same row computed at M=1 and at M=8 is not bit-identical. That "
  "is why a speculative decode diverges from a non-speculative one on a near-tie. NOTHING PINS IT "
  "TODAY: --deterministic reaches placement and the sampler, not this kernel",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_M16,
  ROW(cGemmNtFp8A8M16), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_fp8a8_m16, r2d_rad_gemm_fp8a8_m16_scratch,
  r2d_rad_layout_fp8_block, r2d_rad_relayout_fp8_block,
  r2d_shape_gemm_nt_q, r2d_rad_unrelayout_fp8_block },

{ "gemm_fp8a8_gated_nt_m16", "gemm_nt_q_gated", "gemm",
  "the narrow fp8 GEMM with the SwiGLU and the fp8 quantiser folded into its epilogue: the block's "
  "waves split in half over the gate rows and the up rows, so a block emits one whole 128-column "
  "scale group and the quantiser's amax closes inside it",
  "M <= 64; K a multiple of 256 for the reason the ungated narrow row gives; N a multiple of 256, "
  "which is the fused width being a multiple of the 128-column scale group; act silu only",
  "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 tile, and the "
  "QUANTISER's outputs: E4M3 codes, an f32 scale per (row, 128 columns) and an optional bf16 "
  "product. Byte-identical to gemm_nt_q followed by gated_quant_fp8 -- the accumulator is rounded "
  "to bf16 before the gate and the multiply, and the amax is an fmaxf reduction, which is exact "
  "and order-free however it is regrouped across the waves",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGemmNtQGatedFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_fp8a8_gated_m16, r2d_rad_gemm_fp8a8_gated_m16_scratch,
  r2d_rad_layout_fp8_block, r2d_rad_relayout_fp8_block,
  r2d_shape_gemm_nt_q_gated, r2d_rad_unrelayout_fp8_block,
  /* The byte-identity claim above, as a chain of two rows of this plugin (r2d_fuse.cpp). */
  r2d_fuse_gemm_nt_q_gated },

{ "gemm_fp8a8_tiled", "gemm_nt_q", "gemm",
  "the same GEMM for prefill row counts: 128x128 tile, eight waves of 2 weight x 4 activation "
  "tiles, the weight read straight into registers and the activation staged through LDS, one K "
  "tile ahead; a lane stores eight consecutive columns of one row",
  "any M; K and N multiples of 128 -- the fold at the end of the K loop assumes a whole scale "
  "block, and the weight's block scale is read as one scalar for the block's 128 N rows",
  "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 tile, bf16 C; "
  "each 128-K block's product folded into the f32 accumulator with one fma",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_TILED,
  ROW(cGemmNtFp8A8Tiled), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_fp8a8_tiled, r2d_rad_gemm_fp8a8_tiled_scratch,
  r2d_rad_layout_fp8_block, r2d_rad_relayout_fp8_block,
  r2d_shape_gemm_nt_q, r2d_rad_unrelayout_fp8_block },

{ "gemm_fp8a8_bias_nt_m16", "gemm_nt_q_bias", "gemm",
  "the narrow block-scaled FP8 W8A8 GEMM with a bias per output column in its store: the "
  "unbiased narrow tile, never split, writing C at its own row pitch",
  "M <= 64 (the narrow tile's NT of up to 4); K a multiple of 128 and N of 16, the unbiased "
  "narrow row's band; C may be a column slice of a wider buffer",
  "E4M3 A with an f32 scale per (row, 128 K), E4M3 W with a bf16 scale per 128x128 tile, a bf16 "
  "bias added to the f32 accumulator before its one rounding, bf16 C",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGemmNtQBiasFp8A8M16), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_fp8a8_bias_m16, nullptr,
  r2d_rad_layout_fp8_block, r2d_rad_relayout_fp8_block,
  r2d_shape_gemm_nt_q_bias, r2d_rad_unrelayout_fp8_block },

{ "gemm_iqr_nt_m64", "gemm_nt_q", "gemm",
  "gemm_nt_q over an IQR weight (r2d_iqr.h) kept at its codes' width: at one to four tokens "
  "libr4d's GEMV, each lane's decoded values a sudot4 against the activation; above, a "
  "16-row weight tile a block decoded a 128-K unit at a time into gfx11 int8 fragments through the "
  "wave's LDS, against up to four 16-token tiles",
  "M <= 64; K a multiple of 256; N a multiple of 16, and of a trellis's run",
  "i8 A with an f32 scale per (row, 128 K), W the computed trellis under one f32 scale a row and a "
  "factor a 128-K block (IQR-V4's form), bf16 C; the product within f32 rounding",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_M16,
  ROW(cGemmNtIqrM64), NOTUNE,
  r2d_init_iqr_wcache, r2d_fini_iqr_wcache, r2d_rad_gemm_iqr_m64, r2d_rad_gemm_iqr_scratch,
  r2d_rad_layout_iqr, r2d_rad_relayout_iqr,
  nullptr, r2d_rad_unrelayout_iqr },

{ "gemm_iqr_multi_m4", "gemm_nt_q_multi", "gemm",
  "up to five gemm_iqr_nt_m64 GEMV tiles in one launch, a block a 16-row tile of one slice's "
  "weight; each slice's output is that linear's GEMV bytes",
  "M <= 4; K a multiple of 256; N0 a multiple of 16; group 128",
  "gemm_iqr_nt_m64's: i8 A with an f32 scale per (row, 128 K), IQR W, bf16 C",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGemmNtQMultiIqr), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_iqr_multi, nullptr,
  r2d_rad_layout_iqr_multi, r2d_rad_relayout_iqr_multi,
  nullptr, r2d_rad_unrelayout_iqr_multi },

{ "gemm_iqr_multi_tiled", "gemm_nt_q_multi", "gemm",
  "up to five prefill GEMMs over IQR weights in one launch: the 128x128x64 tile over every "
  "slice's column tiles",
  "M >= 5; K a multiple of 256; N0 a multiple of 128; group 128",
  "as gemm_iqr_tiled, each slice its own weight planes and output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_TILED,
  ROW(cGemmNtQMultiIqrTiled), NOTUNE,
  r2d_init_iqr_wcache, r2d_fini_iqr_wcache, r2d_rad_gemm_iqr_multi, r2d_rad_gemm_iqr_multi_scratch,
  r2d_rad_layout_iqr_multi, r2d_rad_relayout_iqr_multi,
  nullptr, r2d_rad_unrelayout_iqr_multi },

{ "gemm_iqr_gated", "gemm_nt_q_gated", "gemm",
  "gemm_iqr_nt_m64 over a gate_up weight into the op's scratch, then gated_had_quant_i8g over the "
  "product: two launches behind one op (libr4d folds the quantiser into the GEMM's epilogue)",
  "M <= 16; K a multiple of 256; N (gate rows then up rows) a multiple of 256, and of a trellis's "
  "run; act silu",
  "i8 A with an f32 scale per (row, 128 K), W an IQR form's codes (as gemm_iqr_nt_m64), int8 codes "
  "with an f32 scale per (row, 128) and an optional bf16 product: the pair's bytes by construction",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGemmNtQGatedIqr), NOTUNE,
  r2d_init_iqr_wcache, r2d_fini_iqr_wcache, r2d_rad_gemm_iqr_gated, r2d_rad_gemm_iqr_gated_scratch,
  r2d_rad_layout_iqr, r2d_rad_relayout_iqr, nullptr, r2d_rad_unrelayout_iqr },

{ "gemm_iqr_tiled", "gemm_nt_q", "gemm",
  "the prefill GEMM over an IQR weight: gemm_iqr_nt_m64's token tiles over every group of 64 "
  "tokens, each group decoding the weight unit again",
  "K a multiple of 256; N a multiple of 128, and of a trellis's run",
  "as gemm_iqr_nt_m64",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_TILED,
  ROW(cGemmNtIqrTiled), NOTUNE,
  r2d_init_iqr_wcache, r2d_fini_iqr_wcache, r2d_rad_gemm_iqr_tiled, r2d_rad_gemm_iqr_scratch,
  r2d_rad_layout_iqr, r2d_rad_relayout_iqr,
  nullptr, r2d_rad_unrelayout_iqr },

{ "gemm_i8a8_nt_m16", "gemm_nt_q", "gemm",
  "gemm_fp8a8_nt_m16 at INT8 codes: the same narrow tile, staging and split-K, with the iu8 WMMA "
  "for the fp8 one and the weight's scale per row",
  "the fp8 row's: M <= 64; K a multiple of 128; N a multiple of 16",
  "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C; "
  "int32 accumulation within a 128-K block, folded to f32 at its end. dtype i8a8h: the weight "
  "rotated by a 128-wide Hadamard, the 1/128 in its scale, against had_quant_act_i8g's activation",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_M16,
  ROW(cGemmNtI8A8M16), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_i8a8_m16, r2d_rad_gemm_i8a8_m16_scratch,
  r2d_rad_layout_i8_block, r2d_rad_relayout_i8_block,
  nullptr, r2d_rad_unrelayout_i8_block },

{ "gemm_i8a8_tiled", "gemm_nt_q", "gemm",
  "gemm_fp8a8_tiled at INT8 codes: the same 128x128 prefill tile, the iu8 WMMA for the fp8 one and "
  "the weight's scale per row, eight a lane a tile in the fold",
  "the fp8 row's: any M; K and N multiples of 128",
  "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C. "
  "dtype i8a8h: the weight rotated by a 128-wide Hadamard, the 1/128 in its scale, against "
  "had_quant_act_i8g's activation",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_TILED,
  ROW(cGemmNtI8A8Tiled), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_i8a8_tiled, nullptr,
  r2d_rad_layout_i8_block, r2d_rad_relayout_i8_block,
  nullptr, r2d_rad_unrelayout_i8_block },

{ "gemm_iq8r_nt_m16", "gemm_nt_q", "gemm",
  "gemm_i8a8_nt_m16 at IQ8R's group: one scale per 256 of K on both sides, so a wave's int32 sums "
  "run over two 128-K units and fold once",
  "M <= 64; K a multiple of 256; N a multiple of 16",
  "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, "
  "bf16 C; int32 accumulation within a 256-K block, folded to f32 at its end",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_M16,
  ROW(cGemmNtIq8rM16), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_i8a8_m16, r2d_rad_gemm_i8a8_m16_scratch,
  r2d_rad_layout_i8_block, r2d_rad_relayout_i8_block,
  nullptr, r2d_rad_unrelayout_i8_block },

{ "gemm_iq8r_tiled", "gemm_nt_q", "gemm",
  "gemm_i8a8_tiled at IQ8R's group: four staged 64-K tiles a scale block, one fold per 256 of K",
  "any M; K a multiple of 256; N a multiple of 128",
  "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, "
  "bf16 C",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_TILED,
  ROW(cGemmNtIq8rTiled), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_i8a8_tiled, nullptr,
  r2d_rad_layout_i8_block, r2d_rad_relayout_i8_block,
  nullptr, r2d_rad_unrelayout_i8_block },

{ "gemm_i8a8_rb8_tiled", "gemm_nt_q", "gemm",
  "gemm_i8a8_tiled at a weight scale constant over 8 rows: the plane holds each row's block value, "
  "so on gfx1151 the per-row tile's launch serves it unchanged",
  "the i8 row's, at w_rb a multiple of 8",
  "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per 8 ROWS per 128 K (each row "
  "of the plane holding its block's), bf16 C; dtype i8a8h as the i8 row",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_TILED + 1,
  ROW(cGemmNtI8A8Rb8Tiled), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_i8a8_rb8_tiled, nullptr,
  r2d_rad_layout_i8_block, r2d_rad_relayout_i8_block,
  nullptr, r2d_rad_unrelayout_i8_block },

{ "gemm_i8a8_rb32_tiled", "gemm_nt_q", "gemm",
  "gemm_i8a8_rb8_tiled at a weight scale per 32 rows: the per-row tile's launch, as rb8",
  "the i8 row's, at w_rb a multiple of 32",
  "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per 32 ROWS per 128 K (each "
  "row of the plane holding its block's), bf16 C; dtype i8a8h as the i8 row",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_FP8_TILED + 2,
  ROW(cGemmNtI8A8Rb32Tiled), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_i8a8_rb32_tiled, nullptr,
  r2d_rad_layout_i8_block, r2d_rad_relayout_i8_block,
  nullptr, r2d_rad_unrelayout_i8_block },

/* Band read off the entry point's own rejection tests, not a kernel-side row. */
{ "gemm_w8a8_nt_m64", "gemm_nt_q", "gemm",
  "skinny GEMM with an 8-bit weight and an 8-bit activation: the promoted linears of the INT4 "
  "target (every down_proj, the attention o_proj) and lm_head",
  "M <= 64; N a multiple of 16; K divisible by SK*128; same fragment order as the 4-bit kernel at "
  "twice the radix; f16-ONLY scale plane, no zero point",
  "int8 A with an f32 per-row scale, int8 W with an f16 scale per 128 K, bf16 C",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW8A8), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_w8a8_m64, nullptr, r2d_rad_layout_w8a8, r2d_rad_relayout_w8a8 },

{ "gemm_w2a8_nt", "gemm_nt_q", "gemm",
  "skinny GEMM with a 2-bit weight and an 8-bit activation -- the DFlash2 draft head",
  "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, one packed "
  "block per 128 K; activation and its group sums from quant_act_i8's asum form",
  "int8 A with an f32 per-row scale, UNSIGNED 2-bit W with an f16 scale and integer zero per "
  "128 K, bf16 C, int32 accumulate per group",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtW2A8), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_w2a8, nullptr, r2d_rad_layout_w2a8, r2d_rad_relayout_w2a8 },

{ "gemm_mxfp4a8_nt_m64", "gemm_nt_q", "gemm",
  "skinny GEMM with an OCP-MXFP4 weight and an fp8 activation, 16x16x16 fp8 WMMA",
  "M <= 64; N a multiple of 16; K divisible by SK*32; weight pre-permuted into fragment order "
  "(32 lanes x uint32 per n-tile/k-step), one E8M0 exponent per 32 K in [K/32][N] order, plus a "
  "per-row reference exponent",
  "e4m3 A with an f32 per-row scale, e2m1 W with an E8M0 scale per 32 K folded into the element "
  "against a per-row reference, bf16 C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_SKINNY,
  ROW(cGemmNtMxfp4A8), ROW(tGemmSkinny), r2d_tune_valid_gemm,
  nullptr, nullptr, r2d_rad_gemm_mxfp4a8_m64, r2d_rad_gemm_mxfp4a8_m64_scratch,
  r2d_rad_layout_mxfp4,
  r2d_rad_relayout_mxfp4 },

{ "gemm_mxfp4a8_gemv", "gemm_nt_q", "gemm",
  "the OCP-MXFP4 GEMM for ONE TO EIGHT rows: the weight streamed straight to registers and folded "
  "to e4m3 there, no LDS staging; WMMA when K is a multiple of 128, v_dot4 otherwise, chosen from "
  "K alone so a row's bits do not depend on M",
  "M <= 8; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, "
  "[K/32][N] E8M0 exponents and per-row reference exponent",
  "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded "
  "into the element against a per-row reference, bf16 C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_MXGEMV,
  ROW(cGemmMxfp4A8Gemv), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_mxfp4a8_gemv, r2d_rad_gemm_mxfp4a8_m64_scratch,
  r2d_rad_layout_mxfp4, r2d_rad_relayout_mxfp4 },

{ "gemm_mxfp4a8_gemv_wide", "gemm_nt_q", "gemm",
  "the gemv row's WMMA form at 9 to 64 rows: up to four 16-row tiles a wave over each weight word, "
  "so the weight streams once from DRAM to registers whatever the row count; no LDS staging",
  "9 <= M <= 64; K a multiple of 128; N a multiple of 16; the skinny kernel's fragment-order "
  "weight, [K/32][N] E8M0 exponents and per-row reference exponent",
  "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded "
  "into the element against a per-row reference, bf16 C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_MXGEMV,
  ROW(cGemmMxfp4A8GemvWide), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_mxfp4a8_gemv, r2d_rad_gemm_mxfp4a8_m64_scratch,
  r2d_rad_layout_mxfp4, r2d_rad_relayout_mxfp4 },

{ "gemm_mxfp4a8_gated_gemv", "gemm_nt_q_gated_mx", "gemm",
  "the gemv row's WMMA form over a gate_up weight with gated_quant_fp8's pass in its epilogue: a "
  "block per 16-column tile of the gated output, that form's eight K waves on the gate tile and "
  "eight on the up tile, the block's bf16 product and row amaxes in the op's scratch and the last "
  "of a 128-column group's blocks to arrive writing its codes and scales, so the [M, 2n] bf16 "
  "product is never written",
  "M <= 8; K a multiple of 128; N a multiple of 256 (the gated width a multiple of the 128-column "
  "scale group); act silu, or gelu_tanh without out_bf16; the skinny kernel's fragment-order weight, [K/32][N] E8M0 "
  "exponents and per-row reference exponent, gate rows then up rows",
  "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K, and the "
  "QUANTISER's outputs: E4M3 codes, an f32 scale per (row, 128 columns) and an optional bf16 "
  "product. Byte-identical to gemm_mxfp4a8_gemv followed by gated_quant_fp8 (silu), or by gelu_mul "
  "and quant_act_fp8 (gelu_tanh)",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGemmNtQGatedMx), NOTUNE,
  nullptr, nullptr, r2d_rad_gemm_mxfp4a8_gated, r2d_rad_gemm_mxfp4a8_gated_scratch,
  r2d_rad_layout_mxfp4_gated, r2d_rad_relayout_mxfp4_gated, nullptr, nullptr,
  /* The byte-identity claim above, as a chain of two rows of this plugin (r2d_fuse.cpp). */
  r2d_fuse_gemm_nt_q_gated_mx },

{ "gemm_mxfp4a8_decode", "gemm_nt_q", "gemm",
  "the OCP-MXFP4 GEMM for the DECODE band: split-K across workgroups with a fused last-arriver "
  "reduction, the weight unpacked through LDS, streaming weight loads",
  "M <= 128; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, "
  "[K/32][N] E8M0 exponents and per-row reference exponent; the split partial in the op's scratch",
  "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded "
  "into the element against a per-row reference, bf16 C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_MXDEC,
  ROW(cGemmMxfp4A8Decode), ROW(tGemmMxfp4Decode), nullptr,
  nullptr, nullptr, r2d_rad_gemm_mxfp4a8_decode, r2d_rad_gemm_mxfp4a8_decode_scratch,
  r2d_rad_layout_mxfp4, r2d_rad_relayout_mxfp4 },

{ "gemm_mxfp4a8_decode_shortk", "gemm_nt_q", "gemm",
  "the decode row's kernel at 33 to 64 rows of a wide, short weight (N >= 8192, K <= 2560), where "
  "its split-K beats gemv_wide, whose blocks there spend more on the cross-wave reduction than on "
  "the WMMAs",
  "33 <= M <= 64; 8192 <= N <= 36864, a multiple of 16; K <= 2560, a multiple of 64; the skinny "
  "kernel's fragment-order weight, [K/32][N] E8M0 exponents and per-row reference exponent; the "
  "split partial in the op's scratch",
  "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded "
  "into the element against a per-row reference, bf16 C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_MXDEC_SHORTK,
  ROW(cGemmMxfp4A8DecodeShortK), ROW(tGemmMxfp4Decode), nullptr,
  nullptr, nullptr, r2d_rad_gemm_mxfp4a8_decode, r2d_rad_gemm_mxfp4a8_decode_scratch,
  r2d_rad_layout_mxfp4, r2d_rad_relayout_mxfp4 },

{ "gemm_mxfp4a8_tiled", "gemm_nt_q", "gemm",
  "the OCP-MXFP4 GEMM tiled for PREFILL row counts: both operands staged through LDS as exact "
  "bf16 for a 128 x 128 block (64 x 64 on a small grid), the activation decoded once into the "
  "op's scratch when it fits, the weight unpacked once per block; byte-identical to "
  "gemm_mxfp4a8_nt_m64 at one split",
  "any M; N a multiple of 16; K a multiple of 64; the skinny kernel's fragment-order weight, "
  "[K/32][N] E8M0 exponents and per-row reference exponent; the decoded activation in the op's "
  "scratch (optional)",
  "e4m3 A with an f32 scale per row or per (row, 128), e2m1 W with an E8M0 scale per 32 K folded "
  "into the element against a per-row reference, bf16 C, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_TILED,
  ROW(cGemmMxfp4A8Tiled), ROW(tGemmMxfp4Tiled), nullptr,
  nullptr, nullptr, r2d_rad_gemm_mxfp4a8_tiled, r2d_rad_gemm_mxfp4a8_tiled_plane_scratch,
  r2d_rad_layout_mxfp4, r2d_rad_relayout_mxfp4 },

/* Band read off the entry point's own rejection tests. */
{ "gemm_w4a8_prefill", "gemm_nt_q", "gemm",
  "the 4-bit GEMM for PREFILL row counts, where the matrix pipe rather than the weight stream is "
  "the constraint: the activation is stored half-major in LDS so one ds_load_b128 fetches two k "
  "steps, and the group fold is plain v_fmac_f32 so the VOPD packer can pair it",
  "any M; N a multiple of the variant's BN (256 at the default); K a multiple of the scale group",
  "int8 A with an f32 per-row scale, signed 4-bit W with an f16 scale per 128 K, bf16 C",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_PREFILL,
  ROW(cGemmW4A8Prefill), ROW(tGemmPrefill), nullptr,
  nullptr, nullptr, r2d_rad_gemm_w4a8_prefill, nullptr, r2d_rad_layout_w4, r2d_rad_relayout_w4,
  nullptr, r2d_rad_unrelayout_w4 },

/* Band read off the entry point's own rejection tests. */
{ "gemm_w4a8_tiled", "gemm_nt_q", "gemm",
  "the 4-bit GEMM tiled for large M, where the skinny kernel gives a block 64 rows and so re-reads "
  "the weight M/64 times. dtype w4a8_asym takes the asymmetric grid and needs a_sum",
  "any M; N a multiple of 256; K a multiple of the scale group; same packed weight and same "
  "pre-shuffled activation as the skinny kernel",
  "int8 A with an f32 per-row scale, 4-bit W with an f16 scale per 128 K, bf16 C",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_TILED,
  ROW(cGemmW4A8Tiled), ROW(tGemmTiled), nullptr,
  nullptr, nullptr, r2d_rad_gemm_w4a8_tiled, nullptr, r2d_rad_layout_w4, r2d_rad_relayout_w4,
  nullptr, r2d_rad_unrelayout_w4 },

/* Band read off the entry point's own rejection tests. */
{ "gemm_w8a8_tiled", "gemm_nt_q", "gemm",
  "the 8-bit GEMM tiled for large M; inherits the 4-bit kernel's unpack-at-staging path, whose LDS "
  "buffer already holds bytes",
  "any M; N a multiple of 256; K a multiple of the scale group",
  "int8 A with an f32 per-row scale, int8 W with an f16 scale per 128 K, bf16 C",
  RAD_DOMAIN_DEVICE, R2D_PRIO_GEMM_TILED,
  ROW(cGemmW8A8Tiled), ROW(tGemmTiled), nullptr,
  nullptr, nullptr, r2d_rad_gemm_w8a8_tiled, nullptr, r2d_rad_layout_w8a8, r2d_rad_relayout_w8a8 },


{ "scale_rows_bf16", "scale_rows", "elem",
  "one scalar a row, optionally through a sigmoid, broadcast across the row",
  "any M and n; the scalar stream is [M] or [M, 1]",
  "bf16 in and out, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cScaleRows), NOTUNE,
  nullptr, nullptr, r2d_rad_scale_rows, nullptr, nullptr, nullptr,
  r2d_shape_scale_rows },


{ "router_sigmoid_topk_f32", "router_sigmoid_topk", "moe",
  "sigmoid correction-bias routing", "single group, experts <=512, top_k<=32",
  "f32 logits, bias and weights; i32 ids", RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRouterSigmoid), NOTUNE,
  nullptr, nullptr, r2d_rad_router_sigmoid_topk, nullptr, nullptr, nullptr,
  r2d_shape_router_sigmoid_topk },
{ "router_sigmoid_topk_scatter_f32", "router_sigmoid_topk_scatter", "moe",
  "sigmoid correction-bias routing, the stable counting sort and the ungated shared gate in one "
  "launch", "single group, experts <=512, top_k<=32, M*top_k<=1024",
  "f32 logits, bias and weights; i32 ids, sorted slots, offsets and counts; bf16 gate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRouterSigmoidScatter), NOTUNE,
  nullptr, nullptr, r2d_rad_router_sigmoid_topk_scatter, nullptr, nullptr, nullptr,
  r2d_shape_router_sigmoid_topk_scatter, nullptr,
  /* `router_sigmoid_topk` + `moe_scatter` (+ `fill` with the gate) (r2d_fuse.cpp). */
  r2d_fuse_router_sigmoid_topk_scatter },
{ "router_topk_bf16", "router_topk", "moe",
  "softmax over a row of expert logits and the exact top-k of it, one wave a row",
  "n_expert <= 512, top_k <= min(n_expert, 32); bf16 logits and weights, i32 ids",
  "bf16 in, bf16 weights + i32 expert ids out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRouterTopK), NOTUNE,
  nullptr, nullptr, r2d_rad_router_topk, nullptr, nullptr, nullptr,
  r2d_shape_router_topk },

{ "router_topk_scatter_bf16", "router_topk_scatter", "moe",
  "the router's top-k and the stable counting sort that follows it, in one launch",
  "n_expert <= 512, top_k <= min(n_expert, 32), and M*top_k <= 1024 so the sort is the "
  "single-workgroup form; bf16 logits and weights, i32 everything else",
  "bf16 in, bf16 weights + i32 ids, sorted slots, offsets and counts out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRouterTopK), NOTUNE,
  nullptr, nullptr, r2d_rad_router_topk_scatter, nullptr, nullptr, nullptr,
  r2d_shape_router_topk_scatter },

{ "router_gemm_topk_scatter_bf16", "router_gemm_topk_scatter", "moe",
  "the router GEMM, its top-k and the stable counting sort in one launch -- the last workgroup "
  "of the GEMM ranks -- and optionally the shared expert's one-column gate beside it",
  "M <= 64 and M*top_k <= 1024; n_expert <= 512, top_k <= min(n_expert, 32); K a multiple of "
  "16 times the split the bf16 skinny GEMM's law picks",
  "bf16 activation and weights, fp32 accumulate; bf16 logits, gate and weights, i32 ids, "
  "sorted slots, offsets and counts out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRouterGemmTopkScatter), NOTUNE,
  r2d_rad_router_gemm_topk_scatter_init, r2d_rad_router_gemm_topk_scatter_fini,
  r2d_rad_router_gemm_topk_scatter, nullptr, nullptr, nullptr,
  r2d_shape_router_gemm_topk_scatter },

{ "moe_scatter_i32", "moe_scatter", "moe",
  "a stable counting sort of the routing slots by expert, with the offsets and the histogram",
  "n_expert <= 256; one launch at M*top_k <= 1024 and four above it, and the four exist to keep "
  "the sort stable without an atomic deciding the order",
  "i32 throughout",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeScatter), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_scatter, r2d_rad_moe_scatter_scratch, nullptr, nullptr,
  r2d_shape_moe_scatter },

{ "moe_scatter_inv_i32", "moe_scatter_inv", "moe",
  "moe_scatter's stable counting sort, also writing every slot's row in the sort",
  "n_expert <= 512; one launch at M*top_k <= 1024 and three above it",
  "i32 throughout",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeScatter), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_scatter_inv, r2d_rad_moe_scatter_scratch, nullptr, nullptr,
  r2d_shape_moe_scatter_inv },

{ "moe_gemm_mxfp4a8", "moe_gemm_q", "moe",
  "canonical MXFP4 experts decoded in packed words into exact FP8 WMMA tiles, scales folded per 32 values",
  "K multiple 128, parity tables, token and sorted order, parts and narrower odd experts",
  "E2M1 and E8M0 weights, E4M3 activations and f32 scales, bf16 output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY, ROW(cMoeMx), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_mxfp4, nullptr, r2d_rad_layout_moe_mxfp4, nullptr,
  r2d_shape_moe_mxfp4 },

{ "moe_gemm_fp8a8", "moe_gemm_q", "moe",
  "the grouped block-scaled fp8 GEMM: one contiguous range of expert-sorted rows a block, looping "
  "over the experts that range covers",
  "N a multiple of 64, K a multiple of 128, group 128; 16-row tiles a run a block while runs "
  "average under a row and a half, 32-row tiles a run a block above, with the M tiles past a "
  "run skipped",
  "E4M3 activation with an f32 scale per 128 of K, E4M3 weight with a bf16 scale per 128x128 "
  "tile, bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmQ), NOTUNE,
  /* The row-major fp8 layout: the checkpoint's own bytes, shared with the fp8a16 matvec.
   * `moe_gemm_q` puts the weight at operand 2 and its scale at 3, as `gemm_nt_q` does, so the hook
   * needs no MoE arm. Not the dense fp8a8 GEMMs' fragment order: this kernel stages through LDS
   * because its rows are gathered, so a permutation buys nothing. rad-convert refuses a declared
   * fp8 weight with no layout hook, so the hook is what tells it the bytes are already right. */
  nullptr, nullptr, r2d_rad_moe_gemm_q, r2d_rad_moe_gemm_q_scratch,
  r2d_rad_layout_moe_fp8, nullptr,
  r2d_shape_moe_gemm_q },

{ "moe_gemm_w4a8", "moe_gemm_q", "moe",
  "the same grouped GEMM with the expert weight at FOUR BITS: row-major packed nibbles expanded to "
  "E4M3 on the way into LDS, so the WMMA inner loop is the fp8 kernel's untouched",
  "N a multiple of 64, K a multiple of 128, group 128; the same 16-row/32-row band, and the same "
  "argument for it",
  "E4M3 activation with an f32 scale per 128 of K, symmetric int4 weight (codes -8..7) with a "
  "bf16 scale per row per 128 of K, bf16 out; dtype w4a8h is the same plane with a 128-wide "
  "Hadamard rotation along K baked into both, and pairs with had_quant_act_fp8; dtype w4nla8h is "
  "w4a8h with the codes indexing libquant's w4nl levels, and w4nl64a8h / w4nl32a8h are w4nla8h "
  "with an E4M3 scale per row per 64 / 32 of K under a fixed 2^-13; w5nl64a8h is w4nl64a8h with "
  "five-bit codes into libquant's w5nl levels, a sign bit plane after each row's nibbles",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmW4), NOTUNE,
  /* No shape function: the weight is a plugin-private packed plane whose byte count
   * r2d_layout.cpp owns (see r2d_shapes.cpp). r2d_selftest checks the decode against the
   * relayout that produced the bytes.
   *
   * Four bits for capacity: Qwen3.8-Flash-Next's 512 experts over 48 layers are 112.8 GiB at
   * E4M3, too much for two 32 GB cards even with expert parallelism, and a routed weight cannot
   * be served from the file tier. At four bits the share fits VRAM plus a few GiB of pinned host.
   *
   * The unrelayout hook is still provided: it yields the canonical codes plane, so an oracle can
   * hand a dense reference the codes even though callers cannot allocate the packed plane. */
  nullptr, nullptr, r2d_rad_moe_gemm_w4a8, r2d_rad_moe_gemm_w4a8_scratch,
  r2d_rad_layout_moe_w4, r2d_rad_relayout_moe_w4, nullptr, r2d_rad_unrelayout_moe_w4 },

{ "moe_gemm_i8a8", "moe_gemm_q", "moe",
  "the grouped GEMM at INT8 codes on both sides: moe_gemm_q's runs, tiles and forms with the "
  "expert's int8 rows and the activation's codes staged to f16 exactly (each 2^-8 times its code), "
  "so a 128-K block's sums are exact and fold to f32 at its end under the weight's scale per row",
  "N a multiple of 64, K a multiple of 128 (of 256 at a_group 256), group 128; the down "
  "projection's 256-column tile where every class is whole ones",
  "i8 activation with an f32 scale per (row, 128 or 256 of K), i8 weight row-major with a bf16 "
  "scale per (row, 128 of K), bf16 out. dtype i8a8h: the weight rotated by a 128-wide Hadamard "
  "along K, the 1/128 in its scale, against had_quant_act_i8g's activation",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmI8), NOTUNE,
  /* Both planes are the container's own bytes (r2d_rad_layout_i8_rowmajor), so an expert reaches
   * the kernel from any tier unchanged. */
  nullptr, nullptr, r2d_rad_moe_gemm_i8a8, r2d_rad_moe_gemm_q_scratch,
  r2d_rad_layout_moe_i8, nullptr,
  r2d_shape_moe_gemm_i8 },

{ "moe_gemm_fp8a8_mod4", "moe_gemm_q_mod4", "moe",
  "moe_gemm_fp8a8 over four classes of experts by number mod 4: the same kernel, each run reading "
  "its class's table",
  "as moe_gemm_fp8a8, every class",
  "as moe_gemm_fp8a8",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmQ), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gemm_q_mod4, r2d_rad_moe_gemm_q_scratch,
  r2d_rad_layout_moe_fp8_mod4, nullptr,
  r2d_shape_moe_gemm_q_mod4 },

{ "moe_gemm_w4a8_mod4", "moe_gemm_q_mod4", "moe",
  "moe_gemm_w4a8 over four classes of experts by number mod 4: the same kernel, each run reading "
  "its class's table",
  "as moe_gemm_w4a8, every class",
  "as moe_gemm_w4a8",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmW4), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gemm_w4a8_mod4, r2d_rad_moe_gemm_w4a8_scratch,
  r2d_rad_layout_moe_w4_mod4, r2d_rad_relayout_moe_w4_mod4, nullptr,
  r2d_rad_unrelayout_moe_w4_mod4 },

{ "moe_gemm_i8a8_mod4", "moe_gemm_q_mod4", "moe",
  "moe_gemm_i8a8 over four classes of experts by number mod 4: the same kernel, each run reading "
  "its class's table",
  "as moe_gemm_i8a8, every class",
  "as moe_gemm_i8a8",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmI8), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gemm_i8a8_mod4, r2d_rad_moe_gemm_q_scratch,
  r2d_rad_layout_moe_i8_mod4, nullptr,
  r2d_shape_moe_gemm_i8_mod4 },

{ "moe_gemm_iqr", "moe_gemm_q", "moe",
  "moe_gemm_q over experts stored as IQR weights, each at its codes' width: a block serves one run "
  "of sorted rows against a group of the expert's 16-row tiles; a run of one or two rows dots each "
  "decoded value's hash with its activation byte (libr4d's dot path), a longer one decodes each "
  "128-K unit once into gfx11 int8 fragments through the wave's LDS for the run's token tiles",
  "N a multiple of 16 a part and of the trellis's run, K a multiple of 128, group 128, at most "
  "512 experts; a computed trellis (tcq_code=mad) of two to six bits under one f32 scale a row",
  "i8 activation with an f32 scale per (row, 128 or 256 of K), each expert an IQR weight (codes, "
  "the code's constants) and its scales (f32 a row, f32 a 128-K block), /fwht128 against "
  "had_quant_act_i8g's activation; bf16 out, the product within f32 rounding",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmIqr), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gemm_iqr, r2d_rad_moe_gemm_iqr_scratch,
  r2d_rad_layout_moe_iqr, r2d_rad_relayout_moe_iqr, nullptr, r2d_rad_unrelayout_moe_iqr },

{ "moe_gemm_iqr_mod4", "moe_gemm_q_mod4", "moe",
  "moe_gemm_iqr over four classes of experts by number mod 4: the same kernel, each run reading "
  "its class's table",
  "as moe_gemm_iqr, every class",
  "as moe_gemm_iqr",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmIqr), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gemm_iqr_mod4, r2d_rad_moe_gemm_iqr_scratch,
  r2d_rad_layout_moe_iqr_mod4, r2d_rad_relayout_moe_iqr_mod4, nullptr,
  r2d_rad_unrelayout_moe_iqr_mod4 },

{ "moe_gemm_w4a8i8", "moe_gemm_q", "moe",
  "moe_gemm_w4a8 against an INT8 activation: the same stored planes and kernel, the int8 codes "
  "staged to f16 at the scale the E4M3 activation's expansion leaves, so the fold is unchanged",
  "as moe_gemm_w4a8, with the activation's scale per 128 of K",
  "i8 activation with an f32 scale per (row, 128 of K), bf16 out. dtype w4a8i8: symmetric int4 "
  "(codes -8..7) with a bf16 scale per (row, 128 of K); w4a8i8h the same plane rotated by a "
  "128-wide Hadamard along K, against had_quant_act_i8g; w4nl64a8i8h and w4nl32a8i8h the rotated "
  "plane with codes indexing libquant's w4nl levels (each level exact, where libr4d reads the "
  "nearest of one int8 set) and an E4M3 scale per (row, 64 or 32 of K) under a fixed 2^-13",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmW4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gemm_w4a8i8, r2d_rad_moe_gemm_w4a8_scratch,
  r2d_rad_layout_moe_w4, r2d_rad_relayout_moe_w4, nullptr, r2d_rad_unrelayout_moe_w4 },

{ "moe_gemm_w4a8i8_mod4", "moe_gemm_q_mod4", "moe",
  "moe_gemm_w4a8i8 over four classes of experts by number mod 4: the same kernel, each run "
  "reading its class's table",
  "as moe_gemm_w4a8i8, every class",
  "as moe_gemm_w4a8i8",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmW4I8), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gemm_w4a8i8_mod4, r2d_rad_moe_gemm_w4a8_scratch,
  r2d_rad_layout_moe_w4_mod4, r2d_rad_relayout_moe_w4_mod4, nullptr,
  r2d_rad_unrelayout_moe_w4_mod4 },

{ "moe_gemm_bf16", "moe_gemm", "moe",
  "the grouped GEMM with unquantised experts: one run of expert-sorted rows a block, bf16 WMMA over "
  "an LDS-staged 64-deep K pass with the next one prefetched in registers",
  "N a multiple of 64, K a multiple of 64; the 16-row decode tiles and the 32-row run-aligned "
  "prefill tiles of moe_gemm_q, by the same rule",
  "bf16 activation, bf16 weight as the checkpoint stores it ([N, K] row-major, no layout hook), "
  "f32 accumulate over the whole of K, bf16 out rounded to nearest-even",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGemmBf16), NOTUNE,
  /* No layout hook and no shape function. The plane is the checkpoint's own bytes (identity
   * layout), so the file tier can stage an expert and hand it to this kernel unchanged. libref
   * describes the op for tools. */
  nullptr, nullptr, r2d_rad_moe_gemm_bf16, r2d_rad_moe_gemm_bf16_scratch },

{ "moe_gather_bf16", "moe_gather", "moe",
  "the weighted scatter back to token order, summing a token's slots in ascending slot order",
  "any M and n; the inverse permutation is built in scratch rather than searched",
  "bf16 in and out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGather), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gather, r2d_rad_moe_gather_scratch, nullptr, nullptr,
  r2d_shape_moe_gather },

{ "moe_gather_inv_bf16", "moe_gather_inv", "moe",
  "moe_gather over the slot table moe_scatter_inv wrote: no prepass and no scan of the sort",
  "any M and n; the decode kernel up to 512 slots, the prefill forms above, as moe_gather",
  "bf16 in and out, f32 or bf16 routing weights",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGather), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gather_inv, nullptr, nullptr, nullptr,
  r2d_shape_moe_gather_inv },

{ "moe_gather_inv_strip_bf16", "moe_gather_inv_strip", "moe",
  "column-stripped moe_gather_inv for backends supporting col_off/col_n on moe_gemm_q_mod4 and moe_gather_inv",
  "any M and n; col_off/col_n specify the slice of columns gathered into Y",
  "bf16 in and out, f32 or bf16 routing weights",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cMoeGatherStrip), NOTUNE,
  nullptr, nullptr, r2d_rad_moe_gather_inv, nullptr, nullptr, nullptr,
  r2d_shape_moe_gather_inv },

{ "rowtopk_bf16", "row_topk", "select",
  "exact per-row top-R of a bf16 matrix, descending, ties to the lower column",
  "any M, N a multiple of 8, R <= 32; two launches, caller-sized partial buffer",
  "bf16 in, f32 values + i32 columns out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRowTopK), ROW(tTopk), nullptr,
  nullptr, nullptr, r2d_rad_rowtopk, r2d_rad_rowtopk_scratch, nullptr, nullptr,
  r2d_shape_row_topk },

{ "logit_rerank", "logit_rerank", "select",
  "R candidates a row rescored exactly against the full-precision head",
  "any M, R <= 32, bf16 x and the E4M3 lm_head plane logits_gemm_fp8 stores; one block a row with "
  "the waves spread over the candidates, one launch, no scratch",
  "bf16 in, f32 values + i32 ids out, ties to the lower id",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cLogitRerank), NOTUNE,
  nullptr, nullptr, r2d_rad_logit_rerank, nullptr,
  r2d_rad_layout_fp8_logits, r2d_rad_relayout_fp8_logits,
  /* No opd_shape, as for logits_gemm_fp8: the declared shape and the stored plane (scales in
   * each row's tail) differ, so a buffer of the declared shape would be read past its end. */
  nullptr, r2d_rad_unrelayout_fp8_logits },

{ "logit_rerank_i8", "logit_rerank", "select",
  "logit_rerank over an INT8 head: the same candidates rescored against logits_gemm_i8's rows",
  "logit_rerank's: any M, R <= 32, bf16 x and the i8 lm_head plane logits_gemm_i8 stores",
  "bf16 in, f32 values + i32 ids out, ties to the lower id",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cLogitRerank), NOTUNE,
  nullptr, nullptr, r2d_rad_logit_rerank_i8, nullptr,
  r2d_rad_layout_i8_logits, r2d_rad_relayout_i8_logits,
  /* No opd_shape, for logit_rerank's reason: the declared shape and the stored row differ. */
  nullptr, r2d_rad_unrelayout_i8_logits },

{ "logit_rerank_iqr", "logit_rerank", "select",
  "logit_rerank over an IQR head: the same candidates rescored against logits_gemm_iqr's rows",
  "logit_rerank's: any M, R <= 32, bf16 x and the IQR lm_head rows logits_gemm_iqr stores",
  "bf16 in, f32 values + i32 ids out, ties to the lower id",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cLogitRerank), NOTUNE,
  nullptr, nullptr, r2d_rad_logit_rerank_iqr, nullptr,
  r2d_rad_layout_iqr_logits, r2d_rad_relayout_iqr_logits,
  /* No opd_shape, for logit_rerank's reason: the declared shape and the stored row differ. */
  nullptr, r2d_rad_unrelayout_iqr_logits },

{ "rowtopk_merge", "row_topk_merge", "select",
  "the global top-R of world_size all-gathered per-rank candidate sets",
  "any M, R <= 32; `gathered` is [M, world_size * R, 2] f32 pairs, an int32 id in the first slot; "
  "one wave a row, one launch, no scratch",
  "f32 pairs in, f32 values + i32 ids out, ties to the lower id",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRowTopKMerge), NOTUNE,
  nullptr, nullptr, r2d_rad_rowtopk_merge, nullptr, nullptr, nullptr,
  r2d_shape_row_topk_merge },

/* ------------------------------------------------- quantisation, norms and the fusions ------ */

/* The input quantiser of both fp8a8 GEMMs: `activation_scheme: "dynamic"` means the checkpoint
 * ships no activation scale, so one is computed every step. This standalone form serves inputs
 * that are some GEMM's output; where a producer holds the row, `rmsnorm_quant_fp8` or
 * `gated_quant_fp8` below quantises on its pass. */
{ "quant_act_fp8", "quant_act_fp8", "quant",
  "per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation",
  "n a multiple of 4 -- a lane owns four columns, so the store is one dword and the wave's is 128 "
  "contiguous bytes; group 128, which is the WEIGHT scale's block width and therefore a property "
  "of the checkpoint rather than a knob; a ragged last group is written zero-padded",
  "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 128 columns)",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQuantActFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_quant_act_fp8, nullptr, nullptr, nullptr,
  r2d_shape_quant_act_fp8 },

/* The rotated twin, for the four-bit expert weight only. At E4M3 a rotation is slightly worse
 * (four exponent bits already carry the outliers it removes); at four bits, sixteen levels spent
 * covering one outlier channel is the whole error. The trade pays off only with GPTQ: rotation
 * alone makes round-to-nearest int4 substantially worse. */
{ "had_quant_act_fp8", "had_quant_act_fp8", "quant",
  "a 128-wide Hadamard along K, then per-(row, 128-column) symmetric E4M3 quantisation",
  "n a multiple of 128 -- a rotation block cannot straddle the end of a row -- and group 128, "
  "which is both the rotation width and the weight scale's block width",
  "bf16 in, E4M3 out in PLAIN ROW-MAJOR order with an f32 scale per (row, 128 columns); the "
  "sqrt(128) the unnormalised transform leaves behind is NOT undone here, because <Hw,Ha> = "
  "128<w,a> and the whole factor is folded into the stored weight scale at convert",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHadQuantActFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_had_quant_act_fp8, nullptr, nullptr, nullptr,
  r2d_shape_quant_act_fp8 },

{ "givens_dense_quant", "givens_dense_quant", "quant",
  "ParoQuant's rotation as a dense 128 x 128 f16 matrix a (part, group) on the matrix cores, then "
  "per-(row, 128-column) symmetric quantisation to int8 or E4M3, once for each rotated part",
  "n a multiple of 128 and group 128; the matrices are the weight, composed from the givens tables at "
  "convert time",
  "bf16 in, int8 or E4M3 out in PLAIN ROW-MAJOR order, parts side by side, with an f32 scale (amax/127 "
  "or amax/448) per (row, part, 128 columns); f16 matrices and f32 channel scales",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGivensDense), NOTUNE,
  nullptr, nullptr, r2d_rad_givens_dense_quant, nullptr, r2d_rad_layout_gdense, r2d_rad_relayout_gdense },

{ "givens_rotate", "givens_rotate", "quant",
  "the channel scale and ParoQuant's Givens rotations, once for each rotated part, to f16",
  "n a multiple of 128 and group 128: a rotation group cannot straddle the end of a row",
  "bf16 in, f16 out, parts side by side; the tables are the weight's int32 pairs, f32 angles and "
  "f32 channel scales",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHadQuantActFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_givens_rotate, nullptr, r2d_rad_layout_givens_pairs,
  r2d_rad_relayout_givens_pairs, nullptr, r2d_rad_unrelayout_givens_pairs },

{ "quant_act_i8g", "quant_act_i8g", "quant",
  "per-(row, 128-column) symmetric int8 quantisation of a bf16 activation",
  "quant_act_fp8's: n a multiple of 4, group 128, a ragged last group written zero-padded",
  "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 128 columns)",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQuantActFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_quant_act_i8g },

{ "had_quant_act_i8g", "had_quant_act_i8g", "quant",
  "a 128-wide Hadamard along K, then per-(row, 128-column) symmetric int8 quantisation",
  "had_quant_act_fp8's: n a multiple of 128 and group 128",
  "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 128 "
  "columns); the factor of 128 of the unnormalised transform is left to the weight's stored "
  "scale (dtype i8a8h)",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHadQuantActFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_had_quant_act_i8g },

{ "had_quant_act_iq8r", "had_quant_act_i8g", "quant",
  "had_quant_act_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, "
  "one int8 scale for the pair",
  "n a multiple of 256 and group 256",
  "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 256 "
  "columns); the factor of 128 is left to the weight's stored scale",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHadQuantActIq8r), NOTUNE,
  nullptr, nullptr, r2d_rad_had_quant_act_i8g },

/* QSA (docs/QSA.md). The work list: one workgroup per potential block. */

/* Fused QSA key-side pass: work list, mean/RMSNorm/RoPE block key, and bounded alias-free tail
 * store in one launch, eliminating the staging plane round-trip and two dispatch barriers. */
{ "qsa_work_bkey_tail_bf16", "qsa_work_bkey_tail", "attn",
  "fused QSA indexer key side: work list, mean/RMSNorm/RoPE block key, and bounded tail store",
  "n 128 or 256, ratio 4, ring >= 4, even rotary_dim <= n, mode neox/mrope/imrope, optional YaRN",
  "bf16 raw keys and tail state, f32 or bf16 gain, i32 tables, bf16 block-key cache",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQsaWorkBkeyTail), NOTUNE,
  nullptr, nullptr, r2d_rad_qsa_work_bkey_tail, nullptr, nullptr, nullptr,
  r2d_shape_qsa_work_bkey_tail },

/* One workgroup per token; most exit on the second compare. */

/* A four-digit radix select, one workgroup per query. Not a sort: attention is a softmax over a
 * set, and sorting 65536 scores per query per layer per step is too costly. The set is exact and
 * deterministic: ties break to the lower block index through a prefix count, never atomic order. */
{ "qsa_select_i32", "qsa_select", "attn",
  "the topk highest-scoring blocks as a page-id table, with the partial page appended last",
  "any M, any block count, any topk; a decode-shaped launch splits the block list across the "
  "device and merges, and falls back to one workgroup a query when the scratch is absent",
  "f32 scores and an i32 page table in; an i32 [M, topk+1] table and a live count out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQsaSelect), NOTUNE,
  nullptr, nullptr, r2d_rad_qsa_select, r2d_rad_qsa_select_scratch, nullptr, nullptr,
  r2d_shape_qsa_select },

/* The residency map of a streamed KV group, in one workgroup: the CLOCK hand is serial state and
 * the phases are barriers. The copies run in the same launch. */

/* The indexer's score. One workgroup per query, one wave per block: a lane owns n/32 consecutive
 * dims of the query heads and the block key, so a head's dot product is one wave reduction and the
 * block key is read once for all heads (the head loop is inside the block loop). */
{ "qsa_score_bf16", "qsa_score", "attn",
  "the QSA indexer's block score: relu per (block, head), summed over heads, over 1/sqrt(n)",
  "n a multiple of 32 up to 256, at most 8 heads, any block count and any M",
  "bf16 queries and block keys, an i32 page-id table, f32 scores; a negative table entry scores "
  "-inf and not zero",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQsaScore), NOTUNE,
  nullptr, nullptr, r2d_rad_qsa_score, nullptr, nullptr, nullptr,
  r2d_shape_qsa_score },

/* The only query-independent piece of QSA, hence a kernel of its own: a block key is fixed once
 * its tokens exist, so it is built when the last arrives and read by every later query. */

/* GPTQ's calibration half, the only op here no forward pass issues. It runs under a calibration
 * flag beside the quantiser whose output it characterises, and the 4-bit expert packer reads the
 * accumulated Hessians at convert time, from a file. So it is unresolved by the serving graph on
 * purpose, not an unwired kernel. */


/* The two fp8 fusions, counterparts of the int8 path's. A producer that holds the row (an RMS
 * norm, a gated product) writes the E4M3 pair on the same pass, saving the quantiser's launch and
 * its second read. The codes equal the unfused pair's, since both round to bf16 first. */
{ "rmsnorm_quant_fp8", "rmsnorm_quant_fp8", "quant",
  "RMS norm and the fp8 activation quantiser in one pass over the row, plus the bf16 norm output "
  "the unfused pair wrote",
  "n a multiple of 4; one workgroup per row and two passes over it, the second L1-hot; the gain is "
  "f32 or bf16 and the shim reads which off the operand; group 128; an optional "
  "residual is the fused_add_rms_norm form and may ALIAS out_bf16",
  "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes "
  "are taken over the BF16-ROUNDED norm output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRmsNormQuantFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_rmsnorm_quant_fp8, nullptr, nullptr, nullptr,
  r2d_shape_rmsnorm_quant_fp8, nullptr,
  /* `add` + `rmsnorm` + `quant_act_fp8`, not `rmsnorm_add` (r2d_fuse.cpp). */
  r2d_fuse_rmsnorm_quant_fp8 },

/* The rotated int8 twin, for a trunk of weights stored at i8a8h: the same kernel with
 * had_quant_act_i8g's quantiser on its second pass. No fusion hook: the architecture declares it. */
{ "rmsnorm_had_quant_i8g", "rmsnorm_had_quant_i8g", "quant",
  "RMS norm, a 128-wide Hadamard and the per-(row, 128) int8 quantiser in one pass over the row, "
  "plus the bf16 norm output",
  "n a multiple of 128 -- a rotation block cannot straddle the end of a row; one workgroup per row "
  "and two passes over it, as rmsnorm_quant_fp8; the gain is f32 or bf16; group 128, both the "
  "rotation width and the scale's block width; an optional residual may ALIAS out_bf16",
  "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out that "
  "receives the UNROTATED norm output; the codes are taken over the rotated BF16-ROUNDED norm "
  "output, byte-identical to rmsnorm + had_quant_act_i8g",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRmsNormHadQuantI8g), NOTUNE,
  nullptr, nullptr, r2d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_rmsnorm_had_quant_i8g },

{ "rmsnorm_had_quant_iq8r", "rmsnorm_had_quant_i8g", "quant",
  "rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its "
  "own, one int8 scale for the pair",
  "n a multiple of 256 and group 256; otherwise as rmsnorm_had_quant_i8g",
  "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out that "
  "receives the UNROTATED norm output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHadQuantI8gWide), NOTUNE,
  nullptr, nullptr, r2d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_rmsnorm_had_quant_i8g },

{ "rmsnorm_post_had_quant_i8g", "rmsnorm_post_had_quant_i8g", "quant",
  "post-norm + residual add + centered rmsnorm + 128-wide Hadamard + int8 quantiser in one pass",
  "n a multiple of 128 and group 128; one workgroup per row; centered f32 gains (wadd, wadd_post); "
  "post_eps and eps",
  "bf16 a/x, f32 gains, int8 q with an f32 scale per (row, 128 columns); x holds the updated "
  "residual; byte-identical to rmsnorm(a) + add + rmsnorm_had_quant_i8g",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRmsNormPostI8g), NOTUNE,
  nullptr, nullptr, r2d_rad_rmsnorm_post_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_rmsnorm_post_had_quant_i8g },

{ "gated_quant_fp8", "gated_quant_fp8", "quant",
  "an elementwise gated product and the fp8 activation quantiser in one pass; `act` silu is "
  "down_proj's input and sigmoid is a gated o_proj's",
  "n a multiple of 4; the gated operand is [M][2n], gate then up; no reduction across the row, so "
  "no barrier; group 128; strides in elements",
  "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes "
  "are taken over the BF16-ROUNDED product",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGatedQuantFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_gated_quant_fp8, nullptr, nullptr, nullptr,
  r2d_shape_gated_quant_fp8, nullptr,
  /* `silu_mul` + `quant_act_fp8`, silu arm only (r2d_fuse.cpp). */
  r2d_fuse_gated_quant_fp8 },

/* The rotated twin, for a down projection whose weight is stored at w4a8h. No fusion hook:
 * nothing emits `silu_mul` + `had_quant_act_fp8`; the MoE block declares this op directly. */
{ "gated_had_quant_fp8", "gated_had_quant_fp8", "quant",
  "an elementwise gated product, a 128-wide Hadamard along n, and the fp8 activation quantiser, "
  "in one pass",
  "n a multiple of 128 -- a rotation block cannot straddle the end of a row; the gated operand is "
  "[M][2n], gate then up; no reduction across the row, so no barrier; group 128, which is both "
  "the rotation width and the scale's block width; strides in elements",
  "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out that "
  "receives the UNROTATED product; the codes are taken over the rotated BF16-ROUNDED product, and "
  "the residual factor of 128 is folded into the stored weight scale at convert, not here",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGatedHadQuantFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_gated_had_quant_fp8, nullptr, nullptr, nullptr,
  r2d_shape_gated_quant_fp8 },

/* Its int8 twin, for a down projection whose weight is stored at i8a8h. */
{ "gated_had_quant_i8g", "gated_had_quant_i8g", "quant",
  "an elementwise gated product, a 128-wide Hadamard along n, and the per-(row, 128) int8 "
  "quantiser, in one pass",
  "n a multiple of 128 -- a rotation block cannot straddle the end of a row; the gated operand is "
  "[M][2n], gate then up; no reduction across the row, so no barrier; group 128, both the "
  "rotation width and the scale's block width; strides in elements",
  "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out that "
  "receives the UNROTATED product; the codes are taken over the rotated BF16-ROUNDED product, "
  "byte-identical to the product + had_quant_act_i8g",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGatedHadQuantFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_gated_had_quant_i8g },

{ "gated_had_quant_iq8r", "gated_had_quant_i8g", "quant",
  "gated_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns, each 128-wide half rotated "
  "on its own",
  "n a multiple of 256 and group 256; otherwise as gated_had_quant_i8g",
  "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out that "
  "receives the UNROTATED product",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHadQuantI8gWide), NOTUNE,
  nullptr, nullptr, r2d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_gated_had_quant_i8g },

{ "gate_quant_fp8", "gate_quant_fp8", "quant",
  "an elementwise gated product and the fp8 activation quantiser in one pass, with the gate in "
  "its own operand: a gated attention's gate is a column slice of the [q|gate] projection and "
  "cannot be packed beside the attention output it scales",
  "n a multiple of 4; gate and x are both [M][n] and may have different pitches; no reduction "
  "across the row, so no barrier; group 128; strides in elements",
  "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes "
  "are taken over the BF16-ROUNDED product",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGateQuantFp8), NOTUNE,
  nullptr, nullptr, r2d_rad_gate_quant_fp8, nullptr, nullptr, nullptr,
  r2d_shape_gate_quant_fp8, nullptr,
  /* `sigmoid` + `mul` + `quant_act_fp8`; the silu arm is declined (r2d_fuse.cpp). */
  r2d_fuse_gate_quant_fp8 },

{ "gate_had_quant_i8g", "gate_had_quant_i8g", "quant",
  "gate_quant_fp8 with the width-128 Hadamard between the bf16-rounded product and the absmax and "
  "int8 codes: had_quant_act_i8g's pass folded in, saving that quantiser's launch before a gated "
  "attention's rotated out projection",
  "n a multiple of 128; otherwise as gate_quant_fp8",
  "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes "
  "are had_quant_act_i8g's over the BF16-ROUNDED product",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGateHadQuantI8g), NOTUNE,
  nullptr, nullptr, r2d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_gate_quant_fp8, nullptr },

{ "gate_had_quant_iq8r", "gate_had_quant_i8g", "quant",
  "gate_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns of a (token, head) row",
  "n (the head width) a multiple of 256 and group 256; otherwise as gate_had_quant_i8g",
  "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cHadQuantI8gWide), NOTUNE,
  nullptr, nullptr, r2d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_gate_quant_fp8, nullptr },

/* ---------------------------------------------------------------------------------- sampling
 *
 * spec §13 requires sampling on device. This is the only implementation of sample_chain (libref
 * implements docs/OPS.md's host stages), so there is nothing to compare it against. */


{ "rmsnorm_quant_i8", "rmsnorm_quant_i8", "quant",
  "RMS norm and quant_act_i8's quantiser in one pass over the row; optionally the residual "
  "junction in front of it -- a post-norm on x, the add into the residual and a scalar on the sum",
  "n a multiple of 16 and n*2 bytes within LDS; one workgroup per row at rmsnorm_bf16's width; "
  "the gains f32 or bf16, read off the operand; w_post and scalar need the residual",
  "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale, optional bf16 "
  "out; every stored intermediate rounded to bf16 as the unfused chain stores it",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRmsNormQuantI8), ROW(tRmsQ8), nullptr,
  nullptr, nullptr, r2d_rad_rmsnorm_quant_i8 },

/* Its quant_act_i8g twin: the same kernels with q8_row_i8g as their epilogue (r2d_q8.h). */
{ "rmsnorm_quant_i8g", "rmsnorm_quant_i8g", "quant",
  "RMS norm and quant_act_i8g's quantiser in one pass over the row; optionally the residual "
  "junction in front of it -- a post-norm on x, the add into the residual and a scalar on the sum",
  "n a multiple of 128 and n*2 bytes within LDS; one workgroup per row at rmsnorm_bf16's width; "
  "the gains f32 or bf16, read off the operand; w_post and scalar need the residual; out_bf16 may "
  "be x's own buffer",
  "bf16 in, int8 out row-major with an f32 scale per (row, 128 columns), optional bf16 out; every "
  "stored intermediate rounded to bf16 as the unfused chain stores it",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRmsNormQuantI8g), ROW(tRmsQ8), nullptr,
  nullptr, nullptr, r2d_rad_rmsnorm_quant_i8g },



/* The prologue and the cache store in one launch: a k (or v) head's block ends holding its token's
 * finished head, so it writes it into the cache too, converted as kv_store converts it. Saves the
 * store's launch a layer, which at decode is most of its cost. */

/* The same into a bf16 cache: the store is the values kv_store_bf16 copies. */



{ "add_rmsnorm_bf16", "add_rmsnorm", "norm",
  "x += a, then the root-mean-square norm of the x written, one workgroup a row as rmsnorm_bf16",
  "any n; rmsnorm_bf16's width and column partition, so the sum of squares folds as it does",
  "bf16 x / a / y, f32 or bf16 gain, fp32 reduction; byte-identical to add_bf16 + rmsnorm_bf16",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAddRmsNorm), NOTUNE,
  nullptr, nullptr, r2d_rad_add_rmsnorm, nullptr, nullptr, nullptr,
  r2d_shape_add_rmsnorm, nullptr, r2d_fuse_add_rmsnorm },


/* Reads its weight's stored bytes, whatever form the weight's GEMM gave them (RAD_LAYOUT_ANY). */
{ "prefetch", "prefetch", "misc",
  "read a weight's leading bytes, 16 a lane over 64 workgroups, so the next kernel streaming the "
  "weight finds them in the 64 MB on-die cache; meant for a second lane beside a collective",
  "any weight, any stored form; `bytes` clamped to what the tensor states",
  "any",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cPrefetch), ROW(tPrefetch), nullptr,
  nullptr, nullptr, r2d_rad_prefetch, nullptr, r2d_rad_layout_any, nullptr, nullptr, nullptr },



{ "ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8", "quant",
  "the two-rank exact all-reduce and the junction after it -- post-norm of the reduced sum, residual "
  "add, scalar, RMS norm and quant_act_i8's quantiser -- in one kernel",
  "exactly 2 ranks; n a multiple of 16, x unpitched (it is the message); one block a row; exact wire",
  "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale; the reduced sum "
  "rounded to bf16 as the standalone exact all-reduce stores it",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArRmsNormQuantI8), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_rmsnorm_quant_i8 },

/* Its quant_act_i8g twin: the two-rank kernel with rmsnorm_quant_i8g's epilogue. No four-rank
 * form yet; a four-rank caller finds no row and issues the all-reduce apart. */
{ "ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8g", "quant",
  "the two-rank exact all-reduce and the junction after it -- post-norm of the reduced sum, residual "
  "add, scalar, RMS norm and quant_act_i8g's quantiser -- in one kernel",
  "exactly 2 ranks; n a multiple of 128, x unpitched (it is the message); one block a row; exact "
  "wire; out_bf16 may be x's own buffer",
  "bf16 in, int8 out row-major with an f32 scale per (row, 128 columns); the reduced sum rounded "
  "to bf16 as the standalone exact all-reduce stores it",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArRmsNormQuantI8g), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_rmsnorm_quant_i8g },

/* Its arithmetic is the four-rank exact all-reduce's fold followed by the two-rank form's
 * junction, each the code those two run, in every form (one-shot, tail, split). r2d_selftest's
 * case of the same name holds each form byte for byte to all_reduce + rmsnorm_quant_i8 on a
 * four-card box. */
{ "ar_rmsnorm_quant_i8_4rank", "ar_rmsnorm_quant_i8", "quant",
  "the four-rank exact one-shot all-reduce and the junction after it -- post-norm of the reduced "
  "sum, residual add, scalar, RMS norm and quant_act_i8's quantiser -- in one kernel",
  "exactly 4 ranks; n a multiple of 16, x unpitched (it is the message); a block owns whole rows; "
  "exact wire; one-shot ((ranks - 1) x the message a rank) -- for decode heights; from 5 to 32 "
  "rows (axis `tail`) the standalone two-shot with the junction as its tail; with `sp` the "
  "all-reduce split around the junction (reduce-scatter, the junction on this rank's rows, "
  "all-gather of the int8 codes), a block per local row, P2P",
  "bf16 in, int8 out in the w4a8 GEMM's fragment order with an f32 per-row scale; the reduced sum "
  "rounded to bf16 as the standalone exact all-reduce stores it",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArRmsNormQuantI84), ROW(tArQ84), nullptr,
  r2d_rad_ar_hc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_rmsnorm_quant_i8_4rank, nullptr, nullptr,
  nullptr, nullptr },



/* Unvalidated: the DPP row_xmask form of the fused all-reduce (the r2d_xor_lane exchanges in
 * r2d_ar_ln_had_quant_i8.hip) is compile-verified only, not measured or correctness-gated. */
{ "ar_ln_had_quant_i8", "ar_ln_had_quant_i8", "quant",
  "the two-rank all-reduce and the residual add, RMS norm, block Hadamard and per-row int8 "
  "quantisation that always follow it, in one kernel; the all-reduce's bf16 output never exists "
  "[UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
  "exactly 2 ranks; K a multiple of 128 and K*2 16B-aligned; rotation width a power of two "
  "dividing the per-rank K; K*4 bytes must fit LDS; a block owns whole ROWS, so the block count "
  "is clamped to M; residual and out_bf16 may be null",
  "bf16 in, int8 out with an f32 per-row scale carrying 1/sqrt(had), optional bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArLnHadQuantI8), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_ln_had_quant_i8, nullptr, nullptr, nullptr,
  r2d_shape_ar_ln_had_quant_i8 },


{ "ar_rmsnorm_quant_fp8", "ar_rmsnorm_quant_fp8", "quant",
  "the two-rank all-reduce and the residual add, RMS norm and block-scaled fp8 quantisation that "
  "always follow it, in one kernel; the all-reduce's output is never read back",
  "exactly 2 ranks; n a multiple of 8 and x unpitched, because x is the message and a block pushes "
  "its rows as 16B words; group 128; a block owns whole ROWS, so the block count is clamped to M; "
  "either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs n to be a "
  "multiple of 512, so that a chunk never straddles a row; residual and out_bf16 may be null",
  "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; codes "
  "taken over the BF16-ROUNDED norm output, and the reduced sum rounded to bf16 exactly as the "
  "standalone all-reduce of the SAME wire stores it -- byte-identical to the pair it replaces",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArRmsNormQuantFp8), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_rmsnorm_quant_fp8, nullptr, nullptr, nullptr,
  r2d_shape_ar_rmsnorm_quant_fp8, nullptr,
  /* `all_reduce` + `rmsnorm_quant_fp8`, both wires (r2d_fuse.cpp). */
  r2d_fuse_ar_rmsnorm_quant_fp8 },

{ "ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g", "quant",
  "the two-rank all-reduce and the residual add, RMS norm, 128-wide Hadamard and per-(row, 128) "
  "int8 quantisation that always follow it, in one kernel; the all-reduce's output is never read "
  "back",
  "exactly 2 ranks; n a multiple of 128 (a rotation block cannot straddle a row) and x unpitched; "
  "group 128; a block owns whole ROWS, so the block count is clamped to M; either wire, chosen by "
  "`wire` -- the rotated 6-bit payload additionally needs n to be a multiple of 512; residual and "
  "out_bf16 may be null",
  "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out of the "
  "UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes "
  "rmsnorm_had_quant_i8g's over the same norm output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArRmsNormHadQuantI8g), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_ar_rmsnorm_had_quant_i8g },

{ "ar_rmsnorm_had_quant_iq8r", "ar_rmsnorm_had_quant_i8g", "quant",
  "ar_rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on "
  "its own, one int8 scale for the pair",
  "exactly 2 ranks; n a multiple of 256 and group 256; otherwise as ar_rmsnorm_had_quant_i8g",
  "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out of the "
  "UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes "
  "rmsnorm_had_quant_iq8r's over the same norm output",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArRmsNormHadQuantIq8r), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_ar_rmsnorm_had_quant_i8g },

{ "ar_rmsnorm_post_quant_fp8", "ar_rmsnorm_post_quant_fp8", "quant",
  "the two-rank all-reduce, a post-norm of the reduced sum, the residual add, RMS norm and "
  "block-scaled fp8 quantisation in one kernel: a sandwich-norm junction (Gemma 3)",
  "exactly 2 ranks, the exact wire; n a multiple of 8 and x unpitched; group 128; a block owns whole "
  "rows; the residual is required",
  "bf16 in, E4M3 out with an f32 scale per (row, 128 columns); x receives the reduced sum",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArRmsNormQuantFp8), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_rmsnorm_quant_fp8, nullptr, nullptr, nullptr,
  nullptr },

{ "ar_hc_write", "ar_hc_write", "norm",
  "the two-rank all-reduce and the gated residual's write that always follows it, in one kernel: "
  "h[s] += inj[s] * y over the reduced y",
  "exactly 2 ranks; n a multiple of 8 and y unpitched, because y is the message and a block pushes "
  "it as 16B words; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- "
  "the rotated 6-bit payload additionally needs M*n to be a multiple of 64",
  "bf16 throughout; the sum rounded to bf16 exactly as the standalone all-reduce of the SAME wire "
  "stores it and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the "
  "pair it replaces",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArHcWrite), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_hc_write, nullptr, nullptr, nullptr,
  r2d_shape_ar_hc_write },

{ "ar_hc_write_4rank", "ar_hc_write", "norm",
  "the four-rank exact all-reduce and the gated residual's write that follows it, in one kernel: "
  "h[s] += inj[s] * y over the reduced y",
  "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 8 and y unpitched, "
  "because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; "
  "hc 2..8; the wide one-shot's handshake, slots and block partition, on an instance keyed by "
  "its own M bound -- the wide family's flag/seq/slot discipline is what lets it share a stream, "
  "or an instance where the keys agree, with the plain all-reduce; cudagraph-safe",
  "bf16 throughout; the sum in fp32 in ascending rank order and rounded to bf16 exactly as the "
  "four-rank exact all-reduce stores it, and the write in hc_write's arithmetic over that bf16 "
  "value -- byte-identical to the pair it replaces",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArHcWrite4), ROW(tAr), nullptr,
  r2d_rad_ar_hc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_hc_write_4rank, nullptr, nullptr, nullptr,
  r2d_shape_ar_hc_write },

{ "ar_gather_hc_write", "ar_gather_hc_write", "norm",
  "moe_gather folded in front of ar_hc_write: each block sums its words' tokens back from the "
  "routed experts' rows, keeps the result as its message, and then reduces and writes exactly as "
  "ar_hc_write does",
  "exactly 2 ranks; n a multiple of 8, y unpitched and y_expert's pitch a multiple of 8, because "
  "both move as 16B words; top_k <= 64; the stream pitch a multiple of 8; hc 2..8; either wire, "
  "chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64 and "
  "builds its slot table in LDS, widening the grid until a block's table fits",
  "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the "
  "shared arm's product rounded before the add), the reduction and the write ar_hc_write's on the "
  "same wire -- byte-identical to the three kernels it replaces",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArGatherHcWrite), ROW(tAr), nullptr,
  r2d_rad_ar_ln_init, r2d_rad_ar_fini, r2d_rad_ar_gather_hc_write,
  r2d_rad_ar_gather_hc_write_scratch, nullptr, nullptr,
  r2d_shape_ar_gather_hc_write, nullptr, r2d_fuse_ar_gather_hc_write },

{ "ar_gather_hc_write_4rank", "ar_gather_hc_write", "norm",
  "moe_gather folded in front of the four-rank ar_hc_write: each block sums its words' tokens "
  "back from the routed experts' rows, keeps the result as its message and pushes it, and then "
  "reduces and writes exactly as ar_hc_write_4rank does",
  "exactly 4 ranks, all peer-accessible; exact wire only; n a multiple of 8, y unpitched and "
  "y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream "
  "pitch a multiple of 8; hc 2..8; the wide one-shot's handshake and slots, on an instance keyed "
  "by its own M bound as ar_hc_write_4rank's is; the grid widened until a block's slot table fits "
  "in LDS, or the inverse table in the scratch where that would take more blocks than the "
  "reduction asks for; cudagraph-safe",
  "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the "
  "shared arm's product rounded before the add), the sum in fp32 in ascending rank order and "
  "rounded to bf16 exactly as the four-rank exact all-reduce stores it, and the write in "
  "hc_write's arithmetic over that bf16 value -- byte-identical to the three kernels it replaces",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArGatherHcWrite4), ROW(tAr), nullptr,
  r2d_rad_ar_hc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_gather_hc_write_4rank,
  r2d_rad_ar_gather_hc_write_scratch, nullptr, nullptr,
  r2d_shape_ar_gather_hc_write, nullptr, r2d_fuse_ar_gather_hc_write },

{ "ar_mhc_post_collapse_rmsnorm_4rank", "ar_mhc_post_collapse_rmsnorm", "norm",
  "four-rank P2P all-reduce of x fused with mhc_post -> mhc_collapse -> rmsnorm",
  "exactly 4 ranks, all peer-accessible; exact wire or host mailbox; M 1..32, n divisible by 16 "
  "(up to 16384), hc 2..8; cudagraph-safe",
  "bf16 all-reduce in fp32 ascending rank order, exact mhc_post + mhc_collapse + rmsnorm",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArMhcPcn4), ROW(tArQ84), nullptr,
  r2d_rad_ar_mhc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_mhc_post_collapse_rmsnorm,
  nullptr, nullptr, nullptr,
  r2d_shape_ar_mhc_post_collapse_rmsnorm, nullptr, r2d_fuse_ar_mhc_post_collapse_rmsnorm },

{ "ar_mhc_post_collapse_rmsnorm_3rank", "ar_mhc_post_collapse_rmsnorm", "norm",
  "three-rank P2P all-reduce of x fused with mhc_post -> mhc_collapse -> rmsnorm",
  "exactly 3 ranks, all peer-accessible; exact wire or host mailbox; M 1..32, n divisible by 16 "
  "(up to 16384), hc 2..8; cudagraph-safe",
  "bf16 all-reduce in fp32 ascending rank order, exact mhc_post + mhc_collapse + rmsnorm",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArMhcPcn3), ROW(tArQ84), nullptr,
  r2d_rad_ar_mhc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_mhc_post_collapse_rmsnorm,
  nullptr, nullptr, nullptr,
  r2d_shape_ar_mhc_post_collapse_rmsnorm, nullptr, r2d_fuse_ar_mhc_post_collapse_rmsnorm },

{ "ar_mhc_post_collapse_rmsnorm_4rank_ti8", "ar_mhc_post_collapse_rmsnorm", "norm",
  "four-rank P2P ti8 two-shot all-reduce of x fused with mhc_post -> mhc_collapse -> rmsnorm",
  "exactly 4 ranks, all peer-accessible; wire 6 (ti8); M 1..32, n >= 128 divisible by 32 "
  "(up to 16384), hc 2..8; cudagraph-safe",
  "ti8 compressed two-shot all-reduce, exact mhc_post + mhc_collapse + rmsnorm",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY + 1,
  ROW(cArMhcPcn4Ti8), ROW(tArQ84), nullptr,
  r2d_rad_ar_mhc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_mhc_post_collapse_rmsnorm,
  nullptr, nullptr, nullptr,
  r2d_shape_ar_mhc_post_collapse_rmsnorm, nullptr, nullptr },

{ "ar_mhc_post_3rank", "ar_mhc_post", "norm",
  "three-rank P2P exact all-reduce of x fused with mhc_post",
  "exactly 3 ranks, all peer-accessible; exact wire or host mailbox; M 1..32, n divisible by 16 "
  "(up to 16384), hc 2..8; cudagraph-safe",
  "bf16 all-reduce in fp32 ascending rank order, mhc_post out = comb h + post x",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArMhcPost3Exact), ROW(tArQ84), nullptr,
  r2d_rad_ar_mhc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_mhc_post_3rank,
  nullptr, nullptr, nullptr, r2d_shape_mhc_post },

{ "ar_mhc_post_4rank", "ar_mhc_post", "norm",
  "four-rank P2P exact all-reduce of x fused with mhc_post",
  "exactly 4 ranks, all peer-accessible; exact wire or host mailbox; M 1..32, n divisible by 16 "
  "(up to 16384), hc 2..8; cudagraph-safe",
  "bf16 all-reduce in fp32 ascending rank order, mhc_post out = comb h + post x",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArMhcPost4Exact), ROW(tArQ84), nullptr,
  r2d_rad_ar_mhc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_mhc_post_4rank,
  nullptr, nullptr, nullptr, r2d_shape_mhc_post },

{ "ar_mhc_post_4rank_ti8", "ar_mhc_post", "norm",
  "four-rank P2P ti8 two-shot all-reduce of x fused with mhc_post",
  "exactly 4 ranks, all peer-accessible; wire 6 (ti8); M 1..32, n >= 128 divisible by 32 "
  "(up to 16384), hc 2..8; cudagraph-safe",
  "ti8 compressed two-shot all-reduce, mhc_post out = comb h + post x",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cArMhcPcn4Ti8), ROW(tArQ84), nullptr,
  r2d_rad_ar_mhc_wide_init, r2d_rad_ar_fini, r2d_rad_ar_mhc_post_4rank,
  nullptr, nullptr, nullptr, r2d_shape_mhc_post },

{ "qk_norm_rope_gate", "qk_norm_rope_gate", "attn",
  "the gated-attention QKV preamble in one pass: split [q|gate] per head, QK RMS norm over the "
  "head, partial NeoX RoPE and the gate copy",
  "head_dim 64, 128 or 256; rotary_dim even and <= head_dim, with rotary_dim/2 a power-of-two "
  "multiple of head_dim/32 so the RoPE pair is one shuffle; NeoX style; bf16; n_head may be 0, "
  "which is the K-only form and serves an input with no gate interleaved",
  "bf16 in and out; the norm output is rounded to bf16 before the rotation, as the unfused "
  "reference does by storing it",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGate), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate, nullptr, nullptr, nullptr,
  r2d_shape_qk_norm_rope_gate },

/* The prologue and the fp8 cache store in one launch: a k head's block already holds its token's
 * rotated k one element per lane, so the store is two byte writes per lane. */
{ "qk_norm_rope_gate_kv_store_fp8", "qk_norm_rope_gate_kv_store", "attn",
  "qk_norm_rope_gate, and kv_store into an E4M3 paged cache from the same launch",
  "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 2*head_dim] and "
  "one slot a row; a negative or out-of-range slot stores nothing",
  "bf16 in and out, fp8-e4m3 cache, i32 slot mapping, scalar k_scale / v_scale descales",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGateKv), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr,
  r2d_shape_qk_norm_rope_gate_kv_store, nullptr, r2d_fuse_qk_norm_rope_gate_kv_store },

/* The prologue and the streamed store in one launch: the mirror for every token, the ring only
 * where the block is resident. The pair's operands, plus the map and the mirror. */
{ "qk_norm_rope_gate_kv_store_streamed_fp8", "qk_norm_rope_gate_kv_store_streamed", "attn",
  "qk_norm_rope_gate, and kv_store_streamed (host mirror always, resident ring slot too) from the "
  "same launch",
  "qk_norm_rope_gate's shapes; cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror "
  "[blocks, the same row pitch], one slot a row; a negative slot stores nothing",
  "bf16 in and out, E4M3 mirror and ring, i32 slot mapping and residency map, scalar descales",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGateKvStreamed), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store_streamed, nullptr, nullptr, nullptr,
  r2d_shape_qk_norm_rope_gate_kv_store_streamed, nullptr,
  r2d_fuse_qk_norm_rope_gate_kv_store_streamed },

/* The same fold into a bf16 streamed group: the default `--kv-cache-dtype`, where both planes hold
 * the rotated k and v themselves, as kv_store_streamed_bf16 writes them. */
{ "qk_norm_rope_gate_kv_store_streamed_i8", "qk_norm_rope_gate_kv_store_streamed", "attn",
  "qk_norm_rope_gate, and kv_store_streamed (host mirror always, resident ring slot too) from the "
  "same launch",
  "qk_norm_rope_gate's shapes; cache exactly [slots, kv_heads, block_size, 2*head_dim+4], mirror "
  "[blocks, the same row pitch], one slot a row; a negative slot stores nothing",
  "bf16 in and out, int8 mirror and ring (kv_store_i8's bytes), i32 slot mapping and residency map",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGateKvStreamedI8), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store_streamed, nullptr, nullptr, nullptr,
  nullptr },

{ "qk_norm_rope_gate_kv_store_streamed_bf16", "qk_norm_rope_gate_kv_store_streamed", "attn",
  "qk_norm_rope_gate, and kv_store_streamed (host mirror always, resident ring slot too) from the "
  "same launch",
  "qk_norm_rope_gate's shapes; cache exactly [slots, kv_heads, block_size, 2*head_dim], mirror "
  "[blocks, the same row pitch as bytes], one slot a row; a negative slot stores nothing",
  "bf16 in and out, bf16 mirror and ring, i32 slot mapping and residency map",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGateKvStreamedBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store_streamed, nullptr, nullptr, nullptr,
  r2d_shape_qk_norm_rope_gate_kv_store_streamed, nullptr,
  r2d_fuse_qk_norm_rope_gate_kv_store_streamed },

/* The fold into an fp8_v4 cache: E4M3 K, int4 V in groups of 32 (a wave) with f16 scales. */
{ "qk_norm_rope_gate_kv_store_fp8v4", "qk_norm_rope_gate_kv_store", "attn",
  "qk_norm_rope_gate, and kv_store into an fp8_v4 paged cache from the same launch",
  "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 25*head_dim/16], "
  "head_dim a multiple of 32, one slot a row; a negative or out-of-range slot stores nothing",
  "bf16 in and out, E4M3 K and int4 V with f16 scales, i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGateKvFp8v4), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store_fp8v4, nullptr, nullptr, nullptr,
  nullptr },

/* The fold into a k6_v4 cache: int6 K and int4 V in groups of 32 (a wave) with f16 scales. */
{ "qk_norm_rope_gate_kv_store_k6v4", "qk_norm_rope_gate_kv_store", "attn",
  "qk_norm_rope_gate, and kv_store into a k6_v4 paged cache from the same launch",
  "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 22*head_dim/16], "
  "head_dim a multiple of 32, one slot a row; a negative or out-of-range slot stores nothing",
  "bf16 in and out, int6 K and int4 V with f16 scales, i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGateKvK6v4), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store_k6v4, nullptr, nullptr, nullptr,
  nullptr },

/* The same fold into a bf16 cache: the store is the two values the pair's kv_store_bf16 copies. */
{ "qk_norm_rope_gate_kv_store_i8", "qk_norm_rope_gate_kv_store", "attn",
  "qk_norm_rope_gate, and kv_store into an int8 paged cache from the same launch",
  "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 2*head_dim+4], one "
  "slot a row; a negative or out-of-range slot stores nothing",
  "bf16 in and out, int8 K and V with f16 scales, i32 slot mapping; kv_store_i8's bytes",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGateKvI8), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr,
  nullptr },

#define R2D_ROT_QK_ROWS(tag, Tag, W)                                                              \
{ "qk_norm_rope_gate_kv_store_" #tag, "qk_norm_rope_gate_kv_store", "attn",                      \
  "qk_norm_rope_gate, and kv_store into a rotated-int" W " paged cache from the same launch",     \
  "qk_norm_rope_gate's shapes, head_dim 64, 128 or 256; cache exactly [n_blocks, kv_heads, "      \
  "block_size, the " #tag " row], one slot a row; a negative or out-of-range slot stores nothing",\
  "bf16 in and out, " W "-bit K and V rotated with f16 scales, i32 slot mapping; kv_store_" #tag  \
  "'s bytes",                                                                                    \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,                                                              \
  ROW(cQkNormRopeGateKv##Tag), NOTUNE,                                                           \
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr,              \
  nullptr },                                                                                     \
{ "qk_norm_rope_gate_kv_store_streamed_" #tag, "qk_norm_rope_gate_kv_store_streamed", "attn",    \
  "qk_norm_rope_gate, and kv_store_streamed (host mirror always, resident ring slot too) from "   \
  "the same launch",                                                                             \
  "qk_norm_rope_gate's shapes, head_dim 64, 128 or 256; cache exactly [slots, kv_heads, "         \
  "block_size, the " #tag " row], mirror [blocks, the same row pitch], one slot a row; a "        \
  "negative slot stores nothing",                                                                \
  "bf16 in and out, rotated-int" W " mirror and ring (kv_store_" #tag "'s bytes), i32 slot "      \
  "mapping and residency map",                                                                   \
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,                                                              \
  ROW(cQkNormRopeGateKv##Tag), NOTUNE,                                                           \
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store_streamed, nullptr, nullptr, nullptr,     \
  nullptr },
R2D_ROT_QK_ROWS(i4r, I4r, "4")
R2D_ROT_QK_ROWS(i6r, I6r, "6")
#undef R2D_ROT_QK_ROWS

{ "qk_norm_rope_gate_kv_store_bf16", "qk_norm_rope_gate_kv_store", "attn",
  "qk_norm_rope_gate, and kv_store into a bf16 paged cache from the same launch",
  "qk_norm_rope_gate's shapes; cache exactly [n_blocks, kv_heads, block_size, 2*head_dim] and "
  "one slot a row; a negative or out-of-range slot stores nothing",
  "bf16 in and out, bf16 cache, i32 slot mapping",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQkNormRopeGateKvBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr,
  r2d_shape_qk_norm_rope_gate_kv_store, nullptr, r2d_fuse_qk_norm_rope_gate_kv_store },

{ "rope_table_f32", "rope_table", "attn",
  "the cos/sin plane the fused prologue reads, at each position's own row",
  "rot even and >= 2; the table is [max_ctx, rot] and only the rows `positions` names are written, "
  "so a row nothing addresses keeps whatever it held; a negative position writes nothing",
  "f32 or bf16 table, i32 or i64 positions; the angles are rope_bf16's exactly",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cRopeTable), NOTUNE,
  nullptr, nullptr, r2d_rad_rope_table, nullptr, nullptr, nullptr,
  r2d_shape_rope_table },




{ "dflash_conv_had_quant_i8g_bf16", "dflash_conv_had_quant_i8g", "dflash",
  "fused DFlash2 prepare conv, 128-wide FWHT and symmetric int8 activation quantisation",
  "T 1..65535, hidden_size a multiple of 128, taps 2 or 4, pow2 group_size 4..128, quant group 128 or 256",
  "bf16 x / delta / base in, int8 codes and f32 per-group scales out; byte-identical to dflash_conv followed by had_quant_act_i8g",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cDflashConvHadQuantI8g), NOTUNE,
  nullptr, nullptr, r2d_rad_dflash_conv_had_quant_i8g, nullptr, nullptr, nullptr,
  r2d_shape_dflash_conv_had_quant_i8g },

{ "dflash_conv_add_rmsnorm_bf16", "dflash_conv_add_rmsnorm", "dflash",
  "fused DFlash2 finish conv, in-place residual add and RMSNorm",
  "T 1..65535, hidden_size a multiple of 32, taps 2 or 4, pow2 group_size 1..256, disjoint src / x / y",
  "bf16 src / delta / base in, bf16 x inout, f32 or bf16 w in, bf16 y out; byte-identical to dflash_conv followed by add_rmsnorm",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cDflashConvAddRmsNorm), NOTUNE,
  nullptr, nullptr, r2d_rad_dflash_conv_add_rmsnorm, nullptr, nullptr, nullptr,
  r2d_shape_dflash_conv_add_rmsnorm },





/* pair_argmax, the sandwich-norm joins and expert_scale. The joins and expert_scale have no
 * opd_shape: libref has no row for them, and tests/r2d_emu holds their source to the replaced chain
 * bit for bit on the host. pair_argmax is described as libref describes it. */
/* LiLiCorr's correlator: a few microseconds of a draft step each (r2d_lili.hip). */

/* pair_argmax, the sandwich-norm joins and expert_scale. The joins and expert_scale have no
 * opd_shape: libref has no row for them, and tests/r2d_emu holds their source to the replaced chain
 * bit for bit on the host. pair_argmax is described as libref describes it. */





/* Runtime LoRA, the scalar f32 rows (r2d_lora_bf16.hip). No opd_shape: libref describes both ops,
 * so rad-kbench draws the same operands for this row as for the oracle (`slot` in [0, S], S a base
 * row). Not concurrent (rad_kernel_concurrent below). Below the tiled rows, which serve every dtype
 * but f16/f32 activations (R2D_PRIO_LORA_TILED). */
{ "lora_shrink_scalar", "lora_shrink", "gemm",
  "t = x A[slot]^T per row, base rows untouched: one block a row, one wave a column, the k of a "
  "lane in order and a fixed xor butterfly across the wave",
  "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a, a_scale and t "
  "honoured",
  "bf16 / f16 / f32 a, or fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; "
  "i32 slot; f32 t",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LORA_SCALAR,
  ROW(cLoraShrink), NOTUNE,
  nullptr, nullptr, r2d_rad_lora_shrink },
{ "lora_expand_scalar", "lora_expand", "gemm",
  "y += scale * (t B[slot]^T) per row, base rows neither read nor written: one thread an "
  "output, j in order",
  "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
  "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LORA_SCALAR,
  ROW(cLoraExpand), NOTUNE,
  nullptr, nullptr, r2d_rad_lora_expand },
/* Runtime LoRA, the tiled rows. The grid is row tiles, a tile of base rows leaves on one ballot,
 * and a mixed tile runs one pass per distinct slot; shrink's summation order is fixed by K and R
 * (sh_plan), and expand computes the scalar row's bytes. The shrink split keeps its partials in the
 * op's scratch (the hook sizes it for the band) and its arrival counters in a block keyed on `t`. */
{ "lora_shrink_wmma", "lora_shrink", "gemm",
  "t = x A[slot]^T per row, base rows untouched: WMMA bf16 over 16-row x 16-j tiles, K in 32-wide "
  "steps over 4 waves and a K split fixed by K and R, one pass a distinct slot of a tile",
  "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a and t honoured, "
  "16-byte loads where the rows are aligned",
  "bf16 a; bf16 lora_a; i32 slot; f32 t",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LORA_TILED,
  ROW(cLoraShrinkWmma), NOTUNE,
  nullptr, nullptr, r2d_rad_lora_shrink_wmma, r2d_rad_lora_shrink_wmma_scratch },
{ "lora_shrink_wmma_q", "lora_shrink", "gemm",
  "lora_shrink_wmma over fp8 / i8 codes: each code is exact in bf16, and each 32-wide step's "
  "partial is scaled by its group's f32 scale",
  "any M and K, a scale group that is a multiple of 32 (or one group across K), 1 <= R <= 65536, "
  "1 <= S <= 2^20; strides of a, a_scale and t honoured",
  "fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; i32 slot; f32 t",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LORA_TILED,
  ROW(cLoraShrinkWmmaQ), NOTUNE,
  nullptr, nullptr, r2d_rad_lora_shrink_wmma, r2d_rad_lora_shrink_wmma_scratch },
{ "lora_expand_tiled", "lora_expand", "gemm",
  "y += scale * (t B[slot]^T) per row, base rows neither read nor written: 32-row x 128-column "
  "tiles, B[slot]'s slab staged in LDS once a tile, the scalar row's j-ascending order an output",
  "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
  "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LORA_TILED,
  ROW(cLoraExpand), NOTUNE,
  nullptr, nullptr, r2d_rad_lora_expand_tiled },
/* The generators' expand (lora_expand_mm): the same delta on the WMMA, for passes of many rows of
 * one adapter, where the exact row's scalar sum is most of the adapter's cost. */
{ "lora_expand_mm_wmma", "lora_expand_mm", "gemm",
  "y += scale * (bf16(t) B[slot]^T) per row, base rows neither read nor written: WMMA bf16 over "
  "64-row x 64-column tiles, four waves of 2 x 2 16 x 16 tiles, one pass a distinct slot of a tile",
  "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured, "
  "16-byte pool loads where B's rows are aligned",
  "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
  RAD_DOMAIN_DEVICE, R2D_PRIO_LORA_TILED,
  ROW(cLoraExpand), NOTUNE,
  nullptr, nullptr, r2d_rad_lora_expand_mm },
{ "attn_prefix_self_h128_bf16", "attn_prefix_self", "attn",
  "attention over a paged prefix and the pass's own rows, causal over the own rows or not",
  "head_dim 128, 1/2/4/8 query heads a KV head, a flat grid over the sequences' query blocks; "
  "the int8 Q.K form (k_i8 / k_scale) at 1 only; the fp8 P.V form (v_scale) at 1 without a "
  "prefix",
  "bf16 q/k/v/out and cache, bf16 operands, fp32 accumulate; or i8 Q.K codes, i32 accumulate; "
  "or E4M3 V codes and P, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnPrefixSelf), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_prefix_self },

{ "attn_dense_h128_bf16", "attn_dense", "attn",
  "dense varlen attention over cu_seqlens, causal or bidirectional",
  "head_dim 128, 1/2/4/8 query heads a KV head",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH128), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_h128 },

{ "attn_cross_h128_bf16", "attn_cross", "attn",
  "dense varlen attention with the keys bounded apart from the queries (cross attention)",
  "head_dim 128, 1/2/4/8 query heads a KV head; attn_dense_h128's kernel",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH128), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_cross },

{ "attn_cross_h64_bf16", "attn_cross", "attn",
  "dense varlen attention with the keys bounded apart from the queries (cross attention)",
  "head_dim 64, 1/2/4/8 query heads a KV head; attn_dense_h128's kernel at 64",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnCrossH64), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_cross },

{ "attn_dense_h384_bf16", "attn_dense", "attn",
  "one 384-wide head over every row of a segment: an image encoder's mid-block attention",
  "head_dim 384 split across eight waves, 16 queries a workgroup",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH384), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_wide },

{ "attn_dense_h512_bf16", "attn_dense", "attn",
  "one 512-wide head over every row of a segment: an image encoder's mid-block attention",
  "head_dim 512 split across eight waves, 16 queries a workgroup",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH512), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_wide },

{ "attn_dense_h640_bf16", "attn_dense", "attn",
  "one 640-wide head over every pixel in each video frame",
  "head_dim 640 split across eight waves, 16 queries a workgroup",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH640), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_wide },

{ "attn_dense_h1024_bf16", "attn_dense", "attn",
  "one 1024-wide head over every pixel in each video frame",
  "head_dim 1024 split across eight waves, 16 queries a workgroup",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH1024), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_wide },

{ "attn_dense_ref_h128_bf16", "attn_dense_ref", "attn",
  "dense attention with a logit bias on target queries to reference keys",
  "head_dim 128, 1/2/4/7/8 query heads a KV head",
  "bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH128), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_ref_h128 },

{ "attn_umt5_bf16", "attn_umt5", "attn",
  "UMT5 signed relative-position attention",
  "head_dim 64, up to 512 tokens per sequence",
  "bf16 operands and learned bias, f32 softmax",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGenBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_umt5 },

{ "attn_dense_h768_bf16", "attn_dense", "attn",
  "one 768-wide head over every row of a segment: an image encoder's mid-block attention",
  "head_dim 768 split across eight waves, 16 queries a workgroup",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH768), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_wide },

{ "attn_dense_h1152_bf16", "attn_dense", "attn",
  "one 1152-wide head over every row of a segment: an image decoder's mid-block attention",
  "head_dim 1152 split across eight waves, 16 queries a workgroup",
  "bf16 query / key / value / out, bf16 operands, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cAttnDenseH1152), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_dense_wide },

{ "conv2d_nhwc_bf16", "conv2d_nhwc", "conv",
  "an image convolution as an implicit GEMM over (tap, cin), the weight stored tap-major",
  "128 pixels x 64 or 128 output channels a block, 64 K a stage; cin % 8 != 0 takes a direct kernel",
  "bf16 image, weight and bias, fp32 accumulate, one rounding",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGenBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_conv2d_nhwc, nullptr, r2d_rad_layout_conv_tap, r2d_rad_relayout_conv_tap,
  nullptr, r2d_rad_unrelayout_conv_tap },

/* -------------------------------------------------------------------------- audio generation */
{ "conv1d_bf16", "conv1d", "conv",
  "a 1-D convolution over sequences as an implicit GEMM over (tap, cin), the weight tap-major",
  "128 rows x 64 or 128 output channels a block, 64 K a stage; cin % 8 != 0 or cout < 16 takes a "
  "direct kernel",
  "bf16 rows, weight, bias and residual, fp32 accumulate, one rounding; act none, tanh or clamp",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGenBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_conv1d, nullptr, r2d_rad_layout_conv1d_tap,
  r2d_rad_relayout_conv1d_tap, nullptr, r2d_rad_unrelayout_conv1d_tap },

{ "conv_t1d_bf16", "conv_t1d", "conv",
  "a transposed 1-D convolution as one implicit GEMM a phase over its one or two taps, the "
  "weight phase-major",
  "128 input rows x 64 or 128 output channels a block, a grid slice a phase; cin % 8 == 0",
  "bf16 rows, weight and bias, fp32 accumulate, one rounding",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cGenBf16), NOTUNE,
  nullptr, nullptr, r2d_rad_conv_t1d, nullptr, r2d_rad_layout_convt_phase,
  r2d_rad_relayout_convt_phase, nullptr, r2d_rad_unrelayout_convt_phase },

{ "quant_cols_fp8_bf16", "quant_cols_fp8", "quant",
  "E4M3 codes with one scale per column over every row: two passes, column maxima over 32 row "
  "chunks then the codes",
  "n a multiple of 8, a thread eight columns; the chunks' maxima in scratch",
  "bf16 in, E4M3 out at its own pitch, f32 scale per column",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cQuantCols), NOTUNE,
  nullptr, nullptr, r2d_rad_quant_cols_fp8, r2d_rad_quant_cols_fp8_scratch },

{ "vsa_select_h128_bf16", "vsa_select", "attn",
  "video sparse attention's tile selection: f32 tile means of q, k (and v), f32 tile scores, the "
  "top k video tiles of each video query tile ascending, and the coarse softmax over the tiles "
  "times the v means",
  "head_dim 128, 4 x 4 x 4 tiles, at most 3072 tiles; the k and v means of a group of heads in "
  "scratch, eight (four above 1536 tiles) query tiles a workgroup",
  "bf16 q / k / v / coarse, i32 segs / geom / sel; f32 means, scores and softmax",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cVsa), NOTUNE,
  nullptr, nullptr, r2d_rad_vsa_select, r2d_rad_vsa_select_scratch },

{ "attn_vsa_h128_bf16", "attn_vsa", "attn",
  "block-sparse attention over the selected 64-row tiles, with the gated coarse term",
  "head_dim 128, 4 x 4 x 4 tiles, a workgroup two query tiles of one head walking the merge of "
  "their key tiles, each tile's rows computed from the geometry; the int8 Q.K form (k_i8 / "
  "k_scale)",
  "bf16 q / k / v / coarse / gate / out, i32 segs / geom / sel; bf16 operands, fp32 accumulate; "
  "or i8 Q.K codes, i32 accumulate; or E4M3 V codes and P, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cVsa), NOTUNE,
  nullptr, nullptr, r2d_rad_attn_vsa },

/* ------------------------------------------------------------------- a video latent upscaler */
{ "conv3d_ndhwc_bf16", "conv3d_ndhwc", "conv",
  "a 3 x 3 x 3 video convolution as an implicit GEMM over (tap, cin): the weight stored tap-major "
  "and read into registers, the voxels' tap neighbours staged through LDS",
  "128 voxels x 128 output channels a block, 64 K a stage; k = kt = 3, cin % 8 == 0 (a multiple "
  "of 64 decodes the tap once per cin / 64 stages); row pitches honoured, res may alias y",
  "bf16 voxels, weight and residual, bf16 or f32 bias, fp32 accumulate",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cConv3d), NOTUNE,
  nullptr, nullptr, r2d_rad_conv3d_ndhwc, nullptr, r2d_rad_layout_conv3d_tap,
  r2d_rad_relayout_conv3d_tap, nullptr, r2d_rad_unrelayout_conv3d_tap },

#define R2D_DS41_ROWS
#include "r2d_ds41_elem.inc"
#include "r2d_ds41_sparse.inc"
#include "r2d_ds41_ggml.inc"
#include "r2d_ds41_walk.inc"
#undef R2D_DS41_ROWS

/* ------------------------------------------------------------------- Mistral 5 / NemoChonk */
{ "wide_res_init_bf16", "wide_res_init", "norm",
  "broadcast [M, n] embeddings into S FP32 wide residual streams [M, S*n]",
  "any M, n >= 1, streams 1..8",
  "bf16/f32 in, f32/bf16 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcWideRes), NOTUNE,
  nullptr, nullptr, r2d_rad_wide_res_init },

{ "wide_res_read_rmsnorm_bf16", "wide_res_read_rmsnorm", "norm",
  "sigmoid-weighted sum of S FP32 wide residual streams followed by RMSNorm",
  "any M, n >= 1, streams 1..8",
  "f32 streams, f32 read_logit, f32/bf16 norm_w, bf16/f32 out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcWideRes), NOTUNE,
  nullptr, nullptr, r2d_rad_wide_res_read_rmsnorm },

{ "wide_res_write_bf16", "wide_res_write", "norm",
  "in-place wide residual update R[s] = (1 - max_forget*sigmoid(-ret[s]))*R[s] + 2*sigmoid(wl[s])*u",
  "any M, n >= 1, streams 1..8",
  "f32 streams inout, bf16/f32 u, f32 write/ret logits",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcWideRes), NOTUNE,
  nullptr, nullptr, r2d_rad_wide_res_write },

{ "clamped_relu2_bf16", "clamped_relu2", "elem",
  "y = (max(0, C * tanh(x / C)))^2",
  "any M, n >= 1",
  "bf16/f32 in and out, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcClampedRelu2), NOTUNE,
  nullptr, nullptr, r2d_rad_clamped_relu2 },

{ "gdp_conv_step_bf16", "gdp_conv_step", "gdn",
  "NemoChonk GDP causal depthwise conv1d (width 2..16, no bias) + SiLU with rolling per-seq state",
  "any M, channels >= 1, width 2..16, varlen cu_seqlens",
  "bf16/f32 x, weight, state inout, y out; i32 cu/slots/pos",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcGdpConv), NOTUNE,
  nullptr, nullptr, r2d_rad_gdp_conv_step },

{ "gdp_recurrence_bf16", "gdp_recurrence", "gdn",
  "register-resident wave32 N_H-step Householder Gated DeltaProduct recurrence (FP32 state)",
  "k_dim <= 128, v_dim <= 64, num_householder 1..8, varlen cu_seqlens",
  "bf16/f32 q/k/v/a/b/o, f32 A_log/dt_bias/state, i32 cu/slots/pos",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcGdpRec), NOTUNE,
  nullptr, nullptr, r2d_rad_gdp_recurrence },

{ "gdp_rmsnorm_gated_bf16", "gdp_rmsnorm_gated", "gdn",
  "Mamba2-order gated RMSNorm: y = RMSNorm(o * SiLU(z), eps) * w per head",
  "head_dim <= 256, one wave32 per (token, head)",
  "bf16/f32 o/z/w/y, fp32 arithmetic",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcGdpGnorm), NOTUNE,
  nullptr, nullptr, r2d_rad_gdp_rmsnorm_gated },

{ "quant_fp8_pow2_bf16", "quant_fp8_pow2", "quant",
  "per-row E4M3 quantization with upward power-of-two F32 scale (no WHT)",
  "any M, n >= 1, one wave32 per row",
  "bf16/f32 in, fp8_e4m3 codes + f32 scale out",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcQuantFp8Pow2), NOTUNE,
  nullptr, nullptr, r2d_rad_quant_fp8_pow2 },

{ "dsa_index_store_fp8", "dsa_index_store", "attn",
  "scatter token-level FP8 indexer keys and F32 scales into paged U8 cache",
  "n % 4 == 0, block_size >= 1",
  "fp8_e4m3 k, f32 k_scale, i32 slot_mapping, u8 paged cache",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcDsaIdxStore), NOTUNE,
  nullptr, nullptr, r2d_rad_dsa_index_store },

{ "dsa_token_score_fp8", "dsa_token_score", "attn",
  "wave32 software-E4M3 Lightning Indexer ReLU dot-product scoring over causal remote range",
  "heads 1..64, n 4..256 (n % 4 == 0), window >= 0, block_size >= 1",
  "fp8_e4m3 q, f32 qs/gate/scores, u8 paged cache, i32 block_table/pos/cu",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcDsaScore), NOTUNE,
  nullptr, nullptr, r2d_rad_dsa_token_score },

{ "dsa_token_select_f32", "dsa_token_select", "attn",
  "wave32 deterministic 4-pass radix top-k union local window -> physical token slots",
  "topk >= 1, window >= 0, block_size >= 1",
  "f32 scores, i32 block_table/pos/cu/slots/length",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcDsaSelect), NOTUNE,
  nullptr, nullptr, r2d_rad_dsa_token_select },

{ "sparse_mqa_attn_bf16", "sparse_mqa_attn", "attn",
  "wave32 online-softmax NoPE Sparse MQA (n_kv_heads=1) over selected physical slots",
  "head_dim <= 512, max_sel >= 1, block_size >= 1, BF16 or FP8 E4M3 paged KV cache",
  "bf16/f32 q/out, bf16/fp8_e4m3 paged kv, i32 slots/len, fp32 softmax",
  RAD_DOMAIN_DEVICE, R2D_PRIO_ONLY,
  ROW(cNcSparseMqa), NOTUNE,
  nullptr, nullptr, r2d_rad_sparse_mqa_attn, r2d_rad_sparse_mqa_attn_scratch },
#define R2D_HY4_ROWS
#include "r2d_hy4_ops.inc"
#undef R2D_HY4_ROWS
};

/* ================================================================================== the exports */

#ifndef R2D_BUILD_TARGET
#define R2D_BUILD_TARGET "gfx1030 gfx1031 gfx1032 gfx1034 gfx1035 gfx1036"
#endif

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libgfx1030",
    "0.1.0",
    "the RDNA2 (gfx103x) kernel library, validated on Radeon Pro V620 (gfx1030): DPP16 16x16x16 "
    "matrix emulation, paged and dense attention, gated delta net, all-reduce over P2P uncached "
    "VRAM or a host-memory mailbox, skinny and tiled quantised/IQR-V4 GEMMs, and rotate-and-"
    "quantise fusions; op schemas, row names and stored weight layouts shared with libr4d",
    /* This build's code-object targets, spelled as `RadDeviceProps::arch` (see libr3d's kInfo). */
    R2D_BUILD_TARGET,
};

/* r2d_record_dispatches' log, read by r2d_emit (r2d_emit.h). */
const void** r2d_dispatch_log = nullptr;
int          r2d_dispatch_cap = 0;
int          r2d_dispatch_n   = 0;

extern "C" int r2d_record_dispatches(const void** fns, int cap) {
    const int n = r2d_dispatch_n;
    r2d_dispatch_log = fns;
    r2d_dispatch_cap = fns ? cap : 0;
    r2d_dispatch_n   = 0;
    return n;
}

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

/* libr2d serves the gfx103x (RDNA2) family. On a machine with no gfx103x card, declining here
 * keeps it out cleanly so tools (rad-convert, rad-schemas) and other hardware are unaffected.
 *
 * The test reads the KFD topology (gfx_target_version 100300..100399 is the gfx103x family) rather
 * than asking a runtime, which open must not initialise. RAD_R2D_KFD_NODES overrides the KFD
 * nodes directory for host-only tests on cardless build machines. */
extern "C" int rad_plugin_open(void) {
    const char* root = std::getenv("RAD_R2D_KFD_NODES");
    if (!root || !*root) root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_E_UNSUPPORTED;
    bool r2d = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2)
            if (!std::strcmp(key, "gfx_target_version") && v >= 100300ull && v < 100400ull)
                r2d = true;
        std::fclose(f);
    }
    closedir(d);
    return r2d ? RAD_OK : RAD_E_UNSUPPORTED;
}

static const RadKernelSchemaSubset& plugin_schemas(void) {
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kKernels, (int)(sizeof(kKernels) / sizeof(kKernels[0])));
    return sub;
}
extern "C" int rad_kernel_schema_count(void) {
    return plugin_schemas().count;
}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& sub = plugin_schemas();
    if (i < 0 || i >= sub.count) return nullptr;
    return sub.items[i];
}
/* ================================================================================ the host twins
 *
 * Without peer access, the same collectives run with their mailbox in host memory. Every row using
 * one of the three all-reduce inits gets a twin: same op, kernel, launch, fini, priority and tuning
 * axes, `_host` appended to its name, device.p2p == 1 turned into device.p2p == 0, and the init
 * that puts every rank's exchange buffers in pinned host memory (r2d_ar_entry.hip, build). Exactly
 * one of a pair matches any machine.
 *
 * Twins are derived, so they cannot drift from the table. A collective row that does not require
 * device.p2p == 1 gets no twin, and r2d_selftest fails it. */
namespace {

struct HostTwin {
    RadKernelInfo              info;
    std::string                name, computes, shape;
    std::vector<RadConstraint> c;
};

RadInitFn host_init_for(RadInitFn f) {
    if (f == r2d_rad_ar_init)          return r2d_rad_ar_host_init;
    if (f == r2d_rad_ar_ln_init)       return r2d_rad_ar_ln_host_init;
    if (f == r2d_rad_ar_hc_wide_init)  return r2d_rad_ar_hc_wide_host_init;
    if (f == r2d_rad_ar_mhc_wide_init) return r2d_rad_ar_mhc_wide_host_init;
    return nullptr;
}

std::string replaced(std::string s, const char* from, const char* to) {
    const size_t at = s.find(from);
    if (at != std::string::npos) s.replace(at, std::strlen(from), to);
    return s;
}

const std::vector<HostTwin>& host_twins() {
    static const std::vector<HostTwin> v = [] {
        std::vector<HostTwin> t;
        for (const RadKernelInfo& k : kKernels) {
            const RadInitFn init = host_init_for(k.init);
            if (!init) continue;
            HostTwin h;
            h.c.assign(k.constraints, k.constraints + k.n_constraints);
            int p2p = 0;
            for (RadConstraint& c : h.c)
                if (!std::strcmp(c.key, RAD_FACT_P2P) && c.op == RAD_C_EQ && c.ival == 1) {
                    c.ival = 0;
                    ++p2p;
                }
            if (p2p != 1) continue;
            h.info = k;
            h.info.init = init;
            h.name = std::string(k.name) + "_host";
            h.computes = k.computes;
            if (h.computes.find("over P2P IPC scratch") != std::string::npos)
                h.computes = replaced(h.computes, "over P2P IPC scratch",
                                      "through a pinned host-memory mailbox");
            else
                h.computes += ", exchanged through a pinned host-memory mailbox";
            h.shape = replaced(replaced(k.shape, "all peer-accessible", "no peer access needed"),
                               "peer-accessible", "no peer access needed");
            t.push_back(std::move(h));
        }
        /* The strings are pointed into only once the vector has stopped growing. */
        for (HostTwin& h : t) {
            h.info.name          = h.name.c_str();
            h.info.computes      = h.computes.c_str();
            h.info.shape         = h.shape.c_str();
            h.info.constraints   = h.c.data();
            h.info.n_constraints = (int)h.c.size();
        }
        return t;
    }();
    return v;
}

}  /* namespace */

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0])) + (int)host_twins().size();
}
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    const int base = (int)(sizeof(kKernels) / sizeof(kKernels[0]));
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    if (i < base) return &kKernels[i];
    return &host_twins()[(size_t)(i - base)].info;
}

/* Which rows touch nothing but their operands and scratch (rad_abi.h). The exceptions keep state
 * between launches keyed on the stream (arrival counters, split workspaces allocated once), so only
 * the stream's ordering keeps two launches from sharing it:
 *
 *   hc_* and mtp_enter  r2d_hc_bf16.hip's mix counters, one block a stream
 *   gemm_w4a8_tiled,    the split tail's workspace and counters, one a (device, stream)
 *   gemm_w8a8_tiled
 *   every collective    the peer flags and exchange buffers the all-reduces own
 *
 * gemm_fp8a8_nt_m16's finisher counters are keyed on the stream and the output;
 * gemm_mxfp4a8_decode's (and gemm_mxfp4a8_decode_shortk's, the same entry) and
 * gemm_mxfp4a8_gated_gemv's split partials are the op's scratch and their arrival counters are keyed
 * on the output alone; router_gemm_topk_scatter_bf16's arrival counter belongs to its op instance
 * (taken at init, one per declared op and band). Concurrent launches never share these, so those
 * five rows are concurrent. A new row with stream-ordered state belongs in the list above.
 *
 *   lora_*              ordered on purpose: the core appends them behind the GEMM whose `y` they
 *                       update and refills the pools they read between steps with its own copies,
 *                       so they stay out of the replay's overlap analysis. */
extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (k->family && std::strcmp(k->family, "ar") == 0) return 0;
    static const char* const kStateful[] = {
        "hc_", "mtp_enter", "ar_", "gemm_w4a8_tiled", "gemm_w8a8_tiled", "lora_",
        /* Each model-local entry validates metadata before its dependent data launch
         * (r2d_nemotron_bf16.hip), as libr4d's. */
        "embed_attn_",
    };
    for (const char* p : kStateful)
        if (std::strncmp(k->name, p, std::strlen(p)) == 0) return 0;
    return 1;
}

/* Which rows can chain (RadKernelChainFn, rad_abi.h): every kernel their launch emits has a
 * chained form (r2d_chain.h) the launch selects from the `chain` parameter. A row joins this list
 * only once all of its kernels have one.
 *
 * libr2d has no chained forms yet: the plain kernels land first, each family's chained form is
 * added (and its row named here) once the plain form is measured on gfx1151. libr4d's list at the
 * same point in r2d_rows.cpp's source names the rows that will want one. */
/* Which rows can chain (rad_abi.h): libr4d's list, row for row. A row here whose libr2d launch has
 * no chained form yet emits its plain kernel, which the engine gives no record and keeps ordered by
 * the barrier bit, so the promise is safe before every launch has one; a launch gains the speedup
 * when it emits a kernel instantiated on `r4dchain` (r2d_chain.h). */
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    static const char* const kChained[] = {
        "gemm_w4a8_nt_m64",
        /* the split-KV decode and its merge (r2d_decode_launch_win); their prefill kernel stays
         * plain, and the backend chains only the kernels named r4dchain* */
        "attn_decode_h256_gqa2_i8", "attn_decode_h256_gqa2_bf16kv",
        "attn_qrow_decode_h256_gqa2_i8", "attn_qrow_decode_h256_gqa2_bf16kv",
        /* ...and their tree verify forms (O_TREE instances, the same launch) */
        "attn_qrow_tree_decode_h256_gqa2_i8", "attn_qrow_tree_decode_h256_gqa2_bf16kv",
        /* the fused junction: at two ranks its one-shot form at the decode width (a wider launch
         * stays plain), on the per-row, the grouped and the rotated int8 grids; at four ranks its
         * tail form (the two-shot with the junction after it) only */
        "ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8g", "ar_rmsnorm_quant_i8_4rank",
        "ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_iq8r",
        /* the 31B's full layers: the windowed attention and its merge (r2d_attn_paged_window.hip,
         * at decode heights) and the int8 quantiser before o_proj; h512 at every TP's gqa */
        "attn_qrow_h512_gqa2_i8kv", "attn_qrow_h512_gqa2_bf16kv",
        "attn_qrow_h512_gqa4_i8kv", "attn_qrow_h512_gqa4_bf16kv",
        "attn_qrow_h512_gqa8_i8kv", "attn_qrow_h512_gqa8_bf16kv",
        "attn_qrow_tree_h512_gqa2_i8kv", "attn_qrow_tree_h512_gqa2_bf16kv",
        "attn_qrow_tree_h512_gqa4_i8kv", "attn_qrow_tree_h512_gqa4_bf16kv",
        "attn_qrow_tree_h512_gqa8_i8kv", "attn_qrow_tree_h512_gqa8_bf16kv",
        "quant_act_i8g",
        /* DFlash2's query and context passes: the narrow fp8 GEMMs (the gated gate_up among
         * them), the activation quantiser, the norms, the conv projection, the opening
         * convolution and the verify-height reductions */
                "gemm_i8a8_nt_m16", "quant_act_fp8", "rmsnorm_bf16", "add_rmsnorm_bf16",
        /* IQ8R's decode chain: the narrow GEMM, the activation quantiser and the fused norm,
         * gated and gate producers. Of their 128-group twins the gated and gate producers are
         * in (below, beside the trellis GEMMs they feed); the other two stay out: a quantiser
         * chained between two plain GEMMs measured slower (IQ4R-S-V4, 8 sequences: 77.4
         * against 76.5 ms). */
        "gemm_iq8r_nt_m16", "had_quant_act_iq8r", "rmsnorm_had_quant_iq8r",
        "gated_had_quant_iq8r", "gate_had_quant_iq8r",
        "gemm_bf16_nt_m16", "gemm_bf16_nt_m64",
        "attn_dense_rope_h64_bf16", "attn_window_small_h64_gqa7_bf16kv",
        "attn_window_h64_gqa7_bf16kv", "attn_window_h64_gqa7_i8kv",
        "token_map_i32", "ds41_rope_rows_bf16",
        "ar_oneshot_4rank_exact", "ar_twoshot_4rank_exact",
        /* the two-rank one-shot at a decode-sized message, and the rotated wire's row for the
         * messages under its size floor, which the exact kernel carries */
        "ar_oneshot_2rank_wht6",
        /* the decode tail: the embedding, the sampled rows' gather, and the soft-cap (lm_head's
         * logits_gemm_i8 and ar_oneshot_2rank_exact have no r4dchain kernel form yet) */
        "embed_lookup_bf16", "gather_rows_bf16",
        "logit_softcap_bf16", "logit_softcap_f32",
        /* the vocab-parallel sampler's all-gather, and DFlash2's draft head, row top-k and merge */
        "ar_gather_4rank", "gemm_w8a8_nt_m64", "rowtopk_bf16", "rowtopk_merge",
        /* the weight read beside a collective (its blocks add before reading, r2d_prefetch.hip) */
        "prefetch",
        /* Flash-Next's decode pass: the connection's fused read, the fused router and the
         * routed trellis GEMM at decode heights (their other forms stay plain), the computed
         * trellis's GEMV and 16-token tile, plain and gated, and the 128-group gated and gate
         * quantisers (the gated one for E4M3 codes too, which the w4 experts read) */
        "hc_read_e4m3", "hc_write_read_e4m3", "hc_write_read_ar_e4m3", "hc_gather_write_read_ar_e4m3", "router_gemm_topk_scatter_bf16", "moe_gemm_iqr", "moe_gemm_iqr_mod4",
        "gemm_iqr_nt_m64", "gemm_iqr_multi_m4", "gemm_iqr_gated", "gated_had_quant_i8g", "gate_had_quant_i8g",
                "gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update_had_k128_v128_bf16",
        /* ...and the connection's write folded into the two-rank all-reduce, alone and behind
         * the routed gather (the exact wire's kernels; the rotated wire's stay plain) */
        "ar_hc_write", "ar_gather_hc_write",
        "ar_hc_write_4rank", "ar_gather_hc_write_4rank",
        "ar_mhc_post_collapse_rmsnorm_4rank", "ar_mhc_post_collapse_rmsnorm_4rank_ti8",
        "ar_mhc_post_3rank", "ar_mhc_post_4rank", "ar_mhc_post_4rank_ti8",
        "ar_mhc_post_collapse_rmsnorm_3rank",
        /* the routed GEMM's other formats at decode heights (r2d_moe.hip's decode band, the
         * sorted operand's down kernel among them) */
        "moe_gemm_w4a8", "moe_gemm_w4a8_mod4",
        "moe_gemm_i8a8", "moe_gemm_i8a8_mod4", "moe_gemm_w4a8i8", "moe_gemm_w4a8i8_mod4",
        /* the sparse-attention layers' selection: the fused work/block-key/tail-store, the WMMA
         * score, the per-query select (its split forms stay plain), and the norm-rope-gate
         * producers in front of the selection and of the attention */
        "qsa_score_bf16",
        "qsa_work_bkey_tail_bf16",
        "qsa_select_i32", "qk_norm_rope_gate",
        "qk_norm_rope_gate_kv_store_i8", "qk_norm_rope_gate_kv_store_bf16",
        "qk_norm_rope_gate_kv_store_i4r", "qk_norm_rope_gate_kv_store_i6r",
        /* ...and those layers' decode attention and its merge at Flash-Next's two geometries,
         * every cache layout (the forms with a gate folded into the merge stay plain) */
        "attn_decode_h256_gqa12_bf16kv", "attn_decode_h256_gqa12_i8",
        "attn_decode_h256_gqa6_bs4_bf16kv", "attn_decode_h256_gqa6_bs4_i8",
        "attn_decode_ghq_h256_gqa6_bs4_i8",
        "attn_decode_h256_gqa12_i4r", "attn_decode_h256_gqa6_bs4_i4r",
        "attn_decode_h256_gqa12_i6r", "attn_decode_h256_gqa6_bs4_i6r",
        /* Qwen4-35B-A3B's rotated 4-token-page decode rows (gqa4_bs4 / gqa8_bs4); existing
         * bf16kv / i8 rows stay unchained until benchmarked separately so upgrading does not
         * alter existing bf16/i8 paths. */
        "attn_decode_h256_gqa4_bs4_i4r", "attn_decode_h256_gqa4_bs4_i6r",
        "attn_decode_h256_gqa8_bs4_i4r", "attn_decode_h256_gqa8_bs4_i6r",
        /* ...and the dense layout's decode attention and merge at six query heads a KV head
         * (Qwen3.8-27B), the int8 and bf16 caches */
        "attn_decode_h256_gqa6_i8", "attn_decode_h256_gqa6_bf16kv",
        /* a layer's plain experts beside a quantised table: their bf16 routed GEMM with its run
         * map and the gated product between the pair, up to a decode step's routed slots */
        "moe_gemm_bf16", "silu_mul_bf16",
        /* the pass's single launches at decode heights: the connection's entry, the rotary table,
         * the n-gram block's gate and sum */
        "hc_enter_bf16", "rope_table_f32", "ngram_ids_i32", "logits_gemm_i8",
        "add_bf16", "mul_bf16",
        /* Gemma 3's decode layer: the GELU product, the bf16 cache's store, and its decode
         * attention and merge at two query heads a KV head */
        "gelu_mul_bf16", "kv_store_bf16", "attn_decode_h128_gqa2_bf16kv",
        "attn_decode_h128_gqa2_i8",
        /* the draft head's pass: its entry, the two-bit vocabulary GEMM (the quantiser with the
         * group sums it reads is quant_act_i8's other form) and the candidates' rescoring */
        "mtp_enter_bf16", "mtp_enter_e4m3", "gemm_w2a8_nt", "logit_rerank_i8",
        "logit_rerank_iqr",
        /* the plain bf16 decode layer of the small models: the rotary and the gate's sigmoid,
         * the split-KV decode and merge at four and eight query heads a KV head (Qwen3.5-0.8B
         * and siblings, MiniCPM5), and the windowed attention at head_dim 128 (Unlimited-OCR).
         * Not rope_rows_bf16, rmsnorm_rows_bf16 or causal_conv1d_bf16, though their launches have
         * chained forms: LFM2 and LFM3 issue them, and with them chained the 3B LFM2's
         * step was 1% slower (11.31 to 11.44 ms on one R9700), the long bf16 GEMMs between them
         * losing more to the kernels launched ahead than the launch gaps returned. */
        "sigmoid_bf16",
        "attn_decode_h256_gqa4_i8", "attn_decode_h256_gqa4_bf16kv",
        "attn_decode_h256_gqa8_bf16kv", "attn_decode_h256_gqa8_i8",
        "attn_decode_h128_gqa8_bf16kv", "attn_decode_h128_gqa8_i8",
        "attn_window_h128_gqa1_bf16kv", "attn_window_h128_gqa1_i8kv",
        "attn_qrow_h128_gqa1_bf16kv", "attn_qrow_h128_gqa1_i8kv",
        /* the routed experts' rows summed back to token order, where that is one launch. The gated
         * delta net's convolution and recurrent update as two ops (the plain-bf16 plugins) have
         * no chained form: tried, Qwen3.5-0.8B's step gained 1.5% and Qwen3.8-27B's as bf16
         * lost 2.5% (47.4 to 48.6 ms), its long bf16 GEMMs slowed by what launches ahead. */
        "moe_gather_bf16", "moe_gather_inv_bf16",
        /* a DFlash2 drafter's block: its windowed attention and merge at head_dim 128 and four
         * query heads a KV head, and the int8 cache's store */
        "attn_decode_h128_gqa4_i8", "attn_decode_h128_gqa4_bf16kv",
        "kv_store_i8", "kv_store_i4r", "kv_store_i6r", "dflash_conv_had_quant_i8g_bf16", "dflash_conv_add_rmsnorm_bf16",
    };
    for (const char* p : kChained)
        if (std::strcmp(k->name, p) == 0) return 2;
    /* The host-mailbox twins (host_twins, --p2p off) of the two-rank fused writes: the same
     * launcher and kernels as the rows they are generated from, so the same chained forms. Only
     * these two: the other collectives' twins have not been run chained through the mailbox. */
    /* libr2d's own beyond libr4d's list: rows whose libr2d launch has a chained form where
     * libr4d's has none or folds the op elsewhere (the tp1 hc_write, the rotated int8 quantiser's
     * row beside quant_act_i8g's, the grouped GEMM's gather). */
    static const char* const kChainedR2d[] = { "hc_write_bf16", "hc_read_bf16", "hc_write_read_bf16",
                                                "had_quant_act_i8g", "moe_gather_bf16" };
    for (const char* p : kChainedR2d)
        if (std::strcmp(k->name, p) == 0) return 2;
    static const char* const kChainedHostTwins[] = {
        "ar_mhc_post_3rank_host", "ar_hc_write_host", "ar_gather_hc_write_host",
        "ar_hc_write_4rank_host", "ar_gather_hc_write_4rank_host",
    };
    for (const char* p : kChainedHostTwins)
        if (std::strcmp(k->name, p) == 0) return 2;
    /* DeepSeek V4.1's decode pass, behind its opt-in (RADIANCE_DS41_CHAIN=1, deepseek41.cpp). */
    static const bool ds41 = [] {
        const char* s = std::getenv("RADIANCE_DS41_CHAIN");
        return s && !std::strcmp(s, "1");
    }();
    static const char* const kChainedDs41[] = {
        "gemm_nt_ggml_qk256_gemv", "gemm_nt_ggml_qk32_gemv", "logits_gemm_ggml_qk256_gemv",
        "logits_gemm_ggml_qk32_gemv", "embed_lookup_ggml_qk256", "embed_lookup_ggml_qk32",
        "moe_gemm_ggml_qk256_gemv", "moe_gemm_ggml_qk32_gemv",
        "moe_scatter_i32", "moe_scatter_inv_i32",
        "stream_gate_add_bf16", "quant_roundtrip_fp8_bf16",
        "quant_roundtrip_fp4_bf16", "mhc_mix_bf16", "mhc_collapse_bf16", "softmax_pool_bf16",
        "entry_store_bf16", "router_scored_topk_f32", "router_scored_topk_vl_f32",
        "embed_lookup_planes_bf16", "rmsnorm_rope_roundtrip_fp8_bf16",
        "rmsnorm_rope_roundtrip_fp4_bf16", "rope_rows_roundtrip_fp8_bf16",
        "rope_rows_roundtrip_fp4_bf16", "mhc_collapse_rmsnorm_bf16",
        "mhc_post_collapse_rmsnorm_bf16",
        "ds41_attn_sparse_sink_d512_bf16", "ds41_index_score_d128_bf16", "ds41_index_candidates",
        "ds41_index_topk",
    };
    if (ds41)
        for (const char* p : kChainedDs41)
            if (std::strcmp(k->name, p) == 0) return 2;
    return 0;
}

/* Which rows are collectives (rad_abi.h): every row whose init builds the all-reduce family's
 * exchange buffers, peer flags and handshake (standalone all-reduces and gathers, and norms and hc
 * writes with one folded in), plus each `_host` twin. Keyed on the init, since a cross-rank kernel
 * cannot run without the instance only these build. */
extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->init) return 0;
    const bool coll = host_init_for(k->init) != nullptr || k->init == r2d_rad_ar_host_init ||
                      k->init == r2d_rad_ar_ln_host_init || k->init == r2d_rad_ar_hc_wide_host_init ||
                      k->init == r2d_rad_ar_mhc_wide_host_init || k->init == r2d_rad_hc_wread_init ||
                      k->init == r2d_rad_ar_coarse_init;
    if (!coll) return 0;
    /* The rows that end the engine's link hold themselves, through `link_gate`, as soon as the
     * peers' pushes have landed over P2P (RAD_LINK_ENDED); through the host mailbox they leave it
     * to the engine (`in->host` keeps `early` 0, so the launch returns RAD_OK and the barrier
     * release stands).
     *
     * Invariant: a launch joins this list only if its device kernel calls r2d_ar_link_landed (or
     * an inlined 1-block coarse barrier helper performing the same odd-gate decrement) on
     * every path after its last handshake. A row answering 2 whose kernel does not decrement
     * leaves the gate odd, and every yielding DMA list on that card waits forever. The one-shot
     * family releases after its single handshake, the two-shot family after its second (its
     * reduce is fused with the phase-2 push); the 3- and 8-rank entries pass no gate and answer
     * 1. */
    static const RadLaunchFn kReleasing[] = {
        r2d_rad_ar_hc_write, r2d_rad_ar_gather_hc_write,
        r2d_rad_ar_oneshot_4rank_exact, r2d_rad_ar_twoshot_4rank_exact,
        r2d_rad_ar_twoshot_4rank_ti8, r2d_rad_ar_gather_4rank,
        r2d_rad_ar_gather_pack_4rank, r2d_rad_ar_rs_4rank_exact,
        r2d_rad_ar_hc_write_4rank, r2d_rad_ar_gather_hc_write_4rank,
        r2d_rad_ar_rmsnorm_quant_i8_4rank,
        r2d_rad_ar_mhc_post_collapse_rmsnorm, r2d_rad_ar_mhc_post_4rank,
        r2d_rad_hc_wread_ar,
        r2d_rad_hc_gwread_ar,
    };
    for (RadLaunchFn f : kReleasing)
        if (k->launch == f) return 2;
    return 1;
}

/* ------------------------------------------------------------------------ tuned config access
 *
 * The chosen point arrives as ordinary parameters: the core picks a point in the space above (from
 * the tune cache, RADIANCE_TUNE, or each axis's default) and appends it to RadArgs::p, so a launch
 * reads `sk` as it reads `M`.
 *
 * The fallback comes from the tables above, so each default is defined once, and a caller that
 * supplies no tuned key (rad-kbench, a selftest) runs what an untuned install runs. */
static int64_t tune_i(const RadArgs* a, const RadTunable* tab, int n, const char* key) {
    long long v = 0;
    if (rad_args_geti(a, key, &v)) return (int64_t)v;
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(tab[i].key, key)) return tab[i].deflt;
    return 0;
}
#define TUNE(a, tab, key) ((int)tune_i((a), (tab), NELEM(tab), (key)))

extern "C" void r2d_cfg_gemm(const RadArgs* a, R2dGemmCfg* out) {
    out->wv  = TUNE(a, tGemmSkinny, "wv");
    out->sk  = TUNE(a, tGemmSkinny, "sk");
    out->mb  = TUNE(a, tGemmSkinny, "mb");
    out->npw = TUNE(a, tGemmSkinny, "npw");
    out->nt  = TUNE(a, tGemmSkinny, "nt");
}

/* Maps a compiled tile arm to its (BM, BN) (see tGemmTiled); the only copy of this map. A call
 * checks `N % BN`, so a wrong BN here would silently compute a wrong answer. */
static void tile_bmbn(int arm, int prefill, R2dTileCfg* out) {
    struct Arm { int v, bm, bn; };
    static const Arm tiled[] = {
        { 0, 128, 256 }, { 6,  64, 256 }, { 10,  96, 256 }, { 12,  96, 128 }, { 57, 160, 128 },
        { 59, 128, 128 }, { 114, 80, 128 }, { 124, 64, 128 }, { 125, 112, 128 },
        { 126, 160, 128 }, { 128, 32, 128 }, { 129, 48, 128 }, { 138, 48, 256 },
        { 139, 112, 256 }, { 146, 144, 128 },
    };
    /* Every prefill arm listed is a shape ablation of BM 128 x BN 256 except the four that say
     * otherwise in their own name. */
    static const Arm pf[] = {
        { 0, 128, 256 }, { 2, 128, 256 }, { 3, 128, 256 }, { 5, 128, 256 }, { 6, 128, 256 },
        { 8,  64, 256 }, { 9,  96, 256 }, { 10, 128, 128 }, { 13, 64, 256 }, { 14, 256, 128 },
        { 27, 128, 256 }, { 28, 128, 256 }, { 29, 128, 256 }, { 30, 128, 256 },
    };
    const Arm* t = prefill ? pf : tiled;
    const int  n = prefill ? NELEM(pf) : NELEM(tiled);
    for (int i = 0; i < n; ++i)
        if (t[i].v == arm) { out->variant = arm; out->bm = t[i].bm; out->bn = t[i].bn; return; }
    /* An unknown arm falls back to the default rather than guessing a tile width. The loader
     * refuses a default outside its value list, so arm 0 is always reachable. */
    out->variant = 0; out->bm = 128; out->bn = 256;
}

extern "C" void r2d_cfg_tiled(const RadArgs* a, R2dTileCfg* out) {
    tile_bmbn(TUNE(a, tGemmTiled, "tile"), 0, out);
}
extern "C" void r2d_cfg_prefill(const RadArgs* a, R2dTileCfg* out) {
    tile_bmbn(TUNE(a, tGemmPrefill, "tile"), 1, out);
}
extern "C" void r2d_cfg_mxfp4_decode(const RadArgs* a, R2dMxDecCfg* out) {
    out->ks = TUNE(a, tGemmMxfp4Decode, "ks");
    out->bk = TUNE(a, tGemmMxfp4Decode, "bk");
    out->nt = TUNE(a, tGemmMxfp4Decode, "nt");
}
extern "C" void r2d_cfg_mxfp4_tiled(const RadArgs* a, R2dMxTileCfg* out) {
    out->tn = TUNE(a, tGemmMxfp4Tiled, "tn");
}
extern "C" void r2d_cfg_split(const RadArgs* a, R2dSplitCfg* out) {
    out->splits = TUNE(a, tAttnSplit, "splits");
}
/* Four- and eight-rank collectives of at least kArFenceFromElems elements take drain 1, every thread's full
 * system fence before the flag, instead of the per-wave store wait. Without it a peer has been seen
 * to read stale scratch on 4x R9700 behind an EPYC root complex: a prefill all-reduce at the first
 * reuse of a double-buffered slot, on a freshly started server. The publisher's single writeback
 * and Relaxed Ordering off do not prevent it; the fence does, and the mechanism below it is not
 * known. The threshold, 24 rows of a 5376-wide trunk, lies above every decode and verify height
 * and below every prefill chunk, so decode pays nothing (the fence would cost it about 0.7%) and a
 * four-rank prefill about 0.5-0.8%. Two ranks have their own handshake and never take it. The
 * bytes are the same either way; only when the flag goes out moves. */
static constexpr long long kArFenceFromElems = 131072;

extern "C" void r2d_cfg_ar(const RadArgs* a, R2dArCfg* out) {
    out->nblocks  = TUNE(a, tAr, "nblocks");
    out->nthreads = TUNE(a, tAr, "nthreads");
    out->drain    = TUNE(a, tAr, "drain");
    out->acq      = TUNE(a, tAr, "acq");
    out->pub      = 1;                 /* not an axis; see the note at tAr */
    /* Operand 0 is the message on every collective that reads this (all_reduce's x, a junction's
     * [M, n] input, all_gather's source). */
    const long long ws = r2d_geti_or(a, "world_size", a->world_size);
    if (a && a->t && a->n_t > 0 && rad_tensor_numel(&a->t[0]) >= kArFenceFromElems &&
        (ws == 4 || ws == 8))
        out->drain = 1;
}
extern "C" int r2d_cfg_ar_tail(const RadArgs* a) {
    return TUNE(a, tArQ84, "tail");
}
extern "C" int r2d_cfg_prefetch_nb(const RadArgs* a) {
    return TUNE(a, tPrefetch, "nb");
}
extern "C" long r2d_cfg_ar_ts_min(const RadArgs* a) {
    return (long)tune_i(a, tAr, NELEM(tAr), "ts_min");
}
extern "C" void r2d_cfg_topk(const RadArgs* a, R2dTopkCfg* out) {
    out->rc  = 0;                      /* derived from pt1 at issue; see the note at tTopk */
    out->nch = TUNE(a, tTopk, "nch");
    out->pt1 = TUNE(a, tTopk, "pt1");
}
extern "C" void r2d_cfg_mv(const RadArgs* a, R2dMvCfg* out) {
    out->rb = TUNE(a, tMv, "rb");
}
extern "C" int r2d_cfg_rmsq8_reg(const RadArgs* a) {
    return TUNE(a, tRmsQ8, "reg");
}
