/* cdna_rows.cpp -- the libcdna row table, tuning axes, and plugin entry points for AMD CDNA1
 * (gfx908, Instinct MI100, Wave64). Op schemas are shared via abi/rad_op_schemas.h; hardware-
 * neutral GPU ops are delegated to libgeneric (rad_plugin_uses_generic() -> 1).
 *
 * Pure host C++ (no HIP).
 */

#include "cdna_plugin.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"

#ifndef CDNA_BUILD_TARGET
#define CDNA_BUILD_TARGET "gfx908"
#endif

#include <dirent.h>
#include <unistd.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

/* ================================================================== tuning & config helpers */

static const int64_t kNt[]    = { 0, 1 };
static const int64_t kImpl2[] = { 0, 1 };

static const RadTunable tImpl2[] = {
    { "impl", kImpl2, NELEM(kImpl2), 0,
      "0 = LDS table E4M3 decode, 1 = per-byte ALU E4M3 decode" }
};

static const RadTunable tGemmM16[] = {
    { "nt", kNt, NELEM(kNt), 1, "non-temporal weight streaming" }
};

static int impl_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c)
{
    (void)p; (void)n_p;
    const long long impl = rad_param_geti(c, n_c, "impl", 0);
    return impl >= 0 && impl <= 1;
}

static long long tune_i(const RadArgs* a, const RadTunable* t, int n, const char* key)
{
    if (a && a->p)
        for (int i = 0; i < a->n_p; ++i)
            if (a->p[i].key && !std::strcmp(a->p[i].key, key) && a->p[i].kind == RAD_P_INT)
                return a->p[i].ival;
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(t[i].key, key)) return t[i].deflt;
    return 0;
}

extern "C" void cdna_cfg_gemm(const RadArgs* a, CdnaGemmCfg* out)
{
    out->sk   = 1;
    out->kb   = 128;
    out->nt   = (int)tune_i(a, tGemmM16, NELEM(tGemmM16), "nt");
    out->impl = (int)tune_i(a, tImpl2, NELEM(tImpl2), "impl");
}

extern "C" void cdna_cfg_split(const RadArgs* a, CdnaSplitCfg* out)
{
    long long s = 0;
    if (a && rad_args_geti(a, "splits", &s) && s > 0) out->splits = (int)s;
    else out->splits = 0;
}

extern "C" void cdna_cfg_mv(const RadArgs* a, CdnaMvCfg* out)
{
    (void)a;
    out->rb = 4;
}

/* ================================================================== constraints */

static const RadConstraint cGdnKktSolve[]  = { C_EQ("head_k", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnChunkScan[] = { C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnConvRecurrent[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128), C_GE("q_len", 1)
};
static const RadConstraint cGdnRecurrent[] = { C_EQ("head_k", 128), C_EQ("head_v", 128) };
/* cdna_gdp.hip: head_k compiled in, head_v whole 32-row slices (an anchor group a workgroup).
 * gdp_chunk walks the rows token by token (a pipelined recurrent kernel), so it serves every
 * householder count and any `chunk` (equal to any block to summation order). */
static const RadConstraint cGdpUpdate[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 1), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("mode", "prefill verify"), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpChunk[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 1), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("dtype", "bf16"),
};
/* cdna_gdp_mixer.hip: the 4-tap conv at dilation 1; cdna_quant.hip: the GDP output tail. */
static const RadConstraint cPleConvW4[] = {
    C_IN("dtype", "bf16"), C_EQ("width", 4), C_EQ("dilation", 1), C_GE("n", 1),
};
static const RadConstraint cGdpGateHadI8g[] = {
    C_GE("M", 1), C_DIV("n", 128), C_GE("head_dim", 64), C_LE("head_dim", 128), C_DIV("head_dim", 64), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNtBias[]    = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1) };
static const RadConstraint cAttnDenseBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 2), C_LE("head_dim", 1152), C_GE("gqa", 1)
};
static const RadConstraint cQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 4)
};
static const RadConstraint cQuantFp8G32[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 32), C_DIV("n", 32)
};
static const RadConstraint cMoeMx[] = {
    C_GE("M", 1), C_LE("M", 32767), C_GE("N", 1), C_DIV("K", 128),
    C_GE("n_expert", 2), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
    C_EQ("group", 128), C_IN("dtype", "mxfp4a8"),
};
static const RadConstraint cQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 4)
};
static const RadConstraint cQuantI8g256[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 4)
};
static const RadConstraint cGateQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 128)
};
static const RadConstraint cRmsQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 4)
};
static const RadConstraint cHadQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 128)
};
static const RadConstraint cHadQuantIq8r[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 256)
};
static const RadConstraint cGatedHadQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 128)
};
static const RadConstraint cGatedHadQuantIq8r[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 256)
};
static const RadConstraint cDequantFp8[] = {
    C_IN("dtype", "fp8_e4m3"), C_GE("group", 1), C_GE("n", 1)
};
static const RadConstraint cDequantI8[] = {
    C_IN("dtype", "i8"), C_GE("group", 1), C_GE("n", 1)
};
static const RadConstraint cGemmM16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 16), C_DIV("K", 8), C_GE("N", 1)
};
static const RadConstraint cGemmM16F16[] = {
    C_IN("dtype", "f16"), C_GE("M", 1), C_LE("M", 16), C_DIV("K", 8), C_GE("N", 1)
};
static const RadConstraint cGemmNTTiled[] = {
    C_IN("dtype", "bf16"), C_GE("M", 17), C_DIV("K", 8), C_GE("N", 8)
};
static const RadConstraint cLogitsGemm[] = {
    C_GE("M", 1), C_GE("n_vocab", 4), C_DIV("n_embd", 32)
};
static const RadConstraint cGemmQI8a8M16[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 128),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQI8a8Tiled[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 128),
    C_GE("M", 65), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQIq8rM16[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 256),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 256), C_GE("N", 1)
};
static const RadConstraint cGemmQIq8rTiled[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 256),
    C_GE("M", 65), C_DIV("K", 256), C_GE("N", 1)
};
static const RadConstraint cGemmQIqr[] = {
    C_IN("dtype", "i8a8h"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16)
};
static const RadConstraint cEmbedIqr[] = { C_IN("dtype", "bf16"), C_DIV("n_embd", 128) };
static const RadConstraint cLogitsVocabIqr[] = { C_IN("dtype", "bf16"), C_DIV("n_embd", 128) };
static const RadConstraint cGemmQGatedIqr[] = {
    C_IN("dtype", "i8a8h"), C_EQ("group", 128), C_IN("act", "silu sigmoid"),
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256)
};
static const RadConstraint cGemmQMxfp4a8[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 32), C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cConvNhwc[]  = { C_IN("dtype", "bf16") };
static const RadConstraint cAttnCrossBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 64), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("gqa", 1), C_LE("causal", 1)
};
static const RadConstraint cGemmQW4a16M64[] = {
    C_IN("dtype", "w4a16_asym"), C_EQ("group", 128),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQW4a8i8[] = {
    C_IN("dtype", "w4a8i8_asym"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQW4a8[] = {
    C_IN("dtype", "w4a8"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQW2a8[] = {
    C_IN("dtype", "w2a8"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a16[] = {
    C_IN("dtype", "fp8a16"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 1), C_LE("M", 8), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a8M16[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 1), C_LE("M", 16), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a8Tiled[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 17), C_DIV("K", 128), C_GE("N", 1)
};

#define CDNA_ATTN_CONSTRAINTS(hd, gqa)                                                         \
    static const RadConstraint cAttnBf16_h##hd##_gqa##gqa[] = {                                \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),                                     \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_DIV("block_size", 4), C_LE("block_size", 16), C_GE("q_len", 1)       \
    };                                                                                         \
    static const RadConstraint cAttnFp8_h##hd##_gqa##gqa[] = {                                 \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),                                 \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_DIV("block_size", 4), C_LE("block_size", 16), C_GE("q_len", 1)       \
    };                                                                                         \
    static const RadConstraint cAttnI8_h##hd##_gqa##gqa[] = {                                  \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),                                       \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_DIV("block_size", 4), C_LE("block_size", 16), C_GE("q_len", 1)       \
    };

CDNA_ATTN_CONSTRAINTS(128, 1)
CDNA_ATTN_CONSTRAINTS(128, 2)
CDNA_ATTN_CONSTRAINTS(128, 4)
CDNA_ATTN_CONSTRAINTS(128, 8)
CDNA_ATTN_CONSTRAINTS(128, 6)
CDNA_ATTN_CONSTRAINTS(128, 12)
CDNA_ATTN_CONSTRAINTS(128, 16)
CDNA_ATTN_CONSTRAINTS(256, 1)
CDNA_ATTN_CONSTRAINTS(256, 2)
CDNA_ATTN_CONSTRAINTS(256, 4)
CDNA_ATTN_CONSTRAINTS(256, 8)
CDNA_ATTN_CONSTRAINTS(256, 6)
CDNA_ATTN_CONSTRAINTS(256, 12)
CDNA_ATTN_CONSTRAINTS(256, 16)
CDNA_ATTN_CONSTRAINTS(512, 1)
CDNA_ATTN_CONSTRAINTS(512, 2)
CDNA_ATTN_CONSTRAINTS(512, 4)
CDNA_ATTN_CONSTRAINTS(512, 8)
CDNA_ATTN_CONSTRAINTS(512, 16)

#undef CDNA_ATTN_CONSTRAINTS

#define CDNA_ATTN_ROWS(hd, gqa)                                                                \
    { "attn_paged_bf16_h" #hd "_gqa" #gqa, "attn_paged", "attn",                               \
      "Wave64 paged attention over a bf16 KV cache, causal/non-causal and sliding window",     \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_fp8_h" #hd "_gqa" #gqa, "attn_paged", "attn",                                \
      "Wave64 paged attention over an E4M3 KV cache, causal/non-causal and sliding window",    \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_bf16_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                     \
      "Wave64 paged attention with q read at its own row pitch (bf16 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_fp8_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                      \
      "Wave64 paged attention with q read at its own row pitch (E4M3 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_bf16_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                   \
      "Wave64 non-causal paged attention with sliding window behind query (bf16 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_fp8_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                    \
      "Wave64 non-causal paged attention with sliding window behind query (E4M3 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_bf16_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",         \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (bf16)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_fp8_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",          \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (E4M3)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_i8_h" #hd "_gqa" #gqa, "attn_paged", "attn",                                 \
      "Wave64 paged attention over an int8 KV cache with per-token-head f16 scales",           \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_i8_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                       \
      "Wave64 paged attention with q read at its own row pitch (int8 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_i8_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                     \
      "Wave64 non-causal paged attention with sliding window behind query (int8 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_i8_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",           \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (int8)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16 or 4; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged },

static const RadConstraint cLoraShrink[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576),
    C_IN("dtype", "bf16 f16 f32 fp8_e4m3 fp8_e5m2 i8")
};
static const RadConstraint cLoraExpand[] = {
    C_GE("R", 1), C_LE("R", 65536), C_GE("S", 1), C_LE("S", 1048576), C_IN("dtype", "bf16 f16 f32")
};

static const RadConstraint cAttnPS[]      = { C_GE("head_dim", 64), C_LE("head_dim", 128), C_DIV("head_dim", 64), C_GE("gqa", 1), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16") };

/* ================================================================== the rows */

static const RadConstraint cLogitRerank[] = { C_GE("R", 1), C_LE("R", 32), C_DIV("n_embd", 8) };

static const RadConstraint cHcBf16[]     = { C_IN("dtype", "bf16"), C_GE("hc", 2) };
static const RadConstraint cMoeScatter[] = { C_GE("n_expert", 1), C_LE("n_expert", 512) };
static const RadConstraint cMoeGather[]  = { C_IN("dtype", "bf16") };
static const RadConstraint cGemvSmallN[] = { C_IN("dtype", "bf16"), C_LE("N", 4), C_DIV("K", 8) };
static const RadConstraint cRouterGemm[] = { C_IN("dtype", "bf16"), C_LE("n_expert", 512), C_LE("top_k", 32), C_DIV("K", 8) };
static const RadConstraint cHcRead[]   = { C_IN("dtype", "bf16"), C_GE("hc", 2), C_LE("hc", 8), C_DIV("lowrank", 32), C_DIV("n", 16) };
static const RadConstraint cMtpEnter[] = { C_IN("dtype", "bf16"), C_GE("hc", 2), C_LE("hc", 8), C_DIV("n", 32) };
/* IQR experts (IQ4R-V4's gate_up): every class at one geometry, one part. */
static const RadConstraint cMoeIqr[] = {
    C_IN("dtype", "i8a8h"), C_DIV("N", 16), C_DIV("K", 128), C_GE("n_expert", 1),
    C_LE("n_expert", 1024), C_GE("top_k", 1), C_EQ("group", 128),
    C_IN("a_order", "token sorted")
};
static const RadConstraint cMoeW4nl[] = { C_IN("dtype", "w4nl64a8i8h w4nl32a8i8h"), C_DIV("K", 128), C_IN("a_order", "token sorted") };
static const RadConstraint cQsaScore[]   = { C_IN("dtype", "bf16"), C_LE("n", 128), C_DIV("n", 2) };
static const RadConstraint cFiltElem[]   = { C_IN("dtype", "bf16 f32"), C_GE("n", 1) };
static const RadConstraint cUnshuffle[]  = { C_IN("dtype", "bf16 f32"), C_GE("C", 1), C_GE("r", 1) };
static const RadConstraint cConv2dDw[]   = { C_IN("dtype", "bf16"), C_GE("n", 1), C_GE("width", 1), C_GE("k", 1), C_IN("act", "none gelu") };
static const RadConstraint cAttnSwin[]   = { C_IN("dtype", "bf16"), C_GE("head_dim", 1), C_LE("head_dim", 64), C_GE("n_head", 1) };
static const RadConstraint cXca[]        = { C_IN("dtype", "bf16"), C_GE("head_dim", 1), C_LE("head_dim", 64), C_GE("n_head", 1) };
static const RadConstraint cGateMix[]    = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cPoolWide[]   = { C_IN("dtype", "bf16"), C_GE("n", 1), C_GE("k", 1024) };

/* NemoChonk's elementwise ops (cdna_nemochonk_elem.hip, libr4d's rows carried over). */
static const RadConstraint cRelu2Clamped[] = { C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16") };
static const RadConstraint cRouterSigScat[] = { C_GE("M", 1), C_LE("M", 64), C_LE("n_expert", 512), C_LE("top_k", 32) };
static const RadConstraint cWresHq[] = { C_GE("M", 1), C_DIV("n", 128), C_LE("n", 8192), C_GE("streams", 1), C_LE("streams", 8), C_GE("group", 128), C_LE("group", 256), C_IN("dtype", "bf16") };
static const RadConstraint cRelu2HadI8g[] = { C_GE("M", 1), C_DIV("n", 128), C_GE("group", 128), C_LE("group", 256), C_IN("dtype", "bf16") };
static const RadConstraint cGemmQEpiFp8[] = { C_IN("dtype", "i8a8h"), C_EQ("group", 128), C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 32), C_EQ("out_group", 32) };
static const RadConstraint cGemmQEpiR2[] = { C_IN("dtype", "i8a8h"), C_EQ("group", 128), C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_DIV("N", 128) };
static const RadConstraint cGateHadI8g[] = { C_GE("M", 1), C_DIV("n", 128), C_GE("group", 128), C_LE("group", 256), C_IN("dtype", "bf16") };
static const RadConstraint cSconvW4[] = { C_IN("dtype", "bf16"), C_EQ("width", 4), C_GE("heads", 0),
                                          C_DIV("n", 8) };
static const RadConstraint cAttnResMix1[] = { C_GE("n_state", 0), C_LE("n_state", 7), C_EQ("n_query", 1),
                                              C_LE("n", 3072), C_IN("dtype", "bf16") };
/* libr4d's Inkling 2 fusions (cdna_ink_fused.hip), at libr4d's constraints */
static const RadConstraint cLoopCtl[] = {
    C_GE("M", 1), C_LE("M", 16), C_GE("n", 1), C_LE("n", 8192),
    C_GE("rank", 1), C_LE("rank", 256), C_IN("dtype", "bf16"),
};
static const RadConstraint cLoopCtlBlend[] = { C_GE("n", 1), C_IN("dtype", "bf16") };
static const RadConstraint cKvClipNormStoreBf16[] = {
    C_GE("block_size", 1), C_DIV("head_dim", 4), C_LE("head_dim", 256), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cKvClipNormStoreI8[] = {
    C_GE("block_size", 1), C_DIV("head_dim", 4), C_LE("head_dim", 256), C_IN("kv_dtype", "i8"),
};
static const RadConstraint cQrL2Clip[] = {
    C_GE("nq", 1), C_GE("gq", 1), C_GE("nr", 1), C_GE("gr", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cAttnResMixMulti[] = { C_GE("n_state", 0), C_LE("n_state", 15), C_IN("dtype", "bf16") };
static const RadConstraint cAttnRel[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8"), C_EQ("head_dim", 128), C_EQ("gqa", 3),
    C_EQ("block_size", 16), C_GE("q_len", 1), C_GE("d_rel", 1), C_LE("d_rel", 32), C_GE("extent", 1)
};
static const RadConstraint cRelu2QFp8[] = { C_GE("M", 1), C_DIV("n", 32), C_EQ("group", 32), C_IN("dtype", "bf16") };
static const RadConstraint cWres[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16") };
static const RadConstraint cWresWrn[] = {
    C_GE("M", 1), C_GE("n", 1), C_LE("n", 8192), C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16") };
/* NemoChonk's sparse attention and the DSA indexer (cdna_sdsa.hip, cdna_dsa_index.hip): libr4d's
 * row names and limits, so the same checks apply. */
static const RadConstraint cDsaIndexStore[] = { C_GE("M", 1), C_EQ("n", 128), C_GE("block_size", 1) };
static const RadConstraint cDsaTokenScore[] = {
    C_GE("M", 1), C_LE("M", 65535), C_EQ("n", 128), C_GE("heads", 1), C_LE("heads", 64),
    C_GE("window", 0), C_GE("block_size", 1), C_GE("seqs", 1), C_IN("dtype", "fp8_e4m3")
};
static const RadConstraint cDsaTokenSelect[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("topk", 1), C_GE("window", 0), C_GE("block_size", 1),
    C_GE("seqs", 1)
};
static const RadConstraint cMqaSparseBf16[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("head_dim", 256),
    C_GE("block_size", 1), C_IN("dtype", "bf16"), C_IN("kv_dtype", "bf16")
};
static const RadConstraint cMqaSparseFp8ds[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1), C_LE("heads", 64), C_EQ("head_dim", 256),
    C_GE("block_size", 1), C_IN("dtype", "bf16"), C_IN("kv_dtype", "fp8_ds")
};
static const RadConstraint cDsaQuantPow2[] = { C_GE("M", 1), C_GE("n", 1), C_LE("n", 4096), C_IN("dtype", "bf16") };
static const RadConstraint cKvStoreFp8ds[] = {
    C_GE("M", 1), C_GE("head_dim", 128), C_LE("head_dim", 4096), C_DIV("head_dim", 128),
    C_GE("block_size", 1)
};

static const RadConstraint cEmbedAttn128[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_EQ("head_dim", 128), C_EQ("causal", 0) };

static const RadConstraint cGemmNtF32M16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 16), C_GE("N", 1), C_DIV("K", 8) };

static const RadConstraint cRouterSigW64[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32),
    C_IN("dtype", "f32") };

static const RadKernelInfo kKernels[] = {
    { "router_sigmoid_topk_scatter_w64", "router_sigmoid_topk_scatter", "moe",
      "router_sigmoid_topk_w64's selection and moe_scatter's sort in one 1024-thread block, with "
      "the inverse table and the shared gate's fill when bound",
      "M <= 64, experts <= 512, top_k <= 32, no `protect` list",
      "f32 logits, bias and weights; i32 ids and sort tables",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRouterSigScat), NOTUNE,
      nullptr, nullptr, cdna_rad_router_sigmoid_topk_scatter, nullptr, nullptr, nullptr, nullptr },
    { "router_sigmoid_gemm_topk_scatter_w64", "router_sigmoid_gemm_topk_scatter", "moe",
      "gemm_nt_f32_m16 over the router (16 rows a launch), then router_sigmoid_topk_scatter_w64",
      "M <= 64, experts <= 512, top_k <= 32, K a multiple of 8, no `protect` list",
      "bf16 a, bf16 or f32 router, f32 logits",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRouterSigScat), NOTUNE,
      nullptr, nullptr, cdna_rad_router_sigmoid_gemm_topk_scatter, nullptr, nullptr, nullptr, nullptr },
    { "router_sigmoid_topk_w64", "router_sigmoid_topk", "moe",
      "sigmoid correction-bias routing, a Wave64 a row: one 64-bit wave maximum a selection round",
      "single group, experts <= 512, top_k <= 32",
      "f32 logits, bias and weights; i32 ids; libgeneric's selection and sums bit for bit",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRouterSigW64), NOTUNE,
      nullptr, nullptr, cdna_rad_router_sigmoid_topk, nullptr, nullptr, nullptr, nullptr },
    { "gemm_nt_f32_m16", "gemm_nt_f32", "gemm",
      "f32 router projection at decode/verify heights: a wave a column, the weight streamed",
      "M <= 16, K a multiple of 8, 16-byte aligned x and w rows",
      "bf16 x, f32 or bf16 w, f32 y and accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGemmNtF32M16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_f32, nullptr, nullptr, nullptr, nullptr },
    { "embed_attn_h128_bf16", "embed_attn", "attn",
      "eager whole-segment encoder attention (the Pixtral tower): three passes over the keys",
      "head_dim 128, noncausal, pitched rows; a workgroup a (row, head)",
      "bf16 q, k, v and out, i32 cu_seqlens, f32 arithmetic at libref's rounding points",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cEmbedAttn128), NOTUNE,
      nullptr, nullptr, cdna_rad_embed_attn, nullptr, nullptr, nullptr, nullptr },
    { "wres_read_had_quant_i8g_bf16", "wres_read_had_quant_i8g", "quant",
      "wres_read then rmsnorm_had_quant_i8g in one block a row, the read row kept in LDS",
      "n <= 8192 a multiple of 128, streams <= 8, group 128 or 256; 1024 threads below 120 rows",
      "bf16 streams, f32 logits, f32/bf16 gain, int8 codes, f32 scales, optional bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cWresHq), NOTUNE,
      nullptr, nullptr, cdna_rad_wres_read_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_wres_read_had_quant_i8g },
    { "wres_read_had_quant_i8g_dual_bf16", "wres_read_had_quant_i8g_dual", "quant",
      "two wres_read_had_quant_i8g ports over one read of the streams",
      "as wres_read_had_quant_i8g_bf16; both gains in one dtype",
      "bf16 streams, f32 logits, f32/bf16 gains, int8 codes, f32 scales, optional bf16 outs",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cWresHq), NOTUNE,
      nullptr, nullptr, cdna_rad_wres_read_had_quant_i8g_dual, nullptr, nullptr, nullptr,
      cdna_shape_wres_read_had_quant_i8g_dual },
    { "relu2_clamped_had_quant_i8g_bf16", "relu2_clamped_had_quant_i8g", "quant",
      "relu2_clamped, then the width-128 rotation and int8 groups (rmsnorm_had_quant_i8g's)",
      "n a multiple of 128, group 128 or 256; a wave a (row, group)",
      "bf16 x and optional out_bf16, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRelu2HadI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_relu2_clamped_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_relu2_clamped_had_quant_i8g },
    { "gate_had_quant_i8g_bf16", "gate_had_quant_i8g", "quant",
      "the gated attention output (bf16(act(gate)) x, bf16-rounded) rotated and quantised to int8 "
      "for an i8a8h out projection; libr4d's arithmetic",
      "n a multiple of the group (128 or 256), act sigmoid or silu, x_groups 1; a wave a (row, group)",
      "bf16 gate and x, i8 q, f32 scale, optional bf16 product",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGateHadI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },
#ifndef CDNA_NO_INK_FUSED
    { "loop_ctl_bf16", "loop_ctl", "elem",
      "Inkling 2 fused controller (libr4d port): two weightless RMS norms, down projection into f32 scratch, gain and forget projections, tanh and gated blend",
      "M <= 16, n <= 8192, rank <= 256; two launches",
      "bf16 x, msg, w_down, w_gain, w_forget and y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLoopCtl), NOTUNE,
      nullptr, nullptr, cdna_rad_loop_ctl, cdna_rad_loop_ctl_scratch, nullptr, nullptr, cdna_shape_loop_ctl },
    { "loop_ctl_blend_bf16", "loop_ctl_blend", "elem",
      "Inkling 2 controller elementwise tail (libr4d port): (1 - tanh(fp)) * x + tanh(gp) * msg",
      "any M and n",
      "bf16 x, msg, gp, fp and y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLoopCtlBlend), NOTUNE,
      nullptr, nullptr, cdna_rad_loop_ctl_blend, nullptr, nullptr, nullptr, cdna_shape_loop_ctl_blend },
    { "plane_copy_bf16", "plane_copy", "elem",
      "copy ref->shape[0] rows of width n from src to dst across [M, n] and [1, MT, n] planes (libr4d port)",
      "any M and n; 16-byte vectorised when n and pitches are multiples of 8",
      "bf16 src, ref and dst",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLoopCtlBlend), NOTUNE,
      nullptr, nullptr, cdna_rad_plane_copy, nullptr, nullptr, nullptr, nullptr },
    { "kv_clip_norm_store_bf16", "kv_clip_norm_store", "attn",
      "Inkling 2 fused K L2 clip + V weightless RMS norm + paged bf16 KV cache scatter (libr4d port), a 32-lane half-wave a head",
      "head_dim <= 256 and a multiple of 4; negative or out-of-range slots are skipped",
      "bf16 k, v and kv_cache; i32 slot_mapping",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cKvClipNormStoreBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_kv_clip_norm_store, nullptr, nullptr, nullptr, cdna_shape_kv_clip_norm_store },
    { "kv_clip_norm_store_i8", "kv_clip_norm_store", "attn",
      "Inkling 2 fused K L2 clip + V weightless RMS norm + paged int8 KV cache scatter (libr4d port), a 32-lane half-wave a head",
      "head_dim <= 256 and a multiple of 4; negative or out-of-range slots are skipped",
      "bf16 k and v; int8 kv_cache with per-head f16 scales; i32 slot_mapping",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cKvClipNormStoreI8), NOTUNE,
      nullptr, nullptr, cdna_rad_kv_clip_norm_store, nullptr, nullptr, nullptr, cdna_shape_kv_clip_norm_store },
    { "qr_l2_clip_bf16", "qr_l2_clip", "elem",
      "Inkling 2 fused Q and R per-group L2 clip with optional position tau (libr4d port)",
      "gq dividing nq, gr dividing nr",
      "bf16 xq, wq, xr, wr, yq and yr; optional i32 positions",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQrL2Clip), NOTUNE,
      nullptr, nullptr, cdna_rad_qr_l2_clip, nullptr, nullptr, nullptr, cdna_shape_qr_l2_clip },
    { "attn_res_mix3_bf16", "attn_res_mix3", "norm",
      "Inkling 2 three-query block attention residuals sharing states and cur reads, optional gains (libr4d port)",
      "any M and n; n_state <= 15",
      "bf16 states, cur and y0..y2; f32 q0..q2; optional f32 or bf16 w0..w2",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cAttnResMixMulti), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_res_mix3, nullptr, nullptr, nullptr, cdna_shape_attn_res_mix3 },
    { "attn_res_mix4_bf16", "attn_res_mix4", "norm",
      "Inkling 2 four-query block attention residuals sharing states and cur reads (libr4d port)",
      "any M and n; n_state <= 15",
      "bf16 states, cur and y0..y3; f32 q0..q3",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cAttnResMixMulti), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_res_mix4, nullptr, nullptr, nullptr, cdna_shape_attn_res_mix4 },
#endif
    { "sconv_res_w4_bf16", "sconv_res", "conv",
      "Inkling 2's short convolution with its residual: libgeneric's vec8 arithmetic with a tile's "
      "8 rows, window, dyn and residual loaded before any is used",
      "width 4, undilated, n a multiple of 8; heads 0 or a count dividing n into multiples of 8",
      "bf16 activations, weights, dyn and conv state; i32 cu, slots, has_init and num_accepted",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSconvW4), NOTUNE,
      nullptr, nullptr, cdna_rad_sconv_res, nullptr, nullptr, nullptr, nullptr },
    { "sconv_res_add_w4_bf16", "sconv_res_add", "conv",
      "sconv_res_w4 with the stream residual added (y = add_resid + sconv_res(x))",
      "width 4, undilated, n a multiple of 8; heads 0 or a count dividing n into multiples of 8",
      "bf16 activations, weights, add_resid, dyn and conv state; i32 cu, slots, has_init and num_accepted",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSconvW4), NOTUNE,
      nullptr, nullptr, cdna_rad_sconv_res_add, nullptr, nullptr, nullptr, nullptr },
    { "attn_res_mix_q1_bf16", "attn_res_mix", "norm",
      "block attention residuals at one query: a block a row, values in registers, one block "
      "reduction for the norms and scores and one for the gain's norm",
      "n_query 1, n_state <= 7, n <= 3072",
      "bf16 states, cur, addend and y; f32 or bf16 query and gain; f32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cAttnResMix1), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_res_mix, nullptr, nullptr, nullptr, nullptr },
    { "attn_paged_rel_h128_gqa3", "attn_paged_rel", "attn",
      "attn_paged_bf16's Wave64 kernel with Inkling 2's relative-position bias (r . rel_proj[:, d] "
      "for 0 <= d < extent, unscaled) and a sink logit per (row, head); split-KV at decode",
      "head_dim 128, gqa 3, block_size 16, d_rel <= 32; any q_len (no MFMA prefill path)",
      "bf16 q and out, bf16 or f32 r, rel_proj and sink; bf16 or int8 kv_cache; fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE, ROW(cAttnRel), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_paged_rel_h128_gqa3, cdna_rad_attn_paged_rel_h128_gqa3_scratch,
      nullptr, nullptr, nullptr },
    { "relu2_clamped_quant_fp8_bf16", "relu2_clamped_quant_fp8", "quant",
      "relu2_clamped then quant_act_fp8 in one pass: E4M3 codes over the bf16-rounded activation, "
      "ue8m0 power-of-two scales when asked",
      "group 32, n a multiple of 32; quant_act_fp8's lanes; optional active_rows",
      "bf16 x and optional out_bf16, fp8_e4m3 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRelu2QFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_relu2_clamped_quant_fp8, nullptr, nullptr, nullptr,
      cdna_shape_relu2_clamped_quant_fp8 },
    { "relu2_clamped_bf16", "relu2_clamped", "elem",
      "Mistral's clamped_relu2: max(limit tanh(x / limit), 0)^2, `round` rounding the clamp first",
      "any M and n, each operand at its own row pitch; eight columns a thread at 16-byte pitches",
      "bf16 in and out, f32 arithmetic (device tanhf: within one bf16 ulp of libref's)",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRelu2Clamped), NOTUNE,
      nullptr, nullptr, cdna_rad_relu2_clamped, nullptr, nullptr, nullptr, cdna_shape_unary },
    { "wres_read_bf16", "wres_read", "norm",
      "NemoChonk's wide-residual read port: y = sum_k round(sigmoid(r_k)) s_k, one rounding",
      "any M and n, streams 1..8; eight columns a thread at 16-byte pitches",
      "bf16 streams and output, f32 or bf16 logits, f32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cWres), NOTUNE,
      nullptr, nullptr, cdna_rad_wres_read, nullptr, nullptr, nullptr, cdna_shape_wres_read },
    { "wres_write_bf16", "wres_write", "norm",
      "NemoChonk's wide-residual write port, in place: s_k = round(round(s_k gamma_k) + U beta_k)",
      "any M and n, streams 1..8, optional u2; eight columns a thread at 16-byte pitches",
      "bf16 branch outputs and streams, f32 or bf16 logits, f32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cWres), NOTUNE,
      nullptr, nullptr, cdna_rad_wres_write, nullptr, nullptr, nullptr, cdna_shape_wres_write },
    { "rmsnorm_quant_fp8_bf16", "rmsnorm_quant_fp8", "quant",
      "optional residual add, RMS norm and per-group E4M3 quantiser in one pass",
      "group 128, n a multiple of 4; one workgroup per row",
      "bf16 x, optional residual, gain and optional out_bf16, fp8_e4m3 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cRmsQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_quant_fp8, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_quant_fp8 },
    { "rmsnorm_had_quant_i8g_bf16", "rmsnorm_had_quant_i8g", "quant",
      "optional residual add, RMS norm, 128-wide Walsh-Hadamard, and per-(row, 128) int8 quantiser",
      "group 128, n a multiple of 128; one workgroup per row",
      "bf16 x, optional residual, gain and optional unrotated out_bf16, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_had_quant_i8g },
    { "rmsnorm_had_quant_iq8r_bf16", "rmsnorm_had_quant_i8g", "quant",
      "optional residual add, RMS norm, 128-wide Walsh-Hadamard, and per-(row, 256) int8 quantiser (IQ8R)",
      "group 256, n a multiple of 256; one workgroup per row",
      "bf16 x, optional residual, gain and optional unrotated out_bf16, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_had_quant_i8g },
    { "gdn_kkt_solve_k128_c64", "gdn_kkt_solve", "gdn",
      "gdn chunk preamble: blocked 16->32->64 inverse with split-f16 MFMA merges",
      "head_k 128, chunk 64, varlen via cu, any H/Hg ratio",
      "bf16 k, f32 beta/gate, bf16 or f32 A",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnKktSolve), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_kkt_solve, nullptr, nullptr, nullptr, nullptr },
    { "gdn_chunk_scan_k128_v128_c64", "gdn_chunk_scan", "gdn",
      "gated delta net chunked scan, state resident in MFMA accumulators",
      "head_k 128, head_v 128, chunk 64, varlen via cu, optional h0/ht/state_idx",
      "bf16 q/k/v/o, bf16 or f32 A, f32 gate/beta, f32 or f16 state",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnChunkScan), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_chunk_scan, nullptr, nullptr, nullptr, nullptr },
    { "gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update", "gdn",
      "gdn decode conv then recurrence, q/k/v staged in scratch (byte-identical to the pair)",
      "conv width 4, head_k/head_v 128; the two rows' own limits",
      "as gdn_conv_update_w4_h128_bf16 and gdn_recurrent_update_k128_v128_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_conv_recurrent_update, cdna_rad_gdn_conv_recurrent_update_scratch,
      nullptr, nullptr, nullptr },
    { "gdn_recurrent_update_k128_v128_bf16", "gdn_recurrent_update", "gdn",
      "gdn decode recurrence with the folded gated RMS norm; per_candidate and anchor state forms",
      "head_k/head_v 128, any value/key head ratio, padded paged state; anchor windows past 16 "
      "skipped on the device",
      "bf16 q/k/v/z/o, bf16 or f32 a/b, f32 A_log/dt_bias, f32 or f16 state, optional e4m3 o_q",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnRecurrent), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_recurrent_update, nullptr, nullptr, nullptr, nullptr },
    { "gdp_update_k128_bf16", "gdp_update", "gdn",
      "gated DeltaProduct a token at a time: decay once, householder delta steps, one read; a 16-row "
      "state slice a workgroup in registers (32 under anchor verify), 16 lanes a row",
      "head_k 128, head_v a multiple of 32 up to 128, householder 1..4, prefill and verify, "
      "per_candidate and anchor state forms",
      "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state, f32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdpUpdate), NOTUNE,
      nullptr, nullptr, cdna_rad_gdp_update, cdna_rad_gdp_update_scratch, nullptr, nullptr, nullptr },
    { "gdp_chunk_k128_c64_bf16", "gdp_chunk", "gdn",
      "gated DeltaProduct prefill, token-serial: consumer waves run a block of tokens while "
      "producer waves stage the next (normalised keys, Gram entries, gates) into LDS",
      "head_k 128, head_v a multiple of 32 up to 128, householder 1..4, any `chunk`, varlen",
      "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state, f32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdpChunk), NOTUNE,
      nullptr, nullptr, cdna_rad_gdp_chunk, nullptr, nullptr, nullptr, nullptr },
    { "gdp_gate_norm_had_quant_i8g_bf16", "gdp_gate_norm_had_quant_i8g", "quant",
      "GDP output tail: silu(z) * o, per-head RMS norm, f32 gain, one bf16 round, 128-wide "
      "Walsh-Hadamard and int8 at amax / 127; one wave a (row, 128 columns)",
      "n a multiple of 128, head_dim 64 or 128, group 128",
      "bf16 z, o and optional out_bf16, f32 gain, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdpGateHadI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_gdp_gate_norm_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_gdp_gate_norm_had_quant_i8g },
    { "ple_conv_w4_bf16", "ple_conv", "norm",
      "depthwise causal conv at 4 taps and dilation 1, silu, optional residual; eight channels a "
      "thread over 32-token tiles at prefill, one channel a thread at decode",
      "width 4, dilation 1, any n; prefill, decode and verify window layouts",
      "bf16 x/w/resid/y and window, f32 arithmetic; bit-identical to libref",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cPleConvW4), NOTUNE,
      nullptr, nullptr, cdna_rad_ple_conv_w4, nullptr, nullptr, nullptr, nullptr },
    { "embed_lookup_iqr", "embed_lookup", "gemm",
      "embedding gather from a trellis table (IQR), each step's rows decoded from their run's "
      "codes, then each 128 rotated back by the unnormalised Hadamard; out-of-shard ids yield zero",
      "n_embd a multiple of 128",
      "i32 tokens, trellis wte (table or computed, bf16 or E4M3-under-f32 scales), bf16 x",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cEmbedIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_embed_lookup_iqr, nullptr,
      cdna_layout_embed_iqr, cdna_relayout_embed_iqr, cdna_shape_embed_lookup,
      cdna_unrelayout_embed_iqr },
    { "quant_act_fp8_bf16", "quant_act_fp8", "quant",
      "symmetric per-(row, group) E4M3 activation quantiser: scale = amax / 448, 1 for all-zero",
      "group 128, n a multiple of 4; Wave64 butterfly reduction",
      "bf16 x, fp8_e4m3 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_fp8, nullptr, nullptr, nullptr, cdna_shape_quant_act_fp8 },
    { "quant_act_fp8_g32", "quant_act_fp8", "quant",
      "per-(row, 32-column) symmetric E4M3 quantisation (MXFP8) of a bf16 activation; ue8m0 1 takes "
      "the power-of-two ceiling of amax / 448 as the scale",
      "group 32, n a multiple of 32; eight lanes a group; rows at and past `live` left unwritten",
      "bf16 x, fp8_e4m3 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantFp8G32), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_fp8, nullptr, nullptr, nullptr, nullptr },
    { "quant_act_i8g_bf16", "quant_act_i8g", "quant",
      "symmetric per-(row, group) int8 activation quantiser: scale = amax / 127, 1 for all-zero",
      "group 128, n a multiple of 4; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_i8g, nullptr, nullptr, nullptr, cdna_shape_quant_act_i8g },
    { "quant_act_i8g256_bf16", "quant_act_i8g", "quant",
      "symmetric per-(row, 256) int8 activation quantiser: scale = amax / 127, 1 for all-zero",
      "group 256, n a multiple of 4; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantI8g256), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_i8g, nullptr, nullptr, nullptr, cdna_shape_quant_act_i8g },
    { "gated_quant_fp8_bf16", "gated_quant_fp8", "quant",
      "act(gate) * up over a fused [M, 2n] projection, then per-group E4M3 quantiser",
      "group 128, n a multiple of 128",
      "bf16 gate_up, fp8_e4m3 or int8 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGateQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_quant_fp8, nullptr, nullptr, nullptr,
      cdna_shape_gated_quant_fp8 },
    { "had_quant_act_i8g_bf16", "had_quant_act_i8g", "quant",
      "128-wide Walsh-Hadamard rotation on Wave64, then per-(row, 128) symmetric int8",
      "group 128, n a multiple of 128; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
      cdna_shape_quant_act_i8g },
    { "had_quant_act_iq8r_bf16", "had_quant_act_i8g", "quant",
      "128-wide Walsh-Hadamard rotation on Wave64, then per-(row, 256) symmetric int8 (IQ8R)",
      "group 256, n a multiple of 256; two 128-wide FWHT blocks per scale",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
      cdna_shape_quant_act_i8g },
    { "gated_had_quant_i8g_bf16", "gated_had_quant_i8g", "quant",
      "act(gate) * up, 128-wide Walsh-Hadamard rotation, then per-(row, 128) symmetric int8",
      "group 128, n a multiple of 128; row-major codes",
      "bf16 gate_up, i8 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGatedHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_gated_had_quant_i8g },
    { "gated_had_quant_iq8r_bf16", "gated_had_quant_i8g", "quant",
      "act(gate) * up, 128-wide Walsh-Hadamard rotation, then per-(row, 256) symmetric int8 (IQ8R)",
      "group 256, n a multiple of 256; two 128-wide FWHT blocks per scale",
      "bf16 gate_up, i8 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGatedHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_gated_had_quant_i8g },
    { "dequant_fp8_bf16", "dequant", "quant",
      "y = q * scale from E4M3 codes and f32 group scales",
      "any n and group",
      "fp8_e4m3 q, f32 scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDequantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_dequant, nullptr, nullptr, nullptr, cdna_shape_dequant },
    { "dequant_i8_bf16", "dequant", "quant",
      "y = q * scale from int8 codes and f32 group scales",
      "any n and group",
      "i8 q, f32 scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDequantI8), NOTUNE,
      nullptr, nullptr, cdna_rad_dequant, nullptr, nullptr, nullptr, cdna_shape_dequant },
    { "gemm_nt_bf16_m16", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at decode/verify heights (M <= 16) via Wave64 dot2_f32_f16",
      "M <= 16, K a multiple of 8; activations staged in LDS, weights streamed",
      "bf16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmM16), tGemmM16, NELEM(tGemmM16), nullptr,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_m16, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },
    { "gemm_nt_f16_m16", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at decode/verify heights (M <= 16) via Wave64 dot2_f32_f16",
      "M <= 16, K a multiple of 8; activations staged in LDS, weights streamed",
      "f16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmM16F16), tGemmM16, NELEM(tGemmM16), nullptr,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_m16, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },
    { "gemm_nt_bf16_tiled", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at prefill heights (M >= 17), 128x128 LDS tiles",
      "M >= 17, K a multiple of 32, N >= 8; 8x8 f32 accumulators per lane",
      "bf16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmNTTiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_tiled, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },
    { "gemm_nt_bias_bf16", "gemm_nt_bias", "gemm",
      "y = res + act(a @ b^T + bias) via CDNA1 MFMA 16x16x16bf16_1k 64x64 tiled GEMM",
      "any M, N, K; optional gelu/gelu_tanh/lrelu/lrelu001/mish/sigmoid and residual add",
      "bf16 a, b, res and y, bf16 or f32 bias, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cGemmNtBias), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_bias, nullptr, nullptr, nullptr, cdna_shape_gemm_nt_bias },
    { "attn_dense_bf16", "attn_dense", "attn",
      "unpaged varlen attention over cu_seqlens segments (vision and encoder towers)",
      "head_dim <= 512, any gqa, causal or non-causal, optional window and block",
      "bf16 q, k, v and out, i32 cu_seqlens, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cAttnDenseBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_dense, nullptr, nullptr, nullptr, cdna_shape_attn_dense },
    { "logits_gemm_bf16", "logits_gemm", "vocab",
      "logits[M, n_vocab] = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T in f32",
      "M <= 16 skinny Wave64 dot2, M > 16 128x128 LDS tiled; supports plain bf16 and block/row-scaled E4M3 or int8 heads",
      "bf16 x, bf16 or joined E4M3/int8 lm_head, f32 logits",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cLogitsGemm), tImpl2, NELEM(tImpl2), impl_tune_valid,
      nullptr, nullptr, cdna_rad_logits_gemm_bf16, nullptr,
      cdna_layout_logits_head, cdna_relayout_logits_head, cdna_shape_logits_gemm },

    { "logit_rerank_head", "logit_rerank", "vocab",
      "R candidate ids a row rescored exactly against the lm_head logits_gemm_bf16 reads, then sorted "
      "descending, ties to the lower id",
      "R <= 32, n_embd a multiple of 8 (of 128 for a quantised head); one block a row",
      "bf16 x, the plain bf16 or joined E4M3/int8 lm_head (logits_gemm_bf16's stored form), i32 ids, "
      "f32 values",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLogitRerank), NOTUNE,
      nullptr, nullptr, cdna_rad_logit_rerank, nullptr,
      cdna_layout_logits_head, cdna_relayout_logits_head, nullptr },
    { "logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
      "the vocabulary-weighted IQR head: the input rotated by fwht128 and held at sixteen bits "
      "(hi and lo int8 planes a (token, 128)), each class's computed-trellis rows decoded where "
      "they are read (the gemm_nt_q_iqr kernels), f32 logits written at each row's id",
      "any M; n_embd a multiple of 128; each class a multiple of its trellis run",
      "bf16 x, classes of tcq_code=mad codes under one f32 scale a row, f32 logits",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLogitsVocabIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_logits_gemm_vocab_iqr, cdna_rad_logits_gemm_vocab_iqr_scratch,
      cdna_layout_vocab_iqr, cdna_relayout_vocab_iqr, nullptr, cdna_unrelayout_vocab_iqr },
    { "attn_cross_bf16", "attn_cross", "attn",
      "unpaged varlen cross attention, keys a run of their own per entry (cu_k), MFMA flash attention",
      "head_dim 64/128/192/256, any gqa, causal or non-causal (from each run's start)",
      "bf16 q, k, v and out, i32 cu_seqlens and cu_k, f16 MFMA products, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cAttnCrossBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_cross, nullptr, nullptr, nullptr, cdna_shape_attn_cross },
    { "attn_dense_mfma_bf16", "attn_dense", "attn",
      "unpaged varlen attention over cu_seqlens segments, MFMA flash attention (scalar fallback)",
      "head_dim 64/128/192/256/384/512 MFMA without window/block/cu_div; else the scalar kernel (head_dim <= 1152)",
      "bf16 q, k, v and out, i32 cu_seqlens, f16 MFMA products, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,
      ROW(cAttnDenseBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_dense_mfma, nullptr, nullptr, nullptr, cdna_shape_attn_dense },
    { "attn_prefix_self", "attn_prefix_self", "attn",
      "MFMA flash attention over a paged prefix plus the step's own rows (Qwen-Image's DiT)",
      "head_dim 64 or 128, any gqa, causal or not; qk bf16 or i8; no descales, pv bf16",
      "bf16 q, k, v, cache and out; i8 own-key codes, f32 scales; f16 MFMA, f32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cAttnPS), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_prefix_self, nullptr, nullptr, nullptr, nullptr },
    { "conv2d_nhwc_bf16", "conv2d_nhwc", "conv",
      "an image convolution as an implicit GEMM on the bf16 MFMA over (tap, cin), the weight read as "
      "stored ([cout][cin][k][k]); nearest-2x upsampling, same/down/causal padding and stride folded "
      "into per-thread receptive-field offsets",
      "k 1 or 3 with cin % 8 == 0: 128 or 256 pixels x 192/128/96/64/16 output channels a block, "
      "8 (k 3) or 32 (k 1) input channels a K stage; anything else a direct kernel; x and y row "
      "pitches honoured (y may be a column slice)",
      "bf16 image, weight and bias, fp32 accumulate, bias after the product, one RTNE rounding",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cConvNhwc), NOTUNE,
      nullptr, nullptr, cdna_rad_conv2d_nhwc, nullptr, nullptr, nullptr, cdna_shape_conv2d_nhwc },
    { "gemm_nt_q_i8a8_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for i8a8 and i8a8h at M <= 64 (group 128)",
      "M <= 64, group 128, K a multiple of 128; 4 waves per block (16x64 output tile)",
      "i8 a with f32 a_scale [M, K/128], i8 b with bf16/f16/f32 b_scale [N, K/128], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQI8a8M16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },
    { "gemm_nt_q_quant_fp8_i8a8_m16", "gemm_nt_q_quant_fp8", "gemm",
      "gemm_nt_q_i8a8_m16 into out_bf16 (or scratch), then quant_act_fp8 over the product",
      "M <= 64, group 128, out_group 32, K a multiple of 128",
      "i8 a, f32 a_scale, i8 b, bf16 b_scale; E4M3 q, f32 scale, optional bf16 product",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16, ROW(cGemmQEpiFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_quant_fp8, cdna_rad_gemm_nt_q_epi_scratch,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, nullptr },
    { "gemm_nt_q_relu2_had_i8g_i8a8_m16", "gemm_nt_q_relu2_had_i8g", "gemm",
      "gemm_nt_q_i8a8_m16 into out_bf16 (or scratch), then relu2_clamped_had_quant_i8g",
      "M <= 64, group 128, K and N multiples of 128",
      "i8 a, f32 a_scale, i8 b, bf16 b_scale; i8 q, f32 scale, optional bf16 product",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16, ROW(cGemmQEpiR2), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_relu2_had_i8g, cdna_rad_gemm_nt_q_epi_scratch,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, nullptr },
    { "gemm_nt_q_i8a8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for i8a8 and i8a8h at M >= 65 (group 128)",
      "M >= 65, group 128, K a multiple of 128; 64x64 block tile",
      "i8 a with f32 a_scale [M, K/128], i8 b with bf16/f16/f32 b_scale [N, K/128], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQI8a8Tiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },
    { "gemm_nt_q_iq8r_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for i8a8 and i8a8h at M <= 64 (group 256, IQ8R)",
      "M <= 64, group 256, K a multiple of 256; 4 waves per block (16x64 output tile)",
      "i8 a with f32 a_scale [M, K/256], i8 b with plain or two-level b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQIq8rM16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },
    { "gemm_nt_q_iq8r_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for i8a8 and i8a8h at M >= 65 (group 256, IQ8R)",
      "M >= 65, group 256, K a multiple of 256; 64x64 block tile",
      "i8 a with f32 a_scale [M, K/256], i8 b with plain or two-level b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQIq8rTiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },
    { "gemm_nt_q_iqr", "gemm_nt_q", "gemm",
      "IQR-V3/V4 computed-trellis weight (tcq_code=mad) decoded where it is read, against the "
      "rotated int8 activation: M <= 4 a decode-and-dot GEMV, M >= 5 a 128-row MFMA 16x16x16i8 "
      "tile over weights decoded into LDS",
      "any M, group 128, K a multiple of 128, N a multiple of 16 and of the trellis run",
      "i8 a with f32 a_scale [M, K/128], trellis codes (2 to 7 bits, L 16) under one f32 scale a "
      "row and a factor a 128-K block or a bf16 scale a (row, 128), bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_iqr, cdna_rad_gemm_nt_q_iqr_scratch,
      cdna_layout_gemm_nt_q_iqr, cdna_relayout_gemm_nt_q_iqr, cdna_shape_gemm_nt_q_i8a8,
      cdna_unrelayout_gemm_nt_q_iqr },
    { "gemm_nt_q_gated_iqr", "gemm_nt_q_gated", "gemm",
      "gemm_nt_q_iqr over the [2n, K] gate_up weight into scratch, then gated_had_quant_i8g "
      "over it (the pair it replaces, back to back)",
      "any M, group 128, K a multiple of 128, N a multiple of 256",
      "i8 a with f32 a_scale, IQR trellis b and b_scale, i8 q with f32 scale [M, n/128], "
      "optional bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQGatedIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_gated_iqr, cdna_rad_gemm_nt_q_gated_iqr_scratch,
      cdna_layout_gemm_nt_q_iqr, cdna_relayout_gemm_nt_q_iqr, nullptr,
      cdna_unrelayout_gemm_nt_q_iqr },
    { "gemm_nt_q_mxfp4a8", "gemm_nt_q", "gemm",
      "OCP-MXFP4 weight against quant_act_fp8's E4M3 activation: both decoded to f16, two "
      "16x16x16 f16 MFMAs a 32-K group folded in f32 at the group's E8M0 and the activation's scale",
      "any M, group 32, K a multiple of 128; 16x64 output tile",
      "fp8_e4m3 a with f32 a_scale [M, K/128], fp4_e2m1 b with e8m0 b_scale [N, K/32], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQMxfp4a8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_mxfp4a8, nullptr,
      cdna_layout_gemm_nt_q_mxfp4, nullptr, nullptr },
    { "gemm_nt_q_w4a16asym_m64", "gemm_nt_q", "gemm",
      "asymmetric 4-bit weight against bf16 activation (M <= 4 fast vector dot, M <= 64 MFMA 16x16x16f16)",
      "M <= 64, group 128, K a multiple of 128",
      "bf16 a, u4 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQW4a16M64), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w4a16_m64, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr,
      cdna_unrelayout_gemm_nt_q_w4 },

    { "gemm_nt_q_w4a8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 w4a8: signed 4-bit weight against quant_act_i8's codes (step order, a scale a row); "
      "a GEMV at M = 1, a K-split 16-row MFMA 16x16x16i8 stream to M 64 (256 at narrow N), 128x128 tiles above",
      "M >= 1, group 128, K a multiple of 128",
      "i8 a with f32 a_scale [M, 1], i4 b, f16 b_scale (laid out as szj, zero 8), bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQW4a8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w4a8, nullptr,
      cdna_layout_gemm_nt_q_w4s, cdna_relayout_gemm_nt_q_w4s, nullptr,
      cdna_unrelayout_gemm_nt_q_w4s },

    { "gemm_nt_q_w4a8i8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for asymmetric 4-bit weight against per-group i8 activation",
      "M >= 1, group 128, K a multiple of 128",
      "i8 a with f32 a_scale [M, K/128], u4 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQW4a8i8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w4a8i8, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr,
      cdna_unrelayout_gemm_nt_q_w4 },

    { "gemm_nt_q_w2a8_mfma", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for 2-bit asymmetric draft head against quant_act_i8 activation",
      "M >= 1, group 128, K a multiple of 128",
      "step-ordered i8 a with f32 a_scale [M] and a_sum [K/128, Mpad], u2 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQW2a8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w2a8, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr,
      cdna_unrelayout_gemm_nt_q_w4 },

    { "gemm_nt_q_fp8a16_m16", "gemm_nt_q", "gemm",
      "bf16 activation against block-scaled E4M3 weight at decode heights (M <= 8)",
      "M <= 8, group 128, K a multiple of 128",
      "bf16 a, fp8_e4m3 b, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_M16,
      ROW(cGemmQFp8a16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a16_m1, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },
    { "gemm_nt_q_fp8a8_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16f16 GEMM for E4M3 activation and weight at M <= 16",
      "M <= 16, group 128, K a multiple of 128",
      "fp8_e4m3 a and b, f32 a_scale, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_M16,
      ROW(cGemmQFp8a8M16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },
    { "gemm_nt_q_fp8a8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16f16 GEMM for E4M3 activation and weight at M >= 17",
      "M >= 17, group 128, K a multiple of 128",
      "fp8_e4m3 a and b, f32 a_scale, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_TILED,
      ROW(cGemmQFp8a8Tiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },
    CDNA_ATTN_ROWS(128, 1)
    CDNA_ATTN_ROWS(128, 2)
    CDNA_ATTN_ROWS(128, 4)
    CDNA_ATTN_ROWS(128, 8)
    CDNA_ATTN_ROWS(128, 6)
    CDNA_ATTN_ROWS(128, 12)
    CDNA_ATTN_ROWS(128, 16)
    CDNA_ATTN_ROWS(256, 1)
    CDNA_ATTN_ROWS(256, 2)
    CDNA_ATTN_ROWS(256, 4)
    CDNA_ATTN_ROWS(256, 8)
    CDNA_ATTN_ROWS(256, 6)
    CDNA_ATTN_ROWS(256, 12)
    CDNA_ATTN_ROWS(256, 16)
    CDNA_ATTN_ROWS(512, 1)
    CDNA_ATTN_ROWS(512, 2)
    CDNA_ATTN_ROWS(512, 4)
    CDNA_ATTN_ROWS(512, 8)
    CDNA_ATTN_ROWS(512, 16)
    /* Runtime LoRA (cdna_lora.hip): kept out of the replay's overlap analysis (rad_kernel_concurrent),
     * since the core appends them behind the GEMM whose y they update. */
    { "lora_shrink", "lora_shrink", "gemm",
      "t = x A[slot]^T per row, base rows untouched: bf16 a on the 16x16x8 bf16 MFMA (16 rows a "
      "wave, one pass a distinct slot, K in 32-wide chunks); other dtypes one block a row, one wave "
      "a column, the k of a lane in order and a fixed xor butterfly over the 64 lanes",
      "any M and K, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of a, a_scale and t "
      "honoured",
      "bf16 / f16 / f32 a, or fp8_e4m3 / fp8_e5m2 / i8 a with its f32 scale stream; bf16 lora_a; "
      "i32 slot; f32 t",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLoraShrink), NOTUNE,
      nullptr, nullptr, cdna_rad_lora_shrink, nullptr, nullptr, nullptr, nullptr },
    { "lora_expand_scalar", "lora_expand", "gemm",
      "y += scale * (t B[slot]^T) per row, base rows neither read nor written: one thread an output, "
      "j in order",
      "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
      "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLoraExpand), NOTUNE,
      nullptr, nullptr, cdna_rad_lora_expand, nullptr, nullptr, nullptr, nullptr },
    { "lora_expand_mm", "lora_expand_mm", "gemm",
      "y += scale * (bf16(t) B[slot]^T) per row, base rows neither read nor written: the 16x16x8 "
      "bf16 MFMA over 16-row x 64-column wave tiles, one pass a distinct slot",
      "any M and N, 1 <= R <= 65536, 1 <= S <= 2^20; row and column strides of t and y honoured",
      "f32 t and scale; bf16 lora_b; i32 slot; bf16 / f16 / f32 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLoraExpand), NOTUNE,
      nullptr, nullptr, cdna_rad_lora_expand_mm, nullptr, nullptr, nullptr, nullptr },

    /* ---- the image filters' (upscalers') ops, cdna_filter_ops.hip */
    { "add_scaled", "add_scaled", "elem", "a + alpha b, one rounding (ESRGAN's residuals)",
      "any M and n, row pitches honoured", "bf16 a, b and y, or f32 all three",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cFiltElem), NOTUNE,
      nullptr, nullptr, cdna_rad_add_scaled, nullptr, nullptr, nullptr, nullptr },
    { "pixel_unshuffle", "pixel_unshuffle", "elem", "space to depth in torch's channel order",
      "any C and r dividing the image, x's row pitch honoured", "bf16 or f32 x and y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cUnshuffle), NOTUNE,
      nullptr, nullptr, cdna_rad_pixel_unshuffle, nullptr, nullptr, nullptr, nullptr },
    { "pixel_shuffle", "pixel_shuffle", "elem", "depth to space in torch's order, + a residual",
      "any C and r, x's and res's row pitches honoured", "bf16 or f32 x, res and y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cUnshuffle), NOTUNE,
      nullptr, nullptr, cdna_rad_pixel_shuffle, nullptr, nullptr, nullptr, nullptr },

    /* ---- DAT's ops, cdna_dat_ops.hip */
    { "conv2d_dw", "conv2d_dw", "conv", "depthwise k x k over row-held pixels, gelu, gate (DAT)",
      "any n, width and odd k; x's, g's and y's row pitches honoured", "bf16 x, g and y; bf16 or f32 w and b",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cConv2dDw), NOTUNE,
      nullptr, nullptr, cdna_rad_conv2d_dw, nullptr, nullptr, nullptr, nullptr },
    { "attn_swin", "attn_swin", "attn", "shifted-window attention, position-bias table (DAT)",
      "head_dim <= 64, the window's K and V within 64 KiB of LDS; row pitches honoured",
      "bf16 q, k, v and out; bf16 or f32 bias",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cAttnSwin), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_swin, nullptr, nullptr, nullptr, nullptr },
    { "attn_xca_map", "attn_xca_map", "attn", "channel attention's map, a block a channel row",
      "head_dim <= 64; q's and k's row pitches honoured", "bf16 q and k; bf16 or f32 temp; f32 A",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cXca), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_xca_map, nullptr, nullptr, nullptr, nullptr },
    { "attn_xca_apply", "attn_xca_apply", "attn", "channel attention's map applied",
      "n_head head_dim^2 <= 16384; row pitches honoured", "f32 A; bf16 v and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cXca), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_xca_apply, nullptr, nullptr, nullptr, nullptr },
    { "gate_mix", "gate_mix", "elem", "a gc[col] + b gr[row], one rounding (DAT)",
      "any M and n, row pitches honoured", "bf16 throughout",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGateMix), NOTUNE,
      nullptr, nullptr, cdna_rad_gate_mix, nullptr, nullptr, nullptr, nullptr },
    { "pool_rows_wide", "pool_rows", "elem", "mean over few long windows (DAT's global pool)",
      "k >= 1024: 32 columns a block, 32 lanes of rows a column, an LDS tree over the lanes",
      "bf16 in and out, f32 sum (tree order: within rounding of libref's), two roundings",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cPoolWide), NOTUNE,
      nullptr, nullptr, cdna_rad_pool_rows_wide, nullptr, nullptr, nullptr, nullptr },
    /* ---- cdna_hc_moe.hip: Qwen4's wide residual stream, MoE routing glue, QSA scores ---- */
    { "hc_enter_bf16", "hc_enter", "norm", "h[s] = x for each of the hc streams",
      "any rows, n <= 2^20", "bf16 x and h",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHcBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_hc_enter, nullptr, nullptr, nullptr, nullptr },

    { "hc_write_bf16", "hc_write", "norm", "h[s] += inj[s] * y, in place",
      "any rows, n <= 2^20", "bf16 y, inj and h",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHcBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_hc_write, nullptr, nullptr, nullptr, nullptr },

    { "moe_scatter_i32", "moe_scatter", "moe",
      "stable counting sort of the (token, slot) pairs by expert",
      "n_expert <= 512, no `protect` list; one 1024-thread block", "i32 ids, sorted, offsets, counts",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMoeScatter), NOTUNE,
      nullptr, nullptr, cdna_rad_moe_scatter, nullptr, nullptr, nullptr, nullptr },

    { "moe_gather_bf16", "moe_gather", "moe",
      "the sorted expert rows weighted back to token order, slots ascending, plus the gated shared "
      "expert",
      "any n; an inverse-index pass, then one thread a (token, column)",
      "bf16 y_expert, shared and y, bf16 or f32 weights, i32 sorted",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMoeGather), NOTUNE,
      nullptr, nullptr, cdna_rad_moe_gather, cdna_rad_moe_gather_scratch, nullptr, nullptr, nullptr },

    { "qsa_score_bf16", "qsa_score", "attn",
      "QSA block scores: per-head relu dots against the block keys, summed over the heads",
      "n <= 128 even, heads * n <= 512; 32 rows x 64 blocks a tile",
      "bf16 q and block keys, i32 tables, f32 scores",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQsaScore), NOTUNE,
      nullptr, nullptr, cdna_rad_qsa_score, nullptr, nullptr, nullptr, nullptr },

    { "gemm_nt_bf16_smalln", "gemm_nt", "gemm",
      "y = x @ w^T at N <= 4 (the shared expert's gate), bf16 out",
      "N <= 4, K a multiple of 8; one wave a column over 64 rows", "bf16 x, w and y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGemvSmallN), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_smalln, nullptr, nullptr, nullptr, nullptr },

    { "router_gemm_topk_scatter_bf16", "router_gemm_topk_scatter", "moe",
      "the router GEMM (and the shared gate's), softmax top-k, and the stable sort by expert",
      "n_expert <= 512, top_k <= 32, K a multiple of 8; four launches",
      "bf16 x, router, logits and weights, i32 ids and sort",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRouterGemm), NOTUNE,
      nullptr, nullptr, cdna_rad_router_gemm_topk_scatter, nullptr, nullptr, nullptr, nullptr },

    { "hc_read_e4m3", "hc_read", "norm",
      "gated residual read: grouped norm, low-rank E4M3 gate, stream mix, inject gates, and the "
      "output's int8 group quantisation (plain and Hadamard-rotated) where bound",
      "hc <= 8, lowrank a multiple of 32; 256 rows a pass, the mix matrices through the head GEMM",
      "bf16 h, x and inj; joined E4M3 (or int8) mix matrices with f32/bf16 scales per 64/128 of K",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHcRead), NOTUNE,
      nullptr, nullptr, cdna_rad_hc_read, cdna_rad_hc_read_scratch,
      cdna_layout_hc_mix, cdna_relayout_hc_mix, nullptr, cdna_unrelayout_hc_mix },

    { "hc_write_read_e4m3", "hc_write_read", "norm",
      "the previous connection's write (h[s] += inj_prev[s] * x), then hc_read of the updated h",
      "hc_read's: hc <= 8, lowrank a multiple of 32; hc_write's kernel then hc_read's",
      "bf16 h, x, inj and inj_prev; hc_read's joined E4M3 mix matrices",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHcRead), NOTUNE,
      nullptr, nullptr, cdna_rad_hc_write_read, cdna_rad_hc_read_scratch,
      cdna_layout_hc_mix, cdna_relayout_hc_mix, nullptr, cdna_unrelayout_hc_mix },

    { "mtp_enter_e4m3", "mtp_enter", "norm",
      "MTP head entry: the embedding's norm and fc, the wide stream's grouped norm and fc, summed",
      "hc <= 8, n a multiple of 32; 256 rows a pass, the fc matrices through the head GEMM",
      "bf16 h, e and x; joined E4M3 (or int8) fc matrices",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMtpEnter), NOTUNE,
      nullptr, nullptr, cdna_rad_mtp_enter, cdna_rad_mtp_enter_scratch,
      cdna_layout_mtp_fc, cdna_relayout_mtp_fc, nullptr, cdna_unrelayout_mtp_fc },

    { "moe_gemm_w4nl_i8", "moe_gemm_q", "moe",
      "grouped GEMM over the expert-sorted rows: Hadamard-rotated u4 codebook experts (E4M3 scale "
      "per 64/32 of K) against Hadamard-rotated int8 activations",
      "K a multiple of 128; device pointer tables (one joined blob an expert); f16 LUT + dot2",
      "u4 codes into an f32 16-level table, int8 activations with f32 scales per 128, bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMoeW4nl), NOTUNE,
      nullptr, nullptr, cdna_rad_moe_gemm_w4nl, cdna_rad_moe_gemm_w4nl_scratch,
      cdna_layout_moe_cb, cdna_relayout_moe_cb, nullptr, cdna_unrelayout_moe_cb },
    { "moe_gemm_mxfp4a8", "moe_gemm_q", "moe",
      "grouped GEMM over canonical OCP-MXFP4 experts read in place (VRAM or a mapped host pool): "
      "codes decoded to f16 by a v_perm table, v_dot2_f32_f16 rows streamed 16 B a lane for up to "
      "64 routed rows (a block a run of an expert's rows), MFMA 16x16x16f16 32x64 tiles above; each "
      "32-K group folded in f32 at the activation's and the E8M0 scale",
      "K a multiple of 128, parity tables, token and sorted order, parts and narrower odd experts, "
      "a_group 128 or 32; 16-byte aligned weight rows",
      "E2M1 and E8M0 weights, E4M3 activations and f32 scales, bf16 output",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMoeMx), NOTUNE,
      nullptr, nullptr, cdna_rad_moe_gemm_mxfp4, nullptr,
      cdna_layout_moe_mxfp4, nullptr, nullptr, nullptr },
    { "moe_gemm_iqr", "moe_gemm_q", "moe",
      "grouped GEMM over the expert-sorted rows, each expert an IQR-V3/V4 computed trellis "
      "(tcq_code=mad) decoded where it is read (the gemm_nt_q_iqr kernels): runs of up to four rows "
      "dot each decoded value's hash with the activation (T <= 64), longer runs take the 128-row "
      "MFMA 16x16x16i8 tile with the run's rows gathered",
      "N a multiple of 16 and of the trellis run, K a multiple of 128, at most 1024 experts, every "
      "class at one N and K, one part",
      "i8 activation with an f32 scale per (row, 128 or 256 of K); each expert's trellis codes (2 to "
      "7 bits, L 16) under one f32 scale a row and an f32 factor a 128-K block; bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMoeIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_moe_gemm_iqr, cdna_rad_moe_gemm_iqr_scratch,
      cdna_layout_moe_iqr, cdna_relayout_moe_iqr, nullptr, cdna_unrelayout_moe_iqr },
    { "moe_gemm_iqr_mod4", "moe_gemm_q_mod4", "moe",
      "moe_gemm_iqr over four classes of experts by number mod 4: the same kernels, each run "
      "reading its class's table",
      "as moe_gemm_iqr, every class",
      "as moe_gemm_iqr",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMoeIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_moe_gemm_iqr_mod4, cdna_rad_moe_gemm_iqr_scratch,
      cdna_layout_moe_iqr_mod4, cdna_relayout_moe_iqr_mod4, nullptr, cdna_unrelayout_moe_iqr_mod4 },
    { "dsa_quant_pow2_e4m3", "dsa_quant", "attn",
      "rows to E4M3 at one power-of-two f32 scale a row, no transform: a wave a row",
      "n 1..4096; x [R, n] or [rows, k n] read as k rows",
      "bf16 x, fp8_e4m3 codes, f32 scale; libref's bytes (software E4M3 encode)",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDsaQuantPow2), NOTUNE,
      nullptr, nullptr, cdna_rad_dsa_quant_pow2, nullptr, nullptr, nullptr, nullptr },
    { "kv_store_fp8ds", "kv_store_fp8ds", "attn",
      "one K/V head into the FP8 row at a power-of-two scale per 128-wide group: a workgroup a "
      "token, a wave a group",
      "head_dim a multiple of 128 up to 4096; cache [pages, 1, block_size, >= 2 head_dim + 8 "
      "head_dim / 128]; a negative or out-of-range slot stores nothing",
      "bf16/f16/f32 k & v, i32/i64 slot mapping, u8 cache; libref's bytes",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cKvStoreFp8ds), NOTUNE,
      nullptr, nullptr, cdna_rad_kv_store_fp8ds, nullptr, nullptr, nullptr, nullptr },
    { "dsa_index_store_fp8", "dsa_index_store", "attn",
      "scatter indexer keys and scales: a wave a token",
      "n=128, block_size>=1; paged U8 cache >=132B/slot",
      "fp8_e4m3 k, f32 k_scale, i32 slot_mapping, u8 cache",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDsaIndexStore), NOTUNE,
      nullptr, nullptr, cdna_rad_dsa_index_store, nullptr, nullptr, nullptr, nullptr },
    { "dsa_token_score_fp8", "dsa_token_score", "attn",
      "weighted FP8 token indexer scoring: (row, head) operand rows against 16-key columns on the "
      "f16 MFMA 16x16x16, the E4M3 codes widened exactly to f16 as loaded",
      "heads 1..64 (padded to a power of two), n=128; causal remote range before window",
      "fp8_e4m3 q & paged u8 cache, f32 scales & gates, f32 score; heads summed in order",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDsaTokenScore), NOTUNE,
      nullptr, nullptr, cdna_rad_dsa_token_score, nullptr, nullptr, nullptr, nullptr },
    { "dsa_token_select_i32", "dsa_token_select", "attn",
      "deterministic top-topk token selection: exact radix select, a workgroup a row, or at <= 16 "
      "rows over long score rows a split pipeline over the device",
      "topk>=1, window>=0, block_size>=1; causal remote union window",
      "f32 scores, i32 tables & positions, i32 slots & length",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDsaTokenSelect), NOTUNE,
      nullptr, nullptr, cdna_rad_dsa_token_select, cdna_rad_dsa_token_select_scratch, nullptr,
      nullptr, nullptr },
    { "mqa_attn_sparse_h256_bf16", "mqa_attn_sparse", "attn",
      "sparse MQA over per-row token slots, distinct K and V, no positions: 16 heads a workgroup "
      "on bf16 MFMA 16x16x8 over 16-key tiles a wave; split over the slot list at <= 64 rows",
      "head_dim=256, one K/V head [K | V] (kv_store at n_head_kv 1), heads 1..64, block_size>=1",
      "bf16 q, cache & out, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMqaSparseBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_mqa_attn_sparse, cdna_rad_mqa_attn_sparse_scratch, nullptr,
      nullptr, nullptr },
    { "mqa_attn_sparse_h256_fp8ds", "mqa_attn_sparse", "attn",
      "the same over kv_store_fp8ds's 528-byte rows, dequantised exactly to bf16 as loaded",
      "head_dim=256, kv_dtype=fp8_ds [K e4m3 | V e4m3 | 4 f32 scales], heads 1..64, block_size>=1",
      "bf16 q & out, u8 cache, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMqaSparseFp8ds), NOTUNE,
      nullptr, nullptr, cdna_rad_mqa_attn_sparse, cdna_rad_mqa_attn_sparse_scratch, nullptr,
      nullptr, nullptr },
};

#undef CDNA_ATTN_ROWS

/* ================================================================== plugin exports */

static const RadKernelSchemaSubset& plugin_schemas(void)
{
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return sub;
}

extern "C" int rad_kernel_schema_count(void)
{
    return plugin_schemas().count;
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i)
{
    const RadKernelSchemaSubset& sub = plugin_schemas();
    if (i < 0 || i >= sub.count) return nullptr;
    return sub.items[i];
}

extern "C" int rad_kernel_count(void)
{
    return NELEM(kKernels);
}

extern "C" const RadKernelInfo* rad_kernel_at(int i)
{
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kKernels[i];
}

extern "C" int rad_kernel_concurrent(int i)
{
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    /* lora_*: ordered behind the GEMM whose y they update, out of the overlap analysis. */
    if (std::strncmp(k->name, "lora_", 5) == 0) return 0;
    return k->scratch == nullptr;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libcdna",
    "0.1.0",
    "the AMD CDNA (gfx908, Instinct MI100) Wave64 kernel library: paged/dense/cross attention, "
    "gated delta net, fp8 and Wave64 Walsh-Hadamard int8 quantisers, MFMA conv2d, and CDNA1 "
    "MFMA 16x16x16 / dot2 GEMMs across bf16, fp8, i8a8/i8a8h, w4a16/w4a8i8, w2a8, mxfp4 and IQR",
    CDNA_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

extern "C" int rad_plugin_open(void)
{
    if (::access("/dev/kfd", R_OK | W_OK) != 0) return RAD_E_UNSUPPORTED;
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_E_UNSUPPORTED;
    /* Only a gfx908 card (gfx_target_version 90008): the code objects are built for it alone, and
     * gfx906 (MI50/60) has no matrix cores, gfx90a (MI200) a different MFMA set. */
    bool gfx908 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "gfx_target_version %llu", &v) == 1) {
                if (v == 90008ull) gfx908 = true;
                break;
            }
        }
        std::fclose(f);
        if (gfx908) break;
    }
    closedir(d);
    return gfx908 ? RAD_OK : RAD_E_UNSUPPORTED;
}
