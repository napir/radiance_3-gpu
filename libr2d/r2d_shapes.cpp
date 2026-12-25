/* r2d_shapes.cpp -- operand shape/fill descriptors for libr2d (pure host C++).
 *
 * Without these, a tool that has to call a kernel cold (rad-kbench) skips it by name instead of
 * filling operands, so every row that has them is a row the library can be checked on. The
 * builders are the shared ones in kernelcommon/rad_gpu_shapes.h, which every device library uses,
 * so a geometry means the same thing here as in libr3d's and libr4d's hooks.
 */
#include "r2d_args.h"
#include "r2d_plugin.h"
#include "rad_gpu_shapes.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {

using rad_gpu_shapes::opd;
using rad_gpu_shapes::opd_idx;
using rad_gpu_shapes::opd_none;
using rad_gpu_shapes::pick;

#define R2D_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return rad_param_getdim(p, n_p, k, dflt);
}

const char* gs(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

uint32_t act_dt(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "dtype");
    const uint32_t dt = rad_dtype_parse(s);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

} /* namespace */

extern "C" {

int r2d_shape_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, M, N) };
    R2D_PICK(list);
}

/* gemm_nt_bias's: a, b, bias, res, y, as in the schema and in libr3d's and libr4d's hooks of the
 * same op, so one fixture covers all three. The bias is drawn at the activation dtype: that is
 * what a checkpoint's own tower ships, and a converted f32 one is the same values widened. */
int r2d_shape_gemm_nt_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, N), opd(D, M, N),
                                opd(D, M, N) };
    R2D_PICK(list);
}

/* gemm_nt_q at i8a8h / group 256 (IQ8R): int8 codes both sides, one f32 a (row, group) for the
 * activation and one bf16 a (row, group) for the weight -- the stored level the layout joins at load
 * -- then the bf16 output. `a_sum` and `b_ref` are absent: they belong to the zero-point and mxfp4
 * grids, which this row does not read. */
int r2d_shape_gemm_i8a8h(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const int64_t group = gi(p, n_p, "group", 256);
    if (M <= 0 || N <= 0 || K <= 0 || group <= 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = (K + group - 1) / group;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_I8, M, K),     /* a */
                                opd((uint32_t)RAD_F32, M, ng),    /* a_scale */
                                opd((uint32_t)RAD_I8, N, K),      /* b */
                                opd((uint32_t)RAD_BF16, N, ng),   /* b_scale */
                                opd((uint32_t)RAD_BF16, M, N),    /* y */
                                opd_none(),                       /* a_sum */
                                opd_none() };                     /* b_ref */
    R2D_PICK(list);
}

/* moe_gemm_q's: the activation's codes and their scale, both parity tables of expert codes with
 * their scale planes, the sort's two tables and the output, in the schema's order and at libref's
 * description of them (ref_shapes.cpp) so one fixture covers the op in either library. The weight
 * tables are described stacked -- a fixture cannot hold a pointer table -- and the parity counts are
 * the class sizes, ceil((n_expert - q) / 2). */
int r2d_shape_moe_gemm_q_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N0 = gi(p, n_p, "N", 0), K0 = gi(p, n_p, "K", 0);
    const int64_t N1 = gi(p, n_p, "N_odd", N0), K1 = gi(p, n_p, "K_odd", K0);
    const int64_t ne = gi(p, n_p, "n_expert", 0), tk = gi(p, n_p, "top_k", 0);
    const int64_t group = gi(p, n_p, "group", 128);
    const int64_t ag = gi(p, n_p, "a_group", group > 0 ? group : 128);
    if (M <= 0 || N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0 || ne <= 0 || tk <= 0) return RAD_E_UNSUPPORTED;
    if (group <= 0 || ag <= 0) return RAD_E_UNSUPPORTED;
    const int64_t N = N0 > N1 ? N0 : N1, K = K0 > K1 ? K0 : K1;
    const int64_t T = M * tk, ng = (K + ag - 1) / ag;
    const char* ord = gs(p, n_p, "a_order");
    const int64_t AR = (ord && !std::strcmp(ord, "sorted")) ? T : M;
    const int64_t ne0 = (ne + 1) / 2, ne1 = ne / 2;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_I8, AR, K),                                    /* a */
        opd((uint32_t)RAD_F32, AR, ng),                                  /* a_scale */
        opd((uint32_t)RAD_I8, ne0, N0, K0),                              /* w */
        opd((uint32_t)RAD_BF16, ne0, N0, (K0 + group - 1) / group),      /* w_scale */
        opd_idx(T, 0, T),                                                /* sorted_tok */
        opd_idx(ne + 1, 0, T + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX),     /* expert_offset */
        opd((uint32_t)RAD_I8, ne1, N1, K1),                              /* w_odd */
        opd((uint32_t)RAD_BF16, ne1, N1, (K1 + group - 1) / group),      /* w_odd_scale */
        opd((uint32_t)RAD_BF16, T, N),                                   /* y */
        opd_none() };                                                    /* split */
    R2D_PICK(list);
}

/* moe_gemm_ggml's operands in the float logical form (libref's ref_shapes.cpp): a, w [ne, N, K]
 * f32, sorted_tok, expert_offset, y. */
int r2d_shape_moe_gemm_ggml(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const char* ty = gs(p, n_p, "type");
    int64_t blk = 0;
    if (ty) {
        if (!std::strcmp(ty, "q8_0") || !std::strcmp(ty, "iq4_nl")) blk = 32;
        else if (!std::strcmp(ty, "q5_K") || !std::strcmp(ty, "q6_K") ||
                 !std::strcmp(ty, "iq2_xxs") || !std::strcmp(ty, "iq1_s") ||
                 !std::strcmp(ty, "iq3_xxs"))
            blk = 256;
    }
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const int64_t ne = gi(p, n_p, "n_expert", 0), tk = gi(p, n_p, "top_k", 0);
    if (blk <= 0 || M <= 0 || N <= 0 || K <= 0 || (K % blk) != 0 || ne <= 0 || tk <= 0)
        return RAD_E_UNSUPPORTED;
    const char* ord = gs(p, n_p, "a_order");
    const int64_t T = M * tk;
    const int64_t AR = (ord && !std::strcmp(ord, "sorted")) ? T : M;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, AR, K),                                  /* a */
        opd((uint32_t)RAD_F32, ne, N, K),                                /* w (logical) */
        opd_idx(T, 0, T, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),            /* sorted_tok */
        opd_idx(ne + 1, 0, T + 1, -1, (uint32_t)RAD_OPD_F_IDX_PREFIX),   /* expert_offset */
        opd((uint32_t)RAD_BF16, T, N),                                   /* y */
    };
    R2D_PICK(list);
}

/* ================================================================== the rotated int8 producers
 *
 * `x`/`gate_up` at the activation dtype, the codes [M, n] int8, one f32 scale per `group` of
 * columns, and the optional bf16 output each schema carries (the unrotated norm output or the
 * unrotated product). `group` is IQ8R's 256 and n is whole 256s -- what the library's rows claim --
 * so a geometry outside that band is not described at all rather than described as something the
 * kernel would not produce. */
static int64_t i8g_ngroups(const RadParam* p, int n_p, int64_t n) {
    const int64_t grp = gi(p, n_p, "group", 0);
    if (n <= 0 || grp <= 0 || n % grp) return -1;
    return n / grp;
}

/* rmsnorm_had_quant_i8g: `x`, `residual`:inout?, `w`w -> `q`, `scale`, `out_bf16`?. */
int r2d_shape_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd(D, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R2D_PICK(list);
}

/* had_quant_act_i8g: `x` -> `q`, `scale`. */
int r2d_shape_had_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng) };
    R2D_PICK(list);
}

/* gated_had_quant_i8g: `gate_up` -> `q`, `scale`, `out_bf16`?. The packed plane is [M, 2n]. */
int r2d_shape_gated_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R2D_PICK(list);
}

/* gate_had_quant_i8g: `gate`, `x` -> `q`, `scale`, `out_bf16`?. Two sources, one row each: the
 * gate is the column view of a [q|gate] projection whose pitch the launch reads off the operand. */
int r2d_shape_gate_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R2D_PICK(list);
}

/* attn_paged over a bf16 cache: q, kv_cache, block_table, seqused, no descales, out. The same
 * eight operands libr3d's and libr4d's hooks describe, so one fixture covers both. */
int r2d_shape_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    const uint32_t Q  = rad_dtype_parse(gs(p, n_p, "q_dtype"));
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t QT = Q == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : Q;
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? QT : kv;

    const RadOpdDesc list[] = {
        opd(QT, M, nh, hd),                       /* q */
        opd(KV, max_blocks, kvh, bs, 2 * hd),     /* kv_cache: K then V in each token's row */
        opd_idx(1, max_blocks, -1, 0, max_blocks),/* block_table: a page table, ids may repeat */
        opd_idx(1, 0, ctx),                       /* seqused: a constant, not a draw */
        opd_none(),                               /* k_descale */
        opd_none(),                               /* v_descale */
        opd_none(),                               /* cu_seqlens: the rectangular reading */
        opd(QT, M, nh, hd)                        /* out */
    };
    R2D_PICK(list);
}

/* The same op over the int8 cache: a key's row is 2 * head_dim codes followed by the two f16
 * scales they are read at, so the element dimension is four wider and the descales stay absent
 * (libref's i8 branch: "dense rows of 2 * head_dim + 4 bytes, each key's scales in its own
 * row"). */
int r2d_shape_attn_paged_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    const uint32_t QT = (uint32_t)RAD_BF16;
    const RadOpdDesc list[] = {
        opd(QT, M, nh, hd),                            /* q */
        opd((uint32_t)RAD_I8, max_blocks, kvh, bs, 2 * hd + 4),  /* kv_cache: codes then scales */
        opd_idx(1, max_blocks, -1, 0, max_blocks),     /* block_table */
        opd_idx(1, 0, ctx),                            /* seqused */
        opd_none(),                                    /* k_descale */
        opd_none(),                                    /* v_descale */
        opd_none(),                                    /* cu_seqlens */
        opd(QT, M, nh, hd)                             /* out */
    };
    R2D_PICK(list);
}

/* An index-fill descriptor of any dtype: the gdn state caches are index-addressed floats, and the
 * pfx-less builders above only spell the i32 forms. */
RadOpdDesc sh_idx(uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t max,
                  uint32_t flags, int64_t konst = -1) {
    RadOpdDesc d = opd(dt, d0, d1, d2, d3);
    d.fill      = (uint32_t)RAD_FILL_INDEX;
    d.idx_max   = max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

/* `cu` as libref builds it: N+1 i32 entries, each sequence's prefix sum. */
RadOpdDesc sh_cu(int64_t S) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, S + 1);
    d.fill      = (uint32_t)RAD_FILL_INDEX;
    d.idx_max   = 0;
    d.idx_const = -1;
    d.flags     = (uint32_t)RAD_OPD_F_IDX_CU;
    return d;
}

/* moe_scatter's: the routing in, the same slots sorted by expert out, then the offsets and the
 * counts, as libref's hook describes them so that one fixture covers every library's row. The ids
 * draw over the whole router, [0, n_expert), which exercises the sort rather than the dropping of
 * the slots that went to another rank. */
int r2d_shape_moe_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0);
    const int64_t k = gi(p, n_p, "top_k", 0);
    if (M <= 0 || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd_idx(M, k, ne), opd((uint32_t)RAD_I32, M * k),
                                opd((uint32_t)RAD_I32, ne + 1), opd((uint32_t)RAD_I32, ne) };
    R2D_PICK(list);
}

/* router_gemm_topk_scatter's: the router's [n_expert, K] weight, the shared arm's [1, K] one and
 * its [M, 1] output in the slots the schema gives them, then the router's [M, n_expert] logits and
 * the pair's five outputs, with the sort's three sized by THIS RANK'S SLICE (`n_local`, absent
 * meaning the slice is the router) -- exactly libref's list, so one fixture covers every library's
 * row. The gate is always described: the operand count is what says whether a call hands one, and
 * a case recorded from this list has ten operands, the counted form. */
int r2d_shape_router_gemm_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), K = gi(p, n_p, "K", 0);
    const int64_t ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    const int64_t nl = gi(p, n_p, "n_local", ne);
    if (M <= 0 || K <= 0 || ne <= 0 || k <= 0 || nl <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, ne, K), opd(D, 1, K), opd(D, M, ne),
                                opd((uint32_t)RAD_I32, M, k), opd(D, M, k),
                                opd((uint32_t)RAD_I32, M * k), opd((uint32_t)RAD_I32, nl + 1),
                                opd((uint32_t)RAD_I32, nl), opd(D, M, 1) };
    R2D_PICK(list);
}

/* moe_gather's: one row of `y_expert` a sorted slot, one row of route weights a token (top_k
 * entries of it), the flattened slot table, the shared pair and the output. `sorted_tok` is a
 * reading of a permutation -- a repeat would let two rows claim one (token, slot) -- so it is drawn
 * unique over the same range, exactly as libref describes it. */
int r2d_shape_moe_gather(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), k = gi(p, n_p, "top_k", 0);
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M * k, n), opd(D, M, k),
                                opd_idx(M * k, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
                                opd(D, M, n), opd(D, M), opd(D, M, n) };
    R2D_PICK(list);
}

/* logits_gemm's: the activation rows, the head, f32 logits. The head is described at its logical
 * shape at the activation dtype -- what a container's int8 head decodes to -- which is what libref
 * describes too, so both rows of the op share one description and one fixture covers the op
 * whichever head it was recorded from. */int r2d_shape_logits_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    const int64_t ne = gi(p, n_p, "n_embd", 0);
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, ne), opd(D, nv, ne), opd((uint32_t)RAD_F32, M, nv) };
    R2D_PICK(list);
}

/* gdn_conv_recurrent_update_had's, laid out as libref's gdn_conv_recurrent_update is (ref_shapes.cpp
 * gdn_recurrent_tail) and then the two operands that op does not have: the codes and their scale.
 * The head counts are not parameters of any gdn op -- a kernel reads them off the tensors -- so the
 * caller supplies `n_head_k` and `n_head_v` (rad-kbench's ShapeCtx does), and `n_seq` for a ragged
 * batch. This hook is the only description the `_had` op has: libref implements the base op and the
 * quantiser separately, and the ABI's fusion step holds sixteen operands while this fold has
 * eighteen, so a chain cannot describe it either. */
int r2d_shape_gdn_conv_recurrent_had(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t Hk = gi(p, n_p, "n_head_k", 0), Hv = gi(p, n_p, "n_head_v", 0);
    const int64_t hk = gi(p, n_p, "head_k", 0), hv = gi(p, n_p, "head_v", 0);
    const int64_t width = gi(p, n_p, "conv_width", 4);
    const int64_t M = gi(p, n_p, "q_len", 0);          /* the band's ceiling */
    const int64_t S = gi(p, n_p, "n_seq", 1);
    /* One scale a (token, head) at `group` 128, one a pair of heads at 256 (IQ8R's). */
    const int64_t grp = gi(p, n_p, "group", hv);
    if (Hk <= 0 || Hv <= 0 || hk <= 0 || hv <= 0 || width < 2 || M <= 0 || S <= 0) 
        return RAD_E_UNSUPPORTED;
    if (grp != hv && grp != 2 * hv) return RAD_E_UNSUPPORTED;

    const uint32_t D = (uint32_t)RAD_BF16, F = (uint32_t)RAD_F32;
    const int64_t T = S * M, conv_dim = 2 * Hk * hk + Hv * hv;
    const int64_t sl = width - 2 + M;
    /* Under `anchor` the recurrent state is six columns a sequence -- three copies of the
     * committed state, then three factor blocks (abi/rad_gdn_anchor.h) -- and a step's records
     * have to fit before the block's stamp, which libref's hook refuses rather than describes. */
    const bool anchor = gs(p, n_p, "state_form") &&
                        std::strcmp(gs(p, n_p, "state_form"), "anchor") == 0;
    if (anchor) {
        const int64_t groups = (hv + 31) / 32, fstr = groups * hk + hv + 2 * groups;
        const int64_t tmax = std::min<int64_t>(16, (hv * hk - 1) / fstr);
        if (tmax < 1 || M > tmax) return RAD_E_UNSUPPORTED;
        /* Six columns a sequence, and the pool sized exactly to them: a wider table is a
         * different question (a step reads six). The draw cannot address one sequence's column
         * range, so a case that describes more than one sequence hands two of them one slot --
         * record recipes at n_seq 1. */
        const int64_t cols = 6, slots = S * cols;
        const RadOpdDesc lista[] = {
            opd(D, T, conv_dim),                                   /* x */
            opd(D, conv_dim, width),                               /* conv_w */
            opd_none(),                                            /* conv_b */
            sh_idx(D, S, conv_dim, sl, 0, S, (uint32_t)RAD_OPD_F_IDX_UNIQUE),  /* conv_state */
            sh_idx((uint32_t)RAD_I32, S, 0, 0, 0, S, (uint32_t)RAD_OPD_F_IDX_UNIQUE),  /* conv_idx */
            opd(D, T, Hv), opd(D, T, Hv),                          /* a, b */
            opd(F, Hv), opd(F, Hv),                                /* A_log, dt_bias */
            sh_idx(F, slots, Hv, hv, hk, slots, (uint32_t)RAD_OPD_F_IDX_UNIQUE),  /* state */
            sh_idx((uint32_t)RAD_I32, S, cols, 0, 0, slots, 0),    /* state_idx [S, cols] */
            sh_idx((uint32_t)RAD_I32, S, 0, 0, 0, 0, 0, 1),        /* num_accepted: all ones */
            sh_cu(S),                                              /* cu */
            opd(D, T, Hv, hv),                                     /* z */
            opd(F, hv),                                            /* norm_w */
            opd(D, T, Hv, hv),                                     /* o */
            opd((uint32_t)RAD_I8, T, Hv * hv),                     /* o_q */
            opd(F, T, grp == 2 * hv ? Hv / 2 : Hv),                /* o_scale */
        };
        R2D_PICK(lista);
    }
    const RadOpdDesc list[] = {
        opd(D, T, conv_dim),                                   /* x */
        opd(D, conv_dim, width),                               /* conv_w */
        opd_none(),                                            /* conv_b */
        sh_idx(D, S, conv_dim, sl, 0, S, (uint32_t)RAD_OPD_F_IDX_UNIQUE),  /* conv_state */
        sh_idx((uint32_t)RAD_I32, S, 0, 0, 0, S,
               (uint32_t)RAD_OPD_F_IDX_UNIQUE),                /* conv_idx: one slot a sequence */
        opd(D, T, Hv), opd(D, T, Hv),                          /* a, b */
        opd(F, Hv), opd(F, Hv),                                /* A_log, dt_bias */
        sh_idx(F, T, Hv, hv, hk, T, (uint32_t)RAD_OPD_F_IDX_UNIQUE),    /* state: a slot a token */
        sh_idx((uint32_t)RAD_I32, S, M, 0, 0, T, 0),           /* state_idx [S, q_len] */
        sh_idx((uint32_t)RAD_I32, S, 0, 0, 0, 0, 0, 1),        /* num_accepted: all ones */
        sh_cu(S),                                              /* cu */
        opd(D, T, Hv, hv),                                     /* z */
        opd(F, hv),                                            /* norm_w */
        opd(D, T, Hv, hv),                                     /* o */
        opd((uint32_t)RAD_I8, T, Hv * hv),                     /* o_q */
        opd(F, T, grp == 2 * hv ? Hv / 2 : Hv),                /* o_scale */
    };
    R2D_PICK(list);
}

/* sam_attn's: a row of n_head * head_dim, one raster grid_h x grid_w segment a cu entry, and the
 * two rel_pos tables. Their length is 2*tile-1 with the tile the window, or the grid axis for a
 * global layer -- the length a geometry needs, which the op resamples along dim 0 when the
 * container's table is the checkpoint's 127 rows. `n_seq` is the batch's shape, as in libref's
 * hook of the same op, so one description covers both libraries. */
int r2d_shape_sam_attn(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nh = gi(p, n_p, "n_head", 0);
    const int64_t gh = gi(p, n_p, "grid_h", 0), gw = gi(p, n_p, "grid_w", 0);
    const int64_t win = gi(p, n_p, "window", 0);
    if (M <= 0 || hd <= 0 || nh <= 0 || gh <= 0 || gw <= 0 || win < 0) return RAD_E_UNSUPPORTED;
    int64_t S = gi(p, n_p, "n_seq", 1);
    if (S < 1) S = 1;
    const int64_t W = nh * hd;
    const int64_t th = win > 0 ? win : gh, tw = win > 0 ? win : gw;
    const int64_t tab = 2 * (th > tw ? th : tw) - 1;
    const RadOpdDesc list[] = { opd(D, M, W), opd(D, M, W), opd(D, M, W),
                                opd_idx(S + 1, M, -1, (uint32_t)RAD_OPD_F_IDX_CU),
                                opd(D, M, W), opd(D, tab, hd), opd(D, tab, hd) };
    R2D_PICK(list);
}

} /* extern "C" */
