/* r2d_moe_w4nl.hip -- `moe_gemm_q` at dtype w4nl64a8i8h: the routed experts' codebook-int4 GEMM
 * on RDNA2.
 *
 *   y[i, :] = a[row(i), :] @ w[e(i)]^T   for every row i of the expert-sorted order,
 *   e(i) the expert whose offset range holds i, row(i) per `a_order`,
 *
 * y bf16 in sorted order (one row per (token, slot)), a dropped slot a row of zeros. An expert is
 * libquant's w4nl codebook: u4 codes into a sixteen-entry f32 table, one E4M3 scale per (row, 64
 * of K) and one f32 second-level scale for the weight, against an int8 activation with one f32
 * scale per (row, `a_group` of K). This is Qwen3.8-Next-Flash's `ffn_down_exps` and its layer 48
 * `ffn_gate_up_exps`; the same op's other expert forms are r2d_moe_i8.hip's (plain int8) and the
 * trellis one, which is another row.
 *
 * ================================================================== the arithmetic
 *
 * libref's quant_dot, which is the definition:
 *
 *   for each group g of the weight's `group` = 64 k, ascending:
 *       sub  = sum over the group of a[m,k] * table[code(w,n,k)]     (f32, ascending k)
 *       sb   = scale[n][g] * scale2                                  (one f32 multiply)
 *       acc  = acc + (sub * a_scale[m][g * 64 / a_group]) * sb
 *
 * With -ffp-contract=off (rad_hipify sets it on every unit) that is two multiplies and an add a
 * group, in that order, and `scale2` appears in it exactly once. `sb` is exact when `scale2` is a
 * power of two, which the shipped container's is (2^-13).
 *
 * The codes are not multiplied as the codebook. On RDNA2 there is no fp8 and no bf16 arithmetic;
 * what there is, is v_dot4_i32_i8, four exact signed int8 MACs a lane a cycle against an f32 MAC's
 * one. So the sixteen levels are read as *the nearest of one int8 set* (r2d_w4nl.h):
 *
 *       table[c]  ~=  kLevel[c] * kUnit        kLevel = 6 17 29 42 58 74 95 116 (+ negatives)
 *
 * and a group's sub-sum becomes an exact int32:
 *
 *       sub_i = sum over the group of a[m,k] * kLevel[code]          (int32, exact)
 *       subf  = (float)sub_i * kUnit                                 (one f32 rounding)
 *       acc   = acc + (subf * a_scale[...]) * sb                     (libref's fold, unchanged)
 *
 * `subf` is the reference's `sub`: the level sum, reconstructed at the unit. What is left is the
 * level error itself -- 2.4e-3 of the stored weight in relative L2 over a real expert -- and it is
 * the whole difference between this row and libref's. It is a different weight, not a different
 * rounding, so this row claims no bit-exactness anywhere and the entry point's `computes` text
 * says so. Everything else is exact: an int8 product sum is an exact integer in any order, so the
 * group boundary, the code's level, the lane tree that closes it and the number of times scale2 is
 * folded are all checkable, and `tests/r2d_moe_device_test.cpp` verifies them on the card.
 *
 * ================================================================== the stored form
 *
 * An expert reaches this kernel as two joined blobs (abi/rad_planes.h) -- `codes,table` and
 * `scale,scale.1` -- so the block resolves its planes from the blob's own header rather than from
 * the operand's shape, exactly as r2d_hc_read.hip does for the gated residual's matrices. Both
 * blobs are per expert: a table pointer array names them, and the expert's scale, its second-level
 * scale and its codebook are all inside its own bytes. The one check the shapes cannot make is
 * that the table *is* the codebook the int8 levels describe, so the block compares its sixteen f32
 * entries against them before it computes and writes nothing if they differ: the stored form's tag
 * names a layout, not a codebook, and a blob relaid out for another container would otherwise pass
 * every check and be multiplied by the wrong numbers.
 *
 * ================================================================== the arm
 *
 * One block serves one segment of one expert's run -- at most MT rows of it -- against kSlots = 32
 * output columns, which is the shape of r2d_moe_i8.hip's arm with the group halved to the
 * codebook's 64. Every lane group of eight lanes owns one output column and splits the group's 64
 * codes eight each: one code dword a lane, expanded to eight int8 levels through a 256-entry table
 * in LDS built at block start (two codes an entry: the expansion is two lookups a dword rather
 * than one a code). All MT rows of the segment ride along in LDS, so one weight dword serves every
 * row of it and a block reads its expert's plane once however many rows the segment has. MT
 * follows the mean run length, T / n_expert rounded up to a power of two: at a decode step it is 1
 * and each block is the weight stream and nothing else.
 *
 * K is whole 64-code groups (the schema's `group` is 128, the codebook's is 64, and the entry
 * point requires K % 64 == 0 for both classes), so a group never stops early and the activation's
 * dword is always whole. N, `parts` and the two parity classes are as the int8 row has them: a
 * class may be narrower (`N_odd`) or shorter (`K_odd`), `parts` stacks a fused projection's parts,
 * and a class narrower than the widest one writes zeros after its own columns of each part.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_i8.h"
#include "r2d_moe.h"
#include "r2d_plugin.h"
#include "r2d_w4nl.h"
#include "rad_planes.h"

namespace {

using r2d_i8::i8_xor_sum;
using r2d_moe::moe_tile_of;
using r2d_moe::moe_wtab_at;
namespace w4nl = r2d_w4nl;

/* The codebook's scale group, lanes that share one weight row, and the block: eight waves of four
 * weight rows, 32 output columns -- r2d_moe_i8.hip's geometry, whose K loop this one is. */
constexpr int kGRP = w4nl::kGroup;
constexpr int kKL = 8;
constexpr int kSegThreads = 8 * kWave;
constexpr int kSegWaves = kSegThreads / kWave;
constexpr int kRowWave = kWave / kKL;
constexpr int kSlots = kSegWaves * kRowWave;
/* A lane's eight codes are one dword of the weight's packed nibbles and two dwords of the
 * activation's bytes, so the two sides are counted apart: the weight a dword a lane a group, the
 * activation two, and a staged group row is sixteen dwords of the activation's codes. */
constexpr int kLaneCodes = kGRP / kKL;            /* 8 codes a lane */
constexpr int kLaneDwords = kLaneCodes / 4;       /* 2 dwords of activation codes a lane */
constexpr int kRowDwords = kGRP / 4;              /* 16 dwords staged a group row */
constexpr int kStageCodes = 8;                    /* the unit a thread stages */
constexpr int kRowUnits = kGRP / kStageCodes;     /* 8 units a row */

/* One class's expert tables: the joined `codes,table` and `scale,scale.1` blobs, per entry, and
 * the class's [n, k]. The pitch between entries is 0 for a device pointer array (what the engine
 * binds) and the blob's size for a stacked one, which this row declines (see the entry point). */
struct W4Cls {
    const uint8_t* w;
    const uint8_t* s;
    uint32_t w_s0;
    uint32_t s_s0;
    uint32_t n, k;
};

/* A plane of the joined form: where its bytes start, the extents it was joined with and the block
 * it covers. The role is matched by a bounded compare, so a plane this kernel cannot read leaves
 * the struct null and the block writes nothing rather than decoding another plane's bytes. */
struct W4Plane {
    const uint8_t* p = nullptr;
    long long rows = 0, cols = 0, row_bytes = 0, block0 = 0, block1 = 0;
    int       dt = 0;
    explicit operator bool() const { return p != nullptr; }
};

__device__ __forceinline__ bool w4_role_is(const char* a, const char* b) {
    for (int i = 0; i < RAD_ENC_STR; ++i) {
        if (a[i] != b[i]) return false;
        if (!a[i]) return true;
    }
    return true;
}

/* Two planes are what a layout hook joins, one blob per (codes,table) and per (scale,scale.1). */
__device__ __forceinline__ bool w4_plane(const void* base, const char* role, W4Plane* out) {
    if (!base) return false;
    const RadPlanesHeader* h = (const RadPlanesHeader*)base;
    if (h->magic != RAD_PLANES_MAGIC || h->n_planes != 2) return false;
    const RadPlanesEntry* e =
        (const RadPlanesEntry*)((const uint8_t*)base + sizeof(RadPlanesHeader));
    for (int i = 0; i < 2; ++i) {
        if (!w4_role_is(e[i].role, role)) continue;
        out->p = (const uint8_t*)base + e[i].offset;
        out->rows = e[i].rows;
        out->cols = e[i].cols;
        out->row_bytes = e[i].row_bytes;
        out->block0 = e[i].block[0];
        out->block1 = e[i].block[1];
        out->dt = (int)e[i].dtype;
        return true;
    }
    return false;
}

/* 8 codes as two dwords. `ALIGN8` is the activation's: its rows are `a_ld` apart and a lane's
 * eight codes start at a multiple of eight inside one, so an activation whose base and pitch are
 * both whole eights takes the vector load and one that is not takes the byte path.
 *
 * The weight's code dword has no such flag: a plane's rows are `row_bytes` apart and a group
 * starts at a multiple of 32 bytes into one, so four-byte alignment is a property of the *plane*
 * (K whole 64s makes it one) which the entry point cannot see from the device. The block tests it
 * once and takes the byte path if it ever fails, rather than reading four bytes it may not. */
template <bool ALIGN8>
__device__ __forceinline__ void w4_ld8(const int8_t* __restrict__ p, uint32_t* d) {
    if constexpr (ALIGN8) {
        const r2d_u32x2 v = *(const __attribute__((address_space(1))) r2d_u32x2*)p;
        d[0] = v.x;
        d[1] = v.y;
    } else {
        for (int i = 0; i < 2; ++i) {
            const uint8_t* q = (const uint8_t*)p + 4 * i;
            d[i] = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) |
                   ((uint32_t)q[3] << 24);
        }
    }
}

/* The four bytes of a lane's code dword, at whichever of the two paths the plane allows. */
__device__ __forceinline__ uint32_t w4_ld_code4(const uint8_t* __restrict__ p, bool aligned) {
    if (aligned) return *(const __attribute__((address_space(1))) uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

/* ================================================================== one segment of one run
 *
 * `kSlots` output columns of one expert against MT rows of its run. The store is bounded by the
 * run and by N; a row of the segment past the run belongs to another block, and a slot past N to
 * another block's columns. A block whose expert does not resolve -- a plane it cannot read, a
 * codebook that is not this one, a scale at another group -- writes nothing at all, which is the
 * library's idiom for a weight that was re-declared under a row that cannot read it.
 */
template <int MT, bool ALIGN8>
__global__ __launch_bounds__(kSegThreads) void moe_w4nl_seg_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, int32_t has_as,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y, int32_t T, int32_t N, int32_t n_expert, int32_t top_k,
    int32_t a_sorted, int32_t a_lim, int32_t a_ld, int32_t as_ld, int32_t y_ld, uint32_t parts,
    uint32_t fy, int32_t a_shift, W4Cls c0, W4Cls c1) {
    uint32_t e = 0, r0 = 0, re = 0;
    if (!moe_tile_of((uint32_t)blockIdx.x, off, (uint32_t)n_expert, (uint32_t)T, (uint32_t)MT,
                     &e, &r0, &re))
        return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int kl   = lane & (kKL - 1);
    const int slot = wave * kRowWave + lane / kKL;      /* 0 .. kSlots - 1 */
    const int n    = (int)blockIdx.y * kSlots + slot;

    if (e == UINT32_MAX) {
        if (kl == 0 && n < N) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int i = (int)r0 + m;
                if (i < (int)re) Y[(size_t)i * y_ld + n] = 0u;
            }
        }
        return;
    }

    const W4Cls c = (e & 1u) ? c1 : c0;
    const uint32_t ix = e >> 1;
    const void* wb = moe_wtab_at((const void* const*)c.w, c.w_s0, ix);
    const void* sb = moe_wtab_at((const void* const*)c.s, c.s_s0, ix);

    W4Plane codes, table, scale, s2p;
    if (!w4_plane(wb, "codes", &codes) || !w4_plane(wb, "table", &table) ||
        !w4_plane(sb, "scale", &scale) || !w4_plane(sb, "scale.1", &s2p))
        return;
    /* The geometry the layout hook accepted, re-checked where the bytes are: a code a value, a
     * scale a (row, 64 of K), a codebook of sixteen f32 entries and one second-level scale. */
    if (codes.dt != (int)RAD_U4 || codes.block0 != 1 || codes.block1 != 1 ||
        codes.rows < (long long)c.n || codes.cols < (long long)c.k ||
        codes.row_bytes * 2 < (long long)c.k)
        return;
    if (scale.dt != (int)RAD_F8E4M3 || scale.block0 != 1 || scale.block1 != kGRP ||
        scale.rows < (long long)c.n || scale.row_bytes < (long long)(c.k / kGRP))
        return;
    if (table.dt != (int)RAD_F32 || table.rows * table.cols < w4nl::kEntries) return;
    if (s2p.dt != (int)RAD_F32 || s2p.rows * s2p.cols < 1) return;
    /* The codebook itself, once for the block: sixteen uniform loads against sixteen constants. */
    if (!w4nl::table_matches((const float*)table.p)) return;
    const float s2 = *(const float*)s2p.p;
    if (!(s2 > 0.0f) || !(s2 < 3.0e38f)) return;
    /* Whether this expert's code plane can be read a dword at a time (see w4_ld8). */
    const bool codes4 = (((uintptr_t)codes.p | (uintptr_t)codes.row_bytes) & 3u) == 0;

    /* The expansion's table, two codes an entry: built once, read four times a code dword. */
    __shared__ uint32_t sPair[256];
    for (int i = tid; i < 256; i += kSegThreads) sPair[i] = w4nl::levels_of_pair((unsigned)i);
    __shared__ __align__(16) uint32_t sA[MT][kRowDwords];

    /* The segment's activation rows, hoisted: the index is read once per segment rather than per
     * K group and per store. -1 is a dropped slot, or a token past the activation -- a row of
     * zeros, which is what libref writes for either. */
    int32_t s_tok[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        int32_t t = -1;
        const int i = (int)r0 + r;
        if (i < (int)re) {
            const int32_t f = sorted[i];
            if (f >= 0) {
                const int tok = a_sorted ? i : (int)(f / top_k);
                if (tok < a_lim) t = tok;
            }
        }
        s_tok[r] = t;
    }

    /* This column: which part of the output it lands in, and which weight row of the expert serves
     * it. A class narrower than the widest one leaves each part's tail columns at zero. */
    const uint32_t nn  = (uint32_t)(n < N ? n : 0);
    const uint32_t pp  = fy ? nn / fy : 0u;
    const uint32_t jj  = nn - pp * fy;
    const uint32_t fc  = c.n / parts;
    const bool col_live = (n < N) && (pp < parts) && (jj < fc);
    const uint32_t wrow = col_live ? pp * fc + jj : 0u;
    const uint8_t* __restrict__ b_row = codes.p + (size_t)wrow * (size_t)codes.row_bytes;
    const uint8_t* __restrict__ s_row = scale.p + (size_t)wrow * (size_t)scale.row_bytes;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    __syncthreads();
    const int ngrp = (int)(c.k / (uint32_t)kGRP);
    for (int g = 0; g < ngrp; ++g) {
        const int k0 = g * kGRP;

        /* The segment's codes: MT rows of the group, a dead row staged as zeros so the products are
         * the +0 libref sums. One row needs no staging -- the wave's four columns read the same
         * codes, so the load is a broadcast and the group keeps no barrier. */
        if constexpr (MT > 1) {
            for (int idx = tid; idx < MT * kRowUnits; idx += kSegThreads) {
                const int r = idx / kRowUnits;
                const int u = idx % kRowUnits;
                const int32_t t = s_tok[r];
                uint32_t d[2] = { 0u, 0u };
                if (t >= 0) w4_ld8<ALIGN8>(A + (size_t)t * a_ld + k0 + u * kStageCodes, d);
                *(r2d_u32x2*)(&sA[r][u * 2]) = r2d_u32x2{ d[0], d[1] };
            }
            __syncthreads();
        }

        int32_t gi[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) gi[m] = 0;

        if (col_live) {
            /* The code dword: 32 bytes a group, four a lane, the lane's eight codes. */
            const uint8_t* __restrict__ cp = b_row + (size_t)k0 / 2 + (size_t)kl * 4;
            const uint32_t wc = w4_ld_code4(cp, codes4);
            uint32_t lv[2];
            w4nl::levels_of_dword(sPair, wc, &lv[0], &lv[1]);
            if constexpr (MT == 1) {
                uint32_t aw[2] = { 0u, 0u };
                const int32_t t = s_tok[0];
                if (t >= 0) w4_ld8<ALIGN8>(A + (size_t)t * a_ld + k0 + kl * kLaneCodes, aw);
                gi[0] = sdot4_i8x4(aw[0], lv[0], gi[0]);
                gi[0] = sdot4_i8x4(aw[1], lv[1], gi[0]);
            } else {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int u = kl * kLaneDwords;   /* the lane's two dwords of codes */
                    gi[m] = sdot4_i8x4(sA[m][u], lv[0], gi[m]);
                    gi[m] = sdot4_i8x4(sA[m][u + 1], lv[1], gi[m]);
                }
            }
        }

        /* The group closes: libref's fold over the lane tree's exact sub-sum, with the level set's
         * unit put back where the reference's `sub` is and the second-level scale inside `sb`,
         * exactly once. The activation's scale is read at the group's index of its own grid, which
         * 64/a_group-fold many weight groups share. */
        const float sb = col_live ? (e4m3_to_f32(s_row[g]) * s2) : 0.0f;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int32_t t = s_tok[m];
            const float sa = (has_as && t >= 0) ? AS[(size_t)t * as_ld + (g >> a_shift)] : 1.0f;
            const float subf = (float)i8_xor_sum<kKL>(gi[m]) * w4nl::kUnit;
            acc[m] = acc[m] + (subf * sa) * sb;
        }
        if constexpr (MT > 1) __syncthreads();
    }

    /* The group's first lane stores: the fold already ran in every lane of the group over the
     * tree's sub-sums, so every one of the eight holds the whole output and no exchange is left. A
     * dead row's accumulator is a sum of signed zeros, so the +0 libref writes is written instead
     * of its sign. */
    if (kl == 0 && n < N) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int i = (int)r0 + m;
            if (i >= (int)re) continue;
            Y[(size_t)i * y_ld + n] = f32_to_bf16(col_live && s_tok[m] >= 0 ? acc[m] : 0.0f);
        }
    }
}

/* The smallest joined blob there can be: two planes' entries over a header. A table entry's tensor
 * is the first expert's stored shape with the expert axis prepended at stride 0 (issue.cpp's
 * weight_table_tensor), so its last extent is one blob's size and a shorter one is not a join. */
static constexpr long long kBlobMin =
    (long long)sizeof(RadPlanesHeader) + 2 * (long long)sizeof(RadPlanesEntry);

/* One expert class's tables. The operand is a device pointer array of joined blobs, which is what
 * the engine binds for a RAD_OPD_WTAB; `cnt` is how many experts the class holds. The engine
 * keeps each entry's declared shape ([cnt, n, k] for codes and [cnt, n, k/64] or [cnt, n, k] for
 * scales), while a standalone caller may pass [cnt, blob_bytes]; both are accepted and the kernel
 * validates the joined header on the device. */
static int moe_w4nl_cls_of(const RadTensor* w, const RadTensor* s, long long cnt, long long n,
                           long long k, W4Cls* c) {
    if (!w || !s || w->rank < 2 || s->rank < 2) return R2D_NO(RAD_E_SHAPE);
    /* A joined blob carries its own header per expert, so the table has to be an array of its own
     * pointers: the stacked form has no per-expert header to walk. */
    if (w->stride[0] != 0 || s->stride[0] != 0) return R2D_NO(RAD_E_UNSUPPORTED);
    if (w->shape[0] < cnt || s->shape[0] < cnt) return R2D_NO(RAD_E_SHAPE);
    if (w->rank >= 3) {
        if (w->shape[1] < n || w->shape[2] < k) return R2D_NO(RAD_E_SHAPE);
    } else if (r2d_dim(w, 1) < kBlobMin) {
        return R2D_NO(RAD_E_SHAPE);
    }
    if (s->rank >= 3) {
        if (s->shape[1] < n || s->shape[2] < (k / kGRP)) return R2D_NO(RAD_E_SHAPE);
    } else if (r2d_dim(s, 1) < kBlobMin) {
        return R2D_NO(RAD_E_SHAPE);
    }
    /* The join's stored dtype is its first plane's: u4 codes and E4M3 scales, in that order, so a
     * swapped pair of operands is refused here rather than read as the other one's bytes. */
    if (w->dtype != RAD_U4 || s->dtype != RAD_F8E4M3) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_p(w) || !r2d_p(s)) return R2D_NO(RAD_E_INVAL);
    c->w    = (const uint8_t*)r2d_p(w);
    c->s    = (const uint8_t*)r2d_p(s);
    c->w_s0 = 0;
    c->s_s0 = 0;
    c->n    = (uint32_t)n;
    c->k    = (uint32_t)k;
    return RAD_OK;
}

}  /* namespace */

/* moe_gemm_q's ten-operand schema: [a, a_scale, w, w_scale, sorted_tok, expert_offset, w_odd,
 * w_odd_scale, y, split]. `a_order` is read as either: the gate_up projection gathers one row a
 * token (`token`) and the down projection reads one a (token, slot) (`sorted`), and this dtype is
 * both of them. */
extern "C" int r2d_rad_moe_gemm_w4nl64i8(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "w4nl64a8i8h") != 0) return R2D_NO(RAD_E_DTYPE);
    /* The schema's `group` is the int8 forms' weight group, and the block that declares this op
     * states 128 for it whatever the experts are; the codebook's own group is the dtype's, and 64
     * is the only one this row reads. Both spellings are accepted, and neither is trusted: the
     * device re-checks the joined scale's block against 64. */
    const long long grp = r2d_geti_or(a, "group", kGRP);
    if (grp != kGRP && grp != 128) return R2D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* A  = r2d_opt(a, 0);
    const RadTensor* As = r2d_opt(a, 1);
    const RadTensor* W0 = r2d_opt(a, 2);
    const RadTensor* S0 = r2d_opt(a, 3);
    const RadTensor* ST = r2d_opt(a, 4);
    const RadTensor* OF = r2d_opt(a, 5);
    const RadTensor* W1 = r2d_opt(a, 6);
    const RadTensor* S1 = r2d_opt(a, 7);
    const RadTensor* Y  = r2d_opt(a, 8);
    if (!A || !W0 || !S0 || !ST || !OF || !W1 || !S1 || !Y) return R2D_NO(RAD_E_INVAL);
    /* `split` is a second kernel's partial sums, not this arm's form: the whole K is this block's. */
    if (r2d_opt(a, 9)) return R2D_NO(RAD_E_UNSUPPORTED);

    if (A->dtype != RAD_I8 || !r2d_is_bf16(Y)) return R2D_NO(RAD_E_DTYPE);
    if (ST->dtype != RAD_I32 || OF->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    /* The rotation's 1/128 lives in the activation's scale stream, so an int8 activation without
     * one is not a call this row can answer; libref would read it as 1.0f. */
    if (As && As->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    const long long N0 = r2d_geti_or(a, "N", 0);
    const long long K0 = r2d_geti_or(a, "K", 0);
    const long long N1 = r2d_geti_or(a, "N_odd", N0);
    const long long K1 = r2d_geti_or(a, "K_odd", K0);
    const long long parts = r2d_geti_or(a, "parts", 1);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 1);
    /* The activation's scale group: 64 (the codebook's own), 128 or 256, so the grid's index is a
     * shift of the weight group's. A finer weight group than the activation's is not a form. */
    const long long ag = r2d_geti_or(a, "a_group", kGRP);
    if (N0 < 1 || K0 < 1 || N1 < 1 || K1 < 1 || parts < 1 || n_expert < 1 || top_k < 1)
        return R2D_NO(RAD_E_SHAPE);
    if (ag != kGRP && ag != 2 * kGRP && ag != 4 * kGRP) return R2D_NO(RAD_E_UNSUPPORTED);
    if (N0 % parts || N1 % parts) return R2D_NO(RAD_E_SHAPE);
    /* `parts` stacks a fused projection in the weight rows and in the output columns, so a class's
     * columns of one part are N_q / parts and each of them is a slot of this arm's 32-column
     * blocks: a part is a multiple of the 16 codes a lane group closes. */
    if ((N0 / parts) % 16 || (N1 / parts) % 16) return R2D_NO(RAD_E_SHAPE);
    /* The codebook's group is the fold: a group that stops early is not a group. */
    if (K0 % kGRP || K1 % kGRP) return R2D_NO(RAD_E_SHAPE);

    const long long N = N0 > N1 ? N0 : N1;
    const long long K = K0 > K1 ? K0 : K1;
    if (N > 0x7fffffffLL || K > 0x7fffffffLL || n_expert > 65536LL) return R2D_NO(RAD_E_SHAPE);

    /* The output declares the rows: one per (token, slot), in the scatter's order. */
    long long yrows = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    if (y_ld < N || yrows < 1) return R2D_NO(RAD_E_STRIDE);
    const long long T = yrows;
    if (T > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(ST) < T || r2d_numel(OF) < n_expert + 1) return R2D_NO(RAD_E_SHAPE);

    /* `a_order` is explicit rather than inferred from the row count: an activation with one row per
     * token is the one a row count of T never tells apart from one per (token, slot). Both are
     * this row's: the gate_up projection gathers token rows and the down projection reads sorted
     * ones. */
    int a_sorted = 0;
    const char* ord = r2d_gets(a, "a_order");
    if (ord && *ord) {
        if (!std::strcmp(ord, "sorted"))      a_sorted = 1;
        else if (!std::strcmp(ord, "token"))  a_sorted = 0;
        else return R2D_NO(RAD_E_UNSUPPORTED);
    }
    if (T % top_k) return R2D_NO(RAD_E_SHAPE);
    const long long AR = a_sorted ? T : T / top_k;
    long long arows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    if (a_ld < K || arows < AR) return R2D_NO(RAD_E_STRIDE);

    const long long nga = (K + ag - 1) / ag;
    long long as_ld = 0;
    if (As) {
        long long srows = 0;
        as_ld = r2d_rows_pitch(As, nga, &srows);
        if (as_ld < nga || srows < AR) return R2D_NO(RAD_E_STRIDE);
    }

    /* Class q holds experts e with e % 2 == q at entry e / 2, ceil((n_expert - q) / 2) of them. */
    W4Cls cls[2] = { W4Cls{}, W4Cls{} };
    const long long cnt[2] = { (n_expert + 1) / 2, n_expert / 2 };
    const long long Nq[2] = { N0, N1 }, Kq[2] = { K0, K1 };
    const RadTensor* Wt[2] = { W0, W1 };
    const RadTensor* St[2] = { S0, S1 };
    for (int q = 0; q < 2; ++q) {
        if (cnt[q] <= 0) continue;
        const int rc = moe_w4nl_cls_of(Wt[q], St[q], cnt[q], Nq[q], Kq[q], &cls[q]);
        if (rc < 0) return rc;
    }

    /* A lane's eight activation codes are one 8-byte load behind the row's start, so an activation
     * whose base and row pitch are both whole eights takes the vector path and anything else the
     * byte one. K is whole 64s, so a dense activation's pitch always is. */
    const bool aligned8 = r2d_aligned(r2d_p(A), 8) && ((a_ld % 8) == 0);
    const hipStream_t st = (hipStream_t)stream;

    /* The segment height: the mean run, rounded up to a power of two. */
    long long avg = (T + n_expert - 1) / n_expert;
    if (avg < 1) avg = 1;
    int mt = 1;
    while (mt < avg && mt < 16) mt <<= 1;

    const uint32_t fy = (uint32_t)(N / parts);
    const int32_t  a_shift = ag == 4 * kGRP ? 2 : (ag == 2 * kGRP ? 1 : 0);
    const uint32_t parts_u = (uint32_t)parts;
    const long long ny = (N + kSlots - 1) / kSlots;
    const long long nx = (T + (long long)mt - 1) / mt + n_expert + 1;
    if (ny > 65535LL || nx > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)nx, (unsigned)ny);
    const dim3 block((unsigned)kSegThreads);

#define R2D_MOEW4_ARGS                                                                          \
    (const int8_t*)r2d_p(A), (const float*)(As ? r2d_p(As) : nullptr), (int32_t)(As != nullptr), \
        (const int32_t*)r2d_p(ST), (const int32_t*)r2d_p(OF), (uint16_t*)r2d_wp(Y), (int32_t)T,  \
        (int32_t)N, (int32_t)n_expert, (int32_t)top_k, a_sorted, (int32_t)AR, (int32_t)a_ld,     \
        (int32_t)as_ld, (int32_t)y_ld, parts_u, fy, a_shift, cls[0], cls[1]

#define R2D_MOEW4_LAUNCH(MTV, ALIGNED)                                                          \
    moe_w4nl_seg_kernel<MTV, ALIGNED><<<grid, block, 0, st>>>(R2D_MOEW4_ARGS)

#define R2D_MOEW4_MT(MTV)                                                                       \
    do {                                                                                        \
        if (aligned8) R2D_MOEW4_LAUNCH(MTV, true);                                              \
        else          R2D_MOEW4_LAUNCH(MTV, false);                                             \
    } while (0)

    if (mt <= 1)       R2D_MOEW4_MT(1);
    else if (mt == 2)  R2D_MOEW4_MT(2);
    else if (mt <= 4)  R2D_MOEW4_MT(4);
    else if (mt <= 8)  R2D_MOEW4_MT(8);
    else               R2D_MOEW4_MT(16);

#undef R2D_MOEW4_MT
#undef R2D_MOEW4_LAUNCH
#undef R2D_MOEW4_ARGS

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
