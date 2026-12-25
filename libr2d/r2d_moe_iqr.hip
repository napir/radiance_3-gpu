/* r2d_moe_iqr.hip -- moe_gemm_q at an IQR computed-trellis weight: the routed experts' gate/up
 * projection on RDNA2, decoded from its codes where they are read.
 *
 *   y[i, :] = a[row(i), :] @ w[e(i)]^T   for every row i of the expert-sorted order,
 *   e(i) the expert whose offset range holds i, row(i) per `a_order`,
 *
 * y bf16 in sorted order (one row per (token, slot)), a dropped slot a row of zeros. The activation
 * is int8 codes with one f32 scale per (row, `a_group` of K) -- rotated ones, the same stream
 * r2d_moe_gemm_q_i8 reads. The weight is not int8: each expert is a
 * kernelcommon/rad_gpu_iqr.h buffer of a *computed trellis* over the int8 grid, its declared dtype
 * string still `i8a8h` because that is what the container writes for both.
 *
 * ================================================================== the arithmetic
 *
 * One weight element's value is its trellis state's, and a state's value is computed, not looked up
 * (libquant's tcq_code=mad):
 *
 *   value(st) = bytesum((st * A + B) & 0x3F3F3F3F) - 126        st L = 16 bits of the column's
 *                                                              codes, its own lowest
 *   w[n][k]   = value(st) * (row_scale[n] * block_factor[k / 128])
 *
 * so the product of one output with one activation row is
 *
 *   for each 128-K block g, ascending:
 *       sub = sum over the block of a[m, k] * value(st)          (int32, exact)
 *       s   = block_factor[g] * a_scale[m, g >> a_shift]         (one f32 multiply)
 *       acc = fmaf((float)sub, s, acc)                           (one f32 rounding a block)
 *   y[m, n] = f32_to_bf16(acc * row_scale[n])
 *
 * which is libr4d's, libhalo's and libr3d's chain for this same form (r4d/r3dh moe_iqr's `s = fb *
 * xs`, `fmaf(dot, s, acc)`, `o * row_scale`) -- the three libraries that already serve this
 * container's experts on other cards. libref has no moe_gemm_q trellis row (`ref_moe_gemm_q`
 * refuses this weight), so `tests/r2d_moe_device_test.cpp` checks this kernel directly on the card
 * against the trellis's own scalar definition.
 *
 * `sub` is exact: |sub| <= 128 * 127 * 127 < 2^23, so the integer v_dot4_i32_i8 accumulates is the
 * one the definition forms, and the lane tree that closes it is order-free. What is NOT free is the
 * order of the three f32 operations above: (sub * cf) * sa, or with one fma, all differ in the last
 * bit. `-ffp-contract=off` (rad_hipify sets it on every unit) keeps the multiply and the fma as
 * written.
 *
 * `a_group` may be 128 or 256: an activation quantised as IQ8R's is (one scale per 256 of K) against
 * a weight scaled per 128, so two weight blocks share one activation scale.
 *
 * ================================================================== the classes and the parts
 *
 * The experts are two tables by parity, expert e at entry e / 2 of class e % 2 (`w`/`w_scale` hold
 * the even experts, `w_odd`/`w_odd_scale` the odd ones), exactly as r2d_moe_i8.hip reads them and as
 * the arch declares them (arch/common/rad_block_moe_q.h's `tables`). A class states its own plane,
 * [N_q, K_q]: `N_odd`/`K_odd` may be narrower and shorter, and a class reads only its own K prefix.
 * `parts` stacks a fused projection's parts in the weight rows and in the output columns: output
 * column pp * (N / parts) + j is weight row pp * (N_q / parts) + j, and a class narrower than the
 * widest one writes zeros after its own fc = N_q / parts columns of each part.
 *
 * ================================================================== the arm
 *
 * r2d_moe_i8.hip's, unchanged: one block serves one segment of one expert's run -- at most MT rows
 * of it, MT a launch-time constant -- against kSlots = 32 output columns, so the weight rows it
 * reads are exactly the columns it writes. Every lane group of eight lanes owns one output column;
 * the group's eight lanes split the block's 128 codes into 16 each, one block closes per step, and
 * the eight partial sums (exact integers) are the block's sub-sum. The segment's activation rows
 * ride along in LDS, so one weight dword serves every row of it. The run map is r2d_moe.h's
 * `moe_tile_of`, one definition for the bf16 and the int8 grouped GEMMs and this one: a zero-length
 * run costs zero tiles, which is what the tail's upper-bound dispatch is built on.
 *
 * What differs is only where a lane's sixteen weight bytes come from. An int8 expert has them at one
 * address in its row; a trellis expert has them at a bit offset of four lane segments of a unit
 * (r2d_iqr_dec.h says which, and why). Each lane therefore reads its four segments of the unit --
 * 32 B bytes, contiguous, so one lane group's eight lanes read the unit as one coalesced stream --
 * and extracts the sixteen states its row owns.
 *
 * ================================================================== the cost of the tiling, named
 *
 * A unit is sixteen weight rows of one 128-K block, and one lane group only needs one of them, so a
 * block of 32 columns reads each unit 16 times (16 KiB of L1 traffic for 1 KiB of DRAM traffic per
 * unit). The decode itself is not repeated -- a lane extracts only its own row's states -- so this
 * is bandwidth, not arithmetic, and the groups that duplicate a unit are reading the same kilobyte
 * at the same time; at a decode step a block's whole working set is 32 KiB and stays in L1.
 *
 * If the card says that matters, the fix is a different arm, not different arithmetic: a wave owning
 * sixteen columns of one tile, each lane four K of them, the unit decoded once per wave and the
 * sixteen accumulator rows closed by a 16-lane DPP reduction (r3dh's `red16`/`dot_run` shape). That
 * costs the run-and-segment structure above and wants its own measurements, so it is not this file.
 *
 * ================================================================== what this refuses, and why
 *
 *   dtype != "i8a8h"                    this row's band; the container's w4nl down projection is a
 *                                       different form and a different row.
 *   a weight word not on r2d_iqr's list RAD_E_DTYPE: the computed trellis at L 16 under one f32
 *                                       scale a row, six code widths. The MTP layer's bf16-scale
 *                                       form, the tcq_rb grid and seven-bit codes are refused here,
 *                                       and refused earlier by the layout hook (r2d_iqr::built), so
 *                                       such a weight is never relayouted for this library.
 *   group != 128                        the block this arm folds.
 *   K % 128, K % a_group, N % 16        a whole unit, a whole activation scale group, a whole 16-row
 *   N % run, N % parts                  tile, a whole trellis run (tail-biting: a run is what the
 *                                       continuation wraps over), a whole part.
 *   n_expert > 512                      every block pays the scan over the experts, so the scan is
 *                                       bounded here rather than at 65536.
 *   gridDim.y > 65535                   output column tiles (ceil(N / 32)), checked before launch;
 *                                       segment tiles ride on gridDim.x (31-bit).
 *   a stacked weight table              only the pointer table the engine builds (stride[0] == 0).
 *   split                               a second kernel's partial sums; the whole K is this block's.
 *   `dot_wide`                          accepted and nothing to do: every output's K chain is its
 *                                       own, ascending, and does not depend on the segment height,
 *                                       so this kernel is already length-invariant.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_i8.h"
#include "r2d_iqr.h"
#include "r2d_iqr_dec.h"
#include "r2d_moe.h"
#include "r2d_plugin.h"

namespace {

using r2d_i8::i8_xor_sum;
using r2d_i8::ld16_i8;
using r2d_i8::ld16_i8_tail;
using r2d_iqr::Form;
using r2d_iqr_dev::ld32;
using r2d_iqr_dev::row_dwords;
using r2d_moe::moe_tile_of;
using r2d_moe::moe_wtab_at;

/* The experts' block, and the arm's geometry: eight lanes share a weight row, eight waves a block,
 * four of the wave's rows a wave -- 32 output columns. */
constexpr int kGRP = 128;
constexpr int kKL = 8;
constexpr int kSegThreads = 8 * kWave;
constexpr int kSlots = (kSegThreads / kWave) * (kWave / kKL);

/* The form a launch is compiled for: the computed trellis at B code bits and L state bits under one
 * f32 scale a row. N, K and the run are arguments -- the run rides in the weight's own word. */
template <uint32_t B_, uint32_t L_>
struct FormT {
    static constexpr uint32_t B = B_, L = L_;
    static constexpr Form form() {
        return Form{ rad_gpu_iqr::kTrellisMad, B_, 0, L_, 0, rad_gpu_iqr::kRowF32, 0 };
    }
};

/* One class's expert tables, as the kernel reads them: the pointer table of codes buffers and the
 * one of scale buffers, and the class's [n, k]. An entry is one expert's r2d_rad_relayout_moe_iqr
 * weight (or scale) buffer, its size fixed by the form. */
struct MoeIqrCls {
    const void* const* w;
    const void* const* s;
    uint32_t n, k;
};

/* ================================================================== one segment of one run
 *
 * `kSlots` output columns of one expert against MT rows of its run. The store is bounded by the run
 * and by N; a row of the segment past the run belongs to another block, and a slot past N to
 * another block's columns.
 */
template <class F, int MT, bool ALIGN16>
__global__ __launch_bounds__(kSegThreads) void moe_iqr_seg_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, int32_t has_as,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y, int32_t T, int32_t N, int32_t n_expert, int32_t top_k,
    int32_t a_sorted, int32_t a_lim, int32_t a_ld, int32_t as_ld, int32_t y_ld, uint32_t parts,
    uint32_t fy, int32_t a_shift, uint32_t run_tiles, MoeIqrCls c0, MoeIqrCls c1) {
    constexpr int kRowWave = kWave / kKL;
    constexpr int kUnits   = kGRP / 16;                 /* 16-code units a group */
    constexpr int kRowW    = kGRP / 4;                  /* dwords of a staged row */
    constexpr Form ff      = F::form();
    constexpr uint32_t UB  = (uint32_t)rad_gpu_iqr::unit_bytes(ff);   /* bytes a 16-row x 128 unit */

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

    const MoeIqrCls c = (e & 1u) ? c1 : c0;
    const uint32_t ix = e >> 1;
    const uint8_t* __restrict__ Wp = (const uint8_t*)moe_wtab_at(c.w, 0, ix);
    const uint8_t* __restrict__ Sp = (const uint8_t*)moe_wtab_at(c.s, 0, ix);
    const uint32_t nkb = c.k / (uint32_t)kGRP;

    __shared__ __align__(16) uint32_t sA[MT][kRowW];

    /* The segment's activation rows, hoisted: the index is read once per segment rather than per K
     * block and per store. -1 is a dropped slot, or a token past the activation -- a row of zeros,
     * which is what libref writes for either. */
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

    /* This column: which part of the output it lands in, which weight row of the expert serves it,
     * and therefore which 16-row tile and which row of it the trellis state is read from. A class
     * narrower than the widest one leaves each part's tail columns at zero. */
    const uint32_t nn  = (uint32_t)(n < N ? n : 0);
    const uint32_t pp  = fy ? nn / fy : 0u;
    const uint32_t jj  = nn - pp * fy;
    const uint32_t fc  = c.n / parts;
    const bool col_live = (n < N) && (pp < parts) && (jj < fc);
    const uint32_t wrow = col_live ? pp * fc + jj : 0u;
    const uint32_t rt = wrow / 16u, rw = wrow % 16u;
    /* The tile a state's continuation comes from: the one above, or the run's last at a run's
     * first (the trellis is tail-biting over `run` rows). */
    const uint32_t rp = (rt % run_tiles == 0u) ? rt + run_tiles - 1u : rt - 1u;
    /* One f32 scale a row, then the 128-K blocks' factors: the row's meets its sum once, at the
     * store, and the block's is folded into every step. */
    const float rsf = col_live ? ((const float*)Sp)[wrow] : 0.0f;
    const float* __restrict__ cf =
        (const float*)(Sp + rad_gpu_iqr::cf_off(ff, c.n, (int64_t)nkb * kGRP));
    /* tcq_code=mad's A and B, two u32 after the codes (and this expert's own, not the layer's). */
    const uint32_t* __restrict__ ab =
        (const uint32_t*)(Wp + rad_gpu_iqr::aux_off(ff, c.n, (int64_t)nkb * kGRP));
    const uint32_t mul = ld32(ab), inc = ld32(ab + 1);

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int32_t kk = (int32_t)c.k;

    for (uint32_t g = 0; g < nkb; ++g) {
        const int k0 = (int)g * kGRP;

        /* The segment's codes: MT rows of the block, a dead row staged as zeros so the products are
         * the +0 libref sums. One row needs no staging -- the wave's four columns read the same 16
         * codes, so the load is a broadcast and the block keeps no barrier. */
        if constexpr (MT > 1) {
            for (int idx = tid; idx < MT * kUnits; idx += kSegThreads) {
                const int r = idx / kUnits;
                const int u = idx % kUnits;
                const int k = k0 + u * 16;
                const int32_t t = s_tok[r];
                uint32_t d[4] = { 0u, 0u, 0u, 0u };
                if (t >= 0 && k < kk) {
                    const int8_t* __restrict__ ap = A + (size_t)t * a_ld + k;
                    if (k + 16 <= kk) ld16_i8<ALIGN16>(ap, d);
                    else              ld16_i8_tail(ap, d, kk - k);
                }
                *(r2d_u32x4*)(&sA[r][u * 4]) = r2d_u32x4{ d[0], d[1], d[2], d[3] };
            }
            __syncthreads();
        }

        int32_t gi[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) gi[m] = 0;

        if (col_live) {
            /* This lane's sixteen weight values of the block: the four segments its sixteen columns
             * are stored in, at its row's bit offset (r2d_iqr_dec.h). */
            uint32_t bw[4] = { 0u, 0u, 0u, 0u };
            const uint8_t* __restrict__ unit = Wp + (size_t)(rt * nkb + g) * UB;
            const uint8_t* __restrict__ up   = Wp + (size_t)(rp * nkb + g) * UB;
            row_dwords<F::B, F::L>(unit, up, 4u * (uint32_t)kl, rw, mul, inc, bw);
            if constexpr (MT == 1) {
                const int k = k0 + kl * 16;
                uint32_t aw[4] = { 0u, 0u, 0u, 0u };
                const int32_t t = s_tok[0];
                if (t >= 0 && k < kk) {
                    const int8_t* __restrict__ ap = A + (size_t)t * a_ld + k;
                    if (k + 16 <= kk) ld16_i8<ALIGN16>(ap, aw);
                    else              ld16_i8_tail(ap, aw, kk - k);
                }
                gi[0] = sdot4_i8x4(aw[0], bw[0], gi[0]);
                gi[0] = sdot4_i8x4(aw[1], bw[1], gi[0]);
                gi[0] = sdot4_i8x4(aw[2], bw[2], gi[0]);
                gi[0] = sdot4_i8x4(aw[3], bw[3], gi[0]);
            } else {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const r2d_u32x4 aw = *(const r2d_u32x4*)(&sA[m][kl * 4]);
                    gi[m] = sdot4_i8x4(aw.x, bw[0], gi[m]);
                    gi[m] = sdot4_i8x4(aw.y, bw[1], gi[m]);
                    gi[m] = sdot4_i8x4(aw.z, bw[2], gi[m]);
                    gi[m] = sdot4_i8x4(aw.w, bw[3], gi[m]);
                }
            }
        }

        /* The block closes: the lane tree's exact sub-sum, the block's factor times the
         * activation's scale at the block's index of its own grid, and one fma a slot. */
        const float fb = cf[g];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int32_t t = s_tok[m];
            const float sa = (has_as && t >= 0) ? AS[(size_t)t * as_ld + ((int)g >> a_shift)] : 1.0f;
            acc[m] = __builtin_fmaf((float)i8_xor_sum<kKL>(gi[m]), fb * sa, acc[m]);
        }
        if constexpr (MT > 1) __syncthreads();
    }

    /* The block's first lane stores: the fold already ran in every lane of the group over the
     * tree's sub-sums, so every one of the eight holds the whole output before the row's scale. A
     * dead row's accumulator is a sum of signed zeros, so the +0 libref writes is written instead of
     * its sign. */
    if (kl == 0 && n < N) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int i = (int)r0 + m;
            if (i >= (int)re) continue;
            Y[(size_t)i * y_ld + n] =
                f32_to_bf16((col_live && s_tok[m] >= 0) ? acc[m] * rsf : 0.0f);
        }
    }
}

/* One expert class's tables: two rank-3 pointer tables (the engine's only spelling of a table of
 * device-layout weights, core/runtime/issue.cpp's weight_table_tensor), `cnt` experts of an
 * [n, k] weight plane and its scale plane. Both dtypes are the form's own word, which is what makes
 * the layout hook's answer at load and this kernel's reading the same thing. */
static int moe_iqr_cls_of(const RadTensor* w, const RadTensor* s, long long cnt, long long n,
                          long long k, uint32_t word, MoeIqrCls* c) {
    if (!w || !s || w->rank != 3 || s->rank != 3) return R2D_NO(RAD_E_SHAPE);
    if (w->dtype != (r2d_iqr::R2D_DT_IQR_W | word) ||
        s->dtype != (r2d_iqr::R2D_DT_IQR_S | word))
        return R2D_NO(RAD_E_DTYPE);
    if (w->stride[0] != 0 || s->stride[0] != 0) return R2D_NO(RAD_E_UNSUPPORTED);
    if (w->shape[0] < cnt || s->shape[0] < cnt) return R2D_NO(RAD_E_SHAPE);
    if (w->shape[1] < n || w->shape[2] < k) return R2D_NO(RAD_E_SHAPE);
    /* the scale buffer's plane is the same [n, K / 128] one r2d_relayout_iqr_moe_iqr sized */
    if (s->shape[1] < n || s->shape[2] < (k / kGRP)) return R2D_NO(RAD_E_SHAPE);
    if (!w->data || !s->data) return R2D_NO(RAD_E_INVAL);
    c->w = (const void* const*)w->data;
    c->s = (const void* const*)s->data;
    c->n = (uint32_t)n;
    c->k = (uint32_t)k;
    return RAD_OK;
}

}  /* namespace */

/* moe_gemm_q's ten-operand schema: [a, a_scale, w, w_scale, sorted_tok, expert_offset, w_odd,
 * w_odd_scale, y, split]. */
extern "C" int r2d_rad_moe_gemm_iqr(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "i8a8h") != 0) return R2D_NO(RAD_E_DTYPE);
    if (r2d_geti_or(a, "group", 0) != kGRP) return R2D_NO(RAD_E_UNSUPPORTED);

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

    if (A->dtype != RAD_I8 || !r2d_is_bf16(Y) || ST->dtype != RAD_I32 || OF->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    if (As && As->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    /* The form rides in the weight's stored dtype (kernelcommon/rad_gpu_iqr.h), and so does the
     * run: the layout hook wrote both, so the kernel reads no form parameter. */
    if (!rad_gpu_iqr::is_weight_dtype(W0->dtype)) return R2D_NO(RAD_E_DTYPE);
    const uint32_t word = W0->dtype & rad_gpu_iqr::kWordMask;
    if (!r2d_iqr::moe_built(word)) return R2D_NO(RAD_E_DTYPE);
    const rad_gpu_iqr::Form fm = rad_gpu_iqr::form(word);
    const long long run = 1ll << fm.lrun;
    const uint32_t run_tiles = 1u << (fm.lrun - 4u);

    const long long N0 = r2d_geti_or(a, "N", 0);
    const long long K0 = r2d_geti_or(a, "K", 0);
    const long long N1 = r2d_geti_or(a, "N_odd", N0);
    const long long K1 = r2d_geti_or(a, "K_odd", K0);
    const long long parts = r2d_geti_or(a, "parts", 1);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 1);
    /* The activation's scale group, the weight's when absent; 128 or 256, a power of two so the
     * grid's index is a shift of the weight block's. */
    const long long ag = r2d_geti_or(a, "a_group", kGRP);
    if (N0 < 1 || K0 < 1 || N1 < 1 || K1 < 1 || parts < 1 || n_expert < 1 || top_k < 1)
        return R2D_NO(RAD_E_SHAPE);
    if (ag != kGRP && ag != 2 * kGRP) return R2D_NO(RAD_E_UNSUPPORTED);
    /* Every block pays moe_tile_of's scan over the experts, and the launch's upper-bound grid is a
     * block an expert (its y axis is sixteen bits wide). */
    if (n_expert > 512) return R2D_NO(RAD_E_UNSUPPORTED);

    const long long N = N0 > N1 ? N0 : N1;
    const long long K = K0 > K1 ? K0 : K1;
    if (N > 0x7fffffffLL || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    for (int q = 0; q < 2; ++q) {
        const long long n = q ? N1 : N0, k = q ? K1 : K0;
        if (k % kGRP || k % ag) return R2D_NO(RAD_E_SHAPE);   /* whole units, whole scale groups */
        if (n % 16)    return R2D_NO(RAD_E_SHAPE);            /* whole 16-row tiles */
        if (n % run)   return R2D_NO(RAD_E_SHAPE);            /* whole tail-biting trellis runs */
        if (n % parts) return R2D_NO(RAD_E_SHAPE);            /* whole parts: a column is a row */
    }
    if (N % parts) return R2D_NO(RAD_E_SHAPE);

    /* The output declares the rows: one per (token, slot), in the scatter's order. */
    long long yrows = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    if (y_ld < N || yrows < 1) return R2D_NO(RAD_E_STRIDE);
    const long long T = yrows;
    if (T > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(ST) < T || r2d_numel(OF) < n_expert + 1) return R2D_NO(RAD_E_SHAPE);

    /* `a_order` is explicit rather than inferred from the row count: an activation with one row per
     * token is the one a row count of T never tells apart from one per (token, slot). */
    int a_sorted = 0;
    const char* ord = r2d_gets(a, "a_order");
    if (ord && *ord) {
        if (!std::strcmp(ord, "sorted"))    a_sorted = 1;
        else if (std::strcmp(ord, "token")) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    if (T % top_k) return R2D_NO(RAD_E_SHAPE);
    const long long AR = a_sorted ? T : T / top_k;
    long long arows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    if (a_ld < K || arows < AR) return R2D_NO(RAD_E_STRIDE);

    const long long nga = (K + ag - 1) / ag;
    const long long as_ld = As ? r2d_scale_pitch(As, nga) : 0;
    if (as_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (As) {
        long long srows = 0;
        const long long p = r2d_rows_pitch(As, nga, &srows);
        if (p < nga || srows < AR) return R2D_NO(RAD_E_STRIDE);
    }

    /* Class q holds experts e with e % 2 == q at entry e / 2, ceil((n_expert - q) / 2) of them. */
    MoeIqrCls cls[2] = { MoeIqrCls{}, MoeIqrCls{} };
    const long long cnt[2] = { (n_expert + 1) / 2, n_expert / 2 };
    const long long Nq[2] = { N0, N1 }, Kq[2] = { K0, K1 };
    const RadTensor* Wt[2] = { W0, W1 };
    const RadTensor* St[2] = { S0, S1 };
    for (int q = 0; q < 2; ++q) {
        if (cnt[q] <= 0) continue;
        const int rc = moe_iqr_cls_of(Wt[q], St[q], cnt[q], Nq[q], Kq[q], word, &cls[q]);
        if (rc < 0) return rc;
    }
    /* Every weight load is a whole 8 bytes at a 256-byte-aligned buffer's own offset; a table entry
     * that is not is not a buffer this layout produced. */
    if (!r2d_aligned(cls[0].w, 8) || (cnt[1] > 0 && !r2d_aligned(cls[1].w, 8)))
        return R2D_NO(RAD_E_STRIDE);

    /* Every load of a full unit is sixteen bytes, so a row base has to be aligned: a pitch that is
     * not a multiple of sixteen elements or a misaligned activation falls back to the byte path. */
    const bool aligned16 = r2d_aligned(r2d_p(A), 16) && ((a_ld % 16) == 0);
    const hipStream_t st = (hipStream_t)stream;

    /* The segment height: the mean run, rounded up to a power of two, on the ladder of heights this
     * unit is compiled for. */
    long long avg = (T + n_expert - 1) / n_expert;
    if (avg < 1) avg = 1;
    int mtk = 1;
    while (mtk < avg && mtk < 16) mtk <<= 1;
    if (mtk > 1 && mtk < 4) mtk = 4;
    if (mtk > 4) mtk = 16;

    const uint32_t fy = (uint32_t)(N / parts);
    const int32_t  a_shift = (ag == 2 * kGRP) ? 1 : 0;
    const uint32_t parts_u = (uint32_t)parts;
    const long long ny = (N + kSlots - 1) / kSlots;
    const long long nx = (T + mtk - 1) / mtk + n_expert + 1;
    if (ny > 65535LL || nx > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)nx, (unsigned)ny);
    const dim3 block((unsigned)kSegThreads);

#define R2D_MOEIQR_ARGS                                                                         \
    (const int8_t*)r2d_p(A), (const float*)(As ? r2d_p(As) : nullptr), (int32_t)(As != nullptr), \
        (const int32_t*)r2d_p(ST), (const int32_t*)r2d_p(OF), (uint16_t*)r2d_wp(Y), (int32_t)T,  \
        (int32_t)N, (int32_t)n_expert, (int32_t)top_k, a_sorted, (int32_t)AR, (int32_t)a_ld,     \
        (int32_t)as_ld, (int32_t)y_ld, parts_u, fy, a_shift, run_tiles, cls[0], cls[1]

#define R2D_MOEIQR_GO(b, l, MTV, ALIGNED)                                                       \
    moe_iqr_seg_kernel<FormT<b, l>, MTV, ALIGNED><<<grid, block, 0, st>>>(R2D_MOEIQR_ARGS)

#define R2D_MOEIQR_MT(b, l, ALIGNED)                                                            \
    do {                                                                                        \
        if (mtk <= 1)       R2D_MOEIQR_GO(b, l, 1, ALIGNED);                                    \
        else if (mtk <= 4)  R2D_MOEIQR_GO(b, l, 4, ALIGNED);                                    \
        else                R2D_MOEIQR_GO(b, l, 16, ALIGNED);                                   \
    } while (0)

    /* One case an instantiated form: a form no kernel here is compiled for is refused by name
     * (r2d_iqr::moe_built asked the same question at selection). */
#define R2D_MOEIQR_CASE(b, l)                                                                   \
    if (fm.bits == (uint32_t)(b) && fm.L == (uint32_t)(l)) {                                    \
        if (aligned16) R2D_MOEIQR_MT(b, l, true);                                               \
        else           R2D_MOEIQR_MT(b, l, false);                                              \
        return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);                 \
    }
    R2D_IQR_MOE_FORMS(R2D_MOEIQR_CASE)
#undef R2D_MOEIQR_CASE
#undef R2D_MOEIQR_MT
#undef R2D_MOEIQR_GO
#undef R2D_MOEIQR_ARGS

    return R2D_NO(RAD_E_DTYPE);
}
