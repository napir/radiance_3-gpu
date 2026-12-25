/* r2d_iqr.h -- the IQR (narrow int8-grid) weight forms libr2d builds, and nothing else.
 *
 * kernelcommon/rad_gpu_iqr.h is the definition of the family: the form word that rides in a weight's
 * stored dtype, the unit (a 16-row x 128-K tile of one scale block), the lane segments a unit is
 * stored as, and the aux and scale planes that follow it. This header is libr2d's narrowing of that
 * to what this library can compute, plus the two RadParam accessors kernelcommon/rad_iqr_layout.h
 * expects a prefix to provide.
 *
 * ---- one form ----------------------------------------------------------------------------------
 *
 * The computed trellis under one f32 scale a row (libquant `codes=uB tcq=16 tcq_code=mad block=1x*
 * scale=f32`): a state's value is read from no table, it is bytesum((st * A + B) & 0x3F3F3F3F) - 126,
 * and a (row, 128-K block) is scaled by that row's f32 times the block's own f32 factor. That is
 * RAD_GPU_IQR_V4_FORMS' kTrellisMad / kRowF32 band at L 16 (and the one 15), which is the form
 * libr4d, libhalo and libr3d build for the same container, so the same weight decodes to the same
 * bytes here.
 *
 * Why the set is narrowed rather than `built_v4`: r2d_iqr::built() is the question
 * kernelcommon/rad_iqr_layout.h asks before it accepts a weight at all, so a form no row in this
 * library computes is refused when the band is resolved -- by name, with the encoding printed -- and
 * not relayouted into a buffer a kernel then refuses at launch. The forms left out are the same
 * trellis under a bf16 scale a (row, 128) (an IQR-V4 container's MTP layer), the tcq_rb grid
 * (lrb > 0) and seven-bit codes, which no row here decodes.
 *
 * The run (`tcq_rows`, log2 in the word) is NOT part of what is checked: it is a property of the row
 * dimension the layout already fixed, every whole number of 16-row tiles is served by the same
 * kernel, and the four lengths a container in service declares (128, 256, 512, 1024 rows) are all
 * admissible. A run shorter than one tile is not -- a tile's continuation comes from its run's
 * neighbour, so the run has to hold whole tiles -- and is refused here.
 */
#ifndef R2D_IQR_H
#define R2D_IQR_H

#include "r2d_args.h"
#include "../kernelcommon/rad_gpu_iqr.h"

#if defined(__HIPCC__)
#define R2D_IQR_HD __host__ __device__ __forceinline__
#else
#define R2D_IQR_HD inline
#endif

/* The forms libr2d's routed-expert GEMM decodes, as (code bits, state bits). One list: built()
 * gates the layout hook with it and r2d_moe_iqr.hip instantiates its kernels from it, so the two
 * cannot drift. The widths are the tree's for this container form (libr4d's, libhalo's and libr3d's
 * IQR expert rows build the same six), and every run length rides on top of them. */
#define R2D_IQR_MOE_FORMS(X) X(2, 15) X(2, 16) X(3, 16) X(4, 16) X(5, 16) X(6, 16)

namespace r2d_iqr {

using namespace rad_gpu_iqr;

constexpr uint32_t R2D_DT_IQR_W = RAD_GPU_DT_IQR_W;
constexpr uint32_t R2D_DT_IQR_S = RAD_GPU_DT_IQR_S;

/* A computed trellis, one f32 scale a row, at (B, L) on the list above, over whole trellis runs. */
R2D_IQR_HD constexpr bool moe_built(uint32_t w) {
    const Form f = form(w);
    if (f.kind != kTrellisMad || f.scale != kRowF32 || f.lrb != 0 || f.rot != 0) return false;
    if (f.lrun < 4 || f.lrun > 15) return false;
#define R2D_IQR_IS(b, l) (f.bits == (uint32_t)(b) && f.L == (uint32_t)(l)) ||
    return R2D_IQR_MOE_FORMS(R2D_IQR_IS) false;
#undef R2D_IQR_IS
}

/* What the layout hook accepts for this library. One predicate, so a form this library cannot
 * compute is never relayouted. */
R2D_IQR_HD constexpr bool built(uint32_t w) { return moe_built(w); }

}  /* namespace r2d_iqr */

/* kernelcommon/rad_iqr_layout.h reads a hook table's parameters through RAD_IQR_FN(pgeti_or) and
 * RAD_IQR_FN(pgets); these are the same two forwards libr4d's, libhalo's and libr3d's arg headers
 * give theirs (r4d_args.h:77-84), spelled for this prefix. */
static inline long long r2d_pgeti_or(const RadParam* p, int n_p, const char* k, long long dflt) {
    return rad_param_geti(p, n_p, k, dflt);
}

static inline const char* r2d_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

#endif /* R2D_IQR_H */
