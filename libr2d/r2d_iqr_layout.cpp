/* r2d_iqr_layout.cpp -- libr2d's IQR weight layout / relayout / unrelayout hooks (pure host C++).
 *
 * The implementation is kernelcommon/rad_iqr_layout.h, verbatim: the same file libr4d, libhalo and
 * libr3d compile against, so a weight means the same bytes in every library that reads this family.
 * What this unit adds is the prefix, the form this library builds (r2d_iqr::built, so the hook
 * refuses every form no libr2d row computes, at selection), and the tag its layouts carry.
 *
 * The hooks exported here are the routed experts' (`moe_gemm_q`'s weight and scale tables, operands
 * 2/3 and 6/7 of the op's schema) and the dense pair the same header gives every prefix. Only the
 * former is wired to a row today -- r2d_rows.cpp's r2d_moe_gemm_iqr -- and the layout is what tells
 * an IQR trellis expert apart from a plain int8 one: both declare `dtype: i8a8h`, and
 *
 *   - a plain int8 expert is two planes (codes, scale) with a bf16 scale per (row, 128 of K), which
 *     r2d_moe_gemm_q_i8 reads as stored, and
 *   - this one is five (codes, scale, trellis, trellis.mad, scale.col) with a computed trellis and
 *     one f32 scale a row times one f32 a 128-K block,
 *
 * so `classify` in the shared header answers RAD_E_DTYPE for the first and a form for the second,
 * and the engine's selection (core/plugin/select.cpp's weight_refusal) reports the refusal by name.
 * rad_moe_cb_check (abi/rad_planes.h) cannot make that distinction: it demands exactly two planes
 * and its dtype list has no i8a8h, which is why libref refuses this weight instead of checking a
 * layout of it.
 *
 * RAD_IQR_USE_HSIMD_PAR 0: libr2d has no r4d_hsimd.h, and the scalar trellis transpose here is the
 * documented one (`iqr_trellis_tile`, the same bytes as libr4d's vector form) behind the same
 * host-thread split. Load time is not a tail's cost: an expert is transposed once, when it becomes
 * resident.
 *
 * RAD_IQR_WITH_VOCAB 1 is what publishes the routed-expert hooks at all (the shared header keeps the
 * embed/logits/vocab hooks and RAD_IQR_MOE_HOOKS behind one flag). The vocabulary hooks this also
 * exports are unwired: no libr2d row names them, and the loader only registers what a row names.
 */
#include "r2d_plugin.h"
#include "r2d_enc.h"
#include "r2d_iqr.h"

#define RAD_IQR_PFX              r2d
#define RAD_IQR_UPFX             R2D
#define RAD_IQR_TAG_PFX          "r2d"
#define RAD_IQR_USE_HSIMD_PAR    0
#define RAD_IQR_WITH_VOCAB       1
#define RAD_IQR_HALO_EMBED_CHECK 0

#include "../kernelcommon/rad_iqr_layout.h"
