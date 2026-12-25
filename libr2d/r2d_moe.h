/* r2d_moe.h -- what both grouped GEMMs here read: a weight-table entry, and the expert runs.
 *
 * `moe_wtab_at` resolves one expert's plane of a RAD_OPD_WTAB operand on the device: the table
 * lives in device memory and the mover may rewrite it, so a host read of it would need a sync.
 * `moe_tile_of` maps a block of the launch's upper-bound grid back onto the (expert, rows) run it
 * serves. One definition, because the bf16 experts (r2d_moe_gemm.hip) and the int8 ones
 * (r2d_moe_i8.hip) must agree on which expert owns a row and on how a run is tiled -- the rows of
 * one run are one expert's, and a row written by two blocks or by none is a bug in both.
 */
#ifndef R2D_MOE_H
#define R2D_MOE_H

#include "r2d_args.h"
#include "r2d_common.h"

namespace r2d_moe {

/* An entry of the weight table: `tab` is the pointer array when `stride0` is 0, else the base of a
 * stacked plane (abi/rad_runtime.h's RAD_WTAB). */
__device__ __forceinline__ const void* moe_wtab_at(const void* const* tab, size_t stride0,
                                                   uint32_t e) {
    if (stride0 == 0) return tab[e];
    return (const void*)((const uint8_t*)tab + (size_t)e * stride0);
}

/* The j-th tile of `MT` sorted rows, as (expert, first row, end of the run): the runs are the
 * partition [off[e], off[e+1]) for 0 <= e < n_expert, starting at off[0] (so rows below off[0],
 * which belong to an earlier split/cohort call, are left untouched). Any remaining tail rows
 * [off[n_expert], T) are yielded with *e_out = UINT32_MAX so the kernel zeroes them. A run of `n`
 * rows is ceil(n / MT) tiles. False past the last tile, which is how a block of the upper-bound
 * grid leaves. Read from `off`, so every block pays the scan over the experts -- a few uniform
 * loads, against a tile of K-long products. */
__device__ __forceinline__ bool moe_tile_of(uint32_t j, const int32_t* __restrict__ off,
                                            uint32_t n_expert, uint32_t T, uint32_t MT,
                                            uint32_t* e_out, uint32_t* r0_out, uint32_t* re_out) {
    const int64_t raw0 = (int64_t)off[0];
    uint32_t lo = raw0 < 0 ? 0u : (raw0 > (int64_t)T ? T : (uint32_t)raw0);
    uint32_t acc = 0;
    for (uint32_t e = 0; e < n_expert; ++e) {
        const int64_t raw = (int64_t)off[e + 1];
        const uint32_t hi = raw < (int64_t)lo ? lo : (raw > (int64_t)T ? T : (uint32_t)raw);
        const uint32_t n  = (hi - lo + MT - 1) / MT;
        if (j < acc + n) {
            *e_out  = e;
            *r0_out = lo + (j - acc) * MT;
            *re_out = hi;
            return true;
        }
        acc += n;
        lo = hi;
    }
    if (lo < T) {
        const uint32_t n = (T - lo + MT - 1) / MT;
        if (j < acc + n) {
            *e_out  = UINT32_MAX;
            *r0_out = lo + (j - acc) * MT;
            *re_out = T;
            return true;
        }
    }
    return false;
}

}  /* namespace r2d_moe */

#endif /* R2D_MOE_H */
