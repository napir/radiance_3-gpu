/* cdna_router_sig.hip -- router_sigmoid_topk on Wave64 (NemoChonk's 512-expert sigmoid router).
 *
 * libgeneric's selection, bit for bit: p = 1 / (1 + exp(-logit)), ranked by p + bias with ties to
 * the lower expert index, weights p * route_scale / (sum of the chosen p, in selection order) when
 * norm is set. A wave a row, lane l owning experts l + 64 i; each of the top_k rounds is one wave
 * maximum of a 64-bit key (rank << 32 | ~e) in DPP row shifts and broadcasts, where libgeneric's
 * 32-lane kernel takes two maxima through ds_bpermute every round.
 */
#include <hip/hip_runtime.h>

#include "cdna_args.h"
#include "cdna_common.h"
#include "cdna_launch.h"
#include "cdna_plugin.h"
#include "cdna_router_sel.h"

#include <cmath>
#include <cstdint>

namespace {

__global__ void __launch_bounds__(256)
router_sigmoid_w64_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                          int* __restrict__ ids, float* __restrict__ weights, long long lp,
                          long long bp, long long ip, long long wp, int m, int ne, int k, int norm,
                          float factor)
{
    const int lane = (int)threadIdx.x & 63;
    const int r = (int)blockIdx.x * 4 + (int)threadIdx.x / 64;
    if (r >= m) return;
    cdna_rsel::sig_select_row(logits, bias, ids, weights, lp, bp, ip, wp, r, ne, k, norm, factor, lane);
}

}  // namespace

extern "C" int cdna_rad_router_sigmoid_topk(const RadArgs* a, RadStream stream)
{
    if (!a || a->n_t < 4) return CDNA_NO(RAD_E_INVAL);
    const RadTensor &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const long long ne = cdna_geti_or(a, "n_expert", 0), k = cdna_geti_or(a, "top_k", 0);
    const float factor = (float)cdna_getf_or(a, "route_scale", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 || w.dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || lg.rank != 2 || lg.shape[0] < 1 ||
        lg.shape[0] > 65535 * 4 || lg.shape[1] != ne || bias.rank != 1 || bias.shape[0] != ne ||
        ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] ||
        ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 || ids.stride[1] != 1 ||
        w.stride[1] != 1 || lg.stride[0] < ne || ids.stride[0] < k || w.stride[0] < k ||
        bias.stride[0] < 1)
        return CDNA_NO(RAD_E_SHAPE);
    const int norm = (int)(cdna_geti_or(a, "norm", 0) != 0);
    const int m = (int)lg.shape[0];
    CDNA_KLAUNCH(CDNA_KNAME(router_sigmoid_w64_kernel), dim3((unsigned)((m + 3) / 4)), dim3(256),
                 (hipStream_t)(uintptr_t)stream, (const float*)lg.data, (const float*)bias.data,
                 (int*)ids.data, (float*)w.data, (long long)lg.stride[0], (long long)bias.stride[0],
                 (long long)ids.stride[0], (long long)w.stride[0], m, (int)ne, (int)k, norm, factor);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
