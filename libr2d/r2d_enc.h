/* r2d_enc.h -- the encoding checks libr2d's layout hooks make before rearranging a weight, in the
 * shared vocabulary kernelcommon/rad_gpu_enc.h defines (rad_gpu_enc::role, ::dims, ::row, and the
 * affine form checks). Same three lines libr4d/r4d_enc.h, libhalo/halo_enc.h and libr3d/r3dh_enc.h
 * are, because kernelcommon/rad_iqr_layout.h reaches the checks through the prefix it is built with
 * (RAD_IQR_FN(enc)). */
#pragma once
#include "../kernelcommon/rad_gpu_enc.h"
namespace r2d_enc { using namespace rad_gpu_enc; }
