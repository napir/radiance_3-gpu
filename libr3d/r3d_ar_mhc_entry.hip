/* r3d_ar_mhc_entry.hip -- libr3d's multi-rank mHC / rmsnorm fused launches (worker H's ledger):
 * ar_mhc_post (3/4 rank, exact and tiered-int8), ar_mhc_post_collapse_rmsnorm (3/4 rank, exact and
 * tiered-int8) and ar_rmsnorm. The shared host implementation lives in
 * kernelcommon/rad_ar_entry.h; this unit includes it with RAD_AR_EXTENDED 1, the setting that
 * emits the mHC collectives, the ar_rmsnorm junction and their init functions. The base AR
 * launchers come from libhalo's halo_ar_entry.hip (RAD_AR_EXTENDED 0, prefix halo), compiled into
 * libr3d directly -- the two export disjoint, prefixed symbols, and rad_ar_entry.h's internals
 * sit in an anonymous namespace.
 *
 * The link/cfg/settings types are the halo family's (HaloArLink / HaloArCfg / HaloAr8Settings),
 * as in libhalo's halo_ar_entry.hip: the wire, the mailbox and the peer-scratch plumbing are the
 * same on gfx11 as on the halo card, and rad_ar_entry.h names them per-plugin by macro. */

#include "r3dh_args.h"
#include "r3dh.h"
#include "../libhalo/halo_ar_shards.h"
#include "../libhalo/halo_ar_links.h"

#define RAD_AR_PFX      r3d
#define RAD_AR_UPFX     R3D
#define RAD_AR_TAG      "r3d"
#define RAD_AR_LINK_T   HaloArLink
#define RAD_AR_AR8SET_T HaloAr8Settings
#define RAD_AR_CFG_T    HaloArCfg
#define RAD_AR_EXTENDED 1

/* rad_ar_entry.h names the AR constants through RAD_AR_SYM (R3D_ prefix here); the halo family's
 * own spellings live in libhalo/halo_ar_shards.h as enums (HALO_AR8_*). The values mirror them
 * exactly -- the header's static_asserts check the ones that matter (MAX_RANKS 8,
 * AR_TWOSHOT_WIDE_MAX_ELEMS 256 Mi). */
#define R3D_MAX_RANKS 8
#define R3D_MAX_PEERS 7
#define R3D_AR8_FORM_LOCKSTEP 0
#define R3D_AR8_FORM_RING 1
#define R3D_AR8_FORM_SPLIT 2
#define R3D_AR8_MIN_ELEMS_DEFAULT 262144
#define R3D_AR8_WEIGHTS_AUTO 0
#define R3D_AR8_WEIGHTS_EVEN 1
#define R3D_AR8_WEIGHTS_SET 2
#define R3D_I8_GROUP_WIDE 256
#define R3D_AR_HANDLE_BYTES 64
#define R3D_AR_TS_MAX_PIECES 16
#define R3D_AR_TWOSHOT_WIDE_MAX_ELEMS 268435456

/* The link-rate helpers rad_ar_entry.h's EXTENDED paths call by this unit's prefix; the halo
 * family's own inline definitions (libhalo/halo_ar_links.h, same signatures over the same
 * HaloArLink) are what they forward to. */
inline double r3d_ar_link_gbs(const HaloArLink& l) { return halo_ar_link_gbs(l); }
inline bool r3d_ar_weights_from_rates(const double* gbs, int ws, int* w) {
    return halo_ar_weights_from_rates(gbs, ws, w);
}

#include "rad_ar_entry.h"