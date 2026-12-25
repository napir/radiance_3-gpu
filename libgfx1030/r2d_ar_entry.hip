/* Derived from libr4d/r4d_ar_entry.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
/* The all-reduce shims, and the init/fini they need.
 *
 * init/fini exist in the ABI for this (spec §2.1): libr2d's all-reduces handshake through peer
 * signal buffers and a scratch region that must be allocated on every rank, published to every
 * other rank and made peer-accessible before the first launch. That allocates, synchronises and
 * needs every rank, so it cannot run on the step path.
 *
 * No IPC handles: radiance runs one process with a thread per rank sharing an address space
 * (spec §1). Once hipDeviceEnablePeerAccess has run, a device pointer from rank 0's card is valid
 * on rank 1's card (unified virtual addressing), so the exchange is a pointer written to a shared
 * array plus a barrier (`r2d_ar_ipc_enable_peer`). This avoids handle marshalling and
 * hipIpcOpenMemHandle, which maps a second VA range for the same pages and must be closed in order
 * at shutdown.
 *
 * The barrier assumes every rank runs the same declare: rad_arch_declare runs once per rank with
 * the same plugin and model, so the Nth all-reduce instance is the Nth on every rank and the
 * rendezvous is keyed on arrival order alone. A rank declaring a different graph fails at startup
 * with a 60-second timeout and a named error.
 */

#include "r2d_args.h"
#include "r2d.h"
#include "r2d_ar_shards.h"
#include "r2d_ar_links.h"
#include "r2d_ar_wide.h"
#include "r2d_chain.h"

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <vector>
#include <chrono>

static_assert(R2D_AR_TWOSHOT_WIDE_MAX_ELEMS == 268435456,
              "r2d_rows.cpp restates this bound; libr2d changed it");
static_assert(R2D_MAX_RANKS == 8, "the 8-rank entry point names exactly seven peers");

/* ------------------------------------------------------------------ throw conversion
 *
 * The all-reduce entry points throw; the ABI returns error codes, so every call is wrapped. The
 * shim pre-checks everything the entry points throw about, so an escaping throw is a library or
 * device fault: it becomes RAD_E_DEVICE and is printed once. */
static int r2d_caught(const char* who, const char* what) {
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "[r2d] %s threw: %s\n", who, what ? what : "(null)");
    }
    return RAD_E_DEVICE;
}

#define R2D_TRY(who, ...)                                                       \
    do {                                                                        \
        try { __VA_ARGS__; }                                                    \
        catch (const std::exception& e_) { return r2d_caught(who, e_.what()); } \
        catch (...) { return r2d_caught(who, "unknown exception"); }            \
    } while (0)

/* ------------------------------------------------------------------ the rendezvous */

namespace {

struct Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int  arrived = 0;
    int  epoch   = 0;
    long scratch[R2D_MAX_RANKS] = { 0 };
    long scratch_coarse[R2D_MAX_RANKS] = { 0 };
    long scratch_host[R2D_MAX_RANKS] = { 0 };
    long flags  [R2D_MAX_RANKS] = { 0 };
    long flags_host[R2D_MAX_RANKS] = { 0 };
    long seq    [R2D_MAX_RANKS] = { 0 };
    int  dev    [R2D_MAX_RANKS] = { 0 };
    /* Each rank's card's link, which the eight-rank two-shot's weights are derived from. */
    R2dArLink ar8_link[R2D_MAX_RANKS];
    int  failed = 0;
};

Rendezvous g_rv;

/* Sense-reversing barrier on a monotone epoch, so a rank that wakes and re-enters for the next
 * instance cannot be counted twice. The timeout is not recovery; it turns a startup deadlock into
 * a named error instead of a silent hang. */
int rv_barrier(int world) {
    std::unique_lock<std::mutex> lk(g_rv.m);
    const int e = g_rv.epoch;
    if (++g_rv.arrived == world) {
        g_rv.arrived = 0;
        g_rv.epoch++;
        g_rv.cv.notify_all();
        return RAD_OK;
    }
    const bool ok = g_rv.cv.wait_for(lk, std::chrono::seconds(60),
                                     [&] { return g_rv.epoch != e; });
    return ok ? RAD_OK : RAD_E_STATE;
}

/* One resolved instance's view of the world: its own buffers and its peers', the latter in
 * ascending global rank with this rank removed (the order libr2d's wide entry points take). */
struct ArInst {
    int  rank = 0, world = 0;
    long my_scratch = 0, my_scratch_coarse = 0, my_flags = 0, my_seq = 0, locpack = 0;
    long my_scratch_host = 0, my_flags_host = 0, my_seq_host = 0;
    long peer_scratch[R2D_MAX_PEERS] = { 0 };
    long peer_scratch_coarse[R2D_MAX_PEERS] = { 0 };
    long peer_scratch_host[R2D_MAX_PEERS] = { 0 };
    long peer_flags  [R2D_MAX_PEERS] = { 0 };
    long peer_flags_host[R2D_MAX_PEERS] = { 0 };
    long slot_bytes = 0;      /* per-slot capacity, 16-byte aligned                  */
    long slot16     = 0;      /* the same in 16-byte words                           */
    long host_slot_bytes = 0; /* hybrid 4-rank decode host-mailbox slot capacity     */
    long host_slot16 = 0;
    int  owns_host_mb = 0;
    int  shared_host_mb = 0;
    int  owns_flags = 0;
    int  shared_host_flags = 0;
    long max_numel  = 0;      /* the declared bound the sizing was computed from     */
    int  esize      = 2;
    int  dtype      = 0;      /* libr2d code: 0 bf16, 1 fp16, 2 fp32                 */
    int  max_blocks = 0;      /* what the flag array was sized for; a hard bound      */
    /* Block count a launch may use: a tuning, unlike the max_blocks capacity. Each block drives its
     * own flag handshake, so more blocks help only until the link saturates, then add round trips
     * (at a 2048-token chunk the capacity allows 936 blocks; 24 is used). */
    int  nb_cap     = 0;
    /* Exchange buffers: 0 in each rank's VRAM, written by peers over P2P; 1 in pinned host memory
     * each card reaches over its own link (see build). */
    int  host       = 0;
    long gate_ctr   = 0;      /* the blocks that have seen their peer's bytes land (r2d_ar_seq.h) */
    /* The eight-rank two-shot's per-rank shard weights (r2d_ar_shards.h), fixed at build so the
     * scratch was sized for them and a recorded launch keeps its table. */
    int  shard_weighted = 0;
    int  shard_w[R2D_MAX_RANKS] = { 0 };
    /* Its piece count, 0 for the size rule (r2d_ar8_auto_pieces); a launch's `pieces` parameter
     * overrides it. */
    int  pieces = 0;
    /* Messages under these sizes (elements) run even and in one piece, whatever is configured. */
    long long weights_min = R2D_AR8_MIN_ELEMS_DEFAULT;
    long long pieces_min  = R2D_AR8_MIN_ELEMS_DEFAULT;
};

/* A parameter that may be declared as a range: init gets one band's frozen geometry, and buffers
 * are sized for the band's upper bound. */
long long pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

long align16(long v) { return (v + 15) & ~15L; }

/* The eight-rank two-shot's settings for the next build: the engine's defaults unless
 * r2d_ar8_test_settings set others. */
std::mutex     g_ar8_m;
R2dAr8Settings g_ar8;

R2dAr8Settings ar8_settings() {
    std::lock_guard<std::mutex> lk(g_ar8_m);
    return g_ar8;
}

/* This rank's card's slowest PCIe hop, from sysfs by the runtime's bus id. */
bool ar8_own_link(R2dArLink* l) {
    int dev = 0;
    char bus[64] = { 0 };
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetPCIBusId(bus, (int)sizeof bus, dev) != hipSuccess)
        return false;
    unsigned dom = 0, b = 0, d = 0, f = 0;
    if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) return false;
    char bdf[32];
    std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.%x", dom, b, d, f);
    return r2d_ar_link_bottleneck("", bdf, l);
}

/* The eight-rank two-shot's choice for one message, a function of its size and the instance
 * alone: a recorded launch keeps the table and piece count it was recorded with, and replays of
 * the same size agree with it. */
const int* ar8_weights_for(const ArInst* in, long numel) {
    return in->shard_weighted && numel >= in->weights_min ? in->shard_w : nullptr;
}
long long ar8_pieces_for(const ArInst* in, long numel, long long asked) {
    if (numel < in->pieces_min) return 1;
    if (asked > 0) return asked;
    return in->world == 4 ? r2d_ar4_auto_pieces(numel) : r2d_ar8_auto_pieces(numel);
}

/* The eight-rank two-shot's settings, fixed before anything is sized: each rank publishes its own
 * card's link, and after one barrier every rank derives the same weights from the same eight
 * entries. */
int ar8_settle(ArInst* in, int rank, int world) {
    static std::once_flag said_links[2], said_unknown[2], said_set[2];
    const int wi = (world == 4) ? 0 : 1;
    const R2dAr8Settings set = ar8_settings();
    R2dArLink own;
    if (set.weights == R2D_AR8_WEIGHTS_AUTO && !ar8_own_link(&own)) own = R2dArLink();
    {
        std::lock_guard<std::mutex> lk(g_rv.m);
        g_rv.ar8_link[rank] = own;
    }
    const int rc = rv_barrier(world);
    if (rc != RAD_OK) return rc;

    const R2dArLink* all = g_rv.ar8_link;
    in->pieces = set.pieces;
    in->weights_min = set.weights_min;
    in->pieces_min = set.pieces_min;

    int w[R2D_MAX_RANKS] = { 0 };
    if (set.weights == R2D_AR8_WEIGHTS_SET) {
        std::memcpy(w, set.w, sizeof(set.w));
        std::call_once(said_set[wi], [world, &w] {
            std::string ws;
            for (int r = 0; r < world; ++r) ws += (r ? "," : "") + std::to_string(w[r]);
            std::fprintf(stderr, "[r2d] %d-rank two-shot shards weighted %s "
                         "(r2d_ar8_test_settings)\n", world, ws.c_str());
        });
    } else if (set.weights == R2D_AR8_WEIGHTS_AUTO) {
        double gbs[R2D_MAX_RANKS] = { 0 };
        for (int r = 0; r < world; ++r) gbs[r] = r2d_ar_link_gbs(all[r]);
        const bool ok_w = (world == 4) ? r2d_ar_weights_duplex(gbs, world, w)
                                       : r2d_ar_weights_from_rates(gbs, world, w);
        if (!ok_w) {
            std::call_once(said_unknown[wi], [all, world] {
                std::string who;
                for (int r = 0; r < world; ++r)
                    if (r2d_ar_link_gbs(all[r]) <= 0.0) who += " " + std::to_string(r);
                std::fprintf(stderr, "[r2d] %d-rank two-shot: no PCIe link speed in sysfs for "
                             "rank%s; shards stay even\n", world, who.c_str());
            });
            return RAD_OK;
        }
        std::call_once(said_links[wi], [all, world, &w] {
            std::string l;
            for (int r = 0; r < world; ++r) {
                char one[96];
                std::snprintf(one, sizeof one, "%s r%d %.1f GT/s x%d %.1f GB/s w%d",
                              r ? "," : "", r, all[r].gts, all[r].width,
                              r2d_ar_link_gbs(all[r]), w[r]);
                l += one;
            }
            std::fprintf(stderr, "[r2d] %d-rank two-shot shard weights from the slowest PCIe "
                         "hop of each card:%s\n", world, l.c_str());
        });
        bool same = true;
        for (int r = 1; r < world; ++r) same = same && w[r] == w[0];
        if (same) return RAD_OK;   /* equal links: the even split, on the unweighted path */
    } else {
        return RAD_OK;
    }
    in->shard_weighted = 1;
    std::memcpy(in->shard_w, w, sizeof(in->shard_w));
    return RAD_OK;
}

/* Sequence counter allocation in words: 2 * nbw (r2d_ar_seq.h), then r2d_ar_link_landed's block
 * counter, padded to a cache line. */
long kSeqWords(long nbw) { return 2L * nbw + 32; }

/* Build the world. `max_numel` is the largest message any launch on this instance carries.
 *
 * One sizing rule for the whole family: a slot holds a full message. The one-shots need exactly
 * that; the two-shot's two regions (2 * message / world_size) and the tiered-int8 wire's two
 * images (2 * ceil(shard/32) * 38 bytes) are smaller. RadInitFn is not told which row resolved,
 * so sizing for the maximum avoids reconstructing which kernel this instance serves. The one
 * exception is a weighted eight-rank two-shot whose largest weight is over half the sum: its two
 * regions of the longest shard outgrow a message, and the slot grows to hold them.
 *
 * Cost: at a 4096-token chunk on a 5120-wide residual, 40 MiB a slot and 80 MiB for the pair. One
 * set serves every op with the same (rank, world, dtype, bound); see the cache below. */
int build(ArInst* in, int rank, int world, long long max_numel, int dtype_code, int host) {
    if (world < 2 || world > R2D_MAX_RANKS) return RAD_E_SHAPE;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    if (max_numel <= 0) return RAD_E_INVAL;

    in->rank = rank;
    in->world = world;
    in->host = host;
    in->dtype = dtype_code;
    in->esize = r2d_ar_esize(dtype_code);
    in->max_numel = (long)max_numel;
    in->slot_bytes = align16((long)max_numel * in->esize);
    in->slot16 = in->slot_bytes / 16;
    if (world == 4 || world == 8) {
        const int rc8 = ar8_settle(in, rank, world);
        if (rc8 != RAD_OK) return rc8;
    }
    if (in->shard_weighted) {
        const long need16 =
            2 * r2d_ar_shard_max_bound((long)max_numel * in->esize / 16, world, in->shard_w);
        /* Sized only if some message this instance carries is weighted. */
        if (max_numel >= in->weights_min && need16 > in->slot16) {
            in->slot16 = need16;
            in->slot_bytes = need16 * 16;
        }
    }

    int maxb = 0, nb_design = 0, max_peers = 0;
    if (world == 2) {
        maxb = r2d_ar_max_blocks();
    } else {
        r2d_ar_wide_dims(&maxb, &nb_design, &max_peers);
        if (world - 1 > max_peers) return RAD_E_SHAPE;
    }
    if (maxb <= 0) return RAD_E_DEVICE;
    in->max_blocks = maxb;
    /* R2D_AR_MAX_BLOCKS: a ceiling on every collective's block count, for two engines sharing one
     * set of cards. Each block of a collective spins until its twin on the peer card has pushed, and
     * a prefill-sized ar_rmsnorm_quant_fp8 launches up to 256 blocks of 16 waves, twice what an
     * R9700 holds. One engine survives that (both cards dispatch blocks in the same order, so the
     * lowest unfinished block is resident on both); two engines do not: one engine's spinning blocks
     * fill a card while their twins wait behind the other engine's kernel on the peer card, which
     * waits for a slot on the full card. Not capped: the hyper-connection gathers of the MoE paths
     * (r2d_ar_gather_hc_write without its inverse scratch, r2d_ar_hc_write_wht6), whose LDS table
     * needs a minimum block count, which may exceed the ceiling (dense models do not use them).
     * Two TP2 engines on two R9700s (Qwen3.8-27B and Gemma 3 27B) hung within a minute of
     * concurrent prefill; MES then failed to evict the queues and the failed reset froze the
     * host. Capped in both engines so that their spinners together cannot
     * fill a card, the cycle cannot close. The flag and counter arrays keep their full size (maxb);
     * only the launch counts shrink, and each element's sum is the same. Unset, nothing changes. */
    if (const char* e = std::getenv("R2D_AR_MAX_BLOCKS")) {
        const int cap = std::atoi(e);
        if (cap > 0 && cap < in->max_blocks) in->max_blocks = cap;
    }
    /* Launch ceilings: 24 at two ranks, the library's design count at width. The compressed
     * 2-rank wire uses up to 48, set at its own call site: it moves three eighths of the bytes, so
     * it needs more blocks to saturate the link. */
    in->nb_cap = (world == 2) ? 24 : (nb_design > 0 ? nb_design : maxb);
    if (in->nb_cap > in->max_blocks) in->nb_cap = in->max_blocks;

    /* Slots: one per (parity, source rank) at width; two at world 2, where there is one remote
     * writer. Flags: one word per (block, source rank) at width, one per block at world 2.
     * Sequence counters: a handshake and a parity word per block of capacity (r2d_ar_seq.h),
     * device-resident so a captured graph replays. */
    const int  nslots     = (world == 2) ? 2 : 2 * world;
    const long flag_words = (long)maxb * ((world == 2) ? 1 : world);

    char handle[R2D_AR_HANDLE_BYTES];
    int  hlen = 0;
    long sc = 0, sc_c = 0, fl = 0, sq = 0, lp = 0;
    long sc_h = 0, fl_h = 0, sq_h = 0;
    int  dev = 0;

    /* Fine-grained: the peer writes the scratch and this rank reads it bypassing L2, so a
     * coarse-grained allocation could leave the peer's bytes in a cache this rank never
     * invalidates, and the launches run without an acquire fence. r2d_ar_ipc_alloc throws when it
     * cannot allocate fine-grained memory; there is no coarse fallback.
     *
     * Without peer access the scratch and flags move to pinned host memory and nothing else
     * changes: kernels touch other ranks only through those two, so no card addresses another's
     * VRAM. A message then crosses two links instead of one; only rows requiring device.p2p == 0
     * take this path (r2d_rows.cpp). Sequence counters stay in VRAM, since only their own rank
     * reads them, and coarse-grained: only this rank's kernels touch them, with device- and
     * agent-scope atomics, which then complete in L2 rather than past it -- the first returning
     * atomic of every launch (r2d_ar_seq_take) is on the push's path. */
    R2D_TRY("ar_ipc_alloc",
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        if (host) {
            sc = r2d_ar_host_alloc((long)nslots * in->slot_bytes);
            if (world == 4) {
                in->shared_host_flags = 1;
                if (rank == 0) {
                    fl = r2d_ar_host_alloc((flag_words * 16L + 2L * maxb) * 4);
                    in->owns_flags = 1;
                }
                in->host_slot_bytes = std::min(in->slot_bytes, 4194304L);
                in->host_slot16 = in->host_slot_bytes / 16;
                in->shared_host_mb = 1;
                if (rank == 0) {
                    sc_h = r2d_ar_host_alloc((long)nslots * in->host_slot_bytes);
                    fl_h = r2d_ar_host_alloc((flag_words * 16L + 2L * maxb) * 4);
                    in->owns_host_mb = 1;
                }
                sq_h = r2d_ar_ipc_alloc(kSeqWords(maxb) * 4, 0, handle, &hlen);
            } else {
                fl = r2d_ar_host_alloc((flag_words + 2L * maxb) * 4);
            }
        } else {
            sc = r2d_ar_ipc_alloc((long)nslots * in->slot_bytes, 1, handle, &hlen);
            if (world == 4 && in->slot_bytes >= 131072) {
                sc_c = r2d_ar_ipc_alloc((long)nslots * in->slot_bytes, 0, handle, &hlen);
            }
            fl = r2d_ar_ipc_alloc((flag_words + 2L * maxb) * 4, 1, handle, &hlen);
            if (world == 4) {
                in->host_slot_bytes = std::min(in->slot_bytes, 524288L);
                in->host_slot16 = in->host_slot_bytes / 16;
                in->shared_host_mb = 1;
                if (rank == 0) {
                    sc_h = r2d_ar_host_alloc((long)nslots * in->host_slot_bytes);
                    fl_h = r2d_ar_host_alloc((flag_words * 16L + 2L * maxb) * 4);
                    in->owns_host_mb = 1;
                }
                sq_h = r2d_ar_ipc_alloc(kSeqWords(maxb) * 4, 0, handle, &hlen);
            }
        }
        sq = r2d_ar_ipc_alloc(kSeqWords(maxb) * 4, 0, handle, &hlen));

    /* This rank's own packed copy, for the rotated 6-bit wire only: the reduce must fold exactly
     * the bytes it sent. The 6-bit payload is 3/8 of the bf16 message and the scales 1/64, so half
     * the message plus a thirty-second plus a page is ample. */
    if (in->dtype != 2) {
        R2D_TRY("ar_ipc_alloc(locpack)",
            lp = r2d_ar_ipc_alloc(in->slot_bytes / 2 + in->slot_bytes / 32 + 4096, 0,
                                  handle, &hlen));
    }

    in->my_scratch = sc;
    in->my_scratch_coarse = sc_c;
    in->my_scratch_host = sc_h;
    in->my_flags   = fl;
    in->my_flags_host = fl_h;
    in->my_seq     = sq;
    in->my_seq_host = sq_h;
    in->locpack    = lp;
    in->gate_ctr   = sq + 2L * maxb * 4;   /* the word after the sequence counters (r2d_ar_seq.h) */

    {
        std::lock_guard<std::mutex> lk(g_rv.m);
        g_rv.scratch[rank] = sc;
        g_rv.scratch_coarse[rank] = sc_c;
        g_rv.scratch_host[rank] = sc_h;
        g_rv.flags[rank]   = fl;
        g_rv.flags_host[rank] = fl_h;
        g_rv.seq[rank]     = sq;
        g_rv.dev[rank]     = dev;
    }
    int rc = rv_barrier(world);
    if (rc != RAD_OK) return rc;

    /* Peer access is per context, so each rank enables its own, after the publish barrier where
     * peer device ordinals are known. A host can expose more HIP devices than ranks (e.g. an
     * integrated GPU), so the ordinal comes from the peer rather than the rank. A peer on this
     * rank's own card needs none (the runtime refuses to enable it): r2d_selftest runs eight ranks
     * on one card that way, each on its own stream. */
    if (in->shared_host_flags) {
        if (!g_rv.flags[0]) return RAD_E_STATE;
        in->my_flags = g_rv.flags[0];
    }
    if (in->shared_host_mb) {
        in->my_scratch_host = g_rv.scratch_host[0];
        in->my_flags_host   = g_rv.flags_host[0];
        for (int p = 0; p < world - 1; ++p) {
            in->peer_scratch_host[p] = g_rv.scratch_host[0];
            in->peer_flags_host[p]   = g_rv.flags_host[0];
        }
    }
    int j = 0;
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        if (!g_rv.scratch[r] || (!in->shared_host_flags && !g_rv.flags[r])) return RAD_E_STATE;
        in->peer_scratch[j] = g_rv.scratch[r];
        in->peer_scratch_coarse[j] = g_rv.scratch_coarse[r];
        if (!in->shared_host_mb) {
            in->peer_scratch_host[j] = g_rv.scratch_host[r];
            in->peer_flags_host[j] = g_rv.flags_host[r];
        }
        in->peer_flags[j]   = in->shared_host_flags ? g_rv.flags[0] : g_rv.flags[r];
        ++j;
        if (!host && g_rv.dev[r] != dev)
            R2D_TRY("ar_ipc_enable_peer", r2d_ar_ipc_enable_peer((long)g_rv.dev[r]));
    }

    /* Second barrier: no rank may launch until every rank has enabled peer access, or the first
     * message would be pushed into a mapping the receiver has not opened. */
    return rv_barrier(world);
}

/* ------------------------------------------------------------------ one world, shared
 *
 * One instance per (rank, world, dtype, message bound), not per op. The core calls init per
 * resolved instance, and a 64-layer tensor-parallel model declares 128 identical all-reduces.
 * Scratch is sized by the largest message (at a 2048-token chunk on a 5120-wide residual, ~53 MiB
 * per instance), so per-op instances would cost 6.7 GiB a card. It comes from hipMalloc, outside
 * the VRAM budget, so over-allocation shows up as the KV cache or a prefill chunk failing to fit.
 *
 * Sharing is safe. Slots are double-buffered by the parity of the launch on this instance, and a
 * rank's all-reduces run on one stream in declared order, so all-reduce k+2 (the next user of k's
 * slot) cannot launch until k+1 completed, which needed the peer's k+1 flag, set only after the
 * peer's k kernel finished reading that slot. This needs the launch's parity, not a block's: ops
 * sharing an instance use different block counts (r2d_ar_seq.h).
 *
 * The rendezvous stays symmetric because every rank declares the same graph in the same order:
 * the Nth all-reduce misses the cache on every rank or on none. */
struct CacheKey {
    int       rank, world, dtype;
    long long numel;
    int       host;
    bool operator==(const CacheKey& o) const {
        return rank == o.rank && world == o.world && dtype == o.dtype && numel == o.numel &&
               host == o.host;
    }
};

struct CacheSlot {
    CacheKey key;
    ArInst*  in   = nullptr;
    int      refs = 0;
};

std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire(const CacheKey& k, ArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache)
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
    }
    /* Built outside the lock: build() rendezvouses with the other ranks, and holding the mutex
     * across that barrier would deadlock with the peer's lookup. Keys include the rank and each
     * rank has one declare thread, so no two builders race for one key. */
    ArInst* in = new (std::nothrow) ArInst();
    if (!in) return RAD_E_NOMEM;
    int rc = build(in, k.rank, k.world, k.numel, k.dtype, k.host);
    if (rc != RAD_OK) { delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void release(ArInst* in) {
    if (!in) return;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (g_cache[i].in != in) continue;
            if (--g_cache[i].refs > 0) return;
            g_cache.erase(g_cache.begin() + (long)i);
            break;
        }
    }
    /* Free only this rank's own allocations; peer pointers belong to the peer. */
    if (in->host) {
        r2d_ar_host_free(in->my_scratch);
        if (!in->shared_host_flags || in->owns_flags) r2d_ar_host_free(in->my_flags);
        if (in->owns_host_mb && in->my_scratch_host) r2d_ar_host_free(in->my_scratch_host);
        if (in->owns_host_mb && in->my_flags_host) r2d_ar_host_free(in->my_flags_host);
        if (in->my_seq_host) r2d_ar_ipc_free(in->my_seq_host);
    } else {
        r2d_ar_ipc_free(in->my_scratch);
        r2d_ar_ipc_free(in->my_scratch_coarse);
        r2d_ar_ipc_free(in->my_flags);
        if (in->owns_host_mb && in->my_scratch_host) r2d_ar_host_free(in->my_scratch_host);
        if (in->owns_host_mb && in->my_flags_host) r2d_ar_host_free(in->my_flags_host);
        if (in->my_seq_host) r2d_ar_ipc_free(in->my_seq_host);
    }
    r2d_ar_ipc_free(in->my_seq);
    r2d_ar_ipc_free(in->locpack);
    delete in;
}

}  /* namespace */

/* ------------------------------------------------------------------ init / fini */

static int ar_init(const RadParam* p, int n_p, int rank, int world, int host, void** out,
                   bool need_coarse = false) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    /* world_size is both an ABI argument and a declared parameter. The parameter is what the
     * constraint matched; the argument is what the engine runs. A mismatch means the graph and the
     * process describe different deployments, so refuse here instead of at the first handshake. */
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;

    const int dt = r2d_ar_dtype_code(r2d_pgets(p, n_p, "dtype"));
    if (dt < 0) return RAD_E_DTYPE;

    long long numel = pgeti_hi(p, n_p, "numel", 0);
    if (numel <= 0) return RAD_E_INVAL;
    if (need_coarse && !host && world == 4) {
        const long long es = r2d_ar_esize(dt);
        const long long min_n = (131072LL + es - 1) / es;
        if (numel < min_n) numel = min_n;
    }

    ArInst* in = nullptr;
    int rc = acquire(CacheKey{ rank, world, dt, numel, host }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

extern "C" void r2d_ar8_test_settings(const R2dAr8Settings* s) {
    std::lock_guard<std::mutex> lk(g_ar8_m);
    g_ar8 = s ? *s : R2dAr8Settings();
}

extern "C" int r2d_rad_ar_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init(p, n_p, rank, world, 0, out);
}
extern "C" int r2d_rad_ar_coarse_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init(p, n_p, rank, world, 0, out, true);
}
extern "C" int r2d_rad_ar_host_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init(p, n_p, rank, world, 1, out);
}

/* The fused all-reduce + norm declares `M` (range) and `n` instead of `numel`; the bound is
 * M * n, over the same world and buffers. */
static int ar_mn_acquire(const RadParam* p, int n_p, int rank, int world, int host,
                         void** out) {
    const long long M = pgeti_hi(p, n_p, "M", 0);
    const long long K = pgeti_hi(p, n_p, "n", 0);
    if (M <= 0 || K <= 0) return RAD_E_INVAL;

    ArInst* in = nullptr;
    int rc = acquire(CacheKey{ rank, world, 0 /* bf16 */, M * K, host }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

static int ar_ln_init(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 2) return RAD_E_SHAPE;   /* the handshake is one peer flag per block */

    return ar_mn_acquire(p, n_p, rank, world, host, out);
}

extern "C" int r2d_rad_ar_ln_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_ln_init(p, n_p, rank, world, 0, out);
}
extern "C" int r2d_rad_ar_ln_host_init(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_ln_init(p, n_p, rank, world, 1, out);
}

/* The four-rank ar_hc_write, ar_gather_hc_write and ar_rmsnorm_quant_i8 (the norm declares no
 * `wire`). The key is {rank, 4, bf16, M_hi * n}, shared with a standalone all_reduce band only where
 * the bounds agree. Either way is safe on one stream: every wide kernel advances the instance's seq
 * counters once per all-reduce and writes only its (parity, source) slot (r2d_ar_wide.h), so ops on
 * one instance interleave in any order all ranks share. Exact wire only; `wire` 6 is refused. */
static int ar_hc_wide_init(const RadParam* p, int n_p, int rank, int world, int host,
                           void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 4) return RAD_E_SHAPE;   /* the peer bundle is compiled for four */
    if (pgeti_hi(p, n_p, "wire", 0) != 0) return RAD_E_UNSUPPORTED;

    return ar_mn_acquire(p, n_p, rank, world, host, out);
}

extern "C" int r2d_rad_ar_hc_wide_init(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 0, out);
}
extern "C" int r2d_rad_ar_hc_wide_host_init(const RadParam* p, int n_p, int rank, int world,
                                            void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 1, out);
}

/* The four-rank mHC collectives (`ar_mhc_post` and `ar_mhc_post_collapse_rmsnorm`): accept wire 0
 * (exact, device or host) and wire 6 (ti8, device P2P only with n >= 128 and n % 32 == 0). Shares
 * the ArInst cache key with r2d_rad_ar_hc_wide_init and r2d_rad_ar_init, freeing via
 * r2d_rad_ar_fini. */
static int ar_mhc_wide_init(const RadParam* p, int n_p, int rank, int world, int host,
                            void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 3 && world != 4) return RAD_E_SHAPE;
    const long long wire = pgeti_hi(p, n_p, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_UNSUPPORTED;
    if (wire == 6) {
        if (world != 4 || host) return RAD_E_UNSUPPORTED;
        const long long n = pgeti_hi(p, n_p, "n", 0);
        if (n < 128 || (n % 32) != 0) return RAD_E_SHAPE;
    }

    return ar_mn_acquire(p, n_p, rank, world, host, out);
}

extern "C" int r2d_rad_ar_mhc_wide_init(const RadParam* p, int n_p, int rank, int world,
                                        void** out) {
    return ar_mhc_wide_init(p, n_p, rank, world, 0, out);
}
extern "C" int r2d_rad_ar_mhc_wide_host_init(const RadParam* p, int n_p, int rank, int world,
                                             void** out) {
    return ar_mhc_wide_init(p, n_p, rank, world, 1, out);
}

extern "C" void r2d_rad_ar_fini(void* instance) {
    /* One fini per successful init; the instance is shared, so the last release frees it. */
    release((ArInst*)instance);
}

extern "C" int r2d_ar_hc_wide_info(void* instance, R2dArHcWideInfo* out) {
    const ArInst* in = static_cast<const ArInst*>(instance);
    if (!in || !out || in->world != 4) return RAD_E_INVAL;
    for (int i = 0; i < 3; ++i) {
        out->peer_scratch[i] = in->peer_scratch[i];
        out->peer_flags[i] = in->peer_flags[i];
        out->peer_scratch_host[i] = in->peer_scratch_host[i];
        out->peer_flags_host[i] = in->peer_flags_host[i];
    }
    out->my_scratch = in->my_scratch;
    out->my_flags = in->my_flags;
    out->my_seq = in->my_seq;
    out->gate_ctr = in->gate_ctr;
    out->slot16 = in->slot16;
    out->my_scratch_host = in->my_scratch_host;
    out->my_flags_host = in->my_flags_host;
    out->my_seq_host = in->my_seq_host;
    out->host_slot_bytes = in->host_slot_bytes;
    out->host_slot16 = in->host_slot16;
    out->rank = in->rank;
    out->host = in->host;
    out->shared_host_mb = in->shared_host_mb;
    return RAD_OK;
}

/* ------------------------------------------------------------------ launch helpers */

/* The engine's link word, if it passed one (rad_abi.h, `link_gate`). Over P2P the fused kernels
 * end the hold when the peer's push lands, on either wire, and return RAD_LINK_ENDED. Through the
 * host mailbox the reduce itself reads across the link, so those launches return RAD_OK and leave
 * the hold to the engine. */
static long link_gate(const RadArgs* a) {
    long long g = 0;
    return rad_args_geti(a, "link_gate", &g) ? (long)g : 0L;
}

enum { AR_X = 0, AR_Y };

struct ArCall {
    const ArInst* in;
    long inp, out;
    long numel;
    int  nblocks, nthreads, drain, acq, pub;
};

/* Block count. PCIe saturates with very few blocks and more only help the local reduce, so the
 * count scales with the message and then stops: 1400 sixteen-byte words per block, floor 4,
 * ceiling max_nb. A tuned `nblocks` overrides it. */
static int nb_for(long words16, int max_nb) {
    long nb = words16 / 1400;
    if (nb < 4) nb = 4;
    if (nb > max_nb) nb = max_nb;
    if (nb > words16) nb = words16 > 0 ? words16 : 1;
    return (int)nb;
}

/* The four-rank exact two-shot at decode and verify heights (the one-shot row's band from ts_min,
 * the junction's tail form, the two-shot row up to kTsDecodeShard words a shard), over the words of
 * one shard: one block per 2688 words, floor 2, ceiling 8 (and max_nb). A two-shot takes two
 * handshakes, each a PCIe round trip a block, so a block more costs more than its share of the
 * bytes saves until the shards are large. On 4x R9700, one launch at a time on the 31B's payload,
 * 64 rows of 5376 (8 users x DFlash2's 8 rows) took 85.6 us at 16 blocks against 75.3 at 4, 32
 * rows 47.1 at 8 against 44.2 at 4, and 128 rows 143.5 at 16 against 137.9 at 8. The block count
 * moves no byte: every word is folded by one thread in ascending rank order whatever the grid. */
/* The chained two-shot (r2d_chain.h) where the row resolved with `chain`, for a decode-sized
 * message only (64 rows of an 8192-wide residual): DFlash2's verify-height reductions. */
static long ar_chain(const RadArgs* a, long numel) {
    return r2d_geti_or(a, "chain", 0) != 0 && numel <= 64L * 8192L ? 1L : 0L;
}

static constexpr long kTsDecodeShard = 43008;   /* 256 rows of 5376 at tp 4 */
static int nb_for_shard(long shard16, int max_nb) {
    long nb = shard16 / 2688;
    if (nb < 2) nb = 2;
    if (nb > 8) nb = 8;
    if (nb > max_nb) nb = max_nb;
    if (nb > shard16) nb = shard16 > 0 ? shard16 : 1;
    return (int)nb;
}

/* Shared front half of every all-reduce launch: find the instance, check the message against
 * init's sizing, resolve the tuned point. Every kernel of the family is safe in place (`y` absent
 * or equal to `x`); each entry point says why. */
static int ar_setup(const RadArgs* a, ArCall* c, int shard_nb) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;                  /* init did not run: a core sequencing bug */
    const RadTensor* x = r2d_opt(a, AR_X);
    if (!x) return RAD_E_INVAL;
    if (!r2d_contig(x)) return RAD_E_STRIDE;

    const RadTensor* y = r2d_opt(a, AR_Y);
    if (y) {
        if (!r2d_contig(y)) return RAD_E_STRIDE;
        if (r2d_numel(y) != r2d_numel(x)) return RAD_E_SHAPE;
    }

    const long n = (long)r2d_numel(x);
    if (n <= 0) return RAD_E_SHAPE;
    if (n > in->max_numel) return RAD_E_SHAPE;    /* the peer scratch was sized for max_numel */

    /* The push uses 16-byte vector stores and libr2d throws on a partial word; check it here. */
    if (((long long)n * in->esize) % 16) return RAD_E_ALIGN;
    if (!r2d_aligned(x->data, 16)) return RAD_E_ALIGN;
    if (y && !r2d_aligned(y->data, 16)) return RAD_E_ALIGN;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);

    c->in    = in;
    c->inp   = r2d_addr(x);
    c->out   = y ? r2d_addr(y) : r2d_addr(x);
    c->numel = n;
    c->nthreads = cfgv.nthreads;
    c->drain    = cfgv.drain;
    c->acq      = cfgv.acq;
    c->pub      = cfgv.pub;

    const long words16 = (long)n * in->esize / 16;
    long basis = shard_nb ? words16 / in->world : words16;
    if (shard_nb && ar8_weights_for(in, n)) {
        long off[R2D_MAX_RANKS + 1];
        basis = r2d_ar_shard_table(words16, in->world, in->shard_w, off);
    }
    /* The two-shots move shards, so they use the smaller basis and a tighter ceiling; the
     * full-message rule over-launches across the mid band. */
    int cap = in->nb_cap;
    if (shard_nb && cap > 24) cap = 24;
    /* Every block handshakes with all seven peers at eight ranks; past eight blocks the extra
     * flag rounds cost more than the added reduce bandwidth (8 against 16 blocks measured up to 3 %
     * faster from 2097152 elements on). */
    if (shard_nb && in->world == 8 && cap > 8) cap = 8;
    /* a decode-sized shard takes the decode rule (nb_for_shard), a prompt-sized one nb_for's */
    c->nblocks = cfgv.nblocks > 0 ? cfgv.nblocks
               : (shard_nb && basis <= kTsDecodeShard) ? nb_for_shard(basis, cap) : nb_for(basis, cap);
    if (c->nblocks > in->max_blocks) c->nblocks = in->max_blocks;
    return RAD_OK;
}

/* ------------------------------------------------------------------ all-gather
 *
 * The instance, scratch and flags are the all-reduce's; a slot holds a full input message, so
 * r2d_rad_ar_init sizes it from the same `numel` parameter. The wide form uses the wide family's
 * peer arrays and r2d_ar_handshake (r2d_ar_wide.h), as the wide one-shots do. Its launchers live in
 * r2d_ar_gather_Nrank.hip and are declared here, not in halo.h, since their only caller is this
 * plugin. */
extern "C" void r2d_ar_gather_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_flags0, long peer_flags1, long peer_flags2,
                                    long my_scratch, long my_flags, long seq_ctrs,
                                    long slot_stride16, long inp, long out, long n_elem,
                                    long dtype, long rank, long row_elems, long stream,
                                    long nblocks, long nthreads, long drain, long acq, long pub,
                                    long gate, long gate_ctr, long dpitch, long spitch, long chain);
extern "C" void r2d_ar_gather_4rank_coarse(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2, long my_scratch,
    long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,
    long n_elem, long dtype, long rank, long row_elems, long stream,
    long nblocks, long gate, long dpitch, long spitch);
extern "C" void r2d_ar_gather_8rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                    long peer_scratch6, long peer_flags0, long peer_flags1,
                                    long peer_flags2, long peer_flags3, long peer_flags4,
                                    long peer_flags5, long peer_flags6, long my_scratch,
                                    long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                    long out, long n_elem, long dtype, long rank, long row_elems,
                                    long stream, long nblocks, long nthreads, long drain, long acq,
                                    long pub, long dpitch, long spitch);

/* Not ar_setup: an all-gather's output is world_size times its input. With `row`, `y` may also be
 * the leading world_size * row columns of a wider buffer and `x` a row-wide window of one
 * (docs/OPS.md); `*dpitch_out` and `*spitch_out` are then their row pitches in elements, else 0. */
static int ar_gather_wide_setup(const RadArgs* a, int ws, const ArInst** out_in, ArCall* c,
                                long long* row_out, long long* dpitch_out,
                                long long* spitch_out) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;                  /* init did not run: a core sequencing bug */
    if (in->world != ws) return RAD_E_SHAPE;      /* the peer bundle is compiled for this width */

    const RadTensor* x = r2d_opt(a, AR_X);
    const RadTensor* y = r2d_opt(a, AR_Y);
    if (!x || !y) return RAD_E_INVAL;             /* the gather has no in-place form */
    if (y->data == x->data) return RAD_E_INVAL;

    const long n = (long)r2d_numel(x);
    if (n <= 0 || n > in->max_numel) return RAD_E_SHAPE;
    /* y is [world_size * numel], rank r's contribution at offset r * numel (docs/OPS.md). */
    if ((long long)r2d_numel(y) != (long long)n * in->world) return RAD_E_SHAPE;

    const long long row = r2d_pgeti_or(a->p, a->n_p, "row", 0);
    if (row < 0 || (row > 0 && (n % row || (row * in->esize) % 16))) return RAD_E_SHAPE;
    /* A row-interleaved gather's [rows][world * row] may sit in the leading columns of a wider
     * buffer, the pitch in whole 16-byte words: rows land at that pitch, the rest of each row is
     * left alone. */
    long long dpitch = 0;
    if (!r2d_contig(y)) {
        const long long p = r2d_row_pitch(y);
        if (row <= 0 || y->rank != 2 || p <= 0 || y->shape[1] != (int64_t)row * in->world ||
            (p * in->esize) % 16)
            return RAD_E_STRIDE;
        dpitch = p;
    }
    /* Likewise x may be [rows][row] read at a wider pitch: a rank's window of a row it computed
     * wider (a split linear's block-aligned superset, arch/common/rad_block_dflash2.h). */
    long long spitch = 0;
    if (!r2d_contig(x)) {
        const long long p = r2d_row_pitch(x);
        if (row <= 0 || x->rank != 2 || p <= 0 || x->shape[1] != (int64_t)row ||
            (p * in->esize) % 16)
            return RAD_E_STRIDE;
        spitch = p;
    }

    if (((long long)n * in->esize) % 16) return RAD_E_ALIGN;
    if (!r2d_aligned(x->data, 16) || !r2d_aligned(y->data, 16)) return RAD_E_ALIGN;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const long words16 = (long)n * in->esize / 16;
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    *out_in = in;
    c->in = in;
    c->inp = r2d_addr(x);
    c->out = r2d_addr(y);
    c->numel = n;
    c->nblocks = nblocks;
    c->nthreads = cfgv.nthreads;
    c->drain = cfgv.drain;
    c->acq = cfgv.acq;
    c->pub = cfgv.pub;
    *row_out = row;
    *dpitch_out = dpitch;
    *spitch_out = spitch;
    return RAD_OK;
}

extern "C" int r2d_rad_ar_gather_2rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 2, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    R2D_TRY("ar_gather_2rank",
        r2d_ar_gather_2rank(in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags,
                            in->my_seq, in->slot16, c.inp, c.out, c.numel, in->dtype, in->rank,
                            (long)row, (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain,
                            c.acq, (long)dpitch, (long)spitch));
    return RAD_OK;
}

extern "C" int r2d_rad_ar_gather_3rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 3, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    R2D_TRY("ar_gather_3rank",
        r2d_ar_gather_3rank(in->peer_scratch[0], in->peer_scratch[1],
                            in->peer_flags[0], in->peer_flags[1],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            (long)dpitch, (long)spitch));
    return RAD_OK;
}

extern "C" int r2d_rad_ar_gather_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 4, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    /* One handshake, placement after it local: the release is the one-shot's. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const long chain = ar_chain(a, c.numel);
    if (!in->host && in->my_scratch_coarse != 0 &&
        (long long)c.numel * in->esize >= 65536 && !chain) {
        R2dArCfg cfgv;
        r2d_cfg_ar(a, &cfgv);
        const int nb = cfgv.nblocks > 0 ? cfgv.nblocks : 16;
        R2D_TRY("ar_gather_4rank_coarse",
            r2d_ar_gather_4rank_coarse(
                in->peer_scratch_coarse[0], in->peer_scratch_coarse[1],
                in->peer_scratch_coarse[2], in->peer_flags[0], in->peer_flags[1],
                in->peer_flags[2], in->my_scratch_coarse, in->my_flags, in->my_seq,
                in->slot16, c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                (long)(uintptr_t)s, nb, early, (long)dpitch, (long)spitch));
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    const bool use_host_mb = in->shared_host_mb && in->my_scratch_host != 0 &&
                             (long long)c.numel * in->esize <= in->host_slot_bytes;
    int nb = c.nblocks;
    int nt = c.nthreads;
    if (use_host_mb && r2d_pgeti_or(a->p, a->n_p, "nblocks", 0) <= 0) {
        const long words16 = (long)c.numel * in->esize / 16;
        if (words16 <= 512) {
            nb = 1;
            nt = (words16 <= 64) ? 256 : 512;
        } else if (nb > 4) {
            nb = 4;
        }
    }
    const long early_mb = (in->host || use_host_mb) ? 0L : gate;
    R2D_TRY("ar_gather_4rank",
        r2d_ar_gather_4rank(use_host_mb ? in->peer_scratch_host[0] : in->peer_scratch[0],
                            use_host_mb ? in->peer_scratch_host[1] : in->peer_scratch[1],
                            use_host_mb ? in->peer_scratch_host[2] : in->peer_scratch[2],
                            use_host_mb ? in->peer_flags_host[0] : in->peer_flags[0],
                            use_host_mb ? in->peer_flags_host[1] : in->peer_flags[1],
                            use_host_mb ? in->peer_flags_host[2] : in->peer_flags[2],
                            use_host_mb ? in->my_scratch_host : in->my_scratch,
                            use_host_mb ? in->my_flags_host : in->my_flags,
                            use_host_mb ? in->my_seq_host : in->my_seq,
                            use_host_mb ? in->host_slot16 : in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, nb, nt, c.drain, use_host_mb ? 2 : c.acq, c.pub,
                            early_mb, early_mb ? in->gate_ctr : 0L, (long)dpitch, (long)spitch,
                            chain));
    return early_mb ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r2d_rad_ar_gather_pack_4rank(const RadArgs* a, RadStream s) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const int nseg = (int)r2d_pgeti_or(a->p, a->n_p, "n_seg", 0);
    if (nseg < 1 || nseg > 6) return R2D_NO(RAD_E_INVAL);
    const ArInst* in = static_cast<const ArInst*>(a->instance);
    if (!in || in->world != 4 || in->host || in->my_scratch_coarse == 0)
        return R2D_NO(RAD_E_STATE);
    long inp_ptrs[6]{}, out_ptrs[6]{}, nbytes_arr[6]{};
    uintptr_t ip_a[6]{}, op_a[6]{}, nb_a[6]{};
    long tot_bytes = 0;
    for (int k = 0; k < nseg; ++k) {
        const RadTensor* xi = r2d_opt(a, 2 * k);
        const RadTensor* yi = r2d_opt(a, 2 * k + 1);
        if (!xi || !yi) return R2D_NO(RAD_E_INVAL);
        if (!r2d_contig(xi) || !r2d_contig(yi)) return R2D_NO(RAD_E_STRIDE);
        const long nb_in  = (long)rad_dtype_bytes(xi->dtype, r2d_numel(xi));
        const long nb_out = (long)rad_dtype_bytes(yi->dtype, r2d_numel(yi));
        if (nb_in <= 0 || (nb_in % 16) != 0 || nb_out != 4L * nb_in) return R2D_NO(RAD_E_SHAPE);
        if (!r2d_aligned(xi->data, 16) || !r2d_aligned(yi->data, 16)) return R2D_NO(RAD_E_ALIGN);
        const uintptr_t ip = (uintptr_t)xi->data;
        const uintptr_t op = (uintptr_t)yi->data;
        const bool self_in_place = (op + (uintptr_t)in->rank * (uintptr_t)nb_in == ip);
        if (!self_in_place && ip < op + (uintptr_t)nb_out && op < ip + (uintptr_t)nb_in)
            return R2D_NO(RAD_E_INVAL);
        ip_a[k]       = ip;
        op_a[k]       = op;
        nb_a[k]       = (uintptr_t)nb_in;
        inp_ptrs[k]   = r2d_addr(xi);
        out_ptrs[k]   = r2d_addr(yi);
        nbytes_arr[k] = nb_in;
        tot_bytes    += nb_in;
    }
    for (int i = 0; i < nseg; ++i)
        for (int j = 0; j < nseg; ++j) {
            if (i != j && ip_a[j] < op_a[i] + 4 * nb_a[i] && op_a[i] < ip_a[j] + nb_a[j])
                return R2D_NO(RAD_E_INVAL);
            if (i < j && op_a[i] < op_a[j] + 4 * nb_a[j] && op_a[j] < op_a[i] + 4 * nb_a[i])
                return R2D_NO(RAD_E_INVAL);
        }
    if (tot_bytes / 16 > in->slot16) return R2D_NO(RAD_E_SCRATCH);
    const bool lane = r2d_geti_or(a, "overlap", 0) == 1;
    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const int nb = cfgv.nblocks > 0 ? cfgv.nblocks : (lane ? 8 : 16);
    const long gate = link_gate(a);
    R2D_TRY("ar_gather_pack_4rank_coarse",
        r2d_ar_gather_pack_4rank_coarse(
            in->peer_scratch_coarse[0], in->peer_scratch_coarse[1],
            in->peer_scratch_coarse[2], in->peer_flags[0], in->peer_flags[1],
            in->peer_flags[2], in->my_scratch_coarse, in->my_flags, in->my_seq,
            in->slot16, nseg, inp_ptrs, out_ptrs, nbytes_arr, in->rank,
            (long)(uintptr_t)s, nb, gate));
    return gate ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r2d_rad_ar_rs_4rank_exact(const RadArgs* a, RadStream s) {
    const ArInst* in = static_cast<const ArInst*>(a ? a->instance : nullptr);
    if (!in || in->world != 4 || in->host || in->my_scratch_coarse == 0)
        return R2D_NO(RAD_E_STATE);
    if (in->dtype != 0) return R2D_NO(RAD_E_DTYPE);
    const RadTensor* x = r2d_opt(a, 0);
    const RadTensor* y = r2d_opt(a, 1);
    if (!x || !y) return R2D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(x) || !r2d_contig(y)) return R2D_NO(RAD_E_STRIDE);
    const long n = (long)r2d_numel(x);
    if (n <= 0 || (n % 256) != 0 || (long)r2d_numel(y) != n / 4) return R2D_NO(RAD_E_SHAPE);
    if (n > in->max_numel) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_aligned(x->data, 16) || !r2d_aligned(y->data, 16)) return R2D_NO(RAD_E_ALIGN);
    const uintptr_t xp = (uintptr_t)x->data;
    const uintptr_t yp = (uintptr_t)y->data;
    if (xp < yp + (uintptr_t)(n / 4) * 2 && yp < xp + (uintptr_t)n * 2)
        return R2D_NO(RAD_E_INVAL);
    const bool lane = r2d_geti_or(a, "overlap", 0) == 1;
    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const int nb = cfgv.nblocks > 0 ? cfgv.nblocks : (lane ? 8 : 16);
    const long gate = link_gate(a);
    R2D_TRY("ar_rs_4rank_exact_coded_coarse",
        r2d_ar_rs_4rank_exact_coded_coarse(
            in->peer_scratch_coarse[0], in->peer_scratch_coarse[1],
            in->peer_scratch_coarse[2], in->peer_flags[0], in->peer_flags[1],
            in->peer_flags[2], in->my_scratch_coarse, in->my_flags, in->my_seq,
            in->slot16, r2d_addr(x), r2d_addr(y), n, in->rank,
            (long)(uintptr_t)s, nb, gate, gate ? in->gate_ctr : 0L));
    return gate ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r2d_rad_ar_gather_8rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 8, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    R2D_TRY("ar_gather_8rank",
        r2d_ar_gather_8rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                            in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                            in->peer_scratch[6],
                            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                            in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                            in->peer_flags[6],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            (long)dpitch, (long)spitch));
    return RAD_OK;
}

/* ------------------------------------------------------------------ 2-rank one-shot */

extern "C" int r2d_rad_ar_oneshot_2rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 2) return RAD_E_SHAPE;
    R2D_TRY("ar_oneshot_2rank_exact",
        r2d_ar_oneshot_2rank_exact(c.in->peer_scratch[0], c.in->my_scratch,
                                   c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                   c.in->slot16, c.inp, c.out, c.numel, c.in->dtype,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq));
    return RAD_OK;
}

/* Below this size the compressed wire does not pay. A decode all-reduce (eight residual rows,
 * 80 KiB) already runs at ~92% of one-way link bandwidth on the exact kernel, leaving nothing for a
 * 2.4x smaller payload to recover against rotate, pack and unpack. A prefill chunk is 40x larger
 * and bandwidth-bound. So the row is chosen at declare and the wire per launch. */
enum { R2D_AR_WHT6_MIN_BYTES = 128 * 1024 };

/* Block ceiling for the compressed path: it moves three eighths of the bytes, so it needs more
 * blocks to saturate the same link. */
enum { R2D_AR_WHT6_NB_CAP = 48 };

/* The rotated wire's fused writes run 512 threads per block, not 1024. Their waves are
 * latency-bound on the gather's routed rows and the write's streams; at a 2048-row chunk, twice as
 * many resident blocks of half the size is 5-9% faster per call, while 96 or 192 blocks of 1024
 * do not help. */
enum { R2D_AR_WHT6_FUSED_THREADS = 512 };

extern "C" int r2d_rad_ar_oneshot_2rank_wht6(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 2) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;      /* the rotated wire is bf16/fp16 only */
    if (!c.in->locpack) return RAD_E_STATE;

    int group = 0, bits = 0, chunk = 0;
    r2d_ar_wht6_dims(&group, &bits, &chunk);

    /* Size gate: below the floor, or when the rotation's group does not tile the message, use the
     * exact kernel. Both share this instance's scratch, flags and sequence counters and one flag
     * value space, so mixing them on a stream is protocol-safe. A floor of 0 forces the rotated
     * wire. */
    const long long floor_b = r2d_pgeti_or(a->p, a->n_p, "min_bytes", R2D_AR_WHT6_MIN_BYTES);
    const long long msg_b   = (long long)c.numel * c.in->esize;
    if (group <= 0 || c.numel % group || msg_b < floor_b) {
        R2D_TRY("ar_oneshot_2rank_exact",
            r2d_ar_oneshot_2rank_exact(c.in->peer_scratch[0], c.in->my_scratch,
                                       c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                       c.in->slot16, c.inp, c.out, c.numel, c.in->dtype,
                                       (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq));
        return RAD_OK;
    }

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    if (cfgv.nblocks <= 0) {
        int nb = nb_for((long)msg_b / 16, R2D_AR_WHT6_NB_CAP);
        if (nb > c.in->max_blocks) nb = c.in->max_blocks;
        c.nblocks = nb;
    }

    R2D_TRY("ar_oneshot_2rank_wht6",
        r2d_ar_oneshot_2rank_wht6(c.in->peer_scratch[0], c.in->my_scratch,
                                  c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                  c.in->locpack, c.in->slot_bytes, c.in->slot_bytes / 2,
                                  c.inp, c.out, c.numel, c.in->dtype,
                                  (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq));
    return RAD_OK;
}

/* ------------------------------------------------------------------ wide (3 / 4 / 8 rank)
 *
 * Peer arguments are in ascending global rank with the current rank removed, the order build()
 * filled peer_scratch/peer_flags in. */

/* The one-shots are safe in place: the thread that stores output word k is the one that read
 * input word k (for its push and its own term of the fold), and peers read only their own scratch
 * (r2d_ar_oneshot_Nrank_exact.hip). */
extern "C" int r2d_rad_ar_oneshot_3rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    R2D_TRY("ar_oneshot_3rank_exact",
        r2d_ar_oneshot_3rank_exact(in->peer_scratch[0], in->peer_scratch[1],
                                   in->peer_flags[0], in->peer_flags[1],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

extern "C" void r2d_ar_twoshot_4rank_exact_host(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs,
    long slot_stride16, long inp, long out, long n_elem, long dtype,
    long rank, long stream, long nblocks, long nthreads, long drain,
    long acq, long pub, long gate, long gate_ctr, long chain,
    const int* shard_weights, long pieces);

static int launch_4rank_exact_twoshot(const RadArgs* a, const ArCall& c, RadStream s,
                                      bool check_ts_nb) {
    const ArInst* in = c.in;
    const long msg_bytes = (long)c.numel * in->esize;
    const int* weights = ar8_weights_for(in, c.numel);
    const long long asked = r2d_pgeti_or(a->p, a->n_p, "pieces", in->pieces);
    if (asked < 0 || asked > R2D_AR_TS_MAX_PIECES) return RAD_E_INVAL;
    const long long pieces = ar8_pieces_for(in, c.numel, asked);
    const long words16 = msg_bytes / 16;
    long off[R2D_MAX_RANKS + 1];
    const long sh = r2d_ar_shard_table(words16, in->world, weights, off);
    const bool use_host = !in->host && !in->shared_host_mb && in->my_scratch_host != 0 &&
                          msg_bytes <= 393216L &&
                          2 * sh * 16 <= in->host_slot_bytes;
    const long gate = link_gate(a), early = (in->host || use_host) ? 0L : gate;
    const bool lane = r2d_geti_or(a, "overlap", 0) == 1;
    const bool chain = ar_chain(a, c.numel) != 0;
    if (!in->host && !use_host && in->my_scratch_coarse != 0 && c.numel >= 65536 &&
        !chain) {
        R2dArCfg cfgv;
        r2d_cfg_ar(a, &cfgv);
        if (r2d_geti_or(a, "coded", 1) != 0 &&
            r2d_ar_twoshot_coded_ok(c.numel, in->dtype, 4, in->slot16, weights)) {
            int nb = cfgv.nblocks > 0 ? cfgv.nblocks : (lane ? 8 : 16);
            R2D_TRY("ar_twoshot_4rank_exact_coded_coarse",
                r2d_ar_twoshot_4rank_exact_coded_coarse(
                    in->peer_scratch_coarse[0], in->peer_scratch_coarse[1],
                    in->peer_scratch_coarse[2], in->peer_flags[0], in->peer_flags[1],
                    in->peer_flags[2], in->my_scratch_coarse, in->my_flags, in->my_seq,
                    in->slot16, c.inp, c.out, c.numel, in->rank, (long)(uintptr_t)s, nb,
                    weights, early, early ? in->gate_ctr : 0L));
            return early ? RAD_LINK_ENDED : RAD_OK;
        }
        if (!weights) {
            int nb = cfgv.nblocks > 0 ? cfgv.nblocks : (lane ? c.nblocks : 48);
            if (nb < 1) nb = 1;
            if (nb > sh) nb = (int)sh;
            if (nb > 64) nb = 64;
            R2D_TRY("ar_twoshot_4rank_exact_coarse",
                r2d_ar_twoshot_4rank_exact_coarse(
                    in->peer_scratch_coarse[0], in->peer_scratch_coarse[1],
                    in->peer_scratch_coarse[2], in->peer_flags[0], in->peer_flags[1],
                    in->peer_flags[2], in->my_scratch_coarse, in->my_flags, in->my_seq,
                    in->slot16, c.inp, c.out, c.numel, in->dtype, in->rank,
                    (long)(uintptr_t)s, nb, 512, early, early ? in->gate_ctr : 0L));
            return early ? RAD_LINK_ENDED : RAD_OK;
        }
    }
    int nb = c.nblocks;
    if (check_ts_nb) {
        R2dArCfg cfgv;
        r2d_cfg_ar(a, &cfgv);
        nb = cfgv.nblocks > 0 ? cfgv.nblocks
                              : nb_for_shard(sh, in->nb_cap > 24 ? 24 : in->nb_cap);
        if (nb > in->max_blocks) nb = in->max_blocks;
    }
    R2D_TRY("ar_twoshot_4rank_exact",
        (in->host && !use_host
             ? r2d_ar_twoshot_4rank_exact_host
             : r2d_ar_twoshot_4rank_exact)(
            use_host ? in->peer_scratch_host[0] : in->peer_scratch[0],
            use_host ? in->peer_scratch_host[1] : in->peer_scratch[1],
            use_host ? in->peer_scratch_host[2] : in->peer_scratch[2],
            use_host ? in->peer_flags_host[0] : in->peer_flags[0],
            use_host ? in->peer_flags_host[1] : in->peer_flags[1],
            use_host ? in->peer_flags_host[2] : in->peer_flags[2],
            use_host ? in->my_scratch_host : in->my_scratch,
            use_host ? in->my_flags_host : in->my_flags,
            use_host ? in->my_seq_host : in->my_seq,
            use_host ? in->host_slot16 : in->slot16,
            c.inp, c.out, c.numel, in->dtype, in->rank,
            (long)(uintptr_t)s, nb, c.nthreads, c.drain, c.acq,
            c.pub, early, early ? in->gate_ctr : 0L,
            chain ? 1L : 0L, weights, (long)pieces));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r2d_rad_ar_oneshot_4rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    /* From `ts_min` elements, the exact two-shot on this instance: the same fold per element, so
     * the same bytes, for half the bytes a rank (a 16-row verify's message, 516 KiB a card at
     * 3x, is what the link waits on). It shares the wide family's flags, counters and slots, and
     * a shard pair fits any slot that holds the whole message. */
    const long ts_min = r2d_cfg_ar_ts_min(a);
    const long msg_bytes = (long)c.numel * in->esize;
    const bool host_mb_fast = in->shared_host_mb && in->my_scratch_host != 0 &&
                              msg_bytes <= 393216L && msg_bytes <= in->host_slot_bytes;
    const long words16 = msg_bytes / 16;
    const int* weights = ar8_weights_for(in, c.numel);
    long off_ts[R2D_MAX_RANKS + 1];
    const long sh_ts = r2d_ar_shard_table(words16, in->world, weights, off_ts);
    if (!host_mb_fast && ts_min > 0 && c.numel >= ts_min && (weights || words16 % in->world == 0) &&
        2 * sh_ts * 16 <= in->slot_bytes &&
        c.numel <= R2D_AR_TWOSHOT_WIDE_MAX_ELEMS) {
        return launch_4rank_exact_twoshot(a, c, s, true);
    }
    /* The wide release, the two-rank family's rule: over P2P the kernel ends the engine's hold
     * itself once the peers' pushes have landed (the kernel after the handshake is local VRAM
     * traffic); through the host mailbox the reduce reads the bytes across the link, so early
     * stays 0 and the engine releases by barrier. */
    const bool use_host = in->shared_host_mb && in->my_scratch_host != 0 &&
                          msg_bytes <= in->host_slot_bytes;
    int nb = c.nblocks;
    int nt = c.nthreads;
    if (use_host && in->shared_host_mb &&
        r2d_pgeti_or(a->p, a->n_p, "nblocks", 0) <= 0) {
        if (words16 <= 512) {
            nb = 2;
            nt = 256;
        } else if (nb > 4) {
            nb = 4;
        }
        if (in->max_blocks > 0 && nb > in->max_blocks) nb = in->max_blocks;
    }
    const long gate = link_gate(a), early = (in->host || use_host) ? 0L : gate;
    R2D_TRY("ar_oneshot_4rank_exact",
        r2d_ar_oneshot_4rank_exact(
            use_host ? in->peer_scratch_host[0] : in->peer_scratch[0],
            use_host ? in->peer_scratch_host[1] : in->peer_scratch[1],
            use_host ? in->peer_scratch_host[2] : in->peer_scratch[2],
            use_host ? in->peer_flags_host[0] : in->peer_flags[0],
            use_host ? in->peer_flags_host[1] : in->peer_flags[1],
            use_host ? in->peer_flags_host[2] : in->peer_flags[2],
            use_host ? in->my_scratch_host : in->my_scratch,
            use_host ? in->my_flags_host : in->my_flags,
            use_host ? in->my_seq_host : in->my_seq,
            use_host ? in->host_slot16 : in->slot16,
            c.inp, c.out, c.numel, in->dtype, in->rank,
            (long)(uintptr_t)s, nb, nt, c.drain, use_host ? 2 : c.acq,
            c.pub, early, early ? in->gate_ctr : 0L,
            r2d_geti_or(a, "chain", 0)));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r2d_rad_ar_oneshot_8rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 8) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    R2D_TRY("ar_oneshot_8rank_exact",
        r2d_ar_oneshot_8rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                   in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                                   in->peer_scratch[6],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                   in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                                   in->peer_flags[6],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

/* The two-shots shard the message, so their block count scales with the shard.
 *
 * In place is safe (r2d_ar_twoshot_Nrank_exact.hip): a thread uses the same word offsets k in all
 * three phases (push reads word k of every peer's shard, reduce overwrites word k of its own,
 * assemble writes word k of every peer's shard), so each input word is overwritten only by the
 * thread that already read it, and peers read only their own scratch. The selector gives the
 * two-shot messages above the one-shot's size bound (r2d_rows.cpp, cArTsExact4). */
/* At three ranks the shards are uneven, so there is no divisibility check: the first
 * (words % 3) shards get one extra word and the slot holds two of the longest. The fold is the
 * one-shot's (fp32, ascending rank), so the band edge between the two rows changes no bits. */
extern "C" int r2d_rad_ar_twoshot_3rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    if (c.numel > R2D_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    const long words16 = c.numel * c.in->esize / 16;
    if (words16 < c.in->world) return RAD_E_SHAPE;
    const long sh_max = (words16 + c.in->world - 1) / c.in->world;
    if (2 * sh_max * 16 > c.in->slot_bytes) return RAD_E_SCRATCH;
    const ArInst* in = c.in;
    R2D_TRY("ar_twoshot_3rank_exact",
        r2d_ar_twoshot_3rank_exact(in->peer_scratch[0], in->peer_scratch[1],
                                   in->peer_flags[0], in->peer_flags[1],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

extern "C" int r2d_rad_ar_twoshot_4rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    if (c.numel > R2D_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    const int* weights = ar8_weights_for(in, c.numel);
    /* Even shards keep the whole-word divisibility check; weighted ones may be uneven. */
    const long words16 = c.numel * in->esize / 16;
    if (!weights && words16 % in->world) return RAD_E_SHAPE;
    long off[R2D_MAX_RANKS + 1];
    const long sh_max = r2d_ar_shard_table(words16, in->world, weights, off);
    if (2 * sh_max * 16 > in->slot_bytes) return RAD_E_SCRATCH;
    const long long asked = r2d_pgeti_or(a->p, a->n_p, "pieces", in->pieces);
    if (asked < 0 || asked > R2D_AR_TS_MAX_PIECES) return RAD_E_INVAL;
    const long long pieces = ar8_pieces_for(in, c.numel, asked);
    /* A reduction beside compute (overlap 1) carries its pushes coded at ~12.2 bits a bf16 value
     * (r2d_ar_twoshot_Nrank_exact.hip, the coded form), at 4 blocks of 1024 threads, wherever the
     * message fits that form; the same bytes either way. On 4x R9700 4 x 1024 gave the 31B's
     * prefill the most (+3.9%) against 8 x 512, 16 x 256 and 6 x 1024, whose blocks crowd the GEMM
     * beside them. `coded` 0, a launch parameter no declaration carries, keeps the plain wire:
     * r2d_selftest's plain arm. */
    const bool lane = r2d_geti_or(a, "overlap", 0) == 1;
    const bool host_coded = in->host != 0 && c.numel * in->esize >= 65536;
    const bool prefer_coarse = !in->host && in->my_scratch_coarse != 0 &&
                               c.numel >= 65536 && !ar_chain(a, c.numel) &&
                               (!weights || r2d_ar_twoshot_coded_ok(c.numel, in->dtype, 4, in->slot16, weights));
    if ((lane || host_coded) && !prefer_coarse && r2d_geti_or(a, "coded", 1) != 0 &&
        r2d_ar_twoshot_coded_ok(c.numel, in->dtype, 4, in->slot16, weights)) {
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        const bool nb_set = r2d_pgeti_or(a->p, a->n_p, "nblocks", 0) > 0;
        const long host_nb = std::min(24L, (long)in->max_blocks);
        const long nb_c = lane ? 4L : (!nb_set && in->host && pieces >= 8 ? host_nb : (long)c.nblocks);
        const long host_bcast =
            (in->host != 0 && r2d_geti_or(a, "host_bcast", 1) != 0) ? 1L : 0L;
        R2D_TRY("ar_twoshot_4rank_exact (coded)",
            r2d_ar_twoshot_4rank_exact_coded(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                             in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                             c.inp, c.out, c.numel, in->rank, (long)(uintptr_t)s,
                                             nb_c, 1024, c.drain, c.acq, c.pub, early,
                                             early ? in->gate_ctr : 0L, ar_chain(a, c.numel),
                                             weights, (long)pieces, host_bcast));
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    /* The kernel ends the hold after its second handshake (its reduce is fused with the phase-2
     * push); through the host mailbox early stays 0 and the engine releases by barrier. */
    return launch_4rank_exact_twoshot(a, c, s, false);
}

extern "C" int r2d_rad_ar_twoshot_8rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 8) return RAD_E_SHAPE;
    if (c.numel > R2D_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    const int* weights = ar8_weights_for(in, c.numel);
    /* Even shards keep the four-rank rule (whole words a rank); weighted ones are uneven anyway. */
    const long words16 = c.numel * in->esize / 16;
    if (!weights && words16 % in->world) return RAD_E_SHAPE;
    long off[R2D_MAX_RANKS + 1];
    const long sh_max = r2d_ar_shard_table(words16, in->world, weights, off);
    if (2 * sh_max * 16 > in->slot_bytes) return RAD_E_SCRATCH;
    /* Pieces only move the handshakes; the regions stay at 0 and sh_max, so scratch is as above. */
    const long long asked = r2d_pgeti_or(a->p, a->n_p, "pieces", in->pieces);
    if (asked < 0 || asked > R2D_AR_TS_MAX_PIECES) return RAD_E_INVAL;
    const long long pieces = ar8_pieces_for(in, c.numel, asked);
    // Large exact BF16 messages benefit from rotating the peer order on eight V620s.
    // Keep explicit benchmark forms authoritative and small payloads in lockstep.
    const auto serving_form = in->dtype == 0 && c.numel >= 524288
        ? R2D_AR8_FORM_RING : R2D_AR8_FORM_LOCKSTEP;
    const long long timeline = r2d_pgeti_or(a->p, a->n_p, "timeline", 0);
    const long long form = r2d_pgeti_or(a->p, a->n_p, "form", serving_form);
    if (form < R2D_AR8_FORM_LOCKSTEP || form > R2D_AR8_FORM_SPLIT) return RAD_E_INVAL;
    R2D_TRY("ar_twoshot_8rank_exact",
        r2d_ar_twoshot_8rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                   in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                                   in->peer_scratch[6],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                   in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                                   in->peer_flags[6],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub, weights, (long)pieces, (long)timeline, (long)form));
    return RAD_OK;
}

/* The tiered-int8 wire. Its slot stride is in bytes, not 16-byte words: the wire is 38 bytes per
 * group of 32.
 *
 * It is the only lossy row at three and four ranks, so a lossy request resolves it at every size.
 * As in r2d_rad_ar_oneshot_2rank_wht6, a message under `min_bytes` (or not whole groups) goes to
 * the exact one-shot. The default floor is the two-rank wire's; blocks declare `min_bytes` from
 * --tp-wire-min-kb, and no four-rank crossover has been measured. In place is safe for the exact
 * two-shot's reason: a thread owns the same 8 elements of a shard in all phases and reads them
 * before writing them, and no peer reads this rank's input. */
/* Three ranks run over the uneven two-shot (r2d_ar_twoshot_Nrank_ti8.hip), so the group count
 * need not divide by three. */
extern "C" int r2d_rad_ar_twoshot_3rank_ti8(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;

    int group = 0, group_bytes = 0;
    r2d_ar_ti8_dims(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    const long long floor_b = r2d_pgeti_or(a->p, a->n_p, "min_bytes", R2D_AR_WHT6_MIN_BYTES);
    const long n_groups = c.numel / group;
    if ((long long)c.numel * c.in->esize < floor_b || c.numel % group || n_groups < c.in->world)
        return r2d_rad_ar_oneshot_3rank_exact(a, s);
    /* The slot holds two wire images of the longest shard. */
    const long sg = (n_groups + c.in->world - 1) / c.in->world;
    const long wire = (sg * group_bytes + 15) / 16 * 16;
    if (2 * wire > c.in->slot_bytes) return RAD_E_SCRATCH;
    /* nthreads must be a multiple of the encoder's group width; the entry point throws otherwise. */
    if (c.nthreads % 32) return RAD_E_INVAL;

    const ArInst* in = c.in;
    R2D_TRY("ar_twoshot_3rank_ti8",
        r2d_ar_twoshot_3rank_ti8(in->peer_scratch[0], in->peer_scratch[1],
                                 in->peer_flags[0], in->peer_flags[1],
                                 in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                                 c.inp, c.out, c.numel, in->dtype, in->rank,
                                 (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                 c.pub));
    return RAD_OK;
}

extern "C" int r2d_rad_ar_twoshot_4rank_ti8(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;

    int group = 0, group_bytes = 0;
    r2d_ar_ti8_dims(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    long long floor_b = r2d_pgeti_or(a->p, a->n_p, "min_bytes", R2D_AR_WHT6_MIN_BYTES);
    if (!c.in->host && c.in->shared_host_mb && c.in->my_scratch_host != 0 &&
        c.in->host_slot_bytes >= 393216L && floor_b < 393216LL)
        floor_b = 393216LL;
    if ((long long)c.numel * c.in->esize < floor_b || c.numel % ((long)group * c.in->world))
        return r2d_rad_ar_oneshot_4rank_exact(a, s);
    /* The slot holds two wire images of one shard, each 16-byte aligned. */
    const long wire = ((c.numel / c.in->world / group) * group_bytes + 15) / 16 * 16;
    if (2 * wire > c.in->slot_bytes) return RAD_E_SCRATCH;
    if (c.nthreads % 32) return RAD_E_INVAL;

    const ArInst* in = c.in;
    /* Released after the second handshake, as in the exact two-shot. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    if (!in->host && in->my_scratch_coarse != 0) {
        R2dArCfg cfgv;
        r2d_cfg_ar(a, &cfgv);
        const long sg = c.numel / group / 4;
        const bool lane = r2d_geti_or(a, "overlap", 0) == 1;
        int nb = cfgv.nblocks > 0 ? cfgv.nblocks : (lane ? c.nblocks : 32);
        if (nb < 1) nb = 1;
        if (nb > sg) nb = (int)sg;
        if (nb > 64) nb = 64;
        R2D_TRY("ar_twoshot_4rank_ti8_coarse",
            r2d_ar_twoshot_4rank_ti8_coarse(
                in->peer_scratch_coarse[0], in->peer_scratch_coarse[1],
                in->peer_scratch_coarse[2], in->peer_flags[0], in->peer_flags[1],
                in->peer_flags[2], in->my_scratch_coarse, in->my_flags, in->my_seq,
                in->slot_bytes, c.inp, c.out, c.numel, in->dtype, in->rank,
                (long)(uintptr_t)s, nb, 512, early, early ? in->gate_ctr : 0L));
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    R2D_TRY("ar_twoshot_4rank_ti8",
        r2d_ar_twoshot_4rank_ti8(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                 in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                 in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                                 c.inp, c.out, c.numel, in->dtype, in->rank,
                                 (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                 c.pub, early, early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r2d_rad_ar_twoshot_8rank_ti8(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 8) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;

    int group = 0, group_bytes = 0;
    r2d_ar_ti8_dims(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    const long long floor_b = r2d_pgeti_or(a->p, a->n_p, "min_bytes", R2D_AR_WHT6_MIN_BYTES);
    const long n_groups = c.numel / group;
    if ((long long)c.numel * c.in->esize < floor_b || c.numel % group || n_groups < c.in->world) {
        if (c.numel > 8192L /* R2D_AR_8RANK_ONESHOT_MAX_ELEMS */ &&
            (c.numel * c.in->esize / 16) % 8 == 0 &&
            c.numel <= R2D_AR_TWOSHOT_WIDE_MAX_ELEMS) {
            return r2d_rad_ar_twoshot_8rank_exact(a, s);
        }
        return r2d_rad_ar_oneshot_8rank_exact(a, s);
    }
    const long sg = (n_groups + c.in->world - 1) / c.in->world;
    const long wire = (sg * group_bytes + 15) / 16 * 16;
    if (2 * wire > c.in->slot_bytes) return RAD_E_SCRATCH;
    if (c.nthreads % 32) return RAD_E_INVAL;

    const ArInst* in = c.in;
    R2D_TRY("ar_twoshot_8rank_ti8",
        r2d_ar_twoshot_8rank_ti8(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                 in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                                 in->peer_scratch[6],
                                 in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                 in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                                 in->peer_flags[6],
                                 in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                                 c.inp, c.out, c.numel, in->dtype, in->rank,
                                 (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                 c.pub));
    return RAD_OK;
}

/* ------------------------------------------------------------------ the fused all-reduce + norm */

enum { AL_X = 0, AL_RESID, AL_W, AL_Q, AL_SCALE, AL_OUTBF16, AL_WPOST };

extern "C" int r2d_rad_ar_ln_had_quant_i8(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;

    const RadTensor* x  = r2d_opt(a, AL_X);
    const RadTensor* rs = r2d_opt(a, AL_RESID);
    const RadTensor* w  = r2d_opt(a, AL_W);
    const RadTensor* q  = r2d_opt(a, AL_Q);
    const RadTensor* sc = r2d_opt(a, AL_SCALE);
    const RadTensor* ob = r2d_opt(a, AL_OUTBF16);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if (x->rank < 2 || q->rank < 2) return RAD_E_SHAPE;
    /* A workgroup owns whole rows and walks them with vector loads, so nothing may be pitched. */
    if (!r2d_contig(x) || !r2d_contig(q) || !r2d_contig(w) || !r2d_contig(sc))
        return RAD_E_STRIDE;
    if (rs && !r2d_contig(rs)) return RAD_E_STRIDE;
    if (ob && !r2d_contig(ob)) return RAD_E_STRIDE;

    const long long K = x->shape[x->rank - 1];
    long long M = 1;
    for (uint32_t i = 0; i + 1 < x->rank; ++i) M *= x->shape[i];
    if (M < 1 || K < 1) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;

    const long long had  = r2d_geti_or(a, "group", 0);
    const int       wire = (int)r2d_geti_or(a, "wire", 0);
    const float     eps  = (float)r2d_getf(a, "eps", 1e-6);
    const float     wadd = (float)r2d_getf(a, "wadd", 0.0);

    /* Everything the entry point throws about, checked here. */
    if (K % 16) return RAD_E_SHAPE;
    if (had < 2 || (had & (had - 1))) return RAD_E_INVAL;
    if (had != 128 && had != 256 && had != 512) return RAD_E_SHAPE;
    if (K % had) return RAD_E_SHAPE;
    if (wire != 0 && wire != 6) return RAD_E_INVAL;
    if (wire == 6) {
        int stage_bits = 0, chunk_elems = 0, chunk_bytes = 0, scale_bytes = 0;
        r2d_ar_ln_wire_dims(&stage_bits, &chunk_elems, &chunk_bytes, &scale_bytes);
        if (chunk_elems <= 0 || K % chunk_elems) return RAD_E_SHAPE;
    }

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const int overlap = r2d_geti_or(a, "overlap", 0) != 0 ? 1 : 0;
    int nthreads = cfgv.nthreads;
    if (nthreads != 128 && nthreads != 256 && nthreads != 512 && nthreads != 1024)
        return RAD_E_INVAL;
    /* The entry point clamps nblocks to M (a block owns whole rows); clamping here too keeps the
     * shim's count equal to the kernel's. */
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(M * K * 2 / 16, in->max_blocks);
    if (nblocks > (int)M) nblocks = (int)M;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;   // a tuned count under R2D_AR_MAX_BLOCKS too
    if (overlap && cfgv.nblocks <= 0 && M > 64 && nblocks > 8) nblocks = 8;
    /* LDS floor on the block count. The compressed wire stages every row a block owns, so a count
     * chosen for the push alone can exceed LDS (at K = 5120, more than two rows per block). Raise
     * the count to the kernel's floor; refuse shapes no count within the flag capacity serves.
     * Block count changes no bytes, since every reduction closes over one row. */
    const int nb_min = r2d_ar_ln_blocks_min((int)M, (int)K, (int)had, nthreads, wire);
    if (nb_min < 1 || nb_min > in->max_blocks) return RAD_E_SHAPE;
    if (nblocks < nb_min) nblocks = nb_min;

    R2D_TRY("ar_ln_had_quant_i8",
        r2d_ar_ln_had_quant_i8(in->peer_scratch[0], in->my_scratch, in->peer_flags[0],
                               in->my_flags, in->my_seq, in->slot16,
                               r2d_addr(x), r2d_addr(rs), r2d_addr(w), r2d_addr(ob),
                               r2d_addr(q), r2d_addr(sc),
                               (int)M, (int)K, (int)had, eps, wadd,
                               (long)(uintptr_t)s, nblocks, nthreads, cfgv.drain, cfgv.acq,
                               wire));
    return RAD_OK;
}

/* The fp8 counterpart: the int8 shim without the Hadamard rotation.
 *
 * `x` is inout here, unlike the int8 form (which keeps the reduced row in LDS): the reduced row is
 * stored back as the standalone all-reduce does, so other readers of `x` see the unfused pair's
 * bytes. This holds on both wires.
 *
 * `wire` is passed through: 0 for exact bf16, 6 for the rotated 6-bit payload. The architecture
 * chooses it as the standalone `all_reduce` row would (lossy wire allowed, group tiles the message,
 * size above --tp-wire-min-kb), and both ranks decide on the same T. A wire-6 chunk that would
 * straddle a row is refused as a shape. */
/* `hi8`: ar_rmsnorm_had_quant_i8g, the same with had_quant_act_i8g's quantiser on the norm's pass
 * (int8 codes, K whole 128s, no post-norm). */
static int rad_ar_rmsnorm_quant(const RadArgs* a, RadStream s, bool hi8) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;

    const RadTensor* x  = r2d_opt(a, AL_X);
    const RadTensor* rs = r2d_opt(a, AL_RESID);
    const RadTensor* w  = r2d_opt(a, AL_W);
    const RadTensor* q  = r2d_opt(a, AL_Q);
    const RadTensor* sc = r2d_opt(a, AL_SCALE);
    const RadTensor* ob = r2d_opt(a, AL_OUTBF16);
    /* ar_rmsnorm_quant_fp8's optional post-norm (Gemma 3's sandwich); ar_ln_had_quant_i8 has no
     * seventh operand, and this function serves only the fp8 op and its rotated int8 twin. */
    const RadTensor* wpo = r2d_opt(a, AL_WPOST);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if (hi8 && q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (hi8 && wpo) return RAD_E_UNSUPPORTED;
    if (!r2d_contig(w)) return RAD_E_STRIDE;
    if (wpo && (!rs || !r2d_contig(wpo) || r2d_numel(wpo) != r2d_numel(w) || wpo->dtype != w->dtype))
        return RAD_E_SHAPE;

    /* Rank 2 everywhere, as in rmsnorm_quant_fp8: a norm has a gain per channel, so flattening
     * everything after dim 0 into the row would put one gain across several heads. */
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (ob && ob->rank != 2) return RAD_E_SHAPE;
    const long long M = x->shape[0], K = x->shape[1];
    if (M < 1 || K < 1) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;
    /* A row must be whole 16B words, since a block pushes its rows as words. */
    if (K % 8) return RAD_E_SHAPE;

    /* 128, or IQ8R's 256 for the rotated int8 form (ar_rmsnorm_had_quant_iq8r). */
    const long long g0 = r2d_quant_act_fp8_group();
    const long long grp = r2d_geti_or(a, "group", g0);
    if (grp != g0 && !(hi8 && grp == R2D_I8_GROUP_WIDE)) return RAD_E_SHAPE;
    const long long nkb = (K + grp - 1) / grp;
    if (hi8 && K % grp) return RAD_E_SHAPE;
    if (r2d_numel(w) != K) return RAD_E_SHAPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (q->shape[0] != M || q->shape[1] != K) return RAD_E_SHAPE;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (ob && (ob->shape[0] != M || ob->shape[1] != K)) return RAD_E_SHAPE;
    if (rs && (rs->rank != 2 || rs->shape[0] != M || rs->shape[1] != K)) return RAD_E_SHAPE;
    /* x is the message, so it must be tight; other operands may be pitched. */
    const long long xp = r2d_row_pitch(x), qp = r2d_row_pitch(q), sp = r2d_row_pitch(sc);
    const long long yp = ob ? r2d_row_pitch(ob) : 0, rp = rs ? r2d_row_pitch(rs) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return RAD_E_STRIDE;
    if (xp != K) return RAD_E_STRIDE;

    const float eps  = (float)r2d_getf(a, "eps", 1e-6);
    const float wadd = (float)r2d_getf(a, "wadd", 0.0);
    /* Gain dtype comes from the operand, as in rmsnorm_quant_fp8's shim. */
    const int w_f32 = w->dtype == RAD_F32;

    const int wire = (int)r2d_geti_or(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;
    if (wire == 6) {
        const int ce = r2d_ar_rmsnorm_quant_fp8_chunk_elems();
        if (ce <= 0 || K % ce) return RAD_E_SHAPE;
        /* This rank's packed-half side buffer exists for every bf16 instance; missing means a
         * broken init. */
        if (!in->locpack) return RAD_E_STATE;
        if (wpo) return RAD_E_UNSUPPORTED;   // the post-norm is the exact wire's only
    }

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    /* The width is not tunable here: it decides which columns a thread accumulates into the sum of
     * squares, so it must match the standalone rmsnorm_quant_fp8, which uses r2d_act_threads(M, n)
     * (1024 up to 32 rows, 512 above). A pinned width would change the summation order, and the
     * generated text, at M = 64. Zero means the norm's width, resolved from M by the entry point.
     * The tuned block count, drain and acq change no bytes and are honoured. */
    const int nthreads = 0;
    /* One block per row, the norm's shape rather than the all-reduce's. The push saturates the
     * fabric at four blocks, but the norm serialises the rows a block owns, which costs more than
     * the saved dispatch; M is 8 to 64 at decode, a block count the fabric handles. nb_cap (24, the
     * push's number) is the wrong ceiling: at M = 64 it would serialise three rows per block.
     *
     * Cap at 256. The wire alone prefers ~64 blocks, but a 2048-row chunk at 64 gives each block 32
     * serial rows, costing several times what the wire gains; 256 is the combined knee and 512 is
     * within noise. At decode, nblocks is simply M.
     *
     * Block count changes no bytes: a block owns whole rows, the wire's 512-element chunk tiles a
     * row, and every reduction closes over one row. A tuned `nblocks` may name a smaller count; the
     * entry point refuses one whose LDS does not fit. The caps bound the flag array. */
    const int overlap = r2d_geti_or(a, "overlap", 0) != 0 ? 1 : 0;
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (nblocks > (int)M) nblocks = (int)M;
    constexpr int kNbCap = 256;
    if (nblocks > kNbCap) nblocks = kNbCap;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (overlap && cfgv.nblocks <= 0 && M > 64 && nblocks > 8) nblocks = 8;
    if (nblocks < 1) nblocks = 1;

    const int e = hi8
        ? r2d_ar_rmsnorm_had_quant_i8g(
              in->peer_scratch[0], in->my_scratch,
              in->peer_flags[0], in->my_flags, in->my_seq,
              in->slot16, r2d_addr(x), r2d_addr(rs), r2d_addr(w), r2d_addr(ob), r2d_addr(q),
              r2d_addr(sc), (int)M, (int)K, eps, wadd, w_f32,
              (int)rp, (int)yp, (int)qp, (int)sp,
              (long)(uintptr_t)s, nblocks, nthreads, cfgv.drain, cfgv.acq, wire,
              in->locpack, in->slot_bytes / 2, (int)grp)
        : r2d_ar_rmsnorm_quant_fp8(
              in->peer_scratch[0], in->my_scratch,
              in->peer_flags[0], in->my_flags, in->my_seq,
              in->slot16, r2d_addr(x), r2d_addr(rs), r2d_addr(w), r2d_addr(ob), r2d_addr(q),
              r2d_addr(sc), (int)M, (int)K, eps, wadd, w_f32,
              (int)rp, (int)yp, (int)qp, (int)sp,
              (long)(uintptr_t)s, nblocks, nthreads, cfgv.drain, cfgv.acq, wire,
              in->locpack, in->slot_bytes / 2, wpo ? r2d_addr(wpo) : 0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r2d_rad_ar_rmsnorm_quant_fp8(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant(a, s, false);
}

extern "C" int r2d_rad_ar_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant(a, s, true);
}

/* The all-reduce and the sandwich-norm junction after it, int8 out: exact `all_reduce` of `x`, then
 * `rmsnorm_quant_i8` (post-norm of the reduced x, residual add, scalar, norm and the per-row int8
 * quantiser the w4a8 skinny GEMM reads). Operands are rmsnorm_quant_i8's with `x` inout, since the
 * reduced sum lands back in it. Exact wire only; a lossy deployment keeps the standalone
 * all-reduce. Width and block count as in ar_rmsnorm_quant_fp8. */
enum { AQ8_X = 0, AQ8_RES, AQ8_W, AQ8_Q, AQ8_S, AQ8_Y, AQ8_WP, AQ8_SC };

/* The operands and their rules, the same at every width. `grp`: quant_act_i8g's grid
 * (ar_rmsnorm_quant_i8g), a scale per (row, 128 columns) and K in whole groups. */
struct ArQ8Args {
    const RadTensor *x = nullptr, *rs = nullptr, *w = nullptr, *q = nullptr, *sc = nullptr;
    const RadTensor *ob = nullptr, *wp = nullptr, *sl = nullptr;
    long long M = 0, K = 0, yp = 0, rp = 0;
};

static int ar_q8_args(const RadArgs* a, const ArInst* in, ArQ8Args* o, bool grp = false) {
    const RadTensor* x  = o->x  = r2d_opt(a, AQ8_X);
    const RadTensor* rs = o->rs = r2d_opt(a, AQ8_RES);
    const RadTensor* w  = o->w  = r2d_opt(a, AQ8_W);
    const RadTensor* q  = o->q  = r2d_opt(a, AQ8_Q);
    const RadTensor* sc = o->sc = r2d_opt(a, AQ8_S);
    const RadTensor* ob = o->ob = r2d_opt(a, AQ8_Y);
    const RadTensor* wp = o->wp = r2d_opt(a, AQ8_WP);
    const RadTensor* sl = o->sl = r2d_opt(a, AQ8_SC);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if ((wp || sl) && !rs) return RAD_E_INVAL;
    if (!r2d_contig(w) || (wp && !r2d_contig(wp))) return RAD_E_STRIDE;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32) return RAD_E_DTYPE;
    long long M = 0, K = 0;
    if (r2d_rows_of(x, &M, &K) != RAD_OK) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;
    if (K % 16 || (grp && K % 128)) return RAD_E_SHAPE;
    if (r2d_numel(w) != K || (w->dtype != RAD_F32 && w->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (wp && (r2d_numel(wp) != K || wp->dtype != w->dtype)) return RAD_E_SHAPE;
    if (sl && (r2d_numel(sl) != 1 || (sl->dtype != RAD_F32 && sl->dtype != RAD_BF16))) return RAD_E_SHAPE;
    if (r2d_numel(q) != M * K || !r2d_contig(q)) return RAD_E_SHAPE;
    if (r2d_numel(sc) != M * (grp ? K / 128 : 1) || !r2d_contig(sc)) return RAD_E_SHAPE;
    if (ob && r2d_numel(ob) != M * K) return RAD_E_SHAPE;
    if (rs && r2d_numel(rs) != M * K) return RAD_E_SHAPE;
    const long long xp = r2d_row_pitch(x), yp = ob ? r2d_row_pitch(ob) : 0, rp = rs ? r2d_row_pitch(rs) : 0;
    if (xp != K || yp < 0 || rp < 0) return RAD_E_STRIDE;   /* x is the message: tight */
    if (r2d_geti_or(a, "wire", 0) != 0) return RAD_E_INVAL;
    o->M = M; o->K = K; o->yp = yp; o->rp = rp;
    return RAD_OK;
}

static int rad_ar_rmsnorm_quant_i8(const RadArgs* a, RadStream s, bool grp) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    ArQ8Args v;
    const int arc = ar_q8_args(a, in, &v, grp);
    if (arc != RAD_OK) return arc;
    const long long M = v.M, K = v.K;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (nblocks > (int)M) nblocks = (int)M;
    if (nblocks > 256) nblocks = 256;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;
    const int e = r2d_ar_rmsnorm_quant_i8(
        in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, r2d_addr(v.x), r2d_addr(v.rs), r2d_addr(v.w), r2d_addr(v.wp), r2d_addr(v.sl),
        v.sl ? (v.sl->dtype == RAD_F32) : 0, r2d_addr(v.ob), r2d_addr(v.q), r2d_addr(v.sc), (int)M,
        (int)K, (float)r2d_getf(a, "eps", 1e-6), (float)r2d_getf(a, "wadd", 0.0),
        v.w->dtype == RAD_F32, (int)v.rp, (int)v.yp, (long)(uintptr_t)s, nblocks, cfgv.drain,
        cfgv.acq, grp ? 1 : 0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r2d_rad_ar_rmsnorm_quant_i8(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant_i8(a, s, false);
}

/* The same at quant_act_i8g's grid (rmsnorm_quant_i8g's junction): two ranks only. A four-rank
 * deployment declares it, finds no row, and issues the all-reduce apart. */
extern "C" int r2d_rad_ar_rmsnorm_quant_i8g(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant_i8(a, s, true);
}

/* The same at four ranks, on the wide family's one-shot transport (r2d_rmsnorm_quant_i8.hip's
 * ar_rmsnorm_quant_i8_wide_kernel), the one ar_hc_write_4rank rides, with the junction as its
 * epilogue. The operands and the norm's width are the two-rank form's. The block count is one per
 * row, capped by the wide family's flag array in the launcher and by the instance here. The
 * instance is the four-rank family's {rank, 4, bf16, M_hi * n} (ar_hc_wide_init), so it is a
 * standalone all_reduce band's where the two bounds agree, which is safe on one stream for the
 * reason that init gives. The plugin issues it only at one-shot heights: each rank sends three
 * times the message, which the two-shot the standalone takes above them does not. */
extern "C" int r2d_rad_ar_rmsnorm_quant_i8_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    ArQ8Args v;
    const int arc = ar_q8_args(a, in, &v);
    if (arc != RAD_OK) return arc;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)v.M;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    /* Above one-shot heights (the plugin's fold band at 5 rows and up), the `tail` axis's form:
     * the standalone two-shot over words on the blocks the standalone all_reduce would take for
     * this message (nb_for_shard), with the junction as its tail; its two counters are words of the
     * instance's zeroed sequence allocation past the landed counter (r2d_ar_seq.h). P2P only. */
    int tail_nbt = 0;
    if (r2d_cfg_ar_tail(a) && v.M >= 5 && !in->host) {
        const long words16 = (long)v.M * v.K / 8;
        tail_nbt = nb_for_shard(words16 / in->world, in->nb_cap > 24 ? 24 : in->nb_cap);
        if (tail_nbt > in->max_blocks) tail_nbt = in->max_blocks;
    }
    const long tail_ctr = in->my_seq + (2L * in->max_blocks + 8) * 4;
    /* `sp` (0 unless asked): the all-reduce split around the junction, P2P only. The host mailbox
     * runs the whole form, which leaves every byte the split one does. */
    const long long sp = r2d_geti_or(a, "sp", 0);
    if (sp < 0 || sp > 2) return RAD_E_INVAL;
    /* The junction after the last handshake is local, so either form releases there. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int e = r2d_ar_rmsnorm_quant_i8_4rank(
        in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
        in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
        in->my_scratch, in->my_flags, in->my_seq, in->slot16,
        r2d_addr(v.x), r2d_addr(v.rs), r2d_addr(v.w), r2d_addr(v.wp), r2d_addr(v.sl),
        v.sl ? (v.sl->dtype == RAD_F32) : 0, r2d_addr(v.ob), r2d_addr(v.q), r2d_addr(v.sc),
        (int)v.M, (int)v.K, (float)r2d_getf(a, "eps", 1e-6), (float)r2d_getf(a, "wadd", 0.0),
        v.w->dtype == RAD_F32, (int)v.rp, (int)v.yp, (int)in->rank, (long)(uintptr_t)s, nblocks,
        cfgv.drain, cfgv.acq, cfgv.pub, early, early ? in->gate_ctr : 0L, tail_ctr, tail_nbt,
        r2d_geti_or(a, "chain", 0) != 0 ? 1 : 0, in->host ? 0 : (int)sp);
    if (e != 0) return RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* The all-reduce with the gated residual write: `all_reduce` of `y`, then `hc_write` of the reduced
 * `y` into `h`, in one kernel. A block whose output feeds a hyper-connection write skips its own
 * collective when this runs.
 *
 * `y` is the message, pushed as 16B words, so it must be tight. The streams may be pitched; n and
 * the pitch being multiples of eight keep every write whole 16B words.
 *
 * `wire` (0 exact bf16, 6 rotated 6-bit) belongs to the op, not the message: the architecture
 * declares one op per wire and issues the one ar_wire_is_exact picks for the step, decided on both
 * ranks from the same T. A wire-6 op is 6 at every size, with no floor. */
enum { AH_Y = 0, AH_INJ, AH_H };

/* ---- ar_gather_hc_write: moe_gather, then ar_hc_write, in one kernel. Operands:
 *   [0] y_expert  [1] expert_w  [2] sorted_tok  [3] shared?  [4] shared_gate?  [5] y  [6] inj  [7] h
 * The first five are moe_gather's and the last three ar_hc_write's. `wire` is as in ar_hc_write;
 * wire 6 builds its slot table in LDS at every size and needs no scratch. */
enum { AG_YE = 0, AG_EW, AG_SORTED, AG_SH, AG_SG, AG_Y, AG_INJ, AG_H };

/* ar_gather_hc_write's operand and shape rules at every width: moe_gather's five operands,
 * ar_hc_write's three, and the inverse table's scratch. */
struct GatherHcWriteArgs {
    const RadTensor *ye = nullptr, *ew = nullptr, *so = nullptr, *sh = nullptr, *sg = nullptr;
    const RadTensor *y = nullptr, *inj = nullptr, *h = nullptr;
    long long M = 0, n = 0, hc = 0, top_k = 0, irow = 0, hrow = 0;
    long long ye_ld = 0, ew_ld = 0, sh_ld = 0, sg_ld = 0;
    int sig = 0, wire = 0;
    bool has_inv = false;
};

static int ar_gather_hc_write_args(const RadArgs* a, const ArInst* in, GatherHcWriteArgs* o) {
    const RadTensor* ye  = r2d_opt(a, AG_YE);
    const RadTensor* ew  = r2d_opt(a, AG_EW);
    const RadTensor* so  = r2d_opt(a, AG_SORTED);
    const RadTensor* sh  = r2d_opt(a, AG_SH);
    const RadTensor* sg  = r2d_opt(a, AG_SG);
    const RadTensor* y   = r2d_opt(a, AG_Y);
    const RadTensor* inj = r2d_opt(a, AG_INJ);
    const RadTensor* h   = r2d_opt(a, AG_H);
    if (!ye || !ew || !so || !y || !inj || !h) return RAD_E_INVAL;
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;
    if (y->rank != 2 || inj->rank != 2 || h->rank != 2) return RAD_E_SHAPE;
    const long long M = y->shape[0], n = y->shape[1];
    const long long hc = r2d_geti_or(a, "hc", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 0);
    if (M < 1 || n < 1 || hc < 1 || hc > 8 || top_k < 1) return RAD_E_SHAPE;
    if (M * n > in->max_numel) return RAD_E_SHAPE;
    if (n % 8) return RAD_E_SHAPE;
    if (inj->shape[0] < M || inj->shape[1] != hc) return RAD_E_SHAPE;
    if (h->shape[0] < M || h->shape[1] != hc * n) return RAD_E_SHAPE;
    if (!r2d_contig(y)) return RAD_E_STRIDE;
    const long long irow = r2d_row_pitch(inj), hrow = r2d_row_pitch(h);
    if (irow < 0 || hrow < 0) return RAD_E_STRIDE;
    if (hrow % 8) return RAD_E_ALIGN;
    if (!r2d_aligned(y->data, 16) || !r2d_aligned(h->data, 16)) return RAD_E_ALIGN;

    /* moe_gather's side: its pitches and the shared-arm pair. */
    const long long T = M * top_k;
    long long Te = 0, Mw = 0;
    const long long ye_ld = r2d_rows_pitch(ye, n, &Te);
    const long long ew_ld = r2d_rows_pitch(ew, top_k, &Mw);
    if (ye_ld < 0 || ew_ld < 0 || Te < T || Mw < M) return RAD_E_STRIDE;
    if (so->dtype != RAD_I32 || !r2d_contig(so) || r2d_numel(so) < T) return RAD_E_SHAPE;
    if (ye->dtype != RAD_BF16 || ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ye_ld % 8 || !r2d_aligned(ye->data, 16)) return RAD_E_ALIGN;
    long long sh_ld = 0, sg_ld = 0, shrows = 0, sgrows = 0;
    int sig = 0;
    if (sh) {
        if (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16) return RAD_E_DTYPE;
        sh_ld = r2d_rows_pitch(sh, n, &shrows);
        sg_ld = r2d_rows_pitch(sg, 1, &sgrows);
        if (sh_ld < 0 || sg_ld < 0 || shrows < M || sgrows < M) return RAD_E_STRIDE;
        const char* const act = r2d_gets(a, "act");
        if (act && !std::strcmp(act, "sigmoid"))  sig = 1;
        else if (act && std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    }

    const int wire = (int)r2d_geti_or(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;

    o->ye = ye; o->ew = ew; o->so = so; o->sh = sh; o->sg = sg;
    o->y = y; o->inj = inj; o->h = h;
    o->M = M; o->n = n; o->hc = hc; o->top_k = top_k; o->irow = irow; o->hrow = hrow;
    o->ye_ld = ye_ld; o->ew_ld = ew_ld; o->sh_ld = sh_ld; o->sg_ld = sg_ld;
    o->sig = sig; o->wire = wire;
    o->has_inv = a->scratch && a->scratch_bytes >= T * (long long)sizeof(int);
    return RAD_OK;
}

extern "C" int r2d_rad_ar_gather_hc_write(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    const RadTensor* const ye = g.ye;
    const RadTensor* const ew = g.ew;
    const RadTensor* const so = g.so;
    const RadTensor* const sh = g.sh;
    const RadTensor* const sg = g.sg;
    const RadTensor* const y = g.y;
    const RadTensor* const inj = g.inj;
    const RadTensor* const h = g.h;
    const long long M = g.M, n = g.n, hc = g.hc, top_k = g.top_k, irow = g.irow, hrow = g.hrow;
    const long long ye_ld = g.ye_ld, ew_ld = g.ew_ld, sh_ld = g.sh_ld, sg_ld = g.sg_ld;
    const int sig = g.sig, wire = g.wire;
    const bool has_inv = g.has_inv;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const long words16 = (long)(M * n * 2 / 16);
    if (wire == 6) {
        if (!in->locpack) return RAD_E_STATE;
        int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, R2D_AR_WHT6_NB_CAP);
        if (nblocks > in->max_blocks) nblocks = in->max_blocks;
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        const int rc = r2d_ar_hc_write_wht6(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->locpack, in->slot_bytes, in->slot_bytes / 2, r2d_addr(y), r2d_addr(inj),
            r2d_addr(h), (long)M, (long)n, (long)hc, (long)irow, (long)hrow, r2d_addr(ye),
            r2d_addr(ew), r2d_addr(so), sh ? r2d_addr(sh) : 0L, sh ? r2d_addr(sg) : 0L,
            (long)ye_ld, (long)ew_ld, (long)sh_ld, (long)sg_ld, (long)top_k, (long)sig,
            (long)(uintptr_t)s, nblocks, R2D_AR_WHT6_FUSED_THREADS, cfgv.drain, cfgv.acq,
            early, early ? in->gate_ctr : 0L);
        if (rc != 0) return RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int rc = r2d_ar_gather_hc_write(
        in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, r2d_addr(y), r2d_addr(inj), r2d_addr(h), (long)M, (long)n, (long)hc,
        (long)irow, (long)hrow, r2d_addr(ye), r2d_addr(ew), r2d_addr(so),
        sh ? r2d_addr(sh) : 0L, sh ? r2d_addr(sg) : 0L, (long)ye_ld, (long)ew_ld, (long)sh_ld,
        (long)sg_ld, (long)top_k, (long)sig, (long)(uintptr_t)s, nblocks, cfgv.nthreads,
        cfgv.drain, cfgv.acq, has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
        early ? in->gate_ctr : 0L);
    if (rc != 0) return RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Four ranks, exact wire only: r2d_rad_ar_hc_write_4rank with the gather in front, on an instance
 * from r2d_rad_ar_hc_wide_init. Issued only on steps whose write takes the exact fused form
 * (ar_exact_write_takes, arch/common/rad_fp8.h) and whose gather is a single pass. The block count
 * is the write's rule, widened by the launcher until a block's slot table fits in LDS, or, when
 * that needs more blocks and scratch is present, kept and served from the inverse table. */
extern "C" int r2d_rad_ar_gather_hc_write_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    if (g.wire != 0) return RAD_E_UNSUPPORTED;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const long words16 = (long)(g.M * g.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const bool use_host = !in->host && in->my_scratch_host != 0 &&
                          (long)(g.M * g.n * 2) <= in->host_slot_bytes;
    int nt = cfgv.nthreads;
    if (use_host && cfgv.nblocks <= 0 && words16 <= 512) {
        nblocks = 1;
        nt = 512;
    }
    const long gate = link_gate(a), early = (in->host || use_host) ? 0L : gate;
    R2dChainScope cs(r2d_geti_or(a, "chain", 0) != 0 && g.M <= 64);

    R2D_TRY("ar_gather_hc_write_4rank",
        r2d_ar_gather_hc_write_4rank(
            use_host ? in->peer_scratch_host[0] : in->peer_scratch[0],
            use_host ? in->peer_scratch_host[1] : in->peer_scratch[1],
            use_host ? in->peer_scratch_host[2] : in->peer_scratch[2],
            use_host ? in->peer_flags_host[0] : in->peer_flags[0],
            use_host ? in->peer_flags_host[1] : in->peer_flags[1],
            use_host ? in->peer_flags_host[2] : in->peer_flags[2],
            use_host ? in->my_scratch_host : in->my_scratch,
            use_host ? in->my_flags_host : in->my_flags,
            use_host ? in->my_seq_host : in->my_seq,
            use_host ? in->host_slot16 : in->slot16,
            r2d_addr(g.y), r2d_addr(g.inj), r2d_addr(g.h), (long)g.M, (long)g.n, (long)g.hc,
            (long)g.irow, (long)g.hrow, r2d_addr(g.ye), r2d_addr(g.ew), r2d_addr(g.so),
            g.sh ? r2d_addr(g.sh) : 0L, g.sh ? r2d_addr(g.sg) : 0L, (long)g.ye_ld,
            (long)g.ew_ld, (long)g.sh_ld, (long)g.sg_ld, (long)g.top_k, (long)g.sig,
            (long)in->rank, (long)(uintptr_t)s, nblocks, nt, cfgv.drain,
            use_host ? 2 : cfgv.acq,
            cfgv.pub, g.has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
            early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Inverse slot table for the exact wire's prefill form: one int per (token, slot) at the band's M.
 * The rotated wire keeps its table in LDS. */
extern "C" int64_t r2d_rad_ar_gather_hc_write_scratch(const RadArgs* a) {
    if (r2d_geti_or(a, "wire", 0) == 6) return 0;
    const long long M = r2d_geti_or(a, "M", 0), k = r2d_geti_or(a, "top_k", 0);
    return M > 0 && k > 0 ? M * k * (int64_t)sizeof(int) : 0;
}

/* ar_hc_write's operand and shape rules at every width. */
struct HcWriteArgs {
    const RadTensor* y = nullptr;
    const RadTensor* inj = nullptr;
    const RadTensor* h = nullptr;
    long long M = 0, n = 0, hc = 0, irow = 0, hrow = 0;
    int wire = 0;
};

static int ar_hc_write_args(const RadArgs* a, const ArInst* in, HcWriteArgs* o) {
    const RadTensor* y   = r2d_opt(a, AH_Y);
    const RadTensor* inj = r2d_opt(a, AH_INJ);
    const RadTensor* h   = r2d_opt(a, AH_H);
    if (!y || !inj || !h) return RAD_E_INVAL;
    if (y->rank != 2 || inj->rank != 2 || h->rank != 2) return RAD_E_SHAPE;
    const long long M = y->shape[0], n = y->shape[1];
    const long long hc = r2d_geti_or(a, "hc", 0);
    if (M < 1 || n < 1 || hc < 1 || hc > 8) return RAD_E_SHAPE;
    if (M * n > in->max_numel) return RAD_E_SHAPE;
    if (n % 8) return RAD_E_SHAPE;
    if (inj->shape[0] < M || inj->shape[1] != hc) return RAD_E_SHAPE;
    if (h->shape[0] < M || h->shape[1] != hc * n) return RAD_E_SHAPE;
    if (!r2d_contig(y)) return RAD_E_STRIDE;
    const long long irow = r2d_row_pitch(inj), hrow = r2d_row_pitch(h);
    if (irow < 0 || hrow < 0) return RAD_E_STRIDE;
    if (hrow % 8) return RAD_E_ALIGN;
    if (!r2d_aligned(y->data, 16) || !r2d_aligned(h->data, 16)) return RAD_E_ALIGN;

    const int wire = (int)r2d_geti_or(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;

    o->y = y; o->inj = inj; o->h = h;
    o->M = M; o->n = n; o->hc = hc; o->irow = irow; o->hrow = hrow;
    o->wire = wire;
    return RAD_OK;
}

extern "C" int r2d_rad_ar_hc_write(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    const RadTensor* const y = w.y;
    const RadTensor* const inj = w.inj;
    const RadTensor* const h = w.h;
    const long long M = w.M, n = w.n, hc = w.hc, irow = w.irow, hrow = w.hrow;
    const int wire = w.wire;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const long words16 = (long)(M * n * 2 / 16);
    if (wire == 6) {
        if (!in->locpack) return RAD_E_STATE;
        int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, R2D_AR_WHT6_NB_CAP);
        if (nblocks > in->max_blocks) nblocks = in->max_blocks;
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        const int rc = r2d_ar_hc_write_wht6(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->locpack, in->slot_bytes, in->slot_bytes / 2, r2d_addr(y), r2d_addr(inj),
            r2d_addr(h), (long)M, (long)n, (long)hc, (long)irow, (long)hrow, 0L, 0L, 0L, 0L, 0L,
            0L, 0L, 0L, 0L, 0L, 0L, (long)(uintptr_t)s, nblocks, R2D_AR_WHT6_FUSED_THREADS,
            cfgv.drain, cfgv.acq, early, early ? in->gate_ctr : 0L);
        if (rc != 0) return RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R2D_TRY("ar_hc_write",
        r2d_ar_hc_write(in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags,
                        in->my_seq, in->slot16, r2d_addr(y), r2d_addr(inj), r2d_addr(h),
                        (long)M, (long)n, (long)hc, (long)irow, (long)hrow, (long)(uintptr_t)s,
                        nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq, early,
                        early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Four ranks, exact wire only: the wide one-shot with the write as its epilogue. The four-rank
 * lossy wire (the ti8 two-shot) has no fused form, so `wire` 6 is refused. Any message up to the
 * instance's bound is correct here as a one-shot; the architecture issues it on decode and verify
 * steps (ar_wide_write_exact, arch/common/rad_fp8.h), since a message the standalone bands would
 * send as a two-shot costs more traffic here.
 *
 * Block count follows the plain one-shot's rule (nb_for over the whole message under nb_cap);
 * words, flags and slot match the one-shot's, so the two can share an instance. */
extern "C" int r2d_rad_ar_hc_write_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    if (w.wire != 0) return RAD_E_UNSUPPORTED;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const long words16 = (long)(w.M * w.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    /* The two-rank fused write's release, at width: the reduce and the write behind the
     * handshake are local VRAM traffic, so the kernel ends the hold once the pushes land. */
    const bool use_host = !in->host && in->my_scratch_host != 0 &&
                          (long)(w.M * w.n * 2) <= in->host_slot_bytes;
    int nt = cfgv.nthreads;
    if (use_host && cfgv.nblocks <= 0 && words16 <= 512) {
        nblocks = 1;
        nt = 512;
    }
    const long gate = link_gate(a), early = (in->host || use_host) ? 0L : gate;
    R2dChainScope cs(r2d_geti_or(a, "chain", 0) != 0 && w.M <= 64);

    R2D_TRY("ar_hc_write_4rank",
        r2d_ar_hc_write_4rank(
            use_host ? in->peer_scratch_host[0] : in->peer_scratch[0],
            use_host ? in->peer_scratch_host[1] : in->peer_scratch[1],
            use_host ? in->peer_scratch_host[2] : in->peer_scratch[2],
            use_host ? in->peer_flags_host[0] : in->peer_flags[0],
            use_host ? in->peer_flags_host[1] : in->peer_flags[1],
            use_host ? in->peer_flags_host[2] : in->peer_flags[2],
            use_host ? in->my_scratch_host : in->my_scratch,
            use_host ? in->my_flags_host : in->my_flags,
            use_host ? in->my_seq_host : in->my_seq,
            use_host ? in->host_slot16 : in->slot16,
                              r2d_addr(w.y), r2d_addr(w.inj), r2d_addr(w.h),
                              (long)w.M, (long)w.n, (long)w.hc, (long)w.irow, (long)w.hrow,
                              (long)in->rank, (long)(uintptr_t)s, nblocks, nt,
                              cfgv.drain, use_host ? 2 : cfgv.acq, cfgv.pub, early,
                              early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Launchers compiled in r2d_ar_mhc_pcn.hip (not in r2d.h since this shim is their only caller). */
extern "C" int r2d_ar_mhc_pcn_4rank_ti8(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                        long peer_flags0, long peer_flags1, long peer_flags2,
                                        long my_scratch, long my_flags, long seq_ctrs,
                                        long slot_bytes, long x, long h, long hp, long post,
                                        long ptp, long comb, long cbp, long out, long op,
                                        long pre, long pp, long pst, long xc, long xc_ld,
                                        long w, int w_f32, long y, long y_ld, int M, int n,
                                        int hc, float eps, float wadd, float mult, int rank,
                                        long stream, int nbt, int drain, int acq, int pub,
                                        long gate, long gate_ctr, long tail_ctr, int chain);
extern "C" int r2d_ar_mhc_post_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                     long peer_flags0, long peer_flags1, long peer_flags2,
                                     long my_scratch, long my_flags, long seq_ctrs,
                                     long slot_stride16, long x, long h, long hp, long post,
                                     long ptp, long comb, long cbp, long out, long op, int M,
                                     int n, int hc, int rank, long stream, int nblocks,
                                     int drain, int acq, int pub, long gate, long gate_ctr,
                                     long tail_ctr, int tail_nbt, int chain);
extern "C" int r2d_ar_mhc_post_3rank(long peer_scratch0, long peer_scratch1, long peer_flags0,
                                     long peer_flags1, long my_scratch, long my_flags,
                                     long seq_ctrs, long slot_stride16, long x, long h, long hp,
                                     long post, long ptp, long comb, long cbp, long out, long op,
                                     int M, int n, int hc, int rank, long stream, int nblocks,
                                     int drain, int acq, int pub, long gate, long gate_ctr,
                                     long tail_ctr, int tail_nbt, int chain);
extern "C" int r2d_ar_mhc_post_4rank_ti8(long peer_scratch0, long peer_scratch1,
                                         long peer_scratch2, long peer_flags0,
                                         long peer_flags1, long peer_flags2, long my_scratch,
                                         long my_flags, long seq_ctrs, long slot_bytes, long x,
                                         long h, long hp, long post, long ptp, long comb,
                                         long cbp, long out, long op, int M, int n, int hc,
                                         int rank, long stream, int nbt, int drain, int acq,
                                         int pub, long gate, long gate_ctr, long tail_ctr,
                                         int chain);

static int mhc_ti8_nbt(const R2dArCfg& cfgv, const ArInst* in, long numel, long n, long rows,
                       int* nbt_out) {
    if (in->host) return RAD_E_UNSUPPORTED;
    if (n < 128 || (n % 32) != 0) return RAD_E_SHAPE;
    int group = 0, group_bytes = 0;
    r2d_ar_ti8_dims(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    const long n_groups = numel / group;
    const long sg = (n_groups + in->world - 1) / in->world;
    const long b_off = (sg * group_bytes + 15L) & ~15L;
    if (2L * b_off > in->slot_bytes) return RAD_E_SCRATCH;
    const long words16 = numel / 8L;
    int nbt = cfgv.nblocks > 0 ? cfgv.nblocks
                               : nb_for_shard(words16 / in->world,
                                              in->nb_cap > 24 ? 24 : in->nb_cap);
    const int max_nbt = in->max_blocks - (int)rows;
    if (max_nbt < 1) return RAD_E_SHAPE;
    if (nbt > max_nbt) nbt = max_nbt;
    if (sg > 0 && (long)nbt > sg) nbt = (int)sg;
    if (nbt < 1) nbt = 1;
    *nbt_out = nbt;
    return RAD_OK;
}

static int mhc_tail_nbt(const RadArgs* a, const R2dArCfg& cfgv, const ArInst* in, long rows,
                        long n) {
    if (!r2d_cfg_ar_tail(a) || rows < 5 || rows > 32 || in->host) return 0;
    const long words16 = rows * n / 8;
    int nbt = cfgv.nblocks > 0 ? cfgv.nblocks
                               : nb_for_shard(words16 / in->world,
                                              in->nb_cap > 24 ? 24 : in->nb_cap);
    const int max_nbt = in->max_blocks - (int)rows;
    if (nbt > max_nbt) nbt = max_nbt;
    return nbt < 1 ? 0 : nbt;
}

/* Four ranks, wire 0 exact or wire 6 tiered-int8, or three ranks, wire 0: `all_reduce` of `x`
 * fused with `mhc_post_collapse_rmsnorm` (r2d_ar_mhc_pcn.hip) on an instance from
 * r2d_rad_ar_mhc_wide_init. */
extern "C" int r2d_rad_ar_mhc_post_collapse_rmsnorm(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 3 && in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 9 || !a->t) return RAD_E_INVAL;

    const long n = (long)r2d_geti_or(a, "n", 0), hc = (long)r2d_geti_or(a, "hc", 0);
    if (n <= 0 || n > 16384 || (n % 16) || hc < 2 || hc > 8) return RAD_E_SHAPE;
    if ((long)r2d_geti_or(a, "world_size", in->world) != in->world) return RAD_E_SHAPE;
    const long wire = (long)r2d_geti_or(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;
    if (const char* dt = r2d_gets(a, "dtype"))
        if (std::strcmp(dt, "bf16") != 0) return RAD_E_DTYPE;

    const RadTensor &xi = a->t[0], &h = a->t[1], &po = a->t[2], &cb = a->t[3], &o = a->t[4];
    const RadTensor &pre = a->t[5], &xc = a->t[6], &w = a->t[7], &y = a->t[8];
    if (!xi.data || !h.data || !po.data || !cb.data || !o.data || !pre.data || !xc.data ||
        !w.data || !y.data)
        return RAD_E_INVAL;
    if (xi.dtype != RAD_BF16 || h.dtype != RAD_BF16 || po.dtype != RAD_F32 || cb.dtype != RAD_F32 ||
        o.dtype != RAD_BF16 || pre.dtype != RAD_F32 || xc.dtype != RAD_BF16 || y.dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (xi.rank != 2 || xi.shape[0] < 1 || xi.shape[0] > 96) return RAD_E_SHAPE;
    const long rows = xi.shape[0];
    if (rows * n > in->max_numel) return RAD_E_SHAPE;

    auto mat = [](const RadTensor& t, uint32_t dt, long r, long c) {
        return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == r && t.shape[1] == c &&
               t.stride[1] == 1 && t.stride[0] >= c;
    };
    auto mat_s = [](const RadTensor& t, uint32_t dt, long r, long c) {
        return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == r && t.shape[1] == c;
    };
    if (!mat(xi, RAD_BF16, rows, n) || !mat(h, RAD_BF16, rows, hc * n) ||
        !mat(po, RAD_F32, rows, hc) || !mat(cb, RAD_F32, rows, hc * hc) ||
        !mat(o, RAD_BF16, rows, hc * n) || o.data == h.data || !mat_s(pre, RAD_F32, rows, hc) ||
        !mat(xc, RAD_BF16, rows, n))
        return RAD_E_SHAPE;
    if (xi.stride[0] != n) return RAD_E_STRIDE;   /* x is the message: tight [M, n] */
    if (!r2d_aligned(xi.data, 16)) return RAD_E_ALIGN;
    if (!r2d_contig(&w)) return RAD_E_STRIDE;
    if (w.dtype != RAD_F32 && w.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r2d_numel(&w) < n) return RAD_E_SHAPE;
    long long My = 0;
    const long long y_ld = r2d_rows_pitch(&y, n, &My);
    if (y_ld < 0) return RAD_E_STRIDE;
    if (My < rows) return RAD_E_SHAPE;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const long tail_ctr = in->gate_ctr + 8L * 4;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int chain = r2d_geti_or(a, "chain", 0) != 0 && r2d_chain_rows_ok(rows) ? 1 : 0;

    if (wire == 6) {
        if (in->world != 4) return RAD_E_UNSUPPORTED;
        int nbt = 0;
        const int chk = mhc_ti8_nbt(cfgv, in, rows * n, n, rows, &nbt);
        if (chk != RAD_OK) return chk;
        const int e = r2d_ar_mhc_pcn_4rank_ti8(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
            in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
            in->slot_bytes, r2d_addr(&xi), r2d_addr(&h), (long)h.stride[0], r2d_addr(&po),
            (long)po.stride[0], r2d_addr(&cb), (long)cb.stride[0], r2d_addr(&o), (long)o.stride[0],
            r2d_addr(&pre), (long)pre.stride[0], (long)pre.stride[1], r2d_addr(&xc),
            (long)xc.stride[0], r2d_addr(&w), w.dtype == RAD_F32 ? 1 : 0, r2d_addr(&y),
            (long)y_ld, (int)rows, (int)n, (int)hc, (float)r2d_getf(a, "eps", 1e-6),
            (float)r2d_getf(a, "wadd", 0.0), (float)r2d_getf(a, "mult", 1.0), (int)in->rank,
            (long)(uintptr_t)s, nbt, cfgv.drain, cfgv.acq, cfgv.pub, early,
            early ? in->gate_ctr : 0L, tail_ctr, chain);
        if (e != 0) return (e == -4 || e == -8) ? RAD_E_DEVICE : RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }

    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)rows;
    if (nblocks > (int)rows) nblocks = (int)rows;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;
    const int tail_nbt = mhc_tail_nbt(a, cfgv, in, rows, n);
    /* Payload-aware transport: a peer (device.p2p == 1) world-4 instance owns the same shared
     * pinned-host mailbox as the host instance (ar_setup sets shared_host_mb and rank 0's
     * sc_h/fl_h). A small decode-band message uses that mailbox; a prefill-sized one stays on the
     * peer scratch once it no longer fits host_slot_bytes. Pure function of the message and the
     * instance geometry, so every rank takes the same branch; the fold is unchanged. */
    const bool use_host_mb = in->shared_host_mb && in->my_scratch_host != 0 &&
                             in->world == 4 && tail_nbt == 0 &&
                             rows * n * 2 <= in->host_slot_bytes;
    /* Through the host mailbox the fold reads the peers' bytes across the link, so the launch
     * keeps the link hold and the engine releases it behind the launch (as the one-shot does). */
    const long early_x = use_host_mb ? 0L : early;
#define R2D_AMP_REST                                                                               \
        (use_host_mb ? in->my_scratch_host : in->my_scratch),                                      \
        (use_host_mb ? in->my_flags_host : in->my_flags),                                          \
        (use_host_mb ? in->my_seq_host : in->my_seq),                                              \
        (use_host_mb ? in->host_slot16 : in->slot16), r2d_addr(&xi), r2d_addr(&h), (long)h.stride[0], \
        r2d_addr(&po), (long)po.stride[0], r2d_addr(&cb), (long)cb.stride[0],                      \
        r2d_addr(&o), (long)o.stride[0], r2d_addr(&pre), (long)pre.stride[0],                      \
        (long)pre.stride[1], r2d_addr(&xc), (long)xc.stride[0], r2d_addr(&w),                      \
        w.dtype == RAD_F32 ? 1 : 0, r2d_addr(&y), (long)y_ld,                                      \
        (int)rows, (int)n, (int)hc, (float)r2d_getf(a, "eps", 1e-6),                              \
        (float)r2d_getf(a, "wadd", 0.0), (float)r2d_getf(a, "mult", 1.0),                          \
        (int)in->rank, (long)(uintptr_t)s, nblocks, cfgv.drain, cfgv.acq, cfgv.pub, early_x,       \
        early_x ? in->gate_ctr : 0L, tail_ctr, tail_nbt, chain
    const int e = in->world == 3
        ? r2d_ar_mhc_pcn_3rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_flags[0],
                               in->peer_flags[1], R2D_AMP_REST)
        : r2d_ar_mhc_pcn_4rank(use_host_mb ? in->peer_scratch_host[0] : in->peer_scratch[0],
                               use_host_mb ? in->peer_scratch_host[1] : in->peer_scratch[1],
                               use_host_mb ? in->peer_scratch_host[2] : in->peer_scratch[2],
                               use_host_mb ? in->peer_flags_host[0] : in->peer_flags[0],
                               use_host_mb ? in->peer_flags_host[1] : in->peer_flags[1],
                               use_host_mb ? in->peer_flags_host[2] : in->peer_flags[2],
                               R2D_AMP_REST);
#undef R2D_AMP_REST
    if (e != 0) return (e == -4 || e == -8) ? RAD_E_DEVICE : RAD_E_SHAPE;
    return early_x ? RAD_LINK_ENDED : RAD_OK;
}

/* Three or four ranks, wire 0 exact (or 4-rank wire 6 tiered-int8): `all_reduce` of `x` fused
 * with `mhc_post` (r2d_ar_mhc_pcn.hip) on the shared ArInst from r2d_rad_ar_mhc_wide_init. */
static int ar_mhc_post_wide_launch(const RadArgs* a, RadStream s, int expect_world) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != expect_world) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 5 || !a->t) return RAD_E_INVAL;

    const long n = (long)r2d_geti_or(a, "n", 0), hc = (long)r2d_geti_or(a, "hc", 0);
    if (n <= 0 || n > 16384 || (n % 16) != 0 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    if ((long)r2d_geti_or(a, "world_size", in->world) != in->world) return RAD_E_SHAPE;
    const long wire = (long)r2d_geti_or(a, "wire", 0);
    if (wire != 0 && (wire != 6 || expect_world != 4)) return RAD_E_INVAL;
    if (const char* dt = r2d_gets(a, "dtype"))
        if (std::strcmp(dt, "bf16") != 0) return RAD_E_DTYPE;

    const RadTensor &xi = a->t[0], &h = a->t[1], &po = a->t[2], &cb = a->t[3], &o = a->t[4];
    if (!xi.data || !h.data || !po.data || !cb.data || !o.data) return RAD_E_INVAL;
    if (xi.dtype != RAD_BF16 || h.dtype != RAD_BF16 || po.dtype != RAD_F32 ||
        cb.dtype != RAD_F32 || o.dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (xi.rank != 2 || xi.shape[0] < 1 || xi.shape[0] > 96) return RAD_E_SHAPE;
    const long rows = xi.shape[0];
    if (rows * n > in->max_numel) return RAD_E_SHAPE;

    auto mat = [](const RadTensor& t, uint32_t dt, long r, long c) {
        return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == r && t.shape[1] == c &&
               t.stride[1] == 1 && t.stride[0] >= c;
    };
    if (!mat(xi, RAD_BF16, rows, n) || !mat(h, RAD_BF16, rows, hc * n) ||
        !mat(po, RAD_F32, rows, hc) || !mat(cb, RAD_F32, rows, hc * hc) ||
        !mat(o, RAD_BF16, rows, hc * n) || o.data == h.data)
        return RAD_E_SHAPE;
    if (xi.stride[0] != n) return RAD_E_STRIDE;
    if (!r2d_aligned(xi.data, 16)) return RAD_E_ALIGN;

    R2dArCfg cfgv;
    r2d_cfg_ar(a, &cfgv);
    const long tail_ctr = in->gate_ctr + 8L * 4;
    const long gate = link_gate(a), early = (in->host || expect_world != 4) ? 0L : gate;
    const int chain = r2d_geti_or(a, "chain", 0) != 0 && r2d_chain_rows_ok(rows) ? 1 : 0;

    if (wire == 6) {
        int nbt = 0;
        const int chk = mhc_ti8_nbt(cfgv, in, rows * n, n, rows, &nbt);
        if (chk != RAD_OK) return chk;
        const int e = r2d_ar_mhc_post_4rank_ti8(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
            in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
            in->slot_bytes, r2d_addr(&xi), r2d_addr(&h), (long)h.stride[0], r2d_addr(&po),
            (long)po.stride[0], r2d_addr(&cb), (long)cb.stride[0], r2d_addr(&o), (long)o.stride[0],
            (int)rows, (int)n, (int)hc, (int)in->rank, (long)(uintptr_t)s, nbt, cfgv.drain,
            cfgv.acq, cfgv.pub, early, early ? in->gate_ctr : 0L, tail_ctr, chain);
        if (e != 0) return (e == -4 || e == -8) ? RAD_E_DEVICE : RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }

    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)rows;
    if (nblocks > (int)rows) nblocks = (int)rows;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;
    const int tail_nbt = mhc_tail_nbt(a, cfgv, in, rows, n);
    /* As in r2d_rad_ar_mhc_post_collapse_rmsnorm: the peer instance's shared pinned-host mailbox
     * carries the small decode-band message, the peer scratch the prefill-sized one. */
    const bool use_host_mb = in->shared_host_mb && in->my_scratch_host != 0 &&
                             expect_world == 4 && tail_nbt == 0 &&
                             rows * n * 2 <= in->host_slot_bytes;
    const long early_x = use_host_mb ? 0L : early;
    const int e =
        expect_world == 4
            ? r2d_ar_mhc_post_4rank(
                  use_host_mb ? in->peer_scratch_host[0] : in->peer_scratch[0],
                  use_host_mb ? in->peer_scratch_host[1] : in->peer_scratch[1],
                  use_host_mb ? in->peer_scratch_host[2] : in->peer_scratch[2],
                  use_host_mb ? in->peer_flags_host[0] : in->peer_flags[0],
                  use_host_mb ? in->peer_flags_host[1] : in->peer_flags[1],
                  use_host_mb ? in->peer_flags_host[2] : in->peer_flags[2],
                  use_host_mb ? in->my_scratch_host : in->my_scratch,
                  use_host_mb ? in->my_flags_host : in->my_flags,
                  use_host_mb ? in->my_seq_host : in->my_seq,
                  use_host_mb ? in->host_slot16 : in->slot16, r2d_addr(&xi),
                  r2d_addr(&h), (long)h.stride[0],
                  r2d_addr(&po), (long)po.stride[0], r2d_addr(&cb),
                  (long)cb.stride[0], r2d_addr(&o), (long)o.stride[0], (int)rows, (int)n,
                  (int)hc, (int)in->rank, (long)(uintptr_t)s, nblocks, cfgv.drain, cfgv.acq,
                  cfgv.pub, early_x, early_x ? in->gate_ctr : 0L, tail_ctr, tail_nbt, chain)
            : r2d_ar_mhc_post_3rank(
                  in->peer_scratch[0], in->peer_scratch[1], in->peer_flags[0], in->peer_flags[1],
                  in->my_scratch, in->my_flags, in->my_seq, in->slot16, r2d_addr(&xi),
                  r2d_addr(&h), (long)h.stride[0], r2d_addr(&po), (long)po.stride[0],
                  r2d_addr(&cb), (long)cb.stride[0], r2d_addr(&o), (long)o.stride[0],
                  (int)rows, (int)n, (int)hc, (int)in->rank, (long)(uintptr_t)s, nblocks,
                  cfgv.drain, cfgv.acq, cfgv.pub, early, early ? in->gate_ctr : 0L, tail_ctr,
                  tail_nbt, chain);
    if (e != 0) return (e == -4 || e == -8) ? RAD_E_DEVICE : RAD_E_SHAPE;
    return early_x ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r2d_rad_ar_mhc_post_3rank(const RadArgs* a, RadStream s) {
    return ar_mhc_post_wide_launch(a, s, 3);
}

extern "C" int r2d_rad_ar_mhc_post_4rank(const RadArgs* a, RadStream s) {
    return ar_mhc_post_wide_launch(a, s, 4);
}
