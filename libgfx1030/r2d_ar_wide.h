/* Derived from libr4d/r4d_ar_wide.h by the libr2d rename transform (2026-10-26);
 * see libr2d/README.md. Op schemas, row names and stored weight layouts are
 * shared with libr4d by design. Everything else in this file is libr2d's own
 * and diverges as it is measured on gfx103x. */
#pragma once
// r2d_ar_wide.h: shared transport of the wide (ws>2) all-reduce family. Every wide kernel
// (one-shot exact, two-shot exact, two-shot ti8) publishes in the 2*seq flag space (the two-shots
// add the 2s-1 half-step), advances seq_ctrs[b] once per AR (a two-shot in pieces by its piece
// count, reserving the extra flag values it publishes), and lays scratch out as 2*ws slots of
// one stride (parity x source rank). The parity is the launch's, from the parity counters in
// r2d_ar_seq.h, so seq_ctrs is 2 * R2D_AR_WIDE_MAX_BLOCKS words. The constants sizing the shared
// flag/seq/scratch set are defined only here so they cannot drift apart.
//
// The 2-rank pair is not here: it has its own flag layout (one word per block, no ws stride), an
// acquire-on-load spin and its own block ceiling.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include "r2d_ar_seq.h"
#include "r2d_ar_shards.h"

#define R2D_AR_SPIN_MAX 4000000000ULL
#define R2D_AR_WIDE_MAX_BLOCKS 64
#define R2D_AR_NB_DESIGN 16
#define R2D_AR_WIDE_MAX_PEERS 7

// Ascending peer rank throughout; rank[] maps a spin lane to its global source rank. The
// scratch word type is the one per-family difference (int4 exact wire, char ti8 wire).
template <typename S, int NPEERS>
struct R2dArWidePeers {
  S* scratch[NPEERS];
  unsigned int* flags[NPEERS];
  int rank[NPEERS];
};

/* Scalar view of a four-rank all-reduce instance for a caller that launches its own kernel on
 * the same handshake/scratch protocol (the fused connection write and read in r2d_hc_read.hip). */
struct R2dArHcWideInfo {
  long peer_scratch[3], peer_flags[3];
  long my_scratch, my_flags, my_seq, gate_ctr, slot16;
  long peer_scratch_host[3], peer_flags_host[3];
  long my_scratch_host, my_flags_host, my_seq_host;
  long host_slot_bytes, host_slot16;
  int rank, host, shared_host_mb;
};

__device__ __forceinline__ void r2d_ar_store_sys_rel(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void r2d_ar_store_sys_rlx(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int r2d_ar_load_sys_rlx(const unsigned int* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ float r2d_ar_to_f(const float& x) { return x; }
__device__ __forceinline__ float r2d_ar_to_f(const __half& x) { return __half2float(x); }
__device__ __forceinline__ float r2d_ar_to_f(const __hip_bfloat16& x) { return (float)x; }
__device__ __forceinline__ void r2d_ar_from_f(float v, float& o) { o = v; }
__device__ __forceinline__ void r2d_ar_from_f(float v, __half& o) { o = __float2half(v); }
__device__ __forceinline__ void r2d_ar_from_f(float v, __hip_bfloat16& o) { o = (__hip_bfloat16)v; }

// drain: 0 none, 1 all-thread threadfence_system, 2 single-thread (applied by the publisher
// inside the handshake), 3 s_wait_storecnt 0.
__device__ __forceinline__ void r2d_ar_drain(int drain) {
  if (drain == 1) __threadfence_system();
  else if (drain == 3) asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");  // RDNA2 vector store wait
}
// acq: 0 acquire-only fence (global_inv, no writeback half), 1 full threadfence_system,
// 2 none -- fine-grained scratch only.
__device__ __forceinline__ void r2d_ar_acquire(int acq) {
  if (acq == 1) __threadfence_system();
  else if (acq != 2) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

// Publish `val` to every peer's flag word [b][rank], then wait until each of this block's own
// words has reached or passed it (peers may be a step ahead; counters only grow). One spin lane
// per source, wrap-safe monotonic compare, never equality. Every rank publishes before it waits,
// so there is no cycle; a handshake that cannot complete traps.
//
// `tl`, when not null, takes two wall-clock stamps: when the whole block has issued and drained
// its stores, and when every peer's flag has been seen. A diagnostic: the eight-rank two-shot
// passes it only for a launch asking for its timeline (r2d_ar_tl_stamp).
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r2d_ar_handshake(const R2dArWidePeers<S, NPEERS>& peers,
                                                 unsigned int* __restrict__ my_flags, int b,
                                                 int rank, unsigned int val, int drain, int acq,
                                                 int pub, long long* tl = nullptr) {
  r2d_ar_drain(drain);
  __syncthreads();
  const int tid = threadIdx.x;
  if (tl && tid == 0) tl[0] = (long long)wall_clock64();
  const bool shared_mb = (peers.flags[0] == my_flags);
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (shared_mb) {
      unsigned int* dst_f = &my_flags[((size_t)b * WS + rank) * 16];
      if (pub) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        r2d_ar_store_sys_rlx(dst_f, val);
      } else {
        r2d_ar_store_sys_rel(dst_f, val);
      }
    } else if (pub) {
      // One system writeback for the whole publish, then relaxed stores. Per-peer release stores
      // would add writebacks that order nothing, since the flags go to different peers.
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r2d_ar_store_sys_rlx(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r2d_ar_store_sys_rel(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
  if (tid < NPEERS) {
    const unsigned int* f = shared_mb
        ? &my_flags[((size_t)b * WS + peers.rank[tid]) * 16]
        : &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(r2d_ar_load_sys_rlx(f) - val) < 0) {
      if (z >= 8) __builtin_amdgcn_s_sleep(1);
      if (++z > R2D_AR_SPIN_MAX) __builtin_trap();  // lockstep violation
    }
  }
  __syncthreads();
  if (tl && tid == 0) tl[1] = (long long)wall_clock64();
  r2d_ar_acquire(acq);
}

// The two halves of r2d_ar_handshake, for a kernel that tells its peers how far it has come before
// it needs to know how far they have (the eight-rank two-shot's split form). Publish: once this
// block's stores have drained, every peer's word [b][rank] takes `val`.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r2d_ar_publish(const R2dArWidePeers<S, NPEERS>& peers, int b,
                                               int rank, unsigned int val, int drain, int pub) {
  r2d_ar_drain(drain);
  if (drain == 0 || drain == 2) {
    __syncthreads();
  } else {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
  }
  if (threadIdx.x == 0) {
    if (drain == 2) __threadfence_system();
    const bool shared_mb = (NPEERS >= 2) && (peers.flags[0] == peers.flags[1]);
    if (shared_mb) {
      unsigned int* dst_f = &peers.flags[0][((size_t)b * WS + rank) * 16];
      if (pub) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        r2d_ar_store_sys_rlx(dst_f, val);
      } else {
        r2d_ar_store_sys_rel(dst_f, val);
      }
    } else if (pub) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r2d_ar_store_sys_rlx(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NPEERS; ++p)
        r2d_ar_store_sys_rel(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
}

// Split-kernel 4-rank barrier for coarse IPC scratch (gfx1030). AQL emits system-scope
// ACQUIRE_MEM/RELEASE_MEM around each sub-kernel, while this 1-block barrier issues one Non-Posted
// PCIe Read per peer (flushing posted BAR writes to peer VRAM before publishing flags), advances
// seq/parity on PHASE 1 in lockstep with r2d_ar_seq_take, publishes and awaits block 0's flags
// across all 3 peers, and releases the engine's link gate when a non-null `gate` is passed
// (PHASE 2 for two-shot all-reduce, PHASE 1 for coded coarse reduce-scatter).
template <int PHASE, typename S>
__device__ __forceinline__ void r2d_ar_ts4_barrier_body(const R2dArWidePeers<S, 3>& peers,
                                                        unsigned int* __restrict__ my_flags,
                                                        unsigned int* __restrict__ seq_ctrs,
                                                        int rank, long long* gate) {
  const unsigned int tid = threadIdx.x;
  if (tid < 3u) {
    unsigned int dummy = __hip_atomic_load((const unsigned int*)peers.scratch[tid],
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    asm volatile("s_waitcnt vmcnt(0)" : : "v"(dummy) : "memory");
  }
  __syncthreads();

  unsigned int val;
  if constexpr (PHASE == 1) {
    __shared__ unsigned int s_seq, s_slot;
    r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot, 1u);
    val = 2u * s_seq - 1u;
  } else {
    const unsigned int s =
        __hip_atomic_load(&seq_ctrs[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    val = 2u * s;
  }

  if (tid == 0u) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
    for (int p = 0; p < 3; ++p)
      r2d_ar_store_sys_rlx(&peers.flags[p][rank], val);
  }
  if (tid < 3u) {
    const unsigned int* f = &my_flags[peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(r2d_ar_load_sys_rlx(f) - val) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++z > R2D_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  if (gate && tid == 0u) {
    const long long w = r2d_ar_link_word(gate, 0u);
    if (w & 1) __hip_atomic_fetch_add(gate, -1LL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

// Await: wait until each of this block's words from every peer has reached `val`, then acquire
// what they published before it. `tl` as r2d_ar_handshake's, stamped on entry and on release.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r2d_ar_await(const R2dArWidePeers<S, NPEERS>& peers,
                                             unsigned int* __restrict__ my_flags, int b,
                                             unsigned int val, int acq, long long* tl = nullptr) {
  const int tid = threadIdx.x;
  const bool shared_mb = (peers.flags[0] == my_flags);
  if (tl && tid == 0) tl[0] = (long long)wall_clock64();
  if (tid < NPEERS) {
    const unsigned int* f = shared_mb
        ? &my_flags[((size_t)b * WS + peers.rank[tid]) * 16]
        : &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    while ((int)(r2d_ar_load_sys_rlx(f) - val) < 0) {
      if (z >= 8) __builtin_amdgcn_s_sleep(1);
      if (++z > R2D_AR_SPIN_MAX) __builtin_trap();  // lockstep violation
    }
  }
  if (!shared_mb && acq == 2) {
    __syncthreads();
  } else {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
  }
  if (tl && tid == 0) tl[1] = (long long)wall_clock64();
  r2d_ar_acquire(acq);
}

// The two-shot timeline (layout in r2d_ar_shards.h), one stamp of the device wall clock.
static_assert(R2D_AR_TL_BLOCKS == R2D_AR_WIDE_MAX_BLOCKS, "r2d_ar_shards.h restates the ceiling");
__device__ __forceinline__ void r2d_ar_tl_stamp(long long* tl, int i) {
  if (tl && threadIdx.x == 0) tl[i] = (long long)wall_clock64();
}

// Injects a GPU-only HSA_FENCE_SCOPE_SYSTEM GL2 writeback/invalidate barrier on raw HIP
// streams (r2d_selftest, standalone ctypes), while remaining a no-op on radiance AQL streams
// where core/device/aql.cpp already attaches kFenceAcquireSystem | kFenceReleaseSystem to t_peer.
inline void r2d_ar_hip_sys_fence(hipStream_t st) {
  using owns_fn_t = int (*)(void*);
  static owns_fn_t owns_fn =
      reinterpret_cast<owns_fn_t>(dlsym(RTLD_DEFAULT, "rad_aql_owns_stream"));
  if (owns_fn && owns_fn((void*)st)) return;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return;
  thread_local hipEvent_t evs[16]{};
  hipEvent_t ev = evs[dev];
  if (!ev) {
    if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) return;
    evs[dev] = ev;
  }
  (void)hipEventRecord(ev, st);
  (void)hipStreamWaitEvent(st, ev, 0);
}

constexpr uint8_t kR2dArFenceAgent   = 4u;       // kFenceOverridePeer (agent-scope only)
constexpr uint8_t kR2dArFenceAcqSys  = 4u | 1u;  // kFenceOverridePeer | kFenceAcquireSystem
constexpr uint8_t kR2dArFenceRelSys  = 4u | 2u;  // kFenceOverridePeer | kFenceReleaseSystem
constexpr uint8_t kR2dArFenceBothSys = 4u | 3u;  // kFenceOverridePeer | kFenceAcquireSystem | kFenceReleaseSystem

inline void r2d_ar_aql_next_fence(hipStream_t st, uint8_t mask) {
  using owns_fn_t = int (*)(void*);
  using set_fn_t  = void (*)(uint8_t);
  static owns_fn_t owns_fn =
      reinterpret_cast<owns_fn_t>(dlsym(RTLD_DEFAULT, "rad_aql_owns_stream"));
  static set_fn_t set_fn =
      reinterpret_cast<set_fn_t>(dlsym(RTLD_DEFAULT, "rad_aql_set_next_fence"));
  if (owns_fn && set_fn && owns_fn((void*)st)) set_fn(mask);
}

// RDNA2 Table 38/39 non-polluting GL2 (slc dlc = Hit-No-Allocate) helpers for coarse P2P collectives.
__device__ __forceinline__ void r2d_ar_store_nt_u4(uint4* dst, uint4 v) {
  typedef unsigned int v4u __attribute__((ext_vector_type(4)));
  const uint64_t addr = (uint64_t)(uintptr_t)dst;
  const v4u vec{v.x, v.y, v.z, v.w};
  asm volatile("global_store_dwordx4 %0, %1, off slc dlc\n" :: "v"(addr), "v"(vec) : "memory");
}

__device__ __forceinline__ void r2d_ar_store_nt_i4(int4* dst, int4 v) {
  typedef unsigned int v4u __attribute__((ext_vector_type(4)));
  const uint64_t addr = (uint64_t)(uintptr_t)dst;
  const v4u vec{(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
  asm volatile("global_store_dwordx4 %0, %1, off slc dlc\n" :: "v"(addr), "v"(vec) : "memory");
}

__device__ __forceinline__ void r2d_ar_store_nt_u1(unsigned int* dst, unsigned int v) {
  const uint64_t addr = (uint64_t)(uintptr_t)dst;
  asm volatile("global_store_dword %0, %1, off slc dlc\n" :: "v"(addr), "v"(v) : "memory");
}

__device__ __forceinline__ uint4 r2d_ar_load_nt_u4(const uint4* src) {
  typedef unsigned int v4u __attribute__((ext_vector_type(4)));
  const v4u vec = __builtin_nontemporal_load((const v4u*)src);
  return make_uint4(vec[0], vec[1], vec[2], vec[3]);
}
__device__ __forceinline__ int4 r2d_ar_load_nt_i4(const int4* src) {
  typedef int v4i __attribute__((ext_vector_type(4)));
  const v4i vec = __builtin_nontemporal_load((const v4i*)src);
  return make_int4(vec[0], vec[1], vec[2], vec[3]);
}
__device__ __forceinline__ unsigned int r2d_ar_load_nt_u1(const unsigned int* src) {
  return __builtin_nontemporal_load(src);
}

// Bumped whenever r2d_ar_ipc_free / r2d_ar_host_free releases an allocation so the thread-local
// extent cache in r2d_ar_check_extent never serves a stale entry across address reuse.
inline std::atomic<uint64_t>& r2d_ar_extent_epoch() {
  static std::atomic<uint64_t> epoch{1};
  return epoch;
}


// Host side: checks stride and grid against the real allocations. Every scratch, flag and seq
// pointer comes from hipMalloc / hipIpcOpenMemHandle, so the runtime can report its extent; a
// pointer it cannot size is refused.
inline void r2d_ar_check_extent(long p, long need, const char* prefix, const char* what) {
  struct Slot { long p = 0; long avail = -1; int dev = -1; uint64_t epoch = 0; };
  thread_local Slot cache[64];
  int dev = 0;
  (void)hipGetDevice(&dev);
  const uint64_t epoch = r2d_ar_extent_epoch().load(std::memory_order_acquire);
  Slot& s = cache[((uintptr_t)p >> 8) & 63u];
  if (s.epoch == epoch && s.dev == dev && s.p == p && s.avail >= need) return;
  hipDeviceptr_t base = nullptr;
  size_t sz = 0;
  hipError_t e = hipMemGetAddressRange(&base, &sz, (hipDeviceptr_t)(uintptr_t)p);
  if (e != hipSuccess)
    throw std::runtime_error(std::string(prefix) + ": " + what +
                             " is not an allocation the runtime can size (" +
                             hipGetErrorString(e) + ")");
  const long avail = (long)(((char*)base + sz) - (char*)(uintptr_t)p);
  if (avail < need)
    throw std::runtime_error(std::string(prefix) + ": " + what + " backs " +
                             std::to_string(avail) + " bytes from the given pointer, needs " +
                             std::to_string(need));
  s.p = p;
  s.avail = avail;
  s.dev = dev;
  s.epoch = epoch;
}
