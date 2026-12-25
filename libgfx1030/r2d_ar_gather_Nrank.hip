/* Derived from libr4d/r4d_ar_gather_Nrank.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_ar_gather_Nrank.hip: r2d_ar_gather_3rank, r2d_ar_gather_4rank, r2d_ar_gather_8rank -- one-shot P2P all-GATHER,
// 3, 4 or 8 ranks, gfx1201. WS is compile-time; the 2-rank gather has its own file, as does the
// 2-rank one-shot all-reduce.
//
// r2d_ar_gather_2rank.hip handshakes with one peer flag per block, so it serves two ranks only. The
// vocab-parallel sampler declares an all_gather whenever the vocabulary is sharded; without this
// kernel only libref's host ref_all_gather resolves at wider worlds and the serve is refused. It is
// the wide one-shot all-reduce with the reduction removed: same push, per-block handshake and
// double-buffered (parity, source) scratch, with the fp32 sum replaced by placement.
//
// The payload is (u32 token id, f32 logit) pairs, so it is moved and never summed. `dtype` only
// converts n_elem to bytes.
//
// Placement: row16 is one row of this rank's contribution in 16-byte words. r2d_g_dst_ws
// concatenates when there is one row, and otherwise interleaves rows (input [rows][row16], output
// [rows][WS][row16]) so the merge reads each position's candidates at a single row stride (see
// r2d_ar_gather_2rank.hip).
//
// The IPC helpers and the handshake live in r2d_ar_wide.h; r2d_ar_entry.hip owns the instance and
// the peer arrays.
#include "r2d.h"
#include "r2d_ar_wide.h"
#include "r2d_chain.h"
#include <cstdint>
#include <stdexcept>
#include <string>

// Peer arguments are in ascending global rank with the current rank removed; `out` is
// world_size * n_elem elements. Declared extern "C" here so the definitions below get C linkage;
// r2d_ar_entry.hip repeats the prototypes at its call site, since halo.h does not declare them.
extern "C" void r2d_ar_gather_3rank(long peer_scratch0, long peer_scratch1,
                                    long peer_flags0, long peer_flags1,
                                    long my_scratch, long my_flags, long seq_ctrs,
                                    long slot_stride16, long inp, long out, long n_elem,
                                    long dtype, long rank, long row_elems, long stream,
                                    long nblocks, long nthreads, long drain, long acq, long pub,
                                    long dpitch, long spitch);
extern "C" void r2d_ar_gather_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_flags0, long peer_flags1, long peer_flags2,
                                    long my_scratch, long my_flags, long seq_ctrs,
                                    long slot_stride16, long inp, long out, long n_elem,
                                    long dtype, long rank, long row_elems, long stream,
                                    long nblocks, long nthreads, long drain, long acq, long pub,
                                    long gate, long gate_ctr, long dpitch, long spitch, long chain);
extern "C" void r2d_ar_gather_8rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                    long peer_scratch6, long peer_flags0, long peer_flags1,
                                    long peer_flags2, long peer_flags3, long peer_flags4,
                                    long peer_flags5, long peer_flags6, long my_scratch,
                                    long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                    long out, long n_elem, long dtype, long rank, long row_elems,
                                    long stream, long nblocks, long nthreads, long drain, long acq,
                                    long pub, long dpitch, long spitch);

// Where a rank's words land: the 2-rank r2d_g_dst generalised to WS. Named differently because two
// __device__ definitions of one name in the two units would violate the ODR.
// `dp16` is the output's row pitch in words, WS * row16 when the gathered rows are tight.
__device__ __forceinline__ int r2d_g_dst_ws(int k, int row16, int n16, int who, int dp16) {
  if (row16 <= 0 || row16 >= n16) return who * n16 + k;
  const int m = k / row16, c = k - m * row16;
  return m * dp16 + who * row16 + c;
}

// Where word k of this rank's contribution is read: `sp16` is the input's row pitch in words,
// row16 when its rows are tight, more when they are a window of a wider row.
__device__ __forceinline__ int r2d_g_src_ws(int k, int row16, int n16, int sp16) {
  if (row16 <= 0 || row16 >= n16 || sp16 == row16) return k;
  const int m = k / row16, c = k - m * row16;
  return m * sp16 + c;
}

// Block b owns words [start,end) of the 16B-word space and drives its own handshake; no cross-block
// sync, as in the all-reduce.
// The body; the plain kernel and its chained form (r2d_chain.h) wrap it below. The chained form
// waits before the sequence take, so a block of the next launch on the instance never starts
// ahead of this one's; no block returns early.
template <int WS>
__device__ __forceinline__ void r2d_ar_gather_wide_body(
    const int4* __restrict__ in4, R2dArWidePeers<int4, WS - 1> peers,
    const int4* __restrict__ my_base, int4* __restrict__ out4,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int n16, int slot_stride16, int rank, int row16, int dp16, int sp16, int drain, int acq,
    int pub, long long* gate, unsigned int* gate_ctr) {
  constexpr int NPEERS = WS - 1;
  // Placement holds WS source words live per output word, so the 2x unroll spills at ws=8 (same
  // limit as the one-shot all-reduce).
  constexpr int RU = (WS <= 4) ? 2 : 1;

  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r2d_ar_link_word(gate, (unsigned int)tid);
  r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;

  // Every peer lays its scratch out identically, with one slot per source rank. Our words go into
  // the slot numbered by our rank in every peer's scratch.
  const bool shared_mb = (peers.scratch[0] == my_base);
  const size_t my_slot_off = ((size_t)parity * WS + rank) * (size_t)slot_stride16;
  if constexpr (WS == 4) {
    if (end - start <= nt) {
      const int k = start + tid;
      int4 my_val{};
      if (k < end) {
        my_val = in4[r2d_g_src_ws(k, row16, n16, sp16)];
        if (shared_mb) {
          peers.scratch[0][my_slot_off + k] = my_val;
        } else {
          peers.scratch[0][my_slot_off + k] = my_val;
          peers.scratch[1][my_slot_off + k] = my_val;
          peers.scratch[2][my_slot_off + k] = my_val;
        }
      }
      r2d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
      r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
      if (k < end) {
        const int r0 = peers.rank[0], r1 = peers.rank[1], r2 = peers.rank[2];
        const int4 p0 = my_base[((size_t)parity * 4 + r0) * (size_t)slot_stride16 + k];
        const int4 p1 = my_base[((size_t)parity * 4 + r1) * (size_t)slot_stride16 + k];
        const int4 p2 = my_base[((size_t)parity * 4 + r2) * (size_t)slot_stride16 + k];
        out4[r2d_g_dst_ws(k, row16, n16, rank, dp16)] = my_val;
        out4[r2d_g_dst_ws(k, row16, n16, r0, dp16)] = p0;
        out4[r2d_g_dst_ws(k, row16, n16, r1, dp16)] = p1;
        out4[r2d_g_dst_ws(k, row16, n16, r2, dp16)] = p2;
      }
      return;
    }
  }
  int4* ps[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    ps[p] = peers.scratch[p] + my_slot_off;

  // Push, 4x unrolled; loaded words are reused across peers so the input is read once. This rank's
  // own slice is placed after the handshake with all the others, from one src[] table.
  {
    int k = start + tid;
    if (shared_mb) {
      int4* const dst = ps[0];
      for (; k + 3 * nt < end; k += 4 * nt) {
        dst[k]          = in4[r2d_g_src_ws(k, row16, n16, sp16)];
        dst[k + nt]     = in4[r2d_g_src_ws(k + nt, row16, n16, sp16)];
        dst[k + 2 * nt] = in4[r2d_g_src_ws(k + 2 * nt, row16, n16, sp16)];
        dst[k + 3 * nt] = in4[r2d_g_src_ws(k + 3 * nt, row16, n16, sp16)];
      }
      for (; k < end; k += nt) dst[k] = in4[r2d_g_src_ws(k, row16, n16, sp16)];
    } else {
      for (; k + 3 * nt < end; k += 4 * nt) {
        const int4 v0 = in4[r2d_g_src_ws(k, row16, n16, sp16)];
        const int4 v1 = in4[r2d_g_src_ws(k + nt, row16, n16, sp16)];
        const int4 v2 = in4[r2d_g_src_ws(k + 2 * nt, row16, n16, sp16)];
        const int4 v3 = in4[r2d_g_src_ws(k + 3 * nt, row16, n16, sp16)];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
          ps[p][k] = v0; ps[p][k + nt] = v1; ps[p][k + 2 * nt] = v2; ps[p][k + 3 * nt] = v3;
        }
      }
      for (; k < end; k += nt) {
        const int4 v = in4[r2d_g_src_ws(k, row16, n16, sp16)];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
      }
    }
  }

  // Publish 2*seq to every peer's flag word [b][our rank], then wait on our own [b][source] for
  // every source. The protocol is r2d_ar_wide.h's, shared with the all-reduces on these buffers; a
  // handshake that cannot complete traps rather than pass on stale bytes.
  r2d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
  // One handshake, and the placement after it reads this card's scratch and input only: the last
  // block here ends the engine's hold, as in the one-shot all-reduce this rides beside.
  r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  // Place every rank's slice. Slot [parity][our rank] of our own scratch is never written, so, as
  // in the all-reduce, our rank's source is the input itself, read at its own pitch.
  const int4* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? in4
                         : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);
  {
    int k = start + tid;
    if (RU == 2) {
      for (; k + nt < end; k += 2 * nt) {
        const int k0 = r2d_g_src_ws(k, row16, n16, sp16), k1 = r2d_g_src_ws(k + nt, row16, n16, sp16);
#pragma unroll
        for (int r = 0; r < WS; ++r) {
          out4[r2d_g_dst_ws(k,      row16, n16, r, dp16)] = src[r][r == rank ? k0 : k];
          out4[r2d_g_dst_ws(k + nt, row16, n16, r, dp16)] = src[r][r == rank ? k1 : k + nt];
        }
      }
    }
    for (; k < end; k += nt) {
      const int k0 = r2d_g_src_ws(k, row16, n16, sp16);
#pragma unroll
      for (int r = 0; r < WS; ++r)
        out4[r2d_g_dst_ws(k, row16, n16, r, dp16)] = src[r][r == rank ? k0 : k];
    }
  }
}
template <int WS>
__global__ void r2d_ar_gather_wide_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<int4, WS - 1> peers,
    const int4* __restrict__ my_base, int4* __restrict__ out4,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int n16, int slot_stride16, int rank, int row16, int dp16, int sp16, int drain, int acq,
    int pub, long long* gate, unsigned int* gate_ctr) {
    r2d_ar_gather_wide_body<WS>(in4, peers, my_base, out4, my_flags, seq_ctrs, n16, slot_stride16,
                                rank, row16, dp16, sp16, drain, acq, pub, gate, gate_ctr);
}
template <int WS>
__global__ void r2d_r4dchain_ar_gather_wide(
    const int4* __restrict__ in4, R2dArWidePeers<int4, WS - 1> peers,
    const int4* __restrict__ my_base, int4* __restrict__ out4,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int n16, int slot_stride16, int rank, int row16, int dp16, int sp16, int drain, int acq,
    int pub, long long* gate, unsigned int* gate_ctr) {
    r2d_chain_wait();
    r2d_ar_gather_wide_body<WS>(in4, peers, my_base, out4, my_flags, seq_ctrs, n16, slot_stride16,
                                rank, row16, dp16, sp16, drain, acq, pub, gate, gate_ctr);
    r2d_chain_done();
}

// --- host side ---
// `row_elems` is the row width in elements, 0 for plain concatenation. The entry point checks it
// already; it is rechecked here because this is the half that throws.
template <int WS>
static void ar_gather_wide_launch(const long* peer_scratch, const long* peer_flags, long my_scratch,
                                  long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                  long out, long n_elem, long dtype, long rank, long row_elems,
                                  long stream_i, long nblocks, long nthreads, long drain, long acq,
                                  long pub, long gate, long gate_ctr, long dpitch, long spitch,
                                  bool chain = false) {
  constexpr int NPEERS = WS - 1;
  static_assert(NPEERS <= R2D_AR_WIDE_MAX_PEERS, "npeers exceeds the peer bundle bound");

  if (rank < 0 || rank >= WS)
    throw std::runtime_error("all_gather: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");

  const int esize = (dtype == 2) ? 4 : (dtype == 3) ? 1 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % 16 != 0) throw std::runtime_error("all_gather: n_elem*esize not 16B-aligned");
  const long n16l = nbytes / 16;
  if (n16l > (long)slot_stride16)
    throw std::runtime_error("all_gather: message (" + std::to_string(n16l) +
                             " 16B words) exceeds the per-source slot stride (" +
                             std::to_string(slot_stride16) + ")");
  const int n16 = (int)n16l;

  long rowb = (long)row_elems * esize;
  if (row_elems > 0 && (rowb % 16 != 0 || nbytes % rowb != 0))
    throw std::runtime_error("all_gather: row is not a whole number of 16B words");
  const int row16 = row_elems > 0 ? (int)(rowb / 16) : 0;
  // The output's row pitch in elements, 0 for a tight [rows][WS][row]: whole words, at least the
  // WS ranks' row (the gathered rows as the leading columns of a wider buffer).
  const long dpb = (long)dpitch * esize;
  if (dpitch > 0 && (row16 <= 0 || dpb % 16 != 0 || dpitch < (long)WS * row_elems))
    throw std::runtime_error("all_gather: the output pitch is not a whole number of 16B words "
                             "at least " + std::to_string(WS) + " rows wide");
  const int dp16 = dpitch > 0 ? (int)(dpb / 16) : WS * row16;
  // The input's row pitch in elements, 0 for tight rows: whole words, at least a row (a rank's
  // window of a wider row).
  const long spb = (long)spitch * esize;
  if (spitch > 0 && (row16 <= 0 || spb % 16 != 0 || spitch < row_elems))
    throw std::runtime_error("all_gather: the input pitch is not a whole number of 16B words "
                             "at least a row wide");
  const int sp16 = spitch > 0 ? (int)(spb / 16) : row16;

  int nb = (int)nblocks;
  if (nb < 1) nb = R2D_AR_NB_DESIGN;
  if (nb > n16) nb = n16;
  if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;

  R2dArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("all_gather: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (int4*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  // As in the all-reduce sharing this instance, check against the allocations: scratch backs 2*WS
  // slots of the stride, flags one word per (block, source rank), seq a handshake and a parity
  // word per block of capacity.
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r2d_ar_check_extent(my_scratch, slot_bytes, "all_gather", "my_scratch");
  r2d_ar_check_extent(my_flags, flag_bytes, "all_gather", "my_flags");
  r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "all_gather", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r2d_ar_check_extent(peer_scratch[i], slot_bytes, "all_gather", "peer scratch");
    r2d_ar_check_extent(peer_flags[i], flag_bytes, "all_gather", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
  if (chain) r2d_ar_aql_next_fence(st, kR2dArFenceAcqSys);
  (chain ? r2d_r4dchain_ar_gather_wide<WS> : r2d_ar_gather_wide_kernel<WS>)<<<nb, nt, 0, st>>>(
      (const int4*)inp, peers, (const int4*)my_scratch, (int4*)out, (unsigned int*)my_flags,
      (unsigned int*)seq_ctrs, n16, (int)slot_stride16, (int)rank, row16, dp16, sp16, (int)drain,
      (int)acq, (int)pub, (long long*)gate, (unsigned int*)gate_ctr);
}

/* Three ranks, e.g. Qwen3.8-Flash-Next padded to 36 heads / 3 KV heads (docs/TP3.md). */
void r2d_ar_gather_3rank(long peer_scratch0, long peer_scratch1,
                         long peer_flags0, long peer_flags1, long my_scratch,
                         long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,
                         long n_elem, long dtype, long rank, long row_elems, long stream,
                         long nblocks, long nthreads, long drain, long acq, long pub, long dpitch,
                         long spitch) {
  const long ps[2] = {peer_scratch0, peer_scratch1};
  const long pf[2] = {peer_flags0, peer_flags1};
  /* No link gate at three ranks: the row answers 1, the engine releases by barrier. */
  ar_gather_wide_launch<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                           dtype, rank, row_elems, stream, nblocks, nthreads, drain, acq, pub,
                           0L, 0L, dpitch, spitch);
}

void r2d_ar_gather_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                         long peer_flags0, long peer_flags1, long peer_flags2, long my_scratch,
                         long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,
                         long n_elem, long dtype, long rank, long row_elems, long stream,
                         long nblocks, long nthreads, long drain, long acq, long pub, long gate,
                         long gate_ctr, long dpitch, long spitch, long chain) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_gather_wide_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                           dtype, rank, row_elems, stream, nblocks, nthreads, drain, acq, pub,
                           gate, gate_ctr, dpitch, spitch, chain != 0);
}

void r2d_ar_gather_8rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                         long peer_scratch3, long peer_scratch4, long peer_scratch5,
                         long peer_scratch6, long peer_flags0, long peer_flags1, long peer_flags2,
                         long peer_flags3, long peer_flags4, long peer_flags5, long peer_flags6,
                         long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
                         long inp, long out, long n_elem, long dtype, long rank, long row_elems,
                         long stream, long nblocks, long nthreads, long drain, long acq,
                         long pub, long dpitch, long spitch) {
  const long ps[7] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3,
                      peer_scratch4, peer_scratch5, peer_scratch6};
  const long pf[7] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3,
                      peer_flags4, peer_flags5, peer_flags6};
  /* No link gate at eight ranks: the row answers 1, the engine releases by barrier. */
  ar_gather_wide_launch<8>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                           dtype, rank, row_elems, stream, nblocks, nthreads, drain, acq, pub,
                           0L, 0L, dpitch, spitch);
}

// ---- Split-kernel 4-rank coarse-scratch all-gather (gfx1030) ----
__global__ __launch_bounds__(512) void r2d_ar_gather4_push_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<int4, 3> peers,
    const unsigned int* __restrict__ seq_ctrs, int n16, int slot_stride16,
    int rank, int row16, int sp16) {
  const int parity = (int)((__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT) + 1u) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  const int end = (start + w < n16) ? (start + w) : n16;

  const int kOff[3] = {1, 3, 2};
  for (int i = 0; i < 3; ++i) {
    const int dst_rank = (rank + kOff[i]) & 3;
    const int p = (dst_rank < rank) ? dst_rank : (dst_rank - 1);
    int4* dst = peers.scratch[p] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16;
    for (int k = start + tid; k < end; k += 512)
      r2d_ar_store_nt_i4(&dst[k], r2d_ar_load_nt_i4(&in4[r2d_g_src_ws(k, row16, n16, sp16)]));
  }
}

__global__ __launch_bounds__(32) void r2d_ar_gather4_barrier_kernel(
    R2dArWidePeers<int4, 3> peers, unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs, int rank, long long* gate) {
  const unsigned int tid = threadIdx.x;
  if (tid < 3u) {
    unsigned int dummy = __hip_atomic_load((const unsigned int*)peers.scratch[tid],
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    asm volatile("s_waitcnt vmcnt(0)" : : "v"(dummy) : "memory");
  }
  __syncthreads();

  __shared__ unsigned int s_seq, s_slot;
  r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot, 1u);
  const unsigned int val = 2u * s_seq;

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

__global__ __launch_bounds__(512) void r2d_ar_gather4_place_kernel(
    const int4* __restrict__ in4, const int4* __restrict__ my_base, int4* __restrict__ out4,
    const unsigned int* __restrict__ seq_ctrs, int n16, int slot_stride16,
    int rank, int row16, int dp16, int sp16) {
  const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  const int end = (start + w < n16) ? (start + w) : n16;

  const int4* src[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    src[r] = (r == rank) ? in4
                         : (my_base + ((size_t)parity * 4 + r) * (size_t)slot_stride16);

  for (int k = start + tid; k < end; k += 512) {
    const int k0 = r2d_g_src_ws(k, row16, n16, sp16);
#pragma unroll
    for (int r = 0; r < 4; ++r)
      out4[r2d_g_dst_ws(k, row16, n16, r, dp16)] =
          (r == rank) ? src[r][k0] : r2d_ar_load_nt_i4(&src[r][k]);
  }
}

extern "C" void r2d_ar_gather_4rank_coarse(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2, long my_scratch,
    long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,
    long n_elem, long dtype, long rank, long row_elems, long stream,
    long nblocks, long gate, long dpitch, long spitch) {
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("all_gather coarse: rank out of range");
  const int esize = (dtype == 2) ? 4 : (dtype == 3) ? 1 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % 16 != 0) throw std::runtime_error("all_gather coarse: n_elem*esize not 16B-aligned");
  const long n16l = nbytes / 16;
  if (n16l > (long)slot_stride16)
    throw std::runtime_error("all_gather coarse: message exceeds slot stride");
  const int n16 = (int)n16l;

  long rowb = (long)row_elems * esize;
  if (row_elems > 0 && (rowb % 16 != 0 || nbytes % rowb != 0))
    throw std::runtime_error("all_gather coarse: row is not a whole number of 16B words");
  const int row16 = row_elems > 0 ? (int)(rowb / 16) : 0;
  const long dpb = (long)dpitch * esize;
  if (dpitch > 0 && (row16 <= 0 || dpb % 16 != 0 || dpitch < (long)WS * row_elems))
    throw std::runtime_error("all_gather coarse: bad output pitch");
  const int dp16 = dpitch > 0 ? (int)(dpb / 16) : WS * row16;
  const long spb = (long)spitch * esize;
  if (spitch > 0 && (row16 <= 0 || spb % 16 != 0 || spitch < row_elems))
    throw std::runtime_error("all_gather coarse: bad input pitch");
  const int sp16 = spitch > 0 ? (int)(spb / 16) : row16;

  int nb = (int)nblocks;
  if (nb < 1) nb = 16;
  if (nb > n16) nb = n16;
  if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;

  const long ps[NPEERS] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[NPEERS] = {peer_flags0, peer_flags1, peer_flags2};
  R2dArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i])
      throw std::runtime_error("all_gather coarse: null peer pointer");
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)WS * (long)sizeof(unsigned int);
  r2d_ar_check_extent(my_scratch, slot_bytes, "all_gather coarse", "my_scratch");
  r2d_ar_check_extent(my_flags, flag_bytes, "all_gather coarse", "my_flags");
  r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "all_gather coarse", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r2d_ar_check_extent(ps[i], slot_bytes, "all_gather coarse", "peer scratch");
    r2d_ar_check_extent(pf[i], flag_bytes, "all_gather coarse", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream;
  auto chk_launch = [&]() {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
      throw std::runtime_error(std::string("all_gather coarse: ") + hipGetErrorString(err));
  };
  r2d_ar_aql_next_fence(st, kR2dArFenceRelSys);
  r2d_ar_gather4_push_kernel<<<nb, 512, 0, st>>>(
      (const int4*)inp, peers, (const unsigned int*)seq_ctrs, n16, (int)slot_stride16,
      (int)rank, row16, sp16);
  chk_launch();
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAgent);
  r2d_ar_gather4_barrier_kernel<<<1, 32, 0, st>>>(
      peers, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)rank, (long long*)gate);
  chk_launch();
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAcqSys);
  r2d_ar_gather4_place_kernel<<<nb, 512, 0, st>>>(
      (const int4*)inp, (const int4*)my_scratch, (int4*)out,
      (const unsigned int*)seq_ctrs, n16, (int)slot_stride16, (int)rank, row16, dp16, sp16);
  chk_launch();
}

struct R2dGatherPack6 {
  const int4* in[6];
  int4* out[6];
  int off16[7];
  int nseg;
};

__global__ __launch_bounds__(512) void r2d_ar_gather4_pack_push_kernel(
    R2dGatherPack6 pk, R2dArWidePeers<int4, 3> peers,
    const unsigned int* __restrict__ seq_ctrs, int slot_stride16, int rank) {
  const int parity = (int)((__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT) + 1u) & 1u);
  const int tot16 = pk.off16[pk.nseg];
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  const int w = (tot16 + nb - 1) / nb;
  const int start = b * w;
  const int end = (start + w < tot16) ? (start + w) : tot16;

  const int kOff[3] = {1, 3, 2};
  for (int i = 0; i < 3; ++i) {
    const int dst_rank = (rank + kOff[i]) & 3;
    const int p = (dst_rank < rank) ? dst_rank : (dst_rank - 1);
    int4* dst = peers.scratch[p] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16;
    for (int s = 0; s < pk.nseg; ++s) {
      const int s0 = pk.off16[s], s1 = pk.off16[s + 1];
      const int lo = start > s0 ? start : s0;
      const int hi = end < s1 ? end : s1;
      const int4* src = pk.in[s];
      for (int k = lo + tid; k < hi; k += 512) r2d_ar_store_nt_i4(&dst[k], r2d_ar_load_nt_i4(&src[k - s0]));
    }
  }
}

__global__ __launch_bounds__(512) void r2d_ar_gather4_pack_place_kernel(
    R2dGatherPack6 pk, const int4* __restrict__ my_base,
    const unsigned int* __restrict__ seq_ctrs, int slot_stride16, int rank) {
  const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT) & 1u);
  const int tot16 = pk.off16[pk.nseg];
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  const int w = (tot16 + nb - 1) / nb;
  const int start = b * w;
  const int end = (start + w < tot16) ? (start + w) : tot16;

  const int4* pbase[4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    pbase[r] = my_base + ((size_t)parity * 4 + r) * (size_t)slot_stride16;

  for (int s = 0; s < pk.nseg; ++s) {
    const int s0 = pk.off16[s], s1 = pk.off16[s + 1];
    const int len = s1 - s0;
    const int lo = start > s0 ? start : s0;
    const int hi = end < s1 ? end : s1;
    int4* out = pk.out[s];
    const int4* in_self = pk.in[s];
    const bool self_in_place = (out + (size_t)rank * len == in_self);
    for (int k = lo + tid; k < hi; k += 512) {
      const int rel = k - s0;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (r == rank && self_in_place) continue;
        out[(size_t)r * len + rel] =
            (r == rank) ? in_self[rel] : r2d_ar_load_nt_i4(&pbase[r][k]);
      }
    }
  }
}

extern "C" void r2d_ar_gather_pack_4rank_coarse(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2, long my_scratch,
    long my_flags, long seq_ctrs, long slot_stride16,
    int nseg, const long* inp_ptrs, const long* out_ptrs, const long* nbytes_arr,
    long rank, long stream, long nblocks, long gate) {
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("all_gather_pack coarse: rank out of range");
  if (nseg < 1 || nseg > 6)
    throw std::runtime_error("all_gather_pack coarse: nseg must be 1..6");

  R2dGatherPack6 pk{};
  pk.nseg = nseg;
  pk.off16[0] = 0;
  for (int s = 0; s < nseg; ++s) {
    if (nbytes_arr[s] <= 0 || (nbytes_arr[s] % 16) != 0)
      throw std::runtime_error("all_gather_pack coarse: segment bytes must be >0 and 16B-aligned");
    pk.in[s] = (const int4*)inp_ptrs[s];
    pk.out[s] = (int4*)out_ptrs[s];
    pk.off16[s + 1] = pk.off16[s] + (int)(nbytes_arr[s] / 16);
  }
  const int tot16 = pk.off16[nseg];
  if ((long)tot16 > (long)slot_stride16)
    throw std::runtime_error("all_gather_pack coarse: packed message exceeds slot stride");

  int nb = (int)nblocks;
  if (nb < 1) nb = 16;
  if (nb > tot16) nb = tot16;
  if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;

  const long ps[NPEERS] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[NPEERS] = {peer_flags0, peer_flags1, peer_flags2};
  R2dArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i])
      throw std::runtime_error("all_gather_pack coarse: null peer pointer");
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)WS * (long)sizeof(unsigned int);
  r2d_ar_check_extent(my_scratch, slot_bytes, "all_gather_pack coarse", "my_scratch");
  r2d_ar_check_extent(my_flags, flag_bytes, "all_gather_pack coarse", "my_flags");
  r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "all_gather_pack coarse", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r2d_ar_check_extent(ps[i], slot_bytes, "all_gather_pack coarse", "peer scratch");
    r2d_ar_check_extent(pf[i], flag_bytes, "all_gather_pack coarse", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream;
  auto chk_launch = [&]() {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
      throw std::runtime_error(std::string("all_gather_pack coarse: ") + hipGetErrorString(err));
  };
  r2d_ar_aql_next_fence(st, kR2dArFenceRelSys);
  r2d_ar_gather4_pack_push_kernel<<<nb, 512, 0, st>>>(
      pk, peers, (const unsigned int*)seq_ctrs, (int)slot_stride16, (int)rank);
  chk_launch();
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAgent);
  r2d_ar_gather4_barrier_kernel<<<1, 32, 0, st>>>(
      peers, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)rank, (long long*)gate);
  chk_launch();
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAcqSys);
  r2d_ar_gather4_pack_place_kernel<<<nb, 512, 0, st>>>(
      pk, (const int4*)my_scratch, (const unsigned int*)seq_ctrs, (int)slot_stride16, (int)rank);
  chk_launch();
}
