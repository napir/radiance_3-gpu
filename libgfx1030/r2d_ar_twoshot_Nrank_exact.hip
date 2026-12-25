/* Derived from libr4d/r4d_ar_twoshot_Nrank_exact.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_ar_twoshot_Nrank_exact.hip: r2d_ar_twoshot_{3,4,8}rank_exact -- reduce-scatter +
// all-gather at 3, 4 or 8 ranks, exact bf16/fp16/fp32 wire. Per-block pipelined handshake
// instead of a grid arrival election. Sends 2*(ws-1)/ws*N bytes per rank in two hops, so it
// covers the sizes where the one-shot's (ws-1)*N send is too heavy.
//
// Shard s = a contiguous run of the message's 16-byte words, owned by rank s. Phase 1: push my
// contribution to each peer-owned shard into the owner's slot[me] region A, flag 2s-1; reduce my
// shard fp32 in ascending rank order (own contribution from the input). Phase 2: reduced words go
// to my out and every peer's slot[me] region B, flag 2s; assemble out from region B. Region A at
// 0, B at sh_max; the slot stride must hold 2*sh_max.
//
// The shard table (r2d_ar_shards.h) comes in as a kernel argument. By default it is the even
// split (the first n16 % ws shards one word longer); at 3 ranks engine residuals rarely divide (a
// 2048-wide bf16 row is 256 words). At 8 ranks it is weighted per link (r2d_ar_links.h); a rank with weight 0 owns nothing and only pushes, gathers and
// handshakes. Over both phases a rank moves N + (ws-2)*len_r each way, but phase 1 only sends
// N - len_r (receiving (ws-1)*len_r) and phase 2 the reverse, so a short shard on a slow link pays
// only as far as the phases overlap on that link (docs/GUIDE.md, 4.7). Each word is the same fp32
// fold in ascending rank order whoever owns it, so the bits match the one-shot's.
//
// At 8 ranks the message may also run in pieces (a count from the message size, r2d_ar_shards.h): each block's words split into `pieces` runs pipelined so
// piece j+1's phase 1 shares the link with piece j's phase 2. A rank with a short shard then
// sends and receives at once instead of one direction per phase.
//
// Also at 8 ranks, two more forms of the same work, chosen by the `form` launch parameter to time
// a board (the engine runs lockstep, r2d_ar_entry.hip):
//  * ring sends the first hop to the peers in ring order from rank + 1 instead of ascending, so
//    no card receives from all seven at once, as the lowest rank does when every sender starts
//    at its lowest peer;
//  * split also replaces the one handshake a step, which waits for every peer to finish the whole
//    step, by a flag after each half (the first hop of the next piece, the reduce of this one),
//    each awaited only before its data is read: before reducing piece j the peers' first hop of
//    j, before assembling j their reduce of j. A rank whose own half is done goes on with the
//    next piece's first hop while a slower one still reduces, so the links run at their own pace
//    instead of in lockstep. 2 * pieces + 1 flag values, pieces + 1 steps reserved.
// The words, their owners and their folds are the lockstep form's, so the bits are too.
//
// Shares the wide family's flag/seq/scratch set (r2d_ar_wide.h): it publishes in the 2*seq flag
// space plus the 2s-1 half-step (with pieces: pieces+1 values from 2s-1 on, after reserving one
// step a piece), so one buffer set can carry any mix of one-shot and two-shot launches. The slot
// stride must hold the largest requirement in the mix.
#include "r2d.h"
#include "r2d_ar_wide.h"
#include "r2d_ar_shards.h"
#include "r2d_chain.h"
#include "r2d_ar_twoshot_4rank_coded_u4.h"
#include <stdexcept>
#include <string>

static_assert(R2D_AR_TL_WORDS >= 4 + 2 * R2D_AR_TS_MAX_PIECES,
              "a timeline holds the start, a stamp pair a handshake and the end");

template <int WS>
struct R2dArShardOff {
  int off[WS + 1];
  int sh_max;
};

// PIECED false fixes pieces at 1, so the unpipelined launch keeps the straight-line kernel.
// CHAIN: the chained form's wait (before the sequence take, so a block of the next launch on the
// instance never starts ahead of this one's) and add (r2d_chain.h); no block returns early.
template <typename T, int LANES, int WS, bool PIECED, int FORM, bool CHAIN, bool HOST_BCAST = false>
__device__ __forceinline__ void r2d_ar_twoshot_wide_exact_body(
    const int4* __restrict__ in4, R2dArWidePeers<int4, WS - 1> peers,
    int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs, R2dArShardOff<WS> sh,
    int slot_stride16, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr, int pieces_arg, long long* tl_all) {
  if (CHAIN) r2d_chain_wait();
  constexpr int NPEERS = WS - 1;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r2d_ar_link_word(gate, (unsigned int)tid);
  // device-resident, replay-safe; `pieces` steps reserve the 2*pieces flag values this launch uses
  // (the split form publishes 2 * pieces + 1 and reserves one step more)
  r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot,
                  (unsigned int)(FORM == R2D_AR8_FORM_SPLIT ? pieces + 1 : pieces));
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;
  // the split form awaits 2 * pieces times, which the timeline holds up to 8 pieces
  long long* const tl = tl_all && (FORM != R2D_AR8_FORM_SPLIT || 4 * pieces + 2 <= R2D_AR_TL_WORDS)
                            ? tl_all + (size_t)b * R2D_AR_TL_WORDS : nullptr;
  r2d_ar_tl_stamp(tl, 0);

  const int sh_max = sh.sh_max;
#define R2D_TS_OFF(s) (sh.off[s])
#define R2D_TS_LEN(s) (sh.off[(s) + 1] - sh.off[s])

  const int w = (sh_max + nb - 1) / nb;    // block b owns words [w0,w1) of the SHARD space
  const int w0 = b * w;
  int w1 = w0 + w; if (w1 > sh_max) w1 = sh_max;
  const int pw = (w + pieces - 1) / pieces;  // piece j of the block: [w0 + j*pw, +pw) within w1

  // region A of my slot in every peer's scratch (B sits at +sh_max)
  int4* pa[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pa[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;

  const int4* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? (in4 + (size_t)R2D_TS_OFF(rank))
                         : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);
  int4* my_out = out4 + (size_t)R2D_TS_OFF(rank);

  // phase 1: my contribution to each peer-owned shard -> owner's region A
  auto push1 = [&](int j) {
    const int p0 = w0 + j * pw, p1 = p0 + pw < w1 ? p0 + pw : w1;
    for (int i = 0; i < NPEERS; ++i) {
      const int p = FORM == R2D_AR8_FORM_LOCKSTEP ? i : (i + rank) % NPEERS;
      const int owner = peers.rank[p];
      const int4* s1 = in4 + (size_t)R2D_TS_OFF(owner);
      int4* dst = pa[p];
      const int lim = p1 < R2D_TS_LEN(owner) ? p1 : R2D_TS_LEN(owner);
      for (int k = p0 + tid; k < lim; k += nt) dst[k] = s1[k];
    }
  };
  // reduce my shard (fp32, ascending rank, own contribution from the input) fused with the phase-2
  // push: the reduced word goes to my out and every peer's region B in the same pass
  auto reduce2 = [&](int j) {
    const int p0 = w0 + j * pw, p1 = p0 + pw < w1 ? p0 + pw : w1;
    const int my_lim = p1 < R2D_TS_LEN(rank) ? p1 : R2D_TS_LEN(rank);
    for (int k = p0 + tid; k < my_lim; k += nt) {
      float acc[LANES];
#pragma unroll
      for (int l = 0; l < LANES; ++l) acc[l] = 0.0f;
#pragma unroll
      for (int r = 0; r < WS; ++r) {
        const int4 v = src[r][k];
        const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
        for (int l = 0; l < LANES; ++l) acc[l] += r2d_ar_to_f(pv[l]);
      }
      int4 o;
      T* po = reinterpret_cast<T*>(&o);
#pragma unroll
      for (int l = 0; l < LANES; ++l) r2d_ar_from_f(acc[l], po[l]);
      my_out[k] = o;
      if constexpr (HOST_BCAST) {
        my_base[((size_t)parity * WS + rank) * (size_t)slot_stride16 + sh_max + k] = o;
      } else {
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;  // region B
      }
    }
  };
  // every peer-owned shard from my region B copies
  auto assemble = [&](int j) {
    const int p0 = w0 + j * pw, p1 = p0 + pw < w1 ? p0 + pw : w1;
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int4* srcB = HOST_BCAST
          ? (peers.scratch[p] + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max)
          : (my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max);
      int4* dst = out4 + (size_t)R2D_TS_OFF(owner);
      const int lim = p1 < R2D_TS_LEN(owner) ? p1 : R2D_TS_LEN(owner);
      for (int k = p0 + tid; k < lim; k += nt) dst[k] = srcB[k];
    }
  };

  /* Pieces run as a pipeline so both directions of a link carry bytes at once: step j pushes
   * piece j+1's phase 1 and piece j's phase 2. One flag word per (block, source) is a monotone
   * counter, so a step's single handshake (v0 + 1 + j) also vouches for every earlier one. A rank
   * owning little sends nearly all its bytes in phase 1 and receives them in phase 2; without the
   * overlap one direction idles in each phase. With one piece the sequence is push, flag 2s-1,
   * reduce, flag 2s, assemble. A word is touched by the same thread in all three steps, which keeps
   * the in-place form safe. */
  if constexpr (FORM != R2D_AR8_FORM_SPLIT) {
    push1(0);
    r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub, tl ? tl + 1 : nullptr);
    for (int j = 0; j < pieces; ++j) {
      if (j + 1 < pieces) push1(j + 1);
      reduce2(j);
      if (j > 0) assemble(j - 1);
      r2d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub,
                           tl ? tl + 3 + 2 * j : nullptr);
    }
    /* The hold ends after the last handshake, not the first: the reduce is fused with the phase-2
     * push (every reduced word goes to each peer's region B), so until then the link still carries
     * this launch's phase-2 bytes. Here every phase-1 and phase-2 remote store has retired behind
     * its flag store and every peer's pushes to this rank have been waited on; only the local
     * assemble of the last piece is left (r2d_ar_seq.h). */
    r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
    assemble(pieces - 1);
    if (tl) {
      __syncthreads();
      r2d_ar_tl_stamp(tl, 3 + 2 * pieces);
    }
  } else {
    /* The same steps with a flag after each half. Published in program order on one monotone
     * word: first hop of piece 0 at v0, of piece j + 1 at v0 + 2j + 1, the reduce of piece j at
     * v0 + 2j + 2; so "peer's first hop of j done" is the word at v0 (j = 0) or v0 + 2j - 1, and
     * "peer's reduce of j done" at v0 + 2j + 2. A launch completes only after every peer has
     * published its last reduce, which it does inside this launch, so the slot parity argument
     * of the lockstep form holds unchanged (r2d_ar_seq.h). */
    int n = 0;
    auto tlp = [&]() { long long* p = tl ? tl + 1 + 2 * n : nullptr; ++n; return p; };
    push1(0);
    r2d_ar_publish<WS>(peers, b, rank, v0, drain, pub);
    for (int j = 0; j < pieces; ++j) {
      if (j + 1 < pieces) {
        push1(j + 1);
        r2d_ar_publish<WS>(peers, b, rank, v0 + 2u * (unsigned int)j + 1u, drain, pub);
      }
      r2d_ar_await<WS>(peers, my_flags, b, j == 0 ? v0 : v0 + 2u * (unsigned int)j - 1u, acq,
                       tlp());
      reduce2(j);
      r2d_ar_publish<WS>(peers, b, rank, v0 + 2u * (unsigned int)j + 2u, drain, pub);
      if (j > 0) {
        r2d_ar_await<WS>(peers, my_flags, b, v0 + 2u * (unsigned int)j, acq, tlp());
        assemble(j - 1);
      }
    }
    r2d_ar_await<WS>(peers, my_flags, b, v0 + 2u * (unsigned int)pieces, acq, tlp());
    r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
    assemble(pieces - 1);
    if (tl) {
      __syncthreads();
      r2d_ar_tl_stamp(tl, 1 + 2 * n);
    }
  }
#undef R2D_TS_OFF
#undef R2D_TS_LEN
  if (CHAIN) r2d_chain_done();
}

#define R2D_ARTS_PARAMS const int4* __restrict__ in4, R2dArWidePeers<int4, WS - 1> peers,       \
    int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,                            \
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs, R2dArShardOff<WS> sh,         \
    int slot_stride16, int rank, int drain, int acq, int pub, long long* gate,                  \
    unsigned int* gate_ctr, int pieces_arg, long long* tl_all
#define R2D_ARTS_ARGS in4, peers, my_base, my_flags, out4, seq_ctrs, sh, slot_stride16, rank,    \
    drain, acq, pub, gate, gate_ctr, pieces_arg, tl_all
template <typename T, int LANES, int WS, bool PIECED, int FORM, bool HOST_BCAST = false>
__global__ void r2d_ar_twoshot_wide_exact_kernel(R2D_ARTS_PARAMS) {
  r2d_ar_twoshot_wide_exact_body<T, LANES, WS, PIECED, FORM, false, HOST_BCAST>(R2D_ARTS_ARGS);
}
template <typename T, int LANES, int WS, bool PIECED, int FORM, bool HOST_BCAST = false>
__global__ void r2d_r4dchain_ar_twoshot_wide_exact(R2D_ARTS_PARAMS) {
  r2d_ar_twoshot_wide_exact_body<T, LANES, WS, PIECED, FORM, true, HOST_BCAST>(R2D_ARTS_ARGS);
}
#undef R2D_ARTS_ARGS
#undef R2D_ARTS_PARAMS

// --- host side ---
template <int WS>
static void ar_twoshot_launch(const long* peer_scratch, const long* peer_flags, long my_scratch,
                              long my_flags, long seq_ctrs, long slot_stride16, long inp,
                              long out, long n_elem, long dtype, long rank, long stream_i,
                              long nblocks, long nthreads, long drain, long acq, long pub,
                              long gate, long gate_ctr, const int* shard_weights,
                              long pieces, long timeline, long form, bool chain = false,
                              bool host_bcast = false) {
  constexpr int NPEERS = WS - 1;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("all_reduce: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");
  const int esize = (dtype == 2) ? 4 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % 16 != 0) throw std::runtime_error("all_reduce: n_elem*esize not 16B-aligned");
  if (n_elem > R2D_AR_TWOSHOT_WIDE_MAX_ELEMS)
    throw std::runtime_error("all_reduce: n_elem " + std::to_string(n_elem) +
                             " exceeds the twoshot band (" +
                             std::to_string(R2D_AR_TWOSHOT_WIDE_MAX_ELEMS) +
                             " elems); use the fallback path");
  const long n16 = nbytes / 16;
  if (!shard_weights && n16 < WS)
    throw std::runtime_error("all_reduce: message (" + std::to_string(n16) +
                             " 16B words) is shorter than one word a rank");
  if (n16 < 1) throw std::runtime_error("all_reduce: empty message");
  if (shard_weights) {
    long wsum = 0;
    for (int s = 0; s < WS; ++s) {
      if (shard_weights[s] < 0 || shard_weights[s] > R2D_AR_SHARD_WEIGHT_MAX)
        throw std::runtime_error("all_reduce: shard weight out of range");
      wsum += shard_weights[s];
    }
    if (wsum <= 0) throw std::runtime_error("all_reduce: shard weights sum to zero");
  }
  long off[WS + 1];
  const long sh_max = r2d_ar_shard_table(n16, WS, shard_weights, off);
  R2dArShardOff<WS> sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sh_max;
  // regions A and B each hold the longest shard
  if (2 * sh_max > (long)slot_stride16)
    throw std::runtime_error("all_reduce: shard (" + std::to_string(sh_max) +
                             " 16B words) needs 2x inside the per-source slot stride (" +
                             std::to_string(slot_stride16) + ")");

  int nb = (int)nblocks;
  if (nb < 1) nb = R2D_AR_NB_DESIGN;
  if (nb > sh_max) nb = (int)sh_max;
  if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;
  if (pieces < 1 || pieces > R2D_AR_TS_MAX_PIECES)
    throw std::runtime_error("all_reduce: pieces " + std::to_string(pieces) + " outside 1.." +
                             std::to_string((int)R2D_AR_TS_MAX_PIECES));
  if (form < R2D_AR8_FORM_LOCKSTEP || form > R2D_AR8_FORM_SPLIT ||
      (WS != 8 && form != R2D_AR8_FORM_LOCKSTEP))
    throw std::runtime_error("all_reduce: form " + std::to_string(form) + " at " +
                             std::to_string(WS) + " ranks (ring and split are eight-rank forms)");
  // a block's share of the longest shard bounds the pieces worth a handshake each
  const long words_a_block = (sh_max + nb - 1) / nb;
  const int np = (int)(pieces < words_a_block ? pieces : words_a_block);

  R2dArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("all_reduce: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (int4*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  // Checked against the allocations: scratch backs 2*WS slots of the stride, flags one word per
  // (block, source rank), seq a handshake and a parity word per block of capacity (r2d_ar_seq.h).
  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r2d_ar_check_extent(my_scratch, slot_bytes, "all_reduce", "my_scratch");
  r2d_ar_check_extent(my_flags, flag_bytes, "all_reduce", "my_flags");
  r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "all_reduce", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r2d_ar_check_extent(peer_scratch[i], slot_bytes, "all_reduce", "peer scratch");
    r2d_ar_check_extent(peer_flags[i], flag_bytes, "all_reduce", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
#define R2D_AR_TS_LAUNCH_FB(T, LN, P, F, HB)                                           \
  (chain ? r2d_r4dchain_ar_twoshot_wide_exact<T, LN, WS, P, F, HB>                     \
         : r2d_ar_twoshot_wide_exact_kernel<T, LN, WS, P, F, HB>)<<<nb, nt, 0, st>>>(  \
      (const int4*)inp, peers, (int4*)my_scratch, (unsigned int*)my_flags,             \
      (int4*)out, (unsigned int*)seq_ctrs, sh, (int)slot_stride16,                    \
      (int)rank, (int)drain, (int)acq, (int)pub, (long long*)gate,                    \
      (unsigned int*)gate_ctr, np, (long long*)timeline)
#define R2D_AR_TS_LAUNCH_F(T, LN, P, F)                                                \
  do {                                                                                 \
    if constexpr (WS == 4) {                                                           \
      if (host_bcast) R2D_AR_TS_LAUNCH_FB(T, LN, P, F, true);                          \
      else R2D_AR_TS_LAUNCH_FB(T, LN, P, F, false);                                    \
    } else {                                                                           \
      R2D_AR_TS_LAUNCH_FB(T, LN, P, F, false);                                         \
    }                                                                                  \
  } while (0)
#define R2D_AR_TS_LAUNCH_P(T, LN, P)                                                  \
  do {                                                                                \
    if constexpr (WS == 8) {                                                          \
      if (form == R2D_AR8_FORM_RING)                                                  \
        R2D_AR_TS_LAUNCH_F(T, LN, P, R2D_AR8_FORM_RING);                              \
      else if (form == R2D_AR8_FORM_SPLIT)                                            \
        R2D_AR_TS_LAUNCH_F(T, LN, P, R2D_AR8_FORM_SPLIT);                             \
      else                                                                            \
        R2D_AR_TS_LAUNCH_F(T, LN, P, R2D_AR8_FORM_LOCKSTEP);                          \
    } else {                                                                          \
      R2D_AR_TS_LAUNCH_F(T, LN, P, R2D_AR8_FORM_LOCKSTEP);                            \
    }                                                                                 \
  } while (0)
#define R2D_AR_TS_LAUNCH(T, LN)                                                       \
  do {                                                                                \
    if (np > 1) R2D_AR_TS_LAUNCH_P(T, LN, true);                                      \
    else R2D_AR_TS_LAUNCH_P(T, LN, false);                                            \
  } while (0)
  if (dtype == 0) R2D_AR_TS_LAUNCH(__hip_bfloat16, 8);
  else if (dtype == 1) R2D_AR_TS_LAUNCH(__half, 8);
  else if (dtype == 2) R2D_AR_TS_LAUNCH(float, 4);
  else throw std::runtime_error("all_reduce: bad dtype");
#undef R2D_AR_TS_LAUNCH
#undef R2D_AR_TS_LAUNCH_P
#undef R2D_AR_TS_LAUNCH_F
#undef R2D_AR_TS_LAUNCH_FB
}

void r2d_ar_twoshot_3rank_exact(long peer_scratch0, long peer_scratch1, long peer_flags0,
                                long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                                long slot_stride16, long inp, long out, long n_elem, long dtype,
                                long rank, long stream, long nblocks, long nthreads, long drain,
                                long acq, long pub) {
  const long ps[2] = {peer_scratch0, peer_scratch1};
  const long pf[2] = {peer_flags0, peer_flags1};
  /* No link gate at three ranks: the row answers 1, the engine releases by barrier. */
  ar_twoshot_launch<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                       dtype, rank, stream, nblocks, nthreads, drain, acq, pub, 0L, 0L, nullptr,
                       1L, 0L, 0L);
}

void r2d_ar_twoshot_4rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_flags0, long peer_flags1, long peer_flags2,
                                long my_scratch, long my_flags, long seq_ctrs,
                                long slot_stride16, long inp, long out, long n_elem, long dtype,
                                long rank, long stream, long nblocks, long nthreads, long drain,
                                long acq, long pub, long gate, long gate_ctr, long chain,
                                const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_twoshot_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                       dtype, rank, stream, nblocks, nthreads, drain, acq, pub, gate, gate_ctr,
                       shard_weights, pieces, 0L, 0L, chain != 0);
}

extern "C" void r2d_ar_twoshot_4rank_exact_host(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs,
    long slot_stride16, long inp, long out, long n_elem, long dtype,
    long rank, long stream, long nblocks, long nthreads, long drain,
    long acq, long pub, long gate, long gate_ctr, long chain,
    const int* shard_weights, long pieces) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  ar_twoshot_launch<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                       dtype, rank, stream, nblocks, nthreads, drain, acq, pub, gate, gate_ctr,
                       shard_weights, pieces, 0L, 0L, chain != 0, true);
}

// ---- Split-kernel 4-rank coarse-scratch two-shot exact (gfx1030) ----
__global__ __launch_bounds__(512) void r2d_ar_ts4_exact_push1_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<int4, 3> peers,
    const unsigned int* __restrict__ seq_ctrs, int sh, int slot_stride16, int rank) {
  const int parity = (int)((__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT) + 1u) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  const int w = (sh + nb - 1) / nb;
  const int w0 = (b * w < sh) ? (b * w) : sh;
  const int w1 = (w0 + w < sh) ? (w0 + w) : sh;
  for (int step = 1; step <= 3; ++step) {
    const int owner = rank ^ step;
    const int p = (owner < rank) ? owner : (owner - 1);
    const int4* s1 = in4 + (size_t)owner * sh;
    int4* dst = peers.scratch[p] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16;
    for (int k = w0 + tid; k < w1; k += 512) r2d_ar_store_nt_i4(&dst[k], s1[k]);
  }
}

__global__ __launch_bounds__(32) void r2d_ar_ts4_exact_barrier1_kernel(
    R2dArWidePeers<int4, 3> peers, unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs, int rank, long long* gate = nullptr) {
  r2d_ar_ts4_barrier_body<1>(peers, my_flags, seq_ctrs, rank, gate);
}

template <typename T, int LANES>
__global__ __launch_bounds__(512) void r2d_ar_ts4_exact_reduce_push2_kernel(
    const int4* __restrict__ in4, R2dArWidePeers<int4, 3> peers,
    const int4* __restrict__ my_base, int4* __restrict__ out4,
    const unsigned int* __restrict__ seq_ctrs, int sh, int slot_stride16, int rank) {
  const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  const int w = (sh + nb - 1) / nb;
  const int w0 = (b * w < sh) ? (b * w) : sh;
  const int w1 = (w0 + w < sh) ? (w0 + w) : sh;

  const int4* src[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    src[r] = (r == rank) ? (in4 + (size_t)rank * sh)
                         : (my_base + ((size_t)parity * 4 + r) * (size_t)slot_stride16);
  }
  int4* my_out = out4 + (size_t)rank * sh;
  __shared__ int4 s_out[512];

  for (int k0 = w0; k0 < w1; k0 += 512) {
    const int cnt = (w1 - k0 < 512) ? (w1 - k0) : 512;
    if (tid < cnt) {
      const int k = k0 + tid;
      float acc[LANES];
#pragma unroll
      for (int l = 0; l < LANES; ++l) acc[l] = 0.0f;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int4 v = (r == rank) ? src[r][k] : r2d_ar_load_nt_i4(&src[r][k]);
        const T* pv = reinterpret_cast<const T*>(&v);
#pragma unroll
        for (int l = 0; l < LANES; ++l) acc[l] += r2d_ar_to_f(pv[l]);
      }
      int4 o;
      T* po = reinterpret_cast<T*>(&o);
#pragma unroll
      for (int l = 0; l < LANES; ++l) r2d_ar_from_f(acc[l], po[l]);
      my_out[k] = o;
      s_out[tid] = o;
    }
    __syncthreads();
    for (int step = 1; step <= 3; ++step) {
      const int dst_rank = rank ^ step;
      const int p = (dst_rank < rank) ? dst_rank : (dst_rank - 1);
      int4* dstB = peers.scratch[p] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16 + sh;
      if (tid < cnt) r2d_ar_store_nt_i4(&dstB[k0 + tid], s_out[tid]);
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(32) void r2d_ar_ts4_exact_barrier2_kernel(
    R2dArWidePeers<int4, 3> peers, unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs, int rank, long long* gate) {
  r2d_ar_ts4_barrier_body<2>(peers, my_flags, seq_ctrs, rank, gate);
}

__global__ __launch_bounds__(512) void r2d_ar_ts4_exact_assemble_kernel(
    const int4* __restrict__ my_base, int4* __restrict__ out4,
    const unsigned int* __restrict__ seq_ctrs, int sh, int slot_stride16, int rank) {
  const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT) & 1u);
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
  const int w = (sh + nb - 1) / nb;
  const int w0 = (b * w < sh) ? (b * w) : sh;
  const int w1 = (w0 + w < sh) ? (w0 + w) : sh;
  for (int step = 1; step <= 3; ++step) {
    const int owner = rank ^ step;
    const int4* srcB =
        my_base + ((size_t)parity * 4 + owner) * (size_t)slot_stride16 + sh;
    int4* dst = out4 + (size_t)owner * sh;
    for (int k = w0 + tid; k < w1; k += 512) dst[k] = r2d_ar_load_nt_i4(&srcB[k]);
  }
}

void r2d_ar_twoshot_4rank_exact_coarse(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                       long peer_flags0, long peer_flags1, long peer_flags2,
                                       long my_scratch, long my_flags, long seq_ctrs,
                                       long slot_stride16, long inp, long out, long n_elem,
                                       long dtype, long rank, long stream, long nblocks,
                                       long nthreads, long gate, long gate_ctr) {
  (void)gate_ctr;
  (void)nthreads;
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("all_reduce coarse: rank out of range");
  if (dtype != 0 && dtype != 1 && dtype != 2)
    throw std::runtime_error("all_reduce coarse: bad dtype");
  const int esize = (dtype == 2) ? 4 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % (16L * WS) != 0)
    throw std::runtime_error("all_reduce coarse: n_elem*esize must shard evenly in 16B words");
  if (n_elem > R2D_AR_TWOSHOT_WIDE_MAX_ELEMS)
    throw std::runtime_error("all_reduce coarse: n_elem exceeds twoshot band");
  const long n16 = nbytes / 16;
  const int sh = (int)(n16 / WS);
  if (sh < 1) throw std::runtime_error("all_reduce coarse: empty shard");
  if (2L * sh > slot_stride16)
    throw std::runtime_error("all_reduce coarse: shard exceeds 2x inside slot stride");

  int nb = (int)nblocks;
  if (nb < 1) nb = 48;
  if (nb > sh) nb = sh;
  if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;

  const long ps[NPEERS] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[NPEERS] = {peer_flags0, peer_flags1, peer_flags2};
  R2dArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i]) throw std::runtime_error("all_reduce coarse: null peer pointer");
    peers.scratch[i] = (int4*)ps[i];
    peers.flags[i] = (unsigned int*)pf[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * slot_stride16 * 16;
  const long flag_bytes = (long)WS * (long)sizeof(unsigned int);
  r2d_ar_check_extent(my_scratch, slot_bytes, "all_reduce coarse", "my_scratch");
  r2d_ar_check_extent(my_flags, flag_bytes, "all_reduce coarse", "my_flags");
  r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "all_reduce coarse", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r2d_ar_check_extent(ps[i], slot_bytes, "all_reduce coarse", "peer scratch");
    r2d_ar_check_extent(pf[i], flag_bytes, "all_reduce coarse", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream;
#define R2D_TS4_EXACT_C_LAUNCH(T, LN)                                                            \
  do {                                                                                           \
    auto chk_launch = [](const char* what) {                                                     \
      hipError_t e = hipGetLastError();                                                          \
      if (e != hipSuccess)                                                                       \
        throw std::runtime_error(std::string("ts4 exact coarse ar: ") + what + ": " +            \
                                 hipGetErrorString(e));                                          \
    };                                                                                           \
    r2d_ar_aql_next_fence(st, kR2dArFenceRelSys);                                                \
    r2d_ar_ts4_exact_push1_kernel<<<nb, 512, 0, st>>>(                                           \
        (const int4*)inp, peers, (const unsigned int*)seq_ctrs, sh, (int)slot_stride16,          \
        (int)rank);                                                                              \
    chk_launch("push1");                                                                         \
    r2d_ar_hip_sys_fence(st);                                                                    \
    r2d_ar_aql_next_fence(st, kR2dArFenceAgent);                                                 \
    r2d_ar_ts4_exact_barrier1_kernel<<<1, 32, 0, st>>>(                                          \
        peers, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)rank);                     \
    chk_launch("barrier1");                                                                      \
    r2d_ar_hip_sys_fence(st);                                                                    \
    r2d_ar_aql_next_fence(st, kR2dArFenceBothSys);                                               \
    r2d_ar_ts4_exact_reduce_push2_kernel<T, LN><<<nb, 512, 0, st>>>(                             \
        (const int4*)inp, peers, (const int4*)my_scratch, (int4*)out,                            \
        (const unsigned int*)seq_ctrs, sh, (int)slot_stride16, (int)rank);                       \
    chk_launch("reduce_push2");                                                                  \
    r2d_ar_hip_sys_fence(st);                                                                    \
    r2d_ar_aql_next_fence(st, kR2dArFenceAgent);                                                 \
    r2d_ar_ts4_exact_barrier2_kernel<<<1, 32, 0, st>>>(                                          \
        peers, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)rank, (long long*)gate);    \
    chk_launch("barrier2");                                                                      \
    r2d_ar_hip_sys_fence(st);                                                                    \
    r2d_ar_aql_next_fence(st, kR2dArFenceAcqSys);                                                \
    r2d_ar_ts4_exact_assemble_kernel<<<nb, 512, 0, st>>>(                                        \
        (const int4*)my_scratch, (int4*)out, (const unsigned int*)seq_ctrs, sh,                  \
        (int)slot_stride16, (int)rank);                                                          \
    chk_launch("assemble");                                                                      \
  } while (0)
  if (dtype == 0) R2D_TS4_EXACT_C_LAUNCH(__hip_bfloat16, 8);
  else if (dtype == 1) R2D_TS4_EXACT_C_LAUNCH(__half, 8);
  else R2D_TS4_EXACT_C_LAUNCH(float, 4);
#undef R2D_TS4_EXACT_C_LAUNCH
}

/* The coded form's conditions: bf16, a message that shards into whole waves' 32 chunks (256
 * values) a rank when even (or 64-elem groups when weighted), and a slot holding two coded_u4
 * regions. */
int r2d_ar_twoshot_coded_ok(long n_elem, long dtype, long world, long slot_stride16,
                            const int* shard_weights) {
  if (dtype != 0 || world <= 0) return 0;
  if (!shard_weights) {
    if (n_elem % (world * 256) != 0) return 0;
  } else if (n_elem % 64 != 0) {
    return 0;
  }
  return r2d_coded4::coded_u4_fits_slot(n_elem, slot_stride16 * 16, shard_weights) ? 1 : 0;
}

void r2d_ar_twoshot_4rank_exact_coded(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                      long peer_flags0, long peer_flags1, long peer_flags2,
                                      long my_scratch, long my_flags, long seq_ctrs,
                                      long slot_stride16, long inp, long out, long n_elem,
                                      long rank, long stream, long nblocks, long nthreads,
                                      long drain, long acq, long pub, long gate, long gate_ctr,
                                      long chain, const int* shard_weights, long pieces,
                                      long host_bcast) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  r2d_coded4::launch_4rank_coded_u4(ps, pf, my_scratch, my_flags, seq_ctrs,
                                    slot_stride16 * 16, inp, out, n_elem, 0, rank, stream,
                                    nblocks, nthreads, drain, acq, pub, gate, gate_ctr,
                                    shard_weights, pieces, chain != 0, host_bcast != 0);
}

void r2d_ar_twoshot_4rank_exact_coded_coarse(long peer_scratch0, long peer_scratch1,
                                             long peer_scratch2, long peer_flags0,
                                             long peer_flags1, long peer_flags2,
                                             long my_scratch, long my_flags, long seq_ctrs,
                                             long slot_stride16, long inp, long out, long n_elem,
                                             long rank, long stream, long nblocks,
                                             const int* shard_weights, long gate, long gate_ctr) {
  (void)gate_ctr;
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("coded_u4 coarse ar: rank out of range");
  if (n_elem % r2d_coded4::kGroup != 0)
    throw std::runtime_error("coded_u4 coarse ar: n_elem must be multiple of 64");
  const long n_groups = n_elem / r2d_coded4::kGroup;
  if (n_groups < 1) throw std::runtime_error("coded_u4 coarse ar: empty message");

  long off[WS + 1];
  const long sg_l = r2d_ar_shard_table(n_groups, WS, shard_weights, off);
  r2d_coded4::ShardOff sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sg_l;
  sh.sc_max = (int)((sg_l + r2d_coded4::kCg - 1) / r2d_coded4::kCg);

  const long slot_stride_bytes = slot_stride16 * 16;
  const long pay_bytes  = (long)sh.sc_max * r2d_coded4::kPayBytes;
  const long base_off   = pay_bytes;
  const long base_bytes = (long)sh.sc_max * r2d_coded4::kBaseBytes;
  const long shad_off   = base_off + base_bytes;
  const long shad_bytes = (long)sh.sc_max * r2d_coded4::kSpillBytes;
  const long b_off      = (shad_off + shad_bytes + 255L) & ~255L;
  if (2 * b_off > slot_stride_bytes)
    throw std::runtime_error("coded_u4 coarse ar: slot stride too small");

  int nb = (int)nblocks;
  if (nb < 1) nb = 16;
  if (nb > sh.sc_max) nb = sh.sc_max;
  if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;

  const long ps[NPEERS] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[NPEERS] = {peer_flags0, peer_flags1, peer_flags2};
  R2dArWidePeers<char, NPEERS> peers{};
  R2dArWidePeers<int4, NPEERS> bpeers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i])
      throw std::runtime_error("coded_u4 coarse ar: null peer scratch/flag pointer");
    peers.scratch[i] = (char*)ps[i];
    peers.flags[i]   = (unsigned int*)pf[i];
    peers.rank[i]    = (i < (int)rank) ? i : i + 1;
    bpeers.scratch[i] = (int4*)ps[i];
    bpeers.flags[i]   = (unsigned int*)pf[i];
    bpeers.rank[i]    = peers.rank[i];
  }

  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)WS * (long)sizeof(unsigned int);
  r2d_ar_check_extent(my_scratch, slot_bytes, "coded_u4 coarse ar", "my_scratch");
  r2d_ar_check_extent(my_flags, flag_bytes, "coded_u4 coarse ar", "my_flags");
  r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "coded_u4 coarse ar", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r2d_ar_check_extent(ps[i], slot_bytes, "coded_u4 coarse ar", "peer scratch");
    r2d_ar_check_extent(pf[i], flag_bytes, "coded_u4 coarse ar", "peer flags");
  }

  auto chk_launch = [](const char* what) {
    hipError_t e = hipGetLastError();
    if (e != hipSuccess)
      throw std::runtime_error(std::string("coded_u4 coarse ar: ") + what + ": " +
                               hipGetErrorString(e));
  };
  hipStream_t st = (hipStream_t)stream;
  r2d_ar_aql_next_fence(st, kR2dArFenceRelSys);
  r2d_coded4::coded4_coarse_push1_kernel<<<nb, 512, 0, st>>>(
      (const int4*)inp, peers, (const unsigned int*)seq_ctrs, sh, slot_stride_bytes,
      base_off, shad_off, (int)rank);
  chk_launch("push1");
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAgent);
  r2d_ar_ts4_exact_barrier1_kernel<<<1, 32, 0, st>>>(
      bpeers, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)rank);
  chk_launch("barrier1");
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceBothSys);
  r2d_coded4::coded4_coarse_reduce2_kernel<<<nb, 512, 0, st>>>(
      (const int4*)inp, peers, (const char*)my_scratch, (int4*)out,
      (const unsigned int*)seq_ctrs, sh, slot_stride_bytes, base_off, shad_off, b_off,
      (int)rank);
  chk_launch("reduce2");
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAgent);
  r2d_ar_ts4_exact_barrier2_kernel<<<1, 32, 0, st>>>(
      bpeers, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)rank, (long long*)gate);
  chk_launch("barrier2");
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAcqSys);
  r2d_coded4::coded4_coarse_assemble_kernel<<<nb, 512, 0, st>>>(
      (const char*)my_scratch, (int4*)out, (const unsigned int*)seq_ctrs, sh,
      slot_stride_bytes, base_off, shad_off, b_off, (int)rank);
  chk_launch("assemble");
}

void r2d_ar_rs_4rank_exact_coded_coarse(long peer_scratch0, long peer_scratch1,
                                         long peer_scratch2, long peer_flags0,
                                         long peer_flags1, long peer_flags2,
                                         long my_scratch, long my_flags, long seq_ctrs,
                                         long slot_stride16, long inp, long out, long n_elem,
                                         long rank, long stream, long nblocks,
                                         long gate, long gate_ctr) {
  (void)gate_ctr;
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  if (rank < 0 || rank >= WS)
    throw std::runtime_error("coded_u4 coarse rs: rank out of range");
  if (n_elem % (r2d_coded4::kGroup * WS) != 0)
    throw std::runtime_error("coded_u4 coarse rs: n_elem must be multiple of 256");
  const long n_groups = n_elem / r2d_coded4::kGroup;
  if (n_groups < WS) throw std::runtime_error("coded_u4 coarse rs: empty message");

  long off[WS + 1];
  const long sg_l = r2d_ar_shard_table(n_groups, WS, nullptr, off);
  r2d_coded4::ShardOff sh{};
  for (int s = 0; s <= WS; ++s) sh.off[s] = (int)off[s];
  sh.sh_max = (int)sg_l;
  sh.sc_max = (int)((sg_l + r2d_coded4::kCg - 1) / r2d_coded4::kCg);

  const long slot_stride_bytes = slot_stride16 * 16;
  const long pay_bytes  = (long)sh.sc_max * r2d_coded4::kPayBytes;
  const long base_off   = pay_bytes;
  const long base_bytes = (long)sh.sc_max * r2d_coded4::kBaseBytes;
  const long shad_off   = base_off + base_bytes;
  const long shad_bytes = (long)sh.sc_max * r2d_coded4::kSpillBytes;
  if (shad_off + shad_bytes > slot_stride_bytes)
    throw std::runtime_error("coded_u4 coarse rs: slot stride too small");

  int nb = (int)nblocks;
  if (nb < 1) nb = 16;
  if (nb > sh.sc_max) nb = sh.sc_max;
  if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;

  const long ps[NPEERS] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[NPEERS] = {peer_flags0, peer_flags1, peer_flags2};
  R2dArWidePeers<char, NPEERS> peers{};
  R2dArWidePeers<int4, NPEERS> bpeers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!ps[i] || !pf[i])
      throw std::runtime_error("coded_u4 coarse rs: null peer scratch/flag pointer");
    peers.scratch[i] = (char*)ps[i];
    peers.flags[i]   = (unsigned int*)pf[i];
    peers.rank[i]    = (i < (int)rank) ? i : i + 1;
    bpeers.scratch[i] = (int4*)ps[i];
    bpeers.flags[i]   = (unsigned int*)pf[i];
    bpeers.rank[i]    = peers.rank[i];
  }

  const long slot_bytes = 2L * WS * slot_stride_bytes;
  const long flag_bytes = (long)WS * (long)sizeof(unsigned int);
  r2d_ar_check_extent(my_scratch, slot_bytes, "coded_u4 coarse rs", "my_scratch");
  r2d_ar_check_extent(my_flags, flag_bytes, "coded_u4 coarse rs", "my_flags");
  r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "coded_u4 coarse rs", "seq_ctrs");
  for (int i = 0; i < NPEERS; ++i) {
    r2d_ar_check_extent(ps[i], slot_bytes, "coded_u4 coarse rs", "peer scratch");
    r2d_ar_check_extent(pf[i], flag_bytes, "coded_u4 coarse rs", "peer flags");
  }

  auto chk_launch = [](const char* what) {
    hipError_t e = hipGetLastError();
    if (e != hipSuccess)
      throw std::runtime_error(std::string("coded_u4 coarse rs: ") + what + ": " +
                               hipGetErrorString(e));
  };
  hipStream_t st = (hipStream_t)stream;
  r2d_ar_aql_next_fence(st, kR2dArFenceRelSys);
  r2d_coded4::coded4_coarse_push1_kernel<<<nb, 512, 0, st>>>(
      (const int4*)inp, peers, (const unsigned int*)seq_ctrs, sh, slot_stride_bytes,
      base_off, shad_off, (int)rank);
  chk_launch("push1");
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAgent);
  r2d_ar_ts4_exact_barrier1_kernel<<<1, 32, 0, st>>>(
      bpeers, (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (int)rank, (long long*)gate);
  chk_launch("barrier1");
  r2d_ar_hip_sys_fence(st);
  r2d_ar_aql_next_fence(st, kR2dArFenceAcqSys);
  r2d_coded4::coded4_coarse_reduce_local_kernel<<<nb, 512, 0, st>>>(
      (const int4*)inp, (const char*)my_scratch, (int4*)out,
      (const unsigned int*)seq_ctrs, sh, slot_stride_bytes, base_off, shad_off, (int)rank);
  chk_launch("reduce_local");
}

void r2d_ar_twoshot_8rank_exact(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                long peer_scratch6, long peer_flags0, long peer_flags1,
                                long peer_flags2, long peer_flags3, long peer_flags4,
                                long peer_flags5, long peer_flags6, long my_scratch,
                                long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                long out, long n_elem, long dtype, long rank, long stream,
                                long nblocks, long nthreads, long drain, long acq, long pub,
                                const int* shard_weights, long pieces, long timeline,
                                long form) {
  const long ps[7] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3,
                      peer_scratch4, peer_scratch5, peer_scratch6};
  const long pf[7] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3,
                      peer_flags4, peer_flags5, peer_flags6};
  /* No link gate at eight ranks: the row answers 1, the engine releases by barrier. */
  ar_twoshot_launch<8>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                       dtype, rank, stream, nblocks, nthreads, drain, acq, pub, 0L, 0L,
                       shard_weights, pieces, timeline, form);
}
