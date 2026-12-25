/* Derived from libr4d/r4d_common.h by the libr2d rename transform (2026-10-26);
 * see libr2d/README.md. Op schemas, row names and stored weight layouts are
 * shared with libr4d by design. Everything else in this file is libr2d's own
 * and diverges as it is measured on gfx1151. */
// Shared device-side machinery for R2d. The layout algebra here was verified on hardware with
// targeted probes; do not "fix" it from a vendor doc.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

// The W4A8 scale group lives here, not in either GEMM, because both read the same packed weight and
// a disagreement would be silently wrong, not a link error. r2d_gemm_args.h restates it and checks
// it against the layout constant.
#define R2D_GEMM_W4A8_GROUP 128      // K per scale

// Streamed KV store claim (banked QFN cd7ecdb3): claim the block's identity slot on its first row.
__device__ __forceinline__ bool r2d_kv_stream_first(const int32_t* __restrict__ slot,
                                                    uint32_t tok, int32_t s, uint32_t off) {
    return off == 0u || (tok >= off && slot[tok - off] == s - (int32_t)off);
}

__device__ __forceinline__ int32_t r2d_kv_stream_claim(int32_t* __restrict__ res,
                                                       int32_t* __restrict__ slot_block,
                                                       uint32_t blk, uint32_t slots, int32_t rs,
                                                       bool first) {
    if (!slot_block || !first || (rs >= 0 && (uint32_t)rs < slots) || blk >= slots) return rs;
    const int32_t own = atomicCAS(&slot_block[blk], -1, (int32_t)blk);
    if (own != -1 && own != (int32_t)blk) return rs;
    const int32_t r = atomicCAS(&res[blk], -1, (int32_t)blk);
    if (r == -1 || r == (int32_t)blk) return (int32_t)blk;
    if (own == -1) atomicCAS(&slot_block[blk], (int32_t)blk, -1);
    return r;
}

// ---- ragged query batches ----------------------------------------------------------------------
// A paged-attention batch may have a different query length per sequence (R2dArgs::cu_q in halo.h).
// These are the two lookups every kernel indexing the dense q or out block needs, plus the inverse
// for the split-KV combine, which walks output rows rather than sequences. With cu_q null they
// compile to one multiply and no load; the branch is wave-uniform (cu_q is a kernel argument).
__device__ __forceinline__ int r2d_q_off(const int* cu_q, int seq, int q_len) {
    return cu_q ? cu_q[seq] : seq * q_len;
}
__device__ __forceinline__ int r2d_q_len(const int* cu_q, int seq, int q_len) {
    return cu_q ? (cu_q[seq + 1] - cu_q[seq]) : q_len;
}
// num_seqs is at most a few tens, so the search is a few scalar loads, once per block.
__device__ __forceinline__ int r2d_q_seq(const int* cu_q, int num_seqs, int q_len, int tok) {
    if (!cu_q) return tok / q_len;
    int lo = 0, hi = num_seqs;                       // invariant: cu_q[lo] <= tok < cu_q[hi]
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (cu_q[mid] <= tok) lo = mid; else hi = mid;
    }
    return lo;
}

// ---- the occupancy a kernel is built for ---------------------------------------------------------
// R2D_WAVES(n) fixes the waves per SIMD the compiler schedules a kernel for. Otherwise the
// scheduler picks that target itself and the choice moves between compiler releases (LLVM 24
// serialises a GEMM's loads to win one more wave, paying a load round trip per WMMA). A kernel
// whose speed rests on a register budget states it here. `n` may depend on template arguments.
#define R2D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

typedef short    v8s __attribute__((ext_vector_type(8)));
typedef float    v8f __attribute__((ext_vector_type(8)));
typedef float    v2f __attribute__((ext_vector_type(2)));   // what cvt_pk_f32_fp8 actually returns

/* A 16-byte staging register as a native vector. HIP's uint4 is a class template wrapping a
 * union, and an array of them carried across a K loop (the next tile's chunks) is kept in scratch
 * by LLVM 22 and 24, adding a scratch store and load per chunk; an ext_vector_type array is
 * promoted to registers. Loaded and stored whole only. */
typedef unsigned int r2d_u32x4 __attribute__((ext_vector_type(4)));

// exp2 with the hardware transcendental.

__device__ __forceinline__ float ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// f32 -> bf16, round-to-nearest-even, in software: gfx1201 has no v_cvt_pk_bf16_f32.
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// And back: a shift, since every bf16 is exactly a float.
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

// ---- 16-bit values held in whole registers -------------------------------------------------------
// LLVM 24 gives gfx12 real 16-bit registers: a 16-bit value lives in one half of a VGPR. Packing
// two bf16 then costs a shift and a half move per pair instead of one v_perm_b32, widening costs a
// half move and a shift, and a 16-bit load into a half (global_load_d16_b16) depends on the
// register's earlier contents, so the waitcnt pass waits for them. The helpers below keep bf16 data
// in whole 32-bit registers from load to store, which compiles the same under LLVM 22 and 24 and
// gives the same bits as the 16-bit forms.

// f32 -> bf16 rounded to nearest even, as the high half of a word whose low half is not zero
// (f32_to_bf16 before its final shift). A NaN can round to infinity, as there.
__device__ __forceinline__ uint32_t bf16_hi_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    return u + 0x7fffu + ((u >> 16) & 1u);
}
// Rounds as (__hip_bfloat16)f does (LLVM's expansion): a NaN stays NaN, quieted; everything else
// rounds to nearest even. Both results are formed before the select so it compiles to one
// v_cndmask; `nan ? u | 0x400000 : u + ...` makes each element an exec-masked branch.
__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u), q = u | 0x400000u;
    return f != f ? q : r;
}
// Two such words as one bf16 pair, `lo`'s high half in the low half: one byte permute.
__device__ __forceinline__ uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}
// Two floats as a bf16 pair (`lo` in the low half), rounded as f32_to_bf16 rounds.
__device__ __forceinline__ uint32_t bf16x2_rne(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne(lo), bf16_hi_rne(hi));
}
// Two floats as a bf16 pair, rounded as (__hip_bfloat16) rounds.
__device__ __forceinline__ uint32_t bf16x2_rne_nan(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne_nan(lo), bf16_hi_rne_nan(hi));
}
// A bf16 pair word's two values as floats: a shift and a mask, no conversion.
__device__ __forceinline__ float bf16w_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16w_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// One 16-bit element of global memory, zero-extended into a whole register (global_load_u16).
// Loaded as uint16_t it would go into a register half (global_load_d16_b16 or d16_hi_b16) and wait
// for the other half; through a generic pointer it would also be a flat load. The pointer must
// address global memory.
typedef __attribute__((address_space(1))) const uint16_t* r2d_gu16;
__device__ __forceinline__ uint32_t ldg_u16(const uint16_t* p) { return *(r2d_gu16)p; }

// `lane ^ N` without the LDS pipe. `__shfl_xor` lowers to `ds_bpermute_b32` plus `s_wait_dscnt`,
// an LDS round trip that dominates a dependency chain (e.g. a dot product closed in a token loop).
// gfx10+ DPP16 has ROW_XMASK (0x160 | N), so for N < 16 the partner read is a modifier on the
// consuming VALU op (`v_add_f32_dpp ... row_xmask:2`). N = 16 crosses the two 16-lane rows of a
// wave32 and uses v_permlanex16, still one VALU op. Same lane mapping and value as the shuffle,
// provided all lanes are active, which every caller's whole-wave butterfly guarantees.
template <int N>
__device__ __forceinline__ uint32_t r2d_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "a lane xor within the wave");
    if constexpr (N < 16)
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x160 | N, 0xf, 0xf, true);
    else
        return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u,
                                                      false, false);
}

template <int N>
__device__ __forceinline__ float r2d_xor_lane(float v) {
    return __uint_as_float(r2d_xor_lane_u32<N>(__float_as_uint(v)));
}

// A 64-bit value's partner: the halves exchanged separately, as a 64-bit `__shfl_xor` does.
template <int N>
__device__ __forceinline__ unsigned long long r2d_xor_lane_u64(unsigned long long v) {
    const uint32_t lo = r2d_xor_lane_u32<N>((uint32_t)v);
    const uint32_t hi = r2d_xor_lane_u32<N>((uint32_t)(v >> 32));
    return ((unsigned long long)hi << 32) | lo;
}

// Exchange between lane L and lane L^16 (the two halves a wave32 WMMA fragment splits a row
// across). v_permlanex16_b32 swaps only with identity selectors (each 4-bit field names the source
// lane in the other half; sel0 covers lanes 0-7, sel1 lanes 8-15); zero selectors would silently
// broadcast lane 0.
__device__ __forceinline__ float swap16(float x) { return r2d_xor_lane<16>(x); }

// A wave32 sum on DPP instead of the LDS crossbar. `__shfl_xor` is a `ds_bpermute_b32` on gfx1201
// at any offset, queued behind other LDS traffic; where little arithmetic separates reductions, a
// five-stage shuffle butterfly dominates the run. Offsets 8..1 use row_xmask (dpp_ctrl 0x160 | N)
// as a modifier on the add; 16 uses v_permlanex16_b32 (see swap16).
//
// The lanes exchanged and the order of the adds match the shuffle loop, so this is bit-identical
// and a kernel can move onto it without its output changing. Row and bank masks are all-ones since
// every lane participates; `bound_ctrl` is moot because every lane has a partner.
template <int CTRL>
__device__ __forceinline__ float r2d_dpp_xor_add(float v) {
    return v + __builtin_bit_cast(float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}

__device__ __forceinline__ float r2d_wave_sum(float v) {
    v += swap16(v);                        /* xor 16 -- crosses the two rows of sixteen */
    v = r2d_dpp_xor_add<0x168>(v);         /* xor  8 -- row_xmask from here down */
    v = r2d_dpp_xor_add<0x164>(v);         /* xor  4 */
    v = r2d_dpp_xor_add<0x162>(v);         /* xor  2 */
    v = r2d_dpp_xor_add<0x161>(v);         /* xor  1 */
    return v;
}

// `x` where `c`, else `y`, by value: a conditional over two elements of one array is an lvalue, which
// the compiler turns into one indexed read and then into a compare and select per element. (libr4d's
// r4d_pick; r2d_attn_rel.hip's decode reduction uses it.)
__device__ __forceinline__ float r2d_pick(bool c, float x, float y) { return c ? x : y; }

// The same butterfly over a group of W lanes (W a power of two up to the wave): the exchanges of
// `for (o = W / 2; o; o >>= 1) v = op(v, __shfl_xor(v, o))`, in its order, so bit-identical to
// that loop.
template <int W>
__device__ __forceinline__ float r2d_xor_sum(float v) {
    static_assert(W >= 1 && W <= 32 && (W & (W - 1)) == 0, "a power-of-two group within the wave");
    if constexpr (W >= 32) v += r2d_xor_lane<16>(v);
    if constexpr (W >= 16) v += r2d_xor_lane<8>(v);
    if constexpr (W >= 8)  v += r2d_xor_lane<4>(v);
    if constexpr (W >= 4)  v += r2d_xor_lane<2>(v);
    if constexpr (W >= 2)  v += r2d_xor_lane<1>(v);
    return v;
}

template <int W>
__device__ __forceinline__ float r2d_xor_max(float v) {
    static_assert(W >= 1 && W <= 32 && (W & (W - 1)) == 0, "a power-of-two group within the wave");
    if constexpr (W >= 32) v = fmaxf(v, r2d_xor_lane<16>(v));
    if constexpr (W >= 16) v = fmaxf(v, r2d_xor_lane<8>(v));
    if constexpr (W >= 8)  v = fmaxf(v, r2d_xor_lane<4>(v));
    if constexpr (W >= 4)  v = fmaxf(v, r2d_xor_lane<2>(v));
    if constexpr (W >= 2)  v = fmaxf(v, r2d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ float r2d_wave_max(float v) { return r2d_xor_max<32>(v); }

/* A wave's inclusive prefix and suffix sums in registers: row_shr (or row_shl) 1, 2, 4 and 8
 * within each row of sixteen, then the other row's total from one readlane. Lane L ends with the
 * sum over lanes 0..L (prefix) or L..31 (suffix). Replaces LDS step-doubling scans (two barriers a
 * round); integer sums, so combine order does not matter. Every lane must be active. */
__device__ __forceinline__ uint32_t r2d_wave_prefix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x111, 0xF, 0xF, true);   /* row_shr:1 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x112, 0xF, 0xF, true);   /* row_shr:2 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x114, 0xF, 0xF, true);   /* row_shr:4 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x118, 0xF, 0xF, true);   /* row_shr:8 */
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int)x, 15);
    return lane >= 16 ? x + lo : x;
}

__device__ __forceinline__ uint32_t r2d_wave_suffix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x101, 0xF, 0xF, true);   /* row_shl:1 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x102, 0xF, 0xF, true);   /* row_shl:2 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x104, 0xF, 0xF, true);   /* row_shl:4 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x108, 0xF, 0xF, true);   /* row_shl:8 */
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readlane((int)x, 16);
    return lane < 16 ? x + hi : x;
}

// 8x8 transpose of 16-bit elements across each group of 8 lanes. Lane j receives element j from
// each of the 8 lanes in its group; the 8 addresses may be arbitrarily strided.
//
// gfx1151 has no global_load_tr_b128, so this loads each lane's 16 B and transposes in registers:
// lane (base+i)'s output element j is lane (base+j)'s loaded element i, eight shuffles of the one
// dword that holds it. Same result, more instructions; a caller on a hot path should say so in
// its header so the transpose can be folded into its addressing instead.
__device__ __forceinline__ v8s load_tr_b128(const void* p) {
    const uint4 v = *(const uint4*)p;
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
    const int lane = (int)(threadIdx.x & 31u);
    const int base = lane & ~7, i = lane & 7;
    uint32_t o[4] = { 0, 0, 0, 0 };
    // A shuffle returns the value the SOURCE lane passed, so a lane cannot ask for "my element i"
    // in one shuffle: at lane base+j the argument `w[i >> 1]` is evaluated with THAT lane's i (j),
    // not this one's. Fetch all four of the source lane's dwords and select this lane's element
    // afterwards -- that is the transpose, and it is 32 shuffles rather than 8.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t d0 = (uint32_t)__shfl((int)w[0], base + j, 32);
        const uint32_t d1 = (uint32_t)__shfl((int)w[1], base + j, 32);
        const uint32_t d2 = (uint32_t)__shfl((int)w[2], base + j, 32);
        const uint32_t d3 = (uint32_t)__shfl((int)w[3], base + j, 32);
        const int d = i >> 1;
        const uint32_t wd = d == 0 ? d0 : d == 1 ? d1 : d == 2 ? d2 : d3;
        const uint32_t e = (i & 1) ? (wd >> 16) : (wd & 0xffffu);
        o[j >> 1] |= e << (16 * (j & 1));
    }
    v8s r;
    __builtin_memcpy(&r, o, sizeof(o));
    return r;
}

// Gather the low (sel=0) or high (sel=1) byte of each of four 16-bit lanes of {w0,w1} into one
// dword. Written so the compiler can contract each to a single v_perm_b32.
__device__ __forceinline__ uint32_t byte_gather(uint32_t w0, uint32_t w1, int sel) {
    uint32_t s = (uint32_t)sel * 8u;
    return ((w0 >> s) & 0xffu)
         | (((w0 >> (16 + s)) & 0xffu) << 8)
         | (((w1 >> s) & 0xffu) << 16)
         | (((w1 >> (16 + s)) & 0xffu) << 24);
}

__device__ __forceinline__ void sched_barrier() { __builtin_amdgcn_sched_barrier(0); }

// __syncthreads() is a workgroup-scope acquire-release fence over all address spaces, so on gfx12
// it emits `global_inv scope:SCOPE_SE` on both sides, discarding the L0/L1 lines the next tile's
// KV loads would hit. These barriers only order LDS traffic, so the fence is scoped to the local
// address space and the invalidate disappears.
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Two-dword form of swap16.
__device__ __forceinline__ uint2 swap16_u2p(uint2 v) {
    return make_uint2(__builtin_bit_cast(uint32_t, swap16(__builtin_bit_cast(float, v.x))),
                      __builtin_bit_cast(uint32_t, swap16(__builtin_bit_cast(float, v.y))));
}

// ---------------------------------------------------------------------------------------------
// Workgroup width for the activation-path kernels
//
// had_quant_act_i8, rmsnorm_had_quant_i8, gated_had_quant_i8 and gdn_gated_norm_had_quant_i8 launch
// one workgroup per row, so at decode batch sizes the grid is a few tens of workgroups on a 64-CU
// part and they are latency bound. Widening the workgroup is the only knob that adds parallelism,
// and it is the large win at small M.
//
// It reverses once the grid alone fills the machine. At 1024 threads there is a residency cliff
// just past M=32 where the wider workgroup stops fitting and the cost roughly doubles, so 1024 is
// used only with clearance below it.
//
// Where 512 stops paying depends on K, because the K floats of LDS a row needs cap how many
// workgroups a CU holds. At K=8704 only one fits at either width, so wider wins out to large M; at
// K=3072 five fit, the grid fills the part, and past M~72 the narrow width is even. The thresholds
// below are those crossovers.
__host__ __device__ __forceinline__ int r2d_act_threads(int M, int K) {
    if (M <= 32) return 1024;
    const int lim = K >= 8192 ? (1 << 24) : (K >= 4096 ? 120 : 72);
    return M <= lim ? 512 : 256;
}

// libr4d's r4d_cliff_rows pads a grid past the R9700's full-card cliff (a launch in the last 32
// wavefronts below a multiple of its 2048 wave slots runs ~5x slower). gfx1151 has no such cliff:
// measured 2026-10-26 with a fixed 200-iteration kernel at 256-thread workgroups, per-launch time
// rises smoothly through both candidate multiples (253..258 blocks: 10.18 -> 10.46 us, against the
// R9700's 27.6 vs 5.2), with only the ordinary second-round step at 161 blocks -- 160 blocks x 8
// waves = 1280 = 40 CUs x 2 SIMDs x 16 wave slots exactly. So the row count to launch is the row
// count asked for, and this stays a function because every launch site already calls it: if a
// future part or driver grows a cliff, the pad goes back here and nowhere else.
__host__ __device__ __forceinline__ uint32_t r2d_cliff_rows(uint32_t rows, uint32_t per_row,
                                                            uint32_t waves) {
    (void)per_row;
    (void)waves;
    return rows;
}

// =================================================================================================
// RDNA2 (gfx103x) Dot-Product & DPP16 Matrix Primitives
// =================================================================================================
// RDNA2 lacks gfx11/12 WMMA, v_dot4_i32_iu8 (sudot4), v_dot2_f32_bf16, and FP8 convert opcodes,
// but executes wave32 natively with:
//   - v_dot4c_i32_i8 (_dpp) : signed int8 4-element dot product (89% peak rate via DPP row_share)
//   - v_dot4_u32_u8         : unsigned uint8 4-element dot product
//   - v_dot2c_f32_f16 (_dpp): fp16->fp32 2-element dot product
//   - v_fmac_f32 (_dpp)     : fp32 fused accumulate (for exact bf16 range/mantissa via <<16)
// Every 16x16x16 WMMA emulator below preserves libhalo's replicated-half wave32 fragment layout:
//   A: lane l holds row (l & 15), element e = k (lanes 16..31 replicate 0..15)
//   B: lane l holds col (l & 15), element e = k (lanes 16..31 replicate 0..15)
//   D: lane l element e -> D[2 * e + (l >> 4)][l & 15]

__device__ __forceinline__ int r2d_sdot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    for (int i = 0; i < 4; ++i)
        c += (int)(int8_t)((uint32_t)a >> (8 * i)) * (int)(int8_t)((uint32_t)b >> (8 * i));
    return c;
#endif
}

__device__ __forceinline__ int r2d_udot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (int)__builtin_amdgcn_udot4((uint32_t)a, (uint32_t)b, (uint32_t)c, false);
#else
    for (int i = 0; i < 4; ++i)
        c += (int)(uint8_t)((uint32_t)a >> (8 * i)) * (int)(uint8_t)((uint32_t)b >> (8 * i));
    return c;
#endif
}

// Fast 1-op signed dot when operand `a` is known to hold 7-bit non-negative bytes [0..127]
// (e.g., IQR-V4 trellis hash bytes masked with 0x3F3F3F3Fu or constants like 0x7E7E7E7E).
__device__ __forceinline__ int r2d_sdot4_u7(int a_u7, int b_i8, int c) {
    return r2d_sdot4(a_u7, b_i8, c);
}

// 3-operand non-destructive signed byte dot product: D = dot4(a, b) + c (RDNA2 v_dot4_i32_i8).
__device__ __forceinline__ int r2d_sdot4_3op(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    int d;
    asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
#else
    return r2d_sdot4(a, b, c);
#endif
}

// 3-operand signed byte dot product with inline zero addend: D = dot4(a, b) (0 VGPRs for c).
__device__ __forceinline__ int r2d_sdot4_3op_zero(int a, int b) {
#if defined(__HIP_DEVICE_COMPILE__)
    int d;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(d) : "v"(a), "v"(b));
    return d;
#else
    return r2d_sdot4(a, b, 0);
#endif
}

// 24-bit unsigned multiply-add with SGPR multiplier/addend: D = (st & 0xFFFFFF) * (a_s & 0xFFFFFF) + b_s.
__device__ __forceinline__ uint32_t r2d_mad_u24_ss(uint32_t st, uint32_t a_s, uint32_t b_s) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t d;
    asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(d) : "v"(st), "s"(a_s), "s"(b_s));
    return d;
#else
    return (st & 0xFFFFFFu) * (a_s & 0xFFFFFFu) + b_s;
#endif
}

// Wave-uniform 0x3F3F3F3F mask held in an SGPR so v_and_b32 uses 4-byte encoding.
__device__ __forceinline__ uint32_t r2d_mask_3f() {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t s;
    asm("s_mov_b32 %0, 0x3f3f3f3f" : "=s"(s));
    return s;
#else
    return 0x3F3F3F3Fu;
#endif
}

// Exact mixed-sign 4-byte dot product using native RDNA2 v_dot4c_i32_i8 / v_dot4_u32_u8.
template <bool ASIGN, bool BSIGN>
__device__ __forceinline__ int r2d_sudot4(int a, int b, int c) {
    if constexpr (ASIGN && BSIGN) {
        return r2d_sdot4(a, b, c);
    } else if constexpr (!ASIGN && !BSIGN) {
        return r2d_udot4(a, b, c);
    } else if constexpr (ASIGN && !BSIGN) {
        if (__builtin_constant_p(b) && (((uint32_t)b & 0x80808080u) == 0u))
            return r2d_sdot4(a, b, c);
        const int d = r2d_sdot4(a, b ^ (int)0x80808080u, c);
        return d + (r2d_sdot4(a, 0x01010101, 0) << 7);
    } else {
        if (__builtin_constant_p(a) && (((uint32_t)a & 0x80808080u) == 0u))
            return r2d_sdot4(a, b, c);
        const int d = r2d_sdot4(a ^ (int)0x80808080u, b, c);
        return d + (r2d_sdot4(0x01010101, b, 0) << 7);
    }
}

// Exact bf16x2 -> f32 dot product replacement for gfx11 __builtin_amdgcn_fdot2_f32_bf16.
template <typename BF162>
__device__ __forceinline__ float r2d_fdot2_f32_bf16(BF162 a, BF162 b, float c) {
    uint32_t ua = 0, ub = 0;
    __builtin_memcpy(&ua, &a, 4);
    __builtin_memcpy(&ub, &b, 4);
    const float a0 = __uint_as_float(ua << 16);
    const float a1 = __uint_as_float(ua & 0xFFFF0000u);
    const float b0 = __uint_as_float(ub << 16);
    const float b1 = __uint_as_float(ub & 0xFFFF0000u);
    return __builtin_fmaf(a1, b1, __builtin_fmaf(a0, b0, c));
}

template <bool ASIGN, bool BSIGN, typename V4I, typename V8I>
__device__ __forceinline__ V8I r2d_wmma_iu8(V4I a, V4I b, V8I c) {
    int av[4], bv[4], acc[8];
    __builtin_memcpy(av, &a, 16);
    __builtin_memcpy(bv, &b, 16);
    __builtin_memcpy(acc, &c, 32);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (ASIGN && BSIGN) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ak = av[k], bk = bv[k];
            int ash = ak;
            asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
                : "+v"(ash) : "v"(ak));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:0  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[0]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:2  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[1]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:4  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[2]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:6  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[3]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:8  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[4]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[5]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[6]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[7]) : "v"(ash), "v"(bk));
        }
    } else if constexpr (!ASIGN && !BSIGN) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ak = av[k], bk = bv[k];
            int ash = ak;
            asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
                : "+v"(ash) : "v"(ak));
            acc[0] = r2d_udot4(__builtin_amdgcn_update_dpp(0, ash, 0x150, 0xf, 0xf, true), bk, acc[0]);
            acc[1] = r2d_udot4(__builtin_amdgcn_update_dpp(0, ash, 0x152, 0xf, 0xf, true), bk, acc[1]);
            acc[2] = r2d_udot4(__builtin_amdgcn_update_dpp(0, ash, 0x154, 0xf, 0xf, true), bk, acc[2]);
            acc[3] = r2d_udot4(__builtin_amdgcn_update_dpp(0, ash, 0x156, 0xf, 0xf, true), bk, acc[3]);
            acc[4] = r2d_udot4(__builtin_amdgcn_update_dpp(0, ash, 0x158, 0xf, 0xf, true), bk, acc[4]);
            acc[5] = r2d_udot4(__builtin_amdgcn_update_dpp(0, ash, 0x15a, 0xf, 0xf, true), bk, acc[5]);
            acc[6] = r2d_udot4(__builtin_amdgcn_update_dpp(0, ash, 0x15c, 0xf, 0xf, true), bk, acc[6]);
            acc[7] = r2d_udot4(__builtin_amdgcn_update_dpp(0, ash, 0x15e, 0xf, 0xf, true), bk, acc[7]);
        }
    } else if constexpr (ASIGN && !BSIGN) {
        int acorr = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ak = av[k];
            const int bk = bv[k] ^ (int)0x80808080u;
            acorr = r2d_sdot4(ak, 0x01010101, acorr);
            int ash = ak;
            asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
                : "+v"(ash) : "v"(ak));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:0  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[0]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:2  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[1]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:4  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[2]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:6  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[3]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:8  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[4]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[5]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[6]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[7]) : "v"(ash), "v"(bk));
        }
        int ac_sh = acorr;
        asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
            : "+v"(ac_sh) : "v"(acorr));
        acc[0] += __builtin_amdgcn_update_dpp(0, ac_sh, 0x150, 0xf, 0xf, true) << 7;
        acc[1] += __builtin_amdgcn_update_dpp(0, ac_sh, 0x152, 0xf, 0xf, true) << 7;
        acc[2] += __builtin_amdgcn_update_dpp(0, ac_sh, 0x154, 0xf, 0xf, true) << 7;
        acc[3] += __builtin_amdgcn_update_dpp(0, ac_sh, 0x156, 0xf, 0xf, true) << 7;
        acc[4] += __builtin_amdgcn_update_dpp(0, ac_sh, 0x158, 0xf, 0xf, true) << 7;
        acc[5] += __builtin_amdgcn_update_dpp(0, ac_sh, 0x15a, 0xf, 0xf, true) << 7;
        acc[6] += __builtin_amdgcn_update_dpp(0, ac_sh, 0x15c, 0xf, 0xf, true) << 7;
        acc[7] += __builtin_amdgcn_update_dpp(0, ac_sh, 0x15e, 0xf, 0xf, true) << 7;
    } else {
        int bcorr = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ak = av[k] ^ (int)0x80808080u;
            const int bk = bv[k];
            bcorr = r2d_sdot4(0x01010101, bk, bcorr);
            int ash = ak;
            asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
                : "+v"(ash) : "v"(ak));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:0  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[0]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:2  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[1]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:4  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[2]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:6  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[3]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:8  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[4]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[5]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[6]) : "v"(ash), "v"(bk));
            asm("v_dot4c_i32_i8_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[7]) : "v"(ash), "v"(bk));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += (bcorr << 7);
    }
#else
    (void)av; (void)bv;
#endif
    V8I out;
    __builtin_memcpy(&out, acc, 32);
    return out;
}

template <typename V16H, typename V8F>
__device__ __forceinline__ V8F r2d_wmma_f16(V16H a, V16H b, V8F c) {
    uint32_t au[8], bu[8];
    float acc[8];
    __builtin_memcpy(au, &a, 32);
    __builtin_memcpy(bu, &b, 32);
    __builtin_memcpy(acc, &c, 32);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t ak = au[k], bk = bu[k];
        uint32_t ash = ak;
        asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
            : "+v"(ash) : "v"(ak));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:0  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[0]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:2  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[1]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:4  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[2]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:6  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[3]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:8  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[4]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[5]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[6]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[7]) : "v"(ash), "v"(bk));
    }
#endif
    V8F out;
    __builtin_memcpy(&out, acc, 32);
    return out;
}

/* Half-height f16 WMMA for M <= 8: computes only rows 0..7 (acc[0..3], row_share 0/2/4/6).
 * Bit-identical on rows 0..7 to r2d_wmma_f16 while halving the dot instructions. */
template <typename V16H, typename V8F>
__device__ __forceinline__ V8F r2d_wmma_f16_m8(V16H a, V16H b, V8F c) {
    uint32_t au[8], bu[8];
    float acc[8];
    __builtin_memcpy(au, &a, 32);
    __builtin_memcpy(bu, &b, 32);
    __builtin_memcpy(acc, &c, 32);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t ak = au[k], bk = bu[k];
        uint32_t ash = ak;
        asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
            : "+v"(ash) : "v"(ak));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:0  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[0]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:2  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[1]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:4  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[2]) : "v"(ash), "v"(bk));
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:6  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[3]) : "v"(ash), "v"(bk));
    }
#endif
    V8F out;
    __builtin_memcpy(&out, acc, 32);
    return out;
}

template <typename V16BF, typename V8F>
__device__ __forceinline__ V8F r2d_wmma_bf16(V16BF a, V16BF b, V8F c) {
    uint32_t au[8], bu[8];
    float acc[8];
    __builtin_memcpy(au, &a, 32);
    __builtin_memcpy(bu, &b, 32);
    __builtin_memcpy(acc, &c, 32);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t ak = au[k], bk = bu[k];
        uint32_t ash = ak;
        asm("v_mov_b32_dpp %0, %1 row_shl:1 row_mask:0x2 bank_mask:0xf bound_ctrl:1"
            : "+v"(ash) : "v"(ak));
        const float a0 = __uint_as_float(ash << 16);
        const float a1 = __uint_as_float(ash & 0xFFFF0000u);
        const float b0 = __uint_as_float(bk << 16);
        const float b1 = __uint_as_float(bk & 0xFFFF0000u);
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:0  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[0]) : "v"(a0), "v"(b0));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:2  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[1]) : "v"(a0), "v"(b0));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:4  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[2]) : "v"(a0), "v"(b0));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:6  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[3]) : "v"(a0), "v"(b0));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:8  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[4]) : "v"(a0), "v"(b0));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[5]) : "v"(a0), "v"(b0));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[6]) : "v"(a0), "v"(b0));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[7]) : "v"(a0), "v"(b0));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:0  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[0]) : "v"(a1), "v"(b1));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:2  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[1]) : "v"(a1), "v"(b1));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:4  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[2]) : "v"(a1), "v"(b1));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:6  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[3]) : "v"(a1), "v"(b1));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:8  row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[4]) : "v"(a1), "v"(b1));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[5]) : "v"(a1), "v"(b1));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[6]) : "v"(a1), "v"(b1));
        asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(acc[7]) : "v"(a1), "v"(b1));
    }
#endif
    V8F out;
    __builtin_memcpy(&out, acc, 32);
    return out;
}
