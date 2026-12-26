/* Derived from libr4d/r4d_attn_gen.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// R2d attention over a paged prefix and the pass's own rows (attn_prefix_self), the causal dense
// attention a text encoder's prompt pass needs (attn_dense_h128), cross attention (attn_cross) and
// the wide-head dense form of an image decoder's mid block (attn_dense_wide).
//
// The first three are one kernel: libr4d's r4d_attn_ps_kernel, the dense body with a second key
// source. S^T = K.Q^T, so a lane owns one query row and its softmax state, the C fragment of S^T is
// the B fragment of P.V, and P never goes through LDS. A workgroup owns one KV head and every query
// head reading it.
//
//   Prefix: a sequence's first `used[s]` keys are in the paged cache ([blocks, kv_heads, 16,
//   2 * HD], K then V per slot); its own rows' keys are dense beside the queries. Prefix tiles are
//   walked first, then own tiles; each tile has one source. Every prefix key is visible.
//
//   Causal own keys: with `causal` a query sees its own rows up to itself. Tiles wholly below every
//   query skip the mask.
//
//   Cross (`cu_k`): the keys are a run of their own, causal counting from each run's start.
//
// bf16 operands (DT16<0>): diffusion transformer values carry outliers that could overflow f16.
//
// Int8 Q.K form (`I8`): scores on v_wmma_i32_16x16x16_iu8, P.V stays bf16. Codes follow
// quant_act_i8g: per (row, head) scale amax / 127 (1 for an all-zero row), code rint(x / scale)
// clamped to +-127. gfx1151 has the same iu8 WMMA as gfx1201 but a wider fragment (sixteen
// consecutive k a lane, not eight split by half), so the query and key gathers lose their * 8 * h
// term and read 16 bytes where libr4d read 8.
//
// FP8 P.V form (`PV8`): V as E4M3 codes with a scale per column, P as E4M3 codes of 448 p. gfx1151
// has no fp8 matrix instruction (r2d_fp8_wmma.h), so both sides are widened exactly --
// r2d_fp8::e4m3_pk for V, cvt_pk_fp8_f32 + e4m3_pk for P -- and P.V runs on the bf16 WMMA. The
// codes and the arithmetic are libr4d's; only the instruction differs.
//
// Porting (r2d_dt16.h is the specification): the score column -- the query -- is (lane & 15) on
// both parts, so the softmax algebra and the swap16 row reductions are unchanged; a gfx1151 lane's
// element e is key 2*e + (lane>>4) instead of key 8*(lane>>4) + e, so every gather reads 32 bytes at
// the un-split offset, the mask uses key 2*e + h, the P fragment is assembled across the half-pair
// (p16w), the V^T tile a lane reads is sixteen consecutive keys of one dim, and the store scatters
// to head dim 2*e + h.
//
// The wide form (head 384 to 1152, one head a segment, bidirectional): a lane cannot hold a
// 1152-wide output row, so the head is split across the workgroup's eight waves and the partial
// scores are summed through LDS in fixed wave order (run-to-run deterministic). V^T is read
// straight from global, as libr4d does, but by gather: gfx1151 has no transposing global load, and
// an LDS slab of V^T cannot be per-wave here (LDS is the workgroup's, so eight waves' slabs would
// not fit beside the partial-score plane) -- so a lane's A fragment is sixteen strided 16-bit loads
// of one dim, which the half-wave coalesces into one 32-byte transaction a key. That gather is this
// kernel's tuning debt: sixteen loads an instruction step against one WMMA.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_dt16.h"

#include <cmath>
#include <type_traits>


typedef int v4i_ps __attribute__((ext_vector_type(4)));   // an iu8 A/B fragment: sixteen int8
typedef int v8i_ps __attribute__((ext_vector_type(8)));

/* quant_act_i8g codes for four values against `inv` = 1 / scale, packed into one dword. */
__device__ __forceinline__ uint32_t ps_q8x4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float x) {
        return (uint32_t)((int)rintf(fminf(fmaxf(x * inv, -127.0f), 127.0f)) & 0xff);
    };
    return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}
__device__ __forceinline__ float ps_lo(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
__device__ __forceinline__ float ps_hi(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ __forceinline__ float ps_amax8(uint4 u) {
    return fmaxf(fmaxf(fmaxf(fabsf(ps_lo(u.x)), fabsf(ps_hi(u.x))),
                       fmaxf(fabsf(ps_lo(u.y)), fabsf(ps_hi(u.y)))),
                 fmaxf(fmaxf(fabsf(ps_lo(u.z)), fabsf(ps_hi(u.z))),
                       fmaxf(fabsf(ps_lo(u.w)), fabsf(ps_hi(u.w)))));
}
// log2(448) less 2^-16: exp2 of it is 448 (1 - 1.1e-5), under 448 with room for the hardware
// exp2's error, and still the E4M3 code of 448.
constexpr float kPsLog448 = 8.8073397f;
// log2(127) slightly under 127 so exp2((s - smax)*qs + kPsLog127) stays in [0, 127] for int8 P.V.
constexpr float kPsLog127 = 6.9886840f;

__device__ __forceinline__ uint2 ps_q8x8(uint4 u, float inv) {
    return make_uint2(ps_q8x4(ps_lo(u.x), ps_hi(u.x), ps_lo(u.y), ps_hi(u.y), inv),
                      ps_q8x4(ps_lo(u.z), ps_hi(u.z), ps_lo(u.w), ps_hi(u.w), inv));
}
/* Sixteen dims (the gfx1151 fragment's k run) as sixteen codes, in dim order. */
__device__ __forceinline__ uint4 ps_q8x16(uint4 a, uint4 b, float inv) {
    const uint2 lo = ps_q8x8(a, inv), hi = ps_q8x8(b, inv);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ uint32_t ps_q7x4(float a, float b, float c, float d, int& qsum) {
    const int qa = min(max((int)rintf(a), 0), 127);
    const int qb = min(max((int)rintf(b), 0), 127);
    const int qc = min(max((int)rintf(c), 0), 127);
    const int qd = min(max((int)rintf(d), 0), 127);
    qsum += qa + qb + qc + qd;
    return (uint32_t)qa | ((uint32_t)qb << 8) | ((uint32_t)qc << 16) | ((uint32_t)qd << 24);
}
__device__ __forceinline__ v8i_ps ps_mmai8(v4i_ps a, v4i_ps b, v8i_ps c) {
    return r2d_wmma_iu8<true, true>(a, b, c);
}

template<int HD, int GQA, int NQB, int TILE, bool I8, bool PV8>
__global__ __launch_bounds__(NQB * GQA * 32)
void r2d_attn_ps_kernel(const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
                         const int8_t* __restrict__ gk8, const float* __restrict__ gks,
                         const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
                         const int* __restrict__ cu, const int* __restrict__ cuk, int num_seqs,
                         const int* __restrict__ used, const int* __restrict__ bt, int bt_pitch,
                         const uint16_t* __restrict__ kvc, int kv_heads,
                         float scale, int causal, int q_ld, int k_ld, int k8_ld, int ks_ld,
                         int v_ld, int o_ld, const float* __restrict__ gvs,
                         const int* __restrict__ modes, const float* __restrict__ biases,
                         int total_q)
{
    typedef DT16<0> D;
    typedef D::frag frag16;
    typedef typename std::conditional<I8, v4i_ps, frag16>::type qfrag;

    constexpr int NWARPS = NQB * GQA;
    constexpr int NTHR   = NWARPS * 32;
    constexpr int BQ     = NQB * 16;
    constexpr int NKS    = HD / 16;
    constexpr int MT     = TILE / 16;
    constexpr int KSTR   = HD + 8;
    constexpr int VSTR   = TILE + 8;
    constexpr int DG     = HD / 8;             // eight-dim groups in a row (a V^T unit's dims)
    constexpr int DG16   = HD / 16;            // sixteen-dim groups in a row (a K item a lane)
    constexpr int KGRP   = TILE / 8;
    constexpr int KITEMS = TILE * DG16;
    constexpr int KP     = (KITEMS + NTHR - 1) / NTHR;
    constexpr int NTR    = KGRP * DG;
    constexpr int LGRP   = NTHR / 8;
    constexpr int VP     = (NTR + LGRP - 1) / LGRP;
    constexpr float GROW = D::GROW;
    constexpr int BS     = 16;                 // the paged block, libr4d's (block_size == 16)
    // Int8 key tile: HD bytes per row padded to a multiple of 16 (144 at head 128). A lane holds
    // sixteen consecutive dims of one key, which is the gfx1151 iu8 A fragment.
    constexpr int KSTR8  = HD + 16;
    constexpr int K8G    = HD / 16;
    constexpr int K8P    = (TILE * K8G + NTHR - 1) / NTHR;
    static_assert(HD % 16 == 0 && TILE % 16 == 0, "geometry");
    static_assert(!I8 || (DG16 == K8G && K8G == 8 && NTHR % 8 == 0),
                  "an int8 key is eight lanes of sixteen dims");
    static_assert(!PV8 || (GQA == 1 && KGRP * DG16 == LGRP), "one E4M3 V unit a thread");

    __shared__ __align__(16) uint16_t sK[I8 ? 8 : TILE * KSTR];
    __shared__ __align__(16) int8_t   sK8[I8 ? TILE * KSTR8 : 16];
    __shared__ __align__(16) float    sKs[I8 ? TILE : 4];
    __shared__ __align__(16) uint16_t sV[HD * VSTR];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = lane & 15, h = lane >> 4;
    const int g   = warp % GQA;
    const int qbi = warp / GQA;
    const int kvh = blockIdx.y;
    const int hq  = kvh * GQA + g;

    // Flat grid over all sequences' query blocks: block b is the b-th BQ-row block counting through
    // the sequences in order, instead of (longest sequence) x (sequences).
    // Validate the reference variant's device metadata before any address arithmetic or write.
    // Every block checks the whole batch, so an invalid later segment cannot leave a partial result.
    if (modes) {
        for (int sequence = 0; sequence < num_seqs; ++sequence) {
            const int64_t begin = cu[sequence], end = cu[sequence + 1];
            const int64_t first = modes[3 * sequence + 1], last = modes[3 * sequence + 2];
            if (begin < 0 || begin >= end || end > total_q || first < begin ||
                first > last || last > end ||
                (biases[sequence] != -INFINITY &&
                 (!isfinite(biases[sequence]) || fabsf(biases[sequence]) > 16.0f))) return;
        }
    }
    int seq = -1, q0 = 0;
    int64_t block = blockIdx.x;
    for (int sequence = 0; sequence < num_seqs; ++sequence) {
        const int64_t length = (int64_t)cu[sequence + 1] - cu[sequence];
        const int64_t blocks = (length + BQ - 1) / BQ;
        if (block < blocks) { seq = sequence; q0 = (int)(block * BQ); break; }
        block -= blocks;
    }
    if (seq < 0) return;
    const int s0 = cu[seq], slen = cu[seq + 1] - s0;
    if (slen <= 0 || q0 >= slen) return;
    const int qlast = (int)min((int64_t)q0 + BQ, (int64_t)slen) - 1;
    const int P = used ? used[seq] : 0;
    // Own keys: beside the queries, or (`cuk`, attn_cross) a run of their own; a query sees key j
    // of its run, counted from the run's start, when j <= its own row with `causal`.
    const int ks0 = cuk ? cuk[seq] : s0, klen = cuk ? cuk[seq + 1] - ks0 : slen;
    const int ke = causal ? min(qlast + 1, klen) : klen;   // own keys any query here can see

    const float mul = scale * 1.44269504089f;
    const int  qpos = q0 + qbi * 16 + c;
    const bool live = qpos < slen;
    const int ref_begin = modes ? modes[3 * seq + 1] - s0 : 0;
    const int ref_end = modes ? modes[3 * seq + 2] - s0 : 0;
    const float bias = biases ? biases[seq] * 1.44269504089f : 0.0f;
    const bool isolate = bias == -INFINITY;
    const bool ref_query = isolate && qpos >= ref_begin && qpos < ref_end;
    const bool boost = !isolate && bias != 0.0f && ref_begin < ref_end && qpos >= ref_end;

    // The query: bf16 fragments pre-multiplied by the softmax scale, or int8 codes against the row
    // absmax (a lane holds sixteen consecutive dims, lanes c and c+16 the same row) with the scale
    // in `qs`, applied to the integer score.
    qfrag qf[NKS];
    float qs = mul;
    {
        const int qrow = live ? qpos : slen - 1;
        const uint16_t* qp = gq + (long)(s0 + qrow) * q_ld + (long)hq * HD;
        if constexpr (I8) {
            uint4 qu[NKS], qv[NKS];
            float am = 0.0f;
            #pragma unroll
            for (int t = 0; t < NKS; ++t) {
                qu[t] = *(const uint4*)(qp + 16 * t);
                qv[t] = *(const uint4*)(qp + 16 * t + 8);
                am = fmaxf(am, fmaxf(ps_amax8(qu[t]), ps_amax8(qv[t])));
            }
            am = fmaxf(am, swap16(am));
            const float sq = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            qs = sq * mul;
            const float inv = 1.0f / sq;
            #pragma unroll
            for (int t = 0; t < NKS; ++t) {
                const uint4 w = ps_q8x16(qu[t], qv[t], inv);
                qf[t] = (v4i_ps){ (int)w.x, (int)w.y, (int)w.z, (int)w.w };
            }
        } else {
            #pragma unroll
            for (int t = 0; t < NKS; ++t) {
                const uint4 u0 = *(const uint4*)(qp + 16 * t);
                const uint4 u1 = *(const uint4*)(qp + 16 * t + 8);
                auto cv = [&](uint32_t w) {
                    return D::pk(__builtin_bit_cast(float, w << 16) * mul,
                                 __builtin_bit_cast(float, w & 0xffff0000u) * mul);
                };
                const uint32_t w8[8] = { cv(u0.x), cv(u0.y), cv(u0.z), cv(u0.w),
                                         cv(u1.x), cv(u1.y), cv(u1.z), cv(u1.w) };
                qf[t] = D::mk(w8);
            }
        }
    }

    float m_ref = -3.0e38f, soff = 3.0e38f, l_i = 0.0f;
    v8f acc[NKS];
    #pragma unroll
    for (int t = 0; t < NKS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

    const int vj = tid & 7, lgi = tid >> 3;
    const uint16_t* kbase = gk + (long)kvh * HD;
    const uint16_t* vbase = gv + (long)kvh * HD;
    const int* btrow = bt ? bt + (long)seq * bt_pitch : nullptr;

    // The K row of key `kk` of the current source; its V row is `vrow`.
    auto krow = [&](bool pre, int kk) -> const uint16_t* {
        if (!pre) return kbase + (long)(ks0 + kk) * k_ld;
        const int blk = btrow[kk / BS];
        return kvc + ((long)(blk * kv_heads + kvh) * BS + (kk % BS)) * (2 * HD);
    };
    auto vrow = [&](bool pre, int kk) -> const uint16_t* {
        if (!pre) return vbase + (long)(ks0 + kk) * v_ld;
        const int blk = btrow[kk / BS];
        return kvc + ((long)(blk * kv_heads + kvh) * BS + (kk % BS)) * (2 * HD) + HD;
    };

    const int ntp = (P + TILE - 1) / TILE, nts = (ke + TILE - 1) / TILE;
    for (int ti = 0; ti < ntp + nts; ++ti) {
        const bool pre = ti < ntp;
        const int k0 = pre ? ti * TILE : (ti - ntp) * TILE;
        const int klim = pre ? P : ke;
        const bool mask = (k0 + TILE > klim) || (!pre && causal && k0 + TILE - 1 > q0);

        // An int8 own tile is K8P sixteen-byte pieces per thread plus a scale from each of the
        // first TILE threads; otherwise bf16 rows, sixteen dims a lane (an int8 prefix tile is
        // quantised below).
        const bool own8 = I8 && !pre;
        uint4 kr[KP > K8P ? KP : K8P], kr2[KP], vr[VP];
        float ksr = 0.0f;
        if (own8) {
            #pragma unroll
            for (int p = 0; p < K8P; ++p) {
                const int i = tid + p * NTHR;
                if ((TILE * K8G) % NTHR == 0 || i < TILE * K8G) {
                    const int key = i / K8G, gg = i % K8G;
                    const int kk = (k0 + key < klim) ? k0 + key : klim - 1;
                    kr[p] = *(const uint4*)(gk8 + (long)(ks0 + kk) * k8_ld + (long)kvh * HD +
                                            gg * 16);
                }
            }
            if (tid < TILE) {
                const int kk = (k0 + tid < klim) ? k0 + tid : klim - 1;
                ksr = gks[(long)(ks0 + kk) * ks_ld + kvh];
            }
        } else {
            #pragma unroll
            for (int p = 0; p < KP; ++p) {
                const int i = tid + p * NTHR;
                if (KITEMS % NTHR == 0 || i < KITEMS) {
                    const int key = i / DG16, gg = i % DG16;
                    const int kk = (k0 + key < klim) ? k0 + key : klim - 1;
                    const uint16_t* rp = krow(pre, kk) + gg * 16;
                    kr[p]  = *(const uint4*)rp;
                    kr2[p] = *(const uint4*)(rp + 8);
                }
            }
        }
        if constexpr (PV8) {
            // One 16-byte unit a thread: eight keys of sixteen dims, transposed in registers to
            // lane j's dim pair 2j, 2j+1 (r2d_common.h's load_tr_b128).
            const int kk0 = k0 + (lgi / DG16) * 8 + vj;
            const int kk = (kk0 < klim) ? kk0 : klim - 1;
            const uint8_t* v8p = (const uint8_t*)gv + (long)(ks0 + kk) * v_ld + (long)kvh * HD;
            vr[0] = __builtin_bit_cast(uint4, load_tr_b128(v8p + (lgi % DG16) * 16));
        } else {
            #pragma unroll
            for (int r = 0; r < VP; ++r) {
                const int u = lgi + r * LGRP;
                if (NTR % LGRP == 0 || u < NTR) {
                    const int kg = u % KGRP, dg = u / KGRP;
                    const int kk0 = k0 + kg * 8 + vj;
                    const int kk = (kk0 < klim) ? kk0 : klim - 1;
                    vr[r] = __builtin_bit_cast(uint4, load_tr_b128(vrow(pre, kk) + dg * 8));
                }
            }
        }
        // Int8 prefix key: row absmax over its eight lanes of sixteen dims, then sixteen codes.
        uint4 kq8[KP];
        float kqs[KP];
        if (I8 && pre) {
            #pragma unroll
            for (int p = 0; p < KP; ++p) {
                float am = fmaxf(ps_amax8(kr[p]), ps_amax8(kr2[p]));
                am = r2d_xor_max<8>(am);
                kqs[p] = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
                kq8[p] = ps_q8x16(kr[p], kr2[p], 1.0f / kqs[p]);
            }
        }

        lds_barrier();
        if constexpr (PV8) {
            // Lane j holds dims 2 j and 2 j + 1 of the group's eight keys as 16-bit pairs: the two
            // even bytes are one V^T row, the two odd bytes the next, each widened to f16 (E4M3 is
            // exact in f16, so P.V runs on v_dot2c_f32_f16 at 2x the rate of emulated bf16 WMMA).
            const int row = (lgi % DG16) * 16 + 2 * vj, col = (lgi / DG16) * 8;
            const uint32_t w[4] = { vr[0].x, vr[0].y, vr[0].z, vr[0].w };
            const uint32_t e0 = byte_gather(w[0], w[1], 0), e1 = byte_gather(w[2], w[3], 0);
            const uint32_t o0 = byte_gather(w[0], w[1], 1), o1 = byte_gather(w[2], w[3], 1);
            *(uint4*)&sV[row * VSTR + col] =
                make_uint4(DT16<1>::pkv(r2d_fp8::e4m3_pk<false>(e0)),
                           DT16<1>::pkv(r2d_fp8::e4m3_pk<true>(e0)),
                           DT16<1>::pkv(r2d_fp8::e4m3_pk<false>(e1)),
                           DT16<1>::pkv(r2d_fp8::e4m3_pk<true>(e1)));
            *(uint4*)&sV[(row + 1) * VSTR + col] =
                make_uint4(DT16<1>::pkv(r2d_fp8::e4m3_pk<false>(o0)),
                           DT16<1>::pkv(r2d_fp8::e4m3_pk<true>(o0)),
                           DT16<1>::pkv(r2d_fp8::e4m3_pk<false>(o1)),
                           DT16<1>::pkv(r2d_fp8::e4m3_pk<true>(o1)));
        } else {
            #pragma unroll
            for (int r = 0; r < VP; ++r) {
                const int u = lgi + r * LGRP;
                if (NTR % LGRP == 0 || u < NTR) {
                    const int kg = u % KGRP, dg = u / KGRP;
                    *(uint4*)&sV[(dg * 8 + vj) * VSTR + kg * 8] = vr[r];
                }
            }
        }
        if constexpr (I8) {
            if (!pre) {
                #pragma unroll
                for (int p = 0; p < K8P; ++p) {
                    const int i = tid + p * NTHR;
                    if ((TILE * K8G) % NTHR == 0 || i < TILE * K8G)
                        *(uint4*)&sK8[(i / K8G) * KSTR8 + (i % K8G) * 16] = kr[p];
                }
                if (tid < TILE) sKs[tid] = ksr;
            } else {
                #pragma unroll
                for (int p = 0; p < KP; ++p) {
                    const int i = tid + p * NTHR;
                    if (KITEMS % NTHR == 0 || i < KITEMS) {
                        *(uint4*)&sK8[(i / DG16) * KSTR8 + (i % DG16) * 16] = kq8[p];
                        if (i % DG16 == 0) sKs[i / DG16] = kqs[p];
                    }
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < KP; ++p) {
                const int i = tid + p * NTHR;
                if (KITEMS % NTHR == 0 || i < KITEMS) {
                    uint16_t* d = &sK[(i / DG16) * KSTR + (i % DG16) * 16];
                    *(uint4*)d       = kr[p];
                    *(uint4*)(d + 8) = kr2[p];
                }
            }
        }
        lds_barrier();

        if constexpr (PV8) {
            // The whole tile's scores, one exact running max over them, P as E4M3 codes of 448 p,
            // then the tile's P.V. The max is kept in the scores' own units (the int8 form's are
            // unscaled, `qs` being one positive factor a row), so s - max is at most 0 exactly and
            // x = exp2((s - max) qs + kPsLog448) cannot pass exp2(kPsLog448) < 448. x is 448 p up
            // to a factor common to every key, which the row sum shares.
            float sc[MT][8];
            #pragma unroll
            for (int mt = 0; mt < MT; mt += (I8 ? 2 : 1)) {
                if constexpr (I8) {
                    // Two blocks' int8 chains interleaved: each WMMA waits on the one two back.
                    v8i_ps s0 = (v8i_ps){0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
                    const int8_t* r0 = &sK8[(mt * 16 + c) * KSTR8];
                    const int8_t* r1 = r0 + 16 * KSTR8;
                    #pragma unroll
                    for (int t0 = 0; t0 < NKS; t0 += 4) {
                        v4i_ps k0[4], k1[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint4 u0 = *(const uint4*)(r0 + 16 * (t0 + j));
                            const uint4 u1 = *(const uint4*)(r1 + 16 * (t0 + j));
                            k0[j] = (v4i_ps){ (int)u0.x, (int)u0.y, (int)u0.z, (int)u0.w };
                            k1[j] = (v4i_ps){ (int)u1.x, (int)u1.y, (int)u1.z, (int)u1.w };
                        }
                        sched_barrier();
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            s0 = ps_mmai8(k0[j], qf[t0 + j], s0);
                            s1 = ps_mmai8(k1[j], qf[t0 + j], s1);
                        }
                    }
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const v8i_ps si = b ? s1 : s0;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e)
                            sc[mt + b][e] = (float)si[e] * sKs[(mt + b) * 16 + 2 * e + h];
                    }
                } else {
                    v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
                    const uint16_t* kr2p = &sK[(mt * 16 + c) * KSTR];
                    #pragma unroll
                    for (int t0 = 0; t0 < NKS; t0 += 4) {
                        frag16 kf[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint4 u0 = *(const uint4*)(kr2p + 16 * (t0 + j));
                            const uint4 u1 = *(const uint4*)(kr2p + 16 * (t0 + j) + 8);
                            const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w,
                                                     u1.x, u1.y, u1.z, u1.w };
                            kf[j] = D::mk(w8);
                        }
                        sched_barrier();
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) s = D::wmma(kf[j], qf[t0 + j], s);
                    }
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sc[mt][e] = s[e];
                }
            }
            if (mask) {
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int kq0 = k0 + mt * 16 + h;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int key = kq0 + 2 * e;
                        const bool ok = key < klim && (pre || !causal || key <= qpos);
                        sc[mt][e] = ok ? sc[mt][e] : -INFINITY;
                    }
                }
            }
            float smax = sc[0][0];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int e = 0; e < 8; ++e) smax = fmaxf(smax, sc[mt][e]);
            if (wave_any(smax > m_ref)) {
                const float rmax  = fmaxf(smax, swap16(smax));
                const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = ex2(I8 ? (m_ref - mnew) * qs : m_ref - mnew);
                #pragma unroll
                for (int t = 0; t < NKS; ++t)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[t][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                float x[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float d = sc[mt][e] - m_ref;
                    x[e] = ex2(I8 ? __builtin_fmaf(d, qs, kPsLog448) : d + kPsLog448);
                }
                l_i += ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
                // P as E4M3 codes, widened to f16 (exact) for v_dot2c_f32_f16 P.V.
                typedef DT16<1> DF16;
                uint32_t pw[4];
                int w0 = r2d_fp8::cvt_pk_fp8_f32(x[0], x[1], 0, false);
                w0 = r2d_fp8::cvt_pk_fp8_f32(x[2], x[3], w0, true);
                int w1 = r2d_fp8::cvt_pk_fp8_f32(x[4], x[5], 0, false);
                w1 = r2d_fp8::cvt_pk_fp8_f32(x[6], x[7], w1, true);
                pw[0] = DF16::pkv(r2d_fp8::e4m3_pk<false>((uint32_t)w0));
                pw[1] = DF16::pkv(r2d_fp8::e4m3_pk<true>((uint32_t)w0));
                pw[2] = DF16::pkv(r2d_fp8::e4m3_pk<false>((uint32_t)w1));
                pw[3] = DF16::pkv(r2d_fp8::e4m3_pk<true>((uint32_t)w1));
                uint32_t pw16[8];
                p16w<DF16>(pw, pw16);
                const DF16::frag p16 = DF16::mk(pw16);
                const uint16_t* vr2 = &sV[c * VSTR + mt * 16];
                #pragma unroll
                for (int t0 = 0; t0 < NKS; t0 += 4) {
                    DF16::frag vf[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 u0 = *(const uint4*)(vr2 + (t0 + j) * 16 * VSTR);
                        const uint4 u1 = *(const uint4*)(vr2 + (t0 + j) * 16 * VSTR + 8);
                        const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w,
                                                 u1.x, u1.y, u1.z, u1.w };
                        vf[j] = DF16::mk(w8);
                    }
                    sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[t0 + j] = DF16::wmma(vf[j], p16, acc[t0 + j]);
                }
            }
            continue;
        }

        #pragma unroll 1
        for (int mt = 0; mt < MT; ++mt) {
            // Scores of 16 keys, in log2 units once multiplied by `qs` (int8 only; the bf16 query
            // already carries the scale).
            float sc[8];
            if constexpr (I8) {
                v8i_ps si = (v8i_ps){0, 0, 0, 0, 0, 0, 0, 0};
                const int8_t* kr2p = &sK8[(mt * 16 + c) * KSTR8];
                #pragma unroll
                for (int t0 = 0; t0 < NKS; t0 += 4) {
                    v4i_ps kf[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (t0 + j < NKS) {
                            const uint4 u = *(const uint4*)(kr2p + 16 * (t0 + j));
                            kf[j] = (v4i_ps){ (int)u.x, (int)u.y, (int)u.z, (int)u.w };
                        }
                    sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (t0 + j < NKS) si = ps_mmai8(kf[j], qf[t0 + j], si);
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) sc[e] = (float)si[e] * sKs[mt * 16 + 2 * e + h];
            } else {
                v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
                const uint16_t* kr2p = &sK[(mt * 16 + c) * KSTR];
                #pragma unroll
                for (int t0 = 0; t0 < NKS; t0 += 4) {
                    frag16 kf[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (t0 + j < NKS) {
                            const uint4 u0 = *(const uint4*)(kr2p + 16 * (t0 + j));
                            const uint4 u1 = *(const uint4*)(kr2p + 16 * (t0 + j) + 8);
                            const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w,
                                                     u1.x, u1.y, u1.z, u1.w };
                            kf[j] = D::mk(w8);
                        }
                    sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (t0 + j < NKS) s = D::wmma(kf[j], qf[t0 + j], s);
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) sc[e] = s[e];
            }
            if (mask) {
                const int kq0 = k0 + mt * 16 + h;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int key = kq0 + 2 * e;
                    const bool ok = key < klim && (pre || !causal || key <= qpos);
                    sc[e] = ok ? sc[e] : -INFINITY;
                }
            }

            if (boost || ref_query) {
                const int kq0 = k0 + mt * 16 + h;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int key = kq0 + 2 * e;
                    const bool ref_key = key >= ref_begin && key < ref_end;
                    if (boost && ref_key) sc[e] += bias;
                    if (ref_query && !ref_key) sc[e] = -INFINITY;
                }
            }

            // qs > 0, so the max of the scaled scores is the scaled max.
            float smax = sc[0];
            #pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);
            if (I8) smax *= qs;
            if (wave_any(smax > m_ref + GROW)) {
                const float rmax  = fmaxf(smax, swap16(smax));
                const float mnew  = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = ex2(m_ref - mnew);
                #pragma unroll
                for (int t = 0; t < NKS; ++t)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) acc[t][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
                soff  = -mnew;
            }

            // P to bf16 by truncation (one perm per pair): the downward bias cancels because the
            // row sum below uses the same truncated values.
            uint32_t pw[4];
            #pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const float a0 = I8 ? __builtin_fmaf(sc[e], qs, soff) : sc[e] + soff;
                const float a1 = I8 ? __builtin_fmaf(sc[e + 1], qs, soff) : sc[e + 1] + soff;
                pw[e >> 1] = bf16_pack_hi(__builtin_bit_cast(uint32_t, ex2(a0)),
                                          __builtin_bit_cast(uint32_t, ex2(a1)));
            }
            // Row sum from the packed P, so the denominator matches the values P.V used.
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                l_i += bf16w_lo(pw[e]) + bf16w_hi(pw[e]);
            uint32_t pw16[8];
            p16w<D>(pw, pw16);
            const frag16 p16 = D::mk(pw16);

            {
                const uint16_t* vr2 = &sV[c * VSTR + mt * 16];
                #pragma unroll
                for (int t0 = 0; t0 < NKS; t0 += 4) {
                    frag16 vf[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (t0 + j < NKS) {
                            const uint4 u0 = *(const uint4*)(vr2 + (t0 + j) * 16 * VSTR);
                            const uint4 u1 = *(const uint4*)(vr2 + (t0 + j) * 16 * VSTR + 8);
                            const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w,
                                                     u1.x, u1.y, u1.z, u1.w };
                            vf[j] = D::mk(w8);
                        }
                    sched_barrier();
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (t0 + j < NKS) acc[t0 + j] = D::wmma(vf[j], p16, acc[t0 + j]);
                }
            }
        }
    }

    if (!live) return;
    const float ls = l_i + swap16(l_i);
    const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    uint16_t* op = go + (long)(s0 + qpos) * o_ld + (long)hq * HD;
    // gfx1151: element e of the accumulator is head dim 2*e + (lane>>4), one value a lane, so the
    // store is a scatter of eight 16-bit values rather than one 16-byte write.
    #pragma unroll
    for (int t = 0; t < NKS; ++t) {
        float vsc[8];
        if constexpr (PV8) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) vsc[e] = gvs[(long)hq * HD + t * 16 + 2 * e + h];
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[t][e] *= vsc[e];
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            ((uint16_t*)op)[t * 16 + 2 * e + h] = f32_to_bf16(acc[t][e] * inv);
    }
}

// Full-rate non-DPP v_dot4c_i32_i8 attention kernel for gfx1030 (HD=128, GQA=1, qk=i8, pv=bf16).
// Avoids the emulated WMMA's cross-lane (DPP) moves on both Q.K and P.V:
//   * 8 waves (256 threads, BQ=128 queries/WG, TILE=64 keys/tile), 43.75 KiB LDS
//   * Each lane owns a 4x8 outer-product tile (32 non-DPP r2d_sdot4 per 3 ds_read_b128)
//   * V is quantized on the fly to per-(dim, 32-key half-tile) int8 (0 cross-lane shuffles)
//   * P is quantized per (query, 64-key-tile) against the tile's local max into [0, 127]
template<int NWARPS>
__global__ __launch_bounds__(NWARPS * 32)
void r2d_attn_ps_dot4_kernel(const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
                              const int8_t* __restrict__ gk8, const float* __restrict__ gks,
                              const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
                              const int* __restrict__ cu, const int* __restrict__ cuk, int num_seqs,
                              const int* __restrict__ used, const int* __restrict__ bt, int bt_pitch,
                              const uint16_t* __restrict__ kvc, int kv_heads,
                              float scale, int causal, int q_ld, int k_ld, int k8_ld, int ks_ld,
                              int v_ld, int o_ld)
{
    constexpr int HD = 128;
    constexpr int TILE = 64;
    constexpr int K_STRIDE = 68;    // padded from 64 -> 68 dwords: 16B aligned reads + low write conflicts
    constexpr int BQ = NWARPS * 16;
    constexpr int BS = 16;
    constexpr int SP_STRIDE = 20;   // 16 queries padded to 20 dwords: conflict-free + 16B aligned
    static_assert(NWARPS == 8, "256 threads map 2x128 to (2 half-tiles x HD=128 V dims)");

    __shared__ __align__(16) uint32_t sQ[32][BQ];
    __shared__ __align__(16) uint32_t sK[32][K_STRIDE];
    __shared__ __align__(16) uint32_t sV[16][HD];
    __shared__ __align__(16) uint32_t sP[NWARPS][16][SP_STRIDE];
    __shared__ __align__(16) float    sQs[BQ];
    __shared__ __align__(16) float    sKs[TILE];
    __shared__ __align__(16) float    sVs[2][HD];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int lq = lane >> 3, lk = lane & 7;
    const int kvh = blockIdx.y;
    const int hq = kvh;

    int seq = -1, q0 = 0;
    int64_t block = blockIdx.x;
    for (int sequence = 0; sequence < num_seqs; ++sequence) {
        const int64_t length = (int64_t)cu[sequence + 1] - cu[sequence];
        const int64_t blocks = (length + BQ - 1) / BQ;
        if (block < blocks) { seq = sequence; q0 = (int)(block * BQ); break; }
        block -= blocks;
    }
    if (seq < 0) return;
    const int s0 = cu[seq], slen = cu[seq + 1] - s0;
    if (slen <= 0 || q0 >= slen) return;
    const int qlast = (int)min((int64_t)q0 + BQ, (int64_t)slen) - 1;
    const int P = used ? used[seq] : 0;
    const int ks0 = cuk ? cuk[seq] : s0, klen = cuk ? cuk[seq + 1] - ks0 : slen;
    const int ke = causal ? min(qlast + 1, klen) : klen;
    const float mul = scale * 1.44269504089f;

    // Stage and quantize BQ=128 queries into sQ[32][BQ] (2 threads per query, 64 dims each).
    {
        const int ql = tid >> 1, hd_half = tid & 1;
        const int qrow = (q0 + ql < slen) ? (q0 + ql) : (slen - 1);
        const uint16_t* qp = gq + (long)(s0 + qrow) * q_ld + (long)hq * HD + hd_half * 64;
        uint4 qu[8];
        float am = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qu[i] = *(const uint4*)(qp + i * 8);
            am = fmaxf(am, ps_amax8(qu[i]));
        }
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        const float sq = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
        const float inv = 1.0f / sq;
        if (hd_half == 0) sQs[ql] = sq * mul;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint4 w = ps_q8x16(qu[2 * t], qu[2 * t + 1], inv);
            const int kw = hd_half * 16 + t * 4;
            sQ[kw + 0][ql] = w.x;
            sQ[kw + 1][ql] = w.y;
            sQ[kw + 2][ql] = w.z;
            sQ[kw + 3][ql] = w.w;
        }
    }
    lds_barrier();

    float qs[4], m_ref[4], l_i[4];
    float acc[4][16];
    const int q_local_base = warp * 16 + lq * 4;
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        qs[im] = sQs[q_local_base + im];
        m_ref[im] = -3.0e38f;
        l_i[im] = 0.0f;
        #pragma unroll
        for (int id = 0; id < 16; ++id) acc[im][id] = 0.0f;
    }

    const int vj = tid & 7, kg_row = tid >> 3;
    // Coalesced V staging (zero load_tr_b128): 8 warps = 2 half-tiles (32 keys) x 4 dim-quarters (32 dims).
    // Within each warp: 8 key-groups (vk = lane >> 2, 4 consecutive keys each) x 4 dim-groups (vd = lane & 3, 8 dims = 16B).
    const int v_ht = warp >> 2, v_qtr = warp & 3;
    const int v_vk = lane >> 2, v_vd = lane & 3;
    const int v_d0 = v_qtr * 32 + v_vd * 8;
    const uint16_t* kbase = gk + (long)kvh * HD;
    const uint16_t* vbase = gv + (long)kvh * HD;
    const int* btrow = bt ? bt + (long)seq * bt_pitch : nullptr;

    auto krow = [&](bool pre, int kk) -> const uint16_t* {
        if (!pre) return kbase + (long)(ks0 + kk) * k_ld;
        const int blk = btrow[kk / BS];
        return kvc + ((long)(blk * kv_heads + kvh) * BS + (kk % BS)) * (2 * HD);
    };
    auto vrow = [&](bool pre, int kk) -> const uint16_t* {
        if (!pre) return vbase + (long)(ks0 + kk) * v_ld;
        const int blk = btrow[kk / BS];
        return kvc + ((long)(blk * kv_heads + kvh) * BS + (kk % BS)) * (2 * HD) + HD;
    };

    const uint32_t* pq_base  = &sQ[0][q_local_base];
    const uint32_t* pk0_base = &sK[0][lk * 4];
    const uint32_t* pk1_base = &sK[0][32 + lk * 4];
    const uint32_t* pp_base  = &sP[warp][0][lq * 4];

    const int ntp = (P + TILE - 1) / TILE, nts = (ke + TILE - 1) / TILE;

    // Software-pipelined own-tile loader (pre == false): pure coalesced loads, no prefix branches.
    uint4 kr[2], vr[4];
    float kqs[2];
    float ksr = 0.0f;
    auto prefetch_own = [&](int ti_own) {
        const int k0_t = ti_own * TILE;
        const int klim_t = ke;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int key = kg_row + p * 32;
            const int kk = (k0_t + key < klim_t) ? (k0_t + key) : (klim_t - 1);
            kr[p] = *(const uint4*)(gk8 + (long)(ks0 + kk) * k8_ld + (long)kvh * HD + vj * 16);
        }
        if (tid < TILE) {
            const int kk = (k0_t + tid < klim_t) ? (k0_t + tid) : (klim_t - 1);
            ksr = gks[(long)(ks0 + kk) * ks_ld + kvh];
        }
        const int kbase_v = k0_t + v_ht * 32 + v_vk * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kk = (kbase_v + j < klim_t) ? (kbase_v + j) : (klim_t - 1);
            vr[j] = *(const uint4*)(vbase + (long)(ks0 + kk) * v_ld + v_d0);
        }
    };
    auto prefetch_pre = [&](int ti_pre) {
        const int k0_t = ti_pre * TILE;
        const int klim_t = P;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int key = kg_row + p * 32;
            const int kk = (k0_t + key < klim_t) ? (k0_t + key) : (klim_t - 1);
            const uint16_t* rp = krow(true, kk) + vj * 16;
            const uint4 u0 = *(const uint4*)rp;
            const uint4 u1 = *(const uint4*)(rp + 8);
            float am = fmaxf(ps_amax8(u0), ps_amax8(u1));
            am = r2d_xor_max<8>(am);
            kqs[p] = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            kr[p] = ps_q8x16(u0, u1, 1.0f / kqs[p]);
        }
        const int kbase_v = k0_t + v_ht * 32 + v_vk * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kk = (kbase_v + j < klim_t) ? (kbase_v + j) : (klim_t - 1);
            vr[j] = *(const uint4*)(vrow(true, kk) + v_d0);
        }
    };

    auto compute_tile = [&](bool pre, int k0, int klim, bool mask) {
        // ---- Q.K: 4x8 thread tile, 32 k-words = 128 dims, full-rate non-DPP r2d_sdot4 ----
        int si[4][8];
        #pragma unroll
        for (int im = 0; im < 4; ++im)
            #pragma unroll
            for (int in = 0; in < 8; ++in) si[im][in] = 0;

        #pragma unroll 2
        for (int kw = 0; kw < 32; ++kw) {
            const r2d_u32x4 q4  = *(const r2d_u32x4*)(pq_base  + kw * BQ);
            const r2d_u32x4 k0v = *(const r2d_u32x4*)(pk0_base + kw * K_STRIDE);
            const r2d_u32x4 k1v = *(const r2d_u32x4*)(pk1_base + kw * K_STRIDE);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    si[im][in]     = r2d_sdot4((int)q4[im], (int)k0v[in], si[im][in]);
                    si[im][in + 4] = r2d_sdot4((int)q4[im], (int)k1v[in], si[im][in + 4]);
                }
            }
        }

        float ks_v[8];
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            ks_v[in]     = sKs[lk * 4 + in];
            ks_v[in + 4] = sKs[32 + lk * 4 + in];
        }

        // ---- Online softmax + quantize P to [0, 127] into wave-private sP ----
        float tw[4];
        bool any_active = false;
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            float sc[8];
            if (!mask) {
                #pragma unroll
                for (int in = 0; in < 8; ++in) sc[in] = (float)si[im][in] * ks_v[in];
            } else {
                const int qr = q0 + q_local_base + im;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    float s0v = (float)si[im][in] * ks_v[in];
                    float s1v = (float)si[im][in + 4] * ks_v[in + 4];
                    const int key0 = k0 + lk * 4 + in;
                    const int key1 = k0 + 32 + lk * 4 + in;
                    if (!(key0 < klim && (pre || !causal || key0 <= qr))) s0v = -INFINITY;
                    if (!(key1 < klim && (pre || !causal || key1 <= qr))) s1v = -INFINITY;
                    sc[in]     = s0v;
                    sc[in + 4] = s1v;
                }
            }
            float smax = sc[0];
            #pragma unroll
            for (int in = 1; in < 8; ++in) smax = fmaxf(smax, sc[in]);
            smax = fmaxf(smax, __shfl_xor(smax, 1, 32));
            smax = fmaxf(smax, __shfl_xor(smax, 2, 32));
            smax = fmaxf(smax, __shfl_xor(smax, 4, 32));
            const bool active = smax > -3.0e38f;
            any_active = any_active || active;
            const float smax_s = active ? smax * qs[im] : -3.0e38f;
            if (smax_s > m_ref[im]) {
                const float mnew = fmaxf(smax_s, -3.0e38f);
                const float alpha = ex2(m_ref[im] - mnew);
                #pragma unroll
                for (int id = 0; id < 16; ++id) acc[im][id] *= alpha;
                l_i[im] *= alpha;
                m_ref[im] = mnew;
            }
            tw[im] = active ? ex2(smax_s - m_ref[im]) : 0.0f;
            float x[8];
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                x[in] = active ? ex2(__builtin_fmaf(sc[in] - smax, qs[im], kPsLog127)) : 0.0f;
            }
            int qsum = 0;
            const uint32_t p0 = ps_q7x4(x[0], x[1], x[2], x[3], qsum);
            const uint32_t p1 = ps_q7x4(x[4], x[5], x[6], x[7], qsum);
            qsum += __shfl_xor(qsum, 1, 32);
            qsum += __shfl_xor(qsum, 2, 32);
            qsum += __shfl_xor(qsum, 4, 32);
            l_i[im] += (float)qsum * tw[im];
            sP[warp][lk][lq * 4 + im]     = p0;
            sP[warp][8 + lk][lq * 4 + im] = p1;
        }
        if (!wave_any(any_active)) return;
        // Wave-local visibility of sP writes before P.V reads (all 32 lanes in lockstep).
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        // ---- P.V: 2 dim-passes x 2 half-tiles (32 keys each), full-rate non-DPP r2d_sdot4 ----
        #pragma unroll
        for (int dp = 0; dp < 2; ++dp) {
            sched_barrier();
            const uint32_t* pv0_base = &sV[0][dp * 64 + lk * 4];
            const uint32_t* pv1_base = &sV[0][dp * 64 + 32 + lk * 4];
            #pragma unroll 1
            for (int ht = 0; ht < 2; ++ht) {
                int pv[4][8];
                #pragma unroll
                for (int im = 0; im < 4; ++im)
                    #pragma unroll
                    for (int in = 0; in < 8; ++in) pv[im][in] = 0;

                const int kw0 = ht * 8;
                #pragma unroll 2
                for (int kw = kw0; kw < kw0 + 8; ++kw) {
                    const r2d_u32x4 p4  = *(const r2d_u32x4*)(pp_base  + kw * SP_STRIDE);
                    const r2d_u32x4 v0v = *(const r2d_u32x4*)(pv0_base + kw * HD);
                    const r2d_u32x4 v1v = *(const r2d_u32x4*)(pv1_base + kw * HD);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        #pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            pv[im][in]     = r2d_sdot4((int)p4[im], (int)v0v[in], pv[im][in]);
                            pv[im][in + 4] = r2d_sdot4((int)p4[im], (int)v1v[in], pv[im][in + 4]);
                        }
                    }
                }
                float vs0[4], vs1[4];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    vs0[in] = sVs[ht][dp * 64 + lk * 4 + in];
                    vs1[in] = sVs[ht][dp * 64 + 32 + lk * 4 + in];
                }
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const float twi = tw[im];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        acc[im][dp * 8 + in]     = __builtin_fmaf((float)pv[im][in],     twi * vs0[in], acc[im][dp * 8 + in]);
                        acc[im][dp * 8 + in + 4] = __builtin_fmaf((float)pv[im][in + 4], twi * vs1[in], acc[im][dp * 8 + in + 4]);
                    }
                }
            }
        }
    };

    auto stage_kv = [&](bool pre) {
        float vsv[8];
        uint32_t vpack[8];
        {
            const uint32_t w0[4] = { vr[0].x, vr[0].y, vr[0].z, vr[0].w };
            const uint32_t w1[4] = { vr[1].x, vr[1].y, vr[1].z, vr[1].w };
            const uint32_t w2[4] = { vr[2].x, vr[2].y, vr[2].z, vr[2].w };
            const uint32_t w3[4] = { vr[3].x, vr[3].y, vr[3].z, vr[3].w };
            #pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                const float a0 = ps_lo(w0[dp]), a1 = ps_lo(w1[dp]), a2 = ps_lo(w2[dp]), a3 = ps_lo(w3[dp]);
                float am0 = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
                am0 = fmaxf(am0, __shfl_xor(am0, 4, 32));
                am0 = fmaxf(am0, __shfl_xor(am0, 8, 32));
                am0 = fmaxf(am0, __shfl_xor(am0, 16, 32));
                const float sv0 = am0 > 0.0f ? am0 * (1.0f / 127.0f) : 1.0f;
                vsv[dp * 2 + 0] = sv0;
                vpack[dp * 2 + 0] = ps_q8x4(a0, a1, a2, a3, 1.0f / sv0);

                const float b0 = ps_hi(w0[dp]), b1 = ps_hi(w1[dp]), b2 = ps_hi(w2[dp]), b3 = ps_hi(w3[dp]);
                float am1 = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
                am1 = fmaxf(am1, __shfl_xor(am1, 4, 32));
                am1 = fmaxf(am1, __shfl_xor(am1, 8, 32));
                am1 = fmaxf(am1, __shfl_xor(am1, 16, 32));
                const float sv1 = am1 > 0.0f ? am1 * (1.0f / 127.0f) : 1.0f;
                vsv[dp * 2 + 1] = sv1;
                vpack[dp * 2 + 1] = ps_q8x4(b0, b1, b2, b3, 1.0f / sv1);
            }
        }
        lds_barrier();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int key = kg_row + p * 32;
            const int kw = vj * 4;
            sK[kw + 0][key] = kr[p].x;
            sK[kw + 1][key] = kr[p].y;
            sK[kw + 2][key] = kr[p].z;
            sK[kw + 3][key] = kr[p].w;
            if (pre && vj == 0) sKs[key] = kqs[p];
        }
        if (!pre && tid < TILE) sKs[tid] = ksr;
        *(uint4*)&sV[v_ht * 8 + v_vk][v_d0 + 0] = make_uint4(vpack[0], vpack[1], vpack[2], vpack[3]);
        *(uint4*)&sV[v_ht * 8 + v_vk][v_d0 + 4] = make_uint4(vpack[4], vpack[5], vpack[6], vpack[7]);
        if (v_vk == 0) {
            *(float4*)&sVs[v_ht][v_d0 + 0] = make_float4(vsv[0], vsv[1], vsv[2], vsv[3]);
            *(float4*)&sVs[v_ht][v_d0 + 4] = make_float4(vsv[4], vsv[5], vsv[6], vsv[7]);
        }
        lds_barrier();
    };

    // 1. Paged prefix tiles (if any).
    if (ntp > 0) {
        prefetch_pre(0);
        for (int ti = 0; ti < ntp; ++ti) {
            const int k0 = ti * TILE;
            const bool mask = (k0 + TILE > P);
            stage_kv(true);
            if (ti + 1 < ntp) prefetch_pre(ti + 1);
            else if (nts > 0) prefetch_own(0);
            sched_barrier();
            compute_tile(true, k0, P, mask);
        }
    } else if (nts > 0) {
        prefetch_own(0);
    }

    // 2. Own dense tiles (hot path: pre == false compile-time constant).
    for (int ti = 0; ti < nts; ++ti) {
        const int k0 = ti * TILE;
        const bool mask = (k0 + TILE > ke) || (causal && k0 + TILE - 1 > q0);
        stage_kv(false);
        if (ti + 1 < nts) prefetch_own(ti + 1);
        sched_barrier();
        compute_tile(false, k0, ke, mask);
    }

    // Coalesced BF16 output store (4 contiguous dims per group).
    const bool vec_ok = ((uintptr_t)go & 7) == 0;
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        const int qpos = q0 + q_local_base + im;
        if (qpos >= slen) continue;
        const float inv = (l_i[im] > 0.0f) ? (1.0f / l_i[im]) : 0.0f;
        uint16_t* op = go + (long)(s0 + qpos) * o_ld + (long)hq * HD;
        #pragma unroll
        for (int dp = 0; dp < 2; ++dp) {
            const int d0 = dp * 64 + lk * 4;
            const int d1 = d0 + 32;
            if (vec_ok) {
                *(uint2*)(op + d0) = make_uint2(
                    r2d::pk_bf16(acc[im][dp * 8 + 0] * inv, acc[im][dp * 8 + 1] * inv),
                    r2d::pk_bf16(acc[im][dp * 8 + 2] * inv, acc[im][dp * 8 + 3] * inv));
                *(uint2*)(op + d1) = make_uint2(
                    r2d::pk_bf16(acc[im][dp * 8 + 4] * inv, acc[im][dp * 8 + 5] * inv),
                    r2d::pk_bf16(acc[im][dp * 8 + 6] * inv, acc[im][dp * 8 + 7] * inv));
            } else {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    op[d0 + in] = f32_to_bf16(acc[im][dp * 8 + in] * inv);
                    op[d1 + in] = f32_to_bf16(acc[im][dp * 8 + in + 4] * inv);
                }
            }
        }
    }
}

template<int HD, int GQA, int NQB, int TILE, bool I8, bool PV8>
static int r2d_attn_ps_launch(const void* q, const void* k, const void* k8, const float* ks,
                               const void* v, void* o, const int* cu, const int* cuk,
                               const int* used, const int* bt, int bt_pitch, const void* kvc,
                               int num_seqs, int max_q, int n_head_kv, float scale, int causal,
                               int q_ld, int k_ld, int k8_ld, int ks_ld, int v_ld, int o_ld,
                               const float* vs, hipStream_t s, const int* modes = nullptr,
                               const float* biases = nullptr)
{
    constexpr int BQ = NQB * 16;
    // At most total / BQ full blocks plus one partial block per sequence.
    const int64_t gx = ((int64_t)max_q + BQ - 1) / BQ + num_seqs;
    if (gx <= 0 || gx > 0x7fffffffLL) return -2;
    dim3 grid((unsigned)gx, n_head_kv, 1);
    hipLaunchKernelGGL((r2d_attn_ps_kernel<HD, GQA, NQB, TILE, I8, PV8>), grid,
                       dim3(NQB * GQA * 32), 0, s,
                       (const uint16_t*)q, (const uint16_t*)k, (const int8_t*)k8, ks,
                       (const uint16_t*)v, (uint16_t*)o, cu, cuk, num_seqs, used, bt, bt_pitch,
                       (const uint16_t*)kvc, n_head_kv, scale, causal, q_ld, k_ld, k8_ld, ks_ld,
                       v_ld, o_ld, vs, modes, biases, max_q);
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : -100 - (int)e;
}

/* head_dim 128 at gqa 1, 2, 4, 7 and 8, and 64 (an audio stream's heads) without a prefix or the
 * int8 and fp8 forms. Null `used`/`bt`/`kvc` means no prefix (the dense form). `max_q` is the total
 * query rows over all sequences and bounds the flat grid. Non-null `k8` selects the int8 Q.K form,
 * gqa 1 only. Non-null `vs` selects the fp8 P.V form, gqa 1 and no prefix only. */
static int r2d_attn_ps(const void* q, const void* k, const void* k8, const float* ks,
                        const void* v, void* o, const int* cu,
                        const int* used, const int* bt, int bt_pitch, const void* kvc,
                        int num_seqs, int max_q, int n_head, int n_head_kv, int head_dim,
                        float scale, int causal, int q_ld, int k_ld, int k8_ld, int ks_ld,
                        int v_ld, int o_ld, hipStream_t s, const float* vs = nullptr,
                        const int* cuk = nullptr, const int* modes = nullptr,
                        const float* biases = nullptr)
{
    if (n_head <= 0 || n_head_kv <= 0 || n_head_kv > 65535 || n_head % n_head_kv) return -2;
    if ((q_ld | k_ld | v_ld | o_ld) & 7) return -3;
    if (((uintptr_t)q & 15) || (k && ((uintptr_t)k & 15)) || ((uintptr_t)v & 15)) return -3;
    if (k8 && ((k8_ld & 15) || ((uintptr_t)k8 & 15) || !ks)) return -3;
    if (num_seqs <= 0 || max_q <= 0) return 0;
    const int gqa = n_head / n_head_kv;
    if (head_dim == 64) {
        if (k8 || vs || used || bt || kvc || modes || biases) return -1;
#define R2D_PS64(G, NQB)                                                                          \
        return r2d_attn_ps_launch<64, G, NQB, 64, false, false>(q, k, k8, ks, v, o, cu, cuk, used, \
                                                                 bt, bt_pitch, kvc, num_seqs,      \
                                                                 max_q, n_head_kv, scale, causal,  \
                                                                 q_ld, k_ld, k8_ld, ks_ld, v_ld,   \
                                                                 o_ld, nullptr, s)
        switch (gqa) {
            case 1: R2D_PS64(1, 16);
            case 2: R2D_PS64(2, 4);
            case 4: R2D_PS64(4, 2);
            case 8: R2D_PS64(8, 1);
            default: return -1;
        }
#undef R2D_PS64
    }
    if (head_dim != 128) return -1;
#define R2D_PS(G, NQB, T, I8)                                                                     \
    return r2d_attn_ps_launch<128, G, NQB, T, I8, false>(q, k, k8, ks, v, o, cu, cuk, used, bt,   \
                                                          bt_pitch, kvc, num_seqs, max_q,          \
                                                          n_head_kv, scale, causal, q_ld, k_ld,    \
                                                          k8_ld, ks_ld, v_ld, o_ld, nullptr, s,    \
                                                          modes, biases)
    /* Sixteen query tiles per workgroup at gqa 1: a workgroup streams its head's whole K and V
     * once, so more rows per workgroup divide that traffic (libr4d's tuning, inherited). */
    if (vs) {
        if (gqa != 1 || used || bt || kvc || modes || biases || (v_ld & 15) || ((uintptr_t)v & 15))
            return -1;
        if (k8)
            return r2d_attn_ps_launch<128, 1, 16, 64, true, true>(
                q, k, k8, ks, v, o, cu, cuk, used, bt, bt_pitch, kvc, num_seqs, max_q, n_head_kv,
                scale, causal, q_ld, k_ld, k8_ld, ks_ld, v_ld, o_ld, vs, s);
        return r2d_attn_ps_launch<128, 1, 16, 64, false, true>(
            q, k, k8, ks, v, o, cu, cuk, used, bt, bt_pitch, kvc, num_seqs, max_q, n_head_kv, scale,
            causal, q_ld, k_ld, k8_ld, ks_ld, v_ld, o_ld, vs, s);
    }
    if (k8) {
        if (gqa != 1 || modes || biases) return -1;
        constexpr int BQ = 8 * 16;
        const int64_t gx = ((int64_t)max_q + BQ - 1) / BQ + num_seqs;
        if (gx <= 0 || gx > 0x7fffffffLL) return -2;
        dim3 grid((unsigned)gx, n_head_kv, 1);
        hipLaunchKernelGGL((r2d_attn_ps_dot4_kernel<8>), grid, dim3(8 * 32), 0, s,
                           (const uint16_t*)q, (const uint16_t*)k, (const int8_t*)k8, ks,
                           (const uint16_t*)v, (uint16_t*)o, cu, cuk, num_seqs, used, bt, bt_pitch,
                           (const uint16_t*)kvc, n_head_kv, scale, causal, q_ld, k_ld, k8_ld, ks_ld,
                           v_ld, o_ld);
        const hipError_t e = hipGetLastError();
        return e == hipSuccess ? 0 : -100 - (int)e;
    }
    switch (gqa) {
        case 1: R2D_PS(1, 16, 64, false);
        case 2: R2D_PS(2, 4, 64, false);
        case 4: R2D_PS(4, 2, 64, false);
        case 7: R2D_PS(7, 1, 64, false);
        case 8: R2D_PS(8, 1, 64, false);
        default: return -1;
    }
#undef R2D_PS
}

// ============================================================== the plugin ABI entry points
enum { PS_Q = 0, PS_K, PS_V, PS_KV, PS_BT, PS_USED, PS_CU, PS_KDES, PS_VDES, PS_K8, PS_KS,
       PS_OUT, PS_VS };

extern "C" int r2d_rad_attn_prefix_self(const RadArgs* a, RadStream s) {
    const RadTensor* q  = r2d_opt(a, PS_Q);
    const RadTensor* k  = r2d_opt(a, PS_K);
    const RadTensor* v  = r2d_opt(a, PS_V);
    const RadTensor* kv = r2d_opt(a, PS_KV);
    const RadTensor* bt = r2d_opt(a, PS_BT);
    const RadTensor* su = r2d_opt(a, PS_USED);
    const RadTensor* cu = r2d_opt(a, PS_CU);
    const RadTensor* o  = r2d_opt(a, PS_OUT);
    if (!q || !k || !v || !cu || !o) return R2D_NO(RAD_E_INVAL);
    /* The paged prefix is the cache, its block table and the per-sequence prefix lengths, all
     * three or none: without them the op is self attention over each sequence's rows. */
    const bool pre = kv != nullptr;
    if (pre != (bt != nullptr) || pre != (su != nullptr)) return R2D_NO(RAD_E_INVAL);
    if (r2d_opt(a, PS_KDES) || r2d_opt(a, PS_VDES)) return R2D_NO(RAD_E_UNSUPPORTED);
    if ((pre && kv->dtype != RAD_BF16) || q->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    /* The fp8 P.V form (`pv` "fp8"): `v` as E4M3 codes [tokens, kv_heads * head_dim] and their
     * column scales `v_scale` [kv_heads * head_dim], as quant_cols_fp8 writes them; prefix-free,
     * one query head a KV head. */
    const RadTensor* vs = r2d_opt(a, PS_VS);
    const char* pvs = r2d_gets(a, "pv");
    const bool pv8 = pvs && !std::strcmp(pvs, "fp8");
    if (pvs && !pv8 && std::strcmp(pvs, "bf16")) return R2D_NO(RAD_E_INVAL);
    if (pv8 != (vs != nullptr)) return R2D_NO(RAD_E_INVAL);
    if (pv8 && pre) return R2D_NO(RAD_E_UNSUPPORTED);
    if (pv8 && (v->dtype != RAD_F8E4M3 || vs->dtype != RAD_F32)) return R2D_NO(RAD_E_DTYPE);
    if (pv8 && r2d_geti_or(a, "gqa", 1) != 1) return R2D_NO(RAD_E_UNSUPPORTED);
    const long long hd = r2d_geti_or(a, "head_dim", 0), gqa = r2d_geti_or(a, "gqa", 1);
    if (hd != 128 || gqa <= 0) return R2D_NO(RAD_E_SHAPE);
    if (pre && (kv->rank != 4 || kv->shape[2] != 16 || kv->shape[3] != 2 * hd || !r2d_contig(kv)))
        return R2D_NO(RAD_E_SHAPE);
    if (!r2d_contig(cu) || (pre && !r2d_contig(su)) || cu->rank != 1 || cu->shape[0] < 2)
        return R2D_NO(RAD_E_SHAPE);
    const int num_seqs = (int)(cu->shape[0] - 1);
    if (pre && r2d_numel(su) < num_seqs) return R2D_NO(RAD_E_SHAPE);
    long long total = 0, nh = 0, q_ld = 0, tk = 0, hk = 0, k_ld = 0, tv = 0, hv = 0, v_ld = 0;
    long long to = 0, ho = 0, o_ld = 0;
    if (!r2d_head_rows(q, hd, &total, &nh, &q_ld) ||
        !r2d_head_rows(k, hd, &tk, &hk, &k_ld) ||
        !r2d_head_rows(v, hd, &tv, &hv, &v_ld) ||
        !r2d_head_rows(o, hd, &to, &ho, &o_ld))
        return R2D_NO(RAD_E_STRIDE);
    if (hk != hv || ho != nh || hk * gqa != nh || (pre && hk != kv->shape[1]))
        return R2D_NO(RAD_E_SHAPE);
    if (tk < total || tv < total || to < total) return R2D_NO(RAD_E_SHAPE);
    long long bt_pitch = 0;
    if (pre) {
        if (bt->rank == 2) {
            if (bt->shape[0] < num_seqs) return R2D_NO(RAD_E_SHAPE);
            if (bt->stride[1] != 1 || bt->stride[0] < bt->shape[1]) return R2D_NO(RAD_E_STRIDE);
            bt_pitch = bt->stride[0];
        } else if (bt->rank == 1) {
            if (!r2d_contig(bt)) return R2D_NO(RAD_E_STRIDE);
            if (r2d_numel(bt) < num_seqs) return R2D_NO(RAD_E_SHAPE);
            bt_pitch = r2d_numel(bt) / num_seqs;
        } else {
            return R2D_NO(RAD_E_SHAPE);
        }
    }
    const long long mq = total;
    /* Int8 Q.K form (`qk` "i8"): own-key codes [tokens, kv_heads * head_dim] and scales
     * [tokens, kv_heads], as quant_act_i8g writes them at group head_dim. */
    const RadTensor* k8 = r2d_opt(a, PS_K8);
    const RadTensor* ks = r2d_opt(a, PS_KS);
    const char* qk = r2d_gets(a, "qk");
    const bool i8 = qk && !std::strcmp(qk, "i8");
    if (qk && !i8 && std::strcmp(qk, "bf16")) return R2D_NO(RAD_E_INVAL);
    if (i8 != (k8 != nullptr) || i8 != (ks != nullptr)) return R2D_NO(RAD_E_INVAL);
    long long k8_ld = 0, ks_ld = 0;
    if (k8) {
        if (k8->dtype != RAD_I8 || ks->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
        long long t8 = 0, h8 = 0, ts = 0;
        if (!r2d_head_rows(k8, hd, &t8, &h8, &k8_ld)) return R2D_NO(RAD_E_STRIDE);
        ks_ld = r2d_rows_pitch(ks, hk, &ts);
        if (ks_ld < 0) return R2D_NO(RAD_E_STRIDE);
        if (h8 != hk || t8 < total || ts < total) return R2D_NO(RAD_E_SHAPE);
    }
    if (pv8) {
        if (!r2d_contig(vs) || ((uintptr_t)vs->data & 15) || (v_ld & 15) ||
            ((uintptr_t)v->data & 15))
            return R2D_NO(RAD_E_STRIDE);
        if (r2d_numel(vs) < hk * hd) return R2D_NO(RAD_E_SHAPE);
    }
    const float scale = (float)r2d_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    const int e = r2d_attn_ps(q->data, k->data, k8 ? k8->data : nullptr,
                               ks ? (const float*)ks->data : nullptr, v->data, o->data,
                               (const int*)cu->data, pre ? (const int*)su->data : nullptr,
                               pre ? (const int*)bt->data : nullptr, (int)bt_pitch,
                               pre ? kv->data : nullptr, num_seqs, (int)mq, (int)nh, (int)hk,
                               (int)hd, scale, (int)r2d_geti_or(a, "causal", 0), (int)q_ld,
                               (int)k_ld, (int)k8_ld, (int)ks_ld, (int)v_ld, (int)o_ld,
                               (hipStream_t)s, pv8 ? (const float*)vs->data : nullptr);
    if (e == -1 || e == -2) return R2D_NO(RAD_E_SHAPE);
    if (e == 0) return RAD_OK;
    return R2D_NO(e == -3 ? RAD_E_STRIDE : e <= -100 ? RAD_E_DEVICE : RAD_E_SHAPE);
}

/* attn_dense at head_dim 128, causal or not: the same kernel with no prefix. */
static int dense_h128(const RadArgs* a, RadStream s, bool reference_bias) {
    const RadTensor* q  = r2d_opt(a, 0);
    const RadTensor* k  = r2d_opt(a, 1);
    const RadTensor* v  = r2d_opt(a, 2);
    const RadTensor* cu = r2d_opt(a, 3);
    const RadTensor* o  = r2d_opt(a, 4);
    if (!q || !k || !v || !cu || !o) return R2D_NO(RAD_E_INVAL);
    if (reference_bias && (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 ||
                           v->dtype != RAD_BF16 || o->dtype != RAD_BF16 || cu->dtype != RAD_I32))
        return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(cu) || cu->rank != 1 || cu->shape[0] < 2) return R2D_NO(RAD_E_SHAPE);
    const long long hd = r2d_geti_or(a, "head_dim", 0), gqa = r2d_geti_or(a, "gqa", 1);
    if (hd != 128 || gqa <= 0) return R2D_NO(RAD_E_SHAPE);
    /* Every key of a segment, its bounds read as they stand: no window, blocks or cu_div. */
    if (r2d_geti_or(a, "window", 0) != 0 || r2d_geti_or(a, "block", 0) != 0 ||
        r2d_geti_or(a, "cu_div", 1) != 1)
        return R2D_NO(RAD_E_UNSUPPORTED);
    long long total = 0, nh = 0, q_ld = 0, tk = 0, hk = 0, k_ld = 0, tv = 0, hv = 0, v_ld = 0;
    long long to = 0, ho = 0, o_ld = 0;
    if (!r2d_head_rows(q, hd, &total, &nh, &q_ld) ||
        !r2d_head_rows(k, hd, &tk, &hk, &k_ld) ||
        !r2d_head_rows(v, hd, &tv, &hv, &v_ld) ||
        !r2d_head_rows(o, hd, &to, &ho, &o_ld))
        return R2D_NO(RAD_E_STRIDE);
    if (hk != hv || ho != nh || hk * gqa != nh) return R2D_NO(RAD_E_SHAPE);
    if (tk < total || tv < total || to < total) return R2D_NO(RAD_E_SHAPE);
    if (total <= 0 || total > 2147483647LL || hk > 65535 ||
        cu->shape[0] - 1 > 2147483647LL || q_ld > 2147483647LL ||
        k_ld > 2147483647LL || v_ld > 2147483647LL || o_ld > 2147483647LL)
        return R2D_NO(RAD_E_SHAPE);
    if (reference_bias && cu->shape[0] - 1 > 2147483647LL / 3)
        return R2D_NO(RAD_E_SHAPE);
    const int num_seqs = (int)(cu->shape[0] - 1);
    const RadTensor* modes = reference_bias ? r2d_opt(a, 5) : nullptr;
    const RadTensor* biases = reference_bias ? r2d_opt(a, 6) : nullptr;
    const int causal = (int)r2d_geti_or(a, "causal", 0);
    if (reference_bias && (!modes || modes->dtype != RAD_I32 || modes->rank != 1 ||
                           !r2d_contig(modes) || modes->shape[0] != 3 * num_seqs + 1 ||
                           !biases || biases->dtype != RAD_F32 || biases->rank != 1 ||
                           !r2d_contig(biases) || biases->shape[0] != num_seqs || causal))
        return R2D_NO(RAD_E_SHAPE);
    const float scale = (float)r2d_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    const int e = r2d_attn_ps(q->data, k->data, nullptr, nullptr, v->data, o->data,
                               (const int*)cu->data, nullptr, nullptr, 0, nullptr, num_seqs,
                               (int)total, (int)nh, (int)hk, (int)hd, scale,
                               causal, (int)q_ld, (int)k_ld, 0, 0, (int)v_ld, (int)o_ld,
                               (hipStream_t)s, nullptr, nullptr,
                               modes ? (const int*)modes->data : nullptr,
                               biases ? (const float*)biases->data : nullptr);
    if (e == -1 || e == -2) return R2D_NO(RAD_E_SHAPE);
    if (e == 0) return RAD_OK;
    return R2D_NO(e == -3 ? RAD_E_STRIDE : e <= -100 ? RAD_E_DEVICE : RAD_E_SHAPE);
}

extern "C" int r2d_rad_attn_dense_h128(const RadArgs* a, RadStream s) {
    return dense_h128(a, s, false);
}

extern "C" int r2d_rad_attn_dense_ref_h128(const RadArgs* a, RadStream s) {
    return dense_h128(a, s, true);
}

/* attn_cross at head_dim 64 or 128: the dense kernel with each entry's keys a run of their own
 * (`cu_k`), causal counting from each run's start. */
extern "C" int r2d_rad_attn_cross(const RadArgs* a, RadStream s) {
    const RadTensor* q  = r2d_opt(a, 0);
    const RadTensor* k  = r2d_opt(a, 1);
    const RadTensor* v  = r2d_opt(a, 2);
    const RadTensor* cu = r2d_opt(a, 3);
    const RadTensor* ck = r2d_opt(a, 4);
    const RadTensor* o  = r2d_opt(a, 5);
    if (!q || !k || !v || !cu || !ck || !o) return R2D_NO(RAD_E_INVAL);
    if (!r2d_contig(cu) || cu->rank != 1 || cu->shape[0] < 2 || !r2d_contig(ck) ||
        r2d_numel(ck) < cu->shape[0])
        return R2D_NO(RAD_E_SHAPE);
    const long long hd = r2d_geti_or(a, "head_dim", 0), gqa = r2d_geti_or(a, "gqa", 1);
    if ((hd != 64 && hd != 128) || gqa <= 0) return R2D_NO(RAD_E_SHAPE);
    long long total = 0, nh = 0, q_ld = 0, tk = 0, hk = 0, k_ld = 0, tv = 0, hv = 0, v_ld = 0;
    long long to = 0, ho = 0, o_ld = 0;
    if (!r2d_head_rows(q, hd, &total, &nh, &q_ld) ||
        !r2d_head_rows(k, hd, &tk, &hk, &k_ld) ||
        !r2d_head_rows(v, hd, &tv, &hv, &v_ld) ||
        !r2d_head_rows(o, hd, &to, &ho, &o_ld))
        return R2D_NO(RAD_E_STRIDE);
    if (hk != hv || ho != nh || hk * gqa != nh || tk != tv || to < total)
        return R2D_NO(RAD_E_SHAPE);
    const int num_seqs = (int)(cu->shape[0] - 1);
    const float scale = (float)r2d_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    const int e = r2d_attn_ps(q->data, k->data, nullptr, nullptr, v->data, o->data,
                               (const int*)cu->data, nullptr, nullptr, 0, nullptr, num_seqs,
                               (int)total, (int)nh, (int)hk, (int)hd, scale,
                               (int)r2d_geti_or(a, "causal", 0), (int)q_ld, (int)k_ld, 0, 0,
                               (int)v_ld, (int)o_ld, (hipStream_t)s, nullptr,
                               (const int*)ck->data);
    if (e == -1 || e == -2) return R2D_NO(RAD_E_SHAPE);
    if (e == 0) return RAD_OK;
    return R2D_NO(e == -3 ? RAD_E_STRIDE : e <= -100 ? RAD_E_DEVICE : RAD_E_SHAPE);
}

// ============================================================== wide heads (attn_dense, h384 .. h1152)
// Image decoder mid-block attention: one head 384 to 1152 wide over every latent pixel. A lane
// cannot hold a 1152-wide output row (576 accumulator VGPRs), so the head is split across the
// workgroup's eight waves: a wave owns HD/8 dims of the 16-query block.
//
//   S  = Q.K^T in eight partial tiles (one per wave), summed through LDS in fixed wave order so
//        the result is run-to-run deterministic.
//   P  formed by sixteen threads (one per query row), rounded to bf16; the row sum uses the
//        rounded values.
//   O  += P.V over the wave's own dims: the wave's V^T slab transposed into LDS once a tile, P^T
//        from LDS.
//
// S^T = K.Q^T as above, so a partial tile's C element e is (query = lane % 16, key = 2*e +
// (lane / 16)) here, and the P^T fragment is the half-pair interleaved one p16w assembles.
template<int HD>
__global__ __launch_bounds__(256)
void r2d_attn_wide_kernel(const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
                           const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
                           const int* __restrict__ cu, int num_seqs, float scale, int q_ld,
                           int k_ld, int v_ld, int o_ld, int total)
{
    typedef DT16<0> D;
    constexpr int DW = HD / 8;          // dims a wave
    constexpr int NS = DW / 16;         // its 16-wide steps
    constexpr int KT = 64;              // keys a tile
    constexpr int PP = KT + 8;          // P's LDS row pitch, in bf16
    static_assert(HD % 128 == 0, "eight waves of whole 16-wide steps");

    __shared__ float sPart[8 * KT * 16];
    __shared__ float sS[KT * 16];
    __shared__ __align__(16) uint16_t sP[16 * PP];
    __shared__ float sAlpha[16], sL[16];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c = lane & 15, h = lane >> 4;
    const int head = blockIdx.y;

    int seq = -1, q0 = 0;
    for (int s = 0, b = blockIdx.x; s < num_seqs; ++s) {
        const int first = cu[s], end = cu[s + 1];
        if (first < 0 || end < first || end > total) return;
        const int nb = (end - first + 15) / 16;
        if (b < nb) { seq = s; q0 = b * 16; break; }
        b -= nb;
    }
    if (seq < 0) return;
    const int s0 = cu[seq], slen = cu[seq + 1] - s0;
    if (slen <= 0 || q0 >= slen) return;

    const int d0 = wave * DW;
    const uint16_t* qb = gq + (long)head * HD + d0;
    const uint16_t* kb = gk + (long)head * HD + d0;
    const uint16_t* vb = gv + (long)head * HD + d0;
    const float mul = scale * 1.44269504089f;

    D::frag qf[NS];
    {
        const int qr = min(q0 + c, slen - 1);
        const uint16_t* p = qb + (long)(s0 + qr) * q_ld;
        #pragma unroll
        for (int t = 0; t < NS; ++t) {
            const uint4 u0 = *(const uint4*)(p + 16 * t);
            const uint4 u1 = *(const uint4*)(p + 16 * t + 8);
            const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
            qf[t] = D::mk(w8);
        }
    }
    v8f acc[NS];
    #pragma unroll
    for (int t = 0; t < NS; ++t) acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = -INFINITY, l_run = 0.0f;

    for (int k0 = 0; k0 < slen; k0 += KT) {
        // ---- this wave's share of S^T for the tile's four 16-key blocks
        #pragma unroll
        for (int j = 0; j < KT / 16; ++j) {
            v8f sp = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
            const int kr = min(k0 + 16 * j + c, slen - 1);
            const uint16_t* p = kb + (long)(s0 + kr) * k_ld;
            #pragma unroll
            for (int t = 0; t < NS; ++t) {
                const uint4 u0 = *(const uint4*)(p + 16 * t);
                const uint4 u1 = *(const uint4*)(p + 16 * t + 8);
                const uint32_t w8[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
                sp = D::wmma(D::mk(w8), qf[t], sp);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) sPart[wave * KT * 16 + (16 * j + 2 * e + h) * 16 + c] = sp[e];
        }
        __syncthreads();
        for (int u = tid; u < KT * 16; u += 256) {
            float t = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) t += sPart[w * KT * 16 + u];
            sS[u] = t;
        }
        __syncthreads();
        // ---- the softmax, a thread a query row
        if (tid < 16) {
            const int nk = min(KT, slen - k0);
            float mx = m_run;
            for (int key = 0; key < nk; ++key) mx = fmaxf(mx, sS[key * 16 + tid] * mul);
            const float alpha = ex2(m_run - mx);
            float lsum = 0.0f;
            for (int key = 0; key < KT; ++key) {
                const uint16_t pb = key < nk ? f32_to_bf16(ex2(sS[key * 16 + tid] * mul - mx)) : 0;
                sP[tid * PP + key] = pb;
                lsum += bf16_to_f32(pb);
            }
            l_run = l_run * alpha + lsum;
            m_run = mx;
            sAlpha[tid] = alpha;
        }
        __syncthreads();
        // ---- O^T += V^T . P^T over the wave's dims
        const float al = sAlpha[c];
        #pragma unroll
        for (int t = 0; t < NS; ++t)
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[t][e] *= al;
        #pragma unroll
        for (int ks = 0; ks < KT / 16; ++ks) {
            const uint4 p0 = *(const uint4*)&sP[c * PP + 16 * ks];
            const uint4 p1 = *(const uint4*)&sP[c * PP + 16 * ks + 8];
            const uint32_t pw8[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
            const D::frag pf = D::mk(pw8);
            #pragma unroll
            for (int t = 0; t < NS; ++t) {
                // The lane's A row is dim (lane & 15) = c; element e is key e, so this is sixteen
                // strided 16-bit gathers of one dim, the half-wave's sixteen a single 32-byte
                // transaction a key. Keys past the segment repeat its last row and P is zero there.
                uint32_t w8[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint16_t* r0 = vb + (long)(s0 + min(k0 + 16 * ks + 2 * q, slen - 1)) * v_ld;
                    const uint16_t* r1 = vb + (long)(s0 + min(k0 + 16 * ks + 2 * q + 1, slen - 1)) * v_ld;
                    w8[q] = (uint32_t)r0[16 * t + c] | ((uint32_t)r1[16 * t + c] << 16);
                }
                acc[t] = D::wmma(D::mk(w8), pf, acc[t]);
            }
        }
        __syncthreads();        // the next tile's partial scores overwrite sPart
    }
    if (tid < 16) sL[tid] = l_run;
    __syncthreads();
    if (q0 + c >= slen) return;
    const float inv = sL[c] > 0.0f ? 1.0f / sL[c] : 0.0f;
    uint16_t* op = go + (long)(s0 + q0 + c) * o_ld + (long)head * HD + d0;
    #pragma unroll
    for (int t = 0; t < NS; ++t)
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            ((uint16_t*)op)[16 * t + 2 * e + h] = f32_to_bf16(acc[t][e] * inv);
}

/* Wide bidirectional attention for an image or video VAE mid block (384, 512, 640, 768, 1024,
 * 1152): one query head per KV head. */
extern "C" int r2d_rad_attn_dense_wide(const RadArgs* a, RadStream s) {
    const RadTensor* q  = r2d_opt(a, 0);
    const RadTensor* k  = r2d_opt(a, 1);
    const RadTensor* v  = r2d_opt(a, 2);
    const RadTensor* cu = r2d_opt(a, 3);
    const RadTensor* o  = r2d_opt(a, 4);
    if (!q || !k || !v || !cu || !o) return R2D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        o->dtype != RAD_BF16 || cu->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(cu) || cu->rank != 1 || cu->shape[0] < 2) return R2D_NO(RAD_E_SHAPE);
    const long long hd = r2d_geti_or(a, "head_dim", 0);
    if ((hd != 384 && hd != 512 && hd != 640 && hd != 768 && hd != 1024 && hd != 1152) ||
        r2d_geti_or(a, "gqa", 1) != 1 ||
        r2d_geti_or(a, "causal", 0) != 0 ||
        r2d_geti_or(a, "window", 0) != 0 || r2d_geti_or(a, "block", 0) != 0 ||
        r2d_geti_or(a, "cu_div", 1) != 1)
        return R2D_NO(RAD_E_UNSUPPORTED);
    long long total = 0, nh = 0, q_ld = 0, tk = 0, hk = 0, k_ld = 0, tv = 0, hv = 0, v_ld = 0;
    long long to = 0, ho = 0, o_ld = 0;
    if (!r2d_head_rows(q, hd, &total, &nh, &q_ld) ||
        !r2d_head_rows(k, hd, &tk, &hk, &k_ld) ||
        !r2d_head_rows(v, hd, &tv, &hv, &v_ld) ||
        !r2d_head_rows(o, hd, &to, &ho, &o_ld))
        return R2D_NO(RAD_E_STRIDE);
    if (hk != nh || hv != nh || ho != nh) return R2D_NO(RAD_E_SHAPE);
    if (tk < total || tv < total || to < total) return R2D_NO(RAD_E_SHAPE);
    if ((q_ld | k_ld | v_ld | o_ld) & 7 || (reinterpret_cast<uintptr_t>(q->data) |
        reinterpret_cast<uintptr_t>(k->data) | reinterpret_cast<uintptr_t>(v->data) |
        reinterpret_cast<uintptr_t>(o->data)) & 15) return R2D_NO(RAD_E_STRIDE);
    if (total > INT32_MAX - 64 || nh > 65535 || q_ld > INT32_MAX || k_ld > INT32_MAX ||
        v_ld > INT32_MAX || o_ld > INT32_MAX || cu->shape[0] > INT32_MAX - (total + 15) / 16)
        return R2D_NO(RAD_E_SHAPE);
    const int num_seqs = (int)(cu->shape[0] - 1);
    const float scale = (float)r2d_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    dim3 grid((unsigned)((total + 15) / 16 + num_seqs), (unsigned)nh);
#define R2D_WIDE(HD)                                                                            \
    hipLaunchKernelGGL((r2d_attn_wide_kernel<HD>), grid, dim3(256), 0, (hipStream_t)s,           \
                       (const uint16_t*)q->data, (const uint16_t*)k->data,                        \
                       (const uint16_t*)v->data, (uint16_t*)o->data, (const int*)cu->data,        \
                       num_seqs, scale, (int)q_ld, (int)k_ld, (int)v_ld, (int)o_ld, (int)total)
    if (hd == 384)       R2D_WIDE(384);
    else if (hd == 512)  R2D_WIDE(512);
    else if (hd == 640)  R2D_WIDE(640);
    else if (hd == 768)  R2D_WIDE(768);
    else if (hd == 1024) R2D_WIDE(1024);
    else                 R2D_WIDE(1152);
#undef R2D_WIDE
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
