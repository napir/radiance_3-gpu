/* cdna_gemm_iqr.hip -- `gemm_nt_q` at i8a8h over IQR-V3/V4's computed trellis (tcq_code=mad) for
 * AMD CDNA1 (gfx908, MI100, Wave64).
 *
 * The weight (docs/IQR.md, "IQR-V3"): each column's B-bit codes (B = 2..7) are a bitshift trellis
 * run down the rows, tail-biting over runs of T rows: row r's state is (state_{r-1} << B | code_r)
 * mod 2^L (L = 16, or 15 at two bits), and its value is the int8
 *     bytesum((state * A + Bc) mod 2^32 & 0x3F3F3F3F) - 126
 * from the low 24 bits of each factor (libquant's grid_tcq_mad_values). The weight is the value
 * times a scale: one f32 a row times one f32 a 128-K block shared by all rows ("scale.col",
 * kRowF32), or a bf16 a (row, 128) (kBf16). The rows were rotated by fwht128, so the GEMM reads the
 * rotated int8 activation (`i8a8h`) and every block's sum is exact in int32.
 *
 * ---- the stored form ----------------------------------------------------------------------------
 *
 * The unit is a 16-row x 128-K tile (tile rt, block kb at unit rt * K/128 + kb), 256 B bytes: its
 * 128 columns in order, each column's 16 codes bottom-up (row 15 of the tile first) in 16 B bits,
 * so a column starts on a 16-bit bound. A lane that owns columns 4l .. 4l + 3 reads 8 B contiguous
 * bytes. A row's state is the L bits from its own code in that stream, continued into the same
 * column of the unit above (tile rt - 1, or the run's last tile at a run's first): the first
 * L - B bits of that column, which lie in one dword of the lane's segment there. (The same order
 * as libr4d's r4d_iqr.h lane segments, so a container relayouts the same way for both.) After the
 * codes, 256-aligned, A and Bc as two u32.
 *
 * The scale buffer: kRowF32, the rows' f32 then (256-aligned) the blocks' f32 factors (ones without
 * "scale.col"); kBf16, the bf16 scales tile-major [N/16][K/128][16].
 *
 * The form rides in the stored dtype (DT_W | word, DT_S | word): bits, L, log2 T and the scale form.
 *
 * ---- the kernels --------------------------------------------------------------------------------
 *
 *   - gemv (M <= 4): a block a 16-row tile, eight half-waves splitting K by units. A lane decodes
 *     its four columns' 16 states and dots each state's masked hash with its activation byte
 *     repeated (a value's bytes sum to it plus 126, so the sum of the four byte products is the
 *     value's product plus 126 a), the -126 a folded into the accumulator's start. Up to two tokens;
 *     at four the values are packed and dotted once a token.
 *   - mfma (M >= 5): a 128-row x BM-token tile; each K block the 256 threads decode the eight units
 *     into LDS as int8 (a thread a lane of a unit), then 16x16x16 int8 MFMAs as the w4a8i8 tile.
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

enum : uint32_t { kRowF32 = 3u, kBf16 = 0u };
constexpr uint32_t kDtW = 0x40000000u, kDtS = 0x50000000u, kWordMask = 0x0FFFFFFFu;

struct Form {
    uint32_t bits = 0, L = 0, lrun = 0, scale = 0;
};
constexpr uint32_t word(const Form& f) {
    return (f.bits & 15u) | (f.L & 31u) << 4 | (f.lrun & 15u) << 9 | (f.scale & 3u) << 13;
}
constexpr Form form_of(uint32_t w) {
    Form f;
    f.bits = w & 15u;
    f.L = (w >> 4) & 31u;
    f.lrun = (w >> 9) & 15u;
    f.scale = (w >> 13) & 3u;
    return f;
}
constexpr int64_t align256(int64_t b) { return (b + 255) / 256 * 256; }
constexpr int64_t unit_bytes(uint32_t B) { return 256 * (int64_t)B; }
constexpr int64_t codes_bytes(uint32_t B, int64_t N, int64_t K) {
    return (N / 16) * (K / 128) * unit_bytes(B);
}
constexpr int64_t aux_off(uint32_t B, int64_t N, int64_t K) { return align256(codes_bytes(B, N, K) + 16); }
constexpr int64_t weight_bytes(uint32_t B, int64_t N, int64_t K) { return aux_off(B, N, K) + 256; }
constexpr int64_t cf_off(int64_t N) { return align256(N * 4); }
constexpr int64_t scale_bytes(const Form& f, int64_t N, int64_t K) {
    return f.scale == kRowF32 ? cf_off(N) + align256((K / 128) * 4) : align256(N * (K / 128) * 2);
}

/* The forms built: (B, L) and the scale form. */
constexpr bool built(const Form& f) {
    const bool bl = (f.L == 16 && f.bits >= 2 && f.bits <= 7) || (f.L == 15 && f.bits == 2);
    if (!bl) return false;
    if (f.scale == kRowF32) return true;
    return f.scale == kBf16 && f.bits >= 4;
}

/* ===================================================================== host: the form and planes */

int unsigned_bits(uint32_t dt) {
    static const uint32_t kU[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    for (int i = 0; i < 8; ++i)
        if (dt == kU[i]) return i + 1;
    return 0;
}
int log2_exact(int64_t v) {
    if (v <= 0 || (v & (v - 1))) return -1;
    int l = 0;
    while (((int64_t)1 << l) < v) ++l;
    return l;
}

inline int mad_value(uint32_t st, uint32_t a, uint32_t b) {
    const uint32_t h = ((st & 0xFFFFFFu) * (a & 0xFFFFFFu) + b) & 0x3F3F3F3Fu;
    return (int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126;
}

/* The computed-trellis form of `enc` (rotated by fwht128), or false. */
bool classify(const RadEncoding* enc, Form* f) {
    *f = Form{};
    if (!enc || !rad_enc_is(enc, "trellis")) return false;
    if (std::strncmp(enc->transform, "fwht128", RAD_ENC_STR) != 0) return false;
    const RadEncPlane& cp = enc->plane[0];
    if (std::strncmp(cp.role, "codes", RAD_ENC_STR) != 0) return false;
    const RadEncPlane* tp = rad_enc_plane(enc, "trellis");
    const RadEncPlane* mp = rad_enc_plane(enc, "trellis.mad");
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* cf = rad_enc_plane(enc, "scale.col");
    const int b = unsigned_bits(cp.dtype);
    if (!tp || !mp || !sc || !b || cp.block[0] != 1 || cp.block[1] != 1) return false;
    if (rad_enc_plane(enc, "scale.1")) return false;
    if (mp->kind != RAD_PLANE_TABLE || mp->dtype != RAD_U32 || mp->extent[0] != 2 || mp->extent[1] != 1)
        return false;
    if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1) return false;
    const int L = log2_exact(tp->extent[0]);
    const int lrun = log2_exact(tp->block[0]);
    if (L < 0 || lrun < 4 || tp->block[1] > 1) return false;   /* no tcq_rb grid */
    if (sc->kind != RAD_PLANE_TILED || sc->block[0] != 1) return false;
    if (sc->dtype == RAD_F32 && sc->block[1] == 0) {
        if (cf && (cf->kind != RAD_PLANE_TILED || cf->dtype != RAD_F32 || cf->block[0] != 0 ||
                   cf->block[1] != 128))
            return false;
        if (enc->n_planes != 4 + (cf ? 1 : 0)) return false;
        f->scale = kRowF32;
    } else if (sc->dtype == RAD_BF16 && sc->block[1] == 128 && !cf) {
        if (enc->n_planes != 4) return false;
        f->scale = kBf16;
    } else {
        return false;
    }
    f->bits = (uint32_t)b;
    f->L = (uint32_t)L;
    f->lrun = (uint32_t)lrun;
    return built(*f);
}

struct Geom { int64_t N = 0, K = 0, nkb = 0; };

int geom(const RadParam* p, int n_p, Geom* g) {
    g->N = rad_param_getdim(p, n_p, "N", 0);
    g->K = rad_param_getdim(p, n_p, "K", 0);
    if (g->N <= 0 || g->K <= 0 || g->N % 16 || g->K % 128) return RAD_E_SHAPE;
    if (rad_param_getdim(p, n_p, "group", 128) != 128) return RAD_E_SHAPE;
    const char* d = rad_param_gets(p, n_p, "dtype", nullptr);
    if (!d || std::strcmp(d, "i8a8h") != 0) return RAD_E_DTYPE;
    g->nkb = g->K / 128;
    return RAD_OK;
}

struct Planes {
    const RadTensor *codes = nullptr, *table = nullptr, *mad = nullptr, *scale = nullptr,
                    *colf = nullptr;
};
bool planes_of(const RadEncoding* enc, const int* sel, const RadTensor* pl, int n, Planes* o) {
    if (!sel || !pl) return false;
    for (int i = 0; i < n; ++i) {
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return false;
        const char* r = enc->plane[sel[i]].role;
        if (!std::strncmp(r, "codes", RAD_ENC_STR)) o->codes = &pl[i];
        else if (!std::strncmp(r, "trellis.mad", RAD_ENC_STR)) o->mad = &pl[i];
        else if (!std::strncmp(r, "trellis", RAD_ENC_STR)) o->table = &pl[i];
        else if (!std::strncmp(r, "scale.col", RAD_ENC_STR)) o->colf = &pl[i];
        else if (!std::strncmp(r, "scale", RAD_ENC_STR)) o->scale = &pl[i];
        else return false;
    }
    return true;
}
bool dims(const RadTensor& t, int64_t rows, int64_t cols) {
    return t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols;
}

int weight_view(const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                const RadTensor* pl, int n, Geom* g, Form* f, Planes* v) {
    if (p) {   /* null: the caller filled g (logits_gemm_vocab's classes) */
        const int rc = geom(p, n_p, g);
        if (rc != RAD_OK) return rc;
    }
    if (!classify(enc, f)) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes || !v->table || !v->mad || v->scale || v->colf)
        return RAD_E_SHAPE;
    if (!dims(*v->codes, g->N, g->K)) return RAD_E_SHAPE;
    if (g->N % ((int64_t)1 << f->lrun)) return RAD_E_SHAPE;
    return RAD_OK;
}

int scale_view(const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
               const RadTensor* pl, int n, Geom* g, Form* f, Planes* v) {
    if (p) {   /* null: the caller filled g (logits_gemm_vocab's classes) */
        const int rc = geom(p, n_p, g);
        if (rc != RAD_OK) return rc;
    }
    if (!classify(enc, f)) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->scale || v->codes || v->table || v->mad)
        return RAD_E_SHAPE;
    if (f->scale == kRowF32) {
        if (!dims(*v->scale, g->N, 1)) return RAD_E_SHAPE;
        if ((rad_enc_plane(enc, "scale.col") != nullptr) != (v->colf != nullptr)) return RAD_E_SHAPE;
        if (v->colf && !dims(*v->colf, 1, g->nkb)) return RAD_E_SHAPE;
        return RAD_OK;
    }
    if (v->colf || !dims(*v->scale, g->N, g->nkb)) return RAD_E_SHAPE;
    return RAD_OK;
}

void lfill(RadLayout* out, const char* tag, uint32_t dt, int64_t d0, int64_t d1, int64_t bytes) {
    std::memset(out, 0, sizeof(*out));
    out->tag = tag;
    out->dtype = dt;
    out->rank = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
    out->align = 256;
    out->bytes = bytes;
}

template <typename F>
void par_tiles(int64_t n, F fn) {
    unsigned nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    if (n < 64) nt = 1;
    if (nt == 1) { fn(0, n); return; }
    std::vector<std::thread> th;
    const int64_t per = (n + nt - 1) / nt;
    for (unsigned t = 0; t < nt; ++t) {
        const int64_t lo = t * per, hi = std::min(n, lo + per);
        if (lo >= hi) break;
        th.emplace_back([=] { fn(lo, hi); });
    }
    for (auto& x : th) x.join();
}

/* B <= 7 bits of a plane row at code column c (LSB-first). */
inline uint32_t peek(const uint8_t* row, int64_t c, int B, const uint8_t* end) {
    const int64_t o = c * B;
    const uint8_t* b = row + (o >> 3);
    uint16_t w = b[0];
    if (b + 1 < end) w |= (uint16_t)b[1] << 8;
    return (uint32_t)(w >> (o & 7)) & ((1u << B) - 1u);
}

int weight_relayout(const Form& f, const Geom& g, const Planes& v, uint8_t* d, int64_t bytes) {
    const int B = (int)f.bits;
    if (bytes != weight_bytes(f.bits, g.N, g.K) || !v.codes->data || !v.table->data || !v.mad->data)
        return RAD_E_SHAPE;
    const uint32_t ab[2] = { ((const uint32_t*)v.mad->data)[0], ((const uint32_t*)v.mad->data)[1] };
    const int64_t S = (int64_t)1 << f.L;
    const int8_t* t = (const int8_t*)v.table->data;
    for (int64_t st = 0; st < S; ++st)
        if (mad_value((uint32_t)st, ab[0], ab[1]) != t[st]) return RAD_E_FORMAT;
    const int64_t cb = codes_bytes(f.bits, g.N, g.K);
    std::memset(d + cb, 0, (size_t)(bytes - cb));
    std::memcpy(d + aux_off(f.bits, g.N, g.K), ab, 8);
    const int64_t rb = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    const uint8_t* c0 = (const uint8_t*)v.codes->data;
    const uint8_t* end = c0 + rb * g.N;
    const int64_t ub = unit_bytes(f.bits);
    par_tiles(g.N / 16, [&](int64_t lo, int64_t hi) {
        for (int64_t rt = lo; rt < hi; ++rt) {
            const uint8_t* rows = c0 + rt * 16 * rb;
            for (int64_t c = 0; c < g.K; ++c) {
                /* the column's 16 codes, row 15 first, in 16 B bits */
                unsigned __int128 s = 0;
                for (int j = 0; j < 16; ++j)
                    s |= (unsigned __int128)peek(rows + (15 - j) * rb, c, B, end) << (j * B);
                uint8_t* u = d + (rt * g.nkb + c / 128) * ub + (c % 128) * 2 * B;
                for (int i = 0; i < 2 * B; ++i) u[i] = (uint8_t)(s >> (8 * i));
            }
        }
    });
    return RAD_OK;
}

int weight_unrelayout(const Form& f, const Geom& g, const Planes& v, const uint8_t* s, int64_t bytes) {
    const int B = (int)f.bits;
    if (bytes != weight_bytes(f.bits, g.N, g.K) || !v.codes->data) return RAD_E_SHAPE;
    const int64_t rb = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    uint8_t* c0 = (uint8_t*)v.codes->data;
    std::memset(c0, 0, (size_t)(rb * g.N));
    const int64_t ub = unit_bytes(f.bits);
    for (int64_t rt = 0; rt < g.N / 16; ++rt)
        for (int64_t c = 0; c < g.K; ++c) {
            const uint8_t* u = s + (rt * g.nkb + c / 128) * ub + (c % 128) * 2 * B;
            unsigned __int128 w = 0;
            for (int i = 0; i < 2 * B; ++i) w |= (unsigned __int128)u[i] << (8 * i);
            for (int j = 0; j < 16; ++j) {
                const uint32_t code = (uint32_t)(w >> (j * B)) & ((1u << B) - 1u);
                const int64_t o = c * B;
                uint8_t* row = c0 + (rt * 16 + 15 - j) * rb;
                row[o >> 3] |= (uint8_t)(code << (o & 7));
                if ((o & 7) + B > 8) row[(o >> 3) + 1] |= (uint8_t)(code >> (8 - (o & 7)));
            }
        }
    uint32_t ab[2];
    std::memcpy(ab, s + aux_off(f.bits, g.N, g.K), 8);
    if (v.table && v.table->data)
        for (int64_t st = 0; st < ((int64_t)1 << f.L); ++st)
            ((int8_t*)v.table->data)[st] = (int8_t)mad_value((uint32_t)st, ab[0], ab[1]);
    if (v.mad && v.mad->data) std::memcpy(v.mad->data, ab, 8);
    return RAD_OK;
}

int scale_relayout(const Form& f, const Geom& g, const Planes& v, uint8_t* d, int64_t bytes) {
    if (bytes != scale_bytes(f, g.N, g.K) || !v.scale->data) return RAD_E_SHAPE;
    std::memset(d, 0, (size_t)bytes);
    if (f.scale == kRowF32) {
        float* rs = (float*)d;
        float* cf = (float*)(d + cf_off(g.N));
        for (int64_t r = 0; r < g.N; ++r) rs[r] = ((const float*)v.scale->data)[r];
        for (int64_t kb = 0; kb < g.nkb; ++kb)
            cf[kb] = (v.colf && v.colf->data) ? ((const float*)v.colf->data)[kb] : 1.0f;
        return RAD_OK;
    }
    const int64_t srow = rad_dtype_bytes(v.scale->dtype, v.scale->shape[1]);
    uint16_t* o = (uint16_t*)d;
    for (int64_t r = 0; r < g.N; ++r) {
        const uint16_t* row = (const uint16_t*)((const uint8_t*)v.scale->data + r * srow);
        for (int64_t kb = 0; kb < g.nkb; ++kb) o[((r / 16) * g.nkb + kb) * 16 + r % 16] = row[kb];
    }
    return RAD_OK;
}

int scale_unrelayout(const Form& f, const Geom& g, const Planes& v, const uint8_t* s, int64_t bytes) {
    if (bytes != scale_bytes(f, g.N, g.K) || !v.scale->data) return RAD_E_SHAPE;
    if (f.scale == kRowF32) {
        for (int64_t r = 0; r < g.N; ++r) ((float*)v.scale->data)[r] = ((const float*)s)[r];
        if (v.colf && v.colf->data)
            for (int64_t kb = 0; kb < g.nkb; ++kb)
                ((float*)v.colf->data)[kb] = ((const float*)(s + cf_off(g.N)))[kb];
        return RAD_OK;
    }
    const int64_t srow = rad_dtype_bytes(v.scale->dtype, v.scale->shape[1]);
    const uint16_t* in = (const uint16_t*)s;
    for (int64_t r = 0; r < g.N; ++r) {
        uint16_t* row = (uint16_t*)((uint8_t*)v.scale->data + r * srow);
        for (int64_t kb = 0; kb < g.nkb; ++kb) row[kb] = in[((r / 16) * g.nkb + kb) * 16 + r % 16];
    }
    return RAD_OK;
}

/* ===================================================================== device: decode */

constexpr int kNT = 256;

/* `n` <= 16 bits at position `pos` of column e's stream: its 16 B code bits in the lane's segment
 * d, then its continuation `cont` (already shifted to the column's first bit). All constants after
 * unrolling. */
template <int B>
__device__ __forceinline__ uint32_t cbits(const uint32_t (&d)[2 * B], uint32_t cont, int e, int pos,
                                          int n) {
    constexpr int CB = 16 * B;
    const uint32_t m = (1u << n) - 1u;
    if (pos >= CB) return (cont >> (pos - CB)) & m;
    const int gb = e * CB + pos;
    const int q = gb >> 5, s = gb & 31;
    uint32_t lo;
    if (s == 0) lo = d[q];
    else if (q + 1 < 2 * B) lo = __builtin_amdgcn_alignbit(d[q + 1], d[q], (uint32_t)s);
    else lo = d[q] >> s;
    if (pos + n <= CB) return lo & m;
    const int n0 = CB - pos;
    return ((lo & ((1u << n0) - 1u)) | (cont << n0)) & m;
}

/* The masked hash of a state: four bytes of 0..63 summing to its value plus 126. */
__device__ __forceinline__ uint32_t mad_hash(uint32_t st, uint32_t a24, uint32_t bc) {
    return (__umul24(st, a24) + bc) & 0x3F3F3F3Fu;
}
/* The value as an int (the byte sum less 126, through udot4's accumulator). */
__device__ __forceinline__ int mad_val(uint32_t h) {
    return (int)__builtin_amdgcn_udot4(h, 0x01010101u, 0xFFFFFF82u, false);
}

/* A lane's segment of unit `u` (its 2 B dwords) and the four continuation dwords of the unit above. */
template <int B>
__device__ __forceinline__ void load_unit(const uint8_t* __restrict__ W, int64_t u, int64_t ua,
                                          int l, uint32_t (&d)[2 * B], uint32_t (&p)[4]) {
    const uint2* s = (const uint2*)(W + u * (256 * B) + l * (8 * B));
#pragma unroll
    for (int i = 0; i < B; ++i) {
        const uint2 v = s[i];
        d[2 * i] = v.x;
        d[2 * i + 1] = v.y;
    }
    const uint32_t* sa = (const uint32_t*)(W + ua * (256 * B) + l * (8 * B));
#pragma unroll
    for (int e = 0; e < 4; ++e) p[e] = sa[(e * 16 * B) >> 5];
}

/* load_unit through a global-address-space pointer: the moe kernels' expert buffers come out of a
 * pointer table, so without the cast their loads are flat, and a flat load holds up every
 * s_waitcnt lgkmcnt of the loop (the scalar scale loads) until it lands. */
#define CDNA_GLB __attribute__((address_space(1)))
typedef const CDNA_GLB uint8_t gu8;
template <int B>
__device__ __forceinline__ void load_unit_g(gu8* __restrict__ W, int64_t u, int64_t ua,
                                            int l, uint32_t (&d)[2 * B], uint32_t (&p)[4]) {
    const CDNA_GLB uint64_t* s = (const CDNA_GLB uint64_t*)(W + u * (256 * B) + l * (8 * B));
#pragma unroll
    for (int i = 0; i < B; ++i) {
        const uint64_t v = s[i];
        d[2 * i] = (uint32_t)v;
        d[2 * i + 1] = (uint32_t)(v >> 32);
    }
    const CDNA_GLB uint32_t* sa = (const CDNA_GLB uint32_t*)(W + ua * (256 * B) + l * (8 * B));
#pragma unroll
    for (int e = 0; e < 4; ++e) p[e] = sa[(e * 16 * B) >> 5];
}

/* The continuation of column e, shifted to its first bit. */
template <int B>
__device__ __forceinline__ uint32_t cont_of(const uint32_t (&p)[4], int e) {
    return p[e] >> ((e * 16 * B) & 31);
}

__device__ __forceinline__ int64_t unit_above(int64_t rt, int64_t run_tiles) {
    return (rt % run_tiles == 0) ? rt + run_tiles - 1 : rt - 1;
}


/* What a GEMM launch reads and writes. V (logits_gemm_vocab): the activation is sixteen bits as
 * two int8 planes, A (hi) and A2 (lo), q = 128 hi + lo under As, and the f32 logit of row n goes
 * to Y[m][ids[n] - off] when that falls in [0, n_vocab). Otherwise Y is bf16 [M, ldy]. */
struct KArgs {
    const int8_t* A; const int8_t* A2; const float* As; const uint8_t* W; const uint8_t* S;
    void* Y; const int32_t* ids; int off, n_vocab;
    int M, N, K, run_tiles;
    long long lda, ldas, ldy;
    float* ws;   /* split K (mfma, not V): each split adds its f32 partial into ws [M, N] */
};

template <bool V>
__device__ __forceinline__ void store_out(const KArgs& x, int m, int64_t n, float v) {
    if constexpr (V) {
        const int id = x.ids[n] - x.off;
        if (id >= 0 && id < x.n_vocab) ((float*)x.Y)[(long long)m * x.ldy + id] = v;
    } else {
        ((uint16_t*)x.Y)[(long long)m * x.ldy + n] = f32_to_bf16(v);
    }
}

/* ===================================================================== gemv: M <= 4 */

/* v_dot4_i32_i8 in its untied VOP3 form: the compiler picks the tied v_dot4c and a v_mov to copy
 * the start value into each accumulator, a sixth of the gemv's loop. */
__device__ __forceinline__ int sdot4_untied(uint32_t a, uint32_t b, int c) {
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

/* The 16 rows' integer dots of a lane's four columns with MT tokens' activation dwords. */
template <int B, int L, int MT>
__device__ __forceinline__ void lane_dots(const uint32_t (&d)[2 * B], const uint32_t (&p)[4],
                                          uint32_t a24, uint32_t bc, const uint32_t (&av)[MT],
                                          int (&s)[16][MT]) {
    if constexpr (MT <= 2) {
        /* each column's activation byte in all four bytes; -126 a in the accumulator's start */
        uint32_t rep[MT][4];
        int c0[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
                rep[m][e] = __builtin_amdgcn_perm(av[m], av[m], 0x01010101u * (uint32_t)e);
            c0[m] = -126 * sdot4_i8(av[m], 0x01010101u, 0);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t ce = cont_of<B>(p, e);
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const uint32_t h = mad_hash(cbits<B>(d, ce, e, (15 - q) * B, L), a24, bc);
#pragma unroll
                for (int m = 0; m < MT; ++m)
                    s[q][m] = e == 0 ? sdot4_untied(h, rep[m][e], c0[m]) : sdot4_i8(h, rep[m][e], s[q][m]);
            }
        }
    } else {
        uint32_t vv[16];
#pragma unroll
        for (int q = 0; q < 16; ++q) vv[q] = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t ce = cont_of<B>(p, e);
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int v = mad_val(mad_hash(cbits<B>(d, ce, e, (15 - q) * B, L), a24, bc));
                vv[q] |= ((uint32_t)v & 0xFFu) << (8 * e);
            }
        }
#pragma unroll
        for (int q = 0; q < 16; ++q)
#pragma unroll
            for (int m = 0; m < MT; ++m) s[q][m] = sdot4_i8(vv[q], av[m], 0);
    }
}

template <int B, int L, uint32_t SC, int MT, bool V>
__global__ void __launch_bounds__(kNT)
iqr_gemv_kernel(KArgs x)
{
    __shared__ float red[8][16][MT];
    const int tid = (int)threadIdx.x;
    const int hw = tid >> 5, l = tid & 31;
    const int64_t rt = blockIdx.x;
    const int nkb = x.K / 128;
    const int64_t ua_t = unit_above(rt, x.run_tiles);
    const uint32_t* ab = (const uint32_t*)(x.W + aux_off(B, x.N, x.K));
    const uint32_t a24 = ab[0] & 0xFFFFFFu, bc = ab[1];
    const float* rs = (const float*)x.S;
    const float* cf = (const float*)(x.S + cf_off(x.N));
    const uint16_t* sb = (const uint16_t*)x.S;

    float acc[16][MT];
#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[q][m] = 0.0f;

    for (int kb = hw; kb < nkb; kb += 8) {
        uint32_t d[2 * B], p[4];
        load_unit<B>(x.W, rt * nkb + kb, ua_t * nkb + kb, l, d, p);
        uint32_t av[MT], av2[MT];
        float fs[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const bool live = m < x.M;
            const long long o = (long long)m * x.lda + kb * 128 + 4 * l;
            av[m] = live ? *(const uint32_t*)(x.A + o) : 0u;
            av2[m] = (V && live) ? *(const uint32_t*)(x.A2 + o) : 0u;
            fs[m] = live ? x.As[(long long)m * x.ldas + kb] : 0.0f;
            if (SC == kRowF32) fs[m] *= cf[kb];
        }
        int s[16][MT];
        lane_dots<B, L, MT>(d, p, a24, bc, av, s);
        if constexpr (V) {
            int s2[16][MT];
            lane_dots<B, L, MT>(d, p, a24, bc, av2, s2);
#pragma unroll
            for (int q = 0; q < 16; ++q)
#pragma unroll
                for (int m = 0; m < MT; ++m) s[q][m] = 128 * s[q][m] + s2[q][m];
        }
        if constexpr (SC == kRowF32) {
#pragma unroll
            for (int q = 0; q < 16; ++q)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[q][m] += (float)s[q][m] * fs[m];
        } else {
            const uint4* sp = (const uint4*)(sb + (rt * nkb + kb) * 16);
            const uint4 w0 = sp[0], w1 = sp[1];
            const uint32_t ww[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const float wsq = __uint_as_float((q & 1) ? (ww[q >> 1] & 0xFFFF0000u) : (ww[q >> 1] << 16));
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[q][m] += (float)s[q][m] * (fs[m] * wsq);
            }
        }
    }

#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[q][m] = cdna_xor_sum<32>(acc[q][m]);
    if (l == 0) {
#pragma unroll
        for (int q = 0; q < 16; ++q)
#pragma unroll
            for (int m = 0; m < MT; ++m) red[hw][q][m] = acc[q][m];
    }
    __syncthreads();
    if (tid < 16 * MT) {
        const int q = tid / MT, m = tid % MT;
        if (m < x.M) {
            float v = 0.0f;
#pragma unroll
            for (int h = 0; h < 8; ++h) v += red[h][q][m];
            const int64_t n = rt * 16 + q;
            if (SC == kRowF32) v *= rs[n];
            store_out<V>(x, m, n, v);
        }
    }
}

/* ===================================================================== mfma: M >= 5 */

template <int B, int L, uint32_t SC, int BM, bool V>
__global__ void __launch_bounds__(kNT)
iqr_mfma_kernel(KArgs x)
{
    constexpr int BN = 128, LDSW = 128 + 16;
    constexpr int TM = BM / 16;               /* 16-row token tiles a wave */
    constexpr int NA = BM * 8 / kNT > 0 ? BM * 8 / kNT : 1;   /* A 16-byte chunks a thread */
    constexpr int NP = V ? 2 : 1;             /* activation planes */
    __shared__ __align__(16) int8_t sA[NP][BM * LDSW];
    __shared__ __align__(16) int8_t sB[BN * LDSW];
    __shared__ float sAs[BM], sBs[BN];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 63, wid = tid >> 6;
    const int r = lane & 15, g = lane >> 4;
    const int bm0 = (int)blockIdx.x * BM;
    const int bn0 = (int)blockIdx.y * BN;
    const int nkb = x.K / 128;
    /* this thread's unit lane: tile u of the eight, lane l of its 32 */
    const int u = tid >> 5, l = tid & 31;
    const int64_t rt = bn0 / 16 + u;
    const int64_t ua_t = unit_above(rt, x.run_tiles);
    const uint32_t* ab = (const uint32_t*)(x.W + aux_off(B, x.N, x.K));
    const uint32_t a24 = ab[0] & 0xFFFFFFu, bc = ab[1];
    const float* rs = (const float*)x.S;
    const float* cf = (const float*)(x.S + cf_off(x.N));
    const uint16_t* sb = (const uint16_t*)x.S;

    uint32_t d[2 * B], p[4];
    uint4 ra[NP][NA];
    float spa = 0.0f, spb = 0.0f;

    auto gload = [&](int kb) {
        load_unit<B>(x.W, rt * nkb + kb, ua_t * nkb + kb, l, d, p);
#pragma unroll
        for (int pl = 0; pl < NP; ++pl) {
            const int8_t* Ap = pl ? x.A2 : x.A;
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                const int idx = i * kNT + tid;
                const int row = idx >> 3, c = idx & 7;
                const int m = bm0 + row;
                ra[pl][i] = (idx < BM * 8 && m < x.M)
                    ? *(const uint4*)(Ap + (long long)m * x.lda + kb * 128 + c * 16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < BM) {
            const int m = bm0 + tid;
            spa = (m < x.M) ? x.As[(long long)m * x.ldas + kb] : 0.0f;
        }
        if (tid < BN) {
            const int64_t n = bn0 + tid;
            spb = SC == kRowF32 ? cf[kb]
                : __uint_as_float((uint32_t)sb[((n >> 4) * nkb + kb) * 16 + (n & 15)] << 16);
        }
    };
    auto sstore = [&]() {
#pragma unroll
        for (int pl = 0; pl < NP; ++pl)
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                const int idx = i * kNT + tid;
                if (idx < BM * 8) *(uint4*)(&sA[pl][(idx >> 3) * LDSW + (idx & 7) * 16]) = ra[pl][i];
            }
        uint32_t vv[16];
#pragma unroll
        for (int q = 0; q < 16; ++q) vv[q] = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t ce = cont_of<B>(p, e);
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int v = mad_val(mad_hash(cbits<B>(d, ce, e, (15 - q) * B, L), a24, bc));
                vv[q] |= ((uint32_t)v & 0xFFu) << (8 * e);
            }
        }
#pragma unroll
        for (int q = 0; q < 16; ++q) *(uint32_t*)(sB + (u * 16 + q) * LDSW + 4 * l) = vv[q];
        if (tid < BM) sAs[tid] = spa;
        if (tid < BN) sBs[tid] = spb;
    };

    v4float acc[TM][2];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) acc[tm][tn] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const int kper = (nkb + (int)gridDim.z - 1) / (int)gridDim.z;
    const int kb0 = (int)blockIdx.z * kper, kb1 = min(nkb, kb0 + kper);
    if (kb0 < kb1) gload(kb0);
    for (int kb = kb0; kb < kb1; ++kb) {
        __syncthreads();
        sstore();
        __syncthreads();
        if (kb + 1 < kb1) gload(kb + 1);
        v4int gacc[NP][TM][2];
#pragma unroll
        for (int pl = 0; pl < NP; ++pl)
#pragma unroll
            for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                for (int tn = 0; tn < 2; ++tn) gacc[pl][tm][tn] = { 0, 0, 0, 0 };
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int4 bf[2];
#pragma unroll
            for (int t = 0; t < 2; ++t)
                bf[t] = *(const int4*)(sB + (wid * 32 + t * 16 + r) * LDSW + kh * 64 + 16 * g);
#pragma unroll
            for (int pl = 0; pl < NP; ++pl) {
                int4 af[TM];
#pragma unroll
                for (int t = 0; t < TM; ++t)
                    af[t] = *(const int4*)(&sA[pl][(t * 16 + r) * LDSW + kh * 64 + 16 * g]);
#pragma unroll
                for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
                    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                        for (int tn = 0; tn < 2; ++tn)
                            gacc[pl][tm][tn] = mfma_i8(af[tm][s4], bf[tn][s4], gacc[pl][tm][tn]);
            }
        }
        float bs[2];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) bs[tn] = sBs[wid * 32 + tn * 16 + r];
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float as = sAs[tm * 16 + 4 * g + e];
#pragma unroll
                for (int tn = 0; tn < 2; ++tn) {
                    const int iv = V ? 128 * gacc[0][tm][tn][e] + gacc[NP - 1][tm][tn][e]
                                     : gacc[0][tm][tn][e];
                    acc[tm][tn][e] = acc[tm][tn][e] + (float)iv * (as * bs[tn]);
                }
            }
    }

#pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
        const int n = bn0 + wid * 32 + tn * 16 + r;
        const float rsn = SC == kRowF32 ? rs[n] : 1.0f;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m = bm0 + tm * 16 + 4 * g + e;
                if (m >= x.M) continue;
                if (!V && x.ws) atomicAdd(&x.ws[(long long)m * x.N + n], acc[tm][tn][e] * rsn);
                else store_out<V>(x, m, n, acc[tm][tn][e] * rsn);
            }
    }
}

__global__ void __launch_bounds__(256)
iqr_split_out_kernel(const float* __restrict__ ws, uint16_t* __restrict__ Y, int M, int N, long long ldy)
{
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= (long long)M * N) return;
    const int m = (int)(i / N), n = (int)(i % N);
    Y[(long long)m * ldy + n] = f32_to_bf16(ws[i]);
}

/* ===================================================================== launch */

template <int B, int L, uint32_t SC, bool V>
int launch_form(const KArgs& x0, hipStream_t s) {
    const dim3 block(kNT);
    if (x0.M >= 3 && x0.N % 128 == 0) {
        const int BMsel = x0.M <= 16 ? 16 : x0.M <= 32 ? 32 : x0.M <= 64 ? 64 : 128;
        /* Too few blocks to fill the card: split K, the partials added in f32 into ws. */
        const int nkb = x0.K / 128;
        const int blocks = ((x0.M + BMsel - 1) / BMsel) * (x0.N / 128);
        int ks = 1;
        if (!V && x0.ws && blocks < 240) ks = std::max(1, std::min({ (480 + blocks - 1) / blocks, nkb / 4, 16 }));
        KArgs xk = x0;
        if (ks > 1) hipMemsetAsync(x0.ws, 0, (size_t)x0.M * x0.N * 4, s);
        else xk.ws = nullptr;
#define IQR_MFMA(BMV)                                                                             \
    do {                                                                                          \
        const dim3 grid((unsigned)((x0.M + BMV - 1) / BMV), (unsigned)(x0.N / 128), (unsigned)ks); \
        CDNA_KLAUNCH(CDNA_KNAME((iqr_mfma_kernel<B, L, SC, BMV, V>)), grid, block, s, xk);        \
    } while (0)
        if (BMsel == 16) IQR_MFMA(16);
        else if (BMsel == 32) IQR_MFMA(32);
        else if (BMsel == 64) IQR_MFMA(64);
        else IQR_MFMA(128);
#undef IQR_MFMA
        if (ks > 1) {
            const long long tot = (long long)x0.M * x0.N;
            CDNA_KLAUNCH(iqr_split_out_kernel, dim3((unsigned)((tot + 255) / 256)), dim3(256), s,
                         xk.ws, (uint16_t*)x0.Y, x0.M, x0.N, x0.ldy);
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    const dim3 grid((unsigned)(x0.N / 16));
    for (int m0 = 0; m0 < x0.M; m0 += 4) {
        KArgs x = x0;
        x.M = std::min(4, x0.M - m0);
        x.A = x0.A + (long long)m0 * x0.lda;
        if (V) x.A2 = x0.A2 + (long long)m0 * x0.lda;
        x.As = x0.As + (long long)m0 * x0.ldas;
        x.Y = V ? (void*)((float*)x0.Y + (long long)m0 * x0.ldy)
                : (void*)((uint16_t*)x0.Y + (long long)m0 * x0.ldy);
        if (x.M == 1) CDNA_KLAUNCH(CDNA_KNAME((iqr_gemv_kernel<B, L, SC, 1, V>)), grid, block, s, x);
        else if (x.M == 2) CDNA_KLAUNCH(CDNA_KNAME((iqr_gemv_kernel<B, L, SC, 2, V>)), grid, block, s, x);
        else CDNA_KLAUNCH(CDNA_KNAME((iqr_gemv_kernel<B, L, SC, 4, V>)), grid, block, s, x);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

int launch(const Form& f, const KArgs& x, hipStream_t s) {
#define IQR_F(BV, LV, SCV) \
    if (f.bits == BV && f.L == LV && f.scale == SCV) return launch_form<BV, LV, SCV, false>(x, s);
    IQR_F(2, 15, kRowF32) IQR_F(2, 16, kRowF32) IQR_F(3, 16, kRowF32) IQR_F(4, 16, kRowF32)
    IQR_F(5, 16, kRowF32) IQR_F(6, 16, kRowF32) IQR_F(7, 16, kRowF32)
    IQR_F(4, 16, kBf16) IQR_F(5, 16, kBf16) IQR_F(6, 16, kBf16) IQR_F(7, 16, kBf16)
#undef IQR_F
    return CDNA_NO(RAD_E_DTYPE);
}

int launch_vocab(const Form& f, const KArgs& x, hipStream_t s) {
#define IQR_V(BV, LV) \
    if (f.bits == BV && f.L == LV && f.scale == kRowF32) return launch_form<BV, LV, kRowF32, true>(x, s);
    IQR_V(2, 15) IQR_V(2, 16) IQR_V(3, 16) IQR_V(4, 16) IQR_V(5, 16) IQR_V(6, 16) IQR_V(7, 16)
#undef IQR_V
    return CDNA_NO(RAD_E_DTYPE);
}

/* ===================================================================== vocab: the activation
 *
 * A block (128 threads) a (token, 128-K block): the bf16 input rotated by the unnormalised Hadamard,
 * its absolute maximum, q = rint(x * 16256 / amax), hi = rint(q / 128), lo = q - 128 hi; the scale
 * amax / 16256 (0 for an all-zero block). */
constexpr float kQMax = 16256.0f;

__global__ void __launch_bounds__(128)
vocab_quant_kernel(const uint16_t* __restrict__ X, long long ldx, int8_t* __restrict__ XH,
                   int8_t* __restrict__ XL, float* __restrict__ XS, int K)
{
    __shared__ float v[128];
    __shared__ float wm[2];
    const int t = (int)threadIdx.x, kb = (int)blockIdx.y, m = (int)blockIdx.x;
    const int nkb = K / 128;
    v[t] = bf16_to_f32(X[(long long)m * ldx + kb * 128 + t]);
    __syncthreads();
#pragma unroll
    for (int h = 1; h < 128; h <<= 1) {
        const int j = t ^ h;
        const float a = v[t], b = v[j];
        __syncthreads();
        v[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    const float x = v[t];
    float am = fabsf(x);
    for (int o = 32; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor(am, o));
    if ((t & 63) == 0) wm[t >> 6] = am;
    __syncthreads();
    am = fmaxf(wm[0], wm[1]);
    const float sc = am > 0.0f ? am / kQMax : 0.0f;
    const float q = am > 0.0f ? rintf(x * (kQMax / am)) : 0.0f;
    const float hi = rintf(q / 128.0f);
    const long long o = (long long)m * K + kb * 128 + t;
    XH[o] = (int8_t)hi;
    XL[o] = (int8_t)(q - 128.0f * hi);
    if (t == 0) XS[(long long)m * nkb + kb] = sc;
}

/* ===================================================================== embed_lookup
 *
 * The table keeps the container's planes as they are: each row's codes from a byte, then at
 * tab_off the trellis's 2^L int8 values, at sc_off the scale plane ([rows][K/128] bf16, or E4M3
 * under one f32 at s2_off). Only the step's rows are decoded: a row's state in a column is its own
 * code and those of the rows above it in its run (tail-biting), its value the table's entry times
 * the block's scale (an E4M3's product with the second level rounded to bf16, libquant's
 * grid_tcq_settle), and each 128 of the row then rotated back by the unnormalised Hadamard. */
enum : uint32_t { kEScBf16 = 0u, kEScE4m3T = 1u };
struct EForm { uint32_t bits = 0, L = 0, lrun = 0, sc = 0, rot = 0; };
constexpr uint32_t eword(const EForm& f) {
    return (f.bits & 15u) | (f.L & 31u) << 4 | (f.lrun & 15u) << 9 | (f.sc & 3u) << 13 | (f.rot & 1u) << 15;
}
constexpr EForm eform_of(uint32_t w) {
    EForm f;
    f.bits = w & 15u; f.L = (w >> 4) & 31u; f.lrun = (w >> 9) & 15u; f.sc = (w >> 13) & 3u;
    f.rot = (w >> 15) & 1u;
    return f;
}
struct EOff { int64_t crow, tab, sc, s2, bytes; };
constexpr EOff eoff(const EForm& f, int64_t rows, int64_t K) {
    EOff o{};
    o.crow = (K * f.bits + 7) / 8;
    o.tab = align256(rows * o.crow + 16);
    o.sc = o.tab + align256(((int64_t)1 << f.L) + 16);
    o.s2 = o.sc + align256(rows * (K / 128) * (f.sc == kEScBf16 ? 2 : 1));
    o.bytes = o.s2 + 256;
    return o;
}

__device__ __forceinline__ float e4m3_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if (e == 0) v = ldexpf((float)m, -9);
    else if (e == 15 && m == 7) v = __int_as_float(0x7fc00000);
    else v = ldexpf((float)(8 + m), (int)e - 10);
    return s ? -v : v;
}
__device__ __forceinline__ float bf16_round(float x) {
    uint32_t u = __float_as_uint(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(u);
}

__global__ void __launch_bounds__(128)
iqr_embed_kernel(const int32_t* __restrict__ tok, const uint8_t* __restrict__ T, uint32_t fw,
                 uint16_t* __restrict__ X, long long ldx, int K, int n_vocab, int v_off)
{
    __shared__ float v[128];
    const EForm f = eform_of(fw);
    const int t = (int)threadIdx.x, kb = (int)blockIdx.y, m = (int)blockIdx.x;
    const int nkb = K / 128;
    const int id = tok[m] - v_off;
    const bool live = id >= 0 && id < n_vocab;
    float val = 0.0f;
    if (live) {
        const EOff o = eoff(f, n_vocab, K);
        const int B = (int)f.bits, c = kb * 128 + t;
        const int span = ((int)f.L + B - 1) / B;
        const int64_t T0 = (int64_t)1 << f.lrun, r0 = id & ~(T0 - 1);
        const uint32_t mask = (1u << f.L) - 1u;
        uint32_t st = 0;
        for (int j = span - 1; j >= 0; --j) {
            int64_t r = id - j;
            if (r < r0) r += T0;
            const uint8_t* row = T + r * o.crow;
            const int64_t bo = (int64_t)c * B;
            const uint32_t w = (uint32_t)row[bo >> 3] | ((uint32_t)row[(bo >> 3) + 1] << 8);
            st = ((st << B) | ((w >> (bo & 7)) & ((1u << B) - 1u))) & mask;
        }
        float sc;
        if (f.sc == kEScBf16) {
            sc = __uint_as_float((uint32_t)((const uint16_t*)(T + o.sc))[(int64_t)id * nkb + kb] << 16);
        } else {
            const float s2 = *(const float*)(T + o.s2);
            sc = bf16_round(e4m3_f32(T[o.sc + (int64_t)id * nkb + kb]) * s2);
        }
        val = (float)((const int8_t*)(T + o.tab))[st] * sc;
    }
    if (f.rot) {
        v[t] = val;
        __syncthreads();
#pragma unroll
        for (int h = 1; h < 128; h <<= 1) {
            const int j = t ^ h;
            const float a = v[t], b = v[j];
            __syncthreads();
            v[t] = (t & h) ? (b - a) : (a + b);
            __syncthreads();
        }
        val = v[t];
    }
    X[(long long)m * ldx + kb * 128 + t] = f32_to_bf16(val);
}

bool eclassify(const RadEncoding* enc, EForm* f) {
    *f = EForm{};
    if (!enc || !rad_enc_is(enc, "trellis")) return false;
    const bool rot = !std::strncmp(enc->transform, "fwht128", RAD_ENC_STR);
    if (!rot && enc->transform[0]) return false;
    const RadEncPlane& cp = enc->plane[0];
    const RadEncPlane* tp = rad_enc_plane(enc, "trellis");
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
    const int b = unsigned_bits(cp.dtype);
    if (std::strncmp(cp.role, "codes", RAD_ENC_STR) || !b || b > 8 || !tp || !sc ||
        cp.block[0] != 1 || cp.block[1] != 1)
        return false;
    if (rad_enc_plane(enc, "scale.col")) return false;
    if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1 || tp->block[1] > 1)
        return false;
    const int L = log2_exact(tp->extent[0]), lrun = log2_exact(tp->block[0]);
    if (L <= b || L > 16 || lrun < 0) return false;
    if (sc->kind != RAD_PLANE_TILED || sc->block[0] != 1 || sc->block[1] != 128) return false;
    const int mad = rad_enc_plane(enc, "trellis.mad") ? 1 : 0;
    if (sc->dtype == RAD_BF16 && !s2) {
        if (enc->n_planes != 3 + mad) return false;
        f->sc = kEScBf16;
    } else if (sc->dtype == RAD_F8E4M3 && s2 && s2->kind == RAD_PLANE_TILED &&
               (s2->dtype == RAD_F32 || s2->dtype == RAD_BF16) && s2->block[0] == 0 && s2->block[1] == 0) {
        if (enc->n_planes != 4 + mad) return false;
        f->sc = kEScE4m3T;
    } else {
        return false;
    }
    f->bits = (uint32_t)b; f->L = (uint32_t)L; f->lrun = (uint32_t)lrun; f->rot = rot ? 1u : 0u;
    return (f->L + f->bits - 1) / f->bits <= ((uint32_t)1 << f->lrun);
}

struct EPlanes { const RadTensor *codes = nullptr, *table = nullptr, *scale = nullptr, *s2 = nullptr; };

int eview(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
          const RadTensor* pl, int n, EForm* f, EPlanes* v, int64_t* rows, int64_t* K) {
    if (operand != 1) return RAD_E_UNSUPPORTED;
    *rows = rad_param_getdim(p, n_p, "n_vocab", 0);
    *K = rad_param_getdim(p, n_p, "n_embd", 0);
    if (*rows <= 0 || *K <= 0 || *K % 128) return RAD_E_SHAPE;
    if (!enc || !rad_enc_is(enc, "trellis")) return RAD_E_DTYPE;
    if (!eclassify(enc, f)) return RAD_E_DTYPE;
    if (!sel || !pl) return RAD_E_SHAPE;
    for (int i = 0; i < n; ++i) {
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return RAD_E_SHAPE;
        const char* r = enc->plane[sel[i]].role;
        if (!std::strncmp(r, "codes", RAD_ENC_STR)) v->codes = &pl[i];
        else if (!std::strncmp(r, "trellis.mad", RAD_ENC_STR)) {}
        else if (!std::strncmp(r, "trellis", RAD_ENC_STR)) v->table = &pl[i];
        else if (!std::strncmp(r, "scale.1", RAD_ENC_STR)) v->s2 = &pl[i];
        else if (!std::strncmp(r, "scale", RAD_ENC_STR)) v->scale = &pl[i];
        else return RAD_E_SHAPE;
    }
    if (!v->codes || !v->table || !v->scale || ((f->sc == kEScE4m3T) != (v->s2 != nullptr)))
        return RAD_E_SHAPE;
    if (!dims(*v->codes, *rows, *K) || !dims(*v->scale, *rows, *K / 128)) return RAD_E_SHAPE;
    if (*rows % ((int64_t)1 << f->lrun)) return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace */

/* ===================================================================== exported: gemm_nt_q */

extern "C" int cdna_layout_gemm_nt_q_iqr(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out)
{
    if (!out) return RAD_E_INVAL;
    Geom g;
    Form f;
    Planes v;
    if (operand == Q_B) {
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        lfill(out, "cdna.iqr.w", kDtW | word(f), g.N, g.K, weight_bytes(f.bits, g.N, g.K));
        return RAD_OK;
    }
    if (operand == Q_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        lfill(out, "cdna.iqr.s", kDtS | word(f), g.N, g.nkb, scale_bytes(f, g.N, g.K));
        return RAD_OK;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_relayout_gemm_nt_q_iqr(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, void* dst, int64_t dst_bytes)
{
    Geom g;
    Form f;
    Planes v;
    if (operand == Q_B) {
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        return weight_relayout(f, g, v, (uint8_t*)dst, dst_bytes);
    }
    if (operand == Q_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        return scale_relayout(f, g, v, (uint8_t*)dst, dst_bytes);
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_unrelayout_gemm_nt_q_iqr(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel, const void* src,
                                             int64_t src_bytes, const RadTensor* pl, int n)
{
    Geom g;
    Form f;
    Planes v;
    if (operand == Q_B) {
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        return weight_unrelayout(f, g, v, (const uint8_t*)src, src_bytes);
    }
    if (operand == Q_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        return scale_unrelayout(f, g, v, (const uint8_t*)src, src_bytes);
    }
    return RAD_E_UNSUPPORTED;
}

/* Scratch: the split-K partials, [M, N] f32. */
extern "C" int64_t cdna_rad_gemm_nt_q_iqr_scratch(const RadArgs* a)
{
    const int64_t M = cdna_geti_or(a, "M", 0), N = cdna_geti_or(a, "N", 0);
    if (M <= 0 || N <= 0) return 0;
    return M * N * 4 + 256;
}

extern "C" int cdna_rad_gemm_nt_q_iqr(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if ((g.b->dtype & ~kWordMask) != kDtW || (g.bscale->dtype & ~kWordMask) != kDtS)
        return CDNA_NO(RAD_E_DTYPE);
    const Form f = form_of(g.b->dtype & kWordMask);
    if (word(form_of(g.bscale->dtype & kWordMask)) != word(f)) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || g.K % 128 || g.N % 16 || g.N % (1ll << f.lrun)) return CDNA_NO(RAD_E_SHAPE);
    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, g.K / 128, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);
    if (g.lda % 16 || !cdna_aligned(cdna_p(g.a), 16)) return CDNA_NO(RAD_E_STRIDE);
    KArgs x{ (const int8_t*)cdna_p(g.a), nullptr, (const float*)cdna_p(g.ascale),
             (const uint8_t*)cdna_p(g.b), (const uint8_t*)cdna_p(g.bscale),
             cdna_p(g.y), nullptr, 0, 0, (int)g.M, (int)g.N, (int)g.K,
             (int)((1ll << f.lrun) / 16), g.lda, ldas, g.ldc, nullptr };
    if (a->scratch && a->scratch_bytes >= (int64_t)g.M * g.N * 4 + 256)
        x.ws = (float*)(((uintptr_t)a->scratch + 255) & ~(uintptr_t)255);
    return launch(f, x, (hipStream_t)(uintptr_t)stream);
}

/* ===================================================================== exported: embed_lookup */

extern "C" int cdna_layout_embed_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                     const int* sel, const RadTensor* pl, int n, RadLayout* out)
{
    if (!out) return RAD_E_INVAL;
    EForm f;
    EPlanes v;
    int64_t rows = 0, K = 0;
    const int rc = eview(p, n_p, operand, enc, sel, pl, n, &f, &v, &rows, &K);
    if (rc != RAD_OK) return rc;
    lfill(out, "cdna.iqr.embed", kDtW | eword(f), rows, K, eoff(f, rows, K).bytes);
    return RAD_OK;
}

extern "C" int cdna_relayout_embed_iqr(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                       int n, void* dst, int64_t dst_bytes)
{
    EForm f;
    EPlanes v;
    int64_t rows = 0, K = 0;
    const int rc = eview(p, n_p, operand, enc, sel, pl, n, &f, &v, &rows, &K);
    if (rc != RAD_OK) return rc;
    const EOff o = eoff(f, rows, K);
    if (dst_bytes != o.bytes || !v.codes->data || !v.table->data || !v.scale->data ||
        (v.s2 && !v.s2->data))
        return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    std::memset(d, 0, (size_t)dst_bytes);
    const int64_t crow = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    if (crow != o.crow) return RAD_E_SHAPE;
    std::memcpy(d, v.codes->data, (size_t)(rows * crow));
    std::memcpy(d + o.tab, v.table->data, (size_t)((int64_t)1 << f.L));
    const int64_t srow = rad_dtype_bytes(v.scale->dtype, v.scale->shape[1]);
    std::memcpy(d + o.sc, v.scale->data, (size_t)(rows * srow));
    if (v.s2) *(float*)(d + o.s2) = rad_load_f32(v.s2->data, v.s2->dtype, 0);
    return RAD_OK;
}

extern "C" int cdna_unrelayout_embed_iqr(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel, const void* src,
                                         int64_t src_bytes, const RadTensor* pl, int n)
{
    EForm f;
    EPlanes v;
    int64_t rows = 0, K = 0;
    const int rc = eview(p, n_p, operand, enc, sel, pl, n, &f, &v, &rows, &K);
    if (rc != RAD_OK) return rc;
    const EOff o = eoff(f, rows, K);
    if (src_bytes != o.bytes) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    if (v.codes->data) std::memcpy(v.codes->data, s, (size_t)(rows * o.crow));
    if (v.table->data) std::memcpy(v.table->data, s + o.tab, (size_t)((int64_t)1 << f.L));
    if (v.scale->data)
        std::memcpy(v.scale->data, s + o.sc,
                    (size_t)(rows * rad_dtype_bytes(v.scale->dtype, v.scale->shape[1])));
    if (v.s2 && v.s2->data) {
        const float x = *(const float*)(s + o.s2);
        if (v.s2->dtype == RAD_F32) *(float*)v.s2->data = x;
        else { uint32_t u; std::memcpy(&u, &x, 4); *(uint16_t*)v.s2->data = (uint16_t)(u >> 16); }
    }
    return RAD_OK;
}

extern "C" int cdna_rad_embed_lookup_iqr(const RadArgs* a, RadStream stream)
{
    const RadTensor* Tok = cdna_opt(a, 0);
    const RadTensor* Wte = cdna_opt(a, 1);
    const RadTensor* X   = cdna_opt(a, 2);
    if (!Tok || !Wte || !X) return CDNA_NO(RAD_E_INVAL);
    if (Tok->dtype != RAD_I32 || !cdna_contig(Tok) || X->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if ((Wte->dtype & ~kWordMask) != kDtW) return CDNA_NO(RAD_E_DTYPE);
    { double t = 0.0; if (cdna_getf(a, "wscale", &t) || cdna_getf(a, "mult", &t)) return CDNA_NO(RAD_E_UNSUPPORTED); }
    const int K = (int)cdna_geti_or(a, "n_embd", 0);
    const int n_vocab = (int)cdna_geti_or(a, "n_vocab", 0);
    const int v_off = (int)cdna_geti_or(a, "vocab_offset", 0);
    if (K <= 0 || K % 128 || n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long ldx = cdna_rows_pitch(X, K, &M);
    if (ldx < 0 || M <= 0 || cdna_numel(Tok) < M) return CDNA_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)M, (unsigned)(K / 128)), block(128);
    CDNA_KLAUNCH(iqr_embed_kernel, grid, block, (hipStream_t)(uintptr_t)stream,
                 (const int32_t*)cdna_p(Tok), (const uint8_t*)cdna_p(Wte), Wte->dtype & kWordMask,
                 (uint16_t*)cdna_p(X), ldx, K, n_vocab, v_off);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* ===================================================================== exported: logits_gemm_vocab
 *
 * Operands: x, then (w, s, ids) for each of up to four classes, then vrow (unread: each class's
 * logits are written at its rows' ids directly). */
namespace {
enum { V_X = 0, V_W0 = 1, V_VROW = 13, V_LOGITS = 14 };

/* The class and role (0 w, 1 s, 2 ids) of operand `operand`, and the class's geometry. */
int vclass(const RadParam* p, int n_p, int operand, int* cls, int* role, Geom* g) {
    if (operand < V_W0 || operand >= V_VROW) return -1;
    *cls = (operand - V_W0) / 3;
    *role = (operand - V_W0) % 3;
    static const char* kRows[4] = { "rows0", "rows1", "rows2", "rows3" };
    g->N = rad_param_getdim(p, n_p, kRows[*cls], 0);
    g->K = rad_param_getdim(p, n_p, "n_embd", 0);
    if (g->N <= 0 || g->K <= 0 || g->N % 16 || g->K % 128) return RAD_E_SHAPE;
    g->nkb = g->K / 128;
    return RAD_OK;
}
}  /* namespace */

extern "C" int cdna_layout_vocab_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                     const int* sel, const RadTensor* pl, int n, RadLayout* out)
{
    if (!out) return RAD_E_INVAL;
    int cls = 0, role = 0;
    Geom g;
    const int vc = vclass(p, n_p, operand, &cls, &role, &g);
    if (vc < 0) return RAD_E_UNSUPPORTED;
    if (vc != RAD_OK) return vc;
    if (role == 2) return RAD_E_UNSUPPORTED;   /* ids, as stored */
    Form f;
    Planes v;
    const int rc = role == 0 ? weight_view(nullptr, 0, enc, sel, pl, n, &g, &f, &v)
                             : scale_view(nullptr, 0, enc, sel, pl, n, &g, &f, &v);
    if (rc != RAD_OK) return rc;
    if (f.scale != kRowF32) return RAD_E_DTYPE;
    if (role == 0) lfill(out, "cdna.iqr.w", kDtW | word(f), g.N, g.K, weight_bytes(f.bits, g.N, g.K));
    else lfill(out, "cdna.iqr.s", kDtS | word(f), g.N, g.nkb, scale_bytes(f, g.N, g.K));
    return RAD_OK;
}

extern "C" int cdna_relayout_vocab_iqr(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                       int n, void* dst, int64_t dst_bytes)
{
    int cls = 0, role = 0;
    Geom g;
    const int vc = vclass(p, n_p, operand, &cls, &role, &g);
    if (vc != RAD_OK || role == 2) return RAD_E_UNSUPPORTED;
    Form f;
    Planes v;
    if (role == 0) {
        const int rc = weight_view(nullptr, 0, enc, sel, pl, n, &g, &f, &v);
        return rc != RAD_OK ? rc : weight_relayout(f, g, v, (uint8_t*)dst, dst_bytes);
    }
    const int rc = scale_view(nullptr, 0, enc, sel, pl, n, &g, &f, &v);
    return rc != RAD_OK ? rc : scale_relayout(f, g, v, (uint8_t*)dst, dst_bytes);
}

extern "C" int cdna_unrelayout_vocab_iqr(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel, const void* src,
                                         int64_t src_bytes, const RadTensor* pl, int n)
{
    int cls = 0, role = 0;
    Geom g;
    const int vc = vclass(p, n_p, operand, &cls, &role, &g);
    if (vc != RAD_OK || role == 2) return RAD_E_UNSUPPORTED;
    Form f;
    Planes v;
    if (role == 0) {
        const int rc = weight_view(nullptr, 0, enc, sel, pl, n, &g, &f, &v);
        return rc != RAD_OK ? rc : weight_unrelayout(f, g, v, (const uint8_t*)src, src_bytes);
    }
    const int rc = scale_view(nullptr, 0, enc, sel, pl, n, &g, &f, &v);
    return rc != RAD_OK ? rc : scale_unrelayout(f, g, v, (const uint8_t*)src, src_bytes);
}

/* Scratch: the rotated activation's hi and lo planes and its scales. */
extern "C" int64_t cdna_rad_logits_gemm_vocab_iqr_scratch(const RadArgs* a)
{
    const int64_t M = cdna_geti_or(a, "M", 0), K = cdna_geti_or(a, "n_embd", 0);
    if (M <= 0 || K <= 0) return 0;
    return 2 * align256(M * K) + align256(M * (K / 128) * 4) + 256;
}

extern "C" int cdna_rad_logits_gemm_vocab_iqr(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, V_X);
    const RadTensor* Lg = cdna_opt(a, V_LOGITS);
    if (!X || !Lg || X->dtype != RAD_BF16 || Lg->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    const int K = (int)cdna_geti_or(a, "n_embd", 0);
    const int n_vocab = (int)cdna_geti_or(a, "n_vocab", 0);
    const int v_off = (int)cdna_geti_or(a, "vocab_offset", 0);
    if (K <= 0 || K % 128 || n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, ml = 0;
    const long long ldx = cdna_rows_pitch(X, K, &M);
    const long long ldl = cdna_rows_pitch(Lg, n_vocab, &ml);
    if (ldx < 0 || ldl < 0 || M <= 0 || ml < M) return CDNA_NO(RAD_E_SHAPE);
    if (!a->scratch || a->scratch_bytes < cdna_rad_logits_gemm_vocab_iqr_scratch(a))
        return CDNA_NO(RAD_E_INVAL);
    uint8_t* sp = (uint8_t*)a->scratch;
    sp = (uint8_t*)(((uintptr_t)sp + 255) & ~(uintptr_t)255);
    int8_t* xh = (int8_t*)sp;
    int8_t* xl = (int8_t*)(sp + align256(M * K));
    float* xs = (float*)(sp + 2 * align256(M * K));
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    CDNA_KLAUNCH(vocab_quant_kernel, dim3((unsigned)M, (unsigned)(K / 128)), dim3(128), s,
                 (const uint16_t*)cdna_p(X), ldx, xh, xl, xs, K);
    for (int c = 0; c < 4; ++c) {
        const RadTensor* W = cdna_opt(a, V_W0 + 3 * c);
        const RadTensor* S = cdna_opt(a, V_W0 + 3 * c + 1);
        const RadTensor* I = cdna_opt(a, V_W0 + 3 * c + 2);
        static const char* kRows[4] = { "rows0", "rows1", "rows2", "rows3" };
        const int N = (int)cdna_geti_or(a, kRows[c], 0);
        if (!W || N <= 0) continue;
        if (!S || !I || I->dtype != RAD_I32) return CDNA_NO(RAD_E_INVAL);
        if ((W->dtype & ~kWordMask) != kDtW || (S->dtype & ~kWordMask) != kDtS) return CDNA_NO(RAD_E_DTYPE);
        const Form f = form_of(W->dtype & kWordMask);
        if (word(form_of(S->dtype & kWordMask)) != word(f) || f.scale != kRowF32) return CDNA_NO(RAD_E_DTYPE);
        if (N % 16 || N % (1 << f.lrun)) return CDNA_NO(RAD_E_SHAPE);
        KArgs x{ xh, xl, xs, (const uint8_t*)cdna_p(W), (const uint8_t*)cdna_p(S), cdna_p(Lg),
                 (const int32_t*)cdna_p(I), v_off, n_vocab, (int)M, N, K,
                 (int)((1ll << f.lrun) / 16), (long long)K, (long long)(K / 128), ldl, nullptr };
        const int rc = launch_vocab(f, x, s);
        if (rc != RAD_OK) return rc;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* ===================================================================== exported: gemm_nt_q_gated
 *
 * gemm_nt_q over the IQR [2n, K] gate_up weight into the call's scratch ([M, 2n] bf16), then
 * gated_had_quant_i8g over it: the two ops it replaces, run back to back, so byte-identical to
 * them. Operands: a, a_scale, b, b_scale (as gemm_nt_q), q, scale, out_bf16 (as the quantiser). */
extern "C" int64_t cdna_rad_gemm_nt_q_gated_iqr_scratch(const RadArgs* a)
{
    const int64_t M = cdna_geti_or(a, "M", 0), N = cdna_geti_or(a, "N", 0);
    if (M <= 0 || N <= 0) return 0;
    return align256(M * N * 2) + 256 + M * N * 4 + 256;
}

extern "C" int cdna_rad_gemm_nt_q_gated_iqr(const RadArgs* a, RadStream stream)
{
    if (a->n_t < 6) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* Q = cdna_opt(a, 4);
    const RadTensor* Sc = cdna_opt(a, 5);
    const RadTensor* Ob = cdna_opt(a, 6);
    const int64_t N = cdna_geti_or(a, "N", 0), K = cdna_geti_or(a, "K", 0);
    if (!Q || !Sc || N <= 0 || N % 256 || K <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const RadTensor* A = cdna_opt(a, 0);
    if (!A || cdna_rows_pitch(A, K, &M) < 0 || M <= 0) return CDNA_NO(RAD_E_SHAPE);
    if (!a->scratch || a->scratch_bytes < cdna_rad_gemm_nt_q_gated_iqr_scratch(a))
        return CDNA_NO(RAD_E_INVAL);
    void* gu = (void*)(((uintptr_t)a->scratch + 255) & ~(uintptr_t)255);

    RadTensor Y{};
    Y.data = gu; Y.dtype = RAD_BF16; Y.rank = 2;
    Y.shape[0] = M; Y.shape[1] = N; Y.stride[0] = N; Y.stride[1] = 1;
    /* gemm_nt_q: a, a_scale, b, b_scale, y */
    RadTensor tg[5] = { a->t[0], a->t[1], a->t[2], a->t[3], Y };
    RadArgs ag = *a;
    ag.t = tg; ag.n_t = 5;
    ag.scratch = (uint8_t*)gu + align256(M * N * 2);
    ag.scratch_bytes = a->scratch_bytes - ((uint8_t*)ag.scratch - (uint8_t*)a->scratch);
    int rc = cdna_rad_gemm_nt_q_iqr(&ag, stream);
    if (rc != RAD_OK) return rc;

    /* gated_had_quant_i8g: gate_up, q, scale, out_bf16 */
    RadTensor tq[4] = { Y, *Q, *Sc, Ob ? *Ob : RadTensor{} };
    const char* act = cdna_gets(a, "act");
    RadParam pq[5] = {};
    pq[0].key = "M"; pq[0].kind = RAD_P_INT; pq[0].ival = M;
    pq[1].key = "n"; pq[1].kind = RAD_P_INT; pq[1].ival = N / 2;
    pq[2].key = "group"; pq[2].kind = RAD_P_INT; pq[2].ival = 128;
    pq[3].key = "dtype"; pq[3].kind = RAD_P_STR; pq[3].sval = "bf16";
    pq[4].key = "act"; pq[4].kind = RAD_P_STR; pq[4].sval = act ? act : "silu";
    RadArgs aq = *a;
    aq.t = tq; aq.n_t = Ob ? 4 : 3;
    aq.p = pq; aq.n_p = 5;
    aq.scratch = nullptr; aq.scratch_bytes = 0;
    return cdna_rad_gated_had_quant_i8g(&aq, stream);
}

/* ===================================================================== moe_gemm_q: IQR experts
 *
 * moe_gemm_q at i8a8h over routed experts stored as IQR-V4 weights (IQ4R-V4's gate_up: a computed
 * trellis under one f32 scale a row, "scale.col" a 128-K block): every expert's table entry is the
 * dense gemm_nt_q_iqr form above, laid out by the same hooks at the class's N and K, so the decode
 * is the dense kernels'. The sorted rows are cut into runs of one expert (a run map built by one
 * small launch in the op's scratch), and every launch takes one path for all of its runs, so a
 * token's output does not depend on how many other rows route to its expert:
 *
 *   gemv (T <= 64, decode and MTP verify): a block a (16-row tile, run of up to four rows), eight
 *       half-waves splitting K by units, the dense GEMV's lane dots.
 *   mfma (prefill): a block a (128-row tile, run of up to BM rows), the dense MFMA tile with the
 *       run's activation rows gathered through `sorted`.
 *
 * Operands as every moe_gemm_q (r4d_moe.hip): [0] a [1] a_scale [2] w [3] w_scale [4] sorted
 * [5] off, then the odd class's tables [6] [7] and y [8]; under four classes (moe_gemm_q_mod4)
 * [6] .. [11] and y [12]. Expert e is entry e >> cshift of class e & (classes - 1). Rows past
 * off[n_expert], and rows whose slot is negative, are zeros. */
namespace {

constexpr int kMoeBandRows = 64;     /* T at most this: the gemv path */
constexpr int kMoeMaxExpert = 1024;  /* the map kernel's one block */

struct MoeIqrArgs {
    const int8_t* A; const float* As;
    const uint8_t* const* W[4]; const uint8_t* const* S[4];
    /* The stacked form of a class (W[q] null): entry j at Wb[q] + j wst, Sb[q] + j sst. */
    const uint8_t* Wb[4]; const uint8_t* Sb[4]; long long wst, sst;
    const int32_t* sorted; const int32_t* off;
    uint16_t* Y; const uint32_t* map;
    int T, N, K, run_tiles, cshift, ash, a_sorted, top_k, ne;
    long long lda, ldas, ldy;
};

long long moe_map_cap(long long T, long long ne, long long chunk) {
    return std::min(ne, T) + T / chunk + 1;
}
int64_t moe_map_bytes(long long cap) { return (int64_t)(1 + 2 * cap) * 4; }

/* The run map: map[0] the run count, then (expert, first sorted row) a run, `chunk` rows at most.
 * One block of 256 threads, four consecutive experts a thread. */
constexpr int kMapThreads = 256, kMapPer = kMoeMaxExpert / kMapThreads;
__global__ void __launch_bounds__(kMapThreads)
moe_iqr_map_kernel(const int32_t* __restrict__ off, int ne, int T, int chunk, uint32_t* __restrict__ map,
                   uint16_t* __restrict__ zY, long long zldy, int zN)
{
    __shared__ int wsum[kMapThreads / 64];
    const int t = (int)threadIdx.x, lane = t & 63, w = t >> 6;
    if (blockIdx.x > 0) {   /* the further blocks: rows past the last expert's range are zeros */
        for (int i = max(0, off[ne]) + (int)blockIdx.x - 1; i < T; i += (int)gridDim.x - 1)
            for (int n = t; n < zN; n += kMapThreads) zY[(long long)i * zldy + n] = 0;
        return;
    }
    int r0[kMapPer], cn[kMapPer], n = 0;
#pragma unroll
    for (int q = 0; q < kMapPer; ++q) {
        const int e = t * kMapPer + q;
        int a = 0, b = 0;
        if (e < ne) { a = min(off[e], T); b = min(off[e + 1], T); }
        r0[q] = a;
        cn[q] = b > a ? (b - a + chunk - 1) / chunk : 0;
        n += cn[q];
    }
    int inc = n;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const int v = __shfl_up(inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 63) wsum[w] = inc;
    __syncthreads();
    int base = inc - n;
    for (int i = 0; i < w; ++i) base += wsum[i];
#pragma unroll
    for (int q = 0; q < kMapPer; ++q)
        for (int j = 0; j < cn[q]; ++j, ++base) {
            map[1 + 2 * base] = (uint32_t)(t * kMapPer + q);
            map[2 + 2 * base] = (uint32_t)(r0[q] + j * chunk);
        }
    if (t == kMapThreads - 1) {
        int tot = 0;
        for (int i = 0; i < kMapThreads / 64; ++i) tot += wsum[i];
        map[0] = (uint32_t)tot;
    }
}


/* Expert e's buffers: entry e >> cshift of its class's tables, picked without indexing the
 * argument struct at run time (which would copy it to scratch). */
__device__ __forceinline__ void moe_expert(const MoeIqrArgs& x, int e, const uint8_t** W, const uint8_t** S) {
    const int cls = e & ((1 << x.cshift) - 1), j = e >> x.cshift;
    const uint8_t* const* tw = cls == 0 ? x.W[0] : cls == 1 ? x.W[1] : cls == 2 ? x.W[2] : x.W[3];
    const uint8_t* const* ts = cls == 0 ? x.S[0] : cls == 1 ? x.S[1] : cls == 2 ? x.S[2] : x.S[3];
    if (tw) {
        *W = tw[j];
        *S = ts[j];
    } else {
        const uint8_t* bw = cls == 0 ? x.Wb[0] : cls == 1 ? x.Wb[1] : cls == 2 ? x.Wb[2] : x.Wb[3];
        const uint8_t* bs = cls == 0 ? x.Sb[0] : cls == 1 ? x.Sb[1] : cls == 2 ? x.Sb[2] : x.Sb[3];
        *W = bw + (long long)j * x.wst;
        *S = bs + (long long)j * x.sst;
    }
}

/* The run's rows: its activation row (gathered by slot unless sorted) and whether it is live. */
__device__ __forceinline__ int moe_tok(const MoeIqrArgs& x, int sr, bool* live) {
    if (x.a_sorted) { *live = true; return sr; }
    const int f = x.sorted[sr];
    *live = f >= 0;
    return f >= 0 ? f / x.top_k : 0;
}

/* A block's eight half-waves: KS of them split a 16-row tile's K by units, 8 / KS tiles a block.
 * MT rows a run at most (the map's chunk): every run of the launch the same arithmetic, so a row's
 * bits do not depend on MT. */
template <int B, int L, int MT, int KS>
__global__ void __launch_bounds__(kNT)
moe_iqr_gemv_kernel(MoeIqrArgs x)
{
    constexpr int TPB = 8 / KS;
    __shared__ float red[8][16][MT];
    const int tid = (int)threadIdx.x;
    const int hw = tid >> 5, l = tid & 31;
    const int ti = hw / KS, kph = hw % KS;
    const int64_t rt = (int64_t)blockIdx.x * TPB + ti;
    int e, rs, nrows;
    if constexpr (MT == 1) {
        /* one row a run: the block's row is blockIdx.y, its expert the last whose offset is at or
         * below it (a search of off), and a row past off[n_expert] a dropped slot: zeros */
        rs = (int)blockIdx.y;
        /* the first k in [0, ne] with off[k] > rs: off is nondecreasing, so it is the count of
         * offsets at or below rs, each wave counting all of them by ballots (independent loads,
         * one round trip, where a binary search is a chain of them) */
        const int wl = tid & 63;
        int lo = 0;
        for (int k0 = 0; k0 <= x.ne; k0 += 64) {
            const int k = k0 + wl;
            lo += __popcll(__ballot(k <= x.ne && x.off[k] <= rs));
        }
        if (lo == 0 || lo > x.ne) {
            if (tid < TPB * 16) x.Y[(long long)rs * x.ldy + (int64_t)blockIdx.x * TPB * 16 + tid] = 0;
            return;
        }
        e = lo - 1;
        nrows = 1;
    } else {
        const uint32_t run = blockIdx.y;
        if (run >= x.map[0]) return;
        e = (int)x.map[1 + 2 * run];
        rs = (int)x.map[2 + 2 * run];
        nrows = min(min(x.off[e + 1], x.T), rs + MT) - rs;
    }
    const uint8_t* Wf;
    const uint8_t* Sf;
    moe_expert(x, e, &Wf, &Sf);
    gu8* W = (gu8*)Wf;
    gu8* S = (gu8*)Sf;
    const int nkb = x.K / 128;
    const int64_t ua_t = unit_above(rt, x.run_tiles);
    const CDNA_GLB uint32_t* ab = (const CDNA_GLB uint32_t*)(W + aux_off(B, x.N, x.K));
    const uint32_t a24 = ab[0] & 0xFFFFFFu, bc = ab[1];
    const CDNA_GLB float* rsc = (const CDNA_GLB float*)S;
    const CDNA_GLB float* cf = (const CDNA_GLB float*)(S + cf_off(x.N));

    const int8_t* arow[MT];
    const float* srow[MT];
    bool live[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        bool lv = false;
        const int tk = m < nrows ? moe_tok(x, rs + m, &lv) : 0;
        live[m] = m < nrows && lv;
        arow[m] = x.A + (long long)tk * x.lda;
        srow[m] = x.As + (long long)tk * x.ldas;
    }

    float acc[16][MT];
#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[q][m] = 0.0f;

    /* the next unit's loads go out before this one's decode */
    uint32_t dn[2 * B], pn[4], avn[MT];
    float fsn[MT];
    auto fetch = [&](int kb) {
        load_unit_g<B>(W, rt * nkb + kb, ua_t * nkb + kb, l, dn, pn);
        const float cfk = cf[kb];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            avn[m] = live[m] ? *(const uint32_t*)(arow[m] + kb * 128 + 4 * l) : 0u;
            fsn[m] = live[m] ? srow[m][kb >> x.ash] * cfk : 0.0f;
        }
    };
    if (kph < nkb) fetch(kph);
#pragma unroll 2
    for (int kb = kph; kb < nkb; kb += KS) {
        uint32_t d[2 * B], p[4], av[MT];
        float fs[MT];
#pragma unroll
        for (int i = 0; i < 2 * B; ++i) d[i] = dn[i];
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] = pn[i];
#pragma unroll
        for (int m = 0; m < MT; ++m) { av[m] = avn[m]; fs[m] = fsn[m]; }
        if (kb + KS < nkb) fetch(kb + KS);
        int sd[16][MT];
        lane_dots<B, L, MT>(d, p, a24, bc, av, sd);
#pragma unroll
        for (int q = 0; q < 16; ++q)
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[q][m] = __builtin_fmaf((float)sd[q][m], fs[m], acc[q][m]);
    }
#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[q][m] = cdna_xor_sum<32>(acc[q][m]);
    if (l == 0) {
#pragma unroll
        for (int q = 0; q < 16; ++q)
#pragma unroll
            for (int m = 0; m < MT; ++m) red[hw][q][m] = acc[q][m];
    }
    __syncthreads();
    if (tid < TPB * 16 * MT) {
        const int t2 = tid / (16 * MT), q = (tid / MT) % 16, m = tid % MT;
        if (m < nrows) {
            float v = 0.0f;
#pragma unroll
            for (int h = 0; h < KS; ++h) v += red[t2 * KS + h][q][m];
            const int64_t n = ((int64_t)blockIdx.x * TPB + t2) * 16 + q;
            bool lv = false;
            (void)moe_tok(x, rs + m, &lv);
            v = lv ? v * rsc[n] : 0.0f;
            x.Y[(long long)(rs + m) * x.ldy + n] = f32_to_bf16(v);
        }
    }
}

/* The dense MFMA tile (iqr_mfma_kernel, kRowF32, no split K) over one run's rows. */
template <int B, int L, int BM>
__global__ void __launch_bounds__(kNT)
moe_iqr_mfma_kernel(MoeIqrArgs x)
{
    constexpr int BN = 128, LDSW = 128 + 16;
    constexpr int TM = BM / 16;
    constexpr int NA = BM * 8 / kNT > 0 ? BM * 8 / kNT : 1;
    __shared__ __align__(16) int8_t sA[BM * LDSW];
    __shared__ __align__(16) int8_t sB[BN * LDSW];
    __shared__ float sAs[BM], sBs[BN];

    const uint32_t run = blockIdx.y;
    if (run >= x.map[0]) return;
    const int e = (int)x.map[1 + 2 * run], rs = (int)x.map[2 + 2 * run];
    const int re = min(min(x.off[e + 1], x.T), rs + BM);
    const int nrows = re - rs;
    const uint8_t* Wf;
    const uint8_t* Sf;
    moe_expert(x, e, &Wf, &Sf);
    gu8* W = (gu8*)Wf;
    gu8* S = (gu8*)Sf;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 63, wid = tid >> 6;
    const int r = lane & 15, g = lane >> 4;
    const int bn0 = (int)blockIdx.x * BN;
    const int nkb = x.K / 128;
    const int u = tid >> 5, l = tid & 31;
    const int64_t rt = bn0 / 16 + u;
    const int64_t ua_t = unit_above(rt, x.run_tiles);
    const CDNA_GLB uint32_t* ab = (const CDNA_GLB uint32_t*)(W + aux_off(B, x.N, x.K));
    const uint32_t a24 = ab[0] & 0xFFFFFFu, bc = ab[1];
    const CDNA_GLB float* rsc = (const CDNA_GLB float*)S;
    const CDNA_GLB float* cf = (const CDNA_GLB float*)(S + cf_off(x.N));

    /* this thread's activation chunks' rows, and (tid < BM) its scale row */
    const int8_t* arow[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int idx = i * kNT + tid, row = idx >> 3;
        bool lv = false;
        const int tk = (idx < BM * 8 && row < nrows) ? moe_tok(x, rs + row, &lv) : 0;
        arow[i] = (idx < BM * 8 && row < nrows && lv) ? x.A + (long long)tk * x.lda : nullptr;
    }
    const float* srow = nullptr;
    bool mylive = false;
    if (tid < BM && tid < nrows) {
        const int tk = moe_tok(x, rs + tid, &mylive);
        if (mylive) srow = x.As + (long long)tk * x.ldas;
    }

    uint32_t d[2 * B], p[4];
    uint4 ra[NA];
    float spa = 0.0f, spb = 0.0f;
    auto gload = [&](int kb) {
        load_unit_g<B>(W, rt * nkb + kb, ua_t * nkb + kb, l, d, p);
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int c = (i * kNT + tid) & 7;
            ra[i] = arow[i] ? *(const uint4*)(arow[i] + kb * 128 + c * 16) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM) spa = srow ? srow[kb >> x.ash] : 0.0f;
        if (tid < BN) spb = cf[kb];
    };
    auto sstore = [&]() {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int idx = i * kNT + tid;
            if (idx < BM * 8) *(uint4*)(&sA[(idx >> 3) * LDSW + (idx & 7) * 16]) = ra[i];
        }
        uint32_t vv[16];
#pragma unroll
        for (int q = 0; q < 16; ++q) vv[q] = 0u;
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
            const uint32_t ce = cont_of<B>(p, e4);
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int v = mad_val(mad_hash(cbits<B>(d, ce, e4, (15 - q) * B, L), a24, bc));
                vv[q] |= ((uint32_t)v & 0xFFu) << (8 * e4);
            }
        }
#pragma unroll
        for (int q = 0; q < 16; ++q) *(uint32_t*)(sB + (u * 16 + q) * LDSW + 4 * l) = vv[q];
        if (tid < BM) sAs[tid] = spa;
        if (tid < BN) sBs[tid] = spb;
    };

    v4float acc[TM][2];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) acc[tm][tn] = { 0.0f, 0.0f, 0.0f, 0.0f };

    gload(0);
    for (int kb = 0; kb < nkb; ++kb) {
        __syncthreads();
        sstore();
        __syncthreads();
        if (kb + 1 < nkb) gload(kb + 1);
        v4int gacc[TM][2];
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) gacc[tm][tn] = { 0, 0, 0, 0 };
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int4 bf[2];
#pragma unroll
            for (int t = 0; t < 2; ++t)
                bf[t] = *(const int4*)(sB + (wid * 32 + t * 16 + r) * LDSW + kh * 64 + 16 * g);
            int4 af[TM];
#pragma unroll
            for (int t = 0; t < TM; ++t) af[t] = *(const int4*)(&sA[(t * 16 + r) * LDSW + kh * 64 + 16 * g]);
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
                for (int tm = 0; tm < TM; ++tm)
#pragma unroll
                    for (int tn = 0; tn < 2; ++tn) gacc[tm][tn] = mfma_i8(af[tm][s4], bf[tn][s4], gacc[tm][tn]);
        }
        float bs[2];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) bs[tn] = sBs[wid * 32 + tn * 16 + r];
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                const float as = sAs[tm * 16 + 4 * g + e4];
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    acc[tm][tn][e4] = acc[tm][tn][e4] + (float)gacc[tm][tn][e4] * (as * bs[tn]);
            }
    }

#pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
        const int n = bn0 + wid * 32 + tn * 16 + r;
        const float rsn = rsc[n];
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                const int m = tm * 16 + 4 * g + e4;
                if (m >= nrows) continue;
                /* a dead row's activation and scale are zero: its sum is zero */
                x.Y[(long long)(rs + m) * x.ldy + n] = f32_to_bf16(acc[tm][tn][e4] * rsn);
            }
    }
}

template <int B, int L>
int moe_launch_form(const MoeIqrArgs& x, hipStream_t s, long long cap, int bm)
{
    if (bm <= 0) {
        /* -bm: the rows a run (1, 2 or 4); KS half-waves a tile's K, at most its units. The
         * fewest that still give the card two blocks a CU: a split's partial sums cost a reduction
         * and shorten each half-wave's stream, but too few blocks leave CUs idle (MI100, Inkling's
         * 2304-row experts at eight rows: KS 8 -> 1 took the pair from 674 to 404 us) */
        const int mt = -bm, nkb = x.K / 128;
        const int ksmax = nkb >= 8 ? 8 : nkb >= 4 ? 4 : nkb >= 2 ? 2 : 1;
        int ks = 1;
        while (ks < ksmax && ((long long)(x.N / 16) * cap * ks / 8 < 256 || x.N % (16 * (8 / ks)))) ks *= 2;
        if (x.N % (16 * (8 / ks))) return CDNA_NO(RAD_E_SHAPE);
        const dim3 grid((unsigned)(x.N / (16 * (8 / ks))), (unsigned)cap);
#define MOE_GV(MTV, KSV) CDNA_KLAUNCH(CDNA_KNAME((moe_iqr_gemv_kernel<B, L, MTV, KSV>)), grid, dim3(kNT), s, x)
#define MOE_GK(MTV) do { if (ks == 8) MOE_GV(MTV, 8); else if (ks == 4) MOE_GV(MTV, 4);              \
                         else if (ks == 2) MOE_GV(MTV, 2); else MOE_GV(MTV, 1); } while (0)
        if (mt == 1) MOE_GK(1);
        else if (mt == 2) MOE_GK(2);
        else MOE_GK(4);
#undef MOE_GK
#undef MOE_GV
    } else {
        const dim3 grid((unsigned)(x.N / 128), (unsigned)cap);
        if (bm == 16) CDNA_KLAUNCH(CDNA_KNAME((moe_iqr_mfma_kernel<B, L, 16>)), grid, dim3(kNT), s, x);
        else if (bm == 32) CDNA_KLAUNCH(CDNA_KNAME((moe_iqr_mfma_kernel<B, L, 32>)), grid, dim3(kNT), s, x);
        else CDNA_KLAUNCH(CDNA_KNAME((moe_iqr_mfma_kernel<B, L, 64>)), grid, dim3(kNT), s, x);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

int moe_launch(const Form& f, const MoeIqrArgs& x, hipStream_t s, long long cap, int bm)
{
#define MOE_F(BV, LV) \
    if (f.bits == BV && f.L == LV) return moe_launch_form<BV, LV>(x, s, cap, bm);
    MOE_F(2, 15) MOE_F(2, 16) MOE_F(3, 16) MOE_F(4, 16) MOE_F(5, 16) MOE_F(6, 16) MOE_F(7, 16)
#undef MOE_F
    return CDNA_NO(RAD_E_DTYPE);
}

/* The path and run length of a launch: the gemv's four rows in the decode band; past it the MFMA
 * tile at the experts' mean run rounded up to 16 rows (at most 64). */
int moe_bm(long long T, long long ne, long long N) {
    if (T <= kMoeBandRows || N % 128) {
        /* the gemv: a run's rows by the mean run (a decode step's runs are one row) */
        const long long mean = (T + std::min(ne, T) - 1) / std::min(ne, T);
        return mean <= 1 ? -1 : mean <= 2 ? -2 : -4;
    }
    const long long mean = (T + std::min(ne, T) - 1) / std::min(ne, T);
    return mean <= 16 ? 16 : mean <= 32 ? 32 : 64;
}

int moe_iqr_entry(const RadArgs* a, RadStream stream, int ncls)
{
    const RadTensor* Aq = cdna_opt(a, 0);
    const RadTensor* As = cdna_opt(a, 1);
    const RadTensor* so = cdna_opt(a, 4);
    const RadTensor* off = cdna_opt(a, 5);
    const RadTensor* Wc[4] = { cdna_opt(a, 2), cdna_opt(a, 6), ncls == 4 ? cdna_opt(a, 8) : nullptr,
                               ncls == 4 ? cdna_opt(a, 10) : nullptr };
    const RadTensor* Sc[4] = { cdna_opt(a, 3), cdna_opt(a, 7), ncls == 4 ? cdna_opt(a, 9) : nullptr,
                               ncls == 4 ? cdna_opt(a, 11) : nullptr };
    const RadTensor* Y = cdna_opt(a, ncls == 4 ? 12 : 8);
    if (!Aq || !As || !so || !off || !Y || !Aq->data || !As->data || !so->data || !off->data || !Y->data)
        return CDNA_NO(RAD_E_INVAL);
    if (Aq->dtype != RAD_I8 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16 || so->dtype != RAD_I32 ||
        off->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    const char* dt = cdna_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "i8a8h") != 0) return CDNA_NO(RAD_E_DTYPE);
    const long long N = cdna_geti_or(a, "N", 0), K = cdna_geti_or(a, "K", 0);
    const long long ne = cdna_geti_or(a, "n_expert", 0), top_k = cdna_geti_or(a, "top_k", 0);
    /* every class at the first's geometry, one part */
    static const char* const kNk[4][2] = { { "N", "K" }, { "N_1", "K_1" }, { "N_2", "K_2" }, { "N_3", "K_3" } };
    for (int q = 1; q < ncls; ++q)
        if (cdna_geti_or(a, ncls == 4 ? kNk[q][0] : "N_odd", N) != N ||
            cdna_geti_or(a, ncls == 4 ? kNk[q][1] : "K_odd", K) != K)
            return CDNA_NO(RAD_E_SHAPE);
    /* `parts` (a fused gate_up's two halves): with every class at one width each part's output
     * columns are its own rows, so the product is the unparted one as long as a part is whole
     * 16-row tiles and whole trellis runs (checked below with the form) */
    const long long parts = cdna_geti_or(a, "parts", 1);
    if (parts < 1 || parts > 255) return CDNA_NO(RAD_E_UNSUPPORTED);
    if (cdna_geti_or(a, "group", 128) != 128) return CDNA_NO(RAD_E_SHAPE);
    const long long ag = cdna_geti_or(a, "a_group", 128);
    if (ag != 128 && ag != 256) return CDNA_NO(RAD_E_UNSUPPORTED);
    if (N <= 0 || N % 16 || K <= 0 || K % ag || ne <= 0 || ne > kMoeMaxExpert || top_k <= 0)
        return CDNA_NO(RAD_E_SHAPE);

    const uint32_t wdt = Wc[0] ? Wc[0]->dtype : 0u;
    if ((wdt & ~kWordMask) != kDtW) return CDNA_NO(RAD_E_DTYPE);
    const Form f = form_of(wdt & kWordMask);
    if (f.scale != kRowF32 || !built(f)) return CDNA_NO(RAD_E_DTYPE);
    if (N % (parts * 16) || (N / parts) % (1ll << f.lrun)) return CDNA_NO(RAD_E_SHAPE);

    MoeIqrArgs x{};
    for (int q = 0; q < 4; ++q) {
        const int qq = q < ncls ? q : 0;
        const long long cnt = (ne + ncls - 1 - qq) / ncls;
        if (!Wc[qq] || !Sc[qq]) return CDNA_NO(RAD_E_INVAL);
        if (Wc[qq]->dtype != wdt || Sc[qq]->dtype != (kDtS | (wdt & kWordMask))) return CDNA_NO(RAD_E_DTYPE);
        /* one entry an expert: a device pointer table (stride[0] 0) or the stacked form, its
         * entries the layout's bytes apart (an RAD_OPD_WTAB may be either, abi/rad_abi.h) */
        if (Wc[qq]->rank < 1 || Sc[qq]->rank < 1 || Wc[qq]->shape[0] < cnt || Sc[qq]->shape[0] < cnt ||
            (cnt > 0 && (!Wc[qq]->data || !Sc[qq]->data)))
            return CDNA_NO(RAD_E_STRIDE);
        const bool wtab = Wc[qq]->stride[0] == 0, stab = Sc[qq]->stride[0] == 0;
        if (wtab != stab) return CDNA_NO(RAD_E_STRIDE);
        if (wtab) {
            x.W[q] = (const uint8_t* const*)Wc[qq]->data;
            x.S[q] = (const uint8_t* const*)Sc[qq]->data;
        } else {
            x.Wb[q] = (const uint8_t*)Wc[qq]->data;
            x.Sb[q] = (const uint8_t*)Sc[qq]->data;
        }
    }
    x.wst = weight_bytes(f.bits, N, K);
    x.sst = scale_bytes(f, N, K);
    const char* ord = cdna_gets(a, "a_order");
    const bool a_sorted = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !a_sorted && std::strcmp(ord, "token") != 0) return CDNA_NO(RAD_E_UNSUPPORTED);
    long long T = 0, AR = 0, asr = 0;
    const long long ldy = cdna_rows_pitch(Y, N, &T);
    const long long lda = cdna_rows_pitch(Aq, K, &AR);
    const long long ldas = cdna_rows_pitch(As, K / ag, &asr);
    if (ldy < N || lda < K || ldas < K / ag || T <= 0 || asr < AR) return CDNA_NO(RAD_E_STRIDE);
    if (lda % 16 || !cdna_aligned(Aq->data, 16)) return CDNA_NO(RAD_E_ALIGN);
    if (cdna_numel(so) < T || cdna_numel(off) < ne + 1 || T > 0x7fffffff) return CDNA_NO(RAD_E_SHAPE);
    if (a_sorted ? AR < T : AR < (T + top_k - 1) / top_k) return CDNA_NO(RAD_E_SHAPE);

    const int bm = moe_bm(T, ne, N);
    const long long cap = moe_map_cap(T, ne, bm > 0 ? bm : -bm);
    if (!a->scratch || a->scratch_bytes < moe_map_bytes(cap)) return CDNA_NO(RAD_E_SCRATCH);
    uint32_t* map = (uint32_t*)a->scratch;
    hipStream_t st = (hipStream_t)(uintptr_t)stream;

    x.A = (const int8_t*)Aq->data;
    x.As = (const float*)As->data;
    x.sorted = (const int32_t*)so->data;
    x.off = (const int32_t*)off->data;
    x.Y = (uint16_t*)Y->data;
    x.map = map;
    x.T = (int)T; x.N = (int)N; x.K = (int)K;
    x.run_tiles = (int)((1ll << f.lrun) / 16);
    x.cshift = ncls == 4 ? 2 : 1;
    x.ash = ag == 256 ? 1 : 0;
    x.a_sorted = a_sorted ? 1 : 0;
    x.top_k = (int)top_k;
    x.ne = (int)ne;
    x.lda = lda; x.ldas = ldas; x.ldy = ldy;

    /* One row a run (a decode step): the gemv finds its rows' experts itself and zeroes the
     * dropped ones, one launch. Otherwise the run map first, its further blocks zeroing them. */
    if (bm != -1)
        CDNA_KLAUNCH(moe_iqr_map_kernel, dim3((unsigned)(1 + std::min<long long>(T, 64))), dim3(kMapThreads), st,
                     x.off, (int)ne, (int)T, bm > 0 ? bm : -bm, map, x.Y, ldy, (int)N);
    const int rc = moe_launch(f, x, st, bm == -1 ? T : cap, bm);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

int64_t moe_iqr_scratch(const RadArgs* a)
{
    const long long ne = cdna_geti_or(a, "n_expert", 0), top_k = cdna_geti_or(a, "top_k", 0);
    const long long M = cdna_geti_or(a, "M", 0);
    if (ne <= 0 || top_k <= 0 || M <= 0) return 0;
    return moe_map_bytes(moe_map_cap(M * top_k, ne, 1)) + 256;
}

/* moe_gemm_q's class operands as the dense GEMM's weight and scale (rad_iqr_layout.h's moe
 * hooks): w / w_scale at 2 / 3, the odd class at 6 / 7 with N_odd and K_odd, under four classes
 * 6 .. 11 with N_q and K_q. */
struct MoeParams { RadParam p[32]; int n = 0, operand = 0; };
int moe_params(const RadParam* p, int n_p, int operand, bool mod4, MoeParams* v)
{
    if (n_p < 0 || n_p > 32 || (n_p > 0 && !p)) return RAD_E_INVAL;
    v->n = n_p;
    v->operand = operand;
    for (int i = 0; i < n_p; ++i) v->p[i] = p[i];
    if (operand < 6 || operand > (mod4 ? 11 : 7)) return RAD_OK;
    static const char* const kN[4] = { "N", "N_1", "N_2", "N_3" };
    static const char* const kK[4] = { "K", "K_1", "K_2", "K_3" };
    const int q = (operand - 4) / 2;
    v->operand = 2 + (operand & 1);
    const long long nq = rad_param_getdim(p, n_p, mod4 ? kN[q] : "N_odd", -1);
    const long long kq = rad_param_getdim(p, n_p, mod4 ? kK[q] : "K_odd", -1);
    for (int i = 0; i < n_p; ++i) {
        if (!v->p[i].key) continue;
        if (nq > 0 && std::strcmp(v->p[i].key, "N") == 0) v->p[i].ival = nq;
        if (kq > 0 && std::strcmp(v->p[i].key, "K") == 0) v->p[i].ival = kq;
    }
    return RAD_OK;
}

}  /* namespace */

extern "C" int cdna_rad_moe_gemm_iqr(const RadArgs* a, RadStream s) { return moe_iqr_entry(a, s, 2); }
extern "C" int cdna_rad_moe_gemm_iqr_mod4(const RadArgs* a, RadStream s) { return moe_iqr_entry(a, s, 4); }
extern "C" int64_t cdna_rad_moe_gemm_iqr_scratch(const RadArgs* a) { return moe_iqr_scratch(a); }

#define CDNA_MOE_IQR_HOOKS(name, mod4)                                                            \
    extern "C" int cdna_layout_##name(const RadParam* p, int n_p, int operand,                    \
                                      const RadEncoding* enc, const int* sel, const RadTensor* pl,\
                                      int n, RadLayout* out) {                                    \
        MoeParams v;                                                                              \
        const int rc = moe_params(p, n_p, operand, mod4, &v);                                     \
        return rc != RAD_OK ? rc : cdna_layout_gemm_nt_q_iqr(v.p, v.n, v.operand, enc, sel, pl, n, out); \
    }                                                                                             \
    extern "C" int cdna_relayout_##name(const RadParam* p, int n_p, int operand,                  \
                                        const RadEncoding* enc, const int* sel,                   \
                                        const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {\
        MoeParams v;                                                                              \
        const int rc = moe_params(p, n_p, operand, mod4, &v);                                     \
        return rc != RAD_OK ? rc                                                                  \
                            : cdna_relayout_gemm_nt_q_iqr(v.p, v.n, v.operand, enc, sel, pl, n, dst, dst_bytes); \
    }                                                                                             \
    extern "C" int cdna_unrelayout_##name(const RadParam* p, int n_p, int operand,                \
                                          const RadEncoding* enc, const int* sel, const void* src,\
                                          int64_t src_bytes, const RadTensor* pl, int n) {        \
        MoeParams v;                                                                              \
        const int rc = moe_params(p, n_p, operand, mod4, &v);                                     \
        return rc != RAD_OK ? rc                                                                  \
                            : cdna_unrelayout_gemm_nt_q_iqr(v.p, v.n, v.operand, enc, sel, src, src_bytes, pl, n); \
    }
CDNA_MOE_IQR_HOOKS(moe_iqr, false)
CDNA_MOE_IQR_HOOKS(moe_iqr_mod4, true)
#undef CDNA_MOE_IQR_HOOKS
