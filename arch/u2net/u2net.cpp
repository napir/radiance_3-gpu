/* u2net -- U^2-Net (xuebinqin/U-2-Net: u2net, u2netp and their retrainings) and IS-Net
 * (xuebinqin/DIS: isnet, isnet-general-use): a picture to the mask of its salient subject. An image filter (abi/rad_builder.h, rad_declare_image_filter) that reads
 * the picture whole: the core resizes it to `side` x `side` (RAD_FILTER_INPUT_RESIZE), one pass
 * writes the fused saliency map, and the core stretches it to 0..1 and resizes it back
 * (RAD_FILTER_OUTPUT_MASK_STRETCH), as U^2-Net's own test script does.
 *
 * ============================== THE MODEL ==============================
 *
 * As rad-convert's importer writes it (core/format/checkpoint.cpp, open_u2net): every convolution
 * under u2net. with its BatchNorm folded in, at the module's own name.
 *
 *   REBNCONV   a 3x3 convolution at a dilation, then ReLU (the norm folded into it)
 *   RSU-D      (stage1 RSU7 .. stage4 RSU4) rebnconvin, then an encoder of rebnconv1..D-1, a 2x2
 *              ceil-mode max pool between each, and rebnconvD at dilation 2 at the bottom; a decoder
 *              rebnconv(D-1)d..1d, each over cat(the level below upsampled, the encoder's output at
 *              its level); the result rebnconv1d + rebnconvin
 *   RSU4F      the same at one size, the pools replaced by dilations 1, 2, 4, 8
 *   U^2-Net    stage1..6 (RSU7, RSU6, RSU5, RSU4, RSU4F, RSU4F) with a pool between each, stage5d..
 *              stage1d over cat(the stage below upsampled, the encoder stage), side1..6 a 3x3
 *              convolution to one channel at each decoder stage (and stage6), upsampled to the
 *              picture, and outconv, a 1x1 convolution over the six: sigmoid of that is the mask
 *   IS-Net     the same stages behind conv_in, a 3x3 stride-2 convolution (no norm, no ReLU), so
 *              every level is half the picture's side; no outconv: the mask is sigmoid of side1
 *              upsampled to the picture
 *
 * Every upsample is torch's bilinear at a size, align_corners False (resize_bilinear). The picture
 * is normalised by ImageNet's mean and deviation from 0..1 RGB (U^2-Net's reference divides by the
 * picture's brightest value first; for a picture with a pure white value, as most have, that is
 * the same). IS-Net's subtracts 0.5 and divides by 1.
 *
 * ============================== THE PASS ==============================
 *
 * Each feature map is a dense bf16 image, channels innermost. A convolution is im2col_nhwc then a
 * GEMM, the ReLU after it; a convolution over a concatenation writes its two inputs' receptive
 * fields side by side into one column buffer (the weight's columns run channel-major, so the
 * concatenation's columns are the two halves'), and one GEMM reads both. A side output is held
 * eight channels wide (its weight zero-padded) because resize_bilinear's device kernel takes
 * whole groups of eight; its first channel is copied into the fused six-channel map.
 *
 * The declaration walks the network once and records each op with its operands, in order; a pass
 * replays the list.
 */
#include <arch/rad_arch.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace u2net {

using namespace rad::arch;

/* Every resize is one level up, or a side output's from its level to the picture. */
enum { kLevels = 6, kSides = 6, kSidePad = 8, kGeoms = 2 * kLevels };

/* The stages in execution order: the encoder, then the decoder. */
struct StageDef { const char* name; int depth; bool flat; int level; };
static const StageDef kStages[] = {
    { "stage1", 7, false, 0 }, { "stage2", 6, false, 1 }, { "stage3", 5, false, 2 },
    { "stage4", 4, false, 3 }, { "stage5", 4, true, 4 },  { "stage6", 4, true, 5 },
    { "stage5d", 4, true, 4 }, { "stage4d", 4, false, 3 }, { "stage3d", 5, false, 2 },
    { "stage2d", 6, false, 1 }, { "stage1d", 7, false, 0 },
};
enum { kStageCount = (int)(sizeof(kStages) / sizeof(kStages[0])) };

/* An operand: a dense raw view of a buffer (or of the pass's pixels), a column slice of a buffer,
 * a run of rows of a one-dimensional buffer, a weight, or none. */
struct Opd {
    enum Kind { Raw, Pixels, Col, Rows, Weight, None } kind = None;
    rad_buf    b = 0;
    rad_weight w = 0;
    uint32_t   dt = RAD_BF16;
    int64_t    rows = 0, cols = 0, first = 0;
};
struct Call {
    rad_op           op = 0;
    int64_t          n = 0;
    std::vector<Opd> o;
};

/* A feature map: `side` x `side` pixels of `ch` channels in buffer `b`, dense. */
struct Map {
    rad_buf  b = 0;
    int64_t  side = 0, ch = 0;
    uint32_t dt = RAD_BF16;
    int64_t  px() const { return side * side; }
};

struct Model {
    Names   nm{""};
    int64_t side = 320, conv_in = 0;   /* conv_in: IS-Net's stem width, 0 for U^2-Net */
    int64_t mid[kStageCount] = {}, out[kStageCount] = {};
    int64_t sz[kLevels] = {};
    int64_t kmax = 0, midmax = 0, outmax = 0;
    rad_buf b_xn = 0, b_col = 0, b_geom = 0, b_out = 0;
    rad_buf enc[kLevels] = {}, dec[kLevels] = {}, tmp[kLevels] = {}, pool[kLevels] = {};
    rad_buf H[kLevels] = {}, Q[kLevels] = {}, D[kLevels] = {}, U[kLevels] = {};
    rad_buf b_side = 0, b_sideup = 0, b_cat6 = 0, b_d0 = 0;
    std::vector<int64_t> geoms;      /* resize_bilinear's (1, h, w, H, W), five a resize */
    std::vector<Call> calls;
};

static Model g_model[RAD_MAX_SLOTS];

/* ================================================================== operands */
static Opd raw(rad_buf b, uint32_t dt, int64_t rows, int64_t cols) {
    Opd o;
    o.kind = Opd::Raw;
    o.b = b;
    o.dt = dt;
    o.rows = rows;
    o.cols = cols;
    return o;
}
static Opd img(const Map& m) { return raw(m.b, m.dt, m.side, m.side * m.ch); }
static Opd rows(const Map& m) { return raw(m.b, m.dt, m.px(), m.ch); }
static Opd col(rad_buf b, int64_t c0, int64_t w, int64_t rows) {
    Opd o;
    o.kind = Opd::Col;
    o.b = b;
    o.first = c0;
    o.cols = w;
    o.rows = rows;
    return o;
}
static Opd run(rad_buf b, int64_t first, int64_t n) {
    Opd o;
    o.kind = Opd::Rows;
    o.b = b;
    o.first = first;
    o.rows = n;
    return o;
}
static Opd wgt(rad_weight w) {
    Opd o;
    o.kind = Opd::Weight;
    o.w = w;
    return o;
}
static Opd none() { return Opd{}; }

static void record(Model& m, rad_op op, int64_t n, std::vector<Opd> o) {
    m.calls.push_back(Call{ op, n, std::move(o) });
}

/* ================================================================== declare */
/* A k x k convolution of `a` (and `c`, concatenated after it) to `cout` channels at dilation
 * `dil`, its result into `y` ([P, cout] rows from column `y0` of a buffer `y_cols` wide; dense
 * when y_cols is 0), ReLU'd unless `relu` is false. `wname` is the checkpoint's module name;
 * `pad_rows` zero-pads the weight's output channels; at a `stride` the result is that much
 * smaller a side. */
static int conv(RadBuilder* b, Model& m, const char* wname, const Map& a, const Map* c,
                int64_t cout, int64_t k, int64_t dil, rad_buf y, int64_t y0, int64_t y_cols,
                bool relu, int64_t pad_rows = 0, int64_t stride = 1) {
    Names& nm = m.nm;
    const int64_t so = (a.side - 1) / stride + 1;   /* "same" padding: k / 2 a side */
    const int64_t P = so * so, cin = a.ch + (c ? c->ch : 0), K = cin * k * k;
    const int64_t N = pad_rows ? pad_rows : cout;
    const char* src_w = nm.ckpt("%s.weight", wname);
    const char* src_b = nm.ckpt("%s.bias", wname);
    const char* wn = pad_rows ? nm.f("%s.weight.x%lld", wname, (long long)pad_rows)
                              : nm.f("%s.weight", wname);
    const char* bn = pad_rows ? nm.f("%s.bias.x%lld", wname, (long long)pad_rows)
                              : nm.f("%s.bias", wname);
    if (pad_rows) {
        if (map_pad(b, wn, src_w, 0, pad_rows) < 0 || map_pad(b, bn, src_b, 0, pad_rows) < 0)
            return RAD_E_INVAL;
    } else if (map_copy(b, wn, src_w) < 0 || map_copy(b, bn, src_b) < 0) {
        return RAD_E_INVAL;
    }
    const rad_weight w = decl_w(b, wn, RAD_BF16, { N, K }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                                grp_layer(0));
    const rad_weight bias = decl_w(b, bn, RAD_BF16, { N }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                                   grp_layer(0));
    if (!w || !bias) return RAD_E_INVAL;
    Opd A = raw(a.b, RAD_BF16, P, K);
    if (k > 1) {
        int64_t c0 = 0;
        for (const Map* x : { &a, c }) {
            if (!x) continue;
            const rad_op op = RAD_OP(b, "im2col_nhwc",
                                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("cin", x->ch),
                                                RAD_INT("k", k), RAD_INT("stride", stride),
                                                RAD_STR("pad", "same"), RAD_INT("up", 1),
                                                RAD_STR("dtype", "bf16"), RAD_INT("dil", dil)),
                                     RAD_NOWEIGHTS);
            if (!op) return RAD_E_INVAL;
            rw(b, op, { x->b }, { m.b_col });
            record(m, op, P, { img(*x), col(m.b_col, c0, x->ch * k * k, P) });
            c0 += x->ch * k * k;
        }
        A = col(m.b_col, 0, K, P);
    } else if (c || stride != 1) {
        return RAD_E_INVAL;   /* a 1x1 convolution reads one dense map */
    }
    const rad_op g = RAD_OP(b, "gemm_nt_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", N), RAD_INT("K", K),
                                       RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                            RAD_WEIGHTS(w, bias));
    if (!g) return RAD_E_INVAL;
    rw(b, g, { k > 1 ? m.b_col : a.b }, { y });
    const Opd Y = y_cols ? col(y, y0, N, P) : raw(y, RAD_BF16, P, N);
    record(m, g, P, { A, wgt(w), wgt(bias), none(), Y });
    if (relu) {
        const rad_op r = unary(b, "relu", P, N, y, y);
        if (!r) return RAD_E_INVAL;
        record(m, r, P, { raw(y, RAD_BF16, P, N), raw(y, RAD_BF16, P, N) });
    }
    return RAD_OK;
}

/* The index of resize (1, h, h) -> (1, H, H) in the geometry table, added when new. */
static int64_t geom(Model& m, int64_t h, int64_t H) {
    for (size_t i = 0; i < m.geoms.size(); i += 5)
        if (m.geoms[i + 1] == h && m.geoms[i + 3] == H) return (int64_t)i / 5;
    for (int64_t v : { (int64_t)1, h, h, H, H }) m.geoms.push_back(v);
    return (int64_t)m.geoms.size() / 5 - 1;
}

/* `x` resized to `H` a side into `y`, dense. The geometry rows are written at the pass's start. */
static int upsample(RadBuilder* b, Model& m, const Map& x, int64_t H, rad_buf y) {
    const int64_t gi = geom(m, x.side, H);
    if (gi >= kGeoms) return RAD_E_INVAL;
    const rad_op op = RAD_OP(b, "resize_bilinear",
                             RAD_PARAMS(RAD_RANGE("M", 1, H * H), RAD_INT("n", x.ch),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS);
    if (!op) return RAD_E_INVAL;
    rw(b, op, { x.b, m.b_geom }, { y });
    record(m, op, H * H, { rows(x), run(m.b_geom, gi * 5, 5), raw(y, RAD_BF16, H * H, x.ch) });
    return RAD_OK;
}

static int pool2(RadBuilder* b, Model& m, const Map& x, rad_buf y) {
    const int64_t so = (x.side + 1) / 2;
    const rad_op op = RAD_OP(b, "max_pool_nhwc",
                             RAD_PARAMS(RAD_RANGE("M", 1, so * so), RAD_INT("cin", x.ch),
                                        RAD_INT("k", 2), RAD_INT("stride", 2),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS);
    if (!op) return RAD_E_INVAL;
    rw(b, op, { x.b }, { y });
    record(m, op, so * so, { img(x), raw(y, RAD_BF16, so * so, x.ch) });
    return RAD_OK;
}

/* One RSU stage over `x` (and `x2` concatenated after it) into `out` (its rebnconvin, then the
 * residual added in place). */
static int rsu(RadBuilder* b, Model& m, int si, const Map& x, const Map* x2, rad_buf out) {
    const StageDef& S = kStages[si];
    Names& nm = m.nm;
    const int64_t mid = m.mid[si], oc = m.out[si], D = S.depth;
    auto lv = [&](int64_t j) { return S.flat ? S.level : S.level + j; };
    auto map = [&](rad_buf buf, int64_t j, int64_t ch) {
        Map r;
        r.b = buf;
        r.side = m.sz[lv(j)];
        r.ch = ch;
        return r;
    };
    auto name = [&](const char* fmt, long long i) {
        char t[64];
        std::snprintf(t, sizeof t, fmt, i);
        return nm.ckpt("u2net.%s.%s", S.name, t);
    };
    auto dil = [&](int64_t k) { return S.flat ? (int64_t)1 << (k - 1) : (int64_t)1; };
    const Map hxin = map(out, 0, oc);
    RAD_ARCH_TRY(conv(b, m, nm.ckpt("u2net.%s.rebnconvin", S.name), x, x2, oc, 3, 1, out, 0, 0,
                      true));
    /* The encoder: rebnconv k's output at slot k - 1, its input the pool of the slot above. */
    for (int64_t k = 1; k <= D - 1; ++k) {
        Map in = hxin;
        if (k > 1) {
            const Map above = map(m.enc[k - 2], k - 2, mid);
            if (S.flat) {
                in = above;
            } else {
                RAD_ARCH_TRY(pool2(b, m, above, m.pool[k - 1]));
                in = map(m.pool[k - 1], k - 1, mid);
            }
        }
        RAD_ARCH_TRY(conv(b, m, name("rebnconv%lld", (long long)k), in, nullptr, mid, 3, dil(k),
                          m.enc[k - 1], 0, 0, true));
    }
    /* The bottom, beside the last encoder output. */
    RAD_ARCH_TRY(conv(b, m, name("rebnconv%lld", (long long)D), map(m.enc[D - 2], D - 2, mid),
                      nullptr, mid, 3, S.flat ? (int64_t)1 << (D - 1) : 2, m.dec[D - 2], 0, 0,
                      true));
    /* The decoder: rebnconv kd over cat(dec, enc) at slot k - 1, into the slot above's dec. */
    for (int64_t k = D - 1; k >= 1; --k) {
        const Map dk = map(m.dec[k - 1], k - 1, mid), ek = map(m.enc[k - 1], k - 1, mid);
        if (k == 1) {
            RAD_ARCH_TRY(conv(b, m, name("rebnconv%lldd", 1ll), dk, &ek, oc, 3, 1, m.tmp[0], 0, 0,
                              true));
            break;
        }
        if (S.flat) {
            RAD_ARCH_TRY(conv(b, m, name("rebnconv%lldd", (long long)k), dk, &ek, mid, 3, dil(k),
                              m.dec[k - 2], 0, 0, true));
        } else {
            RAD_ARCH_TRY(conv(b, m, name("rebnconv%lldd", (long long)k), dk, &ek, mid, 3, 1,
                              m.tmp[k - 1], 0, 0, true));
            RAD_ARCH_TRY(upsample(b, m, map(m.tmp[k - 1], k - 1, mid), m.sz[lv(k - 2)],
                                  m.dec[k - 2]));
        }
    }
    const int64_t P = hxin.px();
    const rad_op add = add_op(b, P, oc, m.tmp[0], out, out);
    if (!add) return RAD_E_INVAL;
    record(m, add, P, { raw(m.tmp[0], RAD_BF16, P, oc), raw(out, RAD_BF16, P, oc),
                        raw(out, RAD_BF16, P, oc) });
    return RAD_OK;
}

/* One resize's geometry written by int_affine as constants (mul 0, add the value). */
static rad_op const_op(RadBuilder* b, const std::vector<int64_t>& v, rad_buf y) {
    std::string src, mul, add;
    for (size_t j = 0; j < v.size(); ++j) {
        if (j) { src += ' '; mul += ' '; add += ' '; }
        src += "-1";
        mul += "0";
        add += std::to_string(v[j]);
    }
    return rw(b, RAD_OP(b, "int_affine",
                        RAD_PARAMS(RAD_RANGE("M", 1, (int64_t)v.size()), RAD_STR("src", src.c_str()),
                                   RAD_STR("mul", mul.c_str()), RAD_STR("add", add.c_str())),
                        RAD_NOWEIGHTS),
              { y }, { y });
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: u2net runs on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    m.side = rad_meta_geti(meta, "u2net.side", 320);
    m.conv_in = rad_meta_geti(meta, "u2net.conv_in", 0);
    bool ok = m.side >= 32 && m.side <= 1024 && rad_meta_geti(meta, "u2net.in", 3) == 3 &&
              m.conv_in >= 0 && m.conv_in % 8 == 0;
    for (int i = 0; i < kStageCount; ++i) {
        char k[64];
        std::snprintf(k, sizeof k, "u2net.%s.mid", kStages[i].name);
        m.mid[i] = rad_meta_geti(meta, k, 0);
        std::snprintf(k, sizeof k, "u2net.%s.out", kStages[i].name);
        m.out[i] = rad_meta_geti(meta, k, 0);
        ok = ok && m.mid[i] > 0 && m.out[i] > 0 && m.mid[i] % 8 == 0 && m.out[i] % 8 == 0;
        m.midmax = std::max(m.midmax, m.mid[i]);
        m.outmax = std::max(m.outmax, m.out[i]);
    }
    if (!ok) {
        fprintf(stderr, "radiance: u2net: the container's geometry is not a U^2-Net this plugin "
                        "serves (RGB in, every stage's middle channels a multiple of 8, a side of "
                        "32..1024); convert the checkpoint with rad-convert\n");
        return RAD_E_UNSUPPORTED;
    }
    m.sz[0] = m.conv_in ? (m.side + 1) / 2 : m.side;
    for (int l = 1; l < kLevels; ++l) m.sz[l] = (m.sz[l - 1] + 1) / 2;
    if (m.sz[kLevels - 2] < 2) {
        fprintf(stderr, "radiance: u2net: side %lld is too small for %d downsampling levels\n",
                (long long)m.side, (int)(kLevels - 1) + (m.conv_in ? 1 : 0));
        return RAD_E_UNSUPPORTED;
    }
    /* The widest im2col: each stage's rebnconvin and its decoder's concatenations. */
    for (int i = 0; i < kStageCount; ++i) {
        const int64_t in = i == 0 ? (m.conv_in ? m.conv_in : 3) : i < 6 ? m.out[i - 1] : m.out[i - 1] + m.out[10 - i];
        m.kmax = std::max({ m.kmax, in * 9, 2 * m.mid[i] * 9, m.out[i] * 9 });
    }
    const int64_t wide = std::max(m.midmax, m.outmax);
    Names& nm = m.nm;
    const int64_t P0 = m.side * m.side, F0 = m.sz[0] * m.sz[0];
    auto pb = [&](const char* name, uint32_t dt, int64_t r, int64_t c) {
        return decl_b(b, nm.f("%s", name), dt, { r, c });
    };
    m.b_xn = pb("xn", RAD_BF16, P0, 3);
    m.b_col = pb("col", RAD_BF16, F0, std::max<int64_t>(m.kmax, 27));
    for (int l = 0; l < kLevels; ++l) {
        const int64_t P = m.sz[l] * m.sz[l];
        char t[32];
        std::snprintf(t, sizeof t, "enc%d", l);   m.enc[l] = pb(t, RAD_BF16, P, m.midmax);
        std::snprintf(t, sizeof t, "dec%d", l);   m.dec[l] = pb(t, RAD_BF16, P, m.midmax);
        std::snprintf(t, sizeof t, "tmp%d", l);   m.tmp[l] = pb(t, RAD_BF16, P, wide);
        std::snprintf(t, sizeof t, "pool%d", l);  m.pool[l] = pb(t, RAD_BF16, P, m.midmax);
        std::snprintf(t, sizeof t, "hx%d", l);    m.H[l] = pb(t, RAD_BF16, P, m.outmax);
        std::snprintf(t, sizeof t, "hxp%d", l);
        m.Q[l] = pb(t, RAD_BF16, P, std::max(m.outmax, m.conv_in));   /* hxp0: conv_in's */
        std::snprintf(t, sizeof t, "hxd%d", l);   m.D[l] = pb(t, RAD_BF16, P, m.outmax);
        std::snprintf(t, sizeof t, "hxup%d", l);  m.U[l] = pb(t, RAD_BF16, P, m.outmax);
    }
    m.b_side = pb("side", RAD_BF16, m.sz[m.conv_in ? 0 : 1] * m.sz[m.conv_in ? 0 : 1], kSidePad);
    m.b_sideup = pb("side_up", RAD_BF16, P0, kSidePad);
    if (!m.conv_in) m.b_cat6 = pb("sides", RAD_BF16, P0, kSides);
    m.b_d0 = pb("d0", RAD_BF16, P0, 1);
    m.b_geom = decl_b(b, nm.f("geom"), RAD_I32, { kGeoms * 5 }, RAD_BUF_PERSIST);
    m.b_out = decl_b(b, nm.f("image_out"), RAD_F32, { P0, 1 }, RAD_BUF_PERSIST);

    /* The resizes' geometry, written first in every pass: each level from the one below, each side
     * output's level to the picture. */
    for (int l = 1; l < kLevels; ++l) geom(m, m.sz[l], m.sz[l - 1]);
    if (m.conv_in)
        geom(m, m.sz[0], m.side);
    else
        for (int l = 2; l < kLevels; ++l) geom(m, m.sz[l], m.sz[0]);
    for (size_t i = 0; i < m.geoms.size(); i += 5) {
        const std::vector<int64_t> g(m.geoms.begin() + (ptrdiff_t)i,
                                     m.geoms.begin() + (ptrdiff_t)i + 5);
        const rad_op op = const_op(b, g, m.b_geom);
        if (!op) return RAD_E_INVAL;
        record(m, op, 5, { run(m.b_geom, (int64_t)i, 5), run(m.b_geom, (int64_t)i, 5) });
    }

    /* ImageNet normalisation (IS-Net's: mean 0.5, std 1): (x - mean) / std as x / std - mean / std,
     * in f32, rounded once to bf16. */
    {
        const double in_mean[3] = { 0.485, 0.456, 0.406 }, in_sd[3] = { 0.229, 0.224, 0.225 };
        const double is_mean[3] = { 0.5, 0.5, 0.5 }, is_sd[3] = { 1, 1, 1 };
        const double* mean = m.conv_in ? is_mean : in_mean;
        const double* sd = m.conv_in ? is_sd : in_sd;
        char mul[96], add[96];
        std::snprintf(mul, sizeof mul, "%.9g %.9g %.9g", 1.0 / sd[0], 1.0 / sd[1], 1.0 / sd[2]);
        std::snprintf(add, sizeof add, "%.9g %.9g %.9g", -mean[0] / sd[0], -mean[1] / sd[1],
                      -mean[2] / sd[2]);
        const rad_op op = rw(b, RAD_OP(b, "chan_affine",
                                       RAD_PARAMS(RAD_RANGE("M", 1, P0), RAD_INT("n", 3),
                                                  RAD_STR("mul", mul), RAD_STR("add", add),
                                                  RAD_STR("mode", "fma"), RAD_STR("dtype", "f32"),
                                                  RAD_INT("round", 0)),
                                       RAD_NOWEIGHTS),
                             {}, { m.b_xn });
        if (!op) return RAD_E_INVAL;
        Opd px;
        px.kind = Opd::Pixels;
        px.dt = RAD_F32;
        px.rows = P0;
        px.cols = 3;
        record(m, op, P0, { px, raw(m.b_xn, RAD_BF16, P0, 3) });
    }
    auto lmap = [&](rad_buf buf, int l, int64_t ch) {
        Map r;
        r.b = buf;
        r.side = m.sz[l];
        r.ch = ch;
        return r;
    };
    /* The encoder. */
    {
        Map x;
        x.b = m.b_xn;
        x.side = m.side;
        x.ch = 3;
        if (m.conv_in) {
            RAD_ARCH_TRY(conv(b, m, "u2net.conv_in", x, nullptr, m.conv_in, 3, 1, m.Q[0], 0, 0,
                              false, 0, 2));
            x = lmap(m.Q[0], 0, m.conv_in);
        }
        RAD_ARCH_TRY(rsu(b, m, 0, x, nullptr, m.H[0]));
        for (int l = 1; l < kLevels; ++l) {
            RAD_ARCH_TRY(pool2(b, m, lmap(m.H[l - 1], l - 1, m.out[l - 1]), m.Q[l]));
            RAD_ARCH_TRY(rsu(b, m, l, lmap(m.Q[l], l, m.out[l - 1]), nullptr, m.H[l]));
        }
    }
    /* The decoder: stage (l+1)d at level l over cat(the level below upsampled, hx(l+1)). */
    for (int l = kLevels - 2; l >= 0; --l) {
        const int si = 10 - l;                     /* stage5d is index 6, stage1d 10 */
        const Map below = l == kLevels - 2 ? lmap(m.H[l + 1], l + 1, m.out[5])
                                           : lmap(m.D[l + 1], l + 1, m.out[si - 1]);
        RAD_ARCH_TRY(upsample(b, m, below, m.sz[l], m.U[l]));
        const Map up = lmap(m.U[l], l, below.ch), skip = lmap(m.H[l], l, m.out[l]);
        RAD_ARCH_TRY(rsu(b, m, si, up, &skip, m.D[l]));
    }
    /* IS-Net: side1 upsampled to the picture, through its sigmoid. */
    if (m.conv_in) {
        RAD_ARCH_TRY(conv(b, m, nm.ckpt("u2net.side1"), lmap(m.D[0], 0, m.out[10]), nullptr, 1, 3,
                          1, m.b_side, 0, 0, false, kSidePad));
        RAD_ARCH_TRY(upsample(b, m, lmap(m.b_side, 0, kSidePad), m.side, m.b_sideup));
        const rad_op cp = cast_op(b, P0, 1, "bf16", "bf16", m.b_sideup, m.b_d0);
        if (!cp) return RAD_E_INVAL;
        record(m, cp, P0, { col(m.b_sideup, 0, 1, P0), raw(m.b_d0, RAD_BF16, P0, 1) });
    }
    /* U^2-Net: the side outputs into the six-channel map, then the fused one through its
     * sigmoid. */
    for (int s = 1; s <= (m.conv_in ? 0 : kSides); ++s) {
        const int l = s - 1;
        const Map src = s == kSides ? lmap(m.H[5], 5, m.out[5]) : lmap(m.D[l], l, m.out[10 - l]);
        const char* wn = nm.ckpt("u2net.side%d", s);
        if (s == 1) {
            RAD_ARCH_TRY(conv(b, m, wn, src, nullptr, 1, 3, 1, m.b_cat6, 0, kSides, false));
            continue;
        }
        RAD_ARCH_TRY(conv(b, m, wn, src, nullptr, 1, 3, 1, m.b_side, 0, 0, false, kSidePad));
        RAD_ARCH_TRY(upsample(b, m, lmap(m.b_side, l, kSidePad), m.side, m.b_sideup));
        const rad_op cp = cast_op(b, P0, 1, "bf16", "bf16", m.b_sideup, m.b_cat6);
        if (!cp) return RAD_E_INVAL;
        record(m, cp, P0, { col(m.b_sideup, 0, 1, P0), col(m.b_cat6, s - 1, 1, P0) });
    }
    {
        if (!m.conv_in) {
            Map six;
            six.b = m.b_cat6;
            six.side = m.side;
            six.ch = kSides;
            RAD_ARCH_TRY(conv(b, m, "u2net.outconv", six, nullptr, 1, 1, 1, m.b_d0, 0, 0, false));
        }
        const rad_op sg = unary(b, "sigmoid", P0, 1, "bf16", m.b_d0, m.b_out);
        if (!sg) return RAD_E_INVAL;
        record(m, sg, P0, { raw(m.b_d0, RAD_BF16, P0, 1), raw(m.b_out, RAD_F32, P0, 1) });
    }
    RadImageFilterDecl d{};
    const char* nmeta = rad_meta_gets(meta, "general.name", "");
    d.name = *nmeta ? nmeta : "u2net";
    d.scale = 1;
    d.tile = (int32_t)m.side;
    d.input = RAD_FILTER_INPUT_RESIZE;
    d.output = RAD_FILTER_OUTPUT_MASK_STRETCH;
    d.image_out = m.b_out;
    RAD_ARCH_TRY(rad_declare_image_filter(b, &d));
    rad_note(b, "%s: a %lldx%lld mask, stages of %lld..%lld middle and %lld output channels, "
                "%zu ops a pass", m.conv_in ? "IS-Net" : "U^2-Net", (long long)m.side, (long long)m.side,
             (long long)*std::min_element(m.mid, m.mid + kStageCount), (long long)m.midmax,
             (long long)m.outmax, m.calls.size());
    return RAD_OK;
}

/* ================================================================== the pass */
static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const RadFilterBatch* F = batch->filt_b;
    if (batch->gen != RAD_GEN_PASS_FILTER || !F) {
        rad_step_fail(c, "u2net is an image filter and runs filter passes only");
        return;
    }
    if (F->tile != m.side || F->scale != 1) {
        rad_step_fail(c, "u2net: a filter pass of another size than declared");
        return;
    }
    std::vector<RadOperand> o;
    for (const Call& k : m.calls) {
        o.clear();
        for (const Opd& p : k.o) {
            switch (p.kind) {
            case Opd::Raw:
                o.push_back(RAD_P_T2(rad_buf_ptr(c, p.b), p.dt, p.rows, p.cols));
                break;
            case Opd::Pixels:
                o.push_back(RAD_P_T2(F->pixels, RAD_F32, p.rows, p.cols));
                break;
            case Opd::Col:    o.push_back(bcol(p.b, p.first, p.cols, p.rows)); break;
            case Opd::Rows:   o.push_back(brow_slice(p.b, p.first, p.rows, 1)); break;
            case Opd::Weight: o.push_back(RAD_W(p.w)); break;
            case Opd::None:   o.push_back(RAD_NONE); break;
            }
        }
        rad_issue(c, k.op, o.data(), (int)o.size(), k.n);
    }
}

/* ================================================================== the probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    const int64_t s = rad_meta_geti(meta, "u2net.side", 320);
    out->gen_rows = s * s;
    out->gen_filter = 1;
    return RAD_OK;
}

}  /* namespace u2net */

RAD_ARCH_PROBE(u2net)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(u2net, "u2net", "", "0.1.0",
                "U^2-Net (u2net, u2netp) and IS-Net: the mask of a picture's salient subject; bf16")
