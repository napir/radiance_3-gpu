/* kandinsky6sr -- Kandinsky 6.0 Video SR (kandinskylab), the distilled two-step checkpoints: a
 * video and picture restorer served as a restoration model (rad_declare_restoration). The core
 * prescales a clip's frames, or a picture's tiles, to the output size; this plugin refines them.
 *
 * ============================== THE MODEL ==============================
 *
 * Kandinsky6SRPipeline without its optional latent upscaler, on a window of 4n + 1 frames:
 *
 *   encode    the K-VAE's encoder (kvae.h) on the frames in [-1, 1], squeezed by 127.5 / 128: the
 *             posterior mode times the scaling factor, `lq`, 64 channels at 1/16 the side and 1/4
 *             the frames (the first frame alone)
 *   noise     x = sqrt(1 - 0.7^2) lq + 0.7 n, n the request seed's normal stream
 *   step      for each of the scheduler's `nfe` timesteps: the DiT on [x | 0 anchor | 0 mask], then
 *             the PiFlow rollout. A latent is a token. in_layer to 1792 (its anchor and mask columns
 *             meet zeros and are not read), 32 blocks of
 *               h += gate_a attn(LN(h)(1 + scale_a) + shift_a)       (no-affine LayerNorm)
 *               h += gate_f ffn(LN(h)(1 + scale_f) + shift_f)
 *             28 heads of 64, q/k/v/out with biases, q and k RMS-normed (f32 eps) then a 3-axis
 *             rotary over (frame, row / 2, column / 2), 16 / 24 / 24 channels, adjacent pairs,
 *             theta 10000; ffn Linear 7168, exact GELU, Linear, no biases. Attention is NABLA:
 *             each head's 1 x 8 x 8 token tiles attend to the key tiles holding the top 80% of
 *             their mean-pooled softmax, and always to those within an 11 x 7 x 7 tile window
 *             (vsa_select's `cdf` form, then attn_vsa). The output layer's modulated norm feeds
 *             ten predictions a channel, which the rollout turns into the next sample
 *   decode    the K-VAE's decoder on x over the scaling factor, (v + 1) 128 / 127.5 - 1
 *
 * rad-convert bakes what depends only on the fixed timesteps (core/format/checkpoint.cpp,
 * finish_kandinsky6_sr): each step's block and output modulation rows, and each step's rollout
 * folded into the output linear, so a step ends x += W_s z + b_s.
 *
 * A latent side must be a multiple of 8 for NABLA's tiles, so pixel sides are multiples of 128.
 * A single frame, a picture's tile or a one-frame clip, is restored as a window of kStill copies
 * of it: on a window of one latent frame the model blurs and speckles, as Kandinsky6SRPipeline
 * does. restoration.tile_side (512) bounds a tile's and a frame's side and
 * restoration.clip_frames (9) a window's frames; both, with kStill, size every buffer.
 */
#include "kvae.h"

#include <arch/rad_arch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace k6sr {

enum : int64_t {
    kHd = 64,
    kTile = 8,                         /* NABLA's tiles are 1 x kTile x kTile latents */
    kSteps = 4,                        /* the most PiFlow steps baked */
    kStill = 5,                        /* the window a single frame is restored in */
};
/* Kandinsky6SRPipeline's default lq_noise_scale. */
constexpr double kNoise = 0.7;
enum : int { kGrpTop = 900, kGrpEnc = 1000, kGrpDec = 1100 };

struct Block {
    rad_weight mod = 0, qkv_b = 0, qn = 0, kn = 0, o_b = 0;
    rad_weight qkv = 0, o = 0, up = 0, down = 0;
    rad_op n1 = 0, proj = 0, qkr = 0, select = 0, attn = 0, out = 0, g1 = 0, n2 = 0, ff_in = 0, gelu = 0,
           ff_out = 0, g2 = 0;
};

struct Model {
    Names nm{""};
    int64_t D = 0, ff = 0, n_blk = 0, n_head = 0, nfe = 0;
    int64_t side = 0, frames_cap = 0;  /* the largest tile or frame side, and the most clip frames */
    int64_t window_cap = 0;            /* the most window frames, frames_cap or kStill */
    int64_t px = 0, max_tok = 0, max_tiles = 0;
    double cdf = 0, pos_scale[3] = {};
    int64_t sta[3] = {};
    KvaeConfig vae;
    Grid grid;
    KvaeEncoder enc;
    KvaeDecoder dec;
    std::vector<Block> blk;
    rad_weight w_in = 0, w_in_b = 0, w_omod = 0, w_step[kSteps] = {}, w_step_b[kSteps] = {};
    rad_buf b_cu = 0, b_pos = 0, b_segs = 0, b_geom = 0, b_sel = 0, b_rnd = 0, b_seed = 0;
    rad_buf b_x = 0, b_noise = 0, b_h = 0, b_z = 0, b_qkv = 0, b_att = 0, b_ao = 0, b_ff = 0;
    rad_buf b_tile = 0, b_clip = 0;
    rad_op op_randn = 0, op_keep = 0, op_scale = 0, op_mix = 0, op_in = 0, op_on = 0, op_step[kSteps] = {};
    rad_op op_tile = 0, op_clip = 0;
    /* Host staging, uploaded at the start of a pass. */
    int32_t cu[2] = {}, segs[2] = {}, geom[RAD_VGEOM_N] = {}, rnd[4] = {};
    uint32_t seed[2] = {};
    std::vector<float> pos;
    Vol lat{};                         /* the latent the passes of the current request share */
    int64_t frames = 0;                /* the frames the decoder writes out */
};

static Model g_model[RAD_MAX_SLOTS];

/* ================================================================== declare */
static rad_weight wt(RadBuilder* b, const char* name, uint32_t dt, std::initializer_list<int64_t> shape, int grp) {
    if (map_copy(b, name, name) < 0) return 0;
    return decl_w(b, name, dt, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
}

/* The modulated, no-affine LayerNorm of h into z: rms_mod's layer form, its [shift | scale] a row
 * of a table (a weight view at issue). */
static rad_op mod_norm(RadBuilder* b, const Model& m) {
    return rw(b, RAD_OP(b, "rms_mod", RAD_PARAMS(RAD_RANGE("M", 1, m.max_tok), RAD_INT("n", m.D), RAD_F64("eps", 1e-5),
                                                RAD_INT("gated", 0), RAD_STR("dtype", "bf16"), RAD_STR("norm", "layer")),
                        RAD_NOWEIGHTS),
              {m.b_h, m.b_cu}, {m.b_h, m.b_z});
}

static rad_op gated_add(RadBuilder* b, const Model& m) {
    return rw(b, RAD_OP(b, "gate_add", RAD_PARAMS(RAD_RANGE("M", 1, m.max_tok), RAD_INT("n", m.D), RAD_STR("dtype", "bf16"),
                                                 RAD_STR("act", "none")), RAD_NOWEIGHTS),
              {m.b_ao, m.b_h, m.b_cu}, {m.b_h});
}

static int declare_block(RadBuilder* b, Model& m, Block& B, int l) {
    Names& nm = m.nm;
    const int64_t D = m.D, T = m.max_tok;
    const char* pre = nm.ckpt("transformer.visual_transformer_blocks.%d", l);
    const int grp = 1 + l;
    B.mod = wt(b, nm.ckpt("%s.visual_modulation.table", pre), RAD_BF16, {m.nfe, 6 * D}, grp);
    B.qn = wt(b, nm.ckpt("%s.self_attention.query_norm.weight", pre), RAD_F32, {kHd}, grp);
    B.kn = wt(b, nm.ckpt("%s.self_attention.key_norm.weight", pre), RAD_F32, {kHd}, grp);
    B.o = wt(b, nm.ckpt("%s.self_attention.out_layer.weight", pre), RAD_BF16, {D, D}, grp);
    B.o_b = wt(b, nm.ckpt("%s.self_attention.out_layer.bias", pre), RAD_BF16, {D}, grp);
    B.up = wt(b, nm.ckpt("%s.feed_forward.net.0.proj.weight", pre), RAD_BF16, {m.ff, D}, grp);
    B.down = wt(b, nm.ckpt("%s.feed_forward.net.2.weight", pre), RAD_BF16, {D, m.ff}, grp);
    {
        const char* qkv = nm.f("k6sr.blk.%d.qkv.weight", l);
        const char* bias = nm.f("k6sr.blk.%d.qkv.bias", l);
        RAD_ARCH_TRY(map_concat(b, qkv, {nm.ckpt("%s.self_attention.to_query.weight", pre),
                                         nm.ckpt("%s.self_attention.to_key.weight", pre),
                                         nm.ckpt("%s.self_attention.to_value.weight", pre)}));
        RAD_ARCH_TRY(map_concat(b, bias, {nm.ckpt("%s.self_attention.to_query.bias", pre),
                                          nm.ckpt("%s.self_attention.to_key.bias", pre),
                                          nm.ckpt("%s.self_attention.to_value.bias", pre)}));
        B.qkv = decl_w(b, qkv, RAD_BF16, {3 * D, D}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
        B.qkv_b = decl_w(b, bias, RAD_BF16, {3 * D}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
    }
    if (!B.mod || !B.qn || !B.kn || !B.o || !B.o_b || !B.up || !B.down || !B.qkv || !B.qkv_b) return RAD_E_INVAL;

    B.n1 = mod_norm(b, m);
    B.proj = gemm_bias_op(b, T, 3 * D, D, B.qkv, B.qkv_b, m.b_z, m.b_qkv);
    B.qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd), RAD_INT("n_head", m.n_head),
                                    RAD_INT("n_head_kv", m.n_head), RAD_F64("theta", 10000.0),
                                    /* nn.RMSNorm's default over f32: finfo(f32).eps */
                                    RAD_F64("eps", 1.1920928955078125e-07), RAD_STR("mode", "gptj_blocks"),
                                    RAD_INT("rotary_dim", kHd), RAD_STR("sections", "8 12 12"), RAD_F64("wadd", 0.0)),
                         RAD_WEIGHTS(B.qn, B.kn)),
               {m.b_qkv, m.b_pos}, {m.b_qkv});
    B.select = rw(b, RAD_OP(b, "vsa_select",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd), RAD_INT("tile_t", 1),
                                       RAD_INT("tile_h", kTile), RAD_INT("tile_w", kTile), RAD_INT("patch", 1),
                                       RAD_F64("cdf", m.cdf), RAD_INT("sta_t", m.sta[0]), RAD_INT("sta_h", m.sta[1]),
                                       RAD_INT("sta_w", m.sta[2])),
                            RAD_NOWEIGHTS),
                  {m.b_qkv, m.b_segs, m.b_geom}, {m.b_sel});
    B.attn = rw(b, RAD_OP(b, "attn_vsa",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd), RAD_INT("tile_t", 1),
                                     RAD_INT("tile_h", kTile), RAD_INT("tile_w", kTile), RAD_INT("patch", 1)),
                          RAD_NOWEIGHTS),
                {m.b_qkv, m.b_segs, m.b_geom, m.b_sel}, {m.b_att});
    B.out = gemm_bias_op(b, T, D, D, B.o, B.o_b, m.b_att, m.b_ao);
    B.g1 = gated_add(b, m);
    B.n2 = mod_norm(b, m);
    B.ff_in = gemm_op(b, T, m.ff, D, B.up, m.b_z, m.b_ff);
    B.gelu = unary(b, "gelu", T, m.ff, m.b_ff, m.b_ff);
    B.ff_out = gemm_op(b, T, D, m.ff, B.down, m.b_ff, m.b_ao);
    B.g2 = gated_add(b, m);
    if (!B.n1 || !B.proj || !B.qkr || !B.select || !B.attn || !B.out || !B.g1 || !B.n2 || !B.ff_in || !B.gelu ||
        !B.ff_out || !B.g2)
        return RAD_E_NOKERNEL;
    return RAD_OK;
}

static std::vector<int64_t> ints(const RadModelMeta* meta, const char* key) {
    std::vector<int64_t> v;
    for (double d : meta_list(meta, key)) v.push_back(int64_t(d));
    return v;
}

static int refuse(const char* why) {
    std::fprintf(stderr, "radiance: kandinsky6sr: %s; convert the Kandinsky 6.0 Video SR distilled pipeline with "
                         "rad-convert\n", why);
    return RAD_E_UNSUPPORTED;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    if (ctx->world_size > 1) return refuse("it runs on one card (--tp 1)");
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;
    /* The release's configs are the original training ones (the diffusers classes take their own
     * defaults), so these are its keys: NABLA and the rotary scale under the 512 visual size. */
    m.D = rad_meta_geti(meta, "transformer.model_dim", 0);
    m.ff = rad_meta_geti(meta, "transformer.ff_dim", 0);
    m.n_blk = rad_meta_geti(meta, "transformer.num_visual_blocks", 0);
    m.nfe = rad_meta_geti(meta, "scheduler.nfe", 0);
    m.n_head = m.D / kHd;
    m.cdf = rad_meta_getf(meta, "transformer.attention_params.512.P", 0);
    m.sta[0] = rad_meta_geti(meta, "transformer.attention_params.512.wT", 0);
    m.sta[1] = rad_meta_geti(meta, "transformer.attention_params.512.wH", 0);
    m.sta[2] = rad_meta_geti(meta, "transformer.attention_params.512.wW", 0);
    const char* attn = rad_meta_gets(meta, "transformer.attention_params.512.type", "");
    const char* method = rad_meta_gets(meta, "transformer.attention_params.512.method", "");
    const auto axes = ints(meta, "transformer.axes_dims"), patch = ints(meta, "transformer.patch_size");
    const auto scale = meta_list(meta, "transformer.sr_params.scale_factor.512");
    m.vae.latent = rad_meta_geti(meta, "vae.z_channels", 0);
    m.vae.layers = rad_meta_geti(meta, "vae.num_res_blocks", 0);
    m.vae.scaling = rad_meta_getf(meta, "vae.scaling_factor", 0.0);
    const double ch = rad_meta_getf(meta, "vae.ch", 0), dch = rad_meta_getf(meta, "vae.decoder_ch", 0);
    for (double f : meta_list(meta, "vae.ch_mult")) m.vae.enc.push_back(int64_t(std::lround(ch * f)));
    for (double f : meta_list(meta, "vae.decoder_ch_mult")) m.vae.dec.push_back(int64_t(std::lround(dch * f)));
    if (m.D <= 0 || m.D % kHd || m.ff <= 0 || m.n_blk < 1 || m.nfe < 1 || m.nfe > kSteps ||
        std::strcmp(attn, "nabla") || std::strcmp(method, "topcdf") ||
        !rad_meta_geti(meta, "transformer.attention_params.512.add_sta", 0) || !(m.cdf > 0 && m.cdf < 1) ||
        m.sta[0] < 1 || m.sta[1] < 1 || m.sta[2] < 1 || scale.size() != 3 ||
        axes != std::vector<int64_t>{16, 24, 24} || patch != std::vector<int64_t>{1, 1, 1} ||
        rad_meta_geti(meta, "transformer.in_visual_dim", 0) != m.vae.latent)
        return refuse("not the transformer this plugin serves (1 x 1 x 1 patches, rotary axes 16/24/24, NABLA "
                      "top-CDF attention with its sliding-tile window, baked PiFlow steps)");
    for (int a = 0; a < 3; ++a) m.pos_scale[a] = 1.0 / scale[size_t(a)];
    if (m.vae.enc.size() != 5 || m.vae.dec.size() != 5 || m.vae.layers < 1 || m.vae.latent != 64 ||
        !(m.vae.scaling > 0) || rad_meta_geti(meta, "vae.temporal_compress_times", 0) != 4 ||
        rad_meta_geti(meta, "vae.temporal_compress_start_level", 0) != 1)
        return refuse("not the K-VAE this plugin serves (5 levels, 64 latent channels, 4x time from level 1)");
    for (size_t l = 0; l < 5; ++l)
        if (m.vae.enc[l] < 8 || m.vae.enc[l] % 8 || m.vae.dec[l] < 8 || m.vae.dec[l] % 8)
            return refuse("K-VAE widths that are not multiples of 8");
    /* The largest tile and window: restoration.tile_side pixels a side (a multiple of 128, the
     * NABLA tile at 16x) and restoration.clip_frames frames (4n + 1). */
    m.side = rad_meta_geti(meta, "restoration.tile_side", 512);
    m.frames_cap = rad_meta_geti(meta, "restoration.clip_frames", 9);
    if (m.side < 128 || m.side % 128 || m.side > 4096 || m.frames_cap < 1 || (m.frames_cap - 1) % 4)
        return RAD_E_INVAL;
    m.px = m.side * m.side;
    m.window_cap = std::max<int64_t>(m.frames_cap, kStill);
    const Vol cap = KvaeEncoder::latent_volume(m.window_cap, m.side, m.side);
    m.max_tok = cap.rows();
    m.max_tiles = m.max_tok / (kTile * kTile);

    /* ---- buffers the passes share */
    const int64_t D = m.D, T = m.max_tok;
    m.b_cu = decl_b(b, nm.f("k6sr.cu"), RAD_I32, {2}, RAD_BUF_PERSIST);
    m.b_pos = decl_b(b, nm.f("k6sr.pos"), RAD_F32, {3, T}, RAD_BUF_PERSIST);
    m.b_segs = decl_b(b, nm.f("k6sr.segs"), RAD_I32, {2}, RAD_BUF_PERSIST);
    m.b_geom = decl_b(b, nm.f("k6sr.geom"), RAD_I32, {RAD_VGEOM_N}, RAD_BUF_PERSIST);
    m.b_rnd = decl_b(b, nm.f("k6sr.rnd"), RAD_I32, {4}, RAD_BUF_PERSIST);
    m.b_seed = decl_b(b, nm.f("k6sr.seed"), RAD_U32, {2}, RAD_BUF_PERSIST);
    m.b_sel = decl_b(b, nm.f("k6sr.sel"), RAD_I32, {m.n_head, m.max_tiles, m.max_tiles});
    m.b_x = decl_b(b, nm.f("k6sr.x"), RAD_BF16, {T, m.vae.latent}, RAD_BUF_PERSIST);
    m.b_noise = decl_b(b, nm.f("k6sr.noise"), RAD_BF16, {T, m.vae.latent});
    m.b_h = decl_b(b, nm.f("k6sr.h"), RAD_BF16, {T, D});
    m.b_z = decl_b(b, nm.f("k6sr.z"), RAD_BF16, {T, D});
    m.b_qkv = decl_b(b, nm.f("k6sr.qkv"), RAD_BF16, {T, 3 * D});
    m.b_att = decl_b(b, nm.f("k6sr.att"), RAD_BF16, {T, D});
    m.b_ao = decl_b(b, nm.f("k6sr.ao"), RAD_BF16, {T, D});
    m.b_ff = decl_b(b, nm.f("k6sr.ff"), RAD_BF16, {T, m.ff});
    m.b_tile = decl_b(b, nm.f("k6sr.tile"), RAD_BF16, {m.px, 3}, RAD_BUF_PERSIST);
    m.b_clip = decl_b(b, nm.f("k6sr.clip"), RAD_U8, {m.frames_cap * m.px, 3}, RAD_BUF_PERSIST);
    if (!m.b_cu || !m.b_pos || !m.b_segs || !m.b_geom || !m.b_rnd || !m.b_seed || !m.b_sel || !m.b_x || !m.b_noise ||
        !m.b_h || !m.b_z || !m.b_qkv || !m.b_att || !m.b_ao || !m.b_ff || !m.b_tile || !m.b_clip)
        return RAD_E_INVAL;
    m.pos.assign(size_t(3 * T), 0.0f);

    /* ---- the encoder, then the noised latent */
    RAD_ARCH_TRY(m.grid.declare(b, nm.f("k6sr.grid")));
    RAD_ARCH_TRY(m.enc.declare(b, nm, m.vae, m.window_cap * m.px, &m.grid, kGrpEnc));
    const int64_t C = m.vae.latent;
    m.op_randn = rw(b, RAD_OP(b, "randn_lanes", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", C), RAD_INT("stride", T),
                                                          RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                    {m.b_rnd, m.b_seed, m.b_noise}, {m.b_noise});
    const std::string keep = KvaeEncoder::list(C, std::sqrt(1.0 - kNoise * kNoise)), add = KvaeEncoder::list(C, 0.0);
    const std::string noise = KvaeEncoder::list(C, kNoise);
    auto affine = [&](const std::string& mul, rad_buf x, rad_buf y) {
        return rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", C),
                            RAD_STR("mul", mul.c_str()), RAD_STR("add", add.c_str()), RAD_STR("mode", "fma"),
                            RAD_STR("dtype", "bf16"), RAD_INT("round", 0)), RAD_NOWEIGHTS), {x}, {y});
    };
    m.op_keep = affine(keep, m.enc.latent, m.b_x);
    m.op_scale = affine(noise, m.b_noise, m.b_noise);
    m.op_mix = rows_op(b, "add", T, C, {m.b_x, m.b_noise}, {m.b_x});
    if (!m.op_randn || !m.op_keep || !m.op_scale || !m.op_mix) return RAD_E_NOKERNEL;

    /* ---- the transformer */
    {
        const char* in = "transformer.visual_embeddings.in_layer.weight";
        RadNameMap cols{};
        cols.declared = in;
        cols.mode = RAD_MAP_COLS;
        cols.n_src = 1;
        cols.src[0] = in;
        cols.src_index[0] = 0;
        cols.src_rows[0] = C;
        if (rad_decl_name_map(b, &cols) < 0) return RAD_E_INVAL;
        m.w_in = decl_w(b, in, RAD_BF16, {D, C}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(kGrpTop));
    }
    m.w_in_b = wt(b, "transformer.visual_embeddings.in_layer.bias", RAD_BF16, {D}, kGrpTop);
    m.w_omod = wt(b, "transformer.out_layer.modulation.table", RAD_BF16, {m.nfe, 2 * D}, kGrpTop);
    if (!m.w_in || !m.w_in_b || !m.w_omod) return RAD_E_INVAL;
    m.op_in = gemm_bias_op(b, T, D, C, m.w_in, m.w_in_b, m.b_x, m.b_h);
    if (!m.op_in) return RAD_E_NOKERNEL;
    m.blk.resize(size_t(m.n_blk));
    for (int l = 0; l < int(m.n_blk); ++l) RAD_ARCH_TRY(declare_block(b, m, m.blk[size_t(l)], l));
    m.op_on = mod_norm(b, m);
    for (int s = 0; s < int(m.nfe); ++s) {
        m.w_step[s] = wt(b, nm.f("transformer.piflow.%d.weight", s), RAD_BF16, {C, D}, kGrpTop);
        m.w_step_b[s] = wt(b, nm.f("transformer.piflow.%d.bias", s), RAD_F32, {C}, kGrpTop);
        if (!m.w_step[s] || !m.w_step_b[s]) return RAD_E_INVAL;
        /* x + W_s z + b_s, the sample its own residual. */
        m.op_step[s] = rw(b, RAD_OP(b, "gemm_nt_bias", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", C),
                                    RAD_INT("K", D), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(m.w_step[s], m.w_step_b[s])),
                          {m.b_z, m.b_x}, {m.b_x});
        if (!m.op_step[s]) return RAD_E_NOKERNEL;
    }

    /* ---- the decoder and the outputs */
    RAD_ARCH_TRY(m.dec.declare(b, nm, m.vae, cap, m.b_x, &m.grid, kGrpDec));
    m.op_tile = cast_op(b, m.px, 3, "bf16", "bf16", m.dec.rgb, m.b_tile);
    m.op_clip = rw(b, RAD_OP(b, "to_rgba8", RAD_PARAMS(RAD_RANGE("M", 1, m.frames_cap * m.px), RAD_INT("n", 3),
                                                      RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                   {m.dec.rgb}, {m.b_clip});
    if (!m.op_tile || !m.op_clip) return RAD_E_NOKERNEL;

    RadRestorationDecl d{};
    d.tile_side = int32_t(m.side);
    d.latent_scale = 16;
    d.output = m.b_tile;
    d.clip_frames = int32_t(m.frames_cap);
    d.clip_output = m.b_clip;
    RAD_ARCH_TRY(rad_declare_restoration(b, &d));
    rad_note(b, "Kandinsky 6 Video SR: %lld blocks of %lld (%lld heads, FFN %lld), %lld PiFlow steps; windows of %lld "
                "frames and tiles up to %lld pixels a side",
             (long long)m.n_blk, (long long)D, (long long)m.n_head, (long long)m.ff, (long long)m.nfe,
             (long long)m.frames_cap, (long long)m.side);
    return RAD_OK;
}

/* ================================================================== the passes */
/* Row `row` of a table weight `w` [rows, width], columns [c0, c0 + n). */
static RadOperand wrow(rad_weight w, int64_t width, int64_t row, int64_t c0, int64_t n) {
    RadOperand o = RAD_W(w);
    o.offset = row * width + c0;
    o.rows = 1;
    if (n != width) o.cols = n;
    return o;
}

static int upload(RadCtx* c, rad_buf b, const void* p, int64_t bytes) {
    return rad_memcpy_async(rad_buf_ptr(c, b), p, bytes, rad_stream(c));
}

/* The noised latent and the steps, over the latent volume `m.lat`. */
static int denoise(RadCtx* c, Model& m, const uint32_t* seed_d) {
    const Vol& v = m.lat;
    const int64_t T = v.rows(), D = m.D;
    if (v.h % kTile || v.w % kTile || T > m.max_tok)
        return rad_step_fail(c, "kandinsky6sr: latent sides must be multiples of 8 (pixel sides of 128)");
    m.cu[0] = 0;
    m.cu[1] = int32_t(T);
    m.segs[0] = 0;
    m.segs[1] = int32_t(T);
    std::memset(m.geom, 0, sizeof m.geom);
    m.geom[RAD_VGEOM_LAT_FRAMES] = int32_t(v.t);
    m.geom[RAD_VGEOM_LAT_H] = int32_t(v.h);
    m.geom[RAD_VGEOM_LAT_W] = int32_t(v.w);
    /* randn_lanes' one sequence: flags, lane, cu {0, T}. */
    m.rnd[0] = RAD_GEN_F_FIRST;
    m.rnd[1] = 0;
    m.rnd[2] = 0;
    m.rnd[3] = int32_t(T);
    for (int64_t t = 0, r = 0; t < v.t; ++t)
        for (int64_t i = 0; i < v.h; ++i)
            for (int64_t j = 0; j < v.w; ++j, ++r) {
                m.pos[size_t(r)] = float(double(t) * m.pos_scale[0]);
                m.pos[size_t(T + r)] = float(double(i) * m.pos_scale[1]);
                m.pos[size_t(2 * T + r)] = float(double(j) * m.pos_scale[2]);
            }
    RAD_ARCH_TRY(upload(c, m.b_cu, m.cu, sizeof m.cu));
    RAD_ARCH_TRY(upload(c, m.b_segs, m.segs, sizeof m.segs));
    RAD_ARCH_TRY(upload(c, m.b_geom, m.geom, sizeof m.geom));
    RAD_ARCH_TRY(upload(c, m.b_rnd, m.rnd, sizeof m.rnd));
    RAD_ARCH_TRY(upload(c, m.b_pos, m.pos.data(), 3 * T * int64_t(sizeof(float))));
    const RadOperand seed = seed_d ? praw(seed_d, RAD_U32, 2) : brows(m.b_seed, 2);
    if (!seed_d) RAD_ARCH_TRY(upload(c, m.b_seed, m.seed, sizeof m.seed));

    const auto x = brows(m.b_x, T), noise = brows(m.b_noise, T);
    RAD_ARCH_TRY(RAD_ISSUE_N(c, m.op_randn, T, RAD_B_N(m.b_rnd, 0, 1), seed, RAD_B_N(m.b_rnd, 1, 1),
                             RAD_B_N(m.b_rnd, 2, 2), brows(m.b_noise, m.max_tok)));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, m.op_keep, T, brows(m.enc.latent, T), x));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, m.op_scale, T, noise, noise));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, m.op_mix, T, x, noise, x));

    const RadOperand cu = brows(m.b_cu, 2), h = brows(m.b_h, T), z = brows(m.b_z, T), qkv = brows(m.b_qkv, T);
    const RadOperand att = brows(m.b_att, T), ao = brows(m.b_ao, T), ffb = brows(m.b_ff, T);
    const RadOperand segs = brows(m.b_segs, 2), geom = brows(m.b_geom, RAD_VGEOM_N);
    const RadOperand pos = praw2(rad_buf_ptr(c, m.b_pos), RAD_F32, 3, T);
    for (int64_t s = 0; s < m.nfe; ++s) {
        RAD_ARCH_TRY(RAD_ISSUE_N(c, m.op_in, T, x, RAD_W(m.w_in), RAD_W(m.w_in_b), RAD_NONE, h));
        for (const Block& B : m.blk) {
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.n1, T, RAD_NONE, RAD_NONE, wrow(B.mod, 6 * D, s, 0, 2 * D), RAD_NONE, cu, h, z));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.proj, T, z, RAD_W(B.qkv), RAD_W(B.qkv_b), RAD_NONE, qkv));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.qkr, T, qkv, pos, RAD_W(B.qn), RAD_W(B.kn)));
            const RadOperand q = bcol(m.b_qkv, 0, D, T), k = bcol(m.b_qkv, D, D, T), vv = bcol(m.b_qkv, 2 * D, D, T);
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.select, T, q, k, RAD_NONE, segs, geom, RAD_B(m.b_sel), RAD_NONE));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.attn, T, q, k, vv, segs, geom, RAD_B(m.b_sel), RAD_NONE, RAD_NONE, att));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.out, T, att, RAD_W(B.o), RAD_W(B.o_b), RAD_NONE, ao));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.g1, T, ao, wrow(B.mod, 6 * D, s, 2 * D, D), cu, h));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.n2, T, RAD_NONE, RAD_NONE, wrow(B.mod, 6 * D, s, 3 * D, 2 * D), RAD_NONE, cu, h, z));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.ff_in, T, z, RAD_W(B.up), ffb));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.gelu, T, ffb, ffb));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.ff_out, T, ffb, RAD_W(B.down), ao));
            RAD_ARCH_TRY(RAD_ISSUE_N(c, B.g2, T, ao, wrow(B.mod, 6 * D, s, 5 * D, D), cu, h));
        }
        RAD_ARCH_TRY(RAD_ISSUE_N(c, m.op_on, T, RAD_NONE, RAD_NONE, wrow(m.w_omod, 2 * D, s, 0, 2 * D), RAD_NONE, cu, h, z));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, m.op_step[s], T, z, RAD_W(m.w_step[s]), RAD_W(m.w_step_b[s]), x, x));
    }
    return RAD_OK;
}

/* The latent volume of a 4n + 1 frame window at h x w pixels, or none. */
static Vol window(int64_t frames, int64_t h, int64_t w) {
    if (frames < 1 || (frames - 1) % 4 || h < 128 || w < 128 || h % 128 || w % 128) return {};
    return KvaeEncoder::latent_volume(frames, h, w);
}

static int clip_pass(RadCtx* c, Model& m, const RadBatch* batch) {
    const RadVideoGenBatch* v = batch->vgen_b;
    /* chunk and n_chunks number a longer clip's windows; each window runs on its own. */
    if (!v || v->lane) return rad_step_fail(c, "kandinsky6sr: one window a pass");
    switch (batch->gen) {
    case RAD_GEN_PASS_VENCODE: {
        if (!v->enc_pixels) return rad_step_fail(c, "kandinsky6sr: an encode pass without frames");
        m.lat = window(v->enc_frames, v->enc_height, v->enc_width);
        if (!m.lat.rows() || v->enc_frames > m.window_cap || v->enc_height > m.side || v->enc_width > m.side)
            return rad_step_fail(c, "kandinsky6sr: a window the encoder cannot take");
        m.frames = v->geom.frames;
        const Vol clip{v->enc_frames, v->enc_height, v->enc_width};
        return m.enc.issue(c, praw2(v->enc_pixels, RAD_F32, clip.rows(), 3), true, clip, false);
    }
    case RAD_GEN_PASS_VSTEP:
        if (!m.lat.rows() || v->geom.lat_frames != m.lat.t || v->geom.lat_h != m.lat.h || v->geom.lat_w != m.lat.w)
            return rad_step_fail(c, "kandinsky6sr: a step pass of another window than encoded");
        return denoise(c, m, v->seed);
    case RAD_GEN_PASS_VDECODE: {
        if (!m.lat.rows()) return rad_step_fail(c, "kandinsky6sr: a decode pass before its step");
        RAD_ARCH_TRY(m.dec.issue(c, m.lat));
        const Vol px = KvaeDecoder::pixel_volume(m.lat);
        const int64_t rows = m.frames * px.plane();
        return RAD_ISSUE_N(c, m.op_clip, rows, brows(m.dec.rgb, rows), brows(m.b_clip, rows));
    }
    }
    return rad_step_fail(c, "kandinsky6sr: an unknown video pass");
}

static int tile_pass(RadCtx* c, Model& m, const RadBatch* batch) {
    const RadGenBatch* g = batch->gen_b;
    if (!g || g->dec_height != m.side || g->dec_width != m.side)
        return rad_step_fail(c, "kandinsky6sr: a tile of another side than declared");
    m.lat = window(kStill, m.side, m.side);
    m.frames = 1;
    switch (batch->gen) {
    case RAD_GEN_PASS_COND:
        return m.enc.issue(c, praw2(g->px, RAD_BF16, m.px, 3), false, {kStill, m.side, m.side}, true);
    case RAD_GEN_PASS_DENOISE:
        return denoise(c, m, g->seed);
    case RAD_GEN_PASS_DECODE:
        /* The window's first frame. */
        RAD_ARCH_TRY(m.dec.issue(c, m.lat));
        return RAD_ISSUE_N(c, m.op_tile, m.px, brows(m.dec.rgb, m.px), brows(m.b_tile, m.px));
    }
    return rad_step_fail(c, "kandinsky6sr: an unknown tile pass");
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    int status = RAD_E_INVAL;
    if (batch->gen == RAD_GEN_PASS_VENCODE || batch->gen == RAD_GEN_PASS_VSTEP || batch->gen == RAD_GEN_PASS_VDECODE)
        status = clip_pass(c, m, batch);
    else if (batch->gen_b)
        status = tile_pass(c, m, batch);
    if (status < 0) rad_step_fail(c, "kandinsky6sr: a restoration pass failed");
}

/* The window the driver stages (rad_arch_encode_geom): frames padded to 4n + 1 by repeating the
 * last, a single frame to kStill, the latent grid and no text rows. */
static int64_t encode_geom(int32_t kind, const int64_t* in, int32_t* out, int64_t cap) {
    if (kind != RAD_GEN_PASS_VENCODE || !in) return RAD_E_UNSUPPORTED;
    const int64_t frames = in[0], padded = frames < 1 ? 0 : std::max<int64_t>(kStill, 4 * ((frames + 2) / 4) + 1);
    const Vol v = window(padded, in[1], in[2]);
    if (!v.rows() || in[3] != 3) return RAD_E_SHAPE;
    if (!out) return 25;
    if (cap < 25) return RAD_E_SHAPE;
    std::memset(out, 0, 25 * sizeof(int32_t));
    out[0] = int32_t(frames);
    out[1] = int32_t(v.h);
    out[2] = int32_t(v.w);
    out[23] = int32_t(padded);
    out[24] = int32_t(v.t);
    return 25;
}

}  // namespace k6sr

#ifndef RAD_ARCH_NO_EXPORTS
extern "C" int64_t rad_arch_encode_geom(int32_t kind, const int64_t* in, int32_t* out, int64_t cap) {
    return k6sr::encode_geom(kind, in, out, cap);
}

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(k6sr, "kandinsky6sr", "", "0.1.0",
                "Kandinsky 6.0 Video SR: two-step PiFlow restoration of 9-frame windows and 512-pixel tiles "
                "(K-VAE, NABLA attention), bf16")
#endif
