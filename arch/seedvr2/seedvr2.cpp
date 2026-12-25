// SPDX-License-Identifier: Apache-2.0
/* seedvr2 -- SeedVR2 3B (ByteDance-Seed): one-step diffusion restoration of pictures and clips. A
 * restoration filter (abi/rad_builder.h, rad_declare_restoration): the core cuts a picture into
 * tiles of seedvr2.tile_side pixels and a clip into runs of up to restoration.clip_frames frames,
 * and the plugin restores each at its own size.
 *
 * ============================== THE MODEL ==============================
 *
 *   encode    the causal 3D VAE's encoder (ema_vae_fp16) on 2 x - 1: 16 latent channels at 8x
 *             space and 4x time, its mode times 0.9152
 *   predict   the NaDiT (dit.h) on [noise | latent] in 1 x 2 x 2 patches with the fixed positive
 *             prompt (pos_emb.pt) as text, at t = 1000; 32 blocks of window attention, 20 heads of
 *             128, the first ten with separate visual and text weights
 *   correct   x0 = x_t - v, the sampler's one Euler step
 *   decode    the VAE's decoder on x0 over 0.9152
 *   colour    the decoded detail over the input's colour (colour.h), ComfyUI-SeedVR2's default
 *
 * The noise is Radiance's Philox stream (randn_lanes), so a seed reproduces Radiance's output and
 * not the reference's torch.randn_like. A still takes the package's seedvr2.seed; a clip its
 * request's.
 *
 * rad-convert reads ComfyUI-SeedVR2's E4M3 checkpoint as shipped, with the VAE and pos_emb.pt
 * added (core/format/checkpoint.cpp, open_seedvr2, says what it folds); docs/ARCHITECTURES.md has
 * the command.
 *
 * ============================== WHAT IS QUANTISED ==============================
 *
 * The blocks' linears are LinearQ (rad_linear.h): bf16, or the checkpoint's E4M3 values in
 * 128 x 128 blocks of unit scale (W8A8 over a per-128 E4M3 activation). Everything else is bf16.
 */
#include "clip.h"
#include "dit.h"
#include "vae.h"

namespace seedvr2 {

struct Model {
    Names nm;
    Dit dit;
    seedvr2_clip::FreshClip clip;
    int max_frames = 1, side = 0;
    int64_t voxels = 0;  // x_t's rows: a full window at the tile side
    rad_buf x_t = 0, seed = 0, control = 0, tile_rgb = 0;
    rad_op draw = 0, copy_rgb = 0;
    uint32_t seed_words[2] = {};
    int32_t host_control[4] = {};
};
static Model models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    const auto side = rad_meta_geti(meta, "seedvr2.tile_side", 0);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS ||
        side < 16 || side > 4096 || side % 16) return RAD_E_INVAL;
    Dims dims;
    RAD_ARCH_TRY(read_dims(meta, &dims));
    const int axis = side / 16;
    const int rows = axis * axis;
    if (ctx->max_tok < rows) return RAD_E_SHAPE;
    auto& m = models[slot];
    m.copy_rgb = 0;  // Set below for a clip-capable file only; the slot may have held one.
    const auto frames = rad_meta_geti(meta, "restoration.clip_frames", 1);
    if (frames < 1 || frames > INT32_MAX) return RAD_E_INVAL;
    m.max_frames = frames;
    m.side = side;
    const bool temporal = frames > 1;
    const int64_t padded = seedvr2_clip::padded_length(frames);
    const int64_t latent_frames = 1 + (padded - 1) / 4;
    auto tile = *ctx;
    tile.max_tok = padded * rows;
    if (temporal) RAD_ARCH_TRY(m.clip.declare(b, &tile));
    RAD_ARCH_TRY(seedvr2_vae::declare_vae_bundle(b, meta, &tile, rows * latent_frames, temporal, false));
    if (temporal) RAD_ARCH_TRY(seedvr2_vae_decoder_input::declare_rgb8(b, slot));
    const auto& decoder = seedvr2_vae_decoder_input::decoders[slot];
    RAD_ARCH_TRY(seedvr2_colour::declare(b, slot, seedvr2_vae_stem::stems[slot].capacity, decoder.output.output));
    const int64_t voxels = decoder.capacity;
    m.voxels = voxels;
    m.x_t = decl_b(b, "dit.x_t", RAD_BF16, {voxels, kLatent}, RAD_BUF_PERSIST);
    m.control = decl_b(b, "sampler.draw_control", RAD_I32, {4}, RAD_BUF_PERSIST);
    m.seed = decl_b(b, "sampler.restoration_seed", RAD_U32, {2}, RAD_BUF_PERSIST);
    if (!m.x_t || !m.control || !m.seed) return RAD_E_INVAL;
    m.draw = rw(b, RAD_OP(b, "randn_lanes", RAD_PARAMS(RAD_RANGE("M", 1, voxels), RAD_INT("n", kLatent),
                RAD_INT("stride", voxels), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.control}, {m.x_t});
    if (!m.draw) return RAD_E_NOKERNEL;
    RAD_ARCH_TRY(m.dit.declare(b, m.nm, dims, rows * latent_frames, latent_frames, axis, m.x_t,
                               seedvr2_vae_encode::tails[slot].encoded, decoder.latent));
    // A still request (gen::FilterRequest) carries no seed: every tile uses the package seed.
    const uint64_t seed = rad_meta_geti(meta, "seedvr2.seed", 0);
    m.seed_words[0] = static_cast<uint32_t>(seed);
    m.seed_words[1] = static_cast<uint32_t>(seed >> 32);
    m.tile_rgb = decoder.output.output;
    if (temporal) {
        auto& stem = seedvr2_vae_stem::stems[slot];
        stem.tile_copy = seedvr2_vae_stem::tile_copy(b, stem);
        const auto pixels = side * side;
        m.tile_rgb = decl_b(b, "vae.restoration_tile", RAD_BF16, {pixels, 3}, RAD_BUF_PERSIST);
        if (!m.tile_rgb || !stem.tile_copy) return RAD_E_INVAL;
        m.copy_rgb = cast_op(b, pixels, 3, "bf16", "bf16", decoder.output.output, m.tile_rgb);
        if (!m.copy_rgb) return RAD_E_NOKERNEL;
    }
    RadRestorationDecl restoration{static_cast<int>(side), 16, m.tile_rgb, temporal ? static_cast<int32_t>(frames) : 0,
                                   temporal ? seedvr2_vae_decoder_input::outputs[slot].pixels : RAD_NULL_HANDLE};
    return rad_declare_restoration(b, &restoration);
}

/* The noise over `voxels` latent voxels, from a device seed. randn_lanes takes x_t at its declared
 * stride, so a still or a smaller window passes every row and the control bounds what it draws. */
static int draw_noise(RadCtx* c, Model& m, int64_t voxels, const uint32_t* seed) {
    m.host_control[0] = RAD_GEN_F_FIRST;
    m.host_control[1] = 0;    // one source, lane zero
    m.host_control[2] = 0;
    m.host_control[3] = int32_t(voxels);
    auto* control = static_cast<int32_t*>(rad_buf_ptr(c, m.control));
    if (rad_memcpy_async(control, m.host_control, sizeof(m.host_control), rad_stream(c)) < 0)
        return rad_step_fail(c, "SeedVR2: the sampler control upload failed");
    RAD_ISSUE_N(c, m.draw, voxels, praw(control, RAD_I32, 1), praw(seed, RAD_U32, 2),
                praw(control + 1, RAD_I32, 1), praw(control + 2, RAD_I32, 2), brows(m.x_t, m.voxels));
    return RAD_OK;
}

static int denoise(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    const auto* tile = batch->gen_b;
    if (tile->dec_height <= 0 || tile->dec_width <= 0 || tile->dec_height % 16 || tile->dec_width % 16 ||
        int64_t(tile->dec_height / 16) * (tile->dec_width / 16) != batch->n_tok)
        return rad_step_fail(c, "SeedVR2 requires an aligned still tile matching its patch count");
    const uint32_t* seed = tile->seed;
    if (!seed) {
        void* device = rad_buf_ptr(c, m.seed);
        RAD_ARCH_TRY(rad_memcpy_async(device, m.seed_words, sizeof(m.seed_words), rad_stream(c)));
        seed = static_cast<const uint32_t*>(device);
    }
    RAD_ARCH_TRY(draw_noise(c, m, 4 * batch->n_tok, seed));
    return m.dit.step(c, {1, tile->dec_height / 16, tile->dec_width / 16});
}

static int video(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    const auto* v = batch->vgen_b;
    /* chunk and n_chunks number a longer clip's windows; each window runs on its own. */
    if (m.max_frames == 1 || !v || v->lane) return RAD_E_INVAL;
    if (batch->gen == RAD_GEN_PASS_VENCODE) {
        m.clip.frames = 0;
        m.clip.updated = false;
        if (!v->enc_geom_d || v->enc_geom_d[0] > m.max_frames ||
            v->enc_height > m.side || v->enc_width > m.side) return RAD_E_SHAPE;
        return m.clip.encode(c, batch);
    }
    if (batch->gen == RAD_GEN_PASS_VDECODE) {
        RAD_ARCH_TRY(m.clip.decode(c, batch));
        m.clip.frames = 0;
        m.clip.updated = false;
        return RAD_OK;
    }
    if (m.clip.updated || !m.clip.matches(v) || !v->seed || v->geom.n_text != kText ||
        batch->n_tok != m.clip.patches() + kText || v->n_steps != 1 || v->step)
        return RAD_E_SHAPE;
    RAD_ARCH_TRY(draw_noise(c, m, 4 * m.clip.patches(), v->seed));
    RAD_ARCH_TRY(m.dit.step(c, {m.clip.latent_frames(), m.clip.h / 16, m.clip.w / 16}));
    m.clip.updated = true;
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    int status = RAD_E_INVAL;
    if (batch->gen == RAD_GEN_PASS_VENCODE || batch->gen == RAD_GEN_PASS_VSTEP || batch->gen == RAD_GEN_PASS_VDECODE) {
        status = video(c, batch);
    } else if (batch->gen_b) {
        m.clip.frames = 0;
        m.clip.updated = false;
        switch (batch->gen) {
        case RAD_GEN_PASS_COND: status = seedvr2_vae_encode::encode(c, batch); break;
        case RAD_GEN_PASS_DENOISE: status = denoise(c, batch); break;
        case RAD_GEN_PASS_DECODE:
            status = seedvr2_vae_decoder_input::decode(c, batch);
            if (status >= 0)
                status = seedvr2_colour::apply(c, rad_slot(c), seedvr2_vae_decoder_input::decoders[rad_slot(c)].output.output,
                                               1, batch->gen_b->dec_height, batch->gen_b->dec_width);
            if (status >= 0 && m.copy_rgb) {
                const int64_t rows = int64_t(batch->gen_b->dec_height) * batch->gen_b->dec_width;
                const auto rgb = seedvr2_vae_decoder_input::decoders[rad_slot(c)].output.output;
                status = RAD_ISSUE_N(c, m.copy_rgb, rows, brows(rgb, rows), brows(m.tile_rgb, rows));
            }
            break;
        }
    }
    if (status < 0) rad_step_fail(c, "SeedVR2 restoration pass failed");
}
} // namespace seedvr2

#ifndef RAD_ARCH_NO_EXPORTS
extern "C" int64_t rad_arch_encode_geom(int32_t kind, const int64_t* in, int32_t* out, int64_t cap) {
    const auto n = seedvr2_clip::encode_geometry(kind, in, out, cap);
    if (n > 0 && out) {
        out[1] = in[1] / 8;
        out[2] = in[2] / 8;
        out[3] = seedvr2::kText;
    }
    return n;
}

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2, "seedvr2", "", "0.1", "SeedVR2 3B one-step restoration")
#endif
