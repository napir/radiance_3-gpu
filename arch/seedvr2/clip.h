// SPDX-License-Identifier: Apache-2.0
#pragma once
/* A fresh clip: the source frames padded to whole 4n + 1 the way the runner pads them, encoded
 * once, restored in one pass and decoded at the source length. */
#include <algorithm>
#include "colour.h"

namespace seedvr2_clip {
using namespace rad::arch;

static int64_t padded_length(int64_t n) { return 1 + 4 * ((n + 2) / 4); }

// Entry 0 preserves the original source count across the driver's repeat-last staging.
// Entries 23 and 24 are the RadVideoGenBatch encoder geometry ABI.
static int64_t encode_geometry(int32_t kind, const int64_t* in, int32_t* out, int64_t cap) {
    constexpr int entries = 25;
    if (kind != RAD_GEN_PASS_VENCODE || !in || in[0] < 1 || in[0] > INT32_MAX ||
        in[1] < 1 || in[1] > INT32_MAX || in[1] % 16 || in[2] < 1 || in[2] > INT32_MAX || in[2] % 16 ||
        in[3] != 3 || (out && cap < entries)) return RAD_E_INVAL;
    const int64_t padded = padded_length(in[0]);
    if (padded > INT32_MAX) return RAD_E_SHAPE;
    if (out) {
        std::fill_n(out, entries, 0);
        out[0] = in[0];
        out[23] = padded;
        out[24] = 1 + (padded - 1) / 4;
    }
    return entries;
}

struct FreshClip {
    int64_t pixel_capacity;
    int frames, padded_frames, h, w;
    rad_buf pixels;
    rad_op copy;
    bool updated;

    int declare(RadBuilder* b, const RadBuildCtx* ctx) {
        if (ctx->max_tok < 1 || ctx->max_tok > INT32_MAX / 256) return RAD_E_SHAPE;
        pixel_capacity = ctx->max_tok * 256;
        frames = 0;
        updated = false;
        pixels = decl_b(b, "vae.reflected_rgb", RAD_F32, {pixel_capacity, 3}, RAD_BUF_PERSIST);
        if (!pixels) return RAD_E_INVAL;
        copy = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, pixel_capacity), RAD_INT("n", 3),
                  RAD_STR("from", "f32"), RAD_STR("to", "f32")), RAD_NOWEIGHTS), {}, {pixels});
        return copy ? RAD_OK : RAD_E_NOKERNEL;
    }

    // pad_video_temporal appends preceding frames in reverse. For very short clips
    // it reverses frames [1,N), then fills the rest with the last frame.
    static int tail_source(int n, int count, int i) {
        if (count < n) return n - 2 - i;
        return i < n - 1 ? n - 1 - i : n - 1;
    }

    int encode(RadCtx* c, const RadBatch* batch) {
        frames = 0;
        updated = false;
        const auto* clip = batch->vgen_b;
        if (!clip || !clip->enc_pixels || !clip->enc_geom_d || clip->lane ||
            clip->enc_height < 1 || clip->enc_width < 1 || clip->enc_height % 16 || clip->enc_width % 16)
            return rad_step_fail(c, "SeedVR2 SR requires one fresh aligned RGB clip");
        const int n = clip->enc_geom_d[0], padded = clip->enc_frames;
        const int64_t plane = int64_t(clip->enc_height) * clip->enc_width;
        if (n < 1 || padded != padded_length(n) || plane > pixel_capacity / padded)
            return rad_step_fail(c, "SeedVR2 SR clip has invalid original length or exceeds capacity");
        auto media = *clip;
        if (padded > n) {
            const auto prefix = plane * n;
            RAD_ARCH_TRY(RAD_ISSUE_N(c, copy, prefix, RAD_P_T2(clip->enc_pixels, RAD_F32, prefix, 3),
                                     brows(pixels, prefix)));
            for (int i = 0; i < padded - n; ++i) {
                const int source = tail_source(n, padded - n, i);
                auto dst = brows(pixels, plane);
                dst.offset = (n + i) * plane * 3;
                RAD_ARCH_TRY(RAD_ISSUE_N(c, copy, plane, RAD_P_T2(clip->enc_pixels + source * plane * 3,
                                         RAD_F32, plane, 3), dst));
            }
            media.enc_pixels = static_cast<const float*>(rad_buf_ptr(c, pixels));
        }
        auto pass = *batch;
        pass.vgen_b = &media;
        RAD_ARCH_TRY(seedvr2_vae_encode::encode(c, &pass));
        frames = n;
        padded_frames = padded;
        h = media.enc_height;
        w = media.enc_width;
        return RAD_OK;
    }

    int latent_frames() const { return 1 + (padded_frames - 1) / 4; }
    int patches() const { return latent_frames() * (h / 16) * (w / 16); }

    bool matches(const RadVideoGenBatch* clip) const {
        return frames && clip && !clip->lane && clip->geom.frames == frames &&
               clip->geom.lat_frames == latent_frames() && clip->geom.lat_h == h / 8 && clip->geom.lat_w == w / 8;
    }

    int decode(RadCtx* c, const RadBatch* batch) {
        const auto* clip = batch->vgen_b;
        if (batch->gen != RAD_GEN_PASS_VDECODE || !updated || !matches(clip) ||
            clip->n_frames_out != frames)
            return rad_step_fail(c, "SeedVR2 SR decode requires one complete updated clip at its original length");
        RAD_ARCH_TRY(seedvr2_vae_decoder_input::decode_volume(c, latent_frames(), h / 8, w / 8));
        // generation_phases trims sample[:ori_length] after decoding the padded volume, then fixes colour.
        RAD_ARCH_TRY(seedvr2_colour::apply(c, rad_slot(c), seedvr2_vae_decoder_input::decoders[rad_slot(c)].output.output,
                                           frames, h, w));
        return seedvr2_vae_decoder_input::issue_rgb8(c, rad_slot(c), int64_t(frames) * h * w);
    }
};
} // namespace seedvr2_clip
