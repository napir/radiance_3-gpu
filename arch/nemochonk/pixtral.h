/* Pixtral vision tower + PatchMerger + 2-layer vision-language adapter for Mistral 5 / NemoChonk.
 *
 * All weights are plain BF16 (RAD_ACCESS_PER_REQUEST, unsharded), matching both
 * NemoChonk-Nano-95B-A7B-Preview and NemoChonk-Flash-422B-A24B-Preview:
 *   - Stem:        vision_encoder.patch_conv.weight [W, 3, 14, 14] -> [W, 588]
 *   - Pre-norm:    vision_encoder.ln_pre.weight [W] (RMSNorm eps=1e-5)
 *   - 30 blocks:   attention_norm, wq/wk/wv (concat -> qkv), 2D axial pixtral_rope,
 *                  non-causal embed_attn, wo, ffn_norm, w1/w3 (concat -> gate_up),
 *                  SiLU-gated SwiGLU, w2
 *   - Post-norm:   pre_mm_projector_norm.weight [W] (when add_pre_mm_projector_layer_norm)
 *   - PatchMerger: pixtral_merge (2x2 channel-major) + patch_merger.merging_layer.weight [W, 4W]
 *   - Adapter:     vision_language_adapter.w_in.weight [D, W] -> gelu_tanh (or gelu)
 *                  -> vision_language_adapter.w_out.weight [D, D] -> v.out (RAD_BUF_PERSIST)
 */
#pragma once
#include <arch/rad_arch.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace nemochonk {
using namespace rad::arch;

struct PixtralVision {
    struct Norm {
        rad_weight w = 0;
        rad_op rms = 0, gain = 0;
    };
    struct Layer {
        Norm n1, n2;
        rad_weight qkv = 0, out = 0, gu = 0, down = 0;
        rad_op project = 0, rope = 0, attn = 0, output = 0, add1 = 0;
        rad_op gate = 0, act = 0, gate_mul = 0, ffn = 0, add2 = 0;
    };

    bool on = false;
    bool use_pre_proj_norm = true;
    int64_t P = 0, width = 0, heads = 0, hd = 0, ff = 0, depth = 0, patch_dim = 0;
    int64_t merge = 0, embd = 0, max_grid = 0;

    rad_buf x = 0, h = 0, qkv = 0, att = 0, o = 0, gu = 0, ffn = 0, packed = 0, merged = 0,
            proj = 0, out = 0;
    rad_weight patch = 0, merger = 0, linear1 = 0, linear2 = 0;
    rad_op stem = 0, pack = 0, merge_op = 0, project1 = 0, gelu = 0, project2 = 0;
    Norm pre, post;
    std::vector<Layer> layers;

    static int64_t vi(const RadModelMeta* meta, const char* vkey, const char* ckey,
                      int64_t dflt = 0) {
        if (!meta) return dflt;
        if (vkey) {
            const int64_t v = rad_meta_geti(meta, (std::string("vision_encoder.") + vkey).c_str(),
                                            INT64_MIN);
            if (v != INT64_MIN) return v;
        }
        if (ckey) {
            const int64_t v = rad_meta_geti(meta, (std::string("vision_config.") + ckey).c_str(),
                                            INT64_MIN);
            if (v != INT64_MIN) return v;
        }
        return dflt;
    }

    static bool vb(const RadModelMeta* meta, const char* key, bool dflt) {
        const char* s = meta ? rad_meta_gets(meta, key, "") : "";
        if (!s || !*s) return dflt;
        if (!std::strcmp(s, "1") || !std::strcmp(s, "true") || !std::strcmp(s, "True"))
            return true;
        if (!std::strcmp(s, "0") || !std::strcmp(s, "false") || !std::strcmp(s, "False"))
            return false;
        return dflt;
    }

    static bool present(const RadModelMeta* meta) {
        if (!meta) return false;
        const char* vmt = rad_meta_gets(meta, "vision_config.model_type", "");
        if (*vmt && std::strcmp(vmt, "pixtral") != 0) return false;
        return vi(meta, "hidden_size", "hidden_size", 0) > 0 &&
               vi(meta, "num_hidden_layers", "num_hidden_layers", 0) > 0 &&
               vi(meta, "patch_size", "patch_size", 0) > 0;
    }

    static int64_t merge_factor(const RadModelMeta* meta) {
        if (!present(meta)) return 0;
        int64_t m = rad_meta_geti(meta, "vision_encoder.spatial_merge_size", 0);
        if (m <= 0) m = rad_meta_geti(meta, "spatial_merge_size", 2);
        return m > 0 ? m * m : 0;
    }

    /* Probe whether the backing container/checkpoint actually carries vision weights, mapping
     * v.patch.weight once so declare() does not re-map it. Returns:
     *   1  vision weights available (or no backing container -> declare vision),
     *   0  backing container is text-only (no v.patch.weight -> skip vision cleanly),
     *  <0  error. */
    static int probe_backing(RadBuilder* b, Names& nm, bool has_backing) {
        RAD_ARCH_TRY(map_copy(b, nm.f("v.patch.weight"), nm.ckpt("vision_encoder.patch_conv.weight")));
        if (!has_backing) return 1;
        RadEncoding enc{};
        return weight_enc(b, nm.f("v.patch.weight"), &enc) ? 1 : 0;
    }

    int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, Names& nm,
                int64_t output_width, int first_group, bool patch_mapped) {
        on = false;
        if (!ctx || ctx->max_enc_patches <= 0 || !present(meta)) return RAD_OK;

        const char* proj_id = rad_meta_gets(meta, "vision_encoder.mm_projector_id", "patch_merge");
        if (*proj_id && std::strcmp(proj_id, "patch_merge") != 0) return RAD_E_UNSUPPORTED;
        if (vb(meta, "vision_encoder.adapter_bias", false)) return RAD_E_UNSUPPORTED;

        width = vi(meta, "hidden_size", "hidden_size", 0);
        heads = vi(meta, "num_attention_heads", "num_attention_heads", 0);
        ff    = vi(meta, "intermediate_size", "intermediate_size", 0);
        depth = vi(meta, "num_hidden_layers", "num_hidden_layers", 0);
        const int64_t ps         = vi(meta, "patch_size", "patch_size", 0);
        const int64_t channels   = vi(meta, "num_channels", "num_channels", 3);
        const int64_t image_size = vi(meta, "max_image_size", "image_size",
                                      vi(meta, "image_size", "image_size", 1540));
        merge = rad_meta_geti(meta, "vision_encoder.spatial_merge_size",
                              rad_meta_geti(meta, "spatial_merge_size", 2));
        embd = output_width;
        double theta = rad_meta_getf(meta, "vision_encoder.rope_theta", 0.0);
        if (!(theta > 0.0)) theta = rad_meta_getf(meta, "vision_config.rope_theta", 10000.0);
        const double eps = meta->rms_eps > 0.0f ? (double)meta->rms_eps : 1e-5;
        use_pre_proj_norm = vb(meta, "vision_encoder.add_pre_mm_projector_layer_norm", true);
        const bool gelu_tanh = vb(meta, "vision_encoder.projector_gelu_tanh_approximate", true);

        if (width <= 0 || heads <= 0 || width % heads || (width / heads) % 4 || ff <= 0 ||
            depth <= 0 || ps <= 0 || channels != 3 || merge != 2 || embd <= 0 || image_size < ps ||
            !(theta > 0.0) || !std::isfinite(theta) || !(eps > 0.0) || !std::isfinite(eps))
            return RAD_E_INVAL;

        hd = width / heads;
        patch_dim = channels * ps * ps;
        max_grid = image_size / ps;

        const int64_t mm = merge * merge;
        const int64_t max_seg = ctx->max_enc_patches;
        P = max_seg;
        if (P % mm) return RAD_E_SHAPE;
        if (ctx->shape_probe) P = std::max(mm, std::min(P, ctx->max_tok) / mm * mm);
        if (P < mm) return RAD_E_INVAL;
        const int64_t R = P / mm;

        auto buf = [&](const char* name, int64_t rows, int64_t cols, uint32_t flags = 0) {
            return decl_b(b, nm.f("v.%s", name), RAD_BF16, { rows, cols }, flags);
        };
        x      = buf("x", P, width);
        h      = buf("h", P, width);
        qkv    = buf("qkv", P, 3 * width);
        att    = buf("attn", P, width);
        o      = buf("o", P, width);
        gu     = buf("gate_up", P, 2 * ff);
        ffn    = buf("ff", P, ff);
        packed = buf("packed", R, mm * width);
        merged = buf("merged", R, width);
        proj   = buf("proj", R, embd);
        out    = buf("out", R, embd, RAD_BUF_PERSIST);
        if (!x || !h || !qkv || !att || !o || !gu || !ffn || !packed || !merged || !proj || !out)
            return RAD_E_INVAL;

        auto weight = [&](const char* dest, const char* src, std::initializer_list<int64_t> shape,
                          RadWeightGroup group) -> rad_weight {
            if (src && map_copy(b, dest, src) < 0) return 0;
            return decl_w(b, dest, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group);
        };
        auto gemm = [&](int64_t rows, int64_t N, int64_t K, rad_weight w) {
            return RAD_OP(b, "gemm_nt",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(w));
        };
        auto norm = [&](Norm& n, const char* dest, const char* src, RadWeightGroup group, double e,
                        rad_buf from, rad_buf to) -> int {
            n.w = weight(dest, src, { width }, group);
            if (!n.w) return RAD_E_INVAL;
            n.rms = rw(b,
                       RAD_OP(b, "rmsnorm_p",
                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                         RAD_F64("eps", e), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       { from }, { to });
            n.gain = rw(b,
                        RAD_OP(b, "mul_weight",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(n.w)),
                        { to }, { to });
            return (n.rms && n.gain) ? RAD_OK : RAD_E_INVAL;
        };
        auto add = [&] {
            return RAD_OP(
                b, "add",
                RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width), RAD_STR("dtype", "bf16")),
                RAD_NOWEIGHTS);
        };

        patch = weight(nm.f("v.patch.weight"),
                       patch_mapped ? nullptr : nm.ckpt("vision_encoder.patch_conv.weight"),
                       { width, patch_dim }, grp_model());
        if (!patch) return RAD_E_INVAL;
        stem = rw(b, gemm(P, width, patch_dim, patch), {}, { x });
        if (!stem) return RAD_E_INVAL;
        RAD_ARCH_TRY(norm(pre, nm.f("v.pre.weight"), nm.ckpt("vision_encoder.ln_pre.weight"),
                          grp_model(), 1e-5, x, x));

        /* Native Mistral Pixtral wq/wk store complex RoPE pairs interleaved (2*i, 2*i+1) per head,
         * while pixtral_rope pairs halves (i, i + hd/2) matching HF PixtralRotaryEmbedding.
         * Permute q and k rows per head at convert/load time via RAD_MAP_ROWS; leave v intact. */
        std::vector<int64_t> rope_src_row((size_t)width);
        const int64_t half_hd = hd / 2;
        for (int64_t r = 0; r < width; ++r) {
            const int64_t head = r / hd;
            const int64_t d    = r % hd;
            rope_src_row[(size_t)r] = head * hd + (d < half_hd ? 2 * d : 2 * (d - half_hd) + 1);
        }
        auto map_qkv_permuted = [&](const char* dn, const std::string& qn, const std::string& kn,
                                    const std::string& vn) -> int {
            for (const std::string* sp : { &qn, &kn }) {
                for (int64_t r = 0; r < width; r += 8) {
                    RadNameMap mp = map_base(dn, RAD_MAP_ROWS);
                    for (int64_t k = r; k < std::min<int64_t>(r + 8, width); ++k) {
                        mp.src[mp.n_src]       = sp->c_str();
                        mp.src_index[mp.n_src] = (int)rope_src_row[(size_t)k];
                        mp.src_rows[mp.n_src]  = 1;
                        ++mp.n_src;
                    }
                    if (rad_decl_name_map(b, &mp) < 0) return RAD_E_INVAL;
                }
            }
            return map_rows(b, dn, { { vn.c_str(), 0, width } });
        };

        layers.assign((size_t)depth, Layer{});
        for (int64_t i = 0; i < depth; ++i) {
            Layer& l = layers[(size_t)i];
            const long long li = i;
            const auto group = grp_layer(first_group + (int)i);
            RAD_ARCH_TRY(norm(l.n1, nm.f("v.blk.%lld.n1.weight", li),
                              nm.ckpt("vision_encoder.transformer.layers.%lld.attention_norm.weight", li),
                              group, 1e-5, x, h));
            RAD_ARCH_TRY(norm(l.n2, nm.f("v.blk.%lld.n2.weight", li),
                              nm.ckpt("vision_encoder.transformer.layers.%lld.ffn_norm.weight", li),
                              group, 1e-5, x, h));
            {
                const std::string qn = nm.ckpt("vision_encoder.transformer.layers.%lld.attention.wq.weight", li);
                const std::string kn = nm.ckpt("vision_encoder.transformer.layers.%lld.attention.wk.weight", li);
                const std::string vn = nm.ckpt("vision_encoder.transformer.layers.%lld.attention.wv.weight", li);
                RAD_ARCH_TRY(map_qkv_permuted(nm.f("v.blk.%lld.qkv.weight", li), qn, kn, vn));
            }
            l.qkv = decl_w(b, nm.f("v.blk.%lld.qkv.weight", li), RAD_BF16, { 3 * width, width },
                           RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group);
            l.out = weight(nm.f("v.blk.%lld.out.weight", li),
                           nm.ckpt("vision_encoder.transformer.layers.%lld.attention.wo.weight", li),
                           { width, width }, group);
            RAD_ARCH_TRY(map_concat(
                b, nm.f("v.blk.%lld.gate_up.weight", li),
                { nm.ckpt("vision_encoder.transformer.layers.%lld.feed_forward.w1.weight", li),
                  nm.ckpt("vision_encoder.transformer.layers.%lld.feed_forward.w3.weight", li) },
                0));
            l.gu = decl_w(b, nm.f("v.blk.%lld.gate_up.weight", li), RAD_BF16, { 2 * ff, width },
                          RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group);
            l.down = weight(nm.f("v.blk.%lld.down.weight", li),
                            nm.ckpt("vision_encoder.transformer.layers.%lld.feed_forward.w2.weight", li),
                            { width, ff }, group);
            if (!l.qkv || !l.out || !l.gu || !l.down) return RAD_E_INVAL;

            l.project = rw(b, gemm(P, 3 * width, width, l.qkv), { h }, { qkv });
            l.rope    = rw(b,
                           RAD_OP(b, "pixtral_rope",
                                  RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", hd),
                                             RAD_INT("n_head", heads), RAD_F64("theta", theta),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                           { qkv }, { qkv });
            l.attn    = rw(b,
                           RAD_OP(b, "attn_dense",
                                  RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", hd),
                                             RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                             RAD_INT("max_seqlen", max_seg),
                                             RAD_F64("scale", 1.0 / std::sqrt((double)hd)),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                           { qkv }, { att });
            l.output  = rw(b, gemm(P, width, width, l.out), { att }, { o });
            l.add1    = rw(b, add(), { x, o }, { x });
            l.gate    = rw(b, gemm(P, 2 * ff, width, l.gu), { h }, { gu });
            l.act     = rw(b,
                           RAD_OP(b, "silu",
                                  RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", ff),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                           { gu }, { gu });
            l.gate_mul = rw(b,
                            RAD_OP(b, "mul",
                                   RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", ff),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                            { gu }, { ffn });
            l.ffn     = rw(b, gemm(P, width, ff, l.down), { ffn }, { o });
            l.add2    = rw(b, add(), { x, o }, { x });
            if (!l.project || !l.rope || !l.attn || !l.output || !l.add1 ||
                !l.gate || !l.act || !l.gate_mul || !l.ffn || !l.add2)
                return RAD_E_INVAL;
        }

        if (use_pre_proj_norm) {
            RAD_ARCH_TRY(norm(post, nm.f("v.post.weight"),
                              nm.ckpt("pre_mm_projector_norm.weight"), grp_model(), eps, x, h));
        }
        merger  = weight(nm.f("v.merger.weight"),
                         nm.ckpt("patch_merger.merging_layer.weight"),
                         { width, mm * width }, grp_model());
        linear1 = weight(nm.f("v.linear1.weight"),
                         nm.ckpt("vision_language_adapter.w_in.weight"),
                         { embd, width }, grp_model());
        linear2 = weight(nm.f("v.linear2.weight"),
                         nm.ckpt("vision_language_adapter.w_out.weight"),
                         { embd, embd }, grp_model());
        if (!merger || !linear1 || !linear2) return RAD_E_INVAL;

        pack     = rw(b,
                      RAD_OP(b, "pixtral_merge",
                             RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                        RAD_INT("merge", merge), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                      { use_pre_proj_norm ? h : x }, { packed });
        merge_op = rw(b, gemm(R, width, mm * width, merger), { packed }, { merged });
        project1 = rw(b, gemm(R, embd, width, linear1), { merged }, { proj });
        gelu     = rw(b,
                      RAD_OP(b, gelu_tanh ? "gelu_tanh" : "gelu",
                             RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", embd),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                      { proj }, { proj });
        project2 = rw(b, gemm(R, embd, embd, linear2), { proj }, { out });
        if (!pack || !merge_op || !project1 || !gelu || !project2) return RAD_E_INVAL;

        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        auto bf16_only = [&](const char* name) -> int {
            RadEncoding enc{};
            const int rc = rad_weight_encoding(b, name, &enc, nullptr, nullptr);
            if (rc == RAD_E_NOTFOUND) return RAD_OK;
            if (rc < 0) return rc;
            return rad_enc_equal(&enc, &plain) ? RAD_OK : RAD_E_UNSUPPORTED;
        };
        for (const char* name : { "patch", "pre", "merger", "linear1", "linear2" })
            RAD_ARCH_TRY(bf16_only(nm.f("v.%s.weight", name)));
        if (use_pre_proj_norm) RAD_ARCH_TRY(bf16_only(nm.f("v.post.weight")));
        for (int64_t i = 0; i < depth; ++i)
            for (const char* name : { "n1", "n2", "qkv", "out", "gate_up", "down" })
                RAD_ARCH_TRY(bf16_only(nm.f("v.blk.%lld.%s.weight", (long long)i, name)));

        if (!ctx->shape_probe) {
            RadEncoderDecl e{};
            e.name        = "vision";
            e.modalities  = RAD_MM_IMAGE;
            e.patch_dim   = patch_dim;
            e.merge       = mm;
            e.max_patches = P;
            e.n_embd      = embd;
            e.out         = out;
            RAD_ARCH_TRY(rad_declare_encoder(b, &e));
        }
        on = true;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        const int64_t n = batch->enc_n_patch, s = batch->enc_n_seg, mm = merge * merge;
        if (!on || batch->enc != RAD_MM_IMAGE || n <= 0 || n > P || n % mm || s <= 0 ||
            s > n / mm || batch->enc_max_seg <= 0 || batch->enc_max_seg > P || !batch->enc_pixels ||
            !batch->enc_coord || !batch->enc_cu || !batch->enc_seg_h || !batch->enc_seg_w) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "nemochonk: invalid Pixtral vision encoder pass "
                          "(on=%d enc=%d n=%lld P=%lld s=%lld max_seg=%d)",
                          (int)on, batch->enc, (long long)n, (long long)P, (long long)s,
                          batch->enc_max_seg);
            rad_step_fail(c, msg);
            return;
        }
        int64_t total = 0;
        for (int64_t i = 0; i < s; ++i) {
            const int64_t hh = batch->enc_seg_h[i], ww = batch->enc_seg_w[i];
            if (hh <= 0 || ww <= 0 || hh % merge || ww % merge || hh > max_grid || ww > max_grid ||
                hh * ww > batch->enc_max_seg || hh * ww > n - total) {
                rad_step_fail(c, "nemochonk: Pixtral expects complete even raster grids");
                return;
            }
            total += hh * ww;
        }
        if (total != n) {
            rad_step_fail(c, "nemochonk: Pixtral grid sizes disagree with patch count");
            return;
        }
        const int64_t r = n / mm;
        const auto coord = praw2(batch->enc_coord, RAD_I32, 2, n);
        const auto cu    = praw(batch->enc_cu, RAD_I32, s + 1);
        auto norm = [&](const Norm& nrm, rad_buf from, rad_buf to) {
            RAD_ISSUE_N(c, nrm.rms, n, brows(from, n), brows(to, n));
            RAD_ISSUE_N(c, nrm.gain, n, brows(to, n), RAD_W(nrm.w), brows(to, n));
        };
        RAD_ISSUE_N(c, stem, n, praw2(batch->enc_pixels, RAD_BF16, n, patch_dim), RAD_W(patch),
                    brows(x, n));
        norm(pre, x, x);
        for (const auto& l : layers) {
            norm(l.n1, x, h);
            RAD_ISSUE_N(c, l.project, n, brows(h, n), RAD_W(l.qkv), brows(qkv, n));
            RAD_ISSUE_N(c, l.rope, n, brows(qkv, n), coord);
            RAD_ISSUE_N(c, l.attn, n, bcol(qkv, 0, width, n), bcol(qkv, width, width, n),
                        bcol(qkv, 2 * width, width, n), cu, brows(att, n));
            RAD_ISSUE_N(c, l.output, n, brows(att, n), RAD_W(l.out), brows(o, n));
            RAD_ISSUE_N(c, l.add1, n, brows(x, n), brows(o, n), brows(x, n));
            norm(l.n2, x, h);
            RAD_ISSUE_N(c, l.gate, n, brows(h, n), RAD_W(l.gu), brows(gu, n));
            RAD_ISSUE_N(c, l.act, n, bcol(gu, 0, ff, n), bcol(gu, 0, ff, n));
            RAD_ISSUE_N(c, l.gate_mul, n, bcol(gu, 0, ff, n), bcol(gu, ff, ff, n), brows(ffn, n));
            RAD_ISSUE_N(c, l.ffn, n, brows(ffn, n), RAD_W(l.down), brows(o, n));
            RAD_ISSUE_N(c, l.add2, n, brows(x, n), brows(o, n), brows(x, n));
        }
        if (use_pre_proj_norm) norm(post, x, h);
        RAD_ISSUE_N(c, pack, n, brows(use_pre_proj_norm ? h : x, n),
                    praw2(batch->enc_coord, RAD_I32, 4, n), brows(packed, r));
        RAD_ISSUE_N(c, merge_op, r, brows(packed, r), RAD_W(merger), brows(merged, r));
        RAD_ISSUE_N(c, project1, r, brows(merged, r), RAD_W(linear1), brows(proj, r));
        RAD_ISSUE_N(c, gelu, r, brows(proj, r), brows(proj, r));
        RAD_ISSUE_N(c, project2, r, brows(proj, r), RAD_W(linear2), brows(out, r));
    }
};

}  /* namespace nemochonk */
