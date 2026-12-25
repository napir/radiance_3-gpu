/* cohereasrv2_bf16 -- Cohere Transcribe 2: a macaron Conformer audio encoder over an eight-layer
 * transformer decoder that cross-attends over it, bf16 weights and bf16 activations, and the two
 * heads that turn a transcript into word times.
 *
 * An audio recogniser whose clip never enters the token stream: the encoder pass turns a clip into
 * rows (RadEncoderDecl, RAD_MM_AUDIO), the decoder reads them through a cross-attention at every
 * position (RadEncoderDecl::cross), and its own sequence is the decoder prompt and the transcript
 * alone. The encoder pass also runs the word-timestamp and word-boundary heads and leaves their
 * logits beside the rows (RadEncoderDecl::align_out / bound_out), because the transcript they time
 * is the decoder's and is generated after them; core/mm/align.cpp turns them into word times once
 * the speech route has the text. POST /v1/audio/transcriptions builds the prompt from
 * rad_arch_audio_format (below) and the word split from rad_arch_align_words. The reference is
 * transformers' modeling_cohere_asr_v2 (5.27) with its CohereAsrFeatureExtractor and
 * CohereAsrV2Processor, which core/mm reproduces (AudioFamily::CohereAsr) and aligns with
 * (core/mm/align.cpp).
 *
 * ============================== The shape, at 2B ==============================
 *
 *   feature extractor: a centred STFT of the clip, n_fft 512, a 400-point symmetric Hann window
 *     centred in it, hop 160, over the pre-emphasised and dithered waveform; the power spectrum
 *     through a Slaney mel bank of 128 bins, log(x + 2^-24), every bin standardised over the
 *     clip's real frames.
 *   encoder: log-mel [frames, 128] through a subsampler -- Conv2d 1 -> 256 of kernel 3, stride 2,
 *     padding 1 and silu, then twice a depthwise Conv2d 256 of kernel 3, stride 2 and padding 1
 *     and a pointwise Conv2d 256 -> 256, each followed by silu -- and the [256, 16] plane read
 *     channel-major into a 4096 -> 1280 linear with bias; 48 macaron conformer blocks, pre-RMSNorm
 *     (eps 2.44e-10) and without a per-block output norm: a feed-forward at HALF weight
 *     (1280 -> 3840 -> 1280, silu, biased), bidirectional self-attention over the clip (8 heads of
 *     160, per-head RMS q/k norms before a NeoX rope at theta 1e4, an unbiassed q/k/v and a
 *     biased output), a convolution module (pointwise 1280 -> 2560, a GLU, a depthwise Conv1d of
 *     kernel 9 with symmetric padding, a batch norm folded into an affine, silu, pointwise
 *     1280 -> 1280), and a second half-weight feed-forward.
 *   bridge: the encoder's final RMS norm, then 1280 -> 1024 with no bias -- the rows the decoder
 *     cross-attends over, and the encoder pass's output.
 *   alignment heads, both reading the encoder BEFORE its final norm: the word-timestamp head is a
 *     1x1 convolution 1280 -> 14965 over block 8's output, one row per encoder row (the alignment
 *     vocabulary plus the `▁` blank); the word-boundary head projects block 24's output
 *     1280 -> 256, adds a learned [8, 256] per-subframe embedding to every one of the row's eight
 *     spectrogram frames and the log-mel through a Conv1d 128 -> 256 of kernel 5, runs four
 *     residual blocks of {a masked GroupNorm over the whole clip, a dilated Conv1d of kernel 5 at
 *     dilations 1, 2, 4 and 8, gelu, a pointwise Conv1d} and a Conv1d 256 -> 2 classifier, one
 *     word-start and word-end logit pair per spectrogram frame.
 *   decoder: 8 layers, hidden 1024, 8 heads of 128 over 4 KV heads (GQA 2) for self-attention and
 *     8 of 128 for the cross-attention, per-head RMS q/k norms on both, rope at theta 1e4 on the
 *     self-attention only, SwiGLU 3072, no bias anywhere, vocab 16384 with the head tied to the
 *     embedding, and the decoder start token `▁` (13764) first in every prompt.
 *
 * ============================== What is easy to get wrong ==============================
 *
 * The clip is not in the token stream. The decoder's sequence is the prompt and the transcript, and
 * its cross-attention reads the whole clip's rows at every position, decode included -- so the core
 * stages each sequence's item rows whole on every step and bounds them per sequence
 * (RadBatch::mm_cu), and no placeholder token stands for them. That is also why the transcription
 * template has no {audio} slot and the audio format states no markers.
 *
 * The subsampler's convolutions run over [time, frequency] with the channel innermost, which is
 * what the checkpoint's [cout, cin, frames, mel] is: `conv2d` reads it as it stands. The
 * 4096 -> 1280 linear takes its input channel-major (c * 16 + f) where the last convolution writes
 * frequency-major (f * 256 + c); `conv2d_unfold` over the frequency axis with a 1 x 16 kernel is
 * exactly the flatten, its columns being (channel, tap) in the checkpoint's own order.
 *
 * A clip is staged as a whole number of rows, so its last row can cover frames the clip does not
 * have. The reference masks them out of the convolutions -- `2^k t < valid` is the mask plane the
 * core stages (RadBatch::enc_coord plane 1) read at `valid_stride` 2^k -- and the subsampler does
 * the same. What it does NOT mask is the conformer's own convolution module: its `conv_mask` is the
 * subsampled attention mask, whose length the encoder sets to the row count, so no row of a staged
 * clip is ever masked there and a frame past the clip's real count contributes a real state.
 *
 * One further leak, measured and immaterial: `conv2d` masks each convolution's INPUT rows while the
 * reference zeroes each Conv2d's OUTPUT rows past the stage length. Every stage's leak is erased by
 * the next stage's input mask, so only the last pointwise conv `c6` differs -- there the row at
 * `real / 8` reaches the 4096 -> 1280 linear as `silu(bias)` instead of 0. On a clip whose real
 * frame count is a whole number of rows, that row's correlation with the reference is 0.851 in
 * `hidden_states[0]` and 0.992 by layer 1, and the encoder's output is unchanged at 1.0000.
 *
 * The conformer's two feed-forwards join the residual at half weight, its attention and its
 * convolution module at full weight, and its batch norm is folded into the affine it is at convert
 * time (RAD_MAP_BN): (x - mean) / std * gain + bias is (x - mean') / std' with mean' and std'
 * computed from the running statistics, so `chan_stats` serves it and the module is a depthwise
 * convolution, one per-channel statistic pass and a silu.
 *
 * The boundary head's GroupNorm normalises over the whole clip -- every channel and every frame,
 * the padding frames out of the statistics -- not per row, so it is `seg_groupnorm` rather than
 * `group_norm`. Its input is the row's eight subframes, which is why `bound_out` has one row per
 * input frame and `align_out` one per output row.
 *
 * The decoder's positions are the tokens' indices: the audio has none, and the cross-attention has
 * no rotary of its own.
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace cohereasrv2_bf16 {

using namespace rad::arch;

/* The encoder's subsampling factor: three convolutions of stride 2, so eight mel frames an encoder
 * row and a clip staged as a whole number of rows. */
constexpr int64_t kMerge = 8;

/* The conformer's batch norm's eps: nn.BatchNorm1d's default, which the checkpoint states none of
 * and the folded affine has to be computed with. */
constexpr double kbnEps = 1e-5;


/* ============================== THE ENCODER ============================== */
struct Encoder {
    /* One macaron conformer block: a feed-forward, bidirectional self-attention, a convolution
     * module and a second feed-forward, every one of them pre-RMSNorm and added to the residual
     * itself. The two feed-forwards share their shape and differ in their join's weight. */
    struct Layer {
        rad_weight n_ff1 = 0, n_sa = 0, n_cv = 0, n_ff2 = 0;
        rad_weight qkv_w = 0, o_w = 0, o_b = 0, q_n = 0, k_n = 0;
        rad_weight f1_gu = 0, f1_gb = 0, f1_dn = 0, f1_db = 0;
        rad_weight f2_gu = 0, f2_gb = 0, f2_dn = 0, f2_db = 0;
        rad_weight p1_w = 0, p1_b = 0, dw_w = 0, dw_b = 0, bn_m = 0, bn_v = 0, p2_w = 0, p2_b = 0;
        rad_op op_nff1 = 0, op_f1gu = 0, op_f1act = 0, op_f1dn = 0, op_f1add = 0;
        rad_op op_nsa = 0, op_qkv = 0, op_qkr = 0, op_attn = 0, op_o = 0, op_saadd = 0;
        rad_op op_ncv = 0, op_p1 = 0, op_glu = 0, op_dw = 0, op_bn = 0, op_cvact = 0, op_p2 = 0;
        rad_op op_cvadd = 0;
        rad_op op_nff2 = 0, op_f2gu = 0, op_f2act = 0, op_f2dn = 0, op_f2add = 0;
    };
    /* One of the boundary head's four residual blocks: a masked GroupNorm, a dilated convolution,
     * an activation, a pointwise convolution and the residual. */
    struct Bound {
        rad_weight nw = 0, nb = 0, cw = 0, cb = 0, pw = 0, pb = 0;
        rad_op op_norm = 0, op_conv = 0, op_act = 0, op_pw = 0, op_add = 0;
        int64_t dil = 1;
    };

    bool on = false;
    int64_t P = 0, R = 0, H = 0, heads = 0, hd = 0, ffn = 0, C = 0, nmel = 0, f16 = 0, cv = 0;
    int64_t align_v = 0, bh = 0, n_embd = 0, depth = 0;
    int64_t ts_layer = 0, bd_layer = 0, kbd = 0;
    double eps = 2.44140625e-10, theta = 1e4, res_scale = 0.5, gn_eps = 1e-5;
    /* The subsampler. */
    rad_weight w_c0 = 0, b_c0 = 0, w_c2 = 0, b_c2 = 0, w_c3 = 0, b_c3 = 0;
    rad_weight w_c5 = 0, b_c5 = 0, w_c6 = 0, b_c6 = 0, w_out = 0, b_out = 0;
    rad_op op_c0 = 0, op_s0 = 0, op_c2 = 0, op_c3 = 0, op_s2 = 0, op_c5 = 0, op_c6 = 0, op_s4 = 0;
    rad_op op_uo = 0, op_lin = 0;
    /* The alignment heads and the bridge. */
    rad_weight ctc_w = 0, ctc_b = 0, ep_w = 0, ep_b = 0, sub_w = 0, mel_w = 0, mel_b = 0;
    rad_weight cls_w = 0, cls_b = 0, fin_w = 0, bridge_w = 0;
    rad_op op_ctc = 0, op_ep = 0, op_sub = 0, op_mel = 0, op_cls = 0;
    rad_op op_fin = 0, op_bridge = 0;
    std::vector<Bound> BD;
    /* The rotary positions: 0 .. R-1 over the pass's rows, which is what the reference's encoder
     * uses (torch.arange over the whole pass, every clip in it sharing one ramp). */
    rad_buf b_pos = 0;
    rad_op op_pos = 0;
    rad_buf b_s0 = 0, b_s1 = 0, b_s2 = 0, b_s3 = 0, b_s4 = 0, b_uo = 0;
    rad_buf b_x = 0, b_h = 0, b_qkv = 0, b_att = 0, b_gu = 0, b_f = 0, b_g = 0, b_u = 0;
    /* The depthwise convolution's own destination, and the channel norm's after it. The convolution
     * reads and writes cannot share a buffer -- a nine-tap window over a buffer it is filling reads
     * neighbours other lanes have already overwritten -- and the norm cannot read the convolution's
     * output from the buffer the convolution's INPUT lived in either, or the norm normalises the
     * GLU's output and the convolution's result is never read at all. Three buffers, one per live
     * plane, is what the chain needs: b_u (the GLU's output), b_dw (the convolution's), b_bn (the
     * normed one the activation reads). */
    rad_buf b_dw = 0, b_bn = 0, b_bd3 = 0;
    /* The second pointwise projection's own destination. It reads the activation its input is:
     * a GEMM computes and STORES output tiles while later tiles still read the original
     * activation, so writing the projection over its own input asks the kernel to read a value it
     * has already overwritten. The reference and the AVX kernel happen to agree at this width,
     * which is exactly how a plugin bug stays invisible -- the buffer is declared so the graph
     * says what it means. */
    rad_buf b_p2 = 0;
    rad_buf b_proj = 0, b_sub = 0, b_bd = 0, b_bd2 = 0, b_bound = 0, b_align = 0, b_rows = 0;
    std::vector<Layer> L;

    /* Every op this pass issues, checked at the end of declare. An op that did not resolve is
     * RAD_NULL_HANDLE and the runtime fatals on it at the first issue, naming neither the op nor
     * where it was issued -- so the whole table is checked here, once, instead of one missing op
     * per server run. */
    void check_ops() const {
        int bad = 0;
        auto ck = [&](const char* what, rad_op h) {
            if (!h) { ++bad; fprintf(stderr, "cohereasrv2: encoder op '%s' is null\n", what); }
        };
        ck("subsample c0", op_c0); ck("silu s0", op_s0); ck("subsample c2", op_c2);
        ck("subsample c3", op_c3); ck("silu s2", op_s2); ck("subsample c5", op_c5);
        ck("subsample c6", op_c6); ck("silu s4", op_s4); ck("unfold uo", op_uo);
        ck("linear lin", op_lin); ck("ctc", op_ctc); ck("enc_proj ep", op_ep);
        ck("boundary sub", op_sub); ck("boundary mel", op_mel); ck("boundary cls", op_cls);
        ck("boundary final norm", op_fin); ck("bridge", op_bridge); ck("positions", op_pos);
        for (size_t i = 0; i < BD.size(); ++i) {
            const char* w[] = { "norm", "conv", "act", "pw", "add" };
            rad_op h[] = { BD[i].op_norm, BD[i].op_conv, BD[i].op_act, BD[i].op_pw,
                           BD[i].op_add };
            for (int k = 0; k < 5; ++k)
                if (!h[k]) { ++bad; fprintf(stderr, "cohereasrv2: boundary block %zu op '%s' "
                                                   "is null\n", i, w[k]); }
        }
        for (size_t i = 0; i < L.size(); ++i) {
            const Layer& l = L[i];
            struct { const char* n; rad_op h; } o[] = {
                { "nff1", l.op_nff1 }, { "f1gu", l.op_f1gu }, { "f1act", l.op_f1act },
                { "f1dn", l.op_f1dn }, { "f1add", l.op_f1add },
                { "nsa", l.op_nsa }, { "qkv", l.op_qkv }, { "qkr", l.op_qkr },
                { "attn", l.op_attn }, { "o", l.op_o }, { "saadd", l.op_saadd },
                { "ncv", l.op_ncv }, { "p1", l.op_p1 }, { "glu", l.op_glu },
                { "dw", l.op_dw }, { "bn", l.op_bn }, { "cvact", l.op_cvact },
                { "p2", l.op_p2 }, { "cvadd", l.op_cvadd },
                { "nff2", l.op_nff2 }, { "f2gu", l.op_f2gu }, { "f2act", l.op_f2act },
                { "f2dn", l.op_f2dn }, { "f2add", l.op_f2add },
            };
            for (const auto& e : o)
                if (!e.h) { ++bad; fprintf(stderr, "cohereasrv2: encoder layer %zu op '%s' "
                                                   "is null\n", i, e.n); }
        }
        if (bad) fprintf(stderr, "cohereasrv2: %d null op(s) in the encoder pass\n", bad);
    }

    static bool present(const RadModelMeta* m) {
        const char* t = rad_meta_gets(m, "encoder_config.model_type", "");
        return t && !std::strcmp(t, "cohere_asr_v2_encoder");
    }
    /* The longest clip one encoder pass carries, in feature frames: the extractor's own clip cap
     * at its hop, rounded up to whole rows. */
    static int64_t frames_for(const RadModelMeta* m) {
        const int64_t rate = rad_meta_geti(m, "processor.feature_extractor.sampling_rate", 16000);
        const int64_t hop  = rad_meta_geti(m, "processor.feature_extractor.hop_length", 160);
        const double clip_s = rad_meta_getf(m, "processor.feature_extractor.max_audio_clip_s", 35.0);
        if (rate <= 0 || hop <= 0 || clip_s <= 0.0) return 0;
        const int64_t frames = (int64_t)(clip_s * (double)rate) / hop;
        return (frames + kMerge - 1) / kMerge * kMerge;
    }

    int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                int64_t model_embd, int first_group) {
        on = false;
        if (!present(m) || ctx->max_audio_frames <= 0) return RAD_OK;
        auto gi = [&](const char* k, int64_t d) {
            char key[128];
            std::snprintf(key, sizeof key, "encoder_config.%s", k);
            return rad_meta_geti(m, key, d);
        };
        auto gf = [&](const char* k, double d) {
            char key[128];
            std::snprintf(key, sizeof key, "encoder_config.%s", k);
            return rad_meta_getf(m, key, d);
        };
        H        = gi("hidden_size", 0);
        heads    = gi("num_attention_heads", 0);
        ffn      = gi("intermediate_size", 0);
        C        = gi("subsampling_conv_channels", 0);
        nmel     = gi("num_mel_bins", 0);
        cv       = gi("conv_kernel_size", 0);
        depth    = gi("num_hidden_layers", 0);
        const int64_t ksub  = gi("subsampling_conv_kernel_size", 3);
        const int64_t stride = gi("subsampling_conv_stride", 2);
        const int64_t sub_f = gi("subsampling_factor", kMerge);
        eps         = gf("rms_norm_eps", 2.44140625e-10);
        theta       = gf("rope_parameters.rope_theta", 1e4);
        res_scale   = gf("feed_forward_residual_scale", 0.5);
        align_v     = rad_meta_geti(m, "alignment_head_config.vocab_size", 0);
        ts_layer    = rad_meta_geti(m, "alignment_head_config.word_timestamp_layer", -1);
        bd_layer    = rad_meta_geti(m, "alignment_head_config.word_boundary_layer", -1);
        bh          = rad_meta_geti(m, "alignment_head_config.hidden_size", 0);
        kbd         = rad_meta_geti(m, "alignment_head_config.kernel_size", 5);
        hd = heads > 0 ? H / heads : 0;
        f16 = nmel / (stride * stride * stride);
        /* The dilations of the boundary head's blocks, which name how many of them there are. */
        std::vector<int64_t> dils;
        for (const char* t = rad_meta_gets(m, "alignment_head_config.word_boundary_dilations", "");
             t && *t;) {
            char* end = nullptr;
            const long long d = std::strtoll(t, &end, 10);
            if (end == t) break;
            dils.push_back(d);
            t = end;
        }
        /* What this encoder does not carry is refused by name: another activation, a biasless
         * convolution module, a subsampler of another shape, or heads that do not divide. */
        const char* eact = rad_meta_gets(m, "encoder_config.hidden_act", "");
        const char* sact = rad_meta_gets(m, "encoder_config.subsampling_act", "");
        if (H <= 0 || heads <= 0 || hd * heads != H || ffn <= 0 || C <= 0 || nmel <= 0 || cv <= 0 ||
            depth <= 0 || ksub != 3 || stride != 2 || sub_f != kMerge || f16 * C != 4096 ||
            align_v <= 0 || bh <= 0 || kbd != 5 || ts_layer < 0 || bd_layer < 0 ||
            ts_layer >= depth || bd_layer >= depth || dils.empty() ||
            std::strcmp(eact ? eact : "", "silu") || std::strcmp(sact ? sact : "", "silu") ||
            gi("attention_bias", 0) != 0 || !gi("attention_output_bias", 0) ||
            !gi("mlp_bias", 0) || !gi("convolution_bias", 0) || !gi("qk_norm", 0)) {
            fprintf(stderr, "radiance: cohereasrv2: the container's encoder_config is not the "
                            "conformer this plugin serves (hidden %lld, heads %lld, ffn %lld, "
                            "channels %lld, mel %lld, conv %lld, layers %lld, subsampling %lld "
                            "%lld x %lld, alignment %lld over blocks %lld and %lld at kernel %lld "
                            "with %zu dilations, act %s/%s)\n",
                    (long long)H, (long long)heads, (long long)ffn, (long long)C, (long long)nmel,
                    (long long)cv, (long long)depth, (long long)sub_f, (long long)ksub,
                    (long long)stride, (long long)align_v, (long long)ts_layer,
                    (long long)bd_layer, (long long)kbd, dils.size(), eact ? eact : "",
                    sact ? sact : "");
            return RAD_E_UNSUPPORTED;
        }
        n_embd = model_embd;
        P = ctx->max_audio_frames;
        if (P % kMerge) return RAD_E_SHAPE;
        R = P / kMerge;
        const int AC = RAD_ACCESS_PER_REQUEST, N = RAD_SHARD_NONE;
        const char* E = "encoder";
        const char* A = "aux_ctc";

        auto w = [&](const char* dn, const char* src, std::initializer_list<int64_t> shp,
                     RadWeightGroup g) -> rad_weight {
            if (map_copy(b, dn, src) < 0) return 0;
            return decl_w(b, dn, RAD_BF16, shp, AC, N, g);
        };
        auto wcat = [&](const char* dn, std::initializer_list<const char*> src,
                        std::initializer_list<int64_t> shp, RadWeightGroup g) -> rad_weight {
            if (map_concat(b, dn, src, 0) < 0) return 0;
            return decl_w(b, dn, RAD_BF16, shp, AC, N, g);
        };
        /* A batch norm folded into the affine it is in evaluation mode: (x - mean) / std * gain +
         * bias is (x - mean') / std' with std' = std / gain and mean' = mean - bias * std / gain,
         * so `chan_stats` serves it with var 0 -- the folded second half is already a standard
         * deviation -- and no eps. `which` picks the half (RAD_MAP_BN). */
        auto wbn = [&](const char* dn, const char* mean, const char* var, const char* gain,
                       const char* bias, int which) -> rad_weight {
            RadNameMap mp = map_base(dn, RAD_MAP_BN);
            mp.n_src  = 4;
            mp.src[0] = mean;
            mp.src[1] = var;
            mp.src[2] = gain;
            mp.src[3] = bias;
            mp.concat_dim = which;
            mp.bn_eps     = kbnEps;          /* nn.BatchNorm1d's, which the checkpoint states none */
            if (rad_decl_name_map(b, &mp) < 0) return 0;
            return decl_w(b, dn, RAD_BF16, { H }, AC, N, grp_model());
        };

        /* ---- the subsampler: the [time, frequency] convolutions with the channel innermost, as
         * the checkpoint stores them, and the 4096 -> 1280 linear as the flatten it is. */
        w_c0 = w(nm.f("a.c0.w"), nm.ckpt("%s.pre_encode.conv.0.weight", E), {C, 1, ksub, ksub}, grp_model());
        b_c0 = w(nm.f("a.c0.b"), nm.ckpt("%s.pre_encode.conv.0.bias", E),   {C}, grp_model());
        w_c2 = w(nm.f("a.c2.w"), nm.ckpt("%s.pre_encode.conv.2.weight", E), {C, 1, ksub, ksub}, grp_model());
        b_c2 = w(nm.f("a.c2.b"), nm.ckpt("%s.pre_encode.conv.2.bias", E),   {C}, grp_model());
        w_c3 = w(nm.f("a.c3.w"), nm.ckpt("%s.pre_encode.conv.3.weight", E), {C, C, 1, 1}, grp_model());
        b_c3 = w(nm.f("a.c3.b"), nm.ckpt("%s.pre_encode.conv.3.bias", E),   {C}, grp_model());
        w_c5 = w(nm.f("a.c5.w"), nm.ckpt("%s.pre_encode.conv.5.weight", E), {C, 1, ksub, ksub}, grp_model());
        b_c5 = w(nm.f("a.c5.b"), nm.ckpt("%s.pre_encode.conv.5.bias", E),   {C}, grp_model());
        w_c6 = w(nm.f("a.c6.w"), nm.ckpt("%s.pre_encode.conv.6.weight", E), {C, C, 1, 1}, grp_model());
        b_c6 = w(nm.f("a.c6.b"), nm.ckpt("%s.pre_encode.conv.6.bias", E),   {C}, grp_model());
        w_out = w(nm.f("a.out.w"), nm.ckpt("%s.pre_encode.out.weight", E),  {H, f16 * C}, grp_model());
        b_out = w(nm.f("a.out.b"), nm.ckpt("%s.pre_encode.out.bias", E),    {H}, grp_model());

        L.assign((size_t)depth, Layer{});
        for (int64_t i = 0; i < depth; ++i) {
            Layer& l = L[(size_t)i];
            const RadWeightGroup g = grp_layer(first_group + (int)i);
            const int li = (int)i;
            char p[96], q[160];
            std::snprintf(p, sizeof p, "%s.layers.%d", E, li);
            l.n_ff1 = w(nm.f("a.blk.%d.nff1", li), nm.ckpt("%s.norm_feed_forward1.weight", p), {H}, g);
            l.n_sa  = w(nm.f("a.blk.%d.nsa", li),  nm.ckpt("%s.norm_self_att.weight", p),      {H}, g);
            l.n_cv  = w(nm.f("a.blk.%d.ncv", li),  nm.ckpt("%s.norm_conv.weight", p),          {H}, g);
            l.n_ff2 = w(nm.f("a.blk.%d.nff2", li), nm.ckpt("%s.norm_feed_forward2.weight", p), {H}, g);
            std::snprintf(q, sizeof q, "%s.self_attn", p);
            /* q, k and v are unbiassed and fused into one projection, in that order: `rope` and
             * `qk_norm_rope` read the q heads first, then the k heads, and leave the rest. */
            l.qkv_w = wcat(nm.f("a.blk.%d.qkv.w", li),
                           { nm.ckpt("%s.linear_q.weight", q), nm.ckpt("%s.linear_k.weight", q),
                             nm.ckpt("%s.linear_v.weight", q) }, {3 * H, H}, g);
            l.q_n = w(nm.f("a.blk.%d.qn", li), nm.ckpt("%s.q_norm.weight", q), {hd}, g);
            l.k_n = w(nm.f("a.blk.%d.kn", li), nm.ckpt("%s.k_norm.weight", q), {hd}, g);
            l.o_w = w(nm.f("a.blk.%d.o.w", li), nm.ckpt("%s.linear_out.weight", q), {H, H}, g);
            l.o_b = w(nm.f("a.blk.%d.o.b", li), nm.ckpt("%s.linear_out.bias", q),   {H}, g);
            for (int f = 0; f < 2; ++f) {
                const char* fn = f ? "feed_forward2" : "feed_forward1";
                std::snprintf(q, sizeof q, "%s.%s", p, fn);
                rad_weight* gu = f ? &l.f2_gu : &l.f1_gu;
                rad_weight* gb = f ? &l.f2_gb : &l.f1_gb;
                rad_weight* dn = f ? &l.f2_dn : &l.f1_dn;
                rad_weight* db = f ? &l.f2_db : &l.f1_db;
                /* The gate first, as silu_mul reads a fused row. */
                *gu = wcat(nm.f("a.blk.%d.f%dgu", li, f),
                           { nm.ckpt("%s.gate_proj.weight", q), nm.ckpt("%s.up_proj.weight", q) },
                           {2 * ffn, H}, g);
                *gb = wcat(nm.f("a.blk.%d.f%dgb", li, f),
                           { nm.ckpt("%s.gate_proj.bias", q), nm.ckpt("%s.up_proj.bias", q) },
                           {2 * ffn}, g);
                *dn = w(nm.f("a.blk.%d.f%dn", li, f), nm.ckpt("%s.down_proj.weight", q), {H, ffn}, g);
                *db = w(nm.f("a.blk.%d.f%db", li, f), nm.ckpt("%s.down_proj.bias", q),   {H}, g);
            }
            std::snprintf(q, sizeof q, "%s.conv", p);
            l.p1_w = w(nm.f("a.blk.%d.p1.w", li), nm.ckpt("%s.pointwise_conv1.weight", q), {2 * H, H}, g);
            l.p1_b = w(nm.f("a.blk.%d.p1.b", li), nm.ckpt("%s.pointwise_conv1.bias", q),   {2 * H}, g);
            l.dw_w = w(nm.f("a.blk.%d.dw.w", li), nm.ckpt("%s.depthwise_conv.weight", q),  {H, 1, cv}, g);
            /* The bias is a tensor of its own, so the weight lookup this replaced read as a guard
             * on it. It guards nothing: `convolution_bias` is true for this model, and a name the
             * checkpoint lacks fails inside `w()` like every other weight here. */
            l.dw_b = w(nm.f("a.blk.%d.dw.b", li), nm.ckpt("%s.depthwise_conv.bias", q), {H}, g);
            std::snprintf(q, sizeof q, "%s.conv.batch_norm", p);
            l.bn_m = wbn(nm.f("a.blk.%d.bnm", li), nm.ckpt("%s.running_mean", q),
                         nm.ckpt("%s.running_var", q), nm.ckpt("%s.weight", q),
                         nm.ckpt("%s.bias", q), 0);
            l.bn_v = wbn(nm.f("a.blk.%d.bnv", li), nm.ckpt("%s.running_mean", q),
                         nm.ckpt("%s.running_var", q), nm.ckpt("%s.weight", q),
                         nm.ckpt("%s.bias", q), 1);
            /* The second pointwise convolution is the conv module's, not the batch norm's: `q` is
             * the batch norm's prefix here, and reusing it asks for a tensor that does not exist. */
            l.p2_w = w(nm.f("a.blk.%d.p2.w", li), nm.ckpt("%s.conv.pointwise_conv2.weight", p), {H, H}, g);
            l.p2_b = w(nm.f("a.blk.%d.p2.b", li), nm.ckpt("%s.conv.pointwise_conv2.bias", p),   {H}, g);
            if (!l.n_ff1 || !l.n_sa || !l.n_cv || !l.n_ff2 || !l.qkv_w || !l.q_n || !l.k_n ||
                !l.o_w || !l.o_b || !l.f1_gu || !l.f1_gb || !l.f1_dn || !l.f1_db ||
                !l.f2_gu || !l.f2_gb || !l.f2_dn || !l.f2_db || !l.p1_w || !l.p1_b || !l.dw_w ||
                !l.dw_b || !l.bn_m || !l.bn_v || !l.p2_w || !l.p2_b)
                return RAD_E_INVAL;
        }

        /* ---- the alignment heads and the bridge. */
        BD.assign(dils.size(), Bound{});
        {
            char p[96], s[192];
            std::snprintf(p, sizeof p, "%s.heads.%lld", A, (long long)ts_layer);
            ctc_w = w(nm.f("h.ctc.w"), nm.ckpt("%s.net.1.weight", p), {align_v, H, 1}, grp_model());
            ctc_b = w(nm.f("h.ctc.b"), nm.ckpt("%s.net.1.bias", p),   {align_v}, grp_model());
            const char* B = "aux_ctc.boundary_head";
            ep_w  = w(nm.f("h.ep.w"),  nm.ckpt("%s.enc_proj.weight", B), {bh, H}, grp_model());
            ep_b  = w(nm.f("h.ep.b"),  nm.ckpt("%s.enc_proj.bias", B),   {bh}, grp_model());
            sub_w = w(nm.f("h.sub"),   nm.ckpt("%s.sub", B),             {kMerge, bh}, grp_model());
            mel_w = w(nm.f("h.mel.w"), nm.ckpt("%s.mel_proj.weight", B), {bh, nmel, kbd}, grp_model());
            mel_b = w(nm.f("h.mel.b"), nm.ckpt("%s.mel_proj.bias", B),   {bh}, grp_model());
            for (size_t i = 0; i < BD.size(); ++i) {
                Bound& bd = BD[i];
                bd.dil = dils[i];
                std::snprintf(s, sizeof s, "%s.blocks.%zu.norm.weight", B, i);
                bd.nw = w(nm.f("h.b%zu.nw", i), nm.ckpt("%s", s), {bh}, grp_model());
                std::snprintf(s, sizeof s, "%s.blocks.%zu.norm.bias", B, i);
                bd.nb = w(nm.f("h.b%zu.nb", i), nm.ckpt("%s", s), {bh}, grp_model());
                std::snprintf(s, sizeof s, "%s.blocks.%zu.conv.weight", B, i);
                bd.cw = w(nm.f("h.b%zu.cw", i), nm.ckpt("%s", s), {bh, bh, kbd}, grp_model());
                std::snprintf(s, sizeof s, "%s.blocks.%zu.conv.bias", B, i);
                bd.cb = w(nm.f("h.b%zu.cb", i), nm.ckpt("%s", s), {bh}, grp_model());
                std::snprintf(s, sizeof s, "%s.blocks.%zu.pw.weight", B, i);
                bd.pw = w(nm.f("h.b%zu.pw", i), nm.ckpt("%s", s), {bh, bh, 1}, grp_model());
                std::snprintf(s, sizeof s, "%s.blocks.%zu.pw.bias", B, i);
                bd.pb = w(nm.f("h.b%zu.pb", i), nm.ckpt("%s", s), {bh}, grp_model());
                if (!bd.nw || !bd.nb || !bd.cw || !bd.cb || !bd.pw || !bd.pb) return RAD_E_INVAL;
            }
            cls_w = w(nm.f("h.cls.w"), nm.ckpt("%s.out.weight", B), {2, bh, 1}, grp_model());
            cls_b = w(nm.f("h.cls.b"), nm.ckpt("%s.out.bias", B),   {2}, grp_model());
            fin_w    = w(nm.f("d.fin"),    nm.ckpt("encoder.final_norm.weight"), {H}, grp_model());
            bridge_w = w(nm.f("d.bridge"),
                         nm.ckpt("transf_decoder._decoder.encoder_bridge.weight"),
                         {n_embd, H}, grp_model());
            if (!ctc_w || !ctc_b || !ep_w || !ep_b || !sub_w || !mel_w || !mel_b || !cls_w ||
                !cls_b || !fin_w || !bridge_w)
                return RAD_E_INVAL;
        }

        /* ---- activations. The subsampler's planes at their own widths, (time, frequency,
         * channel) with the channel innermost; the blocks' at R rows; the alignment heads' at the
         * pass's frames. */
        b_s0    = decl_b(b, nm.f("a.s0"),  RAD_BF16, {P / 2, (nmel / 2) * C});
        b_s1    = decl_b(b, nm.f("a.s1"),  RAD_BF16, {P / 4, (nmel / 4) * C});
        b_s2    = decl_b(b, nm.f("a.s2"),  RAD_BF16, {P / 4, (nmel / 4) * C});
        b_s3    = decl_b(b, nm.f("a.s3"),  RAD_BF16, {P / 8, f16 * C});
        b_s4    = decl_b(b, nm.f("a.s4"),  RAD_BF16, {P / 8, f16 * C});
        b_uo    = decl_b(b, nm.f("a.uo"),  RAD_BF16, {R, f16 * C});
        b_x     = decl_b(b, nm.f("a.x"),   RAD_BF16, {R, H});
        b_h     = decl_b(b, nm.f("a.h"),   RAD_BF16, {R, H});
        b_qkv   = decl_b(b, nm.f("a.qkv"), RAD_BF16, {R, 3 * H});
        b_att   = decl_b(b, nm.f("a.att"), RAD_BF16, {R, H});
        b_gu    = decl_b(b, nm.f("a.gu"),  RAD_BF16, {R, 2 * ffn});
        b_f     = decl_b(b, nm.f("a.f"),   RAD_BF16, {R, ffn});
        b_g     = decl_b(b, nm.f("a.g"),   RAD_BF16, {R, 2 * H});
        b_u     = decl_b(b, nm.f("a.u"),   RAD_BF16, {R, H});
        b_dw    = decl_b(b, nm.f("a.dw"),  RAD_BF16, {R, H});
        b_bn    = decl_b(b, nm.f("a.bn"),  RAD_BF16, {R, H});
        b_p2    = decl_b(b, nm.f("a.p2"),  RAD_BF16, {R, H});
        b_bd3   = decl_b(b, nm.f("a.bd3"), RAD_BF16, {P, bh});
        b_proj  = decl_b(b, nm.f("h.proj"),  RAD_BF16, {R, bh});
        b_sub   = decl_b(b, nm.f("h.subex"), RAD_BF16, {P, bh});
        b_bd    = decl_b(b, nm.f("h.bd"),    RAD_BF16, {P, bh});
        b_bd2   = decl_b(b, nm.f("h.bd2"),   RAD_BF16, {P, bh});
        b_bound = decl_b(b, nm.f("h.bound"), RAD_BF16, {P, 2});
        b_align = decl_b(b, nm.f("h.align"), RAD_BF16, {R, align_v});
        b_rows  = decl_b(b, nm.f("a.rows"),  RAD_BF16, {R, n_embd});
        b_pos   = decl_b(b, nm.f("a.pos"),   RAD_I32,  {R});

        /* A null bias is not gemm_nt_bias with no bias: the operand is still a weight, and handle 0
         * is one the builder never handed out. The encoder's attention carries no bias of its own
         * (attention_bias false), so this picks the bias-less gemm where there is none. */
        auto gemm = [&](int64_t rows, int64_t Nn, int64_t K, rad_weight wt, rad_weight bias) {
            if (!bias)
                return RAD_OP(b, "gemm_nt",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", Nn),
                                         RAD_INT("K", K), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(wt));
            return RAD_OP(b, "gemm_nt_bias",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", Nn), RAD_INT("K", K),
                                     RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                          RAD_WEIGHTS(wt, bias));
        };
        auto rms = [&](int64_t rows, int64_t n, rad_weight gain) {
            return RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                                     RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(gain));
        };
        auto unary = [&](const char* op, int64_t rows, int64_t n) {
            return RAD_OP(b, op, RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                            RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS);
        };
        auto add = [&](int64_t rows, int64_t n) { return unary("add", rows, n); };
        /* A 2-D convolution over [time, frequency] with the channel innermost, `groups` of them
         * depthwise, the clip's mask plane read at this stage's stride, and the segment bounds in
         * frames at cu_div. */
        auto conv2 = [&](int64_t rows, int64_t width, int64_t ci, int64_t co, int64_t groups,
                         int64_t k, int64_t st, int64_t cdiv, int64_t vstride, rad_weight wt,
                         rad_weight bias) {
            return RAD_OP(b, "conv2d",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("width", width),
                                     RAD_INT("cin", ci), RAD_INT("cout", co), RAD_INT("kh", k),
                                     RAD_INT("kw", k), RAD_INT("stride", st),
                                     RAD_INT("pad", (k - 1) / 2), RAD_INT("groups", groups),
                                     RAD_INT("cu_div", cdiv), RAD_INT("valid_stride", vstride),
                                     RAD_STR("dtype", "bf16"), RAD_INT("t_last", 0),
                                     RAD_STR("act", "none")),
                          RAD_WEIGHTS(wt, bias));
        };
        /* A 1-D convolution over the pass's rows, `dil` the dilation and `cu_div` the frames an
         * encoder row covers, so the segment bounds reach it in frames. */
        auto conv1 = [&](int64_t rows, int64_t ci, int64_t co, int64_t k, int64_t dil,
                         int64_t cdiv, rad_weight wt, rad_weight bias) {
            /* `pad` is PyTorch's zero padding, which the kernel reads only with a stride: a 1-wide
             * kernel over a dense x needs no pad at all, and stating one with stride 1 is the
             * geometry it refuses. */
            const int64_t pd = dil * (k / 2);
            return RAD_OP(b, "conv1d",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("cin", ci),
                                     RAD_INT("cout", co), RAD_INT("k", k), RAD_INT("dil", dil),
                                     RAD_INT("pad", pd > 0 ? pd : -1),
                                     RAD_INT("cu_div", cdiv), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(wt, bias));
        };

        /* The rope's positions, declared FIRST because step() issues them first. Liveness is the
         * declaration order: declared after the layers (as it was), `a.pos` looked live only from
         * layer 0's `qk_norm_rope` onward, so the arena gave its bytes to the subsampler's planes,
         * which step() writes AFTER op_pos. On a clip long enough for those planes to reach the
         * shared offset (the 322-row one; the 126-row one stops short) every layer's rope ran at
         * positions read out of a convolution's activations -- q and k turned by the wrong angle,
         * norms exact, v untouched. */
        op_pos    = rw(b, RAD_OP(b, "iota",
                                 RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("start", 0),
                                            RAD_INT("step", 1)),
                                 RAD_NOWEIGHTS),
                       {}, {b_pos});

        op_c0 = rw(b, conv2(P, nmel, 1, C, 1, ksub, stride, 1, 1, w_c0, b_c0), {}, {b_s0});
        op_s0 = rw(b, unary("silu", P / 2, (nmel / 2) * C), {b_s0}, {b_s0});
        op_c2 = rw(b, conv2(P / 2, nmel / 2, C, C, C, ksub, stride, 2, 2, w_c2, b_c2), {b_s0}, {b_s1});
        op_c3 = rw(b, conv2(P / 4, nmel / 4, C, C, 1, 1, 1, 4, 4, w_c3, b_c3), {b_s1}, {b_s2});
        op_s2 = rw(b, unary("silu", P / 4, (nmel / 4) * C), {b_s2}, {b_s2});
        op_c5 = rw(b, conv2(P / 4, nmel / 4, C, C, C, ksub, stride, 4, 4, w_c5, b_c5), {b_s2}, {b_s3});
        op_c6 = rw(b, conv2(P / 8, f16, C, C, 1, 1, 1, 8, 8, w_c6, b_c6), {b_s3}, {b_s4});
        op_s4 = rw(b, unary("silu", R, f16 * C), {b_s4}, {b_s4});
        /* The [256, 16] plane read channel-major: a 1 x 16 convolution over the frequency axis
         * whose receptive fields are the row, in the checkpoint's own (channel, tap) order. */
        op_uo = rw(b, RAD_OP(b, "conv2d_unfold",
                             RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("width", f16),
                                        RAD_INT("cin", C), RAD_INT("kh", 1), RAD_INT("kw", f16),
                                        RAD_INT("stride", 1), RAD_INT("pad", 0),
                                        RAD_INT("cu_div", kMerge), RAD_INT("valid_stride", kMerge),
                                        RAD_INT("t_last", 0), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   {b_s4}, {b_uo});
        op_lin = rw(b, gemm(R, H, f16 * C, w_out, b_out), {b_uo}, {b_x});

        /* Indexed, not `for (Layer& l : L)`: the two alignment heads are declared at the layer the
         * pass issues them from, so the declaration needs the index. */
        for (size_t li = 0; li < L.size(); ++li) {
            Layer& l = L[li];
            const int64_t i = (int64_t)li;
            auto ffn_block = [&](rad_weight nrm, rad_weight gu, rad_weight gb, rad_weight dn,
                                 rad_weight db, rad_op* op_norm, rad_op* op_gemm1, rad_op* op_act,
                                 rad_op* op_gemm2, rad_op* op_res) {
                *op_norm  = rw(b, rms(R, H, nrm), {b_x}, {b_h});
                *op_gemm1 = rw(b, gemm(R, 2 * ffn, H, gu, gb), {b_h}, {b_gu});
                *op_act   = rw(b, RAD_OP(b, "silu_mul",
                                         RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", ffn),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_NOWEIGHTS),
                               {b_gu}, {b_f});
                *op_gemm2 = rw(b, gemm(R, H, ffn, dn, db), {b_f}, {b_u});
                /* The conformer's feed-forwards join the residual at half weight, and add_scaled
                 * IS that join: y = a + alpha b in f32, so the residual and the scaled down
                 * projection are one op rather than an affine over the projection plus an add.
                 * alpha 0.5 is exact in bf16, so this is bit-identical to the pair it replaces. */
                *op_res   = rw(b, RAD_OP(b, "add_scaled",
                                         RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", H),
                                                    RAD_F64("alpha", res_scale),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_NOWEIGHTS),
                               {b_x, b_u}, {b_x});
            };
            ffn_block(l.n_ff1, l.f1_gu, l.f1_gb, l.f1_dn, l.f1_db, &l.op_nff1, &l.op_f1gu,
                      &l.op_f1act, &l.op_f1dn, &l.op_f1add);
            l.op_nsa  = rw(b, rms(R, H, l.n_sa), {b_x}, {b_h});
            l.op_qkv  = rw(b, gemm(R, 3 * H, H, l.qkv_w, 0), {b_h}, {b_qkv});
            l.op_qkr  = rw(b, RAD_OP(b, "qk_norm_rope",
                                     RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("head_dim", hd),
                                                RAD_INT("n_head", heads), RAD_INT("n_head_kv", heads),
                                                RAD_F64("theta", theta), RAD_F64("eps", eps),
                                                RAD_STR("mode", "neox"), RAD_INT("rotary_dim", hd)),
                                     RAD_WEIGHTS(l.q_n, l.k_n)),
                           {b_qkv, b_pos}, {b_qkv});
            l.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                     RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("head_dim", hd),
                                                RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                                RAD_STR("dtype", "bf16"),
                                                RAD_F64("scale", 1.0 / std::sqrt((double)hd)),
                                                RAD_INT("max_seqlen", R), RAD_INT("cu_div", kMerge)),
                                     RAD_NOWEIGHTS),
                           {b_qkv}, {b_att});
            l.op_o     = rw(b, gemm(R, H, H, l.o_w, l.o_b), {b_att}, {b_u});
            l.op_saadd = rw(b, add(R, H), {b_x, b_u}, {b_x});
            l.op_ncv   = rw(b, rms(R, H, l.n_cv), {b_x}, {b_h});
            l.op_p1    = rw(b, gemm(R, 2 * H, H, l.p1_w, l.p1_b), {b_h}, {b_g});
            /* torch's GLU: the first half times the sigmoid of the second, so the activated
             * operand comes first. */
            l.op_glu = rw(b, RAD_OP(b, "act_mul",
                                    RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", H),
                                               RAD_STR("act", "sigmoid"), RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                          {b_g}, {b_u});
            l.op_dw = rw(b, RAD_OP(b, "conv1d_dw",
                                   RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", H),
                                              RAD_INT("k", cv), RAD_INT("causal", 0),
                                              RAD_INT("pad", (cv - 1) / 2),
                                              RAD_INT("cu_div", kMerge), RAD_STR("dtype", "bf16")),
                                   RAD_WEIGHTS(l.dw_w, l.dw_b)),
                         {b_u}, {b_dw});
            /* `var` 0: the fold stores a STANDARD DEVIATION (`std / gain`), and `var` 1 would take
             * its square root a second time -- a channel norm divided by the wrong scale on every
             * one of the 48 layers. */
            l.op_bn = rw(b, RAD_OP(b, "chan_stats",
                                   RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", H),
                                              RAD_STR("mode", "norm"), RAD_INT("var", 0),
                                              RAD_F64("eps", 0.0), RAD_STR("dtype", "bf16")),
                                   RAD_WEIGHTS(l.bn_m, l.bn_v)),
                         {b_dw}, {b_bn});
            l.op_cvact = rw(b, unary("silu", R, H), {b_bn}, {b_u});
            l.op_p2    = rw(b, gemm(R, H, H, l.p2_w, l.p2_b), {b_u}, {b_p2});
            l.op_cvadd = rw(b, add(R, H), {b_x, b_p2}, {b_x});
            ffn_block(l.n_ff2, l.f2_gu, l.f2_gb, l.f2_dn, l.f2_db, &l.op_nff2, &l.op_f2gu,
                      &l.op_f2act, &l.op_f2dn, &l.op_f2add);

            /* The word-timestamp head reads block `ts_layer`'s output and the word-boundary head
             * block `bd_layer`'s, both before the final norm. They are declared HERE, at the `i`
             * the pass issues them from -- not after the loop.
             *
             * The plan's liveness is the DECLARATION order, and the arena hands a transient's bytes
             * to any buffer whose live range does not overlap it. Declared after all 48 layers, the
             * heads came after every layer's ops, so `h.align`'s range looked disjoint from the
             * layers' and the arena placed it over them: each layer's gate-up plane
             * (`a.gu`, 1.85 MiB) then wrote over the first 65 of the head's 126 rows on its way
             * through. The transcript was untouched -- the decoder reads `h.rows`, which nothing
             * shares -- but the word times were computed from half a matrix, which is why they were
             * 0.2 s out with the right words in the right order. */
            if (i == ts_layer)
                op_ctc = rw(b, conv1(R, H, align_v, 1, 1, kMerge, ctc_w, ctc_b), {b_x}, {b_align});
            if (i == bd_layer) {
                op_ep  = rw(b, gemm(R, bh, H, ep_w, ep_b), {b_x}, {b_proj});
                op_sub = rw(b, RAD_OP(b, "subframe_expand",
                                      RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", bh),
                                                 RAD_INT("mult", kMerge),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(sub_w)),
                            {b_proj}, {b_sub});
                op_mel = rw(b, conv1(P, nmel, bh, kbd, 1, 1, mel_w, mel_b), {b_sub}, {b_bd});
                op_cls = rw(b, conv1(P, bh, 2, 1, 1, 1, cls_w, cls_b), {b_bd}, {b_bound});
                for (Bound& bd : BD) {
                    /* `residual = hidden_states; ... ; return residual + hidden_states`. The
                     * block's own buffer holds the residual, so the convolution and the activation
                     * must NOT write it: they wrote b_bd before and the final add then computed the
                     * activated convolution plus its pointwise projection, with the block's input
                     * gone. b_bd3 carries the chain and b_bd stays the residual until op_add. */
                    bd.op_norm = rw(b, RAD_OP(b, "seg_groupnorm",
                                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", bh),
                                                         RAD_F64("eps", gn_eps),
                                                         RAD_STR("dtype", "bf16")),
                                              RAD_WEIGHTS(bd.nw, bd.nb)),
                                    {b_bd}, {b_bd2});
                    bd.op_conv = rw(b, conv1(P, bh, bh, kbd, bd.dil, 1, bd.cw, bd.cb),
                                    {b_bd2}, {b_bd3});
                    bd.op_act  = rw(b, unary("gelu", P, bh), {b_bd3}, {b_bd3});
                    bd.op_pw   = rw(b, conv1(P, bh, bh, 1, 1, 1, bd.pw, bd.pb), {b_bd3}, {b_bd2});
                    bd.op_add  = rw(b, add(P, bh), {b_bd, b_bd2}, {b_bd});
                }
            }
        }

        op_fin    = rw(b, rms(R, H, fin_w), {b_x}, {b_h});
        op_bridge = rw(b, gemm(R, n_embd, H, bridge_w, 0), {b_h}, {b_rows});

        if (!w_c0 || !b_c0 || !w_c2 || !b_c2 || !w_c3 || !b_c3 || !w_c5 || !b_c5 || !w_c6 || !b_c6 ||
            !w_out || !b_out)
            return RAD_E_INVAL;

        if (!ctx->shape_probe) {
            RadEncoderDecl e{};
            e.name        = "audio";
            e.modalities  = RAD_MM_AUDIO;
            e.patch_dim   = nmel;
            e.merge       = kMerge;
            e.max_patches = P;
            e.n_embd      = n_embd;
            e.out         = b_rows;
            e.cross       = 1;
            e.align_dim   = align_v;
            e.bound_dim   = 2;
            e.align_out   = b_align;
            e.bound_out   = b_bound;
            RAD_ARCH_TRY(rad_declare_encoder(b, &e));
        }
        rad_note(b, "audio encoder: a %lld-layer conformer of %lld (%lld heads x %lld), ffn %lld, "
                    "a depthwise convolution module of kernel %lld; the clip's %lld frames through "
                    "a %lld-bin mel front end are %lld rows, bridged to %lld and read by a "
                    "cross-attention; the alignment heads give %lld word-timestamp logits a row and "
                    "2 boundary logits a spectrogram frame",
                 (long long)depth, (long long)H, (long long)heads, (long long)hd, (long long)ffn,
                 (long long)cv, (long long)P, (long long)nmel, (long long)R, (long long)n_embd,
                 (long long)align_v);
        check_ops();
        on = true;
        return RAD_OK;
    }

    /* One encoder pass: the subsampler, the conformer blocks with the two alignment heads hanging
     * off the blocks they read, the bridge, and the rotary positions the blocks need. A pass that
     * is not a whole number of rows runs nothing -- the core refuses one first. */
    void step(RadCtx* c, const RadBatch* batch) {
        if (!on || !batch->enc) return;
        const int64_t Pn = batch->enc_n_patch;
        if (Pn <= 0 || Pn > P || Pn % kMerge != 0) return;
        const int64_t Rn = Pn / kMerge;
        const RadOperand cu    = praw(batch->enc_cu, RAD_I32, batch->enc_n_seg + 1);
        const RadOperand valid = praw(batch->enc_coord + Pn, RAD_I32, Pn);
        const RadOperand pix   = praw2(batch->enc_pixels, RAD_BF16, Pn, nmel);
        RAD_ISSUE_N(c, op_pos, Rn, brows(b_pos, Rn));


        RAD_ISSUE_N(c, op_c0, Pn, pix, RAD_W(w_c0), cu, valid, brows(b_s0, Pn / 2), RAD_NONE);
        RAD_ISSUE_N(c, op_s0, Pn / 2, brows(b_s0, Pn / 2), brows(b_s0, Pn / 2));
        RAD_ISSUE_N(c, op_c2, Pn / 2, brows(b_s0, Pn / 2), RAD_W(w_c2), cu, valid,
                    brows(b_s1, Pn / 4), RAD_NONE);
        RAD_ISSUE_N(c, op_c3, Pn / 4, brows(b_s1, Pn / 4), RAD_W(w_c3), cu, valid,
                    brows(b_s2, Pn / 4), RAD_NONE);
        RAD_ISSUE_N(c, op_s2, Pn / 4, brows(b_s2, Pn / 4), brows(b_s2, Pn / 4));
        RAD_ISSUE_N(c, op_c5, Pn / 4, brows(b_s2, Pn / 4), RAD_W(w_c5), cu, valid,
                    brows(b_s3, Pn / 8), RAD_NONE);
        RAD_ISSUE_N(c, op_c6, Pn / 8, brows(b_s3, Pn / 8), RAD_W(w_c6), cu, valid,
                    brows(b_s4, Rn), RAD_NONE);
        RAD_ISSUE_N(c, op_s4, Rn, brows(b_s4, Rn), brows(b_s4, Rn));
        RAD_ISSUE_N(c, op_uo, Rn, brows(b_s4, Rn), cu, valid, brows(b_uo, Rn));
        RAD_ISSUE_N(c, op_lin, Rn, brows(b_uo, Rn), RAD_W(w_out), RAD_W(b_out), RAD_NONE,
                    brows(b_x, Rn));



        for (int64_t i = 0; i < depth; ++i) {
            const Layer& l = L[(size_t)i];
            RAD_ISSUE_N(c, l.op_nff1, Rn, brows(b_x, Rn), RAD_W(l.n_ff1), brows(b_h, Rn));
            RAD_ISSUE_N(c, l.op_f1gu, Rn, brows(b_h, Rn), RAD_W(l.f1_gu), RAD_W(l.f1_gb), RAD_NONE,
                        brows(b_gu, Rn));
            /* One fused row: silu_mul reads the gate at [i] and the up at [n + i] itself, so two
             * column slices would be three operands where the schema declares two. */
            RAD_ISSUE_N(c, l.op_f1act, Rn, brows(b_gu, Rn), brows(b_f, Rn));
            RAD_ISSUE_N(c, l.op_f1dn, Rn, brows(b_f, Rn), RAD_W(l.f1_dn), RAD_W(l.f1_db), RAD_NONE,
                        brows(b_u, Rn));
            RAD_ISSUE_N(c, l.op_f1add, Rn, brows(b_x, Rn), brows(b_u, Rn), brows(b_x, Rn));

            RAD_ISSUE_N(c, l.op_nsa, Rn, brows(b_x, Rn), RAD_W(l.n_sa), brows(b_h, Rn));
            /* Unbiassed, so gemm_nt: three operands, not the five gemm_nt_bias takes. */
            RAD_ISSUE_N(c, l.op_qkv, Rn, brows(b_h, Rn), RAD_W(l.qkv_w), brows(b_qkv, Rn));
            RAD_ISSUE_N(c, l.op_qkr, Rn, brows(b_qkv, Rn), brows(b_pos, Rn), RAD_W(l.q_n),
                        RAD_W(l.k_n));
            RAD_ISSUE_N(c, l.op_attn, Rn, bcol(b_qkv, 0, H, Rn), bcol(b_qkv, H, H, Rn),
                        bcol(b_qkv, 2 * H, H, Rn), cu, brows(b_att, Rn));
            RAD_ISSUE_N(c, l.op_o, Rn, brows(b_att, Rn), RAD_W(l.o_w), RAD_W(l.o_b), RAD_NONE,
                        brows(b_u, Rn));
            RAD_ISSUE_N(c, l.op_saadd, Rn, brows(b_x, Rn), brows(b_u, Rn), brows(b_x, Rn));

            RAD_ISSUE_N(c, l.op_ncv, Rn, brows(b_x, Rn), RAD_W(l.n_cv), brows(b_h, Rn));
            RAD_ISSUE_N(c, l.op_p1, Rn, brows(b_h, Rn), RAD_W(l.p1_w), RAD_W(l.p1_b), RAD_NONE,
                        brows(b_g, Rn));
            RAD_ISSUE_N(c, l.op_glu, Rn, bcol(b_g, H, H, Rn), bcol(b_g, 0, H, Rn), brows(b_u, Rn));
            RAD_ISSUE_N(c, l.op_dw, Rn, brows(b_u, Rn), RAD_W(l.dw_w), cu, brows(b_dw, Rn),
                        RAD_W(l.dw_b));
            RAD_ISSUE_N(c, l.op_bn, Rn, brows(b_dw, Rn), RAD_W(l.bn_m), RAD_W(l.bn_v),
                        brows(b_bn, Rn));
            RAD_ISSUE_N(c, l.op_cvact, Rn, brows(b_bn, Rn), brows(b_u, Rn));
            RAD_ISSUE_N(c, l.op_p2, Rn, brows(b_u, Rn), RAD_W(l.p2_w), RAD_W(l.p2_b), RAD_NONE,
                        brows(b_p2, Rn));
            RAD_ISSUE_N(c, l.op_cvadd, Rn, brows(b_x, Rn), brows(b_p2, Rn), brows(b_x, Rn));

            RAD_ISSUE_N(c, l.op_nff2, Rn, brows(b_x, Rn), RAD_W(l.n_ff2), brows(b_h, Rn));
            RAD_ISSUE_N(c, l.op_f2gu, Rn, brows(b_h, Rn), RAD_W(l.f2_gu), RAD_W(l.f2_gb), RAD_NONE,
                        brows(b_gu, Rn));
            RAD_ISSUE_N(c, l.op_f2act, Rn, brows(b_gu, Rn), brows(b_f, Rn));
            RAD_ISSUE_N(c, l.op_f2dn, Rn, brows(b_f, Rn), RAD_W(l.f2_dn), RAD_W(l.f2_db), RAD_NONE,
                        brows(b_u, Rn));
            RAD_ISSUE_N(c, l.op_f2add, Rn, brows(b_x, Rn), brows(b_u, Rn), brows(b_x, Rn));


            /* `hidden_states[configured_layer + 1]` in the reference, whose first entry is the
             * input to layer 0: entry n+1 is the OUTPUT of layer n, so this fires after layer
             * `ts_layer` itself and not after `ts_layer - 1`. */
            if (i == ts_layer) {
                RAD_ISSUE_N(c, op_ctc, Rn, brows(b_x, Rn), RAD_W(ctc_w), cu, RAD_NONE,
                            brows(b_align, Rn), RAD_W(ctc_b));
            }
            if (i == bd_layer) {
                RAD_ISSUE_N(c, op_ep, Rn, brows(b_x, Rn), RAD_W(ep_w), RAD_W(ep_b), RAD_NONE,
                            brows(b_proj, Rn));
                RAD_ISSUE_N(c, op_sub, Rn, brows(b_proj, Rn), RAD_W(sub_w), brows(b_sub, Pn));
                RAD_ISSUE_N(c, op_mel, Pn, pix, RAD_W(mel_w), cu, brows(b_sub, Pn), brows(b_bd, Pn),
                            RAD_W(mel_b));
                for (const Bound& bd : BD) {
                    RAD_ISSUE_N(c, bd.op_norm, Pn, brows(b_bd, Pn), RAD_W(bd.nw), RAD_W(bd.nb),
                                cu, valid, brows(b_bd2, Pn));
                    RAD_ISSUE_N(c, bd.op_conv, Pn, brows(b_bd2, Pn), RAD_W(bd.cw), cu, RAD_NONE,
                                brows(b_bd3, Pn), RAD_W(bd.cb));
                    RAD_ISSUE_N(c, bd.op_act, Pn, brows(b_bd3, Pn), brows(b_bd3, Pn));
                    RAD_ISSUE_N(c, bd.op_pw, Pn, brows(b_bd3, Pn), RAD_W(bd.pw), cu, RAD_NONE,
                                brows(b_bd2, Pn), RAD_W(bd.pb));
                    RAD_ISSUE_N(c, bd.op_add, Pn, brows(b_bd, Pn), brows(b_bd2, Pn),
                                brows(b_bd, Pn));
                }
                RAD_ISSUE_N(c, op_cls, Pn, brows(b_bd, Pn), RAD_W(cls_w), cu, RAD_NONE,
                            brows(b_bound, Pn), RAD_W(cls_b));
            }
        }
        RAD_ISSUE_N(c, op_fin, Rn, brows(b_x, Rn), RAD_W(fin_w), brows(b_h, Rn));
        RAD_ISSUE_N(c, op_bridge, Rn, brows(b_h, Rn), RAD_W(bridge_w), brows(b_rows, Rn));
    }
};

/* ============================== THE DECODER ============================== */

/* The cross-attention over the clip's staged rows. Its keys and values are the encoder's rows,
 * re-staged on every step and bounded per sequence by RadBatch::mm_cu, so nothing here is paged
 * and there is no rotary: the rows carry their own order. */
struct CrossAttn {
    rad_weight norm = 0, qw = 0, kw = 0, vw = 0, ow = 0, qn = 0, kn = 0;
    rad_op op_norm = 0, op_q = 0, op_k = 0, op_v = 0, op_qn = 0, op_kn = 0, op_attn = 0, op_o = 0,
           op_add = 0;
    rad_buf ch = 0, cq = 0, ck = 0, cv = 0, ca = 0;
    int64_t n_embd = 0, n_head = 0;

    /* `x` is the residual stream, which the step's last op reads and writes in place; declaring it
     * here rather than at the issue site is what keeps the plan from reusing those bytes. */
    int declare(RadBuilder* b, Names& nm, const Geom& g, int l, int64_t mm_rows, const char* lp,
                rad_buf x) {
        n_embd = g.n_embd;
        n_head = g.n_head;
        const long long li = (long long)l;
        auto w = [&](const char* dn, const char* src, std::initializer_list<int64_t> shp) {
            if (map_copy(b, dn, src) < 0) return (rad_weight)0;
            return decl_w(b, dn, RAD_BF16, shp, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE,
                          grp_layer(l));
        };
        char q[160];
        std::snprintf(q, sizeof q, "%s.layers.%lld.cross_attention", lp, li);
        norm = w(nm.f("d.blk.%d.xn", l), nm.ckpt("%s.layers.%lld.cross_norm.weight", lp, li),
                 {g.n_embd});
        qw = w(nm.f("d.blk.%d.xq.w", l), nm.ckpt("%s.q_proj.weight", q), {g.q_dim(), g.n_embd});
        kw = w(nm.f("d.blk.%d.xk.w", l),
               nm.ckpt("%s.k_proj.weight", q), {g.n_head * g.head_dim, g.n_embd});
        vw = w(nm.f("d.blk.%d.xv.w", l),
               nm.ckpt("%s.v_proj.weight", q), {g.n_head * g.head_dim, g.n_embd});
        ow = w(nm.f("d.blk.%d.xo.w", l), nm.ckpt("%s.o_proj.weight", q), {g.n_embd, g.n_head * g.head_dim});
        qn = w(nm.f("d.blk.%d.xqn", l), nm.ckpt("%s.q_norm.weight", q), {g.head_dim});
        kn = w(nm.f("d.blk.%d.xkn", l), nm.ckpt("%s.k_norm.weight", q), {g.head_dim});
        if (!norm || !qw || !kw || !vw || !ow || !qn || !kn) {
            return RAD_E_INVAL;
        }

        auto rms = [&](int64_t rows, int64_t n, rad_weight gain) {
            return RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", g.eps),
                                     RAD_F64("wadd", 0.0), RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(gain));
        };
        /* The decoder's linears carry no bias of their own (attention_bias false, and the
         * feed-forward's mlp_bias is the encoder's), so they are the bias-less gemm; passing a
         * null bias to gemm_nt_bias is not "no bias", it is a weight the builder never handed
         * out. */
        auto gemm = [&](int64_t rows, int64_t Nn, int64_t K, rad_weight wt) {
            return RAD_OP(b, "gemm_nt",
                          RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", Nn), RAD_INT("K", K),
                                     RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(wt));
        };
        ch = decl_b(b, nm.f("d.blk.%d.xh", l), g.act_dtype, {g.max_tok, g.n_embd});
        cq = decl_b(b, nm.f("d.blk.%d.xq", l), g.act_dtype, {g.max_tok, g.n_embd});
        ck = decl_b(b, nm.f("d.blk.%d.xk", l), g.act_dtype, {mm_rows, g.n_embd});
        cv = decl_b(b, nm.f("d.blk.%d.xv", l), g.act_dtype, {mm_rows, g.n_embd});
        ca = decl_b(b, nm.f("d.blk.%d.xa", l), g.act_dtype, {g.max_tok, g.n_embd});
        op_norm = rw(b, rms(g.max_tok, g.n_embd, norm), {x}, {ch});
        op_q    = rw(b, gemm(g.max_tok, g.n_embd, g.n_embd, qw), {ch}, {cq});
        op_k    = rw(b, gemm(mm_rows, g.n_embd, g.n_embd, kw), {}, {ck});
        op_v    = rw(b, gemm(mm_rows, g.n_embd, g.n_embd, vw), {}, {cv});
        op_qn   = rw(b, rms(g.max_tok * g.n_head, g.head_dim, qn), {cq}, {cq});
        op_kn   = rw(b, rms(mm_rows * g.n_head, g.head_dim, kn), {ck}, {ck});
        op_attn = rw(b, RAD_OP(b, "attn_cross",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                          RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", 1),
                                          RAD_INT("causal", 0), RAD_STR("dtype", g.dtype),
                                          RAD_F64("scale", 1.0 / std::sqrt((double)g.head_dim))),
                               RAD_NOWEIGHTS),
                     {cq, ck, cv}, {ca});
        /* The output projection lands in the query's buffer: the attention has consumed it and
         * nothing reads the queries after this. Declaring no write left the plan reusing those
         * bytes before op_o ran. */
        op_o = rw(b, gemm(g.max_tok, g.n_embd, g.n_head * g.head_dim, ow), {ca}, {cq});
        /* The cross-attention's contribution joins the residual in place, and the query buffer it
         * reads is the output projection's: both sets belong to the declaration, or the plan hands
         * those bytes to another op before this one runs. */
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                   {x, cq}, {x});
        return RAD_OK;
    }

    /* `x` is the residual, `mm` the staged rows and `mm_cu` their per-sequence bounds. */
    void step(RadCtx* c, const RadBatch* batch, rad_buf x, const void* mm,
              const int32_t* mm_cu, int64_t mm_rows) const {
        const int64_t T = batch->n_tok;
        RAD_ISSUE_N(c, op_norm, T, brows(x, T), RAD_W(norm), brows(ch, T));
        RAD_ISSUE_N(c, op_q, T, brows(ch, T), RAD_W(qw), brows(cq, T));
        RAD_ISSUE_N(c, op_qn, T * n_head, brows(cq, T), RAD_W(qn), brows(cq, T));
        if (mm_rows > 0) {
            RAD_ISSUE_N(c, op_k, mm_rows, praw2(mm, RAD_BF16, mm_rows, n_embd), RAD_W(kw),
                        brows(ck, mm_rows));
            RAD_ISSUE_N(c, op_v, mm_rows, praw2(mm, RAD_BF16, mm_rows, n_embd), RAD_W(vw),
                        brows(cv, mm_rows));
            RAD_ISSUE_N(c, op_kn, mm_rows * n_head, brows(ck, mm_rows), RAD_W(kn),
                        brows(ck, mm_rows));
        }
        RAD_ISSUE_N(c, op_attn, T, brows(cq, T), brows(ck, mm_rows), brows(cv, mm_rows),
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    praw(mm_cu, RAD_I32, batch->n_seq + 1), brows(ca, T));
        RAD_ISSUE_N(c, op_o, T, brows(ca, T), RAD_W(ow), brows(cq, T));
        RAD_ISSUE_N(c, op_add, T, brows(x, T), brows(cq, T), brows(x, T));
    }
};

struct Layer {
    AttnQ    attn;
    CrossAttn cross;
    MlpQ     mlp;
};


struct Model {
    Geom  g{};
    rad_kvgroup kv = 0;
    rad_buf b_x = 0, b_h = 0, b_qkv = 0, b_q = 0, b_k = 0, b_attn = 0;
    rad_buf b_gate_up = 0, b_ffn = 0, b_hout = 0, b_logits = 0;
    rad_weight w_tok = 0, w_out_norm = 0, w_lm_head = 0;
    rad_op op_embed = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;
    bool media = false;
    Encoder enc{};
    int64_t mm_rows = 0;
    std::vector<Layer> layers;
};

static Model g_model[MAX_SLOTS];

/* One mutex per slot, held across a whole declare.
 *
 * The sizing declare runs on a thread per activation level and every one of them shares this rank's
 * slot -- build_ctx gives them all the same slot_base and rank -- so two of them can be inside
 * `declare` at once, and each begins with `m = Model{}`. That frees the layer vectors the other is
 * still filling, which is the intermittent "malloc(): unsorted double linked list corrupted" at
 * startup, about one run in four. The name pool was made local to `declare` for the same reason and
 * that fixed the strings; these vectors cannot be local, because `step()` reads them afterwards on
 * the request path. So the declares are serialised instead, which costs nothing they were not
 * already paying: `step()` reads a slot only after every sizing thread has been joined. */
static std::mutex g_declare_mx[MAX_SLOTS];


static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    std::lock_guard<std::mutex> guard(g_declare_mx[rad_build_slot(ctx)]);
    m = Model{};
    /* The name pool is LOCAL, not per-slot state. A sizing pass and the real pass are both
     * `declare`, and the server may run them on different threads: with the pool in g_model the
     * second one's `m = Model{}` destroys the strings the first is still handing out, and a null
     * reaches the builder -- which is what the intermittent "op handle 0" and the
     * "basic_string: construction from null" both were. */
    Names nm(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;

    const char* lp = "transf_decoder._decoder";
    if (rad_meta_geti(meta, "decoder_config.num_key_value_heads", 0) <= 0 ||
        g.n_head % g.n_head_kv) {
        fprintf(stderr, "radiance: cohereasrv2: the decoder's geometry is incomplete (theta %g, "
                        "head_dim %lld, heads %lld over %lld)\n", (double)g.theta,
                (long long)g.head_dim, (long long)g.n_head, (long long)g.n_head_kv);
        return RAD_E_INVAL;
    }
    g.wadd = 0.0f;
    g.wadd_qk = 0.0f;
    g.w_bf16 = true;

    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);

    m.b_x       = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_h       = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_qkv     = decl_b(b, nm.f("attn_qkv"), g.act_dtype, {g.max_tok, g.q_dim() + 2 * g.kv_dim()});
    m.b_q       = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, g.q_dim()});
    m.b_k       = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, g.kv_dim()});
    m.b_attn    = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, g.q_dim()});
    m.b_gate_up = decl_b(b, nm.f("gate_up"),  g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn     = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    m.b_hout    = decl_b(b, nm.f("h_out"),    g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits  = decl_b(b, nm.f("logits"),   RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the vocabulary edges, both row-sharded; the head is tied to the embedding
     * (tie_word_embeddings, and the checkpoint ships no lm_head.weight). */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("%s.embedding.token_embedding.weight", lp)));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("%s.final_norm.weight", lp)));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("%s.embedding.token_embedding.weight", lp)));
    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_lm_head = decl_w(b, nm.f("output.weight"),
                         weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                         {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.w_tok)),
                    {}, {m.b_x});

    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.b_h});
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.b_h}, {m.b_hout});
    m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n_vocab", g.n_vocab),
                                    RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(m.w_lm_head)),
                     {m.b_hout}, {m.b_logits});


    /* The cross-attention's key and value buffers hold every sequence's whole clip, which is what
     * the core stages on a step (BatchBuilder sizes RadBatch::mm_embd the same way). */
    m.media = Encoder::present(meta) && ctx->max_audio_frames > 0;
    m.mm_rows = g.max_tok;
    if (m.media) {
        const int64_t rows = ctx->max_audio_frames / kMerge;
        m.mm_rows = std::max<int64_t>(g.max_tok, ctx->max_seqs * rows);
    }

    AttnQ::Wire aw{};
    aw.x = m.b_x; aw.h.x = m.b_h; aw.qkv = m.b_qkv; aw.q = m.b_q; aw.k = m.b_k; aw.attn.x = m.b_attn;
    MlpQ::Wire mw{};
    mw.x = m.b_x; mw.h.x = m.b_h; mw.gate_up = m.b_gate_up; mw.ffn.x = m.b_ffn;
    m.layers.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        const long long li = (long long)l;
        AttnQ::Src as{};
        as.norm   = nm.ckpt("%s.layers.%lld.self_norm.weight", lp, li);
        as.q      = nm.ckpt("%s.layers.%lld.self_attention.q_proj.weight", lp, li);
        as.k      = nm.ckpt("%s.layers.%lld.self_attention.k_proj.weight", lp, li);
        as.v      = nm.ckpt("%s.layers.%lld.self_attention.v_proj.weight", lp, li);
        as.q_norm = nm.ckpt("%s.layers.%lld.self_attention.q_norm.weight", lp, li);
        as.k_norm = nm.ckpt("%s.layers.%lld.self_attention.k_norm.weight", lp, li);
        as.o      = nm.ckpt("%s.layers.%lld.self_attention.o_proj.weight", lp, li);
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv));
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv, g.head_dim, aw, as));
        RAD_ARCH_TRY(lay.cross.declare(b, nm, g, (int)l, m.mm_rows, lp, m.b_x));
        MlpQ::Src ms{};
        ms.norm = nm.ckpt("%s.layers.%lld.ffn_norm.weight", lp, li);
        ms.gate = nm.ckpt("%s.layers.%lld.ffn.gate_proj.weight", lp, li);
        ms.up   = nm.ckpt("%s.layers.%lld.ffn.up_proj.weight", lp, li);
        ms.down = nm.ckpt("%s.layers.%lld.ffn.down_proj.weight", lp, li);
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms));
    }

    rad_note(b, "rank %d/%d: %lld decoder layers, n_head=%lld n_head_kv=%lld head_dim=%lld "
                "n_ff=%lld theta=%g vocab=[%lld,%lld), lm_head tied, every layer cross-attending "
                "over the clip's rows",
             g.rank, g.world, (long long)g.n_layer, (long long)g.n_head, (long long)g.n_head_kv,
             (long long)g.head_dim, (long long)g.n_ff, (double)g.theta, (long long)g.vocab_off,
             (long long)(g.vocab_off + g.n_vocab));

    /* The audio encoder last, so its activations share the arena with every buffer above. */
    if (m.media) RAD_ARCH_TRY(m.enc.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer + 64));
    return RAD_OK;
}


static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    /* An encoder pass runs the audio tower and nothing else (RadBatch::enc). */
    if (batch->enc) {
        m.enc.step(c, batch);
        return;
    }
    const int64_t T = batch->n_tok;
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    for (const Layer& l : m.layers) {
        l.attn.step(c, batch);
        /* `n_mm_rows`, not `mm_cu[n_seq]`: mm_cu is a DEVICE array by contract, and reading its
         * last bound here would dereference a device pointer on the host. The total is already a
         * host scalar, and for one sequence the last bound IS the total. */
        l.cross.step(c, batch, m.b_x, batch->mm_embd, batch->mm_cu,
                     batch->mm_cu ? batch->n_mm_rows : 0);
        l.mlp.step(c, batch);
    }
    RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.b_h, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.b_h, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.b_hout, batch->n_out),
                    RAD_W(m.w_lm_head), brows(m.b_logits, batch->n_out));
    }
}

/* Before declare: the frames a pass carries, so the core sizes the audio encoder's pass. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    if (Encoder::present(meta)) out->audio_frames = Encoder::frames_for(meta);
    return RAD_OK;
}

/* Cohere Transcribe 2's audio format (RadAudioFormat): no clip markers, because the clip is not in
 * the token stream, and a transcription turn that is the reference processor's prompt template --
 * the decoder start token, the context, transcript and punctuation markers, the transcript mode
 * and the language -- with no slot for the audio. The template's transcript mode is fixed at the
 * reference's own default; a request cannot choose it.
 *
 * The languages are the reference processor's LANGUAGES, and a model is told one by its code in a
 * token of its own, so the code IS the name {language} takes; `<|unklang|>` is what it is told
 * when the request names none. */
/* The transcription template as its own tokens: the word-start marker is the decoder's start token
 * too, and encoding the template as one string makes the chain's Prepend fire on it a second time.
 * The reference processor maps each element to its id, and so does the route when this is set.
 *
 * The transcript mode is resolved here rather than left as a slot: the route fills {context},
 * {language} and {audio}, and a fourth would be a fourth thing for every speech model to know.
 * Verbatim is the model's default (TranscriptionRequest.transcript_mode = "verbatim"). */
static const char* const kPromptTokens[] = {
    "\xe2\x96\x81", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>",
    "<|verbatim|>", "{language}",
};

static const char* const kLanguages[] = {
    "ar", "ar", "de", "de", "el", "el", "en", "en", "es", "es", "fr", "fr", "it", "it",
    "ja", "ja", "ko", "ko", "nl", "nl", "pl", "pl", "pt", "pt", "vi", "vi", "zh", "zh",
};

static const RadAudioFormat* audio_format(const RadModelMeta* meta) {
    if (!Encoder::present(meta)) return nullptr;
    static const RadAudioFormat f = {
        (uint32_t)sizeof(RadAudioFormat),
        nullptr,
        nullptr,
        "\xe2\x96\x81<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|{language}|>",
        "<|{language}|>",
        "",
        "",
        kLanguages,
        (uint32_t)(sizeof(kLanguages) / sizeof(kLanguages[0]) / 2),
        /* ABI 51's forced-alignment slots. This model does not align: the boundary head at layer
         * 24 times the words from the encoder's own rows, so there is no second pass over a known
         * transcript to answer and `align_prompt` stays NULL. */
        nullptr,
        nullptr,
        0u,
        "unklang",
        kPromptTokens,
        (uint32_t)(sizeof(kPromptTokens) / sizeof(kPromptTokens[0])),
    };
    return &f;
}

}  /* namespace cohereasrv2_bf16 */

#ifndef RAD_ARCH_NO_EXPORTS
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(cohereasrv2_bf16, "cohereasrv2", "", "0.1.0",
                "Cohere Transcribe 2: a macaron Conformer audio encoder over a transformer decoder "
                "that cross-attends over it; bf16 weights and activations")
RAD_ARCH_PROBE(cohereasrv2_bf16)
RAD_ARCH_AUDIO_FORMAT(cohereasrv2_bf16)

/* How a transcript is split into the words the alignment heads time (rad_arch_align_words).
 * Chinese and Japanese are written without spaces, so their words are the tokeniser's pieces;
 * every other language splits at the word-start marker. A transcript the request named no language
 * for is timed by its script, as the reference processor does. */
extern "C" int rad_arch_align_words(const char* lang, const char* text) {
    if (!lang || !*lang) {
        /* Mostly Chinese characters or kana: twice as many of them as letters altogether. */
        int64_t letters = 0, cjk = 0;
        for (const char* p = text ? text : ""; *p;) {
            const unsigned char u = (unsigned char)*p++;
            uint32_t cp = u;
            if (u >= 0xF0) { cp = u & 7; for (int k = 0; k < 3 && *p; ++k) cp = (cp << 6) | ((unsigned char)*p++ & 0x3F); }
            else if (u >= 0xE0) { cp = u & 0x0F; for (int k = 0; k < 2 && *p; ++k) cp = (cp << 6) | ((unsigned char)*p++ & 0x3F); }
            else if (u >= 0xC0) { cp = u & 0x1F; if (*p) cp = (cp << 6) | ((unsigned char)*p++ & 0x3F); }
            const bool letter = (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || cp >= 0x80;
            const bool kana = (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
                              (cp >= 0xFF66 && cp <= 0xFF9F);
            const bool han = (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
                             (cp >= 0xF900 && cp <= 0xFAFF);
            if (letter) ++letters;
            if (letter && (kana || han)) ++cjk;
        }
        return 2 * cjk > letters ? RAD_ALIGN_WORDS_TOKEN : RAD_ALIGN_WORDS_SPACE;
    }
    if (!std::strcmp(lang, "ja") || !std::strcmp(lang, "zh")) return RAD_ALIGN_WORDS_TOKEN;
    return RAD_ALIGN_WORDS_SPACE;
}
#endif