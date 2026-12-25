/* ming3tts -- Ming-3.0-tts-0.5B (inclusionAI): speech from text, a voice description or a reference
 * recording; 44.1 kHz mono.
 *
 * ============================== THE MODEL ==============================
 *
 * BailingMM's dense speech generator (modeling_bailingmm.py, `sample`), run as upstream runs it with
 * `.to(bfloat16)` -- every buffer, the rotary frequencies included, is bf16:
 *
 *   Talker: Qwen2.5-0.5B (24 layers of 896, 14 query heads over 2 KV heads of 64, q/k/v biases,
 *   theta 1e6, SwiGLU 4864) over the prompt, then one row a frame. Its last hidden state, normed, is
 *   the frame's condition z. The prompt is the chat template of prompt_contract.py: a voice
 *   description goes after the assistant turn, a speaker slot <|vision_pad|> holds a CAM++ speaker
 *   embedding through spk_head (or zeros), and a reference's latents follow `<audio>`.
 *
 *   Flow head (DiT): 8 blocks of 1024 (16 heads of 64, x_transformers' interleaved rotary over
 *   three rows, non-causal, RMS norms, gelu-tanh MLP 4096) over [t + c(z), x(history), x(latent)].
 *   Ten Euler steps of flow matching on the EPSS schedule with sway, from noise to a 64-channel
 *   latent, guided as upstream guides: pred + s (pred - null), the null branch's condition zeros.
 *   Radiance's guidance g is upstream's s + 1 (its default 2 is g = 3).
 *
 *   Stop head: Linear 896 -> 2 on z; the frame is the last when softmax(.)[1] > 0.5 from the fifth
 *   frame on, and that frame is still played. Upstream's static KV of 512 rows ends a piece at
 *   512 - prompt rows (MAX_CACHE_LEN); so does this.
 *
 *   Aggregator: 8 blocks of the same shape over [cls, x(latent)], row 0 projected 1024 -> 896: the
 *   talker's next input.
 *
 *   AudioVAE decoder: each latent is four frames of 882 samples (12.5 latents a second). fc1
 *   64 -> 896, a 4x linear upsample (f32, align_corners False), Qwen2 24 layers of 896 like the
 *   talker's but with a sliding window (flash_attention_2's (64, 64): 65 keys) over an f32
 *   residual, the final norm, then Vocos' ISTFT head: Linear 896 -> 3530, magnitude
 *   min(exp(.), 100) and the phase's bf16 cosine and sine, irfft (windowed inverse real FFT),
 *   overlap-add over the window envelope, "same" padding. Upstream decodes
 *   the whole piece at once; a VOCODE pass here plays voc-chunk latents of it with the next one's
 *   lookahead, every row interpolating and attending as the whole piece's does.
 *
 * ============================== STATE ==============================
 *
 * One branch a request (both guidance halves run inside the frame pass, sharing the talker). A lane
 * holds its talker state z, the last latent (the flow head's history), its noise stream (philox,
 * element (f, c) the stream's f 64 + c, drawn at the prompt) and every latent made, which the
 * vocoder reads back. The flow head and aggregator run at a fixed max_lanes entries, an idle lane's
 * rows computed and never read: their buffers are small and persistent, so the ten-step loop can
 * reuse them freely, and every row-wise op keeps a stale row to itself.
 *
 * One card: 0.9B parameters, bound by the step's latency.
 */
#include <arch/rad_arch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ming3tts {

using namespace rad::arch;

/* ================================================================== the model's constants */
constexpr int64_t kMaxLanes = 4;
/* Upstream's static KV: a prompt and its frames hold at most 512 rows. */
constexpr int64_t kCap = 512, kMaxPrompt = 448;
constexpr int64_t kLat = 64, kSteps = 10, kMinStop = 4;
/* 4 frames of 882 samples a latent at 44.1 kHz. */
constexpr int64_t kSamplesPerLatent = 3528, kSampleRate = 44100;
constexpr int64_t kVocChunk = 4;
/* The vocoder: a VOCODE pass plays 1..kVocChunkMax latents (plugin option voc-chunk), reading
 * one after them; the decoder runs 4 rows a latent with a sliding window of 65 keys (upstream's
 * pinned flash_attention_2, window_size (64, 64)), at most kDecRows rows a lane. */
constexpr int64_t kVocChunkMax = 7, kDecRows = 4 * 512, kDecWin = 65, kDecLayers = 24;
constexpr int64_t kHop = 882, kFft = 4 * kHop, kBins = kFft / 2 + 1;
constexpr int64_t kD = 896, kHeads = 14, kKvHeads = 2, kHd = 64, kFf = 4864;
/* A Qwen2 layer's fused projection: [q | k | v] columns. */
constexpr int64_t kQd = kHeads * kHd, kKd = kKvHeads * kHd, kQkv = kQd + 2 * kKd;
/* The flow head and the aggregator. */
constexpr int64_t kDd = 1024, kDHeads = 16, kDFf = 4096;
static const double kEps = 1e-6;
/* References (voice cloning): one clip of at most kRefLat latents, 19.2 s. Its AudioVAE encoder
 * runs 4 frames of 882 a latent, then 5 rows a latent through its aggregator. */
constexpr int64_t kRefLat = 240, kRefSamples = kRefLat * kSamplesPerLatent;
constexpr int64_t kEncRows = 4 * kRefLat, kEncAggRows = 5 * kRefLat, kEncLayers = 24, kEncAgg = 4;
constexpr int64_t kHopK = 896;   /* a frame's 882 samples and 14 zeros: a device GEMM's K */
/* CAM++ (campplus.onnx) at 16 kHz: torchaudio's 44.1 -> 16 kHz resampler as a convolution over
 * rows of 441 samples (160 out each), Kaldi fbank frames of 400 every 160, its TDNN halving them,
 * context segments of 100 rows in its dense layers. */
constexpr int64_t kRsIn = 441, kRsOut = 160, kRsRows = kRefSamples / kRsIn;
constexpr int64_t kCamFrames = 1 + (kRsRows * kRsOut - 400) / 160, kCamT2 = (kCamFrames - 1) / 2 + 1;
constexpr int64_t kCamSeg = 100, kCamSegs = (kCamT2 + kCamSeg - 1) / kCamSeg;

/* {language}: upstream's "Target language: X." line, part of the prompt string it encodes. */
static const char* kHead =
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    "Please generate speech based on the following description.\n{language}";
/* {voice}: a built-in (IP) voice's caption and its <|im_end|>, or nothing (text_prepare). */
static const std::string kPlain = std::string(kHead) +
    " Text input:\n{input}<|im_end|>\n<|im_start|>assistant\n{voice}<audio>";
/* A voice description (upstream's FREEFORM, the speaker slot zero). */
static const std::string kDesign = std::string(kHead) +
    "  speaker_1:<|vision_start|><|vision_pad|><|vision_end|>\n Text input:\n{input}<|im_end|>\n"
    "<|im_start|>assistant\n{instructions}<|im_end|><audio>";
/* A reference (upstream's zero-shot cloning with use_spk_emb): the speaker slot holds the clip's
 * CAM++ embedding, its transcript goes before the text and its latents after `<audio>`. */
static const std::string kClone = std::string(kHead) +
    "  speaker_1:<|vision_start|><|vision_pad|><|vision_end|>\n Text input:\n{ref_text}{input}"
    "<|im_end|>\n<|im_start|>assistant\n<audio>{ref_audio}";
/* Directed cloning: reference clip + transcript plus an instruction caption. */
static const std::string kCloneInstruct = std::string(kHead) +
    "  speaker_1:<|vision_start|><|vision_pad|><|vision_end|>\n Text input:\n{ref_text}{input}"
    "<|im_end|>\n<|im_start|>assistant\n{instructions}<|im_end|><audio>{ref_audio}";

enum : int { kGrpLm = 0, kGrpDit = 100, kGrpAgg = 200, kGrpHead = 300, kGrpVoc = 400,
             kGrpEnc = 500, kGrpCam = 600 };

/* ================================================================== the networks */
/* A Qwen2 layer. q, k and v are one [q | k | v] projection (kQkv wide) and one rotary over the
 * q and k heads together. */
struct LmLayer {
    rad_weight n1 = 0, n2 = 0, qkv = 0, qkvb = 0, o = 0, gu = 0, down = 0;
    rad_op op_n1 = 0, op_qkv = 0, op_rope = 0, op_kv = 0, op_attn = 0;
    rad_op op_o = 0, op_add1 = 0, op_n2 = 0, op_gu = 0, op_act = 0, op_down = 0, op_add2 = 0;
    /* The talker's: add1 + n2, and add2 + the next layer's n1, as add_rmsnorm (byte-identical to
     * each pair); its last layer keeps add2. */
    rad_op op_an2 = 0, op_anx = 0;
};

/* A DiT block (the flow head's and the aggregator's). */
struct Block {
    rad_weight n1 = 0, n2 = 0, qkv = 0, qkvb = 0, o = 0, ob = 0;
    rad_weight f0 = 0, f0b = 0, f2 = 0, f2b = 0;
    rad_op op_n1 = 0, op_qkv = 0, op_attn = 0, op_o = 0;   /* attn: the rotary and the attention */
    rad_op op_n2 = 0, op_f0 = 0, op_f2 = 0;
};

/* A stack of blocks over `rows` rows of `seq` rows each, and its final norm and projection. */
struct Stack {
    std::vector<Block> blk;
    rad_weight nf = 0, lin = 0, linb = 0, xe = 0, xeb = 0;
    int64_t rows = 0, seq = 0, idx_rows = 0;   /* the most rows; the idx table's entries */
    rad_buf cu = 0, pos = 0, last = 0, idx = 0;
    rad_op op_cu = 0, op_pos = 0, op_last = 0, op_idx = 0, op_gl = 0, op_nf = 0, op_lin = 0;
    rad_op op_xe = 0, op_asm = 0;
};

/* CAM++'s front: its FCM's convolutions, relus and residual adds over the fcm buffers. */
struct CamStep {
    char kind = 0;                 /* 'c' conv2d, 'r' relu, 'a' add */
    int x = 0, y = 0, z = 0;       /* fcm buffer indices: in, (add's other), out */
    rad_weight w = 0, bias = 0;
    rad_op op = 0;
};

/* One of CAM++'s dense layers: BN + relu over the concatenation's first C channels, linear1 (BN
 * folded) + relu, then the CAM layer (a dilated local conv masked by a context gate over the
 * whole utterance's mean and its 100-row segments'), appended at column C. */
struct CamDense {
    int64_t C = 0;
    rad_weight bs = 0, bh = 0, l1 = 0, l1b = 0, loc = 0, c1 = 0, c1b = 0, c2 = 0, c2b = 0;
    rad_op op_bn = 0, op_bnr = 0, op_l1 = 0, op_l1r = 0, op_loc = 0, op_gm = 0, op_sm = 0;
    rad_op op_ctx = 0, op_c1 = 0, op_c1r = 0, op_c2 = 0, op_c2s = 0, op_exp = 0, op_mul = 0;
    rad_op op_cat = 0;
};

/* A reference's encoders, run in its PROMPT pass: the AudioVAE encoder (its latents) and CAM++
 * (its speaker embedding). Its buffers are transients, packed with the activation arena. */
struct Ref {
    /* ---- the AudioVAE encoder: frames of 882 -> fc1, fc2 -> 24 Qwen2 layers (window 65) -> norm;
     * a cls row after every 4 -> 4 layers -> norm of each cls row -> fc3 -> the posterior's draw */
    rad_weight fc1 = 0, fc2 = 0, fc2b = 0, enorm = 0, cls = 0, anorm = 0, fc3 = 0, fc3b = 0;
    std::vector<LmLayer> enc, agg;
    int64_t nblk = 0;
    rad_buf b_ef = 0, b_ex = 0, b_eh = 0, b_eqkv = 0, b_ea = 0, b_eh2 = 0;
    rad_buf b_egu = 0, b_eff = 0, b_ekv = 0, b_ebt = 0, b_ep = 0, b_ezero = 0, b_esel = 0, b_el = 0;
    rad_buf b_eln = 0, b_ems = 0;
    rad_op op_ebt = 0, op_efill = 0, op_ecast = 0, op_efc1 = 0, op_efc2 = 0, op_enorm = 0;
    rad_op op_epf = 0, op_ezero = 0, op_ecls = 0, op_eflat = 0;
    rad_op op_esel = 0, op_eg = 0, op_eanorm = 0, op_efc3 = 0, op_egs = 0;
    /* ---- CAM++ */
    rad_weight rs = 0, fbb = 0, fbm = 0, td = 0, tdb = 0, dense = 0, dbs = 0, dbh = 0;
    rad_weight spk = 0, spkb = 0, tokspk = 0;
    rad_weight tbs[3] = {}, tbh[3] = {}, tw[3] = {}, t3b = 0;
    std::vector<CamStep> fcm;
    std::vector<CamDense> dl;
    rad_buf fb[9] = {};            /* fbank bf16, then the FCM's planes */
    rad_buf b_pair = 0, b_scu = 0, b_rs = 0, b_fb32 = 0, b_cat = 0, b_bn = 0;
    rad_buf b_l1 = 0, b_loc = 0, b_gm = 0, b_sm = 0, b_sc = 0, b_c1 = 0, b_m = 0, b_me = 0;
    rad_buf b_cm = 0, b_t3 = 0, b_st = 0, b_st32 = 0, b_e = 0, b_e2 = 0, b_e3 = 0, b_spk = 0;
    rad_buf b_tsidx = 0;
    rad_op op_pair = 0, op_scu[kCamSegs] = {}, op_rs = 0, op_fb = 0, op_fbc = 0;
    rad_op op_td = 0, op_tdr = 0, op_tbn[3] = {}, op_tbr[3] = {}, op_tl[3] = {}, op_t3r = 0;
    rad_op op_stats = 0, op_st32 = 0, op_dense = 0, op_dbn = 0, op_e3 = 0, op_spk = 0, op_smap = 0, op_sgather = 0;
    rad_op op_sadd = 0;
};

struct Model {
    Names nm{""};
    Geom g{};
    int64_t lanes = 0;
    rad_kvgroup kv = 0;

    /* ---- the talker */
    rad_weight w_tok = 0, w_tokmap = 0, w_rope = 0, w_norm = 0;
    rad_op op_map = 0, op_embed = 0;
    rad_buf b_ids = 0, b_x = 0, b_h = 0, b_qkv = 0, b_attn = 0, b_h2 = 0;
    rad_buf b_gu = 0, b_ff = 0;
    std::vector<LmLayer> lm;
    rad_op op_plast = 0, op_pnorm = 0, op_pstore = 0;
    rad_buf b_plane = 0, b_last = 0;

    /* ---- a lane's state (PERSIST) */
    rad_buf b_hid = 0;        /* [lanes, 896] z, normed */
    rad_buf b_hist = 0;       /* [lanes, 64] the last latent */
    rad_buf b_noise = 0;      /* [lanes kCap, 64] */
    rad_buf b_lat = 0;        /* [lanes kCap, 64] every latent made */
    rad_buf b_ended = 0, b_status = 0;
    /* The prompt's lane set-up: the noise stream's bounds, zeros for the history. */
    rad_buf b_ncu = 0, b_zero = 0;
    rad_op op_ncu = 0, op_randn = 0, op_zero = 0, op_hreset = 0;

    /* ---- the frame (PERSIST, max_lanes entries; guidance halves 2 lanes) */
    rad_buf b_c = 0;          /* [2 lanes, 896]: z then zeros */
    rad_buf b_slog = 0;       /* [lanes, 2] */
    rad_buf b_cemb = 0, b_y = 0;              /* [2 lanes, 1024] */
    rad_buf b_xh = 0;         /* [2 lanes, 64]: the history, then the latent being integrated */
    rad_buf b_xe = 0;         /* [2 lanes, 1024]: their embeddings */
    rad_buf b_sx = 0, b_sh = 0, b_sqkv = 0, b_sa = 0, b_sff = 0;  /* blocks */
    rad_buf b_dl = 0, b_dn = 0, b_vel = 0;    /* last rows, normed, velocity [2 lanes, .] */
    rad_buf b_vd = 0, b_vg = 0, b_vdt = 0;    /* [lanes, 64] */
    rad_buf b_s = 0, b_m1 = 0;                /* [lanes, 1] f32: guidance - 1; -1 a lane */
    rad_buf b_sb = 0, b_m1b = 0;              /* the two in bf16, scale_rows' scalar */
    rad_buf b_nidx = 0;       /* [lanes] i32: lane kCap + frame */
    rad_weight w_stop = 0, w_stopb = 0, w_temb = 0;   /* temb: the ten steps' t embeddings */
    rad_weight w_cemb = 0, w_cembb = 0, w_drope = 0, w_dt = 0, w_cls = 0;
    rad_op op_czero = 0, op_xzero = 0, op_zgather = 0, op_stop = 0, op_status = 0;
    rad_op op_cemb = 0, op_m1 = 0, op_s = 0;
    rad_op op_sb = 0, op_m1b = 0;
    rad_op op_nl[kMaxLanes] = {}, op_nf = 0, op_noise = 0, op_hgather = 0, op_y = 0;
    rad_op op_vd = 0, op_vg = 0, op_vdt = 0, op_step = 0, op_lstore = 0, op_hstore = 0;
    Stack dit{}, agg{};
    int64_t agg_rows = 0;     /* the aggregator's most rows: lanes', or a reference's entries */

    /* ---- references (m.clone): the clip's latents through the aggregator, its history */
    bool clone = false;
    rad_buf b_plat = 0, b_pxe = 0, b_pc = 0, b_pzero = 0;
    rad_op op_pxe = 0, op_pzero = 0, op_pcls = 0, op_pxc = 0, op_pasm = 0, op_plin = 0;
    rad_op op_hclone = 0;

    /* ---- the vocoder: AudioVAE's decoder (fc1, 4x linear upsample, 24 Qwen2 layers over an f32
     * residual, sliding window 65) and its ISTFT head (Linear 896 -> 3530, polar, windowed irfft,
     * overlap-add with the window envelope). */
    int64_t vc = 0;                       /* latents a VOCODE pass plays */
    int64_t kv_bs = 0, kv_rb = 0;         /* the decoder cache's block size; blocks a ring */
    int64_t kv_nblk = 0;                  /* blocks a lane's rows span, the block table's */
    rad_buf b_audio = 0;                  /* [vc 3528] f32 */
    rad_weight w_fc1 = 0, w_fc1b = 0, w_dnorm = 0, w_head = 0, w_headb = 0;
    rad_weight w_win = 0;
    std::vector<LmLayer> dec;
    /* PERSIST: index tables sliced at issue (rows, ring slots, ring blocks, upsample geometry),
     * the decoder's KV rings [lanes 24 rb, 2 heads, bs, 128] and each lane's 4-row head tail
     * [lanes 4, 896]; voc.hid itself is transient [HR, 896]. */
    rad_buf b_rowtab = 0, b_slot = 0, b_btab = 0, b_geom = 0, b_dkv = 0, b_dhid = 0, b_dtail = 0;
    rad_buf b_vfc = 0, b_vfc32 = 0, b_vup = 0, b_vh = 0, b_vqkv = 0;
    rad_buf b_vattn = 0, b_vo = 0, b_vgu = 0, b_vff = 0;
    rad_buf b_vspec = 0, b_vpol = 0, b_vfr = 0;
    rad_op op_rowtab = 0, op_slot = 0, op_btab = 0, op_geom = 0;
    rad_op op_vfc = 0, op_vcast = 0, op_vup = 0, op_vnorm = 0, op_vhead = 0, op_vpolar = 0;
    rad_op op_vtin = 0, op_vtout = 0;   /* the head's overlap rows from and to the lane's tail */
    rad_op op_virfft = 0, op_vola[2] = {};

    Ref ref{};
};

static Model g_model[MAX_SLOTS];

/* ================================================================== declare helpers */
static rad_op norm_op(RadBuilder* b, int64_t rows, int64_t n, rad_weight w, rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", kEps),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w)),
              { x }, { y });
}

/* x += a, then y = rmsnorm(x) w: byte-identical to add_op then norm_op. */
static rad_op add_norm_op(RadBuilder* b, int64_t rows, int64_t n, rad_weight w, rad_buf x,
                          rad_buf a, rad_buf y) {
    return rw(b, RAD_OP(b, "add_rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", kEps),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w)),
              { x, a }, { x, y });
}

static rad_op bias_op(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w,
                      rad_weight bias, rad_buf x, rad_buf y, const char* act = nullptr,
                      bool res = false) {
    rad_op h = act ? RAD_OP(b, "gemm_nt_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                       RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                            RAD_WEIGHTS(w, bias))
                   : RAD_OP(b, "gemm_nt_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(w, bias));
    if (res) return rw(b, h, { x, y }, { y });
    return rw(b, h, { x }, { y });
}

static rad_op rope_op(RadBuilder* b, int64_t rows, rad_buf x, rad_buf pos) {
    return rw(b, RAD_OP(b, "ds41_rope_rows",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_head", kHeads + kKvHeads),
                                   RAD_INT("head_dim", kHd), RAD_INT("rot", kHd), RAD_INT("off", 0),
                                   RAD_STR("mode", "neox"), RAD_INT("inverse", 0),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              pos ? std::initializer_list<rad_buf>{ x, pos } : std::initializer_list<rad_buf>{ x },
              { x });
}

static rad_op fill_op(RadBuilder* b, int64_t rows, int64_t n, const char* dtype, double v,
                      rad_buf y) {
    return rw(b, RAD_OP(b, "fill",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_STR("dtype", dtype), RAD_F64("value", v)),
                        RAD_NOWEIGHTS),
              {}, { y });
}

/* y[j] = list[j]: int_affine over constant lists. */
static rad_op const_op(RadBuilder* b, const std::vector<int64_t>& v, rad_buf x, rad_buf y) {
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
              { x }, { y });
}

static rad_buf pb(RadBuilder* b, Names& nm, const char* name, uint32_t dt,
                  std::initializer_list<int64_t> shape) {
    return decl_b(b, nm.f("%s", name), dt, shape, RAD_BUF_PERSIST);
}

/* A transient: one pass's scratch, shared with the other passes' by the buffer plan. */
static rad_buf tb(RadBuilder* b, Names& nm, const char* name, uint32_t dt,
                  std::initializer_list<int64_t> shape) {
    return decl_b(b, nm.f("%s", name), dt, shape);
}

static rad_weight W(RadBuilder* b, Names& nm, const char* dn, const char* src, uint32_t dt,
                    std::initializer_list<int64_t> shape, int group) {
    return wcopy(b, nm.f("%s", dn), src, dt, shape, RAD_ACCESS_PER_TOKEN, group);
}

/* A Qwen2 layer's weights (the talker's, the decoder's, a reference encoder's): q, k and v
 * concatenated at convert into one [kQkv, D] projection and its bias, gate and up into one. */
template <class Src, class Dn>
static int lm_weights(RadBuilder* b, LmLayer& L, Src src, Dn dn, int grp) {
    const int64_t D = kD;
    auto w = [&](const char* d, const char* s, uint32_t dt, std::initializer_list<int64_t> sh) {
        return wcopy(b, dn(d), src(s), dt, sh, RAD_ACCESS_PER_TOKEN, grp);
    };
    auto cat = [&](const char* d, std::initializer_list<const char*> parts, uint32_t dt,
                   std::initializer_list<int64_t> sh) -> rad_weight {
        if (map_concat(b, dn(d), parts) < 0) return 0;
        return decl_w(b, dn(d), dt, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
    };
    L.n1 = w("attn_norm.weight", "input_layernorm.weight", RAD_F32, { D });
    L.n2 = w("ffn_norm.weight", "post_attention_layernorm.weight", RAD_F32, { D });
    L.qkv = cat("qkv.weight", { src("self_attn.q_proj.weight"), src("self_attn.k_proj.weight"),
                                src("self_attn.v_proj.weight") }, RAD_BF16, { kQkv, D });
    L.qkvb = cat("qkv.bias", { src("self_attn.q_proj.bias"), src("self_attn.k_proj.bias"),
                               src("self_attn.v_proj.bias") }, RAD_BF16, { kQkv });
    L.o = w("o.weight", "self_attn.o_proj.weight", RAD_BF16, { D, kQd });
    L.gu = cat("gate_up.weight", { src("mlp.gate_proj.weight"), src("mlp.up_proj.weight") },
               RAD_BF16, { 2 * kFf, D });
    L.down = w("down.weight", "mlp.down_proj.weight", RAD_BF16, { D, kFf });
    return L.n1 && L.n2 && L.qkv && L.qkvb && L.o && L.gu && L.down ? RAD_OK : RAD_E_INVAL;
}

/* ================================================================== the talker */
static int declare_talker(RadBuilder* b, const RadBuildCtx* ctx, Model& m) {
    Geom& g = m.g;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, D = kD, qd = kQd;
    {
        RadKVGroupDecl kdcl{};
        kdcl.kind = RAD_KV_FULL;
        kdcl.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
        kdcl.n_head_kv = kKvHeads;
        kdcl.head_dim = kHd;
        m.kv = rad_decl_kv_group(b, nm.f("kv_lm"), &kdcl);
        if (!m.kv) return RAD_E_INVAL;
        for (int64_t l = 0; l < g.n_layer; ++l) RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv));
        g.kv_dtype = rad_dtype_name(kdcl.dtype);
    }
    const int64_t V = g.n_vocab_all;
    m.w_tok = W(b, nm, "lm.tok.weight", "model.model.embed_tokens.weight", RAD_BF16, { V, D },
                kGrpLm);
    m.w_tokmap = W(b, nm, "lm.tok_zero", "ming.tok_zero", RAD_I32, { V }, kGrpLm);
    m.w_rope = W(b, nm, "lm.rope", "ming.rope", RAD_F32, { 4096, kHd }, kGrpLm);
    m.w_norm = W(b, nm, "lm.norm.weight", "model.model.norm.weight", RAD_F32, { D }, kGrpLm);
    if (!m.w_tok || !m.w_tokmap || !m.w_rope || !m.w_norm) return RAD_E_INVAL;

    m.b_ids = decl_b(b, nm.f("lm.ids"), RAD_I32, { T });
    m.b_x = decl_b(b, nm.f("lm.x"), RAD_BF16, { T, D });
    m.b_h = decl_b(b, nm.f("lm.h"), RAD_BF16, { T, D });
    m.b_qkv = decl_b(b, nm.f("lm.qkv"), RAD_BF16, { T, kQkv });
    m.b_attn = decl_b(b, nm.f("lm.attn"), RAD_BF16, { T, qd });
    m.b_h2 = decl_b(b, nm.f("lm.h2"), RAD_BF16, { T, D });
    m.b_gu = decl_b(b, nm.f("lm.gu"), RAD_BF16, { T, 2 * kFf });
    m.b_ff = decl_b(b, nm.f("lm.ff"), RAD_BF16, { T, kFf });

    /* The speaker slot's <|vision_pad|> maps to -1, which embeds as zeros. */
    m.op_map = rw(b, RAD_OP(b, "token_map",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_vocab", V)),
                            RAD_WEIGHTS(m.w_tokmap)),
                  {}, { m.b_ids });
    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", D),
                                         RAD_INT("n_vocab", V), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(m.w_tok)),
                    { m.b_ids }, { m.b_x });

    m.lm.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        LmLayer& L = m.lm[(size_t)l];
        const int li = (int)l, grp = kGrpLm + 1 + li;
        auto src = [&](const char* s) { return nm.ckpt("model.model.layers.%d.%s", li, s); };
        auto dn = [&](const char* s) { return nm.f("lm.%d.%s", li, s); };
        RAD_ARCH_TRY(lm_weights(b, L, src, dn, grp));
        if (l == 0) L.op_n1 = norm_op(b, T, D, L.n1, m.b_x, m.b_h);   /* later ones: op_anx */
        L.op_qkv = bias_op(b, T, kQkv, D, L.qkv, L.qkvb, m.b_h, m.b_qkv);
        L.op_rope = rope_op(b, T, m.b_qkv, 0);
        L.op_kv = rw(b, RAD_OP(b, "kv_store",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd),
                                          RAD_INT("n_head_kv", kKvHeads),
                                          RAD_INT("block_size", RAD_KV_BLOCK),
                                          RAD_STR("kv_dtype", g.kv_dtype)),
                               RAD_NOWEIGHTS),
                     { m.b_qkv }, {});
        /* Causal over the cache, a prompt's rows and a frame's one row alike. */
        L.op_attn = rw(b, RAD_OP(b, "attn_paged",
                                 RAD_PARAMS(RAD_RANGE("q_len", 1, T), RAD_INT("head_dim", kHd),
                                            RAD_INT("gqa", kHeads / kKvHeads), RAD_INT("causal", 1),
                                            RAD_INT("window", 0), RAD_INT("n_head", kHeads),
                                            RAD_INT("block_size", RAD_KV_BLOCK),
                                            RAD_INT("max_seqs", g.max_seqs),
                                            RAD_INT("max_ctx", g.max_ctx),
                                            RAD_STR("q_dtype", "bf16"),
                                            RAD_STR("kv_dtype", g.kv_dtype)),
                                 RAD_NOWEIGHTS),
                       { m.b_qkv }, { m.b_attn });
        L.op_o = gemm_op(b, T, D, qd, L.o, m.b_attn, m.b_h2);
        L.op_an2 = add_norm_op(b, T, D, L.n2, m.b_x, m.b_h2, m.b_h);
        L.op_gu = gemm_op(b, T, 2 * kFf, D, L.gu, m.b_h, m.b_gu);
        L.op_act = rows_op(b, "silu_mul", T, kFf, { m.b_gu }, { m.b_ff });
        L.op_down = gemm_op(b, T, D, kFf, L.down, m.b_ff, m.b_h2);
        if ((l == 0 && !L.op_n1) || !L.op_qkv || !L.op_rope || !L.op_kv || !L.op_attn ||
            !L.op_o || !L.op_an2 || !L.op_gu || !L.op_act || !L.op_down)
            return RAD_E_INVAL;
    }
    /* The residual add after each FFN and the next layer's input norm as one launch; the last
     * layer's sum feeds the lane gather plain. */
    for (int64_t l = 0; l < g.n_layer; ++l) {
        LmLayer& L = m.lm[(size_t)l];
        if (l + 1 < g.n_layer) {
            L.op_anx = add_norm_op(b, T, D, m.lm[(size_t)l + 1].n1, m.b_x, m.b_h2, m.b_h);
            if (!L.op_anx) return RAD_E_INVAL;
        } else {
            L.op_add2 = add_op(b, T, D, m.b_x, m.b_h2, m.b_x);
            if (!L.op_add2) return RAD_E_INVAL;
        }
    }
    /* The last row of each sequence, normed, into its lane. */
    const int64_t Lx = m.lanes;
    m.b_plane = pb(b, nm, "lm.plane", RAD_BF16, { Lx, D });
    m.b_last = pb(b, nm, "lm.last", RAD_BF16, { Lx, D });
    m.b_hid = pb(b, nm, "lane.hid", RAD_BF16, { Lx, D });
    m.op_plast = rows_op(b, "gather_rows", Lx, D, { m.b_x }, { m.b_plane });
    m.op_pnorm = norm_op(b, Lx, D, m.w_norm, m.b_plane, m.b_last);
    m.op_pstore = rows_op(b, "scatter_rows", Lx, D, { m.b_last }, { m.b_hid });
    return m.op_map && m.op_embed && m.op_plast && m.op_pnorm && m.op_pstore ? RAD_OK
                                                                            : RAD_E_INVAL;
}

/* ================================================================== the DiT stacks */
/* `rows` rows in sequences of `seq`, the stack's buffers the frame's shared ones. */
static int declare_stack(RadBuilder* b, Model& m, Stack& s, const char* dn, const char* pre,
                         int64_t rows, int64_t seq, int64_t out, int grp0) {
    Names& nm = m.nm;
    s.rows = rows;
    s.seq = seq;
    const int64_t D = kDd;
    s.blk.resize(8);
    for (int i = 0; i < 8; ++i) {
        Block& B = s.blk[(size_t)i];
        const int grp = grp0 + 1 + i;
        auto src = [&](const char* t) { return nm.ckpt("%s.blocks.%d.%s", pre, i, t); };
        auto d = [&](const char* t) { return nm.f("%s.%d.%s", dn, i, t); };
        auto w = [&](const char* dd, const char* ss, uint32_t dt, std::initializer_list<int64_t> sh) {
            return wcopy(b, d(dd), src(ss), dt, sh, RAD_ACCESS_PER_TOKEN, grp);
        };
        B.n1 = w("n1.weight", "norm1.weight", RAD_F32, { D });
        B.n2 = w("n2.weight", "norm2.weight", RAD_F32, { D });
        /* q, k and v as one [q | k | v] projection, concatenated at convert. */
        auto cat = [&](const char* dd, const char* part, std::initializer_list<int64_t> sh) {
            char p[3][32];
            for (int j = 0; j < 3; ++j)
                std::snprintf(p[j], sizeof p[j], "attn.to_%c.%s", "qkv"[j], part);
            if (map_concat(b, d(dd), { src(p[0]), src(p[1]), src(p[2]) }) < 0) return (rad_weight)0;
            return decl_w(b, d(dd), RAD_BF16, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                          grp_layer(grp));
        };
        B.qkv = cat("qkv.weight", "weight", { 3 * D, D });
        B.qkvb = cat("qkv.bias", "bias", { 3 * D });
        B.o = w("o.weight", "attn.to_out.0.weight", RAD_BF16, { D, D });
        B.ob = w("o.bias", "attn.to_out.0.bias", RAD_BF16, { D });
        B.f0 = w("ff0.weight", "mlp.ff.0.0.weight", RAD_BF16, { kDFf, D });
        B.f0b = w("ff0.bias", "mlp.ff.0.0.bias", RAD_BF16, { kDFf });
        B.f2 = w("ff2.weight", "mlp.ff.2.weight", RAD_BF16, { D, kDFf });
        B.f2b = w("ff2.bias", "mlp.ff.2.bias", RAD_BF16, { D });
        if (!B.n1 || !B.n2 || !B.qkv || !B.qkvb || !B.o || !B.ob || !B.f0 || !B.f0b || !B.f2 ||
            !B.f2b)
            return RAD_E_INVAL;
        B.op_n1 = norm_op(b, rows, D, B.n1, m.b_sx, m.b_sh);
        B.op_qkv = bias_op(b, rows, 3 * D, D, B.qkv, B.qkvb, m.b_sh, m.b_sqkv);
        /* x_transformers' rotary on q and k, then attention within each entry, one launch. */
        B.op_attn = rw(b, RAD_OP(b, "attn_dense_rope",
                                 RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", kHd),
                                            RAD_INT("n_head", kDHeads), RAD_INT("rot", kHd),
                                            RAD_STR("mode", "gptj"), RAD_STR("dtype", "bf16"),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)kHd)),
                                            RAD_INT("max_seqlen", seq)),
                                 RAD_NOWEIGHTS),
                       { m.b_sqkv }, { m.b_sa });
        /* x + attn(...) and x + mlp(...): the residual in the projections' store, each sum
         * rounded once as the reference's bf16 adds are. */
        B.op_o = bias_op(b, rows, D, D, B.o, B.ob, m.b_sa, m.b_sx, nullptr, true);
        B.op_n2 = norm_op(b, rows, D, B.n2, m.b_sx, m.b_sh);
        B.op_f0 = bias_op(b, rows, kDFf, D, B.f0, B.f0b, m.b_sh, m.b_sff, "gelu_tanh");
        B.op_f2 = bias_op(b, rows, D, kDFf, B.f2, B.f2b, m.b_sff, m.b_sx, nullptr, true);
        if (!B.op_n1 || !B.op_qkv || !B.op_attn || !B.op_o || !B.op_n2 ||
            !B.op_f0 || !B.op_f2)
            return RAD_E_INVAL;
    }
    const int64_t E = rows / seq;   /* entries */
    s.nf = wcopy(b, nm.f("%s.final.norm.weight", dn), nm.ckpt("%s.final_layer.norm_final.weight", pre),
                 RAD_F32, { D }, RAD_ACCESS_PER_TOKEN, grp0);
    s.lin = wcopy(b, nm.f("%s.final.weight", dn), nm.ckpt("%s.final_layer.linear.weight", pre),
                  RAD_BF16, { out, D }, RAD_ACCESS_PER_TOKEN, grp0);
    s.linb = wcopy(b, nm.f("%s.final.bias", dn), nm.ckpt("%s.final_layer.linear.bias", pre),
                   RAD_BF16, { out }, RAD_ACCESS_PER_TOKEN, grp0);
    s.xe = wcopy(b, nm.f("%s.x_embed.weight", dn), nm.ckpt("%s.x_embedder.weight", pre), RAD_BF16,
                 { D, kLat }, RAD_ACCESS_PER_TOKEN, grp0);
    s.xeb = wcopy(b, nm.f("%s.x_embed.bias", dn), nm.ckpt("%s.x_embedder.bias", pre), RAD_BF16,
                  { D }, RAD_ACCESS_PER_TOKEN, grp0);
    if (!s.nf || !s.lin || !s.linb || !s.xe || !s.xeb) return RAD_E_INVAL;
    s.cu = pb(b, nm, nm.ckpt("%s.cu", dn), RAD_I32, { E + 1 });
    s.pos = pb(b, nm, nm.ckpt("%s.pos", dn), RAD_I32, { rows });
    s.last = pb(b, nm, nm.ckpt("%s.last", dn), RAD_I32, { E });
    s.idx = pb(b, nm, nm.ckpt("%s.idx", dn), RAD_I32, { rows });
    s.op_cu = iota_op(b, E + 1, 0, seq, s.cu);
    s.op_pos = rw(b, RAD_OP(b, "iota",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("start", 0),
                                       RAD_INT("step", 1), RAD_INT("period", seq)),
                            RAD_NOWEIGHTS),
                  {}, { s.pos });
    /* The row each entry's output is read from: the flow head's latent row (its last), the
     * aggregator's cls row (its first). */
    s.op_last = iota_op(b, E, seq == 3 ? 2 : 0, seq, s.last);
    s.op_gl = rows_op(b, "gather_rows", E, D, { m.b_sx, s.last }, { m.b_dl });
    s.op_nf = norm_op(b, E, D, s.nf, m.b_dl, m.b_dn);
    if (!s.cu || !s.pos || !s.last || !s.idx || !s.op_cu || !s.op_pos || !s.op_last || !s.op_gl ||
        !s.op_nf)
        return RAD_E_INVAL;
    for (const Block& B : s.blk) {
        const rad_buf rd[] = { s.cu, s.pos };
        RAD_ARCH_TRY(rad_op_reads(b, B.op_attn, rd, 2));
    }
    return RAD_OK;
}

static int declare_frame(RadBuilder* b, Model& m) {
    Names& nm = m.nm;
    const int64_t Lx = m.lanes, L2 = 2 * Lx, D = kDd;
    /* ---- lane state */
    m.b_hist = pb(b, nm, "lane.hist", RAD_BF16, { Lx, kLat });
    m.b_noise = pb(b, nm, "lane.noise", RAD_BF16, { Lx * kCap, kLat });
    m.b_lat = pb(b, nm, "lane.latents", RAD_BF16, { Lx * kCap, kLat });
    m.b_ended = pb(b, nm, "lane.ended", RAD_I32, { Lx });
    m.b_status = pb(b, nm, "lane.status", RAD_I32, { Lx });
    m.b_ncu = pb(b, nm, "lane.ncu", RAD_I32, { Lx + 1 });
    m.b_zero = pb(b, nm, "lane.zero", RAD_BF16, { Lx, kLat });
    m.op_ncu = iota_op(b, Lx + 1, 0, kCap, m.b_ncu);
    m.op_randn = rw(b, RAD_OP(b, "randn_lanes",
                              RAD_PARAMS(RAD_RANGE("M", 1, Lx * kCap), RAD_INT("n", kLat),
                                         RAD_INT("stride", kCap), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_ncu, m.b_noise }, { m.b_noise });
    m.op_zero = fill_op(b, Lx, kLat, "bf16", 0.0, m.b_zero);
    m.op_hreset = rows_op(b, "scatter_rows", Lx, kLat, { m.b_zero }, { m.b_hist });

    /* ---- the frame's buffers */
    m.b_c = pb(b, nm, "frame.c", RAD_BF16, { L2, kD });
    m.b_slog = pb(b, nm, "frame.stop", RAD_BF16, { Lx, 2 });
    m.b_cemb = pb(b, nm, "frame.cemb", RAD_BF16, { L2, D });
    m.b_y = pb(b, nm, "frame.y", RAD_BF16, { L2, D });
    m.b_xh = pb(b, nm, "frame.xh", RAD_BF16, { L2, kLat });
    m.b_xe = pb(b, nm, "frame.xe", RAD_BF16, { L2, D });
    /* The stacks' rows: the flow head's 3 an entry, the aggregator's 2 (a reference's latents
     * are entries of it too). */
    const int64_t R = 3 * L2, RB = std::max(R, m.agg_rows), EB = std::max(L2, m.agg_rows / 2);
    m.b_sx = pb(b, nm, "frame.sx", RAD_BF16, { RB, D });
    m.b_sh = pb(b, nm, "frame.sh", RAD_BF16, { RB, D });
    m.b_sqkv = pb(b, nm, "frame.sqkv", RAD_BF16, { RB, 3 * D });
    m.b_sa = pb(b, nm, "frame.sa", RAD_BF16, { RB, D });
    m.b_sff = pb(b, nm, "frame.sff", RAD_BF16, { RB, kDFf });
    m.b_dl = pb(b, nm, "frame.dl", RAD_BF16, { EB, D });
    m.b_dn = pb(b, nm, "frame.dn", RAD_BF16, { EB, D });
    m.b_vel = pb(b, nm, "frame.vel", RAD_BF16, { L2, kLat });
    m.b_vd = pb(b, nm, "frame.vd", RAD_BF16, { Lx, kLat });
    m.b_vg = pb(b, nm, "frame.vg", RAD_BF16, { Lx, kLat });
    m.b_vdt = pb(b, nm, "frame.vdt", RAD_BF16, { Lx, kLat });
    m.b_s = pb(b, nm, "frame.s", RAD_F32, { Lx, 1 });
    m.b_m1 = pb(b, nm, "frame.m1", RAD_F32, { Lx, 1 });
    m.b_sb = pb(b, nm, "frame.sb", RAD_BF16, { Lx, 1 });
    m.b_m1b = pb(b, nm, "frame.m1b", RAD_BF16, { Lx, 1 });
    m.b_nidx = pb(b, nm, "frame.nidx", RAD_I32, { Lx });
    m.b_audio = pb(b, nm, "voc.audio", RAD_F32, { m.vc * kSamplesPerLatent, 1 });
    if (!m.b_hist || !m.b_noise || !m.b_lat || !m.b_ended || !m.b_status || !m.b_ncu ||
        !m.b_zero || !m.b_c || !m.b_slog || !m.b_cemb ||
        !m.b_y || !m.b_xh || !m.b_xe || !m.b_sx || !m.b_sh || !m.b_sqkv ||
        !m.b_sa || !m.b_sff || !m.b_dl || !m.b_dn || !m.b_vel || !m.b_vd || !m.b_vg ||
        !m.b_vdt || !m.b_s || !m.b_m1 || !m.b_sb || !m.b_m1b || !m.b_nidx || !m.b_audio)
        return RAD_E_INVAL;

    /* ---- weights outside the stacks */
    const char* fp = "flowloss.cfm.model";
    m.w_stop = W(b, nm, "head.stop.weight", "stop_head.weight", RAD_BF16, { 2, kD }, kGrpHead);
    m.w_stopb = W(b, nm, "head.stop.bias", "stop_head.bias", RAD_BF16, { 2 }, kGrpHead);
    /* The timestep embedder over the fixed schedule, run once by the converter (ming.temb). */
    m.w_temb = W(b, nm, "dit.temb", "ming.temb", RAD_BF16, { kSteps, D }, kGrpDit);
    m.w_cemb = W(b, nm, "dit.c.weight", nm.ckpt("%s.c_embedder.cond_embedder.weight", fp), RAD_BF16,
                 { D, kD }, kGrpDit);
    m.w_cembb = W(b, nm, "dit.c.bias", nm.ckpt("%s.c_embedder.cond_embedder.bias", fp), RAD_BF16,
                  { D }, kGrpDit);
    m.w_drope = W(b, nm, "dit.rope", "ming.dit_rope", RAD_F32, { 3, kHd }, kGrpDit);
    m.w_dt = W(b, nm, "dit.dt", "ming.dt", RAD_F32, { kSteps }, kGrpDit);
    m.w_cls = W(b, nm, "agg.cls.weight", "linear_proj_audio.word_embedder.weight", RAD_BF16,
                { 1, D }, kGrpAgg);
    if (!m.w_stop || !m.w_stopb || !m.w_temb || !m.w_cemb || !m.w_cembb || !m.w_drope || !m.w_dt || !m.w_cls)
        return RAD_E_INVAL;

    /* ---- 1. the condition: z (by entry) then zeros, and the stop head */
    m.op_czero = fill_op(b, L2, kD, "bf16", 0.0, m.b_c);
    m.op_zgather = rows_op(b, "gather_rows", Lx, kD, { m.b_hid }, { m.b_c });
    m.op_stop = bias_op(b, Lx, 2, kD, m.w_stop, m.w_stopb, m.b_c, m.b_slog);
    m.op_status = rw(b, RAD_OP(b, "stop_status",
                               RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("min_frame", kMinStop),
                                          RAD_INT("cap", kCap)),
                               RAD_NOWEIGHTS),
                     { m.b_slog, m.b_ended, m.b_status }, { m.b_ended, m.b_status });
    /* ---- 2. the conditions' embeddings */
    m.op_cemb = bias_op(b, L2, D, kD, m.w_cemb, m.w_cembb, m.b_c, m.b_cemb);
    /* Upstream's guidance s per entry, from the request's g = s + 1. */
    m.op_m1 = fill_op(b, Lx, 1, "f32", -1.0, m.b_m1);
    m.op_s = add_op(b, Lx, 1, "f32", 0, m.b_m1, m.b_s);
    /* scale_rows reads its scalar in bf16: s rounded there (exact for the default 2 and any
     * guidance of a few bits), -1 exact. */
    m.op_sb = rw(b, RAD_OP(b, "cast",
                           RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", 1), RAD_STR("from", "f32"),
                                      RAD_STR("to", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_s }, { m.b_sb });
    m.op_m1b = fill_op(b, Lx, 1, "bf16", -1.0, m.b_m1b);
    /* ---- 3. the starting noise and the history */
    m.op_xzero = fill_op(b, L2, kLat, "bf16", 0.0, m.b_xh);
    /* nidx = lane * kCap: one op a lane count, a device int_affine's lists being exactly its rows. */
    for (int64_t n = 1; n <= Lx; ++n) {
        std::string src, mul, add;
        for (int64_t j = 0; j < n; ++j) {
            if (j) { src += ' '; mul += ' '; add += ' '; }
            src += std::to_string(j);
            mul += std::to_string(kCap);
            add += "0";
        }
        m.op_nl[n - 1] = rw(b, RAD_OP(b, "int_affine",
                                      RAD_PARAMS(RAD_RANGE("M", n, n), RAD_STR("src", src.c_str()),
                                                 RAD_STR("mul", mul.c_str()),
                                                 RAD_STR("add", add.c_str())),
                                      RAD_NOWEIGHTS),
                            {}, { m.b_nidx });
        if (!m.op_nl[n - 1]) return RAD_E_INVAL;
    }
    m.op_nf = add_op(b, Lx, 1, "i32", m.b_nidx, 0, m.b_nidx);
    m.op_noise = rows_op(b, "gather_rows", Lx, kLat, { m.b_noise, m.b_nidx }, { m.b_xh });
    m.op_hgather = rows_op(b, "gather_rows", Lx, kLat, { m.b_hist }, { m.b_xh });

    /* ---- 4. the flow head: 2 lanes entries of [y, x(history), x(latent)] */
    RAD_ARCH_TRY(declare_stack(b, m, m.dit, "dit", fp, R, 3, kLat, kGrpDit));
    m.dit.op_xe = bias_op(b, L2, D, kLat, m.dit.xe, m.dit.xeb, m.b_xh, m.b_xe);
    {
        std::vector<int64_t> v;
        for (int64_t e = 0; e < L2; ++e) {
            v.push_back(e);                       /* y */
            v.push_back(-1 - (e % Lx));           /* the history */
            v.push_back(-1 - (Lx + e % Lx));      /* the latent */
        }
        m.dit.op_idx = const_op(b, v, m.dit.idx, m.dit.idx);
        m.dit.idx_rows = (int64_t)v.size();
    }
    m.op_y = add_op(b, L2, D, m.b_cemb, 0, m.b_y);   /* + the step's row of dit.temb */
    m.dit.op_asm = rows_op(b, "gather_rows2", R, D, { m.b_y, m.b_xe, m.dit.idx }, { m.b_sx });
    m.dit.op_lin = bias_op(b, L2, kLat, D, m.dit.lin, m.dit.linb, m.b_dn, m.b_vel);
    /* ---- 5. guidance and the Euler step */
    /* d = rd(pred - null): the negation is exact, so bf16(bf16(-null) + pred) is that one rounding. */
    m.op_vd = rw(b, RAD_OP(b, "scale_rows",
                           RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", kLat),
                                      RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_vel, m.b_m1b }, { m.b_vd });
    m.op_vg = rw(b, RAD_OP(b, "scale_rows",
                           RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", kLat),
                                      RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_vd, m.b_sb, m.b_vel }, { m.b_vg });
    m.op_vdt = rw(b, RAD_OP(b, "scale",
                            RAD_PARAMS(RAD_RANGE("M", 1, Lx), RAD_INT("n", kLat),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(m.w_dt)),
                  { m.b_vg }, { m.b_vdt });
    m.op_step = add_op(b, Lx, kLat, m.b_xh, m.b_vdt, m.b_xh);
    /* ---- 6. the latent into the lane */
    m.op_lstore = rows_op(b, "scatter_rows", Lx, kLat, { m.b_xh, m.b_nidx }, { m.b_lat });
    m.op_hstore = rows_op(b, "scatter_rows", Lx, kLat, { m.b_xh }, { m.b_hist });

    /* ---- 7. the aggregator: lanes entries of [cls, x(latent)], row 0 the talker's next input */
    RAD_ARCH_TRY(declare_stack(b, m, m.agg, "agg", "linear_proj_audio", m.agg_rows, 2, kD,
                               kGrpAgg));
    m.agg.op_xe = bias_op(b, Lx, D, kLat, m.agg.xe, m.agg.xeb, m.b_xh, m.b_xe);
    {
        /* Entry e is [cls, latent e]; a frame's lanes are a reference's first entries. */
        std::vector<int64_t> v;
        for (int64_t e = 0; e < Lx; ++e) {
            v.push_back(0);
            v.push_back(-1 - e);
        }
        m.agg.op_idx = const_op(b, v, m.agg.idx, m.agg.idx);
        m.agg.idx_rows = (int64_t)v.size();
    }
    m.agg.op_asm = rows_op(b, "gather_rows2", 2 * Lx, D, { m.b_xe, m.agg.idx }, { m.b_sx });
    m.agg.op_lin = bias_op(b, Lx, kD, D, m.agg.lin, m.agg.linb, m.b_dn, m.b_x);
    if (m.clone) {
        /* A reference's latents: [cls, latent] each, laid out as [latents, 2 D] rows and read
         * back as 2 rows each; row 0 into the prompt row it is. */
        m.b_plat = pb(b, nm, "ref.latents", RAD_BF16, { kRefLat, kLat });
        m.b_pxe = pb(b, nm, "ref.xe", RAD_BF16, { kRefLat, D });
        m.b_pc = pb(b, nm, "ref.agg_in", RAD_BF16, { kRefLat, 2 * D });
        m.b_pzero = pb(b, nm, "ref.agg_zero", RAD_I32, { kRefLat });
        m.op_pxe = bias_op(b, kRefLat, D, kLat, m.agg.xe, m.agg.xeb, m.b_plat, m.b_pxe);
        m.op_pzero = rad::arch::iota_op(b, kRefLat, 0, 0, m.b_pzero);
        m.op_pcls = rows_op(b, "gather_rows", kRefLat, D, { m.b_pzero }, { m.b_pc });
        m.op_pxc = cast_op(b, kRefLat, D, "bf16", "bf16", m.b_pxe, m.b_pc);
        m.op_pasm = cast_op(b, 2 * kRefLat, D, "bf16", "bf16", m.b_pc, m.b_sx);
        m.op_plin = bias_op(b, kRefLat, kD, D, m.agg.lin, m.agg.linb, m.b_dn, m.b_x);
        m.op_hclone = rows_op(b, "scatter_rows", Lx, kLat, { m.b_plat }, { m.b_hist });
        if (!m.b_plat || !m.b_pxe || !m.b_pc || !m.b_pzero || !m.op_pxe || !m.op_pzero ||
            !m.op_pcls || !m.op_pxc || !m.op_pasm || !m.op_plin || !m.op_hclone)
            return RAD_E_INVAL;
    }

    return m.op_czero && m.op_zgather && m.op_stop && m.op_status && m.op_cemb && m.op_m1 &&
                   m.op_s && m.op_sb && m.op_m1b && m.op_xzero &&
                   m.op_nf && m.op_noise && m.op_hgather && m.dit.op_xe && m.dit.op_idx &&
                   m.op_y && m.dit.op_asm && m.dit.op_lin && m.op_vd && m.op_vg && m.op_vdt &&
                   m.op_step && m.op_lstore && m.op_hstore && m.agg.op_xe && m.agg.op_idx &&
                   m.agg.op_asm && m.agg.op_lin && m.op_ncu && m.op_randn &&
                   m.op_zero && m.op_hreset
               ? RAD_OK
               : RAD_E_INVAL;
}

/* ================================================================== the vocoder */
/* An iota over `rows` entries: start + (i % period) step. */
static rad_op iota_op(RadBuilder* b, int64_t rows, int64_t period, rad_buf y) {
    return rw(b, RAD_OP(b, "iota",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("start", 0), RAD_INT("step", 1),
                                   RAD_INT("period", period)),
                        RAD_NOWEIGHTS),
              {}, { y });
}

static int declare_vocoder(RadBuilder* b, Model& m) {
    Names& nm = m.nm;
    const int64_t Lx = m.lanes, D = kD, qd = kQd;
    const int64_t nl = kDecLayers;
    /* A pass's rows: the chunk's 4 a latent and the 2 its lookahead's interpolation completes;
     * the head reads the previous pass's last 4 again (their frames overlap the chunk's). */
    const int64_t KR = 4 * m.vc + 2, HR = KR + 4, UP = m.vc + 2;
    m.kv_bs = rad_kv_block_size(b, m.kv);
    if (m.kv_bs <= 0) return RAD_E_INVAL;
    /* The ring holds the window, a 16-key tile below it and the pass's rows, at block grain. */
    m.kv_rb = (kDecWin - 1 + 15 + KR + m.kv_bs - 1) / m.kv_bs + 1;
    const int64_t nblk = m.kv_nblk = (kDecRows + 2 + m.kv_bs - 1) / m.kv_bs;

    m.w_fc1 = W(b, nm, "voc.fc1.weight", "audio.decoder.fc1.weight", RAD_BF16, { D, kLat },
                kGrpVoc);
    m.w_fc1b = W(b, nm, "voc.fc1.bias", "audio.decoder.fc1.bias", RAD_BF16, { D }, kGrpVoc);
    m.w_dnorm = W(b, nm, "voc.norm.weight", "audio.decoder.decoder.norm.weight", RAD_F32, { D },
                  kGrpVoc);
    m.w_head = W(b, nm, "voc.head.weight", "audio.decoder.head.out.weight", RAD_BF16,
                 { 2 * kBins, D }, kGrpVoc);
    m.w_headb = W(b, nm, "voc.head.bias", "audio.decoder.head.out.bias", RAD_BF16, { 2 * kBins },
                  kGrpVoc);
    m.w_win = W(b, nm, "voc.window", "audio.decoder.head.istft.window", RAD_F32, { kFft },
                kGrpVoc);
    if (!m.w_fc1 || !m.w_fc1b || !m.w_dnorm || !m.w_head || !m.w_headb || !m.w_win)
        return RAD_E_INVAL;

    m.b_rowtab = pb(b, nm, "voc.rowtab", RAD_I32, { kDecRows + 2 });
    m.b_slot = pb(b, nm, "voc.slot", RAD_I32, { kDecRows + 2 });
    m.b_btab = pb(b, nm, "voc.btab", RAD_I32, { 1, nblk });
    m.b_geom = pb(b, nm, "voc.geom", RAD_I32, { UP * 5 });
    m.b_dkv = pb(b, nm, "voc.kv", RAD_BF16, { Lx * nl * m.kv_rb, kKvHeads, m.kv_bs, 2 * kHd });
    /* The head's input: the pass's normed rows after the previous pass's last 4, which a lane
     * keeps (its tail) between passes. */
    m.b_dhid = decl_b(b, nm.f("voc.hid"), RAD_BF16, { HR, D });
    m.b_dtail = pb(b, nm, "voc.hid_tail", RAD_BF16, { Lx * 4, D });
    m.b_vfc = decl_b(b, nm.f("voc.fc"), RAD_BF16, { UP, D });
    m.b_vfc32 = decl_b(b, nm.f("voc.fc32"), RAD_F32, { UP, D });
    m.b_vup = decl_b(b, nm.f("voc.up"), RAD_F32, { 4 * UP, D });
    m.b_vh = decl_b(b, nm.f("voc.h"), RAD_BF16, { KR, D });
    m.b_vqkv = decl_b(b, nm.f("voc.qkv"), RAD_BF16, { KR, kQkv });
    m.b_vattn = decl_b(b, nm.f("voc.attn"), RAD_BF16, { KR, qd });
    m.b_vo = decl_b(b, nm.f("voc.o"), RAD_BF16, { KR, D });
    m.b_vgu = decl_b(b, nm.f("voc.gu"), RAD_BF16, { KR, 2 * kFf });
    m.b_vff = decl_b(b, nm.f("voc.ff"), RAD_BF16, { KR, kFf });
    m.b_vspec = decl_b(b, nm.f("voc.spec"), RAD_BF16, { HR, 2 * kBins });
    m.b_vpol = decl_b(b, nm.f("voc.pol"), RAD_F32, { HR, 2 * kBins });
    m.b_vfr = decl_b(b, nm.f("voc.frames"), RAD_F32, { HR, kFft });

    m.op_rowtab = iota_op(b, kDecRows + 2, kDecRows + 2, m.b_rowtab);
    m.op_slot = iota_op(b, kDecRows + 2, m.kv_rb * m.kv_bs, m.b_slot);
    m.op_btab = iota_op(b, nblk, m.kv_rb, m.b_btab);
    {
        /* resize_bilinear's (T, h, w, H, W) for an upsample of u latents, row u - 1. */
        std::vector<int64_t> v;
        for (int64_t u = 1; u <= UP; ++u)
            for (int64_t x : { (int64_t)1, u, (int64_t)1, 4 * u, (int64_t)1 }) v.push_back(x);
        m.op_geom = const_op(b, v, m.b_geom, m.b_geom);
    }
    m.op_vfc = bias_op(b, UP, D, kLat, m.w_fc1, m.w_fc1b, m.b_lat, m.b_vfc);
    m.op_vcast = cast_op(b, UP, D, "bf16", "f32", m.b_vfc, m.b_vfc32);
    m.op_vup = rw(b, RAD_OP(b, "resize_bilinear",
                            RAD_PARAMS(RAD_RANGE("M", 1, 4 * UP), RAD_INT("n", D),
                                       RAD_STR("dtype", "f32")),
                            RAD_NOWEIGHTS),
                  { m.b_vfc32, m.b_geom }, { m.b_vup });

    m.dec.resize((size_t)nl);
    for (int64_t l = 0; l < nl; ++l) {
        LmLayer& L = m.dec[(size_t)l];
        const int li = (int)l, grp = kGrpVoc + 1 + li;
        auto src = [&](const char* s) {
            return nm.ckpt("audio.decoder.decoder.layers.%d.%s", li, s);
        };
        auto dn = [&](const char* s) { return nm.f("voc.%d.%s", li, s); };
        RAD_ARCH_TRY(lm_weights(b, L, src, dn, grp));
        /* Upstream's residual is f32 (the upsample's output); each norm's f32 product is rounded
         * once into the bf16 projections, and each bf16 output added into the f32 stream
         * (add_f32 reads it as bf16 and widens it exactly, with no cast between). */
        L.op_n1 = norm_op(b, KR, D, L.n1, m.b_vup, m.b_vh);
        L.op_qkv = bias_op(b, KR, kQkv, D, L.qkv, L.qkvb, m.b_vh, m.b_vqkv);
        L.op_rope = rope_op(b, KR, m.b_vqkv, m.b_rowtab);
        L.op_kv = rw(b, RAD_OP(b, "kv_store",
                               RAD_PARAMS(RAD_RANGE("M", 1, KR), RAD_INT("head_dim", kHd),
                                          RAD_INT("n_head_kv", kKvHeads),
                                          RAD_INT("block_size", m.kv_bs),
                                          RAD_STR("kv_dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.b_vqkv, m.b_slot }, { m.b_dkv });
        L.op_attn = rw(b, RAD_OP(b, "attn_paged",
                                 RAD_PARAMS(RAD_RANGE("q_len", 1, KR), RAD_INT("head_dim", kHd),
                                            RAD_INT("gqa", kHeads / kKvHeads), RAD_INT("causal", 1),
                                            RAD_INT("window", kDecWin), RAD_INT("n_head", kHeads),
                                            RAD_INT("block_size", m.kv_bs),
                                            RAD_INT("max_seqs", 1),
                                            RAD_INT("max_ctx", nblk * m.kv_bs),
                                            RAD_STR("q_dtype", "bf16"),
                                            RAD_STR("kv_dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_vqkv, m.b_dkv, m.b_btab, m.b_rowtab }, { m.b_vattn });
        L.op_o = gemm_op(b, KR, D, qd, L.o, m.b_vattn, m.b_vo);
        L.op_add1 = add_op(b, KR, D, "f32", m.b_vup, m.b_vo, m.b_vup);
        L.op_n2 = norm_op(b, KR, D, L.n2, m.b_vup, m.b_vh);
        L.op_gu = gemm_op(b, KR, 2 * kFf, D, L.gu, m.b_vh, m.b_vgu);
        L.op_act = rows_op(b, "silu_mul", KR, kFf, { m.b_vgu }, { m.b_vff });
        L.op_down = gemm_op(b, KR, D, kFf, L.down, m.b_vff, m.b_vo);
        L.op_add2 = add_op(b, KR, D, "f32", m.b_vup, m.b_vo, m.b_vup);
        if (!L.op_n1 || !L.op_qkv || !L.op_rope || !L.op_kv ||
            !L.op_attn || !L.op_o || !L.op_add1 || !L.op_n2 || !L.op_gu ||
            !L.op_act || !L.op_down || !L.op_add2)
            return RAD_E_INVAL;
    }
    m.op_vtin = cast_op(b, 4, D, "bf16", "bf16", m.b_dtail, m.b_dhid);
    m.op_vnorm = norm_op(b, KR, D, m.w_dnorm, m.b_vup, m.b_dhid);
    m.op_vhead = bias_op(b, HR, 2 * kBins, D, m.w_head, m.w_headb, m.b_dhid, m.b_vspec);
    m.op_vtout = cast_op(b, 4, D, "bf16", "bf16", m.b_dhid, m.b_dtail);
    m.op_vpolar = rw(b, RAD_OP(b, "spec_polar",
                               RAD_PARAMS(RAD_RANGE("M", 1, HR), RAD_INT("n", kBins),
                                          RAD_STR("dtype", "bf16"), RAD_F64("clip", 100.0)),
                               RAD_NOWEIGHTS),
                     { m.b_vspec }, { m.b_vpol });
    /* Each row's frame: irfft (torch's backward norm) times the window. */
    m.op_virfft = rw(b, RAD_OP(b, "irfft",
                               RAD_PARAMS(RAD_RANGE("M", 1, HR), RAD_INT("n_fft", kFft)),
                               RAD_WEIGHTS(m.w_win)),
                     { m.b_vpol }, { m.b_vfr });
    /* The first chunk's samples start at "same" padding's (n_fft - hop) / 2 into its first row;
     * a later chunk's rows start two hops before its first latent's. */
    for (int i = 0; i < 2; ++i)
        m.op_vola[i] = rw(b, RAD_OP(b, "istft_ola",
                                    RAD_PARAMS(RAD_RANGE("M", 1, m.vc * kSamplesPerLatent),
                                               RAD_INT("n_fft", kFft), RAD_INT("hop", kHop),
                                               RAD_INT("lead", (kFft - kHop) / 2 + 2 * kHop * i)),
                                    RAD_WEIGHTS(m.w_win)),
                          { m.b_vfr }, { m.b_audio });
    return m.op_rowtab && m.op_slot && m.op_btab && m.op_geom && m.op_vfc && m.op_vcast &&
                   m.op_vup && m.op_vtin && m.op_vnorm && m.op_vhead && m.op_vtout &&
                   m.op_vpolar && m.op_virfft &&
                   m.op_vola[0] && m.op_vola[1]
               ? RAD_OK
               : RAD_E_INVAL;
}

/* ================================================================== a reference's encoders */
/* Whether the model carries a reference's encoders: spk_head, the AudioVAE encoder and CAM++
 * (campplus.onnx beside the checkpoint). Without them references are refused. A builder with no
 * model behind it (a test) declares them. Maps the three weights it asks about
 * (declare_reference declares them). */
static const char* const kRefProbe[][2] = {
    { "ref.spk.weight", "spk_head.weight" },
    { "ref.enc.fc2.weight", "audio.encoder.fc2.weight" },
    { "cam.dense.weight", "campplus.xvector.dense.linear.weight" },
};

static bool reference_weights(RadBuilder* b, Names& nm) {
    for (const auto& n : kRefProbe)
        if (map_copy(b, nm.f("%s", n[0]), n[1]) < 0) return false;
    RadEncoding enc{};
    if (rad_weight_encoding(b, nm.f("lm.tok.weight"), &enc, nullptr, nullptr) == RAD_E_NOTFOUND)
        return true;
    for (const auto& n : kRefProbe)
        if (rad_weight_encoding(b, nm.f("%s", n[0]), &enc, nullptr, nullptr) != RAD_OK)
            return false;
    return true;
}

/* A weight reference_weights mapped. */
static rad_weight probed(RadBuilder* b, Names& nm, const char* dn, uint32_t dt,
                         std::initializer_list<int64_t> shape, int group) {
    return decl_w(b, nm.f("%s", dn), dt, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                  grp_layer(group));
}

/* y = list over exactly the list's rows (int_affine reading x[src] where src >= 0). */
static rad_op affine_op(RadBuilder* b, const std::vector<int64_t>& src,
                        const std::vector<int64_t>& mul, const std::vector<int64_t>& add, rad_buf x,
                        rad_buf y) {
    std::string s, m, a;
    for (size_t j = 0; j < src.size(); ++j) {
        if (j) { s += ' '; m += ' '; a += ' '; }
        s += std::to_string(src[j]);
        m += std::to_string(mul[j]);
        a += std::to_string(add[j]);
    }
    const int64_t n = (int64_t)src.size();
    return rw(b, RAD_OP(b, "int_affine",
                        RAD_PARAMS(RAD_RANGE("M", n, n), RAD_STR("src", s.c_str()),
                                   RAD_STR("mul", m.c_str()), RAD_STR("add", a.c_str())),
                        RAD_NOWEIGHTS),
              { x }, { y });
}

static int declare_reference(RadBuilder* b, Model& m) {
    Names& nm = m.nm;
    Ref& r = m.ref;
    const int64_t D = kD, qd = kQd, RE = kEncAggRows;
    const int64_t T = m.g.max_tok, V = m.g.n_vocab_all;
    auto w = [&](const char* dn, const std::string& src, uint32_t dt,
                 std::initializer_list<int64_t> sh, int grp) {
        return wcopy(b, nm.f("%s", dn), src.c_str(), dt, sh, RAD_ACCESS_PER_TOKEN, grp);
    };

    /* ---------------------------------------------------------------- the AudioVAE encoder */
    const std::string ep = "audio.encoder.";
    /* fc1's 882 inputs zero-padded to kHopK. */
    if (map_pad(b, nm.f("ref.enc.fc1.weight"), (ep + "fc1.weight").c_str(), 1, kHopK) < 0)
        return RAD_E_INVAL;
    r.fc1 = decl_w(b, nm.f("ref.enc.fc1.weight"), RAD_BF16, { D, kHopK }, RAD_ACCESS_PER_TOKEN,
                   RAD_SHARD_NONE, grp_layer(kGrpEnc));
    r.fc2 = probed(b, nm, "ref.enc.fc2.weight", RAD_BF16, { D, D }, kGrpEnc);
    r.fc2b = w("ref.enc.fc2.bias", ep + "fc2.bias", RAD_BF16, { D }, kGrpEnc);
    r.enorm = w("ref.enc.norm.weight", ep + "encoder.norm.weight", RAD_F32, { D }, kGrpEnc);
    r.cls = w("ref.enc.cls", ep + "cls_embed", RAD_BF16, { 1, D }, kGrpEnc);
    r.anorm = w("ref.agg.norm.weight", ep + "aggregator.norm.weight", RAD_F32, { D }, kGrpEnc);
    r.fc3 = w("ref.enc.fc3.weight", ep + "fc3.weight", RAD_BF16, { 2 * kLat, D }, kGrpEnc);
    r.fc3b = w("ref.enc.fc3.bias", ep + "fc3.bias", RAD_BF16, { 2 * kLat }, kGrpEnc);
    if (!r.fc1 || !r.fc2 || !r.fc2b || !r.enorm || !r.cls || !r.anorm || !r.fc3 || !r.fc3b)
        return RAD_E_INVAL;
    r.nblk = (RE + m.kv_bs - 1) / m.kv_bs;
    r.b_ef = tb(b, nm, "ref.enc.frames", RAD_BF16, { kEncRows, kHopK });
    r.b_ex = tb(b, nm, "ref.enc.x", RAD_BF16, { RE, D });
    r.b_eh = tb(b, nm, "ref.enc.h", RAD_BF16, { RE, D });
    r.b_eqkv = tb(b, nm, "ref.enc.qkv", RAD_BF16, { RE, kQkv });
    r.b_ea = tb(b, nm, "ref.enc.attn", RAD_BF16, { RE, qd });
    r.b_eh2 = tb(b, nm, "ref.enc.h2", RAD_BF16, { RE, D });
    r.b_egu = tb(b, nm, "ref.enc.gu", RAD_BF16, { RE, 2 * kFf });
    r.b_eff = tb(b, nm, "ref.enc.ff", RAD_BF16, { RE, kFf });
    r.b_ekv = tb(b, nm, "ref.enc.kv", RAD_BF16, { r.nblk, kKvHeads, m.kv_bs, 2 * kHd });
    r.b_ebt = tb(b, nm, "ref.enc.btab", RAD_I32, { 1, r.nblk });
    r.b_ep = tb(b, nm, "ref.enc.patches", RAD_BF16, { kRefLat, 5 * D });
    r.b_ezero = tb(b, nm, "ref.enc.zero", RAD_I32, { kRefLat });
    r.b_esel = tb(b, nm, "ref.enc.sel", RAD_I32, { kRefLat });
    r.b_el = tb(b, nm, "ref.enc.last", RAD_BF16, { kRefLat, D });
    r.b_eln = tb(b, nm, "ref.enc.lastn", RAD_BF16, { kRefLat, D });
    r.b_ems = tb(b, nm, "ref.enc.moments", RAD_BF16, { kRefLat, 2 * kLat });

    r.op_ebt = iota_op(b, r.nblk, r.nblk, r.b_ebt);
    r.op_efill = fill_op(b, kEncRows, kHopK, "bf16", 0.0, r.b_ef);
    r.op_ecast = rw(b, RAD_OP(b, "cast",
                              RAD_PARAMS(RAD_RANGE("M", 1, kEncRows), RAD_INT("n", kHop),
                                         RAD_STR("from", "f32"), RAD_STR("to", "bf16")),
                              RAD_NOWEIGHTS),
                    {}, { r.b_ef });
    r.op_efc1 = gemm_op(b, kEncRows, D, kHopK, r.fc1, r.b_ef, r.b_eh);
    r.op_efc2 = bias_op(b, kEncRows, D, D, r.fc2, r.fc2b, r.b_eh, r.b_ex);
    for (int st = 0; st < 2; ++st) {
        std::vector<LmLayer>& stack = st ? r.agg : r.enc;
        const int64_t nl = st ? kEncAgg : kEncLayers;
        stack.resize((size_t)nl);
        for (int64_t l = 0; l < nl; ++l) {
            LmLayer& L = stack[(size_t)l];
            const int li = (int)l, grp = kGrpEnc + 1 + st * 32 + li;
            const char* sp = st ? "aggregator" : "encoder";
            const char* dp = st ? "ref.agg" : "ref.enc";
            auto src = [&](const char* t) {
                return nm.ckpt("audio.encoder.%s.layers.%d.%s", sp, li, t);
            };
            auto dn = [&](const char* t) { return nm.f("%s.%d.%s", dp, li, t); };
            RAD_ARCH_TRY(lm_weights(b, L, src, dn, grp));
            /* Qwen2 in bf16 (upstream casts the waveform to bf16 first): the residual bf16, causal
             * attention over a window of 65 keys (flash_attention_2's (64, 64)), all the rows of
             * the clip one sequence at positions 0 on. */
            L.op_n1 = norm_op(b, RE, D, L.n1, r.b_ex, r.b_eh);
            L.op_qkv = bias_op(b, RE, kQkv, D, L.qkv, L.qkvb, r.b_eh, r.b_eqkv);
            L.op_rope = rope_op(b, RE, r.b_eqkv, m.b_rowtab);
            L.op_kv = rw(b, RAD_OP(b, "kv_store",
                                   RAD_PARAMS(RAD_RANGE("M", 1, RE), RAD_INT("head_dim", kHd),
                                              RAD_INT("n_head_kv", kKvHeads),
                                              RAD_INT("block_size", m.kv_bs),
                                              RAD_STR("kv_dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                         { r.b_eqkv, m.b_rowtab }, { r.b_ekv });
            L.op_attn = rw(b, RAD_OP(b, "attn_paged",
                                     RAD_PARAMS(RAD_RANGE("q_len", 1, RE), RAD_INT("head_dim", kHd),
                                                RAD_INT("gqa", kHeads / kKvHeads),
                                                RAD_INT("causal", 1), RAD_INT("window", kDecWin),
                                                RAD_INT("n_head", kHeads),
                                                RAD_INT("block_size", m.kv_bs),
                                                RAD_INT("max_seqs", 1),
                                                RAD_INT("max_ctx", r.nblk * m.kv_bs),
                                                RAD_STR("q_dtype", "bf16"),
                                                RAD_STR("kv_dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { r.b_eqkv, r.b_ekv, r.b_ebt, m.b_rowtab }, { r.b_ea });
            L.op_o = gemm_op(b, RE, D, qd, L.o, r.b_ea, r.b_eh2);
            L.op_add1 = add_op(b, RE, D, r.b_ex, r.b_eh2, r.b_ex);
            L.op_n2 = norm_op(b, RE, D, L.n2, r.b_ex, r.b_eh);
            L.op_gu = gemm_op(b, RE, 2 * kFf, D, L.gu, r.b_eh, r.b_egu);
            L.op_act = rows_op(b, "silu_mul", RE, kFf, { r.b_egu }, { r.b_eff });
            L.op_down = gemm_op(b, RE, D, kFf, L.down, r.b_eff, r.b_eh2);
            L.op_add2 = add_op(b, RE, D, r.b_ex, r.b_eh2, r.b_ex);
            if (!L.op_n1 || !L.op_qkv || !L.op_rope || !L.op_kv ||
                !L.op_attn || !L.op_o || !L.op_add1 || !L.op_n2 || !L.op_gu || !L.op_act ||
                !L.op_down || !L.op_add2)
                return RAD_E_INVAL;
        }
    }
    r.op_enorm = norm_op(b, kEncRows, D, r.enorm, r.b_ex, r.b_eh);
    /* Each patch of 4 frames, then the cls row: [latents, 5 D] rows, read back as 5 rows each
     * (copies of contiguous rows at another width). */
    r.op_epf = cast_op(b, kRefLat, 4 * D, "bf16", "bf16", r.b_eh, r.b_ep);
    r.op_ezero = rad::arch::iota_op(b, kRefLat, 0, 0, r.b_ezero);
    r.op_ecls = rows_op(b, "gather_rows", kRefLat, D, { r.b_ezero }, { r.b_ep });
    r.op_eflat = cast_op(b, RE, D, "bf16", "bf16", r.b_ep, r.b_ex);
    r.op_esel = rad::arch::iota_op(b, kRefLat, 4, 5, r.b_esel);
    r.op_eg = rows_op(b, "gather_rows", kRefLat, D, { r.b_ex, r.b_esel }, { r.b_el });
    r.op_eanorm = norm_op(b, kRefLat, D, r.anorm, r.b_el, r.b_eln);
    r.op_efc3 = bias_op(b, kRefLat, 2 * kLat, D, r.fc3, r.fc3b, r.b_eln, r.b_ems);
    /* OobleckDiagonalGaussianDistribution.sample: mean + (softplus(scale) + 1e-4) z, z the
     * request seed's stream 1, element t 64 + d (the lane's frame noise is stream 0). */
    r.op_egs = rw(b, RAD_OP(b, "gauss_sample",
                            RAD_PARAMS(RAD_RANGE("M", 1, kRefLat), RAD_INT("n", kLat),
                                       RAD_INT("stream", 1), RAD_F64("min_std", 1e-4),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { r.b_ems }, { m.b_plat });
    if (!r.b_ef || !r.b_ex || !r.b_eh || !r.b_eqkv || !r.b_ea || !r.b_eh2 ||
        !r.b_egu || !r.b_eff || !r.b_ekv || !r.b_ebt || !r.b_ep || !r.b_ezero || !r.b_esel || !r.b_el ||
        !r.b_eln || !r.b_ems || !r.op_ebt || !r.op_ecast || !r.op_efc1 || !r.op_efc2 ||
        !r.op_enorm || !r.op_efill || !r.op_epf || !r.op_ezero || !r.op_ecls || !r.op_eflat ||
        !r.op_esel || !r.op_eg || !r.op_eanorm ||
        !r.op_efc3 || !r.op_egs)
        return RAD_E_INVAL;

    /* ---------------------------------------------------------------- CAM++ */
    const int64_t TF = kCamFrames, T2 = kCamT2, NS = kCamSegs;
    const std::string cp = "campplus.";
    auto cw = [&](const std::string& dn, const std::string& src, uint32_t dt,
                  std::initializer_list<int64_t> sh) {
        return wcopy(b, nm.f("%s", dn.c_str()), (cp + src).c_str(), dt, sh, RAD_ACCESS_PER_TOKEN,
                     kGrpCam);
    };
    r.rs = W(b, nm, "cam.resample", "ming.resample16k", RAD_F32, { kRsOut, kRsIn, 3 }, kGrpCam);
    r.fbb = W(b, nm, "cam.fbank.basis", "ming.fbank_basis", RAD_F32, { 514, 400 }, kGrpCam);
    r.fbm = W(b, nm, "cam.fbank.mel", "ming.fbank_mel", RAD_F32, { 80, 257 }, kGrpCam);
    r.td = W(b, nm, "cam.tdnn.weight", "ming.cam_tdnn", RAD_BF16, { 128, 320, 5 }, kGrpCam);
    r.tdb = cw("cam.tdnn.bias", "xvector.tdnn.linear.bias", RAD_BF16, { 128 });
    r.dense = probed(b, nm, "cam.dense.weight", RAD_F32, { 192, 1024 }, kGrpCam);
    r.dbs = cw("cam.dense.bn.scale", "xvector.dense.nonlinear.batchnorm.scale", RAD_F32, { 192 });
    r.dbh = cw("cam.dense.bn.shift", "xvector.dense.nonlinear.batchnorm.shift", RAD_F32, { 192 });
    r.spk = probed(b, nm, "ref.spk.weight", RAD_BF16, { D, 192 }, kGrpCam);
    r.spkb = W(b, nm, "ref.spk.bias", "spk_head.bias", RAD_BF16, { D }, kGrpCam);
    r.tokspk = W(b, nm, "lm.tok_spk", "ming.tok_spk", RAD_I32, { V }, kGrpCam);
    if (!r.rs || !r.fbb || !r.fbm || !r.td || !r.tdb || !r.dense || !r.dbs || !r.dbh || !r.spk ||
        !r.spkb || !r.tokspk)
        return RAD_E_INVAL;

    r.b_pair = tb(b, nm, "cam.pairs", RAD_I32, { 6 });
    r.b_scu = tb(b, nm, "cam.segcu", RAD_I32, { NS + 1 });
    r.b_rs = tb(b, nm, "cam.wave16", RAD_F32, { kRsRows, kRsOut });
    r.b_fb32 = tb(b, nm, "cam.fbank32", RAD_F32, { TF, 80 });
    const int64_t fw[9] = { 80, 2560, 1280, 1280, 1280, 640, 640, 640, 320 };
    for (int i = 0; i < 9; ++i) r.fb[i] = tb(b, nm, nm.ckpt("cam.fcm%d", i), RAD_BF16, { TF, fw[i] });
    r.b_cat = tb(b, nm, "cam.cat", RAD_BF16, { T2, 1024 });
    r.b_bn = tb(b, nm, "cam.bn", RAD_BF16, { T2, 1024 });
    r.b_l1 = tb(b, nm, "cam.l1", RAD_BF16, { T2, 128 });
    r.b_loc = tb(b, nm, "cam.local", RAD_BF16, { T2, 32 });
    r.b_gm = tb(b, nm, "cam.gmean", RAD_BF16, { 1, 128 });
    r.b_sm = tb(b, nm, "cam.smean", RAD_BF16, { NS, 128 });
    r.b_sc = tb(b, nm, "cam.ctx", RAD_BF16, { NS, 128 });
    r.b_c1 = tb(b, nm, "cam.c1", RAD_BF16, { NS, 64 });
    r.b_m = tb(b, nm, "cam.mask", RAD_BF16, { NS, 32 });
    r.b_me = tb(b, nm, "cam.maskx", RAD_BF16, { NS * kCamSeg, 32 });
    r.b_cm = tb(b, nm, "cam.out", RAD_BF16, { T2, 32 });
    r.b_t3 = tb(b, nm, "cam.t3", RAD_BF16, { T2, 512 });
    r.b_st = tb(b, nm, "cam.stats", RAD_BF16, { 1, 1024 });
    r.b_st32 = tb(b, nm, "cam.stats32", RAD_F32, { 1, 1024 });
    r.b_e = tb(b, nm, "cam.emb0", RAD_F32, { 1, 192 });
    r.b_e2 = tb(b, nm, "cam.emb32", RAD_F32, { 1, 192 });
    r.b_e3 = tb(b, nm, "cam.emb", RAD_BF16, { 1, 192 });
    r.b_spk = tb(b, nm, "ref.spk", RAD_BF16, { 1, D });
    r.b_tsidx = tb(b, nm, "ref.spk_rows", RAD_I32, { T });
    for (rad_buf x : { r.b_pair, r.b_scu, r.b_rs, r.b_fb32, r.b_cat, r.b_bn, r.b_l1,
                       r.b_loc, r.b_gm, r.b_sm, r.b_sc, r.b_c1, r.b_m, r.b_me, r.b_cm, r.b_t3,
                       r.b_st, r.b_st32, r.b_e, r.b_e2, r.b_e3, r.b_spk, r.b_tsidx })
        if (!x) return RAD_E_INVAL;
    for (rad_buf x : r.fb)
        if (!x) return RAD_E_INVAL;

    /* Sequence bounds from the pass's lengths: x is rowtab's entry n (n itself). [0, n] ... */
    r.op_pair = affine_op(b, { -1, 0 }, { 0, 1 }, { 0, 0 }, m.b_rowtab, r.b_pair);
    /* ... and the 100-row segments of n rows, one op a segment count. */
    for (int64_t S = 1; S <= NS; ++S) {
        std::vector<int64_t> src, mul, add;
        for (int64_t k = 0; k < S; ++k) src.push_back(-1), mul.push_back(0), add.push_back(k * kCamSeg);
        src.push_back(0), mul.push_back(1), add.push_back(0);
        r.op_scu[S - 1] = affine_op(b, src, mul, add, m.b_rowtab, r.b_scu);
        if (!r.op_scu[S - 1]) return RAD_E_INVAL;
    }
    /* The resampler over the clip's rows of 441 (read in place: the clip ends the batch's samples,
     * a hop of zeros after it), Kaldi's fbank with the utterance mean taken off, bf16 from there
     * (the reference runs CAM++ in f32: bf16 keeps its embedding within cosine 0.9999). */
    r.op_rs = rw(b, RAD_OP(b, "conv1d",
                           RAD_PARAMS(RAD_RANGE("M", 1, kRsRows), RAD_INT("cin", kRsIn),
                                      RAD_INT("cout", kRsOut), RAD_INT("k", 3), RAD_INT("dil", 1),
                                      RAD_STR("dtype", "f32")),
                           RAD_WEIGHTS(r.rs)),
                 { r.b_pair }, { r.b_rs });
    r.op_fb = rw(b, RAD_OP(b, "kaldi_fbank",
                           RAD_PARAMS(RAD_RANGE("M", 1, TF), RAD_INT("frame", 400),
                                      RAD_INT("shift", 160), RAD_INT("bins", 257),
                                      RAD_INT("n_mel", 80), RAD_INT("cmn", 1),
                                      RAD_STR("dtype", "f32")),
                           RAD_WEIGHTS(r.fbb, r.fbm)),
                 { r.b_rs }, { r.b_fb32 });
    r.op_fbc = cast_op(b, TF, 80, "f32", "bf16", r.b_fb32, r.fb[0]);
    if (!r.op_pair || !r.op_rs || !r.op_fb || !r.op_fbc) return RAD_E_INVAL;

    /* The FCM: conv1, two residual layers of two blocks (the first halving the frequencies, with
     * a 1x1 shortcut), conv2 halving them again: [T, 80] -> [T, 10 x 32]. A kernel [freq, time]
     * is conv2d's t_last; frequency is its width, stepped by stride_w. */
    auto conv = [&](const std::string& nmw, int x, int y, int64_t W, int64_t cin, int64_t k,
                    int64_t sw) -> int {
        CamStep st;
        st.kind = 'c', st.x = x, st.y = y;
        st.w = cw("cam." + nmw + ".weight", "head." + nmw + ".weight", RAD_BF16, { 32, cin, k, k });
        st.bias = cw("cam." + nmw + ".bias", "head." + nmw + ".bias", RAD_BF16, { 32 });
        if (!st.w || !st.bias) return RAD_E_INVAL;
        st.op = rw(b, RAD_OP(b, "conv2d",
                             RAD_PARAMS(RAD_RANGE("M", 1, TF), RAD_INT("width", W),
                                        RAD_INT("cin", cin), RAD_INT("cout", 32), RAD_INT("kh", k),
                                        RAD_INT("kw", k), RAD_INT("stride", 1),
                                        RAD_INT("pad", k / 2), RAD_INT("stride_w", sw),
                                        RAD_INT("t_last", 1), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(st.w, st.bias)),
                   { r.fb[x], r.b_pair }, { r.fb[y] });
        if (!st.op) return RAD_E_INVAL;
        r.fcm.push_back(st);
        return RAD_OK;
    };
    auto relu = [&](int y) -> int {
        CamStep st;
        st.kind = 'r', st.x = st.y = y;
        st.op = unary(b, "relu", TF, fw[y], r.fb[y], r.fb[y]);
        if (!st.op) return RAD_E_INVAL;
        r.fcm.push_back(st);
        return RAD_OK;
    };
    auto addr = [&](int x, int z, int y) -> int {
        CamStep st;
        st.kind = 'a', st.x = x, st.z = z, st.y = y;
        st.op = add_op(b, TF, fw[y], r.fb[x], r.fb[z], r.fb[y]);
        if (!st.op) return RAD_E_INVAL;
        r.fcm.push_back(st);
        return relu(y);
    };
    /* fb: 0 fbank, 1 [T, 80x32], 2-4 [T, 40x32], 5-7 [T, 20x32], 8 [T, 10x32] */
    RAD_ARCH_TRY(conv("conv1", 0, 1, 80, 1, 3, 1));
    RAD_ARCH_TRY(relu(1));
    RAD_ARCH_TRY(conv("layer1.layer1.0.conv1", 1, 2, 80, 32, 3, 2));
    RAD_ARCH_TRY(relu(2));
    RAD_ARCH_TRY(conv("layer1.layer1.0.conv2", 2, 3, 40, 32, 3, 1));
    RAD_ARCH_TRY(conv("layer1.layer1.0.shortcut.shortcut.0", 1, 4, 80, 32, 1, 2));
    RAD_ARCH_TRY(addr(3, 4, 3));
    RAD_ARCH_TRY(conv("layer1.layer1.1.conv1", 3, 2, 40, 32, 3, 1));
    RAD_ARCH_TRY(relu(2));
    RAD_ARCH_TRY(conv("layer1.layer1.1.conv2", 2, 4, 40, 32, 3, 1));
    RAD_ARCH_TRY(addr(4, 3, 4));
    RAD_ARCH_TRY(conv("layer2.layer2.0.conv1", 4, 5, 40, 32, 3, 2));
    RAD_ARCH_TRY(relu(5));
    RAD_ARCH_TRY(conv("layer2.layer2.0.conv2", 5, 6, 20, 32, 3, 1));
    RAD_ARCH_TRY(conv("layer2.layer2.0.shortcut.shortcut.0", 4, 7, 40, 32, 1, 2));
    RAD_ARCH_TRY(addr(6, 7, 6));
    RAD_ARCH_TRY(conv("layer2.layer2.1.conv1", 6, 5, 20, 32, 3, 1));
    RAD_ARCH_TRY(relu(5));
    RAD_ARCH_TRY(conv("layer2.layer2.1.conv2", 5, 7, 20, 32, 3, 1));
    RAD_ARCH_TRY(addr(7, 6, 7));
    RAD_ARCH_TRY(conv("conv2", 7, 8, 20, 32, 3, 2));
    RAD_ARCH_TRY(relu(8));

    /* The TDNN: k 5, stride 2 (zero padding 2) + relu, into the concatenation's first 128. */
    r.op_td = rw(b, RAD_OP(b, "conv1d",
                           RAD_PARAMS(RAD_RANGE("M", 1, TF), RAD_INT("cin", 320),
                                      RAD_INT("cout", 128), RAD_INT("k", 5), RAD_INT("dil", 1),
                                      RAD_INT("stride", 2), RAD_INT("pad", 2),
                                      RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(r.td, r.tdb)),
                 { r.fb[8], r.b_pair }, { r.b_cat });
    r.op_tdr = unary(b, "relu", T2, 128, r.b_cat, r.b_cat);
    if (!r.op_td || !r.op_tdr) return RAD_E_INVAL;

    const int64_t blocks[3][3] = { { 12, 128, 1 }, { 24, 256, 2 }, { 16, 512, 2 } };
    for (int bi = 0; bi < 3; ++bi) {
        for (int64_t i = 1; i <= blocks[bi][0]; ++i) {
            CamDense L;
            L.C = blocks[bi][1] + 32 * (i - 1);
            const int64_t dil = blocks[bi][2];
            const std::string sp = "xvector.block" + std::to_string(bi + 1) + ".tdnnd" +
                                   std::to_string(i) + ".";
            const std::string dp = "cam.b" + std::to_string(bi + 1) + "." + std::to_string(i) + ".";
            L.bs = cw(dp + "bn.scale", sp + "nonlinear1.batchnorm.scale", RAD_F32, { L.C });
            L.bh = cw(dp + "bn.shift", sp + "nonlinear1.batchnorm.shift", RAD_F32, { L.C });
            L.l1 = cw(dp + "l1.weight", sp + "linear1.weight", RAD_BF16, { 128, L.C });
            L.l1b = cw(dp + "l1.bias", sp + "linear1.bias", RAD_BF16, { 128 });
            L.loc = cw(dp + "local.weight", sp + "cam_layer.linear_local.weight", RAD_BF16,
                       { 32, 128, 3 });
            L.c1 = cw(dp + "c1.weight", sp + "cam_layer.linear1.weight", RAD_BF16, { 64, 128 });
            L.c1b = cw(dp + "c1.bias", sp + "cam_layer.linear1.bias", RAD_BF16, { 64 });
            L.c2 = cw(dp + "c2.weight", sp + "cam_layer.linear2.weight", RAD_BF16, { 32, 64 });
            L.c2b = cw(dp + "c2.bias", sp + "cam_layer.linear2.bias", RAD_BF16, { 32 });
            if (!L.bs || !L.bh || !L.l1 || !L.l1b || !L.loc || !L.c1 || !L.c1b || !L.c2 || !L.c2b)
                return RAD_E_INVAL;
            L.op_bn = rw(b, RAD_OP(b, "chan_stats",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T2), RAD_INT("n", L.C),
                                              RAD_STR("mode", "denorm"), RAD_STR("dtype", "bf16")),
                                   RAD_WEIGHTS(L.bh, L.bs)),
                         { r.b_cat }, { r.b_bn });
            L.op_bnr = unary(b, "relu", T2, L.C, r.b_bn, r.b_bn);
            L.op_l1 = bias_op(b, T2, 128, L.C, L.l1, L.l1b, r.b_bn, r.b_l1);
            L.op_l1r = unary(b, "relu", T2, 128, r.b_l1, r.b_l1);
            L.op_loc = rw(b, RAD_OP(b, "conv1d",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T2), RAD_INT("cin", 128),
                                               RAD_INT("cout", 32), RAD_INT("k", 3),
                                               RAD_INT("dil", dil), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(L.loc)),
                          { r.b_l1, r.b_pair }, { r.b_loc });
            L.op_gm = rows_op(b, "seg_mean", 1, 128, { r.b_l1, r.b_pair }, { r.b_gm });
            L.op_sm = rows_op(b, "seg_mean", NS, 128, { r.b_l1, r.b_scu }, { r.b_sm });
            L.op_ctx = add_op(b, NS, 128, r.b_sm, r.b_gm, r.b_sc);
            L.op_c1 = bias_op(b, NS, 64, 128, L.c1, L.c1b, r.b_sc, r.b_c1);
            L.op_c1r = unary(b, "relu", NS, 64, r.b_c1, r.b_c1);
            L.op_c2 = bias_op(b, NS, 32, 64, L.c2, L.c2b, r.b_c1, r.b_m);
            L.op_c2s = unary(b, "sigmoid", NS, 32, r.b_m, r.b_m);
            /* Each segment's mask over its 100 rows. */
            L.op_exp = rows_op(b, "resample_nearest", NS * kCamSeg, 32, { r.b_m }, { r.b_me });
            L.op_mul = rows_op(b, "mul", T2, 32, { r.b_loc, r.b_me }, { r.b_cm });
            L.op_cat = cast_op(b, T2, 32, "bf16", "bf16", r.b_cm, r.b_cat);
            if (!L.op_bn || !L.op_bnr || !L.op_l1 || !L.op_l1r || !L.op_loc || !L.op_gm ||
                !L.op_sm || !L.op_ctx || !L.op_c1 || !L.op_c1r || !L.op_c2 || !L.op_c2s || !L.op_exp ||
                !L.op_mul || !L.op_cat)
                return RAD_E_INVAL;
            r.dl.push_back(L);
        }
        /* The transit: BN + relu, 1x1 halving the channels (transit3's carries out_nonlinear's
         * BN folded in, then its relu). */
        const int64_t Cf = blocks[bi][1] + 32 * blocks[bi][0], Co = Cf / 2;
        const std::string sp = "xvector.transit" + std::to_string(bi + 1) + ".";
        const std::string dp = "cam.t" + std::to_string(bi + 1) + ".";
        r.tbs[bi] = cw(dp + "bn.scale", sp + "nonlinear.batchnorm.scale", RAD_F32, { Cf });
        r.tbh[bi] = cw(dp + "bn.shift", sp + "nonlinear.batchnorm.shift", RAD_F32, { Cf });
        r.tw[bi] = cw(dp + "weight", sp + "linear.weight", RAD_BF16, { Co, Cf });
        if (!r.tbs[bi] || !r.tbh[bi] || !r.tw[bi]) return RAD_E_INVAL;
        r.op_tbn[bi] = rw(b, RAD_OP(b, "chan_stats",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T2), RAD_INT("n", Cf),
                                               RAD_STR("mode", "denorm"), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(r.tbh[bi], r.tbs[bi])),
                          { r.b_cat }, { r.b_bn });
        r.op_tbr[bi] = unary(b, "relu", T2, Cf, r.b_bn, r.b_bn);
        if (bi < 2) {
            r.op_tl[bi] = gemm_op(b, T2, Co, Cf, r.tw[bi], r.b_bn, r.b_cat);
        } else {
            r.t3b = cw(dp + "bias", sp + "linear.bias", RAD_BF16, { Co });
            if (!r.t3b) return RAD_E_INVAL;
            r.op_tl[bi] = bias_op(b, T2, Co, Cf, r.tw[bi], r.t3b, r.b_bn, r.b_t3);
            r.op_t3r = unary(b, "relu", T2, Co, r.b_t3, r.b_t3);
        }
        if (!r.op_tbn[bi] || !r.op_tbr[bi] || !r.op_tl[bi]) return RAD_E_INVAL;
    }
    /* Statistics pooling (mean, unbiased std), the dense layer and its BN: the embedding; then
     * spk_head into the speaker slot's row of the prompt. The BN has no affine and a small
     * variance: it takes the mean off after scaling, which bf16 would cancel badly, so the dense
     * layer and it run in f32 (the reference's precision). */
    r.op_stats = rows_op(b, "stats_pool", 1, 512, { r.b_t3, r.b_pair }, { r.b_st });
    r.op_st32 = cast_op(b, 1, 1024, "bf16", "f32", r.b_st, r.b_st32);
    r.op_dense = rw(b, RAD_OP(b, "gemm_nt",
                              RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("N", 192),
                                         RAD_INT("K", 1024), RAD_STR("dtype", "f32")),
                              RAD_WEIGHTS(r.dense)),
                    { r.b_st32 }, { r.b_e });
    r.op_dbn = rw(b, RAD_OP(b, "chan_stats",
                            RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 192),
                                       RAD_STR("mode", "denorm"), RAD_STR("dtype", "f32")),
                            RAD_WEIGHTS(r.dbh, r.dbs)),
                  { r.b_e }, { r.b_e2 });
    r.op_e3 = cast_op(b, 1, 192, "f32", "bf16", r.b_e2, r.b_e3);
    r.op_spk = bias_op(b, 1, D, 192, r.spk, r.spkb, r.b_e3, r.b_spk);
    r.op_smap = rw(b, RAD_OP(b, "token_map",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_vocab", V)),
                             RAD_WEIGHTS(r.tokspk)),
                   {}, { r.b_tsidx });
    r.op_sgather = rows_op(b, "gather_rows", T, D, { r.b_spk, r.b_tsidx }, { m.b_h });
    r.op_sadd = add_op(b, T, D, m.b_x, m.b_h, m.b_x);
    return r.op_t3r && r.op_stats && r.op_st32 && r.op_dense && r.op_dbn && r.op_e3 &&
                   r.op_spk && r.op_smap &&
                   r.op_sgather && r.op_sadd
               ? RAD_OK
               : RAD_E_INVAL;
}

/* ================================================================== check_format, declare */
static int check_format(const RadModelMeta* meta) {
    if (rad_meta_geti(meta, "llm_config.hidden_size", 0) != kD ||
        rad_meta_geti(meta, "llm_config.num_attention_heads", 0) != kHeads ||
        rad_meta_geti(meta, "llm_config.num_key_value_heads", 0) != kKvHeads ||
        rad_meta_geti(meta, "llm_config.intermediate_size", 0) != kFf ||
        rad_meta_geti(meta, "ditar_config.hidden_size", 0) != kDd ||
        rad_meta_geti(meta, "ditar_config.depth", 0) != 8 ||
        rad_meta_geti(meta, "aggregator_config.depth", 0) != 8 ||
        rad_meta_geti(meta, "audio_tokenizer_config.patch_size", 0) != 4 ||
        rad_meta_geti(meta, "audio_tokenizer_config.sample_rate", 0) != kSampleRate ||
        rad_meta_geti(meta, "audio_tokenizer_config.dec_kwargs.output_dim", 0) != kHop ||
        rad_meta_geti(meta, "audio_tokenizer_config.dec_kwargs.backbone.hidden_size", 0) != kD ||
        rad_meta_geti(meta, "audio_tokenizer_config.dec_kwargs.backbone.num_hidden_layers", 0) !=
            kDecLayers ||
        rad_meta_geti(meta, "audio_tokenizer_config.dec_kwargs.backbone.sliding_window", 0) !=
            kDecWin - 1) {
        fprintf(stderr, "radiance: ming3tts: not the released Ming-3.0-tts-0.5B layout (a Qwen2.5 "
                        "0.5B talker, an 8-block flow head of 1024, a 44.1 kHz AudioVAE whose "
                        "decoder is 24 layers of 896 with a window of 64)\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(check_format(meta));
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: ming3tts: Ming-3.0-tts is served on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    Geom& g = m.g;
    g.n_layer = rad_meta_geti(meta, "llm_config.num_hidden_layers", 24);
    g.n_vocab_all = rad_meta_geti(meta, "llm_config.vocab_size", 151936);
    g.max_tok = ctx->max_tok;
    g.max_seqs = ctx->max_seqs;
    g.max_ctx = ctx->max_ctx;
    m.lanes = std::min<int64_t>(kMaxLanes, std::max<int64_t>(1, ctx->max_seqs));
    if (g.max_tok < kMaxPrompt) {
        fprintf(stderr, "radiance: ming3tts: a pass carries %lld rows; a prompt needs %lld\n",
                (long long)g.max_tok, (long long)kMaxPrompt);
        return RAD_E_INVAL;
    }

    m.vc = rad_param_geti(meta->options, meta->n_options, "voc-chunk", kVocChunk);
    if (m.vc < 1 || m.vc > kVocChunkMax) {
        fprintf(stderr, "radiance: ming3tts: voc-chunk is %lld; it plays 1 to %lld latents a "
                        "pass\n", (long long)m.vc, (long long)kVocChunkMax);
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(declare_talker(b, ctx, m));
    m.clone = !ctx->shape_probe && reference_weights(b, m.nm);
    m.agg_rows = 2 * (m.clone ? std::max(m.lanes, kRefLat) : m.lanes);
    RAD_ARCH_TRY(declare_frame(b, m));
    RAD_ARCH_TRY(declare_vocoder(b, m));
    if (m.clone) RAD_ARCH_TRY(declare_reference(b, m));

    if (!ctx->shape_probe) {
        RadAudioGenDecl d{};
        d.name = "ming-3.0-tts";
        d.tmpl = kDesign.c_str();
        d.tmpl_plain = kPlain.c_str();
        d.branches = 1;
        d.prompt_whole = 1;
        d.first_frame = 0;
        d.max_prompt = kMaxPrompt;
        d.max_frames = kCap;
        d.frame_rate_num = 25;
        d.frame_rate_den = 2;
        d.lat_num = 1;
        d.lat_den = 1;
        d.samples_per_latent = kSamplesPerLatent;
        d.sample_rate = kSampleRate;
        d.channels = 1;
        d.default_cfg = 3.0;
        d.max_lanes = m.lanes;
        d.status = m.b_status;
        d.audio_out = m.b_audio;
        d.voc_chunk = m.vc;
        d.voc_context = 0;
        d.voc_lookahead = 1;
        /* Upstream's synthesize() reads a passage in fragments of ~24 words (split_text,
         * max_length 24); read whole, the stop head ends most long ones early. */
        d.split_words = 24;
        if (m.clone) {
            d.tmpl_ref = kClone.c_str();
            d.tmpl_ref_instruct = kCloneInstruct.c_str();
            d.ref_rate = kSampleRate;
            d.ref_hop = kSamplesPerLatent;
            d.ref_max_samples = kRefSamples;
            d.ref_max = 1;
            d.ref_pad_left = 1;
        }
        RAD_ARCH_TRY(rad_declare_audio_generator(b, &d));
        RAD_ARCH_TRY(rad_audio_kind(b, RAD_AUDIO_SPEECH));
        /* Upstream voices any `ip` name it is given and ships no list of them (text_prepare). */
        RAD_ARCH_TRY(rad_audio_voices(b, nullptr, 0, 1));
    }
    rad_note(b, "Ming-3.0-tts -- talker %lld layers (%lld heads over %lld KV), flow head and "
                "aggregator 8 blocks of %lld, %lld lanes",
             (long long)g.n_layer, (long long)kHeads, (long long)kKvHeads, (long long)kDd,
             (long long)m.lanes);
    return RAD_OK;
}

/* ================================================================== step */
static void step_talker(RadCtx* c, const RadBatch* batch, const Model& m) {
    const int64_t T = batch->n_tok;
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const RadOperand rope = RAD_W(m.w_rope);
    const RadKVGroupBatch* kvb = kv_batch(batch, m.kv);
    const RadOperand bt = praw2(kvb->block_table, RAD_I32, batch->n_seq, kvb->block_table_pitch);
    const RadOperand bcu = praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1);
    RAD_ISSUE_N(c, m.lm[0].op_n1, T, brows(m.b_x, T), RAD_W(m.lm[0].n1), brows(m.b_h, T));
    const int64_t nl = (int64_t)m.lm.size();
    for (int64_t layer = 0; layer < nl; ++layer) {
        const LmLayer& L = m.lm[(size_t)layer];
        RAD_ISSUE_N(c, L.op_qkv, T, brows(m.b_h, T), RAD_W(L.qkv), RAD_W(L.qkvb), RAD_NONE,
                    brows(m.b_qkv, T));
        RAD_ISSUE_N(c, L.op_rope, T, bcol(m.b_qkv, 0, kQd + kKd, T), rope, pos);
        RAD_ISSUE_N(c, L.op_kv, T, bcol(m.b_qkv, kQd, kKd, T), bcol(m.b_qkv, kQd + kKd, kKd, T),
                    praw(kvb->slot_mapping, RAD_I32, T), kv_cache(m.kv, (int)layer));
        RAD_ISSUE_N(c, L.op_attn, batch->max_q_len, bcol(m.b_qkv, 0, kQd, T),
                    kv_cache(m.kv, (int)layer), bt, praw(kvb->seqused, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE, bcu, brows(m.b_attn, T));
        RAD_ISSUE_N(c, L.op_o, T, brows(m.b_attn, T), RAD_W(L.o), brows(m.b_h2, T));
        RAD_ISSUE_N(c, L.op_an2, T, brows(m.b_x, T), brows(m.b_h2, T), RAD_W(L.n2),
                    brows(m.b_h, T));
        RAD_ISSUE_N(c, L.op_gu, T, brows(m.b_h, T), RAD_W(L.gu), brows(m.b_gu, T));
        RAD_ISSUE_N(c, L.op_act, T, brows(m.b_gu, T), brows(m.b_ff, T));
        RAD_ISSUE_N(c, L.op_down, T, brows(m.b_ff, T), RAD_W(L.down), brows(m.b_h2, T));
        if (layer + 1 < nl)
            RAD_ISSUE_N(c, L.op_anx, T, brows(m.b_x, T), brows(m.b_h2, T),
                        RAD_W(m.lm[(size_t)layer + 1].n1), brows(m.b_h, T));
        else
            RAD_ISSUE_N(c, L.op_add2, T, brows(m.b_x, T), brows(m.b_h2, T), brows(m.b_x, T));
    }
    /* Each sequence's last row, normed, into its lane (slot = lane: one branch). */
    const int64_t S = batch->n_seq;
    const RadAudioGenBatch* A = batch->agen_b;
    RAD_ISSUE_N(c, m.op_plast, S, brows(m.b_x, T), praw(A->last_row, RAD_I32, S),
                brows(m.b_plane, S));
    RAD_ISSUE_N(c, m.op_pnorm, S, brows(m.b_plane, S), RAD_W(m.w_norm), brows(m.b_last, S));
    RAD_ISSUE_N(c, m.op_pstore, S, brows(m.b_last, S), praw(A->slot, RAD_I32, S),
                brows(m.b_hid, m.lanes));
}

static bool step_reference(RadCtx* c, const RadBatch* batch, const Model& m);

static void step_prompt(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t T = batch->n_tok, n = A->n_lane, Lx = m.lanes;
    if (batch->n_seq != n) {
        rad_step_fail(c, "ming3tts: a prompt pass needs one sequence a lane");
        return;
    }
    RAD_ISSUE_N(c, m.op_map, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tokmap),
                brows(m.b_ids, T));
    RAD_ISSUE_N(c, m.op_embed, T, brows(m.b_ids, T), RAD_W(m.w_tok), brows(m.b_x, T));
    if (A->n_ref > 0 && (!m.clone || !step_reference(c, batch, m))) {
        if (!m.clone) rad_step_fail(c, "ming3tts: this model carries no reference encoders");
        return;
    }
    step_talker(c, batch, m);
    /* The lanes' noise streams (a prompt's last pass: `last` is randn_lanes' first-step flag) and
     * an empty history. */
    const RadOperand lanes = praw(A->lane, RAD_I32, n);
    RAD_ISSUE_N(c, m.op_ncu, n + 1, brows(m.b_ncu, n + 1));
    RAD_ISSUE_N(c, m.op_randn, n * kCap, praw(A->last, RAD_I32, n), praw(A->seed, RAD_U32, 2 * n),
                lanes, brows(m.b_ncu, n + 1), brows(m.b_noise, Lx * kCap));
    RAD_ISSUE_N(c, m.op_zero, n, brows(m.b_zero, n));
    RAD_ISSUE_N(c, m.op_hreset, n, brows(m.b_zero, n), lanes, brows(m.b_hist, Lx));
    /* With a reference, upstream's history starts as its last latent. */
    if (A->n_ref > 0) {
        const int64_t nl = A->ref_cu_h[1] / kSamplesPerLatent;
        RAD_ISSUE_N(c, m.op_hclone, 1, brow_slice(m.b_plat, nl - 1, 1, kLat), lanes,
                    brows(m.b_hist, Lx));
    }
}

/* A stack over its fixed rows: the sequence already assembled in b_sx. */
static void step_stack(RadCtx* c, const Model& m, const Stack& s, int64_t R) {
    const int64_t E = R / s.seq;
    const RadOperand cu = brows(s.cu, E + 1), pos = brows(s.pos, R);
    const RadOperand rope = RAD_W(m.w_drope);
    const int64_t D = kDd;
    for (const Block& B : s.blk) {
        RAD_ISSUE_N(c, B.op_n1, R, brows(m.b_sx, R), RAD_W(B.n1), brows(m.b_sh, R));
        RAD_ISSUE_N(c, B.op_qkv, R, brows(m.b_sh, R), RAD_W(B.qkv), RAD_W(B.qkvb), RAD_NONE,
                    brows(m.b_sqkv, R));
        RAD_ISSUE_N(c, B.op_attn, R, bcol(m.b_sqkv, 0, D, R), bcol(m.b_sqkv, D, D, R),
                    bcol(m.b_sqkv, 2 * D, D, R), rope, pos, cu, brows(m.b_sa, R));
        RAD_ISSUE_N(c, B.op_o, R, brows(m.b_sa, R), RAD_W(B.o), RAD_W(B.ob), brows(m.b_sx, R),
                    brows(m.b_sx, R));
        RAD_ISSUE_N(c, B.op_n2, R, brows(m.b_sx, R), RAD_W(B.n2), brows(m.b_sh, R));
        RAD_ISSUE_N(c, B.op_f0, R, brows(m.b_sh, R), RAD_W(B.f0), RAD_W(B.f0b), RAD_NONE,
                    brows(m.b_sff, R));
        RAD_ISSUE_N(c, B.op_f2, R, brows(m.b_sff, R), RAD_W(B.f2), RAD_W(B.f2b), brows(m.b_sx, R),
                    brows(m.b_sx, R));
    }
    RAD_ISSUE_N(c, s.op_last, E, brows(s.last, E));
    RAD_ISSUE_N(c, s.op_gl, E, brows(m.b_sx, R), brows(s.last, E), brows(m.b_dl, E));
    RAD_ISSUE_N(c, s.op_nf, E, brows(m.b_dl, E), RAD_W(s.nf), brows(m.b_dn, E));
}

/* A stack's tables for R rows; the idx table always whole (a device int_affine's lists are its
 * rows). */
static void stack_tables(RadCtx* c, const Stack& s, int64_t R) {
    const int64_t E = R / s.seq, I = s.idx_rows;
    RAD_ISSUE_N(c, s.op_cu, E + 1, brows(s.cu, E + 1));
    RAD_ISSUE_N(c, s.op_pos, R, brows(s.pos, R));
    RAD_ISSUE_N(c, s.op_idx, I, brows(s.idx, I), brows(s.idx, I));
}

/* A reference's encoders, before the talker: the clip's latents into its prompt rows (and the
 * lane's history), its speaker embedding into the speaker slot's row. The clip is padded at its
 * front to whole latents (ref_pad_left), its own samples last. */
static bool step_reference(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const Ref& r = m.ref;
    const int64_t T = batch->n_tok, D = kD;
    if (A->n_ref != 1 || !A->ref_cu_h || !A->ref_len_h || !A->ref_frame_h) {
        rad_step_fail(c, "ming3tts: a prompt carries one reference");
        return false;
    }
    const int64_t P = A->ref_cu_h[1], len = A->ref_len_h[0], nl = P / kSamplesPerLatent;
    int64_t t0 = -1, nf = 0;
    for (int64_t t = 0; t < T; ++t)
        if (A->ref_frame_h[t] >= 0) {
            if (t0 < 0) t0 = t;
            if (A->ref_frame_h[t] != t - t0) t0 = -2;
            ++nf;
        }
    /* torchaudio's resample keeps ceil(160 len / 441) samples; Kaldi frames of 400 every 160. */
    const int64_t R = (len + kRsIn - 1) / kRsIn, N16 = (kRsOut * len + kRsIn - 1) / kRsIn;
    if (P <= 0 || P % kSamplesPerLatent || nl > kRefLat || len <= 0 || len > P || t0 < 0 ||
        nf != nl || t0 + nl > T) {
        rad_step_fail(c, "ming3tts: a reference's frames are not its clip's latents");
        return false;
    }
    if (N16 < 400) {
        rad_step_fail(c, "ming3tts: a reference clip shorter than 25 ms");
        return false;
    }
    const int64_t TF = 1 + (N16 - 400) / 160, T2 = (TF - 1) / 2 + 1;
    const int64_t NS = (T2 + kCamSeg - 1) / kCamSeg;
    const int64_t Te = P / kHop, Ra = 5 * nl;
    auto pair = [&](int k) { return brow_slice(r.b_pair, 2 * k, 2, 1); };
    auto rowtab_at = [&](int64_t n) { return brow_slice(m.b_rowtab, n, 1, 1); };

    RAD_ISSUE_N(c, m.op_rowtab, kDecRows + 2, brows(m.b_rowtab, kDecRows + 2));
    /* ---------------------------------------------------------------- CAM++ */
    RAD_ISSUE_N(c, r.op_pair, 2, rowtab_at(R), pair(0));
    RAD_ISSUE_N(c, r.op_pair, 2, rowtab_at(TF), pair(1));
    RAD_ISSUE_N(c, r.op_pair, 2, rowtab_at(T2), pair(2));
    RAD_ISSUE_N(c, r.op_scu[NS - 1], NS + 1, rowtab_at(T2), brows(r.b_scu, NS + 1));
    RAD_ISSUE_N(c, r.op_rs, R, praw2(A->ref_audio + (P - len), RAD_F32, R, kRsIn), RAD_W(r.rs),
                pair(0), RAD_NONE, brows(r.b_rs, R), RAD_NONE);
    RAD_ISSUE_N(c, r.op_fb, TF, brows(r.b_rs, R), RAD_W(r.fbb), RAD_W(r.fbm),
                brows(r.b_fb32, TF));
    RAD_ISSUE_N(c, r.op_fbc, TF, brows(r.b_fb32, TF), brows(r.fb[0], TF));
    for (const CamStep& st : r.fcm) {
        if (st.kind == 'c')
            RAD_ISSUE_N(c, st.op, TF, brows(r.fb[st.x], TF), RAD_W(st.w), pair(1), RAD_NONE,
                        brows(r.fb[st.y], TF), RAD_W(st.bias));
        else if (st.kind == 'r')
            RAD_ISSUE_N(c, st.op, TF, brows(r.fb[st.x], TF), brows(r.fb[st.y], TF));
        else
            RAD_ISSUE_N(c, st.op, TF, brows(r.fb[st.x], TF), brows(r.fb[st.z], TF),
                        brows(r.fb[st.y], TF));
    }
    RAD_ISSUE_N(c, r.op_td, TF, brows(r.fb[8], TF), RAD_W(r.td), pair(1), RAD_NONE,
                bcol(r.b_cat, 0, 128, T2), RAD_W(r.tdb));
    RAD_ISSUE_N(c, r.op_tdr, T2, bcol(r.b_cat, 0, 128, T2), bcol(r.b_cat, 0, 128, T2));
    size_t li = 0;
    const int64_t nblk[3] = { 12, 24, 16 };
    for (int bi = 0; bi < 3; ++bi) {
        for (int64_t i = 0; i < nblk[bi]; ++i, ++li) {
            const CamDense& L = r.dl[li];
            const int64_t C = L.C;
            RAD_ISSUE_N(c, L.op_bn, T2, bcol(r.b_cat, 0, C, T2), RAD_W(L.bh), RAD_W(L.bs),
                        bcol(r.b_bn, 0, C, T2));
            RAD_ISSUE_N(c, L.op_bnr, T2, bcol(r.b_bn, 0, C, T2), bcol(r.b_bn, 0, C, T2));
            RAD_ISSUE_N(c, L.op_l1, T2, bcol(r.b_bn, 0, C, T2), RAD_W(L.l1), RAD_W(L.l1b),
                        RAD_NONE, brows(r.b_l1, T2));
            RAD_ISSUE_N(c, L.op_l1r, T2, brows(r.b_l1, T2), brows(r.b_l1, T2));
            RAD_ISSUE_N(c, L.op_loc, T2, brows(r.b_l1, T2), RAD_W(L.loc), pair(2), RAD_NONE,
                        brows(r.b_loc, T2), RAD_NONE);
            RAD_ISSUE_N(c, L.op_gm, 1, brows(r.b_l1, T2), pair(2), brows(r.b_gm, 1));
            RAD_ISSUE_N(c, L.op_sm, NS, brows(r.b_l1, T2), brows(r.b_scu, NS + 1),
                        brows(r.b_sm, NS));
            RAD_ISSUE_N(c, L.op_ctx, NS, brows(r.b_sm, NS), brows(r.b_gm, 1), brows(r.b_sc, NS));
            RAD_ISSUE_N(c, L.op_c1, NS, brows(r.b_sc, NS), RAD_W(L.c1), RAD_W(L.c1b), RAD_NONE,
                        brows(r.b_c1, NS));
            RAD_ISSUE_N(c, L.op_c1r, NS, brows(r.b_c1, NS), brows(r.b_c1, NS));
            RAD_ISSUE_N(c, L.op_c2, NS, brows(r.b_c1, NS), RAD_W(L.c2), RAD_W(L.c2b), RAD_NONE,
                        brows(r.b_m, NS));
            RAD_ISSUE_N(c, L.op_c2s, NS, brows(r.b_m, NS), brows(r.b_m, NS));
            RAD_ISSUE_N(c, L.op_exp, NS * kCamSeg, brows(r.b_m, NS),
                        brows(r.b_me, NS * kCamSeg));
            RAD_ISSUE_N(c, L.op_mul, T2, brows(r.b_loc, T2), brows(r.b_me, T2), brows(r.b_cm, T2));
            RAD_ISSUE_N(c, L.op_cat, T2, brows(r.b_cm, T2), bcol(r.b_cat, C, 32, T2));
        }
        const int64_t Cf = r.dl[li - 1].C + 32, Co = Cf / 2;
        RAD_ISSUE_N(c, r.op_tbn[bi], T2, bcol(r.b_cat, 0, Cf, T2), RAD_W(r.tbh[bi]),
                    RAD_W(r.tbs[bi]), bcol(r.b_bn, 0, Cf, T2));
        RAD_ISSUE_N(c, r.op_tbr[bi], T2, bcol(r.b_bn, 0, Cf, T2), bcol(r.b_bn, 0, Cf, T2));
        if (bi < 2) {
            RAD_ISSUE_N(c, r.op_tl[bi], T2, bcol(r.b_bn, 0, Cf, T2), RAD_W(r.tw[bi]),
                        bcol(r.b_cat, 0, Co, T2));
        } else {
            RAD_ISSUE_N(c, r.op_tl[bi], T2, bcol(r.b_bn, 0, Cf, T2), RAD_W(r.tw[bi]),
                        RAD_W(r.t3b), RAD_NONE, brows(r.b_t3, T2));
            RAD_ISSUE_N(c, r.op_t3r, T2, brows(r.b_t3, T2), brows(r.b_t3, T2));
        }
    }
    RAD_ISSUE_N(c, r.op_stats, 1, brows(r.b_t3, T2), pair(2), brows(r.b_st, 1));
    RAD_ISSUE_N(c, r.op_st32, 1, brows(r.b_st, 1), brows(r.b_st32, 1));
    RAD_ISSUE_N(c, r.op_dense, 1, brows(r.b_st32, 1), RAD_W(r.dense), brows(r.b_e, 1));
    RAD_ISSUE_N(c, r.op_dbn, 1, brows(r.b_e, 1), RAD_W(r.dbh), RAD_W(r.dbs), brows(r.b_e2, 1));
    RAD_ISSUE_N(c, r.op_e3, 1, brows(r.b_e2, 1), brows(r.b_e3, 1));
    RAD_ISSUE_N(c, r.op_spk, 1, brows(r.b_e3, 1), RAD_W(r.spk), RAD_W(r.spkb), RAD_NONE,
                brows(r.b_spk, 1));
    /* The speaker slot's row (its token embedded as zeros) takes the embedding; every other row
     * adds a zero row. */
    RAD_ISSUE_N(c, r.op_smap, T, praw(batch->token_ids, RAD_I32, T), RAD_W(r.tokspk),
                brows(r.b_tsidx, T));
    RAD_ISSUE_N(c, r.op_sgather, T, brows(r.b_spk, 1), brows(r.b_tsidx, T), brows(m.b_h, T));
    RAD_ISSUE_N(c, r.op_sadd, T, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));

    /* ---------------------------------------------------------------- the AudioVAE encoder */
    RAD_ISSUE_N(c, r.op_ebt, r.nblk, brows(r.b_ebt, 1));
    RAD_ISSUE_N(c, r.op_efill, Te, brows(r.b_ef, Te));
    RAD_ISSUE_N(c, r.op_ecast, Te, praw2(A->ref_audio, RAD_F32, Te, kHop),
                bcol(r.b_ef, 0, kHop, Te));
    RAD_ISSUE_N(c, r.op_efc1, Te, brows(r.b_ef, Te), RAD_W(r.fc1), brows(r.b_eh, Te));
    RAD_ISSUE_N(c, r.op_efc2, Te, brows(r.b_eh, Te), RAD_W(r.fc2), RAD_W(r.fc2b), RAD_NONE,
                brows(r.b_ex, Te));
    const RadOperand rope = RAD_W(m.w_rope);
    const int64_t kvw = kKvHeads * m.kv_bs * 2 * kHd;
    auto layers = [&](const std::vector<LmLayer>& stack, int64_t n) {
        const RadOperand pos = brows(m.b_rowtab, n), kv = brow_slice(r.b_ekv, 0, r.nblk, kvw);
        for (const LmLayer& L : stack) {
            RAD_ISSUE_N(c, L.op_n1, n, brows(r.b_ex, n), RAD_W(L.n1), brows(r.b_eh, n));
            RAD_ISSUE_N(c, L.op_qkv, n, brows(r.b_eh, n), RAD_W(L.qkv), RAD_W(L.qkvb), RAD_NONE,
                        brows(r.b_eqkv, n));
            RAD_ISSUE_N(c, L.op_rope, n, bcol(r.b_eqkv, 0, kQd + kKd, n), rope, pos);
            RAD_ISSUE_N(c, L.op_kv, n, bcol(r.b_eqkv, kQd, kKd, n),
                        bcol(r.b_eqkv, kQd + kKd, kKd, n), pos, kv);
            RAD_ISSUE_N(c, L.op_attn, n, bcol(r.b_eqkv, 0, kQd, n), kv, brows(r.b_ebt, 1),
                        rowtab_at(n), RAD_NONE, RAD_NONE, RAD_NONE, brows(r.b_ea, n));
            RAD_ISSUE_N(c, L.op_o, n, brows(r.b_ea, n), RAD_W(L.o), brows(r.b_eh2, n));
            RAD_ISSUE_N(c, L.op_add1, n, brows(r.b_ex, n), brows(r.b_eh2, n), brows(r.b_ex, n));
            RAD_ISSUE_N(c, L.op_n2, n, brows(r.b_ex, n), RAD_W(L.n2), brows(r.b_eh, n));
            RAD_ISSUE_N(c, L.op_gu, n, brows(r.b_eh, n), RAD_W(L.gu), brows(r.b_egu, n));
            RAD_ISSUE_N(c, L.op_act, n, brows(r.b_egu, n), brows(r.b_eff, n));
            RAD_ISSUE_N(c, L.op_down, n, brows(r.b_eff, n), RAD_W(L.down), brows(r.b_eh2, n));
            RAD_ISSUE_N(c, L.op_add2, n, brows(r.b_ex, n), brows(r.b_eh2, n), brows(r.b_ex, n));
        }
    };
    layers(r.enc, Te);
    RAD_ISSUE_N(c, r.op_enorm, Te, brows(r.b_ex, Te), RAD_W(r.enorm), brows(r.b_eh, Te));
    RAD_ISSUE_N(c, r.op_epf, nl, brows(r.b_eh, Te), bcol(r.b_ep, 0, 4 * D, nl));
    RAD_ISSUE_N(c, r.op_ezero, nl, brows(r.b_ezero, nl));
    RAD_ISSUE_N(c, r.op_ecls, nl, RAD_W(r.cls), brows(r.b_ezero, nl), bcol(r.b_ep, 4 * D, D, nl));
    RAD_ISSUE_N(c, r.op_eflat, Ra, brows(r.b_ep, nl), brows(r.b_ex, Ra));
    layers(r.agg, Ra);
    RAD_ISSUE_N(c, r.op_esel, nl, brows(r.b_esel, nl));
    RAD_ISSUE_N(c, r.op_eg, nl, brows(r.b_ex, Ra), brows(r.b_esel, nl), brows(r.b_el, nl));
    RAD_ISSUE_N(c, r.op_eanorm, nl, brows(r.b_el, nl), RAD_W(r.anorm), brows(r.b_eln, nl));
    RAD_ISSUE_N(c, r.op_efc3, nl, brows(r.b_eln, nl), RAD_W(r.fc3), RAD_W(r.fc3b), RAD_NONE,
                brows(r.b_ems, nl));
    RAD_ISSUE_N(c, r.op_egs, nl, brows(r.b_ems, nl), praw(A->seed, RAD_U32, 2),
                brows(m.b_plat, nl));

    /* ---------------------------------------------------------------- the latents' rows */
    const int64_t RA = 2 * nl;
    RAD_ISSUE_N(c, m.op_pxe, nl, brows(m.b_plat, nl), RAD_W(m.agg.xe), RAD_W(m.agg.xeb), RAD_NONE,
                brows(m.b_pxe, nl));
    {
        const Stack& s = m.agg;
        RAD_ISSUE_N(c, s.op_cu, nl + 1, brows(s.cu, nl + 1));
        RAD_ISSUE_N(c, s.op_pos, RA, brows(s.pos, RA));
    }
    RAD_ISSUE_N(c, m.op_pzero, nl, brows(m.b_pzero, nl));
    RAD_ISSUE_N(c, m.op_pcls, nl, RAD_W(m.w_cls), brows(m.b_pzero, nl), bcol(m.b_pc, 0, kDd, nl));
    RAD_ISSUE_N(c, m.op_pxc, nl, brows(m.b_pxe, nl), bcol(m.b_pc, kDd, kDd, nl));
    RAD_ISSUE_N(c, m.op_pasm, RA, brows(m.b_pc, nl), brows(m.b_sx, RA));
    step_stack(c, m, m.agg, RA);
    RAD_ISSUE_N(c, m.op_plin, nl, brows(m.b_dn, nl), RAD_W(m.agg.lin), RAD_W(m.agg.linb), RAD_NONE,
                brow_slice(m.b_x, t0, nl, D));
    return true;
}

static void step_frame(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t n = A->n_lane, Lx = m.lanes, L2 = 2 * Lx, D = kDd;
    if (batch->n_seq != n || batch->n_tok != n) {
        rad_step_fail(c, "ming3tts: a frame pass needs one row a lane");
        return;
    }
    const RadOperand lanes = praw(A->lane, RAD_I32, n), frame = praw(A->frame, RAD_I32, n);
    const RadOperand slot = praw(A->slot, RAD_I32, n);
    /* Rows [Lx, Lx + n) of a [2 Lx, w] plane: the null half, or the latent being integrated. */
    auto hi = [&](rad_buf h, int64_t w) { return brow_slice(h, Lx, n, w); };

    /* 1. the condition and the stop */
    RAD_ISSUE_N(c, m.op_czero, L2, brows(m.b_c, L2));
    RAD_ISSUE_N(c, m.op_zgather, n, brows(m.b_hid, Lx), slot, brows(m.b_c, n));
    RAD_ISSUE_N(c, m.op_stop, n, brows(m.b_c, n), RAD_W(m.w_stop), RAD_W(m.w_stopb), RAD_NONE,
                brows(m.b_slog, n));
    RAD_ISSUE_N(c, m.op_status, n, brows(m.b_slog, n), lanes, frame,
                praw(batch->positions, RAD_I32, n), brows(m.b_ended, Lx), brows(m.b_status, Lx));
    /* 2. the conditions' embeddings, the guidance */
    RAD_ISSUE_N(c, m.op_cemb, L2, brows(m.b_c, L2), RAD_W(m.w_cemb), RAD_W(m.w_cembb), RAD_NONE,
                brows(m.b_cemb, L2));
    RAD_ISSUE_N(c, m.op_m1, n, brows(m.b_m1, n));
    RAD_ISSUE_N(c, m.op_s, n, praw2(A->cfg, RAD_F32, n, 1), brows(m.b_m1, n), brows(m.b_s, n));
    RAD_ISSUE_N(c, m.op_sb, n, brows(m.b_s, n), brows(m.b_sb, n));
    RAD_ISSUE_N(c, m.op_m1b, n, brows(m.b_m1b, n));
    /* 3. noise and history */
    RAD_ISSUE_N(c, m.op_xzero, L2, brows(m.b_xh, L2));
    RAD_ISSUE_N(c, m.op_nl[n - 1], n, lanes, brows(m.b_nidx, n));
    RAD_ISSUE_N(c, m.op_nf, n, brows(m.b_nidx, n), praw2(A->frame, RAD_I32, n, 1),
                brows(m.b_nidx, n));
    RAD_ISSUE_N(c, m.op_noise, n, brows(m.b_noise, Lx * kCap), brows(m.b_nidx, n), hi(m.b_xh, kLat));
    RAD_ISSUE_N(c, m.op_hgather, n, brows(m.b_hist, Lx), lanes, brows(m.b_xh, n));
    /* 4. ten guided Euler steps */
    stack_tables(c, m.dit, m.dit.rows);
    RAD_ISSUE_N(c, m.dit.op_xe, Lx, brows(m.b_xh, Lx), RAD_W(m.dit.xe), RAD_W(m.dit.xeb), RAD_NONE,
                brows(m.b_xe, Lx));
    const int64_t R = m.dit.rows;
    for (int64_t k = 0; k < kSteps; ++k) {
        RadOperand te = RAD_W(m.w_temb);
        te.offset = k * D;
        te.rows = 1;
        RAD_ISSUE_N(c, m.op_y, L2, brows(m.b_cemb, L2), te, brows(m.b_y, L2));
        RAD_ISSUE_N(c, m.dit.op_xe, Lx, brow_slice(m.b_xh, Lx, Lx, kLat), RAD_W(m.dit.xe),
                    RAD_W(m.dit.xeb), RAD_NONE, brow_slice(m.b_xe, Lx, Lx, D));
        RAD_ISSUE_N(c, m.dit.op_asm, R, brows(m.b_y, L2), brows(m.b_xe, L2), brows(m.dit.idx, R),
                    brows(m.b_sx, R));
        step_stack(c, m, m.dit, R);
        RAD_ISSUE_N(c, m.dit.op_lin, L2, brows(m.b_dn, L2), RAD_W(m.dit.lin), RAD_W(m.dit.linb),
                    RAD_NONE, brows(m.b_vel, L2));
        RAD_ISSUE_N(c, m.op_vd, n, hi(m.b_vel, kLat), brows(m.b_m1b, n), brows(m.b_vel, n),
                    brows(m.b_vd, n));
        RAD_ISSUE_N(c, m.op_vg, n, brows(m.b_vd, n), brows(m.b_sb, n), brows(m.b_vel, n),
                    brows(m.b_vg, n));
        RadOperand dt = RAD_W(m.w_dt);
        dt.offset = k;
        dt.rows = 1;
        RAD_ISSUE_N(c, m.op_vdt, n, brows(m.b_vg, n), dt, brows(m.b_vdt, n));
        RAD_ISSUE_N(c, m.op_step, n, hi(m.b_xh, kLat), brows(m.b_vdt, n), hi(m.b_xh, kLat));
    }
    /* 5. the latent into the lane: its history and the vocoder's record */
    RAD_ISSUE_N(c, m.op_lstore, n, hi(m.b_xh, kLat), brows(m.b_nidx, n),
                brows(m.b_lat, Lx * kCap));
    RAD_ISSUE_N(c, m.op_hstore, n, hi(m.b_xh, kLat), lanes, brows(m.b_hist, Lx));
    /* 6. the aggregator, its row 0 the talker's input */
    stack_tables(c, m.agg, 2 * Lx);
    RAD_ISSUE_N(c, m.agg.op_xe, Lx, brow_slice(m.b_xh, Lx, Lx, kLat), RAD_W(m.agg.xe),
                RAD_W(m.agg.xeb), RAD_NONE, brows(m.b_xe, Lx));
    RAD_ISSUE_N(c, m.agg.op_asm, 2 * Lx, RAD_W(m.w_cls), brows(m.b_xe, Lx),
                brows(m.agg.idx, 2 * Lx), brows(m.b_sx, 2 * Lx));
    step_stack(c, m, m.agg, 2 * Lx);
    RAD_ISSUE_N(c, m.agg.op_lin, n, brows(m.b_dn, n), RAD_W(m.agg.lin), RAD_W(m.agg.linb),
                RAD_NONE, brows(m.b_x, n));
    /* 7. the talker over the frame */
    step_talker(c, batch, m);
}

/* A chunk of n latents [p, p + n) of lane L, and the one after it when there is one (right):
 *
 *   upsample  fc1 of latents [q0, p + n + right), q0 = p - 1 (p = 0: 0), 4x linearly;
 *   decoder   rows [R0, R1): R0 = 4p + 2 (0 at p = 0), R1 = 4(p + n) + 2 (4(p + n) at the end),
 *             upsampled rows R0 - 4 q0 on, through the lane's ring at their absolute positions;
 *   head      rows [F0, R1), F0 = 4p - 2 (0 at p = 0): the chunk's samples sit under them;
 *   ISTFT     n 3528 samples from F0's frame on, the envelope over the rows present.
 *
 * Interior rows interpolate the same latents as the whole piece's upsample, so every chunking of
 * a piece plays the same samples. */
static void step_vocode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadAudioGenBatch* A = batch->agen_b;
    const int64_t L = A->voc_lane, right = A->voc_right;
    const int64_t n = A->voc_latents - A->voc_left - right, p = A->voc_frame0 + A->voc_left;
    const bool first = p == 0, last = right == 0;
    const int64_t q0 = first ? 0 : p - 1, u = p + n + right - q0;
    const int64_t R0 = first ? 0 : 4 * p + 2, R1 = last ? 4 * (p + n) : 4 * (p + n) + 2;
    const int64_t k = R1 - R0, j0 = R0 - 4 * q0;
    const int64_t F0 = first ? 0 : 4 * p - 2, hr = R1 - F0;
    const int64_t D = kD, nl = (int64_t)m.dec.size();
    const int64_t blk = kKvHeads * m.kv_bs * 2 * kHd;
    if (n <= 0 || u > m.vc + 2 || k > 4 * m.vc + 2 || R1 > kDecRows) {
        rad_step_fail(c, "ming3tts: a vocode pass outside the chunk the plugin declared");
        return;
    }
    RAD_ISSUE_N(c, m.op_rowtab, kDecRows + 2, brows(m.b_rowtab, kDecRows + 2));
    RAD_ISSUE_N(c, m.op_slot, kDecRows + 2, brows(m.b_slot, kDecRows + 2));
    RAD_ISSUE_N(c, m.op_btab, m.kv_nblk, brows(m.b_btab, 1));
    RAD_ISSUE_N(c, m.op_geom, (m.vc + 2) * 5, brows(m.b_geom, (m.vc + 2) * 5),
                brows(m.b_geom, (m.vc + 2) * 5));

    RAD_ISSUE_N(c, m.op_vfc, u, brow_slice(m.b_lat, L * kCap + q0, u, kLat), RAD_W(m.w_fc1),
                RAD_W(m.w_fc1b), RAD_NONE, brows(m.b_vfc, u));
    RAD_ISSUE_N(c, m.op_vcast, u, brows(m.b_vfc, u), brows(m.b_vfc32, u));
    RAD_ISSUE_N(c, m.op_vup, 4 * u, brows(m.b_vfc32, u), brow_slice(m.b_geom, (u - 1) * 5, 5, 1),
                brows(m.b_vup, 4 * u));

    const RadOperand x = brow_slice(m.b_vup, j0, k, D);
    const RadOperand pos = brow_slice(m.b_rowtab, R0, k, 1);
    const RadOperand slot = brow_slice(m.b_slot, R0, k, 1);
    const RadOperand used = brow_slice(m.b_rowtab, R1, 1, 1);
    const RadOperand rope = RAD_W(m.w_rope);
    for (int64_t l = 0; l < nl; ++l) {
        const LmLayer& Ly = m.dec[(size_t)l];
        const RadOperand kv = brow_slice(m.b_dkv, (L * nl + l) * m.kv_rb, m.kv_rb, blk);
        RAD_ISSUE_N(c, Ly.op_n1, k, x, RAD_W(Ly.n1), brows(m.b_vh, k));
        RAD_ISSUE_N(c, Ly.op_qkv, k, brows(m.b_vh, k), RAD_W(Ly.qkv), RAD_W(Ly.qkvb), RAD_NONE,
                    brows(m.b_vqkv, k));
        RAD_ISSUE_N(c, Ly.op_rope, k, bcol(m.b_vqkv, 0, kQd + kKd, k), rope, pos);
        RAD_ISSUE_N(c, Ly.op_kv, k, bcol(m.b_vqkv, kQd, kKd, k), bcol(m.b_vqkv, kQd + kKd, kKd, k),
                    slot, kv);
        RAD_ISSUE_N(c, Ly.op_attn, k, bcol(m.b_vqkv, 0, kQd, k), kv, brows(m.b_btab, 1), used,
                    RAD_NONE, RAD_NONE, RAD_NONE, brows(m.b_vattn, k));
        RAD_ISSUE_N(c, Ly.op_o, k, brows(m.b_vattn, k), RAD_W(Ly.o), brows(m.b_vo, k));
        RAD_ISSUE_N(c, Ly.op_add1, k, x, brows(m.b_vo, k), x);
        RAD_ISSUE_N(c, Ly.op_n2, k, x, RAD_W(Ly.n2), brows(m.b_vh, k));
        RAD_ISSUE_N(c, Ly.op_gu, k, brows(m.b_vh, k), RAD_W(Ly.gu), brows(m.b_vgu, k));
        RAD_ISSUE_N(c, Ly.op_act, k, brows(m.b_vgu, k), brows(m.b_vff, k));
        RAD_ISSUE_N(c, Ly.op_down, k, brows(m.b_vff, k), RAD_W(Ly.down), brows(m.b_vo, k));
        RAD_ISSUE_N(c, Ly.op_add2, k, x, brows(m.b_vo, k), x);
    }
    /* The head's rows [F0, R1): the lane's tail (the previous pass's last 4, rows [F0, R0)),
     * then this pass's; its last 4 become the tail. */
    const RadOperand tail = brow_slice(m.b_dtail, L * 4, 4, D);
    if (!first) RAD_ISSUE_N(c, m.op_vtin, 4, tail, brows(m.b_dhid, 4));
    RAD_ISSUE_N(c, m.op_vnorm, k, x, RAD_W(m.w_dnorm), brow_slice(m.b_dhid, R0 - F0, k, D));
    RAD_ISSUE_N(c, m.op_vhead, hr, brows(m.b_dhid, hr), RAD_W(m.w_head), RAD_W(m.w_headb),
                RAD_NONE, brows(m.b_vspec, hr));
    if (!last) RAD_ISSUE_N(c, m.op_vtout, 4, brow_slice(m.b_dhid, hr - 4, 4, D), tail);
    RAD_ISSUE_N(c, m.op_vpolar, hr, brows(m.b_vspec, hr), brows(m.b_vpol, hr));
    RAD_ISSUE_N(c, m.op_virfft, hr, brows(m.b_vpol, hr), RAD_W(m.w_win), brows(m.b_vfr, hr));
    RAD_ISSUE_N(c, m.op_vola[first ? 0 : 1], n * kSamplesPerLatent, brows(m.b_vfr, hr),
                RAD_W(m.w_win), brows(m.b_audio, n * kSamplesPerLatent));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    if (!batch->gen || !batch->agen_b) {
        rad_step_fail(c, "ming3tts is an audio generator and runs generator passes only");
        return;
    }
    switch (batch->gen) {
    case RAD_GEN_PASS_PROMPT: step_prompt(c, batch, m); return;
    case RAD_GEN_PASS_FRAME:  step_frame(c, batch, m); return;
    case RAD_GEN_PASS_VOCODE: step_vocode(c, batch, m); return;
    default:
        rad_step_fail(c, "ming3tts: a generator pass of a kind this plugin does not know");
    }
}

/* ================================================================== the probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = kMaxPrompt;
    out->gen_audio = 1;
    /* The cap's 512 rows, and the row the frame after a stop runs before the piece ends. */
    out->gen_ctx = kCap + 2;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    return RAD_OK;
}

/* ================================================================== the request's texts */
/* OpenAI's voices, which a stock client always sends: Ming's own default voice. */
static const char* const kOpenAiVoices[] = { "alloy", "ash",   "ballad", "cedar", "coral",
                                             "default", "echo", "fable", "marin", "nova",
                                             "onyx",  "sage",  "shimmer", "verse" };
/* tts_tasks.py's _TARGET_LANGUAGE_NAMES: the ids and names the "Target language:" line takes. */
static const char* const kLanguages[][2] = {
    { "zh", "Chinese" },  { "zh-cn", "Chinese" },  { "chinese", "Chinese" }, { "en", "English" },
    { "english", "English" }, { "ja", "Japanese" }, { "japanese", "Japanese" },
    { "ko", "Korean" },   { "korean", "Korean" },   { "de", "German" },     { "german", "German" },
    { "fr", "French" },   { "french", "French" },   { "es", "Spanish" },    { "spanish", "Spanish" },
    { "yue", "Chinese" }, { "zh-yue", "Chinese" },  { "cantonese", "Chinese" },
};

static std::string strip(const std::string& t) {
    const size_t a = t.find_first_not_of(" \t\r\n"), z = t.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : t.substr(a, z - a + 1);
}

static std::string lower(std::string t) {
    for (char& c : t)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return t;
}

/* A built-in voice as upstream's IP task asks for it: build_structured_instruction's caption in
 * its default (zh) schema, json.dumps' separators, the name as given, then the caption's EOS. */
static std::string ip_caption(const std::string& name) {
    return "{\"audio_sequence\": [{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, "
           "\"风格\": null, \"语速\": null, \"基频\": null, \"音量\": null, \"情感\": null, "
           "\"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, "
           "\"ENV\": null, \"SNR\": null}, \"IP\": \"" + name + "\"}]}<|im_end|>";
}

/* Upstream strips the text and the instructions (tts_tasks.py). A voice is OpenAI's (the default
 * voice: nothing in the prompt) or one of Ming's built-in voices by its `ip` name
 * (cookbooks/instruction_en.md), passed on as upstream passes any name; it is tokenised with
 * special tokens, so it may hold none of the characters that spell one or break the caption. A
 * language is one of upstream's ids or names. */
static int64_t text_prepare(int field, const char* in, char* out, int64_t cap) {
    if (!in) return RAD_E_INVAL;
    auto refuse = [&](const char* why) -> int64_t {
        if (cap > 0) {
            std::snprintf(out, (size_t)cap, "%s", why);
        }
        return RAD_E_INVAL;
    };
    std::string r = in;
    if (field == RAD_TEXT_INPUT || field == RAD_TEXT_INSTRUCTIONS) r = strip(r);
    if (field == RAD_TEXT_VOICE) {
        r = strip(r);
        bool openai = r.empty();
        for (const char* v : kOpenAiVoices) openai = openai || lower(r) == v;
        if (openai) {
            r.clear();
        } else {
            if (r.size() > 128 || r.find_first_of("<>{}[]\"\\\n\r\t") != std::string::npos)
                return refuse("a voice is one of Ming's built-in voices by its name "
                              "(US_Emma, UK_George, 灵小柔, ...) or one of OpenAI's");
            r = ip_caption(r);
        }
    }
    if (field == RAD_TEXT_LANGUAGE) {
        const std::string k = lower(strip(r));
        r.clear();
        for (const auto& l : kLanguages)
            if (k == l[0]) r = std::string("Target language: ") + l[1] + ".\n";
        if (r.empty())
            return refuse("the language is one of zh, en, ja, ko, de, fr, es or yue (or its name: "
                          "chinese, english, japanese, korean, german, french, spanish, "
                          "cantonese)");
    }
    if ((int64_t)r.size() < cap) {
        std::memcpy(out, r.data(), r.size());
        out[r.size()] = 0;
    }
    return (int64_t)r.size();
}

}  /* namespace ming3tts */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(ming3tts)
static const RadOptionSpec kOptions[] = {
    { "voc-chunk", RAD_OPT_INT, "4", nullptr, 0,
      "latents a vocoder pass plays, 1 to 7 (each 80 ms of audio): fewer start the audio sooner" },
};
extern "C" int rad_plugin_option_count(void) { return 1; }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return i == 0 ? &kOptions[0] : nullptr;
}
extern "C" int64_t rad_arch_text_prepare(int field, const char* in, char* out, int64_t cap) {
    return ming3tts::text_prepare(field, in, out, cap);
}
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(ming3tts, "ming3tts", "", "0.1.0",
                "Ming-3.0-tts-0.5B: a Qwen2.5 talker, a flow-matching DiT head and an aggregator over "
                "AudioVAE latents; 44.1 kHz mono speech")
#endif
