/* mossimage -- MOSS-Image (OpenMOSS-Team/MOSS-Image-SFT): a prompt, and with the `references`
 * option reference pictures, to one RGB picture.
 *
 * ============================== THE MODEL ==============================
 *
 * Three networks behind one prompt (diffusers' MOSSImagePipeline, pipeline_moss_image.py):
 *
 *   Conditioning: Qwen3.5-9B's language model, 32 layers of a hybrid trunk -- 24 gated delta nets
 *   and 8 full-attention layers (16 query / 4 KV heads of 256, partial rotary over the leading 64,
 *   M-RoPE), hidden 4096, ffn 12288. Only the last hidden state is read, after the trunk's final
 *   norm (transformers' `last_hidden_state` is post-norm), and nothing is pooled. The pipeline
 *   runs it once over the whole prompt, unpadded and from a zero state, so the delta net takes its
 *   chunked path with a zeroed convolution window: gdn_conv_prep / gdn_kkt_solve /
 *   gdn_chunk_scan / gdn_gated_rmsnorm.
 *
 *   Denoiser: a 42-block single-stream diffusion transformer over one joint sequence,
 *   [prompt rows | image latent rows]. dim 3072, 24 heads of 128, ffn 8192, full (non-causal)
 *   attention over the whole sequence, and per block
 *       x += o(attn(norm1(x)(1 + scale_a) + shift_a)) * gate_a
 *       x += down(situ(up_gate(norm2(x)(1 + scale_f) + shift_f))) * gate_f
 *   where situ(u, g) = 25 tanh(u / 25) * 4 tanh(g / 4) sigmoid(g): `situ_mul` at caps 4 and 25,
 *   over the fused row laid out gate first (the checkpoint stores it up first; the name maps
 *   swap the halves at convert time).
 *   with the six modulation rows from one projection of the timestep's Fourier embedding
 *   (computed in f64, fed to a bf16 MLP). A two-block `text_embedder`, whose linears all carry
 *   biases, refines the prompt before it joins the sequence, and the output stage normalises the
 *   image rows, applies a head modulation and projects to 128 latent channels.
 *
 *   Decoder: the FLUX.2 VAE (AutoencoderKLFlux2), arch/common/rad_block_flux2_vae.h.
 *
 * The passes are the core generator's (core/gen) in the JOINT_STEP layout: COND leaves the
 * conditioning rows in this plugin's store at every lane and branch, DENOISE runs the joint
 * sequence once a step for each entry (two with guidance), DECODE unpacks and decodes.
 *
 * ============================== REFERENCE PICTURES ==============================
 *
 * The release makes pictures from text only. Edit adapters trained for it read reference pictures
 * as a prefix the prompt and the image attend to, which the `references` option serves
 * (`prefix-t0`): each picture is encoded by the VAE's encoder (the BatchNorm-normalised 2x2
 * tokens, as the decoder reads them) and goes through `video_embedder` and every block at timestep
 * 0, attending only to the pictures, at rotary positions (k + 1, 0, h, w) for picture k with h and
 * w centred as the image's are. Nothing in that pass depends on the prompt or the step, so the
 * COND pass runs it once and keeps each block's keys (normed and rotated) and values; every
 * denoising entry is then [prompt | image] as without pictures, and its attention reads its own
 * keys followed by the pictures' (`attn_cross`). The core lays a picture's latent rows into every
 * entry (the JOINT_STEP layout); the plugin drops them from the pass it runs (plan_refs). One
 * picture is in flight at a time (kMaxLanes), so one set of keys and values serves. They take 42
 * blocks x 2 x 3072 bf16 values a picture token, 2.2 GiB at tp 1 for each picture a request may
 * carry (with the encoder's working set about 2.5 GiB), so they are declared only with the
 * option. The store keeps the prompt's rows alone, and a prompt may not take the rows the core
 * reserves for pictures a request does not carry.
 *
 * ============================== TWO RANKS ==============================
 *
 * At two ranks nothing is split across them, unless the model asks for the weights split (the
 * plugin's `tp-split` option, kOptions below): each rank holds the whole model and, of a guided
 * pass's two entries, runs one -- rank 0 the prompt's, rank 1 the negative prompt's (step_entry).
 * The only collective of a denoising step is the gather of the two entries' velocity rows in
 * front of the Euler step, where a tensor-parallel DiT would all-reduce every row twice a block.
 * Two ranks then draw the bytes one rank draws. An unguided pass has one entry, which both ranks
 * run. Any other rank count shards the DiT's and the trunk's feed-forward linears.
 *
 * ============================== THE SAMPLER ==============================
 *
 * The latents are bf16, unlike the reference's f32: `flow_euler` (the guidance combine and the
 * Euler update in one pass) has a bf16 form only. Measured cost of that arithmetic alone, with the
 * reference's own weights and the same noise: 34.0 dB PSNR against the f32-sampler picture. The
 * int8 linears' contribution rides on top of it.
 *
 * ============================== TENSOR NAMES ==============================
 *
 * The DiT (`transformer/`) is declared as `dit.*` and its text refiner as `txt.*`; the trunk
 * (`text_encoder/`'s `language_model.*`) as `te.*` and its unused vision tower as `v.*`; the
 * VAE's decoder as `vae.*` and its encoder as `venc.*`. Each declaration's map_* call
 * names the checkpoint tensors it reads. The one thing the engine cannot express is the DiT's
 * rotary positions, which the plugin writes into a host buffer itself (write_positions).
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_flux2_vae.h>
#include <arch/rad_dit_common.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace mossimage {

using namespace rad::arch;

/* ================================================================== the model's constants */
/* The pipeline's own text cap: `max_sequence_length=4096`, above which it truncates. */
enum { kMaxCond = 4096 };
/* The pipeline makes one picture a sample (`for index in range(batch)`), so one lane an image. */
enum { kMaxLanes = 1 };
/* MOSSImagePipeline's default `uncond_skip_layers=(22,)`, active over the whole denoise (its
 * slg_start/stop are 0/1): the negative branch's forward runs the DiT WITHOUT block 22. */
enum { kUncondSkip = 22 };
/* The delta net's tile, which `gdn_conv_prep`'s gate cumsum is cut at (rad_block_gdn_q.h's 64). */
enum { kGdnChunk = 64 };
/* Reference pictures (the `references` option): each resized to 1024 x 1024 pixels of area at its
 * own aspect, four at most; --image-gen-max-refs says how many, one when it does not. */
enum { kMaxRefs = 4, kRefArea = 1024 * 1024 };
/* A picture's latent tokens at most: its area over 16 x 16 and the slack of its sides' rounding
 * (the driver's bound). */
static inline int64_t ref_tokens_max() { return (int64_t)kRefArea / 256 * 11 / 10 + 64; }
/* The pictures a request may carry: none without the `references` option, otherwise as many as
 * --image-gen-max-refs (`asked`) says, one when it says nothing. */
static int64_t max_refs_of(const RadModelMeta* meta, int64_t asked) {
    const char* refs = rad_param_gets(meta->options, meta->n_options, "references", "none");
    if (!refs || std::strcmp(refs, "prefix-t0") != 0) return 0;
    return asked > 0 ? std::min<int64_t>(asked, kMaxRefs) : 1;
}

/* Weight groups: the trunk's layers take 0..31, so everything model-level starts well clear. */
enum : int {
    kGrpTxt    = 1000,
    kGrpVae    = 1100,
    kGrpDit    = 2000,   /* blocks are kGrpDit + 1 + l */
    kGrpVision = 3000,   /* the checkpoint's unused vision tower */
};

/* ================================================================== the model */
struct TeLayer {
    int full = 0;
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0;
    /* The full-attention projection is three weights, not two: q_proj carries the query AND its
     * output gate interleaved at a pitch of 2*head_dim, which only a rank-3 buffer addresses, and
     * k and v stay apart because the k norm reads head_dim of every head over a contiguous row
     * (a fused k|v row has a stride the kernels refuse). The delta net's are the fused
     * in_proj_qkv|a|b, in_proj_z and out_proj. */
    LinearQ    qg{}, k{}, v{}, o{}, gate_up{}, down{};
    rad_weight w_in = 0, w_z = 0, w_conv = 0, w_a_log = 0, w_dt_bias = 0, w_sn = 0, w_out = 0;
    rad_op op_n1 = 0, op_n2 = 0, op_add1 = 0, op_add2 = 0;
    rad_op op_qn = 0, op_kn = 0, op_rq = 0, op_rk = 0, op_attn = 0, op_sig = 0, op_gmul = 0,
           op_silu = 0, op_ar = 0;
    rad_op op_in = 0, op_z = 0, op_prep = 0, op_kkt = 0, op_scan = 0, op_sn = 0, op_out = 0;
};

/* The DiT's two-block text refiner: every linear carries a bias, so it is declared explicitly
 * rather than through a shared block (the tree's blocks are bias-free). */
struct TxtLayer {
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0;
    rad_weight w_qkv = 0, w_qkv_b = 0, w_o = 0, w_o_b = 0, w_gu = 0, w_gu_b = 0, w_dn = 0,
               w_dn_b = 0;
    rad_op op_n1 = 0, op_qkv = 0, op_qkr = 0, op_attn = 0,
           op_o = 0, op_add1 = 0, op_n2 = 0, op_gu = 0, op_situ = 0, op_dn = 0, op_add2 = 0;
};

struct DitLayer {
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0;
    LinearQ    qkv{}, o{}, gate_up{}, down{};
    rad_op op_n1 = 0, op_n2 = 0, op_qkr = 0, op_attn = 0, op_situ = 0, op_ar1 = 0, op_ar2 = 0;
    /* Reference pictures: the block's keys and values for them into the cache (COND), and an
     * entry's own beside them for its attention (DENOISE). */
    rad_op op_kvcap = 0, op_kvj = 0, op_xattn = 0;
};

/* A denoising pass with reference pictures, as the plugin runs it: the core lays each entry out
 * as [prompt | pictures | image], and the pictures' rows are left out, since their keys and values
 * are the COND pass's. `src` names each row's source as RadGenBatch::src does (a store row at
 * `cond_rows` a lane and branch, or an image row), `cu` bounds each entry's rows and `img` places
 * the compact image order's rows. Each entry's attention reads its own keys and then the pictures'
 * `nr`: `ck` bounds those runs, and `kv` names each key's source for gather_rows2 -- the pictures'
 * cache row k, or -(1 + r) for row r of the pass. */
struct RefPlan {
    std::vector<int32_t> src, cu, ck, kv, img;
};

struct Model {
    Names nm{""};
    Geom  gt{}, gd{};
    int64_t max_tok = 0;
    /* A conditioning's rows in the store: the prompt's. The core's conditioning also lays out the
     * reference pictures (`ref_rows` for `max_refs` of them, 0 without the `references` option),
     * which the store does not keep (REFERENCE PICTURES). */
    int64_t cond_rows = kMaxCond;
    int64_t max_refs = 0, ref_rows = 0;
    int64_t pass_rows = 0;
    /* The delta net's geometry, which only the trunk's declare reads and only its step needs:
     * 16 key and 32 value heads of 128, one convolution of 8192 channels, `conv_width` 4. */
    int64_t nh_k = 16, nh_v = 32, hk = 128, hv = 128, cw = 4;
    /* The trunk's full attention stays replicated at every world (it runs once a request), so its
     * counts are the whole checkpoint's: geom_from has already divided gt's heads for the FFN. */
    int64_t nh_a = 0, nhk_a = 0;
    /* The refiner is replicated too: its whole fused-qkv third width, for step_txt's slices. */
    int64_t rfn_qd = 0;

    /* ---- the trunk */
    rad_weight w_tok = 0;
    rad_weight w_tnorm = 0;
    rad_op  op_embed = 0;
    rad_buf b_tx = 0, b_th = 0, b_tqg = 0, b_tk = 0, b_tv = 0, b_tq = 0, b_ta = 0, b_tgate = 0,
            b_tgu = 0, b_tff = 0, b_tadd = 0;
    rad_buf b_tin = 0, b_tz = 0, b_tgq = 0, b_tgk = 0, b_tgv = 0, b_tg = 0, b_tbeta = 0,
            b_tkkt = 0, b_tgo = 0, b_tconv = 0;
    rad_buf b_tpos = 0;
    rad_op  op_conv_zero = 0, op_tnorm = 0;
    ActQ     a_th{}, a_tattn{}, a_tffn{};
    QuantAct q_th{}, q_tattn{}, q_tffn{};
    std::vector<TeLayer> te;

    /* ---- text_embedder */
    rad_weight w_tp = 0, w_tp_b = 0;
    rad_op  op_tp = 0;
    rad_buf b_xt = 0, b_xh = 0, b_xqg = 0, b_xa = 0, b_xgu = 0,
            b_xff = 0, b_xadd = 0;
    std::vector<TxtLayer> txt;

    /* ---- the conditioning store: [lanes x branches, cond_rows] of the DiT's width */
    rad_buf b_store = 0;
    rad_op  op_rows = 0, op_imgrows = 0, op_store_t = 0;

    /* ---- the DiT */
    rad_weight w_ti = 0, w_ti_b = 0, w_t1 = 0, w_t1_b = 0, w_t2 = 0, w_t2_b = 0, w_mod = 0,
               w_mod_b = 0, w_head = 0, w_head_b = 0, w_fn = 0, w_fl = 0, w_bands = 0;
    rad_op  op_temb = 0, op_t1 = 0, op_ts = 0, op_t2 = 0, op_mod = 0, op_head = 0, op_fin = 0,
            op_gfin = 0, op_pout = 0, op_euler = 0, op_randn = 0, op_lgather = 0, op_ti = 0;
    rad_buf b_lat = 0, b_h = 0, b_hm = 0, b_qkv = 0, b_attn = 0, b_ao = 0, b_gu = 0,
            b_ff = 0, b_mod = 0, b_head = 0, b_tpr = 0, b_te1 = 0, b_te1s = 0, b_temb = 0,
            b_state = 0, b_prev = 0, b_v = 0, b_hi = 0;
    rad_buf b_pos = 0, b_posc = 0;
    /* One branch a rank (`bp`): every rank's velocity rows, rank r's at r times its own count --
     * the pass's entry order, the positive entry first. */
    rad_buf b_vall = 0;
    rad_op  op_vgather = 0;
    ActQ     a_hm{}, a_attn{}, a_ffn{};
    QuantAct q_hm{}, q_attn{}, q_ffn{};
    /* The DiT's linears are rotated int8 (`i8`, at scale group `g8`), and the trunk's (`i8t`,
     * `g8t`): the two are read off the container separately, so a container may keep the DiT
     * bf16 -- the precision runtime LoRA adapters need -- beside an int8 trunk. */
    bool    i8 = false, i8t = false;
    bool    fuse_norm = false;
    /* Two ranks: one guidance branch a rank. Each rank holds the DiT whole and runs one entry of
     * a guided pass (rank 0 the positive, rank 1 the negative), and the two exchange only the
     * velocity rows, once a step -- in place of two all-reduces a block over every row. */
    bool    bp = false;
    int64_t g8 = RAD_SCALE_GROUP, g8t = RAD_SCALE_GROUP;
    /* Probed in declare() on m.dit[0].qkv and m.te[0].gate_up before declare_te/declare_dit. */
    std::vector<DitLayer> dit;

    /* ---- the reference pictures: the encoder, `video_embedder` into the pass's rows, every
     * block's keys and values ([layer, ref_rows] rows of [k | v]), and the plan arrays
     * (plan_refs) */
    Vae         enc{};
    Flux2VaeEnc venc{};
    std::map<std::string, std::string> enc_names;
    rad_op  op_ri = 0;
    rad_buf b_kv = 0, b_kvj = 0, b_jsrc = 0, b_jcu = 0, b_jck = 0, b_jkv = 0, b_jimg = 0,
            b_kidx = 0, b_rcu = 0;
    /* The plan on the device and what it was made from (S, the entries, their lanes and the
     * pictures' rows): a request's steps share one. `kidx_up`: b_kidx holds its identity. */
    mutable RefPlan              plan;
    mutable std::vector<int32_t> plan_key;
    mutable bool                 kidx_up = false;

    /* ---- the decoder */
    Vae        dec{};
    Flux2VaeIn vin{};
    Flux2VaeDec vdec{};
    rad_buf    b_dl = 0, b_din = 0, b_cu4 = 0, b_img = 0;
    int64_t    C = 128;
    int64_t    zc = 32;
};

static Model g_model[MAX_SLOTS];

/* The plugin's options (rad_abi.h, "plugin options"): `plugin-options: { mossimage: { ... } }` in
 * radiance.yaml, server-wide or a model's own. */
static const char* const kTpSplitValues[] = { "auto", "weights", "branches" };
static const char* const kReferencesValues[] = { "none", "prefix-t0" };
static const RadOptionSpec kOptions[] = {
    { "references", RAD_OPT_ENUM, "none", kReferencesValues, 2,
      "reference pictures for /v1/images/edits: none, or prefix-t0, each picture encoded once at "
      "timestep 0 attending only to the pictures, its keys and values kept for every block and "
      "attended by the prompt and the image (what edit adapters for this model are trained on; "
      "about 2.5 GiB of VRAM at tp 1 for each picture --image-gen-max-refs allows, 1 by default)" },
    { "tp-split", RAD_OPT_ENUM, "auto", kTpSplitValues, 3,
      "what two cards divide: branches, the whole model on each card and one of a guided step's "
      "two passes each (faster, the one-card picture, more VRAM a card); weights, every linear "
      "sharded (less VRAM a card, unguided requests gain too); auto is branches at tp 2, weights "
      "at any other tp" },
};

/* SiTU over a fused [gate | up] row: y = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25). */
static rad_op situ(RadBuilder* b, int64_t rows, int64_t n, rad_buf in, rad_buf out) {
    return rw(b, RAD_OP(b, "situ_mul", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                                 RAD_STR("dtype", "bf16"), RAD_F64("gate_cap", 4.0),
                                                 RAD_F64("up_cap", 25.0)),
                        RAD_NOWEIGHTS),
              { in }, { out });
}

/* ================================================================== check_format */
static int check_format(const RadModelMeta* meta) {
    const char* arch = rad_meta_gets(meta, "pipeline._class_name", "");
    if (std::strcmp(arch, "MOSSImagePipeline") != 0) {
        fprintf(stderr, "radiance: mossimage: the container's pipeline is '%s', not "
                        "MOSSImagePipeline\n", arch);
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "transformer.latent_channels", 0) != 128 ||
        rad_meta_geti(meta, "transformer.num_layers", 0) != 42 ||
        rad_meta_geti(meta, "vae.latent_channels", 0) != 32) {
        fprintf(stderr, "radiance: mossimage: the DiT must carry 128 latent channels over 42 "
                        "blocks and the VAE 32 channels (2x2 packed)\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ================================================================== the trunk */
static int declare_te(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gt;
    Names& nm = m.nm;
    const int64_t T = kMaxCond;
    const int64_t E = g.n_embd, hd = g.head_dim;
    /* The trunk's full attention is replicated at every world: its weights, buffers and op rows
     * take the whole counts, while the FFN takes g's per-rank n_ff and all-reduces its partial
     * sums. geom_from divided g's heads for the sharded FFN, so the attention's dims come from
     * the _all fields. */
    const int64_t nh_a  = g.world > 1 ? g.n_head_all    : g.n_head;
    const int64_t nhk_a = g.world > 1 ? g.n_head_kv_all : g.n_head_kv;
    const int64_t qda = nh_a * hd, kvda = nhk_a * hd;
    m.nh_a = nh_a; m.nhk_a = nhk_a;
    const double rotf = rad_meta_getf(meta, "text_config.partial_rotary_factor", 0.25);
    const int64_t n_rot = (int64_t)std::llround((double)hd * rotf);

    const int64_t nh_k = rad_meta_geti(meta, "text_config.linear_num_key_heads", 16);
    const int64_t nh_v = rad_meta_geti(meta, "text_config.linear_num_value_heads", 32);
    const int64_t hk = rad_meta_geti(meta, "text_config.linear_key_head_dim", hd);
    const int64_t hv = rad_meta_geti(meta, "text_config.linear_value_head_dim", hd);
    const int64_t cw = rad_meta_geti(meta, "text_config.linear_conv_kernel_dim", 4);
    const int64_t kdim = nh_k * hk, vdim = nh_v * hv, cdim = 2 * kdim + vdim;
    const int64_t idim = cdim + 2 * nh_v;
    const int64_t interval = rad_meta_geti(meta, "text_config.full_attention_interval", 4);
    RAD_ARCH_TRY(check_layer_schedule("mossimage",
                                      rad_meta_gets(meta, "text_config.layer_types", nullptr),
                                      g.n_layer, interval, { "full_attention" }));
    if (cdim != 8192) {
        fprintf(stderr, "radiance: mossimage: the delta net's convolution covers %lld channels; "
                        "the checkpoint's conv1d is 8192 wide\n", (long long)cdim);
        return RAD_E_UNSUPPORTED;
    }
    m.nh_k = nh_k; m.nh_v = nh_v; m.hk = hk; m.hv = hv; m.cw = cw;

    RAD_ARCH_TRY(map_copy(b, nm.f("te.tok.weight"),
                          nm.ckpt("language_model.embed_tokens.weight")));
    m.w_tok = decl_w(b, nm.f("te.tok.weight"), RAD_BF16, { g.n_vocab_all, E }, RAD_ACCESS_VOCAB,
                     RAD_SHARD_NONE, grp_model());

    m.b_tx   = decl_b(b, nm.f("te.x"), RAD_BF16, { T, E });
    m.b_th   = decl_b(b, nm.f("te.h"), RAD_BF16, { T, E });
    /* The query-and-gate projection is rank 3 so the interleaving is addressable: query and gate
     * are the two head_dim halves of the last dimension (rad_block_attn_gated_q.h's idiom). */
    m.b_tqg  = decl_b(b, nm.f("te.qg"), RAD_BF16, { T, nh_a, 2 * hd });
    m.b_tk   = decl_b(b, nm.f("te.k"), RAD_BF16, { T, kvda });
    m.b_tv   = decl_b(b, nm.f("te.v"), RAD_BF16, { T, kvda });
    m.b_tq   = decl_b(b, nm.f("te.q"), RAD_BF16, { T, qda });
    m.b_ta   = decl_b(b, nm.f("te.attn"), RAD_BF16, { T, qda });
    m.b_tgate = decl_b(b, nm.f("te.gate"), RAD_BF16, { T, qda });
    m.b_tgu  = decl_b(b, nm.f("te.gu"), RAD_BF16, { T, 2 * g.n_ff });
    m.b_tff  = decl_b(b, nm.f("te.ff"), RAD_BF16, { T, g.n_ff });
    m.b_tadd = decl_b(b, nm.f("te.add"), RAD_BF16, { T, E });
    /* The activation each quantised linear consumes is the buffer its PRODUCER writes: the norms
     * write `te.h`, the gated attention `te.attn`, silu_mul `te.ff`. They were declared as three
     * extra buffers nothing wrote, so every int8 linear of the 8 full-attention layers and of all
     * 32 MLPs quantised an unwritten plane (the DiT's three alias their producers, below). */
    m.a_th.x    = m.b_th;
    m.a_tattn.x = m.b_ta;
    m.a_tffn.x  = m.b_tff;
    RAD_ARCH_TRY(m.a_th.declare_pair(b, nm, g, "te.hm", E, T, m.i8t, m.g8t, "had_quant_act_i8g"));
    RAD_ARCH_TRY(m.a_tattn.declare_pair(b, nm, g, "te.attnout", qda, T, m.i8t, m.g8t,
                                        "had_quant_act_i8g"));
    RAD_ARCH_TRY(m.a_tffn.declare_pair(b, nm, g, "te.ffnin", g.n_ff, T, m.i8t, m.g8t,
                                       "gated_had_quant_i8g"));
    /* The standalone quantisers an int8 container reads, declared unconditionally as qwenimage21
     * declares its own: no producer here writes the pair's int8 codes (`q8_fed` is never set), so
     * the codes come from these ops and only `q8_fed`'s rotating variant would come from a
     * producer. A bf16 container declares them and issues nothing (`QuantAct::declare` is a no-op
     * without `i8`). */
    RAD_ARCH_TRY(m.q_th.declare(b, g, m.a_th, E));
    RAD_ARCH_TRY(m.q_tattn.declare(b, g, m.a_tattn, qda));
    RAD_ARCH_TRY(m.q_tffn.declare(b, g, m.a_tffn, g.n_ff));
    m.b_tin   = decl_b(b, nm.f("te.in"), RAD_BF16, { T, idim });
    m.b_tz    = decl_b(b, nm.f("te.z"), RAD_BF16, { T, vdim });
    m.b_tgq   = decl_b(b, nm.f("te.gq"), RAD_BF16, { T, nh_k, hk });
    m.b_tgk   = decl_b(b, nm.f("te.gk"), RAD_BF16, { T, nh_k, hk });
    m.b_tgv   = decl_b(b, nm.f("te.gv"), RAD_BF16, { T, nh_v, hv });
    /* The decay and beta are f32: the decay is a per-chunk cumulative sum that a bf16 running sum
     * would lose the low bits of, and both feed exponentials. */
    m.b_tg    = decl_b(b, nm.f("te.g"), RAD_F32, { T, nh_v });
    m.b_tbeta = decl_b(b, nm.f("te.beta"), RAD_F32, { T, nh_v });
    m.b_tkkt  = decl_b(b, nm.f("te.kkt"), RAD_BF16, { T, nh_v, kGdnChunk });
    m.b_tgo   = decl_b(b, nm.f("te.go"), RAD_BF16, { T, nh_v, hv });
    /* One conv-state slot a sequence, `conv_width - 1` deep: the COND pass is one unpadded forward
     * and zeroes it before it convolves. */
    m.b_tconv = decl_b(b, nm.f("te.conv"), RAD_BF16, { 1, cdim, cw - 1 }, RAD_BUF_PERSIST);
    m.b_tpos  = decl_b(b, nm.f("te.posf"), RAD_F32, { 4, T }, RAD_BUF_PERSIST, RAD_DOMAIN_HOST);
    /* The trunk's FINAL norm: `Qwen3_5TextModel.forward` applies it before returning
     * `last_hidden_state` (modeling_qwen3_5.py, `hidden_states = self.norm(hidden_states)`), so
     * the pipeline's `output.last_hidden_state` is the POST-norm state. Its gain is zero-centred
     * like the block norms' (wadd 1). */
    m.w_tnorm = wcopy(b, nm.f("te.norm.weight"), nm.ckpt("language_model.norm.weight"), RAD_F32,
                      { E }, RAD_ACCESS_PER_TOKEN, kGrpTxt);
    m.op_tnorm = dit_rmsnorm(b, T, E, g.eps, m.w_tnorm, m.b_tx, m.b_tx, 1.0);
    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                         RAD_INT("n_vocab", g.n_vocab_all),
                                         RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", 0)),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_tx });
    m.op_conv_zero = dit_fill(b, 1, (cw - 1) * cdim, 0.0, m.b_tconv);
    m.te.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        TeLayer& L = m.te[(size_t)l];
        const int li = (int)l;
        L.full = is_full_attention(l, interval) ? 1 : 0;
        const char* pre = "language_model.layers";
        L.w_n1 = wcopy(b, nm.f("te.blk.%d.attn_norm.weight", li),
                       nm.ckpt("%s.%d.input_layernorm.weight", pre, li), RAD_F32, { E },
                       RAD_ACCESS_PER_TOKEN, li);
        L.w_n2 = wcopy(b, nm.f("te.blk.%d.ffn_norm.weight", li),
                       nm.ckpt("%s.%d.post_attention_layernorm.weight", pre, li), RAD_F32, { E },
                       RAD_ACCESS_PER_TOKEN, li);
        L.op_n1 = dit_rmsnorm(b, T, E, g.eps, L.w_n1, m.b_tx, m.b_th, 1.0);

        if (L.full) {
            /* q_proj emits the query and a per-head output gate interleaved at a pitch of
             * 2*head_dim (`attn_output_gate`), so it is one 2*q_dim projection into a rank-3
             * buffer and the per-head q norm de-interleaves it in the same pass
             * (rad_block_attn_gated_q.h's idiom). k and v are separate projections into separate
             * buffers: the k norm reads head_dim of every head and must see a contiguous row
             * (rad_block_attn_gated_q.h declares them exactly so). */
            L.w_qn = wcopy(b, nm.f("te.blk.%d.q_norm.weight", li),
                           nm.ckpt("%s.%d.self_attn.q_norm.weight", pre, li), RAD_BF16, { hd },
                           RAD_ACCESS_PER_TOKEN, li);
            L.w_kn = wcopy(b, nm.f("te.blk.%d.k_norm.weight", li),
                           nm.ckpt("%s.%d.self_attn.k_norm.weight", pre, li), RAD_BF16, { hd },
                           RAD_ACCESS_PER_TOKEN, li);
            auto full_lin = [&](LinearQ& lin, const char* dn, const char* ck, int64_t N, int64_t K,
                                ActQ& in, rad_buf out) -> int {
                RAD_ARCH_TRY(lin.probe(b, nm, g, nm.f("te.blk.%d.%s", li, dn),
                                       { nm.ckpt("%s.%d.self_attn.%s.weight", pre, li, ck) }));
                return lin.declare(b, nm, g, nm.f("te.blk.%d.%s", li, dn), N, K, RAD_SHARD_NONE,
                                   grp_layer(li),
                                   { nm.ckpt("%s.%d.self_attn.%s.weight", pre, li, ck) }, in, out);
            };
            RAD_ARCH_TRY(full_lin(L.qg, "attn_qg", "q_proj", 2 * qda, E, m.a_th, m.b_tqg));
            RAD_ARCH_TRY(full_lin(L.k, "attn_k", "k_proj", kvda, E, m.a_th, m.b_tk));
            RAD_ARCH_TRY(full_lin(L.v, "attn_v", "v_proj", kvda, E, m.a_th, m.b_tv));
            /* The q view of the interleaved projection: head_dim columns of every 2*head_dim. */
            L.op_qn = dit_rmsnorm(b, T * nh_a, hd, g.eps, L.w_qn, m.b_tqg, m.b_tq, 1.0);
            L.op_kn = dit_rmsnorm(b, T * nhk_a, hd, g.eps, L.w_kn, m.b_tk, m.b_tk, 1.0);
            /* Partial rotary over the leading `n_rot` of 256, M-RoPE's interleaved sections; with
             * one position component that is neox over those 64. */
            L.op_rq = rw(b, decl_rope(b, g, T, hd, nh_a, 0, n_rot, "imrope"), { m.b_tq },
                         { m.b_tq });
            L.op_rk = rw(b, decl_rope(b, g, T, hd, nhk_a, 0, n_rot, "imrope"), { m.b_tk },
                         { m.b_tk });
            L.op_attn = dit_attn_dense(b, "attn_dense", T, hd, nh_a / nhk_a, 1,
                                       { m.b_tq, m.b_tk, m.b_tv }, m.b_ta, T);
            L.op_sig = unary(b, "sigmoid", T * nh_a, hd, m.b_tqg, m.b_tgate);
            L.op_gmul = rows_op(b, "mul", T, qda, { m.b_ta, m.b_tgate }, { m.b_ta });
            RAD_ARCH_TRY(full_lin(L.o, "attn_output", "o_proj", E, qda, m.a_tattn, m.b_tadd));
        } else {
            RAD_ARCH_TRY(map_concat(b, nm.f("te.blk.%d.ssm_in.weight", li),
                                    { nm.ckpt("%s.%d.linear_attn.in_proj_qkv.weight", pre, li),
                                      nm.ckpt("%s.%d.linear_attn.in_proj_a.weight", pre, li),
                                      nm.ckpt("%s.%d.linear_attn.in_proj_b.weight", pre, li) },
                                    0));
            L.w_in = decl_w(b, nm.f("te.blk.%d.ssm_in.weight", li), RAD_BF16, { idim, E },
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(li), 0,
                            { kdim, kdim, vdim, nh_v, nh_v });
            auto gdn_w = [&](const char* dn, const char* ck, uint32_t dt,
                             std::initializer_list<int64_t> sh) {
                return wcopy(b, nm.f("te.blk.%d.%s", li, dn),
                             nm.ckpt("%s.%d.linear_attn.%s", pre, li, ck), dt, sh,
                             RAD_ACCESS_PER_TOKEN, li);
            };
            L.w_z       = gdn_w("ssm_z.weight", "in_proj_z.weight", RAD_BF16, { vdim, E });
            L.w_conv    = gdn_w("ssm_conv1d.weight", "conv1d.weight", RAD_BF16, { cdim, cw });
            L.w_a_log   = gdn_w("ssm_a_log", "A_log", RAD_F32, { nh_v });
            L.w_dt_bias = gdn_w("ssm_dt.bias", "dt_bias", RAD_F32, { nh_v });
            L.w_sn      = gdn_w("ssm_norm.weight", "norm.weight", RAD_F32, { hv });
            L.w_out     = gdn_w("ssm_out.weight", "out_proj.weight", RAD_BF16, { E, vdim });

            const double q_scale = 1.0 / std::sqrt((double)hk);
            L.op_in = gemm_op(b, T, idim, E, L.w_in, m.b_th, m.b_tin);
            L.op_z  = gemm_op(b, T, vdim, E, L.w_z, m.b_th, m.b_tz);
            L.op_prep = rw(b, RAD_OP(b, "gdn_conv_prep",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_k", hk),
                                                RAD_INT("head_v", hv), RAD_INT("chunk", kGdnChunk),
                                                RAD_INT("conv_width", cw)),
                                     RAD_WEIGHTS(L.w_conv, L.w_a_log, L.w_dt_bias)),
                           { m.b_tin }, { m.b_tgq, m.b_tgk, m.b_tgv, m.b_tg, m.b_tbeta });
            L.op_kkt = rw(b, RAD_OP(b, "gdn_kkt_solve",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_k", hk)),
                                    RAD_NOWEIGHTS),
                          { m.b_tgk, m.b_tbeta, m.b_tg }, { m.b_tkkt });
            L.op_scan = rw(b, RAD_OP(b, "gdn_chunk_scan",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_k", hk),
                                                RAD_INT("head_v", hv), RAD_F64("scale", q_scale)),
                                     RAD_NOWEIGHTS),
                           { m.b_tgq, m.b_tgk, m.b_tgv, m.b_tkkt, m.b_tg, m.b_tbeta },
                           { m.b_tgo });
            L.op_sn = rw(b, RAD_OP(b, "gdn_gated_rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("channels", hv),
                                              RAD_F64("eps", g.eps), RAD_STR("act", "silu")),
                                   RAD_WEIGHTS(L.w_sn)),
                         { m.b_tgo, m.b_tz }, { m.b_tgo });
            L.op_out = gemm_op(b, T, E, vdim, L.w_out, m.b_tgo, m.b_tadd);
        }
        L.op_add1 = add_op(b, T, E, m.b_tx, m.b_tadd, m.b_tx);
        L.op_n2 = dit_rmsnorm(b, T, E, g.eps, L.w_n2, m.b_tx, m.b_th, 1.0);
        if (li > 0)
            RAD_ARCH_TRY(L.gate_up.probe(b, nm, g, nm.f("te.blk.%d.ffn_gate_up", li),
                                         { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, li),
                                           nm.ckpt("%s.%d.mlp.up_proj.weight", pre, li) }));
        /* The feed-forward width `g.n_ff` is this rank's, so at more than one rank the pair is a
         * row shard of two parts -- the container's [gate | up] concatenation is cut in half and
         * each half evenly, `row_parts` naming THIS RANK'S rows of each part (the loader walks
         * them at a stride of world: part g's rank-index slice sits at the part's base plus
         * index*rows) -- and the down projection a column shard of the same width, its partial
         * sums all-reduced into the residual. At one rank both are the whole projection, and with
         * one branch a rank (Model::bp) too. */
        const bool tp = g.world > 1 && !m.bp;
        RAD_ARCH_TRY(L.gate_up.declare(b, nm, g, nm.f("te.blk.%d.ffn_gate_up", li), 2 * g.n_ff, E,
                                       tp ? RAD_SHARD_ROW : RAD_SHARD_NONE, grp_layer(li),
                                       { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, li),
                                         nm.ckpt("%s.%d.mlp.up_proj.weight", pre, li) },
                                       m.a_th, m.b_tgu, 0,
                                       tp ? std::initializer_list<int64_t>{ g.n_ff, g.n_ff }
                                          : std::initializer_list<int64_t>{}));
        L.op_silu = unary(b, "silu_mul", T, g.n_ff, m.b_tgu, m.b_tff);
        RAD_ARCH_TRY(L.down.probe(b, nm, g, nm.f("te.blk.%d.ffn_down", li),
                                  { nm.ckpt("%s.%d.mlp.down_proj.weight", pre, li) }));
        RAD_ARCH_TRY(L.down.declare(b, nm, g, nm.f("te.blk.%d.ffn_down", li), E, g.n_ff,
                                    tp ? RAD_SHARD_COL : RAD_SHARD_NONE, grp_layer(li),
                                    { nm.ckpt("%s.%d.mlp.down_proj.weight", pre, li) },
                                    m.a_tffn, m.b_tadd));
        if (tp) L.op_ar = decl_all_reduce_tp(b, g, m.b_tadd, T);
        L.op_add2 = add_op(b, T, E, m.b_tx, m.b_tadd, m.b_tx);
    }
    return RAD_OK;
}

/* ================================================================== text_embedder */
/* The DiT's two-block text refiner: proj 4096 -> 3072, then per block two RMS norms, a biased
 * fused qkv ([q | k | v]), a biased output projection, a biased SiTU feed-forward and a biased
 * down projection. The reference applies `_situ(ffn_up(y), ffn_gate(y))`; the pair is fused as
 * [gate | up], the order `situ_mul` reads. */
static int declare_txt(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    /* The refiner runs once a request and stays replicated at every world (like the trunk's
     * attention), so its dims are the DiT's whole ones; g's heads and n_ff are divided for the
     * sharded DiT blocks below. */
    const int64_t nh = g.world > 1 ? g.n_head_all : g.n_head;
    const int64_t nhk = g.world > 1 ? g.n_head_kv_all : g.n_head_kv;
    const int64_t T = kMaxCond, D = g.n_embd, hd = g.head_dim, qd = nh * hd,
                ff = g.world > 1 ? g.n_ff_all : g.n_ff;
    m.rfn_qd = qd;
    const char* pre = "transformer.text_embedder";
    const double eps = rad_meta_getf(meta, "transformer.eps", 1e-6);
    const int grp = kGrpTxt;

    m.b_xt   = decl_b(b, nm.f("txt.x"), RAD_BF16, { T, D });
    m.b_xh   = decl_b(b, nm.f("txt.h"), RAD_BF16, { T, D });
    m.b_xqg  = decl_b(b, nm.f("txt.qg"), RAD_BF16, { T, 3 * qd });
    m.b_xa   = decl_b(b, nm.f("txt.attn"), RAD_BF16, { T, qd });
    m.b_xgu  = decl_b(b, nm.f("txt.gu"), RAD_BF16, { T, 2 * ff });
    m.b_xff  = decl_b(b, nm.f("txt.ff"), RAD_BF16, { T, ff });
    m.b_xadd = decl_b(b, nm.f("txt.add"), RAD_BF16, { T, D });

    m.op_tp = dit_dense_bias(b, nm, "txt.proj", nm.ckpt("%s.proj", pre), D, m.gt.n_embd, T,
                             m.b_tx, m.b_xt, &m.w_tp, &m.w_tp_b, RAD_ACCESS_PER_REQUEST, grp);

    m.txt.resize(2);
    for (int i = 0; i < 2; ++i) {
        TxtLayer& L = m.txt[(size_t)i];
        L.w_n1 = wcopy(b, nm.f("txt.blk.%d.norm1.weight", i),
                       nm.ckpt("%s.blocks.%d.norm1.weight", pre, i), RAD_F32, { D },
                       RAD_ACCESS_PER_REQUEST, grp);
        L.w_n2 = wcopy(b, nm.f("txt.blk.%d.norm2.weight", i),
                       nm.ckpt("%s.blocks.%d.norm2.weight", pre, i), RAD_F32, { D },
                       RAD_ACCESS_PER_REQUEST, grp);
        L.w_qn = wcopy(b, nm.f("txt.blk.%d.q_norm.weight", i),
                       nm.ckpt("%s.blocks.%d.q_norm.weight", pre, i), RAD_F32, { hd },
                       RAD_ACCESS_PER_REQUEST, grp);
        L.w_kn = wcopy(b, nm.f("txt.blk.%d.k_norm.weight", i),
                       nm.ckpt("%s.blocks.%d.k_norm.weight", pre, i), RAD_F32, { hd },
                       RAD_ACCESS_PER_REQUEST, grp);

        L.op_n1 = dit_rmsnorm(b, T, D, eps, L.w_n1, m.b_xt, m.b_xh);
        L.op_qkv = dit_dense_bias(b, nm, nm.ckpt("txt.%d.qkv", i),
                                  nm.ckpt("%s.blocks.%d.qkv", pre, i), 3 * qd, D, T, m.b_xh,
                                  m.b_xqg, &L.w_qkv, &L.w_qkv_b, RAD_ACCESS_PER_REQUEST, grp);
        /* The qkv row is one [q | k | v] of q_head rows: the norms and the rope both read it at
         * its own pitch, so they are the DiT's `qk_norm_rope` in place over the fused row
         * (the four separate norm and rope ops it replaces cannot address a fused row's middle
         * third). Its rope is the DiT's: axial, `16 16 16 16`, full head_dim, the same theta. */
        L.op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                           RAD_INT("n_head", nh), RAD_INT("n_head_kv", nhk),
                                           RAD_F64("theta", g.theta), RAD_F64("eps", eps),
                                           RAD_STR("mode", "axial"), RAD_INT("rotary_dim", hd),
                                           RAD_STR("sections", "16 16 16 16")),
                                RAD_WEIGHTS(L.w_qn, L.w_kn)),
                      { m.b_xqg }, { m.b_xqg });
        L.op_attn = dit_attn_dense(b, "attn_dense", T, hd, nh / nhk, 0, { m.b_xqg }, m.b_xa, T);
        L.op_o = dit_dense_bias(b, nm, nm.ckpt("txt.%d.proj", i),
                                nm.ckpt("%s.blocks.%d.proj", pre, i), D, qd, T, m.b_xa, m.b_xadd,
                                &L.w_o, &L.w_o_b, RAD_ACCESS_PER_REQUEST, grp);
        L.op_add1 = add_op(b, T, D, m.b_xt, m.b_xadd, m.b_xt);
        L.op_n2 = dit_rmsnorm(b, T, D, eps, L.w_n2, m.b_xt, m.b_xh);
        /* ffn_gate and ffn_up as one [gate | up] row. */
        RAD_ARCH_TRY(map_concat(b, nm.f("txt.%d.gateup.weight", i),
                                { nm.ckpt("%s.blocks.%d.ffn_gate.weight", pre, i),
                                  nm.ckpt("%s.blocks.%d.ffn_up.weight", pre, i) }, 0));
        RAD_ARCH_TRY(map_concat(b, nm.f("txt.%d.gateup.bias", i),
                                { nm.ckpt("%s.blocks.%d.ffn_gate.bias", pre, i),
                                  nm.ckpt("%s.blocks.%d.ffn_up.bias", pre, i) }, 0));
        L.w_gu = decl_w(b, nm.f("txt.%d.gateup.weight", i), RAD_BF16, { 2 * ff, D },
                        RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(grp));
        L.w_gu_b = decl_w(b, nm.f("txt.%d.gateup.bias", i), RAD_BF16, { 2 * ff },
                          RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(grp));
        L.op_gu = gemm_bias_op(b, T, 2 * ff, D, L.w_gu, L.w_gu_b, m.b_xh, m.b_xgu);
        L.op_situ = situ(b, T, ff, m.b_xgu, m.b_xff);
        L.op_dn = dit_dense_bias(b, nm, nm.ckpt("txt.%d.dn", i),
                                 nm.ckpt("%s.blocks.%d.ffn_down", pre, i), D, ff, T, m.b_xff,
                                 m.b_xadd, &L.w_dn, &L.w_dn_b, RAD_ACCESS_PER_REQUEST, grp);
        L.op_add2 = add_op(b, T, D, m.b_xt, m.b_xadd, m.b_xt);
        if (!L.op_n1 || !L.op_qkv || !L.op_qkr ||
            !L.op_attn || !L.op_o || !L.op_add1 || !L.op_n2 || !L.op_gu || !L.op_situ ||
            !L.op_dn || !L.op_add2)
            return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* ================================================================== the DiT */
static int declare_dit(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t R = m.pass_rows, D = g.n_embd, hd = g.head_dim, qd = g.q_dim(), C = m.C;
    const int64_t S = 2 * kMaxLanes * 2;
    const int gx = kGrpDit;
    const double eps = rad_meta_getf(meta, "transformer.eps", 1e-6);
    const int64_t fd = rad_meta_geti(meta, "transformer.freq_dim", 256);
    /* One branch a rank (Model::bp): whole weights and no collective inside a block. */
    const int sh_row = m.bp ? RAD_SHARD_NONE : RAD_SHARD_ROW;
    const int sh_col = m.bp ? RAD_SHARD_NONE : RAD_SHARD_COL;

    m.b_tpr  = decl_b(b, nm.f("dit.tproj"), RAD_BF16, { S, fd });
    m.b_te1  = decl_b(b, nm.f("dit.te1"), RAD_BF16, { S, D });
    m.b_te1s = decl_b(b, nm.f("dit.te1s"), RAD_BF16, { S, D });
    m.b_temb = decl_b(b, nm.f("dit.temb"), RAD_BF16, { S, D });
    m.b_mod  = decl_b(b, nm.f("dit.mod"), RAD_BF16, { S, 6 * D });
    m.b_head = decl_b(b, nm.f("dit.head"), RAD_BF16, { S, 2 * D });
    /* The reference's own embedding: `cat((cos, sin))` of the DIFFUSERS TIMESTEP of sigma --
     * t' = 1000 * sigma, the value `scheduler.timesteps` hands the transformer (FlowMatchEuler's
     * explicit-sigma convention: timesteps = sigmas * num_train_timesteps), and the transformer
     * computes the sinusoid of it as it stands -- over 10000^-i/128, in f64 on the host side and
     * rounded once to bf16. A scale of 1 would feed raw sigma and the modulation would be
     * noise. */
    m.op_temb = rw(b, RAD_OP(b, "timestep_embed",
                             RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", fd),
                                        RAD_F64("scale", 1000.0), RAD_F64("max_period", 10000.0),
                                        RAD_INT("round", 0), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   {}, { m.b_tpr });
    m.op_t1 = dit_dense_bias(b, nm, "dit.t1", "transformer.time_embedding.0", D, fd, S, m.b_tpr,
                             m.b_te1, &m.w_t1, &m.w_t1_b, RAD_ACCESS_PER_REQUEST, gx);
    m.op_ts = unary(b, "silu", S, D, m.b_te1, m.b_te1s);
    m.op_t2 = dit_dense_bias(b, nm, "dit.t2", "transformer.time_embedding.2", D, D, S, m.b_te1s,
                             m.b_temb, &m.w_t2, &m.w_t2_b, RAD_ACCESS_PER_REQUEST, gx);
    m.op_mod = dit_dense_bias(b, nm, "dit.mod", "transformer.shared_block_modulation", 6 * D, D, S,
                              m.b_temb, m.b_mod, &m.w_mod, &m.w_mod_b, RAD_ACCESS_PER_REQUEST, gx);
    m.op_head = dit_dense_bias(b, nm, "dit.head", "transformer.video_head_modulation", 2 * D, D, S,
                               m.b_temb, m.b_head, &m.w_head, &m.w_head_b, RAD_ACCESS_PER_REQUEST,
                               gx);
    /* `rope.bands`, kept so the container is self-describing: it is the derived ladder
     * (10000^-i/16, bit for bit), which the rope op computes from `theta`. */
    m.w_bands = wcopy(b, nm.f("dit.rope.bands"), nm.ckpt("transformer.rope.bands"), RAD_F32,
                      { 16 }, RAD_ACCESS_RARE, gx);
    if (!m.op_temb || !m.op_t1 || !m.op_ts || !m.op_t2 || !m.op_mod || !m.op_head || !m.w_bands)
        return RAD_E_INVAL;

    /* ---- the rows */
    m.b_h    = decl_b(b, nm.f("dit.h"), RAD_BF16, { R, D });
    m.b_hm   = decl_b(b, nm.f("dit.hm"), RAD_BF16, { R, D });
    m.b_qkv  = decl_b(b, nm.f("dit.qkv"), RAD_BF16, { R, 3 * qd });
    m.b_attn = decl_b(b, nm.f("dit.attn"), RAD_BF16, { R, qd });
    m.b_ao   = decl_b(b, nm.f("dit.ao"), RAD_BF16, { R, D });
    m.b_gu   = decl_b(b, nm.f("dit.gu"), RAD_BF16, { R, 2 * g.n_ff });
    m.b_ff   = decl_b(b, nm.f("dit.ff"), RAD_BF16, { R, g.n_ff });
    m.b_hi   = decl_b(b, nm.f("dit.himg"), RAD_BF16, { R, D });
    m.b_v    = decl_b(b, nm.f("dit.out"), RAD_BF16, { R, C });
    m.b_lat  = decl_b(b, nm.f("dit.lat"), RAD_BF16, { R, C });
    m.a_hm.x   = m.b_hm;
    m.a_attn.x = m.b_attn;
    m.a_ffn.x  = m.b_ff;
    RAD_ARCH_TRY(m.a_hm.declare_pair(b, nm, g, "dit.hm", D, R, m.i8, m.g8, "had_quant_act_i8g"));
    RAD_ARCH_TRY(m.a_attn.declare_pair(b, nm, g, "dit.attn", qd, R, m.i8, m.g8,
                                       "had_quant_act_i8g"));
    RAD_ARCH_TRY(m.a_ffn.declare_pair(b, nm, g, "dit.ff", g.n_ff, R, m.i8, m.g8,
                                      "gated_had_quant_i8g"));
    RAD_ARCH_TRY(m.q_hm.declare(b, g, m.a_hm, D));
    RAD_ARCH_TRY(m.q_attn.declare(b, g, m.a_attn, qd));
    RAD_ARCH_TRY(m.q_ffn.declare(b, g, m.a_ffn, g.n_ff));

    m.b_store = decl_b(b, nm.f("dit.store"), RAD_BF16, { 2 * kMaxLanes * 2 * m.cond_rows, D },
                       RAD_BUF_PERSIST);
    m.op_rows = rows_op(b, "gather_rows2", R, D, { m.b_store, m.b_ao }, { m.b_h });
    /* `lane_store`: one conditioning's rows into every lane's cell of the store at this branch, at
     * `(2 * lane + branch) * cond_rows` (a `stride` of 2 * cond_rows from the branch's offset). */
    m.op_store_t = dit_lane_store(b, m.cond_rows, D, 2 * m.cond_rows, "bf16", m.b_xt, m.b_store);

    /* ---- the input: the image's latent rows through video_embedder */
    m.op_ti = dit_dense_bias(b, nm, "dit.ti", "transformer.video_embedder", D, C, R, m.b_lat,
                             m.b_ao, &m.w_ti, &m.w_ti_b, RAD_ACCESS_PER_REQUEST, gx);
    /* `gather_rows2`: the joint pass's `src` row by row -- a conditioning row from the store, or
     * (a negative index) one of the image's rows, in the compact image order. */
    m.op_imgrows = rows_op(b, "gather_rows", R, D, { m.b_h }, { m.b_hi });

    /* ---- the reference pictures' keys and values, an entry's own joined to them, and the plan
     * arrays that address both (plan_refs) */
    /* An entry's keys are its rows and the pictures'. */
    const int64_t KR = R + 2 * kMaxLanes * m.ref_rows;
    if (m.max_refs) {
        const int64_t E = 2 * kMaxLanes + 1;
        m.b_kv   = decl_b(b, nm.f("dit.refkv"), RAD_BF16, { g.n_layer * m.ref_rows, 2 * qd },
                          RAD_BUF_PERSIST);
        m.b_kvj  = decl_b(b, nm.f("dit.kvj"), RAD_BF16, { KR, 2 * qd });
        m.b_jsrc = decl_b(b, nm.f("dit.jsrc"), RAD_I32, { R }, RAD_BUF_PERSIST);
        m.b_jcu  = decl_b(b, nm.f("dit.jcu"), RAD_I32, { E }, RAD_BUF_PERSIST);
        m.b_jck  = decl_b(b, nm.f("dit.jck"), RAD_I32, { E }, RAD_BUF_PERSIST);
        m.b_jkv  = decl_b(b, nm.f("dit.jkv"), RAD_I32, { KR }, RAD_BUF_PERSIST);
        m.b_jimg = decl_b(b, nm.f("dit.jimg"), RAD_I32, { R }, RAD_BUF_PERSIST);
        m.b_kidx = decl_b(b, nm.f("dit.kidx"), RAD_I32, { m.ref_rows }, RAD_BUF_PERSIST);
        m.b_rcu  = decl_b(b, nm.f("dit.rcu"), RAD_I32, { 2 }, RAD_BUF_PERSIST);
    }

    /* ---- the blocks */
    m.dit.resize((size_t)g.n_layer);
    const char* pre = "transformer.layers";
    for (int64_t l = 0; l < g.n_layer; ++l) {
        DitLayer& L = m.dit[(size_t)l];
        const int li = (int)l;
        const int grp = kGrpDit + 1 + li;
        /* bf16 gains: `rms_mod`'s kernel takes the gain as bf16 (`rms_mod_launch` refuses any
         * other dtype, libr4d/r4d_video.hip), and the checkpoint's f32 gains are within a bf16
         * ulp. */
        L.w_n1 = wcopy(b, nm.f("dit.blk.%d.norm1.weight", li),
                       nm.ckpt("%s.%d.norm1.weight", pre, li), RAD_BF16, { D },
                       RAD_ACCESS_PER_TOKEN, grp);
        L.w_n2 = wcopy(b, nm.f("dit.blk.%d.norm2.weight", li),
                       nm.ckpt("%s.%d.norm2.weight", pre, li), RAD_BF16, { D },
                       RAD_ACCESS_PER_TOKEN, grp);
        L.w_qn = wcopy(b, nm.f("dit.blk.%d.q_norm.weight", li),
                       nm.ckpt("%s.%d.q_norm.weight", pre, li), RAD_F32, { hd },
                       RAD_ACCESS_PER_TOKEN, grp);
        L.w_kn = wcopy(b, nm.f("dit.blk.%d.k_norm.weight", li),
                       nm.ckpt("%s.%d.k_norm.weight", pre, li), RAD_F32, { hd },
                       RAD_ACCESS_PER_TOKEN, grp);
        /* `rms_mod`: the branch gated in, the RMS norm with its gain, then (1 + scale) and the
         * shift, from the six-row modulation table (`b_mod`, sliced per branch below). */
        auto blk_rmod = [&](rad_weight w, int gated) {
            return rw(b, RAD_OP(b, "rms_mod",
                                RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", D),
                                           RAD_F64("eps", eps), RAD_INT("gated", gated),
                                           RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w)),
                      { m.b_ao, m.b_h, m.b_mod }, { m.b_hm });
        };
        L.op_n1 = blk_rmod(L.w_n1, l > 0 ? 1 : 0);
        if (li > 0)
            RAD_ARCH_TRY(L.qkv.probe(b, nm, g, nm.f("dit.blk.%d.attn_qkv", li),
                                     { nm.ckpt("%s.%d.proj.q.weight", pre, li),
                                       nm.ckpt("%s.%d.proj.k.weight", pre, li),
                                       nm.ckpt("%s.%d.proj.v.weight", pre, li) }));
        RAD_ARCH_TRY(L.qkv.declare(b, nm, g, nm.f("dit.blk.%d.attn_qkv", li), 3 * qd, D,
                                   sh_row, grp_layer(grp),
                                   { nm.ckpt("%s.%d.proj.q.weight", pre, li),
                                     nm.ckpt("%s.%d.proj.k.weight", pre, li),
                                     nm.ckpt("%s.%d.proj.v.weight", pre, li) },
                                   m.a_hm, m.b_qkv, 0, { qd, qd, qd }));
        L.op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                                RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("head_dim", hd),
                                           RAD_INT("n_head", g.n_head),
                                           RAD_INT("n_head_kv", g.n_head_kv),
                                           RAD_F64("theta", g.theta), RAD_F64("eps", eps),
                                           RAD_STR("mode", "axial"), RAD_INT("rotary_dim", hd),
                                           RAD_STR("sections", "16 16 16 16")),
                                RAD_WEIGHTS(L.w_qn, L.w_kn)),
                      { m.b_qkv }, { m.b_qkv });
        L.op_attn = dit_attn_dense(b, "attn_dense", R, hd, g.gqa(), 0, { m.b_qkv }, m.b_attn, R);
        if (m.max_refs) {
            L.op_kvcap = rows_op(b, "gather_rows", m.ref_rows, 2 * qd, { m.b_qkv }, { m.b_kv });
            L.op_kvj = rows_op(b, "gather_rows2", KR, 2 * qd, { m.b_kv, m.b_qkv }, { m.b_kvj });
            L.op_xattn = dit_attn_dense(b, "attn_cross", R, hd, g.gqa(), 0, { m.b_qkv, m.b_kvj },
                                        m.b_attn);
            if (!L.op_kvcap || !L.op_kvj || !L.op_xattn) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(L.o.probe(b, nm, g, nm.f("dit.blk.%d.attn_output", li),
                               { nm.ckpt("%s.%d.proj.o.weight", pre, li) }));
        RAD_ARCH_TRY(L.o.declare(b, nm, g, nm.f("dit.blk.%d.attn_output", li), D, qd,
                                 sh_col, grp_layer(grp),
                                 { nm.ckpt("%s.%d.proj.o.weight", pre, li) }, m.a_attn, m.b_ao));
        L.op_ar1 = m.bp ? 0 : decl_all_reduce_tp(b, g, m.b_ao, R);
        L.op_n2 = blk_rmod(L.w_n2, 1);
        /* The checkpoint's `ffn_up_gate` is [up | gate] and `situ_mul` reads [gate | up], so the
         * map swaps the halves (as minimaxh3 does for its SwiGLU), under a name of its own
         * (`ffn_gateup`) so that `rad-convert --reuse` cannot carry an up-first entry over. The
         * int8 containers quantise the mapped rows, and a LoRA's B rows follow the swap as row
         * pieces. No probe(): it would map the weight again, and the DiT's precision is read off
         * `attn_qkv`. */
        const char* fsrc = nm.ckpt("%s.%d.proj.ffn_up_gate.weight", pre, li);
        const int64_t ffa = g.world > 1 ? g.n_ff_all : g.n_ff;
        RAD_ARCH_TRY(map_rows(b, nm.f("dit.blk.%d.ffn_gateup.weight", li),
                              { { fsrc, (int)ffa, ffa }, { fsrc, 0, ffa } }));
        L.gate_up.mapped = true;
        RAD_ARCH_TRY(L.gate_up.declare(b, nm, g, nm.f("dit.blk.%d.ffn_gateup", li), 2 * g.n_ff,
                                       D, sh_row, grp_layer(grp), { fsrc }, m.a_hm, m.b_gu,
                                       0, { g.n_ff, g.n_ff }));
        L.op_situ = situ(b, R, g.n_ff, m.b_gu, m.b_ff);
        RAD_ARCH_TRY(L.down.probe(b, nm, g, nm.f("dit.blk.%d.ffn_down", li),
                                  { nm.ckpt("%s.%d.proj.ffn_down.weight", pre, li) }));
        RAD_ARCH_TRY(L.down.declare(b, nm, g, nm.f("dit.blk.%d.ffn_down", li), D, g.n_ff,
                                    sh_col, grp_layer(grp),
                                    { nm.ckpt("%s.%d.proj.ffn_down.weight", pre, li) },
                                    m.a_ffn, m.b_ao));
        L.op_ar2 = m.bp ? 0 : decl_all_reduce_tp(b, g, m.b_ao, R);
    }

    m.w_fn = wcopy(b, nm.f("dit.fn.weight"), nm.ckpt("transformer.final_norm_video.weight"),
                   RAD_BF16, { D }, RAD_ACCESS_PER_REQUEST, gx);
    m.w_fl = wcopy(b, nm.f("dit.fl.weight"), nm.ckpt("transformer.final_linear_video.weight"),
                   RAD_BF16, { C, D }, RAD_ACCESS_PER_REQUEST, gx);
    /* The LAST block's feed-forward branch gated into the joint rows: every block defers its FFN
     * residual to the NEXT block's `rms_mod` (`x = bf16(x + bf16(g y))`), so after block 41 that
     * branch sits in `b_ao` and nothing adds it -- the head would then read the image rows missing
     * block 41's FFN contribution. The reference adds it inside the block itself
     * (`x = x + down(situ(...)) * gate_f`), and the gate is the shared modulation's `gate_f` row
     * (krea2 issues the same trailing `gate_add`). */
    m.op_gfin = dit_gate_add(b, R, D, "none", { m.b_ao, m.b_mod, m.b_h }, m.b_h);
    m.op_fin = rw(b, RAD_OP(b, "rms_mod",
                            RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", D), RAD_F64("eps", eps),
                                       RAD_INT("gated", 0), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(m.w_fn)),
                  { m.b_hi, m.b_head }, { m.b_hm });
    m.op_pout = gemm_op(b, R, C, D, m.w_fl, m.b_hm, m.b_v);
    if (!m.w_fn || !m.w_fl || !m.op_fin || !m.op_gfin || !m.op_pout) return RAD_E_INVAL;

    /* ---- the sampler: the latents in bf16, as every sibling image plugin keeps them. libr4d's
     * `flow_euler` -- the opacity compositing, the guidance combine and the preview in one pass --
     * has a bf16 form only; the reference keeps f32 throughout (see THE SAMPLER above for the
     * measured cost, 34.0 dB PSNR, and for what an f32 sampler would need: the combine and the step
     * composed by hand). */
    const int64_t LR = (int64_t)kMaxLanes * m.max_tok;
    m.b_state = decl_b(b, nm.f("lat_state"), RAD_BF16, { LR, C }, RAD_BUF_PERSIST);
    m.b_prev  = decl_b(b, nm.f("lat_preview"), RAD_BF16, { LR, C }, RAD_BUF_PERSIST);
    m.b_pos   = decl_b(b, nm.f("dit.posf"), RAD_F32, { 4, R }, RAD_BUF_PERSIST, RAD_DOMAIN_HOST);
    /* The first entry's positions alone, plane-pitched by its own rows, for the skip layer's
     * sliced issue: the negative branch skips block 22, so that block runs over the positive
     * entry's rows only (the reference's default `uncond_skip_layers=(22,)`). */
    m.b_posc  = decl_b(b, nm.f("dit.posfc"), RAD_F32, { 4, R }, RAD_BUF_PERSIST, RAD_DOMAIN_HOST);
    m.op_randn   = dit_randn_lanes(b, R, C, m.max_tok, m.b_state);
    m.op_lgather = dit_lane_gather(b, R, C, m.max_tok, m.b_state, m.b_lat);
    if (m.bp) {
        /* The one collective of a denoising step: each rank's velocity rows to the other, so both
         * take the same Euler step. A rank contributes one entry's image rows of a guided pass, or
         * the whole (identical) set of an unguided one, whose second copy nothing reads. */
        m.b_vall = decl_b(b, nm.f("dit.vall"), RAD_BF16, { 2 * R, C });
        m.op_vgather = rw(b, RAD_OP(b, "all_gather",
                                    RAD_PARAMS(RAD_INT("world_size", g.world),
                                               RAD_RANGE("numel", C, R * C),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                          { m.b_v }, { m.b_vall });
        if (!m.b_vall || !m.op_vgather) return RAD_E_INVAL;
    }
    m.op_euler   = dit_flow_euler(b, R, C, m.max_tok, m.bp ? m.b_vall : m.b_v, m.b_state,
                                  m.b_prev);
    if (!m.op_randn || !m.op_lgather || !m.op_euler) return RAD_E_INVAL;
    return RAD_OK;
}

/* ================================================================== the checkpoint's unused parts */
/* The VAE encoder's modules under the names the containers hold them by (the `venc.` prefix, as
 * declare_unused first wrote them), each with the checkpoint module it maps and its `.weight`'s
 * shape; every module has a `.bias` of the shape's first extent. */
struct EncModule {
    std::string dn, ck;
    std::vector<int64_t> shape;
};

static std::vector<EncModule> encoder_modules(const RadModelMeta* meta) {
    const int64_t zd = rad_meta_geti(meta, "vae.latent_channels", 32);
    const int64_t nres = rad_meta_geti(meta, "vae.layers_per_block", 2);
    const int64_t chs[4] = { 128, 256, 512, 512 };
    std::vector<EncModule> v;
    char dn[96], ck[128];
    auto add = [&](std::vector<int64_t> shape) { v.push_back({ dn, ck, std::move(shape) }); };
    std::snprintf(dn, sizeof dn, "venc.conv_in");
    std::snprintf(ck, sizeof ck, "vae.encoder.conv_in");
    add({ chs[0], 3, 3, 3 });
    for (int i = 0; i < 4; ++i) {
        const int64_t cin = i ? chs[i - 1] : chs[0], cout = chs[i];
        for (int r = 0; r < (int)nres; ++r) {
            const int64_t ci = r ? cout : cin;
            const struct { const char* d; const char* c; std::vector<int64_t> shape; } parts[] = {
                { "n1", "norm1", { ci } },
                { "c1", "conv1", { cout, ci, 3, 3 } },
                { "n2", "norm2", { cout } },
                { "c2", "conv2", { cout, cout, 3, 3 } },
            };
            for (const auto& q : parts) {
                std::snprintf(dn, sizeof dn, "venc.d%d.r%d.%s", i, r, q.d);
                std::snprintf(ck, sizeof ck, "vae.encoder.down_blocks.%d.resnets.%d.%s", i, r, q.c);
                add(q.shape);
            }
            if (r == 0 && cin != cout) {
                std::snprintf(dn, sizeof dn, "venc.d%d.r%d.sc", i, r);
                std::snprintf(ck, sizeof ck, "vae.encoder.down_blocks.%d.resnets.%d.conv_shortcut",
                              i, r);
                add({ cout, cin, 1, 1 });
            }
        }
        if (i < 3) {
            std::snprintf(dn, sizeof dn, "venc.d%d.ds", i);
            std::snprintf(ck, sizeof ck, "vae.encoder.down_blocks.%d.downsamplers.0.conv", i);
            add({ cout, cout, 3, 3 });
        }
    }
    for (int i = 0; i < 2; ++i)
        for (const char* q : { "norm1", "conv1", "norm2", "conv2" }) {
            std::snprintf(dn, sizeof dn, "venc.m.r%d.%s", i, q);
            std::snprintf(ck, sizeof ck, "vae.encoder.mid_block.resnets.%d.%s", i, q);
            add(q[0] == 'n' ? std::vector<int64_t>{ 512 } : std::vector<int64_t>{ 512, 512, 3, 3 });
        }
    const struct { const char* d; const char* c; std::vector<int64_t> shape; } tail[] = {
        { "venc.m.gn", "vae.encoder.mid_block.attentions.0.group_norm", { 512 } },
        { "venc.m.to_q", "vae.encoder.mid_block.attentions.0.to_q", { 512, 512 } },
        { "venc.m.to_k", "vae.encoder.mid_block.attentions.0.to_k", { 512, 512 } },
        { "venc.m.to_v", "vae.encoder.mid_block.attentions.0.to_v", { 512, 512 } },
        { "venc.m.o", "vae.encoder.mid_block.attentions.0.to_out.0", { 512, 512 } },
        { "venc.out_norm", "vae.encoder.conv_norm_out", { 512 } },
        { "venc.out", "vae.encoder.conv_out", { 2 * zd, 512, 3, 3 } },
        { "venc.q", "vae.quant_conv", { 2 * zd, 2 * zd, 1, 1 } },
    };
    for (const auto& q : tail) {
        std::snprintf(dn, sizeof dn, "%s", q.d);
        std::snprintf(ck, sizeof ck, "%s", q.c);
        add(q.shape);
    }
    return v;
}

/* model_index.json names the whole Qwen3.5 model and the whole AutoencoderKLFlux2, and rad-convert
 * writes every declared weight -- so the vision tower, and without the `references` option the VAE
 * encoder, are declared here as plain weights with no op that reads them. A declared-but-unissued
 * weight keeps the container self-describing while the converter's "read by no declared weight"
 * report stays empty. The cost is ~0.9 GB (the vision tower) and ~35 MB (the encoder) of
 * container; a converter rule for known-unused tensors would be the cleaner fix. */
static int declare_unused(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Names& nm = m.nm;
    auto plain = [&](const char* name, const char* src, std::initializer_list<int64_t> shape,
                     int grp) -> int {
        return wcopy(b, name, src, RAD_BF16, shape, RAD_ACCESS_RARE, grp) ? RAD_OK : RAD_E_INVAL;
    };
    auto plain_wb = [&](const char* dn, const char* src, std::initializer_list<int64_t> shape,
                        int grp) -> int {
        RAD_ARCH_TRY(plain(nm.f("%s.weight", dn), nm.ckpt("%s.weight", src), shape, grp));
        return plain(nm.f("%s.bias", dn), nm.ckpt("%s.bias", src), { *shape.begin() }, grp);
    };
    const char* vp = "visual";
    if (rad_meta_geti(meta, "vision_config.depth", 0) > 0) {
        const int64_t depth = rad_meta_geti(meta, "vision_config.depth", 0);
        const int64_t w = rad_meta_geti(meta, "vision_config.hidden_size", 1152);
        const int64_t ff = rad_meta_geti(meta, "vision_config.intermediate_size", 4304);
        const int64_t mp = rad_meta_geti(meta, "vision_config.spatial_merge_size", 2);
        const int64_t wm = w * mp * mp;
        RAD_ARCH_TRY(plain_wb("v.patch", nm.ckpt("%s.patch_embed.proj", vp),
                              { w, 3, 2, 16, 16 }, kGrpVision));
        RAD_ARCH_TRY(plain(nm.f("v.pos.weight"), nm.ckpt("%s.pos_embed.weight", vp), { 2304, w },
                           kGrpVision));
        struct VSpec { const char* dn; const char* ck; int64_t r; int64_t c; };
        const VSpec blk[] = {
            { "n1",  "norm1",          w,     0  },
            { "n2",  "norm2",          w,     0  },
            { "qkv", "attn.qkv",       3 * w, w  },
            { "o",   "attn.proj",      w,     w  },
            { "fc1", "mlp.linear_fc1", ff,    w  },
            { "fc2", "mlp.linear_fc2", w,     ff },
        };
        for (int64_t l = 0; l < depth; ++l) {
            const int li = (int)l;
            for (const VSpec& s : blk) {
                const char* dn = nm.ckpt("v.blk.%d.%s", li, s.dn);
                const char* ck = nm.ckpt("%s.blocks.%d.%s", vp, li, s.ck);
                RAD_ARCH_TRY(s.c ? plain_wb(dn, ck, { s.r, s.c }, kGrpVision)
                                 : plain_wb(dn, ck, { s.r }, kGrpVision));
            }
        }
        RAD_ARCH_TRY(plain_wb("v.m.norm", nm.ckpt("%s.merger.norm", vp), { w }, kGrpVision));
        RAD_ARCH_TRY(plain_wb("v.m.fc1", nm.ckpt("%s.merger.linear_fc1", vp),
                              { wm, wm }, kGrpVision));
        RAD_ARCH_TRY(plain_wb("v.m.fc2", nm.ckpt("%s.merger.linear_fc2", vp),
                              { 4096, wm }, kGrpVision));
    }
    /* The VAE's encoder, which declare_encoder declares under the same names with the option. */
    if (!m.max_refs)
        for (const EncModule& e : encoder_modules(meta)) {
            const char* dn = e.dn.c_str();
            const char* ck = e.ck.c_str();
            const std::vector<int64_t>& s = e.shape;
            RAD_ARCH_TRY(s.size() == 1   ? plain_wb(dn, ck, { s[0] }, kGrpVae)
                         : s.size() == 2 ? plain_wb(dn, ck, { s[0], s[1] }, kGrpVae)
                                         : plain_wb(dn, ck, { s[0], s[1], s[2], s[3] }, kGrpVae));
        }
    return RAD_OK;
}

/* ================================================================== the reference pictures */
/* FLUX.2's VAE encoder over a reference picture, under the `venc.` names the containers hold it by
 * (encoder_modules), then `video_embedder` into the pass's rows. Declared after the DiT, so the
 * rows the embedder writes outlive the encoder's own buffers. */
static int declare_encoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    for (const EncModule& e : encoder_modules(meta)) {
        m.enc_names[e.ck + ".weight"] = e.dn + ".weight";
        m.enc_names[e.ck + ".bias"] = e.dn + ".bias";
    }
    m.enc.declared_as = [&m](const char* src) -> const char* {
        const auto it = m.enc_names.find(src);
        return it == m.enc_names.end() ? nullptr : m.nm.f("%s", it->second.c_str());
    };
    RAD_ARCH_TRY(flux2_vae_declare_enc(b, meta, m.nm, m.enc, &m.venc, ref_tokens_max() * 256,
                                       kGrpVae));
    m.op_ri = gemm_bias_op(b, m.venc.tok, m.gd.n_embd, m.C, m.w_ti, m.w_ti_b, m.venc.b_lat,
                           m.b_h);
    return m.op_ri ? RAD_OK : RAD_E_INVAL;
}

/* ================================================================== the decoder */
/* FLUX.2's VAE decoder: the latent denormalised by the BatchNorm over the packed width, unpacked
 * 2x2 to 32 channels, then GroupNorm residual blocks, the mid-block attention and nearest-neighbour
 * upsampling, run whole on every rank (arch/common/rad_block_flux2_vae.h). */
static int declare_vae(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    const int64_t NT = m.max_tok;
    const int64_t zc = rad_meta_geti(meta, "vae.latent_channels", 32);
    const double bn_eps = rad_meta_getf(meta, "vae.batch_norm_eps", 1e-4);
    /* The encoder's BatchNorm statistics are the decoder's. */
    m.vin.w_mean = m.venc.w_mean;
    m.vin.w_std  = m.venc.w_std;
    RAD_ARCH_TRY(flux2_vae_declare_in(b, m.nm, &m.vin, NT, m.C, zc, bn_eps, m.b_state, m.b_prev,
                                      &m.b_dl, &m.b_din, &m.b_cu4));
    m.zc = zc;
    return flux2_vae_declare_dec(b, meta, m.nm, m.dec, &m.vdec, NT * 256, NT, zc, 3, &m.b_din,
                                 m.b_cu4, kGrpVae);
}

/* ================================================================== the model's largest image */
/* A latent token covers 16 x 16 pixels. The pipeline states no image cap of its own, so the bound
 * is 128 x 128 tokens (2048 x 2048, the size the DiT was trained at) unless --image-gen-max-pixels
 * names the operator's. */
enum { kMaxImageTokens = 128 * 128 };

static int64_t image_tokens(int64_t pixels) {
    const int64_t cap = (int64_t)kMaxImageTokens;
    return pixels > 0 ? std::min<int64_t>(cap, pixels / 256) : cap;
}

/* ================================================================== declare */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(check_format(meta));
    /* The trunk's geometry: text_encoder/config.json is the container's model config, so its bare
     * keys (and their `text_config.` aliases) are the Qwen3.5 language model's. */
    RAD_ARCH_TRY(geom_from(m.gt, meta, ctx, "bf16", RAD_BF16));
    Names& nm = m.nm;

    /* ---- the DiT's geometry, off the transformer's own config */
    Geom& gd = m.gd;
    gd = m.gt;
    const int64_t nh = rad_meta_geti(meta, "transformer.num_heads", 24);
    const int64_t dim = rad_meta_geti(meta, "transformer.dim", 3072);
    gd.n_layer       = rad_meta_geti(meta, "transformer.num_layers", 42);
    gd.head_dim      = nh ? dim / nh : 0;
    gd.n_head_all    = nh;
    gd.n_head_kv_all = nh;   /* one joint sequence: every head is a query and a key */
    gd.n_embd        = gd.head_dim * nh;
    gd.n_ff_all      = rad_meta_geti(meta, "transformer.ffn_dim", 8192);
    gd.eps           = (float)rad_meta_getf(meta, "transformer.eps", 1e-6);
    gd.theta         = (float)rad_meta_getf(meta, "transformer.rope_base", 10000.0);
    /* Not the core's multi-component rotary: the positions are (r, f, h, w) and the plugin writes
     * them itself (write_positions). */
    gd.rope_mc       = false;
    gd.wadd          = 0.0f;
    gd.wadd_qk       = 0.0f;
    if (gd.head_dim <= 0 || gd.n_embd <= 0 || gd.n_ff_all <= 0) {
        fprintf(stderr, "radiance: mossimage: transformer.dim %lld over %lld heads is not a "
                        "geometry\n", (long long)dim, (long long)nh);
        return RAD_E_UNSUPPORTED;
    }
    /* Two ranks take a guidance branch each unless the model asks for the weights split (the
     * `tp-split` option), which costs less memory a card and serves an unguided request from
     * both. No other world has a branch a rank. A caller that resolves no options (the tools)
     * gets `auto`. */
    const char* split = rad_param_gets(meta->options, meta->n_options, "tp-split", "auto");
    if (!split) split = "auto";
    if (!std::strcmp(split, "branches") && gd.world != 2) {
        fprintf(stderr, "radiance: mossimage: tp-split: branches gives each of two ranks one of a "
                        "guided step's two passes, and this is tp %d (auto and weights serve any "
                        "tp)\n", gd.world);
        return RAD_E_UNSUPPORTED;
    }
    m.bp = gd.world == 2 && std::strcmp(split, "weights") != 0;
    if (m.bp) {
        /* The DiT whole on each rank: its linears are declared unsharded at the checkpoint's own
         * widths (declare_dit), as the trunk's full attention is at every world. */
        gd.n_head = gd.n_head_all;
        gd.n_ff   = gd.n_ff_all;
        /* The trunk's feed-forward whole as well: it runs once a request, and with nothing split
         * two ranks draw the bytes one rank draws. */
        m.gt.n_ff = m.gt.n_ff_all;
    } else {
        RAD_ARCH_TRY(divide_or_fail(gd.n_head_all, gd.world, "transformer.num_heads", &gd.n_head));
        RAD_ARCH_TRY(divide_or_fail(gd.n_ff_all, gd.world, "transformer.ffn_dim", &gd.n_ff));
    }
    gd.n_head_kv = gd.n_head;
    gd.kv_off = 0;
    if (m.gt.n_layer >= kGrpTxt || gd.n_layer >= kGrpVision - kGrpDit) {
        fprintf(stderr, "radiance: mossimage: %lld trunk and %lld DiT layers overrun the weight "
                        "group ranges\n", (long long)m.gt.n_layer, (long long)gd.n_layer);
        return RAD_E_UNSUPPORTED;
    }
    if (m.gt.n_embd != rad_meta_geti(meta, "transformer.text_dim", 4096)) {
        fprintf(stderr, "radiance: mossimage: the DiT reads %lld-wide conditioning and the trunk "
                        "writes %lld\n",
                (long long)rad_meta_geti(meta, "transformer.text_dim", 0),
                (long long)m.gt.n_embd);
        return RAD_E_INVAL;
    }

    /* ---- what the container holds: bf16 or rotated int8. The first DiT projection
     * states it for the DiT's linears and the trunk's first feed-forward for the trunk's, so the
     * two networks need not agree (the text refiner between them is bf16 in every container). */
    m.dit.resize((size_t)gd.n_layer);
    m.te.resize((size_t)m.gt.n_layer);
    RAD_ARCH_TRY(dit_probe_quant(b, nm, gd, m.dit[0].qkv, "dit.blk.0.attn_qkv",
                                 { nm.ckpt("transformer.layers.0.proj.q.weight"),
                                   nm.ckpt("transformer.layers.0.proj.k.weight"),
                                   nm.ckpt("transformer.layers.0.proj.v.weight") },
                                 &gd.w_bf16, &m.i8, &m.g8));
    RAD_ARCH_TRY(dit_probe_quant(b, nm, m.gt, m.te[0].gate_up, "te.blk.0.ffn_gate_up",
                                 { nm.ckpt("language_model.layers.0.mlp.gate_proj.weight"),
                                   nm.ckpt("language_model.layers.0.mlp.up_proj.weight") },
                                 &m.gt.w_bf16, &m.i8t, &m.g8t));

    m.C = rad_meta_geti(meta, "transformer.latent_channels", 128);
    if (m.C != 4 * rad_meta_geti(meta, "vae.latent_channels", 32)) {
        fprintf(stderr, "radiance: mossimage: %lld latent channels and a %lld-channel VAE is not "
                        "a 2x2 pack\n", (long long)m.C,
                (long long)rad_meta_geti(meta, "vae.latent_channels", 0));
        return RAD_E_UNSUPPORTED;
    }
    m.max_tok = image_tokens(ctx->gen_max_pixels);
    m.max_refs = max_refs_of(meta, ctx->gen_max_refs);
    m.ref_rows = m.max_refs * ref_tokens_max();
    /* The conditioning rides in every denoising step (JOINT_STEP), so a pass is the conditioning
     * and the image together, twice with guidance: `probe()` states that sum to the core, which is
     * what --max-model-len must cover. The core's pass also carries the pictures' rows, which the
     * plugin's pass leaves out; their own pass is `ref_rows` at most. */
    m.cond_rows = kMaxCond;
    m.pass_rows = std::max({ m.gt.max_tok - 2 * m.ref_rows, m.ref_rows,
                             2 * (m.cond_rows + m.max_tok) });

    /* ---- in issue order: the two unused sub-models, the trunk, the text refiner, the DiT, the
     * decoder (whose latent buffers the DiT declares). */
    RAD_ARCH_TRY(declare_unused(b, meta, m));
    /* ---- adapter key names. LoRA files for MOSS-Image name the DiT's linears as the checkpoint
     * does (`layers.N.proj.q`, `.k`, `.v`, `.o`, `.ffn_up_gate`, `.ffn_down`), or with a fused
     * `layers.N.proj.qkv` (`[q | k | v]`), under PEFT's `transformer.` or ComfyUI's
     * `diffusion_model.`. The trunk takes no adapters (the trainers keep the text encoder
     * frozen). */
    {
        const int64_t D = gd.n_embd;
        RAD_ARCH_TRY(lora_names(b, "transformer.", kLoraDiffusionSpellings,
                                { { "layers.#.proj.qkv", "layers.#.proj.q", 0, D, 0 },
                                  { "layers.#.proj.qkv", "layers.#.proj.k", D, 2 * D, 0 },
                                  { "layers.#.proj.qkv", "layers.#.proj.v", 2 * D, 3 * D, 0 } }));
    }
    RAD_ARCH_TRY(declare_te(b, meta, m));
    RAD_ARCH_TRY(declare_txt(b, meta, m));
    RAD_ARCH_TRY(declare_dit(b, meta, m));
    if (m.max_refs) RAD_ARCH_TRY(declare_encoder(b, meta, m));
    RAD_ARCH_TRY(declare_vae(b, meta, m));
    m.b_img = m.vdec.b_img;   /* what a DECODE pass fills, handed to the core */

    /* ---- what the core drives */
    if (!ctx->shape_probe) {
        static thread_local std::string tmpl;
        /* `enable_thinking=True`, the reference's own call: the generation prompt the chat template
         * renders ends with `<think>\n`, so the conditioning carries those extra tokens. Dropping
         * them shifts every text row's position and shortens the prompt the DiT cross-references
         * the image against. */
        tmpl = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n";
        RadGeneratorDecl d{};
        d.name = "moss-image";
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.tmpl_text = tmpl.c_str();
        d.tmpl_edit = tmpl.c_str();
        /* The template's fixed turn is `<|im_start|>user\n` and the reference feeds the whole
         * hidden state through: nothing is dropped. */
        d.drop_prefix = "";
        d.latent_channels = m.C;
        d.latent_scale = 16;
        /* The pipeline checks `height % 16`, not 32. */
        d.size_multiple = 16;
        d.pixel_channels = 3;
        d.slot_rows = 1;
        d.max_tokens = m.max_tok;
        d.max_refs = m.max_refs;
        d.ref_area = kRefArea;
        d.default_width = 1024;
        d.default_height = 1024;
        d.default_steps = 50;
        /* `MOSSImageScheduler`: shift 5.0, no dynamic shifting, the unshifted linspace ending at
         * shift / (num_train_timesteps + shift - 1) = 5/1004, so the last sigma is 25/1024 =
         * 0.0244 at every step count (the core's default 1/n bound would leave 42% of the noise
         * in an 8-step picture). The reference then snaps each shifted sigma to its training
         * grid (multiples of 1/1000, at most 0.0005 away); that is not reproduced: measured
         * against a snapped schedule, it moves a picture no further than a change of rounding
         * order does. */
        d.shift = 5.0;
        d.dyn_shift = 0;
        d.shift_exp = 1;
        d.base_shift = 1.0;
        d.max_shift = 1.0;
        d.base_seq = 256;
        d.max_seq = 4096;
        d.shift_terminal = 0.0;
        d.sigma_lower = 5.0 / 1004.0;
        /* `uncond + s * (cond - uncond)`, so a scale of 1 is off (cfg_original 0). */
        d.default_cfg = 3.0;
        d.cfg_original = 0;
        d.max_lanes = kMaxLanes;
        d.image_out = m.b_img;
        d.cond_rows = m.cond_rows + m.ref_rows;
        if (m.max_refs) d.text_rows = m.cond_rows;
        /* Unused: the positions are the plugin's own [4, rows] buffer. */
        d.rope_hw_scale = 1.0;
        d.rope_text_l = 0;
        /* No padding: one unpadded forward a prompt, as the reference runs it ("to avoid padding
         * effects in Qwen GDN"). */
        d.pad_multiple = 0;
        d.pad_token = -1;
        /* The reference's own default: a guided request that names no negative prompt gets the
         * EMPTY one (MOSSImagePipeline's `negative_prompt=''`), not a refusal. */
        d.default_negative = "";
        RAD_ARCH_TRY(rad_declare_generator(b, &d));
        /* Around the reference's 50 steps at 3. */
        RAD_ARCH_TRY(rad_gen_recommend(b, 30, 50, 2.5, 4.0));
    }

    rad_note(b, "rank %d/%d: MOSS-Image -- trunk %lld layers (%lld heads, %lld KV a rank), a "
                "%lld-block DiT (%lld heads a rank, ff %lld), %s DiT and %s trunk linears, %lld "
                "conditioning and %lld image rows%s",
             m.gt.rank, m.gt.world, (long long)m.gt.n_layer, (long long)m.gt.n_head,
             (long long)m.gt.n_head_kv, (long long)gd.n_layer, (long long)gd.n_head,
             (long long)gd.n_ff, gd.w_bf16 ? "bf16" : m.i8 ? "rotated int8" : "another format",
             m.gt.w_bf16 ? "bf16" : m.i8t ? "rotated int8" : "another format",
             (long long)m.cond_rows, (long long)m.max_tok,
             m.bp ? "; one guidance branch a rank, nothing split" : "");
    if (m.max_refs)
        rad_note(b, "rank %d/%d: MOSS-Image reference pictures: %lld a request, their keys and "
                    "values over %lld rows a block",
                 m.gt.rank, m.gt.world, (long long)m.max_refs, (long long)m.ref_rows);
    return RAD_OK;
}

/* ================================================================== step */
/* The positions the DiT's rotary reads: component-major (r, f, h, w) over four sections of 16
 * bands each. `r` is 0 on every row of every pass; `f` is the row's index among the text rows and
 * the prompt's length on image rows; `h`/`w` are the image token's place in its grid, centred on
 * `(n - 1) / 2`. No core layout produces these, so they are written into the host arena the rope
 * op reads.
 *
 * The pass's segment bounds come from `G->entry_h` and not from `batch->cu_seqlens`: the driver
 * keeps that array in device memory (`B.cu_seqlens = dptr<int32_t>(ri, R_CU)`,
 * `core/gen/driver.cpp:488`, `rad_dev_alloc(..., RAD_MEM_DEVICE)` at `:180`), so dereferencing it
 * here reads a device address on the host and faults. Every row an entry has is host-side
 * knowledge anyway: its conditioning's length and, off the same pixels, `(h/16)*(w/16)` latent
 * tokens -- `latent_scale` 16 makes the driver's `j.tokens` exactly that (`driver.cpp:222`,
 * `:284`). */
static void write_positions(RadCtx* c, const RadBatch* batch, const Model& m, int64_t rows,
                            int64_t c0, int64_t compact, int64_t nr) {
    const RadGenBatch* G = batch->gen_b;
    float* p = (float*)rad_buf_ptr(c, m.b_pos);
    float* q = compact > 0 ? (float*)rad_buf_ptr(c, m.b_posc) : nullptr;
    if (!p || !G) return;
    int64_t r = 0, a = 0;
    for (int64_t e = 0; e < batch->n_seq && r < rows; ++e) {
        /* `entry_h`: the conditioning's rows (with the `nr` reference rows the pass leaves out),
         * the height and width in pixels, the branch. */
        const bool hk = G->entry_h != nullptr;
        const int64_t ntext = hk ? (int64_t)G->entry_h[4 * e] - nr : 0;
        const int64_t h = hk ? (int64_t)G->entry_h[4 * e + 1] / 16 : 0;
        const int64_t w = hk ? (int64_t)G->entry_h[4 * e + 2] / 16 : 0;
        const int64_t z = a + ntext + h * w;
        for (int64_t i = a; i < z && r < rows; ++i, ++r) {
            const int64_t k = i - a;
            float ph = 0.0f, pw = 0.0f;
            if (k >= ntext && h > 0 && w > 0) {
                /* The INTEGER row and column of the latent grid, centred: the reference's
                 * `meshgrid(arange(H), arange(W))` gives row `(k - ntext) / w` and column
                 * `(k - ntext) % w` -- a float division here would hand every image row a
                 * fractional height and rotate each block's q/k by the wrong angle. */
                const int64_t iy = (k - ntext) / w, ix = (k - ntext) % w;
                ph = (float)iy - (float)(h - 1) / 2.0f;
                pw = (float)ix - (float)(w - 1) / 2.0f;
            }
            p[0 * rows + r] = 0.0f;
            p[1 * rows + r] = k < ntext ? (float)k : (float)ntext;
            p[2 * rows + r] = ph;
            p[3 * rows + r] = pw;
            /* The compact mirror of rows [c0, c0 + compact), plane-pitched by its own row count:
             * the skip layer's issue covers the positive entry's rows only (the reference's
             * uncond_skip_layers), and with one branch a rank a rank's issues cover its entry's. */
            if (q && r >= c0 && r < c0 + compact) {
                const int64_t rc = r - c0;
                q[0 * compact + rc] = 0.0f;
                q[1 * compact + rc] = k < ntext ? (float)k : (float)ntext;
                q[2 * compact + rc] = ph;
                q[3 * compact + rc] = pw;
            }
        }
        a = z;
    }
}

/* The positions the text refiner rotates by: (0, i, 0, 0) over the prompt, its `f` the row's index
 * (the reference hands the refiner `rope[:, h*w:]`). */
static void write_text_positions(RadCtx* c, const Model& m, int64_t rows) {
    float* p = (float*)rad_buf_ptr(c, m.b_tpos);
    if (!p) return;
    for (int64_t i = 0; i < rows; ++i) {
        p[0 * rows + i] = 0.0f;
        p[1 * rows + i] = (float)i;
        p[2 * rows + i] = 0.0f;
        p[3 * rows + i] = 0.0f;
    }
}

/* The reference pictures' positions for their pass, plane-pitched by their `rows`: picture k's
 * token at row y and column x of its h x w grid is (k + 1, 0, y - (h - 1) / 2, x - (w - 1) / 2). */
static void write_ref_positions(RadCtx* c, const RadGenBatch* G, const Model& m, int64_t rows) {
    float* p = (float*)rad_buf_ptr(c, m.b_pos);
    if (!p) return;
    int64_t r = 0;
    for (int64_t k = 0; k < G->n_px && r < rows; ++k) {
        const int64_t h = G->px_h[3 * k + 1] / 16, w = G->px_h[3 * k + 2] / 16;
        for (int64_t i = 0; i < h * w && r < rows; ++i, ++r) {
            p[0 * rows + r] = (float)(k + 1);
            p[1 * rows + r] = 0.0f;
            p[2 * rows + r] = (float)(i / w) - (float)(h - 1) / 2.0f;
            p[3 * rows + r] = (float)(i % w) - (float)(w - 1) / 2.0f;
        }
    }
}

static void plan_refs(int64_t S, const int32_t* entry_h, const int32_t* lane, int64_t cond_rows,
                      int64_t nr, RefPlan* p) {
    p->src.clear();
    p->kv.clear();
    p->img.clear();
    p->cu.assign(1, 0);
    p->ck.assign(1, 0);
    int64_t img = 0;
    for (int64_t e = 0; e < S; ++e) {
        const int64_t ntext = entry_h[4 * e] - nr;
        const int64_t ni = (int64_t)(entry_h[4 * e + 1] / 16) * (entry_h[4 * e + 2] / 16);
        const int64_t base = (2 * (int64_t)lane[e] + entry_h[4 * e + 3]) * cond_rows;
        const int64_t row = p->cu.back();
        for (int64_t i = 0; i < ntext; ++i) p->src.push_back((int32_t)(base + i));
        for (int64_t k = 0; k < ni; ++k) {
            p->src.push_back((int32_t)(-(1 + img + k)));
            p->img.push_back((int32_t)(row + ntext + k));
        }
        for (int64_t i = 0; i < ntext + ni; ++i) p->kv.push_back((int32_t)(-(1 + row + i)));
        for (int64_t k = 0; k < nr; ++k) p->kv.push_back((int32_t)k);
        img += ni;
        p->cu.push_back((int32_t)(row + ntext + ni));
        p->ck.push_back((int32_t)(p->ck.back() + ntext + ni + nr));
    }
}

/* Copies a plan made on the host into its device buffer. */
template <typename T>
static bool upload(RadCtx* c, rad_buf buf, const std::vector<T>& v) {
    void* p = rad_buf_ptr(c, buf);
    return p && rad_memcpy_async(p, v.data(), (int64_t)(v.size() * sizeof(T)), rad_stream(c)) >= 0;
}

/* The trunk over the prompt: Qwen3.5's 32 layers, 8 full attention and 24 gated delta nets, from a
 * zero state. Only the last hidden state is read -- no pooling and no final norm, as transformers'
 * `last_hidden_state` is the last layer's output before `language_model.norm`. */
static void step_te(RadCtx* c, const RadBatch* batch, const Model& m) {
    const Geom& g = m.gt;
    const int64_t T = batch->n_tok;
    const int64_t conv_dim = 2 * m.nh_k * m.hk + m.nh_v * m.hv;
    const RadOperand pos = praw2(batch->rope_pos, RAD_I32, 3, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, 2);
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_tx, T));
    for (const TeLayer& L : m.te) {
        RAD_ISSUE(c, L.op_n1, brows(m.b_tx, T), RAD_W(L.w_n1), brows(m.b_th, T));
        m.q_th.step(c, T);
        if (L.full) {
            L.qg.step(c, m.a_th, m.b_tqg, T);
            L.k.step(c, m.a_th, m.b_tk, T);
            L.v.step(c, m.a_th, m.b_tv, T);
            /* The q view of the interleaved projection: head_dim columns of every 2*head_dim. */
            RAD_ISSUE_N(c, L.op_qn, T * m.nh_a, bcol(m.b_tqg, 0, g.head_dim, T),
                        RAD_W(L.w_qn), brows(m.b_tq, T));
            RAD_ISSUE_N(c, L.op_kn, T * m.nhk_a, brows(m.b_tk, T), RAD_W(L.w_kn),
                        brows(m.b_tk, T));
            RAD_ISSUE(c, L.op_rq, brows(m.b_tq, T), pos);
            RAD_ISSUE(c, L.op_rk, brows(m.b_tk, T), pos);
            RAD_ISSUE(c, L.op_attn, brows(m.b_tq, T), brows(m.b_tk, T),
                      brows(m.b_tv, T), cu, brows(m.b_ta, T));
            /* The quantiser AFTER the op that writes the final value: op_gmul multiplies the
             * attention output by the sigmoid gate in place, so codes taken before it would be of
             * the ungated output. */
            RAD_ISSUE_N(c, L.op_sig, T * m.nh_a, bcol(m.b_tqg, g.head_dim, g.head_dim, T),
                        brows(m.b_tgate, T));
            RAD_ISSUE(c, L.op_gmul, brows(m.b_ta, T), brows(m.b_tgate, T), brows(m.b_ta, T));
            m.q_tattn.step(c, T);
            L.o.step(c, m.a_tattn, m.b_tadd, T);
        } else {
            /* Zero the shared conv-state slot before every GDN layer: each layer writes its
             * final (conv_width - 1) tokens back into `m.b_tconv`, and CPU backends (libref/libavx)
             * treat absent `has_init` as warm and read that slot as initial history. */
            RAD_ISSUE_N(c, m.op_conv_zero, 1, brows(m.b_tconv, 1));
            RAD_ISSUE(c, L.op_in, brows(m.b_th, T), RAD_W(L.w_in), brows(m.b_tin, T));
            RAD_ISSUE(c, L.op_z, brows(m.b_th, T), RAD_W(L.w_z), brows(m.b_tz, T));
            /* Sixteen operands, inputs before outputs. `a` and `b_gate` are the last 2*value-head
             * columns of the fused projection row (the separate path every kernel serves). The
             * conv state cache holds one slot for the whole pass -- the window `op_conv_zero`
             * cleared -- so every sequence names slot 0; `has_init` stays absent, the zeroed window
             * being exactly the fresh start. `cache_idx` is optional in the schema, but libr4d's
             * conv_prep dereferences it (`if (!ta || !tb || !cidx) return RAD_E_INVAL`), and an
             * issue-time refusal aborts the step: there is no silent fallback. */
            RAD_ISSUE(c, L.op_prep, brows(m.b_tin, T), RAD_W(L.w_conv), RAD_NONE,
                      RAD_W(L.w_a_log), RAD_W(L.w_dt_bias), brows(m.b_tconv, 1), cu,
                      bcol(m.b_tin, conv_dim, m.nh_v, T),
                      bcol(m.b_tin, conv_dim + m.nh_v, m.nh_v, T),
                      /* `cache_idx` names the conv state slot of each sequence: the pass holds
                       * one sequence (`cu` above carries two rows), so slot 0, and
                       * `cu_seqlens[0]` is 0 by construction. It must be the batch's own array --
                       * device memory the driver uploads from host staging (`core/gen/driver.cpp`:
                       * `B.cu_seqlens = dptr<int32_t>(ri, R_CU)`) -- while a host array of ours is
                       * not in the queue's address space, and `fill` serves only bf16 and f32, so
                       * there is no way to zero an i32 buffer on the card. */
                      praw(batch->cu_seqlens, RAD_I32, 1), RAD_NONE,
                      brows(m.b_tgq, T), brows(m.b_tgk, T), brows(m.b_tgv, T), brows(m.b_tg, T),
                      brows(m.b_tbeta, T));
            RAD_ISSUE(c, L.op_kkt, brows(m.b_tgk, T), brows(m.b_tbeta, T), brows(m.b_tg, T), cu,
                      brows(m.b_tkkt, T));
            RAD_ISSUE(c, L.op_scan, brows(m.b_tgq, T), brows(m.b_tgk, T), brows(m.b_tgv, T),
                      brows(m.b_tkkt, T), brows(m.b_tg, T), brows(m.b_tbeta, T), RAD_NONE, cu,
                      brows(m.b_tgo, T), RAD_NONE, RAD_NONE);
            RAD_ISSUE(c, L.op_sn, brows(m.b_tgo, T), brows(m.b_tz, T), RAD_W(L.w_sn),
                      brows(m.b_tgo, T));
            RAD_ISSUE(c, L.op_out, brows(m.b_tgo, T), RAD_W(L.w_out), brows(m.b_tadd, T));
        }
        RAD_ISSUE(c, L.op_add1, brows(m.b_tx, T), brows(m.b_tadd, T), brows(m.b_tx, T));
        RAD_ISSUE(c, L.op_n2, brows(m.b_tx, T), RAD_W(L.w_n2), brows(m.b_th, T));
        m.q_th.step(c, T);
        L.gate_up.step(c, m.a_th, m.b_tgu, T);
        RAD_ISSUE(c, L.op_silu, brows(m.b_tgu, T), brows(m.b_tff, T));
        /* As above: silu_mul writes `te.ff`, so its quantiser follows it. */
        m.q_tffn.step(c, T);
        L.down.step(c, m.a_tffn, m.b_tadd, T);
        /* A column-sharded down projection leaves a partial sum on each rank. */
        if (L.op_ar) RAD_ISSUE_N(c, L.op_ar, T * g.n_embd, brows(m.b_tadd, T), RAD_NONE);
        RAD_ISSUE(c, L.op_add2, brows(m.b_tx, T), brows(m.b_tadd, T), brows(m.b_tx, T));
    }
    /* `last_hidden_state`: the trunk's own final norm (see op_tnorm's declaration). */
    RAD_ISSUE(c, m.op_tnorm, brows(m.b_tx, T), RAD_W(m.w_tnorm), brows(m.b_tx, T));
}

/* The DiT's two-block text refiner: proj 4096 -> 3072, then two RMS norms, a biased qkv, a biased
 * output projection, a biased SiTU feed-forward and a biased down projection, all with biases (so
 * plain `gemm_nt_bias` rather than the tree's bias-free blocks). */
static void step_txt(RadCtx* c, const RadBatch* batch, const Model& m) {
    /* The whole fused-qkv third width: the refiner is replicated, and `g`'s q_dim() is this
     * rank's (the head counts the kernels check are the whole ones). */
    const int64_t T = batch->n_tok, qd = m.rfn_qd;
    const RadOperand pos = RAD_P_T2(rad_buf_ptr(c, m.b_tpos), RAD_F32, 4, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, 2);
    RAD_ISSUE(c, m.op_tp, brows(m.b_tx, T), RAD_W(m.w_tp), RAD_W(m.w_tp_b), RAD_NONE,
              brows(m.b_xt, T));
    for (const TxtLayer& L : m.txt) {
        RAD_ISSUE(c, L.op_n1, brows(m.b_xt, T), RAD_W(L.w_n1), brows(m.b_xh, T));
        RAD_ISSUE(c, L.op_qkv, brows(m.b_xh, T), RAD_W(L.w_qkv), RAD_W(L.w_qkv_b), RAD_NONE,
                  brows(m.b_xqg, T));
        RAD_ISSUE(c, L.op_qkr, brows(m.b_xqg, T), pos, RAD_W(L.w_qn), RAD_W(L.w_kn));
        RAD_ISSUE(c, L.op_attn, bcol(m.b_xqg, 0, qd, T), bcol(m.b_xqg, qd, qd, T),
                  bcol(m.b_xqg, 2 * qd, qd, T), cu, brows(m.b_xa, T));
        RAD_ISSUE(c, L.op_o, brows(m.b_xa, T), RAD_W(L.w_o), RAD_W(L.w_o_b), RAD_NONE,
                  brows(m.b_xadd, T));
        RAD_ISSUE(c, L.op_add1, brows(m.b_xt, T), brows(m.b_xadd, T), brows(m.b_xt, T));
        RAD_ISSUE(c, L.op_n2, brows(m.b_xt, T), RAD_W(L.w_n2), brows(m.b_xh, T));
        RAD_ISSUE(c, L.op_gu, brows(m.b_xh, T), RAD_W(L.w_gu), RAD_W(L.w_gu_b), RAD_NONE,
                  brows(m.b_xgu, T));
        RAD_ISSUE(c, L.op_situ, brows(m.b_xgu, T), brows(m.b_xff, T));
        RAD_ISSUE(c, L.op_dn, brows(m.b_xff, T), RAD_W(L.w_dn), RAD_W(L.w_dn_b), RAD_NONE,
                  brows(m.b_xadd, T));
        RAD_ISSUE(c, L.op_add2, brows(m.b_xt, T), brows(m.b_xadd, T), brows(m.b_xt, T));
    }
}

/* What a pass's blocks do with the reference pictures' keys and values (Model::b_kv): a COND pass
 * captures them (`kidx`, the identity over the pictures' rows); a denoising pass with `nr` > 0
 * attends them, each entry reading its own keys and then the pictures' (plan_refs: `kv` the
 * gather's sources, `ck` [S + 1] and its host copy `ck_h` each entry's run). */
struct RefRows {
    const int32_t* kidx = nullptr;
    int64_t        nr = 0, S = 0;
    const int32_t* kv = nullptr;
    const int32_t* ck = nullptr;
    const int32_t* ck_h = nullptr;
};

/* An entry's attention over rows [0, n) of the pass, bounded by `cu`: dense over its own rows, or
 * with pictures its own keys joined to theirs (gather_rows2) for `attn_cross`. `e` picks the
 * entries whose keys are joined: -1 every one of the pass's `S`, otherwise entry e alone. */
static void issue_attn(RadCtx* c, const Model& m, const DitLayer& L, size_t l, int64_t n,
                       const RadOperand& cu, const RefRows& rr, int64_t e) {
    const int64_t qd = m.gd.q_dim();
    if (rr.nr <= 0) {
        RAD_ISSUE_N(c, L.op_attn, n, bcol(m.b_qkv, 0, qd, n), bcol(m.b_qkv, qd, qd, n),
                    bcol(m.b_qkv, 2 * qd, qd, n), cu, brows(m.b_attn, n));
        return;
    }
    const int64_t k0 = e < 0 ? 0 : rr.ck_h[e], nk = rr.ck_h[e < 0 ? rr.S : e + 1];
    const int64_t nke = nk - k0;
    RAD_ISSUE_N(c, L.op_kvj, nke, brow_slice(m.b_kv, (int64_t)l * m.ref_rows, m.ref_rows, 2 * qd),
                bcol(m.b_qkv, qd, 2 * qd, n), praw(rr.kv + k0, RAD_I32, nke),
                brow_slice(m.b_kvj, k0, nke, 2 * qd));
    RAD_ISSUE_N(c, L.op_xattn, n, bcol(m.b_qkv, 0, qd, n), bcol(m.b_kvj, 0, qd, nk),
                bcol(m.b_kvj, qd, qd, nk), cu,
                e < 0 ? praw(rr.ck, RAD_I32, rr.S + 1) : praw(rr.ck + e, RAD_I32, 2),
                brows(m.b_attn, n));
}

/* The DiT's blocks over the pass's rows in `b_h`, one entry a segment bounded by `cu` and seeing
 * only its own rows (the conditioning and its image together, both ways, no mask), and with
 * reference pictures their keys (RefRows).
 *
 * `n_pos` > 0 is the first entry's row count when a negative entry follows it: the reference's
 * DEFAULT guidance runs the negative branch WITHOUT block `kUncondSkip` (MOSSImagePipeline's
 * `uncond_skip_layers=(22,)`, active over the whole denoise), so that one block is issued over
 * the positive entry's rows only -- `cu_pos` ({0, n_pos}) and `pos_c` (the compact positions)
 * bound and rotate the slice. The skipped rows keep the previous block's `b_ao`, which is
 * exactly what the next block's gated residual must read there: `b_h` is never written. */
static void step_blocks(RadCtx* c, const Model& m, int64_t N, const RadOperand& cu,
                        const RadOperand& pos, int64_t n_pos, const RadOperand& cu_pos,
                        const RadOperand& pos_c, const RefRows& rr) {
    const Geom& g = m.gd;
    const int64_t D = g.n_embd, qd = g.q_dim();
    const int64_t S = 2 * kMaxLanes * 2;
    const RadOperand s1 = bcol(m.b_mod, 0, 2 * D, S), ga = bcol(m.b_mod, 2 * D, D, S);
    const RadOperand s2 = bcol(m.b_mod, 3 * D, 2 * D, S), gf = bcol(m.b_mod, 5 * D, D, S);
    for (size_t l = 0; l < m.dit.size(); ++l) {
        const DitLayer& L = m.dit[l];
        const bool skip = n_pos > 0 && n_pos < N && l == (size_t)kUncondSkip;
        const int64_t n = skip ? n_pos : N;
        const RadOperand bcu = skip ? cu_pos : cu;
        const RadOperand bpos = skip ? pos_c : pos;
        /* norm1: the previous block's feed-forward branch gated in (plain on the first block),
         * then the RMS norm, `(1 + scale_a)` and `shift_a`. */
        RAD_ISSUE_N(c, L.op_n1, n, l ? brows(m.b_ao, n) : RAD_NONE, l ? gf : RAD_NONE, s1,
                    RAD_W(L.w_n1), bcu, brows(m.b_h, n), brows(m.b_hm, n), RAD_NONE);
        m.q_hm.step(c, n);
        L.qkv.step(c, m.a_hm, m.b_qkv, n);
        RAD_ISSUE_N(c, L.op_qkr, n, brows(m.b_qkv, n), bpos, RAD_W(L.w_qn), RAD_W(L.w_kn));
        if (rr.kidx)
            RAD_ISSUE_N(c, L.op_kvcap, n, bcol(m.b_qkv, qd, 2 * qd, n),
                        praw(rr.kidx, RAD_I32, n),
                        brow_slice(m.b_kv, (int64_t)l * m.ref_rows, n, 2 * qd));
        /* The skipped block's slice is the first entry alone. */
        issue_attn(c, m, L, l, n, bcu, rr, skip ? 0 : -1);
        m.q_attn.step(c, n);
        L.o.step(c, m.a_attn, m.b_ao, n);
        if (L.op_ar1) RAD_ISSUE_N(c, L.op_ar1, n * D, brows(m.b_ao, n), RAD_NONE);
        /* norm2: the attention branch gated in, then `(1 + scale_f)` and `shift_f`. */
        RAD_ISSUE_N(c, L.op_n2, n, brows(m.b_ao, n), ga, s2, RAD_W(L.w_n2), bcu, brows(m.b_h, n),
                    brows(m.b_hm, n), RAD_NONE);
        m.q_hm.step(c, n);
        L.gate_up.step(c, m.a_hm, m.b_gu, n);
        RAD_ISSUE_N(c, L.op_situ, n, brows(m.b_gu, n), brows(m.b_ff, n));
        /* `situ_mul` writes `dit.ff`, so its quantiser must follow it: `ffn_down` reads
         * the codes. */
        m.q_ffn.step(c, n);
        L.down.step(c, m.a_ffn, m.b_ao, n);
        if (L.op_ar2) RAD_ISSUE_N(c, L.op_ar2, n * D, brows(m.b_ao, n), RAD_NONE);
    }
}

/* The reference pictures' pass (REFERENCE PICTURES above): each picture through the encoder and
 * `video_embedder` into the rows, the modulation at the COND pass's timestep 0, and every block
 * over the pictures alone, capturing its keys and values. Both branches' conditionings carry the
 * same pictures, so the prompt's pass runs it. */
static void step_refs(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t D = m.gd.n_embd;
    int64_t nr = 0;
    for (int64_t i = 0; i < G->n_px; ++i) {
        const int32_t off = G->px_h[3 * i], ph = G->px_h[3 * i + 1], pw = G->px_h[3 * i + 2];
        const uint16_t* px = (const uint16_t*)G->px + (int64_t)off * 3;
        const int64_t n = flux2_vae_issue_enc(c, m.enc, m.venc, px, ph, pw, m.C,
                                              G->px_cu + 2 * i);
        if (nr + n > m.ref_rows) {
            rad_step_fail(c, "mossimage: the reference pictures overrun their rows");
            return;
        }
        RAD_ISSUE_N(c, m.op_ri, n, brows(m.venc.b_lat, n), RAD_W(m.w_ti), RAD_W(m.w_ti_b),
                    RAD_NONE, brow_slice(m.b_h, nr, n, D));
        nr += n;
    }
    static thread_local std::vector<int32_t> rcu, kidx;
    rcu = { 0, (int32_t)nr };
    if (!m.kidx_up) {
        kidx.resize((size_t)m.ref_rows);
        for (int64_t k = 0; k < m.ref_rows; ++k) kidx[(size_t)k] = (int32_t)k;
    }
    if (!upload(c, m.b_rcu, rcu) || (!m.kidx_up && !upload(c, m.b_kidx, kidx))) {
        rad_step_fail(c, "mossimage: uploading the reference pictures' rows failed");
        return;
    }
    rad_stream_sync(rad_stream(c));
    m.kidx_up = true;
    write_ref_positions(c, G, m, nr);

    RAD_ISSUE_N(c, m.op_temb, 1, praw(G->sigma, RAD_F32, 1), brows(m.b_tpr, 1));
    RAD_ISSUE_N(c, m.op_t1, 1, brows(m.b_tpr, 1), RAD_W(m.w_t1), RAD_W(m.w_t1_b), RAD_NONE,
                brows(m.b_te1, 1));
    RAD_ISSUE_N(c, m.op_ts, 1, brows(m.b_te1, 1), brows(m.b_te1s, 1));
    RAD_ISSUE_N(c, m.op_t2, 1, brows(m.b_te1s, 1), RAD_W(m.w_t2), RAD_W(m.w_t2_b), RAD_NONE,
                brows(m.b_temb, 1));
    RAD_ISSUE_N(c, m.op_mod, 1, brows(m.b_temb, 1), RAD_W(m.w_mod), RAD_W(m.w_mod_b), RAD_NONE,
                brows(m.b_mod, 1));
    RefRows rr{};
    rr.kidx = (const int32_t*)rad_buf_ptr(c, m.b_kidx);
    const RadOperand cu = praw(rad_buf_ptr(c, m.b_rcu), RAD_I32, 2);
    const RadOperand pos = RAD_P_T2(rad_buf_ptr(c, m.b_pos), RAD_F32, 4, nr);
    step_blocks(c, m, nr, cu, pos, 0, cu, pos, rr);
}

/* The conditioning: the prompt through the trunk and the text refiner, into every lane's store at
 * this branch. The DIN's rows a lane keeps are `(2 * lane + branch) * cond_rows`, which a
 * `lane_store` at `stride` 2 * cond_rows and a view starting at the branch's offset writes. */
static void step_cond(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t T = batch->n_tok, D = m.gd.n_embd;
    const int64_t store_rows = 2 * kMaxLanes * m.cond_rows;
    write_text_positions(c, m, T);
    step_te(c, batch, m);
    step_txt(c, batch, m);
    const int64_t base = (int64_t)G->branch * m.cond_rows;
    RAD_ISSUE(c, m.op_store_t, brows(m.b_xt, T), praw(G->lane, RAD_I32, G->n_lane),
              brow_slice(m.b_store, base, store_rows - base, D));
    if (m.max_refs && G->branch == 0 && G->n_px > 0) step_refs(c, batch, m);
}

/* One entry of a guided pass on the rank that owns it (Model::bp): entry `e`'s rows [r0, r0 + n) of
 * the pass, through every block, with nothing sent to the other rank. Row-local ops take the
 * rows as a slice; the norms find the modulation by entry, so they get the entry's own row of the
 * table (one segment: the bounds are not read); the attention reads its segment's bounds as
 * absolute rows, so it takes the pass's buffers whole and the entry's own pair of `cu_seqlens`.
 * `pos` is the entry's compact positions. The negative entry (1) runs without block
 * `kUncondSkip`, as in step_blocks: its `b_ao` keeps the block before, which the next block's
 * gated residual reads. */
static void step_entry(RadCtx* c, const Model& m, int64_t N, int64_t r0, int64_t n, int64_t e,
                       const int32_t* cu_d, const RadOperand& pos, const RefRows& rr) {
    const Geom& g = m.gd;
    const int64_t D = g.n_embd, qd = g.q_dim(), W = 6 * D;
    const RadOperand ecu = praw(cu_d + e, RAD_I32, 2);
    const RadOperand s1 = bcol_at(m.b_mod, e, W, 0, 2 * D, 1);
    const RadOperand ga = bcol_at(m.b_mod, e, W, 2 * D, D, 1);
    const RadOperand s2 = bcol_at(m.b_mod, e, W, 3 * D, 2 * D, 1);
    const RadOperand gf = bcol_at(m.b_mod, e, W, 5 * D, D, 1);
    const auto rs = [&](rad_buf h, int64_t pitch) { return brow_slice(h, r0, n, pitch); };
    for (size_t l = 0; l < m.dit.size(); ++l) {
        if (e == 1 && l == (size_t)kUncondSkip) continue;
        const DitLayer& L = m.dit[l];
        RAD_ISSUE_N(c, L.op_n1, n, l ? rs(m.b_ao, D) : RAD_NONE, l ? gf : RAD_NONE, s1,
                    RAD_W(L.w_n1), ecu, rs(m.b_h, D), rs(m.b_hm, D), RAD_NONE);
        m.q_hm.step(c, N, r0, n);
        L.qkv.step(c, m.a_hm, m.b_qkv, N, r0, n);
        RAD_ISSUE_N(c, L.op_qkr, n, rs(m.b_qkv, 3 * qd), pos, RAD_W(L.w_qn), RAD_W(L.w_kn));
        issue_attn(c, m, L, l, N, ecu, rr, e);
        m.q_attn.step(c, N, r0, n);
        L.o.step(c, m.a_attn, m.b_ao, N, r0, n);
        RAD_ISSUE_N(c, L.op_n2, n, rs(m.b_ao, D), ga, s2, RAD_W(L.w_n2), ecu, rs(m.b_h, D),
                    rs(m.b_hm, D), RAD_NONE);
        m.q_hm.step(c, N, r0, n);
        L.gate_up.step(c, m.a_hm, m.b_gu, N, r0, n);
        RAD_ISSUE_N(c, L.op_situ, n, rs(m.b_gu, 2 * g.n_ff), rs(m.b_ff, g.n_ff));
        m.q_ffn.step(c, N, r0, n);
        L.down.step(c, m.a_ffn, m.b_ao, N, r0, n);
    }
}

/* The denoiser: the timestep's Fourier embedding (in f64 on the host side, cos first), the six-row
 * modulation, the joint sequence `[conditioning | image]` an entry, the blocks, and the head on the
 * image rows. The Euler step is `flow_euler`'s and runs in bf16 (THE SAMPLER above). */
static void step_denoise(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t S = batch->n_seq, NI = G->n_img;
    /* With reference pictures the pass runs its own rows (plan_refs): each entry's own, its share
     * of the core's picture rows left out. One request's entries carry the same pictures. */
    const int64_t nref = m.max_refs && G->n_mode_h && S > 0 ? G->n_mode_h[1] : 0;
    if (nref % (S > 0 ? S : 1)) {
        rad_step_fail(c, "mossimage: the pass's entries carry different reference pictures");
        return;
    }
    const int64_t nr = S > 0 ? nref / S : 0;
    int64_t N = batch->n_tok;
    const int32_t* cu_d = batch->cu_seqlens;
    const int32_t* src_d = G->src;
    const int32_t* img_d = G->img_rows;
    RefRows rr{};
    /* The store keeps `cond_rows` a lane and branch where the core's `src` counts its own
     * conditioning's, so with the option every pass runs the plugin's rows. */
    if (m.max_refs) {
        const RefPlan& plan = m.plan;
        std::vector<int32_t> key = { (int32_t)S, (int32_t)nr };
        key.insert(key.end(), G->entry_h, G->entry_h + 4 * S);
        key.insert(key.end(), G->lane_dh, G->lane_dh + S);
        if (key != m.plan_key) {
            plan_refs(S, G->entry_h, G->lane_dh, m.cond_rows, nr, &m.plan);
            if (!upload(c, m.b_jsrc, plan.src) || !upload(c, m.b_jcu, plan.cu) ||
                !upload(c, m.b_jck, plan.ck) || !upload(c, m.b_jkv, plan.kv) ||
                !upload(c, m.b_jimg, plan.img)) {
                m.plan_key.clear();
                rad_step_fail(c, "mossimage: uploading the denoising plan failed");
                return;
            }
            rad_stream_sync(rad_stream(c));
            m.plan_key = std::move(key);
        }
        N = (int64_t)plan.src.size();
        cu_d = (const int32_t*)rad_buf_ptr(c, m.b_jcu);
        src_d = (const int32_t*)rad_buf_ptr(c, m.b_jsrc);
        img_d = (const int32_t*)rad_buf_ptr(c, m.b_jimg);
        rr.nr = nr;
        rr.S = S;
        rr.kv = (const int32_t*)rad_buf_ptr(c, m.b_jkv);
        rr.ck = (const int32_t*)rad_buf_ptr(c, m.b_jck);
        rr.ck_h = plan.ck.data();
    }
    const RadOperand cu = praw(cu_d, RAD_I32, S + 1);
    const RadOperand icu = praw(G->img_cu, RAD_I32, S + 1);
    const RadOperand lanes = praw(G->lane, RAD_I32, S);
    const int64_t LR = (int64_t)kMaxLanes * m.max_tok;

    /* ---- the timestep and every modulation */
    RAD_ISSUE_N(c, m.op_temb, S, praw(G->sigma, RAD_F32, S), brows(m.b_tpr, S));
    RAD_ISSUE_N(c, m.op_t1, S, brows(m.b_tpr, S), RAD_W(m.w_t1), RAD_W(m.w_t1_b), RAD_NONE,
                brows(m.b_te1, S));
    RAD_ISSUE_N(c, m.op_ts, S, brows(m.b_te1, S), brows(m.b_te1s, S));
    RAD_ISSUE_N(c, m.op_t2, S, brows(m.b_te1s, S), RAD_W(m.w_t2), RAD_W(m.w_t2_b), RAD_NONE,
                brows(m.b_temb, S));
    RAD_ISSUE_N(c, m.op_mod, S, brows(m.b_temb, S), RAD_W(m.w_mod), RAD_W(m.w_mod_b), RAD_NONE,
                brows(m.b_mod, S));
    RAD_ISSUE_N(c, m.op_head, S, brows(m.b_temb, S), RAD_W(m.w_head), RAD_W(m.w_head_b), RAD_NONE,
                brows(m.b_head, S));

    /* ---- the image's latent rows, compact, through video_embedder */
    dit_issue_randn_gather(c, m.op_randn, m.op_lgather, NI, S, G, lanes, icu, m.b_state, LR,
                           m.b_lat);
    RAD_ISSUE_N(c, m.op_ti, NI, brows(m.b_lat, NI), RAD_W(m.w_ti), RAD_W(m.w_ti_b), RAD_NONE,
                brows(m.b_ao, NI));
    /* ---- the joint rows: a conditioning row from the store, or an image row (`src` signed) */
    /* The positive entry comes first and its negative follows (driver.cpp: pair[i] is -2 on the
     * negative, i + 1 on the positive it pairs with), so a guided pass's first segment is the
     * positive one -- and the reference's default guidance runs the negative branch WITHOUT
     * block `kUncondSkip`, so that block is issued over the first segment's rows only. */
    int64_t n_pos = 0;
    if (S > 1 && G->entry_h && G->entry_h[7] == 1) {
        n_pos = (int64_t)G->entry_h[0] - nr +
                ((int64_t)G->entry_h[1] / 16) * ((int64_t)G->entry_h[2] / 16);
        if (n_pos <= 0 || n_pos >= N) n_pos = 0;
    }
    /* One branch a rank (Model::bp): of a guided pass's two entries this rank runs its own, entry
     * `e` at rows [r0, r0 + n) with `NIe` image rows -- the two entries are one picture's, so each
     * holds half of the pass's. An unguided pass has one entry, which every rank runs whole. */
    const bool split = m.bp && n_pos > 0 && S == 2 && NI % 2 == 0;
    const int64_t e = split ? (int64_t)m.gt.rank : 0;
    const int64_t r0 = e ? n_pos : 0, n = split ? (e ? N - n_pos : n_pos) : N;
    const int64_t NIe = split ? NI / 2 : NI;
    const int64_t D = m.gd.n_embd;
    write_positions(c, batch, m, N, r0, split ? n : n_pos, nr);
    RAD_ISSUE(c, m.op_rows, brows(m.b_store, 2 * kMaxLanes * m.cond_rows), brows(m.b_ao, NI),
              praw(src_d, RAD_I32, N), brows(m.b_h, N));
    if (split) {
        step_entry(c, m, N, r0, n, e, cu_d, RAD_P_T2(rad_buf_ptr(c, m.b_posc), RAD_F32, 4, n),
                   rr);
        /* ---- the head on this entry's image rows: the last block's feed-forward branch gated
         * in, the image rows (which `img_rows` names by their place in the pass), the final norm
         * at the entry's own head modulation, and the projection. */
        RAD_ISSUE_N(c, m.op_gfin, n, brow_slice(m.b_ao, r0, n, D),
                    bcol_at(m.b_mod, e, 6 * D, 5 * D, D, 1),
                    praw(cu_d + e, RAD_I32, 2), brow_slice(m.b_h, r0, n, D));
        RAD_ISSUE_N(c, m.op_imgrows, NIe, brows(m.b_h, N), praw(img_d + e * NIe, RAD_I32, NIe),
                    brows(m.b_hi, NIe));
        RAD_ISSUE_N(c, m.op_fin, NIe, RAD_NONE, RAD_NONE, brow_slice(m.b_head, e, 1, 2 * D),
                    RAD_W(m.w_fn), praw(G->img_cu, RAD_I32, 2), brows(m.b_hi, NIe),
                    brows(m.b_hm, NIe), RAD_NONE);
        RAD_ISSUE_N(c, m.op_pout, NIe, brows(m.b_hm, NIe), RAD_W(m.w_fl), brows(m.b_v, NIe));
    } else {
        step_blocks(c, m, N, cu, RAD_P_T2(rad_buf_ptr(c, m.b_pos), RAD_F32, 4, N), n_pos,
                    praw(cu_d, RAD_I32, 2),
                    RAD_P_T2(rad_buf_ptr(c, m.b_posc), RAD_F32, 4, n_pos > 0 ? n_pos : N), rr);

        /* ---- the head on the image rows, and the sampler's step */
        /* The last block's feed-forward branch, gated in before the image rows are gathered (see
         * op_gfin's declaration: the deferred residual's tail). */
        RAD_ISSUE_N(c, m.op_gfin, N, brows(m.b_ao, N), bcol(m.b_mod, 5 * D, D, 2 * kMaxLanes * 2),
                    cu, brows(m.b_h, N));
        RAD_ISSUE_N(c, m.op_imgrows, NI, brows(m.b_h, N), praw(img_d, RAD_I32, NI),
                    brows(m.b_hi, NI));
        RAD_ISSUE_N(c, m.op_fin, NI, RAD_NONE, RAD_NONE, brows(m.b_head, S), RAD_W(m.w_fn), icu,
                    brows(m.b_hi, NI), brows(m.b_hm, NI), RAD_NONE);
        RAD_ISSUE_N(c, m.op_pout, NI, brows(m.b_hm, NI), RAD_W(m.w_fl), brows(m.b_v, NI));
    }
    /* The ranks' velocity rows side by side, in entry order (rank r's at r * NIe). */
    if (m.bp)
        RAD_ISSUE_N(c, m.op_vgather, NIe * m.C, brows(m.b_v, NIe), brows(m.b_vall, 2 * NIe));
    dit_issue_flow_euler(c, m.op_euler, NI, S, G, lanes, icu, m.bp ? m.b_vall : m.b_v, m.b_state,
                         m.b_prev, LR);
}

/* One picture through the decoder: the BatchNorm's denormalisation, the 2x2 unpack and the FLUX.2
 * block graph, then -1..1 to 0..255. */
static void step_decode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t H = G->dec_height / 16, W = G->dec_width / 16;
    const rad_buf src = G->dec_preview ? m.b_prev : m.b_state;
    flux2_vae_issue_in(c, m.vin, m.b_dl, m.b_din, m.b_cu4, src,
                       (int64_t)G->dec_lane * m.max_tok, H, W, m.C, m.zc,
                       praw(batch->cu_seqlens + 1, RAD_I32, 1));
    m.dec.issue(c, 2 * H, 2 * W, brows(m.b_cu4, 2), nullptr);
    const int64_t npx = (int64_t)G->dec_height * G->dec_width;
    RAD_ISSUE_N(c, m.vdec.op_rgb, npx,
                RAD_P_T2(rad_buf_ptr(c, m.vdec.out.buf), RAD_BF16, npx, 3),
                RAD_P_T2(rad_buf_ptr(c, m.vdec.b_img), RAD_U8, npx, 3));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    dit_step_dispatch(c, batch, "mossimage",
                      [&]() { step_cond(c, batch, m); },
                      [&]() { step_denoise(c, batch, m); },
                      [&]() { step_decode(c, batch, m); });
}

/* ================================================================== the probe */
/* A joint pass carries the conditioning (with the reference pictures' rows the core lays in) and
 * the image together, twice with guidance: that sum is what the cache must hold, and
 * --max-model-len is set from it. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    const int64_t tokens = image_tokens(out->gen_max_pixels);
    if (tokens == 0) return RAD_E_INVAL;
    out->gen_rows = 2 * (kMaxCond + max_refs_of(meta, out->gen_max_refs) * ref_tokens_max() +
                         tokens);
    out->gen_patches = 0;
    return RAD_OK;
}

}  /* namespace mossimage */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(mossimage)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(mossimage, "mossimage", "", "0.1.0",
                "MOSS-Image: Qwen3.5-9B conditioning, a 4.8B joint-stream diffusion transformer "
                "over [prompt | latent] with a SiTU feed-forward, and FLUX.2's VAE; "
                "bf16 or rotated int8 linears")
extern "C" int rad_plugin_option_count(void) {
    return (int)(sizeof(mossimage::kOptions) / sizeof(mossimage::kOptions[0]));
}
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return i >= 0 && i < rad_plugin_option_count() ? &mossimage::kOptions[i] : nullptr;
}
#endif
