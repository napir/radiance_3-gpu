/* mistrallarge5_test.cpp -- Mistral Large 5 (NemoChonk-Nano) plugin declared and stepped against the
 * recording builder of arch_fakes.h.
 *
 * The metadata is the release's params.json as a synthetic config.json would carry it (the keys
 * flattened by dotted path, booleans 1/0), cut to nine sublayers that hold every block kind:
 * `M-M*EMEM-` is GDP + dense FFN, GDP alone, SDSA + shortcut MoE, GDP + shortcut MoE, GDP + dense.
 * The GDP, SDSA and MoE blocks are the real ones (rad_block_gdp.h, rad_block_sdsa.h,
 * rad_block_latent_moe.h); this file checks the schedule, the wide residual's reads and writes,
 * the dense FFN, the embedding and head, the checkpoint name map and the refusals. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include <algorithm>
#include <set>

/* ==================================================================== the plugin under test */
#include "../arch/mistrallarge5/mistrallarge5.cpp"

namespace {

const char* const kRelease72 =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

const char* const k_chonk[][2] = {
    { "hybrid_layer_pattern", "M-M*EMEM-" },
    { "layer_naming_convention", "megatron" },
    { "tied_embeddings", "0" },
    { "nope", "nope" },
    { "ffn_type", "squared_relu" },
    { "squared_relu_tanh_clamp_scale", "16" },
    { "unemb_logits_in_fp32", "1" },
    { "ssmax_scaling", "0" },
    { "lerope", "0" },
    { "dsa.topk", "2048" },
    { "dsa.n_heads", "4" },
    { "dsa.head_dim", "128" },
    { "dsa.rope_head_dim", "0" },
    { "dsa.match_nope", "1" },
    { "dsa.ssmax_scaling", "0" },
    { "dsa.norm_eps", "9.9999999999999995e-07" },
    { "dsa.sharing", "off off off full off off off off off" },
    { "dsa.fp8_indexer", "1" },
    { "dsa.fp8_kv_cache", "1" },
    { "moe.expert_parallel", "1" },
    { "moe.route_every_n", "1" },
    { "moe.first_k_dense_replace", "0" },
    { "moe.num_experts", "512" },
    { "moe.num_experts_per_tok", "10" },
    { "moe.num_expert_groups", "1" },
    { "moe.num_expert_groups_per_tok", "1" },
    { "moe.routed_scale", "3.1600000000000001" },
    { "moe.expert_hidden_dim", "4096" },
    { "moe.num_shared_experts", "1" },
    { "moe.expert_latent_dim", "768" },
    { "moe.expert_latent_rms_norm", "1" },
    { "moe.shortcut_moe_pos1", "1" },
    { "moe.experts_fake_quant", "mxfp4" },
    { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
    { "moe.use_load_balancing_bias", "1" },
    { "moe.router_bias_space", "score" },
    { "gdp.n_qk_heads", "24" },
    { "gdp.n_v_heads", "24" },
    { "gdp.qk_head_dim", "128" },
    { "gdp.v_head_dim", "64" },
    { "gdp.conv_kernel_size", "4" },
    { "gdp.output_gate", "mamba2" },
    { "gdp.decay.activation", "softplus" },
    { "gdp.num_householder", "3" },
    { "residual.wide_residual.num_residuals", "3" },
    { "residual.wide_residual.wide_embedding", "0" },
    { "residual.wide_residual.write_init_scale", "0.01" },
    { "residual.wide_residual.retention.init", "0.999" },
    { "residual.wide_residual.retention.max_forget", "0.10000000000000001" },
    { "mtp.n_layers", "1" },
    { "mtp.depth", "3" },
    { "mtp.shortcut_moe", "1" },
};

/* The metadata as rad-info --meta would print a container converted with it. */
struct Chonk {
    MetaKV kv;
    Chonk() : kv(base()) {
        for (const auto& p : k_chonk) kv.set(p[0], p[1]);
    }
    static RadModelMeta base() {
        RadModelMeta m{};
        m.arch_id     = "mistrallarge5";
        m.name        = "test-nemochonk-nano-c9";
        m.quant       = "";
        m.n_layers    = 9;
        m.n_embd      = 3072;
        m.n_head      = 16;
        m.n_head_kv   = 1;
        m.head_dim    = 256;
        m.n_ff        = 12288;
        m.n_vocab     = 262144;
        m.n_ctx_train = 1048576;
        m.rms_eps     = 1e-5f;
        m.rope_theta  = 10000.0f;
        m.rope_scale  = 1.0f;
        return m;
    }
    /* The release's own 72-sublayer schedule. */
    Chonk& release() {
        kv.m.n_layers = 72;
        kv.set("hybrid_layer_pattern", kRelease72);
        std::string sh;
        for (const char* p = kRelease72; *p; ++p) sh += std::string(sh.empty() ? "" : " ") +
                                                       (*p == '*' ? "full" : "off");
        kv.set("dsa.sharing", sh.c_str());
        return *this;
    }
    const RadModelMeta* meta() { return kv.meta(); }
};

/* The release as stored: every trunk weight plain bf16, the routed experts OCP MXFP4 (E2M1 + E8M0
 * per 32, U8 codes beside their scales). */
void native_encs(RadBuilder& b) {
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps },
               { "", rad_enc_plain(RAD_BF16) } };
}

/* The IQ8R recipe's trunk: the dense FFN's linears int8 with a u8 scale per (row, 256 of K) under
 * a bf16 one a row, every 128 of K rotated; everything else bf16. */
void iq8r_encs(RadBuilder& b) {
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps }, { "ffn.ffn.", iq8r },
               { "ffn_up.", iq8r }, { "ffn_down.", iq8r }, { "", rad_enc_plain(RAD_BF16) } };
}

int count_ops(const RadBuilder& b, const char* op) {
    int n = 0;
    for (const RecOp& o : b.ops) n += o.op == op;
    return n;
}
int buf_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == name) return (int)(i + 1);
    return 0;
}
/* The checkpoint sources the name maps read, and whether any source starts with `prefix`. */
std::set<std::string> sources(const RadBuilder& b) {
    std::set<std::string> s;
    for (const RecMap& m : b.maps)
        for (const std::string& q : m.src) s.insert(q);
    return s;
}
bool any_source_under(const RadBuilder& b, const std::string& prefix) {
    for (const std::string& q : sources(b))
        if (q.rfind(prefix, 0) == 0) return true;
    return false;
}

const std::set<std::string>& libref_vocab() {
    static std::set<std::string> v;
    static bool tried = false;
    if (tried) return v;
    tried = true;
    for (const auto& [op, _] : load_kernel_schemas({ "libref.so" }).ops) v.insert(op);
    return v;
}

}  // namespace

/* The release's pattern is 40 blocks: 32 GDP, 8 SDSA, 4 dense FFNs, 28 shortcut MoEs, with
 * skeleton.md §2.4's indices: block 3 is `*E` at sublayer 5 with its MoE under 5, block 38 is
 * `M-` at 68 with its FFN under 69, block 6 a GDP with no FFN. */
TEST(mistrallarge5_reads_the_release_schedule) {
    Chonk f;
    f.release();
    mistrallarge5::Shape s;
    REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s), RAD_OK);
    CHECK_EQ(s.n_sub, (int64_t)72);
    CHECK_EQ(s.blocks.size(), (size_t)40);
    CHECK_EQ(s.n_gdp, 32);
    CHECK_EQ(s.n_sdsa, 8);
    CHECK_EQ(s.n_dense, 4);
    CHECK_EQ(s.n_moe, 28);
    REQUIRE(s.blocks.size() == 40);
    CHECK_EQ(s.blocks[3].mixer, '*');
    CHECK_EQ(s.blocks[3].mix, 5);
    CHECK_EQ(s.blocks[3].ffn, 'E');
    CHECK_EQ(s.blocks[3].ffn_at, 5);
    CHECK_EQ(s.blocks[6].mix, 11);
    CHECK_EQ((int)s.blocks[6].ffn, 0);
    CHECK_EQ(s.blocks[38].mix, 68);
    CHECK_EQ(s.blocks[38].ffn, '-');
    CHECK_EQ(s.blocks[38].ffn_at, 69);
    CHECK_EQ(s.blocks[39].ffn_at, 71);
    std::vector<int> sdsa;
    for (const auto& bl : s.blocks)
        if (bl.mixer == '*') sdsa.push_back(bl.mix);
    CHECK(sdsa == std::vector<int>({ 5, 12, 21, 30, 39, 48, 57, 64 }));
    CHECK_EQ(s.wr.streams, (int64_t)3);
    CHECK_NEAR(s.wr.max_forget, 0.1, 1e-12);
    CHECK_EQ(s.moe.shared_ff, (int64_t)4096);
}

/* The cut at one, two and four ranks: declare, then a mixed step (two decode rows and an 8-token
 * prompt) is lint-clean. The wide residual reads once per mixer, once per FFN, and once more for a
 * shortcut MoE's route (the router's input). The five blocks are 4 GDP and 1 SDSA mixer, and
 * 2 dense and 2 shortcut MoE FFNs: 5 + 4 + 2 = 11 reads, plus the final readout, 12. Writes are
 * one per mixer and one per FFN, 5 + 4 = 9. One hc_enter, and the two MoE writes take the shared
 * expert's output as `u2`. */
TEST(mistrallarge5_declares_and_steps_lint_clean) {
    Chonk f;
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            native_encs(b);
            const RadBuildCtx ctx = build_ctx(rank, world);
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            CHECK(mistrallarge5::models[rank]->g.w_bf16);
            mistrallarge5::Shape s9;
            REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s9), RAD_OK);
            CHECK_EQ(count_ops(b, "wres_read"), 12);
            /* At TP2 or TP4 on a plain BF16 trunk, GDP + SDSA + Dense fuse their all-reduce into
             * ar_wres_write (7), while MoE's unsharded BF16 fc2 keeps wres_write (2) with u2. */
            const int want_ar_wres = (world == 2 || world == 4) ? s9.n_gdp + s9.n_sdsa + s9.n_dense : 0;
            const int want_wres = 9 - want_ar_wres;
            CHECK_EQ(count_ops(b, "wres_write"), want_wres);
            CHECK_EQ(count_ops(b, "ar_wres_write"), want_ar_wres);
            CHECK_EQ(count_ops(b, "hc_enter"), 1);
            const int s = buf_named(b, "wres"), b2 = buf_named(b, "mistrallarge5_moe.shared_out");
            REQUIRE(s != 0 && b2 != 0);
            CHECK_EQ(b.bufs[(size_t)s - 1].d.shape[1], (int64_t)3 * 3072);
            int u2 = 0;
            for (const RecOp& o : b.ops)
                if (o.op == "wres_write" || o.op == "ar_wres_write")
                    for (rad_buf r : o.reads) u2 += r == (rad_buf)b2;
            /* On BF16 trunk, fc2 is not column-sharded so routed + shared are summed inside
             * wres_write (u2 == 2) at every world size. */
            CHECK_EQ(u2, 2);
            /* The dense FFN is TP-sharded across ranks when divisible by the quant group. */
            const int up = buf_named(b, "mistrallarge5_dense.up");
            REQUIRE(up != 0);
            CHECK_EQ(b.bufs[(size_t)up - 1].d.shape[1], (int64_t)12288 / world);
            /* All-reduces at world > 1: embedding + 2 per MoE (latent + shared), plus GDP + SDSA +
             * dense when not fused into ar_wres_write. */
            const int want_ar = world > 1
                ? 1 + 2 * s9.n_moe + ((world == 2 || world == 4) ? 0 : s9.n_gdp + s9.n_sdsa + s9.n_dense)
                : 0;
            CHECK_EQ(count_ops(b, "all_reduce"), want_ar);
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, world);
            CHECK_PASSES(b, v);
            const auto issued = issued_ops(b, *v[0]);
            CHECK_EQ(count_issued(issued, "wres_read"), 12);
            CHECK_EQ(count_issued(issued, "wres_write"), want_wres);
            CHECK_EQ(count_issued(issued, "ar_wres_write"), want_ar_wres);
            CHECK_EQ(count_issued(issued, "logits_gemm"), 1);
        }
}

/* `expert-split` gives each rank its own run of whole routed experts, on the trunk and the MTP
 * head's MoE: the router's scatter carries the rank's window and first global expert, the rank's
 * weights are named from its window, and a list that does not fit the model is refused. */
TEST(mistrallarge5_expert_split_splits_experts_and_rejects_invalid_lists) {
    Chonk f;
    const int64_t want_n[2] = { 416, 96 };
    int64_t next = 0;
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(rank, 2);
        ctx.expert_split = "416,96";
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        int n_scatter = 0;
        for (const RecOp& o : b.ops) {
            if (o.op != "moe_scatter_inv" && o.op != "moe_scatter") continue;
            CHECK_EQ(pint(&o, "n_expert"), want_n[rank]);
            CHECK_EQ(pint(&o, "expert_base"), next);
            ++n_scatter;
        }
        CHECK(n_scatter > 0);
        const RecOp* rss = find_op(b, "router_sigmoid_topk_scatter");
        REQUIRE(rss != nullptr);
        CHECK_EQ(pint(rss, "n_expert"), 512);
        CHECK_EQ(pint(rss, "n_local"), want_n[rank]);
        CHECK_EQ(pint(rss, "expert_base"), next);
        /* Both shortcut MoE blocks of the cut schedule (mixer indices 3 and 5). */
        for (int l : { 3, 5 }) {
            auto exp_name = [&](long long e) {
                return "blk." + std::to_string(l) + ".ffn_gate_up_exps." +
                       std::to_string(e) + ".weight";
            };
            CHECK(find_w(b, exp_name(next)) != nullptr);
            CHECK(find_w(b, exp_name(next + want_n[rank] - 1)) != nullptr);
            if (next > 0) CHECK(find_w(b, exp_name(next - 1)) == nullptr);
            if (next + want_n[rank] < 512)
                CHECK(find_w(b, exp_name(next + want_n[rank])) == nullptr);
            const RecMap* mp = find_map(b, exp_name(next));
            REQUIRE(mp != nullptr);
            CHECK_EQ(join(mp->src), "layers." + std::to_string(l) + ".experts." +
                                          std::to_string(next) + ".w1.weight");
        }
        if (rank == 0) {
            RadBuilder bm;
            native_encs(bm);
            RadBuildCtx ctxm = build_ctx(rank, 2);
            ctxm.expert_split = "416,96";
            ctxm.max_spec = 3;
            REQUIRE_EQ(mistrallarge5::declare(&bm, f.meta(), &ctxm), RAD_OK);
            auto mtp_name = [&](long long e) {
                return "mtp.blk.9.ffn_gate_up_exps." + std::to_string(e) + ".weight";
            };
            CHECK(find_w(bm, mtp_name(next)) != nullptr);
            CHECK(find_w(bm, mtp_name(next + want_n[rank] - 1)) != nullptr);
            if (next + want_n[rank] < 512)
                CHECK(find_w(bm, mtp_name(next + want_n[rank])) == nullptr);
            const RecMap* mp = find_map(bm, mtp_name(next));
            REQUIRE(mp != nullptr);
            CHECK_EQ(join(mp->src), "mtp_layers.0.experts." + std::to_string(next) +
                                          ".w1.weight");
        }
        next += want_n[rank];
    }
    CHECK_EQ(next, 512);

    /* An explicit even split declares the same graph as no list. */
    for (int rank = 0; rank < 2; ++rank) {
        uint64_t h[2] = {};
        for (int i = 0; i < 2; ++i) {
            RadBuilder b;
            native_encs(b);
            RadBuildCtx ctx = build_ctx(rank, 2);
            if (i) ctx.expert_split = "256,256";
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            h[i] = graph_hash(b);
        }
        CHECK_EQ(h[0], h[1]);
    }

    for (const char* bad : { "415,97", "300,200", "512", "416,,96" }) {
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.expert_split = bad;
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
}

/* The checkpoint side of the name map follows skeleton.md §7: the mixer's ports under its own
 * index, a dense FFN's under the `-` index, every MoE tensor of a shortcut block under the MIXER's
 * index and nothing under the `E` index; the top-level embedding, readout, norm and untied head. */
TEST(mistrallarge5_maps_mistral_checkpoint_names) {
    Chonk f;
    RadBuilder b;
    native_encs(b);
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
    const std::set<std::string> src = sources(b);
    for (const char* n : {
             "tok_embeddings.weight", "output.weight", "norm.weight",
             "wide_residual_readout.read_logit",
             "layers.0.attention_connection.reader.read_logit", "layers.0.attention_norm.weight",
             "layers.0.attention_connection.writer.write_logit",
             "layers.0.attention_connection.writer.discount.retention_logit",
             "layers.1.ffn_connection.reader.read_logit", "layers.1.ffn_norm.weight",
             "layers.1.ffn_connection.writer.write_logit",
             "layers.1.ffn_connection.writer.discount.retention_logit",
             "layers.1.ffn.ffn.w1.weight", "layers.1.ffn.ffn.w2.weight",
             "layers.3.shortcut_moe_reader.read_logit", "layers.3.shortcut_moe_pre_norm.weight",
             "layers.3.ffn_connection.reader.read_logit", "layers.3.ffn_norm.weight",
             "layers.3.gate.weight", "layers.3.router_biases",
             "layers.3.attention.indexer.wq_b.weight", "layers.5.gate.weight",
             "layers.2.attention.wk.weight", "layers.8.ffn.ffn.w2.weight" }) {
        if (!src.count(n)) fprintf(stderr, "    no map reads '%s'\n", n);
        CHECK(src.count(n) == 1);
    }
    for (const char* none : { "layers.4.", "layers.6." }) {
        if (any_source_under(b, none)) fprintf(stderr, "    something maps under '%s'\n", none);
        CHECK(!any_source_under(b, none));
    }
    /* Nothing reads the MX scales beside the bf16 trunk, the MTP head or the vision tower. */
    for (const std::string& q : src) {
        CHECK(q.find("qscale_weight") == std::string::npos);
        CHECK(q.rfind("mtp_", 0) != 0);
        CHECK(q.rfind("vision_encoder", 0) != 0);
    }
}

/* The IQ8R recipe's trunk at one and two ranks: the dense FFN runs int8 GEMMs, its slice is whole
 * 256-column groups, and a step is lint-clean. */
TEST(mistrallarge5_serves_an_iq8r_trunk) {
    Chonk f;
    for (int spec : { 0, 3 })   /* 3: with the MTP head, its linears bf16 */
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            iq8r_encs(b);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = spec;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            CHECK_EQ(mistrallarge5::models[rank]->have_mtp, spec > 0);
            CHECK(mistrallarge5::models[rank]->trunk_i8);
            CHECK(!mistrallarge5::models[rank]->g.w_bf16);
            int q = 0;
            for (const RecOp& o : b.ops)
                if (o.op == "gemm_nt_q")
                    for (const RecParam& p : o.p) q += p.key == "dtype";
            CHECK_EQ(q, 4);   /* two dense FFNs of two linears */
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, world);
            CHECK_PASSES(b, v);
            if (spec) {
                /* The trunk as a 4-row prefill chunk a sequence; the verify window is in
                 * mistrallarge5_speculates_at_mtp_depth_three_lint_clean. */
                auto ver = kit(b, {}, std::vector<int>(2, 4), 40);
                auto his = history_pass(b, *ver);
                auto r2 = round_pass(b, 2, 2);
                auto w = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get() },
                                    rank, world);
                CHECK_PASSES(b, w);
            }
        }
}

/* The IQ8R-head recipe (nemochonk-nano-iq8r-head.recipe): the trunk as above and output.weight int8
 * with a bf16 scale per (row, 128 of K), unrotated. The head is declared at int8 at one and two
 * ranks, with and without the MTP head, and the draft reads the same declared head as the trunk. */
TEST(mistrallarge5_serves_an_int8_head) {
    Chonk f;
    for (int spec : { 0, 3 })
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            iq8r_encs(b);
            /* The entries match by substring, first wins: attn_output must not take the head's. */
            b.encs.insert(b.encs.begin(),
                          { { "attn_output.weight", rad_enc_plain(RAD_BF16) },
                            { "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) } });
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = spec;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const mistrallarge5::Model& m = *mistrallarge5::models[rank];
            CHECK_EQ(b.weights[m.head - 1].d.dtype, (uint32_t)RAD_I8);
            CHECK(m.trunk_i8);
            if (spec) {
                CHECK(m.have_mtp);
                CHECK_EQ(m.mtp.w.head, m.head);   /* one head, the draft's and the trunk's */
            }
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, world);
            CHECK_PASSES(b, v);
            if (spec) {
                auto ver = kit(b, {}, std::vector<int>(2, 4), 40);
                auto his = history_pass(b, *ver);
                auto r2 = round_pass(b, 2, 2);
                auto w = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get() },
                                    rank, world);
                CHECK_PASSES(b, w);
            }
        }
}

/* Every op the skeleton (with the placeholders) declares is in libref's vocabulary, so a CPU-only
 * engine could start it: the two wide-residual ops included. */
TEST(mistrallarge5_declares_on_librefs_vocabulary) {
    const std::set<std::string>& vocab = libref_vocab();
    if (vocab.empty()) ARTIFACT_MISSING("libref.so under $RADIANCE_HOME/kernels");
    CHECK(vocab.count("wres_read") == 1);
    CHECK(vocab.count("wres_write") == 1);
    Chonk f;
    for (int spec : { 0, 3 }) {
        RadBuilder b;
        native_encs(b);
        b.vocab = &vocab;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = spec;   /* 3: the MTP head too */
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        for (const auto& op : b.asked_undeclared) fprintf(stderr, "    asks for '%s'\n", op.c_str());
        CHECK(b.asked_undeclared.empty());
    }
}

/* The engine's arena levels declare again at a smaller max_tok and must get the same graph. */
TEST(mistrallarge5_sizing_declares_match_the_real_graph) {
    Chonk f;
    for (int world : { 1, 2 }) {
        RadBuildCtx c = build_ctx(0, world);
        c.max_tok = 4096;
        c.max_seqs = 16;
        RadBuilder full;
        native_encs(full);
        REQUIRE_EQ(mistrallarge5::declare(&full, f.meta(), &c), RAD_OK);
        RadBuildCtx p = c;
        p.max_tok = 256;
        p.shape_probe = 1;
        RadBuilder small;
        native_encs(small);
        REQUIRE_EQ(mistrallarge5::declare(&small, f.meta(), &p), RAD_OK);
        REQUIRE_EQ(small.ops.size(), full.ops.size());
        int differ = 0;
        for (size_t i = 0; i < full.ops.size(); ++i) {
            if (small.ops[i].op != full.ops[i].op) { ++differ; continue; }
            for (size_t k = 0; k < full.ops[i].p.size() && k < small.ops[i].p.size(); ++k) {
                const RecParam& a = full.ops[i].p[k];
                const RecParam& q = small.ops[i].p[k];
                if (a.kind == RAD_P_RANGE) continue;
                differ += a.ival != q.ival || a.sval != q.sval || a.dval != q.dval;
            }
        }
        CHECK_EQ(differ, 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i) CHECK_EQ(small.bufs[i].name, full.bufs[i].name);
    }
}

/* What the release does not have is refused by name, never served approximately. */
TEST(mistrallarge5_refuses_unsupported_variants) {
    const struct {
        const char* key;
        const char* val;
    } bad[] = {
        { "tied_embeddings", "1" },
        { "residual.wide_residual.wide_embedding", "1" },
        { "residual_in_fp32", "1" },
        { "softmax_tanh_gating", "30" },
        { "hybrid_layer_pattern", "M-E*EMEM-" },     /* an FFN after an FFN */
        { "hybrid_layer_pattern", "M-M*EMEMX" },     /* an unknown symbol */
        { "hybrid_layer_pattern", "M-M*EMEM" },      /* 8 sublayers, num_hidden_layers 9 */
        { "dsa.rope_head_dim", "64" },
        { "dsa.sharing", "off off off off full off off off off" },
        { "moe.renorm_strategy", "SOFTMAX" },
        { "moe.router_bias_space", "bogus" },
        { "gdp.decay.lower_bound", "1.0" },
        { "moe.num_expert_groups", "8" },
        { "moe.shortcut_moe_pos1", "0" },
        { "moe.expert_latent_rms_norm", "0" },
        { "moe.num_experts", "1024" },
        { "gdp.output_gate", "sigmoid" },
        { "gdp.decay.activation", "exp" },
        { "ffn_type", "swiglu" },
        { "layer_naming_convention", "hf" },
        { "residual.wide_residual.retention.max_forget", "1.5" },
        /* Object-valued settings arrive only as dotted children (checkpoint.cpp flatten_json). */
        { "yarn.factor", "4" },
        { "llama_4_scaling.beta", "0.1" },
        { "kv_sharing.source_layers_str", "0" },
        { "residual.residual_discount.init", "0.5" },
        { "lerope.factor", "2" },
        { "ssmax_scaling.scale", "1" },
        { "yarn", "1" },
    };
    for (const auto& e : bad) {
        Chonk f;
        f.kv.set(e.key, e.val);
        RadBuilder b;
        native_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 1);
        const int rc = stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); });
        if (rc != RAD_E_UNSUPPORTED) fprintf(stderr, "    %s=%s: %d\n", e.key, e.val, rc);
        CHECK_EQ(rc, (int)RAD_E_UNSUPPORTED);
    }
    /* Three ranks, speculation (no MTP yet), and a trunk that is neither bf16 nor int8. */
    {
        Chonk f;
        RadBuilder b;
        native_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 3);
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
    {
        /* Speculation with a checkpoint that carries no MTP head. */
        Chonk f;
        f.kv.set("mtp.n_layers", "0");
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 3;
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
    /* An MTP head other than the release's is refused by name. */
    for (const auto& e : std::initializer_list<std::pair<const char*, const char*>>{
             { "mtp.n_layers", "2" }, { "mtp.norm_strategy", "eagle" }, { "mtp.is_moe", "0" },
             { "mtp.shortcut_moe", "bogus" }, { "mtp.dsa.n_heads", "8" },
             { "mtp.nope", "rope" }, { "mtp.dsa.topk", "1024" },
             { "mtp.dsa.sharing", "full" }, { "mtp.dspark.n_layers", "1" } }) {
        Chonk f;
        f.kv.set(e.first, e.second);
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 3;
        const int rc = stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); });
        if (rc != RAD_E_UNSUPPORTED) fprintf(stderr, "    %s=%s: %d\n", e.first, e.second, rc);
        CHECK_EQ(rc, (int)RAD_E_UNSUPPORTED);
    }
    {
        Chonk f;
        RadBuilder b;   /* no encodings: the trunk's form is unknown */
        const RadBuildCtx ctx = build_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
}

TEST(mistrallarge5_probe_opts_into_shape_probes) {
    Chonk f;
    RadArchProbe pr{};
    REQUIRE_EQ(mistrallarge5::probe(f.meta(), &pr), RAD_OK);
    CHECK_EQ(pr.shape_probe_ok, 1);
    /* The SDSA core group streams from host RAM when --kv-resident carves a ring. */
    CHECK_EQ(pr.kv_stream_ok, 1);
    /* The head is in the container (mtp.n_layers 1): its depth, 3, so `auto` resolves to it. */
    CHECK_EQ(pr.draft_depth, 3);
    CHECK_EQ(pr.draft_depth_fixed, 0);
    /* Without the head, `auto` resolves to 0. */
    f.kv.set("mtp.n_layers", "0");
    RadArchProbe none{};
    REQUIRE_EQ(mistrallarge5::probe(f.meta(), &none), RAD_OK);
    CHECK_EQ(none.draft_depth, 0);
    CHECK_EQ(none.draft_depth_fixed, 0);
}

/* The BF16 SDSA core streams when --kv-resident carves a ring (the probe opts in, and the geometry
 * counts the SDSA layers bound to the core -- plus the MTP head when it shares that group). The
 * core pages at one token and each SDSA layer declares a streamed store and resolve beside the
 * resident rows; the indexer stays resident at 16. With no ring the declaration keeps its resident
 * form exactly. */
TEST(mistrallarge5_streams_the_sdsa_core_bf16) {
    auto group_bs = [](RadBuilder& b, const char* sub) -> int64_t {
        for (size_t i = 0; i < b.kv_groups.size(); ++i)
            if (b.kv_groups[i].name.find(sub) != std::string::npos)
                return rad_kv_block_size(&b, (rad_kvgroup)(i + 1));
        return -1;
    };

    /* No ring: the resident declaration, nothing counted for streaming. */
    {
        Chonk f;
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_ops(b, "kv_store_streamed"), 0);
        CHECK_EQ(count_ops(b, "kv_resolve"), 0);
        CHECK_EQ(mistrallarge5::models[0]->g.kv_stream_layers, 0);
        CHECK_EQ(group_bs(b, "kv_sdsa_core"), 16);
        CHECK_EQ(group_bs(b, "kv_sdsa_index"), 16);
    }

    /* A ring: the one SDSA layer streams its core through the mirror and the ring. */
    {
        Chonk f;
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.kv_resident_blocks = 4096;
        ctx.kv_host_tokens = 8192;
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_ops(b, "kv_store_streamed"), 1);
        CHECK_EQ(count_ops(b, "kv_resolve"), 1);
        CHECK_EQ(mistrallarge5::models[0]->g.kv_stream_layers, 1);
        CHECK_EQ(group_bs(b, "kv_sdsa_core"), 1);
        CHECK_EQ(group_bs(b, "kv_sdsa_index"), 16);
    }

    /* A ring with the MTP head: the head shares the trunk's core group (its fp8_kv matches), so
     * it is counted with the trunk and streams through the same group. */
    {
        Chonk f;
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 3;
        ctx.kv_resident_blocks = 4096;
        ctx.kv_host_tokens = 8192;
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_ops(b, "kv_store_streamed"), 2);
        CHECK_EQ(count_ops(b, "kv_resolve"), 2);
        CHECK_EQ(mistrallarge5::models[0]->g.kv_stream_layers, 2);
        CHECK_EQ(group_bs(b, "kv_sdsa_core"), 1);
    }

    /* The FP8 core joins the BF16 one-token core stream and keeps its exact 528-byte row. */
    {
        Chonk f;
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.kv_resident_blocks = 4096;
        ctx.kv_host_tokens = 8192;
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_ops(b, "kv_store_streamed"), 1);
        CHECK_EQ(count_ops(b, "kv_resolve"), 1);
        CHECK_EQ(mistrallarge5::models[0]->g.kv_stream_layers, 1);
        CHECK_EQ(group_bs(b, "kv_sdsa_core"), 1);
    }
}

/* The MTP head at one, two and four ranks: a serial drafter of depth 3 around one more SDSA and
 * shortcut MoE at layer 9 (the cut's n_sub), its tensors under mtp_* and mtp_layers.0, its names
 * under the `mtp` scope; a trunk step of three sequences of 4 rows (a prefill chunk), the history
 * pass over it and rounds 2 and 3 are lint-clean. */
TEST(mistrallarge5_declares_and_steps_the_mtp_head) {
    Chonk f;
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            native_encs(b);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = 3;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const auto& m = *mistrallarge5::models[rank];
            CHECK(m.have_mtp);
            CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_SERIAL);
            CHECK_EQ(b.drafter.depth, 3);
            CHECK_EQ(b.drafter_name, std::string("mtp"));
            /* The trunk's 1 SDSA layer and the head's, the trunk's 2 MoEs and the head's. */
            CHECK_EQ(count_ops(b, "mqa_attn_sparse"), 2);
            CHECK_EQ(count_ops(b, "dsa_index_store"), 2);
            CHECK_EQ(count_ops(b, "logits_gemm"), 2);
            CHECK_EQ(count_ops(b, "wres_read"), 12);   /* the head reads no wide residual */
            const std::set<std::string> src = sources(b);
            for (const char* n : {
                     "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight", "mtp_norm.weight",
                     "mtp_layers.0.attention_norm.weight", "mtp_layers.0.ffn_norm.weight",
                     "mtp_layers.0.shortcut_moe_pre_norm.weight",
                     "mtp_layers.0.attention.wq.weight", "mtp_layers.0.attention.wo.weight",
                     "mtp_layers.0.attention.indexer.wq_b.weight",
                     "mtp_layers.0.attention.indexer.k_norm.bias", "mtp_layers.0.gate.weight",
                     "mtp_layers.0.router_biases", "mtp_layers.0.routed_expert_down_proj.weight",
                     "mtp_layers.0.routed_expert_norm.weight",
                     "mtp_layers.0.routed_expert_up_proj.weight",
                     "mtp_layers.0.shared_experts.w1.weight",
                     "mtp_layers.0.shared_experts.w2.weight" }) {
                if (!src.count(n)) fprintf(stderr, "    no map reads '%s'\n", n);
                CHECK(src.count(n) == 1);
            }
            CHECK(any_source_under(b, "mtp_layers.0.experts."));
            /* No mtp_* embedding or head: the trunk's are shared. */
            for (const std::string& q : src) {
                CHECK(q.find("qscale_weight") == std::string::npos);
                CHECK(q.rfind("mtp_tok", 0) != 0 && q.rfind("mtp_output", 0) != 0);
            }
            CHECK(buf_named(b, "mtp.hidden") != 0);

            auto ver = kit(b, {}, std::vector<int>(3, 4), 40);
            auto his = history_pass(b, *ver);
            auto r2 = round_pass(b, 3, 2);
            auto r3 = round_pass(b, 3, 3);
            auto v = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get(), r3.get() },
                                rank, world);
            CHECK_PASSES(b, v);
            REQUIRE(v.size() == 4);
            /* The first pass is the trunk; the history pass runs the head's attention over all
             * twelve rows and its MoE and head over the three proposal rows; a round, one a
             * sequence. */
            CHECK_EQ(count_issued(issued_ops(b, *v[0]), "logits_gemm"), 1);
            for (size_t p = 1; p < 4; ++p) {
                const auto is = issued_ops(b, *v[p]);
                CHECK_EQ(count_issued(is, "wres_read"), 0);
                CHECK_EQ(count_issued(is, "mqa_attn_sparse"), 1);
                CHECK_EQ(count_issued(is, "logits_gemm"), 1);
                CHECK_EQ(count_issued(is, "gather_rows"), p == 1 ? 3 : 0);
            }
        }
}

/* When the checkpoint specifies dsa.fp8_kv_cache=1 and mtp.dsa.fp8_kv_cache=0, serving with
 * --kv-cache-dtype fp8 keeps the MTP head's SDSA core cache in BF16 in its own core KV group
 * while sharing the FP8 indexer group. */
TEST(mistrallarge5_mtp_head_keeps_its_bf16_cache_beside_an_fp8_trunk) {
    for (const bool fp8 : { true, false }) {
        Chonk f;
        f.kv.set("dsa.fp8_kv_cache", "1");
        f.kv.set("mtp.dsa.fp8_kv_cache", "0");
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 3;
        if (fp8) ctx.kv_dtype = RAD_F8E4M3;
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        mistrallarge5::Shape s9;
        REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s9), RAD_OK);
        CHECK_EQ(count_ops(b, "kv_store_fp8ds"), fp8 ? s9.n_sdsa : 0);
        CHECK_EQ(count_ops(b, "kv_store"), fp8 ? 1 : s9.n_sdsa + 1);
        int core = 0, core_u8 = 0, index = 0;
        for (const RecKV& k : b.kv_groups) {
            if (k.name.find("kv_sdsa_core") != std::string::npos) {
                ++core;
                core_u8 += k.d.dtype == RAD_U8;
            }
            index += k.name.find("kv_sdsa_index") != std::string::npos;
        }
        CHECK_EQ(core, fp8 ? 2 : 1);
        CHECK_EQ(core_u8, fp8 ? 1 : 0);
        CHECK_EQ(index, 1);
        auto trunk = kit(b, { 1, 1 }, { 8 });
        auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, 0, 1);
        CHECK_PASSES(b, v);
    }
}

/* The head's part of the graph is the same at a sizing declare's smaller max_tok: the ops it
 * adds, by kind and parameter (ranges aside), at 4096 and at 256 rows. */
TEST(mistrallarge5_mtp_head_is_the_same_at_sizing_declares) {
    Chonk f;
    auto head_ops = [&](int64_t max_tok, int probe) -> std::vector<std::string> {
        std::vector<std::string> out;
        for (int spec : { 0, 3 }) {
            RadBuildCtx c = build_ctx(0, 1);
            c.max_tok = max_tok;
            c.max_seqs = 16;
            c.max_spec = spec;
            c.shape_probe = probe;
            RadBuilder b;
            native_encs(b);
            CHECK_EQ(mistrallarge5::declare(&b, f.meta(), &c), RAD_OK);
            if (!spec) { out.assign(b.ops.size(), ""); continue; }
            std::vector<std::string> all;
            for (const RecOp& o : b.ops) {
                std::string k = o.op;
                for (const RecParam& p : o.p)
                    if (p.kind != RAD_P_RANGE) k += "|" + p.key + "=" + std::to_string(p.ival) + p.sval;
                all.push_back(k);
            }
            /* The head is declared last: its ops are the tail past the trunk's. */
            const size_t trunk = out.size();
            out.assign(all.begin() + (std::ptrdiff_t)std::min(trunk, all.size()), all.end());
        }
        return out;
    };
    const auto full = head_ops(4096, 0), small = head_ops(256, 1);
    CHECK(!full.empty());
    /* Sdsa declares its sliced-scoring cu ops (an i32 fill and two adds) whenever max_seqs > 1,
     * whatever max_tok is, so the head's op list is identical at both sizes. */
    CHECK_EQ(full.size(), small.size());
    CHECK(full == small);
}

/* A container converted without the head (--max-spec 0, or before it was declared), served with
 * num-speculative-tokens > 0: refused by name. Here no encoding answers for mtp_linear. */
TEST(mistrallarge5_refuses_speculation_without_the_head_the_container_lacks) {
    Chonk f;
    RadBuilder b;
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps },
               { "ffn_down", rad_enc_plain(RAD_BF16) } };
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;
    CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
             (int)RAD_E_UNSUPPORTED);
}

/* --spec-ngram (no MTP head): speculation is declared, the GDP trunk's verify runs in the anchor
 * form, and a verify window of 1 + 3 rows a sequence is lint-clean. */
TEST(mistrallarge5_declares_prompt_lookup_speculation) {
    Chonk f;
    RadBuilder b;
    native_encs(b);
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;
    ctx.draft_head_off = 1;
    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
    CHECK(!mistrallarge5::models[0]->have_mtp);
    int anchor = 0;
    for (const RecOp& o : b.ops)
        if (o.op == "gdp_update")
            for (const RecParam& p : o.p) anchor += p.key == "state_form" && p.sval == "anchor";
    CHECK(anchor > 0);
    auto ver = kit(b, std::vector<int>(3, 4), {});
    auto v = run_passes(b, mistrallarge5::step, { ver.get() }, 0, 1);
    CHECK_PASSES(b, v);
}

/* The MTP head at depth 3: the verify window of 1 + 3 rows a sequence, three sequences, and a decode
 * step of one row a sequence, are all lint-clean. */
TEST(mistrallarge5_speculates_at_mtp_depth_three_lint_clean) {
    Chonk f;
    RadBuilder b;
    native_encs(b);
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;
    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
    CHECK(mistrallarge5::models[0]->have_mtp);
    CHECK_EQ(b.drafter.depth, 3);
    auto ver = kit(b, std::vector<int>(3, 4), {});
    auto v = run_passes(b, mistrallarge5::step, { ver.get() }, 0, 1);
    CHECK_PASSES(b, v);
    auto one = kit(b, std::vector<int>(3, 1), {});
    auto w = run_passes(b, mistrallarge5::step, { one.get() }, 0, 1);
    CHECK_PASSES(b, w);
}

/* Full IQ8R (group=128, fwht128) trunk + MTP head across TP1, TP2, TP4: verifies the fused input
 * norm+quant, TP2 exact-wire SDSA+join and MoE+head fusions, and multi-sequence history pruning
 * (both short-context take_all and long-context indexed scoring) plus mixed/tail1/kv_only passes. */
TEST(mistrallarge5_mtp_fusions_and_multiseq_pruning) {
    Chonk f;
    RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8h.transform, "fwht128");
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    auto set_full_iq8r_128 = [&](RadBuilder& b) {
        b.encs = {
            { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps },
            { "eh_proj.weight", i8h },
            { "gdp_in.weight", i8h }, { "gdp_out.weight", i8h },
            { "attn_qkv.weight", i8h }, { "attn_output.weight", i8h },
            { "attn_idx_wq_b.weight", i8h },
            { "ffn_up.weight", i8h }, { "ffn_down.weight", i8h },
            { "ffn_latent_in.weight", i8h }, { "ffn_latent_out.weight", i8h },
            { "ffn_up_shexp.weight", i8h }, { "ffn_down_shexp.weight", i8h },
            { "", rad_enc_plain(RAD_BF16) },
        };
    };
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            set_full_iq8r_128(b);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = 3;
            ctx.max_ctx = 4096;
            ctx.max_seqs = 8;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const auto& m = *mistrallarge5::models[rank];
            REQUIRE(m.have_mtp);
            CHECK(m.mtp.concat.q8_fed && m.mtp.concat.q8_rot);
            CHECK_EQ(m.mtp.eh.op_q, (rad_op)0);
            CHECK(m.mtp.op_hn_q != 0);
            CHECK(m.mtp_sdsa.op_cu_iota != 0 && m.mtp_sdsa.op_pos_sub != 0);
            if (world == 2) {
                CHECK(m.mtp.op_en_ar_q != 0);
                CHECK_EQ(m.mtp.op_embed_ar, (rad_op)0);
                CHECK(m.mtp.fuse_sdsa_ar && m.mtp.op_ar_ffn != 0);
                CHECK_EQ(m.mtp_sdsa.op_ar, (rad_op)0);
                CHECK(m.mtp_moe.needs_reduce());
                CHECK(m.mtp.op_moe_combine != 0 && m.mtp.op_ar_head != 0);
            } else {
                CHECK_EQ(m.mtp.op_en_ar_q, (rad_op)0);
                CHECK(m.mtp.op_en_q != 0);
                CHECK(!m.mtp.fuse_sdsa_ar);
                CHECK_EQ(m.mtp.op_ar_head, (rad_op)0);
            }

            /* 1. Multi-seq pruned history (S=4, T=16, take_all) + rounds 2..3. */
            auto ver4 = kit(b, {}, std::vector<int>(4, 4), 40);
            auto his4 = history_pass(b, *ver4);
            auto r2   = round_pass(b, 4, 2);
            auto r3   = round_pass(b, 4, 3);
            auto v1 = run_passes(b, mistrallarge5::step,
                                 { ver4.get(), his4.get(), r2.get(), r3.get() }, rank, world);
            CHECK_PASSES(b, v1);
            const auto is_h4 = issued_ops(b, *v1[1]);
            const auto is_r2 = issued_ops(b, *v1[2]);
            CHECK_EQ(count_issued(is_h4, "iota"), 1);
            CHECK_EQ(count_issued(is_h4, "sub_i32"), 1);
            if (world == 2) {
                CHECK_EQ(count_issued(is_r2, "all_reduce"), 0);
                CHECK_EQ(count_issued(is_r2, "ar_rmsnorm"), 1);
                CHECK_EQ(count_issued(is_r2, "ar_rmsnorm_had_quant_i8g"), 2);
            }

            /* 2. Multi-seq pruned history in long-context indexed mode (live_cols=2560 > 2048). */
            auto his4_long = history_pass(b, *ver4);
            const int64_t lpitch = 160;   /* 160 * 16 = 2560 > kTopk (2048) */
            his4_long->table.assign((size_t)(4 * lpitch), 0);
            for (auto& gb : his4_long->kv) {
                gb.block_table = his4_long->table.data();
                gb.block_table_pitch = lpitch;
                gb.max_blocks = lpitch;
            }
            auto v2 = run_passes(b, mistrallarge5::step,
                                 { ver4.get(), his4_long.get(), r2.get() }, rank, world);
            CHECK_PASSES(b, v2);
            const auto is_hl = issued_ops(b, *v2[1]);
            CHECK_EQ(count_issued(is_hl, "dsa_token_score"), 1);
            CHECK_EQ(count_issued(is_hl, "iota"), 1);
            CHECK_EQ(count_issued(is_hl, "sub_i32"), 1);

            /* 3. Single-seq tail1, mixed unpruned (n_draft_out < n_seq), L == T, and kv_only. */
            auto ver1 = kit(b, {}, { 4 }, 40);
            auto his1 = history_pass(b, *ver1);
            auto r2_1 = round_pass(b, 1, 2);
            auto v3 = run_passes(b, mistrallarge5::step, { ver1.get(), his1.get(), r2_1.get() },
                                 rank, world);
            CHECK_PASSES(b, v3);

            auto ver3 = kit(b, {}, std::vector<int>(3, 4), 40);
            auto his_mix = history_pass(b, *ver3);
            his_mix->b.n_draft_out = 2;   /* mixed: 2 drafting + 1 history-only -> unpruned */
            auto v4 = run_passes(b, mistrallarge5::step, { ver3.get(), his_mix.get() },
                                 rank, world);
            CHECK_PASSES(b, v4);

            auto ver_one = kit(b, std::vector<int>(3, 1), {});
            auto his_one = history_pass(b, *ver_one);   /* L == T == 3 */
            auto v5 = run_passes(b, mistrallarge5::step, { ver_one.get(), his_one.get() },
                                 rank, world);
            CHECK_PASSES(b, v5);
            /* Pure decode on IQ8R fuses gate+norm+had+quant directly into gdp_update (0 standalone). */
            CHECK_EQ(count_issued(issued_ops(b, *v5[0]), "gdp_gate_norm_had_quant_i8g"), 0);

            /* Mixed decode + prefill runs fused gdp_update on decode rows and gdp_gate_norm_had_quant_i8g
             * only on the prefill suffix. */
            auto mix_dp = kit(b, { 1, 1 }, { 8 });
            auto v_mix = run_passes(b, mistrallarge5::step, { mix_dp.get() }, rank, world);
            CHECK_PASSES(b, v_mix);
            CHECK(count_issued(issued_ops(b, *v_mix[0]), "gdp_gate_norm_had_quant_i8g") > 0);

            auto his_kv = context_pass(b, *ver4);       /* n_draft_out == 0 -> kv_only */
            auto v6 = run_passes(b, mistrallarge5::step, { ver4.get(), his_kv.get() },
                                 rank, world);
            CHECK_PASSES(b, v6);
        }
}

/* Mistral 5 Flash 422B: 92 sublayers / 52 blocks (40 GDP, 12 SDSA, 4 dense, 36 shortcut MoE),
 * 5632 hidden, 32 attn heads, 40 GDP heads with lower_bound = -20.0, 8 indexer heads, 512 experts
 * top-10 with latent 1536, expert_ff 7168 and logit-space router bias, and sequential MTP
 * (mtp.shortcut_moe absent -> false, routing over ffn_norm(r1) without shortcut_moe_pre_norm). */
TEST(mistrallarge5_reads_flash_schedule_and_declares_sequential_mtp) {
    static constexpr const char* kFlash92 =
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
    Chonk f;
    f.kv.m.n_layers = 92;
    f.kv.m.n_embd   = 5632;
    f.kv.m.n_head   = 32;
    f.kv.m.n_ff     = 22528;
    f.kv.set("hybrid_layer_pattern", kFlash92);
    std::string sh;
    for (const char* p = kFlash92; *p; ++p)
        sh += std::string(sh.empty() ? "" : " ") + (*p == '*' ? "full" : "off");
    f.kv.set("dsa.sharing", sh.c_str());
    f.kv.set("dsa.n_heads", "8");
    f.kv.set("gdp.n_qk_heads", "40");
    f.kv.set("gdp.n_v_heads", "40");
    f.kv.set("gdp.decay.lower_bound", "-20.0");
    f.kv.set("moe.expert_hidden_dim", "7168");
    f.kv.set("moe.expert_latent_dim", "1536");
    f.kv.set("moe.router_bias_space", "logit");
    f.kv.set("mtp.dsa.n_heads", "8");
    f.kv.set("mtp.shortcut_moe", "");   /* absent/off in Flash params.json */

    mistrallarge5::Shape s;
    REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s), RAD_OK);
    CHECK_EQ(s.n_sub, (int64_t)92);
    CHECK_EQ(s.blocks.size(), (size_t)52);
    CHECK_EQ(s.n_gdp, 40);
    CHECK_EQ(s.n_sdsa, 12);
    CHECK_EQ(s.n_dense, 4);
    CHECK_EQ(s.n_moe, 36);
    CHECK_EQ(s.idx_heads, (int64_t)8);
    CHECK(!s.mtp_shortcut_moe);
    CHECK(s.moe.router_bias_logit);
    CHECK_NEAR(s.gdp.lower_bound, -20.0, 1e-12);

    /* A compact 9-sublayer Flash-geometry cut for fast TP1/TP2/TP4 + sequential MTP stepping. */
    Chonk c;
    c.kv.m.n_embd = 5632;
    c.kv.m.n_head = 32;
    c.kv.m.n_ff   = 22528;
    c.kv.set("dsa.n_heads", "8");
    c.kv.set("gdp.n_qk_heads", "40");
    c.kv.set("gdp.n_v_heads", "40");
    c.kv.set("gdp.decay.lower_bound", "-20.0");
    c.kv.set("moe.expert_hidden_dim", "7168");
    c.kv.set("moe.expert_latent_dim", "1536");
    c.kv.set("moe.router_bias_space", "logit");
    c.kv.set("mtp.dsa.n_heads", "8");
    c.kv.set("mtp.shortcut_moe", "0");

    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            native_encs(b);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = 3;
            REQUIRE_EQ(mistrallarge5::declare(&b, c.meta(), &ctx), RAD_OK);
            const std::set<std::string> src = sources(b);
            CHECK_EQ(src.count("mtp_layers.0.shortcut_moe_pre_norm.weight"), (size_t)0);
            CHECK_EQ(src.count("mtp_layers.0.ffn_norm.weight"), (size_t)1);
            CHECK_EQ(count_ops(b, "router_scored_topk"), 3);   /* 2 trunk MoEs + 1 MTP MoE */
            for (const RecOp& o : b.ops) {
                if (o.op == "router_scored_topk")
                    CHECK_EQ(pstr(&o, "score"), std::string("sigmoid_logit"));
                if (o.op == "dsa_token_score")
                    CHECK_EQ(pint(&o, "heads"), 8);
                if (o.op == "gdp_update" || o.op == "gdp_chunk")
                    CHECK_NEAR(pflt(&o, "lower_bound"), -20.0, 1e-12);
            }
            auto ver = kit(b, {}, std::vector<int>(2, 4), 40);
            auto his = history_pass(b, *ver);
            auto r2  = round_pass(b, 2, 2);
            auto v   = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get() },
                                  rank, world);
            CHECK_PASSES(b, v);
            /* Sequential MTP gathers hidden + r1 only (2 gather_rows, no x0 select). */
            CHECK_EQ(count_issued(issued_ops(b, *v[1]), "gather_rows"), 2);
        }
}

/* TP4 mixed-group trunk (group=256 IQ8R trunk + group=128 gdp_out/ffn_latent_out), Tier-0 MXFP4
 * EXPCALIB tap, and single-cohort IQ3R-S trellis routed experts (u3/u4 /fwht128). */
TEST(mistrallarge5_serves_tp4_mixed_group_trunk_calib_and_iqr_experts) {
    Chonk f;
    /* Keep shared_ff / 4 = 256 (IQ8R group=256) while shrinking [K, K] Gram scratch 16x for unit-test CPU budget. */
    f.kv.set("moe.expert_hidden_dim", "1024");
    f.kv.set("moe.expert_latent_dim", "256");
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    RadEncoding i8_128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8_128.transform, "fwht128");
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    RadEncoding iqr3{};
    rad_enc_clear(&iqr3);
    rad_enc_copy_str(iqr3.scheme, "trellis");
    rad_enc_add_plane(&iqr3, "codes", RAD_U3, 1, 1);
    rad_enc_add_plane(&iqr3, "scale", RAD_F32, 1, 0);
    const int tp = rad_enc_add_table(&iqr3, "trellis", RAD_I8, 1 << 16, 1);
    iqr3.plane[tp].block[0] = 128;
    rad_enc_add_table(&iqr3, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&iqr3, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(iqr3.transform, "fwht128");

    for (bool use_iqr : { false, true }) {
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            const RadEncoding exp_enc = use_iqr ? iqr3 : mx;
            /* Entries match by substring, first wins: attn_output must precede output.weight,
             * and expert rules must precede "mtp.". */
            b.encs = {
                { "ffn_gate_up_exps", exp_enc },
                { "ffn_down_exps", exp_enc },
                { "attn_idx_wkw", rad_enc_plain(RAD_BF16) },
                { "mtp.", rad_enc_plain(RAD_BF16) },
                { "gdp_out", i8_128 },
                { "ffn_latent_out", i8_128 },
                { "gdp_in", iq8r },
                { "attn_qkv", iq8r },
                { "attn_output", iq8r },
                { "attn_idx_wq_b", iq8r },
                { "ffn_up", iq8r },
                { "ffn_down", iq8r },
                { "ffn_latent_in", iq8r },
                { "ffn_up_shexp", iq8r },
                { "ffn_down_shexp", iq8r },
                { "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) },
                { "", rad_enc_plain(RAD_BF16) },
            };
            RadBuildCtx ctx = build_ctx(rank, 4);
            ctx.max_spec = use_iqr ? 2 : 0;
            if (!use_iqr) {
                ctx.calib_dir = "/tmp/rnc-test-calib";
                ctx.calib_tokens = 100000;   /* above the test step so no file is written */
                ctx.calib_layer_lo = 3;
                ctx.calib_layer_hi = 4;
            }
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const auto& m = *mistrallarge5::models[rank];
            CHECK_EQ(m.gdp_o_g8, (int64_t)128);
            CHECK_EQ(m.moe_cfg.ln_g8, (int64_t)128);
            CHECK_EQ(m.moe_cfg.sff_g8, (int64_t)256);
            CHECK_EQ(m.moe_cfg.expert_a8, use_iqr);
            if (!use_iqr) CHECK(count_ops(b, "gram_accum_bf16") + count_ops(b, "gram_accum") >= 2);
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, 4);
            CHECK_PASSES(b, v);
        }
    }
}

/* MTP SDSA + latent-MoE linears resolve both canonical v2.11.0 single-scoped names
 * (`mtp.blk.<l>.*`) and legacy v2.10.1 doubled-scope names (`mtp.mtp.blk.<l>.*`) consistently
 * across probe and declare, including mixed group-128 MTP `ffn_latent_out` on a group-256 trunk. */
TEST(mistrallarge5_mtp_resolves_canonical_and_legacy_v210_linear_names) {
    Chonk f;
    f.kv.set("moe.expert_hidden_dim", "1024");
    f.kv.set("moe.expert_latent_dim", "256");
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    RadEncoding i8_128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8_128.transform, "fwht128");
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const RadEncoding bf16 = rad_enc_plain(RAD_BF16);

    for (bool legacy_mtp : { false, true }) {
        RadBuilder b;
        const std::string pre = legacy_mtp ? "mtp.mtp.blk.9." : "mtp.blk.9.";
        /* Exact container-like table with NO catchall so missing names return false from
         * rad_weight_encoding, reproducing real .rad serving for both v2.11.0 and v2.10.1 files. */
        b.encs = {
            { "token_embd.weight", bf16 },
            { "output_norm.weight", bf16 },
            { "mtp.eh_proj.weight", bf16 },
            { "mtp.enorm.weight", bf16 },
            { "mtp.hnorm.weight", bf16 },
            { "mtp.output_norm.weight", bf16 },
            { "mtp.blk.9.attn_norm.weight", bf16 },
            { "mtp.blk.9.ffn_norm.weight", bf16 },
            { "mtp.blk.9.route_norm.weight", bf16 },
            { "mtp.blk.9.ffn_latent_norm.weight", bf16 },
            { "mtp.blk.9.attn_idx_qnorm", bf16 },
            { "mtp.blk.9.attn_idx_knorm", bf16 },
            { pre + "glm_router", bf16 },
            { "mtp.blk.9.ffn_gate_up_exps", mx },
            { "mtp.blk.9.ffn_down_exps", mx },
            { pre + "attn_qkv.weight", iq8r },
            { pre + "attn_output.weight", iq8r },
            { pre + "attn_idx_wq_b.weight", iq8r },
            { pre + "attn_idx_wkw.weight", bf16 },
            { pre + "ffn_latent_in.weight", iq8r },
            { pre + "ffn_latent_out.weight", i8_128 },
            { pre + "ffn_up_shexp.weight", iq8r },
            { pre + "ffn_down_shexp.weight", iq8r },
            /* Trunk layers (indices 0..8). */
            { "blk.0.", iq8r },
            { "blk.1.", iq8r },
            { "blk.2.", iq8r },
            { "blk.3.", iq8r },
            { "blk.4.", iq8r },
            { "blk.5.", iq8r },
            { "blk.6.", iq8r },
            { "blk.7.", iq8r },
            { "blk.8.", iq8r },
        };
        /* Override non-IQ8R trunk tensors ahead of the per-layer catchalls ("M-M*EMEM-").
         * Keep attn_output ahead of output.weight since arch_fakes matches by substring. */
        b.encs.insert(b.encs.begin(), {
            { "blk.3.attn_output.weight", iq8r },
            { "blk.0.gdp_out.weight", i8_128 },
            { "blk.2.gdp_out.weight", i8_128 },
            { "blk.5.gdp_out.weight", i8_128 },
            { "blk.7.gdp_out.weight", i8_128 },
            { "blk.3.attn_idx_wkw.weight", bf16 },
            { "blk.3.ffn_gate_up_exps", mx },
            { "blk.3.ffn_down_exps", mx },
            { "blk.5.ffn_gate_up_exps", mx },
            { "blk.5.ffn_down_exps", mx },
            { "blk.3.glm_router", bf16 },
            { "blk.5.glm_router", bf16 },
            { "norm.weight", bf16 },
            { "norm.bias", bf16 },
            { "attn_read", bf16 },
            { "attn_write", bf16 },
            { "ffn_read", bf16 },
            { "ffn_write", bf16 },
            { "route_read", bf16 },
            { "gdp_a_log", bf16 },
            { "gdp_dt_bias", bf16 },
            { "gdp_conv", bf16 },
            { "gdp_norm", bf16 },
        });
        RadBuildCtx ctx = build_ctx(0, 4);
        ctx.max_spec = 3;
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        const auto& m = *mistrallarge5::models[0];
        REQUIRE(m.have_mtp);
        CHECK(m.mtp_moe_cfg.ln_i8);
        CHECK_EQ(m.mtp_moe_cfg.ln_g8, (int64_t)128);
        CHECK(m.mtp_moe_cfg.sff_i8);
        CHECK_EQ(m.mtp_moe_cfg.sff_g8, (int64_t)256);
        CHECK(m.own_mtp_moe_wire);
        CHECK(find_w(b, pre + "attn_qkv.weight") != nullptr);
        CHECK(find_w(b, pre + "attn_output.weight") != nullptr);
        CHECK(find_w(b, pre + "attn_idx_wq_b.weight") != nullptr);
        CHECK(find_w(b, pre + "attn_idx_wkw.weight") != nullptr);
        CHECK(find_w(b, pre + "ffn_latent_in.weight") != nullptr);
        CHECK(find_w(b, pre + "ffn_latent_out.weight") != nullptr);
        CHECK(find_w(b, pre + "ffn_up_shexp.weight") != nullptr);
        CHECK(find_w(b, pre + "ffn_down_shexp.weight") != nullptr);

        /* Exercise coupled shortlist drafting: declare_mtp must populate w.dq..w.couple_state
         * before m.mtp.declare_inputs copies Wire by value. (Uses world=1 so arch_fakes'
         * permutation check accepts the 0..127 shortlist ids.) */
        RadBuilder bc;
        bc.encs = b.encs;
        const std::string vpath = "/tmp/ml5_mtp_test_vocab.txt";
        {
            std::ofstream vf(vpath);
            for (int i = 0; i < 128; ++i) vf << i << "\n";
        }
        RadParam opts[2] = { RAD_STR("draft-vocab", vpath.c_str()), RAD_INT("draft-vocab-rows", 128) };
        RadModelMeta cmeta = *f.meta();
        cmeta.options = opts;
        cmeta.n_options = 2;
        RadBuildCtx cctx = build_ctx(0, 1);
        cctx.max_spec = 3;
        cctx.draft_coupling = 1;
        REQUIRE_EQ(mistrallarge5::declare(&bc, &cmeta, &cctx), RAD_OK);
        const auto& mc = *mistrallarge5::models[0];
        REQUIRE(mc.have_mtp);
        CHECK(mc.mtp.q2);
        CHECK(mc.mtp.sl_head != 0);
        CHECK(mc.mtp.op_couple[0] != 0);
    }
}

TEST(mistrallarge5_dflash2_declares_and_steps_mixed_window_and_nope) {
    Chonk f;
    f.kv.set("draft.architectures", "DFlash2DraftModel")
        .set("draft.model_type", "qwen3")
        .set("draft.hidden_size", "3072")
        .set("draft.intermediate_size", "12288")
        .set("draft.num_hidden_layers", "5")
        .set("draft.num_attention_heads", "24")
        .set("draft.num_key_value_heads", "8")
        .set("draft.head_dim", "128")
        .set("draft.rms_norm_eps", "1e-6")
        .set("draft.rope_theta", "10000")
        .set("draft.vocab_size", "262144")
        .set("draft.is_causal", "0")
        .set("draft.sliding_window", "4096")
        .set("draft.use_sliding_window", "1")
        .set("draft.layer_types", "sliding_attention sliding_attention sliding_attention sliding_attention full_attention")
        .set("draft.no_rope_layers", "4")
        .set("draft.dflash_config.block_size", "16")
        .set("draft.dflash_config.mask_token_id", "999")
        .set("draft.dflash_config.conv_kernel_size", "4")
        .set("draft.dflash_config.conv_group_size", "16")
        .set("draft.dflash_config.selector_rank", "256")
        .set("draft.dflash_config.selector_top_k", "32")
        .set("draft.dflash_config.target_layer_ids", "0 1 2 3 4");

    RadArchProbe pr{};
    REQUIRE_EQ(mistrallarge5::probe(f.meta(), &pr), RAD_OK);
    CHECK_EQ(pr.draft_depth, 15);
    CHECK_EQ(pr.draft_depth_fixed, 1);
    CHECK_EQ(pr.chain_pays, RAD_CHAIN_ALWAYS);

    RadBuilder b;
    iq8r_encs(b);
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    RadEncoding head_i8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    b.encs.insert(b.encs.begin(),
                  { { "attn_output.weight", rad_enc_plain(RAD_BF16) },
                    { "output.weight", head_i8 },
                    { "dflash.fc.", iq8r } });
    for (int l = 0; l < 5; ++l) {
        const std::string p = "dflash.blk." + std::to_string(l) + ".";
        for (const char* w : { "attn_q.", "attn_k.", "attn_v.", "attn_output.", "ffn_gate_up.", "ffn_down." })
            b.encs.insert(b.encs.begin(), { p + w, iq8r });
    }

    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 15;
    ctx.kv_dtype = RAD_F8E4M3;
    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
    CHECK(mistrallarge5::models[0]->have_df);
    CHECK(!mistrallarge5::models[0]->have_mtp);
    CHECK_EQ(b.drafter_name, std::string("dflash2"));
    CHECK_EQ(b.drafter.depth, 15);
    CHECK_EQ(b.drafter.block, 16);
    CHECK_EQ(b.drafter.window, 0);
    CHECK_EQ(b.bufs[mistrallarge5::models[0]->dfw.dlog - 1].d.dtype, RAD_F32);

    bool saw_win = false, saw_full = false;
    auto bound_count = [&](rad_kvgroup g) {
        int n = 0;
        for (const auto& bd : b.binds) n += (bd.second == g);
        return n;
    };
    for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
        const auto& kv = b.kv_groups[gi];
        const rad_kvgroup h = (rad_kvgroup)(gi + 1);
        if (kv.name == "kv_draft") {
            saw_win = true;
            CHECK_EQ(kv.d.kind, RAD_KV_WINDOW);
            CHECK_EQ(kv.d.window, 4096);
            CHECK_EQ(kv.d.dtype, RAD_I8);
            CHECK_EQ(bound_count(h), 4);
        } else if (kv.name == "kv_draft_full") {
            saw_full = true;
            CHECK_EQ(kv.d.kind, RAD_KV_FULL);
            CHECK_EQ(kv.d.window, 0);
            CHECK_EQ(kv.d.dtype, RAD_I8);
            CHECK_EQ(bound_count(h), 1);
        }
    }
    CHECK(saw_win && saw_full);

    auto ver = kit(b, std::vector<int>(2, 16), {});
    auto ctx_k = history_pass(b, *ver);
    auto q_k = query_pass(b, 2, 16, 15);
    auto v = run_passes(b, mistrallarge5::step, { ver.get(), ctx_k.get(), q_k.get() }, 0, 1);
    CHECK_PASSES(b, v);
    auto count_issued = [&](const std::unique_ptr<RadCtx>& pl, const char* op) {
        int n = 0;
        for (const auto& r : pl->issues) n += b.ops[r.op - 1].op == op;
        return n;
    };
    /* IQ8R trunk fuses every layer's wide-residual read into wres_read_had_quant_i8g{,_dual},
     * leaving only the final readout on plain wres_read. */
    CHECK_EQ(count_issued(v[0], "wres_read"), 1);
    CHECK_EQ(count_issued(v[0], "pool_rows"), 5);
    CHECK_EQ(count_issued(v[1], "qkv_norm_rope_kv_store"), 4);
    CHECK_EQ(count_issued(v[1], "rope"), 0);
    CHECK_EQ(count_issued(v[1], "kv_store"), 1);
    CHECK_EQ(count_issued(v[2], "qkv_norm_rope_kv_store"), 4);
    CHECK_EQ(count_issued(v[2], "rope"), 0);
    CHECK_EQ(count_issued(v[2], "kv_store"), 1);
}

TEST(mistrallarge5_dflash2_tp2_replicated_and_sharded_and_refusals) {
    auto make_meta = [](const char* taps, const char* no_rope) {
        Chonk f;
        f.kv.set("draft.architectures", "DFlash2DraftModel")
            .set("draft.model_type", "qwen3")
            .set("draft.hidden_size", "3072")
            .set("draft.intermediate_size", "12288")
            .set("draft.num_hidden_layers", "5")
            .set("draft.num_attention_heads", "24")
            .set("draft.num_key_value_heads", "8")
            .set("draft.head_dim", "128")
            .set("draft.rms_norm_eps", "1e-6")
            .set("draft.rope_theta", "10000")
            .set("draft.vocab_size", "262144")
            .set("draft.is_causal", "0")
            .set("draft.sliding_window", "4096")
            .set("draft.use_sliding_window", "1")
            .set("draft.layer_types", "sliding_attention sliding_attention sliding_attention sliding_attention full_attention")
            .set("draft.no_rope_layers", no_rope)
            .set("draft.dflash_config.block_size", "16")
            .set("draft.dflash_config.mask_token_id", "999")
            .set("draft.dflash_config.conv_kernel_size", "4")
            .set("draft.dflash_config.conv_group_size", "16")
            .set("draft.dflash_config.selector_rank", "256")
            .set("draft.dflash_config.selector_top_k", "32")
            .set("draft.dflash_config.target_layer_ids", taps);
        return f;
    };
    auto setup_builder = [](RadBuilder& b) {
        iq8r_encs(b);
        RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
        rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
        rad_enc_copy_str(iq8r.transform, "fwht128");
        RadEncoding head_i8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        b.encs.insert(b.encs.begin(),
                      { { "attn_output.weight", rad_enc_plain(RAD_BF16) },
                        { "output.weight", head_i8 },
                        { "dflash.fc.", iq8r } });
        for (int l = 0; l < 5; ++l) {
            const std::string p = "dflash.blk." + std::to_string(l) + ".";
            for (const char* w : { "attn_q.", "attn_k.", "attn_v.", "attn_output.", "ffn_gate_up.", "ffn_down." })
                b.encs.insert(b.encs.begin(), { p + w, iq8r });
        }
    };

    const char* prev = std::getenv("RADIANCE_DF2_REPL");
    const std::string saved = prev ? prev : "";
    for (int sharded = 0; sharded < 2; ++sharded) {
        if (sharded) setenv("RADIANCE_DF2_REPL", "0", 1);
        else         unsetenv("RADIANCE_DF2_REPL");
        Chonk f = make_meta("0 1 2 3 4", "4");
        RadBuilder b;
        setup_builder(b);
        RadBuildCtx ctx = build_ctx(0, 2);
        ctx.max_spec = 15;
        ctx.kv_dtype = RAD_F8E4M3;
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK_EQ(b.bufs[mistrallarge5::models[0]->dfw.dlog - 1].d.dtype, RAD_F32);
        bool saw_win = false, saw_full = false;
        for (const auto& kv : b.kv_groups) {
            if (kv.name == "kv_draft") {
                saw_win = true;
                CHECK_EQ(kv.d.n_head_kv, sharded ? 4 : 8);
                CHECK_EQ(kv.d.dtype, RAD_I8);
            } else if (kv.name == "kv_draft_full") {
                saw_full = true;
                CHECK_EQ(kv.d.n_head_kv, sharded ? 4 : 8);
                CHECK_EQ(kv.d.dtype, RAD_I8);
            }
        }
        CHECK(saw_win && saw_full);
        auto ver = kit(b, std::vector<int>(2, 16), {});
        auto ctx_k = history_pass(b, *ver);
        auto q_k = query_pass(b, 2, 16, 15);
        auto v = run_passes(b, mistrallarge5::step, { ver.get(), ctx_k.get(), q_k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        auto count_issued = [&](const std::unique_ptr<RadCtx>& pl, const char* op) {
            int n = 0;
            for (const auto& r : pl->issues) n += b.ops[r.op - 1].op == op;
            return n;
        };
        CHECK_EQ(count_issued(v[0], "wres_read"), 1);
        CHECK_EQ(count_issued(v[0], "pool_rows"), 5);
    }
    if (prev) setenv("RADIANCE_DF2_REPL", saved.c_str(), 1);
    else      unsetenv("RADIANCE_DF2_REPL");

    {
        Chonk f = make_meta("0 1 2 3 4", "bad");
        RadBuilder b; setup_builder(b);
        RadBuildCtx ctx = build_ctx(0, 1); ctx.max_spec = 15; ctx.kv_dtype = RAD_F8E4M3;
        CHECK_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_E_INVAL);
    }
    {
        Chonk f = make_meta("0 1 2 3 4", "9");
        RadBuilder b; setup_builder(b);
        RadBuildCtx ctx = build_ctx(0, 1); ctx.max_spec = 15; ctx.kv_dtype = RAD_F8E4M3;
        CHECK_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_E_INVAL);
    }
    {
        Chonk f = make_meta("0 99", "4");
        RadArchProbe pr{};
        REQUIRE_EQ(mistrallarge5::probe(f.meta(), &pr), RAD_OK);
        CHECK_EQ(pr.draft_depth_fixed, 0);
        RadBuilder b; setup_builder(b);
        RadBuildCtx ctx = build_ctx(0, 1); ctx.max_spec = 15; ctx.kv_dtype = RAD_F8E4M3;
        CHECK_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_E_INVAL);
    }
}

/* Per-layer pruned expert widths (moe.expert_hidden_dim_per_layer.<L>): checks TP1 and TP4 under
 * both expert-split=experts and expert-split=width with 512-wide IQR trellis experts (mirroring
 * NemoChonk-Flash's 1024-aligned widths {2048, 3072, 4096, 5120, 6144, 7168}). Every unique local
 * expert width must get its own egu/eff scratch pair so brows() keeps the exact row stride, and
 * shared_ff must stay at the base moe.expert_hidden_dim. */
TEST(mistrallarge5_per_layer_pruned_expert_widths) {
    /* M*EMEMEMEMEMEM- has MoE blocks at sublayers 1, 3, 5, 7, 9, 11 (6 MoE layers). */
    const char* pat = "M*EMEMEMEMEMEM-";
    const int64_t widths[6] = { 3072, 6144, 2048, 5120, 4096, 7168 };
    const int moes[6] = { 1, 3, 5, 7, 9, 11 };

    auto make_pruned = [&]() {
        Chonk f;
        f.kv.m.n_layers = (int64_t)std::strlen(pat);
        f.kv.set("hybrid_layer_pattern", pat);
        std::string sh;
        for (const char* p = pat; *p; ++p)
            sh += std::string(sh.empty() ? "" : " ") + (*p == '*' ? "full" : "off");
        f.kv.set("dsa.sharing", sh.c_str());
        f.kv.set("moe.expert_hidden_dim", "7168");
        for (int i = 0; i < 6; ++i) {
            std::string k = "moe.expert_hidden_dim_per_layer." + std::to_string(moes[i]);
            std::string v = std::to_string(widths[i]);
            f.kv.set(k.c_str(), v.c_str());
        }
        return f;
    };

    /* IQR trellis encoding with block[0]=512 (matches NemoChonk-Flash u3 W1 / u4 W2 tcq_rows=512). */
    auto set_iqr_encs = [&](RadBuilder& b) {
        auto make_iqr = [](uint32_t codes_dt) {
            RadEncoding tq{};
            rad_enc_clear(&tq);
            rad_enc_copy_str(tq.scheme, "trellis");
            rad_enc_add_plane(&tq, "codes", codes_dt, 1, 1);
            rad_enc_add_plane(&tq, "scale", RAD_F32, 1, 0);
            const int t = rad_enc_add_table(&tq, "trellis", RAD_I8, 1 << 16, 1);
            tq.plane[t].block[0] = 512;
            rad_enc_add_table(&tq, "trellis.mad", RAD_U32, 2, 1);
            rad_enc_add_plane(&tq, "scale.col", RAD_F32, 0, 128);
            rad_enc_copy_str(tq.transform, "fwht128");
            return tq;
        };
        const RadEncoding t3 = make_iqr(RAD_U3);
        const RadEncoding t4 = make_iqr(RAD_U4);
        b.encs = {
            { "ffn_gate_up_exps", t3 }, { "ffn_down_exps", t4 },
            { "", rad_enc_plain(RAD_BF16) },
        };
    };

    /* Verify shape parsing and override map. */
    {
        Chonk f = make_pruned();
        mistrallarge5::Shape s;
        REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s), RAD_OK);
        CHECK_EQ(s.moe.expert_ff, (int64_t)7168);
        CHECK_EQ(s.moe.shared_ff, (int64_t)7168);
        CHECK_EQ(s.expert_ff_by_layer.size(), (size_t)6);
        for (int i = 0; i < 6; ++i) CHECK_EQ(s.moe_ff_at(moes[i]), widths[i]);
        CHECK_EQ(s.moe_ff_at(99), (int64_t)7168);
    }

    /* Verify TP1 (experts) and TP4 (experts & width), lint-clean step on each. */
    struct Case { int world; const char* split; int expect_wires; };
    const Case cases[] = {
        { 1, "experts", 6 },  /* {2048, 3072, 4096, 5120, 6144, 7168} */
        { 4, "experts", 6 },  /* whole experts per rank -> full width per layer */
        { 4, "width",   4 },  /* {512, 1024, 1536, 2048} across 2048..7168 at unit=512 */
    };
    for (const Case& tc : cases) {
        for (int rank = 0; rank < tc.world; ++rank) {
            Chonk f = make_pruned();
            RadParam opt{};
            opt.key = "expert-split";
            opt.kind = RAD_P_STR;
            opt.sval = tc.split;
            f.kv.m.options = &opt;
            f.kv.m.n_options = 1;

            RadBuilder b;
            set_iqr_encs(b);
            RadBuildCtx ctx = build_ctx(rank, tc.world);
            ctx.max_spec = 0;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const auto& m = *mistrallarge5::models[rank];
            CHECK_EQ((int)m.moe_exp_wires.size(), tc.expect_wires);

            /* Verify every MoE layer uses the exact egu buffer matching its local expert width
             * and keeps shared_ff at 7168. */
            int checked = 0;
            for (const auto& lay : m.layers) {
                if (lay.bl.ffn != 'E') continue;
                const int64_t w_full = m.s.moe_ff_at(lay.bl.ffn_at);
                CHECK_EQ(lay.moe_shape.expert_ff, w_full);
                CHECK_EQ(lay.moe_shape.shared_ff, (int64_t)7168);
                REQUIRE(lay.moe.w.moe.egu != 0);
                const auto& eb = b.bufs[(size_t)lay.moe.w.moe.egu - 1];
                CHECK_EQ(eb.d.shape[1], lay.local_eff_w);
                if (tc.world == 4 && !std::strcmp(tc.split, "width")) {
                    const bool is_even = (w_full % 2048) == 0;
                    if (is_even) {
                        CHECK_EQ(lay.local_eff_w, w_full / 4);
                        CHECK_EQ(lay.moe_cfg.ff_hi[0], (int64_t)0);
                    } else {
                        CHECK_EQ(lay.local_eff_w, (w_full / 2048) * 512 + 512);
                        CHECK(lay.moe_cfg.ff_hi[0] > 0 && lay.moe_cfg.ff_hi[1] > 0);
                        CHECK_EQ((lay.moe_cfg.ff_hi[0] - lay.moe_cfg.ff_lo[0]) % 512, (int64_t)0);
                        CHECK_EQ((lay.moe_cfg.ff_hi[1] - lay.moe_cfg.ff_lo[1]) % 512, (int64_t)0);
                    }
                } else {
                    CHECK_EQ(lay.local_eff_w, w_full);
                }
                ++checked;
            }
            CHECK_EQ(checked, 6);
            auto mix = kit(b, { 1 }, { 4 });
            auto v = run_passes(b, mistrallarge5::step, { mix.get() }, rank, tc.world);
            CHECK_PASSES(b, v);
        }
    }

    /* Invalid overrides must be refused by name. */
    {
        Chonk f = make_pruned();
        f.kv.set("moe.expert_hidden_dim_per_layer.1", "3000"); /* not a multiple of 128 */
        mistrallarge5::Shape s;
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::read_shape(f.meta(), s); }),
                 (int)RAD_E_UNSUPPORTED);
    }
    {
        Chonk f = make_pruned();
        f.kv.set("moe.expert_hidden_dim_per_layer.0", "2048"); /* sublayer 0 is GDP, not MoE */
        mistrallarge5::Shape s;
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::read_shape(f.meta(), s); }),
                 (int)RAD_E_UNSUPPORTED);
    }
}

RAD_TEST_MAIN()
