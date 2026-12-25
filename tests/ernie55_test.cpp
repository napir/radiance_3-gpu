/* ernie55_test.cpp -- static declare/step/schema tests for ERNIE-5.5-Flash (ernie55, IQ8R trunk). */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/ernie55/ernie55.cpp"
#include <rad_expert_split.h>

#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

MetaKV ernie55_meta() {
    RadModelMeta m{};
    m.n_embd = 4096;
    m.n_layers = 43;
    m.n_vocab = 201216;
    m.rms_eps = 1e-6f;
    MetaKV kv(m);
    kv.set("hc_mult", "4");
    kv.set("n_routed_experts", "512");
    kv.set("num_experts_per_tok", "10");
    kv.set("moe_latent_size", "2048");
    kv.set("first_k_dense_replace", "1");
    kv.set("index_topk", "2048");
    kv.set("sliding_window", "128");
    return kv;
}

RadBuildCtx ernie55_ctx(int rank = 0, int world = 1, int64_t max_tok = 256, int64_t max_ctx = 4096) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 8;
    c.max_ctx = max_ctx;
    c.kv_dtype = RAD_BF16;
    return c;
}

RadEncoding rad_enc_iqr() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = 512;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

void ernie55_encs(RadBuilder& b, bool block_fp8_trunk = false, bool iqr_experts = false) {
    const auto trunk = block_fp8_trunk ? rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128) : rad_enc_iq8r();
    const auto exps = iqr_experts ? rad_enc_iqr() : rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto bf16 = rad_enc_plain(RAD_BF16);
    b.encs = {
        { "ffn_gate_up_exps", exps },
        { "ffn_down_exps", exps },
        { "attn_kv_a_rope", bf16 },
        { "attn_comp_proj", bf16 },
        { "attn_idx_wk", bf16 },
        { "ffn_", trunk },
        { "attn_q_a", trunk },
        { "attn_q_up", trunk },
        { "attn_q_b", trunk },
        { "attn_kv", trunk },
        { "attn_wo_a", trunk },
        { "attn_gate", trunk },
        { "attn_output", trunk },
        { "attn_idx_wq_b", trunk },
    };
}

} // namespace

TEST(ernie55_declares_43_layers_iq8r_trunk_mxfp4_experts_replicated_kv_and_head_contract) {
    MetaKV mk = ernie55_meta();
    for (int world : { 1, 2, 3, 4, 8 }) {
        const int rank = world > 1 ? 1 : 0;
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(rank, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        /* 37 HCA + 6 DSA + 1 dense FFN + 42 MoE layers = 43 layers (at TP3 with attn_shard=0,
         * each trunk HCA/DSA layer also declares an M == 1 head-aliased op). */
        CHECK_EQ(count_op(b, "hca_attn"), world == 3 ? 74 : 37);
        CHECK_EQ(count_op(b, "hca_compress"), 37);
        CHECK_EQ(count_op(b, "mla_attn_sparse"), world == 3 ? 12 : 6);
        CHECK_EQ(count_op(b, "dsa_token_score"), 6);
        CHECK_EQ(count_op(b, "dsa_token_select"), 6);
        CHECK_EQ(count_op(b, "situ_mul"), 0); /* dense + 42 shared + 42 routed MXFP4 all fused */
        CHECK_EQ(count_op(b, "gated_quant_fp8"), 42);
        CHECK_EQ(count_op(b, "gated_had_quant_i8g"), 43);
        CHECK_EQ(count_op(b, "router_ernie_topk"), 42);
        CHECK_EQ(count_op(b, "multimax"), 1);
        if (world == 1) {
            const auto& em = *ernie55::models[(size_t)rank];
            const RecOp* rop = b.op_of(em.layers[1].moe.op_router);
            const RecOp* hop = b.op_of(em.head_op);
            REQUIRE(rop != nullptr);
            REQUIRE(hop != nullptr);
            CHECK_EQ(std::string(rop->op), "gemm_nt_f32");
            CHECK_EQ(std::string(hop->op), "logits_gemm");
            CHECK(em.head_cast == 0);
            CHECK(!em.layers[1].moe.router_iq8r);
        }

        /* Every trunk GEMM is i8a8h at group 256; zero fp8a8 GEMMs anywhere. */
        int n_i8a8h = 0, n_fp8a8 = 0;
        for (const RecOp& o : b.ops) {
            if (o.op == "gemm_nt_q") {
                const std::string dt = pstr(&o, "dtype");
                if (dt == "i8a8h") {
                    CHECK_EQ(pint(&o, "group"), 256);
                    ++n_i8a8h;
                } else if (dt == "fp8a8") {
                    ++n_fp8a8;
                }
            }
        }
        CHECK(n_i8a8h > 500);
        CHECK_EQ(n_fp8a8, 0);

        /* Trunk quantisers are had_quant_act_i8g / gated_had_quant_i8g / gate_had_quant_i8g (256);
         * quant_act_fp8 is ONLY per-32 ue8m0 MXFP8 for routed experts (2 per MoE layer = 84).
         * 37 had_quant_act_i8g (HCA wo_a) + 43 gated_had_quant_i8g + 43 gate_had_quant_i8g
         * (1 coalesced per HCA layer + 6 DSA, plus 6 DSA M==1 aliases at TP3). */
        const int64_t want_ghq = world == 3 ? 49 : 43;
        CHECK_EQ(count_op(b, "had_quant_act_i8g") + count_op(b, "gated_had_quant_i8g") +
                     count_op(b, "gate_had_quant_i8g"),
                 80 + want_ghq);
        CHECK_EQ(count_op(b, "gate_had_quant_i8g"), want_ghq);
        CHECK_EQ(count_op(b, "quant_act_fp8"), 42);
        CHECK_EQ(count_op(b, "gated_quant_fp8"), 42);
        for (const RecOp& o : b.ops) {
            if (o.op == "quant_act_fp8" || o.op == "gated_quant_fp8") {
                CHECK_EQ(pint(&o, "group"), 32);
                CHECK_EQ(pint(&o, "ue8m0"), 1);
            }
        }

        /* TP collectives: 0 at TP1; at TP>1, 1 embed all_reduce + 42 MoE latent all_reduce,
         * and at TP3 (attention on ranks 0 and 1) the attention output's shared all_reduce plus
         * 43 M == 1 head-alias part all_reduces. */
        CHECK_EQ(count_op(b, "all_reduce"), world == 3 ? 87 : world > 1 ? 43 : 0);
        CHECK_EQ(count_op(b, "all_gather"), 0);

        /* Check routed expert EP slice and base in layer 1. */
        const RecOp* moe = find_op(b, "moe_scatter");
        REQUIRE(moe);
        int64_t want_base = 0, want_count = 0;
        REQUIRE_EQ(ernie55::ep_split(rank, world, nullptr, &want_base, &want_count), RAD_OK);
        CHECK_EQ(pint(moe, "n_expert"), want_count);
        CHECK_EQ(pint(moe, "expert_base"), want_base);

        /* Check output_hc.scale 4-element concat + {kStreams}. */
        const RecWeight* hc_sc = find_w(b, "output_hc.scale");
        REQUIRE(hc_sc);
        CHECK_EQ(hc_sc->d.shape[0], 4);
        const RecMap* m_sc = find_map(b, "output_hc.scale");
        REQUIRE(m_sc);
        CHECK_EQ(m_sc->mode, RAD_MAP_CONCAT);
        CHECK_EQ(m_sc->src.size(), (size_t)4);

        /* Check all 5 KV groups and bindings (37 raw/state/comp + 6 latent/index). */
        REQUIRE_EQ(b.kv_groups.size(), (size_t)5);
        for (int g = 0; g < 5; ++g) {
            const RecKV& kv = b.kv_groups[(size_t)g];
            /* Replicated over the attention ranks; at TP3 each attention rank holds its own
             * (rank 2 a zero group). */
            if (kv.d.kind == RAD_KV_FULL || kv.d.kind == RAD_KV_WINDOW)
                CHECK_EQ(kv.replicated, world != 3);
        }
        int binds[6] = { 0 };
        for (const auto& bd : b.binds) {
            REQUIRE(bd.second >= 1 && bd.second <= 5);
            ++binds[bd.second];
        }
        int hca_binds = 0, dsa_binds = 0;
        for (size_t g = 0; g < b.kv_groups.size(); ++g) {
            if (b.kv_groups[g].name.find("hca") != std::string::npos) {
                CHECK_EQ(binds[g + 1], 37);
                ++hca_binds;
            }
            if (b.kv_groups[g].name.find("dsa") != std::string::npos) {
                CHECK_EQ(binds[g + 1], 6);
                ++dsa_binds;
            }
        }
        CHECK_EQ(hca_binds, 3);
        CHECK_EQ(dsa_binds, 2);

        /* Run decode, prefill, mixed passes & check step lint and schemas. */
        auto dec = kit(b, { 1, 1 }, {});
        auto pre = kit(b, {}, { 32, 32 });
        auto mix = kit(b, { 1 }, { 17 });
        std::vector<const Kit*> passes = { dec.get(), pre.get(), mix.get() };
        auto ctxs = run_passes(b, ernie55::step, passes, rank, world);
        CHECK_PASSES(b, ctxs);

        const LoadedSchemas& lib = loaded_schemas();
        if (!lib.ops.empty()) {
            for (const RecOp& r : b.ops) {
                auto it = lib.ops.find(r.op);
                if (lib.r4d) REQUIRE(it != lib.ops.end());
                if (it == lib.ops.end()) continue;
                const int nw = (int)r.w.size();
                if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
                else { CHECK(nw >= it->second.w_req); CHECK(nw <= it->second.w_max); }
            }
            for (const auto& c : ctxs) {
                for (const RecIssue& is : c->issues) {
                    const RecOp* op = b.op_of(is.op);
                    REQUIRE(op);
                    auto it = lib.ops.find(op->op);
                    if (it != lib.ops.end()) {
                        CHECK((int)is.opd.size() >= it->second.n_req_operands);
                        CHECK((int)is.opd.size() <= it->second.n_operands);
                    }
                }
            }
        }
    }
}

TEST(ernie55_declares_and_runs_block_fp8_trunk) {
    MetaKV base = ernie55_meta();
    const LoadedSchemas& lib = loaded_schemas();
    for (int world : { 1, 3 }) {
        for (int rank : (world == 3 ? std::vector<int>{ 0, 2 } : std::vector<int>{ 0 })) {
            RadBuilder b;
            ernie55_encs(b, /*block_fp8_trunk=*/true);
            RadBuildCtx ctx = ernie55_ctx(rank, world);
            REQUIRE_EQ(ernie55::declare(&b, base.meta(), &ctx), RAD_OK);

            int n_fp8a8 = 0, n_i8a8h = 0, n_q128 = 0, n_q32 = 0;
            for (const RecOp& o : b.ops) {
                if (o.op == "gemm_nt_q") {
                    const std::string dt = pstr(&o, "dtype");
                    if (dt == "fp8a8") {
                        CHECK_EQ(pint(&o, "group"), 128);
                        ++n_fp8a8;
                    } else if (dt == "i8a8h") {
                        ++n_i8a8h;
                    }
                } else if (o.op == "quant_act_fp8" || o.op == "gated_quant_fp8") {
                    CHECK_EQ(pint(&o, "ue8m0"), 1);
                    const int64_t grp = pint(&o, "group");
                    if (grp == 128) ++n_q128;
                    else if (grp == 32) ++n_q32;
                }
            }
            CHECK_EQ(n_i8a8h, 0);
            CHECK_EQ(count_op(b, "had_quant_act_i8g"), 0);
            CHECK(n_fp8a8 >= (rank == 2 ? 42 : 500));
            CHECK(n_q128 > (rank == 2 ? 40 : 200));
            CHECK_EQ(n_q32, 84);

            auto dec = kit(b, { 1, 1 }, {});
            auto pre = kit(b, {}, { 32, 32 });
            auto mix = kit(b, { 1 }, { 17 });
            auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get(), mix.get() }, rank, world);
            CHECK_PASSES(b, ctxs);
            if (!lib.ops.empty()) {
                for (const RecOp& r : b.ops) {
                    auto it = lib.ops.find(r.op);
                    if (lib.r4d) REQUIRE(it != lib.ops.end());
                    if (it == lib.ops.end()) continue;
                    const int nw = (int)r.w.size();
                    if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
                    else { CHECK(nw >= it->second.w_req); CHECK(nw <= it->second.w_max); }
                }
            }
        }
    }
}

TEST(ernie55_refuses_unsupported_trunk_format_naming_recipes) {
    MetaKV base = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    for (auto& p : b.encs)
        if (p.first == "ffn_") p.second = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    RadBuildCtx ctx = ernie55_ctx(0, 1);
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = ernie55::declare(&b, base.meta(), &ctx); });
    CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    CHECK(err.find("ernie55-iq8r.recipe") != std::string::npos);
}

TEST(ernie55_calib_dir_declares_trunk_gram_accum_sites) {
    MetaKV base = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    RadBuildCtx ctx = ernie55_ctx(0, 1);
    ctx.calib_dir = "/tmp/ernie55-calib-test";
    ctx.calib_tokens = 1024;
    ctx.calib_layer_lo = 0;
    ctx.calib_layer_hi = 2;
    REQUIRE_EQ(ernie55::declare(&b, base.meta(), &ctx), RAD_OK);
    /* Layer 0 (HCA + dense): in, cq, 8 wo_a, gated, dff, ffn = 13 sites.
     * Layer 1 (HCA + MoE):   in, cq, 8 wo_a, gated, ffn, sff, ln = 14 sites. Total 27. */
    CHECK_EQ(count_op(b, "gram_accum"), 27);
    CHECK(find_b(b, "calib.stage") != nullptr);
}

TEST(ernie55_refuses_unsupported_tp_worlds_draft_mode_and_geometry_mismatches) {
    MetaKV base = ernie55_meta();
    for (int bad_world : { 5, 6, 7, 16 }) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(0, bad_world);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, base.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        ctx.is_draft = 1;
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, base.meta(), &ctx); }),
                 RAD_E_INVAL);
    }
    const char* kv_keys[] = {
        "hc_mult", "n_routed_experts", "num_experts_per_tok", "moe_latent_size",
        "first_k_dense_replace", "index_topk", "sliding_window",
    };
    for (const char* k : kv_keys) {
        MetaKV bad = ernie55_meta();
        bad.set(k, "99");
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, bad.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        MetaKV bad = ernie55_meta();
        bad.m.n_embd = 2048;
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, bad.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    RadArchProbe p{};
    CHECK_EQ(ernie55::probe(base.meta(), &p), RAD_OK);
    CHECK_EQ(p.shape_probe_ok, 1);
}

TEST(ernie55_chunks_moe_passes_at_1024_rows_when_max_tok_is_larger) {
    MetaKV mk = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    RadBuildCtx ctx = ernie55_ctx(0, 2, 4096, 8192);
    REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

    auto pre = kit(b, {}, { 1500 });
    auto ctxs = run_passes(b, ernie55::step, { pre.get() }, 0, 2);
    CHECK_PASSES(b, ctxs);

    int scatters = 0;
    for (const RecIssue& is : ctxs[0]->issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        if (op->op == "moe_scatter") {
            ++scatters;
            CHECK(is.opd[0].rows <= 1024);
        }
    }
    /* 42 MoE layers * ceil(1500 / 1024) = 42 * 2 = 84 scatter passes. */
    CHECK_EQ(scatters, 42 * 2);
}

TEST(ernie55_span_pass_step_runs_moe_in_one_pass_per_layer) {
    MetaKV mk = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    RadBuildCtx ctx = ernie55_ctx(0, 2, 4096, 8192);
    ctx.max_mixed_tok = 2048;
    ctx.span_pass_step = 1;
    REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

    auto pre = kit(b, {}, { 3500 });
    auto ctxs = run_passes(b, ernie55::step, { pre.get() }, 0, 2);
    CHECK_PASSES(b, ctxs);

    int scatters = 0;
    for (const RecIssue& is : ctxs[0]->issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        if (op->op == "moe_scatter") {
            ++scatters;
            CHECK_EQ(is.opd[0].rows, 3500);
        }
    }
    CHECK_EQ(scatters, 42);
}

TEST(ernie55_tp3_and_tp4_partition_experts_and_vocab_disjointly_with_stable_hashes) {
    MetaKV mk = ernie55_meta();
    for (int world : { 3, 4 }) {
        int64_t next_expert = 0;
        int64_t next_vocab = 0;
        std::vector<uint64_t> hashes;
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            ernie55_encs(b);
            RadBuildCtx ctx = ernie55_ctx(rank, world);
            REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

            const RecOp* moe = find_op(b, "moe_scatter");
            REQUIRE(moe);
            const int64_t eb = pint(moe, "expert_base");
            const int64_t ne = pint(moe, "n_expert");
            CHECK_EQ(eb, next_expert);
            CHECK(ne >= 2 && ne % 2 == 0);
            if (world == 3) CHECK_EQ(ne, rank == 0 ? 172 : 170);
            else            CHECK_EQ(ne, 128);
            next_expert += ne;

            const RecOp* emb = find_op(b, "embed_lookup");
            REQUIRE(emb);
            const int64_t vo = pint(emb, "vocab_offset");
            const int64_t nv = pint(emb, "n_vocab");
            CHECK_EQ(vo, next_vocab);
            CHECK_EQ(nv, 201216 / world);
            next_vocab += nv;

            auto dec = kit(b, { 1 }, {});
            auto pre = kit(b, {}, { 32 });
            auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get() }, rank, world);
            CHECK_PASSES(b, ctxs);

            const uint64_t h = graph_hash(b);
            for (uint64_t prev : hashes) CHECK(h != prev);
            hashes.push_back(h);

            RadBuilder b2;
            ernie55_encs(b2);
            RadBuildCtx ctx2 = ernie55_ctx(rank, world);
            REQUIRE_EQ(ernie55::declare(&b2, mk.meta(), &ctx2), RAD_OK);
            CHECK_EQ(graph_hash(b2), h);
        }
        CHECK_EQ(next_expert, 512);
        CHECK_EQ(next_vocab, 201216);
    }
}

TEST(ernie55_expert_split_splits_tp3_and_rejects_invalid_lists) {
    MetaKV mk = ernie55_meta();
    int64_t next_expert = 0;
    const int64_t want_n[3] = { 218, 218, 76 };
    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(rank, 3);
        ctx.expert_split = "218,218,76";
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        const RecOp* moe = find_op(b, "moe_scatter");
        REQUIRE(moe);
        CHECK_EQ(pint(moe, "expert_base"), next_expert);
        CHECK_EQ(pint(moe, "n_expert"), want_n[rank]);
        next_expert += want_n[rank];
        auto dec = kit(b, { 1 }, {});
        auto ctxs = run_passes(b, ernie55::step, { dec.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
    }
    CHECK_EQ(next_expert, 512);

    for (const char* bad : { "217,219,76", "200,200,100", "256,256", "218,,218,76" }) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(0, 3);
        ctx.expert_split = bad;
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_INVAL);
    }
}

/* The per-rank limits are a named contract, not numbers hard-coded in the core: an architecture
 * whose grouped GEMM differs passes its own RadExpertLimits, and the check follows it. */
TEST(the_expert_split_kernels_limits_are_a_contract_not_hard_coded) {
    /* The default contract is the grouped GEMM's: rank 0's 8 experts are below top_k 10. */
    CHECK(!rad_expert_split_kernel_refusal(32, 2, 10, 2, "8,24").empty());
    /* Without the top_k rule but with a cap of 100, both ranks are accepted. */
    RadExpertLimits loose{};
    loose.most = 100;
    loose.needs_topk = false;
    CHECK(rad_expert_split_kernel_refusal(32, 2, 10, 2, "8,24", loose).empty());
    /* A narrower cap refuses the same list, naming the 24-expert rank and the cap. */
    RadExpertLimits narrow{};
    narrow.most = 8;
    narrow.needs_topk = false;
    const std::string why = rad_expert_split_kernel_refusal(32, 2, 10, 2, "8,24", narrow);
    CHECK(why.find("rank 1") != std::string::npos);
    CHECK(why.find("at most 8 experts") != std::string::npos);
}

/* A per-rank expert count no routed-expert kernel accepts is refused at startup, naming the rank,
 * its count and the rule -- not on the first request. ERNIE-5.5 MXFP4 routes each token to 10
 * experts; 506,6 gave rank 1 six, and moe_gemm_mxfp4a8 (libr4d, libhalo) refuses `top > ne`, which
 * failed the step and left the other rank in the 2-rank all-reduce until the watchdog exited.
 * 496,16, with every rank at or above top_k, ran. */
TEST(an_expert_split_below_top_k_is_refused_naming_the_rank_and_the_rule) {
    /* The list that failed: rank 1 gets 6 experts against a top_k of 10. */
    const std::string why = rad_expert_split_kernel_refusal(512, 2, 10, 2, "506,6");
    CHECK(why.find("rank 1") != std::string::npos);
    CHECK(why.find("'506,6'") != std::string::npos);
    CHECK(why.find("6 routed experts") != std::string::npos);
    CHECK(why.find("top_k") != std::string::npos);
    /* The list that ran: every rank holds at least top_k experts. */
    CHECK(rad_expert_split_kernel_refusal(512, 2, 10, 2, "496,16").empty());
    /* Exactly top_k is the floor's edge: accepted. */
    CHECK(rad_expert_split_kernel_refusal(512, 2, 10, 2, "502,10").empty());
    /* The refusing rank is named when it is not the first. */
    const std::string late = rad_expert_split_kernel_refusal(512, 3, 16, 2, "16,486,10");
    CHECK(late.find("rank 2") != std::string::npos);
    CHECK(late.find("10 routed experts") != std::string::npos);
    /* The kernels' other limit: no rank above 512 experts (an even count, so the parity rule
     * does not reject it first). */
    const std::string over = rad_expert_split_kernel_refusal(1024, 2, 8, 2, "514,510");
    CHECK(over.find("rank 0") != std::string::npos);
    CHECK(over.find("514 routed experts") != std::string::npos);
    CHECK(over.find("512") != std::string::npos);
    /* The hint matches the rule: a count over the limit is told the most, not the least. */
    CHECK(over.find("at most 512 experts") != std::string::npos);
    CHECK(over.find("at least") == std::string::npos);
    /* No list is the even split, which is the block's own division to get right. */
    CHECK(rad_expert_split_kernel_refusal(512, 2, 10, 2, nullptr).empty());
    CHECK(rad_expert_split_kernel_refusal(512, 2, 10, 2, "").empty());
    /* A list that does not parse is the block's refusal, with its own message: not repeated. */
    CHECK(rad_expert_split_kernel_refusal(512, 2, 10, 2, "217,219,76").empty());
}

/* With --expert-profile at TP3 (rank 2 attention-free), each layer's hottest experts go to rank 2
 * and ranks 0 and 1 share the rest by heat: the router rows, bias and scale are read in label
 * order, each rank names the experts its label window holds, and a layer the profile does not
 * cover keeps the index split. */
TEST(ernie55_tp3_hot_first_split_relabels_router_and_expert_names_from_the_profile) {
    MetaKV mk = ernie55_meta();
    const int kUncovered = 5;
    /* A share a layer: a fixed scramble of the ids, so heat order is not index order. */
    auto share_of = [](int l, int e) { return (float)(((e * 167 + l * 31) % 512) + 1) / 512.0f; };
    std::map<int, std::vector<float>> prof;
    for (int l = 1; l < 43; ++l) {
        if (l == kUncovered) continue;
        std::vector<float> v(512);
        for (int e = 0; e < 512; ++e) v[(size_t)e] = share_of(l, e);
        prof[l] = v;
    }
    const int64_t base[3] = { 0, 204, 408 }, cnt[3] = { 204, 204, 104 };
    std::map<int, std::vector<int32_t>> router0;      /* rank 0's router row order a layer */
    std::map<int, std::set<int>> seen;                 /* the experts named a layer, every rank */
    double heat[3] = {};
    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        ernie55_encs(b);
        b.expert_profile = prof;
        RadBuildCtx ctx = ernie55_ctx(rank, 3);
        ctx.expert_split = "204,204,104";
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        const RecOp* moe = find_op(b, "moe_scatter");
        REQUIRE(moe);
        CHECK_EQ(pint(moe, "expert_base"), base[rank]);
        CHECK_EQ(pint(moe, "n_expert"), cnt[rank]);
        std::map<int, std::vector<int32_t>> router, bias, scale;
        std::map<int, std::vector<int>> names;         /* layer -> [local expert] model expert */
        for (const RecWeight& w : b.weights) {
            int l = -1;
            long long e = -1;
            char tail[64] = {};
            if (std::sscanf(w.name.c_str(), "blk.%d.ffn_gate_up_exps.%lld.%63s", &l, &e, tail) == 3) {
                if (!std::strcmp(tail, "weight")) {
                    /* Declared class by class (parity), so placed by the unit's group expert. */
                    std::vector<int>& v = names[l];
                    const int local = w.d.group.expert;
                    if ((int)v.size() <= local) v.resize((size_t)local + 1, -1);
                    v[(size_t)local] = (int)e;
                }
                continue;
            }
            if (std::sscanf(w.name.c_str(), "blk.%d.ernie_router.%63s", &l, tail) == 2) {
                if (!std::strcmp(tail, "weight")) router[l] = w.row_order;
                else if (!std::strcmp(tail, "correction")) bias[l] = w.row_order;
                else if (!std::strcmp(tail, "scale")) scale[l] = w.row_order;
            }
        }
        for (int l = 1; l < 43; ++l) {
            const std::vector<int>& n = names[l];
            REQUIRE_EQ((int64_t)n.size(), cnt[rank]);
            if (l == kUncovered) {
                CHECK(router[l].empty() && bias[l].empty() && scale[l].empty());
                for (size_t i = 0; i < n.size(); ++i) CHECK_EQ(n[i], (int)(base[rank] + (int64_t)i));
                continue;
            }
            const std::vector<int32_t>& ro = router[l];
            REQUIRE_EQ(ro.size(), (size_t)1024);
            for (int j = 0; j < 512; ++j) CHECK_EQ(ro[(size_t)(512 + j)], 512 + ro[(size_t)j]);
            CHECK(bias[l] == std::vector<int32_t>(ro.begin(), ro.begin() + 512));
            CHECK(scale[l] == bias[l]);
            /* Local expert i is label base + i, which is model expert order[base + i]. */
            for (size_t i = 0; i < n.size(); ++i) CHECK_EQ(n[i], ro[(size_t)(base[rank] + (int64_t)i)]);
            if (rank == 0) router0[l] = ro;
            else           CHECK(router0[l] == ro);
            for (int e : n) {
                CHECK(seen[l].insert(e).second);
                heat[rank] += share_of(l, e);
            }
            if (rank == 2) {
                /* The 104 hottest. */
                float coldest_held = 2.0f, hottest_left = 0.0f;
                std::set<int> mine(n.begin(), n.end());
                for (int e = 0; e < 512; ++e) {
                    if (mine.count(e)) coldest_held = std::min(coldest_held, share_of(l, e));
                    else               hottest_left = std::max(hottest_left, share_of(l, e));
                }
                CHECK(coldest_held > hottest_left);
            }
        }
        auto dec = kit(b, { 1 }, {});
        auto ctxs = run_passes(b, ernie55::step, { dec.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
    }
    for (int l = 1; l < 43; ++l)
        if (l != kUncovered) CHECK_EQ(seen[l].size(), (size_t)512);
    /* Ranks 0 and 1 split what rank 2 leaves within a layer's coldest expert or so. */
    CHECK(std::fabs(heat[0] - heat[1]) < 0.05 * heat[0]);
    CHECK(heat[2] > heat[0]);

    /* No attention-free rank (TP2), or no profile: experts keep their numbering. */
    for (int world : { 2, 3 }) {
        RadBuilder b;
        ernie55_encs(b);
        if (world == 2) b.expert_profile = prof;
        RadBuildCtx ctx = ernie55_ctx(1, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        for (const RecWeight& w : b.weights) CHECK(w.row_order.empty());
    }
}

/* The deal ep_order makes for two-rate layers: rate-first, the rate with the greater summed
 * share at the head, the attention-free rank taking it whole; a one-rate layer deals exactly as
 * its heat order alone describes. Why each rate must be one run of labels: rad_block_moe_q.h's
 * RATES block. */
TEST(ernie55_ep_order_puts_each_rate_in_one_run_of_labels) {
    auto share_of = [](int l, int e) { return (float)(((e * 167 + l * 31) % 512) + 1) / 512.0f; };
    auto cold_of = [](int e) { return e % 8 == 3; };          /* 64 experts, an even count */
    std::map<int, std::vector<float>> prof;
    for (int l = 1; l < 43; ++l) {
        if (l == 5) continue;                                  /* left uncovered, as in the split */
        std::vector<float> v(512);
        for (int e = 0; e < 512; ++e)
            v[(size_t)e] = cold_of(e) ? 2.0f + share_of(l, e) : 0.1f * share_of(l, e);
        prof[l] = v;
    }
    const int64_t base[3] = { 0, 204, 408 }, cnt[3] = { 204, 204, 104 };
    RadBuilder b;
    b.expert_profile = prof;
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto u3 = rad_enc_affine(RAD_U3, RAD_BF16, 1, 128);
    /* The cold experts first: the fakes answer with the first entry whose key the name contains,
     * so the two general keys would shadow them. */
    for (int e = 3; e < 512; e += 8) {
        char n[96];
        std::snprintf(n, sizeof n, "ffn_gate_up_exps.%d.weight", e);
        b.encs.push_back({ n, u3 });
        std::snprintf(n, sizeof n, "ffn_down_exps.%d.weight", e);
        b.encs.push_back({ n, u3 });
    }
    b.encs.push_back({ "ffn_gate_up_exps", mx });
    b.encs.push_back({ "ffn_down_exps", mx });
    auto mp = std::make_unique<ernie55::Model>();   /* heap: g++-14 ICEs on this aggregate
                                                       as a local (gimplify_var_or_parm_decl) */
    ernie55::Model& m = *mp;
    m.g.attn_world = 2;
    std::vector<std::vector<int32_t>> order;
    CHECK_EQ(ernie55::ep_order(&b, m, 3, "204,204,104", &order), RAD_OK);
    REQUIRE_EQ(order.size(), (size_t)43);
    for (int l = 1; l < 43; ++l) {
        REQUIRE_EQ(order[(size_t)l].size(), (size_t)512);
        int cold = 0;
        for (int j = 0; j < 512; ++j) cold += cold_of(order[(size_t)l][(size_t)j]);
        CHECK_EQ(cold, 64);
        /* One run a rank window: each window's cold labels are one interval, so its rank serves
         * them as one cohort. The hot rate leads the stream, so rank 2 -- which takes the head --
         * holds the cold-rate set whole wherever the profile says it is the hot one. */
        for (int r = 0; r < 3; ++r) {
            int first = -1, last = -1, n = 0;
            for (int64_t j = base[r]; j < base[r] + cnt[r]; ++j)
                if (cold_of(order[(size_t)l][(size_t)j])) {
                    if (first < 0) first = (int)j;
                    last = (int)j;
                    ++n;
                }
            if (n > 1) CHECK_EQ(last - first + 1, n);
        }
        if (l == 5) continue;                       /* uncovered: rates still run-contiguous */
        int first = -1, last = -1, n = 0;
        for (int j = 408; j < 512; ++j)
            if (cold_of(order[(size_t)l][(size_t)j])) {
                if (first < 0) first = j;
                last = j;
                ++n;
            }
        CHECK_EQ(n, 64);                            /* the whole hot rate, on rank 2 */
        CHECK_EQ(first, 408);
        CHECK_EQ(last, 471);
    }
    /* The same profile over a layer at one rate: the hot-first deal this split always made,
     * and the layer the profile does not cover keeps its numbering. */
    RadBuilder u;
    u.expert_profile = prof;
    u.encs = { { "ffn_gate_up_exps", mx }, { "ffn_down_exps", mx } };
    auto ump = std::make_unique<ernie55::Model>();
    ernie55::Model& um = *ump;
    um.g.attn_world = 2;
    std::vector<std::vector<int32_t>> uorder;
    CHECK_EQ(ernie55::ep_order(&u, um, 3, "204,204,104", &uorder), RAD_OK);
    REQUIRE(!uorder.empty());
    CHECK(uorder[5].empty());
    std::vector<int32_t> hot(512);
    for (int32_t e = 0; e < 512; ++e) hot[(size_t)e] = e;
    const std::vector<float>& sh = prof.at(1);   /* the deal reads the profile's own numbers */
    std::stable_sort(hot.begin(), hot.end(), [&](int32_t a, int32_t c) {
        return sh[(size_t)a] > sh[(size_t)c];
    });
    for (int j = 0; j < 104; ++j)
        CHECK_EQ(uorder[1][(size_t)(408 + j)], hot[(size_t)j]);   /* the 104 hottest, in order */

    /* The same two rates at TP1, where no rank is free of attention: the runs are what the
     * grouped GEMMs read, not what a split needs, so they are dealt here too -- one rate's whole
     * run of labels ahead of the other's, the hotter rate first. This is the declare rad-convert
     * runs, which is where refusing it instead asked for an order that would never come. */
    m.g.attn_world = um.g.attn_world = 1;      /* TP1: the one rank attends */
    std::vector<std::vector<int32_t>> o1;
    CHECK_EQ(ernie55::ep_order(&b, m, 1, nullptr, &o1), RAD_OK);
    REQUIRE_EQ(o1.size(), (size_t)43);
    for (int l : { 1, 5, 42 }) {
        REQUIRE_EQ(o1[(size_t)l].size(), (size_t)512);
        int cold = 0;
        for (int j = 0; j < 512; ++j) cold += cold_of(o1[(size_t)l][(size_t)j]);
        CHECK_EQ(cold, 64);
        /* One interval a rate over the whole layer. Where the profile speaks, the hotter rate
         * holds labels 0..63; where it does not (layer 5), the tie keeps the order the labels
         * appear in, which puts the 448-strong rate first -- contiguous either way. */
        int first = -1, last = -1, n = 0;
        for (int j = 0; j < 512; ++j)
            if (cold_of(o1[(size_t)l][(size_t)j])) {
                if (first < 0) first = j;
                last = j;
                ++n;
            }
        CHECK_EQ(n, 64);
        CHECK_EQ(last - first + 1, n);
        if (l == 5) continue;                        /* uncovered: heat unknown, runs still hold */
        CHECK_EQ(first, 0);
        CHECK_EQ(last, 63);
        const std::vector<float>& sh = prof.at(l);
        for (int j = 1; j < 64; ++j)
            CHECK(sh[(size_t)o1[(size_t)l][(size_t)(j - 1)]] >=
                  sh[(size_t)o1[(size_t)l][(size_t)j]]);
    }
    /* One rate at TP1 stays the checkpoint's numbering: no order, every shipped model included. */
    std::vector<std::vector<int32_t>> u1;
    CHECK_EQ(ernie55::ep_order(&u, um, 1, nullptr, &u1), RAD_OK);
    CHECK(u1.empty());
}

/* The parity the #1069 review found: two rates with even totals and even rank counts still
 * landed ODD cohorts on the attention ranks when the deal dealt one expert at a time -- 38 hot
 * experts at TP2 read 19,19, and MoeQ::declare() refuses an odd parity cohort, so the model
 * refused to boot. The pair of one rate is the deal's unit precisely so that a cohort can only
 * ever be cut in even pieces. */
TEST(ernie55_ep_order_deals_even_cohorts_to_even_ranks) {
    const auto in_hot = [](int e) { return e < 38; };   /* 38 experts at the hot rate */
    std::map<int, std::vector<float>> prof;
    for (int l = 1; l < 43; ++l) {
        std::vector<float> v(512);
        for (int e = 0; e < 512; ++e) v[(size_t)e] = in_hot(e) ? 2.0f : 0.1f;
        prof[l] = v;
    }
    RadBuilder b;
    b.expert_profile = prof;
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto u3 = rad_enc_affine(RAD_U3, RAD_BF16, 1, 128);
    for (int e = 0; e < 38; ++e) {
        char n[96];
        std::snprintf(n, sizeof n, "ffn_gate_up_exps.%d.weight", e);
        b.encs.push_back({ n, u3 });
        std::snprintf(n, sizeof n, "ffn_down_exps.%d.weight", e);
        b.encs.push_back({ n, u3 });
    }
    b.encs.push_back({ "ffn_gate_up_exps", mx });
    b.encs.push_back({ "ffn_down_exps", mx });
    auto mp = std::make_unique<ernie55::Model>();   /* heap: g++-14 ICEs as a local */
    ernie55::Model& m = *mp;
    m.g.attn_world = 2;                             /* TP2: both ranks attend, none is free */
    std::vector<std::vector<int32_t>> order;
    CHECK_EQ(ernie55::ep_order(&b, m, 2, nullptr, &order), RAD_OK);
    REQUIRE_EQ(order.size(), (size_t)43);
    for (int l = 1; l < 43; ++l) {
        REQUIRE_EQ(order[(size_t)l].size(), (size_t)512);
        int all = 0;
        for (int j = 0; j < 512; ++j) all += in_hot(order[(size_t)l][(size_t)j]);
        CHECK_EQ(all, 38);
        for (int r = 0; r < 2; ++r) {
            int first = -1, last = -1, n = 0;
            for (int j = r * 256; j < (r + 1) * 256; ++j)
                if (in_hot(order[(size_t)l][(size_t)j])) {
                    if (first < 0) first = j;
                    last = j;
                    ++n;
                }
            CHECK_EQ(n % 2, 0);                     /* the parity MoeQ::declare() demands */
            if (n > 1) CHECK_EQ(last - first + 1, n);
        }
    }
}


TEST(ernie55_tp3_attn_zero_shards_attn_outputs_and_zeros_rank2) {
    /* TP3 is always an attention world of 2: rank 2 is attention-zero. */
    MetaKV mk = ernie55_meta();

    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(rank, 3);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        if (rank == 2) {
            CHECK_EQ(count_op(b, "hca_attn"), 0);
            CHECK_EQ(count_op(b, "hca_compress"), 0);
            CHECK_EQ(count_op(b, "mla_attn_sparse"), 0);
            CHECK_EQ(count_op(b, "dsa_token_score"), 0);
            /* 1 zero_y + 43 M == 1 head-alias part fills = 44 on attention-zero rank 2. */
            CHECK_EQ(count_op(b, "fill"), 44);
            CHECK(find_w(b, "blk.1.attn_q_a.weight") == nullptr);
            CHECK(find_w(b, "blk.0.ffn_gate_up.weight") == nullptr);
            CHECK(find_w(b, "blk.1.ffn_gate_up_exps.342.weight") != nullptr);
            for (const RecKV& kv : b.kv_groups) {
                CHECK(!kv.replicated);
                if (kv.d.kind == RAD_KV_FULL || kv.d.kind == RAD_KV_WINDOW) CHECK(kv.zero);
                else                                                        CHECK(!kv.zero);
            }
        } else {
            CHECK_EQ(count_op(b, "hca_attn"), 74);
            CHECK_EQ(count_op(b, "mla_attn_sparse"), 12);
            CHECK_EQ(count_op(b, "fill"), 0);
            for (const RecKV& kv : b.kv_groups) {
                CHECK(!kv.replicated);
                CHECK(!kv.zero);
            }
            const RecWeight* wo0 = find_w(b, "blk.1.attn_wo_a.0.weight");
            const RecWeight* wo3 = find_w(b, "blk.1.attn_wo_a.3.weight");
            const RecWeight* wo4 = find_w(b, "blk.1.attn_wo_a.4.weight");
            const RecWeight* wo7 = find_w(b, "blk.1.attn_wo_a.7.weight");
            if (rank == 0) {
                REQUIRE(wo0 && wo3);
                CHECK(wo4 == nullptr);
                CHECK(wo7 == nullptr);
            } else {
                REQUIRE(wo4 && wo7);
                CHECK(wo0 == nullptr);
                CHECK(wo3 == nullptr);
            }
            const RecWeight* o1 = find_w(b, "blk.1.attn_output.weight");
            const RecWeight* o7 = find_w(b, "blk.7.attn_output.weight");
            const RecWeight* d0 = find_w(b, "blk.0.ffn_down.weight");
            REQUIRE(o1 && o7 && d0);
            CHECK_EQ(o1->d.shape[1], 4096);
            CHECK_EQ(o1->d.shard, (int)RAD_SHARD_COL);
            CHECK_EQ(o7->d.shape[1], 8192);
            CHECK_EQ(o7->d.shard, (int)RAD_SHARD_COL);
            CHECK_EQ(d0->d.shape[1], 7168);
            CHECK_EQ(d0->d.shard, (int)RAD_SHARD_COL);
        }
        /* 1 embed_ar + 1 shared m.attn_ar + 42 MoE latent all_reduces + 43 M == 1 head-alias
         * part all_reduces = 87 declared. For T == 1 decode on rank < 2, aliased head weights
         * issue 43 part all_reduces + 43 ar_mhc_post (1 + 42 exact reduces are absorbed). For
         * T >= 2 (`{1, 1}` = 2 tokens), whole head weights run without part all_reduce. */
        CHECK_EQ(count_op(b, "all_reduce"), 87);
        CHECK_EQ(count_op(b, "ar_mhc_post"), 2);
        if (rank < 2) {
            const RecWeight* qup = find_w(b, "blk.0.attn_q_up.weight");
            const RecWeight* qup1 = find_w(b, "blk.0.attn_q_up_1.weight");
            const RecWeight* qb = find_w(b, "blk.7.attn_q_b.weight");
            const RecWeight* qb1 = find_w(b, "blk.7.attn_q_b_1.weight");
            const RecWeight* kvb1 = find_w(b, "blk.7.attn_kv_b_1.weight");
            REQUIRE(qup && qup1 && qb && qb1 && kvb1);
            CHECK_EQ(qup->d.shard, RAD_SHARD_NONE);
            CHECK_EQ(qup1->d.shard, RAD_SHARD_ROW);
            CHECK_EQ(qb->d.shard, RAD_SHARD_NONE);
            CHECK_EQ(qb1->d.shard, RAD_SHARD_ROW);
            CHECK_EQ(kvb1->d.shard, RAD_SHARD_ROW);
        }

        auto dec1 = kit(b, { 1 }, {});
        auto dec2 = kit(b, { 1, 1 }, {});
        auto pre = kit(b, {}, { 32 });
        auto ctxs = run_passes(b, ernie55::step, { dec1.get(), dec2.get(), pre.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
        int ar_1 = 0, ar_2 = 0, amp_2 = 0;
        for (const RecIssue& is : ctxs[0]->issues)
            if (b.op_of(is.op)->op == "all_reduce") ++ar_1;
        for (const RecIssue& is : ctxs[1]->issues) {
            if (b.op_of(is.op)->op == "all_reduce") ++ar_2;
            if (b.op_of(is.op)->op == "ar_mhc_post") ++amp_2;
        }
        /* T == 1: 1 embed_ar + 42 moe latent_ar + 43 head-alias part_ar = 86 (plus 44 ar_mhc_post). */
        CHECK_EQ(ar_1, 86);
        /* T >= 2: whole heads skip part_ar, leaving 1 embed_ar + 42 moe latent_ar = 43. */
        CHECK_EQ(ar_2, 43);
        CHECK_EQ(amp_2, 44);
    }
}

TEST(ernie55_declares_and_steps_iqr_v4_experts) {
    MetaKV mk = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b, false, true);
    RadBuildCtx ctx = ernie55_ctx(0, 3);
    REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK(ernie55::models[0]->moe_cfg.expert_iqr);
    CHECK_EQ(count_op(b, "quant_act_fp8"), 0);
    const RecOp* mg = find_op(b, "moe_gemm_q");
    REQUIRE(mg);
    CHECK_EQ(pstr(mg, "dtype"), std::string("i8a8h"));
    CHECK_EQ(pint(mg, "a_group"), 128);
    auto dec = kit(b, { 1, 1 }, {});
    auto pre = kit(b, {}, { 32 });
    auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get() }, 0, 3);
    CHECK_PASSES(b, ctxs);
}

static RadEncoding rad_enc_iqr_bits(int bits, int64_t tile_rows) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", bits == 3 ? RAD_U3 : RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = tile_rows;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

static MetaKV ernie55_dspark_meta() {
    MetaKV mk = ernie55_meta();
    mk.set("dspark_block_size", "7");
    mk.set("dspark_markov_rank", "256");
    mk.set("dspark_noise_token_id", "1024");
    mk.set("dspark_target_layer_ids", "[40, 41, 42]");
    return mk;
}

TEST(ernie55_iq3rs_mixed_u3_u4_tp3_dspark_declares_and_steps) {
    MetaKV mk = ernie55_dspark_meta();
    const auto iq8r = rad_enc_iq8r();
    const auto bf16 = rad_enc_plain(RAD_BF16);
    const auto u3_gu = rad_enc_iqr_bits(3, 512), u3_dn = rad_enc_iqr_bits(3, 256);
    const auto u4_gu = rad_enc_iqr_bits(4, 512), u4_dn = rad_enc_iqr_bits(4, 1024);

    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        for (int l = 1; l <= 45; ++l) {
            const bool gu_u4 = (l >= 38 && l <= 42);
            const bool dn_u4 = (l == 1 || (l >= 33 && l <= 42));
            b.encs.push_back({ "blk." + std::to_string(l) + ".ffn_gate_up_exps.",
                               gu_u4 ? u4_gu : u3_gu });
            b.encs.push_back({ "blk." + std::to_string(l) + ".ffn_down_exps.",
                               dn_u4 ? u4_dn : u3_dn });
        }
        for (const char* k : { "attn_kv_a_rope", "attn_comp_proj", "attn_idx_wk" })
            b.encs.push_back({ k, bf16 });
        for (const char* k : { "ffn_", "attn_q_a", "attn_q_up", "attn_q_b", "attn_kv", "attn_wo_a",
                               "attn_gate", "attn_output", "attn_idx_wq_b", "dspark.feature_proj" })
            b.encs.push_back({ k, iq8r });

        RadBuildCtx ctx = ernie55_ctx(rank, 3, 256, 4096);
        ctx.max_spec = 7;
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        const auto& m = *ernie55::models[(size_t)rank];
        CHECK_EQ(m.layers[1].moe.moe.c.expert_iqr, 1);
        CHECK_EQ(m.layers[40].moe.moe.c.expert_iqr, 1);
        CHECK_EQ(m.ds.st[0].moe.moe.c.expert_iqr, 1);
        for (const RecOp* g : { b.op_of(m.layers[1].moe.moe.op_gu),
                                b.op_of(m.layers[40].moe.moe.op_gu),
                                b.op_of(m.ds.st[0].moe.moe.op_gu) }) {
            REQUIRE(g);
            CHECK_EQ(std::string(g->op), "moe_gemm_q");
            CHECK_EQ(pstr(g, "dtype"), "i8a8h");
        }

        auto trunk = kit(b, { 8 }, { 33 });
        auto cp = context_pass(b, *trunk);
        auto qp = query_pass(b, 1, 7, 7);
        auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get(), qp.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
    }
}

TEST(ernie55_expert_calib_trunk_declares_and_steps) {
    MetaKV mk = ernie55_meta();
    for (int rank : { 0, 2 }) {
        RadBuilder b;
        ernie55_encs(b, false, true);
        RadBuildCtx ctx = ernie55_ctx(rank, 3, 512, 4096);
        ctx.calib_dir = "/tmp/ernie55_exp_calib_test";
        ctx.calib_layer_lo = 1;
        ctx.calib_layer_hi = 3;
        ctx.calib_tokens = 0;
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        const auto& m = *ernie55::models[(size_t)rank];
        CHECK(!m.calib.on);
        CHECK(m.exp_calib.on);
        CHECK(!m.draft);
        CHECK(!m.draft_calib);
        CHECK_EQ(m.exp_calib.lo, 1);
        CHECK_EQ(m.exp_calib.hi, 3);
        CHECK_EQ(m.moe_cfg.rows, 512);
        CHECK(m.moe_cfg.calib_exp_hook.fn != nullptr);
        CHECK_EQ(count_op(b, "gram_accum"), 0);

        auto dec = kit(b, { 1 }, {});
        auto pre = kit(b, {}, { 32 });
        auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
    }
}

TEST(ernie55_expert_calib_dspark_history_declares_and_steps) {
    MetaKV mk = ernie55_dspark_meta();
    for (int rank : { 0, 2 }) {
        RadBuilder b;
        ernie55_encs(b, false, true);
        b.encs.push_back({ "dspark.feature_proj", rad_enc_iq8r() });
        RadBuildCtx ctx = ernie55_ctx(rank, 3, 256, 4096);
        ctx.max_seqs = 16;
        ctx.max_spec = 0;
        ctx.calib_dir = "/tmp/ernie55_exp_calib_test";
        ctx.calib_layer_lo = 43;
        ctx.calib_layer_hi = 46;
        ctx.calib_tokens = 0;
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        const auto& m = *ernie55::models[(size_t)rank];
        CHECK(!m.calib.on);
        CHECK(m.exp_calib.on);
        CHECK(!m.draft);
        CHECK(m.draft_calib);
        CHECK_EQ(b.drafter_name, std::string("dspark-ernie55"));
        CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_HISTORY);
        CHECK_EQ(b.drafter.depth, 0);
        for (int s = 0; s < rad::arch::ErnieDspark::kStages; ++s) {
            const RecOp* a = b.op_of(m.ds.st[s].hca.op_attn);
            if (rank == 0) {
                REQUIRE(a != nullptr);
                CHECK_EQ(std::string(a->op), "hca_attn");
                CHECK_EQ(pint(a, "ratio"), 0);
                CHECK_EQ(pint(a, "anchor"), 0);
            } else {
                CHECK(a == nullptr);
            }
        }

        auto trunk = kit(b, { 1 }, { 16 });
        auto cp = context_pass(b, *trunk);
        auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
    }
}

/* P1: lm_head, attn_comp_proj and ernie_router stored as IQ8R declare gemm_nt_q (i8a8h,
 * group 256) and step, including the drafter's shared head. ep_order permutes both router
 * planes. A bf16 container is the default path above. */
TEST(ernie55_p1_quantized_head_comp_proj_and_router_declare_and_step) {
    MetaKV mk = ernie55_dspark_meta();
    for (int rank : { 0, 2 }) {
        RadBuilder b;
        ernie55_encs(b);
        for (auto& e : b.encs)
            if (e.first == "attn_comp_proj") e.second = rad_enc_iq8r();
        b.encs.push_back({ "ernie_router", rad_enc_iq8r() });
        b.encs.push_back({ "output.weight", rad_enc_iq8r() });
        b.encs.push_back({ "dspark.feature_proj", rad_enc_iq8r() });
        std::vector<float> prof((size_t)512, 1.0f);
        b.expert_profile[1] = prof;
        RadBuildCtx ctx = ernie55_ctx(rank, 3, 256, 4096);
        ctx.max_spec = 7;
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        const auto& m = *ernie55::models[(size_t)rank];
        CHECK(m.head_iq8r);
        CHECK(m.layers[1].moe.router_iq8r);
        const RecOp* rop = b.op_of(m.layers[1].moe.op_router);
        const RecOp* hop = b.op_of(m.head_op);
        const RecOp* dhp = b.op_of(m.ds.op_logits);
        REQUIRE(rop != nullptr);
        REQUIRE(hop != nullptr);
        REQUIRE(dhp != nullptr);
        CHECK_EQ(std::string(rop->op), "gemm_nt_q");
        CHECK_EQ(pstr(rop, "dtype"), std::string("i8a8h"));
        CHECK_EQ(pint(rop, "group"), 256);
        CHECK_EQ(std::string(hop->op), "gemm_nt_q");
        CHECK_EQ(pstr(hop, "dtype"), std::string("i8a8h"));
        CHECK_EQ(std::string(dhp->op), "gemm_nt_q");
        CHECK(b.op_of(m.head_cast) != nullptr);
        CHECK(b.op_of(m.layers[1].moe.op_router_cast) != nullptr);
        CHECK(b.op_of(m.ds.op_head_cast) != nullptr);
        const RecWeight* rw_ = find_w(b, "blk.1.ernie_router.weight");
        const RecWeight* rs = find_w(b, "blk.1.ernie_router.wscale");
        REQUIRE(rw_ != nullptr);
        REQUIRE(rs != nullptr);
        CHECK_EQ(rw_->row_order.size(), (size_t)1024);
        CHECK_EQ(rs->row_order.size(), (size_t)1024);
        if (rank == 0) {
            const RecOp* cp = b.op_of(m.layers[1].hca.comp_proj.op);
            REQUIRE(cp != nullptr);
            CHECK_EQ(std::string(cp->op), "gemm_nt_q");
            CHECK_EQ(pstr(cp, "dtype"), std::string("i8a8h"));
            CHECK_EQ(pint(cp, "group"), 256);
        }

        auto trunk = kit(b, { 8 }, { 33 });
        auto cp = context_pass(b, *trunk);
        auto qp = query_pass(b, 1, 7, 7);
        auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get(), qp.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
    }
}

TEST(ernie55_trunk_shard_splits_the_shared_expert_over_the_world) {
    /* --shard-trunk on: every rank takes its slice of the shared expert's intermediate AND fc2
     * (`ffn_latent_out`) -- whole IQ8R groups, wide slices first, so 2048 cuts 768/768/512 at
     * three ranks and 512 each at four -- folds both partials locally into w.out, and reduces
     * w.out once per MoE layer (or fuses into ar_mhc_post at world == 3 for T <= 32). One rank has
     * nothing to shard across, and declares the layer exactly as it did before the flag existed. */
    MetaKV mk = ernie55_meta();
    for (int world : { 1, 3, 4 }) {
        int64_t off[8] = { 0 }, n[8] = { 0 };
        int64_t o = 0;
        for (int r = 0; r < world; ++r) {
            const int64_t mine = (2048 / 256 / world + (r < 2048 / 256 % world ? 1 : 0)) * 256;
            off[r] = o;
            n[r] = mine;
            o += mine;
        }
        CHECK_EQ(o, (int64_t)2048);

        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            ernie55_encs(b);
            RadBuildCtx ctx = ernie55_ctx(rank, world);
            ctx.trunk_shard = 1;
            REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

            /* The step's collectives: baseline (0 / 87 / 43), plus one per MoE layer (42 layers
             * above layer 0) once the trunk is sharded. */
            const int base_ar = world == 1 ? 0 : world == 3 ? 87 : 43;
            CHECK_EQ(count_op(b, "all_reduce"), base_ar + (world > 1 ? 42 : 0));

            const RecWeight* gu = find_w(b, "blk.1.ffn_gate_up_shexp.weight");
            const RecWeight* dn = find_w(b, "blk.1.ffn_down_shexp.weight");
            const RecWeight* fc2 = find_w(b, "blk.1.ffn_latent_out.weight");
            REQUIRE(gu && dn && fc2);
            if (world == 1) {
                CHECK_EQ(gu->d.shard, RAD_SHARD_NONE);
                CHECK_EQ(dn->d.shard, RAD_SHARD_NONE);
                CHECK_EQ(fc2->d.shard, RAD_SHARD_NONE);
                CHECK(!gu->span_set);
                CHECK(!dn->span_set);
                CHECK(!fc2->span_set);
                RadBuilder plain;
                ernie55_encs(plain);
                RadBuildCtx pctx = ernie55_ctx(rank, world);
                REQUIRE_EQ(ernie55::declare(&plain, mk.meta(), &pctx), RAD_OK);
                /* Compared field by field rather than by graph_hash(): the fake builder keeps a
                 * declared weight's `source` as the pointer the plugin handed it, and a plugin's
                 * name pool can be shorter-lived than the builder, so a hash taken over two
                 * builders' records can read text a later layer wrote over the freed bytes. */
                CHECK_EQ(count_op(plain, "all_reduce"), count_op(b, "all_reduce"));
                CHECK_EQ(plain.ops.size(), b.ops.size());
                CHECK_EQ(plain.bufs.size(), b.bufs.size());
                CHECK_EQ(plain.weights.size(), b.weights.size());
                for (size_t i = 0; i < b.weights.size(); ++i) {
                    CHECK(b.weights[i].name == plain.weights[i].name);
                    CHECK_EQ(b.weights[i].d.shard, plain.weights[i].d.shard);
                    CHECK_EQ(b.weights[i].span_lo, plain.weights[i].span_lo);
                    CHECK_EQ(b.weights[i].span_hi, plain.weights[i].span_hi);
                    CHECK_EQ(b.weights[i].n_part_spans, plain.weights[i].n_part_spans);
                }
            } else {
                CHECK_EQ(gu->d.shard, RAD_SHARD_ROW);
                REQUIRE_EQ(gu->n_part_spans, 2);
                CHECK_EQ(gu->part_lo[0], off[rank]);
                CHECK_EQ(gu->part_hi[0], off[rank] + n[rank]);
                CHECK_EQ(gu->part_lo[1], off[rank]);
                CHECK_EQ(gu->part_hi[1], off[rank] + n[rank]);
                CHECK_EQ(gu->part_total[0], 2048);
                CHECK_EQ(dn->d.shard, RAD_SHARD_COL);
                CHECK(dn->span_set);
                CHECK_EQ(dn->span_lo, off[rank]);
                CHECK_EQ(dn->span_hi, off[rank] + n[rank]);
                CHECK_EQ(fc2->d.shard, RAD_SHARD_COL);
                CHECK(fc2->span_set);
                CHECK_EQ(fc2->span_lo, off[rank]);
                CHECK_EQ(fc2->span_hi, off[rank] + n[rank]);
            }
            /* The layer's extra collective reduces the folded layer output buffer (`y`) rather than
             * `ernie_moe.shared_out`, and at world == 3 (T <= 32) ar_mhc_post absorbs it. */
            const auto ends = [](const std::string& s, const char* suf) {
                const size_t n = std::strlen(suf);
                return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
            };
            int trunk_ar = 0, shexp_ar = 0;
            for (const RecOp& o : b.ops)
                if (o.op == "all_reduce" && !o.reads.empty() && o.reads[0] <= b.bufs.size()) {
                    const std::string& bn = b.bufs[o.reads[0] - 1].name;
                    if (bn == "block_out") ++trunk_ar;
                    if (ends(bn, "ernie_moe.shared_out")) ++shexp_ar;
                }
            CHECK_EQ(shexp_ar, 0);
            /* block_out reduces: (world == 3 ? 1 from l0/attn : 0) + (world > 1 ? 42 MoE layers : 0). */
            CHECK_EQ(trunk_ar, (world == 3 ? 1 : 0) + (world > 1 ? 42 : 0));

            /* Layer 0's dense MLP is sharded over the attention world, and rank 2 carries no
             * attention at all, so it declares none of it. */
            const RecWeight* l0 = find_w(b, "blk.0.ffn_gate_up.weight");
            if (world == 1 || rank < 2) REQUIRE(l0);

            auto dec = kit(b, { 1 }, {});
            auto pre = kit(b, {}, { 64 });
            auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get() }, rank, world);
            CHECK_PASSES(b, ctxs);
            if (world == 3) {
                int amp_dec = 0, y_ar_pre = 0;
                for (const RecIssue& is : ctxs[0]->issues)
                    if (b.op_of(is.op)->op == "ar_mhc_post") ++amp_dec;
                for (const RecIssue& is : ctxs[1]->issues) {
                    const RecOp* o = b.op_of(is.op);
                    if (o->op == "all_reduce" && !o->reads.empty() &&
                        b.bufs[o->reads[0] - 1].name == "block_out")
                        ++y_ar_pre;
                }
                /* Decode T == 1: 43 attn (incl. l0) + 1 l0 ffn + 42 MoE ffn = 86 ar_mhc_post. */
                CHECK_EQ(amp_dec, 86);
                /* Prefill T == 64 (> 32): skips ar_mhc_post, emits 44 m.attn_ar + 42 MoE = 86. */
                CHECK_EQ(y_ar_pre, 86);
            }
        }
    }
}

TEST(ernie55_attn_shard_splits_heads_over_attn_world_and_keeps_tp1_whole) {
    MetaKV mk = ernie55_meta();
    RadArchProbe pb{};
    REQUIRE_EQ(ernie55::probe(mk.meta(), &pb), RAD_OK);
    CHECK_EQ(pb.attn_shard_ok, 1);
    CHECK_EQ(pb.attn_shard_groups, 8);
    CHECK_EQ(pb.attn_shard_ar_hops, 43);
    CHECK(pb.attn_shard_bytes > 1500000000LL);
    CHECK(pb.attn_shard_ar_bytes > 1000000LL);

    for (int world : { 1, 3, 4 }) {
        const int aw = world == 3 ? 2 : world;
        const int64_t lheads = 64 / aw;
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            ernie55_encs(b);
            RadBuildCtx ctx = ernie55_ctx(rank, world);
            ctx.attn_shard = 1;
            REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

            if (world == 1) {
                CHECK_EQ(count_op(b, "all_reduce"), 0);
                CHECK_EQ(count_op(b, "vha_postmix_partial"), 0);
                CHECK_EQ(count_op(b, "vha_postmix"), 43);
            } else {
                const bool zero = rank >= aw;
                CHECK_EQ(count_op(b, "vha_postmix"), 0);
                CHECK_EQ(count_op(b, "vha_postmix_partial"), zero ? 0 : 43);
                CHECK_EQ(count_op(b, "vha_postmix_finish"), zero ? 0 : 43);
                /* 1 embed_ar + 1 shared m.attn_ar + 42 MoE latent_ar + 43 head-partial ar. */
                CHECK_EQ(count_op(b, "all_reduce"), 87);
                if (!zero) {
                    const RecWeight* qup = find_w(b, "blk.0.attn_q_up.weight");
                    const RecWeight* qb  = find_w(b, "blk.7.attn_q_b.weight");
                    const RecWeight* kvb = find_w(b, "blk.7.attn_kv_b.weight");
                    const RecWeight* idx = find_w(b, "blk.7.attn_idx_wq_b.weight");
                    const RecWeight* u0  = find_w(b, "blk.0.attn_vha_u.weight");
                    const RecWeight* v0  = find_w(b, "blk.0.attn_vha_v.weight");
                    REQUIRE(qup && qb && kvb && idx && u0 && v0);
                    CHECK_EQ(qup->d.shard, RAD_SHARD_ROW);
                    CHECK_EQ(qup->span_lo, (int64_t)rank * lheads * 512);
                    CHECK_EQ(qup->span_hi, (int64_t)(rank + 1) * lheads * 512);
                    CHECK_EQ(qb->d.shard, RAD_SHARD_ROW);
                    CHECK_EQ(qb->span_lo, (int64_t)rank * lheads * 256);
                    CHECK_EQ(qb->span_hi, (int64_t)(rank + 1) * lheads * 256);
                    CHECK_EQ(kvb->d.shard, RAD_SHARD_ROW);
                    CHECK_EQ(kvb->span_lo, (int64_t)rank * lheads * 448);
                    CHECK_EQ(kvb->span_hi, (int64_t)(rank + 1) * lheads * 448);
                    CHECK_EQ(idx->d.shard, RAD_SHARD_NONE);
                    CHECK_EQ(u0->d.shard, RAD_SHARD_ROW);
                    CHECK_EQ(u0->span_lo, (int64_t)rank * lheads);
                    CHECK_EQ(v0->span_lo, (int64_t)rank * lheads);
                    const RecOp* ha = find_op(b, "hca_attn");
                    const RecOp* ma = find_op(b, "mla_attn_sparse");
                    REQUIRE(ha && ma);
                    CHECK_EQ(pint(ha, "heads"), lheads);
                    CHECK_EQ(pint(ma, "heads"), lheads);
                }
            }

            auto dec = kit(b, { 1 }, {});
            auto pre = kit(b, {}, { 32 });
            auto mix = kit(b, { 1 }, { 17 });
            auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get(), mix.get() },
                                   rank, world);
            CHECK_PASSES(b, ctxs);
        }
    }
}

TEST(ernie55_i8_kv_uses_int8_for_dsa_latent_and_bf16_for_hca) {
    MetaKV mk = ernie55_meta();
    RadArchProbe pb{};
    REQUIRE_EQ(ernie55::probe(mk.meta(), &pb), RAD_OK);
    CHECK_EQ(pb.kv_fp8_ok, 0);
    for (int rank : { 0, 2 }) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(rank, 3);
        ctx.kv_dtype = RAD_I8;
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        bool saw_dsa_lat = false, saw_hca_raw = false;
        for (const RecKV& g : b.kv_groups) {
            if (g.name == "kv_dsa_latent") { CHECK_EQ(g.d.dtype, (uint32_t)RAD_I8);   saw_dsa_lat = true; }
            if (g.name == "kv_hca_raw")    { CHECK_EQ(g.d.dtype, (uint32_t)RAD_BF16); saw_hca_raw = true; }
        }
        CHECK(saw_dsa_lat && saw_hca_raw);
        if (rank == 0) {
            const RecOp* ma = find_op(b, "mla_attn_sparse");
            const RecOp* ha = find_op(b, "hca_attn");
            REQUIRE(ma && ha);
            CHECK_EQ(pstr(ma, "kv_dtype"), std::string("i8"));
            int dsa_stores = 0, hca_stores = 0;
            for (const RecOp& o : b.ops) {
                if (o.op != "kv_store") continue;
                if (pint(&o, "head_dim") == 288) { CHECK_EQ(pstr(&o, "kv_dtype"), std::string("i8")); ++dsa_stores; }
                else { CHECK_EQ(pstr(&o, "kv_dtype"), std::string("bf16")); ++hca_stores; }
            }
            CHECK(dsa_stores > 0 && hca_stores > 0);
            auto dec = kit(b, { 1 }, {});
            auto pre = kit(b, {}, { 32 });
            auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get() }, rank, 3);
            CHECK_PASSES(b, ctxs);
        }
    }
    {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        ctx.kv_dtype = RAD_F8E4M3;
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
}

TEST(ernie55_refuses_a_container_mixing_the_two_expert_arms) {
    MetaKV mk = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b, false, true);
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs.insert(b.encs.begin(), { "blk.30.ffn_gate_up_exps", mx });
    RadBuildCtx ctx = ernie55_ctx(0, 2);
    CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }), RAD_E_DTYPE);
}

RAD_TEST_MAIN()
