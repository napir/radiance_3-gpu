/* nemochonk_test.cpp -- CPU reference math verification and static graph declaration tests for
 * Mistral 5 / NemoChonk (Nano-95B-A7B and Flash-422B-A24B).
 *
 * Tests:
 *   1. Static architecture declare() on real Nano-95B (72L / 40 fused blocks, score bias) and
 *      real Flash-422B (92L / 52 fused blocks, logit bias, decay lower_bound=-20.0) at world=1
 *      and world=4 (4-way EP + vocab sharding).
 *   2. Exact closed-form CPU reference parity on libref.so for every NemoChonk op:
 *      - wide_res_init, wide_res_read_rmsnorm, wide_res_write
 *      - clamped_relu2 (C=16.0)
 *      - gdp_conv_step (prefill vs single-token decode state continuity + pos=0 reset)
 *      - gdp_recurrence (3-step Householder GDP, Nano unclamped vs Flash LB=-20.0,
 *        prefill vs single-token decode state & output parity)
 *      - gdp_rmsnorm_gated (Mamba2 norm_before_gate=false order)
 *      - quant_fp8_pow2 (upward pow2 scale without WHT, exact pow2 boundary, zero row)
 *      - dsa_index_store + dsa_token_score + dsa_token_select (window=0) + sparse_mqa_attn
 *        (BF16 and FP8 KV cache vs explicit dense causal MQA reference)
 *      - router_sigmoid_topk (bias_space=0 Nano score vs bias_space=1 Flash logit)
 *      - moe_gemm_q (OCP MXFP4 mxfp4a8, group=128, parts=1) vs direct E2M1 + UE8M0 FP32 matmul.
 */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../arch/nemochonk/nemochonk.cpp"
#pragma GCC diagnostic pop

namespace {

/* ==================================================================== libref dlopen helper */

struct RefLib {
    void* handle = nullptr;
    int (*count_fn)(void) = nullptr;
    const RadKernelInfo* (*at_fn)(int) = nullptr;

    bool load() {
        if (handle) return true;
        const char* home = std::getenv("RADIANCE_HOME");
        std::vector<std::string> paths;
        if (home && *home) {
            std::string h(home);
            size_t pos = 0;
            while (pos <= h.size()) {
                size_t col = h.find(':', pos);
                std::string dir = (col == std::string::npos) ? h.substr(pos) : h.substr(pos, col - pos);
                if (!dir.empty()) paths.push_back(dir + "/kernels/libref.so");
                if (col == std::string::npos) break;
                pos = col + 1;
            }
        }
        paths.push_back("radiance_home/kernels/libref.so");
        for (const auto& p : paths) {
            handle = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (handle) break;
        }
        if (!handle) return false;
        count_fn = (int(*)(void))dlsym(handle, "rad_kernel_count");
        at_fn    = (const RadKernelInfo*(*)(int))dlsym(handle, "rad_kernel_at");
        return count_fn && at_fn;
    }

    RadLaunchFn find(const char* op) {
        if (!load()) return nullptr;
        const int n = count_fn();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = at_fn(i);
            if (k && k->op && !std::strcmp(k->op, op)) return k->launch;
        }
        return nullptr;
    }
};

RefLib g_ref;

uint16_t f32_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf16_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x = 0;
    std::memcpy(&x, &u, 4);
    return x;
}

RadTensor make_t(void* data, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (int)sh.size();
    int i = 0;
    for (int64_t s : sh) t.shape[i++] = s;
    int64_t st = 1;
    for (int j = t.rank - 1; j >= 0; --j) {
        t.stride[j] = st;
        st *= t.shape[j];
    }
    return t;
}

int call_op(const char* op, std::initializer_list<RadTensor> ts, std::initializer_list<RadParam> ps) {
    RadLaunchFn fn = g_ref.find(op);
    if (!fn) return RAD_E_UNSUPPORTED;
    std::vector<RadTensor> tv(ts);
    std::vector<RadParam> pv(ps);
    RadArgs a{};
    a.t = tv.data();
    a.n_t = (int)tv.size();
    a.p = pv.data();
    a.n_p = (int)pv.size();
    a.world_size = 1;
    return fn(&a, nullptr);
}

/* ==================================================================== arch meta builders */

struct NcMeta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta meta{};

    explicit NcMeta(bool flash) {
        const char* nano_pat =
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        const char* flash_pat =
            "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        const int64_t D    = flash ? 5632 : 3072;
        const int64_t Hq   = flash ? 32 : 16;
        const int64_t Hgdp = flash ? 40 : 24;
        const int64_t Hidx = flash ? 8 : 4;
        const int64_t Dff  = flash ? 28672 : 16384;
        const int64_t Dlat = flash ? 1536 : 768;
        const int64_t Dexp = flash ? 7168 : 4096;
        const int64_t nL   = flash ? 92 : 72;

        auto add = [&](const char* key, const std::string& val) {
            k.push_back(key);
            v.push_back(val);
        };
        add("dim", std::to_string(D));
        add("n_layers", std::to_string(nL));
        add("head_dim", "256");
        add("hidden_dim", std::to_string(Dff));
        add("n_heads", std::to_string(Hq));
        add("n_kv_heads", "1");
        add("norm_eps", "1e-5");
        add("vocab_size", "262144");
        add("max_position_embeddings", "1048576");
        add("hybrid_layer_pattern", flash ? flash_pat : nano_pat);
        add("residual.wide_residual.num_residuals", "3");
        add("residual.wide_residual.max_forget_scale", "0.1");
        add("gdp.n_heads", std::to_string(Hgdp));
        add("gdp.k_head_dim", "128");
        add("gdp.v_head_dim", "64");
        add("gdp.conv_kernel_size", "4");
        add("gdp.num_householder", "3");
        add("gdp.decay.lower_bound", flash ? "-20.0" : "");
        add("dsa.n_heads", std::to_string(Hidx));
        add("dsa.head_dim", "128");
        add("dsa.topk", "2048");
        add("dsa.norm_eps", "1e-6");
        add("moe.num_experts", "512");
        add("moe.num_experts_per_tok", "10");
        add("moe.num_shared_experts", "1");
        add("moe.expert_hidden_dim", std::to_string(Dexp));
        add("moe.latent_dim", std::to_string(Dlat));
        add("moe.routed_scale", "3.16");
        add("moe.router_bias_space", flash ? "logit" : "score");
        add("moe.experts_fake_quant", "mxfp4");
        add("activation.clamp_scale", "16.0");
        add("mtp.n_layers", "1");
        add("mtp.depth", "3");
        add("mtp.is_moe", "true");
        add("mtp.shortcut_moe", flash ? "false" : "true");
        add("mtp.dsa.n_heads", std::to_string(Hidx));
        add("mtp.dsa.head_dim", "128");
        add("mtp.dsa.topk", "2048");
        add("mtp.dsa.norm_eps", "1e-6");

        for (size_t i = 0; i < k.size(); ++i) {
            kp.push_back(k[i].c_str());
            vp.push_back(v[i].c_str());
        }
        meta.arch_id         = "nemochonk";
        meta.n_layers        = nL;
        meta.n_embd          = D;
        meta.n_head          = Hq;
        meta.n_head_kv       = 1;
        meta.head_dim        = 256;
        meta.n_ff            = Dff;
        meta.n_vocab         = 262144;
        meta.n_ctx_train     = 1048576;
        meta.n_expert        = 512;
        meta.n_expert_used   = 10;
        meta.n_expert_shared = 1;
        meta.rms_eps         = 1e-5f;
        meta.rope_theta      = 10000.0f;
        meta.n_kv            = (int)kp.size();
        meta.kv_key          = kp.data();
        meta.kv_val          = vp.data();
    }
};

RadBuildCtx nc_ctx(int rank, int world) {
    RadBuildCtx c{};
    c.rank       = rank;
    c.world_size = world;
    c.max_tok    = 64;
    c.max_seqs   = 4;
    c.max_ctx    = 4096;
    c.max_spec   = 0;
    c.kv_dtype   = RAD_BF16;
    return c;
}

}  /* namespace */

/* ==================================================================== 1. Arch declare tests */

TEST(nemochonk_declare_nano_and_flash_world1_and_world4) {
    for (bool flash : { false, true }) {
        NcMeta m(flash);
        for (int world : { 1, 4 }) {
            RadBuilder b{};
            RadBuildCtx ctx = nc_ctx(0, world);
            const int rc = nemochonk::declare(&b, &m.meta, &ctx);
            CHECK_EQ(rc, RAD_OK);

            const auto* mdl = nemochonk::g_models[0].get();
            CHECK(mdl != nullptr);
            const int expected_blocks = flash ? 52 : 40;
            CHECK_EQ((int)mdl->blocks.size(), expected_blocks);
            CHECK_EQ(mdl->n_expert_local, 512 / world);
            CHECK_EQ(mdl->c.router_bias_space, flash ? 1 : 0);
            CHECK_EQ(mdl->c.gdp_has_lb, flash);

            /* Verify router bias_space and gdp_recurrence has_lower_bound in declared ops. */
            int n_gdp = 0, n_dsa = 0, n_router = 0, n_mxfp4_moe = 0;
            for (const auto& op : b.ops) {
                if (op.op == "gdp_recurrence") {
                    ++n_gdp;
                    int64_t has_lb = -1;
                    for (const auto& p : op.p)
                        if (p.key == "has_lower_bound") has_lb = p.ival;
                    CHECK_EQ(has_lb, flash ? 1 : 0);
                } else if (op.op == "sparse_mqa_attn") {
                    ++n_dsa;
                } else if (op.op == "router_sigmoid_topk") {
                    ++n_router;
                    int64_t bs = -1;
                    for (const auto& p : op.p)
                        if (p.key == "bias_space") bs = p.ival;
                    CHECK_EQ(bs, flash ? 1 : 0);
                } else if (op.op == "moe_gemm_q") {
                    ++n_mxfp4_moe;
                }
            }
            CHECK_EQ(n_gdp, flash ? 40 : 32);
            CHECK_EQ(n_dsa, flash ? 12 : 8);
            CHECK_EQ(n_router, flash ? 36 : 28);
            CHECK_EQ(n_mxfp4_moe, (flash ? 36 : 28) * 2);

            /* Confirm zero vision or MTP mappings were declared. */
            for (const auto& w : b.weights) {
                CHECK(w.name.find("vision") == std::string::npos);
                CHECK(w.name.find("mtp") == std::string::npos);
            }

            nemochonk::g_models[0].reset();
        }
    }
}


/* World 3 (TP3): n_head = 16 (Nano) / 32 (Flash) does not divide by 3, so geom_from's
 * attn_replicate_ok keeps every DSA head on every rank through the tp_dsa=false path. The
 * shared expert (expert_hidden_dim 4096 / 7168 % 3 != 0) and the dense FFN (hidden_dim
 * 16384 / 28672 % 3 != 0) replicate too, GDP (24 heads % 3 == 0) splits, routed experts
 * split 172/170/170 and the vocabulary splits unevenly. No all-reduce follows the replicated
 * DSA, shared expert or dense FFN outputs; only the embedding, GDP and routed-expert latent
 * outputs all-reduce. */
TEST(nemochonk_declare_world3_replicated_attention_and_experts) {
    const int64_t counts[3] = { 172, 170, 170 };
    const int64_t bases[3]  = { 0, 172, 342 };
    const int64_t spans[3][2] = { { 0, 87424 }, { 87424, 87424 }, { 174848, 87296 } };
    for (bool flash : { false, true }) {
        NcMeta m(flash);
        const int64_t Hq      = flash ? 32 : 16;
        const int64_t Dff     = flash ? 28672 : 16384;
        const int64_t Dexp    = flash ? 7168 : 4096;
        const int64_t n_dsa   = flash ? 12 : 8;
        const int64_t n_router = flash ? 36 : 28;
        const int64_t n_gdp   = flash ? 40 : 32;

        /* geometry option alone: the flag is required at world 3, and does not change world 2. */
        {
            RadBuildCtx ctx = nc_ctx(0, 3);
            rad::arch::Geom g{};
            CHECK_EQ(rad::arch::geom_from(g, &m.meta, &ctx, "bf16", RAD_BF16, true, false),
                     RAD_E_INVAL);
            CHECK_EQ(rad::arch::geom_from(g, &m.meta, &ctx, "bf16", RAD_BF16, true, false, true),
                     RAD_OK);
            CHECK_EQ(g.n_head, Hq);
            CHECK_EQ(g.n_head_kv, 1);
            CHECK_EQ(g.kv_off, 0);
            CHECK_EQ(g.attn_world, 3);
            CHECK(!g.attn_zero);
            CHECK_EQ(g.n_ff, Dff);
            RadBuildCtx ctx2 = nc_ctx(1, 2);
            rad::arch::Geom g2{};
            CHECK_EQ(rad::arch::geom_from(g2, &m.meta, &ctx2, "bf16", RAD_BF16, true, false, true),
                     RAD_OK);
            CHECK_EQ(g2.n_head, Hq / 2);
            CHECK_EQ(g2.n_head_kv, 1);
            CHECK_EQ(g2.kv_off, 0);
        }

        /* no --expert-split at world 3: 512 experts do not divide by 3, so declare refuses. */
        {
            RadBuilder b{};
            RadBuildCtx ctx = nc_ctx(0, 3);
            ctx.max_spec = 3;
            CHECK_EQ(nemochonk::declare(&b, &m.meta, &ctx), RAD_E_UNSUPPORTED);
        }

        for (int rank = 0; rank < 3; ++rank) {
            RadBuilder b{};
            RadBuildCtx ctx = nc_ctx(rank, 3);
            ctx.max_spec = 3;
            ctx.expert_split = "172,170,170";
            CHECK_EQ(nemochonk::declare(&b, &m.meta, &ctx), RAD_OK);

            const auto* mdl = nemochonk::g_models[rank].get();
            CHECK(mdl != nullptr);
            if (!mdl) continue;
            CHECK_EQ(mdl->g.n_head, Hq);
            CHECK_EQ(mdl->g.n_head_kv, 1);
            CHECK_EQ(mdl->g.kv_off, 0);
            CHECK_EQ(mdl->g.attn_world, 3);
            CHECK(!mdl->g.attn_zero);
            CHECK_EQ(mdl->n_expert_local, counts[rank]);
            CHECK_EQ(mdl->expert_base, bases[rank]);
            CHECK_EQ(mdl->g.vocab_off, spans[rank][0]);
            CHECK_EQ(mdl->g.n_vocab, spans[rank][1]);

            int n_dsa_w = 0, n_dsa_wo = 0, n_dense_w1 = 0, n_dense_w2 = 0;
            int n_sh_w1 = 0, n_sh_w2 = 0, n_emb = 0, n_head_sh = 0;
            int moe_blk = -1;
            for (size_t bi = 0; bi < mdl->blocks.size(); ++bi)
                if (mdl->blocks[bi].spec.ffn == nemochonk::FFN_MOE) { moe_blk = (int)bi; break; }
            CHECK(moe_blk >= 0);
            const std::string pre = "blk." + std::to_string(moe_blk) + ".exp.";
            bool saw_first = false, saw_last = false, saw_prev = false;
            bool saw_mtp_first = false, saw_mtp_last = false;
            const std::string first = pre + std::to_string(bases[rank]) + ".w1.weight";
            const std::string last  = pre + std::to_string(bases[rank] + counts[rank] - 1) +
                                      ".w1.weight";
            const std::string prev  = pre + std::to_string(bases[rank] - 1) + ".w1.weight";
            const std::string mtp_first = "mtp.blk.0.exp." + std::to_string(bases[rank]) +
                                          ".w1.weight";
            const std::string mtp_last  = "mtp.blk.0.exp." +
                                          std::to_string(bases[rank] + counts[rank] - 1) +
                                          ".w1.weight";
            for (const auto& w : b.weights) {
                if (w.name == first) saw_first = true;
                if (w.name == last) saw_last = true;
                if (w.name == prev) saw_prev = true;
                if (w.name == mtp_first) saw_mtp_first = true;
                if (w.name == mtp_last) saw_mtp_last = true;
                auto ends = [&](const char* sfx) {
                    const size_t n = std::strlen(sfx);
                    return w.name.size() >= n &&
                           w.name.compare(w.name.size() - n, n, sfx) == 0;
                };
                if (ends(".dsa_wq.weight")) {
                    ++n_dsa_w;
                    CHECK_EQ(w.d.shape[0], Hq * 256);
                    CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
                } else if (ends(".dsa_wo.weight")) {
                    ++n_dsa_wo;
                    CHECK_EQ(w.d.shape[1], Hq * 256);
                    CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
                } else if (ends(".dff_w1.weight")) {
                    ++n_dense_w1;
                    CHECK_EQ(w.d.shape[0], Dff);
                    CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
                } else if (ends(".dff_w2.weight")) {
                    ++n_dense_w2;
                    CHECK_EQ(w.d.shape[1], Dff);
                    CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
                } else if (ends(".moe_sh_w1.weight")) {
                    ++n_sh_w1;
                    CHECK_EQ(w.d.shape[0], Dexp);
                    CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
                } else if (ends(".moe_sh_w2.weight")) {
                    ++n_sh_w2;
                    CHECK_EQ(w.d.shape[1], Dexp);
                    CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
                } else if (w.name == "token_embd.weight" || w.name == "output.weight") {
                    ++n_emb;
                    CHECK_EQ(w.d.shape[0], spans[rank][1]);
                    CHECK_EQ(w.d.shard, (int)RAD_SHARD_ROW);
                    CHECK(w.span_set);
                    CHECK_EQ(w.span_lo, spans[rank][0]);
                    CHECK_EQ(w.span_hi, spans[rank][0] + spans[rank][1]);
                }
            }
            CHECK(saw_first);
            CHECK(saw_last);
            CHECK(saw_mtp_first);
            CHECK(saw_mtp_last);
            if (rank > 0) CHECK(!saw_prev);
            CHECK_EQ(n_dsa_w, n_dsa + 1);
            CHECK_EQ(n_dsa_wo, n_dsa + 1);
            CHECK_EQ(n_dense_w1, n_dense_w2);
            CHECK(n_dense_w1 > 0);
            CHECK_EQ(n_sh_w1, n_router + 1);
            CHECK_EQ(n_sh_w2, n_router + 1);
            CHECK_EQ(n_emb, 2);

            int n_attn = 0, n_ar_embed = 0, n_ar_uout = 0, n_ar_zout = 0, n_ar_shout = 0;
            int n_gdp_ops = 0, n_router_ops = 0, n_mxfp4 = 0;
            auto bname = [&](rad_buf h) -> const char* {
                return (h && h <= (rad_buf)b.bufs.size()) ? b.bufs[h - 1].name.c_str() : "";
            };
            for (const auto& op : b.ops) {
                if (op.op == "sparse_mqa_attn") {
                    ++n_attn;
                    for (const auto& p : op.p)
                        if (p.key == "n_head") { CHECK_EQ(p.ival, Hq); ++n_head_sh; }
                } else if (op.op == "gdp_recurrence") {
                    ++n_gdp_ops;
                } else if (op.op == "router_sigmoid_topk") {
                    ++n_router_ops;
                } else if (op.op == "moe_gemm_q") {
                    ++n_mxfp4;
                } else if (op.op == "all_reduce") {
                    for (rad_buf h : op.writes) {
                        const std::string n = bname(h);
                        if (n == "x_emb") ++n_ar_embed;
                        else if (n == "u_out") ++n_ar_uout;
                        else if (n == "moe.z_out") ++n_ar_zout;
                        else if (n == "moe.sh_out") ++n_ar_shout;
                    }
                }
            }
            CHECK_EQ(n_attn, n_dsa + 1);
            CHECK_EQ(n_head_sh, n_dsa + 1);
            CHECK_EQ(n_gdp_ops, n_gdp);
            CHECK_EQ(n_router_ops, n_router + 1);
            CHECK_EQ(n_mxfp4, (n_router + 1) * 2);
            CHECK_EQ(n_ar_embed, 1);
            /* GDP only: DSA and dense FFN add no all-reduce at world 3. */
            CHECK_EQ(n_ar_uout, n_gdp_ops);
            /* routed-expert latent output: trunk + MTP. */
            CHECK_EQ(n_ar_zout, n_router_ops);
            /* shared expert replicated on every rank, no all-reduce. */
            CHECK_EQ(n_ar_shout, 0);

            nemochonk::g_models[rank].reset();
        }
    }
}

TEST(nemochonk_declare_mtp_and_probe_nano_vs_flash) {
    for (bool flash : { false, true }) {
        NcMeta m(flash);
        RadArchProbe pr{};
        CHECK_EQ(nemochonk::probe(&m.meta, &pr), RAD_OK);
        CHECK_EQ(pr.draft_depth, 3);
        CHECK_EQ(pr.kv_fp8_ok, 1);

        RadBuilder b{};
        RadBuildCtx ctx = nc_ctx(1, 4);
        ctx.max_spec = 3;
        ctx.expert_split = "152,56,152,152";
        const int rc = nemochonk::declare(&b, &m.meta, &ctx);
        CHECK_EQ(rc, RAD_OK);

        const auto* mdl = nemochonk::g_models[1].get();
        CHECK(mdl != nullptr);
        CHECK(mdl->have_mtp);
        CHECK_EQ(mdl->mtp.shortcut_moe, !flash);
        CHECK_EQ(mdl->mtp.layer_grp, flash ? 92 : 72);
        CHECK_EQ(mdl->n_expert_local, 56);
        CHECK_EQ(mdl->expert_base, 152);

        bool saw_eh = false, saw_sc_norm = false, saw_mtp_exp = false;
        for (const auto& w : b.weights) {
            if (w.name == "mtp.eh_proj.weight") saw_eh = true;
            if (w.name == "mtp.blk.0.sc_moe.pre_norm.weight") saw_sc_norm = true;
            if (w.name == "mtp.blk.0.exp.152.w1.weight") {
                saw_mtp_exp = true;
                CHECK_EQ(w.d.group.layer, flash ? 92 : 72);
            }
        }
        CHECK(saw_eh);
        CHECK_EQ(saw_sc_norm, !flash);
        CHECK(saw_mtp_exp);

        int n_dsa = 0, n_router = 0, n_ple = 0;
        for (const auto& op : b.ops) {
            if (op.op == "sparse_mqa_attn") ++n_dsa;
            if (op.op == "router_sigmoid_topk") ++n_router;
            if (op.op == "ple_conv") ++n_ple;
        }
        CHECK_EQ(n_dsa, (flash ? 12 : 8) + 1);
        CHECK_EQ(n_router, (flash ? 36 : 28) + 1);
        CHECK_EQ(n_ple, (flash ? 40 : 32) * 3);

        nemochonk::g_models[1].reset();
    }
}

TEST(nemochonk_declare_vision_pixtral_and_probe) {
    for (bool flash : { false, true }) {
        NcMeta m(flash);
        auto add_kv = [&](const char* key, const char* val) {
            m.k.push_back(key);
            m.v.push_back(val);
        };
        add_kv("vision_encoder.hidden_size", "2048");
        add_kv("vision_encoder.intermediate_size", "6144");
        add_kv("vision_encoder.num_hidden_layers", "30");
        add_kv("vision_encoder.num_attention_heads", "16");
        add_kv("vision_encoder.patch_size", "14");
        add_kv("vision_encoder.num_channels", "3");
        add_kv("vision_encoder.image_size", "1540");
        add_kv("vision_encoder.max_image_size", "1540");
        add_kv("vision_encoder.rope_theta", "10000.0");
        add_kv("vision_encoder.spatial_merge_size", "2");
        add_kv("vision_encoder.image_token_id", "10");
        add_kv("vision_encoder.mm_projector_id", "patch_merge");
        add_kv("vision_encoder.add_pre_mm_projector_layer_norm", "true");
        add_kv("vision_encoder.adapter_bias", "false");
        add_kv("vision_encoder.projector_gelu_tanh_approximate", "true");
        add_kv("vision_config.model_type", "pixtral");
        m.kp.clear();
        m.vp.clear();
        for (size_t i = 0; i < m.k.size(); ++i) {
            m.kp.push_back(m.k[i].c_str());
            m.vp.push_back(m.v[i].c_str());
        }
        m.meta.n_kv   = (int)m.kp.size();
        m.meta.kv_key = m.kp.data();
        m.meta.kv_val = m.vp.data();

        RadArchProbe pr{};
        CHECK_EQ(nemochonk::probe(&m.meta, &pr), RAD_OK);
        CHECK_EQ(pr.enc_merge, 4);

        for (int world : { 1, 4 }) {
            RadBuilder b{};
            RadBuildCtx ctx = nc_ctx(0, world);
            ctx.max_spec = 3;
            ctx.max_enc_patches = 16384;
            const int rc = nemochonk::declare(&b, &m.meta, &ctx);
            CHECK_EQ(rc, RAD_OK);

            const auto* mdl = nemochonk::g_models[0].get();
            CHECK(mdl != nullptr);
            CHECK(mdl->vision.on);
            CHECK_EQ(b.encoder_name, std::string("vision"));
            CHECK_EQ((int)b.encoder.modalities, (int)RAD_MM_IMAGE);
            CHECK_EQ(b.encoder.patch_dim, 588);
            CHECK_EQ(b.encoder.merge, 4);
            CHECK_EQ(b.encoder.n_embd, flash ? 5632 : 3072);
            CHECK_EQ(b.encoder.max_patches, 16384);

            int n_rope = 0, n_eattn = 0, n_merge = 0, n_gelu_tanh = 0, n_scatter = 0;
            for (const auto& op : b.ops) {
                if (op.op == "pixtral_rope") ++n_rope;
                else if (op.op == "attn_dense") ++n_eattn;
                else if (op.op == "pixtral_merge") ++n_merge;
                else if (op.op == "gelu_tanh") ++n_gelu_tanh;
                else if (op.op == "scatter_rows") ++n_scatter;
            }
            CHECK_EQ(n_rope, 30);
            CHECK_EQ(n_eattn, 30);
            CHECK_EQ(n_merge, 1);
            CHECK_EQ(n_gelu_tanh, 1);
            CHECK_EQ(n_scatter, 1);

            /* Verify native Mistral wq/wk RoPE row permutation (head_dim=128, half=64):
             * dest row 0 -> src 0, dest row 1 -> src 2, dest row 64 -> src 1, dest row 65 -> src 3. */
            std::vector<int> q_rows;
            for (const auto& mp : b.maps) {
                if (mp.declared != "v.blk.0.qkv.weight") continue;
                for (size_t j = 0; j < mp.src.size(); ++j) {
                    if (mp.src[j].find("attention.wq.weight") != std::string::npos)
                        q_rows.push_back(mp.src_index[j]);
                }
            }
            CHECK_EQ((int)q_rows.size(), 2048);
            CHECK_EQ(q_rows[0], 0);
            CHECK_EQ(q_rows[1], 2);
            CHECK_EQ(q_rows[63], 126);
            CHECK_EQ(q_rows[64], 1);
            CHECK_EQ(q_rows[65], 3);
            CHECK_EQ(q_rows[127], 127);
            CHECK_EQ(q_rows[128], 128);
            CHECK_EQ(q_rows[192], 129);

            nemochonk::g_models[0].reset();
        }
    }
}

TEST(nemochonk_ref_gdp_recurrence_speculative_verify_rollback) {
    /* Verify 2D slots[1, 4] + accepted rollback matches clean 1-token-at-a-time recurrence
     * when speculative draft tokens 2 and 3 are rejected (only 2 of 4 accepted)! */
    const int64_t H = 2, dk = 8, dv = 4, nh = 3;
    const int64_t N_TOT = 8;
    std::vector<float> q((size_t)(N_TOT * H * dk)), k((size_t)(N_TOT * H * nh * dk)),
                       v((size_t)(N_TOT * H * nh * dv)), adec((size_t)(N_TOT * H)),
                       b((size_t)(N_TOT * H * nh)), A_log = { 1.1f, 2.2f }, dt_bias = { 0.3f, 0.8f };
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float)(i + 1) * 0.17f);
    for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos((float)(i + 2) * 0.29f);
    for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin((float)(i + 3) * 0.11f);
    for (size_t i = 0; i < adec.size(); ++i) adec[i] = 0.5f + 0.2f * (float)(i % 7);
    for (size_t i = 0; i < b.size(); ++i) b[i] = -0.3f + 0.4f * (float)(i % 5);

    /* Golden path: tokens 0, 1 (prefill), then 2, 3 (accepted), then 6, 7 (new tokens after rejecting 4, 5). */
    const int64_t golden_idx[6] = { 0, 1, 2, 3, 6, 7 };
    std::vector<float> S_gold((size_t)(6 * H * dv * dk), 0.0f);
    std::vector<float> o_gold((size_t)(6 * H * dv), 0.0f);
    for (int64_t step = 0; step < 6; ++step) {
        const int64_t idx = golden_idx[step];
        std::vector<int32_t> cu1 = { 0, 1 }, sl1 = { 1 }, pos1 = { (int32_t)step };
        CHECK_EQ(call_op("gdp_recurrence",
                         { make_t(q.data() + idx * H * dk, RAD_F32, { 1, H * dk }),
                           make_t(k.data() + idx * H * nh * dk, RAD_F32, { 1, H * nh * dk }),
                           make_t(v.data() + idx * H * nh * dv, RAD_F32, { 1, H * nh * dv }),
                           make_t(adec.data() + idx * H, RAD_F32, { 1, H }),
                           make_t(b.data() + idx * H * nh, RAD_F32, { 1, H * nh }),
                           make_t(A_log.data(), RAD_F32, { H }),
                           make_t(dt_bias.data(), RAD_F32, { H }),
                           make_t(S_gold.data(), RAD_F32, { 6, H, dv, dk }),
                           make_t(cu1.data(), RAD_I32, { 2 }),
                           make_t(sl1.data(), RAD_I32, { 1 }),
                           make_t(pos1.data(), RAD_I32, { 1 }),
                           make_t(o_gold.data() + step * H * dv, RAD_F32, { 1, H * dv }) },
                         { RAD_INT("M", 1), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                           RAD_INT("v_dim", dv), RAD_INT("num_householder", nh), RAD_INT("seqs", 1),
                           RAD_INT("has_lower_bound", 1), RAD_F64("lower_bound", -20.0),
                           RAD_STR("dtype", "f32") }),
                 RAD_OK);
    }

    /* Speculative path with 2D slots[1, 4] = {1, 2, 3, 4}:
     *   1) Prefill tokens 0, 1 (no accepted -> commits to slot 1).
     *   2) Verify tokens 2, 3, 4, 5 with accepted = {1} -> reads slot 1, writes slots {1, 2, 3, 4}.
     *   3) Reject tokens 4, 5 (only 2 accepted): verify tokens 6, 7 with accepted = {2} -> reads slot 2! */
    std::vector<float> S_spec((size_t)(6 * H * dv * dk), 0.0f);
    std::vector<int32_t> sl2d = { 1, 2, 3, 4 };

    /* 1) Prefill 2 tokens */
    std::vector<float> o_p((size_t)(2 * H * dv), 0.0f);
    std::vector<int32_t> cu_p = { 0, 2 }, pos_p = { 0, 1 };
    CHECK_EQ(call_op("gdp_recurrence",
                     { make_t(q.data(), RAD_F32, { 2, H * dk }),
                       make_t(k.data(), RAD_F32, { 2, H * nh * dk }),
                       make_t(v.data(), RAD_F32, { 2, H * nh * dv }),
                       make_t(adec.data(), RAD_F32, { 2, H }),
                       make_t(b.data(), RAD_F32, { 2, H * nh }),
                       make_t(A_log.data(), RAD_F32, { H }),
                       make_t(dt_bias.data(), RAD_F32, { H }),
                       make_t(S_spec.data(), RAD_F32, { 6, H, dv, dk }),
                       make_t(cu_p.data(), RAD_I32, { 2 }),
                       make_t(sl2d.data(), RAD_I32, { 1, 4 }),
                       make_t(pos_p.data(), RAD_I32, { 2 }),
                       make_t(o_p.data(), RAD_F32, { 2, H * dv }) },
                     { RAD_INT("M", 2), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                       RAD_INT("v_dim", dv), RAD_INT("num_householder", nh), RAD_INT("seqs", 1),
                       RAD_INT("has_lower_bound", 1), RAD_F64("lower_bound", -20.0),
                       RAD_STR("dtype", "f32") }),
             RAD_OK);

    /* 2) Verify 4 tokens (2, 3, 4, 5) with accepted = 1 */
    std::vector<float> o_v1((size_t)(4 * H * dv), 0.0f);
    std::vector<int32_t> cu_v1 = { 0, 4 }, pos_v1 = { 2, 3, 4, 5 }, acc1 = { 1 };
    CHECK_EQ(call_op("gdp_recurrence",
                     { make_t(q.data() + 2 * H * dk, RAD_F32, { 4, H * dk }),
                       make_t(k.data() + 2 * H * nh * dk, RAD_F32, { 4, H * nh * dk }),
                       make_t(v.data() + 2 * H * nh * dv, RAD_F32, { 4, H * nh * dv }),
                       make_t(adec.data() + 2 * H, RAD_F32, { 4, H }),
                       make_t(b.data() + 2 * H * nh, RAD_F32, { 4, H * nh }),
                       make_t(A_log.data(), RAD_F32, { H }),
                       make_t(dt_bias.data(), RAD_F32, { H }),
                       make_t(S_spec.data(), RAD_F32, { 6, H, dv, dk }),
                       make_t(cu_v1.data(), RAD_I32, { 2 }),
                       make_t(sl2d.data(), RAD_I32, { 1, 4 }),
                       make_t(pos_v1.data(), RAD_I32, { 4 }),
                       make_t(o_v1.data(), RAD_F32, { 4, H * dv }),
                       make_t(acc1.data(), RAD_I32, { 1 }) },
                     { RAD_INT("M", 4), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                       RAD_INT("v_dim", dv), RAD_INT("num_householder", nh), RAD_INT("seqs", 1),
                       RAD_INT("has_lower_bound", 1), RAD_F64("lower_bound", -20.0),
                       RAD_STR("dtype", "f32") }),
             RAD_OK);

    /* 3) Rollback: only 2 accepted (tokens 2, 3), verify tokens 6, 7 with accepted = 2 */
    std::vector<float> o_v2((size_t)(2 * H * dv), 0.0f);
    std::vector<int32_t> cu_v2 = { 0, 2 }, pos_v2 = { 4, 5 }, acc2 = { 2 };
    CHECK_EQ(call_op("gdp_recurrence",
                     { make_t(q.data() + 6 * H * dk, RAD_F32, { 2, H * dk }),
                       make_t(k.data() + 6 * H * nh * dk, RAD_F32, { 2, H * nh * dk }),
                       make_t(v.data() + 6 * H * nh * dv, RAD_F32, { 2, H * nh * dv }),
                       make_t(adec.data() + 6 * H, RAD_F32, { 2, H }),
                       make_t(b.data() + 6 * H * nh, RAD_F32, { 2, H * nh }),
                       make_t(A_log.data(), RAD_F32, { H }),
                       make_t(dt_bias.data(), RAD_F32, { H }),
                       make_t(S_spec.data(), RAD_F32, { 6, H, dv, dk }),
                       make_t(cu_v2.data(), RAD_I32, { 2 }),
                       make_t(sl2d.data(), RAD_I32, { 1, 4 }),
                       make_t(pos_v2.data(), RAD_I32, { 2 }),
                       make_t(o_v2.data(), RAD_F32, { 2, H * dv }),
                       make_t(acc2.data(), RAD_I32, { 1 }) },
                     { RAD_INT("M", 2), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                       RAD_INT("v_dim", dv), RAD_INT("num_householder", nh), RAD_INT("seqs", 1),
                       RAD_INT("has_lower_bound", 1), RAD_F64("lower_bound", -20.0),
                       RAD_STR("dtype", "f32") }),
             RAD_OK);

    /* Compare all 6 committed outputs and final state (slot 2 of S_spec vs slot 1 of S_gold)! */
    for (int64_t i = 0; i < 2 * H * dv; ++i) {
        CHECK_NEAR(o_p[(size_t)i], o_gold[(size_t)i], 1e-6f);
        CHECK_NEAR(o_v1[(size_t)i], o_gold[(size_t)(2 * H * dv + i)], 1e-6f);
        CHECK_NEAR(o_v2[(size_t)i], o_gold[(size_t)(4 * H * dv + i)], 1e-6f);
    }
    const int64_t S_elems = H * dv * dk;
    for (int64_t i = 0; i < S_elems; ++i)
        CHECK_NEAR(S_spec[(size_t)(2 * S_elems + i)], S_gold[(size_t)(1 * S_elems + i)], 1e-6f);
}

/* ==================================================================== 2. Wide residual ops */

TEST(nemochonk_ref_wide_residual_exact_math) {
    const int64_t M = 3, n = 8, S = 3;
    std::vector<uint16_t> x_bf16((size_t)(M * n)), u_bf16((size_t)(M * n)), y_bf16((size_t)(M * n));
    std::vector<float> r_f32((size_t)(M * S * n), 0.0f);
    for (int64_t i = 0; i < M * n; ++i) {
        x_bf16[(size_t)i] = f32_bf16(0.25f * (float)((i % 7) - 3));
        u_bf16[(size_t)i] = f32_bf16(0.15f * (float)((i % 5) - 2));
    }

    CHECK_EQ(call_op("wide_res_init",
                     { make_t(x_bf16.data(), RAD_BF16, { M, n }),
                       make_t(r_f32.data(), RAD_F32, { M, S * n }) },
                     { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S), RAD_STR("dtype", "bf16") }),
             RAD_OK);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t s = 0; s < S; ++s)
            for (int64_t d = 0; d < n; ++d)
                CHECK_NEAR(r_f32[(size_t)(m * S * n + s * n + d)],
                           bf16_f32(x_bf16[(size_t)(m * n + d)]), 1e-6f);

    std::vector<float> wl = { -0.5f, 0.2f, 1.1f };
    std::vector<float> ret = { 0.3f, -1.2f, 2.0f };
    const float max_forget = 0.1f;
    std::vector<float> expected_r = r_f32;
    for (int64_t s = 0; s < S; ++s) {
        const float w = 2.0f / (1.0f + std::exp(-wl[(size_t)s]));
        const float rho = 1.0f - max_forget / (1.0f + std::exp(ret[(size_t)s]));
        for (int64_t m = 0; m < M; ++m)
            for (int64_t d = 0; d < n; ++d) {
                size_t idx = (size_t)(m * S * n + s * n + d);
                expected_r[idx] = rho * expected_r[idx] + w * bf16_f32(u_bf16[(size_t)(m * n + d)]);
            }
    }
    CHECK_EQ(call_op("wide_res_write",
                     { make_t(r_f32.data(), RAD_F32, { M, S * n }),
                       make_t(u_bf16.data(), RAD_BF16, { M, n }),
                       make_t(wl.data(), RAD_F32, { S }),
                       make_t(ret.data(), RAD_F32, { S }) },
                     { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                       RAD_F64("max_forget", max_forget), RAD_STR("dtype", "bf16") }),
             RAD_OK);
    for (size_t i = 0; i < r_f32.size(); ++i) CHECK_NEAR(r_f32[i], expected_r[i], 1e-6f);

    std::vector<float> rl = { 0.4f, -0.7f, 1.3f };
    std::vector<float> nw((size_t)n);
    for (int64_t d = 0; d < n; ++d) nw[(size_t)d] = 0.8f + 0.05f * (float)d;
    const float eps = 1e-5f;
    CHECK_EQ(call_op("wide_res_read_rmsnorm",
                     { make_t(r_f32.data(), RAD_F32, { M, S * n }),
                       make_t(rl.data(), RAD_F32, { S }),
                       make_t(nw.data(), RAD_F32, { n }),
                       make_t(y_bf16.data(), RAD_BF16, { M, n }) },
                     { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                       RAD_F64("eps", eps), RAD_STR("dtype", "bf16") }),
             RAD_OK);
    for (int64_t m = 0; m < M; ++m) {
        std::vector<float> h((size_t)n, 0.0f);
        float ss = 0.0f;
        for (int64_t d = 0; d < n; ++d) {
            for (int64_t s = 0; s < S; ++s) {
                const float fs = 1.0f / (1.0f + std::exp(-rl[(size_t)s]));
                h[(size_t)d] += fs * r_f32[(size_t)(m * S * n + s * n + d)];
            }
            ss += h[(size_t)d] * h[(size_t)d];
        }
        const float inv = 1.0f / std::sqrt(ss / (float)n + eps);
        for (int64_t d = 0; d < n; ++d) {
            const float want = bf16_f32(f32_bf16(h[(size_t)d] * inv * nw[(size_t)d]));
            CHECK_NEAR(bf16_f32(y_bf16[(size_t)(m * n + d)]), want, 1e-5f);
        }
    }
}

/* ==================================================================== 3. Clamped ReLU^2 */

TEST(nemochonk_ref_clamped_relu2_exact_math) {
    const int64_t M = 2, n = 6;
    const float vals[12] = { -100.0f, -2.0f, 0.0f, 1.5f, 16.0f, 100.0f,
                             -0.1f, 0.5f, 4.0f, 8.0f, 32.0f, 500.0f };
    std::vector<float> x(vals, vals + 12), y(12, -1.0f);
    CHECK_EQ(call_op("clamped_relu2",
                     { make_t(x.data(), RAD_F32, { M, n }), make_t(y.data(), RAD_F32, { M, n }) },
                     { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("clamp_scale", 16.0),
                       RAD_STR("dtype", "f32") }),
             RAD_OK);
    for (int i = 0; i < 12; ++i) {
        const float cl = 16.0f * std::tanh(x[(size_t)i] / 16.0f);
        const float pos = cl > 0.0f ? cl : 0.0f;
        CHECK_NEAR(y[(size_t)i], pos * pos, 1e-5f);
    }
    CHECK_NEAR(y[0], 0.0f, 1e-6f);
    CHECK_NEAR(y[11], 256.0f, 1e-3f); /* saturates cleanly at C^2 = 256 for x=500 */
}

/* ==================================================================== 4. GDP conv + recurrence + gated RMSNorm */

TEST(nemochonk_ref_gdp_conv_and_recurrence_prefill_vs_decode_parity) {
    /* Verify multi-token prefill produces bit-identical outputs & final state as 1-token decode! */
    const int64_t T = 5, H = 2, dk = 8, dv = 4, nh = 3, W = 4;
    const int64_t Cq = H * dk;

    /* 4a. gdp_conv_step prefill vs step-by-step decode */
    std::vector<float> x((size_t)(T * Cq)), w((size_t)(Cq * W));
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((float)(i + 1) * 0.37f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos((float)(i + 2) * 0.21f) * 0.5f;

    std::vector<float> st_pre((size_t)(2 * Cq * (W - 1)), 99.0f); /* dirty state tests pos==0 reset */
    std::vector<float> st_dec = st_pre;
    std::vector<float> y_pre((size_t)(T * Cq), 0.0f), y_dec((size_t)(T * Cq), 0.0f);
    std::vector<int32_t> cu_pre = { 0, (int32_t)T }, slots = { 1 }, pos_pre = { 0, 1, 2, 3, 4 };

    CHECK_EQ(call_op("gdp_conv_step",
                     { make_t(x.data(), RAD_F32, { T, Cq }),
                       make_t(w.data(), RAD_F32, { Cq, W }),
                       make_t(st_pre.data(), RAD_F32, { 2, Cq, W - 1 }),
                       make_t(cu_pre.data(), RAD_I32, { 2 }),
                       make_t(slots.data(), RAD_I32, { 1 }),
                       make_t(pos_pre.data(), RAD_I32, { T }),
                       make_t(y_pre.data(), RAD_F32, { T, Cq }) },
                     { RAD_INT("M", T), RAD_INT("channels", Cq), RAD_INT("width", W),
                       RAD_INT("seqs", 1), RAD_STR("dtype", "f32") }),
             RAD_OK);

    for (int64_t t = 0; t < T; ++t) {
        std::vector<int32_t> cu1 = { 0, 1 }, pos1 = { (int32_t)t };
        CHECK_EQ(call_op("gdp_conv_step",
                         { make_t(x.data() + t * Cq, RAD_F32, { 1, Cq }),
                           make_t(w.data(), RAD_F32, { Cq, W }),
                           make_t(st_dec.data(), RAD_F32, { 2, Cq, W - 1 }),
                           make_t(cu1.data(), RAD_I32, { 2 }),
                           make_t(slots.data(), RAD_I32, { 1 }),
                           make_t(pos1.data(), RAD_I32, { 1 }),
                           make_t(y_dec.data() + t * Cq, RAD_F32, { 1, Cq }) },
                         { RAD_INT("M", 1), RAD_INT("channels", Cq), RAD_INT("width", W),
                           RAD_INT("seqs", 1), RAD_STR("dtype", "f32") }),
                 RAD_OK);
    }
    for (size_t i = 0; i < y_pre.size(); ++i) CHECK_NEAR(y_pre[i], y_dec[i], 1e-6f);
    for (size_t i = 0; i < st_pre.size(); ++i) CHECK_NEAR(st_pre[i], st_dec[i], 1e-6f);

    /* 4b. gdp_recurrence prefill vs step-by-step decode + Flash lower_bound check */
    std::vector<float> q((size_t)(T * H * dk)), k((size_t)(T * H * nh * dk)),
                       v((size_t)(T * H * nh * dv)), adec((size_t)(T * H)),
                       b((size_t)(T * H * nh)), A_log = { 1.5f, 3.0f }, dt_bias = { 0.5f, 4.0f };
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float)(i + 1) * 0.19f);
    for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos((float)(i + 3) * 0.23f);
    for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin((float)(i + 5) * 0.13f);
    for (size_t i = 0; i < adec.size(); ++i) adec[i] = 2.0f + 0.5f * (float)i;
    for (size_t i = 0; i < b.size(); ++i) b[i] = -0.5f + 0.3f * (float)(i % 5);

    std::vector<float> o_unclamped((size_t)(T * H * dv), 0.0f);
    std::vector<float> o_clamped((size_t)(T * H * dv), 0.0f);
    for (int has_lb : { 0, 1 }) {
        std::vector<float> S_pre((size_t)(2 * H * dv * dk), 7.0f);
        std::vector<float> S_dec = S_pre;
        std::vector<float> o_pre((size_t)(T * H * dv), 0.0f), o_dec((size_t)(T * H * dv), 0.0f);
        CHECK_EQ(call_op("gdp_recurrence",
                         { make_t(q.data(), RAD_F32, { T, H * dk }),
                           make_t(k.data(), RAD_F32, { T, H * nh * dk }),
                           make_t(v.data(), RAD_F32, { T, H * nh * dv }),
                           make_t(adec.data(), RAD_F32, { T, H }),
                           make_t(b.data(), RAD_F32, { T, H * nh }),
                           make_t(A_log.data(), RAD_F32, { H }),
                           make_t(dt_bias.data(), RAD_F32, { H }),
                           make_t(S_pre.data(), RAD_F32, { 2, H, dv, dk }),
                           make_t(cu_pre.data(), RAD_I32, { 2 }),
                           make_t(slots.data(), RAD_I32, { 1 }),
                           make_t(pos_pre.data(), RAD_I32, { T }),
                           make_t(o_pre.data(), RAD_F32, { T, H * dv }) },
                         { RAD_INT("M", T), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                           RAD_INT("v_dim", dv), RAD_INT("num_householder", nh), RAD_INT("seqs", 1),
                           RAD_INT("has_lower_bound", has_lb), RAD_F64("lower_bound", -1.0),
                           RAD_STR("dtype", "f32") }),
                 RAD_OK);

        for (int64_t t = 0; t < T; ++t) {
            std::vector<int32_t> cu1 = { 0, 1 }, pos1 = { (int32_t)t };
            CHECK_EQ(call_op("gdp_recurrence",
                             { make_t(q.data() + t * H * dk, RAD_F32, { 1, H * dk }),
                               make_t(k.data() + t * H * nh * dk, RAD_F32, { 1, H * nh * dk }),
                               make_t(v.data() + t * H * nh * dv, RAD_F32, { 1, H * nh * dv }),
                               make_t(adec.data() + t * H, RAD_F32, { 1, H }),
                               make_t(b.data() + t * H * nh, RAD_F32, { 1, H * nh }),
                               make_t(A_log.data(), RAD_F32, { H }),
                               make_t(dt_bias.data(), RAD_F32, { H }),
                               make_t(S_dec.data(), RAD_F32, { 2, H, dv, dk }),
                               make_t(cu1.data(), RAD_I32, { 2 }),
                               make_t(slots.data(), RAD_I32, { 1 }),
                               make_t(pos1.data(), RAD_I32, { 1 }),
                               make_t(o_dec.data() + t * H * dv, RAD_F32, { 1, H * dv }) },
                             { RAD_INT("M", 1), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                               RAD_INT("v_dim", dv), RAD_INT("num_householder", nh), RAD_INT("seqs", 1),
                               RAD_INT("has_lower_bound", has_lb), RAD_F64("lower_bound", -1.0),
                               RAD_STR("dtype", "f32") }),
                     RAD_OK);
        }
        for (size_t i = 0; i < o_pre.size(); ++i) CHECK_NEAR(o_pre[i], o_dec[i], 1e-6f);
        for (size_t i = 0; i < S_pre.size(); ++i) CHECK_NEAR(S_pre[i], S_dec[i], 1e-6f);
        if (has_lb) o_clamped = o_pre; else o_unclamped = o_pre;
    }
    /* Head 1 has A_log=3.0 (exp~20.1), dt_bias=4.0 -> g << -20, so lower_bound MUST change output! */
    float max_diff = 0.0f;
    for (size_t i = 0; i < o_clamped.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(o_clamped[i] - o_unclamped[i]));
    CHECK(max_diff > 1e-5f);

    /* 4c. gdp_rmsnorm_gated: verify Mamba2 norm_before_gate=false order */
    const int64_t M = 2, D = 4;
    std::vector<float> o_in(M * H * D), z_in(M * H * D), nw(H * D, 1.0f), y_out(M * H * D, 0.0f);
    for (size_t i = 0; i < o_in.size(); ++i) {
        o_in[i] = 1.0f + 0.5f * (float)(i % 4);
        z_in[i] = (i % 2 == 0) ? 2.0f : -1.0f;
    }
    CHECK_EQ(call_op("gdp_rmsnorm_gated",
                     { make_t(o_in.data(), RAD_F32, { M, H * D }),
                       make_t(z_in.data(), RAD_F32, { M, H * D }),
                       make_t(nw.data(), RAD_F32, { H * D }),
                       make_t(y_out.data(), RAD_F32, { M, H * D }) },
                     { RAD_INT("M", M), RAD_INT("n_heads", H), RAD_INT("head_dim", D),
                       RAD_F64("eps", 1e-5), RAD_STR("dtype", "f32") }),
             RAD_OK);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t h = 0; h < H; ++h) {
            float g[4], ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                size_t idx = (size_t)(m * H * D + h * D + d);
                g[d] = o_in[idx] * (z_in[idx] / (1.0f + std::exp(-z_in[idx])));
                ss += g[d] * g[d];
            }
            const float inv = 1.0f / std::sqrt(ss / (float)D + 1e-5f);
            for (int d = 0; d < D; ++d) {
                size_t idx = (size_t)(m * H * D + h * D + d);
                CHECK_NEAR(y_out[idx], g[d] * inv, 1e-5f);
            }
        }
    }
}

/* ==================================================================== 5. DSA + Sparse MQA */

TEST(nemochonk_ref_quant_fp8_pow2_and_dsa_sparse_mqa) {
    /* 5a. quant_fp8_pow2 exact upward pow2 scale + zero row */
    const int64_t n_idx = 16;
    std::vector<float> qx(3 * n_idx, 0.0f);
    qx[0] = 448.0f;            /* exact pow2: 448/448 = 1.0 -> sc = 1.0 */
    qx[n_idx + 1] = 449.0f;    /* > 448: 449/448 > 1.0 -> sc = 2.0 */
    /* row 2 is all zeros -> sc = 0.0 */
    std::vector<uint8_t> qq(3 * n_idx, 0xff);
    std::vector<float> qs(3, -1.0f);
    CHECK_EQ(call_op("quant_fp8_pow2",
                     { make_t(qx.data(), RAD_F32, { 3, n_idx }),
                       make_t(qq.data(), RAD_F8E4M3, { 3, n_idx }),
                       make_t(qs.data(), RAD_F32, { 3, 1 }) },
                     { RAD_INT("M", 3), RAD_INT("n", n_idx), RAD_STR("dtype", "f32") }),
             RAD_OK);
    CHECK_NEAR(qs[0], 1.0f, 1e-6f);
    CHECK_NEAR(qs[1], 2.0f, 1e-6f);
    CHECK_NEAR(qs[2], 0.0f, 1e-6f);
    CHECK_EQ(qq[0], rad_f32_to_fp8e4m3(448.0f));
    CHECK_EQ(qq[2 * n_idx], 0u);

    /* 5b. End-to-end DSA indexer (window=0) + sparse_mqa_attn on BF16 and FP8 KV caches */
    const int64_t M = 4, H_idx = 2, bs = 4, pages = 2, topk = 4;
    const int64_t H_q = 2, D = 8;
    std::vector<uint8_t> iq_q((size_t)(M * H_idx * n_idx)), ik_q((size_t)(M * n_idx));
    std::vector<float> iq_s((size_t)(M * H_idx), 1.0f), ik_s((size_t)M, 1.0f),
                       igate((size_t)(M * H_idx), 1.0f);
    for (size_t i = 0; i < iq_q.size(); ++i) iq_q[i] = rad_f32_to_fp8e4m3(0.5f * std::sin((float)(i + 1)));
    for (size_t i = 0; i < ik_q.size(); ++i) ik_q[i] = rad_f32_to_fp8e4m3(0.5f * std::cos((float)(i + 2)));

    std::vector<int32_t> sm = { 0, 1, 2, 3 };
    std::vector<uint8_t> idx_cache((size_t)(pages * 1 * bs * (n_idx + 4)), 0);
    CHECK_EQ(call_op("dsa_index_store",
                     { make_t(ik_q.data(), RAD_F8E4M3, { M, n_idx }),
                       make_t(ik_s.data(), RAD_F32, { M, 1 }),
                       make_t(sm.data(), RAD_I32, { M }),
                       make_t(idx_cache.data(), RAD_U8, { pages, 1, bs, n_idx + 4 }) },
                     { RAD_INT("M", M), RAD_INT("n", n_idx), RAD_INT("block_size", bs) }),
             RAD_OK);

    std::vector<int32_t> bt = { 0, 1 }, pos = { 0, 1, 2, 3 }, cu = { 0, (int32_t)M };
    std::vector<float> scores((size_t)(M * 8), 0.0f);
    CHECK_EQ(call_op("dsa_token_score",
                     { make_t(iq_q.data(), RAD_F8E4M3, { M * H_idx, n_idx }),
                       make_t(iq_s.data(), RAD_F32, { M * H_idx, 1 }),
                       make_t(igate.data(), RAD_F32, { M, H_idx }),
                       make_t(idx_cache.data(), RAD_U8, { pages, 1, bs, n_idx + 4 }),
                       make_t(bt.data(), RAD_I32, { 1, 2 }),
                       make_t(pos.data(), RAD_I32, { M }),
                       make_t(cu.data(), RAD_I32, { 2 }),
                       make_t(scores.data(), RAD_F32, { M, 8 }) },
                     { RAD_INT("M", M), RAD_INT("n", n_idx), RAD_INT("heads", H_idx),
                       RAD_INT("window", 0), RAD_INT("block_size", bs), RAD_INT("seqs", 1) }),
             RAD_OK);

    /* Causal masking check: token 0 only attends to [0], scores[0, 1..] == -INF */
    CHECK(std::isfinite(scores[0]));
    CHECK(std::isinf(scores[1]) && scores[1] < 0.0f);

    std::vector<int32_t> sel_slots((size_t)(M * topk), -1), sel_len((size_t)M, 0);
    CHECK_EQ(call_op("dsa_token_select",
                     { make_t(scores.data(), RAD_F32, { M, 8 }),
                       make_t(bt.data(), RAD_I32, { 1, 2 }),
                       make_t(pos.data(), RAD_I32, { M }),
                       make_t(cu.data(), RAD_I32, { 2 }),
                       make_t(sel_slots.data(), RAD_I32, { M, topk }),
                       make_t(sel_len.data(), RAD_I32, { M }) },
                     { RAD_INT("M", M), RAD_INT("topk", topk), RAD_INT("window", 0),
                       RAD_INT("block_size", bs), RAD_INT("seqs", 1) }),
             RAD_OK);
    CHECK_EQ(sel_len[0], 1);
    CHECK_EQ(sel_len[3], 4);

    /* Compare sparse_mqa_attn against explicit dense causal softmax for both BF16 & FP8 KV */
    std::vector<uint16_t> q_mqa((size_t)(M * H_q * D)), k_mqa((size_t)(M * D)), v_mqa((size_t)(M * D));
    for (size_t i = 0; i < q_mqa.size(); ++i) q_mqa[i] = f32_bf16(0.4f * std::sin((float)(i + 1)));
    for (size_t i = 0; i < k_mqa.size(); ++i) k_mqa[i] = f32_bf16(0.4f * std::cos((float)(i + 2)));
    for (size_t i = 0; i < v_mqa.size(); ++i) v_mqa[i] = f32_bf16(0.3f * std::sin((float)(i + 7)));

    const float scale = 1.0f / std::sqrt((float)D);
    for (bool fp8_kv : { false, true }) {
        std::vector<uint16_t> kv_bf16((size_t)(pages * 1 * bs * 2 * D), 0);
        std::vector<uint8_t>  kv_fp8((size_t)(pages * 1 * bs * 2 * D), 0);
        RadTensor kv_t = fp8_kv
            ? make_t(kv_fp8.data(), RAD_F8E4M3, { pages, 1, bs, 2 * D })
            : make_t(kv_bf16.data(), RAD_BF16, { pages, 1, bs, 2 * D });

        CHECK_EQ(call_op("kv_store",
                         { make_t(k_mqa.data(), RAD_BF16, { M, D }),
                           make_t(v_mqa.data(), RAD_BF16, { M, D }),
                           make_t(sm.data(), RAD_I32, { M }),
                           kv_t },
                         { RAD_INT("M", M), RAD_INT("head_dim", D), RAD_INT("n_head_kv", 1),
                           RAD_INT("block_size", bs),
                           RAD_STR("kv_dtype", fp8_kv ? "fp8_e4m3" : "bf16") }),
                 RAD_OK);

        std::vector<uint16_t> o_mqa((size_t)(M * H_q * D), 0);
        CHECK_EQ(call_op("sparse_mqa_attn",
                         { make_t(q_mqa.data(), RAD_BF16, { M, H_q * D }),
                           kv_t,
                           make_t(sel_slots.data(), RAD_I32, { M, topk }),
                           make_t(sel_len.data(), RAD_I32, { M }),
                           make_t(o_mqa.data(), RAD_BF16, { M, H_q * D }) },
                         { RAD_INT("M", M), RAD_INT("n_head", H_q), RAD_INT("head_dim", D),
                           RAD_INT("max_sel", topk), RAD_INT("block_size", bs),
                           RAD_F64("scale", scale), RAD_STR("dtype", "bf16"),
                           RAD_STR("kv_dtype", fp8_kv ? "fp8_e4m3" : "bf16") }),
                 RAD_OK);

        for (int64_t m = 0; m < M; ++m) {
            for (int64_t h = 0; h < H_q; ++h) {
                float sc[4], mx = -INFINITY;
                for (int64_t s = 0; s <= m; ++s) {
                    float dot = 0.0f;
                    for (int64_t d = 0; d < D; ++d) {
                        const float qv = bf16_f32(q_mqa[(size_t)(m * H_q * D + h * D + d)]);
                        const float kvv = fp8_kv
                            ? rad_fp8e4m3_to_f32(kv_fp8[(size_t)(s * 2 * D + d)])
                            : bf16_f32(kv_bf16[(size_t)(s * 2 * D + d)]);
                        dot += qv * kvv;
                    }
                    sc[s] = dot * scale;
                    mx = std::max(mx, sc[s]);
                }
                float den = 0.0f, p[4];
                for (int64_t s = 0; s <= m; ++s) { p[s] = std::exp(sc[s] - mx); den += p[s]; }
                for (int64_t d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int64_t s = 0; s <= m; ++s) {
                        const float vv = fp8_kv
                            ? rad_fp8e4m3_to_f32(kv_fp8[(size_t)(s * 2 * D + D + d)])
                            : bf16_f32(kv_bf16[(size_t)(s * 2 * D + D + d)]);
                        acc += (p[s] / den) * vv;
                    }
                    CHECK_NEAR(bf16_f32(o_mqa[(size_t)(m * H_q * D + h * D + d)]), acc, 2e-2f);
                }
            }
        }
    }
}

/* ==================================================================== 6. Router bias_space */

TEST(nemochonk_ref_router_sigmoid_bias_space_score_vs_logit) {
    /* Construct logits + bias where score-space (Nano) selects expert 0,
     * while logit-space (Flash) selects expert 1!
     *   e=0: logit=0.0  (sig=0.50), bias=0.6  -> score+b=1.10, logit+b=0.60
     *   e=1: logit=2.0  (sig=0.88), bias=-0.5 -> score+b=0.38, logit+b=1.50
     *   e=2: logit=-2.0 (sig=0.12), bias=0.0  -> score+b=0.12, logit+b=-2.00
     *   e=3: logit=-3.0 (sig=0.05), bias=0.0  -> score+b=0.05, logit+b=-3.00 */
    std::vector<float> logits = { 0.0f, 2.0f, -2.0f, -3.0f };
    std::vector<float> bias   = { 0.6f, -0.5f, 0.0f, 0.0f };
    std::vector<int32_t> ids_score(1, -1), ids_logit(1, -1);
    std::vector<float> w_score(1, 0.0f), w_logit(1, 0.0f);

    CHECK_EQ(call_op("router_sigmoid_topk",
                     { make_t(logits.data(), RAD_F32, { 1, 4 }),
                       make_t(bias.data(), RAD_F32, { 4 }),
                       make_t(ids_score.data(), RAD_I32, { 1, 1 }),
                       make_t(w_score.data(), RAD_F32, { 1, 1 }) },
                     { RAD_INT("M", 1), RAD_INT("n_expert", 4), RAD_INT("top_k", 1),
                       RAD_INT("norm", 1), RAD_F64("route_scale", 3.16),
                       RAD_STR("dtype", "f32"), RAD_INT("bias_space", 0) }),
             RAD_OK);

    CHECK_EQ(call_op("router_sigmoid_topk",
                     { make_t(logits.data(), RAD_F32, { 1, 4 }),
                       make_t(bias.data(), RAD_F32, { 4 }),
                       make_t(ids_logit.data(), RAD_I32, { 1, 1 }),
                       make_t(w_logit.data(), RAD_F32, { 1, 1 }) },
                     { RAD_INT("M", 1), RAD_INT("n_expert", 4), RAD_INT("top_k", 1),
                       RAD_INT("norm", 1), RAD_F64("route_scale", 3.16),
                       RAD_STR("dtype", "f32"), RAD_INT("bias_space", 1) }),
             RAD_OK);

    CHECK_EQ(ids_score[0], 0);
    CHECK_EQ(ids_logit[0], 1);
    /* With top_k=1 and norm=1, normalized weight is route_scale = 3.16 in both cases */
    CHECK_NEAR(w_score[0], 3.16f, 1e-4f);
    CHECK_NEAR(w_logit[0], 3.16f, 1e-4f);
}

/* ==================================================================== 7. MXFP4 dequant / MoE GEMM */

TEST(nemochonk_ref_mxfp4_dequant_moe_gemm_parity) {
    /* Verify OCP MXFP4 (E2M1 nibbles + UE8M0 block scale per 32) through moe_gemm_q (parts=1)
     * against direct E2M1 + 2^(e-127) FP32 matrix multiplication! */
    static const float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const int64_t M = 2, K = 128, N = 16, E = 2, top_k = 1;
    std::vector<uint8_t> aq((size_t)(M * K));
    std::vector<float> as((size_t)(M * 1));
    for (int64_t m = 0; m < M; ++m) {
        as[(size_t)m] = 0.25f * (float)(m + 1);
        for (int64_t k = 0; k < K; ++k)
            aq[(size_t)(m * K + k)] = rad_f32_to_fp8e4m3(0.5f * (float)(((m * 7 + k) % 9) - 4));
    }

    /* 2 experts: even e=0, odd e=1 */
    std::vector<uint8_t> w_e((size_t)(N * (K / 2))), s_e((size_t)(N * (K / 32)));
    std::vector<uint8_t> w_o((size_t)(N * (K / 2))), s_o((size_t)(N * (K / 32)));
    for (size_t i = 0; i < w_e.size(); ++i) {
        w_e[i] = (uint8_t)(((i * 3 + 1) & 0xfu) | ((((i * 5 + 2) & 0xfu)) << 4));
        w_o[i] = (uint8_t)(((i * 7 + 3) & 0xfu) | ((((i * 2 + 5) & 0xfu)) << 4));
    }
    for (size_t i = 0; i < s_e.size(); ++i) {
        s_e[i] = (uint8_t)(125 + (i % 5)); /* 2^-2 .. 2^+2 */
        s_o[i] = (uint8_t)(124 + (i % 6));
    }

    const void* wtab_e[1] = { w_e.data() };
    const void* stab_e[1] = { s_e.data() };
    const void* wtab_o[1] = { w_o.data() };
    const void* stab_o[1] = { s_o.data() };

    auto make_wtab = [&](const void** tab, uint32_t dt, int64_t rows, int64_t cols) {
        RadTensor t{};
        t.data = (void*)tab;
        t.dtype = dt;
        t.rank = 3;
        t.shape[0] = 1; t.shape[1] = rows; t.shape[2] = cols;
        t.stride[0] = 0; t.stride[1] = cols; t.stride[2] = 1;
        return t;
    };

    /* Token 0 -> expert 0, Token 1 -> expert 1 */
    std::vector<int32_t> sorted = { 0, 1 };
    std::vector<int32_t> offset = { 0, 1, 2 };
    std::vector<uint16_t> y((size_t)(M * N), 0);

    CHECK_EQ(call_op("moe_gemm_q",
                     { make_t(aq.data(), RAD_F8E4M3, { M, K }),
                       make_t(as.data(), RAD_F32, { M, 1 }),
                       make_wtab(wtab_e, RAD_FP4E2M1, N, K),
                       make_wtab(stab_e, RAD_E8M0, N, K / 32),
                       make_t(sorted.data(), RAD_I32, { M }),
                       make_t(offset.data(), RAD_I32, { E + 1 }),
                       make_wtab(wtab_o, RAD_FP4E2M1, N, K),
                       make_wtab(stab_o, RAD_E8M0, N, K / 32),
                       make_t(y.data(), RAD_BF16, { M, N }) },
                     { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                       RAD_INT("n_expert", E), RAD_INT("top_k", top_k),
                       RAD_INT("group", 128), RAD_STR("a_order", "token"),
                       RAD_INT("parts", 1), RAD_STR("dtype", "mxfp4a8") }),
             RAD_OK);

    for (int64_t m = 0; m < M; ++m) {
        const auto& ww = (m == 0) ? w_e : w_o;
        const auto& ss = (m == 0) ? s_e : s_o;
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t byte = ww[(size_t)(n * (K / 2) + (k >> 1))];
                const uint8_t nib  = (k & 1) ? (byte >> 4) : (byte & 0xfu);
                const float w_sc   = std::ldexp(1.0f, (int)ss[(size_t)(n * (K / 32) + (k >> 5))] - 127);
                const float wv     = kE2M1[nib] * w_sc;
                const float av     = rad_fp8e4m3_to_f32(aq[(size_t)(m * K + k)]) * as[(size_t)m];
                acc += av * wv;
            }
            const float want = bf16_f32(f32_bf16(acc));
            CHECK_NEAR(bf16_f32(y[(size_t)(m * N + n)]), want, std::max(1e-2f, std::fabs(want) * 1e-2f));
        }
    }
}

RAD_TEST_MAIN()
