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

struct KernelLib {
    const char* soname = nullptr;
    void* handle = nullptr;
    int (*count_fn)(void) = nullptr;
    const RadKernelInfo* (*at_fn)(int) = nullptr;

    explicit KernelLib(const char* so) : soname(so) {}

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
                if (!dir.empty()) paths.push_back(dir + "/kernels/" + soname);
                if (col == std::string::npos) break;
                pos = col + 1;
            }
        }
        paths.push_back(std::string("radiance_home/kernels/") + soname);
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

KernelLib g_ref("libref.so");
KernelLib g_avx("libavx.so");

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

int call_op_lib(KernelLib& lib, const char* op, std::initializer_list<RadTensor> ts,
                std::initializer_list<RadParam> ps) {
    RadLaunchFn fn = lib.find(op);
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

int call_op(const char* op, std::initializer_list<RadTensor> ts, std::initializer_list<RadParam> ps) {
    return call_op_lib(g_ref, op, ts, ps);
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
        add("residual.wide_residual.retention.max_forget", "0.1");
        add("gdp.n_v_heads", std::to_string(Hgdp));
        add("gdp.qk_head_dim", "128");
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
        add("moe.expert_latent_dim", std::to_string(Dlat));
        add("moe.routed_scale", "3.16");
        add("moe.router_bias_space", flash ? "logit" : "score");
        add("moe.experts_fake_quant", "mxfp4");
        add("squared_relu_tanh_clamp_scale", "16.0");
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
            CHECK_EQ(mdl->c.gdp_n_heads, flash ? 40 : 24);
            CHECK_EQ(mdl->c.gdp_k_dim, 128);
            CHECK_EQ(mdl->c.expert_latent_dim, flash ? 1536 : 768);
            CHECK_NEAR((float)mdl->c.max_forget, 0.1f, 1e-6f);
            CHECK_NEAR((float)mdl->c.clamp_scale, 16.0f, 1e-6f);

            /* Verify router bias_space, gdp_recurrence state_form & has_lower_bound,
             * and moe_z_out all_reduce numel width = expert_latent_dim. */
            int n_gdp = 0, n_dsa = 0, n_router = 0, n_mxfp4_moe = 0, n_lat_ar = 0;
            for (const auto& op : b.ops) {
                if (op.op == "gdp_recurrence") {
                    ++n_gdp;
                    int64_t has_lb = -1;
                    std::string sf;
                    for (const auto& p : op.p) {
                        if (p.key == "has_lower_bound") has_lb = p.ival;
                        if (p.key == "state_form") sf = p.sval;
                    }
                    CHECK_EQ(has_lb, flash ? 1 : 0);
                    CHECK_EQ(sf, std::string("per_candidate"));
                } else if (op.op == "sparse_mqa_attn") {
                    ++n_dsa;
                } else if (op.op == "router_sigmoid_topk") {
                    ++n_router;
                    int64_t bs = -1;
                    for (const auto& p : op.p)
                        if (p.key == "logit_bias") bs = p.ival;
                    CHECK_EQ(bs, flash ? 1 : 0);
                } else if (op.op == "moe_gemm_q") {
                    ++n_mxfp4_moe;
                } else if (op.op == "all_reduce" && !op.writes.empty() &&
                           op.writes[0] == mdl->moe_z_out) {
                    ++n_lat_ar;
                    int64_t lo = -1, hi = -1;
                    for (const auto& p : op.p)
                        if (p.key == "numel") { lo = p.ival; hi = p.ihi; }
                    CHECK_EQ(lo, mdl->c.expert_latent_dim);
                    CHECK_EQ(hi, ctx.max_tok * mdl->c.expert_latent_dim);
                }
            }
            CHECK_EQ(n_gdp, flash ? 40 : 32);
            CHECK_EQ(n_dsa, flash ? 12 : 8);
            CHECK_EQ(n_router, flash ? 36 : 28);
            CHECK_EQ(n_mxfp4_moe, (flash ? 36 : 28) * 2);
            CHECK_EQ(n_lat_ar, world > 1 ? (flash ? 36 : 28) : 0);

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

        int n_dsa = 0, n_router = 0, n_ple = 0, n_gdp_anchor = 0, n_lat_ar = 0;
        for (const auto& op : b.ops) {
            if (op.op == "sparse_mqa_attn") ++n_dsa;
            if (op.op == "router_sigmoid_topk") ++n_router;
            if (op.op == "ple_conv") ++n_ple;
            if (op.op == "gdp_recurrence") {
                std::string sf;
                for (const auto& p : op.p)
                    if (p.key == "state_form") sf = p.sval;
                CHECK_EQ(sf, std::string("anchor"));
                ++n_gdp_anchor;
            }
            if (op.op == "all_reduce" && !op.writes.empty() && op.writes[0] == mdl->moe_z_out) {
                int64_t lo = -1, hi = -1;
                for (const auto& p : op.p)
                    if (p.key == "numel") { lo = p.ival; hi = p.ihi; }
                CHECK_EQ(lo, mdl->c.expert_latent_dim);
                CHECK_EQ(hi, ctx.max_tok * mdl->c.expert_latent_dim);
                ++n_lat_ar;
            }
        }
        CHECK_EQ(n_dsa, (flash ? 12 : 8) + 1);
        CHECK_EQ(n_router, (flash ? 36 : 28) + 1);
        CHECK_EQ(n_ple, (flash ? 40 : 32) * 3);
        CHECK_EQ(n_gdp_anchor, flash ? 40 : 32);
        CHECK_EQ(n_lat_ar, (flash ? 36 : 28) + 1);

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
            CHECK_EQ(n_scatter, mdl->have_mtp ? 2 : 1);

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
                       RAD_STR("dtype", "f32"), RAD_INT("logit_bias", 0) }),
             RAD_OK);

    CHECK_EQ(call_op("router_sigmoid_topk",
                     { make_t(logits.data(), RAD_F32, { 1, 4 }),
                       make_t(bias.data(), RAD_F32, { 4 }),
                       make_t(ids_logit.data(), RAD_I32, { 1, 1 }),
                       make_t(w_logit.data(), RAD_F32, { 1, 1 }) },
                     { RAD_INT("M", 1), RAD_INT("n_expert", 4), RAD_INT("top_k", 1),
                       RAD_INT("norm", 1), RAD_F64("route_scale", 3.16),
                       RAD_STR("dtype", "f32"), RAD_INT("logit_bias", 1) }),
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

/* ==================================================================== 8. Review regression tests */

TEST(nemochonk_metadata_validation_rejects_invalid_values) {
    auto rebuild_kv = [](NcMeta& m) {
        m.kp.clear(); m.vp.clear();
        for (size_t i = 0; i < m.k.size(); ++i) {
            m.kp.push_back(m.k[i].c_str());
            m.vp.push_back(m.v[i].c_str());
        }
        m.meta.n_kv = (int)m.kp.size();
        m.meta.kv_key = m.kp.data();
        m.meta.kv_val = m.vp.data();
    };
    auto set_kv = [&](NcMeta& m, const char* key, const char* val) {
        for (size_t i = 0; i < m.k.size(); ++i) {
            if (m.k[i] == key) { m.v[i] = val; rebuild_kv(m); return; }
        }
        m.k.push_back(key);
        m.v.push_back(val);
        rebuild_kv(m);
    };

    /* 1. Invalid gdp.decay.lower_bound (NaN, Inf, trailing junk) */
    for (const char* bad_lb : { "nan", "inf", "-inf", "-20.0junk", "abc" }) {
        NcMeta m(true);
        set_kv(m, "gdp.decay.lower_bound", bad_lb);
        RadBuilder b{};
        RadBuildCtx ctx = nc_ctx(0, 1);
        CHECK_EQ(nemochonk::declare(&b, &m.meta, &ctx), RAD_E_INVAL);
        nemochonk::g_models[0].reset();
    }

    /* 2. Unknown moe.router_bias_space */
    {
        NcMeta m(false);
        set_kv(m, "moe.router_bias_space", "bogus_space");
        RadBuilder b{};
        RadBuildCtx ctx = nc_ctx(0, 1);
        CHECK_EQ(nemochonk::declare(&b, &m.meta, &ctx), RAD_E_INVAL);
        nemochonk::g_models[0].reset();
    }

    /* 3. Mismatched mtp.dsa.* geometry vs trunk dsa */
    for (const char* key : { "mtp.dsa.n_heads", "mtp.dsa.head_dim", "mtp.dsa.topk" }) {
        NcMeta m(false);
        set_kv(m, key, "999");
        RadBuilder b{};
        RadBuildCtx ctx = nc_ctx(0, 1);
        CHECK_EQ(nemochonk::declare(&b, &m.meta, &ctx), RAD_E_INVAL);
        nemochonk::g_models[0].reset();
    }
}

TEST(nemochonk_gdp_recurrence_engine_anchor_layout_rollback) {
    /* Verify state_form="anchor" with KVManager's exact width-6 row [A, A, A, B, B, B]
     * across 2 concurrent sequences, prefill -> verify -> partial rejection -> all rejected ->
     * all accepted, matching 1-token-at-a-time golden on BOTH libref and libavx. */
    const int64_t H = 2, dk = 64, dv = 32, nh = 3;
    const int64_t N_TOK = 14;
    auto make_seq_inputs = [&](int seed) {
        struct SeqIn {
            std::vector<float> q, k, v, adec, b;
        } in;
        in.q.resize((size_t)(N_TOK * H * dk));
        in.k.resize((size_t)(N_TOK * H * nh * dk));
        in.v.resize((size_t)(N_TOK * H * nh * dv));
        in.adec.resize((size_t)(N_TOK * H));
        in.b.resize((size_t)(N_TOK * H * nh));
        for (size_t i = 0; i < in.q.size(); ++i) in.q[i] = std::sin((float)(seed * 31 + i + 1) * 0.13f);
        for (size_t i = 0; i < in.k.size(); ++i) in.k[i] = std::cos((float)(seed * 17 + i + 2) * 0.21f);
        for (size_t i = 0; i < in.v.size(); ++i) in.v[i] = std::sin((float)(seed * 11 + i + 3) * 0.09f);
        for (size_t i = 0; i < in.adec.size(); ++i) in.adec[i] = 0.4f + 0.15f * (float)((seed + i) % 7);
        for (size_t i = 0; i < in.b.size(); ++i) in.b[i] = -0.2f + 0.3f * (float)((seed + i) % 5);
        return in;
    };
    const auto s0 = make_seq_inputs(1);
    const auto s1 = make_seq_inputs(2);
    std::vector<float> A_log = { 0.9f, 1.7f }, dt_bias = { 0.2f, 0.6f };

    /* Sequence 0 committed token indices:
     *   prefill [0,1], verify1 [2,3,4,5] -> accept 2 ([2,3]),
     *   verify2 [6,7,8,9] -> accept 1 ([6]), verify3 [10,11,12,13] -> accept 4 ([10..13]).
     * Sequence 1 committed token indices:
     *   prefill [0,1,2], verify1 [3,4,5,6] -> accept 3 ([3,4,5]),
     *   verify2 [7,8,9,10] -> accept 2 ([7,8]), verify3 [11,12,13] -> accept 3 ([11..13]). */
    const std::vector<int64_t> gold_s0 = { 0, 1, 2, 3, 6, 10, 11, 12, 13 };
    const std::vector<int64_t> gold_s1 = { 0, 1, 2, 3, 4, 5, 7, 8, 11, 12, 13 };
    auto run_golden = [&](const auto& in, const std::vector<int64_t>& idxs,
                          std::vector<float>& o_out, std::vector<float>& S_out) {
        S_out.assign((size_t)(2 * H * dv * dk), 0.0f);
        o_out.assign((size_t)(idxs.size() * H * dv), 0.0f);
        for (size_t step = 0; step < idxs.size(); ++step) {
            const int64_t idx = idxs[step];
            std::vector<int32_t> cu = { 0, 1 }, sl = { 0 }, pos = { (int32_t)step };
            CHECK_EQ(call_op("gdp_recurrence",
                             { make_t((void*)(in.q.data() + idx * H * dk), RAD_F32, { 1, H * dk }),
                               make_t((void*)(in.k.data() + idx * H * nh * dk), RAD_F32, { 1, H * nh * dk }),
                               make_t((void*)(in.v.data() + idx * H * nh * dv), RAD_F32, { 1, H * nh * dv }),
                               make_t((void*)(in.adec.data() + idx * H), RAD_F32, { 1, H }),
                               make_t((void*)(in.b.data() + idx * H * nh), RAD_F32, { 1, H * nh }),
                               make_t(A_log.data(), RAD_F32, { H }),
                               make_t(dt_bias.data(), RAD_F32, { H }),
                               make_t(S_out.data(), RAD_F32, { 2, H, dv, dk }),
                               make_t(cu.data(), RAD_I32, { 2 }),
                               make_t(sl.data(), RAD_I32, { 1 }),
                               make_t(pos.data(), RAD_I32, { 1 }),
                               make_t(o_out.data() + step * H * dv, RAD_F32, { 1, H * dv }) },
                             { RAD_INT("M", 1), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                               RAD_INT("v_dim", dv), RAD_INT("num_householder", nh), RAD_INT("seqs", 1),
                               RAD_INT("has_lower_bound", 1), RAD_F64("lower_bound", -20.0),
                               RAD_STR("dtype", "f32"), RAD_STR("state_form", "per_candidate") }),
                     RAD_OK);
        }
    };
    std::vector<float> o_gold0, S_gold0, o_gold1, S_gold1;
    run_golden(s0, gold_s0, o_gold0, S_gold0);
    run_golden(s1, gold_s1, o_gold1, S_gold1);

    for (KernelLib* lib : { &g_ref, &g_avx }) {
        if (!lib->load()) continue;
        /* KVManager layout for max_seqs=2, state_copies=2 -> n_states=4, span=2:
         *   seq 0 row: [0, 0, 0, 2, 2, 2]
         *   seq 1 row: [1, 1, 1, 3, 3, 3] */
        std::vector<float> S_anc((size_t)(4 * H * dv * dk), 0.0f);
        std::vector<int32_t> sl_eng = {
            0, 0, 0, 2, 2, 2,
            1, 1, 1, 3, 3, 3,
        };

        auto run_batch = [&](const std::vector<int64_t>& idx0, const std::vector<int32_t>& pos0,
                             const std::vector<int64_t>& idx1, const std::vector<int32_t>& pos1,
                             const std::vector<int32_t>* acc_vec,
                             std::vector<float>& o_out) {
            const int64_t M = (int64_t)(idx0.size() + idx1.size());
            std::vector<float> q((size_t)(M * H * dk)), k((size_t)(M * H * nh * dk)),
                               v((size_t)(M * H * nh * dv)), ad((size_t)(M * H)),
                               bv((size_t)(M * H * nh));
            std::vector<int32_t> pos;
            int64_t r = 0;
            auto pack = [&](const auto& src, const std::vector<int64_t>& idxs,
                            const std::vector<int32_t>& ps) {
                for (size_t i = 0; i < idxs.size(); ++i, ++r) {
                    const int64_t ix = idxs[i];
                    std::copy_n(src.q.data() + ix * H * dk, H * dk, q.data() + r * H * dk);
                    std::copy_n(src.k.data() + ix * H * nh * dk, H * nh * dk, k.data() + r * H * nh * dk);
                    std::copy_n(src.v.data() + ix * H * nh * dv, H * nh * dv, v.data() + r * H * nh * dv);
                    std::copy_n(src.adec.data() + ix * H, H, ad.data() + r * H);
                    std::copy_n(src.b.data() + ix * H * nh, H * nh, bv.data() + r * H * nh);
                    pos.push_back(ps[i]);
                }
            };
            pack(s0, idx0, pos0);
            pack(s1, idx1, pos1);
            std::vector<int32_t> cu = { 0, (int32_t)idx0.size(), (int32_t)M };
            o_out.assign((size_t)(M * H * dv), 0.0f);
            RadTensor acc_t{};
            if (acc_vec) acc_t = make_t((void*)acc_vec->data(), RAD_I32, { 2 });
            if (acc_vec) {
                CHECK_EQ(call_op_lib(*lib, "gdp_recurrence",
                                     { make_t(q.data(), RAD_F32, { M, H * dk }),
                                       make_t(k.data(), RAD_F32, { M, H * nh * dk }),
                                       make_t(v.data(), RAD_F32, { M, H * nh * dv }),
                                       make_t(ad.data(), RAD_F32, { M, H }),
                                       make_t(bv.data(), RAD_F32, { M, H * nh }),
                                       make_t(A_log.data(), RAD_F32, { H }),
                                       make_t(dt_bias.data(), RAD_F32, { H }),
                                       make_t(S_anc.data(), RAD_F32, { 4, H, dv, dk }),
                                       make_t(cu.data(), RAD_I32, { 3 }),
                                       make_t(sl_eng.data(), RAD_I32, { 2, 6 }),
                                       make_t(pos.data(), RAD_I32, { M }),
                                       make_t(o_out.data(), RAD_F32, { M, H * dv }),
                                       acc_t },
                                     { RAD_INT("M", M), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                                       RAD_INT("v_dim", dv), RAD_INT("num_householder", nh),
                                       RAD_INT("seqs", 2), RAD_INT("has_lower_bound", 1),
                                       RAD_F64("lower_bound", -20.0), RAD_STR("dtype", "f32"),
                                       RAD_STR("state_form", "anchor") }),
                         RAD_OK);
            } else {
                CHECK_EQ(call_op_lib(*lib, "gdp_recurrence",
                                     { make_t(q.data(), RAD_F32, { M, H * dk }),
                                       make_t(k.data(), RAD_F32, { M, H * nh * dk }),
                                       make_t(v.data(), RAD_F32, { M, H * nh * dv }),
                                       make_t(ad.data(), RAD_F32, { M, H }),
                                       make_t(bv.data(), RAD_F32, { M, H * nh }),
                                       make_t(A_log.data(), RAD_F32, { H }),
                                       make_t(dt_bias.data(), RAD_F32, { H }),
                                       make_t(S_anc.data(), RAD_F32, { 4, H, dv, dk }),
                                       make_t(cu.data(), RAD_I32, { 3 }),
                                       make_t(sl_eng.data(), RAD_I32, { 2, 6 }),
                                       make_t(pos.data(), RAD_I32, { M }),
                                       make_t(o_out.data(), RAD_F32, { M, H * dv }) },
                                     { RAD_INT("M", M), RAD_INT("n_heads", H), RAD_INT("k_dim", dk),
                                       RAD_INT("v_dim", dv), RAD_INT("num_householder", nh),
                                       RAD_INT("seqs", 2), RAD_INT("has_lower_bound", 1),
                                       RAD_F64("lower_bound", -20.0), RAD_STR("dtype", "f32"),
                                       RAD_STR("state_form", "anchor") }),
                         RAD_OK);
            }
        };

        std::vector<float> o_pf, o_v1, o_v2, o_v3, o_v4;
        /* Step 1: Prefill (no accepted operand -> commits A, clears B[0]=0). */
        run_batch({ 0, 1 }, { 0, 1 }, { 0, 1, 2 }, { 0, 1, 2 }, nullptr, o_pf);

        /* Step 2: Verify 1 after prefill (acc={1, 1}, B[0]==0 -> replays 0). */
        std::vector<int32_t> acc1 = { 1, 1 };
        run_batch({ 2, 3, 4, 5 }, { 2, 3, 4, 5 }, { 3, 4, 5, 6 }, { 3, 4, 5, 6 }, &acc1, o_v1);

        /* Step 3: Verify 2 after partial rejection (seq0 acc=2, seq1 acc=3). */
        std::vector<int32_t> acc2 = { 2, 3 };
        run_batch({ 6, 7, 8, 9 }, { 4, 5, 6, 7 }, { 7, 8, 9, 10 }, { 6, 7, 8, 9 }, &acc2, o_v2);

        /* Step 4: Verify 3 after seq0 rejects all drafts (acc=1) and seq1 accepts 2 (acc=2). */
        std::vector<int32_t> acc3 = { 1, 2 };
        run_batch({ 10, 11, 12, 13 }, { 5, 6, 7, 8 }, { 11, 12, 13 }, { 8, 9, 10 }, &acc3, o_v3);

        /* Step 5: Finalize all accepted tokens (seq0 acc=4, seq1 acc=3) so anchor slots hold
         * the exact final state matching S_gold0 and S_gold1. */
        std::vector<int32_t> acc4 = { 4, 3 };
        run_batch({ 0 }, { 9 }, { 0 }, { 11 }, &acc4, o_v4);

        const int64_t row_w = H * dv;
        for (int64_t i = 0; i < 2 * row_w; ++i)
            CHECK_NEAR(o_pf[(size_t)i], o_gold0[(size_t)i], 1e-5f);
        for (int64_t i = 0; i < 3 * row_w; ++i)
            CHECK_NEAR(o_pf[(size_t)(2 * row_w + i)], o_gold1[(size_t)i], 1e-5f);
        for (int64_t i = 0; i < 2 * row_w; ++i)
            CHECK_NEAR(o_v1[(size_t)i], o_gold0[(size_t)(2 * row_w + i)], 1e-5f);
        for (int64_t i = 0; i < 3 * row_w; ++i)
            CHECK_NEAR(o_v1[(size_t)(4 * row_w + i)], o_gold1[(size_t)(3 * row_w + i)], 1e-5f);
        for (int64_t i = 0; i < 1 * row_w; ++i)
            CHECK_NEAR(o_v2[(size_t)i], o_gold0[(size_t)(4 * row_w + i)], 1e-5f);
        for (int64_t i = 0; i < 2 * row_w; ++i)
            CHECK_NEAR(o_v2[(size_t)(4 * row_w + i)], o_gold1[(size_t)(6 * row_w + i)], 1e-5f);
        for (int64_t i = 0; i < 4 * row_w; ++i)
            CHECK_NEAR(o_v3[(size_t)i], o_gold0[(size_t)(5 * row_w + i)], 1e-5f);
        for (int64_t i = 0; i < 3 * row_w; ++i)
            CHECK_NEAR(o_v3[(size_t)(4 * row_w + i)], o_gold1[(size_t)(8 * row_w + i)], 1e-5f);

        const int64_t S_elems = H * dv * dk;
        for (int64_t i = 0; i < S_elems; ++i) {
            CHECK_NEAR(S_anc[(size_t)(0 * S_elems + i)], S_gold0[(size_t)i], 1e-5f);
            CHECK_NEAR(S_anc[(size_t)(1 * S_elems + i)], S_gold1[(size_t)i], 1e-5f);
        }
    }
}

TEST(nemochonk_quant_fp8_pow2_nan_and_inf_parity) {
    const int64_t M = 3, n = 4;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    /* Row 0: finite + NaN; Row 1: zeros + NaN; Row 2: finite + Inf */
    std::vector<float> x = {
        1.0f, qnan, -2.0f, 0.5f,
        0.0f, qnan,  0.0f, 0.0f,
        1.0f, pinf, -2.0f, 0.0f,
    };
    std::vector<uint8_t> q_ref((size_t)(M * n)), q_avx((size_t)(M * n));
    std::vector<float> s_ref((size_t)M), s_avx((size_t)M);

    CHECK_EQ(call_op_lib(g_ref, "quant_fp8_pow2",
                         { make_t(x.data(), RAD_F32, { M, n }),
                           make_t(q_ref.data(), RAD_F8E4M3, { M, n }),
                           make_t(s_ref.data(), RAD_F32, { M, 1 }) },
                         { RAD_INT("M", M), RAD_INT("n", n), RAD_STR("dtype", "f32") }),
             RAD_OK);

    /* NaN elements must always produce E4M3 NaN (0x7F); row 0 scale comes from finite max (2.0). */
    CHECK_NEAR(s_ref[0], std::ldexp(1.0f, -7), 1e-9f);
    CHECK_EQ(q_ref[1], (uint8_t)0x7fu);
    CHECK_EQ(s_ref[1], 0.0f);
    CHECK_EQ(q_ref[4], (uint8_t)0x00u);
    CHECK_EQ(q_ref[5], (uint8_t)0x7fu);
    CHECK(std::isinf(s_ref[2]));
    CHECK_EQ(q_ref[9], (uint8_t)0x7fu);

    if (g_avx.load()) {
        CHECK_EQ(call_op_lib(g_avx, "quant_fp8_pow2",
                             { make_t(x.data(), RAD_F32, { M, n }),
                               make_t(q_avx.data(), RAD_F8E4M3, { M, n }),
                               make_t(s_avx.data(), RAD_F32, { M, 1 }) },
                             { RAD_INT("M", M), RAD_INT("n", n), RAD_STR("dtype", "f32") }),
                 RAD_OK);
        for (size_t i = 0; i < q_ref.size(); ++i) CHECK_EQ(q_avx[i], q_ref[i]);
        for (int64_t r = 0; r < M; ++r) {
            if (std::isinf(s_ref[(size_t)r])) CHECK(std::isinf(s_avx[(size_t)r]));
            else CHECK_NEAR(s_avx[(size_t)r], s_ref[(size_t)r], 1e-9f);
        }
    }
}

TEST(nemochonk_router_logit_bias_boolean_across_backends) {
    /* Upstream v2.13.0 standardized router_sigmoid_topk on boolean `logit_bias` (!= 0). */
    std::vector<float> logits = { 0.0f, 1.0f, 2.0f, 3.0f };
    std::vector<float> bias   = { 0.0f, 0.0f, 0.0f, 0.0f };
    std::vector<int32_t> ids(1, -1);
    std::vector<float> w(1, 0.0f);
    for (KernelLib* lib : { &g_ref, &g_avx }) {
        if (!lib->load()) continue;
        for (int64_t val : { (int64_t)0, (int64_t)1, (int64_t)2 }) {
            CHECK_EQ(call_op_lib(*lib, "router_sigmoid_topk",
                                 { make_t(logits.data(), RAD_F32, { 1, 4 }),
                                   make_t(bias.data(), RAD_F32, { 4 }),
                                   make_t(ids.data(), RAD_I32, { 1, 1 }),
                                   make_t(w.data(), RAD_F32, { 1, 1 }) },
                                 { RAD_INT("M", 1), RAD_INT("n_expert", 4), RAD_INT("top_k", 1),
                                   RAD_INT("norm", 1), RAD_F64("route_scale", 3.16),
                                   RAD_STR("dtype", "f32"), RAD_INT("logit_bias", val) }),
                     RAD_OK);
        }
    }
}

TEST(nemochonk_sparse_mqa_noncontiguous_slots_stride1) {
    const int64_t M = 2, H = 2, D = 8, bs = 4, pages = 2, max_sel = 3;
    std::vector<float> q((size_t)(M * H * D)), kv((size_t)(pages * 1 * bs * 2 * D));
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float)(i + 1) * 0.23f);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = std::cos((float)(i + 3) * 0.17f);

    /* Contiguous slots: row 0 = {0, 3, 5}, row 1 = {1, 4, 6} */
    std::vector<int32_t> slots_contig = { 0, 3, 5, 1, 4, 6 };
    /* Strided slots with stride[1] = 2 and sentinel -999 in between */
    std::vector<int32_t> slots_strided = {
        0, -999, 3, -999, 5, -999, -999,
        1, -999, 4, -999, 6, -999, -999,
    };
    RadTensor sl_st{};
    sl_st.data = slots_strided.data();
    sl_st.dtype = RAD_I32;
    sl_st.rank = 2;
    sl_st.shape[0] = M; sl_st.shape[1] = max_sel;
    sl_st.stride[0] = 7; sl_st.stride[1] = 2;

    std::vector<int32_t> len = { 3, 3 };
    std::vector<float> o_contig((size_t)(M * H * D), 0.0f);
    CHECK_EQ(call_op("sparse_mqa_attn",
                     { make_t(q.data(), RAD_F32, { M, H * D }),
                       make_t(kv.data(), RAD_F32, { pages, 1, bs, 2 * D }),
                       make_t(slots_contig.data(), RAD_I32, { M, max_sel }),
                       make_t(len.data(), RAD_I32, { M }),
                       make_t(o_contig.data(), RAD_F32, { M, H * D }) },
                     { RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_dim", D),
                       RAD_INT("max_sel", max_sel), RAD_INT("block_size", bs),
                       RAD_F64("scale", 1.0 / std::sqrt((double)D)),
                       RAD_STR("dtype", "f32"), RAD_STR("kv_dtype", "f32") }),
             RAD_OK);

    for (KernelLib* lib : { &g_ref, &g_avx }) {
        if (!lib->load()) continue;
        std::vector<float> o_st((size_t)(M * H * D), 0.0f);
        CHECK_EQ(call_op_lib(*lib, "sparse_mqa_attn",
                             { make_t(q.data(), RAD_F32, { M, H * D }),
                               make_t(kv.data(), RAD_F32, { pages, 1, bs, 2 * D }),
                               sl_st,
                               make_t(len.data(), RAD_I32, { M }),
                               make_t(o_st.data(), RAD_F32, { M, H * D }) },
                             { RAD_INT("M", M), RAD_INT("n_head", H), RAD_INT("head_dim", D),
                               RAD_INT("max_sel", max_sel), RAD_INT("block_size", bs),
                               RAD_F64("scale", 1.0 / std::sqrt((double)D)),
                               RAD_STR("dtype", "f32"), RAD_STR("kv_dtype", "f32") }),
                 RAD_OK);
        for (size_t i = 0; i < o_contig.size(); ++i)
            CHECK_NEAR(o_st[i], o_contig[i], 1e-5f);
    }
}

TEST(nemochonk_pixtral_vision_forward_parity_and_step_dispatch) {
    /* 1. End-to-end numerical parity of PixtralVision ops on libref:
     *    1-layer tiny ViT (4x4 patches = 16 patches -> 2x2 merge -> 4 tokens),
     *    width=16, heads=2, hd=8, ff=16, embd=12, theta=10000.0, verifying that
     *    Mistral interleaved wq/wk permutation + pixtral_rope + attn_dense +
     *    pixtral_merge + merger + gelu_tanh adapter matches direct closed-form FP32! */
    const int64_t GH = 4, GW = 4, P = GH * GW, merge = 2, R = P / (merge * merge);
    const int64_t W = 16, H = 2, HD = 8, FF = 16, D = 12, PD = 12;
    const float theta = 10000.0f, eps = 1e-5f;

    auto mk_f32 = [](size_t n, int seed, float sc = 0.25f) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = sc * std::sin((float)(seed * 19 + i + 1) * 0.31f);
        return v;
    };
    auto to_bf16 = [](const std::vector<float>& a) {
        std::vector<uint16_t> b(a.size());
        for (size_t i = 0; i < a.size(); ++i) b[i] = f32_bf16(a[i]);
        return b;
    };

    const auto pixels_f = mk_f32((size_t)(P * PD), 1, 0.5f);
    const auto w_patch_f = mk_f32((size_t)(W * PD), 2, 0.2f);
    const auto w_pre_f   = mk_f32((size_t)W, 3, 0.5f);
    const auto w_n1_f    = mk_f32((size_t)W, 4, 0.5f);
    const auto w_wq_inter_f = mk_f32((size_t)(W * W), 5, 0.2f);
    const auto w_wk_inter_f = mk_f32((size_t)(W * W), 6, 0.2f);
    const auto w_wv_f    = mk_f32((size_t)(W * W), 7, 0.2f);
    const auto w_wo_f    = mk_f32((size_t)(W * W), 8, 0.2f);
    const auto w_n2_f    = mk_f32((size_t)W, 9, 0.5f);
    const auto w_gu_f    = mk_f32((size_t)(2 * FF * W), 10, 0.2f);
    const auto w_down_f  = mk_f32((size_t)(W * FF), 11, 0.2f);
    const auto w_post_f  = mk_f32((size_t)W, 12, 0.5f);
    const auto w_mrg_f   = mk_f32((size_t)(W * 4 * W), 13, 0.15f);
    const auto w_l1_f    = mk_f32((size_t)(D * W), 14, 0.2f);
    const auto w_l2_f    = mk_f32((size_t)(D * D), 15, 0.2f);

    /* Apply the exact same Mistral complex-interleaved -> half-split row permutation
     * that PixtralVision::declare emits via RAD_MAP_ROWS for wq and wk. */
    std::vector<float> w_qkv_perm((size_t)(3 * W * W));
    for (int64_t r = 0; r < W; ++r) {
        const int64_t head = r / HD, d = r % HD;
        const int64_t src_r = head * HD + (d < HD / 2 ? 2 * d : 2 * (d - HD / 2) + 1);
        std::copy_n(w_wq_inter_f.data() + src_r * W, W, w_qkv_perm.data() + r * W);
        std::copy_n(w_wk_inter_f.data() + src_r * W, W, w_qkv_perm.data() + (W + r) * W);
        std::copy_n(w_wv_f.data() + r * W, W, w_qkv_perm.data() + (2 * W + r) * W);
    }

    /* Coordinates [4, P] = (row, col, seg_h, seg_w) */
    std::vector<int32_t> coord((size_t)(4 * P));
    for (int64_t r = 0; r < GH; ++r)
        for (int64_t c = 0; c < GW; ++c) {
            const int64_t idx = r * GW + c;
            coord[(size_t)(0 * P + idx)] = (int32_t)r;
            coord[(size_t)(1 * P + idx)] = (int32_t)c;
            coord[(size_t)(2 * P + idx)] = (int32_t)GH;
            coord[(size_t)(3 * P + idx)] = (int32_t)GW;
        }
    std::vector<int32_t> cu = { 0, (int32_t)P };

    /* Run libref ops mirroring PixtralVision::step() */
    auto pixels = to_bf16(pixels_f);
    auto wp = to_bf16(w_patch_f), wpre = to_bf16(w_pre_f), wn1 = to_bf16(w_n1_f);
    auto wqkv = to_bf16(w_qkv_perm), wwo = to_bf16(w_wo_f), wn2 = to_bf16(w_n2_f);
    auto wgu = to_bf16(w_gu_f), wdn = to_bf16(w_down_f), wpost = to_bf16(w_post_f);
    auto wmrg = to_bf16(w_mrg_f), wl1 = to_bf16(w_l1_f), wl2 = to_bf16(w_l2_f);

    std::vector<uint16_t> x(P * W), h(P * W), qkv(P * 3 * W), att(P * W), o(P * W);
    std::vector<uint16_t> gu(P * 2 * FF), ffn(P * FF), packed(R * 4 * W), merged(R * W);
    std::vector<uint16_t> proj(R * D), out(R * D);

    CHECK_EQ(call_op("gemm_nt", { make_t(pixels.data(), RAD_BF16, { P, PD }),
                                  make_t(wp.data(), RAD_BF16, { W, PD }),
                                  make_t(x.data(), RAD_BF16, { P, W }) },
                     { RAD_INT("M", P), RAD_INT("N", W), RAD_INT("K", PD), RAD_STR("dtype", "bf16") }), RAD_OK);
    auto run_norm = [&](std::vector<uint16_t>& src, std::vector<uint16_t>& w, std::vector<uint16_t>& dst) {
        CHECK_EQ(call_op("rmsnorm_p", { make_t(src.data(), RAD_BF16, { P, W }),
                                        make_t(dst.data(), RAD_BF16, { P, W }) },
                         { RAD_INT("M", P), RAD_INT("n", W), RAD_F64("eps", eps), RAD_STR("dtype", "bf16") }), RAD_OK);
        CHECK_EQ(call_op("mul_weight", { make_t(dst.data(), RAD_BF16, { P, W }),
                                         make_t(w.data(), RAD_BF16, { W }),
                                         make_t(dst.data(), RAD_BF16, { P, W }) },
                         { RAD_INT("M", P), RAD_INT("n", W), RAD_STR("dtype", "bf16") }), RAD_OK);
    };
    run_norm(x, wpre, x);
    run_norm(x, wn1, h);
    CHECK_EQ(call_op("gemm_nt", { make_t(h.data(), RAD_BF16, { P, W }),
                                  make_t(wqkv.data(), RAD_BF16, { 3 * W, W }),
                                  make_t(qkv.data(), RAD_BF16, { P, 3 * W }) },
                     { RAD_INT("M", P), RAD_INT("N", 3 * W), RAD_INT("K", W), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("pixtral_rope", { make_t(qkv.data(), RAD_BF16, { P, 3 * W }),
                                       make_t(coord.data(), RAD_I32, { 2, P }) },
                     { RAD_INT("M", P), RAD_INT("head_dim", HD), RAD_INT("n_head", H),
                       RAD_F64("theta", theta), RAD_STR("dtype", "bf16") }), RAD_OK);
    RadTensor q_v = make_t(qkv.data(), RAD_BF16, { P, W }); q_v.stride[0] = 3 * W;
    RadTensor k_v = make_t(qkv.data() + W, RAD_BF16, { P, W }); k_v.stride[0] = 3 * W;
    RadTensor v_v = make_t(qkv.data() + 2 * W, RAD_BF16, { P, W }); v_v.stride[0] = 3 * W;
    CHECK_EQ(call_op("attn_dense", { q_v, k_v, v_v, make_t(cu.data(), RAD_I32, { 2 }),
                                     make_t(att.data(), RAD_BF16, { P, W }) },
                     { RAD_INT("M", P), RAD_INT("head_dim", HD), RAD_INT("gqa", 1),
                       RAD_INT("causal", 0), RAD_INT("max_seqlen", P),
                       RAD_F64("scale", 1.0 / std::sqrt((double)HD)), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("gemm_nt", { make_t(att.data(), RAD_BF16, { P, W }),
                                  make_t(wwo.data(), RAD_BF16, { W, W }),
                                  make_t(o.data(), RAD_BF16, { P, W }) },
                     { RAD_INT("M", P), RAD_INT("N", W), RAD_INT("K", W), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("add", { make_t(x.data(), RAD_BF16, { P, W }),
                              make_t(o.data(), RAD_BF16, { P, W }),
                              make_t(x.data(), RAD_BF16, { P, W }) },
                     { RAD_INT("M", P), RAD_INT("n", W), RAD_STR("dtype", "bf16") }), RAD_OK);
    run_norm(x, wn2, h);
    CHECK_EQ(call_op("gemm_nt", { make_t(h.data(), RAD_BF16, { P, W }),
                                  make_t(wgu.data(), RAD_BF16, { 2 * FF, W }),
                                  make_t(gu.data(), RAD_BF16, { P, 2 * FF }) },
                     { RAD_INT("M", P), RAD_INT("N", 2 * FF), RAD_INT("K", W), RAD_STR("dtype", "bf16") }), RAD_OK);
    RadTensor g_v = make_t(gu.data(), RAD_BF16, { P, FF }); g_v.stride[0] = 2 * FF;
    RadTensor u_v = make_t(gu.data() + FF, RAD_BF16, { P, FF }); u_v.stride[0] = 2 * FF;
    CHECK_EQ(call_op("silu", { g_v, g_v },
                     { RAD_INT("M", P), RAD_INT("n", FF), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("mul", { g_v, u_v, make_t(ffn.data(), RAD_BF16, { P, FF }) },
                     { RAD_INT("M", P), RAD_INT("n", FF), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("gemm_nt", { make_t(ffn.data(), RAD_BF16, { P, FF }),
                                  make_t(wdn.data(), RAD_BF16, { W, FF }),
                                  make_t(o.data(), RAD_BF16, { P, W }) },
                     { RAD_INT("M", P), RAD_INT("N", W), RAD_INT("K", FF), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("add", { make_t(x.data(), RAD_BF16, { P, W }),
                              make_t(o.data(), RAD_BF16, { P, W }),
                              make_t(x.data(), RAD_BF16, { P, W }) },
                     { RAD_INT("M", P), RAD_INT("n", W), RAD_STR("dtype", "bf16") }), RAD_OK);
    run_norm(x, wpost, h);
    CHECK_EQ(call_op("pixtral_merge", { make_t(h.data(), RAD_BF16, { P, W }),
                                        make_t(coord.data(), RAD_I32, { 4, P }),
                                        make_t(packed.data(), RAD_BF16, { R, 4 * W }) },
                     { RAD_INT("M", P), RAD_INT("n", W), RAD_INT("merge", merge), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("gemm_nt", { make_t(packed.data(), RAD_BF16, { R, 4 * W }),
                                  make_t(wmrg.data(), RAD_BF16, { W, 4 * W }),
                                  make_t(merged.data(), RAD_BF16, { R, W }) },
                     { RAD_INT("M", R), RAD_INT("N", W), RAD_INT("K", 4 * W), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("gemm_nt", { make_t(merged.data(), RAD_BF16, { R, W }),
                                  make_t(wl1.data(), RAD_BF16, { D, W }),
                                  make_t(proj.data(), RAD_BF16, { R, D }) },
                     { RAD_INT("M", R), RAD_INT("N", D), RAD_INT("K", W), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("gelu_tanh", { make_t(proj.data(), RAD_BF16, { R, D }),
                                    make_t(proj.data(), RAD_BF16, { R, D }) },
                     { RAD_INT("M", R), RAD_INT("n", D), RAD_STR("dtype", "bf16") }), RAD_OK);
    CHECK_EQ(call_op("gemm_nt", { make_t(proj.data(), RAD_BF16, { R, D }),
                                  make_t(wl2.data(), RAD_BF16, { D, D }),
                                  make_t(out.data(), RAD_BF16, { R, D }) },
                     { RAD_INT("M", R), RAD_INT("N", D), RAD_INT("K", D), RAD_STR("dtype", "bf16") }), RAD_OK);

    /* Independent closed-form FP32 reference using Mistral's NATIVE complex interleaved 2D RoPE
     * directly on unpermuted w_wq_inter_f / w_wk_inter_f! */
    auto mm_f32 = [](const std::vector<float>& A, const std::vector<float>& B,
                     int64_t M_, int64_t N_, int64_t K_) {
        std::vector<float> C((size_t)(M_ * N_), 0.0f);
        for (int64_t m = 0; m < M_; ++m)
            for (int64_t n = 0; n < N_; ++n) {
                float s = 0.0f;
                for (int64_t k = 0; k < K_; ++k) s += A[(size_t)(m * K_ + k)] * B[(size_t)(n * K_ + k)];
                C[(size_t)(m * N_ + n)] = s;
            }
        return C;
    };
    auto rms_f32 = [&](const std::vector<float>& A, const std::vector<float>& g_, int64_t M_, int64_t N_) {
        std::vector<float> Y((size_t)(M_ * N_));
        for (int64_t m = 0; m < M_; ++m) {
            float ss = 0.0f;
            for (int64_t n = 0; n < N_; ++n) ss += A[(size_t)(m * N_ + n)] * A[(size_t)(m * N_ + n)];
            const float inv = 1.0f / std::sqrt(ss / (float)N_ + eps);
            for (int64_t n = 0; n < N_; ++n) Y[(size_t)(m * N_ + n)] = A[(size_t)(m * N_ + n)] * inv * g_[(size_t)n];
        }
        return Y;
    };
    auto xr = rms_f32(mm_f32(pixels_f, w_patch_f, P, W, PD), w_pre_f, P, W);
    auto hr = rms_f32(xr, w_n1_f, P, W);
    auto qr = mm_f32(hr, w_wq_inter_f, P, W, W);
    auto kr = mm_f32(hr, w_wk_inter_f, P, W, W);
    auto vr = mm_f32(hr, w_wv_f, P, W, W);
    /* Mistral interleaved 2D axial RoPE: even pair index -> row freq, odd pair index -> col freq. */
    for (int64_t p = 0; p < P; ++p) {
        const float py = (float)coord[(size_t)(0 * P + p)];
        const float px = (float)coord[(size_t)(1 * P + p)];
        for (int64_t hh = 0; hh < H; ++hh) {
            for (int64_t pair = 0; pair < HD / 2; ++pair) {
                const int64_t f_idx = (pair & 1) ? pair - 1 : pair;
                const float freq = std::pow(theta, -(float)(2 * f_idx) / (float)HD);
                const float ang = ((pair & 1) ? px : py) * freq;
                const float cs = std::cos(ang), sn = std::sin(ang);
                const size_t i0 = (size_t)(p * W + hh * HD + 2 * pair);
                const float q0 = qr[i0], q1 = qr[i0 + 1];
                qr[i0] = q0 * cs - q1 * sn; qr[i0 + 1] = q0 * sn + q1 * cs;
                const float k0 = kr[i0], k1 = kr[i0 + 1];
                kr[i0] = k0 * cs - k1 * sn; kr[i0 + 1] = k0 * sn + k1 * cs;
            }
        }
    }
    std::vector<float> attr((size_t)(P * W), 0.0f);
    const float sc = 1.0f / std::sqrt((float)HD);
    for (int64_t hh = 0; hh < H; ++hh) {
        for (int64_t qi = 0; qi < P; ++qi) {
            std::vector<float> scores((size_t)P);
            float mx = -1e30f;
            for (int64_t ki = 0; ki < P; ++ki) {
                float d = 0.0f;
                for (int64_t j = 0; j < HD; ++j)
                    d += qr[(size_t)(qi * W + hh * HD + j)] * kr[(size_t)(ki * W + hh * HD + j)];
                scores[(size_t)ki] = d * sc;
                mx = std::max(mx, scores[(size_t)ki]);
            }
            float den = 0.0f;
            for (int64_t ki = 0; ki < P; ++ki) { scores[(size_t)ki] = std::exp(scores[(size_t)ki] - mx); den += scores[(size_t)ki]; }
            for (int64_t ki = 0; ki < P; ++ki)
                for (int64_t j = 0; j < HD; ++j)
                    attr[(size_t)(qi * W + hh * HD + j)] += (scores[(size_t)ki] / den) * vr[(size_t)(ki * W + hh * HD + j)];
        }
    }
    auto or1 = mm_f32(attr, w_wo_f, P, W, W);
    for (size_t i = 0; i < xr.size(); ++i) xr[i] += or1[i];
    hr = rms_f32(xr, w_n2_f, P, W);
    auto gur = mm_f32(hr, w_gu_f, P, 2 * FF, W);
    std::vector<float> ffnr((size_t)(P * FF));
    for (int64_t p = 0; p < P; ++p)
        for (int64_t f = 0; f < FF; ++f) {
            const float g = gur[(size_t)(p * 2 * FF + f)];
            const float u = gur[(size_t)(p * 2 * FF + FF + f)];
            ffnr[(size_t)(p * FF + f)] = (g / (1.0f + std::exp(-g))) * u;
        }
    auto or2 = mm_f32(ffnr, w_down_f, P, W, FF);
    for (size_t i = 0; i < xr.size(); ++i) xr[i] += or2[i];
    hr = rms_f32(xr, w_post_f, P, W);
    /* Channel-major 2x2 Pixtral merge: [c, dr, dc] order */
    std::vector<float> packr((size_t)(R * 4 * W), 0.0f);
    for (int64_t br = 0; br < GH / 2; ++br)
        for (int64_t bc = 0; bc < GW / 2; ++bc) {
            const int64_t dst = br * (GW / 2) + bc;
            for (int64_t c = 0; c < W; ++c)
                for (int64_t dr = 0; dr < 2; ++dr)
                    for (int64_t dc = 0; dc < 2; ++dc) {
                        const int64_t src = (br * 2 + dr) * GW + (bc * 2 + dc);
                        packr[(size_t)(dst * 4 * W + c * 4 + dr * 2 + dc)] = hr[(size_t)(src * W + c)];
                    }
        }
    auto mrgr = mm_f32(packr, w_mrg_f, R, W, 4 * W);
    auto prjr = mm_f32(mrgr, w_l1_f, R, D, W);
    const float kS2Pi = std::sqrt(2.0f / 3.14159265358979323846f);
    for (float& v : prjr) v = 0.5f * v * (1.0f + std::tanh(kS2Pi * (v + 0.044715f * v * v * v)));
    auto outr = mm_f32(prjr, w_l2_f, R, D, D);

    for (size_t i = 0; i < outr.size(); ++i)
        CHECK_NEAR(bf16_f32(out[i]), outr[i], std::max(5e-3f, std::fabs(outr[i]) * 5e-2f));

    /* 2. Verify PixtralVision::step() dispatches the full encoder graph cleanly via fake RadCtx. */
    NcMeta vm(false);
    auto add_kv = [&](const char* key, const char* val) { vm.k.push_back(key); vm.v.push_back(val); };
    add_kv("vision_encoder.hidden_size", "64");
    add_kv("vision_encoder.intermediate_size", "128");
    add_kv("vision_encoder.num_hidden_layers", "2");
    add_kv("vision_encoder.num_attention_heads", "4");
    add_kv("vision_encoder.patch_size", "14");
    add_kv("vision_encoder.max_image_size", "224");
    add_kv("vision_encoder.spatial_merge_size", "2");
    add_kv("vision_encoder.rope_theta", "10000.0");
    add_kv("vision_encoder.mm_projector_id", "patch_merge");
    add_kv("vision_encoder.add_pre_mm_projector_layer_norm", "1");
    add_kv("vision_encoder.projector_gelu_tanh_approximate", "1");
    vm.kp.clear(); vm.vp.clear();
    for (size_t i = 0; i < vm.k.size(); ++i) { vm.kp.push_back(vm.k[i].c_str()); vm.vp.push_back(vm.v[i].c_str()); }
    vm.meta.n_kv = (int)vm.kp.size(); vm.meta.kv_key = vm.kp.data(); vm.meta.kv_val = vm.vp.data();

    RadBuilder vb{};
    RadBuildCtx vctx = nc_ctx(0, 1);
    vctx.max_enc_patches = 16;
    CHECK_EQ(nemochonk::declare(&vb, &vm.meta, &vctx), RAD_OK);

    RadCtx rctx{};
    rctx.b = &vb;
    RadBatch batch{};
    batch.enc = RAD_MM_IMAGE;
    batch.enc_n_patch = 16;
    batch.enc_n_seg = 1;
    batch.enc_max_seg = 16;
    std::vector<uint16_t> enc_px(16 * 3 * 14 * 14, 0);
    int32_t seg_h[1] = { 4 }, seg_w[1] = { 4 };
    batch.enc_pixels = enc_px.data();
    batch.enc_coord  = coord.data();
    batch.enc_cu     = cu.data();
    batch.enc_seg_h  = seg_h;
    batch.enc_seg_w  = seg_w;
    nemochonk::step(&rctx, &batch);
    CHECK(rctx.step_fail.empty());
    int saw_rope = 0, saw_attn = 0, saw_merge = 0, saw_gelu = 0;
    for (const auto& iss : rctx.issues) {
        const RecOp* ro = vb.op_of(iss.op);
        if (!ro) continue;
        if (ro->op == "pixtral_rope") ++saw_rope;
        if (ro->op == "attn_dense") ++saw_attn;
        if (ro->op == "pixtral_merge") ++saw_merge;
        if (ro->op == "gelu_tanh") ++saw_gelu;
    }
    CHECK_EQ(saw_rope, 2);
    CHECK_EQ(saw_attn, 2);
    CHECK_EQ(saw_merge, 1);
    CHECK_EQ(saw_gelu, 1);
    nemochonk::g_models[0].reset();
}

TEST(nemochonk_mtp_draft_pass_media_injection_and_kv_reuse) {
    /* Exercise draft_pass() for both Nano (shortcut_moe=true) and Flash (shortcut_moe=false)
     * at world=4 with active vision encoder, verifying:
     *   - history pass (draft_pass=-1) with n_mm_rows > 0 issues cast + all_reduce + scatter_rows
     *     targeting mtp.emb,
     *   - trunk DSA KV & index caches are reused at mtp.dsa.kv_layer,
     *   - shortcut_moe gathers mtp.x before attn_add,
     *   - serial proposal pass (draft_pass=2) runs cleanly through logits_gemm. */
    for (bool flash : { false, true }) {
        NcMeta m(flash);
        auto add_kv = [&](const char* key, const char* val) { m.k.push_back(key); m.v.push_back(val); };
        add_kv("vision_encoder.hidden_size", "64");
        add_kv("vision_encoder.intermediate_size", "128");
        add_kv("vision_encoder.num_hidden_layers", "1");
        add_kv("vision_encoder.num_attention_heads", "4");
        add_kv("vision_encoder.patch_size", "14");
        add_kv("vision_encoder.max_image_size", "224");
        add_kv("vision_encoder.spatial_merge_size", "2");
        m.kp.clear(); m.vp.clear();
        for (size_t i = 0; i < m.k.size(); ++i) { m.kp.push_back(m.k[i].c_str()); m.vp.push_back(m.v[i].c_str()); }
        m.meta.n_kv = (int)m.kp.size(); m.meta.kv_key = m.kp.data(); m.meta.kv_val = m.vp.data();

        RadBuilder b{};
        RadBuildCtx ctx = nc_ctx(0, 4);
        ctx.max_spec = 3;
        ctx.max_enc_patches = 64;
        CHECK_EQ(nemochonk::declare(&b, &m.meta, &ctx), RAD_OK);
        const auto* mdl = nemochonk::g_models[0].get();
        REQUIRE(mdl != nullptr && mdl->have_mtp && mdl->mtp.op_mm_scatter != 0);

        int32_t tok_ids[4] = { 1, 2, 3, 4 };
        int32_t out_ids[4] = { 0, 1, 2, 3 };
        int32_t dout_ids[2] = { 1, 3 };
        int32_t pos[4] = { 0, 1, 2, 3 };
        int32_t cu[2] = { 0, 4 };
        int32_t slot_map[4] = { 0, 1, 2, 3 };
        int32_t bt[4] = { 0, 1, 2, 3 };
        int32_t mm_rows[2] = { 1, 2 };
        std::vector<uint16_t> mm_embd((size_t)(2 * mdl->c.n_embd), 0);

        RadKVGroupBatch kvs[2]{};
        kvs[0].group = mdl->kv_dsa_kv;
        kvs[0].slot_mapping = slot_map;
        kvs[0].block_table = bt;
        kvs[0].block_table_pitch = 4;
        kvs[1].group = mdl->kv_dsa_idx;
        kvs[1].slot_mapping = slot_map;
        kvs[1].block_table = bt;
        kvs[1].block_table_pitch = 4;

        /* 1. History pass (draft_pass = -1) with 2 multimodal rows */
        RadCtx rctx{};
        rctx.b = &b; rctx.rank = 0; rctx.world = 4;
        RadBatch hb{};
        hb.draft_pass = -1;
        hb.n_tok = 4;
        hb.n_seq = 1;
        hb.n_out = 4;
        hb.n_draft_out = 2;
        hb.token_ids = tok_ids;
        hb.out_ids = out_ids;
        hb.draft_out_ids = dout_ids;
        hb.positions = pos;
        hb.cu_seqlens = cu;
        hb.n_mm_rows = 2;
        hb.mm_rows = mm_rows;
        hb.mm_embd = mm_embd.data();
        hb.kv = kvs;
        hb.n_kv_groups = 2;
        nemochonk::step(&rctx, &hb);
        CHECK(rctx.step_fail.empty());

        bool saw_mm_copy = false, saw_mm_ar = false, saw_mm_scatter = false;
        bool saw_kv_store = false, saw_idx_store = false, saw_sc_gather = false, saw_logits = false;
        for (const auto& iss : rctx.issues) {
            if (iss.op == mdl->op_mm_copy) saw_mm_copy = true;
            if (iss.op == mdl->op_mm_reduce) saw_mm_ar = true;
            if (iss.op == mdl->mtp.op_mm_scatter) saw_mm_scatter = true;
            if (iss.op == mdl->mtp.dsa.op_kv_store) saw_kv_store = true;
            if (iss.op == mdl->mtp.dsa.op_idx_store) saw_idx_store = true;
            if (mdl->mtp.shortcut_moe && iss.op == mdl->mtp.op_sc_gather) saw_sc_gather = true;
            if (iss.op == mdl->mtp.op_head) saw_logits = true;
        }
        CHECK(saw_mm_copy);
        CHECK(saw_mm_ar);
        CHECK(saw_mm_scatter);
        CHECK(saw_kv_store);
        CHECK(saw_idx_store);
        CHECK_EQ(saw_sc_gather, !flash);
        CHECK(saw_logits);

        /* 2. Proposal pass (draft_pass = 2, text-only single token) */
        RadCtx pctx{};
        pctx.b = &b; pctx.rank = 0; pctx.world = 4;
        int32_t cu1[2] = { 0, 1 };
        RadBatch pb = hb;
        pb.draft_pass = 2;
        pb.n_tok = 1;
        pb.n_out = 0;
        pb.n_draft_out = 1;
        pb.n_mm_rows = 0;
        pb.mm_rows = nullptr;
        pb.mm_embd = nullptr;
        pb.cu_seqlens = cu1;
        nemochonk::step(&pctx, &pb);
        CHECK(pctx.step_fail.empty());
        bool saw_prop_logits = false, saw_sc_copy = false;
        for (const auto& iss : pctx.issues) {
            if (iss.op == mdl->mtp.op_head) saw_prop_logits = true;
            if (mdl->mtp.shortcut_moe && iss.op == mdl->mtp.op_sc_copy) saw_sc_copy = true;
        }
        CHECK(saw_prop_logits);
        CHECK_EQ(saw_sc_copy, !flash);

        nemochonk::g_models[0].reset();
    }
}

RAD_TEST_MAIN()
