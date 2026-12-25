/* ernie55_ffn_test.cpp -- ERNIE-5.5-Flash's dense and latent-MoE feed-forward blocks
 * (rad_block_ernie_moe.h, IQ8R trunk + MXFP4 routed experts), asserted statically against the
 * recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/ernie55/rad_block_ernie_moe.h"

#include <map>

using namespace rad::arch;
using S = ErnieFfnShape;

namespace {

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

void ernie_encs(RadBuilder& b, bool experts_mx = true, bool experts_iqr = false) {
    const auto iq8r = rad_enc_iq8r();
    const auto exps = experts_iqr ? rad_enc_iqr()
                                  : experts_mx ? rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32)
                                               : rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    b.encs = { { "ffn_gate_up_exps", exps },
               { "ffn_down_exps", exps },
               { "ffn_gate_up", iq8r },
               { "ffn_down", iq8r },
               { "ffn_latent", iq8r } };
}

Geom ernie_geom(int world = 1, int rank = 0, int64_t max_tok = 256) {
    Geom g{};
    g.n_layer = 43;
    g.n_embd = S::kEmbd;
    g.n_ff = g.n_ff_all = S::kDenseFF;
    g.world = world;
    g.rank = rank;
    g.max_tok = max_tok;
    g.max_seqs = 8;
    g.max_ctx = 4096;
    g.eps = 1e-6;
    g.wire_exact = 1;
    g.i8_group = RAD_I8_GROUP_WIDE;
    return g;
}

/* The block input as the plugin writes it: a persistent residual row, the post-attention norm into
 * act.x and had_quant_act_i8g (256) into its rotated int8 codes; and the block output. */
struct Input {
    rad_buf    x0 = 0, out = 0;
    ActQ       act{};
    rad_weight gain = 0;
    rad_op     norm = 0, quant = 0;
    int declare(RadBuilder* b, Names& nm, const Geom& g) {
        x0 = decl_b(b, nm.f("x0"), RAD_BF16, { g.max_tok, S::kEmbd }, RAD_BUF_PERSIST);
        out = decl_b(b, nm.f("block_out"), RAD_BF16, { g.max_tok, S::kEmbd });
        act.x = decl_b(b, nm.f("normalized"), RAD_BF16, { g.max_tok, S::kEmbd });
        RAD_ARCH_TRY(act.declare_trunk(b, nm, g, "normalized", S::kEmbd));
        gain = decl_w(b, nm.f("ffn_norm.weight"), RAD_F32, { S::kEmbd }, RAD_ACCESS_PER_TOKEN,
                      RAD_SHARD_NONE, grp_layer(0));
        return x0 && out && act.x && gain ? RAD_OK : RAD_E_INVAL;
    }
    int declare_ops(RadBuilder* b, const Geom& g) {
        norm = rw(b, RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", S::kEmbd),
                                       RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(gain)),
                  { x0 }, { act.x });
        quant = decl_trunk_quant(b, g.max_tok, S::kEmbd, act);
        return norm && quant ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, norm, T, brows(x0, T), RAD_W(gain), brows(act.x, T));
        RAD_ISSUE_N(c, quant, T, brows(act.x, T), brows(act.cq(), T), brows(act.cs(), T));
    }
};

struct DenseRig {
    Geom g{};
    Names nm{};
    Input in{};
    ErnieDense::Wire w{};
    ErnieDense blk{};
    int declare(RadBuilder* b, const Geom& geom) {
        g = geom;
        RAD_ARCH_TRY(in.declare(b, nm, g));
        w.in = in.act;
        w.out = in.out;
        RAD_ARCH_TRY(ErnieDense::declare_wire(b, nm, g, &w));
        RAD_ARCH_TRY(in.declare_ops(b, g));
        return blk.declare(b, nm, g, 0, w, "model.layers.0.mlp");
    }
};
struct MoeRig {
    Geom g{};
    Names nm{};
    Input in{};
    ErnieMoe::Config cfg{};
    ErnieMoe::Wire w{};
    std::vector<ErnieMoe> layers;
    int declare(RadBuilder* b, const Geom& geom, int n = 1, int64_t rows = 0, int reduce = -1,
                bool expert_iqr = false, bool probe = false) {
        g = geom;
        cfg.n_expert = S::kExperts / g.world;
        cfg.expert_base = (int64_t)g.rank * cfg.n_expert;
        cfg.reduce = reduce < 0 ? g.world > 1 : reduce != 0;
        cfg.rows = rows;
        cfg.expert_iqr = expert_iqr;
        if (probe)
            RAD_ARCH_TRY(ErnieMoe::probe_format(b, nm, g, 1,
                                                nm.ckpt("model.layers.1.block_sparse_moe"), &cfg));
        RAD_ARCH_TRY(in.declare(b, nm, g));
        w.in = in.act;
        w.out = in.out;
        RAD_ARCH_TRY(ErnieMoe::declare_wire(b, nm, g, cfg, &w));
        layers.resize((size_t)n);
        for (int l = 1; l <= n; ++l) {
            if (l == 1) RAD_ARCH_TRY(in.declare_ops(b, g));
            RAD_ARCH_TRY(layers[(size_t)l - 1].declare(
                b, nm, g, l, cfg, w, nm.ckpt("model.layers.%d.block_sparse_moe", l)));
        }
        return RAD_OK;
    }
};

const DenseRig* g_dense = nullptr;
const MoeRig* g_moe = nullptr;
void dense_step(RadCtx* c, const RadBatch* batch) {
    g_dense->in.step(c, batch->n_tok);
    g_dense->blk.step(c, batch);
}
void moe_step(RadCtx* c, const RadBatch* batch) {
    g_moe->in.step(c, batch->n_tok);
    for (const ErnieMoe& m : g_moe->layers) m.step(c, batch);
}

const RecOp* nth_op(const RadBuilder& b, const char* name, int nth) { return find_op(b, name, nth); }

std::vector<std::unique_ptr<Kit>> step_kits(const RadBuilder& b) {
    std::vector<std::unique_ptr<Kit>> k;
    k.push_back(kit(b, { 1, 1, 1, 1 }, {}));
    k.push_back(kit(b, { 1, 1 }, { 150 }, 40));
    k.push_back(kit(b, {}, { 256 }));
    return k;
}

int count_against_schemas(const RadBuilder& b, const std::vector<std::unique_ptr<RadCtx>>& v,
                          std::set<std::string>* uncovered) {
    const LoadedSchemas& lib = loaded_schemas();
    int wrong = 0;
    for (const RecOp& r : b.ops) {
        auto it = lib.ops.find(r.op);
        if (it == lib.ops.end()) { uncovered->insert(r.op); continue; }
        const OpSpec& s = it->second;
        const int n_w = (int)r.w.size();
        const bool ok = s.n_tab > 0 ? n_w - s.w_max >= s.n_tab : n_w >= s.w_req && n_w <= s.w_max;
        if (!ok) {
            fprintf(stderr, "    '%s' declares %d weights; the schema has %d (%d required), %d "
                            "tables\n", r.op.c_str(), n_w, s.w_max, s.w_req, s.n_tab);
            ++wrong;
        }
    }
    for (const auto& c : v)
        for (const RecIssue& is : c->issues) {
            const RecOp* op = b.op_of(is.op);
            if (!op) { ++wrong; continue; }
            auto it = lib.ops.find(op->op);
            if (it == lib.ops.end()) { uncovered->insert(op->op); continue; }
            const int n = (int)is.opd.size();
            if (n > it->second.n_operands || n < it->second.n_required) {
                fprintf(stderr, "    '%s' issued with %d operands; the schema declares %d (%d "
                                "required)\n", op->op.c_str(), n, it->second.n_operands,
                        it->second.n_required);
                ++wrong;
            }
        }
    return wrong;
}

bool is_param(const RecOp* o, const char* key) { return param(o, key) != nullptr; }

std::string nm_exp(int64_t e) {
    return "blk.1.ffn_gate_up_exps." + std::to_string(e) + ".weight";
}

}  /* namespace */

TEST(actq_group_and_ue8m0_shape_the_mxfp8_quantiser_and_default_to_the_old_op) {
    RadBuilder b;
    Names nm;
    Geom g = ernie_geom();
    ActQ a{}, p{};
    a.x = decl_b(&b, nm.f("a"), RAD_BF16, { 256, 2048 });
    a.group = 32;
    a.ue8m0 = true;
    REQUIRE_EQ(a.declare_qs(&b, nm, g, "a", 2048), RAD_OK);
    const RecBuf* s = find_b(b, "a.s");
    REQUIRE(s);
    CHECK_EQ(s->d.shape[1], 64);
    CHECK_EQ(a.cg(), 32);
    p.x = decl_b(&b, nm.f("p"), RAD_BF16, { 256, 2048 });
    REQUIRE_EQ(p.declare_qs(&b, nm, g, "p", 2048), RAD_OK);
    CHECK_EQ(find_b(b, "p.s")->d.shape[1], 16);
    CHECK_EQ(p.cg(), 128);
    QuantAct qa{}, qp{};
    REQUIRE_EQ(qa.declare(&b, g, a, 2048), RAD_OK);
    REQUIRE_EQ(qp.declare(&b, g, p, 2048), RAD_OK);
    const RecOp* oa = b.op_of(qa.op);
    const RecOp* op = b.op_of(qp.op);
    REQUIRE(oa && op);
    CHECK_EQ(oa->op, std::string("quant_act_fp8"));
    CHECK_EQ(pint(oa, "group"), 32);
    CHECK_EQ(pint(oa, "ue8m0"), 1);
    CHECK_EQ(oa->p.size(), (size_t)5);
    CHECK_EQ(pint(op, "group"), 128);
    CHECK(!is_param(op, "ue8m0"));
    CHECK_EQ(op->p.size(), (size_t)4);
    /* Fused producers have no ue8m0 form and refuse such a pair. */
    NormQuant nq{};
    const rad_weight gw = decl_w(&b, "gain", RAD_F32, { 2048 }, RAD_ACCESS_PER_TOKEN,
                                 RAD_SHARD_NONE, grp_layer(0));
    CHECK_EQ(stderr_of_rc([&] { return nq.declare(&b, g, gw, a.x, a, 2048); }), RAD_E_UNSUPPORTED);
    GateQuant gq{};
    const rad_buf gu = decl_b(&b, "gu", RAD_BF16, { 256, 4096 });
    CHECK_EQ(stderr_of_rc([&] { return gq.declare(&b, g, gu, a, 2048, "silu"); }),
             RAD_E_UNSUPPORTED);
    /* Int8 quantisers have no ue8m0 form either. */
    CHECK_EQ(stderr_of_rc([&] {
                 return decl_quant_act_ex(&b, "quant_act_i8g", 256, 2048, 128, "bf16", true, a.x,
                                          a.q, a.s) ? RAD_OK : RAD_E_INVAL;
             }), RAD_E_INVAL);
}

TEST(situ_gate_is_situ_mul_then_quant_act_fp8_at_the_pairs_group) {
    /* When gated_quant_fp8 is undeclared, falls back to situ_mul + quant_act_fp8. */
    {
        RadBuilder b;
        b.undeclared.insert("gated_quant_fp8");
        Names nm;
        Geom g = ernie_geom();
        ActQ a{};
        a.x = decl_b(&b, nm.f("ff"), RAD_BF16, { 640, 2048 });
        a.group = 32;
        a.ue8m0 = true;
        REQUIRE_EQ(a.declare_qs(&b, nm, g, "ff", 2048, 640), RAD_OK);
        const rad_buf gu = decl_b(&b, nm.f("gu"), RAD_BF16, { 640, 4096 });
        GateQuant gq{};
        REQUIRE_EQ(gq.declare(&b, g, gu, a, 2048, "situ", 640), RAD_OK);
        CHECK(gq.situ);
        REQUIRE_EQ(b.ops.size(), (size_t)2);
        const RecOp* sm = &b.ops[0];
        const RecOp* q = &b.ops[1];
        CHECK_EQ(sm->op, std::string("situ_mul"));
        CHECK_EQ(pint(sm, "n"), 2048);
        CHECK_EQ(param(sm, "M")->ihi, 640);
        CHECK_EQ(pflt(sm, "gate_cap"), 4.0);
        CHECK_EQ(pflt(sm, "up_cap"), 25.0);
        CHECK_EQ(pstr(sm, "dtype"), std::string("bf16"));
        CHECK(sm->reads == std::vector<rad_buf>{ gu });
        CHECK(sm->writes == std::vector<rad_buf>{ a.x });
        CHECK_EQ(q->op, std::string("quant_act_fp8"));
        CHECK_EQ(pint(q, "group"), 32);
        CHECK_EQ(pint(q, "ue8m0"), 1);
        CHECK(q->writes == (std::vector<rad_buf>{ a.q, a.s }));
        RadCtx c;
        c.b = &b;
        gq.step(&c, gu, 100, 0, 100);
        REQUIRE_EQ(c.issues.size(), (size_t)2);
        CHECK_EQ(c.issues[0].opd.size(), (size_t)2);
        CHECK_EQ(c.issues[0].opd[0].rows, 100);
        CHECK_EQ(c.issues[1].opd[2].handle, a.s);
        CHECK_EQ(c.issues[1].opd[2].rows, 100);
        c.issues.clear();
        gq.step(&c, gu, 200, 100, 50);   /* a row slice: the scale plane's offset is 64 a row */
        REQUIRE_EQ(c.issues.size(), (size_t)2);
        CHECK_EQ(c.issues[1].opd[2].offset, 100 * 64);
        CHECK_EQ(c.issues[0].opd[0].offset, 100 * 4096);
    }
    /* When gated_quant_fp8 is declared, group 32 SiTU fuses into one op (and skips bf16_out when !want_x). */
    RadBuilder b;
    Names nm;
    Geom g = ernie_geom();
    ActQ a{};
    a.group = 32;
    a.ue8m0 = true;
    REQUIRE_EQ(a.declare_qs(&b, nm, g, "ff", 2048, 640), RAD_OK);
    const rad_buf gu = decl_b(&b, nm.f("gu"), RAD_BF16, { 640, 4096 });
    GateQuant gq{};
    REQUIRE_EQ(gq.declare(&b, g, gu, a, 2048, "situ", 640, false), RAD_OK);
    CHECK(gq.situ);
    REQUIRE_EQ(b.ops.size(), (size_t)1);
    const RecOp* fq = &b.ops[0];
    CHECK_EQ(fq->op, std::string("gated_quant_fp8"));
    CHECK_EQ(pint(fq, "n"), 2048);
    CHECK_EQ(pint(fq, "group"), 32);
    CHECK_EQ(pint(fq, "ue8m0"), 1);
    CHECK_EQ(param(fq, "M")->ihi, 640);
    CHECK_EQ(pstr(fq, "act"), std::string("situ"));
    CHECK_EQ(pflt(fq, "gate_cap"), 4.0);
    CHECK_EQ(pflt(fq, "up_cap"), 25.0);
    CHECK_EQ(pstr(fq, "dtype"), std::string("bf16"));
    CHECK(fq->reads == std::vector<rad_buf>{ gu });
    CHECK(fq->writes == (std::vector<rad_buf>{ a.q, a.s }));
    RadCtx c;
    c.b = &b;
    gq.step(&c, gu, 200, 100, 50);
    REQUIRE_EQ(c.issues.size(), (size_t)1);
    CHECK_EQ(c.issues[0].opd[0].offset, 100 * 4096);
    CHECK_EQ(c.issues[0].opd[2].handle, a.s);
    CHECK_EQ(c.issues[0].opd[2].offset, 100 * 64);
    CHECK_EQ(c.issues[0].opd[3].handle, (rad_buf)0);
    GateQuant bad{};
    CHECK_EQ(stderr_of_rc([&] { return bad.declare(&b, g, gu, a, 2048, "situ", 640, true, true); }),
             RAD_E_INVAL);
    CHECK_EQ(stderr_of_rc([&] {
                 return bad.declare(&b, g, gu, a, 2048, "situ", 640, true, false, 7.0);
             }), RAD_E_INVAL);
}

TEST(ernie_dense_is_iq8r_gate_up_gated_situ_quant_and_iq8r_down) {
    RadBuilder b;
    ernie_encs(b);
    DenseRig r;
    REQUIRE_EQ(r.declare(&b, ernie_geom()), RAD_OK);
    const std::vector<std::string> want = { "rmsnorm", "had_quant_act_i8g", "gemm_nt_q",
                                            "gated_had_quant_i8g", "gemm_nt_q" };
    CHECK_EQ(join(op_names(b)), join(want));
    const RecOp* gu = nth_op(b, "gemm_nt_q", 0);
    const RecOp* dn = nth_op(b, "gemm_nt_q", 1);
    const RecOp* gq = nth_op(b, "gated_had_quant_i8g", 0);
    CHECK_EQ(pint(gu, "N"), 2 * 14336);
    CHECK_EQ(pint(gu, "K"), 4096);
    CHECK_EQ(pint(gu, "group"), 256);
    CHECK_EQ(pstr(gu, "dtype"), std::string("i8a8h"));
    CHECK_EQ(pint(gq, "n"), 14336);
    CHECK_EQ(pint(gq, "group"), 256);
    CHECK_EQ(pstr(gq, "act"), std::string("situ"));
    CHECK_EQ(pflt(gq, "gate_cap"), 4.0);
    CHECK_EQ(pflt(gq, "up_cap"), 25.0);
    CHECK_EQ(pint(dn, "N"), 4096);
    CHECK_EQ(pint(dn, "K"), 14336);
    CHECK_EQ(pint(dn, "group"), 256);
    CHECK_EQ(pstr(dn, "dtype"), std::string("i8a8h"));
    const RecWeight* w = find_w(b, "blk.0.ffn_gate_up.weight");
    const RecWeight* ws = find_w(b, "blk.0.ffn_gate_up.scale");
    const RecWeight* wd = find_w(b, "blk.0.ffn_down.weight");
    REQUIRE(w && ws && wd);
    CHECK_EQ(w->d.shard, RAD_SHARD_NONE);
    CHECK_EQ(w->d.shape[0], 28672);
    CHECK_EQ(w->d.dtype, (uint32_t)RAD_I8);
    CHECK_EQ(ws->d.dtype, (uint32_t)RAD_U8);
    CHECK_EQ(wd->d.shape[1], 14336);
    const RecMap* m = find_map(b, "blk.0.ffn_gate_up.weight");
    REQUIRE(m);
    CHECK_EQ(join(m->src), std::string("model.layers.0.mlp.gate_proj.weight "
                                       "model.layers.0.mlp.up_proj.weight"));
    CHECK_EQ(join(find_map(b, "blk.0.ffn_down.weight")->src),
             std::string("model.layers.0.mlp.down_proj.weight"));
    g_dense = &r;
    auto kits = step_kits(b);
    for (const auto& k : kits) {
        auto v = run_passes(b, dense_step, { k.get() });
        CHECK_PASSES(b, v);
        CHECK_EQ(join(issued_ops(b, *v[0])), join(want));
    }
    /* When gated_had_quant_i8g is undeclared or fails to resolve at group 256, dense falls back to
     * situ_mul + had_quant_act_i8g. */
    {
        RadBuilder fb;
        fb.undeclared.insert("gated_had_quant_i8g");
        ernie_encs(fb);
        DenseRig fr;
        REQUIRE_EQ(fr.declare(&fb, ernie_geom()), RAD_OK);
        const std::vector<std::string> fwant = { "rmsnorm", "had_quant_act_i8g", "gemm_nt_q",
                                                 "situ_mul", "had_quant_act_i8g", "gemm_nt_q" };
        CHECK_EQ(join(op_names(fb)), join(fwant));
    }
    {
        RadBuilder rb;
        rb.refuse.insert("gated_had_quant_i8g");
        ernie_encs(rb);
        DenseRig rr;
        REQUIRE_EQ(rr.declare(&rb, ernie_geom()), RAD_OK);
        g_dense = &rr;
        auto rkits = step_kits(rb);
        const std::vector<std::string> rwant = { "rmsnorm", "had_quant_act_i8g", "gemm_nt_q",
                                                 "situ_mul", "had_quant_act_i8g", "gemm_nt_q" };
        for (const auto& k : rkits) {
            auto v = run_passes(rb, dense_step, { k.get() });
            CHECK_PASSES(rb, v);
            CHECK_EQ(join(issued_ops(rb, *v[0])), join(rwant));
        }
    }
}

TEST(ernie_dense_refuses_without_iq8r_group_and_an_unfit_wire) {
    {
        RadBuilder b;
        ernie_encs(b);
        DenseRig r;
        Geom g = ernie_geom();
        g.i8_group = 0;
        CHECK_EQ(stderr_of_rc([&] { return r.declare(&b, g); }), RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        ernie_encs(b);
        DenseRig r;
        Geom g = ernie_geom();
        g.n_embd = 2048;
        CHECK_EQ(stderr_of_rc([&] { return r.declare(&b, g); }), RAD_E_UNSUPPORTED);
    }
}

TEST(ernie_moe_declares_router_shared_latent_experts_norm_and_fc2_in_order) {
    RadBuilder b;
    ernie_encs(b);
    MoeRig r;
    REQUIRE_EQ(r.declare(&b, ernie_geom()), RAD_OK);
    const std::vector<std::string> want = {
        "rmsnorm", "had_quant_act_i8g",                                /* the plugin's input */
        "gemm_nt_f32", "router_ernie_topk",                            /* the router */
        "gemm_nt_q",                                                   /* fc1 */
        "gemm_nt_q", "gated_had_quant_i8g", "gemm_nt_q",               /* the shared expert */
        "quant_act_fp8", "gemm_nt_q_multi",                            /* latent MXFP8 + fused 2-way */
        "moe_scatter", "moe_gemm_q", "gated_quant_fp8", "moe_gemm_q", "moe_gather",
        "router_ernie_topk_scatter",
        "rmsnorm_had_quant_i8g", "gemm_nt_q", "add" };
    CHECK_EQ(join(op_names(b)), join(want));
    const RecOp* rg = find_op(b, "gemm_nt_f32");
    CHECK_EQ(pint(rg, "N"), 1024);
    CHECK_EQ(pint(rg, "K"), 4096);
    CHECK_EQ(pstr(rg, "dtype"), std::string("bf16"));
    CHECK_EQ(pstr(rg, "w_dtype"), std::string("bf16"));
    const RecWeight* rw_ = find_w(b, "blk.1.ernie_router.weight");
    REQUIRE(rw_);
    CHECK_EQ(rw_->d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(rw_->d.shape[0], 1024);
    CHECK_EQ(rw_->d.shard, RAD_SHARD_NONE);
    const RecMap* rm = find_map(b, "blk.1.ernie_router.weight");
    REQUIRE(rm);
    CHECK_EQ(rm->mode, (int)RAD_MAP_CONCAT);
    CHECK_EQ(join(rm->src), std::string("model.layers.1.block_sparse_moe.gate.weight "
                                        "model.layers.1.block_sparse_moe.gate.weight_1"));
    const RecOp* tk = find_op(b, "router_ernie_topk");
    CHECK_EQ(pint(tk, "n_expert"), 512);
    CHECK_EQ(pint(tk, "top_k"), 10);
    CHECK_EQ(pint(tk, "norm"), 1);
    CHECK_EQ(pstr(tk, "dtype"), std::string("f32"));
    REQUIRE_EQ(tk->w.size(), (size_t)2);
    CHECK_EQ(b.weights[tk->w[0] - 1].name, std::string("blk.1.ernie_router.correction"));
    CHECK_EQ(b.weights[tk->w[1] - 1].name, std::string("blk.1.ernie_router.scale"));
    for (const char* o : { "gemm_nt", "router_topk", "router_topk_scatter",
                           "router_gemm_topk_scatter", "router_sigmoid_topk", "all_reduce" })
        CHECK_EQ(count_op(b, o), 0);
    const RecOp* fc1 = nth_op(b, "gemm_nt_q", 0);
    const RecOp* sgu = nth_op(b, "gemm_nt_q", 1);
    const RecOp* sdn = nth_op(b, "gemm_nt_q", 2);
    const RecOp* fc2 = nth_op(b, "gemm_nt_q", 3);
    CHECK_EQ(pint(sgu, "N"), 4096);
    CHECK_EQ(pint(sgu, "K"), 4096);
    CHECK_EQ(pint(sdn, "N"), 4096);
    CHECK_EQ(pint(sdn, "K"), 2048);
    CHECK_EQ(pint(fc1, "N"), 2048);
    CHECK_EQ(pint(fc1, "K"), 4096);
    CHECK_EQ(pint(fc2, "N"), 4096);
    CHECK_EQ(pint(fc2, "K"), 2048);
    for (const RecOp* o : { sgu, sdn, fc1, fc2 }) {
        CHECK_EQ(pstr(o, "dtype"), std::string("i8a8h"));
        CHECK_EQ(pint(o, "group"), 256);
    }
    const RecOp* q_lat = nth_op(b, "quant_act_fp8", 0);
    const RecOp* q_eff = nth_op(b, "gated_quant_fp8", 0);
    CHECK_EQ(pint(q_lat, "n"), 2048);
    CHECK_EQ(pint(q_lat, "group"), 32);
    CHECK_EQ(pint(q_lat, "ue8m0"), 1);
    CHECK_EQ(pint(q_eff, "n"), 2048);
    CHECK_EQ(pint(q_eff, "group"), 32);
    CHECK_EQ(pint(q_eff, "ue8m0"), 1);
    CHECK_EQ(pstr(q_eff, "act"), std::string("situ"));
    CHECK_EQ(param(q_eff, "M")->ihi, 256 * 10);
    const RecOp* eg = nth_op(b, "moe_gemm_q", 0);
    const RecOp* ed = nth_op(b, "moe_gemm_q", 1);
    CHECK_EQ(pstr(eg, "dtype"), std::string("mxfp4a8"));
    CHECK_EQ(pint(eg, "a_group"), 32);
    CHECK_EQ(pstr(ed, "dtype"), std::string("mxfp4a8"));
    CHECK_EQ(pint(ed, "a_group"), 32);
    CHECK_EQ(find_b(b, "ernie_moe.ew")->d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(find_b(b, "ernie_moe.latent.s")->d.shape[1], 64);
    CHECK_EQ(find_b(b, "ernie_moe.eff.s")->d.shape[1], 64);
    CHECK_EQ(find_b(b, "ernie_moe.latent_norm.s8")->d.shape[1], 8);
    CHECK_EQ(find_b(b, "ernie_moe.ecnt")->d.kind, (int)RAD_BUF_PERSIST);
}

TEST(ernie_moe_steps_in_declaration_order_and_lint_clean) {
    for (int64_t rows : { (int64_t)0, (int64_t)64 }) {
        RadBuilder b;
        ernie_encs(b);
        MoeRig r;
        REQUIRE_EQ(r.declare(&b, ernie_geom(), 2, rows), RAD_OK);
        g_moe = &r;
        auto kits = step_kits(b);
        for (const auto& k : kits) {
            auto v = run_passes(b, moe_step, { k.get() });
            CHECK_PASSES(b, v);
            const std::vector<std::string> got = issued_ops(b, *v[0]);
            const int64_t T = k->b.n_tok;
            const int64_t passes = rows > 0 ? (T + rows - 1) / rows : 1;
            const bool fused = T == 1 && rows >= 0;
            const bool multi = T <= ErnieMoe::multi_max_m();
            CHECK_EQ((int64_t)got.size(),
                     2 + 2 * (2 + 3 + 2 + 5 * passes + 3) - (fused ? 2 : 0) - (multi ? 2 : 0));
            CHECK_EQ(count_issued(got, "router_ernie_topk_scatter"), fused ? 2 : 0);
            CHECK_EQ(count_issued(got, "gemm_nt_q_multi"), multi ? 2 : 0);
            CHECK_EQ(count_issued(got, "router_ernie_topk"), fused ? 0 : 2);
            CHECK_EQ(count_issued(got, "moe_scatter"), fused ? 0 : (int)(2 * passes));
            if (rows == 0 && !fused && !multi) {
                std::vector<std::string> decl;
                for (const std::string& n : op_names(b))
                    if (n != "router_ernie_topk_scatter" && n != "gemm_nt_q_multi")
                        decl.push_back(n);
                CHECK_EQ(join(got), join(decl));
            }
        }
    }
}

TEST(ernie_moe_expert_window_and_latent_reduce_at_two_four_and_eight_ranks) {
    for (int world : { 2, 4, 8 })
        for (int rank : { 0, world - 1 })
            for (int reduce : { 1, 0 }) {
                RadBuilder b;
                ernie_encs(b);
                MoeRig r;
                REQUIRE_EQ(r.declare(&b, ernie_geom(world, rank), 1, 0, reduce), RAD_OK);
                const int64_t ne = 512 / world, base = rank * ne;
                const RecOp* sc = find_op(b, "moe_scatter");
                CHECK_EQ(pint(sc, "n_expert"), ne);
                CHECK_EQ(pint(sc, "expert_base"), base);
                for (int i = 0; i < 2; ++i) CHECK_EQ(pint(nth_op(b, "moe_gemm_q", i), "n_expert"), ne);
                CHECK_EQ(find_b(b, "ernie_moe.ecnt")->d.shape[0], ne);
                CHECK(find_w(b, nm_exp(base)) != nullptr);
                CHECK(find_w(b, nm_exp(base + ne - 1)) != nullptr);
                if (base > 0) CHECK(find_w(b, nm_exp(base - 1)) == nullptr);
                if (base + ne < 512) CHECK(find_w(b, nm_exp(base + ne)) == nullptr);
                CHECK_EQ(count_op(b, "all_reduce"), reduce);
                g_moe = &r;
                auto kits = step_kits(b);
                for (const auto& k : kits) {
                    auto v = run_passes(b, moe_step, { k.get() }, rank, world);
                    CHECK_PASSES(b, v);
                    const std::vector<std::string> got = issued_ops(b, *v[0]);
                    CHECK_EQ(count_issued(got, "all_reduce"), reduce);
                    if (reduce) {
                        const auto at = std::find(got.begin(), got.end(), "all_reduce") - got.begin();
                        CHECK_EQ(got[(size_t)at - 1], std::string("moe_gather"));
                        CHECK_EQ(got[(size_t)at + 1], std::string("rmsnorm_had_quant_i8g"));
                    }
                }
            }
}

/* The rates as an architecture that owns its router's order must see them: one group when the
 * layer serves alike, and a new one the first time either projection's encoding differs -- the
 * code width among the things that differ. */
TEST(rate_groups_sees_a_layers_rates_through_its_encodings) {
    RadBuilder b;
    Names nm;
    ernie_encs(b);
    std::vector<int> grp;
    CHECK_EQ(MoeQ::rate_groups(&b, nm, 1, S::kExperts, &grp), RAD_OK);
    REQUIRE_EQ(grp.size(), (size_t)S::kExperts);
    for (int t : grp) CHECK_EQ(t, 0);
    const auto u3 = rad_enc_affine(RAD_U3, RAD_BF16, 1, 128);
    b.encs.insert(b.encs.begin(), { "ffn_gate_up_exps.4.weight", u3 });
    CHECK_EQ(MoeQ::rate_groups(&b, nm, 1, S::kExperts, &grp), RAD_OK);
    CHECK_EQ(grp[0], 0);
    CHECK_EQ(grp[4], 1);                 /* its gate_up reads another width */
    CHECK_EQ(grp[1], 0);
    b.encs.insert(b.encs.begin(), { "ffn_down_exps.4.weight", u3 });   /* and now its down too */
    CHECK_EQ(MoeQ::rate_groups(&b, nm, 1, S::kExperts, &grp), RAD_OK);
    CHECK_EQ(grp[4], 1);
    /* With no model behind the builder nothing is a rate: the order built on it is unchanged. */
    RadBuilder none;
    CHECK_EQ(MoeQ::rate_groups(&none, nm, 1, S::kExperts, &grp), RAD_OK);
    for (int t : grp) CHECK_EQ(t, 0);
}

TEST(ernie_moe_takes_mxfp4_experts_only) {
    {
        RadBuilder b;
        ernie_encs(b, false);
        MoeRig r;
        CHECK_EQ(stderr_of_rc([&] { return r.declare(&b, ernie_geom()); }), RAD_E_UNSUPPORTED);
    }
    for (const auto& [ne, base] : { std::pair<int64_t, int64_t>{ 3, 0 }, { 64, 480 }, { 0, 0 } }) {
        RadBuilder b;
        Names nm;
        ErnieMoe::Config c;
        c.n_expert = ne;
        c.expert_base = base;
        ErnieMoe::Wire w{};
        CHECK_EQ(stderr_of_rc([&] { return ErnieMoe::declare_wire(&b, nm, ernie_geom(), c, &w); }),
                 RAD_E_INVAL);
    }
}

TEST(ernie_ffn_issues_every_op_with_the_operand_count_its_schema_declares) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) {
        fprintf(stderr, "    no kernel library under $RADIANCE_HOME/kernels; nothing to count\n");
        return;
    }
    std::set<std::string> op_vocab;
    for (const auto& [name, _] : lib.ops) op_vocab.insert(name);
    std::set<std::string> uncovered;
    {
        RadBuilder b;
        b.vocab = &op_vocab;
        ernie_encs(b);
        DenseRig r;
        REQUIRE_EQ(r.declare(&b, ernie_geom()), RAD_OK);
        if (op_vocab.count("gated_had_quant_i8g"))
            CHECK(find_op(b, "gated_had_quant_i8g") != nullptr);
        g_dense = &r;
        auto kits = step_kits(b);
        std::vector<const Kit*> ps;
        for (const auto& k : kits) ps.push_back(k.get());
        auto v = run_passes(b, dense_step, ps);
        CHECK_EQ(count_against_schemas(b, v, &uncovered), 0);
    }
    for (int world : { 1, 4, -2 }) {
        RadBuilder b;
        const bool iqr = world < 0;
        world = iqr ? -world : world;
        ernie_encs(b, !iqr, iqr);
        MoeRig r;
        REQUIRE_EQ(r.declare(&b, ernie_geom(world, 0), 1, 0, -1, false, iqr), RAD_OK);
        g_moe = &r;
        auto kits = step_kits(b);
        std::vector<const Kit*> ps;
        for (const auto& k : kits) ps.push_back(k.get());
        auto v = run_passes(b, moe_step, ps, 0, world);
        CHECK_EQ(count_against_schemas(b, v, &uncovered), 0);
    }
    if (lib.r4d) CHECK(uncovered.empty());
}

TEST(situ_gate_fuses_into_gated_had_quant_i8g_and_falls_back_when_undeclared) {
    {
        RadBuilder b;
        b.undeclared.insert("gated_had_quant_i8g");
        Names nm;
        Geom g = ernie_geom();
        ActQ a{};
        a.x = decl_b(&b, nm.f("ff"), RAD_BF16, { 640, 2048 });
        REQUIRE_EQ(a.declare_pair(&b, nm, g, "ff", 2048, 640, true, 128, "had_quant_act_i8g"), RAD_OK);
        const rad_buf gu = decl_b(&b, nm.f("gu"), RAD_BF16, { 640, 4096 });
        GateQuant gq{};
        REQUIRE_EQ(gq.declare(&b, g, gu, a, 2048, "situ", 640), RAD_OK);
        const RecOp* sm = b.op_of(gq.op);
        const RecOp* q = b.op_of(gq.op_q);
        REQUIRE(sm && q);
        CHECK_EQ(sm->op, std::string("situ_mul"));
        CHECK_EQ(q->op, std::string("had_quant_act_i8g"));
        CHECK_EQ(pint(q, "group"), 128);
        CHECK(q->writes == (std::vector<rad_buf>{ a.q8, a.s8 }));
        RadCtx c;
        c.b = &b;
        gq.step(&c, gu, 200, 100, 50);
        REQUIRE_EQ(c.issues.size(), (size_t)2);
        CHECK_EQ(c.issues[0].opd[0].offset, 100 * 4096);
        CHECK_EQ(c.issues[1].opd[2].handle, a.s8);
        CHECK_EQ(c.issues[1].opd[2].offset, 100 * 16);
    }
    RadBuilder b;
    Names nm;
    Geom g = ernie_geom();
    ActQ a{};
    a.x = decl_b(&b, nm.f("ff"), RAD_BF16, { 640, 2048 });
    REQUIRE_EQ(a.declare_pair(&b, nm, g, "ff", 2048, 640, true, 128, "had_quant_act_i8g"), RAD_OK);
    const rad_buf gu = decl_b(&b, nm.f("gu"), RAD_BF16, { 640, 4096 });
    GateQuant gq{};
    REQUIRE_EQ(gq.declare(&b, g, gu, a, 2048, "situ", 640, false), RAD_OK);
    const RecOp* fused = b.op_of(gq.op);
    REQUIRE(fused != nullptr && gq.op_q == 0);
    CHECK_EQ(fused->op, std::string("gated_had_quant_i8g"));
    CHECK_EQ(pstr(fused, "act"), std::string("situ"));
    CHECK_EQ(pflt(fused, "gate_cap"), 4.0);
    CHECK_EQ(pflt(fused, "up_cap"), 25.0);
    CHECK_EQ(pint(fused, "group"), 128);
    CHECK(fused->writes == (std::vector<rad_buf>{ a.q8, a.s8 }));
    RadCtx c;
    c.b = &b;
    gq.step(&c, gu, 200, 100, 50);
    REQUIRE_EQ(c.issues.size(), (size_t)1);
    CHECK_EQ(c.issues[0].opd[0].offset, 100 * 4096);
    CHECK_EQ(c.issues[0].opd[2].handle, a.s8);
    CHECK_EQ(c.issues[0].opd[2].offset, 100 * 16);
    /* Unrotated int8 pair falls back to situ_mul + quant_act_i8g; ue8m0 on int8 is refused. */
    {
        RadBuilder bu;
        Names nmu;
        ActQ au{};
        au.x = decl_b(&bu, nmu.f("ff"), RAD_BF16, { 640, 2048 });
        REQUIRE_EQ(au.declare_qs(&bu, nmu, g, "ff", 2048, 640, true, false, 128), RAD_OK);
        au.q8_fed = true;
        au.q8_rot = false;
        const rad_buf guu = decl_b(&bu, nmu.f("gu"), RAD_BF16, { 640, 4096 });
        GateQuant gqu{};
        REQUIRE_EQ(gqu.declare(&bu, g, guu, au, 2048, "situ", 640), RAD_OK);
        CHECK_EQ(bu.op_of(gqu.op)->op, std::string("situ_mul"));
        CHECK_EQ(bu.op_of(gqu.op_q)->op, std::string("quant_act_i8g"));
        au.ue8m0 = true;
        GateQuant bad{};
        CHECK_EQ(stderr_of_rc([&] { return bad.declare(&bu, g, guu, au, 2048, "situ", 640); }),
                 RAD_E_INVAL);
    }
}

TEST(ernie_moe_one_arm_a_container) {
    /* The MXFP8 arm refuses IQR experts, the int8 arm MXFP4 and block fp8 ones. */
    {
        RadBuilder b;
        ernie_encs(b, false, true);
        MoeRig r;
        CHECK_EQ(stderr_of_rc([&] { return r.declare(&b, ernie_geom()); }), RAD_E_DTYPE);
    }
    for (bool mx : { true, false }) {
        RadBuilder b;
        ernie_encs(b, mx, false);
        MoeRig r;
        CHECK(stderr_of_rc([&] { return r.declare(&b, ernie_geom(), 1, 0, -1, true); }) != RAD_OK);
    }
    /* Probed MXFP4 keeps the MXFP8 arm. */
    {
        RadBuilder b;
        ernie_encs(b, true, false);
        MoeRig r;
        REQUIRE_EQ(r.declare(&b, ernie_geom(), 2, 0, -1, false, true), RAD_OK);
        CHECK(!r.cfg.expert_iqr);
        CHECK_EQ(pstr(nth_op(b, "moe_gemm_q", 0), "dtype"), std::string("mxfp4a8"));
        CHECK_EQ(count_op(b, "quant_act_fp8") + count_op(b, "gated_quant_fp8"), 4);
    }
    /* A later layer in another arm's format is refused by name. */
    {
        RadBuilder b;
        ernie_encs(b, false, true);
        b.encs.insert(b.encs.begin(), { "blk.2.ffn_gate_up_exps", rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32) });
        b.encs.insert(b.encs.begin(), { "blk.2.ffn_down_exps", rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32) });
        MoeRig r;
        CHECK_EQ(stderr_of_rc([&] { return r.declare(&b, ernie_geom(), 2, 0, -1, false, true); }),
                 RAD_E_DTYPE);
    }
}

TEST(ernie_moe_declares_and_steps_iqr_v4_experts) {
    RadBuilder b;
    ernie_encs(b, false, true);
    MoeRig r;
    REQUIRE_EQ(r.declare(&b, ernie_geom(), 1, 0, -1, true), RAD_OK);
    const std::vector<std::string> want = {
        "rmsnorm", "had_quant_act_i8g",
        "gemm_nt_f32", "router_ernie_topk",
        "gemm_nt_q",
        "gemm_nt_q", "gated_had_quant_i8g", "gemm_nt_q",
        "had_quant_act_i8g", "gemm_nt_q_multi",
        "moe_scatter", "moe_gemm_q", "gated_had_quant_i8g", "moe_gemm_q", "moe_gather",
        "router_ernie_topk_scatter",
        "rmsnorm_had_quant_i8g", "gemm_nt_q", "add" };
    CHECK_EQ(join(op_names(b)), join(want));
    const RecOp* q_lat = nth_op(b, "had_quant_act_i8g", 1);
    const RecOp* q_sh = nth_op(b, "gated_had_quant_i8g", 0);
    const RecOp* q_eff = nth_op(b, "gated_had_quant_i8g", 1);
    CHECK_EQ(pint(q_lat, "group"), 128);
    CHECK_EQ(pint(q_sh, "group"), 256);
    CHECK_EQ(pstr(q_sh, "act"), std::string("situ"));
    CHECK_EQ(pint(q_eff, "group"), 128);
    CHECK_EQ(pstr(q_eff, "act"), std::string("situ"));
    for (int i = 0; i < 2; ++i) {
        const RecOp* mg = nth_op(b, "moe_gemm_q", i);
        CHECK_EQ(pstr(mg, "dtype"), std::string("i8a8h"));
        CHECK_EQ(pint(mg, "a_group"), 128);
    }
    CHECK_EQ(find_b(b, "ernie_moe.latent.s8")->d.shape[1], 16);
    CHECK_EQ(find_b(b, "ernie_moe.eff.s8")->d.shape[1], 16);
    g_moe = &r;
    for (const auto& k : step_kits(b)) {
        auto v = run_passes(b, moe_step, { k.get() });
        CHECK_PASSES(b, v);
    }
}

RAD_TEST_MAIN()
