/* declare_matrix_test.cpp -- real Builder + real kernel .so + real architecture plugin + real
 * libquant recipe declare matrix across GPU backends (libr4d, libr3d, libhalo).
 *
 * Unlike arch_test (which mocks rad_decl_op without running kernel layout hooks), this test loads
 * each built GPU kernel library beside libgeneric and libref into a real rad::Registry (with no
 * physical GPU required: code_device == -1, Builder::set_instances(false)), applies real recipes
 * via libquant to obtain authentic RadEncodings (trellis IQR-V4, rotated i8 IQ8R, block FP8,
 * OCP MXFP4, plain BF16), drives each architecture plugin's declare(), and fails if any device
 * band resolves to no kernel.
 *
 * Environment overrides:
 *   RAD_DECLARE_MATRIX_KERNELS_DIR  directory to scan for GPU kernel .so files (defaults to
 *                                   RAD_MATRIX_HOME/kernels)
 *   RAD_DECLARE_MATRIX_ONLY         optional stem filter (e.g. "libr4d", "libr3d", "libhalo")
 */
#include "rad_test.h"

#include "build/rad_build.h"
#include "format/encoding.h"
#include "format/recipe.h"
#include "lora/config.h"
#include "lora/declare.h"
#include "lora/lora.h"
#include "plugin/registry.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace rad;
namespace fs = std::filesystem;

namespace {

struct MetaKV {
    RadModelMeta m{};
    std::vector<std::string> ks, vs;
    std::vector<const char*> kp, vp;

    explicit MetaKV(RadModelMeta base) : m(base) {}
    MetaKV& set(const char* k, const char* v) {
        for (size_t i = 0; i < ks.size(); ++i)
            if (ks[i] == k) { vs[i] = v; return *this; }
        ks.emplace_back(k);
        vs.emplace_back(v);
        return *this;
    }
    const RadModelMeta* meta() {
        kp.resize(ks.size());
        vp.resize(vs.size());
        for (size_t i = 0; i < ks.size(); ++i) {
            kp[i] = ks[i].c_str();
            vp[i] = vs[i].c_str();
        }
        m.n_kv = (int)ks.size();
        m.kv_key = kp.empty() ? nullptr : kp.data();
        m.kv_val = vp.empty() ? nullptr : vp.data();
        return &m;
    }
};

std::string read_file_text(const std::string& path) {
    std::ifstream in(path);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<std::string> discover_gpu_libs(std::string* kdir_out) {
    const char* env_dir = std::getenv("RAD_DECLARE_MATRIX_KERNELS_DIR");
    const std::string kdir = (env_dir && *env_dir)
        ? std::string(env_dir)
        : (std::string(RAD_MATRIX_HOME) + "/kernels");
    if (kdir_out) *kdir_out = kdir;
    const char* only = std::getenv("RAD_DECLARE_MATRIX_ONLY");

    std::vector<std::string> found;
    for (const char* stem : { "libr4d", "libr3d", "libhalo" }) {
        if (only && *only && std::strcmp(only, stem) != 0) continue;
        const fs::path p = fs::path(kdir) / (std::string(stem) + ".so");
        if (fs::exists(p)) found.push_back(stem);
    }
    return found;
}

struct BackendEnv {
    std::string lib_stem;
    Registry reg;
    bool ok = false;

    bool init(const std::string& kdir, const std::string& stem) {
        lib_stem = stem;
        const std::string home = RAD_MATRIX_HOME;
        const std::string gpu_so = kdir + "/" + stem + ".so";
        const std::string gen_so = home + "/kernels/libgeneric.so";
        const std::string ref_so = home + "/kernels/libref.so";
        const std::string qnt_so = home + "/quantizers/libquant.so";

        reg.set_skip_open(true);
        int ord = 0;
        if (reg.load_plugin(gpu_so, ord++) != RAD_OK) return false;
        /* On Strix Halo (gfx1151), libhalo sits ahead of libr3d and falls through to it. */
        if (stem == "libhalo") {
            const std::string r3d_so = kdir + "/libr3d.so";
            if (fs::exists(r3d_so) && reg.load_plugin(r3d_so, ord++) != RAD_OK) return false;
        }
        if (fs::exists(gen_so) && reg.load_plugin(gen_so, ord++) != RAD_OK) return false;
        if (reg.load_plugin(ref_so, ord++) != RAD_OK) return false;
        if (fs::exists(qnt_so) && reg.load_plugin(qnt_so, ord++) != RAD_OK) return false;

        const fs::path adir = fs::path(home) / "architectures";
        if (fs::exists(adir)) {
            int aord = 10;
            for (const auto& ent : fs::directory_iterator(adir)) {
                if (ent.path().extension() == ".so")
                    (void)reg.load_plugin(ent.path().string(), aord++);
            }
        }
        if (reg.check_complete() < 0) return false;
        reg.set_device_fact("device.p2p", 1);
        ok = true;
        return true;
    }

    const Plugin* arch_plugin(const std::string& stem) const {
        for (const Plugin& p : reg.plugins())
            if (p.kind == RAD_PLUGIN_ARCH && (p.file == stem || p.name == stem)) return &p;
        return nullptr;
    }
};

struct CompiledRecipe {
    Recipe recipe;
    std::deque<CompiledRule> rules;

    bool load_text(const std::string& text, const std::string& origin, const Registry& reg,
                   std::string* why) {
        setenv("CALIB", "/tmp", 0);
        setenv("EXPCALIB", "/tmp", 0);
        if (recipe.add_text(text, origin, why) < 0) return false;
        for (const RecipeRule& r : recipe.rules()) {
            rules.emplace_back();
            if (rules.back().build(r, reg, why) < 0) return false;
        }
        return true;
    }

    bool load_file(const std::string& rel_name, const Registry& reg, std::string* why) {
        const std::string full = std::string(RAD_MATRIX_RECIPES) + "/" + rel_name;
        const std::string txt = read_file_text(full);
        if (txt.empty()) {
            if (why) *why = "could not read recipe " + full;
            return false;
        }
        return load_text(txt, full, reg, why);
    }

    bool encoding_for(const std::string& name, uint32_t default_dt, uint32_t rank,
                      const int64_t* shape, RadEncoding* out) const {
        const RecipeRule* mr = recipe.match(name);
        if (!mr) {
            *out = rad_enc_plain(default_dt);
            return true;
        }
        for (const CompiledRule& cr : rules) {
            if (cr.rule != mr) continue;
            RadQuantWeight qw{};
            qw.name = name.c_str();
            qw.rank = rank;
            for (uint32_t i = 0; i < RAD_MAX_RANK; ++i) qw.shape[i] = shape[i];
            int64_t rows = 1, cols = 1;
            if (rank >= 2) {
                for (uint32_t i = 0; i + 1 < rank; ++i) rows *= shape[i];
                cols = shape[rank - 1];
            } else if (rank == 1) {
                rows = 1;
                cols = shape[0];
            }
            qw.rows = rows;
            qw.cols = cols;
            const int st = cr.q->encoding(cr.params.data(), (int)cr.params.size(), &qw, out);
            if (st == RAD_OK) return true;
            *out = rad_enc_plain(default_dt);
            return true;
        }
        *out = rad_enc_plain(default_dt);
        return true;
    }
};

struct ShapeInfo {
    uint32_t dtype = RAD_BF16;
    uint32_t rank = 2;
    int64_t shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
};

/* Run real Builder + arch_declare with authentic recipe encodings and check zero device misses. */
void check_declare_case(BackendEnv& env, const std::string& case_name,
                        const std::string& arch_stem, MetaKV mk, const CompiledRecipe& cr,
                        uint32_t kv_dtype, int tp, int max_spec = 0, int64_t max_tok = 2048) {
    const Plugin* ap = env.arch_plugin(arch_stem);
    if (!ap || !ap->arch_declare) {
        ::radtest::fail(__FILE__, __LINE__,
                        env.lib_stem + " / " + case_name + ": arch plugin '" + arch_stem + "' not loaded");
        return;
    }
    const RadModelMeta* meta = mk.meta();

    RadBuildCtx c2{};
    c2.rank = 0;
    c2.world_size = tp;
    c2.max_tok = max_tok;
    c2.max_seqs = 8;
    c2.max_ctx = 32768;
    c2.max_spec = max_spec;
    c2.kv_dtype = kv_dtype;
    c2.max_enc_patches = 4096;

    Builder b2(env.reg, *meta, c2);
    b2.set_instances(false);
    b2.set_allow_unsized_sources(true);
    b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
        if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
        if (!cr.recipe.match(name)) return RAD_E_NOTFOUND;
        const int64_t dummy_shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
        cr.encoding_for(name, RAD_BF16, 2, dummy_shape, &out->enc);
        out->rank = 0;
        return RAD_OK;
    });

    const int rc = ap->arch_declare(&b2, meta, &c2);
    const int frc = rc == RAD_OK ? b2.finish() : rc;
    const auto misses = b2.program().device_holes(/*host_backend=*/false);

    if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
        std::ostringstream os;
        os << "[" << env.lib_stem << "] " << case_name << " (arch=" << arch_stem
           << " tp=" << tp << " kv=" << (kv_dtype == RAD_I8 ? "i8" : "bf16") << "): ";
        if (rc != RAD_OK) os << "declare=" << rad_strerror(rc) << " ";
        if (frc != RAD_OK && frc != rc) os << "finish=" << rad_strerror(frc) << " ";
        if (!b2.errors().empty()) os << "err='" << b2.errors().front() << "' ";
        if (!misses.empty()) {
            os << misses.size() << " device band(s) resolved to no kernel:";
            std::map<std::string, int> unique_ops;
            for (const auto* m : misses) unique_ops[m->op]++;
            os << " [ops:";
            for (const auto& [op, cnt] : unique_ops) os << " " << op << "(" << cnt << ")";
            os << "]";
            const size_t show = std::min<size_t>(misses.size(), 6);
            for (size_t i = 0; i < show; ++i) {
                const auto* m = misses[i];
                os << "\n    " << m->line();
            }
        }
        ::radtest::fail(__FILE__, __LINE__, os.str());
    }
}

/* ================================================================== realistic model metadata */

MetaKV qwen4_35b_a3b_meta(bool with_df2) {
    RadModelMeta m{};
    m.arch_id     = "qwen4exp";
    m.name        = "matrix-qwen4-35b-a3b";
    m.quant       = "";
    m.n_layers    = 4;
    m.n_embd      = 2048;
    m.n_head      = 16;
    m.n_head_kv   = 2;
    m.head_dim    = 256;
    m.n_ff        = 512;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("full_attention_interval", "4")
      .set("hc_count", "4")
      .set("hc_lowrank", "256")
      .set("heads_per_ngram", "8")
      .set("hidden_act", "silu")
      .set("indexer_budget", "2048")
      .set("indexer_compress_ratio", "4")
      .set("indexer_head_dim", "128")
      .set("indexer_n_heads", "4")
      .set("layer_types", "linear_attention linear_attention linear_attention full_attention")
      .set("linear_conv_kernel_dim", "4")
      .set("linear_key_head_dim", "128")
      .set("linear_num_key_heads", "16")
      .set("linear_num_value_heads", "32")
      .set("linear_value_head_dim", "128")
      .set("make_ngram_vocab_size_divisible_by", "128")
      .set("moe_intermediate_size", "512")
      .set("mtp_num_hidden_layers", with_df2 ? "0" : "1")
      .set("ngram_size", "3")
      .set("ngram_vocab_size_base", "20000000")
      .set("num_experts", "256")
      .set("num_experts_per_tok", "8")
      .set("output_gate_type", "sigmoid")
      .set("partial_rotary_factor", "0.25")
      .set("ple_conv_kernel_size", "4")
      .set("ple_embed_dim", "2048")
      .set("ple_layer_ids", "1")
      .set("shared_expert_intermediate_size", "512")
      .set("split_ngram_parts", "128")
      .set("rope_parameters.partial_rotary_factor", "0.25")
      .set("eos_token_id", "248044");
    if (with_df2) {
        kv.set("draft.architectures", "DFlash2DraftModel")
          .set("draft.num_hidden_layers", "2")
          .set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "16")
          .set("draft.num_key_value_heads", "2")
          .set("draft.intermediate_size", "6144")
          .set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000000")
          .set("draft.vocab_size", "248320")
          .set("draft.dflash_config.target_layer_ids", "0 1 2 3")
          .set("draft.dflash_config.block_size", "8")
          .set("draft.dflash_config.mask_token_id", "248070")
          .set("draft.dflash_config.selector_rank", "64")
          .set("draft.dflash_config.selector_top_k", "8")
          .set("draft.dflash_config.conv_kernel_size", "2")
          .set("draft.dflash_config.conv_group_size", "16")
          .set("draft.sliding_window", "2048");
    }
    return kv;
}

MetaKV qwen35_27b_meta(bool with_df2, const char* quant = "fp8_e4m3") {
    RadModelMeta m{};
    m.arch_id     = "qwen35";
    m.name        = "matrix-qwen35-27b";
    m.quant       = quant;
    m.n_layers    = 4;
    m.n_embd      = 5120;
    m.n_head      = 24;
    m.n_head_kv   = 4;
    m.head_dim    = 256;
    m.n_ff        = 17408;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("qwen35.full_attention_interval", "4")
      .set("qwen35.rope.dimension_count", "64")
      .set("qwen35.ssm.state_size", "128")
      .set("qwen35.ssm.group_count", "16")
      .set("qwen35.ssm.time_step_rank", "48")
      .set("qwen35.ssm.inner_size", "6144")
      .set("qwen35.ssm.conv_kernel", "4");
    if (std::strcmp(quant, "w8a8_fwht128") == 0) {
        kv.set("quantization_config.quant_method", "w8a8")
          .set("quantization_config.fmt", "fwht128");
    }
    if (with_df2) {
        kv.set("draft.architectures", "DFlash2DraftModel")
          .set("draft.num_hidden_layers", "2")
          .set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "32")
          .set("draft.num_key_value_heads", "8")
          .set("draft.intermediate_size", "8192")
          .set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000000")
          .set("draft.vocab_size", "248320")
          .set("draft.dflash_config.target_layer_ids", "0 1 2 3")
          .set("draft.dflash_config.block_size", "8")
          .set("draft.dflash_config.mask_token_id", "248070")
          .set("draft.dflash_config.selector_rank", "64")
          .set("draft.dflash_config.selector_top_k", "8")
          .set("draft.dflash_config.conv_kernel_size", "2")
          .set("draft.dflash_config.conv_group_size", "16");
    }
    return kv;
}

MetaKV qwen35_35b_moe_meta(const char* quant = "fp8_e4m3") {
    RadModelMeta m{};
    m.arch_id       = "qwen35moe";
    m.name          = "matrix-qwen35-35b-a3b";
    m.quant         = quant;
    m.n_layers      = 4;
    m.n_embd        = 2048;
    m.n_head        = 16;
    m.n_head_kv     = 2;
    m.head_dim      = 256;
    m.n_ff          = 512;
    m.n_expert      = 256;
    m.n_expert_used = 8;
    m.n_vocab       = 248320;
    m.n_ctx_train   = 262144;
    m.rms_eps       = 1e-6f;
    m.rope_theta    = 1e7f;
    m.rope_scale    = 1.0f;
    MetaKV kv(m);
    kv.set("qwen35.full_attention_interval", "4")
      .set("qwen35.rope.dimension_count", "64")
      .set("qwen35.ssm.state_size", "128")
      .set("qwen35.ssm.group_count", "16")
      .set("qwen35.ssm.time_step_rank", "32")
      .set("qwen35.ssm.inner_size", "4096")
      .set("qwen35.ssm.conv_kernel", "4")
      .set("shared_expert_intermediate_size", "512");
    if (std::strcmp(quant, "w8a8_fwht128") == 0) {
        kv.set("quantization_config.quant_method", "w8a8")
          .set("quantization_config.fmt", "fwht128");
    }
    return kv;
}

MetaKV gemma4_26b_moe_meta() {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "matrix-gemma4-26b-a4b";
    m.quant       = "";
    m.n_layers    = 6;
    m.n_embd      = 2816;
    m.n_head      = 16;
    m.n_head_kv   = 8;
    m.head_dim    = 256;
    m.n_ff        = 2176; /* padded to 128-col blocks for IQ8R trunk */
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("layer_types",
           "sliding_attention sliding_attention sliding_attention "
           "sliding_attention sliding_attention full_attention")
      .set("sliding_window", "1024")
      .set("global_head_dim", "512")
      .set("num_global_key_value_heads", "2")
      .set("rope_parameters.sliding_attention.rope_theta", "10000")
      .set("rope_parameters.sliding_attention.rope_type", "default")
      .set("rope_parameters.full_attention.rope_theta", "1000000")
      .set("rope_parameters.full_attention.rope_type", "proportional")
      .set("rope_parameters.full_attention.partial_rotary_factor", "0.25")
      .set("num_kv_shared_layers", "0")
      .set("final_logit_softcapping", "30")
      .set("full_attention_interval", "6")
      .set("attention_k_eq_v", "1")
      .set("enable_moe_block", "1")
      .set("num_experts", "128")
      .set("top_k_experts", "8")
      .set("moe_intermediate_size", "704")
      .set("hidden_activation", "gelu_pytorch_tanh");
    return kv;
}

MetaKV gemma4_31b_meta(const char* quant = "bf16", bool compressed = false) {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "matrix-gemma4-31b";
    m.quant       = quant;
    m.n_layers    = 6;
    m.n_embd      = 5376;
    m.n_head      = 32;
    m.n_head_kv   = 16;
    m.head_dim    = 256;
    m.n_ff        = 21504;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("sliding_window", "1024")
      .set("global_head_dim", "512")
      .set("num_global_key_value_heads", "4")
      .set("rope_parameters.sliding_attention.rope_theta", "10000")
      .set("rope_parameters.full_attention.rope_theta", "1000000")
      .set("rope_parameters.full_attention.partial_rotary_factor", "0.25")
      .set("num_kv_shared_layers", "0")
      .set("final_logit_softcapping", "30")
      .set("full_attention_interval", "6")
      .set("attention_k_eq_v", "1")
      .set("hidden_activation", "gelu_pytorch_tanh");
    if (compressed) kv.set("quantization_config.quant_method", "compressed-tensors");
    return kv;
}

MetaKV ernie55_meta() {
    RadModelMeta m{};
    m.arch_id     = "ernie55";
    m.name        = "matrix-ernie55";
    m.quant       = "";
    m.n_layers    = 43;
    m.n_embd      = 4096;
    m.n_vocab     = 201216;
    m.rms_eps     = 1e-6f;
    MetaKV kv(m);
    kv.set("hc_mult", "4")
      .set("n_routed_experts", "512")
      .set("num_experts_per_tok", "10")
      .set("moe_latent_size", "2048")
      .set("first_k_dense_replace", "1")
      .set("index_topk", "2048")
      .set("sliding_window", "128");
    return kv;
}

MetaKV nemochonk_meta() {
    RadModelMeta m{};
    m.arch_id     = "mistrallarge5";
    m.name        = "matrix-nemochonk-nano";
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
    MetaKV kv(m);
    kv.set("hybrid_layer_pattern", "M-M*EMEM-")
      .set("layer_naming_convention", "megatron")
      .set("tied_embeddings", "0")
      .set("nope", "nope")
      .set("ffn_type", "squared_relu")
      .set("squared_relu_tanh_clamp_scale", "16")
      .set("unemb_logits_in_fp32", "1")
      .set("ssmax_scaling", "0")
      .set("lerope", "0")
      .set("dsa.topk", "2048")
      .set("dsa.n_heads", "4")
      .set("dsa.head_dim", "128")
      .set("dsa.rope_head_dim", "0")
      .set("dsa.match_nope", "1")
      .set("dsa.ssmax_scaling", "0")
      .set("dsa.norm_eps", "1e-6")
      .set("dsa.sharing", "off off off full off off off off off")
      .set("dsa.fp8_indexer", "1")
      .set("dsa.fp8_kv_cache", "1")
      .set("moe.expert_parallel", "1")
      .set("moe.route_every_n", "1")
      .set("moe.first_k_dense_replace", "0")
      .set("moe.num_experts", "512")
      .set("moe.num_experts_per_tok", "10")
      .set("moe.num_expert_groups", "1")
      .set("moe.num_expert_groups_per_tok", "1")
      .set("moe.routed_scale", "3.16")
      .set("moe.expert_hidden_dim", "4096")
      .set("moe.num_shared_experts", "1")
      .set("moe.expert_latent_dim", "768")
      .set("moe.expert_latent_rms_norm", "1")
      .set("moe.shortcut_moe_pos1", "1")
      .set("moe.experts_fake_quant", "mxfp4")
      .set("moe.renorm_strategy", "NORMALIZED_SIGMOID")
      .set("moe.use_load_balancing_bias", "1")
      .set("moe.router_bias_space", "score")
      .set("gdp.n_qk_heads", "24")
      .set("gdp.n_v_heads", "24")
      .set("gdp.qk_head_dim", "128")
      .set("gdp.v_head_dim", "64")
      .set("gdp.conv_kernel_size", "4")
      .set("gdp.output_gate", "mamba2")
      .set("gdp.decay.activation", "softplus")
      .set("gdp.num_householder", "3")
      .set("residual.wide_residual.num_residuals", "3")
      .set("residual.wide_residual.wide_embedding", "0")
      .set("residual.wide_residual.write_init_scale", "0.01")
      .set("residual.wide_residual.retention.init", "0.999")
      .set("residual.wide_residual.retention.max_forget", "0.1")
      .set("mtp.n_layers", "1")
      .set("mtp.depth", "3");
    return kv;
}

const char* kQwen35Iq8rRecipe =
    "dflash.draft_head.weight      rtn codes=u2 zero=u8 group=128 scale=f16\n"
    "dflash.fc.weight              rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.attn_q.weight    rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.attn_k.weight    rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.attn_v.weight    rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.attn_output.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.ffn_gate_up.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.ffn_down.weight  rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_qg.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_k.weight           rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_v.weight           rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_output.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ssm_in*.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ssm_out.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_down.weight         rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up_shexp.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_down_shexp.weight   rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up_exps.*.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_down_exps.*.weight  rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "output.weight                 rtn codes=i8 group=128 scale=bf16 clamp=sym\n";

const char* kQwen35IqrV4MoeRecipe =
    "blk.*.attn_qg.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_k.weight           rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_v.weight           rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_output.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ssm_in*.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ssm_out.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up_shexp.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_down_shexp.weight   rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up_exps.*.weight gptq codes=u4 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128\n"
    "blk.*.ffn_down_exps.*.weight  gptq table=w4nl group=64 scale=fp8_e4m3 scale2=f32 block2=*x* scale2_value=0.0001220703125 transform=fwht128\n"
    "output.weight                 rtn codes=i8 group=128 scale=bf16 clamp=sym\n";

const char* kQwen4PlainAuxRecipe =
    "blk.*.qsa_qk.weight           cast dtype=bf16\n";

const char* kNemochonkNativeRecipe =
    "blk.*.ffn_down.weight           cast dtype=bf16\n"
    "blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
    "blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n";

}  /* namespace */

TEST(declare_matrix_qwen4_35b_a3b) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    for (const std::string& lib : libs) {
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe iqr_v4, iq5r, iq8r;
        REQUIRE(iqr_v4.load_file("qwen4-35b-a3b-df2.recipe", env.reg, &why));
        REQUIRE(iqr_v4.load_file("qwen4-35b-a3b-iqr-v4.recipe", env.reg, &why));
        REQUIRE(iqr_v4.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));
        REQUIRE(iq5r.load_file("qwen4-35b-a3b-iq5r-df2.recipe", env.reg, &why));
        REQUIRE(iq5r.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));
        REQUIRE(iq8r.load_file("qwen4-35b-a3b-df2.recipe", env.reg, &why));
        REQUIRE(iq8r.load_file("qwen4-35b-a3b-iq8r.recipe", env.reg, &why));
        REQUIRE(iq8r.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));

        for (uint32_t kv : { (uint32_t)RAD_BF16, (uint32_t)RAD_I8 }) {
            for (int tp : { 1, 2 }) {
                check_declare_case(env, "qwen4-35b-a3b-iqr-v4-df2", "qwen4exp_fp8",
                                   qwen4_35b_a3b_meta(true), iqr_v4, kv, tp, /*max_spec=*/7);
                check_declare_case(env, "qwen4-35b-a3b-iq5r-df2", "qwen4exp_fp8",
                                   qwen4_35b_a3b_meta(true), iq5r, kv, tp, /*max_spec=*/7);
                check_declare_case(env, "qwen4-35b-a3b-iq8r-df2", "qwen4exp_fp8",
                                   qwen4_35b_a3b_meta(true), iq8r, kv, tp, /*max_spec=*/7);
            }
            check_declare_case(env, "qwen4-35b-a3b-iqr-v4-mtp", "qwen4exp_fp8",
                               qwen4_35b_a3b_meta(false), iqr_v4, kv, 1, /*max_spec=*/3);
        }
    }
}

TEST(declare_matrix_qwen35_dense_and_moe) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    for (const std::string& lib : libs) {
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe iq8r, iqr_dense, iqr_moe;
        REQUIRE(iq8r.load_text(kQwen35Iq8rRecipe, "inline:q35-iq8r", env.reg, &why));
        REQUIRE(iqr_dense.load_file("q38-27b-iq4r-v4.recipe", env.reg, &why));
        REQUIRE(iqr_dense.load_text(
            "blk.*.ssm_in_ba.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
            "output.weight          rtn codes=i8 group=128 scale=bf16 clamp=sym\n",
            "inline:q35-iq4r-aux", env.reg, &why));
        REQUIRE(iqr_moe.load_text(kQwen35IqrV4MoeRecipe, "inline:q35-iqr-v4", env.reg, &why));

        for (uint32_t kv : { (uint32_t)RAD_BF16, (uint32_t)RAD_I8 }) {
            for (int tp : { 1, 2 }) {
                check_declare_case(env, "qwen35-27b-iq8r-df2", "qwen35_fp8",
                                   qwen35_27b_meta(true, "w8a8_fwht128"), iq8r, kv, tp, /*max_spec=*/7);
                check_declare_case(env, "qwen35-27b-iq4r-v4", "qwen35_fp8",
                                   qwen35_27b_meta(false, "w8a8_fwht128"), iqr_dense, kv, tp);
            }
            check_declare_case(env, "qwen35-35b-moe-iqr-v4", "qwen35_fp8",
                               qwen35_35b_moe_meta("w8a8_fwht128"), iqr_moe, kv, 1);
            check_declare_case(env, "qwen35-35b-moe-iq8r", "qwen35_fp8",
                               qwen35_35b_moe_meta("w8a8_fwht128"), iq8r, kv, 1);
        }
    }
}

TEST(declare_matrix_gemma4) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    for (const std::string& lib : libs) {
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe empty_r, gem4_i8g, gem4_moe_iq8r;
        REQUIRE(gem4_i8g.load_file("gemma4-12b-i8g.recipe", env.reg, &why));
        REQUIRE(gem4_moe_iq8r.load_file("gemma4-26b-a4b-iq8r-v4-i8e.recipe", env.reg, &why));

        for (uint32_t kv : { (uint32_t)RAD_BF16, (uint32_t)RAD_I8 }) {
            check_declare_case(env, "gemma4-31b-bf16", "gemma4_bf16",
                               gemma4_31b_meta("bf16"), empty_r, kv, 1);
            check_declare_case(env, "gemma4-31b-i8g", "gemma4_bf16",
                               gemma4_31b_meta("", true), gem4_i8g, kv, 1);
            check_declare_case(env, "gemma4-26b-moe-iq8r", "gemma4",
                               gemma4_26b_moe_meta(), gem4_moe_iq8r, kv, 1);
        }
    }
}

TEST(declare_matrix_ernie55_and_nemochonk) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    const bool audit_all = std::getenv("RAD_DECLARE_MATRIX_ALL_ARCHS") != nullptr;
    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && !audit_all) continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe ernie_iq8r, ernie_iqr, chonk_native, chonk_iq8r, chonk_iq8r_head;
        REQUIRE(ernie_iq8r.load_file("ernie55-iq8r.recipe", env.reg, &why));
        REQUIRE(ernie_iq8r.load_text(
            "blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:ernie55-native-mxfp4", env.reg, &why));
        REQUIRE(ernie_iqr.load_file("ernie55-iqr-v4.recipe", env.reg, &why));
        REQUIRE(chonk_native.load_text(kNemochonkNativeRecipe, "inline:chonk-native", env.reg, &why));
        REQUIRE(chonk_iq8r.load_file("nemochonk-nano-iq8r.recipe", env.reg, &why));
        REQUIRE(chonk_iq8r.load_text(
            "blk.*.ffn_latent_out.weight    cast dtype=bf16\n"
            "blk.*.ffn_down_shexp.weight    cast dtype=bf16\n"
            "blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:chonk-mxfp4", env.reg, &why));
        REQUIRE(chonk_iq8r_head.load_file("nemochonk-nano-iq8r-head.recipe", env.reg, &why));
        REQUIRE(chonk_iq8r_head.load_text(
            "blk.*.ffn_gate_up_exps.*.weight     rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight        rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "mtp.blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "mtp.blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:chonk-head-mxfp4", env.reg, &why));

        check_declare_case(env, "ernie55-iq8r-mxfp4", "ernie55",
                           ernie55_meta(), ernie_iq8r, RAD_BF16, 1);
        check_declare_case(env, "ernie55-iqr-v4", "ernie55",
                           ernie55_meta(), ernie_iqr, RAD_BF16, 1);
        check_declare_case(env, "nemochonk-nano-native", "mistrallarge5",
                           nemochonk_meta(), chonk_native, RAD_BF16, 1);
        {
            MetaKV cm = nemochonk_meta();
            cm.set("quantization_config.quant_method", "w8a8")
              .set("quantization_config.fmt", "fwht128");
            check_declare_case(env, "nemochonk-nano-iq8r", "mistrallarge5",
                               cm, chonk_iq8r, RAD_BF16, 1);
            for (int tp : { 1, 2, 4 }) {
                check_declare_case(env, "nemochonk-nano-iq8r-head-mtp", "mistrallarge5",
                                   cm, chonk_iq8r_head, RAD_BF16, tp, /*max_spec=*/3);
                check_declare_case(env, "nemochonk-nano-iq8r-head-mtp-fp8kv", "mistrallarge5",
                                   cm, chonk_iq8r_head, RAD_F8E4M3, tp, /*max_spec=*/3);
            }
        }
    }
    if (tested == 0) SKIP("ernie55/mistrallarge5 device kernels are libr4d-only (set RAD_DECLARE_MATRIX_ALL_ARCHS=1 to audit other backends)");
}

/* ================================================================== runtime LoRA on the trunk */

namespace {

/* The engine's own order (core/build/startup.cpp): the targets set while the architecture
 * declares, then lora_declare over its finished graph, then finish(). With an adapter on q/k/v,
 * o_proj, out_proj and down_proj, the case fails if declare, lora_declare or finish refuses
 * anything, or if a device band is left without a kernel on this backend. Then, for each name in
 * `want` (the residual-writing projections: the gated attention's attn_output, the delta net's
 * ssm_out, the shared expert's or the dense MLP's down projection), at least one adapter site
 * over a weight of that name must take the rotated input (fwht128_input), and no plain gemm_nt
 * (the bf16 view this build removed) may read one. The q/k/v sites are only required to declare;
 * no site may sit in a drafter. */
void check_lora_case(BackendEnv& env, const std::string& case_name, const std::string& arch_stem,
                     MetaKV mk, const CompiledRecipe& cr, int tp, int max_spec,
                     const std::vector<std::string>& want) {
    const Plugin* ap = env.arch_plugin(arch_stem);
    REQUIRE(ap && ap->arch_declare);
    const RadModelMeta* meta = mk.meta();
    RadBuildCtx c2{};
    c2.rank = 0;
    c2.world_size = tp;
    c2.max_tok = 2048;
    c2.max_seqs = 8;
    c2.max_ctx = 32768;
    c2.max_spec = max_spec;
    c2.kv_dtype = RAD_I8;
    c2.max_enc_patches = 4096;
    Builder b(env.reg, *meta, c2);
    b.set_instances(false);
    b.set_allow_unsized_sources(true);
    b.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
        if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
        if (!cr.recipe.match(name)) return RAD_E_NOTFOUND;
        const int64_t dummy_shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
        cr.encoding_for(name, RAD_BF16, 2, dummy_shape, &out->enc);
        out->rank = 0;
        return RAD_OK;
    });
    LoraConfig cfg;
    cfg.max_loras = 1;
    cfg.max_rank = 32;
    LoraDeclare d;
    d.cfg = &cfg;
    d.targets = { "q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "down_proj" };
    std::vector<lora::Site> sites;
    d.sites_out = &sites;
    const std::string what = "[" + env.lib_stem + "] " + case_name + " tp=" + std::to_string(tp);
    b.set_lora_targets(&d.targets);
    int rc = ap->arch_declare(&b, meta, &c2);
    b.set_lora_targets(nullptr);
    if (rc == RAD_OK) rc = lora_declare(b, d);
    const int frc = rc == RAD_OK ? b.finish() : rc;
    const auto misses = b.program().device_holes(/*host_backend=*/false);
    if (rc != RAD_OK || frc != RAD_OK || !misses.empty()) {
        std::ostringstream os;
        os << what << ": declare " << rad_strerror(rc) << ", finish " << rad_strerror(frc) << ", "
           << misses.size() << " device band(s) with no kernel";
        for (const auto& e : b.errors()) os << "\n    " << e;
        for (size_t i = 0; i < std::min<size_t>(misses.size(), 6); ++i)
            os << "\n    " << misses[i]->line();
        ::radtest::fail(__FILE__, __LINE__, os.str());
        return;
    }
    const Program& P = b.program();
    for (const std::string& w : want) {
        int rotated = 0, plain = 0;
        for (const lora::Site& s : sites)
            if (s.weight.find(w) != std::string::npos) rotated += s.fwht128_input ? 1 : 0;
        for (const OpInfo& op : P.ops) {
            if (op.op != "gemm_nt" || op.weights.empty()) continue;
            for (rad_weight h : op.weights)
                if (h && h < P.weights.size() && P.weights[h].name.find(w) != std::string::npos)
                    ++plain;
        }
        if (rotated == 0 || plain != 0)
            ::radtest::fail(__FILE__, __LINE__,
                            what + ": '" + w + "': " + std::to_string(rotated) +
                                " rotated adapter site(s), " + std::to_string(plain) +
                                " plain gemm_nt reader(s)");
    }
    /* The drafter's weights are never the trunk's modules. */
    for (const lora::Site& s : sites)
        if (s.weight.rfind("dflash", 0) == 0 || s.weight.find("mtp") != std::string::npos)
            ::radtest::fail(__FILE__, __LINE__, what + ": drafter weight '" + s.weight +
                                                    "' carries an adapter");
}

}  /* namespace */

/* Over every GPU kernel library found (libr4d, libr3d, libhalo; skipped when none is built). */
TEST(declare_matrix_runtime_lora_on_rotated_int8_trunks) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());
    for (const std::string& lib : libs) {
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe q4, q35, q35moe;
        REQUIRE(q4.load_file("qwen4-35b-a3b-df2.recipe", env.reg, &why));
        REQUIRE(q4.load_file("qwen4-35b-a3b-iqr-v4.recipe", env.reg, &why));
        REQUIRE(q4.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));
        REQUIRE(q35.load_text(kQwen35Iq8rRecipe, "inline:q35-iq8r", env.reg, &why));
        REQUIRE(q35moe.load_text(kQwen35IqrV4MoeRecipe, "inline:q35-iqr-v4", env.reg, &why));
        for (int tp : { 1, 2 }) {
            check_lora_case(env, "qwen4-35b-a3b-iqr-v4-df2", "qwen4exp_fp8",
                            qwen4_35b_a3b_meta(true), q4, tp, 7,
                            { "attn_output", "ssm_out", "ffn_down_shexp" });
            check_lora_case(env, "qwen35-27b-iq8r-df2", "qwen35_fp8",
                            qwen35_27b_meta(true, "w8a8_fwht128"), q35, tp, 7,
                            { "attn_output", "ssm_out", "ffn_down" });
        }
        check_lora_case(env, "qwen35-35b-moe-iqr-v4", "qwen35_fp8",
                        qwen35_35b_moe_meta("w8a8_fwht128"), q35moe, 1, 0,
                        { "attn_output", "ssm_out", "ffn_down_shexp" });
    }
}

RAD_TEST_MAIN()
