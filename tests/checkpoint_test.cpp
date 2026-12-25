/* checkpoint_test.cpp -- a checkpoint as a source of logical weights (core/format/checkpoint.h).
 *
 * rad-convert and the loader (which serves a trivial checkpoint directly) both go through
 * ckpt_resolve: which tensors make a declared weight, their encoding, and its rows. A wrong answer
 * yields a model that loads but computes wrongly (an expert that is the whole stack, a scale
 * applied to the next piece's rows), so each case builds one real-world layout small and reads it
 * back.
 */
#include "rad_test.h"
#include "gguf_writer.h"
#include "build/rad_build.h"
#include "format/checkpoint.h"
#include "format/encoding.h"
#include "format/recipe.h"
#include "../libquant/lq_ggml_planes.h"
#include "../libquant/lq_ggml_dequant.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <tuple>
#include <unordered_set>
#include <vector>

using namespace rad;

namespace {

struct T {
    std::string name, dtype;          /* safetensors spelling: BF16, F32, F8_E4M3 */
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

/* A new empty directory under the test's temporary directory, so no checkpoint holds a file
 * another case wrote. */
std::string fresh_dir() { return radtest::make_tmp_dir("ckpt"); }

/* One safetensors file holding `ts`, in order, with `metadata` (a JSON object) if given. */
void write_shard(const std::string& path, const std::vector<T>& ts,
                 const std::string& metadata = "") {
    std::string hdr = "{";
    if (!metadata.empty()) hdr += "\"__metadata__\":" + metadata + (ts.empty() ? "" : ",");
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        std::string shape;
        for (size_t k = 0; k < ts[i].shape.size(); ++k)
            shape += (k ? "," : "") + std::to_string(ts[i].shape[k]);
        hdr += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype +
               "\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(off) + "," +
               std::to_string(off + ts[i].bytes.size()) + "]}";
        off += ts[i].bytes.size();
    }
    hdr += "}";
    while (hdr.size() % 8) hdr += ' ';
    FILE* f = std::fopen(path.c_str(), "wb");
    const uint64_t n = hdr.size();
    std::fwrite(&n, 8, 1, f);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    for (const T& t : ts)
        if (!t.bytes.empty()) std::fwrite(t.bytes.data(), 1, t.bytes.size(), f);
    std::fclose(f);
}

/* One model.safetensors and a config.json in a fresh directory. */
std::string write_checkpoint(const std::vector<T>& ts, const std::string& config) {
    const std::string dir = fresh_dir();
    write_shard(dir + "/model.safetensors", ts);
    write_file(dir + "/config.json", config);
    return dir;
}

/* Element i is tag + (i % 64), exact in bf16, so a value identifies its tensor and position. */
T bf16(const std::string& name, std::vector<int64_t> shape, float tag) {
    T t{ name, "BF16", shape, {} };
    int64_t n = 1;
    for (int64_t s : shape) n *= s;
    t.bytes.resize((size_t)n * 2);
    for (int64_t i = 0; i < n; ++i) rad_store_f32(t.bytes.data(), RAD_BF16, i, tag + (float)(i % 64));
    return t;
}

T cache_scale_f32(const std::string& name, float value) {
    T t{ name, "F32", {1}, std::vector<uint8_t>(4) };
    std::memcpy(t.bytes.data(), &value, sizeof value);
    return t;
}

T fp8(const std::string& name, std::vector<int64_t> shape) {
    T t{ name, "F8_E4M3", shape, {} };
    int64_t n = 1;
    for (int64_t s : shape) n *= s;
    t.bytes.resize((size_t)n);
    for (int64_t i = 0; i < n; ++i) rad_store_f32(t.bytes.data(), RAD_F8E4M3, i, (float)(i % 7) - 3.0f);
    return t;
}

RadNameMap map(const char* declared, int mode, std::vector<const char*> src,
               std::vector<int> index = {}, int concat_dim = 0) {
    RadNameMap m{};
    m.declared = declared;
    m.mode = mode;
    m.n_src = (int)src.size();
    m.concat_dim = concat_dim;
    for (int i = 0; i < 8; ++i) m.src_index[i] = -1;
    for (size_t i = 0; i < src.size(); ++i) m.src[i] = src[i];
    for (size_t i = 0; i < index.size(); ++i) m.src_index[i] = index[i];
    return m;
}

const char* kConfig =
    "{\"model_type\":\"qwen3_5\",\"hidden_size\":256,\"num_hidden_layers\":2,"
    "\"quantization_config\":{\"quant_method\":\"fp8\",\"fmt\":\"e4m3\","
    "\"weight_block_size\":[128,128]}}";

/* Writes a one-shard checkpoint with `config` and opens it into `ck`. */
int open_ck(Checkpoint& ck, const std::vector<T>& ts, const std::string& config = kConfig) {
    return ck.open(write_checkpoint(ts, config));
}

/* Resolves one mapped weight into `w`, returning ckpt_resolve's status. */
int resolve_one(Checkpoint& ck, const RadNameMap& m, CkptWeight* w,
                std::string* why = nullptr, bool optional = false) {
    Program prog;
    prog.name_map.push_back(m);
    std::string local_why;
    return ckpt_resolve(ck, prog, m.declared, optional, w, why ? why : &local_why);
}

int resolve_one(Checkpoint& ck, const char* declared, const char* src, CkptWeight* w,
                std::string* why = nullptr) {
    return resolve_one(ck, map(declared, RAD_MAP_COPY, { src }), w, why);
}

/* Checks that resolving `name` fails (and, when given, with `want_rc` and `needle` in `why`). */
void expect_resolve_fail(Checkpoint& ck, const Program& prog, const char* name,
                         const char* needle = nullptr, int want_rc = 0, bool optional = false) {
    CkptWeight w;
    std::string why;
    const int rc = ckpt_resolve(ck, prog, name, optional, &w, &why);
    if (want_rc != 0) CHECK_EQ(rc, want_rc);
    else              CHECK(rc < 0);
    if (needle) CHECK(has(why, needle));
}

void expect_resolve_fail(Checkpoint& ck, const RadNameMap& m,
                         const char* needle = nullptr, int want_rc = 0, bool optional = false) {
    Program prog;
    prog.name_map.push_back(m);
    expect_resolve_fail(ck, prog, m.declared, needle, want_rc, optional);
}

}  /* namespace */

TEST(the_metadata_names_the_architecture_and_the_quantisation) {
    const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) }, kConfig);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("qwen35"));
    CHECK_EQ(ck.meta().quant, std::string("fp8_e4m3"));
    CHECK_EQ(ck.meta().m.n_embd, (int64_t)256);
    CHECK_EQ(ck.fp8_block_rows(), (int64_t)128);
    CHECK_EQ(ck.dir(), dir);
}

/* Qwen4 MoE (Qwen4-35B-A3B, `model_type: qwen4_moe`) is served by the qwen4exp plugins: the same
 * architecture as Qwen4-Exp at other widths. */
TEST(a_qwen4_moe_checkpoint_is_the_qwen4exp_architecture) {
    const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"qwen4_moe_text\","
        "\"hidden_size\":2048,\"num_hidden_layers\":40}}");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("qwen4exp"));
    CHECK_EQ(ck.meta().m.n_embd, (int64_t)2048);
    CHECK_EQ(ck.meta().m.n_layers, (int64_t)40);
}

/* DeepSeek-V4.1 (`model_type: deepseek_v41`) strips underscores to `deepseekv41` and is served by
 * the `deepseek41` plugin. */
TEST(a_deepseek_v41_checkpoint_is_the_deepseek41_architecture) {
    const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"deepseek_v41\",\"text_config\":{\"model_type\":\"deepseek_v41_text\","
        "\"hidden_size\":5120,\"num_hidden_layers\":40}}");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("deepseek41"));
    CHECK_EQ(ck.meta().m.n_embd, (int64_t)5120);
    CHECK_EQ(ck.meta().m.n_layers, (int64_t)40);
}

/* The release's tokenizer-compat/ directory is the tokenizer when nothing sits beside the weights,
 * and a tokenizer.json beside them still wins (the case from Radiance PR #802). */
TEST(a_qwen4_moe_checkpoint_reads_the_releases_compat_tokenizer) {
    const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"hidden_size\":2048,"
        "\"num_hidden_layers\":40}}");
    const std::string compat = dir + "/tokenizer-compat";
    REQUIRE(std::filesystem::create_directory(compat));
    write_file(compat + "/tokenizer.json", "{}");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK_EQ(ck.tok_dir(), compat);
    write_file(dir + "/tokenizer.json", "{}");
    Checkpoint root;
    REQUIRE_EQ(root.open(dir), RAD_OK);
    CHECK_EQ(root.tok_dir(), dir);
}

/* The index is checkpoint-supplied data like the tensors, and its weight_map values are paths:
 * a poisoned one must not lead the loader to open files outside the model dir as the serving
 * user. */
TEST(a_poisoned_index_cannot_lead_the_shard_list_out_of_the_model_dir) {
    auto dir_with_index = [](const char* shard) -> std::string {
        const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) }, kConfig);
        const std::string idx = std::string("{\"metadata\":{\"total_size\":8},\"weight_map\":"
                                            "{\"x\":\"") + shard + "\"}}";
        /* No REQUIRE in here: its failure spelling returns void, and this lambda returns a
         * directory. A null FILE* just fails to write, and every caller checks the open. */
        std::FILE* f = std::fopen((dir + "/model.safetensors.index.json").c_str(), "wb");
        if (f != nullptr) {
            std::fwrite(idx.data(), 1, idx.size(), f);
            std::fclose(f);
        }
        return dir;
    };
    /* The honest index still reads: the name is the real shard's own. */
    Checkpoint ok;
    CHECK_EQ(ok.open(dir_with_index("model.safetensors")), RAD_OK);
    for (const char* bad : { "../../../../etc/passwd", "/etc/passwd", "..", "a/..", "./x", "" }) {
        Checkpoint ck;
        CHECK(ck.open(dir_with_index(bad)) < 0);
    }
}

/* A Hugging Face cache snapshot is a directory of symbolic links into the cache's blob store,
 * which lies outside it. The shard's name is under the model directory; where its link points is
 * the operator's layout, and the loader follows it. */
TEST(a_shard_that_is_a_link_out_of_the_model_dir_opens) {
    const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) }, kConfig);
    const std::string blob = dir + ".blob";
    REQUIRE(std::rename((dir + "/model.safetensors").c_str(), blob.c_str()) == 0);
    REQUIRE(::symlink(blob.c_str(), (dir + "/model.safetensors").c_str()) == 0);
    Checkpoint ck;
    CHECK_EQ(ck.open(dir), RAD_OK);
    std::remove((dir + "/model.safetensors").c_str());
    std::remove(blob.c_str());
}

TEST(routed_expert_metadata_accepts_the_deepseek_and_glm_config_spellings) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x", {2, 2}, 0) },
        "{\"model_type\":\"glm5_next\",\"text_config\":{\"hidden_size\":4096,"
        "\"num_attention_heads\":64,\"head_dim\":0,\"n_routed_experts\":288,"
        "\"n_shared_experts\":1,\"num_experts_per_tok\":8}}"));
    CHECK_EQ(ck.meta().arch, std::string("glm5next"));
    CHECK_EQ(ck.meta().m.n_expert, (int64_t)288);
    CHECK_EQ(ck.meta().m.n_expert_shared, (int64_t)1);
    CHECK_EQ(ck.meta().m.n_expert_used, (int64_t)8);
    CHECK_EQ(ck.meta().m.head_dim, (int64_t)0);
}

/* Muse Glimmer: the underscore-stripped model_type is the architecture id, the trunk's config
 * lives under text_config (nested() reads it; the alias pass copies it to bare keys), and the
 * head_dim 128 is read, not derived (6656/32 would be 208). The free-form keys a plugin reads --
 * the layer schedule, the per-layer rotary bases, the family scalars -- flatten to strings under
 * their dotted config.json spellings, and vision_config stays unaliased under its full prefix. */
TEST(muse_glimmer_metadata_maps_the_trunk_and_keeps_the_family_keys) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"muse_glimmer\",\"architectures\":[\"MuseGlimmerForConditionalGeneration\"],"
        "\"image_token_id\":200092,\"video_token_id\":200091,"
        "\"text_config\":{\"hidden_size\":6656,\"num_hidden_layers\":52,"
        "\"num_attention_heads\":32,\"num_key_value_heads\":2,\"head_dim\":128,"
        "\"intermediate_size\":19968,\"vocab_size\":202048,\"rms_norm_eps\":1e-5,"
        "\"post_norm_eps\":1e-8,\"sliding_window\":2048,\"max_position_embeddings\":131072,"
        "\"qk_scale_factor\":3.87,\"output_multiplier\":0.19611613513818404,"
        "\"final_logit_softcapping\":20.0,"
        "\"rope_parameters\":{\"rope_theta\":500000.0,\"rope_type\":\"default\"},"
        "\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\","
        "\"full_attention\"],\"layer_rope_theta\":[500000.0,500000.0,500000.0,0]},"
        "\"vision_config\":{\"model_type\":\"muse_glimmer_vision\",\"hidden_size\":1536,"
        "\"num_hidden_layers\":50,\"patch_size\":14}}"));
    const MetaOwn& mo = ck.meta();
    const RadModelMeta& m = mo.m;
    CHECK_EQ(mo.arch, std::string("museglimmer"));
    CHECK_EQ(mo.quant, std::string(""));
    CHECK_EQ(mo.has("text_config.layer_rope_theta"), true);
    CHECK_EQ(m.n_embd, (int64_t)6656);
    CHECK_EQ(m.n_layers, (int64_t)52);
    CHECK_EQ(m.n_head, (int64_t)32);
    CHECK_EQ(m.n_head_kv, (int64_t)2);
    CHECK_EQ(m.head_dim, (int64_t)128);
    CHECK_EQ(m.n_ff, (int64_t)19968);
    CHECK_EQ(m.n_vocab, (int64_t)202048);
    CHECK_EQ(m.rms_eps, 1e-5f);
    CHECK_EQ(m.n_ctx_train, (int64_t)131072);
    CHECK_EQ(m.rope_theta, 500000.0);
    /* The plugin's free-form reads: the aliased bare spellings and the dotted originals agree,
     * and the layer arrays arrive as one space-separated string each. */
    CHECK_EQ(rad_meta_gets(&m, "layer_types", ""), std::string("sliding_attention sliding_attention "
                                                               "sliding_attention full_attention"));
    CHECK_EQ(rad_meta_gets(&m, "layer_rope_theta", ""), std::string("500000 500000 500000 0"));
    CHECK_EQ(rad_meta_geti(&m, "sliding_window", 0), (long long)2048);
    CHECK_EQ(rad_meta_getf(&m, "qk_scale_factor", 0.0), 3.87);
    CHECK_EQ(rad_meta_getf(&m, "post_norm_eps", 0.0), 1e-8);
    /* vision_config is never aliased: only the full prefix carries it. */
    CHECK_EQ(rad_meta_geti(&m, "vision_config.num_hidden_layers", -1), (long long)50);
    CHECK_EQ(rad_meta_geti(&m, "num_hidden_layers", -1), (long long)52);
    CHECK_EQ(rad_meta_gets(&m, "vision_config.model_type", ""), std::string("muse_glimmer_vision"));
}

/* The descriptor derives from quant_method and fmt whoever set them, including rad-convert's
 * --set: a bf16 checkpoint converted to block fp8 states that format and selects the fp8 plugin,
 * so the container never names one format and selects another's plugin. transformers' fp8 states
 * no fmt and is E4M3 (Qwen3.8-Flash-Next-FP8), so it is the same descriptor; another method
 * without a fmt is its name alone. */
TEST(the_descriptor_is_quant_method_and_fmt_whoever_set_them) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) },
                                             "{\"model_type\":\"qwen3_5\",\"hidden_size\":256}"));
    CHECK_EQ(ck.meta().quant, std::string());
    MetaOwn m = ck.meta();
    m.set("quantization_config.quant_method", "fp8");
    CHECK_EQ(quant_descriptor(m), std::string("fp8_e4m3"));
    m.set("quantization_config.fmt", "e4m3");
    CHECK_EQ(quant_descriptor(m), std::string("fp8_e4m3"));
    MetaOwn ct = ck.meta();
    ct.set("quantization_config.quant_method", "compressed-tensors");
    CHECK_EQ(quant_descriptor(ct), std::string("compressed-tensors"));
}

/* Google's bf16 E2B needs no `--set quantization_config.quant_method`: its per-layer embeddings
 * name the E form, which arch/gemma4 refuses and arch/gemma4_bf16 serves. */
TEST(a_gemma4_e2b_checkpoint_selects_the_bf16_plugin_on_its_own) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"gemma4\",\"text_config\":{\"hidden_size\":1536,"
        "\"intermediate_size\":6144,\"hidden_size_per_layer_input\":256,"
        "\"num_kv_shared_layers\":20,\"use_double_wide_mlp\":true}}"));
    CHECK_EQ(ck.meta().arch, std::string("gemma4"));
    CHECK_EQ(ck.meta().quant, std::string("compressed-tensors"));
}

/* E4B states shared KV layers without per-layer embeddings; either key selects the same plugin. */
TEST(a_gemma4_e4b_checkpoint_selects_the_bf16_plugin_on_its_own) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"gemma4\",\"text_config\":{\"hidden_size\":2560,"
        "\"intermediate_size\":10240,\"num_kv_shared_layers\":6,"
        "\"use_double_wide_mlp\":false}}"));
    CHECK_EQ(ck.meta().quant, std::string("compressed-tensors"));
    /* The rule is gemma4's: another architecture with the same key keeps its own descriptor. */
    Checkpoint ok;
    REQUIRE_OK(open_ck(ok, { bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"ltx2\",\"text_config\":{\"num_kv_shared_layers\":6}}"));
    CHECK_EQ(ok.meta().quant, std::string());
}

/* The 26B-A4B/31B shape declares neither key and keeps the bare descriptor arch/gemma4 owns. */
/* The loop checkpoint's model type is `inkling2_loop`; its architecture id is the plugin's, the
 * same id the release's `inkling2` checkpoints select. */
TEST(an_inkling2_loop_checkpoint_selects_the_inkling2_plugin) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"inkling2_loop\",\"hidden_size\":64,\"num_hidden_layers\":24}"));
    CHECK_EQ(ck.meta().arch, std::string("inkling2"));
}

/* A full-attention layer's K convolution is stored lag-major, static_w [k, C]: row `lag` multiplies
 * the input `lag` steps back. The importer reads it as causal_conv1d's [C, k] with the current tap
 * last, so w[c][j] = static_w[k - 1 - j][c]. Each element here encodes its own (lag, channel). */
TEST(an_inkling2_static_w_conv_is_its_conv1d_layout) {
    const int64_t k = 4, C = 3;
    T s{ "m.attn.k_sconv.static_w", "F32", { k, C }, std::vector<uint8_t>((size_t)(k * C * 4)) };
    for (int64_t lag = 0; lag < k; ++lag)
        for (int64_t c = 0; c < C; ++c) {
            const float v = (float)(10 * lag + c);
            std::memcpy(s.bytes.data() + (size_t)((lag * C + c) * 4), &v, 4);
        }
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { s },
        "{\"model_type\":\"inkling2_loop\",\"hidden_size\":64,\"num_hidden_layers\":24}"));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "kc", "m.attn.k_sconv.weight", &w, &why));
    CHECK_EQ(w.rows, C);
    CHECK_EQ(w.cols, k);
    std::vector<float> f((size_t)k);
    for (int64_t c = 0; c < C; ++c) {
        REQUIRE_EQ(ckpt_rows_f32(w, c, 1, f.data(), &why), RAD_OK);
        for (int64_t j = 0; j < k; ++j)
            CHECK_EQ(f[(size_t)j], (float)(10 * (k - 1 - j) + c));
    }
}

TEST(a_gemma4_31b_checkpoint_keeps_the_bare_descriptor) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"gemma4\",\"text_config\":{\"hidden_size\":5376,"
        "\"intermediate_size\":21504,\"num_hidden_layers\":62}}"));
    CHECK_EQ(ck.meta().arch, std::string("gemma4"));
    CHECK_EQ(ck.meta().quant, std::string());
}

TEST(a_plain_tensor_is_its_own_encoding_and_reads_back_as_itself) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("a.weight", { 4, 8 }, 1.0f) }, "{}"));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "a", "a.weight", &w, &why));
    CHECK(w.trivial);
    CHECK(rad_enc_is(&w.enc, "plain"));
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(w.rows, (int64_t)4);
    CHECK_EQ(w.cols, (int64_t)8);
    std::vector<float> f(8);
    REQUIRE_EQ(ckpt_rows_f32(w, 2, 1, f.data(), &why), RAD_OK);
    for (int j = 0; j < 8; ++j) CHECK_EQ(f[(size_t)j], 1.0f + (float)((16 + j) % 64));
    std::vector<uint8_t> raw(8 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 2, 1, raw.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(raw.data(), (const uint8_t*)ck.find("a.weight")->data + 32, 16), 0);
}

/* A single-file SDXL checkpoint (Stability's sgm layout) is read under the names its adapters use:
 * the UNet and CLIP ViT-L as they are, OpenCLIP bigG in transformers' names with its fused
 * in_proj split into q/k/v rows and its (in, out) text_projection transposed, the VAE decoder in
 * diffusers' names with up blocks counted the other way, a v_pred marker as the prediction type,
 * and bigG's dimensions as the model's. */
TEST(a_single_file_sdxl_checkpoint_is_read_in_its_adapters_names) {
    const std::string g = "conditioner.embedders.1.model.";
    T proj{ g + "text_projection", "F32", { 2, 3 }, {} };
    proj.bytes.resize(6 * 4);
    for (int i = 0; i < 6; ++i) rad_store_f32(proj.bytes.data(), RAD_F32, i, (float)i);
    const std::string dir = fresh_dir();
    const std::string file = dir + "/sdxl.safetensors";
    write_shard(file, {
        bf16("model.diffusion_model.label_emb.0.0.weight", { 2, 4 }, 1.0f),
        bf16("conditioner.embedders.0.transformer.text_model.final_layer_norm.weight", { 4 }, 2.0f),
        bf16(g + "transformer.resblocks.3.attn.in_proj_weight", { 6, 4 }, 0.0f),
        bf16(g + "transformer.resblocks.3.attn.in_proj_bias", { 6 }, 0.0f),
        bf16(g + "transformer.resblocks.3.mlp.c_fc.weight", { 8, 4 }, 3.0f),
        bf16(g + "transformer.resblocks.3.ln_2.bias", { 4 }, 4.0f),
        bf16(g + "ln_final.weight", { 4 }, 5.0f),
        bf16(g + "token_embedding.weight", { 16, 4 }, 0.0f),
        bf16(g + "transformer.resblocks.0.ln_1.weight", { 4 }, 0.0f),
        bf16(g + "transformer.resblocks.0.mlp.c_fc.weight", { 8, 4 }, 0.0f),
        bf16(g + "positional_embedding", { 77, 4 }, 6.0f),
        proj,
        bf16("first_stage_model.decoder.up.0.block.2.nin_shortcut.weight", { 4, 8, 1, 1 }, 7.0f),
        bf16("first_stage_model.decoder.up.3.upsample.conv.bias", { 4 }, 8.0f),
        bf16("first_stage_model.decoder.mid.attn_1.proj_out.weight", { 4, 4, 1, 1 }, 9.0f),
        bf16("first_stage_model.encoder.conv_in.weight", { 4, 3, 3, 3 }, 10.0f),
        T{ "v_pred", "F32", { 0 }, {} },
    });
    Checkpoint ck;
    REQUIRE_EQ(ck.open(file), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("sdxl"));
    REQUIRE(ck.meta().get("sdxl.prediction") != nullptr);
    CHECK_EQ(std::string(ck.meta().get("sdxl.prediction")), std::string("v"));
    /* The typed dimensions are bigG's: its width, vocabulary and feed-forward off its tensors,
     * its layers counted from 0 while they run on. */
    CHECK_EQ(ck.meta().m.n_embd, (int64_t)4);
    CHECK_EQ(ck.meta().m.n_vocab, (int64_t)16);
    CHECK_EQ(ck.meta().m.n_ff, (int64_t)8);
    CHECK_EQ(ck.meta().m.n_layers, (int64_t)1);
    CHECK(ck.find("model.diffusion_model.label_emb.0.0.weight") != nullptr);
    CHECK(ck.find("conditioner.embedders.0.transformer.text_model.final_layer_norm.weight") != nullptr);
    const std::string t = "conditioner.embedders.1.transformer.";
    const std::string l = t + "text_model.encoder.layers.3.";
    const SrcTensor* q = ck.find(l + "self_attn.q_proj.weight");
    const SrcTensor* v = ck.find(l + "self_attn.v_proj.weight");
    const SrcTensor* vb = ck.find(l + "self_attn.v_proj.bias");
    REQUIRE(q && v && vb);
    CHECK(q->shape == std::vector<int64_t>({ 2, 4 }));
    /* v is rows 4..5 of in_proj: elements 16..23, each its index (mod 64) in bf16. */
    CHECK_EQ(rad_load_f32(v->data, RAD_BF16, 0), 16.0f);
    CHECK_EQ(rad_load_f32(vb->data, RAD_BF16, 1), 5.0f);
    CHECK(ck.find(g + "transformer.resblocks.3.attn.in_proj_weight") == nullptr);
    CHECK(ck.find(l + "mlp.fc1.weight") != nullptr);
    CHECK(ck.find(l + "layer_norm2.bias") != nullptr);
    CHECK(ck.find(t + "text_model.final_layer_norm.weight") != nullptr);
    CHECK(ck.find(t + "text_model.embeddings.position_embedding.weight") != nullptr);
    const SrcTensor* p = ck.find(t + "text_projection.weight");
    REQUIRE(p != nullptr);
    CHECK(p->shape == std::vector<int64_t>({ 3, 2 }));
    /* P^T: element (j, i) is P(i, j) = 3 i + j. */
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 2; ++i)
            CHECK_EQ(rad_load_f32(p->data, RAD_F32, j * 2 + i), (float)(3 * i + j));
    CHECK(ck.find("vae.decoder.up_blocks.3.resnets.2.conv_shortcut.weight") != nullptr);
    CHECK(ck.find("vae.decoder.up_blocks.0.upsamplers.0.conv.bias") != nullptr);
    CHECK(ck.find("vae.decoder.mid_block.attentions.0.to_out.0.weight") != nullptr);
    CHECK(ck.find("first_stage_model.encoder.conv_in.weight") != nullptr);
}

/* Block-scaled FP8 is one weight of two planes; each value is its code times the scale of the
 * block containing it along both axes. */
TEST(block_fp8_is_the_codes_and_their_scale_plane) {
    const int64_t N = 256, K = 384;
    T s = bf16("p.weight_scale_inv", { 2, 3 }, 0.0f);
    for (int i = 0; i < 6; ++i) rad_store_f32(s.bytes.data(), RAD_BF16, i, 0.5f * (float)(i + 1));
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { fp8("p.weight", { N, K }), s }));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "p", "p.weight", &w, &why));
    REQUIRE(w.trivial);
    CHECK(rad_enc_is(&w.enc, "affine"));
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)128);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)128);
    CHECK(rad_enc_valid(&w.enc));
    std::vector<float> f((size_t)(2 * K));
    REQUIRE_EQ(ckpt_rows_f32(w, 129, 2, f.data(), &why), RAD_OK);
    for (int64_t r = 0; r < 2; ++r)
        for (int64_t c : { (int64_t)0, (int64_t)130, (int64_t)383 }) {
            const int64_t i = (129 + r) * K + c;
            const float code = (float)(i % 7) - 3.0f;
            const float scale = 0.5f * (float)(3 + c / 128 + 1);   /* block row 1 */
            CHECK_EQ(f[(size_t)(r * K + c)], code * scale);
        }
    std::vector<uint8_t> sp(3 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 1, 1, sp.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(sp.data(), s.bytes.data() + 6, 6), 0);
}

/* A fusion joins the pieces and their scale planes along dim 0. A piece ending inside a scale
 * block is not trivial, since its scales cannot follow it. */
TEST(a_fusion_joins_pieces_and_their_scales) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { fp8("g.weight", { 256, 128 }), bf16("g.weight_scale_inv", { 2, 1 }, 10.0f),
          fp8("u.weight", { 128, 128 }), bf16("u.weight_scale_inv", { 1, 1 }, 20.0f),
          fp8("odd.weight", { 100, 128 }), bf16("odd.weight_scale_inv", { 1, 1 }, 30.0f) },
        kConfig));
    Program prog;
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "g.weight", "u.weight" }));
    prog.name_map.push_back(map("bad", RAD_MAP_CONCAT, { "odd.weight", "u.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    CHECK_EQ(w.shape[0], (int64_t)384);
    std::vector<uint8_t> sp(3 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 3, sp.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 0), 10.0f);
    CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 1), 11.0f);
    CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 2), 20.0f);
    std::vector<float> f(128);
    REQUIRE_EQ(ckpt_rows_f32(w, 300, 1, f.data(), &why), RAD_OK);   /* u's row 44, u's scale */
    CHECK_EQ(f[5], ((float)((44 * 128 + 5) % 7) - 3.0f) * 20.0f);

    REQUIRE_EQ(ckpt_resolve(ck, prog, "bad", false, &w, &why), RAD_OK);
    CHECK(!w.trivial);
    CHECK(w.why.find("inside a scale block") != std::string::npos);
}

/* A join along dim 1 interleaves the pieces row by row. */
TEST(a_join_along_columns_interleaves_rows) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("l", { 3, 2 }, 0.0f),
                                               bf16("r", { 3, 4 }, 100.0f) }, "{}"));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("lr", RAD_MAP_CONCAT, { "l", "r" }, {}, 1), &w, &why));
    CHECK_EQ(w.shape[1], (int64_t)6);
    std::vector<float> f(6);
    REQUIRE_EQ(ckpt_rows_f32(w, 1, 1, f.data(), &why), RAD_OK);
    const float want[6] = { 2, 3, 104, 105, 106, 107 };
    for (int j = 0; j < 6; ++j) CHECK_EQ(f[(size_t)j], want[j]);
    std::vector<uint8_t> raw(6 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 2, 1, raw.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(raw.data(), RAD_BF16, 0), 4.0f);
    CHECK_EQ(rad_load_f32(raw.data(), RAD_BF16, 2), 108.0f);
}

/* An expert is its own slice of a stacked tensor, never the whole stack, and a stacked FP8
 * tensor's scales are sliced at the same index. */
TEST(an_expert_is_its_slice_of_a_stack) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { bf16("exps", { 4, 2, 3 }, 0.0f), fp8("q.weight", { 2, 128, 128 }),
          bf16("q.weight_scale_inv", { 2, 1, 1 }, 7.0f) }));
    Program prog;
    prog.name_map.push_back(map("e2", RAD_MAP_COPY, { "exps" }, { 2 }));
    prog.name_map.push_back(map("q1", RAD_MAP_COPY, { "q.weight" }, { 1 }));
    prog.name_map.push_back(map("e9", RAD_MAP_COPY, { "exps" }, { 9 }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "e2", false, &w, &why), RAD_OK);
    CHECK_EQ(w.rank, 2u);
    std::vector<float> f(3);
    REQUIRE_EQ(ckpt_rows_f32(w, 1, 1, f.data(), &why), RAD_OK);
    CHECK_EQ(f[0], (float)(2 * 6 + 3));                       /* stack index 2, row 1, col 0 */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "q1", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    std::vector<uint8_t> sp(2);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 1, sp.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 0), 8.0f);    /* the second expert's scale */
    CHECK(ckpt_resolve(ck, prog, "e9", false, &w, &why) < 0);
}

/* Read sets use checkpoint tensor names: an expert slice "exps[2]" reads "exps", and a block-FP8
 * weight reads its scale plane as well as its codes, so a changed scale changes the weight. */
TEST(a_weight_reads_the_checkpoint_tensors_its_pieces_and_scales_come_from) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { bf16("exps", { 4, 2, 3 }, 0.0f), fp8("q.weight", { 2, 128, 128 }),
          bf16("q.weight_scale_inv", { 2, 1, 1 }, 7.0f), bf16("a.weight", { 2, 3 }, 0.0f),
          bf16("b.weight", { 2, 3 }, 0.0f) }));
    Program prog;
    prog.name_map.push_back(map("e2", RAD_MAP_COPY, { "exps" }, { 2 }));
    prog.name_map.push_back(map("q1", RAD_MAP_COPY, { "q.weight" }, { 1 }));
    prog.name_map.push_back(map("ab", RAD_MAP_CONCAT, { "a.weight", "b.weight" }));
    CkptWeight e2, q1, ab;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "e2", false, &e2, &why), RAD_OK);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "q1", false, &q1, &why), RAD_OK);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "ab", false, &ab, &why), RAD_OK);
    CHECK_EQ(ckpt_tensor_of(*e2.pieces[0]), std::string("exps"));

    std::unordered_set<std::string> hit;
    CHECK(ckpt_reads_any(e2, { "exps" }, &hit));
    CHECK(!ckpt_reads_any(e2, { "exps[2]" }));        /* a slice is not a checkpoint name */
    CHECK(ckpt_reads_any(q1, { "q.weight_scale_inv" }, &hit));
    CHECK(ckpt_reads_any(ab, { "b.weight" }, &hit));   /* one changed piece of a join */
    CHECK(!ckpt_reads_any(ab, { "q.weight", "exps" }));
    CHECK_EQ(hit.size(), (size_t)3);
}

/* A copy's sources are alternatives and the first present wins: a tied head reads the embedding
 * when the checkpoint ships no head. */
TEST(alternatives_take_the_first_tensor_present) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("embed", { 2, 2 }, 5.0f) }, "{}"));
    Program prog;
    prog.name_map.push_back(map("out", RAD_MAP_COPY, { "lm_head", "embed" }));
    prog.name_map.push_back(map("need", RAD_MAP_COPY, { "missing" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "out", false, &w, &why), RAD_OK);
    REQUIRE_EQ(w.pieces.size(), (size_t)1);
    CHECK_EQ(w.pieces[0]->name, std::string("embed"));
    expect_resolve_fail(ck, prog, "need", "missing", RAD_E_NOTFOUND);
    expect_resolve_fail(ck, prog, "need", nullptr, RAD_E_NOTFOUND, true);
    expect_resolve_fail(ck, prog, "unmapped", nullptr, RAD_E_NOTFOUND);
}

TEST(relicy2k_dispatch_requires_the_exact_qwen3_architecture) {
    for (bool relic : {false, true}) {
        const std::string dir = fresh_dir();
        write_file(dir + "/config.json", relic
            ? R"({"model_type":"qwen3","architectures":["Y2kSwaForCausalLM"]})"
            : R"({"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]})");
        write_shard(dir + "/model.safetensors", {bf16("a.weight", {2, 3}, 0.0f)});
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK_EQ(ck.meta().arch, std::string(relic ? "relicy2k" : "qwen3"));
    }
}

TEST(qwen3_retrieval_modules_preserve_task_and_namespaced_metadata) {
    for (bool rerank : {false, true}) {
        const std::string dir = fresh_dir();
        write_file(dir + "/config.json", R"({"model_type":"qwen3","hidden_size":1024})");
        write_shard(dir + "/model.safetensors", {bf16("a.weight", {2, 3}, 0.0f)});
        const std::string module = dir + (rerank ? "/1_LogitScore" : "/1_Pooling");
        REQUIRE(std::filesystem::create_directory(module));
        write_file(module + "/config.json", rerank
            ? R"({"true_token_id":9693,"false_token_id":2152})"
            : R"({"pooling_mode_lasttoken":true,"word_embedding_dimension":1024})");
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        REQUIRE(ck.meta().get("retrieval.type"));
        CHECK_EQ(std::string(ck.meta().get("retrieval.type")), rerank ? "rerank" : "embedding");
        const char* key = rerank ? "logit_score.true_token_id" : "pooling.word_embedding_dimension";
        REQUIRE(ck.meta().get(key));
        CHECK_EQ(std::string(ck.meta().get(key)), rerank ? "9693" : "1024");
        CHECK(!ck.meta().has("true_token_id"));
        write_file(module + "/config.json", "{broken");
        Checkpoint bad;
        CHECK_EQ(bad.open(dir), RAD_E_FORMAT);
    }
}

/* Not trivial, with a reason: FP8 with no scale beside it, and pieces of different dtypes. */
TEST(what_is_not_served_as_it_is_says_why) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { fp8("bare", { 128, 128 }),
                                               bf16("b16", { 128, 128 }, 0.0f) }));
    Program prog;
    prog.name_map.push_back(map("bare", RAD_MAP_COPY, { "bare" }));
    prog.name_map.push_back(map("mixed", RAD_MAP_CONCAT, { "bare", "b16" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "bare", false, &w, &why), RAD_OK);
    CHECK(!w.trivial);
    CHECK(w.why.find("no scale plane") != std::string::npos);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "mixed", false, &w, &why), RAD_OK);
    CHECK(!w.trivial);
}

/* ================================================================== imported quantisations */
namespace {

/* A GPTQ-packed weight as auto_gptq's packer writes it: code (row n, column k) is the signed value
 * `q[n][k]`, stored unsigned with zero point 2^(bits-1) as field k % (32/bits) of int32 word
 * [k / (32/bits), n]; `qzeros` holds the v1 zero point (less one) in every field; `scales` is
 * f16 [K / group, N]. */
struct Gptq {
    std::vector<std::vector<int>> q;     /* [N][K] signed codes */
    std::vector<float> scale;            /* [G * N], row g of the scale tensor first */
    int64_t N = 0, K = 0, group = 0;
    int bits = 4;
};

Gptq make_gptq(int64_t N, int64_t K, int64_t group, int bits, int seed) {
    Gptq g;
    g.N = N; g.K = K; g.group = group; g.bits = bits;
    const int lo = -(1 << (bits - 1)), span = 1 << bits;
    g.q.assign((size_t)N, std::vector<int>((size_t)K));
    uint32_t x = 2463534242u ^ (uint32_t)seed;
    for (auto& row : g.q)
        for (int& v : row) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            v = lo + (int)(x % (uint32_t)span);
        }
    /* f16 scales with low mantissa bits set and both signs, so bf16 rounding and sign are both
     * exercised. */
    for (int64_t i = 0; i < (K / group) * N; ++i)
        g.scale.push_back((i % 3 == 1 ? -1.0f : 1.0f) * (0.0123f + 0.00071f * (float)i));
    return g;
}

void add_gptq(std::vector<T>* ts, const std::string& base, const Gptq& g, bool with_gidx = false) {
    const int64_t per = 32 / g.bits, G = g.K / g.group;
    T qw{ base + ".qweight", "I32", { g.K / per, g.N }, {} };
    qw.bytes.assign((size_t)(g.K / per * g.N * 4), 0);
    for (int64_t n = 0; n < g.N; ++n)
        for (int64_t k = 0; k < g.K; ++k) {
            const uint32_t u = (uint32_t)(g.q[(size_t)n][(size_t)k] + (1 << (g.bits - 1)));
            uint32_t* w = (uint32_t*)qw.bytes.data() + (k / per) * g.N + n;
            *w |= u << ((k % per) * g.bits);
        }
    T sc{ base + ".scales", "F16", { G, g.N }, {} };
    sc.bytes.resize((size_t)(G * g.N * 2));
    for (int64_t i = 0; i < G * g.N; ++i) rad_store_f32(sc.bytes.data(), RAD_F16, i, g.scale[(size_t)i]);
    T qz{ base + ".qzeros", "I32", { G, g.N * g.bits / 32 }, {} };
    qz.bytes.resize((size_t)(G * g.N * g.bits / 32 * 4));
    for (size_t i = 0; i < qz.bytes.size() / 4; ++i)
        ((uint32_t*)qz.bytes.data())[i] = g.bits == 4 ? 0x77777777u : 0x7f7f7f7fu;
    ts->push_back(qw);
    ts->push_back(sc);
    ts->push_back(qz);
    if (with_gidx) {
        T gi{ base + ".g_idx", "I32", { g.K }, {} };
        gi.bytes.resize((size_t)g.K * 4);
        for (int64_t k = 0; k < g.K; ++k) ((int32_t*)gi.bytes.data())[k] = (int32_t)(k / g.group);
        ts->push_back(gi);
    }
}

/* `v` rounded through f16, as the scale tensor holds it. */
float f16_of(float v) {
    uint16_t h;
    rad_store_f32(&h, RAD_F16, 0, v);
    return rad_load_f32(&h, RAD_F16, 0);
}

const char* kAutoRound =
    "{\"model_type\":\"qwen4_exp\",\"quantization_config\":{\"quant_method\":\"auto-round\","
    "\"packing_format\":\"auto_round:auto_gptq\",\"bits\":4,\"group_size\":128,\"sym\":true}}";

}  /* namespace */

/* AutoRound's GPTQ export is imported: gate and up, each a GPTQ-packed int4 weight, become one
 * `i4*bf16[1x128]` weight with the shipped codes (signed, row by row) and the shipped f16 scales
 * rounded to bf16. Read as f32 it is the shipped value: the code times the f16 scale. */
TEST(an_autoround_int4_weight_is_imported_as_its_codes_and_scales) {
    const Gptq gate = make_gptq(8, 256, 128, 4, 1), up = make_gptq(16, 256, 128, 4, 2);
    std::vector<T> ts;
    add_gptq(&ts, "e.0.gate_proj", gate);
    add_gptq(&ts, "e.0.up_proj", up, /*with_gidx=*/true);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kAutoRound));
    CHECK(ck.imports() == Checkpoint::Import::Gptq);
    CHECK_EQ(ck.meta().quant, std::string("auto-round"));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("gu", RAD_MAP_CONCAT, { "e.0.gate_proj.weight", "e.0.up_proj.weight" }), &w, &why));
    CHECK(!w.trivial);
    REQUIRE(w.imported);
    CHECK_EQ(w.rows, (int64_t)24);
    CHECK_EQ(w.cols, (int64_t)256);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_I4);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)128);
    CHECK(rad_enc_valid(&w.enc));

    /* every row, both pieces: codes, scales and the f32 value */
    std::vector<uint8_t> codes((size_t)(24 * 128)), scales((size_t)(24 * 2 * 2));
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 24, codes.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 24, scales.data(), &why), RAD_OK);
    std::vector<float> f((size_t)(24 * 256));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 24, f.data(), &why), RAD_OK);
    int bad_code = 0, bad_scale = 0, bad_f = 0;
    for (int64_t r = 0; r < 24; ++r) {
        const Gptq& g = r < 8 ? gate : up;
        const int64_t n = r < 8 ? r : r - 8;
        for (int64_t k = 0; k < 256; ++k) {
            const int q = g.q[(size_t)n][(size_t)k];
            if ((int)rad_load_f32(codes.data(), RAD_I4, r * 256 + k) != q) ++bad_code;
            const float s = f16_of(g.scale[(size_t)((k / 128) * g.N + n)]);
            if (f[(size_t)(r * 256 + k)] != (float)q * s) ++bad_f;
        }
        for (int64_t c = 0; c < 2; ++c) {
            const float s = f16_of(g.scale[(size_t)(c * g.N + n)]);
            if (rad_load_f32(scales.data(), RAD_BF16, r * 2 + c) !=
                rad_load_f32(std::vector<uint16_t>{ rad_f32_to_bf16(s) }.data(), RAD_BF16, 0))
                ++bad_scale;
        }
    }
    CHECK_EQ(bad_code, 0);
    CHECK_EQ(bad_scale, 0);
    CHECK_EQ(bad_f, 0);
    /* a part of the plane, from the middle of the second piece */
    std::vector<uint8_t> part(128);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 13, 1, part.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(part.data(), codes.data() + 13 * 128, 128), 0);
}

/* An int8 per-channel weight (one scale per row, g_idx all zero) is `i8*bf16[1x128]` with its
 * row's scale in every block. */
TEST(a_gptq_int8_per_channel_weight_repeats_its_scale) {
    const Gptq g = make_gptq(4, 384, 384, 8, 3);
    std::vector<T> ts;
    add_gptq(&ts, "o_proj", g, /*with_gidx=*/true);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kAutoRound));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "o", "o_proj.weight", &w, &why));
    REQUIRE(w.imported);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_I8);
    std::vector<uint8_t> codes(4 * 384), scales(4 * 3 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 4, codes.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 4, scales.data(), &why), RAD_OK);
    int bad = 0;
    for (int64_t n = 0; n < 4; ++n) {
        for (int64_t k = 0; k < 384; ++k)
            if ((int8_t)codes[(size_t)(n * 384 + k)] != g.q[(size_t)n][(size_t)k]) ++bad;
        for (int c = 0; c < 3; ++c)
            if (rad_load_f32(scales.data(), RAD_BF16, n * 3 + c) !=
                rad_load_f32(scales.data(), RAD_BF16, n * 3))
                ++bad;
    }
    CHECK_EQ(bad, 0);
}

/* An import refuses by name what it cannot read: an asymmetric zero point, an act-order group
 * index, a group narrower than the served 128, and an unknown packing. */
TEST(an_import_refuses_what_it_cannot_read) {
    auto gptq = [](int64_t group, int seed, bool with_gidx) {
        std::vector<T> ts;
        add_gptq(&ts, "x", make_gptq(8, 256, group, 4, seed), with_gidx);
        return ts;
    };
    auto refused = [](const std::vector<T>& ts, const char* expect) {
        const std::string dir = write_checkpoint(ts, kAutoRound);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        expect_resolve_fail(ck, map("x", RAD_MAP_COPY, { "x.weight" }), expect);
    };
    std::vector<T> ts = gptq(128, 4, true);
    ts[2].bytes[0] = 0x76;
    refused(ts, "symmetric");
    ts = gptq(128, 4, true);
    ((int32_t*)ts[3].bytes.data())[0] = 1;
    refused(ts, "act-order");
    refused(gptq(64, 5, false), "multiple of 128");    /* four scale rows for 256 columns */
    /* AutoRound's own packing is a different layout, and the checkpoint is not imported. */
    {
        Checkpoint ck;
        REQUIRE_OK(open_ck(ck, 
            { bf16("y", { 2, 2 }, 0) },
            "{\"model_type\":\"qwen4_exp\",\"quantization_config\":{\"quant_method\":"
            "\"auto-round\",\"packing_format\":\"auto_round\"}}"));
        CHECK(ck.imports() == Checkpoint::Import::None);
        CHECK(ck.import_refusal().find("auto_round:auto_gptq") != std::string::npos);
    }
}

/* Quark's MXFP4 is `fp4_e2m1*e8m0[1x32]` byte for byte, so trivial: the U8 codes and U8 exponents
 * are the planes, gate and up join along rows, and the f32 value is the e2m1 code times
 * 2^(e - 127). */
TEST(a_quark_mxfp4_weight_is_its_codes_and_exponents) {
    const int64_t K = 64;
    auto codes = [&](const std::string& n, int64_t N, int seed) {
        T t{ n, "U8", { N, K / 2 }, {} };
        for (int64_t i = 0; i < N * K / 2; ++i) t.bytes.push_back((uint8_t)((i * 37 + seed) & 0xff));
        return t;
    };
    auto exps = [&](const std::string& n, int64_t N, int seed) {
        T t{ n, "U8", { N, K / 32 }, {} };
        for (int64_t i = 0; i < N * K / 32; ++i) t.bytes.push_back((uint8_t)(120 + (i + seed) % 9));
        return t;
    };
    const T g = codes("g.weight", 2, 1), gs = exps("g.weight_scale", 2, 1);
    const T u = codes("u.weight", 3, 5), us = exps("u.weight_scale", 3, 4);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { g, gs, u, us, bf16("n.weight", { 4 }, 1.0f) },
        "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"quark\","
        "\"global_quant_config\":{\"weight\":{\"dtype\":\"fp4\",\"qscheme\":\"per_group\","
        "\"group_size\":32,\"scale_format\":\"e8m0\"}},\"layer_quant_config\":{}}}"));
    CHECK(ck.imports() == Checkpoint::Import::QuarkMx);
    Program prog;
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "g.weight", "u.weight" }));
    prog.name_map.push_back(map("n", RAD_MAP_COPY, { "n.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    CHECK(!w.imported);
    CHECK_EQ(w.rows, (int64_t)5);
    CHECK_EQ(w.cols, K);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_FP4E2M1);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_E8M0);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)32);
    CHECK(rad_enc_valid(&w.enc));
    std::vector<uint8_t> cp(5 * K / 2), sp(5 * K / 32);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 5, cp.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 5, sp.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(cp.data(), g.bytes.data(), g.bytes.size()), 0);
    CHECK_EQ(std::memcmp(cp.data() + g.bytes.size(), u.bytes.data(), u.bytes.size()), 0);
    CHECK_EQ(std::memcmp(sp.data() + gs.bytes.size(), us.bytes.data(), us.bytes.size()), 0);
    std::vector<float> f((size_t)K);
    REQUIRE_EQ(ckpt_rows_f32(w, 3, 1, f.data(), &why), RAD_OK);       /* u's row 1 */
    int bad = 0;
    for (int64_t k = 0; k < K; ++k) {
        const uint8_t b = u.bytes[(size_t)(K / 2 + k / 2)];
        const float code = rad_fp4e2m1_to_f32((uint8_t)(k % 2 ? b >> 4 : b & 15));
        const float sc = std::ldexp(1.0f, (int)us.bytes[(size_t)(K / 32 + k / 32)] - 127);
        if (f[(size_t)k] != code * sc) ++bad;
    }
    CHECK_EQ(bad, 0);
    /* an excluded layer is a plain tensor */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "n", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
}

/* GLM-5.3-Flash's Quark export keeps excluded attention and MTP weights block-FP8, with F32
 * `_scale` companions. They multiply the codes; reading the global MXFP4 scheme into these
 * weights, or overlooking the scale because it is not called `_scale_inv`, corrupts the model. */
TEST(quark_refuses_unsupported_or_incomplete_layer_weight_overrides) {
    for (const char* override_config : {
        "{\"p\":{\"weight\":{\"dtype\":\"fp8_e4m3\",\"qscheme\":\"per_block\",\"block_size\":[64,128]}}}",
        "{\"p\":{\"weight\":{\"dtype\":\"int8\",\"qscheme\":\"per_block\",\"block_size\":[128,128]}}}",
        "{\"p\":{\"weight\":null}}",
        "{\"p\":{\"weight\":{\"dtype\":\"fp8_e4m3\",\"qscheme\":\"per_block\",\"block_size\":[128,128]}},"
        "\"other\":{\"weight\":{\"qscheme\":\"per_block\"}}}" }) {
        const std::string config = std::string("{\"quantization_config\":{\"quant_method\":\"quark\","
            "\"global_quant_config\":{\"weight\":{\"dtype\":\"fp4\",\"qscheme\":\"per_group\","
            "\"group_size\":32,\"scale_format\":\"e8m0\"}},\"layer_quant_config\":") +
            override_config + "}}";
        Checkpoint ck;
        REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) }, config.c_str()));
        CHECK(ck.imports() != Checkpoint::Import::QuarkMx);
        CHECK(!ck.import_refusal().empty());
    }
}

TEST(a_quark_checkpoint_preserves_excluded_block_fp8_weights) {
    T s{ "p.weight_scale", "F32", { 2, 2 }, std::vector<uint8_t>(4 * sizeof(float)) };
    for (int i = 0; i < 4; ++i) rad_store_f32(s.bytes.data(), RAD_F32, i, 0.25f * (i + 1));
    T bad = s;
    bad.name = "bad.weight_scale";
    bad.shape = { 1, 4 };  /* same number of scales, wrong block geometry */
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { fp8("p.weight", { 256, 256 }), s, fp8("bad.weight", { 256, 256 }), bad,
          bf16("norm.weight", { 4 }, 1.0f) },
        "{\"model_type\":\"glm5_next\",\"quantization_config\":{\"quant_method\":\"quark\","
        "\"global_quant_config\":{\"weight\":{\"dtype\":\"fp4\",\"qscheme\":\"per_group\","
        "\"group_size\":32,\"scale_format\":\"e8m0\"}},"
        "\"layer_quant_config\":{\"p\":{\"weight\":{\"dtype\":\"fp8_e4m3\","
        "\"qscheme\":\"per_block\",\"block_size\":[128,128]}}}}}"));
    REQUIRE(ck.imports() == Checkpoint::Import::QuarkMx);
    Program prog;
    prog.name_map.push_back(map("p", RAD_MAP_COPY, { "p.weight" }));
    prog.name_map.push_back(map("bad", RAD_MAP_COPY, { "bad.weight" }));
    prog.name_map.push_back(map("norm", RAD_MAP_COPY, { "norm.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_F32);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)128);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)128);
    std::vector<float> f(256);
    for (int64_t r : { (int64_t)0, (int64_t)129 }) {
        REQUIRE_EQ(ckpt_rows_f32(w, r, 1, f.data(), &why), RAD_OK);
        for (int64_t c : { (int64_t)0, (int64_t)127, (int64_t)128, (int64_t)255 })
            CHECK_EQ(f[(size_t)c], ((float)((r * 256 + c) % 7) - 3.0f) *
                                   (0.25f * (float)(r / 128 * 2 + c / 128 + 1)));
    }
    std::vector<uint8_t> scales(s.bytes.size());
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 2, scales.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(scales.data(), s.bytes.data(), scales.size()), 0);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "bad", false, &w, &why), RAD_OK);
    CHECK(!w.trivial);
    CHECK(w.why.find("scale plane") != std::string::npos);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "norm", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
}

/* A directory merging two checkpoints (a finetune's changed tensors beside links to every base
 * shard) holds some tensors in two shards. The index decides which copy is read; a name in two
 * shards that the index does not settle is refused, not read from whichever shard sorts first. */
TEST(the_index_decides_which_shard_a_tensor_is_read_from) {
    const std::string dir = fresh_dir();
    const T base_x = bf16("x.weight", { 2, 4 }, 1.0f), base_y = bf16("y.weight", { 4 }, 2.0f);
    const T ft_x = bf16("x.weight", { 2, 4 }, 5.0f);
    write_shard(dir + "/a.safetensors", { base_x, base_y });   /* sorts first */
    write_shard(dir + "/b.safetensors", { ft_x });
    write_file(dir + "/config.json", kConfig);
    write_file(dir + "/model.safetensors.index.json",
               R"({"weight_map":{"x.weight":"b.safetensors","y.weight":"a.safetensors"}})");
    {
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        const SrcTensor* x = ck.find("x.weight");
        const SrcTensor* y = ck.find("y.weight");
        REQUIRE(x && y);
        CHECK_EQ(std::memcmp(x->data, ft_x.bytes.data(), ft_x.bytes.size()), 0);
        CHECK_EQ(std::memcmp(y->data, base_y.bytes.data(), base_y.bytes.size()), 0);
    }
    /* the index names both shards but not x: two copies and no way to choose */
    write_file(dir + "/model.safetensors.index.json",
               R"({"weight_map":{"y.weight":"a.safetensors","z.weight":"b.safetensors"}})");
    {
        Checkpoint ck;
        CHECK_EQ(ck.open(dir), RAD_E_FORMAT);
    }
}

/* ================================================================== CT-INT4 */
namespace {

/* A compressed-tensors pack-quantized int4 weight as llm-compressor writes it: code (row n,
 * column k) is the signed value q[n][k], stored as q + 8 in nibble k % 8 of int32 word [n, k / 8];
 * `X.weight_scale` is bf16 [N, K / group]. */
struct Ct {
    std::vector<std::vector<int>> q;   /* [N][K] signed codes, -8..7 */
    std::vector<float> scale;          /* [N * K / group] */
    int64_t N = 0, K = 0, group = 0;
};

Ct make_ct(int64_t N, int64_t K, int64_t group, int seed) {
    Ct c;
    c.N = N; c.K = K; c.group = group;
    c.q.assign((size_t)N, std::vector<int>((size_t)K));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            c.q[(size_t)n][(size_t)k] = (int)((n * 7 + k * 3 + seed * 5 + (k * k) % 11) % 16) - 8;
    for (int64_t i = 0; i < N * (K / group); ++i)
        c.scale.push_back(rad_load_f32(std::vector<uint16_t>{ rad_f32_to_bf16(
                              0.01f * (float)(1 + (i * 13 + seed) % 29)) }.data(), RAD_BF16, 0));
    return c;
}

void add_ct(std::vector<T>* ts, const std::string& base, const Ct& c) {
    T p{ base + ".weight_packed", "I32", { c.N, c.K / 8 }, {} };
    p.bytes.assign((size_t)(c.N * c.K / 2), 0);
    for (int64_t n = 0; n < c.N; ++n)
        for (int64_t k = 0; k < c.K; ++k) {
            const uint32_t u = (uint32_t)(c.q[(size_t)n][(size_t)k] + 8);
            uint32_t w;
            std::memcpy(&w, p.bytes.data() + (n * (c.K / 8) + k / 8) * 4, 4);
            w |= u << (4 * (k % 8));
            std::memcpy(p.bytes.data() + (n * (c.K / 8) + k / 8) * 4, &w, 4);
        }
    T s{ base + ".weight_scale", "BF16", { c.N, c.K / c.group }, {} };
    s.bytes.resize((size_t)(c.N * (c.K / c.group) * 2));
    for (size_t i = 0; i < c.scale.size(); ++i) rad_store_f32(s.bytes.data(), RAD_BF16, (int64_t)i, c.scale[i]);
    ts->push_back(p);
    ts->push_back(s);
}

std::string ct_config(const char* symmetric, int group) {
    return std::string("{\"model_type\":\"qwen4_exp\",\"quantization_config\":{\"quant_method\":"
                       "\"compressed-tensors\",\"format\":\"pack-quantized\",\"config_groups\":"
                       "{\"group_0\":{\"format\":\"pack-quantized\",\"targets\":[\"Linear\"],"
                       "\"weights\":{\"num_bits\":4,\"type\":\"int\",\"symmetric\":") + symmetric +
           ",\"strategy\":\"group\",\"group_size\":" + std::to_string(group) +
           ",\"dynamic\":false,\"actorder\":null}}}}}";
}

}  /* namespace */

/* CT-INT4 is imported: gate and up, each a packed weight, become one `i4*bf16[1x32]` weight with
 * the shipped codes made signed and the shipped scales. Read as f32 it is (code - 8) times its
 * group's scale; codes below 8 are negative weights, so the subtraction must be signed. */
TEST(a_ct_int4_weight_is_imported_as_its_signed_codes_and_scales) {
    const Ct gate = make_ct(4, 64, 32, 1), up = make_ct(6, 64, 32, 2);
    std::vector<T> ts;
    add_ct(&ts, "e.0.gate_proj", gate);
    add_ct(&ts, "e.0.up_proj", up);
    T plain = bf16("e.0.norm.weight", { 64 }, 1.0f);   /* an ignored layer is an ordinary tensor */
    ts.push_back(plain);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, ct_config("true", 32).c_str()));
    CHECK(ck.imports() == Checkpoint::Import::CtInt4);
    CHECK(ck.import_refusal().empty());
    Program prog;
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "e.0.gate_proj.weight", "e.0.up_proj.weight" }));
    prog.name_map.push_back(map("norm", RAD_MAP_COPY, { "e.0.norm.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    REQUIRE(w.imported);
    CHECK_EQ(w.rows, (int64_t)10);
    CHECK_EQ(w.cols, (int64_t)64);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_I4);
    CHECK_EQ(w.enc.plane[0].block[1], (int64_t)1);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)32);
    CHECK(rad_enc_valid(&w.enc));

    std::vector<uint8_t> codes((size_t)(10 * 32)), scales((size_t)(10 * 2 * 2));
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 10, codes.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 10, scales.data(), &why), RAD_OK);
    std::vector<float> f((size_t)(10 * 64));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 10, f.data(), &why), RAD_OK);
    int bad_code = 0, bad_scale = 0, bad_f = 0, negative = 0;
    for (int64_t r = 0; r < 10; ++r) {
        const Ct& c = r < 4 ? gate : up;
        const int64_t n = r < 4 ? r : r - 4;
        for (int64_t k = 0; k < 64; ++k) {
            const int q = c.q[(size_t)n][(size_t)k];
            negative += q < 0;
            if ((int)rad_load_f32(codes.data(), RAD_I4, r * 64 + k) != q) ++bad_code;
            if (f[(size_t)(r * 64 + k)] != (float)q * c.scale[(size_t)(n * 2 + k / 32)]) ++bad_f;
        }
        for (int64_t g = 0; g < 2; ++g)
            if (rad_load_f32(scales.data(), RAD_BF16, r * 2 + g) != c.scale[(size_t)(n * 2 + g)])
                ++bad_scale;
    }
    CHECK(negative > 0);
    CHECK_EQ(bad_code, 0);
    CHECK_EQ(bad_scale, 0);
    CHECK_EQ(bad_f, 0);

    REQUIRE_EQ(ckpt_resolve(ck, prog, "norm", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    CHECK(!w.imported);
}

/* What is not read is refused, not misread: a weight with no zero point under an asymmetric
 * config, a zero point beside a weight the config calls symmetric, and a scale plane that is not
 * one per group. */
TEST(a_ct_int4_checkpoint_this_does_not_read_is_refused) {
    const Ct c = make_ct(4, 64, 32, 3);
    {
        std::vector<T> ts;
        add_ct(&ts, "p", c);
        const std::string dir = write_checkpoint(ts, ct_config("false", 32).c_str());
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::CtInt4);
        expect_resolve_fail(ck, map("p", RAD_MAP_COPY, { "p.weight" }), "p.weight_zero_point");
    }
    {
        std::vector<T> ts;
        add_ct(&ts, "p", c);
        ts.push_back(T{ "p.weight_zero_point", "I32", { 4, 1 }, std::vector<uint8_t>(16, 0) });
        const std::string dir = write_checkpoint(ts, ct_config("true", 32).c_str());
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        expect_resolve_fail(ck, map("p", RAD_MAP_COPY, { "p.weight" }), "zero point");
    }
    {
        std::vector<T> ts;
        add_ct(&ts, "p", c);   /* scales per 32, the config says 16 */
        Checkpoint ck;
        REQUIRE_OK(open_ck(ck, ts, ct_config("true", 16).c_str()));
        expect_resolve_fail(ck, map("p", RAD_MAP_COPY, { "p.weight" }), "weight_scale");
    }
}

namespace {

/* Every plane of `w`, read whole, with 8 zeroed bytes of slack past each for reads of a bit
 * stream's last word. Each read is checked; empty when one fails. */
std::vector<std::vector<uint8_t>> read_planes(const CkptWeight& w) {
    std::vector<std::vector<uint8_t>> pl((size_t)w.enc.n_planes);
    std::string why;
    for (int k = 0; k < w.enc.n_planes; ++k) {
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&w.enc.plane[k], w.rows, w.cols, &pr, &pc);
        pl[(size_t)k].assign((size_t)(pr * rad_enc_row_bytes(w.enc.plane[k].dtype, pc)) + 8, 0);
        const int st = ckpt_plane_rows(w, k, 0, pr, pl[(size_t)k].data(), &why);
        CHECK_EQ(st, RAD_OK);
        if (st != RAD_OK) return {};
    }
    return pl;
}

/* AWQ's int32 packing of 4-bit values along N: v[n * rows + r] is element (r, n) of [rows, N],
 * stored in word [r, n / 8] at nibble j where kOrder[j] == n % 8. */
T pack_awq(const std::string& name, const std::vector<int>& v, int64_t rows, int64_t N) {
    static const int kOrder[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
    T t{ name, "I32", { rows, N / 8 }, {} };
    t.bytes.assign((size_t)(rows * N / 8 * 4), 0);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t n = 0; n < N; ++n) {
            int j = 0;
            while (kOrder[j] != n % 8) ++j;
            uint32_t w;
            uint8_t* p = t.bytes.data() + (r * (N / 8) + n / 8) * 4;
            std::memcpy(&w, p, 4);
            w |= (uint32_t)(v[(size_t)(n * rows + r)] & 15) << (4 * j);
            std::memcpy(p, &w, 4);
        }
    return t;
}

}  /* namespace */

namespace {

/* An asymmetric CT-INT4 weight as compressed-tensors' pack-quantized writes it (W4A16_ASYM, e.g.
 * llm-compressor's AWQ): the signed code q[n][k] stored as q + 8 in X.weight_packed as above, the
 * signed zero point zp[n][g] stored as zp + 8 in nibble n % 8 of int32 word [n / 8, g] of
 * X.weight_zero_point (packed along N, the last word's spare nibbles zero), and a bf16 scale per
 * group. compressed-tensors dequantises (q - zp) * scale. */
struct CtAsym {
    Ct c;                                  /* codes and scales */
    std::vector<std::vector<int>> zp;      /* [N][G] signed, -8..7 */
};

CtAsym make_ct_asym(int64_t N, int64_t K, int64_t group, int seed) {
    CtAsym a;
    a.c = make_ct(N, K, group, seed);
    a.zp.assign((size_t)N, std::vector<int>((size_t)(K / group)));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t g = 0; g < K / group; ++g)
            a.zp[(size_t)n][(size_t)g] = (int)((n * 5 + g * 3 + seed) % 16) - 8;
    return a;
}

void add_ct_asym(std::vector<T>* ts, const std::string& base, const CtAsym& a) {
    add_ct(ts, base, a.c);
    const int64_t N = a.c.N, G = a.c.K / a.c.group;
    T z{ base + ".weight_zero_point", "I32", { (N + 7) / 8, G }, {} };
    z.bytes.assign((size_t)((N + 7) / 8 * G * 4), 0);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t g = 0; g < G; ++g) {
            uint32_t w;
            std::memcpy(&w, z.bytes.data() + ((n / 8) * G + g) * 4, 4);
            w |= (uint32_t)(a.zp[(size_t)n][(size_t)g] + 8) << (4 * (n % 8));
            std::memcpy(z.bytes.data() + ((n / 8) * G + g) * 4, &w, 4);
        }
    ts->push_back(z);
}

std::string ct_config_ao(const char* symmetric, const char* actorder) {
    std::string s = ct_config(symmetric, 32);
    const std::string from = "\"actorder\":null";
    s.replace(s.find(from), from.size(), std::string("\"actorder\":") + actorder);
    return s;
}

/* `w` decoded from the planes ckpt_plane_rows writes, through the core's decoder. */
std::vector<float> decode_planes(const CkptWeight& w) {
    std::vector<std::vector<uint8_t>> pl((size_t)w.enc.n_planes);
    std::vector<const void*> data;
    std::string why;
    for (int k = 0; k < w.enc.n_planes; ++k) {
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&w.enc.plane[k], w.rows, w.cols, &pr, &pc);
        pl[(size_t)k].assign((size_t)(pr * rad_enc_row_bytes(w.enc.plane[k].dtype, pc)) + 8, 0);
        if (ckpt_plane_rows(w, k, 0, pr, pl[(size_t)k].data(), &why) != RAD_OK) return {};
        data.push_back(pl[(size_t)k].data());
    }
    EncodedView v;
    enc_view(w.enc, w.rows, w.cols, data.data(), &v);
    std::vector<float> out((size_t)(w.rows * w.cols));
    if (enc_decode_rows(v, 0, w.rows, out.data(), &why) != RAD_OK) return {};
    return out;
}

}  /* namespace */

/* An asymmetric CT-INT4 weight imports as `u4*bf16[1x32]-u4[1x32]`: the stored nibbles are the
 * codes and the stored zero points the zero plane, so (u - z) * s is compressed-tensors'
 * (q - zp) * scale bit for bit. Gate (twelve rows: the zero points' last word half full) and up
 * join along rows. */
TEST(an_asymmetric_ct_int4_weight_is_its_codes_zero_points_and_scales) {
    const CtAsym gate = make_ct_asym(12, 64, 32, 1), up = make_ct_asym(8, 64, 32, 2);
    std::vector<T> ts;
    add_ct_asym(&ts, "g", gate);
    add_ct_asym(&ts, "u", up);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, ct_config("false", 32).c_str()));
    CHECK(ck.imports() == Checkpoint::Import::CtInt4);
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("gu", RAD_MAP_CONCAT, { "g.weight", "u.weight" }), &w, &why));
    REQUIRE(w.imported);
    REQUIRE_EQ(w.enc.n_planes, 3);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_U4);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(std::string(w.enc.plane[2].role), std::string("zero"));
    CHECK_EQ(w.enc.plane[2].dtype, (uint32_t)RAD_U4);
    CHECK_EQ(w.enc.plane[2].block[1], (int64_t)32);
    CHECK(rad_enc_valid(&w.enc));
    const auto pl = read_planes(w);
    REQUIRE_EQ(pl.size(), (size_t)3);
    std::vector<float> f((size_t)(20 * 64));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 20, f.data(), &why), RAD_OK);
    const std::vector<float> dec = decode_planes(w);
    REQUIRE_EQ(dec.size(), f.size());
    int bad_code = 0, bad_zero = 0, bad_f = 0, bad_dec = 0, negative = 0;
    for (int64_t r = 0; r < 20; ++r) {
        const CtAsym& a = r < 12 ? gate : up;
        const int64_t n = r < 12 ? r : r - 12;
        for (int64_t k = 0; k < 64; ++k) {
            const int q = a.c.q[(size_t)n][(size_t)k], z = a.zp[(size_t)n][(size_t)(k / 32)];
            const float want = (float)(q - z) * a.c.scale[(size_t)(n * 2 + k / 32)];
            negative += want < 0;
            if ((int)rad_load_f32(pl[0].data() + r * 32, RAD_U4, k) != q + 8) ++bad_code;
            if (f[(size_t)(r * 64 + k)] != want) ++bad_f;
            if (dec[(size_t)(r * 64 + k)] != want) ++bad_dec;
        }
        for (int64_t g = 0; g < 2; ++g)
            if ((int)rad_load_f32(pl[2].data() + r, RAD_U4, g) != a.zp[(size_t)n][(size_t)g] + 8)
                ++bad_zero;
    }
    CHECK(negative > 0);
    CHECK_EQ(bad_code, 0);
    CHECK_EQ(bad_zero, 0);
    CHECK_EQ(bad_f, 0);
    CHECK_EQ(bad_dec, 0);
}

/* Act-order `static` (alias `weight`) quantises in activation order but keeps each group's
 * columns together, so it reads as no act-order, and an in-order weight_g_idx is accepted;
 * `group` (alias `dynamic`) reorders the groups and is refused by name, as is a g_idx that moves
 * a column out of its group. */
TEST(ct_int4_act_order_static_reads_in_order_and_group_is_refused) {
    const Ct c = make_ct(4, 64, 32, 4);
    for (const char* ao : { "\"static\"", "\"weight\"" }) {
        std::vector<T> ts;
        add_ct(&ts, "p", c);
        const std::string dir = write_checkpoint(ts, ct_config_ao("true", ao));
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::CtInt4);
    }
    for (const char* ao : { "\"group\"", "\"dynamic\"" }) {
        std::vector<T> ts;
        add_ct(&ts, "p", c);
        const std::string dir = write_checkpoint(ts, ct_config_ao("true", ao));
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::None);
        CHECK(ck.import_refusal().find("act-order") != std::string::npos);
        CHECK(ck.import_refusal().find(std::string(ao).substr(1, std::strlen(ao) - 2)) !=
              std::string::npos);
    }
    for (int moved : { 0, 1 }) {
        std::vector<T> ts;
        add_ct(&ts, "p", c);
        T gi{ "p.weight_g_idx", "I32", { 64 }, std::vector<uint8_t>(256, 0) };
        for (int k = 0; k < 64; ++k) ((int32_t*)gi.bytes.data())[k] = k / 32;
        if (moved) ((int32_t*)gi.bytes.data())[3] = 1;
        ts.push_back(gi);
        Checkpoint ck;
        REQUIRE_OK(open_ck(ck, ts, ct_config_ao("true", "\"static\"")));
        Program prog;
        prog.name_map.push_back(map("p", RAD_MAP_COPY, { "p.weight" }));
        CkptWeight w;
        std::string why;
        const int rc = ckpt_resolve(ck, prog, "p", false, &w, &why);
        if (moved) {
            CHECK(rc != RAD_OK);
            CHECK(why.find("act-order") != std::string::npos);
        } else {
            CHECK_EQ(rc, RAD_OK);
        }
    }
}

/* An import rule writes a symmetric grid unsigned under a zero of 8 and its bf16 scales as f16:
 * every plane decodes, through the core's decoder, to the shipped value bit for bit, and with
 * every scale in f16's range nothing is counted as rounded. An asymmetric grid keeps its zero
 * points and changes only the scale's dtype. */
TEST(an_import_rule_re_expresses_an_int4_grid_exactly) {
    const Ct sym = make_ct(6, 64, 32, 5);
    const CtAsym asym = make_ct_asym(9, 64, 32, 6);
    ImportForm f;
    f.codes = RAD_U4;
    f.zero = RAD_U4;
    f.scale = RAD_F16;
    for (int is_asym : { 0, 1 }) {
        std::vector<T> ts;
        if (is_asym) add_ct_asym(&ts, "p", asym);
        else add_ct(&ts, "p", sym);
        Checkpoint ck;
        REQUIRE_OK(open_ck(ck, ts, ct_config(is_asym ? "false" : "true", 32)));
        CkptWeight w;
        std::string why;
        REQUIRE_OK(resolve_one(ck, "p", "p.weight", &w, &why));
        std::vector<float> want((size_t)(w.rows * w.cols));
        REQUIRE_EQ(ckpt_rows_f32(w, 0, w.rows, want.data(), &why), RAD_OK);
        REQUIRE_EQ(ckpt_import_form(&w, f, &why), RAD_OK);
        char en[96];
        rad_enc_format(&w.enc, en, sizeof en);
        CHECK_EQ(std::string(en), std::string("u4*f16[1x32]-u4[1x32]"));
        CHECK(w.imported && !w.trivial);
        CHECK_EQ(w.rounded, (int64_t)0);
        const std::vector<float> dec = decode_planes(w);
        REQUIRE_EQ(dec.size(), want.size());
        int bad = 0;
        for (size_t i = 0; i < dec.size(); ++i) bad += dec[i] != want[i];
        CHECK_EQ(bad, 0);
        /* a symmetric grid's zero plane is 8 throughout */
        if (!is_asym) {
            const auto pl = read_planes(w);
            REQUIRE_EQ(pl.size(), (size_t)3);
            for (int64_t r = 0; r < w.rows; ++r)
                for (int64_t g = 0; g < 2; ++g)
                    CHECK_EQ((int)rad_load_f32(pl[2].data() + r, RAD_U4, g), 8);
        }
    }
}

/* AutoRound's GPTQ export with an import rule: the codes unsigned under a zero of 8 and the
 * scales kept in their shipped f16, where the import alone rounds them to bf16 for the expert
 * GEMM. The decode is then the shipped value, code times f16 scale, bit for bit. */
TEST(an_import_rule_keeps_gptq_scales_in_their_shipped_f16) {
    const Gptq g = make_gptq(8, 256, 128, 4, 7);
    std::vector<T> ts;
    add_gptq(&ts, "x", g);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kAutoRound));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "x", "x.weight", &w, &why));
    std::vector<float> want((size_t)(8 * 256));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 8, want.data(), &why), RAD_OK);
    const std::vector<float> as_bf16 = decode_planes(w);
    int differ = 0;
    for (size_t i = 0; i < want.size(); ++i) differ += as_bf16[i] != want[i];
    CHECK(differ > 0);                       /* the default import rounds the scales */
    ImportForm f;
    f.codes = RAD_U4;
    f.zero = RAD_U4;
    f.scale = RAD_F16;
    REQUIRE_EQ(ckpt_import_form(&w, f, &why), RAD_OK);
    char en[96];
    rad_enc_format(&w.enc, en, sizeof en);
    CHECK_EQ(std::string(en), std::string("u4*f16[1x128]-u4[1x128]"));
    CHECK_EQ(w.rounded, (int64_t)0);
    const std::vector<float> dec = decode_planes(w);
    REQUIRE_EQ(dec.size(), want.size());
    int bad = 0;
    for (size_t i = 0; i < dec.size(); ++i) bad += dec[i] != want[i];
    CHECK_EQ(bad, 0);
}

/* A shipped scale the new dtype cannot hold (a bf16 scale below f16's normal range) is rounded,
 * counted, and its largest relative change reported; what the rule cannot express is refused by
 * name, and a plain weight is declined. */
TEST(an_import_rule_counts_a_rounded_scale_and_refuses_what_it_cannot_express) {
    Ct c = make_ct(2, 64, 32, 8);
    c.scale[1] = rad_load_f32(std::vector<uint16_t>{ rad_f32_to_bf16(1.7e-6f) }.data(), RAD_BF16, 0);
    std::vector<T> ts;
    add_ct(&ts, "p", c);
    ts.push_back(bf16("n.weight", { 64 }, 1.0f));
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, ct_config("true", 32)));
    Program prog;
    prog.name_map.push_back(map("p", RAD_MAP_COPY, { "p.weight" }));
    prog.name_map.push_back(map("n", RAD_MAP_COPY, { "n.weight" }));
    CkptWeight w;
    std::string why;
    ImportForm f;
    f.codes = RAD_U4;
    f.zero = RAD_U4;
    f.scale = RAD_F16;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p", false, &w, &why), RAD_OK);
    REQUIRE_EQ(ckpt_import_form(&w, f, &why), RAD_OK);
    CHECK_EQ(w.rounded, (int64_t)1);
    CHECK(w.max_rel > 0.0 && w.max_rel < 0.05);

    ImportForm bad = f;
    bad.codes = RAD_U8;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p", false, &w, &why), RAD_OK);
    CHECK_EQ(ckpt_import_form(&w, bad, &why), (int)RAD_E_INVAL);
    CHECK(why.find("codes=u8") != std::string::npos);
    ImportForm no_zero;
    no_zero.codes = RAD_U4;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p", false, &w, &why), RAD_OK);
    CHECK_EQ(ckpt_import_form(&w, no_zero, &why), (int)RAD_E_INVAL);
    CHECK(why.find("zero=") != std::string::npos);
    ImportForm blk;
    blk.block[0] = blk.block[1] = 128;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p", false, &w, &why), RAD_OK);
    CHECK_EQ(ckpt_import_form(&w, blk, &why), (int)RAD_E_INVAL);
    CHECK(why.find("block=") != std::string::npos);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "n", false, &w, &why), RAD_OK);
    CHECK_EQ(ckpt_import_form(&w, f, &why), (int)RAD_E_UNSUPPORTED);
}


/* ParoQuant MXFP4 is Quark's codes and exponents in a rotated basis plus the rotations: each
 * projection's pairs (group-local int16), theta and channel scales. Gate and up are two parts of
 * the fused weight, so the tables carry whole-row pairs, widened angles, inverted channel scales
 * and the part ends. The core's decode, rotated forward again, must give the shipped codes. */
TEST(a_paroquant_mxfp4_weight_carries_its_rotations_as_parts) {
    const int64_t K = 128, S = 2;
    uint32_t rng = 12345;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    auto codes = [&](const std::string& n, int64_t N) {
        T t{ n, "U8", { N, K / 2 }, {} };
        for (int64_t i = 0; i < N * K / 2; ++i) t.bytes.push_back((uint8_t)(next() & 0xff));
        return t;
    };
    auto exps = [&](const std::string& n, int64_t N) {
        T t{ n, "U8", { N, K / 32 }, {} };
        for (int64_t i = 0; i < N * K / 32; ++i) t.bytes.push_back((uint8_t)(122 + next() % 5));
        return t;
    };
    auto pairs = [&](const std::string& n) {
        T t{ n, "I16", { S, K }, {} };
        for (int64_t s = 0; s < S; ++s) {
            std::vector<int16_t> perm((size_t)K);
            for (int64_t i = 0; i < K; ++i) perm[(size_t)i] = (int16_t)i;
            for (int64_t i = K - 1; i > 0; --i) std::swap(perm[(size_t)i], perm[next() % (i + 1)]);
            for (int64_t i = 0; i < K; ++i) {
                t.bytes.push_back((uint8_t)(perm[(size_t)i] & 0xff));
                t.bytes.push_back((uint8_t)(perm[(size_t)i] >> 8));
            }
        }
        return t;
    };
    auto f16s = [&](const std::string& n, std::vector<int64_t> shape, float lo, float hi) {
        T t{ n, "F16", shape, {} };
        int64_t cnt = 1;
        for (int64_t d : shape) cnt *= d;
        for (int64_t i = 0; i < cnt; ++i) {
            const float f = lo + (hi - lo) * (float)(next() % 1000) / 1000.0f;
            const uint16_t h = rad_f32_to_f16(f);
            t.bytes.push_back((uint8_t)(h & 0xff));
            t.bytes.push_back((uint8_t)(h >> 8));
        }
        return t;
    };
    const T gw = codes("g.weight", 16), gs = exps("g.weight_scale", 16), gp = pairs("g.pairs"),
            gt = f16s("g.theta", { S, K / 2 }, -3.0f, 3.0f), gc = f16s("g.channel_scales", { 1, K }, 0.5f, 2.0f);
    const T uw = codes("u.weight", 16), us = exps("u.weight_scale", 16), up = pairs("u.pairs"),
            ut = f16s("u.theta", { S, K / 2 }, -3.0f, 3.0f), uc = f16s("u.channel_scales", { 1, K }, 0.5f, 2.0f);
    // a per-row fp8 head beside them: weight_scale is one f32 per row
    T hs{ "h.weight_scale", "F32", { 4 }, {} };
    for (int i = 0; i < 4; ++i) { float f = 0.25f * (float)(i + 1); hs.bytes.resize(hs.bytes.size() + 4); std::memcpy(hs.bytes.data() + 4 * i, &f, 4); }
    const T hw = fp8("h.weight", { 4, 8 });
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { gw, gs, gp, gt, gc, uw, us, up, ut, uc, hw, hs },
        "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"paroquant_mxfp4\","
        "\"format\":\"mxfp4\",\"bits\":4,\"group_size\":128,\"mxfp4_block\":32,\"krot\":2}}"));
    CHECK(ck.imports() == Checkpoint::Import::ParoMx);
    Program prog;
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "g.weight", "u.weight" }));
    prog.name_map.push_back(map("h", RAD_MAP_COPY, { "h.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    REQUIRE(w.paro);
    CHECK(w.imported && !w.trivial);
    REQUIRE(rad_enc_valid(&w.enc));
    CHECK_EQ(std::string(w.enc.transform), std::string("givens"));
    CHECK_EQ(rad_enc_givens_parts(&w.enc), (int64_t)2);
    CHECK_EQ(w.rows, (int64_t)32);
    REQUIRE_EQ(w.enc.n_planes, 7);

    const std::vector<std::vector<uint8_t>> pl = read_planes(w);
    REQUIRE(!pl.empty());
    // codes and exponents are the checkpoint's bytes, joined
    CHECK_EQ(std::memcmp(pl[0].data(), gw.bytes.data(), gw.bytes.size()), 0);
    CHECK_EQ(std::memcmp(pl[0].data() + gw.bytes.size(), uw.bytes.data(), uw.bytes.size()), 0);
    CHECK_EQ(std::memcmp(pl[1].data() + gs.bytes.size(), us.bytes.data(), us.bytes.size()), 0);
    const int32_t* tp = (const int32_t*)pl[2].data();
    const float* ta = (const float*)pl[3].data();
    const float* tsc = (const float*)pl[4].data();
    const int32_t* tpart = (const int32_t*)pl[5].data();
    CHECK_EQ(tpart[0], 16);
    CHECK_EQ(tpart[1], 32);
    for (int64_t c = 0; c < K; ++c) {
        CHECK_EQ(tp[c], (int32_t)(*(const int16_t*)(gp.bytes.data() + 2 * c)));             // part 0, stage 0
        CHECK_EQ(tp[(S + 1) * K + c], (int32_t)(*(const int16_t*)(up.bytes.data() + 2 * (K + c))));  // part 1, stage 1
        const uint16_t h = *(const uint16_t*)(gc.bytes.data() + 2 * c);
        CHECK(std::fabs(tsc[c] - 1.0f / rad_f16_to_f32(h)) < 1e-6f);
    }
    CHECK(std::fabs(ta[0] - rad_f16_to_f32(*(const uint16_t*)gt.bytes.data())) == 0.0f);
    /* t.dense: each (part, group) matrix composes that part's stages, so T x equals x rotated stage
     * by stage. Checked on one vector against the tables above, in f64, to f16 accuracy. */
    REQUIRE_EQ(std::string(w.enc.plane[6].role), std::string("t.dense"));
    {
        const uint16_t* td = (const uint16_t*)pl[6].data();
        const int64_t nkb = K / 128;
        double worst_d = 0;
        for (int64_t part = 0; part < 2; ++part)
            for (int64_t g = 0; g < nkb; ++g) {
                std::vector<double> x(128), y(128, 0.0);
                for (int i = 0; i < 128; ++i) x[(size_t)i] = std::sin(0.7 * i + part + 3.0 * g);
                for (int j = 0; j < 128; ++j)
                    for (int i = 0; i < 128; ++i)
                        y[(size_t)j] += rad_f16_to_f32(td[((part * nkb + g) * 128 + j) * 128 + i]) * x[(size_t)i];
                std::vector<double> v = x;
                for (int64_t st = 0; st < S; ++st)
                    for (int j = 0; j < 64; ++j) {
                        const int64_t row = part * S + st;
                        const int a = tp[row * K + g * 128 + 2 * j] - (int)(g * 128);
                        const int b = tp[row * K + g * 128 + 2 * j + 1] - (int)(g * 128);
                        const double t = ta[row * (K / 2) + g * 64 + j], va = v[(size_t)a], vb = v[(size_t)b];
                        v[(size_t)a] = va * std::cos(t) + vb * std::sin(t);
                        v[(size_t)b] = vb * std::cos(t) - va * std::sin(t);
                    }
                for (int j = 0; j < 128; ++j) worst_d = std::max(worst_d, std::fabs(y[(size_t)j] - v[(size_t)j]));
            }
        CHECK(worst_d < 5e-3);
    }

    // decode, rotate forward again with the checkpoint's own convention, compare to the codes
    const void* data[7];
    for (int k = 0; k < 7; ++k) data[k] = pl[(size_t)k].data();
    EncodedView v;
    enc_view(w.enc, w.rows, w.cols, data, &v);
    std::vector<float> dec((size_t)(w.rows * K));
    REQUIRE_EQ(enc_decode_rows(v, 0, w.rows, dec.data(), &why), RAD_OK);
    const T* cw[2] = { &gw, &uw };
    const T* es[2] = { &gs, &us };
    const T* pp[2] = { &gp, &up };
    const T* th[2] = { &gt, &ut };
    const T* cc[2] = { &gc, &uc };
    double worst = 0;
    for (int64_t r = 0; r < w.rows; ++r) {
        const int part = r >= 16, rr = r - 16 * part;
        std::vector<double> x((size_t)K);
        for (int64_t k = 0; k < K; ++k)
            x[(size_t)k] = (double)dec[(size_t)(r * K + k)] *
                           (1.0 / rad_f16_to_f32(*(const uint16_t*)(cc[part]->bytes.data() + 2 * k)));
        for (int64_t s = 0; s < S; ++s)
            for (int64_t p = 0; p < K / 2; ++p) {
                const int16_t* pv = (const int16_t*)pp[part]->bytes.data();
                const int64_t a = pv[s * K + 2 * p], b = pv[s * K + 2 * p + 1];
                const double t = rad_f16_to_f32(*(const uint16_t*)(th[part]->bytes.data() + 2 * (s * (K / 2) + p)));
                const double c = std::cos(t), sn = std::sin(t);
                const double xa = x[(size_t)a], xb = x[(size_t)b];
                x[(size_t)a] = xa * c + xb * sn;
                x[(size_t)b] = xb * c - xa * sn;
            }
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t bt = cw[part]->bytes[(size_t)(rr * K / 2 + k / 2)];
            const float code = rad_fp4e2m1_to_f32((uint8_t)(k % 2 ? bt >> 4 : bt & 15));
            const float sc = std::ldexp(1.0f, (int)es[part]->bytes[(size_t)(rr * K / 32 + k / 32)] - 127);
            worst = std::max(worst, std::fabs(x[(size_t)k] - (double)code * sc));
        }
    }
    CHECK(worst < 1e-4);

    // the per-row fp8 head: one f32 scale per row, read as [N, 1]
    REQUIRE_EQ(ckpt_resolve(ck, prog, "h", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)0);
    std::vector<float> f(4 * 8);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 4, f.data(), &why), RAD_OK);
    for (int r = 0; r < 4; ++r) {
        const float q = rad_load_f32(hw.bytes.data(), RAD_F8E4M3, r * 8);
        CHECK_EQ(f[(size_t)(r * 8)], q * 0.25f * (float)(r + 1));
    }
}

/* ParoQuant M2XFP4 is the MXFP4 form plus one metadata byte a group (`weight_meta`, [N, K/32] u8):
 * the three planes of the `m2xfp4` scheme byte for byte, joined row by row, with the rotations
 * beside them as for ParoMx. A piece without its metadata plane is refused, and so is a grid the
 * import does not read. */
TEST(a_paroquant_m2xfp4_weight_carries_its_meta_plane_and_rotations) {
    const int64_t K = 128, S = 2, N = 16;
    uint32_t rng = 777;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    auto u8s = [&](const std::string& n, int64_t cols, uint32_t lo, uint32_t span) {
        T t{ n, "U8", { N, cols }, {} };
        for (int64_t i = 0; i < N * cols; ++i) t.bytes.push_back((uint8_t)(lo + next() % span));
        return t;
    };
    auto pairs = [&](const std::string& n) {
        T t{ n, "I16", { S, K }, {} };
        for (int64_t st = 0; st < S; ++st) {
            std::vector<int16_t> perm((size_t)K);
            for (int64_t i = 0; i < K; ++i) perm[(size_t)i] = (int16_t)i;
            for (int64_t i = K - 1; i > 0; --i) std::swap(perm[(size_t)i], perm[next() % (i + 1)]);
            for (int64_t i = 0; i < K; ++i) {
                t.bytes.push_back((uint8_t)(perm[(size_t)i] & 0xff));
                t.bytes.push_back((uint8_t)(perm[(size_t)i] >> 8));
            }
        }
        return t;
    };
    auto f16s = [&](const std::string& n, std::vector<int64_t> shape, float lo, float hi) {
        T t{ n, "F16", shape, {} };
        int64_t cnt = 1;
        for (int64_t d : shape) cnt *= d;
        for (int64_t i = 0; i < cnt; ++i) {
            const uint16_t h = rad_f32_to_f16(lo + (hi - lo) * (float)(next() % 1000) / 1000.0f);
            t.bytes.push_back((uint8_t)(h & 0xff));
            t.bytes.push_back((uint8_t)(h >> 8));
        }
        return t;
    };
    std::vector<T> ts;
    for (const char* b : { "g", "u" }) {
        const std::string n = b;
        ts.push_back(u8s(n + ".weight", K / 2, 0, 256));
        ts.push_back(u8s(n + ".weight_scale", K / 32, 122, 5));
        ts.push_back(u8s(n + ".weight_meta", K / 32, 0, 256));
        ts.push_back(pairs(n + ".pairs"));
        ts.push_back(f16s(n + ".theta", { S, K / 2 }, -3.0f, 3.0f));
        ts.push_back(f16s(n + ".channel_scales", { 1, K }, 0.5f, 2.0f));
    }
    const std::string cfg = "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":"
                            "\"paroquant_m2xfp4\",\"format\":\"m2xfp4\",\"bits\":4,\"group_size\":128,"
                            "\"mx_block\":32,\"subgroup\":8,\"krot\":2}}";
    Checkpoint ck;
    REQUIRE_EQ(ck.open(write_checkpoint(ts, cfg)), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::ParoM2);
    Program prog;
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "g.weight", "u.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    REQUIRE(w.paro);
    CHECK(w.imported && !w.trivial);
    REQUIRE(rad_enc_valid(&w.enc));
    CHECK(rad_enc_is(&w.enc, "m2xfp4"));
    CHECK_EQ(std::string(w.enc.transform), std::string("givens"));
    CHECK_EQ(rad_enc_givens_parts(&w.enc), (int64_t)2);
    CHECK_EQ(w.rows, (int64_t)2 * N);
    REQUIRE_EQ(w.enc.n_planes, 8);
    CHECK_EQ(std::string(w.enc.plane[2].role), std::string("meta"));
    CHECK_EQ(w.enc.plane[2].dtype, (uint32_t)RAD_U8);
    CHECK_EQ(w.enc.plane[2].block[1], (int64_t)32);
    CHECK(ckpt_reads_any(w, { "u.weight_meta" }));

    // codes, exponents and metadata are the checkpoint's bytes, gate's rows then up's
    const std::vector<std::vector<uint8_t>> pl = read_planes(w);
    REQUIRE(!pl.empty());
    for (int k = 0; k < 3; ++k) {
        const T& g = ts[(size_t)k];
        const T& u = ts[(size_t)(6 + k)];
        CHECK_EQ(std::memcmp(pl[(size_t)k].data(), g.bytes.data(), g.bytes.size()), 0);
        CHECK_EQ(std::memcmp(pl[(size_t)k].data() + g.bytes.size(), u.bytes.data(), u.bytes.size()), 0);
    }
    // the rotation tables follow, as ParoMx's: part 1's stage 0 pairs in whole-row columns
    REQUIRE_EQ(std::string(w.enc.plane[3].role), std::string("t.pairs"));
    const int32_t* tp = (const int32_t*)pl[3].data();
    for (int64_t c = 0; c < K; ++c)
        CHECK_EQ(tp[S * K + c], (int32_t)(*(const int16_t*)(ts[9].bytes.data() + 2 * c)));

    // a piece without its metadata plane is refused by name
    {
        std::vector<T> no_meta;
        for (const T& t : ts)
            if (t.name != "u.weight_meta") no_meta.push_back(t);
        Checkpoint c2;
        REQUIRE_EQ(c2.open(write_checkpoint(no_meta, cfg)), RAD_OK);
        CkptWeight w2;
        why.clear();
        CHECK(ckpt_resolve(c2, prog, "gu", false, &w2, &why) != RAD_OK);
        CHECK(why.find("u.weight_meta") != std::string::npos);
    }
    // another subgroup width is not the grid this reads
    {
        std::string other = cfg;
        other.replace(other.find("\"subgroup\":8"), 12, "\"subgroup\":4");
        Checkpoint c3;
        REQUIRE_EQ(c3.open(write_checkpoint(ts, other)), RAD_OK);
        CHECK(c3.imports() == Checkpoint::Import::None);
        CHECK(c3.import_refusal().find("M2XFP4") != std::string::npos);
    }
}

/* ParoQuant int5-bitplane: low nibbles AWQ-packed along N (qweight [K, N/8], eight columns per
 * word in the order 0,2,4,6,1,3,5,7), a fifth-bit plane (qweight_hi [K, N/32], bit n % 32), and the
 * same two packings for the zero points. The logical [N, K] weight becomes u5 codes (a bit stream
 * along K), an f16 scale and a u8 zero per 128 of K, plus the rotation as `givens` tables. */
TEST(a_paroquant_int5_weight_is_relaid_row_by_row) {
    const int64_t N = 64, K = 256, G = K / 128;
    uint32_t rng = 777;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    std::vector<int> code((size_t)(N * K)), zero((size_t)(N * G));
    for (auto& c : code) c = (int)(next() % 32);
    for (auto& z : zero) z = (int)(next() % 32);
    auto pack_hi = [&](const std::vector<int>& v, int64_t rows) {
        T t{ "", "I32", { rows, N / 32 }, {} };
        t.bytes.assign((size_t)(rows * N / 32 * 4), 0);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t n = 0; n < N; ++n) {
                uint32_t w;
                uint8_t* p = t.bytes.data() + (r * (N / 32) + n / 32) * 4;
                std::memcpy(&w, p, 4);
                w |= (uint32_t)((v[(size_t)(n * rows + r)] >> 4) & 1) << (n % 32);
                std::memcpy(p, &w, 4);
            }
        return t;
    };
    const T qw = pack_awq("q.qweight", code, K, N), qz = pack_awq("q.qzeros", zero, G, N);
    T qwh = pack_hi(code, K), qzh = pack_hi(zero, G);
    qwh.name = "q.qweight_hi"; qzh.name = "q.qzeros_hi";
    T sc{ "q.scales", "F16", { G, N }, {} };
    for (int64_t i = 0; i < G * N; ++i) {
        const uint16_t h = rad_f32_to_f16(0.01f * (float)(1 + next() % 50));
        sc.bytes.push_back((uint8_t)(h & 0xff));
        sc.bytes.push_back((uint8_t)(h >> 8));
    }
    T pr{ "q.pairs", "I16", { 2, K }, {} };
    for (int64_t s = 0; s < 2; ++s)
        for (int64_t i = 0; i < K; ++i) {
            const int16_t v = (int16_t)(i % 128 ^ 1);                       // adjacent swap: a pairing
            pr.bytes.push_back((uint8_t)(v & 0xff));
            pr.bytes.push_back((uint8_t)(v >> 8));
        }
    T th{ "q.theta", "F16", { 2, K / 2 }, {} }, cs{ "q.channel_scales", "F16", { 1, K }, {} };
    for (int64_t i = 0; i < 2 * K / 2; ++i) { const uint16_t h = rad_f32_to_f16(0.3f); th.bytes.push_back(h & 0xff); th.bytes.push_back(h >> 8); }
    for (int64_t i = 0; i < K; ++i) { const uint16_t h = rad_f32_to_f16(1.5f); cs.bytes.push_back(h & 0xff); cs.bytes.push_back(h >> 8); }
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { qw, qwh, qz, qzh, sc, pr, th, cs },
        "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"paroquant\","
        "\"bits\":5,\"group_size\":128,\"krot\":2,\"format\":\"int5-bitplane\"}}"));
    CHECK(ck.imports() == Checkpoint::Import::ParoI5);
    CkptWeight w;
    REQUIRE_OK(resolve_one(ck, "w", "q.weight", &w));
    REQUIRE(w.paro && w.imported);
    CHECK_EQ(w.rows, N);
    CHECK_EQ(w.cols, K);
    REQUIRE(rad_enc_valid(&w.enc));
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_U5);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_F16);
    CHECK_EQ(w.enc.plane[2].dtype, (uint32_t)RAD_U8);
    const std::vector<std::vector<uint8_t>> pl = read_planes(w);
    REQUIRE(!pl.empty());
    const int64_t rb = rad_enc_row_bytes(RAD_U5, K);
    int bad = 0;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k)
            if ((int)rad_load_f32(pl[0].data() + n * rb, RAD_U5, k) != code[(size_t)(n * K + k)]) ++bad;
        for (int64_t g = 0; g < G; ++g) {
            if (pl[2][(size_t)(n * G + g)] != zero[(size_t)(n * G + g)]) ++bad;
            if (std::memcmp(pl[1].data() + (n * G + g) * 2, sc.bytes.data() + (g * N + n) * 2, 2) != 0) ++bad;
        }
    }
    CHECK_EQ(bad, 0);
}

/* Z-Lab's int4 (`paroquant`, bits 4, no `format`): the int5 test's AWQ nibbles without the
 * fifth-bit planes, as a fused gate|up whose two pieces each have their own rotation, so the weight
 * carries two parts. Codes and zeros come out row by row per piece; t.part ends each piece. */
TEST(a_paroquant_int4_fused_weight_is_two_rotated_parts) {
    const int64_t N = 32, K = 128, G = K / 128;
    uint32_t rng = 4242;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    auto f16s = [&](const std::string& name, std::vector<int64_t> shape, float v) {
        T t{ name, "F16", shape, {} };
        int64_t cnt = 1;
        for (int64_t d : shape) cnt *= d;
        const uint16_t h = rad_f32_to_f16(v);
        for (int64_t i = 0; i < cnt; ++i) { t.bytes.push_back((uint8_t)(h & 0xff)); t.bytes.push_back((uint8_t)(h >> 8)); }
        return t;
    };
    auto pairs = [&](const std::string& name, int shift) {
        T t{ name, "I16", { 1, K }, {} };
        for (int64_t i = 0; i < K; ++i) {
            const int16_t v = (int16_t)((i ^ shift) % 128);
            t.bytes.push_back((uint8_t)(v & 0xff));
            t.bytes.push_back((uint8_t)(v >> 8));
        }
        return t;
    };
    std::vector<T> ts;
    std::vector<int> code[2], zero[2];
    const char* names[2] = { "g", "u" };
    for (int p = 0; p < 2; ++p) {
        code[p].resize((size_t)(N * K));
        zero[p].resize((size_t)(N * G));
        for (auto& c : code[p]) c = (int)(next() % 16);
        for (auto& z : zero[p]) z = (int)(next() % 16);
        const std::string b = names[p];
        ts.push_back(pack_awq(b + ".qweight", code[p], K, N));
        ts.push_back(pack_awq(b + ".qzeros", zero[p], G, N));
        ts.push_back(f16s(b + ".scales", { G, N }, 0.01f * (float)(p + 1)));
        ts.push_back(pairs(b + ".pairs", p + 1));                         // adjacent / next-but-one swaps
        ts.push_back(f16s(b + ".theta", { 1, K / 2 }, 0.2f));
        ts.push_back(f16s(b + ".channel_scales", { 1, K }, 1.25f));
    }
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts,
        "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"paroquant\","
        "\"bits\":4,\"group_size\":128,\"krot\":1}}"));
    CHECK(ck.imports() == Checkpoint::Import::ParoI4);
    CkptWeight w;
    REQUIRE_OK(resolve_one(ck, map("gu", RAD_MAP_CONCAT, { "g.weight", "u.weight" }), &w));
    REQUIRE(w.paro && w.imported);
    CHECK_EQ(w.rows, 2 * N);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_U4);
    CHECK_EQ(rad_enc_givens_parts(&w.enc), (int64_t)2);
    const std::vector<std::vector<uint8_t>> pl = read_planes(w);
    REQUIRE(!pl.empty());
    const int64_t rb = rad_enc_row_bytes(RAD_U4, K);
    int bad = 0;
    for (int p = 0; p < 2; ++p)
        for (int64_t n = 0; n < N; ++n) {
            const int64_t r = p * N + n;
            for (int64_t k = 0; k < K; ++k)
                if ((int)rad_load_f32(pl[0].data() + r * rb, RAD_U4, k) != code[p][(size_t)(n * K + k)]) ++bad;
            for (int64_t g = 0; g < G; ++g)
                if (pl[2][(size_t)(r * G + g)] != zero[p][(size_t)(n * G + g)]) ++bad;
        }
    CHECK_EQ(bad, 0);
    const int tpart = rad_enc_find(&w.enc, "t.part");
    REQUIRE(tpart > 0);
    const int32_t* ends = (const int32_t*)pl[(size_t)tpart].data();
    CHECK_EQ(ends[0], (int32_t)N);
    CHECK_EQ(ends[1], (int32_t)(2 * N));
}

/* The composition is pinned by a hash of its bytes, so a container that stores "t.dense" serves the
 * same matrices as the kernel library's load-time composition from pairs and angles. Each matrix is
 * orthogonal to f16 accuracy. */
TEST(paro_dense_matrices_are_the_exact_composition) {
    const int64_t K = 256, P = 2, S = 3, PS = P * S, G = 128;
    std::vector<int32_t> pairs((size_t)(PS * K));
    std::vector<float> ang((size_t)(PS * K / 2));
    for (int64_t r = 0; r < PS; ++r) {
        const int64_t mul = 2 * r + 3, add = 17 * r + 5;                  /* odd multiplier: a permutation */
        for (int64_t c = 0; c < K; ++c)
            pairs[(size_t)(r * K + c)] = (int32_t)((c / G) * G + (c % G * mul + add) % G);
        for (int64_t j = 0; j < K / 2; ++j) ang[(size_t)(r * K / 2 + j)] = 0.37f * (float)(r + 1) - 0.011f * (float)j;
    }
    std::vector<uint16_t> t((size_t)(P * (K / G) * G * G));
    for (int64_t pt = 0; pt < P; ++pt)
        for (int64_t g = 0; g < K / G; ++g) {
            std::vector<int32_t> ia((size_t)(S * 64)), ib((size_t)(S * 64));
            std::vector<float> th((size_t)(S * 64));
            for (int64_t st = 0; st < S; ++st)
                for (int64_t j = 0; j < 64; ++j) {
                    const int64_t row = pt * S + st, o = st * 64 + j;
                    ia[(size_t)o] = pairs[(size_t)(row * K + g * G + 2 * j)] - (int32_t)(g * G);
                    ib[(size_t)o] = pairs[(size_t)(row * K + g * G + 2 * j + 1)] - (int32_t)(g * G);
                    th[(size_t)o] = ang[(size_t)(row * (K / 2) + g * 64 + j)];
                }
            paro_compose_dense(S, ia.data(), ib.data(), th.data(), t.data() + (pt * (K / G) + g) * G * G);
        }
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint8_t b : std::vector<uint8_t>((const uint8_t*)t.data(), (const uint8_t*)t.data() + t.size() * 2))
        h = (h ^ b) * 1099511628211ull;
    CHECK_EQ(h, (uint64_t)0x8e72bd2bb541c6e6ull);
    double worst = 0;
    for (int64_t pg = 0; pg < P * K / G; ++pg)
        for (int64_t i = 0; i < G; ++i) {
            double nrm = 0;
            for (int64_t j = 0; j < G; ++j) {
                const double v = rad_f16_to_f32(t[(size_t)((pg * G + j) * G + i)]);
                nrm += v * v;
            }
            worst = std::max(worst, std::fabs(nrm - 1.0));
        }
    CHECK(worst < 2e-3);
}

/* ================================================================== config.json, as each family spells it
 *
 * The typed fields of RadModelMeta size every tensor at declare, and a wrong one is not refused:
 * a model is sized from another number. Each family spells the same dimension its own way, so each
 * spelling is pinned. */
namespace {

struct ConfigCase {
    const char* what;
    const char* json;
    const char* arch;
    int64_t n_layers, n_embd, n_head, n_head_kv, head_dim, n_ff, n_vocab, n_ctx, n_expert,
            n_expert_used, n_expert_shared;
    double rms_eps, rope_theta;
    std::vector<std::pair<const char*, const char*>> keys;   /* free-form keys; null: absent */
};

}  /* namespace */

TEST(hyv3_static_kv_cache_scales_are_carried_into_model_metadata) {
    const std::string dir = fresh_dir();
    write_file(dir + "/config.json", R"({"model_type":"hy_v3","num_hidden_layers":1})");
    write_shard(dir + "/kv_cache_scales.safetensors", {
        cache_scale_f32("model.layers.0.self_attn.k_cache.scale", 0.0376674123f),
        cache_scale_f32("model.layers.0.self_attn.v_cache.scale", 0.0004359654f),
    });
    write_file(dir + "/model.safetensors.index.json",
               R"({"weight_map":{"model.layers.0.self_attn.k_cache.scale":"kv_cache_scales.safetensors","model.layers.0.self_attn.v_cache.scale":"kv_cache_scales.safetensors"}})");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    const char* k = ck.meta().get("hyv3.kv_cache.0.k_scale");
    const char* v = ck.meta().get("hyv3.kv_cache.0.v_scale");
    REQUIRE(k && v);
    CHECK(std::fabs(std::strtod(k, nullptr) - 0.0376674123) < 1e-9);
    CHECK(std::fabs(std::strtod(v, nullptr) - 0.0004359654) < 1e-10);
    std::filesystem::remove_all(dir);
}

TEST(hyv3_static_kv_cache_scales_reject_invalid_values_and_shapes) {
    const char* name = "model.layers.0.self_attn.k_cache.scale";
    std::vector<T> invalid;
    for (float value : {0.0f, -1.0f, NAN, INFINITY})
        invalid.push_back(cache_scale_f32(name, value));
    invalid.push_back(bf16(name, {1}, 1.0f));
    T nonscalar = cache_scale_f32(name, 1.0f);
    nonscalar.shape = {2};
    nonscalar.bytes.resize(8);
    invalid.push_back(std::move(nonscalar));
    for (const T& t : invalid) {
        const std::string dir = write_checkpoint({t},
            R"({"model_type":"hy_v3","num_hidden_layers":1})");
        Checkpoint ck;
        CHECK_EQ(ck.open(dir), RAD_E_FORMAT);
    }
    /* A true rank-zero scalar and a one-element vector both satisfy the checkpoint contract. */
    T scalar = cache_scale_f32(name, 0.5f);
    scalar.shape.clear();
    const std::string dir = write_checkpoint({scalar},
        R"({"model_type":"hy_v3","num_hidden_layers":1})");
    Checkpoint ck;
    CHECK_OK(ck.open(dir));
    const char* scale = ck.meta().get("hyv3.kv_cache.0.k_scale");
    REQUIRE(scale != nullptr);
    CHECK_EQ(std::strtod(scale, nullptr), 0.5);
}

TEST(config_json_fills_the_model_meta_as_each_family_spells_it) {
    const ConfigCase cases[] = {
        { "a multimodal MoE: text_config first, head_dim read rather than derived, the expert "
          "width as n_ff, rope_parameters",
          R"({"model_type":"qwen3_5_moe","tie_word_embeddings":false,"hidden_size":999,
              "text_config":{"hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,
                "head_dim":256,"num_hidden_layers":40,"moe_intermediate_size":512,
                "num_experts":256,"num_experts_per_tok":8,"shared_expert_intermediate_size":512,
                "rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":10000000},
                "max_position_embeddings":262144,"vocab_size":248320,
                "partial_rotary_factor":0.25},
              "vision_config":{"depth":27}})",
          "qwen35moe", 40, 2048, 16, 2, 256, 512, 248320, 262144, 256, 8, 1, 1e-6, 1e7,
          { { "partial_rotary_factor", "0.25" }, { "text_config.partial_rotary_factor", "0.25" },
            { "vision_config.depth", "27" }, { "tie_word_embeddings", "0" },
            { "hidden_size", "999" } } },
        { "a text MoE at the top level: kv heads default to the heads, head_dim derived, "
          "num_local_experts",
          R"({"model_type":"mixtral","hidden_size":4096,"num_attention_heads":32,
              "num_hidden_layers":32,"intermediate_size":14336,"num_local_experts":8,
              "num_experts_per_tok":2,"rope_theta":1000000.0,"rms_norm_eps":1e-05,
              "max_position_embeddings":32768,"vocab_size":32000})",
          "mixtral", 32, 4096, 32, 32, 128, 14336, 32000, 32768, 8, 2, 0, 1e-5, 1e6, {} },
        { "LFM2-VL: the wrapper maps to lfm2, norm_eps, arrays of strings, a bare key wins",
          R"({"model_type":"lfm2_vl","hidden_size":7,
              "text_config":{"hidden_size":1024,"norm_eps":1e-05,"num_attention_heads":16,
                "num_key_value_heads":8,"layer_types":["conv","full_attention","conv"]},
              "vision_config":{"hidden_size":768}})",
          "lfm2", 0, 1024, 16, 8, 64, 0, 0, 0, 0, 0, 0, 1e-5, 1e4,
          { { "layer_types", "conv full_attention conv" }, { "hidden_size", "7" },
            { "vision_config.hidden_size", "768" } } },
        { "LFM3: the rotary per attention class with its partial factor, the window, booleans; the "
          "typed theta is the default, which the plugin does not read",
          R"({"model_type":"lfm3","hidden_size":2048,"num_attention_heads":16,
              "num_key_value_heads":4,"head_dim":128,"num_hidden_layers":4,
              "intermediate_size":7680,"norm_eps":1e-05,"vocab_size":128000,
              "max_position_embeddings":262144,"conv_L_cache":7,"conv_bias":false,
              "use_sandwich_norm":true,"tie_word_embeddings":true,"sliding_window":256,
              "layer_types":["conv","full_attention","sliding_attention","conv"],
              "rope_parameters":{"full_attention":{"partial_rotary_factor":0.5,
                                                   "rope_theta":1000000.0,"rope_type":"default"},
                                 "sliding_attention":{"rope_theta":10000,"rope_type":"default"}}})",
          "lfm3", 4, 2048, 16, 4, 128, 7680, 128000, 262144, 0, 0, 0, 1e-5, 1e4,
          { { "layer_types", "conv full_attention sliding_attention conv" },
            { "rope_parameters.full_attention.rope_theta", "1000000" },
            { "rope_parameters.full_attention.partial_rotary_factor", "0.5" },
            { "rope_parameters.full_attention.rope_type", "default" },
            { "rope_parameters.sliding_attention.rope_theta", "10000" },
            { "rope_parameters.sliding_attention.partial_rotary_factor", nullptr },
            { "sliding_window", "256" }, { "conv_L_cache", "7" }, { "conv_bias", "0" },
            { "use_sandwich_norm", "1" }, { "tie_word_embeddings", "1" } } },
        { "Gemma 4 12B: the unified wrapper maps to gemma4, its model_type stays, null experts",
          R"({"model_type":"gemma4_unified","eos_token_id":[1,106],
              "text_config":{"model_type":"gemma4_unified_text","hidden_size":3840,
                "num_attention_heads":16,"num_key_value_heads":8,"num_global_key_value_heads":1,
                "head_dim":256,"global_head_dim":512,"num_hidden_layers":48,
                "intermediate_size":15360,"moe_intermediate_size":null,"num_experts":null,
                "rms_norm_eps":1e-06,"vocab_size":262144,"max_position_embeddings":262144,
                "rope_parameters":{"full_attention":{"rope_theta":1000000.0},
                                   "sliding_attention":{"rope_theta":10000.0}}},
              "vision_config":{"model_type":"gemma4_unified_vision"}})",
          "gemma4", 48, 3840, 16, 8, 256, 15360, 262144, 262144, 0, 0, 0, 1e-6, 1e4,
          { { "model_type", "gemma4_unified" }, { "global_head_dim", "512" },
            { "num_global_key_value_heads", "1" },
            { "rope_parameters.full_attention.rope_theta", "1000000" },
            { "vision_config.model_type", "gemma4_unified_vision" } } },
        { "rope_parameters wins over rope_theta",
          R"({"model_type":"llama","rope_theta":10000,"rope_parameters":{"rope_theta":5000000}})",
          "llama", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 5e6, {} },
        { "how values flatten: booleans, scalar arrays, objects of arrays dropped, null dropped, "
          "doubles to 17 digits, nested objects by dotted path",
          R"({"model_type":"x_y_z","_name_or_path":"org/model","flag":true,"off":false,
              "nums":[1,2,3],"mix":[1.5,"a",true],"objs":[{"a":1}],"nothing":null,
              "pi":3.141592653589793,"nested":{"deep":{"k":"v"}}})",
          "xyz", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 1e4,
          { { "flag", "1" }, { "off", "0" }, { "nums", "1 2 3" }, { "mix", "1.5 a 1" },
            { "objs", nullptr }, { "nothing", nullptr }, { "pi", "3.1415926535897931" },
            { "nested.deep.k", "v" } } },
    };
    for (const ConfigCase& c : cases) {
        const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) }, c.json);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        const MetaOwn& m = ck.meta();
        const RadModelMeta& t = m.m;
        const bool ok = m.arch == c.arch && t.n_layers == c.n_layers && t.n_embd == c.n_embd &&
                        t.n_head == c.n_head && t.n_head_kv == c.n_head_kv &&
                        t.head_dim == c.head_dim && t.n_ff == c.n_ff && t.n_vocab == c.n_vocab &&
                        t.n_ctx_train == c.n_ctx && t.n_expert == c.n_expert &&
                        t.n_expert_used == c.n_expert_used &&
                        t.n_expert_shared == c.n_expert_shared &&
                        t.rms_eps == (float)c.rms_eps && t.rope_theta == (float)c.rope_theta;
        if (!ok)
            std::fprintf(stderr, "    %s: arch %s layers %lld embd %lld heads %lld/%lld hd %lld "
                         "ff %lld vocab %lld ctx %lld experts %lld/%lld/%lld eps %g theta %g\n",
                         c.what, m.arch.c_str(), (long long)t.n_layers, (long long)t.n_embd,
                         (long long)t.n_head, (long long)t.n_head_kv, (long long)t.head_dim,
                         (long long)t.n_ff, (long long)t.n_vocab, (long long)t.n_ctx_train,
                         (long long)t.n_expert, (long long)t.n_expert_used,
                         (long long)t.n_expert_shared, (double)t.rms_eps, (double)t.rope_theta);
        CHECK(ok);
        for (const auto& [k, v] : c.keys) {
            const char* got = m.get(k);
            const bool kok = v ? (got && std::string(got) == v) : got == nullptr;
            if (!kok) std::fprintf(stderr, "    %s: key %s is %s\n", c.what, k, got ? got : "absent");
            CHECK(kok);
        }
        /* RadModelMeta's own table is published: every free-form key is in it. */
        CHECK_EQ(t.n_kv, (int)m.keys.size());
    }
    {
        Checkpoint ck;
        REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) },
            R"({"model_type":"x","_name_or_path":"org/model"})"));
        CHECK_EQ(ck.meta().name, std::string("org/model"));
    }
}

/* Nomic BERT names its dimensions n_layer, n_embd, n_head, n_inner and n_positions, its expert
 * count num_experts and its top-k moe_top_k, and its norm epsilon layer_norm_epsilon. Without the
 * fallbacks the engine refuses the checkpoint at startup and rad-convert sizes nothing. */
TEST(a_nomic_config_fills_the_meta_from_its_own_spellings) {
    const char* cfg =
        R"({"model_type":"nomic_bert","n_layer":12,"n_embd":768,"n_head":12,
            "n_inner":3072,"n_positions":2048,"vocab_size":250048,
            "layer_norm_epsilon":1e-05,"num_experts":8,"moe_top_k":2,
            "moe_every_n_layers":2,"rotary_emb_base":10000,"prenorm":false})";
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) }, cfg));
    const MetaOwn& m = ck.meta();
    CHECK_EQ(m.arch, std::string("nomicbert"));
    CHECK_EQ(m.m.n_layers, (int64_t)12);
    CHECK_EQ(m.m.n_embd, (int64_t)768);
    CHECK_EQ(m.m.n_head, (int64_t)12);
    CHECK_EQ(m.m.n_head_kv, (int64_t)12);
    CHECK_EQ(m.m.head_dim, (int64_t)64);
    CHECK_EQ(m.m.n_ff, (int64_t)3072);
    CHECK_EQ(m.m.n_vocab, (int64_t)250048);
    CHECK_EQ(m.m.n_ctx_train, (int64_t)2048);
    CHECK_EQ(m.m.n_expert, (int64_t)8);
    CHECK_EQ(m.m.n_expert_used, (int64_t)2);
    CHECK_EQ(m.m.rms_eps, 1e-5f);
    CHECK_EQ(m.m.rope_theta, 1e4f);
    CHECK_EQ(m.get("moe_every_n_layers"), std::string("2"));
    CHECK_EQ(m.get("num_experts"), std::string("8"));
    CHECK_EQ(m.get("rotary_emb_base"), std::string("10000"));
    CHECK_EQ(m.get("prenorm"), std::string("0"));
}

/* ================================================================== a table declared in pieces
 *
 * A table shipped as many shards is declared as several CONCAT maps under one name (each map holds
 * at most eight sources; arch/common/rad_arch.h, map_concat_shards). They join end to end in
 * declaration order: keeping only the first map, or reordering, gives a table that loads and
 * serves the wrong rows. */
TEST(a_concat_declared_in_pieces_joins_every_piece_in_order) {
    std::vector<T> ts;
    std::vector<std::string> names;
    for (int k = 0; k < 10; ++k) {
        names.push_back("t.shard_" + std::to_string(k) + ".weight");
        ts.push_back(bf16(names.back(), { 2, 4 }, 16.0f * (float)k));
    }
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, "{}"));
    Program prog;
    std::vector<const char*> first, second;
    for (int k = 0; k < 8; ++k) first.push_back(names[(size_t)k].c_str());
    for (int k = 8; k < 10; ++k) second.push_back(names[(size_t)k].c_str());
    prog.name_map.push_back(map("tab", RAD_MAP_CONCAT, first));
    prog.name_map.push_back(map("other", RAD_MAP_COPY, { names[0].c_str() }));
    prog.name_map.push_back(map("tab", RAD_MAP_CONCAT, second));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "tab", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    REQUIRE_EQ(w.rows, (int64_t)20);
    CHECK_EQ(w.cols, (int64_t)4);
    std::vector<float> f(20 * 4);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 20, f.data(), &why), RAD_OK);
    for (int k = 0; k < 10; ++k) {
        CHECK_EQ(f[(size_t)(2 * k * 4)], 16.0f * (float)k);            /* shard k's row 0 */
        CHECK_EQ(f[(size_t)((2 * k + 1) * 4 + 3)], 16.0f * (float)k + 7.0f);
    }
    std::vector<uint8_t> raw(20 * 4 * 2), want;
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 20, raw.data(), &why), RAD_OK);
    for (const T& t : ts) want.insert(want.end(), t.bytes.begin(), t.bytes.end());
    CHECK(raw == want);
    std::unordered_set<std::string> hit;
    CHECK(ckpt_reads_any(w, { names[9] }, &hit));
    CHECK(hit.count(names[9]) == 1);
}

/* ================================================================== GGUF as a source
 *
 * A GGUF tensor's dimensions are stored fastest first and are reversed once into the row-major
 * shape everything else uses; the legacy and Q4_K/Q6_K block types decode by their definitions. */
namespace {

using ggufw::GKv;
using ggufw::GTensor;
using ggufw::write_gguf;

uint16_t h16(float v) { return rad_f32_to_f16(v); }

/* Eight blocks of 32 (a [4, 64] tensor) of one legacy type, built from the format's definition:
 * block b has scale d_b and minimum m_b, and its element j the code q(b, j). `want` gets the
 * values the definition gives. */
GTensor legacy_blocks(const char* name, uint32_t type, std::vector<float>* want) {
    GTensor t{ name, type, { 64, 4 }, {} };
    want->assign(4 * 64, 0.0f);
    for (int b = 0; b < 8; ++b) {
        const float d = 0.5f + 0.25f * (float)b, m = -1.0f + 0.125f * (float)b;
        const uint16_t dh = h16(d), mh = h16(m);
        auto q = [&](int j, int bits) { return (j * 5 + b * 3) % (1 << bits); };
        std::vector<uint8_t> blk;
        auto push16 = [&](uint16_t v) { blk.push_back((uint8_t)v); blk.push_back((uint8_t)(v >> 8)); };
        float* out = want->data() + b * 32;
        switch (type) {
            case 8: {                                          /* Q8_0: d * q, q int8 */
                push16(dh);
                for (int j = 0; j < 32; ++j) {
                    const int v = (j * 37 + b * 11) % 255 - 127;
                    blk.push_back((uint8_t)(int8_t)v);
                    out[j] = d * (float)v;
                }
                break;
            }
            case 2: case 3: {                                  /* Q4_0: d (q - 8); Q4_1: d q + m */
                push16(dh);
                if (type == 3) push16(mh);
                for (int j = 0; j < 16; ++j) blk.push_back((uint8_t)(q(j, 4) | (q(j + 16, 4) << 4)));
                for (int j = 0; j < 32; ++j)
                    out[j] = type == 2 ? d * (float)(q(j, 4) - 8) : d * (float)q(j, 4) + m;
                break;
            }
            default: {                                         /* Q5_0: d (q - 16); Q5_1: d q + m */
                push16(dh);
                if (type == 7) push16(mh);
                uint32_t qh = 0;
                for (int j = 0; j < 32; ++j) qh |= (uint32_t)((q(j, 5) >> 4) & 1) << j;
                for (int k = 0; k < 4; ++k) blk.push_back((uint8_t)(qh >> (8 * k)));
                for (int j = 0; j < 16; ++j)
                    blk.push_back((uint8_t)((q(j, 5) & 15) | ((q(j + 16, 5) & 15) << 4)));
                for (int j = 0; j < 32; ++j)
                    out[j] = type == 6 ? d * (float)(q(j, 5) - 16) : d * (float)q(j, 5) + m;
                break;
            }
        }
        t.bytes.insert(t.bytes.end(), blk.begin(), blk.end());
    }
    return t;
}

std::vector<GKv> llama_kvs(int64_t file_type) {
    std::vector<GKv> kvs = {
        { "general.architecture", 8, 0, { "llama" } },
        { "llama.block_count", 4, 3, {} },
        { "llama.embedding_length", 4, 64, {} },
        { "llama.attention.head_count", 4, 4, {} },
        { "llama.attention.head_count_kv", 4, 2, {} },
        { "llama.attention.key_length", 4, 32, {} },
        { "llama.feed_forward_length", 4, 128, {} },
        { "llama.context_length", 4, 4096, {} },
        { "llama.expert_count", 4, 8, {} },
        { "llama.expert_used_count", 4, 2, {} },
        { "llama.attention.layer_norm_rms_epsilon", 6, 1.0 / 1024, {} },
        { "llama.rope.freq_base", 6, 500000, {} },
        { "tokenizer.ggml.tokens", 9, 0, { "a", "b", "c", "<s>", "</s>" } },
    };
    if (file_type >= 0) kvs.push_back({ "general.file_type", 4, (double)file_type, {} });
    return kvs;
}

/* llama.cpp's dequantize_row_iq2_xxs (ggml-quants.c at 06938ac12, the commit libquant's port
 * names), over the core's copies of its tables: quant_ggml_test holds those to libquant's, which
 * are llama.cpp's. `k` values, a whole number of 66-byte blocks. */
void ref_dequant_iq2_xxs(const uint8_t* blocks, float* y, int64_t k) {
    static const uint8_t kmask_iq2xs[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    for (int64_t i = 0; i < k / 256; ++i) {
        const uint8_t* x = blocks + 66 * i;
        const float d = rad_f16_to_f32((uint16_t)(x[0] | x[1] << 8));
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32[2];
            std::memcpy(aux32, x + 2 + 8 * ib32, 8);
            const uint8_t* aux8 = (const uint8_t*)aux32;
            const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(lq::ggml::iq2xxs_grid + aux8[l]);
                const uint8_t signs = lq::ggml::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                for (int j = 0; j < 8; ++j)
                    y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

}  /* namespace */

/* The IQ2_XXS GGUF (Nemotron-3.5-Bolt's 2-bit release ships in this format) imports as the
 * engine's affine planes, and its decode gives llama.cpp's dequantize_row_iq2_xxs values. */
TEST(a_gguf_iq2_xxs_tensor_imports_and_decodes_as_llama_cpp) {
    const std::string dir = fresh_dir();
    const std::string path = dir + "/m.gguf";
    /* [2, 512]: two rows of two blocks each; seeded random blocks, finite f16 scales. */
    const int R = 2, C = 512, nb = R * (C / 256);
    uint64_t seed = 0x4951325858535F43ull;
    auto rnd = [&]() {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return seed >> 33;
    };
    std::vector<uint8_t> blocks((size_t)nb * 66);
    for (uint8_t& b : blocks) b = (uint8_t)rnd();
    for (int b = 0; b < nb; ++b) {
        const uint16_t d = rad_f32_to_f16(0.5f + 0.125f * (float)b);
        blocks[b * 66] = (uint8_t)d;
        blocks[b * 66 + 1] = (uint8_t)(d >> 8);
    }
    GTensor t{ "t.iq2_xxs", 16, { 512, 2 }, blocks };
    write_gguf(path, llama_kvs(1), { t });
    Checkpoint ck;
    REQUIRE_EQ(ck.open(path), RAD_OK);
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "t.iq2_xxs", "t.iq2_xxs", &w, &why));
    CHECK(w.imported);
    CHECK(!w.trivial);
    CHECK(has(w.why, "iq2_xxs"));
    CHECK_EQ(w.shape[0], (int64_t)R);
    CHECK_EQ(w.shape[1], (int64_t)C);
    CHECK_EQ(w.enc.plane[1].kind, (uint32_t)RAD_PLANE_TABLE);
    char en[128];
    rad_enc_format(&w.enc, en, sizeof en);
    CHECK(has(en, "grid"));
    std::vector<float> f((size_t)R * C);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, R, f.data(), &why), RAD_OK);
    std::vector<float> ref(f.size());
    ref_dequant_iq2_xxs(blocks.data(), ref.data(), R * C);
    int bad = 0;
    for (size_t i = 0; i < f.size(); ++i) bad += f[i] != ref[i];
    CHECK_EQ(bad, 0);
    /* A row range inside the second row: the table's requested rows come out of the table. */
    std::vector<float> one(C);
    REQUIRE_EQ(ckpt_rows_f32(w, 1, 1, one.data(), &why), RAD_OK);
    bad = 0;
    for (int j = 0; j < C; ++j) bad += one[j] != ref[C + j];
    CHECK_EQ(bad, 0);
}

TEST(a_gguf_tensor_is_row_major_and_its_legacy_blocks_decode_by_definition) {
    const std::string dir = fresh_dir();
    const std::string path = dir + "/m.gguf";
    std::vector<float> w8, w40, w41, w50, w51;
    std::vector<uint8_t> q4k(144, 0);
    const uint16_t q4d = h16(0.5f), q4min = h16(0.25f);
    std::memcpy(q4k.data(), &q4d, 2);
    std::memcpy(q4k.data() + 2, &q4min, 2);
    const uint8_t q4scales[12] = {0x41, 0x42, 0x43, 0x44, 0x45, 0x46,
                                   0x47, 0x48, 0x21, 0x32, 0x43, 0x54};
    std::memcpy(q4k.data() + 4, q4scales, sizeof q4scales);
    q4k[16] = 0x21;       /* low/high nibbles of values 0 and 32 */
    q4k[16 + 64] = 0x32;  /* values 128 and 160, including packed high scale bits */
    GTensor k4{ "t.q4_k", 12, { 256, 1 }, q4k };
    std::vector<uint8_t> q6k(210, 0);
    const uint16_t q6d = h16(0.5f);
    std::memcpy(q6k.data() + 208, &q6d, 2);
    q6k[0] = 0x21; q6k[32] = 0x43; q6k[128] = 0xD3;
    q6k[192] = 2; q6k[194] = 3; q6k[196] = 4; q6k[198] = 5;
    GTensor k6{ "t.q6_k", 14, { 256, 1 }, q6k };
    GTensor f16{ "t.f16", 1, { 64, 4, 2 }, {} };
    for (int i = 0; i < 64 * 4 * 2; ++i) {
        const uint16_t v = h16((float)i * 0.5f);
        f16.bytes.push_back((uint8_t)v);
        f16.bytes.push_back((uint8_t)(v >> 8));
    }
    write_gguf(path, llama_kvs(7),
               { legacy_blocks("t.q8_0", 8, &w8), legacy_blocks("t.q4_0", 2, &w40),
                 legacy_blocks("t.q4_1", 3, &w41), legacy_blocks("t.q5_0", 6, &w50),
                 legacy_blocks("t.q5_1", 7, &w51), k4, k6, f16 });
    Checkpoint ck;
    REQUIRE_EQ(ck.open(path), RAD_OK);
    CHECK(ck.is_gguf());
    CHECK_EQ(ck.dir(), dir);

    Program prog;
    const struct { const char* name; const std::vector<float>* want; } legacy[] = {
        { "t.q8_0", &w8 }, { "t.q4_0", &w40 }, { "t.q4_1", &w41 }, { "t.q5_0", &w50 },
        { "t.q5_1", &w51 } };
    for (const auto& l : legacy) prog.name_map.push_back(map(l.name, RAD_MAP_COPY, { l.name }));
    prog.name_map.push_back(map("t.q4_k", RAD_MAP_COPY, { "t.q4_k" }));
    prog.name_map.push_back(map("t.q6_k", RAD_MAP_COPY, { "t.q6_k" }));
    prog.name_map.push_back(map("t.f16", RAD_MAP_COPY, { "t.f16" }));
    std::string why;
    for (const auto& l : legacy) {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, l.name, false, &w, &why), RAD_OK);
        CHECK(!w.trivial);                                  /* a block type is converted */
        CHECK(has(w.why, "GGUF"));
        CHECK_EQ(w.rank, 2u);
        CHECK_EQ(w.shape[0], (int64_t)4);                   /* ne [64, 4] is [4, 64] */
        CHECK_EQ(w.shape[1], (int64_t)64);
        std::vector<float> f(4 * 64);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 4, f.data(), &why), RAD_OK);
        int bad = 0;
        for (size_t i = 0; i < f.size(); ++i) bad += f[i] != (*l.want)[i];
        if (bad) std::fprintf(stderr, "    %s: %d value(s) differ\n", l.name, bad);
        CHECK_EQ(bad, 0);
        std::vector<float> row(64);                         /* one row at an offset */
        REQUIRE_EQ(ckpt_rows_f32(w, 3, 1, row.data(), &why), RAD_OK);
        CHECK_EQ(row[63], (*l.want)[3 * 64 + 63]);
    }
    {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "t.q4_k", false, &w, &why), RAD_OK);
        CHECK_EQ(w.shape[0], (int64_t)1);
        CHECK_EQ(w.shape[1], (int64_t)256);
        std::vector<float> f(256);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 1, f.data(), &why), RAD_OK);
        CHECK_EQ(f[0], -0.75f);
        CHECK_EQ(f[32], 0.5f);
        CHECK_EQ(f[128], 12.5f);
        CHECK_EQ(f[160], 22.25f);
    }
    {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "t.q6_k", false, &w, &why), RAD_OK);
        std::vector<float> f(256);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 1, f.data(), &why), RAD_OK);
        CHECK_EQ(f[0], 17.0f);
        CHECK_EQ(f[32], -43.5f);
        CHECK_EQ(f[64], -28.0f);
        CHECK_EQ(f[96], 50.0f);
    }
    {
        /* A plain f16 tensor of rank 3 is trivial and reversed in every dimension. */
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "t.f16", false, &w, &why), RAD_OK);
        CHECK(w.trivial);
        REQUIRE_EQ(w.rank, 3u);
        CHECK_EQ(w.shape[0], (int64_t)2);
        CHECK_EQ(w.shape[1], (int64_t)4);
        CHECK_EQ(w.shape[2], (int64_t)64);
        std::vector<float> f(64);
        REQUIRE_EQ(ckpt_rows_f32(w, 5, 1, f.data(), &why), RAD_OK);   /* stack 1, row 1 */
        CHECK_EQ(f[3], (float)(5 * 64 + 3) * 0.5f);
    }

    /* The header fills RadModelMeta from the architecture's keys. */
    const RadModelMeta& m = ck.meta().m;
    CHECK_EQ(ck.meta().arch, std::string("llama"));
    CHECK_EQ(m.n_layers, (int64_t)3);
    CHECK_EQ(m.n_embd, (int64_t)64);
    CHECK_EQ(m.n_head, (int64_t)4);
    CHECK_EQ(m.n_head_kv, (int64_t)2);
    CHECK_EQ(m.head_dim, (int64_t)32);
    CHECK_EQ(m.n_ff, (int64_t)128);
    CHECK_EQ(m.n_ctx_train, (int64_t)4096);
    CHECK_EQ(m.n_expert, (int64_t)8);
    CHECK_EQ(m.n_expert_used, (int64_t)2);
    CHECK_EQ(m.rms_eps, 1.0f / 1024);
    CHECK_EQ(m.rope_theta, 500000.0f);
    CHECK_EQ(m.n_vocab, (int64_t)5);
    /* A drafter merges into a safetensors target's namespace only. */
    CHECK_EQ(ck.add_draft(dir, "draft."), (int)RAD_E_UNSUPPORTED);
    /* A quantised file type names its quantisation; the float ones and none select bf16. */
    CHECK_EQ(ck.meta().quant, std::string("gguf_ftype_7"));
    for (const int64_t ft : { (int64_t)0, (int64_t)1, (int64_t)32, (int64_t)-1 }) {
        const std::string p2 = dir + "/ft" + std::to_string(ft + 1) + ".gguf";
        write_gguf(p2, llama_kvs(ft), { k4 });
        Checkpoint c2;
        REQUIRE_EQ(c2.open(p2), RAD_OK);
        CHECK_EQ(c2.meta().quant, std::string());
    }
}

namespace {

/* `rows` x `cols` blocks of Q4_K (type 12) or Q6_K (type 14) with arbitrary quants and scales and
 * finite f16 super-scales: random bits there would make NaNs, which equal nothing. */
GTensor k_blocks(const char* name, uint32_t type, int64_t rows, int64_t cols, uint32_t seed) {
    GTensor t{ name, type, { (uint64_t)cols, (uint64_t)rows }, {} };
    uint32_t x = seed;
    auto fill = [&](int n) {
        for (int i = 0; i < n; ++i) {
            x = x * 1664525u + 1013904223u;
            t.bytes.push_back((uint8_t)(x >> 24));
        }
    };
    auto push16 = [&](float v) {
        const uint16_t h = h16(v);
        t.bytes.push_back((uint8_t)h);
        t.bytes.push_back((uint8_t)(h >> 8));
    };
    for (int64_t b = 0; b < rows * cols / 256; ++b) {
        const float d = 0.0625f * (float)(1 + (b + seed) % 7);
        if (type == 12) {
            push16(d);
            push16(d / 2);
            fill(12 + 128);
        } else {
            fill(128 + 64 + 16);
            push16(d);
        }
    }
    return t;
}

/* Every plane of `w` through ckpt_plane_rows, and the weight those planes decode to. */
void read_planes(const CkptWeight& w, std::vector<std::vector<uint8_t>>* planes,
                 std::vector<float>* values) {
    std::string why;
    planes->assign((size_t)w.enc.n_planes, {});
    const void* data[RAD_ENC_MAX_PLANES] = { nullptr };
    for (int k = 0; k < w.enc.n_planes; ++k) {
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&w.enc.plane[k], w.rows, w.cols, &pr, &pc);
        (*planes)[(size_t)k].resize((size_t)(pr * rad_enc_row_bytes(w.enc.plane[k].dtype, pc)));
        CHECK_EQ(ckpt_plane_rows(w, k, 0, pr, (*planes)[(size_t)k].data(), &why), (int)RAD_OK);
        data[k] = (*planes)[(size_t)k].data();
    }
    EncodedView v;
    enc_view(w.enc, w.rows, w.cols, data, &v);
    values->assign((size_t)(w.rows * w.cols), 0.0f);
    CHECK_EQ(enc_decode_rows(v, 0, w.rows, values->data(), &why), (int)RAD_OK);
}

/* The planes of `w` decode to exactly what the block definition gives (ckpt_rows_f32). */
void check_planes_decode_by_definition(const CkptWeight& w) {
    std::vector<std::vector<uint8_t>> planes;
    std::vector<float> got, want((size_t)(w.rows * w.cols));
    std::string why;
    read_planes(w, &planes, &got);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, w.rows, want.data(), &why), (int)RAD_OK);
    int bad = 0, nonzero = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        bad += !(got[i] == want[i]);
        nonzero += want[i] != 0.0f;
    }
    if (bad) std::fprintf(stderr, "    %d of %zu value(s) differ\n", bad, want.size());
    CHECK_EQ(bad, 0);
    CHECK(nonzero > (int)want.size() / 2);
}

}  /* namespace */

TEST(a_gguf_q8_0_q4_k_or_q6_k_tensor_is_imported_as_its_planes) {
    const std::string path = fresh_dir() + "/m.gguf";
    std::vector<float> w8, w51;
    const GTensor q8 = legacy_blocks("t.q8_0", 8, &w8);
    const GTensor q51 = legacy_blocks("t.q5_1", 7, &w51);
    const GTensor g = k_blocks("g", 12, 2, 512, 1), u = k_blocks("u", 12, 3, 512, 2);
    const GTensor s = k_blocks("s", 12, 2, 256, 3), k6 = k_blocks("k6", 14, 2, 256, 4);
    const GTensor q5{ "t.q5_k", 13, { 256, 1 }, std::vector<uint8_t>(176, 0) };
    write_gguf(path, llama_kvs(15), { q8, q51, g, u, s, k6, q5 });
    Checkpoint ck;
    REQUIRE_EQ(ck.open(path), RAD_OK);
    Program prog;
    prog.name_map.push_back(map("t.q8_0", RAD_MAP_COPY, { "t.q8_0" }));
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "g", "u" }));
    prog.name_map.push_back(map("s", RAD_MAP_COPY, { "s" }));
    prog.name_map.push_back(map("k6", RAD_MAP_COPY, { "k6" }));
    prog.name_map.push_back(map("mix", RAD_MAP_CONCAT, { "s", "k6" }));
    prog.name_map.push_back(map("across", RAD_MAP_CONCAT, { "g", "s" }, {}, 1));
    prog.name_map.push_back(map("t.q5_k", RAD_MAP_COPY, { "t.q5_k" }));
    prog.name_map.push_back(map("t.q5_1", RAD_MAP_COPY, { "t.q5_1" }));
    std::string why;

    /* Q8_0: the codes plane is each block's quants and the scale plane its d, byte for byte. */
    {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "t.q8_0", false, &w, &why), RAD_OK);
        CHECK(w.imported && w.ggml_blocks);
        CHECK(!w.trivial);
        CHECK(has(w.why, "GGUF"));
        REQUIRE(rad_enc_valid(&w.enc));
        REQUIRE_EQ(w.enc.n_planes, 2);
        std::vector<std::vector<uint8_t>> planes;
        std::vector<float> f;
        read_planes(w, &planes, &f);
        REQUIRE_EQ(planes[0].size(), (size_t)(8 * 32));
        REQUIRE_EQ(planes[1].size(), (size_t)(8 * 2));
        int bad = 0;
        for (int b = 0; b < 8; ++b) {
            bad += std::memcmp(planes[0].data() + 32 * b, q8.bytes.data() + 34 * b + 2, 32) != 0;
            bad += std::memcmp(planes[1].data() + 2 * b, q8.bytes.data() + 34 * b, 2) != 0;
        }
        CHECK_EQ(bad, 0);
        int differ = 0;
        for (size_t i = 0; i < w8.size(); ++i) differ += f[i] != w8[i];
        CHECK_EQ(differ, 0);
    }

    /* Q5_1: the fifth bit joins the codes plane, and d and m become one f16 each a 32. */
    {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "t.q5_1", false, &w, &why), RAD_OK);
        CHECK(w.imported && w.ggml_blocks);
        REQUIRE(rad_enc_valid(&w.enc));
        REQUIRE_EQ(w.enc.n_planes, 3);
        check_planes_decode_by_definition(w);
        std::vector<std::vector<uint8_t>> planes;
        std::vector<float> f;
        read_planes(w, &planes, &f);
        REQUIRE_EQ(planes[0].size(), (size_t)(8 * 20));
        REQUIRE_EQ(planes[1].size(), (size_t)(8 * 2));
        REQUIRE_EQ(planes[2].size(), (size_t)(8 * 2));
        int differ = 0;
        for (size_t i = 0; i < w51.size(); ++i) differ += f[i] != w51[i];
        CHECK_EQ(differ, 0);
    }

    /* Q4_K, gate and up joined along rows: the planes decode to the block definition, and a
     * range that starts in the first piece and ends in the second is the same bytes. */
    {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
        CHECK(w.imported && w.ggml_blocks);
        CHECK(!w.trivial);
        CHECK_EQ(w.rows, (int64_t)5);
        CHECK_EQ(w.cols, (int64_t)512);
        REQUIRE(rad_enc_valid(&w.enc));
        REQUIRE_EQ(w.enc.n_planes, 5);
        check_planes_decode_by_definition(w);
        std::vector<std::vector<uint8_t>> planes;
        std::vector<float> f;
        read_planes(w, &planes, &f);
        for (int k = 0; k < w.enc.n_planes; ++k) {
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&w.enc.plane[k], w.rows, w.cols, &pr, &pc);
            const int64_t rb = rad_enc_row_bytes(w.enc.plane[k].dtype, pc);
            std::vector<uint8_t> part((size_t)(3 * rb));
            REQUIRE_EQ(ckpt_plane_rows(w, k, 1, 3, part.data(), &why), RAD_OK);
            CHECK_EQ(std::memcmp(part.data(), planes[(size_t)k].data() + rb, part.size()), 0);
        }
    }

    /* A row of one block ends its 6-bit planes mid-word. */
    {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "s", false, &w, &why), RAD_OK);
        CHECK(w.imported && w.ggml_blocks);
        check_planes_decode_by_definition(w);
    }

    /* Q6_K. */
    {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "k6", false, &w, &why), RAD_OK);
        CHECK(w.imported && w.ggml_blocks);
        CHECK(!w.trivial);
        REQUIRE(rad_enc_valid(&w.enc));
        REQUIRE_EQ(w.enc.n_planes, 3);
        check_planes_decode_by_definition(w);
    }

    /* What it does not import keeps the GGUF reason. */
    {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "mix", false, &w, &why), RAD_OK);
        CHECK(!w.imported && !w.ggml_blocks && !w.trivial);
        CHECK(has(w.why, "different block types"));
        REQUIRE_EQ(ckpt_resolve(ck, prog, "across", false, &w, &why), RAD_OK);
        CHECK(!w.imported && !w.ggml_blocks && !w.trivial);
        CHECK(has(w.why, "joined along a column"));
        REQUIRE_EQ(ckpt_resolve(ck, prog, "t.q5_k", false, &w, &why), RAD_OK);
        CHECK(!w.imported && !w.ggml_blocks && !w.trivial);
        CHECK(has(w.why, "GGUF"));
    }
}

/* llama.cpp stacks an MoE's experts in one rank-3 tensor of blocks, and an expert's gate|up is two
 * dim-0 slices joined along rows: their planes are those of the same blocks stored on their own. */
TEST(a_slice_of_a_stacked_gguf_block_tensor_is_imported_as_its_planes) {
    const std::string path = fresh_dir() + "/m.gguf";
    const int64_t E = 4, N = 3, K = 512;
    GTensor gate = k_blocks("gate_exps", 12, E * N, K, 5);
    GTensor up = k_blocks("up_exps", 12, E * N, K, 6);
    gate.ne = up.ne = { (uint64_t)K, (uint64_t)N, (uint64_t)E };
    const size_t eb = gate.bytes.size() / E;
    GTensor own{ "gu2", 12, { (uint64_t)K, (uint64_t)(2 * N) }, {} };
    own.bytes.assign(gate.bytes.begin() + 2 * eb, gate.bytes.begin() + 3 * eb);
    own.bytes.insert(own.bytes.end(), up.bytes.begin() + 2 * eb, up.bytes.begin() + 3 * eb);
    write_gguf(path, llama_kvs(15), { gate, up, own });
    Checkpoint ck;
    REQUIRE_EQ(ck.open(path), RAD_OK);
    Program prog;
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "gate_exps", "up_exps" }, { 2, 2 }));
    prog.name_map.push_back(map("gu2", RAD_MAP_COPY, { "gu2" }));
    std::string why;
    CkptWeight w, o;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu2", false, &o, &why), RAD_OK);
    CHECK(w.imported && w.ggml_blocks);
    CHECK_EQ(w.rows, 2 * N);
    CHECK_EQ(w.cols, K);
    REQUIRE(rad_enc_equal(&w.enc, &o.enc));
    std::vector<std::vector<uint8_t>> got, want;
    std::vector<float> fg, fo;
    read_planes(w, &got, &fg);
    read_planes(o, &want, &fo);
    for (int k = 0; k < w.enc.n_planes; ++k) CHECK(got[(size_t)k] == want[(size_t)k]);
}

/* llama.cpp stores the delta net's value heads tiled (GGUF head r*Hk + k is the release's k*R + r);
 * qwen4exp_layouts regroups every value-indexed tensor into the release's grouped order, which the
 * kernels' hv / R pairing reads. Hk = 2, Hv = 6 (R = 3, the release's ratio), 32-wide heads so
 * ssm_out's Q8_0 columns move as whole blocks. Each source byte is distinct, so the check is that
 * grouped head h holds exactly GGUF head (h % R) * Hk + h / R's bytes, everything else untouched,
 * and that A_log is derived from the regrouped ssm_a. */
TEST(a_qwen4exp_gguf_regroups_its_tiled_value_heads) {
    const int64_t hk = 2, hv = 6, R = 3, dk = 32, dv = 32, H = 64;
    const int64_t inner = hv * dv, conv = 2 * hk * dk + inner;
    auto fill = [](GTensor* t, size_t n, uint32_t seed) {
        t->bytes.resize(n);
        for (size_t i = 0; i < n; ++i) t->bytes[i] = (uint8_t)(i * 131u + seed * 17u + (i >> 8));
    };
    auto q8 = [&](const std::string& name, int64_t rows, int64_t cols, uint32_t seed) {
        GTensor t{ name, 8, { (uint64_t)cols, (uint64_t)rows }, {} };
        fill(&t, (size_t)(rows * cols / 32 * 34), seed);
        return t;
    };
    auto f32 = [&](const std::string& name, std::vector<uint64_t> ne, uint32_t seed) {
        GTensor t{ name, 0, ne, {} };
        size_t n = 1;
        for (uint64_t d : ne) n *= (size_t)d;
        fill(&t, n * 4, seed);
        return t;
    };
    std::vector<GTensor> ts = {
        q8("blk.0.attn_qkv.weight", conv, H, 1),
        q8("blk.0.attn_gate.weight", inner, H, 2),
        q8("blk.0.ssm_out.weight", H, inner, 3),
        f32("blk.0.ssm_alpha.weight", { (uint64_t)H, (uint64_t)hv }, 4),
        f32("blk.0.ssm_beta.weight", { (uint64_t)H, (uint64_t)hv }, 5),
        f32("blk.0.ssm_conv1d.weight", { 4, (uint64_t)conv }, 6),
        f32("blk.0.ssm_dt.bias", { (uint64_t)hv }, 7),
        f32("blk.0.ssm_a", { (uint64_t)hv }, 8),
    };
    for (int64_t i = 0; i < hv; ++i) {                 /* -exp(A_log): every entry negative */
        const float v = -1.0f - (float)i;
        std::memcpy(ts.back().bytes.data() + i * 4, &v, 4);
    }
    const std::vector<GKv> kvs = {
        { "general.architecture", 8, 0, { "qwen4exp" } },
        { "qwen4exp.block_count", 4, 1, {} },
        { "qwen4exp.embedding_length", 4, (double)H, {} },
        { "qwen4exp.vocab_size", 4, 4, {} },
        { "qwen4exp.ssm.group_count", 4, (double)hk, {} },
        { "qwen4exp.ssm.time_step_rank", 4, (double)hv, {} },
        { "qwen4exp.ssm.inner_size", 4, (double)inner, {} },
        { "qwen4exp.ssm.state_size", 4, (double)dk, {} },
        { "qwen4exp.attention.compress_ratios", 9, 0, {}, { 1, 4 } },
    };
    const std::string path = fresh_dir() + "/qwen4exp-vheads.gguf";
    write_gguf(path, kvs, ts);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(path), RAD_OK);

    auto src = [&](const char* name) -> const GTensor* {
        for (const GTensor& t : ts) if (t.name == name) return &t;
        return nullptr;
    };
    /* `outer` stretches `pitch` apart, each with hv units of `unit` bytes from `base`. */
    auto check = [&](const char* name, int64_t outer, int64_t pitch, int64_t base, int64_t unit) {
        const GTensor* gp = src(name);
        REQUIRE(gp != nullptr);
        const GTensor& g = *gp;
        const SrcTensor* t = ck.find(name);
        REQUIRE(t != nullptr);
        REQUIRE_EQ(t->bytes, (int64_t)g.bytes.size());
        const uint8_t* got = (const uint8_t*)t->data;
        std::vector<uint8_t> want = g.bytes;
        for (int64_t o = 0; o < outer; ++o)
            for (int64_t h = 0; h < hv; ++h) {
                const int64_t p = (h % R) * hk + h / R;
                std::memcpy(want.data() + o * pitch + base + h * unit,
                            g.bytes.data() + o * pitch + base + p * unit, (size_t)unit);
            }
        CHECK(std::memcmp(got, want.data(), want.size()) == 0);
        CHECK(std::memcmp(got, g.bytes.data(), g.bytes.size()) != 0);
    };
    const int64_t q8row = H / 32 * 34;
    check("blk.0.attn_qkv.weight", 1, 0, 2 * hk * dk * q8row, dv * q8row);
    check("blk.0.attn_gate.weight", 1, 0, 0, dv * q8row);
    check("blk.0.ssm_out.weight", H, inner / 32 * 34, 0, dv / 32 * 34);
    check("blk.0.ssm_alpha.weight", 1, 0, 0, H * 4);
    check("blk.0.ssm_beta.weight", 1, 0, 0, H * 4);
    check("blk.0.ssm_conv1d.weight", 1, 0, 2 * hk * dk * 16, dv * 16);
    check("blk.0.ssm_dt.bias", 1, 0, 0, 4);
    check("blk.0.ssm_a", 1, 0, 0, 4);
    /* A_log from the regrouped ssm_a: grouped head h is GGUF head (h % R) * Hk + h / R. */
    const SrcTensor* al = ck.find("blk.0.ssm_a_log");
    REQUIRE(al != nullptr);
    for (int64_t h = 0; h < hv; ++h) {
        const int64_t p = (h % R) * hk + h / R;
        CHECK_EQ(((const float*)al->data)[h], std::log(1.0f + (float)p));
    }

    /* A K-quant ssm_out (Hv = 8 heads of 32 columns under one 256-wide super-block a row) cannot
     * move a head's columns as bytes: where no decoder reads the type (q2_K here) it is refused,
     * not re-quantised. A type with a decoder is read as f32 (the next case). */
    const std::vector<GKv> kkvs = {
        { "general.architecture", 8, 0, { "qwen4exp" } },
        { "qwen4exp.block_count", 4, 1, {} },
        { "qwen4exp.embedding_length", 4, (double)H, {} },
        { "qwen4exp.vocab_size", 4, 4, {} },
        { "qwen4exp.ssm.group_count", 4, (double)hk, {} },
        { "qwen4exp.ssm.time_step_rank", 4, 8, {} },
        { "qwen4exp.ssm.inner_size", 4, 256, {} },
        { "qwen4exp.ssm.state_size", 4, (double)dk, {} },
        { "qwen4exp.attention.compress_ratios", 9, 0, {}, { 1, 4 } },
    };
    if (!lq::ggml::dequant_of(10)) {
        GTensor kout{ "blk.0.ssm_out.weight", 10, { 256, (uint64_t)H }, {} };
        kout.bytes.assign((size_t)(H * 84), 0);
        const std::string kpath = fresh_dir() + "/qwen4exp-vheads-q2k.gguf";
        write_gguf(kpath, kkvs, { kout });
        Checkpoint ck2;
        CHECK_EQ(ck2.open(kpath), (int)RAD_E_FORMAT);
    }
}

/* Most Q4_K_M .. Q6_K files of Qwen4-35B-A3B store ssm_out as q4_K, q5_K or q6_K, whose 256-value
 * blocks span two 128-wide value heads that are not neighbours in the grouped order. Its columns
 * cannot move as bytes, so the tensor is decoded exactly (llama.cpp's dequantize_row) and its heads
 * are moved in f32: the weight reaches the recipe as f32, whose rule encodes it as for any f32
 * weight. Hk = 2, Hv = 4 (R = 2), 128-wide heads: grouped head h holds GGUF head (h % R) * Hk +
 * h / R's decoded values. */
TEST(a_qwen4exp_gguf_decodes_an_ssm_out_whose_blocks_span_heads) {
    const int64_t hk = 2, hv = 4, R = 2, dk = 128, dv = 128, H = 64;
    const int64_t inner = hv * dv, conv = 2 * hk * dk + inner;
    auto fill = [](GTensor* t, size_t n, uint32_t seed) {
        t->bytes.resize(n);
        for (size_t i = 0; i < n; ++i) t->bytes[i] = (uint8_t)(i * 131u + seed * 17u + (i >> 8));
    };
    auto q8 = [&](const std::string& name, int64_t rows, int64_t cols, uint32_t seed) {
        GTensor t{ name, 8, { (uint64_t)cols, (uint64_t)rows }, {} };
        fill(&t, (size_t)(rows * cols / 32 * 34), seed);
        return t;
    };
    auto f32 = [&](const std::string& name, std::vector<uint64_t> ne, uint32_t seed) {
        GTensor t{ name, 0, ne, {} };
        size_t n = 1;
        for (uint64_t d : ne) n *= (size_t)d;
        fill(&t, n * 4, seed);
        return t;
    };
    const std::vector<GKv> kvs = {
        { "general.architecture", 8, 0, { "qwen4exp" } },
        { "qwen4exp.block_count", 4, 1, {} },
        { "qwen4exp.embedding_length", 4, (double)H, {} },
        { "qwen4exp.vocab_size", 4, 4, {} },
        { "qwen4exp.ssm.group_count", 4, (double)hk, {} },
        { "qwen4exp.ssm.time_step_rank", 4, (double)hv, {} },
        { "qwen4exp.ssm.inner_size", 4, (double)inner, {} },
        { "qwen4exp.ssm.state_size", 4, (double)dk, {} },
        { "qwen4exp.attention.compress_ratios", 9, 0, {}, { 1, 4 } },
    };
    for (const uint32_t type : { 12u, 14u }) {
        std::vector<GTensor> ts = {
            q8("blk.0.attn_qkv.weight", conv, H, 1),
            q8("blk.0.attn_gate.weight", inner, H, 2),
            k_blocks("blk.0.ssm_out.weight", type, H, inner, 3),
            f32("blk.0.ssm_alpha.weight", { (uint64_t)H, (uint64_t)hv }, 4),
            f32("blk.0.ssm_beta.weight", { (uint64_t)H, (uint64_t)hv }, 5),
            f32("blk.0.ssm_conv1d.weight", { 4, (uint64_t)conv }, 6),
            f32("blk.0.ssm_dt.bias", { (uint64_t)hv }, 7),
            f32("blk.0.ssm_a", { (uint64_t)hv }, 8),
        };
        for (int64_t i = 0; i < hv; ++i) {
            const float v = -1.0f - (float)i;
            std::memcpy(ts.back().bytes.data() + i * 4, &v, 4);
        }
        const std::string path = fresh_dir() + "/qwen4exp-kquant-out.gguf";
        write_gguf(path, kvs, ts);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(path), RAD_OK);
        const SrcTensor* t = ck.find("blk.0.ssm_out.weight");
        REQUIRE(t != nullptr);
        CHECK_EQ(t->rad_dtype, (uint32_t)RAD_F32);
        REQUIRE_EQ(t->bytes, H * inner * 4);
        CHECK(t->shape == std::vector<int64_t>({ H, inner }));
        const lq::ggml::DequantFn dq = lq::ggml::dequant_of(type);
        REQUIRE(dq != nullptr);
        const int64_t rb = inner / 256 * (type == 12 ? 144 : 210);
        std::vector<float> row((size_t)inner);
        int bad = 0;
        for (int64_t r = 0; r < H; ++r) {
            dq(ts[2].bytes.data() + r * rb, row.data(), inner);
            for (int64_t h = 0; h < hv; ++h) {
                const int64_t p = (h % R) * hk + h / R;
                bad += std::memcmp((const float*)t->data + r * inner + h * dv, row.data() + p * dv,
                                   (size_t)dv * sizeof(float)) != 0;
            }
        }
        CHECK_EQ(bad, 0);
    }
}

/* Newer llama.cpp files fuse what reads one input into one weight: attn_qkv_gate = [q|k|v|z],
 * ssm_beta_alpha = [beta|alpha] and hc_{attn,ffn}_down_inject = [down|inject]. The plugin reads the
 * separate names an older file spells, so the same layer written both ways must open as the same
 * tensors, byte for byte (the fused one's value heads regrouped as the separate ones are). Hk = 2,
 * Hv = 6, 32-wide heads; Q8_0 rows for the projections, F32 for the rest, a hyper-connection of
 * 3 low-rank rows and 2 inject rows. */
TEST(a_qwen4exp_gguf_fused_projections_open_as_the_separate_ones) {
    const int64_t hk = 2, hv = 6, dk = 32, dv = 32, H = 64, lowrank = 3, hc = 2;
    const int64_t inner = hv * dv, conv = 2 * hk * dk + inner;
    auto fill = [](GTensor* t, size_t n, uint32_t seed) {
        t->bytes.resize(n);
        for (size_t i = 0; i < n; ++i) t->bytes[i] = (uint8_t)(i * 131u + seed * 17u + (i >> 8));
    };
    auto q8 = [&](const std::string& name, int64_t rows, int64_t cols, uint32_t seed) {
        GTensor t{ name, 8, { (uint64_t)cols, (uint64_t)rows }, {} };
        fill(&t, (size_t)(rows * cols / 32 * 34), seed);
        return t;
    };
    auto f32 = [&](const std::string& name, std::vector<uint64_t> ne, uint32_t seed) {
        GTensor t{ name, 0, ne, {} };
        size_t n = 1;
        for (uint64_t d : ne) n *= (size_t)d;
        fill(&t, n * 4, seed);
        return t;
    };
    /* rows of `a` then rows of `b` as one tensor named `name` (same row width and type). */
    auto fuse = [&](const std::string& name, const GTensor& a, const GTensor& b) {
        GTensor t = a;
        t.name = name;
        t.ne[1] += b.ne[1];
        t.bytes.insert(t.bytes.end(), b.bytes.begin(), b.bytes.end());
        return t;
    };
    const GTensor qkv = q8("blk.0.attn_qkv.weight", conv, H, 1), gate = q8("blk.0.attn_gate.weight", inner, H, 2),
                  beta = f32("blk.0.ssm_beta.weight", { (uint64_t)H, (uint64_t)hv }, 5),
                  alpha = f32("blk.0.ssm_alpha.weight", { (uint64_t)H, (uint64_t)hv }, 4);
    const GTensor adn = f32("blk.0.hc_attn_down.weight", { 128, (uint64_t)lowrank }, 10),
                  ain = f32("blk.0.hc_attn_inject.weight", { 128, (uint64_t)hc }, 11),
                  fdn = f32("blk.0.hc_ffn_down.weight", { 128, (uint64_t)lowrank }, 12),
                  fin = f32("blk.0.hc_ffn_inject.weight", { 128, (uint64_t)hc }, 13);
    std::vector<GTensor> rest = {
        q8("blk.0.ssm_out.weight", H, inner, 3),
        f32("blk.0.ssm_conv1d.weight", { 4, (uint64_t)conv }, 6),
        f32("blk.0.ssm_dt.bias", { (uint64_t)hv }, 7),
        f32("blk.0.ssm_a", { (uint64_t)hv }, 8),
    };
    for (int64_t i = 0; i < hv; ++i) {                 /* -exp(A_log): every entry negative */
        const float v = -1.0f - (float)i;
        std::memcpy(rest.back().bytes.data() + i * 4, &v, 4);
    }
    auto kvs_of = [&](int64_t block_count, int64_t nextn) {
        std::vector<GKv> kvs = {
            { "general.architecture", 8, 0, { "qwen4exp" } },
            { "qwen4exp.block_count", 4, (double)block_count, {} },
            { "qwen4exp.embedding_length", 4, (double)H, {} },
            { "qwen4exp.vocab_size", 4, 4, {} },
            { "qwen4exp.ssm.group_count", 4, (double)hk, {} },
            { "qwen4exp.ssm.time_step_rank", 4, (double)hv, {} },
            { "qwen4exp.ssm.inner_size", 4, (double)inner, {} },
            { "qwen4exp.ssm.state_size", 4, (double)dk, {} },
            { "qwen4exp.hyper_connection.count", 4, (double)hc, {} },
            { "qwen4exp.hyper_connection.low_rank", 4, (double)lowrank, {} },
            { "qwen4exp.attention.compress_ratios", 9, 0, {}, { 1, 4 } },
        };
        if (nextn) kvs.push_back({ "qwen4exp.nextn_predict_layers", 4, (double)nextn, {} });
        return kvs;
    };
    std::vector<GTensor> sep = rest, fused = rest;
    for (const GTensor* t : { &qkv, &gate, &beta, &alpha, &adn, &ain, &fdn, &fin }) sep.push_back(*t);
    fused.push_back(fuse("blk.0.attn_qkv_gate.weight", qkv, gate));
    fused.push_back(fuse("blk.0.ssm_beta_alpha.weight", beta, alpha));
    fused.push_back(fuse("blk.0.hc_attn_down_inject.weight", adn, ain));
    fused.push_back(fuse("blk.0.hc_ffn_down_inject.weight", fdn, fin));
    const std::string dir = fresh_dir();
    write_gguf(dir + "/sep.gguf", kvs_of(1, 0), sep);
    write_gguf(dir + "/fused.gguf", kvs_of(1, 0), fused);
    Checkpoint a, b;
    REQUIRE_EQ(a.open(dir + "/sep.gguf"), RAD_OK);
    REQUIRE_EQ(b.open(dir + "/fused.gguf"), RAD_OK);
    for (const GTensor* g : { &qkv, &gate, &beta, &alpha, &adn, &ain, &fdn, &fin }) {
        const SrcTensor* x = a.find(g->name);
        const SrcTensor* y = b.find(g->name);
        REQUIRE(x != nullptr);
        REQUIRE(y != nullptr);
        CHECK_EQ(y->ggml, x->ggml);
        CHECK_EQ(y->rad_dtype, x->rad_dtype);
        CHECK(y->shape == x->shape);
        REQUIRE_EQ(y->bytes, x->bytes);
        CHECK(std::memcmp(y->data, x->data, (size_t)x->bytes) == 0);
    }
    /* The regroup moved something (the check above is not two untouched copies), and the fused
     * names are gone. */
    CHECK(std::memcmp(b.find("blk.0.attn_gate.weight")->data, gate.bytes.data(), gate.bytes.size()) != 0);
    for (const char* n : { "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight",
                           "blk.0.hc_attn_down_inject.weight", "blk.0.hc_ffn_down_inject.weight" })
        CHECK(b.find(n) == nullptr);
    CHECK(b.find("blk.0.ssm_a_log") != nullptr);

    /* A layer that spells a fused weight and one of its parts is refused. */
    {
        std::vector<GTensor> both = fused;
        both.push_back(gate);
        write_gguf(dir + "/both.gguf", kvs_of(1, 0), both);
        Checkpoint c;
        CHECK_EQ(c.open(dir + "/both.gguf"), (int)RAD_E_FORMAT);
    }
    /* A down_inject whose rows are not low_rank + count is refused, not cut somewhere. */
    {
        std::vector<GTensor> bad = rest;
        bad.push_back(f32("blk.0.hc_attn_down_inject.weight", { 128, (uint64_t)(lowrank + hc + 1) }, 14));
        write_gguf(dir + "/badhc.gguf", kvs_of(1, 0), bad);
        Checkpoint c;
        CHECK_EQ(c.open(dir + "/badhc.gguf"), (int)RAD_E_FORMAT);
    }
    /* llama.cpp counts the MTP block in block_count: nextn_predict_layers blocks after the trunk. */
    {
        write_gguf(dir + "/mtp.gguf", kvs_of(2, 1), fused);
        Checkpoint c;
        REQUIRE_EQ(c.open(dir + "/mtp.gguf"), RAD_OK);
        CHECK_EQ(c.meta().m.n_layers, (int64_t)1);
        write_gguf(dir + "/notrunk.gguf", kvs_of(2, 2), fused);
        Checkpoint d;
        CHECK_EQ(d.open(dir + "/notrunk.gguf"), (int)RAD_E_FORMAT);
    }
}

/* llama.cpp's Qwen4-35B-A3B file states no make_ngram_vocab_size_divisible_by (the reference pads
 * the hashed vocabulary to 512), so the plugin's default of 128 declared a table of other rows than
 * the file's. The divisor is the smallest power of two from 128 that pads the heads' total (the last
 * offset plus its size) to exactly the table's rows; a table no divisor explains stays at 128, and
 * a stated divisor wins. */
TEST(a_qwen4exp_gguf_ngram_divisor_follows_its_table) {
    const std::vector<GKv> base = {
        { "general.architecture", 8, 0, { "qwen4exp" } },
        { "qwen4exp.block_count", 4, 1, {} },
        { "qwen4exp.embedding_length", 4, 64, {} },
        { "qwen4exp.vocab_size", 4, 4, {} },
        { "qwen4exp.ssm.group_count", 4, 2, {} },
        { "qwen4exp.ssm.time_step_rank", 4, 2, {} },
        { "qwen4exp.ssm.inner_size", 4, 64, {} },
        { "qwen4exp.ssm.state_size", 4, 32, {} },
        { "qwen4exp.attention.compress_ratios", 9, 0, {}, { 1, 4 } },
        { "qwen4exp.ple.head_vocab_sizes", 9, 0, {}, { 100, 1000 } },
        { "qwen4exp.ple.head_offsets", 9, 0, {}, { 0, 100 } },
    };
    auto table = [](int64_t rows) {
        GTensor t{ "per_layer_token_embd.weight", 0, { 8, (uint64_t)rows }, {} };
        t.bytes.assign((size_t)(rows * 8 * 4), 0);
        return t;
    };
    auto divisor = [&](int64_t rows, int64_t stated, int* rc) {
        std::vector<GKv> kvs = base;
        if (stated) kvs.push_back({ "qwen4exp.make_ngram_vocab_size_divisible_by", 4, (double)stated, {} });
        const std::string path = fresh_dir() + "/qwen4exp-ngram.gguf";
        write_gguf(path, kvs, { table(rows) });
        Checkpoint ck;
        *rc = ck.open(path);
        const char* v = *rc == RAD_OK ? ck.meta().get("qwen4exp.make_ngram_vocab_size_divisible_by") : nullptr;
        return std::string(v ? v : "");
    };
    int rc = 0;
    /* heads total 1100: 128 pads it to 1152, 256 to 1280, 512 to 1536 */
    CHECK_EQ(divisor(1536, 0, &rc), std::string("512"));
    CHECK_EQ(rc, (int)RAD_OK);
    CHECK_EQ(divisor(1280, 0, &rc), std::string("256"));
    CHECK_EQ(divisor(1152, 0, &rc), std::string("128"));
    CHECK_EQ(divisor(1536, 512, &rc), std::string("512"));
    /* no divisor explains 1664 rows: 128 stands, and the table (a multiple of 128) is accepted */
    CHECK_EQ(divisor(1664, 0, &rc), std::string("128"));
    CHECK_EQ(rc, (int)RAD_OK);
    /* a stated divisor the table does not follow is still refused */
    divisor(1664, 512, &rc);
    CHECK_EQ(rc, (int)RAD_E_FORMAT);
}

/* A GGUF split (gguf-split's <prefix>-0000N-of-0000M.gguf) given by its first part reads every
 * part's tensors as one checkpoint. What would leave a tensor out or read one twice is refused
 * with one error line: a missing part, a later part named, a part whose split keys disagree, a
 * tensor in two parts, a total other than split.tensors.count. */
namespace {

/* The split keys as gguf-split writes them: split.no and split.count u16, split.tensors.count
 * i32. */
std::vector<GKv> split_kvs(std::vector<GKv> kvs, int no, int count, int total) {
    kvs.push_back({ "split.no", 2, (double)no, {} });
    kvs.push_back({ "split.count", 2, (double)count, {} });
    kvs.push_back({ "split.tensors.count", 5, (double)total, {} });
    return kvs;
}

std::string part_name(int no, int count) {
    char b[64];
    std::snprintf(b, sizeof b, "/m-%05d-of-%05d.gguf", no, count);
    return b;
}

/* parts[i]'s tensors as part i + 1 in `dir`, the first part with llama_kvs; split.tensors.count
 * states `total`, by default the tensors written. Returns the first part's path. */
std::string write_split(const std::string& dir, const std::vector<std::vector<GTensor>>& parts,
                        int total = -1) {
    if (total < 0) {
        total = 0;
        for (const auto& p : parts) total += (int)p.size();
    }
    const int m = (int)parts.size();
    for (int i = 0; i < m; ++i)
        write_gguf(dir + part_name(i + 1, m),
                   split_kvs(i ? std::vector<GKv>{} : llama_kvs(0), i, m, total), parts[i]);
    return dir + part_name(1, m);
}

/* A [2, 4] F32 tensor whose element i is tag + i. */
GTensor tagged(const char* name, float tag) {
    GTensor t{ name, 0, { 4, 2 }, {} };
    for (int i = 0; i < 8; ++i) {
        const float v = tag + (float)i;
        const uint8_t* b = (const uint8_t*)&v;
        t.bytes.insert(t.bytes.end(), b, b + 4);
    }
    return t;
}

int error_lines(const std::string& log) {
    int n = 0;
    std::istringstream in(log);
    for (std::string line; std::getline(in, line);) n += line.starts_with("E ");
    return n;
}

}  /* namespace */

TEST(a_gguf_split_reads_every_part_from_the_first) {
    const std::string dir = fresh_dir();
    /* The first part holds the metadata alone, as gguf-split --no-tensor-first-split writes. */
    const std::string first = write_split(dir, { {}, { tagged("t.a", 0), tagged("t.b", 100) },
                                                 { tagged("t.c", 200) } });
    Checkpoint ck;
    int rc = RAD_E_INVAL;
    const std::string log = stderr_of([&] { rc = ck.open(first); });
    REQUIRE_EQ(rc, RAD_OK);
    CHECK(ck.is_gguf());
    CHECK_EQ(ck.dir(), dir);
    CHECK_EQ(ck.meta().arch, std::string("llama"));
    CHECK_EQ(ck.meta().m.n_layers, (int64_t)3);
    CHECK_EQ(ck.tensors().size(), (size_t)3);
    const struct { const char* name; float tag; } want[] = {
        { "t.a", 0 }, { "t.b", 100 }, { "t.c", 200 } };
    for (const auto& w : want) {
        const SrcTensor* t = ck.find(w.name);
        REQUIRE(t != nullptr);
        CHECK(t->shape == std::vector<int64_t>({ 2, 4 }));
        CHECK_EQ(t->bytes, (int64_t)32);
        CHECK_EQ(((const float*)t->data)[5], w.tag + 5);
    }
    CHECK(has(log, first + ": a 3-part GGUF split, read as one checkpoint of 3 tensors: "
                   "m-00001-of-00003.gguf (0), m-00002-of-00003.gguf (2), "
                   "m-00003-of-00003.gguf (1)"));
    CHECK_EQ(error_lines(log), 0);

    /* The first part may hold tensors too. */
    const std::string dir2 = fresh_dir();
    Checkpoint ck2;
    REQUIRE_EQ(ck2.open(write_split(dir2, { { tagged("t.a", 0) }, { tagged("t.b", 100) } })),
               RAD_OK);
    CHECK_EQ(ck2.tensors().size(), (size_t)2);
    CHECK(ck2.find("t.a") != nullptr && ck2.find("t.b") != nullptr);
}

TEST(a_gguf_split_that_would_lose_or_repeat_a_tensor_is_refused) {
    auto refused = [](const std::string& path, int want, const std::string& says) {
        Checkpoint ck;
        int rc = RAD_OK;
        const std::string log = stderr_of([&] { rc = ck.open(path); });
        CHECK_EQ(rc, want);
        CHECK(has(log, says));
        CHECK_EQ(error_lines(log), 1);
    };
    const std::vector<std::vector<GTensor>> three = {
        { tagged("t.a", 0) }, { tagged("t.b", 100) }, { tagged("t.c", 200) } };
    {   /* A part missing. */
        const std::string dir = fresh_dir();
        const std::string first = write_split(dir, three);
        std::remove((dir + part_name(2, 3)).c_str());
        refused(first, RAD_E_NOTFOUND, "part 2 of this 3-part GGUF split, " + dir +
                                           part_name(2, 3) + ", is missing");
    }
    {   /* A later part named: the first is named back. */
        const std::string dir = fresh_dir();
        const std::string first = write_split(dir, three);
        refused(dir + part_name(2, 3), RAD_E_INVAL,
                "is part 2 of a 3-part GGUF split; give its first part, " + first);
    }
    {   /* A part whose split.count disagrees with the first's. */
        const std::string dir = fresh_dir();
        const std::string first = write_split(dir, three);
        write_gguf(dir + part_name(2, 3), split_kvs({}, 1, 4, 3), { tagged("t.b", 100) });
        refused(first, RAD_E_FORMAT, "split.no 1, split.count 4 and split.tensors.count 3, but "
                                     "as part 2 of " + first);
    }
    {   /* split.tensors.count other than the parts hold. */
        const std::string dir = fresh_dir();
        const std::string first = write_split(dir, three, 4);
        refused(first, RAD_E_FORMAT,
                "split.tensors.count is 4, but the 3 parts of its GGUF split hold 3 tensors");
    }
    {   /* A tensor in two parts. */
        const std::string dir = fresh_dir();
        const std::string first = write_split(
            dir, { { tagged("t.a", 0) }, { tagged("t.b", 100) }, { tagged("t.b", 300) } });
        refused(first, RAD_E_FORMAT, "'t.b' is also in " + dir + part_name(2, 3));
    }
}

/* A GGUF that is no split, or a split of one part (split.count 1), is read alone as before. */
TEST(a_gguf_that_is_no_split_is_read_alone) {
    const std::string dir = fresh_dir();
    write_gguf(dir + "/m.gguf", llama_kvs(0), { tagged("t.a", 0), tagged("t.b", 100) });
    write_gguf(dir + part_name(1, 1), split_kvs(llama_kvs(0), 0, 1, 2),
               { tagged("t.a", 0), tagged("t.b", 100) });
    for (const std::string& path : { dir + "/m.gguf", dir + part_name(1, 1) }) {
        Checkpoint ck;
        int rc = RAD_E_INVAL;
        const std::string log = stderr_of([&] { rc = ck.open(path); });
        REQUIRE_EQ(rc, RAD_OK);
        CHECK_EQ(ck.tensors().size(), (size_t)2);
        const SrcTensor* b = ck.find("t.b");
        REQUIRE(b != nullptr);
        CHECK_EQ(((const float*)b->data)[3], 103.0f);
        CHECK(!has(log, "GGUF split"));
        CHECK_EQ(error_lines(log), 0);
    }
}

TEST(hyv3_gguf_metadata_normalizes_architecture_and_config_fields) {
    const std::string path = fresh_dir() + "/hyv3.gguf";
    const std::vector<GKv> kvs = {
        { "general.architecture", 8, 0, { "hy_v3" } },
        { "hy_v3.block_count", 4, 2, {} },
        { "hy_v3.embedding_length", 4, 4, {} },
        { "hy_v3.attention.head_count", 4, 2, {} },
        { "hy_v3.attention.head_count_kv", 4, 1, {} },
        { "hy_v3.attention.key_length", 4, 2, {} },
        { "hy_v3.feed_forward_length", 4, 8, {} },
        { "hy_v3.context_length", 4, 1024, {} },
        { "hy_v3.expert_count", 4, 4, {} },
        { "hy_v3.expert_used_count", 4, 2, {} },
        { "hy_v3.expert_feed_forward_length", 4, 2, {} },
        { "hy_v3.expert_shared_feed_forward_length", 4, 2, {} },
        { "hy_v3.expert_weights_norm", 4, 1, {} },
        { "hy_v3.expert_weights_scale", 6, 2.826, {} },
        { "hy_v3.expert_gating_func", 4, 2, {} },
        { "hy_v3.attention.layer_norm_rms_epsilon", 6, 1e-5, {} },
        { "hy_v3.rope.freq_base", 6, 11158840.0, {} },
        { "tokenizer.ggml.tokens", 9, 0, { "a", "b" } },
        { "general.file_type", 4, 15, {} },
    };
    auto f32 = [](const char* name, std::vector<uint64_t> ne) {
        size_t count = 1;
        for (uint64_t d : ne) count *= (size_t)d;
        return GTensor{ name, 0, std::move(ne), std::vector<uint8_t>(count * sizeof(float), 0) };
    };
    write_gguf(path, kvs, { f32("token_embd.weight", {4, 4}),
                             f32("blk.0.attn_q_norm.weight", {2}),
                             f32("blk.0.attn_k_norm.weight", {2}),
                             f32("blk.0.ffn_gate.weight", {4, 4}),
                             f32("blk.1.ffn_gate_inp.weight", {4, 4}),
                             f32("blk.1.exp_probs_b", {4}) });
    Checkpoint ck;
    REQUIRE_EQ(ck.open(path), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("hyv3"));
    CHECK_EQ(ck.meta().quant, std::string("gguf_ftype_15"));
    CHECK_EQ(ck.meta().m.n_vocab, (int64_t)4);  /* matrix rows exceed tokenizer strings */
    CHECK_EQ(std::string(ck.meta().get("qk_norm")), std::string("1"));
    CHECK_EQ(std::string(ck.meta().get("moe_router_use_sigmoid")), std::string("1"));
    CHECK_EQ(std::string(ck.meta().get("moe_router_enable_expert_bias")), std::string("1"));
    CHECK_EQ(std::string(ck.meta().get("enable_moe_fp32_combine")), std::string("1"));
    CHECK_EQ(std::string(ck.meta().get("route_norm")), std::string("1"));
    CHECK_EQ(std::string(ck.meta().get("first_k_dense_replace")), std::string("1"));
    CHECK_EQ(std::string(ck.meta().get("num_shared_experts")), std::string("1"));
    CHECK_EQ(std::string(ck.meta().get("expert_hidden_dim")), std::string("2"));
    CHECK_EQ(std::string(ck.meta().get("moe_intermediate_size")), std::string("4"));
    CHECK_EQ(std::string(ck.meta().get("num_experts")), std::string("4"));
    CHECK_EQ(std::string(ck.meta().get("num_experts_per_tok")), std::string("2"));
    CHECK_EQ(ck.meta().get("router_scaling_factor") != nullptr, true);

    /* Split with every tensor in the second part: the keys read from tensors find them there. */
    const std::string sdir = fresh_dir();
    write_gguf(sdir + part_name(1, 2), split_kvs(kvs, 0, 2, 6), {});
    write_gguf(sdir + part_name(2, 2), split_kvs({}, 1, 2, 6),
               { f32("token_embd.weight", {4, 4}), f32("blk.0.attn_q_norm.weight", {2}),
                 f32("blk.0.attn_k_norm.weight", {2}), f32("blk.0.ffn_gate.weight", {4, 4}),
                 f32("blk.1.ffn_gate_inp.weight", {4, 4}), f32("blk.1.exp_probs_b", {4}) });
    Checkpoint sk;
    REQUIRE_EQ(sk.open(sdir + part_name(1, 2)), RAD_OK);
    CHECK_EQ(sk.meta().m.n_vocab, (int64_t)4);
    CHECK_EQ(std::string(sk.meta().get("qk_norm")), std::string("1"));
    CHECK_EQ(std::string(sk.meta().get("moe_router_enable_expert_bias")), std::string("1"));
    CHECK_EQ(std::string(sk.meta().get("first_k_dense_replace")), std::string("1"));
}

namespace rad {
struct GenSampling;
/* core/engine_priv.h: the order the engine takes a request's default sampling in. */
SamplingParams resolve_sampling_defaults(const RadModelMeta& meta, bool container,
                                         const Config& cfg, GenSampling* stated,
                                         std::string* source);
}  /* namespace rad */

/* A GGUF's general.sampling.* (llama.cpp's spelling of generation_config.json) becomes the
 * generation.* metadata a converted checkpoint carries, so a request that sends no sampler fields
 * is served the model's own sampling; a sidecar and the flags still override it. A key with no
 * generation.* field is named as not applied. */
TEST(a_gguf_states_its_sampling_as_a_checkpoint_does) {
    const std::string dir = fresh_dir();
    std::vector<GKv> kvs = llama_kvs(-1);
    kvs.push_back({ "general.sampling.temp", 6, 1.0, {} });
    kvs.push_back({ "general.sampling.top_k", 5, 20, {} });
    kvs.push_back({ "general.sampling.top_p", 6, 0.95, {} });
    kvs.push_back({ "general.sampling.penalty_repeat", 6, 1.05, {} });
    kvs.push_back({ "general.sampling.mirostat", 5, 0, {} });
    REQUIRE(write_gguf(dir + "/m.gguf", kvs, {}));
    const Log was = log_level();
    log_set_level(Log::Info);
    Checkpoint ck;
    int rc = -1;
    const std::string log = stderr_of([&] { rc = ck.open(dir + "/m.gguf"); });
    REQUIRE_EQ(rc, RAD_OK);
    auto gen = [](const Checkpoint& c, const char* k) {
        const char* v = c.meta().get(std::string("generation.") + k);
        return v ? std::string(v) : std::string("(none)");
    };
    CHECK_EQ(gen(ck, "temperature"), std::string("1"));
    CHECK_EQ(gen(ck, "top_k"), std::string("20"));
    CHECK_EQ(gen(ck, "top_p"), std::string("0.95"));
    CHECK_EQ(gen(ck, "min_p"), std::string("(none)"));
    CHECK(log.find(dir + "/m.gguf: sampling defaults from its general.sampling.*: temperature 1, "
                   "top_k 20, top_p 0.95") != std::string::npos);
    CHECK(log.find("general.sampling.penalty_repeat = 1.05 is not applied") != std::string::npos);
    CHECK(log.find("general.sampling.mirostat = 0 is not applied") != std::string::npos);

    /* The engine's resolution, unchanged: the GGUF's values, then a sidecar used whole, then a
     * flag field by field. */
    Config cfg;
    cfg.model = dir + "/m.gguf";
    SamplingParams sp;
    const std::string line = stderr_of([&] {
        sp = resolve_sampling_defaults(ck.meta().m, false, cfg, nullptr, nullptr); });
    CHECK_NEAR(sp.temp, 1.0, 1e-6);
    CHECK_EQ(sp.top_k, 20);
    CHECK_NEAR(sp.top_p, 0.95, 1e-6);
    CHECK_NEAR(sp.min_p, 0.0, 1e-6);
    CHECK(line.find("temperature 1.00, top_k 20, top_p 0.95, min_p 0.00 (from the checkpoint)") !=
          std::string::npos);
    write_file(dir + "/m.generation.json", R"({"top_k": 40})");
    cfg.sample_temp = 0.6f;
    stderr_of([&] { sp = resolve_sampling_defaults(ck.meta().m, false, cfg, nullptr, nullptr); });
    CHECK_NEAR(sp.temp, 0.6, 1e-6);
    CHECK_EQ(sp.top_k, 40);
    CHECK_NEAR(sp.top_p, 1.0, 1e-6);

    /* None stated, none carried. llama.cpp's temp <= 0 (greedy) and top_k <= 0 (off) are this
     * sampler's 0; a value that is not a number is named, not taken. */
    REQUIRE(write_gguf(dir + "/plain.gguf", llama_kvs(-1), {}));
    Checkpoint plain;
    REQUIRE_EQ(plain.open(dir + "/plain.gguf"), RAD_OK);
    for (const char* k : { "temperature", "top_k", "top_p", "min_p" })
        CHECK_EQ(gen(plain, k), std::string("(none)"));
    std::vector<GKv> odd = llama_kvs(-1);
    odd.push_back({ "general.sampling.temp", 6, -1.0, {} });
    odd.push_back({ "general.sampling.top_k", 5, -1, {} });
    odd.push_back({ "general.sampling.min_p", 8, 0, { "0.05" } });
    REQUIRE(write_gguf(dir + "/odd.gguf", odd, {}));
    Checkpoint oc;
    const std::string olog = stderr_of([&] { rc = oc.open(dir + "/odd.gguf"); });
    REQUIRE_EQ(rc, RAD_OK);
    CHECK_EQ(gen(oc, "temperature"), std::string("0"));
    CHECK_EQ(gen(oc, "top_k"), std::string("0"));
    CHECK_EQ(gen(oc, "min_p"), std::string("(none)"));
    CHECK(olog.find("general.sampling.min_p = 0.05 is not applied: not a number") !=
          std::string::npos);
    log_set_level(was);
}

/* rad-convert names the GGUF keys nothing read: not looked up by the reader, and not found by a
 * plugin's rad_meta_get* in the copy the reader passes on. Grouped by prefix, in file order. */
TEST(a_gguf_names_the_keys_nothing_read) {
    const std::string dir = fresh_dir();
    std::vector<GKv> kvs = llama_kvs(-1);
    kvs.push_back({ "general.license", 8, 0, { "apache-2.0" } });
    kvs.push_back({ "general.tags", 9, 0, { "text-generation", "moe" } });
    kvs.push_back({ "quantize.imatrix.file", 8, 0, { "imatrix.gguf" } });
    kvs.push_back({ "general.sampling.mirostat", 5, 2, {} });
    kvs.push_back({ "loose", 8, 0, { "x" } });
    REQUIRE(write_gguf(dir + "/m.gguf", kvs, {}));
    Checkpoint ck;
    int rc = -1;
    stderr_of([&] { rc = ck.open(dir + "/m.gguf"); });
    REQUIRE_EQ(rc, RAD_OK);
    std::set<std::string> reads;
    meta_record_reads(&reads);
    CHECK_EQ(std::string(rad_meta_gets(&ck.meta().m, "general.license", "")),
             std::string("apache-2.0"));
    CHECK(rad_meta_gets(&ck.meta().m, "no.such.key", nullptr) == nullptr);
    meta_record_reads(nullptr);
    rad_meta_gets(&ck.meta().m, "general.tags", nullptr);   /* not recorded */
    CHECK(reads == std::set<std::string>{ "general.license" });
    size_t n = 0;
    CHECK_EQ(ck.gguf().unread_summary(reads, &n),
             std::string("general: tags; quantize.imatrix: file; general.sampling: mirostat; "
                         "loose"));
    CHECK_EQ(n, (size_t)4);
    CHECK_EQ(ck.gguf().unread_summary({}, &n),
             std::string("general: license, tags; quantize.imatrix: file; "
                         "general.sampling: mirostat; loose"));
    CHECK_EQ(n, (size_t)5);
}

/* ================================================================== a diffusers pipeline
 *
 * model_index.json and one folder per component read as one checkpoint: the text encoder's
 * tensors keep their names and its config sizes the model, the generator's and the VAE's tensors
 * and keys go under their component's prefix, the scheduler is optional, the tokenizer is in
 * processor/ (else tokenizer/), and the architecture is the pipeline's class. A wrong prefix makes
 * every generator weight "missing", or lets one match a text-encoder weight of the same name. */
TEST(a_diffusers_pipeline_reads_as_one_checkpoint) {
    namespace fs = std::filesystem;
    const std::string dir = fresh_dir();
    std::error_code ec;
    for (const char* sub : { "/text_encoder", "/transformer", "/vae", "/scheduler", "/processor" })
        ::mkdir((dir + sub).c_str(), 0755);
    write_file(dir + "/model_index.json",
               R"({"_class_name":"QwenImage21Pipeline","_diffusers_version":"0.36.0"})");
    write_file(dir + "/text_encoder/config.json",
               R"({"model_type":"qwen3_vl","hidden_size":64,"num_hidden_layers":2})");
    write_shard(dir + "/text_encoder/model-00001-of-00002.safetensors",
                { bf16("model.embed.weight", { 4, 4 }, 1.0f) });
    write_shard(dir + "/text_encoder/model-00002-of-00002.safetensors",
                { bf16("w", { 2, 2 }, 2.0f) });
    write_file(dir + "/text_encoder/model.safetensors.index.json",
               R"({"weight_map":{"model.embed.weight":"model-00001-of-00002.safetensors",
                   "w":"model-00002-of-00002.safetensors"}})");
    write_file(dir + "/transformer/config.json", R"({"num_layers":3,"patch_size":2})");
    write_shard(dir + "/transformer/diffusion_pytorch_model.safetensors",
                { bf16("w", { 2, 2 }, 3.0f) });
    write_file(dir + "/vae/config.json", R"({"latent_channels":16})");
    write_shard(dir + "/vae/diffusion_pytorch_model.safetensors", { bf16("dec.w", { 2, 2 }, 4.0f) });
    write_file(dir + "/scheduler/scheduler_config.json", R"({"shift":3.0})");
    write_file(dir + "/processor/tokenizer.json", "{}");
    write_file(dir + "/processor/preprocessor_config.json", R"({"patch_size":14})");
    {
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.find("model.embed.weight") != nullptr);
        const SrcTensor* te = ck.find("w");
        const SrcTensor* tr = ck.find("transformer.w");
        REQUIRE(te && tr);
        CHECK_EQ(rad_load_f32(te->data, RAD_BF16, 0), 2.0f);
        CHECK_EQ(rad_load_f32(tr->data, RAD_BF16, 0), 3.0f);
        CHECK(ck.find("vae.dec.w") != nullptr);
        CHECK(ck.find("dec.w") == nullptr);
        const MetaOwn& m = ck.meta();
        CHECK_EQ(m.arch, std::string("qwenimage21"));
        CHECK_EQ(m.m.n_embd, (int64_t)64);
        CHECK_EQ(m.m.n_layers, (int64_t)2);
        CHECK(m.get("transformer.num_layers") && std::string(m.get("transformer.num_layers")) == "3");
        CHECK(m.get("vae.latent_channels") && std::string(m.get("vae.latent_channels")) == "16");
        CHECK(m.get("scheduler.shift") && std::string(m.get("scheduler.shift")) == "3");
        CHECK(m.get("preprocessor.patch_size") &&
              std::string(m.get("preprocessor.patch_size")) == "14");
        CHECK(m.get("pipeline._class_name") != nullptr);
        CHECK(m.get("num_layers") == nullptr);              /* a component's key is prefixed */
        CHECK_EQ(ck.tok_dir(), dir + "/processor");
    }
    /* No scheduler and a tokenizer/ folder: still one checkpoint, the tokenizer found there. */
    fs::remove_all(dir + "/scheduler", ec);
    fs::rename(dir + "/processor", dir + "/tokenizer", ec);
    {
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.meta().get("scheduler.shift") == nullptr);
        CHECK_EQ(ck.tok_dir(), dir + "/tokenizer");
    }
    /* A pipeline with no component weights is not found, rather than an empty model. */
    for (const char* sub : { "/text_encoder", "/transformer", "/vae" }) fs::remove_all(dir + sub, ec);
    {
        Checkpoint ck;
        CHECK_EQ(ck.open(dir), (int)RAD_E_NOTFOUND);
    }
}

TEST(a_wan_pipeline_normalizes_its_umt5_encoder_dimensions) {
    const std::string dir = fresh_dir();
    ::mkdir((dir + "/text_encoder").c_str(), 0755);
    write_file(dir + "/model_index.json", R"({"_class_name":"WanPipeline"})");
    write_file(dir + "/text_encoder/config.json",
               R"({"model_type":"umt5","num_layers":24,"d_model":4096,"num_heads":64,
                   "d_kv":32,"d_ff":10240,"vocab_size":256384})");
    write_shard(dir + "/text_encoder/model.safetensors", {bf16("shared.weight", {4, 4}, 1.0f)});

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("wan"));
    const auto& m = ck.meta().m;
    CHECK_EQ(m.n_layers, 24);
    CHECK_EQ(m.n_embd, 4096);
    CHECK_EQ(m.n_head, 64);
    CHECK_EQ(m.n_head_kv, 64);
    CHECK_EQ(m.head_dim, 32);
    CHECK_EQ(m.n_ff, 10240);
    CHECK_EQ(m.n_vocab, 256384);
    CHECK(ck.find("shared.weight") != nullptr);
}

/* ================================================================== a drafter of its own
 *
 * A drafter that ships as its own repository (DFlash2) merges under `draft.`: its tensors, and its
 * config.json flattened with no typed extraction, so the trunk is sized from the target's config
 * alone. Without its config.json it is refused: its geometry is not derivable from the target. */
TEST(a_drafter_merges_under_its_prefix_without_resizing_the_trunk) {
    const std::string dir = write_checkpoint({ bf16("embed.weight", { 4, 4 }, 1.0f) }, kConfig);
    const std::string draft = dir + "_draft";
    ::mkdir(draft.c_str(), 0755);
    write_file(draft + "/config.json",
               R"({"architectures":["DFlashDraftModel"],"hidden_size":999,"num_hidden_layers":1,
                   "dflash_config":{"block_size":16}})");
    write_shard(draft + "/model.safetensors", { bf16("fc.weight", { 2, 2 }, 5.0f) });
    {
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        REQUIRE_EQ(ck.add_draft(draft, "draft."), RAD_OK);
        const SrcTensor* fc = ck.find("draft.fc.weight");
        REQUIRE(fc != nullptr);
        CHECK_EQ(rad_load_f32(fc->data, RAD_BF16, 0), 5.0f);
        CHECK(ck.find("fc.weight") == nullptr);
        const MetaOwn& m = ck.meta();
        CHECK_EQ(m.m.n_embd, (int64_t)256);                  /* the target's hidden_size */
        CHECK_EQ(m.m.n_layers, (int64_t)2);
        CHECK(m.get("draft.hidden_size") && std::string(m.get("draft.hidden_size")) == "999");
        CHECK(m.get("draft.architectures") &&
              std::string(m.get("draft.architectures")) == "DFlashDraftModel");
        CHECK(m.get("draft.dflash_config.block_size") &&
              std::string(m.get("draft.dflash_config.block_size")) == "16");
        CHECK_EQ(m.m.n_kv, (int)m.keys.size());              /* republished after the merge */
    }
    std::remove((draft + "/config.json").c_str());
    {
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK_EQ(ck.add_draft(draft, "draft."), (int)RAD_E_NOTFOUND);
    }
}

/* Inkling 2's release carries its own DSpark drafter (mtp.safetensors, config.json's mtp_config),
 * which is not served: naming that directory as the drafter is refused by name, and nothing is
 * merged under `draft.`. */
TEST(inkling2s_own_dspark_drafter_is_refused_as_a_drafter) {
    const std::string dir = write_checkpoint({ bf16("embed.weight", { 4, 4 }, 1.0f) }, kConfig);
    const std::string draft = dir + "_mtp";
    ::mkdir(draft.c_str(), 0755);
    write_file(draft + "/config.json",
               R"({"model_type":"inkling2","mtp_config":{"block_size":8,"num_hidden_layers":3}})");
    write_shard(draft + "/mtp.safetensors", { bf16("fc.weight", { 2, 2 }, 5.0f) });
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK_EQ(ck.add_draft(draft, "draft."), (int)RAD_E_UNSUPPORTED);
    CHECK(ck.find("draft.fc.weight") == nullptr);
    CHECK(ck.meta().get("draft.model_type") == nullptr);
}

/* ================================================================== NVFP4 and per-row FP8 */
namespace {

/* One NVFP4 linear as compressed-tensors writes it: packed e2m1 codes, an e4m3 scale per 16 of K
 * and an f32 global scale (a divisor). */
void add_nvfp4(std::vector<T>* ts, const std::string& base, int64_t N, int64_t K, float d, int seed,
               bool with_global = true) {
    T p{ base + ".weight_packed", "U8", { N, K / 2 }, {} };
    for (int64_t i = 0; i < N * K / 2; ++i) p.bytes.push_back((uint8_t)((i * 37 + seed) & 0xff));
    ts->push_back(p);
    T s{ base + ".weight_scale", "F8_E4M3", { N, K / 16 }, {} };
    for (int64_t i = 0; i < N * K / 16; ++i) {
        float v = 1.0f + (float)((i * 7 + seed) % 23) / 8.0f;
        uint8_t b;
        rad_store_f32(&b, RAD_F8E4M3, 0, v);
        s.bytes.push_back(b);
    }
    ts->push_back(s);
    if (with_global) {
        T g{ base + ".weight_global_scale", "F32", { 1 }, {} };
        g.bytes.resize(4);
        std::memcpy(g.bytes.data(), &d, 4);
        ts->push_back(g);
    }
}

/* The layout of a mixed-precision NVFP4 release (e.g. unsloth's Qwen3.8-27B-NVFP4): an FP8
 * per-channel group beside an NVFP4 group, under a top-level format of mixed-precision. */
const char* kNvfp4Config =
    "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"compressed-tensors\","
    "\"format\":\"mixed-precision\",\"config_groups\":{"
    "\"group_0\":{\"format\":\"float-quantized\",\"weights\":{\"num_bits\":8,\"type\":\"float\","
    "\"strategy\":\"channel\",\"symmetric\":true,\"dynamic\":false}},"
    "\"group_1\":{\"format\":\"nvfp4-pack-quantized\",\"weights\":{\"num_bits\":4,\"type\":"
    "\"float\",\"group_size\":16,\"strategy\":\"tensor_group\",\"symmetric\":true,\"dynamic\":false,"
    "\"actorder\":\"static\",\"scale_dtype\":\"torch.float8_e4m3fn\"}}}}}";

/* An FP8 weight [N, K] whose code (n, k) is (n * K + k) % 7 - 3, beside a bf16 per-row scale of
 * the given shape whose row n is `scale(n)`. */
std::vector<T> fp8_rows(const std::string& base, int64_t N, int64_t K, std::vector<int64_t> sshape,
                        float (*scale)(int64_t)) {
    T s{ base + ".weight_scale", "BF16", sshape, {} };
    s.bytes.resize((size_t)N * 2);
    for (int64_t n = 0; n < N; ++n) rad_store_f32(s.bytes.data(), RAD_BF16, n, scale(n));
    return { fp8(base + ".weight", { N, K }), s };
}

}  /* namespace */

/* NVFP4 is imported as its packed codes beside an f32 scale plane, e4m3 / global per 16 of K,
 * each piece with its own global: gate and up join along rows with their own scales. A weight
 * without the NVFP4 tensors reads stock. */
TEST(an_nvfp4_weight_is_its_codes_and_divided_table) {
    std::vector<T> ts;
    add_nvfp4(&ts, "g", 2, 64, 8.0f, 1);
    add_nvfp4(&ts, "u", 3, 64, 4.0f, 5);
    ts.push_back(bf16("n.weight", { 4 }, 1.0f));
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kNvfp4Config));
    CHECK(ck.imports() == Checkpoint::Import::Nvfp4);
    CHECK(ck.import_refusal().empty());
    Program prog;
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "g.weight", "u.weight" }));
    prog.name_map.push_back(map("n", RAD_MAP_COPY, { "n.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    CHECK(!w.trivial);
    CHECK(w.imported);
    CHECK_EQ(w.rows, (int64_t)5);
    CHECK_EQ(w.cols, (int64_t)64);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_FP4E2M1);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_F32);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)16);
    CHECK(rad_enc_valid(&w.enc));
    /* plane 0 is the file's bytes, the pieces in order; plane 1 is e4m3 over the piece's global */
    const T& gp = ts[0], gs = ts[1], up = ts[3], us = ts[4];
    std::vector<uint8_t> cp(5 * 32), tp(5 * 4 * 4);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 5, cp.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 5, tp.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(cp.data(), gp.bytes.data(), gp.bytes.size()), 0);
    CHECK_EQ(std::memcmp(cp.data() + gp.bytes.size(), up.bytes.data(), up.bytes.size()), 0);
    int bad_tab = 0;
    for (int64_t r = 0; r < 5; ++r) {
        const T& s = r < 2 ? gs : us;
        const int64_t n = r < 2 ? r : r - 2;
        const float d = r < 2 ? 8.0f : 4.0f;
        for (int64_t c = 0; c < 4; ++c)
            if (rad_load_f32(tp.data(), RAD_F32, r * 4 + c) !=
                rad_fp8e4m3_to_f32(s.bytes[(size_t)(n * 4 + c)]) / d)
                ++bad_tab;
    }
    CHECK_EQ(bad_tab, 0);
    /* logical row 3 is u's row 1: each code, low nibble first, times u's plane */
    std::vector<float> f((size_t)64);
    REQUIRE_EQ(ckpt_rows_f32(w, 3, 1, f.data(), &why), RAD_OK);
    int bad = 0;
    for (int64_t k = 0; k < 64; ++k) {
        const uint8_t b = up.bytes[(size_t)(32 + k / 2)];
        const float code = rad_fp4e2m1_to_f32((uint8_t)(k % 2 ? b >> 4 : b & 15));
        const float sc = rad_fp8e4m3_to_f32(us.bytes[(size_t)(4 + k / 16)]) / 4.0f;
        if (f[(size_t)k] != code * sc) ++bad;
    }
    CHECK_EQ(bad, 0);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "n", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
}

/* The decode against values fixed independently of the importer: a [2, 32] weight packed as
 * compressed-tensors packs it (element 2j in the low nibble, bit 3 the sign, magnitudes
 * 0, 0.5, 1, 1.5, 2, 3, 4, 6), with block scales 2 and 0.5 and a global scale of 4. The value is
 * code * scale / global; a global read as a multiplier would come out 16 times too large. */
TEST(an_nvfp4_weight_decodes_to_the_values_it_was_quantised_from) {
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const int64_t N = 2, K = 32;
    const float blk[2][2] = { { 2.0f, 0.5f }, { 0.5f, 2.0f } };
    const float global = 4.0f;
    std::vector<uint8_t> nib((size_t)(N * K));
    std::vector<float> want((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t c = (uint8_t)((n * 5 + k * 3) % 16);
            nib[(size_t)(n * K + k)] = c;
            const float v = (c & 8 ? -1.0f : 1.0f) * kMag[c & 7];
            want[(size_t)(n * K + k)] = v * blk[n][k / 16] / global;
        }
    std::vector<T> ts;
    T p{ "w.weight_packed", "U8", { N, K / 2 }, {} };
    for (int64_t i = 0; i < N * K; i += 2)
        p.bytes.push_back((uint8_t)(nib[(size_t)i] | (nib[(size_t)i + 1] << 4)));
    ts.push_back(p);
    T s{ "w.weight_scale", "F8_E4M3", { N, K / 16 }, {} };
    /* 2.0 and 0.5 in E4M3 (bias 7): exponent 8 and 6, mantissa 0 */
    for (int64_t n = 0; n < N; ++n)
        for (int64_t b = 0; b < 2; ++b) s.bytes.push_back(blk[n][b] == 2.0f ? 0x40 : 0x30);
    ts.push_back(s);
    T g{ "w.weight_global_scale", "F32", { 1 }, std::vector<uint8_t>(4) };
    std::memcpy(g.bytes.data(), &global, 4);
    ts.push_back(g);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kNvfp4Config));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "w", "w.weight", &w, &why));
    std::vector<float> f((size_t)(N * K));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, N, f.data(), &why), RAD_OK);
    int bad = 0;
    for (size_t i = 0; i < f.size(); ++i) bad += f[i] != want[i];
    CHECK_EQ(bad, 0);
    CHECK_EQ(f[1], 1.5f * 2.0f / 4.0f);                 /* code 3, in byte 0's high nibble */
    CHECK_EQ(f[(size_t)(K + 2)], -1.5f * 0.5f / 4.0f);  /* row 1, k 2: code 11, the sign set */
}

/* An NVFP4 weight without its global scale, or with a zero one, is refused by name: the value
 * cannot be read without the divisor. */
TEST(an_nvfp4_weight_missing_its_global_is_refused) {
    std::vector<T> ts;
    add_nvfp4(&ts, "g", 2, 64, 8.0f, 1, /*with_global=*/false);
    add_nvfp4(&ts, "z", 2, 64, 0.0f, 2);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kNvfp4Config));
    CHECK(ck.imports() == Checkpoint::Import::Nvfp4);
    expect_resolve_fail(ck, map("g", RAD_MAP_COPY, { "g.weight" }), "weight_global_scale");
    expect_resolve_fail(ck, map("z", RAD_MAP_COPY, { "z.weight" }), "divisor");
}

namespace {

/* NVIDIA ModelOpt's MIXED_PRECISION layout (as in the NVFP4 releases of Qwen3.8-27B): NVFP4 for
 * `g`, FP8 per tensor for `a` and `b`, every scale and every static input scale a rank-0 f32. */
const char* kModelOptConfig =
    "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"modelopt\","
    "\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{"
    "\"g\":{\"quant_algo\":\"NVFP4\",\"group_size\":16},"
    "\"a\":{\"quant_algo\":\"FP8\"},\"b\":{\"quant_algo\":\"FP8\"}}}}";

T f32_scalar(const std::string& name, float v) {
    T t{ name, "F32", {}, std::vector<uint8_t>(4) };
    std::memcpy(t.bytes.data(), &v, 4);
    return t;
}

}  /* namespace */

/* ModelOpt's NVFP4 against values fixed independently of the importer: codes packed with element
 * 2j in the low nibble, e4m3 block scales 2 and 0.5, and a weight_scale_2 of 0.25 that multiplies
 * (ModelOpt's e2m1 * (float(weight_scale) * weight_scale_2)); read as compressed-tensors' divisor
 * the value would be 16 times too large. The static input scale is not read. */
TEST(a_modelopt_nvfp4_weight_decodes_with_its_second_scale_multiplying) {
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const int64_t N = 2, K = 32;
    const float blk[2][2] = { { 2.0f, 0.5f }, { 0.5f, 2.0f } };
    const float s2 = 0.25f;
    std::vector<uint8_t> nib((size_t)(N * K));
    std::vector<float> want((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t c = (uint8_t)((n * 7 + k * 5) % 16);
            nib[(size_t)(n * K + k)] = c;
            want[(size_t)(n * K + k)] = (c & 8 ? -1.0f : 1.0f) * kMag[c & 7] * (blk[n][k / 16] * s2);
        }
    std::vector<T> ts;
    T p{ "g.weight", "U8", { N, K / 2 }, {} };
    for (int64_t i = 0; i < N * K; i += 2)
        p.bytes.push_back((uint8_t)(nib[(size_t)i] | (nib[(size_t)i + 1] << 4)));
    ts.push_back(p);
    T s{ "g.weight_scale", "F8_E4M3", { N, K / 16 }, {} };
    for (int64_t n = 0; n < N; ++n)
        for (int64_t b = 0; b < 2; ++b) s.bytes.push_back(blk[n][b] == 2.0f ? 0x40 : 0x30);
    ts.push_back(s);
    ts.push_back(f32_scalar("g.weight_scale_2", s2));
    ts.push_back(f32_scalar("g.input_scale", 3.0f));
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kModelOptConfig));
    CHECK(ck.imports() == Checkpoint::Import::ModelOpt);
    CHECK(ck.import_refusal().empty());
    CHECK(ck.meta().get("imported_quantization_config.quant_method") != nullptr);
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "g", "g.weight", &w, &why));
    CHECK(w.imported && !w.trivial);
    char en[96];
    rad_enc_format(&w.enc, en, sizeof en);
    CHECK_EQ(std::string(en), std::string("fp4_e2m1*f32[1x16]"));
    std::vector<float> f((size_t)(N * K));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, N, f.data(), &why), RAD_OK);
    int bad = 0;
    for (size_t i = 0; i < f.size(); ++i) bad += f[i] != want[i];
    CHECK_EQ(bad, 0);
    CHECK_EQ(f[1], 3.0f * (2.0f * 0.25f));       /* k 1: code 5 (3.0), byte 0's high nibble */
}

/* ModelOpt's FP8 is E4M3 codes with one f32 scale per tensor. Each piece's scale is written once
 * a row, so two projections with their own scales join (`fp8_e4m3*f32[1x*]`, imported: the plane
 * is not the file's bytes), and the value is code * scale. An import rule makes it the served
 * block fp8, each block's scale its piece's rounded to bf16 (counted when that changes it); a
 * piece that ends inside a block is refused. */
TEST(a_modelopt_fp8_weight_reads_its_per_tensor_scale_once_a_row) {
    std::vector<T> ts;
    ts.push_back(fp8("a.weight", { 128, 128 }));
    ts.push_back(f32_scalar("a.weight_scale", 0.5f));
    ts.push_back(f32_scalar("a.input_scale", 2.0f));
    ts.push_back(fp8("b.weight", { 128, 128 }));
    ts.push_back(f32_scalar("b.weight_scale", 0.3f));
    ts.push_back(fp8("c.weight", { 64, 128 }));
    ts.push_back(f32_scalar("c.weight_scale", 0.25f));
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kModelOptConfig));
    Program prog;
    prog.name_map.push_back(map("ab", RAD_MAP_CONCAT, { "a.weight", "b.weight" }));
    prog.name_map.push_back(map("ca", RAD_MAP_CONCAT, { "c.weight", "a.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "ab", false, &w, &why), RAD_OK);
    CHECK(w.imported && !w.trivial);
    char en[96];
    rad_enc_format(&w.enc, en, sizeof en);
    CHECK_EQ(std::string(en), std::string("fp8_e4m3*f32[1x*]"));
    const auto pl = read_planes(w);
    REQUIRE_EQ(pl.size(), (size_t)2);
    CHECK_EQ(rad_load_f32(pl[1].data(), RAD_F32, 0), 0.5f);
    CHECK_EQ(rad_load_f32(pl[1].data(), RAD_F32, 127), 0.5f);
    CHECK_EQ(rad_load_f32(pl[1].data(), RAD_F32, 128), 0.3f);
    CHECK_EQ(rad_load_f32(pl[1].data(), RAD_F32, 255), 0.3f);
    std::vector<float> f((size_t)(256 * 128));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 256, f.data(), &why), RAD_OK);
    int bad = 0;
    for (int64_t r = 0; r < 256; ++r)
        for (int64_t k = 0; k < 128; ++k)
            bad += f[(size_t)(r * 128 + k)] !=
                   (float)(((r % 128) * 128 + k) % 7 - 3) * (r < 128 ? 0.5f : 0.3f);
    CHECK_EQ(bad, 0);

    ImportForm fb;
    fb.block[0] = fb.block[1] = 128;
    fb.scale = RAD_BF16;
    REQUIRE_EQ(ckpt_import_form(&w, fb, &why), RAD_OK);
    rad_enc_format(&w.enc, en, sizeof en);
    CHECK_EQ(std::string(en), std::string("fp8_e4m3*bf16[128x128]"));
    CHECK_EQ(w.rounded, (int64_t)1);              /* 0.3 is not a bf16; 0.5 is */
    const std::vector<float> dec = decode_planes(w);
    REQUIRE_EQ(dec.size(), f.size());
    const float b3 = rad_load_f32(std::vector<uint16_t>{ rad_f32_to_bf16(0.3f) }.data(), RAD_BF16, 0);
    int bad_dec = 0;
    for (int64_t r = 0; r < 256; ++r)
        for (int64_t k = 0; k < 128; ++k)
            bad_dec += dec[(size_t)(r * 128 + k)] !=
                       (float)(((r % 128) * 128 + k) % 7 - 3) * (r < 128 ? 0.5f : b3);
    CHECK_EQ(bad_dec, 0);

    REQUIRE_EQ(ckpt_resolve(ck, prog, "ca", false, &w, &why), RAD_OK);
    CHECK_EQ(ckpt_import_form(&w, fb, &why), (int)RAD_E_SHAPE);
    CHECK(why.find("'c.weight'") != std::string::npos);
}

/* A ModelOpt algorithm this does not read (AWQ-scaled, or NVFP4 in other groups) is refused by
 * name, as is an NVFP4 weight without its second scale. */
TEST(a_modelopt_release_in_an_unread_form_is_refused_by_name) {
    {
        const std::string dir = write_checkpoint(
            { bf16("x", { 2, 2 }, 0) },
            "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"modelopt\","
            "\"quant_algo\":\"W4A8_AWQ\"}}");
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::None);
        CHECK(ck.import_refusal().find("W4A8_AWQ") != std::string::npos);
    }
    {
        const std::string dir = write_checkpoint(
            { bf16("x", { 2, 2 }, 0) },
            "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"modelopt\","
            "\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{\"m.down\":{\"quant_algo\":"
            "\"NVFP4\",\"group_size\":32}}}}");
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::None);
        CHECK(ck.import_refusal().find("m.down") != std::string::npos);
        CHECK(ck.import_refusal().find("32") != std::string::npos);
    }
    {
        std::vector<T> ts;
        ts.push_back(T{ "g.weight", "U8", { 2, 16 }, std::vector<uint8_t>(32, 0x21) });
        ts.push_back(T{ "g.weight_scale", "F8_E4M3", { 2, 2 }, std::vector<uint8_t>(4, 0x38) });
        Checkpoint ck;
        REQUIRE_OK(open_ck(ck, ts, kModelOptConfig));
        expect_resolve_fail(ck, map("g", RAD_MAP_COPY, { "g.weight" }), "weight_scale_2");
    }
}

/* An NVFP4 group whose weights are not 4-bit floats in groups of 16, and a compressed-tensors
 * format this does not read, are refused with the group or format named. */
TEST(a_compressed_tensors_release_in_an_unread_form_is_refused_by_name) {
    {
        const char* cfg =
            "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":"
            "\"compressed-tensors\",\"format\":\"nvfp4-pack-quantized\",\"config_groups\":{"
            "\"group_0\":{\"format\":\"nvfp4-pack-quantized\",\"weights\":{\"num_bits\":4,"
            "\"type\":\"float\",\"group_size\":32}}}}}";
        const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) }, cfg);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::None);
        CHECK(ck.import_refusal().find("group_0") != std::string::npos);
    }
    {
        const char* cfg =
            "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":"
            "\"compressed-tensors\",\"format\":\"int-quantized\",\"config_groups\":{"
            "\"group_0\":{\"format\":\"int-quantized\",\"weights\":{\"num_bits\":8,"
            "\"type\":\"int\"}}}}}";
        Checkpoint ck;
        REQUIRE_OK(open_ck(ck, { bf16("x", { 2, 2 }, 0) }, cfg));
        CHECK(ck.imports() == Checkpoint::Import::None);
        CHECK(ck.import_refusal().find("int-quantized") != std::string::npos);
        CHECK(ck.import_refusal().find("nvfp4-pack-quantized") != std::string::npos);
    }
}

/* A compressed-tensors release whose groups are all FP8 has nothing to import and nothing to
 * refuse: it is a CtFp8 import (so the family's quantised plugin serves it), and each weight
 * reads stock with its per-row scale. */
TEST(a_compressed_tensors_fp8_release_reads_stock_with_no_import_refusal) {
    const char* cfg =
        "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":"
        "\"compressed-tensors\",\"format\":\"float-quantized\",\"config_groups\":{"
        "\"group_0\":{\"format\":\"float-quantized\",\"weights\":{\"num_bits\":8,"
        "\"type\":\"float\",\"strategy\":\"channel\"}}}}}";
    const std::string dir =
        write_checkpoint(fp8_rows("a", 2, 128, { 2, 1 }, [](int64_t n) { return n ? -2.0f : 4.0f; }),
                         cfg);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::CtFp8);
    CHECK(ck.import_refusal().empty());
    CHECK(ck.meta().get("imported_quantization_config.quant_method") != nullptr);
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, "a", "a.weight", &w, &why));
    CHECK(w.trivial && !w.imported);
    std::vector<float> f(128);
    REQUIRE_EQ(ckpt_rows_f32(w, 1, 1, f.data(), &why), RAD_OK);
    CHECK_EQ(f[5], (float)((128 + 5) % 7 - 3) * -2.0f);
}

/* Qwen3.8-Flash-Next-FP8 ships its n-gram table as FP8 shards, `X.shard_<i>.weight`, under one
 * scale, `X.weight_scale`. Joined along rows they are one table with one scale, byte for byte:
 * `fp8_e4m3*bf16[*x*]`, the scale plane its single element, and the rows decode by it. */
TEST(fp8_shards_under_one_shared_scale_are_one_table_with_one_scale) {
    T sc{ "t.weight_scale", "BF16", { 1 }, {} };
    sc.bytes.resize(2);
    rad_store_f32(sc.bytes.data(), RAD_BF16, 0, 0.5f);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { fp8("t.shard_0.weight", { 3, 128 }), fp8("t.shard_1.weight", { 2, 128 }), sc }));
    Program prog;
    prog.name_map.push_back(map("t", RAD_MAP_CONCAT, { "t.shard_0.weight", "t.shard_1.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "t", false, &w, &why), RAD_OK);
    CHECK(w.trivial && !w.imported);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)0);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)0);
    CHECK_EQ(w.rows, (int64_t)5);
    std::vector<float> f(128);
    REQUIRE_EQ(ckpt_rows_f32(w, 3, 1, f.data(), &why), RAD_OK);   /* shard 1's row 0 */
    CHECK_EQ(f[5], (float)(5 % 7 - 3) * 0.5f);
    std::vector<uint16_t> sp(1);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 1, sp.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 0), 0.5f);
    std::vector<uint8_t> raw(128);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 3, 1, raw.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(raw.data(), RAD_F8E4M3, 5), (float)(5 % 7 - 3));

    /* One shard alone is the same table, and a scale of another name is not borrowed. */
    prog.name_map.push_back(map("u", RAD_MAP_COPY, { "t.shard_1.weight" }));
    REQUIRE_EQ(ckpt_resolve(ck, prog, "u", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
}

/* Per-row FP8 is `fp8_e4m3*<s>[1x*]` whether the scale ships as [N, 1] (compressed-tensors'
 * channel strategy) or [N], and byte for byte: the plane is the shipped scales in row order. */
TEST(a_per_row_fp8_weight_is_one_scale_per_row_in_either_shape) {
    for (const std::vector<int64_t>& shape : { std::vector<int64_t>{ 2, 1 }, std::vector<int64_t>{ 2 } }) {
        const std::string dir =
            write_checkpoint(fp8_rows("a", 2, 128, shape, [](int64_t n) { return n ? -2.0f : 4.0f; }),
                             kConfig);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CkptWeight w;
        std::string why;
        REQUIRE_OK(resolve_one(ck, "a", "a.weight", &w, &why));
        CHECK(w.trivial);
        REQUIRE_EQ(w.enc.n_planes, 2);
        CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
        CHECK_EQ(w.enc.plane[1].block[1], (int64_t)0);
        std::vector<uint8_t> sp(4);
        REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 2, sp.data(), &why), RAD_OK);
        CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 0), 4.0f);
        CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 1), -2.0f);
        std::vector<float> f(128);
        REQUIRE_EQ(ckpt_rows_f32(w, 1, 1, f.data(), &why), RAD_OK);
        int bad = 0;
        for (int64_t k = 0; k < 128; ++k)
            if (f[(size_t)k] != (float)(((128 + k) % 7) - 3) * -2.0f) ++bad;
        CHECK_EQ(bad, 0);
    }
}

/* A row join of per-row pieces reads each piece's own scales at the piece's own rows. */
TEST(a_fusion_of_per_row_fp8_pieces_decodes_each_scale) {
    std::vector<T> ts = fp8_rows("g", 4, 8, { 4, 1 }, [](int64_t n) { return 1.0f + (float)n; });
    for (T& t : fp8_rows("u", 3, 8, { 3, 1 }, [](int64_t n) { return 8.0f + (float)n; }))
        ts.push_back(t);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("gu", RAD_MAP_CONCAT, { "g.weight", "u.weight" }), &w, &why));
    CHECK(w.trivial);
    /* logical row 6 is u's row 2: u's scale 10, u's codes from u's own element 16 */
    std::vector<float> f(8);
    REQUIRE_EQ(ckpt_rows_f32(w, 6, 1, f.data(), &why), RAD_OK);
    int bad = 0;
    for (int64_t k = 0; k < 8; ++k)
        if (f[(size_t)k] != (float)(((16 + k) % 7) - 3) * 10.0f) ++bad;
    CHECK_EQ(bad, 0);
    std::vector<uint8_t> sp(7 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 7, sp.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 3), 4.0f);
    CHECK_EQ(rad_load_f32(sp.data(), RAD_BF16, 4), 8.0f);
}

/* A column join of FP8 pieces states no encoding, since the read takes scale planes along rows
 * only, and the read refuses it with the reason. */
TEST(a_column_join_of_fp8_pieces_has_no_encoding_and_refuses_the_read) {
    T l = fp8("l.weight", { 4, 8 }), r = fp8("r.weight", { 4, 16 });
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { l, bf16("l.weight_scale", { 4, 1 }, 1.0f), r, bf16("r.weight_scale", { 4, 1 }, 1.0f) },
        kConfig));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("lr", RAD_MAP_CONCAT, { "l.weight", "r.weight" }, {}, 1), &w, &why));
    CHECK(!w.trivial);
    CHECK(w.why.find("column") != std::string::npos);
    CHECK_EQ(w.enc.n_planes, (int)0);
    std::vector<float> f(24);
    CHECK(ckpt_rows_f32(w, 0, 1, f.data(), &why) < 0);
    CHECK(why.find("lr") != std::string::npos);
}

/* Only an FP8 weight takes `X.weight_scale` as its scale plane: a bf16 weight beside an unrelated
 * tensor of that name reads plain. */
TEST(a_bf16_weight_beside_a_weight_scale_tensor_reads_plain) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { bf16("a.weight", { 2, 8 }, 1.0f), bf16("a.weight_scale", { 2, 1 }, 3.0f) }));
    CkptWeight w;
    REQUIRE_OK(resolve_one(ck, "a", "a.weight", &w));
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
}

/* A row join that ends inside the checkpoint's declared block is not served as it stands, but it
 * is read with that block, not a guessed 128, so a recipe quantises the piece's own values. */
TEST(a_fp8_join_that_ends_inside_a_custom_block_reads_with_that_block) {
    const char* cfg =
        "{\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"fp8\","
        "\"fmt\":\"e4m3\",\"weight_block_size\":[64,64]}}";
    T p = fp8("p.weight", { 100, 128 }), q = fp8("q.weight", { 64, 128 });
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { p, bf16("p.weight_scale_inv", { 2, 2 }, 10.0f), q, bf16("q.weight_scale_inv", { 1, 2 }, 10.0f) },
        cfg));
    CHECK_EQ(ck.fp8_block_rows(), (int64_t)64);
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("pq", RAD_MAP_CONCAT, { "p.weight", "q.weight" }), &w, &why));
    CHECK(!w.trivial);
    CHECK(w.why.find("inside a scale block") != std::string::npos);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)64);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)64);
    /* p's row 90 is in its second 64-row block: element 2 of p's [2, 2] plane, 12 (a 128 block
     * would give 10). Column 100 is block column 1, 13. */
    std::vector<float> f(128);
    REQUIRE_EQ(ckpt_rows_f32(w, 90, 1, f.data(), &why), RAD_OK);
    CHECK_EQ(f[0], ((float)((90 * 128) % 7) - 3.0f) * 12.0f);
    CHECK_EQ(f[100], ((float)((90 * 128 + 100) % 7) - 3.0f) * 13.0f);
    /* q's row 50: element 1 of its [1, 2] plane, 11. */
    REQUIRE_EQ(ckpt_rows_f32(w, 150, 1, f.data(), &why), RAD_OK);
    CHECK_EQ(f[100], ((float)((50 * 128 + 100) % 7) - 3.0f) * 11.0f);
}

/* A weight that joins a block-scaled piece with a per-row one has no encoding that reads it, and
 * the read refuses it with the reason. */
TEST(a_fp8_weight_mixed_block_and_per_row_refuses_the_read) {
    T b = fp8("b.weight", { 128, 128 }), c = fp8("c.weight", { 32, 128 });
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { b, bf16("b.weight_scale_inv", { 1, 1 }, 1.0f), c, bf16("c.weight_scale", { 32, 1 }, 1.0f) },
        kConfig));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("bc", RAD_MAP_CONCAT, { "b.weight", "c.weight" }), &w, &why));
    CHECK(!w.trivial);
    CHECK(w.why.find("disagree") != std::string::npos);
    CHECK_EQ(w.enc.n_planes, (int)0);
    std::vector<float> f(128);
    CHECK(ckpt_rows_f32(w, 0, 1, f.data(), &why) < 0);
}

/* ================================================================== derived weights */
/* f32 values `v`, as an EMA codebook ships. */
T f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
    T t{ name, "F32", shape, {} };
    t.bytes.resize(v.size() * 4);
    std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    return t;
}

/* A linear kept (in, out) is read (out, in): each leading slice transposed, the weight not
 * trivial (a recipe rule stores it). */
TEST(a_transposed_weight_swaps_its_last_two_dimensions_in_each_slice) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("head.weight", { 2, 3, 4 }, 0.0f) }));
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("ht", RAD_MAP_TRANSPOSE, { "head.weight" }), &w, &why));
    CHECK(!w.trivial);
    REQUIRE_EQ(w.rank, (uint32_t)3);
    CHECK_EQ(w.shape[0], (int64_t)2);
    CHECK_EQ(w.shape[1], (int64_t)4);
    CHECK_EQ(w.shape[2], (int64_t)3);
    std::vector<float> f(2 * 4 * 3);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 8, f.data(), &why), RAD_OK);
    /* Element (s, j, i) is the source's (s, i, j), which bf16() made s * 12 + i * 4 + j. */
    for (int s = 0; s < 2; ++s)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 3; ++i)
                CHECK_EQ(f[(size_t)(s * 12 + j * 3 + i)], (float)(s * 12 + i * 4 + j));
}

/* An expert's w2 is a dim-0 sub-tensor of a stacked [n_expert, in, out] tensor, transposed into
 * the [out, in] table a grouped GEMM reads. Ignoring src_index would give every expert the whole
 * stack, and transposing before slicing would mix experts. */
TEST(a_transposed_expert_slice_takes_its_dim0_sub_tensor_then_transposes) {
    std::vector<float> v(8 * 4 * 3);
    for (size_t i = 0; i < v.size(); ++i) v[i] = (float)i;
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { f32("w2", { 8, 4, 3 }, v) }));
    Program prog;
    std::vector<std::string> names;
    names.reserve(8);
    for (int e = 0; e < 8; ++e) names.push_back("w2." + std::to_string(e));
    for (int e = 0; e < 8; ++e)
        prog.name_map.push_back(map(names[(size_t)e].c_str(), RAD_MAP_TRANSPOSE, { "w2" }, { e }));
    prog.name_map.push_back(map("w2.bad", RAD_MAP_TRANSPOSE, { "w2" }, { 8 }));
    CkptWeight w;
    std::string why;
    for (int e = 0; e < 8; ++e) {
        const std::string& name = names[(size_t)e];
        REQUIRE_EQ(ckpt_resolve(ck, prog, name, false, &w, &why), RAD_OK);
        CHECK(!w.trivial);
        REQUIRE_EQ(w.rank, (uint32_t)2);
        CHECK_EQ(w.shape[0], (int64_t)3);
        CHECK_EQ(w.shape[1], (int64_t)4);
        std::vector<float> f(3 * 4);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 3, f.data(), &why), RAD_OK);
        /* Element (j, i) is the source's (e, i, j). */
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 4; ++i)
                CHECK_EQ(f[(size_t)(j * 4 + i)], (float)(e * 12 + i * 3 + j));
    }
    CHECK(ckpt_resolve(ck, prog, "w2.bad", false, &w, &why) < 0);
}

/* A stack flattened over the rows of a rank-2 tensor (Nomic's experts.mlp.w1 and w2 are
 * [n_expert * n_ff, n_embd]) takes src_rows as one expert's row count. w1 is a copy of the block,
 * w2 the same block transposed. */
TEST(a_flat_expert_stack_is_one_blocks_rows_before_transposing) {
    std::vector<float> v(8 * 4 * 3);
    for (size_t i = 0; i < v.size(); ++i) v[i] = (float)i;
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { f32("w", { 8 * 4, 3 }, v) }));
    Program prog;
    std::vector<std::string> names;
    names.reserve(16);
    for (int e = 0; e < 8; ++e) names.push_back("w1." + std::to_string(e));
    for (int e = 0; e < 8; ++e) names.push_back("w2." + std::to_string(e));
    for (int e = 0; e < 8; ++e) {
        RadNameMap a = map(names[(size_t)e].c_str(), RAD_MAP_COPY, { "w" }, { e });
        a.src_rows[0] = 4;
        prog.name_map.push_back(a);
        RadNameMap t = map(names[(size_t)(8 + e)].c_str(), RAD_MAP_TRANSPOSE, { "w" }, { e });
        t.src_rows[0] = 4;
        prog.name_map.push_back(t);
    }
    CkptWeight w1, w2;
    std::string why;
    for (int e = 0; e < 8; ++e) {
        REQUIRE_EQ(ckpt_resolve(ck, prog, names[(size_t)e], false, &w1, &why), RAD_OK);
        REQUIRE_EQ(w1.rank, (uint32_t)2);
        CHECK_EQ(w1.shape[0], (int64_t)4);
        CHECK_EQ(w1.shape[1], (int64_t)3);
        std::vector<float> f1(4 * 3);
        REQUIRE_EQ(ckpt_rows_f32(w1, 0, 4, f1.data(), &why), RAD_OK);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 3; ++j)
                CHECK_EQ(f1[(size_t)(i * 3 + j)], (float)(e * 12 + i * 3 + j));

        REQUIRE_EQ(ckpt_resolve(ck, prog, names[(size_t)(8 + e)], false, &w2, &why), RAD_OK);
        REQUIRE_EQ(w2.rank, (uint32_t)2);
        CHECK_EQ(w2.shape[0], (int64_t)3);
        CHECK_EQ(w2.shape[1], (int64_t)4);
        std::vector<float> f2(3 * 4);
        REQUIRE_EQ(ckpt_rows_f32(w2, 0, 3, f2.data(), &why), RAD_OK);
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 4; ++i)
                CHECK_EQ(f2[(size_t)(j * 4 + i)], (float)(e * 12 + i * 3 + j));
    }
    RadNameMap bad = map("w1.bad", RAD_MAP_COPY, { "w" }, { 8 });
    bad.src_rows[0] = 4;
    prog.name_map.push_back(bad);
    CHECK(ckpt_resolve(ck, prog, "w1.bad", false, &w1, &why) < 0);
}

/* An EMA codebook is its sums over max(usage, 1e-5), row by row; codebooks declared in pieces
 * stack along dim 0. */
TEST(an_ema_codebook_divides_its_sums_by_their_usage_and_stacks) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, 
        { f32("a.embedding_sum", { 2, 2 }, { 2.0f, 4.0f, 3.0f, 6.0f }),
          f32("a.cluster_usage", { 2 }, { 2.0f, 0.0f }),
          f32("b.embedding_sum", { 2, 2 }, { 8.0f, 1.0f, 5.0f, 5.0f }),
          f32("b.cluster_usage", { 2 }, { 4.0f, 5.0f }) },
        kConfig));
    Program prog;
    prog.name_map.push_back(map("cb", RAD_MAP_EMA, { "a.embedding_sum", "a.cluster_usage" }));
    prog.name_map.push_back(map("cb", RAD_MAP_EMA, { "b.embedding_sum", "b.cluster_usage" }));
    prog.name_map.push_back(map("short", RAD_MAP_EMA, { "a.embedding_sum", "b.embedding_sum" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "cb", false, &w, &why), RAD_OK);
    CHECK(!w.trivial);
    CHECK_EQ(w.shape[0], (int64_t)4);
    CHECK_EQ(w.shape[1], (int64_t)2);
    std::vector<float> f(8);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 4, f.data(), &why), RAD_OK);
    const float want[8] = { 1.0f, 2.0f, 3.0f / 1e-5f, 6.0f / 1e-5f, 2.0f, 0.25f, 1.0f, 1.0f };
    for (int i = 0; i < 8; ++i) CHECK_EQ(f[(size_t)i], want[i]);
    /* Usage that is not one count a row is refused. */
    expect_resolve_fail(ck, prog, "short", nullptr, RAD_E_SHAPE);
}

/* A folder holding a model of its own beside the checkpoint's weights (a codec) is read as part
 * of it: its tensors and its config under the folder's name. */
TEST(a_companion_folder_is_read_under_its_name) {
    const std::string dir = write_checkpoint({ bf16("w", { 2, 2 }, 1.0f) }, kConfig);
    const std::string sub = dir + "/codec";
    REQUIRE_EQ(mkdir(sub.c_str(), 0755), 0);
    write_shard(sub + "/model.safetensors", { bf16("decoder.x", { 2, 2 }, 5.0f) });
    write_file(sub + "/config.json", "{\"model_type\": \"tok\", \"decoder_config\": {\"dim\": 7}}");
    /* A folder without weights of its own is not a model. */
    REQUIRE_EQ(mkdir((dir + "/notes").c_str(), 0755), 0);
    write_file(dir + "/notes/config.json", "{}");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.find("w") != nullptr);
    CHECK(ck.find("codec.decoder.x") != nullptr);
    CHECK(ck.find("decoder.x") == nullptr);
    auto mget = [&](const char* k) {
        const char* v = ck.meta().get(k);
        return std::string(v ? v : "");
    };
    CHECK_EQ(mget("codec.model_type"), std::string("tok"));
    CHECK_EQ(mget("codec.decoder_config.dim"), std::string("7"));
}

namespace {

/* A RAD_MAP_ROWS or RAD_MAP_COLS map: source k starts at index[k] and spans rows[k]. */
RadNameMap ranged(const char* declared, int mode, std::vector<const char*> src,
                  std::vector<int> index, std::vector<int64_t> rows) {
    RadNameMap m = map(declared, mode, std::move(src), std::move(index));
    for (size_t i = 0; i < rows.size(); ++i) m.src_rows[i] = rows[i];
    return m;
}

}  /* namespace */

/* A column range of the last dimension, in every leading slice; a range past the end is
 * refused. */
TEST(a_column_range_is_those_columns_of_every_row) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("x.weight", { 3, 5 }, 0.0f) }));
    Program prog;
    prog.name_map.push_back(ranged("xc", RAD_MAP_COLS, { "x.weight" }, { 1 }, { 3 }));
    prog.name_map.push_back(ranged("far", RAD_MAP_COLS, { "x.weight" }, { 3 }, { 3 }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "xc", false, &w, &why), RAD_OK);
    CHECK(!w.trivial);
    REQUIRE_EQ(w.rank, (uint32_t)2);
    CHECK_EQ(w.shape[0], (int64_t)3);
    CHECK_EQ(w.shape[1], (int64_t)3);
    std::vector<float> f(9);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 3, f.data(), &why), RAD_OK);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) CHECK_EQ(f[(size_t)(r * 3 + c)], (float)(r * 5 + 1 + c));
    expect_resolve_fail(ck, prog, "far", nullptr, RAD_E_SHAPE);
}

/* Row pieces declared over several maps of one name join in declaration order, so a permutation
 * of a weight's rows can be stated one row at a time. */
TEST(row_pieces_over_several_maps_join_in_order) {
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { bf16("w", { 4, 3 }, 0.0f) }));
    Program prog;
    prog.name_map.push_back(ranged("p", RAD_MAP_ROWS, { "w" }, { 2 }, { 1 }));
    prog.name_map.push_back(ranged("p", RAD_MAP_ROWS, { "w", "w" }, { 0, 3 }, { 1, 1 }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p", false, &w, &why), RAD_OK);
    CHECK_EQ(w.shape[0], (int64_t)3);
    CHECK_EQ(w.shape[1], (int64_t)3);
    std::vector<float> f(9);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 3, f.data(), &why), RAD_OK);
    const int order[3] = { 2, 0, 3 };
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) CHECK_EQ(f[(size_t)(r * 3 + c)], (float)(order[r] * 3 + c));
}

/* A row piece of a ModelOpt NVFP4 weight is those rows of its codes and of its scale plane, so
 * Nemotron-H's z | x|B|C | dt pieces of one NVFP4 in_proj resolve: rows 1 and 2 of a 4-row weight
 * whose rows have their own block scales decode to rows 1 and 2 of the whole weight. Rows past the
 * weight are refused. */
TEST(a_row_piece_of_an_nvfp4_weight_is_those_rows_of_its_codes_and_scales) {
    const int64_t N = 4, K = 32;
    std::vector<T> ts;
    T p{ "g.weight", "U8", { N, K / 2 }, {} };
    for (int64_t i = 0; i < N * K / 2; ++i) p.bytes.push_back((uint8_t)((i * 37 + 11) & 0xFF));
    ts.push_back(p);
    T s{ "g.weight_scale", "F8_E4M3", { N, K / 16 }, {} };
    static const uint8_t kScale[4][2] = { { 0x40, 0x30 }, { 0x38, 0x48 }, { 0x30, 0x40 }, { 0x48, 0x38 } };
    for (int64_t n = 0; n < N; ++n)
        for (int64_t b = 0; b < 2; ++b) s.bytes.push_back(kScale[n][b]);
    ts.push_back(s);
    ts.push_back(f32_scalar("g.weight_scale_2", 0.25f));
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, ts, kModelOptConfig));
    Program prog;
    prog.name_map.push_back(map("whole", RAD_MAP_COPY, { "g.weight" }));
    prog.name_map.push_back(ranged("mid", RAD_MAP_ROWS, { "g.weight" }, { 1 }, { 2 }));
    prog.name_map.push_back(ranged("past", RAD_MAP_ROWS, { "g.weight" }, { 3 }, { 2 }));
    CkptWeight whole, mid;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "whole", false, &whole, &why), RAD_OK);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "mid", false, &mid, &why), RAD_OK);
    CHECK(mid.imported && !mid.trivial);
    CHECK_EQ(mid.shape[0], (int64_t)2);
    CHECK_EQ(mid.shape[1], K);
    char en[96];
    rad_enc_format(&mid.enc, en, sizeof en);
    CHECK_EQ(std::string(en), std::string("fp4_e2m1*f32[1x16]"));
    std::vector<float> a((size_t)(N * K)), b((size_t)(2 * K));
    REQUIRE_EQ(ckpt_rows_f32(whole, 0, N, a.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_rows_f32(mid, 0, 2, b.data(), &why), RAD_OK);
    int bad = 0;
    for (int64_t i = 0; i < 2 * K; ++i) bad += b[(size_t)i] != a[(size_t)(K + i)];
    CHECK_EQ(bad, 0);
    CkptWeight past;
    expect_resolve_fail(ck, prog, "past", nullptr, RAD_E_SHAPE);
}

/* A release split into single files merges them under their own names; a name two files share
 * is refused. The metadata and tokenizer come from the directory set before open(). */
TEST(single_files_merge_by_name_and_read_their_metadata_elsewhere) {
    const std::string dir = fresh_dir();
    write_shard(dir + "/dit.safetensors", { bf16("net.a", { 2, 2 }, 1.0f) });
    write_shard(dir + "/te.safetensors", { bf16("model.b", { 2, 2 }, 2.0f) });
    write_shard(dir + "/dup.safetensors", { bf16("net.a", { 2, 2 }, 3.0f) });
    const std::string meta = fresh_dir();
    write_file(meta + "/config.json", "{\"model_type\":\"qwen3\",\"hidden_size\":64}");
    write_file(meta + "/tokenizer.json", "{}");
    Checkpoint ck;
    ck.set_meta_dir(meta);
    REQUIRE_EQ(ck.open(dir + "/dit.safetensors"), RAD_OK);
    REQUIRE_EQ(ck.add_file(dir + "/te.safetensors"), RAD_OK);
    CHECK(ck.find("net.a") != nullptr);
    CHECK(ck.find("model.b") != nullptr);
    CHECK(ck.add_file(dir + "/dup.safetensors") < 0);
    const char* mt = ck.meta().get("model_type");
    CHECK_EQ(std::string(mt ? mt : ""), std::string("qwen3"));
    CHECK_EQ(ck.tok_dir(), meta);
}

TEST(a_bailing_gguf_must_promise_a_walkable_layer_count) {
    /* bailingmoe3_layouts rebuilds the release layout by walking every layer the container
     * claims, on the open path and before any plugin runs. A GGUF naming 2^62 layers is
     * therefore not a slow load but a permanent hang -- and a negative dense prefix opens a
     * second loop of the same order. Both must refuse at open, quickly, RAD_E_FORMAT. */
    const std::string dir = fresh_dir();
    auto bailing_kvs = [](int64_t layers, int64_t dense, int64_t heads = 4, int64_t latent = 512) {
        return std::vector<GKv>{
            { "general.architecture", 8, 0, { "bailingmoe3" } },
            { "bailingmoe3.block_count", 10, (double)layers, {} },
            { "bailingmoe3.embedding_length", 4, 64, {} },
            { "bailingmoe3.attention.head_count", 10, (double)heads, {} },
            { "bailingmoe3.feed_forward_length", 4, 128, {} },
            { "bailingmoe3.context_length", 4, 4096, {} },
            { "bailingmoe3.kda.head_dim", 4, 128, {} },
            { "bailingmoe3.rope.dimension_count", 4, 64, {} },
            { "bailingmoe3.attention.key_length_mla", 4, 192, {} },
            { "bailingmoe3.attention.value_length_mla", 4, 128, {} },
            { "bailingmoe3.attention.kv_lora_rank", 10, (double)latent, {} },
            { "bailingmoe3.expert_feed_forward_length", 4, 256, {} },
            { "bailingmoe3.leading_dense_block_count", 10, (double)dense, {} },
        };
    };
    const std::string huge = dir + "/huge.gguf";
    write_gguf(huge, bailing_kvs(4611686018427387904LL, 0), {});
    Checkpoint ck;
    REQUIRE_EQ(ck.open(huge), RAD_E_FORMAT);
    const std::string neg = dir + "/neg.gguf";
    write_gguf(neg, bailing_kvs(4, -4611686018427387904LL), {});
    Checkpoint ck2;
    REQUIRE_EQ(ck2.open(neg), RAD_E_FORMAT);
    /* The bound must not bite the honest: a small stack opens (no tensors, so the walk finds
     * nothing to rebuild, and open returns OK exactly as before). */
    const std::string sane = dir + "/sane.gguf";
    write_gguf(sane, bailing_kvs(4, 1), {});
    Checkpoint ck3;
    REQUIRE_EQ(ck3.open(sane), RAD_OK);
    /* The widths the layout products are built from are bounded too: past the caps they are
     * vector sizes and wrapped row products, not geometry. */
    const std::string wide = dir + "/wide.gguf";
    write_gguf(wide, bailing_kvs(4, 1, 4611686018427387904LL), {});
    Checkpoint ck4;
    REQUIRE_EQ(ck4.open(wide), RAD_E_FORMAT);
    const std::string deep_rank = dir + "/deep_rank.gguf";
    write_gguf(deep_rank, bailing_kvs(4, 1, 4, 4611686018427387904LL), {});
    Checkpoint ck5;
    REQUIRE_EQ(ck5.open(deep_rank), RAD_E_FORMAT);
}

TEST(raon_mhc_fuses_the_release_selectors_into_the_plugin_triple) {
    /* The MXFP8 release ships each site unfused; the import rebuilds the fused fn/scale/base
     * the plugin declares (s = 2, hidden 3: phi [2,6] pre/post, [1,6] z, sel = 5). Element i
     * is tag + (i % 64), so a fused row identifies its source row. */
    const std::string cfg = "{\"model_type\":\"raon1_mini\",\"hidden_size\":3,"
                            "\"num_hidden_layers\":1,\"raon_mhc_streams\":2}";
    const std::string p = "model.layers.0.self_attn_raon_mhc.";
    const std::string dir = write_checkpoint({
        bf16(p + "phi_pre", { 2, 6 }, 100), bf16(p + "phi_post", { 2, 6 }, 150),
        bf16(p + "res.phi_z", { 1, 6 }, 200),
        bf16(p + "alpha_pre", {}, 7), bf16(p + "alpha_post", {}, 8),
        bf16(p + "res.alpha_z", {}, 9), cache_scale_f32(p + "res.eta", 1.5f),
        bf16(p + "b_pre", { 2 }, 40), bf16(p + "b_post", { 2 }, 44),
        bf16(p + "res.b_z", { 1 }, 60),
    }, cfg);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    const SrcTensor* fn = ck.find("blk.0.hc_attn_fn.weight");
    REQUIRE(fn != nullptr);
    REQUIRE((fn->shape == std::vector<int64_t>{ 5, 6 }));
    const float want[5][6] = { { 100, 101, 102, 103, 104, 105 },
                               { 106, 107, 108, 109, 110, 111 },
                               { 150, 151, 152, 153, 154, 155 },
                               { 156, 157, 158, 159, 160, 161 },
                               { 200, 201, 202, 203, 204, 205 } };
    int bad = 0;
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 6; ++c)
            bad += rad_load_f32(fn->data, RAD_F32, (int64_t)(r * 6 + c)) != want[r][c];
    CHECK_EQ(bad, 0);
    const SrcTensor* sc = ck.find("blk.0.hc_attn_scale.weight");
    REQUIRE(sc != nullptr);
    REQUIRE(sc->shape == std::vector<int64_t>{ 4 });
    CHECK(rad_load_f32(sc->data, RAD_F32, 0) == 7.f);
    CHECK(rad_load_f32(sc->data, RAD_F32, 1) == 8.f);
    CHECK(rad_load_f32(sc->data, RAD_F32, 2) == 9.f);
    CHECK(rad_load_f32(sc->data, RAD_F32, 3) == 1.5f);
    const SrcTensor* base = ck.find("blk.0.hc_attn_base.weight");
    REQUIRE(base != nullptr);
    REQUIRE(base->shape == std::vector<int64_t>{ 5 });
    const float bwant[5] = { 40, 41, 44, 45, 60 };
    for (int i = 0; i < 5; ++i)
        CHECK(rad_load_f32(base->data, RAD_F32, i) == bwant[i]);
    /* The absent mlp site builds nothing and refuses nothing. */
    CHECK(ck.find("blk.0.hc_ffn_fn.weight") == nullptr);
    /* A source that already spells the triple (the GGUF export) is walked and left alone. */
    const std::string fused = write_checkpoint({ bf16("blk.0.hc_attn_fn.weight", { 5, 6 }, 1) }, cfg);
    Checkpoint ck2;
    REQUIRE_EQ(ck2.open(fused), RAD_OK);
    REQUIRE(ck2.find("blk.0.hc_attn_fn.weight") != nullptr);
    CHECK(ck2.find("blk.0.hc_attn_base.weight") == nullptr);   /* nothing was invented */
    /* A stream count that is not a whole number or past the cap refuses the container. */
    const std::string junk = write_checkpoint({ bf16(p + "phi_pre", { 2, 6 }, 100) },
        "{\"model_type\":\"raon1_mini\",\"hidden_size\":3,\"num_hidden_layers\":1,"
        "\"raon_mhc_streams\":\"two\"}");
    Checkpoint ck3;
    CHECK_EQ(ck3.open(junk), RAD_E_FORMAT);
    const std::string wide = write_checkpoint({ bf16(p + "phi_pre", { 2, 6 }, 100) },
        "{\"model_type\":\"raon1_mini\",\"hidden_size\":3,\"num_hidden_layers\":1,"
        "\"raon_mhc_streams\":40}");
    Checkpoint ck4;
    CHECK_EQ(ck4.open(wide), RAD_E_FORMAT);
    /* Half a site is a broken container, not a container to invent parts for. */
    const std::string half = write_checkpoint({ bf16(p + "phi_pre", { 2, 6 }, 100),
                                                bf16(p + "phi_post", { 2, 6 }, 150) }, cfg);
    Checkpoint ck5;
    CHECK_EQ(ck5.open(half), RAD_E_FORMAT);
}

/* pack_of inverts unpack for the native-layout types: any bytes as blocks, unpacked into their
 * planes and packed again, come back unchanged (every bit pattern is a valid block of these
 * types: codes, scales and signs are copied, never interpreted). */
TEST(ggml_pack_inverts_unpack_for_every_block) {
    const uint32_t types[] = { 8 /* q8_0 */, 13 /* q5_K */, 14 /* q6_K */, 20 /* iq4_nl */,
                               16 /* iq2_xxs */, 19 /* iq1_s */, 18 /* iq3_xxs */ };
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (uint32_t ty : types) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(ty);
        REQUIRE(k != nullptr);
        const lq::ggml::PackFn pack = lq::ggml::pack_of(ty);
        REQUIRE(pack != nullptr);
        const RadEncoding e = lq::ggml::encoding_of(k->type);
        for (int64_t nb : { (int64_t)1, (int64_t)3, (int64_t)7 }) {
            std::vector<uint8_t> blocks((size_t)(nb * (int64_t)k->block_bytes)), back(blocks.size(), 0xA5);
            for (uint8_t& b : blocks) {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                b = (uint8_t)(seed >> 56);
            }
            const int64_t cols = nb * k->block;
            std::vector<std::vector<uint8_t>> planes((size_t)e.n_planes);
            std::vector<uint8_t*> row((size_t)e.n_planes, nullptr);
            for (int i = 0; i < e.n_planes; ++i) {
                const RadEncPlane& pl = e.plane[i];
                if (pl.kind == RAD_PLANE_TABLE || (pl.block[0] == 0 && pl.block[1] == 0)) continue;
                int64_t pr = 0, pc = 0;
                rad_enc_plane_dims(&pl, 1, cols, &pr, &pc);
                planes[(size_t)i].assign((size_t)(rad_enc_row_bytes(pl.dtype, pc) + 8), 0);
                row[(size_t)i] = planes[(size_t)i].data();
            }
            k->unpack(blocks.data(), nb, row.data());
            pack((const uint8_t* const*)row.data(), nb, back.data());
            CHECK(blocks == back);
            if (blocks != back) {
                size_t at = 0;
                while (at < blocks.size() && blocks[at] == back[at]) ++at;
                fprintf(stderr, "  %s nb=%lld: first byte differing at %zu of %zu (%02x vs %02x)\n",
                        k->name, (long long)nb, at, blocks.size(), blocks[at], back[at]);
            }
        }
    }
}

/* Each GGUF type's encoding is its own (arch/common/rad_ggml.h names a weight's type by its encoding,
 * so two types with one encoding would be read as whichever comes first). Every pair of types the
 * import reads differs. */
TEST(ggml_encodings_are_distinct) {
    std::vector<const lq::ggml::PlaneKind*> kinds;
    for (uint32_t t = 0; t < 64; ++t)
        if (const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(t)) kinds.push_back(k);
    REQUIRE(kinds.size() >= 6);
    for (size_t i = 0; i < kinds.size(); ++i)
        for (size_t j = i + 1; j < kinds.size(); ++j) {
            const RadEncoding a = lq::ggml::encoding_of(kinds[i]->type);
            const RadEncoding b = lq::ggml::encoding_of(kinds[j]->type);
            if (rad_enc_equal(&a, &b))
                fprintf(stderr, "  %s and %s share an encoding\n", kinds[i]->name, kinds[j]->name);
            CHECK(!rad_enc_equal(&a, &b));
        }
}

/* No GGUF type's encoding is OCP MXFP4's (fp4_e2m1 codes, an e8m0 exponent per 32): MXFP4 is a
 * retired weight format, refused by name (arch/common/rad_linear.h, linear_retired), and a type sharing
 * its encoding would let arch/common/rad_ggml.h name such a weight a GGUF type and serve it. */
TEST(no_ggml_type_has_the_mxfp4_encoding) {
    RadEncoding mx;
    rad_enc_clear(&mx);
    rad_enc_copy_str(mx.scheme, "affine");
    rad_enc_add_plane(&mx, "codes", RAD_FP4E2M1, 1, 1);
    rad_enc_add_plane(&mx, "scale", RAD_E8M0, 1, 32);
    for (uint32_t t = 0; t < 64; ++t)
        if (const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(t)) {
            const RadEncoding e = lq::ggml::encoding_of(k->type);
            if (rad_enc_equal(&e, &mx)) fprintf(stderr, "  %s has MXFP4's encoding\n", k->name);
            CHECK(!rad_enc_equal(&e, &mx));
        }
}

/* dequant_of (llama.cpp's dequantize_row_<type>) over native blocks equals the core's decode of the
 * same blocks' planes, bit for bit: the native reader's values are the container's. Random blocks
 * with each f16 super-scale set to a finite value (a NaN scale compares unequal to itself). */
TEST(ggml_native_dequant_equals_the_plane_decode) {
    struct T { uint32_t type; std::vector<size_t> f16_at; };
    const T types[] = {
        { 8,  { offsetof(lq::ggml::block_q8_0, d) } },
        { 13, { offsetof(lq::ggml::block_q5_K, d), offsetof(lq::ggml::block_q5_K, dmin) } },
        { 14, { offsetof(lq::ggml::block_q6_K, d) } },
        { 20, { offsetof(lq::ggml::block_iq4_nl, d) } },
        { 16, { offsetof(lq::ggml::block_iq2_xxs, d) } },
        { 19, { offsetof(lq::ggml::block_iq1_s, d) } },
        { 18, { offsetof(lq::ggml::block_iq3_xxs, d) } },
        { 10, { offsetof(lq::ggml::block_q2_K, d), offsetof(lq::ggml::block_q2_K, dmin) } },
        { 11, { offsetof(lq::ggml::block_q3_K, d) } },
        { 17, { offsetof(lq::ggml::block_iq2_xs, d) } },
        { 22, { offsetof(lq::ggml::block_iq2_s, d) } },
        { 21, { offsetof(lq::ggml::block_iq3_s, d) } },
        { 23, { offsetof(lq::ggml::block_iq4_xs, d) } },
    };
    uint64_t seed = 0xD1B54A32D192ED03ull;
    auto rnd = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; };
    for (const T& ty : types) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(ty.type);
        REQUIRE(k != nullptr);
        const lq::ggml::DequantFn dq = lq::ggml::dequant_of(ty.type);
        REQUIRE(dq != nullptr);
        const RadEncoding e = lq::ggml::encoding_of(k->type);
        const int64_t nb = 5, cols = nb * k->block;
        std::vector<uint8_t> blocks((size_t)(nb * (int64_t)k->block_bytes));
        for (uint8_t& b : blocks) b = (uint8_t)rnd();
        for (int64_t i = 0; i < nb; ++i)
            for (size_t off : ty.f16_at) {
                /* sign, exponent 1..30 (normal), any mantissa; small exponents keep the
                 * products away from overflow */
                const uint16_t h = (uint16_t)((rnd() & 0x8000u) | ((5u + rnd() % 14u) << 10) | (rnd() & 0x3FFu));
                std::memcpy(blocks.data() + i * (int64_t)k->block_bytes + off, &h, 2);
            }
        std::vector<std::vector<uint8_t>> planes((size_t)e.n_planes);
        std::vector<uint8_t*> row((size_t)e.n_planes, nullptr);
        std::vector<void*> all((size_t)e.n_planes, nullptr);
        for (int i = 0; i < e.n_planes; ++i) {
            const RadEncPlane& pl = e.plane[i];
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&pl, 1, cols, &pr, &pc);
            planes[(size_t)i].assign((size_t)(pr * rad_enc_row_bytes(pl.dtype, pc) + 8), 0);
            all[(size_t)i] = planes[(size_t)i].data();
            if (pl.kind != RAD_PLANE_TABLE && !(pl.block[0] == 0 && pl.block[1] == 0))
                row[(size_t)i] = planes[(size_t)i].data();
        }
        k->unpack(blocks.data(), nb, row.data());
        lq::ggml::write_shared(k->type, e, all.data());
        EncodedView v;
        enc_view(e, 1, cols, (const void* const*)all.data(), &v);
        std::vector<float> a((size_t)cols), b((size_t)cols);
        std::string why;
        REQUIRE_EQ(enc_decode_rows(v, 0, 1, a.data(), &why), RAD_OK);
        dq(blocks.data(), b.data(), cols);
        int64_t bad = 0, first = -1;
        for (int64_t j = 0; j < cols; ++j) {
            uint32_t x, y;
            std::memcpy(&x, &a[(size_t)j], 4);
            std::memcpy(&y, &b[(size_t)j], 4);
            if (x != y) { ++bad; if (first < 0) first = j; }
        }
        CHECK_EQ(bad, (int64_t)0);
        if (bad) fprintf(stderr, "  %s: %lld of %lld differ, first at %lld (%.9g vs %.9g)\n", k->name,
                         (long long)bad, (long long)cols, (long long)first, a[(size_t)first], b[(size_t)first]);
    }
}

/* ---------------------------------------------------------------- DeepSeek-V4's release form
 *
 * quant_method fp8 with scale_fmt ue8m0 and expert_dtype fp4: `X.weight` F8_E4M3 beside an
 * `X.scale` F8_E8M0 per 32x32 block, the routed experts `X.weight` I8 [N, K/2] (two e2m1 codes a
 * byte, element 2j low) beside `X.scale` F8_E8M0 [N, K/32], and the Engram tables e4m3 rows with
 * an e8m0 per 32 of a row. Every value is exact in f32: code times 2^(e - 127). */
namespace {

const char* kDsConfig =
    "{\"architectures\":[\"DeepseekV41ForCausalLM\"],\"model_type\":\"deepseek_v41\","
    "\"quantization_config\":{\"quant_method\":\"fp8\",\"activation_scheme\":\"dynamic\","
    "\"weight_block_size\":[32,32],\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp4\"},"
    "\"text_config\":{\"hidden_size\":64,\"num_hidden_layers\":1}}";

/* e8m0 exponents around 127 and both ends that stay finite in f32 (0 is 2^-127, a subnormal). */
T e8m0(const std::string& name, std::vector<int64_t> shape, int seed) {
    T t{ name, "F8_E8M0", shape, {} };
    int64_t n = 1;
    for (int64_t s : shape) n *= s;
    static const uint8_t pick[] = { 127, 120, 131, 0, 254, 111, 126, 128, 1 };
    for (int64_t i = 0; i < n; ++i) t.bytes.push_back(pick[(size_t)((i + seed) % 9)]);
    return t;
}
/* Every e4m3 code but the two NaNs (0x7f, 0xff), in turn. */
T e4m3_codes(const std::string& name, std::vector<int64_t> shape, int seed) {
    T t{ name, "F8_E4M3", shape, {} };
    int64_t n = 1;
    for (int64_t s : shape) n *= s;
    for (int64_t i = 0; i < n; ++i) {
        uint8_t b = (uint8_t)((i * 29 + seed) & 0xff);
        if ((b & 0x7f) == 0x7f) b ^= 1;
        t.bytes.push_back(b);
    }
    return t;
}
T i8_nibbles(const std::string& name, int64_t N, int64_t K, int seed) {
    T t{ name, "I8", { N, K / 2 }, {} };
    for (int64_t i = 0; i < N * K / 2; ++i) t.bytes.push_back((uint8_t)((i * 53 + seed) & 0xff));
    return t;
}
float e4m3_at(const T& t, int64_t i) { return rad_fp8e4m3_to_f32(t.bytes[(size_t)i]); }
float e8m0_at(const T& t, int64_t i) { return std::ldexp(1.0f, (int)t.bytes[(size_t)i] - 127); }

}  /* namespace */

TEST(a_deepseek_v4_release_is_imported_as_fp8_blocks_and_mxfp4_experts) {
    const int64_t N = 64, K = 96, E = 3, KE = 64;
    const T wq = e4m3_codes("l.wq.weight", { N, K }, 3), wqs = e8m0("l.wq.scale", { 2, 3 }, 1);
    const T w1 = i8_nibbles("l.experts.0.w1.weight", E, KE, 1), w1s = e8m0("l.experts.0.w1.scale", { E, 2 }, 2);
    const T w3 = i8_nibbles("l.experts.0.w3.weight", E, KE, 7), w3s = e8m0("l.experts.0.w3.scale", { E, 2 }, 5);
    const T em = e4m3_codes("l.engram.embed.weight", { 5, 64 }, 11), ems = e8m0("l.engram.embed.scale", { 5, 2 }, 4);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { wq, wqs, w1, w1s, w3, w3s, em, ems,
                                               bf16("l.norm.weight", { 4 }, 1.0f) }, kDsConfig));
    CHECK(ck.imports() == Checkpoint::Import::Fp8Mx);
    CHECK(ck.import_refusal().empty());
    CHECK_EQ(ck.fp8_block_rows(), (int64_t)32);
    CHECK_EQ(ck.fp8_block_cols(), (int64_t)32);
    /* the release's quantization_config is provenance: no plugin claims "fp8" for it */
    CHECK(ck.meta().get("quantization_config.quant_method") == nullptr);
    CHECK(ck.meta().get("imported_quantization_config.expert_dtype") != nullptr);
    const SrcTensor* st = ck.find("l.wq.scale");
    REQUIRE(st != nullptr);
    CHECK_EQ(st->rad_dtype, (uint32_t)RAD_E8M0);

    Program prog;
    prog.name_map.push_back(map("wq", RAD_MAP_COPY, { "l.wq.weight" }));
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "l.experts.0.w1.weight", "l.experts.0.w3.weight" }));
    prog.name_map.push_back(map("em", RAD_MAP_COPY, { "l.engram.embed.weight" }));
    prog.name_map.push_back(map("n", RAD_MAP_COPY, { "l.norm.weight" }));
    CkptWeight w;
    std::string why;

    /* block FP8: fp8_e4m3*e8m0[32x32], every element exact */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "wq", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_E8M0);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)32);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)32);
    CHECK(rad_enc_valid(&w.enc));
    std::unordered_set<std::string> hit;
    CHECK(ckpt_reads_any(w, { "l.wq.scale" }, &hit));
    std::vector<float> f((size_t)(N * K));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, N, f.data(), &why), RAD_OK);
    int64_t bad = 0;
    for (int64_t r = 0; r < N; ++r)
        for (int64_t c = 0; c < K; ++c)
            if (f[(size_t)(r * K + c)] != e4m3_at(wq, r * K + c) * e8m0_at(wqs, (r / 32) * 3 + c / 32)) ++bad;
    CHECK_EQ(bad, (int64_t)0);

    /* fp4 experts: gate and up joined, fp4_e2m1*e8m0[1x32], the codes the shipped bytes */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    CHECK_EQ(w.rows, 2 * E);
    CHECK_EQ(w.cols, KE);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_FP4E2M1);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_E8M0);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)32);
    std::vector<uint8_t> cp((size_t)(2 * E * KE / 2)), sp((size_t)(2 * E * KE / 32));
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 2 * E, cp.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 2 * E, sp.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(cp.data(), w1.bytes.data(), w1.bytes.size()), 0);
    CHECK_EQ(std::memcmp(cp.data() + w1.bytes.size(), w3.bytes.data(), w3.bytes.size()), 0);
    CHECK_EQ(std::memcmp(sp.data(), w1s.bytes.data(), w1s.bytes.size()), 0);
    CHECK_EQ(std::memcmp(sp.data() + w1s.bytes.size(), w3s.bytes.data(), w3s.bytes.size()), 0);
    std::vector<float> g((size_t)(2 * E * KE));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 2 * E, g.data(), &why), RAD_OK);
    bad = 0;
    for (int64_t r = 0; r < 2 * E; ++r) {
        const T& c = r < E ? w1 : w3;
        const T& s = r < E ? w1s : w3s;
        const int64_t rr = r % E;
        for (int64_t k = 0; k < KE; ++k) {
            const uint8_t b = c.bytes[(size_t)(rr * KE / 2 + k / 2)];
            const float code = rad_fp4e2m1_to_f32((uint8_t)(k % 2 ? b >> 4 : b & 15));
            if (g[(size_t)(r * KE + k)] != code * e8m0_at(s, rr * 2 + k / 32)) ++bad;
        }
    }
    CHECK_EQ(bad, (int64_t)0);

    /* e4m3 rows with an e8m0 per 32 of each row: fp8_e4m3*e8m0[1x32] */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "em", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)32);
    std::vector<float> h((size_t)(5 * 64));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 5, h.data(), &why), RAD_OK);
    bad = 0;
    for (int64_t i = 0; i < 5 * 64; ++i)
        if (h[(size_t)i] != e4m3_at(em, i) * e8m0_at(ems, (i / 64) * 2 + (i % 64) / 32)) ++bad;
    CHECK_EQ(bad, (int64_t)0);

    REQUIRE_EQ(ckpt_resolve(ck, prog, "n", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
}

/* The release ships its vision patch weight as plain BF16 beside the block-FP8 linears, so a pad of
 * it reads the tensor and zero-fills the tail; a tensor with an imported form is still refused. */
TEST(a_plain_tensor_of_an_imported_checkpoint_pads) {
    const T wq = e4m3_codes("l.wq.weight", { 64, 96 }, 3), wqs = e8m0("l.wq.scale", { 2, 3 }, 1);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { wq, wqs, bf16("v.patch.weight", { 3, 4 }, 1.0f) }, kDsConfig));
    REQUIRE(ck.imports() == Checkpoint::Import::Fp8Mx);
    Program prog;
    prog.name_map.push_back(map("patch", RAD_MAP_PAD, { "v.patch.weight" }, {}, 0));
    prog.name_map.back().src_rows[0] = 5;
    prog.name_map.push_back(map("wq", RAD_MAP_PAD, { "l.wq.weight" }, {}, 0));
    prog.name_map.back().src_rows[0] = 96;

    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "patch", false, &w, &why), RAD_OK);
    CHECK(w.trivial && w.padded);
    CHECK_EQ(w.shape[0], (int64_t)5);
    CHECK_EQ(w.shape[1], (int64_t)4);
    std::vector<float> rows(5 * 4, -1.0f);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 5, rows.data(), &why), RAD_OK);
    for (int64_t i = 0; i < 5 * 4; ++i)
        CHECK_EQ(rows[(size_t)i], i < 3 * 4 ? 1.0f + (float)i : 0.0f);

    expect_resolve_fail(ck, prog, "wq", "plain unscaled", RAD_E_UNSUPPORTED);
}

/* ---------------------------------------------------------------- KRAFTON Raon-1's release form
 *
 * quant_method mxfp8 with weight_block_size [1,32]: the routed experts `X.weight` F8_E4M3 beside
 * `X.weight_scale_inv` U8 [N, K/32] (e8m0 exponent bytes, read as plain U8 they would scale by the
 * integer); every other arm (attention, shared expert, router, norms) ships BF16. No kernel decodes
 * the MX form, so the checkpoint layer keeps the pairs as shipped for rad-convert and the engine
 * refuses the checkpoint for serving (import_refusal, printed at plugin load). */
namespace {

const char* kRaonConfig =
    "{\"architectures\":[\"Raon1MiniForCausalLM\"],\"model_type\":\"raon1_mini\","
    "\"quantization_config\":{\"quant_method\":\"mxfp8\",\"activation_scheme\":\"dynamic\","
    "\"weight_block_size\":[1,32]},"
    "\"hidden_size\":64,\"num_hidden_layers\":1}";

/* The same exponents as e8m0() but stored as raw U8 bytes, as compressed-tensors ships them. */
T u8_exponents(const std::string& name, std::vector<int64_t> shape, int seed) {
    T t{ name, "U8", shape, {} };
    int64_t n = 1;
    for (int64_t s : shape) n *= s;
    static const uint8_t pick[] = { 127, 120, 131, 0, 254, 111, 126, 128, 1 };
    for (int64_t i = 0; i < n; ++i) t.bytes.push_back(pick[(size_t)((i + seed) % 9)]);
    return t;
}

}  /* namespace */

TEST(b_raon_mxfp8_experts_are_imported_with_e8m0_exponent_planes) {
    const int64_t N = 64, K = 96;
    const T gate = e4m3_codes("l.moe.experts.0.gate_proj.weight", { N, K }, 5),
            gs = u8_exponents("l.moe.experts.0.gate_proj.weight_scale_inv", { N, K / 32 }, 2),
            up = e4m3_codes("l.moe.experts.0.up_proj.weight", { N, K }, 13),
            us = u8_exponents("l.moe.experts.0.up_proj.weight_scale_inv", { N, K / 32 }, 7);
    const std::string dir = write_checkpoint({ gate, gs, up, us,
                                               bf16("l.input_layernorm.weight", { 4 }, 1.0f),
                                               bf16("l.mlp.gate_proj.weight", { 8, 8 }, 0.5f) },
                                             kRaonConfig);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::Fp8Mx);
    /* The MX form is read for rad-convert but refused for serving: the refusal names the form and
     * the front door, and the engine prints it at plugin load. */
    CHECK(ck.import_refusal().find("it is MXFP8 (e4m3 codes, an e8m0 exponent per 32 of K)") !=
          std::string::npos);
    CHECK(ck.import_refusal().find("convert it with rad-convert") != std::string::npos);
    CHECK_EQ(ck.fp8_block_rows(), (int64_t)1);
    CHECK_EQ(ck.fp8_block_cols(), (int64_t)32);
    CHECK(ck.meta().get("quantization_config.quant_method") == nullptr);
    CHECK(ck.meta().get("imported_quantization_config.quant_method") != nullptr);
    /* As shipped, not rewritten: the codes stay F8_E4M3 and the exponent planes stay beside them. */
    REQUIRE(ck.find("l.moe.experts.0.gate_proj.weight") != nullptr);
    REQUIRE(ck.find("l.moe.experts.0.gate_proj.weight_scale_inv") != nullptr);
    CHECK(ck.find("l.moe.experts.0.gate_proj.weight")->rad_dtype == RAD_F8E4M3);
    CHECK(ck.find("l.moe.experts.0.gate_proj.weight_scale_inv")->rad_dtype == RAD_U8);

    Program prog;
    prog.name_map.push_back(map("gu", RAD_MAP_CONCAT, { "l.moe.experts.0.gate_proj.weight",
                                                       "l.moe.experts.0.up_proj.weight" }));
    prog.name_map.push_back(map("ln", RAD_MAP_COPY, { "l.input_layernorm.weight" }));
    prog.name_map.push_back(map("mlp", RAD_MAP_COPY, { "l.mlp.gate_proj.weight" }));
    CkptWeight w;
    std::string why;

    /* gate and up joined by rows: fp8_e4m3*e8m0[1x32], codes and exponents the shipped bytes */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "gu", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    CHECK_EQ(w.rows, 2 * N);
    CHECK_EQ(w.cols, K);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_E8M0);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)32);
    CHECK(rad_enc_valid(&w.enc));
    std::unordered_set<std::string> hit;
    CHECK(ckpt_reads_any(w, { "l.moe.experts.0.gate_proj.weight_scale_inv",
                              "l.moe.experts.0.up_proj.weight_scale_inv" }, &hit));
    CHECK_EQ(hit.size(), (size_t)2);
    std::vector<uint8_t> cp((size_t)(2 * N * K)), sp((size_t)(2 * N * K / 32));
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 2 * N, cp.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 2 * N, sp.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(cp.data(), gate.bytes.data(), gate.bytes.size()), 0);
    CHECK_EQ(std::memcmp(cp.data() + gate.bytes.size(), up.bytes.data(), up.bytes.size()), 0);
    CHECK_EQ(std::memcmp(sp.data(), gs.bytes.data(), gs.bytes.size()), 0);
    CHECK_EQ(std::memcmp(sp.data() + gs.bytes.size(), us.bytes.data(), us.bytes.size()), 0);
    /* Every value exact in f32: code times 2^(e - 127), the expansion Raon's own reference states. */
    std::vector<float> f((size_t)(2 * N * K));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 2 * N, f.data(), &why), RAD_OK);
    int64_t bad = 0;
    for (int64_t r = 0; r < 2 * N; ++r) {
        const T& c = r < N ? gate : up;
        const T& s = r < N ? gs : us;
        const int64_t rr = r % N;
        for (int64_t k = 0; k < K; ++k)
            if (f[(size_t)(r * K + k)] !=
                e4m3_at(c, rr * K + k) * e8m0_at(s, rr * (K / 32) + k / 32)) ++bad;
    }
    CHECK_EQ(bad, (int64_t)0);

    /* Arms the release left BF16 read plain beside the imported ones. */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "ln", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
    REQUIRE_EQ(ckpt_resolve(ck, prog, "mlp", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
}

/* The MX form's refusal, word for word: it names the form and the front door, one line, and the
 * engine prints it at startup (engine_bringup's load_plugins) before a kernel is chosen. */
TEST(b_raon_mxfp8_refusal_names_the_form_and_the_front_door) {
    const T gate = e4m3_codes("l.moe.experts.0.gate_proj.weight", { 16, 96 }, 5),
            gs = u8_exponents("l.moe.experts.0.gate_proj.weight_scale_inv", { 16, 3 }, 2);
    const std::string dir = write_checkpoint({ gate, gs }, kRaonConfig);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::Fp8Mx);
    CHECK(ck.import_refusal() ==
          std::string("it is MXFP8 (e4m3 codes, an e8m0 exponent per 32 of K), which no kernel "
                      "serves; convert it with rad-convert, which re-quantises it into a served "
                      "form"));
}

/* mxfp8 stating a 128x128 block is not the MX form: it stays refused by name, never half-read. */
TEST(b_raon_mxfp8_without_the_mx_block_is_refused) {
    const std::string cfg =
        "{\"architectures\":[\"Raon1MiniForCausalLM\"],\"model_type\":\"raon1_mini\","
        "\"quantization_config\":{\"quant_method\":\"mxfp8\",\"weight_block_size\":[128,128]},"
        "\"hidden_size\":64,\"num_hidden_layers\":1}";
    const std::string dir = write_checkpoint({ e4m3_codes("l.e.weight", { 64, 96 }, 1) }, cfg);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::None);
    CHECK(ck.import_refusal().find("mxfp8") != std::string::npos);
}

/* A row range of a block-scaled FP8 tensor (DeepSeek-V4.1's grouped output projection read one
 * group at a time) takes its scale plane's rows with it when it starts and ends on a block; one
 * that cuts a block is refused, since its first rows would take another block's scales. */
TEST(row_pieces_of_block_fp8_take_their_scale_rows) {
    const int64_t N = 96, K = 64;
    const T wo = e4m3_codes("l.wo.weight", { N, K }, 9), wos = e8m0("l.wo.scale", { 3, 2 }, 6);
    const T em = e4m3_codes("l.t.weight", { 6, 64 }, 2), ems = e8m0("l.t.scale", { 6, 2 }, 3);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { wo, wos, em, ems }, kDsConfig));
    Program prog;
    prog.name_map.push_back(ranged("g1", RAD_MAP_ROWS, { "l.wo.weight" }, { 32 }, { 32 }));
    prog.name_map.push_back(ranged("g12", RAD_MAP_ROWS, { "l.wo.weight" }, { 32 }, { 64 }));
    prog.name_map.push_back(ranged("cut", RAD_MAP_ROWS, { "l.wo.weight" }, { 16 }, { 32 }));
    prog.name_map.push_back(ranged("t", RAD_MAP_ROWS, { "l.t.weight" }, { 3 }, { 2 }));
    CkptWeight w;
    std::string why;
    for (const char* name : { "g1", "g12" }) {
        REQUIRE_EQ(ckpt_resolve(ck, prog, name, false, &w, &why), RAD_OK);
        REQUIRE(w.trivial);
        CHECK_EQ(w.enc.plane[1].block[0], (int64_t)32);
        std::vector<float> f((size_t)(w.rows * K));
        REQUIRE_EQ(ckpt_rows_f32(w, 0, w.rows, f.data(), &why), RAD_OK);
        int64_t bad = 0;
        for (int64_t r = 0; r < w.rows; ++r)
            for (int64_t c = 0; c < K; ++c) {
                const int64_t R = 32 + r;
                if (f[(size_t)(r * K + c)] != e4m3_at(wo, R * K + c) * e8m0_at(wos, (R / 32) * 2 + c / 32))
                    ++bad;
            }
        CHECK_EQ(bad, (int64_t)0);
        std::vector<uint8_t> sp((size_t)(w.rows / 32 * 2));
        REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, w.rows / 32, sp.data(), &why), RAD_OK);
        CHECK_EQ(std::memcmp(sp.data(), wos.bytes.data() + 2, sp.size()), 0);
    }
    expect_resolve_fail(ck, prog, "cut", "scale blocks");
    /* a plane of a scale per group of a row cuts anywhere */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "t", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    std::vector<float> f((size_t)(2 * 64));
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 2, f.data(), &why), RAD_OK);
    int64_t bad = 0;
    for (int64_t i = 0; i < 2 * 64; ++i)
        if (f[(size_t)i] != e4m3_at(em, 3 * 64 + i) * e8m0_at(ems, 6 + (i / 64) * 2 + (i % 64) / 32)) ++bad;
    CHECK_EQ(bad, (int64_t)0);
}

/* Another expert dtype or scale format is not read as DeepSeek-V4's: refused by name, and an I8
 * expert whose exponent plane does not fit is refused at the weight. */
TEST(a_deepseek_release_in_another_form_is_refused) {
    {
        const std::string dir = write_checkpoint({ bf16("x", { 2, 2 }, 0) },
            "{\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"quant_method\":\"fp8\","
            "\"weight_block_size\":[32,32],\"scale_fmt\":\"ue8m0\",\"expert_dtype\":\"fp6\"}}");
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK(ck.imports() == Checkpoint::Import::None);
        CHECK(ck.import_refusal().find("DeepSeek-V4 release form") != std::string::npos);
    }
    const T w1 = i8_nibbles("e.w1.weight", 3, 64, 1), bad = e8m0("e.w1.scale", { 3, 4 }, 0);
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { w1, bad }, kDsConfig));
    expect_resolve_fail(ck, map("e", RAD_MAP_COPY, { "e.w1.weight" }), "exponent plane");
}

/* A gain shipped as two factors (DeepSeek-V4.1's Engram q_weight and k_weight) is their product,
 * element by element, in f32: exact for two bf16s, flattened to the one row every model declares
 * it as. Factors of two shapes are refused. */
TEST(a_product_map_multiplies_its_two_factors) {
    T q = bf16("e.q_weight", { 2, 6 }, 0.0f), k = bf16("e.k_weight", { 2, 6 }, 0.0f);
    for (int i = 0; i < 12; ++i) {
        rad_store_f32(q.bytes.data(), RAD_BF16, i, 0.75f + 0.125f * (float)i);
        rad_store_f32(k.bytes.data(), RAD_BF16, i, -1.5f + 0.0625f * (float)(i * i));
    }
    Checkpoint ck;
    REQUIRE_OK(open_ck(ck, { q, k, bf16("odd", { 3, 4 }, 1.0f) }));
    Program prog;
    prog.name_map.push_back(map("g", RAD_MAP_MUL, { "e.q_weight", "e.k_weight" }));
    prog.name_map.push_back(map("bad", RAD_MAP_MUL, { "e.q_weight", "odd" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "g", false, &w, &why), RAD_OK);
    CHECK(!w.trivial);
    CHECK_EQ(w.rows, (int64_t)1);
    CHECK_EQ(w.cols, (int64_t)12);
    std::vector<float> f(12);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 1, f.data(), &why), RAD_OK);
    for (int i = 0; i < 12; ++i)
        CHECK_EQ(f[(size_t)i], rad_load_f32(q.bytes.data(), RAD_BF16, i) *
                               rad_load_f32(k.bytes.data(), RAD_BF16, i));
    expect_resolve_fail(ck, prog, "bad", "not the same shape");
}

TEST(ernie55_mxfp4_fp8_import_and_aligned_row_slicing) {
    /* Valid ERNIE-5.5 config: ernie5_5_moe -> ernie55, quant fp8_e4m3, Import::ErnieMx. */
    const std::string cfg =
        "{\"model_type\":\"ernie5_5_moe\",\"hidden_size\":256,\"num_hidden_layers\":2,"
        "\"quantization_config\":{\"quant_method\":\"fp8\",\"fmt\":\"e4m3\","
        "\"expert_dtype\":\"mxfp4\",\"scale_fmt\":\"ue8m0\",\"weight_block_size\":[128,128]}}";

    /* MXFP4 routed expert packed as I8 [4, 32] (logical [4, 64]) + F8_E8M0 [4, 2] _scale_inv. */
    T mx_w{ "expert.weight", "I8", { 4, 32 }, std::vector<uint8_t>(4 * 32, 0x97u) };
    T mx_s{ "expert.weight_scale_inv", "F8_E8M0", { 4, 2 }, {} };
    for (int i = 0; i < 8; ++i) mx_s.bytes.push_back((uint8_t)(126 + (i % 3)));

    /* Block-FP8 trunk weights with exact-power-of-two F32 _scale_inv (converted to BF16). */
    T oproj = fp8("oproj.weight", { 384, 256 });
    T oproj_s{ "oproj.weight_scale_inv", "F32", { 3, 2 }, std::vector<uint8_t>(3 * 2 * 4) };
    const float oscales[6] = { 0.0078125f, 0.015625f, 0.03125f, 0.0625f, 0.125f, 0.25f };
    for (int i = 0; i < 6; ++i) std::memcpy(oproj_s.bytes.data() + i * 4, &oscales[i], 4);

    /* Non-multiple-of-128 height (376) to verify aligned tail slicing [256, 376). */
    T tail_w = fp8("tail.weight", { 376, 256 });
    T tail_s{ "tail.weight_scale_inv", "F32", { 3, 2 }, oproj_s.bytes };

    /* Lossy F32 _scale_inv must be refused cleanly rather than rounded silently. */
    T bad_w = fp8("bad.weight", { 128, 128 });
    T bad_s{ "bad.weight_scale_inv", "F32", { 1, 1 }, std::vector<uint8_t>(4) };
    const float lossy = 0.123456f;
    std::memcpy(bad_s.bytes.data(), &lossy, 4);

    const std::string dir = write_checkpoint(
        { mx_w, mx_s, oproj, oproj_s, tail_w, tail_s, bad_w, bad_s, bf16("norm.weight", { 4 }, 1.0f) },
        cfg);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("ernie55"));
    CHECK_EQ(ck.meta().quant, std::string("fp8_e4m3"));
    CHECK(ck.imports() == Checkpoint::Import::ErnieMx);
    CHECK_EQ(std::string(ck.meta().get("imported_quantization_config.expert_dtype")),
             std::string("mxfp4"));

    Program prog;
    prog.name_map.push_back(map("e.weight", RAD_MAP_COPY, { "expert.weight" }));
    prog.name_map.push_back(ranged("o.top", RAD_MAP_ROWS, { "oproj.weight" }, { 0 }, { 128 }));
    prog.name_map.push_back(ranged("o.bot", RAD_MAP_ROWS, { "oproj.weight" }, { 128 }, { 256 }));
    prog.name_map.push_back(ranged("o.tail", RAD_MAP_ROWS, { "tail.weight" }, { 256 }, { 120 }));
    prog.name_map.push_back(ranged("o.mid", RAD_MAP_ROWS, { "oproj.weight" }, { 64 }, { 128 }));
    prog.name_map.push_back(ranged("o.short", RAD_MAP_ROWS, { "oproj.weight" }, { 0 }, { 120 }));
    prog.name_map.push_back(map("b.weight", RAD_MAP_COPY, { "bad.weight" }));
    prog.name_map.push_back(map("n.weight", RAD_MAP_COPY, { "norm.weight" }));

    CkptWeight w;
    std::string why;

    /* 1. MXFP4 weight reads directly as fp4_e2m1*e8m0[1x32] byte-for-byte. */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "e.weight", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    CHECK_EQ(w.rows, (int64_t)4);
    CHECK_EQ(w.cols, (int64_t)64);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_FP4E2M1);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_E8M0);
    std::vector<uint8_t> e_codes(4 * 32), e_sc(4 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 4, e_codes.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 4, e_sc.data(), &why), RAD_OK);
    CHECK_EQ(std::memcmp(e_codes.data(), mx_w.bytes.data(), mx_w.bytes.size()), 0);
    CHECK_EQ(std::memcmp(e_sc.data(), mx_s.bytes.data(), mx_s.bytes.size()), 0);
    std::vector<float> e_f32(4 * 64);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 4, e_f32.data(), &why), RAD_OK);
    /* byte 0x97: low nibble 7 -> +6.0, high nibble 9 -> -0.5; row 0 block 0 exponent 126 -> 0.5x */
    CHECK_EQ(e_f32[0], 3.0f);
    CHECK_EQ(e_f32[1], -0.25f);

    /* 2. Aligned RAD_MAP_ROWS on block-FP8 slices both codes and BF16 block scales. */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "o.top", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    CHECK_EQ(w.rows, (int64_t)128);
    CHECK_EQ(w.cols, (int64_t)256);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)128);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)128);
    std::vector<uint8_t> top_sc(1 * 2 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 1, top_sc.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(top_sc.data(), RAD_BF16, 0), oscales[0]);
    CHECK_EQ(rad_load_f32(top_sc.data(), RAD_BF16, 1), oscales[1]);
    std::vector<float> o_f32(128 * 256);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 128, o_f32.data(), &why), RAD_OK);
    CHECK_EQ(o_f32[0], rad_load_f32(oproj.bytes.data(), RAD_F8E4M3, 0) * oscales[0]);
    CHECK_EQ(o_f32[128], rad_load_f32(oproj.bytes.data(), RAD_F8E4M3, 128) * oscales[1]);

    REQUIRE_EQ(ckpt_resolve(ck, prog, "o.bot", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    CHECK_EQ(w.rows, (int64_t)256);
    std::vector<uint8_t> bot_sc(2 * 2 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 2, bot_sc.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(bot_sc.data(), RAD_BF16, 0), oscales[2]);
    CHECK_EQ(rad_load_f32(bot_sc.data(), RAD_BF16, 3), oscales[5]);

    /* 3. Aligned tail slice ending inside a 128-row block at end of tensor succeeds. */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "o.tail", false, &w, &why), RAD_OK);
    REQUIRE(w.trivial);
    CHECK_EQ(w.rows, (int64_t)120);
    std::vector<uint8_t> tail_sc(1 * 2 * 2);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 1, tail_sc.data(), &why), RAD_OK);
    CHECK_EQ(rad_load_f32(tail_sc.data(), RAD_BF16, 0), oscales[4]);

    /* 4. Unaligned RAD_MAP_ROWS on block-FP8, and lossy F32 scales, are refused. */
    expect_resolve_fail(ck, prog, "o.mid", nullptr, RAD_E_SHAPE);
    expect_resolve_fail(ck, prog, "o.short", nullptr, RAD_E_SHAPE);
    expect_resolve_fail(ck, prog, "b.weight", nullptr, RAD_E_FORMAT);

    /* 5. Plain BF16 tensor reads stock under ErnieMx. */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "n.weight", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_BF16);

    /* 6. Mismatched fp8+mxfp4 config does not claim ErnieMx and records why. */
    Checkpoint ck_bad;
    REQUIRE_OK(open_ck(ck_bad, 
        { bf16("x", { 2, 2 }, 0) },
        "{\"model_type\":\"ernie5_5_moe\",\"quantization_config\":{\"quant_method\":\"fp8\","
        "\"fmt\":\"e4m3\",\"expert_dtype\":\"mxfp4\",\"scale_fmt\":\"e8m0\","
        "\"weight_block_size\":[128,128]}}"));
    CHECK(ck_bad.imports() == Checkpoint::Import::None);
    CHECK(!ck_bad.import_refusal().empty());
}

RAD_TEST_MAIN()

/* Inkling 2's per-tensor release: hf_quant_config.json's parameter groups name each stacked expert
 * tensor's form, and take precedence over config.json (which here names ModelOpt's NVFP4, the wrong
 * truth). An NVFP4 expert is its e2m1 codes, its e4m3 scales and its f32 level (amax over the
 * file's one divisor), each as shipped; an MXFP8 expert is its e4m3 codes and its e8m0 exponents. */
namespace {

const char* kPerTensorConfig =
    "{\"model_type\":\"inkling2\",\"quantization_config\":{\"quant_method\":\"modelopt\","
    "\"quant_algo\":\"NVFP4\",\"group_size\":16}}";

const char* kPerTensorGroups =
    "{\"model\":{\"parameter_groups\":["
    "{\"compute_dtype\":\"bfloat16\",\"tensors\":[\"n.weight\"]},"
    "{\"compute_dtype\":\"nvfp4\",\"tensors\":[\"m.experts.w13_weight\"]},"
    "{\"compute_dtype\":\"mxfp8\",\"tensors\":[\"m.experts.w2_weight\"]}]}}";

/* A stack of E NVFP4 experts [E, N, K]: code byte (e, n, j) = (e * 37 + n * 11 + j * 5) & 0xff,
 * scale (e, n, g) the e4m3 value 2^((n + g) % 5 - 2), and the amax per expert over a divisor. */
void add_nvfp4_stack(std::vector<T>* ts, const std::string& base, int64_t E, int64_t N, int64_t K,
                     const std::vector<float>& amax, float denom) {
    T w{ base + "_weight", "U8", { E, N, K / 2 }, {} };
    for (int64_t e = 0; e < E; ++e)
        for (int64_t n = 0; n < N; ++n)
            for (int64_t j = 0; j < K / 2; ++j)
                w.bytes.push_back((uint8_t)((e * 37 + n * 11 + j * 5) & 0xff));
    ts->push_back(w);
    T s{ base + "_weight_scale", "F8_E4M3", { E, N, K / 16 }, {} };
    for (int64_t e = 0; e < E; ++e)
        for (int64_t n = 0; n < N; ++n)
            for (int64_t g = 0; g < K / 16; ++g) {
                uint8_t b;
                rad_store_f32(&b, RAD_F8E4M3, 0, std::ldexp(1.0f, (int)((n + g) % 5) - 2));
                s.bytes.push_back(b);
            }
    ts->push_back(s);
    T a{ base + "_weight_amax", "F32", { E }, std::vector<uint8_t>((size_t)E * 4) };
    std::memcpy(a.bytes.data(), amax.data(), (size_t)E * 4);
    ts->push_back(a);
    T d{ base + "_weight_outer_scale_denominator", "F32", { 1 }, std::vector<uint8_t>(4) };
    std::memcpy(d.bytes.data(), &denom, 4);
    ts->push_back(d);
}

/* A stack of E MXFP8 experts [E, N, K]: e4m3 codes (i % 7 - 3) and ue8m0 exponents (127 + e). */
void add_mxfp8_stack(std::vector<T>* ts, const std::string& base, int64_t E, int64_t N, int64_t K) {
    T w{ base + "_weight", "F8_E4M3", { E, N, K }, {} };
    for (int64_t i = 0; i < E * N * K; ++i) {
        uint8_t b;
        rad_store_f32(&b, RAD_F8E4M3, 0, (float)(i % 7) - 3.0f);
        w.bytes.push_back(b);
    }
    ts->push_back(w);
    T s{ base + "_weight_scale", "U8", { E, N, K / 32 }, {} };
    for (int64_t e = 0; e < E; ++e)
        for (int64_t i = 0; i < N * (K / 32); ++i) s.bytes.push_back((uint8_t)(127 + e));
    ts->push_back(s);
}

/* The per-tensor checkpoint of `ts`: the groups file, and the config that must lose to it. */
std::string per_tensor_dir(const std::vector<T>& ts) {
    const std::string dir = fresh_dir();
    write_shard(dir + "/model.safetensors", ts);
    write_file(dir + "/config.json", kPerTensorConfig);
    write_file(dir + "/hf_quant_config.json", kPerTensorGroups);
    return dir;
}

}  /* namespace */

TEST(an_inkling_nvfp4_expert_is_its_regrouped_codes_scales_and_level) {
    std::vector<T> ts;
    ts.push_back(bf16("n.weight", { 4 }, 1.0f));
    add_nvfp4_stack(&ts, "m.experts.w13", 2, 4, 32, { 3.0f, 6.0f }, 2.0f);
    const std::string dir = per_tensor_dir(ts);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::PerTensor);
    CHECK(ck.import_refusal().empty());
    Program prog;
    prog.name_map.push_back(map("e1", RAD_MAP_COPY, { "m.experts.w13_weight" }, { 1 }));
    prog.name_map.push_back(map("n", RAD_MAP_COPY, { "n.weight" }));
    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "e1", false, &w, &why), RAD_OK);
    CHECK(w.imported);
    CHECK(!w.trivial);
    CHECK_EQ(w.rows, (int64_t)4);
    CHECK_EQ(w.cols, (int64_t)32);
    REQUIRE_EQ(w.enc.n_planes, 3);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_FP4E2M1);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)16);
    CHECK_EQ(w.enc.plane[2].dtype, (uint32_t)RAD_F32);
    CHECK(rad_enc_valid(&w.enc));
    REQUIRE_EQ(w.levels.size(), (size_t)1);

    /* Plane 0 is expert 1's codes and plane 1 its scales, with the rows regrouped from the
     * checkpoint's interleaved gate and up rows: [gate 0, up 0, gate 1, up 1] becomes
     * [gate 0, gate 1, up 0, up 1], the source row order {0, 2, 1, 3}. Plane 2 is its level:
     * amax 6 over the divisor 2, unchanged. */
    const T& cw = ts[1];
    const T& sw = ts[2];
    const size_t eb = 4 * 16, sb = 4 * 2;   /* one expert's codes and scales, in bytes */
    const int perm[4] = { 0, 2, 1, 3 };
    std::vector<uint8_t> cp(eb), sp(sb), lp(4);
    REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 4, cp.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, 4, sp.data(), &why), RAD_OK);
    REQUIRE_EQ(ckpt_plane_rows(w, 2, 0, 1, lp.data(), &why), RAD_OK);
    for (int r = 0; r < 4; ++r) {
        CHECK_EQ(std::memcmp(cp.data() + r * 16, cw.bytes.data() + eb + perm[r] * 16, 16), 0);
        CHECK_EQ(std::memcmp(sp.data() + r * 2, sw.bytes.data() + sb + perm[r] * 2, 2), 0);
    }
    float level;
    std::memcpy(&level, lp.data(), 4);
    CHECK_EQ(level, 3.0f);

    /* logical row 2 of the expert, code by code: e2m1 * e4m3 * level */
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    std::vector<float> f((size_t)32);
    REQUIRE_EQ(ckpt_rows_f32(w, 2, 1, f.data(), &why), RAD_OK);
    int bad = 0;
    for (int64_t k = 0; k < 32; ++k) {
        /* the regrouped row 2 is the source's row 1 (up 0) */
        const uint8_t byte = cw.bytes[(size_t)(eb + 1 * 16 + k / 2)];
        const uint8_t c = (uint8_t)(k % 2 ? byte >> 4 : byte & 15);
        const float code = c & 8 ? -kMag[c & 7] : kMag[c & 7];
        const float sc = rad_fp8e4m3_to_f32(sw.bytes[(size_t)(sb + 1 * 2 + k / 16)]);
        if (f[(size_t)k] != code * sc * level) ++bad;
    }
    CHECK_EQ(bad, 0);

    REQUIRE_EQ(ckpt_resolve(ck, prog, "n", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
}

TEST(an_inkling_mxfp8_expert_is_its_e4m3_codes_and_e8m0_exponents) {
    std::vector<T> ts;
    add_mxfp8_stack(&ts, "m.experts.w2", 2, 4, 32);
    const std::string dir = per_tensor_dir(ts);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK(ck.imports() == Checkpoint::Import::PerTensor);
    CkptWeight w;
    std::string why;
    REQUIRE_OK(resolve_one(ck, map("e1", RAD_MAP_COPY, { "m.experts.w2_weight" }, { 1 }), &w, &why));
    CHECK(w.imported);
    CHECK_EQ(w.rows, (int64_t)4);
    CHECK_EQ(w.cols, (int64_t)32);
    REQUIRE_EQ(w.enc.n_planes, 2);
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_E8M0);
    CHECK_EQ(w.enc.plane[1].block[1], (int64_t)32);
    CHECK(w.levels.empty() || w.levels[0] == nullptr);
    /* expert 1's exponent is 128: every value times 2 */
    std::vector<float> f((size_t)4 * 32);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 4, f.data(), &why), RAD_OK);
    int bad = 0;
    const size_t eb = 4 * 32;
    for (int64_t i = 0; i < 4 * 32; ++i)
        if (f[(size_t)i] != 2.0f * rad_fp8e4m3_to_f32(ts[0].bytes[eb + (size_t)i])) ++bad;
    CHECK_EQ(bad, 0);
}

/* A bf16 stack of two experts, [E, 4, 3], whose element (e, r, c) is e * 100 + r * 10 + c. The
 * checkpoint interleaves gate and up (row 2i gate, 2i+1 up); the importer must read
 * [gate 0, gate 1, up 0, up 1] for every expert, so the source rows are {0, 2, 1, 3}. */
TEST(an_inkling_bf16_expert_stack_is_regrouped_gate_then_up) {
    T w{ "m.experts.w13_weight", "BF16", { 2, 4, 3 }, {} };
    for (int64_t e = 0; e < 2; ++e)
        for (int64_t r = 0; r < 4; ++r)
            for (int64_t c = 0; c < 3; ++c) {
                uint16_t b = 0;
                rad_store_f32(&b, RAD_BF16, 0, (float)(e * 100 + r * 10 + c));
                w.bytes.push_back((uint8_t)(b & 0xff));
                w.bytes.push_back((uint8_t)(b >> 8));
            }
    std::vector<T> ts{ w };
    const std::string dir = fresh_dir();
    write_shard(dir + "/model.safetensors", ts);
    write_file(dir + "/config.json", "{\"model_type\":\"inkling2\",\"hidden_size\":3}");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    const SrcTensor* t = ck.find("m.experts.w13_weight");
    REQUIRE(t != nullptr);
    const int perm[4] = { 0, 2, 1, 3 };
    int bad = 0;
    for (int64_t e = 0; e < 2; ++e)
        for (int64_t r = 0; r < 4; ++r)
            for (int64_t c = 0; c < 3; ++c) {
                const float want = (float)(e * 100 + perm[r] * 10 + c);
                const float got = rad_load_f32(t->data, RAD_BF16, (e * 4 + r) * 3 + c);
                if (got != want) ++bad;
            }
    CHECK_EQ(bad, 0);
}

/* An MXFP8 stack's e4m3 codes regroup row by row like the bf16 stack's, and the ue8m0 exponents
 * (one row of the scale plane per code row) move with them. */
TEST(an_inkling_mxfp8_w13_stack_is_regrouped_with_its_exponents) {
    std::vector<T> ts;
    add_mxfp8_stack(&ts, "m.experts.w13", 2, 4, 32);
    const std::string dir = fresh_dir();
    write_shard(dir + "/model.safetensors", ts);
    write_file(dir + "/config.json", "{\"model_type\":\"inkling2\",\"hidden_size\":32}");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    const T& src = ts[0];
    const SrcTensor* codes = ck.find("m.experts.w13_weight");
    const SrcTensor* exps = ck.find("m.experts.w13_weight_scale");
    REQUIRE(codes != nullptr && exps != nullptr);
    const int perm[4] = { 0, 2, 1, 3 };
    int bad = 0;
    for (int64_t e = 0; e < 2; ++e)
        for (int64_t r = 0; r < 4; ++r) {
            const uint8_t* got = static_cast<const uint8_t*>(codes->data) + (e * 4 + r) * 32;
            if (std::memcmp(got, src.bytes.data() + (e * 4 + perm[r]) * 32, 32) != 0) ++bad;
            const uint8_t* g = static_cast<const uint8_t*>(exps->data) + (e * 4 + r) * 1;
            if (*g != (uint8_t)(127 + e)) ++bad;
        }
    CHECK_EQ(bad, 0);
}

TEST(an_inkling_expert_that_cannot_be_read_is_refused_by_name) {
    /* a missing companion: no amax beside the codes */
    {
        std::vector<T> ts;
        add_nvfp4_stack(&ts, "m.experts.w13", 2, 4, 32, { 3.0f, 6.0f }, 2.0f);
        ts.erase(ts.begin() + 2);   /* the _amax */
        const std::string dir = per_tensor_dir(ts);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        expect_resolve_fail(ck, map("e1", RAD_MAP_COPY, { "m.experts.w13_weight" }, { 1 }), "_amax");
    }
    /* a scale shape that does not divide: K = 24 is not whole 16-wide groups */
    {
        std::vector<T> ts;
        add_nvfp4_stack(&ts, "m.experts.w13", 2, 4, 32, { 3.0f, 6.0f }, 2.0f);
        ts[0].shape = { 2, 4, 12 };
        ts[0].bytes.resize(2 * 4 * 12);
        ts[1].shape = { 2, 4, 1 };
        ts[1].bytes.resize(2 * 4);
        const std::string dir = per_tensor_dir(ts);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        Program prog;
        prog.name_map.push_back(map("e1", RAD_MAP_COPY, { "m.experts.w13_weight" }, { 1 }));
        CkptWeight w;
        std::string why;
        CHECK(ckpt_resolve(ck, prog, "e1", false, &w, &why) != RAD_OK);
        CHECK(why.find("divide") != std::string::npos || why.find("scale") != std::string::npos);
    }
    /* a NaN scale in expert 1: refused at that expert, not read */
    {
        std::vector<T> ts;
        add_nvfp4_stack(&ts, "m.experts.w13", 2, 4, 32, { 3.0f, 6.0f }, 2.0f);
        ts[1].bytes[(size_t)(8 + 3 * 2 + 1)] = 0x7f;   /* expert 1, row 3, group 1 */
        const std::string dir = per_tensor_dir(ts);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        Program prog;
        prog.name_map.push_back(map("e1", RAD_MAP_COPY, { "m.experts.w13_weight" }, { 1 }));
        CkptWeight w;
        std::string why;
        CHECK(ckpt_resolve(ck, prog, "e1", false, &w, &why) != RAD_OK);
        CHECK(why.find("NaN") != std::string::npos);
        /* expert 0 holds no NaN and reads */
        prog.name_map.push_back(map("e0", RAD_MAP_COPY, { "m.experts.w13_weight" }, { 0 }));
        CHECK_OK(ckpt_resolve(ck, prog, "e0", false, &w, &why));
    }
    /* a zero divisor, the file's one multiplier */
    {
        std::vector<T> ts;
        add_nvfp4_stack(&ts, "m.experts.w13", 2, 4, 32, { 3.0f, 6.0f }, 0.0f);
        const std::string dir = per_tensor_dir(ts);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        expect_resolve_fail(ck, map("e1", RAD_MAP_COPY, { "m.experts.w13_weight" }, { 1 }), "divisor");
    }
    /* the stack named without its expert index */
    {
        std::vector<T> ts;
        add_mxfp8_stack(&ts, "m.experts.w2", 2, 4, 32);
        const std::string dir = per_tensor_dir(ts);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        expect_resolve_fail(ck, map("all", RAD_MAP_COPY, { "m.experts.w2_weight" }), "one expert");
    }
}

TEST(checkpoint_json_rejects_excessive_depth_and_non_object_roots) {
    std::string deep;
    for (int i = 0; i < 260; ++i) deep += "{\"a\":";
    deep += "1";
    for (int i = 0; i < 260; ++i) deep += "}";

    {
        const std::string dir = write_checkpoint({ bf16("w.weight", { 2, 2 }, 1.0f) }, deep);
        Checkpoint ck;
        CHECK_EQ(ck.open(dir), RAD_E_FORMAT);
        MetaOwn meta;
        CHECK_EQ(meta_merge_config_json(dir, "draft", &meta), RAD_E_FORMAT);
    }
    {
        const std::string dir = write_checkpoint({ bf16("w.weight", { 2, 2 }, 1.0f) }, "[1, 2]");
        Checkpoint ck;
        CHECK_EQ(ck.open(dir), RAD_E_FORMAT);
        MetaOwn meta;
        CHECK_EQ(meta_merge_config_json(dir, "draft", &meta), RAD_E_FORMAT);
    }
    /* Optional generation_config.json with excessive depth warns and continues cleanly. */
    {
        const std::string dir = write_checkpoint({ bf16("w.weight", { 2, 2 }, 1.0f) }, kConfig);
        write_file(dir + "/generation_config.json", deep);
        Checkpoint ck;
        CHECK_EQ(ck.open(dir), RAD_OK);
    }
}

TEST(add_lora_is_order_independent_and_supports_comfyui_suffixes) {
    auto f32_tensor = [](const std::string& name, std::vector<int64_t> shape,
                         const std::vector<float>& vals) {
        T t{ name, "F32", std::move(shape), {} };
        t.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        return t;
    };
    auto bf16_vals = [](const std::string& name, std::vector<int64_t> shape,
                        const std::vector<float>& vals) {
        T t{ name, "BF16", std::move(shape), {} };
        t.bytes.resize(vals.size() * 2);
        for (size_t i = 0; i < vals.size(); ++i)
            rad_store_f32(t.bytes.data(), RAD_BF16, (int64_t)i, vals[i]);
        return t;
    };

    /* Case 1: .alpha appears BEFORE .lora_A.weight, plus an orphan .alpha that must be ignored.
     * A = I_2, B = 2*I_2, alpha = 4.0, rank = 2 => delta = (4/2) * (2*I_2 * I_2) = 4*I_2. */
    {
        const std::string dir = write_checkpoint(
            { bf16_vals("blk.0.attn_q.weight", { 2, 2 }, { 0.0f, 0.0f, 0.0f, 0.0f }) }, kConfig);
        const std::string lora_path = fresh_dir() + "/adapter.safetensors";
        write_shard(lora_path, {
            f32_tensor("unused.alpha", { 1 }, { 99.0f }),
            f32_tensor("blk.0.attn_q.alpha", { 1 }, { 4.0f }),
            bf16_vals("blk.0.attn_q.lora_B.weight", { 2, 2 }, { 2.0f, 0.0f, 0.0f, 2.0f }),
            bf16_vals("blk.0.attn_q.lora_A.weight", { 2, 2 }, { 1.0f, 0.0f, 0.0f, 1.0f }),
        });
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        std::vector<std::string> merged;
        REQUIRE_EQ(ck.add_lora(lora_path, 1.0, &merged), RAD_OK);
        CHECK_EQ(merged.size(), 1u);
        CHECK_EQ(ck.owned_bytes(), (size_t)0);
        Program prog;
        prog.name_map.push_back(map("q", RAD_MAP_COPY, { "blk.0.attn_q.weight" }));
        CkptWeight cw;
        std::string why;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "q", false, &cw, &why), RAD_OK);
        std::vector<float> rows(4);
        REQUIRE_EQ(ckpt_rows_f32(cw, 0, 2, rows.data(), &why), RAD_OK);
        CHECK_NEAR(rows[0], 4.0f, 1e-3f);
        CHECK_NEAR(rows[1], 0.0f, 1e-3f);
        CHECK_NEAR(rows[2], 0.0f, 1e-3f);
        CHECK_NEAR(rows[3], 4.0f, 1e-3f);
    }

    /* Case 2: ComfyUI suffixes (.lora_down.weight / .lora_up.weight) with .alpha first. */
    {
        const std::string dir = write_checkpoint(
            { bf16_vals("blk.0.attn_q.weight", { 2, 2 }, { 1.0f, 0.0f, 0.0f, 1.0f }) }, kConfig);
        const std::string lora_path = fresh_dir() + "/comfy.safetensors";
        write_shard(lora_path, {
            f32_tensor("blk.0.attn_q.alpha", { 1 }, { 6.0f }),
            bf16_vals("blk.0.attn_q.lora_down.weight", { 2, 2 }, { 1.0f, 0.0f, 0.0f, 1.0f }),
            bf16_vals("blk.0.attn_q.lora_up.weight", { 2, 2 }, { 1.0f, 0.0f, 0.0f, 1.0f }),
        });
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        std::vector<std::string> merged;
        REQUIRE_EQ(ck.add_lora(lora_path, 1.0, &merged), RAD_OK);
        CHECK_EQ(merged.size(), 1u);
        CHECK_EQ(ck.owned_bytes(), (size_t)0);
        Program prog;
        prog.name_map.push_back(map("q", RAD_MAP_COPY, { "blk.0.attn_q.weight" }));
        CkptWeight cw;
        std::string why;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "q", false, &cw, &why), RAD_OK);
        std::vector<float> rows(4);
        REQUIRE_EQ(ckpt_rows_f32(cw, 0, 2, rows.data(), &why), RAD_OK);
        /* Base 1.0 + (6/2) * 1.0 = 4.0 on diagonal. */
        CHECK_NEAR(rows[0], 4.0f, 1e-3f);
        CHECK_NEAR(rows[3], 4.0f, 1e-3f);
    }
}

TEST(index_weight_map_matches_subdirectory_shard_paths) {
    const std::string dir = fresh_dir();
    std::filesystem::create_directory(dir + "/sub1");
    std::filesystem::create_directory(dir + "/sub2");
    const T base_x = bf16("x.weight", { 2, 2 }, 1.0f);
    const T base_y = bf16("y.weight", { 2, 2 }, 2.0f);
    const T sub2_x = bf16("x.weight", { 2, 2 }, 5.0f);
    write_shard(dir + "/sub1/shard.safetensors", { base_x, base_y });
    write_shard(dir + "/sub2/shard.safetensors", { sub2_x });
    write_file(dir + "/config.json", kConfig);
    write_file(dir + "/model.safetensors.index.json",
               R"({"weight_map":{"x.weight":"sub2/shard.safetensors","y.weight":"sub1/shard.safetensors"}})");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    const SrcTensor* x = ck.find("x.weight");
    const SrcTensor* y = ck.find("y.weight");
    REQUIRE(x && y);
    CHECK_EQ(std::memcmp(x->data, sub2_x.bytes.data(), sub2_x.bytes.size()), 0);
    CHECK_EQ(std::memcmp(y->data, base_y.bytes.data(), base_y.bytes.size()), 0);
}

TEST(rad_map_pad_zero_pads_1d_and_2d_slices_and_checks_errors) {
    auto f16 = [](const std::string& name, std::vector<int64_t> shape, float tag) {
        T t{ name, "F16", shape, {} };
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        t.bytes.resize((size_t)n * 2);
        for (int64_t i = 0; i < n; ++i) rad_store_f32(t.bytes.data(), RAD_F16, i, tag + (float)(i % 32));
        return t;
    };
    auto pad_map = [](const char* declared, const char* src, int dim, int64_t target) {
        RadNameMap m = map(declared, RAD_MAP_PAD, { src }, {}, dim);
        m.src_rows[0] = target;
        return m;
    };

    const std::string dir = write_checkpoint(
        { bf16("v1_bf16", { 5 }, 1.0f),
          f32("v1_f32", { 5 }, { 1.5f, -2.0f, 3.25f, 4.5f, -5.75f }),
          bf16("m2_bf16", { 3, 4 }, 10.0f),
          f16("m2_f16", { 3, 4 }, 2.0f),
          bf16("m2_cols", { 3, 5 }, 20.0f),
          f32("m2_cols_f32", { 3, 5 },
              { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }),
          fp8("q_fp8", { 3, 5 }),
          cache_scale_f32("q_fp8_scale", 0.5f) },
        kConfig);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);

    Program prog;
    prog.name_map.push_back(pad_map("p1_bf16", "v1_bf16", 0, 8));
    prog.name_map.push_back(pad_map("p1_f32", "v1_f32", 0, 8));
    prog.name_map.push_back(pad_map("p2_d0_bf16", "m2_bf16", 0, 5));
    prog.name_map.push_back(pad_map("p2_d0_f16", "m2_f16", 0, 5));
    prog.name_map.push_back(pad_map("p2_d1_bf16", "m2_cols", 1, 8));
    prog.name_map.push_back(pad_map("p2_d1_f32", "m2_cols_f32", 1, 8));
    prog.name_map.push_back(pad_map("noop", "m2_bf16", 0, 3));
    prog.name_map.push_back(pad_map("bad_dim", "v1_bf16", 1, 8));
    prog.name_map.push_back(pad_map("bad_shrink", "m2_cols", 1, 4));
    prog.name_map.push_back(pad_map("missing", "no_such", 0, 8));
    prog.name_map.push_back(pad_map("bad_fp8", "q_fp8", 1, 8));

    CkptWeight w;
    std::string why;

    /* 1D dim 0 (BF16 [5] -> [8]) */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p1_bf16", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    CHECK(w.padded);
    CHECK_EQ(w.rank, (uint32_t)1);
    CHECK_EQ(w.shape[0], (int64_t)8);
    CHECK_EQ(w.rows, (int64_t)1);
    CHECK_EQ(w.cols, (int64_t)8);
    {
        std::vector<float> f(8);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 1, f.data(), &why), RAD_OK);
        for (int i = 0; i < 5; ++i) CHECK_EQ(f[(size_t)i], 1.0f + (float)i);
        for (int i = 5; i < 8; ++i) CHECK_EQ(f[(size_t)i], 0.0f);
        std::vector<uint16_t> pl(8, 0x1234);
        REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 1, pl.data(), &why), RAD_OK);
        for (int i = 0; i < 5; ++i) CHECK_EQ(rad_bf16_to_f32(pl[(size_t)i]), 1.0f + (float)i);
        for (int i = 5; i < 8; ++i) CHECK_EQ(pl[(size_t)i], (uint16_t)0);
    }

    /* 1D dim 0 (F32 [5] -> [8]) */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p1_f32", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    CHECK(w.padded);
    {
        std::vector<float> pl(8, -99.0f);
        REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 1, pl.data(), &why), RAD_OK);
        const float exp[8] = { 1.5f, -2.0f, 3.25f, 4.5f, -5.75f, 0.0f, 0.0f, 0.0f };
        for (int i = 0; i < 8; ++i) CHECK_EQ(pl[(size_t)i], exp[i]);
    }

    /* 2D dim 0 (BF16 & F16 [3, 4] -> [5, 4], full and partial r0=2, nr=3) */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p2_d0_bf16", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    CHECK_EQ(w.shape[0], (int64_t)5);
    CHECK_EQ(w.shape[1], (int64_t)4);
    {
        std::vector<float> f(3 * 4);
        REQUIRE_EQ(ckpt_rows_f32(w, 2, 3, f.data(), &why), RAD_OK);
        for (int c = 0; c < 4; ++c) CHECK_EQ(f[(size_t)c], 10.0f + (float)(2 * 4 + c));
        for (int c = 4; c < 12; ++c) CHECK_EQ(f[(size_t)c], 0.0f);
        std::vector<uint16_t> pl(5 * 4, 0x1234);
        REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 5, pl.data(), &why), RAD_OK);
        for (int i = 0; i < 12; ++i) CHECK_EQ(rad_bf16_to_f32(pl[(size_t)i]), 10.0f + (float)i);
        for (int i = 12; i < 20; ++i) CHECK_EQ(pl[(size_t)i], (uint16_t)0);
    }
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p2_d0_f16", false, &w, &why), RAD_OK);
    {
        std::vector<float> f(5 * 4);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 5, f.data(), &why), RAD_OK);
        for (int i = 0; i < 12; ++i) CHECK_EQ(f[(size_t)i], 2.0f + (float)i);
        for (int i = 12; i < 20; ++i) CHECK_EQ(f[(size_t)i], 0.0f);
    }

    /* 2D dim 1 (BF16 & F32 [3, 5] -> [3, 8], full and partial r0=1, nr=2) */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p2_d1_bf16", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    CHECK_EQ(w.shape[0], (int64_t)3);
    CHECK_EQ(w.shape[1], (int64_t)8);
    {
        std::vector<float> f(2 * 8);
        REQUIRE_EQ(ckpt_rows_f32(w, 1, 2, f.data(), &why), RAD_OK);
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 5; ++c)
                CHECK_EQ(f[(size_t)(r * 8 + c)], 20.0f + (float)((r + 1) * 5 + c));
            for (int c = 5; c < 8; ++c) CHECK_EQ(f[(size_t)(r * 8 + c)], 0.0f);
        }
        std::vector<uint16_t> pl(3 * 8, 0x1234);
        REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 3, pl.data(), &why), RAD_OK);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 5; ++c)
                CHECK_EQ(rad_bf16_to_f32(pl[(size_t)(r * 8 + c)]), 20.0f + (float)(r * 5 + c));
            for (int c = 5; c < 8; ++c) CHECK_EQ(pl[(size_t)(r * 8 + c)], (uint16_t)0);
        }
    }
    REQUIRE_EQ(ckpt_resolve(ck, prog, "p2_d1_f32", false, &w, &why), RAD_OK);
    {
        std::vector<float> pl(2 * 8, -1.0f);
        REQUIRE_EQ(ckpt_plane_rows(w, 0, 1, 2, pl.data(), &why), RAD_OK);
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 5; ++c)
                CHECK_EQ(pl[(size_t)(r * 8 + c)], (float)((r + 1) * 5 + c + 1));
            for (int c = 5; c < 8; ++c) CHECK_EQ(pl[(size_t)(r * 8 + c)], 0.0f);
        }
    }

    /* No-op pad ([3, 4] -> [3, 4]) */
    REQUIRE_EQ(ckpt_resolve(ck, prog, "noop", false, &w, &why), RAD_OK);
    CHECK(w.trivial);
    {
        std::vector<float> f(3 * 4);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 3, f.data(), &why), RAD_OK);
        for (int i = 0; i < 12; ++i) CHECK_EQ(f[(size_t)i], 10.0f + (float)i);
    }

    /* Error cases */
    CHECK_EQ(ckpt_resolve(ck, prog, "bad_dim", false, &w, &why), (int)RAD_E_SHAPE);
    CHECK_EQ(ckpt_resolve(ck, prog, "bad_shrink", false, &w, &why), (int)RAD_E_SHAPE);
    CHECK_EQ(ckpt_resolve(ck, prog, "missing", false, &w, &why), (int)RAD_E_NOTFOUND);
    CHECK_EQ(ckpt_resolve(ck, prog, "missing", true, &w, &why), (int)RAD_E_NOTFOUND);
    CHECK_EQ(ckpt_resolve(ck, prog, "bad_fp8", false, &w, &why), (int)RAD_E_UNSUPPORTED);
}

TEST(add_lora_supports_lora_up_and_alpha_before_down) {
    auto bf16_vals = [](const std::string& name, std::vector<int64_t> shape,
                        const std::vector<float>& vals) {
        T t{ name, "BF16", std::move(shape), {} };
        t.bytes.resize(vals.size() * 2);
        for (size_t i = 0; i < vals.size(); ++i)
            rad_store_f32(t.bytes.data(), RAD_BF16, (int64_t)i, vals[i]);
        return t;
    };
    auto bf16_scalar = [](const std::string& name, float v) {
        T t{ name, "BF16", {}, std::vector<uint8_t>(2, 0) };
        rad_store_f32(t.bytes.data(), RAD_BF16, 0, v);
        return t;
    };
    auto bf16_round = [](float v) {
        uint8_t b[2];
        rad_store_f32(b, RAD_BF16, 0, v);
        return rad_load_f32(b, RAD_BF16, 0);
    };

    /* Base checkpoint with two [4, 6] BF16 matrices. */
    std::vector<float> w0_vals(24), w1_vals(24);
    for (int i = 0; i < 24; ++i) {
        w0_vals[(size_t)i] = 1.0f + 0.125f * (float)(i % 7);
        w1_vals[(size_t)i] = -2.0f + 0.25f * (float)(i % 5);
    }
    const std::string dir = write_checkpoint(
        { bf16_vals("blk.0.proj.weight", { 4, 6 }, w0_vals),
          bf16_vals("blk.1.proj.weight", { 4, 6 }, w1_vals) },
        kConfig);

    /* LoRA file:
     * - blk.0.proj: .alpha (32.0) BEFORE .lora_down [4, 6] and .lora_up [4, 4] (strength=0.5 -> 4.0)
     * - blk.1.proj: .lora_up [4, 2] BEFORE .lora_down [2, 6] (no alpha -> scale=0.5) */
    std::vector<float> a0(4 * 6), b0(4 * 4), a1(2 * 6), b1(4 * 2);
    for (int i = 0; i < 24; ++i) a0[(size_t)i] = 0.25f * (float)((i % 3) + 1);
    for (int i = 0; i < 16; ++i) b0[(size_t)i] = 0.125f * (float)((i % 4) - 1);
    for (int i = 0; i < 12; ++i) a1[(size_t)i] = 0.5f * (float)((i % 2) + 1);
    for (int i = 0; i < 8; ++i) b1[(size_t)i] = -0.25f * (float)((i % 3) + 1);

    const std::string ldir = fresh_dir();
    const std::string lora_path = ldir + "/up_down.safetensors";
    write_shard(lora_path, {
        bf16_scalar("blk.0.proj.alpha", 32.0f),
        bf16_vals("blk.0.proj.lora_down.weight", { 4, 6 }, a0),
        bf16_vals("blk.0.proj.lora_up.weight", { 4, 4 }, b0),
        bf16_vals("blk.1.proj.lora_up.weight", { 4, 2 }, b1),
        bf16_vals("blk.1.proj.lora_down.weight", { 2, 6 }, a1),
    });

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    std::vector<std::string> merged;
    REQUIRE_EQ(ck.add_lora(lora_path, 0.5, &merged), RAD_OK);
    CHECK_EQ(merged.size(), (size_t)2);
    CHECK_EQ(ck.owned_bytes(), (size_t)0);

    Program prog;
    prog.name_map.push_back(map("p0", RAD_MAP_COPY, { "blk.0.proj.weight" }));
    prog.name_map.push_back(map("p1", RAD_MAP_COPY, { "blk.1.proj.weight" }));

    auto check_target = [&](const char* decl, const std::vector<float>& wv,
                            const std::vector<float>& bv, const std::vector<float>& av,
                            int64_t r, float scale, std::vector<float>* out_full) {
        CkptWeight w;
        std::string why;
        REQUIRE_EQ(ckpt_resolve(ck, prog, decl, false, &w, &why), RAD_OK);
        std::vector<float> rows(24);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 4, rows.data(), &why), RAD_OK);
        std::vector<uint16_t> pl(24);
        REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, 4, pl.data(), &why), RAD_OK);
        for (int n = 0; n < 4; ++n) {
            for (int k = 0; k < 6; ++k) {
                float delta = 0.0f;
                for (int j = 0; j < r; ++j)
                    delta += scale * bf16_round(bv[(size_t)(n * r + j)]) *
                             bf16_round(av[(size_t)(j * 6 + k)]);
                const float exp_v = bf16_round(bf16_round(wv[(size_t)(n * 6 + k)]) + delta);
                CHECK_EQ(rows[(size_t)(n * 6 + k)], exp_v);
                CHECK_EQ(rad_bf16_to_f32(pl[(size_t)(n * 6 + k)]), exp_v);
            }
        }
        if (out_full) *out_full = std::move(rows);
    };
    std::vector<float> full;
    check_target("p0", w0_vals, b0, a0, 4, 4.0f, &full);
    check_target("p1", w1_vals, b1, a1, 2, 0.5f, nullptr);

    /* Checkpoint::rows and Checkpoint::slice propagate loras with updated b_row_off. */
    {
        const SrcTensor* W0 = ck.find("blk.0.proj.weight");
        REQUIRE(W0 != nullptr);
        const SrcTensor* R12 = ck.rows(*W0, 1, 2, "r12");
        const SrcTensor* S2 = ck.slice(*W0, 2, "s2");
        REQUIRE(R12 != nullptr && S2 != nullptr);
        CHECK_EQ(R12->loras.size(), (size_t)1);
        CHECK_EQ(R12->loras[0].b_row_off, (int64_t)1);
        CHECK_EQ(S2->loras.size(), (size_t)1);
        CHECK_EQ(S2->loras[0].b_row_off, (int64_t)2);

        std::string why;
        CkptWeight w_rows;
        w_rows.name = "r12"; w_rows.rank = 2; w_rows.shape[0] = 2; w_rows.shape[1] = 6;
        w_rows.rows = 2; w_rows.cols = 6; w_rows.pieces = { R12 }; w_rows.scales = { nullptr };
        w_rows.enc = rad_enc_plain(RAD_BF16); w_rows.trivial = true;
        std::vector<float> rf(12);
        std::vector<uint16_t> rp(12);
        REQUIRE_EQ(ckpt_rows_f32(w_rows, 0, 2, rf.data(), &why), RAD_OK);
        REQUIRE_EQ(ckpt_plane_rows(w_rows, 0, 0, 2, rp.data(), &why), RAD_OK);
        for (int i = 0; i < 12; ++i) {
            CHECK_EQ(rf[(size_t)i], full[(size_t)(6 + i)]);
            CHECK_EQ(rad_bf16_to_f32(rp[(size_t)i]), full[(size_t)(6 + i)]);
        }

        CkptWeight w_slice;
        w_slice.name = "s2"; w_slice.rank = 1; w_slice.shape[0] = 6;
        w_slice.rows = 1; w_slice.cols = 6; w_slice.pieces = { S2 }; w_slice.scales = { nullptr };
        w_slice.enc = rad_enc_plain(RAD_BF16); w_slice.trivial = true;
        std::vector<float> sf(6);
        REQUIRE_EQ(ckpt_rows_f32(w_slice, 0, 1, sf.data(), &why), RAD_OK);
        for (int i = 0; i < 6; ++i) CHECK_EQ(sf[(size_t)i], full[(size_t)(12 + i)]);
    }

    /* Error cases leave Checkpoint clean: A without B, B without A, .dora.scalar. */
    {
        const std::string bad_a = ldir + "/only_down.safetensors";
        write_shard(bad_a, { bf16_vals("blk.0.proj.lora_down.weight", { 2, 6 }, a1) });
        CHECK_EQ(ck.add_lora(bad_a, 1.0, nullptr), (int)RAD_E_FORMAT);

        const std::string bad_b = ldir + "/only_up.safetensors";
        write_shard(bad_b, { bf16_vals("blk.0.proj.lora_up.weight", { 4, 2 }, b1) });
        CHECK_EQ(ck.add_lora(bad_b, 1.0, nullptr), (int)RAD_E_FORMAT);

        const std::string bad_dora = ldir + "/dora.safetensors";
        write_shard(bad_dora, {
            bf16_vals("blk.0.proj.lora_down.weight", { 2, 6 }, a1),
            bf16_vals("blk.0.proj.lora_up.weight", { 4, 2 }, b1),
            bf16_scalar("blk.0.proj.dora.scalar", 1.0f),
        });
        CHECK_EQ(ck.add_lora(bad_dora, 1.0, nullptr), (int)RAD_E_UNSUPPORTED);
    }
}

/* A PEFT adapter's adapter_config.json states its scale, and the merge applies it as the runtime
 * loader does (lora::read_adapter_scaling): lora_alpha / r, lora_alpha / sqrt(r) with use_rslora,
 * per module by rank_pattern / alpha_pattern, --lora-strength a multiplier on top. A `.alpha`
 * or __metadata__ alpha that agrees with the config is accepted; one that disagrees, a module whose
 * rank is not the config's, a scale no f32 holds and a config that cannot be read are refused. A
 * config without lora_alpha leaves the scale to the tensors (here 1). */
TEST(add_lora_scales_by_adapter_config_lora_alpha) {
    auto vals = [](const std::string& name, std::vector<int64_t> shape, const char* dt,
                   const std::vector<float>& v) {
        const uint32_t d = std::string(dt) == "F32" ? RAD_F32 : RAD_BF16;
        T t{ name, dt, std::move(shape), {} };
        t.bytes.resize(v.size() * (d == RAD_F32 ? 4 : 2));
        for (size_t i = 0; i < v.size(); ++i) rad_store_f32(t.bytes.data(), d, (int64_t)i, v[i]);
        return t;
    };
    auto bf16_round = [](float v) {
        uint8_t b[2];
        rad_store_f32(b, RAD_BF16, 0, v);
        return rad_load_f32(b, RAD_BF16, 0);
    };
    const int N = 2, K = 4;
    const char* const kQ = "model.layers.0.self_attn.q_proj";
    const char* const kD = "model.layers.0.mlp.down_proj";
    std::vector<float> w((size_t)(N * K));
    for (size_t i = 0; i < w.size(); ++i) w[i] = 1.0f + 0.0625f * (float)(i % 8);
    const std::string dir = write_checkpoint({ vals(std::string(kQ) + ".weight", { N, K }, "BF16", w),
                                               vals(std::string(kD) + ".weight", { N, K }, "BF16", w) },
                                             kConfig);
    auto a_of = [&](int r) {
        std::vector<float> a((size_t)(r * K));
        for (size_t i = 0; i < a.size(); ++i) a[i] = 0.125f * (float)((int)(i % 5) - 2);
        return a;
    };
    auto b_of = [&](int r) {
        std::vector<float> b((size_t)(N * r));
        for (size_t i = 0; i < b.size(); ++i) b[i] = 0.25f * (float)((i % 3) + 1);
        return b;
    };
    /* An adapter of q_proj and down_proj (down_proj at rank rd), `extra` tensors and `cfg`; merged
     * at `strength`, each module checked against W + scale * B @ A. */
    auto run = [&](const std::string& cfg, int rq, int rd, double strength,
                   const std::vector<T>& extra, int want_rc, float sq, float sd,
                   const std::string& metadata = "") {
        const std::string ldir = fresh_dir();
        write_file(ldir + "/adapter_config.json", cfg);
        std::vector<T> ts = extra;
        for (const auto& [mod, r] : { std::pair<const char*, int>{ kQ, rq }, { kD, rd } }) {
            const std::string pre = std::string("base_model.model.") + mod;
            ts.push_back(vals(pre + ".lora_A.weight", { r, K }, "F32", a_of(r)));
            ts.push_back(vals(pre + ".lora_B.weight", { N, r }, "F32", b_of(r)));
        }
        write_shard(ldir + "/adapter_model.safetensors", ts, metadata);
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        const int rc = ck.add_lora(ldir, strength, nullptr);
        CHECK_EQ(rc, want_rc);
        if (rc != RAD_OK || want_rc != RAD_OK) return;
        for (const auto& [mod, r, scale] : { std::tuple<const char*, int, float>{ kQ, rq, sq },
                                             { kD, rd, sd } }) {
            const SrcTensor* W = ck.find(std::string(mod) + ".weight");
            REQUIRE(W != nullptr);
            CkptWeight cw;
            cw.name = mod; cw.rank = 2; cw.shape[0] = N; cw.shape[1] = K;
            cw.rows = N; cw.cols = K; cw.pieces = { W }; cw.scales = { nullptr };
            cw.enc = rad_enc_plain(RAD_BF16); cw.trivial = true;
            std::vector<float> got((size_t)(N * K));
            std::string why;
            REQUIRE_EQ(ckpt_rows_f32(cw, 0, N, got.data(), &why), RAD_OK);
            const std::vector<float> a = a_of(r), b = b_of(r);
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k) {
                    float d = 0.0f;
                    for (int j = 0; j < r; ++j) d += b[(size_t)(n * r + j)] * a[(size_t)(j * K + k)];
                    CHECK_NEAR(got[(size_t)(n * K + k)],
                               bf16_round(w[(size_t)(n * K + k)] + (float)strength * scale * d),
                               1e-6f);
                }
        }
    };
    /* alpha / r = 8 / 4. */
    run("{\"r\": 4, \"lora_alpha\": 8}", 4, 4, 1.0, {}, RAD_OK, 2.0f, 2.0f);
    /* --lora-strength multiplies it. */
    run("{\"r\": 4, \"lora_alpha\": 8}", 4, 4, 0.5, {}, RAD_OK, 2.0f, 2.0f);
    /* rsLoRA: alpha / sqrt(r) = 8 / 2. */
    run("{\"r\": 4, \"lora_alpha\": 8, \"use_rslora\": true}", 4, 4, 1.0, {}, RAD_OK, 4.0f, 4.0f);
    /* alpha_pattern: down_proj at 2 / 4, q_proj at lora_alpha / r. */
    run("{\"r\": 4, \"lora_alpha\": 8, \"alpha_pattern\": {\"down_proj\": 2}}", 4, 4, 1.0, {},
        RAD_OK, 2.0f, 0.5f);
    /* rank_pattern: down_proj at rank 2, so 8 / 2. */
    run("{\"r\": 4, \"lora_alpha\": 8, \"rank_pattern\": {\"down_proj\": 2}}", 4, 2, 1.0, {},
        RAD_OK, 2.0f, 4.0f);
    /* A `weight` targeted as a parameter: PEFT matches the pattern against its full name. */
    run("{\"r\": 4, \"lora_alpha\": 8, \"target_parameters\": [\"mlp.down_proj.weight\"], "
        "\"alpha_pattern\": {\"down_proj.weight\": 2, \"q_proj.weight\": 2}}", 4, 4, 1.0, {},
        RAD_OK, 2.0f, 0.5f);
    /* A `.alpha` tensor that states the config's alpha is accepted ... */
    run("{\"r\": 4, \"lora_alpha\": 8}", 4, 4, 1.0,
        { vals(std::string("base_model.model.") + kQ + ".alpha", {}, "F32", { 8.0f }) }, RAD_OK,
        2.0f, 2.0f);
    /* ... one that states another is refused, as is a rank the config does not state. */
    run("{\"r\": 4, \"lora_alpha\": 8}", 4, 4, 1.0,
        { vals(std::string("base_model.model.") + kQ + ".alpha", {}, "F32", { 16.0f }) },
        RAD_E_FORMAT, 0.0f, 0.0f);
    run("{\"r\": 8, \"lora_alpha\": 8}", 4, 4, 1.0, {}, RAD_E_FORMAT, 0.0f, 0.0f);
    /* The same for __metadata__'s alpha, a string. */
    run("{\"r\": 4, \"lora_alpha\": 8}", 4, 4, 1.0, {}, RAD_OK, 2.0f, 2.0f, "{\"alpha\":\"8\"}");
    run("{\"r\": 4, \"lora_alpha\": 8}", 4, 4, 1.0, {}, RAD_E_FORMAT, 0.0f, 0.0f,
        "{\"alpha\":\"16\"}");
    /* bf16 holds 8.01 as 8: a bf16 .alpha of 8 agrees with it and the config's value is used,
     * an f32 one of 8 does not. */
    const std::string qa = std::string("base_model.model.") + kQ + ".alpha";
    run("{\"r\": 4, \"lora_alpha\": 8.01}", 4, 4, 1.0, { vals(qa, {}, "BF16", { 8.0f }) }, RAD_OK,
        2.0025f, 2.0025f);
    run("{\"r\": 4, \"lora_alpha\": 8.01}", 4, 4, 1.0, { vals(qa, {}, "F32", { 8.0f }) },
        RAD_E_FORMAT, 0.0f, 0.0f);
    /* A scale f32 does not hold, as the runtime loader refuses it; also through the strength. */
    run("{\"r\": 4, \"lora_alpha\": 1e40}", 4, 4, 1.0, {}, RAD_E_FORMAT, 0.0f, 0.0f);
    run("{\"r\": 4, \"lora_alpha\": 1e38}", 4, 4, 100.0, {}, RAD_E_FORMAT, 0.0f, 0.0f);
    /* A config that is not JSON, not an object, or states lora_alpha without r. */
    run("{\"r\": 4,", 4, 4, 1.0, {}, RAD_E_FORMAT, 0.0f, 0.0f);
    run("[4, 8]", 4, 4, 1.0, {}, RAD_E_FORMAT, 0.0f, 0.0f);
    run("{\"lora_alpha\": 8}", 4, 4, 1.0, {}, RAD_E_FORMAT, 0.0f, 0.0f);
    /* No lora_alpha in the config: no .alpha either, so a scale of 1. */
    run("{\"r\": 4}", 4, 4, 1.0, {}, RAD_OK, 1.0f, 1.0f);
}

/* PEFT `target_parameters`: an adapter on a fused MoE layer's stacked [E, N, K] expert tensor
 * names only the parent module, A is [E r, K] (expert e's rank-j row at e r + j) and B [N, E r]
 * (its column at j E + e). Each expert's slice reads W[e] + scale B_e A_e. */
TEST(add_lora_merges_peft_target_parameters_into_stacked_experts) {
    auto vals = [](const std::string& name, std::vector<int64_t> shape, const char* dt,
                   const std::vector<float>& v) {
        const uint32_t d = std::string(dt) == "F32" ? RAD_F32 : RAD_BF16;
        T t{ name, dt, std::move(shape), {} };
        t.bytes.resize(v.size() * (d == RAD_F32 ? 4 : 2));
        for (size_t i = 0; i < v.size(); ++i) rad_store_f32(t.bytes.data(), d, (int64_t)i, v[i]);
        return t;
    };
    auto bf16_round = [](float v) {
        uint8_t b[2];
        rad_store_f32(b, RAD_BF16, 0, v);
        return rad_load_f32(b, RAD_BF16, 0);
    };
    const int E = 3, N = 4, K = 6, r = 4;
    std::vector<float> w((size_t)(E * N * K)), a((size_t)(E * r * K)), b((size_t)(N * E * r));
    for (size_t i = 0; i < w.size(); ++i) w[i] = 1.0f + 0.125f * (float)(i % 11);
    for (size_t i = 0; i < a.size(); ++i) a[i] = 0.25f * (float)((i % 5) + 1);
    for (size_t i = 0; i < b.size(); ++i) b[i] = 0.125f * (float)((i % 7) - 3);
    const std::string dir = write_checkpoint(
        { vals("model.layers.0.mlp.experts.down_proj", { E, N, K }, "BF16", w) }, kConfig);
    /* Without the config the module has no target, and is refused by name. */
    {
        const std::string bare = fresh_dir();
        write_shard(bare + "/adapter_model.safetensors", {
            vals("base_model.model.model.layers.0.mlp.experts.lora_A.weight", { E * r, K }, "F32", a),
            vals("base_model.model.model.layers.0.mlp.experts.lora_B.weight", { N, E * r }, "F32", b),
        });
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        CHECK_EQ(ck.add_lora(bare, 1.0, nullptr), (int)RAD_E_NOTFOUND);
    }
    /* PEFT's ParamWrapper gives every expert rank r, so A holds E r rows and the scale is
     * lora_alpha / r (sqrt(r) with rsLoRA), and it matches the patterns against the parameter's
     * full name, not its module's. Merged at strength 0.5. */
    const struct { const char* cfg; int rc; float scale; } cases[] = {
        { "\"r\": 4", RAD_OK, 1.0f },   /* no lora_alpha and no alpha tensor: strength alone */
        { "\"r\": 4, \"lora_alpha\": 8", RAD_OK, 2.0f },
        { "\"r\": 4, \"lora_alpha\": 8, \"use_rslora\": true", RAD_OK, 4.0f },
        { "\"r\": 4, \"lora_alpha\": 8, \"alpha_pattern\": {\"down_proj\": 16}", RAD_OK, 4.0f },
        { "\"r\": 4, \"lora_alpha\": 8, \"alpha_pattern\": {\"experts\": 16}", RAD_OK, 2.0f },
        { "\"r\": 2, \"lora_alpha\": 8, \"rank_pattern\": {\"down_proj\": 4}", RAD_OK, 2.0f },
        { "\"r\": 12, \"lora_alpha\": 8", RAD_E_FORMAT, 0.0f },   /* E r, not r */
    };
    for (const auto& c : cases) {
        const std::string ldir = fresh_dir();
        write_file(ldir + "/adapter_config.json",
                   std::string("{") + c.cfg + ", \"target_parameters\": "
                   "[\"model.layers.0.mlp.experts.down_proj\"]}");
        write_shard(ldir + "/adapter_model.safetensors", {
            vals("base_model.model.model.layers.0.mlp.experts.lora_A.weight", { E * r, K }, "F32", a),
            vals("base_model.model.model.layers.0.mlp.experts.lora_B.weight", { N, E * r }, "F32", b),
        });
        Checkpoint ck;
        REQUIRE_EQ(ck.open(dir), RAD_OK);
        std::vector<std::string> merged;
        CHECK_EQ(ck.add_lora(ldir, 0.5, &merged), c.rc);
        if (c.rc != RAD_OK) continue;
        REQUIRE_EQ(merged.size(), (size_t)1);
        CHECK_EQ(merged[0], std::string("model.layers.0.mlp.experts.down_proj"));
        CHECK_EQ(ck.owned_bytes(), (size_t)0);

        const SrcTensor* X = ck.find("model.layers.0.mlp.experts.down_proj");
        REQUIRE(X != nullptr);
        const float scale = 0.5f * c.scale;
        for (int e = 0; e < E; ++e) {
            const SrcTensor* S = ck.slice(*X, e, "s");
            REQUIRE(S != nullptr);
            CkptWeight ws;
            ws.name = "s"; ws.rank = 2; ws.shape[0] = N; ws.shape[1] = K;
            ws.rows = N; ws.cols = K; ws.pieces = { S }; ws.scales = { nullptr };
            ws.enc = rad_enc_plain(RAD_BF16); ws.trivial = true;
            std::vector<float> got((size_t)(N * K));
            std::vector<uint16_t> pl((size_t)(N * K));
            std::string why;
            REQUIRE_EQ(ckpt_rows_f32(ws, 0, N, got.data(), &why), RAD_OK);
            REQUIRE_EQ(ckpt_plane_rows(ws, 0, 0, N, pl.data(), &why), RAD_OK);
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k) {
                    float d = 0.0f;
                    for (int j = 0; j < r; ++j)
                        d += scale * b[(size_t)(n * E * r + j * E + e)] * a[(size_t)((e * r + j) * K + k)];
                    const float want = bf16_round(bf16_round(w[(size_t)((e * N + n) * K + k)]) + d);
                    CHECK_EQ(got[(size_t)(n * K + k)], want);
                    CHECK_EQ(rad_bf16_to_f32(pl[(size_t)(n * K + k)]), want);
                }
        }
    }
}

TEST(add_lora_matches_lightning_and_diffusers_prefixes) {
    auto make_const_bf16 = [](const std::string& name, std::vector<int64_t> shape, float val) {
        T t{ name, "BF16", shape, {} };
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        t.bytes.resize((size_t)n * 2);
        for (int64_t i = 0; i < n; ++i) rad_store_f32(t.bytes.data(), RAD_BF16, i, val);
        return t;
    };
    auto bf16_round = [](float v) {
        uint8_t b[2];
        rad_store_f32(b, RAD_BF16, 0, v);
        return rad_load_f32(b, RAD_BF16, 0);
    };

    /* Simulate diffusers layout: `transformer/diffusion_pytorch_model.safetensors` gets prefix
     * `transformer.` under Checkpoint::open_diffusers(). */
    const std::string dir = fresh_dir();
    write_file(dir + "/model_index.json",
               "{\"_class_name\":\"QwenImageEditPlusPipeline\",\"transformer\":[\"diffusers\",\"QwenImageTransformer2DModel\"]}");
    std::filesystem::create_directories(dir + "/transformer");
    write_file(dir + "/transformer/config.json", "{\"num_layers\":1}");
    write_shard(dir + "/transformer/diffusion_pytorch_model.safetensors", {
        make_const_bf16("transformer_blocks.0.attn.to_q.weight", { 4, 6 }, 1.0f),
        make_const_bf16("transformer_blocks.0.attn.to_k.weight", { 4, 6 }, 2.0f),
        make_const_bf16("transformer_blocks.0.attn.to_v.weight", { 4, 6 }, 3.0f),
        make_const_bf16("transformer_blocks.0.attn.add_k_proj.weight", { 4, 6 }, 4.0f),
    });

    const std::string ldir = fresh_dir();
    const std::string lora1 = ldir + "/lightning_prefixes.safetensors";
    auto scalar = [&](const std::string& name, float v) {
        T t{ name, "BF16", {}, std::vector<uint8_t>(2, 0) };
        rad_store_f32(t.bytes.data(), RAD_BF16, 0, v);
        return t;
    };
    /* 4 prefix conventions against `transformer.transformer_blocks.0.attn.*`:
     * - `diffusion_model.` (.lora_down/.lora_up/.alpha)
     * - bare `transformer_blocks.*` (.lora_down/.lora_up)
     * - `transformer.` (.lora_A/.lora_B)
     * - Kohya `lora_unet_` (.lora_down/.lora_up/.alpha)
     * Each has rank 2, A=0.5, B=0.25 -> delta = scale * 2 * 0.5 * 0.25 = 0.25 * scale. */
    write_shard(lora1, {
        scalar("diffusion_model.transformer_blocks.0.attn.to_q.alpha", 4.0f),
        make_const_bf16("diffusion_model.transformer_blocks.0.attn.to_q.lora_down.weight", { 2, 6 }, 0.5f),
        make_const_bf16("diffusion_model.transformer_blocks.0.attn.to_q.lora_up.weight", { 4, 2 }, 0.25f),

        make_const_bf16("transformer_blocks.0.attn.to_k.lora_down.weight", { 2, 6 }, 0.5f),
        make_const_bf16("transformer_blocks.0.attn.to_k.lora_up.weight", { 4, 2 }, 0.25f),

        make_const_bf16("transformer.transformer_blocks.0.attn.to_v.lora_A.weight", { 2, 6 }, 0.5f),
        make_const_bf16("transformer.transformer_blocks.0.attn.to_v.lora_B.weight", { 4, 2 }, 0.25f),

        scalar("lora_unet_transformer_blocks_0_attn_add_k_proj.alpha", 6.0f),
        make_const_bf16("lora_unet_transformer_blocks_0_attn_add_k_proj.lora_down.weight", { 2, 6 }, 0.5f),
        make_const_bf16("lora_unet_transformer_blocks_0_attn_add_k_proj.lora_up.weight", { 4, 2 }, 0.25f),
    });

    /* Second LoRA stacked onto to_q with strength 1.0, alpha=2.0 (scale=1.0), delta=+0.25 */
    const std::string lora2 = ldir + "/stack.safetensors";
    write_shard(lora2, {
        scalar("diffusion_model.transformer_blocks.0.attn.to_q.alpha", 2.0f),
        make_const_bf16("diffusion_model.transformer_blocks.0.attn.to_q.lora_down.weight", { 2, 6 }, 0.5f),
        make_const_bf16("diffusion_model.transformer_blocks.0.attn.to_q.lora_up.weight", { 4, 2 }, 0.25f),
    });

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    std::vector<std::string> merged1, merged2;
    REQUIRE_EQ(ck.add_lora(lora1, 1.0, &merged1), RAD_OK);
    CHECK_EQ(merged1.size(), (size_t)4);
    REQUIRE_EQ(ck.add_lora(lora2, 1.0, &merged2), RAD_OK);
    CHECK_EQ(merged2.size(), (size_t)1);
    CHECK_EQ(ck.owned_bytes(), (size_t)0);

    Program prog;
    prog.name_map.push_back(map("q", RAD_MAP_COPY, { "transformer.transformer_blocks.0.attn.to_q.weight" }));
    prog.name_map.push_back(map("k", RAD_MAP_COPY, { "transformer.transformer_blocks.0.attn.to_k.weight" }));
    prog.name_map.push_back(map("v", RAD_MAP_COPY, { "transformer.transformer_blocks.0.attn.to_v.weight" }));
    prog.name_map.push_back(map("ak", RAD_MAP_COPY, { "transformer.transformer_blocks.0.attn.add_k_proj.weight" }));
    RadNameMap pad = map("q_pad", RAD_MAP_PAD, { "transformer.transformer_blocks.0.attn.to_q.weight" }, {}, 1);
    pad.src_rows[0] = 8;
    prog.name_map.push_back(pad);

    auto read_first = [&](const char* decl, float* out_val) {
        CkptWeight w;
        std::string why;
        REQUIRE_EQ(ckpt_resolve(ck, prog, decl, false, &w, &why), RAD_OK);
        std::vector<float> f(4 * 6);
        REQUIRE_EQ(ckpt_rows_f32(w, 0, 4, f.data(), &why), RAD_OK);
        *out_val = f[0];
    };
    float got = 0.0f;
    /* to_q: 1.0 + 0.25 * (4/2) + 0.25 * (2/2) = 1.75 */
    read_first("q", &got);
    CHECK_EQ(got, bf16_round(1.75f));
    /* to_k: 2.0 + 0.25 = 2.25 */
    read_first("k", &got);
    CHECK_EQ(got, bf16_round(2.25f));
    /* to_v: 3.0 + 0.25 = 3.25 */
    read_first("v", &got);
    CHECK_EQ(got, bf16_round(3.25f));
    /* add_k_proj: 4.0 + 0.25 * (6/2) = 4.75 */
    read_first("ak", &got);
    CHECK_EQ(got, bf16_round(4.75f));

    /* RAD_MAP_PAD on a LoRA-adapted tensor preserves merged values in cols 0..5 and 0.0f in 6..7. */
    {
        CkptWeight wp;
        std::string why;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "q_pad", false, &wp, &why), RAD_OK);
        std::vector<float> f(4 * 8);
        REQUIRE_EQ(ckpt_rows_f32(wp, 0, 4, f.data(), &why), RAD_OK);
        std::vector<uint16_t> pl(4 * 8);
        REQUIRE_EQ(ckpt_plane_rows(wp, 0, 0, 4, pl.data(), &why), RAD_OK);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 6; ++c) {
                CHECK_EQ(f[(size_t)(r * 8 + c)], 1.75f);
                CHECK_EQ(rad_bf16_to_f32(pl[(size_t)(r * 8 + c)]), 1.75f);
            }
            for (int c = 6; c < 8; ++c) {
                CHECK_EQ(f[(size_t)(r * 8 + c)], 0.0f);
                CHECK_EQ(pl[(size_t)(r * 8 + c)], (uint16_t)0);
            }
        }
    }
}

TEST(add_lora_bounded_ram_zero_owned_retention) {
    /* 8 x [128, 128] BF16 weights streamed row-band-by-row-band with zero owned_bytes retention. */
    constexpr int kNum = 8;
    constexpr int64_t kDim = 128;
    constexpr int64_t kRank = 4;
    constexpr int64_t kBand = 32;

    std::vector<T> base_ts;
    base_ts.reserve(kNum);
    std::vector<T> lora_ts;
    lora_ts.reserve(kNum * 3);

    std::vector<uint8_t> base_bytes((size_t)(kDim * kDim) * 2);
    for (size_t i = 0; i < (size_t)(kDim * kDim); ++i)
        rad_store_f32(base_bytes.data(), RAD_BF16, (int64_t)i, 1.0f);

    std::vector<uint8_t> a_bytes((size_t)(kRank * kDim) * 2);
    for (size_t i = 0; i < (size_t)(kRank * kDim); ++i)
        rad_store_f32(a_bytes.data(), RAD_BF16, (int64_t)i, 0.25f);

    std::vector<uint8_t> b_bytes((size_t)(kDim * kRank) * 2);
    for (size_t i = 0; i < (size_t)(kDim * kRank); ++i)
        rad_store_f32(b_bytes.data(), RAD_BF16, (int64_t)i, 0.5f);

    std::vector<uint8_t> al_bytes(2);
    rad_store_f32(al_bytes.data(), RAD_BF16, 0, 8.0f); /* scale = 8/4 = 2.0 */

    for (int i = 0; i < kNum; ++i) {
        const std::string stem = "blk." + std::to_string(i) + ".w";
        base_ts.push_back({ stem + ".weight", "BF16", { kDim, kDim }, base_bytes });
        lora_ts.push_back({ "diffusion_model." + stem + ".alpha", "BF16", {}, al_bytes });
        lora_ts.push_back({ "diffusion_model." + stem + ".lora_down.weight", "BF16", { kRank, kDim }, a_bytes });
        lora_ts.push_back({ "diffusion_model." + stem + ".lora_up.weight", "BF16", { kDim, kRank }, b_bytes });
    }

    const std::string dir = write_checkpoint(base_ts, kConfig);
    const std::string ldir = fresh_dir();
    const std::string lora_path = ldir + "/lora.safetensors";
    write_shard(lora_path, lora_ts);

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);

    std::vector<std::string> merged;
    REQUIRE_EQ(ck.add_lora(lora_path, 1.0, &merged), RAD_OK);
    CHECK_EQ(merged.size(), (size_t)kNum);
    CHECK_EQ(ck.owned_bytes(), (size_t)0);

    std::vector<std::string> decls, srcs;
    decls.reserve(kNum);
    srcs.reserve(kNum);
    Program prog;
    for (int i = 0; i < kNum; ++i) {
        decls.push_back("w" + std::to_string(i));
        srcs.push_back("blk." + std::to_string(i) + ".w.weight");
        prog.name_map.push_back(map(decls.back().c_str(), RAD_MAP_COPY, { srcs.back().c_str() }));
    }
    /* Stream all matrices row-band-by-row-band through both ckpt_rows_f32 and ckpt_plane_rows. */
    std::vector<float> fbuf((size_t)(kBand * kDim));
    std::vector<uint16_t> pbuf((size_t)(kBand * kDim));
    /* Expected: 1.0 + 2.0 * (4 * 0.5 * 0.25) = 2.0f */
    for (int i = 0; i < kNum; ++i) {
        const std::string decl = "w" + std::to_string(i);
        CkptWeight w;
        std::string why;
        REQUIRE_EQ(ckpt_resolve(ck, prog, decl, false, &w, &why), RAD_OK);
        for (int64_t r0 = 0; r0 < kDim; r0 += kBand) {
            REQUIRE_EQ(ckpt_rows_f32(w, r0, kBand, fbuf.data(), &why), RAD_OK);
            REQUIRE_EQ(ckpt_plane_rows(w, 0, r0, kBand, pbuf.data(), &why), RAD_OK);
            if (i == 0 || i == kNum - 1) {
                CHECK_EQ(fbuf[0], 2.0f);
                CHECK_EQ(rad_bf16_to_f32(pbuf[0]), 2.0f);
            }
        }
    }
    CHECK_EQ(ck.owned_bytes(), (size_t)0);
}

TEST(qwen_image_edit_2511_iq4r_v4_recipe_matches_all_blocks_and_keeps_bf16) {
    std::string rpath = __FILE__;
    rpath = rpath.substr(0, rpath.find_last_of('/')) +
            "/../data/recipes/qwen-image-edit-2511-iq4r-v4.recipe";
    std::ifstream in(rpath);
    if (!in.is_open() && !rpath.empty() && rpath[0] != '/') in.open("../" + rpath);
    REQUIRE(in.is_open());
    std::stringstream ss;
    ss << in.rdbuf();

    const char* old_calib = std::getenv("CALIB");
    const bool had_calib = old_calib != nullptr;
    const std::string saved_calib = had_calib ? old_calib : "";
    setenv("CALIB", "/tmp/calib_dummy", 1);

    Recipe r;
    std::string why;
    const int rc = r.add_text(ss.str(), "qwen-image-edit-2511-iq4r-v4.recipe", &why);
    if (had_calib) setenv("CALIB", saved_calib.c_str(), 1);
    else unsetenv("CALIB");
    if (rc != RAD_OK) std::fprintf(stderr, "recipe err: %s\n", why.c_str());
    REQUIRE_EQ(rc, RAD_OK);

    auto has_opt = [](const RecipeRule* rule, const char* k, const char* v) {
        for (const auto& [ok, ov] : rule->options)
            if (ok == k && ov == v) return true;
        return false;
    };

    /* 60 DiT blocks */
    for (int l = 0; l < 60; ++l) {
        const std::string pfx = "dit.blk." + std::to_string(l) + ".";
        const bool outer = (l < 10) || (l >= 40);
        const char* band_codes = outer ? "u5" : "u4";
        for (const char* out_name : { "to_out.weight", "to_add_out.weight" }) {
            const RecipeRule* m = r.match(pfx + out_name);
            REQUIRE(m != nullptr);
            CHECK_EQ(m->quantizer, std::string("gptq"));
            CHECK(has_opt(m, "codes", "u5"));
            CHECK(has_opt(m, "group", "128"));
            CHECK(has_opt(m, "scale", "bf16"));
            CHECK(has_opt(m, "dyn", "1"));
            CHECK(!has_opt(m, "tcq_order", "1"));
        }
        for (const char* down_name : { "img_mlp_out.weight", "txt_mlp_out.weight" }) {
            const RecipeRule* m = r.match(pfx + down_name);
            REQUIRE(m != nullptr);
            CHECK_EQ(m->quantizer, std::string("gptq"));
            CHECK(has_opt(m, "codes", "u5"));
            CHECK(has_opt(m, "block", "1x*"));
            CHECK(has_opt(m, "scale", "f32"));
            CHECK(has_opt(m, "tcq_order", "1"));
            CHECK(!has_opt(m, "dyn", "1"));
        }
        for (const char* b_name : { "img_qkv.weight", "txt_qkv.weight",
                                    "img_mlp_in.weight", "txt_mlp_in.weight",
                                    "img_mod.weight", "txt_mod.weight" }) {
            const RecipeRule* m = r.match(pfx + b_name);
            REQUIRE(m != nullptr);
            CHECK_EQ(m->quantizer, std::string("gptq"));
            CHECK(has_opt(m, "codes", band_codes));
            CHECK(has_opt(m, "block", "1x*"));
            CHECK(has_opt(m, "scale", "f32"));
            CHECK(has_opt(m, "tcq_order", "1"));
            CHECK(!has_opt(m, "dyn", "1"));
        }
    }

    /* 28 LM blocks */
    for (int l = 0; l < 28; ++l) {
        const std::string pfx = "te.blk." + std::to_string(l) + ".";
        const bool outer = (l < 4) || (l >= 20);
        const char* band_codes = outer ? "u5" : "u4";
        {
            const RecipeRule* m = r.match(pfx + "attn_output.weight");
            REQUIRE(m != nullptr);
            CHECK(has_opt(m, "codes", "u5"));
            CHECK(has_opt(m, "group", "128"));
            CHECK(has_opt(m, "dyn", "1"));
        }
        {
            const RecipeRule* m = r.match(pfx + "ffn_down.weight");
            REQUIRE(m != nullptr);
            CHECK(has_opt(m, "codes", "u5"));
            CHECK(has_opt(m, "tcq_order", "1"));
        }
        for (const char* b_name : { "attn_qkv.weight", "ffn_gate_up.weight" }) {
            const RecipeRule* m = r.match(pfx + b_name);
            REQUIRE(m != nullptr);
            CHECK(has_opt(m, "codes", band_codes));
            CHECK(has_opt(m, "tcq_order", "1"));
        }
    }

    /* VAE cast to BF16 */
    {
        const RecipeRule* m = r.match("vae.decoder.conv_in.weight");
        REQUIRE(m != nullptr);
        CHECK_EQ(m->quantizer, std::string("cast"));
        CHECK(has_opt(m, "dtype", "bf16"));
    }

    /* Kept BF16 weights remain unmatched */
    for (const char* kept : {
             "vit.patch_embed.proj.weight",
             "vit.blocks.0.attn.qkv.weight",
             "vit.merger.mlp.0.weight",
             "te.token_embd.weight",
             "te.output_norm.weight",
             "te.blk.0.attn_norm.weight",
             "te.blk.0.attn_qkv.bias",
             "dit.img_in.weight",
             "dit.txt_in.weight",
             "dit.txt_norm.weight",
             "dit.time_text_embed.timestep_embedder.linear_1.weight",
             "dit.norm_out.linear.weight",
             "dit.proj_out.weight",
             "dit.blk.0.img_mod.bias",
             "dit.blk.0.txt_mod.bias",
         }) {
        CHECK(r.match(kept) == nullptr);
    }
}

TEST(rad_map_pad_resolves_model_prefix_fallback) {
    const std::string dir = write_checkpoint(
        { bf16("model.visual.blocks.0.mlp.gate_proj.weight", { 3, 4 }, 1.0f) },
        kConfig);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);

    Program prog;
    RadNameMap m = map("vit.blocks.0.mlp.gate_proj.weight", RAD_MAP_PAD,
                       { "visual.blocks.0.mlp.gate_proj.weight",
                         "model.visual.blocks.0.mlp.gate_proj.weight" },
                       {}, 0);
    m.src_rows[0] = 5;
    prog.name_map.push_back(m);

    CkptWeight w;
    std::string why;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "vit.blocks.0.mlp.gate_proj.weight", false, &w, &why), RAD_OK);
    CHECK(w.padded);
    CHECK_EQ(w.shape[0], 5);
    CHECK_EQ(w.shape[1], 4);
    std::vector<float> rows(5 * 4, -1.0f);
    REQUIRE_EQ(ckpt_rows_f32(w, 0, 5, rows.data(), &why), RAD_OK);
    CHECK(rows[0] != 0.0f);
    for (int64_t r = 3; r < 5; ++r)
        for (int64_t c = 0; c < 4; ++c)
            CHECK_EQ(rows[(size_t)(r * 4 + c)], 0.0f);
}

/* SeedVR2's E4M3 DiT as ComfyUI-SeedVR2 ships it, single file and no config: the converter folds
 * the t = 1000 timestep embedding into the modulations, builds the rotary table, folds the mask
 * channel into vid_in's bias and lays vid_in and vid_out out for s2d3d and d2s3d, the head negated.
 * Checked here against the same arithmetic done independently, on a small model of its shapes. */
TEST(a_seedvr2_checkpoint_is_folded_for_its_one_step) {
    constexpr int64_t D = 128, C = 2, P = 2 * C + 1, td = 8, F = 3;
    auto f32 = [](const std::string& name, std::vector<int64_t> shape, auto value) {
        T t{ name, "F32", shape, {} };
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        t.bytes.resize((size_t)n * 4);
        for (int64_t i = 0; i < n; ++i) rad_store_f32(t.bytes.data(), RAD_F32, i, (float)value(i));
        return t;
    };
    auto bf = [](double v) { return (double)rad_bf16_to_f32(rad_f32_to_bf16((float)v)); };
    auto in_w = [](int64_t i) { return (double)((i * 7) % 11 - 5) / 16; };
    auto out_w = [](int64_t i) { return (double)((i * 5) % 13 - 6) / 32; };
    auto emb_w = [&](int64_t i) { return (double)((i / D) % 5 - 2) / 64; };
    const double freqs[F] = { 1.0, 0.625, 0.40625 };
    auto checkpoint = [&](double last_freq) {
        std::vector<T> ts = {
            f32("vid_in.proj.weight", { D, 4 * P }, in_w),
            f32("vid_in.proj.bias", { D }, [](int64_t i) { return (double)i / 8; }),
            f32("vid_out.proj.weight", { 4 * C, D }, out_w),
            f32("vid_out.proj.bias", { 4 * C }, [](int64_t i) { return (double)i - 3; }),
            f32("vid_out_ada.out_shift", { D }, [](int64_t) { return 0.5; }),
            f32("vid_out_ada.out_scale", { D }, [](int64_t) { return 1.0; }),
            f32("emb_in.proj_in.weight", { D, td }, [](int64_t) { return 0.0; }),
            f32("emb_in.proj_in.bias", { D }, [](int64_t) { return 0.5; }),
            f32("emb_in.proj_hid.weight", { D, D }, [](int64_t) { return 0.0; }),
            f32("emb_in.proj_hid.bias", { D }, [](int64_t) { return 0.25; }),
            f32("emb_in.proj_out.weight", { 6 * D, D }, emb_w),
            f32("emb_in.proj_out.bias", { 6 * D }, [](int64_t) { return 0.0; }),
            f32("txt_in.weight", { D, 16 }, [](int64_t) { return 0.0; }),
        };
        for (int b = 0; b < 2; ++b) {
            const std::string pre = "blocks." + std::to_string(b);
            ts.push_back(f32(pre + ".attn.rope.rope.freqs", { F },
                             [&](int64_t i) { return i == F - 1 && b ? last_freq : freqs[i]; }));
            for (const char* s : b ? std::vector<const char*>{ "all" } : std::vector<const char*>{ "vid", "txt" })
                for (const char* l : { "attn", "mlp" })
                    for (const char* m : { "shift", "scale", "gate" })
                        ts.push_back(f32(pre + ".ada." + s + "." + l + "_" + m, { D },
                                         [](int64_t i) { return (double)(i % 4) / 4; }));
        }
        const std::string dir = fresh_dir();
        write_shard(dir + "/seedvr2_ema_3b_fp8_e4m3fn.safetensors", ts);
        return dir + "/seedvr2_ema_3b_fp8_e4m3fn.safetensors";
    };

    Checkpoint ck;
    REQUIRE_OK(ck.open(checkpoint(freqs[F - 1])));
    CHECK_EQ(ck.meta().arch, std::string("seedvr2"));
    CHECK_EQ(ck.meta().m.n_layers, (int64_t)2);
    CHECK_EQ(ck.meta().m.n_embd, D);
    CHECK_EQ(rad_meta_geti(&ck.meta().m, "seedvr2.mm_layers", -1), (long long)1);
    CHECK_EQ(rad_meta_geti(&ck.meta().m, "seedvr2.text_width", -1), (long long)16);
    auto at = [](const SrcTensor* t, int64_t i) { return (double)rad_load_f32(t->data, t->rad_dtype, i); };

    /* emb_in at a zero input: silu of its biases, then proj_out's rows, (channel, layer, mode). */
    const double h = bf(bf(0.25) / (1 + std::exp(-bf(0.25))));
    auto emb = [&](int64_t o) { return bf(emb_w(o * D) * h * D); };
    for (const char* name : { "blocks.0.ada.vid.attn_shift", "blocks.0.ada.txt.mlp_gate",
                              "blocks.1.ada.all.mlp_scale" }) {
        const std::string n = name;
        const int layer = n.find(".mlp_") != std::string::npos;
        const int mode = n.ends_with("shift") ? 0 : n.ends_with("scale") ? 1 : 2;
        const SrcTensor* t = ck.find(n);
        REQUIRE(t != nullptr);
        for (int64_t c = 0; c < D; c += 17)
            CHECK_EQ(at(t, c), bf((double)(c % 4) / 4 + emb(c * 6 + layer * 3 + mode)));
    }
    const SrcTensor* shift = ck.find("vid_out_ada.out_shift");
    REQUIRE(shift != nullptr);
    CHECK_EQ(at(shift, 5), bf(0.5 + emb(5 * 6)));

    const SrcTensor* table = ck.find("rope.table");
    REQUIRE(table != nullptr);
    REQUIRE(table->shape == std::vector<int64_t>({ 128, 2 * F + 2 }));
    for (int64_t p : { 0, 1, 57, 127 }) {
        for (int64_t j = 0; j < F; ++j) {
            const double a = bf(p * freqs[j]);
            CHECK_NEAR(at(table, p * (2 * F + 2) + 2 * j), std::cos(a), 1e-6);
            CHECK_NEAR(at(table, p * (2 * F + 2) + 2 * j + 1), std::sin(a), 1e-6);
        }
        CHECK_EQ(at(table, p * (2 * F + 2) + 2 * F), 1.0);
        CHECK_EQ(at(table, p * (2 * F + 2) + 2 * F + 1), 0.0);
    }

    /* vid_in: column (dy dx, c) to (c, dy dx), the mask's four columns summed into the bias. */
    const SrcTensor* w = ck.find("vid_in.proj.weight");
    const SrcTensor* b = ck.find("vid_in.proj.bias");
    REQUIRE(w && b);
    REQUIRE(w->shape == std::vector<int64_t>({ D, 8 * C }));
    for (int64_t o = 0; o < D; o += 9) {
        for (int64_t c = 0; c < 2 * C; ++c)
            for (int64_t p = 0; p < 4; ++p)
                CHECK_EQ(at(w, o * 8 * C + c * 4 + p), in_w(o * 4 * P + p * P + c));
        double bias = (double)o / 8;
        for (int64_t p = 0; p < 4; ++p) bias += in_w(o * 4 * P + p * P + 2 * C);
        CHECK_NEAR(at(b, o), bias, 1e-6);
    }
    /* vid_out: row (dy dx, c) to (c, dy dx), negated. */
    const SrcTensor* ow = ck.find("vid_out.proj.weight");
    const SrcTensor* ob = ck.find("vid_out.proj.bias");
    REQUIRE(ow && ob);
    for (int64_t c = 0; c < C; ++c)
        for (int64_t p = 0; p < 4; ++p) {
            CHECK_EQ(at(ob, c * 4 + p), -((double)(p * C + c) - 3));
            for (int64_t k = 0; k < D; k += 31)
                CHECK_EQ(at(ow, (c * 4 + p) * D + k), -out_w((p * C + c) * D + k));
        }

    /* One rotary table serves every block, so they must agree. */
    Checkpoint other;
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = other.open(checkpoint(0.5)); });
    CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    CHECK(err.find("rotary frequencies differ") != std::string::npos);
}

/* ---------------------------------------------------------------- Mistral's native release
 *
 * NemoChonk-Nano ships as Mistral publishes its own models: params.json (no config.json),
 * consolidated.safetensors.index.json over consolidated-0000N-of-0000M shards, tekken.json. The
 * routed experts are packed MXFP4 (`X.weight` U8 [N, K/2] beside `X.weight_scale` U8 [N, K/32]
 * e8m0), the trunk BF16 with F32 `qscale_weight` MX scales beside some linears (nemochonk-ref spec
 * moe.md §6, radiance_map.md §3.2-3.3). */
namespace {

const char* kNemoChonkParams =
    "{\"dim\":64,\"n_layers\":4,\"head_dim\":32,\"hidden_dim\":256,\"n_heads\":2,"
    "\"n_kv_heads\":1,\"rope_theta\":10000.0,\"norm_eps\":1e-05,\"vocab_size\":128,"
    "\"tied_embeddings\":false,\"max_position_embeddings\":4096,\"ragged_attention\":null,"
    "\"nope\":\"nope\",\"dsa\":{\"topk\":16,\"n_heads\":4,\"head_dim\":16,"
    "\"sharing\":\"off,full,off,off\"},"
    "\"moe\":{\"num_experts\":8,\"num_experts_per_tok\":2,\"routed_scale\":3.16,"
    "\"expert_hidden_dim\":64,\"num_shared_experts\":1,\"expert_latent_dim\":32,"
    "\"expert_latent_rms_norm\":true,\"shortcut_moe_pos1\":true,\"experts_fake_quant\":\"mxfp4\","
    "\"renorm_strategy\":\"NORMALIZED_SIGMOID\",\"router_bias_space\":\"score\"},"
    "\"hybrid_layer_pattern\":\"M*E-\","
    "\"gdp\":{\"n_qk_heads\":2,\"n_v_heads\":2,\"qk_head_dim\":16,\"v_head_dim\":8,"
    "\"conv_kernel_size\":4,\"output_gate\":\"mamba2\",\"num_householder\":3},"
    "\"residual\":{\"wide_residual\":{\"num_residuals\":3,\"wide_embedding\":false}},"
    "\"quantization\":{\"qformat_weight\":\"fp8_e4m3\",\"qscheme_weight\":\"BLOCK\","
    "\"block_size_out\":1,\"block_size_in\":32,\"use_ue8m0_for_qscales\":true},"
    "\"converted\":{\"PackMxfp4RoutedExperts\":true}}";

/* Packed codes [N, K/2] whose bytes vary over every nibble pair, and e8m0 exponents [N, K/32]
 * in 118..126 (the release's own range is 120..125). */
T mx_codes(const std::string& name, int64_t N, int64_t K, int seed) {
    T t{ name, "U8", { N, K / 2 }, {} };
    for (int64_t i = 0; i < N * K / 2; ++i) t.bytes.push_back((uint8_t)((i * 37 + seed * 11) & 0xff));
    return t;
}
T mx_scales(const std::string& name, int64_t N, int64_t K, int seed) {
    T t{ name, "U8", { N, K / 32 }, {} };
    for (int64_t i = 0; i < N * K / 32; ++i) t.bytes.push_back((uint8_t)(118 + (i + seed) % 9));
    return t;
}
T f32t(const std::string& name, std::vector<int64_t> shape, float tag) {
    T t{ name, "F32", shape, {} };
    int64_t n = 1;
    for (int64_t s : shape) n *= s;
    t.bytes.resize((size_t)n * 4);
    for (int64_t i = 0; i < n; ++i) rad_store_f32(t.bytes.data(), RAD_F32, i, tag + (float)i);
    return t;
}

/* A two-shard Mistral-native directory: params.json, consolidated.safetensors.index.json and the
 * shards it names, with no config.json and no model.safetensors*. */
std::string write_mistral_native(const std::vector<T>& a, const std::vector<T>& b,
                                 const std::string& params = kNemoChonkParams) {
    const std::string dir = fresh_dir();
    const char* s1 = "consolidated-00001-of-00002.safetensors";
    const char* s2 = "consolidated-00002-of-00002.safetensors";
    write_shard(dir + "/" + s1, a);
    write_shard(dir + "/" + s2, b);
    std::string idx = "{\"metadata\":{\"total_size\":0},\"weight_map\":{";
    bool first = true;
    for (const auto& [ts, f] : { std::pair{ &a, s1 }, std::pair{ &b, s2 } })
        for (const T& t : *ts) {
            idx += (first ? "\"" : ",\"") + t.name + "\":\"" + f + "\"";
            first = false;
        }
    idx += "}}";
    write_file(dir + "/consolidated.safetensors.index.json", idx);
    write_file(dir + "/params.json", params);
    return dir;
}

}  /* namespace */

/* params.json is the meta: the typed fields from Mistral's names (n_ff is the dense FFN's
 * hidden_dim, as vLLM maps it to intermediate_size; the expert width stays a free key), every key
 * flattened, the arch recognised as mistrallarge5, no quant descriptor
 * (the trunk is stored BF16), and the packed experts imported. The shards come from the
 * consolidated index, from the directory or the index path alike. */
TEST(a_mistral_native_release_reads_params_json_and_consolidated_shards) {
    const std::vector<T> a = { bf16("tok_embeddings.weight", { 128, 64 }, 0),
                               bf16("layers.1.attention.wq.weight", { 64, 64 }, 1),
                               f32t("layers.1.attention.wq.qscale_weight", { 64, 2 }, 0.5f) };
    const std::vector<T> b = { mx_codes("layers.1.experts.0.w1.weight", 64, 64, 1),
                               mx_scales("layers.1.experts.0.w1.weight_scale", 64, 64, 1),
                               f32t("layers.1.router_biases", { 8 }, 0) };
    const std::string dir = write_mistral_native(a, b);
    for (const std::string& in : { dir, dir + "/consolidated.safetensors.index.json" }) {
        Checkpoint ck;
        REQUIRE_EQ(ck.open(in), RAD_OK);
        const MetaOwn& m = ck.meta();
        CHECK_EQ(m.arch, std::string("mistrallarge5"));
        CHECK_EQ(m.quant, std::string(""));
        CHECK_EQ(m.m.n_layers, (int64_t)4);
        CHECK_EQ(m.m.n_embd, (int64_t)64);
        CHECK_EQ(m.m.n_head, (int64_t)2);
        CHECK_EQ(m.m.n_head_kv, (int64_t)1);
        CHECK_EQ(m.m.head_dim, (int64_t)32);
        CHECK_EQ(m.m.n_ff, (int64_t)256);            /* hidden_dim, not moe.expert_hidden_dim */
        REQUIRE(m.get("moe.expert_hidden_dim"));
        CHECK_EQ(std::string(m.get("moe.expert_hidden_dim")), std::string("64"));
        CHECK_EQ(m.m.n_vocab, (int64_t)128);
        CHECK_EQ(m.m.n_ctx_train, (int64_t)4096);
        CHECK_EQ(m.m.n_expert, (int64_t)8);
        CHECK_EQ(m.m.n_expert_used, (int64_t)2);
        CHECK_EQ(m.m.n_expert_shared, (int64_t)1);
        CHECK_NEAR(m.m.rms_eps, 1e-5, 1e-12);
        REQUIRE(m.get("hidden_dim") && m.get("hybrid_layer_pattern") &&
                m.get("gdp.num_householder") && m.get("dsa.sharing"));
        CHECK_EQ(std::string(m.get("hidden_dim")), std::string("256"));
        CHECK_EQ(std::string(m.get("hybrid_layer_pattern")), std::string("M*E-"));
        CHECK_EQ(std::string(m.get("moe.routed_scale")).substr(0, 4), std::string("3.16"));
        CHECK(ck.imports() == Checkpoint::Import::MistralMx);
        CHECK(ck.import_refusal().empty());
        CHECK_EQ(ck.tensors().size(), (size_t)6);
        CHECK(ck.find("tok_embeddings.weight") && ck.find("layers.1.router_biases"));
    }
    /* A params.json of another family is read the same way under the generic arch id. */
    {
        const std::string d2 = write_mistral_native(
            { bf16("tok_embeddings.weight", { 16, 8 }, 0) }, { bf16("norm.weight", { 8 }, 1) },
            "{\"dim\":8,\"n_layers\":1,\"n_heads\":2,\"hidden_dim\":32,\"vocab_size\":16}");
        Checkpoint ck;
        REQUIRE_EQ(ck.open(d2), RAD_OK);
        CHECK_EQ(ck.meta().arch, std::string("mistral"));
        CHECK_EQ(ck.meta().m.n_ff, (int64_t)32);
        CHECK_EQ(ck.meta().m.head_dim, (int64_t)4);
        CHECK(ck.imports() == Checkpoint::Import::None);
    }
}

/* A packed expert is `fp4_e2m1*e8m0[1x32]` byte for byte (moe.md §6.1): trivially copied, so the
 * planes rad-convert writes are the release's bytes, and the decoded value of element k is
 * LUT[nibble] * 2^(e - 127) with element 2j in the low nibble. The BF16 trunk and its F32
 * qscale_weight read plain beside it. */
TEST(a_mistral_packed_mxfp4_expert_is_its_bytes) {
    const int64_t N = 4, K = 64;
    const T w1 = mx_codes("layers.1.experts.3.w1.weight", N, K, 2);
    const T s1 = mx_scales("layers.1.experts.3.w1.weight_scale", N, K, 2);
    const T w2 = mx_codes("layers.1.experts.3.w2.weight", K, N * 8, 3);     /* [64, 32/2] */
    const T s2 = mx_scales("layers.1.experts.3.w2.weight_scale", K, N * 8, 3);
    const T trunk = bf16("layers.1.shared_experts.w1.weight", { 8, 64 }, 4);
    const T qs = f32t("layers.1.shared_experts.w1.qscale_weight", { 8, 2 }, 0.25f);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(write_mistral_native({ w1, s1, trunk }, { w2, s2, qs })), RAD_OK);
    REQUIRE(ck.imports() == Checkpoint::Import::MistralMx);
    Program prog;
    prog.name_map.push_back(map("e1", RAD_MAP_COPY, { "layers.1.experts.3.w1.weight" }));
    prog.name_map.push_back(map("e2", RAD_MAP_COPY, { "layers.1.experts.3.w2.weight" }));
    prog.name_map.push_back(map("sh", RAD_MAP_COPY, { "layers.1.shared_experts.w1.weight" }));
    prog.name_map.push_back(map("qs", RAD_MAP_COPY, { "layers.1.shared_experts.w1.qscale_weight" }));
    std::string why;
    for (const auto& [name, codes, scales, rows] :
         { std::tuple{ "e1", &w1, &s1, N }, std::tuple{ "e2", &w2, &s2, K } }) {
        CkptWeight w;
        REQUIRE_EQ(ckpt_resolve(ck, prog, name, false, &w, &why), RAD_OK);
        REQUIRE(w.trivial);
        CHECK(!w.imported);
        const int64_t cols = codes->shape[1] * 2;
        CHECK_EQ(w.rows, rows);
        CHECK_EQ(w.cols, cols);
        REQUIRE_EQ(w.enc.n_planes, 2);
        CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_FP4E2M1);
        CHECK_EQ(w.enc.plane[1].dtype, (uint32_t)RAD_E8M0);
        CHECK_EQ(w.enc.plane[1].block[0], (int64_t)1);
        CHECK_EQ(w.enc.plane[1].block[1], (int64_t)32);
        CHECK(rad_enc_valid(&w.enc));
        /* The planes as rad-convert copies them: the release's bytes, bit for bit. */
        std::vector<uint8_t> cp(codes->bytes.size()), sp(scales->bytes.size());
        REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, rows, cp.data(), &why), RAD_OK);
        REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, rows, sp.data(), &why), RAD_OK);
        CHECK(cp == codes->bytes);
        CHECK(sp == scales->bytes);
        /* Decoded through the core: element 2j is the low nibble. */
        std::vector<float> f((size_t)(rows * cols));
        REQUIRE_EQ(ckpt_rows_f32(w, 0, rows, f.data(), &why), RAD_OK);
        int bad = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t k = 0; k < cols; ++k) {
                const uint8_t byte = codes->bytes[(size_t)(r * cols / 2 + k / 2)];
                const float code = rad_fp4e2m1_to_f32((uint8_t)(k % 2 ? byte >> 4 : byte & 15));
                const float sc =
                    std::ldexp(1.0f, (int)scales->bytes[(size_t)(r * cols / 32 + k / 32)] - 127);
                float want = code * sc;
                if (std::memcmp(&f[(size_t)(r * cols + k)], &want, 4) != 0) ++bad;
            }
        CHECK_EQ(bad, 0);
    }
    CkptWeight w;
    REQUIRE_EQ(ckpt_resolve(ck, prog, "sh", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_BF16);
    REQUIRE_EQ(ckpt_resolve(ck, prog, "qs", false, &w, &why), RAD_OK);
    CHECK(w.trivial && rad_enc_is(&w.enc, "plain"));
    CHECK_EQ(w.enc.plane[0].dtype, (uint32_t)RAD_F32);
}

/* What the import refuses: a packed expert with no scale plane, and a scale plane of the wrong
 * shape. A params.json that packs the experts in another format is not imported. */
TEST(a_mistral_packed_expert_without_its_scale_is_refused) {
    const T w1 = mx_codes("layers.1.experts.0.w1.weight", 4, 64, 1);
    T bad_s = mx_scales("layers.1.experts.1.w1.weight_scale", 4, 64, 1);
    bad_s.shape = { 2, 4 };
    const T w1b = mx_codes("layers.1.experts.1.w1.weight", 4, 64, 1);
    Checkpoint ck;
    REQUIRE_EQ(ck.open(write_mistral_native({ w1 }, { w1b, bad_s })), RAD_OK);
    expect_resolve_fail(ck, map("e0", RAD_MAP_COPY, { "layers.1.experts.0.w1.weight" }),
                        "e8m0 plane");
    expect_resolve_fail(ck, map("e1", RAD_MAP_COPY, { "layers.1.experts.1.w1.weight" }),
                        "[N, K/32]");
    std::string p = kNemoChonkParams;
    p.replace(p.find("\"experts_fake_quant\":\"mxfp4\""), 28, "\"experts_fake_quant\":\"nvfp4\"");
    Checkpoint c2;
    REQUIRE_EQ(c2.open(write_mistral_native({ w1 }, { bf16("n.weight", { 4 }, 0) }, p)), RAD_OK);
    CHECK(c2.imports() == Checkpoint::Import::None);
    CHECK(c2.import_refusal().find("nvfp4") != std::string::npos);
}

/* The real release, when it is on this machine ($NEMOCHONK_SRC, the directory holding params.json):
 * one routed expert of the first MoE layer, w1 and w2, read through the checkpoint as rad-convert
 * copies it, is the safetensors bytes at their header offsets, read here with plain file I/O.
 * Lazily mapped: only the two experts' pages are touched. */
TEST(the_mistrallarge5_release_expert_planes_are_its_file_bytes) {
    const char* src = std::getenv("NEMOCHONK_SRC");
    if (!src || !*src) SKIP("NEMOCHONK_SRC is not set (the NemoChonk-Nano release directory)");
    Checkpoint ck;
    REQUIRE_EQ(ck.open(src), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("mistrallarge5"));
    CHECK_EQ(ck.meta().m.n_layers, (int64_t)72);
    CHECK_EQ(ck.meta().m.n_expert, (int64_t)512);
    /* n_ff is the dense FFN (layers.N.ffn.ffn.w1 is [12288, 3072]); the expert width is a key. */
    CHECK_EQ(ck.meta().m.n_ff, (int64_t)12288);
    REQUIRE(ck.meta().get("moe.expert_hidden_dim"));
    CHECK_EQ(std::string(ck.meta().get("moe.expert_hidden_dim")), std::string("4096"));
    REQUIRE(ck.imports() == Checkpoint::Import::MistralMx);
    /* The file holding `name` and its bytes, from the index and the shard header alone. */
    auto file_bytes = [&](const std::string& name) -> std::vector<uint8_t> {
        std::ifstream ix(std::string(src) + "/consolidated.safetensors.index.json");
        std::stringstream ss;
        ss << ix.rdbuf();
        const std::string idx = ss.str();
        const size_t at = idx.find("\"" + name + "\"");
        if (at == std::string::npos) return {};
        const size_t q1 = idx.find('"', idx.find(':', at + name.size() + 2)) + 1;
        const std::string shard = idx.substr(q1, idx.find('"', q1) - q1);
        std::ifstream f(std::string(src) + "/" + shard, std::ios::binary);
        uint64_t n = 0;
        f.read((char*)&n, 8);
        std::string hdr((size_t)n, '\0');
        f.read(hdr.data(), (std::streamsize)n);
        const size_t h = hdr.find("\"" + name + "\"");
        if (h == std::string::npos) return {};
        const size_t o = hdr.find("data_offsets", h);
        unsigned long long b = 0, e = 0;
        if (std::sscanf(hdr.c_str() + hdr.find('[', o), "[%llu,%llu]", &b, &e) != 2) return {};
        std::vector<uint8_t> out((size_t)(e - b));
        f.seekg((std::streamoff)(8 + n + b));
        f.read((char*)out.data(), (std::streamsize)out.size());
        return out;
    };
    for (const char* base : { "layers.5.experts.0.w1", "layers.5.experts.511.w2" }) {
        const std::string wn = std::string(base) + ".weight";
        Program prog;
        prog.name_map.push_back(map("e", RAD_MAP_COPY, { wn.c_str() }));
        CkptWeight w;
        std::string why;
        REQUIRE_EQ(ckpt_resolve(ck, prog, "e", false, &w, &why), RAD_OK);
        REQUIRE(w.trivial);
        CHECK_EQ(enc_name(w.enc), std::string("fp4_e2m1*e8m0[1x32]"));
        const std::vector<uint8_t> codes = file_bytes(wn), scales = file_bytes(wn + "_scale");
        REQUIRE(!codes.empty() && !scales.empty());
        std::vector<uint8_t> cp(codes.size()), sp(scales.size());
        REQUIRE_EQ(ckpt_plane_rows(w, 0, 0, w.rows, cp.data(), &why), RAD_OK);
        REQUIRE_EQ(ckpt_plane_rows(w, 1, 0, w.rows, sp.data(), &why), RAD_OK);
        CHECK(cp == codes);
        CHECK(sp == scales);
    }
}

/* ComfyUI comfy_quant int8_tensorwise (with and without ConvRot grouped regular Hadamard):
 * ckpt_resolve recognises it, refuses raw serving (!trivial && !imported), and ckpt_rows_f32
 * dequantises and un-rotates both whole tensors and RAD_MAP_ROWS slices against explicit
 * Kronecker H_4 matrix multiplication. */
TEST(comfy_quant_int8_convrot_decodes_and_unrotates_whole_and_row_slices) {
    auto kron_h4 = [](int64_t g) {
        std::vector<double> H = { 1.0 };
        int64_t cur = 1;
        static const double h4[4][4] = {
            {  1,  1,  1, -1 }, {  1,  1, -1,  1 },
            {  1, -1,  1,  1 }, { -1,  1,  1,  1 },
        };
        while (cur < g) {
            std::vector<double> nxt((size_t)(cur * 4 * cur * 4), 0.0);
            for (int64_t r = 0; r < cur; ++r)
                for (int64_t c = 0; c < cur; ++c)
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            nxt[(size_t)((r * 4 + i) * (cur * 4) + (c * 4 + j))] =
                                H[(size_t)(r * cur + c)] * h4[i][j] * 0.5;
            H.swap(nxt);
            cur *= 4;
        }
        return H;
    };
    auto u8_str = [](const std::string& name, const std::string& s) {
        T t{ name, "U8", { (int64_t)s.size() }, {} };
        t.bytes.assign(s.begin(), s.end());
        return t;
    };
    auto make_convrot = [&](const std::string& stem, int64_t N, int64_t K, int64_t g,
                            std::vector<float>* ref_out) {
        const std::vector<double> H = g > 0 ? kron_h4(g) : std::vector<double>{};
        std::vector<int8_t> q((size_t)(N * K));
        std::vector<float> sc((size_t)N);
        ref_out->assign((size_t)(N * K), 0.0f);
        for (int64_t r = 0; r < N; ++r) {
            sc[(size_t)r] = 0.02f * (float)(r + 1);
            for (int64_t c = 0; c < K; ++c)
                q[(size_t)(r * K + c)] = (int8_t)(((r * 37 + c * 13) % 201) - 100);
            if (g > 0) {
                for (int64_t b = 0; b < K; b += g)
                    for (int64_t j = 0; j < g; ++j) {
                        double acc = 0.0;
                        for (int64_t i = 0; i < g; ++i)
                            acc += ((double)q[(size_t)(r * K + b + i)] * (double)sc[(size_t)r]) *
                                   H[(size_t)(i * g + j)];
                        (*ref_out)[(size_t)(r * K + b + j)] = (float)acc;
                    }
            } else {
                for (int64_t c = 0; c < K; ++c)
                    (*ref_out)[(size_t)(r * K + c)] = (float)q[(size_t)(r * K + c)] * sc[(size_t)r];
            }
        }
        T tw{ stem + ".weight", "I8", { N, K }, {} };
        tw.bytes.resize((size_t)(N * K));
        std::memcpy(tw.bytes.data(), q.data(), tw.bytes.size());
        T ts{ stem + ".weight_scale", "F32", { N, 1 }, {} };
        ts.bytes.resize((size_t)N * 4);
        std::memcpy(ts.bytes.data(), sc.data(), ts.bytes.size());
        const std::string meta = g > 0
            ? "{\"format\":\"int8_tensorwise\",\"convrot\":true,\"convrot_groupsize\":" +
                  std::to_string(g) + "}"
            : "{\"format\":\"int8_tensorwise\",\"convrot\":false}";
        return std::vector<T>{ std::move(tw), std::move(ts), u8_str(stem + ".comfy_quant", meta) };
    };

    std::vector<float> ref64, ref16, ref_plain;
    std::vector<T> ts;
    for (T& t : make_convrot("a", 6, 128, 64, &ref64)) ts.push_back(std::move(t));
    for (T& t : make_convrot("b", 4, 32, 16, &ref16)) ts.push_back(std::move(t));
    for (T& t : make_convrot("c", 3, 16, 0, &ref_plain)) ts.push_back(std::move(t));
    /* Unsupported format and non-power-of-4 group size must be refused. */
    ts.push_back(T{ "bad_fmt.weight", "I8", { 2, 16 }, std::vector<uint8_t>(32, 1) });
    ts.push_back(T{ "bad_fmt.weight_scale", "F32", { 2, 1 }, std::vector<uint8_t>(8, 0) });
    ts.push_back(u8_str("bad_fmt.comfy_quant", "{\"format\":\"float8_e4m3fn\"}"));
    ts.push_back(T{ "bad_gs.weight", "I8", { 2, 16 }, std::vector<uint8_t>(32, 1) });
    ts.push_back(T{ "bad_gs.weight_scale", "F32", { 2, 1 }, std::vector<uint8_t>(8, 0) });
    ts.push_back(u8_str("bad_gs.comfy_quant",
                        "{\"format\":\"int8_tensorwise\",\"convrot\":true,\"convrot_groupsize\":8}"));

    Checkpoint ck;
    REQUIRE_EQ(open_ck(ck, ts), RAD_OK);

    /* Whole tensor decode (convrot_groupsize=64 and unrotated). */
    for (const auto& tc : std::vector<std::tuple<const char*, const std::vector<float>*, bool>>{
             { "a.weight", &ref64, true }, { "c.weight", &ref_plain, false } }) {
        CkptWeight w;
        std::string why;
        REQUIRE_EQ(resolve_one(ck, "w", std::get<0>(tc), &w, &why), RAD_OK);
        CHECK(!w.trivial && !w.imported);
        CHECK_EQ(has(w.why, "convrot"), std::get<2>(tc));
        std::vector<float> got((size_t)(w.rows * w.cols));
        REQUIRE_EQ(ckpt_rows_f32(w, 0, w.rows, got.data(), &why), RAD_OK);
        const auto& ref = *std::get<1>(tc);
        REQUIRE_EQ(got.size(), ref.size());
        for (size_t i = 0; i < got.size(); ++i)
            CHECK(std::fabs(got[i] - ref[i]) < 1e-4f);
    }

    /* Row-sliced decode (RAD_MAP_ROWS, as adaln_proj splits 3 modalities). */
    RadNameMap rm{};
    rm.declared = "slice";
    rm.mode = RAD_MAP_ROWS;
    rm.n_src = 1;
    rm.src[0] = "b.weight";
    rm.src_index[0] = 1;
    rm.src_rows[0] = 2;
    CkptWeight sw;
    std::string why;
    REQUIRE_EQ(resolve_one(ck, rm, &sw, &why), RAD_OK);
    CHECK(!sw.trivial && !sw.imported);
    CHECK_EQ(sw.rows, (int64_t)2);
    std::vector<float> sgot((size_t)(2 * 32));
    REQUIRE_EQ(ckpt_rows_f32(sw, 0, 2, sgot.data(), &why), RAD_OK);
    for (int64_t i = 0; i < 2 * 32; ++i)
        CHECK(std::fabs(sgot[(size_t)i] - ref16[(size_t)(32 + i)]) < 1e-4f);

    expect_resolve_fail(ck, map("bf", RAD_MAP_COPY, { "bad_fmt.weight" }), "float8_e4m3fn",
                        RAD_E_UNSUPPORTED);
    expect_resolve_fail(ck, map("bg", RAD_MAP_COPY, { "bad_gs.weight" }), "power of 4",
                        RAD_E_FORMAT);
}

/* Overlaying a ComfyUI MiniMax-H3 single-file denoiser via add_file detects the ComfyUI layout,
 * prefix, and curve-form adaln_t_table dimensions in metadata. */
TEST(minimaxh3_comfyui_add_sets_layout_and_curve_metadata) {
    const std::string dir = fresh_dir();
    write_file(dir + "/model_index.json",
               "{\"_class_name\":\"MiniMaxH3ModularPipeline\"}");
    for (const char* sub : { "text_encoder", "transformer", "vae", "audio_vae",
                             "scheduler", "audio_scheduler" })
        REQUIRE(std::filesystem::create_directory(dir + "/" + sub));
    write_file(dir + "/text_encoder/config.json",
               "{\"model_type\":\"qwen3_vl\",\"text_config\":{\"hidden_size\":256,"
               "\"num_hidden_layers\":51,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
               "\"head_dim\":128,\"intermediate_size\":256,\"vocab_size\":256}}");
    write_shard(dir + "/text_encoder/model.safetensors", { bf16("x", { 2, 2 }, 0) });
    write_file(dir + "/transformer/config.json",
               "{\"num_layers\":1,\"hidden_size\":256,\"time_embed_dim\":2688}");
    write_shard(dir + "/transformer/diffusion_pytorch_model.safetensors",
                { bf16("context_embedder.weight", { 4, 4 }, 0) });
    write_file(dir + "/vae/config.json", "{\"latent_channels\":24}");
    write_shard(dir + "/vae/diffusion_pytorch_model.safetensors", { bf16("v", { 2, 2 }, 0) });
    write_file(dir + "/audio_vae/config.json", "{\"latent_channels\":32}");
    write_shard(dir + "/audio_vae/diffusion_pytorch_model.safetensors", { bf16("a", { 2, 2 }, 0) });
    write_file(dir + "/scheduler/scheduler_config.json", "{\"shift\":12.0}");
    write_file(dir + "/audio_scheduler/scheduler_config.json", "{\"shift\":3.0}");

    const std::string comfy = dir + "/singularity_pruned.safetensors";
    write_shard(comfy, {
        bf16("model.diffusion_model.condition_proj.weight", { 4, 4 }, 1),
        bf16("model.diffusion_model.blocks.0.attn.qkv_proj.weight", { 12, 4 }, 2),
        bf16("model.diffusion_model.video_patch_proj.weight", { 4, 4 }, 3),
        T{ "model.diffusion_model.adaln_t_table", "F32", { 1025, 8 },
           std::vector<uint8_t>(1025 * 8 * 4, 0) },
    });

    Checkpoint ck;
    REQUIRE_EQ(ck.open(dir), RAD_OK);
    CHECK_EQ(ck.meta().arch, std::string("minimaxh3"));
    CHECK(ck.meta().get("minimaxh3.transformer_layout") == nullptr);
    REQUIRE_EQ(ck.add_file(comfy), RAD_OK);
    REQUIRE(ck.meta().get("minimaxh3.transformer_layout") != nullptr);
    CHECK_EQ(std::string(ck.meta().get("minimaxh3.transformer_layout")), std::string("comfy"));
    CHECK_EQ(std::string(ck.meta().get("minimaxh3.transformer_prefix")),
             std::string("model.diffusion_model."));
    CHECK_EQ(std::string(ck.meta().get("transformer.adaln_curve_grid")), std::string("1025"));
    CHECK_EQ(std::string(ck.meta().get("transformer.time_embed_dim")), std::string("8"));
}

/* Kandinsky ImageSR 2.0 Flash: nested flash_layout flattens into transformer.flash_layout,
 * finish_kandinsky_sr folds scaling into in_layer, builds out_layer.mod_table and rope_pos,
 * validates bridge.weight / bridge_bias, and refuses a Flash bundle missing the bridge. */
TEST(kandinsky_imagesr_flash_finishes_and_validates_bridge) {
    auto mk_flash = [&](bool with_bridge) {
        const std::string dir = fresh_dir();
        std::filesystem::create_directories(dir + "/transformer");
        std::filesystem::create_directories(dir + "/vae");
        write_file(dir + "/model_index.json",
                   "{\"_class_name\":\"KandinskyImageSRPipeline\","
                   "\"transformer\":[\"kandinsky_image_sr\",\"KandinskyImageSRBakedTransformer3DModel\"],"
                   "\"vae\":[\"diffusers\",\"AutoencoderKL\"]}");
        write_file(dir + "/vae/config.json",
                   "{\"_class_name\":\"AutoencoderKL\",\"scaling_factor\":0.5,"
                   "\"latent_channels\":4}");
        write_file(dir + "/transformer/config.json",
                   "{\"_class_name\":\"KandinskyImageSRBakedTransformer3DModel\","
                   "\"model_dim\":128,\"ff_dim\":256,\"in_visual_dim\":4,\"out_visual_dim\":4,"
                   "\"num_visual_blocks\":2,\"baked_latent_size\":4,\"patch_size\":[1,2,2],"
                   "\"time_dim\":8,\"visual_cond\":false,\"baked_visual_modulation\":true,"
                   "\"axes_dims\":[32,48,48],\"baked_timesteps\":[0.15,0.244],"
                   "\"flash_layout\":[[1,128],[2,256]]}");
        std::vector<T> ts = {
            bf16("visual_embeddings.in_layer.weight", { 128, 16 }, 1.0f),
            bf16("time_embed_table", { 2, 8 }, 0.25f),
            bf16("out_layer.modulation.out_layer.weight", { 256, 8 }, 0.5f),
            bf16("out_layer.modulation.out_layer.bias", { 256 }, 0.0f),
        };
        if (with_bridge) {
            ts.push_back(bf16("bridge.weight", { 128, 128 }, 0.0f));
            ts.push_back(bf16("bridge_bias", { 128 }, 0.0f));
        }
        write_shard(dir + "/transformer/diffusion_pytorch_model.safetensors", ts);
        return dir;
    };
    {
        Checkpoint ck;
        REQUIRE_EQ(ck.open(mk_flash(/*with_bridge=*/true)), RAD_OK);
        CHECK_EQ(ck.meta().arch, std::string("kandinskyimagesr"));
        REQUIRE(ck.meta().get("transformer.flash_layout"));
        CHECK_EQ(std::string(ck.meta().get("transformer.flash_layout")),
                 std::string("1 128 2 256"));
        CHECK(ck.find("transformer.out_layer.mod_table") != nullptr);
        CHECK(ck.find("transformer.rope_pos") != nullptr);
        CHECK(ck.find("transformer.bridge.weight") != nullptr);
        CHECK(ck.find("transformer.bridge_bias") != nullptr);
    }
    {
        Checkpoint ck;
        CHECK_EQ(ck.open(mk_flash(/*with_bridge=*/false)), RAD_E_FORMAT);
    }
}
