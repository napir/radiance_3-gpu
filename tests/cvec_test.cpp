/* cvec_test.cpp -- the control vector's loader (core/cvec.h).
 *
 * The vector is the published package's format: a GGUF `controlvector` with one unit f32
 * `direction.<l>` per layer and three metadata keys. These cases write such a file, then check
 * both what the loader accepts and, just as important, what it refuses: a vector from another
 * architecture, one of the wrong width, and a layer range with a gap must stop startup rather than
 * steer a model along a direction that does not describe its residual stream.
 *
 * The compatibility question the port turns on is answered here rather than assumed: the file's
 * directions are 2560 wide and a Flash-Next container's stream is 2560, and the file states
 * `qwen4exp` as its architecture hint.
 */
#include "rad_test.h"
#include "gguf_writer.h"

#include "cvec.h"
#include "rad_core.h"
#include "sched/advance_impl.h"
#include "sched/derive.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace {

/* A minimal GGUF writer, just enough for a control vector: the header, a string/int KV table, one
 * tensor per direction (F32, or F16/BF16 when T::h carries the half-width storage), and the data
 * blob at the file's alignment. */
struct GgufWriter {
    /* `k` > 1 writes the tensor as [n, k] (k directions of n). A non-empty `h` stores the tensor
     * half-width instead of from `data`, as ggml type `type` (1 F16, 2 BF16). */
    struct T { std::string name; std::vector<float> data; int64_t k = 1;
               int type = 0; std::vector<uint16_t> h; };
    std::vector<std::pair<std::string, std::string>> strs;
    std::vector<std::pair<std::string, int32_t>> ints;
    std::vector<ggufw::GKv> kvs;   /* any other key, in its own GGUF type */
    std::vector<T> tensors;

    void write(const std::string& path, uint64_t alignment = 32) const {
        std::vector<ggufw::GKv> kvs = this->kvs;
        for (const auto& [k, v] : strs) kvs.push_back({ k, 8, 0.0, { v } });
        for (const auto& [k, v] : ints) kvs.push_back({ k, 5, (double)v, {} });
        kvs.push_back({ "general.alignment", 4, (double)alignment, {} });
        std::vector<ggufw::GTensor> ts;
        for (const T& t : tensors) {
            std::vector<uint8_t> bytes;
            size_t elems = t.data.size();
            if (!t.h.empty()) {
                elems = t.h.size();
                bytes.resize(elems * 2);
                if (!bytes.empty()) std::memcpy(bytes.data(), t.h.data(), bytes.size());
            } else {
                bytes.resize(elems * 4);
                if (!bytes.empty()) std::memcpy(bytes.data(), t.data.data(), bytes.size());
            }
            std::vector<uint64_t> ne = t.k > 1
                ? std::vector<uint64_t>{ elems / (uint64_t) t.k, (uint64_t) t.k }
                : std::vector<uint64_t>{ elems };
            ts.push_back({ t.name, t.h.empty() ? 0u : (uint32_t) t.type, std::move(ne),
                           std::move(bytes) });
        }
        ggufw::write_gguf(path, kvs, ts, alignment);
    }
};

/* A vector with the published package's shape: `layers` directions of `n` values, each a unit
 * vector, plus the metadata its header carries. */
GgufWriter make_vector(int64_t n, int layers, const char* arch = "controlvector",
                       const char* hint = "qwen4exp") {
    GgufWriter w;
    w.strs.push_back({ "general.architecture", arch });
    w.strs.push_back({ "controlvector.model_hint", hint });
    w.ints.push_back({ "controlvector.layer_count", (int32_t) layers });
    for (int l = 1; l <= layers; ++l) {
        std::vector<float> d((size_t) n);
        for (int64_t i = 0; i < n; ++i) d[(size_t) i] = (float) std::sin(0.001 * (double) (l + 1) *
                                                                       (double) i + 0.1 * l);
        double ss = 0.0;
        for (float v : d) ss += (double) v * v;
        const float inv = (float) (1.0 / std::sqrt(ss));
        for (float& v : d) v *= inv;
        w.tensors.push_back({ "direction." + std::to_string(l), std::move(d) });
    }
    return w;
}

/* IEEE half bits for v = k/1024, |k| <= 1023. Every such value is exactly representable
 * (magnitudes in [2^-10, 1), or zero), and these bits are written from the exponent/mantissa
 * definition -- not from rad_f32_to_f16() -- because a test must not lean on the very
 * conversion it checks. */
uint16_t half_of_1024ths(int64_t k) {
    if (k == 0) return 0;
    const uint16_t s = k < 0 ? 0x8000u : 0u;
    const uint64_t a = k < 0 ? (uint64_t) (-k) : (uint64_t) k;
    int p = 0;                                        /* a's msb position: a < 2^(p+1) */
    while ((a >> (p + 1)) != 0) ++p;
    const uint64_t mant = (a - (1ull << p)) << (10 - p);
    return (uint16_t) (s | ((uint32_t) (p + 5) << 10) | (uint32_t) mant);
}

/* A package with `layers` rows of n*k values in [0,1), every one exactly k/1024 -- exact in f32
 * and in f16, so an f32 file and an f16 file of the same rows hold identical values and their
 * loads must agree bit for bit, with no tolerance anywhere. */
GgufWriter rows_vector(int64_t n, int layers, int64_t k = 1) {
    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.ints.push_back({ "controlvector.layer_count", (int32_t) layers });
    for (int l = 1; l <= layers; ++l) {
        std::vector<float> d((size_t) (n * k));
        for (size_t i = 0; i < d.size(); ++i)
            d[i] = (float) ((int64_t) ((i * 7 + (size_t) l * 13) % 1024) - 512) / 1024.0f;
        w.tensors.push_back({ "direction." + std::to_string(l), std::move(d), k });
    }
    return w;
}

/* The same package stored half-width. type 1 (F16) keeps every value exactly; type 2 (BF16)
 * writes arbitrary bits -- such a file must be refused before its contents are read. */
GgufWriter to_half_storage(const GgufWriter& w, int type) {
    GgufWriter o = w;
    for (auto& t : o.tensors) {
        t.h.resize(t.data.size());
        for (size_t i = 0; i < t.data.size(); ++i) {
            t.h[i] = type == 1
                ? half_of_1024ths((int64_t) std::llround(t.data[i] * 1024.0))
                : (uint16_t) (0x3c00u | (i & 0x3ffu));
        }
        t.type = type;
    }
    return o;
}

/* A GLP version 3 file for the `hc_fold_pre_engram` site, keyed as captain-vector writes one:
 * make_vector's unit rows, the glp.* keys typed as the published DeepSeek-V4.1 file has them. */
GgufWriter glp_vector(int64_t n, int layers, float alpha = 1.0f) {
    GgufWriter w = make_vector(n, layers, "controlvector", "dsv41-flash-1214");
    w.strs.push_back({ "glp.mode", "project" });
    w.strs.push_back({ "glp.hook_point", "hc_fold_pre_engram" });
    w.strs.push_back({ "glp.derived_at", "hc_fold_pre_engram" });
    w.kvs.push_back({ "glp.spec_version", 4, 3 });
    w.kvs.push_back({ "glp.rank", 4, 1 });
    w.kvs.push_back({ "glp.alpha_default", 6, (double) alpha });
    return w;
}

struct Loaded {
    rad::ControlVector cv;
    std::string err;
    int rc = 0;
};

/* A vector file, optionally with the package's JSON beside it (which is where the operation's
 * parameters live: there is no flag for them). */
Loaded load(const GgufWriter& w, int64_t n_embd, int64_t model_layers, const std::string& leaf,
            const std::string& json = std::string(), const std::string& arch = "qwen4exp") {
    const std::string path = radtest::tmp_path(leaf);
    w.write(path);
    if (!json.empty()) {
        const std::string side = path.substr(0, path.find_last_of('.')) + ".json";
        std::ofstream f(side, std::ios::binary | std::ios::trunc);
        f << json;
    }
    Loaded out;
    out.rc = rad::control_vector_load(path, arch, n_embd, model_layers, &out.cv, &out.err);
    return out;
}

}  // namespace

TEST(the_published_shape_loads_and_is_normalised) {
    /* 47 directions of 2560 for a 48-layer model with the published package's JSON beside it:
     * its range, 4..44, steers. */
    const char* kPublished = R"({"mode":"project","scale":1.0,"layer_range":[4,44]})";
    const Loaded f = load(make_vector(2560, 47), 2560, 48, "flash-next.gguf", kPublished);
    CHECK_OK(f.rc);
    CHECK_EQ(f.cv.n_embd, (int64_t) 2560);
    CHECK_EQ(f.cv.first, 4);
    CHECK_EQ(f.cv.last, 44);
    /* Indexed by layer, so row 0 exists (the format has no direction for it) and 47 rows follow. */
    CHECK_EQ(f.cv.n_layers, (int64_t) 48);
    CHECK_EQ(f.cv.n_dirs, (int64_t) 47);

    for (int l = 1; l <= 47; ++l) {
        double ss = 0.0;
        for (int64_t i = 0; i < 2560; ++i)
            ss += (double) f.cv.dir[(size_t) (l * 2560 + i)] *
                  (double) f.cv.dir[(size_t) (l * 2560 + i)];
        CHECK_NEAR(std::sqrt(ss), 1.0, 1e-5);
        /* Unit rows, so the stored norm -- what llama.cpp keeps as `scales[il]` -- is 1 where the
         * range steers, and 0 outside it: the plugin declares an op exactly where it is nonzero. */
        CHECK_NEAR(f.cv.scales[(size_t) l], (l >= 4 && l <= 44) ? 1.0f : 0.0f, 1e-5);
    }
    /* Outside the range nothing is steered: no op, and the scale says so too. */
    CHECK_EQ(f.cv.covers(3), false);
    CHECK_EQ(f.cv.covers(4), true);
    CHECK_EQ(f.cv.covers(44), true);
    CHECK_EQ(f.cv.covers(45), false);

    /* The cache partition: nonzero with a vector loaded, and stable across loads of one file. */
    const Loaded again = load(make_vector(2560, 47), 2560, 48, "flash-next-2.gguf", kPublished);
    CHECK_OK(again.rc);
    CHECK(rad::control_vector_salt(f.cv) != 0);
    CHECK_EQ(rad::control_vector_salt(f.cv), rad::control_vector_salt(again.cv));
}

TEST(a_vector_for_another_architecture_is_refused) {
    /* A direction inferred from another model's residual basis is noise here. The hint is the one
     * place the file names its architecture, so it is checked when present. */
    const Loaded l = load(make_vector(2560, 47, "controlvector", "gemma4"), 2560, 48,
                          "wrong-arch.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("gemma4") != std::string::npos);
}

/* As load(), by a plugin that applies GLP's fold site under the name "dsv41"
 * (RadArchProbe::control_vector_glp). */
static Loaded glp_load(const GgufWriter& w, const std::string& leaf, const std::string& json = std::string(),
                       const char* model = nullptr) {
    const std::string path = radtest::tmp_path(leaf);
    w.write(path);
    const std::string side = path.substr(0, path.find_last_of('.')) + ".json";
    std::remove(side.c_str());
    if (!json.empty()) {
        std::ofstream f(side, std::ios::binary | std::ios::trunc);
        f << json;
    }
    Loaded out;
    out.rc = rad::control_vector_load(path, "deepseek41", 64, 8, &out.cv, &out.err, {}, "dsv41",
                                      model);
    return out;
}

TEST(a_glp_fold_site_file_loads_as_stored_at_its_own_alpha) {
    /* GLP forbids folding alpha into the data: each row is kept bit for bit and every layer's
     * scale is the file's alpha (glp.alpha_default), or the package JSON's scale when it states
     * one. Alpha 0 loads and steers nothing (every scale 0), which the format requires to be the
     * unsteered model. The hint names the model in GLP's words ("dsv41-..."). glp.content_sha256
     * only describes the file and is not read, so any value loads. */
    const GgufWriter w = glp_vector(64, 7, 3.5f);
    const Loaded l = glp_load(w, "glp-ok.gguf");
    CHECK_OK(l.rc);
    CHECK_EQ(l.cv.first, 1);
    CHECK_EQ(l.cv.last, 7);
    for (int i = 1; i <= 7; ++i) {
        CHECK_EQ(l.cv.scales[(size_t) i], 3.5f);
        CHECK(std::memcmp(&l.cv.dir[(size_t) i * 64], w.tensors[(size_t) i - 1].data.data(),
                          64 * sizeof (float)) == 0);
    }
    CHECK_EQ(l.cv.scales[0], 0.0f);
    const Loaded j = glp_load(w, "glp-json.gguf", R"({"scale": 1.25, "layer_range": [2, 5]})");
    CHECK_OK(j.rc);
    CHECK_EQ(j.cv.scales[2], 1.25f);
    CHECK_EQ(j.cv.scales[6], 0.0f);
    const Loaded z = glp_load(glp_vector(64, 7, 0.0f), "glp-zero.gguf");
    CHECK_OK(z.rc);
    for (float s : z.cv.scales) CHECK_EQ(s, 0.0f);
    GgufWriter hashed = glp_vector(64, 7);
    hashed.strs.push_back({ "glp.content_sha256", std::string(64, '0') });
    const Loaded h = glp_load(hashed, "glp-sha.gguf");
    CHECK_OK(h.rc);
    CHECK_EQ(h.cv.scales[7], 1.0f);
}

TEST(a_glp_file_derived_on_another_checkpoint_loads_with_a_warning_naming_both) {
    /* glp.base_model pins the checkpoint the directions were derived on. A model's name carries no
     * revision, so another model's name warns (with the file's revision) rather than refuses; a
     * name one contains the other's letters and digits of does not warn, and neither does a name
     * that is only the arch id, which is all a .rad reports. */
    GgufWriter w = glp_vector(64, 7);
    w.strs.push_back({ "glp.base_model", "deepseek-ai/DeepSeek-V4.1-Flash-1017" });
    w.strs.push_back({ "glp.base_revision", "0123abcd" });
    Loaded l;
    const std::string other = stderr_of([&] {
        l = glp_load(w, "glp-base.gguf", std::string(), "DeepSeek-V4.1-Flash-1214");
    });
    CHECK_OK(l.rc);
    CHECK(other.find("derived on deepseek-ai/DeepSeek-V4.1-Flash-1017 at 0123abcd, and this "
                     "model is 'DeepSeek-V4.1-Flash-1214'") != std::string::npos);
    for (const char* same : { "deepseek-v4.1-flash-1017", "DeepSeek-V4.1-Flash-1017-IQ2_XXS",
                              "DeepSeek-V4.1-Flash" }) {
        const std::string quiet = stderr_of([&] {
            l = glp_load(w, "glp-base.gguf", std::string(), same);
        });
        CHECK_OK(l.rc);
        CHECK(quiet.find("derived on") == std::string::npos);
    }
    GgufWriter r = glp_vector(64, 7);
    r.strs.push_back({ "glp.base_model", "deepseek-ai/DeepSeek-V4.1-Flash-1214" });
    const std::string rad = stderr_of([&] {
        l = glp_load(r, "glp-base-rad.gguf", std::string(), "deepseek41");
    });
    CHECK_OK(l.rc);
    CHECK(rad.find("derived on") == std::string::npos);
}

TEST(a_glp_plugin_refuses_every_file_it_cannot_apply_as_written) {
    /* A fold-site plugin applies one operation; any file that asks for another -- a plain
     * llama.cpp vector, another hook, mode or version, rank 2, the scale and clamp keys of other
     * versions, f16 rows, a row that is not unit, direction.0, another model, a negative alpha,
     * a rank-k row name (direction.<N>.<j>) with no glp.rank -- is refused with the reason rather
     * than applied differently. */
    const auto with_str = [](const char* k, const char* v) {
        GgufWriter w = glp_vector(64, 7);
        for (auto& s : w.strs) if (s.first == k) s.second = v;
        return w;
    };
    const auto with_num = [](const char* k, uint32_t type, double v) {
        GgufWriter w = glp_vector(64, 7);
        bool found = false;
        for (auto& e : w.kvs) if (e.key == k) { e.type = type; e.num = v; found = true; }
        if (!found) w.kvs.push_back({ k, type, v });
        return w;
    };
    struct Case { const char* leaf; GgufWriter w; const char* why; std::string json = {}; };
    std::vector<Case> cases;
    cases.push_back({ "glp-plain.gguf", make_vector(64, 7, "controlvector", "deepseek41"),
                      "hc_fold_pre_engram" });
    cases.push_back({ "glp-hook.gguf", with_str("glp.hook_point", "residual_stream_post_layer"),
                      "residual_stream_post_layer" });
    cases.push_back({ "glp-mode.gguf", with_str("glp.mode", "add"), "glp.mode" });
    cases.push_back({ "glp-v2.gguf", with_num("glp.spec_version", 4, 2), "spec_version" });
    cases.push_back({ "glp-v4.gguf", with_num("glp.spec_version", 4, 4), "spec_version" });
    cases.push_back({ "glp-rank.gguf", with_num("glp.rank", 4, 2), "glp.rank" });
    cases.push_back({ "glp-lsc.gguf", with_num("glp.layer_scales", 6, 1.0), "glp.layer_scales" });
    cases.push_back({ "glp-clamp.gguf", with_num("glp.clamp_tau", 6, 0.5), "glp.clamp_tau" });
    cases.push_back({ "glp-neg.gguf", with_num("glp.alpha_default", 6, -1.0), "alpha" });
    cases.push_back({ "glp-hint.gguf", with_str("controlvector.model_hint", "qwen4exp"), "qwen4exp" });
    cases.push_back({ "glp-jmode.gguf", glp_vector(64, 7), "projects", R"({"mode": "add"})" });
    GgufWriter f16 = glp_vector(64, 7);
    for (auto& t : f16.tensors) {
        t.h.assign(t.data.size(), 0x2c00u);
        t.type = 1;
    }
    cases.push_back({ "glp-f16.gguf", f16, "F32" });
    GgufWriter long_row = glp_vector(64, 7);
    for (float& v : long_row.tensors[2].data) v *= 1.001f;
    cases.push_back({ "glp-norm.gguf", long_row, "unit" });
    GgufWriter zero = glp_vector(64, 7);
    zero.tensors.push_back({ "direction.0", zero.tensors[0].data });
    cases.push_back({ "glp-dir0.gguf", zero, "direction.0" });
    GgufWriter rank_k = glp_vector(64, 7);
    rank_k.kvs.erase(std::remove_if(rank_k.kvs.begin(), rank_k.kvs.end(),
                                    [](const auto& e) { return e.key == std::string("glp.rank"); }),
                     rank_k.kvs.end());
    rank_k.tensors.push_back({ "direction.3.1", rank_k.tensors[0].data });
    cases.push_back({ "glp-rank-name.gguf", rank_k, "direction.3.1' does not end in a layer number" });
    for (const Case& c : cases) {
        const Loaded l = glp_load(c.w, c.leaf, c.json);
        CHECK(l.rc < 0);
        if (l.err.find(c.why) == std::string::npos)
            std::fprintf(stderr, "    %s: '%s' does not name %s\n", c.leaf, l.err.c_str(), c.why);
        CHECK(l.err.find(c.why) != std::string::npos);
    }
}

TEST(a_vector_of_the_wrong_width_is_refused) {
    /* 2048-wide directions in a 2560-wide model: the kernel would read past the row. */
    const Loaded l = load(make_vector(2048, 47), 2560, 48, "wrong-width.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("2560") != std::string::npos);
}

TEST(f16_direction_rows_load_exactly_as_the_f32_file_of_the_same_values) {
    /* The published package's rows stored f16 instead of f32. Both files hold identical values
     * (every row value is k/1024, exact in f16), so the loads must be bit-identical: the f16
     * file is exactly as faithful as its own storage, no less. This is the whole contract of
     * the f16 payload. */
    const GgufWriter f32w = rows_vector(640, 6);
    const Loaded a = load(f32w, 640, 7, "twin-f32.gguf");
    const Loaded b = load(to_half_storage(f32w, 1), 640, 7, "twin-f16.gguf");
    CHECK_OK(a.rc);
    CHECK_OK(b.rc);
    CHECK_EQ(b.cv.n_dirs, a.cv.n_dirs);
    CHECK_EQ(b.cv.rank, a.cv.rank);
    CHECK(b.cv.dir.size() == a.cv.dir.size());
    CHECK(std::memcmp(b.cv.dir.data(), a.cv.dir.data(), b.cv.dir.size() * sizeof (float)) == 0);
    CHECK(std::memcmp(b.cv.scales.data(), a.cv.scales.data(),
                      b.cv.scales.size() * sizeof (float)) == 0);
    /* And the rows are the values themselves, so the normalised rows carry unit length. */
    for (int l = 1; l <= 6; ++l) {
        double ss = 0.0;
        for (int64_t i = 0; i < 640; ++i)
            ss += (double) b.cv.dir[(size_t) (l * 640 + i)] *
                  (double) b.cv.dir[(size_t) (l * 640 + i)];
        CHECK_NEAR(std::sqrt(ss), 1.0, 1e-5);
    }
}

TEST(f16_per_stream_rows_load_exactly_as_the_f32_file_of_the_same_values) {
    /* The same through the per-stream loader: [n, 2] rows, the shape every recent package
     * (hy4, ernie) ships. */
    const GgufWriter f32w = rows_vector(512, 5, 2);
    const Loaded a = load(f32w, 512, 6, "twin2d-f32.gguf");
    const Loaded b = load(to_half_storage(f32w, 1), 512, 6, "twin2d-f16.gguf");
    CHECK_OK(a.rc);
    CHECK_OK(b.rc);
    CHECK_EQ(b.cv.rank, (int64_t) 2);
    CHECK_EQ(b.cv.rank, a.cv.rank);
    CHECK(b.cv.dir.size() == a.cv.dir.size());
    CHECK(std::memcmp(b.cv.dir.data(), a.cv.dir.data(), b.cv.dir.size() * sizeof (float)) == 0);
    CHECK(std::memcmp(b.cv.scales.data(), a.cv.scales.data(),
                      b.cv.scales.size() * sizeof (float)) == 0);
}

TEST(a_direction_stored_in_another_16_bit_format_is_refused) {
    /* bf16 is the other 16-bit kind a GGUF carries, and the one a caller might mistake for f16.
     * Directions accept f32 and f16 and nothing else, in both shapes -- a misread basis or
     * exponent layout would steer the model with noise. */
    const Loaded one_d = load(to_half_storage(rows_vector(640, 2), 2), 640, 3, "bf16-1d.gguf");
    CHECK(one_d.rc < 0);
    CHECK(one_d.err.find("neither F32 nor F16") != std::string::npos);
    const Loaded two_d = load(to_half_storage(rows_vector(512, 2, 2), 2), 512, 3, "bf16-2d.gguf");
    CHECK(two_d.rc < 0);
    CHECK(two_d.err.find("F32 or F16") != std::string::npos);
}

TEST(a_layer_range_with_a_gap_is_refused) {
    /* A vector with no direction for layer 30 while the range covers it would serve a model that
     * is silently unsteered on that layer -- a different model from the one the file describes. */
    GgufWriter w = make_vector(2560, 47);
    std::vector<GgufWriter::T> kept;
    for (auto& t : w.tensors)
        if (t.name != "direction.30") kept.push_back(t);
    w.tensors = std::move(kept);
    const Loaded l = load(w, 2560, 48, "gap.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("30") != std::string::npos);
}

TEST(not_a_control_vector_is_refused) {
    const Loaded l = load(make_vector(2560, 47, "qwen4exp", "qwen4exp"), 2560, 48,
                          "wrong-kind.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("controlvector") != std::string::npos);
}

/* The operation's parameters come from the package's own JSON, not a command line. A JSON that
 * states a range or scale is honoured; without one every direction the file carries steers at
 * scale 1; one that names another mode, or is not JSON, is refused by name. */
TEST(the_packages_json_sets_the_range_and_scale) {
    const Loaded a = load(make_vector(2560, 47), 2560, 48, "json-range.gguf",
                          R"({"mode":"project","scale":0.5,"layer_range":[8,20]})");
    CHECK_OK(a.rc);
    CHECK_EQ(a.cv.first, 8);
    CHECK_EQ(a.cv.last, 20);
    CHECK_NEAR(a.cv.scales[(size_t) 8], 0.5f, 1e-5);
    CHECK_EQ(a.cv.covers(7), false);
    CHECK_EQ(a.cv.covers(21), false);
    CHECK_EQ(a.cv.scales[(size_t) 7], 0.0f);
    CHECK_EQ(a.cv.scales[(size_t) 21], 0.0f);

    /* Additive mode loads with its range and scale; an unknown mode is refused. */
    const Loaded b = load(make_vector(2560, 47), 2560, 48, "json-add.gguf",
                          R"({"mode":"add","scale":0.1,"layer_range":[16,32]})");
    CHECK_OK(b.rc);
    CHECK(b.cv.mode == rad::CvecMode::Add);
    CHECK_EQ(b.cv.first, 16);
    CHECK_EQ(b.cv.last, 32);
    CHECK_NEAR(b.cv.scales[(size_t) 16], 0.1f, 1e-5);

    const Loaded u = load(make_vector(2560, 47), 2560, 48, "json-badmode.gguf",
                          R"({"mode":"rotate","scale":0.1,"layer_range":[16,32]})");
    CHECK(u.rc < 0);
    CHECK(u.err.find("'rotate'") != std::string::npos);

    /* Not JSON. */
    const Loaded c = load(make_vector(2560, 47), 2560, 48, "json-broken.gguf", "{ not json");
    CHECK(c.rc < 0);
    CHECK(c.err.find("json-broken.json") != std::string::npos);

    /* No JSON: every direction the file carries, 1..47, at scale 1. No model's layer count picks
     * a range. */
    const Loaded d = load(make_vector(2560, 47), 2560, 48, "json-none.gguf");
    CHECK_OK(d.rc);
    CHECK_EQ(d.cv.first, 1);
    CHECK_EQ(d.cv.last, 47);
    CHECK_NEAR(d.cv.scales[(size_t) 1], 1.0f, 1e-5);
    CHECK_NEAR(d.cv.scales[(size_t) 47], 1.0f, 1e-5);
}

TEST(a_unit_vector_gives_scale_one_at_every_steered_layer) {
    const std::string path = radtest::tmp_path("scaled.gguf");
    make_vector(2560, 47).write(path);
    rad::ControlVector cv;
    std::string why;
    CHECK_OK(rad::control_vector_load(path, "qwen4exp", 2560, 48, &cv, &why));
    CHECK_NEAR(cv.scales[(size_t) 4], 1.0f, 1e-5);
    CHECK_NEAR(cv.scales[(size_t) 44], 1.0f, 1e-5);
}

/* Discovery is the branch's policy -- a file beside the model makes the capability available -- so
 * the order it searches in is part of the contract: the container's sidecar, then its directory,
 * then each `$RADIANCE_HOME/vectors`, with an empty file skipped rather than reported as found. */
TEST(discovery_finds_the_sidecar_then_the_directory_then_the_home) {
    const std::string dir   = radtest::tmpdir();
    const std::string model = dir + "/model.gguf";
    const std::string home  = dir + "/home";
    const std::string hvec  = home + "/vectors/qwen4exp-2560-48-control-vector.gguf";
    std::string found, tried;

    /* Nothing anywhere: no answer, and the candidates are named for the log line. */
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried, 2560, 48));
    CHECK(found.empty());
    CHECK(tried.find(dir + "/model.control-vector.gguf") != std::string::npos);

    /* A home's vectors/ entry is the last candidate, and an empty file there is not a vector (the
     * loader would refuse it), so discovery keeps looking rather than reporting it. */
    std::filesystem::create_directories(home + "/vectors");
    std::ofstream(hvec, std::ios::binary).close();
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried, 2560, 48));
    CHECK(found.empty());
    make_vector(2560, 48).write(hvec);
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried, 2560, 48));
    CHECK_EQ(found, hvec);

    /* The container's directory beats every home; the sidecar beats the directory. */
    make_vector(2560, 48).write(dir + "/control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried, 2560, 48));
    CHECK_EQ(found, dir + "/control-vector.gguf");
    make_vector(2560, 48).write(dir + "/model.control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried, 2560, 48));
    CHECK_EQ(found, dir + "/model.control-vector.gguf");

    /* Homes separated by `:` are searched in order: one without a vector defers to the next. */
    const std::string dir2 = dir + "/two";
    std::filesystem::create_directories(dir2 + "/vectors");
    make_vector(2560, 48).write(dir2 + "/vectors/qwen4exp-2560-48-control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(dir2 + "/m.gguf", "qwen4exp", dir + "/none:" + dir2,
                                          &found, &tried, 2560, 48));
    CHECK_EQ(found, dir2 + "/vectors/qwen4exp-2560-48-control-vector.gguf");
}

/* The shipped home is keyed by the model's structural identity — architecture, width, depth —
 * exactly as the engine read them from the container header. The architecture ALONE could not
 * key it: qwen4exp ships models 2560 and 2048 wide, and one arch-named file can only be one
 * of theirs — which is how a 2560-wide Flash-Next projection came to be offered to a
 * 2048-wide model and refuse its boot. A filename appears nowhere in this: a `puppy.rad`
 * that is a Qwen4-35B-A3B asks for what it IS, not for what it is called. */
TEST(the_home_key_is_the_models_fingerprint_not_its_architecture_or_name) {
    const std::string dir = radtest::tmpdir() + "/fp";
    const std::string home = dir + "/home";
    std::filesystem::create_directories(home + "/vectors");
    const std::string own = home + "/vectors/qwen4exp-2048-40-control-vector.gguf";
    const std::string sib = home + "/vectors/qwen4exp-2560-48-control-vector.gguf";
    std::string found, tried;

    /* The sibling's file — same architecture, different model — does not answer. */
    make_vector(2560, 48).write(sib);
    CHECK_OK(rad::control_vector_discover(dir + "/puppy.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40));
    CHECK(found.empty());
    CHECK(tried.find(sib) == std::string::npos);

    /* The file for its OWN fingerprint does, under whatever filename the download landed with. */
    make_vector(2048, 40).write(own);
    CHECK_OK(rad::control_vector_discover(dir + "/puppy.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40));
    CHECK_EQ(found, own);

    /* And the same file answers under a totally different path — the key is the model, not
     * where it sits. A model whose header recorded no dimensions gets no home candidate. */
    CHECK_OK(rad::control_vector_discover("/elsewhere/renamed-yet-again.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40));
    CHECK_EQ(found, own);
    CHECK_OK(rad::control_vector_discover("/elsewhere/renamed-yet-again.rad", "qwen4exp", home,
                                          &found, &tried, 0, 0));
    CHECK(found.empty());

    /* The shipped files lead with the model's name — qwen4-35b-a3b-qwen4exp-2048-40-… — for
     * the person browsing vectors/. The engine searches the fingerprint ending it knows, so a
     * name in front is found WITH its name and never checked against anything: even a wrong
     * name before a right fingerprint answers (the name is decoration; the header is the
     * authority). */
    const std::string named = home + "/vectors/qwen4-35b-a3b-qwen4exp-2048-40-control-vector.gguf";
    std::filesystem::remove(own);
    make_vector(2048, 40).write(named);
    CHECK_OK(rad::control_vector_discover(dir + "/puppy.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40));
    CHECK_EQ(found, named);

    /* The '-' anchoring the key is what keeps 40 from matching 400. */
    make_vector(2048, 64).write(home + "/vectors/some-model-qwen4exp-2048-400-control-vector.gguf");
    std::filesystem::remove(named);
    CHECK_OK(rad::control_vector_discover(dir + "/puppy.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40));
    CHECK(found.empty());

    /* Where two files share one fingerprint the first in name order wins among those that
     * exist and are non-empty — deterministic, and the chosen path is the one the boot log
     * prints. An empty a-model (a partial download) must not mask the good b-model: every
     * match is a candidate, and discovery takes the first real one. */
    make_vector(2048, 40).write(home + "/vectors/b-model-qwen4exp-2048-40-control-vector.gguf");
    make_vector(2048, 40).write(home + "/vectors/a-model-qwen4exp-2048-40-control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(dir + "/puppy.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40));
    CHECK_EQ(found, home + "/vectors/a-model-qwen4exp-2048-40-control-vector.gguf");
    std::ofstream(home + "/vectors/a-model-qwen4exp-2048-40-control-vector.gguf",
                  std::ios::binary).close();
    CHECK_OK(rad::control_vector_discover(dir + "/puppy.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40));
    CHECK_EQ(found, home + "/vectors/b-model-qwen4exp-2048-40-control-vector.gguf");

    /* A DIRECTORY wearing the ending is not a vector: it is skipped, not "found". */
    std::filesystem::remove(home + "/vectors/b-model-qwen4exp-2048-40-control-vector.gguf");
    std::filesystem::create_directory(
        home + "/vectors/stray-dir-qwen4exp-2048-40-control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(dir + "/puppy.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40));
    CHECK(found.empty());

    /* An extra cache directory (e.g. persistent HF vector cache) is searched directly without
     * appending /vectors when local and home directories do not hold a match. */
    const std::string cache = dir + "/hf-vectors";
    std::filesystem::create_directories(cache);
    const std::string cached = cache + "/qwen4-35b-a3b-qwen4exp-2048-40-control-vector.gguf";
    make_vector(2048, 40).write(cached);
    CHECK_OK(rad::control_vector_discover(dir + "/puppy.rad", "qwen4exp", home,
                                          &found, &tried, 2048, 40, cache));
    CHECK_EQ(found, cached);
}

/* The range is the package's, and it must lie inside the container. Twenty directions fit a
 * 32-layer model; a JSON naming 4..40 does not. */
TEST(a_layer_range_past_the_model_is_refused) {
    const Loaded l = load(make_vector(2560, 20), 2560, 32, "range-past.gguf",
                          R"({"mode":"project","scale":1.0,"layer_range":[4,40]})");
    CHECK(l.rc < 0);
    CHECK(l.err.find("runs past") != std::string::npos);
}

/* A layer index the table cannot hold: a 48-layer model's table is rows 0..47, indexed by layer, so
 * direction.48 names one row past it -- as does a JSON range ending at 48. Both are refused rather
 * than writing or reading past the table. */
TEST(a_layer_at_the_models_own_count_is_refused) {
    const Loaded a = load(make_vector(2560, 48), 2560, 48, "layer-48.gguf");
    CHECK(a.rc < 0);
    CHECK(a.err.find("outside") != std::string::npos);

    const Loaded b = load(make_vector(2560, 47), 2560, 48, "range-to-48.gguf",
                          R"({"mode":"project","scale":1.0,"layer_range":[4,48]})");
    CHECK(b.rc < 0);
    CHECK(b.err.find("runs past") != std::string::npos);
}

/* ------------------------------------------------------------------ uploads and loader hardening */
namespace {

std::vector<uint8_t> bytes_of(const GgufWriter& w, const std::string& leaf) {
    const std::string path = radtest::tmp_path(leaf);
    w.write(path);
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

int load_bytes(std::vector<uint8_t> b, int64_t n, int64_t layers, rad::ControlVector* cv,
               std::string* why, const rad::CvecTune& t = {}) {
    return rad::control_vector_load_bytes(std::move(b), "upload", "qwen4exp", n, layers, cv, why, t);
}

rad::CvecTune tune(int first, int last, float strength) {
    rad::CvecTune t;
    t.first = first;
    t.last = last;
    t.strength = strength;
    return t;
}

/* A loaded vector of 8-wide directions for a 4-layer model, direction l the basis vector
 * l - 1 + shift, of length `len`. */
rad::ControlVector small_vector(int shift, float len = 1.0f, float strength = 1.0f) {
    GgufWriter w = make_vector(8, 3);
    for (size_t t = 0; t < w.tensors.size(); ++t) {
        std::vector<float>& d = w.tensors[t].data;
        d.assign(8, 0.0f);
        d[(t + (size_t) shift) % 8] = len;
    }
    rad::ControlVector cv;
    std::string why;
    CHECK_OK(load_bytes(bytes_of(w, "small.gguf"), 8, 4, &cv, &why, tune(1, 3, strength)));
    return cv;
}

}  // namespace

TEST(bytes_load_as_the_file_does_and_the_request_states_the_range) {
    const GgufWriter w = make_vector(64, 7);
    const Loaded file = load(w, 64, 8, "as-bytes.gguf",
                             R"({"mode":"project","scale":0.5,"layer_range":[2,5]})");
    CHECK_OK(file.rc);
    rad::ControlVector cv;
    std::string why;
    CHECK_OK(load_bytes(bytes_of(w, "as-bytes-2.gguf"), 64, 8, &cv, &why, tune(2, 5, 0.5f)));
    CHECK(cv.dir == file.cv.dir);
    CHECK(cv.scales == file.cv.scales);
    CHECK(cv.norms == file.cv.norms);
    CHECK_EQ(rad::control_vector_salt(cv), rad::control_vector_salt(file.cv));
    /* The caller's range and strength stand in place of the package JSON's. */
    rad::ControlVector over;
    const std::string path = radtest::tmp_path("as-bytes.gguf");
    CHECK_OK(rad::control_vector_load_upload(path, "qwen4exp", 64, 8, &over, &why, tune(3, 4, 2.0f)));
    CHECK_EQ(over.first, 3);
    CHECK_EQ(over.last, 4);
    CHECK_EQ(over.user_scale, 2.0f);
    CHECK_OK(rad::control_vector_load_upload(path, "qwen4exp", 64, 8, &over, &why));
    CHECK_EQ(over.first, 2);
    CHECK_EQ(over.user_scale, 0.5f);
}

TEST(hostile_uploads_are_refused) {
    rad::ControlVector cv;
    std::string why;
    const std::vector<uint8_t> good = bytes_of(make_vector(8, 3), "hostile.gguf");
    CHECK_OK(load_bytes(good, 8, 4, &cv, &why));
    CHECK(load_bytes({}, 8, 4, &cv, &why) < 0);
    CHECK(load_bytes(std::vector<uint8_t>(64, 'x'), 8, 4, &cv, &why) < 0);
    for (size_t cut : { (size_t) 3, (size_t) 10, (size_t) 24, good.size() / 2, good.size() - 40 })
        CHECK(load_bytes(std::vector<uint8_t>(good.begin(), good.begin() + (std::ptrdiff_t) cut), 8, 4,
                         &cv, &why) < 0);
    std::vector<uint8_t> counts = good;               /* an absurd tensor count */
    std::memset(counts.data() + 8, 0xff, 8);
    CHECK(load_bytes(counts, 8, 4, &cv, &why) < 0);
    std::vector<uint8_t> big = good;
    big.resize((size_t) rad::kCvecUploadMaxBytes + 1);
    CHECK(load_bytes(big, 8, 4, &cv, &why) < 0);
    CHECK(why.find("MiB") != std::string::npos);
    CHECK(load_bytes(good, 16, 4, &cv, &why) < 0);    /* width */
    CHECK(load_bytes(good, 8, 3, &cv, &why) < 0);     /* more layers than the model */
    for (const char* name : { "direction.01", "direction.1x", "direction.+1", "direction. 1",
                              "direction.", "direction.0", "direction.4", "direction.9999999999",
                              "weights.1" }) {
        GgufWriter w = make_vector(8, 3);
        w.tensors[0].name = name;
        CHECK(load_bytes(bytes_of(w, "name.gguf"), 8, 4, &cv, &why, tune(2, 3, 1.0f)) < 0);
    }
    const float inf = std::numeric_limits<float>::infinity();
    for (const float bad : { std::numeric_limits<float>::quiet_NaN(), inf, -inf }) {
        GgufWriter w = make_vector(8, 3);
        w.tensors[2].data[5] = bad;                   /* refused outside the range too */
        CHECK(load_bytes(bytes_of(w, "nan.gguf"), 8, 4, &cv, &why, tune(1, 2, 1.0f)) < 0);
    }
    for (const float len : { 0.0f, 1e-44f }) {        /* no direction, and none f32 can normalise */
        GgufWriter w = make_vector(8, 3);
        w.tensors[0].data.assign(8, 0.0f);
        w.tensors[0].data[0] = len;
        CHECK(load_bytes(bytes_of(w, "zero.gguf"), 8, 4, &cv, &why) < 0);
    }
    for (const float s : { 0.0f, -1.0f, rad::kCvecMaxStrength + 0.5f, inf,
                           std::numeric_limits<float>::quiet_NaN() })
        CHECK(load_bytes(good, 8, 4, &cv, &why, tune(1, 3, s)) < 0);
    CHECK(load_bytes(good, 8, 4, &cv, &why, tune(3, 2, 1.0f)) < 0);
    CHECK(load_bytes(good, 8, 4, &cv, &why, tune(0, 3, 1.0f)) < 0);
    CHECK(load_bytes(good, 8, 4, &cv, &why, tune(1, 4, 1.0f)) < 0);
}

TEST(a_path_upload_takes_only_a_small_regular_file) {
    rad::ControlVector cv;
    std::string why;
    const std::string dir = radtest::tmpdir();
    CHECK(rad::control_vector_load_upload(dir + "/none.gguf", "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(rad::control_vector_load_upload(dir, "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(why.find("regular file") != std::string::npos);
    const std::string fifo = radtest::tmp_path("cvec.fifo");
    std::filesystem::remove(fifo);
    REQUIRE_EQ(::mkfifo(fifo.c_str(), 0600), 0);
    CHECK(rad::control_vector_load_upload(fifo, "qwen4exp", 8, 4, &cv, &why) < 0);   /* no hang */
    std::filesystem::remove(fifo);
    const std::string big = radtest::tmp_path("big.gguf");
    std::ofstream(big, std::ios::binary) << std::string((size_t) rad::kCvecUploadMaxBytes + 1, 'x');
    CHECK(rad::control_vector_load_upload(big, "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(why.find("MiB") != std::string::npos);
    const std::string blocked = radtest::tmp_path("blocked.gguf");
    make_vector(8, 3).write(blocked);
    const std::string side = radtest::tmp_path("blocked.json");
    std::filesystem::remove(side);
    REQUIRE_EQ(::mkfifo(side.c_str(), 0600), 0);
    CHECK(rad::control_vector_load_upload(blocked, "qwen4exp", 8, 4, &cv, &why) < 0);
    std::filesystem::remove(side);
    CHECK_OK(rad::control_vector_load_upload(blocked, "qwen4exp", 8, 4, &cv, &why));
}

/* A folded row is the unit direction at length sqrt(|d| * strength), so a kernel at scale 1
 * removes what the single vector's scale |d| * strength removes; rows outside the range are zero. */
TEST(folding_carries_the_strength_and_range_in_the_rows) {
    for (const float len : { 1.0f, 0.25f, 3.0f })
        for (const float strength : { 1.0f, 0.5f, 7.0f }) {
            const rad::ControlVector base = small_vector(0, len, strength);
            rad::ControlVector cv = base;
            cv.first = 2;
            cv.last = 2;
            std::vector<float> rows;
            std::string why;
            CHECK_OK(rad::control_vector_fold(cv, &rows, &why));
            REQUIRE_EQ(rows.size(), (size_t) 32);
            for (int64_t l = 0; l < 4; ++l) {
                double ss = 0.0;
                for (int64_t i = 0; i < 8; ++i) ss += (double) rows[(size_t) (l * 8 + i)] *
                                                      rows[(size_t) (l * 8 + i)];
                CHECK_NEAR(ss, l == 2 ? (double) base.scales[(size_t) l] : 0.0, 1e-5);
            }
        }
    std::vector<float> rows;
    std::string why;
    rad::ControlVector cv = small_vector(0);
    cv.user_scale = rad::kCvecMaxStrength + 0.5f;     /* the cap is the admin routes', below */
    CHECK_OK(rad::control_vector_fold(cv, &rows, &why));
    cv.user_scale = std::numeric_limits<float>::infinity();
    CHECK(rad::control_vector_fold(cv, &rows, &why) < 0);
    cv.user_scale = 0.0f;
    CHECK(rad::control_vector_fold(cv, &rows, &why) < 0);
    cv.user_scale = 1.0f;
    cv.norms[2] = 0.0f;
    CHECK(rad::control_vector_fold(cv, &rows, &why) < 0);
}

/* A file the deployment found keeps what it always accepted; the same bytes brought by an admin
 * request are held to more. */
TEST(a_found_file_loads_as_before_and_an_upload_is_stricter) {
    GgufWriter odd = make_vector(8, 3);
    odd.tensors.push_back({ "direction.2x", std::vector<float>(8, 1.0f) });
    const Loaded found = load(odd, 8, 4, "odd-name.gguf");
    CHECK_OK(found.rc);
    CHECK_EQ(found.cv.last, 3);
    rad::ControlVector cv;
    std::string why;
    const std::string path = radtest::tmp_path("odd-name.gguf");
    CHECK(rad::control_vector_load_upload(path, "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(why.find("direction.2x") != std::string::npos);

    const Loaded strong = load(make_vector(8, 3), 8, 4, "strong.gguf",
                               R"({"mode":"project","scale":40.0})");
    CHECK_OK(strong.rc);
    const std::string spath = radtest::tmp_path("strong.gguf");
    CHECK(rad::control_vector_load_upload(spath, "qwen4exp", 8, 4, &cv, &why) < 0);
    CHECK(why.find("at most 16") != std::string::npos);
    CHECK_OK(rad::control_vector_load_upload(spath, "qwen4exp", 8, 4, &cv, &why,
                                             tune(1, 3, 2.0f)));
    /* Seeded from that file, the slot re-tunes its range at the file's strength, and a re-tune
     * that states a strength is held to the cap. */
    rad::CvecSlots slots(1, "qwen4exp", 8, 4, rad::control_vector_base_scales(strong.cv));
    CHECK_OK(slots.seed("default", strong.cv, &why));
    const auto write = [](int, const std::vector<float>&, std::string*) { return (int) RAD_OK; };
    rad::CvecTune range;
    range.first = 2;
    CHECK_OK(slots.retune("default", range, write, &why));
    CHECK_EQ(slots.retune("default", tune(1, 3, 40.0f), write, &why), (int) RAD_E_INVAL);
}

TEST(slot_names_are_plain_and_never_the_booleans_words) {
    for (const char* ok : { "default", "a", "refusal-v2.1_x", "True", "0" })
        CHECK(rad::control_vector_name_ok(ok));
    for (const char* bad : { "", "true", "false", "on", "off", "a b", "a/b", "a:b", "\xc3\xa9" })
        CHECK(!rad::control_vector_name_ok(bad));
    CHECK(rad::control_vector_name_ok(std::string(64, 'a')));
    CHECK(!rad::control_vector_name_ok(std::string(65, 'a')));
}

/* The single vector's salt is the hash it was before slots existed (the value upstream d8af833a
 * computes for this file). */
static constexpr uint64_t GOLDEN_SALT = 0xc9366479b9e25373ull;
TEST(the_single_vector_salt_is_unchanged) {
    const uint64_t salt = rad::control_vector_salt(small_vector(0));
    fprintf(stderr, "    golden salt %016llx\n", (unsigned long long) salt);
    CHECK_EQ(salt, GOLDEN_SALT);
}

/* ------------------------------------------------------------------ the slot table */
namespace {

using Slots = rad::CvecSlots;
constexpr std::chrono::milliseconds kNoWait{0};

/* A table of `n` slots over a host copy, written as the engine writes the cards. */
struct Table {
    Slots              slots;
    std::vector<float> card;
    int                writes = 0, answer = RAD_OK;
    explicit Table(int n) : slots(n, "qwen4exp", 8, 4), card((size_t) n * 32, 0.0f) {}
    Slots::Writer writer() {
        return [this](int slot, const std::vector<float>& rows, std::string* err) {
            ++writes;
            if (answer != RAD_OK) {
                if (err) *err = "injected";
                return answer;
            }
            std::copy(rows.begin(), rows.end(), card.begin() + (std::ptrdiff_t) slot * 32);
            return (int) RAD_OK;
        };
    }
    int put(const std::string& name, const rad::ControlVector& cv) {
        std::string why;
        return slots.install(name, cv, writer(), &why);
    }
    uint64_t salt(const std::string& name) {
        Slots::Lease l;
        std::string why;
        return slots.acquire(name, &l, &why, kNoWait) == RAD_OK ? l.salt : 0;
    }
};

}  // namespace

TEST(a_slot_table_must_fit_a_rows_int32_switch) {
    CHECK(Slots::fits(4, 48, 2560));
    CHECK(Slots::fits(64, 48, 2560));
    CHECK(!Slots::fits(65, 48, 2560));
    CHECK(!Slots::fits(0, 48, 2560));
    CHECK(!Slots::fits(2, 1 << 15, 1 << 15));          /* 2^31 elements */
    CHECK(!Slots::fits(64, INT64_MAX / 2, 8));
    CHECK(Slots::fits(1, 1, (int64_t) INT32_MAX - 1));
    CHECK(!Slots::fits(1, 1, (int64_t) INT32_MAX));
}

TEST(a_request_claims_a_slot_by_name_and_its_block_offset) {
    Table t(3);
    CHECK_OK(t.put("default", small_vector(0)));
    CHECK_OK(t.put("b", small_vector(1)));
    CHECK_OK(t.put("c", small_vector(2)));
    CHECK_EQ(t.put("d", small_vector(3)), (int) RAD_E_FULL);
    Slots::Lease a, b, c, none;
    std::string why;
    CHECK_OK(t.slots.acquire("default", &a, &why));
    CHECK_OK(t.slots.acquire("b", &b, &why));
    CHECK_OK(t.slots.acquire("c", &c, &why));
    CHECK_EQ(a.offset, 0);
    CHECK_EQ(b.offset, 32);
    CHECK_EQ(c.offset, 64);
    CHECK(a.salt && b.salt && a.salt != b.salt);
    CHECK(a.hold != nullptr && b.hold != nullptr && c.hold != nullptr);
    CHECK_EQ(t.slots.acquire("d", &none, &why), (int) RAD_E_NOTFOUND);
    CHECK(!none.hold);
    CHECK_EQ(t.slots.in_use("b"), 1);
    std::shared_ptr<void> copy = b.hold;
    b.hold.reset();
    CHECK_EQ(t.slots.in_use("b"), 1);                  /* the n choices share one claim */
    copy.reset();
    CHECK_EQ(t.slots.in_use("b"), 0);
}

TEST(a_slot_in_use_is_neither_written_retuned_nor_removed) {
    Table t(2);
    CHECK_OK(t.put("default", small_vector(0)));
    Slots::Lease l;
    std::string why;
    CHECK_OK(t.slots.acquire("default", &l, &why));
    const std::vector<float> before = t.card;
    const int writes = t.writes;
    CHECK_EQ(t.put("default", small_vector(1)), (int) RAD_E_STATE);
    CHECK_EQ(t.slots.retune("default", tune(1, 2, 2.0f), t.writer(), &why), (int) RAD_E_STATE);
    CHECK_EQ(t.slots.remove("default", &why), (int) RAD_E_STATE);
    CHECK_EQ(t.writes, writes);
    CHECK(t.card == before);
    CHECK_OK(t.put("other", small_vector(1)));         /* another slot is free to change */
    l.hold.reset();
    CHECK_OK(t.put("default", small_vector(1)));
    CHECK(t.salt("default") != l.salt);
}

TEST(the_salt_follows_the_slots_bytes) {
    Table t(2);
    CHECK_OK(t.put("default", small_vector(0)));
    const uint64_t first = t.salt("default");
    std::string why;
    CHECK_OK(t.slots.retune("default", tune(1, 3, 2.0f), t.writer(), &why));
    CHECK(t.salt("default") != first);
    CHECK_OK(t.slots.retune("default", tune(2, 3, 1.0f), t.writer(), &why));
    CHECK(t.salt("default") != first);
    CHECK_EQ(t.card[0 * 32 + 1 * 8 + 0], 0.0f);        /* layer 1 now outside the range */
    CHECK_OK(t.slots.retune("default", tune(1, 3, 1.0f), t.writer(), &why));
    CHECK_EQ(t.salt("default"), first);                /* the same bytes find their cache */
    CHECK_OK(t.put("same", small_vector(0)));
    CHECK_EQ(t.salt("same"), first);
}

TEST(a_bad_change_leaves_the_slot_as_it_was) {
    Table t(1);
    CHECK_OK(t.put("default", small_vector(0)));
    const std::vector<float> before = t.card;
    const uint64_t salt = t.salt("default");
    const int writes = t.writes;
    std::string why;
    CHECK_EQ(t.slots.retune("default", tune(3, 1, 1.0f), t.writer(), &why), (int) RAD_E_INVAL);
    CHECK_EQ(t.slots.retune("default", tune(1, 3, 99.0f), t.writer(), &why), (int) RAD_E_INVAL);
    CHECK_EQ(t.slots.retune("none", tune(1, 3, 1.0f), t.writer(), &why), (int) RAD_E_NOTFOUND);
    CHECK_EQ(t.put("true", small_vector(1)), (int) RAD_E_INVAL);
    rad::ControlVector wide = small_vector(1);
    wide.n_embd = 16;
    CHECK_EQ(t.put("default", wide), (int) RAD_E_INVAL);
    CHECK_EQ(t.writes, writes);
    /* A writer that declines (a parked or stopping engine) wrote nothing. */
    t.answer = RAD_E_STATE;
    CHECK_EQ(t.put("default", small_vector(1)), (int) RAD_E_STATE);
    CHECK_EQ(t.salt("default"), salt);
    CHECK(t.card == before);
    CHECK_OK(t.slots.remove("default", &why));
    CHECK_EQ(t.put("new", small_vector(1)), (int) RAD_E_STATE);
    CHECK(!t.slots.has("new"));                        /* and took no slot */
    CHECK_EQ(t.slots.remove("default", &why), (int) RAD_E_NOTFOUND);
}

TEST(the_default_goes_on_only_over_a_ready_slot_and_keeps_it) {
    Table t(2);
    std::atomic<bool> on{false};
    std::string why;
    CHECK_EQ(t.slots.enable_default(&on, &why), (int) RAD_E_STATE);     /* empty */
    CHECK_OK(t.put("b", small_vector(1)));
    CHECK_EQ(t.slots.enable_default(&on, &why), (int) RAD_E_STATE);
    int during = RAD_OK;
    CHECK_OK(t.slots.install("default", small_vector(0),
                             [&](int, const std::vector<float>&, std::string*) {
                                 std::string e;
                                 during = t.slots.enable_default(&on, &e);
                                 return (int) RAD_OK;
                             }, &why));
    CHECK_EQ(during, (int) RAD_E_STATE);                                /* being written */
    CHECK(!on);
    CHECK_OK(t.slots.enable_default(&on, &why));
    CHECK(on);
    CHECK_EQ(t.slots.remove("default", &why, &on), (int) RAD_E_STATE);
    CHECK(t.slots.has("default"));
    CHECK_OK(t.slots.remove("b", &why, &on));
    /* A failed write leaves the default on; it cannot be turned on again, nor the slot deleted,
     * until the default is off. */
    t.answer = RAD_E_DEVICE;
    CHECK_EQ(t.put("default", small_vector(2)), (int) RAD_E_DEVICE);
    CHECK(on);
    CHECK_EQ(t.slots.remove("default", &why, &on), (int) RAD_E_STATE);
    on = false;
    CHECK_EQ(t.slots.enable_default(&on, &why), (int) RAD_E_STATE);
    CHECK(!on);
    CHECK_OK(t.slots.remove("default", &why, &on));
}

TEST(a_failed_copy_leaves_the_slot_unusable_until_uploaded_again) {
    Table t(1);
    CHECK_OK(t.put("default", small_vector(0)));
    t.answer = RAD_E_DEVICE;
    CHECK_EQ(t.put("default", small_vector(1)), (int) RAD_E_DEVICE);
    Slots::Lease l;
    std::string why;
    CHECK_EQ(t.slots.acquire("default", &l, &why, kNoWait), (int) RAD_E_STATE);
    CHECK(why.find("failed") != std::string::npos);
    CHECK(t.slots.json().find("\"failed\"") != std::string::npos);
    /* Not the parameters of the version the failed write replaced. */
    CHECK(t.slots.json().find("\"first\"") == std::string::npos);
    CHECK(t.slots.json().find("\"strength\"") == std::string::npos);
    t.answer = RAD_OK;
    CHECK_EQ(t.slots.retune("default", tune(1, 3, 2.0f), t.writer(), &why), (int) RAD_E_STATE);
    CHECK_OK(t.put("default", small_vector(1)));
    CHECK_OK(t.slots.acquire("default", &l, &why, kNoWait));
    l.hold.reset();
    t.answer = RAD_E_DEVICE;
    CHECK_EQ(t.put("default", small_vector(2)), (int) RAD_E_DEVICE);
    CHECK_OK(t.slots.remove("default", &why));         /* or deleted */
}

/* A request naming a slot being written waits for it, bounded, and then sees the new version
 * whole. Closing the table wakes it. */
TEST(a_request_waits_for_a_slot_being_written) {
    Table t(2);
    CHECK_OK(t.put("default", small_vector(0)));
    CHECK_OK(t.put("idle", small_vector(2)));
    const uint64_t old = t.salt("default");
    for (const bool existing : { true, false }) {
        const std::string name = existing ? "default" : "fresh";
        if (!existing) { std::string why; CHECK_OK(t.slots.remove("idle", &why)); }
        std::atomic<bool> writing{false}, release{false};
        std::thread admin([&] {
            std::string why;
            CHECK_OK(t.slots.install(name, small_vector(1), [&](int, const std::vector<float>&,
                                                                 std::string*) {
                writing = true;
                while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return (int) RAD_OK;
            }, &why));
        });
        while (!writing) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        Slots::Lease l;
        std::string why;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK_EQ(t.slots.acquire(name, &l, &why, std::chrono::milliseconds(60)), (int) RAD_E_STATE);
        CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(60));
        std::atomic<int> got{1};
        Slots::Lease waited;
        std::thread request([&] {
            std::string w;
            got = t.slots.acquire(name, &waited, &w, std::chrono::milliseconds(20000));
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK_EQ(got.load(), 1);
        release = true;
        admin.join();
        request.join();
        CHECK_EQ(got.load(), (int) RAD_OK);
        if (existing) CHECK(waited.salt != old);
    }
}

TEST(a_closed_table_refuses_and_a_claim_may_outlive_the_table) {
    Slots::Lease kept;
    {
        Table t(1);
        CHECK_OK(t.put("default", small_vector(0)));
        std::string why;
        CHECK_OK(t.slots.acquire("default", &kept, &why));
        t.slots.close();
        Slots::Lease l;
        CHECK_EQ(t.slots.acquire("default", &l, &why), (int) RAD_E_STATE);
        CHECK_EQ(t.put("default", small_vector(1)), (int) RAD_E_STATE);
        CHECK_EQ(t.slots.remove("default", &why), (int) RAD_E_STATE);
    }
    kept.hold.reset();                                 /* releases into live memory */
}

/* Claims racing installs: a claim's salt is always that of the bytes on the card, for as long as
 * it is held. */
TEST(no_claim_ever_sees_a_slot_change_under_it) {
    Table t(1);
    const rad::ControlVector v[2] = { small_vector(0), small_vector(1) };
    CHECK_OK(t.put("default", v[0]));
    const uint64_t s0 = t.salt("default");
    CHECK_OK(t.put("default", v[1]));
    const uint64_t s1 = t.salt("default");
    std::atomic<bool> stop{false};
    std::atomic<int> torn{0}, claims{0}, installs{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i)
        readers.emplace_back([&] {
            while (!stop) {
                Slots::Lease l;
                std::string why;
                if (t.slots.acquire("default", &l, &why, std::chrono::milliseconds(1000)) != RAD_OK)
                    continue;
                ++claims;
                /* Basis vector 0 or 1 in layer 1 says which version the card holds. */
                for (int k = 0; k < 50; ++k) {
                    const uint64_t want = t.card[8] != 0.0f ? s0 : s1;
                    if (want != l.salt) ++torn;
                }
                l.hold.reset();
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        });
    for (int i = 0; i < 400000 && (installs < 100 || claims < 100) ; ++i) {
        if (t.put("default", v[i & 1]) == RAD_OK) ++installs;
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    stop = true;
    for (std::thread& r : readers) r.join();
    CHECK_EQ(torn.load(), 0);
    CHECK(installs.load() > 0);
    CHECK(claims.load() > 0);
}

/* ------------------------------------------------------------------ the kernel check */
TEST(slots_need_every_hc_project_row_to_take_an_offset) {
    RadKernelInfo with{}, without{};
    with.name = "new_hc_project";
    with.capabilities = RAD_KERNEL_CAP_CVEC_ROW_OFFSET;
    without.name = "old_hc_project";
    without.capabilities = RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT;
    rad::KernelRow good{ &with, "libnew", 0, 0 }, old{ &without, "libold", 0, 0 };
    rad::Program p;
    p.ops.emplace_back();
    rad::OpInfo other;
    other.op = "hc_write";
    other.bands.emplace_back();
    other.bands[0].dom[RAD_DOMAIN_DEVICE].row = &old;
    p.ops.push_back(other);
    rad::OpInfo op;
    op.op = "hc_project";
    op.bands.resize(2);
    for (rad::Band& b : op.bands) {
        b.dom[RAD_DOMAIN_DEVICE].row = &good;
        b.dom[RAD_DOMAIN_HOST].row = &good;
    }
    p.ops.push_back(op);
    p.ops.push_back(op);
    std::string why;
    CHECK_OK(rad::control_vector_check_kernels(p, &why));
    for (size_t o : { (size_t) 2, (size_t) 3 })
        for (int band = 0; band < 2; ++band)
            for (int dom = 0; dom < RAD_N_DOMAINS; ++dom) {
                rad::Program q = p;
                q.ops[o].bands[(size_t) band].dom[dom].row = &old;
                why.clear();
                CHECK_EQ(rad::control_vector_check_kernels(q, &why), (int) RAD_E_UNSUPPORTED);
                CHECK(why.find("old_hc_project") != std::string::npos);
                CHECK(why.find("libold") != std::string::npos);
            }
    /* RAD_KERNEL_CAP_CVEC_ADD is checked independently so project-only setups do not require it. */
    why.clear();
    CHECK_EQ(rad::control_vector_check_kernels(p, &why, RAD_KERNEL_CAP_CVEC_ADD),
             (int) RAD_E_UNSUPPORTED);
    CHECK(why.find("additive") != std::string::npos);
    with.capabilities |= RAD_KERNEL_CAP_CVEC_ADD;
    CHECK_OK(rad::control_vector_check_kernels(p, &why, RAD_KERNEL_CAP_CVEC_ADD));
}

TEST(additive_mode_folds_linearly_supports_negative_strength_and_isolates_salts) {
    /* Package JSON with mode "add" and negative scale loads cleanly. */
    const Loaded add_neg = load(make_vector(8, 3), 8, 4, "add-neg.gguf",
                                R"({"mode":"add","layer_range":[1,3],"scale":-1.5})");
    CHECK_OK(add_neg.rc);
    CHECK(add_neg.cv.mode == rad::CvecMode::Add);
    CHECK_NEAR(add_neg.cv.user_scale, -1.5, 1e-6);

    /* Base scales stay positive even when seeded from a negative additive startup vector, so
     * project-mode slots folded against the same table never see a negative base scale. */
    const std::vector<float> base = rad::control_vector_base_scales(add_neg.cv);
    for (int64_t l = 1; l < 4; ++l) CHECK(base[(size_t) l] > 0.0f);

    std::vector<float> rows;
    std::string why;
    CHECK_OK(rad::control_vector_fold(add_neg.cv, &rows, &why, &base));
    /* Layer 1..3 folded against |scales[l]| must be -dir[l] (scale * (-dir) = -|scale| * dir). */
    for (int64_t l = 1; l <= 3; ++l)
        for (int64_t i = 0; i < 8; ++i)
            CHECK_NEAR(rows[(size_t) (l * 8 + i)], -add_neg.cv.dir[(size_t) (l * 8 + i)], 1e-6);

    /* A project vector folded against those same base scales succeeds cleanly. */
    rad::ControlVector proj = small_vector(1);
    CHECK_OK(rad::control_vector_fold(proj, &rows, &why, &base));

    /* Single-vector salt differs between project and add even for identical directions & scale. */
    rad::ControlVector as_add = small_vector(0);
    as_add.mode = rad::CvecMode::Add;
    CHECK(rad::control_vector_salt(as_add) != rad::control_vector_salt(small_vector(0)));
    CHECK_EQ(rad::control_vector_salt(small_vector(0)), GOLDEN_SALT);

    /* Slot table: mode propagates through acquire, info, json, retune, and salts stay distinct. */
    Table t(3);
    CHECK_OK(t.put("proj", small_vector(0)));
    CHECK_OK(t.put("add", as_add));
    Slots::Lease lp, la;
    CHECK_OK(t.slots.acquire("proj", &lp, &why));
    CHECK_OK(t.slots.acquire("add", &la, &why));
    CHECK(lp.mode == rad::CvecMode::Project);
    CHECK(la.mode == rad::CvecMode::Add);
    CHECK(lp.salt != la.salt);
    lp.hold.reset();
    la.hold.reset();

    int first = 0, last = 0;
    float strength = 0.0f;
    std::string src;
    rad::CvecMode mode = rad::CvecMode::Project;
    CHECK(t.slots.info("add", &first, &last, &strength, &src, &mode));
    CHECK(mode == rad::CvecMode::Add);
    CHECK(t.slots.json().find("\"mode\":\"add\"") != std::string::npos);

    /* Retuning an additive slot to negative strength works; switching it to project while negative
     * is refused, and switching with a positive strength succeeds. */
    rad::CvecTune neg;
    neg.strength = -2.0f;
    CHECK_OK(t.slots.retune("add", neg, t.writer(), &why));
    rad::CvecTune to_proj;
    to_proj.mode = rad::CvecMode::Project;
    CHECK_EQ(t.slots.retune("add", to_proj, t.writer(), &why), (int) RAD_E_INVAL);
    to_proj.strength = 1.5f;
    CHECK_OK(t.slots.retune("add", to_proj, t.writer(), &why));

    /* When kernels lack RAD_KERNEL_CAP_CVEC_ADD, slots refuse additive install/retune while
     * continuing to serve project vectors. */
    t.slots.set_allow_add(false);
    CHECK_EQ(t.put("blocked", as_add), (int) RAD_E_UNSUPPORTED);
    rad::CvecTune to_add;
    to_add.mode = rad::CvecMode::Add;
    CHECK_EQ(t.slots.retune("proj", to_add, t.writer(), &why), (int) RAD_E_UNSUPPORTED);
    CHECK_OK(t.put("ok_proj", small_vector(2)));
}

TEST(combine_salt_is_nonzero_distinct_and_order_sensitive) {
    const uint64_t a = 0x1111222233334445ull;
    const uint64_t b = 0x9999888877776667ull;
    CHECK_EQ(rad::control_vector_combine_salt(a, 0), a);
    const uint64_t ab = rad::control_vector_combine_salt(a, b);
    const uint64_t ba = rad::control_vector_combine_salt(b, a);
    const uint64_t aa = rad::control_vector_combine_salt(a, a);
    CHECK(ab != 0);
    CHECK(ba != 0);
    CHECK(aa != 0);
    CHECK(ab != a && ab != b);
    CHECK(ba != a && ba != b);
    CHECK(ab != ba);
    CHECK(aa != a && aa != ab);
    CHECK_EQ(ab, rad::control_vector_combine_salt(a, b));
}

TEST(cast_v3_json_gguf_salt_ranges_ood_pid_and_zero_alloc) {
    const int64_t n = 16, n_layers = 6, hc = 4, hn = hc * n;
    GgufWriter w;
    w.strs = { { "general.architecture", "controlvector" }, { "controlvector.model_hint", "hyv4flash" } };
    w.ints = { { "controlvector.per_stream", 1 } };
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t)hn, 0.0f), hc });
    std::vector<float> rw((size_t)(2 * hn), 0.0f);
    rw[0] = 1.0f; rw[(size_t)(hn + 1)] = 1.0f;
    w.tensors.push_back({ "router.w", rw, hc * 2 });
    std::vector<float> ob((size_t)(2 * hn), 0.0f);
    ob[2] = 1.0f; ob[(size_t)(hn + 3)] = 1.0f;
    w.tensors.push_back({ "router.ood_basis", ob, hc * 2 });
    w.tensors.push_back({ "router.ood_inv_std", std::vector<float>((size_t)hn, 1.5f), hc });
    w.tensors.push_back({ "direction.1", std::vector<float>((size_t)(2 * hn), 0.1f), hc * 2 });
    w.tensors.push_back({ "tgate.mu", std::vector<float>((size_t)(2 * hn), 0.0f), hc * 2 });
    std::vector<float> tc((size_t)(2 * hn), 0.0f);
    tc[0] = 1.0f; tc[(size_t)(hn + 1)] = 1.0f;
    w.tensors.push_back({ "tgate.c", tc, hc * 2 });
    w.tensors.push_back({ "tgate.dir.g0.1", std::vector<float>((size_t)hn, 0.3f), hc });
    w.tensors.push_back({ "tgate.dir.g0.2", std::vector<float>((size_t)hn, 0.3f), hc });
    w.tensors.push_back({ "tgate.dir.g1.3", std::vector<float>((size_t)hn, 0.4f), hc });
    w.tensors.push_back({ "tgate.dir.g1.4", std::vector<float>((size_t)hn, 0.4f), hc });

    const char* v3_json = R"({
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [1, 1],
        "cast": {
            "router_layer": 1,
            "n_routes": 2,
            "n_experts": 2,
            "think_after": 24,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "min_margin": 0.15,
            "ood_rank": 2,
            "ood_max_dist": 0.9,
            "ood_whiten_mode": "diag_inv_std",
            "expert_inject_mode": ["norm_preserving", "clamped_norm_preserving"],
            "expert_target_cos": [0.0, 0.35]
        },
        "token_gates": {
            "gate_layer": 1,
            "layer_range": [1, 4],
            "scale": 1.0,
            "gates": [
                { "name": "g0", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7,
                  "inject_mode": "clamped_norm_preserving", "target_cos": 0.45,
                  "gate_layer": 1, "layer_range": [1, 2],
                  "pid": { "kp": 0.6, "ki": 0.3, "kd": 0.2, "gamma": 0.9, "i_max": 1.5 } },
                { "name": "g1", "tau_lo": 0.3, "tau_hi": 0.7, "scale": 0.8, "sign": 1.0, "phase_mask": 3,
                  "inject_mode": "additive", "gate_layer": 2, "layer_range": [3, 4] }
            ]
        }
    })";
    const Loaded ok_v3 = load(w, n, n_layers, "v3-full.gguf", v3_json, "hyv4flash");
    if (ok_v3.rc != RAD_OK) std::fprintf(stderr, "v3 load err: %s\n", ok_v3.err.c_str());
    REQUIRE_EQ(ok_v3.rc, RAD_OK);
    CHECK_EQ(ok_v3.cv.hc_streams, 4);
    CHECK_EQ(ok_v3.cv.cast_ood_rank, 2);
    CHECK(std::fabs(ok_v3.cv.cast_min_margin - 0.15f) < 1e-6f);
    CHECK(std::fabs(ok_v3.cv.cast_ood_max_dist - 0.9f) < 1e-6f);
    CHECK_EQ(ok_v3.cv.cast_ood_whiten_mode, 1);
    CHECK_EQ(ok_v3.cv.tgate_has_pid, 1);
    CHECK_EQ(ok_v3.cv.tgate_gate_layers[0], 1);
    CHECK_EQ(ok_v3.cv.tgate_gate_first[0], 1);
    CHECK_EQ(ok_v3.cv.tgate_gate_last[0], 2);
    CHECK_EQ(ok_v3.cv.tgate_gate_layers[1], 2);
    CHECK_EQ(ok_v3.cv.tgate_gate_first[1], 3);
    CHECK_EQ(ok_v3.cv.tgate_gate_last[1], 4);
    CHECK(rad::control_vector_device_bytes(ok_v3.cv) > (int64_t)(ok_v3.cv.dir.size() * sizeof(float)));

    const uint64_t salt1 = rad::control_vector_salt(ok_v3.cv);
    rad::ControlVector mod = ok_v3.cv;
    mod.cast_min_margin = 0.25f;
    CHECK(rad::control_vector_salt(mod) != salt1);

    const float* dummy_dev = (const float*)0x10000;
    RadControlVector rv = rad::control_vector_view(ok_v3.cv, dummy_dev);
    CHECK_EQ(rv.cast_ood_rank, 2);
    CHECK_EQ(rv.tgate_has_pid, 1);
    CHECK_EQ(rv.tgate_gate_layers[1], 2);
    CHECK_EQ(rv.tgate_gate_first[1], 3);
    CHECK_EQ(rv.tgate_gate_last[1], 4);
    CHECK(rv.cast_ood_basis != nullptr);
    CHECK(rv.cast_expert_target != nullptr);
    CHECK(rv.tgate_pid_cfg != nullptr);

    /* Invalid range: gate_layer > first */
    const char* bad_gl_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 1],
        "cast": { "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0], "route_map": [[0,0,0],[1,1,1]] },
        "token_gates": {
            "gate_layer": 3, "layer_range": [1, 2], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7,
                         "gate_layer": 3, "layer_range": [1, 2] } ]
        }
    })";
    const Loaded bad_gl = load(w, n, n_layers, "v3-bad-gl.gguf", bad_gl_json, "hyv4flash");
    CHECK(bad_gl.rc < 0);

    /* Invalid OOD: ood_rank > 0 without router.ood_basis */
    GgufWriter w_nobasis = w;
    w_nobasis.tensors.erase(w_nobasis.tensors.begin() + 2);
    const Loaded bad_ood = load(w_nobasis, n, n_layers, "v3-no-basis.gguf", v3_json, "hyv4flash");
    CHECK(bad_ood.rc < 0);

    /* Zero extra V3 device bytes when V3 features are absent. */
    GgufWriter w_v2;
    w_v2.strs = w.strs;
    w_v2.ints = w.ints;
    w_v2.tensors.push_back(w.tensors[0]); /* router.mu */
    w_v2.tensors.push_back(w.tensors[1]); /* router.w */
    w_v2.tensors.push_back(w.tensors[4]); /* direction.1 */
    const char* v2_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 1],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]]
        }
    })";
    const Loaded ok_v2 = load(w_v2, n, n_layers, "v2-plain.gguf", v2_json, "hyv4flash");
    if (ok_v2.rc != RAD_OK) std::fprintf(stderr, "v2 load err: %s\n", ok_v2.err.c_str());
    REQUIRE_EQ(ok_v2.rc, RAD_OK);
    CHECK_EQ(ok_v2.cv.cast_ood_rank, 0);
    CHECK_EQ(ok_v2.cv.tgate_has_pid, 0);
    RadControlVector rv2 = rad::control_vector_view(ok_v2.cv, dummy_dev);
    CHECK(rv2.cast_ood_basis == nullptr);
    CHECK(rv2.cast_expert_target == nullptr);
    CHECK(rv2.tgate_pid_cfg == nullptr);
}

TEST(cast_v3_span_expert_targets_and_gate_layer_validation) {
    const int64_t n = 16, n_layers = 6, hc = 4, hn = hc * n;
    GgufWriter w;
    w.strs = { { "general.architecture", "controlvector" }, { "controlvector.model_hint", "hyv4flash" } };
    w.ints = { { "controlvector.per_stream", 1 } };
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t)hn, 0.0f), hc });
    std::vector<float> rw((size_t)(2 * hn), 0.0f);
    rw[0] = 1.0f; rw[(size_t)(hn + 1)] = 1.0f;
    w.tensors.push_back({ "router.w", rw, hc * 2 });
    for (int l = 2; l <= 4; ++l) {
        w.tensors.push_back({ "direction." + std::to_string(l),
                             std::vector<float>((size_t)(2 * hn), 0.1f * (float)l), hc * 2 });
    }
    GgufWriter w_cast = w;
    w.tensors.push_back({ "tgate.mu", std::vector<float>((size_t)hn, 0.0f), hc });
    w.tensors.push_back({ "tgate.c", std::vector<float>((size_t)hn, 1.0f), hc });
    w.tensors.push_back({ "tgate.dir.2", std::vector<float>((size_t)hn, 0.2f), hc });
    w.tensors.push_back({ "tgate.dir.3", std::vector<float>((size_t)hn, 0.3f), hc });

    /* Span-length cast.expert_target_cos with first > 1 (span = 3: layers 2, 3, 4). */
    const char* span_cos_json = R"({
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [2, 4],
        "cast": {
            "router_layer": 1,
            "n_routes": 2,
            "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "expert_inject_mode": ["clamped_norm_preserving", "clamped_norm_preserving"],
            "expert_target_cos": [[0.25, 0.35, 0.45], 0.50]
        }
    })";
    const Loaded ok_cos = load(w_cast, n, n_layers, "v3-span-cos.gguf", span_cos_json, "hyv4flash");
    if (ok_cos.rc != RAD_OK) std::fprintf(stderr, "span_cos err: %s\n", ok_cos.err.c_str());
    REQUIRE_EQ(ok_cos.rc, RAD_OK);
    REQUIRE_EQ((int64_t)ok_cos.cv.cast_expert_target.size(), n_layers * 2 * 4);
    for (int64_t l = 1; l < n_layers; ++l) {
        const size_t b0 = (size_t)((l * 2 + 0) * 4);
        const size_t b1 = (size_t)((l * 2 + 1) * 4);
        if (l >= 2 && l <= 4) {
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 0], 2.0f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 1], 0.25f + 0.10f * (float)(l - 2), 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 2], 1.0f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 3], 1.0f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b1 + 1], 0.50f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b1 + 3], 1.0f, 1e-6);
        } else {
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 3], 0.0f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b1 + 3], 0.0f, 1e-6);
        }
    }

    /* Span-length cast.expert_target_proj with first > 1. */
    const char* span_proj_json = R"({
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [2, 4],
        "cast": {
            "router_layer": 1,
            "n_routes": 2,
            "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "expert_inject_mode": ["clamped_norm_preserving", "norm_preserving"],
            "expert_target_proj": [[1.1, 1.2, 1.3], 0.0]
        }
    })";
    const Loaded ok_proj = load(w_cast, n, n_layers, "v3-span-proj.gguf", span_proj_json, "hyv4flash");
    REQUIRE_EQ(ok_proj.rc, RAD_OK);
    CHECK_NEAR(ok_proj.cv.cast_expert_target[(3 * 2 + 0) * 4 + 1], 1.2f, 1e-6);
    CHECK_NEAR(ok_proj.cv.cast_expert_target[(3 * 2 + 0) * 4 + 2], 0.0f, 1e-6);
    CHECK_NEAR(ok_proj.cv.cast_expert_target[(3 * 2 + 0) * 4 + 3], 1.0f, 1e-6);
    CHECK_NEAR(ok_proj.cv.cast_expert_target[(1 * 2 + 0) * 4 + 3], 0.0f, 1e-6);

    /* Invalid-length cast.expert_target_cos (size=2 != span=3). */
    const char* bad_span_json = R"({
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [2, 4],
        "cast": {
            "router_layer": 1,
            "n_routes": 2,
            "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "expert_inject_mode": ["clamped_norm_preserving", "additive"],
            "expert_target_cos": [[0.25, 0.35], 0.0]
        }
    })";
    CHECK(load(w_cast, n, n_layers, "v3-bad-span.gguf", bad_span_json, "hyv4flash").rc < 0);

    /* Negative / zero gate_layer in JSON must be rejected. */
    const char* neg_per_gate_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": { "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0], "route_map": [[0,0,0],[1,1,1]] },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7,
                         "gate_layer": -5 } ]
        }
    })";
    CHECK(load(w, n, n_layers, "v3-neg-pg-gl.gguf", neg_per_gate_json, "hyv4flash").rc < 0);

    const char* zero_per_gate_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": { "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0], "route_map": [[0,0,0],[1,1,1]] },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7,
                         "gate_layer": 0 } ]
        }
    })";
    CHECK(load(w, n, n_layers, "v3-zero-pg-gl.gguf", zero_per_gate_json, "hyv4flash").rc < 0);

    const char* neg_top_gl_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": { "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0], "route_map": [[0,0,0],[1,1,1]] },
        "token_gates": {
            "gate_layer": -5, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7 } ]
        }
    })";
    CHECK(load(w, n, n_layers, "v3-neg-top-gl.gguf", neg_top_gl_json, "hyv4flash").rc < 0);

    /* Geodesic cosine clamp packs mode_f=3.0f, is_cos=1.0f. */
    const char* geo_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "expert_inject_mode": ["geodesic_cosine_clamp", "additive"],
            "expert_target_cos": [0.35, 0.0]
        },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [
                { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0,
                  "phase_mask": 7, "inject_mode": "geodesic_cosine_clamp", "target_cos": 0.40 }
            ]
        }
    })";
    const Loaded ok_geo = load(w, n, n_layers, "v4-geodesic.gguf", geo_json, "hyv4flash");
    REQUIRE_EQ(ok_geo.rc, RAD_OK);
    CHECK_EQ(ok_geo.cv.cast_expert_mode[0], RAD_STEER_GEODESIC_COS);
    CHECK_NEAR(ok_geo.cv.cast_expert_target[(2 * 2 + 0) * 4 + 0], 3.0f, 1e-6);
    CHECK_NEAR(ok_geo.cv.cast_expert_target[(2 * 2 + 0) * 4 + 1], 0.35f, 1e-6);
    CHECK_NEAR(ok_geo.cv.cast_expert_target[(2 * 2 + 0) * 4 + 2], 1.0f, 1e-6);
    CHECK_NEAR(ok_geo.cv.cast_expert_target[(2 * 2 + 0) * 4 + 3], 1.0f, 1e-6);
    CHECK_EQ(ok_geo.cv.tgate_steer_mode[0], RAD_STEER_GEODESIC_COS);
    CHECK_NEAR(ok_geo.cv.tgate_target[(2 * 1 + 0) * 4 + 0], 1.0f, 1e-6);
    CHECK_NEAR(ok_geo.cv.tgate_target[(2 * 1 + 0) * 4 + 1], 3.0f, 1e-6);
    CHECK_NEAR(ok_geo.cv.tgate_target[(2 * 1 + 0) * 4 + 2], 0.40f, 1e-6);
    CHECK_NEAR(ok_geo.cv.tgate_target[(2 * 1 + 0) * 4 + 3], 1.0f, 1e-6);
}

TEST(cast_v3_single_stream_hc1_and_think_exit) {
    /* Single-stream (hc=1) CAST package with odd n_experts=3 and 1D/2D tensors. */
    const int64_t n = 16, n_layers = 5;
    GgufWriter w;
    w.strs = { { "general.architecture", "controlvector" }, { "controlvector.model_hint", "qwen35" } };
    w.ints = { { "controlvector.per_stream", 1 } };
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t)n, 0.0f), 1 });
    std::vector<float> rw((size_t)(3 * n), 0.0f);
    rw[0] = 1.0f; rw[(size_t)(n + 1)] = 1.0f; rw[(size_t)(2 * n + 2)] = 1.0f;
    w.tensors.push_back({ "router.w", rw, 3 });
    w.tensors.push_back({ "direction.2", std::vector<float>((size_t)(3 * n), 0.25f), 3 });
    w.tensors.push_back({ "tgate.mu", std::vector<float>((size_t)n, 0.0f), 1 });
    std::vector<float> tc((size_t)n, 0.0f);
    tc[0] = 1.0f;
    w.tensors.push_back({ "tgate.c", tc, 1 });
    w.tensors.push_back({ "tgate.dir.g0.2", std::vector<float>((size_t)n, 0.5f), 1 });

    const char* hc1_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 2],
        "cast": {
            "router_layer": 1, "n_routes": 3, "n_experts": 3,
            "router_bias": [0.0, 0.0, 0.0],
            "route_map": [[0, 1, 2], [1, 2, -1], [2, 0, 0]],
            "think_exit": {
                "enabled": true, "min_think_tokens": 100, "max_think_tokens": 200,
                "ramp_tokens": 100, "bias_start": 2.0, "bias_max": 12.0
            }
        },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 2], "scale": 1.0,
            "gates": [ { "name": "g0", "tau_lo": 0.1, "tau_hi": 0.5, "scale": 1.0, "sign": 1.0, "phase_mask": 7 } ]
        }
    })";
    const Loaded ok = load(w, n, n_layers, "v3-hc1.gguf", hc1_json, "qwen35");
    if (ok.rc != RAD_OK) std::fprintf(stderr, "hc1 load err: %s\n", ok.err.c_str());
    REQUIRE_EQ(ok.rc, RAD_OK);
    CHECK_EQ(ok.cv.hc_streams, 1);
    CHECK_EQ(ok.cv.rank, 3);
    CHECK(ok.cv.has_think_exit());

    /* Sampler </think> logit-bias helper: zero below floor, ramps above max_think_tokens, never
     * touches -inf grammar masks. */
    const rad::CastThinkExitConfig& te = ok.cv.cast_think_exit;
    CHECK_NEAR(rad::cast_think_exit_boost(te, true, 99, 0.0f), 0.0f, 1e-6);
    CHECK_NEAR(rad::cast_think_exit_boost(te, true, 150, 0.0f), 0.0f, 1e-6);
    CHECK_NEAR(rad::cast_think_exit_boost(te, true, 200, 0.0f), 2.0f, 1e-6);
    CHECK_NEAR(rad::cast_think_exit_boost(te, true, 250, 0.0f), 7.0f, 1e-6);
    CHECK_NEAR(rad::cast_think_exit_boost(te, true, 400, 0.0f), 12.0f, 1e-6);
    CHECK_NEAR(rad::cast_think_exit_boost(te, false, 400, 0.0f), 0.0f, 1e-6);

    float logits[4] = { 1.0f, -std::numeric_limits<float>::infinity(), 2.0f, 3.0f };
    CHECK(!rad::cast_think_exit_apply_logit(logits, 4, 10, 11, 5.0f));
    CHECK(rad::cast_think_exit_apply_logit(logits, 4, 10, 12, 5.0f));
    CHECK_NEAR(logits[2], 7.0f, 1e-6);
}

TEST(slotted_control_vector_fold_and_slots_reject_cast_mode) {
    rad::ControlVector cv;
    cv.n_layers = 4;
    cv.n_embd = 4;
    cv.first = 1;
    cv.last = 2;
    cv.user_scale = 1.0f;
    cv.mode = rad::CvecMode::Cast;
    cv.dir.assign(16, 0.5f);
    cv.norms.assign(4, 1.0f);
    cv.scales.assign(4, 1.0f);
    std::vector<float> rows;
    std::string err;
    CHECK(rad::control_vector_fold(cv, &rows, &err) < 0);
    CHECK(err.find("cast") != std::string::npos);

    rad::CvecSlots slots(2, "qwen35", 4, 4, { 1.0f, 1.0f, 1.0f, 1.0f }, true);
    err.clear();
    const int rc = slots.install("badcast", cv, [&](int, const std::vector<float>&, std::string*) {
        return RAD_OK;
    }, &err);
    CHECK_EQ(rc, RAD_E_UNSUPPORTED);
}

TEST(audit27_cast_tgate_c_subnormal_overflow_is_refused) {
    const int64_t n = 16, n_layers = 5;
    GgufWriter w;
    w.strs = { { "general.architecture", "controlvector" }, { "controlvector.model_hint", "qwen35" } };
    w.ints = { { "controlvector.per_stream", 1 } };
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t)n, 0.0f), 1 });
    std::vector<float> rw((size_t)(2 * n), 0.0f);
    rw[0] = 1.0f; rw[(size_t)(n + 1)] = 1.0f;
    w.tensors.push_back({ "router.w", rw, 2 });
    w.tensors.push_back({ "direction.2", std::vector<float>((size_t)(2 * n), 0.25f), 2 });
    w.tensors.push_back({ "tgate.mu", std::vector<float>((size_t)n, 0.0f), 1 });
    /* Subnormal tgate.c whose 1/norm overflows f32 to +Inf and produces NaN on 0.0f * Inf. */
    std::vector<float> tc((size_t)n, 0.0f);
    tc[0] = 1e-40f;
    w.tensors.push_back({ "tgate.c", tc, 1 });
    w.tensors.push_back({ "tgate.dir.g0.2", std::vector<float>((size_t)n, 0.5f), 1 });
    const char* json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 2],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 1], [1, 0]]
        },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 2], "scale": 1.0,
            "gates": [ { "name": "g0", "tau_lo": 0.1, "tau_hi": 0.5, "scale": 1.0, "sign": 1.0, "phase_mask": 7 } ]
        }
    })";
    const Loaded bad = load(w, n, n_layers, "v3-subnormal-tgate.gguf", json, "qwen35");
    CHECK(bad.rc < 0);
}

TEST(cast_think_exit_pid_and_hard_close_reserve) {
    rad::CastThinkExitConfig cfg;
    cfg.enabled               = true;
    cfg.min_think_tokens      = 512;
    cfg.pid_gate_index        = 0;
    cfg.pid_threshold         = 0.20f;
    cfg.pid_full              = 1.00f;
    cfg.max_think_tokens      = 2048;
    cfg.reserve_output_tokens = 256;
    cfg.ramp_tokens           = 256;
    cfg.bias_start            = 2.0f;
    cfg.bias_max              = 15.0f;
    cfg.sanitize();

    /* Below min_think_tokens with ample remaining budget: never fires, even with high pid_u. */
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, true, 100, 1.0f, 1.0f, 100, 4096), 0.0f, 1e-6);

    /* Past min_think_tokens: live pid_u triggers proportional ramp between bias_start and bias_max. */
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, true, 600, 0.10f, 1.0f, 600, 4096), 0.0f, 1e-6);
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, true, 600, 0.20f, 1.0f, 600, 4096), 2.0f, 1e-5);
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, true, 600, 0.60f, 1.0f, 600, 4096), 8.5f, 1e-5);
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, true, 600, 1.00f, 1.0f, 600, 4096), 15.0f, 1e-5);

    /* Soft ramp approaches reserve_output_tokens before hard close. */
    /* req_max_tokens=4096, reserve=256, ramp=256 => rstart=3584, hard-close at 3840. */
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, true, 1000, 0.0f, 1.0f, 3583, 4096), 0.0f, 1e-6);
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, true, 1000, 0.0f, 1.0f, 3584, 4096), 2.0f, 1e-5);
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, true, 1000, 0.0f, 1.0f, 3712, 4096), 8.5f, 1e-5);

    /* Hard-close fallback at remaining == reserve_output_tokens (gen >= 3840). */
    const float hc = rad::cast_think_exit_boost(cfg, true, 1000, 0.0f, 1.0f, 3840, 4096);
    CHECK(hc >= rad::kCastThinkExitHardCloseBias);

    /* Hard-close also protects small max_tokens (< min_think_tokens) from empty-answer exhaustion. */
    const float hc_small = rad::cast_think_exit_boost(cfg, true, 300, 0.0f, 1.0f, 768, 1024);
    CHECK(hc_small >= rad::kCastThinkExitHardCloseBias);

    /* Clamped eff_reserve = min(reserve_output_tokens, max(1, req_max_tokens / 2)) removes
     * discontinuity around req_max_tokens <= reserve_output_tokens (e.g. reserve=1024). */
    rad::CastThinkExitConfig cfg_big_res = cfg;
    cfg_big_res.reserve_output_tokens = 1024;
    cfg_big_res.min_think_tokens      = 0;
    CHECK(rad::cast_think_exit_boost(cfg_big_res, true, 255, 0.0f, 1.0f, 255, 512) < rad::kCastThinkExitHardCloseBias);
    CHECK(rad::cast_think_exit_boost(cfg_big_res, true, 256, 0.0f, 1.0f, 256, 512) >= rad::kCastThinkExitHardCloseBias);
    CHECK_NEAR(rad::cast_think_exit_boost(cfg_big_res, true, 255, 0.0f, 1.0f, 255, 1024), 0.0f, 1e-6);
    CHECK_NEAR(rad::cast_think_exit_boost(cfg_big_res, true, 256, 0.0f, 1.0f, 256, 1024), 2.0f, 1e-5);
    CHECK(rad::cast_think_exit_boost(cfg_big_res, true, 511, 0.0f, 1.0f, 511, 1024) < rad::kCastThinkExitHardCloseBias);
    CHECK(rad::cast_think_exit_boost(cfg_big_res, true, 512, 0.0f, 1.0f, 512, 1024) >= rad::kCastThinkExitHardCloseBias);
    CHECK(rad::cast_think_exit_boost(cfg_big_res, true, 512, 0.0f, 1.0f, 512, 1025) < rad::kCastThinkExitHardCloseBias);
    CHECK(rad::cast_think_exit_boost(cfg_big_res, true, 513, 0.0f, 1.0f, 513, 1025) >= rad::kCastThinkExitHardCloseBias);

    /* Never fires once out of think. */
    CHECK_NEAR(rad::cast_think_exit_boost(cfg, false, 1000, 1.0f, 1.0f, 3900, 4096), 0.0f, 1e-6);
}

TEST(per_request_reasoning_effort_and_tools_answer_bypass) {
    /* 1. Per-request reasoning_effort selects matching think_exit_by_effort entry,
     * including xhigh/max -> high and minimal -> low aliases, falling back when unset. */
    rad::ControlVector cv;
    cv.n_layers = 4;
    cv.n_embd   = 16;
    cv.cast_think_exit.enabled          = true;
    cv.cast_think_exit.min_think_tokens = 2048;
    cv.cast_think_exit.max_think_tokens = 4096;

    rad::CastThinkExitConfig low_cfg = cv.cast_think_exit;
    low_cfg.min_think_tokens = 256;
    low_cfg.max_think_tokens = 512;
    cv.cast_think_exit_by_effort["low"] = low_cfg;

    rad::CastThinkExitConfig high_cfg = cv.cast_think_exit;
    high_cfg.min_think_tokens = 4096;
    high_cfg.max_think_tokens = 8192;
    cv.cast_think_exit_by_effort["high"] = high_cfg;

    rad::Request req;
    const std::string server_effort = "high";
    const std::string& eff_fallback = !req.reasoning_effort.empty() ? req.reasoning_effort : server_effort;
    CHECK_EQ(cv.think_exit_for_effort(eff_fallback).max_think_tokens, 8192);
    req.reasoning_effort = "LOW";
    const std::string& eff_req = !req.reasoning_effort.empty() ? req.reasoning_effort : server_effort;
    CHECK_EQ(cv.think_exit_for_effort(eff_req).max_think_tokens, 512);
    CHECK_EQ(cv.think_exit_for_effort(eff_req).min_think_tokens, 256);
    CHECK_EQ(cv.think_exit_for_effort("xhigh").max_think_tokens, 8192);
    CHECK_EQ(cv.think_exit_for_effort("max").max_think_tokens, 8192);
    CHECK_EQ(cv.think_exit_for_effort("minimal").max_think_tokens, 512);

    /* 2. Opt-in tools-present Answer-phase bypass: disabled by default so agentic/TER vectors
     * and Answer-phase token gates stay active; enabled via cast.skip_answer_on_tools = true. */
    rad::CvecCastState st;
    rad::cvec_set_cast_mode(&st, true, 2, true, false, /*skip_answer_on_tools=*/false);

    rad::Request r;
    r.sp.use_control_vector = true;
    r.sp.reasoning.open     = 100;
    r.sp.reasoning.close    = 101;
    r.sp.reasoning.starts_open = false;
    r.prompt = { 1, 2, 3, 4 };
    r.output = { 100, 10, 11, 12, 101, 20, 21 };

    /* Default (skip_answer_on_tools=false): phase 4 remains active even with tools present. */
    r.has_tools = true;
    CHECK_EQ(rad::cvec_cast_phase(&r, 8, st), 4);
    CHECK_EQ(rad::cvec_cast_phase(&r, 9, st), 4);
    {
        rad::StepEntry e0{};
        e0.req = &r; e0.card = 7; e0.ctx_len = 4; e0.n_tokens = 1;
        rad::AdvCvecInit init0{};
        rad::cvec_fill_init(e0, st, &init0);
        CHECK_EQ(init0.skip_answer, 0);
    }

    /* Opt-in (skip_answer_on_tools=true): phase 4 bypassed on tools, phase 1/2/3 stay active. */
    rad::cvec_set_cast_mode(&st, true, 2, true, false, /*skip_answer_on_tools=*/true);

    r.has_tools = false;
    CHECK_EQ(rad::cvec_cast_phase(&r, 3, st), 1);
    CHECK_EQ(rad::cvec_cast_phase(&r, 5, st), 2);
    CHECK_EQ(rad::cvec_cast_phase(&r, 6, st), 3);
    CHECK_EQ(rad::cvec_cast_phase(&r, 8, st), 4);
    CHECK_EQ(rad::cvec_cast_phase(&r, 9, st), 4);

    r.has_tools = true;
    CHECK_EQ(rad::cvec_cast_phase(&r, 3, st), 1);
    CHECK_EQ(rad::cvec_cast_phase(&r, 5, st), 2);
    CHECK_EQ(rad::cvec_cast_phase(&r, 6, st), 3);
    CHECK_EQ(rad::cvec_cast_phase(&r, 8, st), 0);
    CHECK_EQ(rad::cvec_cast_phase(&r, 9, st), 0);

    rad::Request r_nothink = r;
    r_nothink.sp.reasoning.open  = -1;
    r_nothink.sp.reasoning.close = -1;
    CHECK_EQ(rad::cvec_cast_phase(&r_nothink, 3, st), 1);
    CHECK_EQ(rad::cvec_cast_phase(&r_nothink, 4, st), 0);
    r_nothink.has_tools = false;
    CHECK_EQ(rad::cvec_cast_phase(&r_nothink, 4, st), 4);

    rad::StepEntry e{};
    e.req = &r;
    e.card = 7;
    e.ctx_len = 4;
    e.n_tokens = 1;
    rad::AdvCvecInit init{};
    rad::cvec_fill_init(e, st, &init);
    CHECK_EQ(init.skip_answer, 1);

    rad::StepSlot S{};
    S.cvec_active      = init.active;
    S.cvec_slot        = init.slot;
    S.cvec_prompt_len  = init.prompt_len;
    S.cvec_think_after = init.think_after;
    S.cvec_open        = init.open;
    S.cvec_close       = init.close;
    S.cvec_known       = init.known;
    S.cvec_skip_answer = init.skip_answer;

    CHECK_EQ(rad::adv_cvec_flag(S, 5, 1 /* Think */, 1) & 0xF, 2);
    CHECK_EQ(rad::adv_cvec_flag(S, 6, 1 /* Think */, 2) & 0xF, 3);
    CHECK_EQ(rad::adv_cvec_flag(S, 8, 2 /* Done */,  3), 0);
    S.cvec_skip_answer = 0;
    CHECK_EQ(rad::adv_cvec_flag(S, 8, 2 /* Done */,  3) & 0xF, 4);
}

RAD_TEST_MAIN()
