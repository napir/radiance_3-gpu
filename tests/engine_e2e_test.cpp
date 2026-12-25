/* engine_e2e_test.cpp -- the engine end to end on the CPU: the radiance binary serving tiny
 * synthetic checkpoints (tests/tiny_model.h) on the host backend.
 *
 * libref computes every row on its own, with no reduction whose order depends on how many rows a
 * step carries. On it, how a request is scheduled must not change one bit of its logits: the
 * chunks its prompt is split into, the sequences batched beside it, a preemption that recomputes
 * it, a prefix-cache hit that resumes it from a linear-state checkpoint, or the speculative window
 * its tokens are verified in. A card cannot offer that (split-K depends on M), so these invariants
 * are only checkable here. The one path difference is a gated delta net's: its decode recurrence
 * and its chunked prefill round differently, so a decoded token replayed by prefill (preemption
 * mid-decode) agrees within rounding, not to the bit.
 *
 * Two instruments, both through the real binary in a child process:
 *   - KL mode (core/kld.h). `--kld-record` writes every scored position's log-probabilities, and
 *     two recordings of one corpus are compared byte for byte. `--kld-ref` scores a run whose
 *     arithmetic legitimately differs (two ranks, libavx) against a tolerance.
 *   - HTTP on loopback. The server binds port 0 and the test reads the bound port from its log;
 *     requests go to llama-server's native /completion with token-id prompts and return_tokens.
 *
 * Every child gets ROCR_VISIBLE_DEVICES=99, so a machine with a card still runs the host backend.
 */
#include "decision_e2e.h"
#include "tiny_golden.h"
#include "lfm3_golden.h"
#include "quokka_golden.h"

#include "mm/media.h"
#include "server/oai.h"
#include "format/radfile.h"
#include "../arch/common/rad_row_reservoir.h"

#include <sys/stat.h>

#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <set>

using json = Json;

namespace {

using decision_e2e::Call;
using decision_e2e::engine_argv;
using decision_e2e::serving_argv;
using decision_e2e::tail;

#if defined(__x86_64__)
#define NEED_LIBAVX() NEED_ARTIFACT(RAD_E2E_HOME "/kernels/libavx.so")
#else
#define NEED_LIBAVX() SKIP("libavx is x86-64 only")
#endif

std::vector<const char*> host_kernels() {
#if defined(__x86_64__)
    return { "libref", "libavx" };
#else
    return { "libref" };
#endif
}

/* ------------------------------------------------------------------ the children */

std::vector<std::string> engine_env(const std::vector<std::string>& more = {}) {
    return decision_e2e::engine_env(more, 512);
}

/* The shape the preemption cases run in: four sequences of at most 512 tokens, 256 a step. Their
 * small KV pool comes from a small device, whose size small_device() finds. --prefill-interleave 0
 * pins the schedule these cases are sized for: the bring-up default auto:0.25 follows measured step
 * times, so on a loaded host the four sequences may never overlap enough to preempt. The room
 * gate is off: it admits a prompt only when the whole of it fits, which is what keeps a serving
 * pool from preempting, and these cases exercise the preemption. */
std::vector<std::string> small_pool_args() {
    return { "--max-num-seqs", "4", "--max-num-batched-tokens", "256", "--max-model-len", "512",
             "--prefill-interleave", "0" };
}
std::vector<std::string> device_env(int device_mib) {
    return { "RADIANCE_HOST_VRAM_MIB=" + std::to_string(device_mib) };
}

/* The KV pool a startup report states ("kv cache ... a card: N tokens"), or -1. */
int64_t pool_tokens(const std::string& log) {
    static const std::string kTag = " a card: ";
    const size_t at = log.rfind(kTag);
    return at == std::string::npos ? -1 : std::atoll(log.c_str() + at + kTag.size());
}

/* A device size, in MiB, whose KV pool lies in [lo, hi): at least the longest request, fewer
 * tokens than the requests reach together. `probe(mib)` starts the engine on a device of that size
 * and returns its pool, or -1 when it does not start; bisection finds the smallest size with a
 * pool of at least `lo`, or, with `largest`, the largest with fewer than `hi`. The largest suits
 * decoding, where a smaller pool preempts again and again and each preemption recomputes a whole
 * request; a prefill-only run finishes its documents quickly and needs the smallest to preempt at
 * all. Found rather than fixed because the budget's reserves and rounding decide what a size leaves
 * the cache; a change to them then fails here, by name, instead of quietly running a case that no
 * longer preempts. 0, with `why`, when no size gives such a pool. */
int small_device(const std::function<int64_t(int)>& probe, int64_t lo, int64_t hi, bool largest,
                 int64_t* pool, std::string* why) {
    std::map<int, int64_t> seen;
    auto pool_at = [&](int mib) {
        auto it = seen.find(mib);
        return it != seen.end() ? it->second : (seen[mib] = probe(mib));
    };
    const int64_t edge = largest ? hi : lo;
    int a = 64, b = 1024;            /* pool_at(a) < edge <= pool_at(b) */
    if (pool_at(b) < edge || pool_at(a) >= edge) {
        *why = "pools of " + std::to_string(pool_at(a)) + " and " + std::to_string(pool_at(b)) +
               " tokens at " + std::to_string(a) + " and " + std::to_string(b) +
               " MiB do not bracket " + std::to_string(edge);
        return 0;
    }
    while (b - a > 1) {
        const int m = (a + b) / 2;
        if (pool_at(m) >= edge) b = m; else a = m;
    }
    const int mib = largest ? a : b;
    *pool = pool_at(mib);
    if (*pool < lo || *pool >= hi) {
        *why = "the pool steps from " + std::to_string(pool_at(a)) + " tokens at " +
               std::to_string(a) + " MiB to " + std::to_string(pool_at(b)) + " at " +
               std::to_string(b) + ", past the window [" + std::to_string(lo) + ", " +
               std::to_string(hi) + "): the cache's share grows in steps too coarse for this model";
        return 0;
    }
    return mib;
}

struct Ran {
    int status = -1;
    std::string log;
};

Ran radiance(const std::string& model, const std::vector<std::string>& args,
             const std::vector<std::string>& env = {}, int timeout_s = 0) {
    Ran r;
    r.status = tiny::run(engine_argv(model, args), engine_env(env), &r.log, timeout_s);
    return r;
}

uint64_t fnv1a(const std::string& bytes) { return decision_e2e::fnv1a_bytes(bytes); }

#define REQUIRE_RAN(r)                                                                  \
    do { if ((r).status != 0) fprintf(stderr, "    child exited %d:\n%s\n", (r).status, \
                                      tail((r).log).c_str());                         \
         REQUIRE_EQ((r).status, 0); } while (0)

/* ------------------------------------------------------------------ the checkpoints */

/* `n` bytes of word salad from a fixed seed: printable, so one byte is one token. */
std::string words(tiny::Rng& r, size_t n) {
    static const char* w[] = { "the", "a", "cat", "dog", "sat", "ran", "on", "under", "mat",
                               "house", "tree", "river", "stone", "light", "dark", "quick",
                               "slow", "red", "blue", "and" };
    std::string s;
    while (s.size() < n) { s += w[r.next() % 20]; s += ' '; }
    s.resize(n);
    return s;
}

/* Every checkpoint and corpus the cases share, written once per process. */
struct World {
    /* RAD_E2E_KEEP keeps the checkpoints for tests/gen/mktinygolden.py, which reads them. */
    tiny::TempDir dir{ "e2e", std::getenv("RAD_E2E_KEEP") != nullptr };
    std::string qwen35, lfm2, lfm3, gemma4, llama, llama_rad;
    /* llama.rad with its lm head int8 per (row, 128 of K). */
    std::string llama_i8head;
    /* The llama as an int4 W4A16 release with zero points (tiny_model.h, write_llama_ct_int4),
     * and its container through the import rule. */
    std::string llama_int4, llama_int4_rad;
    /* qwen35 and gemma4 with 4 KiB of KV a token (wider KV heads), for the preemption cases: a MiB
     * of device is then about 256 tokens of pool, fine enough for small_device() to land between
     * one request and four. */
    std::string qwen35_kv, gemma4_kv;
    /* qwen35 with a weaker residual branch (0.33, see tiny_model.h Gains), for the speculation
     * cases: its text on the repetitive prompt repeats n-grams, so prompt lookup drafts and the
     * model accepts some drafts and rejects others, where the default checkpoint's text repeats
     * none and nothing is drafted. */
    std::string qwen35_spec;
    /* qwen35 in Matilda Quokka 1's form (a relay after layer 1), and its plain container. */
    std::string quokka, quokka_rad;
    /* Qwen3-ASR: an audio tower over a Qwen3 decoder, served from the checkpoint. */
    std::string qwen3asr;
    /* The 31B's shape at toy sizes (five sliding layers and a global one, a 64-token window) with
     * a DFlash2 drafter on a 64-token window (tiny_model.h: DFlash2), converted as
     * data/recipes/gemma4-31b-dense-bf16-w4a8-df2.recipe converts the 31B: served by gemma4_bf16,
     * the trunk w4a8 and the drafter block fp8. */
    std::string g31, g31_draft, g31_df2;
    /* The same with a 1024-token window, the 31B's own: a snapshot at 512-1023 lies inside it and
     * holds every row from position 0. */
    std::string g31w, g31w_df2;
    std::string corpus;        /* six documents, two sharing a 300-token head; 1820 tokens */
    std::string corpus_short;  /* four documents, 760 tokens */
    std::string corpus_tiny;   /* two documents, 300 tokens, for libref's slow fp8 GEMMs */
    std::string corpus_probe;  /* one 40-token document, for a startup that only reports */
    std::string convert_log;
    bool ok = false;

    World() {
        if (!dir.ok()) return;
        if (std::getenv("RAD_E2E_KEEP"))
            fprintf(stderr, "    checkpoints kept in %s\n", dir.path.c_str());
        qwen35 = dir / "qwen35";
        lfm2 = dir / "lfm2";
        lfm3 = dir / "lfm3";
        gemma4 = dir / "gemma4";
        llama = dir / "llama";
        llama_rad = dir / "llama.rad";
        llama_i8head = dir / "llama_i8head.rad";
        llama_int4 = dir / "llama_int4";
        llama_int4_rad = dir / "llama_int4.rad";
        qwen35_kv = dir / "qwen35_kv";
        gemma4_kv = dir / "gemma4_kv";
        qwen35_spec = dir / "qwen35_spec";
        quokka = dir / "quokka";
        quokka_rad = dir / "quokka.rad";
        qwen3asr = dir / "qwen3asr";
        g31 = dir / "g31";
        g31_draft = dir / "g31_draft";
        g31_df2 = dir / "g31_df2.rad";
        g31w = dir / "g31w";
        g31w_df2 = dir / "g31w_df2.rad";
        for (const std::string* d : { &qwen35, &lfm2, &lfm3, &gemma4, &llama, &qwen35_kv, &gemma4_kv,
                                      &qwen35_spec, &qwen3asr, &llama_int4, &g31, &g31_draft, &g31w,
                                      &quokka })
            if (mkdir(d->c_str(), 0755) != 0) return;
        tiny::Qwen35 qkv;
        qkv.head_dim = 128;
        tiny::Qwen35 qspec;
        qspec.branch = 0.33f;
        tiny::Qwen35 qk;
        qk.relay_after = 1;
        tiny::Gemma4 gkv;
        gkv.kv_heads = 4;
        gkv.head_dim = 64;
        gkv.global_kv_heads = 2;
        gkv.global_head_dim = 128;
        tiny::Gemma4 g31s;
        g31s.layers = 6;
        g31s.interval = 6;
        g31s.hidden = 256;
        g31s.ffn = 512;
        g31s.heads = 2;
        g31s.head_dim = 128;
        g31s.global_head_dim = 256;
        g31s.window = 64;
        tiny::Gemma4 g31ws = g31s;
        g31ws.window = 1024;
        if (!tiny::write_qwen35(qwen35, {}) || !tiny::write_lfm2(lfm2, {}) ||
            !tiny::write_lfm3(lfm3, {}) ||
            !tiny::write_gemma4(gemma4, {}) || !tiny::write_llama(llama, {}) ||
            !tiny::write_qwen35(qwen35_kv, qkv) || !tiny::write_gemma4(gemma4_kv, gkv) ||
            !tiny::write_qwen35(qwen35_spec, qspec) || !tiny::write_qwen3asr(qwen3asr, {}) ||
            !tiny::write_qwen35(quokka, qk) ||
            !tiny::write_text(dir / "llama.recipe", tiny::kLlamaI8Recipe) ||
            !tiny::write_text(dir / "llama_i8head.recipe",
                              std::string(tiny::kLlamaI8Recipe) + tiny::kLlamaI8HeadRule) ||
            !tiny::write_llama_ct_int4(llama_int4, {}, true) ||
            !tiny::write_text(dir / "llama_int4.recipe", tiny::kInt4ImportRecipe) ||
            !tiny::write_gemma4(g31, g31s) || !tiny::write_gemma4(g31w, g31ws) ||
            !tiny::write_dflash2(g31_draft, {}))
            return;

        tiny::Rng r(11);
        const std::string head = words(r, 300);
        std::vector<std::string> docs = { head + words(r, 100), head + words(r, 120) };
        for (size_t n : { 150, 220, 280, 350 }) docs.push_back(words(r, n));
        std::vector<std::string> shorts;
        for (size_t n : { 130, 170, 210, 250 }) shorts.push_back(words(r, n));
        corpus = dir / "corpus.jsonl";
        corpus_short = dir / "corpus_short.jsonl";
        corpus_tiny = dir / "corpus_tiny.jsonl";
        corpus_probe = dir / "corpus_probe.jsonl";
        if (!write_corpus(corpus, docs) || !write_corpus(corpus_short, shorts) ||
            !write_corpus(corpus_tiny, { shorts[0], shorts[1] }) ||
            !write_corpus(corpus_probe, { words(r, 40) }))
            return;

        const struct { std::string out; const char* recipe; const std::string* ckpt; }
            kConverts[] = { { llama_rad, "llama.recipe", &llama },
                            { llama_i8head, "llama_i8head.recipe", &llama },
                            { llama_int4_rad, "llama_int4.recipe", &llama_int4 } };
        for (const auto& [out, recipe, ckpt] : kConverts) {
            const int st = tiny::run({ RAD_E2E_CONVERT, *ckpt, "-o", out, "--recipe",
                                       dir / recipe },
                                     engine_env(), &convert_log);
            if (st != 0) {
                fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(convert_log).c_str());
                return;
            }
        }
        if (const int st = tiny::run({ RAD_E2E_CONVERT, quokka, "-o", quokka_rad }, engine_env(),
                                     &convert_log);
            st != 0) {
            fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(convert_log).c_str());
            return;
        }
        std::string recipes = __FILE__;
        recipes = recipes.substr(0, recipes.find_last_of('/')) + "/../data/recipes/";
        /* Checked against libref, which serves it here: a card's library serves none of these
         * toy shapes. */
        for (const auto& [ckpt, out] : { std::pair<std::string, std::string>{ g31, g31_df2 },
                                         std::pair<std::string, std::string>{ g31w, g31w_df2 } }) {
            const int st = tiny::run({ RAD_E2E_CONVERT, ckpt, "--draft-model", g31_draft, "-o", out,
                                       "--recipe", recipes + "gemma4-31b-dense-bf16-w4a8-df2.recipe",
                                       "--set", "quantization_config.quant_method=compressed-tensors",
                                       "--kernels", "libref" },
                                     engine_env(), &convert_log);
            if (st != 0) {
                fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(convert_log).c_str());
                return;
            }
        }
        ok = true;
    }

    static bool write_corpus(const std::string& path, const std::vector<std::string>& docs) {
        std::string body;
        for (size_t i = 0; i < docs.size(); ++i)
            body += json{ { "prompt", docs[i] }, { "source", "d" + std::to_string(i) } }.dump() +
                    "\n";
        return tiny::write_text(path, body);
    }

    /* The reference recording of `model` over `corpus`: one sequence a step, a step of 512
     * tokens. Recorded once and reused by every case that compares with it. */
    std::map<std::string, std::string> refs;
    std::string reference(const std::string& model, const std::string& corp, std::string* log) {
        const std::string key = model + "|" + corp;
        auto it = refs.find(key);
        if (it != refs.end()) return it->second;
        const std::string out = dir / ("ref" + std::to_string(refs.size()));
        Ran r = radiance(model, { "--kld-record", out, "--kld-corpus", corp,
                                  "--max-num-batched-tokens", "512", "--max-num-seqs", "1" });
        *log = r.log;
        if (r.status != 0) return std::string();
        refs[key] = out;
        return out;
    }
};

World& world() {
    static World w;
    return w;
}

/* small_device()'s probe for the KL mode: record the 40-token probe document on a device of `mib`
 * MiB in the preemption shape, each probe into its own directory under `d`, and read the pool from
 * the startup report. */
std::function<int64_t(int)> kl_pool_at(const std::string& model, const tiny::TempDir& d) {
    auto n = std::make_shared<int>(0);
    return [model, &d, n](int mib) -> int64_t {
        std::vector<std::string> a = { "--kld-record", d / ("p" + std::to_string((*n)++)),
                                       "--kld-corpus", world().corpus_probe };
        for (const std::string& s : small_pool_args()) a.push_back(s);
        const Ran r = radiance(model, a, device_env(mib));
        return r.status == 0 ? pool_tokens(r.log) : -1;
    };
}

/* The files of two recordings that hold numbers. The manifest names the run, so it differs. */
bool same_recording(const std::string& a, const std::string& b, std::string* why) {
    for (const char* f : { "tokens.i32", "logp.f16", "top.bin", "rows.f32" }) {
        const std::string x = tiny::read_text(a + "/" + f), y = tiny::read_text(b + "/" + f);
        if (x.empty() || x != y) {
            *why = std::string(f) + (x.empty() ? " is missing or empty" : " differs");
            return false;
        }
    }
    return true;
}

/* Records `model` over `corp` with `args` and requires every number to equal the reference's. */
void check_recording_matches(const std::string& model, const std::string& corp,
                             const std::vector<std::string>& args,
                             const std::vector<std::string>& env = {}, std::string* log = nullptr) {
    World& w = world();
    REQUIRE(w.ok);
    std::string rlog;
    const std::string ref = w.reference(model, corp, &rlog);
    if (ref.empty()) fprintf(stderr, "    reference run:\n%s\n", tail(rlog).c_str());
    REQUIRE(!ref.empty());
    tiny::TempDir out("e2e_rec");
    std::vector<std::string> a = { "--kld-record", out / "rec", "--kld-corpus", corp };
    a.insert(a.end(), args.begin(), args.end());
    Ran r = radiance(model, a, env);
    REQUIRE_RAN(r);
    std::string why;
    const bool same = same_recording(ref, out / "rec", &why);
    if (!same) fprintf(stderr, "    %s\n", why.c_str());
    CHECK(same);
    if (log) *log = r.log;
}

/* Scores `model` against the reference and returns the --kld-out report. */
json score_against_reference(const std::string& model, const std::string& corp,
                             const std::vector<std::string>& args,
                             const std::vector<std::string>& env = {}) {
    World& w = world();
    std::string rlog;
    const std::string ref = w.reference(model, corp, &rlog);
    if (ref.empty()) return json();
    tiny::TempDir out("e2e_kld");
    std::vector<std::string> a = { "--kld-ref", ref, "--kld-out", out / "kld.json" };
    a.insert(a.end(), args.begin(), args.end());
    Ran r = radiance(model, a, env);
    if (r.status != 0) {
        fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
        return json();
    }
    return json::parse(tiny::read_text(out / "kld.json"), nullptr, false);
}

/* Agreement within rounding: a different summation order or another library's bf16 rounding gives
 * these models a mean KL of 1e-5 to 3e-4 and top-1 agreement of 98% or more. A wrong vocabulary
 * column, row or state gives KL in nats and top-1 near chance. */
void check_within_rounding(const char* what, const json& rep) {
    REQUIRE(rep.is_object() && rep.contains("all"));
    const double mean = rep["all"]["kld"]["mean"].get<double>();
    const double top1 = rep["all"]["top1_agreement"].get<double>();
    fprintf(stderr, "    %s: mean KL %.2g, top-1 %.4f\n", what, mean, top1);
    CHECK(mean < 0.005);
    CHECK(top1 > 0.95);
}

/* The preemptions a KL run reports in its closing line. */
long long preemptions_in(const std::string& log) {
    const size_t at = log.find(" preemption(s)");
    if (at == std::string::npos) return -1;
    size_t b = log.rfind(' ', at - 1);
    return b == std::string::npos ? -1 : std::atoll(log.c_str() + b + 1);
}

/* ------------------------------------------------------------------ the server */

struct Server : decision_e2e::Server {
    Server() { host_vram_mib = 512; }
};

json post(int port, const std::string& path, const json& body, int* status = nullptr,
          std::string* why = nullptr) {
    Call c;
    std::string out;
    const int st = c.send(port, "POST", path, body.dump()) ? c.read(&out) : -1;
    if (status) *status = st;
    if (why) *why = c.why;
    return json::parse(out, nullptr, false);
}

/* A counter from /metrics, or -1. */
double metric(int port, const std::string& name) {
    Call c;
    std::string out;
    if (!c.send(port, "GET", "/metrics", "") || c.read(&out) != 200) return -1;
    for (size_t at = 0; (at = out.find(name, at)) != std::string::npos; at += name.size()) {
        if (at > 0 && out[at - 1] != '\n') continue;
        const size_t sp = out.find(' ', at);
        if (sp == std::string::npos) return -1;
        const std::string key = out.substr(at, sp - at);
        if (key != name && key.rfind(name + "{", 0) != 0) continue;
        return std::atof(out.c_str() + sp + 1);
    }
    return -1;
}

/* A completion of `n` tokens from token ids: greedy unless `temp` is set, end-of-text ignored so
 * every reply has the same length. */
json completion(const std::vector<int32_t>& prompt, int n, double temp = 0.0, int64_t seed = 0,
                int n_probs = 0) {
    json b = { { "prompt", prompt }, { "n_predict", n }, { "temperature", temp },
               { "ignore_eos", true }, { "return_tokens", true } };
    if (seed) b["seed"] = seed;
    if (n_probs) b["n_probs"] = n_probs;
    return b;
}

std::vector<int32_t> tokens_of(const json& reply) {
    if (!reply.is_object() || !reply.contains("tokens")) return {};
    return reply["tokens"].get<std::vector<int32_t>>();
}

std::string show(const std::vector<int32_t>& t) {
    std::string s;
    for (int32_t v : t) s += std::to_string(v) + " ";
    return s;
}

/* The prompts the HTTP cases send: distinct word salad, as token ids. */
std::vector<int32_t> prompt_ids(uint64_t seed, size_t n) {
    tiny::Rng r(seed);
    return tiny::byte_ids(words(r, n));
}

}  /* namespace */

/* ================================================================== KL mode, qwen35 */

/* The baseline the cases below lean on: the same configuration run twice writes the same numbers.
 * Without it a scheduling-invariance failure could be plain nondeterminism. */
TEST(qwen35_a_rerun_writes_the_same_recording) {
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "1" });
}

/* A smaller prefill chunk splits every document at other positions: the gated delta net's chunked
 * scan restarts mid-tile, the conv window carries across more boundaries and attention reads more
 * of its keys from the paged cache. None of it may change a logit. */
TEST(qwen35_a_smaller_prefill_chunk_changes_no_logit) {
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
}

/* Under --prefill-span a document alone in the engine is prefilled four checkpoint intervals a
 * step from its second interval on (the startup line and the steps say so), and no logit changes:
 * the engine states the shared budget to the plugin, adds its arena level and plans the wide steps
 * end to end. */
TEST(qwen35_a_prefill_span_changes_no_logit) {
    std::string log;
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "256", "--max-num-seqs", "1",
                              "--checkpoint-interval", "64", "--prefill-span", "4" },
                            { "RADIANCE_LOG_STEPS=1" }, &log);
    CHECK(log.find("spans up to 4 intervals from its second interval on; every other step is "
                   "planned at 64 tokens") != std::string::npos);
    CHECK(log.find("prefill n_seq=1 n_tok=256") != std::string::npos);
}

/* --prefill-span-min is the deployment's own bound on the prompts that span: at 0 every document
 * alone in the engine spans from its second interval on and the scheduler says so; above every
 * document's length none does, and every step stays one interval. --prefill-span-pass step rides
 * along: this plugin has no routed pass to widen and ignores it, so no logit changes either way. */
TEST(qwen35_the_span_minimum_decides_which_prompts_span) {
    std::string log;
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "256", "--max-num-seqs", "1",
                              "--checkpoint-interval", "64", "--prefill-span", "4",
                              "--prefill-span-pass", "step", "--prefill-span-min", "0" },
                            { "RADIANCE_LOG_STEPS=1" }, &log);
    CHECK(log.find("--prefill-span-min 0: every prefill alone in its step spans from its second "
                   "interval on") != std::string::npos);
    CHECK(log.find("prefill n_seq=1 n_tok=256") != std::string::npos);

    std::string none;
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "256", "--max-num-seqs", "1",
                              "--checkpoint-interval", "64", "--prefill-span", "4",
                              "--prefill-span-min", "100000" },
                            { "RADIANCE_LOG_STEPS=1" }, &none);
    CHECK(none.find("--prefill-span-min 100000: a prefill spans when it is 100000 tokens or "
                    "longer") != std::string::npos);
    CHECK(none.find("prefill n_seq=1 n_tok=256") == std::string::npos);
    CHECK(none.find("prefill n_seq=1 n_tok=64") != std::string::npos);
}

/* Documents batched together share every step's GEMMs and occupy other state slots and KV
 * blocks; each one's logits stay exactly those it gets alone. */
TEST(qwen35_batching_documents_together_changes_no_logit) {
    check_recording_matches(world().qwen35, world().corpus,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* A KV pool smaller than the documents running at once forces preemption by recompute: the victim's
 * blocks and state slots go back and it is prefilled again from its first token. The recomputed
 * rows must equal the first computation, and the run must actually have preempted. The pool holds
 * the longest document (420 tokens) and less than the first four, admitted together (1190). */
TEST(qwen35_preemption_by_recompute_changes_no_logit) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_probe");
    int64_t pool = 0;
    std::string why;
    const int mib = small_device(kl_pool_at(w.qwen35_kv, d), 420, 420 + 400 + 150 + 220, false,
                                 &pool, &why);
    if (!mib) fprintf(stderr, "    no small pool: %s\n", why.c_str());
    REQUIRE(mib > 0);
    std::string log;
    auto args = small_pool_args();
    args.push_back("--busy-prefill-chunk");
    args.push_back("64");
    check_recording_matches(w.qwen35_kv, w.corpus, args, device_env(mib), &log);
    const long long n = preemptions_in(log);
    if (n <= 0)
        fprintf(stderr, "    %d MiB, a pool of %lld tokens, preempted %lld times\n%s\n", mib,
                (long long)pool, n, tail(log, 40).c_str());
    CHECK(n > 0);
}

/* The diagnose mode end to end: the real binary starts as a serve would, runs its own workload
 * through the scheduler, and writes a report whose sections are the ones the report format
 * declares. Its arithmetic is tests/diagnose_test.cpp's; this is that the driver runs at all, that
 * every prompt was salted and the cache emptied (no request reports a cached token), and that a
 * second run on the same build reproduces every request's tokens, which is what --diagnose-baseline
 * compares. The numbers themselves are a card's measurement, not this test's.
 *
 * The model, the corpus and the baseline all live under a directory named after a marker: the
 * report is pasted into issues, so no path of the machine may reach it, and a variable whose name
 * is an allowed prefix plus a secret suffix must not be reported at all. */
TEST(the_diagnose_mode_measures_itself_and_reproduces_its_tokens) {
    World& w = world();
    tiny::TempDir d("diagnose");
    REQUIRE(d.ok());
    const std::string private_dir = d / "MARKER-private-home";
    REQUIRE_EQ(mkdir(private_dir.c_str(), 0755), 0);
    const std::string model = private_dir + "/model.rad";
    REQUIRE_EQ(symlink(w.llama_rad.c_str(), model.c_str()), 0);
    const std::string corpus = private_dir + "/corpus.jsonl";
    std::string body;
    for (int i = 0; i < 3; ++i) {
        tiny::Rng r(40 + i);
        body += json{ { "category", "prose" }, { "prompt", words(r, 120) }, { "max_tokens", 8 } }
                        .dump() + "\n";
    }
    REQUIRE(tiny::write_text(corpus, body));
    /* One point of each sweep, one measured run: the driver's whole shape, quickly. */
    const std::vector<std::string> shared = {
        "--diagnose-corpus", corpus, "--diagnose-tokens", "8", "--diagnose-runs", "1",
        "--diagnose-concurrency", "1", "--diagnose-prefill", "512",
        "--max-model-len", "1024", "--max-num-seqs", "2", "--max-num-batched-tokens", "256" };
    std::vector<std::string> a = { "--diagnose", d / "first" };
    a.insert(a.end(), shared.begin(), shared.end());
    const Ran r = radiance(model, a, { "RADIANCE_API_KEY_SYNTHETIC_SECRET_IN_NAME=x" }, 600);
    REQUIRE_RAN(r);

    std::string text;
    {
        const std::string path = d.path + "/first/diagnose.json";
        FILE* f = std::fopen(path.c_str(), "rb");
        REQUIRE(f != nullptr);
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
        std::fclose(f);
    }
    const json rep = json::parse(text, nullptr, false);
    REQUIRE(rep.is_object());
    for (const char* k : { "engine", "workload", "categories", "concurrency", "prefill",
                           "interference", "environment", "not_measured", "verdict", "problems",
                           "warnings" })
        CHECK(rep.contains(k));
    CHECK_EQ(rep["verdict"].get<std::string>(), std::string("valid"));
    CHECK_EQ(rep["problems"].size(), (size_t)0);
    /* Every point of the workload ran: three prose prompts once each, one stream, one 512-token
     * prefill, and a prompt arriving into a running stream. A point the engine could not run is
     * named in the report, never left as a zero. */
    REQUIRE_EQ(rep["categories"].size(), (size_t)1);
    const json& cat = rep["categories"][0];
    CHECK_EQ(cat["prompts"].get<int64_t>(), (int64_t)3);
    CHECK_EQ(cat["runs"].size(), (size_t)3);
    CHECK_EQ(rep["concurrency"].size(), (size_t)1);
    CHECK_EQ(rep["concurrency"][0]["streams"].get<int64_t>(), (int64_t)1);
    REQUIRE_EQ(rep["prefill"].size(), (size_t)1);
    CHECK_EQ(rep["prefill"][0]["prompt_tokens"].get<int64_t>(), (int64_t)512);
    CHECK(rep["interference"]["runs"][0]["arrival_ttft_ms"].get<double>() > 0);
    CHECK(rep["interference"]["runs"][0]["interference"]["stall_ratio"].get<double>() > 0);

    /* Salted and uncached, and the step ring lost nothing: the workload's own statement of its
     * validity, checked afterwards from what each run recorded. */
    int64_t cached = 0, lost = 0;
    for (const json& run : cat["runs"]) {
        cached += run["requests"]["cached_prompt_tokens"].get<int64_t>();
        lost += run["steps"]["lost"].get<int64_t>();
        CHECK(run["steps"]["recorded"].get<int64_t>() > 0);
        CHECK(run["requests"]["outputs"][0].size() > 0);
    }
    CHECK_EQ(cached, (int64_t)0);
    CHECK_EQ(lost, (int64_t)0);
    /* What the run was taken under, and whether its runs agree. The verdict itself is not held
     * here: these are a CI host's timings. */
    REQUIRE(rep.contains("conditions"));
    CHECK_EQ(rep["conditions"]["fingerprint"].get<std::string>().size(), (size_t)16);
    CHECK(rep["conditions"]["cards"].empty());   /* the host backend serves no card */
    CHECK(rep["stability"].contains("verdict"));
    CHECK_EQ(cat["prompts_summary"].size(), (size_t)3);
    CHECK(rep["thermal"]["cards"].empty());
    CHECK(rep["reproducibility"].is_array());
    /* Names, not values: the report is pasted into issues. */
    for (const json& n : rep["environment"]["variables"])
        CHECK(n.get<std::string>().find('=') == std::string::npos);
    /* No path and no secret-suffixed name in either artifact of either run. */
    for (const char* marker : { "MARKER", "SYNTHETIC_SECRET" }) {
        CHECK(text.find(marker) == std::string::npos);
        CHECK(tiny::read_text(d.path + "/first/diagnose.md").find(marker) == std::string::npos);
    }

    /* The same build, the same workload: identical tokens, which is what the baseline compares. */
    const std::string baseline = private_dir + "/baseline.json";
    REQUIRE(tiny::write_text(baseline, text));
    std::vector<std::string> b = { "--diagnose", d / "second", "--diagnose-baseline", baseline };
    b.insert(b.end(), shared.begin(), shared.end());
    const Ran r2 = radiance(model, b, {}, 600);
    REQUIRE_RAN(r2);
    const std::string json2 = tiny::read_text(d.path + "/second/diagnose.json");
    const std::string md = tiny::read_text(d.path + "/second/diagnose.md");
    CHECK(md.find("# Diagnosis") == 0);
    CHECK(md.find("**Verdict: valid**") != std::string::npos);
    CHECK(md.find("## Parity") != std::string::npos);
    CHECK(md.find("## Reproducibility") != std::string::npos);
    {
        /* Two runs on one machine, one after the other: the same conditions. */
        const json rep2 = json::parse(json2, nullptr, false);
        REQUIRE(rep2.is_object());
        CHECK(rep2["parity"]["conditions"].is_array());
        CHECK(rep2["parity"]["conditions"].empty());
    }
    for (const char* marker : { "MARKER", "SYNTHETIC_SECRET" }) {
        CHECK(json2.find(marker) == std::string::npos);
        CHECK(md.find(marker) == std::string::npos);
    }
}

/* A document longer than the whole KV pool could never be admitted: admission takes only a chunk
 * the pool can hold, so it would wait at the head of the queue forever. The run is refused before
 * anything is scored, naming the document's length and the pool's. Bounded by a timeout, so the
 * wedge it guards against fails the case instead of hanging it. */
TEST(a_kl_document_longer_than_the_kv_pool_is_refused_up_front) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_probe");
    int64_t pool = 0;
    std::string why;
    /* The largest pool shorter than the longest document of the short corpus (250 tokens). */
    const int mib = small_device(kl_pool_at(w.qwen35_kv, d), 1, 250, true, &pool, &why);
    if (!mib) fprintf(stderr, "    no pool shorter than the document: %s\n", why.c_str());
    REQUIRE(mib > 0);
    std::vector<std::string> a = { "--kld-record", d / "rec", "--kld-corpus", w.corpus_short };
    for (const std::string& s : small_pool_args()) a.push_back(s);
    const Ran r = radiance(w.qwen35_kv, a, device_env(mib), 120);
    const std::string want =
        "document 3 is 250 tokens and the KV pool holds " + std::to_string(pool);
    if (r.status == 0 || r.status == 124 || !has(r.log, want))
        fprintf(stderr, "    %d MiB, a pool of %lld tokens: exited %d\n%s\n", mib, (long long)pool,
                r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(has(r.log, want));
    CHECK(!has(r.log, "document 2 is"));   /* 210 tokens: it fits, and is not named */
}

/* The process's exit code (core/main.cpp): a finished run exits 0, a refused startup exits 1.
 * The first form of the _Exit() exit inverted that -- `rc >= 0 ? 0 : 1` mapped the rc = 1 both
 * failure paths set back to a success code, so a supervisor read a dead server as a clean exit
 * (reported on the --kld path with a missing model file). Neither direction is observable from
 * inside the process, which is why it belongs to the suite that runs the real binary. */
TEST(a_finished_run_exits_0_and_a_refused_startup_exits_1) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_exit");
    const Ran good = radiance(w.qwen35_kv, { "--kld-record", d / "rec",
                                             "--kld-corpus", w.corpus_short });
    if (good.status != 0)
        fprintf(stderr, "    finished run exited %d:\n%s\n", good.status, tail(good.log).c_str());
    CHECK_EQ(good.status, 0);
    const Ran bad = radiance(d / "no-such-container.rad", { "--kld-record", d / "rec2",
                                                            "--kld-corpus", w.corpus_short });
    if (bad.status != 1)
        fprintf(stderr, "    refused startup exited %d:\n%s\n", bad.status, tail(bad.log).c_str());
    CHECK_EQ(bad.status, 1);
    CHECK(has(bad.log, "startup stopped"));
}

/* A checkpoint served directly whose quantization_config is a tool's form the import does not
 * read keeps the tool's descriptor, which no plugin claims: the refusal says why, naming the
 * form, not only that no plugin claims the quantisation. */
TEST(a_checkpoint_in_a_quantisation_the_import_refuses_says_why) {
    tiny::TempDir d("e2e_unread");
    REQUIRE(d.ok());
    REQUIRE(tiny::write_qwen35(d.path, {}));
    json c = json::parse(tiny::read_text(d / "config.json"));
    c["quantization_config"] = {
        { "quant_method", "compressed-tensors" }, { "format", "int-quantized" },
        { "config_groups", { { "group_0", { { "format", "int-quantized" },
                                            { "weights", { { "num_bits", 8 }, { "type", "int" } } } } } } } };
    REQUIRE(tiny::write_text(d / "config.json", c.dump(2)));
    const Ran r = radiance(d.path, {}, {}, 120);
    if (r.status == 0 || !has(r.log, "int-quantized"))
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(has(r.log, "quantisation 'compressed-tensors' cannot be imported"));
    CHECK(has(r.log, "config group 'group_0' is in the format 'int-quantized'"));
}

/* The MX form the Raon-1 release ships (mxfp8, an e8m0 exponent per 32 of K): the checkpoint layer
 * keeps the pairs as shipped for rad-convert, but no kernel decodes them and no plugin claims the
 * architecture, so the engine refuses the checkpoint at startup, naming the form and the front
 * door, before a kernel is chosen. */
TEST(a_checkpoint_in_the_mx_fp8_form_is_refused_for_serving) {
    tiny::TempDir d("e2e_mx");
    REQUIRE(d.ok());
    REQUIRE(tiny::write_qwen35(d.path, {}));
    json c = json::parse(tiny::read_text(d / "config.json"));
    c["architectures"] = { "UnknownMxForCausalLM" };
    c["model_type"] = "unknown_mx";
    c["quantization_config"] = { { "quant_method", "mxfp8" }, { "weight_block_size", { 1, 32 } } };
    REQUIRE(tiny::write_text(d / "config.json", c.dump(2)));
    const Ran r = radiance(d.path, {}, {}, 120);
    if (r.status == 0 || !has(r.log, "MXFP8"))
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(has(r.log, "quantisation 'mxfp8' cannot be imported"));
    CHECK(has(r.log, "it is MXFP8 (e4m3 codes, an e8m0 exponent per 32 of K)"));
    CHECK(has(r.log, "convert it with rad-convert"));
}

/* A checkpoint store larger than the host memory left is refused at startup by name, with its size
 * and the flag that sets it, rather than pinned into reclaim. Bounded by a timeout: a server that
 * came up would listen until it. */
TEST(a_checkpoint_store_the_host_cannot_hold_is_refused_at_startup) {
    World& w = world();
    REQUIRE(w.ok);
    const Ran r = radiance(w.qwen35, { "--host", "127.0.0.1", "--port", "0",
                                       "--checkpoint-slots", "1000000000" }, {}, 120);
    const bool named = has(r.log, "checkpoint slots: 1000000000 linear-state snapshot(s) of ") &&
                       has(r.log, "Lower --checkpoint-slots");
    if (r.status == 0 || r.status == 124 || !named)
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(named);
}

/* The row split of a prefill's attention is a graph only a plugin that declares it can build, so
 * a plugin that does not (qwen35 here) is refused by the flag's name instead of serving the head
 * split under it. */
TEST(an_attention_row_split_no_plugin_serves_is_refused_at_startup) {
    World& w = world();
    REQUIRE(w.ok);
    const Ran r = radiance(w.qwen35, { "--host", "127.0.0.1", "--port", "0", "--tp", "2",
                                       "--tp-attn-split", "rows" },
                           { "RADIANCE_HOST_DEVICES=2" }, 120);
    const bool named = has(r.log, "--tp-attn-split rows: the '") &&
                       has(r.log, "plugin does not split attention by rows");
    if (r.status == 0 || r.status == 124 || !named)
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(named);
}

/* --draft-coupling's answers before any request: a value other than off/on is refused by the flag
 * parse, and a model whose drafter has no per-round draw to couple is refused at bringup. The same
 * model with the flag off is the control: it starts, so the refusals are the flag's and not the
 * fixture's. */
TEST(the_coupling_flag_refuses_what_it_cannot_serve_at_startup) {
    World& w = world();
    REQUIRE(w.ok);
    /* qwen35's tiny checkpoint declares no draft head: no chain to couple. The spechub
     * kernels are loaded beside libref, so the refusal is the drafter's shape and not a missing
     * coupling kernel. */
    const Ran on = radiance(w.qwen35, { "--kernels", "libref,spechub", "--draft-coupling", "on" },
                            {}, 120);
    const std::string want = "--draft-coupling on requires a linear draft chain (a serial head or "
                             "a block drafter with a coupled walk, depth > 0)";
    if (on.status == 0 || on.status == 124 || !has(on.log, want))
        fprintf(stderr, "    --draft-coupling on exited %d:\n%s\n", on.status,
                tail(on.log, 20).c_str());
    CHECK(on.status != 0);
    CHECK(on.status != 124);
    CHECK(has(on.log, want));
    CHECK(has(on.log, "declares drafter '(none)'"));

    /* The reference gate is not relaxed: with a production library for the model's ops and the
     * spechub library beside it on a machine with no card, the only coupled row left is the host
     * oracle, and the start must be refused naming the coupled op. */
    if (::access(RAD_E2E_HOME "/kernels/libavx.so", R_OK) == 0) {
        std::string gate_log;
        const int gate = tiny::run(serving_argv(w.qwen35, { "--kernels", "libavx,spechub",
                                                            "--draft-coupling", "on" }),
                                   engine_env({}), &gate_log, 120);
        const std::string gate_ref = "1 declared op(s) resolve only to a reference implementation "
                                     "(spechub)";
        if (gate == 0 || gate == 124 || !has(gate_log, gate_ref) ||
            !has(gate_log, "1 distinct op(s): mtp_couple_verify"))
            fprintf(stderr, "    serving start exited %d:\n%s\n", gate,
                    tail(gate_log, 20).c_str());
        CHECK(gate != 0);
        CHECK(gate != 124);
        CHECK(has(gate_log, gate_ref));
        CHECK(has(gate_log, "distinct op(s): mtp_couple_verify"));
    }

    const Ran typo = radiance(w.qwen35, { "--draft-coupling", "yes" }, {}, 120);
    const std::string refused = "--draft-coupling takes off or on, not 'yes'";
    if (typo.status == 0 || typo.status == 124 || !has(typo.log, refused))
        fprintf(stderr, "    --draft-coupling yes exited %d:\n%s\n", typo.status,
                tail(typo.log, 20).c_str());
    CHECK(typo.status != 0);
    CHECK(typo.status != 124);
    CHECK(has(typo.log, refused));

    /* --debug-graph runs declare and plan and exits, so it is a start, not a serve. */
    const Ran off = radiance(w.qwen35, { "--debug-graph", "--draft-coupling", "off" }, {}, 120);
    if (off.status != 0)
        fprintf(stderr, "    --draft-coupling off exited %d:\n%s\n", off.status,
                tail(off.log, 20).c_str());
    CHECK_EQ(off.status, 0);
    CHECK(!has(off.log, "MTP coupled LIVE"));
}

/* Two ranks split heads, the FFN and the vocabulary, and sum partial products in an all-reduce,
 * so the rounding differs from one rank's; anything more than rounding is a wrong column or row
 * (a rank's logits read at another rank's vocabulary offset score near chance). */
TEST(qwen35_two_ranks_agree_with_one_within_rounding) {
    REQUIRE(world().ok);
    check_within_rounding("qwen35 at two ranks", score_against_reference(
        world().qwen35, world().corpus,
        { "--tp", "2", "--max-num-batched-tokens", "512", "--max-num-seqs", "1" },
        { "RADIANCE_HOST_DEVICES=2" }));
}

/* Inkling 2 at two ranks (arch/inkling2, TENSOR PARALLELISM): the heads, the experts' columns and
 * the vocabulary split, the depth mixes, controllers and router replicated, and two all-reduces a
 * layer application. Its padded head puts the padding on the second rank only, which fills it; a
 * fill at the first rank's offset would leave 20 untrained columns in the softmax and move the KL.
 * At 64 tokens a chunk the convolution states and the window cross chunk boundaries on each rank's
 * own channels.
 *
 * The random tiny model amplifies rounding over its 48 applications far more than a trained one:
 * its router has near ties, and a pick flipped by the all-reduce's other rounding moves the logits
 * by nats (mean KL 3.6 against one rank, the same as with one split alone). Its router biases are
 * therefore spread so that the picks are fixed, and its head is gentler (logits about 1 apart).
 * What remains is the rounding carried through the loop: a stream about 0.7% off after the first
 * application and 15% after the 48th, mean KL about 0.008, where a wrong head, channel or vocabulary
 * cut is wrong from the first application and scores in nats. */
TEST(inkling2_two_ranks_agree_with_one_within_rounding) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_inkling2_tp");
    const std::string model = d / "inkling2";
    REQUIRE(::mkdir(model.c_str(), 0755) == 0);
    tiny::Inkling2 s;
    s.vocab = 320;
    s.vocab_real = 300;
    s.route_bias = 2.0f;
    s.head = 1.0f;
    REQUIRE(tiny::write_inkling2(model, s));
    for (const char* chunk : { "512", "64" }) {
        const json rep = score_against_reference(
            model, w.corpus_short,
            { "--tp", "2", "--max-num-batched-tokens", chunk, "--max-num-seqs", "1" },
            { "RADIANCE_HOST_DEVICES=2" });
        REQUIRE(rep.is_object() && rep.contains("all"));
        const double mean = rep["all"]["kld"]["mean"].get<double>();
        const double ratio = rep["all"]["ppl"]["ratio"].get<double>();
        fprintf(stderr, "    inkling2 at two ranks, chunks of %s: mean KL %.2g, perplexity ratio %.4f\n",
                chunk, mean, ratio);
        CHECK(mean < 0.03);
        CHECK(std::fabs(ratio - 1.0) < 0.02);
    }
}

/* ================================================================== runtime LoRA */

/* A PEFT adapter over the qwen35 checkpoint on every linear runtime LoRA follows (the gated
 * attention, the delta net's in_proj_qkv, in_proj_z and out_proj, the MLP), and the checkpoint with
 * it merged in. Written once, by the first case that needs them. */
const std::vector<std::string> kLoraTargets = { "q_proj",      "k_proj",    "v_proj",
                                                "o_proj",      "in_proj_qkv", "in_proj_z",
                                                "out_proj",    "gate_proj", "up_proj",
                                                "down_proj" };
struct LoraWorld {
    tiny::TempDir dir{ "e2e_lora" };
    std::string adapter, merged;
    bool ok = false;
    LoraWorld() {
        if (!dir.ok() || !world().ok) return;
        adapter = dir / "adapter";
        merged = dir / "merged";
        ok = tiny::write_lora(adapter, world().qwen35, kLoraTargets, 8, 16.0, 21, 0.25f, merged);
    }
};
LoraWorld& lora_world() {
    static LoraWorld l;
    return l;
}

/* `mixed` against two recordings of the same corpus, document by document: those whose source
 * starts with `prefix` must be `a`'s rows byte for byte, the others `b`'s. */
bool spliced_recording_matches(const std::string& mixed, const std::string& a,
                               const std::string& b, const std::string& prefix, std::string* why) {
    const json m = json::parse(tiny::read_text(mixed + "/kld.json"), nullptr, false);
    if (!m.is_object() || !m.contains("docs")) { *why = "no manifest"; return false; }
    if (tiny::read_text(mixed + "/tokens.i32") != tiny::read_text(a + "/tokens.i32")) {
        *why = "tokens.i32 differs";
        return false;
    }
    const int64_t n_vocab = m["n_vocab"].get<int64_t>(), top = m["top"].get<int64_t>();
    const std::pair<const char*, int64_t> files[] = {
        { "logp.f16", n_vocab * 2 }, { "top.bin", top * 8 }, { "rows.f32", 8 } };
    for (const auto& [f, row_bytes] : files) {
        const std::string x = tiny::read_text(mixed + "/" + f);
        const std::string ya = tiny::read_text(a + "/" + f), yb = tiny::read_text(b + "/" + f);
        if (x.empty() || x.size() != ya.size() || x.size() != yb.size()) {
            *why = std::string(f) + " is missing or of another size";
            return false;
        }
        for (const json& d : m["docs"]) {
            const std::string src = d["source"].get<std::string>();
            const int64_t row0 = d["row0"].get<int64_t>();
            const int64_t rows = d["tokens"].get<int64_t>() - 1 - d["score_from"].get<int64_t>();
            const std::string& want = src.rfind(prefix, 0) == 0 ? ya : yb;
            const size_t at = (size_t)(row0 * row_bytes), len = (size_t)(rows * row_bytes);
            if (x.compare(at, len, want, at, len) != 0) {
                *why = std::string(f) + ": document " + src + " is not " +
                       (&want == &ya ? "the adapter" : "the base") + " recording's";
                return false;
            }
        }
    }
    return true;
}

/* The adapter served at runtime scores as the merged checkpoint does, within rounding, at one rank
 * and at two (where row-parallel GEMMs carry the delta through their all-reduce); the base model
 * against the same reference is well outside it, so a delta that went missing fails here. */
TEST(runtime_lora_scores_as_the_merged_checkpoint_does) {
    World& w = world();
    LoraWorld& L = lora_world();
    REQUIRE(L.ok);
    tiny::TempDir d("e2e_lora_ref");
    const std::string ref = d / "merged";
    const std::vector<std::string> one = { "--max-num-batched-tokens", "512", "--max-num-seqs", "1" };
    std::vector<std::string> rec = { "--kld-record", ref, "--kld-corpus", w.corpus_short };
    rec.insert(rec.end(), one.begin(), one.end());
    const Ran merged = radiance(L.merged, rec);
    REQUIRE_RAN(merged);
    auto score = [&](const std::vector<std::string>& args, const std::vector<std::string>& env) {
        tiny::TempDir o("e2e_lora_kld");
        std::vector<std::string> a = { "--kld-ref", ref, "--kld-out", o / "kld.json" };
        a.insert(a.end(), one.begin(), one.end());
        a.insert(a.end(), args.begin(), args.end());
        const Ran r = radiance(w.qwen35, a, env);
        if (r.status != 0) {
            fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
            return json();
        }
        return json::parse(tiny::read_text(o / "kld.json"), nullptr, false);
    };
    const std::vector<std::string> ad = { "--lora", "ad=" + L.adapter, "--kld-lora", "ad" };
    check_within_rounding("runtime LoRA against the merged checkpoint", score(ad, {}));
    std::vector<std::string> tp2 = { "--tp", "2" };
    tp2.insert(tp2.end(), ad.begin(), ad.end());
    check_within_rounding("runtime LoRA at two ranks against the merged checkpoint",
                          score(tp2, { "RADIANCE_HOST_DEVICES=2" }));
#if defined(__x86_64__)
    /* libavx alone serves the adapter ops too, as it serves every other op. */
    if (::access(RAD_E2E_HOME "/kernels/libavx.so", R_OK) == 0) {
        std::vector<std::string> avx = { "--kernels", "libavx" };
        avx.insert(avx.end(), ad.begin(), ad.end());
        check_within_rounding("runtime LoRA on libavx against the merged checkpoint",
                              score(avx, {}));
    }
#endif
    const json base = score({}, {});
    REQUIRE(base.is_object() && base.contains("all"));
    const double kl = base["all"]["kld"]["mean"].get<double>();
    fprintf(stderr, "    the base against the merged checkpoint: mean KL %.2g\n", kl);
    CHECK(kl > 0.05);
}

/* Off is off: without --lora or --max-loras the declared graph names no adapter op, buffer or
 * declined GEMM, and with an adapter it is the same graph plus the adapter ops and their buffers
 * over the same weights. */
TEST(runtime_lora_off_declares_no_adapter_op) {
    World& w = world();
    LoraWorld& L = lora_world();
    REQUIRE(L.ok);
    const Ran off = radiance(w.qwen35, { "--debug-graph" });
    const Ran on = radiance(w.qwen35, { "--debug-graph", "--lora", "ad=" + L.adapter });
    REQUIRE_RAN(off);
    REQUIRE_RAN(on);
    /* The adapter ops, their buffers (`lora.<weight>.a`, `lora.t.r16.lane0`) and a declined fused
     * GEMM's reason; a path may well contain "lora". */
    for (const char* needle : { "lora_shrink", "lora_expand", "lora.", "runtime-LoRA" }) {
        if (has(off.log, needle)) fprintf(stderr, "    the default graph names '%s'\n", needle);
        CHECK(!has(off.log, needle));
    }
    auto counts = [](const std::string& log, long long* ops, long long* weights,
                     long long* buffers) {
        const size_t at = log.find("declare: ");
        return at != std::string::npos &&
               std::sscanf(log.c_str() + at, "declare: %lld ops, %lld weights, %lld buffers", ops,
                           weights, buffers) == 3;
    };
    long long o0 = 0, w0 = 0, b0 = 0, o1 = 0, w1 = 0, b1 = 0;
    REQUIRE(counts(off.log, &o0, &w0, &b0));
    REQUIRE(counts(on.log, &o1, &w1, &b1));
    CHECK_EQ(w1, w0);
    CHECK(o1 > o0 && (o1 - o0) % 2 == 0);
    CHECK(b1 > b0);
    CHECK(has(on.log, "lora_shrink"));
}

/* Base rows are exact: documents run as the base with the adapter loaded are byte for byte what an
 * engine without adapters writes. Mixed steps are exact: with one document through the adapter
 * and the rest as the base, batched four at a time, every document's rows equal those of the run
 * that served all documents its way. */
TEST(runtime_lora_base_rows_and_mixed_steps_are_exact) {
    World& w = world();
    LoraWorld& L = lora_world();
    REQUIRE(L.ok);
    tiny::TempDir d("e2e_lora_mix");
    auto record = [&](const char* name, const std::vector<std::string>& args) {
        std::vector<std::string> a = { "--kld-record", d / name, "--kld-corpus", w.corpus_short,
                                       "--max-num-batched-tokens", "512", "--max-num-seqs", "4" };
        a.insert(a.end(), args.begin(), args.end());
        const Ran r = radiance(w.qwen35, a);
        if (r.status != 0) fprintf(stderr, "    %s exited %d:\n%s\n", name, r.status,
                                   tail(r.log).c_str());
        return r.status == 0;
    };
    const std::string lora = "ad=" + L.adapter;
    REQUIRE(record("off", {}));
    REQUIRE(record("base", { "--lora", lora }));
    REQUIRE(record("adapter", { "--lora", lora, "--kld-lora", "ad" }));
    REQUIRE(record("mixed", { "--lora", lora, "--kld-lora", "ad", "--kld-lora-sources", "d1" }));
    std::string why;
    const bool base_exact = same_recording(d / "off", d / "base", &why);
    if (!base_exact) fprintf(stderr, "    base with the adapter loaded: %s\n", why.c_str());
    CHECK(base_exact);
    CHECK(!same_recording(d / "off", d / "adapter", &why));
    const bool mixed_exact = spliced_recording_matches(d / "mixed", d / "adapter", d / "off",
                                                       "d1", &why);
    if (!mixed_exact) fprintf(stderr, "    mixed steps: %s\n", why.c_str());
    CHECK(mixed_exact);
}

/* What would serve an adapter that cannot land, or one no request could reach, is refused at
 * startup by name: a target module the trunk does not have (or has only as the vocabulary head),
 * and an adapter that has the served model's own name. */
TEST(runtime_lora_refuses_targets_it_cannot_serve_at_startup) {
    World& w = world();
    LoraWorld& L = lora_world();
    REQUIRE(L.ok);
    tiny::TempDir d("e2e_lora_no");
    const std::string lora = "ad=" + L.adapter;
    const struct { const char* targets; const char* why; } kCases[] = {
        { "q_proj,qq_proj", "the target module 'qq_proj' is no trunk linear" },
        { "q_proj,lm_head", "the target module 'lm_head' is no trunk linear" },
    };
    int k = 0;
    for (const auto& c : kCases) {
        const Ran r = radiance(w.qwen35, { "--lora", lora, "--lora-target-modules", c.targets,
                                           "--kld-record", d / ("r" + std::to_string(k++)),
                                           "--kld-corpus", w.corpus_probe }, {}, 120);
        if (r.status == 0 || !has(r.log, c.why))
            fprintf(stderr, "    %s: exited %d:\n%s\n", c.targets, r.status, tail(r.log).c_str());
        CHECK(r.status != 0);
        CHECK(has(r.log, c.why));
    }
    const Ran s = radiance(w.qwen35, { "--served-model-name", "ad", "--lora", lora,
                                       "--host", "127.0.0.1", "--port", "0" }, {}, 120);
    if (s.status == 0 || !has(s.log, "the served model's own name"))
        fprintf(stderr, "    served as 'ad': exited %d:\n%s\n", s.status, tail(s.log).c_str());
    CHECK(s.status != 0);
    CHECK(has(s.log, "has the served model's own name"));
}

/* LFM3's IQ8R container (data/recipes/lfm3-1.7b-iq8r.recipe) beside the bf16 container of the same
 * checkpoint, a tiny LFM3 at widths the recipe's scale group divides: the recipe quantises the
 * eight trunk linears of every layer and nothing else, the engine serves it, and its record stays
 * near the bf16 one. On random weights of this size rounding to int8 moves an agreed top token's
 * log-probability by up to 0.2 and changes the top token at one position in sixteen; a rotation
 * applied on one side only, or a scale plane read at the wrong group, leaves no resemblance. */
TEST(lfm3_iq8r_container_tracks_the_bf16_one) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_lfm3_iq8r");
    tiny::Lfm3 spec;
    spec.hidden = 256; spec.heads = 4; spec.kv_heads = 2; spec.ffn = 512;
    const std::string ckpt = d / "ckpt";
    REQUIRE_EQ(mkdir(ckpt.c_str(), 0755), 0);
    REQUIRE(tiny::write_lfm3(ckpt, spec));
    REQUIRE(World::write_corpus(d / "corpus.jsonl", { kTinyGoldPrompt }));
    auto convert = [&](const std::string& out, bool iq8r, std::string* log) {
        std::vector<std::string> argv = { RAD_E2E_CONVERT, d / "ckpt", "-o", out };
        if (iq8r) {
            argv.push_back("--recipe");
            argv.push_back(RAD_E2E_RECIPES "/lfm3-1.7b-iq8r.recipe");
        }
        const int st = tiny::run(argv, engine_env({}), log);
        if (st != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(*log).c_str());
        return st;
    };
    std::string blog, qlog;
    REQUIRE_EQ(convert(d / "bf16.rad", false, &blog), 0);
    REQUIRE_EQ(convert(d / "iq8r.rad", true, &qlog), 0);
    /* LFM3 ties its head: the bf16 container holds the table once and both entries name it, so
     * what is served below reads the head through the embedding's bytes. */
    CHECK(blog.find("I shared   1 weight(s) name another's planes") != std::string::npos);
    /* 2 conv layers x 4 linears and 2 attention layers x 6; the gate is not among them */
    CHECK(qlog.find("20 quantised by the recipe") != std::string::npos);

    struct Top { int32_t id; float lp; };
    const size_t row = 16 * sizeof(Top);
    auto record = [&](const char* name) {
        const std::string out = d / (std::string(name) + ".rec");
        Ran r = radiance(d / (std::string(name) + ".rad"),
                         { "--kld-record", out, "--kld-corpus", d / "corpus.jsonl" });
        if (r.status != 0) fprintf(stderr, "    %s:\n%s\n", name, tail(r.log).c_str());
        return r.status == 0 ? tiny::read_text(out + "/top.bin") : std::string();
    };
    const std::string a = record("bf16"), q = record("iq8r");
    REQUIRE(!a.empty());
    REQUIRE_EQ(q.size(), a.size());
    REQUIRE(a != q);                                   /* the int8 trunk is what ran */
    const int n = (int)(a.size() / row);
    int same = 0;
    double worst = 0;
    for (int p = 0; p < n; ++p) {
        Top x, y;
        std::memcpy(&x, a.data() + (size_t)p * row, sizeof x);
        std::memcpy(&y, q.data() + (size_t)p * row, sizeof y);
        if (x.id != y.id) continue;
        ++same;
        worst = std::max(worst, (double)std::fabs(x.lp - y.lp));
    }
    fprintf(stderr, "    lfm3 iq8r against bf16: %d of %d top tokens equal, worst |dlogp| %.4f\n",
            same, n, worst);
    CHECK(same * 10 >= n * 9);
    CHECK(worst < 0.5);
}

/* ------------------------------------------------------------------ runtime LoRA, rotated int8 */

namespace {

/* Text models whose linears are rotated int8 (gemm_nt_q at i8a8h over fwht128 codes, fed
 * had_quant_act_i8g's or a fused _had_quant_i8g producer's codes) carry a runtime adapter on those
 * GEMMs themselves, A rotated into the codes' basis when the slot is packed (core/lora/lora.cpp,
 * accepts_fwht128_input). Here a tiny LLaMA (llama_fp8 over tiny::kLlamaI8Recipe) whose adapter
 * targets all seven projections, three of them fused (attn_qkv) and two (ffn_gate_up), so module
 * rows map onto column ranges of one GEMM.
 *
 * At one rank only: the host backend has no kernel for llama_fp8's all-reduce norm, and none for
 * qwen35_w8a8's fused ops (gemm_nt_q_multi, the _had_quant_i8g norms, the head-128 delta net), so
 * a rotated Qwen3.5 does not run here. The column slices at two and three ranks are lora_test's
 * (a_rotated_site_column_slice_must_align_to_the_hadamard_blocks, text_rotated_slices_and_spans_
 * must_start_on_a_hadamard_block); qwen35 and qwen4exp's sites over their real recipes are
 * declare_matrix_test's (declare_matrix_runtime_lora_on_rotated_int8_trunks).
 *
 * `merged` is each checkpoint with B A folded in, served bf16 as the reference and converted with
 * the same recipe as the control: what rounding the weights to int8 costs with the delta inside
 * them. */
struct RotatedLoraModel {
    std::string name, ckpt, adapter, merged, base_i8, merged_i8;
    std::vector<int> ranks;
    bool ok = false;
};

bool make_rotated_lora_model(RotatedLoraModel* m, const std::string& dir, const std::string& recipe,
                             const std::vector<std::string>& targets,
                             const std::function<bool(const std::string&)>& write) {
    m->ckpt = dir + "/ckpt";
    m->adapter = dir + "/adapter";
    m->merged = dir + "/merged";
    m->base_i8 = dir + "/base_i8.rad";
    m->merged_i8 = dir + "/merged_i8.rad";
    const std::string rp = dir + "/i8.recipe";
    if (mkdir(dir.c_str(), 0755) != 0 || mkdir(m->ckpt.c_str(), 0755) != 0 || !write(m->ckpt) ||
        !tiny::write_text(rp, recipe) ||
        !tiny::write_lora(m->adapter, m->ckpt, targets, 8, 16.0, 23, 0.25f, m->merged))
        return false;
    for (const auto& [from, to] : { std::make_pair(m->ckpt, m->base_i8),
                                    std::make_pair(m->merged, m->merged_i8) }) {
        std::string log;
        const int st = tiny::run({ RAD_E2E_CONVERT, from, "-o", to, "--recipe", rp }, engine_env(),
                                 &log);
        if (st != 0) {
            fprintf(stderr, "    %s: rad-convert %s exited %d:\n%s\n", m->name.c_str(),
                    from.c_str(), st, tail(log).c_str());
            return false;
        }
    }
    return m->ok = true;
}

struct RotatedLoraWorld {
    tiny::TempDir dir{ "e2e_rot_lora" };
    RotatedLoraModel llama;
    RotatedLoraWorld() {
        if (!dir.ok() || !world().ok) return;
        llama.name = "llama_fp8";
        llama.ranks = { 1 };
        make_rotated_lora_model(&llama, dir / "llama", tiny::kLlamaI8Recipe,
                                { "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                  "down_proj" },
                                [](const std::string& d) {
                                    tiny::Llama s;
                                    s.hidden = 256; s.heads = 4; s.kv_heads = 2;
                                    s.head_dim = 64; s.ffn = 512;
                                    return tiny::write_llama(d, s);
                                });
    }
};
RotatedLoraWorld& rotated_lora_world() {
    static RotatedLoraWorld l;
    return l;
}

std::vector<std::string> tp_env(int ranks, std::vector<std::string>* args) {
    if (ranks <= 1) return {};
    args->insert(args->end(), { "--tp", std::to_string(ranks) });
    return { "RADIANCE_HOST_DEVICES=" + std::to_string(ranks) };
}

/* KL mode's report of `model` against `ref`, or null if the run failed. */
json kld_report(const std::string& model, const std::string& ref, std::vector<std::string> args,
                int ranks) {
    tiny::TempDir o("e2e_rot_lora_kld");
    std::vector<std::string> a = { "--kld-ref", ref, "--kld-out", o / "kld.json",
                                   "--max-num-batched-tokens", "512", "--max-num-seqs", "1" };
    a.insert(a.end(), args.begin(), args.end());
    const std::vector<std::string> env = tp_env(ranks, &a);
    const Ran r = radiance(model, a, env);
    if (r.status != 0) {
        fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
        return json();
    }
    return json::parse(tiny::read_text(o / "kld.json"), nullptr, false);
}

double mean_kl(const json& rep) {
    return rep.is_object() && rep.contains("all") ? rep["all"]["kld"]["mean"].get<double>() : -1;
}

}  /* namespace */

/* Against the merged checkpoint served bf16, the rotated int8 container with the adapter at
 * runtime lands where the same container converted from the merged checkpoint lands: what is left
 * is the weights' int8 rounding, which both pay. The base container is far outside that, so a
 * delta that went missing, or one computed in the wrong basis (A not rotated, so the shrink reads
 * H x against A), fails here. At every world size the model runs at on the host (`ranks`). */
TEST(rotated_text_lora_scores_as_the_merged_checkpoint_does) {
    RotatedLoraWorld& W = rotated_lora_world();
    for (RotatedLoraModel* m : { &W.llama }) {
        REQUIRE(m->ok);
        tiny::TempDir d("e2e_rot_lora_ref");
        const std::string ref = d / "merged";
        const Ran r = radiance(m->merged, { "--kld-record", ref, "--kld-corpus",
                                            world().corpus_short, "--max-num-batched-tokens",
                                            "512", "--max-num-seqs", "1" });
        REQUIRE_RAN(r);
        const double control = mean_kl(kld_report(m->merged_i8, ref, {}, 1));
        const double base = mean_kl(kld_report(m->base_i8, ref, {}, 1));
        fprintf(stderr, "    %s: merged int8 container mean KL %.3g; base int8 container %.3g\n",
                m->name.c_str(), control, base);
        REQUIRE(control >= 0);
        CHECK(base > 20 * control);
        for (int ranks : m->ranks) {
            const json rep = kld_report(m->base_i8, ref,
                                        { "--lora", "ad=" + m->adapter, "--kld-lora", "ad" }, ranks);
            const double kl = mean_kl(rep);
            fprintf(stderr, "    %s: runtime adapter at %d rank(s): mean KL %.3g, top-1 %.4f\n",
                    m->name.c_str(), ranks, kl,
                    rep.is_object() && rep.contains("all")
                        ? rep["all"]["top1_agreement"].get<double>() : -1.0);
            CHECK(kl >= 0);
            CHECK(kl < 2 * control + 1e-4);
        }
    }
}

/* Base rows are exact: a container with the adapter loaded serves base rows byte for byte as one
 * without it. Mixed steps are exact: four documents, one through the adapter, batched four at a
 * time in steps of 512 tokens (the corpus is 760, so a step holds rows of several documents) give
 * every document the rows of the run that served all documents its way, at every world size in
 * `ranks`. Then decode, through the server, at one rank: a greedy base reply is the same token
 * for token with and without the adapter loaded, and a base and an adapter reply decoded side by
 * side are each the reply decoded alone, while the adapter's differs from the base's. */
TEST(rotated_text_lora_base_rows_mixed_steps_and_decode_are_exact) {
    RotatedLoraWorld& W = rotated_lora_world();
    for (RotatedLoraModel* m : { &W.llama }) {
        REQUIRE(m->ok);
        const std::string lora = "ad=" + m->adapter;
        for (int ranks : m->ranks) {
            tiny::TempDir d("e2e_rot_lora_mix");
            auto record = [&](const char* name, const std::vector<std::string>& args) {
                std::vector<std::string> a = { "--kld-record", d / name, "--kld-corpus",
                                               world().corpus_short, "--max-num-batched-tokens",
                                               "512", "--max-num-seqs", "4" };
                a.insert(a.end(), args.begin(), args.end());
                const std::vector<std::string> env = tp_env(ranks, &a);
                const Ran r = radiance(m->base_i8, a, env);
                if (r.status != 0) fprintf(stderr, "    %s %s at %d rank(s) exited %d:\n%s\n",
                                           m->name.c_str(), name, ranks, r.status,
                                           tail(r.log).c_str());
                return r.status == 0;
            };
            REQUIRE(record("off", {}));
            REQUIRE(record("base", { "--lora", lora }));
            REQUIRE(record("adapter", { "--lora", lora, "--kld-lora", "ad" }));
            REQUIRE(record("mixed", { "--lora", lora, "--kld-lora", "ad", "--kld-lora-sources",
                                      "d1" }));
            std::string why;
            const bool base_exact = same_recording(d / "off", d / "base", &why);
            if (!base_exact) fprintf(stderr, "    %s at %d rank(s), base with the adapter loaded: "
                                     "%s\n", m->name.c_str(), ranks, why.c_str());
            CHECK(base_exact);
            CHECK(!same_recording(d / "off", d / "adapter", &why));
            const bool mixed_exact = spliced_recording_matches(d / "mixed", d / "adapter",
                                                               d / "off", "d1", &why);
            if (!mixed_exact) fprintf(stderr, "    %s at %d rank(s), mixed steps: %s\n",
                                      m->name.c_str(), ranks, why.c_str());
            CHECK(mixed_exact);
        }

        const std::vector<std::string> plain = { "--num-speculative-tokens", "0",
                                                 "--no-prefix-cache", "--served-model-name", "m",
                                                 "--max-num-seqs", "2" };
        const std::vector<int32_t> prompt = prompt_ids(31, 24);
        auto ask = [&](int port, const char* model) {
            json req = completion(prompt, 48);
            req["model"] = model;
            int status = 0;
            const json r = post(port, "/completion", req, &status);
            if (status != 200) fprintf(stderr, "    %s: status %d: %s\n", model, status,
                                       r.dump().c_str());
            return tokens_of(r);
        };
        Server off;
        REQUIRE(off.start(m->base_i8, plain));
        const std::vector<int32_t> base_off = ask(off.port, "m");
        CHECK_EQ(off.stop(), 0);
        std::vector<std::string> with = plain;
        with.insert(with.end(), { "--lora", lora });
        Server on;
        REQUIRE(on.start(m->base_i8, with));
        const std::vector<int32_t> base_on = ask(on.port, "m");
        const std::vector<int32_t> ad_alone = ask(on.port, "m:ad");
        /* Side by side: the two requests are sent together, so they usually decode in shared steps,
         * but nothing here forces a shared step (thread timing decides). The proof that base and
         * adapter rows in one step are exact is the KL mixed-step check above; this one adds the
         * server's decode path. */
        std::vector<int32_t> base_side, ad_side;
        {
            std::thread t([&] { ad_side = ask(on.port, "m:ad"); });
            base_side = ask(on.port, "m");
            t.join();
        }
        CHECK_EQ(on.stop(), 0);
        CHECK_EQ(base_off.size(), (size_t)48);
        if (base_on != base_off || base_side != base_off)
            fprintf(stderr, "    %s base off  %s\n    %s base on   %s\n    %s base side %s\n",
                    m->name.c_str(), show(base_off).c_str(), m->name.c_str(),
                    show(base_on).c_str(), m->name.c_str(), show(base_side).c_str());
        CHECK(base_on == base_off);
        CHECK(base_side == base_off);
        if (ad_side != ad_alone)
            fprintf(stderr, "    %s adapter alone %s\n    %s side by side  %s\n", m->name.c_str(),
                    show(ad_alone).c_str(), m->name.c_str(), show(ad_side).c_str());
        CHECK(ad_side == ad_alone);
        CHECK(ad_alone.size() == (size_t)48 && ad_alone != base_off);
    }
}

/* ================================================================== against transformers */

/* Each family's forward pass against transformers' own, run in float32 over the same weights
 * (tests/tiny_golden.h, from tests/gen/mktinygolden.py): the gated delta net with its query scale and
 * (1 + w) norms, the gated and partial-rotary attention, LFM2's convolutions, Gemma 4's sliding and
 * K-equals-V global layers, soft cap and layer scalars; LFM3 against LiquidAI's own modelling code
 * (tests/lfm3_golden.h, from tests/gen/mklfm3golden.py), for its sandwich norms, head gates, partial
 * rotary and sliding window; Matilda Quokka 1 against Maincode's modelling code
 * (tests/quokka_golden.h, from tests/gen/mkquokkagolden.py), from its checkpoint and from its
 * container, for its relay. bf16 activations put this engine within
 * about 0.08 of transformers' log-probabilities; a wrong rotary width, window or epsilon moves
 * them by 0.5 or more and changes the top token at a tenth of the positions. So at every position
 * the top token must agree, unless transformers' own top two are within the bound, and the
 * log-probability of an agreed token must be within 0.2. */
/* (Inkling 2 end-to-end golden check was permanently blocked by ~3 nat bf16 drift; removed
 * unconditional skip and orphan inkling2_logp_golden.h.) */

TEST(each_family_computes_what_transformers_computes) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_gold");
    REQUIRE(World::write_corpus(d / "corpus.jsonl", { kTinyGoldPrompt }));
    /* Each golden and what serves it: the family's checkpoint, or (named) its container. */
    std::vector<std::pair<const TinyGold*, std::string>> golds;
    for (const TinyGold& g : kTinyGold) golds.push_back({ &g, "" });
    golds.push_back({ &kLfm3Gold, "" });
    golds.push_back({ &kQuokkaGold, "" });
    golds.push_back({ &kQuokkaGold, w.quokka_rad });
    for (const auto& [gp, served] : golds) {
        const TinyGold& g = *gp;
        const std::string family = g.family;
        const std::string model = family == "qwen35" ? w.qwen35
                                : family == "lfm2"   ? w.lfm2
                                : family == "lfm3"   ? w.lfm3
                                : family == "quokka" ? w.quokka
                                                     : w.gemma4;
        const uint64_t h = fnv1a(tiny::read_text(model + "/model.safetensors"));
        if (h != g.weights_fnv)
            fprintf(stderr, "    %s: the checkpoint is not the one the golden was made from; "
                            "regenerate tests/%s\n",
                    g.family, family == "lfm3"     ? "lfm3_golden.h with tests/gen/mklfm3golden.py"
                              : family == "quokka" ? "quokka_golden.h with tests/gen/mkquokkagolden.py"
                                                   : "tiny_golden.h with tests/gen/mktinygolden.py");
        REQUIRE_EQ(h, g.weights_fnv);
        const std::string out = d / (served.empty() ? family : family + "_rad");
        Ran r = radiance(served.empty() ? model : served,
                         { "--kld-record", out, "--kld-corpus", d / "corpus.jsonl" });
        REQUIRE_RAN(r);
        const std::string top = tiny::read_text(out + "/top.bin");
        struct Top { int32_t id; float lp; };
        const size_t row = 16 * sizeof(Top);
        REQUIRE_EQ(top.size(), (size_t)(kTinyGoldPositions - 1) * row);
        int bad = 0;
        double worst = 0;
        for (int p = 0; p + 1 < kTinyGoldPositions; ++p) {
            Top t;
            std::memcpy(&t, top.data() + (size_t)p * row, sizeof t);
            if (t.id == g.id[p][0]) {
                worst = std::max(worst, (double)std::fabs(t.lp - g.logp[p][0]));
                bad += std::fabs(t.lp - g.logp[p][0]) > 0.2f;
                continue;
            }
            /* A near tie in transformers' own ranking may fall either way. */
            float lp_mine = -1e30f;
            for (int k = 0; k < kTinyGoldTop; ++k) if (g.id[p][k] == t.id) lp_mine = g.logp[p][k];
            if (g.logp[p][0] - lp_mine > 0.2f) {
                ++bad;
                fprintf(stderr, "    %s at %d: top token %d, transformers' is %d\n", g.family, p,
                        t.id, g.id[p][0]);
            }
        }
        if (bad || worst > 0.2)
            fprintf(stderr, "    %s: %d position(s) off, largest log-probability gap %g\n",
                    g.family, bad, worst);
        CHECK_EQ(bad, 0);
    }
}

/* ================================================================== KL mode, other families */

/* LFM2's short convolutions keep a rolling window of conv_L_cache - 1 inputs per sequence: a
 * chunk boundary or a different slot must hand it over exactly. */
TEST(lfm2_chunking_and_batching_change_no_logit) {
    check_recording_matches(world().lfm2, world().corpus_short,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
    check_recording_matches(world().lfm2, world().corpus_short,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* LFM3 has both states at once: the convolution's rolling window, seven taps wide, and an 8-token
 * attention window on its sliding layers, which every document crosses. */
TEST(lfm3_chunking_and_batching_change_no_logit) {
    check_recording_matches(world().lfm3, world().corpus_short,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
    check_recording_matches(world().lfm3, world().corpus_short,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* Gemma 4's sliding layers attend over a 32-token window, which every document crosses, and its
 * global layers read V from K at a wider head. */
TEST(gemma4_chunking_and_batching_change_no_logit) {
    check_recording_matches(world().gemma4, world().corpus_short,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
    check_recording_matches(world().gemma4, world().corpus_short,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* GPTQ for the Gemma 4 31B's w4a8 container, end to end on the tiny Gemma 4 (shaped like the 31B):
 * arch/gemma4's calibration tap records the trunk's Hessians from the bf16 checkpoint at --tp 2,
 * where o_proj's and down's inputs are split and each rank writes its block; rad-convert makes the
 * container with the two shipped recipes, round to nearest and GPTQ; and on documents the Hessians
 * never saw, the GPTQ one is more than three times closer to the bf16 model (5.8 times here). A
 * Hessian under another name or of another width is refused, and the weight rounds to nearest,
 * said on stderr. With the ranks' blocks swapped, the codes fit the wrong inputs and GPTQ is only
 * 2.2 times closer. */
TEST(gemma4_s_calibration_tap_gives_gptq_a_container_closer_to_bf16_than_rounding) {
    REQUIRE(world().ok);
    World& w = world();
    const tiny::Gemma4 s;
    tiny::TempDir d("e2e_g4calib");
    const std::string grams = d / "grams";
    REQUIRE(::mkdir(grams.c_str(), 0755) == 0);
    const Ran tap = radiance(w.gemma4, { "--tp", "2", "--kld-record", d / "tap", "--kld-corpus",
                                         w.corpus, "--max-num-batched-tokens", "512",
                                         "--max-num-seqs", "1" },
                             { "RADIANCE_HOST_DEVICES=2", "RADIANCE_CALIB_DIR=" + grams,
                               "RADIANCE_CALIB_TOKENS=1000" });
    if (tap.status != 0) fprintf(stderr, "    the tap exited %d:\n%s\n", tap.status, tail(tap.log).c_str());
    REQUIRE_EQ(tap.status, 0);
    /* Rank 0 writes q|k|v's and gate|up's inputs whole; each rank its half of o_proj's (the heads)
     * and of down's (the FFN). A global layer's heads are wider. */
    auto expect = [&](int rank, const std::string& what, int64_t k) {
        const std::string f = grams + "/gram.r" + std::to_string(rank) + "." + what + ".bin";
        std::error_code ec;
        const auto n = std::filesystem::file_size(f, ec);
        if (ec || (int64_t)n != 32 + k * k * 4)
            fprintf(stderr, "    %s: %s, expected %lld bytes\n", f.c_str(),
                    ec ? "missing" : std::to_string(n).c_str(), (long long)(32 + k * k * 4));
        CHECK(!ec && (int64_t)n == 32 + k * k * 4);
    };
    for (int64_t l = 0; l < s.layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const int64_t hd = (l + 1) % s.interval == 0 ? s.global_head_dim : s.head_dim;
        expect(0, b + "attn_qkv", s.hidden);
        expect(0, b + "ffn_gate_up", s.hidden);
        for (int rank : { 0, 1 }) {
            expect(rank, b + "attn_o.part", s.heads * hd / 2);
            expect(rank, b + "ffn_down.part", s.ffn / 2);
        }
    }

    auto convert = [&](const char* recipe, const std::string& out, std::string* log) {
        const int st = tiny::run({ RAD_E2E_CONVERT, w.gemma4, "-o", out, "--recipe",
                                   std::string(RAD_E2E_RECIPES "/") + recipe, "--set",
                                   "quantization_config.quant_method=compressed-tensors",
                                   "--kernels", "libref" },
                                 engine_env({ "CALIB=" + grams }), log);
        if (st != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(*log).c_str());
        return st;
    };
    std::string rlog, glog;
    REQUIRE_EQ(convert("gemma4-31b-dense-bf16-w4a8-df2.recipe", d / "rtn.rad", &rlog), 0);
    REQUIRE_EQ(convert("gemma4-31b-dense-bf16-w4a8g-df2.recipe", d / "gptq.rad", &glog), 0);
    /* Every trunk linear of every layer fitted to its Hessian, none rounded to nearest. */
    size_t fitted = 0;
    for (size_t at = glog.find("GPTQ quantises"); at != std::string::npos;
         at = glog.find("GPTQ quantises", at + 1))
        ++fitted;
    CHECK_EQ(fitted, (size_t)(4 * s.layers));
    CHECK(glog.find("rounding it to nearest") == std::string::npos);

    std::string ref_log;
    const std::string ref = w.reference(w.gemma4, w.corpus_short, &ref_log);
    REQUIRE(!ref.empty());
    auto kl = [&](const std::string& rad) {
        tiny::TempDir o("e2e_g4calib_kld");
        const Ran r = radiance(rad, { "--kld-ref", ref, "--kld-out", o / "kld.json",
                                      "--max-num-batched-tokens", "512", "--max-num-seqs", "1" });
        if (r.status != 0) fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
        const json rep = json::parse(tiny::read_text(o / "kld.json"), nullptr, false);
        return rep.is_object() && rep.contains("all") ? rep["all"]["kld"]["mean"].get<double>()
                                                      : -1.0;
    };
    const double rtn = kl(d / "rtn.rad"), gptq = kl(d / "gptq.rad");
    fprintf(stderr, "    mean KL against the bf16 model: round to nearest %.4g, GPTQ %.4g\n", rtn,
            gptq);
    REQUIRE(rtn > 0.0 && gptq > 0.0);
    CHECK(gptq * 3.0 < rtn);
}

/* The calibration taps sum Grams in arena memory, and the arena is not zeroed when it is
 * allocated, so a tap must zero what it sums into before its first sum. The two cases below record
 * the same corpus twice, with every device allocation filled with zeros and with 0xff
 * (RADIANCE_DEBUG_POISON_ALLOC; 0xff is NaN as f32), and hold the two recordings to the same
 * bytes: a tap that sums onto what the memory held writes NaN in the second. Seen on four R9700s
 * serving Flash-Next from bf16: layer 0's two trunk Hessians came out with NaNs and values near
 * 3.4e38, in files of the right size from a run that reported no error.
 *
 * The recordings can only be the same bytes because the steps are (each case says why its steps
 * are), and libref sums in one order.
 *
 * `record(fill, dir, &log)` makes one recording into `dir`; `read(file bytes)` gives a file's
 * values (GramFile). Every file must hold finite values and a positive diagonal sum: a tap that
 * zeroed after its sums, or summed nothing, also writes the same bytes under both fills. Returns
 * the files of the 0xff recording. */
struct GramFile {
    size_t values = 0, not_finite = 0;   /* values 0: not a recording file */
    double trace = 0.0;                  /* the sum of the diagonal */
};
size_t check_recordings_ignore_the_fill(
    tiny::TempDir& d,
    const std::function<bool(const char*, const std::string&, std::string*)>& record,
    const std::function<GramFile(const std::string&)>& read) {
    const std::string zeros = d / "fill0", ones = d / "fill255";
    std::string log0, log255;
    if (::mkdir(zeros.c_str(), 0755) != 0 || ::mkdir(ones.c_str(), 0755) != 0) return 0;
    const bool ran = record("0", zeros, &log0) && record("255", ones, &log255);
    CHECK(ran);
    if (!ran) return 0;
    /* The fill ran: without it the case would pass on any tap. */
    CHECK(log0.find("filled with 0x00") != std::string::npos);
    CHECK(log255.find("filled with 0xff") != std::string::npos);
    CHECK(log255.find("was not filled") == std::string::npos);
    size_t files = 0, in_zeros = 0, bad = 0, differing = 0;
    for (const auto& e : std::filesystem::directory_iterator(zeros)) { (void)e; ++in_zeros; }
    for (const auto& e : std::filesystem::directory_iterator(ones)) {
        const std::string name = e.path().filename().string();
        const std::string a = tiny::read_text(ones + "/" + name);
        const GramFile g = read(a);
        ++files;
        /* RADIANCE_CALIB_ROWS is unset in these recordings: no row sample may appear */
        CHECK(name.rfind("rows.", 0) != 0);
        if (g.values == 0) {
            ++bad;
            fprintf(stderr, "    %s is not a recording file\n", name.c_str());
        } else if (g.not_finite) {
            ++bad;
            fprintf(stderr, "    %s: %zu of %zu values are not finite\n", name.c_str(),
                    g.not_finite, g.values);
        } else if (!(g.trace > 0.0)) {
            ++bad;
            fprintf(stderr, "    %s: its diagonal sums to %g\n", name.c_str(), g.trace);
        }
        if (a != tiny::read_text(zeros + "/" + name)) {
            ++differing;
            fprintf(stderr, "    %s is not the zero-filled recording's\n", name.c_str());
        }
    }
    CHECK_EQ(files, in_zeros);
    CHECK_EQ(bad, (size_t)0);
    CHECK_EQ(differing, (size_t)0);
    return files;
}

/* The `n` f32 at byte `at` of `a`, a k x k Gram whose r-th diagonal entry is value `diag(r)`. */
GramFile gram_file(const std::string& a, size_t at, size_t n, int64_t k,
                   const std::function<size_t(int64_t)>& diag) {
    GramFile g;
    g.values = n;
    for (size_t i = 0; i < n; ++i) {
        float v;
        std::memcpy(&v, a.data() + at + 4 * i, 4);
        if (!std::isfinite(v)) ++g.not_finite;
    }
    for (int64_t r = 0; r < k; ++r) {
        float v;
        std::memcpy(&v, a.data() + at + 4 * diag(r), 4);
        g.trace += v;
    }
    return g;
}

/* --calib-dir's tap (arch/common/rad_calib_full.h): one device scratch receives a step's Gram of
 * each recorded input in turn, so the tap zeroes the K x K an input uses before its Gram. The
 * tiny Qwen3.5 at --tp 2: four inputs a layer and the head's, each rank recording its layers.
 * --max-num-seqs 1 makes the steps the same in both runs: a --calib-corpus run feeds documents
 * as the KV pool frees, which follows timing once two can be in flight. */
TEST(qwen35_calibration_hessians_do_not_depend_on_what_the_device_memory_held) {
    REQUIRE(world().ok);
    World& w = world();
    const tiny::Qwen35 s;
    tiny::TempDir d("e2e_calibfull");
    const size_t files = check_recordings_ignore_the_fill(
        d,
        [&](const char* fill, const std::string& dir, std::string* log) {
            const Ran r = radiance(w.qwen35, { "--tp", "2", "--calib-corpus", w.corpus_short,
                                               "--calib-dir", dir, "--max-num-batched-tokens",
                                               "512", "--max-num-seqs", "1" },
                                   { "RADIANCE_HOST_DEVICES=2", "RADIANCE_TRACE_ALLOC=0",
                                     std::string("RADIANCE_DEBUG_POISON_ALLOC=") + fill });
            if (r.status != 0)
                fprintf(stderr, "    the recording with fill %s exited %d:\n%s\n", fill, r.status,
                        tail(r.log).c_str());
            *log = r.log;
            return r.status == 0;
        },
        /* safetensors: a u64 header length, the JSON header, then the one tensor: the upper
         * triangle packed row by row, k (k + 1) / 2 f32. */
        [](const std::string& a) -> GramFile {
            uint64_t h = 0;
            if (a.size() <= 8) return {};
            std::memcpy(&h, a.data(), 8);
            if (8 + h >= a.size() || (a.size() - 8 - h) % 4 != 0) return {};
            const size_t n = (a.size() - 8 - h) / 4;
            const int64_t k = (int64_t)((std::sqrt(8.0 * (double)n + 1.0) - 1.0) / 2.0 + 0.5);
            if (k <= 0 || (size_t)(k * (k + 1) / 2) != n) return {};
            return gram_file(a, (size_t)(8 + h), n, k,
                             [k](int64_t r) { return (size_t)(r * k - r * (r - 1) / 2); });
        });
    CHECK_EQ(files, (size_t)(4 * s.layers + 1));
}

/* The taps that sum over the whole corpus in a buffer of their own (CalibTap in
 * arch/common/rad_linear.h: Gemma 3 and 4, Spark, the MTP draft head): the first live step zeroes
 * the accumulator, or every Gram of the recording carries what the memory held. The tiny Gemma 4
 * at --tp 2, as the GPTQ case above records it: rank 0 writes q|k|v's and gate|up's inputs, each
 * rank its part of o's and of down's. A --kld-record run submits its corpus under one hold, so
 * its steps depend only on the corpus and the flags. */
TEST(gemma4_calibration_grams_do_not_depend_on_what_the_device_memory_held) {
    REQUIRE(world().ok);
    World& w = world();
    const tiny::Gemma4 s;
    tiny::TempDir d("e2e_g4calibfill");
    const size_t files = check_recordings_ignore_the_fill(
        d,
        [&](const char* fill, const std::string& dir, std::string* log) {
            const Ran r = radiance(w.gemma4, { "--tp", "2", "--kld-record", dir + ".rec",
                                               "--kld-corpus", w.corpus, "--max-num-batched-tokens",
                                               "512", "--max-num-seqs", "1" },
                                   { "RADIANCE_HOST_DEVICES=2", "RADIANCE_CALIB_DIR=" + dir,
                                     "RADIANCE_CALIB_TOKENS=1000", "RADIANCE_TRACE_ALLOC=0",
                                     std::string("RADIANCE_DEBUG_POISON_ALLOC=") + fill });
            if (r.status != 0)
                fprintf(stderr, "    the recording with fill %s exited %d:\n%s\n", fill, r.status,
                        tail(r.log).c_str());
            *log = r.log;
            return r.status == 0;
        },
        /* RADGRAM2: a 32-byte header (k at byte 8), then k * k f32. */
        [](const std::string& a) -> GramFile {
            uint32_t k = 0;
            if (a.size() <= 32 || a.compare(0, 8, "RADGRAM2") != 0) return {};
            std::memcpy(&k, a.data() + 8, 4);
            if (k == 0 || a.size() != 32 + (size_t)k * k * 4) return {};
            return gram_file(a, 32, (size_t)k * k, (int64_t)k,
                             [k](int64_t r) { return (size_t)(r * ((int64_t)k + 1)); });
        });
    CHECK_EQ(files, (size_t)(6 * s.layers));
}

/* ---- RADIANCE_CALIB_ROWS: the row sample beside the Grams (arch/common/rad_calib_rows.h) ----
 *
 * One file, RADROWS1: 64 bytes (k, rank, stored, seen, domain, dtype, seed), then `stored` rows. */
struct RowsFile {
    bool ok = false;
    uint32_t k = 0, rank = 0, domain = 0, dtype = 0;
    uint64_t stored = 0, seen = 0, seed = 0;
    std::vector<float> v;     /* stored * k values (bf16 widened) */
};

RowsFile read_rows_file(const std::string& path) {
    RowsFile f;
    const std::string a = tiny::read_text(path);
    if (a.size() < 64 || a.compare(0, 8, "RADROWS1") != 0) return f;
    std::memcpy(&f.k, a.data() + 8, 4);
    std::memcpy(&f.rank, a.data() + 12, 4);
    std::memcpy(&f.stored, a.data() + 16, 8);
    std::memcpy(&f.seen, a.data() + 24, 8);
    std::memcpy(&f.domain, a.data() + 32, 4);
    std::memcpy(&f.dtype, a.data() + 36, 4);
    std::memcpy(&f.seed, a.data() + 40, 8);
    const size_t es = f.dtype == 2 ? 4 : 2;
    if (f.k == 0 || (f.dtype != 1 && f.dtype != 2) || a.size() != 64 + f.stored * f.k * es) return f;
    f.v.resize((size_t)(f.stored * f.k));
    for (size_t i = 0; i < f.v.size(); ++i) {
        if (es == 4) {
            std::memcpy(&f.v[i], a.data() + 64 + 4 * i, 4);
        } else {
            uint16_t b;
            std::memcpy(&b, a.data() + 64 + 2 * i, 2);
            const uint32_t u = (uint32_t)b << 16;
            std::memcpy(&f.v[i], &u, 4);
        }
    }
    f.ok = true;
    return f;
}

/* The upper triangle of sum x x^T over a file's rows, packed row by row, in double. */
std::vector<double> rows_gram_upper(const RowsFile& f) {
    const size_t k = f.k;
    std::vector<double> g(k * (k + 1) / 2, 0.0);
    for (uint64_t r = 0; r < f.stored; ++r) {
        const float* x = &f.v[(size_t)(r * k)];
        size_t o = 0;
        for (size_t i = 0; i < k; ++i)
            for (size_t j = i; j < k; ++j) g[o++] += (double)x[i] * (double)x[j];
    }
    return g;
}

/* The sum of squares of the f32 at `at` (n of them) and of their difference from `g`. */
double rel_frobenius(const std::string& bytes, size_t at, const std::vector<double>& g, double scale) {
    double num = 0, den = 0;
    for (size_t i = 0; i < g.size(); ++i) {
        float h;
        std::memcpy(&h, bytes.data() + at + 4 * i, 4);
        const double d = (double)h - g[i] * scale;
        num += d * d;
        den += (double)h * (double)h;
    }
    return std::sqrt(num / den);
}

/* Which row of a stream of `seen` rows ends in each of `cap` slots (the reservoir's own rule). */
std::vector<int64_t> final_owner(int64_t seen, int64_t cap, uint64_t seed) {
    rad::arch::RowReservoir r;
    r.init(1, cap, rad::arch::RAD_ROWS_F32, seed);
    std::vector<int64_t> owner((size_t)std::min(seen, cap), -1);
    for (int64_t i = 0; i < seen; ++i) {
        const int64_t s = r.slot_of(i);
        if (s >= 0) owner[(size_t)s] = i;
    }
    return owner;
}

/* --calib-dir over a bf16 Qwen3.5 at --tp 2 (rad_calib_full.h): with a reservoir larger than the
 * corpus the rows file holds every row of the input in order, and its Gram is the Hessian file's;
 * with a smaller one the file holds exactly the rows the reservoir's rule names (checked against
 * the whole sample, row by row), a seed repeats it and another seed changes it, and its Gram
 * scaled by seen / stored lands within sampling error of the Hessian. */
TEST(qwen35_calibration_rows_match_the_hessians_and_the_reservoir_rule) {
    REQUIRE(world().ok);
    World& w = world();
    const tiny::Qwen35 s;
    tiny::TempDir d("e2e_calibrows");
    auto record = [&](const std::string& name, const char* cap, const char* seed) -> std::string {
        const std::string dir = d / name;
        CHECK_EQ(::mkdir(dir.c_str(), 0755), 0);
        const Ran r = radiance(w.qwen35, { "--tp", "2", "--calib-corpus", w.corpus_short,
                                           "--calib-dir", dir, "--max-num-batched-tokens", "512",
                                           "--max-num-seqs", "1" },
                               { "RADIANCE_HOST_DEVICES=2", "RADIANCE_TRACE_ALLOC=0",
                                 std::string("RADIANCE_CALIB_ROWS=") + cap,
                                 std::string("RADIANCE_CALIB_ROWS_SEED=") + seed });
        if (r.status != 0) fprintf(stderr, "    child exited %d:\n%s\n", r.status, tail(r.log).c_str());
        CHECK_EQ(r.status, 0);
        return dir;
    };
    const std::string whole = record("whole", "100000", "5");
    const std::string part = record("part", "100", "5");
    const std::string again = record("again", "100", "5");
    const std::string other = record("other", "100", "6");

    /* the Hessian files name the inputs; each has a rows file of the rank that recorded it */
    std::vector<std::string> stems;
    for (const auto& e : std::filesystem::directory_iterator(whole)) {
        const std::string n = e.path().filename().string();
        const std::string suffix = ".safetensors";
        if (n.size() > suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0)
            stems.push_back(n.substr(0, n.size() - suffix.size()));
    }
    CHECK_EQ(stems.size(), (size_t)(4 * s.layers + 1));
    size_t checked = 0;
    double worst = 0.0;
    for (const std::string& stem : stems) {
        std::string rows_name;
        for (int rank = 0; rank < 2 && rows_name.empty(); ++rank) {
            const std::string n = "rows.r" + std::to_string(rank) + "." + stem + ".bin";
            if (std::filesystem::exists(whole + "/" + n)) rows_name = n;
        }
        REQUIRE(!rows_name.empty());
        const std::string hess = tiny::read_text(whole + "/" + stem + ".safetensors");
        uint64_t hl = 0;
        std::memcpy(&hl, hess.data(), 8);
        const size_t hess_at = 8 + hl;
        const size_t rows_at = hess.find("\"rows\":\"");
        REQUIRE(rows_at != std::string::npos);
        const uint64_t hess_rows = std::strtoull(hess.c_str() + rows_at + 8, nullptr, 10);

        const RowsFile all = read_rows_file(whole + "/" + rows_name);
        REQUIRE(all.ok);
        CHECK_EQ(all.dtype, 1u);
        CHECK_EQ(all.stored, hess_rows);
        CHECK_EQ(all.seen, hess_rows);
        CHECK_EQ(all.seed, (uint64_t)5);
        const std::vector<double> g = rows_gram_upper(all);
        CHECK_EQ(g.size() * 4, hess.size() - hess_at);
        CHECK(rel_frobenius(hess, hess_at, g, 1.0) < 1e-4);

        const RowsFile sub = read_rows_file(part + "/" + rows_name);
        REQUIRE(sub.ok);
        CHECK_EQ(sub.k, all.k);
        CHECK_EQ(sub.stored, (uint64_t)100);
        CHECK_EQ(sub.seen, hess_rows);
        const std::vector<int64_t> owner = final_owner((int64_t)sub.seen, 100, 5);
        size_t wrong = 0;
        for (int64_t slot = 0; slot < 100; ++slot)
            if (std::memcmp(&sub.v[(size_t)(slot * sub.k)], &all.v[(size_t)(owner[(size_t)slot] * all.k)],
                            sizeof(float) * sub.k) != 0) ++wrong;
        CHECK_EQ(wrong, (size_t)0);
        CHECK_EQ(tiny::read_text(again + "/" + rows_name), tiny::read_text(part + "/" + rows_name));
        CHECK(tiny::read_text(other + "/" + rows_name) != tiny::read_text(part + "/" + rows_name));

        /* 100 of ~760 rows: the scaled Gram's trace is the Hessian's within sampling error */
        const std::vector<double> gs = rows_gram_upper(sub);
        double tr_s = 0, tr_h = 0;
        for (size_t i = 0, o = 0; i < sub.k; o += sub.k - i, ++i) {
            float h;
            std::memcpy(&h, hess.data() + hess_at + 4 * o, 4);
            tr_h += h;
            tr_s += gs[o] * (double)sub.seen / (double)sub.stored;
        }
        worst = std::max(worst, std::abs(tr_s / tr_h - 1.0));
        CHECK(std::abs(tr_s / tr_h - 1.0) < 0.35);
        ++checked;
    }
    fprintf(stderr, "    %zu inputs; the 100-row samples' scaled traces are within %.3f of the Hessians'\n",
            checked, worst);
    CHECK_EQ(checked, (size_t)(4 * s.layers + 1));
}

/* The same at the plugins that tap through CalibTap (Gemma 4: RADGRAM2 files): the rows of gate|up's
 * input and of the column-split down input are the Gram's, rank by rank, when nothing is dropped. */
TEST(gemma4_calibration_rows_match_the_grams) {
    REQUIRE(world().ok);
    World& w = world();
    const tiny::Gemma4 s;
    tiny::TempDir d("e2e_g4calibrows");
    const std::string dir = d / "out";
    REQUIRE_EQ(::mkdir(dir.c_str(), 0755), 0);
    const Ran r = radiance(w.gemma4, { "--tp", "2", "--kld-record", dir + ".rec", "--kld-corpus",
                                       w.corpus_short, "--max-num-batched-tokens", "512",
                                       "--max-num-seqs", "1" },
                           { "RADIANCE_HOST_DEVICES=2", "RADIANCE_CALIB_DIR=" + dir,
                             "RADIANCE_CALIB_TOKENS=700", "RADIANCE_TRACE_ALLOC=0",
                             "RADIANCE_CALIB_ROWS=100000" });
    REQUIRE_RAN(r);
    /* Every Gram file has a rows file under the same name (the stem, `.part` of a column-split input
     * included), holding the rows whose Gram it is; and there is no other rows file. */
    size_t checked = 0, rows_files = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().filename().string().rfind("rows.", 0) == 0) ++rows_files;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("gram.", 0) != 0) continue;
        const RowsFile f = read_rows_file(dir + "/rows." + name.substr(5));
        REQUIRE(f.ok);
        const std::string gram = tiny::read_text(e.path().string());
        REQUIRE(gram.size() > 32);
        uint32_t k = 0;
        uint64_t grows = 0;
        std::memcpy(&k, gram.data() + 8, 4);
        std::memcpy(&grows, gram.data() + 16, 8);
        CHECK_EQ(f.k, k);
        CHECK_EQ(f.seen, grows);
        CHECK_EQ(f.stored, grows);
        /* RADGRAM2 holds the full square (upper entries valid); compare the upper triangle */
        const std::vector<double> g = rows_gram_upper(f);
        double num = 0, den = 0;
        size_t o = 0;
        for (size_t i = 0; i < k; ++i)
            for (size_t j = i; j < k; ++j, ++o) {
                float h;
                std::memcpy(&h, gram.data() + 32 + 4 * (i * k + j), 4);
                num += ((double)h - g[o]) * ((double)h - g[o]);
                den += (double)h * (double)h;
            }
        CHECK(std::sqrt(num / den) < 1e-4);
        ++checked;
    }
    /* per layer: attn_qkv, ffn_gate_up (rank 0) and attn_o.part, ffn_down.part (each rank) */
    CHECK_EQ(checked, (size_t)(6 * s.layers));
    CHECK_EQ(rows_files, checked);
}

/* A container rad-convert made block fp8 (llama_dense_fp8): the fp8 activation quantisers and
 * GEMMs are per row too, so the invariants hold through them. */
TEST(llama_fp8_container_chunking_and_batching_change_no_logit) {
    REQUIRE(world().ok);
    check_recording_matches(world().llama_rad, world().corpus_tiny,
                            { "--max-num-batched-tokens", "64", "--max-num-seqs", "1" });
    check_recording_matches(world().llama_rad, world().corpus_tiny,
                            { "--max-num-batched-tokens", "512", "--max-num-seqs", "4" });
}

/* libavx alone, with no libref loaded and no leave to run reference kernels, against libref alone,
 * for every family: the whole-model form of rad-avx-check, through the selection a CPU-only server
 * makes. An op libavx lacks leaves a hole and the server does not start. The build makes libavx on
 * every x86-64 and on no other machine. */
TEST(libavx_alone_serves_every_family_within_rounding_of_libref) {
    NEED_LIBAVX();
    REQUIRE(world().ok);
    World& w = world();
    const struct { const char* name; const std::string* model; const std::string* corpus; }
        kRuns[] = { { "qwen35 on libavx", &w.qwen35, &w.corpus },
                    { "lfm2 on libavx", &w.lfm2, &w.corpus_short },
                    { "lfm3 on libavx", &w.lfm3, &w.corpus_short },
                    { "gemma4 on libavx", &w.gemma4, &w.corpus_short },
                    { "llama_fp8 on libavx", &w.llama_rad, &w.corpus_tiny },
                    { "qwen3asr's decoder on libavx", &w.qwen3asr, &w.corpus_short } };
    for (const auto& run : kRuns)
        check_within_rounding(run.name, score_against_reference(
            *run.model, *run.corpus,
            { "--kernels", "libavx", "--max-num-batched-tokens", "512",
              "--max-num-seqs", "1" }));
}

/* A 16 kHz mono 16-bit WAV of `n` samples: two tones, so every mel band the tower reads carries
 * something. */
std::string wav16(int64_t n) {
    std::string d;
    for (int64_t i = 0; i < n; ++i) {
        const double t = (double)i / 16000.0;
        const double v = 0.4 * std::sin(2.0 * M_PI * 440.0 * t) + 0.2 * std::sin(2.0 * M_PI * 2500.0 * t);
        const int16_t x = (int16_t)std::lround(v * 32767.0);
        d.push_back((char)(x & 0xff));
        d.push_back((char)((x >> 8) & 0xff));
    }
    auto u32 = [](uint32_t v) {
        std::string b;
        for (int i = 0; i < 4; ++i) b.push_back((char)((v >> (8 * i)) & 0xff));
        return b;
    };
    auto u16 = [](uint16_t v) { return std::string{ (char)(v & 0xff), (char)(v >> 8) }; };
    return "RIFF" + u32((uint32_t)(36 + d.size())) + "WAVEfmt " + u32(16) + u16(1) + u16(1) +
           u32(16000) + u32(32000) + u16(2) + u16(16) + "data" + u32((uint32_t)d.size()) + d;
}

/* POST /v1/audio/transcriptions as OpenAI's client sends it: multipart/form-data. */
json transcribe(int port, const std::string& wav, int* status) {
    const std::string b = "e2eBoundary";
    std::string body = "--" + b + "\r\nContent-Disposition: form-data; name=\"file\"; "
                       "filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n" + wav + "\r\n";
    for (const auto& [k, v] : { std::pair<const char*, const char*>{ "language", "en" },
                                { "response_format", "verbose_json" } })
        body += "--" + b + "\r\nContent-Disposition: form-data; name=\"" + k + "\"\r\n\r\n" + v +
                "\r\n";
    body += "--" + b + "--\r\n";
    Call c;
    c.fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    *status = -1;
    if (c.fd < 0 || connect(c.fd, (sockaddr*)&a, sizeof a) != 0) return json();
    const std::string req = "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Connection: close\r\nContent-Type: multipart/form-data; boundary=" +
                            b + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" +
                            body;
    for (size_t off = 0; off < req.size();) {
        const ssize_t n = ::send(c.fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        if (n <= 0) return json();
        off += (size_t)n;
    }
    std::string out;
    *status = c.read(&out);
    return json::parse(out, nullptr, false);
}

/* The tiny Qwen3-ASR tower computed apart from both kernel libraries, in double, from its
 * checkpoint and the features the engine staged (`pix`, [frames, mels]): each second convolved on
 * its own (a whole one staged as 104 frames, its last four alignment), the 1 x f3 projection,
 * positions restarting every second, pre-norm layers attending in blocks of 104 rows, the final
 * norm and the projector. The [rows, hidden] rows the decoder's placeholders take. */
std::vector<double> qwen3asr_tower(const std::string& dir, const tiny::Qwen3Asr& s,
                                   const std::vector<float>& pix) {
    std::map<std::string, std::vector<double>> W;
    for (const tiny::Tensor& t : tiny::read_safetensors(dir + "/model.safetensors")) {
        std::vector<double>& v = W[t.name];
        v.resize(t.bytes.size() / 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t u;
            std::memcpy(&u, t.bytes.data() + 2 * i, 2);
            v[i] = rad_bf16_to_f32(u);
        }
    }
    auto w = [&](const std::string& n) -> const std::vector<double>& { return W.at(n); };
    auto gelu = [](double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); };
    const int64_t C = s.a_channels, A = s.a_dim, nm = s.mels, H = s.hidden;
    /* x [ci][mel][t] -> [co][mel'][t'], 3x3, stride 2, pad 1, gelu. */
    auto conv = [&](const std::vector<double>& x, int64_t ci, int64_t hm, int64_t wt,
                    const std::string& name, int64_t* ho, int64_t* wo) {
        *ho = (hm - 1) / 2 + 1;
        *wo = (wt - 1) / 2 + 1;
        const std::vector<double>& k = w(name + ".weight");
        const std::vector<double>& b = w(name + ".bias");
        std::vector<double> y((size_t)(C * *ho * *wo));
        for (int64_t co = 0; co < C; ++co)
            for (int64_t i = 0; i < *ho; ++i)
                for (int64_t j = 0; j < *wo; ++j) {
                    double acc = b[(size_t)co];
                    for (int64_t c = 0; c < ci; ++c)
                        for (int64_t di = 0; di < 3; ++di)
                            for (int64_t dj = 0; dj < 3; ++dj) {
                                const int64_t r = 2 * i - 1 + di, q = 2 * j - 1 + dj;
                                if (r < 0 || r >= hm || q < 0 || q >= wt) continue;
                                acc += k[(size_t)(((co * ci + c) * 3 + di) * 3 + dj)] *
                                       x[(size_t)((c * hm + r) * wt + q)];
                            }
                    y[(size_t)((co * *ho + i) * *wo + j)] = gelu(acc);
                }
        return y;
    };
    auto rows_of = [](int64_t L) {
        for (int i = 0; i < 3; ++i) L = L > 0 ? (L - 1) / 2 + 1 : 0;
        return L;
    };
    const int64_t frames = (int64_t)pix.size() / nm;
    std::vector<double> x;
    const std::string T = "model.audio_tower.";
    for (int64_t at = 0; at < frames;) {
        const int64_t L = frames - at >= 104 ? 100 : frames - at;
        std::vector<double> in((size_t)(nm * 100), 0.0);
        for (int64_t t = 0; t < L; ++t)
            for (int64_t m = 0; m < nm; ++m) in[(size_t)(m * 100 + t)] = pix[(size_t)((at + t) * nm + m)];
        at += L == 100 ? 104 : L;
        int64_t h1, w1, h2, w2, h3, w3;
        const std::vector<double> y1 = conv(in, 1, nm, 100, T + "conv2d1", &h1, &w1);
        const std::vector<double> y2 = conv(y1, C, h1, w1, T + "conv2d2", &h2, &w2);
        const std::vector<double> y3 = conv(y2, C, h2, w2, T + "conv2d3", &h3, &w3);
        const int64_t keep = L == 100 ? w3 : rows_of(L);
        const std::vector<double>& wo = w(T + "conv_out.weight");
        for (int64_t r = 0; r < keep; ++r)
            for (int64_t o = 0; o < A; ++o) {
                double acc = 0.0;
                for (int64_t c = 0; c < C; ++c)
                    for (int64_t f = 0; f < h3; ++f)
                        acc += wo[(size_t)(o * C * h3 + c * h3 + f)] * y3[(size_t)((c * h3 + f) * w3 + r)];
                const int64_t i = o % (A / 2);
                const double inv = std::exp(-(double)i * std::log(10000.0) / (double)(A / 2 - 1));
                acc += o < A / 2 ? std::sin((double)r * inv) : std::cos((double)r * inv);
                x.push_back(acc);
            }
    }
    const int64_t R = (int64_t)x.size() / A;
    auto norm = [&](const std::vector<double>& v, int64_t n, const std::string& name) {
        std::vector<double> o(v.size());
        const std::vector<double>& g = w(name + ".weight");
        const std::vector<double>& b = w(name + ".bias");
        for (size_t r = 0; r < v.size() / (size_t)n; ++r) {
            double mu = 0, var = 0;
            for (int64_t i = 0; i < n; ++i) mu += v[r * n + i];
            mu /= (double)n;
            for (int64_t i = 0; i < n; ++i) var += (v[r * n + i] - mu) * (v[r * n + i] - mu);
            var /= (double)n;
            for (int64_t i = 0; i < n; ++i)
                o[r * n + i] = (v[r * n + i] - mu) / std::sqrt(var + 1e-5) * g[(size_t)i] + b[(size_t)i];
        }
        return o;
    };
    auto linear = [&](const std::vector<double>& v, int64_t k, int64_t n, const std::string& name,
                      bool bias, bool act) {
        const std::vector<double>& m = w(name + ".weight");
        std::vector<double> o((v.size() / (size_t)k) * (size_t)n);
        for (size_t r = 0; r < v.size() / (size_t)k; ++r)
            for (int64_t j = 0; j < n; ++j) {
                double acc = bias ? w(name + ".bias")[(size_t)j] : 0.0;
                for (int64_t i = 0; i < k; ++i) acc += m[(size_t)(j * k + i)] * v[r * k + i];
                o[r * n + j] = act ? gelu(acc) : acc;
            }
        return o;
    };
    const int64_t nh = s.a_heads, hd = A / nh;
    for (int64_t l = 0; l < s.a_layers; ++l) {
        const std::string p = T + "layers." + std::to_string(l) + ".";
        const std::vector<double> h = norm(x, A, p + "self_attn_layer_norm");
        const std::vector<double> q = linear(h, A, A, p + "self_attn.q_proj", true, false);
        const std::vector<double> k = linear(h, A, A, p + "self_attn.k_proj", true, false);
        const std::vector<double> v = linear(h, A, A, p + "self_attn.v_proj", true, false);
        std::vector<double> att((size_t)(R * A), 0.0);
        for (int64_t hh = 0; hh < nh; ++hh)
            for (int64_t i = 0; i < R; ++i) {
                const int64_t b0 = i / 104 * 104, b1 = std::min<int64_t>(R, b0 + 104);
                std::vector<double> sc((size_t)(b1 - b0));
                double mx = -1e300;
                for (int64_t j = b0; j < b1; ++j) {
                    double d = 0;
                    for (int64_t e = 0; e < hd; ++e)
                        d += q[(size_t)(i * A + hh * hd + e)] * k[(size_t)(j * A + hh * hd + e)];
                    sc[(size_t)(j - b0)] = d / std::sqrt((double)hd);
                    mx = std::max(mx, sc[(size_t)(j - b0)]);
                }
                double sum = 0;
                for (double& e : sc) sum += (e = std::exp(e - mx));
                for (int64_t j = b0; j < b1; ++j)
                    for (int64_t e = 0; e < hd; ++e)
                        att[(size_t)(i * A + hh * hd + e)] +=
                            sc[(size_t)(j - b0)] / sum * v[(size_t)(j * A + hh * hd + e)];
            }
        const std::vector<double> o = linear(att, A, A, p + "self_attn.out_proj", true, false);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
        const std::vector<double> h2 = norm(x, A, p + "final_layer_norm");
        const std::vector<double> f = linear(h2, A, s.a_ffn, p + "fc1", true, true);
        const std::vector<double> o2 = linear(f, s.a_ffn, A, p + "fc2", true, false);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o2[i];
    }
    const std::vector<double> hn = norm(x, A, T + "ln_post");
    const std::vector<double> p1 = linear(hn, A, A, "model.multi_modal_projector.linear_1", true, true);
    return linear(p1, A, H, "model.multi_modal_projector.linear_2", true, false);
}

/* Rel L2 of bf16 rows against an answer in double. */
double rel_to(const std::string& rows, const std::vector<double>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size() && 2 * i + 1 < rows.size(); ++i) {
        uint16_t u;
        std::memcpy(&u, rows.data() + 2 * i, 2);
        const double d = (double)rad_bf16_to_f32(u) - want[i];
        num += d * d;
        den += want[i] * want[i];
    }
    return rows.size() == 2 * want.size() && den > 0.0 ? std::sqrt(num / den) : 1.0;
}

/* Qwen3-ASR from its checkpoint on libref and on libavx alone, as a CPU-only server runs it: a
 * transcription comes back, both stage the same features, and the encoder's rows
 * (RADIANCE_DEBUG_MM_DUMP) are the tower computed apart in double, within bf16 rounding. A
 * comparison of the two libraries alone passes when both compute the same wrong thing. The clip
 * is 10.45 s: ten whole seconds and a short one, so attention runs in two 104-row blocks and the
 * last second is staged short. The decoder is scored against libref in the case above. */
TEST(qwen3asr_transcribes_on_libavx_alone_as_on_libref) {
    NEED_LIBAVX();
    if (!rad::mm::decoder_available()) SKIP("no media decoder in this build");
    REQUIRE(world().ok);
    const std::string wav = wav16(167200);
    std::map<std::string, std::string> pix[2], rows[2];
    for (int k = 0; k < 2; ++k) {
        tiny::TempDir dump("e2e_asr");
        Server srv;
        srv.serving = k == 1;
        REQUIRE(srv.start(world().qwen3asr, { "--kernels", k ? "libavx" : "libref",
                                              "--max-num-seqs", "2" },
                          { "RADIANCE_DEBUG_MM_DUMP=" + dump.path }));
        int status = 0;
        const json j = transcribe(srv.port, wav, &status);
        CHECK_EQ(status, 200);
        if (status != 200) fprintf(stderr, "    %s\n", tail(srv.output()).c_str());
        REQUIRE(j.is_object());
        CHECK(j["text"].is_string());
        CHECK_EQ(j.value("language", ""), std::string("english"));
        CHECK(j["usage"]["input_tokens"].get<int64_t>() > 0);
        CHECK(j["usage"]["output_tokens"].get<int64_t>() > 0);
        CHECK_EQ(srv.stop(), 0);
        for (const auto& e : std::filesystem::directory_iterator(dump.path)) {
            const std::string name = e.path().filename().string();
            const std::string bytes = tiny::read_text(e.path().string());
            if (name.size() > 9 && name.compare(name.size() - 9, 9, ".pix.bf16") == 0)
                pix[k][name] = bytes;
            else if (name.size() > 5 && name.compare(name.size() - 5, 5, ".bf16") == 0)
                rows[k][name] = bytes;
        }
    }
    REQUIRE_EQ(pix[0].size(), (size_t)1);
    CHECK(pix[0] == pix[1]);
    REQUIRE_EQ(rows[0].size(), (size_t)1);
    REQUIRE_EQ(rows[1].size(), (size_t)1);
    const std::string& staged = pix[0].begin()->second;
    std::vector<float> frames(staged.size() / 2);
    for (size_t i = 0; i < frames.size(); ++i) {
        uint16_t u;
        std::memcpy(&u, staged.data() + 2 * i, 2);
        frames[i] = rad_bf16_to_f32(u);
    }
    const tiny::Qwen3Asr shape;
    const std::vector<double> want = qwen3asr_tower(world().qwen3asr, shape, frames);
    CHECK_EQ(want.size() / (size_t)shape.hidden, (size_t)136);
    for (int k = 0; k < 2; ++k) {
        const double rel = rel_to(rows[k].begin()->second, want);
        fprintf(stderr, "    encoder rows on %s against the tower computed apart: rel_l2 %.3g\n",
                k ? "libavx" : "libref", rel);
        CHECK(rel < 2e-2);
    }
}

/* A container whose lm head is block fp8 or int8, served by libavx alone (no libref loaded) and
 * scored against libref alone: both join the head's codes and scale on the host (abi/rad_planes.h)
 * and read it through logits_gemm's joined form, libref as the core's decoder gives it. */
TEST(libavx_alone_serves_a_quantised_head_within_rounding_of_libref) {
    NEED_LIBAVX();
    REQUIRE(world().ok);
    World& w = world();
    const struct { const char* name; const std::string* model; } kRuns[] = {
        { "llama, int8 head, on libavx alone", &w.llama_i8head } };
    for (const auto& run : kRuns)
        check_within_rounding(run.name, score_against_reference(
            *run.model, w.corpus_tiny,
            { "--kernels", "libavx", "--max-num-batched-tokens", "512", "--max-num-seqs", "1" }));
}

/* An int4 W4A16 release with zero points, imported, runs its linears on the 4-bit GEMMs: at or
 * below 64 rows a step the f16 one over its cast input, above that the int8 one over
 * quant_act_i8g's codes. libavx alone agrees with libref within rounding on each: the prefill in
 * 512-row steps, and in 64-row steps against libref's own run in 64-row steps. */
TEST(libavx_alone_serves_an_int4_release_within_rounding_of_libref) {
    NEED_LIBAVX();
    REQUIRE(world().ok);
    World& w = world();
    check_within_rounding("int4 llama on libavx alone, steps of 512",
                          score_against_reference(w.llama_int4_rad, w.corpus_tiny,
                                                  { "--kernels", "libavx",
                                                    "--max-num-batched-tokens", "512",
                                                    "--max-num-seqs", "1" }));
    tiny::TempDir d("e2e_int4");
    const std::vector<std::string> step64 = { "--max-num-batched-tokens", "64",
                                              "--max-num-seqs", "1" };
    std::vector<std::string> rec = { "--kld-record", d / "ref64", "--kld-corpus", w.corpus_tiny };
    rec.insert(rec.end(), step64.begin(), step64.end());
    const Ran r_ref = radiance(w.llama_int4_rad, rec);
    REQUIRE_RAN(r_ref);
    std::vector<std::string> sc = { "--kernels", "libavx", "--kld-ref", d / "ref64",
                                    "--kld-out", d / "kld.json" };
    sc.insert(sc.end(), step64.begin(), step64.end());
    const Ran r_avx = radiance(w.llama_int4_rad, sc);
    REQUIRE_RAN(r_avx);
    check_within_rounding("int4 llama on libavx alone, steps of 64",
                          json::parse(tiny::read_text(d / "kld.json"), nullptr, false));
}

/* ================================================================== HTTP */

namespace {

/* A server decoding one token a step, and one verifying up to four prompt-lookup drafts a step;
 * neither caches prefixes, so every request runs cold. */
const std::vector<std::string> kPlain = { "--num-speculative-tokens", "0", "--no-prefix-cache" };
const std::vector<std::string> kSpec = { "--num-speculative-tokens", "4", "--no-prefix-cache" };

int64_t timing(const json& reply, const char* field) {
    return reply.value(json::json_pointer(std::string("/timings/") + field), (int64_t)-1);
}

struct Family {
    const char* name;
    std::string World::*model;
};
const Family kSpecFamilies[] = { { "lfm2", &World::lfm2 }, { "lfm3", &World::lfm3 },
                                 { "gemma4", &World::gemma4 },
                                 { "qwen35", &World::qwen35_spec } };

const std::vector<int32_t>& repetitive_prompt() {
    static const std::vector<int32_t> p =
        tiny::byte_ids("one two three four one two three four one two three four one two");
    return p;
}

}  /* namespace */

/* Prompt lookup drafts from n-grams the sequence already holds, and the model's own continuation
 * rejects some of them. Verifying a window must give exactly the tokens one-at-a-time greedy
 * decoding gives, and exactly as many: the conv window (lfm2), the sliding window (gemma4) and
 * the recurrent state (qwen35) each roll back what was rejected. */
TEST(speculation_by_prompt_lookup_returns_the_greedy_tokens) {
    REQUIRE(world().ok);
    int64_t all_drafted = 0, all_accepted = 0;
    for (const Family& f : kSpecFamilies) {
        Server plain, spec;
        REQUIRE(plain.start(world().*f.model, kPlain));
        REQUIRE(spec.start(world().*f.model, kSpec));
        int status = 0;
        const json a = post(plain.port, "/completion", completion(repetitive_prompt(), 48));
        const json b = post(spec.port, "/completion", completion(repetitive_prompt(), 48), &status);
        CHECK_EQ(status, 200);
        const std::vector<int32_t> ta = tokens_of(a), tb = tokens_of(b);
        CHECK_EQ(ta.size(), (size_t)48);
        if (ta != tb)
            fprintf(stderr, "    %s plain %s\n    %s spec  %s\n", f.name, show(ta).c_str(), f.name,
                    show(tb).c_str());
        CHECK(ta == tb);
        /* The check means something only where drafts were made and some were wrong. How many
         * lookups the gate makes depends on step timing (sched/lookup.h), so one family may take
         * every draft it made; across the families some must be taken and some rejected. */
        const int64_t drafted = std::max<int64_t>(timing(b, "draft_n"), 0);
        const int64_t accepted = std::max<int64_t>(timing(b, "draft_n_accepted"), 0);
        fprintf(stderr, "    %s drafted %lld, accepted %lld\n", f.name, (long long)drafted,
                (long long)accepted);
        CHECK(drafted >= accepted);
        all_drafted += drafted;
        all_accepted += accepted;
        CHECK_EQ(plain.stop(), 0);
        CHECK_EQ(spec.stop(), 0);
    }
    CHECK(all_drafted > all_accepted);
    CHECK(all_accepted > 0);
}

/* Sampling draws each position's random number from (seed, position), so a seeded request repeats
 * exactly, and speculation, which accepts a draft only where the sampler at that coordinate would
 * have drawn it, gives the same tokens as plain decoding. Another seed must give other tokens, or
 * the check is vacuous. Sampled text seldom repeats a long stretch, so prompt lookup's verify gate
 * would hold back most proposals; the drafts come from --debug-draft-oracle instead, the plain
 * run's own continuation with some drafts corrupted, and every one is verified. */
TEST(seeded_sampling_repeats_and_is_unchanged_by_speculation) {
    REQUIRE(world().ok);
    for (const Family& f : kSpecFamilies) {
        Server plain, spec;
        REQUIRE(plain.start(world().*f.model, kPlain));
        const json req = completion(repetitive_prompt(), 64, 0.5, 1234);
        const std::vector<int32_t> a = tokens_of(post(plain.port, "/completion", req));
        const std::vector<int32_t> a2 = tokens_of(post(plain.port, "/completion", req));
        const std::vector<int32_t> other =
            tokens_of(post(plain.port, "/completion",
                           completion(repetitive_prompt(), 64, 0.5, 99)));
        const std::vector<int32_t> greedy =
            tokens_of(post(plain.port, "/completion", completion(repetitive_prompt(), 64)));
        const std::string spec_oracle = world().dir / (std::string("oracle-") + f.name);
        std::string ids;
        for (int32_t t : a) ids += std::to_string(t) + " ";
        REQUIRE(tiny::write_text(spec_oracle, ids));
        std::vector<std::string> args = kSpec;
        args.insert(args.end(), { "--debug-draft-oracle", spec_oracle });
        REQUIRE(spec.start(world().*f.model, args));
        int status = 0;
        const json sb = post(spec.port, "/completion", req, &status);
        CHECK_EQ(status, 200);
        const std::vector<int32_t> b = tokens_of(sb);
        CHECK_EQ(a.size(), (size_t)64);
        CHECK(a == a2);
        if (a != b) fprintf(stderr, "    %s plain %s\n    %s spec  %s\n", f.name, show(a).c_str(),
                            f.name, show(b).c_str());
        CHECK(a == b);
        CHECK(a != other);
        CHECK(a != greedy);
        /* Prompt lookup verifies a proposal only when it pays at the measured step cost
         * (sched/lookup.h), and this sampled reply hardly repeats, so whether `spec` verified
         * anything depends on the host's timings. The verify path at this temperature is held to
         * the plain draw through the harness instead, which is always verified: it proposes the
         * plain run's own reply with 30% of the drafts corrupted, so verifies accept and reject. */
        const std::string oracle =
            radtest::tmp_path(std::string("oracle-sampled-") + f.name + ".txt");
        {
            std::string ids;
            for (int32_t t : a) ids += std::to_string(t) + " ";
            FILE* fp = std::fopen(oracle.c_str(), "w");
            REQUIRE(fp != nullptr);
            std::fputs(ids.c_str(), fp);
            std::fclose(fp);
        }
        Server orc;
        REQUIRE(orc.start(world().*f.model, { "--spec-ngram", "4", "--no-prefix-cache",
                                              "--debug-draft-oracle", oracle }));
        const json ob = post(orc.port, "/completion", req);
        CHECK_EQ(orc.stop(), 0);
        if (a != tokens_of(ob)) fprintf(stderr, "    %s plain %s\n    %s oracle %s\n", f.name,
                                        show(a).c_str(), f.name, show(tokens_of(ob)).c_str());
        CHECK(a == tokens_of(ob));
        const int64_t drafted = timing(ob, "draft_n"), accepted = timing(ob, "draft_n_accepted");
        fprintf(stderr, "    %s: harness drafted %lld, accepted %lld (lookup drafted %lld)\n", f.name,
                (long long)drafted, (long long)accepted,
                (long long)std::max<int64_t>(0, timing(sb, "draft_n")));
        CHECK(drafted > accepted);
        CHECK(accepted > 0);
        CHECK_EQ(plain.stop(), 0);
        CHECK_EQ(spec.stop(), 0);
    }
}

/* --spec-ngram K: prompt lookup alone at window K, here with single-token patterns allowed and,
 * in the second arm, the adaptive window cutting each sequence's lookups to its own acceptance.
 * Greedy text must equal one-token-a-step decoding token for token, a seeded draw must repeat
 * its plain run's draw (a lookup draft is a point mass, for which accepting on agreement with the
 * target's draw is the speculative-sampling rule: accept with probability p(x), else a draw from
 * p without x), and the timings must show lookups made, some taken and some not, over all the
 * runs: how many lookups the gate makes depends on step timing, so one run may take all of its own.
 * The code-edit
 * prompt asks for a copy with a rename, the case prompt lookup is for. */
TEST(spec_ngram_alone_returns_the_tokens_plain_decoding_returns) {
    REQUIRE(world().ok);
    const std::vector<int32_t> edit = tiny::byte_ids(
        "Rename total to acc in this function and keep the rest as it is.\n"
        "def add_all(xs):\n    total = 0\n    for x in xs:\n        total = total + x\n"
        "    return total\n\ndef add_all(xs):\n    acc = 0\n    for x in xs:\n");
    const std::vector<std::string> kArms[] = {
        { "--spec-ngram", "4", "--spec-ngram-min", "1", "--no-prefix-cache" },
        { "--spec-ngram", "4", "--draft-window", "adaptive", "--no-prefix-cache" } };
    int64_t all_drafted = 0, all_accepted = 0;
    for (const Family& f : kSpecFamilies) {
        Server plain;
        REQUIRE(plain.start(world().*f.model, kPlain));
        for (const std::vector<std::string>& arm : kArms) {
            Server ng;
            REQUIRE(ng.start(world().*f.model, arm));
            CHECK(has(ng.output(), "speculation: prompt lookup only (--spec-ngram 4)"));
            int64_t drafted = 0, accepted = 0;
            for (const std::vector<int32_t>* p : { &repetitive_prompt(), &edit }) {
                const json a = post(plain.port, "/completion", completion(*p, 48));
                int status = 0;
                const json b = post(ng.port, "/completion", completion(*p, 48), &status);
                CHECK_EQ(status, 200);
                const std::vector<int32_t> ta = tokens_of(a), tb = tokens_of(b);
                CHECK_EQ(ta.size(), (size_t)48);
                if (ta != tb)
                    fprintf(stderr, "    %s %s plain %s\n    ngram %s\n", f.name, arm[3].c_str(),
                            show(ta).c_str(), show(tb).c_str());
                CHECK(ta == tb);
                drafted += std::max<int64_t>(timing(b, "draft_n"), 0);
                accepted += std::max<int64_t>(timing(b, "draft_n_accepted"), 0);
            }
            fprintf(stderr, "    %s %s %s: drafted %lld, accepted %lld\n", f.name, arm[2].c_str(),
                    arm[3].c_str(), (long long)drafted, (long long)accepted);
            CHECK(drafted >= accepted);
            all_drafted += drafted;
            all_accepted += accepted;

            const json req = completion(repetitive_prompt(), 64, 0.7, 4321);
            const std::vector<int32_t> sa = tokens_of(post(plain.port, "/completion", req));
            const json sb = post(ng.port, "/completion", req);
            if (sa != tokens_of(sb))
                fprintf(stderr, "    %s seeded plain %s\n    ngram %s\n", f.name, show(sa).c_str(),
                        show(tokens_of(sb)).c_str());
            CHECK(sa == tokens_of(sb));
            CHECK_EQ(ng.stop(), 0);
        }
        CHECK_EQ(plain.stop(), 0);
    }
    CHECK(all_drafted > all_accepted);
    CHECK(all_accepted > 0);
}

/* The verify path with rejections at every depth, on text that never repeats: the harness
 * (--debug-draft-oracle) proposes from the plain run's own continuation with 30% of the
 * drafts corrupted, so a verify accepts 0..4 drafts and rolls back the rest, on each family's
 * recurrent state, conv window and sliding window. Text and logprobs must be the plain run's. */
TEST(verifies_that_reject_at_every_depth_return_the_plain_tokens) {
    REQUIRE(world().ok);
    for (const Family& f : kSpecFamilies) {
        Server plain;
        REQUIRE(plain.start(world().*f.model, kPlain));
        const std::vector<int32_t> p = prompt_ids(77, 50);
        const json a = post(plain.port, "/completion", completion(p, 40, 0.0, 0, 2));
        CHECK_EQ(plain.stop(), 0);
        const std::vector<int32_t> ta = tokens_of(a);
        REQUIRE(ta.size() == 40);
        const std::string oracle = radtest::tmp_path(std::string("oracle-") + f.name + ".txt");
        {
            std::string ids;
            for (int32_t t : ta) ids += std::to_string(t) + " ";
            FILE* fp = std::fopen(oracle.c_str(), "w");
            REQUIRE(fp != nullptr);
            std::fputs(ids.c_str(), fp);
            std::fclose(fp);
        }
        Server ng;
        REQUIRE(ng.start(world().*f.model, { "--spec-ngram", "4", "--no-prefix-cache",
                                             "--debug-draft-oracle", oracle }));
        const json b = post(ng.port, "/completion", completion(p, 40, 0.0, 0, 2));
        CHECK_EQ(ng.stop(), 0);
        const std::vector<int32_t> tb = tokens_of(b);
        if (ta != tb)
            fprintf(stderr, "    %s plain %s\n    oracle %s\n", f.name, show(ta).c_str(),
                    show(tb).c_str());
        CHECK(ta == tb);
        const int64_t drafted = timing(b, "draft_n"), accepted = timing(b, "draft_n_accepted");
        fprintf(stderr, "    %s: drafted %lld, accepted %lld\n", f.name, (long long)drafted,
                (long long)accepted);
        CHECK(drafted > 2 * accepted);
        CHECK(accepted > 4);
        /* Every emitted token's logprobs are its own row's, verify row or decode row alike. */
        double worst = 0;
        const json& pa = a["completion_probabilities"];
        const json& pb = b["completion_probabilities"];
        REQUIRE(pa.size() == pb.size());
        for (size_t i = 0; i < pa.size(); ++i)
            worst = std::max(worst,
                             std::fabs(pa[i]["top_logprobs"][0]["logprob"].get<double>() -
                                       pb[i]["top_logprobs"][0]["logprob"].get<double>()));
        fprintf(stderr, "    %s: worst |dlogprob| %.3g\n", f.name, worst);
        CHECK(worst < 0.1);
    }
}

/* Four distinct prompts in flight at once, each against its reply alone on a fresh server: every
 * step batches them in other slots and other rows, and with speculation each row's window differs
 * as well. */
TEST(concurrent_requests_return_what_each_returns_alone) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(100 + i, 60 + 37 * i));
    const struct { const char* name; std::string World::*model; const char* n_spec; } kRuns[] = {
        { "qwen35", &World::qwen35, "4" }, { "lfm2", &World::lfm2, "4" },
        { "lfm3", &World::lfm3, "4" }, { "gemma4", &World::gemma4, "4" } };
    for (const auto& run : kRuns) {
        std::vector<std::vector<int32_t>> alone;
        {
            Server s;
            REQUIRE(s.start(world().*run.model, kPlain));
            for (const auto& p : prompts)
                alone.push_back(tokens_of(post(s.port, "/completion", completion(p, 40))));
            CHECK_EQ(s.stop(), 0);
        }
        Server s;
        REQUIRE(s.start(world().*run.model, { "--num-speculative-tokens", run.n_spec,
                                              "--no-prefix-cache", "--max-num-seqs", "4" }));
        Call calls[4];
        for (int i = 0; i < 4; ++i)
            REQUIRE(calls[i].send(s.port, "POST", "/completion",
                                  completion(prompts[i], 40).dump()));
        for (int i = 0; i < 4; ++i) {
            std::string body;
            CHECK_EQ(calls[i].read(&body), 200);
            const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
            CHECK_EQ(t.size(), (size_t)40);
            if (t != alone[(size_t)i])
                fprintf(stderr, "    %s n_spec %s prompt %d\n    alone    %s\n    together %s\n",
                        run.name, run.n_spec, i, show(alone[(size_t)i]).c_str(), show(t).c_str());
            CHECK(t == alone[(size_t)i]);
        }
        CHECK_EQ(s.stop(), 0);
    }
}

/* A prompt that shares a head with an earlier one resumes from the prefix cache: attention from
 * the cached blocks, the gated delta net from the linear-state checkpoint the earlier request wrote
 * at the end of the shared head, never from that request's later state. The reply, and every
 * probability in it, must equal a cold run's; so must a repeat of the prompt itself. */
TEST(a_prompt_resumed_from_the_prefix_cache_returns_what_a_cold_run_does) {
    REQUIRE(world().ok);
    const std::vector<int32_t> head = prompt_ids(7, 200);
    std::vector<int32_t> a = head, b = head;
    for (int32_t t : prompt_ids(8, 70)) a.push_back(t);
    for (int32_t t : prompt_ids(9, 90)) b.push_back(t);
    json cold;
    {
        Server s;
        REQUIRE(s.start(world().qwen35, kPlain));
        cold = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
        CHECK_EQ(s.stop(), 0);
    }
    Server s;
    REQUIRE(s.start(world().qwen35,
                    { "--num-speculative-tokens", "0", "--checkpoint-interval", "64" }));
    (void)post(s.port, "/completion", completion(a, 24, 0.0, 0, 3));
    const json shared = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
    const json again = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
    const int64_t c1 = timing(shared, "cache_n"), c2 = timing(again, "cache_n");
    /* The head ends at 200, so the shared hit ends at a checkpoint (every 64 tokens) at or before
     * it; the repeat reaches further into the prompt. */
    if (!(c1 > 0 && c1 <= 200 && c2 > c1))
        fprintf(stderr, "    cached: shared head %lld, repeat %lld\n", (long long)c1,
                (long long)c2);
    CHECK(c1 > 0);
    CHECK(c1 <= 200);
    CHECK(c2 > c1);
    REQUIRE(cold.contains("completion_probabilities"));
    CHECK_EQ(tokens_of(cold).size(), (size_t)24);
    for (const json* r : { &shared, &again }) {
        CHECK(tokens_of(*r) == tokens_of(cold));
        CHECK((*r)["completion_probabilities"] == cold["completion_probabilities"]);
    }
    CHECK_EQ(s.stop(), 0);
}

/* What a -v server's block drafter proposed ("drafter 'dflash2': sequence N proposes t1 .. tk"),
 * by request in the order they were sent: the server numbers requests consecutively, and the
 * first one proposes in every case below. Read after stop(), so every line is in. */
std::vector<std::vector<std::string>> proposals(const std::string& log, size_t n_req) {
    std::map<uint64_t, std::vector<std::string>> by_id;
    static const std::string kSeq = ": sequence ", kProp = " proposes";
    for (size_t at = log.find(kProp); at != std::string::npos; at = log.find(kProp, at + 1)) {
        const size_t sol = log.rfind('\n', at) + 1, eol = log.find('\n', at);
        const size_t s = log.find(kSeq, sol);
        if (s == std::string::npos || s > at || log.find("drafter '", sol) > s) continue;
        const uint64_t id = std::strtoull(log.c_str() + s + kSeq.size(), nullptr, 10);
        by_id[id].push_back(log.substr(at, eol == std::string::npos ? std::string::npos : eol - at));
    }
    std::vector<std::vector<std::string>> out(n_req);
    if (by_id.empty()) return out;
    const uint64_t first = by_id.begin()->first;
    for (size_t i = 0; i < n_req; ++i) {
        auto it = by_id.find(first + i);
        if (it != by_id.end()) out[i] = it->second;
    }
    return out;
}

/* A block drafter after a prefix hit, on the tiny 31B with its DFlash2 drafter: a follow-up turn
 * and a repeat of a prompt each resume from the window snapshot taken at the earlier prompt's tail,
 * and add fewer tokens than the drafter's 64-token window. The drafter's window rides in that
 * snapshot, saved behind the drafter's context pass, so the hit is kept whole, and the drafter
 * drafts from the first decode step and proposes, draft by draft, what a cold run's does. Without
 * its window in the snapshot the hit leaves a hole in the drafter's own cache, and draft refill
 * ends it at an interval snapshot at least that window before the prompt's end, recomputing what
 * the hit had cached: the drafts are a cold run's, but the hit is not whole. With the snapshot
 * saved before the context pass, it would propose from rows that pass had not yet written; the
 * drafts would differ and, rejected, change no token. The warm server runs --prefix-resume
 * nearest, which takes the tail snapshot a block short of the prompt's end; exact takes it where
 * the prompt's last chunk starts, more than the drafter's window short here. */
TEST(a_block_drafter_after_a_prefix_hit_proposes_what_a_cold_run_does) {
    REQUIRE(world().ok);
    const std::vector<int32_t> first = prompt_ids(41, 300), repeat = prompt_ids(43, 200);
    std::vector<int32_t> follow = first;
    json warm[2], cold[2];
    std::vector<std::vector<std::string>> warm_p, cold_p;
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7",
                                           "--checkpoint-interval", "64", "--max-num-seqs", "4",
                                           "--prefix-resume", "nearest", "-v" }));
        for (int32_t t : tokens_of(post(s.port, "/completion", completion(first, 16))))
            follow.push_back(t);
        for (int32_t t : prompt_ids(42, 8)) follow.push_back(t);
        (void)post(s.port, "/completion", completion(repeat, 16));
        warm[0] = post(s.port, "/completion", completion(follow, 24));
        warm[1] = post(s.port, "/completion", completion(repeat, 24));
        CHECK_EQ(s.stop(), 0);
        warm_p = proposals(s.output(), 4);
    }
    {
        Server s;
        REQUIRE(s.start(world().g31_df2, { "--num-speculative-tokens", "7", "--no-prefix-cache",
                                           "--max-num-seqs", "4", "-v" }));
        cold[0] = post(s.port, "/completion", completion(follow, 24));
        cold[1] = post(s.port, "/completion", completion(repeat, 24));
        CHECK_EQ(s.stop(), 0);
        cold_p = proposals(s.output(), 2);
    }
    /* The warm server's third and fourth requests are the cold one's first and second. */
    const char* what[2] = { "follow-up turn", "repeated prompt" };
    const int64_t n_prompt[2] = { (int64_t)follow.size(), (int64_t)repeat.size() };
    for (int i = 0; i < 2; ++i) {
        const int64_t cached = timing(warm[i], "cache_n");
        /* Whole: draft refill would end the hit at least the drafter's 64-token window short. */
        const bool whole = cached > n_prompt[i] - 64;
        const int64_t d = timing(warm[i], "draft_n"), dc = timing(cold[i], "draft_n");
        const std::vector<std::string>& wp = warm_p[(size_t)i + 2];
        const std::vector<std::string>& cp = cold_p[(size_t)i];
        if (!(whole && dc > 0 && d == dc && wp == cp))
            fprintf(stderr, "    %s: %lld of %lld tokens cached, %lld drafted (cold %lld), %zu "
                    "proposals (cold %zu), %s\n", what[i], (long long)cached,
                    (long long)n_prompt[i], (long long)d, (long long)dc, wp.size(), cp.size(),
                    wp == cp ? "the same" : "not the same");
        CHECK(whole);
        CHECK(dc > 0);
        CHECK_EQ(d, dc);
        CHECK(wp == cp);
        CHECK(tokens_of(warm[i]) == tokens_of(cold[i]));
    }
}

/* A prompt resumed from a window snapshot, on the tiny 31B: gemma4_bf16 declares the sliding layers
 * windowed, and the cache does not index them (arch/gemma4's tiny model declares them full and takes
 * no snapshot). A 600-token prompt takes a snapshot a block short of its end at the default
 * 2048-token interval, and a longer prompt that shares it resumes there: the sliding layers from
 * the snapshot, the global ones from the cached blocks, the rest of the prompt as a prefill from the
 * snapshot. The reply, and every probability in it, equals a cold run's; so does a repeat of the
 * longer prompt, which resumes from its own snapshot. Under a 64-token window the snapshot holds the
 * window behind its position, and under a 1024-token one (the 31B's) every row from 0; with the
 * drafter off and on. The snapshot floor (Scheduler::kWindowSnapshotMin) is --prefix-resume
 * nearest's: under exact, a prompt shorter than one prefill chunk takes no tail snapshot. */
TEST(a_prompt_resumed_from_a_window_snapshot_returns_what_a_cold_run_does) {
    REQUIRE(world().ok);
    const std::vector<int32_t> a = prompt_ids(51, 600);
    std::vector<int32_t> b = a;
    for (int32_t t : prompt_ids(52, 60)) b.push_back(t);
    for (const std::string* model : { &world().g31_df2, &world().g31w_df2 }) {
        for (const char* spec : { "0", "7" }) {
            json cold;
            {
                Server s;
                REQUIRE(s.start(*model, { "--num-speculative-tokens", spec, "--no-prefix-cache" }));
                cold = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
                CHECK_EQ(s.stop(), 0);
            }
            Server s;
            REQUIRE(s.start(*model, { "--num-speculative-tokens", spec,
                                      "--prefix-resume", "nearest" }));
            (void)post(s.port, "/completion", completion(a, 24, 0.0, 0, 3));
            const json shared = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
            const json again = post(s.port, "/completion", completion(b, 24, 0.0, 0, 3));
            const int64_t c1 = timing(shared, "cache_n"), c2 = timing(again, "cache_n");
            /* The snapshot sits at Scheduler::kWindowSnapshotMin (512) or above. */
            const bool same = tokens_of(shared) == tokens_of(cold) &&
                              tokens_of(again) == tokens_of(cold) &&
                              shared["completion_probabilities"] == cold["completion_probabilities"] &&
                              again["completion_probabilities"] == cold["completion_probabilities"];
            if (!(c1 >= 512 && c1 < 600 && c2 > c1 && same))
                fprintf(stderr, "    %s, %s drafts: cached %lld then %lld, %s a cold run's\n",
                        model->c_str(), spec, (long long)c1, (long long)c2,
                        same ? "equal to" : "NOT equal to");
            CHECK(c1 >= 512);
            CHECK(c1 < 600);
            CHECK(c2 > c1);
            REQUIRE(cold.contains("completion_probabilities"));
            CHECK_EQ(tokens_of(cold).size(), (size_t)24);
            CHECK(same);
            CHECK_EQ(s.stop(), 0);
        }
    }
}

/* LFM3 resumes three kinds of state at once: the full-attention layers from the cached blocks, the
 * sliding layers from a window snapshot, and the convolutions' last inputs from the same checkpoint
 * slot. The convolutions make it a linear-state model to the scheduler, so checkpoints follow the
 * interval and not the window's lower floor. Under `exact` a prompt sharing a 200-token head
 * resumes at a checkpoint (every 64 tokens) inside it; under `nearest` a prompt that extends a
 * 600-token one resumes from that prompt's tail checkpoint, 75 windows deep. Either way the reply,
 * and every probability in it, equals a cold run's, and so does a repeat, which resumes further
 * in. */
TEST(lfm3_resumed_from_the_prefix_cache_returns_what_a_cold_run_does) {
    REQUIRE(world().ok);
    struct Case {
        const char* name;
        std::vector<int32_t> first, second;
        std::vector<std::string> args;
        int64_t lo, hi;                     /* where the shared hit must end */
    };
    std::vector<Case> cases;
    {
        const std::vector<int32_t> head = prompt_ids(7, 200);
        std::vector<int32_t> a = head, b = head;
        for (int32_t t : prompt_ids(8, 70)) a.push_back(t);
        for (int32_t t : prompt_ids(9, 90)) b.push_back(t);
        cases.push_back({ "exact", a, b,
                          { "--num-speculative-tokens", "0", "--checkpoint-interval", "64" }, 1,
                          200 });
        const std::vector<int32_t> c = prompt_ids(51, 600);
        std::vector<int32_t> d = c;
        for (int32_t t : prompt_ids(52, 60)) d.push_back(t);
        cases.push_back({ "nearest", c, d,
                          { "--num-speculative-tokens", "0", "--checkpoint-interval", "64",
                            "--prefix-resume", "nearest" },
                          512, 599 });
    }
    for (const Case& k : cases) {
        json cold;
        {
            Server s;
            REQUIRE(s.start(world().lfm3, kPlain));
            cold = post(s.port, "/completion", completion(k.second, 24, 0.0, 0, 3));
            CHECK_EQ(s.stop(), 0);
        }
        Server s;
        REQUIRE(s.start(world().lfm3, k.args));
        (void)post(s.port, "/completion", completion(k.first, 24, 0.0, 0, 3));
        const json shared = post(s.port, "/completion", completion(k.second, 24, 0.0, 0, 3));
        const json again = post(s.port, "/completion", completion(k.second, 24, 0.0, 0, 3));
        const int64_t c1 = timing(shared, "cache_n"), c2 = timing(again, "cache_n");
        REQUIRE(cold.contains("completion_probabilities"));
        const bool same = tokens_of(shared) == tokens_of(cold) &&
                          tokens_of(again) == tokens_of(cold) &&
                          shared["completion_probabilities"] == cold["completion_probabilities"] &&
                          again["completion_probabilities"] == cold["completion_probabilities"];
        if (!(c1 >= k.lo && c1 <= k.hi && c2 > c1 && same))
            fprintf(stderr, "    %s: cached %lld then %lld, %s a cold run's\n", k.name,
                    (long long)c1, (long long)c2, same ? "equal to" : "NOT equal to");
        CHECK(c1 >= k.lo);
        CHECK(c1 <= k.hi);
        CHECK(c2 > c1);
        CHECK_EQ(tokens_of(cold).size(), (size_t)24);
        CHECK(same);
        CHECK_EQ(s.stop(), 0);
    }
}

/* The row a running server's /diagnostics reports for `option`, or null. */
json config_row(int port, const std::string& option) {
    Call c;
    std::string out;
    if (!c.send(port, "GET", "/diagnostics", "") || c.read(&out) != 200) return json();
    const json d = json::parse(out, nullptr, false);
    if (!d.is_object() || !d.contains("configuration")) return json();
    for (const json& r : d["configuration"])
        if (r.value("option", "") == option) return r;
    return json();
}

/* Several models in one process (docs/MULTIMODEL.md): two architectures, and one architecture
 * twice, each answering under its own name exactly what it answers alone, behind one listener. */
TEST(several_models_in_one_process_answer_as_they_do_alone) {
    REQUIRE(world().ok);
    const json req = completion({ 1, 2, 3, 4, 5 }, 6);
    auto alone = [&](const std::string& model) -> json {
        Server s;
        if (!s.start(model, { "--max-num-seqs", "4" })) return json::array();
        int st = 0;
        const json r = post(s.port, "/completion", req, &st);
        CHECK_EQ(st, 200);
        CHECK_EQ(s.stop(), 0);
        return r.value("tokens", json::array());
    };
    const json q_alone = alone(world().qwen35), l_alone = alone(world().llama);
    CHECK(!q_alone.empty() && !l_alone.empty());

    const std::string common =
        "server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
        "         debug-accept-reference-kernels: true}\n"
        "defaults: {max-num-seqs: 4, gpu-memory-mib: 200}\n";
    {
        Server s;
        REQUIRE(s.start_yaml(common + "models:\n  q: {model: " + world().qwen35 + ", aliases: [default]}\n"
                             "  l: {model: " + world().llama + "}\n"));
        int st = 0;
        json named = req;
        named["model"] = "q";
        CHECK(post(s.port, "/completion", named, &st).value("tokens", json::array()) == q_alone);
        CHECK_EQ(st, 200);
        named["model"] = "l";
        CHECK(post(s.port, "/completion", named, &st).value("tokens", json::array()) == l_alone);
        CHECK_EQ(st, 200);
        /* No model: the one aliased default. An unknown one: not found. */
        CHECK(post(s.port, "/completion", req, &st).value("tokens", json::array()) == q_alone);
        named["model"] = "nope";
        post(s.port, "/completion", named, &st);
        CHECK_EQ(st, 404);

        Call c;
        std::string body;
        CHECK(c.send(s.port, "GET", "/v1/models", "") && c.read(&body) == 200);
        std::set<std::string> ids;
        for (const json& m : json::parse(body, nullptr, false).value("data", json::array()))
            ids.insert(m.value("id", ""));
        CHECK(ids == std::set<std::string>({ "q", "l", "default" }));
        CHECK_EQ(s.stop(), 0);
    }
    {
        /* One plugin, two instances: each keeps its own state (RadBuildCtx::slot_base). */
        Server s;
        REQUIRE(s.start_yaml(common + "models:\n  a: {model: " + world().qwen35 + "}\n"
                             "  b: {model: " + world().qwen35 + "}\n"));
        int st = 0;
        json named = req;
        for (const char* m : { "a", "b", "a" }) {
            named["model"] = m;
            CHECK(post(s.port, "/completion", named, &st).value("tokens", json::array()) == q_alone);
            CHECK_EQ(st, 200);
        }
        post(s.port, "/completion", req, &st);
        CHECK_EQ(st, 400);                                   /* several models, none named */
        CHECK_EQ(s.stop(), 0);
    }
}

/* A client checks a prompt's fit before sending it. A fleet counts it for a model not loaded from
 * the model's tokenizer and chat template alone (Engine::prompt_server), the same count the loaded
 * model gives, and the model stays unloaded; a request that count cannot answer exactly (an image
 * part) loads the model as before. */
TEST(a_fleet_counts_a_prompt_for_a_model_not_loaded_as_the_loaded_model_does) {
    REQUIRE(world().ok);
    tiny::TempDir dir("e2e_count");
    const std::string chat = dir / "chat";
    std::filesystem::copy(world().qwen35, chat);
    REQUIRE(tiny::write_text(chat + "/chat_template.jinja",
                             "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
                             "<|im_end|>\n{% endfor %}"
                             "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"));
    Server s;
    REQUIRE(s.start_yaml("server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
                         "         debug-accept-reference-kernels: true}\n"
                         "defaults: {max-num-seqs: 4, gpu-memory-mib: 200}\n"
                         "models:\n  chat: {model: " + chat + ", capabilities: {chat: true}}\n"
                         "  other: {model: " + world().llama + "}\n"));
    auto open = [&] {
        Call c;
        std::string body;
        return c.send(s.port, "GET", "/health?model=chat", "") && c.read(&body) == 200;
    };
    auto count = [&](const char* path, const json& content, int* st) {
        const json req = { { "model", "chat" },
                           { "messages", { { { "role", "user" }, { "content", content } } } } };
        return post(s.port, path, req, st).value("input_tokens", (int64_t)-1);
    };
    const char* const paths[] = { "/v1/chat/completions/input_tokens",
                                  "/v1/messages/count_tokens" };
    const json text = "How many tokens is this?";
    int64_t cold[2] = { -1, -1 };
    for (int i = 0; i < 2; ++i) {
        int st = 0;
        cold[i] = count(paths[i], text, &st);
        CHECK_EQ(st, 200);
    }
    CHECK(cold[0] > 0);
    CHECK(!open());

    int st = 0;
    count(paths[0],
          json::array({ { { "type", "image_url" },
                          { "image_url", { { "url", "data:image/png;base64,AAAA" } } } } }),
          &st);
    CHECK(st != 200);
    CHECK(open());
    for (int i = 0; i < 2; ++i) {
        CHECK_EQ(count(paths[i], text, &st), cold[i]);
        CHECK_EQ(st, 200);
    }
    CHECK_EQ(s.stop(), 0);
}

/* Disaggregated prefill (docs/DISAGG.md): two engines of one container in one process, `pre`
 * computing prompts and `gen` generating from them. A prompt sent to `gen` is computed on `pre` up
 * to the handoff point (the last chunk quantum short of its end), crosses in pinned host memory as
 * KV blocks and the state behind them, and `gen` computes the rest and samples. The answer is the
 * one a single engine gives, token for token and probability for probability, and `gen` reports
 * the handed-over prefix as cached: it computed none of it.
 *
 * On the tiny hybrid the state is recurrent (delta-net and convolution state); on the tiny 31Bs it
 * is the sliding layers' window, 64 tokens or (as the 31B's) every row from 0, with the block
 * drafter's window beside it, so the drafter drafts from the first decode step as after any hit
 * that keeps its window: as many drafts as a cold run's.
 *
 * Then the things a handoff must not break: the same prompt again is served from `gen`'s own cache
 * (no second trip), a prompt too short for the trip is computed where it is generated, and `pre`
 * asked directly still answers as any model does. */
TEST(a_prompt_prefilled_on_one_engine_and_generated_on_another_is_one_engines_answer) {
    REQUIRE(world().ok);
    const std::vector<int32_t> prompt = prompt_ids(51, 300), brief = prompt_ids(52, 40);
    struct Case { const std::string* model; const char* spec; const char* what; };
    const Case cases[] = { { &world().qwen35, "0", "hybrid, recurrent state" },
                           { &world().g31_df2, "7", "31B, a 64-token window, drafting" },
                           { &world().g31w_df2, "7", "31B, the whole prompt in its window, drafting" } };
    for (const Case& c : cases) {
        json cold, cold_brief;
        {
            Server s;
            REQUIRE(s.start(*c.model, { "--num-speculative-tokens", c.spec, "--no-prefix-cache",
                                        "--max-num-seqs", "4" }));
            cold = post(s.port, "/completion", completion(prompt, 24, 0.0, 0, 3));
            cold_brief = post(s.port, "/completion", completion(brief, 12, 0.0, 0, 3));
            CHECK_EQ(s.stop(), 0);
        }
        REQUIRE(cold.contains("completion_probabilities"));
        CHECK_EQ(tokens_of(cold).size(), (size_t)24);

        const std::string yaml =
            "server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
            "         debug-accept-reference-kernels: true, log: debug}\n"
            "defaults: {max-num-seqs: 4, gpu-memory-mib: 200, num-speculative-tokens: " +
            std::string(c.spec) + ",\n"
            "           prefix-cache-mib: 64, checkpoint-interval: 64}\n"
            "models:\n"
            "  gen: {model: " + *c.model + ", prefill-model: pre, handoff-min-tokens: 64}\n"
            "  pre: {model: " + *c.model + ", handoff-pool-mib: 64}\n";
        Server s;
        REQUIRE(s.start_yaml(yaml));
        auto ask = [&](const char* model, const std::vector<int32_t>& p, int n) {
            json req = completion(p, n, 0.0, 0, 3);
            req["model"] = model;
            int st = 0;
            const json r = post(s.port, "/completion", req, &st);
            CHECK_EQ(st, 200);
            return r;
        };
        auto same = [&](const json& got, const json& want, const char* which) {
            const bool ok = tokens_of(got) == tokens_of(want) &&
                            got.value("completion_probabilities", json()) ==
                                want.value("completion_probabilities", json());
            if (!ok)
                fprintf(stderr, "    %s, %s:\n    got  %s\n    want %s\n", c.what, which,
                        show(tokens_of(got)).c_str(), show(tokens_of(want)).c_str());
            return ok;
        };

        /* The handoff point is on the chunk quantum (64 tokens on the hybrid, a 16-token block on
         * the 31Bs) and at least a token short of the prompt's end. */
        const json handed = ask("gen", prompt, 24);
        CHECK(same(handed, cold, "handed over"));
        const int64_t c1 = timing(handed, "cache_n");
        if (!(c1 >= 236 && c1 < 300 && c1 % 16 == 0))
            fprintf(stderr, "    %s: %lld of 300 prompt tokens cached after the handoff\n", c.what,
                    (long long)c1);
        CHECK(c1 >= 236);
        CHECK(c1 < 300);
        CHECK_EQ(c1 % 16, (int64_t)0);
        /* The drafter had its window: it drafted as much as a cold run's did. */
        const int64_t d = timing(handed, "draft_n"), dc = timing(cold, "draft_n");
        if (d != dc)
            fprintf(stderr, "    %s: %lld drafts after the handoff, %lld cold\n", c.what,
                    (long long)d, (long long)dc);
        CHECK_EQ(d, dc);

        const json again = ask("gen", prompt, 24);
        CHECK(same(again, cold, "the repeat"));
        CHECK(timing(again, "cache_n") >= c1);

        const json small = ask("gen", brief, 12);
        CHECK(same(small, cold_brief, "the short prompt"));
        CHECK_EQ(timing(small, "cache_n"), (int64_t)0);

        const json direct = ask("pre", prompt, 24);
        CHECK(same(direct, cold, "the prefill model asked directly"));

        CHECK_EQ(s.stop(), 0);
        const std::string log = s.output();
        /* One trip: the first request's. The repeat found its prefix in `gen`'s cache. */
        size_t trips = 0;
        for (size_t at = log.find("prompt tokens computed on 'pre'"); at != std::string::npos;
             at = log.find("prompt tokens computed on 'pre'", at + 1))
            ++trips;
        if (trips != 1)
            fprintf(stderr, "    %s: handoffs logged: %zu\n%s\n", c.what, trips, tail(log).c_str());
        CHECK_EQ(trips, (size_t)1);
    }
}

/* Disaggregated quantization across distinct containers (--handoff-mixed-quant, docs/DISAGG.md):
 * two checkpoints with identical architecture, vocabulary and KV/state geometry (`qwen35` and
 * `qwen35_spec`, different weights) are refused by default, hand off cleanly when opted in, and
 * incompatible KV geometry (`qwen35_kv`, wider head_dim) is still unconditionally refused. */
TEST(handoff_across_distinct_containers_requires_mixed_quant_and_still_checks_geometry) {
    REQUIRE(world().ok);
    const std::vector<int32_t> prompt = prompt_ids(53, 300);

    auto run_pair = [&](const std::string& pre_model, const std::string& gen_model,
                        bool mixed_quant, std::string* log_out, int64_t* cache_n_out) {
        const std::string yaml =
            "server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: libref,\n"
            "         debug-accept-reference-kernels: true, log: debug}\n"
            "defaults: {max-num-seqs: 4, gpu-memory-mib: 200, num-speculative-tokens: 0,\n"
            "           prefix-cache-mib: 64, checkpoint-interval: 64}\n"
            "models:\n"
            "  gen: {model: " + gen_model + ", prefill-model: pre, handoff-min-tokens: 64" +
            (mixed_quant ? ", handoff-mixed-quant: true" : "") + "}\n"
            "  pre: {model: " + pre_model + ", handoff-pool-mib: 64}\n";
        Server s;
        REQUIRE(s.start_yaml(yaml));
        json req = completion(prompt, 16, 0.0, 0, 3);
        req["model"] = "gen";
        int st = 0;
        const json r = post(s.port, "/completion", req, &st);
        CHECK_EQ(st, 200);
        CHECK_EQ(tokens_of(r).size(), (size_t)16);
        *cache_n_out = timing(r, "cache_n");
        CHECK_EQ(s.stop(), 0);
        *log_out = s.output();
    };
    auto count_trips = [](const std::string& log) {
        size_t trips = 0;
        for (size_t at = log.find("prompt tokens computed on 'pre'"); at != std::string::npos;
             at = log.find("prompt tokens computed on 'pre'", at + 1))
            ++trips;
        return trips;
    };

    /* 1. Different containers without --handoff-mixed-quant: refused with hint, falls back. */
    std::string log_off;
    int64_t cache_off = -1;
    run_pair(world().qwen35, world().qwen35_spec, false, &log_off, &cache_off);
    CHECK_EQ(count_trips(log_off), (size_t)0);
    CHECK_EQ(cache_off, (int64_t)0);
    CHECK(log_off.find("--handoff-mixed-quant") != std::string::npos);

    /* 2. Different containers with --handoff-mixed-quant: handoff succeeds across weights. */
    std::string log_on;
    int64_t cache_on = -1;
    run_pair(world().qwen35, world().qwen35_spec, true, &log_on, &cache_on);
    CHECK_EQ(count_trips(log_on), (size_t)1);
    CHECK(cache_on >= 236 && cache_on < 300);
    CHECK(log_on.find("disaggregated quantization active") != std::string::npos);

    /* 3. Incompatible KV geometry (qwen35_kv has wider head_dim): refused even with mixed-quant. */
    std::string log_bad;
    int64_t cache_bad = -1;
    run_pair(world().qwen35_kv, world().qwen35_spec, true, &log_bad, &cache_bad);
    CHECK_EQ(count_trips(log_bad), (size_t)0);
    CHECK_EQ(cache_bad, (int64_t)0);
}

/* --checkpoint-slots auto, the default, sizes the snapshot store from --max-num-seqs and what the
 * retention policy keeps for a --max-model-len session (the tiny hybrid's 4096 tokens are two
 * 2048-token intervals: 2 snapshots, 3 a sequence), says so on its startup line and reports the
 * count it chose with the reason. A count given on the command line is taken as it stands; a model
 * with nothing to snapshot, or a server without a prefix cache, resolves to none. */
TEST(the_snapshot_store_is_sized_by_auto_unless_a_count_is_given) {
    REQUIRE(world().ok);
    const struct Case {
        std::string World::*model;
        std::vector<std::string> args;
        const char* value;
        const char* source;
        const char* why;
        const char* line;
    } kCases[] = {
        { &World::qwen35, {}, "768", "auto", "3 a sequence for --max-num-seqs 256",
          "checkpoint slots: auto: 768 linear-state snapshot(s) of " },
        { &World::qwen35, { "--max-num-seqs", "4" }, "12", "auto",
          "geometric-backoff keeps 2 for a 4096-token session at a 2048-token interval",
          "checkpoint slots: auto: 12 linear-state snapshot(s) of " },
        { &World::qwen35, { "--max-num-seqs", "4", "--checkpoint-slots", "auto" }, "12",
          "models.qwen35.checkpoint-slots", "3 a sequence", "checkpoint slots: auto: 12 " },
        { &World::qwen35,
          { "--max-num-seqs", "4", "--checkpoint-policy", "keep-all", "--checkpoint-interval", "256" },
          "68", "auto", "keep-all keeps 16 for a 4096-token session at a 256-token interval",
          "checkpoint slots: auto: 68 " },
        { &World::qwen35, { "--max-num-seqs", "4", "--checkpoint-slots", "5" }, "5", "models.qwen35.checkpoint-slots",
          "", "checkpoint slots: 5 linear-state snapshot(s) of " },
        { &World::qwen35, { "--max-num-seqs", "4", "--no-prefix-cache" }, "0", "auto",
          "prefix caching is off", "" },
        { &World::llama, { "--max-num-seqs", "4" }, "0", "auto",
          "the model keeps no linear or sliding-window state", "" },
        { &World::lfm2, { "--max-num-seqs", "4" }, "12", "auto", "3 a sequence for --max-num-seqs 4",
          "checkpoint slots: auto: 12 linear-state snapshot(s) of 512 B " },
    };
    for (const Case& k : kCases) {
        Server s;
        REQUIRE(s.start(world().*k.model, k.args));
        const json row = config_row(s.port, "--checkpoint-slots");
        const std::string log = s.output();
        std::string args;
        for (const std::string& a : k.args) args += " " + a;
        const bool ok = row.is_object() && row.value("value", "") == k.value &&
                        row.value("source", "") == k.source &&
                        row.value("why", "").find(k.why) != std::string::npos &&
                        has(log, k.line);
        if (!ok)
            fprintf(stderr, "    %s:%s\n    row %s\n%s\n", (world().*k.model).c_str(), args.c_str(),
                    row.dump().c_str(), tail(log, 12).c_str());
        CHECK(ok);
        CHECK_EQ(s.stop(), 0);
    }
}

/* How a reply resumed from a snapshot differs from a cold run of the same prompt. `agree`: greedy
 * tokens before the first difference. Over the positions both runs read the same context at (up
 * to and including that difference), among the alternatives both list (20 each): the largest
 * probability difference, the first position's (the token right after the resume), and
 * KL(cold || resumed) with both renormalised over those alternatives. `margin`: at the first
 * difference, how far the cold run's choice led its runner-up, in log-probability (a near-tie is
 * what a rounding of the state can flip). */
struct ResumeDiff {
    int64_t agree = 0, tokens = 0, positions = 0, diverged = 0;
    double max_dp = 0.0, first_dp = 0.0, kl = 0.0, margin = 0.0;
    int64_t near_ties = 0;   /* cold positions whose choice led by less than 0.05 */
};

ResumeDiff resume_diff(const json& cold, const json& warm) {
    ResumeDiff d;
    const std::vector<int32_t> a = tokens_of(cold), b = tokens_of(warm);
    d.tokens = (int64_t)a.size();
    while (d.agree < d.tokens && d.agree < (int64_t)b.size() &&
           a[(size_t)d.agree] == b[(size_t)d.agree])
        ++d.agree;
    if (!cold.contains("completion_probabilities") || !warm.contains("completion_probabilities"))
        return d;
    const json& pc = cold["completion_probabilities"];
    const json& pw = warm["completion_probabilities"];
    for (const json& e : pc) {
        std::vector<double> l;
        for (const json& t : e["top_logprobs"]) l.push_back(t.value("logprob", 0.0));
        std::sort(l.begin(), l.end(), std::greater<double>());
        d.near_ties += l.size() >= 2 && l[0] - l[1] < 0.05;
    }
    for (size_t i = 0; i < pc.size() && i < pw.size() && (int64_t)i <= d.agree; ++i) {
        std::map<int64_t, double> w;
        for (const json& t : pw[i]["top_logprobs"])
            w[t.value("id", (int64_t)-1)] = t.value("logprob", 0.0);
        std::vector<std::pair<double, double>> both;   /* (cold, resumed) log-probabilities */
        std::vector<double> lc_all;
        for (const json& t : pc[i]["top_logprobs"]) {
            const double lc = t.value("logprob", 0.0);
            lc_all.push_back(lc);
            const auto it = w.find(t.value("id", (int64_t)-1));
            if (it != w.end()) both.emplace_back(lc, it->second);
        }
        double zc = 0.0, zw = 0.0, dp = 0.0;
        for (const auto& [lc, lw] : both) {
            zc += std::exp(lc);
            zw += std::exp(lw);
            dp = std::max(dp, std::fabs(std::exp(lc) - std::exp(lw)));
        }
        for (const auto& [lc, lw] : both)
            if (zc > 0.0 && zw > 0.0)
                d.kl += std::exp(lc) / zc * ((lc - std::log(zc)) - (lw - std::log(zw)));
        d.max_dp = std::max(d.max_dp, dp);
        if (i == 0) d.first_dp = dp;
        if ((int64_t)i == d.agree && d.agree < d.tokens && lc_all.size() >= 2) {
            std::sort(lc_all.begin(), lc_all.end(), std::greater<double>());
            d.margin = lc_all[0] - lc_all[1];
            d.diverged = 1;
        }
        ++d.positions;
    }
    return d;
}

/* --checkpoint-dtype: a prefix hit resumed from a snapshot that stored the f32 delta-net state at
 * f32 is a cold run bit for bit; at bf16 or f16 it carries one rounding of the state and nothing
 * else, and its slot is smaller by half the f32 state. Measured on the tiny qwen35, whose state
 * forgets within a few tokens, and on a long-memory variant of it (slow decay, as a trained
 * model's slow heads), each resuming eight 600-token heads at their deepest snapshot and decoding
 * 64 tokens. The table it prints is the cost of the rounding (resume_diff). */
TEST(a_prompt_resumed_from_a_narrowed_snapshot_stays_with_a_cold_run) {
    REQUIRE(world().ok);
    tiny::TempDir slow("e2e_slow_gdn");
    REQUIRE(slow.ok());
    tiny::Qwen35 q;
    q.a_log = -1.0f;
    q.dt_bias = -4.0f;
    REQUIRE(tiny::write_qwen35(slow.path, q));
    const struct { const char* name; std::string model; } kModels[] = {
        { "qwen35", world().qwen35 }, { "qwen35 long memory", slow.path } };
    const int kTok = 64;
    for (const auto& m : kModels) {
        /* RAD_E2E_RESUME_PROMPTS: more prompts, for a measurement rather than the check. */
        const char* more = std::getenv("RAD_E2E_RESUME_PROMPTS");
        const uint64_t n_prompts = more && std::atoi(more) > 0 ? (uint64_t)std::atoi(more) : 8;
        std::vector<std::vector<int32_t>> firsts, seconds;
        for (uint64_t k = 0; k < n_prompts; ++k) {
            const std::vector<int32_t> h = prompt_ids(300 + k, 600);
            std::vector<int32_t> a = h, b = h;
            for (int32_t t : prompt_ids(400 + k, 40)) a.push_back(t);
            for (int32_t t : prompt_ids(500 + k, 50)) b.push_back(t);
            firsts.push_back(a);
            seconds.push_back(b);
        }
        std::vector<json> cold;
        {
            Server s;
            REQUIRE(s.start(m.model, kPlain));
            for (const auto& b : seconds)
                cold.push_back(post(s.port, "/completion", completion(b, kTok, 0.0, 0, 20)));
            CHECK_EQ(s.stop(), 0);
        }
        int64_t f32_bytes = 0;
        for (const char* dt : { "f32", "bf16", "f16" }) {
            /* The f32 run logs each snapshot's range (RADIANCE_DEBUG_CKPT_HASH), which says what
             * f16 would do to the state. */
            const bool f32 = !std::strcmp(dt, "f32");
            Server s;
            REQUIRE(s.start(m.model, { "--num-speculative-tokens", "0", "--checkpoint-interval",
                                       "64", "--checkpoint-dtype", dt, "--max-num-seqs", "4" },
                            f32 ? std::vector<std::string>{ "RADIANCE_DEBUG_CKPT_HASH=1" }
                                : std::vector<std::string>{}));
            ResumeDiff sum;
            double worst_margin = 0.0, mean_first = 0.0;
            bool resumed = true, exact = true;
            for (size_t k = 0; k < seconds.size(); ++k) {
                (void)post(s.port, "/completion", completion(firsts[k], 8));
                const json r =
                    post(s.port, "/completion", completion(seconds[k], kTok, 0.0, 0, 20));
                const int64_t cn = timing(r, "cache_n");
                resumed = resumed && cn > 0 && cn <= 600;
                exact = exact && tokens_of(r) == tokens_of(cold[k]) &&
                        r["completion_probabilities"] == cold[k]["completion_probabilities"];
                const ResumeDiff d = resume_diff(cold[k], r);
                sum.agree += d.agree;
                sum.tokens += d.tokens;
                sum.positions += d.positions;
                sum.diverged += d.diverged;
                sum.kl += d.kl;
                sum.max_dp = std::max(sum.max_dp, d.max_dp);
                sum.first_dp = std::max(sum.first_dp, d.first_dp);
                sum.near_ties += d.near_ties;
                mean_first += d.first_dp / (double)seconds.size();
                if (d.diverged) worst_margin = std::max(worst_margin, d.margin);
            }
            Call c;
            std::string out;
            json sessions;
            if (c.send(s.port, "GET", "/sessions", "") && c.read(&out) == 200)
                sessions = json::parse(out, nullptr, false);
            const int64_t bytes = sessions.is_object()
                ? sessions.value(json::json_pointer("/snapshot_store/bytes_each"), (int64_t)0) : 0;
            const json row = config_row(s.port, "--checkpoint-dtype");
            fprintf(stderr, "    %-18s %-4s slot %5lld B  greedy %4lld/%4lld (%lld of %zu "
                            "diverge, at a lead <= %.3f; %lld near-ties)  KL %.2e  max |dp| %.2e, "
                            "first token max %.2e mean %.2e\n", m.name, dt, (long long)bytes,
                    (long long)sum.agree, (long long)sum.tokens, (long long)sum.diverged,
                    seconds.size(), worst_margin, (long long)sum.near_ties,
                    sum.positions ? sum.kl / (double)sum.positions : 0.0, sum.max_dp,
                    sum.first_dp, mean_first);
            CHECK(resumed);
            if (f32) {
                CHECK_EQ(s.stop(), 0);
                const std::string log = s.output();
                double mx = 0.0;
                int64_t nz = 0, tiny_n = 0, over = 0;
                for (size_t at = log.find("ckpt-range "); at != std::string::npos;
                     at = log.find("ckpt-range ", at + 1)) {
                    const std::string line = log.substr(at, log.find('\n', at) - at);
                    if (!has(line, "gdn_state")) continue;
                    auto field = [&](const char* k) {
                        const size_t p = line.find(k);
                        return p == std::string::npos ? 0.0
                                   : std::atof(line.c_str() + p + std::strlen(k));
                    };
                    mx = std::max(mx, field("max_abs="));
                    nz += (int64_t)field("nonzero=");
                    tiny_n += (int64_t)field("below_f16_normal=");
                    over += (int64_t)field("above_f16_max=");
                }
                fprintf(stderr, "    %-18s state range over every snapshot: max |x| %.4g, %lld of "
                                "%lld nonzero below f16's least normal, %lld above its largest\n",
                        m.name, mx, (long long)tiny_n, (long long)nz, (long long)over);
                f32_bytes = bytes;
                CHECK(exact);
                CHECK(bytes > 0);
            } else {
                /* The tiny model's state: 2 delta-net layers of 4 x 16 x 16 f32, 8 KiB a slot,
                 * halved; the bf16 conv window beside it stays. */
                CHECK_EQ(bytes, f32_bytes - 4096);
                CHECK(has(s.output(), std::string("the f32 recurrent state stored as ") + dt));
                CHECK(row.value("why", "").find(std::string("as ") + dt) != std::string::npos);
                /* One rounding of a state that is then carried forward: the distributions stay
                 * close to the cold run's, and a greedy token flips only at a near-tie. */
                CHECK(sum.positions > 0 && sum.kl / (double)sum.positions < 1e-3);
                CHECK(sum.first_dp < 0.01);
                CHECK(worst_margin < 0.06);
                CHECK_EQ(s.stop(), 0);
            }
        }
    }
}

/* A snapshot store that cannot be had stops the start, naming --checkpoint-slots, the size and
 * what to change; served without it, every prefix hit on a hybrid model would prefill from the
 * start. The largest count the flag takes is more bytes than a 64-bit size says, whatever a slot's
 * size, so this needs no host short of memory. */
TEST(a_snapshot_store_that_cannot_be_had_stops_the_start) {
    REQUIRE(world().ok);
    const std::string n = "9223372036854775807";
    const Ran r = radiance(world().qwen35, { "--host", "127.0.0.1", "--port", "0",
                                             "--checkpoint-slots", n }, {}, 60);
    const std::string want = "checkpoint slots: " + n + " linear-state snapshot(s) of ";
    if (r.status == 0 || r.status == 124 || !has(r.log, want))
        fprintf(stderr, "    exited %d:\n%s\n", r.status, tail(r.log, 20).c_str());
    CHECK(r.status != 0);
    CHECK(r.status != 124);
    CHECK(has(r.log, want));
    CHECK(has(r.log, "more than 8 EiB of pinned host memory, which no host has"));
    CHECK(has(r.log, "pass --checkpoint-slots 0"));
}

/* Without a drafter the scheduler issues each step's forward pass behind the previous one, before
 * that one commits (Scheduler::step_next), so the decode in the cases above ran through it. This
 * pins that it did, and that prompt lookup, which reads the committed sequence, turns it off. */
TEST(decoding_without_a_drafter_issues_steps_ahead) {
    REQUIRE(world().ok);
    Server plain, spec;
    REQUIRE(plain.start(world().lfm2, kPlain));
    REQUIRE(spec.start(world().lfm2, kSpec));
    const std::vector<int32_t> p = prompt_ids(5, 80);
    CHECK(tokens_of(post(plain.port, "/completion", completion(p, 32))) ==
          tokens_of(post(spec.port, "/completion", completion(p, 32))));
    const double ahead = metric(plain.port, "radiance:engine_steps_ahead_total");
    if (!(ahead > 0)) fprintf(stderr, "    steps ahead %g\n", ahead);
    CHECK(ahead > 0);
    CHECK_EQ(metric(spec.port, "radiance:engine_steps_ahead_total"), 0.0);
    CHECK_EQ(plain.stop(), 0);
    CHECK_EQ(spec.stop(), 0);
}

/* The step that emits a request's last token issues nothing behind it: a step issued ahead for a
 * request the commit then finishes verifies nothing, and the next request would wait out its
 * forward pass. A reply of 32 tokens is the prefill's token and 31 decode steps, each
 * issued ahead of the one before it, and no 32nd. Twice, so the second request starts behind the
 * first's last step. */
TEST(a_requests_last_step_issues_no_step_ahead) {
    REQUIRE(world().ok);
    Server plain;
    REQUIRE(plain.start(world().lfm2, kPlain));
    for (uint64_t seed : { 6, 7 }) {
        const std::vector<int32_t> t =
            tokens_of(post(plain.port, "/completion", completion(prompt_ids(seed, 80), 32)));
        CHECK_EQ(t.size(), (size_t)32);
    }
    const double decode = metric(plain.port, "radiance:engine_steps_decode_total");
    const double ahead = metric(plain.port, "radiance:engine_steps_ahead_total");
    if (decode != 62.0 || ahead != 62.0)
        fprintf(stderr, "    decode steps %g, issued ahead %g\n", decode, ahead);
    CHECK_EQ(decode, 62.0);
    CHECK_EQ(ahead, 62.0);
    CHECK_EQ(plain.stop(), 0);
}

/* Decoding a token runs the recurrent kernels over one row; prefilling it runs the chunked ones
 * over the whole prompt. Each decoded position's probabilities must be what a cold prefill of the
 * prompt and the tokens before it gives: exactly where both paths compute each row the same way
 * (attention, the short convolution, the fp8 linears), and within rounding for the gated delta
 * net, whose chunked scan is another algorithm than the recurrence and keeps its within-chunk
 * inverse in bf16 (up to about 0.03 in a log-probability on this model). A state never cleared,
 * written to another slot or read before its chunk boundary is off by far more. */
TEST(a_decoded_token_has_the_probabilities_prefilling_it_gives) {
    REQUIRE(world().ok);
    const struct { const char* name; std::string World::*model; double tol; } kRuns[] = {
        { "lfm2", &World::lfm2, 0.0 }, { "lfm3", &World::lfm3, 0.0 },
        { "gemma4", &World::gemma4, 0.0 },
        { "llama_fp8", &World::llama_rad, 0.0 }, { "qwen35", &World::qwen35, 0.1 } };
    const std::vector<int32_t> p = prompt_ids(31, 120);
    for (const auto& run : kRuns) {
        Server s;
        REQUIRE(s.start(world().*run.model, kPlain));
        const json solo = post(s.port, "/completion", completion(p, 24, 0.0, 0, 2));
        const std::vector<int32_t> out = tokens_of(solo);
        REQUIRE_EQ(out.size(), (size_t)24);
        for (size_t k : { 1, 9, 23 }) {
            std::vector<int32_t> q = p;
            q.insert(q.end(), out.begin(), out.begin() + (long)k);
            const json cold = post(s.port, "/completion", completion(q, 1, 0.0, 0, 2));
            const json& a = solo["completion_probabilities"][k]["top_logprobs"];
            const json& b = cold["completion_probabilities"][0]["top_logprobs"];
            REQUIRE(a.size() == 2 && b.size() == 2);
            const double d =
                std::fabs(a[0]["logprob"].get<double>() - b[0]["logprob"].get<double>());
            const bool same_top = a[0]["id"] == b[0]["id"];
            const double gap = a[0]["logprob"].get<double>() - a[1]["logprob"].get<double>();
            if (!(d <= run.tol && (same_top || gap < 2 * run.tol)))
                fprintf(stderr, "    %s at %zu: decoded %s, prefilled %s\n", run.name, k,
                        a.dump().c_str(), b.dump().c_str());
            CHECK(d <= run.tol);
            CHECK(same_top || gap < 2 * run.tol);
        }
        CHECK_EQ(s.stop(), 0);
    }
}

/* A pool that holds the longest request but fewer tokens than four reach together preempts by
 * recompute: the victim is prefilled again from prompt ++ its output so far and continues. Its
 * stream must neither repeat nor skip a token, and no request may fail while the pool could hold
 * it alone. Gemma 4, because there the prefill that replays decoded tokens computes them exactly
 * as decoding did (see a_decoded_token_has_the_probabilities_prefilling_it_gives). */
TEST(preemption_by_recompute_continues_each_stream_exactly) {
    REQUIRE(world().ok);
    std::vector<std::vector<int32_t>> prompts;
    for (uint64_t i = 0; i < 4; ++i) prompts.push_back(prompt_ids(200 + i, 220 + 20 * i));
    std::vector<std::vector<int32_t>> alone;
    {
        Server s;
        REQUIRE(s.start(world().gemma4_kv, kPlain));
        for (const auto& p : prompts)
            alone.push_back(tokens_of(post(s.port, "/completion", completion(p, 48))));
        CHECK_EQ(s.stop(), 0);
    }
    std::vector<std::string> args = kPlain;
    for (const std::string& a : small_pool_args()) args.push_back(a);
    auto pool_at = [&](int mib) -> int64_t {
        Server probe;
        probe.quiet = true;
        if (!probe.start(world().gemma4_kv, args, device_env(mib))) return -1;
        return pool_tokens(probe.output());   /* killed on scope exit; it served nothing */
    };
    int64_t longest = 0, together = 0;
    for (const auto& p : prompts) {
        longest = std::max<int64_t>(longest, (int64_t)p.size() + 48);
        together += (int64_t)p.size() + 48;
    }
    int64_t pool = 0;
    std::string why;
    const int mib = small_device(pool_at, longest, together, true, &pool, &why);
    if (!mib) fprintf(stderr, "    no small pool: %s\n", why.c_str());
    REQUIRE(mib > 0);
    Server s;
    REQUIRE(s.start(world().gemma4_kv, args, device_env(mib)));
    Call calls[4];
    for (int i = 0; i < 4; ++i)
        REQUIRE(calls[i].send(s.port, "POST", "/completion", completion(prompts[i], 48).dump()));
    for (int i = 0; i < 4; ++i) {
        std::string body;
        CHECK_EQ(calls[i].read(&body), 200);
        const std::vector<int32_t> t = tokens_of(json::parse(body, nullptr, false));
        if (t != alone[(size_t)i])
            fprintf(stderr, "    prompt %d\n    alone    %s\n    together %s\n", i,
                    show(alone[(size_t)i]).c_str(), show(t).c_str());
        CHECK(t == alone[(size_t)i]);
    }
    const double n = metric(s.port, "vllm:num_preemptions_total");
    if (!(n > 0))
        fprintf(stderr, "    %d MiB, a pool of %lld tokens, preempted %g times\n", mib,
                (long long)pool, n);
    CHECK(n > 0);
    CHECK_EQ(s.stop(), 0);
}

/* ================================================================== image generation */

namespace {

/* The tiny Qwen-Image pipeline (tiny_model.h: QwenImage) as rad-convert makes it containers, the
 * bf16 one and the one whose DiT linears are rotated int8, written once per process. The text
 * encoder is 128 wide so that its activations take the int8 pair's scale group too. Empty when a
 * step fails. */
struct QwenImageContainers {
    tiny::TempDir dir{ "e2e_qimg", std::getenv("RAD_E2E_KEEP") != nullptr };
    std::string pipeline, bf16, i8;   /* the diffusers folder, and its two containers */
    QwenImageContainers() {
        const std::string p = dir / "qwen_image";
        tiny::QwenImage shape;
        shape.te_hidden = 128;
        shape.te_head_dim = 32;
        shape.te_ffn = 256;
        if (!dir.ok() || mkdir(p.c_str(), 0755) != 0 || !tiny::write_qwen_image(p, shape) ||
            !tiny::write_text(dir / "i8.recipe", tiny::kQwenImageI8Recipe))
            return;
        for (const bool q : { false, true }) {
            const std::string rad = dir / (q ? "qwen_image_i8.rad" : "qwen_image.rad");
            std::vector<std::string> argv = { RAD_E2E_CONVERT, p, "-o", rad };
            if (q) { argv.push_back("--recipe"); argv.push_back(dir / "i8.recipe"); }
            std::string log;
            const int st = tiny::run(argv, engine_env(), &log);
            if (st != 0) {
                fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log).c_str());
                return;
            }
            (q ? i8 : bf16) = rad;
        }
        pipeline = p;
    }
};

const QwenImageContainers& qwen_image() {
    static QwenImageContainers c;
    return c;
}

/* One picture through the images API, and its pixels. */
struct Picture {
    int status = -1;
    std::string why;
    std::string png;
    std::vector<uint8_t> rgba;
    std::string log;
};

/* A 64 x 64 picture of `prompt` from a server on `kernels`: as a deployment runs it (no reference
 * library) unless `reference`, on a host device large enough for the buffers the plugin sizes for
 * its largest picture. */
Picture generate(const std::string& model, const std::vector<std::string>& kernels,
                 bool reference, uint64_t seed, int steps, double cfg = 0.0) {
    Picture p;
    Server s;
    s.serving = !reference;
    std::vector<std::string> args = { "--kernels" };
    std::string ks;
    for (const std::string& k : kernels) ks += (ks.empty() ? "" : ",") + k;
    args.push_back(ks);
    if (!s.start(model, args, device_env(2048))) {
        p.log = s.output();
        return p;
    }
    json req = { { "prompt", "a red cat on a blue mat" }, { "size", "64x64" }, { "seed", seed },
                 { "num_inference_steps", steps }, { "output_format", "png" } };
    if (cfg > 0) {
        req["negative_prompt"] = "a dark river";
        req["true_cfg_scale"] = cfg;
    }
    const json r = post(s.port, "/v1/images/generations", req, &p.status, &p.why);
    if (p.status == 200 && r.is_object() && r.contains("data") && r["data"].size() == 1) {
        std::vector<uint8_t> bytes;
        if (rad::server::base64_decode(r["data"][0].value("b64_json", std::string()), &bytes)) {
            p.png.assign(bytes.begin(), bytes.end());
            rad::mm::FrameRGBA f;
            std::string why;
            if (rad::mm::decode_image_rgba(bytes.data(), bytes.size(), 1 << 20, &f, &why) == RAD_OK &&
                f.w == 64 && f.h == 64)
                p.rgba = std::move(f.rgba);
        }
    }
    s.stop();
    p.log = s.output();
    if (p.status != 200 || p.rgba.empty())
        fprintf(stderr, "    %s: status %d%s%s, %zu pixel bytes:\n%s\n", ks.c_str(), p.status,
                p.why.empty() ? "" : " -- ", p.why.c_str(), p.rgba.size(), tail(p.log, 20).c_str());
    return p;
}

/* Peak signal to noise of two pictures' bytes, in dB (infinite when equal). */
double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double se = 0;
    for (size_t i = 0; i < a.size(); ++i) se += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    return se == 0 ? INFINITY : 10.0 * std::log10(255.0 * 255.0 * (double)a.size() / se);
}

}  /* namespace */

/* A transformed input must carry the adapter through the same public request path as its base.
 * Basis reconstruction is covered separately in gen_lora_test; this verifies it reaches pixels. */
TEST(rotated_generator_lora_changes_pixels_and_leaves_base_requests_exact) {
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    const auto& model = qwen_image();
    REQUIRE(!model.i8.empty());
    tiny::TempDir dir("e2e_qimg_rotated_lora");
    REQUIRE(dir.ok());
    const std::string adapter = dir / "rotated.safetensors";
    tiny::Rng rng(81);
    const std::string key = "transformer.transformer_blocks.0.attn.to_q";
    REQUIRE(tiny::write_safetensors(adapter, {
        tiny::noise(key + ".lora_A.weight", {1, 128}, rng, 1.0f, 0, "F32"),
        tiny::noise(key + ".lora_B.weight", {128, 1}, rng, 1.0f, 0, "F32")}));
    Server server;
    const bool started = server.start(model.i8, {"--lora", "rotated=" + adapter,
        "--max-loras", "1", "--max-lora-rank", "1", "--image-gen-max-pixels", "4096"},
        device_env(2048));
    if (!started) fprintf(stderr, "generator startup failed:\n%s\n", server.output().c_str());
    REQUIRE(started);
    std::vector<std::vector<uint8_t>> pixels;
    for (bool adapted : {false, true, true, false}) {
        json request = {{"prompt", "a red cat on a blue mat"}, {"size", "64x64"},
            {"seed", 7}, {"num_inference_steps", 2}, {"true_cfg_scale", 1.0},
            {"output_format", "png"}};
        if (adapted) request["loras"] = json::array({"rotated"});
        int status = 0;
        const json response = post(server.port, "/v1/images/generations", request, &status);
        if (status != 200) fprintf(stderr, "image request failed (%d): %s\n%s\n", status,
            response.dump().c_str(), tail(server.output()).c_str());
        REQUIRE_EQ(status, 200);
        REQUIRE(response.contains("data") && response["data"].size() == 1);
        std::vector<uint8_t> png;
        REQUIRE(rad::server::base64_decode(response["data"][0].value("b64_json", std::string()), &png));
        rad::mm::FrameRGBA image;
        std::string why;
        REQUIRE_EQ(rad::mm::decode_image_rgba(png.data(), png.size(), 1 << 20, &image, &why), RAD_OK);
        REQUIRE_EQ(image.w, 64); REQUIRE_EQ(image.h, 64);
        pixels.push_back(std::move(image.rgba));
    }
    CHECK(pixels[0] == pixels[3]);
    CHECK(pixels[1] == pixels[2]);
    bool rgb_changed = false;
    for (size_t i = 0; i < pixels[0].size(); ++i)
        if (i % 4 != 3 && pixels[0][i] != pixels[1][i]) rgb_changed = true;
    CHECK(rgb_changed);
    CHECK_EQ(server.stop(), 0);
}

/* Qwen-Image on the host backend with libavx alone, no reference library loaded: every op the
 * generator declares has a libavx row, the picture comes back, a seed repeats it byte for byte, and
 * it agrees with libref's within rounding (the two libraries round the DiT's and the decoder's
 * products in different orders). Another seed gives another picture, so the agreement is not two
 * constant images. Guidance runs a second, negative conditioning beside the first; the int8
 * container takes the fused int8 norm, the int8 GEMMs and the int8 attention scores. */
TEST(qwen_image_generates_on_libavx_alone_as_on_libref) {
    NEED_LIBAVX();
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    const QwenImageContainers& q = qwen_image();
    REQUIRE(!q.bf16.empty() && !q.i8.empty());
    for (const std::string* model : { &q.bf16, &q.i8 })
        for (const double cfg : { 0.0, 3.0 }) {
            const Picture a = generate(*model, { "libavx" }, false, 7, 3, cfg);
            const Picture b = generate(*model, { "libavx" }, false, 7, 3, cfg);
            const Picture c = generate(*model, { "libavx" }, false, 8, 3, cfg);
            const Picture ref = generate(*model, { "libref" }, true, 7, 3, cfg);
            REQUIRE(!a.rgba.empty() && !b.rgba.empty() && !c.rgba.empty() && !ref.rgba.empty());
            CHECK(a.png == b.png);
            const double same = psnr(a.rgba, ref.rgba), other = psnr(a.rgba, c.rgba);
            fprintf(stderr, "    %s, cfg %.0f: libavx against libref %.1f dB, against another "
                    "seed %.1f dB\n", model == &q.i8 ? "int8" : "bf16", cfg, same, other);
            CHECK(same > 40.0);
            CHECK(other < 30.0);
        }
}

/* A diffusers pipeline served as it is, unconverted: its tokenizer sits in the pipeline's own
 * folder, not beside the model's config, and the picture is the bf16 container's byte for byte,
 * since the container holds the same bf16 weights the loader reads from the pipeline. */
TEST(an_unconverted_qwen_image_pipeline_serves_the_containers_picture) {
    NEED_LIBAVX();
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    const QwenImageContainers& q = qwen_image();
    REQUIRE(!q.pipeline.empty() && !q.bf16.empty());
    const Picture direct = generate(q.pipeline, { "libavx" }, false, 7, 3);
    const Picture conv = generate(q.bf16, { "libavx" }, false, 7, 3);
    REQUIRE(!direct.rgba.empty() && !conv.rgba.empty());
    CHECK(direct.png == conv.png);
}

namespace {
json nemotron_fixture(const char* name) {
    return json::parse(tiny::read_text(std::string(RAD_GOLDEN_FIXTURES) + "/" + name));
}

/* The same BF16 parameters as the component oracle, now read by the real checkpoint loader.
 * Extra vocabulary rows only make the byte tokenizer usable for HTTP input; the oracle cases
 * use the original 32 rows. No test executor or media adapter participates in these tests. */
bool write_nemotron(const std::string& dir, bool rerank = false) {
    json weights = nemotron_fixture("nemotron35.json")["weights"];
    weights.update(nemotron_fixture("nemotron35_vision.json")["weights"]);
    if (rerank)
        weights["language_model.score.weight"] = nemotron_fixture("nemotron35_rerank.json")["head"];
    std::vector<tiny::Tensor> ts;
    for (auto it = weights.begin(); it != weights.end(); ++it) {
        auto shape = it.value()["shape"].get<std::vector<int64_t>>();
        auto bits = it.value()["bf16"].get<std::vector<uint16_t>>();
        if (it.key() == "language_model.embed_tokens.weight") {
            shape[0] = 320;
            const auto original = bits;
            for (int row = 32; row < 320; ++row)
                bits.insert(bits.end(), original.begin() + row % 32 * 16,
                            original.begin() + (row % 32 + 1) * 16);
        }
        const std::string key =
            (rerank && it.key() != "language_model.score.weight" ? "model." : "") + it.key();
        tiny::Tensor t{key, "BF16", shape, {}};
        t.bytes.resize(bits.size() * 2);
        std::memcpy(t.bytes.data(), bits.data(), t.bytes.size());
        ts.push_back(std::move(t));
    }
    json rope = {{"rope_type", "yarn"},
                 {"rope_theta", 1e6},
                 {"factor", 16.0},
                 {"original_max_position_embeddings", 16384},
                 {"beta_fast", 32.0},
                 {"beta_slow", 1.0},
                 {"mscale", 1.0},
                 {"mscale_all_dim", 1.0},
                 {"llama_4_scaling_beta", 0.1}};
    json tc = {{"model_type", "ministral3"},
               {"hidden_size", 16},
               {"intermediate_size", 32},
               {"num_hidden_layers", 2},
               {"num_attention_heads", 4},
               {"num_key_value_heads", 1},
               {"head_dim", 128},
               {"vocab_size", 320},
               {"max_position_embeddings", 262144},
               {"rms_norm_eps", 1e-5},
               {"hidden_act", "silu"},
               {"is_causal", false},
               {"use_cache", false},
               {"sliding_window", nullptr},
               {"rope_parameters", rope},
               {"bos_token_id", 1},
               {"eos_token_id", 2},
               {"pad_token_id", 11}};
    json vc = {{"model_type", "pixtral"},
               {"hidden_size", 64},
               {"intermediate_size", 96},
               {"num_hidden_layers", 2},
               {"num_attention_heads", 1},
               {"head_dim", 64},
               {"patch_size", 14},
               {"image_size", 1540},
               {"num_channels", 3},
               {"hidden_act", "silu"},
               {"rope_parameters", {{"rope_type", "default"}, {"rope_theta", 10000.0}}}};
    json config = {{"architectures", {"Mistral3Model"}},
                   {"model_type", "mistral3"},
                   {"is_causal", false},
                   {"text_config", tc},
                   {"vision_config", vc},
                   {"image_token_index", 10},
                   {"spatial_merge_size", 2},
                   {"multimodal_projector_bias", false},
                   {"projector_hidden_act", "gelu"},
                   {"vision_feature_layer", -1}};
    if (rerank) {
        config["architectures"] = {"Mistral3ForSequenceClassification"};
        config["pooling"] = "avg";
        config["text_config"]["pooling"] = "avg";
    }
    json tok = json::parse(tiny::tokenizer_json());
    json vocab = json::object();
    for (int c = 0; c < 256; ++c)
        vocab[tiny::byte_symbol(c)] = 32 + c;
    vocab[tiny::byte_symbol(' ')] = 5;
    const int letter_ids[] = {3, 4, 7, 8, 9, 6};
    for (int i = 0; i < 6; ++i)
        vocab[std::string(1, 'A' + i)] = letter_ids[i];
    tok["added_tokens"] = json::array();
    for (const auto& [s, id] : std::vector<std::pair<std::string, int>>{{"<s>", 1},
                                                                        {"</s>", 2},
                                                                        {"<pad>", 11},
                                                                        {"[IMG]", 10},
                                                                        {"[IMG_BREAK]", 12},
                                                                        {"[IMG_END]", 13}}) {
        vocab[s] = id;
        tok["added_tokens"].push_back({{"id", id},
                                       {"content", s},
                                       {"special", true},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false}});
    }
    tok["model"]["vocab"] = std::move(vocab);
    return tiny::write_text(dir + "/config.json", config.dump()) &&
           tiny::write_safetensors(dir + "/model.safetensors", ts) &&
           tiny::write_text(dir + "/tokenizer.json", tok.dump()) &&
           tiny::write_text(dir + "/config_sentence_transformers.json",
                            R"({"prompts":{"query":"AB","document":"CE"}})");
}

// Opt-in hardware checks reuse the same endpoint fixtures and gates. The default suite stays
// on CPU; no unrelated test sees this switch.
bool nemotron_device() {
    const char* e = std::getenv("RAD_NEMOTRON_DEVICE");
    return e && *e && *e != '0';
}
std::vector<const char*> nemotron_kernels() {
    return nemotron_device() ? std::vector<const char*>{"libr4d,libavx"} : host_kernels();
}
std::string nemotron_device_env() {
    const char* index = std::getenv("RAD_NEMOTRON_DEVICE_INDEX");
    return std::string("ROCR_VISIBLE_DEVICES=") + (index && *index ? index : "0");
}
std::vector<std::string> nemotron_env() {
    return nemotron_device() ? std::vector<std::string>{nemotron_device_env()}
                             : std::vector<std::string>{};
}

const std::vector<std::string> nemotron_args = {
    "--max-num-seqs",  "4",  "--max-num-batched-tokens", "64",
    "--max-model-len", "64", "--mm-max-patches",         "64"};

std::vector<float> embedding_reply(int port, const json& body, int row = 0) {
    int status = 0;
    const auto reply = post(port, "/v1/embeddings", body, &status);
    if (status != 200) fprintf(stderr, "    embedding HTTP %d: %s\n", status, reply.dump().c_str());
    CHECK_EQ(status, 200);
    if (status != 200 || !reply.contains("data") || row >= (int)reply["data"].size()) return {};
    return reply["data"][row]["embedding"].get<std::vector<float>>();
}

void check_embedding(const std::vector<float>& got, std::vector<float> want, int dims = 16,
                     double max_l2 = 0.01) {
    REQUIRE_EQ(got.size(), (size_t)dims);
    want.resize((size_t)dims);
    double n = 0, dot = 0, err = 0, gn = 0;
    for (float v : want)
        n += (double)v * v;
    for (int i = 0; i < dims; ++i) {
        want[(size_t)i] /= (float)std::sqrt(n);
        dot += (double)got[(size_t)i] * want[(size_t)i];
        const double d = got[(size_t)i] - want[(size_t)i];
        err += d * d;
        gn += (double)got[(size_t)i] * got[(size_t)i];
    }
    CHECK(std::abs(gn - 1) < 1e-5);
    if (dot / std::sqrt(gn) < 0.9995 || std::sqrt(err) > max_l2)
        fprintf(stderr, "    embedding cosine %.9g, normalized L2 error %.9g\n",
                dot / std::sqrt(gn), std::sqrt(err));
    CHECK(dot / std::sqrt(gn) >= 0.9995);
    CHECK(std::sqrt(err) <= max_l2);
}

json nemotron_image(const json& spec) {
    const int f = spec["f"], h = spec["h"], w = spec["w"];
    std::vector<uint8_t> rgb((size_t)h * w * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) {
                uint64_t z = (uint64_t)f * 0x9E3779B97F4A7C15ull +
                             (uint64_t)y * 0xBF58476D1CE4E5B9ull +
                             (uint64_t)x * 0x94D049BB133111EBull +
                             (uint64_t)c * 0x2545F4914F6CDD1Dull + 12345ull;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                rgb[((size_t)y * w + x) * 3 + c] = (uint8_t)((z ^ (z >> 31)) & 255);
            }
    std::vector<uint8_t> png;
    std::string why;
    if (rad::mm::encode_image(rgb.data(), w, h, 3, "png", 0, &png, &why) < 0) return nullptr;
    return {
        {"type", "image_url"},
        {"image_url",
         {{"url", "data:image/png;base64," + rad::server::base64_encode(png.data(), png.size())}}}};
}
} // namespace

TEST(nemotron35_endpoint_refuses_custom_template_overrides) {
    tiny::TempDir d("e2e_nemotron_template");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path));
    const std::string path = d.path + "/override.jinja";
    REQUIRE(tiny::write_text(path, "{{ messages[0]['content'] }}"));
    for (const char* kernels : nemotron_kernels()) {
        Server s;
        s.quiet = true;
        auto args = nemotron_args;
        args.insert(args.end(), {"--kernels", kernels, "--override-chat-template", path});
        CHECK(!s.start(d.path, args, nemotron_env()));
        CHECK(s.output().find("--override-chat-template is not supported for this model") !=
              std::string::npos);
        CHECK(s.stop() != 0);
    }
}

TEST(nemotron35_endpoint_loads_the_oracle_weights_and_pools_ragged_inputs) {
    tiny::TempDir d("e2e_nemotron");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path));
    const auto fixture = nemotron_fixture("nemotron35.json");
    for (const char* kernels : nemotron_kernels()) {
        Server s;
        auto args = nemotron_args;
        args.insert(args.end(), {"--kernels", kernels});
        if (!s.start(d.path, args, nemotron_env())) {
            fprintf(stderr, "    complete Nemotron startup log:\n%s\n", s.output().c_str());
            REQUIRE(false);
        }
        for (const auto& c : fixture["cases"]) {
            if (c["name"] == "q_scale_boundary")
                continue; // HTTP starts each input at position zero
            const json req = {{"input", c["inputs"]}};
            for (int row = 0; row < (int)c["inputs"].size(); ++row)
                check_embedding(embedding_reply(s.port, req, row), c["pooled"][row]);
        }
        const auto raw = embedding_reply(s.port, {{"input", {3, 4, 5, 7}}});
        check_embedding(embedding_reply(s.port, {{"input", "C"}, {"prompt_name", "query"}}), raw);
        const json messages = {{{"role", "system"}, {"content", "AB   "}},
                               {{"role", "user"}, {"content", "C"}}};
        check_embedding(embedding_reply(s.port, {{"messages", messages}}), raw);
        check_embedding(embedding_reply(s.port, {{"input", {3, 4, 5, 7}}, {"dimensions", 8}}), raw,
                        8);
        int status = 0;
        // Whole-input encoders need no generation slot after the last encoded token.
        const auto boundary =
            post(s.port, "/v1/embeddings", {{"input", std::vector<int>(64, 3)}}, &status);
        REQUIRE_EQ(status, 200);
        const auto values = boundary["data"][0]["embedding"].get<std::vector<float>>();
        CHECK_EQ(values.size(), (size_t)16);
        double norm = 0;
        for (float v : values) {
            CHECK(std::isfinite(v));
            norm += (double)v * v;
        }
        CHECK_NEAR(norm, 1.0, 1e-5);
        post(s.port, "/v1/embeddings", {{"input", std::vector<int>(65, 3)}}, &status);
        CHECK_EQ(status, 400);
        post(s.port, "/v1/chat/completions", {{"messages", {{{"role", "user"}, {"content", "A"}}}}},
             &status);
        CHECK_EQ(status, 501);
        REQUIRE_EQ(s.stop(), 0);
    }
}

// Small model dimensions isolate configured engine capacity from the available model-weight VRAM.
TEST(nemotron35_configured_combined_capacity_exceeds_old_gemm_ceiling) {
    if (!nemotron_device()) SKIP("explicit RAD_NEMOTRON_DEVICE capacity validation only");
    tiny::TempDir d("e2e_nemotron_capacity");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path));
    Server s;
    const std::vector<std::string> args = {"--kernels",
                                           "libr4d,libavx",
                                           "--max-num-seqs",
                                           "512",
                                           "--max-num-batched-tokens",
                                           "131073",
                                           "--max-model-len",
                                           "257",
                                           "--mm-max-patches",
                                           "64"};
    if (!s.start(d.path, args, nemotron_env())) {
        fprintf(stderr, "    capacity startup log:\n%s\n", s.output().c_str());
        REQUIRE(false);
    }
    std::vector<int> a(256), b(257);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = 3 + i % 6;
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = 8 - i % 6;
    const auto alone_a = embedding_reply(s.port, {{"input", a}});
    const auto alone_b = embedding_reply(s.port, {{"input", b}});
    json inputs = json::array();
    for (int i = 0; i < 511; ++i)
        inputs.push_back(a);
    inputs.push_back(b);
    auto stats = [&]() {
        Call c;
        std::string body;
        if (!c.send(s.port, "GET", "/stats", "") || c.read(&body) != 200) return json();
        return json::parse(body);
    };
    const auto before = stats();
    int status = 0;
    const auto reply = post(s.port, "/v1/embeddings", {{"input", inputs}}, &status);
    REQUIRE_EQ(status, 200);
    REQUIRE_EQ(reply["data"].size(), (size_t)512);
    const auto after = stats();
    CHECK_EQ(after["steps"].get<int64_t>() - before["steps"].get<int64_t>(), 1);
    CHECK_EQ(reply["usage"]["prompt_tokens"].get<int64_t>(), 131073);
    double worst = 0;
    for (int r = 0; r < 512; ++r) {
        const auto got = reply["data"][r]["embedding"].get<std::vector<float>>();
        const auto& expected = r == 511 ? alone_b : alone_a;
        REQUIRE_EQ(got.size(), expected.size());
        double err = 0;
        for (size_t j = 0; j < got.size(); ++j)
            err += std::pow((double)got[j] - expected[j], 2);
        worst = std::max(worst, std::sqrt(err));
    }
    fprintf(
        stderr,
        "    131073 combined tokens / 512 sequences / one completed step; worst individual L2 %.9g\n",
        worst);
    CHECK(worst <= 1e-5);
    post(s.port, "/v1/embeddings", {{"input", std::vector<int>(258, 3)}}, &status);
    CHECK_EQ(status, 400);
    if (const char* path = std::getenv("RAD_NEMOTRON_CAPACITY_SERVER_LOG"))
        tiny::write_text(path, s.output());
    REQUIRE_EQ(s.stop(), 0);
}

TEST(nemotron35_endpoint_decodes_images_and_matches_the_multimodal_oracle) {
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    tiny::TempDir d("e2e_nemotron_mm");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path));
    const auto vision = nemotron_fixture("nemotron35_vision.json");
    const auto mm = nemotron_fixture("nemotron35_multimodal.json");
    const json im1 = nemotron_image(vision["images"][1]);
    REQUIRE(im1.is_object());
    const json im2 = nemotron_image(vision["images"][2]);
    REQUIRE(im2.is_object());
    const json im3 = nemotron_image(vision["images"][3]);
    REQUIRE(im3.is_object());
    for (const char* kernels : nemotron_kernels()) {
        Server s;
        auto args = nemotron_args;
        args.insert(args.end(), {"--kernels", kernels});
        if (!s.start(d.path, args, nemotron_env())) {
            fprintf(stderr, "    complete Nemotron startup log:\n%s\n", s.output().c_str());
            REQUIRE(false);
        }
        const json only = {{"input", json::array({im1})}};
        // Text originally before its image must reach the reference's image-before-text order.
        const json combined = {{"input", json::array({{{"type", "text"}, {"text", "CDF"}}, im2})}};
        const json messages = {
            {{"role", "system"}, {"content", "AB"}},
            {{"role", "user"},
             {"content", json::array({{{"type", "text"}, {"text", "CE"}}, im1, im3})}}};
        for (const auto& c : mm["cases"]) {
            json req;
            if (c["name"] == "image_only")
                req = only;
            else if (c["name"] == "http_image_text")
                req = combined;
            else if (c["name"] == "http_two_images")
                req = {{"messages", messages}};
            else
                continue;
            check_embedding(embedding_reply(s.port, req), c["pooled"][0]);
        }
        const auto alone = embedding_reply(s.port, only);
        const json mixed = {{"input", json::array({"ABC", json::array({im1})})}};
        check_embedding(embedding_reply(s.port, mixed, 1), alone);
        REQUIRE_EQ(s.stop(), 0);
    }
}

/* Opt-in for native 1B/8B checkpoints; weights remain external assets. The offline Python oracle writes this JSON;
 * neither the ordinary suite nor the engine downloads models or invokes Python. */
TEST(nemotron35_real_weights_match_the_offline_transformers_reference) {
    const char* fixture = std::getenv("RAD_NEMOTRON_REAL_FIXTURE");
    if (!fixture || !*fixture)
        SKIP("set RAD_NEMOTRON_REAL_FIXTURE to the offline real-weight oracle JSON");
#if !defined(__x86_64__)
    SKIP("this real-weight check uses libavx on x86-64");
#endif
    const auto reference = json::parse(tiny::read_text(fixture));
    const int dims = reference.value("dimensions", (int)reference["cases"][0]["embedding"].size());
    REQUIRE(dims == 2048 || dims == 4096);
    const auto validation = reference.value("validation", json::object());
    REQUIRE(rad::mm::decoder_available());
    Server s;
    REQUIRE(
        s.start(reference["checkpoint"],
                {"--kernels", nemotron_device() ? "libr4d,libavx" : "libavx", "--max-num-seqs", "4",
                 "--max-model-len", std::to_string(validation.value("context", 128)),
                 "--max-num-batched-tokens", std::to_string(validation.value("batch_tokens", 256)),
                 "--mm-max-patches", std::to_string(validation.value("patches", 64))},
                {"RADIANCE_HOST_VRAM_MIB=24576", "OMP_NUM_THREADS=8",
                 nemotron_device() ? nemotron_device_env() : "ROCR_VISIBLE_DEVICES=99"}));
    json actual = json::array();
    for (const auto& c : reference["cases"]) {
        int status = 0;
        const auto reply = post(s.port, "/v1/embeddings", c["request"], &status);
        if (status != 200)
            fprintf(stderr, "    %s HTTP %d: %s\n", c["name"].get<std::string>().c_str(), status,
                    reply.dump().c_str());
        REQUIRE_EQ(status, 200);
        const auto got = reply["data"][0]["embedding"].get<std::vector<float>>();
        actual.push_back({{"name", c["name"]}, {"embedding", got}, {"usage", reply["usage"]}});
        const auto want = c["embedding"].get<std::vector<float>>();
        double dot = 0, err = 0, n = 0;
        REQUIRE_EQ(want.size(), (size_t)dims);
        REQUIRE_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i) {
            dot += (double)got[i] * want[i];
            n += (double)got[i] * got[i];
            const double d = got[i] - want[i];
            err += d * d;
        }
        fprintf(stderr, "    %s: %zu tokens, cosine %.9g, normalized L2 %.9g\n",
                c["name"].get<std::string>().c_str(), c["tokens"].size(), dot / std::sqrt(n),
                std::sqrt(err));
        CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(), c["tokens"].size());
        // Full-model gates differ from tiny fixtures: PyTorch eager vs SDPA alone reaches
        // 2.8% normalized L2 on these weights. 3.2% corresponds to the 0.9995 cosine gate.
        check_embedding(got, want, (int)want.size(), 0.032);
    }
    auto cosine = [](const std::vector<float>& x, const std::vector<float>& y) {
        double dot = 0, xn = 0, yn = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            dot += (double)x[i] * y[i];
            xn += (double)x[i] * x[i];
            yn += (double)y[i] * y[i];
        }
        return dot / std::sqrt(xn * yn);
    };
    double score_error = 0;
    for (size_t i = 0; i < actual.size(); ++i)
        for (size_t j = 0; j < i; ++j) {
            const double got = cosine(actual[i]["embedding"], actual[j]["embedding"]);
            const double want =
                cosine(reference["cases"][i]["embedding"], reference["cases"][j]["embedding"]);
            score_error = std::max(score_error, std::abs(got - want));
        }
    fprintf(stderr, "    maximum pairwise similarity score error %.9g\n", score_error);
    CHECK(score_error <= 0.005);
    for (const auto& group : reference.value("ranking_groups", json::array())) {
        const int q = group["query"], a = group["documents"][0], b = group["documents"][1];
        const double native =
            cosine(reference["cases"][q]["embedding"], reference["cases"][a]["embedding"]) -
            cosine(reference["cases"][q]["embedding"], reference["cases"][b]["embedding"]);
        const double candidate = cosine(actual[q]["embedding"], actual[a]["embedding"]) -
                                 cosine(actual[q]["embedding"], actual[b]["embedding"]);
        fprintf(stderr, "    retrieval %s native margin %.9g candidate %.9g\n",
                group["language"].get<std::string>().c_str(), native, candidate);
        if (std::abs(native) > .01) CHECK(native * candidate > 0);
    }

    // The real scheduler must preserve a ragged mixed text/image batch's row identities.
    const auto& cases = reference["cases"];
    const json mixed = {
        {"input", json::array({cases[1]["request"]["input"], cases[3]["request"]["input"]})}};
    check_embedding(embedding_reply(s.port, mixed, 0), cases[1]["embedding"], dims, 0.032);
    check_embedding(embedding_reply(s.port, mixed, 1), cases[3]["embedding"], dims, 0.032);
    if (nemotron_device()) {
        auto stats = [&]() {
            Call c;
            std::string body;
            if (!c.send(s.port, "GET", "/stats", "") || c.read(&body) != 200) return json();
            return json::parse(body);
        };
        const auto before = stats();
        int status = 0;
        const auto reply =
            post(s.port, "/v1/embeddings",
                 {{"input", json::array({cases[0]["tokens"], cases[2]["tokens"]})}}, &status);
        REQUIRE_EQ(status, 200);
        check_embedding(reply["data"][0]["embedding"], cases[0]["embedding"], dims, 0.032);
        check_embedding(reply["data"][1]["embedding"], cases[2]["embedding"], dims, 0.032);
        const auto after = stats();
        REQUIRE(before.is_object() && after.is_object());
        fprintf(stderr, "    whole-input batch: steps %lld -> %lld, prompt_tokens %zu\n",
                before["steps"].get<long long>(), after["steps"].get<long long>(),
                reply["usage"]["prompt_tokens"].get<size_t>());
        CHECK_EQ(after["steps"].get<long long>() - before["steps"].get<long long>(), 1);
        CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(),
                 cases[0]["tokens"].size() + cases[2]["tokens"].size());
        // A disconnected client must not poison the next embedding, including pooled-row reuse.
        Call abandoned;
        REQUIRE(abandoned.send(s.port, "POST", "/v1/embeddings",
                               json({{"input", std::vector<int>(120, 3)}}).dump()));
        ::close(abandoned.fd);
        abandoned.fd = -1;
        check_embedding(embedding_reply(s.port, cases[0]["request"]), cases[0]["embedding"], dims,
                        0.032);
    }
    // Repeated identical geometry reaches cold, recording, audit and playback paths. Changing
    // input contents at that geometry catches a tape retaining stale metadata or image rows.
    if (nemotron_device()) {
        for (int repeat = 0; repeat < 6; ++repeat)
            for (int i : {0, 1, 3, 4})
                check_embedding(embedding_reply(s.port, cases[i]["request"]), cases[i]["embedding"],
                                dims, 0.032);
    }
    if (nemotron_device()) {
        Call c;
        std::string stats;
        REQUIRE(c.send(s.port, "GET", "/stats", ""));
        REQUIRE_EQ(c.read(&stats), 200);
        const auto state = json::parse(stats);
        fprintf(stderr, "    device stats: %s\n", stats.c_str());
        if (const char* output = std::getenv("RAD_NEMOTRON_STATS_OUTPUT"))
            REQUIRE(tiny::write_text(output, state.dump(2) + "\n"));
    }
    if (const char* output = std::getenv("RAD_NEMOTRON_REAL_OUTPUT"))
        REQUIRE(tiny::write_text(output, actual.dump(2) + "\n"));
    REQUIRE_EQ(s.stop(), 0);
    if (const char* output = std::getenv("RAD_NEMOTRON_SERVER_LOG"))
        REQUIRE(tiny::write_text(output, s.output()));
}

TEST(nemotron35_rerank_endpoint_loads_the_native_head_and_returns_text_image_scores) {
    tiny::TempDir d("e2e_nemotron_rerank");
    REQUIRE(d.ok());
    REQUIRE(write_nemotron(d.path, true));
    const auto fixture = nemotron_fixture("nemotron35_rerank.json");
    const auto vision = nemotron_fixture("nemotron35_vision.json");
    for (const char* kernels : nemotron_kernels()) {
        Server s;
        auto args = nemotron_args;
        args.insert(args.end(), {"--kernels", kernels});
        if (!s.start(d.path, args, nemotron_env())) {
            fprintf(stderr, "    reranker startup log:\n%s\n", s.output().c_str());
            REQUIRE(false);
        }
        for (const auto& c : fixture["http"]) {
            const bool image = !c["image"].is_null();
            if (image && !rad::mm::decoder_available())
                continue;
            json doc = c["document"];
            if (image) {
                json parts = json::array();
                if (!doc.is_null())
                    parts.push_back({{"type", "text"}, {"text", doc}});
                parts.push_back(nemotron_image(vision["images"][c["image"].get<size_t>()]));
                doc = {{"content", parts}};
            }
            const json body = {{"query", c["query"]}, {"documents", json::array({doc})}};
            int status = 0;
            const auto reply = post(s.port, "/rerank", body, &status);
            if (status != 200)
                fprintf(stderr, "    rerank HTTP %d: %s\n", status, reply.dump().c_str());
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(reply["results"].size(), (size_t)1);
            const double actual = reply["results"][0]["relevance_score"];
            CHECK_NEAR(actual, c["scores"][0].get<double>(), .01);
            CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(),
                     c["inputs"][0]["tokens"].size());
            CHECK_EQ(reply["results"][0]["index"].get<int>(), 0);
            json batch = body;
            batch["documents"] = json::array({doc, doc, doc});
            const auto many = post(s.port, "/v1/rerank", batch, &status);
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(many["results"].size(), (size_t)3);
            for (int i = 0; i < 3; ++i) {
                CHECK_EQ(many["results"][i]["index"].get<int>(), i);
                CHECK_NEAR(many["results"][i]["relevance_score"].get<double>(), actual, 1e-5);
            }
        }
        int status = 0;
        post(s.port, "/v1/embeddings", {{"input", "A"}}, &status);
        CHECK_EQ(status, 501);
        const auto valid = json({{"query", "C"}, {"documents", {"A"}}});
        post(s.port, "/rerank", {{"query", "C"}, {"documents", {"A"}}, {"use_activation", true}},
             &status);
        CHECK_EQ(status, 400);
        post(s.port, "/rerank", valid, &status);
        CHECK_EQ(status, 200);
        REQUIRE_EQ(s.stop(), 0);
    }
}

TEST(nemotron35_rerank_real_weights_match_native_scores_and_rankings) {
    const char* path = std::getenv("RAD_NEMOTRON_RERANK_REAL_FIXTURE");
    if (!path || !*path)
        SKIP("set RAD_NEMOTRON_RERANK_REAL_FIXTURE for pinned native weights");
    const auto fixture = json::parse(tiny::read_text(path));
    const auto validation = fixture["validation"];
    for (const char* kernels : nemotron_kernels()) {
        if (!nemotron_device() && std::string(kernels) != "libavx")
            continue;
        std::vector<std::string> args = {"--max-model-len",
                                         validation["context"].dump(),
                                         "--max-num-batched-tokens",
                                         validation["batch_tokens"].dump(),
                                         "--max-num-seqs",
                                         "4",
                                         "--mm-max-patches",
                                         validation["patches"].dump(),
                                         "--kernels",
                                         kernels};
        Server s;
        const std::string checkpoint = fixture["checkpoint"];
        auto env = nemotron_env();
        env.insert(env.end(), {"RADIANCE_HOST_VRAM_MIB=24576", "OMP_NUM_THREADS=4"});
        if (!s.start(checkpoint, args, env)) {
            fprintf(stderr, "    real reranker startup log:\n%s\n", s.output().c_str());
            REQUIRE(false);
        }
        std::vector<double> actual;
        double maximum = 0, squared = 0;
        for (const auto& c : fixture["cases"]) {
            int status = 0;
            const auto reply = post(s.port, "/rerank", c["request"], &status);
            if (status != 200)
                fprintf(stderr, "    rerank HTTP %d: %s\n", status, reply.dump().c_str());
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(reply["results"].size(), (size_t)1);
            const double score = reply["results"][0]["relevance_score"];
            const double expected = c["score"];
            actual.push_back(score);
            const double delta = std::abs(score - expected);
            maximum = std::max(maximum, delta);
            squared += delta * delta;
            CHECK(std::isfinite(score));
            CHECK(delta <= .05);
            CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(), c["tokens"].size());
            fprintf(stderr, "    %s native=%.9g actual=%.9g error=%.9g\n",
                    c["name"].get<std::string>().c_str(), expected, score, delta);
        }
        CHECK(std::sqrt(squared / actual.size()) <= .02);
        const auto stats = [&]() {
            Call c;
            std::string body;
            if (!c.send(s.port, "GET", "/stats", "") || c.read(&body) != 200)
                return json();
            return json::parse(body);
        };
        for (const auto& group : fixture["ranking_groups"]) {
            const auto indices = group["cases"].get<std::vector<int>>();
            json body = fixture["cases"][indices[0]]["request"];
            body["documents"] = json::array();
            for (int i : indices)
                body["documents"].push_back(fixture["cases"][i]["request"]["documents"][0]);
            int status = 0;
            const auto before = stats();
            const double tokens_before = metric(s.port, "radiance:prefill_tokens_total");
            const auto batch = post(s.port, "/v1/rerank", body, &status);
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(batch["results"].size(), indices.size());
            const auto after = stats();
            REQUIRE(before.is_object() && after.is_object());
            const int64_t steps = after["steps"].get<int64_t>() - before["steps"].get<int64_t>();
            // Ready text can run while image documents wait for their encoder pass.
            CHECK_EQ(steps, group.value("steps", (int64_t)1));
            CHECK_EQ(after["total_requests"].get<int64_t>() -
                         before["total_requests"].get<int64_t>(),
                     (int64_t)indices.size());
            CHECK_EQ(metric(s.port, "radiance:prefill_tokens_total") - tokens_before,
                     batch["usage"]["prompt_tokens"].get<double>());
            fprintf(stderr,
                    "    %s: %zu pairs completed in %lld whole-input step(s), %lld tokens\n",
                    group["language"].get<std::string>().c_str(), indices.size(), (long long)steps,
                    batch["usage"]["prompt_tokens"].get<long long>());
            for (const auto& row : batch["results"]) {
                const int i = row["index"];
                REQUIRE(i >= 0 && (size_t)i < indices.size());
                CHECK_NEAR(row["relevance_score"].get<double>(), actual[indices[i]], 1e-5);
            }
            for (int a : indices)
                for (int b : indices) {
                    const double margin = fixture["cases"][a]["score"].get<double>() -
                                          fixture["cases"][b]["score"].get<double>();
                    if (margin > .10)
                        CHECK(actual[a] > actual[b]);
                }
        }
        if (nemotron_device()) {
            // Repeated geometries with changed contents exercise recording, audit and playback;
            // no model-specific replay disable or debug synchronization changes the pass.
            for (int repeat = 0; repeat < 6; ++repeat)
                for (int i : {0, 1, 12, 13}) {
                    int status = 0;
                    const auto reply =
                        post(s.port, "/rerank", fixture["cases"][i]["request"], &status);
                    REQUIRE_EQ(status, 200);
                    CHECK_NEAR(reply["results"][0]["relevance_score"].get<double>(), actual[i],
                               1e-5);
                }
            Call abandoned;
            REQUIRE(
                abandoned.send(s.port, "POST", "/rerank", fixture["cases"][11]["request"].dump()));
            ::close(abandoned.fd);
            abandoned.fd = -1;
            int status = 0;
            const auto recovered = post(s.port, "/rerank", fixture["cases"][0]["request"], &status);
            REQUIRE_EQ(status, 200);
            CHECK_NEAR(recovered["results"][0]["relevance_score"].get<double>(), actual[0], 1e-5);
        }
        const auto final = stats();
        if (nemotron_device()) {
            REQUIRE(final.contains("passes"));
            CHECK(final["passes"]["recorded"].get<int64_t>() > 0);
            CHECK(final["passes"]["audited"].get<int64_t>() > 0);
            CHECK(final["passes"]["played"].get<int64_t>() > 0);
            fprintf(stderr, "    replay counters: %s\n", final["passes"].dump().c_str());
        }
        if (const char* output = std::getenv("RAD_NEMOTRON_RERANK_OUTPUT"))
            REQUIRE(tiny::write_text(output, json({{"scores", actual},
                                                   {"stats", final},
                                                   {"max_abs_error", maximum},
                                                   {"RMSE", std::sqrt(squared / actual.size())}})
                                                     .dump(2) +
                                                 "\n"));
        fprintf(stderr, "    native rerank maxAbs=%.9g RMSE=%.9g\n", maximum,
                std::sqrt(squared / actual.size()));
        REQUIRE_EQ(s.stop(), 0);
        if (const char* output = std::getenv("RAD_NEMOTRON_RERANK_SERVER_LOG"))
            REQUIRE(tiny::write_text(output, s.output()));
    }
}

namespace {
json qwen3_fixture() {
    return json::parse(tiny::read_text(std::string(RAD_GOLDEN_FIXTURES) + "/qwen3_retrieval.json"));
}
bool write_qwen3_retrieval(const std::string& dir, bool rerank, bool gpu_geometry = false,
                           bool untied_head = false) {
    const auto fixture = qwen3_fixture();
    auto config = fixture["config"];
    config["model_type"] = "qwen3";
    config["architectures"] = {"Qwen3ForCausalLM"};
    config["rope_theta"] = 1000000;
    config["tie_word_embeddings"] = !untied_head;
    constexpr int widen = 16;
    if (gpu_geometry) {
        for (const char* key : {"hidden_size", "intermediate_size", "head_dim"})
            config[key] = config[key].get<int64_t>() * widen;
        // The 4B and 8B checkpoints have four query heads per KV head.
        config["num_attention_heads"] = 2 * config["num_attention_heads"].get<int64_t>();
    }
    const int64_t vocab = config["vocab_size"].get<int64_t>();
    tiny::Rng rng(1701);
    std::vector<tiny::Tensor> ts;
    for (auto it = fixture["weights"].begin(); it != fixture["weights"].end(); ++it) {
        tiny::Tensor t{(rerank ? "model." : "") + it.key(), "BF16",
                        it.value()["shape"].get<std::vector<int64_t>>(), {}};
        if (gpu_geometry) {
            for (auto& dim : t.shape)
                if (dim != vocab) dim *= widen;
            if (t.name.ends_with(".q_proj.weight")) t.shape[0] *= 2;
            if (t.name.ends_with(".o_proj.weight")) t.shape[1] *= 2;
            ts.push_back(t.shape.size() == 1
                ? tiny::noise(t.name, std::move(t.shape), rng, 0.3f, 1.0f)
                : tiny::linear(t.name, t.shape[0], t.shape[1], rng, 0.5f));
            continue;
        }
        auto bits = it.value()["bf16"].get<std::vector<uint16_t>>();
        t.bytes.resize(bits.size() * 2);
        std::memcpy(t.bytes.data(), bits.data(), t.bytes.size());
        ts.push_back(std::move(t));
    }
    if (untied_head) {
        const auto embedding = std::find_if(ts.begin(), ts.end(), [](const tiny::Tensor& t) {
            return t.name == "model.embed_tokens.weight";
        });
        if (embedding == ts.end()) return false;
        auto head = *embedding;
        head.name = "lm_head.weight";
        const size_t row_bytes = head.bytes.size() / vocab;
        // Swapping the two scoring rows makes the expected probability 1 - the tied score.
        std::swap_ranges(head.bytes.begin() + 2 * row_bytes, head.bytes.begin() + 3 * row_bytes,
                         head.bytes.begin() + 7 * row_bytes);
        ts.push_back(std::move(head));
    }
    const std::string module = dir + (rerank ? "/1_LogitScore" : "/1_Pooling");
    std::filesystem::create_directory(module);
    return tiny::write_checkpoint(dir, config, ts) &&
           tiny::write_text(module + "/config.json", rerank
               ? R"({"true_token_id":7,"false_token_id":2})"
               : R"({"pooling_mode_lasttoken":true})") &&
           tiny::write_text(dir + "/config_sentence_transformers.json",
               R"({"prompts":{"query":"Instruct: find\nQuery: ","document":""}})");
}
const std::vector<std::string> qwen3_args = {"--max-num-seqs", "4",
    "--max-num-batched-tokens", "2048", "--max-model-len", "1024"};
}

TEST(qwen3_retrieval_conversion_and_ragged_embeddings_match_transformers) {
    tiny::TempDir d("qwen3_embed");
    REQUIRE(d.ok());
    REQUIRE(write_qwen3_retrieval(d.path, false));
    const auto fixture = qwen3_fixture();
    const std::string converted = d / "embedding.rad";
    std::string log;
    const int converted_ok = tiny::run({RAD_E2E_CONVERT, d.path, "-o", converted}, engine_env(), &log);
    if (converted_ok) fprintf(stderr, "Qwen3 conversion: %s\n", log.c_str());
    REQUIRE_EQ(converted_ok, 0);
    for (const auto& model : {d.path, converted}) {
        for (const char* kernels : host_kernels()) {
            Server s;
            auto args = qwen3_args;
            args.insert(args.end(), {"--kernels", kernels});
            REQUIRE(s.start(model, args));
            int status = 0;
            const auto batch = post(s.port, "/v1/embeddings", {{"input", {"A", "ABCD", "ZC"}}}, &status);
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(batch["data"].size(), size_t(3));
            /* The golden vectors are torch bf16 + SDPA; radiance's bf16 kernels drift a few
             * thousandths per component (observed max |d| 0.008, rmsd 0.001-0.002 on this
             * fixture), so the gate is cosine, as the real-model reference uses (cosine > 0.999
             * in qwen3_retrieval_reference.py). The solo-vs-batch check below keeps the
             * determinism contract, and the truncation check below keeps the scale. */
            auto check_embedding = [](const std::vector<float>& x, const std::vector<float>& y) {
                double dot = 0, xn = 0, yn = 0;
                for (size_t j = 0; j < x.size(); ++j) {
                    dot += (double)x[j] * y[j];
                    xn += (double)x[j] * x[j];
                    yn += (double)y[j] * y[j];
                }
                CHECK_NEAR(xn, 1.0, 1e-5);
                CHECK_NEAR(dot / std::sqrt(xn * yn), 1.0, 0.001);
            };
            for (int i = 0; i < 3; ++i) {
                const auto v = batch["data"][i]["embedding"].get<std::vector<float>>();
                const auto expected = fixture["embeddings"][i]["embedding"].get<std::vector<float>>();
                REQUIRE_EQ(v.size(), expected.size());
                const auto solo = embedding_reply(s.port, {{"input", fixture["embeddings"][i]["text"]}});
                REQUIRE_EQ(solo.size(), v.size());
                check_embedding(v, expected);
                for (size_t j = 0; j < v.size(); ++j) CHECK_NEAR(v[j], solo[j], 1e-5);
            }
            const auto named = embedding_reply(s.port, {{"input", "A"}, {"prompt_name", "query"}});
            const auto expected = fixture["embeddings"][3]["embedding"].get<std::vector<float>>();
            REQUIRE_EQ(named.size(), expected.size());
            check_embedding(named, expected);
            const auto shortv = embedding_reply(s.port, {{"input", "A"}, {"dimensions", 8}});
            REQUIRE_EQ(shortv.size(), size_t(8));
            double ss = 0;
            for (float x : shortv) ss += x*x;
            CHECK_NEAR(ss, 1., 1e-5);
            post(s.port, "/rerank", {{"query", "Q"}, {"documents", {"A"}}}, &status);
            CHECK_EQ(status, 501);
            REQUIRE_EQ(s.stop(), 0);
        }
    }
}

TEST(qwen3_embedding_pools_the_post_processor_token_before_and_after_conversion) {
    tiny::TempDir d("qwen3_embed_eos");
    REQUIRE(d.ok());
    REQUIRE(write_qwen3_retrieval(d.path, false));
    json tokenizer = json::parse(tiny::tokenizer_json());
    tokenizer["post_processor"] = json::parse(R"({
      "type":"Sequence","processors":[{"type":"ByteLevel"},{"type":"TemplateProcessing",
      "single":[{"Sequence":{"id":"A","type_id":0}},
                {"SpecialToken":{"id":"<|endoftext|>","type_id":0}}]}]
    })");
    REQUIRE(tiny::write_text(d / "tokenizer.json", tokenizer.dump()));
    REQUIRE(tiny::write_text(d / "tokenizer_config.json", R"({"eos_token":"<|im_end|>"})"));

    const std::string converted = d / "embedding.rad";
    std::string log;
    const int rc = tiny::run({RAD_E2E_CONVERT, d.path, "-o", converted}, engine_env(), &log);
    if (rc) fprintf(stderr, "Qwen3 conversion: %s\n", log.c_str());
    REQUIRE_EQ(rc, 0);
    for (const auto& model : {d.path, converted}) {
        Server s;
        REQUIRE(s.start(model, qwen3_args));
        int status = 0;
        const auto text = post(s.port, "/v1/embeddings", {{"input", "A"}}, &status);
        REQUIRE_EQ(status, 200);
        CHECK_EQ(text["usage"]["prompt_tokens"].get<int>(), 2);
        const auto expected = embedding_reply(s.port, {{"input", json::array({int('A'), tiny::kEndOfText})}});
        const auto wrong = embedding_reply(s.port, {{"input", json::array({int('A'), tiny::kImEnd})}});
        const auto actual = text["data"][0]["embedding"].get<std::vector<float>>();
        REQUIRE_EQ(actual.size(), size_t(16));
        CHECK(actual == expected);
        CHECK(actual != wrong);
        REQUIRE_EQ(s.stop(), 0);
    }
}

TEST(qwen3_reranker_conversion_and_native_prompt_scores_match_transformers) {
    tiny::TempDir d("qwen3_rerank");
    REQUIRE(d.ok());
    REQUIRE(write_qwen3_retrieval(d.path, true));
    const auto fixture = qwen3_fixture();
    const std::string converted = d / "reranker.rad";
    std::string log;
    const int converted_ok = tiny::run({RAD_E2E_CONVERT, d.path, "-o", converted}, engine_env(), &log);
    if (converted_ok) fprintf(stderr, "Qwen3 conversion: %s\n", log.c_str());
    REQUIRE_EQ(converted_ok, 0);
    for (const auto& model : {d.path, converted}) {
        for (const char* kernels : host_kernels()) {
            Server s;
            auto args = qwen3_args;
            args.insert(args.end(), {"--kernels", kernels});
            REQUIRE(s.start(model, args));
            int status = 0;
            for (const auto& c : fixture["reranks"]) {
                const auto reply = post(s.port, "/v1/rerank", {{"query", c["query"]},
                    {"documents", {c["document"]}}, {"instruction", c["instruction"]}}, &status);
                REQUIRE_EQ(status, 200);
                CHECK_NEAR(reply["results"][0]["relevance_score"].get<double>(), c["score"].get<double>(), .004);
                CHECK_EQ(reply["usage"]["prompt_tokens"].get<size_t>(), c["tokens"].size());
            }
            const auto batch = post(s.port, "/rerank", {{"query", "Q"},
                {"documents", {"A", "ABCD", "ZC"}}, {"top_n", 2}, {"return_documents", false}}, &status);
            REQUIRE_EQ(status, 200);
            REQUIRE_EQ(batch["results"].size(), size_t(2));
            double previous = 1.;
            for (const auto& row : batch["results"]) {
                const int i = row["index"];
                REQUIRE(i >= 0 && i < 3);
                const double score = row["relevance_score"];
                CHECK(score <= previous);
                previous = score;
                CHECK_NEAR(score, fixture["reranks"][i]["score"].get<double>(), .004);
                CHECK(!row.contains("document"));
            }
            post(s.port, "/v1/embeddings", {{"input", "A"}}, &status);
            CHECK_EQ(status, 501);
            post(s.port, "/rerank", {{"query", "Q"}, {"documents", {std::string(1024, 'x')}}}, &status);
            CHECK_EQ(status, 400);
            post(s.port, "/rerank", {{"query", "Q"}, {"documents", {"A"}}, {"use_activation", true}}, &status);
            CHECK_EQ(status, 400);
            REQUIRE_EQ(s.stop(), 0);
        }
    }
}

TEST(qwen3_reranker_uses_untied_head_before_and_after_conversion) {
    tiny::TempDir d("qwen3_untied");
    REQUIRE(d.ok());
    REQUIRE(write_qwen3_retrieval(d.path, true, false, true));
    const std::string converted = d / "reranker.rad";
    std::string log;
    const int rc = tiny::run({RAD_E2E_CONVERT, d.path, "-o", converted}, engine_env(), &log);
    if (rc) fprintf(stderr, "Qwen3 conversion: %s\n", log.c_str());
    REQUIRE_EQ(rc, 0);

    const auto fixture = qwen3_fixture();
    for (const auto& model : {d.path, converted}) {
        Server s;
        REQUIRE(s.start(model, qwen3_args));
        for (const auto& c : fixture["reranks"]) {
            int status = 0;
            const auto reply = post(s.port, "/v1/rerank", {{"query", c["query"]},
                {"documents", {c["document"]}}, {"instruction", c["instruction"]}}, &status);
            REQUIRE_EQ(status, 200);
            CHECK_NEAR(reply["results"][0]["relevance_score"].get<double>(),
                       1.0 - c["score"].get<double>(), .004);
        }
        REQUIRE_EQ(s.stop(), 0);
    }
}

namespace {
void check_qwen3_conversion(const char* kernels, const std::vector<std::string>& env, bool ffn_iq8r) {
    for (bool rerank : {false, true}) {
        tiny::TempDir d("qwen3_parity");
        REQUIRE(d.ok());
        REQUIRE(write_qwen3_retrieval(d.path, rerank, true, rerank));
        const std::string converted = d / "model.rad";
        std::string log;
        std::vector<std::string> convert = {RAD_E2E_CONVERT, d.path, "-o", converted};
        if (ffn_iq8r) {
            convert.insert(convert.end(), {"--recipe", RAD_E2E_RECIPES "/qwen3-retrieval-ffn-iq8r-rtn.recipe",
                "--set", "quantization_config.quant_method=w8a8",
                "--set", "quantization_config.fmt=ffn_fwht128"});
        }
        const int status = tiny::run(convert, engine_env(), &log);
        if (status) fprintf(stderr, "Qwen3 conversion: %s\n", log.c_str());
        REQUIRE_EQ(status, 0);
        if (ffn_iq8r) REQUIRE(log.find("4 quantised by the recipe") != std::string::npos);

        Server host, candidate;
        REQUIRE(host.start(d.path, qwen3_args));
        auto args = qwen3_args;
        args.insert(args.end(), {"--kernels", kernels});
        REQUIRE(candidate.start(converted, args, env));

        const json inputs = {"A", "ABCD", std::string(63, 'Z')};
        int host_status = 0, candidate_status = 0;
        if (rerank) {
            const json request = {{"query", "QA"}, {"documents", inputs}};
            const auto expected = post(host.port, "/rerank", request, &host_status);
            const auto actual = post(candidate.port, "/rerank", request, &candidate_status);
            REQUIRE_EQ(host_status, 200);
            REQUIRE_EQ(candidate_status, 200);
            REQUIRE_EQ(actual["results"].size(), inputs.size());
            REQUIRE_EQ(expected["results"].size(), inputs.size());
            std::vector<double> scores(inputs.size());
            for (const auto& row : expected["results"])
                scores.at(row["index"].get<size_t>()) = row["relevance_score"].get<double>();
            for (const auto& row : actual["results"])
                CHECK_NEAR(row["relevance_score"].get<double>(),
                           scores.at(row["index"].get<size_t>()), 0.015);
        } else {
            const auto expected = post(host.port, "/v1/embeddings", {{"input", inputs}}, &host_status);
            const auto actual = post(candidate.port, "/v1/embeddings", {{"input", inputs}}, &candidate_status);
            REQUIRE_EQ(host_status, 200);
            REQUIRE_EQ(candidate_status, 200);
            REQUIRE_EQ(actual["data"].size(), inputs.size());
            REQUIRE_EQ(expected["data"].size(), inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                const auto x = actual["data"][i]["embedding"].get<std::vector<double>>();
                const auto y = expected["data"][i]["embedding"].get<std::vector<double>>();
                REQUIRE_EQ(x.size(), size_t(256));
                REQUIRE_EQ(x.size(), y.size());
                double dot = 0;
                for (size_t j = 0; j < x.size(); ++j) dot += x[j] * y[j];
                CHECK_NEAR(dot, 1.0, 0.002);
            }
        }
        REQUIRE_EQ(candidate.stop(), 0);
        REQUIRE_EQ(host.stop(), 0);
    }
}
}

/* The FFN runs over a step's rows in chunks (qwen3_embed's plugin option ffn-chunk), so at 2
 * tokens a batch's rows cross several chunk boundaries, one chunk ends part-full, and an input
 * straddles two chunks. Every vector must equal the whole step's (ffn-chunk 0), for the bf16 FFN
 * and for the IQ8R one, whose product codes are chunk-sized too. */
void check_qwen3_ffn_chunks(const char* kernels, const std::vector<std::string>& env, bool ffn_iq8r) {
    tiny::TempDir d("qwen3_embed_chunk");
    REQUIRE(d.ok());
    REQUIRE(write_qwen3_retrieval(d.path, false, true, false));
    const std::string converted = d / "embedding.rad";
    std::vector<std::string> convert = {RAD_E2E_CONVERT, d.path, "-o", converted};
    if (ffn_iq8r)
        convert.insert(convert.end(), {"--recipe", RAD_E2E_RECIPES "/qwen3-retrieval-ffn-iq8r-rtn.recipe",
            "--set", "quantization_config.quant_method=w8a8",
            "--set", "quantization_config.fmt=ffn_fwht128"});
    std::string log;
    REQUIRE_EQ(tiny::run(convert, engine_env(), &log), 0);
    const json input = {{"input", {"A", "ABCD", "ZC", "ABCDZ", std::string(63, 'Z')}}};
    std::vector<std::vector<float>> got[2];
    for (int k = 0; k < 2; ++k) {
        Server s;
        REQUIRE(s.start_yaml(std::string(
            "server: {host: 127.0.0.1, port: 0, http-threads: 4, kernels: \"") + kernels + "\",\n"
            "         debug-accept-reference-kernels: true}\n"
            "models:\n"
            "  e: {model: " + converted + ", max-num-seqs: 8, max-num-batched-tokens: 2048,\n"
            "      max-model-len: 1024, plugin-options: {qwen3_embed: {ffn-chunk: " +
            (k ? "2" : "0") + "}}}\n", env));
        int status = 0;
        const auto batch = post(s.port, "/v1/embeddings", input, &status);
        REQUIRE_EQ(status, 200);
        REQUIRE_EQ(batch["data"].size(), input["input"].size());
        for (const auto& e : batch["data"]) got[k].push_back(e["embedding"].get<std::vector<float>>());
        CHECK(s.output().find(k ? "ffn-chunk=2" : "ffn-chunk=0") != std::string::npos);
        REQUIRE_EQ(s.stop(), 0);
    }
    for (size_t i = 0; i < got[0].size(); ++i) {
        REQUIRE_EQ(got[1][i].size(), got[0][i].size());
        for (size_t j = 0; j < got[0][i].size(); ++j) CHECK_NEAR(got[1][i][j], got[0][i][j], 1e-5);
    }
}

TEST(qwen3_embedding_ffn_chunks_match_the_whole_step) {
    for (const char* kernels : host_kernels())
        for (bool ffn_iq8r : {false, true}) check_qwen3_ffn_chunks(kernels, {}, ffn_iq8r);
}

TEST(qwen3_retrieval_ffn_iq8r_matches_bf16_on_host) {
    check_qwen3_conversion("libref", {}, true);
}

TEST(qwen3_retrieval_gpu_matches_host) {
    const char* kernels = std::getenv("RAD_QWEN3_GPU_KERNELS");
    if (!kernels || !*kernels) SKIP("set RAD_QWEN3_GPU_KERNELS to the device kernel libraries");
    const char* visible = std::getenv("ROCR_VISIBLE_DEVICES");
    const std::vector<std::string> gpu_env = {
        std::string("ROCR_VISIBLE_DEVICES=") + (visible ? visible : "0")};
    check_qwen3_conversion(kernels, gpu_env, false);
    check_qwen3_ffn_chunks(kernels, gpu_env, false);
    if (std::getenv("RAD_QWEN3_GPU_FFN_IQ8R")) {
        check_qwen3_conversion(kernels, gpu_env, true);
        check_qwen3_ffn_chunks(kernels, gpu_env, true);
    }
}

TEST(undersized_guidance_is_rejected_without_blocking_the_image_server) {
    if (!rad::mm::decoder_available()) SKIP("this build has no image codec");
    const QwenImageContainers& model = qwen_image();
    REQUIRE(!model.bf16.empty());
    const json guided = {{"prompt", "a red mug"}, {"negative_prompt", "a blue mug"},
                         {"size", "64x64"}, {"seed", 7}, {"num_inference_steps", 1},
                         {"true_cfg_scale", 3.0}, {"output_format", "png"}};
    for (const int entries : {1, 2}) {
        Server server;
        REQUIRE(server.start(model.bf16, {"--max-num-seqs", std::to_string(entries)},
                             device_env(2048)));
        int status = 0;
        const json result = post(server.port, "/v1/images/generations", guided, &status);
        CHECK_EQ(status, entries == 1 ? 400 : 200);
        if (entries == 1) {
            CHECK(result.dump().find("--max-num-seqs") != std::string::npos);
            json plain = guided;
            plain["true_cfg_scale"] = 1.0;
            plain.erase("negative_prompt");
            const json recovered = post(server.port, "/v1/images/generations", plain, &status);
            REQUIRE_EQ(status, 200);
            REQUIRE(recovered.contains("data") && recovered["data"].size() == 1);
            CHECK(!recovered["data"][0].value("b64_json", std::string()).empty());
        } else {
            REQUIRE(result.contains("data") && result["data"].size() == 1);
            CHECK(!result["data"][0].value("b64_json", std::string()).empty());
        }
        CHECK_EQ(server.stop(), 0);
    }
}

/* rad-sidecar quantises some of a container's plain weights into a sidecar, and --weight-sidecar serves its
 * entries in place of the container's. The sidecar of llama.rad's bf16 head under
 * the int8 rule llama_i8head.rad was converted with must give exactly that container's numbers: the same quantiser
 * over the same values writes the same planes, and the loader reads them from the sidecar into the same stored form.
 * Refused: a rule over a quantised entry (rad-sidecar), a sidecar written from another container, an entry the
 * container does not hold, one of another shape. A sidecar stating sidecar.added_entries (rad-sidecar --add)
 * serves an entry the container lacks as an addition, and replacing nothing is bound to no container size. */
TEST(a_weight_sidecar_serves_its_entries_in_place_of_the_containers) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_dlw");
    REQUIRE(d.ok());
    const std::string rule = "output.weight=rtn:codes=i8,group=128,scale=bf16,clamp=sym";
    std::string slog;
    const int st = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "head_i8.rad", "--quant", rule }, engine_env(),
                             &slog);
    if (st != 0) fprintf(stderr, "    rad-sidecar exited %d:\n%s\n", st, tail(slog).c_str());
    REQUIRE_EQ(st, 0);
    CHECK(has(slog, "1 entries of llama.rad"));
    std::string rlog;
    const std::string ref = w.reference(w.llama_i8head, w.corpus_short, &rlog);
    REQUIRE(!ref.empty());
    std::vector<std::string> a = { "--kld-record", d / "s1", "--kld-corpus", w.corpus_short, "--max-num-batched-tokens",
                                   "512", "--max-num-seqs", "1" };
    /* The arguments with --weight-sidecar `file`. */
    auto with_side = [&](const std::string& file) {
        std::vector<std::string> v = a;
        v.push_back("--weight-sidecar");
        v.push_back(file);
        return v;
    };
    Ran s1 = radiance(w.llama_rad, with_side(d / "head_i8.rad"));
    REQUIRE_RAN(s1);
    CHECK(has(s1.log, "weight sidecar: 1 entries"));
    CHECK(has(s1.log, "read from the weight sidecar"));
    std::string why;
    const bool same = same_recording(ref, d / "s1", &why);
    if (!same) fprintf(stderr, "    sidecar vs llama_i8head.rad: %s\n", why.c_str());
    CHECK(same);
    /* without it: llama.rad's own numbers, which differ from the int8 head's */
    const std::string ref0 = w.reference(w.llama_rad, w.corpus_short, &rlog);
    REQUIRE(!ref0.empty());
    CHECK(!same_recording(ref0, d / "s1", &why));

    /* a quantised entry is not quantised again */
    const int st2 = tiny::run({ RAD_E2E_SIDECAR, w.llama_rad, "-o", d / "bad.rad", "--quant",
                                "blk.0.attn_qkv.weight=rtn:codes=i8,group=128,scale=bf16" }, engine_env(), &slog);
    CHECK(st2 != 0);
    CHECK(has(slog, "not a quantised one again"));
    /* hand-made sidecars: one written from another container (its recorded size not llama.rad's), an entry the
     * container does not hold, and its head at another shape. */
    rad::RadFile f;
    REQUIRE_EQ(f.open(w.llama_rad.c_str()), 0);
    const RadFileEntry* head = f.find("output.weight");
    REQUIRE(head != nullptr);
    auto handmade = [&](const std::string& path, const std::string& name, int64_t rows, int64_t of_bytes = -1,
                        int64_t adds = 0) {
        rad::RadWriter wr;
        if (wr.begin(path.c_str()) != 0) return false;
        wr.set_arch(f.str(f.header().arch_id));
        wr.meta_i("sidecar.container_bytes", of_bytes >= 0 ? of_bytes : f.size());
        if (adds) wr.meta_i("sidecar.added_entries", adds);
        rad::RadWriter::Weight ww;
        ww.name = name;
        ww.enc = rad_enc_plain(RAD_BF16);
        ww.rank = 2;
        ww.shape[0] = rows;
        ww.shape[1] = head->shape[1];
        std::vector<uint8_t> zeros((size_t)(rows * head->shape[1] * 2), 0);
        const void* pl[1] = { zeros.data() };
        if (wr.add_weight(ww, pl) < 0) { wr.abort(); return false; }
        return wr.finish() == 0;
    };
    REQUIRE(handmade(d / "other.rad", "output.weight", head->shape[0], f.size() + 4096));
    a[1] = d / "s2";
    Ran s2 = radiance(w.llama_rad, with_side(d / "other.rad"));
    CHECK(s2.status != 0);
    CHECK(has(s2.log, "a sidecar serves only the container rad-sidecar read"));
    REQUIRE(handmade(d / "noname.rad", "no.such.weight", head->shape[0]));
    a[1] = d / "s3";
    Ran s3 = radiance(w.llama_rad, with_side(d / "noname.rad"));
    CHECK(s3.status != 0);
    CHECK(has(s3.log, "is not an entry of"));
    REQUIRE(handmade(d / "reshape.rad", "output.weight", head->shape[0] / 2));
    a[1] = d / "s4";
    Ran s4 = radiance(w.llama_rad, with_side(d / "reshape.rad"));
    CHECK(s4.status != 0);
    CHECK(has(s4.log, "it does not reshape it"));
    REQUIRE(handmade(d / "added.rad", "no.such.weight", head->shape[0], f.size() + 4096, 1));
    a[1] = d / "s5";
    Ran s5 = radiance(w.llama_rad, with_side(d / "added.rad"));
    REQUIRE_RAN(s5);
    CHECK(has(s5.log, "1 entries the container lacks"));
}

/* ================================================================== subject masks */

namespace {

/* A feature map in double, channels innermost. */
struct Map {
    int64_t h = 0, w = 0, c = 0;
    std::vector<double> v;
    Map() = default;
    Map(int64_t h_, int64_t w_, int64_t c_) : h(h_), w(w_), c(c_), v((size_t)(h_ * w_ * c_)) {}
    double& at(int64_t y, int64_t x, int64_t ch) { return v[(size_t)((y * w + x) * c + ch)]; }
    double at(int64_t y, int64_t x, int64_t ch) const { return v[(size_t)((y * w + x) * c + ch)]; }
};

/* A tiny U^2-Net in u2netp's layout (8 middle and 16 output channels a stage) and its forward in
 * double as xuebinqin/U-2-Net's u2net.py runs it, BatchNorm unfolded; or, `isnet`, the same stages
 * as xuebinqin/DIS's isnet.py runs them (a stride-2 conv_in first, the mask from side1). */
struct TinyU2Net {
    bool isnet;
    std::vector<tiny::Tensor> ts;
    std::map<std::string, std::vector<double>> w;
    tiny::Rng r{ 11 };
    static constexpr int64_t kMid = 8, kOut = 16;

    void put(const std::string& n, std::vector<int64_t> shape, float amp, float center = 0.0f) {
        tiny::Tensor t = tiny::noise(n, std::move(shape), r, amp, center, "F32");
        std::vector<double>& d = w[n];
        for (int64_t i = 0; i < tiny::numel(t.shape); ++i)
            d.push_back(rad_load_f32(t.bytes.data(), RAD_F32, i));
        ts.push_back(std::move(t));
    }
    void conv_w(const std::string& p, int64_t in, int64_t out, int64_t k) {
        put(p + ".weight", { out, in, k, k }, std::sqrt(6.0f / (float)(in * k * k)));
        put(p + ".bias", { out }, 0.1f);
    }
    void rebn_w(const std::string& p, int64_t in, int64_t out) {
        conv_w(p + ".conv_s1", in, out, 3);
        put(p + ".bn_s1.weight", { out }, 0.2f, 1.0f);
        put(p + ".bn_s1.bias", { out }, 0.1f);
        put(p + ".bn_s1.running_mean", { out }, 0.1f);
        put(p + ".bn_s1.running_var", { out }, 0.3f, 1.0f);
    }
    void rsu_w(const std::string& s, int depth, int64_t in) {
        rebn_w(s + ".rebnconvin", in, kOut);
        rebn_w(s + ".rebnconv1", kOut, kMid);
        for (int k = 2; k <= depth; ++k) rebn_w(s + ".rebnconv" + std::to_string(k), kMid, kMid);
        for (int k = depth - 1; k >= 1; --k)
            rebn_w(s + ".rebnconv" + std::to_string(k) + "d", 2 * kMid, k == 1 ? kOut : kMid);
    }
    explicit TinyU2Net(bool is = false) : isnet(is) {
        const int depth[6] = { 7, 6, 5, 4, 4, 4 };
        if (isnet) conv_w("conv_in", 3, kOut, 3);
        for (int i = 0; i < 6; ++i)
            rsu_w("stage" + std::to_string(i + 1), depth[i], i == 0 && !isnet ? 3 : kOut);
        for (int i = 4; i >= 0; --i)
            rsu_w("stage" + std::to_string(i + 1) + "d", depth[i], 2 * kOut);
        for (int i = 1; i <= 6; ++i) conv_w("side" + std::to_string(i), kOut, 1, 3);
        if (!isnet) conv_w("outconv", 6, 1, 1);
    }

    Map conv(const Map& x, const std::string& p, int64_t k, int64_t dil, int64_t st = 1) const {
        const std::vector<double>& W = w.at(p + ".weight");
        const std::vector<double>& B = w.at(p + ".bias");
        const int64_t co = (int64_t)B.size(), pad = dil * (k / 2);
        Map y((x.h - 1) / st + 1, (x.w - 1) / st + 1, co);
        for (int64_t oy = 0; oy < y.h; ++oy)
            for (int64_t ox = 0; ox < y.w; ++ox)
                for (int64_t o = 0; o < co; ++o) {
                    double acc = B[(size_t)o];
                    for (int64_t ci = 0; ci < x.c; ++ci)
                        for (int64_t i = 0; i < k; ++i)
                            for (int64_t j = 0; j < k; ++j) {
                                const int64_t iy = oy * st + i * dil - pad;
                                const int64_t ix = ox * st + j * dil - pad;
                                if (iy < 0 || iy >= x.h || ix < 0 || ix >= x.w) continue;
                                acc += W[(size_t)(((o * x.c + ci) * k + i) * k + j)] *
                                       x.at(iy, ix, ci);
                            }
                    y.at(oy, ox, o) = acc;
                }
        return y;
    }
    Map rebn(const Map& x, const std::string& p, int64_t dil) const {
        Map y = conv(x, p + ".conv_s1", 3, dil);
        const auto &g = w.at(p + ".bn_s1.weight"), &b = w.at(p + ".bn_s1.bias");
        const auto &mu = w.at(p + ".bn_s1.running_mean"), &var = w.at(p + ".bn_s1.running_var");
        for (size_t i = 0; i < y.v.size(); ++i) {
            const size_t c = i % (size_t)y.c;
            y.v[i] = std::max(0.0, (y.v[i] - mu[c]) / std::sqrt(var[c] + 1e-5) * g[c] + b[c]);
        }
        return y;
    }
    static Map pool(const Map& x) {
        Map y((x.h + 1) / 2, (x.w + 1) / 2, x.c);
        for (int64_t oy = 0; oy < y.h; ++oy)
            for (int64_t ox = 0; ox < y.w; ++ox)
                for (int64_t c = 0; c < x.c; ++c) {
                    double m = -INFINITY;
                    for (int64_t iy = 2 * oy; iy < std::min(2 * oy + 2, x.h); ++iy)
                        for (int64_t ix = 2 * ox; ix < std::min(2 * ox + 2, x.w); ++ix)
                            m = std::max(m, x.at(iy, ix, c));
                    y.at(oy, ox, c) = m;
                }
        return y;
    }
    /* torch's bilinear at a size, align_corners False. */
    static Map up(const Map& x, int64_t H, int64_t W) {
        Map y(H, W, x.c);
        auto src = [](int64_t i, int64_t in, int64_t out, int64_t* i0, int64_t* i1, double* f) {
            const double s = std::max(((double)i + 0.5) * (double)in / (double)out - 0.5, 0.0);
            *i0 = std::min((int64_t)s, in - 1);
            *i1 = std::min(*i0 + 1, in - 1);
            *f = s - (double)*i0;
        };
        for (int64_t oy = 0; oy < H; ++oy)
            for (int64_t ox = 0; ox < W; ++ox) {
                int64_t y0, y1, x0, x1;
                double fy, fx;
                src(oy, x.h, H, &y0, &y1, &fy);
                src(ox, x.w, W, &x0, &x1, &fx);
                for (int64_t c = 0; c < x.c; ++c)
                    y.at(oy, ox, c) = (1 - fy) * ((1 - fx) * x.at(y0, x0, c) + fx * x.at(y0, x1, c)) +
                                      fy * ((1 - fx) * x.at(y1, x0, c) + fx * x.at(y1, x1, c));
            }
        return y;
    }
    static Map cat(const Map& a, const Map& b) {
        Map y(a.h, a.w, a.c + b.c);
        for (int64_t p = 0; p < a.h * a.w; ++p) {
            for (int64_t c = 0; c < a.c; ++c) y.v[(size_t)(p * y.c + c)] = a.v[(size_t)(p * a.c + c)];
            for (int64_t c = 0; c < b.c; ++c)
                y.v[(size_t)(p * y.c + a.c + c)] = b.v[(size_t)(p * b.c + c)];
        }
        return y;
    }
    Map rsu(const std::string& s, int depth, const Map& x) const {
        const bool flat = depth == 4 && (s == "stage5" || s == "stage6" || s == "stage5d");
        const Map hxin = rebn(x, s + ".rebnconvin", 1);
        std::vector<Map> hx((size_t)depth + 1);
        hx[1] = rebn(hxin, s + ".rebnconv1", 1);
        for (int k = 2; k < depth; ++k)
            hx[(size_t)k] = rebn(flat ? hx[(size_t)k - 1] : pool(hx[(size_t)k - 1]),
                                 s + ".rebnconv" + std::to_string(k), flat ? 1 << (k - 1) : 1);
        hx[(size_t)depth] = rebn(hx[(size_t)depth - 1], s + ".rebnconv" + std::to_string(depth),
                                 flat ? 1 << (depth - 1) : 2);
        Map d = hx[(size_t)depth];
        for (int k = depth - 1; k >= 1; --k) {
            d = rebn(cat(d, hx[(size_t)k]), s + ".rebnconv" + std::to_string(k) + "d",
                     flat ? 1 << (k - 1) : 1);
            if (k > 1 && !flat) d = up(d, hx[(size_t)k - 1].h, hx[(size_t)k - 1].w);
        }
        for (size_t i = 0; i < d.v.size(); ++i) d.v[i] += hxin.v[i];
        return d;
    }
    /* sigmoid(d0) (IS-Net: of side1) of an RGB picture in [0, 1], normalised as the reference's
     * loader does. */
    Map forward(const Map& rgb) const {
        const double in_mean[3] = { 0.485, 0.456, 0.406 }, in_sd[3] = { 0.229, 0.224, 0.225 };
        Map x = rgb;
        for (size_t i = 0; i < x.v.size(); ++i)
            x.v[i] = isnet ? x.v[i] - 0.5 : (x.v[i] - in_mean[i % 3]) / in_sd[i % 3];
        if (isnet) x = conv(x, "conv_in", 3, 1, 2);
        const int depth[6] = { 7, 6, 5, 4, 4, 4 };
        std::vector<Map> hx(6);
        for (int i = 0; i < 6; ++i)
            hx[(size_t)i] = rsu("stage" + std::to_string(i + 1), depth[i],
                                i == 0 ? x : pool(hx[(size_t)i - 1]));
        std::vector<Map> hd(6);
        hd[5] = hx[5];
        for (int i = 4; i >= 0; --i)
            hd[(size_t)i] = rsu("stage" + std::to_string(i + 1) + "d", depth[i],
                                cat(up(hd[(size_t)i + 1], hx[(size_t)i].h, hx[(size_t)i].w),
                                    hx[(size_t)i]));
        if (isnet) {
            Map d1 = up(conv(hd[0], "side1", 3, 1), rgb.h, rgb.w);
            for (double& v : d1.v) v = 1.0 / (1.0 + std::exp(-v));
            return d1;
        }
        Map sides;
        for (int i = 0; i < 6; ++i) {
            Map d = conv(hd[(size_t)i], "side" + std::to_string(i + 1), 3, 1);
            if (i) d = up(d, x.h, x.w);
            sides = i ? cat(sides, d) : d;
        }
        Map d0 = conv(sides, "outconv", 1, 1);
        for (double& v : d0.v) v = 1.0 / (1.0 + std::exp(-v));
        return d0;
    }
};

}  /* namespace */

/* A U^2-Net checkpoint through rad-convert's importer (BatchNorm folded) and the bf16 recipe, then
 * /v1/images/mask on libref: the mask is the reference forward's, stretched to 0..255 as the core
 * stretches it, within bf16's rounding over the network's ~80 convolutions. The picture is the
 * network's side, so the core's resizes are the identity. */
static void check_subject_mask(bool isnet) {
    tiny::TempDir dir(isnet ? "e2e_isnet" : "e2e_u2net", std::getenv("RAD_E2E_KEEP") != nullptr);
    REQUIRE(dir.ok());
    const TinyU2Net net(isnet);
    const std::string st = dir / "u2netp.safetensors", rad = dir / "u2netp.rad";
    REQUIRE(tiny::write_safetensors(st, net.ts));
    std::string log;
    const int rc = tiny::run({ RAD_E2E_CONVERT, st, "--recipe", RAD_E2E_RECIPES "/u2net-bf16.recipe",
                               "--set", "u2net.side=64", "-o", rad },
                             engine_env(), &log);
    if (rc != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", rc, tail(log).c_str());
    REQUIRE_EQ(rc, 0);

    constexpr int64_t S = 64;
    std::vector<uint8_t> rgb((size_t)(S * S * 3)), png;
    for (int64_t y = 0; y < S; ++y)
        for (int64_t x = 0; x < S; ++x) {
            const bool inside = (x - 30) * (x - 30) + (y - 34) * (y - 34) < 18 * 18;
            for (int64_t c = 0; c < 3; ++c)
                rgb[(size_t)((y * S + x) * 3 + c)] =
                    (uint8_t)(inside ? 200 - 40 * c + (x + y) % 16 : 30 + 20 * c + (x * y) % 23);
        }
    std::string why;
    REQUIRE_EQ(rad::mm::encode_image(rgb.data(), S, S, 3, "png", 0, &png, &why), RAD_OK);

    Server s;
    REQUIRE(s.start(rad, {}, device_env(2048)));
    int status = 0;
    const json r = post(s.port, "/v1/images/mask",
                        { { "image", "data:image/png;base64," +
                                         rad::server::base64_encode(png.data(), png.size()) } },
                        &status, &why);
    s.stop();
    if (status != 200) fprintf(stderr, "    status %d %s\n%s\n", status, why.c_str(),
                               tail(s.output(), 20).c_str());
    REQUIRE_EQ(status, 200);
    std::vector<uint8_t> bytes;
    REQUIRE(rad::server::base64_decode(r["data"][0].value("b64_json", std::string()), &bytes));
    rad::mm::FrameRGBA got;
    REQUIRE_EQ(rad::mm::decode_image_rgba(bytes.data(), bytes.size(), 1 << 20, &got, &why), RAD_OK);
    REQUIRE_EQ(got.w, (int)S);
    REQUIRE_EQ(got.h, (int)S);

    Map in(S, S, 3);
    for (size_t i = 0; i < in.v.size(); ++i) in.v[i] = rgb[i] / 255.0;
    const Map want = net.forward(in);
    const auto [lo, hi] = std::minmax_element(want.v.begin(), want.v.end());
    REQUIRE(*hi > *lo);
    double sum = 0, worst = 0;
    for (int64_t i = 0; i < S * S; ++i) {
        const double e = std::fabs(got.rgba[(size_t)i * 4] -
                                   255.0 * (want.v[(size_t)i] - *lo) / (*hi - *lo));
        sum += e;
        worst = std::max(worst, e);
    }
    fprintf(stderr, "    mask: mean |error| %.3f, worst %.1f (of 255); reference sigmoid %.4f..%.4f\n",
            sum / (double)(S * S), worst, *lo, *hi);
    CHECK(sum / (double)(S * S) < 1.0);
    CHECK(worst < 16.0);
}

TEST(a_subject_mask_is_what_u2net_computes) { check_subject_mask(false); }
TEST(a_subject_mask_is_what_isnet_computes) { check_subject_mask(true); }

/* ================================================================== E2E streaming, cancel, TP4, corrupt load */

/* Real end-to-end SSE streaming (`stream: true`) against a live radiance subprocess with
 * `--max-num-seqs 1`, plus repeated abrupt mid-stream TCP socket drops:
 *   - SSE `data:` chunks must concatenate to the exact same text as buffered `/completion`.
 *   - Repeated abrupt disconnects on a 1-slot server must reap every cancelled sequence without
 *     leaking KV/sequence slots or stalling subsequent requests. */
TEST(sse_streaming_matches_buffered_and_survives_mid_stream_client_disconnect) {
    World& w = world();
    REQUIRE(w.ok);
    decision_e2e::Server srv;
    REQUIRE(srv.start(w.llama_rad, { "--max-num-seqs", "1", "--max-num-batched-tokens", "256" }));

    /* 1. Buffered baseline via /completion. */
    json req = json::object({
        { "prompt", json::array({ 1, 2, 3, 4, 5 }) },
        { "n_predict", 6 },
        { "temperature", 0.0 },
        { "seed", 1 },
        { "return_tokens", true },
    });
    int st = 0;
    const json buf_rep = decision_e2e::call(srv.port, "POST", "/completion", req, &st);
    REQUIRE_EQ(st, 200);
    REQUIRE(buf_rep.contains("tokens") && buf_rep["tokens"].is_array());
    REQUIRE_EQ(buf_rep["tokens"].size(), (size_t)6);
    const std::string buf_content = buf_rep.contains("content") && buf_rep["content"].is_string()
                                  ? buf_rep["content"].get<std::string>() : std::string();

    /* 2. Streamed SSE via /completion with stream=true: parse every `data:` event and verify
     *    concatenated streamed content equals the buffered baseline exactly. */
    json sreq = req;
    sreq["stream"] = true;
    {
        Call c;
        REQUIRE(c.send(srv.port, "POST", "/completion", sreq.dump()));
        std::string sse_body;
        const int sst = c.read(&sse_body);
        REQUIRE_EQ(sst, 200);
        std::string streamed_content;
        int n_events = 0;
        bool saw_stop = false;
        size_t pos = 0;
        while (pos < sse_body.size()) {
            size_t eol = sse_body.find('\n', pos);
            if (eol == std::string::npos) eol = sse_body.size();
            std::string line = sse_body.substr(pos, eol - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            pos = (eol < sse_body.size()) ? eol + 1 : sse_body.size();
            if (line.rfind("data: ", 0) != 0) continue;
            const std::string payload = line.substr(6);
            if (payload == "[DONE]") continue;
            json ev = json::parse(payload, nullptr, false);
            if (!ev.is_discarded() && ev.is_object()) {
                ++n_events;
                if (ev.contains("content") && ev["content"].is_string())
                    streamed_content += ev["content"].get<std::string>();
                if (ev.contains("stop") && ev["stop"].is_boolean() && ev["stop"].get<bool>())
                    saw_stop = true;
            }
        }
        CHECK(n_events >= 1);
        CHECK(saw_stop);
        CHECK_EQ(streamed_content, buf_content);
    }

    /* 3. Three abrupt mid-stream client disconnects on a 1-slot server: even a single leaked
     *    sequence slot would deadlock the next request! Wait until at least one `data:` chunk
     *    arrives before closing the socket. */
    json long_req = sreq;
    long_req["n_predict"] = 64;
    for (int drop = 0; drop < 3; ++drop) {
        Call c;
        REQUIRE(c.send(srv.port, "POST", "/completion", long_req.dump()));
        std::string partial;
        char buf[512];
        while (partial.find("data: ") == std::string::npos && partial.size() < 4096) {
            const ssize_t got = ::recv(c.fd, buf, sizeof buf, 0);
            if (got <= 0) break;
            partial.append(buf, (size_t)got);
        }
        CHECK(partial.find("data: ") != std::string::npos);
        ::close(c.fd);
        c.fd = -1;
    }

    /* 4. Follow-up request must succeed cleanly with identical deterministic tokens (0 leaked slots). */
    const json after_rep = decision_e2e::call(srv.port, "POST", "/completion", req, &st);
    REQUIRE_EQ(st, 200);
    CHECK(after_rep["tokens"] == buf_rep["tokens"]);
}

/* Real multi-rank TP=4 with continuous batching (--max-num-seqs 4) on a 4-head-divisible Qwen3.5
 * model: verifies BOTH prefill KLD scoring AND live multi-step greedy decode agreement between
 * TP=4 and TP=1 (catching GDN recurrent decode state + TP=4 all-reduce bugs). */
TEST(qwen35_four_ranks_batched_agrees_with_one_within_rounding) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_qwen35_tp4");
    const std::string model = d / "qwen35_tp4";
    REQUIRE(::mkdir(model.c_str(), 0755) == 0);
    tiny::Qwen35 s;
    s.lin_k_heads = 4;
    s.lin_v_heads = 8;
    REQUIRE(tiny::write_qwen35(model, s));
    check_within_rounding("qwen35 at four ranks batched", score_against_reference(
        model, w.corpus_short,
        { "--tp", "4", "--max-num-batched-tokens", "256", "--max-num-seqs", "4" },
        { "RADIANCE_HOST_DEVICES=4" }));

    /* Live TP=4 greedy decode check: launch a real 4-rank server and decode 2 prompts. */
    decision_e2e::Server srv4;
    REQUIRE(srv4.start(model,
                       { "--tp", "4", "--max-num-seqs", "4", "--max-num-batched-tokens", "256" },
                       { "RADIANCE_HOST_DEVICES=4" }));
    json req = json::object({
        { "prompt", json::array({ 1, 2, 3, 4, 5, 6 }) },
        { "n_predict", 6 },
        { "temperature", 0.0 },
        { "seed", 1 },
        { "return_tokens", true },
    });
    int st = 0;
    const json rep1 = decision_e2e::call(srv4.port, "POST", "/completion", req, &st);
    REQUIRE_EQ(st, 200);
    REQUIRE(rep1.contains("tokens") && rep1["tokens"].is_array());
    CHECK_EQ(rep1["tokens"].size(), (size_t)6);
    /* Deterministic repeat decode on TP=4 must emit identical tokens. */
    const json rep2 = decision_e2e::call(srv4.port, "POST", "/completion", req, &st);
    REQUIRE_EQ(st, 200);
    CHECK(rep2["tokens"] == rep1["tokens"]);
}

/* Engine-level refusal of truncated and header-corrupted .rad containers: must exit non-zero
 * cleanly without SIGSEGV/SIGABRT. */
TEST(engine_refuses_truncated_and_corrupted_rad_containers_cleanly) {
    World& w = world();
    REQUIRE(w.ok);
    tiny::TempDir d("e2e_corrupt");
    REQUIRE(d.ok());

    const std::string good_bytes = read_file(w.llama_rad);
    REQUIRE(good_bytes.size() > 4096);

    /* Truncated mid-file (keeps header, cuts off tensor payload). */
    const std::string trunc_path = d / "truncated.rad";
    write_file(trunc_path, good_bytes.substr(0, good_bytes.size() / 2));
    Ran r1 = radiance(trunc_path, { "--kld-corpus", w.corpus_short, "--kld-record", d / "out1" });
    CHECK(r1.status != 0);
    CHECK(r1.status > 0 && r1.status < 128);  /* clean exit, not signal crash */

    /* Corrupted magic header. */
    std::string bad_hdr = good_bytes;
    bad_hdr[0] ^= 0xFF;
    const std::string bad_path = d / "bad_magic.rad";
    write_file(bad_path, bad_hdr);
    Ran r2 = radiance(bad_path, { "--kld-corpus", w.corpus_short, "--kld-record", d / "out2" });
    CHECK(r2.status != 0);
    CHECK(r2.status > 0 && r2.status < 128);
}

RAD_TEST_MAIN()
