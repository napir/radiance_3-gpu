/* shipped_plugins_test.cpp -- the plugins this tree ships, loaded through the engine's loader.
 *
 * rad-avx-check keeps its own copy of the loader's schema comparison, and only rad-kbench and the
 * out-of-tree test load the shipped libraries through the Registry, both slowly. A change to the
 * loader's rules, or to a shipped plugin's schemas or selection key, fails here in milliseconds.
 */
#include "rad_test.h"

#include "build/rad_build.h"
#include "plugin/registry.h"
#include "rad_builder.h"

#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace rad;

namespace {

std::string dir_of(const char* sub) { return home() + "/" + sub; }

std::string errors(const Registry& r) {
    std::string s;
    for (const auto& e : r.load_errors()) s += "    " + e + "\n";
    return s;
}

}  /* namespace */

/* The CPU-only engine's kernels: libavx ahead of libref, as `--kernels libavx,libref` orders them.
 * They load with no refusal (the loader refuses two plugins that disagree on an op's schema),
 * libref is the reference and ranks below, and every op libavx serves libref serves too, so a
 * libavx row that declines always has a reference behind it. */
TEST(the_host_kernel_libraries_load_together_through_the_loader) {
    Registry r;
    const int st = r.load_dir(dir_of("kernels"), { "libavx", "libref" });
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the kernel libraries under " + dir_of("kernels"));
    if (!r.load_errors().empty()) fprintf(stderr, "%s", errors(r).c_str());
    CHECK_OK(st);
    CHECK(r.load_errors().empty());
    const Plugin* avx = r.plugin("libavx");
    const Plugin* ref = r.plugin("libref");
    REQUIRE(avx != nullptr && ref != nullptr);
    CHECK(avx->order < ref->order);
    CHECK(ref->reference);
    CHECK(!avx->reference);
    CHECK(avx->n_kernels > 0 && ref->n_kernels > 0);
    std::set<std::string> avx_ops, ref_ops;
    for (const KernelRow& k : r.rows()) {
        if (k.plugin == avx->name) avx_ops.insert(k.info->op);
        if (k.plugin == ref->name) ref_ops.insert(k.info->op);
    }
    int orphans = 0;
    for (const auto& op : avx_ops) {
        if (!ref_ops.count(op)) {
            fprintf(stderr, "    libavx serves '%s' and libref does not\n", op.c_str());
            ++orphans;
        }
        CHECK(r.schema(op) != nullptr);
    }
    CHECK_EQ(orphans, 0);
    CHECK(avx_ops.size() > 50);
    /* Every op has one schema, fixed by the first library to declare it. */
    for (const auto& op : r.op_names()) {
        const Plugin* owner = r.schema_owner(op);
        REQUIRE(owner != nullptr);
        if (avx_ops.count(op)) CHECK_EQ(owner->name, avx->name);
    }
}

/* Every shipped architecture plugin loads, exports declare and step, and claims its own
 * (architecture id, quantisation descriptor) pair, the key a container selects it by: two
 * plugins on one pair would make the choice arbitrary. */
TEST(the_shipped_architectures_load_with_distinct_selection_keys) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    if (!r.load_errors().empty()) fprintf(stderr, "%s", errors(r).c_str());
    CHECK_OK(st);
    std::map<std::pair<std::string, std::string>, std::string> keys;
    int arch_plugins = 0;
    for (const Plugin& p : r.plugins()) {
        if (p.kind != RAD_PLUGIN_ARCH) continue;
        ++arch_plugins;
        CHECK(p.arch_declare != nullptr);
        CHECK(p.arch_step != nullptr);
        CHECK(!p.arch_claims.empty());
        for (const Plugin::ArchClaim& c : p.arch_claims) {
            CHECK(!c.arch_id.empty());
            CHECK(keys.emplace(std::make_pair(c.arch_id, c.quant), p.name).second);
        }
    }
    /* Every shipped plugin loaded cleanly with unique (arch_id, quant) keys. Avoid pinning an
     * exhaustive list that breaks on every newly added model; assert healthy non-empty coverage. */
    CHECK(arch_plugins >= 40);
    CHECK(keys.size() >= 55);
}

/* Every built plugin .so across kernels, architectures and quantizers must resolve all symbols
 * eagerly under dlopen(RTLD_NOW | RTLD_LOCAL) and pass ABI version checks. */
TEST(every_built_plugin_dlopens_eagerly_with_rtld_now) {
    int opened = 0;
    for (const char* sub : { "kernels", "architectures", "quantizers" }) {
        const std::string dir = dir_of(sub);
        if (!std::filesystem::is_directory(dir)) continue;
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".so") continue;
            const std::string path = entry.path().string();
            dlerror();
            void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!h) {
                const char* err = dlerror();
                fprintf(stderr, "    dlopen(RTLD_NOW) failed for %s: %s\n",
                        path.c_str(), err ? err : "unknown");
                CHECK(h != nullptr);
                continue;
            }
            using AbiFn = uint32_t (*)();
            using InfoFn = const RadPluginInfo* (*)();
            auto abi = reinterpret_cast<AbiFn>(dlsym(h, "rad_plugin_abi_version"));
            auto info_fn = reinterpret_cast<InfoFn>(dlsym(h, "rad_plugin_info"));
            CHECK(abi != nullptr);
            CHECK(info_fn != nullptr);
            if (abi) CHECK_EQ(abi(), (uint32_t)RAD_ABI_VERSION);
            if (info_fn) {
                const RadPluginInfo* pi = info_fn();
                CHECK(pi != nullptr);
                if (pi) {
                    CHECK(pi->name != nullptr && pi->name[0] != '\0');
                    CHECK(pi->version != nullptr && pi->version[0] != '\0');
                }
            }
            dlclose(h);
            ++opened;
        }
    }
    if (opened == 0) ARTIFACT_MISSING("no plugin .so files under " + home());
    CHECK(opened >= 50);
}

/* Real Builder + Registry resolution across shipped kernel plugins: verifies that every op row
 * in libref/libavx has a valid schema, that Builder::decl_op(..., optional=true) returns
 * RAD_OP_NONE cleanly without recording a Builder error or failing finish(), and that required
 * ops resolve deterministically across both libref-only and libavx+libref catalogues. */
TEST(real_builder_resolves_optional_and_required_ops_against_libref_and_libavx) {
    Registry r_ref, r_both;
    const int st_ref = r_ref.load_dir(dir_of("kernels"), { "libref" });
    if (st_ref == RAD_E_IO && r_ref.plugins().empty())
        ARTIFACT_MISSING("libref under " + dir_of("kernels"));
    REQUIRE_OK(st_ref);
    REQUIRE_OK(r_both.load_dir(dir_of("kernels"), { "libavx", "libref" }));
    CHECK(r_ref.load_errors().empty());
    CHECK(r_both.load_errors().empty());

    /* Every row in the merged catalogue must reference a declared schema and non-null launch. */
    for (const KernelRow& row : r_both.rows()) {
        CHECK(row.info != nullptr);
        if (!row.info) continue;
        CHECK(row.info->op != nullptr && row.info->op[0] != '\0');
        CHECK(row.info->name != nullptr && row.info->name[0] != '\0');
        CHECK(row.info->launch != nullptr);
        CHECK(r_both.schema(row.info->op) != nullptr);
    }

    auto check_builder = [&](Registry& reg) {
        RadModelMeta meta{};
        RadBuildCtx ctx{};
        ctx.max_tok = 64;
        ctx.max_seqs = 4;
        ctx.max_ctx = 256;
        ctx.world_size = 1;
        Builder b(reg, meta, ctx);
        b.set_instances(false);

        const RadParam ps[] = { RAD_RANGE("M", 1, 64), RAD_INT("n", 256), RAD_STR("dtype", "bf16") };
        const rad_op ok = b.decl_op("add", ps, 3, nullptr, 0, /*optional=*/false);
        CHECK(ok != (rad_op)0);
        CHECK_EQ(b.op_resolved(ok), 1);

        const RadParam ps_miss[] = { RAD_RANGE("M", 1, 64), RAD_INT("n", 256), RAD_STR("dtype", "i8") };
        const rad_op miss = b.decl_op("add", ps_miss, 3, nullptr, 0, /*optional=*/true);
        CHECK_EQ(miss, (rad_op)0);
        CHECK_EQ(b.op_resolved(miss), 0);
        CHECK(b.errors().empty());
        CHECK_OK(b.finish());
    };
    check_builder(r_ref);
    check_builder(r_both);
}

TEST(hyv3_plugins_declare_the_checkpoint_native_tool_format) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    CHECK_OK(st);
    for (const char* name : { "hyv3" }) {
        const Plugin* p = r.plugin(name);
        REQUIRE(p != nullptr);
        REQUIRE(p->arch_chat_format != nullptr);
        const RadChatFormat* f = p->arch_chat_format(nullptr);
        REQUIRE(f != nullptr);
        CHECK_EQ(std::string(f->reasoning_open), std::string("<think>"));
        CHECK_EQ(std::string(f->reasoning_close), std::string("</think>"));
        CHECK_EQ(f->reasoning_in_prompt, (uint32_t)RAD_CHAT_THINK_FROM_PROMPT);
        REQUIRE(f->reasoning_breaks != nullptr && f->n_reasoning_breaks == 1);
        CHECK_EQ(std::string(f->reasoning_breaks[0]), std::string("<tool_calls>"));
        CHECK_EQ(std::string(f->section_open), std::string("<tool_calls>"));
        CHECK_EQ(std::string(f->section_close), std::string("</tool_calls>"));
        CHECK_EQ(std::string(f->name_prefix), std::string("<tool_call>"));
        CHECK_EQ(std::string(f->name_suffix), std::string("<tool_sep>"));
        CHECK_EQ(std::string(f->arg_prefix), std::string("<arg_key>"));
        CHECK_EQ(std::string(f->arg_name_suffix), std::string("</arg_key>\n"));
        CHECK_EQ(std::string(f->arg_value_prefix), std::string("<arg_value>"));
        CHECK_EQ(std::string(f->arg_value_suffix), std::string("</arg_value>"));
        REQUIRE(f->n_triggers == 1 && f->triggers != nullptr);
        CHECK_EQ(std::string(f->triggers[0]), std::string("<tool_calls>"));
        CHECK_EQ(f->string_value, (uint32_t)RAD_CHAT_VALUE_RAW);
        CHECK_EQ(f->other_value, (uint32_t)RAD_CHAT_VALUE_JSON);
    }
    if (const Plugin* p = r.plugin("nemochonk")) {
        REQUIRE(p->arch_chat_format != nullptr);
        const RadChatFormat* f = p->arch_chat_format(nullptr);
        REQUIRE(f != nullptr);
        CHECK_EQ(std::string(f->reasoning_open), std::string("[THINK]"));
        CHECK_EQ(std::string(f->reasoning_close), std::string("[/THINK]"));
        CHECK_EQ(f->reasoning_in_prompt, (uint32_t)RAD_CHAT_THINK_FROM_PROMPT);
        REQUIRE(f->reasoning_breaks != nullptr && f->n_reasoning_breaks == 1);
        CHECK_EQ(std::string(f->reasoning_breaks[0]), std::string("[TOOL_CALLS]"));
        CHECK_EQ(f->args_form, (uint32_t)RAD_CHAT_ARGS_OBJECT);
        CHECK_EQ(std::string(f->name_prefix), std::string("[TOOL_CALLS]"));
        CHECK_EQ(std::string(f->name_suffix), std::string("[ARGS]"));
        REQUIRE(f->n_triggers == 1 && f->triggers != nullptr);
        CHECK_EQ(std::string(f->triggers[0]), std::string("[TOOL_CALLS]"));
    }
}

/* A checkpoint whose quantisation was imported weight by weight (Quark, ParoQuant, GPTQ, NVFP4)
 * names a tool no plugin claims, so the family's one quantised plugin serves it, and two are
 * refused (startup.h). So each family has at most one quantised plugin that takes imports:
 * qwen35_w8a8 declines them (rad_arch_serves_imports), leaving Qwen3.8 imports to qwen35_fp8. */
TEST(every_shipped_family_has_at_most_one_plugin_for_an_imported_checkpoint) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    CHECK_OK(st);
    std::map<std::string, std::vector<std::string>> takers;
    for (const Plugin& p : r.plugins()) {
        if (p.kind != RAD_PLUGIN_ARCH) continue;
        for (const Plugin::ArchClaim& c : p.arch_claims)
            if (!c.quant.empty() && c.serves_imports)
                takers[c.arch_id].push_back(p.name);
    }
    for (const auto& [id, names] : takers) {
        if (names.size() > 1)
            for (const auto& n : names)
                fprintf(stderr, "    '%s' would take an imported %s checkpoint\n", n.c_str(),
                        id.c_str());
        CHECK_EQ(names.size(), 1u);
    }
    REQUIRE(takers.count("qwen35"));
    CHECK_EQ(takers["qwen35"][0], std::string("qwen35_fp8"));
    const Plugin* q35 = r.plugin("qwen35_fp8");
    REQUIRE(q35 != nullptr);
    bool saw_w8 = false;
    for (const Plugin::ArchClaim& c : q35->arch_claims)
        if (c.arch_id == "qwen35" && c.quant == "w8a8_fwht128") {
            saw_w8 = true;
            CHECK(!c.serves_imports);
        }
    CHECK(saw_w8);
}

/* drama-3's input as fish-speech's server writes it (chunking.py, generate.py): each speaker's turn
 * tagged and stripped, turns on lines of their own, untagged text speaker 0's; refused when empty,
 * when it holds a token only the prompt builder writes, or when it names a speaker other than 0..15
 * the canonical way. A refusal leaves its reason in the output. */
TEST(fishomni_writes_the_input_as_the_reference_server_does) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    CHECK_OK(st);
    const Plugin* p = r.plugin("fishomni");
    REQUIRE(p != nullptr);
    REQUIRE(p->arch_text_prepare != nullptr);
    auto prep = [&](const char* in, std::string* out) {
        char buf[512] = {};
        const int64_t n = p->arch_text_prepare(RAD_TEXT_INPUT, in, buf, sizeof buf);
        *out = buf;
        return n;
    };
    const struct { const char* in; const char* want; } ok[] = {
        { "Hello there.", "<|speaker:0|> Hello there." },
        { "  Hello there. \n", "<|speaker:0|> Hello there." },
        { "\xe3\x80\x80Hello\xc2\xa0", "<|speaker:0|> Hello" },          /* U+3000, U+00A0 */
        { "<|speaker:0|> Are you ready? <|speaker:1|> Always.",
          "<|speaker:0|> Are you ready?\n<|speaker:1|> Always." },
        { "Hi <|speaker:12|>Hey  <|speaker:3|>   ", "<|speaker:0|> Hi\n<|speaker:12|> Hey" },
        { "<|speaker:2|>[laughs] Fine.", "<|speaker:2|> [laughs] Fine." },
    };
    for (const auto& c : ok) {
        std::string got;
        const int64_t n = prep(c.in, &got);
        if (got != c.want) fprintf(stderr, "    '%s' -> '%s'\n", c.in, got.c_str());
        CHECK_EQ(n, (int64_t)std::strlen(c.want));
        CHECK_EQ(got, std::string(c.want));
    }
    const struct { const char* in; const char* why; } refused[] = {
        { "   \t", "empty" },
        { "<|speaker:1|>  ", "empty" },
        { "Say <|im_end|> now", "<|im_end|>" },
        { "<|voice|>", "<|voice|>" },
        { "a <|semantic:12|> b", "<|semantic:" },
        { "<|speaker:16|> hi", "speaker tags" },
        { "<|speaker:01|> hi", "speaker tags" },
        { "<|speaker_change|> hi", "speaker tags" },
    };
    for (const auto& c : refused) {
        std::string why;
        CHECK(prep(c.in, &why) < 0);
        if (why.find(c.why) == std::string::npos) fprintf(stderr, "    '%s': %s\n", c.in, why.c_str());
        CHECK(why.find(c.why) != std::string::npos);
    }
    /* A short buffer still gets the length to retry with, and the instructions (which the model
     * refuses before they get here) pass as written. */
    char tiny[4] = {};
    CHECK_EQ(p->arch_text_prepare(RAD_TEXT_INPUT, "Hello", tiny, sizeof tiny),
             (int64_t)std::strlen("<|speaker:0|> Hello"));
    char buf[64] = {};
    CHECK_EQ(p->arch_text_prepare(RAD_TEXT_INSTRUCTIONS, " calm ", buf, sizeof buf), 6);
    CHECK_EQ(std::string(buf), std::string(" calm "));
}

/* A reference's transcript as generate.py's build_drama3_prompt writes it after "Text: ": speaker
 * 0's tag and a space before untagged text, which is otherwise kept as given; white space before a
 * leading tag moved behind it. The input's rules refuse the same tokens. */
TEST(fishomni_tags_a_reference_transcript_as_the_prompt_builder_does) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    CHECK_OK(st);
    const Plugin* p = r.plugin("fishomni");
    REQUIRE(p != nullptr);
    REQUIRE(p->arch_text_prepare != nullptr);
    auto prep = [&](const char* in, std::string* out) {
        char buf[512] = {};
        const int64_t n = p->arch_text_prepare(RAD_TEXT_REFERENCE, in, buf, sizeof buf);
        *out = buf;
        return n;
    };
    const struct { const char* in; const char* want; } ok[] = {
        { "We asked over twenty people.", "<|speaker:0|> We asked over twenty people." },
        { " Two spaces  kept. ", "<|speaker:0|>  Two spaces  kept. " },
        { "  <|speaker:1|>Hi there", "<|speaker:1|>  Hi there" },
        { "<|speaker:3|> Hello. <|speaker:4|> Hi.", "<|speaker:3|> Hello. <|speaker:4|> Hi." },
    };
    for (const auto& c : ok) {
        std::string got;
        const int64_t n = prep(c.in, &got);
        if (got != c.want) fprintf(stderr, "    '%s' -> '%s'\n", c.in, got.c_str());
        CHECK_EQ(n, (int64_t)std::strlen(c.want));
        CHECK_EQ(got, std::string(c.want));
    }
    const struct { const char* in; const char* why; } refused[] = {
        { " \n ", "empty" },
        { "Then <|im_start|> came", "<|im_start|>" },
        { "<|speaker:20|> hi", "speaker tags" },
    };
    for (const auto& c : refused) {
        std::string why;
        CHECK(prep(c.in, &why) < 0);
        if (why.find(c.why) == std::string::npos) fprintf(stderr, "    '%s': %s\n", c.in, why.c_str());
        CHECK(why.find(c.why) != std::string::npos);
    }
}

RAD_TEST_MAIN()

/* libr4d's rows that chain answer 2 to rad_kernel_chain: every chained form of theirs ends its wait
 * in r4d_chain_acquire, which empties the scalar data cache behind the fence, and that is what
 * lets an engine issue their packets without the packet processor's acquire
 * (core/device/aql.cpp, "the acquire of a chained launch"). One row answering 1 keeps the acquire
 * on every chained packet of an engine that loads it, so a row added with a wait of its own shows
 * up here rather than as a slower step. */
TEST(libr4ds_rows_that_chain_acquire_for_themselves) {
#ifndef RAD_TEST_HAS_LIBR4D
    SKIP("this build makes no libr4d");
#endif
    Registry r;
    const int st = r.load_dir(dir_of("kernels"), { "libr4d", "libref" });
    if (!r.plugin("libr4d")) {
        (void)st;
        ARTIFACT_MISSING("libr4d under " + dir_of("kernels"));
    }
    int chained = 0;
    const RadKernelInfo* hc_read_e4m3 = nullptr;
    for (const KernelRow& k : r.rows()) {
        if (k.info->name && std::strcmp(k.info->name, "hc_read_e4m3") == 0) hc_read_e4m3 = k.info;
        if (!k.chain) continue;
        ++chained;
        CHECK(k.chain_fenced);
        if (!k.chain_fenced) fprintf(stderr, "    %s chains and answers 1\n", k.info->name);
    }
    CHECK(chained > 0);
    REQUIRE(hc_read_e4m3 != nullptr);

    /* Form S (9..15 rows) uses hcg_rg = 16 in hc_read_s_down_kernel: scratch must fit 16 rows of
     * partials (kHcGTile = 16, kHcMax = 4, sizeof(float) = 4) even when the band's M is 9..15. */
    REQUIRE(hc_read_e4m3->scratch != nullptr);
    for (int64_t M = 9; M <= 15; ++M) {
        const RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", 2048), RAD_INT("hc", 4),
                                RAD_INT("lowrank", 256) };
        RadArgs a{};
        a.p = ps;
        a.n_p = (int)(sizeof(ps) / sizeof(ps[0]));
        const int64_t got = hc_read_e4m3->scratch(&a);
        const int64_t fixed = M * (256LL * 2 + 4LL * 4) + M * (4LL * 2048) * 2;
        const int64_t hcg_nt = (256LL + 15) / 16;
        const int64_t need_form_s = fixed + (hcg_nt + 1) * 4LL * 16 * 16 * 4;
        CHECK(got >= need_form_s);
    }

    /* BF16 -> E4M3 relayout for hc_read_e4m3 must preserve NaN as E4M3FN NaN (0x7f/0xff), not 0. */
    REQUIRE(hc_read_e4m3->layout != nullptr);
    REQUIRE(hc_read_e4m3->relayout != nullptr);
    {
        const int64_t n = 512, hc = 4, lr = 64, K = hc * n;
        const RadParam ps[] = { RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr) };
        RadTensor pl{};
        pl.dtype = RAD_BF16;
        pl.rank = 2;
        pl.shape[0] = lr;
        pl.shape[1] = K;
        pl.stride[0] = K;
        pl.stride[1] = 1;
        RadLayout lay{};
        const int sel[1] = { 0 };
        CHECK_OK(hc_read_e4m3->layout(ps, 3, 2 /* mix_down */, nullptr, sel, &pl, 1, &lay));
        REQUIRE(lay.bytes >= 2);
        std::vector<uint16_t> src((size_t)(lr * K), 0x3f80u /* 1.0 bf16 */);
        src[0] = 0x7fc0u; /* +qNaN */
        src[1] = 0xffc0u; /* -qNaN */
        pl.data = src.data();
        std::vector<uint8_t> dst((size_t)lay.bytes, 0);
        CHECK_OK(hc_read_e4m3->relayout(ps, 3, 2, nullptr, sel, &pl, 1, dst.data(), lay.bytes));
        CHECK_EQ((int)dst[0], 0x7f);
        CHECK_EQ((int)dst[1], 0xff);
    }
}

/* Host-side parameter and alignment guards on HIP kernel plugins must refuse unsupported
 * parameters and misaligned buffers before launching any device kernel. */
TEST(hip_kernel_plugins_reject_unsupported_params_and_misaligned_inputs) {
    auto find_launch = [](const std::string& so, const char* kname) -> std::pair<void*, RadLaunchFn> {
        void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) return { nullptr, nullptr };
        auto cnt_fn = (int (*)(void))dlsym(h, "rad_kernel_count");
        auto at_fn  = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        if (!cnt_fn || !at_fn) { dlclose(h); return { nullptr, nullptr }; }
        const int n = cnt_fn();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* ki = at_fn(i);
            if (ki && ki->name && std::strcmp(ki->name, kname) == 0 && ki->launch)
                return { h, ki->launch };
        }
        dlclose(h);
        return { nullptr, nullptr };
    };
    auto mk2d = [](void* ptr, uint32_t dt, int64_t r, int64_t c, int64_t s0, int64_t s1 = 1) {
        RadTensor t{};
        t.data = ptr; t.dtype = dt; t.rank = 2;
        t.shape[0] = r; t.shape[1] = c;
        t.stride[0] = s0; t.stride[1] = s1;
        return t;
    };
    auto mk1d = [](void* ptr, uint32_t dt, int64_t n) {
        RadTensor t{};
        t.data = ptr; t.dtype = dt; t.rank = 1;
        t.shape[0] = n; t.stride[0] = 1;
        return t;
    };

    const std::string kdir = dir_of("kernels");
    std::vector<uint8_t> buf(4096 * 16 * 4, 0);
    void* const p0 = buf.data();
    void* const p1 = buf.data() + 64;
    void* const p2 = buf.data() + 128;
    void* const p3 = buf.data() + 192;
    void* const p4 = buf.data() + 256;
    void* const p5 = buf.data() + 320;
    void* const p6 = buf.data() + 384;
    void* const p7 = buf.data() + 448;
    void* const p8 = buf.data() + 512;
    void* const p9 = buf.data() + 576;
    int checked = 0;

    /* libr3d: r3dh_rad_gated_had_quant_i8g, r3d_rad_gated_had_quant_i8g, r3d_rad_gate_had_quant_i8g */
    for (const char* kname : { "gated_had_quant_i8g_g128_bf16", "gated_had_quant_i8g_bf16" }) {
        auto [h, fn] = find_launch(kdir + "/libr3d.so", kname);
        if (!h) continue;
        const int64_t n = std::strcmp(kname, "gated_had_quant_i8g_bf16") == 0 ? 128 : 256;
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 2 * n, 2 * n),
                                 mk2d(p1, RAD_I8, 1, n, n),
                                 mk2d(p2, RAD_F32, 1, n / 128, n / 128) };
        const RadParam p_situ[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("group", 128),
                                    RAD_STR("dtype", "bf16"), RAD_STR("act", "situ") };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = p_situ; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        const RadParam p_cap[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("group", 128),
                                   RAD_STR("dtype", "bf16"), RAD_F64("gate_cap", 7.0) };
        a.p = p_cap;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        const RadParam p_ucap[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("group", 128),
                                    RAD_STR("dtype", "bf16"), RAD_F64("up_cap", 7.0) };
        a.p = p_ucap;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }
    if (auto [h, fn] = find_launch(kdir + "/libr3d.so", "gate_had_quant_i8g_bf16"); h) {
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 128, 128), mk2d(p1, RAD_BF16, 1, 128, 128),
                                 mk2d(p2, RAD_I8, 1, 128, 128), mk2d(p3, RAD_F32, 1, 1, 1) };
        const RadParam ps[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                RAD_STR("dtype", "bf16"), RAD_INT("x_groups", 2) };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }

    /* libcdna: cdna_rad_gated_had_quant_i8g */
    if (auto [h, fn] = find_launch(kdir + "/libcdna.so", "gated_had_quant_i8g_bf16"); h) {
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 256, 256), mk2d(p1, RAD_I8, 1, 128, 128),
                                 mk2d(p2, RAD_F32, 1, 1, 1) };
        const RadParam p_cap[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                   RAD_STR("dtype", "bf16"), RAD_F64("gate_cap", 7.0) };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = p_cap; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        const RadParam p_situ[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                    RAD_STR("dtype", "bf16"), RAD_STR("act", "situ") };
        a.p = p_situ;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }

    /* libv20: v20_rad_gated_had_quant_i8g & v20_rad_gate_had_quant_i8g */
    if (auto [h, fn] = find_launch(kdir + "/libv20.so", "v20_gated_had_quant_i8g"); h) {
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 256, 256), mk2d(p1, RAD_I8, 1, 128, 128),
                                 mk2d(p2, RAD_F32, 1, 1, 1) };
        const RadParam p_cap[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                   RAD_STR("dtype", "bf16"), RAD_F64("gate_cap", 7.0) };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = p_cap; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        const RadParam p_ucap[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                    RAD_STR("dtype", "bf16"), RAD_F64("up_cap", 7.0) };
        a.p = p_ucap;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }
    if (auto [h, fn] = find_launch(kdir + "/libv20.so", "v20_gate_had_quant_i8g"); h) {
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 128, 128), mk2d(p1, RAD_BF16, 1, 128, 128),
                                 mk2d(p2, RAD_I8, 1, 128, 128), mk2d(p3, RAD_F32, 1, 1, 1) };
        const RadParam ps[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                RAD_STR("dtype", "bf16"), RAD_INT("x_groups", 2) };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }

    /* libgeneric: mhc_pre_rmsnorm_had_quant_i8g alignment/aliasing & rmsnorm_kv_store stride */
    if (auto [h, fn] = find_launch(kdir + "/libgeneric.so", "mhc_pre_rmsnorm_had_quant_i8g"); h) {
        const RadParam ps[] = { RAD_INT("M", 1), RAD_INT("n", 4096), RAD_INT("hc", 4),
                                RAD_INT("iterations", 1), RAD_F64("eps", 1e-6),
                                RAD_F64("hc_eps", 1e-6), RAD_INT("group", 256),
                                RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16") };
        RadTensor ts[10] = {
            mk2d(p0, RAD_BF16, 1, 16384, 16384),
            mk2d(p1, RAD_F32, 24, 16384, 16384),
            mk1d(p2, RAD_F32, 3),
            mk1d(p3, RAD_F32, 24),
            mk1d(p4, RAD_F32, 4096),
            mk2d(p5, RAD_BF16, 1, 4096, 4096),
            mk2d(p6, RAD_F32, 1, 4, 4),
            mk2d(p7, RAD_F32, 1, 16, 16),
            mk2d((uint8_t*)p8 + 1, RAD_I8, 1, 4096, 4096), /* misaligned q.data */
            mk2d(p9, RAD_F32, 1, 16, 16),
        };
        RadArgs a{}; a.t = ts; a.n_t = 10; a.p = ps; a.n_p = 9;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_STRIDE);
        ts[8] = mk2d(p8, RAD_I8, 1, 4096, 4097); /* misaligned q.stride[0] */
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_STRIDE);
        ts[8] = mk2d(p8, RAD_I8, 1, 4096, 4096);
        ts[5].data = p0; /* x aliases h */
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_SHAPE);
        dlclose(h);
        ++checked;
    }
    if (auto [h, fn] = find_launch(kdir + "/libgeneric.so", "rmsnorm_kv_store_bf16"); h) {
        const RadParam ps[] = { RAD_INT("M", 2), RAD_INT("n", 512), RAD_INT("head_dim", 256),
                                RAD_INT("n_head_kv", 1), RAD_INT("block_size", 4),
                                RAD_STR("kv_dtype", "bf16"), RAD_F64("eps", 1e-5),
                                RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16") };
        RadTensor ts[5] = {
            mk2d(p0, RAD_BF16, 2, 512, 512),
            mk1d(p1, RAD_F32, 512),
            mk2d(p2, RAD_BF16, 2, 512, 1024, 2), /* non-unit inner stride */
            mk1d(p3, RAD_I32, 2),
            mk2d(p4, RAD_BF16, 1, 512, 512),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 9;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_STRIDE);
        ts[2] = mk1d(p2, RAD_BF16, 1024); /* rank 1 */
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_SHAPE);
        dlclose(h);
        ++checked;
    }
    if (checked == 0) SKIP("no HIP kernel plugins built here");
}

/* Every shipped quantiser plugin loads with no clash: quantiser names are unique across plugins,
 * and a clash refuses the later plugin whole. */
TEST(the_shipped_quantisers_load) {
    Registry r;
    const int st = r.load_dir(dir_of("quantizers"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the quantiser plugins under " + dir_of("quantizers"));
    if (!r.load_errors().empty()) fprintf(stderr, "%s", errors(r).c_str());
    CHECK_OK(st);
    CHECK(r.load_errors().empty());
    CHECK(!r.plugins().empty());
}

TEST(qwenimageeditplus_plugin_declares_at_tp2_against_host_kernels) {
    Registry r;
    const int kst = r.load_dir(dir_of("kernels"), { "libavx", "libref" });
    if (kst == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the kernel plugins under " + dir_of("kernels"));
    REQUIRE_OK(kst);
    const int ast = r.load_dir(dir_of("architectures"), { "qwenimageeditplus" });
    if (ast == RAD_E_IO && r.plugin("qwenimageeditplus") == nullptr)
        ARTIFACT_MISSING("qwenimageeditplus under " + dir_of("architectures"));
    REQUIRE_OK(ast);
    const Plugin* p = r.plugin("qwenimageeditplus");
    REQUIRE(p != nullptr);
    REQUIRE(p->arch_declare != nullptr);

    std::string mean, sd;
    for (int i = 0; i < 16; ++i) {
        mean += (i ? " " : "") + std::to_string(0.01 * i);
        sd += (i ? " " : "") + std::to_string(1.0 + 0.01 * i);
    }
    const char* keys[] = {
        "text_config.rope_scaling.mrope_section",
        "vision_config.depth", "vision_config.hidden_size", "vision_config.intermediate_size",
        "vision_config.num_heads", "vision_config.patch_size", "vision_config.temporal_patch_size",
        "vision_config.spatial_merge_size", "vision_config.window_size",
        "vision_config.out_hidden_size",
        "transformer.num_layers", "transformer.attention_head_dim",
        "transformer.num_attention_heads", "transformer.intermediate_size",
        "transformer.in_channels", "transformer.axes_dims_rope",
        "pipeline.default_steps", "pipeline.default_cfg",
        "scheduler.shift", "scheduler.use_dynamic_shifting", "scheduler.time_shift_type",
        "scheduler.base_shift", "scheduler.max_shift",
        "scheduler.base_image_seq_len", "scheduler.max_image_seq_len", "scheduler.shift_terminal",
        "vae.latents_mean", "vae.latents_std",
    };
    const char* vals[] = {
        "16 24 24",
        "2", "256", "512",
        "4", "14", "2",
        "2", "112",
        "1792",
        "2", "128",
        "2", "512",
        "64", "16 56 56",
        "40", "4.0",
        "1.0", "1", "exponential",
        "0.5", "0.9",
        "256", "8192", "0.02",
        mean.c_str(), sd.c_str(),
    };
    RadModelMeta meta{};
    meta.arch_id = "qwenimageeditplus";
    meta.name = "test-qwen-image-edit-plus";
    meta.quant = "";
    meta.n_layers = 2;
    meta.n_head = 14;
    meta.n_head_kv = 2;
    meta.head_dim = 128;
    meta.n_embd = 1792;
    meta.n_ff = 512;
    meta.n_vocab = 152064;
    meta.n_ctx_train = 128000;
    meta.rms_eps = 1e-6f;
    meta.rope_theta = 1e6f;
    meta.rope_scale = 1.0f;
    meta.n_kv = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key = keys;
    meta.kv_val = vals;

    RadBuildCtx ctx{};
    ctx.rank = 0;
    ctx.world_size = 2;
    ctx.max_tok = 16384;
    ctx.max_seqs = 2;
    ctx.max_ctx = 2048;
    /* The real Builder checks the generator's default size (1024x1024) against its token cap. */
    ctx.gen_max_pixels = 1024 * 1024;
    ctx.gen_max_refs = 1;
    ctx.max_enc_patches = 1024; /* qwenimageeditplus::kVitPatchesMax */
    Builder b(r, meta, ctx);
    b.set_instances(false);
    b.set_sources([](const std::string& name, const Program&, WeightSource* out) -> int {
        if (name == "te.blk.0.attn_qkv.weight") {
            out->enc = rad_enc_plain(RAD_BF16);
            out->rank = 2;
            out->shape[0] = 2304;
            out->shape[1] = 1792;
            return RAD_OK;
        }
        if (name == "dit.blk.0.img_qkv.weight") {
            out->enc = rad_enc_plain(RAD_BF16);
            out->rank = 2;
            out->shape[0] = 768;
            out->shape[1] = 256;
            return RAD_OK;
        }
        return RAD_E_NOTFOUND;
    });
    REQUIRE_EQ(p->arch_declare((RadBuilder*)&b, &meta, &ctx), RAD_OK);
    CHECK(b.errors().empty());
    CHECK_OK(b.finish());
}

/* libr3d compiles libhalo's shared halo_attn_dense_bf16.hip and halo_attn_gen.hip units directly:
 * verify every attn_dense, attn_cross, and attn_prefix_self row they implement is registered in
 * libr3d's table (regression: EmbeddingGemma 2 needs h256 gqa2 / h512 gqa4; Hunyuan3D-2 needs
 * attn_dense h64 and attn_cross h64). */
TEST(libr3d_registers_shared_halo_attn_rows) {
    const std::string path = dir_of("kernels") + "/libr3d.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) SKIP("libr3d.so not built here");
    auto cnt_fn = (int (*)())dlsym(h, "rad_kernel_count");
    auto at_fn  = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    REQUIRE(cnt_fn && at_fn);
    std::map<std::string, std::string> rows;
    const int n = cnt_fn();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* ki = at_fn(i);
        if (ki && ki->name && ki->op && ki->launch) rows[ki->name] = ki->op;
    }
    const std::pair<const char*, const char*> want[] = {
        { "attn_prefix_self_h128_bf16", "attn_prefix_self" },
        { "attn_dense_h128_bf16",       "attn_dense" },
        { "attn_cross_h128_bf16",       "attn_cross" },
        { "attn_cross_h64_bf16",        "attn_cross" },
        { "attn_dense_h64_bf16",        "attn_dense" },
        { "attn_dense_h80_bf16",        "attn_dense" },
        { "attn_dense_h96_bf16",        "attn_dense" },
        { "attn_dense_h256_bf16",       "attn_dense" },
        { "attn_dense_h256_gqa2_bf16",  "attn_dense" },
        { "attn_dense_h256_gqa4_bf16",  "attn_dense" },
        { "attn_dense_h256_gqa8_bf16",  "attn_dense" },
        { "attn_dense_h512_gqa2_bf16",  "attn_dense" },
        { "attn_dense_h512_gqa4_bf16",  "attn_dense" },
        { "attn_dense_h512_gqa8_bf16",  "attn_dense" },
        { "attn_dense_h384_bf16",       "attn_dense" },
        { "attn_dense_h512_bf16",       "attn_dense" },
        { "attn_dense_h768_bf16",       "attn_dense" },
        { "attn_dense_h1152_bf16",      "attn_dense" },
    };
    for (const auto& [name, op] : want) {
        auto it = rows.find(name);
        CHECK(it != rows.end());
        if (it != rows.end()) CHECK_EQ(it->second, op);
    }
    dlclose(h);
}

TEST(flux2_plugin_declares_cleanly_at_tp1_and_tp2_against_host_kernels) {
    Registry r;
    const int kst = r.load_dir(dir_of("kernels"), { "libavx", "libref" });
    if (kst == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the kernel libraries under " + dir_of("kernels"));
    REQUIRE_OK(kst);
    const int ast = r.load_dir(dir_of("architectures"), {});
    if (ast == RAD_E_IO) ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    REQUIRE_OK(ast);
    const Plugin* p = r.plugin("flux2");
    REQUIRE(p != nullptr);
    REQUIRE(p->arch_declare != nullptr);

    const char* keys[] = {
        "pipeline._class_name", "pipeline.is_distilled",
        "transformer.num_layers", "transformer.num_single_layers",
        "transformer.attention_head_dim", "transformer.num_attention_heads",
        "transformer.mlp_ratio", "transformer.joint_attention_dim",
        "transformer.in_channels", "transformer.rope_theta", "transformer.axes_dims_rope",
        "vae.latent_channels", "vae.block_out_channels",
        "vae.layers_per_block", "vae.norm_num_groups",
    };
    const char* vals[] = {
        "Flux2KleinPipeline", "1",
        "1", "1",
        "128", "4",
        "2.0", "1536",
        "128", "2000.0", "32 32 32 32",
        "32", "32 32",
        "1", "8",
    };
    RadModelMeta meta{};
    meta.arch_id = "flux2klein";
    meta.name = "test-flux2";
    meta.quant = "";
    meta.n_layers = 27;
    meta.n_head = 4;
    meta.n_head_kv = 4;
    meta.head_dim = 128;
    meta.n_embd = 512;
    meta.n_ff = 1024;
    meta.n_vocab = 1024;
    meta.n_ctx_train = 32768;
    meta.rms_eps = 1e-6f;
    meta.rope_theta = 1e6f;
    meta.rope_scale = 1.0f;
    meta.n_kv = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key = keys;
    meta.kv_val = vals;

    for (int world : { 1, 2 }) {
        RadBuildCtx ctx{};
        ctx.rank = 0;
        ctx.world_size = world;
        ctx.max_tok = 2048;
        ctx.max_seqs = 2;
        ctx.max_ctx = 2048;
        ctx.gen_max_pixels = 512 * 512;
        ctx.gen_max_refs = 2;
        Builder b(r, meta, ctx);
        b.set_instances(false);
        b.set_sources([](const std::string& name, const Program&, WeightSource* out) -> int {
            if (name != "dit.double.0.img.attn_qkv.weight") return RAD_E_NOTFOUND;
            out->enc = rad_enc_plain(RAD_BF16);
            out->rank = 2;
            out->shape[0] = 3 * 512;
            out->shape[1] = 512;
            return RAD_OK;
        });
        REQUIRE_EQ(p->arch_declare((RadBuilder*)&b, &meta, &ctx), RAD_OK);
        CHECK(b.errors().empty());
        CHECK_OK(b.finish());
    }
}
