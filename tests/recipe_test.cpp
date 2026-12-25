/* recipe_test.cpp -- the rules rad-convert quantises by (core/format/recipe.h).
 *
 * A recipe decides every weight of a conversion that can take hours, and a rule that matches the
 * wrong weights (or none) shows only when the container is measured afterwards. These cases pin
 * the matching, the order and the two spellings to spec §4.4.
 */
#include "rad_test.h"
#include "format/recipe.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <utility>

#include <unistd.h>

using namespace rad;

TEST(a_glob_matches_the_whole_name) {
    CHECK(recipe_glob("blk.*.ffn_*_exps.*.weight", "blk.12.ffn_down_exps.511.weight"));
    CHECK(recipe_glob("*", "output.weight"));
    CHECK(recipe_glob("output.weight", "output.weight"));
    CHECK(recipe_glob("blk.?.attn_q.weight", "blk.7.attn_q.weight"));
    CHECK(!recipe_glob("blk.?.attn_q.weight", "blk.17.attn_q.weight"));   /* ? is one character */
    CHECK(recipe_glob("blk.*.weight", "blk.1.2.3.weight"));               /* * crosses dots */
    CHECK(!recipe_glob("blk.*.weight", "blk.1.scale"));
    CHECK(!recipe_glob("output", "output.weight"));                        /* not a prefix match */
    CHECK(recipe_glob("*_exps.*", "blk.0.ffn_gate_up_exps.3.weight"));
    CHECK(recipe_glob("a*b*c", "aXXbYYbZc"));                              /* backtracks */
    CHECK(!recipe_glob("a*b*c", "aXXbYY"));
}

TEST(the_first_rule_that_matches_decides) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("blk.*.ffn_down_exps.*.weight  gptq codes=i4 group=128\n"
                          "blk.*.weight                  rtn  codes=fp8_e4m3 block=128x128\n",
                          "r", &why), RAD_OK);
    const RecipeRule* a = r.match("blk.3.ffn_down_exps.7.weight");
    const RecipeRule* b = r.match("blk.3.attn_q.weight");
    REQUIRE(a && b);
    CHECK_EQ(a->quantizer, std::string("gptq"));
    CHECK_EQ(b->quantizer, std::string("rtn"));
    CHECK(r.match("output.weight") == nullptr);                 /* kept as the checkpoint holds it */
}

TEST(a_command_line_rule_goes_ahead_of_the_file) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_flag("output.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16", &why),
               RAD_OK);
    REQUIRE_EQ(r.add_text("* rtn codes=i8 group=128\n", "file", &why), RAD_OK);
    const RecipeRule* m = r.match("output.weight");
    REQUIRE(m != nullptr);
    CHECK_EQ(m->origin, std::string("--quant"));
    REQUIRE_EQ(m->options.size(), (size_t)3);
    CHECK_EQ(m->options[0].first, std::string("codes"));
    CHECK_EQ(m->options[2].second, std::string("bf16"));
    CHECK_EQ(r.match("blk.0.attn_q.weight")->origin, std::string("file:1"));
}

/* A `rank:LO-HI` rule matches by an expert's place in an order the recipe is given -- a
 * radiance-expert-stats JSON's decode counts -- not by its name. What has no place matches none:
 * no order, no id in the name, or an expert the order leaves out. Any number of ranges over any
 * parts of the order is an array; the rest of the recipe decides what no range covers. */
TEST(a_rank_range_is_read_where_it_is_written) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("rank:1-50     iq4_rv4\n"
                          "rank:-128--1   iq3_rv4\n"
                          "rank:*         rtn codes=i8\n",
                          "tiered", &why),
               RAD_OK);
    REQUIRE_EQ(r.rules().size(), (size_t)3);
    CHECK_EQ(r.rules()[0].pattern, std::string("rank:1-50"));
    CHECK_EQ(r.rules()[2].quantizer, std::string("rtn"));
    CHECK(r.text().find("rank:-128--1") != std::string::npos);   /* recorded as it was written */
    for (const char* bad : { "rank:", "rank:x", "rank:50-1", "rank:-5-3", "rank:0-9", "rank:1-",
                             "rank:1-50x", "rank:--", "rank:-1--10", "rank:+1-5", "rank:1-+5",
                             "rank:1-9999999999999999999999" })
        CHECK_EQ(r.add_text(std::string(bad) + " rtn\n", "b", &why), RAD_E_FORMAT);
    REQUIRE_EQ(r.add_flag("rank:1-3=iq2_rv4:codes=i2", &why), RAD_OK);
    CHECK_EQ(r.rules().back().pattern, std::string("rank:1-3"));
    CHECK_EQ(r.rules().back().quantizer, std::string("iq2_rv4"));
    CHECK_EQ(r.add_flag("rank:7-2=rtn", &why), RAD_E_FORMAT);
}

TEST(rank_rules_match_the_place_in_the_order_the_recipe_was_given) {
    /* Twelve experts, hottest first: the order. A rank is a place in it. */
    const int hot[12] = { 7, 2, 9, 0, 11, 1, 4, 6, 10, 3, 8, 5 };
    std::vector<int32_t> rank_of(12, 0);
    for (int i = 0; i < 12; ++i) rank_of[hot[i]] = i + 1;
    rank_of[4] = 0;                        /* the stats file leaves one expert unranked */
    CHECK_EQ(recipe_rank_expert("blk.7.ffn_gate_up_exps.123.weight"), 123LL);
    CHECK_EQ(recipe_rank_expert("ffn_down_exps.0.weight"), 0LL);
    CHECK_EQ(recipe_rank_expert("blk.7.ffn_down.weight"), -1LL);
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("rank:1-3      iq4_rv4\n"
                          "rank:-4--1    iq2_rv4\n"
                          "*             rtn codes=i8\n",
                          "t", &why),
               RAD_OK);
    auto q = [&](const std::string& n) {
        const RecipeRule* m = r.match(n);
        return m ? m->quantizer : std::string("<none>");
    };
    /* With no order given, no rank rule matches: the blanket rule decides everything. */
    CHECK_EQ(q("blk.2.ffn_gate_up_exps.7.weight"), std::string("rtn"));
    r.set_ranks(rank_of);
    /* Places, not names: the three hottest experts match the head range, in both of the shapes
     * an MoE weight comes named, and the coldest four match the range read from the end. */
    for (int e : { 7, 2, 9 }) {
        CHECK_EQ(q("blk.2.ffn_gate_up_exps." + std::to_string(e) + ".weight"),
                 std::string("iq4_rv4"));
        CHECK_EQ(q("ffn_down_exps." + std::to_string(e) + ".weight"), std::string("iq4_rv4"));
    }
    for (int e : { 10, 3, 8, 5 })
        CHECK_EQ(q("blk.0.ffn_down_exps." + std::to_string(e) + ".weight"),
                 std::string("iq2_rv4"));
    for (int e : { 0, 11, 1, 6 })
        CHECK_EQ(q("blk.0.ffn_down_exps." + std::to_string(e) + ".weight"), std::string("rtn"));
    CHECK_EQ(q("blk.0.ffn_down_exps.4.weight"), std::string("rtn"));   /* unranked */
    /* And no weight but a routed expert's can be decided by a rank rule: no id, a shared
     * expert, a dense weight, a non-numeric id. */
    for (const char* n : { "blk.7.ffn_down.weight", "blk.7.ffn_gate_up_exps.weight",
                           "blk.7.ffn_shared_experts.gate_proj.weight", "output.weight",
                           "blk.7.ffn_gate_up_exps.x.weight" })
        CHECK_EQ(q(n), std::string("rtn"));
}

/* The order, built from the traffic itself rather than handed in. Two rules the hand-built
 * order above cannot enforce: the drafter's layers are not the trunk's traffic (their shares
 * would re-rank the order by what a block draft head routes), and EVERY expert of the model is
 * in the order when any traffic exists -- what an order left out matches no rank: rule and
 * silently takes the recipe's fallback, which is the HIGHER rate when the ranges price down.
 * Zero-traffic experts are the coldest thing a model has, so they sit at the tail. */
TEST(the_traffic_order_ranks_every_expert_and_skips_the_drafter) {
    /* Six trunk experts (layers 0..1 = the trunk, n_trunk = 2), one draft layer. */
    const std::vector<RadFileProfile> traffic = {
        { 0, 3, 0.4f, 0 }, { 1, 3, 0.3f, 0 },   /* expert 3 is the hottest: summed 0.7 */
        { 0, 1, 0.2f, 0 }, { 1, 1, 0.1f, 0 },   /* expert 1: 0.3 */
        { 0, 5, 0.05f, 0 },                     /* expert 5: 0.05 */
        { 2, 9, 9.0f, 0 },                      /* the drafter's own: no trunk share */
    };
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("rank:1-2    iq4_rv4\n"
                          "rank:-3--1  iq2_rv4\n"
                          "*           rtn codes=i8\n",
                          "t", &why),
               RAD_OK);
    auto q = [&](const std::string& n) {
        const RecipeRule* m = r.match(n);
        return m ? m->quantizer : std::string("<none>");
    };
    int32_t best = -1;
    CHECK_EQ(r.set_ranks_from_traffic(traffic, 2, 6, &best), (int64_t)6);   /* all six */
    CHECK_EQ(best, 3);
    /* 3, 1, 5 by heat, then the three experts the stats never saw, by id: 0, 2, 4. Those
     * three are the coldest tail and take the negative range -- NOT the fallback. */
    for (int e : { 3, 1 }) CHECK_EQ(q("blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight"),
                                     std::string("iq4_rv4"));
    for (int e : { 0, 2, 4 }) CHECK_EQ(q("blk.1.ffn_down_exps." + std::to_string(e) + ".weight"),
                                       std::string("iq2_rv4"));
    CHECK_EQ(q("blk.1.ffn_down_exps.5.weight"), std::string("rtn"));   /* rank 3, middle */
    /* The draft head contributed nothing: expert 9 is not in the trunk's order at all, and its
     * 9.0 share did not dethrone the trunk's hottest. */
    CHECK_EQ(q("blk.2.ffn_gate_up_exps.9.weight"), std::string("rtn"));
    /* Without the draft filter its share counts and widens the order to ten. */
    int32_t b2 = -1;
    CHECK_EQ(r.set_ranks_from_traffic(traffic, 0, 6, &b2), (int64_t)10);
    CHECK_EQ(b2, 9);
    /* Traffic of zero everywhere is no order: an order of nothing must not silently price the
     * whole model into the ranges. */
    Recipe z;
    REQUIRE_EQ(z.add_text("rank:1-2 iq4_rv4\n", "z", &why), RAD_OK);
    CHECK_EQ(z.set_ranks_from_traffic({}, 0, 6), (int64_t)0);
    const RecipeRule* zm = z.match("blk.0.ffn_down_exps.0.weight");
    CHECK(zm == nullptr);
}

/* One expert's gate_up and down weights share its rank but never their options, so a rank rule
 * takes an optional third field: the name must match the glob too. */
TEST(a_rank_rule_with_a_glob_wants_the_place_and_the_projection) {
    std::vector<int32_t> rank_of = { 3, 1, 4, 2 };   /* expert 1 hottest, then 3, 0, 2 */
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("rank:1-2:blk.*.ffn_gate_up_exps.*.weight  trellis_a\n"
                          "rank:1-2:blk.*.ffn_down_exps.*.weight      trellis_b\n"
                          "rank:1-2                                     both\n"
                          "rank:*:*                                   any\n",
                          "q", &why),
               RAD_OK);
    r.set_ranks(rank_of);
    auto q = [&](const std::string& n) {
        const RecipeRule* m = r.match(n);
        return m ? m->quantizer : std::string("<none>");
    };
    /* In range: each projection takes its own rule; outside both globs, the bare range. */
    CHECK_EQ(q("blk.9.ffn_gate_up_exps.1.weight"), std::string("trellis_a"));
    CHECK_EQ(q("blk.9.ffn_down_exps.3.weight"), std::string("trellis_b"));
    CHECK_EQ(q("dspark.blk.9.ffn_gate_up_exps.1.weight"), std::string("both"));
    /* Out of range, the qualified rules are silent and rank:* (globbed to any name) decides. */
    CHECK_EQ(q("blk.9.ffn_gate_up_exps.2.weight"), std::string("any"));
    /* A drafter arm can be kept out of the tiering entirely: name it first, unqualified. */
    Recipe d;
    REQUIRE_EQ(d.add_text("dspark.*_exps.*.weight                           draft_rtn\n"
                          "rank:1-2:blk.*.ffn_gate_up_exps.*.weight        trellis_a\n"
                          "blk.*.ffn_gate_up_exps.*.weight                 house\n",
                          "d", &why),
               RAD_OK);
    d.set_ranks(rank_of);
    CHECK_EQ(d.match("dspark.blk.1.ffn_gate_up_exps.1.weight")->quantizer,
             std::string("draft_rtn"));
    CHECK_EQ(d.match("blk.1.ffn_gate_up_exps.1.weight")->quantizer, std::string("trellis_a"));
    CHECK_EQ(d.match("blk.1.ffn_gate_up_exps.2.weight")->quantizer, std::string("house"));
    /* The shape is still refused where it is read. */
    for (const char* bad : { "rank:1-2:", "rank:*:", "rank::-1", "rank:x:y" })
        CHECK_EQ(d.add_text(std::string(bad) + " rtn\n", "b", &why), RAD_E_FORMAT);
}

TEST(the_recipes_own_order_decides_between_a_rank_rule_and_a_name_rule) {
    std::vector<int32_t> rank_of = { 5, 1, 4, 2 };   /* expert 1 is the hottest, 3 the second */
    Recipe a, b;
    std::string why;
    REQUIRE_EQ(a.add_text("rank:1-2  iq3_rv4\n"
                          "blk.9.*   bf16\n",
                          "a", &why),
               RAD_OK);
    REQUIRE_EQ(b.add_text("blk.9.*   bf16\n"
                          "rank:1-2  iq3_rv4\n",
                          "b", &why),
               RAD_OK);
    a.set_ranks(rank_of);
    b.set_ranks(rank_of);
    /* First match, as ever: the rank rule leads in `a`, so layer 9's own rule does not reach it. */
    CHECK_EQ(a.match("blk.9.ffn_down_exps.1.weight")->quantizer, std::string("iq3_rv4"));
    CHECK_EQ(b.match("blk.9.ffn_down_exps.1.weight")->quantizer, std::string("bf16"));
    CHECK_EQ(a.match("blk.9.ffn_down_exps.0.weight")->quantizer, std::string("bf16"));
    /* rank:* is the whole order: everything ranked matches (the unranked branch of rank_match is
     * pinned by rank_rules_match_the_place... above). */
    Recipe s;
    REQUIRE_EQ(s.add_text("rank:*  iq3_rv4\n", "s", &why), RAD_OK);
    std::vector<int32_t> with_zero = { 0, 3, 0, 2 };
    s.set_ranks(with_zero);
    CHECK(s.match("blk.1.ffn_gate_up_exps.1.weight") != nullptr);
    CHECK(s.match("blk.1.ffn_gate_up_exps.3.weight") != nullptr);
    CHECK(s.match("blk.1.attn_q.weight") == nullptr);
}

TEST(comments_and_blank_lines_are_not_rules_and_a_bad_line_is_named) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("# a recipe\n\n   \nout* rtn codes=i8  # trailing\n", "x.recipe", &why),
               RAD_OK);
    CHECK_EQ(r.rules().size(), (size_t)1);
    CHECK_EQ(r.rules()[0].options.size(), (size_t)1);
    CHECK_EQ(r.rules()[0].origin, std::string("x.recipe:4"));

    Recipe bad;
    CHECK_EQ(bad.add_text("a rtn\nlonely\n", "y.recipe", &why), RAD_E_FORMAT);
    CHECK(why.find("y.recipe:2") != std::string::npos);
    CHECK_EQ(bad.add_text("a rtn group\n", "z", &why), RAD_E_FORMAT);   /* not key=value */
    CHECK_EQ(bad.add_text("a rtn k=1 k=2\n", "z", &why), RAD_E_FORMAT); /* given twice */
    CHECK(why.find("twice") != std::string::npos);
    CHECK_EQ(bad.add_flag("noquantiser", &why), RAD_E_FORMAT);
    CHECK_EQ(bad.add_flag("p=:k=v", &why), RAD_E_FORMAT);
}

/* $NAME expands from the environment, so one recipe serves every machine. An unset name is
 * refused: quantising against an empty calibration directory would silently do something else. */
TEST(a_variable_is_the_environments_and_an_unset_one_is_refused) {
    ::setenv("RAD_RECIPE_TEST_DIR", "/data/calib", 1);
    ::unsetenv("RAD_RECIPE_TEST_UNSET");
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("* gptq calib=$RAD_RECIPE_TEST_DIR/q38 tag=${RAD_RECIPE_TEST_DIR}x\n",
                          "v", &why), RAD_OK);
    CHECK_EQ(r.rules()[0].options[0].second, std::string("/data/calib/q38"));
    CHECK_EQ(r.rules()[0].options[1].second, std::string("/data/calibx"));
    CHECK_EQ(r.add_text("* gptq calib=$RAD_RECIPE_TEST_UNSET\n", "v", &why), RAD_E_FORMAT);
    CHECK(why.find("RAD_RECIPE_TEST_UNSET") != std::string::npos);
    CHECK_EQ(r.add_text("* gptq calib=${RAD_RECIPE_TEST_DIR\n", "v", &why), RAD_E_FORMAT);
}

/* A container records the options in one canonical spelling, so --reuse compares two
 * conversions by what they asked for, not by how the rule was typed. */
TEST(the_recorded_options_do_not_depend_on_how_they_were_written) {
    Recipe a, b;
    std::string why;
    REQUIRE_EQ(a.add_text("* rtn scale=bf16 codes=i4 group=128\n", "a", &why), RAD_OK);
    REQUIRE_EQ(b.add_flag("*=rtn:group=128,codes=i4,scale=bf16", &why), RAD_OK);
    CHECK_EQ(a.rules()[0].options_text(), b.rules()[0].options_text());
    CHECK_EQ(a.rules()[0].options_text(), std::string("codes=i4,group=128,scale=bf16"));
}

/* The recipe a container carries reads back as the same rules. */
TEST(the_recorded_recipe_reads_back_as_the_same_rules) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_flag("output.weight=rtn:codes=fp8_e4m3,block=128x128", &why), RAD_OK);
    REQUIRE_EQ(r.add_text("blk.*.weight gptq codes=i4 group=128 damp=0.02\n", "f", &why), RAD_OK);
    Recipe back;
    REQUIRE_EQ(back.add_text(r.text(), "header", &why), RAD_OK);
    REQUIRE_EQ(back.rules().size(), r.rules().size());
    for (size_t i = 0; i < r.rules().size(); ++i) {
        CHECK_EQ(back.rules()[i].pattern, r.rules()[i].pattern);
        CHECK_EQ(back.rules()[i].quantizer, r.rules()[i].quantizer);
        CHECK(back.rules()[i].options == r.rules()[i].options);
    }
}

namespace {
using OptPair = std::pair<const char*, const char*>;

bool has_opt(const RecipeRule* r, const char* k, const char* v) {
    for (const auto& [kk, vv] : r->options)
        if (kk == k && vv == v) return true;
    return false;
}
bool has_key(const RecipeRule* r, const char* k) {
    for (const auto& kv : r->options)
        if (kv.first == k) return true;
    return false;
}

struct ScopedEnv {
    const char* name;
    bool had = false;
    std::string saved;
    ScopedEnv(const char* k, const char* v) : name(k) {
        if (name) {
            if (const char* old = std::getenv(name)) { had = true; saved = old; }
            ::setenv(name, v, 1);
        }
    }
    ~ScopedEnv() {
        if (!name) return;
        if (had) ::setenv(name, saved.c_str(), 1);
        else ::unsetenv(name);
    }
};

std::string recipes_dir() {
    const std::string src = __FILE__;
    return src.substr(0, src.find_last_of('/')) + "/../data/recipes";
}

bool load_shipped(const char* file, Recipe* r,
                  const char* env_k = nullptr, const char* env_v = nullptr) {
    std::ifstream in(recipes_dir() + "/" + file);
    if (!in.good()) return false;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    ScopedEnv env(env_k, env_v);
    std::string why;
    return r->add_text(text, file, &why) == RAD_OK;
}

void check_opts(const RecipeRule* m, std::initializer_list<OptPair> opts) {
    REQUIRE(m != nullptr);
    for (const auto& [k, v] : opts) CHECK(has_opt(m, k, v));
}

void check_rule(const Recipe& r, const char* name, const char* quant,
                std::initializer_list<OptPair> opts) {
    const RecipeRule* m = r.match(name);
    REQUIRE(m != nullptr);
    if (quant) CHECK_EQ(m->quantizer, std::string(quant));
    for (const auto& [k, v] : opts) CHECK(has_opt(m, k, v));
}

void check_rules(const Recipe& r, std::initializer_list<const char*> names, const char* quant,
                 std::initializer_list<OptPair> opts) {
    for (const char* n : names) check_rule(r, n, quant, opts);
}

void check_kept(const Recipe& r, std::initializer_list<const char*> names) {
    for (const char* n : names) CHECK(r.match(n) == nullptr);
}

void check_iq8r(const Recipe& r, std::initializer_list<const char*> names, bool full = false) {
    check_rules(r, names, "rtn",
                { { "codes", "i8" }, { "group", "256" }, { "scale", "u8" },
                  { "scale2", "bf16" }, { "transform", "fwht128" } });
    if (full) {
        check_rules(r, names, nullptr,
                    { { "block2", "1x*" }, { "clamp", "sym" }, { "rule", "search" } });
    }
}

void check_i8h(const Recipe& r, std::initializer_list<const char*> names,
               const char* quant = nullptr) {
    check_rules(r, names, quant,
                { { "codes", "i8" }, { "group", "128" }, { "scale", "bf16" },
                  { "transform", "fwht128" } });
}
}  /* namespace */

TEST(the_q38_native_mtp_overlay_only_changes_draft_weights) {
    Recipe r;
    REQUIRE(load_shipped("q38-27b-native-mtp-u2.recipe", &r));
    CHECK_EQ(r.rules().size(), (size_t)7);
    for (const char* linear : {"attn_qg", "attn_k", "attn_v", "attn_output", "ffn_gate_up", "ffn_down"}) {
        const auto* rule = r.match(std::string("blk.64.") + linear + ".weight");
        REQUIRE(rule != nullptr);
        CHECK_EQ(rule->quantizer, std::string("rtn"));
        CHECK_EQ(rule->options_text(), std::string("codes=i8,group=128,scale=bf16,transform=fwht128"));
    }
    const auto* head = r.match("mtp.draft_head.weight");
    REQUIRE(head != nullptr);
    CHECK_EQ(head->quantizer, std::string("rtn"));
    CHECK_EQ(head->options_text(), std::string("codes=u2,group=128,scale=f16,zero=u8"));
    check_kept(r, { "blk.63.attn_qg.weight", "output.k4.weight", "output.weight",
                    "token_embd.weight", "blk.64.attn_norm.weight", "mtp.fc.weight" });
}

/* The calibrated native-MTP overlay keeps the int8 block at RTN and fits only the U2 draft head. */
TEST(the_q38_native_mtp_gptq_overlay_uses_the_draft_head_gram) {
    Recipe r;
    REQUIRE(load_shipped("q38-27b-native-mtp-u2-gptq.recipe", &r,
                         "MTP_CALIB", "/tmp/qwen35-mtp-calib"));
    CHECK_EQ(r.rules().size(), (size_t)7);
    for (const char* linear : {"attn_qg", "attn_k", "attn_v", "attn_output", "ffn_gate_up", "ffn_down"})
        check_rule(r, (std::string("blk.64.") + linear + ".weight").c_str(), "rtn",
                   { { "codes", "i8" }, { "group", "128" }, { "scale", "bf16" },
                     { "transform", "fwht128" } });
    check_rule(r, "mtp.draft_head.weight", "gptq",
               { { "codes", "u2" }, { "zero", "u8" }, { "group", "128" }, { "scale", "f16" },
                 { "calib", "/tmp/qwen35-mtp-calib" }, { "damp", "0.01" } });
    check_kept(r, { "mtp.fc.weight", "output.k4.weight" });
}

/* The Sage-A1.5 recipe as it ships: every trunk linear -- attention, the delta net's in- and
 * out-projections, the routed and shared experts of all 40 blocks and the MTP layer at its own
 * index 40 -- goes to block fp8, the head likewise, and the routers, the shared-expert gates,
 * the delta net's parameters, the norms, the embedding and the vision tower keep the
 * checkpoint's form. */
TEST(the_sage_recipe_decides_the_model_it_was_written_for) {
    Recipe r;
    REQUIRE(load_shipped("sage-a1.5-fp8.recipe", &r));
    CHECK_EQ(r.rules().size(), (size_t)12);
    check_rules(r, { "blk.0.attn_qg.weight", "blk.3.attn_qg.weight", "blk.39.attn_qg.weight",
                     "blk.40.attn_qg.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight",
                     "blk.39.attn_output.weight", "blk.0.ssm_inz.weight", "blk.39.ssm_out.weight",
                     "blk.0.ffn_gate_up_exps.0.weight", "blk.19.ffn_down_exps.255.weight",
                     "blk.40.ffn_gate_up_exps.0.weight", "blk.40.ffn_down_exps.255.weight",
                     "blk.0.ffn_gate_up_shexp.weight", "blk.40.ffn_down_shexp.weight" },
                "rtn", { { "codes", "fp8_e4m3" }, { "block", "128x128" }, { "scale", "bf16" } });
    check_rule(r, "output.weight", nullptr, { { "codes", "fp8_e4m3" }, { "block", "128x128" } });
    check_rule(r, "mtp.draft_head.weight", nullptr,
               { { "codes", "u2" }, { "zero", "u8" }, { "group", "128" }, { "scale", "f16" } });

    /* kept as the checkpoint ships them: the routers, the gates, the delta net's parameters,
     * the norms, the embedding and the whole vision tower */
    check_kept(r, { "blk.0.ffn_norm.weight", "blk.0.attn_norm.weight", "blk.0.ssm_ab.weight",
                    "blk.0.ssm_conv1d.weight", "blk.0.ssm_a_log", "blk.0.ssm_dt.bias",
                    "blk.0.ssm_norm.weight", "blk.0.ffn_gate_inp.weight",
                    "blk.0.ffn_gate_shexp.weight", "blk.40.ffn_gate_inp.weight",
                    "token_embd.weight", "output_norm.weight", "mtp.fc.weight",
                    "mtp.norm.weight", "v.blk.0.qkv.weight", "v.merger.fc1.weight" });
}

/* The two Sage-A1.5 containers with the DFlash2 drafter in place of the MTP head: the trunk's
 * rules unchanged in form (block fp8, or MXFP4 for the 4-bit sibling, whose lm_head stays block
 * fp8), the drafter's linears in the trunk's form, its draft head the 2-bit copy, and no rule for
 * an MTP head the container does not carry. The trunk's `blk.*` patterns do not reach the
 * drafter's `dflash.blk.*` names, and the drafter's norms, selector and convolution stay as the
 * checkpoint holds them. */
TEST(the_sage_dflash2_recipes_decide_the_trunk_and_the_drafter) {
    struct Case { const char* file; const char* codes; const char* grid_key; const char* grid; };
    const Case cases[] = { { "sage-a1.5-fp8-df2.recipe", "fp8_e4m3", "block", "128x128" },
                           { "sage-a1.5-mxfp4-df2.recipe", "fp4_e2m1", "group", "32" } };
    for (const Case& c : cases) {
        Recipe r;
        REQUIRE(load_shipped(c.file, &r));
        CHECK_EQ(r.rules().size(), (size_t)19);
        check_rules(r, { "blk.0.attn_qg.weight", "blk.39.attn_k.weight", "blk.3.attn_v.weight",
                         "blk.39.attn_output.weight", "blk.0.ssm_inz.weight",
                         "blk.39.ssm_out.weight", "blk.0.ffn_gate_up_exps.0.weight",
                         "blk.39.ffn_down_exps.255.weight", "blk.0.ffn_gate_up_shexp.weight",
                         "blk.39.ffn_down_shexp.weight", "dflash.fc.weight",
                         "dflash.blk.0.attn_q.weight", "dflash.blk.5.attn_k.weight",
                         "dflash.blk.5.attn_v.weight", "dflash.blk.5.attn_output.weight",
                         "dflash.blk.0.ffn_gate_up.weight", "dflash.blk.5.ffn_down.weight" },
                    "rtn", { { "codes", c.codes }, { c.grid_key, c.grid } });
        /* A drafter linear is decided by its own rule, not a trunk pattern. */
        CHECK_EQ(r.match("dflash.blk.0.attn_k.weight")->pattern,
                 std::string("dflash.blk.*.attn_k.weight"));
        check_rule(r, "output.weight", nullptr, { { "codes", "fp8_e4m3" }, { "block", "128x128" } });
        check_rule(r, "dflash.draft_head.weight", nullptr,
                   { { "codes", "u2" }, { "zero", "u8" }, { "group", "128" }, { "scale", "f16" } });
        check_kept(r, { "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_shexp.weight",
                        "blk.0.ssm_ab.weight", "blk.0.attn_norm.weight", "token_embd.weight",
                        "output_norm.weight", "dflash.blk.0.attn_norm.weight", "dflash.norm.weight",
                        "dflash.hidden_norm.weight", "dflash.sel_proj.weight",
                        "dflash.blk.0.attn_conv_proj.weight", "dflash.blk.0.ffn_conv_proj.weight",
                        "mtp.draft_head.weight", "v.blk.0.qkv.weight" });
    }
}

/* The Muse Glimmer recipes as they ship. The bf16 one is documentation only -- no rule, so every
 * weight keeps the checkpoint's form. The w4a8 one routes every trunk linear to int4 on the
 * 128-column grid (the value projection to int8), and nothing else: the layer norms, the
 * embedding and the head match no rule. The patterns are the plugin's declared names:
 * separate q and gate projections (this family's q_proj/gate_proj are two tensors), the gate|up
 * concat, and the sliding/full two-group trunk. */
TEST(the_museglimmer_recipes_decide_the_model_they_were_written_for) {
    {
        Recipe r;
        REQUIRE(load_shipped("museglimmer-30b-bf16.recipe", &r));
        CHECK_EQ(r.rules().size(), (size_t)0);
        CHECK(r.match("blk.3.attn_q.weight") == nullptr);
    }
    {
        Recipe r;
        REQUIRE(load_shipped("museglimmer-30b-w4a8.recipe", &r));
        CHECK_EQ(r.rules().size(), (size_t)7);
        check_rules(r, { "blk.0.attn_q.weight", "blk.51.attn_k.weight", "blk.7.attn_gate.weight",
                         "blk.3.attn_output.weight", "blk.3.ffn_gate_up.weight",
                         "blk.3.ffn_down.weight" },
                    "rtn", { { "codes", "i4" }, { "group", "128" },
                             { "scale", "f16" }, { "rule", "search" } });
        check_rule(r, "blk.3.attn_v.weight", nullptr, { { "codes", "i8" } });
        check_kept(r, { "blk.3.attn_norm.weight", "blk.3.attn_post.weight",
                        "blk.3.ffn_norm.weight", "blk.3.ffn_post.weight",
                        "token_embd.weight", "output_norm.weight", "output.weight",
                        "model.vision_tower.layers.3.attn.q_proj.weight" });
    }
}

/* museglimmer-30b-iq8r as it ships: all seven trunk linears of every layer IQ8R, the head plain
 * int8 (no rotation), and nothing else: the norms, the embedding, the vision tower and a merged
 * drafter's `dspark.*` matrices match no rule. */
TEST(the_museglimmer_iq8r_recipe_decides_the_model_it_was_written_for) {
    Recipe r;
    REQUIRE(load_shipped("museglimmer-30b-iq8r.recipe", &r));
    CHECK_EQ(r.rules().size(), (size_t)8);
    check_iq8r(r, { "blk.0.attn_q.weight", "blk.7.attn_gate.weight", "blk.51.attn_k.weight",
                    "blk.3.attn_v.weight", "blk.3.attn_output.weight",
                    "blk.0.ffn_gate_up.weight", "blk.51.ffn_down.weight" }, true);
    const RecipeRule* head = r.match("output.weight");
    REQUIRE(head != nullptr);
    check_opts(head, { { "codes", "i8" }, { "group", "128" }, { "scale", "bf16" } });
    CHECK(!has_opt(head, "transform", "fwht128"));
    check_kept(r, { "blk.3.attn_norm.weight", "blk.3.attn_post.weight", "blk.3.ffn_norm.weight",
                    "blk.3.ffn_post.weight", "token_embd.weight", "output_norm.weight",
                    "v.blk.0.attn.q_proj.weight", "v.proj.weight", "dspark.fc.weight",
                    "dspark.blk.0.attn_q.weight", "dspark.blk.4.ffn_down.weight",
                    "model.vision_tower.layers.3.attn.q_proj.weight" });
}

/* Muse Glimmer IQ4R-V4 uses computed-MAD trellises across the trunk and a compact U3/U4
 * DFlash2. The target head, embedding, norms, vision, selector and convolutions remain BF16. */
TEST(the_museglimmer_iq4r_v4_recipe_selects_the_trellis_trunk) {
    Recipe r;
    REQUIRE(load_shipped("museglimmer-30b-iq4r-v4.recipe", &r, "CALIB", "/tmp/muse-glimmer-calib"));
    CHECK_EQ(r.rules().size(), (size_t)14);
    for (const char* n : { "blk.0.attn_q.weight", "blk.51.attn_gate.weight",
                           "blk.12.attn_k.weight", "blk.12.attn_v.weight",
                           "blk.0.ffn_gate_up.weight", "blk.51.ffn_down.weight" }) {
        const RecipeRule* m = r.match(n);
        REQUIRE(m != nullptr);
        CHECK_EQ(m->quantizer, std::string("gptq"));
        check_opts(m, { { "tcq", "16" }, { "tcq_code", "mad" }, { "transform", "fwht128" },
                        { "tcq_order", "1" } });
        if (std::string(n).find("ffn_") != std::string::npos)
            CHECK(has_opt(m, "calib", "/tmp/muse-glimmer-calib"));
        else
            CHECK(!has_key(m, "calib"));
    }
    check_rule(r, "blk.1.attn_k.weight", nullptr, { { "tcq_rows", "128" } });
    for (const char* n : { "dflash.fc.weight", "dflash.blk.0.attn_q.weight",
                           "dflash.blk.4.attn_output.weight", "dflash.blk.0.ffn_gate_up.weight",
                           "dflash.blk.4.ffn_down.weight" }) {
        const RecipeRule* m = r.match(n);
        REQUIRE(m != nullptr);
        CHECK_EQ(m->quantizer, std::string("gptq"));
        check_opts(m, { { "tcq", "16" }, { "tcq_code", "mad" }, { "tcq_rows", "256" },
                        { "transform", "fwht128" } });
        CHECK(!has_key(m, "calib"));
    }
    CHECK(has_opt(r.match("dflash.blk.0.ffn_down.weight"), "codes", "u3"));
    CHECK(has_opt(r.match("dflash.blk.0.attn_q.weight"), "codes", "u4"));
    const RecipeRule* o = r.match("blk.3.attn_output.weight");
    REQUIRE(o != nullptr);
    check_opts(o, { { "codes", "u5" }, { "scale", "bf16" } });
    CHECK(!has_opt(o, "tcq_order", "1"));
    check_kept(r, { "output.weight", "token_embd.weight", "blk.3.attn_norm.weight",
                    "dflash.blk.0.attn_norm.weight", "dflash.sel_pred", "v.proj.weight",
                    "dspark.fc.weight" });
}

/* S-V4 text rules plus int8 vision. The patch stem is not named, so it stays BF16. */
TEST(the_museglimmer_iq4r_s_v4_i8vision_recipe_quantises_the_tower_linears) {
    Recipe r;
    REQUIRE(load_shipped("museglimmer-30b-iq4r-s-v4-i8vision.recipe", &r,
                         "CALIB", "/tmp/muse-glimmer-calib"));
    check_rules(r, { "v.blk.0.qkv.weight", "v.blk.49.fc2.weight",
                     "v.mlp.fc1.weight", "v.proj.weight" },
                "rtn", { { "codes", "i8" }, { "group", "128" }, { "scale", "bf16" } });
    check_kept(r, { "v.patch.weight", "v.blk.0.norm1.weight", "v.blk.0.qkv.bias" });
    CHECK(has_opt(r.match("blk.0.ffn_down.weight"), "codes", "u3"));
    CHECK(has_opt(r.match("blk.0.ffn_down.weight"), "calib", "/tmp/muse-glimmer-calib"));
}

/* The Flint recipes as they ship, over arch/flint's declared names. flint-iq8r: every trunk linear
 * (attention, the two dense layers, the shared expert's gate/up) IQ8R, the routed experts and the
 * shared expert's down projection rotated int8 at a bf16 scale a (row, 128 of K), the head plain
 * int8. flint-bf16-q4: u4 attention, signed int4 experts, plain int8 dense, shared and head. In
 * both the norms, the sinks, the router and its zero correction, and the embedding match no rule. */
TEST(the_flint_recipes_decide_the_model_they_were_written_for) {
    const auto kept = { "blk.0.attn_norm.weight", "blk.0.attn_q_norm.weight",
                        "blk.7.attn_k_norm.weight", "blk.0.attn_sinks", "blk.3.ffn_norm.weight",
                        "blk.3.glm_router.weight", "blk.3.glm_router.correction",
                        "token_embd.weight", "output_norm.weight" };
    {
        Recipe r;
        REQUIRE(load_shipped("flint-iq8r.recipe", &r));
        CHECK_EQ(r.rules().size(), (size_t)13);
        check_iq8r(r, { "blk.0.attn_q.weight", "blk.48.attn_k.weight", "blk.3.attn_v.weight",
                        "blk.5.attn_output.weight", "blk.0.ffn_gate_up.weight",
                        "blk.1.ffn_down.weight", "blk.2.ffn_gate_up_shexp.weight" });
        check_i8h(r, { "blk.2.ffn_gate_up_exps.0.weight", "blk.48.ffn_down_exps.255.weight",
                       "blk.17.ffn_down_shexp.weight" });
        const RecipeRule* head = r.match("output.weight");
        REQUIRE(head != nullptr);
        check_opts(head, { { "codes", "i8" } });
        CHECK(!has_opt(head, "transform", "fwht128"));
        check_kept(r, kept);
    }
    /* flint-iq8r-df2: the same trunk, and incoai's DFlash2 drafter decided by its own rules --
     * its seven linears rotated int8 at a bf16 scale a (row, 128), its head plain int8 -- while
     * its norms, selector and convolution stay as the checkpoint holds them. */
    {
        Recipe r;
        REQUIRE(load_shipped("flint-iq8r-df2.recipe", &r));
        CHECK_EQ(r.rules().size(), (size_t)21);
        check_iq8r(r, { "blk.0.attn_q.weight", "blk.48.attn_k.weight", "blk.3.attn_v.weight",
                        "blk.5.attn_output.weight", "blk.0.ffn_gate_up.weight",
                        "blk.1.ffn_down.weight", "blk.2.ffn_gate_up_shexp.weight" });
        check_i8h(r, { "blk.2.ffn_gate_up_exps.0.weight", "blk.48.ffn_down_exps.255.weight",
                       "blk.17.ffn_down_shexp.weight", "dflash.fc.weight",
                       "dflash.blk.0.attn_q.weight", "dflash.blk.4.attn_k.weight",
                       "dflash.blk.4.attn_v.weight", "dflash.blk.2.attn_output.weight",
                       "dflash.blk.0.ffn_gate_up.weight", "dflash.blk.4.ffn_down.weight" });
        CHECK_EQ(r.match("dflash.blk.0.attn_k.weight")->pattern,
                 std::string("dflash.blk.*.attn_k.weight"));
        check_rule(r, "dflash.draft_head.weight", nullptr,
                   { { "codes", "i8" }, { "group", "128" }, { "scale", "f16" } });
        CHECK(!has_opt(r.match("dflash.draft_head.weight"), "transform", "fwht128"));
        check_opts(r.match("output.weight"), { { "codes", "i8" } });
        check_kept(r, { "dflash.blk.0.attn_norm.weight", "dflash.norm.weight",
                        "dflash.hidden_norm.weight", "dflash.sel_proj.weight",
                        "dflash.blk.0.attn_conv_proj.weight",
                        "dflash.blk.0.ffn_conv_proj.weight" });
        check_kept(r, kept);
    }
    {
        Recipe r;
        REQUIRE(load_shipped("flint-bf16-q4.recipe", &r));
        check_rule(r, "blk.9.attn_output.weight", nullptr, { { "codes", "u4" }, { "zero", "u8" } });
        check_rule(r, "blk.30.ffn_down_exps.7.weight", nullptr, { { "codes", "i4" } });
        check_rules(r, { "blk.1.ffn_gate_up.weight", "blk.40.ffn_down_shexp.weight",
                         "output.weight" }, nullptr, { { "codes", "i8" } });
        check_kept(r, kept);
    }
}

/* The Ling-3.0-tiny IQ8R recipe as it ships, over arch/bailing_hybrid's declared names: the KDA
 * projections (fused q|k|v, forget, output gate, out), the MLA out projection, the dense layer's
 * pair and the shared expert's gate/up IQ8R; the routed experts and the shared expert's down
 * projection rotated int8 at a bf16 scale a (row, 128 of K). The KDA beta, the MLA's low-rank q
 * and kv projections, its query parts and its head gate, the convolution taps, the router, the
 * embedding and the head match no rule and keep the checkpoint's bf16; the norms, the KDA
 * parameters and the router are cast to the f32 the plugin declares. */
TEST(the_ling_tiny_iq8r_recipe_decides_the_model_it_was_written_for) {
    Recipe r;
    REQUIRE(load_shipped("ling-3.0-tiny-iq8r.recipe", &r));
    CHECK_EQ(r.rules().size(), (size_t)20);
    check_iq8r(r, { "blk.0.attn_qkv.weight", "blk.22.attn_forget.weight", "blk.1.attn_gate.weight",
                    "blk.2.attn_output.weight", "blk.3.attn_output.weight",
                    "blk.0.ffn_gate_up.weight", "blk.0.ffn_down.weight",
                    "blk.1.ffn_gate_up_shexp.weight", "blk.23.ffn_gate_up_shexp.weight" });
    check_i8h(r, { "blk.1.ffn_gate_up_exps.0.weight", "blk.23.ffn_down_exps.127.weight",
                   "blk.7.ffn_down_shexp.weight" });
    check_rules(r, { "blk.0.attn_norm.weight", "blk.3.attn_q_a_norm.weight",
                     "blk.3.attn_kv_a_norm.weight", "blk.1.ffn_norm.weight",
                     "blk.0.ssm_norm.weight", "blk.0.ssm_a", "blk.0.ssm_dt_bias",
                     "blk.1.glm_router.weight", "blk.1.glm_router.correction",
                     "output_norm.weight" }, "cast", { { "dtype", "f32" } });
    check_kept(r, { "blk.0.attn_beta.weight", "blk.3.attn_q_a.weight", "blk.3.attn_q_rope.weight",
                    "blk.3.attn_q_nope.weight", "blk.3.attn_kv_a.weight", "blk.3.attn_kv_b.weight",
                    "blk.3.attn_head_gate.weight", "blk.0.ssm_conv.weight",
                    "token_embd.weight", "output.weight" });
}

/* The Ling-3.0-flash recipe as it ships, over arch/bailing_hybrid's declared names: the trunk as the
 * tiny IQ8R recipe (KDA projections, MLA out, the two dense layers' pair, the shared expert's
 * gate/up IQ8R; the shared expert's down projection rotated int8 at a bf16 scale a (row, 128 of
 * K)), the 512 routed experts of a layer rotated four-bit codes into the w4nl codebook at an E4M3
 * scale a (row, 64 of K). Flash's MLA has no query LoRA, so no q_a norm is cast. The KDA beta, the
 * MLA's q parts, kv projections and head gate, the convolution taps, the embedding and the head
 * match no rule and keep the checkpoint's bf16. The experts name their statistics through $CALIB,
 * so the test sets it. */
TEST(the_ling_flash_iq8r_w4nl64_recipe_decides_the_model_it_was_written_for) {
    Recipe r;
    REQUIRE(load_shipped("ling-3.0-flash-iq8r-w4nl64.recipe", &r, "CALIB", "/data/calib"));
    CHECK_EQ(r.rules().size(), (size_t)18);
    check_iq8r(r, { "blk.0.attn_qkv.weight", "blk.40.attn_forget.weight", "blk.1.attn_gate.weight",
                    "blk.2.attn_output.weight", "blk.5.attn_output.weight",
                    "blk.0.ffn_gate_up.weight", "blk.1.ffn_down.weight",
                    "blk.2.ffn_gate_up_shexp.weight", "blk.41.ffn_gate_up_shexp.weight" });
    check_rules(r, { "blk.2.ffn_gate_up_exps.0.weight", "blk.41.ffn_down_exps.511.weight" },
                "gptq", { { "table", "w4nl" }, { "group", "64" }, { "scale", "fp8_e4m3" },
                          { "transform", "fwht128" }, { "calib", "/data/calib" } });
    check_i8h(r, { "blk.7.ffn_down_shexp.weight" }, "rtn");
    check_rules(r, { "blk.0.attn_norm.weight", "blk.5.attn_kv_a_norm.weight",
                     "blk.2.ffn_norm.weight", "blk.0.ssm_norm.weight", "blk.0.ssm_a",
                     "blk.0.ssm_dt_bias", "blk.2.glm_router.weight",
                     "blk.2.glm_router.correction", "output_norm.weight" },
                "cast", { { "dtype", "f32" } });
    check_kept(r, { "blk.0.attn_beta.weight", "blk.5.attn_q_rope.weight",
                    "blk.5.attn_q_nope.weight", "blk.5.attn_kv_a.weight", "blk.5.attn_kv_b.weight",
                    "blk.5.attn_head_gate.weight", "blk.0.ssm_conv.weight",
                    "token_embd.weight", "output.weight" });
}

/* The bf16 recipe with the drafter as it ships: only the drafter's weights have rules, so the trunk,
 * the embedding and the lm_head keep the checkpoint's bf16, and qwen35_bf16 serves the container. */
TEST(the_bf16_df2_recipe_quantises_the_drafter_only) {
    Recipe r;
    REQUIRE(load_shipped("q38-27b-bf16-df2.recipe", &r));
    CHECK_EQ(r.rules().size(), (size_t)8);
    check_kept(r, { "blk.3.attn_qg.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight",
                    "blk.3.attn_output.weight", "blk.47.ssm_inz.weight", "blk.47.ssm_ab.weight",
                    "blk.47.ssm_out.weight", "blk.47.ffn_gate_up.weight", "blk.47.ffn_down.weight",
                    "output.weight", "token_embd.weight", "output_norm.weight" });
    check_rules(r, { "dflash.fc.weight", "dflash.blk.1.attn_q.weight",
                     "dflash.blk.1.attn_output.weight", "dflash.blk.1.ffn_down.weight" },
                nullptr, { { "codes", "fp4_e2m1" }, { "scale", "e8m0" } });
    check_rule(r, "dflash.draft_head.weight", nullptr, { { "codes", "u2" }, { "zero", "u8" } });
}

/* The bf16x12 recipe as it ships: the nine trunk linears qwen35_bf16 declares are packed
 * losslessly (bf16x12, at its default table size), the drafter is decided by the bf16-df2
 * recipe's own rules, so --reuse can take its weights from that container, and the head, the
 * embedding, the norms, the delta net's other parameters and the vision tower keep the
 * checkpoint's bf16. */
TEST(the_bf16x12_df2_recipe_packs_the_trunk_and_quantises_the_drafter_as_bf16_df2_does) {
    Recipe r, df2;
    REQUIRE(load_shipped("q38-27b-bf16x12-df2.recipe", &r));
    REQUIRE(load_shipped("q38-27b-bf16-df2.recipe", &df2));
    CHECK_EQ(r.rules().size(), (size_t)17);
    for (const char* n : { "blk.3.attn_qg.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight",
                           "blk.3.attn_output.weight", "blk.0.ssm_in.weight",
                           "blk.47.ssm_z.weight", "blk.62.ssm_out.weight",
                           "blk.0.ffn_gate_up.weight", "blk.63.ffn_down.weight" }) {
        const RecipeRule* m = r.match(n);
        REQUIRE(m != nullptr);
        CHECK_EQ(m->quantizer, std::string("bf16x12"));
        CHECK(m->options.empty());
    }
    /* A drafter linear is decided by its own rule, not a trunk pattern. */
    for (const char* n : { "dflash.draft_head.weight", "dflash.fc.weight",
                           "dflash.blk.0.attn_q.weight", "dflash.blk.4.attn_k.weight",
                           "dflash.blk.4.attn_v.weight", "dflash.blk.4.attn_output.weight",
                           "dflash.blk.0.ffn_gate_up.weight", "dflash.blk.4.ffn_down.weight" }) {
        const RecipeRule* a = r.match(n);
        const RecipeRule* b = df2.match(n);
        REQUIRE(a != nullptr && b != nullptr);
        CHECK_EQ(a->pattern, b->pattern);
        CHECK_EQ(a->quantizer, b->quantizer);
        CHECK(a->options == b->options);
    }
    check_kept(r, { "output.weight", "token_embd.weight", "output_norm.weight",
                    "blk.3.attn_norm.weight", "blk.3.attn_q_norm.weight",
                    "blk.3.attn_k_norm.weight", "blk.47.ffn_norm.weight",
                    "blk.47.ssm_conv1d.weight", "blk.47.ssm_a_log", "blk.47.ssm_dt.bias",
                    "blk.47.ssm_norm.weight", "v.blk.0.qkv.weight", "v.blk.0.proj.weight",
                    "dflash.norm.weight", "dflash.hidden_norm.weight",
                    "dflash.blk.0.attn_norm.weight", "dflash.sel_proj.weight",
                    "dflash.blk.0.attn_conv_proj.weight" });
}

/* Pin the shipped GLM recipe to the canonical names declared by glm5next and
 * rad_block_glm_{kda,mla,indexer,router,mhc,vision,mtp}.h. Recipe::match is first-match:
 * inspect its winning rule, rather than just looking for a suitable rule somewhere in the file.
 * This is a recipe contract test, not a quantizer/format or IQ8R MTP execution test. */
TEST(the_glm53_iqr_v4_recipe_decides_the_model_it_was_written_for) {
    Recipe r;
    REQUIRE(load_shipped("glm53-iqr-v4.recipe", &r));

    // Full option contracts catch, for example, a broad earlier IQ8R or cast rule winning.
    const std::string iq8r = "rtn:block2=1x*,clamp=sym,codes=i8,group=256,rule=search,"
                            "scale=u8,scale2=bf16,transform=fwht128";
    auto trellis = [](const char* rows) {
        return std::string("gptq:block=1x*,codes=u4,scale=f32,tcq=16,tcq_code=mad,") +
               "tcq_gain=1.12,tcq_rows=" + rows + ",transform=fwht128";
    };
    const std::string gate_up = trellis("512"), down = trellis("1024");
    auto expect = [&](const std::string& name, const std::string& wanted) {
        const RecipeRule* m = r.match(name);
        const std::string actual = m ? m->quantizer + ":" + m->options_text() : "<no rule>";
        // Include the offending name in the assertion's values, even inside the expert loops.
        CHECK_EQ(name + ": " + actual, name + ": " + wanted);
    };
    auto kept = [&](const std::string& name) { expect(name, "<no rule>"); };

    // 45 trunk layers: three dense FFNs, then 42 x 288 routed experts. Layer 45 is MLA/MoE.
    // Check both MTP spellings even though IQ8R serving currently requires --max-spec 0.
    int mla_layers = 0;
    for (int l = 0; l <= 45; ++l) {
        const bool mla = l == 45 || l % 4 == 3;
        if (mla) ++mla_layers;
        for (const char* scope : { "", "mtp.", "mtp.mtp." }) {
            if (l != 45 && *scope) continue;
            const std::string b = std::string(scope) + "blk." + std::to_string(l) + ".";
            kept(b + "attn_norm.weight");
            kept(b + "ffn_norm.weight");
            if (l < 3) {
                expect(b + "ffn_gate_up.weight", iq8r);
                expect(b + "ffn_down.weight", iq8r);
            } else {
                expect(b + "ffn_gate_up_shexp.weight", iq8r);
                expect(b + "ffn_down_shexp.weight", iq8r);
                for (int e = 0; e < 288; ++e) {
                    const std::string suffix = std::to_string(e) + ".weight";
                    expect(b + "ffn_gate_up_exps." + suffix, gate_up);
                    expect(b + "ffn_down_exps." + suffix, down);
                }
                kept(b + "glm_router.weight");
                kept(b + "glm_router.correction");
            }
            if (mla) {
                for (const char* n : { "attn_q_a.weight", "attn_kv_a.weight",
                                       "attn_q_b.weight", "attn_output.weight" })
                    expect(b + n, iq8r);
                // kv_b has a fixed wide reader; it must not hit the IQ8R trunk rules.
                for (const char* n : { "attn_kv_b.weight", "attn_q_a_norm.weight",
                                       "attn_kv_a_norm.weight", "index_query.weight",
                                       "index_key_gate.weight", "index_head.weight",
                                       "index_norm.weight", "index_norm.bias", "index_ape" })
                    kept(b + n);
            } else {
                // All 34 KDA outputs share MLA's attn_output spelling but must stay wide.
                for (const char* n : { "attn_qkv.weight", "attn_beta.weight",
                                       "attn_forget_a.weight", "attn_forget_b.weight",
                                       "attn_gate_a.weight", "attn_gate_b.weight",
                                       "attn_output.weight", "ssm_conv.weight", "ssm_a",
                                       "ssm_dt_bias", "ssm_norm.weight" })
                    kept(b + n);
            }
            if (l != 45) {
                for (const char* hc : { "hc_attn.", "hc_ffn." })
                    for (const char* n : { "fn", "scale", "base" }) kept(b + hc + n);
            }
        }
    }
    CHECK_EQ(mla_layers, 12);  // Eleven trunk MLA layers plus the MTP layer.
    for (const char* n : { "token_embd.weight", "output.weight", "output_norm.weight",
                           "mtp.enorm.weight", "mtp.hnorm.weight", "mtp.eh_proj.weight",
                           "mtp.output_norm.weight" })
        kept(n);

    // Vision declares its own BF16 linears; a broad *blk.* trunk rule must not catch these.
    for (int l = 0; l < 24; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        for (const char* n : { "norm1.weight", "qkv.weight", "qkv.bias", "q_norm.weight",
                               "k_norm.weight", "proj.weight", "proj.bias", "norm2.weight",
                               "gate_up.weight", "gate_up.bias", "down.weight", "down.bias" })
            kept(b + n);
    }
    for (const char* n : { "v.patch.weight", "v.patch.bias", "v.post_norm.weight",
                           "v.downsample.weight", "v.downsample.bias", "v.merger.proj.weight",
                           "v.merger.norm.weight", "v.merger.norm.bias",
                           "v.merger.gate_up.weight", "v.merger.down.weight" })
        kept(n);
}

/* Pin the shipped Qwen4-35B-A3B recipes (iq8r, iqr-v4, and the iqr-v4 protected overlay) to the
 * canonical weight names declared by qwen4exp_fp8: 40 trunk layers (3:1 GDN + QSA, PLE at L1) +
 * MTP at L40, 256 routed experts, and unmodified vision tower / routers / indexers / norms. */
TEST(the_qwen4_35b_a3b_recipes_decide_the_model_they_were_written_for) {
    const std::string dir = std::string(__FILE__).substr(
                                0, std::string(__FILE__).find_last_of('/')) + "/../data/recipes";
    auto load = [&](const char* file, Recipe* r) {
        std::ifstream in(dir + "/" + file);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string why;
        return in.good() && r->add_text(text, file, &why) == RAD_OK;
    };
    const std::string trunk_i8 =
        "rtn:clamp=sym,codes=i8,group=128,rule=search,scale=bf16,transform=fwht128";
    const std::string lm_i8 =
        "rtn:clamp=sym,codes=i8,group=128,rule=search,scale=bf16";
    const std::string hc_down = "rtn:codes=fp8_e4m3,group=128,scale=f32";
    const std::string hc_up   = "rtn:codes=fp8_e4m3,group=64,scale=f32";
    const std::string draft_u2 = "rtn:codes=u2,group=128,scale=f16,zero=u8";

    {
        Recipe r;
        REQUIRE(load("qwen4-35b-a3b-iq8r.recipe", &r));
        auto expect = [&](const std::string& name, const std::string& wanted) {
            const RecipeRule* m = r.match(name);
            const std::string actual = m ? m->quantizer + ":" + m->options_text() : "<no rule>";
            CHECK_EQ("iq8r " + name + ": " + actual, "iq8r " + name + ": " + wanted);
        };
        auto kept = [&](const std::string& name) { expect(name, "<no rule>"); };

        for (int l : { 0, 1, 3, 39, 40 }) {
            const std::string b = "blk." + std::to_string(l) + ".";
            expect(b + "ffn_gate_up_exps.0.weight", trunk_i8);
            expect(b + "ffn_gate_up_exps.255.weight", trunk_i8);
            expect(b + "ffn_down_exps.0.weight", trunk_i8);
            expect(b + "ffn_down_exps.255.weight", trunk_i8);
            for (const char* n : { "attn_qg.weight", "attn_k.weight", "attn_v.weight",
                                   "attn_output.weight", "ssm_inz.weight", "ssm_out.weight",
                                   "ffn_gate_up_shexp.weight", "ffn_down_shexp.weight" })
                expect(b + n, trunk_i8);
            expect(b + "attn_hc_down.weight", hc_down);
            expect(b + "ffn_hc_down.weight", hc_down);
            expect(b + "attn_hc_up.weight", hc_up);
            expect(b + "ffn_hc_up.weight", hc_up);
            for (const char* n : { "ffn_gate_inp.weight", "ffn_gate_shexp.weight",
                                   "qsa_qk.weight", "ssm_ab.weight", "ssm_conv1d.weight" })
                kept(b + n);
        }
        expect("blk.1.ple_key.weight", trunk_i8);
        expect("blk.1.ple_value.weight", trunk_i8);
        expect("blk.1.ple_ngram.weight",
               "rtn:block=*x*,codes=fp8_e4m3,rule=fixed,scale=bf16,scale_value=8.72802734375e-3");
        expect("output.weight", lm_i8);
        expect("output_hc_down.weight", hc_down);
        expect("output_hc_up.weight", hc_up);
        expect("mtp.fc_hidden.weight", hc_down);
        expect("mtp.fc_embedding.weight", hc_down);
        expect("mtp.draft_head.weight", draft_u2);
        for (const char* n : { "token_embd.weight", "v.blk.0.qkv.weight", "v.blk.0.proj.weight" })
            kept(n);
    }

    {
        const char* prev = std::getenv("CALIB");
        const std::string saved = prev ? prev : "";
        setenv("CALIB", "/tmp/calib35b", 1);
        Recipe r;
        REQUIRE(load("qwen4-35b-a3b-iqr-v4-protected.recipe", &r));
        REQUIRE(load("qwen4-35b-a3b-iqr-v4.recipe", &r));
        if (prev) setenv("CALIB", saved.c_str(), 1);
        else      unsetenv("CALIB");

        auto expect = [&](const std::string& name, const std::string& wanted) {
            const RecipeRule* m = r.match(name);
            const std::string actual = m ? m->quantizer + ":" + m->options_text() : "<no rule>";
            CHECK_EQ("iqr-v4 " + name + ": " + actual, "iqr-v4 " + name + ": " + wanted);
        };
        expect("blk.11.ffn_gate_up_exps.154.weight", "cast:dtype=bf16");
        expect("blk.11.ffn_down_exps.209.weight", "cast:dtype=bf16");
        expect("blk.39.ffn_gate_up_exps.251.weight", "cast:dtype=bf16");
        expect("blk.0.ffn_gate_up_exps.0.weight",
               "gptq:block=1x*,calib=/tmp/calib35b,codes=u4,damp=0.01,scale=f32,tcq=16,"
               "tcq_code=mad,tcq_gain=1.12,tcq_order=1,tcq_rows=128,transform=fwht128");
        expect("blk.0.ffn_down_exps.0.weight",
               "gptq:block2=*x*,calib=/tmp/calib35b,cd=3,group=64,rule=search,scale=fp8_e4m3,"
               "scale2=f32,scale2_value=0.0001220703125,table=w4nl,transform=fwht128");
        expect("blk.1.ple_ngram.weight",
               "rtn:block=*x*,codes=fp8_e4m3,rule=fixed,scale=bf16,scale_value=0.005126953125");
        expect("output.weight", lm_i8);
        expect("mtp.draft_head.weight", draft_u2);
    }
}

/* The Raon-1-mini DFlash2 container (data/recipes/raon-1-mini-df2-i8.recipe): the trunk is the
 * full-iq8r recipe's rotated int8, the drafter's linears the same rotated grid, with an int8 draft
 * head. The trunk's head stays where the parent recipe keeps it, and the selector, the convolution
 * kernels and the norms match no rule. */
TEST(the_raon1mini_dflash2_recipes_decide_the_trunk_and_the_drafter) {
    std::string dir = __FILE__;
    dir = dir.substr(0, dir.find_last_of('/')) + "/../data/recipes";

    auto load = [&](const char* file, Recipe& r) {
        std::ifstream in(dir + "/" + file);
        REQUIRE(in.good());
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string why;
        REQUIRE_EQ(r.add_text(text, file, &why), RAD_OK);
    };
    const char* kept[] = { "dflash.hidden_norm.weight", "dflash.norm.weight",
                           "dflash.blk.2.input_layernorm.weight",
                           "dflash.blk.2.post_attention_layernorm.weight",
                           "dflash.blk.2.attention_conv.base_kernel",
                           "dflash.blk.2.attention_conv.kernel_projection.weight",
                           "dflash.blk.2.mlp_conv.base_kernel",
                           "dflash.blk.2.mlp_conv.kernel_projection.weight",
                           "dflash.candidate_selector.hidden_projection.weight",
                           "dflash.candidate_selector.predecessor_codebook",
                           "dflash.candidate_selector.successor_codebook",
                           "output.weight", "token_embd.weight" };

    Recipe r;
    load("raon-1-mini-df2-i8.recipe", r);
    CHECK_EQ(r.rules().size(), (size_t)19);

    const char* trunk[] = { "blk.0.attn_qkv.weight", "blk.3.attn_forget_a.weight",
                            "blk.3.attn_gate.weight", "blk.3.attn_output.weight",
                            "blk.0.ffn_gate_up.weight", "blk.0.ffn_down.weight",
                            "blk.7.ffn_gate_up_shexp.weight",
                            "blk.7.ffn_gate_up_exps.5.weight", "blk.7.ffn_down_exps.5.weight" };
    for (const char* n : trunk) {
        const RecipeRule* m = r.match(n);
        REQUIRE(m != nullptr);
        CHECK_EQ(m->quantizer, std::string("rtn"));
        CHECK(has_opt(m, "codes", "i8"));
        CHECK(has_opt(m, "group", "128"));
        CHECK(has_opt(m, "transform", "fwht128"));
    }

    const char* linears[] = { "dflash.fc.weight", "dflash.blk.0.attn_q.weight",
                              "dflash.blk.4.attn_q.weight", "dflash.blk.4.attn_output.weight",
                              "dflash.blk.0.ffn_gate_up.weight", "dflash.blk.4.ffn_gate_up.weight",
                              "dflash.blk.0.attn_k.weight", "dflash.blk.4.attn_v.weight",
                              "dflash.blk.2.ffn_down.weight" };
    for (const char* n : linears) {
        const RecipeRule* m = r.match(n);
        REQUIRE(m != nullptr);
        CHECK_EQ(m->quantizer, std::string("rtn"));
        CHECK(has_opt(m, "codes", "i8"));
        CHECK(has_opt(m, "group", "128"));
        CHECK(has_opt(m, "transform", "fwht128"));
    }

    const RecipeRule* dh = r.match("dflash.draft_head.weight");
    REQUIRE(dh != nullptr);
    CHECK_EQ(dh->quantizer, std::string("rtn"));
    CHECK(has_opt(dh, "codes", "i8"));

    for (const char* n : kept) CHECK(r.match(n) == nullptr);
}

/* The self-calibrated Qwen4-35B-A3B IQ5R / IQ6R + DFlash2 recipes: every routed expert a GPTQ-fitted
 * MAD trellis at u5 or u6, except IQ6R's 38 high-energy experts, which stay BF16; the trunk rotated
 * int8; the PLE n-gram table, hyper-connections, router and vision tower BF16; no FP8 anywhere. */
TEST(the_qwen4_35b_a3b_iq5r_and_iq6r_df2_recipes_decide_the_model_they_were_written_for) {
    struct V { const char* file; const char* codes; const char* gain; bool protects; };
    for (const V& v : { V{ "qwen4-35b-a3b-iq5r-df2.recipe", "u5", "1.16", false },
                        V{ "qwen4-35b-a3b-iq6r-df2.recipe", "u6", "1.24", true } }) {
        Recipe r;
        REQUIRE(load_shipped(v.file, &r, "CALIB", "/tmp/qwen4-calib"));
        const std::initializer_list<OptPair> trellis = {
            { "codes", v.codes }, { "tcq", "16" }, { "tcq_code", "mad" }, { "tcq_rows", "128" },
            { "tcq_gain", v.gain }, { "transform", "fwht128" }, { "calib", "/tmp/qwen4-calib" } };
        check_rules(r, { "blk.0.ffn_gate_up_exps.0.weight", "blk.39.ffn_gate_up_exps.255.weight",
                         "blk.0.ffn_down_exps.0.weight", "blk.39.ffn_down_exps.255.weight",
                         "blk.1.ffn_down_exps.119.weight" }, "gptq", trellis);
        const std::initializer_list<const char*> outliers = {
            "blk.1.ffn_gate_up_exps.118.weight", "blk.1.ffn_down_exps.47.weight",
            "blk.39.ffn_down_exps.204.weight" };
        if (v.protects)
            check_rules(r, outliers, "cast", { { "dtype", "bf16" } });
        else
            check_rules(r, outliers, "gptq", trellis);

        check_rules(r, { "blk.3.attn_qg.weight", "blk.3.attn_k.weight", "blk.3.attn_output.weight",
                         "blk.0.ssm_inz.weight", "blk.0.ssm_out.weight",
                         "blk.7.ffn_gate_up_shexp.weight" }, "gptq",
                    { { "codes", "i8" }, { "group", "128" }, { "transform", "fwht128" },
                      { "calib", "/tmp/qwen4-calib" } });
        check_rule(r, "output.weight", "gptq", { { "codes", "i8" }, { "calib", "/tmp/qwen4-calib" } });
        CHECK(!has_key(r.match("output.weight"), "transform"));
        check_rules(r, { "blk.7.ffn_down_shexp.weight", "blk.1.ple_key.weight", "blk.1.ple_value.weight",
                         "blk.40.attn_qg.weight", "blk.40.ffn_gate_up_exps.3.weight", "dflash.fc.weight",
                         "dflash.blk.0.attn_q.weight", "dflash.blk.4.ffn_down.weight" }, "rtn",
                    { { "codes", "i8" }, { "transform", "fwht128" } });
        check_rules(r, { "blk.1.ple_ngram.weight", "blk.5.attn_hc_down.weight", "blk.5.ffn_hc_up.weight" },
                    "cast", { { "dtype", "bf16" } });
        check_kept(r, { "blk.5.ffn_gate_inp.weight", "blk.5.attn_hc_inject.weight",
                        "blk.5.attn_hc_norm.weight", "token_embd.weight", "v.blk.0.fc1.weight",
                        "v.merger.fc1.weight" });
        for (const RecipeRule& rule : r.rules())
            for (const auto& [k, val] : rule.options)
                CHECK(val.rfind("fp8", 0) != 0);
    }
}

TEST(spark_iq8r_recipes_allocate_the_quality_and_full_variants_explicitly) {
    const char* projections[] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_up", "ffn_down"};
    Recipe keep12, full;
    REQUIRE(load_shipped("spark-x26-4b-iq8r-keep12.recipe", &keep12, "CALIB", "/test/spark-grams"));
    REQUIRE(load_shipped("spark-x26-4b-iq8r.recipe", &full, "CALIB", "/test/spark-grams"));
    const std::initializer_list<OptPair> cal = {
        { "codes", "i8" }, { "group", "128" }, { "scale", "bf16" }, { "clamp", "sym" },
        { "rule", "search" }, { "transform", "fwht128" }, { "calib", "/test/spark-grams" } };
    const std::initializer_list<OptPair> uncal = {
        { "codes", "i8" }, { "group", "128" }, { "scale", "bf16" }, { "clamp", "sym" },
        { "rule", "search" } };

    for (int layer = 0; layer < 36; ++layer) {
        for (const char* projection : projections) {
            const std::string name = "blk." + std::to_string(layer) + "." + projection + ".weight";
            if (layer < 12) CHECK(keep12.match(name) == nullptr);
            else check_rule(keep12, name.c_str(), "gptq", cal);
            check_rule(full, name.c_str(), "gptq", cal);
        }
    }
    check_rule(keep12, "output.weight", "rtn", uncal);
    CHECK(!has_key(keep12.match("output.weight"), "transform"));
    CHECK(!has_key(keep12.match("output.weight"), "calib"));
    check_rule(full, "output.weight", "rtn", uncal);
    CHECK(!has_key(full.match("output.weight"), "transform"));
    CHECK(!has_key(full.match("output.weight"), "calib"));
    check_kept(keep12, { "blk.0.attn_gate.weight", "token_embd.weight" });
    check_kept(full, { "blk.35.input_norm.weight" });
}

TEST(set_ranks_from_traffic_skips_negative_expert_indices) {
    Recipe r;
    std::string err;
    REQUIRE_EQ(r.add_text("rank:1-1  iq4_rv4\n"
                          "blk.*.ffn_gate_up_exps.*.weight  iq3_rv4\n", "test", &err), RAD_OK);
    int32_t best = -1;
    const std::vector<RadFileProfile> traffic = {
        { 0, -1, 0.9f },
        { 0, 1, 0.7f },
        { 0, 0, 0.2f },
    };
    CHECK_EQ(r.set_ranks_from_traffic(traffic, 1, 2, &best), (int64_t)2);
    CHECK_EQ(best, 1);
    const RecipeRule* m1 = r.match("blk.0.ffn_gate_up_exps.1.weight");
    const RecipeRule* m0 = r.match("blk.0.ffn_gate_up_exps.0.weight");
    REQUIRE(m1 != nullptr && m0 != nullptr);
    CHECK_EQ(m1->quantizer, std::string("iq4_rv4"));
    CHECK_EQ(m0->quantizer, std::string("iq3_rv4"));
}

namespace {

/* Back to the working directory it was built in, however the test leaves (REQUIRE returns). */
struct CwdGuard {
    std::filesystem::path was = std::filesystem::current_path();
    ~CwdGuard() { std::error_code ec; std::filesystem::current_path(was, ec); }
};

/* A temporary tree removed on scope exit, after any CwdGuard declared later restores the cwd. */
struct TempTree {
    std::filesystem::path root;
    explicit TempTree(const std::string& tag)
        : root(std::filesystem::temp_directory_path() / (tag + std::to_string(::getpid()))) {
        std::filesystem::create_directories(root);
    }
    ~TempTree() { std::error_code ec; std::filesystem::remove_all(root, ec); }
};

std::string option(const RecipeRule* r, const char* key) {
    for (const auto& o : r->options) if (o.first == key) return o.second;
    return "";
}
std::string opened(const RecipeRule* r, const char* key) {
    const std::string* p = r->open_path(key);
    return p ? *p : "";
}

}  /* namespace */

/* A shipped recipe names its codebook relative to the source tree (tcq_lut=data/codebooks/...),
 * which opened only when rad-convert ran from the tree's root. The working directory still comes
 * first; after it, the recipe's real directory and each one above it. The rule keeps the recipe's
 * spelling, which the container header, --reuse and the resume fingerprint record; only the path
 * the quantiser opens (open_path) changes, so they do not depend on where rad-convert ran. */
TEST(a_recipe_finds_a_relative_codebook_beside_it_and_records_its_spelling) {
    namespace fs = std::filesystem;
    TempTree t("rad_recipe_lut_");
    const fs::path root = fs::weakly_canonical(t.root);   /* as found: TMPDIR may be a link */
    fs::create_directories(root / "data/recipes");
    fs::create_directories(root / "data/codebooks");
    fs::create_directories(root / "elsewhere");
    { std::ofstream(root / "data/codebooks/rad-test-lut.txt") << "1 -1\n"; }
    { std::ofstream(root / "data/codebooks/rad-test-vq.txt") << "1 -1\n"; }
    const std::string rf = (root / "data/recipes/t.recipe").string();
    { std::ofstream(rf) << "x\n"; }
    const std::string lut = (root / "data/codebooks/rad-test-lut.txt").string();
    const std::string text = "a.weight gptq tcq_lut=data/codebooks/rad-test-lut.txt\n"
                             "b.weight gptq tcq_lut=/abs/kept.txt\n"
                             "c.weight gptq tcq_lut=data/codebooks/rad-test-absent.txt\n"
                             "d.weight rtn codes=i4 vq=data/codebooks/rad-test-vq.txt\n"
                             "e.weight gptq calib=data/codebooks\n";
    CwdGuard g;
    fs::current_path(root / "elsewhere");
    std::string why;
    Recipe r;
    REQUIRE_EQ(r.add_text(text, rf, &why), RAD_OK);
    CHECK_EQ(option(r.match("a.weight"), "tcq_lut"),
             std::string("data/codebooks/rad-test-lut.txt"));          /* recorded as written */
    CHECK_EQ(opened(r.match("a.weight"), "tcq_lut"), lut);             /* opened beside it */
    CHECK_EQ(opened(r.match("b.weight"), "tcq_lut"), std::string("/abs/kept.txt"));
    CHECK_EQ(opened(r.match("c.weight"), "tcq_lut"),
             std::string("data/codebooks/rad-test-absent.txt"));       /* found nowhere */
    CHECK_EQ(opened(r.match("d.weight"), "vq"), (root / "data/codebooks/rad-test-vq.txt").string());
    CHECK_EQ(opened(r.match("e.weight"), "calib"), std::string("data/codebooks")); /* not a file */
    CHECK(r.match("e.weight")->found.empty());

    /* What is recorded is the same from the tree's root, where the working directory answers. */
    fs::current_path(root);
    Recipe w;
    REQUIRE_EQ(w.add_text(text, rf, &why), RAD_OK);
    CHECK_EQ(opened(w.match("a.weight"), "tcq_lut"),
             std::string("data/codebooks/rad-test-lut.txt"));
    CHECK(w.match("a.weight")->found.empty());
    CHECK_EQ(w.text(), r.text());
    CHECK_EQ(w.match("a.weight")->options_text(), r.match("a.weight")->options_text());
    CHECK_EQ(w.match("d.weight")->options_text(), r.match("d.weight")->options_text());
}

/* A recipe reached through a symlink searches the real file's tree, not the link's directory. */
TEST(a_symlinked_recipe_finds_the_codebook_beside_the_real_file) {
    namespace fs = std::filesystem;
    TempTree t("rad_recipe_link_");
    const fs::path& root = t.root;
    fs::create_directories(root / "repo/data/recipes");
    fs::create_directories(root / "repo/data/codebooks");
    fs::create_directories(root / "mine");
    { std::ofstream(root / "repo/data/codebooks/rad-test-lut.txt") << "1 -1\n"; }
    { std::ofstream(root / "repo/data/recipes/q.recipe") << "x\n"; }
    std::error_code ec;
    fs::create_symlink(root / "repo/data/recipes/q.recipe", root / "mine/q.recipe", ec);
    if (ec) { SKIP("no symlinks here"); }
    CwdGuard g;
    fs::current_path(root);
    std::string why;
    Recipe r;
    REQUIRE_EQ(r.add_text("a.weight gptq tcq_lut=data/codebooks/rad-test-lut.txt\n",
                          (root / "mine/q.recipe").string(), &why), RAD_OK);
    CHECK_EQ(opened(r.match("a.weight"), "tcq_lut"),
             fs::weakly_canonical(root / "repo/data/codebooks/rad-test-lut.txt").string());
}

/* Rules from no file are never resolved: --quant (add_flag, the route the command line takes) and
 * add_text with a non-file origin. */
TEST(a_rule_from_no_file_opens_its_codebook_as_written) {
    namespace fs = std::filesystem;
    TempTree t("rad_recipe_flag_");
    fs::create_directories(t.root / "data/codebooks");
    { std::ofstream(t.root / "data/codebooks/rad-test-lut.txt") << "1 -1\n"; }
    CwdGuard g;
    fs::current_path(t.root / "data");
    std::string why;
    Recipe f;
    REQUIRE_EQ(f.add_flag("a.weight=gptq:tcq_lut=data/codebooks/rad-test-lut.txt", &why), RAD_OK);
    REQUIRE(f.match("a.weight") != nullptr);
    CHECK(f.match("a.weight")->found.empty());
    CHECK_EQ(opened(f.match("a.weight"), "tcq_lut"),
             std::string("data/codebooks/rad-test-lut.txt"));
    Recipe q;
    REQUIRE_EQ(q.add_text("a.weight gptq tcq_lut=data/codebooks/rad-test-lut.txt\n", "--quant",
                          &why), RAD_OK);
    CHECK(q.match("a.weight")->found.empty());
}

TEST(the_flux2_klein_recipes_decide_the_text_encoder_dit_and_vae) {
    Recipe bf16, iq8r;
    REQUIRE(load_shipped("flux2-klein-bf16.recipe", &bf16));
    REQUIRE(load_shipped("flux2-klein-iq8r.recipe", &iq8r));

    check_rules(bf16, { "dit.single.0.attn_output.weight", "dit.single.0.ffn_out.weight",
                        "vae.decoder.conv_in.weight" },
                "cast", { { "dtype", "bf16" } });
    check_kept(bf16, { "te.blk.0.attn_qkv.weight", "dit.double.0.img.attn_qkv.weight",
                       "dit.single.0.attn_qkv.weight", "dit.proj_out.weight" });

    const std::initializer_list<OptPair> want_iq8r = {
        { "codes", "i8" }, { "group", "256" }, { "scale", "u8" }, { "scale2", "bf16" },
        { "block2", "1x*" }, { "transform", "fwht128" }, { "clamp", "sym" }, { "rule", "search" }
    };
    check_rules(iq8r, { "te.blk.0.attn_qkv.weight", "te.blk.0.attn_output.weight",
                        "te.blk.0.ffn_gate_up.weight", "te.blk.0.ffn_down.weight",
                        "dit.double.0.txt.attn_qkv.weight", "dit.double.0.img.attn_qkv.weight",
                        "dit.double.0.txt.attn_output.weight", "dit.double.0.img.attn_output.weight",
                        "dit.double.0.txt.ffn_in.weight", "dit.double.0.img.ffn_in.weight",
                        "dit.double.0.txt.ffn_out.weight", "dit.double.0.img.ffn_out.weight",
                        "dit.single.0.attn_qkv.weight", "dit.single.0.attn_output.weight",
                        "dit.single.0.ffn_in.weight", "dit.single.0.ffn_out.weight" },
                "rtn", want_iq8r);
    check_rule(iq8r, "vae.decoder.conv_in.weight", "cast", { { "dtype", "bf16" } });
    check_kept(iq8r, { "dit.double.0.img.q_norm.weight", "dit.single.0.k_norm.weight",
                       "te.token_embd.weight", "ctx.weight", "dit.x_embed.weight",
                       "dit.t1.weight", "dit.mod_img.weight", "dit.norm_out.weight",
                       "dit.proj_out.weight" });
}

/* MOSS-Image's VAE ships f32 and its decoder and encoder run conv2d_nhwc, whose device kernels
 * read bf16 weights only and relayout them, which the loader cannot do after narrowing. So every
 * moss-image recipe casts both: the encoder is declared `venc.*`, not under the decoder's `vae.*`. */
TEST(the_moss_image_recipes_cast_the_whole_vae_to_bf16) {
    for (const char* file : { "moss-image-bf16.recipe", "moss-image-bf16dit.recipe",
                              "moss-image-iq8r.recipe" }) {
        Recipe r;
        REQUIRE(load_shipped(file, &r));
        check_rules(r, { "vae.decoder.conv_in.weight", "vae.bn.mean", "venc.conv_in.weight",
                         "venc.d0.ds.weight", "venc.d1.r0.sc.weight", "venc.m.r1.conv2.weight",
                         "venc.m.to_q.weight", "venc.out_norm.weight", "venc.out.weight",
                         "venc.q.weight", "venc.q.bias" },
                    "cast", { { "dtype", "bf16" } });
    }
}

RAD_TEST_MAIN()
