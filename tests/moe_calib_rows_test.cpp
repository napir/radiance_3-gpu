/* The routed-expert row samples of MoeQ's calibration tap (arch/common/rad_block_moe_q.h, calib_rows_pass /
 * calib_rows_experts / calib_rows_write), against rows and Grams computed here from the same buffers.
 *
 * No tiny MoE checkpoint in the tree serves a calibration run end to end (qwen35moe refuses plain bf16
 * experts, qwen4exp's checkpoint carries hyper-connections and QSA attention, Inkling 2 has taps of its
 * own), so the block is driven directly: a MoeQ with the fields the tap reads, host buffers behind
 * rad_buf_ptr, a routing sorted the way moe_scatter sorts it (stable counting sort of the (token, slot)
 * pairs by expert), two passes of different height. With every row kept, each expert's down rows are
 * its run of the sorted rows, its gate_up rows the tokens routed to it, and the Gram of a file's rows is
 * the per-expert Gram `gram_accum` sums over the same run. */
#define RAD_ARCH_NO_EXPORTS 1
#include "rad_test.h"

#include "../arch/common/rad_block_moe_q.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

using namespace rad::arch;

/* ---- the slice of the ABI the tap reaches: host memory behind every handle ---- */
struct RadCtx { int rank = 0; int slot = 0; };
static std::map<uint32_t, std::vector<uint8_t>>& bufs() { static std::map<uint32_t, std::vector<uint8_t>> m; return m; }
extern "C" int   rad_rank(RadCtx* c) { return c->rank; }
extern "C" int   rad_slot(RadCtx* c) { return c->slot; }
extern "C" RadStream rad_stream(RadCtx* c) { return (RadStream)c; }
extern "C" int   rad_stream_sync(RadStream) { return RAD_OK; }
extern "C" void* rad_buf_ptr(RadCtx*, rad_buf b) { return bufs().count(b) ? bufs()[b].data() : nullptr; }
extern "C" int   rad_memcpy_async(void* d, const void* s, int64_t n, RadStream) { std::memcpy(d, s, (size_t)n); return RAD_OK; }
extern "C" int   rad_memcpy_2d_async(void* d, int64_t dp, const void* s, int64_t sp, int64_t w, int64_t h, RadStream) {
    for (int64_t r = 0; r < h; ++r) std::memcpy((char*)d + r * dp, (const char*)s + r * sp, (size_t)w);
    return RAD_OK;
}
extern "C" void* rad_dev_alloc(int64_t n, int) { return std::calloc(1, (size_t)n); }
extern "C" void  rad_dev_free(void* p, int) { std::free(p); }

namespace {

/* The environment the tap reads once: every row kept, 1000 per expert. */
struct Env {
    Env() {
        ::setenv("RADIANCE_CALIB_ROWS", "100000", 1);
        ::setenv("RADIANCE_CALIB_ROWS_EXPERT", "1000", 1);
        ::setenv("RADIANCE_CALIB_ROWS_SEED", "3", 1);
    }
} g_env;

uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float f32_of(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct File {
    bool ok = false;
    uint32_t k = 0, dtype = 0;
    uint64_t stored = 0, seen = 0;
    std::vector<float> v;
};
File read_rows(const std::string& path) {
    File f;
    const std::string a = read_file(path);
    if (a.size() < 64 || a.compare(0, 8, "RADROWS1") != 0) return f;
    std::memcpy(&f.k, a.data() + 8, 4);
    std::memcpy(&f.stored, a.data() + 16, 8);
    std::memcpy(&f.seen, a.data() + 24, 8);
    std::memcpy(&f.dtype, a.data() + 36, 4);
    const size_t es = f.dtype == 2 ? 4 : 2;
    if (a.size() != 64 + f.stored * f.k * es) return f;
    f.v.resize((size_t)(f.stored * f.k));
    for (size_t i = 0; i < f.v.size(); ++i) {
        if (es == 4) std::memcpy(&f.v[i], a.data() + 64 + 4 * i, 4);
        else { uint16_t b; std::memcpy(&b, a.data() + 64 + 2 * i, 2); f.v[i] = f32_of(b); }
    }
    f.ok = true;
    return f;
}

/* The routing and the activations of one pass: `rows` tokens at row r0 of the layer's input. */
struct Pass {
    int64_t r0, rows;
    std::vector<int32_t> off, sorted;            /* eoff [ne + 1], sorted [rows * k] (token * k + slot) */
};

struct Rig {
    MoeQ m;
    RadCtx ctx;
    int64_t ne = 6, k = 2, E, K, max_tok = 64;
    int64_t world = 1;       /* expert parallel: this rank holds experts [0, ne) of ne * world; the others' slots are not sorted here */
    bool bf16;
    std::vector<float> hx;                        /* [max_tok, E] the gate_up input as the experts read it */
    std::vector<float> ex;                        /* [max_tok * k, K] the down input, sorted order, last pass */
    uint32_t next = 1;

    uint32_t add(size_t bytes) { bufs()[next].assign(bytes, 0); return next++; }

    Rig(bool bf, int64_t e_, int64_t k_) : E(e_), K(k_), bf16(bf) {
        m.g.n_embd = E;
        m.c.n_expert = ne; m.c.top_k = k; m.c.n_ff_exp = K; m.c.expert_base = 0;
        m.c.expert_bf16 = bf ? 1 : 0;
        m.layer = 4;
        m.gram_gu_stem = "blk.4.ffn_gate_up_exps";
        m.gram_dn_stem = "blk.4.ffn_down_exps";
        m.gram_domain = 0;
        if (bf) {
            m.w.h.x = add((size_t)(max_tok * E * 2));
            m.w.eff.x = add((size_t)(max_tok * k * K * 2));
        } else {
            m.w.h.q = add((size_t)(max_tok * E));
            m.w.h.s = add((size_t)(max_tok * (E / 128) * 4));
            m.w.eff.q = add((size_t)(max_tok * k * K));
            m.w.eff.s = add((size_t)(max_tok * k * (K / 128) * 4));
        }
        m.w.sorted = add((size_t)(max_tok * k * 4));
        m.w.eoff = add((size_t)((ne + 1) * 4));
        hx.assign((size_t)(max_tok * E), 0.f);
    }

    /* Fill the pass: tokens r0 .. r0 + rows of the input and routing from a seed. */
    Pass fill(int64_t r0, int64_t rows, uint32_t seed) {
        Pass p{ r0, rows, std::vector<int32_t>((size_t)ne + 1, 0), std::vector<int32_t>() };
        uint32_t z = seed;
        auto rnd = [&] { z = z * 1664525u + 1013904223u; return (z >> 8) / 16777216.0f - 0.5f; };
        /* the input rows (bf16 codes or e4m3 codes with scales), and what the experts read of them */
        uint8_t* hbuf = nullptr;
        for (int64_t t = r0; t < r0 + rows; ++t) {
            for (int64_t j = 0; j < E; ++j) {
                const float v = rnd() * 4;
                if (bf16) {
                    const uint16_t b = bf16_of(v);
                    std::memcpy(bufs()[m.w.h.x].data() + (size_t)((t * E + j) * 2), &b, 2);
                    hx[(size_t)(t * E + j)] = f32_of(b);
                }
            }
            if (!bf16) {
                for (int64_t g = 0; g < E / 128; ++g) {
                    const float sc = 0.02f * (float)(1 + (t + g) % 5);
                    std::memcpy(bufs()[m.w.h.s].data() + (size_t)((t * (E / 128) + g) * 4), &sc, 4);
                    for (int64_t j = 0; j < 128; ++j) {
                        const uint8_t q = rad_f32_to_fp8e4m3(rnd() * 40);
                        bufs()[m.w.h.q][(size_t)(t * E + g * 128 + j)] = q;
                        hx[(size_t)(t * E + g * 128 + j)] = rad_fp8e4m3_to_f32(q) * sc;
                    }
                }
            }
        }
        (void)hbuf;
        /* routing: the (token, slot) pair's expert, then a stable counting sort by expert */
        std::vector<int32_t> id((size_t)(rows * k));
        for (int64_t i = 0; i < rows * k; ++i) id[(size_t)i] = (int32_t)(((uint32_t)(z = z * 1664525u + 1013904223u)) >> 12) % (int32_t)(ne * world);
        for (int32_t e : id) if (e < ne) ++p.off[(size_t)e + 1];
        for (int64_t e = 0; e < ne; ++e) p.off[(size_t)e + 1] += p.off[(size_t)e];
        const int64_t live = p.off[(size_t)ne];
        p.sorted.assign((size_t)live, 0);
        std::vector<int32_t> at(p.off.begin(), p.off.end() - 1);
        for (int64_t i = 0; i < rows * k; ++i) if (id[(size_t)i] < ne) p.sorted[(size_t)at[(size_t)id[(size_t)i]]++] = (int32_t)i;
        std::memcpy(bufs()[m.w.sorted].data(), p.sorted.data(), p.sorted.size() * 4);
        std::memcpy(bufs()[m.w.eoff].data(), p.off.data(), p.off.size() * 4);
        /* the down input of each sorted row */
        ex.assign((size_t)(max_tok * k * K), 0.f);
        for (int64_t i = 0; i < live; ++i)      /* the live rows; the others' slots stay zero, as on a card */
            for (int64_t j = 0; j < K; ++j) {
                const float v = rnd() * 2;
                if (bf16) {
                    const uint16_t b = bf16_of(v);
                    std::memcpy(bufs()[m.w.eff.x].data() + (size_t)((i * K + j) * 2), &b, 2);
                    ex[(size_t)(i * K + j)] = f32_of(b);
                }
            }
        if (!bf16)
            for (int64_t i = 0; i < live; ++i)
                for (int64_t g = 0; g < K / 128; ++g) {
                    const float sc = 0.03f * (float)(1 + (i + g) % 7);
                    std::memcpy(bufs()[m.w.eff.s].data() + (size_t)((i * (K / 128) + g) * 4), &sc, 4);
                    for (int64_t j = 0; j < 128; ++j) {
                        const uint8_t q = rad_f32_to_fp8e4m3(rnd() * 40);
                        bufs()[m.w.eff.q][(size_t)(i * K + g * 128 + j)] = q;
                        ex[(size_t)(i * K + g * 128 + j)] = rad_fp8e4m3_to_f32(q) * sc;
                    }
                }
        return p;
    }
};

/* sum x x^T over rows, upper triangle, double */
std::vector<double> gram(const std::vector<float>& x, int64_t n, int64_t k) {
    std::vector<double> g((size_t)(k * k), 0.0);
    for (int64_t r = 0; r < n; ++r)
        for (int64_t i = 0; i < k; ++i)
            for (int64_t j = i; j < k; ++j) g[(size_t)(i * k + j)] += (double)x[(size_t)(r * k + i)] * x[(size_t)(r * k + j)];
    return g;
}

/* `world` > 1: expert parallel, this rank one of `world` holding whole experts: only its own experts' slots are live. */
void run(bool bf16, int64_t world = 1) {
    const int64_t E = bf16 ? 24 : 128, K = bf16 ? 16 : 128;
    Rig rig(bf16, E, K);
    rig.world = world;
    int64_t live_total = 0;
    /* what each expert's file must hold: its sorted rows of every pass, then those rows' gate_up tokens */
    std::vector<std::vector<float>> want_dn((size_t)rig.ne), want_gu((size_t)rig.ne);
    std::vector<float> want_pgu, want_pdn;
    for (int64_t pi = 0; pi < 2; ++pi) {
        const int64_t rows = pi == 0 ? 37 : 11, r0 = pi == 0 ? 3 : 20;
        Pass p = rig.fill(r0, rows, (uint32_t)(11 + pi));
        const int64_t slots = p.off[(size_t)rig.ne];   /* the live slots */
        live_total += slots;
        std::vector<int32_t> off;     /* the one read of the pass's offsets, shared by every consumer */
        REQUIRE(rig.m.calib_read_offsets(&rig.ctx, rows * rig.k, &off));
        CHECK(off == p.off);
        rig.m.calib_rows_pass(&rig.ctx, r0, rows, off[(size_t)rig.ne]);
        rig.m.calib_rows_experts(&rig.ctx, off, r0);
        for (int64_t t = 0; t < rows; ++t)
            want_pgu.insert(want_pgu.end(), rig.hx.begin() + (r0 + t) * E, rig.hx.begin() + (r0 + t + 1) * E);
        want_pdn.insert(want_pdn.end(), rig.ex.begin(), rig.ex.begin() + slots * K);
        for (int64_t e = 0; e < rig.ne; ++e)
            for (int64_t i = p.off[(size_t)e]; i < p.off[(size_t)e + 1]; ++i) {
                want_dn[(size_t)e].insert(want_dn[(size_t)e].end(), rig.ex.begin() + i * K, rig.ex.begin() + (i + 1) * K);
                const int64_t tok = r0 + p.sorted[(size_t)i] / rig.k;
                want_gu[(size_t)e].insert(want_gu[(size_t)e].end(), rig.hx.begin() + tok * E, rig.hx.begin() + (tok + 1) * E);
            }
    }
    radtest::TempDir d("moe_calib_rows", false, true);
    REQUIRE(d.ok());
    REQUIRE(rig.m.calib_rows_write(d.path.c_str(), 0));
    auto same = [&](const File& f, const std::vector<float>& w, int64_t k) {
        REQUIRE(f.ok);
        CHECK_EQ(f.k, (uint32_t)k);
        CHECK_EQ(f.dtype, bf16 ? 1u : 2u);
        CHECK_EQ(f.stored, (uint64_t)(w.size() / (size_t)k));
        CHECK_EQ(f.seen, (uint64_t)(w.size() / (size_t)k));
        CHECK(f.v == w);
    };
    same(read_rows(d / "rows.r0.blk.4.ffn_gate_up_exps.bin"), want_pgu, E);
    same(read_rows(d / "rows.r0.blk.4.ffn_down_exps.bin"), want_pdn, K);
    size_t routed = 0;
    for (int64_t e = 0; e < rig.ne; ++e) {
        const std::string dn = d / ("rows.r0.blk.4.ffn_down_exps." + std::to_string(e) + ".bin");
        const std::string gu = d / ("rows.r0.blk.4.ffn_gate_up_exps." + std::to_string(e) + ".bin");
        if (want_dn[(size_t)e].empty()) { CHECK(!std::filesystem::exists(dn)); continue; }
        routed += want_dn[(size_t)e].size() / (size_t)K;
        same(read_rows(dn), want_dn[(size_t)e], K);
        same(read_rows(gu), want_gu[(size_t)e], E);
        /* the expert's Gram from its file's rows is the Gram gram_accum sums over its run of sorted rows */
        const File f = read_rows(dn);
        const std::vector<double> g = gram(f.v, (int64_t)f.stored, K), h = gram(want_dn[(size_t)e], (int64_t)f.stored, K);
        double num = 0, den = 0;
        for (size_t i = 0; i < g.size(); ++i) { num += (g[i] - h[i]) * (g[i] - h[i]); den += h[i] * h[i]; }
        CHECK(num <= 1e-20 * den + 1e-30);
    }
    CHECK_EQ(routed, (size_t)live_total);
    if (world > 1) {
        /* the pooled down file holds the live rows only (none of them empty), about a world-th of rows * top_k */
        const File pd = read_rows(d / "rows.r0.blk.4.ffn_down_exps.bin");
        CHECK_EQ(pd.seen, (uint64_t)live_total);
        CHECK(live_total < (int64_t)((37 + 11) * rig.k));
        size_t zero_rows = 0;
        for (uint64_t r = 0; r < pd.stored; ++r) {
            bool z = true;
            for (int64_t j = 0; j < K; ++j) z = z && pd.v[(size_t)(r * K + j)] == 0.0f;
            zero_rows += z;
        }
        CHECK_EQ(zero_rows, (size_t)0);
    }
}

}  /* namespace */

TEST(moe_row_samples_hold_each_experts_rows_bf16_experts) { run(true); }
TEST(moe_row_samples_hold_each_experts_rows_fp8_experts) { run(false); }
/* Expert parallel x4: the pooled down sample holds only this rank's live rows to avoid empty-row dilution. */
TEST(expert_parallel_pooled_down_rows_are_the_live_slots_only_bf16) { run(true, 4); }
TEST(expert_parallel_pooled_down_rows_are_the_live_slots_only_fp8) { run(false, 4); }

/* Offsets that do not describe the pass's sorted rows are refused, loudly, rather than read as "all slots live"
 * (which would fill the pooled down sample with empty rows). */
TEST(offsets_that_do_not_fit_the_pass_are_refused) {
    Rig rig(true, 24, 16);
    Pass p = rig.fill(0, 20, 5);
    std::vector<int32_t> off;
    CHECK(rig.m.calib_read_offsets(&rig.ctx, 20 * rig.k, &off));
    CHECK(!rig.m.calib_read_offsets(&rig.ctx, p.off[(size_t)rig.ne] - 1, &off));   /* ends past the sorted rows */
    int32_t bad = 7;
    std::memcpy(bufs()[rig.m.w.eoff].data(), &bad, 4);                              /* does not start at 0 */
    CHECK(!rig.m.calib_read_offsets(&rig.ctx, 20 * rig.k, &off));
}

/* A per-expert cap below an expert's rows keeps exactly the cap, drawn from that expert's stream only. */
TEST(moe_expert_sample_is_a_reservoir_over_the_experts_own_rows) {
    Rig rig(true, 24, 16);
    rig.m.c.n_expert = rig.ne;
    Pass p = rig.fill(0, 60, 5);
    rig.m.calib_rows_experts(&rig.ctx, p.off, 0);
    for (CalibRows& r : rig.m.rows_e_dn) CHECK_EQ(r.cap, calib_rows_expert_cap());
    for (int64_t e = 0; e < rig.ne; ++e)
        CHECK_EQ(rig.m.rows_e_dn[(size_t)e].res.seen(), (int64_t)(p.off[(size_t)e + 1] - p.off[(size_t)e]));
}

RAD_TEST_MAIN()
